# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Minimal Model Context Protocol (MCP) server over stdio.

Implements the MCP stdio transport (newline-delimited JSON-RPC 2.0, UTF-8) with
no third-party SDK, so it runs in the same offline Python environment as the
planner.  The exposed tools are exactly the frozen D12 contract in
``inspect_studio.agent``; execution is delegated to
``inspect_studio.agent_runtime.AgentRuntime``.

Supported methods
-----------------
``initialize``, ``notifications/initialized``, ``ping``, ``tools/list``,
``tools/call``, ``resources/list``, ``resources/read``, ``logging/setLevel``.

The server never writes logs to stdout (stdout is the JSON-RPC channel); client
diagnostics are only produced in response to requests.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, TextIO, Tuple

from . import __version__
from . import agent_runtime
from .agent_runtime import (
    DEFAULT_MCP_PROTOCOL_VERSION,
    MCP_PROTOCOL_VERSIONS,
    AgentRuntime,
    capability_manifest,
    mcp_tool_descriptors,
)

__all__ = [
    "MCP_SERVER_NAME",
    "MCP_SERVER_VERSION",
    "McpServer",
    "RpcError",
    "main",
    "serve_stdio",
]

MCP_SERVER_NAME = "inspect-studio"
MCP_SERVER_VERSION = __version__

# JSON-RPC 2.0 error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
# MCP / application error codes
RESOURCE_NOT_FOUND = -32002

_LOG_LEVELS = (
    "debug",
    "info",
    "notice",
    "warning",
    "error",
    "critical",
    "alert",
    "emergency",
)

_INSTRUCTIONS = (
    "InspectStudio 测量路径规划工具集。调用顺序：set_detection_targets（可选）→ "
    "set_coverage_threshold（可选）→ run_plan → export_report。"
    "所有结果均为结构化 JSON；失败时返回 {status:'error', code, message, details}。"
)

_SERVER_CAPABILITIES = {
    "tools": {"listChanged": False},
    "resources": {"subscribe": False, "listChanged": False},
    "logging": {},
}


class RpcError(Exception):
    """A JSON-RPC error raised by a method handler."""

    def __init__(
        self,
        code: int,
        message: str,
        data: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.code = int(code)
        self.message = str(message)
        self.data = dict(data) if isinstance(data, Mapping) else None


def _valid_id(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    return isinstance(value, (str, int, float))


def _error_response(
    request_id: Any,
    code: int,
    message: str,
    data: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    error: Dict[str, Any] = {"code": int(code), "message": str(message)}
    if data is not None:
        error["data"] = dict(data)
    return {
        "jsonrpc": "2.0",
        "id": request_id if _valid_id(request_id) else None,
        "error": error,
    }


def _result_response(request_id: Any, result: Mapping[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": dict(result)}


def _tool_result_payload(result: Mapping[str, Any]) -> Dict[str, Any]:
    """Wraps a tool output in the MCP ``tools/call`` result shape."""
    is_error = str(result.get("status", "")) == "error"
    text = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)
    return {
        "content": [{"type": "text", "text": text}],
        "structuredContent": dict(result),
        "isError": is_error,
    }


class McpServer:
    """Protocol state machine for one MCP stdio session.

    Args:
        runtime: Shared :class:`AgentRuntime` (one per server process).
        interface_doc: Markdown file served as ``inspectstudio://docs/interface``.
    """

    def __init__(
        self,
        runtime: Optional[AgentRuntime] = None,
        *,
        interface_doc: Optional[str | Path] = None,
    ) -> None:
        self.runtime = runtime or AgentRuntime()
        self.interface_doc = (
            Path(interface_doc)
            if interface_doc is not None
            else Path(__file__).resolve().parents[2] / "docs" / "接口文档.md"
        )
        self.protocol_version = DEFAULT_MCP_PROTOCOL_VERSION
        self.client_info: Optional[Dict[str, Any]] = None
        self.initialized = False

    # -- resources --------------------------------------------------------
    def _resource_definitions(self) -> List[Dict[str, Any]]:
        resources: List[Dict[str, Any]] = [
            {
                "uri": "inspectstudio://contract/agent-tools",
                "name": "agent-tools",
                "title": "Agent 工具契约（D12）",
                "description": "冻结的 D12 工具 schema、副作用/幂等标记与错误码。",
                "mimeType": "application/json",
            },
            {
                "uri": "inspectstudio://contract/mcp-tools",
                "name": "mcp-tools",
                "title": "MCP 工具描述",
                "description": "与 MCP tools/list 同形的工具描述（inputSchema + annotations）。",
                "mimeType": "application/json",
            },
            {
                "uri": "inspectstudio://status",
                "name": "status",
                "title": "服务与运行时会话状态",
                "description": "服务版本、契约版本与当前会话（目标数、阈值、最近一次运行）。",
                "mimeType": "application/json",
            },
        ]
        if self.interface_doc.is_file():
            resources.append(
                {
                    "uri": "inspectstudio://docs/interface",
                    "name": "interface",
                    "title": "InspectStudio 接口文档",
                    "description": "CLI / Python API / Agent / MCP 接口文档（Markdown）。",
                    "mimeType": "text/markdown",
                }
            )
        return resources

    def _resource_contents(self, uri: str) -> Tuple[str, str]:
        if uri == "inspectstudio://contract/agent-tools":
            payload = capability_manifest()
            return "application/json", json.dumps(
                payload, ensure_ascii=False, sort_keys=True, indent=2
            )
        if uri == "inspectstudio://contract/mcp-tools":
            payload = {
                "protocol_versions": list(MCP_PROTOCOL_VERSIONS),
                "default_protocol_version": DEFAULT_MCP_PROTOCOL_VERSION,
                "tools": mcp_tool_descriptors(),
            }
            return "application/json", json.dumps(
                payload, ensure_ascii=False, sort_keys=True, indent=2
            )
        if uri == "inspectstudio://status":
            payload = {
                "server": {
                    "name": MCP_SERVER_NAME,
                    "version": MCP_SERVER_VERSION,
                    "protocol_version": self.protocol_version,
                    "initialized": self.initialized,
                    "client_info": self.client_info or {},
                },
                "state": self.runtime.describe_state(),
            }
            return "application/json", json.dumps(
                payload, ensure_ascii=False, sort_keys=True, indent=2
            )
        if uri == "inspectstudio://docs/interface" and self.interface_doc.is_file():
            return "text/markdown", self.interface_doc.read_text(encoding="utf-8")
        raise RpcError(
            RESOURCE_NOT_FOUND,
            f"resource not found: {uri!r}",
            {"uri": uri},
        )

    # -- methods ----------------------------------------------------------
    def _initialize(self, params: Mapping[str, Any]) -> Dict[str, Any]:
        requested = params.get("protocolVersion")
        version = (
            requested
            if isinstance(requested, str) and requested in MCP_PROTOCOL_VERSIONS
            else DEFAULT_MCP_PROTOCOL_VERSION
        )
        self.protocol_version = version
        client_info = params.get("clientInfo")
        self.client_info = dict(client_info) if isinstance(client_info, Mapping) else None
        self.initialized = True
        return {
            "protocolVersion": version,
            "capabilities": dict(_SERVER_CAPABILITIES),
            "serverInfo": {"name": MCP_SERVER_NAME, "version": MCP_SERVER_VERSION},
            "instructions": _INSTRUCTIONS,
        }

    def _call_tool(self, params: Mapping[str, Any]) -> Dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str) or not name:
            raise RpcError(INVALID_PARAMS, "tools/call requires a string 'name'")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            raise RpcError(INVALID_PARAMS, "tools/call 'arguments' must be an object")
        known = list(agent_runtime.RUNTIME_TOOL_NAMES)
        if name not in known:
            raise RpcError(
                INVALID_PARAMS,
                f"unknown tool {name!r}",
                {"name": name, "known": known},
            )
        try:
            result = self.runtime.call_tool(name, dict(arguments))
        except KeyError as exc:  # pragma: no cover - guarded by `known` above
            raise RpcError(INVALID_PARAMS, str(exc)) from exc
        return _tool_result_payload(result)

    def _dispatch(self, method: str, params: Mapping[str, Any]) -> Dict[str, Any]:
        if method == "initialize":
            return self._initialize(params)
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": mcp_tool_descriptors()}
        if method == "tools/call":
            return self._call_tool(params)
        if method == "resources/list":
            return {"resources": self._resource_definitions()}
        if method == "resources/read":
            uri = params.get("uri")
            if not isinstance(uri, str) or not uri:
                raise RpcError(INVALID_PARAMS, "resources/read requires a string 'uri'")
            mime, text = self._resource_contents(uri)
            return {"contents": [{"uri": uri, "mimeType": mime, "text": text}]}
        if method == "logging/setLevel":
            level = params.get("level")
            if level not in _LOG_LEVELS:
                raise RpcError(
                    INVALID_PARAMS,
                    f"logging/setLevel 'level' must be one of {list(_LOG_LEVELS)}",
                )
            return {}
        raise RpcError(
            METHOD_NOT_FOUND,
            f"method not found: {method!r}",
            {"method": method},
        )

    def handle_message(self, message: Any) -> Optional[Dict[str, Any]]:
        """Handles one decoded JSON-RPC message.

        Returns the response object, or ``None`` for notifications (a valid
        JSON-RPC message without ``id``).  Never raises for malformed input.
        """
        if isinstance(message, (list, tuple)):
            return _error_response(
                None,
                INVALID_REQUEST,
                "JSON-RPC batch requests are not supported",
            )
        if not isinstance(message, Mapping):
            return _error_response(
                None, INVALID_REQUEST, "JSON-RPC message must be an object"
            )
        has_id = "id" in message
        request_id = message.get("id")
        if message.get("jsonrpc") != "2.0":
            return _error_response(
                request_id if has_id else None,
                INVALID_REQUEST,
                "jsonrpc must be '2.0'",
            )
        method = message.get("method")
        if not isinstance(method, str) or not method:
            return _error_response(
                request_id if has_id else None,
                INVALID_REQUEST,
                "method must be a non-empty string",
            )
        raw_params = message.get("params")
        if raw_params is None:
            params: Mapping[str, Any] = {}
        elif isinstance(raw_params, Mapping):
            params = raw_params
        else:
            if not has_id:
                return None
            return _error_response(
                request_id,
                INVALID_PARAMS,
                "params must be an object",
            )
        # Notifications (no id): handle initialize-style bookkeeping silently.
        if not has_id:
            if method == "notifications/initialized":
                self.initialized = True
            return None
        try:
            result = self._dispatch(method, params)
        except RpcError as exc:
            return _error_response(request_id, exc.code, exc.message, exc.data)
        except Exception as exc:  # pragma: no cover - defensive boundary
            return _error_response(
                request_id,
                INTERNAL_ERROR,
                f"internal error: {type(exc).__name__}: {exc}",
            )
        return _result_response(request_id, result)


def _read_lines(stream: TextIO) -> Iterable[str]:
    buffer = getattr(stream, "buffer", None)
    if buffer is not None:
        for raw in buffer:
            yield raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        return
    for raw in stream:
        yield raw


def _write_line(stream: TextIO, text: str) -> None:
    buffer = getattr(stream, "buffer", None)
    if buffer is not None:
        buffer.write(text.encode("utf-8"))
        buffer.flush()
        return
    stream.write(text)
    try:
        stream.flush()
    except Exception:  # pragma: no cover - exotic stream without flush
        pass


def serve_stdio(
    stdin: Optional[TextIO] = None,
    stdout: Optional[TextIO] = None,
    *,
    runtime: Optional[AgentRuntime] = None,
) -> None:
    """Runs the MCP stdio loop until ``stdin`` reaches EOF."""
    input_stream = stdin if stdin is not None else sys.stdin
    output_stream = stdout if stdout is not None else sys.stdout
    server = McpServer(runtime=runtime)
    for raw_line in _read_lines(input_stream):
        line = str(raw_line).strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except (ValueError, TypeError) as exc:
            response: Optional[Dict[str, Any]] = _error_response(
                None, PARSE_ERROR, f"parse error: {exc}"
            )
        else:
            response = server.handle_message(message)
        if response is not None:
            _write_line(
                output_stream,
                json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n",
            )


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point for ``python -m inspect_studio.mcp_server``."""
    parser = argparse.ArgumentParser(
        prog="inspect-studio-mcp",
        description="InspectStudio MCP server (stdio, newline-delimited JSON-RPC 2.0).",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        metavar="DIR",
        help="directory for generated target specs and run artefacts (default: temp dir)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"inspect-studio-mcp {MCP_SERVER_VERSION}",
    )
    args = parser.parse_args(argv)
    serve_stdio(runtime=AgentRuntime(work_dir=args.work_dir))
    return 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())
