# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent / MCP execution adapter for the frozen D12 tool contract.

``inspect_studio.agent`` (decision D12) ships the *contract* only: it validates
arguments and its :func:`agent.execute` deliberately raises.  This module adds
the missing bridge to real work without changing that frozen surface:

* protocol-neutral **tool descriptors** for MCP (``inputSchema`` + annotations)
  and Anthropic/OpenAI function calling, all derived from ``agent.TOOL_SCHEMAS``;
* a deterministic :class:`AgentRuntime` session that maps the four contracted
  tools onto the existing offline CLI (``run``) and its artefacts, plus the
  target-spec v1.0 document consumed by ``--target-spec``;
* one structured error envelope for every failure (the same
  ``{status, code, message, details}`` shape as the CLI and the C++ kernel).

Nothing here imports ``inspect_core`` or any network/model package: the runtime
shells out to ``python -m inspect_studio.cli`` when a tool actually runs, so an
MCP client or an LLM tool loop can start without loading the planning kernel.

Contract versioning
-------------------
``agent.AGENT_CONTRACT_VERSION`` versions the tool schemas (owned by D12).
``RUNTIME_VERSION`` versions this adapter's behaviour (mapping rules, export
layout).  Both are exposed in every manifest/resource.
"""

from __future__ import annotations

import copy
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from . import agent

__all__ = [
    "RUNTIME_VERSION",
    "MCP_PROTOCOL_VERSIONS",
    "DEFAULT_MCP_PROTOCOL_VERSION",
    "RUNTIME_TOOL_NAMES",
    "AgentRuntime",
    "anthropic_tool_definitions",
    "capability_manifest",
    "clean_input_schema",
    "default_cli_runner",
    "mcp_tool_descriptors",
    "openai_tool_definitions",
]

#: Behaviour version of this adapter (bump on mapping/export changes).
RUNTIME_VERSION = "1.0.0"

#: MCP protocol revisions this server can speak, newest first.
MCP_PROTOCOL_VERSIONS: Tuple[str, ...] = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_MCP_PROTOCOL_VERSION = MCP_PROTOCOL_VERSIONS[0]

RUNTIME_TOOL_NAMES: Tuple[str, ...] = tuple(agent.AGENT_TOOL_ORDER)

_OVERRIDE_PATTERN = re.compile(r"^[a-z_]+(\.[A-Za-z0-9_]+)+=")
_SCREENSHOT_PATTERN = re.compile(r"^[A-Za-z0-9._-]+\.png$")
_ALLOWED_TARGET_KINDS = (
    "CAD_FACE",
    "CAD_HOLE",
    "CAD_POINT",
    "PCD_REGION",
    "PARAMETRIC",
)
_CAD_KINDS = ("CAD_FACE", "CAD_HOLE", "CAD_POINT")
_TOLERANCE_KEYS = ("position_tol_mm", "angular_tol_rad", "coverage_threshold")
_ARTIFACT_NAMES: Dict[str, str] = {
    "report": "report.json",
    "trajectory": "trajectory.json",
    "coverage": "coverage.json",
    "uncovered_points": "uncovered_points.json",
    "timing": "timing.json",
    "summary": "summary.md",
    "motion_timing": "motion_timing.json",
}
_DETERMINISTIC_ARTIFACTS = (
    "report.json",
    "trajectory.json",
    "coverage.json",
    "uncovered_points.json",
    "summary.md",
    "motion_timing.json",
)
_DEFAULT_FORMATS = ("json", "markdown")
_SUPPORTED_FORMATS = ("json", "markdown")
_RESERVED_FORMATS = ("csv",)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _error(
    code: str, message: str, details: Optional[Mapping[str, Any]] = None
) -> Dict[str, Any]:
    """Returns the shared structured error envelope."""
    return {
        "status": "error",
        "code": str(code),
        "message": str(message),
        "details": dict(details or {}),
    }


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _format_number(value: float) -> str:
    """Formats a float without scientific notation for CLI arguments."""
    return format(float(value), ".12g")


def _stderr_tail(text: str, limit: int = 1200) -> str:
    value = str(text or "")
    return value if len(value) <= limit else "..." + value[-limit:]


def clean_input_schema(parameters: Mapping[str, Any]) -> Dict[str, Any]:
    """Returns a copy of a tool parameter schema suitable for MCP/Anthropic.

    The frozen D12 schema carries ``$schema`` metadata; MCP clients expect the
    bare JSON Schema object in ``inputSchema``.  Everything else is preserved
    verbatim so the adapter cannot silently loosen validation.
    """
    schema = json.loads(json.dumps(parameters))
    schema.pop("$schema", None)
    return schema


def _tool_description(schema: Mapping[str, Any]) -> str:
    summary = str(schema.get("summary", "") or "").strip()
    description = str(schema.get("description", "") or "").strip()
    if summary and description:
        return f"{summary} {description}"
    return summary or description


# ---------------------------------------------------------------------------
# Protocol adapters (all derived from agent.TOOL_SCHEMAS)
# ---------------------------------------------------------------------------
def mcp_tool_descriptors() -> List[Dict[str, Any]]:
    """Returns the contracted tools in MCP ``tools/list`` descriptor shape.

    Each descriptor carries the MCP ``annotations`` hints mapped from the
    frozen ``side_effects`` / ``idempotent`` flags, so a host can auto-approve
    read-only calls (``set_detection_targets`` / ``set_coverage_threshold``).
    """
    tools: List[Dict[str, Any]] = []
    for name in agent.AGENT_TOOL_ORDER:
        schema = agent.get_schema(name)
        side_effects = bool(schema.get("side_effects", False))
        tools.append(
            {
                "name": schema["name"],
                "description": _tool_description(schema),
                "inputSchema": clean_input_schema(schema["parameters"]),
                "annotations": {
                    "title": str(schema.get("summary", schema["name"])),
                    "readOnlyHint": not side_effects,
                    "destructiveHint": False,
                    "idempotentHint": bool(schema.get("idempotent", False)),
                    "openWorldHint": False,
                },
            }
        )
    return tools


def anthropic_tool_definitions() -> List[Dict[str, Any]]:
    """Returns the tools in Anthropic ``tools`` (``input_schema``) shape."""
    definitions: List[Dict[str, Any]] = []
    for name in agent.AGENT_TOOL_ORDER:
        schema = agent.get_schema(name)
        definitions.append(
            {
                "name": schema["name"],
                "description": _tool_description(schema),
                "input_schema": clean_input_schema(schema["parameters"]),
            }
        )
    return definitions


def openai_tool_definitions() -> List[Dict[str, Any]]:
    """Returns the OpenAI function-calling definitions (delegates to D12)."""
    return agent.openai_tool_definitions()


def capability_manifest() -> Dict[str, Any]:
    """One machine-readable manifest shared by docs, MCP resources and tools."""
    tools: List[Dict[str, Any]] = []
    for name in agent.AGENT_TOOL_ORDER:
        schema = agent.get_schema(name)
        tools.append(
            {
                "name": schema["name"],
                "summary": schema.get("summary", ""),
                "description": schema.get("description", ""),
                "side_effects": bool(schema.get("side_effects", False)),
                "idempotent": bool(schema.get("idempotent", False)),
                "errors": list(schema.get("errors", [])),
                "parameters": clean_input_schema(schema["parameters"]),
                "returns": schema.get("returns", {}),
            }
        )
    return {
        "kind": "inspect_studio.agent_manifest",
        "schema_version": "1.0",
        "contract_version": agent.AGENT_CONTRACT_VERSION,
        "runtime_version": RUNTIME_VERSION,
        "mcp_protocol_versions": list(MCP_PROTOCOL_VERSIONS),
        "tools": tools,
    }


# ---------------------------------------------------------------------------
# Runtime session
# ---------------------------------------------------------------------------
def default_cli_runner(
    argv: Sequence[str], timeout_s: float
) -> Tuple[int, str, str]:
    """Runs ``python -m inspect_studio.cli <argv>`` in a child process.

    The child process is used (rather than calling ``cli.main`` in-process)
    because the CLI owns process-wide stdout protection for Open3D banners and
    a host/agent loop must keep its own stdout clean.
    """
    process = subprocess.run(
        [sys.executable, "-m", "inspect_studio.cli", *[str(item) for item in argv]],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=float(timeout_s),
    )
    return int(process.returncode), str(process.stdout or ""), str(process.stderr or "")


class AgentRuntime:
    """Stateful, deterministic executor for the four D12 agent tools.

    State lives in this object only (no globals, no network):

    * detection targets prepared by ``set_detection_targets`` (serialised to a
      target-spec v1.0 document passed to the CLI via ``--target-spec``);
    * the coverage threshold set by ``set_coverage_threshold``;
    * the last successful ``run_plan`` report and its artefact directory, used
      by ``export_report``.

    Args:
        work_dir: Directory for generated target specs and run artefacts.
            ``None`` creates a private temporary directory on first use.
        cli_runner: Injectable ``(argv, timeout_s) -> (exit_code, stdout, stderr)``
            hook; defaults to :func:`default_cli_runner`.
        timeout_s: Wall-clock limit for one CLI run.
    """

    def __init__(
        self,
        *,
        work_dir: Optional[str | Path] = None,
        cli_runner: Optional[Callable[[Sequence[str], float], Tuple[int, str, str]]] = None,
        timeout_s: float = 900.0,
    ) -> None:
        self.work_dir: Optional[Path] = Path(work_dir) if work_dir is not None else None
        self.cli_runner = cli_runner or default_cli_runner
        self.timeout_s = float(timeout_s)
        self._targets: List[Dict[str, Any]] = []
        self._target_spec_path: Optional[Path] = None
        self.coverage_threshold: Optional[float] = None
        self.per_target_coverage: Dict[str, float] = {}
        self.last_run: Optional[Dict[str, Any]] = None
        self._run_seq = 0
        self._prepared_work_dir = False

    # -- session helpers -------------------------------------------------
    def _ensure_work_dir(self) -> Path:
        if self.work_dir is None:
            self.work_dir = Path(tempfile.mkdtemp(prefix="inspect-studio-agent-"))
        elif not self._prepared_work_dir:
            self.work_dir.mkdir(parents=True, exist_ok=True)
        self._prepared_work_dir = True
        return self.work_dir

    def describe_state(self) -> Dict[str, Any]:
        """Small JSON-safe snapshot of the session (for status resources)."""
        last: Optional[Dict[str, Any]] = None
        if self.last_run is not None:
            report = self.last_run.get("report") or {}
            last = {
                "ok": bool(self.last_run.get("ok")),
                "out_dir": self.last_run.get("out_dir", ""),
                "status": report.get("status", ""),
                "plan_version": report.get("plan_version", ""),
                "artifacts": list(self.last_run.get("artifacts") or []),
            }
        return {
            "contract_version": agent.AGENT_CONTRACT_VERSION,
            "runtime_version": RUNTIME_VERSION,
            "work_dir": str(self.work_dir) if self.work_dir is not None else "",
            "target_count": len(self._targets),
            "target_ids": [str(item.get("id", "")) for item in self._targets],
            "coverage_threshold": self.coverage_threshold,
            "per_target_coverage": dict(sorted(self.per_target_coverage.items())),
            "last_run": last,
        }

    # -- tool entry points -----------------------------------------------
    def call_tool(
        self, name: str, arguments: Optional[Mapping[str, Any]] = None
    ) -> Dict[str, Any]:
        """Validates and executes one contracted tool.

        Unknown tool names raise :class:`KeyError` (a caller bug, mapped by the
        MCP server to JSON-RPC ``-32602``).  Everything else returns a JSON
        object: the declared success payload or the shared error envelope.
        """
        if name not in agent.TOOL_SCHEMAS:
            raise KeyError(
                f"unknown agent tool {name!r}; known tools: {list(agent.AGENT_TOOL_ORDER)}"
            )
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            return _error(
                "CONFIG_INVALID",
                "tool arguments must be a JSON object",
                {"tool": name, "violations": ["arguments: expected object"]},
            )
        violations = list(agent.validate_arguments(name, arguments))
        violations.extend(self._deep_violations(name, arguments))
        if violations:
            return _error(
                "CONFIG_INVALID",
                f"invalid arguments for tool {name!r}",
                {"tool": name, "violations": sorted(set(violations))},
            )
        handler = getattr(self, f"_tool_{name}", None)
        if not callable(handler):  # pragma: no cover - guarded by TOOL_SCHEMAS
            return _error("INTERNAL", f"tool {name!r} has no runtime handler")
        try:
            result = handler(dict(arguments))
        except Exception as exc:  # pragma: no cover - defensive boundary
            return _error(
                "INTERNAL",
                f"{type(exc).__name__}: {exc}",
                {"tool": name, "stage": "agent_runtime.call_tool"},
            )
        return result if isinstance(result, dict) else {"value": result}

    # -- deep argument checks (agent.validate_arguments is intentionally shallow)
    def _deep_violations(self, name: str, arguments: Mapping[str, Any]) -> List[str]:
        violations: List[str] = []
        if name == "run_plan":
            config_dir = arguments.get("config_dir")
            if config_dir is not None and (
                not isinstance(config_dir, str) or not config_dir.strip()
            ):
                violations.append("config_dir: must be a non-empty string")
            overrides = arguments.get("overrides")
            if isinstance(overrides, (list, tuple)):
                for index, item in enumerate(overrides):
                    if not isinstance(item, str):
                        violations.append(
                            f"overrides[{index}]: expected string, got {type(item).__name__}"
                        )
                    elif not _OVERRIDE_PATTERN.match(item):
                        violations.append(
                            f"overrides[{index}]: {item!r} does not match ROOT.PATH=VALUE"
                        )
        elif name == "export_report":
            out_dir = arguments.get("out_dir")
            if not isinstance(out_dir, str) or not out_dir.strip():
                violations.append("out_dir: must be a non-empty string")
            screenshot_name = arguments.get("screenshot_name")
            if screenshot_name is not None and (
                not isinstance(screenshot_name, str)
                or not _SCREENSHOT_PATTERN.match(screenshot_name)
                or ".." in screenshot_name
            ):
                violations.append(
                    "screenshot_name: must match ^[A-Za-z0-9._-]+\\.png$ without '..'"
                )
            formats = arguments.get("formats")
            if formats is not None:
                if not isinstance(formats, (list, tuple)) or not formats:
                    violations.append("formats: must be a non-empty array")
                else:
                    for index, item in enumerate(formats):
                        if not isinstance(item, str) or item not in (
                            _SUPPORTED_FORMATS + _RESERVED_FORMATS
                        ):
                            violations.append(
                                f"formats[{index}]: {item!r} is not one of "
                                f"{list(_SUPPORTED_FORMATS + _RESERVED_FORMATS)}"
                            )
        elif name == "set_coverage_threshold":
            per_target = arguments.get("per_target_coverage")
            if per_target is not None:
                if not isinstance(per_target, (list, tuple)):
                    violations.append("per_target_coverage: must be an array")
                else:
                    seen: set = set()
                    for index, item in enumerate(per_target):
                        if not isinstance(item, Mapping):
                            violations.append(
                                f"per_target_coverage[{index}]: expected object"
                            )
                            continue
                        target_id = item.get("target_id")
                        if not isinstance(target_id, str) or not target_id.strip():
                            violations.append(
                                f"per_target_coverage[{index}].target_id: must be a non-empty string"
                            )
                        elif target_id in seen:
                            violations.append(
                                f"per_target_coverage[{index}].target_id: duplicate {target_id!r}"
                            )
                        else:
                            seen.add(target_id)
                        threshold = item.get("threshold")
                        if not _is_number(threshold) or not (
                            0.0 < float(threshold) <= 1.0
                        ):
                            violations.append(
                                f"per_target_coverage[{index}].threshold: must be a number in (0, 1]"
                            )
                        extra = sorted(
                            key
                            for key in item
                            if key not in ("target_id", "threshold")
                        )
                        if extra:
                            violations.append(
                                f"per_target_coverage[{index}]: unknown key(s) {extra}"
                            )
        return violations

    # -- set_detection_targets -------------------------------------------
    def _tool_set_detection_targets(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        source_kind = str(arguments.get("source_kind", "")).strip()
        replace = bool(arguments.get("replace_existing", True))
        base = [] if replace else [copy.deepcopy(item) for item in self._targets]
        seen = {str(item.get("id", "")) for item in base}
        accepted: List[str] = []
        rejected: List[Dict[str, str]] = []
        for index, item in enumerate(arguments.get("targets") or ()):
            if not isinstance(item, Mapping):
                rejected.append(
                    {"id": f"#{index}", "reason": "target must be a JSON object"}
                )
                continue
            raw_id = item.get("id")
            target_id = raw_id.strip() if isinstance(raw_id, str) else ""
            if not target_id:
                rejected.append(
                    {"id": f"#{index}", "reason": "id must be a non-empty string"}
                )
                continue
            if len(target_id) > 128:
                rejected.append(
                    {"id": target_id[:32], "reason": "id exceeds 128 characters"}
                )
                continue
            if target_id in seen:
                rejected.append(
                    {"id": target_id, "reason": "duplicate target id"}
                )
                continue
            spec_item, reason = self._convert_target(item, target_id, source_kind)
            if reason is not None:
                rejected.append({"id": target_id, "reason": reason})
                continue
            seen.add(target_id)
            base.append(spec_item)
            accepted.append(target_id)
        self._targets = base
        return {"accepted_target_ids": accepted, "rejected": rejected}

    def _convert_target(
        self, item: Mapping[str, Any], target_id: str, source_kind: str
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        raw_kind = item.get("kind")
        kind = raw_kind.strip().upper() if isinstance(raw_kind, str) else ""
        if kind not in _ALLOWED_TARGET_KINDS:
            return None, (
                f"kind must be one of {list(_ALLOWED_TARGET_KINDS)}, got {raw_kind!r}"
            )
        tolerance, reason = self._convert_tolerance(item.get("tolerance"))
        if reason is not None:
            return None, reason
        try:
            positions = self._convert_points(item.get("positions_mm"), "positions_mm")
        except ValueError as exc:
            if source_kind == "point_cloud_region" or item.get("positions_mm") is not None:
                return None, str(exc)
            positions = []
        if source_kind == "point_cloud_region":
            if not positions:
                return None, "point_cloud_region requires a non-empty positions_mm array"
            spec: Dict[str, Any] = {
                "id": target_id,
                "source_kind": "point_cloud_region",
                "kind": kind,
                "points_mm": positions,
            }
            raw_normals = item.get("normals")
            if raw_normals is not None:
                try:
                    normals = self._convert_points(raw_normals, "normals")
                except ValueError as exc:
                    return None, str(exc)
                if len(normals) != len(positions):
                    return None, "normals length must match positions_mm"
                spec["normals"] = normals
            if tolerance:
                spec["tolerance"] = tolerance
            return spec, None
        if source_kind == "cad_face":
            if kind not in _CAD_KINDS:
                return None, (
                    f"cad_face targets require kind in {list(_CAD_KINDS)}, got {kind!r}"
                )
            raw_feature_ids = item.get("feature_ids")
            if raw_feature_ids:
                return None, (
                    "cad_face feature_ids cannot be resolved without CAD geometry in the "
                    "D12 schema; supply positions_mm instead"
                )
            if not positions:
                return None, "cad_face requires a non-empty positions_mm array"
            spec = {
                "id": target_id,
                "source_kind": "cad_face",
                "kind": kind,
                "support_points_mm": positions,
            }
            raw_normals = item.get("normals")
            if raw_normals is not None:
                try:
                    normals = self._convert_points(raw_normals, "normals")
                except ValueError as exc:
                    return None, str(exc)
                if len(normals) != 1:
                    return None, (
                        "cad_face accepts at most one normal (normal_hint); got "
                        f"{len(normals)}"
                    )
                spec["normal_hint"] = normals[0]
            if tolerance:
                spec["tolerance"] = tolerance
            return spec, None
        # source_kind == "parametric_feature"
        return None, (
            "parametric_feature targets need shape/origin_mm/axis, which the frozen "
            "D12 target schema does not carry; use point_cloud_region or cad_face "
            "with positions_mm"
        )

    @staticmethod
    def _convert_points(value: Any, field: str) -> List[List[float]]:
        if value is None:
            return []
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{field} must be an array of 3-vectors")
        points: List[List[float]] = []
        for index, point in enumerate(value):
            if not isinstance(point, (list, tuple)) or len(point) != 3:
                raise ValueError(f"{field}[{index}] must be a 3-vector")
            converted: List[float] = []
            for component in point:
                if not _is_number(component):
                    raise ValueError(
                        f"{field}[{index}] contains a non-numeric or non-finite component"
                    )
                converted.append(float(component))
            points.append(converted)
        return points

    @staticmethod
    def _convert_tolerance(value: Any) -> Tuple[Optional[Dict[str, float]], Optional[str]]:
        if value is None:
            return None, None
        if not isinstance(value, Mapping):
            return None, "tolerance must be an object"
        extra = sorted(key for key in value if key not in _TOLERANCE_KEYS)
        if extra:
            return None, f"tolerance has unknown key(s): {extra}"
        converted: Dict[str, float] = {}
        for key in _TOLERANCE_KEYS:
            if key not in value:
                continue
            raw = value[key]
            if not _is_number(raw) or float(raw) <= 0.0:
                return None, f"tolerance.{key} must be a positive finite number"
            number = float(raw)
            if key == "coverage_threshold" and number > 1.0:
                return None, "tolerance.coverage_threshold must be in (0, 1]"
            converted[key] = number
        return converted or None, None

    # -- set_coverage_threshold ------------------------------------------
    def _tool_set_coverage_threshold(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        self.coverage_threshold = float(arguments["target_coverage"])
        entries = arguments.get("per_target_coverage") or []
        mapping: Dict[str, float] = {}
        for item in entries:
            mapping[str(item["target_id"]).strip()] = float(item["threshold"])
        self.per_target_coverage = mapping
        payload: Dict[str, Any] = {"target_coverage": self.coverage_threshold}
        if entries:
            payload["per_target_coverage"] = [
                {
                    "target_id": str(item["target_id"]).strip(),
                    "threshold": float(item["threshold"]),
                }
                for item in entries
            ]
        return payload

    # -- run_plan ---------------------------------------------------------
    def build_run_argv(
        self,
        arguments: Mapping[str, Any],
        *,
        target_spec_path: Optional[Path] = None,
        out_dir: Optional[Path] = None,
    ) -> List[str]:
        """Translates validated ``run_plan`` arguments into CLI ``run`` argv."""
        argv: List[str] = ["run"]
        config_dir = arguments.get("config_dir")
        if config_dir:
            argv.extend(["--config", str(Path(str(config_dir)) / "cell.json")])
        if arguments.get("fidelity") is not None:
            argv.extend(["--fidelity", str(arguments["fidelity"])])
        if arguments.get("backend") is not None:
            argv.extend(["--backend", str(arguments["backend"])])
        if arguments.get("verify_cuda"):
            argv.append("--verify-cuda")
        if arguments.get("sensor") is not None:
            argv.extend(["--sensor", str(arguments["sensor"])])
        if arguments.get("seed") is not None:
            argv.extend(["--set", f"cell.seed={int(arguments['seed'])}"])
        for override in arguments.get("overrides") or ():
            argv.extend(["--set", str(override)])
        if self.coverage_threshold is not None:
            argv.extend(["--target-coverage", _format_number(self.coverage_threshold)])
        if target_spec_path is not None:
            argv.extend(["--target-spec", str(target_spec_path)])
        if out_dir is not None:
            argv.extend(["--out", str(out_dir)])
        argv.append("--headless")
        return argv

    def _targets_document(self) -> Dict[str, Any]:
        targets: List[Dict[str, Any]] = []
        for stored in self._targets:
            item = copy.deepcopy(stored)
            target_id = str(item.get("id", ""))
            if target_id in self.per_target_coverage:
                tolerance = dict(item.get("tolerance") or {})
                tolerance["coverage_threshold"] = float(
                    self.per_target_coverage[target_id]
                )
                item["tolerance"] = tolerance
            targets.append(item)
        return {"schema_version": "1.0", "targets": targets}

    def _write_target_spec(self) -> Optional[Path]:
        document = self._targets_document()
        if not document["targets"]:
            if self._target_spec_path is not None:
                try:
                    self._target_spec_path.unlink()
                except OSError:  # pragma: no cover - best effort cleanup
                    pass
            self._target_spec_path = None
            return None
        if self._target_spec_path is None:
            self._target_spec_path = self._ensure_work_dir() / "target_spec.json"
        text = (
            json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        )
        self._target_spec_path.write_text(text, encoding="utf-8")
        return self._target_spec_path

    def _tool_run_plan(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        work_dir = self._ensure_work_dir()
        self._run_seq += 1
        run_dir = work_dir / "runs" / f"run-{self._run_seq:04d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        target_spec_path = self._write_target_spec()
        argv = self.build_run_argv(
            arguments, target_spec_path=target_spec_path, out_dir=run_dir
        )
        try:
            exit_code, stdout_text, stderr_text = self.cli_runner(argv, self.timeout_s)
        except Exception as exc:
            self.last_run = None
            return _error(
                "INTERNAL",
                f"CLI execution failed: {type(exc).__name__}: {exc}",
                {
                    "stage": "agent_runtime.run_plan",
                    "argv": argv,
                    "stderr_tail": _stderr_tail(str(exc)),
                },
            )
        parsed: Any = None
        if str(stdout_text or "").strip():
            try:
                parsed = json.loads(stdout_text)
            except (TypeError, ValueError):
                parsed = None
        if not isinstance(parsed, Mapping):
            self.last_run = None
            return _error(
                "INTERNAL",
                "CLI produced no parseable JSON document",
                {
                    "stage": "agent_runtime.run_plan",
                    "exit_code": int(exit_code),
                    "argv": argv,
                    "stderr_tail": _stderr_tail(stderr_text),
                },
            )
        if int(exit_code) != 0 or str(parsed.get("status", "")) == "error":
            self.last_run = None
            if str(parsed.get("status", "")) == "error":
                return {
                    "status": "error",
                    "code": str(parsed.get("code", "INTERNAL")),
                    "message": str(parsed.get("message", "")),
                    "details": dict(parsed.get("details") or {}),
                }
            return _error(
                "INTERNAL",
                f"CLI exited with code {int(exit_code)} without an error envelope",
                {
                    "stage": "agent_runtime.run_plan",
                    "exit_code": int(exit_code),
                    "argv": argv,
                    "stderr_tail": _stderr_tail(stderr_text),
                },
            )
        report = dict(parsed)
        self.last_run = {
            "ok": True,
            "report": report,
            "out_dir": str(run_dir),
            "artifacts": sorted(
                path.name for path in run_dir.iterdir() if path.is_file()
            ),
            "argv": argv,
        }
        return report

    # -- export_report ----------------------------------------------------
    def _tool_export_report(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        formats = list(arguments.get("formats") or _DEFAULT_FORMATS)
        reserved = [item for item in formats if item in _RESERVED_FORMATS]
        if reserved:
            return _error(
                "CONFIG_INVALID",
                f"export format(s) {reserved} are reserved and not implemented in this build",
                {"field": "formats", "supported": list(_SUPPORTED_FORMATS)},
            )
        if self.last_run is None or not self.last_run.get("ok"):
            return _error(
                "CONFIG_INVALID",
                "no prior run_plan result to export; call run_plan first",
                {"stage": "agent_runtime.export_report"},
            )
        source_dir = Path(str(self.last_run.get("out_dir", "")))
        if not source_dir.is_dir():
            return _error(
                "CONFIG_INVALID",
                f"previous run directory is gone: {source_dir}",
                {"stage": "agent_runtime.export_report"},
            )
        out_dir = Path(str(arguments["out_dir"]))
        out_dir.mkdir(parents=True, exist_ok=True)
        artifact_paths: Dict[str, str] = {}
        deterministic: List[str] = []
        for logical, filename in _ARTIFACT_NAMES.items():
            if filename == "summary.md" and "markdown" not in formats:
                continue
            source = source_dir / filename
            if not source.is_file():
                continue
            destination = out_dir / filename
            if source.resolve() != destination.resolve():
                shutil.copyfile(source, destination)
            artifact_paths[logical] = filename
            if filename in _DETERMINISTIC_ARTIFACTS:
                deterministic.append(filename)
        payload: Dict[str, Any] = {
            "artifact_paths": artifact_paths,
            "deterministic_artifacts": deterministic,
        }
        if bool(arguments.get("include_screenshot", False)):
            screenshot_source = source_dir / "scene.png"
            if not screenshot_source.is_file():
                return _error(
                    "CONFIG_INVALID",
                    "the previous run produced no scene.png to export",
                    {"stage": "agent_runtime.export_report"},
                )
            screenshot_name = str(arguments.get("screenshot_name") or "scene.png")
            screenshot_target = out_dir / screenshot_name
            if screenshot_source.resolve() != screenshot_target.resolve():
                shutil.copyfile(screenshot_source, screenshot_target)
            payload["screenshot_path"] = screenshot_name
        return payload
