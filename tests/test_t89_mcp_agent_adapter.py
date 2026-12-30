# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent / MCP adapter tests (interface contract v1.0, runtime v1.0.0).

Covers the three layers added for MCP/agent readiness without touching the
frozen D12 contract in ``inspect_studio.agent``:

* protocol-neutral tool descriptors (MCP / Anthropic / OpenAI manifest);
* :class:`AgentRuntime` mapping the four D12 tools onto the offline CLI;
* :class:`McpServer` JSON-RPC 2.0 stdio framing and error mapping.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from inspect_studio import agent, agent_runtime, cli, mcp_server

ROOT = Path(__file__).resolve().parents[1]

TOOLS = (
    "set_detection_targets",
    "set_coverage_threshold",
    "run_plan",
    "export_report",
)

ARTIFACT_FILES = (
    "report.json",
    "trajectory.json",
    "coverage.json",
    "uncovered_points.json",
    "timing.json",
    "summary.md",
    "motion_timing.json",
    "scene.png",
)


class _FakeRunner:
    """Deterministic stand-in for ``python -m inspect_studio.cli run``."""

    def __init__(
        self,
        *,
        report=None,
        exit_code=0,
        stdout=None,
        stderr="fake-stderr",
        artifacts=ARTIFACT_FILES,
        error_payload=None,
        raises=None,
    ) -> None:
        self.report = (
            dict(report)
            if report is not None
            else {
                "status": "ok",
                "schema_version": "1.0",
                "backend": "cpu",
                "fidelity": {"level": "mid"},
                "trajectory": {"valid": True},
            }
        )
        self.exit_code = int(exit_code)
        self.stdout = stdout
        self.stderr = stderr
        self.artifacts = tuple(artifacts)
        self.error_payload = error_payload
        self.raises = raises
        self.calls = []

    def __call__(self, argv, timeout_s):
        self.calls.append((list(argv), float(timeout_s)))
        if self.raises is not None:
            raise self.raises
        if self.error_payload is not None:
            return self.exit_code, json.dumps(self.error_payload, ensure_ascii=False), self.stderr
        if "--out" in argv:
            out_dir = Path(argv[argv.index("--out") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            for name in self.artifacts:
                (out_dir / name).write_text("{\"fake\": true}\n", encoding="utf-8")
        if self.stdout is not None:
            return self.exit_code, self.stdout, self.stderr
        return self.exit_code, json.dumps(self.report, ensure_ascii=False), self.stderr


def _runtime(tmp_path, **runner_kwargs):
    runner = _FakeRunner(**runner_kwargs)
    runtime = agent_runtime.AgentRuntime(work_dir=tmp_path / "work", cli_runner=runner)
    return runtime, runner


# ---------------------------------------------------------------------------
# 1. Protocol adapters / manifest
# ---------------------------------------------------------------------------
def test_mcp_descriptors_preserve_the_frozen_contract_order_and_schema():
    descriptors = agent_runtime.mcp_tool_descriptors()
    assert [item["name"] for item in descriptors] == list(TOOLS)
    for item in descriptors:
        schema = agent.get_schema(item["name"])
        assert item["inputSchema"]["type"] == "object"
        assert "$schema" not in item["inputSchema"]
        assert item["inputSchema"]["required"] == schema["parameters"]["required"]
        assert set(item["inputSchema"]["properties"]) == set(
            schema["parameters"]["properties"]
        )
        assert item["description"].startswith(schema["summary"])
        assert json.loads(json.dumps(item, ensure_ascii=False)) == item


def test_mcp_annotations_follow_side_effect_and_idempotency_flags():
    by_name = {item["name"]: item for item in agent_runtime.mcp_tool_descriptors()}
    for name, item in by_name.items():
        schema = agent.get_schema(name)
        annotations = item["annotations"]
        assert annotations["readOnlyHint"] is (not schema["side_effects"])
        assert annotations["destructiveHint"] is False
        assert annotations["idempotentHint"] is schema["idempotent"]
        assert annotations["openWorldHint"] is False
        assert annotations["title"] == schema["summary"]
    assert by_name["set_detection_targets"]["annotations"]["readOnlyHint"] is True
    assert by_name["set_coverage_threshold"]["annotations"]["readOnlyHint"] is True
    assert by_name["run_plan"]["annotations"]["readOnlyHint"] is False
    assert by_name["export_report"]["annotations"]["readOnlyHint"] is False


def test_openai_and_anthropic_adapters_share_one_contract():
    openai_defs = agent_runtime.openai_tool_definitions()
    assert [item["function"]["name"] for item in openai_defs] == list(TOOLS)
    anthropic = agent_runtime.anthropic_tool_definitions()
    assert [item["name"] for item in anthropic] == list(TOOLS)
    for item in anthropic:
        assert item["input_schema"]["type"] == "object"
        assert "$schema" not in item["input_schema"]
        assert item["description"]


def test_capability_manifest_versions_and_tools_are_consistent():
    manifest = agent_runtime.capability_manifest()
    assert manifest["kind"] == "inspect_studio.agent_manifest"
    assert manifest["contract_version"] == agent.AGENT_CONTRACT_VERSION
    assert manifest["runtime_version"] == agent_runtime.RUNTIME_VERSION
    assert manifest["mcp_protocol_versions"] == list(
        agent_runtime.MCP_PROTOCOL_VERSIONS
    )
    assert [tool["name"] for tool in manifest["tools"]] == list(TOOLS)
    for tool in manifest["tools"]:
        schema = agent.get_schema(tool["name"])
        assert tool["errors"] == schema["errors"]
        assert tool["parameters"] == agent_runtime.clean_input_schema(
            schema["parameters"]
        )


# ---------------------------------------------------------------------------
# 2. Runtime: validation and argument mapping
# ---------------------------------------------------------------------------
def test_runtime_rejects_bad_arguments_before_running_the_cli(tmp_path):
    runtime, runner = _runtime(tmp_path)
    result = runtime.call_tool(
        "set_coverage_threshold", {"target_coverage": 1.5, "extra": True}
    )
    assert result["status"] == "error"
    assert result["code"] == "CONFIG_INVALID"
    assert result["details"]["tool"] == "set_coverage_threshold"
    violations = " ".join(result["details"]["violations"])
    assert "target_coverage" in violations and "extra" in violations

    result = runtime.call_tool(
        "set_coverage_threshold",
        {
            "target_coverage": 0.9,
            "per_target_coverage": [{"target_id": "A", "threshold": 0.0}],
        },
    )
    assert result["status"] == "error"
    assert "threshold" in " ".join(result["details"]["violations"])

    result = runtime.call_tool(
        "run_plan", {"overrides": ["not-an-override"], "config_dir": ""}
    )
    assert result["status"] == "error"
    violations = " ".join(result["details"]["violations"])
    assert "overrides[0]" in violations and "config_dir" in violations

    result = runtime.call_tool(
        "export_report", {"out_dir": "   "}
    )
    assert result["status"] == "error"
    assert "out_dir" in " ".join(result["details"]["violations"])

    result = runtime.call_tool(
        "export_report", {"out_dir": "out", "screenshot_name": "../x.png"}
    )
    assert result["status"] == "error"
    assert "screenshot_name" in " ".join(result["details"]["violations"])

    result = runtime.call_tool("run_plan", ["not", "an", "object"])
    assert result["status"] == "error"
    assert result["code"] == "CONFIG_INVALID"
    assert runner.calls == []

    with pytest.raises(KeyError):
        runtime.call_tool("do_everything", {})


def test_set_detection_targets_maps_to_valid_target_spec_document(tmp_path):
    from inspect_studio import target_spec

    runtime, _runner = _runtime(tmp_path)
    payload = {
        "source_kind": "point_cloud_region",
        "targets": [
            {
                "id": "roi-A",
                "kind": "PCD_REGION",
                "positions_mm": [[0, 0, 10], [10, 0, 10]],
                "normals": [[0, 0, 1], [0, 0, 1]],
                "tolerance": {
                    "position_tol_mm": 0.05,
                    "angular_tol_rad": 0.3,
                    "coverage_threshold": 0.8,
                },
            },
            {"id": "bad-kind", "kind": "NOPE", "positions_mm": [[0, 0, 0]]},
            {"id": "missing-points", "kind": "PCD_REGION"},
            {"id": "roi-A", "kind": "PCD_REGION", "positions_mm": [[0, 0, 0]]},
        ],
        "replace_existing": True,
    }
    result = runtime.call_tool("set_detection_targets", payload)
    assert result["accepted_target_ids"] == ["roi-A"]
    rejected = {item["id"]: item["reason"] for item in result["rejected"]}
    assert "bad-kind" in rejected and "NOPE" in rejected["bad-kind"]
    assert "missing-points" in rejected
    assert "duplicate" in rejected["roi-A"]

    runtime.call_tool("run_plan", {})
    spec_path = tmp_path / "work" / "target_spec.json"
    assert spec_path.is_file()
    document = target_spec.load_target_spec(spec_path)
    assert document["schema_version"] == "1.0"
    assert document["targets"][0]["source_kind"] == "point_cloud_region"
    assert document["targets"][0]["points_mm"] == [[0.0, 0.0, 10.0], [10.0, 0.0, 10.0]]
    assert document["targets"][0]["normals"] == [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    assert document["targets"][0]["tolerance"]["coverage_threshold"] == 0.8
    # The generated document is accepted by the real kernel adapters.
    targets, datasets = target_spec.build_targets_from_spec(document, 42)
    assert len(targets) == 1 and len(datasets) == 1
    assert datasets[0]["id"] == "roi-A"


def test_set_detection_targets_replace_append_and_cad_face_mapping(tmp_path):
    from inspect_studio import target_spec

    runtime, _runner = _runtime(tmp_path)
    first = runtime.call_tool(
        "set_detection_targets",
        {
            "source_kind": "cad_face",
            "targets": [
                {
                    "id": "face-1",
                    "kind": "CAD_FACE",
                    "positions_mm": [[1, 2, 3], [4, 5, 6]],
                    "normals": [[0, 0, 1]],
                }
            ],
        },
    )
    assert first["accepted_target_ids"] == ["face-1"]
    second = runtime.call_tool(
        "set_detection_targets",
        {
            "source_kind": "cad_face",
            "targets": [
                {"id": "face-2", "kind": "CAD_HOLE", "positions_mm": [[0, 0, 0]]}
            ],
            "replace_existing": False,
        },
    )
    assert second["accepted_target_ids"] == ["face-2"]
    third = runtime.call_tool(
        "set_detection_targets",
        {
            "source_kind": "cad_face",
            "targets": [{"id": "face-1", "kind": "CAD_FACE", "positions_mm": [[0, 0, 0]]}],
            "replace_existing": False,
        },
    )
    assert third["accepted_target_ids"] == []
    assert "duplicate" in third["rejected"][0]["reason"]
    # replace_existing=True drops the earlier two targets.
    replaced = runtime.call_tool(
        "set_detection_targets",
        {
            "source_kind": "cad_face",
            "targets": [
                {"id": "face-3", "kind": "CAD_POINT", "positions_mm": [[0, 0, 0]]}
            ],
        },
    )
    assert replaced["accepted_target_ids"] == ["face-3"]

    runtime.call_tool("run_plan", {})
    document = target_spec.load_target_spec(tmp_path / "work" / "target_spec.json")
    assert [item["id"] for item in document["targets"]] == ["face-3"]
    assert document["targets"][0]["kind"] == "CAD_POINT"
    assert document["targets"][0]["support_points_mm"] == [[0.0, 0.0, 0.0]]

    # cad_face with feature_ids / parametric without geometry are rejected
    # explicitly instead of producing a silently wrong target.
    rejected = runtime.call_tool(
        "set_detection_targets",
        {
            "source_kind": "cad_face",
            "targets": [
                {
                    "id": "fid",
                    "kind": "CAD_FACE",
                    "feature_ids": ["F001"],
                }
            ],
        },
    )
    assert rejected["accepted_target_ids"] == []
    assert "feature_ids" in rejected["rejected"][0]["reason"]
    parametric = runtime.call_tool(
        "set_detection_targets",
        {
            "source_kind": "parametric_feature",
            "targets": [{"id": "p", "kind": "PARAMETRIC"}],
        },
    )
    assert parametric["accepted_target_ids"] == []
    assert "parametric_feature" in parametric["rejected"][0]["reason"]


def test_per_target_coverage_is_written_into_the_target_spec(tmp_path):
    runtime, runner = _runtime(tmp_path)
    runtime.call_tool(
        "set_detection_targets",
        {
            "source_kind": "point_cloud_region",
            "targets": [
                {
                    "id": "A",
                    "kind": "PCD_REGION",
                    "positions_mm": [[0, 0, 0]],
                },
                {
                    "id": "B",
                    "kind": "PCD_REGION",
                    "positions_mm": [[1, 0, 0]],
                },
            ],
        },
    )
    threshold = runtime.call_tool(
        "set_coverage_threshold",
        {
            "target_coverage": 0.85,
            "per_target_coverage": [{"target_id": "A", "threshold": 0.75}],
        },
    )
    assert threshold == {
        "target_coverage": 0.85,
        "per_target_coverage": [{"target_id": "A", "threshold": 0.75}],
    }
    runtime.call_tool("run_plan", {})
    spec_path = tmp_path / "work" / "target_spec.json"
    document = json.loads(spec_path.read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in document["targets"]}
    assert by_id["A"]["tolerance"]["coverage_threshold"] == 0.75
    assert "tolerance" not in by_id["B"]
    argv = runner.calls[-1][0]
    index = argv.index("--target-coverage")
    assert argv[index + 1] == "0.85"


# ---------------------------------------------------------------------------
# 3. Runtime: run_plan and export_report
# ---------------------------------------------------------------------------
def test_run_plan_builds_the_cli_argv_and_returns_the_report(tmp_path):
    runtime, runner = _runtime(tmp_path)
    result = runtime.call_tool(
        "run_plan",
        {
            "config_dir": str(tmp_path / "cfg"),
            "fidelity": "high",
            "backend": "cpu",
            "verify_cuda": True,
            "sensor": "area_structured_light",
            "seed": 7,
            "overrides": ["cell.scene.candidate_pose_count=8"],
        },
    )
    assert result["status"] == "ok"
    argv, timeout_s = runner.calls[-1]
    assert timeout_s == 900.0
    assert argv[0] == "run"
    assert argv[argv.index("--config") + 1] == str(tmp_path / "cfg" / "cell.json")
    assert argv[argv.index("--fidelity") + 1] == "high"
    assert argv[argv.index("--backend") + 1] == "cpu"
    assert "--verify-cuda" in argv
    assert argv[argv.index("--sensor") + 1] == "area_structured_light"
    set_values = [argv[i + 1] for i, item in enumerate(argv) if item == "--set"]
    assert set_values == ["cell.seed=7", "cell.scene.candidate_pose_count=8"]
    assert "--headless" in argv
    assert argv[argv.index("--out") + 1] == str(tmp_path / "work" / "runs" / "run-0001")
    assert "--target-spec" not in argv

    state = runtime.describe_state()
    assert state["last_run"]["ok"] is True
    assert state["last_run"]["status"] == "ok"
    assert state["last_run"]["out_dir"] == str(
        tmp_path / "work" / "runs" / "run-0001"
    )
    assert "report.json" in state["last_run"]["artifacts"]

    # A second run gets its own directory and does not reuse the first one.
    runtime.call_tool("run_plan", {})
    second_argv, _ = runner.calls[-1]
    assert second_argv[second_argv.index("--out") + 1] == str(
        tmp_path / "work" / "runs" / "run-0002"
    )


def test_run_plan_propagates_cli_error_envelopes(tmp_path):
    runtime, _runner = _runtime(
        tmp_path,
        exit_code=3,
        error_payload={
            "status": "error",
            "code": "COVERAGE_SHORTFALL",
            "message": "coverage 0.62 < required 0.85",
            "details": {"coverage": 0.62},
        },
    )
    result = runtime.call_tool("run_plan", {})
    assert result["status"] == "error"
    assert result["code"] == "COVERAGE_SHORTFALL"
    assert result["details"] == {"coverage": 0.62}
    assert runtime.describe_state()["last_run"] is None
    export = runtime.call_tool("export_report", {"out_dir": str(tmp_path / "out")})
    assert export["status"] == "error"
    assert export["code"] == "CONFIG_INVALID"
    assert "run_plan" in export["message"]


def test_run_plan_handles_unparseable_stdout_and_runner_failures(tmp_path):
    runtime, _runner = _runtime(tmp_path, stdout="not json at all")
    result = runtime.call_tool("run_plan", {})
    assert result["status"] == "error"
    assert result["code"] == "INTERNAL"
    assert result["details"]["stage"] == "agent_runtime.run_plan"
    assert "fake-stderr" in result["details"]["stderr_tail"]

    timeout = subprocess.TimeoutExpired(cmd="cli", timeout=1)
    runtime, _runner = _runtime(tmp_path, raises=timeout)
    result = runtime.call_tool("run_plan", {})
    assert result["status"] == "error"
    assert result["code"] == "INTERNAL"
    assert "TimeoutExpired" in result["message"]


def test_export_report_copies_artifacts_and_handles_formats(tmp_path):
    runtime, runner = _runtime(tmp_path)
    runtime.call_tool("run_plan", {})
    out_dir = tmp_path / "exported"

    result = runtime.call_tool(
        "export_report",
        {
            "out_dir": str(out_dir),
            "include_screenshot": True,
            "screenshot_name": "capture.png",
        },
    )
    assert "artifact_paths" in result and "deterministic_artifacts" in result
    assert set(result["artifact_paths"]) == {
        "report",
        "trajectory",
        "coverage",
        "uncovered_points",
        "timing",
        "summary",
        "motion_timing",
    }
    assert result["deterministic_artifacts"] == [
        "report.json",
        "trajectory.json",
        "coverage.json",
        "uncovered_points.json",
        "summary.md",
        "motion_timing.json",
    ]
    assert result["screenshot_path"] == "capture.png"
    for name in ("report.json", "summary.md", "capture.png", "timing.json"):
        assert (out_dir / name).is_file()

    json_only = tmp_path / "json-only"
    result = runtime.call_tool(
        "export_report", {"out_dir": str(json_only), "formats": ["json"]}
    )
    assert "summary" not in result["artifact_paths"]
    assert not (json_only / "summary.md").exists()
    assert result["deterministic_artifacts"] == [
        "report.json",
        "trajectory.json",
        "coverage.json",
        "uncovered_points.json",
        "motion_timing.json",
    ]

    csv = runtime.call_tool(
        "export_report", {"out_dir": str(tmp_path / "csv"), "formats": ["csv"]}
    )
    assert csv["status"] == "error"
    assert csv["code"] == "CONFIG_INVALID"
    assert "csv" in csv["message"]

    no_prior, _ = _runtime(tmp_path / "fresh")
    missing = no_prior.call_tool("export_report", {"out_dir": str(tmp_path / "x")})
    assert missing["status"] == "error"
    assert missing["code"] == "CONFIG_INVALID"


def test_export_report_requires_scene_png_only_when_screenshot_requested(tmp_path):
    runtime, _runner = _runtime(tmp_path, artifacts=("report.json", "summary.md"))
    runtime.call_tool("run_plan", {})
    result = runtime.call_tool("export_report", {"out_dir": str(tmp_path / "out")})
    assert result["artifact_paths"] == {
        "report": "report.json",
        "summary": "summary.md",
    }
    assert "screenshot_path" not in result
    with_shot = runtime.call_tool(
        "export_report",
        {"out_dir": str(tmp_path / "out2"), "include_screenshot": True},
    )
    assert with_shot["status"] == "error"
    assert "scene.png" in with_shot["message"]


def test_export_report_into_the_run_directory_is_safe(tmp_path):
    runtime, _runner = _runtime(tmp_path)
    runtime.call_tool("run_plan", {})
    run_dir = runtime.describe_state()["last_run"]["out_dir"]
    result = runtime.call_tool("export_report", {"out_dir": run_dir})
    assert result["artifact_paths"]["report"] == "report.json"
    assert (Path(run_dir) / "report.json").is_file()


# ---------------------------------------------------------------------------
# 4. MCP protocol
# ---------------------------------------------------------------------------
def _mcp(tmp_path, **runner_kwargs):
    runtime, runner = _runtime(tmp_path, **runner_kwargs)
    server = mcp_server.McpServer(runtime=runtime)
    return server, runtime, runner


def _post(server, method, params=None, request_id=1):
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return server.handle_message(message)


def test_mcp_initialize_negotiates_protocol_and_advertises_capabilities(tmp_path):
    server, _runtime_, _runner = _mcp(tmp_path)
    result = _post(
        server,
        "initialize",
        {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "pytest", "version": "1.0"},
        },
    )["result"]
    assert result["protocolVersion"] == "2025-03-26"
    assert result["serverInfo"]["name"] == "inspect-studio"
    assert result["serverInfo"]["version"] == mcp_server.MCP_SERVER_VERSION
    assert result["capabilities"]["tools"]["listChanged"] is False
    assert result["capabilities"]["resources"]["listChanged"] is False
    assert "instructions" in result

    fallback = _post(
        server,
        "initialize",
        {"protocolVersion": "2099-01-01"},
        request_id=2,
    )["result"]
    assert fallback["protocolVersion"] == agent_runtime.DEFAULT_MCP_PROTOCOL_VERSION

    notification = server.handle_message(
        {"jsonrpc": "2.0", "method": "notifications/initialized"}
    )
    assert notification is None
    assert server.initialized is True


def test_mcp_tools_list_and_tools_call_success_and_error_shapes(tmp_path):
    server, runtime, runner = _mcp(tmp_path)
    listed = _post(server, "tools/list")["result"]["tools"]
    assert [item["name"] for item in listed] == list(TOOLS)
    assert all("inputSchema" in item and "annotations" in item for item in listed)

    ok = _post(
        server,
        "tools/call",
        {"name": "set_coverage_threshold", "arguments": {"target_coverage": 0.9}},
        request_id=2,
    )["result"]
    assert ok["isError"] is False
    assert ok["structuredContent"] == {"target_coverage": 0.9}
    assert json.loads(ok["content"][0]["text"]) == {"target_coverage": 0.9}

    bad = _post(
        server,
        "tools/call",
        {"name": "set_coverage_threshold", "arguments": {"target_coverage": 2}},
        request_id=3,
    )["result"]
    assert bad["isError"] is True
    assert bad["structuredContent"]["status"] == "error"
    assert bad["structuredContent"]["code"] == "CONFIG_INVALID"

    unknown = _post(
        server,
        "tools/call",
        {"name": "nope", "arguments": {}},
        request_id=4,
    )
    assert unknown["error"]["code"] == mcp_server.INVALID_PARAMS
    assert unknown["error"]["data"]["known"] == list(TOOLS)

    missing_name = _post(server, "tools/call", {"arguments": {}}, request_id=5)
    assert missing_name["error"]["code"] == mcp_server.INVALID_PARAMS

    bad_arguments = _post(
        server,
        "tools/call",
        {"name": "run_plan", "arguments": "not-an-object"},
        request_id=6,
    )
    assert bad_arguments["error"]["code"] == mcp_server.INVALID_PARAMS

    run = _post(
        server,
        "tools/call",
        {"name": "run_plan", "arguments": {"seed": 3}},
        request_id=7,
    )["result"]
    assert run["isError"] is False
    assert runner.calls and runner.calls[-1][0][0] == "run"
    assert server.runtime.describe_state()["last_run"]["ok"] is True


def test_mcp_resources_are_listed_and_read_without_side_effects(tmp_path):
    runtime, _runner = _runtime(tmp_path)
    doc = tmp_path / "interface.md"
    doc.write_text("# 接口文档\n", encoding="utf-8")
    server = mcp_server.McpServer(runtime=runtime, interface_doc=doc)
    resources = _post(server, "resources/list")["result"]["resources"]
    uris = [item["uri"] for item in resources]
    assert uris == [
        "inspectstudio://contract/agent-tools",
        "inspectstudio://contract/mcp-tools",
        "inspectstudio://status",
        "inspectstudio://docs/interface",
    ]

    def read(uri, request_id=1):
        return _post(server, "resources/read", {"uri": uri}, request_id)["result"][
            "contents"
        ][0]

    agent_content = read("inspectstudio://contract/agent-tools")
    assert agent_content["mimeType"] == "application/json"
    assert json.loads(agent_content["text"]) == agent_runtime.capability_manifest()

    mcp_content = read("inspectstudio://contract/mcp-tools")
    mcp_payload = json.loads(mcp_content["text"])
    assert [item["name"] for item in mcp_payload["tools"]] == list(TOOLS)
    assert mcp_payload["protocol_versions"] == list(
        agent_runtime.MCP_PROTOCOL_VERSIONS
    )

    status = json.loads(read("inspectstudio://status")["text"])
    assert status["server"]["name"] == "inspect-studio"
    assert status["state"]["contract_version"] == agent.AGENT_CONTRACT_VERSION
    assert status["state"]["target_count"] == 0

    docs_content = read("inspectstudio://docs/interface")
    assert docs_content["mimeType"] == "text/markdown"
    assert docs_content["text"] == "# 接口文档\n"

    missing = _post(
        server,
        "resources/read",
        {"uri": "inspectstudio://nope"},
        request_id=9,
    )
    assert missing["error"]["code"] == mcp_server.RESOURCE_NOT_FOUND
    bad_uri = _post(server, "resources/read", {}, request_id=10)
    assert bad_uri["error"]["code"] == mcp_server.INVALID_PARAMS


def test_mcp_missing_interface_doc_is_not_advertised(tmp_path):
    runtime, _runner = _runtime(tmp_path)
    server = mcp_server.McpServer(
        runtime=runtime, interface_doc=tmp_path / "missing.md"
    )
    uris = [
        item["uri"]
        for item in _post(server, "resources/list")["result"]["resources"]
    ]
    assert "inspectstudio://docs/interface" not in uris
    response = _post(
        server,
        "resources/read",
        {"uri": "inspectstudio://docs/interface"},
        request_id=2,
    )
    assert response["error"]["code"] == mcp_server.RESOURCE_NOT_FOUND


def test_mcp_ping_logging_and_protocol_errors(tmp_path):
    server, _runtime_, _runner = _mcp(tmp_path)
    assert _post(server, "ping")["result"] == {}
    assert _post(server, "logging/setLevel", {"level": "info"}, 2)["result"] == {}
    bad_level = _post(server, "logging/setLevel", {"level": "loud"}, 3)
    assert bad_level["error"]["code"] == mcp_server.INVALID_PARAMS
    unknown = _post(server, "no/such/method", request_id=4)
    assert unknown["error"]["code"] == mcp_server.METHOD_NOT_FOUND
    assert unknown["error"]["data"] == {"method": "no/such/method"}

    assert server.handle_message("not-an-object")["error"]["code"] == mcp_server.INVALID_REQUEST
    assert server.handle_message({"jsonrpc": "1.0", "id": 5, "method": "ping"})[
        "error"
    ]["code"] == mcp_server.INVALID_REQUEST
    assert server.handle_message({"jsonrpc": "2.0", "id": 6})["error"][
        "code"
    ] == mcp_server.INVALID_REQUEST
    assert server.handle_message({"jsonrpc": "2.0", "id": 7, "method": "ping", "params": []})[
        "error"
    ]["code"] == mcp_server.INVALID_PARAMS
    batch = server.handle_message([{"jsonrpc": "2.0", "id": 8, "method": "ping"}])
    assert batch["error"]["code"] == mcp_server.INVALID_REQUEST
    assert batch["id"] is None


def test_mcp_stdio_framing_handles_blank_lines_parse_errors_and_utf8(tmp_path):
    runtime, runner = _runtime(tmp_path)
    lines = [
        "",
        "{not json",
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "clientInfo": {"name": "测试"}},
            },
            ensure_ascii=False,
        ),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "set_coverage_threshold",
                    "arguments": {"target_coverage": 0.85},
                },
            }
        ),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "ping"}),
    ]
    stdin = io.StringIO("\n".join(lines) + "\n")
    stdout = io.StringIO()
    mcp_server.serve_stdio(stdin, stdout, runtime=runtime)
    responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert len(responses) == 4  # parse error + 3 requests; the notification is silent
    assert responses[0]["id"] is None
    assert responses[0]["error"]["code"] == mcp_server.PARSE_ERROR
    assert responses[1]["id"] == 1 and responses[1]["result"]["protocolVersion"] == "2025-06-18"
    assert responses[2]["id"] == 2 and responses[2]["result"]["isError"] is False
    assert responses[3] == {"jsonrpc": "2.0", "id": 3, "result": {}}
    assert runner.calls == []


# ---------------------------------------------------------------------------
# 5. CLI integration points
# ---------------------------------------------------------------------------
def test_cli_schema_format_switch_keeps_the_default_contract(monkeypatch):
    captured = []

    def fake_emit(payload):
        captured.append(payload)

    monkeypatch.setattr(cli, "_emit", fake_emit)
    for fmt in ("agent", "openai", "anthropic", "mcp"):
        argv = ["schema"] if fmt == "agent" else ["schema", "--format", fmt]
        assert cli.main(argv) == cli.EXIT_OK
    assert captured[0]["implementation"] == "contract_only_decision_D12"
    assert [tool["name"] for tool in captured[0]["tools"]] == list(TOOLS)
    for payload in captured[1:]:
        assert payload["status"] == "ok"
        assert payload["contract_version"] == agent.AGENT_CONTRACT_VERSION
        assert payload["runtime_version"] == agent_runtime.RUNTIME_VERSION
        assert len(payload["tools"]) == len(TOOLS)
    assert captured[3]["format"] == "mcp"
    assert "inputSchema" in captured[3]["tools"][0]
    assert "input_schema" in captured[2]["tools"][0]
    assert "function" in captured[1]["tools"][0]


def test_cli_mcp_subcommand_runs_the_stdio_server(tmp_path, monkeypatch):
    seen = {}

    def fake_serve(*, runtime=None):
        seen["runtime"] = runtime

    monkeypatch.setattr(mcp_server, "serve_stdio", fake_serve)
    args = cli.build_parser().parse_args(
        ["mcp", "--work-dir", str(tmp_path / "work")]
    )
    assert cli._command_mcp(args) == cli.EXIT_OK
    runtime = seen["runtime"]
    assert isinstance(runtime, agent_runtime.AgentRuntime)
    assert runtime.work_dir == tmp_path / "work"


def test_mcp_server_runs_as_a_real_stdio_subprocess(tmp_path):
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "inspect_studio.mcp_server",
            "--work-dir",
            str(tmp_path / "work"),
        ],
        cwd=str(ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "pytest", "version": "1.0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": "inspectstudio://status"}},
    ]
    stdout, stderr = process.communicate(
        "\n".join(json.dumps(item) for item in requests) + "\n", timeout=60
    )
    assert process.returncode == 0, stderr
    responses = [json.loads(line) for line in stdout.splitlines() if line.strip()]
    assert [item["id"] for item in responses] == [1, 2, 3]
    assert responses[0]["result"]["serverInfo"]["name"] == "inspect-studio"
    assert [item["name"] for item in responses[1]["result"]["tools"]] == list(TOOLS)
    assert json.loads(
        responses[2]["result"]["contents"][0]["text"]
    )["state"]["runtime_version"] == agent_runtime.RUNTIME_VERSION
