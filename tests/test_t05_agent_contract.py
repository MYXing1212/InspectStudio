# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T05 Agent tool contract tests (decision D12: schema only, no implementation).

Run from the repository root:
    python -m pytest tests/test_t05_agent_contract.py -v

The point of these tests is to freeze the *contract*: names, parameter types,
required keys, return shapes and error codes. They also assert the negative
requirement — that no executor, network dependency or model call sneaks in.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from inspect_studio import agent

ROOT = Path(__file__).resolve().parents[1]
AGENT_MODULE = ROOT / "python" / "inspect_studio" / "agent.py"

REQUIRED_TOOLS = (
    "set_detection_targets",
    "set_coverage_threshold",
    "run_plan",
    "export_report",
)

#: Error codes the kernel can emit (docs/design/02 §1.3) plus the CLI-level
#: INFEASIBLE bucket.
KERNEL_ERROR_CODES = {
    "CONFIG_INVALID",
    "IK_UNREACHABLE",
    "VISIBILITY_FAIL",
    "COVERAGE_SHORTFALL",
    "COLLISION_DETECTED",
    "BACKEND_MISMATCH",
    "INTERNAL",
    "INFEASIBLE",
}


# ---------------------------------------------------------------------------
# 1. The four tools exist and are JSON-serialisable
# ---------------------------------------------------------------------------
def test_exactly_the_four_contracted_tools_are_defined():
    assert tuple(agent.list_tool_names()) == REQUIRED_TOOLS
    assert set(agent.TOOL_SCHEMAS) == set(REQUIRED_TOOLS)


@pytest.mark.parametrize("name", REQUIRED_TOOLS)
def test_each_schema_round_trips_through_json(name):
    schema = agent.get_schema(name)
    text = json.dumps(schema)

    reloaded = json.loads(text)
    assert reloaded == schema
    assert reloaded["name"] == name
    assert reloaded["contract_version"] == agent.AGENT_CONTRACT_VERSION
    assert reloaded["summary"]
    assert reloaded["description"]
    assert isinstance(reloaded["side_effects"], bool)
    assert isinstance(reloaded["idempotent"], bool)


@pytest.mark.parametrize("name", REQUIRED_TOOLS)
def test_parameters_are_a_valid_json_schema(name):
    parameters = agent.get_schema(name)["parameters"]

    assert parameters["$schema"].startswith("https://json-schema.org/")
    assert parameters["type"] == "object"
    assert parameters["additionalProperties"] is False
    assert isinstance(parameters["required"], list)
    assert isinstance(parameters["properties"], dict)
    for key in parameters["required"]:
        assert key in parameters["properties"], f"{name}.{key} is required but undeclared"
    for key, specification in parameters["properties"].items():
        assert "type" in specification, f"{name}.{key} has no declared type"


@pytest.mark.parametrize("name", REQUIRED_TOOLS)
def test_returns_and_errors_are_declared(name):
    schema = agent.get_schema(name)

    returns = schema["returns"]
    assert returns["type"] == "object"
    assert returns["required"]
    # Every tool can fail with at least CONFIG_INVALID.
    assert "CONFIG_INVALID" in schema["errors"]
    assert set(schema["errors"]) <= KERNEL_ERROR_CODES
    # The error envelope mirrors the CLI / C++ InspectError shape.
    error = returns["properties"]["error"]
    assert set(error["required"]) == {"status", "code", "message", "details"}
    assert set(error["properties"]["code"]["enum"]) <= KERNEL_ERROR_CODES


def test_run_plan_declares_the_cli_equivalent_arguments():
    properties = agent.get_schema("run_plan")["parameters"]["properties"]

    for key in ("config_dir", "fidelity", "backend", "verify_cuda", "sensor",
                "seed", "overrides"):
        assert key in properties, key
    assert properties["backend"]["enum"] == ["cpu", "cuda"]
    assert properties["fidelity"]["enum"] == ["low", "mid", "high"]
    assert properties["backend"]["default"] == "cpu"


def test_export_report_requires_an_output_directory():
    parameters = agent.get_schema("export_report")["parameters"]
    assert parameters["required"] == ["out_dir"]


def test_set_coverage_threshold_bounds_are_expressed_in_the_schema():
    threshold = agent.get_schema("set_coverage_threshold")["parameters"]["properties"][
        "target_coverage"
    ]
    assert threshold["type"] == "number"
    assert threshold["exclusiveMinimum"] == 0
    assert threshold["maximum"] == 1


# ---------------------------------------------------------------------------
# 2. The OpenAI function-calling envelope
# ---------------------------------------------------------------------------
def test_openai_envelope_is_well_formed():
    definitions = agent.openai_tool_definitions()

    assert len(definitions) == len(REQUIRED_TOOLS)
    for definition in definitions:
        assert definition["type"] == "function"
        function = definition["function"]
        assert function["name"] in REQUIRED_TOOLS
        assert function["description"]
        assert function["parameters"]["type"] == "object"


def test_schema_dump_is_parseable():
    payload = json.loads(agent.dumps_schemas())

    assert payload["contract_version"] == agent.AGENT_CONTRACT_VERSION
    assert [tool["name"] for tool in payload["tools"]] == list(REQUIRED_TOOLS)


def test_get_schema_returns_a_copy():
    schema = agent.get_schema("run_plan")
    schema["name"] = "mutated"
    assert agent.get_schema("run_plan")["name"] == "run_plan"


def test_unknown_tool_raises_key_error():
    with pytest.raises(KeyError):
        agent.get_schema("do_everything")
    with pytest.raises(KeyError):
        agent.validate_arguments("do_everything", {})


# ---------------------------------------------------------------------------
# 3. Contract-level validation (no execution)
# ---------------------------------------------------------------------------
def test_arguments_are_validated_without_side_effects():
    assert agent.validate_arguments("export_report", {"out_dir": "results"}) == []

    violations = agent.validate_arguments("export_report", {})
    assert violations == ["out_dir: required argument is missing"]

    violations = agent.validate_arguments("export_report", {"out_dir": 7})
    assert any("out_dir" in item for item in violations)


def test_unknown_arguments_are_rejected():
    violations = agent.validate_arguments(
        "export_report", {"out_dir": "results", "sneaky": True}
    )
    assert violations == ["sneaky: unknown argument"]


def test_enum_and_range_violations_are_reported():
    violations = agent.validate_arguments(
        "set_coverage_threshold", {"target_coverage": 1.5}
    )
    assert violations and "target_coverage" in violations[0]

    violations = agent.validate_arguments("run_plan", {"backend": "tpu"})
    assert any("backend" in item for item in violations)

    violations = agent.validate_arguments("run_plan", {"fidelity": "ultra"})
    assert any("fidelity" in item for item in violations)


def test_valid_run_plan_arguments_pass():
    assert agent.validate_arguments(
        "run_plan",
        {
            "fidelity": "high",
            "backend": "cpu",
            "verify_cuda": True,
            "sensor": "area_structured_light",
            "seed": 7,
            "overrides": ["cell.seed=7"],
        },
    ) == []


# ---------------------------------------------------------------------------
# 4. Contract only: no executor, no network, no model
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", REQUIRED_TOOLS)
def test_every_tool_refuses_to_execute(name):
    with pytest.raises(agent.AgentToolNotImplementedError) as excinfo:
        agent.execute(name, {})
    assert excinfo.value.tool_name == name
    assert excinfo.value.contract_version == agent.AGENT_CONTRACT_VERSION
    assert "contract-only" in str(excinfo.value)


def test_executor_error_is_a_notimplementederror():
    assert issubclass(agent.AgentToolNotImplementedError, NotImplementedError)


def test_agent_module_has_no_network_or_model_dependency():
    """The module must not import any HTTP client, SDK or model package."""
    tree = ast.parse(AGENT_MODULE.read_text(encoding="utf-8"))

    imported: set = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    forbidden = {
        "requests", "httpx", "urllib", "urllib3", "aiohttp", "socket",
        "http", "openai", "anthropic", "transformers", "torch", "langchain",
        "inspect_core", "inspect_studio",
    }
    assert not (imported & forbidden), f"agent.py imports {imported & forbidden}"
    # Only the standard library is used, and only for typing plus JSON.
    assert imported <= {"__future__", "json", "typing"}, imported


def test_contract_version_is_a_semantic_version():
    parts = agent.AGENT_CONTRACT_VERSION.split(".")
    assert len(parts) == 3
    assert all(part.isdigit() for part in parts)
