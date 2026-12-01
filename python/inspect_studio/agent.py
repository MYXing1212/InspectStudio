# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent tool contract — **schema only, no implementation** (decision D12).

D12 reserves the Agent/LLM front end for a later phase. What ships now is the
part that must not be renegotiated later: the function-calling tool surface, as
JSON Schema, so that

* the schema can be reviewed and frozen while the planner is still changing;
* a future LLM connector (or a scripted driver) needs no kernel changes;
* the P0 build stays free of any network, credential or model dependency.

Nothing in this module performs work. There is no HTTP client, no model name, no
API key, no prompt, and :func:`execute` deliberately raises
:class:`AgentToolNotImplementedError` so "contracts only" is machine-checkable
rather than a comment. Network access is never imported anywhere in the package.

Four tools are defined, mirroring the four decisions a planner operator makes:

``set_detection_targets``
    Replace the detection target set (CAD face / point cloud region / parametric
    feature) that the next ``run_plan`` covers.
``set_coverage_threshold``
    Move the acceptance threshold without touching geometry.
``run_plan``
    Execute config → scene → visibility pruning → coverage → planning →
    collision and return the structured report.
``export_report``
    Persist the artefacts of the most recent run.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, NoReturn, Sequence

__all__ = [
    "AGENT_CONTRACT_VERSION",
    "AGENT_TOOL_ORDER",
    "AgentToolNotImplementedError",
    "TOOL_SCHEMAS",
    "dumps_schemas",
    "execute",
    "get_schema",
    "list_tool_names",
    "openai_tool_definitions",
    "tool_schemas",
    "validate_arguments",
]

#: Version of the tool surface. Bump when a schema change breaks old callers.
AGENT_CONTRACT_VERSION = "1.0.0"

#: Stable presentation order; also the order the CLI prints them in.
AGENT_TOOL_ORDER: tuple = (
    "set_detection_targets",
    "set_coverage_threshold",
    "run_plan",
    "export_report",
)


class AgentToolNotImplementedError(NotImplementedError):
    """Raised by :func:`execute`: the contract exists, the executor does not.

    Decision D12 keeps the Agent layer out of P0. Raising a dedicated type (with
    the tool name and the contract version) makes an accidental wiring mistake
    fail loudly instead of silently returning a fake success.
    """

    def __init__(self, tool_name: str, message: str | None = None) -> None:
        self.tool_name = tool_name
        self.contract_version = AGENT_CONTRACT_VERSION
        super().__init__(
            message
            or (
                f"agent tool {tool_name!r} is contract-only in this build "
                f"(decision D12, contract {AGENT_CONTRACT_VERSION}); "
                "no executor is provided"
            )
        )


_JSON_SCHEMA_URI = "https://json-schema.org/draft/2020-12/schema"

# ---------------------------------------------------------------------------
# Shared schema fragments
# ---------------------------------------------------------------------------
_VEC3_MM = {
    "type": "array",
    "description": "直角坐标，单位 mm，世界坐标系 = 机器人基坐标系 base。",
    "items": {"type": "number"},
    "minItems": 3,
    "maxItems": 3,
}

_QUATERNION_WXYZ = {
    "type": "array",
    "description": "单位四元数，顺序 [qw, qx, qy, qz]（与 Pose.orientation 一致）。",
    "items": {"type": "number"},
    "minItems": 4,
    "maxItems": 4,
}

_POSE = {
    "type": "object",
    "description": "刚体位姿（mm + 归一化四元数）。",
    "additionalProperties": False,
    "required": ["position_mm", "quaternion_wxyz"],
    "properties": {
        "position_mm": _VEC3_MM,
        "quaternion_wxyz": _QUATERNION_WXYZ,
    },
}

_ERROR_ENVELOPE = {
    "type": "object",
    "description": "失败返回体：与 CLI 及 C++ InspectError 的字段名完全一致。",
    "additionalProperties": False,
    "required": ["status", "code", "message", "details"],
    "properties": {
        "status": {"type": "string", "enum": ["error"]},
        "code": {
            "type": "string",
            "description": "与 C++ ErrorCode 同名。",
            "enum": [
                "CONFIG_INVALID",
                "IK_UNREACHABLE",
                "VISIBILITY_FAIL",
                "COVERAGE_SHORTFALL",
                "COLLISION_DETECTED",
                "BACKEND_MISMATCH",
                "INTERNAL",
                "INFEASIBLE",
            ],
        },
        "message": {"type": "string", "description": "人类可读的失败原因。"},
        "details": {
            "type": "object",
            "description": "结构化细节（field / violations / 未覆盖点 ID 等）。",
        },
    },
}

_REPORT_ENVELOPE = {
    "type": "object",
    "description": "成功返回体：顶层字段与 report.json 一致。",
    "additionalProperties": True,
    "required": ["status", "schema_version", "backend", "fidelity", "trajectory"],
    "properties": {
        "status": {"type": "string", "enum": ["ok", "infeasible"]},
        "schema_version": {"type": "string"},
        "report_schema": {"type": "string"},
        "backend": {"type": "string", "enum": ["cpu", "cuda"]},
        "fidelity": {
            "type": "object",
            "required": ["level"],
            "properties": {
                "level": {"type": "string", "enum": ["low", "mid", "high"]},
                "profile": {"type": "object"},
            },
        },
        "coverage": {
            "type": "object",
            "description": "CoverageReport.to_json() 的原样字段。",
            "required": ["global_coverage", "uncovered_point_ids"],
        },
        "collision": {
            "type": "object",
            "description": (
                "collision_free/sample_collision_free 是离散采样结果，不是连续无碰撞证书；"
                "proof_status、proof_complete、strict_ccd 和 unmodeled_entities 定义证明边界。"
            ),
        },
        "trajectory": {
            "type": "object",
            "description": (
                "Trajectory.to_json() 的原样字段；valid 仅表示离散采样规划可行性，"
                "完整碰撞证明必须检查 collision_proof_status 和"
                "collision_unmodeled_entities。"
            ),
            "required": ["valid", "waypoints", "segments", "total_travel_mm"],
        },
        "artifact_paths": {
            "type": "object",
            "additionalProperties": {"type": "string"},
        },
        "error": _ERROR_ENVELOPE,
    },
}


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------
TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "set_detection_targets": {
        "name": "set_detection_targets",
        "contract_version": AGENT_CONTRACT_VERSION,
        "summary": "设置本轮规划的检测目标集合（三类输入统一归一化）。",
        "description": (
            "替换下一轮 run_plan 使用的检测目标。目标来源三选一：CAD 选面元数据"
            "（cad_face）、点云区域（point_cloud_region）、参数化特征"
            "（parametric_feature）。调用只登记目标，不触发规划；目标归一化与"
            "确定性采样由内核在 run_plan 时完成。"
        ),
        "side_effects": False,
        "idempotent": True,
        "parameters": {
            "$schema": _JSON_SCHEMA_URI,
            "type": "object",
            "additionalProperties": False,
            "required": ["source_kind", "targets"],
            "properties": {
                "source_kind": {
                    "type": "string",
                    "description": "目标来源类型，决定 targets 的元素结构。",
                    "enum": ["cad_face", "point_cloud_region", "parametric_feature"],
                },
                "targets": {
                    "type": "array",
                    "description": "目标列表；元素结构与 source_kind 对应。",
                    "minItems": 1,
                    "maxItems": 4096,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["id", "kind"],
                        "properties": {
                            "id": {
                                "type": "string",
                                "description": "目标稳定 ID；同一批次内唯一，用于报告溯源。",
                                "minLength": 1,
                                "maxLength": 128,
                            },
                            "kind": {
                                "type": "string",
                                "enum": [
                                    "CAD_FACE",
                                    "CAD_HOLE",
                                    "CAD_POINT",
                                    "PCD_REGION",
                                    "PARAMETRIC",
                                ],
                            },
                            "feature_ids": {
                                "type": "array",
                                "description": "source_kind=cad_face 时生效：选面 ID 列表。",
                                "items": {"type": "string"},
                            },
                            "positions_mm": {
                                "type": "array",
                                "description": "source_kind=point_cloud_region 时生效：点坐标。",
                                "items": _VEC3_MM,
                            },
                            "normals": {
                                "type": "array",
                                "description": "可选法线；缺省时由内核按几何推断。",
                                "items": _VEC3_MM,
                            },
                            "tolerance": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "position_tol_mm": {"type": "number", "exclusiveMinimum": 0},
                                    "angular_tol_rad": {"type": "number", "exclusiveMinimum": 0},
                                    "coverage_threshold": {
                                        "type": "number",
                                        "exclusiveMinimum": 0,
                                        "maximum": 1,
                                    },
                                },
                            },
                        },
                    },
                },
                "replace_existing": {
                    "type": "boolean",
                    "description": "true 表示清空旧目标后写入（默认），false 表示追加。",
                    "default": True,
                },
            },
        },
        "returns": {
            "type": "object",
            "additionalProperties": False,
            "required": ["accepted_target_ids", "rejected"],
            "properties": {
                "accepted_target_ids": {"type": "array", "items": {"type": "string"}},
                "rejected": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["id", "reason"],
                        "properties": {
                            "id": {"type": "string"},
                            "reason": {"type": "string"},
                        },
                    },
                },
                "error": _ERROR_ENVELOPE,
            },
        },
        "errors": ["CONFIG_INVALID"],
    },
    "set_coverage_threshold": {
        "name": "set_coverage_threshold",
        "contract_version": AGENT_CONTRACT_VERSION,
        "summary": "设置本轮规划的覆盖率验收阈值（不改动几何与场景）。",
        "description": (
            "设置 PlannerSettings.target_coverage 的等价参数。阈值 ∈ (0, 1]，"
            "越界由内核抛 CONFIG_INVALID，工具层不做静默截断。可与"
            " set_detection_targets 独立调用，任意顺序。"
        ),
        "side_effects": False,
        "idempotent": True,
        "parameters": {
            "$schema": _JSON_SCHEMA_URI,
            "type": "object",
            "additionalProperties": False,
            "required": ["target_coverage"],
            "properties": {
                "target_coverage": {
                    "type": "number",
                    "description": "全局覆盖率验收阈值，无量纲，取值 (0, 1]。",
                    "exclusiveMinimum": 0,
                    "maximum": 1,
                },
                "per_target_coverage": {
                    "type": "array",
                    "description": "可选：按目标 ID 覆盖全局阈值。",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["target_id", "threshold"],
                        "properties": {
                            "target_id": {"type": "string"},
                            "threshold": {
                                "type": "number",
                                "exclusiveMinimum": 0,
                                "maximum": 1,
                            },
                        },
                    },
                },
            },
        },
        "returns": {
            "type": "object",
            "additionalProperties": False,
            "required": ["target_coverage"],
            "properties": {
                "target_coverage": {"type": "number"},
                "per_target_coverage": {"type": "array", "items": {"type": "object"}},
                "error": _ERROR_ENVELOPE,
            },
        },
        "errors": ["CONFIG_INVALID"],
    },
    "run_plan": {
        "name": "run_plan",
        "contract_version": AGENT_CONTRACT_VERSION,
        "summary": "执行完整链路：配置 → 场景 → 可见性剪枝 → 覆盖 → 规划 → 碰撞。",
        "description": (
            "执行与 `python -m inspect_studio.cli run` 完全相同的闭环，并返回"
            "结构化报告。默认 backend=cpu；verify_cuda=true 时在无 GPU 环境优雅"
            "跳过（返回 cuda_verification_skipped，不算失败）。不可行场景返回"
            " status='infeasible' + code（COVERAGE_SHORTFALL / COLLISION_DETECTED / "
            "VISIBILITY_FAIL / IK_UNREACHABLE / INFEASIBLE），不抛异常。"
        ),
        "side_effects": True,
        "idempotent": True,
        "parameters": {
            "$schema": _JSON_SCHEMA_URI,
            "type": "object",
            "additionalProperties": False,
            "required": [],
            "properties": {
                "config_dir": {
                    "type": "string",
                    "description": "配置目录；缺省为仓库 configs/。",
                },
                "fidelity": {
                    "type": "string",
                    "description": "保真度档位，缺省取 fidelity.json 的 default_level。",
                    "enum": ["low", "mid", "high"],
                },
                "backend": {
                    "type": "string",
                    "description": "计算后端；默认 cpu。",
                    "enum": ["cpu", "cuda"],
                    "default": "cpu",
                },
                "verify_cuda": {
                    "type": "boolean",
                    "description": "是否做 CPU/CUDA 双跑对拍（无 GPU 时优雅跳过）。",
                    "default": False,
                },
                "sensor": {
                    "type": "string",
                    "description": "结构光类型；缺省取 sensors.active_sensor。",
                    "enum": ["area_structured_light", "multi_line_structured_light"],
                },
                "seed": {
                    "type": "integer",
                    "description": "确定性随机种子；缺省取 cell.json 的 seed。",
                    "minimum": 0,
                },
                "overrides": {
                    "type": "array",
                    "description": "点路径覆盖，等价于 CLI 的 --set root.a.b=value。",
                    "items": {"type": "string", "pattern": "^[a-z_]+(\\.[A-Za-z0-9_]+)+="},
                },
            },
        },
        "returns": _REPORT_ENVELOPE,
        "errors": [
            "CONFIG_INVALID",
            "IK_UNREACHABLE",
            "VISIBILITY_FAIL",
            "COVERAGE_SHORTFALL",
            "COLLISION_DETECTED",
            "BACKEND_MISMATCH",
            "INTERNAL",
            "INFEASIBLE",
        ],
    },
    "export_report": {
        "name": "export_report",
        "contract_version": AGENT_CONTRACT_VERSION,
        "summary": "把最近一次 run_plan 的结果导出为磁盘产物。",
        "description": (
            "导出 report.json / trajectory.json / coverage.json / "
            "uncovered_points.json / summary.md / timing.json。除 timing.json 外，"
            "同一输入两次导出的产物逐字节相同。未先调用 run_plan 时返回 "
            "code='CONFIG_INVALID'，不生成半成品文件。"
        ),
        "side_effects": True,
        "idempotent": True,
        "parameters": {
            "$schema": _JSON_SCHEMA_URI,
            "type": "object",
            "additionalProperties": False,
            "required": ["out_dir"],
            "properties": {
                "out_dir": {
                    "type": "string",
                    "description": "输出目录；不存在时创建。",
                    "minLength": 1,
                },
                "include_screenshot": {
                    "type": "boolean",
                    "description": "是否额外导出 PNG 截图（无显示环境走离屏渲染）。",
                    "default": False,
                },
                "screenshot_name": {
                    "type": "string",
                    "description": "截图文件名；缺省 scene.png。",
                    "default": "scene.png",
                    "pattern": "^[A-Za-z0-9._-]+\\.png$",
                },
                "formats": {
                    "type": "array",
                    "description": "额外导出格式；P1 预留，当前仅支持 json 与 markdown。",
                    "items": {"type": "string", "enum": ["json", "markdown", "csv"]},
                    "default": ["json", "markdown"],
                },
            },
        },
        "returns": {
            "type": "object",
            "additionalProperties": False,
            "required": ["artifact_paths"],
            "properties": {
                "artifact_paths": {
                    "type": "object",
                    "description": "逻辑名 → 相对输出目录的文件名。",
                    "additionalProperties": {"type": "string"},
                },
                "screenshot_path": {"type": "string"},
                "deterministic_artifacts": {"type": "array", "items": {"type": "string"}},
                "error": _ERROR_ENVELOPE,
            },
        },
        "errors": ["CONFIG_INVALID"],
    },
}


# ---------------------------------------------------------------------------
# Accessors
# ---------------------------------------------------------------------------
def list_tool_names() -> List[str]:
    """Returns the tool names in stable presentation order."""
    return list(AGENT_TOOL_ORDER)


def get_schema(name: str) -> Dict[str, Any]:
    """Returns a deep copy of one tool schema.

    Args:
        name: Tool name, e.g. ``"run_plan"``.

    Returns:
        The schema dictionary (safe to mutate).

    Raises:
        KeyError: Unknown tool name.
    """
    if name not in TOOL_SCHEMAS:
        raise KeyError(
            f"unknown agent tool {name!r}; known tools: {list(AGENT_TOOL_ORDER)}"
        )
    return json.loads(json.dumps(TOOL_SCHEMAS[name]))


def tool_schemas() -> List[Dict[str, Any]]:
    """Returns all tool schemas in stable order."""
    return [get_schema(name) for name in AGENT_TOOL_ORDER]


def openai_tool_definitions() -> List[Dict[str, Any]]:
    """Returns the schemas in the OpenAI ``tools`` function-calling envelope.

    Only the *shape* is produced; no SDK is imported and no request is made. A
    future connector can hand this list straight to ``tools=[...]``.
    """
    definitions: List[Dict[str, Any]] = []
    for name in AGENT_TOOL_ORDER:
        schema = get_schema(name)
        definitions.append(
            {
                "type": "function",
                "function": {
                    "name": schema["name"],
                    "description": f"{schema['summary']} {schema['description']}",
                    "parameters": schema["parameters"],
                },
            }
        )
    return definitions


def dumps_schemas(*, indent: int = 2) -> str:
    """Returns the full contract (all tools + version) as JSON text.

    Args:
        indent: Indentation width; ``0`` produces a compact single line.
    """
    payload = {
        "contract_version": AGENT_CONTRACT_VERSION,
        "tools": tool_schemas(),
    }
    if indent:
        return json.dumps(payload, indent=indent, sort_keys=True, ensure_ascii=False)
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Contract checks (pure validation, no execution)
# ---------------------------------------------------------------------------
def _type_matches(value: Any, expected: str) -> bool:
    """Checks ``value`` against one JSON Schema ``type`` keyword."""
    if expected == "object":
        return isinstance(value, Mapping)
    if expected == "array":
        return isinstance(value, (list, tuple))
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "null":
        return value is None
    return True


def validate_arguments(name: str, arguments: Mapping[str, Any]) -> List[str]:
    """Validates arguments against a tool's JSON Schema — nothing more.

    This is a *contract* check, deliberately shallow (types, required keys,
    ``enum``, numeric bounds, unknown keys). It never touches the kernel, never
    performs I/O and never mutates ``arguments``. Its purpose is to let a driver
    reject a malformed call before the executor exists.

    Args:
        name: Tool name.
        arguments: The candidate argument mapping.

    Returns:
        A sorted list of human-readable violations; empty means well-formed.

    Raises:
        KeyError: Unknown tool name.
    """
    schema = get_schema(name)["parameters"]
    violations: List[str] = []

    if not isinstance(arguments, Mapping):
        return [f"arguments must be an object, got {type(arguments).__name__}"]

    properties: Mapping[str, Any] = schema.get("properties", {})
    required: Sequence[str] = schema.get("required", [])

    for key in required:
        if key not in arguments:
            violations.append(f"{key}: required argument is missing")

    if schema.get("additionalProperties") is False:
        for key in sorted(arguments):
            if key not in properties:
                violations.append(f"{key}: unknown argument")

    for key, value in arguments.items():
        specification = properties.get(key)
        if not isinstance(specification, Mapping):
            continue
        expected = specification.get("type")
        if isinstance(expected, str) and not _type_matches(value, expected):
            violations.append(
                f"{key}: expected {expected}, got {type(value).__name__}"
            )
            continue
        allowed = specification.get("enum")
        if isinstance(allowed, list) and value not in allowed:
            violations.append(f"{key}: {value!r} is not one of {allowed}")
        if expected in {"number", "integer"} and isinstance(value, (int, float)):
            minimum = specification.get("exclusiveMinimum")
            if minimum is not None and float(value) <= float(minimum):
                violations.append(f"{key}: {value} must be > {minimum}")
            maximum = specification.get("maximum")
            if maximum is not None and float(value) > float(maximum):
                violations.append(f"{key}: {value} must be <= {maximum}")
            lower = specification.get("minimum")
            if lower is not None and float(value) < float(lower):
                violations.append(f"{key}: {value} must be >= {lower}")
        if expected == "array" and isinstance(value, (list, tuple)):
            min_items = specification.get("minItems")
            if min_items is not None and len(value) < int(min_items):
                violations.append(f"{key}: needs at least {min_items} items")
            max_items = specification.get("maxItems")
            if max_items is not None and len(value) > int(max_items):
                violations.append(f"{key}: allows at most {max_items} items")
    return sorted(violations)


def execute(name: str, arguments: Mapping[str, Any]) -> NoReturn:
    """Always raises: the Agent executor is out of scope for this phase (D12).

    Kept as an explicit, typed entry point so that wiring the tools up without
    also wiring the contract gate fails immediately and visibly.

    Args:
        name: Tool name.
        arguments: Candidate arguments (validated for messages only).

    Raises:
        KeyError: Unknown tool name.
        AgentToolNotImplementedError: Always, for a known tool.
    """
    if name not in TOOL_SCHEMAS:
        raise KeyError(
            f"unknown agent tool {name!r}; known tools: {list(AGENT_TOOL_ORDER)}"
        )
    violations = validate_arguments(name, arguments)
    detail = f" argument violations: {violations}" if violations else ""
    raise AgentToolNotImplementedError(name, None if not detail else (
        f"agent tool {name!r} is contract-only in this build (decision D12, "
        f"contract {AGENT_CONTRACT_VERSION});{detail}"
    ))
