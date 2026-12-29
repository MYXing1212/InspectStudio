# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the 2026-12-29 CodeChecker audit remediation.

Covers the kernel-side findings that have observable Python behaviour:

* M1  IsProductionReady() is fail-closed on any exception (never terminates).
* §3.1 JSON walkers reject documents nested deeper than kMaxJsonDepth.
* §3.3 ParseScannerCapability() carries its `source` label into errors.
* §3.2 ReachabilityFlags is a named struct; the Python binding keeps its
  named integer arguments and its 0/1/-1 semantics.
* §3.2 StageGeometry / StagePlan C++ helpers take parameter structs while the
  Python constructors keep positional and keyword compatibility.
* M2/M3 arm-reach sampling count/seed are configurable with historical
  defaults (256 / 0x5EED) and a validated positive count.
* §3.2 ResolveConfigWarnings / ParseJson argument order is locked by tests.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import inspect_core as core

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _capability() -> core.ScannerCapability:
    cap = core.ScannerCapability()
    cap.scanner_id = "audit-scanner"
    cap.model_name = "audit-test"
    cap.sensor_type = "area_structured_light"
    cap.fov_shape = core.FovShape.RECTANGLE
    cap.fov_representation = core.FovRepresentation.ANGLES
    cap.fov_horizontal_deg = 60.0
    cap.fov_vertical_deg = 45.0
    cap.min_working_distance_mm = 300.0
    cap.max_working_distance_mm = 700.0
    cap.best_working_distance_mm = 490.0
    cap.min_scan_distance_mm = 300.0
    cap.dof_mm = core.RangeMm(350.0, 650.0)
    cap.best_incidence_deg = 10.0
    cap.max_incidence_deg = 45.0
    cap.resolution.point_spacing_mm = 0.1
    cap.calibration_status = core.CalibrationStatus.CALIBRATED
    cap.status = core.CapabilityStatus.CONFIGURED
    return cap


def _template_dict() -> dict:
    return {
        "schema_version": "2.0",
        "template_id": "audit-template",
        "model_name": "AUDIT",
        "sensor_type": "area_structured_light",
        "units": {"length": "mm", "angle": "deg"},
        "fov": {
            "shape": "rectangle",
            "representation": "angles",
            "horizontal_deg": 60.0,
            "vertical_deg": 45.0,
        },
        "working_distance": {
            "min_mm": 300.0,
            "max_mm": 700.0,
            "best_mm": 490.0,
            "min_scan_distance_mm": 300.0,
        },
        "dof": {"near_mm": 350.0, "far_mm": 650.0},
        "incidence": {"best_deg": 10.0, "max_deg": 45.0},
        "occlusion": {"policy": "reject", "tolerance": 0.0, "margin_mm": 0.0},
        "resolution": {"point_spacing_mm": 0.1},
        "provenance": {"status": "configured", "calibration_status": "calibrated"},
        "extensions": {},
    }


def _nested_json(depth: int) -> dict:
    node: dict = {"leaf": True}
    for _ in range(depth):
        node = {"child": node}
    return node


def _look_down_pose(z: float = 500.0) -> np.ndarray:
    """Scanner at (0, 0, z) whose optical +Z axis points along base -Z."""
    return np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ])


def _config_text(name: str) -> str:
    return (ROOT / "configs" / f"{name}.json").read_text(encoding="utf-8-sig")


def _error_payload(exc: pytest.ExceptionInfo) -> dict:
    return exc.value.args[0]


# ---------------------------------------------------------------------------
# M1: IsProductionReady() must never escape a C++ exception
# ---------------------------------------------------------------------------
def test_production_ready_is_fail_closed_for_malformed_capabilities():
    cap = _capability()
    assert cap.is_production_ready()
    assert core.is_scanner_production_ready(cap)

    # Not configured / not calibrated is rejected before validation.
    cap.calibration_status = core.CalibrationStatus.SIMULATION_IDEAL
    assert not cap.is_production_ready()
    assert not core.is_scanner_production_ready(cap)
    cap.calibration_status = core.CalibrationStatus.CALIBRATED

    # Validation failures (InspectError) -> false, never an exception.
    cap.fov_horizontal_deg = float("nan")
    assert not cap.is_production_ready()
    assert not core.is_scanner_production_ready(cap)
    with pytest.raises(core.InspectRuntimeError) as exc:
        core.validate_scanner_capability(cap, core.CapabilityValidation.REQUIRED)
    assert _error_payload(exc)["code"] == "CONFIG_INVALID"

    # A physically impossible point spacing reaches the cross-field check.
    cap.fov_horizontal_deg = 60.0
    cap.resolution.point_spacing_mm = 1e9
    assert not cap.is_production_ready()
    assert not core.is_scanner_production_ready(cap)

    # Sanity: with the fields repaired the same object is production ready
    # again, so the false results above came from rejection, not a sticky flag.
    cap.resolution.point_spacing_mm = 0.1
    assert cap.is_production_ready()


# ---------------------------------------------------------------------------
# §3.1: bounded recursion over external JSON
# ---------------------------------------------------------------------------
def test_scanner_template_extensions_depth_is_bounded():
    doc = _template_dict()
    doc["extensions"] = _nested_json(10)
    cap = core.parse_scanner_capability(json.dumps(doc), source="audit-template")
    assert cap.scanner_id == "audit-template"

    doc["extensions"] = _nested_json(200)
    with pytest.raises(core.InspectRuntimeError) as exc:
        core.parse_scanner_capability(json.dumps(doc), source="deep-template.json")
    payload = _error_payload(exc)
    assert payload["code"] == "CONFIG_INVALID"
    details = json.loads(payload["details"]) if isinstance(payload["details"], str) else payload["details"]
    assert details["field"] == "extensions"
    assert details["max_depth"] == 64
    assert details["source"] == "deep-template.json"


def test_config_placeholder_walk_depth_is_bounded():
    robot = json.loads(_config_text("robot"))
    robot["audit_deep"] = _nested_json(200)
    robot_text = json.dumps(robot)

    with pytest.raises(core.InspectRuntimeError) as exc:
        core.ConfigLoader.validate_runtime_ready_from_text(
            robot_text, _config_text("sensors"), _config_text("cell"),
            _config_text("fidelity"))
    payload = _error_payload(exc)
    assert payload["code"] == "CONFIG_INVALID"
    details = json.loads(payload["details"]) if isinstance(payload["details"], str) else payload["details"]
    assert details["max_depth"] == 64
    assert details["path"].startswith("robot.audit_deep.child")

    with pytest.raises(core.InspectRuntimeError) as exc:
        core.ConfigLoader.build_kernel_params_from_text(
            robot_text, _config_text("sensors"), _config_text("cell"),
            _config_text("fidelity"), False)
    assert _error_payload(exc)["code"] == "CONFIG_INVALID"


# ---------------------------------------------------------------------------
# §3.3: ParseScannerCapability() uses its source label
# ---------------------------------------------------------------------------
def test_scanner_parse_error_carries_source_context():
    doc = _template_dict()
    doc["sensor_type"] = "tof"

    with pytest.raises(core.InspectRuntimeError) as exc:
        core.parse_scanner_capability(json.dumps(doc), source="custom-preset.json")
    payload = _error_payload(exc)
    assert payload["code"] == "CONFIG_INVALID"
    details = json.loads(payload["details"]) if isinstance(payload["details"], str) else payload["details"]
    assert details["field"] == "sensor_type"
    assert details["source"] == "custom-preset.json"

    with pytest.raises(core.InspectRuntimeError) as exc:
        core.parse_scanner_capability(json.dumps(doc))
    payload = _error_payload(exc)
    details = json.loads(payload["details"]) if isinstance(payload["details"], str) else payload["details"]
    assert "source" not in details


# ---------------------------------------------------------------------------
# §3.2: ReachabilityFlags (named struct, unchanged Python surface)
# ---------------------------------------------------------------------------
def _evaluate_with_flags(**flags):
    cap = _capability()
    fov = core.make_effective_fov(cap)
    pose = core.Pose.from_isometry(_look_down_pose())
    point = np.array((0.0, 0.0, 0.0))
    normal = np.array((0.0, 0.0, 1.0))
    return core.evaluate_measurability(
        point, normal, pose, cap, fov, None, core.MeasurabilityPolicy(),
        pose_id="audit-pose", **flags)


def test_reachability_flags_keep_named_semantics():
    reasons = core.reason_names
    verdict = _evaluate_with_flags(ik_reachable=0, axis_reachable=1, collision_free=1)
    assert "ik_unreachable" in reasons(verdict.reason_mask)
    assert "axis_unreachable" not in reasons(verdict.reason_mask)
    assert "collision_detected" not in reasons(verdict.reason_mask)

    verdict = _evaluate_with_flags(ik_reachable=1, axis_reachable=0, collision_free=1)
    assert "axis_unreachable" in reasons(verdict.reason_mask)
    assert "ik_unreachable" not in reasons(verdict.reason_mask)

    verdict = _evaluate_with_flags(ik_reachable=1, axis_reachable=1, collision_free=0)
    assert "collision_detected" in reasons(verdict.reason_mask)

    # Out-of-range tri-state values still fail closed as INPUT_INVALID.
    verdict = _evaluate_with_flags(ik_reachable=2, axis_reachable=1, collision_free=1)
    assert verdict.primary_reason == "input_invalid"

    # Positional and keyword calls address the same named slots.
    cap = _capability()
    fov = core.make_effective_fov(cap)
    pose = core.Pose.from_isometry(_look_down_pose())
    point = np.array((0.0, 0.0, 0.0))
    normal = np.array((0.0, 0.0, 1.0))
    positional = core.evaluate_measurability(
        point, normal, pose, cap, fov, None, core.MeasurabilityPolicy(),
        1, 0, 1, "audit-pose")
    keyword = _evaluate_with_flags(ik_reachable=1, axis_reachable=0, collision_free=1)
    assert positional.reason_mask == keyword.reason_mask
    assert positional.primary_reason == keyword.primary_reason


# ---------------------------------------------------------------------------
# §3.2: stage geometry / plan helpers take named structs
# ---------------------------------------------------------------------------
def test_stage_bindings_keep_positional_and_keyword_constructors():
    cap = _capability()
    fov = core.make_effective_fov(cap)
    policy = core.MeasurabilityPolicy()

    positional = core.StageGeometry(fov, policy, 300.0, 700.0, 490.0)
    assert positional.min_working_distance_mm == 300.0
    assert positional.max_working_distance_mm == 700.0
    assert positional.best_working_distance_mm == 490.0
    assert positional.incidence_best_deg == 0.0

    keyword = core.StageGeometry(
        fov=fov, policy=policy, min_working_distance_mm=300.0,
        max_working_distance_mm=700.0, best_working_distance_mm=490.0,
        incidence_best_deg=10.0, incidence_max_deg=45.0, dof_half_mm=40.0,
        reference_footprint_mm=340.0)
    assert keyword.incidence_best_deg == 10.0
    assert keyword.incidence_max_deg == 45.0
    assert keyword.dof_half_mm == 40.0
    assert keyword.reference_footprint_mm == 340.0

    plan = core.StagePlan(
        target_chunk_samples=1024, target_chunk_poses=32, time_budget_ms=12.5,
        memory_budget_bytes=4096, bytes_per_sample=64, allow_cpu_fallback=True)
    assert plan.target_chunk_samples == 1024
    assert plan.target_chunk_poses == 32
    assert plan.time_budget_ms == 12.5
    assert plan.memory_budget_bytes == 4096
    assert plan.bytes_per_sample == 64
    assert plan.allow_cpu_fallback is True

    defaults = core.StagePlan()
    assert defaults.target_chunk_samples == 65536
    assert defaults.target_chunk_poses == 8192
    assert defaults.allow_cpu_fallback is False


# ---------------------------------------------------------------------------
# M2/M3: deterministic arm-reach sampling is configurable
# ---------------------------------------------------------------------------
def test_planner_settings_expose_arm_reach_sampling():
    settings = core.PlannerSettings()
    assert settings.arm_reach_sample_count == 256
    assert settings.arm_reach_seed == 0x5EED

    planner = core.Planner(core.Scene())
    planner.set_settings(settings)

    settings.arm_reach_sample_count = 1024
    settings.arm_reach_seed = 7
    planner.set_settings(settings)
    applied = planner.settings()
    assert applied.arm_reach_sample_count == 1024
    assert applied.arm_reach_seed == 7

    settings.arm_reach_sample_count = 0
    with pytest.raises(core.InspectRuntimeError) as exc:
        planner.set_settings(settings)
    payload = _error_payload(exc)
    assert payload["code"] == "CONFIG_INVALID"
    details = json.loads(payload["details"]) if isinstance(payload["details"], str) else payload["details"]
    assert details["field"] == "planner.arm_reach_sample_count"
    assert details["value"] == 0


# ---------------------------------------------------------------------------
# §3.2: string-parameter order is locked by tests
# ---------------------------------------------------------------------------
def test_parse_json_argument_order_is_locked():
    with pytest.raises(core.InspectRuntimeError) as exc:
        core.ConfigLoader.parse_json("{not json", "order-lock-source.json")
    payload = _error_payload(exc)
    assert payload["code"] == "CONFIG_INVALID"
    details = json.loads(payload["details"]) if isinstance(payload["details"], str) else payload["details"]
    assert details["source"] == "order-lock-source.json"
    assert "order-lock-source.json" in payload["message"]


def test_resolve_config_warnings_argument_order_is_locked():
    cell = _config_text("cell")
    sensors = _config_text("sensors")
    fidelity = _config_text("fidelity")

    positional = core.resolve_config_warnings(cell, sensors, fidelity, "mid")
    keyword = core.resolve_config_warnings(
        cell_json=cell, sensors_json=sensors, fidelity_json=fidelity, level="mid")
    assert positional == keyword

    # cell and sensors are different document shapes: swapping them must fail
    # inside the sensors parser instead of silently resolving the wrong slots.
    with pytest.raises(core.InspectRuntimeError) as exc:
        core.resolve_config_warnings(sensors, cell, fidelity, "mid")
    payload = _error_payload(exc)
    assert payload["code"] == "CONFIG_INVALID"
    assert "sensors.area_structured_light" in payload["message"]
