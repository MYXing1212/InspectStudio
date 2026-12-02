# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T18: honest parsing, one JSON error envelope, and truthful bookkeeping.

These tests lock the defects found in the second full audit of the Python
layer. Each one failed before the fix and describes the failure mode rather
than restating the implementation, so a future refactor that reintroduces the
shortcut breaks the test instead of shipping silently.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import inspect_core as core

from inspect_studio import agent, policies, scenario, target_spec
from inspect_studio.config import ConfigError, default_config_dir, load_config
from inspect_studio.object_axis_merge import merge_trajectories

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


# ---------------------------------------------------------------------------
# 1. Tracker camera extrinsics
# ---------------------------------------------------------------------------
def test_tracker_camera_keeps_an_explicit_zero_quaternion_component():
    """``qw == 0`` is a legal 180 degree rotation, not a missing value.

    The old ``value or default`` shortcut rewrote ``(0, 0, 1, 0)`` into the
    non-unit ``(1, 0, 1, 0)``, swinging every tracker camera by 90 degrees.
    The check targets the component parser directly: the shipped tracker may
    legitimately change pose (it is an uncalibrated simulation assumption),
    but an explicit zero must always survive parsing.
    """
    # An explicit 0.0 is a real component, not a missing value to default.
    assert scenario._quaternion_component({"qx": 0.0}, "qx", 1.0, "cam.qx") == 0.0
    assert scenario._quaternion_component({"qw": 0.0}, "qw", 1.0, "cam.qw") == 0.0
    # Only a *missing* key falls back to the default.
    assert scenario._quaternion_component({}, "qx", 1.0, "cam.qx") == 1.0

    cameras, _source = scenario._tracker_cameras(load_config(default_config_dir()))
    assert cameras, "shipped cell.json must describe at least one tracker camera"
    for camera in cameras:
        quaternion = camera["quaternion_wxyz"]
        norm = math.sqrt(sum(component * component for component in quaternion))
        assert math.isclose(norm, 1.0, rel_tol=1e-12), quaternion


def test_tracker_camera_rejects_a_non_positive_fov():
    """``fov_deg: 0`` used to fall through ``or 60.0`` and hide the mistake."""
    with pytest.raises(ConfigError) as excinfo:
        scenario._positive_fov({"fov_deg": 0.0}, "tracker.cameras[0]")

    assert "fov_deg" in excinfo.value.message


def test_tracker_camera_rejects_a_nan_quaternion_component():
    with pytest.raises(ConfigError):
        scenario._quaternion_component(
            {"qy": float("nan")}, "qy", 0.0, "tracker.cameras[0]"
        )


def test_tracker_camera_falls_back_to_simulation_assumptions():
    """The formal block is all TODO_CONFIRM, so the assumptions block wins.

    This pins the source so a future edit cannot quietly start reading the
    placeholder document and invent camera poses.
    """
    _cameras, source = scenario._tracker_cameras(load_config(default_config_dir()))

    assert source == "simulation_assumptions"


# ---------------------------------------------------------------------------
# 2. External axis limits
# ---------------------------------------------------------------------------
def _config_with_external_axis(tmp_path: Path, **axis: object):
    """Copies the shipped configs and injects one external axis entry."""
    target = tmp_path / "cfg"
    shutil.copytree(CONFIGS, target)
    robot_path = target / "robot.json"
    document = json.loads(robot_path.read_text(encoding="utf-8-sig"))
    entry = {
        "id": "turntable",
        "kind": "rotational",
        "limit_min": -1.0,
        "limit_max": 1.0,
        "enabled": True,
        "carried_object": False,
    }
    entry.update(axis)
    document["external_axes"] = [entry]
    robot_path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return load_config(target)


@pytest.mark.parametrize(
    "limits",
    [
        {"limit_min": 1.0, "limit_max": -1.0},
        {"limit_min": float("nan"), "limit_max": 1.0},
        {"limit_min": 0.0, "limit_max": float("inf")},
        {"limit_min": 1.0, "limit_max": 1.0},
    ],
    ids=["inverted", "nan_min", "infinite_max", "degenerate"],
)
def test_external_axis_limits_fail_loud(tmp_path, limits):
    """An unusable range used to survive parsing and only fail much later."""
    config = _config_with_external_axis(tmp_path, **limits)

    with pytest.raises(ConfigError) as excinfo:
        scenario._external_axes(config)

    assert "limit" in excinfo.value.message or "limit" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 3. Config file encoding
# ---------------------------------------------------------------------------
def test_config_reader_accepts_a_utf8_bom(tmp_path):
    """Notepad saves UTF-8 with a BOM; that must not read as invalid JSON."""
    target = tmp_path / "cfg"
    shutil.copytree(CONFIGS, target)
    cell = target / "cell.json"
    cell.write_text("\ufeff" + cell.read_text(encoding="utf-8"), encoding="utf-8")

    config = load_config(target)

    assert config.documents["cell"], "a BOM-prefixed document must still parse"


# ---------------------------------------------------------------------------
# 4. RL policy weights
# ---------------------------------------------------------------------------
def test_missing_policy_weights_is_a_configuration_error(tmp_path):
    """A typo'd path is operator error (exit 2), not an internal failure."""
    args = SimpleNamespace(policy="rl", policy_weights=str(tmp_path / "nope.json"))

    with pytest.raises(ConfigError) as excinfo:
        policies.make_policy(args)

    assert "--policy-weights" in excinfo.value.message


# ---------------------------------------------------------------------------
# 5. Target spec number validation
# ---------------------------------------------------------------------------
def _spec(**target: object):
    entry = {
        "id": "t1",
        "source_kind": "point_cloud_region",
        "points_mm": [[0.0, 0.0, 100.0]],
    }
    entry.update(target)
    return {"targets": [entry]}


@pytest.mark.parametrize(
    "target",
    [
        {"tolerance": {"position_tol_mm": float("nan")}},
        {"tolerance": {"coverage_threshold": float("nan")}},
        {"points_mm": [[float("nan"), 0.0, 100.0]]},
        {"points_mm": [[0.0, float("inf"), 100.0]]},
    ],
    ids=["nan_position_tol", "nan_coverage", "nan_point", "infinite_point"],
)
def test_target_spec_rejects_non_finite_numbers(target):
    """``nan <= 0`` is False, so NaN used to pass every positivity gate."""
    with pytest.raises(ConfigError):
        target_spec.build_targets_from_spec(_spec(**target), 42)


# ---------------------------------------------------------------------------
# 6. Agent schema agrees with the CLI on the enum spelling
# ---------------------------------------------------------------------------
def test_agent_target_schema_uses_the_singular_source_kind():
    """The CLI/spec layer accepts singular kinds; the agent schema said plural.

    Anything generated from the agent contract and fed to ``--target-spec`` was
    rejected as an unknown ``source_kind``.
    """
    schema = agent.get_schema("set_detection_targets")
    enum = schema["parameters"]["properties"]["source_kind"]["enum"]

    assert enum == list(target_spec.SOURCE_KINDS)


# ---------------------------------------------------------------------------
# 7. CLI usage errors keep the single-JSON-document contract
# ---------------------------------------------------------------------------
def test_parser_usage_error_emits_a_structured_error_document():
    environment = {key: value for key, value in __import__("os").environ.items()}
    environment.pop("PYTHONPATH", None)
    environment["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [sys.executable, "-m", "inspect_studio", "run", "--fidelity", "ultra"],
        cwd=str(ROOT),
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 2, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "error"
    assert payload["code"] == "CONFIG_INVALID"


def test_set_overrides_do_not_accumulate_across_parses():
    """``action="append"`` with ``default=[]`` mutated the shared default list."""
    from inspect_studio.cli import build_parser

    parser = build_parser()
    first = parser.parse_args(["run", "--set", "cell.scene.a=1"])
    second = parser.parse_args(["run"])

    assert first.overrides == ["cell.scene.a=1"]
    assert second.overrides is None


# ---------------------------------------------------------------------------
# 8. Cross-segment travel in the workpiece-axis merge
# ---------------------------------------------------------------------------
def _one_stop_trajectory(position, travel: float):
    waypoint = core.Waypoint()
    waypoint.q = [0.0] * 6
    pose = core.Pose()
    pose.position = list(position)
    waypoint.sensor_pose = pose
    waypoint.is_measurement = True
    waypoint.coverage_gain = 1.0
    waypoint.cumulative_coverage = 0.0
    waypoint.travel_from_prev_mm = 0.0
    waypoint.external_axis_values = []

    trajectory = core.Trajectory()
    trajectory.waypoints = [waypoint]
    trajectory.segments = []
    trajectory.total_travel_mm = float(travel)
    trajectory.valid = True
    return trajectory


def test_merge_counts_the_hop_between_segments():
    """``waypoint is trajectory.waypoints[0]`` was always False.

    ``def_readwrite`` rebuilds the list on every attribute access, so the first
    waypoint of segment N never matched and the hop from the last waypoint of
    segment N-1 was dropped from ``total_travel_mm``.
    """
    coverage = core.CoverageReport()
    coverage.per_point_covered = [1]
    coverage.global_coverage = 1.0

    first = _one_stop_trajectory((0.0, 0.0, 0.0), 10.0)
    second = _one_stop_trajectory((100.0, 0.0, 0.0), 5.0)

    merged = merge_trajectories([first, second], coverage)

    # 10 (segment 1) + 100 (hop) + 5 (segment 2), not 15.
    assert merged.total_travel_mm == pytest.approx(115.0)
    assert merged.waypoints[1].travel_from_prev_mm == pytest.approx(100.0)
