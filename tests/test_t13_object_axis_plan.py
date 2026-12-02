# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T13 A: Python-side slice orchestration and frozen JSON shape."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

import inspect_core as core

from inspect_studio.cli import _plan_core
from inspect_studio.config import ConfigError, load_config
from inspect_studio.object_axis_merge import merge_coverage
from inspect_studio.object_axis_plan import axis_grid
from proof_keys import PRE_PROOF_SHA256, strip_proof_keys
from test_t04_external_axis import (
    CURRENT_SHA256,
    P0C_STRIPPED_SHA256,
    REPORT_KEYS,
    golden_scene,
    make_planner,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
MOUNT = {
    "position_mm": [320.0, -130.0, 40.0],
    "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
}


def _args() -> argparse.Namespace:
    return argparse.Namespace(
        sensor=None,
        target_spec=None,
        target_coverage=0.1,
        # Axis behaviour is tested against the legacy sensor contract; the
        # shipped capability adds a min-scan-distance veto that would remove
        # the reference corner point and leave no axis sample to inspect.
        sensors=str(ROOT / "configs" / "sensors.json"),
    )


def _config(tmp_path: Path, axes: list) -> object:
    target = tmp_path / "configs"
    shutil.copytree(CONFIGS, target)
    robot_path = target / "robot.json"
    robot = json.loads(robot_path.read_text(encoding="utf-8"))
    robot["external_axes"] = axes
    robot_path.write_text(json.dumps(robot), encoding="utf-8")
    return load_config(str(target))


def _object_axis() -> dict:
    return {
        "id": "table_rotary",
        "kind": "rotational",
        "limit_min": 0.0,
        "limit_max": math.tau,
        "enabled": True,
        "carried_object": True,
        "mount_pose": MOUNT,
        "grid_step": math.pi,
        "grid_max": 4,
    }


def test_three_path_opt_in_plan(tmp_path: Path):
    default = _plan_core(_args(), load_config(str(CONFIGS)))
    assert all(
        waypoint.external_axis_values == []
        for waypoint in default["trajectory"].waypoints
    )

    without_mount = dict(_object_axis())
    without_mount.pop("mount_pose")
    with pytest.raises(ConfigError, match="carried_object=true is not supported"):
        _plan_core(_args(), _config(tmp_path / "no_mount", [without_mount]))

    configured = _plan_core(
        _args(), _config(tmp_path / "with_mount", [_object_axis()])
    )
    values = {
        tuple(waypoint.external_axis_values)
        for waypoint in configured["trajectory"].waypoints
    }
    assert values == {(0.0,), (math.pi,), (math.tau,)}
    assert 0.0 <= configured["coverage"].global_coverage <= 1.0
    assert configured["trajectory"].total_travel_mm > 0.0


def test_grid_order_is_axis0_slowest():
    metas = [
        SimpleNamespace(
            id="a", limit_min=0.0, limit_max=2.0, grid_step=1.0, grid_max=8
        ),
        SimpleNamespace(
            id="b", limit_min=10.0, limit_max=12.0, grid_step=1.0, grid_max=8
        ),
    ]
    assert axis_grid(metas) == [
        [0.0, 10.0], [0.0, 11.0], [0.0, 12.0],
        [1.0, 10.0], [1.0, 11.0], [1.0, 12.0],
        [2.0, 10.0], [2.0, 11.0], [2.0, 12.0],
    ]
    assert axis_grid([]) == []


def _payload(covered, quality, failures, gain, global_coverage, dispatch):
    return {
        "per_point_covered": covered,
        "per_point_best_quality": quality,
        "per_point_best_sigma_mm": [0.0] * len(covered),
        "per_point_worst_failure": failures,
        "selected_pose_indices": [0],
        "selected_poses": [core.Pose()],
        "per_pose_gain": [gain],
        "sweep_phases_used": [1],
        "dispatch": dispatch,
        "imagingDiagnostic": "geometric_proxy",
        "footprintBasis": "kNominalPlane",
        "standoffDeviationMm": 0.0,
        "backend": "cpu",
        "diagnostic": "ok",
        "global_coverage": global_coverage,
    }


def test_merge_coverage_union_not_sum():
    target = core.DetectionTarget()
    target.samples.positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    target.samples.normals = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    target.samples.weights = [1.0, 1.0]
    target.samples.ids = ["p0", "p1"]
    first = _payload([1, 0], [0.8, 0.0], [3, 9], 1.0, 0.5,
                     {"coverage_sample": 10})
    second = _payload([0, 1], [0.0, 0.6], [7, 2], 0.8, 0.5,
                      {"coverage_sample": 4})
    merged = merge_coverage([first, second], [target])
    assert list(merged.per_point_covered) == [1, 1]
    assert merged.global_coverage == pytest.approx(1.0)
    assert merged.per_point_worst_failure == [3, 2]
    assert json.loads(merged.dispatch_log_json)["coverage_sample"] == 14
    assert merged.selected_pose_indices == [0]
    assert merged.per_pose_gain == [1.0]


def test_no_new_json_keys(tmp_path: Path):
    default = _plan_core(_args(), load_config(str(CONFIGS)))
    configured = _plan_core(
        _args(), _config(tmp_path / "keys", [_object_axis()])
    )
    default_trajectory = json.loads(default["trajectory"].to_json())
    object_trajectory = json.loads(configured["trajectory"].to_json())
    assert set(object_trajectory["waypoints"][0]) == set(
        default_trajectory["waypoints"][0]
    )
    assert set(object_trajectory["coverage"]) == set(default_trajectory["coverage"])
    assert set(json.loads(configured["coverage"].to_json())) == set(
        default_trajectory["coverage"]
    )


def test_default_golden_unchanged():
    scene, target, poses, report = golden_scene()
    trajectory = make_planner(scene, report).plan(
        [target], poses, scene, core.RuleBasedPolicy()
    )
    text = trajectory.to_json()
    stripped = text.replace('"external_axis_values":[],', "")
    assert hashlib.sha256(stripped.encode("utf-8")).hexdigest() == CURRENT_SHA256
    # Attribution of the appended proof keys (13 -> 17), see tests/proof_keys.py.
    before_a3 = strip_proof_keys(stripped)
    assert (hashlib.sha256(before_a3.encode("utf-8")).hexdigest()
            == PRE_PROOF_SHA256)
    for key in REPORT_KEYS:
        before_a3 = before_a3.replace(key, "")
    assert (
        hashlib.sha256(before_a3.encode("utf-8")).hexdigest()
        == P0C_STRIPPED_SHA256
    )
    assert trajectory.collision_query_count == 1
