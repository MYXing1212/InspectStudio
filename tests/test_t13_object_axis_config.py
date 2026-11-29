# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T13 A: workpiece-side axis opt-in configuration gates."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

import inspect_core as core

from inspect_studio.config import ConfigError, load_config
from inspect_studio.scenario import build_kinematics, build_scenario

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"

MOUNT = {
    "position_mm": [320.0, -130.0, 40.0],
    "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
}


def _config(tmp_path: Path, axes: list) -> object:
    target = tmp_path / "configs"
    shutil.copytree(CONFIGS, target)
    robot_path = target / "robot.json"
    robot = json.loads(robot_path.read_text(encoding="utf-8"))
    robot["external_axes"] = axes
    robot_path.write_text(json.dumps(robot), encoding="utf-8")
    return load_config(str(target))


def _carried_axis(**extra: object) -> dict:
    axis = {
        "id": "table_rotary",
        "kind": "rotational",
        "limit_min": 0.0,
        "limit_max": 6.283185307179586,
        "enabled": True,
        "carried_object": True,
    }
    axis.update(extra)
    return axis


def _arm_axis() -> dict:
    return {
        "id": "arm_rail",
        "kind": "linear",
        "limit_min": 0.0,
        "limit_max": 100.0,
        "enabled": True,
        "carried_object": False,
    }


def test_object_axis_without_mount_is_still_rejected(tmp_path: Path):
    config = _config(tmp_path, [_carried_axis()])
    with pytest.raises(ConfigError, match="carried_object=true is not supported"):
        build_kinematics(config)
    with pytest.raises(ConfigError, match="carried_object=true is not supported"):
        build_scenario(config)


def test_object_axis_with_mount_is_accepted(tmp_path: Path):
    config = _config(
        tmp_path,
        [_carried_axis(mount_pose=MOUNT, grid_step=0.5, grid_max=16)],
    )
    scenario = build_scenario(config)
    assert scenario.scene.axes[0].has_mount_pose is True
    assert scenario.scene.axes[0].carried_object is True
    assert scenario.object_axis_meta[0].grid_step == 0.5
    assert build_kinematics(config).external_axis_count() == 0
    assert len(scenario.scene.axes) == 1


def test_mixed_carriage_is_rejected(tmp_path: Path):
    config = _config(
        tmp_path,
        [_carried_axis(mount_pose=MOUNT, grid_step=0.5), _arm_axis()],
    )
    with pytest.raises(ConfigError) as exc_info:
        build_scenario(config)
    assert exc_info.value.code == "CONFIG_INVALID"
    assert exc_info.value.field == "robot.external_axes"
    assert exc_info.value.violations[0]["reason"] == "mixed_carriage"


@pytest.mark.parametrize(
    "bad_pose",
    [
        {"position_mm": ["nan", 0.0, 0.0], "orientation_wxyz": [1.0, 0, 0, 0]},
        {"position_mm": [0.0, 0.0, 0.0], "orientation_wxyz": [1.0, 0, 0]},
        None,
    ],
)
def test_nonfinite_mount_pose_is_rejected(tmp_path: Path, bad_pose: object):
    config = _config(
        tmp_path, [_carried_axis(mount_pose=bad_pose, grid_step=0.5)]
    )
    with pytest.raises(ConfigError) as exc_info:
        build_scenario(config)
    assert exc_info.value.code == "CONFIG_INVALID"
    assert "carried_object=true is not supported" in exc_info.value.message


def test_workpiece_axis_is_not_bound_into_chain_json(tmp_path: Path):
    config = _config(
        tmp_path,
        [_carried_axis(mount_pose=MOUNT, grid_step=0.5, grid_max=8)],
    )
    chain_json = json.loads(build_kinematics(config).to_json())
    assert chain_json["external_axes"] == []
    assert core.workpiece_object_transform([], []) is not None
