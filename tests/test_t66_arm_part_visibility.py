# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T66 -- unchecking one robot-arm row must not hide the whole arm.

The scene tree folds the robot into three rows (base / joint links / tool).
All three used to drive the single ``arm`` layer, so unchecking any one of
them cleared ``layers["arm"]`` and the whole robot vanished.  The fix gives
the base and joint-link rows their own switch on top of that layer, and makes
the tool row drive the Scanner mounted on ``tool0`` (the URDF gripper meshes
are replaced by it).  These tests pin the scene-level result, not just the
state flags.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from sim import robot_kinematics, studio_gui, studio_state, urdf_visual

ROOT = Path(__file__).resolve().parents[1]
DEMO_ARM = ROOT / "configs" / "demo_arm.urdf"
BASE_COUNT = 6          # base_link has six primitive visuals
LINK_COUNT = 20         # link_1..link_5 together
SCANNER_COUNT = 19      # mounted scanner assembly (body, cage, FOV, targets, status)


class _RecordingScene:
    """Minimal Open3D scene double that records which names were added."""

    def __init__(self) -> None:
        self.items: Dict[str, Any] = {}

    def clear_geometry(self) -> None:
        self.items.clear()

    def add_geometry(self, name: str, geometry: Any, material: Any) -> None:
        self.items[name] = geometry

    def remove_geometry(self, name: str) -> None:
        self.items.pop(name, None)

    def has_geometry(self, name: str) -> bool:
        return name in self.items

    def set_background(self, *_args: Any) -> None:
        pass

    def set_lighting(self, *_args: Any) -> None:
        pass

    def show_ground_plane(self, *_args: Any) -> None:
        pass

    def set_geometry_transform(self, *_args: Any) -> None:
        pass


def _scene_workspace():
    """Bare workspace with the demo URDF, a fake scene and default layers."""
    o3d = pytest.importorskip("open3d")
    rendering = pytest.importorskip("open3d.visualization.rendering")
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.o3d = o3d
    ws.rendering = rendering
    ws.scene = _RecordingScene()
    ws.state = studio_state.StudioState()
    ws.payload = {
        "scene_dataset": {},
        "coverage_payload": {},
        "trajectory_payload": {},
    }
    robot = urdf_visual.parse_urdf_visual(str(DEMO_ARM))
    ws._urdf = robot
    ws._robot_kin = robot_kinematics.RobotKinematics(robot, tip_link="tool0")
    ws._imported_mesh = None
    ws._imported_bounds = None
    ws._imported_geometry = None
    ws._added_props = {}
    ws._prop_boxes = {}
    ws._scan = None
    ws._scan_mesh = None
    ws._timeline_frame = None
    ws._collision_highlight_links = frozenset()
    ws._collision_highlight_names = []
    ws._scene_dirty = False
    return ws


def _names(ws: Any) -> list[str]:
    return list(ws.scene.items)


def _base_names(ws: Any) -> list[str]:
    return [name for name in _names(ws) if name.startswith("urdf:base_link:")]


def _link_names(ws: Any) -> list[str]:
    return [name for name in _names(ws) if name.startswith("urdf:link_")]


def _scanner_names(ws: Any) -> list[str]:
    return [name for name in _names(ws) if name.startswith("scanner_")]


def test_hiding_one_arm_row_keeps_the_rest_of_the_robot_visible():
    ws = _scene_workspace()
    ws._populate_scene()
    assert len(_base_names(ws)) == BASE_COUNT
    assert len(_link_names(ws)) == LINK_COUNT
    assert len(_scanner_names(ws)) == SCANNER_COUNT
    assert not any(name.startswith("urdf:tool0:") for name in _names(ws))

    # Uncheck "基座": only the base disappears.
    ws.state.arm_parts["arm_base"] = False
    ws._populate_scene()
    assert _base_names(ws) == []
    assert len(_link_names(ws)) == LINK_COUNT
    assert len(_scanner_names(ws)) == SCANNER_COUNT

    # Uncheck "关节连杆": only the joint links disappear.
    ws.state.arm_parts["arm_base"] = True
    ws.state.arm_parts["arm_links"] = False
    ws._populate_scene()
    assert len(_base_names(ws)) == BASE_COUNT
    assert _link_names(ws) == []
    assert len(_scanner_names(ws)) == SCANNER_COUNT

    # Uncheck "末端工具": only the mounted Scanner disappears.
    ws.state.arm_parts["arm_links"] = True
    ws.state.layers["scanner"] = False
    ws._populate_scene()
    assert len(_base_names(ws)) == BASE_COUNT
    assert len(_link_names(ws)) == LINK_COUNT
    assert _scanner_names(ws) == []

    # The group eye still hides the whole robot (master layer + tool).
    studio_state.apply_action(
        ws.state, {"kind": "tree_group", "name": "root_arm", "value": False}
    )
    ws._populate_scene()
    assert _base_names(ws) == []
    assert _link_names(ws) == []
    assert _scanner_names(ws) == []


def test_arm_part_switch_rebuilds_the_scene_on_the_next_paint():
    ws = _scene_workspace()
    ws._populate_scene()
    cached = ws._scene_signature_cache
    assert cached is not None
    ws.state.arm_parts["arm_base"] = False
    assert ws._scene_signature() != cached
    ws._populate_scene()
    assert _base_names(ws) == []
    assert len(_link_names(ws)) == LINK_COUNT


def test_arm_part_of_maps_links_and_skeleton_to_their_rows():
    ws = _scene_workspace()
    assert ws._arm_part_of("urdf:base_link:0") == "arm_base"
    assert ws._arm_part_of("urdf:link_2:3") == "arm_links"
    assert ws._arm_part_of("urdf:tool0:4") == "arm_tool"
    assert ws._arm_part_of("arm_skeleton") == "arm_links"
    assert ws._arm_part_of("workpiece") == ""
