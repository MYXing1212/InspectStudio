# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T56 -- colliding arm links glow red while in penetration, then clear.

The operator's screenshot showed the elbow visibly interpenetrating while the
HUD stayed green; the score probe now catches that pose.  This suite pins the
visual half of the fix:

* only a real collision (negative clearance / blocking) highlights links --
  a pose merely inside the clearance margin keeps its authored colours;
* a self-collision collects both bodies (and excludes the other ``link_*`` if
  the pair is arm-vs-workpiece);
* the scene gets red, slightly inflated shells bound to the same per-link
  transform as the arm, without entering the picker/inspector prop boxes;
* resolving the collision removes every shell and binding, and asks the pump
  for one repaint so the red cannot linger on an idle canvas.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

from sim import pose_probe, pose_score, robot_kinematics, studio_gui, studio_state, urdf_visual

ROOT = Path(__file__).resolve().parents[1]
DEMO_ARM = ROOT / "configs" / "demo_arm.urdf"
PREFIX = studio_gui._COLLISION_HL_PREFIX


class _FakeScene:
    """Minimal Open3D Scene double: named geometry, removal and transforms."""

    def __init__(self) -> None:
        self.items: Dict[str, Any] = {}
        self.transforms: Dict[str, np.ndarray] = {}

    def add_geometry(self, name: str, geometry: Any, material: Any) -> None:
        self.items[name] = geometry

    def remove_geometry(self, name: str) -> None:
        self.items.pop(name, None)
        self.transforms.pop(name, None)

    def has_geometry(self, name: str) -> bool:
        return name in self.items

    def set_geometry_transform(self, name: str, matrix: Any) -> None:
        self.transforms[name] = np.asarray(matrix, dtype=float)


def _workspace(o3d: Any, rendering: Any) -> Any:
    robot = urdf_visual.parse_urdf_visual(str(DEMO_ARM))
    kin = robot_kinematics.RobotKinematics(robot, tip_link="tool0")
    zero = kin.link_frames(np.zeros(6))
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.o3d = o3d
    ws.rendering = rendering
    ws.scene = _FakeScene()
    ws.state = studio_state.StudioState()
    ws._urdf = robot
    ws._robot_kin = kin
    ws._pose_ref_frames = [np.asarray(f, dtype=float).copy() for f in zero]
    ws._pose_ref_inverse = [np.linalg.inv(f) for f in ws._pose_ref_frames]
    ws._pose_ref_source = "kinematics"
    ws._pose_bindings: List[Tuple[str, int]] = []
    ws._added_props = {}
    ws._prop_boxes = {}
    ws._collision_highlight_links = frozenset()
    ws._collision_highlight_names = []
    ws._scene_dirty = False
    frames_now = [np.asarray(f, dtype=float).copy() for f in zero]
    ws._current_frames = lambda: [f.copy() for f in frames_now]
    ws._pose_frame_source = lambda: "kinematics"
    ws._test_frames = frames_now
    ws._kin = kin

    def update_pose() -> int:
        moved = 0
        for name, index in list(ws._pose_bindings):
            delta = ws._test_frames[index] @ ws._pose_ref_inverse[index]
            ws.scene.set_geometry_transform(name, delta)
            moved += 1
        return moved

    ws._update_pose_transforms = update_pose
    return ws


def _scene_workspace():
    o3d = pytest.importorskip("open3d")
    rendering = pytest.importorskip("open3d.visualization.rendering")
    return _workspace(o3d, rendering)


def _shot_report() -> pose_score.CollisionReport:
    return pose_score.CollisionReport(
        available=True,
        collided=True,
        min_distance_mm=-71.6,
        pairs=[
            pose_score.CollisionPair(
                link_index=2,
                target="自碰撞（连杆 3 与连杆 4）",
                distance_mm=-71.6,
                self_collision=True,
                other_link_index=3,
                primitives=(2, 1),
            )
        ],
    )


def test_a_penetrating_self_collision_highlights_both_links_red():
    ws = _scene_workspace()
    changed = ws._sync_collision_highlight(_shot_report())
    assert changed is True
    assert ws._scene_dirty is True, "an idle canvas must repaint to show the red"
    shells = [name for name in ws.scene.items if name.startswith(PREFIX)]
    assert len(shells) >= 2
    owners = {index for name, index in ws._pose_bindings if name.startswith(PREFIX)}
    assert owners == {2, 3}
    assert all(_layer_group(name) == "arm" for name in shells)
    for name in shells:
        geometry = ws.scene.items[name]
        colours = np.asarray(geometry.vertex_colors)
        assert np.allclose(colours, list(studio_gui._COLLISION_HL_RGB), atol=1e-6)
        assert name in ws._added_props
        assert name not in ws._prop_boxes, "the highlight is an overlay, not a second object"
        assert name in ws.scene.transforms, "shell must be bound to its link frame"
    status = ws._collision_highlight_state()
    assert status["active"] is True
    assert status["link_indices"] == [2, 3]
    assert status["link_names"] == ["link_2", "link_3"]
    assert status["meshes"] == len(shells)


def test_clearing_the_collision_removes_every_shell_and_binding():
    ws = _scene_workspace()
    ws._sync_collision_highlight(_shot_report())
    assert any(name.startswith(PREFIX) for name in ws.scene.items)
    ws._scene_dirty = False
    clear = pose_score.CollisionReport(
        available=True,
        collided=False,
        min_distance_mm=80.0,
    )
    changed = ws._sync_collision_highlight(clear)
    assert changed is True
    assert ws._scene_dirty is True, "the cleared canvas must repaint"
    assert not any(name.startswith(PREFIX) for name in ws.scene.items)
    assert not any(name.startswith(PREFIX) for name in ws.scene.transforms)
    assert not any(name.startswith(PREFIX) for name in ws._pose_bindings)
    assert not any(name.startswith(PREFIX) for name in ws._added_props)
    assert ws._collision_highlight_state()["active"] is False
    assert ws._collision_highlight_state()["meshes"] == 0


def test_a_clearance_warning_does_not_paint_the_arm_red():
    ws = _scene_workspace()
    report = pose_score.CollisionReport(
        available=True,
        collided=False,
        min_distance_mm=7.5,
        pairs=[
            pose_score.CollisionPair(link_index=2, target="工件", distance_mm=7.5)
        ],
    )
    assert ws._collision_highlight_links_from_report(report) == frozenset()
    assert ws._sync_collision_highlight(report) is False
    assert ws.scene.items == {}
    # Even a collided report with only positive pairs falls back to the
    # nearest pair, and an unavailable probe never paints anything.
    assert ws._collision_highlight_links_from_report(None) == frozenset()
    assert (
        ws._collision_highlight_links_from_report(
            pose_score.CollisionReport(available=False, collided=True)
        )
        == frozenset()
    )


def test_arm_vs_workpiece_highlights_the_arm_link_only():
    ws = _scene_workspace()
    report = pose_score.CollisionReport(
        available=True,
        collided=True,
        min_distance_mm=-12.0,
        pairs=[
            pose_score.CollisionPair(link_index=4, target="工件", distance_mm=-12.0)
        ],
    )
    links = ws._collision_highlight_links_from_report(report)
    assert links == frozenset({4})
    ws._sync_collision_highlight(report)
    owners = {index for name, index in ws._pose_bindings if name.startswith(PREFIX)}
    assert owners == {4}
    # The tip link (tool0, index 6) is replaced by the mounted scanner in the
    # scene, so its gripper shell is skipped rather than painted over it.
    tip = pose_score.CollisionReport(
        available=True,
        collided=True,
        min_distance_mm=-10.0,
        pairs=[
            pose_score.CollisionPair(link_index=6, target="工件", distance_mm=-10.0)
        ],
    )
    ws._sync_collision_highlight(tip)
    assert not any(name.startswith(PREFIX) for name in ws.scene.items)


def test_highlight_skips_links_whose_arm_part_is_hidden():
    """Hiding a part row must not re-add red shells for its hidden links."""
    ws = _scene_workspace()
    ws.state.arm_parts["arm_links"] = False
    ws._sync_collision_highlight(_shot_report())  # link_2 / link_3
    assert not any(name.startswith(PREFIX) for name in ws.scene.items)

    ws.state.arm_parts["arm_links"] = True
    ws.state.arm_parts["arm_base"] = False
    base = pose_score.CollisionReport(
        available=True,
        collided=True,
        min_distance_mm=-10.0,
        pairs=[
            pose_score.CollisionPair(link_index=0, target="工件", distance_mm=-10.0)
        ],
    )
    ws._sync_collision_highlight(base)
    assert not any(name.startswith(PREFIX) for name in ws.scene.items)


def test_highlight_follows_the_pose_delta():
    ws = _scene_workspace()
    ws._sync_collision_highlight(_shot_report())
    shot = np.radians([0.0, 61.0, 70.1, 53.6, 0.0, 0.0])
    ws._test_frames[:] = ws._kin.link_frames(shot)
    ws._update_pose_transforms()
    for name, index in ws._pose_bindings:
        if not name.startswith(PREFIX):
            continue
        expected = ws._test_frames[index] @ ws._pose_ref_inverse[index]
        assert np.allclose(ws.scene.transforms[name], expected)


def test_a_new_urdf_clears_an_old_highlight_without_waiting_for_a_score_tick():
    ws = _scene_workspace()
    ws._sync_collision_highlight(_shot_report())
    assert ws._collision_highlight_state()["active"] is True
    ws._sync_collision_highlight(None)
    assert ws._collision_highlight_state()["active"] is False
    assert ws.scene.items == {}


def _layer_group(name: str) -> str:
    return studio_gui._layer_group(name)


def test_highlight_names_map_to_the_arm_layer_and_human_label():
    raw = f"{PREFIX}urdf:link_2:3"
    assert _layer_group(raw) == "arm"
    assert "link_2" in studio_gui._prop_label(raw)
    assert studio_gui._prop_label(raw) == studio_gui._prop_label("urdf:link_2:3")
