"""Render performance iteration 2: frame-guard sampling and pose-skip cache.

Profiling the 1440x900 Studio canvas (12-frame average, RTX 4070 Ti SUPER,
OpenGL read-back) showed:

* ``renderer.render_to_image`` 23.4 ms (GPU floor, unchanged),
* ``dpg.set_value`` 14.9 ms full / 3.5 ms half texture (DPG upload),
* ``_texture_data`` 6.1 ms full / 1.5 ms half (float RGBA pack, unchanged),
* ``_frame_problem`` 2.95 ms -- dominated by a full-frame mean in
  ``_blank_frame`` (2.8 ms) and ``np.max(axis=2)`` in ``_unlit_fraction``
  (1.0 ms),
* ``_update_pose_transforms`` 0.5 ms on *every* repaint, including
  camera-only orbits where the joint vector did not change.

This iteration subsamples the blank-frame mean, compares channels directly
for the unlit fraction, and caches the joint vector the arm bindings were
last moved to -- while invalidating that cache on every path that re-adds
geometry at its build pose (scene rebuild, preview restore, collision
shells, failed setter).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim import (  # noqa: E402
    pose_score,
    robot_kinematics,
    studio_gui,
    studio_state,
    urdf_visual,
)

DEMO_ARM = ROOT / "configs" / "demo_arm.urdf"


# ---------------------------------------------------------------------------
# Frame guard sampling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [(0, True), (1.4, True), (1.5, False), (2.0, False), (90, False)],
)
def test_blank_frame_subsampled_decision_matches_uniform_thresholds(value, expected):
    blank = studio_gui._StudioWorkspace._blank_frame
    large = np.full((300, 480, 3), value, dtype=np.float32)
    assert blank(large) is expected
    small = np.full((4, 4, 3), value, dtype=np.float32)
    assert blank(small) is expected


def test_blank_frame_subsampled_large_torn_frame_is_not_blank():
    blank = studio_gui._StudioWorkspace._blank_frame
    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    frame[200:] = 80
    assert blank(frame) is False
    # A genuinely all-black frame of the same size is still detected.
    assert blank(np.zeros((400, 600, 3), dtype=np.uint8)) is True


def test_unlit_fraction_matches_channel_reference_on_odd_frames():
    unlit = studio_gui._StudioWorkspace._unlit_fraction
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 12, size=(160, 240, 3), dtype=np.uint8)
    expected = float(np.mean(np.max(frame[::4, ::4, :3], axis=2) < 3))
    assert unlit(frame) == pytest.approx(expected, abs=1e-12)
    # Pixels with only one dark channel are not unlit.
    lit = np.zeros((64, 64, 3), dtype=np.uint8)
    lit[..., 2] = 3
    assert unlit(lit) == 0.0
    assert unlit(np.zeros((64, 64, 3), dtype=np.uint8)) == 1.0


def test_frame_problem_still_classifies_black_torn_and_complete():
    ws = object.__new__(studio_gui._StudioWorkspace)
    complete = np.full((80, 120, 3), 70, dtype=np.uint8)
    assert ws._frame_problem(complete) == ""
    assert ws._frame_problem(np.zeros((80, 120, 3), dtype=np.uint8)) == "black"
    torn = complete.copy()
    torn[:60] = 0
    assert ws._frame_problem(torn).startswith("torn")


# ---------------------------------------------------------------------------
# Pose transform skip cache
# ---------------------------------------------------------------------------


class _TransformScene:
    def __init__(self) -> None:
        self.transforms = {}
        self.calls = []
        self.items = set()
        self.fail_names = set()

    def set_geometry_transform(self, name, matrix):
        if name in self.fail_names:
            raise RuntimeError("gone")
        self.transforms[name] = np.asarray(matrix, dtype=float)
        self.calls.append(name)

    def add_geometry(self, name, geometry, material):
        self.items.add(name)
        self.transforms.pop(name, None)

    def remove_geometry(self, name):
        self.items.discard(name)
        self.transforms.pop(name, None)

    def has_geometry(self, name):
        return name in self.items


def _kinematics_workspace():
    robot = urdf_visual.parse_urdf_visual(str(DEMO_ARM))
    kin = robot_kinematics.RobotKinematics(robot, tip_link="tool0")
    zero = kin.link_frames(np.zeros(kin.dof))
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.state = studio_state.StudioState()
    ws.payload = {}
    ws.scene = _TransformScene()
    ws._robot_kin = kin
    ws._urdf = robot
    ws._pose_bindings = [("urdf:link_1:0", 1), ("scanner_body", len(zero) - 1)]
    ws._pose_ref_frames = [np.asarray(f, dtype=float).copy() for f in zero]
    ws._pose_ref_inverse = [np.linalg.inv(f) for f in ws._pose_ref_frames]
    ws._pose_ref_source = "kinematics"
    ws.state.joint_angles = [0.0] * kin.dof
    ws._scene_signature_cache = ("cached",)
    ws._added_props = {}
    ws._prop_boxes = {}
    ws._collision_highlight_links = frozenset()
    ws._collision_highlight_names = []
    ws._scene_dirty = False
    return ws, kin


def test_unchanged_joints_skip_the_pose_update_loop():
    ws, kin = _kinematics_workspace()
    first = studio_gui._StudioWorkspace._update_pose_transforms(ws)
    assert first == 2
    assert len(ws.scene.calls) == 2
    assert set(ws.scene.transforms) == {"urdf:link_1:0", "scanner_body"}

    # Camera-only repaint: same joints, nothing to move, no setter calls.
    second = studio_gui._StudioWorkspace._update_pose_transforms(ws)
    assert second == first
    assert len(ws.scene.calls) == 2

    # A joint change recomputes and reapplies.
    ws.state.joint_angles = [0.3, 0.0, 0.0, 0.0, 0.0, 0.0]
    third = studio_gui._StudioWorkspace._update_pose_transforms(ws)
    assert third == 2
    assert len(ws.scene.calls) == 4
    expected = np.asarray(kin.link_frames(ws.state.joint_angles)[1], dtype=float) @ ws._pose_ref_inverse[1]
    assert np.allclose(ws.scene.transforms["urdf:link_1:0"], expected)


def test_failed_setter_drops_the_skip_cache_so_the_next_frame_retries():
    ws, _ = _kinematics_workspace()
    ws.scene.fail_names = {"scanner_body"}
    moved = studio_gui._StudioWorkspace._update_pose_transforms(ws)
    assert moved == 1
    assert ws._pose_applied_joints is None
    ws.scene.fail_names.clear()
    studio_gui._StudioWorkspace._update_pose_transforms(ws)
    assert "scanner_body" in ws.scene.transforms


def test_restoring_hidden_props_reapplies_transforms_despite_unchanged_joints():
    ws, _ = _kinematics_workspace()
    ws.renderer = types.SimpleNamespace(scene=ws.scene)
    studio_gui._StudioWorkspace._update_pose_transforms(ws)
    assert ws._pose_applied_joints is not None
    ws._added_props = {"scanner_body": (object(), object())}
    ws.scene.calls.clear()
    ws.scene.transforms.clear()
    studio_gui._StudioWorkspace._restore_props(ws, ["scanner_body"])
    assert "scanner_body" in ws.scene.items
    assert "scanner_body" in ws.scene.transforms
    assert ws.scene.calls.count("scanner_body") >= 1


def test_collision_shells_receive_the_current_pose_when_joints_are_unchanged():
    pytest.importorskip("open3d.visualization.rendering")
    ws, kin = _kinematics_workspace()
    ws.o3d = pytest.importorskip("open3d")
    ws.rendering = pytest.importorskip("open3d.visualization.rendering")
    ws.state.joint_angles = [0.2, 0.4, 0.1, 0.0, 0.0, 0.0]
    studio_gui._StudioWorkspace._update_pose_transforms(ws)
    assert ws._pose_applied_joints is not None
    report = pose_score.CollisionReport(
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
    changed = ws._sync_collision_highlight(report)
    assert changed is True
    shells = [name for name in ws._collision_highlight_names]
    assert shells, "collision must add red shells"
    frames = kin.link_frames(ws.state.joint_angles)
    for name in shells:
        owner = dict(ws._pose_bindings)[name]
        expected = np.asarray(frames[owner], dtype=float) @ ws._pose_ref_inverse[owner]
        assert np.allclose(ws.scene.transforms[name], expected)
