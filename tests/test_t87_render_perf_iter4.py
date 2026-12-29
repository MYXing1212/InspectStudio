"""Render performance iteration 4: gizmo passes, prop transforms, sensor cache.

After iteration 2 the remaining per-frame CPU work was:

* ``_update_pose_transforms`` ~0.3-0.7 ms -- almost all of it re-setting the
  same identity/pose transform on ~70 static fixture and tracker props on
  every orbit repaint;
* ``_compose_gizmo`` ~1.1-1.3 ms -- two full-frame copies through
  ``draw_handles`` plus a font lookup that walked the system font directories
  twice per frame (~0.7 ms);
* ``_sensor_frame`` recomputed ``RobotKinematics.link_frames`` twice per
  repaint (~0.3 ms each) although the joints and tool offset did not change.

These tests pin the caches and the in-place second pass while keeping the
public "never mutate the caller's frame" contract.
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
    robot_kinematics,
    studio_gui,
    studio_state,
    tool_gizmo,
    urdf_visual,
    visualizer,
)

DEMO_ARM = ROOT / "configs" / "demo_arm.urdf"
WIDTH, HEIGHT = studio_gui._SCENE_W, studio_gui._SCENE_H


def _camera() -> tool_gizmo.GizmoCamera:
    return tool_gizmo.GizmoCamera.from_eye(
        (1200.0, -1300.0, 1050.0),
        (300.0, -250.0, 500.0),
        (0.0, 0.0, 1.0),
        studio_gui._SCENE_FOV_DEG,
        WIDTH,
        HEIGHT,
    )


def _frame(origin=(600.0, -450.0, 700.0)) -> np.ndarray:
    frame = np.eye(4)
    frame[:3, 3] = origin
    return frame


# ---------------------------------------------------------------------------
# Gizmo: in-place second pass and cached font
# ---------------------------------------------------------------------------


def test_font_lookup_is_cached_and_stable():
    first = tool_gizmo._handle_label_font()
    second = tool_gizmo._handle_label_font()
    assert first is second


def test_draw_handles_in_place_matches_the_copying_path():
    camera = _camera()
    frame = _frame()
    handles = tool_gizmo.build_handles(frame, "translate")
    origin = frame[:3, 3]
    base = np.full((HEIGHT, WIDTH, 3), 41, dtype=np.uint8)
    kept = base.copy()

    copied = tool_gizmo.draw_handles(
        base, camera, handles, origin, labels=True
    )
    target = base.copy()
    returned = tool_gizmo.draw_handles(
        target, camera, handles, origin, labels=True, in_place=True
    )
    assert returned is target
    assert np.array_equal(returned, copied)
    assert np.array_equal(base, kept), "default path must not mutate its input"


def test_compose_gizmo_matches_two_pass_result_and_keeps_input_intact():
    camera = _camera()
    frame = _frame()
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.state = studio_state.StudioState()
    ws._gizmo_drag = None
    ws._gizmo_frame = lambda: frame
    ws._gizmo_camera = lambda: camera
    base = np.full((HEIGHT, WIDTH, 3), 50, dtype=np.uint8)
    before = base.copy()

    out = studio_gui._StudioWorkspace._compose_gizmo(ws, base, frame, camera)
    expected = tool_gizmo.draw_handles(
        base, camera, tool_gizmo.build_axes(frame), frame[:3, 3], labels=False
    )
    expected = tool_gizmo.draw_handles(
        expected, camera, tool_gizmo.build_handles(frame, ws.state.gizmo_mode),
        frame[:3, 3], labels=True,
    )
    assert np.array_equal(out, expected)
    assert np.array_equal(base, before)


# ---------------------------------------------------------------------------
# Object transform cache
# ---------------------------------------------------------------------------


class _Scene:
    def __init__(self) -> None:
        self.calls = []
        self.fail = set()

    def set_geometry_transform(self, name, matrix):
        if name in self.fail:
            raise RuntimeError("missing prop")
        self.calls.append((name, np.asarray(matrix, dtype=float).copy()))


def _object_workspace():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.state = studio_state.StudioState()
    ws.scene = _Scene()
    ws._tracker_prop_names = ["tracker_a", "tracker_b"]
    ws._workpiece_prop_names = ["workpiece"]
    ws._fixture_prop_names = ["fixture_a", "fixture_b", "fixture_c"]
    ws._object_transform = lambda name: np.eye(4)
    ws._turntable_transform = lambda: np.eye(4)
    ws._workpiece_transform = lambda: np.eye(4)
    return ws


def test_identical_object_transforms_are_not_reapplied():
    ws = _object_workspace()
    setter = ws.scene.set_geometry_transform
    moved = studio_gui._StudioWorkspace._update_object_transforms(ws, setter)
    assert moved == 6
    assert len(ws.scene.calls) == 6

    ws.scene.calls.clear()
    assert studio_gui._StudioWorkspace._update_object_transforms(ws, setter) == 0
    assert ws.scene.calls == [], "unchanged props must not be re-set"


def test_changed_target_reapplies_only_that_target():
    ws = _object_workspace()
    setter = ws.scene.set_geometry_transform
    studio_gui._StudioWorkspace._update_object_transforms(ws, setter)
    ws.scene.calls.clear()

    rotated = np.eye(4)
    rotated[:3, :3] = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    ws._workpiece_transform = lambda: rotated
    ws._turntable_transform = lambda: rotated
    moved = studio_gui._StudioWorkspace._update_object_transforms(ws, setter)
    names = {name for name, _ in ws.scene.calls}
    assert moved == 4
    assert names == {"workpiece", "fixture_a", "fixture_b", "fixture_c"}
    assert "tracker_a" not in names


def test_failed_prop_setter_does_not_poison_the_cache():
    ws = _object_workspace()
    setter = ws.scene.set_geometry_transform
    ws.scene.fail.add("fixture_b")
    studio_gui._StudioWorkspace._update_object_transforms(ws, setter)
    assert "fixture" not in (ws._object_transforms_applied or {})
    ws.scene.fail.clear()
    ws.scene.calls.clear()
    studio_gui._StudioWorkspace._update_object_transforms(ws, setter)
    assert {name for name, _ in ws.scene.calls} == {
        "fixture_a", "fixture_b", "fixture_c"
    }


def test_scan_mesh_swap_invalidates_the_workpiece_transform_entry():
    o3d = pytest.importorskip("open3d")
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.o3d = o3d
    ws.state = studio_state.StudioState()
    ws._imported_mesh = None
    ws._scan_mesh_source = None
    ws._object_transforms_applied = {"workpiece": np.eye(4), "fixture": np.eye(4)}
    ws._scene_signature_cache = ("sig",)
    ws._scene_signature = lambda: ("sig",)
    ws._scan_active = lambda: True
    calls = []

    class _Dpg:
        pass

    ws.dpg = _Dpg()
    ws.scene = types.SimpleNamespace(
        remove_geometry=lambda name: calls.append(("remove", name))
    )
    ws._add_material = lambda slot, mesh, **kwargs: calls.append(("add", slot))
    mesh = visualizer._make_mesh(
        o3d,
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float),
        np.array([[0, 1, 2]]),
        (0.8, 0.8, 0.8),
    )
    studio_gui._StudioWorkspace._paint_scan_mesh(
        ws, mesh, np.full((3, 3), 0.5)
    )
    assert ("remove", "workpiece") in calls and ("add", "workpiece") in calls
    assert "workpiece" not in ws._object_transforms_applied
    assert "fixture" in ws._object_transforms_applied


# ---------------------------------------------------------------------------
# Sensor frame cache
# ---------------------------------------------------------------------------


def _kinematics_workspace():
    robot = urdf_visual.parse_urdf_visual(str(DEMO_ARM))
    kin = robot_kinematics.RobotKinematics(robot, tip_link="tool0")
    calls = []
    real_link_frames = kin.link_frames

    def counted_link_frames(joints):
        calls.append(np.asarray(joints, dtype=float).copy())
        return real_link_frames(joints)

    kin.link_frames = counted_link_frames
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.state = studio_state.StudioState()
    ws.payload = {
        "flange_to_sensor": {
            "translation_mm": [0.0, 0.0, 120.0],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        }
    }
    ws._robot_kin = kin
    ws.state.joint_angles = [0.2, -0.3, 0.4, 0.1, -0.2, 0.0]
    return ws, calls


def test_sensor_frame_is_cached_until_joints_or_tool_change():
    ws, calls = _kinematics_workspace()
    first = ws._sensor_frame()
    assert first is not None
    assert len(calls) == 1
    second = ws._sensor_frame()
    assert len(calls) == 1, "same joint vector must reuse the FK result"
    assert np.allclose(second, first)

    # Mutating the returned matrix must not poison the cache.
    second[0, 3] = -999.0
    third = ws._sensor_frame()
    assert len(calls) == 1
    assert np.allclose(third, first)

    ws.state.joint_angles = [0.2, -0.3, 0.4, 0.1, -0.2, 0.3]
    ws._sensor_frame()
    assert len(calls) == 2

    # A changed tool offset invalidates too.
    ws.payload["flange_to_sensor"]["translation_mm"] = [10.0, 0.0, 120.0]
    ws._sensor_frame()
    assert len(calls) == 3
