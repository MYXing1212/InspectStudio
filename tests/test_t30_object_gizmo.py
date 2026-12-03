"""T30: 可移动 Tracker / 工件 + 右键 Gizmo 菜单 + W 坐标系切换。

现场反馈的四项要求：

* Tracker 也能移动和调姿，旋转轴必须在三脚架云台关节处；
* 被测物也能移动和调姿；
* 预览窗口右键菜单切换平移 / 旋转 / 隐藏 Gizmo；
* Gizmo 显示时按 W 切换世界 / 局部坐标系，渲染和拖拽同步变化。

这些是 GUI 侧的夹具姿态（与转台同一性质），绝不回写规划内核。
"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import (  # noqa: E402
    robot_kinematics, scene_props, sensor_views, studio_gui, studio_state, tool_gizmo,
)

_CAMERAS = [
    {
        "id": "CAM0",
        "position_mm": [250.0, -180.0, 1000.0],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "preview_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "fov_deg": 60.0,
    },
    {
        "id": "CAM1",
        "position_mm": [250.0, 180.0, 1000.0],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "preview_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "fov_deg": 60.0,
    },
]


def _workspace() -> tuple:
    """Bare workspace; no Open3D/DPG context is created."""
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.state = studio_state.StudioState()
    ws.payload = {
        "scene_dataset": {
            "cameras": _CAMERAS,
            "workpiece": {
                "vertices": [[-100.0, -100.0, 0.0], [100.0, 100.0, 200.0]],
                "triangles": [],
            },
        }
    }
    ws._applied = []

    def apply(action):
        ws._applied.append(dict(action))
        return studio_state.apply_action(ws.state, action)

    ws._apply = apply
    ws._pending_keys = []
    ws._pending_commands = []
    return ws


def _camera() -> tool_gizmo.GizmoCamera:
    return tool_gizmo.GizmoCamera.from_eye(
        (0.0, -1600.0, 1000.0), (250.0, 0.0, 900.0), (0.0, 0.0, 1.0),
        50.0, 1440, 900,
    )


def _drag_pixels(camera, frame, axis: int = 0) -> tuple:
    handles = tool_gizmo.build_handles(frame, "translate")
    pixels, _visible = camera.project(handles[axis].line)
    start = pixels[0]
    direction = pixels[1] - pixels[0]
    direction /= float(np.linalg.norm(direction))
    return start, start + direction * 70.0


# ---------------------------------------------------------------------------
# State / pure maths
# ---------------------------------------------------------------------------


def test_fixture_pose_actions_round_trip_and_reject_bad_vectors():
    state = studio_state.StudioState()
    assert studio_state.apply_action(
        state, {"kind": "gizmo_target", "value": "tracker"}
    ) == "gizmo_target:tracker"
    assert studio_state.apply_action(
        state, {"kind": "gizmo_frame", "value": "world"}
    ) == "gizmo_frame:world"
    assert studio_state.apply_action(
        state,
        {
            "kind": "object_pose", "name": "tracker",
            "value": {"position_mm": [10.0, 0.0, 0.0], "rpy_deg": [0.0, 0.0, 30.0]},
        },
    ).startswith("object_pose:")
    assert state.tracker_pose["position_mm"] == [10.0, 0.0, 0.0]
    assert state.tracker_pose["rpy_deg"][2] == pytest.approx(30.0)
    snapshot = state.to_dict()
    assert snapshot["gizmo_target"] == "tracker"
    assert snapshot["gizmo_frame"] == "world"
    assert snapshot["tracker_pose"]["position_mm"] == [10.0, 0.0, 0.0]

    before = dict(state.tracker_pose)
    assert studio_state.apply_action(
        state,
        {"kind": "object_pose", "name": "tracker", "value": {"position_mm": [1.0, 2.0]}},
    ) == "ignored:object_pose"
    assert state.tracker_pose == before
    assert studio_state.apply_action(
        state, {"kind": "object_pose_reset", "name": "tracker"}
    ).startswith("object_pose_reset:")
    assert state.tracker_pose["rpy_deg"] == [0.0, 0.0, 0.0]
    # W with no explicit value flips between the two conventions.
    assert studio_state.apply_action(state, {"kind": "gizmo_frame"}) == "gizmo_frame:local"


def test_tracker_rotation_pivot_is_the_tripod_head_joint():
    pivot = scene_props.tracker_pivot(_CAMERAS)
    assert np.allclose(pivot, [250.0, 0.0, 934.0])
    base = scene_props.tracker_base_frame(_CAMERAS)
    assert np.allclose(base[:3, 3], [250.0, 0.0, 1000.0])


def test_fixture_transform_rotates_about_the_pivot_not_the_world_origin():
    pivot = np.array([250.0, 0.0, 934.0])
    pose = {"position_mm": [0.0, 0.0, 0.0], "rpy_deg": [0.0, 0.0, 90.0]}
    matrix = tool_gizmo.object_pose_matrix(pose, pivot)

    def apply(point):
        return (matrix @ np.append(np.asarray(point, dtype=float), 1.0))[:3]

    assert np.allclose(apply(pivot), pivot)
    point = pivot + np.array([0.0, 100.0, 0.0])
    assert np.allclose(apply(point), pivot + np.array([-100.0, 0.0, 0.0]))


def test_world_and_local_gizmo_frames_share_the_pivot_but_not_the_axes():
    pivot = np.array([250.0, 0.0, 934.0])
    pose = {"position_mm": [20.0, 0.0, 0.0], "rpy_deg": [0.0, 0.0, 30.0]}
    local = tool_gizmo.object_gizmo_frame(pose, pivot, np.eye(3), "local")
    world = tool_gizmo.object_gizmo_frame(pose, pivot, np.eye(3), "world")
    assert np.allclose(local[:3, 3], pivot + [20.0, 0.0, 0.0])
    assert np.allclose(world[:3, 3], local[:3, 3])
    assert np.allclose(world[:3, :3], np.eye(3))
    assert np.allclose(
        local[:3, :3],
        robot_kinematics.rotation_from_rpy(0.0, 0.0, math.radians(30.0)),
    )


def test_gizmo_delta_folds_translation_and_rotation_without_drift():
    pivot = np.array([250.0, 0.0, 934.0])
    pose = {"position_mm": [10.0, 0.0, 0.0], "rpy_deg": [0.0, 0.0, 20.0]}
    start = tool_gizmo.object_gizmo_frame(pose, pivot, np.eye(3), "local")

    moved = start.copy()
    moved[:3, 3] += [5.0, -2.0, 0.0]
    translated = tool_gizmo.pose_from_gizmo_delta(pose, start, moved, "translate")
    assert translated["position_mm"] == pytest.approx([15.0, -2.0, 0.0])
    assert translated["rpy_deg"] == pytest.approx([0.0, 0.0, 20.0])

    turned = start.copy()
    turned[:3, :3] = (
        robot_kinematics.rotation_from_rpy(0.0, 0.0, math.radians(10.0))
        @ start[:3, :3]
    )
    rotated = tool_gizmo.pose_from_gizmo_delta(pose, start, turned, "rotate")
    assert rotated["position_mm"] == pytest.approx([10.0, 0.0, 0.0])
    assert rotated["rpy_deg"][2] == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# GUI wiring
# ---------------------------------------------------------------------------


def test_gizmo_follows_the_selected_fixture_and_the_world_switch():
    ws = _workspace()
    ws.state.gizmo_target = "tracker"
    tracker = ws._gizmo_frame()
    assert tracker is not None
    assert np.allclose(tracker[:3, 3], [250.0, 0.0, 934.0])

    ws.state.gizmo_frame = "world"
    world = ws._gizmo_frame()
    assert np.allclose(world[:3, :3], np.eye(3))

    ws.state.gizmo_target = "workpiece"
    part = ws._gizmo_frame()
    assert np.allclose(part[:3, 3], [0.0, 0.0, 100.0])


def test_tracker_drag_writes_a_fixture_pose_instead_of_an_ik_solution():
    ws = _workspace()
    ws.state.gizmo_target = "tracker"
    camera = _camera()
    ws._gizmo_camera = lambda: camera
    frame = ws._gizmo_frame()
    start, now = _drag_pixels(camera, frame)
    ws._gizmo_drag = {
        "mode": "translate", "axis": 0, "target": "tracker",
        "frame": frame.copy(), "pixel": tuple(start),
        "pose": {"position_mm": [0.0] * 3, "rpy_deg": [0.0] * 3},
    }
    ws._gizmo_drag_step(now)
    applied = ws._applied[-1]
    assert applied["kind"] == "object_pose"
    assert applied["name"] == "tracker"
    assert applied["value"]["position_mm"][0] > 1.0
    assert np.allclose(ws.state.tracker_pose["rpy_deg"], [0.0, 0.0, 0.0])


def test_world_mode_scanner_drag_restores_the_sensor_orientation_for_ik():
    ws = _workspace()
    ws.state.gizmo_target = "scanner"
    ws.state.gizmo_frame = "world"
    sensor = tool_gizmo.compose(
        (0.0, 0.0, 700.0),
        robot_kinematics.rotation_from_rpy(0.0, 0.0, math.radians(90.0)),
    )
    ws._sensor_frame = lambda: sensor
    camera = _camera()
    ws._gizmo_camera = lambda: camera
    frame = ws._gizmo_frame()
    assert np.allclose(frame[:3, :3], np.eye(3))
    start, now = _drag_pixels(camera, frame)
    calls = []
    ws._follow_tool_frame = lambda target, mode: calls.append((target.copy(), mode))
    ws._gizmo_drag = {
        "mode": "translate", "axis": 0, "target": "scanner",
        "frame": frame.copy(), "pixel": tuple(start), "sensor_frame": sensor.copy(),
    }
    ws._gizmo_drag_step(now)
    assert len(calls) == 1 and calls[0][1] == "translate"
    expected = tool_gizmo.drag_transform("translate", 0, frame, camera, start, now)
    assert expected is not None
    assert np.allclose(calls[0][0][:3, :3], expected[:3, :3] @ sensor[:3, :3])
    assert np.allclose(calls[0][0][:3, 3], expected[:3, 3])


def test_fixture_props_move_by_transform_without_rebuilding():
    ws = _workspace()
    studio_state.apply_action(
        ws.state,
        {"kind": "object_pose", "name": "tracker",
         "value": {"position_mm": [10.0, 0.0, 0.0]}},
    )
    ws._tracker_prop_names = ["tracker_body_0", "tracker_cameras"]
    ws._workpiece_prop_names = ["workpiece"]
    transforms = {}
    ws.scene = SimpleNamespace(
        set_geometry_transform=lambda name, matrix: transforms.__setitem__(
            name, np.asarray(matrix, dtype=float).copy()
        )
    )
    moved = ws._update_object_transforms(ws.scene.set_geometry_transform)
    assert moved == 3
    assert np.allclose(transforms["tracker_body_0"][:3, 3], [10.0, 0.0, 0.0])
    assert np.allclose(transforms["tracker_cameras"][:3, 3], [10.0, 0.0, 0.0])
    assert np.allclose(transforms["workpiece"][:3, :3], np.eye(3))


def test_tracker_preview_cameras_follow_the_fixture_pose():
    ws = _workspace()
    studio_state.apply_action(
        ws.state,
        {"kind": "object_pose", "name": "tracker",
         "value": {"position_mm": [10.0, 0.0, 0.0], "rpy_deg": [0.0, 0.0, 30.0]}},
    )
    ws._preview_workpiece = lambda: {"vertices": [], "triangles": []}
    ws._preview_markers = lambda _frames, _index: ({"ids": [], "positions": []}, None)
    ws._scene_focus = lambda: np.array([0.0, 0.0, 500.0])
    ws._current_frames = lambda: [np.eye(4)]
    ws._scanner_view_geometry = lambda: None
    ws._sensor_frame = lambda: None
    context = ws._preview_context()
    camera = context["cameras_2d"][0]
    matrix = ws._object_transform("tracker")
    origin = np.append(np.asarray(_CAMERAS[0]["position_mm"], dtype=float), 1.0)
    expected = (matrix @ origin)[:3]
    assert np.allclose(camera["position_mm"], expected, atol=1e-6)
    expected_frame = matrix @ tool_gizmo.compose(
        _CAMERAS[0]["position_mm"],
        sensor_views.quaternion_to_matrix(_CAMERAS[0]["preview_quaternion_wxyz"]),
    )
    actual_rotation = sensor_views.quaternion_to_matrix(camera["quaternion_wxyz"])
    assert np.allclose(actual_rotation, expected_frame[:3, :3], atol=1e-6)


def test_right_click_opens_the_popup_for_the_selected_object():
    ws = _workspace()
    ws.state.selected = "sensor_tracker"
    opened = []
    ws.dpg = SimpleNamespace(
        configure_item=lambda *_args, **_kwargs: None,
        open_popup=lambda tag: opened.append(tag),
        does_item_exist=lambda _tag: True,
    )
    ws._pointer = lambda: (12.0, 12.0)
    ws._preview_at = lambda _x, _y: "tracker_left"
    ws._in_scene = lambda _x, _y: False
    ws._on_context_menu_request()
    assert ws._context_menu_request
    ws._pump_context_menu()
    assert opened == ["gizmo_context_menu"]
    assert ws._context_target == "tracker"

    ws._pending_commands.append("gizmo_rotate")
    ws._pump_commands()
    assert ws.state.gizmo_target == "tracker"
    assert ws.state.gizmo_mode == "rotate"
    assert ws.state.gizmo_enabled is True


def test_right_click_on_a_tracker_preview_targets_the_tracker_without_tree_selection():
    ws = _workspace()
    ws.state.selected = ""
    ws.state.gizmo_target = "scanner"
    opened = []
    ws.dpg = SimpleNamespace(
        configure_item=lambda *_args, **_kwargs: None,
        open_popup=lambda tag: opened.append(tag),
        does_item_exist=lambda _tag: True,
    )
    ws._pointer = lambda: (12.0, 12.0)
    ws._preview_at = lambda _x, _y: "tracker_right"
    ws._in_scene = lambda _x, _y: False
    ws._on_context_menu_request()
    ws._pump_context_menu()
    assert opened == ["gizmo_context_menu"]
    assert ws._context_target == "tracker"


def test_w_toggles_the_displayed_and_solved_coordinate_frame():
    ws = _workspace()
    ws._sensor_frame = lambda: tool_gizmo.compose(
        (0.0, 0.0, 700.0), np.eye(3)
    )
    ws._pending_keys.append("gizmo_frame_toggle")
    ws._pump_keys()
    assert ws.state.gizmo_frame == "world"
    assert ws._gizmo_frame() is not None
    ws._pending_keys.append("gizmo_frame_toggle")
    ws._pump_keys()
    assert ws.state.gizmo_frame == "local"
