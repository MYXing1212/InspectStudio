"""T24: tool-frame gizmo, IK following and the hand-built trajectory model.

Three contracts are pinned here.

**Projection.**  The gizmo draws into the same 1440x900 buffer Open3D renders,
so its camera has to be the exact inverse of ``Renderer.setup_camera``.  The
camera constant that matters is the *vertical* FOV: 50 degrees applied
vertically, 50 degrees scaled by the aspect horizontally.  These tests pin the
analytic identities (principal point, half-height at depth, half-width at
depth) that a one-off measurement against a rendered red sphere confirmed to
0.6 px; they run without a GPU on purpose.

**Drag maths.**  Translate solves the closest-approach parameter of the mouse
ray against the axis, rotate intersects the ring plane and takes a signed
angle.  Both are closed form, so "drag N pixels along the arrow moves the frame
N pixels' worth of millimetres" is an assertable identity, and an axis parallel
to the view ray must refuse rather than explode.

**Trajectory model.**  Groups are ordered point lists captured from the live
tool frame.  Insertion clamps (the listbox is one frame behind a click),
selecting a point does *not* bump the revision (the scene cache keys on it),
and a DOF change drops unreplayable points instead of feeding a 6-vector to a
7-axis arm.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import (
    robot_kinematics,
    scene_props,
    studio_gui,
    studio_state,
    tool_gizmo,
    trajectory_model,
    urdf_visual,
)

DEMO_URDF = Path(__file__).resolve().parents[1] / "configs" / "demo_arm.urdf"
FOV_DEG = 50.0
WIDTH, HEIGHT = 1440, 900


def _camera() -> tool_gizmo.GizmoCamera:
    return tool_gizmo.GizmoCamera.from_eye(
        (1200.0, -1300.0, 1050.0), (300.0, -250.0, 500.0), (0.0, 0.0, 1.0),
        FOV_DEG, WIDTH, HEIGHT,
    )


def _frame(origin=(300.0, -470.0, 500.0)) -> np.ndarray:
    frame = np.eye(4)
    frame[:3, 3] = origin
    return frame


def _rot(axis, degrees):
    angle = math.radians(degrees)
    unit = np.asarray(axis, dtype=float)
    unit = unit / np.linalg.norm(unit)
    skew = np.array(
        [[0.0, -unit[2], unit[1]], [unit[2], 0.0, -unit[0]], [-unit[1], unit[0], 0.0]]
    )
    return (
        math.cos(angle) * np.eye(3)
        + math.sin(angle) * skew
        + (1.0 - math.cos(angle)) * np.outer(unit, unit)
    )


# ---------------------------------------------------------------------------
# Camera: the projection the renderer actually installs
# ---------------------------------------------------------------------------
def test_camera_projects_the_look_at_point_to_the_principal_point():
    camera = _camera()
    pixels, visible = camera.project([camera.eye + camera.forward * 800.0])
    assert visible[0]
    assert pixels[0][0] == pytest.approx(WIDTH / 2.0, abs=1e-6)
    assert pixels[0][1] == pytest.approx(HEIGHT / 2.0, abs=1e-6)


def test_camera_uses_a_vertical_fov_scaled_by_the_aspect():
    """Half-height at depth d is d*tan(25 deg); half-width is that times aspect."""
    camera = _camera()
    depth = 900.0
    centre = camera.eye + camera.forward * depth
    half_height = depth * math.tan(math.radians(FOV_DEG) / 2.0)
    top, _ = camera.project([centre + camera.up * half_height])
    right, _ = camera.project([centre + camera.right * half_height * camera.width / camera.height])
    assert top[0][1] == pytest.approx(0.0, abs=1e-6)
    assert right[0][0] == pytest.approx(float(WIDTH), abs=1e-5)


def test_ray_and_project_are_inverses():
    camera = _camera()
    for pixel in ((10.0, 10.0), (700.0, 400.0), (1430.0, 890.0)):
        origin, direction = camera.ray(pixel)
        assert np.allclose(origin, camera.eye)
        point = origin + direction * 1500.0
        back, visible = camera.project([point])
        assert visible[0]
        assert back[0][0] == pytest.approx(pixel[0], abs=1e-6)
        assert back[0][1] == pytest.approx(pixel[1], abs=1e-6)


def test_points_behind_the_eye_are_reported_invisible():
    camera = _camera()
    _, visible = camera.project([camera.eye - camera.forward * 500.0])
    assert not visible[0]


# ---------------------------------------------------------------------------
# Handles and picking
# ---------------------------------------------------------------------------
def test_translate_handles_are_three_arrows_on_the_frame_axes():
    frame = _frame()
    handles = tool_gizmo.build_handles(frame, "translate", axis_length=100.0)
    assert [handle.axis for handle in handles] == [0, 1, 2]
    for index, handle in enumerate(handles):
        assert handle.head is not None and handle.head.shape == (3, 3)
        tip = frame[:3, 3] + np.eye(3)[:, index] * 100.0
        assert np.allclose(handle.head[0], tip, atol=1e-9)


def test_rotate_handles_are_closed_rings_in_the_frame_planes():
    frame = _frame()
    handles = tool_gizmo.build_handles(frame, "rotate", ring_radius=80.0, segments=32)
    for index, handle in enumerate(handles):
        assert handle.closed and handle.head is None
        assert len(handle.line) == 32
        radii = np.linalg.norm(handle.line - frame[:3, 3], axis=1)
        assert np.allclose(radii, 80.0, atol=1e-9)
        # The ring lies in the plane whose normal is the axis.
        offsets = handle.line - frame[:3, 3]
        assert np.allclose(offsets @ np.eye(3)[:, index], 0.0, atol=1e-9)


def test_axes_object_is_three_shafts_rooted_on_the_origin():
    frame = _frame()
    axes = tool_gizmo.build_axes(frame, axis_length=50.0)
    assert [handle.axis for handle in axes] == [0, 1, 2]
    for handle in axes:
        assert np.allclose(handle.line[0], frame[:3, 3])
        assert np.linalg.norm(handle.line[1] - handle.line[0]) == pytest.approx(50.0)


def test_pick_returns_the_arrow_under_the_cursor_and_nothing_elsewhere():
    camera = _camera()
    frame = _frame()
    handles = tool_gizmo.build_handles(frame, "translate")
    on_axis, _ = camera.project([handles[1].line[-1]])
    hit = tool_gizmo.pick(handles, camera, on_axis[0])
    assert hit is not None and hit.axis == 1
    assert tool_gizmo.pick(handles, camera, (4.0, 4.0)) is None


def test_pick_accepts_the_arrowhead_not_only_the_shaft():
    """The head is drawn but was not part of the grab area.

    At a close focus the 18 mm arrowhead is more than the 10 px pick
    tolerance away from the shaft end, so clicking the obvious arrow tip
    fell through to camera orbit.
    """
    target = np.array([300.0, -250.0, 500.0])
    far_eye = np.array([1200.0, -1300.0, 1050.0])
    close_eye = target + (far_eye - target) * 0.35
    camera = tool_gizmo.GizmoCamera.from_eye(
        close_eye, target, (0.0, 0.0, 1.0), FOV_DEG, WIDTH, HEIGHT
    )
    frame = _frame(origin=(300.0, -470.0, 500.0))
    handles = tool_gizmo.build_handles(frame, "translate")
    tip_px, tip_visible = camera.project([handles[1].head[0]])
    shaft_end_px, _ = camera.project([handles[1].line[-1]])
    assert bool(tip_visible[0])
    # The tip is well outside the default tolerance measured from the shaft.
    assert float(np.linalg.norm(tip_px[0] - shaft_end_px[0])) > 20.0
    hit = tool_gizmo.pick(handles, camera, tip_px[0])
    assert hit is not None and hit.axis == 1

    # The interior of the head is a grab area too, not just its outline.
    centre_px, _ = camera.project([handles[1].head.mean(axis=0)])
    centre_hit = tool_gizmo.pick(handles, camera, centre_px[0])
    assert centre_hit is not None and centre_hit.axis == 1


def test_pick_ignores_a_handle_that_lies_behind_the_camera():
    camera = _camera()
    origin = camera.eye - camera.forward * 400.0
    handle = tool_gizmo.Handle(
        mode="translate", axis=0,
        line=np.array([origin, origin + camera.right * 300.0]),
    )
    # The mirrored projection of that segment would sit on screen; the pick
    # must not report a phantom grab there.
    pixels, _visible = camera.project(handle.line)
    mirrored = np.array([WIDTH - pixels[:, 0], pixels[:, 1]]).T
    for pixel in mirrored:
        assert tool_gizmo.pick([handle], camera, pixel) is None


def test_draw_handles_returns_a_new_buffer_and_leaves_the_input_alone():
    camera = _camera()
    frame = _frame()
    buffer = np.full((HEIGHT, WIDTH, 3), 32, dtype=np.uint8)
    before = buffer.copy()
    drawn = tool_gizmo.draw_handles(
        buffer, camera, tool_gizmo.build_handles(frame, "translate"), frame[:3, 3],
        labels=True,
    )
    assert drawn is not buffer
    assert np.array_equal(buffer, before)
    assert int(np.abs(drawn.astype(int) - before.astype(int)).sum()) > 0


def test_draw_handles_without_handles_is_a_no_op():
    buffer = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    assert tool_gizmo.draw_handles(buffer, _camera(), [], (0.0, 0.0, 0.0)) is buffer


# ---------------------------------------------------------------------------
# Drag maths
# ---------------------------------------------------------------------------
def test_translate_drag_moves_the_frame_along_the_axis_by_the_mouse_distance():
    camera = _camera()
    frame = _frame()
    handles = tool_gizmo.build_handles(frame, "translate")
    start, _ = camera.project([handles[0].line[0]])
    # Move the cursor along the projected +X direction by 60 px.
    direction_px, _ = camera.project(
        [handles[0].line[0], handles[0].line[0] + np.array([10.0, 0.0, 0.0])]
    )
    step = direction_px[1] - direction_px[0]
    step = step / np.linalg.norm(step) * 60.0
    now = start[0] + step
    moved = tool_gizmo.drag_transform("translate", 0, frame, camera, start[0], now)
    assert moved is not None
    offset = moved[:3, 3] - frame[:3, 3]
    assert offset[0] > 1.0                                  # moved along +X
    assert np.allclose(offset[1:], 0.0, atol=0.5)           # and only along X
    assert np.allclose(moved[:3, :3], frame[:3, :3])        # no rotation
    # The grabbed point tracks the cursor: the new origin lands on (very near)
    # the mouse ray. The pixel-to-millimetre rate is depth dependent, so a
    # linear estimate from the start depth is ~27% out; this bound is about
    # 6 px, which is what "the handle follows the mouse" means on screen.
    origin, direction = camera.ray(now)
    rel = moved[:3, 3] - origin
    miss_mm = np.linalg.norm(rel - direction * float(rel @ direction))
    assert miss_mm * tool_gizmo.translate_px_per_mm(camera, moved[:3, 3]) <= 6.0
    # And it is monotonic in the mouse distance.
    further = tool_gizmo.drag_transform(
        "translate", 0, frame, camera, start[0], start[0] + step * 2.0
    )
    assert np.linalg.norm(further[:3, 3] - frame[:3, 3]) > np.linalg.norm(offset)


def test_translate_drag_refuses_an_axis_parallel_to_the_view_ray():
    camera = _camera()
    frame = _frame()
    # Point the Z axis straight at the camera: screen motion collapses to zero.
    look = -camera.forward
    frame[:3, :3] = np.column_stack(
        (np.cross(look, [0.0, 0.0, 1.0]) / np.linalg.norm(np.cross(look, [0.0, 0.0, 1.0])),
         np.cross(look, np.cross(look, [0.0, 0.0, 1.0])) / 1.0, look)
    )
    frame[:3, :3] = np.column_stack(
        (np.cross(look, np.array([0.0, 0.0, 1.0])), np.array([0.0, 0.0, 1.0]), look)
    )
    # Orthonormalise: the middle column must be perpendicular to `look`.
    second = np.cross(look, frame[:3, 0])
    frame[:3, :3] = np.column_stack((frame[:3, 0], second, look))
    frame[:3, :3] = frame[:3, :3] / np.linalg.norm(frame[:3, :3], axis=0)
    assert tool_gizmo.drag_transform(
        "translate", 2, frame, camera, (700.0, 450.0), (760.0, 470.0)
    ) is None


def test_rotate_drag_turns_the_frame_about_the_ring_axis():
    camera = _camera()
    frame = _frame()
    camera = tool_gizmo.GizmoCamera.from_eye(
        frame[:3, 3] + np.array([0.0, 0.0, 900.0]), frame[:3, 3], (0.0, 1.0, 0.0),
        FOV_DEG, WIDTH, HEIGHT,
    )
    handles = tool_gizmo.build_handles(frame, "rotate", ring_radius=100.0)
    ring = handles[2]          # ring in the XY plane, normal = Z
    first, _ = camera.project([ring.line[0]])
    quarter, _ = camera.project([ring.line[len(ring.line) // 4]])
    turned = tool_gizmo.drag_transform(
        "rotate", 2, frame, camera, first[0], quarter[0]
    )
    assert turned is not None
    assert np.allclose(turned[:3, 3], frame[:3, 3])  # rotation is about the origin
    # 64 segments -> a quarter ring is 16 steps, i.e. 90 degrees.
    angle = math.degrees(
        math.atan2(
            np.dot(np.cross(frame[:3, 0], turned[:3, 0]), [0.0, 0.0, 1.0]),
            np.dot(frame[:3, 0], turned[:3, 0]),
        )
    )
    assert angle == pytest.approx(90.0, abs=2.0)


def test_rotate_drag_leaves_the_frame_rotation_orthonormal():
    camera = _camera()
    frame = _frame()
    handles = tool_gizmo.build_handles(frame, "rotate")
    start, _ = camera.project([handles[0].line[0]])
    moved = tool_gizmo.drag_transform(
        "rotate", 0, frame, camera, start[0], (start[0][0] + 25.0, start[0][1] + 12.0)
    )
    assert moved is not None
    rotation = moved[:3, :3]
    assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(rotation) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Trajectory model
# ---------------------------------------------------------------------------
def _pose(x=0.0, y=0.0, z=0.0):
    matrix = np.eye(4)
    matrix[:3, 3] = [x, y, z]
    return matrix


def test_trajectory_points_capture_and_round_trip_their_pose():
    point = trajectory_model.TrajectoryPoint.capture([0.1] * 6, _pose(10.0, 20.0, 30.0))
    assert point.position_mm().tolist() == [10.0, 20.0, 30.0]
    assert point.to_dict()["q"] == [0.1] * 6
    restored = trajectory_model.TrajectoryPoint.from_dict(point.to_dict())
    assert np.allclose(restored.matrix(), point.matrix())


def test_a_point_rejects_a_pose_that_is_not_sixteen_floats():
    with pytest.raises(ValueError):
        trajectory_model.TrajectoryPoint.from_dict({"q": [0.0], "tool_pose": [1.0, 2.0]})


def test_insert_clamps_instead_of_raising():
    """The listbox selection lags the model by one frame; a clamp appends."""
    group = trajectory_model.TrajectoryGroup()
    group.add(trajectory_model.TrajectoryPoint.capture([0.0], _pose()))
    position = group.insert(99, trajectory_model.TrajectoryPoint.capture([1.0], _pose(1.0)))
    assert position == 1
    assert group.insert(-5, trajectory_model.TrajectoryPoint.capture([2.0], _pose(2.0))) == 0
    assert [point.q[0] for point in group.points] == [2.0, 0.0, 1.0]


def test_a_new_group_with_a_taken_name_gets_a_suffix():
    book = trajectory_model.TrajectoryBook()
    # The book starts with "轨迹组 1", so default names continue from there.
    first = book.new_group()
    second = book.new_group()
    assert book.groups[first].name == "轨迹组 2"
    assert book.groups[second].name == "轨迹组 3"
    third = book.new_group("轨迹组 2")
    assert book.groups[third].name == "轨迹组 2 (2)"
    assert book.active_group == third


def test_removing_the_last_group_clears_it_instead_of_leaving_none():
    book = trajectory_model.TrajectoryBook()
    book.add_point([0.0] * 6, _pose())
    assert book.remove_group(0) is True
    assert len(book.groups) == 1
    assert book.groups[0].points == []


def test_the_revision_moves_on_edits_and_holds_still_on_selection():
    book = trajectory_model.TrajectoryBook()
    book.add_point([0.0] * 6, _pose())
    book.add_point([0.1] * 6, _pose(1.0))
    settled = book.revision
    assert settled == 2
    # Selecting a point must not invalidate the scene geometry.
    studio_state.apply_action(
        studio_state.StudioState(trajectory=book), {"kind": "traj_point", "index": 0}
    )
    book.active_point = 0
    assert book.revision == settled
    book.insert_point(1, [0.2] * 6, _pose(2.0))
    assert book.revision == settled + 1
    book.remove_point(0)
    assert book.revision == settled + 2


def test_drop_dof_discards_points_that_cannot_be_replayed():
    book = trajectory_model.TrajectoryBook()
    book.add_point([0.0] * 6, _pose())
    book.add_point([0.0] * 7, _pose(1.0))
    assert book.drop_dof(7) == 1
    assert [len(point.q) for point in book.groups[0].points] == [7]
    assert book.drop_dof(7) == 0


def test_book_round_trips_through_a_dict():
    book = trajectory_model.TrajectoryBook()
    book.add_point([0.1] * 6, _pose(5.0, 0.0, 0.0))
    book.new_group("B")
    book.add_point([0.2] * 6, _pose(0.0, 5.0, 0.0))
    restored = trajectory_model.TrajectoryBook.from_dict(book.to_dict())
    assert [group.name for group in restored.groups] == [group.name for group in book.groups]
    assert restored.total_points == 2
    assert restored.active_group == book.active_group


def test_player_segment_durations_are_clamped_and_it_ends_on_the_last_point():
    # A 2 rad joint step takes 1.67 s at the nominal rate -> clamped to MAX.
    long_step = [
        trajectory_model.TrajectoryPoint.capture([0.0] * 6, _pose()),
        trajectory_model.TrajectoryPoint.capture([2.0] * 6, _pose(1.0)),
    ]
    assert trajectory_model.TrajectoryPlayer(long_step).duration == pytest.approx(
        trajectory_model.TrajectoryPlayer.MAX_SEGMENT_S
    )
    points = [
        trajectory_model.TrajectoryPoint.capture([0.0] * 6, _pose()),
        trajectory_model.TrajectoryPoint.capture([0.5] * 6, _pose(1.0)),
        trajectory_model.TrajectoryPoint.capture([0.5001] * 6, _pose(2.0)),
    ]
    player = trajectory_model.TrajectoryPlayer(points)
    # 0.5 rad / 1.2 rad/s = 0.417 s, between the two clamps.
    assert player.duration == pytest.approx(0.5 / 1.2)
    pose = None
    for _ in range(400):
        pose = player.tick(0.02)
        if player.finished:
            break
    assert player.finished
    assert player.tick(0.02) is None
    assert pose is not None and np.allclose(pose, [0.5001] * 6)
    # The second segment is a 4e-4 rad move: clamped up to the minimum so it
    # does not flash past in one frame.
    assert player.duration == pytest.approx(trajectory_model.TrajectoryPlayer.MIN_SEGMENT_S)


def test_player_with_one_point_is_finished_immediately():
    player = trajectory_model.TrajectoryPlayer(
        [trajectory_model.TrajectoryPoint.capture([0.0] * 6, _pose())]
    )
    assert player.finished
    assert player.tick(0.1) is None


# ---------------------------------------------------------------------------
# State transitions
# ---------------------------------------------------------------------------
def test_gizmo_mode_accepts_only_the_two_modes():
    state = studio_state.StudioState()
    assert state.gizmo_mode == "translate"
    assert studio_state.apply_action(state, {"kind": "gizmo_mode", "value": "rotate"}) == (
        "gizmo_mode:rotate"
    )
    assert studio_state.apply_action(state, {"kind": "gizmo_mode", "value": "scale"}) == (
        "ignored:gizmo_mode"
    )
    assert state.gizmo_mode == "rotate"


def test_traj_add_captures_the_current_joints_and_an_explicit_pose():
    state = studio_state.StudioState()
    state.joint_angles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    pose = _pose(1.0, 2.0, 3.0).reshape(-1).tolist()
    assert studio_state.apply_action(
        state, {"kind": "traj_add", "tool_pose": pose}
    ) == "traj_add:1/1"
    point = state.trajectory.point(0)
    assert point.q == state.joint_angles
    assert point.position_mm().tolist() == [1.0, 2.0, 3.0]


def test_traj_add_without_a_pose_falls_back_to_the_reported_tcp():
    state = studio_state.StudioState()
    state.tcp_pose = {"position_mm": [10.0, 20.0, 30.0], "rpy_deg": [0.0, 0.0, 90.0]}
    studio_state.apply_action(state, {"kind": "traj_add"})
    point = state.trajectory.point(0)
    assert point.position_mm().tolist() == [10.0, 20.0, 30.0]
    # A 90 degree yaw must show up in the rotation block, not be dropped.
    assert point.matrix()[0, 0] == pytest.approx(0.0, abs=1e-9)


def test_traj_add_rejects_a_malformed_pose_instead_of_storing_it():
    state = studio_state.StudioState()
    assert studio_state.apply_action(
        state, {"kind": "traj_add", "tool_pose": [1.0, 2.0]}
    ) == "ignored:traj_add"
    assert state.trajectory.total_points == 0


def test_traj_insert_lands_after_the_selected_point():
    state = studio_state.StudioState()
    for z in (0.0, 10.0, 20.0):
        studio_state.apply_action(
            state, {"kind": "traj_add", "tool_pose": _pose(0.0, 0.0, z).reshape(-1).tolist()}
        )
    studio_state.apply_action(state, {"kind": "traj_point", "index": 0})
    studio_state.apply_action(
        state, {"kind": "traj_insert", "tool_pose": _pose(0.0, 0.0, 5.0).reshape(-1).tolist()}
    )
    heights = [point.position_mm()[2] for point in state.trajectory.group().points]
    assert heights == [0.0, 5.0, 10.0, 20.0]


def test_traj_recall_restores_the_captured_joint_vector():
    state = studio_state.StudioState()
    state.joint_angles = [0.3] * 6
    studio_state.apply_action(state, {"kind": "traj_add", "tool_pose": _pose().reshape(-1).tolist()})
    state.joint_angles = [0.0] * 6
    assert studio_state.apply_action(state, {"kind": "traj_recall"}) == "traj_recall:applied"
    assert state.joint_angles == [0.3] * 6
    assert state.kinematics_mode == "traj"


def test_traj_remove_and_clear_keep_the_active_point_in_range():
    state = studio_state.StudioState()
    for index in range(3):
        studio_state.apply_action(
            state, {"kind": "traj_add", "tool_pose": _pose(index).reshape(-1).tolist()}
        )
    assert studio_state.apply_action(state, {"kind": "traj_remove"}) == "traj_remove:2"
    assert state.trajectory.active_point == 1
    assert studio_state.apply_action(state, {"kind": "traj_clear"}) == "traj_clear:2"
    assert state.trajectory.active_point == -1


def test_joint_limits_change_drops_trajectory_points_of_the_wrong_length():
    state = studio_state.StudioState()
    studio_state.apply_action(
        state, {"kind": "traj_add", "tool_pose": _pose().reshape(-1).tolist()}
    )
    studio_state.apply_action(
        state, {"kind": "joint_limits", "value": [[-1.0, 1.0]] * 7}
    )
    assert state.trajectory.total_points == 0


def test_state_snapshot_carries_the_gizmo_and_the_trajectory():
    state = studio_state.StudioState()
    studio_state.apply_action(
        state, {"kind": "traj_add", "tool_pose": _pose().reshape(-1).tolist()}
    )
    snapshot = state.to_dict()
    assert snapshot["gizmo_mode"] == "translate"
    assert snapshot["gizmo_enabled"] is True
    assert snapshot["trajectory"]["groups"][0]["points"][0]["q"] == [0.0] * 6


# ---------------------------------------------------------------------------
# Scene geometry
# ---------------------------------------------------------------------------
def test_trajectory_props_are_labelled_as_path_layer_geometry():
    import open3d as o3d

    book = trajectory_model.TrajectoryBook()
    book.add_point([0.0] * 6, _pose(0.0, 0.0, 0.0))
    book.add_point([0.0] * 6, _pose(100.0, 0.0, 0.0))
    props = scene_props.build_trajectory_prop(o3d, book)
    names = [name for name, _geometry, _shader in props]
    assert names == ["path_group_0_points", "path_group_0_line"]
    # The layer mapping is what makes the "路径线" checkbox hide these.
    assert all(studio_gui._layer_group(name) == "path" for name in names)


def test_a_single_point_group_gets_no_polyline():
    import open3d as o3d

    book = trajectory_model.TrajectoryBook()
    book.add_point([0.0] * 6, _pose())
    props = scene_props.build_trajectory_prop(o3d, book)
    assert [name for name, _g, _s in props] == ["path_group_0_points"]


def test_inactive_groups_are_drawn_dimmer_than_the_active_one():
    import open3d as o3d

    book = trajectory_model.TrajectoryBook()
    book.add_point([0.0] * 6, _pose())
    book.new_group("B")
    book.add_point([0.0] * 6, _pose(10.0, 0.0, 0.0))
    colours = {}
    for name, geometry, _shader in scene_props.build_trajectory_prop(o3d, book):
        colours[name] = np.asarray(geometry.vertex_colors).mean(axis=0)
    active = colours["path_group_1_points"]
    idle = colours["path_group_0_points"]
    assert active.sum() > idle.sum()


# ---------------------------------------------------------------------------
# Canvas mapping
# ---------------------------------------------------------------------------
def test_canvas_pixel_maps_through_the_cover_fit_uv_window():
    # A 1600x900 widget is wider than 16:10, so fit_uv crops top and bottom.
    uv = studio_gui.studio_layout.fit_uv(1600, 900)
    assert uv[1] > 0.0 and uv[3] < 1.0 and uv[0] == 0.0
    centre = studio_gui._pixel_from_rect((800.0, 450.0), (0.0, 0.0), (1600.0, 900.0), uv, (1440, 900))
    assert centre == pytest.approx((720.0, 450.0), abs=1e-6)
    # A quarter of the way in is a quarter of the (cropped) uv window, not of
    # the whole render.
    quarter = studio_gui._pixel_from_rect((400.0, 225.0), (0.0, 0.0), (1600.0, 900.0), uv, (1440, 900))
    assert quarter[0] == pytest.approx(360.0, abs=1e-6)
    # The top edge of the widget is a cropped part of the render, not pixel 0.
    top = studio_gui._pixel_from_rect((100.0, 0.0), (0.0, 0.0), (1600.0, 900.0), uv, (1440, 900))
    assert top[1] == pytest.approx(uv[1] * 900.0, abs=1e-9)
    assert top[1] > 1.0


def test_canvas_pixel_is_none_outside_the_image():
    uv = (0.0, 0.0, 1.0, 1.0)
    assert studio_gui._pixel_from_rect((-5.0, 10.0), (0.0, 0.0), (800.0, 500.0), uv, (1440, 900)) is None
    assert studio_gui._pixel_from_rect((10.0, 10.0), (0.0, 0.0), (0.0, 0.0), uv, (1440, 900)) is None


# ---------------------------------------------------------------------------
# IK following
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def kin():
    robot = urdf_visual.parse_urdf_visual(str(DEMO_URDF))
    return robot_kinematics.RobotKinematics(robot)


def test_follow_pose_keeps_the_seed_branch(kin):
    """A small target move must not flip the elbow (the restart path can)."""
    seed = np.array([0.3, -0.5, 0.9, 0.4, 0.6, -0.2])
    start = kin.forward_kinematics(seed)
    target = start[:3, 3] + np.array([0.0, 0.0, 15.0])
    result = kin.follow_pose(
        target, robot_kinematics.rpy_from_rotation(start[:3, :3]), seed,
        position_tolerance_mm=0.5, convergence="position",
    )
    assert result.success
    assert result.restarts == 0
    # Same branch: no joint jumps to a mirrored solution.  Checked on the elbow
    # rather than a blanket tolerance on all six -- the damped solve spreads a
    # 15 mm reach over every axis, so the free tool roll drifts ~0.4 rad while
    # the arm stays where it is.  A flipped elbow would move J3 by more than a
    # radian and reverse its sign.
    assert np.sign(result.q[2]) == np.sign(seed[2])
    assert abs(result.q[2] - seed[2]) < 0.6
    assert np.all(abs(np.asarray(result.q) - seed) < 0.6)


def test_follow_pose_controls_the_point_off_the_flange(kin):
    """``tool_offset_mm`` moves the controlled point; it is not cosmetic."""
    seed = np.array([0.3, -0.5, 0.9, 0.4, 0.6, -0.2])
    flange = kin.forward_kinematics(seed)
    offset = np.array([0.0, 0.0, 120.0])
    sensor = flange[:3, 3] + flange[:3, :3] @ offset
    target = sensor + np.array([25.0, 0.0, 0.0])
    result = kin.follow_pose(
        target, robot_kinematics.rpy_from_rotation(flange[:3, :3]), seed,
        position_tolerance_mm=0.5, convergence="position", tool_offset_mm=offset,
    )
    assert result.success
    reached_flange = kin.forward_kinematics(result.q)
    reached_sensor = reached_flange[:3, 3] + reached_flange[:3, :3] @ offset
    assert np.linalg.norm(reached_sensor - target) <= 0.5


def test_convergence_names_which_term_must_be_satisfied(kin):
    seed = np.array([0.3, -0.5, 0.9, 0.4, 0.6, -0.2])
    start = kin.forward_kinematics(seed)
    # A 20 degree tilt this wrist cannot fully deliver.
    turned = start.copy()
    turned[:3, :3] = _rot(start[:3, 0], 20.0) @ start[:3, :3]
    rpy = robot_kinematics.rpy_from_rotation(turned[:3, :3])
    position_first = kin.follow_pose(
        turned[:3, 3], rpy, seed,
        position_weight=1.0, convergence="position", position_tolerance_mm=0.5,
    )
    assert position_first.success
    assert position_first.position_error_mm <= 0.5
    assert math.degrees(position_first.rotation_error_rad) > 1.0  # honestly reported


def test_follow_pose_rejects_an_unknown_convergence_mode(kin):
    with pytest.raises(ValueError):
        kin.follow_pose([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0] * 6, convergence="both-ish")


def test_rpy_from_rotation_inverts_the_solver_matrix():
    for rpy in ((0.0, 0.0, 0.0), (0.3, -0.4, 1.1), (-1.2, 0.7, -2.0)):
        rotation = robot_kinematics._rotation_from_rpy(*rpy)
        assert np.allclose(robot_kinematics.rpy_from_rotation(rotation), rpy, atol=1e-12)


# ---------------------------------------------------------------------------
# GUI wiring: dragging the frame actually moves the arm
# ---------------------------------------------------------------------------
class _GizmoHarness:
    """Bare workspace with the gizmo paths bound to the real implementations."""

    def __init__(self, kin):
        self.state = studio_state.StudioState()
        self.state.joint_angles = [0.3, -0.5, 0.9, 0.4, 0.6, -0.2]
        self._robot_kin = kin
        self.payload = {"flange_to_sensor": {"translation_mm": [0.0, 0.0, 120.0],
                                            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}
        self.applied = []
        self.labels = 0
        for name in (
            "_flange_to_sensor_matrix",
            "_using_urdf_kinematics",
            "_current_frames",
            "_sensor_frame",
            "_follow_tool_frame",
        ):
            setattr(self, name, getattr(studio_gui._StudioWorkspace, name).__get__(self))

    # -- stubs -----------------------------------------------------------
    def _apply(self, action):
        studio_state.apply_action(self.state, action)
        self.applied.append(dict(action))

    def _refresh_labels(self):
        self.labels += 1

    def _status_hint(self, value):  # pragma: no cover - never called
        raise AssertionError("status hint is assigned, not called")


def test_follow_tool_frame_translates_the_arm_to_the_dragged_frame(kin):
    harness = _GizmoHarness(kin)
    start = harness._sensor_frame()
    target = start.copy()
    target[:3, 3] = start[:3, 3] + np.array([20.0, -10.0, 15.0])
    harness._follow_tool_frame(target, "translate")
    assert harness.applied and harness.applied[-1]["kind"] == "joint_vector"
    assert harness.applied[-1]["mode"] == "gizmo"
    reached = harness._sensor_frame()
    assert np.linalg.norm(reached[:3, 3] - target[:3, 3]) <= 2.0
    assert "Gizmo" in harness.state.ik_status and "平移" in harness.state.ik_status


def test_follow_tool_frame_rotates_and_reports_its_residual(kin):
    harness = _GizmoHarness(kin)
    start = harness._sensor_frame()
    target = start.copy()
    target[:3, :3] = _rot([0.0, 0.0, 1.0], 20.0) @ start[:3, :3]
    harness._follow_tool_frame(target, "rotate")
    assert harness.applied and harness.applied[-1]["kind"] == "joint_vector"
    turned = harness._sensor_frame()
    residual = math.degrees(
        robot_kinematics.rotation_error(turned[:3, :3], target[:3, :3]).__abs__().sum()
    )
    # The base yaw axis is fully reachable on this arm.
    assert residual < 5.0
    assert "旋转" in harness.state.ik_status
    drift = float(np.linalg.norm(turned[:3, 3] - start[:3, 3]))
    assert drift < 5.0  # the small position weight holds the tool point
