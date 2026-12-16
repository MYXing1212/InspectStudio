"""T09: Studio teach-pendant state and live joint rendering."""

import math
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import robot_kinematics, studio_gui, studio_state, urdf_visual  # noqa: E402

DEMO = Path(__file__).resolve().parents[1] / "configs" / "demo_arm.urdf"


class _FakeDpg:
    def __init__(self, values=None):
        self.values = dict(values or {})

    def set_value(self, tag, value):
        self.values[tag] = value

    def get_value(self, tag):
        return self.values.get(tag)

    def configure_item(self, tag, **kwargs):
        self.values[f"{tag}:items"] = kwargs.get("items")


def _workspace():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _FakeDpg()
    ws.payload = {"link_frames": [np.eye(4).tolist() for _ in range(7)]}
    ws._replans = 0
    ws.state = studio_state.StudioState()
    ws._robot_kin = robot_kinematics.RobotKinematics(
        urdf_visual.parse_urdf_visual(str(DEMO))
    )
    ws.state.joint_limits = [
        [joint.lower_rad, joint.upper_rad] for joint in ws._robot_kin.joints
    ]
    ws._scene_dirty = False
    return ws


def test_kinematics_tab_is_part_of_the_ribbon():
    assert "运动学" in studio_state.RIBBON_TABS
    # 取图 is the dedicated pose/trajectory capture workspace added in the UI/UX round.
    # 7 since the simulation panel landed (§8.3); the list must mirror the UI.
    assert len(studio_state.RIBBON_TABS) == 7


def test_joint_slider_updates_angle_readout_without_overwriting_the_slider():
    ws = _workspace()
    ws.dpg.set_value("kin_joint_0", 0.0)
    ws._apply({"kind": "joint", "index": 0, "value": math.radians(37.5)})
    assert ws.dpg.values["kin_joint_0"] == 0.0, "an active slider must not be written back"
    assert ws.dpg.values["kin_angle_0"] == "37.5°"
    assert ws.state.joint_angles[0] == math.radians(37.5)


def test_joint_actions_respect_limits_and_request_a_3d_render():
    ws = _workspace()
    ws._scene_dirty = False
    ws._apply({"kind": "joint", "index": 1, "value": 99.0})
    assert ws.state.joint_angles[1] <= math.pi
    assert ws._scene_dirty

    ws._scene_dirty = False
    ws._apply({"kind": "joint_vector", "value": [0.1] * 6})
    assert ws.state.joint_angles == [0.1] * 6
    assert ws._scene_dirty


def test_manual_joint_takes_over_a_frozen_timeline_frame():
    """A frozen playback frame must not freeze the teach pendant.

    ``_sync_simulation_pose`` installs a timeline frame once and keeps it for
    the whole cursor lease. Without an explicit hand-over, dragging a joint
    changed ``state.joint_angles`` but ``_current_frames`` kept returning the
    old frame, so the arm did not move while the angle readout did.
    """
    ws = _workspace()
    q0 = [0.0] * 6
    ws.state.joint_angles = list(q0)
    frozen = ws._robot_kin.link_frames(np.array(q0))
    ws._timeline_frame = {"link_frames": [frame.tolist() for frame in frozen]}
    # The teaching model owns the displayed arm even while a timeline frame
    # is installed: the URDF meshes are tessellated in the URDF joint order,
    # so posing them with the kernel's frame convention tore the joints apart.
    assert ws._pose_frame_source() == "kinematics"
    before = ws._current_frames()

    ws._apply({"kind": "joint", "index": 2, "value": 0.6})

    assert ws._timeline_frame is None
    assert ws._pose_frame_source() == "kinematics"
    after = ws._current_frames()
    assert not np.allclose(after[3], before[3]), "the rendered arm must move"
    expected = ws._robot_kin.link_frames(np.array(ws.state.joint_angles))
    assert np.allclose(after[-1], expected[-1])


def test_stale_transform_table_rearms_the_3d_repaint():
    """A frame-convention switch must not leave the arm frozen on the old pose.

    pump() clears ``_scene_dirty`` before it calls ``render_scene()``. When the
    transform table turns out to describe a different convention, dropping the
    signature cache alone means neither this tick nor the next one rebuilds.
    """
    ws = _workspace()
    ws.state.joint_angles = [0.0] * 6
    frames = ws._current_frames()
    ws.scene = types.SimpleNamespace(set_geometry_transform=lambda *args: None)
    ws._pose_ref_frames = frames
    ws._pose_ref_inverse = [np.linalg.inv(np.asarray(frame)) for frame in frames]
    ws._pose_bindings = [("arm_joint_1", 1)]
    ws._pose_ref_source = "payload"
    ws._timeline_frame = None
    ws._scene_signature_cache = object()
    ws._scene_dirty = False

    assert ws._pose_frame_source() == "kinematics"
    assert ws._update_pose_transforms() == 0
    assert ws._scene_signature_cache is None
    assert ws._scene_dirty, "the rebuild must be armed for the next pump tick"


def test_current_frames_follow_the_teaching_model():
    ws = _workspace()
    q = np.array([0.2, -0.3, 0.5, 0.1, -0.4, 0.3])
    ws.state.joint_angles = list(q)
    frames = ws._current_frames()
    expected = ws._robot_kin.link_frames(q)
    assert len(frames) == 7
    assert np.allclose(frames[-1], expected[-1])
    assert not np.allclose(frames[2], np.eye(4))


def test_tcp_readout_matches_forward_kinematics():
    ws = _workspace()
    q = np.array([0.2, -0.3, 0.5, 0.1, -0.4, 0.3])
    ws.state.joint_angles = list(q)
    ws._sync_kinematics()
    pose = ws._robot_kin.tcp_pose(q)
    assert f"{pose['position_mm'][0]:.1f}" in ws.dpg.values["kin_tcp_pos"]
    assert f"{pose['rpy_deg'][1]:.1f}" in ws.dpg.values["kin_tcp_rpy"]


def test_home_and_teach_points_round_trip():
    ws = _workspace()
    ws.state.joint_angles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    ws._on_teach_save()
    assert len(ws.state.teach_points) == 1
    assert ws.dpg.values["kin_teach_combo:items"][0].startswith("P1")

    ws._on_joint_home()
    assert ws.state.joint_angles == [0.0] * 6
    ws.dpg.set_value("kin_teach_combo", "P1 · 6, 11, 17°")
    ws._on_teach_recall()
    # Reading the combo needs DPG, so the callback only queues; pump drains it.
    ws._pump_commands()
    assert ws.state.joint_angles == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

    ws._on_teach_clear()
    assert ws.state.teach_points == []


def test_ik_button_solves_and_applies_a_reachable_target():
    ws = _workspace()
    q_true = np.array([0.2, -0.3, 0.5, 0.1, -0.4, 0.3])
    frame = ws._robot_kin.forward_kinematics(q_true)
    ws.dpg.set_value("kin_ik_x", float(frame[0, 3]))
    ws.dpg.set_value("kin_ik_y", float(frame[1, 3]))
    ws.dpg.set_value("kin_ik_z", float(frame[2, 3]))
    rotation = frame[:3, :3]
    rpy = [
        math.atan2(rotation[2, 1], rotation[2, 2]),
        math.atan2(-rotation[2, 0], math.hypot(rotation[2, 1], rotation[2, 2])),
        math.atan2(rotation[1, 0], rotation[0, 0]),
    ]
    for tag, value in zip(("kin_ik_roll", "kin_ik_pitch", "kin_ik_yaw"), rpy):
        ws.dpg.set_value(tag, math.degrees(value))

    ws._on_ik_solve()
    ws._pump_commands()
    assert "收敛" in ws.state.ik_status
    assert ws._robot_kin.within_limits(ws.state.joint_angles)
    solved = ws._robot_kin.forward_kinematics(ws.state.joint_angles)
    assert np.allclose(solved[:3, 3], frame[:3, 3], atol=2.0)


def test_ik_without_urdf_reports_a_clear_status():
    ws = _workspace()
    ws._robot_kin = None
    ws._on_ik_solve()
    ws._pump_commands()
    assert "未加载 URDF" in ws.state.ik_status
    assert "未加载 URDF" in ws.dpg.values["kin_ik_status"]


def test_kinematic_demo_drives_the_same_joint_action_path():
    ws = _workspace()
    ws._kin_demo = True
    ws._last_kin_demo_tick = 0.0
    ws._scene_dirty = False
    ws._kin_demo_step()
    assert ws.state.kinematics_mode == "demo"
    assert ws.state.joint_angles != [0.0] * 6
    assert ws._robot_kin.within_limits(ws.state.joint_angles)
    assert ws._scene_dirty, "demo motion must repaint the 3D scene"


def test_dispose_stops_both_playback_and_joint_demo():
    ws = _workspace()
    ws._playing = True
    ws._kin_demo = True
    ws.dispose()
    assert not ws._playing
    assert not ws._kin_demo


def test_state_snapshot_includes_teaching_data():
    state = studio_state.StudioState()
    state.joint_angles = [0.1] * 6
    state.teach_points = [[0.1] * 6]
    snapshot = state.to_dict()
    assert snapshot["joint_angles"] == [0.1] * 6
    assert snapshot["teach_points"] == [[0.1] * 6]
    assert snapshot["kinematics_mode"] == "manual"
