"""T09: Studio teach-pendant state and live joint rendering."""

import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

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
    assert ws._pose_frame_source() == "payload"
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


def test_kinematic_demo_starts_from_the_current_pose_without_a_jump():
    """The demo must not teleport the arm on the first frame.

    The old code used ``time.monotonic()`` directly as the sine phase, so the
    first frame landed on a pose decided by the machine's uptime -- seconds
    after boot and hours after boot gave completely different jumps. Now the
    clock is anchored at t=0 to the pose already on screen.
    """
    ws = _workspace()
    start = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6]
    ws.state.joint_angles = list(start)
    ws._kin_demo = True
    ws._demo_begin()
    ws._last_kin_demo_tick = 0.0
    ws._scene_dirty = False

    ws._kin_demo_step()

    assert ws.state.kinematics_mode == "demo"
    # t≈0 must keep the exact on-screen pose: sliders and arm agree.
    assert ws.state.joint_angles == pytest.approx(start, abs=1e-3)
    assert ws._robot_kin.within_limits(ws.state.joint_angles)
    assert ws._scene_dirty, "demo motion must repaint the 3D scene"


def test_kinematic_demo_moves_after_the_ramp_and_stays_in_limits():
    """After the ease-in the arm follows the sine loop, still within limits."""
    import time as _time

    ws = _workspace()
    ws.state.joint_angles = [0.0] * 6
    ws._kin_demo = True
    ws._demo_begin()
    # Pretend the ramp is over without sleeping: push the anchor back in time.
    ws._kin_demo_t0 = _time.monotonic() - 2.0
    ws._last_kin_demo_tick = 0.0
    ws._kin_demo_step()
    assert ws.state.kinematics_mode == "demo"
    assert any(abs(value) > 1e-3 for value in ws.state.joint_angles)
    assert ws._robot_kin.within_limits(ws.state.joint_angles)


def test_manual_joint_action_stops_the_demo_and_replay():
    """A human teach action wins over the automated joint writers."""
    ws = _workspace()
    ws._kin_demo = True
    ws._traj_player = object()
    ws._playing = True
    ws._apply({"kind": "joint", "index": 0, "value": math.radians(25.0)})
    assert not ws._kin_demo
    assert ws._traj_player is None
    assert not ws._playing
    assert ws.state.joint_angles[0] == pytest.approx(math.radians(25.0), abs=1e-9)


def test_starting_demo_or_replay_stops_the_other_motion_sources():
    ws = _workspace()
    ws._kin_demo = True
    ws._playing = True
    ws._traj_player = object()
    ws._halt_other_motion("traj")
    assert not ws._kin_demo
    assert not ws._playing
    # The source being started is left alone.
    assert ws._traj_player is not None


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


# ---------------------------------------------------------------------------
# Always-visible teach pendant (joint sliders outside the diagnostics drawer)
# ---------------------------------------------------------------------------
class _DockDpg:
    """Enough of the widget tree to exercise the dock budget arithmetic."""

    def __init__(self):
        self.values = {}
        self.config = {}
        self.items = {"joint_dock", "control_scroll", "btn_joint_dock_toggle",
                      "joint_dock_title", "tip_joint_dock_toggle"}

    def does_item_exist(self, tag):
        return tag in self.items

    def configure_item(self, tag, **kwargs):
        self.config.setdefault(tag, {}).update(kwargs)

    def set_value(self, tag, value):
        self.values[tag] = value

    def get_value(self, tag):
        return self.values.get(tag)


def _dock_workspace():
    ws = _workspace()
    ws.dpg = _DockDpg()
    ws._joint_dock_open = True
    ws._diag_open = False
    ws._geo = studio_gui.studio_layout.StudioGeometry(
        window_w=2560, window_h=1440, body_h=900, scene_w=1500,
        tree_w=320, panel_w=450, image_w=1480, image_h=748,
    )
    return ws


def test_joint_pendant_is_outside_the_scrolling_task_area():
    """The sliders must not live in the drawer or in a per-step card.

    Both used to hide them: the diagnostics drawer starts closed and only one
    step card is shown at a time, so "adjust a joint" was three clicks away and
    vanished on the next step change.
    """
    ws = _dock_workspace()
    assert ws._joint_dock_open is True

    geo = ws._geo
    open_h = ws._task_scroll_height(geo, diag_open=False)
    closed_h = ws._task_scroll_height(geo, diag_open=False, joint_open=False)
    assert open_h < closed_h, "an open pendant has to give up its pixels"
    # The pixels handed over are the *budgeted* pendant, which is capped at a
    # share of the free height -- asking for the uncapped 292 here assumed the
    # panel could always afford six full rows, and that is what let the card
    # scroll under them on a short client.
    assert closed_h - open_h == ws._joint_dock_height(geo, joint_open=True)
    assert closed_h - open_h <= studio_gui.studio_ui.joint_dock_height(6, True)


def test_toggling_the_pendant_rebudgets_the_task_area():
    ws = _dock_workspace()
    geo = ws._geo
    before = ws._task_scroll_height(geo, diag_open=False)

    ws._toggle_joint_dock()
    assert ws._joint_dock_open is False
    # show=False *and* height=0: a hidden DPG child keeps its reserved height.
    assert ws.dpg.config["joint_dock"]["show"] is False
    assert ws.dpg.config["joint_dock"]["height"] == 0
    assert ws.dpg.config["control_scroll"]["height"] > before
    assert ws.dpg.config["btn_joint_dock_toggle"]["label"] == "+"

    ws._toggle_joint_dock(True)
    assert ws.dpg.config["control_scroll"]["height"] == before
    assert ws.dpg.config["btn_joint_dock_toggle"]["label"] == "-"


def test_joint_row_caption_names_the_urdf_joint():
    """"J3" alone is ambiguous once a real URDF is imported."""
    ws = _dock_workspace()
    # The demo arm's names merely repeat the index, so the caption stays "J1".
    assert [ws._joint_short_name(i) for i in range(6)] == [""] * 6

    ws._robot_kin = robot_kinematics.RobotKinematics(
        urdf_visual.parse_urdf_visual(
            """<robot name="named">
                 <link name="base"/><link name="arm"/>
                 <joint name="shoulder_pan_joint" type="revolute">
                   <parent link="base"/><child link="arm"/>
                   <origin xyz="0 0 0.3"/><axis xyz="0 0 1"/>
                   <limit lower="-2.0" upper="2.0"/>
                 </joint>
               </robot>"""
        )
    )
    # 70 px of caption holds ~11 characters; the full name is in the tooltip.
    caption = ws._joint_short_name(0)
    assert caption.startswith("shoulder")
    assert caption.endswith("…")


def test_joint_dock_title_reports_the_axis_count():
    ws = _dock_workspace()
    assert ws._joint_dock_title(ws._joint_dof()) == "关节示教 · 6 轴"
    assert studio_gui.studio_ui.joint_dock_height(6, False) == 0
    assert studio_gui.studio_ui.joint_dock_height(0, True) > 0


def test_joint_slider_callback_defers_every_side_effect_to_the_pump():
    """The 2026-12-08 report: dragging one slider froze the 3D preview.

    DPG fires a slider callback on every mouse-move frame. The old callback ran
    ``_apply`` inline, so each event mutated the state, rewrote ~240 widgets
    and asked for a repaint; the render loop never got a frame of its own and
    the canvas looked stuck while the handle kept moving. The callback's whole
    job is now "remember the newest value".
    """
    ws = _workspace()
    before = list(ws.state.joint_angles)

    ws._on_joint_slider(None, 21.0, 3)

    assert ws.state.joint_angles == before, "the callback must not move the arm"
    assert ws._pending_joint == (3, 21.0)
    # A drag keeps the canvas on its half-size tier instead of paying a
    # full-resolution read-back per event.
    assert ws._interact_until > 0.0
    # ...and it holds the frame budget: the sensor previews (each a full
    # offscreen read-back) wait until the pointer stops.
    assert ws._pose_drag_until == ws._interact_until

    ws._pump_joint_input()
    assert ws.state.joint_angles[3] == pytest.approx(math.radians(21.0), abs=1e-9)
    assert ws._pending_joint is None

    # A second drain with nothing pending is a no-op, not a re-apply.
    ws._pump_joint_input()
    assert ws.state.joint_angles[3] == pytest.approx(math.radians(21.0), abs=1e-9)


def test_joint_action_skips_the_full_panel_refresh(monkeypatch):
    """Only the pose readouts may be rewritten for a per-frame action.

    ``_refresh_labels`` touches the planning card, the export gate, the
    inspector and the status segments -- none of which a joint angle can
    change. Paying that per slider event is what starved the painter.
    """
    ws = _workspace()
    calls = []
    monkeypatch.setattr(ws, "_refresh_labels", lambda: calls.append(1))

    ws._apply({"kind": "joint", "index": 0, "value": math.radians(5.0)})
    assert calls == []
    # The readout the operator is watching is still written.
    assert ws.dpg.values["kin_angle_0"] == "5.0°"

    # Every other action keeps the full refresh.
    ws._apply({"kind": "target_coverage", "value": 0.8})
    assert calls == [1]
