# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T18: GUI regressions found in the second full audit.

Each test names the observed misbehaviour, not the implementation, so a future
refactor that reintroduces the shortcut fails here. The fake DPG harness is
shared with :mod:`test_t17_studio_layout`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui, studio_state  # noqa: E402
from test_t17_studio_layout import _workspace  # noqa: E402


# ---------------------------------------------------------------------------
# Replan honesty
# ---------------------------------------------------------------------------
def test_a_rejected_replan_does_not_claim_the_parameters_are_applied():
    """Confirming on failure cleared the dirty flag and printed "已同步".

    Nothing had been applied, so the operator was told the new coverage
    threshold / safety margin was live while the scene was still the old plan.
    """
    ws = _workspace()
    ws.on_replan = lambda _params: None
    ws.state.dirty_parameters = True

    ws._on_replan_clicked()

    assert ws.state.dirty_parameters is True, "a failed replan must stay pending"
    assert "拒绝" in ws._status_hint
    assert "未应用" in ws._status_hint


def test_a_replan_that_raises_keeps_the_reason_in_the_status():
    """The exception type was written and then immediately overwritten."""
    ws = _workspace()

    def boom(_params):
        raise ValueError("bad tracker threshold")

    ws.on_replan = boom
    ws._on_replan_clicked()

    assert "ValueError" in ws.state.last_action
    assert "bad tracker threshold" in ws._status_hint


def test_a_plan_finished_after_a_parameter_edit_is_discarded():
    """F5, edit the safety margin while the worker runs, plan returns.

    The result was installed, the dirty flag cleared and "参数已同步" shown
    beside a margin the plan was never built from.
    """
    from concurrent.futures import Future

    ws = _workspace()
    ws.view_model = None
    ws._replan_executor = None
    ws._replan_future = None
    ws.state.part_path = "parts/bracket.stl"
    future: Future = Future()

    class _Pool:
        def submit(self, fn, snapshot):
            return future

    ws._replan_executor = _Pool()
    ws.on_replan = lambda _params: {"station_link_frames": []}
    ws._request_replan()
    studio_state.apply_action(ws.state, {"kind": "safety_margin", "value": 12.0})
    future.set_result({"station_link_frames": [], "fidelity_level": "mid"})
    replans_before = ws._replans
    ws._pump_replan()

    assert ws._replans == replans_before, "a stale result must not be installed"
    assert ws.state.dirty_parameters is True
    assert ws.state.last_action == "replan:discarded:params_changed"
    assert "未应用" in ws._status_hint

    # Same inputs at submit and completion: applied as before.
    future2: Future = Future()
    ws._replan_executor = SimpleNamespace(submit=lambda fn, snapshot: future2)
    ws._request_replan()
    future2.set_result({"station_link_frames": [], "fidelity_level": "mid"})
    ws._queue_previews = lambda: None
    ws._pump_replan()
    assert ws._replans == replans_before + 1
    assert ws.state.last_action == "replan:applied"


# ---------------------------------------------------------------------------
# Station playback with a URDF loaded
# ---------------------------------------------------------------------------
def test_station_change_writes_the_station_joints_in_urdf_mode():
    """With a URDF the arm is posed from joint_angles, so playback did nothing.

    ``_playback_step`` only moved ``station_index``; the 3D arm, the sliders and
    the tool previews all kept showing the manual pose.
    """
    ws = _workspace()
    ws._robot_kin = SimpleNamespace(dof=6)
    ws._sync_kinematics = lambda **_kwargs: None
    ws.payload = {
        "station_joint_angles": [[0.1] * 6, [0.2] * 6],
        "station_link_frames": [[], []],
    }
    ws.state.station_count = 2
    ws.state.station_index = 0
    ws.state.joint_angles = [0.0] * 6

    ws._apply({"kind": "station", "value": 1})

    assert ws.state.station_index == 1
    assert ws.state.joint_angles == [0.2] * 6


def test_station_change_without_a_urdf_leaves_the_teaching_model_alone():
    ws = _workspace()
    ws._robot_kin = None
    ws.payload = {"station_joint_angles": [[0.2] * 6]}
    ws.state.station_count = 1
    ws.state.station_index = 0
    ws.state.joint_angles = [0.0] * 6

    ws._apply({"kind": "station", "value": 1})

    assert ws.state.joint_angles == [0.0] * 6


# ---------------------------------------------------------------------------
# State mirrors the visible tab
# ---------------------------------------------------------------------------
def test_active_tab_follows_the_tab_bar():
    """Nothing ever wrote ``active_tab``, so snapshots always said "规划"."""
    ws = _workspace()
    ws.dpg.set_value("studio_tabs", "tab_view")

    ws._pump_active_tab()

    assert ws.state.active_tab == "视图"
    assert ws.state.to_dict()["active_tab"] == "视图"


# ---------------------------------------------------------------------------
# Teach points vs a changed DOF
# ---------------------------------------------------------------------------
def test_a_new_dof_drops_teach_points_recorded_for_the_old_one():
    """Replaying a 6-vector into a 7-axis model silently broke every joint move."""
    state = studio_state.StudioState()
    state.teach_points = [[0.1] * 6, [0.2] * 6]

    studio_state.apply_action(
        state, {"kind": "joint_limits", "value": [(-3.14, 3.14)] * 7}
    )

    assert state.teach_points == []
    assert len(state.joint_angles) == 7


# ---------------------------------------------------------------------------
# Preview mode combo speaks Chinese, state keeps the wire value
# ---------------------------------------------------------------------------
def test_view_mode_combo_round_trips_the_chinese_label():
    ws = _workspace()
    ws._paint_preview = lambda _name: None

    ws._on_view_mode("tracker_left", "深度")
    assert ws.state.view_modes["tracker_left"] == "depth"

    ws._on_view_mode("tracker_left", "pointcloud")
    assert ws.state.view_modes["tracker_left"] == "pointcloud"


# ---------------------------------------------------------------------------
# Closing a preview with the title-bar X
# ---------------------------------------------------------------------------
def test_a_preview_closed_from_its_title_bar_is_dropped_from_the_layout():
    """The workspace kept a screen-space reservation for a hidden window.

    ``_preview_at`` also went on swallowing 3D drags in that rectangle, and the
    diagnostics panel still counted the preview as open.
    """
    ws = _workspace()
    ws.view_windows["tracker_left"] = True
    ws.state.views["tracker_left"] = True
    ws.dpg.is_item_visible = lambda _tag: False

    ws._pump_window_state()

    assert ws.view_windows["tracker_left"] is False
    assert ws.state.views["tracker_left"] is False
    assert ws._layout_dirty is True
    assert ws.dpg.get_value("chk_tracker_left") is False


def test_a_help_window_closed_from_its_title_bar_clears_the_open_flag():
    """F1 needed two presses because the flag was never reconciled."""
    ws = _workspace()
    ws._help_open = True
    ws.dpg.is_item_visible = lambda _tag: False

    ws._pump_window_state()

    assert ws._help_open is False


def test_a_hidden_title_bar_state_is_a_real_close():
    """DPG clears ``show`` when the operator clicks the title-bar X."""
    ws = _workspace()
    ws._help_open = True
    ws.dpg.get_item_configuration = lambda _tag: {"show": False}
    ws.dpg.is_item_visible = lambda _tag: True

    ws._pump_window_state()

    assert ws._help_open is False


def test_a_transient_visibility_false_does_not_close_the_help_window():
    """Clicking 导入工件 must not clear the "help is open" flag.

    While a file dialog is in front, DPG may report the help window as not
    visible.  That is occlusion, not a close; a stale flag would make the next
    F1 toggle the wrong way.
    """
    ws = _workspace()
    ws._help_open = True
    ws.dpg.get_item_configuration = lambda _tag: {"show": True}
    ws.dpg.is_item_visible = lambda _tag: False

    ws._pump_window_state()

    assert ws._help_open is True


def test_the_workspace_does_not_raise_itself_above_floating_windows():
    """A ribbon click used to push the help window behind the workspace.

    The workspace covers the viewport, so DPG's default "bring to front on
    focus" made every other window appear to vanish as soon as a toolbar
    button was clicked.
    """
    flags = studio_gui._StudioWorkspace._main_window_kwargs()
    assert flags["tag"] == "studio_main"
    assert flags["no_bring_to_front_on_focus"] is True


def test_opening_a_file_dialog_does_not_close_other_windows():
    """Dialogs are focused into the foreground, never shown at state's cost."""
    ws = _workspace()
    shown = []
    focused = []
    ws.dpg.show_item = shown.append
    ws.dpg.focus_item = focused.append
    ws._help_open = True

    ws._show_dialog("part_dialog")

    assert shown == ["part_dialog"]
    assert focused == ["part_dialog"]
    assert ws._help_open is True  # untouched: the help window stays open


# ---------------------------------------------------------------------------
# Responsive parameter rows
# ---------------------------------------------------------------------------
def test_parameter_rows_fit_the_control_column():
    """The fixed 176 + 6 + 220 row was 418 px inside a ~354 px column."""
    ws = _workspace()
    label_w, field_w = ws._row_widths()
    geometry = ws._geometry()

    assert label_w + 6 + field_w <= geometry.panel_w - 56
    assert field_w >= 120
    assert label_w > 0


# ---------------------------------------------------------------------------
# Prop shading (normals)
# ---------------------------------------------------------------------------
def test_every_opaque_prop_has_vertex_normals():
    """Open3D primitives ship without normals, so Filament logged a warning for
    every lit prop on every frame (200 KB of stderr in 20 s) and shaded them
    flat. ``scene_props._tint`` is the single choke point that must fix it."""
    import numpy as np
    import pytest

    o3d = pytest.importorskip("open3d")
    from sim import scene_props

    pose = {
        "position_mm": [0.0, 0.0, 1800.0],
        "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
        "fov_deg": 55.0,
    }
    props = scene_props.build_tracker_props(o3d, [pose])
    props += scene_props.build_scanner_prop(
        o3d, np.eye(4, dtype=float), fov_deg=55.0
    )

    meshes = 0
    for entry in props:
        geometry = entry[1]
        if not isinstance(geometry, o3d.geometry.TriangleMesh):
            continue
        meshes += 1
        assert geometry.has_vertex_normals(), f"{entry[0]} has no normals"
    assert meshes >= 6, "expected the tracker and scanner bodies to be meshes"
