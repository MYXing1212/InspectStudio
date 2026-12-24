"""P0-P3 workflow / 3D legibility / space-efficiency UX contracts.

The 2026-12-24 UI/UX review called out four concrete defects that the older
tests did not cover:

* step 02 showed a pose score and an enabled plan CTA before any workpiece
  existed, with no visible precondition checklist;
* the pose HUD's "碰撞 100" read as "100 collisions" and the teach pendant
  covered the viewport by default;
* the bottom feed dock repeated four toolbars and could not switch between
  thumbnail / master-slave / grid layouts;
* the scene tree had no type chips or Isolate action, and an empty selection
  still reserved seven inspector rows.

These tests pin the new behaviour as pure state -> UI data plus widget wiring.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import scene_props, studio_gui, studio_layout, studio_state, studio_ui  # noqa: E402
from test_t17_studio_layout import _workspace  # noqa: E402


def _ux_workspace() -> studio_gui._StudioWorkspace:
    """Bare workspace with the __init__ flags our tests exercise."""
    ws = _workspace()
    ws._joint_dock_open = False
    ws._tab_wizard_mode = True
    ws._preview_layout = "equal"
    ws._score_open = False
    ws.dpg.add_progress_bar = lambda *_a, **kw: ws.dpg._record(kw)
    ws.dpg.texts = {}

    def _add_text(*args, **kw):
        if kw.get("tag") and args:
            ws.dpg.texts[kw["tag"]] = str(args[0])
        return ws.dpg._record(kw)

    ws.dpg.add_text = _add_text
    ws.dpg.add_table = lambda *_a, **kwargs: None
    ws.dpg.set_value = lambda tag, value: ws.dpg.values.__setitem__(tag, value)
    return ws


# ---------------------------------------------------------------------------
# P0: workflow gate, precondition checklist, context tabs
# ---------------------------------------------------------------------------
def test_precondition_states_distinguish_blockers_from_notices():
    state = studio_state.StudioState()
    rows = dict((key, (glyph, tone)) for key, _label, glyph, tone
                in studio_gui._StudioWorkspace._precondition_states(state, {}))
    assert rows["part"] == ("×", "error")
    assert rows["calibration"] == ("!", "warn")
    assert rows["margin"] == ("√", "ok")
    assert rows["viewpoints"] == ("! 将自动生成", "warn")

    state.part_path = "parts/bracket.stl"
    state.part_triangles = 120
    state.station_count = 4
    payload = {"scanner_contract": {"calibration_status": "verified"}}
    rows = dict((key, (glyph, tone)) for key, _label, glyph, tone
                in studio_gui._StudioWorkspace._precondition_states(state, payload))
    assert all(tone == "ok" for _glyph, tone in rows.values())
    assert rows["viewpoints"][0] == "√ 4 站"

    state.safety_margin_mm = -1.0
    rows = dict((key, (glyph, tone)) for key, _label, glyph, tone
                in studio_gui._StudioWorkspace._precondition_states(state, payload))
    assert rows["margin"] == ("×", "error")


def test_cta_and_score_hud_are_gated_before_import():
    ws = _ux_workspace()
    ws._build_action_bar(ws._geometry())
    ws._build_score_hud(ws._geometry())
    ws._sync_score_hud(ws._geometry())
    ws._sync_primary_enabled()
    assert ws.dpg.config["btn_replan_primary"]["enabled"] is False
    assert ws.dpg.config["score_hud"]["show"] is False
    assert ws._score_hud_rect((0, 43), 900, 520) is None
    assert ws._sync_preconditions(False) is None
    assert ws.dpg.values["precond_part"] == "× 工件"

    ws.state.part_path = "parts/bracket.stl"
    ws._sync_primary_enabled()
    ws._sync_preconditions(False)
    assert ws.dpg.config["btn_replan_primary"]["enabled"] is True
    assert ws.dpg.values["precond_part"] == "√ 工件"

    ws.state.safety_margin_mm = -1.0
    ws._sync_primary_enabled()
    ws._sync_preconditions(True)
    assert ws.dpg.config["btn_replan_primary"]["enabled"] is False
    assert ws.dpg.values["precond_margin"] == "× 碰撞余量"


def test_empty_selection_collapses_to_one_hint_line():
    ws = _ux_workspace()
    ws._build_planning_tab()
    ws._refresh_inspector()
    assert ws.dpg.config["inspector_empty_line"]["show"] is True
    assert ws.dpg.config["inspector_details"]["show"] is False

    ws.state.selected = "scene_workpiece"
    ws._refresh_inspector()
    assert ws.dpg.config["inspector_empty_line"]["show"] is False
    assert ws.dpg.config["inspector_details"]["show"] is True


def test_wizard_and_expert_tab_context():
    ws = _ux_workspace()
    ws._build_tab_selector()
    ws._tab_wizard_mode = True
    ws.state.active_tab = "规划"
    ws._active_page_tag = "tab_planning"
    ws._sync_tab_context()
    assert ws.dpg.config["tabsel_plan"]["show"] is True
    assert ws.dpg.config["tabsel_kin"]["show"] is False
    assert ws.dpg.config["tabsel_diag"]["show"] is False

    ws._on_tab_mode_toggle()
    assert ws._tab_wizard_mode is False
    assert ws.dpg.config["tabsel_kin"]["show"] is True
    assert ws.dpg.config["tabsel_diag"]["show"] is True
    assert studio_ui.workflow_tabs_for_step("capture") == ("取图", "视图")


def test_dirty_with_an_existing_plan_asks_for_replan():
    ws = _ux_workspace()
    ws._build_action_bar(ws._geometry())
    ws.state.part_path = "parts/bracket.stl"
    ws.state.station_count = 3
    ws.state.dirty_parameters = True
    ws._refresh_labels()
    assert "需重新规划" in ws.dpg.values["plan_bar_state"]
    assert "需重新规划" in ws.dpg.values["param_state"]
    assert "√ 工件" in ws.dpg.values["precond_part"]


# ---------------------------------------------------------------------------
# P1: semantic scan envelope, positive HUD wording, folded pendant
# ---------------------------------------------------------------------------
def test_measurement_volume_zones_carry_semantic_colours_and_normal_arrow():
    pts, segs, colors = scene_props.measurement_volume_zones(
        np.eye(4), 38.26, 21.94, 350.0, 650.0
    )
    assert pts.shape[1] == 3 and segs.shape[1] == 2
    assert colors.shape == pts.shape
    unique = {tuple(np.round(c, 3)) for c in colors}
    for expected in (
        scene_props.COLOR_SCAN_OPTIMAL,
        scene_props.COLOR_SCANNER_FOV,
        scene_props.COLOR_SCAN_DOF_LIMIT,
        scene_props.COLOR_SCAN_GRATING,
    ):
        assert tuple(np.round(expected, 3)) in unique
    # The cyan arrow's tip is the farthest +Z point along the sensor axis.
    cyan = np.all(np.isclose(colors, scene_props.COLOR_SCAN_GRATING), axis=1)
    assert 485.0 < float(pts[cyan, 2].max()) <= 650.0


def test_scanner_prop_adds_zones_without_changing_the_12_segment_fov():
    o3d = pytest.importorskip("open3d")
    frame = np.eye(4)
    frame[:3, 3] = [300.0, -200.0, 900.0]
    props = scene_props.build_scanner_prop(
        o3d, frame, sensor_frame=frame,
        fov_width_deg=38.26, fov_height_deg=21.94,
        near_mm=350.0, far_mm=650.0,
    )
    entries = {item[0]: item[1] for item in props}
    assert len(entries["scanner_fov"].lines) == 12
    assert len(entries["scanner_fov_zones"].colors) > 0
    plain = scene_props.build_scanner_prop(
        o3d, frame, sensor_frame=frame, show_zones=False
    )
    assert "scanner_fov_zones" not in {item[0] for item in plain}


def test_pose_hud_uses_positive_collision_wording_and_threshold_note():
    assert studio_ui.SCORE_ROW_LABELS["collision"] == "无碰撞"
    ws = _ux_workspace()
    ws._build_score_hud(None)
    assert "100=通过" in ws.dpg.texts["score_threshold_note"]


def test_teach_pendant_starts_folded_with_axis_count():
    ws = _ux_workspace()
    ws._build_joint_dock(ws._geometry())
    ws._build_joint_dock_stub()
    assert ws._joint_dock_open is False
    assert ws.dpg.kwargs["joint_dock"]["show"] is False
    assert ws.dpg.kwargs["joint_dock_stub"]["show"] is True
    assert "6 轴" in ws.dpg.kwargs["btn_joint_dock_stub"]["label"]


# ---------------------------------------------------------------------------
# P2: unified preview toolbar, layout modes, tree chips / isolate
# ---------------------------------------------------------------------------
def test_preview_global_toolbar_hides_per_feed_duplicates():
    ws = _ux_workspace()
    ws._build_preview_windows()
    for key in ("btn_preview_sync_all", "combo_preview_global_mode",
                "btn_preview_layout_thumb", "btn_preview_layout_master",
                "btn_preview_layout_grid", "btn_preview_layout_equal"):
        assert key in ws.dpg.kwargs
    for name in studio_state.VIEW_NAMES:
        assert ws.dpg.kwargs[f"mode_{name}"]["show"] is False
        assert ws.dpg.kwargs[f"reset_{name}"]["show"] is False
        assert ws.dpg.kwargs[f"close_{name}"]["show"] is False
        assert f"btn_preview_max_{name}" in ws.dpg.kwargs
        assert f"btn_preview_goto_{name}" in ws.dpg.kwargs


def test_preview_layout_modes_switch_dock_geometry():
    ws = _ux_workspace()
    ws._build_preview_windows()
    ws.view_windows = {name: True for name in studio_state.VIEW_NAMES}
    ws._apply_geometry = lambda *_a: None
    ws._refresh_labels = lambda: None
    ws._set_preview_layout("thumb")
    assert ws._preview_layout == "thumb"
    ws._arrange_previews()
    assert ws._preview_dock_h <= 170
    ws._set_preview_layout("master")
    ws._arrange_previews()
    assert ws.dpg.config["view_panel_tracker_left"]["width"] > ws.dpg.config["view_panel_scanner_pointcloud"]["width"]
    ws._set_preview_layout("grid")
    ws._arrange_previews()
    assert ws.dpg.config["preview_row_2"]["show"] is True
    ws._set_preview_layout("equal")
    ws._arrange_previews()
    assert ws.dpg.config["preview_row_2"]["show"] is False


def test_global_view_mode_applies_to_every_open_feed():
    ws = _ux_workspace()
    ws.view_windows = {name: True for name in studio_state.VIEW_NAMES}
    ws._on_global_view_mode(None, "深度")
    assert all(mode == "depth" for mode in ws.state.view_modes.values())


def test_tree_type_chips_and_isolate():
    ws = _ux_workspace()
    ws._build_tree_panel()
    assert "tree_chip_0" in ws.dpg.callbacks
    ws._on_tree_chip("传感器")
    assert ws._tree_type_filter == "传感器"
    assert ws.dpg.config["tree_branch_root_sensors"]["show"] is True
    assert ws.dpg.config["tree_branch_root_path"]["show"] is False
    ws._on_tree_chip("全部")
    assert ws.dpg.config["tree_branch_root_path"]["show"] is True

    ws.state.selected = "scene_workpiece"
    ws._sync_tree_checks = lambda: None
    ws._queue_previews = lambda: None
    ws._refresh_labels = lambda: None
    ws._on_tree_isolate()
    assert ws.state.layers["workpiece"] is True
    assert ws.state.layers["arm"] is False
    assert ws.state.layers["tracker"] is False
