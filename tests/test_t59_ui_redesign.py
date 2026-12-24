# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T59 -- industrial UI/UX redesign contracts.

The shell was reworked around a rigid three-column grid plus a bottom feed
drawer: one global object list on the left, one selected-object card on the
right, global-only toolbar groups, independent status capsules, and mono
typography for every numeric readout.  These tests pin the token values, the
column ranges, and the concrete widget contracts so later passes cannot slide
back into duplicated trees, teal fills or plain-text status lines.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sim import studio_gui, studio_state, studio_layout, studio_ui
from test_t17_studio_layout import _RichDpg, _workspace

ROOT = Path(__file__).resolve().parents[1]
import studio_source_helper  # noqa: E402

GUI_SRC = studio_source_helper.studio_source()  # studio_gui.py + its mixins


class _TagDpg(_RichDpg):
    """Rich double that also records text tags and progress bars."""

    def __init__(self) -> None:
        super().__init__()
        self.texts: dict = {}

    def add_text(self, *args, **kwargs):
        tag = kwargs.get("tag")
        if tag:
            self.texts[tag] = args[0] if args else kwargs.get("default_value", "")
            self.kwargs[tag] = dict(kwargs)
        return tag

    def configure_item(self, tag, **kwargs):
        # Live DearPyGui rejects ``configure_item(text_tag, value=...)``
        # ("returned a result with an exception set"); only set_value()
        # updates text.  Mirror that here so a regression back to
        # configure(value=) fails the capsule tests instead of shipping
        # six capsules frozen at "—" (real build, 2026-12-22).
        if "value" in kwargs:
            raise RuntimeError(
                "DearPyGui configure_item does not accept value for text items"
            )
        return super().configure_item(tag, **kwargs)

    def add_progress_bar(self, *_args, **kwargs):
        return self._record(kwargs)


def _rich_workspace() -> studio_gui._StudioWorkspace:
    ws = _workspace()
    ws.dpg = _TagDpg()
    return ws


def _source_between(start: str, end: str) -> str:
    return studio_source_helper.source_between(start, end)


# ---------------------------------------------------------------------------
# 一、palette + layout proportions
# ---------------------------------------------------------------------------
def test_palette_matches_redesign_hex_tokens():
    palette = studio_ui.PALETTE
    assert palette["bg_app"] == (11, 14, 17)       # #0B0E11
    assert palette["scene_bg"] == (11, 14, 17)
    assert palette["bg_panel"] == (21, 25, 30)     # #15191E
    assert palette["bg_panel_alt"] == (30, 36, 43)  # #1E242B
    assert palette["bg_input"] == (17, 21, 26)
    assert palette["border"] == (43, 50, 59)       # #2B323B
    assert palette["ok"] == (46, 204, 113)         # #2ECC71
    assert palette["warn"] == (245, 166, 35)       # #F5A623
    assert palette["error"] == (231, 76, 60)       # #E74C3C
    assert palette["accent"] == (47, 129, 247)     # #2F81F7


@pytest.mark.parametrize(
    ("width", "height"),
    [(1920, 1080), (1600, 1000), (1400, 900)],
)
def test_wide_three_column_proportions_are_pinned(width: int, height: int):
    geo = studio_layout.compute_geometry(width, height)
    assert geo.layout_mode == "wide"
    assert 260 <= geo.tree_w <= 280
    # The property panel is 25 % of the usable width, clamped to [300, 440]:
    # wide enough that a label + field row, the page selector and the pendant
    # header never clip, still capped so the canvas absorbs the remainder.
    assert 300 <= geo.panel_w <= studio_layout.MAX_PANEL_W
    # Centre canvas absorbs the remainder instead of the sides stretching.
    assert geo.scene_w == (
        geo.window_w
        - geo.tree_w
        - geo.panel_w
        - geo.rail_w
        - 2 * studio_layout.WINDOW_PAD
        - studio_layout.GAP
        - 2 * (geo.splitter_w + studio_layout.GAP)
        - 2 * studio_layout.GAP
    )
    assert geo.scene_w > 0


def test_preview_drawer_height_is_220_to_300():
    # 260 clipped a two-line tracker HUD by ~18 px (measured: panel chrome
    # needs 110 for bar + two HUD lines); the cap follows the measured chrome.
    assert studio_gui._MIN_PREVIEW_DOCK_H == 220
    assert studio_gui._MAX_PREVIEW_DOCK_H == 300
    assert (
        studio_layout.clamp_dock_height(
            999,
            studio_gui._MAX_PREVIEW_DOCK_H,
            studio_gui._MIN_PREVIEW_DOCK_H,
        )
        == 300
    )


def test_form_label_column_is_fixed_110px():
    ws = _rich_workspace()
    for panel_w, expected in ((300, (110, 120)), (320, (110, 140))):
        ws._geometry = lambda _w=panel_w: SimpleNamespace(panel_w=_w)
        assert ws._row_widths() == expected


# ---------------------------------------------------------------------------
# 二、toolbar: global commands only, grouped with dividers
# ---------------------------------------------------------------------------
def test_toolbar_is_grouped_and_global_only():
    """The top chrome is a Ribbon: tab strip + active page command groups.

    Commands are pure data (``studio_ui.RIBBON_PAGES``); the builder reads
    that single description, so the widget tags and the spec cannot drift.
    """
    src = _source_between("def _build_toolbar", "def _set_ribbon_tab")
    # The workspace only resolves the starting tab; the Ribbon itself is a
    # ready-made pyqtribbon widget in the Qt shell driven by the same spec.
    assert "studio_ui.RIBBON_KEYS" in src
    assert "INSPECT_STUDIO_RIBBON_TAB" in src
    assert "self._active_ribbon_tab" in src
    ribbon_src = (ROOT / "sim" / "studio_ribbon_qt.py").read_text(
        encoding="utf-8"
    )
    assert "from pyqtribbon import RibbonBar" in ribbon_src
    assert "studio_ui.RIBBON_PAGES" in ribbon_src
    for call in (
        "setMenuBar",
        "addCategory",
        "addPanel",
        "addLargeButton",
        "addSmallButton",
        "addLargeToggleButton",
    ):
        assert call in ribbon_src, f"Ribbon shell stopped using {call}"
    # Dark theme is shared with the DPG workspace (same hex tokens).
    assert 'BG_APP = "#0b0e11"' in ribbon_src
    assert 'BG_PANEL = "#15191e"' in ribbon_src
    tags = {
        item.tag
        for page in studio_ui.RIBBON_PAGES
        for group in page.groups
        for item in group.items
    }
    for tag in (
        "btn_tb_import",
        "btn_tb_view_iso",
        "btn_tb_view_top",
        "btn_tb_view_front",
        "btn_tb_prev",
        "btn_tb_play",
        "btn_tb_next",
        "chk_marker_ids_toolbar",
        "btn_ribbon_console",
        "btn_ribbon_help",
    ):
        assert tag in tags, f"Ribbon lost control {tag}"
    # Workflow verbs live in the right panel; capture stays a Ribbon page
    # command without duplicating the old toolbar tag.
    assert "btn_tb_capture" not in tags
    # Every page has captioned groups with non-empty items and unique tags.
    assert len(tags) == sum(
        len(group.items)
        for page in studio_ui.RIBBON_PAGES
        for group in page.groups
    )
    for page in studio_ui.RIBBON_PAGES:
        assert page.label and page.groups, page.key
        for group in page.groups:
            assert group.caption and group.items, (page.key, group.caption)


def test_toolbar_playback_mirrors_canvas_transport_state():
    ws = _rich_workspace()
    ws.state.station_count = 0
    ws.state.station_index = -1
    ws._sync_action_states()
    for tag in ("btn_tb_prev", "btn_tb_next", "btn_tb_play"):
        assert ws.dpg.themes[tag] == studio_gui._DISABLED_THEME
    assert ws.dpg.config["btn_tb_play"]["label"] == "» 播放"

    ws.state.station_count = 2
    ws.state.station_index = 0
    ws._playing = True
    ws._sync_action_states()
    assert ws.dpg.themes["btn_tb_play"] == 0
    assert ws.dpg.themes["btn_tb_prev"] == 0
    assert ws.dpg.config["btn_tb_play"]["label"] == "‖ 暂停"


# ---------------------------------------------------------------------------
# 三、left scene tree
# ---------------------------------------------------------------------------
def test_tree_footer_pulse_accent_bar_and_16px_indent():
    assert studio_ui.TREE_INDENT == 16
    ws = _rich_workspace()
    ws._build_tree_panel()
    assert ws.dpg.kwargs["tree_footer"]["height"] == 44
    assert ws.dpg.texts["tree_selected_text"].startswith("选中：")
    tree_src = _source_between("def _build_tree_panel", "def _on_part_selected")
    assert "STL / OBJ / PLY / STEP / IGES" in tree_src
    assert "tree_footer" in tree_src
    assert "tree_workpiece_hint" in ws.dpg.texts
    assert "待导入工件" in ws.dpg.texts["tree_workpiece_hint"]
    assert ws.dpg.kwargs["tree_workpiece_hint"]["show"] is True
    # Group row: a 2px accent bar instead of a saturated green fill.
    group_id = next(iter(studio_state.TREE_GROUPS))
    bar_tag = f"tree_band_bar_{group_id}"
    assert ws.dpg.kwargs[bar_tag]["width"] == 2
    assert ws.dpg.themes[bar_tag] == "studio_theme_tree_bar"


# ---------------------------------------------------------------------------
# 四、right panel: one selected-object card, pinned action, joint boxes
# ---------------------------------------------------------------------------
def test_planning_tab_no_longer_duplicates_the_global_object_tree():
    src = _source_between("def _build_planning_tab", "def _tree_summary")
    assert "obj_chk_" not in src
    assert "btn_sect_import" not in src
    assert "chk_inspector_visible" in src

    ws = _rich_workspace()
    ws._build_planning_tab()
    assert "chk_inspector_visible" in ws.dpg.kwargs
    assert "obj_chk_workpiece" not in ws.dpg.kwargs
    assert ws.dpg.themes["chk_inspector_visible"] == "studio_theme_switch_on"


def test_inspector_visibility_switch_toggles_the_selected_layer():
    ws = _rich_workspace()
    node_id, _label, layer = next(
        item for item in studio_state.SCENE_TREE
        if item[0] == "scene_workpiece"
    )
    ws.state.selected = node_id
    was = bool(ws.state.layers.get(layer, True))
    ws._on_inspector_visibility_toggle()
    assert ws.state.layers[layer] is (not was)


def test_inspector_visibility_switch_toggles_only_an_arm_part():
    ws = _rich_workspace()
    ws.state.selected = "arm_base"
    ws._on_inspector_visibility_toggle()
    assert ws.state.arm_parts["arm_base"] is False
    assert ws.state.layers["arm"] is True
    assert ws.state.layers["scanner"] is True
    ws._on_inspector_visibility_toggle()
    assert ws.state.arm_parts["arm_base"] is True


def test_joint_rows_offer_editable_numeric_box_and_hidden_legacy_readout():
    ws = _rich_workspace()
    ws._build_joint_dock(ws._geometry())
    for index, limits in enumerate(ws.state.joint_limits):
        box = ws.dpg.kwargs[f"kin_value_{index}"]
        assert box["step"] == 0.5
        assert box["format"] == "%.1f°"
        assert box["min_value"] == pytest.approx(np.degrees(limits[0]))
        assert box["max_value"] == pytest.approx(np.degrees(limits[1]))
        assert box["user_data"] == index
        assert ws.dpg.kwargs[f"kin_joint_{index}"]["format"] == ""
        assert ws.dpg.kwargs[f"kin_angle_{index}"]["show"] is False


def test_joint_sync_writes_numeric_box_even_without_slider_echo():
    ws = _rich_workspace()
    ws._build_joint_dock(ws._geometry())
    ws.state.joint_angles[0] = 0.5
    ws._sync_kinematics(sync_sliders=False)
    assert ws.dpg.values["kin_value_0"] == pytest.approx(28.6478897565, abs=1e-4)
    assert "kin_joint_0" not in ws.dpg.values


def test_pinned_primary_action_and_sync_lamp_above_it():
    ws = _rich_workspace()
    ws._build_action_bar(SimpleNamespace(panel_w=320))
    button = ws.dpg.kwargs["btn_replan_primary"]
    assert button["label"] == "开始规划   [F5]"
    assert button["height"] == 40
    assert button["width"] == 320 - 44
    assert ws.dpg.themes["btn_replan_primary"] == "studio_theme_primary"
    assert "plan_sync_dot" in ws.dpg.texts
    assert "plan_bar_state" in ws.dpg.texts


def test_tab_bar_draws_selected_overline():
    assert "draw_selected_overline=True" in GUI_SRC


# ---------------------------------------------------------------------------
# 五、status capsules
# ---------------------------------------------------------------------------
def test_status_bar_builds_six_independent_capsules():
    ws = _rich_workspace()
    ws._build_status_bar(ws._geometry())
    assert len(studio_gui._STATUS_CAPSULES) == 6
    for key, _label, width in studio_gui._STATUS_CAPSULES:
        cap = ws.dpg.kwargs[f"status_cap_{key}"]
        assert cap["height"] == 28
        assert cap["width"] == width
        assert ws.dpg.themes[f"status_cap_{key}"] == "studio_theme_status_capsule"
        assert f"status_cap_dot_{key}" in ws.dpg.texts
        assert f"status_cap_val_{key}" in ws.dpg.texts
    assert ws.dpg.kwargs["status_dot"]["show"] is False
    assert ws.dpg.kwargs["studio_status"]["show"] is False


def test_status_capsules_sync_values_and_semantic_dots():
    ws = _rich_workspace()
    ws._build_status_bar(ws._geometry())
    ws.state.station_count = 3
    ws.state.station_index = 1
    ws.payload = {"coverage_payload": {"global_coverage": "92.5%"}}
    ws._sync_status_capsules(False)
    cfg = ws.dpg.config
    values = ws.dpg.values
    palette = studio_ui.PALETTE
    assert values["status_cap_val_plan"] == "3 站"
    assert cfg["status_cap_dot_plan"]["color"] == palette["ok"]
    assert values["status_cap_val_coverage"] == "92.5%"
    assert cfg["status_cap_dot_coverage"]["color"] == palette["ok"]
    assert values["status_cap_val_station"] == "2/3"
    assert values["status_cap_val_sync"] == "√ 已同步"
    assert cfg["status_cap_dot_sync"]["color"] == palette["ok"]

    ws._sync_status_capsules(True)
    assert ws.dpg.values["status_cap_val_sync"] == "▲ 未同步"
    assert ws.dpg.config["status_cap_val_sync"]["color"] == palette["warn"]
    assert ws.dpg.config["status_cap_dot_sync"]["color"] == palette["warn"]


# ---------------------------------------------------------------------------
# 六、preview lamps / empty hints
# ---------------------------------------------------------------------------
def test_preview_lamp_flips_with_frame_presence():
    ws = _rich_workspace()
    ws._sync_preview_lamp("left")
    palette = studio_ui.PALETTE
    assert ws.dpg.config["lamp_left"]["label"] == "○ 离线"
    assert ws.dpg.config["lamp_left"]["color"] == palette["text_muted"]
    assert ws.dpg.config["empty_hint_left"]["show"] is True

    ws.frames["left"] = np.zeros((2, 2, 3), dtype=np.uint8)
    ws._sync_preview_lamp("left")
    assert ws.dpg.config["lamp_left"]["label"] == "● 同步"
    assert ws.dpg.config["lamp_left"]["color"] == palette["ok"]
    # add_text shows its value, not its label: the visible word must flip too.
    assert ws.dpg.values.get("lamp_left") == "● 同步"
    assert ws.dpg.config["empty_hint_left"]["show"] is False


def test_preview_build_uses_short_toggles_lamps_and_cjk_hud():
    src = _source_between("def _build_preview_windows", "def _on_dock_view_toggle")
    assert "lamp_{name}" in src or "f\"lamp_{name}\"" in src
    assert "empty_hint_{name}" in src
    assert "等待取图 / 覆盖率 0.0%" in src
    # The HUD carries Chinese labels: it must stay on the CJK caption font.
    # Binding it to the Consolas mono font turned every CJK glyph into "?".
    assert "self._caption_font(hud)" in src
    assert "self._mono_font(hud)" not in src
    assert "_PREVIEW_SHORT_TITLES[name]" in src
    assert GUI_SRC.count("self._sync_preview_lamp(name)") >= 2


# ---------------------------------------------------------------------------
# 七、empty-state card drag + mono score values + glass card
# ---------------------------------------------------------------------------
def test_empty_card_hit_test_and_compact_width():
    ws = _rich_workspace()
    ws.state.part_path = ""
    ws._empty_card_viewport = (100.0, 120.0, 300.0, 150.0)
    assert ws._empty_card_at(100, 120) is True
    assert ws._empty_card_at(400, 270) is True
    assert ws._empty_card_at(99, 120) is False
    ws.state.part_path = "part.stl"
    assert ws._empty_card_at(200, 200) is False
    assert "min(360, max(240, int(getattr(geo, \"scene_w\", 800)) - 180))" in GUI_SRC
    pump = _source_between("def _pump_drag", "def _on_mouse_release")
    assert "_empty_drag" in pump
    assert "_empty_card_at(x, y)" in pump


def test_score_card_glass_alpha_and_cjk_values():
    assert "(20, 24, 28, 217)" in GUI_SRC
    score_src = _source_between("def _build_score_hud", "def _score_hud_height")
    # Values can read "不可用": CJK caption font only, never the mono font.
    assert "self._caption_font(val_text)" in score_src
    assert "self._mono_font(val_text)" not in score_src
    assert "studio_theme_glass" in score_src
