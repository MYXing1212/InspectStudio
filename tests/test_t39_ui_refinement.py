# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T39 -- second-pass UI refinement: fewer accents, stricter forms.

The first pass fixed the structure (three columns, tabbed dock, status bar).
This one guards the *rules* that keep the shell from drifting back:

* teal is reserved for the primary action and selection, never for headers,
  switches or secondary buttons;
* one noun for the imported model ("工件") everywhere;
* every icon is drawn by the font actually in use;
* no workpiece means no planning action;
* the long plan banner is a bottom status line, not a paragraph up top.

All tests are headless: token checks, source checks and one recording DPG
double.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest

from sim import studio_gui, studio_state, studio_ui

ROOT = Path(__file__).resolve().parents[1]
import studio_source_helper  # noqa: E402

GUI_SRC = studio_source_helper.studio_source()  # studio_gui.py + its mixins
VIEW_SRC = (ROOT / "sim" / "studio_view.py").read_text(encoding="utf-8-sig")


def _font_draws(ch: str) -> bool:
    image_font = pytest.importorskip("PIL.ImageFont")
    path = studio_gui._resolve_cjk_font()
    if not path:  # pragma: no cover - host without a CJK font
        pytest.skip("no CJK font on this host")
    font = image_font.truetype(path, 26)
    return bytes(font.getmask(ch, mode="L")) != bytes(
        font.getmask("\ue000", mode="L")
    )


# ---------------------------------------------------------------------------
# One accent, one noun
# ---------------------------------------------------------------------------
def test_tool_rail_uses_symbols_instead_of_vertical_cjk_words():
    """交互工具在 Ribbon 上用文字标签 + 符号图标，不再竖排 CJK 单字。"""
    from sim import studio_ribbon_qt

    page = studio_ui.ribbon_page("view")
    tools = [
        item
        for group in page.groups
        if group.caption == "交互工具"
        for item in group.items
    ]
    assert tools
    known_icons = set(studio_ribbon_qt._GLYPHS) | set(
        studio_ribbon_qt._VECTOR_ICONS
    )
    for item in tools:
        assert item.icon in known_icons, f"{item.tag}: unknown icon {item.icon}"
        assert not any("\u4e00" <= ch <= "\u9fff" for ch in item.icon)
        assert len(item.label) >= 2, f"{item.tag} needs a word label"


def test_tree_badges_cover_every_scene_group():
    for group in studio_state.TREE_GROUPS:
        assert group in studio_ui.TREE_ICONS, f"{group} has no badge"
        assert group in studio_ui.TREE_TONES, f"{group} has no subsystem tone"
    # Every glyph the tree prints must exist in the UI face: the chevrons and
    # the box-drawing elbows join the badges through the same guard.
    printed = (
        list(studio_ui.TREE_ICONS.values())
        + [studio_ui.TREE_GUIDE]
        + list(studio_ui.TREE_GLYPHS)
    )
    for chunk in printed:
        for glyph in chunk:
            assert _font_draws(glyph), f"U+{ord(glyph):04X} has no glyph"


def test_every_tree_layer_has_a_subsystem_tone():
    for _node_id, _label, layer in studio_state.SCENE_TREE:
        if not layer:
            continue
        assert layer in studio_ui.TREE_TONES, f"layer {layer} has no tone"
        assert layer in studio_ui.TREE_ICONS, f"layer {layer} has no badge"
        assert studio_ui.TREE_TONES[layer] in studio_ui.PALETTE


def test_tree_band_tints_are_subtle_and_subsystem_distinct():
    base = studio_ui.PALETTE["bg_panel_alt"]
    tints = {}
    for group in studio_state.TREE_GROUPS:
        tone = studio_ui.TREE_TONES[group]
        tint = studio_ui.tree_band_tint(tone)
        tints[group] = tint
        for channel, b, t in zip(tint, base, studio_ui.PALETTE[tone]):
            assert min(b, t) <= channel <= max(b, t)
            assert abs(channel - b) <= 40, "band must stay a whisper, not a block"
    assert len(set(tints.values())) >= 4, "six groups need distinguishable bands"
    # The name width keeps one eye column; a narrow panel floors at readable.
    assert studio_ui.tree_name_width(316) == 316 - 100
    assert studio_ui.tree_name_width(120) == 80


def test_single_noun_for_the_imported_model():
    for source in (GUI_SRC, VIEW_SRC):
        assert "导入零件" not in source
        assert "零件：未导入" not in source
    assert "导入工件" in GUI_SRC


def test_grid_recedes_behind_the_robot():
    palette = studio_ui.PALETTE
    # LineSet colours are linear and Filament tone-maps them down hard.  The
    # old <=16 grid rendered darker than the (16,18,25) background, so the
    # ground vanished.  Keep the grid clearly above the background but well
    # below the bright robot, and keep the axis lines a step above the rest.
    assert max(palette["grid"]) >= 40
    assert max(palette["grid"]) <= 130
    assert max(palette["grid_axis"]) < 160
    assert palette["grid_axis"] > palette["grid"]


def test_saturated_teal_is_reserved_for_primary_and_selection():
    assert '"studio_theme_switch_on",' in GUI_SRC
    block = GUI_SRC.split('"studio_theme_switch_on",')[1][:400]
    assert 'palette["bg_panel_alt"]' in block, "a switch must not be a teal block"
    assert 'palette["ok"]' in block, "the switch colour belongs to the glyph"
    section = GUI_SRC.split('"studio_theme_section",')[1].split("),", 1)[0]
    assert 'palette["bg_panel_alt"]' in section
    assert "accent" not in section


def test_navigation_cube_is_small_and_wordless():
    assert studio_ui.CUBE_SIZE <= 90
    body = GUI_SRC.split("def _compose_cube(")[1].split("def _overlay_font(", 1)[0]
    assert "_overlay_font(" not in body, "the cube must be geometry, not glyphs"
    assert "draw.polygon" in body and "draw.rectangle" in body


# ---------------------------------------------------------------------------
# Forms and affordances
# ---------------------------------------------------------------------------
def test_form_labels_are_fixed_width_so_controls_line_up():
    body = GUI_SRC.split("def _form_row(")[1].split("def _toggle_row(", 1)[0]
    assert 'add_button(label=label, width=label_w)' in body
    assert 'add_text(label, wrap=label_w)' not in body
    toggle = GUI_SRC.split("def _toggle_row(")[1].split("@staticmethod", 1)[0]
    assert 'add_button(label=label, width=switch_label_w)' in toggle


def test_numeric_fields_bind_the_monospace_face():
    assert GUI_SRC.count("mono=True,") >= 3
    assert "studio_mono_font" in GUI_SRC
    assert "def _resolve_mono_font()" in GUI_SRC


def test_primary_button_has_a_key_badge():
    assert 'label="开始规划   [F5]"' in GUI_SRC
    assert "def _sync_primary_enabled(self)" in GUI_SRC


class _MiniDpg:
    """Only what the fail-safe writer touches."""

    def __init__(self) -> None:
        self.config: Dict[str, Dict[str, Any]] = {}

    def does_item_exist(self, tag: str) -> bool:
        return True

    def configure_item(self, tag: str, **kwargs: Any) -> None:
        self.config.setdefault(tag, {}).update(kwargs)

    def get_item_configuration(self, tag: str) -> Dict[str, Any]:
        return self.config.get(tag, {})

    def bind_item_theme(self, item: Any, theme: Any) -> None:
        self.config.setdefault(str(item), {})["theme"] = theme

    def set_value(self, tag: str, value: Any) -> None:
        self.config.setdefault(tag, {})["value"] = value


def test_no_workpiece_disables_the_primary_action():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _MiniDpg()
    ws.state = studio_state.StudioState()
    ws.state.part_path = ""
    ws._sync_primary_enabled()
    for tag in ("btn_replan_primary", "btn_tb_replan"):
        assert ws.dpg.config[tag]["enabled"] is False
    ws.state.part_path = "E:/models/cell.stl"
    ws._sync_primary_enabled()
    for tag in ("btn_replan_primary", "btn_tb_replan"):
        assert ws.dpg.config[tag]["enabled"] is True


def test_status_dot_and_words_share_one_semantic_tone():
    body = GUI_SRC.split("def _sync_status_tone(")[1].split("def _sync_status_row(", 1)[0]
    for tag in ("status_dot", "plan_sync_dot", "plan_bar_state"):
        assert f'"{tag}"' in body
    note = GUI_SRC.split("pending_note = (")[1].split("dpg.set_value", 1)[0]
    assert "▲" not in note and "√" not in note


# ---------------------------------------------------------------------------
# Canvas chrome and the bottom status line
# ---------------------------------------------------------------------------
def test_transport_floats_in_a_capsule():
    assert 'tag="transport_capsule"' in GUI_SRC
    assert "def _sync_transport(" in GUI_SRC
    assert "studio_theme_capsule" in GUI_SRC
    assert "studio_theme_glass" in GUI_SRC


def test_banner_lives_in_the_bottom_status_bar():
    assert 'tag="status_banner_echo"' in GUI_SRC
    assert "status_banner_echo" in VIEW_SRC
    assert studio_ui.BANNER_ECHO_MAX <= 32
    # The widgets remain addressable, but the top chrome no longer draws them.
    assert 'configure(tag, show=False)' in VIEW_SRC
    assert VIEW_SRC.index("vm_banner_detail", VIEW_SRC.index("Hiding must happen")) > 0


def test_camera_placeholder_is_not_a_flat_black_frame():
    frame = studio_gui._preview_placeholder()
    assert frame.shape[:2] == (studio_gui._PREVIEW_H, studio_gui._PREVIEW_W)
    assert int(frame.std()) > 4, "an unconnected feed must show a wireframe, not black"
    assert tuple(int(v) for v in frame[0, 0]) == studio_gui._SCENE_BG_RGB


def test_dock_surface_has_its_own_instrument_rack_theme():
    assert '"studio_theme_dock"' in GUI_SRC
    assert '"preview_dock", "studio_theme_dock"' in GUI_SRC


def test_canvas_selection_highlights_the_matching_tree_row():
    """The three-way link is one state model, not three independent copies."""
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _MiniDpg()
    ws.state = studio_state.StudioState()
    ws.state.selected = "sensor_tracker"
    ws._sync_tree_selection()
    assert ws.dpg.config["tree_sel_sensor_tracker"]["value"] is True
    assert (
        ws.dpg.config["tree_sel_sensor_tracker"]["theme"]
        == "studio_theme_tree_selected"
    )
    assert ws.dpg.config["tree_sel_root_arm"]["value"] is False
    assert ws.dpg.config["tree_sel_root_arm"]["theme"] == "studio_theme_section"
