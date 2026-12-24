# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T38 -- the workspace's design system and the layout arithmetic behind it.

The 2026-12 redesign introduced four things that are easy to break silently:

* a single palette / type scale (:mod:`sim.studio_ui`) that every theme and
  overlay reads instead of hard-coding colours and pixel sizes;
* a left tool rail plus a tabbed preview dock, which changed which rectangle
  the 3D canvas occupies and therefore where 2D overlays may be painted;
* a status bar pinned to the bottom edge -- the first thing DearPyGui clips
  when the vertical budget is wrong, and it reports nothing when it happens;
* glyph-bearing labels.  The UI font (Microsoft YaHei) has no Dingbats, so an
  unsupported mark such as U+2714 silently renders as "?".

Every test here is headless: the widget-level ones drive a small recording
double, and the geometric ones are pure functions.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pytest

from sim import studio_gui, studio_layout, studio_ui, studio_state


# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------
def test_palette_declares_every_semantic_role():
    palette = studio_ui.PALETTE
    for role in (
        # surfaces, back to front
        "bg_app", "bg_panel", "bg_panel_alt", "bg_input",
        # lines
        "border", "border_strong",
        # type
        "text", "text_dim", "text_muted",
        # semantics: ok / waiting / collision / selection
        "ok", "warn", "error", "info", "accent", "select",
        # the 3D canvas itself
        "scene_bg", "grid", "grid_axis",
    ):
        assert role in palette, f"{role} is part of the design contract"
        rgb = palette[role]
        assert len(rgb) == 3 and all(0 <= int(c) <= 255 for c in rgb)
    # Elevation is carried by lightness, not by borders: the panel must be
    # lighter than the app background and darker than the raised surface.
    assert palette["bg_app"] < palette["bg_panel"] < palette["bg_panel_alt"]
    # Three text tiers, strictly ordered, so "disabled" can never out-shout
    # "primary".
    assert palette["text"] > palette["text_dim"] > palette["text_muted"]


def test_type_scale_is_a_ratio_not_a_second_size():
    tiers = studio_ui.FONT_TIERS
    assert tiers["display"] > tiers["body"] > tiers["caption"]
    # A caption that is not smaller than the body defeats the hierarchy.
    assert tiers["caption"] < 1.0
    assert "mono" in tiers, "numeric readouts need their own tier"
    # The font families are a preference list; every entry is a real family
    # name, never a path, so a missing font falls through to the next.
    assert all("." not in name for name in studio_ui.FONT_UI)
    assert "Consolas" in studio_ui.FONT_MONO


def test_status_tones_pair_a_colour_with_a_glyph():
    for severity, (colour, glyph) in studio_ui.STATUS_TONES.items():
        assert len(colour) == 3
        assert glyph and glyph.strip(), f"{severity} needs a non-colour cue"
    # Distinct glyphs: two states must never look identical to a
    # colour-blind operator.
    glyphs = [glyph for _colour, glyph in studio_ui.STATUS_TONES.values()]
    assert len(set(glyphs)) == len(glyphs)


def test_tool_rail_entry_points_are_unique_and_complete():
    """交互工具条已迁入 Ribbon「视图」页：命令与标签仍一一对应、不重复。"""
    page = studio_ui.ribbon_page("view")
    assert page is not None
    tools = [
        item
        for group in page.groups
        if group.caption == "交互工具"
        for item in group.items
    ]
    tags = [item.tag for item in tools]
    commands = [item.command for item in tools]
    assert len(set(tags)) == len(tags)
    assert len(set(commands)) == len(commands)
    assert set(commands) == {
        "select_mode", "gizmo_translate", "gizmo_rotate", "focus_selection",
    }
    for item in tools:
        assert item.kind in ("check", "button")
        assert item.label and item.tip and item.icon


def test_ui_font_can_draw_every_glyph_the_labels_use():
    """A glyph the font lacks renders as "?" -- invisible until you look."""
    image_font = pytest.importorskip("PIL.ImageFont")
    path = studio_gui._resolve_cjk_font()
    if not path:  # pragma: no cover - host without a CJK font
        pytest.skip("no CJK font on this host")
    font = image_font.truetype(path, 26)
    notdef = bytes(font.getmask("\ue000", mode="L"))

    def draws(ch: str) -> bool:
        return bytes(font.getmask(ch, mode="L")) != notdef

    candidates: List[str] = []
    candidates.extend(glyph for _colour, glyph in studio_ui.STATUS_TONES.values())
    for glyph in candidates:
        assert draws(glyph), f"U+{ord(glyph):04X} {glyph!r} is not in the UI font"
    # …and the per-item glyphs the drawers spell out by hand.
    for glyph in ("●", "▲", "√", "×", "…", "»", "«", "‖", "↑", "←", "◎", "□"):
        assert draws(glyph), f"U+{ord(glyph):04X} {glyph!r} is not in the UI font"


# ---------------------------------------------------------------------------
# Navigation cube: painted in texture space, hit-tested in texture space
# ---------------------------------------------------------------------------
def test_cube_zones_are_a_five_cell_cross():
    zones = studio_ui.cube_zones(1440, 900)
    assert set(zones) == {"top", "left", "front", "right", "bottom"}
    cells = {(box[2], box[3]) for box in zones.values()}
    assert len(cells) == 1, "every face must be the same size"
    side, _ = next(iter(cells))
    # 3x3 cross: 左/前/右 share a row, 顶/底 sit above/below the centre.
    assert zones["left"][1] == zones["front"][1] == zones["right"][1]
    assert zones["top"][0] == zones["bottom"][0] == zones["front"][0]
    assert zones["top"][1] < zones["front"][1] < zones["bottom"][1]
    assert zones["left"][0] < zones["front"][0] < zones["right"][0]
    # Corner cells stay empty, so a stray click near the cube cannot snap the
    # camera to a view the operator did not ask for.
    assert len(zones) == 5


def test_cube_zones_follow_the_visible_band():
    """The widget crops the render, so the cube cannot sit at texture y=0."""
    plain = studio_ui.cube_zones(1440, 900)
    band = studio_ui.cube_zones(1440, 900 - 98, top_edge=98)
    for face in plain:
        assert band[face][0] == plain[face][0]
        assert band[face][1] == plain[face][1] + 98


def test_cube_hit_matches_where_the_cube_is_painted():
    band_top = 98
    zones = studio_ui.cube_zones(1440, 900 - band_top, top_edge=band_top)
    for face, _glyph, preset in studio_ui.CUBE_FACES:
        x, y, w, h = zones[face]
        hit = studio_ui.cube_hit(
            x + w / 2, y + h / 2, 1440, 900 - band_top, top_edge=band_top
        )
        assert hit == preset, f"{face} must resolve to the {preset} view"
    # Above the visible band is not the cube: that row is cropped away.
    top = zones["top"]
    assert studio_ui.cube_hit(
        top[0] + top[2] / 2, top[1] - 4, 1440, 900 - band_top, top_edge=band_top
    ) is None
    # …and the empty corners stay empty.
    assert studio_ui.cube_hit(
        zones["left"][0] + 2, zones["left"][1] - 4, 1440, 900 - band_top, top_edge=band_top
    ) is None


# ---------------------------------------------------------------------------
# Vertical budget: the status bar is the first row to be clipped
# ---------------------------------------------------------------------------
def test_chrome_budget_counts_padding_and_gaps():
    budget = studio_layout.chrome_budget()
    assert budget == (
        studio_layout.MENU_ALLOWANCE
        + studio_layout.TOP_CHROME_H
        + studio_layout.STATUS_BAR_H
        + 2 * studio_layout.WINDOW_PAD_Y
        + studio_layout.STACK_GAPS * studio_layout.ITEM_SPACING_Y
    )
    # The workspace window already starts below the menu band, so the live
    # caller must not subtract it a second time.
    without_menu = studio_layout.chrome_budget(include_menu=False)
    assert budget - without_menu == studio_layout.MENU_ALLOWANCE


def test_measured_chrome_is_subtracted_verbatim():
    """A taller banner must shrink the body, never the status bar."""
    window_h = 1000
    dock_h = 240
    tall = studio_layout.chrome_budget(top_h=170, include_menu=False)
    short = studio_layout.chrome_budget(top_h=108, include_menu=False)
    tall_geo = studio_layout.compute_geometry(
        1600, window_h, preview_dock_h=dock_h, chrome_h=tall
    )
    short_geo = studio_layout.compute_geometry(
        1600, window_h, preview_dock_h=dock_h, chrome_h=short
    )
    assert short_geo.body_h - tall_geo.body_h == 170 - 108
    assert tall_geo.body_h == window_h - tall - dock_h
    # The canvas keeps its aspect and never grows over the body it was given.
    assert tall_geo.image_h <= tall_geo.body_h
    assert tall_geo.image_w <= tall_geo.scene_w


def test_default_chrome_keeps_geometry_only_callers_stable():
    """``chrome_h=None`` is the historical estimate, bit for bit."""
    geo = studio_layout.compute_geometry(1600, 1000)
    legacy = 1000 - (
        studio_layout.MENU_ALLOWANCE
        + studio_layout.TOP_CHROME_H
        + studio_layout.STATUS_BAR_H
    )
    assert geo.body_h == legacy


def test_status_bar_is_tall_enough_for_one_line_plus_padding():
    # A 26 px line inside a child window needs its vertical padding too; at
    # 34 px the row did not fit and was clipped to zero height.
    assert studio_ui.STATUS_BAR_H >= 26 + 2 * studio_layout.WINDOW_PAD_Y


# ---------------------------------------------------------------------------
# Widget level: the status row, its labels and the empty-state card
# ---------------------------------------------------------------------------
class _MeasuringDpg:
    """A DPG double that answers the geometry queries the sync paths ask."""

    def __init__(self, sizes: Optional[Dict[str, Tuple[int, int]]] = None,
                 positions: Optional[Dict[str, Tuple[int, int]]] = None) -> None:
        self.sizes = dict(sizes or {})
        self.positions = dict(positions or {})
        self.config: Dict[str, Dict[str, Any]] = {}
        self.values: Dict[str, Any] = {}
        self.bound_fonts: Dict[str, str] = {}

    def configure_item(self, tag, **kwargs):
        self.config.setdefault(tag, {}).update(kwargs)

    def does_item_exist(self, _tag):
        return True

    def get_item_rect_size(self, tag):
        return list(self.sizes.get(tag, (0, 0)))

    def get_item_pos(self, tag):
        return list(self.positions.get(tag, (0, 0)))

    def set_value(self, tag, value):
        self.values[tag] = value

    def bind_item_font(self, tag, font):
        self.bound_fonts[tag] = font


def _workspace(dpg: Optional[_MeasuringDpg] = None) -> Any:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = dpg or _MeasuringDpg()
    ws.state = studio_state.StudioState()
    ws.payload = {}
    ws._status_hint = ""
    ws._geo = studio_layout.compute_geometry(3600, 1900, chrome_h=240)
    return ws


def test_status_row_pins_the_hint_with_the_remaining_width():
    inner = 3600 - 4 * studio_layout.WINDOW_PAD_X
    dpg = _MeasuringDpg(
        sizes={
            "status_banner_echo": (180, 22),
            "status_dot": (26, 26),
            "studio_status": (900, 26),
            "studio_hint": (700, 22),
        }
    )
    ws = _workspace(dpg)
    ws._last_error = None
    ws._sync_status_row()
    gap = dpg.config["status_gap"]["width"]
    chip_slot = studio_gui._ERROR_CHIP_W + studio_gui._ITEM_SPACING_X
    # The banner echo owns the first column of the status row now.
    echo = 180
    assert gap == (
        inner - echo - 26 - 900 - chip_slot - 700 - 5 * studio_gui._ITEM_SPACING_X
    )
    assert gap > 0
    # The chip is not shown, so its slot is reserved by the spacer instead:
    # the hint never jumps sideways when an error appears or is cleared.
    assert dpg.config["status_chip_gap"]["width"] == chip_slot


def test_status_row_gives_the_chip_its_slot_back_when_an_error_is_live():
    dpg = _MeasuringDpg(
        sizes={
            "status_banner_echo": (180, 22), "status_dot": (26, 26),
            "studio_status": (900, 26), "studio_hint": (700, 22),
        }
    )
    ws = _workspace(dpg)
    ws._last_error = object()
    ws._sync_status_row()
    assert dpg.config["status_chip_gap"]["width"] == 0
    # The gap is unchanged: the chip slot is reserved either way.
    inner = 3600 - 4 * studio_layout.WINDOW_PAD_X
    chip_slot = studio_gui._ERROR_CHIP_W + studio_gui._ITEM_SPACING_X
    assert dpg.config["status_gap"]["width"] == (
        inner - 180 - 26 - 900 - chip_slot - 700 - 5 * studio_gui._ITEM_SPACING_X
    )


def test_status_row_never_goes_negative_on_a_narrow_client():
    dpg = _MeasuringDpg(
        sizes={"status_dot": (26, 26), "studio_status": (2000, 26), "studio_hint": (900, 22)}
    )
    ws = _workspace(dpg)
    ws._geo = studio_layout.compute_geometry(1024, 700, chrome_h=240)
    ws._sync_status_row()
    assert dpg.config["status_gap"]["width"] == studio_gui._ITEM_SPACING_X


def test_status_text_keeps_the_columns_the_operator_reads():
    ws = _workspace()
    ws._scan_percent_text = lambda: "92%"
    text = ws._status_text(pending=False)
    # These four are the ones the operator acts on; the URDF link count and
    # the part name live in the tree and the inspector instead.
    assert "覆盖率" in text and "档位" in text and "站点" in text
    assert "√ 参数已同步" in text
    assert "URDF" not in text and "零件" not in text
    assert "▲ 参数未同步" in ws._status_text(pending=True)


def test_status_text_drops_the_long_tail_on_a_narrow_client():
    ws = _workspace()
    ws._scan_percent_text = lambda: "92%"
    assert "可扫面" in ws._status_text(pending=False)
    ws._geo = studio_layout.compute_geometry(1024, 700, chrome_h=240)
    # Narrow: the reach readout is the first thing to go, not the state.
    assert "可扫面" not in ws._status_text(pending=False)
    assert "覆盖率" in ws._status_text(pending=False)


def test_hint_shrinks_before_it_wraps():
    ws = _workspace()
    full = ws._hint_text()
    assert "F7 导入" in full and "F8 复位" in full
    ws._geo = studio_layout.compute_geometry(1024, 700, chrome_h=240)
    compact = ws._hint_text()
    assert len(compact) < len(full)
    assert "F1 帮助" in compact
    # A transient status hint is never dropped, only the hotkey crib is.
    # (2026-12-17 参考ABB HMI 起提示带事件时间戳前缀「[HH:MM:SS] 」，
    # 断言从 startswith 放宽为 contains，保留「瞬态提示不丢弃」的原意。)
    ws._status_hint = "无法回放：没有测量站点"
    assert "无法回放" in ws._hint_text()


def test_empty_card_height_is_driven_by_its_children():
    dpg = _MeasuringDpg(
        sizes={
            "empty_title": (120, 26),
            "empty_body": (300, 44),
            "btn_empty_import": (380, 34),
        }
    )
    ws = _workspace(dpg)
    height = ws._empty_card_height()
    assert height == (
        26 + 44 + 34
        + 2 * studio_layout.ITEM_SPACING_Y
        + 2 * studio_layout.WINDOW_PAD_Y
        + 4
    )
    # The card must be tall enough for its own button: the first attempt at
    # 132 px clipped it, because the CJK body line wraps to two rows.
    assert height > 132


def test_empty_card_height_waits_for_a_laid_out_child():
    ws = _workspace(_MeasuringDpg())  # every child reports 0x0
    assert ws._empty_card_height() == 0


def test_empty_card_centres_on_the_image_not_the_panel():
    sizes = {
        "empty_state_card": (440, 150),
        "scene_image": (1000, 600),
        "empty_title": (120, 26),
        "empty_body": (300, 44),
        "btn_empty_import": (380, 34),
    }
    positions = {"scene_image": (0, 43)}
    dpg = _MeasuringDpg(sizes=sizes, positions=positions)
    ws = _workspace(dpg)
    ws._score_hud_rect = _NO_SCORE_CARD  # centring rule only
    ws._sync_empty_state(ws._geo)
    x, y = dpg.config["empty_state_card"]["pos"]
    # The height is the measured content height, not the stale one the window
    # was built with -- and centring uses that same value in this pass, so the
    # card does not drift one frame behind.
    need = ws._empty_card_height()
    assert need and need != 150
    assert dpg.config["empty_state_card"]["height"] == need
    assert x == (1000 - 440) // 2
    assert y == 43 + (600 - need) // 2


def test_empty_card_steps_above_an_armed_gizmo_and_returns_to_centre():
    """Clean launch: the centred import prompt sat on the Scanner gizmo."""
    sizes = {
        "empty_state_card": (440, 150),
        "scene_image": (1000, 600),
        "empty_title": (120, 26),
        "empty_body": (300, 44),
        "btn_empty_import": (380, 34),
    }
    positions = {"scene_image": (0, 43)}
    dpg = _MeasuringDpg(sizes=sizes, positions=positions)
    ws = _workspace(dpg)
    ws._score_hud_rect = _NO_SCORE_CARD  # centring rule only
    ws._gizmo_frame = lambda: True  # handles exist at the default pose
    ws._sync_empty_state(ws._geo)
    x, y = dpg.config["empty_state_card"]["pos"]
    need = ws._empty_card_height()
    assert x == (1000 - 440) // 2
    assert y == 43 + 12, "card must sit above the armed handles (mid-canvas)"

    ws.state.gizmo_enabled = False  # 选择 mode: handles put away
    ws._sync_empty_state(ws._geo)
    _x, y = dpg.config["empty_state_card"]["pos"]
    assert y == 43 + (600 - need) // 2


def test_empty_card_hit_rect_follows_the_scene_panel_origin():
    """The draggable card's hit rect used to be shifted by the panel origin."""
    sizes = {
        "empty_state_card": (440, 150),
        "scene_image": (1000, 600),
        "empty_title": (120, 26),
        "empty_body": (300, 44),
        "btn_empty_import": (380, 34),
    }
    positions = {
        "studio_main": (0, 34), "scene_panel": (100, 20), "scene_image": (5, 43)
    }
    dpg = _MeasuringDpg(sizes=sizes, positions=positions)
    ws = _workspace(dpg)
    ws._score_hud_rect = _NO_SCORE_CARD  # centring rule only
    ws.state.gizmo_enabled = False  # centred card, easy geometry
    ws._sync_empty_state(ws._geo)
    need = ws._empty_card_height()
    left, top, width, height = ws._empty_card_viewport
    # scene_image viewport = studio_main + scene_panel + scene_image.
    assert left == 105 + (1000 - 440) // 2
    assert top == 97 + (600 - need) // 2
    assert (width, height) == (440, need)


def _NO_SCORE_CARD(*_args):
    """Stand-in for ``_score_hud_rect`` when a test pins the centring rule."""
    return None


def test_empty_card_steps_beside_the_score_card_on_a_narrow_canvas():
    """At 1280x720 the centred prompt printed through the pose-score card."""
    sizes = {
        "empty_state_card": (360, 150),
        "scene_image": (750, 300),
        "empty_title": (120, 26),
        "empty_body": (300, 44),
        "btn_empty_import": (320, 34),
    }
    positions = {"scene_image": (0, 43)}
    dpg = _MeasuringDpg(sizes=sizes, positions=positions)
    ws = _workspace(dpg)
    ws.state.gizmo_enabled = False
    hud = (14, 43 + 14, 308, 224)
    ws._score_hud_rect = lambda *_a: hud
    ws._sync_empty_state(ws._geo)
    x, y = dpg.config["empty_state_card"]["pos"]
    w, h = 360, ws._empty_card_height()
    hx, hy, hw, hh = hud
    assert not (x < hx + hw and hx < x + w and y < hy + hh and hy < y + h)
    assert x == hx + hw + 12, "first choice: right of the score card"
    assert x + w <= 750

    # No room beside it and none below it: the far corner, still clear.
    dpg.sizes["scene_image"] = (560, 300)
    ws._empty_card_offset = (0, 0)
    ws._sync_empty_state(ws._geo)
    x, y = dpg.config["empty_state_card"]["pos"]
    assert (x, y) == (560 - w, 43 + 300 - h)


def test_empty_card_hides_once_a_part_is_loaded():
    dpg = _MeasuringDpg(sizes={"empty_state_card": (440, 150), "scene_image": (1000, 600)})
    ws = _workspace(dpg)
    ws.state.part_path = "parts/bracket.stl"
    ws._sync_empty_state(ws._geo)
    assert dpg.config["empty_state_card"]["show"] is False


def test_visible_top_tracks_the_uv_crop():
    ws = _workspace()
    ws._geo = studio_layout.compute_geometry(2000, 1200, chrome_h=240)
    expected = int(round(ws._geo.uv[1] * studio_gui._SCENE_H))
    assert ws._visible_top() == expected
    # A canvas that is exactly 16:10 has no crop at all.
    ws._geo = studio_layout.compute_geometry(1440, 900 + 240, chrome_h=240)
    assert ws._visible_top() == 0


def test_dock_never_takes_the_canvas_below_its_minimum():
    ws = _workspace()
    budget = ws._vertical_budget()
    assert budget >= studio_ui.STATUS_BAR_H
    # With nothing laid out yet the first frame falls back to the constant
    # estimate rather than a zero budget that would swallow the status bar.
    assert budget == studio_layout.chrome_budget(include_menu=False)


def test_vertical_budget_uses_the_measured_body_offset():
    dpg = _MeasuringDpg(positions={"body_row": (10, 172)})
    ws = _workspace(dpg)
    assert ws._vertical_budget() == (
        172
        + 2 * studio_layout.ITEM_SPACING_Y
        + studio_ui.STATUS_BAR_H
        + studio_layout.WINDOW_PAD_Y
    )
