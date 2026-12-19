# -*- coding: utf-8 -*-
"""右侧功能面板改造回归：分页选择器、色调令牌、开关行比例、Tracker 叠加条。"""

from __future__ import annotations

from types import SimpleNamespace

import sim.studio_gui as studio_gui
import sim.studio_layout as studio_layout
import sim.studio_state as studio_state
import sim.studio_ui as studio_ui


def _ws() -> studio_gui._StudioWorkspace:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.state = studio_state.StudioState()
    ws._panel_stretch = []
    ws._canvas_freeze = None
    ws._capture_view_active = False
    return ws


# -- design tokens ----------------------------------------------------------
def test_every_page_has_a_tone_a_key_and_a_tag():
    labels = [label for row in studio_ui.TAB_ROWS for label in row]
    assert len(labels) == 7 and len(set(labels)) == 7
    for label in labels:
        assert label in studio_ui.TAB_TONES
        assert label in studio_ui.TAB_KEYS
        assert label in studio_gui._TAB_TAGS
    # every key is an ASCII theme-tag fragment, unique per page
    keys = [studio_ui.TAB_KEYS[label] for label in labels]
    assert all(key.isascii() for key in keys)
    assert len(set(keys)) == len(keys)


def test_section_tabs_map_to_known_pages():
    pages = {label for row in studio_ui.TAB_ROWS for label in row}
    assert set(studio_ui.SECTION_TABS.values()) <= pages


def test_tone_helpers_stay_in_range_and_lift_text():
    for tone in studio_ui.TAB_TONES.values():
        text = studio_ui.tone_text(tone)
        assert all(0 <= c <= 255 for c in text)
        assert sum(text) >= sum(tone)
        blended = studio_ui.tone_blend(tone, (0, 0, 0), 0.5)
        assert all(0 <= c <= 255 for c in blended)


def test_panel_cap_leaves_room_for_the_wider_column():
    assert studio_layout.MAX_PANEL_W >= 400


# -- weighted rows / switch rows ---------------------------------------------
def test_weighted_width_splits_row_and_charges_gaps():
    avail = 400
    widths = [
        studio_gui._StudioWorkspace._weighted_width(f"row:{i}/1,1,1,1", avail, 99)
        for i in range(4)
    ]
    assert len(set(widths)) == 1
    assert widths[0] * 4 + 7 * 3 <= avail
    assert widths[0] * 4 + 7 * 3 >= avail - 4  # rounding only


def test_weighted_width_honours_weights_and_bad_input():
    f = studio_gui._StudioWorkspace._weighted_width
    assert f("row:0/3,1", 407, 5) > f("row:1/3,1", 407, 5)
    assert f("half", 400, 123) == 123
    assert f("row:9/1,1", 400, 77) == 77
    assert f("row:x/1,1", 400, 66) == 66


def test_switch_row_gives_the_label_the_larger_share():
    ws = _ws()
    ws._geometry = lambda: SimpleNamespace(panel_w=440)
    label, switch = ws._switch_widths()
    assert label > switch >= 88
    assert label + 7 + switch == 440 - 56


# -- page switching -----------------------------------------------------------
def test_apply_tab_page_shows_exactly_one_page():
    shown = {}
    ws = _ws()
    ws.dpg = SimpleNamespace(
        configure_item=lambda item, **kw: shown.__setitem__(item, kw.get("show")),
        set_y_scroll=None,
    )
    ws._tab_pages = [(label, studio_gui._TAB_TAGS[label])
                     for row in studio_ui.TAB_ROWS for label in row]
    ws._apply_item_theme = lambda *a, **k: None
    ws._follow_pendant = lambda tag: None
    target = studio_gui._TAB_TAGS["运动学"]
    ws._apply_tab_page(target)
    assert [tag for tag, on in shown.items() if on] == [target]
    assert len(shown) == 7


# -- Tracker overlay bar --------------------------------------------------------
def test_canvas_is_frozen_follows_freeze_and_capture_state():
    ws = _ws()
    assert not ws._canvas_is_frozen()
    ws._canvas_freeze = {"pair": True}
    assert ws._canvas_is_frozen()
    ws._canvas_freeze = None
    ws._capture_view_active = True
    assert ws._canvas_is_frozen()


def test_freeze_bar_is_big_enough_to_spot():
    assert studio_gui._FREEZE_BAR_W >= 400
    assert studio_gui._FREEZE_BAR_H >= 48
