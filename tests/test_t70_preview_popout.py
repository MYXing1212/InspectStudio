# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T70 -- dock ⊕ pops a feed into a detached, N-up preview window.

The per-feed ⊕ used to freeze that feed onto the main 3D canvas.  It now
toggles the feed in a separate floating window: one feed fills it, a second
switches it to a left/right pair, three or four use a 2x2 grid (third centred
on the second row).  The window stops just above the dock's per-feed ⊕ row so
feeds can still be added/removed while it is open; the dock checkboxes and
the 3D canvas are untouched, and double-click still focuses the main canvas.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui, studio_state, studio_ui  # noqa: E402


class _PopoutDpg:
    def __init__(self, existing=()) -> None:
        self.existing = set(existing)
        self.config: dict = {}
        self.values: dict = {}
        self.themes: dict = {}
        self.rects: dict = {}

    def does_item_exist(self, tag):
        return tag in self.existing

    def get_item_rect_min(self, tag):
        left, top, _w, _h = self.rects[tag]
        return [left, top]

    def get_item_rect_size(self, tag):
        _l, _t, width, height = self.rects[tag]
        return [width, height]

    def configure_item(self, tag, **kwargs):
        self.config.setdefault(tag, {}).update(kwargs)

    def get_item_configuration(self, tag):
        return dict(self.config.get(tag, {"show": False}))

    def set_value(self, tag, value):
        self.values[tag] = value

    def get_value(self, tag):
        return self.values.get(tag)

    def bind_item_theme(self, tag, theme):
        self.themes[tag] = theme


def _workspace() -> studio_gui._StudioWorkspace:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.state = studio_state.StudioState()
    ws.view_windows = {name: True for name in studio_state.VIEW_NAMES}
    ws.frames = {}
    ws._popout_views = []
    ws._popout_open = False
    ws._popout_sig = None
    ws._status_hint = ""
    ws._preview_transform = {
        name: {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
        for name in studio_state.VIEW_NAMES
    }
    ws._scene_dirty = False
    ws._distance = 2000.0
    ws._wheel_request = 0.0
    ws.dpg = _PopoutDpg(
        existing={
            "preview_popout",
            "preview_popout_title",
            "preview_popout_body",
            *(f"focus_{name}" for name in studio_state.VIEW_NAMES),
        }
    )
    ws._refresh_labels = lambda: None  # type: ignore[method-assign]
    return ws


# ---------------------------------------------------------------------------
# Pure N-up layout
# ---------------------------------------------------------------------------
def test_popout_grid_and_rows_are_one_two_then_two_by_two():
    assert studio_ui.preview_popout_grid(0) == (0, 0)
    assert studio_ui.preview_popout_grid(1) == (1, 1)
    assert studio_ui.preview_popout_grid(2) == (1, 2)
    assert studio_ui.preview_popout_grid(3) == (2, 2)
    assert studio_ui.preview_popout_grid(4) == (2, 2)

    assert studio_ui.preview_popout_rows(["a"]) == [["a"]]
    assert studio_ui.preview_popout_rows(["a", "b"]) == [["a", "b"]]
    assert studio_ui.preview_popout_rows(["a", "b", "c"]) == [["a", "b"], ["c"]]
    assert studio_ui.preview_popout_rows(["a", "b", "c", "d"]) == [
        ["a", "b"], ["c", "d"]
    ]


def test_popout_cells_keep_the_feed_aspect_and_fit_above_the_dock_buttons():
    ws = _workspace()
    ws.dpg.get_viewport_client_width = lambda: 1786
    ws.dpg.get_viewport_client_height = lambda: 968
    # The dock's per-feed ⊕ buttons sit at y=665 in the real 1786x968 window.
    ws.dpg.get_item_rect_min = lambda tag: [0.0, 665.0]
    sizes = {}
    for count in (1, 2, 3, 4):
        rows, cols = studio_ui.preview_popout_grid(count)
        sizes[count] = studio_gui._StudioWorkspace._preview_popout_cell_size(
            ws, count, rows, cols
        )
    for _count, (width, height) in sizes.items():
        assert abs(height / width - studio_gui._PREVIEW_H / studio_gui._PREVIEW_W) < 0.02
    # The popup stops 24 px above the dock's ⊕ row (665) with 60 px chrome.
    assert studio_gui._StudioWorkspace._preview_popout_bottom_limit(ws) == 641.0

    gap = studio_gui._PREVIEW_POPOUT_GAP
    caption = studio_gui._PREVIEW_POPOUT_CAPTION_H + 8
    # 2-up is left/right and uses the width budget.
    assert sizes[2][0] * 2 + gap <= 1706
    # 3-up and 4-up share the same 2x2 cells; third is centred by the rebuilder.
    rows4, cols4 = studio_ui.preview_popout_grid(4)
    assert (rows4, cols4) == (2, 2)
    assert sizes[3] == sizes[4]
    assert sizes[4][0] * 2 + gap <= 1706
    # The 2x2 window (including the title/padding estimate) ends above the
    # dock's ⊕ row 665, so every per-feed button stays clickable while open.
    content_h = (
        studio_gui._PREVIEW_POPOUT_HEADER_H
        + 12
        + rows4 * (sizes[4][1] + caption)
        + (rows4 - 1) * gap
    )
    assert 24 + 60 + content_h <= 665


# ---------------------------------------------------------------------------
# Dock ⊕ wiring and state
# ---------------------------------------------------------------------------
def test_dock_focus_button_queues_a_popout_not_a_canvas_focus():
    source = inspect.getsource(studio_gui._StudioWorkspace._build_preview_windows)
    assert 'f"popout_preview:{view}"' in source
    assert "focus_preview:" not in source
    assert "弹出到独立窗口" in source
    assert "双击画面仍聚焦主画布" in source


def test_popout_commands_reach_the_toggle_and_close_handlers():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._pending_commands = ["popout_preview:tracker_left", "popout_close"]
    seen: list = []

    ws._toggle_popout_preview = lambda name: seen.append(("toggle", name))  # type: ignore[method-assign]
    ws._close_preview_popout = lambda: seen.append(("close", None))  # type: ignore[method-assign]

    studio_gui._StudioWorkspace._pump_commands(ws)

    assert seen == [("toggle", "tracker_left"), ("close", None)]


def test_build_ui_creates_the_detached_preview_window():
    source = inspect.getsource(studio_gui._StudioWorkspace._build_ui)
    assert "self._build_preview_popout()" in source


def test_toggle_adds_feeds_in_click_order_and_removes_on_second_click():
    ws = _workspace()
    seen: list = []
    ws._sync_preview_popout = lambda: seen.append(list(ws._popout_views))  # type: ignore[method-assign]

    studio_gui._StudioWorkspace._toggle_popout_preview(ws, "scanner_camera")
    studio_gui._StudioWorkspace._toggle_popout_preview(ws, "tracker_left")
    assert ws._popout_views == ["scanner_camera", "tracker_left"]
    assert "独立预览窗口：2 路" in ws._status_hint

    # A second click on the same feed takes it back out; the other remains.
    studio_gui._StudioWorkspace._toggle_popout_preview(ws, "scanner_camera")
    assert ws._popout_views == ["tracker_left"]

    studio_gui._StudioWorkspace._toggle_popout_preview(ws, "tracker_left")
    assert ws._popout_views == []
    assert "已收起" in ws._status_hint
    assert len(seen) == 4


def test_toggle_refuses_a_feed_that_is_not_open_in_the_dock():
    ws = _workspace()
    ws.view_windows["scanner_camera"] = False
    ws._sync_preview_popout = lambda: (_ for _ in ()).throw(AssertionError("no sync"))  # type: ignore[method-assign]
    studio_gui._StudioWorkspace._toggle_popout_preview(ws, "scanner_camera")
    assert ws._popout_views == []
    assert "未打开" in ws._status_hint


def test_sync_shows_the_window_lights_active_buttons_and_hides_when_empty():
    ws = _workspace()
    built: list = []
    ws._preview_popout_cell_size = lambda count, rows, cols: (500, 312)  # type: ignore[method-assign]
    ws._rebuild_preview_popout_body = lambda names, cw, ch: built.append((list(names), cw, ch))  # type: ignore[method-assign]
    ws._popout_views = ["tracker_left", "scanner_camera"]

    studio_gui._StudioWorkspace._sync_preview_popout(ws)

    assert built == [(["tracker_left", "scanner_camera"], 500, 312)]
    assert ws.dpg.config["preview_popout"]["show"] is True
    assert "2/4 路" in ws.dpg.values["preview_popout_title"]
    assert ws.dpg.themes["focus_tracker_left"] == "studio_theme_rail_active"
    assert ws.dpg.themes["focus_scanner_camera"] == "studio_theme_rail_active"
    assert ws.dpg.themes["focus_tracker_right"] == "studio_theme_ghost"
    assert ws._popout_open is True
    assert ws._popout_sig == ("tracker_left", "scanner_camera")

    ws._popout_views = []
    studio_gui._StudioWorkspace._sync_preview_popout(ws)
    assert ws.dpg.config["preview_popout"]["show"] is False
    assert ws.dpg.themes["focus_tracker_left"] == "studio_theme_ghost"
    assert ws._popout_open is False


# ---------------------------------------------------------------------------
# Pump: dock closes and the window's title-bar X
# ---------------------------------------------------------------------------
def test_pump_drops_a_feed_that_was_closed_in_the_dock():
    ws = _workspace()
    ws._popout_views = ["tracker_left", "scanner_camera"]
    ws._popout_open = True
    ws.dpg.config["preview_popout"] = {"show": True}
    ws.view_windows["tracker_left"] = False
    synced: list = []
    ws._sync_preview_popout = lambda: synced.append(list(ws._popout_views))  # type: ignore[method-assign]

    studio_gui._StudioWorkspace._pump_preview_popout(ws)

    assert ws._popout_views == ["scanner_camera"]
    assert synced == [["scanner_camera"]]


def test_pump_forgets_the_set_when_the_popup_is_closed_with_its_x():
    ws = _workspace()
    ws._popout_views = ["tracker_left", "scanner_camera"]
    ws._popout_open = True
    ws.dpg.config["preview_popout"] = {"show": False}  # title-bar X cleared show
    synced: list = []
    ws._sync_preview_popout = lambda: synced.append(list(ws._popout_views))  # type: ignore[method-assign]

    studio_gui._StudioWorkspace._pump_preview_popout(ws)

    assert ws._popout_views == []
    assert ws._popout_open is False
    assert synced == [[]]


# ---------------------------------------------------------------------------
# Captions reuse the dock HUD
# ---------------------------------------------------------------------------
def test_popout_caption_reuses_the_dock_hud_and_marks_a_missing_frame():
    ws = _workspace()
    ws.dpg.values["hud_tracker_left"] = "模式 彩色 | 同步帧 1 | 检测 240 | 匹配 240"
    ws.frames["tracker_left"] = object()
    caption = studio_gui._StudioWorkspace._preview_popout_caption(ws, "tracker_left")
    assert caption.startswith("左目 · ")
    assert caption.endswith("模式 彩色 | 同步帧 1 | 检测 240 | 匹配 240")

    ws.frames.pop("tracker_left")
    assert "等待帧数据" in studio_gui._StudioWorkspace._preview_popout_caption(
        ws, "tracker_left"
    )


# ---------------------------------------------------------------------------
# Zoom / pan / reset inside the popped-out cells
# ---------------------------------------------------------------------------
def _popup_two(ws):
    ws._popout_open = True
    ws._popout_views = ["scanner_camera", "tracker_left"]
    ws.dpg.existing.update(
        {
            "preview_popout_img_scanner_camera",
            "preview_popout_img_tracker_left",
        }
    )
    ws.dpg.rects.update(
        {
            "preview_popout_img_scanner_camera": (100.0, 200.0, 300.0, 180.0),
            "preview_popout_img_tracker_left": (410.0, 200.0, 300.0, 180.0),
        }
    )
    return ws


def test_popout_image_hit_test_uses_only_the_picture_rects():
    ws = _popup_two(_workspace())
    assert ws._preview_popout_at(150.0, 250.0) == "scanner_camera"
    assert ws._preview_popout_at(450.0, 250.0) == "tracker_left"
    assert ws._preview_popout_at(405.0, 250.0) is None  # gap between cells
    assert ws._preview_popout_at(150.0, 190.0) is None  # caption/title area
    ws._popout_open = False
    assert ws._preview_popout_at(150.0, 250.0) is None


def test_wheel_over_a_popped_cell_zooms_that_feed_and_not_the_camera():
    ws = _popup_two(_workspace())
    ws._pointer = lambda: (150.0, 250.0)
    ws._preview_at = lambda _x, _y: None  # dock is not under the popup
    ws._in_scene = lambda _x, _y: True   # canvas is underneath: must not zoom it
    ws._wheel_request = 1.0

    studio_gui._StudioWorkspace._pump_wheel(ws)

    assert ws._preview_transform["scanner_camera"]["zoom"] == pytest.approx(1.1)
    assert ws._preview_transform["tracker_left"]["zoom"] == 1.0
    assert ws._distance == 2000.0
    assert ws._scene_dirty is False

    ws._pointer = lambda: (450.0, 250.0)
    ws._wheel_request = -1.0
    studio_gui._StudioWorkspace._pump_wheel(ws)
    assert ws._preview_transform["tracker_left"]["zoom"] == pytest.approx(1 / 1.1)


def test_dragging_inside_a_popped_cell_pans_that_feed_and_never_orbits():
    ws = _popup_two(_workspace())
    ws._preview_transform["scanner_camera"]["zoom"] = 2.0
    ws._pointer = lambda: (150.0, 250.0)
    ws._drag_mouse = ("drag",)
    ws._mouse_left_down = True
    ws._drag_anchor_pending = True
    ws._drag_pos = None

    ws._pump_drag()  # press edge -> popup pan grab (before the window guard)
    assert ws._popout_pan is not None
    assert ws._popout_pan["name"] == "scanner_camera"

    ws._pointer = lambda: (170.0, 260.0)
    ws._drag_mouse = ("drag",)
    ws._drag_anchor_pending = False
    ws._pump_drag()

    scale = studio_gui._PREVIEW_W / 300.0
    state = ws._preview_transform["scanner_camera"]
    assert state["pan_x"] == pytest.approx(20.0 * scale)
    assert state["pan_y"] == pytest.approx(10.0 * scale)
    assert ws._scene_dirty is False

    studio_gui._StudioWorkspace._on_mouse_release(ws)
    assert ws._popout_pan is None


def test_double_click_in_a_popped_cell_resets_that_feed_only():
    ws = _popup_two(_workspace())
    ws._preview_transform["scanner_camera"] = {
        "zoom": 2.4, "pan_x": 30.0, "pan_y": -12.0,
    }
    ws._preview_transform["tracker_left"] = {
        "zoom": 3.0, "pan_x": 5.0, "pan_y": 6.0,
    }
    ws._pointer = lambda: (150.0, 250.0)
    ws._preview_at = lambda _x, _y: None
    ws._pending_keys = ["reset_view_hit"]

    studio_gui._StudioWorkspace._pump_keys(ws)

    assert ws._preview_transform["scanner_camera"] == {
        "zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0,
    }
    assert ws._preview_transform["tracker_left"]["zoom"] == 3.0
    assert "重置" in ws._status_hint


def test_popup_reset_command_resets_every_popped_feed():
    ws = _popup_two(_workspace())
    ws._preview_transform["scanner_camera"] = {
        "zoom": 2.4, "pan_x": 30.0, "pan_y": -12.0,
    }
    ws._preview_transform["tracker_left"] = {
        "zoom": 3.0, "pan_x": 5.0, "pan_y": 6.0,
    }
    ws._pending_commands = ["popout_reset_zoom"]

    studio_gui._StudioWorkspace._pump_commands(ws)

    assert ws._preview_transform["scanner_camera"] == {
        "zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0,
    }
    assert ws._preview_transform["tracker_left"] == {
        "zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0,
    }
    assert "已重置" in ws._status_hint
