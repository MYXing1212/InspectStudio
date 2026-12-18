# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T28: the four sensor feeds are docked inside the main workspace.

The feeds used to be top-level DearPyGui windows placed by
``arrange_workspace``. On a 1080p/720p display that function fell back to
``float``, so the feeds overlapped ``studio_main``. A click or drag in the 3D
canvas raised the workspace above them and all four appeared to vanish, even
though DPG still reported them visible (occlusion is not ``is_item_visible``).

The fix docks them as child windows. These tests pin the new invariants:
non-overlap, bounded cell size, and a close-detection path that works with
child windows (which have no ``visible`` state key before their first layout).
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui, studio_layout, studio_state  # noqa: E402


class _Dpg:
    """Minimal recorder: enough for layout and window-state reconciliation."""

    def __init__(self) -> None:
        self.config: dict = {}
        self.positions: dict = {}
        self.values: dict = {}
        self.shown: dict = {}
        self.mouse = (100.0, 100.0)

    def configure_item(self, tag, **kwargs):
        self.config.setdefault(tag, {}).update(kwargs)
        if "show" in kwargs:
            self.shown[tag] = bool(kwargs["show"])

    def get_item_configuration(self, tag):
        return {"show": self.shown.get(tag, True)}

    def is_item_visible(self, tag):
        # Real DPG raises KeyError here for a child window that has not been
        # laid out yet. The workspace must survive that.
        raise KeyError("visible")

    def set_item_pos(self, tag, pos):
        self.positions[tag] = list(pos)

    def set_value(self, tag, value):
        self.values[tag] = value

    def get_value(self, tag):
        return self.values.get(tag)

    def does_item_exist(self, _tag):
        return True

    def get_mouse_pos(self, local=False):
        return self.mouse

    def get_viewport_client_width(self):
        return 1920

    def get_viewport_client_height(self):
        return 1080

    @contextmanager
    def window(self, **_kwargs):
        yield

    @contextmanager
    def child_window(self, **_kwargs):
        yield

    @contextmanager
    def group(self, **_kwargs):
        yield


def _workspace() -> studio_gui._StudioWorkspace:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _Dpg()
    ws.state = studio_state.StudioState()
    ws.view_windows = {name: False for name in studio_state.VIEW_NAMES}
    ws._preview_origins = {}
    ws._preview_dock_h = 0
    ws._preview_cell_w = 0
    ws._preview_image_h = 0
    ws._layout_dirty = False
    ws._geo = None
    return ws


# ---------------------------------------------------------------------------
# Pure geometry
# ---------------------------------------------------------------------------
def test_dock_splits_the_row_and_caps_a_single_preview():
    four = studio_layout.docked_preview_width(1900, 4)
    one = studio_layout.docked_preview_width(1900, 1)
    assert four == min(
        studio_layout.DOCK_MAX_PREVIEW_W,
        (1900 - studio_layout.GAP * 5) // 4,
    )
    # A lone preview must not become a 1900 px wall.
    assert one == studio_layout.DOCK_MAX_PREVIEW_W
    assert four >= studio_layout.DOCK_MIN_PREVIEW_W


def test_dock_cell_keeps_the_native_preview_aspect():
    width, image_h, dock_h = studio_layout.docked_preview_geometry(1900, 4)
    image_w = width - 2 * studio_layout.WINDOW_PAD
    assert image_h == pytest.approx(image_w / studio_layout.PREVIEW_ASPECT, abs=1)
    assert dock_h == image_h + studio_layout.DOCK_CHROME_H


def test_zero_previews_collapses_the_dock():
    assert studio_layout.docked_preview_geometry(1900, 0) == (0, 0, 0)


def test_geometry_reserves_the_dock_without_shrinking_the_window_width():
    plain = studio_layout.compute_geometry(1900, 1046)
    docked = studio_layout.compute_geometry(1900, 1046, preview_dock_h=240)
    assert docked.window_w == plain.window_w
    assert docked.window_h == plain.window_h
    assert docked.body_h == plain.body_h - 240
    assert docked.image_h == plain.image_h - 240
    # The client cannot grow, so the body never becomes negative.
    assert studio_layout.compute_geometry(1900, 200, preview_dock_h=1000).body_h >= 0


def test_docked_strip_never_overlaps_the_3d_scene():
    client_w, client_h = 1920, 1080
    band = studio_layout.MENU_BAR_HEIGHT
    _cell_w, _image_h, dock_h = studio_layout.docked_preview_geometry(
        client_w - 2 * studio_layout.WINDOW_PAD, 4
    )
    geo = studio_layout.compute_geometry(
        client_w, client_h - band, preview_dock_h=dock_h
    )
    scene_bottom = geo.scene_rect()[1] + geo.scene_rect()[3]
    dock_top = band + studio_layout.WINDOW_PAD + geo.body_h + 10
    assert dock_top >= scene_bottom
    assert dock_top + dock_h <= client_h


# ---------------------------------------------------------------------------
# Workspace wiring
# ---------------------------------------------------------------------------
def test_multiview_geometry_splits_the_row_and_keeps_one_height_budget():
    one = studio_layout.multiview_dock_geometry(1600, 1)
    four = studio_layout.multiview_dock_geometry(1600, 4)
    assert one[0] == 1600
    assert four[0] < one[0] and four[0] >= studio_layout.DOCK_MIN_PREVIEW_W
    # The dock stays one readable height whether 1 or 4 feeds are checked.
    assert one[3] == four[3]
    assert four[1] / four[2] == pytest.approx(studio_layout.PREVIEW_ASPECT, abs=0.05)
    assert studio_layout.multiview_dock_geometry(1600, 0) == (0, 0, 0, 0)


def test_arrange_materialises_every_checked_feed_in_one_row():
    """The checkable header can show any 1-4 combination side by side."""
    ws = _workspace()
    for name in studio_state.VIEW_NAMES:
        ws.view_windows[name] = True
    ws._geo = studio_layout.compute_geometry(1800, 1000)
    ws._arrange_previews()

    # No top-level window is moved any more; z-order can no longer hide a feed.
    assert ws.dpg.positions == {}
    assert ws._arrangement.mode == "dock"
    assert ws.dpg.config["preview_dock"]["height"] == ws._preview_dock_h
    assert set(ws._preview_origins) == set(studio_state.VIEW_NAMES)
    for name in studio_state.VIEW_NAMES:
        assert ws.dpg.shown[f"view_panel_{name}"] is True
        assert ws.dpg.config[f"img_{name}"]["width"] == ws._preview_cell_w
        assert ws.dpg.config[f"img_{name}"]["height"] == ws._preview_image_h
        origin = ws._preview_origins[name]
        assert ws._preview_at(origin[0] + 4, origin[1] + 4) == name
    # Columns never overlap: each panel starts after its left neighbour.
    lefts = [ws._preview_origins[name][0] for name in studio_state.VIEW_NAMES]
    assert lefts == sorted(lefts) and len(set(lefts)) == len(lefts)


def test_any_checkbox_subset_is_shown_and_unchecked_panels_stay_hidden():
    ws = _workspace()
    ws.view_windows["tracker_right"] = True
    ws.view_windows["scanner_camera"] = True
    ws._geo = studio_layout.compute_geometry(1800, 1000)
    ws._arrange_previews()
    for name in studio_state.VIEW_NAMES:
        assert ws.dpg.shown[f"view_panel_{name}"] is (name in ("tracker_right", "scanner_camera"))
    assert ws.dpg.values["view_toggle_tracker_right"] is True
    assert ws.dpg.values["view_toggle_scanner_camera"] is True
    assert ws.dpg.values["view_toggle_tracker_left"] is False
    assert ws.dpg.values["preview_dock_summary"] == "2/4 路"


def test_closing_one_feed_keeps_the_dock_height_and_keeps_the_others():
    ws = _workspace()
    for name in studio_state.VIEW_NAMES:
        ws.view_windows[name] = True
    ws._arrange_previews()
    dock_h = ws._preview_dock_h
    image_h = ws._preview_image_h
    ws._preview_tab = "scanner_pointcloud"
    ws.view_windows["scanner_pointcloud"] = False
    ws._arrange_previews()
    # The remaining three feeds still fill the same dock height; only the
    # unchecked panel disappears and the primary anchor moves on.
    assert ws._preview_dock_h == dock_h
    assert ws._preview_image_h == image_h
    assert ws.dpg.shown["view_panel_scanner_pointcloud"] is False
    assert ws._preview_tab != "scanner_pointcloud"
    for name in ("tracker_left", "tracker_right", "scanner_camera"):
        assert ws.dpg.shown[f"view_panel_{name}"] is True
        origin = ws._preview_origins[name]
        assert ws._preview_at(origin[0] + 4, origin[1] + 4) == name


def test_window_state_uses_show_flag_when_child_has_no_visible_state():
    ws = _workspace()
    ws._preview_tab = "tracker_left"
    ws.view_windows["tracker_left"] = True
    ws.state.views["tracker_left"] = True
    ws.dpg.shown["view_panel_tracker_left"] = False
    # is_item_visible raises KeyError in the double; reconciliation must not
    # crash and must still honour the explicit show flag.
    ws._pump_window_state()
    assert ws.view_windows["tracker_left"] is False
    assert ws.state.views["tracker_left"] is False
    assert ws._layout_dirty is True

    ws.view_windows["scanner_camera"] = True
    ws.dpg.shown["view_panel_scanner_camera"] = True
    ws._pump_window_state()
    assert ws.view_windows["scanner_camera"] is True


def test_a_feed_enabled_from_the_menu_survives_the_pump_reconcile():
    """Pump order matters: window-state runs before the pending layout.

    Once the dock is collapsed its panels are show=False.  A menu item that
    enables a feed sets view_windows=True; if _pump_window_state treated the
    stale show=False as an operator close, the view was cleared again before
    _pump_layout could reopen the dock (the user-visible "can't open it again").
    """
    ws = _workspace()
    ws._queue_previews = lambda: None
    ws._refresh_labels = lambda: None
    ws._arrange_previews()
    assert ws.dpg.shown["preview_dock"] is False

    ws._on_menu_view(None, True, "tracker_left")
    assert ws.view_windows["tracker_left"] is True
    ws._pump_window_state()  # pump runs this BEFORE _pump_layout
    assert ws.view_windows["tracker_left"] is True
    assert ws.state.views["tracker_left"] is True

    ws._arrange_previews()
    assert ws.dpg.shown["preview_dock"] is True
    assert ws.dpg.shown["view_panel_tracker_left"] is True


def test_view_page_buttons_reopen_the_dock_through_the_real_command_queue():
    ws = _workspace()
    ws._queue_previews = lambda: None
    ws._refresh_labels = lambda: None
    ws._status_hint = ""
    ws._pending_commands = []
    ws._pending_keys = []
    ws._arrange_previews()
    assert ws.dpg.shown["preview_dock"] is False

    ws._queue_command("views:tracker")  # what the 视图 page buttons do
    ws._pump_commands()
    ws._pump_window_state()
    assert ws.view_windows["tracker_left"] is True
    assert ws.state.views["tracker_left"] is True
    ws._arrange_previews()
    assert ws.dpg.shown["preview_dock"] is True
    assert ws.dpg.values["view_toggle_tracker_left"] is True
