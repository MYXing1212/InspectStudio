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
def test_arrange_materialises_one_tab_per_open_feed():
    """Tabs replaced the four-thumbnail row: one picture, full dock width."""
    ws = _workspace()
    for name in studio_state.VIEW_NAMES:
        ws.view_windows[name] = True
    ws._geo = studio_layout.compute_geometry(1800, 1000)
    ws._arrange_previews()

    # No top-level window is moved any more; z-order can no longer hide a feed.
    assert ws.dpg.positions == {}
    assert ws._arrangement.mode == "dock"
    assert ws.dpg.config["preview_dock"]["height"] == ws._preview_dock_h
    for name in studio_state.VIEW_NAMES:
        assert ws.dpg.shown[f"tab_view_{name}"] is True
        assert ws.dpg.config[f"img_{name}"]["width"] == ws._preview_cell_w
        assert ws.dpg.config[f"img_{name}"]["height"] == ws._preview_image_h
    # Exactly one feed is on screen, and the hit test follows it.
    active = ws._preview_tab
    assert active in studio_state.VIEW_NAMES
    origin = ws._preview_origins[active]
    assert ws._preview_at(origin[0] + 4, origin[1] + 4) == active


def test_closing_the_active_feed_keeps_the_dock_height():
    ws = _workspace()
    for name in studio_state.VIEW_NAMES:
        ws.view_windows[name] = True
    ws._arrange_previews()
    dock_h = ws._preview_dock_h
    image_h = ws._preview_image_h
    ws._preview_tab = "scanner_pointcloud"
    ws.view_windows["scanner_pointcloud"] = False
    ws._arrange_previews()
    # One picture is shown either way, so the dock (and the 3D canvas) keeps its
    # height; only which tab is materialised changes.
    assert ws._preview_dock_h == dock_h
    assert ws._preview_image_h == image_h
    assert ws.dpg.shown["tab_view_scanner_pointcloud"] is False
    assert ws._preview_tab != "scanner_pointcloud"


def test_window_state_uses_show_flag_when_child_has_no_visible_state():
    ws = _workspace()
    ws._preview_tab = "tracker_left"
    ws.view_windows["tracker_left"] = True
    ws.state.views["tracker_left"] = True
    ws.dpg.shown["tab_view_tracker_left"] = False
    # is_item_visible raises KeyError in the double; reconciliation must not
    # crash and must still honour the explicit show flag.
    ws._pump_window_state()
    assert ws.view_windows["tracker_left"] is False
    assert ws.state.views["tracker_left"] is False
    assert ws._layout_dirty is True

    ws.view_windows["scanner_camera"] = True
    ws.dpg.shown["tab_view_scanner_camera"] = True
    ws._pump_window_state()
    assert ws.view_windows["scanner_camera"] is True
