# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T42 -- draggable column separators.

The workspace used to recompute three fixed-width child windows on every
viewport resize, so the borders between the scene tree, 3D canvas, control
panel and preview dock were not interactive at all. These tests pin the two
halves of the fix:

* the pure geometry bills each separator (including DPG's item-spacing gaps)
  and keeps every column inside the client, even for a user-dragged width;
* the deferred input path turns a press/drag on a separator into a clamped
  layout override without orbiting the camera or selecting an object.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import types

import pytest

from sim import file_drop, studio_gui, studio_layout

ROOT = Path(__file__).resolve().parents[1]
import studio_source_helper  # noqa: E402

GUI_SRC = studio_source_helper.studio_source()  # studio_gui.py + its mixins
LAYOUT_SRC = (ROOT / "sim" / "studio_layout.py").read_text(encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# Pure geometry
# ---------------------------------------------------------------------------
def test_separator_width_is_billed_in_full_including_item_spacing():
    geo = studio_layout.compute_geometry(1600, 1000, splitter_w=studio_layout.SPLITTER_W)
    inner = geo.window_w - 2 * studio_layout.WINDOW_PAD
    # rail | gap | tree | gap | splitter | gap | scene | gap | splitter | gap | panel
    used = (
        geo.rail_w
        + 5 * studio_layout.GAP
        + 2 * studio_layout.SPLITTER_W
        + geo.tree_w
        + geo.scene_w
        + geo.panel_w
    )
    assert used == inner
    assert geo.splitter_w == studio_layout.SPLITTER_W
    # The 3D area still starts after the tree *and* its separator.
    assert geo.scene_rect()[0] == (
        studio_layout.WINDOW_PAD
        + geo.rail_w
        + studio_layout.GAP
        + geo.tree_w
        + studio_layout.GAP
        + studio_layout.SPLITTER_W
        + studio_layout.GAP
    )


def test_zero_splitter_width_keeps_the_legacy_geometry():
    plain = studio_layout.compute_geometry(1600, 1000)
    with_splitter = studio_layout.compute_geometry(1600, 1000, splitter_w=0)
    assert (plain.scene_w, plain.tree_w, plain.panel_w) == (
        with_splitter.scene_w, with_splitter.tree_w, with_splitter.panel_w
    )
    assert with_splitter.scene_rect() == plain.scene_rect()


def test_user_widths_are_clamped_and_the_canvas_absorbs_the_rest():
    geo = studio_layout.compute_geometry(1600, 1000, splitter_w=studio_layout.SPLITTER_W)
    # A tiny panel request must not fall below the readable minimum; a huge
    # tree request must leave MIN_SCENE_W for the 3D view.
    out = studio_layout.apply_split_overrides(geo, {"tree": 2000, "panel": 20})
    assert out.tree_w >= studio_layout.MIN_SIDE_W
    assert out.panel_w >= studio_layout.MIN_PANEL_W
    assert out.scene_w >= studio_layout.MIN_SCENE_W
    available = geo.scene_w + geo.tree_w + geo.panel_w
    assert out.scene_w + out.tree_w + out.panel_w == available
    assert out.image_w == max(1, out.scene_w - 20)
    assert out.uv == studio_layout.fit_uv(out.image_w, out.image_h)


def test_overrides_survive_a_smaller_client_without_overflow():
    big = studio_layout.compute_geometry(1920, 1200, splitter_w=studio_layout.SPLITTER_W)
    dragged = studio_layout.apply_split_overrides(big, {"tree": 520, "panel": 600})
    small = studio_layout.compute_geometry(1280, 800, splitter_w=studio_layout.SPLITTER_W)
    shrunk = studio_layout.apply_split_overrides(
        small, {"tree": dragged.tree_w, "panel": dragged.panel_w}
    )
    inner = shrunk.window_w - 2 * studio_layout.WINDOW_PAD
    assert shrunk.scene_w + shrunk.tree_w + shrunk.panel_w <= inner
    assert shrunk.scene_w >= 1
    assert shrunk.tree_w <= inner and shrunk.panel_w <= inner


def test_dock_height_override_is_clamped():
    assert studio_layout.clamp_dock_height(999, 300, 120) == 300
    assert studio_layout.clamp_dock_height(10, 300, 120) == 120
    assert studio_layout.clamp_dock_height(220, 300, 120) == 220
    assert studio_layout.clamp_dock_height(220, 60, 120) == 0


# ---------------------------------------------------------------------------
# Deferred input path
# ---------------------------------------------------------------------------
def _workspace(rects, pointer, geo):
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = SimpleNamespace()
    ws._geometry = lambda: geo
    ws._pointer = pointer
    ws._splitter_rects = lambda: rects
    ws._set_splitter_hot = lambda _name: None
    ws._apply_item_theme = lambda *_args: None
    ws._split_overrides = {}
    ws._dock_height_override = None
    ws._splitter_press_pending = False
    ws._splitter_drag = None
    ws._splitter_hot = None
    ws._preview_dock_h = 200
    ws._layout_dirty = False
    ws._last_layout_tick = 12.0
    ws._drag_mouse = None
    ws._drag_pos = (999.0, 999.0)
    ws._press_pos = (999.0, 999.0)
    ws._pick_pending = True
    return ws


def test_tree_separator_drag_queues_a_width_override():
    geo = studio_layout.compute_geometry(1600, 1000, splitter_w=studio_layout.SPLITTER_W)
    rects = {"tree_splitter": (400.0, 20.0, 6.0, 600.0)}
    pos = [400.0, 300.0]
    ws = _workspace(rects, lambda: tuple(pos), geo)

    ws._on_mouse_down()
    ws._pump_splitter()
    assert ws._splitter_drag is not None
    assert ws._splitter_drag["name"] == "tree_splitter"
    assert ws._pick_pending is False and ws._drag_pos is None

    pos[0] += 60
    ws._pump_splitter()
    assert ws._split_overrides["tree"] == int(geo.tree_w + 60)
    assert ws._layout_dirty is True and ws._last_layout_tick == 0.0

    ws._on_mouse_release()
    assert ws._splitter_drag is None and ws._pick_pending is False


def test_panel_and_dock_separators_use_the_right_direction():
    geo = studio_layout.compute_geometry(1600, 1000, splitter_w=studio_layout.SPLITTER_W)
    rects = {
        "panel_splitter": (1200.0, 20.0, 6.0, 600.0),
        "dock_splitter": (12.0, 700.0, 1500.0, 6.0),
    }
    pos = [1200.0, 300.0]
    ws = _workspace(rects, lambda: tuple(pos), geo)

    ws._on_mouse_down()
    ws._pump_splitter()
    pos[0] -= 40  # drag left: the control panel grows
    ws._pump_splitter()
    assert ws._split_overrides["panel"] == int(geo.panel_w + 40)

    ws._on_mouse_release()
    pos[:] = [800.0, 700.0]
    ws._on_mouse_down()
    ws._pump_splitter()
    pos[1] -= 50  # drag up: the preview dock grows
    ws._pump_splitter()
    assert ws._dock_height_override == 250


def test_separator_drag_swallows_the_orbit_request():
    geo = studio_layout.compute_geometry(1600, 1000, splitter_w=studio_layout.SPLITTER_W)
    ws = _workspace({}, lambda: pytest.fail("pointer read during a separator drag"), geo)
    ws._splitter_drag = {"name": "tree_splitter"}
    ws._drag_mouse = ("drag",)
    ws._pump_drag()
    assert ws._drag_mouse is None


def test_release_before_pump_does_not_start_a_stale_drag():
    geo = studio_layout.compute_geometry(1600, 1000, splitter_w=studio_layout.SPLITTER_W)
    ws = _workspace(
        {"tree_splitter": (400.0, 20.0, 6.0, 600.0)},
        lambda: (400.0, 300.0),
        geo,
    )
    ws._on_mouse_down()
    ws._on_mouse_release()
    ws._pump_splitter()
    assert ws._splitter_drag is None


# ---------------------------------------------------------------------------
# Wiring (the DPG tree is only available with a live context)
# ---------------------------------------------------------------------------
def test_all_three_separators_are_created_and_resized():
    for tag in ("tree_splitter", "panel_splitter", "dock_splitter"):
        assert f'tag="{tag}"' in GUI_SRC
    assert 'resize("tree_splitter", _SPLITTER_W, geo.body_h)' in GUI_SRC
    assert 'resize("panel_splitter", _SPLITTER_W, geo.body_h)' in GUI_SRC
    assert 'resize(\n            "dock_splitter"' in GUI_SRC


def test_pump_wires_separator_before_layout_and_drag():
    body = GUI_SRC.split("def pump(self) -> None:", 1)[1].split("def dispose(self)", 1)[0]
    assert body.index("_pump_splitter") < body.index("self._pump_layout()")
    assert body.index("self._pump_layout()") < body.index("self._pump_drag()")


def test_press_handler_never_queries_dpg():
    body = studio_source_helper.source_between(
        "def _on_mouse_down(self)", "def _workspace_origin"
    )
    assert "self._splitter_press_pending = True" in body
    assert "get_mouse_pos" not in body


# ---------------------------------------------------------------------------
# Hit-test rects share the pointer's coordinate space
# ---------------------------------------------------------------------------
def test_separator_rects_use_item_pos_plus_parent_origin():
    """get_item_rect_min is broken on DPG 2.3.1 child windows (KeyError).

    The rect must be the *viewport* rect -- parent-relative ``get_item_pos``
    plus the workspace window's viewport origin -- so it can be compared with
    ``get_mouse_pos(local=False)``.  A geometry-only fallback left the grab
    zone ~39 px above the painted divider.
    """
    body = GUI_SRC.split("def _splitter_rects(self)", 1)[1].split("def _splitter_at", 1)[0]
    # The only mention of the broken API may be in the explanatory docstring.
    assert body.count("get_item_rect_min") <= 1
    assert "get_item_pos" in body
    assert "origin_x + float(pos[0])" in body
    assert "origin_y + float(pos[1])" in body


def _hover_workspace(hot, drag=None):
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._splitter_hot = hot
    ws._splitter_drag = drag
    return ws


def test_cursor_direction_matches_separator_orientation():
    assert _hover_workspace("tree_splitter")._splitter_cursor() == "ew"
    assert _hover_workspace("panel_splitter")._splitter_cursor() == "ew"
    assert _hover_workspace("dock_splitter")._splitter_cursor() == "ns"
    assert _hover_workspace(None)._splitter_cursor() is None
    # A drag keeps its cursor even if the pointer slips off the thin divider.
    assert _hover_workspace(
        None, {"name": "dock_splitter"}
    )._splitter_cursor() == "ns"


def test_cursor_hook_refreshes_on_hover_change():
    calls = []
    ws = _hover_workspace(None)
    ws._apply_item_theme = lambda *_args: None
    ws._file_drop = types.SimpleNamespace(refresh_cursor=lambda: calls.append(1))
    ws._set_splitter_hot("tree_splitter")
    assert len(calls) == 1
    ws._set_splitter_hot("tree_splitter")  # no change: no spurious refresh
    assert len(calls) == 1


def test_cursor_resources_and_provider_wiring_present_in_source():
    drop_src = Path(file_drop.__file__).read_text(encoding="utf-8")
    assert "WM_SETCURSOR" in drop_src
    assert "IDC_SIZEWE" in drop_src and "IDC_SIZENS" in drop_src
    assert "cursor_provider" in drop_src
    assert "refresh_cursor" in drop_src
    assert "WinViewportHooks" in GUI_SRC
    assert "cursor_provider=self._splitter_cursor" in GUI_SRC
