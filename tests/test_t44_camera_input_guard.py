"""T44: camera input stays alive in every workspace state.

Two failure modes found with a real-DPG probe after the T43 fix:

* A focused preview / capture result pins a still 2D image to the canvas, and
  pump() skips render_scene() while it is showing. Orbit/pan/zoom kept mutating
  the camera underneath that still picture: all three gestures looked dead, and
  the view jumped on「返回 3D 场景」. Camera input now dismisses the still
  image first, so the same gesture acts on a live 3D frame.
* ImGui only dispatches the global release handler inside the viewport. A
  separator/gizmo grab that ends outside left ``_splitter_drag`` /
  ``_gizmo_drag`` / ``_mouse_left_down`` stale: the first two swallowed every
  later orbit, and the last stopped the next press from re-anchoring, spinning
  the camera by hundreds of pixels. Physical button edges now self-heal these
  flags in pump().
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui  # noqa: E402

GUI_SRC = Path(studio_gui.__file__).read_text(encoding="utf-8")
WS = studio_gui._StudioWorkspace


def _bare_ws():
    ws = object.__new__(WS)
    ws.dpg = types.SimpleNamespace()
    for key, value in (
        ("_splitter_press_pending", False), ("_splitter_drag", None),
        ("_drag_pos", None), ("_press_pos", (10.0, 10.0)),
        ("_pick_pending", True), ("_gizmo_drag", None),
        ("_mouse_left_down", False), ("_mouse_middle_down", False),
        ("_mouse_move_pending", False), ("_mouse_held_pending", False),
        ("_drag_anchor_pending", False), ("_camera_drag_active", False),
        ("_camera_pan_mode", False), ("_physical_left_down", False),
        ("_physical_middle_down", False), ("_canvas_freeze", None),
        ("_capture_view_active", False), ("_preview_focus", None),
        ("_preview_dock_h", 260), ("_wheel_request", 0.0),
    ):
        setattr(ws, key, value)
    return ws


def _camera_ws(pointer=(100.0, 100.0)):
    ws = _bare_ws()
    ws._pointer = lambda: pointer
    ws._preview_at = lambda _x, _y: None
    ws._in_scene = lambda _x, _y: True
    ws._canvas_pixel = lambda _x, _y: None
    ws._gizmo_drag_begin = lambda _pixel: False
    ws._scene_widget_rect = lambda: (0.0, 0.0, 914.0, 434.0)
    ws._yaw, ws._pitch, ws._distance = -0.85, 0.42, 2250.0
    ws._center = studio_gui._CENTER.copy()
    ws._center_home = studio_gui._CENTER.copy()
    ws._scene_dirty = False
    ws._interact_until = 0.0
    ws.state = types.SimpleNamespace(last_action="")
    return ws


def _physical_ws(left: bool, middle: bool = False):
    ws = _bare_ws()
    # Fake DPG constants: 0 = left button, 2 = middle button.
    state = {0: left, 2: middle}
    ws.dpg = types.SimpleNamespace(
        is_mouse_button_down=lambda key: bool(state.get(key, False)),
        mvMouseButton_Left=0,
        mvMouseButton_Middle=2,
    )
    return ws


# ---------------------------------------------------------------------------
# Frozen 2D canvas: only double-click / Esc / the return button dismiss it.
# Camera gestures used to dismiss the still image implicitly; that contract
# was changed on the Tracker overlay fix because a single click on a toggle
# floated over the picture was being read as "leave the enlarged view".
# ---------------------------------------------------------------------------
def test_orbit_gesture_keeps_the_frozen_still_image():
    ws = _camera_ws()
    ws._canvas_freeze = {"source": "tracker_left"}
    ws._preview_focus = "tracker_left"
    calls = []

    def back():
        calls.append("back")
        ws._canvas_freeze = None
        ws._preview_focus = None
        ws._capture_view_active = False

    ws._return_to_3d_scene = back
    ws._on_mouse_down()          # press edge
    ws._pump_drag()              # must NOT leave the frozen view
    assert calls == []
    assert ws._canvas_freeze is not None

    # After an explicit dismissal a fresh press/drag orbits the live 3D view.
    ws._return_to_3d_scene()
    ws._on_mouse_down()
    ws._pump_drag()
    ws._pointer = lambda: (110.0, 100.0)
    ws._on_mouse_move()
    ws._pump_drag()
    assert ws._yaw < -0.85
    assert calls == ["back"]


def test_wheel_in_capture_result_keeps_the_still_image():
    ws = _camera_ws()
    ws._capture_view_active = True
    calls = []

    def back():
        calls.append("back")
        ws._capture_view_active = False
        ws._canvas_freeze = None

    ws._return_to_3d_scene = back
    ws._wheel_request = 1.0
    ws._pump_wheel()
    assert calls == []
    assert ws._capture_view_active is True
    assert ws._distance == pytest.approx(2250.0)  # not zoomed while frozen


def test_ensure_3d_scene_is_a_noop_on_a_live_canvas():
    ws = _camera_ws()
    calls = []
    ws._return_to_3d_scene = lambda: calls.append("back")
    assert ws._ensure_3d_scene() is False
    assert calls == []


def test_wheel_over_preview_thumbnail_does_not_leave_frozen_view():
    ws = _camera_ws()
    ws._capture_view_active = True
    zoomed = []
    ws._return_to_3d_scene = lambda: pytest.fail("must not leave the still image")
    ws._preview_at = lambda _x, _y: "tracker_left"
    ws._zoom_preview = lambda name, delta: zoomed.append((name, delta))
    ws._wheel_request = 1.0
    ws._pump_wheel()
    assert zoomed == [("tracker_left", 1.0)]


def test_drag_over_preview_thumbnail_does_not_leave_frozen_view():
    ws = _camera_ws()
    ws._canvas_freeze = {"source": "scanner_camera"}
    ws._return_to_3d_scene = lambda: pytest.fail("must not leave the still image")
    ws._preview_at = lambda _x, _y: "scanner_camera"
    panned = []
    ws._pan_preview = lambda name, dx, dy: panned.append((name, dx, dy))
    ws._on_mouse_down()
    ws._pump_drag()
    ws._pointer = lambda: (108.0, 104.0)
    ws._on_mouse_move()
    ws._pump_drag()
    assert len(panned) == 1


def test_f8_and_double_click_exit_the_frozen_view():
    ws = _camera_ws()
    ws._canvas_freeze = {"source": "tracker_left"}
    ws._pending_keys = ["reset_view", "reset_view_hit"]
    seen = []
    ws._return_to_3d_scene = lambda: (
        seen.append("back"), setattr(ws, "_canvas_freeze", None)
    )
    ws._on_reset_view = lambda: seen.append("reset")
    ws._focus_at = lambda _x, _y: False
    ws._pump_keys()
    assert seen.count("back") == 1
    assert seen.count("reset") == 2


# ---------------------------------------------------------------------------
# Physical-button reconciliation (DPG can drop a release)
# ---------------------------------------------------------------------------
def test_dropped_release_heals_stale_separator_and_gizmo_grabs():
    ws = _physical_ws(left=False)
    ws._mouse_left_down = True
    ws._splitter_drag = {"name": "tree_splitter"}
    ws._gizmo_drag = {"mode": "translate"}
    ws._drag_pos = (450.0, 325.0)
    ws._drag_anchor_pending = True
    ws._camera_drag_active = True
    ws._camera_pan_mode = True
    ws._mouse_held_pending = True
    ws._reconcile_input_state()
    assert ws._mouse_left_down is False
    assert ws._splitter_drag is None
    assert ws._gizmo_drag is None
    assert ws._drag_pos is None
    assert ws._drag_anchor_pending is False
    assert ws._camera_drag_active is False
    assert ws._camera_pan_mode is False
    # A plain click must still be able to select: these are owned by pick().
    assert ws._press_pos == (10.0, 10.0)
    assert ws._pick_pending is True


def test_physical_press_edge_forces_a_fresh_anchor():
    ws = _physical_ws(left=True)
    ws._physical_left_down = False
    ws._mouse_left_down = True          # stale: a release was lost
    ws._drag_pos = (450.0, 325.0)       # would spin the camera by ~300 px
    ws._gizmo_drag = {"mode": "translate"}
    ws._camera_drag_active = True
    ws._camera_pan_mode = True
    ws._drag_anchor_pending = False
    ws._reconcile_input_state()
    assert ws._drag_pos is None
    assert ws._drag_anchor_pending is True
    assert ws._splitter_press_pending is True
    assert ws._gizmo_drag is None
    assert ws._camera_drag_active is False
    assert ws._camera_pan_mode is False
    assert ws._mouse_left_down is True
    assert ws._physical_left_down is True


def test_still_held_button_keeps_the_active_gesture():
    ws = _physical_ws(left=True)
    ws._physical_left_down = True
    ws._mouse_left_down = True
    ws._splitter_drag = {"name": "tree_splitter"}
    ws._drag_pos = (450.0, 325.0)
    ws._reconcile_input_state()
    assert ws._splitter_drag == {"name": "tree_splitter"}
    assert ws._drag_pos == (450.0, 325.0)
    assert ws._drag_anchor_pending is False


def test_dropped_middle_release_heals_pan_state():
    ws = _physical_ws(left=False, middle=False)
    ws._mouse_middle_down = True
    ws._camera_pan_mode = True
    ws._camera_drag_active = True
    ws._drag_pos = (100.0, 100.0)
    ws._drag_anchor_pending = True
    ws._reconcile_input_state()
    assert ws._mouse_middle_down is False
    assert ws._camera_pan_mode is False
    assert ws._camera_drag_active is False
    assert ws._drag_pos is None
    assert ws._drag_anchor_pending is False


def test_reconcile_is_inert_on_a_bare_test_double():
    ws = _bare_ws()
    ws.dpg = types.SimpleNamespace()  # no is_mouse_button_down at all
    ws._mouse_left_down = True
    ws._splitter_drag = {"name": "tree_splitter"}
    ws._reconcile_input_state()
    assert ws._mouse_left_down is True
    assert ws._splitter_drag == {"name": "tree_splitter"}


def test_pump_reconciles_before_the_separator_and_drag_stages():
    src = GUI_SRC
    start = src.index("# Physical button edges are the authority")
    reconcile = src.index("reconcile()", start)
    splitter = src.index("splitter()", reconcile)
    drag = src.index("self._pump_drag()", splitter)
    assert reconcile < splitter < drag


# ---------------------------------------------------------------------------
# Collapsed dock + hint text
# ---------------------------------------------------------------------------
def test_collapsed_preview_dock_never_swallows_canvas_input():
    ws = _bare_ws()
    ws._preview_dock_h = 0
    ws._preview_tab = "tracker_left"
    ws.view_windows = {"tracker_left": True}
    ws._preview_image_rect = lambda _name: (0.0, 0.0, 1600.0, 900.0)
    assert ws._preview_at(400.0, 300.0) is None


def test_return_to_3d_hint_lists_every_camera_gesture():
    start = GUI_SRC.index("def _return_to_3d_scene")
    body = GUI_SRC[start:start + 900]
    assert "中键拖拽平移" in body
    assert "滚轮缩放" in body
    assert "Shift+左键平移" not in body
