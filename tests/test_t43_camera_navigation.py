"""T43: 3D camera navigation -- responsive orbit, pan and zoom.

Regression for "旋转/平移/缩放无响应". Two independent causes were fixed:

* DPG 2.3.1 fires ``mouse_drag_handler`` only after ImGui's 10 px threshold,
  and the old pump treated the *first* drag callback as an anchor-only frame.
  A short probe drag therefore delivered one callback and never moved the
  camera. The press edge now anchors immediately and every move/held frame
  feeds pump(), so even a 2 px delta is applied.
* The 3D canvas had no pan at all. Middle drag and Shift+left drag now move
  the orbit target, with F8 restoring it.

The hit test also gained a small margin and a ``get_item_pos``-chain fallback,
because the old geometry fallback was ~138 px off the visible picture.
"""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui  # noqa: E402

GUI_SRC = Path(studio_gui.__file__).read_text(encoding="utf-8")


def _bare_ws():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = types.SimpleNamespace()
    ws._splitter_press_pending = False
    ws._splitter_drag = None
    ws._drag_pos = None
    ws._press_pos = None
    ws._pick_pending = False
    ws._gizmo_drag = None
    ws._mouse_left_down = False
    ws._mouse_middle_down = False
    ws._mouse_move_pending = False
    ws._mouse_held_pending = False
    ws._drag_anchor_pending = False
    ws._camera_drag_active = False
    ws._camera_pan_mode = False
    return ws


def _camera_ws(pointer=(100.0, 100.0), *, shift=False, rect=(0.0, 0.0, 914.0, 434.0)):
    ws = _bare_ws()
    ws._pointer = lambda: pointer
    ws._preview_at = lambda _x, _y: None
    ws._in_scene = lambda _x, _y: True
    ws._canvas_pixel = lambda _x, _y: None
    ws._gizmo_drag_begin = lambda _pixel: False
    ws._scene_widget_rect = lambda: rect
    ws._yaw, ws._pitch, ws._distance = -0.85, 0.42, 2250.0
    ws._center = studio_gui._CENTER.copy()
    ws._center_home = studio_gui._CENTER.copy()
    ws._scene_dirty = False
    ws._interact_until = 0.0
    ws.state = types.SimpleNamespace(last_action="")
    ws.dpg = types.SimpleNamespace(
        is_key_down=(lambda _key: shift) if shift else None,
    )
    return ws


# ---------------------------------------------------------------------------
# Press edge + queued move/held frames
# ---------------------------------------------------------------------------
def test_press_edge_only_anchors_once_even_though_dpg_repeats_down():
    ws = _bare_ws()
    ws._on_mouse_down()
    assert ws._mouse_left_down is True
    assert ws._splitter_press_pending is True
    assert ws._drag_anchor_pending is True

    # DPG fires mouse_down again on every held frame. It must not restart the
    # separator grab or re-anchor the camera halfway through a gesture.
    ws._splitter_press_pending = False
    ws._drag_anchor_pending = False
    ws._mouse_held_pending = False
    ws._on_mouse_down()
    assert ws._splitter_press_pending is False
    assert ws._drag_anchor_pending is False
    assert ws._mouse_held_pending is True


def test_move_and_press_callbacks_never_query_dpg():
    ws = _bare_ws()

    def forbidden(*_a, **_k):
        raise AssertionError("a mouse callback must only queue state")

    ws.dpg = types.SimpleNamespace(get_mouse_pos=forbidden)
    ws._on_mouse_move()
    assert ws._mouse_move_pending is True
    ws._on_mouse_down()
    assert ws._drag_anchor_pending is True


def test_middle_press_starts_pan_without_pick_or_separator_grab():
    ws = _bare_ws()
    ws._splitter_press_pending = True
    ws._on_middle_down()
    assert ws._mouse_middle_down is True
    assert ws._camera_pan_mode is True
    assert ws._drag_anchor_pending is True
    assert ws._splitter_press_pending is False

    ws._on_middle_release()
    assert ws._mouse_middle_down is False
    assert ws._camera_pan_mode is False
    assert ws._camera_drag_active is False
    assert ws._drag_pos is None
    assert ws._pick_pending is False  # a pan must never become a click


def test_left_release_clears_all_navigation_flags():
    ws = _bare_ws()
    ws._mouse_left_down = True
    ws._mouse_held_pending = True
    ws._mouse_move_pending = True
    ws._drag_anchor_pending = True
    ws._camera_drag_active = True
    ws._camera_pan_mode = True
    ws._on_mouse_release()
    for name in ("_mouse_left_down", "_mouse_held_pending", "_mouse_move_pending",
                 "_drag_anchor_pending", "_camera_drag_active", "_camera_pan_mode"):
        assert getattr(ws, name) is False
    assert ws._pick_pending is True  # a plain press+release is still a pick


# ---------------------------------------------------------------------------
# A short gesture actually rotates the camera
# ---------------------------------------------------------------------------
def test_held_frame_request_rotates_without_any_drag_callback():
    ws = _camera_ws()
    ws._mouse_left_down = True
    ws._drag_anchor_pending = True
    ws._pump_drag()  # press edge: anchor only
    assert ws._yaw == -0.85

    ws._pointer = lambda: (103.0, 101.0)
    ws._mouse_held_pending = True
    ws._pump_drag()
    assert ws._yaw == pytest.approx(-0.85 - 3 * 0.006)
    assert ws._pitch == pytest.approx(0.42 + 1 * 0.006)
    assert ws._scene_dirty is True


def test_move_frame_request_rotates_without_any_drag_callback():
    ws = _camera_ws()
    ws._mouse_left_down = True
    ws._drag_anchor_pending = True
    ws._pump_drag()

    ws._pointer = lambda: (102.0, 100.0)
    ws._mouse_move_pending = True
    ws._pump_drag()
    assert ws._yaw == pytest.approx(-0.85 - 2 * 0.006)


def test_drag_total_below_the_old_10px_threshold_still_orbits():
    ws = _camera_ws()
    ws._mouse_left_down = True
    ws._drag_anchor_pending = True
    ws._pump_drag()
    # 4 frames x 2 px = 8 px, below ImGui's old 10 px gate.
    for step in range(1, 5):
        ws._pointer = lambda s=step: (100.0 + 2.0 * s, 100.0)
        ws._mouse_move_pending = True
        ws._pump_drag()
    assert ws._yaw == pytest.approx(-0.85 - 8 * 0.006)
    assert ws._scene_dirty is True


def test_zero_delta_does_not_repaint_or_rearm_the_fast_tier():
    ws = _camera_ws()
    ws._mouse_left_down = True
    ws._drag_anchor_pending = True
    ws._pump_drag()
    ws._scene_dirty = False
    ws._mouse_held_pending = True
    ws._pump_drag()
    assert ws._yaw == -0.85
    assert ws._scene_dirty is False


def test_gesture_started_in_canvas_keeps_orbiting_past_the_frame():
    ws = _camera_ws()
    ws._mouse_left_down = True
    ws._drag_anchor_pending = True
    ws._pump_drag()
    ws._camera_drag_active = True
    ws._in_scene = lambda _x, _y: False  # pointer strayed off the picture
    ws._pointer = lambda: (110.0, 100.0)
    ws._mouse_move_pending = True
    ws._pump_drag()
    assert ws._yaw == pytest.approx(-0.85 - 10 * 0.006)


# ---------------------------------------------------------------------------
# Pan (middle / Shift+left) instead of orbit
# ---------------------------------------------------------------------------
def test_shift_detection_is_safe_and_optional():
    checker = _camera_ws()
    assert checker._shift_down() is False  # no is_key_down binding

    pressed = _camera_ws(shift=True)
    pressed.dpg.mvKey_ModShift = 16
    assert pressed._shift_down() is True

    broken = _camera_ws()
    broken.dpg.is_key_down = lambda _k: (_ for _ in ()).throw(RuntimeError("bad"))
    broken.dpg.mvKey_LShift = 16
    assert broken._shift_down() is False


def test_pan_mode_moves_the_center_and_leaves_the_angles_alone():
    ws = _camera_ws()
    ws._mouse_left_down = True
    ws._drag_anchor_pending = True
    ws._pump_drag()
    ws._camera_pan_mode = True
    ws._pointer = lambda: (120.0, 110.0)
    ws._mouse_move_pending = True
    ws._pump_drag()
    assert ws._yaw == -0.85 and ws._pitch == 0.42
    assert not np.allclose(ws._center, studio_gui._CENTER)
    assert ws._scene_dirty is True


def test_pan_camera_is_one_to_one_and_bounded():
    ws = _camera_ws()
    ws._pan_camera(10.0, 0.0)
    first = ws._center.copy()
    assert float(np.linalg.norm(first - studio_gui._CENTER)) > 1.0
    assert ws._scene_dirty is True
    # A very long drag cannot lose the workcell.
    for _ in range(200):
        ws._pan_camera(10000.0, 0.0)
    offset = float(np.linalg.norm(ws._center - ws._center_home))
    assert offset <= studio_gui._PAN_LIMIT_MM + 1e-6


def test_reset_view_restores_a_panned_center_and_the_iso_preset():
    ws = _camera_ws()
    ws._pan_camera(60.0, 30.0)
    assert not np.allclose(ws._center, ws._center_home)
    ws._on_reset_view()
    assert np.allclose(ws._center, ws._center_home)
    assert (ws._yaw, ws._pitch, ws._distance) == (studio_gui._ISO_YAW, 0.42, 2250.0)
    assert ws._yaw == pytest.approx(math.pi - 0.85)


# ---------------------------------------------------------------------------
# Hit test: exact DPG rect, pos-chain fallback, edge margin
# ---------------------------------------------------------------------------
def test_scene_widget_rect_prefers_dpg_then_pos_chain():
    ws = _bare_ws()
    ws.dpg = types.SimpleNamespace(
        get_item_rect_min=lambda tag: [66.0, 184.0],
        get_item_rect_size=lambda tag: [657.0, 160.0],
        get_item_pos=lambda tag: [0.0, 0.0],
    )
    assert ws._scene_widget_rect() == (66.0, 184.0, 657.0, 160.0)

    # rect_min raises for child windows on DPG 2.3.1: the parent pos chain
    # must reproduce the same viewport coordinates (not geo.scene_rect()).
    def raise_key(_tag):
        raise KeyError("rect_min")

    ws.dpg = types.SimpleNamespace(
        get_item_rect_min=raise_key,
        get_item_rect_size=lambda tag: [657.0, 160.0],
        get_item_pos=lambda tag: {"studio_main": [0.0, 34.0],
                                  "scene_panel": [66.0, 94.0],
                                  "scene_image": [0.0, 56.0]}[tag],
    )
    assert ws._scene_widget_rect() == (66.0, 184.0, 657.0, 160.0)

    ws.dpg = types.SimpleNamespace()
    assert ws._scene_widget_rect() is None


def test_in_scene_has_a_small_margin_around_the_picture():
    ws = _camera_ws()
    ws._scene_widget_rect = lambda: (100.0, 100.0, 200.0, 100.0)
    # use the real method, not the _camera_ws stub
    ws._in_scene = types.MethodType(
        studio_gui._StudioWorkspace._in_scene, ws
    )
    assert ws._in_scene(94.0, 150.0) is True   # 6 px outside, within margin
    assert ws._in_scene(80.0, 150.0) is False  # 20 px outside
    assert ws._in_scene(150.0, 150.0) is True


# ---------------------------------------------------------------------------
# Wiring (live DPG tree is not available in a bare unit test)
# ---------------------------------------------------------------------------
def test_drag_handler_uses_zero_threshold_and_move_handler_is_registered():
    registry = GUI_SRC.split('with dpg.handler_registry(tag="studio_scene_handlers"):', 1)[1]
    registry = registry.split("# Popup at viewport scope", 1)[0]
    assert "threshold=0.0" in registry
    assert "add_mouse_move_handler" in registry
    assert "_on_mouse_move" in registry
    assert "mvMouseButton_Middle" in registry
    assert "_on_middle_down" in registry and "_on_middle_release" in registry


def test_canvas_hint_documents_all_three_navigation_verbs():
    assert "左键旋转" in GUI_SRC
    assert "中键拖拽平移" in GUI_SRC
    assert "滚轮缩放" in GUI_SRC
    # A held modifier must never flip a left drag into a pan (or make zoom
    # disappear); pan is owned by the middle button only.
    assert "Shift+左键平移" not in GUI_SRC


def test_pump_drag_still_yields_to_a_separator_grab():
    ws = _bare_ws()
    ws._splitter_drag = {"name": "tree_splitter"}
    ws._drag_mouse = ("drag",)
    ws._pointer = lambda: pytest.fail("a separator drag must not read the pointer")
    ws._pump_drag()
    assert ws._drag_mouse is None
