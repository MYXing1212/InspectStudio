"""T45: camera gestures stay usable while a modifier key is held.

Found with a real-DPG probe after the T44 fix ("按 shift 键后，缩放平移旋转都
用不了了"). Three separate causes made every camera gesture look dead:

* ``_pump_drag`` used ``_shift_down()`` to flip a LEFT drag from orbit into
  pan. Holding Shift (typing, multi-select, a stuck key state) therefore made
  rotation disappear; the operator had no way to know the drag had become a
  pan. Pan is now owned by the middle button only.
* ``_reconcile_input_state`` treated "left button is up" as a dropped
  left-release and cleared ``_drag_pos`` / ``_camera_pan_mode`` /
  ``_drag_anchor_pending`` every frame. A middle-drag pan legally owns those
  flags, so it never advanced past its anchor frame: pan was completely dead.
* Windows delivers Shift+wheel as ``WM_MOUSEHWHEEL``; DPG 2.3.1's wheel
  handler only reports the vertical axis. Zoom silently died while Shift was
  held. The viewport hook now queues horizontal wheel notches for pump().
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import file_drop, studio_gui  # noqa: E402

GUI_SRC = Path(studio_gui.__file__).read_text(encoding="utf-8")
DROP_SRC = Path(file_drop.__file__).read_text(encoding="utf-8")
WS = studio_gui._StudioWorkspace


def _live_ws(pointer=(100.0, 100.0), *, left=False, middle=False, shift=False):
    """A bare workspace with the state the camera / reconcile stages read."""
    ws = object.__new__(WS)
    buttons = {0: left, 2: middle}
    ws.dpg = types.SimpleNamespace(
        is_mouse_button_down=lambda key: bool(buttons.get(key, False)),
        mvMouseButton_Left=0,
        mvMouseButton_Middle=2,
        is_key_down=(lambda _key: shift) if shift else None,
        mvKey_ModShift=16,
        mvKey_LShift=528,
        mvKey_RShift=532,
    )
    for key, value in (
        ("_splitter_press_pending", False), ("_splitter_drag", None),
        ("_drag_pos", None), ("_press_pos", None), ("_pick_pending", False),
        ("_gizmo_drag", None), ("_mouse_left_down", False),
        ("_mouse_middle_down", False), ("_mouse_move_pending", False),
        ("_mouse_held_pending", False), ("_drag_anchor_pending", False),
        ("_camera_drag_active", False), ("_camera_pan_mode", False),
        ("_drag_mouse", None), ("_wheel_request", 0.0),
        ("_canvas_freeze", None), ("_capture_view_active", False),
        ("_preview_focus", None), ("_physical_left_down", left),
        ("_physical_middle_down", middle), ("_scene_dirty", False),
        ("_interact_until", 0.0),
    ):
        setattr(ws, key, value)
    pos = [pointer]

    def _pointer():
        return tuple(pos[0])

    ws._pointer = _pointer
    ws.set_pointer = lambda p: pos.__setitem__(0, p)
    ws._preview_at = lambda _x, _y: None
    ws._in_scene = lambda _x, _y: True
    ws._canvas_pixel = lambda _x, _y: None
    ws._gizmo_drag_begin = lambda _pixel: False
    ws._scene_widget_rect = lambda: (0.0, 0.0, 914.0, 434.0)
    ws._yaw, ws._pitch, ws._distance = -0.85, 0.42, 2250.0
    ws._center = studio_gui._CENTER.copy()
    ws._center_home = studio_gui._CENTER.copy()
    ws.state = types.SimpleNamespace(last_action="")
    return ws


# ---------------------------------------------------------------------------
# A held modifier must not change what the left button / wheel do
# ---------------------------------------------------------------------------
def test_shift_held_does_not_turn_a_left_drag_into_a_pan():
    ws = _live_ws(shift=True, left=True)
    assert ws._shift_down() is True  # the modifier really is held
    ws._on_mouse_down()
    ws._pump_drag()                       # anchor frame
    ws.set_pointer((130.0, 115.0))
    ws._mouse_move_pending = True
    ws._pump_drag()                       # move frame
    assert ws._camera_pan_mode is False
    assert ws._yaw != -0.85                # rotated, not panned
    assert np.allclose(ws._center, studio_gui._CENTER)


def test_shift_held_does_not_disable_wheel_zoom():
    ws = _live_ws(shift=True)
    ws._wheel_request = -1.0
    ws._pump_wheel()
    assert ws._distance == 2330.0
    assert ws._scene_dirty is True


def test_pump_drag_source_never_routes_by_shift():
    start = GUI_SRC.index("def _pump_drag")
    body = GUI_SRC[start:start + 3200]
    assert "_shift_down()" not in body
    assert "_mouse_middle_down" in body


def test_hint_no_longer_advertises_shift_pan():
    assert "中键拖拽平移" in GUI_SRC
    assert "Shift+左键平移" not in GUI_SRC


# ---------------------------------------------------------------------------
# Middle-drag pan survives the physical-button reconciliation every frame
# ---------------------------------------------------------------------------
def test_reconcile_leaves_a_live_middle_gesture_alone_while_left_is_up():
    ws = _live_ws(left=False, middle=True)
    ws._on_middle_down()
    ws._drag_pos = (100.0, 100.0)
    ws._camera_pan_mode = True
    ws._drag_anchor_pending = False
    ws._reconcile_input_state()
    assert ws._drag_pos == (100.0, 100.0)
    assert ws._camera_pan_mode is True
    assert ws._drag_anchor_pending is False
    assert ws._mouse_middle_down is True


def test_reconcile_still_heals_a_dropped_left_release_without_middle():
    ws = _live_ws(left=False, middle=False)
    ws._mouse_left_down = True
    ws._splitter_drag = {"name": "tree_splitter"}
    ws._drag_pos = (450.0, 325.0)
    ws._camera_pan_mode = True
    ws._reconcile_input_state()
    assert ws._mouse_left_down is False
    assert ws._splitter_drag is None
    assert ws._drag_pos is None
    assert ws._camera_pan_mode is False


def test_middle_drag_pans_with_reconciliation_running_each_frame():
    ws = _live_ws(left=False, middle=True)
    start_center = ws._center.copy()
    ws._on_middle_down()

    # Frame 1: anchor. Reconcile must not wipe the middle gesture.
    ws._reconcile_input_state()
    ws._pump_drag()
    assert ws._camera_pan_mode is True
    assert ws._drag_pos == (100.0, 100.0)

    # Frame 2: pointer moves; the pan must actually advance.
    ws.set_pointer((130.0, 115.0))
    ws._mouse_move_pending = True
    ws._reconcile_input_state()
    ws._pump_drag()
    assert ws._yaw == -0.85 and ws._pitch == 0.42
    assert float(np.linalg.norm(np.asarray(ws._center) - start_center)) > 1.0
    assert ws._scene_dirty is True


def test_pan_camera_arms_the_interactive_render_tier():
    ws = _live_ws()
    ws._pan_camera(10.0, 0.0)
    assert ws._interact_until > 0.0


# ---------------------------------------------------------------------------
# Shift+wheel (WM_MOUSEHWHEEL) still zooms
# ---------------------------------------------------------------------------
def test_horizontal_wheel_notches_are_signed_and_normalised():
    assert file_drop.horizontal_wheel_notches(0x00780000) == 1.0   # +120
    assert file_drop.horizontal_wheel_notches(0xFF880000) == -1.0  # -120
    assert file_drop.horizontal_wheel_notches(0) == 0.0
    assert file_drop.horizontal_wheel_notches(0x01680000) == 3.0   # +360


def test_horizontal_wheel_callback_queues_zoom_steps():
    ws = _live_ws()
    ws._on_horizontal_wheel(1.0)
    assert ws._wheel_request == 1.0
    ws._on_horizontal_wheel(-0.5)
    assert ws._wheel_request == 0.5
    ws._on_horizontal_wheel(None)
    assert ws._wheel_request == 0.5


def test_queued_horizontal_wheel_uses_the_normal_zoom_path():
    ws = _live_ws()
    ws._on_horizontal_wheel(-1.0)
    ws._pump_wheel()
    assert ws._distance == 2330.0


def test_horizontal_wheel_is_wired_to_the_viewport_hook():
    assert "wheel_callback=self._on_horizontal_wheel" in GUI_SRC
    assert "WM_MOUSEHWHEEL = 0x020E" in DROP_SRC
    assert "horizontal_wheel_notches(wparam)" in DROP_SRC
    assert "self._wheel_callback(notch)" in DROP_SRC
    # The hook must forward the message so DPG keeps its own scrolling and no
    # duplicate zoom step is produced by the vertical wheel handler.
    assert "no double zoom" in DROP_SRC
