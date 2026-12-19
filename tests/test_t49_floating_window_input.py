"""T49: moving a floating window must not orbit the 3D camera.

The console and help windows are deliberately anchored over the canvas. The
global scene handlers are viewport-wide, so a title-bar drag delivered a
pointer position that was still inside the image widget's rectangle; the old
coordinate-only ``_in_scene`` test accepted it as an orbit and the camera
rotated underneath the moving window.

The guard must cover the whole gesture: the pointer can leave the window while
it is being moved, so checking the release position alone is not enough.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui  # noqa: E402


class _DpgStub:
    """Rectangles for the floating windows, in viewport mouse coordinates."""

    def __init__(self, windows):
        self.windows = windows

    def does_item_exist(self, tag):
        return tag in self.windows

    def is_item_visible(self, tag):
        return True

    def get_item_pos(self, tag):
        return self.windows[tag][0]

    def get_item_rect_size(self, tag):
        lo, hi = self.windows[tag]
        return (hi[0] - lo[0], hi[1] - lo[1])


def _workspace(pointer=(100.0, 100.0)):
    ws = object.__new__(studio_gui._StudioWorkspace)
    # Console sits over the lower-left of the canvas; help over the middle.
    ws.dpg = _DpgStub(
        {
            "console_window": ((20.0, 380.0), (700.0, 680.0)),
            "help_window": ((160.0, 120.0), (920.0, 680.0)),
            # Detached sensor-preview window: draggable by its title bar.
            "preview_popout": ((300.0, 60.0), (740.0, 340.0)),
        }
    )
    ws._pointer = lambda: pointer
    ws._scene_widget_rect = lambda: (0.0, 0.0, 1000.0, 600.0)
    ws._preview_at = lambda _x, _y: None
    ws._ensure_3d_scene = lambda: False
    ws._mark_interacting = lambda: None
    ws._canvas_pixel = lambda _x, _y: None
    ws._gizmo_drag_begin = lambda _pixel: False
    ws._yaw, ws._pitch = -0.85, 0.42
    ws._center = studio_gui._CENTER.copy()
    ws._center_home = studio_gui._CENTER.copy()
    ws._scene_dirty = False
    ws._interact_until = 0.0
    ws._splitter_drag = None
    ws._gizmo_drag = None
    ws._drag_pos = None
    ws._press_pos = None
    ws._mouse_left_down = True
    ws._mouse_middle_down = False
    ws._mouse_move_pending = False
    ws._mouse_held_pending = False
    ws._drag_anchor_pending = True
    ws._ui_gesture = False
    ws._drag_mouse = ("drag",)
    ws.state = types.SimpleNamespace(last_action="")
    return ws


def _pump_move(ws, pointer):
    ws._pointer = lambda: pointer
    ws._drag_mouse = ("drag",)
    ws._drag_anchor_pending = False
    ws._pump_drag()


@pytest.mark.parametrize(
    ("pointer", "covered"),
    [
        ((200.0, 150.0), True),   # help window
        ((400.0, 400.0), True),   # both windows
        ((950.0, 300.0), False),  # canvas, right of the help window
    ],
)
def test_canvas_point_covered_by_floating_window_is_not_scene(pointer, covered):
    ws = _workspace(pointer)
    # Every point is inside the 3D image rect; only the covered ones are
    # rejected as scene input.
    assert ws._in_scene(*pointer) is (not covered)


def test_drag_started_on_floating_window_never_orbits_after_entering_canvas():
    ws = _workspace((200.0, 150.0))  # inside help window and canvas
    ws._pump_drag()  # press edge: claimed by the floating window
    assert ws._ui_gesture is True

    # Move into uncovered canvas while still holding the button.
    _pump_move(ws, (950.0, 300.0))
    assert ws._ui_gesture is True
    assert ws._yaw == pytest.approx(-0.85)
    assert ws._pitch == pytest.approx(0.42)
    assert ws._scene_dirty is False


def test_normal_canvas_drag_still_orbits():
    ws = _workspace((950.0, 300.0))  # canvas, outside both windows
    ws._pump_drag()
    assert ws._ui_gesture is False
    assert ws._camera_drag_active is True

    _pump_move(ws, (990.0, 300.0))
    assert ws._yaw != pytest.approx(-0.85)
    assert ws._scene_dirty is True


def test_drag_started_on_the_detached_preview_window_never_orbits():
    """Moving the 2x2 preview popup must not rotate the 3D view underneath."""
    assert "preview_popout" in studio_gui._FLOATING_VIEW_TAGS
    ws = _workspace((400.0, 100.0))  # inside the popup title bar and the canvas
    assert ws._floating_view_at(400.0, 100.0) is True
    ws._pump_drag()
    assert ws._ui_gesture is True

    # Continue the window drag over the uncovered canvas; the camera must stay.
    _pump_move(ws, (950.0, 300.0))
    assert ws._ui_gesture is True
    assert ws._yaw == pytest.approx(-0.85)
    assert ws._pitch == pytest.approx(0.42)
    assert ws._scene_dirty is False


def test_release_ends_ui_gesture():
    ws = _workspace((200.0, 150.0))
    ws._pump_drag()
    ws._on_mouse_release()
    assert ws._ui_gesture is False
