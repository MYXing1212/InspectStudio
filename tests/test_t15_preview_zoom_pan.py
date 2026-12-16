"""T15 GUI fix #3: tracker preview zoom/pan and hit-tested mouse routing.

The interaction state stays in the workspace (never in StudioState, so the
CLI payload is untouched). Pixel math is a pure function; DPG callbacks only
stash state, and pump() routes wheel/drag by cursor position.
"""

from __future__ import annotations

import inspect
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import camera_sim, preview_transform, studio_gui, studio_state  # noqa: E402


def _pattern(w=640, h=400):
    """Deterministic gradient with a bright vertical stripe at x = w//3."""
    yy, xx = np.mgrid[0:h, 0:w]
    image = np.zeros((h, w, 3), dtype=np.uint8)
    image[:, :, 0] = (xx * 255 // max(1, w - 1)).astype(np.uint8)
    image[:, :, 1] = (yy * 255 // max(1, h - 1)).astype(np.uint8)
    image[:, :, 2] = 40
    image[:, w // 3 - 1:w // 3 + 2, :] = 255
    return image


def test_zoom_crop_resize_and_pan_direction():
    source = _pattern(64, 40)
    # Identity is a pass-through and reset returns exactly the original.
    identity = preview_transform.apply_zoom_pan(source, 1.0, 0.0, 0.0)
    assert identity.shape == source.shape
    assert np.array_equal(identity, source)

    zoomed = preview_transform.apply_zoom_pan(source, 2.0, 0.0, 0.0)
    assert zoomed.shape == source.shape
    assert not np.array_equal(zoomed, source)
    # A centred 2x crop shows only the middle half of the gradient.
    assert int(zoomed[0, 0, 0]) > int(source[0, 0, 0])
    assert int(zoomed[0, -1, 0]) < int(source[0, -1, 0])

    right = preview_transform.apply_zoom_pan(source, 2.0, 8.0, 0.0)
    left = preview_transform.apply_zoom_pan(source, 2.0, -8.0, 0.0)
    probe_row = 2
    # Pan right moves the bright stripe to the right of pan-left.
    assert np.argmax(right[probe_row, :, 2]) > np.argmax(left[probe_row, :, 2])
    assert not np.array_equal(right, left)

    up = preview_transform.apply_zoom_pan(source, 2.0, 0.0, -8.0)
    down = preview_transform.apply_zoom_pan(source, 2.0, 0.0, 8.0)
    assert not np.array_equal(up, down)


def test_zoom_out_fits_and_pan_is_clamped_to_canvas():
    source = _pattern(64, 40)
    shrunk = preview_transform.apply_zoom_pan(source, 0.5, 0.0, 0.0)
    assert shrunk.shape == source.shape
    # The exposed border is filled with black, not garbage.
    assert int(shrunk[0, 0, 0]) == 0 and int(shrunk[0, 0, 1]) == 0

    for zoom in (0.5, 1.0, 2.0, 8.0):
        px, py = preview_transform.clamp_preview_pan(zoom, 1e6, -1e6, 640, 400)
        assert abs(px) <= abs(zoom - 1.0) * 640 / 2.0 + 1e-6
        assert abs(py) <= abs(zoom - 1.0) * 400 / 2.0 + 1e-6
        # A clamped pan still produces a full-size canvas.
        assert preview_transform.apply_zoom_pan(source, zoom, px, py).shape == source.shape

    assert preview_transform.is_default_transform(1.0, 0.0, 0.0)
    assert not preview_transform.is_default_transform(2.0, 0.0, 0.0)


class _RecordingDpg:
    """Records widget callbacks exactly as DPG stores (callback, user_data)."""

    def __init__(self):
        self.values = {}
        self.callbacks = {}
        self.positions = {}
        self.mouse = (200.0, 100.0)

    def set_value(self, tag, value):
        self.values[tag] = value

    def get_value(self, tag):
        return self.values.get(tag)

    def get_mouse_pos(self, local=False):
        return self.mouse

    def set_item_pos(self, tag, pos):
        self.positions[tag] = pos

    def configure_item(self, *_a, **_k):
        pass

    @contextmanager
    def window(self, **_kwargs):
        yield

    @contextmanager
    def child_window(self, **_kwargs):
        yield

    @contextmanager
    def group(self, **_kwargs):
        yield

    def add_text(self, *_a, **_k):
        pass

    def add_image(self, *_a, **_k):
        pass

    def add_combo(self, *_a, **kwargs):
        self.callbacks[kwargs["tag"]] = (kwargs.get("callback"), kwargs.get("user_data"))

    def add_button(self, *_a, **kwargs):
        self.callbacks[kwargs["tag"]] = (kwargs.get("callback"), kwargs.get("user_data"))

    def add_checkbox(self, *_a, **kwargs):
        self.callbacks[kwargs["tag"]] = (kwargs.get("callback"), kwargs.get("user_data"))


def _workspace():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _RecordingDpg()
    ws.state = studio_state.StudioState()
    ws.payload = {}
    ws.view_windows = {}
    ws.frames = {}
    ws.detections = {}
    ws._previews_dirty = False
    ws._scene_dirty = False
    ws._replans = 0
    ws._yaw, ws._pitch, ws._distance = -0.85, 0.42, 1650.0
    ws._drag_pos = None
    ws._drag_mouse = None
    ws._wheel_request = 0.0
    ws._preview_transform = {
        name: {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
        for name in studio_state.VIEW_NAMES
    }
    return ws


def _invoke_dpg(callback, user_data, app_data=None):
    """Mirrors dearpygui.run_callbacks: pass one arg per signature parameter."""
    params = len(inspect.signature(callback).parameters)
    args = ("sender", app_data, user_data, None)[:params]
    callback(*args)


def test_preview_reset_and_mode_callbacks_carry_explicit_user_data():
    ws = _workspace()
    ws._build_preview_windows()
    callbacks = ws.dpg.callbacks

    ws._preview_transform["tracker_left"] = {"zoom": 4.0, "pan_x": 30.0, "pan_y": -20.0}
    ws._previews_dirty = False
    cb, ud = callbacks["reset_tracker_left"]
    _invoke_dpg(cb, ud)
    assert ws._preview_transform["tracker_left"] == {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
    assert ws._previews_dirty is True

    # The mode combo must resolve the right view even when DPG supplies None
    # as app_data -- the old default-argument lambda was overwritten by it.
    cb, ud = callbacks["mode_tracker_right"]
    _invoke_dpg(cb, ud, "depth")
    assert ws.state.view_modes["tracker_right"] == "depth"
    assert ws.state.view_modes["tracker_left"] == "rgb"


def test_wheel_routes_to_preview_scene_or_nowhere_by_cursor():
    ws = _workspace()
    ws.view_windows = {name: True for name in studio_state.VIEW_NAMES}
    ws.render_scene = lambda **_: None
    ws.refresh_previews = lambda: None
    ws._playing = False

    # Over the left tracker preview: zoom that view, leave the 3D distance alone.
    ws.dpg.mouse = (1800.0, 100.0)
    ws._on_scene_wheel(None, 1.0, None)
    assert ws._distance == 1650.0, "the wheel callback must only stash the delta"
    ws.pump()
    assert ws._preview_transform["tracker_left"]["zoom"] == pytest.approx(1.1)
    assert ws._preview_transform["tracker_right"]["zoom"] == 1.0
    assert ws._distance == 1650.0
    assert ws._previews_dirty is False  # pump consumed the queued repaint

    # Over the 3D scene: normal orbit zoom, preview state untouched.  The
    # camera safety envelope added in T45/T47 clamps the near distance at
    # _MIN_ORBIT_DISTANCE_MM, so a notch from 1650 lands on 1600 rather than
    # the old unbounded 1570.
    ws.dpg.mouse = (400.0, 300.0)
    ws._on_scene_wheel(None, 1.0, None)
    ws.pump()
    assert ws._distance == pytest.approx(studio_gui._MIN_ORBIT_DISTANCE_MM)
    assert ws._distance == pytest.approx(1600.0)
    assert ws._preview_transform["tracker_left"]["zoom"] == pytest.approx(1.1)

    # Over the teach sliders: neither camera nor preview reacts.
    before = (ws._distance, dict(ws._preview_transform["tracker_left"]))
    ws.dpg.mouse = (1300.0, 300.0)
    ws._on_scene_wheel(None, 1.0, None)
    ws.pump()
    assert ws._distance == before[0]
    assert ws._preview_transform["tracker_left"] == before[1]


def test_drag_pans_preview_and_never_orbits_from_slider_area():
    ws = _workspace()
    # Panning only has slack once zoomed in; at zoom==1 it is correctly clamped
    # to zero. A real operator zooms first, then drags to pan.
    ws._preview_transform["tracker_left"] = {"zoom": 2.0, "pan_x": 0.0, "pan_y": 0.0}
    ws._on_scene_drag(None, None, None)
    ws.dpg.mouse = (1800.0, 100.0)
    ws._pump_drag()  # anchor only
    ws._on_scene_drag(None, None, None)
    ws.dpg.mouse = (1825.0, 112.0)
    ws._pump_drag()
    # Screen deltas are converted to preview-image pixels, so the content moves
    # exactly as far as the cursor: the raw 220 px control width used to make a
    # 25 px drag move the image only ~18 px (0.74x, felt like lag).
    scale = ws._preview_screen_scale()
    assert ws._preview_transform["tracker_left"]["pan_x"] == pytest.approx(25.0 * scale)
    assert ws._preview_transform["tracker_left"]["pan_y"] == pytest.approx(12.0 * scale)
    assert ws._yaw == -0.85 and ws._pitch == 0.42

    # A drag in the teach-pendant region must not change yaw/pitch at all.
    ws._drag_pos = None
    ws._on_scene_drag(None, None, None)
    ws.dpg.mouse = (1300.0, 300.0)
    ws._pump_drag()
    ws._on_scene_drag(None, None, None)
    ws.dpg.mouse = (1400.0, 350.0)
    ws._pump_drag()
    assert ws._yaw == -0.85 and ws._pitch == 0.42


def test_paint_preview_applies_transform_and_reports_zoom():
    ws = _workspace()
    yy, xx = np.mgrid[0:400, 0:640]
    rgb = np.zeros((400, 640, 3), dtype=np.uint8)
    rgb[:, :, 0] = (xx * 255 // 639).astype(np.uint8)
    rgb[:, :, 1] = (yy * 255 // 399).astype(np.uint8)
    rgb[:, :, 2] = 128
    ws.frames["tracker_left"] = camera_sim.ViewFrame(rgb)
    ws._paint_preview("tracker_left")
    original = ws.dpg.values["tex_tracker_left"].copy()
    assert ws.dpg.values["hud_tracker_left"].startswith("模式 彩色 | 同步帧 1")

    ws._preview_transform["tracker_left"] = {"zoom": 2.0, "pan_x": 0.0, "pan_y": 0.0}
    ws._paint_preview("tracker_left")
    assert not np.array_equal(ws.dpg.values["tex_tracker_left"], original)
    assert "缩放 2.0x" in ws.dpg.values["hud_tracker_left"]

    ws._reset_preview("tracker_left")
    ws._paint_preview("tracker_left")
    assert np.array_equal(ws.dpg.values["tex_tracker_left"], original)
    assert ws.dpg.values["hud_tracker_left"].startswith("模式 彩色 | 同步帧 1")
