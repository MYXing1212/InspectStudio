"""T37: the cost of one canvas paint.

The reported symptom was "orbiting the scene is very laggy". Measured on the
reference cell (1440x900 canvas, full workcell), one paint cost ~63 ms and so
capped the loop at ~16 fps. Three of those costs were pure CPU waste and are
pinned here:

* ``draw_handles`` composited a *full-frame* RGBA overlay twice per paint
  (18.8 ms) although the manipulator covers a few hundred pixels;
* ``_texture_data`` allocated 20 MB of fresh float32 every frame (14.8 ms);
* the canvas was always uploaded at full size, which DearPyGui 2.3 can only
  accept as float RGBA -- 12.7 ms of memcpy -- even while the camera was
  moving and the picture would be repainted 33 ms later anyway.

These tests assert the contracts, not the timings: a slow machine must not
fail them, but a regression back to whole-frame work must.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui, studio_state, tool_gizmo  # noqa: E402

WIDTH, HEIGHT = studio_gui._SCENE_W, studio_gui._SCENE_H
FOV_DEG = studio_gui._SCENE_FOV_DEG


def _camera(width: int = WIDTH, height: int = HEIGHT) -> tool_gizmo.GizmoCamera:
    return tool_gizmo.GizmoCamera.from_eye(
        (1200.0, -1300.0, 1050.0),
        (300.0, -250.0, 500.0),
        (0.0, 0.0, 1.0),
        FOV_DEG,
        width,
        height,
    )


def _frame(origin=(600.0, -450.0, 700.0)) -> np.ndarray:
    frame = np.eye(4)
    frame[:3, 3] = origin
    return frame


def _buffer(fill: int = 32) -> np.ndarray:
    return np.full((HEIGHT, WIDTH, 3), fill, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Gizmo compositing works on the projected box only
# ---------------------------------------------------------------------------
def test_compositing_touches_only_the_gizmos_projected_box(monkeypatch):
    """The overlay passed to ``alpha_composite`` must be a crop, not the frame.

    A full-frame overlay was the single largest CPU cost of a paint after the
    GPU read-back. What matters is that the *crop* stays small even though the
    call signature did not change.
    """
    from PIL import Image as pil_image

    sizes = []
    real = pil_image.alpha_composite

    def spy(first, second):
        sizes.append(second.size)
        return real(first, second)

    monkeypatch.setattr(pil_image, "alpha_composite", spy)
    camera = _camera()
    handles = tool_gizmo.build_handles(_frame(), "translate")
    drawn = tool_gizmo.draw_handles(
        _buffer(), camera, handles, _frame()[:3, 3], labels=True
    )
    assert drawn.shape == (HEIGHT, WIDTH, 3)
    assert sizes, "drawing must composite something"
    width, height = sizes[-1]
    # The reference gizmo occupies well under 10% of a 1440x900 canvas; the
    # old implementation always passed exactly (1440, 900).
    assert width * height < 0.15 * WIDTH * HEIGHT


def test_pixels_outside_the_box_are_identical_to_the_input():
    camera = _camera()
    frame = _frame()
    base = _buffer(41)
    before = base.copy()
    drawn = tool_gizmo.draw_handles(
        base, camera, tool_gizmo.build_handles(frame, "translate"), frame[:3, 3],
        labels=True,
    )
    changed = np.any(drawn != before, axis=2)
    assert changed.any(), "the gizmo must actually appear"
    # Everything the gizmo does not cover keeps the rendered pixel exactly.
    assert np.array_equal(drawn[~changed], before[~changed])
    assert np.array_equal(base, before), "the input buffer must stay untouched"


def test_compositing_still_works_when_the_frame_projects_off_canvas():
    """An origin behind/beside the camera must not produce a degenerate crop."""
    camera = _camera()
    handles = tool_gizmo.build_handles(_frame(), "rotate")
    for origin in ([0.0, 0.0, 0.0], [-5000.0, 9000.0, -3000.0], [2000.0, 0.0, 200.0]):
        drawn = tool_gizmo.draw_handles(
            _buffer(), camera, handles, origin, labels=True
        )
        assert drawn.shape == (HEIGHT, WIDTH, 3)
        assert drawn.dtype == np.uint8


# ---------------------------------------------------------------------------
# Texture conversion reuses its buffer and keeps the exact pixel values
# ---------------------------------------------------------------------------
def test_texture_data_matches_the_float_rgba_contract():
    frame = np.array([[[0, 0, 0], [255, 255, 255], [17, 128, 240]]], dtype=np.uint8)
    data = studio_gui._texture_data(frame)
    assert data.dtype == np.float32
    assert data.size == frame.shape[0] * frame.shape[1] * 4
    rgba = data.reshape(frame.shape[0], frame.shape[1], 4)
    assert np.allclose(rgba[..., :3], frame.astype(np.float32) / np.float32(255.0), atol=1e-6)
    assert np.all(rgba[..., 3] == 1.0)


def test_texture_data_never_returns_stale_pixels_between_shapes():
    """Two sizes must not share one buffer, and a re-call must reflect the input."""
    small = np.full((6, 4, 3), 200, dtype=np.uint8)
    big = np.full((12, 8, 3), 40, dtype=np.uint8)
    first = studio_gui._texture_data(small).reshape(6, 4, 4)
    second = studio_gui._texture_data(big).reshape(12, 8, 4)
    assert first.shape == (6, 4, 4) and second.shape == (12, 8, 4)
    assert np.allclose(first[..., 0], 200 / 255.0, atol=1e-6)
    assert np.allclose(second[..., 0], 40 / 255.0, atol=1e-6)
    # Same shape twice: the second call owns the buffer, the first is a view.
    again = studio_gui._texture_data(small).reshape(6, 4, 4)
    assert np.allclose(again[..., 1], 200 / 255.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Canvas quality tier
# ---------------------------------------------------------------------------
class _CanvasDpg:
    def __init__(self) -> None:
        self.values: dict = {}
        self.texture_tags: dict = {}

    def set_value(self, tag, value):
        self.values[tag] = value

    def configure_item(self, tag, **kwargs):
        if "texture_tag" in kwargs:
            self.texture_tags[tag] = kwargs["texture_tag"]


def _canvas_workspace() -> studio_gui._StudioWorkspace:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _CanvasDpg()
    ws._canvas_scale = 1.0
    ws._canvas_texture = studio_gui._SCENE_TEXTURE
    ws._canvas_fast = False
    ws._interact_until = 0.0
    return ws


def test_full_quality_paint_uploads_the_full_texture():
    ws = _canvas_workspace()
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    ws._upload_canvas(frame)
    assert len(ws.dpg.values[studio_gui._SCENE_TEXTURE]) == WIDTH * HEIGHT * 4
    assert ws._canvas_texture == studio_gui._SCENE_TEXTURE
    assert "scene_image" not in ws.dpg.texture_tags  # nothing to swap


def test_interactive_paint_uploads_the_half_texture_and_swaps_the_widget():
    ws = _canvas_workspace()
    ws._canvas_scale = studio_gui._INTERACT_SCALE
    frame = np.full((HEIGHT, WIDTH, 3), 60, dtype=np.uint8)
    ws._upload_canvas(frame)
    data = ws.dpg.values[studio_gui._CANVAS_FAST_TEX]
    assert len(data) == studio_gui._INTERACT_W * studio_gui._INTERACT_H * 4
    assert ws.dpg.texture_tags["scene_image"] == studio_gui._CANVAS_FAST_TEX
    assert np.allclose(data[:3], np.float32(60) / np.float32(255.0), atol=1e-6)


def test_the_settle_frame_swaps_the_widget_back_to_full_quality():
    ws = _canvas_workspace()
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    ws._canvas_scale = studio_gui._INTERACT_SCALE
    ws._upload_canvas(frame)
    ws._canvas_scale = 1.0
    ws._upload_canvas(frame)
    assert ws.dpg.texture_tags["scene_image"] == studio_gui._SCENE_TEXTURE
    assert ws._canvas_texture == studio_gui._SCENE_TEXTURE


def test_a_frame_that_is_not_the_canvas_size_still_updates_the_canvas():
    """A mismatched payload must degrade, not raise: an exception out of pump()
    ends the whole studio session with exit 2."""
    ws = _canvas_workspace()
    ws._canvas_scale = studio_gui._INTERACT_SCALE
    ws._canvas_fast = True
    odd = np.zeros((12, 16, 3), dtype=np.uint8)  # not 1440x900
    ws._upload_canvas(odd)
    assert ws._canvas_scale == 1.0
    assert ws._canvas_fast is False
    assert len(ws.dpg.values[studio_gui._SCENE_TEXTURE]) == 12 * 16 * 4


def test_a_build_without_runtime_texture_swap_falls_back_to_full_quality():
    class _NoSwap(_CanvasDpg):
        def configure_item(self, tag, **kwargs):
            raise RuntimeError("texture_tag is not configurable")

    ws = _canvas_workspace()
    ws.dpg = _NoSwap()
    ws._canvas_scale = studio_gui._INTERACT_SCALE
    ws._canvas_fast = True
    ws._upload_canvas(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))
    assert ws._canvas_scale == 1.0
    assert ws._canvas_fast is False
    # The full texture must still have been written, or the canvas would freeze.
    assert len(ws.dpg.values[studio_gui._SCENE_TEXTURE]) == WIDTH * HEIGHT * 4


# ---------------------------------------------------------------------------
# pump() owns the tier, and leaving it owes one full repaint
# ---------------------------------------------------------------------------
def _pump_workspace() -> studio_gui._StudioWorkspace:
    ws = _canvas_workspace()
    ws._scene_dirty = False
    ws._previews_dirty = False
    ws._capture_view_active = False
    ws._canvas_freeze = None
    ws._playing = False
    ws._paint_ms = 0.0
    ws._last_scene_paint = 0.0
    for name in (
        "_pump_keys",
        "_pump_commands",
        "_pump_context_menu",
        "_pump_pick",
        "_pump_active_tab",
        "_pump_view_model",
        "_pump_window_state",
        "_pump_layout",
        "_pump_drag",
        "_pump_wheel",
        "_pump_console",
        "_pump_errors",
        "_pump_log_file",
        "_pump_trajectory",
        "_update_scan_overlay",
        "refresh_previews",
    ):
        setattr(ws, name, lambda *args, **kwargs: None)
    ws._pending_part_path = None
    ws._kin_demo = False
    ws._turntable_geometry_stale = False
    ws.painted = []
    ws.render_scene = lambda **_: ws.painted.append(ws._canvas_scale) or np.zeros(
        (HEIGHT, WIDTH, 3), dtype=np.uint8
    )
    return ws


def test_a_camera_event_turns_on_the_interactive_tier():
    ws = _pump_workspace()
    ws._mark_interacting()
    ws._scene_dirty = True
    ws.pump()
    assert ws._canvas_fast is True
    assert ws._canvas_scale == studio_gui._INTERACT_SCALE
    assert ws.painted == [studio_gui._INTERACT_SCALE]


def test_letting_the_lease_expire_forces_one_full_quality_repaint():
    """The canvas must settle sharp; staying soft would read as a bug."""
    ws = _pump_workspace()
    ws._mark_interacting()
    ws._scene_dirty = True
    ws.pump()
    assert ws._canvas_fast is True
    ws._interact_until = time.perf_counter() - 0.001  # the drag ended
    ws._scene_dirty = False
    ws.pump()
    assert ws._canvas_fast is False
    assert ws._canvas_scale == 1.0
    assert ws.painted == [studio_gui._INTERACT_SCALE, 1.0]
    # The settle paint happens once, not on every following tick.
    ws.pump()
    assert ws.painted == [studio_gui._INTERACT_SCALE, 1.0]


def test_a_held_drag_keeps_the_tier_on_between_mouse_events():
    """A slow drag must not breathe between soft and sharp.

    Drag callbacks only fire when the pointer actually moves. If the lease
    were renewed per event, a paused-but-held drag would expire, repaint at
    full size, and drop back to soft on the next movement.
    """
    ws = _pump_workspace()
    ws._drag_pos = (600.0, 400.0)   # button still down
    ws._canvas_fast = False
    ws._scene_dirty = True
    ws.pump()
    assert ws._canvas_fast is True
    assert ws.painted == [studio_gui._INTERACT_SCALE]
    # Released: now the settle frame is owed.
    ws._drag_pos = None
    ws._interact_until = time.perf_counter() - 0.001
    ws.pump()
    assert ws.painted == [studio_gui._INTERACT_SCALE, 1.0]


# ---------------------------------------------------------------------------
# A painted frame is presented on its own tick
# ---------------------------------------------------------------------------
def _render_stub_workspace() -> studio_gui._StudioWorkspace:
    """A workspace whose scene pipeline is stubbed down to the upload choice."""
    ws = _canvas_workspace()
    ws._pending_upload = None
    ws._populate_scene = lambda: None
    ws._update_pose_transforms = lambda: 0
    ws._set_scene_camera = lambda: None
    ws._safe_render = lambda: np.full((HEIGHT, WIDTH, 3), 5, dtype=np.uint8)
    ws._compose_overlays = lambda rgb: rgb
    ws._frame_placeholder = False
    ws._frame_current = False
    ws._gizmo_last_frame = None
    ws._scene_error_key = None
    return ws


def test_an_interactive_paint_hands_the_upload_to_the_next_tick():
    """The tick that reads the renderer back must not also upload the texture.

    Measured on the reference cell: the read-back comes back black whenever the
    tick that contains it grows past ~40 ms, and 100% of the time past ~85 ms.
    A single tick doing render + 5 MB pack + upload + gizmo cost 30-35 ms plus
    a retry render (63-68 ms) -- inside the all-black band, so every paint was
    thrown away and the canvas froze. Splitting the upload into the next tick
    keeps both ticks short, which is what makes the reads complete.
    """
    ws = _render_stub_workspace()
    ws.render_scene(defer_present=True)
    assert ws._pending_upload is not None
    assert ws._pending_upload.shape == (HEIGHT, WIDTH, 3)
    assert ws.dpg.values == {}, "the paint tick must not upload"


def test_the_default_paint_still_uploads_inline_for_snapshots():
    """Headless snapshots and every direct caller keep the old behaviour."""
    ws = _render_stub_workspace()
    ws.render_scene()
    assert getattr(ws, "_pending_upload", None) is None
    assert len(ws.dpg.values[studio_gui._SCENE_TEXTURE]) == WIDTH * HEIGHT * 4


def test_a_staged_frame_is_a_copy_not_a_view():
    """The renderer's own buffer is reused by the next render."""
    ws = _canvas_workspace()
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    ws._present_canvas(frame)
    frame[:, :] = 255
    assert ws._pending_upload.max() == 0


def test_presenting_and_painting_never_share_a_tick():
    ws = _pump_workspace()
    ws._pending_upload = np.full((HEIGHT, WIDTH, 3), 7, dtype=np.uint8)
    ws._scene_dirty = True
    ws.pump()
    # This tick presented the staged frame...
    assert ws._pending_upload is None
    assert studio_gui._SCENE_TEXTURE in ws.dpg.values
    # ...and left the repaint for the next one, instead of doing both.
    assert ws.painted == []
    assert ws._scene_dirty is True
    ws.pump()
    assert ws.painted == [1.0]


def test_the_frame_trace_reports_the_damaged_share(capsys):
    """``INSPECT_STUDIO_FRAME_TRACE`` must show *why* a tick was expensive.

    A paint count without the damaged share hides the whole failure mode this
    round was about: 15 paints/s looked like a slow renderer, while the truth
    was 30 renders/s of which 30 came back black and were thrown away.
    """
    ws = _canvas_workspace()
    ws._canvas_scale = studio_gui._INTERACT_SCALE
    ws._frame_trace_start = 0.0
    ws._frame_trace_frames = 0
    ws._frame_trace_pump = 0.0
    ws._frame_trace_draw = 0.0
    ws._render_paints = 10
    ws._render_damaged = 4
    ws._render_retries = 1
    ws._render_stale = 2
    ws._trace_frame(0.02, 0.004)          # seeds the counter baseline
    ws._frame_trace_start = time.perf_counter() - 1.5
    ws._render_paints = 20
    ws._render_damaged = 9
    ws._render_retries = 3
    ws._render_stale = 6
    ws._trace_frame(0.02, 0.004)
    err = capsys.readouterr().err
    assert "paints 10 damaged 5 retries 2 stale 4" in err
    assert f"tier {studio_gui._INTERACT_SCALE:.2f}" in err


def test_a_frozen_capture_is_never_shown_through_the_fast_tier():
    ws = _canvas_workspace()
    ws._canvas_scale = studio_gui._INTERACT_SCALE
    ws._canvas_fast = True
    ws._load_capture_frame = None
    ws._preview_focus = None
    ws._has_item = lambda tag: False
    ws._refresh_labels = lambda: None
    ws.dpg.values.clear()
    ws._capture_result = {
        "texture": np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8),
        "source": "当前位姿",
        "view": "scanner_camera",
        "mode": "rgb",
        "caption": "取图结果",
        "detail": "",
    }
    ws._show_capture_result()
    assert ws._canvas_scale == 1.0
    assert ws._canvas_fast is False
    assert len(ws.dpg.values[studio_gui._SCENE_TEXTURE]) == WIDTH * HEIGHT * 4
