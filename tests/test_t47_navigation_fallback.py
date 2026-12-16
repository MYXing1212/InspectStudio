"""T47: a dead GPU read-back must never freeze the 3D canvas.

Live DPG/Open3D probes on the reference machine (DPG 2.3.1 / D3D11 +
Open3D 0.20 / Filament Vulkan) isolated the last "旋转/缩放/平移用了几次就
不动了" report: after roughly 100 canvas paints every subsequent
``render_to_image`` returns an all-zero buffer.  The damage is process-wide
and irreversible -- smaller textures, fresh buffers, throttled uploads,
frame interleaving, a brand-new Filament engine (which also aborts when the
old one is destroyed) all failed to restore it.  Keeping ``_last_good_scene``
on screen is exactly the reported symptom: a stale picture that no gesture
changes.

The product answer is a CPU wireframe navigation view rebuilt from the live
camera on every gesture, entered after a sustained damaged streak, with a
slow GPU probe that restores full 3D automatically if the driver recovers.
An end-to-end DPG probe confirmed: fallback entered at paint 76, then 60/60
consecutive gesture frames produced distinct canvases and ``cli rc 0``.

This module covers the wireframe renderer, the fallback entry contract, the
GPU probe cadence, and the small-texture upload tier that goes with it.
"""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui  # noqa: E402

GUI_SRC = Path(studio_gui.__file__).read_text(encoding="utf-8")
WS = studio_gui._StudioWorkspace

GOOD = np.full(
    (studio_gui._SCENE_H, studio_gui._SCENE_W, 3), 90, dtype=np.uint8
)
BLACK = np.zeros(
    (studio_gui._SCENE_H, studio_gui._SCENE_W, 3), dtype=np.uint8
)


def _bare_ws():
    """A workspace with just the render state the fallback needs."""
    ws = object.__new__(WS)
    ws._yaw = -0.85
    ws._pitch = 0.42
    ws._distance = 2250.0
    ws._center = np.array([350.0, -60.0, 520.0])
    ws._center_home = np.array([350.0, -60.0, 520.0])
    ws._prop_boxes = {
        "workpiece": (
            np.array([200.0, -200.0, 0.0]),
            np.array([400.0, 0.0, 200.0]),
        ),
        "arm_link_1": (
            np.array([0.0, 0.0, 0.0]),
            np.array([120.0, 120.0, 600.0]),
        ),
    }
    ws._render_paints = 0
    ws._render_damaged = 0
    ws._render_stale = 0
    ws._render_retries = 0
    ws._damage_streak = 0
    ws._damage_since = 0.0
    ws._last_damage_at = 0.0
    ws._last_good_scene = None
    ws._last_good_scene_at = 0.0
    ws._last_frame_problem = ""
    ws._render_health_at = 0.0
    ws._render_health_warned = False
    ws._render_health_log = []
    ws._log_lines = []
    ws._status_hint = ""
    ws._scene_dirty = False
    ws._last_scene_paint = 0.0
    ws._canvas_fast = False
    ws._canvas_scale = 1.0
    ws._nav_fallback = False
    ws._nav_probe_at = 0.0
    ws._frame_current = False
    ws._frame_placeholder = False
    ws.dpg = types.SimpleNamespace()
    ws._log_event = lambda level, message, source="": ws._log_lines.append(
        (level, message, source)
    )
    ws._grab_calls = 0
    ws._grab_frame_value = GOOD

    def _grab():
        ws._grab_calls += 1
        return ws._grab_frame_value

    ws._grab_frame = _grab
    return ws


def _changed(a, b):
    return not np.array_equal(a, b)


# ---------------------------------------------------------------------------
# CPU wireframe renderer
# ---------------------------------------------------------------------------

def test_navigation_frame_has_full_render_size_and_scene_background():
    frame = WS._navigation_frame(_bare_ws())
    assert frame.shape == (studio_gui._SCENE_H, studio_gui._SCENE_W, 3)
    assert frame.dtype == np.uint8
    assert tuple(int(v) for v in frame[0, 0]) == studio_gui._SCENE_BG_RGB


def test_navigation_frame_draws_the_workcell_boxes():
    ws = _bare_ws()
    with_boxes = WS._navigation_frame(ws)
    ws._prop_boxes = {}
    without_boxes = WS._navigation_frame(ws)
    bg = np.asarray(studio_gui._SCENE_BG_RGB, dtype=np.uint8)
    drawn = int(np.count_nonzero(np.any(with_boxes != bg, axis=2)))
    empty = int(np.count_nonzero(np.any(without_boxes != bg, axis=2)))
    assert drawn > empty + 1000


def test_navigation_frame_follows_orbit_zoom_and_pan():
    ws = _bare_ws()
    base = WS._navigation_frame(ws)
    ws._yaw = studio_gui._wrap_angle(ws._yaw + 0.5)
    assert _changed(base, WS._navigation_frame(ws))
    ws = _bare_ws()
    ws._distance = 1750.0
    assert _changed(base, WS._navigation_frame(ws))
    ws = _bare_ws()
    ws._center = ws._center + np.array([180.0, -90.0, 40.0])
    assert _changed(base, WS._navigation_frame(ws))


def test_navigation_frame_changes_on_every_gesture_in_a_long_run():
    ws = _bare_ws()
    frames = []
    for step in range(6):
        ws._yaw = studio_gui._wrap_angle(ws._yaw + 0.12)
        ws._distance = 2250.0 + step * 40.0
        frames.append(WS._navigation_frame(ws))
    signatures = {int(np.asarray(f).astype(np.uint64).sum()) for f in frames}
    assert len(signatures) == 6


def test_navigation_frame_tolerates_malformed_box_cache():
    ws = _bare_ws()
    ws._prop_boxes = {
        "broken": ("not-a-box",),
        "nan": (np.array([np.nan, 0.0, 0.0]), np.array([1.0, 1.0, 1.0])),
        "good": (
            np.array([0.0, 0.0, 0.0]),
            np.array([100.0, 100.0, 100.0]),
        ),
    }
    frame = WS._navigation_frame(ws)
    assert frame.shape == (studio_gui._SCENE_H, studio_gui._SCENE_W, 3)


def test_navigation_frame_never_raises_when_pil_is_unavailable(monkeypatch):
    ws = _bare_ws()
    import builtins

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "PIL":
            raise ImportError("PIL missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    frame = WS._navigation_frame(ws)
    assert frame.shape == (studio_gui._SCENE_H, studio_gui._SCENE_W, 3)


def test_navigation_frame_is_writable_and_accepts_the_2d_overlays():
    """Regression: Pillow's ``np.asarray`` is read-only.

    The wireframe fallback feeds the same ``_compose_overlays`` path as a GPU
    frame; ``_paint_region`` blends into the canvas in place.  Before the fix
    every fallback tick raised ``ValueError: assignment destination is
    read-only`` inside ``pump()`` (logged as "渲染帧异常已自动恢复" forever),
    so the fallback never produced a frame.
    """
    ws = _bare_ws()
    frame = WS._navigation_frame(ws)
    assert frame.flags.writeable is True

    painted = WS._compose_overlays(ws, frame)
    assert painted.shape == frame.shape
    assert painted.flags.writeable is True

    # A read-only frame from any future producer must be copied, not crash.
    readonly = np.array(frame, copy=True)
    readonly.setflags(write=False)
    recovered = WS._compose_overlays(ws, readonly)
    assert recovered.shape == frame.shape
    assert recovered.flags.writeable is True


def test_navigation_colour_palette_is_distinct():
    colours = {
        studio_gui._navigation_colour(name)
        for name in ("workpiece", "tracker_left", "scanner_fov",
                     "arm_link_3", "mystery")
    }
    assert len(colours) == 5
    assert all(len(c) == 3 and all(0 <= v <= 255 for v in c) for c in colours)


def test_box_edges_cover_all_twelve_cube_edges():
    assert len(studio_gui._BOX_EDGES) == 12
    assert all(0 <= i < 8 and 0 <= j < 8 for i, j in studio_gui._BOX_EDGES)


# ---------------------------------------------------------------------------
# _safe_render routes to the wireframe without touching the GPU
# ---------------------------------------------------------------------------

def test_safe_render_uses_wireframe_and_skips_gpu_when_fallback_is_active():
    ws = _bare_ws()
    ws._nav_fallback = True
    ws._nav_probe_at = time.perf_counter()  # probe is not due yet
    frame = WS._safe_render(ws)
    assert ws._grab_calls == 0
    assert frame.shape == (studio_gui._SCENE_H, studio_gui._SCENE_W, 3)
    assert ws._frame_current is True
    assert ws._frame_placeholder is False


def test_navigation_probe_restores_full_3d_on_a_complete_read_back():
    ws = _bare_ws()
    ws._nav_fallback = True
    ws._nav_probe_at = 0.0
    ws._damage_streak = 25
    ws._grab_frame_value = GOOD
    frame = WS._safe_render(ws)
    assert ws._grab_calls == 1
    assert ws._nav_fallback is False
    assert ws._damage_streak == 0
    assert ws._damage_since == 0.0
    assert np.array_equal(frame, GOOD)
    assert ws._last_good_scene is frame
    assert "恢复" in ws._status_hint


def test_navigation_probe_stays_in_fallback_on_a_damaged_read_back():
    ws = _bare_ws()
    ws._nav_fallback = True
    ws._nav_probe_at = 0.0
    ws._grab_frame_value = BLACK
    frame = WS._safe_render(ws)
    assert ws._grab_calls == 1
    assert ws._nav_fallback is True
    assert not np.array_equal(frame, BLACK)
    assert frame.shape == (studio_gui._SCENE_H, studio_gui._SCENE_W, 3)


def test_navigation_probe_is_rate_limited():
    ws = _bare_ws()
    ws._nav_fallback = True
    ws._nav_probe_at = time.perf_counter()
    for _ in range(5):
        WS._safe_render(ws)
    assert ws._grab_calls == 0


def test_damage_since_marks_the_start_of_a_streak_and_resets_on_recovery():
    ws = _bare_ws()
    ws._grab_frame_value = BLACK
    WS._safe_render(ws)
    first = ws._damage_since
    assert first > 0.0
    WS._safe_render(ws)
    assert ws._damage_since == first
    ws._grab_frame_value = GOOD
    WS._safe_render(ws)
    assert ws._damage_streak == 0
    assert ws._damage_since == 0.0


# ---------------------------------------------------------------------------
# Watchdog entry contract
# ---------------------------------------------------------------------------

def test_watchdog_enters_fallback_after_a_sustained_black_run():
    ws = _bare_ws()
    now = time.perf_counter()
    ws._damage_streak = studio_gui._NAV_FALLBACK_STREAK + 1
    ws._damage_since = now - studio_gui._NAV_FALLBACK_AFTER_S - 0.5
    ws._last_damage_at = now
    WS._pump_render_health(ws)
    assert ws._nav_fallback is True
    assert "线框导航" in ws._status_hint
    assert "F8" in ws._status_hint  # operator can probe for GPU recovery
    assert ws._scene_dirty is True
    assert ws._last_scene_paint == 0.0
    assert any(
        level == "WARN" and "线框" in message
        for level, message, _ in ws._log_lines
    )


def test_watchdog_waits_for_the_hold_time_before_fallback():
    ws = _bare_ws()
    now = time.perf_counter()
    ws._damage_streak = studio_gui._NAV_FALLBACK_STREAK + 10
    ws._damage_since = now
    ws._last_damage_at = now
    WS._pump_render_health(ws)
    assert ws._nav_fallback is False


def test_watchdog_does_not_fall_back_on_a_short_streak():
    ws = _bare_ws()
    now = time.perf_counter()
    ws._damage_streak = studio_gui._DAMAGE_RETRY_TICKS
    ws._damage_since = now - 10.0
    ws._last_damage_at = now
    WS._pump_render_health(ws)
    assert ws._nav_fallback is False


def test_watchdog_is_a_noop_while_the_wireframe_owns_the_canvas():
    ws = _bare_ws()
    ws._nav_fallback = True
    ws._damage_streak = 90
    ws._scene_dirty = False
    ws._last_scene_paint = 123.0
    WS._pump_render_health(ws)
    assert ws._scene_dirty is False
    assert ws._last_scene_paint == 123.0


# ---------------------------------------------------------------------------
# Wiring and constants
# ---------------------------------------------------------------------------

def test_fallback_constants_are_positive_and_ordered():
    assert studio_gui._NAV_FALLBACK_STREAK > studio_gui._DAMAGE_RETRY_TICKS
    assert studio_gui._NAV_FALLBACK_STREAK >= studio_gui._DAMAGE_HEALTH_THRESHOLD
    assert studio_gui._NAV_FALLBACK_AFTER_S > 0.0
    assert studio_gui._NAV_RECOVERY_PROBE_S > studio_gui._NAV_FALLBACK_AFTER_S


def test_safe_render_branches_on_nav_fallback_before_gpu_attempts():
    start = GUI_SRC.index("    def _safe_render(self) -> np.ndarray:")
    body = GUI_SRC[start:start + 3200]
    branch = body.index('if getattr(self, "_nav_fallback", False):')
    assert branch < body.index("for attempt in range(1, attempts + 1):")
    assert "_safe_navigation_render" in body


def test_pump_uses_the_small_texture_in_fallback():
    start = GUI_SRC.index("        health_lock = (")
    block = GUI_SRC[start:start + 1400]
    assert 'getattr(self, "_nav_fallback", False)' in block
    assert block.index('getattr(self, "_nav_fallback", False)') < block.index(
        "interacting\n"
    )
    assert "_INTERACT_SCALE" in block


def test_navigation_mode_never_rebuilds_the_offscreen_renderer():
    start = GUI_SRC.index("    def _safe_navigation_render(self)")
    body = GUI_SRC[start:start + 1600]
    assert "OffscreenRenderer(" not in body
    assert "destroy" not in body
