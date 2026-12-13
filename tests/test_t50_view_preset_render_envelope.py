"""T50: view presets must stay inside the renderer's reliable camera envelope.

Regression for "点击顶视按钮后实体模型变成线框/包围盒": the top and bottom
presets used pitch = +-1.35 rad, outside the +-1.15 rad envelope that manual
orbit is restricted to. Near that pole Filament's read-back starts returning
unwritten buffers; the damage streak then crosses the fallback threshold and
the canvas switches to the CPU wireframe. A preset must not jump somewhere a
drag cannot go.
"""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui  # noqa: E402

WS = studio_gui._StudioWorkspace


def _workspace():
    ws = object.__new__(WS)
    ws._yaw, ws._pitch, ws._distance = -0.85, 0.42, 2250.0
    ws.state = types.SimpleNamespace(last_action="")
    ws._scene_dirty = False
    ws._nav_fallback = False
    ws._nav_probe_at = 123.0
    ws._damage_streak = 0
    ws._damage_since = 0.0
    ws._last_damage_at = 0.0
    ws._render_health_warned = False
    return ws


@pytest.mark.parametrize(
    "name",
    ["iso", "top", "bottom", "front", "back", "left", "right"],
)
def test_every_preset_stays_inside_safe_pitch_envelope(name):
    ws = _workspace()
    ws._preset(name)
    assert abs(ws._pitch) <= studio_gui._PITCH_DRAG_LIMIT + 1e-9, (
        f"{name} 预设的 pitch={ws._pitch} 超出可靠渲染包络"
    )
    assert math.isfinite(ws._yaw) and math.isfinite(ws._distance)


def test_top_and_bottom_reach_the_envelope_without_crossing_it():
    ws = _workspace()
    ws._preset("top")
    assert ws._pitch == pytest.approx(studio_gui._PITCH_DRAG_LIMIT)
    ws._preset("bottom")
    assert ws._pitch == pytest.approx(-studio_gui._PITCH_DRAG_LIMIT)


def test_unknown_preset_falls_back_to_iso():
    ws = _workspace()
    ws._preset("nope")
    assert ws.state.last_action == "view:iso"
    assert ws._pitch == pytest.approx(0.42)


def test_view_change_probes_gpu_immediately_while_in_wireframe_mode():
    ws = _workspace()
    ws._nav_fallback = True
    ws._nav_probe_at = 123.0
    ws._preset("top")
    assert ws._nav_probe_at == 0.0  # next paint retries the real 3D renderer


def test_view_change_does_not_touch_probe_when_renderer_is_healthy():
    ws = _workspace()
    ws._preset("top")
    assert ws._nav_probe_at == 123.0


def test_view_change_clears_streak_left_by_a_prior_drag():
    """Rotate, then press a preset: the drag's damage must not be inherited.

    A camera drag can leave a partial read-back damage streak. Without a reset
    here the preset's repaint crosses the watchdog threshold and drops into the
    CPU wireframe, so it looks as if the view button turned the solids into
    wireframe. A deliberate view change gives the new camera a clean budget.
    """
    ws = _workspace()
    ws._damage_streak = studio_gui._NAV_FALLBACK_STREAK - 2
    ws._damage_since = 10.0
    ws._last_damage_at = 11.0
    ws._render_health_warned = True
    ws._preset("top")
    assert ws._damage_streak == 0
    assert ws._damage_since == 0.0
    assert ws._last_damage_at == 0.0
    assert ws._render_health_warned is False
    assert ws._nav_fallback is False


def test_view_change_clears_streak_even_when_already_in_wireframe():
    ws = _workspace()
    ws._nav_fallback = True
    ws._damage_streak = 90
    ws._preset("iso")
    assert ws._damage_streak == 0
    assert ws._nav_probe_at == 0.0  # and probes the GPU for recovery
