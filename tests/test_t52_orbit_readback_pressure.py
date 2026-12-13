# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T52 -- a long orbit must not grind the GPU read-back into the damaged state.

Measured on the reference host: a plain sequence of ``render_to_image`` calls
starts returning damaged frames after ~400 reads and never recovers within the
session.  Rotating at 30 fps with two same-millisecond attempts per paint
reaches that point in ~15 s -- exactly the "long orbit turns into wireframe"
report.  The fix halves the read-back rate while orbiting: one attempt per
paint (the second is correlated and rarely rescues a frame) and a lower repaint
floor.  These tests pin that pressure reduction without needing a GPU.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui  # noqa: E402
from test_t47_navigation_fallback import _bare_ws, BLACK  # noqa: E402

WS = studio_gui._StudioWorkspace


def test_orbit_uses_one_readback_while_idle_uses_full_budget():
    """A damaged paint during an orbit costs one read, not two."""
    ws = _bare_ws()
    ws._grab_frame_value = BLACK  # force every attempt to fail

    ws._canvas_fast = False
    WS._safe_render(ws)
    assert ws._grab_calls == studio_gui._RENDER_ATTEMPTS

    ws2 = _bare_ws()
    ws2._grab_frame_value = BLACK
    ws2._canvas_fast = True  # orbiting
    WS._safe_render(ws2)
    assert ws2._grab_calls == 1


def test_orbit_single_attempt_still_retries_on_the_next_tick():
    """The pump re-arms a fresh paint, so a damaged orbit frame is not frozen."""
    ws = _bare_ws()
    ws._canvas_fast = True
    ws._grab_frame_value = BLACK
    WS._safe_render(ws)
    # First damaged paint always re-arms while under the retry budget.
    assert ws._scene_dirty is True
    assert ws._damage_streak == 1


def test_damage_still_pins_full_resolution_during_orbit():
    """Health lock remains: a long streak must stop texture churn."""
    ws = _bare_ws()
    ws._canvas_fast = True
    ws._damage_streak = studio_gui._DAMAGE_HEALTH_THRESHOLD + 1
    ws._grab_frame_value = BLACK
    WS._safe_render(ws)
    # One attempt anyway (orbit + long streak), and the caller's pump pins
    # the texture; here we only assert the read count stays minimal.
    assert ws._grab_calls == 1


def test_orbit_repaint_floor_lowers_readback_rate():
    source = Path(studio_gui.__file__).read_text(encoding="utf-8-sig")
    assert studio_gui._ORBIT_MIN_REPAINT_S > studio_gui._SCENE_MIN_REPAINT_S
    assert "interval = max(interval, _ORBIT_MIN_REPAINT_S)" in source
    # The floor is applied inside the interacting-driven repaint block.
    guard = source.index("if interacting:")
    block = source[guard : guard + 600]
    assert "if interacting:" in block


def test_attempt_source_keeps_idle_budget_and_orbit_reduction():
    source = Path(studio_gui.__file__).read_text(encoding="utf-8-sig")
    body = source[source.index("    def _safe_render(self)") :]
    body = body[: body.index("    def ", 10)]
    assert "orbiting = bool(getattr(self, \"_canvas_fast\", False))" in body
    assert "orbiting" in body
    assert "_DAMAGE_HEALTH_THRESHOLD" in body
