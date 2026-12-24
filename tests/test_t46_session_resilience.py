"""T46: one bad pump() frame must not end the session or freeze camera input.

A real-DPG probe showed that ``run_studio()`` called ``workspace.pump()`` bare:
injecting a single exception produced ``cli rc 2``, no further frames and a
dead window. To the operator that is indistinguishable from "orbit / zoom / pan
worked at first, then all three stopped responding". Ten consecutive gesture
cycles, 17 injected workspace states and 11 UI interactions all stayed healthy,
so the failure is not in the camera state machine -- it is the render loop
dying on a transient render/texture exception.

This module covers the loop guard, the recovery/reset contract, the throttled
diagnostics, the texture-upload fallback and the input watchdog.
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

RESIDUE = (
    ("_drag_pos", (12.0, 34.0)),
    ("_press_pos", (1.0, 2.0)),
    ("_drag_mouse", ("drag",)),
    ("_wheel_request", 3.0),
    ("_mouse_left_down", True),
    ("_mouse_middle_down", True),
    ("_camera_drag_active", True),
    ("_camera_pan_mode", True),
    ("_drag_anchor_pending", True),
    ("_mouse_move_pending", True),
    ("_mouse_held_pending", True),
    ("_splitter_press_pending", True),
    ("_splitter_drag", {"name": "tree_splitter"}),
    ("_gizmo_drag", {"probe": True}),
    ("_pick_pending", True),
    ("_physical_left_down", True),
    ("_physical_middle_down", True),
    ("_canvas_fast", True),
    ("_canvas_scale", 0.5),
    ("_canvas_texture", studio_gui._CANVAS_FAST_TEX),
    ("_interact_until", time.perf_counter() + 60.0),
    ("_last_scene_paint", time.perf_counter()),
    ("_scene_dirty", False),
    ("_previews_dirty", True),
    ("_previews_pending", ["tracker_left"]),
)


def _bare_ws():
    ws = object.__new__(WS)
    ws.dpg = types.SimpleNamespace()
    ws._log_lines = []
    ws._log_event = lambda level, message, source="": ws._log_lines.append(
        (level, message, source)
    )
    ws._status_hint = ""
    for key, value in RESIDUE:
        setattr(ws, key, value)
    return ws


def _physical_ws(left: bool, middle: bool = False):
    ws = _bare_ws()
    state = {0: left, 2: middle}
    ws.dpg = types.SimpleNamespace(
        is_mouse_button_down=lambda key: bool(state.get(key, False)),
        mvMouseButton_Left=0,
        mvMouseButton_Middle=2,
    )
    return ws


def _quiet_ws(left: bool = True):
    """Physical buttons known, but NO queued input events (idle watchdog case)."""
    ws = _physical_ws(left=left, middle=False)
    for key, value in (
        ("_drag_mouse", None), ("_wheel_request", 0.0),
        ("_mouse_move_pending", False), ("_mouse_held_pending", False),
        ("_drag_anchor_pending", False), ("_mouse_middle_down", False),
        ("_physical_middle_down", False), ("_physical_left_down", left),
    ):
        setattr(ws, key, value)
    return ws


# ---------------------------------------------------------------------------
# Render loop guard
# ---------------------------------------------------------------------------

def test_render_loop_wraps_pump_in_try_except():
    start = GUI_SRC.index("while dpg.is_dearpygui_running()")
    block = GUI_SRC[start:start + 1600]
    # The loop also stops when the Qt Ribbon shell closes (X button), so
    # closing the window tears the session down cleanly instead of hanging.
    assert "ribbon_shell" in block[:260] and "is_closed()" in block[:260]
    assert "try:" in block
    assert "workspace.pump()" in block
    assert "except Exception as exc:" in block
    assert "_recover_from_pump_failure" in block
    assert (
        block.index("try:")
        < block.index("workspace.pump()")
        < block.index("except Exception as exc:")
        < block.index("dpg.render_dearpygui_frame()")
    )


def test_failure_constants_are_positive():
    assert studio_gui._PUMP_FAILURE_LOG_S > 0.0
    assert studio_gui._GESTURE_STALE_S > 0.0


# ---------------------------------------------------------------------------
# Recovery contract
# ---------------------------------------------------------------------------

def test_recover_resets_paint_state_without_breaking_an_active_gesture():
    ws = _bare_ws()
    ws._recover_from_pump_failure(RuntimeError("texture payload mismatch"))

    # Paint state: one full-resolution repaint on the very next frame.
    assert ws._canvas_scale == 1.0
    assert ws._last_scene_paint == 0.0
    assert ws._scene_dirty is True
    assert ws._previews_dirty is False
    assert ws._previews_pending is None

    # Gesture state must survive.  A live-DPG probe showed that clearing
    # _drag_pos mid-drag silently dropped the orbit the operator was still
    # holding (dyaw fell to 0.0 for that gesture).  Stale gestures are healed
    # by reconciliation + the watchdog, not by the failure recovery path.
    assert ws._drag_pos == (12.0, 34.0)
    assert ws._press_pos == (1.0, 2.0)
    assert ws._drag_mouse == ("drag",)
    assert ws._wheel_request == 3.0
    assert ws._mouse_left_down is True
    assert ws._mouse_middle_down is True
    assert ws._camera_pan_mode is True
    assert ws._splitter_drag == {"name": "tree_splitter"}
    assert ws._gizmo_drag == {"probe": True}
    assert ws._pick_pending is True

    assert ws._pump_failure_count == 1
    assert any(level == "ERROR" for level, _, _ in ws._log_lines)
    assert "自动恢复" in ws._log_lines[0][1]


def test_recover_throttles_identical_failures():
    ws = _bare_ws()
    for _ in range(6):
        ws._recover_from_pump_failure(RuntimeError("same"))
    assert len(ws._log_lines) == 1
    assert ws._pump_failure_count == 6


def test_recover_reports_a_different_failure_immediately():
    ws = _bare_ws()
    ws._recover_from_pump_failure(RuntimeError("one"))
    ws._recover_from_pump_failure(ValueError("two"))
    assert len(ws._log_lines) == 2


def test_recover_reports_again_after_the_log_interval():
    ws = _bare_ws()
    ws._recover_from_pump_failure(RuntimeError("repeat"))
    ws._pump_failure_at = time.perf_counter() - studio_gui._PUMP_FAILURE_LOG_S - 1.0
    ws._recover_from_pump_failure(RuntimeError("repeat"))
    assert len(ws._log_lines) == 2


def test_recover_never_raises_even_when_diagnostics_fail():
    ws = _bare_ws()

    def exploding_log(*_a, **_kw):
        raise RuntimeError("console is broken")

    ws._log_event = exploding_log
    ws._recover_from_pump_failure(RuntimeError("boom"))
    # The paint reset still runs after the failed diagnostic write.
    assert ws._scene_dirty is True
    assert ws._last_scene_paint == 0.0
    assert ws._pump_failure_count == 1


def test_recovery_method_is_exposed_for_the_loop_guard():
    assert callable(getattr(WS, "_recover_from_pump_failure", None))


# ---------------------------------------------------------------------------
# Texture upload fallback
# ---------------------------------------------------------------------------

def test_upload_canvas_falls_back_to_full_texture_on_set_value_error():
    calls = []

    def set_value(tag, payload):
        calls.append(tag)
        if len(calls) == 1:
            raise RuntimeError("payload does not match texture size")

    ws = object.__new__(WS)
    ws.dpg = types.SimpleNamespace(
        set_value=set_value,
        configure_item=lambda *_a, **_kw: None,
    )
    ws._canvas_scale = 1.0
    ws._canvas_fast = False
    ws._canvas_texture = studio_gui._SCENE_TEXTURE
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    # Must not raise: a rejected texture used to escape pump() and kill the GUI.
    ws._upload_canvas(rgb)
    assert calls == [studio_gui._SCENE_TEXTURE, studio_gui._SCENE_TEXTURE]
    assert ws._canvas_fast is False
    assert ws._canvas_scale == 1.0
    assert ws._canvas_texture == studio_gui._SCENE_TEXTURE


def test_upload_canvas_source_has_a_fallback_branch():
    start = GUI_SRC.index("def _upload_canvas(")
    body = GUI_SRC[start:start + 3400]
    marker = "self.dpg.set_value(tag, payload)"
    idx = body.index(marker)
    assert "try:" in body[:idx]
    assert "except Exception:" in body[idx:]
    assert "_canvas_texture = _SCENE_TEXTURE" in body[idx:]


# ---------------------------------------------------------------------------
# Input watchdog
# ---------------------------------------------------------------------------

def test_watchdog_clears_a_stale_gesture_even_when_physical_button_is_stuck():
    # Physical state stuck DOWN is the case the old reconciliation could not
    # heal: its "not left" branch never ran and no press edge ever re-anchored.
    ws = _quiet_ws(left=True)
    ws._last_input_at = time.perf_counter() - studio_gui._GESTURE_STALE_S - 1.0
    ws._reconcile_input_state()
    # The stale anchor is gone; the forced press edge re-arms the next gesture.
    assert ws._drag_pos is None
    assert ws._drag_anchor_pending is True
    assert ws._gizmo_drag is None
    assert ws._splitter_drag is None
    assert ws._camera_pan_mode is False


def test_watchdog_refreshes_timestamp_when_input_is_pending():
    ws = _quiet_ws(left=True)
    ws._mouse_move_pending = True
    before = time.perf_counter()
    ws._reconcile_input_state()
    assert ws._last_input_at >= before
    assert ws._drag_pos == (12.0, 34.0)  # fresh gesture is left alone


def test_watchdog_does_not_fire_without_a_timestamp():
    ws = _quiet_ws(left=False)
    ws._last_input_at = 0.0
    ws._reconcile_input_state()
    # Reconciliation still heals via the physical release; the watchdog itself
    # must not fire on a bare workspace that never recorded an input event.
    assert ws._last_input_at == 0.0


def test_watchdog_uses_pending_flags_not_callbacks():
    # No callback needs to be changed: reconcile() sees the queued requests
    # before pump() consumes them.
    start = GUI_SRC.index("def _reconcile_input_state(")
    body = GUI_SRC[start:start + 5000]
    assert "_last_input_at = time.perf_counter()" in body
    assert "_GESTURE_STALE_S" in body
    assert body.index("inputs_pending") < body.index("stale_gesture")


def test_pan_camera_marks_interacting_only_once():
    start = GUI_SRC.index("def _pan_camera(")
    end = GUI_SRC.find("    def ", start + 20)
    body = GUI_SRC[start:end if end > 0 else start + 4000]
    assert body.count("self._mark_interacting()") == 1
