"""T15 GUI fix #1: continuous, non-collinear orbit-camera up vector.

The old ``_UP_SWITCH_PITCH`` binary switch changed camera roll in one frame
when a drag crossed the threshold. These tests are written against the
observable contract (camera basis across the whole reachable yaw/pitch grid),
not against the implementation, so a reintroduced threshold or an
un-orthogonalised Z->Y blend turns them red.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui  # noqa: E402


YAWS = np.linspace(-np.pi, np.pi, 49)
PITCHES = np.linspace(-1.4, 1.4, 29)


def _basis(yaw: float, pitch: float):
    direction = studio_gui._scene_view_direction(yaw, pitch)
    up = studio_gui._scene_camera_up(yaw, pitch)
    return direction, up


def test_up_is_unit_and_never_collinear_over_yaw_pitch_grid():
    """Grid probe: max |dot(view, up)| must stay well below 0.9."""
    worst = 0.0
    for yaw in YAWS:
        for pitch in PITCHES:
            direction, up = _basis(yaw, pitch)
            assert float(np.linalg.norm(up)) == pytest.approx(1.0, abs=1e-9)
            worst = max(worst, abs(float(direction @ up)))
    assert worst < 0.9, f"up aligned with the view axis at worst dot={worst:.4f}"
    assert worst < 1e-9, "Gram-Schmidt must make the axes orthogonal exactly"


def test_up_is_continuous_across_the_old_switch_threshold():
    """No binary jump: neighbouring frames differ by a small, bounded amount."""
    for yaw in (-np.pi, -1.2, -0.85, 0.0, 0.4, 1.57, np.pi):
        pitches = np.linspace(-1.4, 1.4, 1401)
        ups = np.array([studio_gui._scene_camera_up(yaw, p) for p in pitches])
        steps = np.linalg.norm(np.diff(ups, axis=0), axis=1)
        assert float(steps.max()) < 0.02, (
            f"up jumped at yaw={yaw:.3f} (max step {float(steps.max()):.4f})"
        )


def test_up_is_continuous_during_a_full_yaw_sweep_at_the_pole():
    """A pure yaw rotation at |pitch|=1.4 must not flip the up axis either."""
    for pitch in (-1.4, -1.001, 0.0, 1.001, 1.4):
        yaws = np.linspace(-np.pi, np.pi, 1401)
        ups = np.array([studio_gui._scene_camera_up(y, pitch) for y in yaws])
        steps = np.linalg.norm(np.diff(ups, axis=0), axis=1)
        assert float(steps.max()) < 0.02, (
            f"up jumped at pitch={pitch:.3f} (max step {float(steps.max()):.4f})"
        )


def test_set_scene_camera_never_rebuilds_renderer_and_keeps_up_clean():
    """The real method, driven through 40 rotating frames with a fake renderer."""
    black = np.zeros((2, 2, 3), np.uint8)

    class _RotatingRenderer:
        def __init__(self):
            self.scene = types.SimpleNamespace()
            self.cameras = []

        def setup_camera(self, *_args):
            self.cameras.append(tuple(_args))

        def render_to_image(self):
            return black

    created = {"n": 0}

    def factory(_w, _h):
        created["n"] += 1
        return _RotatingRenderer()

    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.rendering = types.SimpleNamespace(OffscreenRenderer=factory)
    ws.renderer = factory(960, 600)
    ws.scene = ws.renderer.scene
    ws._populate_scene = lambda: None
    ws._last_good_scene = None
    ws._renderer_rebuilds = 0
    ws._yaw, ws._pitch = -np.pi, -1.4
    ws._center = np.zeros(3)
    ws._distance = 1650.0
    first_renderer = ws.renderer

    previous_up = None
    for frame in range(80):
        ws._yaw = -np.pi + frame * (2.0 * np.pi / 79.0)
        ws._pitch = -1.4 + frame * (2.8 / 79.0)
        ws._set_scene_camera()
        result = ws._safe_render()
        assert isinstance(result, np.ndarray)
        assert ws._renderer_rebuilds == 0
        assert ws.renderer is first_renderer

        _fov, center, eye, up, *_rest = ws.renderer.cameras[-1]
        view = np.asarray(eye, dtype=float) - np.asarray(center, dtype=float)
        view /= np.linalg.norm(view)
        up = np.asarray(up, dtype=float)
        assert abs(float(up @ up) - 1.0) < 1e-6
        assert abs(float(view @ up)) < 0.9
        # Up equals the pure projection, not a threshold-selected constant.
        expected = studio_gui._scene_camera_up(ws._yaw, ws._pitch)
        assert np.allclose(up, expected, atol=1e-9)
        if previous_up is not None:
            # Scale-invariant continuity plus the lead's absolute bound: a
            # binary up switch would be O(1), smooth motion stays under 0.1.
            step = max(2.0 * np.pi / 79.0, 2.8 / 79.0)
            delta = float(np.linalg.norm(up - previous_up))
            assert delta < 3.0 * step
            assert delta < 0.1
        previous_up = up

    assert created["n"] == 1, "exactly one renderer for the whole session"
    assert len(ws.renderer.cameras) == 80
