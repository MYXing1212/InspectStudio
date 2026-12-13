# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T51 -- the ground grid must stay visible against the scene background.

Regression for "background is black, ground is missing".  The old palette put
``grid=(10,11,14)`` under the rendered background ``(16,18,25)``, and the rim
fade multiplied it further to ~``(2,2,3)``.  Filament tone-mapped the result to
black, so the ground plane disappeared.  These tests pin the fix with a
headless Open3D geometry check (no renderer / GPU read-back required).
"""

from __future__ import annotations

import numpy as np
import pytest

from sim import studio_gui

o3d = pytest.importorskip("open3d")


def _bg_linear() -> np.ndarray:
    return np.asarray(studio_gui._SCENE_BG_RGB, dtype=float) / 255.0


def test_grid_lines_are_above_background():
    grid = studio_gui._grid_lineset(o3d)
    colors = np.asarray(grid.colors)
    assert colors.ndim == 2 and colors.shape[1] == 3
    assert len(colors) > 0
    # Every line, including the faded rim, must beat the background in the
    # linear space the shader receives -- otherwise it tone-maps to black.
    floor = _bg_linear()
    assert np.all(colors > floor), (
        f"grid lines darker than background: min={colors.min(axis=0)}, "
        f"bg={floor}"
    )


def test_grid_rim_stays_visible():
    """The farthest points must not be crushed toward pure black."""
    grid = studio_gui._grid_lineset(o3d)
    colors = np.asarray(grid.colors)
    rim = colors.min(axis=0)
    # A visible rim needs a clear margin over the background; the old 0.22
    # fade floor collapsed it to within noise of the background.
    assert np.all(rim >= _bg_linear() * 1.25), (
        f"rim too dark: {rim} vs bg {_bg_linear()}"
    )


def test_axis_lines_brighter_than_grid():
    """The two through-origin axes still read as a step above the lattice."""
    from sim import studio_ui

    assert tuple(studio_ui.PALETTE["grid_axis"]) > tuple(studio_ui.PALETTE["grid"])
    grid = studio_gui._grid_lineset(o3d)
    colors = np.asarray(grid.colors)
    # The brightest lines are the axes; assert they clear the base by a margin.
    assert colors.max() > colors.min() * 1.5
