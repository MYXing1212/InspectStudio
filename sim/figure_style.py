# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Appearance presets shared by the live 3D viewport and exported figures.

The Studio paints its chrome on one dark ramp; only the 3D canvas background
and its ground grid are user-selectable.  Keeping the presets in one pure-data
module lets three consumers agree without importing the GUI:

* ``sim.studio_gui`` applies ``background_rgba`` / ``grid_rgb`` /
  ``grid_axis_rgb`` to the live Open3D scene;
* ``sim.paper_figures`` draws the same background, grid and text tiers into
  exported publication figures;
* ``sim.studio_state`` validates ``scene_bg`` action values.

No third-party imports: this module is imported by the state layer, which is
kept free of GUI and imaging dependencies.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

__all__ = [
    "SCENE_THEME_NAMES",
    "DEFAULT_SCENE_THEME",
    "SCENE_THEMES",
    "normalize_scene_theme",
    "scene_theme",
    "scene_background_rgba",
    "grid_colors",
    "figure_palette",
]

DEFAULT_SCENE_THEME = "dark"
SCENE_THEME_NAMES: Tuple[str, ...] = ("dark", "light", "white")

#: Light-background series palette (matplotlib tab10 subset, readable on white
#: paper and print).  Order is stable: feature 0 is red, feature 1 green, ...
_LIGHT_SERIES: Tuple[Tuple[int, int, int], ...] = (
    (214, 39, 40),
    (44, 160, 44),
    (148, 103, 189),
    (31, 119, 180),
    (255, 127, 14),
    (23, 190, 207),
    (188, 189, 34),
    (140, 86, 75),
)

#: Dark-background series palette: the same hues lifted for contrast against
#: near-black (checked to stay distinguishable from the grid and each other).
_DARK_SERIES: Tuple[Tuple[int, int, int], ...] = (
    (255, 99, 97),
    (95, 211, 120),
    (186, 140, 255),
    (86, 156, 255),
    (255, 170, 74),
    (70, 210, 220),
    (240, 214, 90),
    (214, 160, 130),
)

SCENE_THEMES: Dict[str, Dict[str, Any]] = {
    "dark": {
        "label": "深色",
        "is_light": False,
        # Live OffscreenRenderer background (RGBA floats).  Matches the
        # historical Studio canvas colour (renders ~ (10, 14, 23)).
        "background_rgba": (0.055, 0.062, 0.082, 1.0),
        "background_rgb": (14, 16, 21),
        "grid_rgb": (42, 52, 64),
        "grid_axis_rgb": (78, 92, 110),
        "panel_rgb": (24, 29, 36),
        "panel_alt_rgb": (32, 38, 47),
        "border_rgb": (56, 65, 76),
        "text_rgb": (228, 234, 242),
        "muted_rgb": (150, 161, 175),
        "mesh_rgb": (150, 160, 175),
        "mesh_ghost_rgb": (122, 134, 150),
        "accent_rgb": (86, 156, 255),
        "ok_rgb": (95, 211, 120),
        "warn_rgb": (245, 176, 66),
        "error_rgb": (239, 98, 86),
        "series": _DARK_SERIES,
    },
    "light": {
        "label": "浅灰",
        "is_light": True,
        # Light neutral canvas for screenshots and slide decks.  Grid lines are
        # darker than the background so the reference plane stays visible.
        "background_rgba": (0.80, 0.83, 0.87, 1.0),
        "background_rgb": (236, 240, 244),
        "grid_rgb": (158, 168, 182),
        "grid_axis_rgb": (112, 124, 140),
        "panel_rgb": (250, 251, 253),
        "panel_alt_rgb": (240, 243, 247),
        "border_rgb": (198, 207, 217),
        "text_rgb": (28, 36, 46),
        "muted_rgb": (88, 99, 113),
        "mesh_rgb": (148, 158, 172),
        "mesh_ghost_rgb": (170, 179, 192),
        "accent_rgb": (31, 108, 201),
        "ok_rgb": (36, 148, 74),
        "warn_rgb": (190, 124, 16),
        "error_rgb": (196, 52, 42),
        "series": _LIGHT_SERIES,
    },
    "white": {
        "label": "白底",
        "is_light": True,
        "background_rgba": (1.0, 1.0, 1.0, 1.0),
        "background_rgb": (255, 255, 255),
        "grid_rgb": (198, 206, 216),
        "grid_axis_rgb": (142, 153, 168),
        "panel_rgb": (255, 255, 255),
        "panel_alt_rgb": (246, 248, 251),
        "border_rgb": (206, 214, 223),
        "text_rgb": (24, 30, 38),
        "muted_rgb": (96, 107, 121),
        "mesh_rgb": (150, 160, 175),
        "mesh_ghost_rgb": (172, 181, 194),
        "accent_rgb": (31, 108, 201),
        "ok_rgb": (36, 148, 74),
        "warn_rgb": (190, 124, 16),
        "error_rgb": (196, 52, 42),
        "series": _LIGHT_SERIES,
    },
}


def normalize_scene_theme(name: Any) -> str:
    """Canonical theme key; unknown/empty input falls back to ``dark``."""
    key = str(name or "").strip().lower()
    return key if key in SCENE_THEMES else DEFAULT_SCENE_THEME


def scene_theme(name: Any) -> Mapping[str, Any]:
    """Theme mapping for ``name`` (never raises; unknown -> default)."""
    return SCENE_THEMES[normalize_scene_theme(name)]


def scene_background_rgba(name: Any) -> Tuple[float, float, float, float]:
    """RGBA float tuple for ``Open3DScene.set_background``."""
    value = scene_theme(name)["background_rgba"]
    return tuple(float(v) for v in value)  # type: ignore[return-value]


def grid_colors(name: Any) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """``(grid_rgb, axis_rgb)`` for the ground LineSet."""
    theme = scene_theme(name)
    return tuple(theme["grid_rgb"]), tuple(theme["grid_axis_rgb"])  # type: ignore[return-value]


def figure_palette(name: Any) -> Dict[str, Any]:
    """Convenience copy of a theme plus ``name``/``is_light`` for exporters."""
    theme = dict(scene_theme(name))
    theme["name"] = normalize_scene_theme(name)
    return theme
