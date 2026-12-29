# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Publication-style figure export for the Studio (NumPy + Pillow only).

The research papers behind the feature planner and the degeneracy-aware NBV
planner illustrate their results with multi-panel, clean-background figures:
a CAD view with colour-coded feature clusters, candidate viewpoints, planned
viewpoints with the travel path and metric bars.  This module reproduces that
figure grammar for whatever workpiece / planning result the Studio currently
holds, without matplotlib, OpenGL or a display:

* :func:`render_scene_view` -- clean 3D scene illustration (workpiece, robot
  arm, trajectory, stations) with a selectable background and optional grid;
* :func:`render_feature_sheet` -- 2x2 sheet: feature clusters, candidate
  viewpoints, planned viewpoints & path, FMQ feasibility bars;
* :func:`render_method_comparison` -- grouped bar chart of the planning
  methods on the same workpiece and sensor cone;
* :func:`render_observability_figure` -- degeneracy-aware NBV result: selected
  views plus the pose-information eigenvalue spectrum on a log scale;
* :func:`render_schematic` -- the method schematics (framework, clustering,
  candidate viewpoints, measurability determination).

All drawings are deterministic functions of their inputs, use the shared
background themes in :mod:`sim.figure_style`, and are composited with Pillow
(a software orthographic renderer with painter-sorted, two-sided lambert
shading).  No pixel depends on the machine's GPU or window state.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sim import figure_style


__all__ = [
    "FIGURE_KINDS",
    "FIGURE_LABELS",
    "FIGURE_FILES",
    "FigureError",
    "render_scene_view",
    "render_feature_sheet",
    "render_method_comparison",
    "render_observability_figure",
    "render_schematic",
    "render_figure_set",
    "export_figures",
    "main",
]

FIGURE_KINDS: Tuple[str, ...] = (
    "scene",
    "feature",
    "compare",
    "observability",
    "schematic",
)

FIGURE_LABELS: Dict[str, str] = {
    "scene": "场景配图",
    "feature": "特征配图",
    "compare": "方法对比图",
    "observability": "可观性图",
    "schematic": "原理配图",
}

FIGURE_FILES: Dict[str, Tuple[str, ...]] = {
    "scene": ("scene",),
    "feature": ("feature_sheet",),
    "compare": ("method_comparison",),
    "observability": ("observability",),
    "schematic": (
        "framework",
        "clustering",
        "candidate_viewpoints",
        "measurability",
    ),
}

SCHEMATIC_NAMES: Tuple[str, ...] = (
    "framework",
    "clustering",
    "candidate_viewpoints",
    "measurability",
)

LANGUAGE_CHOICES: Tuple[str, ...] = ("en", "zh")


class FigureError(RuntimeError):
    """Raised when a figure cannot be produced from the supplied inputs."""


# ---------------------------------------------------------------------------
# Small localised helpers
# ---------------------------------------------------------------------------
def _t(language: str, english: str, chinese: str) -> str:
    return chinese if str(language).lower().startswith("zh") else english


def _clean_language(language: Any) -> str:
    value = str(language or "en").strip().lower()
    return "zh" if value.startswith("zh") else "en"


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _rgb(color: Sequence[float]) -> Tuple[int, int, int]:
    return (
        max(0, min(255, int(round(float(color[0]))))),
        max(0, min(255, int(round(float(color[1]))))),
        max(0, min(255, int(round(float(color[2]))))),
    )


def _mix(a: Sequence[float], b: Sequence[float], amount: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, float(amount)))
    return _rgb((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t))


def _scale(color: Sequence[float], factor: float) -> Tuple[int, int, int]:
    return _rgb((color[0] * factor, color[1] * factor, color[2] * factor))


# ---------------------------------------------------------------------------
# Fonts and text
# ---------------------------------------------------------------------------
_FONT_CACHE: Dict[Tuple[int, bool], Any] = {}


def _font(size: int, bold: bool = False) -> Any:
    key = (max(6, int(size)), bool(bold))
    cached = _FONT_CACHE.get(key)
    if cached is not None:
        return cached
    windir = os.environ.get("WINDIR", r"C:\Windows")
    if bold:
        names = ("msyhbd.ttc", "simhei.ttf", "msyh.ttc")
    else:
        names = ("msyh.ttc", "simhei.ttf", "msyhbd.ttc")
    candidates = [os.path.join(windir, "Fonts", name) for name in names]
    candidates.extend(
        [
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/System/Library/Fonts/PingFang.ttc",
        ]
    )
    font = None
    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            font = ImageFont.truetype(path, key[0])
            break
        except Exception:  # pragma: no cover - broken font file
            continue
    if font is None:
        try:
            font = ImageFont.load_default(size=key[0])
        except TypeError:  # pragma: no cover - old Pillow
            font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _text(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[float, float],
    text: Any,
    size: int = 14,
    fill: Any = (255, 255, 255),
    bold: bool = False,
    anchor: str = "la",
) -> None:
    draw.text(
        (int(round(xy[0])), int(round(xy[1]))),
        str(text),
        font=_font(size, bold),
        fill=fill,
        anchor=anchor,
    )


def _text_w(draw: ImageDraw.ImageDraw, text: Any, size: int = 14, bold: bool = False) -> float:
    try:
        return float(draw.textlength(str(text), font=_font(size, bold)))
    except Exception:  # pragma: no cover - old Pillow
        return float(len(str(text))) * size * 0.55


def _text_h(size: int) -> float:
    return float(size) * 1.35


def _chip(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[float, float],
    text: Any,
    *,
    fg: Any,
    bg: Any,
    border: Any = None,
    size: int = 12,
    bold: bool = True,
    pad_x: int = 5,
    pad_y: int = 2,
    anchor: str = "lt",
) -> Tuple[float, float, float, float]:
    """Draws a filled label chip and returns its rectangle."""
    label = str(text)
    width = _text_w(draw, label, size, bold) + 2 * pad_x
    height = _text_h(size) + 2 * pad_y
    x, y = float(xy[0]), float(xy[1])
    # anchor: two chars -> horizontal (l/c/r) + vertical (t/m/b)
    if anchor[0] == "c":
        x -= width * 0.5
    elif anchor[0] == "r":
        x -= width
    if anchor[1] == "m":
        y -= height * 0.5
    elif anchor[1] == "b":
        y -= height
    draw.rounded_rectangle(
        [x, y, x + width, y + height],
        radius=4,
        fill=bg,
        outline=border,
        width=1 if border is not None else 0,
    )
    draw.text(
        (x + pad_x, y + height * 0.5),
        label,
        font=_font(size, bold),
        fill=fg,
        anchor="lm",
    )
    return (x, y, x + width, y + height)


# ---------------------------------------------------------------------------
# 2D primitives
# ---------------------------------------------------------------------------
def _dashed_line2d(
    draw: ImageDraw.ImageDraw,
    a: Tuple[float, float],
    b: Tuple[float, float],
    fill: Any,
    width: int = 1,
    dash: float = 7.0,
    gap: float = 5.0,
) -> None:
    x0, y0 = float(a[0]), float(a[1])
    x1, y1 = float(b[0]), float(b[1])
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 1e-6:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    pos = 0.0
    while pos < length:
        end = min(length, pos + dash)
        draw.line(
            [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
            fill=fill,
            width=width,
        )
        pos += dash + gap


def _arrow2d(
    draw: ImageDraw.ImageDraw,
    a: Tuple[float, float],
    b: Tuple[float, float],
    color: Any,
    width: int = 2,
    head: float = 9.0,
) -> None:
    dx, dy = float(b[0]) - float(a[0]), float(b[1]) - float(a[1])
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return
    ux, uy = dx / length, dy / length
    base = (b[0] - ux * head, b[1] - uy * head)
    wing = 0.55 * head
    left = (base[0] - uy * wing, base[1] + ux * wing)
    right = (base[0] + uy * wing, base[1] - ux * wing)
    draw.line([a, base], fill=color, width=width)
    draw.polygon([tuple(b), left, right], fill=color)


def _dashed_polyline2d(
    draw: ImageDraw.ImageDraw,
    points: Sequence[Tuple[float, float]],
    fill: Any,
    width: int = 1,
    dash: float = 7.0,
    gap: float = 5.0,
) -> None:
    for index in range(len(points) - 1):
        _dashed_line2d(draw, points[index], points[index + 1], fill, width, dash, gap)


def _dashed_ellipse(
    draw: ImageDraw.ImageDraw,
    center: Tuple[float, float],
    rx: float,
    ry: float,
    fill: Any,
    width: int = 2,
    segments: int = 120,
    dash_every: int = 2,
) -> None:
    points = []
    for i in range(segments + 1):
        theta = 2.0 * math.pi * i / segments
        points.append((center[0] + rx * math.cos(theta), center[1] + ry * math.sin(theta)))
    for i in range(0, len(points) - 1, dash_every):
        draw.line([points[i], points[i + 1]], fill=fill, width=width)


# ---------------------------------------------------------------------------
# Orthographic 3D projection
# ---------------------------------------------------------------------------
class _Projector:
    """Orthographic projection with an auto-fit rect (paper-style isometric)."""

    def __init__(
        self,
        points: Any,
        rect: Tuple[float, float, float, float],
        *,
        azimuth: float = 38.0,
        elevation: float = 24.0,
        pad: float = 12.0,
        zoom: float = 0.94,
    ) -> None:
        arr = np.asarray(points, dtype=float)
        if arr.size == 0:
            arr = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
        arr = arr.reshape(-1, 3)
        finite = np.all(np.isfinite(arr), axis=1)
        if np.any(finite):
            arr = arr[finite]
        else:
            arr = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
        az = math.radians(float(azimuth))
        el = math.radians(float(elevation))
        eye_dir = np.array(
            [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
            dtype=float,
        )
        forward = -eye_dir
        up_hint = np.array([0.0, 0.0, 1.0])
        if abs(float(forward @ up_hint)) > 0.999:
            up_hint = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, up_hint)
        norm = float(np.linalg.norm(right))
        right = right / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])
        up = np.cross(right, forward)
        self.eye_dir = eye_dir
        self.forward = forward
        self.right = right
        self.up = up
        lo = arr.min(axis=0)
        hi = arr.max(axis=0)
        self.center = 0.5 * (lo + hi)
        corners = np.array(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
            dtype=float,
        )
        rel = corners - self.center
        u = rel @ right
        v = rel @ up
        x0, y0, x1, y1 = (float(v) for v in rect)
        avail_w = max(1.0, x1 - x0 - 2.0 * float(pad))
        avail_h = max(1.0, y1 - y0 - 2.0 * float(pad))
        span_u = max(1e-6, float(u.max() - u.min()))
        span_v = max(1e-6, float(v.max() - v.min()))
        self.scale = max(0.05, min(avail_w / span_u, avail_h / span_v) * float(zoom))
        self.cx = 0.5 * (x0 + x1)
        self.cy = 0.5 * (y0 + y1)
        self.mid_u = 0.5 * float(u.max() + u.min())
        self.mid_v = 0.5 * float(v.max() + v.min())
        self.rect = (x0, y0, x1, y1)

    def project(self, points: Any) -> np.ndarray:
        arr = np.asarray(points, dtype=float)
        single = arr.ndim == 1
        arr = arr.reshape(-1, 3)
        rel = arr - self.center
        u = rel @ self.right - self.mid_u
        v = rel @ self.up - self.mid_v
        xy = np.column_stack((self.cx + u * self.scale, self.cy - v * self.scale))
        return xy[0] if single else xy

    def depth(self, points: Any) -> np.ndarray:
        arr = np.asarray(points, dtype=float).reshape(-1, 3)
        depth = (arr - self.center) @ self.eye_dir
        return depth


def _bounds_points(*groups: Any) -> np.ndarray:
    """Stacks finite (N, 3) point groups for projection fitting."""
    collected: List[np.ndarray] = []
    for group in groups:
        if group is None:
            continue
        arr = np.asarray(group, dtype=float)
        if arr.size == 0:
            continue
        arr = arr.reshape(-1, 3)
        finite = np.all(np.isfinite(arr), axis=1)
        if np.any(finite):
            collected.append(arr[finite])
    if not collected:
        return np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    return np.vstack(collected)


# ---------------------------------------------------------------------------
# Software 3D primitives
# ---------------------------------------------------------------------------
_KEY_LIGHT = np.array([0.35, -0.45, 0.82], dtype=float)
_KEY_LIGHT = _KEY_LIGHT / np.linalg.norm(_KEY_LIGHT)
_FILL_LIGHT = np.array([-0.55, 0.35, 0.45], dtype=float)
_FILL_LIGHT = _FILL_LIGHT / np.linalg.norm(_FILL_LIGHT)


def _parse_mesh(vertices: Any, triangles: Any) -> Tuple[np.ndarray, np.ndarray]:
    try:
        verts = np.asarray(vertices, dtype=float)
        tris = np.asarray(triangles, dtype=int)
    except (TypeError, ValueError):
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
    if verts.size == 0 or tris.size == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
    if verts.ndim != 2 or verts.shape[1] != 3:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
    if tris.ndim == 1 and tris.size % 3 == 0:
        tris = tris.reshape(-1, 3)
    if tris.ndim != 2 or tris.shape[1] != 3:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
    finite = np.all(np.isfinite(verts), axis=1)
    in_range = np.all((tris >= 0) & (tris < len(verts)), axis=1)
    # Clip before indexing: out-of-range rows are about to be dropped, but
    # NumPy still evaluates the vertex finite mask for every row.
    safe = np.clip(tris, 0, len(verts) - 1)
    valid = in_range & finite[safe[:, 0]] & finite[safe[:, 1]] & finite[safe[:, 2]]
    if not np.all(valid):
        tris = tris[valid]
    # Drop unreferenced invalid rows only if needed; keeping indices valid is
    # enough because non-finite vertices simply do not exist in valid tris.
    return verts, tris


def _draw_mesh(
    image: Image.Image,
    proj: _Projector,
    vertices: Any,
    triangles: Any,
    base_rgb: Sequence[float],
    *,
    alpha: float = 1.0,
    max_triangles: int = 4500,
    ambient: float = 0.50,
) -> None:
    """Draws a triangulated mesh with two-sided Lambert shading (painter)."""
    verts, tris = _parse_mesh(vertices, triangles)
    if len(verts) == 0 or len(tris) == 0:
        return
    if len(tris) > int(max_triangles):
        index = np.linspace(0, len(tris) - 1, int(max_triangles)).astype(int)
        tris = tris[np.unique(index)]
    a = verts[tris[:, 0]]
    b = verts[tris[:, 1]]
    c = verts[tris[:, 2]]
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    keep = lengths > 1e-9
    if not np.any(keep):
        return
    tris = tris[keep]
    a, b, c = a[keep], b[keep], c[keep]
    normals = normals[keep] / lengths[keep][:, None]
    facing = normals @ proj.eye_dir
    normals = np.where((facing < 0.0)[:, None], -normals, normals)
    key = np.maximum(0.0, normals @ _KEY_LIGHT)
    fill = np.maximum(0.0, normals @ _FILL_LIGHT)
    shade = np.clip(float(ambient) + 0.62 * key + 0.18 * fill, 0.0, 1.25)
    uv = proj.project(verts)
    centroids = (a + b + c) / 3.0
    order = np.argsort(proj.depth(centroids))  # far -> near
    base = _rgb(base_rgb)
    alpha_i = max(0, min(255, int(round(float(alpha) * 255.0))))
    if alpha_i >= 255:
        draw = ImageDraw.Draw(image)
        for i in order:
            tri = tris[i]
            s = float(shade[i])
            color = (
                max(0, min(255, int(base[0] * s))),
                max(0, min(255, int(base[1] * s))),
                max(0, min(255, int(base[2] * s))),
            )
            draw.polygon(
                (
                    (float(uv[tri[0]][0]), float(uv[tri[0]][1])),
                    (float(uv[tri[1]][0]), float(uv[tri[1]][1])),
                    (float(uv[tri[2]][0]), float(uv[tri[2]][1])),
                ),
                fill=color,
            )
        return
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for i in order:
        tri = tris[i]
        s = float(shade[i])
        color = (
            max(0, min(255, int(base[0] * s))),
            max(0, min(255, int(base[1] * s))),
            max(0, min(255, int(base[2] * s))),
            alpha_i,
        )
        draw.polygon(
            (
                (float(uv[tri[0]][0]), float(uv[tri[0]][1])),
                (float(uv[tri[1]][0]), float(uv[tri[1]][1])),
                (float(uv[tri[2]][0]), float(uv[tri[2]][1])),
            ),
            fill=color,
        )
    composite = Image.alpha_composite(image.convert("RGBA"), layer)
    image.paste(composite.convert("RGB"))


def _draw_points(
    draw: ImageDraw.ImageDraw,
    proj: _Projector,
    points: Any,
    colors: Any,
    *,
    radius: float = 3.8,
    outline: Any = None,
    outline_width: float = 1.2,
) -> None:
    arr = np.asarray(points, dtype=float)
    if arr.size == 0:
        return
    arr = arr.reshape(-1, 3)
    finite = np.all(np.isfinite(arr), axis=1)
    if not np.any(finite):
        return
    arr = arr[finite]
    xy = proj.project(arr)
    depth = proj.depth(arr)
    order = np.argsort(depth)
    if isinstance(colors, (list, tuple)) and colors and isinstance(colors[0], (list, tuple, np.ndarray)):
        color_row: Optional[List[Tuple[int, int, int]]] = [_rgb(item) for item in colors]
    else:
        color_row = None
        single = _rgb(colors)
    rad = np.asarray(radius, dtype=float)
    for i in order:
        x, y = float(xy[i][0]), float(xy[i][1])
        r = float(rad[i]) if rad.ndim else float(rad)
        if r <= 0.2:
            continue
        color = color_row[i % len(color_row)] if color_row is not None else single
        if outline is not None:
            ow = float(outline_width)
            draw.ellipse(
                [x - r - ow, y - r - ow, x + r + ow, y + r + ow],
                fill=outline,
            )
        draw.ellipse([x - r, y - r, x + r, y + r], fill=color)


def _draw_polyline(
    draw: ImageDraw.ImageDraw,
    proj: _Projector,
    points: Any,
    color: Any,
    *,
    width: int = 2,
    dashed: bool = False,
    dash: float = 9.0,
    gap: float = 6.0,
) -> None:
    arr = np.asarray(points, dtype=float)
    if arr.size == 0:
        return
    arr = arr.reshape(-1, 3)
    finite = np.all(np.isfinite(arr), axis=1)
    arr = arr[finite]
    if len(arr) < 2:
        return
    xy = proj.project(arr)
    if not dashed:
        draw.line([(float(p[0]), float(p[1])) for p in xy], fill=color, width=width, joint="curve")
        return
    for index in range(len(xy) - 1):
        _dashed_line2d(
            draw,
            (float(xy[index][0]), float(xy[index][1])),
            (float(xy[index + 1][0]), float(xy[index + 1][1])),
            color,
            width=width,
            dash=dash,
            gap=gap,
        )


def _frustum_points(
    eye: Sequence[float],
    target: Sequence[float],
    fov_w_deg: float,
    fov_h_deg: float,
    depth_mm: float,
) -> Tuple[np.ndarray, Tuple[Tuple[int, int], ...]]:
    eye_v = np.asarray(eye, dtype=float).reshape(3)
    target_v = np.asarray(target, dtype=float).reshape(3)
    delta = target_v - eye_v
    dist = float(np.linalg.norm(delta))
    if dist < 1e-9:
        forward = np.array([0.0, 0.0, -1.0])
    else:
        forward = delta / dist
    up_hint = np.array([0.0, 0.0, 1.0])
    if abs(float(forward @ up_hint)) > 0.98:
        up_hint = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up_hint)
    norm = float(np.linalg.norm(right))
    right = right / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])
    up = np.cross(right, forward)
    depth = max(1.0, float(depth_mm))
    face = eye_v + forward * depth
    hw = math.tan(math.radians(max(1.0, float(fov_w_deg))) * 0.5) * depth
    hh = math.tan(math.radians(max(1.0, float(fov_h_deg))) * 0.5) * depth
    corners = [
        face - right * hw - up * hh,
        face + right * hw - up * hh,
        face + right * hw + up * hh,
        face - right * hw + up * hh,
    ]
    points = np.vstack([eye_v.reshape(1, 3), *[corner.reshape(1, 3) for corner in corners]])
    edges = (
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 1),
    )
    return points, edges


def _draw_camera(
    draw: ImageDraw.ImageDraw,
    proj: _Projector,
    eye: Sequence[float],
    target: Sequence[float],
    color: Any,
    *,
    fov_w: float = 45.0,
    fov_h: float = 30.0,
    depth_mm: Optional[float] = None,
    width: int = 2,
    outline: Any = None,
    fill: Any = None,
) -> Tuple[float, float]:
    """Draws one camera frustum glyph; returns the projected eye position."""
    eye_v = np.asarray(eye, dtype=float).reshape(3)
    target_v = np.asarray(target, dtype=float).reshape(3)
    dist = float(np.linalg.norm(target_v - eye_v))
    depth = float(depth_mm) if depth_mm is not None else max(16.0, 0.12 * dist)
    points, edges = _frustum_points(eye_v, target_v, fov_w, fov_h, depth)
    uv = proj.project(points)
    if fill is not None:
        draw.polygon(
            [(float(uv[k][0]), float(uv[k][1])) for k in (1, 2, 3, 4)],
            fill=fill,
        )
    if outline is not None:
        for i, j in edges:
            draw.line(
                [(float(uv[i][0]), float(uv[i][1])), (float(uv[j][0]), float(uv[j][1]))],
                fill=outline,
                width=width + 2,
            )
    for i, j in edges:
        draw.line(
            [(float(uv[i][0]), float(uv[i][1])), (float(uv[j][0]), float(uv[j][1]))],
            fill=color,
            width=width,
        )
    ex, ey = float(uv[0][0]), float(uv[0][1])
    draw.ellipse([ex - 3, ey - 3, ex + 3, ey + 3], fill=color, outline=outline)
    return ex, ey


def _draw_ground_grid(
    image: Image.Image,
    proj: _Projector,
    bounds_points: np.ndarray,
    palette: Mapping[str, Any],
    *,
    alpha: int = 110,
    max_lines: int = 26,
) -> None:
    arr = np.asarray(bounds_points, dtype=float).reshape(-1, 3)
    if len(arr) == 0:
        return
    lo = arr.min(axis=0)
    hi = arr.max(axis=0)
    span = max(float(hi[0] - lo[0]), float(hi[1] - lo[1]), 1.0)
    half = span * 0.72 + 20.0
    cx, cy = 0.5 * float(lo[0] + hi[0]), 0.5 * float(lo[1] + hi[1])
    step = max(10.0, span / 8.0)
    if 2 * half / step > max_lines:
        step = (2 * half) / max_lines
    z = min(0.0, float(lo[2])) - 1e-3
    start_x = math.floor((cx - half) / step) * step
    start_y = math.floor((cy - half) / step) * step
    xs = np.arange(start_x, cx + half + step * 0.5, step)
    ys = np.arange(start_y, cy + half + step * 0.5, step)
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    grid_rgb = tuple(int(v) for v in palette["grid_rgb"])
    axis_rgb = tuple(int(v) for v in palette["grid_axis_rgb"])
    grid_rgba = (grid_rgb[0], grid_rgb[1], grid_rgb[2], int(alpha))
    axis_rgba = (axis_rgb[0], axis_rgb[1], axis_rgb[2], min(255, int(alpha) + 60))
    y_lo, y_hi = cy - half, cy + half
    x_lo, x_hi = cx - half, cx + half
    for value in xs:
        a = proj.project([float(value), y_lo, z])
        b = proj.project([float(value), y_hi, z])
        color = axis_rgba if abs(float(value)) < 1e-6 else grid_rgba
        draw.line([(float(a[0]), float(a[1])), (float(b[0]), float(b[1]))], fill=color, width=1)
    for value in ys:
        a = proj.project([x_lo, float(value), z])
        b = proj.project([x_hi, float(value), z])
        color = axis_rgba if abs(float(value)) < 1e-6 else grid_rgba
        draw.line([(float(a[0]), float(a[1])), (float(b[0]), float(b[1]))], fill=color, width=1)
    composite = Image.alpha_composite(image.convert("RGBA"), layer)
    image.paste(composite.convert("RGB"))


def _draw_axes(
    draw: ImageDraw.ImageDraw,
    proj: _Projector,
    origin: Tuple[float, float],
    size: float,
    palette: Mapping[str, Any],
    *,
    font_size: int = 12,
) -> None:
    is_light = bool(palette.get("is_light"))
    entries = (
        (np.array([1.0, 0.0, 0.0]), "X", (196, 52, 42) if is_light else (255, 112, 96)),
        (np.array([0.0, 1.0, 0.0]), "Y", (38, 138, 66) if is_light else (112, 220, 132)),
        (np.array([0.0, 0.0, 1.0]), "Z", (40, 100, 196) if is_light else (112, 172, 255)),
    )
    ox, oy = float(origin[0]), float(origin[1])
    for vector, label, color in entries:
        su = float(vector @ proj.right)
        sv = float(vector @ proj.up)
        length = math.hypot(su, sv)
        if length < 1e-6:
            continue
        ex = ox + su / length * float(size)
        ey = oy - sv / length * float(size)
        draw.line([(ox, oy), (ex, ey)], fill=color, width=2)
        draw.ellipse([ex - 2, ey - 2, ex + 2, ey + 2], fill=color)
        _text(draw, (ex + 3, ey), label, font_size, color, True, anchor="lm")


def _draw_legend(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    entries: Sequence[Tuple[str, Any, str]],
    palette: Mapping[str, Any],
    *,
    font_size: int = 12,
    title: str = "",
    background: bool = True,
    anchor: str = "lt",
) -> Tuple[float, float]:
    if not entries and not title:
        return (x, y)
    row_h = font_size + 8
    swatch_w = 22
    pad = 8
    widths = [_text_w(draw, label, font_size) for _style, _color, label in entries]
    if title:
        widths.append(_text_w(draw, title, font_size, True))
    box_w = max(widths or [10.0]) + swatch_w + 2 * pad
    rows = len(entries) + (1 if title else 0)
    box_h = rows * row_h + 2 * pad - 4
    cx, cy = float(x), float(y)
    if anchor[0] == "r":
        cx -= box_w
    elif anchor[0] == "c":
        cx -= box_w * 0.5
    if anchor[1] == "b":
        cy -= box_h
    elif anchor[1] == "m":
        cy -= box_h * 0.5
    if background:
        draw.rounded_rectangle(
            [cx, cy, cx + box_w, cy + box_h],
            radius=6,
            fill=palette["panel_rgb"],
            outline=palette["border_rgb"],
            width=1,
        )
    cursor = cy + pad
    if title:
        _text(draw, (cx + pad, cursor), title, font_size, palette["text_rgb"], True)
        cursor += row_h
    mid_x = cx + pad + swatch_w * 0.5
    for style, color, label in entries:
        rgb = _rgb(color)
        mid_y = cursor + row_h * 0.5 - 1
        if style == "dot":
            draw.ellipse(
                [mid_x - 4, mid_y - 4, mid_x + 4, mid_y + 4],
                fill=rgb,
                outline=palette["background_rgb"],
            )
        elif style == "line":
            draw.line([(mid_x - 9, mid_y), (mid_x + 9, mid_y)], fill=rgb, width=3)
        elif style == "dash":
            _dashed_line2d(draw, (mid_x - 9, mid_y), (mid_x + 9, mid_y), rgb, width=2, dash=5, gap=3)
        elif style == "box":
            draw.rectangle(
                [mid_x - 6, mid_y - 5, mid_x + 6, mid_y + 5],
                fill=rgb,
                outline=palette["border_rgb"],
            )
        elif style == "camera":
            pts = [
                (mid_x - 8, mid_y - 5),
                (mid_x + 8, mid_y - 5),
                (mid_x + 5, mid_y + 5),
                (mid_x - 5, mid_y + 5),
            ]
            draw.polygon(pts, fill=_mix(rgb, palette["panel_rgb"], 0.55), outline=rgb)
            draw.line([(mid_x - 8, mid_y - 5), (mid_x, mid_y - 11)], fill=rgb, width=2)
            draw.line([(mid_x + 8, mid_y - 5), (mid_x, mid_y - 11)], fill=rgb, width=2)
        _text(
            draw,
            (cx + pad + swatch_w + 4, mid_y),
            label,
            font_size,
            palette["text_rgb"],
            anchor="lm",
        )
        cursor += row_h
    return (cx + box_w, cy + box_h)


def _panel_caption(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    tag: str,
    text: str,
    palette: Mapping[str, Any],
    *,
    font_size: int = 16,
) -> None:
    _text(draw, (x, y), tag, font_size, palette["accent_rgb"], True)
    offset = _text_w(draw, tag, font_size, True) + 6
    _text(draw, (x + offset, y), text, font_size, palette["text_rgb"], True)


# ---------------------------------------------------------------------------
# Payload extraction
# ---------------------------------------------------------------------------
def _workpiece_mapping(source: Any) -> Mapping[str, Any]:
    if not isinstance(source, Mapping):
        return {}
    dataset = source.get("scene_dataset")
    if isinstance(dataset, Mapping) and isinstance(dataset.get("workpiece"), Mapping):
        return dataset["workpiece"]
    if "vertices" in source:
        return source
    return {}


def _obstacles_of(payload: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    dataset = payload.get("scene_dataset")
    if not isinstance(dataset, Mapping):
        return []
    obstacles = dataset.get("obstacles")
    if not isinstance(obstacles, (list, tuple)):
        return []
    return [item for item in obstacles if isinstance(item, Mapping)]


def _path_and_stations(payload: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    path: List[List[float]] = []
    stations: List[List[float]] = []
    trajectory = payload.get("trajectory_payload")
    if not isinstance(trajectory, Mapping):
        trajectory = {}
    waypoints = trajectory.get("waypoints")
    for waypoint in waypoints if isinstance(waypoints, (list, tuple)) else []:
        if not isinstance(waypoint, Mapping):
            continue
        pose = waypoint.get("sensor_pose")
        if not isinstance(pose, Mapping):
            continue
        try:
            point = [float(v) for v in (pose.get("position_mm") or [])[:3]]
        except (TypeError, ValueError):
            continue
        if len(point) != 3 or not all(math.isfinite(v) for v in point):
            continue
        path.append(point)
        if waypoint.get("is_measurement"):
            stations.append(point)
    if not path:
        raw_stations = payload.get("station_link_frames")
        for station in raw_stations if isinstance(raw_stations, (list, tuple)) else []:
            if not isinstance(station, (list, tuple)) or not station:
                continue
            origin = _matrix_origin(station[-1])
            if origin is None:
                continue
            point = [float(v) for v in origin]
            path.append(point)
            stations.append(point)
    return (
        np.asarray(path, dtype=float).reshape(-1, 3) if path else np.zeros((0, 3)),
        np.asarray(stations, dtype=float).reshape(-1, 3) if stations else np.zeros((0, 3)),
    )


def _matrix_origin(matrix: Any) -> Optional[np.ndarray]:
    try:
        arr = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.shape == (4, 4):
        origin = arr[:3, 3]
    elif arr.size == 16:
        origin = arr.reshape(4, 4)[:3, 3]
    else:
        return None
    if not np.all(np.isfinite(origin)):
        return None
    return origin


def _arm_skeleton(payload: Mapping[str, Any]) -> np.ndarray:
    """Link-frame origins for the illustrated robot pose (first station)."""
    for key in ("station_link_frames",):
        stations = payload.get(key)
        if not isinstance(stations, (list, tuple)) or not stations:
            continue
        frames: Any = stations[0]
        if isinstance(frames, (list, tuple)) and frames and not isinstance(frames[0], (list, tuple)):
            frames = frames[-1]
        origins = []
        for matrix in frames if isinstance(frames, (list, tuple)) else []:
            origin = _matrix_origin(matrix)
            if origin is not None:
                origins.append(origin)
        if origins:
            return np.vstack(origins)
    timeline = payload.get("simulation_timeline")
    if isinstance(timeline, Mapping):
        frames = timeline.get("frames")
        if isinstance(frames, (list, tuple)):
            for frame in frames:
                if not isinstance(frame, Mapping):
                    continue
                origins = []
                link_frames = frame.get("link_frames")
                for matrix in link_frames if isinstance(link_frames, (list, tuple)) else []:
                    origin = _matrix_origin(matrix)
                    if origin is not None:
                        origins.append(origin)
                if origins:
                    return np.vstack(origins)
    return np.zeros((0, 3))


# ---------------------------------------------------------------------------
# 1. Clean 3D scene illustration
# ---------------------------------------------------------------------------
def render_scene_view(
    payload: Optional[Mapping[str, Any]] = None,
    *,
    workpiece: Optional[Mapping[str, Any]] = None,
    theme: str = "white",
    grid: bool = False,
    language: str = "en",
    width: int = 1400,
    height: int = 900,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    azimuth: float = 38.0,
    elevation: float = 24.0,
    show_arm: bool = True,
    show_obstacles: bool = True,
) -> Image.Image:
    """Clean scene illustration with a selectable theme and optional grid."""
    lang = _clean_language(language)
    pal = figure_style.figure_palette(theme)
    payload_map = _mapping(payload)
    workpiece_map = _mapping(workpiece) if workpiece is not None else _workpiece_mapping(payload_map)
    verts, tris = _parse_mesh(workpiece_map.get("vertices"), workpiece_map.get("triangles"))
    if len(verts) == 0 and not _obstacles_of(payload_map):
        raise FigureError("scene figure needs a workpiece mesh or obstacles")
    obstacles = _obstacles_of(payload_map) if show_obstacles else []
    path, stations = _path_and_stations(payload_map)
    arm = _arm_skeleton(payload_map) if show_arm else np.zeros((0, 3))

    sample = [verts[:: max(1, len(verts) // 300)]] if len(verts) else []
    for obstacle in obstacles:
        ov = np.asarray(obstacle.get("vertices") or [], dtype=float).reshape(-1, 3)
        if len(ov):
            sample.append(ov[:: max(1, len(ov) // 150)])
    if len(path):
        sample.append(path)
    if len(stations):
        sample.append(stations)
    if len(arm):
        sample.append(arm)
    bounds_pts = _bounds_points(*sample)

    margin = 26
    header_h = 74 if title or subtitle else 22
    footer_h = 46
    rect = (margin, margin + header_h, width - margin, height - margin - footer_h)
    proj = _Projector(bounds_pts, rect, azimuth=azimuth, elevation=elevation, pad=18.0)
    image = Image.new("RGB", (int(width), int(height)), pal["background_rgb"])
    if grid:
        _draw_ground_grid(image, proj, bounds_pts, pal, alpha=120 if pal["is_light"] else 100)
    draw = ImageDraw.Draw(image)

    for obstacle in obstacles:
        ov, ot = _parse_mesh(obstacle.get("vertices"), obstacle.get("triangles"))
        if len(ov):
            _draw_mesh(
                image,
                proj,
                ov,
                ot,
                _mix(pal["mesh_rgb"], pal["background_rgb"], 0.45),
                alpha=0.72,
            )
    draw = ImageDraw.Draw(image)

    if len(arm) >= 2:
        _draw_polyline(draw, proj, arm, pal["muted_rgb"], width=7)
        _draw_polyline(draw, proj, arm, pal["text_rgb"], width=3)
        joints = proj.project(arm)
        for x, y in joints:
            draw.ellipse(
                [float(x) - 4, float(y) - 4, float(x) + 4, float(y) + 4],
                fill=pal["accent_rgb"],
                outline=pal["background_rgb"],
            )
    if len(verts):
        _draw_mesh(image, proj, verts, tris, pal["mesh_rgb"], alpha=0.94)
        draw = ImageDraw.Draw(image)
    if len(path) >= 2:
        _draw_polyline(draw, proj, path, _mix(pal["accent_rgb"], pal["background_rgb"], 0.15), width=3)
    if len(stations):
        xy = proj.project(stations)
        for index, (x, y) in enumerate(xy):
            x, y = float(x), float(y)
            draw.ellipse(
                [x - 6, y - 6, x + 6, y + 6],
                fill=pal["ok_rgb"],
                outline=pal["background_rgb"],
                width=2,
            )
            if len(stations) <= 16:
                _chip(
                    draw,
                    (x + 9, y - 9),
                    f"S{index + 1}",
                    fg=pal["panel_rgb"] if pal["is_light"] else pal["background_rgb"],
                    bg=pal["ok_rgb"],
                    size=10,
                    anchor="lb",
                )

    title_text = title if title is not None else _t(
        lang, "Measurement planning scene", "测量规划场景"
    )
    subtitle_text = subtitle
    if subtitle_text is None and len(verts):
        lo = verts.min(axis=0)
        hi = verts.max(axis=0)
        extent = hi - lo
        subtitle_text = _t(
            lang,
            f"Workpiece {extent[0]:.0f} × {extent[1]:.0f} × {extent[2]:.0f} mm"
            + (f" · {len(stations)} stations · {len(path)} waypoints" if len(path) else ""),
            f"工件 {extent[0]:.0f} × {extent[1]:.0f} × {extent[2]:.0f} mm"
            + (f" · {len(stations)} 站点 · {len(path)} 路径点" if len(path) else ""),
        )
    if title_text:
        _text(draw, (margin, margin), title_text, 24, pal["text_rgb"], True)
    if subtitle_text:
        _text(draw, (margin, margin + 34), subtitle_text, 13, pal["muted_rgb"])

    entries: List[Tuple[str, Any, str]] = []
    if len(verts):
        entries.append(("box", pal["mesh_rgb"], _t(lang, "Workpiece", "工件")))
    if obstacles:
        entries.append(("box", _mix(pal["mesh_rgb"], pal["background_rgb"], 0.45), _t(lang, "Fixture / obstacle", "夹具 / 障碍")))
    if len(path) >= 2:
        entries.append(("line", pal["accent_rgb"], _t(lang, "Tool path", "轨迹")))
    if len(stations):
        entries.append(("dot", pal["ok_rgb"], _t(lang, "Measurement station", "测量站点")))
    if len(arm) >= 2:
        entries.append(("line", pal["text_rgb"], _t(lang, "Robot arm", "机械臂")))
    if entries:
        _draw_legend(draw, margin, height - footer_h + 4, entries, pal, font_size=12)
    _draw_axes(draw, proj, (width - margin - 24, height - footer_h - 16), 34, pal)
    return image


# ---------------------------------------------------------------------------
# Planning helpers shared by the data-driven figures
# ---------------------------------------------------------------------------
def _surface_for(workpiece: Mapping[str, Any]) -> Any:
    from sim import planning_methods

    surface = planning_methods.SurfaceModel.from_mapping(workpiece)
    if len(surface) == 0 or len(surface.triangles) == 0:
        raise FigureError("workpiece mesh is empty (no vertices/triangles)")
    return surface


def _default_plan_options(
    surface: Any,
    *,
    target_fraction: float = 0.97,
    max_views: int = 8,
    spacing_scale: float = 0.06,
) -> Dict[str, Any]:
    lo = np.asarray(surface.vertices, dtype=float).min(axis=0)
    hi = np.asarray(surface.vertices, dtype=float).max(axis=0)
    diagonal = float(np.linalg.norm(hi - lo))
    spacing = float(np.clip(diagonal * float(spacing_scale), 8.0, 60.0))
    return {
        "spacing_mm": spacing,
        "min_spacing_mm": max(3.0, spacing * 0.35),
        "target_fraction": float(target_fraction),
        "max_views": int(max_views),
    }


def _merge_options(base: Mapping[str, Any], overrides: Any) -> Dict[str, Any]:
    merged = dict(base)
    if isinstance(overrides, Mapping):
        for key, value in overrides.items():
            if value is not None:
                merged[str(key)] = value
    return merged


def _header(
    draw: ImageDraw.ImageDraw,
    width: int,
    margin: int,
    title: str,
    subtitle: str,
    palette: Mapping[str, Any],
) -> None:
    _text(draw, (margin, margin - 2), title, 25, palette["text_rgb"], True)
    if subtitle:
        _text(draw, (margin, margin + 34), subtitle, 13, palette["muted_rgb"])


def _footer(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    margin: int,
    left: str,
    right: str,
    palette: Mapping[str, Any],
) -> None:
    _text(draw, (margin, height - margin + 2), left, 11, palette["muted_rgb"])
    if right:
        _text(
            draw,
            (width - margin, height - margin + 2),
            right,
            11,
            palette["muted_rgb"],
            anchor="ra",
        )


def _panel_card(
    draw: ImageDraw.ImageDraw,
    rect: Tuple[float, float, float, float],
    palette: Mapping[str, Any],
) -> None:
    draw.rounded_rectangle(
        [float(v) for v in rect],
        radius=8,
        fill=palette["panel_rgb"],
        outline=palette["border_rgb"],
        width=1,
    )


# ---------------------------------------------------------------------------
# 2. Paper-style feature sheet (2x2): clusters / candidates / views / FMQ
# ---------------------------------------------------------------------------
def _draw_feature_reports_panel(
    image: Image.Image,
    rect: Tuple[float, float, float, float],
    reports: Sequence[Mapping[str, Any]],
    palette: Mapping[str, Any],
    *,
    language: str,
    c_thr: float,
    k_thr: float,
) -> None:
    lang = _clean_language(language)
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = rect
    _panel_caption(
        draw,
        x0 + 14,
        y0 + 12,
        "(d)",
        _t(lang, "FMQ feasibility per feature", "各特征 FMQ 可行性"),
        palette,
    )
    if not reports:
        _text(
            draw,
            ((x0 + x1) * 0.5, (y0 + y1) * 0.5),
            _t(lang, "No features detected", "未检测到特征"),
            15,
            palette["muted_rgb"],
            anchor="mm",
        )
        return
    left, right = x0 + 64, x1 - 20
    top, bottom = y0 + 62, y1 - 66
    plot_w = max(10.0, right - left)
    plot_h = max(10.0, bottom - top)
    axis_color = palette["border_rgb"]

    def y_of(value: float) -> float:
        return bottom - max(0.0, min(1.05, float(value))) / 1.05 * plot_h

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = y_of(tick)
        draw.line([(left, y), (right, y)], fill=_mix(axis_color, palette["panel_rgb"], 0.45), width=1)
        _text(draw, (left - 8, y), f"{tick:.2f}", 11, palette["muted_rgb"], anchor="rm")
    draw.line([(left, top - 4), (left, bottom)], fill=palette["muted_rgb"], width=1)
    draw.line([(left, bottom), (right, bottom)], fill=palette["muted_rgb"], width=1)

    # Threshold guides.
    comp_color = palette["accent_rgb"]
    unif_color = palette["warn_rgb"]
    for threshold, color, label in (
        (c_thr, comp_color, f"c_thr={c_thr:.2f}"),
        (k_thr, unif_color, f"k_thr={k_thr:.2f}"),
    ):
        y = y_of(threshold)
        _dashed_line2d(draw, (left, y), (right, y), color, width=1, dash=7, gap=5)
        _text(draw, (right - 2, y - 3), label, 10, color, True, anchor="rb")

    count = len(reports)
    group_w = plot_w / float(max(1, count))
    bar_w = min(30.0, max(7.0, group_w * 0.27))
    for index, report in enumerate(reports):
        center = left + (index + 0.5) * group_w
        completeness = float(report.get("completeness", 0.0) or 0.0)
        uniformity = float(report.get("uniformity", 0.0) or 0.0)
        feasible = bool(report.get("feasible", False))
        for offset, value, color in (
            (-bar_w * 0.58, completeness, comp_color),
            (bar_w * 0.58, uniformity, unif_color),
        ):
            bx = center + offset
            by = y_of(value)
            draw.rectangle(
                [bx - bar_w * 0.5, by, bx + bar_w * 0.5, bottom],
                fill=color,
                outline=palette["panel_rgb"],
            )
            _text(draw, (bx, by - 3), f"{value:.2f}", 10, palette["text_rgb"], anchor="mb")
        label = str(report.get("id") or f"F{index + 1}")
        label_size = 11
        max_label_w = max(24.0, group_w - 6.0)
        while label_size > 8 and _text_w(draw, label, label_size, True) > max_label_w:
            label_size -= 1
        while len(label) > 3 and _text_w(draw, label, label_size, True) > max_label_w:
            label = label[:-2].rstrip() + "…"
        _text(
            draw,
            (center, bottom + 8),
            label,
            label_size,
            palette["text_rgb"],
            anchor="ma",
        )
        status = _t(lang, "feasible", "可行") if feasible else _t(lang, "infeasible", "不可行")
        status_color = palette["ok_rgb"] if feasible else palette["error_rgb"]
        _text(draw, (center, bottom + 26), status, 10, status_color, True, anchor="ma")
        if report.get("closed") is False:
            _text(draw, (center, bottom + 42), _t(lang, "open", "开轮廓"), 9, palette["muted_rgb"], anchor="ma")
        else:
            _text(draw, (center, bottom + 42), _t(lang, "closed", "闭轮廓"), 9, palette["muted_rgb"], anchor="ma")

    _draw_legend(
        draw,
        right,
        top - 30,
        [
            ("box", comp_color, _t(lang, "Completeness C", "完整性 C")),
            ("box", unif_color, _t(lang, "Uniformity K", "均匀性 K")),
            ("dash", palette["muted_rgb"], _t(lang, "thresholds", "阈值线")),
        ],
        palette,
        font_size=11,
        background=False,
        anchor="rt",
    )


def render_feature_sheet(
    workpiece: Optional[Mapping[str, Any]] = None,
    *,
    payload: Optional[Mapping[str, Any]] = None,
    cone: Any = None,
    options: Optional[Mapping[str, Any]] = None,
    theme: str = "white",
    grid: bool = False,
    language: str = "en",
    width: int = 1680,
    height: int = 1180,
    azimuth: float = 38.0,
    elevation: float = 24.0,
) -> Image.Image:
    """2x2 feature-planning sheet in the style of the FMQ paper (Fig. 12).

    Panels: (a) feature clusters & sampled points on the CAD mesh;
    (b) clustered candidate viewpoints; (c) planned viewpoints & travel path;
    (d) per-feature completeness / uniformity against the FMQ thresholds.
    """
    from sim import feature_viewpoint, planning_methods

    lang = _clean_language(language)
    pal = figure_style.figure_palette(theme)
    workpiece_map = _mapping(workpiece) if workpiece is not None else _workpiece_mapping(_mapping(payload))
    surface = _surface_for(workpiece_map)
    cone_v = cone if cone is not None else planning_methods.ScanCone()
    opts = _merge_options(
        _default_plan_options(surface, target_fraction=0.97, max_views=8),
        options,
    )
    spacing = float(opts["spacing_mm"])
    extract_kwargs: Dict[str, Any] = {"spacing_mm": spacing}
    for key in (
        "max_features",
        "curvature_percentile",
        "min_curvature_deg",
        "max_points_per_feature",
        "cluster_radius_mm",
    ):
        if key in opts and opts[key] is not None:
            extract_kwargs[key] = opts[key]
    features = feature_viewpoint.extract_feature_regions(surface, **extract_kwargs)
    scene = planning_methods.PlanningScene(surface, cone_v)
    candidate_kwargs: Dict[str, Any] = {"spacing_mm": spacing}
    for key in (
        "view_angle_step_deg",
        "directions_per_cluster",
        "max_tilt_deg",
        "jitter_deg",
        "max_candidates",
        "depth_layer_mm",
        "seed",
    ):
        if key in opts and opts[key] is not None:
            candidate_kwargs[key] = opts[key]
    candidates, _candidate_stats = feature_viewpoint.generate_feature_candidates(
        scene, features, **candidate_kwargs
    )
    result = planning_methods.plan(scene, "feature_fmq", **opts)
    stats = result.stats if isinstance(getattr(result, "stats", None), Mapping) else {}
    reports = [item for item in (stats.get("feature_reports") or []) if isinstance(item, Mapping)]
    c_thr = float(stats.get("completeness_threshold", 0.8) or 0.8)
    k_thr = float(stats.get("uniformity_threshold", 0.15) or 0.15)
    series = list(pal["series"])

    def feature_color(index: int) -> Tuple[int, int, int]:
        return series[index % len(series)]

    def feature_label(index: int, feature: Any) -> str:
        if index < len(reports):
            ident = str(reports[index].get("id") or "")
            if ident:
                return ident
        ident = str(getattr(feature, "feature_id", "") or "")
        return ident or f"F{index + 1}"

    # Shared projection bounds so the three 3D panels align; panel (a) zooms
    # on the part itself so the feature clusters stay legible.
    bounds_core: List[np.ndarray] = [
        surface.vertices[:: max(1, len(surface.vertices) // 260)]
    ]
    for feature in features:
        if len(getattr(feature, "points", [])):
            bounds_core.append(np.asarray(feature.points, dtype=float))
    bounds_a = _bounds_points(*bounds_core)
    bounds_parts = list(bounds_core)
    candidate_eyes = (
        np.asarray([candidate.eye for candidate in candidates], dtype=float)
        if candidates
        else np.zeros((0, 3))
    )
    if len(candidate_eyes):
        bounds_parts.append(candidate_eyes)
    view_eyes = np.zeros((0, 3))
    view_targets = np.zeros((0, 3))
    if result.viewpoints:
        view_eyes = np.asarray([view.position_mm for view in result.viewpoints], dtype=float).reshape(-1, 3)
        view_targets = np.asarray([view.target_mm for view in result.viewpoints], dtype=float).reshape(-1, 3)
        bounds_parts.append(view_eyes)
        bounds_parts.append(view_targets)
    bounds_pts = _bounds_points(*bounds_parts)

    margin = 24
    header_h = 68
    footer_h = 26
    gap = 16
    panel_w = (width - 2 * margin - gap) // 2
    panel_h = (height - 2 * margin - header_h - footer_h - gap) // 2
    rects: List[Tuple[float, float, float, float]] = []
    for row in range(2):
        for col in range(2):
            rx0 = margin + col * (panel_w + gap)
            ry0 = margin + header_h + row * (panel_h + gap)
            rects.append((rx0, ry0, rx0 + panel_w, ry0 + panel_h))

    image = Image.new("RGB", (int(width), int(height)), pal["background_rgb"])
    draw = ImageDraw.Draw(image)
    for rect in rects:
        _panel_card(draw, rect, pal)

    def inner(rect: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        return (rect[0] + 4, rect[1] + 34, rect[2] - 4, rect[3] - 4)

    proj_a = _Projector(bounds_a, inner(rects[0]), azimuth=azimuth, elevation=elevation, pad=14.0)
    proj_b = _Projector(bounds_pts, inner(rects[1]), azimuth=azimuth, elevation=elevation, pad=14.0)
    proj_c = _Projector(bounds_pts, inner(rects[2]), azimuth=azimuth, elevation=elevation, pad=14.0)
    grid_alpha = 110 if pal["is_light"] else 96

    # ---- Panel (a): feature clusters on the CAD mesh -------------------
    _panel_caption(draw, rects[0][0] + 14, rects[0][1] + 12, "(a)", _t(lang, "Feature clusters & sampled points", "特征聚类与采样点"), pal)
    if grid:
        _draw_ground_grid(image, proj_a, bounds_a, pal, alpha=grid_alpha)
    _draw_mesh(image, proj_a, surface.vertices, surface.triangles, pal["mesh_rgb"], alpha=0.95, max_triangles=3200)
    draw = ImageDraw.Draw(image)
    for index, feature in enumerate(features):
        pts = np.asarray(getattr(feature, "points", []), dtype=float)
        if len(pts):
            _draw_points(draw, proj_a, pts, feature_color(index), radius=3.8, outline=pal["panel_rgb"], outline_width=1.0)
    legend_entries = [
        ("dot", feature_color(i), feature_label(i, feature))
        for i, feature in enumerate(features)
    ]
    if legend_entries:
        _draw_legend(draw, rects[0][2] - 10, rects[0][3] - 10, legend_entries, pal, font_size=11, anchor="rb")

    # ---- Panel (b): candidate viewpoints -------------------------------
    _panel_caption(draw, rects[1][0] + 14, rects[1][1] + 12, "(b)", _t(lang, "Candidate viewpoints", "候选视点"), pal)
    if grid:
        _draw_ground_grid(image, proj_b, bounds_pts, pal, alpha=grid_alpha)
    _draw_mesh(image, proj_b, surface.vertices, surface.triangles, pal["mesh_ghost_rgb"], alpha=0.50, max_triangles=3000)
    draw = ImageDraw.Draw(image)
    for index, feature in enumerate(features):
        pts = np.asarray(getattr(feature, "points", []), dtype=float)
        if len(pts):
            _draw_points(draw, proj_b, pts, feature_color(index), radius=2.2, outline=None)
    standoff = float(cone_v.standoff_mm())
    for candidate in candidates:
        color = feature_color(int(getattr(candidate, "feature_index", 0)) % len(series))
        _draw_camera(
            draw,
            proj_b,
            candidate.eye,
            candidate.target,
            color,
            fov_w=float(getattr(cone_v, "fov_width_deg", 45.0)),
            fov_h=float(getattr(cone_v, "fov_height_deg", 30.0)),
            depth_mm=standoff * 0.10,
            width=1,
            fill=None,
        )
    count_candidates = len(candidates)
    chip_text = _t(lang, f"{count_candidates} candidates", f"候选 {count_candidates} 个")
    _chip(
        draw,
        (rects[1][0] + 12, rects[1][3] - 12),
        chip_text,
        fg=pal["text_rgb"],
        bg=pal["panel_alt_rgb"],
        border=pal["border_rgb"],
        size=11,
        anchor="lb",
    )

    # ---- Panel (c): planned viewpoints, measurable points & path -------
    _panel_caption(draw, rects[2][0] + 14, rects[2][1] + 12, "(c)", _t(lang, "Planned viewpoints & path", "规划视点与路径"), pal)
    if grid:
        _draw_ground_grid(image, proj_c, bounds_pts, pal, alpha=grid_alpha)
    _draw_mesh(image, proj_c, surface.vertices, surface.triangles, pal["mesh_rgb"], alpha=0.55, max_triangles=3200)
    draw = ImageDraw.Draw(image)
    for index, feature in enumerate(features):
        pts = np.asarray(getattr(feature, "points", []), dtype=float)
        if len(pts):
            _draw_points(draw, proj_c, pts, feature_color(index), radius=3.2, outline=pal["panel_rgb"], outline_width=0.8)
    view_color = _mix(pal["accent_rgb"], pal["error_rgb"], 0.25)
    if len(view_eyes) >= 2:
        path_color = _mix(pal["ok_rgb"], pal["accent_rgb"], 0.25)
        _draw_polyline(draw, proj_c, view_eyes, path_color, width=2)
        projected = proj_c.project(view_eyes)
        for index in range(len(projected) - 1):
            a = (float(projected[index][0]), float(projected[index][1]))
            b = (float(projected[index + 1][0]), float(projected[index + 1][1]))
            mx, my = (a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5
            dx, dy = b[0] - a[0], b[1] - a[1]
            seg = math.hypot(dx, dy)
            if seg > 18.0:
                _arrow2d(
                    draw,
                    (mx - dx / seg * 6.0, my - dy / seg * 6.0),
                    (mx + dx / seg * 6.0, my + dy / seg * 6.0),
                    path_color,
                    width=2,
                    head=8.0,
                )
    if view_eyes.size and view_targets.size:
        for index in range(len(view_eyes)):
            eye = view_eyes[index]
            target = view_targets[index]
            _draw_camera(
                draw,
                proj_c,
                eye,
                target,
                view_color,
                fov_w=float(getattr(cone_v, "fov_width_deg", 45.0)),
                fov_h=float(getattr(cone_v, "fov_height_deg", 30.0)),
                depth_mm=standoff * 0.20,
                width=2,
                outline=pal["background_rgb"],
                fill=None,
            )
            ex, ey = proj_c.project(eye)
            _chip(
                draw,
                (float(ex) + 8, float(ey) - 8),
                f"V{index + 1}",
                fg=(255, 255, 255),
                bg=view_color,
                size=10,
                anchor="lb",
            )
    summary = _t(
        lang,
        f"{len(result.viewpoints)} views · coverage {result.coverage_fraction * 100:.1f}% · path {result.path_length_mm:.0f} mm",
        f"{len(result.viewpoints)} 视点 · 覆盖率 {result.coverage_fraction * 100:.1f}% · 行程 {result.path_length_mm:.0f} mm",
    )
    _chip(
        draw,
        (rects[2][0] + 12, rects[2][3] - 12),
        summary,
        fg=pal["text_rgb"],
        bg=pal["panel_alt_rgb"],
        border=pal["border_rgb"],
        size=11,
        anchor="lb",
    )

    # ---- Panel (d): FMQ feasibility bars -------------------------------
    _draw_feature_reports_panel(
        image,
        rects[3],
        reports,
        pal,
        language=lang,
        c_thr=c_thr,
        k_thr=k_thr,
    )

    draw = ImageDraw.Draw(image)
    total_features = len(features)
    feasible_features = int(stats.get("feature_feasible", 0) or 0)
    title = _t(
        lang,
        "Feature-oriented FMQ viewpoint planning",
        "面向特征的测量质量（FMQ）视点规划",
    )
    subtitle = _t(
        lang,
        f"{total_features} features ({feasible_features} feasible) · {count_candidates} candidates · "
        f"{len(result.viewpoints)} viewpoints · coverage {result.coverage_fraction * 100:.1f}%",
        f"{total_features} 个特征（{feasible_features} 个可行）· 候选视点 {count_candidates} 个 · "
        f"规划视点 {len(result.viewpoints)} 个 · 覆盖率 {result.coverage_fraction * 100:.1f}%",
    )
    _header(draw, width, margin, title, subtitle, pal)
    _footer(
        draw,
        width,
        height,
        margin,
        _t(lang, "InspectStudio · feature_fmq · depth-consistency measurability + FMQ feasibility", "InspectStudio · feature_fmq · 深度一致性可测 + FMQ 可行性"),
        _t(lang, f"c_thr={c_thr:.2f}, k_thr={k_thr:.2f}", f"c_thr={c_thr:.2f}, k_thr={k_thr:.2f}"),
        pal,
    )
    return image


# ---------------------------------------------------------------------------
# 3. Planning-method comparison bars
# ---------------------------------------------------------------------------
_SHORT_METHOD_LABELS: Dict[str, str] = {
    "normal_raster": "raster",
    "visibility_cone": "cone",
    "nbv": "NBV",
    "feature_density": "feat.dens",
    "gs_nbv": "GS-NBV",
    "gain_frontier": "frontier",
    "feature_fmq": "FMQ",
    "degeneracy_nbv": "deg-NBV",
}

_SHORT_METHOD_LABELS_ZH: Dict[str, str] = {
    "normal_raster": "光栅",
    "visibility_cone": "视锥",
    "nbv": "NBV",
    "feature_density": "特征密度",
    "gs_nbv": "GS-NBV",
    "gain_frontier": "增益前沿",
    "feature_fmq": "特征FMQ",
    "degeneracy_nbv": "退化NBV",
}


def _bar_panel(
    draw: ImageDraw.ImageDraw,
    rect: Tuple[float, float, float, float],
    rows: Sequence[Mapping[str, Any]],
    metric: str,
    tag: str,
    caption: str,
    palette: Mapping[str, Any],
    *,
    language: str,
    value_format: str,
    fixed_max: Optional[float] = None,
) -> None:
    lang = _clean_language(language)
    series = list(palette["series"])
    x0, y0, x1, y1 = rect
    draw.rounded_rectangle(
        [x0, y0, x1, y1], radius=8, fill=palette["panel_rgb"], outline=palette["border_rgb"], width=1
    )
    _panel_caption(draw, x0 + 14, y0 + 12, tag, caption, palette)
    left, right = x0 + 58, x1 - 16
    top, bottom = y0 + 56, y1 - 64
    plot_w = max(12.0, right - left)
    plot_h = max(12.0, bottom - top)
    values = [float(row.get(metric, 0.0) or 0.0) for row in rows]
    has_error = [bool(row.get("error")) for row in rows]
    peak = max([value for value, err in zip(values, has_error) if not err] or [0.0])
    if fixed_max is not None:
        y_max = float(fixed_max)
        ticks = 4
        step = y_max / ticks
    elif peak <= 0.0:
        y_max = 1.0
        ticks = 4
        step = 0.25
    else:
        raw = peak * 1.10
        target = raw / 4.0
        magnitude = 10 ** math.floor(math.log10(target))
        fraction = target / magnitude
        if fraction <= 1.0:
            nice = 1.0
        elif fraction <= 2.0:
            nice = 2.0
        elif fraction <= 2.5:
            nice = 2.5
        elif fraction <= 5.0:
            nice = 5.0
        else:
            nice = 10.0
        step = nice * magnitude
        ticks = max(2, int(math.ceil(raw / step - 1e-9)))
        y_max = step * ticks
    for index in range(ticks + 1):
        value = y_max * index / ticks
        y = bottom - plot_h * index / ticks
        draw.line([(left, y), (right, y)], fill=_mix(palette["border_rgb"], palette["panel_rgb"], 0.5), width=1)
        if step >= 1.0:
            label = f"{value:.0f}"
        elif step >= 0.1:
            label = f"{value:.1f}"
        else:
            label = f"{value:.2f}"
        _text(draw, (left - 8, y), label, 10, palette["muted_rgb"], anchor="rm")
    draw.line([(left, top - 2), (left, bottom)], fill=palette["muted_rgb"], width=1)
    draw.line([(left, bottom), (right, bottom)], fill=palette["muted_rgb"], width=1)

    count = max(1, len(rows))
    slot = plot_w / count
    bar_w = min(34.0, max(8.0, slot * 0.60))
    best_index = -1
    if metric in ("coverage", "views"):
        valid = [(value, idx) for idx, (value, err) in enumerate(zip(values, has_error)) if not err]
        if valid:
            best_value = max(value for value, _ in valid)
            best_index = next(idx for value, idx in valid if value == best_value)
    zh = lang == "zh"
    for index, row in enumerate(rows):
        center = left + (index + 0.5) * slot
        color = series[index % len(series)]
        value = values[index]
        err = has_error[index]
        if err:
            draw.rectangle(
                [center - bar_w * 0.5, bottom - 2, center + bar_w * 0.5, bottom],
                fill=palette["error_rgb"],
            )
            _text(draw, (center, bottom - 8), "err", 10, palette["error_rgb"], True, anchor="mb")
        else:
            bar_top = bottom - max(0.0, min(1.0, value / y_max)) * plot_h
            draw.rectangle(
                [center - bar_w * 0.5, bar_top, center + bar_w * 0.5, bottom],
                fill=color,
                outline=palette["panel_rgb"],
            )
            if index == best_index:
                draw.rectangle(
                    [center - bar_w * 0.5 - 2, bar_top - 2, center + bar_w * 0.5 + 2, bottom + 2],
                    outline=palette["text_rgb"],
                    width=1,
                )
            _text(
                draw,
                (center, bar_top - 3),
                format(value, value_format),
                10,
                palette["text_rgb"],
                anchor="mb",
            )
        key = str(row.get("method", ""))
        label = (
            _SHORT_METHOD_LABELS_ZH.get(key, key)
            if zh
            else _SHORT_METHOD_LABELS.get(key, key)
        )
        _text(draw, (center, bottom + 8), label, 9 if zh else 10, palette["text_rgb"], anchor="ma")


def render_method_comparison(
    workpiece: Optional[Mapping[str, Any]] = None,
    *,
    payload: Optional[Mapping[str, Any]] = None,
    cone: Any = None,
    methods: Optional[Sequence[str]] = None,
    options: Optional[Mapping[str, Any]] = None,
    theme: str = "white",
    language: str = "en",
    width: int = 1560,
    height: int = 860,
    title: Optional[str] = None,
) -> Image.Image:
    """Bar chart comparing the planning methods on the same part & cone."""
    from sim import planning_methods

    lang = _clean_language(language)
    pal = figure_style.figure_palette(theme)
    workpiece_map = _mapping(workpiece) if workpiece is not None else _workpiece_mapping(_mapping(payload))
    surface = _surface_for(workpiece_map)
    cone_v = cone if cone is not None else planning_methods.ScanCone()
    method_list = list(methods) if methods else list(planning_methods.PLANNING_METHODS)
    unknown = [name for name in method_list if name not in planning_methods.PLANNING_METHODS]
    if unknown:
        raise FigureError(f"unknown planning methods: {', '.join(unknown)}")
    opts = _merge_options(
        _default_plan_options(surface, target_fraction=0.85, max_views=4, spacing_scale=0.10),
        options,
    )
    scene = planning_methods.PlanningScene(surface, cone_v)
    rows: List[Dict[str, Any]] = []
    for method in method_list:
        row: Dict[str, Any] = {"method": method, "coverage": 0.0, "views": 0, "path": 0.0, "error": ""}
        try:
            result = planning_methods.plan(scene, method, **opts)
            row["coverage"] = float(result.coverage_fraction) * 100.0
            row["views"] = int(len(result.viewpoints))
            row["path"] = float(result.path_length_mm)
        except Exception as exc:  # pragma: no cover - unexpected method failure
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

    margin = 26
    header_h = 72
    footer_h = 28
    gap = 14
    panel_w = (width - 2 * margin - 2 * gap) // 3
    panel_h = height - 2 * margin - header_h - footer_h
    top = margin + header_h
    image = Image.new("RGB", (int(width), int(height)), pal["background_rgb"])
    draw = ImageDraw.Draw(image)
    specs = (
        ("coverage", "(a)", _t(lang, "Coverage (%)", "覆盖率 (%)"), ".1f", 100.0),
        ("views", "(b)", _t(lang, "Number of viewpoints", "视点数量"), ".0f", None),
        ("path", "(c)", _t(lang, "Path length (mm)", "路径长度 (mm)"), ".0f", None),
    )
    for index, (metric, tag, caption, fmt, fixed) in enumerate(specs):
        rx0 = margin + index * (panel_w + gap)
        rect = (rx0, top, rx0 + panel_w, top + panel_h)
        _bar_panel(draw, rect, rows, metric, tag, caption, pal, language=lang, value_format=fmt, fixed_max=fixed)
    title_text = title or _t(lang, "Planning method comparison", "规划方法对比")
    subtitle = _t(
        lang,
        f"Same workpiece and sensor cone · coarse sampling ({opts['spacing_mm']:.0f} mm) · higher coverage is better",
        f"同一工件与传感器锥 · 粗采样（{opts['spacing_mm']:.0f} mm）· 覆盖率越高越好",
    )
    _header(draw, width, margin, title_text, subtitle, pal)
    _footer(
        draw,
        width,
        height,
        margin,
        _t(lang, "InspectStudio · sim.planning_methods.compare_methods", "InspectStudio · sim.planning_methods.compare_methods"),
        _t(lang, f"{len(rows)} methods", f"{len(rows)} 种方法"),
        pal,
    )
    return image


# ---------------------------------------------------------------------------
# 4. Degeneracy-aware NBV observability figure
# ---------------------------------------------------------------------------
def _format_condition(value: Any) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(numeric):
        return "∞"
    if numeric >= 1e6 or (numeric and numeric < 1e-2):
        return f"{numeric:.2e}"
    return f"{numeric:.2f}"


def _draw_spectrum_panel(
    image: Image.Image,
    rect: Tuple[float, float, float, float],
    observability: Mapping[str, Any],
    palette: Mapping[str, Any],
    *,
    language: str,
    threshold: float,
) -> None:
    lang = _clean_language(language)
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = rect
    draw.rounded_rectangle(
        [x0, y0, x1, y1], radius=8, fill=palette["panel_rgb"], outline=palette["border_rgb"], width=1
    )
    _panel_caption(
        draw,
        x0 + 14,
        y0 + 12,
        "(b)",
        _t(lang, "Pose information spectrum (log scale)", "位姿信息矩阵特征值谱（对数刻度）"),
        palette,
    )
    raw = observability.get("eigenvalues") or []
    values: List[float] = []
    for item in raw:
        try:
            value = float(item)
        except (TypeError, ValueError):
            value = 0.0
        values.append(max(0.0, value) if math.isfinite(value) else 0.0)
    while len(values) < 6:
        values.append(0.0)
    values = values[:6]
    modes = [
        str(mode.get("label", ""))
        for mode in (observability.get("degenerate_modes") or [])
        if isinstance(mode, Mapping)
    ]
    floor = max(1e-13, float(threshold) * 1e-4 if threshold > 0 else 1e-13)
    logs = [math.log10(max(value, floor)) for value in values]
    log_thr = math.log10(max(float(threshold), floor))
    lo = min(min(logs), log_thr) - 0.35
    hi = max(max(logs), log_thr) + 0.55
    if hi - lo < 2.0:
        hi = lo + 2.0
    left, right = x0 + 76, x1 - 20
    top, bottom = y0 + 64, y1 - 52
    plot_w = max(12.0, right - left)
    plot_h = max(12.0, bottom - top)

    def y_of(exp_value: float) -> float:
        frac = (exp_value - lo) / (hi - lo)
        return bottom - max(0.0, min(1.0, frac)) * plot_h

    step = 1 if (hi - lo) <= 4.5 else 2
    tick = math.ceil(lo)
    while tick <= math.floor(hi):
        y = y_of(float(tick))
        draw.line([(left, y), (right, y)], fill=_mix(palette["border_rgb"], palette["panel_rgb"], 0.5), width=1)
        _text(draw, (left - 8, y), f"1e{tick}", 10, palette["muted_rgb"], anchor="rm")
        tick += step
    draw.line([(left, bottom), (right, bottom)], fill=palette["muted_rgb"], width=1)
    draw.line([(left, top - 4), (left, bottom)], fill=palette["muted_rgb"], width=1)

    count = 6
    slot = plot_w / count
    bar_w = min(46.0, max(12.0, slot * 0.55))
    mode_index = 0
    threshold_y = y_of(log_thr)
    degenerate_threshold = max(float(threshold), 0.0)
    for index, value in enumerate(values):
        center = left + (index + 0.5) * slot
        degenerate = value <= degenerate_threshold + 1e-15
        color = palette["error_rgb"] if degenerate else palette["accent_rgb"]
        bar_top = y_of(math.log10(max(value, floor)))
        draw.rectangle(
            [center - bar_w * 0.5, bar_top, center + bar_w * 0.5, bottom],
            fill=color,
            outline=palette["panel_rgb"],
        )
        if degenerate and mode_index < len(modes):
            _text(
                draw,
                (center, min(bar_top, bottom) - 4),
                modes[mode_index],
                12,
                palette["error_rgb"],
                True,
                anchor="mb",
            )
            mode_index += 1
        _text(draw, (center, bottom + 8), f"λ{index + 1}", 11, palette["text_rgb"], anchor="ma")
    _dashed_line2d(
        draw,
        (left, threshold_y),
        (right, threshold_y),
        palette["error_rgb"],
        width=1,
        dash=7,
        gap=5,
    )
    _text(
        draw,
        (right - 2, threshold_y - 4),
        _t(lang, f"degeneracy threshold = {threshold:.2e}", f"退化阈值 = {threshold:.2e}"),
        10,
        palette["error_rgb"],
        True,
        anchor="rb",
    )


def _draw_observability_summary(
    image: Image.Image,
    rect: Tuple[float, float, float, float],
    observability: Mapping[str, Any],
    stats: Mapping[str, Any],
    coverage: float,
    views: int,
    palette: Mapping[str, Any],
    *,
    language: str,
) -> None:
    lang = _clean_language(language)
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = rect
    draw.rounded_rectangle(
        [x0, y0, x1, y1], radius=8, fill=palette["panel_rgb"], outline=palette["border_rgb"], width=1
    )
    _panel_caption(draw, x0 + 14, y0 + 12, "(c)", _t(lang, "Observability summary", "可观性摘要"), palette)
    reliable = bool(observability.get("reliable", False))
    chip_text = _t(lang, "Reliable", "可观") if reliable else _t(lang, "Degenerate", "退化")
    chip_color = palette["ok_rgb"] if reliable else palette["error_rgb"]
    _chip(
        draw,
        (x1 - 16, y0 + 12),
        chip_text,
        fg=(255, 255, 255),
        bg=chip_color,
        size=12,
        anchor="rt",
    )
    modes = [
        str(mode.get("label", ""))
        for mode in (observability.get("degenerate_modes") or [])
        if isinstance(mode, Mapping)
    ]
    rows = [
        (_t(lang, "Rank", "秩"), f"{int(observability.get('rank', 0) or 0)}/6"),
        (
            _t(lang, "Condition number κ", "条件数 κ"),
            _format_condition(observability.get("condition_number")),
        ),
        (_t(lang, "Coverage", "覆盖率"), f"{coverage * 100:.1f}%"),
        (_t(lang, "Selected viewpoints", "选中视点"), str(int(views))),
        (
            _t(lang, "Degeneracy repair events", "退化修复事件"),
            str(int(stats.get("degeneracy_repair_events", 0) or 0)),
        ),
        (
            _t(lang, "Overlap / normal diversity", "有效重叠 / 法向多样性"),
            f"{float(observability.get('effective_overlap', 0.0) or 0.0):.2f} / "
            f"{float(observability.get('normal_diversity', 0.0) or 0.0):.2f}",
        ),
        (_t(lang, "Stop reason", "停止原因"), str(stats.get("stop_reason", "—"))),
        (_t(lang, "Degenerate modes", "退化自由度"), ", ".join(modes) if modes else _t(lang, "none", "无")),
    ]
    row_h = (max(20.0, float(y1 - y0 - 62)) / max(1, len(rows)))
    cursor = y0 + 56
    label_w = min(240.0, (x1 - x0) * 0.5)
    for key, value in rows:
        _text(draw, (x0 + 18, cursor), key, 12, palette["muted_rgb"])
        _text(draw, (x0 + 18 + label_w, cursor), value, 12, palette["text_rgb"], True)
        cursor += row_h


def render_observability_figure(
    workpiece: Optional[Mapping[str, Any]] = None,
    *,
    payload: Optional[Mapping[str, Any]] = None,
    cone: Any = None,
    options: Optional[Mapping[str, Any]] = None,
    theme: str = "white",
    grid: bool = False,
    language: str = "en",
    width: int = 1600,
    height: int = 920,
    azimuth: float = 38.0,
    elevation: float = 24.0,
) -> Image.Image:
    """Degeneracy-aware NBV result: selected views + eigenvalue spectrum."""
    from sim import planning_methods

    lang = _clean_language(language)
    pal = figure_style.figure_palette(theme)
    workpiece_map = _mapping(workpiece) if workpiece is not None else _workpiece_mapping(_mapping(payload))
    surface = _surface_for(workpiece_map)
    cone_v = cone if cone is not None else planning_methods.ScanCone()
    opts = _merge_options(
        _default_plan_options(surface, target_fraction=0.97, max_views=10),
        options,
    )
    scene = planning_methods.PlanningScene(surface, cone_v)
    result = planning_methods.plan(scene, "degeneracy_nbv", **opts)
    stats = result.stats if isinstance(getattr(result, "stats", None), Mapping) else {}
    observability = stats.get("observability")
    if not isinstance(observability, Mapping):
        raise FigureError("degeneracy_nbv result carries no observability summary")
    reliability = stats.get("reliability") if isinstance(stats.get("reliability"), Mapping) else {}
    try:
        ratio = float(reliability.get("degeneracy_ratio", 1e-3) or 0.0)
    except (TypeError, ValueError):
        ratio = 1e-3
    try:
        absolute_floor = float(reliability.get("absolute_floor", 1e-9) or 0.0)
    except (TypeError, ValueError):
        absolute_floor = 1e-9
    eigenvalues: List[float] = []
    for raw_value in observability.get("eigenvalues") or []:
        try:
            numeric = float(raw_value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(numeric):
            eigenvalues.append(max(0.0, numeric))
    max_eigen = max(eigenvalues) if eigenvalues else 0.0
    threshold = max(absolute_floor, ratio * max_eigen)

    margin = 24
    header_h = 70
    footer_h = 26
    gap = 16
    left_w = int((width - 2 * margin - gap) * 0.56)
    left_rect = (margin, margin + header_h, margin + left_w, height - margin - footer_h)
    right_x0 = margin + left_w + gap
    right_x1 = width - margin
    right_h = height - margin - footer_h - (margin + header_h)
    spectrum_h = int(right_h * 0.56)
    spectrum_rect = (right_x0, margin + header_h, right_x1, margin + header_h + spectrum_h)
    summary_rect = (right_x0, margin + header_h + spectrum_h + gap, right_x1, height - margin - footer_h)

    image = Image.new("RGB", (int(width), int(height)), pal["background_rgb"])
    draw = ImageDraw.Draw(image)
    _panel_card(draw, left_rect, pal)
    _panel_caption(
        draw,
        left_rect[0] + 14,
        left_rect[1] + 12,
        "(a)",
        _t(lang, "Selected viewpoints (degeneracy-aware NBV)", "选中的观测视点（退化感知 NBV）"),
        pal,
    )

    verts = surface.vertices
    tris = surface.triangles
    view_eyes = np.asarray(
        [view.position_mm for view in result.viewpoints], dtype=float
    ).reshape(-1, 3) if result.viewpoints else np.zeros((0, 3))
    view_targets = np.asarray(
        [view.target_mm for view in result.viewpoints], dtype=float
    ).reshape(-1, 3) if result.viewpoints else np.zeros((0, 3))
    bounds_parts = [verts[:: max(1, len(verts) // 240)]]
    if len(view_eyes):
        bounds_parts.append(view_eyes)
        bounds_parts.append(view_targets)
    bounds_pts = _bounds_points(*bounds_parts)
    inner = (left_rect[0] + 4, left_rect[1] + 34, left_rect[2] - 4, left_rect[3] - 4)
    proj = _Projector(bounds_pts, inner, azimuth=azimuth, elevation=elevation, pad=16.0)
    if grid:
        _draw_ground_grid(image, proj, bounds_pts, pal, alpha=110 if pal["is_light"] else 90)
    _draw_mesh(image, proj, verts, tris, pal["mesh_ghost_rgb"], alpha=0.48, max_triangles=3200)
    draw = ImageDraw.Draw(image)
    view_color = _mix(pal["accent_rgb"], pal["error_rgb"], 0.25)
    path_color = _mix(pal["ok_rgb"], pal["accent_rgb"], 0.25)
    if len(view_eyes) >= 2:
        _draw_polyline(draw, proj, view_eyes, path_color, width=2)
        projected = proj.project(view_eyes)
        for index in range(len(projected) - 1):
            a = (float(projected[index][0]), float(projected[index][1]))
            b = (float(projected[index + 1][0]), float(projected[index + 1][1]))
            mx, my = (a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5
            dx, dy = b[0] - a[0], b[1] - a[1]
            seg = math.hypot(dx, dy)
            if seg > 18.0:
                _arrow2d(
                    draw,
                    (mx - dx / seg * 6.0, my - dy / seg * 6.0),
                    (mx + dx / seg * 6.0, my + dy / seg * 6.0),
                    path_color,
                    width=2,
                    head=8.0,
                )
    standoff = float(cone_v.standoff_mm())
    for index in range(len(view_eyes)):
        _draw_camera(
            draw,
            proj,
            view_eyes[index],
            view_targets[index],
            view_color,
            fov_w=float(getattr(cone_v, "fov_width_deg", 45.0)),
            fov_h=float(getattr(cone_v, "fov_height_deg", 30.0)),
            depth_mm=standoff * 0.20,
            width=2,
            outline=pal["panel_rgb"],
        )
        ex, ey = proj.project(view_eyes[index])
        _chip(
            draw,
            (float(ex) + 8, float(ey) - 8),
            f"V{index + 1}",
            fg=(255, 255, 255),
            bg=view_color,
            size=10,
            anchor="lb",
        )
    _draw_axes(draw, proj, (left_rect[2] - 36, left_rect[3] - 26), 32, pal)
    note = _t(
        lang,
        f"{len(result.viewpoints)} views · coverage {result.coverage_fraction * 100:.1f}% · path {result.path_length_mm:.0f} mm",
        f"{len(result.viewpoints)} 视点 · 覆盖率 {result.coverage_fraction * 100:.1f}% · 行程 {result.path_length_mm:.0f} mm",
    )
    _chip(
        draw,
        (left_rect[0] + 14, left_rect[3] - 14),
        note,
        fg=pal["text_rgb"],
        bg=pal["panel_alt_rgb"],
        border=pal["border_rgb"],
        size=11,
        anchor="lb",
    )

    _draw_spectrum_panel(image, spectrum_rect, observability, pal, language=lang, threshold=threshold)
    _draw_observability_summary(
        image,
        summary_rect,
        observability,
        stats,
        float(result.coverage_fraction),
        len(result.viewpoints),
        pal,
        language=lang,
    )

    draw = ImageDraw.Draw(image)
    title = _t(lang, "Degeneracy-aware next-best-view planning", "退化感知下一最佳视角规划")
    subtitle = _t(
        lang,
        f"Point-to-plane information H = Σ w·J^T J · reliability gate + D-optimal gain · {int(stats.get('degeneracy_repair_events', 0) or 0)} repair event(s)",
        f"点-面信息矩阵 H = Σ w·J^T J · 可靠性门限 + D-最优增益 · 修复事件 {int(stats.get('degeneracy_repair_events', 0) or 0)} 次",
    )
    _header(draw, width, margin, title, subtitle, pal)
    _footer(
        draw,
        width,
        height,
        margin,
        _t(lang, "InspectStudio · degeneracy_nbv · observability_from_matrix", "InspectStudio · degeneracy_nbv · observability_from_matrix"),
        _t(lang, f"rank {int(observability.get('rank', 0) or 0)}/6", f"秩 {int(observability.get('rank', 0) or 0)}/6"),
        pal,
    )
    return image


# ---------------------------------------------------------------------------
# 5. Method schematics (framework / clustering / candidates / measurability)
# ---------------------------------------------------------------------------
def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    size: int,
    max_width: float,
    bold: bool = False,
) -> List[str]:
    raw = str(text)
    if not raw:
        return []
    if " " in raw:
        words = raw.split()
        lines: List[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if current and _text_w(draw, candidate, size, bold) > max_width:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        return lines
    lines = []
    current = ""
    for char in raw:
        candidate = current + char
        if current and _text_w(draw, candidate, size, bold) > max_width:
            lines.append(current)
            current = char
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _draw_paragraph(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[float, float],
    text: str,
    size: int,
    fill: Any,
    max_width: float,
    *,
    bold: bool = False,
    anchor: str = "lt",
    line_height: Optional[float] = None,
) -> float:
    lines = _wrap_text(draw, text, size, max_width, bold)
    lh = float(line_height or (size * 1.32))
    x, y = float(xy[0]), float(xy[1])
    if anchor[0] == "c":
        x -= max_width * 0.5
    elif anchor[0] == "r":
        x -= max_width
    if anchor[1] == "m":
        y -= len(lines) * lh * 0.5
    elif anchor[1] == "b":
        y -= len(lines) * lh
    for index, line in enumerate(lines):
        if anchor[0] == "c":
            draw.text((x + max_width * 0.5, y + index * lh), line, font=_font(size, bold), fill=fill, anchor="ma")
        elif anchor[0] == "r":
            draw.text((x + max_width, y + index * lh), line, font=_font(size, bold), fill=fill, anchor="ra")
        else:
            draw.text((x, y + index * lh), line, font=_font(size, bold), fill=fill, anchor="la")
    return len(lines) * lh


def _norm_pt(rect: Tuple[float, float, float, float], u: float, v: float) -> Tuple[float, float]:
    x0, y0, x1, y1 = rect
    return (x0 + (x1 - x0) * float(u), y0 + (y1 - y0) * float(v))


def _schematic_canvas(
    default_w: int,
    default_h: int,
    width: Optional[int],
    height: Optional[int],
    theme: str,
) -> Tuple[Image.Image, ImageDraw.ImageDraw, Mapping[str, Any], int, int]:
    pal = figure_style.figure_palette(theme)
    w = int(width or default_w)
    h = int(height or default_h)
    image = Image.new("RGB", (w, h), pal["background_rgb"])
    return image, ImageDraw.Draw(image), pal, w, h


def render_framework_schematic(
    *,
    theme: str = "white",
    language: str = "en",
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Image.Image:
    """Flow chart of the implemented feature-FMQ planning pipeline (Fig. 4)."""
    lang = _clean_language(language)
    image, draw, pal, W, H = _schematic_canvas(1320, 880, width, height, theme)
    series = list(pal["series"])
    margin = 28
    header_h = 78
    footer_h = 26
    _header(
        draw,
        W,
        margin,
        _t(lang, "Feature-oriented FMQ viewpoint planning framework", "面向特征的 FMQ 视点规划框架"),
        _t(
            lang,
            "Depth-consistency measurability + completeness/uniformity feasibility + hierarchical candidates + greedy selection",
            "深度一致性可测判定 + 完整性/均匀性可行性 + 层级候选视点 + 贪心选优",
        ),
        pal,
    )
    steps = [
        (
            _t(lang, "Triangulated workpiece mesh", "三角网格工件"),
            _t(lang, "vertices · triangles → SurfaceModel + vertex normals", "顶点 · 三角形 → SurfaceModel + 顶点法向"),
            "input",
        ),
        (
            _t(lang, "Curvature-based feature extraction", "基于曲率的特征提取"),
            _t(lang, "normal-variation percentile → clusters → contours (edge / loop / surface)", "法向变化分位数 → 聚类 → 轮廓（棱边 / 闭环 / 整面）"),
            "feature",
        ),
        (
            _t(lang, "Depth-consistency measurability", "深度一致性可测判定"),
            _t(lang, "nominal p and offset p + d_thr·n_in both visible (occlusion + FOV/DOF)", "名义点 p 与偏移点 p + d_thr·n_in 同时可见（遮挡 + 视场/景深）"),
            "feature",
        ),
        (
            _t(lang, "FMQ feasibility per feature", "单特征 FMQ 可行性"),
            _t(lang, "completeness C = ΣV/N ≥ c_thr and uniformity K (KS distance) < k_thr", "完整性 C = ΣV/N ≥ c_thr 且均匀性 K（KS 距离）< k_thr"),
            "feature",
        ),
        (
            _t(lang, "Hierarchical clustering", "层级聚类"),
            _t(lang, "normal-angle groups → depth layers → planar footprint cells", "法向角分组 → 深度分层 → 平面 footprint 网格"),
            "candidate",
        ),
        (
            _t(lang, "Candidate viewpoint generation", "候选视点生成"),
            _t(lang, "cone rings + deterministic jitter; reject if incidence / DOF / GSD / reach fail", "法向半锥环状采样 + 确定性抖动；淘汰超视角 / 景深 / GSD / 不可达"),
            "candidate",
        ),
        (
            _t(lang, "Greedy viewpoint selection", "贪心视点选优"),
            _t(lang, "maximise new feasible features and newly covered feature points", "最大化新增可行特征数与新增覆盖特征点数"),
            "select",
        ),
        (
            _t(lang, "Path ordering & plan result", "路径排序与结果输出"),
            _t(lang, "nearest-neighbour + 2-opt order; viewpoints, coverage, path length, audit", "最近邻 + 2-opt 排序；视点、覆盖率、行程、审计"),
            "output",
        ),
    ]
    stage_index = {"input": 0, "feature": 1, "candidate": 2, "select": 3, "output": 4}
    stage_labels = [
        _t(lang, "INPUT", "输入"),
        _t(lang, "FEATURE / FMQ", "特征 / FMQ"),
        _t(lang, "CANDIDATE", "候选视点"),
        _t(lang, "SELECT", "选优"),
        _t(lang, "OUTPUT", "输出"),
    ]
    annotations = {
        2: ("V(p) ∧ V(p + d_thr·n_in)", "V(p) ∧ V(p + d_thr·n_in)"),
        3: ("C ≥ c_thr,  K < k_thr", "C ≥ c_thr,  K < k_thr"),
        5: ("Q = λ_f·ΔF + λ_p·ΔP", "Q = λ_f·ΔF + λ_p·ΔP"),
        6: ("candidate reject: occluded / incidence / DOF / GSD / unreachable", "候选淘汰：遮挡 / 超视角 / 景深 / GSD / 不可达"),
    }
    top = margin + header_h
    bottom = H - margin - footer_h - 4
    gap = 14.0
    box_h = (bottom - top - gap * (len(steps) - 1)) / len(steps)
    box_w = min(740.0, W * 0.56)
    box_x0 = (W - box_w) * 0.5
    for index, (title, sub, stage) in enumerate(steps):
        y0 = top + index * (box_h + gap)
        rect = (box_x0, y0, box_x0 + box_w, y0 + box_h)
        base = series[stage_index[stage] % len(series)]
        fill = _mix(pal["panel_alt_rgb"], base, 0.10 if pal["is_light"] else 0.16)
        border = _mix(pal["border_rgb"], base, 0.60)
        draw.rounded_rectangle(rect, radius=10, fill=fill, outline=border, width=2)
        _text(draw, (box_x0 + 18, y0 + 10), title, 16, pal["text_rgb"], True)
        _text(draw, (box_x0 + 18, y0 + 33), sub, 11, pal["muted_rgb"])
        tag_bg = _mix(pal["panel_alt_rgb"], base, 0.55 if pal["is_light"] else 0.75)
        tag_fg = (255, 255, 255) if pal["is_light"] else pal["background_rgb"]
        _chip(
            draw,
            (box_x0 - 18, y0 + box_h * 0.5),
            stage_labels[stage_index[stage]],
            fg=tag_fg,
            bg=tag_bg,
            size=10,
            anchor="rm",
        )
        if index < len(steps) - 1:
            cx = box_x0 + box_w * 0.5
            _arrow2d(
                draw,
                (cx, y0 + box_h + 1),
                (cx, y0 + box_h + gap - 2),
                pal["muted_rgb"],
                width=2,
                head=8.0,
            )
        if index in annotations:
            note = annotations[index][1 if lang == "zh" else 0]
            _draw_paragraph(
                draw,
                (box_x0 + box_w + 20, y0 + box_h * 0.5),
                note,
                11,
                pal["muted_rgb"],
                max(60.0, W - margin - (box_x0 + box_w + 20)),
                anchor="lm",
            )
    _footer(
        draw,
        W,
        H,
        margin,
        _t(lang, "InspectStudio · sim.feature_viewpoint / sim.planning_methods(feature_fmq)", "InspectStudio · sim.feature_viewpoint / sim.planning_methods(feature_fmq)"),
        _t(lang, "paper-style schematic", "论文式原理示意"),
        pal,
    )
    return image


def render_clustering_schematic(
    *,
    theme: str = "white",
    language: str = "en",
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Image.Image:
    """Four-step feature clustering schematic (Fig. 5 of the FMQ paper)."""
    lang = _clean_language(language)
    image, draw, pal, W, H = _schematic_canvas(1440, 840, width, height, theme)
    series = list(pal["series"])
    margin = 26
    header_h = 72
    footer_h = 26
    _header(
        draw,
        W,
        margin,
        _t(lang, "Feature-point clustering", "特征点聚类"),
        _t(lang, "discretization → angular grid → depth layers → planar footprint cells", "离散化 → 法向角网格 → 深度分层 → 平面 footprint 网格"),
        pal,
    )
    gap = 16
    pw = (W - 2 * margin - gap) // 2
    ph = (H - 2 * margin - header_h - footer_h - gap) // 2
    rects = []
    for row in range(2):
        for col in range(2):
            x0 = margin + col * (pw + gap)
            y0 = margin + header_h + row * (ph + gap)
            rects.append((x0, y0, x0 + pw, y0 + ph))
            _panel_card(draw, rects[-1], pal)
    captions = [
        ("(a)", _t(lang, "Discretization", "沿弧长离散化")),
        ("(b)", _t(lang, "Angular grid", "法向角网格")),
        ("(c)", _t(lang, "Layered grids", "深度分层网格")),
        ("(d)", _t(lang, "Planar grids", "平面 footprint 网格")),
    ]
    for rect, (tag, caption) in zip(rects, captions):
        _panel_caption(draw, rect[0] + 14, rect[1] + 12, tag, caption, pal)

    def inner(rect: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        return (rect[0] + 26, rect[1] + 50, rect[2] - 26, rect[3] - 34)

    # (a) contour sampling
    ia = inner(rects[0])
    angles = np.linspace(0.0, 2.0 * math.pi, 26, endpoint=False)
    cu, cv = 0.5, 0.5
    ru, rv = 0.34, 0.25
    contour = [
        _norm_pt(ia, cu + ru * math.cos(a), cv + rv * math.sin(a)) for a in angles
    ]
    draw.line(contour + [contour[0]], fill=pal["muted_rgb"], width=2)
    for index, point in enumerate(contour):
        r = 4.2
        draw.ellipse(
            [point[0] - r, point[1] - r, point[0] + r, point[1] + r],
            fill=series[3],
            outline=pal["panel_rgb"],
        )
        if index in (2, 9, 17):
            _text(draw, (point[0] + 8, point[1] - 8), f"p{index + 1}", 11, pal["text_rgb"], True)
    a0, a1 = _norm_pt(ia, cu + (ru + 0.06) * math.cos(0.5), cv + (rv + 0.06) * math.sin(0.5)), _norm_pt(
        ia, cu + (ru + 0.06) * math.cos(1.05), cv + (rv + 0.06) * math.sin(1.05)
    )
    _arrow2d(draw, a0, a1, series[3], width=2, head=9.0)
    _text(draw, ((a0[0] + a1[0]) * 0.5 + 14, (a0[1] + a1[1]) * 0.5 - 12), "s", 13, series[3], True)
    _draw_paragraph(
        draw,
        (ia[0] + 4, ia[3] - 4),
        _t(lang, "Feature contour sampled along arc length s into ordered points {p_i} with normals n_i", "特征轮廓沿弧长 s 采样为有序点集 {p_i} 及法向 n_i"),
        11,
        pal["muted_rgb"],
        max(80.0, (ia[2] - ia[0]) * 0.9),
        anchor="lb",
    )

    # (b) angular grouping
    ib = inner(rects[1])
    contour_b = [_norm_pt(ib, cu + ru * math.cos(a), cv + rv * math.sin(a)) for a in angles]
    draw.line(contour_b + [contour_b[0]], fill=_mix(pal["border_rgb"], pal["muted_rgb"], 0.4), width=1)
    bins = 4
    for index, angle in enumerate(angles):
        point = contour_b[index]
        bin_index = int(((angle % (2.0 * math.pi)) / (2.0 * math.pi)) * bins) % bins
        color = series[bin_index]
        nx = math.cos(angle) * (ru * (ib[2] - ib[0]))
        ny = math.sin(angle) * (rv * (ib[3] - ib[1]))
        length = math.hypot(nx, ny) or 1.0
        tip = (point[0] + nx / length * 24.0, point[1] + ny / length * 24.0)
        draw.line([point, tip], fill=color, width=2)
        r = 3.2
        draw.ellipse([point[0] - r, point[1] - r, point[0] + r, point[1] + r], fill=color)
    sector_labels = ["0–90°", "90–180°", "180–270°", "270–360°"]
    entries = [("dot", series[i], sector_labels[i]) for i in range(bins)]
    _draw_legend(
        draw,
        rects[1][0] + 12,
        rects[1][3] - 10,
        entries,
        pal,
        font_size=10,
        title=_t(lang, "normal-angle groups", "法向角分组"),
        anchor="lb",
    )

    # (c) depth layers
    ic = inner(rects[2])
    layer_vs = (0.28, 0.50, 0.72)
    for index, lv in enumerate(layer_vs):
        y = ic[1] + (ic[3] - ic[1]) * lv
        _dashed_line2d(
            draw,
            (ic[0] + (ic[2] - ic[0]) * 0.08, y),
            (ic[0] + (ic[2] - ic[0]) * 0.92, y),
            _mix(series[4], pal["panel_rgb"], 0.35),
            width=1,
            dash=8,
            gap=5,
        )
        _text(
            draw,
            (ic[0] + (ic[2] - ic[0]) * 0.08 - 6, y),
            f"L{index + 1}",
            11,
            series[4],
            True,
            anchor="rm",
        )
    part = [
        _norm_pt(ic, 0.18 + 0.64 * t, 0.80 - 0.16 * t + 0.05 * math.sin(t * math.pi * 2.0))
        for t in np.linspace(0.0, 1.0, 14)
    ]
    draw.polygon(part + [(_norm_pt(ic, 0.82, 0.92)), (_norm_pt(ic, 0.18, 0.92))], fill=_mix(pal["panel_alt_rgb"], pal["panel_rgb"], 0.3))
    for index in range(42):
        t = (index * 0.6180339) % 1.0
        u = 0.20 + 0.60 * t
        base_v = 0.80 - 0.16 * t + 0.05 * math.sin(t * math.pi * 2.0)
        offset = (index % 7 - 3) / 32.0
        v = min(0.90, base_v + offset)
        nearest = min(range(3), key=lambda k: abs(v - layer_vs[k]))
        p = _norm_pt(ic, u, v)
        r = 3.4
        draw.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=series[nearest], outline=pal["panel_rgb"])
    px0, py0 = _norm_pt(ic, 0.10, 0.30)
    px1, py1 = _norm_pt(ic, 0.10, 0.84)
    _arrow2d(draw, (px0, py0), (px1, py1), pal["muted_rgb"], width=2, head=8.0)
    _text(draw, (px0 - 8, (py0 + py1) * 0.5), _t(lang, "depth", "深度"), 11, pal["muted_rgb"], anchor="rm")
    _draw_paragraph(
        draw,
        (ic[0] + 4, ic[3] - 4),
        _t(lang, "points at similar viewing depths are binned into layers of width Δd", "相近观测深度的点归入宽度为 Δd 的分层"),
        11,
        pal["muted_rgb"],
        max(80.0, (ic[2] - ic[0]) * 0.9),
        anchor="lb",
    )

    # (d) planar footprint grid
    idr = inner(rects[3])
    region = (0.14, 0.12, 0.88, 0.86)
    x0, y0 = _norm_pt(idr, region[0], region[1])
    x1, y1 = _norm_pt(idr, region[2], region[3])
    cols, rows = 4, 3
    draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=pal["panel_alt_rgb"], outline=pal["border_rgb"])
    rng = np.random.default_rng(7)
    pts_u = 0.14 + 0.74 * rng.random(46)
    pts_v = 0.12 + 0.74 * rng.random(46)
    cell_points: Dict[Tuple[int, int], List[Tuple[float, float, int]]] = {}
    for index in range(46):
        col = min(cols - 1, int((pts_u[index] - region[0]) / (region[2] - region[0]) * cols))
        row = min(rows - 1, int((pts_v[index] - region[1]) / (region[3] - region[1]) * rows))
        cell_points.setdefault((col, row), []).append((pts_u[index], pts_v[index], index))
    for col in range(cols + 1):
        u = region[0] + (region[2] - region[0]) * col / cols
        a = _norm_pt(idr, u, region[1])
        b = _norm_pt(idr, u, region[3])
        draw.line([a, b], fill=pal["border_rgb"], width=1)
    for row in range(rows + 1):
        v = region[1] + (region[3] - region[1]) * row / rows
        a = _norm_pt(idr, region[0], v)
        b = _norm_pt(idr, region[2], v)
        draw.line([a, b], fill=pal["border_rgb"], width=1)
    for cell_index, ((col, row), members) in enumerate(sorted(cell_points.items())):
        color = series[cell_index % len(series)]
        cu0 = region[0] + (region[2] - region[0]) * col / cols
        cv0 = region[1] + (region[3] - region[1]) * row / rows
        cu1 = region[0] + (region[2] - region[0]) * (col + 1) / cols
        cv1 = region[1] + (region[3] - region[1]) * (row + 1) / rows
        a = _norm_pt(idr, cu0, cv0)
        b = _norm_pt(idr, cu1, cv1)
        draw.rectangle([a[0] + 1, a[1] + 1, b[0] - 1, b[1] - 1], fill=_mix(pal["panel_alt_rgb"], color, 0.14))
        for u, v, _index in members:
            p = _norm_pt(idr, u, v)
            r = 3.4
            draw.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=color, outline=pal["panel_rgb"])
    _draw_paragraph(
        draw,
        (idr[0] + 4, idr[3] - 4),
        _t(lang, "points inside one footprint cell form a cluster; one candidate cone per cluster", "同一 footprint 网格内的点构成一个簇，每簇生成一组候选视点锥"),
        11,
        pal["muted_rgb"],
        max(80.0, (idr[2] - idr[0]) * 0.9),
        anchor="lb",
    )
    _footer(
        draw,
        W,
        H,
        margin,
        _t(lang, "InspectStudio · paper-style schematic · feature clustering", "InspectStudio · 论文式原理示意 · 特征聚类"),
        "",
        pal,
    )
    return image


def render_candidate_schematic(
    *,
    theme: str = "white",
    language: str = "en",
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Image.Image:
    """Coordinate construction and cone-ring candidate viewpoints (Fig. 6)."""
    lang = _clean_language(language)
    image, draw, pal, W, H = _schematic_canvas(1360, 740, width, height, theme)
    series = list(pal["series"])
    margin = 26
    header_h = 72
    footer_h = 26
    _header(
        draw,
        W,
        margin,
        _t(lang, "Candidate viewpoint generation for a feature cluster", "特征簇的候选视点生成"),
        _t(lang, "local frame at the cluster centroid · cone rings at standoff d_opt with deterministic jitter", "簇质心局部坐标系 · 在 d_opt 处按半锥环状采样并加确定性抖动"),
        pal,
    )
    gap = 16
    pw = (W - 2 * margin - gap) // 2
    ph = H - 2 * margin - header_h - footer_h
    left_rect = (margin, margin + header_h, margin + pw, margin + header_h + ph)
    right_rect = (margin + pw + gap, margin + header_h, W - margin, margin + header_h + ph)
    for rect in (left_rect, right_rect):
        _panel_card(draw, rect, pal)
    _panel_caption(draw, left_rect[0] + 14, left_rect[1] + 12, "(a)", _t(lang, "Coordinate system construction", "局部坐标系构建"), pal)
    _panel_caption(draw, right_rect[0] + 14, right_rect[1] + 12, "(b)", _t(lang, "Candidate viewpoint generation", "候选视点生成"), pal)

    # (a) local frame on a curved contour
    ia = (left_rect[0] + 40, left_rect[1] + 64, left_rect[2] - 40, left_rect[3] - 54)
    ts = np.linspace(-1.0, 1.0, 12)
    pts = []
    for t in ts:
        u = 0.52 + 0.34 * t
        v = 0.60 - 0.16 * t * t + 0.05 * t
        pts.append(_norm_pt(ia, u, v))
    curve = []
    for t in np.linspace(-1.0, 1.0, 60):
        u = 0.52 + 0.34 * t
        v = 0.60 - 0.16 * t * t + 0.05 * t
        curve.append(_norm_pt(ia, u, v))
    draw.line(curve, fill=pal["muted_rgb"], width=2)
    for p in pts:
        r = 3.6
        draw.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=series[3], outline=pal["panel_rgb"])
    gc_u = 0.5 * (ia[0] + ia[2])
    gc_v = 0.5 * (ia[1] + ia[3])
    # centroid in normalized coordinates of the contour points
    gc_u, gc_v = float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts]))
    gc = (gc_u, gc_v)
    star = 11
    draw.polygon(
        [
            (gc[0], gc[1] - star),
            (gc[0] + star * 0.3, gc[1] - star * 0.3),
            (gc[0] + star, gc[1]),
            (gc[0] + star * 0.3, gc[1] + star * 0.3),
            (gc[0], gc[1] + star),
            (gc[0] - star * 0.3, gc[1] + star * 0.3),
            (gc[0] - star, gc[1]),
            (gc[0] - star * 0.3, gc[1] - star * 0.3),
        ],
        fill=pal["error_rgb"],
        outline=pal["panel_rgb"],
    )
    _text(draw, (gc[0], gc[1] + 12), "g_c", 13, pal["error_rgb"], True, anchor="ma")
    # normal at the middle of the contour (pointing towards the viewer side)
    mid = pts[len(pts) // 2]
    tx, ty = pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]
    length = math.hypot(tx, ty) or 1.0
    ux, uy = tx / length, ty / length
    # choose the normal on the upper side of the contour
    nx, ny = uy, -ux
    if ny > 0:
        nx, ny = -nx, -ny
    span = min(ia[2] - ia[0], ia[3] - ia[1])
    n_tip = (gc[0] + nx * span * 0.36, gc[1] + ny * span * 0.36)
    _arrow2d(draw, gc, n_tip, series[0], width=3, head=11.0)
    _text(draw, (n_tip[0] + 6, n_tip[1] - 4), "n  (mean normal)", 12, series[0], True, anchor="lm")
    u_tip = (gc[0] + ux * span * 0.34, gc[1] + uy * span * 0.34)
    _arrow2d(draw, gc, u_tip, series[1], width=3, head=10.0)
    _text(draw, (u_tip[0] + 4, u_tip[1] + 12), "u  (tangent)", 12, series[1], True, anchor="lm")
    vx, vy = -uy, ux
    if vy < 0:
        vx, vy = -vx, -vy
    v_tip = (gc[0] + vx * span * 0.26, gc[1] + vy * span * 0.26)
    _arrow2d(draw, gc, v_tip, series[2], width=3, head=10.0)
    _text(draw, (v_tip[0] + 8, v_tip[1] + 6), "v  (tangent)", 12, series[2], True, anchor="lm")
    # cone half-angle around n
    theta = math.radians(30.0)
    n_len = math.hypot(n_tip[0] - gc[0], n_tip[1] - gc[1])
    base_angle = math.atan2(ny, nx)
    for sign in (-1.0, 1.0):
        ex = gc[0] + math.cos(base_angle + sign * theta) * n_len * 1.15
        ey = gc[1] + math.sin(base_angle + sign * theta) * n_len * 1.15
        _dashed_line2d(draw, gc, (ex, ey), _mix(series[0], pal["border_rgb"], 0.35), width=2, dash=7, gap=5)
    arc_r = n_len * 0.45
    arc_pts = [
        (gc[0] + math.cos(base_angle + theta * k / 12.0) * arc_r, gc[1] + math.sin(base_angle + theta * k / 12.0) * arc_r)
        for k in range(13)
    ]
    draw.line(arc_pts, fill=series[0], width=2)
    _text(draw, (arc_pts[-1][0] + 4, arc_pts[-1][1] + 6), "θ_max", 12, series[0], True)
    _draw_paragraph(
        draw,
        (ia[0] + 4, ia[3] - 4),
        _t(lang, "cluster centroid g_c, mean normal n and tangent basis (u, v); candidate directions stay inside θ ≤ θ_max", "簇质心 g_c、平均法向 n 与切向基 (u, v)；候选观测方向位于 θ ≤ θ_max 的半锥内"),
        11,
        pal["muted_rgb"],
        max(80.0, (ia[2] - ia[0]) * 0.9),
        anchor="lb",
    )

    # (b) cone rings of candidate viewpoints
    ib = (right_rect[0] + 30, right_rect[1] + 60, right_rect[2] - 30, right_rect[3] - 58)
    apex = _norm_pt(ib, 0.5, 0.86)
    theta_max = math.radians(34.0)
    axis_len = float(ib[3] - ib[1]) * 0.66
    x_scale = float(ib[2] - ib[0]) * 0.62
    # cone silhouette
    base_v = apex[1] - axis_len * math.cos(theta_max)
    radius_x = x_scale * math.sin(theta_max)
    left_base = (apex[0] - radius_x, base_v)
    right_base = (apex[0] + radius_x, base_v)
    cone_fill = _mix(pal["panel_rgb"], series[3], 0.10)
    draw.polygon([apex, left_base, right_base], fill=cone_fill)
    for base in (left_base, right_base):
        _dashed_line2d(draw, apex, base, _mix(series[3], pal["panel_rgb"], 0.35), width=2, dash=7, gap=5)
    # cone base ellipse
    base_ry = radius_x * 0.18
    draw.ellipse(
        [apex[0] - radius_x, base_v - base_ry, apex[0] + radius_x, base_v + base_ry],
        outline=_mix(series[3], pal["panel_rgb"], 0.35),
        width=2,
    )
    # axis (mean normal)
    axis_top = (apex[0], apex[1] - axis_len * 1.06)
    _dashed_line2d(draw, apex, axis_top, series[0], width=2, dash=8, gap=5)
    _text(draw, (axis_top[0] + 8, axis_top[1]), "n", 13, series[0], True, anchor="lm")
    # rings
    ring_tilts = [theta_max * 0.38, theta_max * 0.72, theta_max]
    ring_colors = [series[4], series[1], series[3]]
    ring_labels = ["θ1", "θ2", "θ_max"]
    ring_count = 6
    for ring_index, (tilt, color) in enumerate(zip(ring_tilts, ring_colors)):
        ring_pts = []
        for k in range(ring_count):
            phi = 2.0 * math.pi * k / ring_count
            radius = axis_len * math.sin(tilt)
            x = apex[0] + radius * math.cos(phi) * (x_scale / max(1e-6, axis_len))
            y = apex[1] - axis_len * math.cos(tilt) + radius * math.sin(phi) * 0.16
            ring_pts.append((x, y))
        loop = ring_pts + [ring_pts[0]]
        draw.line(loop, fill=_mix(color, pal["panel_rgb"], 0.25), width=1)
        for (x, y), phi in zip(ring_pts, [2.0 * math.pi * k / ring_count for k in range(ring_count)]):
            # small camera glyph (triangle + wing) oriented radially outward
            dir_x, dir_y = math.cos(phi), math.sin(phi) * 0.35
            norm = math.hypot(dir_x, dir_y) or 1.0
            dx, dy = dir_x / norm, dir_y / norm
            px, py = -dy, dx
            tip = (x + dx * 9.0, y + dy * 9.0)
            b1 = (x - dx * 5.0 + px * 5.5, y - dy * 5.0 + py * 5.5)
            b2 = (x - dx * 5.0 - px * 5.5, y - dy * 5.0 - py * 5.5)
            draw.polygon([tip, b1, b2], fill=_mix(color, pal["panel_rgb"], 0.15), outline=color)
        label_pt = ring_pts[0]
        _text(draw, (label_pt[0] - 8, label_pt[1] - 12), ring_labels[ring_index], 11, color, True, anchor="rm")
    # d_opt arrow to a candidate on the outermost ring
    phi = 2.0 * math.pi * 1 / ring_count
    radius = axis_len * math.sin(theta_max)
    cp = (
        apex[0] + radius * math.cos(phi) * (x_scale / max(1e-6, axis_len)),
        apex[1] - axis_len * math.cos(theta_max) + radius * math.sin(phi) * 0.16,
    )
    _dashed_line2d(draw, apex, cp, pal["text_rgb"], width=2, dash=7, gap=4)
    _text(draw, ((apex[0] + cp[0]) * 0.5 - 12, (apex[1] + cp[1]) * 0.5), "d_opt", 12, pal["text_rgb"], True, anchor="rm")
    _text(draw, (apex[0], apex[1] + 10), "g_c", 13, pal["error_rgb"], True, anchor="ma")
    # theta arc at apex between axis and right cone edge
    arc_r = min(70.0, axis_len * 0.30)
    arc = []
    for k in range(13):
        ang = -math.pi * 0.5 + theta_max * k / 12.0
        arc.append((apex[0] + math.cos(ang) * arc_r, apex[1] + math.sin(ang) * arc_r))
    draw.line(arc, fill=series[0], width=2)
    _text(draw, (arc[-1][0] + 4, arc[-1][1] + 4), "θ_max", 12, series[0], True)
    _chip(
        draw,
        (right_rect[0] + 14, right_rect[3] - 14),
        "p_cand = g_c + d_opt · d(θ, φ)",
        fg=pal["text_rgb"],
        bg=pal["panel_alt_rgb"],
        border=pal["border_rgb"],
        size=12,
        bold=False,
        anchor="lb",
    )
    _footer(
        draw,
        W,
        H,
        margin,
        _t(lang, "InspectStudio · paper-style schematic · candidate viewpoints", "InspectStudio · 论文式原理示意 · 候选视点"),
        "",
        pal,
    )
    return image


def _segment_rect_hit(
    a: Tuple[float, float],
    b: Tuple[float, float],
    rect: Tuple[float, float, float, float],
) -> Optional[float]:
    """Liang–Barsky clip: first parameter t∈[0,1] where a→b enters rect."""
    x0, y0, x1, y1 = (float(v) for v in rect)
    dx, dy = b[0] - a[0], b[1] - a[1]
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, a[0] - x0),
        (dx, x1 - a[0]),
        (-dy, a[1] - y0),
        (dy, y1 - a[1]),
    ):
        if abs(p) < 1e-12:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    if t0 > t1:
        return None
    return t0


def render_measurability_schematic(
    *,
    theme: str = "white",
    language: str = "en",
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Image.Image:
    """Depth-consistency measurability illustration (Fig. 7 of the FMQ paper)."""
    lang = _clean_language(language)
    image, draw, pal, W, H = _schematic_canvas(1360, 780, width, height, theme)
    margin = 26
    header_h = 74
    footer_h = 26
    _header(
        draw,
        W,
        margin,
        _t(lang, "Feature-point measurability determination", "特征点可测性判定"),
        _t(
            lang,
            "a feature point is measurable iff both the nominal point p and its inward offset p + d_thr·n_in are visible",
            "特征点可测当且仅当名义点 p 与向内偏移点 p + d_thr·n_in 同时可见",
        ),
        pal,
    )
    panel = (margin, margin + header_h, W - margin, H - margin - footer_h)
    _panel_card(draw, panel, pal)
    inner = (panel[0] + 30, panel[1] + 30, panel[2] - 30, panel[3] - 44)

    # Geometry in pixel space of the inner rect.
    ix0, iy0, ix1, iy1 = inner
    iw, ih = ix1 - ix0, iy1 - iy0
    center = (ix0 + iw * 0.66, iy0 + ih * 0.54)
    rx, ry = iw * 0.23, ih * 0.31
    offset_px = min(rx, ry) * 0.24
    eye = (ix0 + iw * 0.10, iy0 + ih * 0.20)
    occluder = (
        ix0 + iw * 0.315,
        iy0 + ih * 0.34,
        ix0 + iw * 0.375,
        iy0 + ih * 0.72,
    )
    count = 28
    points: List[Tuple[float, float]] = []
    aux_points: List[Tuple[float, float]] = []
    inward: List[Tuple[float, float]] = []
    for index in range(count):
        theta = 2.0 * math.pi * index / count
        px = center[0] + rx * math.cos(theta)
        py = center[1] + ry * math.sin(theta)
        points.append((px, py))
        dx, dy = center[0] - px, center[1] - py
        length = math.hypot(dx, dy) or 1.0
        nx, ny = dx / length, dy / length
        inward.append((nx, ny))
        aux_points.append((px + nx * offset_px, py + ny * offset_px))
    occluded: List[bool] = []
    hits: List[Optional[float]] = []
    for point in points:
        t = _segment_rect_hit(eye, point, occluder)
        hits.append(t)
        occluded.append(t is not None)

    # Camera body.
    cam_cx, cam_cy = eye
    draw.rounded_rectangle(
        [cam_cx - 34, cam_cy - 24, cam_cx + 26, cam_cy + 22],
        radius=6,
        fill=pal["panel_alt_rgb"],
        outline=pal["muted_rgb"],
        width=2,
    )
    draw.polygon(
        [(cam_cx + 26, cam_cy - 10), (cam_cx + 46, cam_cy - 18), (cam_cx + 46, cam_cy + 16), (cam_cx + 26, cam_cy + 8)],
        fill=pal["panel_alt_rgb"],
        outline=pal["muted_rgb"],
    )
    draw.ellipse([cam_cx - 8, cam_cy - 8, cam_cx + 8, cam_cy + 8], fill=pal["accent_rgb"])
    _text(draw, (cam_cx - 4, cam_cy - 46), _t(lang, "Structured-light camera", "结构光相机"), 12, pal["text_rgb"], True, anchor="ma")

    # Rays: draw after occluder? Draw rays first, then occluder on top translucent.
    for index, point in enumerate(points):
        if occluded[index]:
            _dashed_line2d(draw, eye, point, pal["error_rgb"], width=2, dash=9, gap=5)
        else:
            draw.line([eye, point], fill=_mix(pal["ok_rgb"], pal["accent_rgb"], 0.35), width=1)
    # Occluder slab.
    draw.rounded_rectangle(
        [occluder[0], occluder[1], occluder[2], occluder[3]],
        radius=6,
        fill=_mix(pal["panel_alt_rgb"], pal["mesh_rgb"], 0.45),
        outline=pal["muted_rgb"],
        width=2,
    )
    _text(
        draw,
        ((occluder[0] + occluder[2]) * 0.5, occluder[3] + 8),
        _t(lang, "wall / occluder", "孔壁 / 遮挡物"),
        11,
        pal["muted_rgb"],
        anchor="ma",
    )
    # Contours.
    draw.line(points + [points[0]], fill=series_color(pal, 3), width=3)
    aux_pts = [(p[0], p[1]) for p in aux_points]
    _dashed_polyline2d(draw, aux_pts + [aux_pts[0]], series_color(pal, 4), width=2, dash=8, gap=5)
    # Sample points.
    for index, point in enumerate(points):
        r = 4.6
        if occluded[index]:
            draw.line([(point[0] - 6, point[1] - 6), (point[0] + 6, point[1] + 6)], fill=pal["error_rgb"], width=3)
            draw.line([(point[0] - 6, point[1] + 6), (point[0] + 6, point[1] - 6)], fill=pal["error_rgb"], width=3)
        else:
            draw.ellipse(
                [point[0] - r, point[1] - r, point[0] + r, point[1] + r],
                fill=pal["ok_rgb"],
                outline=pal["panel_rgb"],
            )
    # d_thr annotation on a visible point (top of ellipse).
    ann_index = int(np.argmin([math.hypot(p[0] - center[0] - rx * 0.35, p[1] - center[1] + ry * 0.92) for p in points]))
    if not occluded[ann_index]:
        p = points[ann_index]
        q = aux_points[ann_index]
        mid = ((p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5)
        _arrow2d(draw, mid, q, series_color(pal, 4), width=2, head=8.0)
        _text(draw, (mid[0] + 10, mid[1] - 8), "d_thr", 12, series_color(pal, 4), True)
    # Mark an occluded contour segment explicitly with a red dashed overlay.
    for index in range(count):
        if occluded[index] and occluded[(index + 1) % count]:
            _dashed_line2d(draw, points[index], points[(index + 1) % count], pal["error_rgb"], width=4, dash=6, gap=4)

    _draw_legend(
        draw,
        panel[0] + 14,
        panel[3] - 12,
        [
            ("line", series_color(pal, 3), _t(lang, "Nominal contour", "名义轮廓")),
            ("dash", series_color(pal, 4), _t(lang, "Auxiliary contour p + d_thr·n_in", "辅助轮廓 p + d_thr·n_in")),
            ("line", _mix(pal["ok_rgb"], pal["accent_rgb"], 0.35), _t(lang, "Visible camera ray", "可见相机射线")),
            ("dash", pal["error_rgb"], _t(lang, "Occluded ray / occluded segment", "被遮挡射线 / 遮挡段")),
            ("dot", pal["ok_rgb"], _t(lang, "Measurable point", "可测点")),
            ("dash", pal["error_rgb"], _t(lang, "Not measurable (aux point occluded)", "不可测（辅助点被遮挡）")),
        ],
        pal,
        font_size=12,
        title=_t(lang, "Legend", "图例"),
        anchor="lb",
    )
    _chip(
        draw,
        (panel[2] - 14, panel[1] + 14),
        _t(
            lang,
            "measurable(p)  iff  V(p) ∧ V(p + d_thr·n_in)",
            "可测(p) 当且仅当 V(p) ∧ V(p + d_thr·n_in)",
        ),
        fg=pal["text_rgb"],
        bg=pal["panel_alt_rgb"],
        border=pal["border_rgb"],
        size=12,
        bold=False,
        anchor="rt",
    )
    _footer(
        draw,
        W,
        H,
        margin,
        _t(lang, "InspectStudio · paper-style schematic · depth-consistency measurability", "InspectStudio · 论文式原理示意 · 深度一致性可测判定"),
        "",
        pal,
    )
    return image


def series_color(palette: Mapping[str, Any], index: int) -> Tuple[int, int, int]:
    series = palette.get("series") or ((47, 129, 247),)
    return _rgb(series[int(index) % len(series)])


_SCHEMATIC_RENDERERS = {
    "framework": render_framework_schematic,
    "clustering": render_clustering_schematic,
    "candidate_viewpoints": render_candidate_schematic,
    "measurability": render_measurability_schematic,
}


def render_schematic(
    name: str,
    *,
    theme: str = "white",
    language: str = "en",
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Image.Image:
    """Renders one named schematic; unknown names raise :class:`FigureError`."""
    key = str(name or "").strip().lower()
    renderer = _SCHEMATIC_RENDERERS.get(key)
    if renderer is None:
        raise FigureError(
            f"unknown schematic {name!r}; available: {', '.join(SCHEMATIC_NAMES)}"
        )
    return renderer(theme=theme, language=language, width=width, height=height)


# ---------------------------------------------------------------------------
# Unified export API + CLI
# ---------------------------------------------------------------------------
def render_figure_set(
    kind: str,
    *,
    workpiece: Optional[Mapping[str, Any]] = None,
    payload: Optional[Mapping[str, Any]] = None,
    cone: Any = None,
    theme: str = "white",
    grid: bool = False,
    language: str = "en",
    options: Optional[Mapping[str, Any]] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Dict[str, Image.Image]:
    """Renders one figure kind -> ``{file_stem: PIL.Image}`` (deterministic)."""
    key = str(kind or "").strip().lower()
    theme = figure_style.normalize_scene_theme(theme)
    lang = _clean_language(language)
    if key == "scene":
        kwargs: Dict[str, Any] = {}
        if width:
            kwargs["width"] = int(width)
        if height:
            kwargs["height"] = int(height)
        image = render_scene_view(
            payload,
            workpiece=workpiece,
            theme=theme,
            grid=bool(grid),
            language=lang,
            **kwargs,
        )
        return {"scene": image}
    if key == "feature":
        kwargs = {}
        if width:
            kwargs["width"] = int(width)
        if height:
            kwargs["height"] = int(height)
        image = render_feature_sheet(
            workpiece,
            payload=payload,
            cone=cone,
            options=options,
            theme=theme,
            grid=bool(grid),
            language=lang,
            **kwargs,
        )
        return {"feature_sheet": image}
    if key == "compare":
        kwargs = {}
        if width:
            kwargs["width"] = int(width)
        if height:
            kwargs["height"] = int(height)
        image = render_method_comparison(
            workpiece,
            payload=payload,
            cone=cone,
            options=options,
            theme=theme,
            language=lang,
            **kwargs,
        )
        return {"method_comparison": image}
    if key == "observability":
        kwargs = {}
        if width:
            kwargs["width"] = int(width)
        if height:
            kwargs["height"] = int(height)
        image = render_observability_figure(
            workpiece,
            payload=payload,
            cone=cone,
            options=options,
            theme=theme,
            grid=bool(grid),
            language=lang,
            **kwargs,
        )
        return {"observability": image}
    if key == "schematic":
        return {
            name: render_schematic(
                name,
                theme=theme,
                language=lang,
                width=width,
                height=height,
            )
            for name in SCHEMATIC_NAMES
        }
    raise FigureError(
        f"unknown figure kind {kind!r}; available: {', '.join(FIGURE_KINDS)}"
    )


def export_figures(
    kind: str,
    out_dir: str | os.PathLike[str],
    *,
    prefix: str = "",
    **kwargs: Any,
) -> List[Path]:
    """Renders and writes PNG files; returns the written paths in order."""
    requested = str(kind or "").strip().lower()
    kinds = FIGURE_KINDS if requested == "all" else (requested,)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for item in kinds:
        images = render_figure_set(item, **kwargs)
        for name, image in images.items():
            filename = f"{prefix}{name}.png"
            path = target / filename
            image.save(path, format="PNG")
            written.append(path)
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m sim.paper_figures --figure all --out results/figures``."""
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(
        description="Export InspectStudio paper-style figures (PNG)."
    )
    parser.add_argument("--figure", default="all", help="figure kind or 'all'")
    parser.add_argument("--part", default="", help="workpiece mesh (STL/OBJ/PLY/STEP/IGES)")
    parser.add_argument("--out", default="", help="output directory (default: results/figures)")
    parser.add_argument("--theme", default="white", choices=list(figure_style.SCENE_THEME_NAMES))
    parser.add_argument("--grid", action="store_true", help="draw the ground grid")
    parser.add_argument("--language", default="en", choices=list(LANGUAGE_CHOICES))
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--height", type=int, default=0)
    args = parser.parse_args(list(argv) if argv is not None else None)
    requested = str(args.figure).strip().lower()
    if requested != "all" and requested not in FIGURE_KINDS:
        print(f"unknown figure kind: {requested}", file=sys.stderr)
        return 2
    workpiece = None
    payload = None
    if args.part:
        try:
            from sim import scene_builder

            data = scene_builder.SceneBuilder().load_mesh(args.part)
            workpiece = {
                "vertices": np.asarray(data.vertices, dtype=float).tolist(),
                "triangles": np.asarray(data.triangles, dtype=int).tolist(),
            }
            payload = {"scene_dataset": {"workpiece": workpiece}}
        except Exception as exc:
            print(f"failed to load workpiece: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
    elif requested != "schematic":
        print("a workpiece is required for this figure kind (--part)", file=sys.stderr)
        return 2
    out_dir = args.out or os.path.join("results", "figures")
    kwargs: Dict[str, Any] = {
        "workpiece": workpiece,
        "payload": payload,
        "theme": args.theme,
        "grid": bool(args.grid),
        "language": args.language,
    }
    if args.width:
        kwargs["width"] = int(args.width)
    if args.height:
        kwargs["height"] = int(args.height)
    try:
        paths = export_figures(requested, out_dir, **kwargs)
    except Exception as exc:
        print(f"figure export failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "status": "ok",
                "kind": requested,
                "files": [str(path) for path in paths],
                "out_dir": str(out_dir),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())



