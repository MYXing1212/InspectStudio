# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four-stage InfoField3D dashboard rendered with NumPy + Pillow.

The window does not need matplotlib/OpenGL: the sampled surface, field volume
and optimisation path are drawn directly into an RGB image that is uploaded to
a DearPyGui dynamic texture.  The four panels follow InfoField3D's own demo:

1. task-weighted surface points  (surface weights)
2. information field J(x) sampled through the camera workspace
3. feasible region: workspace box minus the exclusion ball
4. view optimisation: gradient-guided path, best camera frustum, score curve

``render_dashboard`` also accepts a single stage name so the Studio window can
zoom one stage into the full panel.  Pure function of ``InfoFieldResult``;
no GUI state is read here.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sim import camera_sim
from sim.infofield_planner import InfoFieldResult

__all__ = [
    "INFOFIELD_IMG_W",
    "INFOFIELD_IMG_H",
    "INFOFIELD_STAGES",
    "INFOFIELD_STAGE_LABELS",
    "render_dashboard",
]

INFOFIELD_IMG_W = 1400
INFOFIELD_IMG_H = 900

INFOFIELD_STAGES: Tuple[str, ...] = ("overview", "weights", "field", "feasible", "optimize")
INFOFIELD_STAGE_LABELS: Tuple[str, ...] = (
    "四阶段总览",
    "① 任务权重",
    "② 信息场 J(x)",
    "③ 可行域",
    "④ 视点优化",
)

# --- palette (aligned with the InfoField3D demo + Studio dark theme) --------
BG = (6, 14, 27)
PANEL_BG = (9, 22, 39)
PANEL_BG_ALT = (12, 27, 47)
BORDER = (32, 61, 91)
GRID = (28, 52, 78)
TEXT = (232, 242, 255)
MUTED = (143, 169, 197)
MINT = (107, 235, 204)
AMBER = (255, 184, 66)
BLUE = (101, 176, 255)
LILAC = (204, 165, 255)
RED = (255, 92, 70)
WHITE = (245, 250, 255)

#: InfoField3D's six-stop information-field palette (blue -> red).
FIELD_STOPS: Tuple[str, ...] = (
    "#143b89", "#0f93ff", "#15f2e2", "#c4ff65", "#ffad32", "#ff3926",
)
#: Task-weight palette: cool low relevance -> warm high relevance.
WEIGHT_STOPS: Tuple[str, ...] = (
    "#12365c", "#1c6b8f", "#1fa6b8", "#59d7b0", "#c8ef74", "#ffd166", "#ff9d3c", "#ff5a2e",
)


def _rgb(hex_or_tuple: Any) -> Tuple[int, int, int]:
    if isinstance(hex_or_tuple, str):
        value = hex_or_tuple.lstrip("#")
        return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))
    return tuple(int(v) for v in hex_or_tuple[:3])


def _ramp(level: float, stops: Sequence[Any]) -> Tuple[int, int, int]:
    """Piecewise-linear colour ramp, ``level`` clipped to [0, 1]."""
    t = float(np.clip(level, 0.0, 1.0)) * (len(stops) - 1)
    i = int(math.floor(t))
    if i >= len(stops) - 1:
        return _rgb(stops[-1])
    f = t - i
    a, b = _rgb(stops[i]), _rgb(stops[i + 1])
    return tuple(int(round(a[k] + (b[k] - a[k]) * f)) for k in range(3))


# ---------------------------------------------------------------------------
# Fonts
# ---------------------------------------------------------------------------
_FONT_CACHE: Dict[Tuple[int, bool], Any] = {}


def _font(size: int, bold: bool = False):
    key = (int(size), bool(bold))
    cached = _FONT_CACHE.get(key)
    if cached is not None:
        return cached
    font = None
    candidates = (
        ("C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/simhei.ttf")
        if bold
        else ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf")
    )
    for path in candidates:
        try:
            font = ImageFont.truetype(path, int(size))
            break
        except OSError:
            continue
    if font is None:
        font = camera_sim._font(int(size))
    _FONT_CACHE[key] = font
    return font


def _text(draw: ImageDraw.ImageDraw, xy: Tuple[float, float], text: str, size: int = 15,
          fill: Any = TEXT, bold: bool = False, anchor: str = "la") -> None:
    draw.text((int(round(xy[0])), int(round(xy[1]))), str(text), font=_font(size, bold),
              fill=fill, anchor=anchor)


def _text_width(draw: ImageDraw.ImageDraw, text: str, size: int = 15, bold: bool = False) -> float:
    try:
        return float(draw.textlength(str(text), font=_font(size, bold)))
    except Exception:  # pragma: no cover - old Pillow
        return float(len(str(text))) * size * 0.55


# ---------------------------------------------------------------------------
# 3D -> 2D projection (orthographic, consistent across all four panels)
# ---------------------------------------------------------------------------
_VIEW_DIR = np.array([0.60, -0.70, 0.42], dtype=float)
_VIEW_DIR = _VIEW_DIR / np.linalg.norm(_VIEW_DIR)


class _Projection:
    def __init__(self, points_mm: np.ndarray, bounds_mm: np.ndarray, rect: Tuple[float, float, float, float],
                 view_dir: np.ndarray = _VIEW_DIR, pad: float = 20.0) -> None:
        self.eye_dir = np.asarray(view_dir, dtype=float) / np.linalg.norm(view_dir)
        forward = -self.eye_dir
        right = np.cross(forward, [0.0, 0.0, 1.0])
        if np.linalg.norm(right) < 1e-9:
            right = np.array([1.0, 0.0, 0.0])
        self.right = right / np.linalg.norm(right)
        self.up = np.cross(self.right, forward)
        self.center = 0.5 * (bounds_mm[:, 0] + bounds_mm[:, 1])
        corners = np.array([[x, y, z] for x in bounds_mm[0] for y in bounds_mm[1]
                            for z in bounds_mm[2]], dtype=float)
        sample = np.vstack([corners, np.asarray(points_mm, dtype=float).reshape(-1, 3)])
        u = (sample - self.center) @ self.right
        v = (sample - self.center) @ self.up
        x0, y0, x1, y1 = rect
        avail_w = max(1.0, x1 - x0 - 2.0 * pad)
        avail_h = max(1.0, y1 - y0 - 2.0 * pad)
        span_u = max(1e-6, float(u.max() - u.min()))
        span_v = max(1e-6, float(v.max() - v.min()))
        self.scale = min(avail_w / span_u, avail_h / span_v) * 0.94
        self.cx = 0.5 * (x0 + x1) - 0.5 * (u.max() + u.min()) * self.scale
        self.cy = 0.5 * (y0 + y1) + 0.5 * (v.max() + v.min()) * self.scale

    def uv(self, points_mm: np.ndarray) -> np.ndarray:
        pts = np.asarray(points_mm, dtype=float).reshape(-1, 3)
        u = (pts - self.center) @ self.right
        v = (pts - self.center) @ self.up
        return np.column_stack([self.cx + u * self.scale, self.cy - v * self.scale])

    def depth(self, points_mm: np.ndarray) -> np.ndarray:
        return (np.asarray(points_mm, dtype=float).reshape(-1, 3) - self.center) @ self.eye_dir

    def one(self, point_mm: Sequence[float]) -> Tuple[float, float]:
        xy = self.uv(np.asarray(point_mm, dtype=float).reshape(1, 3))[0]
        return float(xy[0]), float(xy[1])


def _view_dir_for(result: InfoFieldResult) -> np.ndarray:
    """Look from the front-right/up, similar to Studio's default orbit view."""
    return _VIEW_DIR


# ---------------------------------------------------------------------------
# Drawing primitives
# ---------------------------------------------------------------------------
def _dashed_line(draw: ImageDraw.ImageDraw, a: Tuple[float, float], b: Tuple[float, float],
                 fill: Any, width: int = 1, dash: int = 5, gap: int = 4) -> None:
    x0, y0 = a
    x1, y1 = b
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 1e-6:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    pos = 0.0
    while pos < length:
        end = min(length, pos + dash)
        draw.line([(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
                  fill=fill, width=width)
        pos += dash + gap


def _draw_box(draw: ImageDraw.ImageDraw, proj: _Projection, bounds_mm: np.ndarray,
              fill: Any, width: int = 1) -> None:
    lo, hi = bounds_mm[:, 0], bounds_mm[:, 1]
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                        for z in (lo[2], hi[2])], dtype=float)
    uv = proj.uv(corners)
    edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
    for i, j in edges:
        draw.line([tuple(uv[i]), tuple(uv[j])], fill=fill, width=width)


def _draw_ball(draw: ImageDraw.ImageDraw, proj: _Projection, center_mm: np.ndarray, radius_mm: float,
               fill: Any = LILAC, width: int = 1) -> None:
    t = np.linspace(0.0, 2.0 * math.pi, 72)
    c = np.asarray(center_mm, dtype=float)
    r = float(radius_mm)
    rings = (
        np.column_stack([np.cos(t) * r, np.sin(t) * r, np.zeros_like(t)]),
        np.column_stack([np.cos(t) * r, np.zeros_like(t), np.sin(t) * r]),
        np.column_stack([np.zeros_like(t), np.cos(t) * r, np.sin(t) * r]),
    )
    for ring in rings:
        uv = proj.uv(c + ring)
        draw.line([tuple(p) for p in uv], fill=fill, width=width)


def _draw_axes(draw: ImageDraw.ImageDraw, x: float, y: float, size: float = 26.0) -> None:
    origin = (x, y)
    for vec, color, name in (
        ((1.0, 0.0, 0.0), (255, 110, 90), "X"),
        ((0.0, 1.0, 0.0), (120, 230, 130), "Y"),
        ((0.0, 0.0, 1.0), (110, 170, 255), "Z"),
    ):
        # Project a unit world axis with the same screen handedness: X right, Y back/up, Z up.
        # A compact pictorial triad is clearer than a mathematically rotated one in a corner.
        if name == "X":
            ex, ey = x + size, y
        elif name == "Y":
            ex, ey = x + size * 0.55, y - size * 0.4
        else:
            ex, ey = x, y - size
        draw.line([origin, (ex, ey)], fill=color, width=2)
        _text(draw, (ex + 2, ey - 12), name, 11, color, True)


def _frustum(eye_mm: Sequence[float], look_at_mm: Sequence[float], fov_deg: float,
             aspect: float = 1.6, depth_mm: Optional[float] = None) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    eye = np.asarray(eye_mm, dtype=float).reshape(3)
    target = np.asarray(look_at_mm, dtype=float).reshape(3)
    delta = target - eye
    dist = float(np.linalg.norm(delta))
    if dist < 1e-9:
        delta = np.array([0.0, 0.0, -1.0])
        dist = 1.0
    d = delta / dist
    right = np.cross(d, [0.0, 0.0, 1.0])
    if np.linalg.norm(right) < 1e-8:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, d)
    depth = float(depth_mm) if depth_mm is not None else max(80.0, min(260.0, 0.35 * dist))
    hw = math.tan(math.radians(float(fov_deg)) * 0.5) * depth
    hh = hw / max(0.3, float(aspect))
    face = eye + d * depth
    corners = [
        face - right * hw - up * hh,
        face + right * hw - up * hh,
        face + right * hw + up * hh,
        face - right * hw + up * hh,
    ]
    points = np.vstack([eye, *corners])
    lines = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
    return points, lines


def _draw_frustum(draw: ImageDraw.ImageDraw, proj: _Projection, eye_mm: Sequence[float],
                  look_at_mm: Sequence[float], fov_deg: float, color: Any = MINT,
                  width: int = 2, outline: Any = (4, 12, 20), depth_mm: Optional[float] = None) -> None:
    points, lines = _frustum(eye_mm, look_at_mm, fov_deg, depth_mm=depth_mm)
    uv = proj.uv(points)
    for i, j in lines:
        draw.line([tuple(uv[i]), tuple(uv[j])], fill=outline, width=width + 2)
    for i, j in lines:
        draw.line([tuple(uv[i]), tuple(uv[j])], fill=color, width=width)


def _draw_arrow(draw: ImageDraw.ImageDraw, a: Tuple[float, float], b: Tuple[float, float],
                color: Any, width: int = 2, head: float = 9.0, outline: Any = None) -> None:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return
    ux, uy = dx / length, dy / length
    tip = b
    base = (b[0] - ux * head, b[1] - uy * head)
    wing = 0.55 * head
    left = (base[0] - uy * wing, base[1] + ux * wing)
    right = (base[0] + uy * wing, base[1] - ux * wing)
    if outline is not None:
        draw.line([a, tip], fill=outline, width=width + 2)
        draw.line([left, tip, right], fill=outline, width=width + 3)
    draw.line([a, base], fill=color, width=width)
    draw.polygon([tip, left, right], fill=color)


def _splat(draw: ImageDraw.ImageDraw, xy: np.ndarray, colors: Sequence[Tuple[int, int, int]],
           sizes: Sequence[float], alphas: Sequence[int], depth: Optional[np.ndarray] = None) -> None:
    """Draw anti-aliased-ish point splats on an RGBA overlay (far to near)."""
    n = len(xy)
    order = np.argsort(depth) if depth is not None else np.arange(n)
    for i in order:
        x, y = xy[i]
        r = 0.5 * float(sizes[i])
        if r <= 0.3:
            continue
        c = colors[i]
        a = int(alphas[i])
        if a <= 0:
            continue
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(c[0], c[1], c[2], a))


def _composite(base: Image.Image, fn) -> Image.Image:
    """Draw onto a transparent layer with ``fn(draw)`` and composite over base."""
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    fn(ImageDraw.Draw(layer))
    return Image.alpha_composite(base, layer)


def _colorbar(draw: ImageDraw.ImageDraw, x: float, y: float, w: float, h: float,
              stops: Sequence[Any], low: str, high: str, caption: str = "") -> None:
    """Horizontal gradient bar with numeric ends; dark backing for readability."""
    pad = 4
    backing = (x - pad, y - 3, x + w + pad, y + h + 22)
    draw.rounded_rectangle(backing, radius=4, fill=(5, 13, 24, 220))
    n = max(2, int(w))
    for i in range(n):
        c = _ramp(i / (n - 1), stops)
        draw.line([(x + i, y), (x + i, y + h)], fill=c)
    draw.rectangle((x, y, x + w, y + h), outline=(70, 98, 128))
    _text(draw, (x, y + h + 3), low, 10, MUTED)
    _text(draw, (x + w, y + h + 3), high, 10, MUTED, anchor="ra")
    if caption:
        _text(draw, (x + w / 2, y - 13), caption, 10, MUTED, anchor="ma")


# ---------------------------------------------------------------------------
# Field particles
# ---------------------------------------------------------------------------
def _trilinear(values: np.ndarray, bounds_mm: np.ndarray, xyz_mm: np.ndarray) -> np.ndarray:
    """Trilinear interpolation of field grid values at arbitrary workspace points."""
    nx, ny, nz = values.shape
    lo, hi = bounds_mm[:, 0], bounds_mm[:, 1]
    span = np.maximum(hi - lo, 1e-9)
    g = (np.clip(xyz_mm, lo, hi) - lo) / span
    gx, gy, gz = g[:, 0] * (nx - 1), g[:, 1] * (ny - 1), g[:, 2] * (nz - 1)
    x0 = np.clip(np.floor(gx).astype(int), 0, nx - 2); fx = gx - x0
    y0 = np.clip(np.floor(gy).astype(int), 0, ny - 2); fy = gy - y0
    z0 = np.clip(np.floor(gz).astype(int), 0, nz - 2); fz = gz - z0
    out = np.zeros(len(xyz_mm), dtype=float)
    for dx, wx in ((0, 1.0 - fx), (1, fx)):
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            for dz, wz in ((0, 1.0 - fz), (1, fz)):
                out += values[x0 + dx, y0 + dy, z0 + dz] * wx * wy * wz
    return out


def _field_particles(result: InfoFieldResult, count: int = 4200, seed: int = 11):
    rng = np.random.default_rng(seed)
    lo, hi = result.bounds_mm[:, 0], result.bounds_mm[:, 1]
    xyz = lo + rng.random((count, 3)) * (hi - lo)
    vals = _trilinear(result.field_grid_values, result.bounds_mm, xyz)
    legal = np.linalg.norm(xyz - result.ball_center_mm, axis=1) >= result.ball_radius_mm
    return xyz, vals, legal


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
def _panel_shell(width: int, height: int, title: str, subtitle: str, badge: str = "") -> Tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGBA", (int(width), int(height)), PANEL_BG + (255,))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((0, 0, width - 1, height - 1), radius=10, fill=PANEL_BG, outline=BORDER, width=1)
    _text(draw, (18, 12), title, 20, WHITE, True)
    if badge:
        tw = _text_width(draw, title, 20, True)
        _text(draw, (18 + tw + 12, 17), badge, 12, MINT, True)
    if subtitle:
        _text(draw, (18, 40), subtitle, 12, MUTED)
    return img, draw


def _surface_colors(result: InfoFieldResult, dim: bool = True):
    p95 = float(np.percentile(result.weights, 95)) if len(result.weights) else 1.0
    level = np.clip(result.weights / max(p95, 1e-9), 0.0, 1.0)
    colors = [_ramp(v, WEIGHT_STOPS) for v in level]
    return colors, level


def _draw_surface_context(draw: ImageDraw.ImageDraw, proj: _Projection, result: InfoFieldResult,
                          alpha: int = 70, size: float = 2.4, color: Tuple[int, int, int] = (62, 108, 145)) -> None:
    xy = proj.uv(result.points_mm)
    depth = proj.depth(result.points_mm)
    _splat(draw, xy, [color] * len(xy), [size] * len(xy), [alpha] * len(xy), depth)


def _panel_weights(img: Image.Image, result: InfoFieldResult) -> Image.Image:
    w, h = img.size
    content = (16, 66, w - 16, h - 34)
    # Fit the surface itself, not the (much larger) camera workspace: this is
    # the "surface weights" stage, and the part must fill the panel.
    lo, hi = result.points_mm.min(axis=0), result.points_mm.max(axis=0)
    pad = 0.10 * np.maximum(hi - lo, 1e-6)
    part_bounds = np.column_stack([lo - pad, hi + pad])
    proj = _Projection(result.points_mm, part_bounds, content, _view_dir_for(result), pad=24)
    colors, level = _surface_colors(result)
    xy = proj.uv(result.points_mm)
    depth = proj.depth(result.points_mm)
    sizes = [3.0 + 5.0 * float(v) for v in level]
    alphas = [int(120 + 135 * float(v)) for v in level]
    def layer(d):
        _splat(d, xy, colors, sizes, alphas, depth)
    img = _composite(img, layer)
    draw = ImageDraw.Draw(img)
    _colorbar(draw, w - 190, 22, 150, 9, WEIGHT_STOPS,
              f"{float(result.weights.min()):.2f}", f"{float(result.weights.max()):.2f}", "任务权重 w")
    _text(draw, (18, h - 24), "热色 = 任务更相关；冷色 = 低相关（每点按任务模式加权）", 12, MUTED)
    _draw_axes(draw, 42, h - 50, 22)
    return img


def _panel_field(img: Image.Image, result: InfoFieldResult) -> Image.Image:
    w, h = img.size
    draw = ImageDraw.Draw(img)
    content = (16, 66, w - 16, h - 34)
    proj = _Projection(result.points_mm, result.bounds_mm, content, _view_dir_for(result), pad=18)
    xyz, vals, legal = _field_particles(result)
    vmax = max(float(np.percentile(vals, 99.0)) if len(vals) else 1.0, 1e-9)
    level = np.clip(vals / vmax, 0.0, 1.0)
    xy = proj.uv(xyz)
    depth = proj.depth(xyz)
    colors = [_ramp(float(v), FIELD_STOPS) for v in level]
    sizes = [1.8 + 3.2 * float(v) for v in level]
    alphas = [int(18 + 170 * float(v) ** 1.25) for v in level]
    def layer(d):
        _draw_surface_context(d, proj, result, alpha=36, size=1.8)
        _splat(d, xy, colors, sizes, alphas, depth)
    img = _composite(img, layer)
    draw = ImageDraw.Draw(img)
    _draw_box(draw, proj, result.bounds_mm, (36, 68, 98), 1)
    _colorbar(draw, w - 190, 22, 150, 9, FIELD_STOPS, "0", f"{vmax:.3f}", "信息场 J(x)")
    _text(draw, (18, h - 24), "J(x) 是相机位置的连续可微函数：亮色 = 该机位可获取更多任务信息", 12, MUTED)
    _draw_axes(draw, 42, h - 50, 22)
    return img


def _panel_feasible(img: Image.Image, result: InfoFieldResult) -> Image.Image:
    w, h = img.size
    draw = ImageDraw.Draw(img)
    content = (16, 66, w - 16, h - 34)
    proj = _Projection(result.points_mm, result.bounds_mm, content, _view_dir_for(result), pad=18)
    xyz, vals, legal = _field_particles(result)
    vmax = max(float(np.percentile(vals, 99.0)) if len(vals) else 1.0, 1e-9)
    level = np.clip(vals / vmax, 0.0, 1.0)
    xy = proj.uv(xyz)
    depth = proj.depth(xyz)
    def layer(d):
        _draw_surface_context(d, proj, result, alpha=34, size=1.8)
        # Legal particles only: the feasible domain is the box minus the ball.
        colors = [_ramp(float(v), FIELD_STOPS) for v in level[legal]]
        sizes = [1.8 + 3.0 * float(v) for v in level[legal]]
        alphas = [int(22 + 150 * float(v) ** 1.2) for v in level[legal]]
        _splat(d, xy[legal], colors, sizes, alphas, depth[legal])
    img = _composite(img, layer)
    draw = ImageDraw.Draw(img)
    _draw_box(draw, proj, result.bounds_mm, (44, 80, 112), 1)
    _draw_ball(draw, proj, result.ball_center_mm, result.ball_radius_mm, (190, 150, 245, 255), 2)
    _colorbar(draw, w - 190, 22, 150, 9, FIELD_STOPS, "0", f"{vmax:.3f}", "可行域内 J(x)")
    _text(draw, (18, h - 24), f"可行域 = 工作空间盒 − 禁入球 R={result.ball_radius_mm:.0f} mm（紫线）", 12, MUTED)
    _draw_axes(draw, 42, h - 50, 22)
    return img


def _panel_optimize(img: Image.Image, result: InfoFieldResult, big: bool = False) -> Image.Image:
    w, h = img.size
    draw = ImageDraw.Draw(img)
    content = (16, 66, w - 16, h - 34)
    proj = _Projection(result.points_mm, result.bounds_mm, content, _view_dir_for(result), pad=18)
    xyz, vals, legal = _field_particles(result)
    vmax = max(float(np.percentile(vals, 99.0)) if len(vals) else 1.0, 1e-9)
    level = np.clip(vals / vmax, 0.0, 1.0)
    def layer(d):
        _draw_surface_context(d, proj, result, alpha=34, size=1.8)
        colors = [_ramp(0.35 + 0.3 * float(v), FIELD_STOPS) for v in level[legal]]
        sizes = [1.6] * int(legal.sum())
        alphas = [int(14 + 45 * float(v)) for v in level[legal]]
        _splat(d, proj.uv(xyz[legal]), colors, sizes, alphas, proj.depth(xyz[legal]))
    img = _composite(img, layer)
    draw = ImageDraw.Draw(img)
    _draw_box(draw, proj, result.bounds_mm, (34, 66, 96), 1)

    # optimisation path with arrows, start and best markers
    path_xy = proj.uv(result.path_mm)
    for i in range(len(path_xy) - 1):
        t = i / max(1, len(path_xy) - 2)
        col = _ramp(0.15 + 0.85 * t, (AMBER, (255, 224, 140), MINT))
        _draw_arrow(draw, tuple(path_xy[i]), tuple(path_xy[i + 1]), col, 2, head=8,
                    outline=(4, 12, 22))
    sx, sy = path_xy[0]
    ex, ey = path_xy[-1]
    draw.ellipse((sx - 7, sy - 7, sx + 7, sy + 7), fill=(5, 14, 26), outline=AMBER, width=3)
    draw.ellipse((sx - 3, sy - 3, sx + 3, sy + 3), fill=AMBER)
    draw.ellipse((ex - 9, ey - 9, ex + 9, ey + 9), fill=(5, 14, 26), outline=MINT, width=3)
    draw.ellipse((ex - 4, ey - 4, ex + 4, ey + 4), fill=MINT)
    _draw_frustum(draw, proj, result.best_mm, result.look_at_mm, result.fov_deg,
                  color=MINT, width=2, outline=(4, 12, 20))
    # weighted task centroid: camera aims here
    ax, ay = proj.one(result.look_at_mm)
    draw.line([(ex, ey), (ax, ay)], fill=(6, 16, 28), width=4)
    draw.line([(ex, ey), (ax, ay)], fill=(190, 255, 232), width=1)
    draw.ellipse((ax - 4, ay - 4, ax + 4, ay + 4), fill=AMBER, outline=(5, 14, 26))

    # Legend in the free top-right corner (marker-adjacent labels collided with
    # the path and score inset when the optimum sat near the frame edge).
    legend_w = 208
    lx, ly = w - legend_w - 14, 8
    draw.rounded_rectangle((lx, ly, lx + legend_w, ly + 52), radius=6,
                           fill=(5, 13, 24, 225), outline=(45, 78, 108))
    draw.ellipse((lx + 10, ly + 9, lx + 24, ly + 23), fill=(5, 14, 26), outline=AMBER, width=3)
    draw.ellipse((lx + 15, ly + 14, lx + 19, ly + 18), fill=AMBER)
    _text(draw, (lx + 32, ly + 8), f"起点   J = {result.start_score:.4f}", 12, AMBER, True)
    draw.ellipse((lx + 10, ly + 29, lx + 24, ly + 43), fill=(5, 14, 26), outline=MINT, width=3)
    draw.ellipse((lx + 15, ly + 34, lx + 19, ly + 38), fill=MINT)
    _text(draw, (lx + 32, ly + 28), f"最优机位  J = {result.best_score:.4f}", 12, MINT, True)
    _text(draw, (18, h - 24),
          f"梯度引导优化：{result.iterations} 次迭代 · 路径 {result.path_length_mm:.0f} mm · "
          f"提升 {result.gain_fraction * 100:+.1f}% · 相机指向加权表面质心", 12, MUTED)

    # score curve inset (lower-right, away from the path most of the time)
    curve_w = 245 if not big else 310
    curve_h = 88 if not big else 120
    bx = w - curve_w - 30
    by = h - curve_h - 38
    draw.rounded_rectangle((bx - 8, by - 24, bx + curve_w + 8, by + curve_h + 10), radius=6,
                           fill=(5, 13, 24, 235), outline=(45, 78, 108))
    _text(draw, (bx, by - 19), "J 随迭代上升", 12, WHITE, True)
    scores = np.asarray(result.path_scores, dtype=float)
    if len(scores) >= 2:
        lo_s, hi_s = float(scores.min()), float(scores.max())
        span = max(hi_s - lo_s, 1e-9)
        xs = np.linspace(bx + 8, bx + curve_w - 8, len(scores))
        ys = by + curve_h - 12 - (scores - lo_s) / span * (curve_h - 26)
        draw.line([(bx + 6, by + curve_h - 8), (bx + curve_w - 4, by + curve_h - 8)], fill=(45, 70, 96))
        draw.line([(bx + 6, by + 6), (bx + 6, by + curve_h - 8)], fill=(45, 70, 96))
        draw.line([(float(xs[i]), float(ys[i])) for i in range(len(xs))], fill=MINT, width=2)
        for i in range(len(xs)):
            draw.ellipse((xs[i] - 2.5, ys[i] - 2.5, xs[i] + 2.5, ys[i] + 2.5), fill=WHITE)
        _text(draw, (bx + 8, by + 2), f"{hi_s:.3f}", 10, MUTED)
        _text(draw, (bx + 8, by + curve_h - 22), f"{lo_s:.3f}", 10, MUTED)
    else:
        _text(draw, (bx + 8, by + 20), "起点即为最优（无可行改进）", 11, MUTED)
    _draw_axes(draw, 42, h - 50, 22)
    return img


# ---------------------------------------------------------------------------
# Placeholder
# ---------------------------------------------------------------------------
def _render_placeholder(width: int, height: int, reason: str = "") -> np.ndarray:
    img = Image.new("RGBA", (width, height), BG + (255,))
    draw = ImageDraw.Draw(img)
    # header
    _text(draw, (34, 26), "InfoField3D", 30, WHITE, True)
    _text(draw, (34 + _text_width(draw, "InfoField3D", 30, True) + 8, 29), "3D", 30, MINT, True)
    _text(draw, (34, 66), "任务加权可微信息场 · 视点规划（Lyu & Luo, arXiv:2611.29230）", 15, MUTED)
    draw.line([(34, 92), (width - 34, 92)], fill=BORDER, width=1)

    cards = (
        ("①", "任务权重", "高曲率棱边 / 全表面 / 检测目标 / 朝上表面\n把检查任务变成表面采样点的非负权重 w"),
        ("②", "信息场 J(x)", "各向异性高斯占用 + 球谐方向响应\n沿视线的 Beer–Lambert 透射率建模遮挡\n得到相机位置 x 的连续可微信息量"),
        ("③", "可行域", "工作空间盒 B − 禁入球 Ball(c,R)\n约束直接进入连续优化问题\n无需枚举候选机位"),
        ("④", "视点优化", "解析梯度 grad J(x) + SLSQP 连续优化\n起点 → 最优机位 · 相机视锥与可达路径"),
    )
    gap = 18
    card_w = (width - 68 - 3 * gap) / 4
    card_h = 200
    top = 130
    for i, (num, title, desc) in enumerate(cards):
        x = 34 + i * (card_w + gap)
        draw.rounded_rectangle((x, top, x + card_w, top + card_h), radius=10, fill=PANEL_BG,
                               outline=BORDER, width=1)
        _text(draw, (x + 18, top + 16), num, 26, MINT, True)
        _text(draw, (x + 58, top + 22), title, 20, WHITE, True)
        y = top + 68
        for line in desc.split("\n"):
            _text(draw, (x + 18, y), line, 13, MUTED)
            y += 25
    formula_y = top + card_h + 32
    draw.rounded_rectangle((34, formula_y, width - 34, formula_y + 110), radius=10, fill=PANEL_BG_ALT,
                           outline=(44, 84, 116), width=1)
    _text(draw, (54, formula_y + 14), "核心：J(x) 对相机位置可微，视点选择变成带约束的连续优化", 17, WHITE, True)
    _text(draw, (54, formula_y + 46),
          "J(x) = ( ∏_c  Σ_u T_u(x) · R_u,c(x) / M_c )^(1/C)      T_u(x) = exp(−τ_u(x) · (1 + (τ_u/tau0)^p)^(−1/p))", 14, (196, 232, 255))
    _text(draw, (54, formula_y + 74),
          "x* = argmax J(x),   x ∈ B \\ Ball(c, R)          τ_u = 相机到任务源射线穿过第 u 个高斯单元的线积分", 14, MUTED)

    # The actual functions integrated from sim/infofield3d.py: this makes the
    # placeholder a map of the implementation, not just marketing copy.
    api_y = formula_y + 128
    _text(draw, (34, api_y), "核心实现（sim/infofield3d.py，上游 MIT 算法）", 15, WHITE, True)
    api_rows = (
        ("build_scene(points, normals, areas, max_units=…)", "PCA 分解局部单元 → 各向异性高斯占用 + 4 阶实球谐方向响应"),
        ("Scene.condition(relevance)", "绑定任务权重、冻结任务通道，并预计算射线积分所需的二次型"),
        ("value_and_gradient(x, field)", "J(x) = 任务通道几何平均；解析梯度 ∂J/∂x 直接对相机三维位置求导"),
        ("recommend(field, bounds, exclude, start)", "在『工作空间盒 − 禁入球』内用解析梯度 + SLSQP 连续最大化 J(x)"),
    )
    for i, (sig, desc) in enumerate(api_rows):
        y = api_y + 28 + i * 26
        _text(draw, (48, y), "· " + sig, 13, (160, 218, 255))
        sx = 48 + _text_width(draw, "· " + sig, 13) + 14
        _text(draw, (sx, y), desc, 13, MUTED)

    hint = "当前场景没有可用于计算的任务网格。请先导入工件，然后点击窗口里的「运行 InfoField3D」。"
    if reason:
        hint = reason
    _text(draw, (34, height - 72), hint, 16, AMBER, True)
    _text(draw, (34, height - 42),
          "本页展示的是 InfoField3D 算法本身的实现：表面采样权重 → 信息场 → 可行域 → 解析梯度视点优化。", 13, MUTED)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Public renderer
# ---------------------------------------------------------------------------
def _metric_footer(draw: ImageDraw.ImageDraw, width: int, height: int, result: InfoFieldResult) -> None:
    y = height - 30
    draw.line([(30, y - 8), (width - 30, y - 8)], fill=(26, 50, 75), width=1)
    text = (
        f"任务：{result.task_label}  ·  {result.points_count} 采样点 → {result.units} 信息单元  ·  "
        f"J: {result.start_score:.4f} → {result.best_score:.4f} ({result.gain_fraction * 100:+.1f}%)  ·  "
        f"{result.iterations} 次迭代 · 路径 {result.path_length_mm:.0f} mm · {result.elapsed_s:.2f} s  ·  "
        f"最优机位 ({result.best_mm[0]:.0f}, {result.best_mm[1]:.0f}, {result.best_mm[2]:.0f}) mm"
    )
    _text(draw, (30, y), text, 14, MUTED)


def _header(draw: ImageDraw.ImageDraw, width: int, result: Optional[InfoFieldResult], stage_label: str = "") -> None:
    _text(draw, (28, 16), "InfoField3D", 25, WHITE, True)
    x = 28 + _text_width(draw, "InfoField3D", 25, True) + 7
    _text(draw, (x, 18), "3D", 25, MINT, True)
    x += _text_width(draw, "3D", 25, True) + 18
    _text(draw, (x, 24), "任务加权可微信息场 · 视点规划", 16, WHITE, True)
    _text(draw, (width - 28, 24),
          "InspectStudio × InfoField3D  ·  arXiv:2611.29230", 13, MUTED, anchor="ra")
    draw.line([(28, 55), (width - 28, 55)], fill=(29, 56, 84), width=1)
    if result is not None:
        tag = f"任务权重: {result.task_label}   ·   {stage_label}" if stage_label else f"任务权重: {result.task_label}"
        _text(draw, (28, 62), tag, 12, MUTED)
    elif stage_label:
        _text(draw, (28, 62), stage_label, 12, MUTED)


def render_dashboard(result: Optional[InfoFieldResult], stage: str = "overview",
                     width: int = INFOFIELD_IMG_W, height: int = INFOFIELD_IMG_H,
                     reason: str = "") -> np.ndarray:
    """Render the InfoField3D visualisation (``result=None`` -> pipeline placeholder).

    ``stage`` is ``"overview"`` (2×2 panels) or one of ``"weights"``, ``"field"``,
    ``"feasible"``, ``"optimize"`` for a single large stage.
    Returns an RGB uint8 array of shape ``(height, width, 3)``.
    """
    w, h = int(width), int(height)
    if result is None:
        return _render_placeholder(w, h, reason=reason)

    stage = str(stage or "overview").lower()
    if stage not in INFOFIELD_STAGES:
        stage = "overview"

    if stage != "overview":
        img = Image.new("RGBA", (w, h), BG + (255,))
        draw = ImageDraw.Draw(img)
        titles = {
            "weights": ("① 任务权重 · 表面的任务相关性", "Task-weighted surface: 每点 relevance w 决定信息场质量", "SURFACE WEIGHTS"),
            "field": ("② 信息场 J(x) · 相机位置的连续信息量", "Spherical-harmonic directional response + analytic Gaussian ray transmittance", "INFORMATION FIELD"),
            "feasible": ("③ 可行域 · 工作空间盒 − 禁入球", "Constraints enter the feasible domain directly (no candidate enumeration)", "FEASIBLE REGION"),
            "optimize": ("④ 视点优化 · 解析梯度 → 最优观察机位", "解析梯度 + SLSQP 从起始机位连续优化；青绿色视锥 = 推荐观察机位", ""),
        }
        title, subtitle, badge = titles[stage]
        _header(draw, w, result, stage_label=title.split(" · ")[0])
        content_top = 80
        content_bottom = h - 40
        panel_w = w - 40
        panel_h = content_bottom - content_top
        panel, pdraw = _panel_shell(panel_w, panel_h, title, subtitle, badge)
        if stage == "weights":
            panel = _panel_weights(panel, result)
        elif stage == "field":
            panel = _panel_field(panel, result)
        elif stage == "feasible":
            panel = _panel_feasible(panel, result)
        else:
            panel = _panel_optimize(panel, result, big=True)
        img.alpha_composite(panel, (20, content_top))
        draw = ImageDraw.Draw(img)
        _metric_footer(draw, w, h, result)
        return np.asarray(img.convert("RGB"), dtype=np.uint8)

    # ---- 2×2 overview -----------------------------------------------------
    img = Image.new("RGBA", (w, h), BG + (255,))
    draw = ImageDraw.Draw(img)
    _header(draw, w, result)
    left, right = 20, w - 20
    top, bottom = 82, h - 42
    gap = 12
    pw = (right - left - gap) // 2
    ph = (bottom - top - gap) // 2
    specs = (
        ("weights", "① 任务权重 · Surface weights", "每个表面采样点按检查任务加权（热色 = 高相关）", "SURFACE WEIGHTS"),
        ("field", "② 信息场 J(x) · Information field", "各向异性高斯占据 + 球谐方向响应 + Beer–Lambert 遮挡", "INFORMATION FIELD"),
        ("feasible", "③ 可行域 · Feasible region", "工作空间盒 − 禁入球：约束直接进入连续优化", "FEASIBLE REGION"),
        ("optimize", "④ 视点优化 · View optimization", "解析梯度引导 SLSQP；青绿色视锥 = 推荐机位", ""),
    )
    for index, (key, title, subtitle, badge) in enumerate(specs):
        row, col = divmod(index, 2)
        x = left + col * (pw + gap)
        y = top + row * (ph + gap)
        if key == "weights":
            panel, _ = _panel_shell(pw, ph, title, subtitle, badge)
            panel = _panel_weights(panel, result)
        elif key == "field":
            panel, _ = _panel_shell(pw, ph, title, subtitle, badge)
            panel = _panel_field(panel, result)
        elif key == "feasible":
            panel, _ = _panel_shell(pw, ph, title, subtitle, badge)
            panel = _panel_feasible(panel, result)
        else:
            panel, _ = _panel_shell(pw, ph, title, subtitle, badge)
            panel = _panel_optimize(panel, result)
        img.alpha_composite(panel, (x, y))
    draw = ImageDraw.Draw(img)
    _metric_footer(draw, w, h, result)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)
