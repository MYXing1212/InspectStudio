#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lightweight publication-grade drawing toolkit (PIL + NumPy, no matplotlib).

Provides clean Elsevier-style 2D chart axes, bar/line/scatter plots, colour bars,
3D perspective projection with painter-sorted Lambertian triangle shading (real
URDF robot links + workpiece STL), translucent FOV frusta and flow-diagram
primitives.  Figures are rendered at high pixel resolution (~600 dpi at final
width) and exported as PNG + PDF.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Palette (inspired by Elsevier / Zhang et al. OLT 2026 teal-blue-orange style)
# ---------------------------------------------------------------------------
TEAL = "#0E8E90"
TEAL_DARK = "#0A6668"
TEAL_LIGHT = "#DDF2F2"
BLUE = "#2B6CB0"
BLUE_DARK = "#1F4E79"
BLUE_LIGHT = "#E6F0FA"
ORANGE = "#E5832E"
ORANGE_DARK = "#B86214"
ORANGE_LIGHT = "#FDF0E2"
CORAL = "#D9534F"
PURPLE = "#7B5EA7"
GREEN = "#3C9A5F"
GREY = "#6E7B85"
GREY_LIGHT = "#EDF1F4"
GREY_MID = "#B9C4CC"
INK = "#1E2A32"
INK_SOFT = "#3E4C56"
PANEL_BG = "#F4F8FA"
BORDER = "#B8D4D6"
WHITE = "#FFFFFF"

METHOD_COLORS: Dict[str, str] = {
    "mif_default": TEAL,
    "nbv": BLUE,
    "degeneracy_nbv": PURPLE,
    "visibility_cone": ORANGE,
    "feature_fmq": "#C0504D",
    "gain_frontier": "#4F81BD",
    "gs_nbv": "#9BBB59",
    "normal_raster": "#7F7F7F",
}

METHOD_LABELS: Dict[str, str] = {
    "mif_default": "MIF-ARM (proposed)",
    "nbv": "Greedy NBV",
    "degeneracy_nbv": "Degeneracy-aware NBV",
    "visibility_cone": "Visibility-cone cover",
    "feature_fmq": "Feature FMQ",
    "gain_frontier": "Gain frontier",
    "gs_nbv": "3DGS-splat NBV",
    "normal_raster": "Normal raster",
}

FONT_DIR = Path("C:/Windows/Fonts")
_FONTS: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(size: int, *, bold: bool = False, italic: bool = False, serif: bool = False) -> ImageFont.FreeTypeFont:
    if serif:
        name = "timesbi.ttf" if (bold and italic) else "timesbd.ttf" if bold else "timesi.ttf" if italic else "times.ttf"
    else:
        name = "arialbi.ttf" if (bold and italic) else "arialbd.ttf" if bold else "ariali.ttf" if italic else "arial.ttf"
    key = (name, int(size))
    if key not in _FONTS:
        p = FONT_DIR / name
        _FONTS[key] = ImageFont.truetype(str(p if p.exists() else FONT_DIR / "arial.ttf"), int(size))
    return _FONTS[key]


def hex_rgb(h) -> Tuple[int, int, int]:
    if isinstance(h, (tuple, list)):
        return int(h[0]), int(h[1]), int(h[2])
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def mix(c1: str, c2: str, t: float) -> Tuple[int, int, int]:
    a, b = hex_rgb(c1), hex_rgb(c2)
    t = max(0.0, min(1.0, float(t)))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


# ---------------------------------------------------------------------------
# Colormaps
# ---------------------------------------------------------------------------
_VIRIDIS = [(0.0, (68, 1, 84)), (0.25, (59, 82, 139)), (0.5, (33, 145, 140)), (0.75, (94, 201, 98)), (1.0, (253, 231, 37))]
_COOLWARM = [(0.0, (59, 76, 192)), (0.5, (247, 247, 247)), (1.0, (180, 4, 38))]
_PLASMA = [(0.0, (13, 8, 135)), (0.25, (126, 3, 168)), (0.5, (204, 71, 120)), (0.75, (248, 149, 64)), (1.0, (240, 249, 33))]
_CMAP_TEAL_BLUE = [(0.0, (245, 250, 252)), (0.35, (139, 211, 212)), (0.7, (14, 142, 144)), (1.0, (15, 55, 85))]


def cmap(t: np.ndarray | float, kind: str = "viridis") -> Tuple[int, int, int] | np.ndarray:
    stops = {"viridis": _VIRIDIS, "coolwarm": _COOLWARM, "plasma": _PLASMA, "teal": _CMAP_TEAL_BLUE}[kind]
    arr = np.asarray(t, dtype=float)
    pos = np.array([s[0] for s in stops])
    cols = np.array([s[1] for s in stops], dtype=float)
    scalar = arr.ndim == 0
    a = np.clip(arr, 0.0, 1.0)
    out = np.stack([np.interp(a, pos, cols[:, i]) for i in range(3)], axis=-1).round().astype(np.uint8)
    if scalar:
        return tuple(int(v) for v in out)
    return out


class Canvas:
    def __init__(self, width: int, height: int, bg: str = WHITE, scale: int = 1) -> None:
        self.scale = max(1, int(scale))
        self.w, self.h = int(width) * self.scale, int(height) * self.scale
        self.img = Image.new("RGB", (self.w, self.h), hex_rgb(bg))
        self.d = ImageDraw.Draw(self.img)

    def _p(self, v: float) -> int:
        return int(round(v * self.scale))

    def text(self, x: float, y: float, s: str, size: int = 34, color: str = INK,
             bold: bool = False, italic: bool = False, serif: bool = False,
             anchor: str = "la", align: str = "left", spacing: int = 8) -> Tuple[int, int, int, int]:
        f = font(int(size * self.scale), bold=bold, italic=italic, serif=serif)
        fill_c = hex_rgb(color) if isinstance(color, str) else color
        lines = str(s).split("\n")
        if len(lines) == 1:
            return self.d.text((self._p(x), self._p(y)), s, font=f, fill=fill_c, anchor=anchor)
        asc, desc = f.getmetrics()
        line_h = (asc + desc) / self.scale
        step_y = line_h + spacing
        total_h = line_h * len(lines) + spacing * (len(lines) - 1)
        hanc = anchor[0] if len(anchor) >= 1 else "l"
        vanc = anchor[1] if len(anchor) >= 2 else "a"
        if vanc == "m":
            y_top = y - total_h / 2.0
        elif vanc in ("b", "s", "d"):
            y_top = y - total_h
        else:
            y_top = y
        max_w = max(self.text_width(ln, size, bold, serif) for ln in lines)
        widths = [self.text_width(ln, size, bold, serif) for ln in lines]
        x_min = x - max_w if hanc == "r" else (x - max_w / 2.0 if hanc == "m" else x)
        for i, ln in enumerate(lines):
            if align == "center":
                cx = x_min + max_w / 2.0
                ha, hx = "m", cx
            elif align == "right":
                ha, hx = "r", x_min + max_w
            else:
                ha, hx = hanc, x
            self.d.text((self._p(hx), self._p(y_top + i * step_y)), ln, font=f, fill=fill_c, anchor=f"{ha}a")
        return (self._p(x_min), self._p(y_top), self._p(x_min + max_w), self._p(y_top + total_h))

    def text_width(self, s: str, size: int = 34, bold: bool = False, serif: bool = False) -> float:
        f = font(int(size * self.scale), bold=bold, serif=serif)
        bb = self.d.textbbox((0, 0), s, font=f)
        return (bb[2] - bb[0]) / self.scale

    def vtext(self, x: float, y: float, s: str, size: int = 30, color: str = INK, bold: bool = False) -> None:
        f = font(int(size * self.scale), bold=bold)
        tmp = Image.new("RGBA", (self._p(int(self.text_width(s, size, bold)) + 60), self._p(size + 30)), (0, 0, 0, 0))
        ImageDraw.Draw(tmp).text((20, 8), s, font=f, fill=hex_rgb(color))
        rot = tmp.rotate(90, expand=True)
        self.img.paste(rot, (self._p(x) - rot.width // 2, self._p(y) - rot.height // 2), rot)
        self.d = ImageDraw.Draw(self.img)

    def box(self, x0: float, y0: float, x1: float, y1: float, *, fill: Optional[str] = None,
            outline: Optional[str] = None, width: int = 3, radius: int = 0) -> None:
        xy = [self._p(x0), self._p(y0), self._p(x1), self._p(y1)]
        if radius > 0:
            self.d.rounded_rectangle(xy, radius=self._p(radius),
                                     fill=hex_rgb(fill) if fill else None,
                                     outline=hex_rgb(outline) if outline else None,
                                     width=max(1, self._p(width)))
        else:
            self.d.rectangle(xy, fill=hex_rgb(fill) if fill else None,
                             outline=hex_rgb(outline) if outline else None,
                             width=max(1, self._p(width)))

    def line(self, pts: Sequence[Tuple[float, float]], color: str = INK, width: int = 4, dash: Optional[Tuple[int, int]] = None) -> None:
        pts_p = [(self._p(x), self._p(y)) for x, y in pts]
        c = hex_rgb(color) if isinstance(color, str) else color
        if dash is None:
            self.d.line(pts_p, fill=c, width=max(1, self._p(width)), joint="curve")
            return
        # Dashed polyline by arc length.
        for (x0, y0), (x1, y1) in zip(pts_p[:-1], pts_p[1:]):
            L = math.hypot(x1 - x0, y1 - y0)
            if L < 1e-6:
                continue
            on, off = dash[0] * self.scale, dash[1] * self.scale
            period = on + off
            t = 0.0
            while t < L:
                t_end = min(L, t + on)
                p0 = (x0 + (x1 - x0) * t / L, y0 + (y1 - y0) * t / L)
                p1 = (x0 + (x1 - x0) * t_end / L, y0 + (y1 - y0) * t_end / L)
                self.d.line([p0, p1], fill=c, width=max(1, self._p(width)))
                t += period

    def arrow(self, x0: float, y0: float, x1: float, y1: float, color: str = TEAL,
              width: int = 5, head: float = 18.0) -> None:
        self.line([(x0, y0), (x1, y1)], color=color, width=width)
        ang = math.atan2(y1 - y0, x1 - x0)
        p1 = (x1 - head * math.cos(ang - 0.42), y1 - head * math.sin(ang - 0.42))
        p2 = (x1 - head * math.cos(ang + 0.42), y1 - head * math.sin(ang + 0.42))
        self.d.polygon([(self._p(x1), self._p(y1)), (self._p(p1[0]), self._p(p1[1])),
                        (self._p(p2[0]), self._p(p2[1]))], fill=hex_rgb(color))

    def poly_arrow(self, pts: Sequence[Tuple[float, float]], color: str = TEAL, width: int = 5, head: float = 18.0) -> None:
        self.line(pts, color=color, width=width)
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        ang = math.atan2(y1 - y0, x1 - x0)
        p1 = (x1 - head * math.cos(ang - 0.42), y1 - head * math.sin(ang - 0.42))
        p2 = (x1 - head * math.cos(ang + 0.42), y1 - head * math.sin(ang + 0.42))
        self.d.polygon([(self._p(x1), self._p(y1)), (self._p(p1[0]), self._p(p1[1])),
                        (self._p(p2[0]), self._p(p2[1]))], fill=hex_rgb(color))

    def circle(self, cx: float, cy: float, r: float, *, fill: Optional[str] = None,
               outline: Optional[str] = None, width: int = 3) -> None:
        self.d.ellipse([self._p(cx - r), self._p(cy - r), self._p(cx + r), self._p(cy + r)],
                       fill=hex_rgb(fill) if fill else None,
                       outline=hex_rgb(outline) if outline else None,
                       width=max(1, self._p(width)))

    def marker(self, cx: float, cy: float, kind: str = "o", size: float = 9.0,
               fill: str = TEAL, outline: str = WHITE, width: int = 2) -> None:
        if kind == "o":
            self.circle(cx, cy, size, fill=fill, outline=outline, width=width)
        elif kind == "s":
            self.box(cx - size, cy - size, cx + size, cy + size, fill=fill, outline=outline, width=width)
        elif kind == "^":
            self.d.polygon([(self._p(cx), self._p(cy - size * 1.25)),
                            (self._p(cx - size * 1.1), self._p(cy + size)),
                            (self._p(cx + size * 1.1), self._p(cy + size))],
                           fill=hex_rgb(fill), outline=hex_rgb(outline))
        elif kind == "D":
            self.d.polygon([(self._p(cx), self._p(cy - size * 1.2)),
                            (self._p(cx - size * 1.2), self._p(cy)),
                            (self._p(cx), self._p(cy + size * 1.2)),
                            (self._p(cx + size * 1.2), self._p(cy))],
                           fill=hex_rgb(fill), outline=hex_rgb(outline))
        elif kind in ("*", "star"):
            pts = []
            for i in range(10):
                r = size * (1.5 if i % 2 == 0 else 0.65)
                a = -math.pi / 2 + i * math.pi / 5
                pts.append((self._p(cx + r * math.cos(a)), self._p(cy + r * math.sin(a))))
            self.d.polygon(pts, fill=hex_rgb(fill), outline=hex_rgb(outline))

    def legend(self, x: float, y: float, items: Sequence[Tuple[str, str, str]], *, size: int = 30,
               ncol: int = 1, col_w: float = 420, row_h: float = 46) -> None:
        for i, (label, col, style) in enumerate(items):
            r, c = divmod(i, ncol)
            px, py = x + c * col_w, y + r * row_h
            if style == "line":
                self.line([(px, py + 16), (px + 46, py + 16)], color=col, width=5)
                self.circle(px + 23, py + 16, 7, fill=col, outline=WHITE, width=2)
            elif style == "line_s":
                self.line([(px, py + 16), (px + 46, py + 16)], color=col, width=5)
                self.box(px + 16, py + 9, px + 30, py + 23, fill=col, outline=WHITE, width=2)
            elif style == "dash":
                self.line([(px, py + 16), (px + 46, py + 16)], color=col, width=5, dash=(8, 6))
            elif style == "star":
                self.marker(px + 23, py + 16, "star", size=12, fill=col)
            else:
                self.box(px, py + 4, px + 34, py + 28, fill=col, outline=None)
            self.text(px + 56, py + 14, label, size=size, color=INK, anchor="lm")

    def panel_tag(self, x: float, y: float, tag: str, title: Optional[str] = None) -> None:
        self.text(x, y, tag, size=40, bold=True, color=INK, anchor="la")
        if title:
            off = self.text_width(tag + "  ", size=40, bold=True)
            self.text(x + off, y, title, size=36, bold=False, color=INK, anchor="la")

    def paste(self, im: Image.Image, x: float, y: float, w: float, h: float) -> None:
        sub = im.resize((self._p(w), self._p(h)), Image.LANCZOS)
        self.img.paste(sub, (self._p(x), self._p(y)))

    def save(self, path_no_ext: Path | str, *, dpi: int = 600, pdf: bool = True, downsample: bool = False) -> Tuple[Path, Optional[Path]]:
        p = Path(path_no_ext)
        p.parent.mkdir(parents=True, exist_ok=True)
        out_img = self.img
        # With logical width = print_inches * 300 and scale=2, native pixel width is
        # print_inches * 600, so saving at dpi=600 yields exact print size and
        # logical font size 30 px -> 60 px at 600 dpi = 7.2 pt.
        if downsample and self.scale != 1:
            out_img = self.img.resize((self.w // self.scale, self.h // self.scale), Image.LANCZOS)
        png = p.with_suffix(".png")
        out_img.save(png, dpi=(dpi, dpi))
        out_pdf = None
        if pdf:
            out_pdf = p.with_suffix(".pdf")
            out_img.save(out_pdf, "PDF", resolution=float(dpi))
        return png, out_pdf


# ---------------------------------------------------------------------------
# 2D Axes helper
# ---------------------------------------------------------------------------
class Axes:
    def __init__(self, cv: Canvas, box: Tuple[float, float, float, float],
                 xlim: Tuple[float, float], ylim: Tuple[float, float],
                 *, xlabel: str = "", ylabel: str = "",
                 xticks: Optional[Sequence[float]] = None,
                 yticks: Optional[Sequence[int | float]] = None,
                 xfmt: str = "{:.1f}", yfmt: str = "{:.2f}",
                 xticklabels: Optional[Sequence[str]] = None,
                 x_tick_angle: int = 0,
                 tick_size: int = 28, label_size: int = 32,
                 xlabel_offset: float = 56, ylabel_offset: float = 108) -> None:
        self.cv = cv
        self.x0, self.y0, self.x1, self.y1 = box  # y0 is TOP, y1 is BOTTOM
        self.xmin, self.xmax = xlim
        self.ymin, self.ymax = ylim
        self.xticks = list(xticks) if xticks is not None else list(np.linspace(self.xmin, self.xmax, 5))
        self.yticks = list(yticks) if yticks is not None else [float(v) for v in np.linspace(self.ymin, self.ymax, 5)]
        # Grid & frame
        for yt in self.yticks:
            py = self.y(yt)
            cv.line([(self.x0, py), (self.x1, py)], color="#E3EAF0", width=2)
        cv.box(self.x0, self.y0, self.x1, self.y1, fill=None, outline=INK, width=2)
        for yt in self.yticks:
            py = self.y(yt)
            cv.line([(self.x0 - 8, py), (self.x0, py)], color=INK, width=3)
            cv.text(self.x0 - 16, py, yfmt.format(yt), size=tick_size, color=INK, anchor="rm")
        for i, xt in enumerate(self.xticks):
            px = self.x(xt)
            cv.line([(px, self.y1), (px, self.y1 + 8)], color=INK, width=3)
            if xticklabels is not None:
                lbl = str(xticklabels[i])
            else:
                lbl = xfmt.format(xt) if not isinstance(xt, str) else str(xt)
            if x_tick_angle and x_tick_angle != 0:
                f = font(int(tick_size * cv.scale))
                tmp = Image.new("RGBA", (cv._p(int(cv.text_width(lbl, tick_size)) + 40), cv._p(tick_size + 24)), (0, 0, 0, 0))
                ImageDraw.Draw(tmp).text((10, 4), lbl, font=f, fill=hex_rgb(INK))
                rot = tmp.rotate(x_tick_angle, expand=True)
                cv.img.paste(rot, (cv._p(px) - rot.width // 2, cv._p(self.y1 + 12)), rot)
                cv.d = ImageDraw.Draw(cv.img)
            else:
                cv.text(px, self.y1 + 14, lbl, size=tick_size, color=INK, anchor="ma", align="center")
        if xlabel:
            cv.text((self.x0 + self.x1) / 2, self.y1 + xlabel_offset, xlabel, size=label_size, color=INK, bold=True, anchor="ma")
        if ylabel:
            # Draw rotated y-label on a transparent layer.
            f = font(int(label_size * cv.scale), bold=True)
            tmp = Image.new("RGBA", (cv._p(int(cv.text_width(ylabel, label_size, True)) + 60), cv._p(label_size + 30)), (0, 0, 0, 0))
            td = ImageDraw.Draw(tmp)
            td.text((20, 8), ylabel, font=f, fill=hex_rgb(INK))
            rot = tmp.rotate(90, expand=True)
            cv.img.paste(rot, (cv._p(self.x0 - ylabel_offset) - rot.width // 2, cv._p((self.y0 + self.y1) / 2) - rot.height // 2), rot)
            cv.d = ImageDraw.Draw(cv.img)

    def x(self, v: float) -> float:
        return self.x0 + (float(v) - self.xmin) / (self.xmax - self.xmin + 1e-12) * (self.x1 - self.x0)

    def y(self, v: float) -> float:
        return self.y1 - (float(v) - self.ymin) / (self.ymax - self.ymin + 1e-12) * (self.y1 - self.y0)

    def px(self, x: float, y: float) -> Tuple[float, float]:
        return self.x(x), self.y(y)

    def plot(self, xs: Sequence[float], ys: Sequence[float], color: str = TEAL, width: int = 5,
             marker: Optional[str] = None, msize: float = 9, dash: Optional[Tuple[int, int]] = None) -> None:
        pts = [self.px(x, y) for x, y in zip(xs, ys) if np.isfinite(x) and np.isfinite(y)]
        # Re-split on gaps longer than 1.5x median spacing is left to caller via explicit segments;
        # here draw contiguous non-NaN segments.
        seg: List[Tuple[float, float]] = []
        for x, y in zip(xs, ys):
            if np.isfinite(x) and np.isfinite(y):
                seg.append(self.px(x, y))
            else:
                if len(seg) >= 2:
                    self.cv.line(seg, color=color, width=width, dash=dash)
                seg = []
        if len(seg) >= 2:
            self.cv.line(seg, color=color, width=width, dash=dash)
        if marker:
            for px, py in pts:
                self.cv.marker(px, py, marker, size=msize, fill=color)

    def errorbar(self, x: float, y: float, yerr: float, color: str = INK, width: int = 3, cap: float = 12) -> None:
        px = self.x(x)
        py_top, py_bot = self.y(y + yerr), self.y(max(self.ymin, y - yerr))
        self.cv.line([(px, py_top), (px, py_bot)], color=color, width=width)
        self.cv.line([(px - cap, py_top), (px + cap, py_top)], color=color, width=width)
        self.cv.line([(px - cap, py_bot), (px + cap, py_bot)], color=color, width=width)

    def draw_bands(self, y_lo: Sequence[float], y_hi: Sequence[float], xs: Sequence[float], color: str, alpha: int = 55) -> None:
        overlay = Image.new("RGBA", self.cv.img.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        poly = [self.px(x, y) for x, y in zip(xs, y_hi)] + [self.px(x, y) for x, y in reversed(list(zip(xs, y_lo)))]
        od.polygon([(self.cv._p(px), self.cv._p(py)) for px, py in poly], fill=(*hex_rgb(color), alpha))
        self.cv.img = Image.alpha_composite(self.cv.img.convert("RGBA"), overlay).convert("RGB")
        self.cv.d = ImageDraw.Draw(self.cv.img)


def heatmap_panel(cv: Canvas, box: Tuple[float, float, float, float],
                  grid: np.ndarray, *, vmin: float, vmax: float, cmap_kind: str = "teal") -> None:
    x0, y0, x1, y1 = box
    arr = np.clip((np.asarray(grid, dtype=float) - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    # grid indexed [row_from_bottom, col_from_left] -> flip rows for image.
    rgb = cmap(arr[::-1, :], kind=cmap_kind).astype(np.uint8)
    im = Image.fromarray(rgb, mode="RGB").resize((int((x1 - x0) * cv.scale), int((y1 - y0) * cv.scale)), Image.BILINEAR)
    cv.img.paste(im, (int(x0 * cv.scale), int(y0 * cv.scale)))
    cv.d = ImageDraw.Draw(cv.img)
    cv.box(x0, y0, x1, y1, outline=INK, width=3)


def draw_colorbar(cv: Canvas, box: Tuple[float, float, float, float], vmin: float, vmax: float,
                  *, cmap_kind: str = "teal", ticks: Sequence[float] = (), label: str = "", fmt: str = "{:.2f}") -> None:
    x0, y0, x1, y1 = box
    vals = np.linspace(vmax, vmin, 200)[:, None]
    rgb = cmap((vals - vmin) / max(vmax - vmin, 1e-12), kind=cmap_kind).astype(np.uint8)
    im = Image.fromarray(rgb, mode="RGB").resize((int((x1 - x0) * cv.scale), int((y1 - y0) * cv.scale)))
    cv.img.paste(im, (int(x0 * cv.scale), int(y0 * cv.scale)))
    cv.d = ImageDraw.Draw(cv.img)
    cv.box(x0, y0, x1, y1, outline=INK, width=2)
    for t in ticks:
        py = y1 - (t - vmin) / (vmax - vmin) * (y1 - y0)
        cv.line([(x1, py), (x1 + 10, py)], color=INK, width=2)
        cv.text(x1 + 16, py, fmt.format(t), size=26, anchor="lm")
    if label:
        cv.text((x0 + x1) / 2, y1 + 36, label, size=28, bold=True, anchor="ma")


# ---------------------------------------------------------------------------
# 3D perspective rendering of real robot URDF meshes + workpiece mesh
# ---------------------------------------------------------------------------
class Camera3D:
    def __init__(self, eye: Sequence[float], target: Sequence[float], up: Sequence[float] = (0, 0, 1),
                 width: int = 1600, height: int = 1200, fov_deg: float = 30.0) -> None:
        self.eye = np.asarray(eye, dtype=float)
        self.target = np.asarray(target, dtype=float)
        f = self.target - self.eye
        f /= np.linalg.norm(f)
        upv = np.asarray(up, dtype=float)
        r = np.cross(f, upv)
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        self.R = np.vstack([r, u, f])  # world -> cam rows: right, up, forward
        self.w, self.h = int(width), int(height)
        self.focal = (self.h * 0.5) / math.tan(math.radians(fov_deg * 0.5))
        self.cx, self.cy = self.w * 0.5, self.h * 0.5

    def project(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = (np.asarray(pts, dtype=float) - self.eye[None, :]) @ self.R.T
        depth = np.maximum(p[:, 2], 1.0)
        px = self.cx + self.focal * p[:, 0] / depth
        py = self.cy - self.focal * p[:, 1] / depth
        return px, py, p[:, 2]

    def p2(self, pt: Sequence[float]) -> Tuple[float, float]:
        px, py, _ = self.project(np.asarray([pt], dtype=float))
        return float(px[0]), float(py[0])


def _rpy_matrix(rpy: Sequence[float]) -> np.ndarray:
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


_MESH_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def load_mesh_tris(path: Path | str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = str(path)
    if key not in _MESH_CACHE:
        m = o3d.io.read_triangle_mesh(key)
        m.compute_triangle_normals()
        V = np.asarray(m.vertices, dtype=float)
        T = np.asarray(m.triangles, dtype=np.int64)
        N = np.asarray(m.triangle_normals, dtype=float)
        _MESH_CACHE[key] = (V, T, N)
    return _MESH_CACHE[key]


def _box_mesh(center_local: Sequence[float], size_local: Sequence[float], origin_mm: Sequence[float], r_local: np.ndarray):
    c = np.asarray(center_local, dtype=float)
    h = np.asarray(size_local, dtype=float) * 0.5
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
    loc = c[None, :] + corners * h[None, :]
    world = np.asarray(origin_mm, dtype=float)[None, :] + loc @ np.asarray(r_local, dtype=float).T
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris, norms = [], []
    for i0, i1, i2, i3 in quads:
        t1 = (i0, i1, i2)
        t2 = (i0, i2, i3)
        for tt in (t1, t2):
            tris.append(tt)
            v0, v1, v2 = world[list(tt)]
            n = np.cross(v1 - v0, v2 - v0)
            norms.append(n / max(np.linalg.norm(n), 1e-12))
    return world, np.asarray(tris, dtype=int), np.asarray(norms, dtype=float)


def render_cell_3d(
    cv: Canvas,
    dst_box: Tuple[float, float, float, float],
    *,
    arm: Any,
    q: Sequence[float],
    workpiece_V: np.ndarray,
    workpiece_T: np.ndarray,
    view_positions: Sequence[np.ndarray] = (),
    view_axes: Sequence[np.ndarray] = (),
    frustum_indices: Sequence[int] = (),
    cam_eye: Sequence[float] = (-650.0, -1450.0, 1050.0),
    cam_target: Sequence[float] = (420.0, 0.0, 360.0),
    fov_deg: float = 32.0,
    workpiece_color: str = "#A9C6D8",
    face_colors: Optional[np.ndarray] = None,   # (nF, 3) uint8 or hex list per face
    table_z: float = 60.0,
    show_table: bool = True,
    draw_robot: bool = True,
    show_frusta: bool = True,
    trajectory_color: str = ORANGE,
    show_markers: bool = True,
    marker_labels: Optional[Sequence[str]] = None,
) -> Camera3D:
    """Render full scene into dst_box (logical coords on cv) with supersampled 3D."""
    x0, y0, x1, y1 = dst_box
    W = max(200, int((x1 - x0) * cv.scale))
    H = max(200, int((y1 - y0) * cv.scale))
    cam = Camera3D(cam_eye, cam_target, width=W, height=H, fov_deg=fov_deg)

    # Collect world triangles: (vertices (3,3), normals (3,), colors (3,))
    all_v: List[np.ndarray] = []
    all_c: List[np.ndarray] = []
    light = np.array([-0.45, -0.55, 0.70])
    light /= np.linalg.norm(light)

    # Table quad (drawn via separate polygons first or into depth list with grid overlay).
    if show_table:
        zt = float(table_z)
        q_corners = np.array([[-80, -700, zt], [1280, -700, zt], [1280, 700, zt], [-80, 700, zt]], dtype=float)
        n_t = np.tile(np.array([[0.0, 0.0, 1.0]]), (2, 1))
        all_v.append(q_corners[[0, 1, 2]])
        all_c.append(np.array([[228, 235, 240]] * 3, dtype=float))
        all_v.append(q_corners[[0, 2, 3]])
        all_c.append(np.array([[228, 235, 240]] * 3, dtype=float))

    # Workpiece triangles.
    w_normals = np.cross(workpiece_V[workpiece_T[:, 1]] - workpiece_V[workpiece_T[:, 0]],
                         workpiece_V[workpiece_T[:, 2]] - workpiece_V[workpiece_T[:, 0]])
    wn_norm = np.linalg.norm(w_normals, axis=1, keepdims=True)
    w_normals = w_normals / np.maximum(wn_norm, 1e-12)
    base_wp = hex_rgb(workpiece_color) if isinstance(workpiece_color, str) else None
    if face_colors is not None:
        fc = np.asarray(face_colors)
        if fc.dtype != np.uint8:
            fc = np.array([hex_rgb(c) if isinstance(c, str) else tuple(c) for c in face_colors], dtype=float)
    else:
        fc = np.tile(np.asarray(base_wp, dtype=float), (len(workpiece_T), 1))
    for i in range(len(workpiece_T)):
        n = w_normals[i]
        # Midpoint-subdivide long skinny CAD triangles so painter depth sorting stays accurate.
        batch = [(workpiece_V[workpiece_T[i]], fc[i])]
        for _lvl in range(3):
            nxt = []
            for tri_v, col0 in batch:
                e01 = np.linalg.norm(tri_v[1] - tri_v[0])
                e12 = np.linalg.norm(tri_v[2] - tri_v[1])
                e20 = np.linalg.norm(tri_v[0] - tri_v[2])
                if max(e01, e12, e20) > 12.0:
                    m01 = 0.5 * (tri_v[0] + tri_v[1])
                    m12 = 0.5 * (tri_v[1] + tri_v[2])
                    m20 = 0.5 * (tri_v[2] + tri_v[0])
                    for st in ((tri_v[0], m01, m20), (m01, tri_v[1], m12), (m20, m12, tri_v[2]), (m01, m12, m20)):
                        nxt.append((np.asarray(st, dtype=float), col0))
                else:
                    nxt.append((tri_v, col0))
            batch = nxt
            if max(np.linalg.norm(t[1] - t[0]) for t, _c in batch) <= 12.5:
                break
        for tri_v, col0 in batch:
            nn = np.cross(tri_v[1] - tri_v[0], tri_v[2] - tri_v[0])
            nn = nn / max(np.linalg.norm(nn), 1e-12)
            if np.dot(nn, cam.eye - tri_v.mean(0)) < 0:
                nn = -nn
            shade = 0.42 + 0.58 * max(0.0, float(np.dot(nn, light)))
            col = np.clip(col0 * shade, 0, 255)
            all_v.append(tri_v)
            all_c.append(np.array([col, col, col]))

    if draw_robot:
        # Robot URDF visual meshes (all 7 links).
        frames = arm.link_frames(q)
        urdf_dir = Path(arm.robot.urdf_path).parent if hasattr(arm.robot, "urdf_path") else None
        if urdf_dir is None:
            # infer from known root relative to workspace
            urdf_dir = Path(__file__).resolve().parents[1] / "resources" / "URDF" / "aubo_i10"
        links_by_name = {l.name: l for l in arm.robot.links}
        for idx, name in enumerate(arm.kin.link_names):
            link = links_by_name.get(name)
            if link is None:
                continue
            Tl = np.asarray(frames[idx], dtype=float)
            for vis in link.visuals:
                if vis.kind != "mesh" or "filename" not in vis.params:
                    continue
                mp = urdf_dir / vis.params["filename"]
                if not mp.exists():
                    continue
                V0, T0, N0 = load_mesh_tris(mp)
                scale = np.asarray(vis.params.get("scale", [1000, 1000, 1000]), dtype=float)
                Torg = np.eye(4)
                Torg[:3, :3] = _rpy_matrix(vis.origin_rpy_rad)
                Torg[:3, 3] = np.asarray(vis.origin_xyz_mm, dtype=float)
                M = Tl @ Torg
                Vw = (V0 * scale[None, :]) @ M[:3, :3].T + M[:3, 3][None, :]
                Rtot = M[:3, :3]
                rgb_base = np.array([int(round(c * 255)) for c in (vis.color_rgb or [0.88, 0.90, 0.92])], dtype=float)
                # Slightly cool industrial tint for metallic arm links.
                rgb_base = 0.65 * rgb_base + 0.35 * np.array([218, 232, 238])
                for ti in range(len(T0)):
                    tv = Vw[T0[ti]]
                    n = Rtot @ N0[ti]
                    nn = np.linalg.norm(n)
                    n = n / nn if nn > 1e-12 else np.array([0.0, 0.0, 1.0])
                    if np.dot(n, cam.eye - tv.mean(0)) < 0:
                        n = -n
                    sh = 0.36 + 0.64 * max(0.0, float(np.dot(n, light)))
                    col = np.clip(rgb_base * sh, 0, 255)
                    all_v.append(tv)
                    all_c.append(np.array([col, col, col]))

        # Scanner body box attached to wrist3 flange along +Z to optical centre.
        P, R, _j = arm._fast_fk_chain(q)
        rt = R[arm._tip_idx]
        pt = P[arm._tip_idx]
        # Build boxes directly in world coordinates using local offsets relative to flange.
        def add_box_local(offset_from_flange: np.ndarray, size: Sequence[float], col_hex: str):
            c_local = np.asarray(offset_from_flange, dtype=float)
            h = np.asarray(size, dtype=float) * 0.5
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
            local = c_local[None, :] + corners * h[None, :]
            world = pt[None, :] + local @ rt.T
            quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
            rgb0 = np.array(hex_rgb(col_hex), dtype=float)
            for i0, i1, i2, i3 in quads:
                for tt in ((i0, i1, i2), (i0, i2, i3)):
                    tv = world[list(tt)]
                    n = np.cross(tv[1] - tv[0], tv[2] - tv[0])
                    n /= max(np.linalg.norm(n), 1e-12)
                    if np.dot(n, cam.eye - tv.mean(0)) < 0:
                        n = -n
                    sh = 0.42 + 0.58 * max(0.0, float(np.dot(n, light)))
                    col = np.clip(rgb0 * sh, 0, 255)
                    all_v.append(tv)
                    all_c.append(np.array([col, col, col]))
        add_box_local(np.array([0, 0, 72.0]), (74, 58, 86), "#2F4F5E")
        add_box_local(np.array([0, 0, 118.0]), (124, 92, 36), TEAL)

    V_all = np.asarray(all_v, dtype=float)          # (M, 3, 3)
    C_all = np.asarray(all_c, dtype=float)          # (M, 3, 3)
    M_n = len(V_all)
    centroids = V_all.mean(axis=1)
    _px, _py, cz = cam.project(centroids)
    order = np.argsort(-cz)  # farthest first

    img = Image.new("RGB", (W, H), hex_rgb(WHITE))
    d = ImageDraw.Draw(img)

    # Project all triangle vertices once.
    flat_v = V_all.reshape(-1, 3)
    px_all, py_all, _z_all = cam.project(flat_v)
    px_all = px_all.reshape(M_n, 3)
    py_all = py_all.reshape(M_n, 3)

    # Draw table triangles with slightly transparent border? Solid polygons first via depth order,
    # and record table grid lines to draw right after their polygons.
    z_all = _z_all.reshape(M_n, 3)
    buf = np.full((H, W, 3), 255, dtype=np.uint8)
    zbuf = np.full((H, W), np.inf, dtype=np.float64)
    for idx in order:
        x0t, x1t, x2t = float(px_all[idx, 0]), float(px_all[idx, 1]), float(px_all[idx, 2])
        y0t, y1t, y2t = float(py_all[idx, 0]), float(py_all[idx, 1]), float(py_all[idx, 2])
        den = (y1t - y2t) * (x0t - x2t) + (x2t - x1t) * (y0t - y2t)
        if abs(den) < 1e-9:
            continue
        xa = max(0, int(math.floor(min(x0t, x1t, x2t))))
        xb = min(W - 1, int(math.ceil(max(x0t, x1t, x2t))))
        ya = max(0, int(math.floor(min(y0t, y1t, y2t))))
        yb = min(H - 1, int(math.ceil(max(y0t, y1t, y2t))))
        if xa > xb or ya > yb:
            continue
        gx, gy = np.meshgrid(np.arange(xa, xb + 1, dtype=np.float64) + 0.5,
                             np.arange(ya, yb + 1, dtype=np.float64) + 0.5)
        w0 = ((y1t - y2t) * (gx - x2t) + (x2t - x1t) * (gy - y2t)) / den
        w1 = ((y2t - y0t) * (gx - x2t) + (x0t - x2t) * (gy - y2t)) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not np.any(inside):
            continue
        z0i, z1i, z2i = max(float(z_all[idx, 0]), 1.0), max(float(z_all[idx, 1]), 1.0), max(float(z_all[idx, 2]), 1.0)
        zz = 1.0 / (w0 / z0i + w1 / z1i + w2 / z2i)
        sub_z = zbuf[ya:yb + 1, xa:xb + 1]
        upd = inside & (zz < sub_z)
        if np.any(upd):
            sub_z[upd] = zz[upd]
            buf[ya:yb + 1, xa:xb + 1][upd] = np.clip(C_all[idx, 0], 0, 255).astype(np.uint8)
    img = Image.fromarray(buf, mode="RGB")

    # Table grid overlay (project lines; draw lightly so part occlusion remains acceptable:
    # draw only grid segments that are on table and rely on part already drawn -> instead draw table grid
    # with depth test approximation: skip drawing table grid to avoid lines crossing part).
    # Overlay RGBA layer for frusta and trajectory (crisp annotations above CAD).
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    def line3(a, b, col_rgba, w):
        pxa, pya, za = cam.project(np.array([a], dtype=float))
        pxb, pyb, zb = cam.project(np.array([b], dtype=float))
        if za[0] <= 1 or zb[0] <= 1:
            return
        od.line([(float(pxa[0]), float(pya[0])), (float(pxb[0]), float(pyb[0]))], fill=col_rgba, width=max(2, int(w * 1.6)))

    # Trajectory polyline between executed view positions (and initial q_init sensor point if desired).
    if len(view_positions) >= 2:
        vp = np.asarray(view_positions, dtype=float)
        for i in range(len(vp) - 1):
            line3(vp[i], vp[i + 1], (*hex_rgb(trajectory_color), 235), 3)

    # FOV frusta for selected view indices.
    if show_frusta:
        picks = list(frustum_indices) if frustum_indices else list(range(len(view_positions)))
        fcolors = [TEAL, ORANGE, BLUE, PURPLE, CORAL]
        fov_w_half = math.tan(math.radians(38.26 * 0.5))
        fov_h_half = math.tan(math.radians(21.94 * 0.5))
        for k, vi in enumerate(picks):
            if vi < 0 or vi >= len(view_positions):
                continue
            eye = np.asarray(view_positions[vi], dtype=float)
            a = np.asarray(view_axes[vi], dtype=float)
            a = a / max(np.linalg.norm(a), 1e-12)
            upv = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
            xr = np.cross(upv, a)
            xr /= np.linalg.norm(xr)
            yr = np.cross(a, xr)
            D = 420.0
            corners = [eye + D * a + sx * D * fov_w_half * xr + sy * D * fov_h_half * yr
                       for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            rgba = (*hex_rgb(fcolors[k % len(fcolors)]), 215)
            fill_rgba = (*hex_rgb(fcolors[k % len(fcolors)]), 26)
            pxs, pys, zs = cam.project(np.array(corners))
            if np.all(zs > 1):
                poly = [(float(pxs[i]), float(pys[i])) for i in range(4)]
                od.polygon(poly, fill=fill_rgba, outline=rgba)
                for cc in corners:
                    line3(eye, cc, rgba, 2.2)
                for i in range(4):
                    line3(corners[i], corners[(i + 1) % 4], rgba, 2.4)

    img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
    d = ImageDraw.Draw(img)

    # Draw camera markers & labels last (billboard).
    fcols = [TEAL, ORANGE, BLUE, PURPLE, CORAL]
    for i, pos in enumerate(view_positions):
        px, py, _z = cam.project(np.asarray([pos], dtype=float))
        r = 13 * (W / 1500.0)
        d.ellipse([float(px[0]) - r, float(py[0]) - r, float(px[0]) + r, float(py[0]) + r],
                  fill=hex_rgb(fcols[i % len(fcols)]), outline=(255, 255, 255), width=max(2, int(3 * W / 1500)))
        if show_markers:
            lbl = (marker_labels[i] if marker_labels is not None and i < len(marker_labels) else str(i + 1))
            fnt = font(int(24 * W / 1500))
            # Label above-right of marker dot.
            bb = d.textbbox((0, 0), lbl, font=fnt)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            ox, oy = float(px[0]) + r * 0.9, float(py[0]) - th - r * 0.6
            d.rounded_rectangle([ox - 4, oy - 2, ox + tw + 5, oy + th + 6], radius=4, fill=(255, 255, 255), outline=hex_rgb(INK))
            d.text((ox, oy), lbl, font=fnt, fill=hex_rgb(INK))

    # Downsample to dst_box and paste.
    sub = img.resize((int(round((x1 - x0) * cv.scale)), int(round((y1 - y0) * cv.scale))), Image.LANCZOS)
    cv.img.paste(sub, (cv._p(x0), cv._p(y0)))
    cv.d = ImageDraw.Draw(cv.img)
    # Return a Camera3D mapped to logical cv coordinates for 2D callout leader lines.
    class MappedCam:
        def __init__(self, inner: Camera3D):
            self.inner = inner
        def p2(self, pt: Sequence[float]) -> Tuple[float, float]:
            px, py = self.inner.p2(pt)
            return (x0 + px / self.inner.w * (x1 - x0), y0 + py / self.inner.h * (y1 - y0))
    return MappedCam(cam)  # type: ignore[return-value]
