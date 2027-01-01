#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Publication figures for the MIF-ARM manuscript (Optics & Laser Technology).

Uses the project's pure-Python/Pillow supersampled vector-style renderer
(`infofield_paper_render.py`) -> zero new dependencies, dual PNG (600 dpi) + PDF.
Every quantitative panel reads round JSON/NPZ files through
`analyze_infofield_v2_rounds` so figure values match the manuscript tables.

Design rules followed (scientific-visualization / academic-plotting):
  * colour-blind-safe, figure-wide consistent method palette (10 distinct hues);
  * bar charts start at zero; non-zero axes only for dot/line/scatter panels and
    are disclosed in the caption;
  * error bars always carry their type (SD) in the caption;
  * every axis has a unit-bearing or explicitly defined label;
  * legends placed outside the data area and checked at final print size.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "python"), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from infofield_paper_render import (  # noqa: E402
    BLUE, BLUE_DARK, BLUE_LIGHT, BORDER, CORAL, GREEN, GREY, GREY_LIGHT, GREY_MID, INK, INK_SOFT,
    ORANGE, ORANGE_DARK, ORANGE_LIGHT, PANEL_BG, PURPLE, TEAL, TEAL_DARK, TEAL_LIGHT, WHITE,
    Axes, Canvas, draw_colorbar, heatmap_panel, render_cell_3d,
)
from analyze_infofield_v2_rounds import (  # noqa: E402
    RoundData, add_internal_indices, paired_stats, analyze_round,
)

DATA = ROOT / "paper" / "infofield_mif_arm" / "data"
FIG = ROOT / "paper" / "infofield_mif_arm" / "figures"

# Canonical method ordering and display styles.
ORDER10 = [
    "mif_arm_frozen", "nbv", "visibility_cone", "degeneracy_nbv", "feature_fmq",
    "gain_frontier", "normal_raster", "gs_nbv", "yang_obs_fill", "yang_degeneracy_nbv",
]
SHORT_LBL = {
    "mif_arm_frozen": "MIF-ARM", "mif_v2_ref": "MIF-ARM", "mif_arm": "MIF-ARM",
    "nbv": "NBV", "visibility_cone": "Vis-\ncone", "degeneracy_nbv": "Deg.\nNBV",
    "feature_fmq": "Feat.\nFMQ", "gain_frontier": "Gain\nfront.", "normal_raster": "Raster",
    "gs_nbv": "GS-\nNBV", "yang_obs_fill": "Yang\nfill", "yang_degeneracy_nbv": "Yang\norig.",
}
# Figure-wide consistent, colour-blind-distinguishable palette (10 methods).
COL_MAP = {
    "mif_arm_frozen": TEAL, "mif_v2_ref": TEAL, "mif_arm": TEAL,
    "nbv": BLUE, "visibility_cone": ORANGE, "degeneracy_nbv": PURPLE,
    "feature_fmq": "#3FA7D6", "gain_frontier": "#C8A126", "normal_raster": "#7F7F7F",
    "gs_nbv": "#5B9A4A", "yang_obs_fill": "#A63A3A", "yang_degeneracy_nbv": "#CC79A7",
}
FULL_LBL = {
    "mif_arm_frozen": "MIF-ARM (proposed)", "nbv": "Greedy NBV", "visibility_cone": "Visibility-cone cover",
    "degeneracy_nbv": "Degeneracy NBV (orig.)", "feature_fmq": "Feature FMQ", "gain_frontier": "Gain frontier",
    "normal_raster": "Normal raster", "gs_nbv": "3DGS-splat NBV", "yang_obs_fill": "Yang view score (full budget)",
    "yang_degeneracy_nbv": "Yang degeneracy NBV",
}
# Short legend labels used in compact two-column legends.
LEG_SHORT = {
    "mif_arm_frozen": "MIF-ARM (proposed)", "nbv": "Greedy NBV", "visibility_cone": "Vis.-cone cover",
    "degeneracy_nbv": "Deg. NBV", "feature_fmq": "Feat. FMQ", "gain_frontier": "Gain frontier",
    "normal_raster": "Raster", "gs_nbv": "3DGS-NBV", "yang_obs_fill": "Yang score (full budget)",
    "yang_degeneracy_nbv": "Yang degeneracy NBV",
}


def _round_exists(rid: int) -> bool:
    return (DATA / "rounds_v2" / f"round_{rid:02d}.json").exists()


def _load_rd(rid: int) -> RoundData:
    rd = RoundData(rid)
    add_internal_indices(rd)
    return rd


def _mean_sd(rd: RoundData, m: str, met: str, reg: str, arm: str = "i10", budget: Optional[int] = 10) -> Tuple[float, float]:
    rows = rd.filter_rows(method=m, regime=reg, arm=arm, budget=budget)
    vals = np.array([float(r[met]) for r in rows if r.get(met) is not None and np.isfinite(float(r[met]))], dtype=float)
    if not len(vals):
        return float("nan"), 0.0
    return float(np.mean(vals)), float(np.std(vals))


def _tag(cv: Canvas, x: float, y: float, s: str, *, size: int = 24, anchor: str = "lm",
         color: str = INK, bold: bool = False, bg: str = WHITE) -> None:
    """Text with an opaque white backing box so it stays readable over grid/bubbles."""
    w = cv.text_width(s, size, bold)
    h = size * 1.12
    ha = anchor[0]
    va = anchor[1] if len(anchor) > 1 else "a"
    if ha == "l":
        rx0, rx1 = x - 5, x + w + 5
    elif ha == "r":
        rx0, rx1 = x - w - 5, x + 5
    else:
        rx0, rx1 = x - w / 2 - 5, x + w / 2 + 5
    if va == "m":
        ry0, ry1 = y - h / 2 - 3, y + h / 2 + 3
    elif va in ("b", "s", "d"):
        ry0, ry1 = y - h - 3, y + 4
    else:
        ry0, ry1 = y - 4, y + h + 3
    cv.box(rx0, ry0, rx1, ry1, fill=bg, outline=None, radius=5)
    cv.text(x, y, s, size=size, bold=bold, color=color, anchor=anchor)


def grouped_bars(cv: Canvas, box: Tuple[float, float, float, float], cat_labels: Sequence[str],
                 series: Sequence[Tuple[str, Sequence[float], str, Optional[Sequence[float]]]],
                 ylim: Tuple[float, float], *, ylabel: str = "", yticks: Sequence[float],
                 yfmt: str = "{:.2f}", bar_labels: bool = False, label_fmt: str = "{:.3f}",
                 label_size: int = 22, tick_size: int = 28, label_tick_size: int = 32,
                 ylabel_offset: float = 108, xlabel_offset: float = 72,
                 legend_items: Sequence[Tuple[str, str, str]] = (), legend_pos: Optional[Tuple[float, float]] = None,
                 legend_ncol: int = 2, legend_col_w: float = 360, legend_size: int = 26,
                 x_tick_angle: int = 0, hlines: Sequence[Tuple[float, str]] = ()) -> Axes:
    ax = Axes(cv, box, (-0.55, len(cat_labels) - 0.45), ylim, xlabel="", ylabel=ylabel,
              xticks=list(range(len(cat_labels))), yticks=yticks, xticklabels=list(cat_labels),
              yfmt=yfmt, tick_size=tick_size, label_size=label_tick_size,
              xlabel_offset=xlabel_offset, ylabel_offset=ylabel_offset, x_tick_angle=x_tick_angle)
    n_s = len(series)
    slot_w = (box[2] - box[0]) / max(len(cat_labels), 1)
    group_w = slot_w * 0.80
    bw = group_w / max(n_s, 1)
    for gi in range(len(cat_labels)):
        center_px = ax.x(gi)
        gx0 = center_px - group_w / 2.0
        for si, (_name, vals, col, errs) in enumerate(series):
            v = float(vals[gi])
            if not math.isfinite(v):
                continue
            bx0 = gx0 + si * bw
            bx1 = bx0 + bw * 0.90
            ytop = ax.y(max(ylim[0], min(ylim[1], v)))
            ybot = ax.y(ylim[0])
            cv.box(bx0, ytop, bx1, ybot, fill=col, outline=WHITE, width=1)
            if errs is not None and errs[gi] is not None and math.isfinite(float(errs[gi])):
                e = float(errs[gi])
                ylo = ax.y(max(ylim[0], min(ylim[1], v - e)))
                yhi = ax.y(max(ylim[0], min(ylim[1], v + e)))
                cxm = (bx0 + bx1) / 2.0
                cv.line([(cxm, yhi), (cxm, ylo)], color=INK, width=2)
                for yy in (yhi, ylo):
                    cv.line([(cxm - 7, yy), (cxm + 7, yy)], color=INK, width=2)
            if bar_labels:
                ev = float(errs[gi]) if (errs is not None and errs[gi] is not None and math.isfinite(float(errs[gi]))) else 0.0
                y_lab = ax.y(min(ylim[1], v + ev + 0.012 * (ylim[1] - ylim[0])))
                cv.text((bx0 + bx1) / 2, max(box[1] - 2, y_lab), label_fmt.format(v), size=label_size, color=INK, anchor="mb")
    for yv, col in hlines:
        py = ax.y(yv)
        cv.line([(box[0], py), (box[2], py)], color=col, width=3, dash=(8, 6))
    if legend_items and legend_pos is not None:
        cv.legend(legend_pos[0], legend_pos[1], list(legend_items), size=legend_size,
                  ncol=legend_ncol, col_w=legend_col_w, row_h=40)
    return ax


def panel_grid_boxes(w: int, h: int, ncols: int, nrows: int, *, left: int = 165, top: int = 145,
                     right_pad: int = 70, bottom_pad: int = 135, gap_x: int = 170, gap_y: int = 190) -> List[Tuple[int, int, int, int]]:
    bw = (w - left - right_pad - gap_x * (ncols - 1)) / ncols
    bh = (h - top - bottom_pad - gap_y * (nrows - 1)) / nrows
    out = []
    for r in range(nrows):
        for c in range(ncols):
            x0 = left + c * (bw + gap_x)
            y0 = top + r * (bh + gap_y)
            out.append((int(x0), int(y0), int(x0 + bw), int(y0 + bh)))
    return out


# ---------------------------------------------------------------------------
# Fig. 1: Motivation (stopping mismatch + metric survivor bias)
# ---------------------------------------------------------------------------
def fig1_motivation() -> None:
    if not (_round_exists(25) and _round_exists(28)):
        return
    rd25 = _load_rd(25)
    rd28 = _load_rd(28)
    W, H = 2360, 1120
    cv = Canvas(W, H, bg=WHITE, scale=2)
    boxes = panel_grid_boxes(W, H, 2, 1, left=175, top=250, right_pad=80, bottom_pad=230, gap_x=250)

    # (a) Stopping-goal mismatch: orig. early-stop vs budget fill vs MIF.
    cv.panel_tag(40, 44, "(a)", "Early stopping vs metrology budget (dev parts, spatial)")
    m_bars = ["yang_degeneracy_nbv", "yang_obs_fill", "mif_v2_ref"]
    lbls = ["Yang orig.\n(early stop)", "Yang view score\n(full budget)", "MIF-ARM\n(proposed)"]
    eff_v = [_mean_sd(rd25, m, "effective_coverage", "spatial")[0] for m in m_bars]
    eff_e = [_mean_sd(rd25, m, "effective_coverage", "spatial")[1] for m in m_bars]
    vw_v = [_mean_sd(rd25, m, "view_count", "spatial")[0] for m in m_bars]
    ax = grouped_bars(cv, boxes[0], lbls, [("Effective coverage", eff_v, TEAL, eff_e)],
                      (0.0, 0.80), ylabel="Effective coverage", yticks=[0, 0.2, 0.4, 0.6, 0.8],
                      bar_labels=True, label_fmt="{:.3f}", label_size=30, tick_size=28,
                      label_tick_size=30, ylabel_offset=112)
    for i, nv in enumerate(vw_v):
        cx = ax.x(i)
        cv.text(cx, ax.y(0.035), f"{nv:.1f} views\nmean", size=28, bold=True, color=WHITE, anchor="mb", align="center")

    # (b) Metric audit: naive surviving-only RMSE vs GUM u_c (stress).
    cv.panel_tag(1120, 44, "(b)", "Surviving-only RMSE vs fused u_c (stress)")
    m_list = ["normal_raster", "visibility_cone", "nbv", "yang_obs_fill", "mif_v2_ref"]
    m_lbls = ["Raster", "Vis.-cone", "NBV", "Yang\nscore", "MIF-ARM"]
    rm_v = [_mean_sd(rd28, m, "accuracy_rmse_mm", "stress")[0] for m in m_list]
    rm_e = [_mean_sd(rd28, m, "accuracy_rmse_mm", "stress")[1] for m in m_list]
    gum_v = [_mean_sd(rd28, m, "gum_std_unc_mm", "stress")[0] for m in m_list]
    gum_e = [_mean_sd(rd28, m, "gum_std_unc_mm", "stress")[1] for m in m_list]
    grouped_bars(cv, boxes[1], m_lbls,
                 [("Surviving-only RMSE", rm_v, "#B9C4CC", rm_e), ("Fused u_c", gum_v, BLUE, gum_e)],
                 (0.0, 0.08), ylabel="Error / uncertainty (mm)",
                 yticks=[0.0, 0.02, 0.04, 0.06, 0.08], yfmt="{:.2f}",
                 bar_labels=False, tick_size=28, label_tick_size=30, ylabel_offset=118,
                 legend_items=[("Surviving-only RMSE", "#B9C4CC", "bar"), ("Fused u_c (inverse-variance)", BLUE, "bar")],
                 legend_pos=(boxes[1][0] + 20, 176), legend_ncol=2, legend_col_w=430, legend_size=25)

    cv.text(W / 2, H - 54,
            "Error bars: ±1 SD over 5 seeds × 6 development parts (n = 30). (a) Mean executed view count printed inside bars.",
            size=25, color=INK_SOFT, anchor="mb")
    cv.save(FIG / "fig_v2_1_motivation", dpi=600, pdf=True)


# ---------------------------------------------------------------------------
# Fig. 2: Framework overview (vector diagram)
# ---------------------------------------------------------------------------
def fig2_framework() -> None:
    W, H = 2440, 1360
    cv = Canvas(W, H, bg=WHITE, scale=2)
    cv.text(W / 2, 44, "MIF-ARM: measurement-aware information field on the robot manifold with fused-uncertainty evaluation",
            size=34, bold=True, color=INK, anchor="ma")

    cards = [
        (50, 140, 780, 1200, BLUE_LIGHT, BLUE, "I · Physical sensing & pose model", [
            "Sensor return model (shared kernel):",
            "• Rectangular FOV 38.26° × 21.94°",
            "• Incidence ≤ 45°, DOF 350–650 mm",
            "• Logistic survival p_surv(I, θ)",
            "6-DoF flange pose & camera basis:",
            "• R_cam(q) from flange FK (true roll)",
            "• Roll offsets searched on manifold",
            "Executable manifold constraints:",
            "• URDF limits + σ_min singularity gate",
            "• Workpiece, table & self-collision",
            "• 11-point segment interpolation check",
        ]),
        (855, 140, 1585, 1200, TEAL_LIGHT, TEAL_DARK, "II · Field × manifold motion planning", [
            "Multi-standoff verified pool (K ≈ 220):",
            "• Diverse baselines & close-up standoffs",
            "• Pre-verified 6-DoF IK + roll optima",
            "Outer sequence score:",
            "  S = w_cov·gain_eff + w_info·info_norm",
            "      + w_div·Δlog det(M_dir) − λ_move·C",
            "• gain_eff: precision-weighted",
            "  residual / posterior coverage",
            "• D-optimal viewing-direction moment",
            "Trust-region manifold refinement:",
            "• grad log J steps on the kinematic",
            "  manifold (small trust region)",
            "• Fixed-basis checkpoints re-ranked",
            "  on the full outer score",
        ]),
        (1660, 140, 2390, 1200, ORANGE_LIGHT, ORANGE_DARK, "III · Acquisition and metrology", [
            "Simulated physical acquisition:",
            "• Albedo ρ(x), unknown to planner prior",
            "• Spatial dark patches & dropout",
            "• Noise σ(x, θ) + bias b(θ)",
            "Optional posterior belief:",
            "• Grid posterior p(ρ_i | survivals)",
            "  updated by Bernoulli likelihood",
            "• measured_once residual targets",
            "  re-visiting of dark patches",
            "Independent metrology (held-out probes):",
            "• Coverage & ceiling-normalised eff.",
            "• Feature coverage & feature RMSE",
            "• Common-mask RMSE",
            "• Fused inverse-variance u_c",
        ]),
    ]
    for x0, y0, x1, y1, fillc, edgec, title, lines in cards:
        cv.box(x0, y0, x1, y1, fill=fillc, outline=edgec, width=4, radius=22)
        cv.box(x0, y0, x1, y0 + 82, fill=edgec, outline=edgec, radius=20)
        cv.text((x0 + x1) / 2, y0 + 41, title, size=31, bold=True, color=WHITE, anchor="mm")
        yy = y0 + 82 + 60
        for ln in lines:
            is_sub = ln.endswith(":") and not ln.startswith(" ")
            cv.text(x0 + 28, yy, ln, size=29, bold=is_sub, color=INK if is_sub else INK_SOFT, anchor="la")
            yy += 65

    cv.arrow(786, 670, 848, 670, color=TEAL_DARK, width=8, head=28)
    cv.arrow(1591, 670, 1653, 670, color=TEAL_DARK, width=8, head=28)
    cv.poly_arrow([(2025, 1204), (2025, 1262), (1220, 1262), (1220, 1204)], color=CORAL, width=7, head=26)
    cv.text(1622, 1282, "Optional posterior: survival observations update the reflectance belief and re-drive planning",
            size=27, bold=True, color=CORAL, anchor="ma")

    cv.save(FIG / "fig_v2_2_framework", dpi=600, pdf=True)


# ---------------------------------------------------------------------------
# Fig. 3: Rectangular FOV field & physical consistency
# ---------------------------------------------------------------------------
def fig3_fov_physics() -> None:
    W, H = 2400, 1120
    cv = Canvas(W, H, bg=WHITE, scale=2)
    hw_x = math.tan(math.radians(38.26 * 0.5))
    hw_y = math.tan(math.radians(21.94 * 0.5))
    n = 160
    xs = np.linspace(-0.50, 0.50, n)
    ys = np.linspace(-0.30, 0.30, n)
    gx_x = np.zeros((n, n))
    gx_y = np.zeros((n, n))
    half_ang_h = math.radians(10.97)
    fov_cos = math.cos(half_ang_h)
    sig = lambda z: 1.0 / (1.0 + math.exp(-z))
    for i, ay in enumerate(ys):
        for j, ax in enumerate(xs):
            rad = math.hypot(math.atan(ax), math.atan(ay))
            s_circle = sig(150.0 * (math.cos(rad) - fov_cos))
            ax_ang = abs(math.atan(ax))
            ay_ang = abs(math.atan(ay))
            rx = math.sqrt(ax_ang ** 2 + 0.01 ** 2)
            ry = math.sqrt(ay_ang ** 2 + 0.01 ** 2)
            sx = sig(90.0 * (math.radians(19.13) - rx))
            sy = sig(90.0 * (math.radians(10.97) - ry))
            gx_x[i, j] = s_circle
            gx_y[i, j] = sx * sy

    b1 = (160, 250, 700, 780)
    b2 = (950, 250, 1490, 780)
    cv.panel_tag(30, 46, "(a)", "Inscribed-circle gate (legacy)")
    cv.panel_tag(815, 46, "(b)", "Smooth rectangular FOV gate (logistic edge)")
    heatmap_panel(cv, b1, gx_x, vmin=0.0, vmax=1.0, cmap_kind="teal")
    heatmap_panel(cv, b2, gx_y, vmin=0.0, vmax=1.0, cmap_kind="teal")
    draw_colorbar(cv, (735, 250, 770, 780), 0.0, 1.0, cmap_kind="teal", ticks=[0, 0.25, 0.5, 0.75, 1.0], label="")
    draw_colorbar(cv, (1525, 250, 1560, 780), 0.0, 1.0, cmap_kind="teal", ticks=[0, 0.25, 0.5, 0.75, 1.0], label="")

    def to_px(bx, axv, ayv):
        x0, y0, x1, y1 = bx
        return x0 + (axv - (-0.50)) / 1.0 * (x1 - x0), y1 - (ayv - (-0.30)) / 0.6 * (y1 - y0)

    for bx in (b1, b2):
        corners = [to_px(bx, -hw_x, -hw_y), to_px(bx, hw_x, -hw_y), to_px(bx, hw_x, hw_y), to_px(bx, -hw_x, hw_y), to_px(bx, -hw_x, -hw_y)]
        cv.line(corners, color=CORAL, width=4, dash=(10, 7))
        th = np.linspace(0, 2 * math.pi, 120)
        r_in = math.tan(math.radians(10.97))
        circ = [to_px(bx, r_in * math.cos(t), r_in * math.sin(t)) for t in th]
        cv.line(circ, color=BLUE_DARK, width=3, dash=(6, 6))

    for bx in (b1, b2):
        x0, y0, x1, y1 = bx
        for tv in (-0.4, -0.2, 0.0, 0.2, 0.4):
            frac = (tv + 0.50) / 1.0
            cv.text(x0 + frac * (x1 - x0), y1 + 12, f"{tv:g}".replace("-", "−"), size=23, color=INK, anchor="ma")
        for tv in (-0.2, 0.0, 0.2):
            frac = (tv + 0.30) / 0.6
            cv.text(x0 - 12, y1 - frac * (y1 - y0), f"{tv:g}".replace("-", "−"), size=23, color=INK, anchor="rm")
        cv.text((x0 + x1) / 2, y1 + 58, "Tangent slope u_x = tan(θ_x)", size=26, bold=True, color=INK, anchor="ma")
        cv.vtext(x0 - 92, (y0 + y1) / 2, "Tangent slope u_y = tan(θ_y)", size=25, bold=True, color=INK)
    cv.text(400, 900, "legacy: hard inscribed-circle gate", size=23, color=INK_SOFT, anchor="ma")
    cv.text(1190, 900, "s_fov: logistic x/y gates (k = 90), nominal boundary", size=23, color=INK_SOFT, anchor="ma")

    # Shared boundary legend below the heatmaps.
    ly1, ly2 = 962, 1010
    cv.line([(165, ly1), (235, ly1)], color=CORAL, width=4, dash=(10, 7))
    cv.text(250, ly1, "Nominal rectangular FOV boundary (half-angles 19.13° × 10.97°)", size=24, color=INK, anchor="lm")
    cv.line([(165, ly2), (235, ly2)], color=BLUE_DARK, width=3, dash=(6, 6))
    cv.text(250, ly2, "Inscribed circle of the legacy model (half-angle 10.97°)", size=24, color=INK, anchor="lm")

    # Right panel: cumulative physical upgrades.
    if _round_exists(22):
        rd22 = _load_rd(22)
        m_order = ["phys_legacy", "phys_fov_rect", "phys_plus_flange_basis", "phys_plus_rcam", "phys_plus_roll", "phys_plus_safety", "phys_full_v2ref"]
        lbls = ["Legacy", "+Rect", "+Flange", "+Rcam", "+Roll", "+Safety", "Full"]
        eff = [_mean_sd(rd22, m, "effective_coverage", "spatial")[0] for m in m_order]
        eff_e = [_mean_sd(rd22, m, "effective_coverage", "spatial")[1] for m in m_order]
        feat = [_mean_sd(rd22, m, "feature_effective_coverage", "spatial")[0] for m in m_order]
        feat_e = [_mean_sd(rd22, m, "feature_effective_coverage", "spatial")[1] for m in m_order]
        cv.panel_tag(1650, 46, "(c)", "Cumulative physical upgrades (spatial)")
        grouped_bars(cv, (1745, 250, 2350, 780), lbls,
                     [("Effective coverage", eff, TEAL, eff_e), ("Feature eff. coverage", feat, BLUE, feat_e)],
                     (0.0, 0.72), ylabel="Coverage", yticks=[0, 0.2, 0.4, 0.6], label_size=21, tick_size=23,
                     label_tick_size=26, x_tick_angle=-32, xlabel_offset=150, ylabel_offset=104)
        cv.legend(1755, 905, [("Effective coverage", TEAL, "bar"), ("Feature eff. coverage", BLUE, "bar")],
                  size=24, ncol=1, row_h=42)
        cv.text(1745, 1016, "Error bars: ±1 SD (n = 30); steps are cumulative.", size=22, color=INK_SOFT, anchor="la")
    else:
        cv.text(1920, 450, "(c) pending", size=28, color=GREY)

    cv.save(FIG / "fig_v2_3_fov_physics", dpi=600, pdf=True)


# ---------------------------------------------------------------------------
# Fig. 4: Held-out main benchmark (R37), 3x2 panel grid on spatial
# ---------------------------------------------------------------------------
def fig4_main_benchmark() -> None:
    if not _round_exists(37):
        return
    rd = _load_rd(37)
    reg = "spatial"
    meths = [m for m in ORDER10 if rd.filter_rows(method=m)]
    lbls4 = {"mif_arm_frozen": "MIF-\nARM", "nbv": "NBV", "visibility_cone": "Vis.\ncone", "degeneracy_nbv": "Deg.",
             "feature_fmq": "FMQ", "gain_frontier": "Gain", "normal_raster": "Rast.", "gs_nbv": "GS",
             "yang_obs_fill": "Yang\nfill", "yang_degeneracy_nbv": "Yang\norig."}
    lbls = [lbls4.get(m, m) for m in meths]
    W, H = 2400, 2140
    cv = Canvas(W, H, bg=WHITE, scale=2)
    boxes = panel_grid_boxes(W, H, 3, 2, left=175, top=205, right_pad=55, bottom_pad=200, gap_x=155, gap_y=200)

    def _axis_for(met: str, cands: Sequence[Tuple[float, Sequence[float], str]]) -> Tuple[Tuple[float, float], Sequence[float], str]:
        vmax = 0.0
        for m in meths:
            mu, sd = _mean_sd(rd, m, met, reg)
            if math.isfinite(mu):
                vmax = max(vmax, mu + (sd if math.isfinite(sd) else 0.0))
        for top, ticks, fmt in cands:
            if vmax <= top + 1e-9:
                return (0.0, top), ticks, fmt
        top, ticks, fmt = cands[-1]
        step = float(ticks[1] - ticks[0])
        nt = int(math.ceil(vmax / step)) * step
        n = int(round(nt / step))
        return (0.0, nt), [i * step for i in range(n + 1)], fmt

    specs = [
        ("(a)", "Effective coverage", "effective_coverage", "Effective coverage",
         [(0.6, [0, 0.2, 0.4, 0.6], "{:.1f}"), (0.8, [0, 0.2, 0.4, 0.6, 0.8], "{:.1f}")]),
        ("(b)", "Ceiling-normalised coverage", "eff_over_geom_ceiling", "Eff. / geometric ceiling",
         [(1.0, [0, 0.25, 0.5, 0.75, 1.0], "{:.2f}"), (1.25, [0, 0.25, 0.5, 0.75, 1.0, 1.25], "{:.2f}")]),
        ("(c)", "Feature effective coverage", "feature_effective_coverage", "Feature eff. coverage",
         [(0.6, [0, 0.2, 0.4, 0.6], "{:.1f}"), (0.8, [0, 0.2, 0.4, 0.6, 0.8], "{:.1f}")]),
        ("(d)", "Surviving-probe RMSE", "accuracy_rmse_mm", "RMSE (mm)",
         [(0.08, [0, 0.02, 0.04, 0.06, 0.08], "{:.2f}"), (0.10, [0, 0.02, 0.04, 0.06, 0.08, 0.10], "{:.2f}")]),
        ("(e)", "Fused standard uncertainty", "gum_std_unc_mm", "Fused u_c (mm)",
         [(0.06, [0, 0.02, 0.04, 0.06], "{:.2f}"), (0.08, [0, 0.02, 0.04, 0.06, 0.08], "{:.2f}")]),
        ("(f)", "Open-path joint travel", "joint_travel_rad", "Joint travel (rad)",
         [(25, [0, 5, 10, 15, 20, 25], "{:.0f}"), (30, [0, 5, 10, 15, 20, 25, 30], "{:.0f}")]),
    ]
    for idx, (tag, title, met, yl, cands) in enumerate(specs):
        bx = boxes[idx]
        ylim, yt, yfmt = _axis_for(met, cands)
        cv.panel_tag(max(20, bx[0] - 40), bx[1] - 100, tag, title)
        vals, errs = [], []
        for m in meths:
            v, e = _mean_sd(rd, m, met, reg)
            vals.append(v)
            errs.append(e)
        cols = [COL_MAP.get(m, BLUE) for m in meths]
        ax = Axes(cv, bx, (-0.55, len(lbls) - 0.45), ylim, xlabel="", ylabel=yl,
                  xticks=list(range(len(lbls))), yticks=yt, xticklabels=lbls, yfmt=yfmt,
                  tick_size=22, label_size=29, ylabel_offset=118)
        slot_w = (bx[2] - bx[0]) / len(lbls)
        bw = slot_w * 0.72
        for gi, (v, e, col) in enumerate(zip(vals, errs, cols)):
            if not math.isfinite(v):
                continue
            cxp = ax.x(gi)
            ytop = ax.y(max(ylim[0], min(ylim[1], v)))
            ybot = ax.y(ylim[0])
            cv.box(cxp - bw / 2, ytop, cxp + bw / 2, ybot, fill=col, outline=WHITE, width=2)
            if math.isfinite(e):
                yhi = ax.y(min(ylim[1], v + e))
                ylo = ax.y(max(ylim[0], v - e))
                cv.line([(cxp, yhi), (cxp, ylo)], color=INK, width=2)
                cv.line([(cxp - 8, yhi), (cxp + 8, yhi)], color=INK, width=2)
                cv.line([(cxp - 8, ylo), (cxp + 8, ylo)], color=INK, width=2)

    cv.text(W / 2, H - 62,
            "Strictly held-out workpieces (n = 6), 5 seeds, budget K = 10; self-collision and 11-point segment safety enforced on all methods.",
            size=25, color=INK_SOFT, anchor="mb")
    cv.text(W / 2, H - 26,
            "Bars: mean over 30 runs; error bars: ±1 SD. Bar colours follow the figure-wide method palette; mean values are given in the main table.",
            size=25, color=INK_SOFT, anchor="mb")
    cv.save(FIG / "fig_v2_4_main_benchmark", dpi=600, pdf=True)


# ---------------------------------------------------------------------------
# Fig. 5: Qualitative 3D surface survival + frusta comparison
# ---------------------------------------------------------------------------
def fig5_qualitative_3d() -> None:
    jpath = DATA / "v2_figure_assets.json"
    npath = DATA / "v2_figure_assets.npz"
    if not (jpath.exists() and npath.exists()):
        return
    from sim import arm_feasible
    meta = json.loads(jpath.read_text(encoding="utf-8"))["scenes"]
    z = np.load(npath, allow_pickle=False)
    mcols = ["mif_arm_frozen", "nbv", "yang_obs_fill", "yang_degeneracy_nbv"]
    mlbls = ["MIF-ARM (proposed)", "Greedy NBV", "Yang score (full budget)", "Yang orig. (early stop)"]

    cell_w, cell_h = 540, 470
    W = 150 + 4 * (cell_w + 30)
    H = 190 + len(meta) * (cell_h + 110) + 160
    cv = Canvas(W, H, bg=WHITE, scale=2)
    arm_cache = {}
    part_title = {"shock_tower": "Held-out: shock tower (scaled 3.2×)", "car_door": "Held-out: inner car-door panel",
                  "flange": "Development reference (not held out): thin flange"}

    for ri, sc in enumerate(meta):
        tag = f"{sc['part']}_{sc['regime']}"
        Vw = np.asarray(z[f"{tag}_Vw"], dtype=float)
        T = np.asarray(z[f"{tag}_T"], dtype=int)
        tri_nn = np.asarray(z[f"{tag}_tri_nn"], dtype=int)
        rho = np.asarray(z[f"{tag}_rho_local"], dtype=float)
        rho_tri = rho[tri_nn]
        tz = float(sc["table_z"])
        y_row = 175 + ri * (cell_h + 110)
        if f"i10_{sc['part']}" not in arm_cache:
            arm = arm_feasible.ArmModel(str(ROOT / "resources/URDF/aubo_i10/aubo_i10.urdf"), min_table_clearance_mm=15.0)
            arm.attach_workpiece(Vw, T, table_z_mm=tz)
            arm.enable_self_collision = True
            arm_cache[f"i10_{sc['part']}"] = arm
        arm = arm_cache[f"i10_{sc['part']}"]
        center = (Vw.min(0) + Vw.max(0)) * 0.5
        span = float(np.ptp(Vw, axis=0).max())
        cam_dist = max(2200.0, span * 2.2)
        _cd = np.array([0.35, -0.65, 0.68], dtype=float)
        _cd = _cd / np.linalg.norm(_cd)
        cam_eye = tuple(center + _cd * cam_dist)
        for ci, mname in enumerate(mcols):
            mrec = next((m for m in sc["methods"] if m["label"] == mname), None)
            if mrec is None:
                continue
            surv = np.asarray(z[f"{tag}_{mname}_surv"], dtype=bool)
            sm_tri = surv[tri_nn]
            fc = np.zeros((len(T), 3), dtype=np.uint8)
            c_meas = np.array([28, 160, 162], dtype=np.uint8)
            c_dark_miss = np.array([214, 74, 66], dtype=np.uint8)
            c_bright_miss = np.array([232, 222, 210], dtype=np.uint8)
            fc[:] = c_bright_miss
            fc[(~sm_tri) & (rho_tri < 0.42)] = c_dark_miss
            fc[sm_tri] = c_meas
            x0 = 140 + ci * (cell_w + 30)
            bx = (x0, y_row + 102, x0 + cell_w, y_row + 102 + cell_h - 40)
            q_last = mrec["q_list"][-1] if mrec["q_list"] else [0.0, -0.6, 1.4, 0.0, 1.0, 0.0]
            vpos = [np.asarray(p, dtype=float) for p in mrec["positions_mm"]]
            vax = [np.asarray(a, dtype=float) for a in mrec["axes"]]
            render_cell_3d(cv, bx, arm=arm, q=q_last, workpiece_V=Vw, workpiece_T=T,
                           view_positions=vpos, view_axes=vax, frustum_indices=list(range(len(vpos))),
                           cam_eye=cam_eye, cam_target=(center[0], center[1], center[2] + 20.0), fov_deg=36.0,
                           workpiece_color="#E8DED2", face_colors=fc, table_z=tz, draw_robot=True, show_frusta=True)
            cv.box(bx[0], bx[1], bx[2], bx[3], fill=None, outline=BORDER, width=3, radius=10)
            if ri == 0:
                cv.text((bx[0] + bx[2]) / 2, bx[1] - 18, mlbls[ci], size=31, bold=True,
                        color=TEAL_DARK if ci == 0 else INK, anchor="mb")
            met = mrec["metrics"]
            cv.box(bx[0] + 6, bx[3] - 40, bx[0] + cell_w - 6, bx[3] - 4, fill=INK, outline=None, radius=6)
            cv.text(bx[0] + 16, bx[3] - 10, f"eff={met['eff']:.3f}  views={met['views']}  travel={met['trav']:.1f} rad",
                    size=22, bold=True, color=WHITE, anchor="lm")
        cv.text(40, y_row + 8, part_title.get(sc["part"], sc["part"]), size=31, bold=True, color=INK, anchor="la")

    # Two-row legend strip at bottom.
    ly1, ly2 = H - 104, H - 50
    cv.box(70, ly1 - 15, 104, ly1 + 15, fill="#1CA0A2", outline=None)
    cv.text(116, ly1, "Measured (reference-confirmed)", size=25, color=INK, anchor="lm")
    cv.box(520, ly1 - 15, 554, ly1 + 15, fill="#D64A42", outline=None)
    cv.text(566, ly1, "Unmeasured dark patch", size=25, color=INK, anchor="lm")
    cv.box(960, ly1 - 15, 994, ly1 + 15, fill="#E8DED2", outline=GREY_MID, width=2)
    cv.text(1006, ly1, "Other unmeasured surface", size=25, color=INK, anchor="lm")
    cv.line([(1430, ly1), (1490, ly1)], color=ORANGE, width=6)
    cv.text(1502, ly1, "Executed view sequence (polyline; numbers give visit order)", size=25, color=INK, anchor="lm")
    cv.line([(70, ly2), (110, ly2)], color=TEAL, width=5)
    cv.line([(110, ly2), (144, ly2)], color=ORANGE, width=5)
    cv.line([(144, ly2), (178, ly2)], color=BLUE, width=5)
    cv.text(192, ly2, "Camera frusta: translucent cones with colours cycling by view order", size=25, color=INK, anchor="lm")

    cv.save(FIG / "fig_v2_5_qualitative_3d", dpi=600, pdf=True)


# ---------------------------------------------------------------------------
# Fig. 6: Closed-loop belief under stress + travel-coverage Pareto
# ---------------------------------------------------------------------------
def fig6_closed_loop_pareto() -> None:
    if not (_round_exists(26) and _round_exists(37)):
        return
    rd26 = _load_rd(26)
    rd37 = _load_rd(37)
    W, H = 2400, 1160
    cv = Canvas(W, H, bg=WHITE, scale=2)

    # (a) Dot-line plot (non-zero axis disclosed in caption), mean ± 1 SD.
    cv.panel_tag(40, 44, "(a)", "Posterior-feedback states (dev parts, K = 10)")
    m_sel = ["cl_open_loop", "cl_model_nominal", "cl_obs_nominal", "belief_model_s025", "belief_post_s025"]
    lbls = ["Open loop\n(no belief)", "Model\nstate", "Observed\nstate", "Belief +\nmodel state", "Posterior\n(measured)"]
    ax = Axes(cv, (180, 240, 1120, 860), (-0.5, 4.5), (0.38, 0.78), ylabel="Effective coverage",
              yticks=[0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75], yfmt="{:.2f}",
              xticks=list(range(5)), xticklabels=lbls, tick_size=24, label_size=29,
              xlabel_offset=70, ylabel_offset=112)
    series = [("spatial", BLUE, "o", -0.13, "Spatial albedo regime", "below"),
              ("stress", ORANGE, "s", +0.13, "Photometric stress regime", "above")]
    for reg, col, mk, dx, _name, lab_side in series:
        ys = [_mean_sd(rd26, m, "effective_coverage", reg)[0] for m in m_sel]
        es = [_mean_sd(rd26, m, "effective_coverage", reg)[1] for m in m_sel]
        xs = [i + dx for i in range(len(m_sel))]
        ax.plot(xs, ys, color=col, width=4)
        for i, (yv, ev) in enumerate(zip(ys, es)):
            xv = xs[i]
            yhi = min(0.78, yv + ev)
            ylo = max(0.38, yv - ev)
            cv.line([(ax.x(xv), ax.y(yhi)), (ax.x(xv), ax.y(ylo))], color=INK, width=2)
            cv.line([(ax.x(xv) - 8, ax.y(yhi)), (ax.x(xv) + 8, ax.y(yhi))], color=INK, width=2)
            cv.line([(ax.x(xv) - 8, ax.y(ylo)), (ax.x(xv) + 8, ax.y(ylo))], color=INK, width=2)
            px, py = ax.px(xv, yv)
            cv.marker(px, py, mk, size=11 if mk == "o" else 10, fill=col, outline=WHITE, width=2)
            if lab_side == "above":
                _tag(cv, px, ax.y(yhi) - 8, f"{yv:.3f}", size=19, anchor="mb", bg=WHITE)
            else:
                _tag(cv, px, ax.y(ylo) + 8, f"{yv:.3f}", size=19, anchor="mt", bg=WHITE)
    cv.legend(190, 160, [(n, c, "line") for _r, c, _k, _dx, n, _ls in series],
              size=24, ncol=2, col_w=380, row_h=40)
    cv.text(180, 1005,
            "Vertical axis truncated to 0.38–0.78; error bars ±1 SD (n = 30 paired runs); values printed above/below caps.",
            size=21, color=INK_SOFT, anchor="la")

    # (b) Pareto scatter with direct labels and an in-panel bubble-size key.
    cv.panel_tag(1185, 44, "(b)", "Coverage–travel Pareto (held-out stress)")
    meths = [m for m in ORDER10 if rd37.filter_rows(method=m, regime="stress")]
    tr_means = [_mean_sd(rd37, m, "joint_travel_rad", "stress")[0] for m in meths]
    ef_means = [_mean_sd(rd37, m, "effective_coverage", "stress")[0] for m in meths]
    ax2 = Axes(cv, (1470, 240, 2290, 860), (0.0, 19.5), (0.14, 0.44),
               xlabel="Joint travel (rad, open path)", ylabel="Effective coverage (stress)",
               xticks=[0, 5, 10, 15], yticks=[0.15, 0.20, 0.25, 0.30, 0.35, 0.40], yfmt="{:.2f}", xfmt="{:.0f}",
               tick_size=24, label_size=29, xlabel_offset=66, ylabel_offset=116)

    def _radius(gum: float) -> float:
        return 8.0 + max(0.0, gum - 0.040) * 420.0

    short = {
        "mif_arm_frozen": "MIF-ARM (ours)", "nbv": "NBV", "visibility_cone": "Vis.-cone",
        "degeneracy_nbv": "Deg. NBV", "feature_fmq": "Feat. FMQ", "gain_frontier": "Gain front.",
        "normal_raster": "Raster", "gs_nbv": "3DGS-NBV", "yang_obs_fill": "Yang score (full)",
        "yang_degeneracy_nbv": "Yang orig.",
    }
    # label offset (dx, dy) in pixels relative to bubble centre and anchor code.
    lab_cfg = {
        "mif_arm_frozen": ((0, -1), (0, -10), "mb"),
        "nbv": ((-1, 0), (-8, -2), "rm"),
        "visibility_cone": ((1, 0), (8, 6), "lm"),
        "degeneracy_nbv": ((1, 0), (8, 0), "lm"),
        "feature_fmq": ((1, 0), (8, 12), "lm"),
        "gain_frontier": ((0, -1), (0, -8), "mb"),
        "normal_raster": ((-1, 0), (-8, 10), "rm"),
        "gs_nbv": ((1, 0), (8, 0), "lm"),
        "yang_obs_fill": ((-1, 0), (-8, 0), "rm"),
        "yang_degeneracy_nbv": ((-1, 0), (-8, 0), "rm"),
    }
    pts: Dict[str, Tuple[float, float, float]] = {}
    for m in meths:
        xv = _mean_sd(rd37, m, "joint_travel_rad", "stress")[0]
        yv = _mean_sd(rd37, m, "effective_coverage", "stress")[0]
        gum = _mean_sd(rd37, m, "gum_std_unc_mm", "stress")[0]
        col = COL_MAP.get(m, BLUE)
        r = _radius(gum)
        px, py = ax2.px(xv, yv)
        pts[m] = (px, py, r)
        cv.circle(px, py, r, fill=col, outline=WHITE, width=3)
    for m in meths:
        if m not in lab_cfg:
            continue
        px, py, r = pts[m]
        (_sx, _sy), (dx, dy), anc = lab_cfg[m]
        lx, ly = px + dx + (r if dx > 0 else (-r if dx < 0 else 0)) * (0), py + dy
        if anc[0] == "l":
            lx = px + r + abs(dx)
        elif anc[0] == "r":
            lx = px - r - abs(dx)
        if anc[1] == "b":
            ly = py - r - abs(dy)
        elif anc[1] == "t":
            ly = py + r + abs(dy)
        _tag(cv, lx, ly, short[m], size=21, anchor=anc, color=INK,
             bg=WHITE, bold=(m == "mif_arm_frozen"))

    # Bubble-size key (GUM u_c in mm) inside the empty upper-left corner.
    kx = 0.55
    ky = 0.428
    cv.text(ax2.x(0.45), ax2.y(0.433), "Bubble size = fused u_c (mm)", size=20, color=INK_SOFT, anchor="la")
    kx_px = ax2.x(0.75)
    for gval in (0.045, 0.055, 0.065):
        r = _radius(gval)
        cyp = ax2.y(0.408)
        cv.circle(kx_px, cyp, r, fill="#DCE6EC", outline=GREY, width=2)
        lab = f"{gval:.3f}"
        cv.text(kx_px + r + 6, cyp, lab, size=19, color=INK, anchor="lm")
        kx_px = kx_px + r + 6 + cv.text_width(lab, 19) + 16 + r
    cv.save(FIG / "fig_v2_6_closed_loop_pareto", dpi=600, pdf=True)


# ---------------------------------------------------------------------------
# Fig. 7: Ablation forest plot on HOLDOUT (R39)
# ---------------------------------------------------------------------------
def fig7_ablation() -> None:
    if not _round_exists(39):
        return
    rd = _load_rd(39)
    add_internal_indices(rd)
    reg = "stress"
    rows_full = rd.filter_rows(method="abl_full", regime=reg, budget=10)
    lbl_map = {
        "abl_no_manifold_inner": "w/o manifold inner refinement",
        "abl_task_only_field": "task-only field (no measurement modulation)",
        "abl_no_closed_loop": "w/o posterior feedback",
        "abl_no_gs_prior": "w/o Gaussian confidence prior",
        "abl_circle_fov_field": "circle FOV field + world basis",
        "abl_no_roll_opt": "w/o flange roll optimisation",
        "abl_no_div_diversity": "w/o D-optimal diversity (w_div = 0)",
        "abl_no_belief_nominal": "w/o posterior reflectance belief (model state)",
        "abl_obs_cov_instead": "observed-only residual instead of posterior",
        "abl_legacy_pool": "legacy normal-shell pool (490 mm)",
        "abl_no_self_seg_safety": "w/o self-collision & segment safety",
    }
    entries = []
    for key, nice in lbl_map.items():
        rows_m = rd.filter_rows(method=key, regime=reg, budget=10)
        if not rows_m:
            continue
        # Paired abl_full (A) vs ablated (B) with the manuscript's canonical seed 202701.
        bindex = {(r["part"], int(r["seed"])): r for r in rows_m}
        va, vb, pts = [], [], []
        for rf in rows_full:
            k = (rf["part"], int(rf["seed"]))
            if k not in bindex:
                continue
            va.append(float(rf["effective_coverage"]))
            vb.append(float(bindex[k]["effective_coverage"]))
            pts.append(rf["part"])
        if not va:
            continue
        st = paired_stats(va, vb, pts, higher_better=True, B=2000, rng_seed=202701)
        # Convert (full - ablation) to the manuscript convention (ablation - full).
        d = -float(st["mean_diff_a_minus_b"])
        ci = (-float(st["boot95_hi"]), -float(st["boot95_lo"]))
        entries.append((nice, d, ci))

    entries.sort(key=lambda e: e[1])
    W, H = 2320, 1320
    cv = Canvas(W, H, bg=WHITE, scale=2)
    cv.panel_tag(40, 40, "(a)", "Held-out module ablation (photometric stress)")
    cv.text(40, 108, "Paired Δ effective coverage (ablation − full MIF-ARM) on six unseen parts; 95% part-cluster bootstrap CI (2000 resamples, seed 202701).",
            size=25, color=INK_SOFT, anchor="la")
    # Legend row above the plot box.
    lx = 880
    ly = 170
    for col, txt in ((TEAL_DARK, "CI < 0: module contributes"), ("#9FB3BF", "CI includes 0: unresolved"), (CORAL, "Δ > 0: removal improves")):
        cv.box(lx, ly - 14, lx + 34, ly + 14, fill=col, outline=None)
        cv.text(lx + 46, ly, txt, size=23, color=INK, anchor="lm")
        lx += cv.text_width(txt, 23) + 100
    box = (860, 230, 2200, H - 110)
    lo_all = min(min(e[2][0], e[1]) for e in entries)
    hi_all = max(max(e[2][1], e[1]) for e in entries)
    span_all = max(hi_all - lo_all, 0.02)
    M = max(abs(lo_all), abs(hi_all)) + 0.24 * span_all
    xfmt7 = "{:.3f}" if M < 0.05 else "{:.2f}"
    ax = Axes(cv, box, (-M, M), (-0.6, len(entries) - 0.4), xlabel="Δ Effective coverage (ablation − full)",
              xticks=np.linspace(-0.8 * M, 0.8 * M, 5), xfmt=xfmt7, tick_size=26, label_size=30,
              yticks=[], xlabel_offset=62)
    x0px = ax.x(0.0)
    cv.line([(x0px, box[1]), (x0px, box[3])], color=INK, width=3, dash=(8, 6))
    for i, (name, d, ci) in enumerate(entries):
        py = ax.y(i)
        cv.line([(box[0], py), (box[2], py)], color="#EEF2F6", width=2)
        cv.text(box[0] - 24, py, name, size=27, color=INK, anchor="rm")
        sig_neg = ci[1] < 0
        sig_pos = ci[0] > 0
        col = TEAL_DARK if sig_neg else (CORAL if (sig_pos or d > 0.002) else "#9FB3BF")
        bx_l, bx_r = sorted((ax.x(d), x0px))
        cv.box(bx_l, py - 19, max(bx_l + 2, bx_r), py + 19, fill=col, outline=None)
        lo_px, hi_px = ax.x(ci[0]), ax.x(ci[1])
        cv.line([(lo_px, py), (hi_px, py)], color=INK, width=3)
        cv.line([(lo_px, py - 11), (lo_px, py + 11)], color=INK, width=3)
        cv.line([(hi_px, py - 11), (hi_px, py + 11)], color=INK, width=3)
        lab_txt = f"{d:+.4f}"
        if d >= 0:
            cv.text(hi_px + 24, py, lab_txt, size=23, bold=True, color=INK, anchor="lm")
        else:
            cv.text(lo_px - 24, py, lab_txt, size=23, bold=True, color=INK, anchor="rm")
    cv.save(FIG / "fig_v2_7_ablation", dpi=600, pdf=True)


# ---------------------------------------------------------------------------
# Fig. 8: Cross-arm transfer (R38) and budget curves (R40)
# ---------------------------------------------------------------------------
def fig8_crossarm_budget() -> None:
    has38, has40 = _round_exists(38), _round_exists(40)
    if not (has38 or has40):
        return
    W, H = 2400, 1120
    cv = Canvas(W, H, bg=WHITE, scale=2)
    if has38:
        rd = _load_rd(38)
        cv.panel_tag(40, 44, "(a)", "Cross-arm transfer (spatial, reach-verified placement)")
        meths = [m for m in ("mif_arm_frozen", "nbv", "visibility_cone", "degeneracy_nbv", "yang_obs_fill")
                 if rd.filter_rows(method=m)]
        lbl_map8 = {"mif_arm_frozen": "MIF-ARM\n(ours)", "nbv": "Greedy\nNBV", "visibility_cone": "Vis.\ncone",
                    "degeneracy_nbv": "Deg.\nNBV", "yang_obs_fill": "Yang\nscore"}
        series = []
        for arm_k, col in (("i10", TEAL), ("i7", BLUE), ("i5", ORANGE)):
            vals = [_mean_sd(rd, m, "effective_coverage", "spatial", arm=arm_k)[0] for m in meths]
            series.append((arm_k, vals, col, None))
        grouped_bars(cv, (175, 230, 1140, 870), [lbl_map8.get(m, m) for m in meths], series,
                     (0.0, 0.70), ylabel="Effective coverage", yticks=[0, 0.2, 0.4, 0.6],
                     bar_labels=True, label_fmt="{:.3f}", label_size=19, tick_size=26, label_tick_size=28,
                     ylabel_offset=110,
                     legend_items=[("AUBO i10", TEAL, "bar"), ("AUBO i7", BLUE, "bar"), ("AUBO i5", ORANGE, "bar")],
                     legend_pos=(200, 160), legend_ncol=3, legend_col_w=250, legend_size=25)
        cv.text(175, 982, "Bars: mean effective coverage over 60 runs per arm (12 parts × 5 seeds).",
                size=21, color=INK_SOFT, anchor="la")
    if has40:
        rd = _load_rd(40)
        cv.panel_tag(1190, 44, "(b)", "Coverage vs view budget K (held-out stress)")
        meths = [m for m in ("mif_arm_frozen", "nbv", "visibility_cone", "yang_obs_fill", "yang_degeneracy_nbv")
                 if rd.filter_rows(method=m, regime="stress")]
        budgets = sorted({int(r["budget_views"]) for r in rd.rows})
        vals_all = {m: [_mean_sd(rd, m, "effective_coverage", "stress", budget=b)[0] for b in budgets] for m in meths}
        ymax_b = max(max(v) for v in vals_all.values())
        ymin_b = min(min(v) for v in vals_all.values())
        top_b = 0.45 if ymax_b <= 0.44 else 0.50
        bot_b = 0.15 if ymin_b >= 0.16 else 0.10
        ax = Axes(cv, (1400, 230, 2280, 830), (min(budgets) - 0.5, max(budgets) + 0.5), (bot_b, top_b),
                  xlabel="View budget K", ylabel="Effective coverage (stress)",
                  xticks=budgets, yticks=[bot_b + 0.05 * i for i in range(int(round((top_b - bot_b) / 0.05)) + 1)],
                  yfmt="{:.2f}", xfmt="{:.0f}", tick_size=25, label_size=29, xlabel_offset=62, ylabel_offset=112)
        leg = []
        for m in meths:
            col = COL_MAP.get(m, BLUE)
            is_mif = (m == "mif_arm_frozen")
            ax.plot(budgets, vals_all[m], color=col, width=6 if is_mif else 4,
                    marker="s" if is_mif else "o", msize=11 if is_mif else 8)
            leg.append((LEG_SHORT.get(m, m), col, "line_s" if is_mif else "line"))
        cv.legend(1405, 940, leg, size=23, ncol=2, col_w=440, row_h=42)
        cv.text(1400, 1062, "Vertical axis truncated to 0.15–0.45; curves: mean effective coverage (n = 18 runs per point).",
                size=21, color=INK_SOFT, anchor="la")
    cv.save(FIG / "fig_v2_8_crossarm_budget", dpi=600, pdf=True)


# ---------------------------------------------------------------------------
# Graphical abstract
# ---------------------------------------------------------------------------
def graphical_abstract() -> None:
    W, H = 2400, 1100
    cv = Canvas(W, H, bg=WHITE, scale=2)
    cv.box(20, 20, W - 20, H - 20, fill=PANEL_BG, outline=BORDER, width=3, radius=20)
    cv.text(W / 2, 64, "Measurement-aware information field and robot-manifold planning for structured-light metrology",
            size=34, bold=True, color=INK, anchor="ma")

    blocks = [
        (70, 165, 760, 840, BLUE_LIGHT, BLUE, "1. Measurement information field", [
            "Smooth rectangular FOV, incidence & DOF",
            "6-DoF flange orientation R_cam(q)",
            "Continuous on the kinematic manifold",
            "Weighted by spatial reflectance prior",
            "and uncovered-feature relevance",
        ]),
        (855, 165, 1545, 840, TEAL_LIGHT, TEAL_DARK, "2. Joint outer–inner planning", [
            "Multi-standoff collision-verified pool",
            "Marginal residual / posterior gain",
            "+ precision + D-optimal direction",
            "Trust-region grad-log-J refinement",
            "Collision & segment-safety gating",
        ]),
        (1640, 165, 2330, 840, ORANGE_LIGHT, ORANGE_DARK, "3. Optional posterior feedback", [
            "Bernoulli survival posterior p(ρ | obs)",
            "Optional re-visiting of dark patches",
            "Held-out ablation: benefit unresolved",
            "Coverage, common-mask RMSE, fused u_c",
            "Decision driven by coverage and travel",
        ]),
    ]
    for x0, y0, x1, y1, fc, ec, title, lines in blocks:
        cv.box(x0, y0, x1, y1, fill=fc, outline=ec, width=4, radius=20)
        cv.box(x0, y0, x1, y0 + 78, fill=ec, outline=ec, radius=18)
        cv.text((x0 + x1) / 2, y0 + 39, title, size=29, bold=True, color=WHITE, anchor="mm")
        for i, ln in enumerate(lines):
            cv.text(x0 + 24, y0 + 140 + i * 108, ln, size=27, color=INK, anchor="la")
    cv.arrow(768, 505, 848, 505, color=TEAL_DARK, width=8, head=28)
    cv.arrow(1552, 505, 1632, 505, color=TEAL_DARK, width=8, head=28)

    # Bottom outcome strip with real hold-out numbers.
    if _round_exists(37):
        rd = _load_rd(37)
        m_v, m_s = _mean_sd(rd, "mif_arm_frozen", "effective_coverage", "stress")
        y_v, _ = _mean_sd(rd, "yang_obs_fill", "effective_coverage", "stress")
        nb_v, _ = _mean_sd(rd, "nbv", "effective_coverage", "stress")
        mt_v, _ = _mean_sd(rd, "mif_arm_frozen", "joint_travel_rad", "stress")
        yt_v, _ = _mean_sd(rd, "yang_obs_fill", "joint_travel_rad", "stress")
        cv.box(70, 885, 2330, 1045, fill=TEAL_DARK, outline=TEAL_DARK, radius=16)
        msg1 = (f"Held-out photometric stress (6 unseen parts, K = 10): effective coverage {m_v:.3f} for MIF-ARM "
                f"vs {nb_v:.3f} (Greedy NBV) and {y_v:.3f} (Yang score, full budget)")
        msg2 = (f"Open-path joint travel: {mt_v:.1f} rad for MIF-ARM vs {yt_v:.1f} rad for the full-budget Yang score "
                f"({100.0 * (1.0 - mt_v / max(yt_v, 1e-9)):.0f}% shorter)")
        cv.text(W / 2, 924, msg1, size=27, bold=True, color=WHITE, anchor="mm")
        cv.text(W / 2, 990, msg2, size=27, bold=True, color=WHITE, anchor="mm")
    else:
        cv.box(70, 885, 2330, 1045, fill=TEAL_DARK, outline=TEAL_DARK, radius=16)
        cv.text(W / 2, 965, "Strict held-out evaluation • 9 fair execution-verified baselines • 3 photometric regimes",
                size=29, bold=True, color=WHITE, anchor="mm")
    cv.save(FIG / "graphical_abstract_v2", dpi=600, pdf=True)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("fig1_motivation", fig1_motivation),
        ("fig2_framework", fig2_framework),
        ("fig3_fov_physics", fig3_fov_physics),
        ("fig4_main_benchmark", fig4_main_benchmark),
        ("fig5_qualitative_3d", fig5_qualitative_3d),
        ("fig6_closed_loop_pareto", fig6_closed_loop_pareto),
        ("fig7_ablation", fig7_ablation),
        ("fig8_crossarm_budget", fig8_crossarm_budget),
        ("graphical_abstract", graphical_abstract),
    ]
    failures = []
    for name, fn in jobs:
        try:
            fn()
            print(f"figure step OK: {name}", flush=True)
        except Exception as e:
            failures.append(name)
            import traceback
            print(f"figure step FAILED {name}: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
    if failures:
        raise SystemExit(f"Figure generation failed for: {failures}")


if __name__ == "__main__":
    main()
