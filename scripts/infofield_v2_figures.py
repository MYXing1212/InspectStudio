#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Publication figures for the Round-2 MIF-ARM manuscript (OLT target).

Uses the project's pure-Python/Pillow supersampled vector-style renderer
(`infofield_paper_render.py`) -> zero new dependencies, dual PNG (600 dpi) + PDF.
Every quantitative panel reads Round-2 round JSON/NPZ files through
`analyze_infofield_v2_rounds.analyze_round` so figure values match the text.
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
    Axes, Canvas, draw_colorbar, heatmap_panel, render_cell_3d, mix,
)
from analyze_infofield_v2_rounds import (  # noqa: E402
    RoundData, add_internal_indices, paired_stats, common_mask_rmse_compare, analyze_round,
)

DATA = ROOT / "paper" / "infofield_mif_arm" / "data"
FIG = ROOT / "paper" / "infofield_mif_arm" / "figures"

# Canonical method ordering and display styles.
ORDER10 = [
    "mif_arm_frozen", "nbv", "visibility_cone", "degeneracy_nbv", "feature_fmq",
    "gain_frontier", "normal_raster", "gs_nbv", "yang_obs_fill", "yang_degeneracy_nbv",
]
SHORT_LBL = {
    "mif_arm_frozen": "MIF-ARM", "mif_v2_ref": "MIF-ARM\n(ref)", "mif_arm": "MIF-ARM",
    "nbv": "NBV", "visibility_cone": "Vis-\ncone", "degeneracy_nbv": "Deg.\nNBV",
    "feature_fmq": "Feat.\nFMQ", "gain_frontier": "Gain\nfront.", "normal_raster": "Raster",
    "gs_nbv": "GS-\nNBV", "yang_obs_fill": "Yang\nfill", "yang_degeneracy_nbv": "Yang\norig.",
}
COL_MAP = {
    "mif_arm_frozen": TEAL, "mif_v2_ref": TEAL, "mif_arm": TEAL,
    "nbv": BLUE, "visibility_cone": ORANGE, "degeneracy_nbv": PURPLE,
    "feature_fmq": CORAL, "gain_frontier": "#4F81BD", "normal_raster": "#7F7F7F",
    "gs_nbv": "#8FAF5A", "yang_obs_fill": "#A63A3A", "yang_degeneracy_nbv": ORANGE_DARK,
}
FULL_LBL = {
    "mif_arm_frozen": "MIF-ARM (proposed)", "nbv": "Greedy NBV", "visibility_cone": "Visibility-cone cover",
    "degeneracy_nbv": "Degeneracy NBV (orig.)", "feature_fmq": "Feature FMQ", "gain_frontier": "Gain frontier",
    "normal_raster": "Normal raster", "gs_nbv": "3DGS-splat NBV", "yang_obs_fill": "Yang view score (full budget)",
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


def grouped_bars(cv: Canvas, box: Tuple[float, float, float, float], cat_labels: Sequence[str],
                 series: Sequence[Tuple[str, Sequence[float], str, Optional[Sequence[float]]]],
                 ylim: Tuple[float, float], *, ylabel: str = "", yticks: Sequence[float],
                 yfmt: str = "{:.2f}", bar_labels: bool = False, label_fmt: str = "{:.3f}",
                 label_size: int = 23, tick_size: int = 30, label_tick_size: int = 34,
                 ylabel_offset: float = 108, xlabel_offset: float = 72,
                 legend_items: Sequence[Tuple[str, str, str]] = (), legend_pos: Optional[Tuple[float, float]] = None,
                 legend_ncol: int = 2, legend_col_w: float = 360, legend_size: int = 28,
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
                    cv.line([(cxm - 6, yy), (cxm + 6, yy)], color=INK, width=2)
            if bar_labels:
                ev = float(errs[gi]) if (errs is not None and errs[gi] is not None and math.isfinite(float(errs[gi]))) else 0.0
                y_lab = ax.y(min(ylim[1], v + ev + 0.015 * (ylim[1] - ylim[0])))
                cv.text((bx0 + bx1) / 2, max(box[1] + 2, y_lab), label_fmt.format(v), size=label_size, color=INK, anchor="mb")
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
    W, H = 2300, 1060
    cv = Canvas(W, H, bg=WHITE, scale=2)
    boxes = panel_grid_boxes(W, H, 2, 1, left=170, top=170, right_pad=80, bottom_pad=200, gap_x=240)

    # (a) Stopping-goal mismatch from R29 on stress/spatial: orig. early-stop vs budget fill vs MIF.
    cv.panel_tag(40, 36, "(a)", "Registration early-stop vs metrology budget on DEV (spatial)")
    m_bars = ["yang_degeneracy_nbv", "yang_obs_fill", "mif_v2_ref"]
    lbls = ["Yang orig.\n(degeneracy stop)", "Yang view score\n(full budget)", "MIF-ARM v2\n(closed loop)"]
    eff_v = [_mean_sd(rd25, m, "effective_coverage", "spatial")[0] for m in m_bars]
    eff_e = [_mean_sd(rd25, m, "effective_coverage", "spatial")[1] for m in m_bars]
    vw_v = [_mean_sd(rd25, m, "view_count", "spatial")[0] for m in m_bars]
    ax = grouped_bars(cv, boxes[0], lbls, [("Effective coverage", eff_v, TEAL, eff_e)],
                      (0.0, 0.80), ylabel="Effective coverage", yticks=[0, 0.2, 0.4, 0.6, 0.8],
                      bar_labels=True, label_fmt="{:.3f}", label_size=28, legend_items=[], legend_pos=None)
    # Secondary annotation of executed view count inside bars.
    for i, (v, nv) in enumerate(zip(eff_v, vw_v)):
        cx = ax.x(i)
        cv.text(cx, ax.y(0.03), f"{nv:.1f} views\nmean", size=28, bold=True, color=WHITE, anchor="mb", align="center")

    # (b) Metric audit from R28: naive surviving-only RMSE vs GUM u_c (DEV stress).
    cv.panel_tag(1180, 36, "(b)", "Surviving-only RMSE vs GUM standard uncertainty (stress)")
    m_list = ["normal_raster", "visibility_cone", "nbv", "yang_obs_fill", "mif_v2_ref"]
    m_lbls = ["Raster", "Vis-cone", "NBV", "Yang\nfill", "MIF-ARM\nv2"]
    rm_v = [_mean_sd(rd28, m, "accuracy_rmse_mm", "stress")[0] for m in m_list]
    rm_e = [_mean_sd(rd28, m, "accuracy_rmse_mm", "stress")[1] for m in m_list]
    gum_v = [_mean_sd(rd28, m, "gum_std_unc_mm", "stress")[0] for m in m_list]
    gum_e = [_mean_sd(rd28, m, "gum_std_unc_mm", "stress")[1] for m in m_list]
    grouped_bars(cv, boxes[1], m_lbls,
                 [("Surviving-only RMSE", rm_v, "#B9C4CC", rm_e), ("GUM $u_c$", gum_v, BLUE, gum_e)],
                 (0.0, max(rm_v + gum_v) * 1.28), ylabel="Error / uncertainty (mm)",
                 yticks=np.linspace(0, round(max(rm_v + gum_v) * 1.2, 2), 5), yfmt="{:.3f}",
                 bar_labels=False, legend_items=[("Surviving-only RMSE", "#B9C4CC", "bar"), ("GUM u_c (inverse var.)", BLUE, "bar")],
                 legend_pos=(boxes[1][0] + 40, 196), legend_ncol=2, legend_col_w=400, legend_size=24)

    cv.save(FIG / "fig_v2_1_motivation", dpi=600, pdf=True)


# ---------------------------------------------------------------------------
# Fig. 2: Framework overview (vector diagram)
# ---------------------------------------------------------------------------
def fig2_framework() -> None:
    W, H = 2400, 1360
    cv = Canvas(W, H, bg=WHITE, scale=2)
    cv.text(W / 2, 52, "MIF-ARM v2: measurement-aware information field on the robot manifold with Bayesian metrology feedback",
            size=36, bold=True, color=INK, anchor="ma")

    # Stage cards.
    cards = [
        (50, 150, 740, 1230, BLUE_LIGHT, BLUE, "I. Physical sensing & pose model", [
            "Sensor model (shared kernel):",
            "• Exact rectangular FOV (38.26° × 21.94°)",
            "• Incidence ≤ 45°, DOF 350–650 mm",
            "• Logistic survival p_surv(I, θ)",
            "6-DoF flange pose & camera basis:",
            "• R_cam from flange FK (true roll)",
            "• Roll offsets searched on manifold",
            "Executable manifold constraints:",
            "• URDF joint limits + σ_min singularity",
            "• Workpiece, table & capsule self-coll.",
            "• 11-point segment interpolation check",
        ]),
        (855, 150, 1545, 1230, TEAL_LIGHT, TEAL_DARK, "II. Cut B: field × manifold planning", [
            "Multi-standoff verified pool (K ≈ 220):",
            "• Diverse baselines & close-up standoffs",
            "• Pre-verified 6-DoF IK q + roll optima",
            "Outer sequence score (closed loop):",
            "  S = w_cov·gain_eff + w_info·info_norm",
            "      + w_div·Δlog det(M_dir) − λ_move·C",
            "  • gain_eff: residual/posterior coverage",
            "    weighted by measurement precision",
            "  • D-optimal viewing-direction moment",
            "Manifold inner loop (trust region):",
            "• grad log J steps on kinematic",
            "  manifold (small trust-region radius)",
            "• Fixed-basis checkpoints re-ranked on",
            "  exact outer score (monotone best)",
        ]),
        (1660, 150, 2350, 1230, ORANGE_LIGHT, ORANGE_DARK, "III. Cut C: active loop & metrology", [
            "Simulated physical acquisition:",
            "• True local albedo ρ(x) (unknown to prior)",
            "• Spatial dark patches & logistic dropout",
            "• Noise σ(x, θ) + bias b(θ) in point cloud",
            "Bayesian reflectance belief:",
            "• Grid posterior p(ρ_i | survivals)",
            "  updated by Bernoulli likelihood",
            "• measured_once residual set drives",
            "  targeted re-visiting of dark patches",
            "Independent metrology (held-out probes):",
            "• Coverage & ceiling-normalised eff/gc",
            "• Feature coverage & feature RMSE",
            "• Pairwise common-mask RMSE",
            "• GUM inverse-variance u_c (unbiased",
            "  by view dropping)",
        ]),
    ]
    for x0, y0, x1, y1, fillc, edgec, title, lines in cards:
        cv.box(x0, y0, x1, y1, fill=fillc, outline=edgec, width=4, radius=22)
        cv.box(x0, y0, x1, y0 + 76, fill=edgec, outline=edgec, radius=20)
        cv.text((x0 + x1) / 2, y0 + 38, title, size=32, bold=True, color=WHITE, anchor="mm")
        yy = y0 + 112
        for ln in lines:
            is_sub = ln.endswith(":") and not ln.startswith(" ")
            cv.text(x0 + 28, yy, ln, size=26, bold=is_sub, color=INK if is_sub else INK_SOFT, anchor="la")
            yy += 50 if is_sub else 46

    # Arrows between stages and feedback loop.
    cv.arrow(748, 660, 848, 660, color=TEAL_DARK, width=8, head=28)
    cv.arrow(1552, 660, 1652, 660, color=TEAL_DARK, width=8, head=28)
    # Closed-loop feedback from III bottom back to II bottom.
    cv.poly_arrow([(2005, 1234), (2005, 1290), (1200, 1290), (1200, 1234)], color=CORAL, width=7, head=26)
    cv.text(1602, 1304, "Observed survival & Bernoulli posterior update feedback (closed loop)",
            size=28, bold=True, color=CORAL, anchor="ma")

    cv.save(FIG / "fig_v2_2_framework", dpi=600, pdf=True)


# ---------------------------------------------------------------------------
# Fig. 3: Rectangular FOV field & physical consistency (R22 + analytic gate)
# ---------------------------------------------------------------------------
def fig3_fov_physics() -> None:
    W, H = 2400, 1120
    cv = Canvas(W, H, bg=WHITE, scale=2)
    # Left two panels: angular FOV gate response for circle vs rect (2D grid over off-axis slopes).
    hw_x = math.tan(math.radians(38.26 * 0.5))
    hw_y = math.tan(math.radians(21.94 * 0.5))
    n = 160
    xs = np.linspace(-0.50, 0.50, n)
    ys = np.linspace(-0.30, 0.30, n)
    gx_x = np.zeros((n, n))
    gx_y = np.zeros((n, n))
    # Exact MeasFieldParams defaults: circle uses c_ax = cos(radial angle) vs cos(10.97 deg), k_fov=150;
    # rect uses atan(slope) angles, k_fov_ang=90, eps_a=0.01.
    half_ang_h = math.radians(10.97)
    fov_cos = math.cos(half_ang_h)
    sig = lambda z: 1.0 / (1.0 + math.exp(-z))
    for i, ay in enumerate(ys):  # row index from bottom (positive ay upward)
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

    b1 = (160, 230, 700, 760)
    b2 = (950, 230, 1490, 760)
    cv.panel_tag(30, 36, "(a)", "Inscribed-circle FOV model (legacy)")
    cv.panel_tag(820, 36, "(b)", "Exact tangent-rectangle FOV (v2)")
    heatmap_panel(cv, b1, gx_x, vmin=0.0, vmax=1.0, cmap_kind="teal")
    heatmap_panel(cv, b2, gx_y, vmin=0.0, vmax=1.0, cmap_kind="teal")
    draw_colorbar(cv, (735, 230, 770, 760), 0.0, 1.0, cmap_kind="teal", ticks=[0, 0.25, 0.5, 0.75, 1.0], label="s_fov")
    draw_colorbar(cv, (1525, 230, 1560, 760), 0.0, 1.0, cmap_kind="teal", ticks=[0, 0.25, 0.5, 0.75, 1.0], label="s_fov")

    def to_px(bx, axv, ayv):
        x0, y0, x1, y1 = bx
        return x0 + (axv - (-0.50)) / 1.0 * (x1 - x0), y1 - (ayv - (-0.30)) / 0.6 * (y1 - y0)

    # True horizontal and vertical FOV boundary rectangles.
    for bx in (b1, b2):
        corners = [to_px(bx, -hw_x, -hw_y), to_px(bx, hw_x, -hw_y), to_px(bx, hw_x, hw_y), to_px(bx, -hw_x, hw_y), to_px(bx, -hw_x, -hw_y)]
        cv.line(corners, color=CORAL, width=4, dash=(10, 7))
        # Inscribed circle reference.
        th = np.linspace(0, 2 * math.pi, 120)
        r_in = math.tan(math.radians(10.97))
        circ = [to_px(bx, r_in * math.cos(t), r_in * math.sin(t)) for t in th]
        cv.line(circ, color=BLUE_DARK, width=3, dash=(6, 6))
    cv.text(430, 806, "Half-FOV: 19.13° (horizontal)", size=25, bold=True, color=CORAL, anchor="ma")
    cv.text(1220, 806, "Coral dashed = FOV rect (19.13° × 10.97°)", size=25, bold=True, color=CORAL, anchor="ma")
    # X axis labels on panels.
    for bx in (b1, b2):
        x0, y0, x1, y1 = bx
        cv.text((x0 + x1) / 2, y1 + 132, "Tangent slope u_x = tan(θ_x)", size=26, bold=True, color=INK, anchor="ma")
        for tv, frac in (("-0.4", 0.1), ("0", 0.5), ("0.4", 0.9)):
            cv.text(x0 + frac * (x1 - x0), y1 + 10, tv, size=24, color=INK, anchor="ma")

    # Right panel: R22 physical upgrade cumulative bars (if available).
    if _round_exists(22):
        rd22 = _load_rd(22)
        m_order = ["phys_legacy", "phys_fov_rect", "phys_plus_flange_basis", "phys_plus_rcam", "phys_plus_roll", "phys_plus_safety", "phys_full_v2ref"]
        lbls = ["Leg", "+Rect", "+Flng", "+Rcam", "+Roll", "+Safe", "Full"]
        eff = [_mean_sd(rd22, m, "effective_coverage", "spatial")[0] for m in m_order]
        feat = [_mean_sd(rd22, m, "feature_effective_coverage", "spatial")[0] for m in m_order]
        cv.panel_tag(1660, 36, "(c)", "Physical upgrades (spatial)")
        grouped_bars(cv, (1770, 230, 2330, 760), lbls,
                     [("Effective", eff, TEAL, None), ("Feature", feat, BLUE, None)],
                     (0.0, 0.72), ylabel="Coverage", yticks=[0, 0.2, 0.4, 0.6], label_size=21, tick_size=25,
                     label_tick_size=28, x_tick_angle=-32, xlabel_offset=125,
                     legend_items=[("Effective", TEAL, "bar"), ("Feature", BLUE, "bar")],
                     legend_pos=(1775, 960), legend_ncol=2, legend_col_w=230, legend_size=26)
        cv.text(1770, 1030, "Full = v2 reference (multi-shell pool)", size=23, color=INK_SOFT, anchor="la")
    else:
        cv.text(1920, 450, "(c) R22 running", size=28, color=GREY)

    cv.save(FIG / "fig_v2_3_fov_physics", dpi=600, pdf=True)


# ---------------------------------------------------------------------------
# Fig. 4: Held-out main benchmark (R37), 3x2 panel grid on spatial (and stress table)
# ---------------------------------------------------------------------------
def fig4_main_benchmark() -> None:
    if not _round_exists(37):
        return
    rd = _load_rd(37)
    reg = "spatial" if "spatial" in rd.meta.get("title", "") or True else "spatial"
    meths = [m for m in ORDER10 if rd.filter_rows(method=m)]
    lbls4 = {"mif_arm_frozen": "Ours", "nbv": "NBV", "visibility_cone": "Vis.\ncone", "degeneracy_nbv": "Deg.",
             "feature_fmq": "FMQ", "gain_frontier": "Gain", "normal_raster": "Rast.", "gs_nbv": "GS",
             "yang_obs_fill": "Yang\nfill", "yang_degeneracy_nbv": "Yang\norig."}
    lbls_old = None
    lbls = [lbls4.get(m, m) for m in meths]
    W, H = 2360, 2140
    cv = Canvas(W, H, bg=WHITE, scale=2)
    boxes = panel_grid_boxes(W, H, 3, 2, left=175, top=180, right_pad=70, bottom_pad=210, gap_x=185, gap_y=215)

    def _auto_top(met: str) -> Tuple[float, List[float]]:
        mx = max((_mean_sd(rd, m, met, reg)[0] + _mean_sd(rd, m, met, reg)[1]) for m in meths) * 1.22
        yt = [float(v) for v in np.linspace(0, mx / 1.22, 5)]
        return float(mx), yt

    t_eff = _auto_top("effective_coverage")
    t_gc = _auto_top("eff_over_geom_ceiling")
    t_feat = _auto_top("feature_effective_coverage")
    t_rm = _auto_top("accuracy_rmse_mm")
    t_gum = _auto_top("gum_std_unc_mm")
    t_tr = _auto_top("joint_travel_rad")
    specs = [
        ("(a)", "Effective coverage", "effective_coverage", "Effective coverage", (0, max(0.80, t_eff[0])), [0, 0.2, 0.4, 0.6, 0.8], "{:.2f}"),
        ("(b)", "Ceiling-norm. eff.", "eff_over_geom_ceiling", "eff / geom. ceiling", (0, max(1.05, t_gc[0])), [0, 0.25, 0.5, 0.75, 1.0], "{:.2f}"),
        ("(c)", "Feature eff. coverage", "feature_effective_coverage", "Feature eff. cov.", (0, max(0.80, t_feat[0])), [0, 0.2, 0.4, 0.6, 0.8], "{:.2f}"),
        ("(d)", "Surviving RMSE", "accuracy_rmse_mm", "RMSE (mm)", (0, t_rm[0]), np.round(t_rm[1], 3).tolist(), "{:.3f}"),
        ("(e)", "GUM u_c uncertainty", "gum_std_unc_mm", "GUM u_c (mm)", (0, t_gum[0]), np.round(t_gum[1], 3).tolist(), "{:.3f}"),
        ("(f)", "Joint travel (open)", "joint_travel_rad", "Joint travel (rad)", (0, t_tr[0]), [0, 5, 10, 15, 20, 25, 30][:5] if t_tr[0] > 24 else [0, 5, 10, 15, 20], "{:.0f}"),
    ]
    for idx, (tag, title, met, yl, ylim, yt, yfmt) in enumerate(specs):
        bx = boxes[idx]
        cv.panel_tag(max(20, bx[0] - 40), bx[1] - 105, tag, title)
        vals, errs = [], []
        for m in meths:
            v, e = _mean_sd(rd, m, met, reg)
            vals.append(v)
            errs.append(e)
        cols = [COL_MAP.get(m, BLUE) for m in meths]
        ax = Axes(cv, bx, (-0.55, len(lbls) - 0.45), ylim, xlabel="", ylabel=yl,
                  xticks=list(range(len(lbls))), yticks=yt, xticklabels=lbls, yfmt=yfmt,
                  tick_size=20, label_size=28, ylabel_offset=112)
        slot_w = (bx[2] - bx[0]) / len(lbls)
        bw = slot_w * 0.70
        for gi, (v, e, col) in enumerate(zip(vals, errs, cols)):
            if not math.isfinite(v):
                continue
            cxp = ax.x(gi)
            ytop = ax.y(max(ylim[0], min(ylim[1], v)))
            ybot = ax.y(ylim[0])
            cv.box(cxp - bw / 2, ytop, cxp + bw / 2, ybot, fill=col, outline=WHITE, width=2)
            if math.isfinite(e):
                ax.errorbar(gi, v, e, color=INK, width=2, cap=8)
            # Numeric values are tabulated in the manuscript; omit per-bar text to avoid clutter across 10 methods.

    cv.text(W / 2, H - 46, "Strictly held-out workpieces (n = 6, never tuned), 5 draw seeds, budget K = 10, self-collision & 11-point segment safety enforced on all methods",
            size=28, color=INK_SOFT, anchor="mb")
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
    mlbls = ["MIF-ARM (proposed)", "Greedy NBV (fair)", "Yang fill (budget)", "Yang orig. (stop)"]

    cell_w, cell_h = 530, 470
    W = 150 + 4 * (cell_w + 30)
    H = 190 + len(meta) * (cell_h + 110) + 110
    cv = Canvas(W, H, bg=WHITE, scale=2)
    arm_cache = {}
    part_title = {"shock_tower": "Holdout: shock tower (scaled 3.2×)", "car_door": "Holdout: inner car-door panel",
                  "flange": "DEV reference: thin flange"}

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
            # Three-class face colouring: measured teal; unmeasured dark-albedo coral; unmeasured bright pale sand.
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
            # Border & header & metric strip.
            cv.box(bx[0], bx[1], bx[2], bx[3], fill=None, outline=BORDER, width=3, radius=10)
            if ri == 0:
                cv.text((bx[0] + bx[2]) / 2, bx[1] - 16, mlbls[ci], size=30, bold=True, color=TEAL_DARK if ci == 0 else INK, anchor="mb")
            met = mrec["metrics"]
            # Background strip behind metric text for contrast.
            cv.box(bx[0] + 6, bx[3] - 40, bx[0] + 392, bx[3] - 4, fill=INK, outline=None, radius=6)
            cv.text(bx[0] + 14, bx[3] - 10, f"eff={met['eff']:.3f}  views={met['views']}  trav={met['trav']:.1f} rad",
                    size=23, bold=True, color=WHITE, anchor="lb")

        cv.text(40, y_row + 8, part_title.get(sc["part"], sc["part"]), size=30, bold=True, color=INK, anchor="la")

    # Legend strip at bottom.
    ly = H - 72
    cv.box(90, ly - 16, 126, ly + 16, fill="#1CA0A2", outline=None)
    cv.text(138, ly, "Measured (≥1 surviving obs.)", size=25, color=INK, anchor="lm")
    cv.box(540, ly - 16, 576, ly + 16, fill="#D64A42", outline=None)
    cv.text(588, ly, "Unmeasured dark patch", size=25, color=INK, anchor="lm")
    cv.box(940, ly - 16, 976, ly + 16, fill="#E8DED2", outline=GREY_MID, width=2)
    cv.text(988, ly, "Other unmeasured surface", size=25, color=INK, anchor="lm")
    cv.line([(1360, ly), (1406, ly)], color=ORANGE, width=6)
    cv.text(1418, ly, "Orange line: view sequence; cones: view frusta", size=25, color=INK, anchor="lm")

    cv.save(FIG / "fig_v2_5_qualitative_3d", dpi=600, pdf=True)


# ---------------------------------------------------------------------------
# Fig. 6: Closed-loop belief under stress (R26/R37) + travel-coverage Pareto
# ---------------------------------------------------------------------------
def fig6_closed_loop_pareto() -> None:
    if not (_round_exists(26) and _round_exists(37)):
        return
    rd26 = _load_rd(26)
    rd37 = _load_rd(37)
    W, H = 2320, 1120
    cv = Canvas(W, H, bg=WHITE, scale=2)

    # (a) Closed-loop & belief variants under spatial and stress on DEV (R26).
    cv.panel_tag(40, 36, "(a)", "Closed-loop state & Bayesian belief on DEV (budget 10)")
    m_sel = ["cl_open_loop", "cl_model_nominal", "cl_obs_nominal", "belief_model_s025", "belief_post_s025"]
    lbls = ["Open loop\n(no belief)", "Model\nstate", "Observed\nstate", "Belief +\nmodel state", "Bayes post.\n(meas. state)"]
    sp_v = [_mean_sd(rd26, m, "effective_coverage", "spatial")[0] for m in m_sel]
    st_v = [_mean_sd(rd26, m, "effective_coverage", "stress")[0] for m in m_sel]
    st_e = [_mean_sd(rd26, m, "effective_coverage", "stress")[1] for m in m_sel]
    grouped_bars(cv, (180, 200, 1110, 880), lbls,
                 [("Spatial regime", sp_v, BLUE, None), ("Stress regime", st_v, ORANGE, st_e)],
                 (0.30, 0.72), ylabel="Effective coverage", yticks=[0.3, 0.4, 0.5, 0.6, 0.7], yfmt="{:.1f}",
                 bar_labels=True, label_fmt="{:.3f}", label_size=21, tick_size=27, label_tick_size=30,
                 legend_items=[("Spatial albedo regime", BLUE, "bar"), ("Photometric stress regime", ORANGE, "bar")],
                 legend_pos=(260, 90), legend_ncol=2, legend_col_w=430, legend_size=28)

    # (b) Pareto scatter on HOLDOUT stress (R37): x = joint travel, y = eff, bubble annotated by GUM.
    cv.panel_tag(1210, 36, "(b)", "Coverage–travel Pareto on held-out stress (R37)")
    meths = [m for m in ORDER10 if rd37.filter_rows(method=m, regime="stress")]
    tr_means = [_mean_sd(rd37, m, "joint_travel_rad", "stress")[0] for m in meths]
    ef_means = [_mean_sd(rd37, m, "effective_coverage", "stress")[0] for m in meths]
    xmax_t = max(22.0, max(tr_means) + 4.0)
    xmin_e, ymax_e = max(0.05, min(ef_means) - 0.06), max(max(ef_means) + 0.24, 0.84)
    xt_all = [t for t in (0, 5, 10, 15, 20, 25, 30) if t <= xmax_t - 1.0]
    _step = 0.1 if (ymax_e - xmin_e) > 0.5 else 0.05
    _t0 = math.ceil(xmin_e / _step - 1e-9) * _step
    yt_all = [round(_t0 + i * _step, 3) for i in range(8) if _t0 + i * _step <= xmin_e + 0.64 * (ymax_e - xmin_e)]
    ax = Axes(cv, (1400, 200, 2240, 880), (0.0, xmax_t),
              (xmin_e, ymax_e), xlabel="Joint travel (rad, open path)", ylabel="Effective coverage (stress)",
              xticks=xt_all, yticks=yt_all, yfmt="{:.2f}", xfmt="{:.0f}",
              tick_size=26, label_size=30, xlabel_offset=66, ylabel_offset=112)
    for m in meths:
        xv, xe = _mean_sd(rd37, m, "joint_travel_rad", "stress")
        yv, ye = _mean_sd(rd37, m, "effective_coverage", "stress")
        gum = _mean_sd(rd37, m, "gum_std_unc_mm", "stress")[0]
        col = COL_MAP.get(m, BLUE)
        r = 12 + max(0.0, (gum - 0.035)) * 480.0
        if m == "mif_arm_frozen":
            ax.errorbar(xv, yv, ye, color=TEAL_DARK, width=3, cap=10)
        px, py = ax.px(xv, yv)
        cv.circle(px, py, r, fill=col, outline=WHITE, width=3)
    # Single-line legend in the reserved upper band (above all bubbles).
    leg_short = {
        "mif_arm_frozen": "MIF-ARM", "nbv": "Greedy NBV", "visibility_cone": "Vis.-cone",
        "degeneracy_nbv": "Deg.-NBV", "feature_fmq": "Feat.-FMQ", "gain_frontier": "Gain-front.",
        "normal_raster": "Raster", "gs_nbv": "3DGS-NBV", "yang_obs_fill": "Yang-fill",
        "yang_degeneracy_nbv": "Yang-orig.",
    }
    leg_items = [(leg_short.get(m, m), COL_MAP.get(m, BLUE), "bar") for m in meths]
    cv.box(1408, 208, 2232, 382, fill=WHITE, outline=BORDER, width=2, radius=8)
    cv.legend(1424, 216, leg_items, size=22, ncol=2, col_w=410, row_h=32)
    cv.text(1820, 1022, "Bubble size increases with GUM u_c (larger = higher measurement uncertainty)",
            size=24, color=INK_SOFT, anchor="ma")
    cv.save(FIG / "fig_v2_6_closed_loop_pareto", dpi=600, pdf=True)


# ---------------------------------------------------------------------------
# Fig. 7: Ablation forest plot on HOLDOUT (R39)
# ---------------------------------------------------------------------------
def fig7_ablation() -> None:
    if not _round_exists(39):
        return
    rd = _load_rd(39)
    add_internal_indices(rd)
    st = analyze_round(39)
    # Paired per-part differences for effective coverage and GUM u_c vs abl_full in stress (or spatial).
    reg = "stress"
    rows_full = rd.filter_rows(method="abl_full", regime=reg)
    lbl_map = {
        "abl_no_manifold_inner": "w/o manifold inner refinement",
        "abl_task_only_field": "task-only field (no meas. quality)",
        "abl_no_closed_loop": "w/o closed-loop update",
        "abl_no_gs_prior": "w/o Gaussian prior",
        "abl_circle_fov_field": "circle FOV field (no rect basis)",
        "abl_no_roll_opt": "w/o roll optimisation",
        "abl_no_div_diversity": "w/o D-optimal diversity term",
        "abl_no_belief_nominal": "w/o Bayesian belief (nominal state)",
        "abl_obs_cov_instead": "observed-survival instead of posterior",
        "abl_legacy_pool": "legacy normal-shell pool",
        "abl_no_self_seg_safety": "w/o self-collision & segment safety",
    }
    entries = []
    for key, nice in lbl_map.items():
        if not rd.filter_rows(method=key, regime=reg):
            continue
        diffs_eff, diffs_gum, parts = [], [], []
        for rf in rows_full:
            rm = next((r for r in rd.filter_rows(method=key, regime=reg) if r["part"] == rf["part"] and r["seed"] == rf["seed"]), None)
            if rm is None:
                continue
            diffs_eff.append(rm["effective_coverage"] - rf["effective_coverage"])
            diffs_gum.append((rm["gum_std_unc_mm"] or 0) - (rf["gum_std_unc_mm"] or 0))
            parts.append(rf["part"])
        if not diffs_eff:
            continue
        # Cluster bootstrap CI over parts.
        pd = {}
        for pt, de in zip(parts, diffs_eff):
            pd.setdefault(pt, []).append(de)
        ups = sorted(pd)
        pmeans = np.array([np.mean(pd[u]) for u in ups])
        rng = np.random.default_rng(123)
        bs = np.array([np.mean(pmeans[rng.integers(0, len(pmeans), len(pmeans))]) for _ in range(2000)])
        ci = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
        entries.append((nice, float(np.mean(diffs_eff)), ci))

    entries.sort(key=lambda e: e[1])
    W, H = 2280, 1380
    cv = Canvas(W, H, bg=WHITE, scale=2)
    cv.panel_tag(40, 40, "(a)", f"Ablation Δ effective coverage relative to frozen MIF-ARM on HOLDOUT ({reg} regime)")
    cv.text(40, 112, "Negative bars indicate performance drop when the module is removed; bars show 95% part-cluster bootstrap CI",
            size=28, color=INK_SOFT, anchor="la")
    box = (840, 230, 2180, H - 120)
    lo_all = min(min(e[2][0], e[1]) for e in entries)
    hi_all = max(max(e[2][1], e[1]) for e in entries)
    span_all = max(hi_all - lo_all, 0.02)
    M = max(abs(lo_all), abs(hi_all)) + 0.22 * span_all
    xfmt7 = "{:.3f}" if M < 0.05 else "{:.2f}"
    ax = Axes(cv, box, (-M, M), (-0.6, len(entries) - 0.4), xlabel="Δ Effective coverage (ablation − full)",
              xticks=np.linspace(-0.85 * M, 0.85 * M, 5), xfmt=xfmt7, tick_size=28, label_size=32,
              yticks=[], xlabel_offset=64)
    x0px = ax.x(0.0)
    cv.line([(x0px, box[1]), (x0px, box[3])], color=INK, width=3, dash=(8, 6))
    for i, (name, d, ci) in enumerate(entries):
        py = ax.y(i)
        cv.line([(box[0], py), (box[2], py)], color="#EEF2F6", width=2)
        cv.text(box[0] - 24, py, name, size=28, color=INK, anchor="rm")
        col = TEAL if d < 0 else (CORAL if d > 0.002 else GREY)
        bx_l, bx_r = sorted((ax.x(d), x0px))
        cv.box(bx_l, py - 20, max(bx_l + 2, bx_r), py + 20, fill=col, outline=None)
        lo_px, hi_px = ax.x(ci[0]), ax.x(ci[1])
        cv.line([(lo_px, py), (hi_px, py)], color=INK, width=3)
        cv.line([(lo_px, py - 10), (lo_px, py + 10)], color=INK, width=3)
        cv.line([(hi_px, py - 10), (hi_px, py + 10)], color=INK, width=3)
        cv.text(ax.x(ci[1]) + 26 if d >= -0.001 else ax.x(ci[0]) - 26, py, f"{d:+.4f}",
                size=24, bold=True, color=INK, anchor="lm" if d >= -0.001 else "rm")
    cv.save(FIG / "fig_v2_7_ablation", dpi=600, pdf=True)


# ---------------------------------------------------------------------------
# Fig. 8: Cross-arm transfer (R38) and budget curves (R40)
# ---------------------------------------------------------------------------
def fig8_crossarm_budget() -> None:
    has38, has40 = _round_exists(38), _round_exists(40)
    if not (has38 or has40):
        return
    W, H = 2340, 1120
    cv = Canvas(W, H, bg=WHITE, scale=2)
    if has38:
        rd = _load_rd(38)
        cv.panel_tag(40, 36, "(a)", "Cross-arm holdout transfer (spatial, reach-verified placement)")
        meths = [m for m in ("mif_arm_frozen", "nbv", "visibility_cone", "yang_obs_fill") if rd.filter_rows(method=m)]
        series = []
        for arm_k, col in (("i10", TEAL), ("i7", BLUE), ("i5", ORANGE)):
            vals = [_mean_sd(rd, m, "effective_coverage", "spatial", arm=arm_k)[0] for m in meths]
            series.append((arm_k, vals, col, None))
        grouped_bars(cv, (175, 200, 1080, 880), [SHORT_LBL.get(m, m) for m in meths], series,
                     (0.0, 0.75), ylabel="Effective coverage", yticks=[0, 0.2, 0.4, 0.6], bar_labels=True, label_fmt="{:.3f}",
                     label_size=18, tick_size=28, label_tick_size=32,
                     legend_items=[("AUBO i10", TEAL, "bar"), ("AUBO i7", BLUE, "bar"), ("AUBO i5", ORANGE, "bar")],
                     legend_pos=(240, 92), legend_ncol=3, legend_col_w=250, legend_size=27)
    if has40:
        rd = _load_rd(40)
        cv.panel_tag(1190, 36, "(b)", "Budget–coverage scaling on HOLDOUT (stress)")
        meths = [m for m in ("mif_arm_frozen", "nbv", "visibility_cone", "yang_obs_fill", "yang_degeneracy_nbv") if rd.filter_rows(method=m, regime="stress")]
        budgets = sorted({int(r["budget_views"]) for r in rd.rows})
        ymax_b = max(_mean_sd(rd, m, "effective_coverage", "stress", budget=b)[0] for m in meths for b in budgets)
        ymin_b = min(_mean_sd(rd, m, "effective_coverage", "stress", budget=b)[0] for m in meths for b in budgets)
        ax = Axes(cv, (1390, 200, 2250, 850), (min(budgets) - 0.5, max(budgets) + 0.5), (max(0.0, ymin_b - 0.08), min(0.98, ymax_b + 0.08)),
                  xlabel="View budget K", ylabel="Effective coverage (stress)",
                  xticks=budgets, yticks=[round(y, 2) for y in np.linspace(round(max(0.0, ymin_b - 0.06), 2), round(min(0.98, ymax_b + 0.06), 2), 5)], yfmt="{:.2f}", xfmt="{:.0f}",
                  tick_size=26, label_size=30, xlabel_offset=62, ylabel_offset=108)
        leg = []
        for m in meths:
            vals = [_mean_sd(rd, m, "effective_coverage", "stress", budget=b)[0] for b in budgets]
            col = COL_MAP.get(m, BLUE)
            ax.plot(budgets, vals, color=col, width=5 if m == "mif_arm_frozen" else 4, marker="o" if m != "mif_arm_frozen" else "s", msize=9)
            leg.append((FULL_LBL.get(m, m), col, "line"))
        cv.legend(1395, 952, leg, size=22, ncol=2, col_w=445, row_h=40)
    cv.save(FIG / "fig_v2_8_crossarm_budget", dpi=600, pdf=True)


# ---------------------------------------------------------------------------
# Graphical abstract
# ---------------------------------------------------------------------------
def graphical_abstract() -> None:
    W, H = 2400, 1080
    cv = Canvas(W, H, bg=WHITE, scale=2)
    cv.box(20, 20, W - 20, H - 20, fill=PANEL_BG, outline=BORDER, width=3, radius=20)
    cv.text(W / 2, 72, "Measurement-aware information fields + robot-manifold planning for closed-loop structured-light metrology",
            size=36, bold=True, color=INK, anchor="ma")

    blocks = [
        (70, 170, 760, 860, BLUE_LIGHT, BLUE, "1. Measurement information field J", [
            "Exact rectangular FOV + incidence/DOF",
            "Flange 6-DoF orientation R_cam(q)",
            "Continuous on kinematic manifold q",
            "Modulated by posterior reflectance belief",
            "and uncovered-feature relevance",
        ]),
        (855, 170, 1545, 860, TEAL_LIGHT, TEAL_DARK, "2. Joint outer–inner planning", [
            "Multi-standoff collision-verified pool",
            "Marginal residual/posterior coverage gain",
            "+ precision + D-optimal direction diversity",
            "Trust-region grad-log-J refinement on manifold",
            "Capsule self-collision + segment safety",
        ]),
        (1640, 170, 2330, 860, ORANGE_LIGHT, ORANGE_DARK, "3. Bayesian metrology feedback", [
            "Bernoulli survival posterior p(ρ | obs)",
            "Re-visits dark patches that dropped out",
            "Evaluated on held-out reference probes",
            "Ceiling-normalised coverage, common-mask",
            "RMSE and GUM inverse-variance u_c",
        ]),
    ]
    for x0, y0, x1, y1, fc, ec, title, lines in blocks:
        cv.box(x0, y0, x1, y1, fill=fc, outline=ec, width=4, radius=20)
        cv.box(x0, y0, x1, y0 + 76, fill=ec, outline=ec, radius=18)
        cv.text((x0 + x1) / 2, y0 + 38, title, size=30, bold=True, color=WHITE, anchor="mm")
        for i, ln in enumerate(lines):
            cv.text(x0 + 26, y0 + 130 + i * 82, ln, size=29, color=INK, anchor="la")
    cv.arrow(768, 515, 848, 515, color=TEAL_DARK, width=8, head=28)
    cv.arrow(1552, 515, 1632, 515, color=TEAL_DARK, width=8, head=28)

    # Bottom outcome strip with real holdout numbers when available.
    if _round_exists(37):
        rd = _load_rd(37)
        m_v, m_s = _mean_sd(rd, "mif_arm_frozen", "effective_coverage", "stress")
        y_v, _ = _mean_sd(rd, "yang_obs_fill", "effective_coverage", "stress")
        nb_v, _ = _mean_sd(rd, "nbv", "effective_coverage", "stress")
        mt_v, _ = _mean_sd(rd, "mif_arm_frozen", "joint_travel_rad", "stress")
        yt_v, _ = _mean_sd(rd, "yang_obs_fill", "joint_travel_rad", "stress")
        cv.box(70, 910, 2330, 1025, fill=TEAL_DARK, outline=TEAL_DARK, radius=16)
        msg = (f"Held-out stress: eff. coverage MIF-ARM {m_v:.3f} vs NBV {nb_v:.3f} / Yang-fill {y_v:.3f};   "
               f"joint travel {mt_v:.1f} vs {yt_v:.1f} rad (Yang-fill)")
        cv.text(W / 2, 968, msg, size=30, bold=True, color=WHITE, anchor="mm")
    else:
        cv.box(70, 910, 2330, 1025, fill=TEAL_DARK, outline=TEAL_DARK, radius=16)
        cv.text(W / 2, 968, "Strict held-out evaluation • 9 fair execution-verified baselines • 3 photometric regimes",
                size=30, bold=True, color=WHITE, anchor="mm")
    # White backing behind dark text on dark strip handled by TEAL_DARK contrast (text is white).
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
