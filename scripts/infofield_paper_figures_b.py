#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Figures 4-8 (benchmark, ablation, albedo closed loop, generalisation, iterations)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "python")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from infofield_paper_render import (  # noqa: E402
    BLUE, BLUE_DARK, BLUE_LIGHT, BORDER, CORAL, GREY, GREY_LIGHT, GREY_MID, GREEN, INK, INK_SOFT,
    METHOD_COLORS, METHOD_LABELS, ORANGE, ORANGE_DARK, ORANGE_LIGHT, PANEL_BG, PURPLE, TEAL,
    TEAL_DARK, TEAL_LIGHT, WHITE, Axes, Canvas, draw_colorbar, render_cell_3d, cmap, mix,
)

DATA = ROOT / "paper" / "infofield_mif_arm" / "data"
FIG = ROOT / "paper" / "infofield_mif_arm" / "figures"
SHORT_PART = {"flange": "Flange", "bracket": "Bracket", "plate": "Plate", "demo_part": "Demo part", "link_1": "Link 1", "link_3": "Link 3"}


def _grouped_bars(cv: Canvas, box, cat_labels: Sequence[str], series: Sequence[Tuple[str, Sequence[float], str, Sequence[float] | None]],
                  ylim: Tuple[float, float], *, ylabel: str, yticks: Sequence[float], yfmt: str = "{:.2f}",
                  bar_labels: bool = False, label_fmt: str = "{:.3f}", label_size: int = 20,
                  tick_size: int = 24, label_tick_size: int = 28, xlabel_offset: float = 60,
                  ylabel_offset: float = 96, legend_items: Sequence[Tuple[str, str, str]] = (),
                  legend_pos: Tuple[float, float] | None = None, legend_ncol: int = 2,
                  legend_col_w: float | None = None, x_tick_angle: int = 0,
                  hlines: Sequence[Tuple[float, str, Tuple[int, int]]] = ()) -> Axes:
    ax = Axes(cv, box, (-0.55, len(cat_labels) - 0.45), ylim, xlabel="", ylabel=ylabel,
              xticks=list(range(len(cat_labels))), yticks=yticks, xticklabels=list(cat_labels),
              xfmt="{:.0f}", yfmt=yfmt, tick_size=tick_size, label_size=label_tick_size,
              xlabel_offset=xlabel_offset, ylabel_offset=ylabel_offset, x_tick_angle=x_tick_angle)
    n_s = len(series)
    slot_w = (box[2] - box[0]) / len(cat_labels)
    group_w = slot_w * 0.80
    bw = group_w / max(n_s, 1)
    for gi, lab in enumerate(cat_labels):
        center_px = ax.x(gi)
        gx0 = center_px - group_w / 2.0
        for si, (_name, vals, col, errs) in enumerate(series):
            v = float(vals[gi])
            bx0 = gx0 + si * bw
            bx1 = bx0 + bw * 0.90
            ytop = ax.y(max(ylim[0], v))
            ybot = ax.y(ylim[0])
            cv.box(bx0, ytop, bx1, ybot, fill=col, outline=WHITE, width=1)
            if errs is not None and errs[gi] is not None:
                e = float(errs[gi])
                cv.line([(bx0 + (bx1 - bx0) / 2, ax.y(max(ylim[0], min(ylim[1], v - e)))),
                         (bx0 + (bx1 - bx0) / 2, ax.y(min(ylim[1], v + e)))], color=INK_SOFT, width=2)
                for yy in (ax.y(min(ylim[1], v + e)), ax.y(max(ylim[0], v - e))):
                    cv.line([(bx0 + 3, yy), (bx1 - 3, yy)], color=INK_SOFT, width=2)
            if bar_labels:
                cv.text((bx0 + bx1) / 2, max(box[1] + 6, ytop - 6), label_fmt.format(v), size=label_size, color=INK, anchor="mb")
    for yv, col, dash in hlines:
        py = ax.y(yv)
        cv.line([(box[0], py), (box[2], py)], color=col, width=3, dash=dash)
    if legend_items and legend_pos is not None:
        cw = legend_col_w if legend_col_w is not None else max(cv.text_width(it[0], 23) + 90.0 for it in legend_items)
        cv.legend(legend_pos[0], legend_pos[1], list(legend_items), size=23, ncol=legend_ncol, col_w=cw, row_h=36)
    return ax


def make_fig4(stats: Dict, r20_rows: List[Dict]) -> None:
    cv = Canvas(2100, 1700, scale=2)
    main = stats["main"]
    methods4 = ["mif_default", "nbv", "degeneracy_nbv", "visibility_cone"]
    cols4 = [TEAL, BLUE, PURPLE, ORANGE]
    parts = ["flange", "bracket", "plate", "demo_part", "link_1", "link_3"]
    uf = stats.get("ufree", {})

    # (a) per-part effective coverage
    cv.panel_tag(30, 24, "(a)", "Effective coverage per workpiece (5 seeds)")
    series = []
    for m, c in zip(methods4, cols4):
        vals = [main["by_part"][m][p]["effective_coverage"] for p in parts]
        errs = []
        for p in parts:
            sd = np.std([r["effective_coverage"] for r in r20_rows if r["method"] == m and r["part"] == p])
            errs.append(float(sd))
        series.append((m, vals, c, errs))
    ax = _grouped_bars(cv, (145, 175, 1000, 660), [SHORT_PART[p] for p in parts], series,
                       (0.0, 0.98), ylabel="Effective coverage", yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], yfmt="{:.1f}",
                       bar_labels=False, tick_size=23, label_tick_size=28, ylabel_offset=96)
    for gi, p in enumerate(parts):
        px = ax.x(gi)
        py = ax.y(uf.get(p, 0.7))
        cv.line([(px - 56, py), (px + 56, py)], color=INK, width=4, dash=(6, 4))
    cv.legend(125, 724, [("MIF-ARM (proposed)", TEAL, "box"), ("Greedy NBV", BLUE, "box"), ("Degeneracy NBV", PURPLE, "box"), ("Visibility-cone cover", ORANGE, "box"), ("U_free (free-space bound)", INK, "dash")],
              size=21, ncol=3, col_w=290, row_h=36)
    cv.text(40, 822, "Bars: mean ± SD (5 seeds). Dashed ticks: free-space ceiling U_free\n(no arm kinematics, view budget or sensor-dropout constraint).",
            size=21, color=INK_SOFT, spacing=8)

    # (b) horizontal bars + jitter distribution for feature effective coverage across all 30 runs
    cv.panel_tag(1090, 24, "(b)", "Feature-region effective coverage (30 runs)")
    all_m = sorted(main["methods"], key=lambda m: -main["overall"][m]["feature_effective_coverage"]["mean"])
    axb = Axes(cv, (1490, 170, 2045, 750), (0.0, 0.62), (-0.7, len(all_m) - 0.3),
               xlabel="Feature effective coverage", ylabel="", xticks=[0, 0.2, 0.4, 0.6], yticks=[],
               xfmt="{:.1f}", yfmt="{:.1f}", tick_size=24, label_size=28, xlabel_offset=56)
    rng = np.random.default_rng(42)
    for i, m in enumerate(all_m):
        yd = (len(all_m) - 1) - i
        py = axb.y(yd)
        mean_v = main["overall"][m]["feature_effective_coverage"]["mean"]
        cv.box(axb.x(0), py - 16, axb.x(mean_v), py + 16, fill=METHOD_COLORS[m], outline=None)
        vals = [r["feature_effective_coverage"] for r in r20_rows if r["method"] == m]
        for v in vals:
            jx = axb.x(v)
            jy = py + float(rng.uniform(-10, 10))
            cv.circle(jx, jy, 3.0, fill=mix(METHOD_COLORS[m], WHITE, 0.45), outline=None)
        cv.text(axb.x(mean_v), py - 21, f"{mean_v:.3f}", size=20, bold=True, color=TEAL_DARK if m == "mif_default" else INK, anchor="lb")
        cv.text(axb.x0 - 14, py, METHOD_LABELS[m], size=24, bold=(m == "mif_default"), color=TEAL_DARK if m == "mif_default" else INK, anchor="rm")
    cv.text(1095, 866, "Bars: mean; dots: individual (part × seed) evaluations.", size=21, color=INK_SOFT)

    # (c) Travel-smoothness Pareto with SEM bars
    cv.panel_tag(30, 920, "(c)", "Travel vs. path roughness Pareto")
    axc = Axes(cv, (155, 1010, 1000, 1530), (0.0, 15.0), (0.0, 20.0),
               xlabel="Cumulative joint travel (rad)", ylabel="Mean squared 2nd difference (rad²)",
               xticks=[0, 3, 6, 9, 12, 15], yticks=[0, 4, 8, 12, 16, 20],
               xfmt="{:.0f}", yfmt="{:.0f}", tick_size=24, label_size=26, xlabel_offset=58, ylabel_offset=100)
    label_offsets = {
        "mif_default": (16, -26), "nbv": (16, -22), "degeneracy_nbv": (16, -20),
        "visibility_cone": (-16, 30), "feature_fmq": (-18, -34), "gain_frontier": (-16, -28),
        "gs_nbv": (16, -40), "normal_raster": (18, -4),
    }
    for m in main["methods"]:
        xm = main["overall"][m]["joint_travel_rad"]["mean"]
        ym = main["overall"][m]["joint_smoothness"]["mean"]
        xse = np.std([r["joint_travel_rad"] for r in r20_rows if r["method"] == m]) / np.sqrt(30)
        yse = np.std([r["joint_smoothness"] for r in r20_rows if r["method"] == m]) / np.sqrt(30)
        px, py = axc.px(xm, ym)
        axc.errorbar(xm, ym, min(yse, ym), color=METHOD_COLORS[m], width=3, cap=8)
        axc.cv.line([(axc.x(max(0, xm - xse)), py), (axc.x(min(15, xm + xse)), py)], color=METHOD_COLORS[m], width=3)
        axc.cv.marker(px, py, "star" if m == "mif_default" else "o", size=17 if m == "mif_default" else 10, fill=METHOD_COLORS[m])
        dx, dy = label_offsets[m]
        short_lbl = {"mif_default": "MIF-ARM", "nbv": "NBV", "degeneracy_nbv": "Deg-NBV", "visibility_cone": "Vis-cone",
                     "feature_fmq": "FMQ", "gain_frontier": "Frontier", "gs_nbv": "3DGS-NBV", "normal_raster": "Raster"}[m]
        anc = "rm" if dx < 0 else "lm"
        axc.cv.text(px + dx, py + dy, short_lbl, size=22, bold=(m == "mif_default"), color=TEAL_DARK if m == "mif_default" else INK, anchor=anc)
    cv.text(130, 1640, "Markers: mean; error bars: ±1 s.e.m. across 30 paired runs.", size=21, color=INK_SOFT)

    # (d) Accuracy RMSE horizontal bars sorted ascending.
    cv.panel_tag(1090, 920, "(d)", "Fused point-cloud accuracy (lower is better)")
    am = sorted(main["methods"], key=lambda m: main["overall"][m]["accuracy_rmse_mm"]["mean"])
    axd = Axes(cv, (1490, 1010, 2045, 1530), (0.0, 0.055), (-0.7, len(am) - 0.3),
               xlabel="Fused RMSE to ground-truth mesh (mm)", ylabel="", xticks=[0.0, 0.01, 0.02, 0.03, 0.04, 0.05], yticks=[],
               xfmt="{:.2f}", yfmt="{:.2f}", tick_size=23, label_size=26, xlabel_offset=56)
    axd.cv.line([(axd.x(0.03), axd.y1), (axd.x(0.03), axd.y0)], color=CORAL, width=3, dash=(8, 6))
    for i, m in enumerate(am):
        yd = (len(am) - 1) - i
        py = axd.y(yd)
        mv = main["overall"][m]["accuracy_rmse_mm"]["mean"]
        sv = main["overall"][m]["accuracy_rmse_mm"]["sd"]
        cv.box(axd.x(0), py - 15, axd.x(mv), py + 15, fill=METHOD_COLORS[m], outline=None)
        cv.line([(axd.x(max(0, mv - sv)), py), (axd.x(min(0.055, mv + sv)), py)], color=INK_SOFT, width=2)
        for xx in (axd.x(max(0, mv - sv)), axd.x(min(0.055, mv + sv))):
            cv.line([(xx, py - 7), (xx, py + 7)], color=INK_SOFT, width=2)
        cv.text(axd.x(min(0.055, mv + sv)) + 10, py, f"{mv:.4f}", size=20, bold=(m == "mif_default"), color=TEAL_DARK if m == "mif_default" else INK, anchor="lm")
        cv.text(axd.x0 - 14, py, METHOD_LABELS[m], size=24, bold=(m == "mif_default"), color=TEAL_DARK if m == "mif_default" else INK, anchor="rm")
    cv.text(1095, 1640, "Bars: mean over 30 runs; whiskers: ±1 SD; red dashed: noise floor σ0.", size=21, color=INK_SOFT)

    cv.save(FIG / "fig4_main_benchmark", dpi=600, pdf=True)
    print("Saved fig4_main_benchmark")


def make_fig5(stats: Dict) -> None:
    cv = Canvas(2100, 1660, scale=2)
    ab = stats["ablation"]
    order = ["mif_default", "posthoc_batch", "posthoc_fill", "mif_j_only_inner", "mif_no_loop", "mif_no_gs", "mif_no_manifold", "mif_task_only_field", "mif_no_loop_no_gs"]
    labels_top = ["Full MIF", "PH-batch", "PH-fill", "J-only", "No-loop", "No-GS", "No-man", "Task-only", "No-both"]
    labels_bot = ["Full", "PH-bat", "PH-fill", "J-only", "No-loop", "No-GS", "No-man", "Task", "No-both"]

    # (a) full-width coverage ablation
    cv.panel_tag(30, 22, "(a)", "Module ablation and Cartesian post-filtering on identical 6 parts × 5 seeds (30 pairs)")
    eff_v = [ab["overall"][m]["effective_coverage"]["mean"] for m in order]
    fea_v = [ab["overall"][m]["feature_effective_coverage"]["mean"] for m in order]
    _grouped_bars(cv, (145, 175, 2040, 645), labels_top,
                  [("eff", eff_v, BLUE, None), ("feat", fea_v, TEAL, None)],
                  (0.0, 0.68), ylabel="Coverage fraction", yticks=[0.0, 0.2, 0.4, 0.6], yfmt="{:.1f}",
                  bar_labels=True, label_fmt="{:.3f}", label_size=20, tick_size=24, label_tick_size=28, ylabel_offset=96,
                  legend_items=[("Effective coverage (with sensor dropout)", BLUE, "box"), ("Feature-region effective coverage", TEAL, "box")],
                  legend_pos=(440, 108), legend_ncol=2, legend_col_w=560)
    cv.text(105, 756, "Abbreviations: PH-batch / PH-fill = post-hoc batch filter / 40-deep post-hoc fill; J-only = inner log-J only; No-man = no manifold refinement; Task-only = upstream field.",
            size=21, color=INK_SOFT)

    # (b) joint travel, (c) smoothness, (d) executed view count
    cv.panel_tag(30, 835, "(b)", "Cumulative joint travel")
    trav_v = [ab["overall"][m]["joint_travel_rad"]["mean"] for m in order]
    _grouped_bars(cv, (155, 945, 675, 1415), labels_bot, [("t", trav_v, BLUE, None)],
                  (0.0, 25.0), ylabel="Travel (rad)", yticks=[0, 5, 10, 15, 20], yfmt="{:.0f}",
                  bar_labels=True, label_fmt="{:.1f}", label_size=18, tick_size=19, label_tick_size=27,
                  ylabel_offset=96, x_tick_angle=35)

    cv.panel_tag(710, 835, "(c)", "Joint roughness (2nd difference)")
    sm_v = [ab["overall"][m]["joint_smoothness"]["mean"] for m in order]
    _grouped_bars(cv, (845, 945, 1365, 1415), labels_bot, [("s", sm_v, ORANGE, None)],
                  (0.0, 22.5), ylabel="Mean Δ²q² (rad²)", yticks=[0, 5, 10, 15, 20], yfmt="{:.0f}",
                  bar_labels=True, label_fmt="{:.1f}", label_size=18, tick_size=19, label_tick_size=27,
                  ylabel_offset=96, x_tick_angle=35)

    cv.panel_tag(1390, 835, "(d)", "Executed view count")
    vw_v = [ab["overall"][m]["view_count"]["mean"] for m in order]
    _grouped_bars(cv, (1530, 945, 2050, 1415), labels_bot, [("v", vw_v, PURPLE, None)],
                  (0.0, 12.0), ylabel="Mean executed views", yticks=[0, 2, 4, 6, 8, 10, 12], yfmt="{:.0f}",
                  bar_labels=True, label_fmt="{:.1f}", label_size=18, tick_size=19, label_tick_size=27,
                  ylabel_offset=96, x_tick_angle=35,
                  hlines=[(10.0, CORAL, (8, 6))])
    cv.text(120, 1555, "Bottom panels: PH-batch drops 25% of proposed views after IK filtering (mean 7.5 views); PH-fill walks down 40 Cartesian proposals to fill 10 views\n(7.1% mean rejection of proposals). Red dashed line: nominal view budget K = 10. Higher raw coverage of PH-fill costs 2.6× travel and 12.6× roughness.",
            size=22, color=INK_SOFT, spacing=10)

    cv.save(FIG / "fig5_ablation_posthoc", dpi=600, pdf=True)
    print("Saved fig5_ablation_posthoc")


def make_fig6(stats: Dict, scene_meta: Dict) -> None:
    # Independent render for spatial reflectance map on flange.
    from sim import scan_metrology, arm_feasible
    import run_infofield_bc_study as drv
    Vw, T = drv.load_part("flange", drv.ARM_CONFIGS["i10"][1])
    cfg = scan_metrology.MetrologyConfig(table_z_mm=60.0, rho_mode="spatial")
    met_sp = scan_metrology.ScanMetrology(Vw, T, config=cfg, n_probes=200, n_reference=300, seed=1)
    face_cent = Vw[T].mean(axis=1)
    rho_f = met_sp.local_reflectance(face_cent)
    t_map = (rho_f - 0.20) / (0.98 - 0.20)
    face_cols = np.array([cmap(float(v), kind="plasma") for v in t_map], dtype=np.uint8)

    # Load cached demo robot pose on flange from scene json (if available).
    demo_json = DATA / "demo_scene_flange.json"
    q_show = [0.0, -0.6, 1.4, 0.0, 1.0, 0.0]
    pos_v, ax_v = [], []
    if demo_json.exists():
        dj = json.loads(demo_json.read_text(encoding="utf-8"))
        q_show = dj["q_list"][0]
        pos_v, ax_v = dj["positions_mm"], dj["axes"]
    arm = arm_feasible.ArmModel(str(ROOT / "resources" / "URDF" / "aubo_i10" / "aubo_i10.urdf"), min_table_clearance_mm=15.0)
    arm.attach_workpiece(Vw, T, table_z_mm=60.0)

    cv = Canvas(2100, 1680, scale=2)
    # (a) True reflectance map.
    cv.panel_tag(30, 24, "(a)", "Unknown spatial surface reflectance field")
    render_cell_3d(cv, (30, 100, 980, 760), arm=arm, q=q_show, workpiece_V=Vw, workpiece_T=T,
                   view_positions=[], view_axes=[], frustum_indices=[], show_frusta=False, show_markers=False, draw_robot=False,
                   face_colors=face_cols, cam_eye=(600.0, -330.0, 1080.0), cam_target=(600.0, 0.0, 110.0), fov_deg=23.0)
    draw_colorbar(cv, (915, 130, 944, 520), 0.20, 0.98, cmap_kind="plasma", ticks=[0.2, 0.4, 0.6, 0.8, 0.98], label="True ρ", fmt="{:.2f}")
    cv.box(55, 668, 890, 842, fill=WHITE, outline=BORDER, width=2, radius=10)
    cv.text(75, 698, "True surface ρ(x) in [0.20, 0.98]: variation + dark patch", size=25, bold=True, color=INK)
    cv.text(75, 744, "Planner's predictive prior remains fixed at nominal ρ = 0.85.\nOnly executed-scan feedback samples true ρ(x).", size=23, color=INK_SOFT, spacing=8)

    # (b) Uniform vs spatial rho comparison for feature effective coverage (nominal_fb vs spatial5).
    cv.panel_tag(1090, 24, "(b)", "Albedo model mismatch: feature coverage")
    have_nom = "nominal_fb" in stats
    m_list = ["mif_default", "fb_obs", "fb_hybrid", "mif_no_loop", "mif_no_gs", "mif_no_loop_no_gs"]
    m_labels = ["Model fb\n(MIF-ARM)", "Observed\nfb", "Hybrid\nfb", "No closed\nloop", "No GS\nprior", "No loop\n& no GS"]
    sp_v = [stats["spatial5"]["overall"][m]["feature_effective_coverage"]["mean"] for m in m_list]
    if have_nom:
        un_v = [stats["nominal_fb"]["overall"][m]["feature_effective_coverage"]["mean"] for m in m_list]
        _grouped_bars(cv, (1240, 175, 2040, 665), m_labels,
                      [("u", un_v, GREY_MID, None), ("s", sp_v, TEAL, None)],
                      (0.0, 0.62), ylabel="Feature effective coverage", yticks=[0.0, 0.2, 0.4, 0.6],
                      bar_labels=True, label_fmt="{:.3f}", label_size=18, tick_size=22, label_tick_size=27, ylabel_offset=96,
                      legend_items=[("Nominal ρ = 0.85 (known albedo)", GREY_MID, "box"), ("Spatial ρ in [0.20, 0.98] (unknown)", TEAL, "box")],
                      legend_pos=(1230, 104), legend_ncol=2, legend_col_w=410)
    else:
        _grouped_bars(cv, (1210, 175, 2040, 665), m_labels, [("s", sp_v, TEAL, None)],
                      (0.0, 0.62), ylabel="Feature effective coverage", yticks=[0.0, 0.2, 0.4, 0.6],
                      bar_labels=True, label_fmt="{:.3f}", label_size=20, tick_size=23, label_tick_size=27, ylabel_offset=108)
    nbv_sp = stats["spatial5"]["overall"]["nbv"]["feature_effective_coverage"]["mean"]
    cv.text(1095, 776, f"NBV baseline under spatial ρ: feature = {nbv_sp:.4f}, eff = {stats['spatial5']['overall']['nbv']['effective_coverage']['mean']:.4f}.",
            size=22, color=INK_SOFT)
    cv.text(1095, 816, "Observed feedback (fb_obs) uses surviving reconstruction;\nmodel feedback (MIF-ARM default) uses nominal ρ prior.",
            size=21, color=INK_SOFT, spacing=6)

    # (c) & (d) prefix curves from supp_prefix_curves.json under spatial albedo.
    curves_all = []
    if (DATA / "supp_prefix_curves.json").exists():
        curves_all = json.loads((DATA / "supp_prefix_curves.json").read_text(encoding="utf-8"))["curves"]
    sp_curves = [c for c in curves_all if c["rho_mode"] == "spatial"]

    for tag, title, key, ylim, ylabel, box, leg_pos in (
        ("(c)", "Cumulative effective coverage under unknown ρ(x)", "cum_effective_coverage", (0.05, 0.60), "Cumulative effective coverage", (165, 945, 990, 1490), (185, 965)),
        ("(d)", "Cumulative feature coverage under unknown ρ(x)", "cum_feature_effective_coverage", (0.05, 0.60), "Cumulative feature eff. coverage", (1245, 945, 2045, 1490), (1265, 965)),
    ):
        cv.panel_tag(box[0] - 135, 880, tag, title)
        ax = Axes(cv, box, (0.5, 10.5), ylim, xlabel="Number of executed views k", ylabel=ylabel,
                  xticks=[1, 2, 4, 6, 8, 10], yticks=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                  xfmt="{:.0f}", yfmt="{:.1f}", tick_size=24, label_size=27, xlabel_offset=58, ylabel_offset=100)
        styles = [
            ("mif_default", TEAL, "MIF-ARM (model fb)"),
            ("fb_obs", BLUE, "Observed fb (fb_obs)"),
            ("mif_no_loop_no_gs", CORAL, "Open loop (no fb/GS)"),
            ("nbv", ORANGE_DARK, "Greedy NBV"),
        ]
        leg_items = []
        for meth, col, lbl in styles:
            sub = [c for c in sp_curves if c["method"] == meth]
            xs, ym, se = [], [], []
            # Early-terminated sequences retain their final cumulative value for k > n_exec
            # so every run contributes at every budget step (no survivorship bias).
            padded = {idx: (list(c[key]) + [c[key][-1]] * 10)[:10] for idx, c in enumerate(sub) if c[key]}
            for k in range(1, 11):
                vals = [arr[k - 1] for arr in padded.values()]
                if vals:
                    xs.append(k)
                    ym.append(float(np.mean(vals)))
                    se.append(float(np.std(vals) / np.sqrt(len(vals))))
            if not xs:
                continue
            if meth == "mif_default":
                ax.draw_bands([y - e for y, e in zip(ym, se)], [y + e for y, e in zip(ym, se)], xs, col, alpha=42)
            ax.plot(xs, ym, color=col, width=5, marker="o" if meth == "mif_default" else None, msize=7)
            leg_items.append((lbl, col, "line"))
        cv.legend(leg_pos[0], leg_pos[1], leg_items, size=21, ncol=1, col_w=420, row_h=34)
    cv.text(120, 1620, "Sequences terminating before K = 10 retain their final cumulative coverage for all subsequent budget steps (all runs included at each k).",
            size=21, color=INK_SOFT)

    cv.save(FIG / "fig6_albedo_closed_loop", dpi=600, pdf=True)
    print("Saved fig6_albedo_closed_loop")


def make_fig7(stats: Dict) -> None:
    cv = Canvas(2100, 1660, scale=2)
    cross = stats["cross_arm"]
    arms_k = ["i10", "i7", "i5"]
    arm_names = ["AUBO i10", "AUBO i7", "AUBO i5"]
    ms = ["mif_default", "nbv", "degeneracy_nbv", "visibility_cone"]
    cols = [TEAL, BLUE, PURPLE, ORANGE]
    leg = [(m, METHOD_LABELS[m]) for m in ms]

    for tag, title, met, ylabel, ylim, yticks, yfmt, box, lpos in (
        ("(a)", "Effective coverage (common 4-part development set)", "effective_coverage", "Effective coverage", (0.0, 0.55), [0, 0.2, 0.4], "{:.1f}", (150, 175, 1000, 680), (110, 92)),
        ("(b)", "Feature effective coverage (common 4 parts)", "feature_effective_coverage", "Feature effective coverage", (0.0, 0.52), [0, 0.2, 0.4], "{:.1f}", (1225, 175, 2040, 680), (1170, 92)),
        ("(c)", "Cumulative joint travel (common 4 parts)", "joint_travel_rad", "Joint travel (rad)", (0.0, 14.0), [0, 4, 8, 12], "{:.0f}", (150, 975, 1000, 1470), (110, 895)),
    ):
        cv.panel_tag(box[0] - 80, box[1] - 145, tag, title)
        series = [(m, [cross[a]["common4_overall"][m][met] for a in arms_k], c, None) for m, c in zip(ms, cols)]
        _grouped_bars(cv, box, arm_names, series, ylim, ylabel=ylabel, yticks=yticks, yfmt=yfmt,
                      bar_labels=True, label_fmt="{:.2f}" if ylim[1] < 1 else "{:.1f}", label_size=20,
                      tick_size=25, label_tick_size=28,
                      legend_items=[(METHOD_LABELS[m], col, "box") for m, col in zip(ms, cols)],
                      legend_pos=(lpos[0], lpos[1] - 18), legend_ncol=2, legend_col_w=430)

    # (d) view budget sweep.
    cv.panel_tag(1110, 830, "(d)", "View-budget sweep: coverage scalability")
    budgets = stats["budget"]
    mvs = [4, 6, 8, 10]
    ax = Axes(cv, (1230, 975, 2040, 1470), (3.4, 10.6), (0.15, 0.58),
              xlabel="View budget K_max", ylabel="Coverage fraction",
              xticks=mvs, yticks=[0.2, 0.3, 0.4, 0.5], xfmt="{:.0f}", yfmt="{:.1f}", tick_size=24, label_size=28, xlabel_offset=58, ylabel_offset=108)
    for meth, col, lbl in (("mif_default", TEAL, "MIF-ARM"), ("nbv", BLUE, "Greedy NBV"), ("visibility_cone", ORANGE, "Visibility-cone")):
        eff = [budgets[str(m)][meth]["effective_coverage"] for m in mvs]
        fea = [budgets[str(m)][meth]["feature_effective_coverage"] for m in mvs]
        ax.plot(mvs, eff, color=col, width=5, marker="o", msize=8)
        ax.plot(mvs, fea, color=col, width=4, marker="s", msize=7, dash=(10, 6))
    cv.legend(1220, 882, [
        ("MIF-ARM (eff / feat)", TEAL, "line"), ("Greedy NBV (eff / feat)", BLUE, "line"), ("Visibility-cone (eff / feat)", ORANGE, "line"),
        ("Solid: effective   Dashed: feature", INK_SOFT, "line"),
    ], size=21, ncol=2, col_w=410, row_h=34)
    cv.text(1210, 1590, "All budgets planned with identical frozen parameters (K_max only changes budget cap).", size=21, color=INK_SOFT)

    cv.save(FIG / "fig7_cross_arm_budget", dpi=600, pdf=True)
    print("Saved fig7_cross_arm_budget")


def make_fig8(stats: Dict, r02_21_notes: Mapping[int, str]) -> None:
    cv = Canvas(2100, 1640, scale=2)
    iters = stats["iterations"]
    by_r = {e["round"]: e for e in iters}

    # Round-specific key that represents the round's reference/default structure.
    # R06 has no 'mif_default' (inner-mode transition round): 'path_wcov3' is the path-inner w_cov=3 candidate
    # whose structure was adopted as default in R07. R08 reference is 'r08_base' (lambda_move=0.20 adopted from R07).
    key_map = {r: "mif_default" for r in range(2, 22)}
    key_map[6] = "path_wcov3"
    key_map[8] = "r08_base"

    def val(r, met):
        e = by_r.get(r)
        if e is None:
            return float("nan")
        k = key_map[r]
        v = e["methods"].get(k, {}).get(met)
        return float(v) if v is not None else float("nan")

    cv.panel_tag(30, 22, "(a)", "Evolution across the 20 formal iterations (R02-R21), colour-coded by experiment context")
    ax = Axes(cv, (150, 195, 2040, 710), (1.5, 21.5), (0.0, 0.66), xlabel="Formal iteration round", ylabel="Coverage fraction",
              xticks=list(range(2, 22, 1)), yticks=[0.0, 0.2, 0.4, 0.6], xfmt="{:.0f}", yfmt="{:.1f}",
              tick_size=22, label_size=28, xlabel_offset=58, ylabel_offset=98)
    for xr, col in ((13, "#FDF2E9"), (15, "#F2F4F6"), (17, "#F3EFFA"), (18, "#F3EFFA"), (19, "#F3EFFA")):
        cv.box(ax.x(xr - 0.5), ax.y0, ax.x(xr + 0.5), ax.y1, fill=col, outline=None)
    for yt in (0.0, 0.2, 0.4, 0.6):
        cv.line([(ax.x0, ax.y(yt)), (ax.x1, ax.y(yt))], color="#E3EAF0", width=2)
    cv.box(ax.x0, ax.y0, ax.x1, ax.y1, fill=None, outline=INK, width=2)
    for yt in (0.0, 0.2, 0.4, 0.6):
        cv.text(ax.x0 - 14, ax.y(yt), f"{yt:.1f}", size=22, color=INK, anchor="rm")
    for xr in range(2, 22):
        px = ax.x(xr)
        cv.line([(px, ax.y1), (px, ax.y1 + 8)], color=INK, width=2)
        cv.text(px, ax.y1 + 12, str(xr), size=22, color=INK, anchor="ma")

    # Nominal i10 points (exclude spatial-rho R13 and cross-arm R17-R19; R15 omitted default -> dashed bridge).
    nom_rounds = [r for r in range(2, 22) if r not in (13, 15, 17, 18, 19)]
    def plot_rounds(rs, met, col, marker, ms):
        for ra, rb in zip(rs[:-1], rs[1:]):
            ya, yb = val(ra, met), val(rb, met)
            gap = rb - ra > 1
            cv.line([(ax.x(ra), ax.y(ya)), (ax.x(rb), ax.y(yb))], color=col, width=5 if not gap else 3, dash=(8, 6) if gap else None)
        for r in rs:
            cv.marker(ax.x(r), ax.y(val(r, met)), marker, size=ms, fill=col)
    plot_rounds(nom_rounds, "effective_coverage", TEAL, "o", 8)
    plot_rounds(nom_rounds, "feature_effective_coverage", BLUE, "s", 7)

    # R13 spatial rho diamonds.
    cv.marker(ax.x(13), ax.y(val(13, "effective_coverage")), "D", size=10, fill=ORANGE_DARK)
    cv.marker(ax.x(13), ax.y(val(13, "feature_effective_coverage")), "D", size=10, fill=ORANGE)
    cv.text(ax.x(13), ax.y(val(13, "effective_coverage")) + 26, "spatial ρ", size=20, bold=True, color=ORANGE_DARK, anchor="ma")

    # Cross-arm R17-R19 triangles.
    for r in (17, 18, 19):
        arm_tag = by_r[r]["arm"]
        col = PURPLE if arm_tag == "i5" else CORAL
        cv.marker(ax.x(r), ax.y(val(r, "effective_coverage")), "^", size=11, fill=col)
        cv.marker(ax.x(r), ax.y(val(r, "feature_effective_coverage")), "s", size=9, fill=col)
        cv.text(ax.x(r), ax.y(val(r, "effective_coverage")) - 24, arm_tag, size=21, bold=True, color=col, anchor="mb")

    cv.text(ax.x(15), ax.y0 + 14, "R15\ndefault\nnot rerun", size=19, color=GREY, anchor="ma", align="center", spacing=4)
    cv.text(ax.x(2.15), ax.y(0.62), "4-part dev (i10, nominal ρ)", size=21, bold=True, color=GREY, anchor="la")
    cv.text(ax.x(21.35), ax.y(0.62), "6-part (i10)", size=21, bold=True, color=TEAL_DARK, anchor="ra")

    cv.legend(150, 96, [
        ("i10 nominal: eff. coverage", TEAL, "line"),
        ("i10 nominal: feature cov.", BLUE, "line"),
        ("R13 spatial ρ", ORANGE_DARK, "box"),
        ("R17-R19 i5/i7 (triangles)", PURPLE, "box"),
    ], size=21, ncol=4, col_w=470, row_h=34)

    # (b) & (c) nominal i10 evolution.
    cv.panel_tag(30, 835, "(b)", "Motion roughness on nominal i10 reference runs")
    axb = Axes(cv, (150, 940, 1000, 1440), (1.5, 21.5), (0.0, 3.2),
               xlabel="Formal iteration round", ylabel="Mean Δ²q² (rad²)",
               xticks=[2, 5, 8, 11, 14, 17, 20], yticks=[0.0, 1.0, 2.0, 3.0],
               xfmt="{:.0f}", yfmt="{:.1f}", tick_size=24, label_size=28, xlabel_offset=58, ylabel_offset=98)
    for (ra, rb) in zip(nom_rounds[:-1], nom_rounds[1:]):
        axb.cv.line([(axb.x(ra), axb.y(val(ra, "joint_smoothness"))), (axb.x(rb), axb.y(val(rb, "joint_smoothness")))],
                    color=PURPLE, width=4, dash=(7, 6) if rb - ra > 1 else None)
    for r in nom_rounds:
        axb.cv.circle(axb.x(r), axb.y(val(r, "joint_smoothness")), 7, fill=PURPLE)
    cv.text(120, 1558, "Roughness stays at 0.95-1.49 rad² after path inner refinement (R06-R08).", size=21, color=INK_SOFT)

    cv.panel_tag(1100, 835, "(c)", "Planning time on nominal i10 reference runs")
    axc = Axes(cv, (1250, 940, 2040, 1440), (1.5, 21.5), (0.0, 26.0),
               xlabel="Formal iteration round", ylabel="Planning time (s)",
               xticks=[2, 5, 8, 11, 14, 17, 20], yticks=[0, 5, 10, 15, 20, 25],
               xfmt="{:.0f}", yfmt="{:.0f}", tick_size=24, label_size=28, xlabel_offset=58, ylabel_offset=104)
    for (ra, rb) in zip(nom_rounds[:-1], nom_rounds[1:]):
        axc.cv.line([(axc.x(ra), axc.y(val(ra, "plan_time_s"))), (axc.x(rb), axc.y(val(rb, "plan_time_s")))],
                    color=BLUE_DARK, width=4, dash=(7, 6) if rb - ra > 1 else None)
    for r in nom_rounds:
        axc.cv.circle(axc.x(r), axc.y(val(r, "plan_time_s")), 7, fill=BLUE_DARK)
    cv.text(1100, 1552, "Cold-cache cleared timing from R11. Scalar-FK / batched-PCA speed-ups (R12) plus load variation\nlead to ~5.2-5.3 s on the final 6-part suite. Dashed bridges skip non-nominal rounds.",
            size=20, color=INK_SOFT, spacing=6)

    cv.save(FIG / "fig8_iterations", dpi=600, pdf=True)
    print("Saved fig8_iterations")
