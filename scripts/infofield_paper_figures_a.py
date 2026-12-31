#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Figures 1-3 (concept, framework, field & manifold geometry) for MIF-ARM."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "python"), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_infofield_bc_study as drv  # noqa: E402
from infofield_paper_render import (  # noqa: E402
    BLUE, BLUE_DARK, BLUE_LIGHT, BORDER, CORAL, GREY, GREY_LIGHT, GREY_MID, INK, INK_SOFT,
    ORANGE, ORANGE_DARK, ORANGE_LIGHT, PANEL_BG, PURPLE, TEAL, TEAL_DARK, TEAL_LIGHT, WHITE,
    Axes, Canvas, draw_colorbar, heatmap_panel, mix, render_cell_3d, cmap,
)
from sim import arm_feasible, meas_infofield, mif_arm_planner as mp, scan_metrology  # noqa: E402

DATA = ROOT / "paper" / "infofield_mif_arm" / "data"
FIG = ROOT / "paper" / "infofield_mif_arm" / "figures"


def get_flange_scene() -> Dict[str, Any]:
    cache = DATA / "demo_scene_flange.json"
    Vw, T = drv.load_part("flange", drv.ARM_CONFIGS["i10"][1])
    urdf_rel, place_mm, table_z = drv.ARM_CONFIGS["i10"]
    arm = arm_feasible.ArmModel(str(ROOT / urdf_rel), min_table_clearance_mm=15.0)
    arm.attach_workpiece(Vw, T, table_z_mm=table_z)
    met = scan_metrology.ScanMetrology(
        Vw, T, config=scan_metrology.MetrologyConfig(table_z_mm=table_z, rho_mode="uniform"),
        n_probes=3000, n_reference=5000, seed=20261231,
    )
    center = (Vw.min(0) + Vw.max(0)) * 0.5
    params = mp.PlanParams(max_views=10)
    planner = mp.MifArmPlanner(vertices_mm=Vw, triangles=T, arm=arm, met=met, params=params, workpiece_center_mm=center)

    # Inner trace for visualisation on step-0 field.
    rel0 = planner.task_prior.copy()
    mf0 = meas_infofield.condition_meas_field(planner.scene, planner.unit_normals, rel0, planner.field_params)
    lo, hi = Vw.min(0), Vw.max(0)
    radius = float(np.linalg.norm(hi - lo)) * 0.5
    span = max(radius + 200.0, 1.3 * params.standoff_mm)
    bounds = np.array([
        [planner.center[0] - span, planner.center[0] + span],
        [planner.center[1] - span, planner.center[1] + span],
        [max(lo[2] + 40.0, planner.center[2] - 200.0), hi[2] + span],
    ], dtype=float)
    cand_xa, shortlist = planner._legacy_pool_and_shortlist(mf0, bounds, planner.center, 0)
    q_init = arm.clamp(np.array([0.0, -0.6, 1.4, 0.0, 1.0, 0.0]))
    q_prev2 = q_init
    stage1 = []
    for ic in shortlist:
        xc, ac = cand_xa[ic]
        q0, ok, _pe, _ae = arm.ik(xc, ac, seed=q_init, check_collision=False)
        if not ok:
            continue
        qe = arm.clamp(q0, params.joint_margin_rad)
        if not arm.feasible(qe):
            continue
        pos, axis, _, _ = arm.sensor_state(qe)
        jv, _, _ = meas_infofield.value_and_gradient(pos, axis, mf0)
        obs = met.probe_observation(pos, axis, planner.points, planner.normals, reflectance_override=met.cfg.reflectance)
        dq = qe - q_init
        stage1.append({
            "q": qe, "pos": pos, "axis": axis, "j": float(jv),
            "gain_eff": planner._precision_gain(obs, np.zeros(len(planner.points))),
            "travel_q2": float(np.dot(dq, dq)),
            "smooth": float(np.sum((qe - 2 * q_init + q_prev2) ** 2)),
        })
    stage1.sort(key=lambda r: -r["gain_eff"])
    ljs = [math.log(max(r["j"], 1e-12) / 1e-3) for r in stage1]
    lj_min0, lj_span0 = min(ljs), max(max(ljs) - min(ljs), 1e-9)

    def outer_s(rec, pos_j):
        lj = math.log(max(pos_j, 1e-12) / 1e-3)
        info_norm = (lj - lj_min0) / lj_span0
        return params.w_cov * rec["gain_eff"] + params.w_info * info_norm - params.lambda_move * rec["travel_q2"] / params.travel_ref_rad2 - params.lambda_smooth * rec["smooth"] / params.smooth_ref_rad2

    traces = []
    for r in stage1[:3]:
        _ql, st = planner._refine_on_manifold(r["q"], mf0, q_init, planner.center)
        traces.append((r, st["trace"]))
    # Choose the longest non-degenerate trace for visual clarity.
    r_best, trace = max(traces, key=lambda z: len(z[1]))
    trace_pos, trace_logj, trace_outer, trace_travel = [], [], [], []
    for q_t, j_t in trace:
        pos_t, ax_t, _, _ = arm.sensor_state(q_t)
        obs_t = met.probe_observation(pos_t, ax_t, planner.points, planner.normals, reflectance_override=met.cfg.reflectance)
        dq_t = q_t - q_init
        rec_t = {
            "gain_eff": planner._precision_gain(obs_t, np.zeros(len(planner.points))),
            "travel_q2": float(np.dot(dq_t, dq_t)),
            "smooth": float(np.sum((q_t - 2 * q_init + q_prev2) ** 2)),
        }
        trace_pos.append(pos_t.tolist())
        trace_logj.append(float(np.log10(max(j_t, 1e-12))))
        trace_outer.append(float(outer_s(rec_t, j_t)))
        trace_travel.append(float(np.linalg.norm(dq_t)))

    out = planner.plan("mif_default")
    data = {
        "positions_mm": [p.tolist() for p in out.positions_mm],
        "axes": [a.tolist() for a in out.axes],
        "q_list": [q.tolist() for q in out.q_list],
        "stats": {k: v for k, v in out.stats.items() if isinstance(v, (int, float, str))},
        "plan_time_s": out.plan_time_s,
        "trace_pos": trace_pos,
        "trace_logj": trace_logj,
        "trace_outer": trace_outer,
        "trace_travel": trace_travel,
        "trace_feasible": [bool(arm.feasible(np.array(q_t))) for q_t, _j in trace],
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {
        "data": data, "Vw": Vw, "T": T, "arm": arm, "met": met, "planner": planner,
        "mf0": mf0, "bounds": bounds, "center": center,
    }


# ---------------------------------------------------------------------------
# Figure 1: System concept (a) cell + constraints, (b) measurement response
# ---------------------------------------------------------------------------
def make_fig1(scene: Dict[str, Any]) -> None:
    cv = Canvas(2100, 1340, scale=2)
    Vw, T, arm, met, data = scene["Vw"], scene["T"], scene["arm"], scene["met"], scene["data"]
    pos = np.array(data["positions_mm"])
    axs = np.array(data["axes"])
    qs = np.array(data["q_list"])

    # (a) left panel
    cv.panel_tag(40, 24, "(a)", "Robot-structured-light cell and joint-space feasibility")
    # Pick 3 well-separated frusta indices.
    p0 = 0
    d1 = np.linalg.norm(pos - pos[p0], axis=1)
    p1 = int(np.argmax(d1))
    d2 = np.minimum(np.linalg.norm(pos - pos[p0], axis=1), np.linalg.norm(pos - pos[p1], axis=1))
    p2 = int(np.argmax(d2))
    picks = [p0, p1, p2]
    mcam = render_cell_3d(
        cv, (30, 90, 1060, 860), arm=arm, q=qs[0], workpiece_V=Vw, workpiece_T=T,
        view_positions=pos, view_axes=axs, frustum_indices=picks,
        cam_eye=(-850.0, -1680.0, 1280.0), cam_target=(350.0, 0.0, 370.0), fov_deg=33.0,
        workpiece_color="#8FB8D4",
    )
    # Feasibility card below the 3D render (never occludes robot geometry).
    cv.box(40, 878, 1050, 1235, fill=WHITE, outline=TEAL, width=3, radius=12)
    cv.box(40, 878, 1050, 930, fill=TEAL, outline=TEAL, radius=10)
    cv.text(65, 904, "Joint-space feasibility set q in C (enforced for every executed view)", size=27, bold=True, color=WHITE, anchor="lm")
    left_lines = [
        "Joint limits:  |qᵢ| ≤ π rad",
        "Singularity gate:  σ_min(J_p) ≥ 50 mm/rad",
        "IK tolerance:  ≤ 2 mm position, ≤ 0.06 rad",
    ]
    right_lines = [
        "Workpiece mesh clearance:  ≥ 45 mm",
        "Table clearance (shoulder→sensor):  ≥ 15 mm",
        "Support plane height:  z_table = 60 mm",
    ]
    for i, (s_l, s_r) in enumerate(zip(left_lines, right_lines)):
        cv.text(65, 968 + i * 56, s_l, size=25, color=INK, anchor="lm")
        cv.text(555, 968 + i * 56, s_r, size=25, color=INK, anchor="lm")
    cv.text(65, 1142, "Pyramids: 3 representative FOV frusta; orange polyline: station sequence.\nNumbered dots: selected optical centres (order of execution).",
            size=22, color=INK_SOFT, anchor="lm", spacing=8)
    cv.text(830, 815, "Support table (z = 60 mm)", size=24, bold=True, color=BLUE_DARK, anchor="mm")

    # (b) right panel: incidence/distance/reflectance response
    cv.panel_tag(1120, 24, "(b)", "Why geometric visibility ≠ measurement quality")
    ax = Axes(
        cv, (1230, 150, 2040, 690), (0.0, 80.0), (0.0, 1.05),
        xlabel="Surface incidence angle η (deg)", ylabel="Smooth quality factor q(η, ρ)",
        xticks=[0, 15, 30, 45, 60, 75], yticks=[0.0, 0.25, 0.5, 0.75, 1.0],
        xfmt="{:.0f}", yfmt="{:.2f}", tick_size=25, label_size=28, xlabel_offset=64,
    )
    ang = np.linspace(0.0, 80.0, 400)
    params = meas_infofield.MeasFieldParams(mode="measurement")
    def s_inc(a_deg, k=18.0):
        eta = np.cos(np.radians(a_deg))
        z = k * (eta - math.cos(math.radians(45.0)))
        return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
    # At working distance 490 mm, near/far sigmoids ~1; show rho-scaled response.
    ax.plot(ang, s_inc(ang), color=TEAL, width=6)
    ax.plot(ang, 0.45 * s_inc(ang), color=ORANGE, width=5, dash=(10, 6))
    ax.plot([0, 45], [0.88, 0.88], color=GREY, width=4, dash=(6, 6))
    ax.plot([45, 45], [0.0, 0.88], color=GREY, width=4, dash=(6, 6))
    ax.plot([45, 80], [0.0, 0.0], color=GREY, width=5)
    ax.cv.line([(ax.x(45), ax.y(0)), (ax.x(45), ax.y(1.0))], color=CORAL, width=3, dash=(6, 6))
    ax.cv.text(ax.x(49), ax.y(0.42), "Hard FOV/incidence\ncut-off (45°)", size=24, color=CORAL, anchor="lm")
    ax.cv.legend(1650, 168, [
        ("MIF: nominal ρ = 0.85", TEAL, "line"),
        ("MIF: dark patch ρ = 0.38", ORANGE, "dash"),
        ("Binary visibility gate", GREY, "line"),
    ], size=23, ncol=1, col_w=380, row_h=42)

    # Lower right: distance & FOV response explanation card with mini curves of q vs standoff.
    ax2 = Axes(
        cv, (1230, 865, 2040, 1165), (250.0, 780.0), (0.0, 1.05),
        xlabel="Standoff distance r (mm)", ylabel="Distance window s_near·s_far",
        xticks=[250, 350, 490, 650, 780], yticks=[0.0, 0.5, 1.0],
        xfmt="{:.0f}", yfmt="{:.1f}", tick_size=24, label_size=27, xlabel_offset=62,
    )
    rr = np.linspace(250, 780, 400)
    sn = 1.0 / (1.0 + np.exp(-0.05 * (rr - 350.0)))
    sf = 1.0 / (1.0 + np.exp(-0.05 * (650.0 - rr)))
    ax2.plot(rr, sn * sf, color=BLUE, width=6)
    ax2.cv.box(ax2.x(350), ax2.y(1.02), ax2.x(650), ax2.y(0.0), fill=None, outline=BLUE_DARK, width=2)
    ax2.cv.text(ax2.x(490), ax2.y(0.52), "Nominal working\ndistance 490 mm", size=23, color=BLUE_DARK, anchor="mm")

    FIG.mkdir(parents=True, exist_ok=True)
    cv.save(FIG / "fig1_concept", dpi=600, pdf=True)
    print("Saved fig1_concept")


# ---------------------------------------------------------------------------
# Figure 2: Three-step framework architecture (Zhang et al. OLT Fig. 4 layout style)
# ---------------------------------------------------------------------------
def make_fig2(scene: Dict[str, Any]) -> None:
    cv = Canvas(2100, 1380, scale=2)
    Vw, T, arm, data = scene["Vw"], scene["T"], scene["arm"], scene["data"]
    pos = np.array(data["positions_mm"])
    axs = np.array(data["axes"])
    qs = np.array(data["q_list"])

    # Column geometry: 3 columns, each width ~660, gap 40.
    cols = [(30, 680), (720, 1370), (1410, 2060)]
    titles = [
        "Step 1: Measurement-Aware Information Field",
        "Step 2: Manifold-Constrained Optimisation",
        "Step 3: Active Measurement Closed Loop",
    ]
    subcols = [(TEAL, TEAL_LIGHT, BORDER), (BLUE_DARK, BLUE_LIGHT, "#BFD7EE"), (ORANGE_DARK, ORANGE_LIGHT, "#F2D2B0")]

    for (x0, x1), title, (tc, bg, bd) in zip(cols, titles, subcols):
        cv.box(x0, 24, x1, 1320, fill=PANEL_BG, outline=bd, width=3, radius=10)
        cv.box(x0, 24, x1, 92, fill=tc, outline=tc, radius=8)
        cv.text((x0 + x1) / 2, 58, title, size=28, bold=True, color=WHITE, anchor="mm")
        # Sub-card 1 header
        cv.box(x0 + 18, 108, x1 - 18, 142, fill=bg, outline=bd, width=2, radius=6)
        cv.text((x0 + x1) / 2, 125, ["Surface unit field model", "Feasible candidate binding", "Observation-driven belief"][cols.index((x0, x1))],
                size=26, bold=True, color=tc, anchor="mm")

    # Column 1 contents: 3D render + equations.
    render_cell_3d(cv, (48, 152, 662, 500), arm=arm, q=qs[0], workpiece_V=Vw, workpiece_T=T,
                   view_positions=pos, view_axes=axs, frustum_indices=[0, 3],
                   cam_eye=(-820, -1560, 1160), cam_target=(350, 0, 350), fov_deg=33.0, workpiece_color="#8FB8D4", show_markers=False)
    cv.box(48, 515, 662, 780, fill=WHITE, outline=BORDER, width=2, radius=8)
    cv.text(66, 542, "PCA unit partition + 4th-order SH response", size=25, bold=True, color=TEAL_DARK)
    cv.text(66, 586, "Gaussian occupancy along ray → transmittance T_u(x)", size=23, color=INK)
    cv.text(66, 634, "T_u(x) = exp[-τ/(1 + (τ/τ0)^p)^(1/p)]", size=24, serif=True, italic=True, color=BLUE_DARK)
    cv.text(66, 686, "Smooth quality modulation q(x, a):", size=23, bold=True, color=TEAL_DARK)
    cv.text(66, 726, "q = ρ · S(η) · D(r) · F(a)", size=25, serif=True, italic=True, color=INK)
    cv.text(66, 764, "(S: incidence, D: DOF window, F: FOV cosine)", size=21, italic=True, color=GREY)

    cv.box(48, 796, 662, 826, fill=TEAL_LIGHT, radius=4)
    cv.box(48, 796, 662, 1260, fill=WHITE, outline=BORDER, width=2, radius=8)
    cv.text(66, 826, "Measurement information field", size=25, bold=True, color=TEAL_DARK)
    cv.text(355, 892, "J(x, a) = (1/c) Σ_u T_u(x) · Φ(raw_u · q_u)", size=27, serif=True, italic=True, color=TEAL_DARK, anchor="mm")
    cv.text(66, 950, "Task-only upstream field:  q = 1", size=23, color=GREY)
    cv.text(66, 996, "Measurement field:  incidence, DOF, FOV & ρ enter", size=23, color=INK)
    cv.text(66, 1036, "the differentiable objective (ablation anchor).", size=23, color=INK)
    cv.box(66, 1080, 644, 1234, fill=PANEL_BG, outline=BORDER, width=2, radius=8)
    cv.text(84, 1110, "Prior-free vs. modelled feedback separation:\npredictive gain uses nominal prior ρ = 0.85;\nphysical execution uses true local ρ.", size=22, color=INK_SOFT, spacing=8)

    # Plus connector between col1 and col2.
    cv.circle(700, 680, 22, fill=TEAL, outline=WHITE, width=3)
    cv.text(700, 680, "+", size=34, bold=True, color=WHITE, anchor="mm")

    # Column 2 contents: flow of manifold planning.
    cv.box(738, 152, 1352, 368, fill=WHITE, outline=BORDER, width=2, radius=8)
    cv.text(756, 178, "Candidate pool (multi-channel proposals)", size=25, bold=True, color=BLUE_DARK)
    cv.text(756, 222, "• Free-space MIF gradient ascent + ring look-at grid\n• NMS deduplication (40 mm / 12°)\n• Warm-start IK (previous q) + 5 fixed URDF seeds",
            size=22, color=INK, spacing=8)

    cv.arrow(1045, 370, 1045, 402, color=BLUE_DARK, width=5)
    cv.box(738, 404, 1352, 594, fill=BLUE_LIGHT, outline=BLUE, width=2, radius=8)
    cv.text(756, 432, "Feasibility gate on q = IK(x, a)", size=25, bold=True, color=BLUE_DARK)
    cv.text(756, 476, "Reject if any of: limits | singular (σ_min < 50) |\nworkpiece collision (< 45 mm) | table (< 15 mm)",
            size=22, color=INK, spacing=8)

    cv.arrow(1045, 596, 1045, 626, color=BLUE_DARK, width=5)
    cv.box(738, 628, 1352, 848, fill=WHITE, outline=BLUE, width=2, radius=8)
    cv.text(756, 656, "Inner loop: projected log J ascent on q", size=25, bold=True, color=BLUE_DARK)
    cv.text(756, 700, "g_q = J_p^T grad_x log J + J_a^T grad_a log J\nBacktracking step with feasibility projection\nRecord trace; sample ≤ 5 checkpoints (incl. q0)",
            size=22, serif=False, color=INK, spacing=8)

    cv.arrow(1045, 850, 1045, 880, color=BLUE_DARK, width=5)
    cv.box(738, 882, 1352, 1126, fill=BLUE_LIGHT, outline=BLUE_DARK, width=3, radius=8)
    cv.text(756, 910, "Outer score (fixed pre-refinement scale)", size=25, bold=True, color=BLUE_DARK)
    cv.text(1045, 972, "S = w_cov·gain_eff + w_info·Ī - λ_m·Δq² - λ_s·Δ²q²",
            size=25, serif=True, italic=True, color=INK, anchor="mm")
    cv.text(756, 1024, "Keep checkpoint with highest S (never worse than q0)", size=22, bold=True, color=TEAL_DARK)
    cv.text(756, 1068, "gain_eff blends survival gain with relative precision", size=21, color=INK_SOFT)

    cv.box(738, 1146, 1352, 1296, fill=WHITE, outline=BLUE, width=2, radius=8)
    cv.text(1045, 1180, "Greedy sequence selection (t = 1 … K_max)", size=24, bold=True, color=BLUE_DARK, anchor="ma")
    cv.text(1045, 1232, "Monotone outer acceptance + joint travel damping", size=22, color=INK, anchor="ma")

    # Plus connector between col2 and col3.
    cv.circle(1390, 680, 22, fill=ORANGE_DARK, outline=WHITE, width=3)
    cv.text(1390, 680, "+", size=34, bold=True, color=WHITE, anchor="mm")

    # Column 3 contents: execution + Gaussian prior + belief update + mini render of measured subset.
    cv.box(1428, 152, 2042, 330, fill=WHITE, outline=BORDER, width=2, radius=8)
    cv.text(1446, 180, "Physical scan at selected pose q*", size=25, bold=True, color=ORANGE_DARK)
    cv.text(1446, 224, "Survival drawn from local reflectance ρ(x)\n(unknown spatial dark patches included)", size=22, color=INK, spacing=8)

    cv.arrow(1735, 332, 1735, 360, color=ORANGE_DARK, width=5)
    cv.box(1428, 362, 2042, 616, fill=ORANGE_LIGHT, outline=ORANGE, width=2, radius=8)
    cv.text(1446, 390, "Anisotropic Gaussian observation prior", size=25, bold=True, color=ORANGE_DARK)
    cv.text(1446, 434, "Measured points → flattened splats (PCA normals)\nBandwidth b_w = 45 mm → local overlap conf_gs(x)\nGaussianSplatScene orientation & scale encoding",
            size=22, color=INK, spacing=8)

    cv.arrow(1735, 618, 1735, 646, color=ORANGE_DARK, width=5)
    cv.box(1428, 648, 2042, 912, fill=WHITE, outline=ORANGE, width=2, radius=8)
    cv.text(1446, 676, "Task relevance belief update", size=25, bold=True, color=ORANGE_DARK)
    cv.text(1735, 744, "rel(x) = prior(x)·(1 - C_cov(x))^γ_c\n       × [(1 - conf_gs(x))^γ_gs + 0.05]",
            size=25, serif=True, italic=True, color=INK, anchor="mm", align="center")
    cv.text(1446, 834, "γ_c = γ_gs = 1,  ε0 = 0.05; cov from modelled\nsurvival union (or observed/hybrid in ablation)",
            size=22, color=INK_SOFT, spacing=8)

    # Small 3D render at bottom right showing later robot pose & trajectory.
    render_cell_3d(cv, (1428, 928, 2042, 1296), arm=arm, q=qs[-1], workpiece_V=Vw, workpiece_T=T,
                   view_positions=pos, view_axes=axs, frustum_indices=[len(pos) - 1],
                   cam_eye=(-820, -1560, 1160), cam_target=(350, 0, 350), fov_deg=33.0, workpiece_color="#C9DCE8", show_markers=False)

    # Feedback return arrow along bottom from Step 3 to Step 1.
    cv.poly_arrow([(1735, 1322), (1735, 1350), (355, 1350), (355, 1324)], color=ORANGE_DARK, width=5, head=20)
    cv.box(800, 1330, 1300, 1372, fill=WHITE, outline=ORANGE_DARK, width=2, radius=10)
    cv.text(1050, 1351, "Re-condition MIF field (next iteration t + 1)", size=24, bold=True, color=ORANGE_DARK, anchor="mm")

    cv.save(FIG / "fig2_framework", dpi=600, pdf=True)
    print("Saved fig2_framework")


# ---------------------------------------------------------------------------
# Figure 3: Field slices and manifold path trace
# ---------------------------------------------------------------------------
def _contour_segments(vals: np.ndarray, level: float):
    """Marching-squares line segments on grid (rows = z from bottom, cols = x)."""
    segs = []
    nz, nx = vals.shape
    for j in range(nz - 1):
        for i in range(nx - 1):
            v = [vals[j, i], vals[j, i + 1], vals[j + 1, i + 1], vals[j + 1, i]]
            idx = [k for k in range(4) if v[k] < level]
            n_in = len(idx)
            if n_in == 0 or n_in == 4:
                continue
            # Edges: 0 bottom (0-1), 1 right (1-2), 2 top (3-2), 3 left (0-3)
            def interp(a, b):
                t = (level - v[a]) / (v[b] - v[a]) if abs(v[b] - v[a]) > 1e-12 else 0.5
                return t, a
            corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            ep = []
            edge_pairs = [(0, 1), (1, 2), (2, 3), (3, 0)]
            for a, b in edge_pairs:
                if (v[a] < level) != (v[b] < level):
                    t = (level - v[a]) / (v[b] - v[a])
                    gx = corners[a][0] + t * (corners[b][0] - corners[a][0])
                    gz = corners[a][1] + t * (corners[b][1] - corners[a][1])
                    ep.append((gx, gz))
            if len(ep) == 2:
                segs.append((ep[0], ep[1], i, j))
            elif len(ep) == 4:
                segs.append((ep[0], ep[1], i, j))
                segs.append((ep[2], ep[3], i, j))
    return segs


def make_fig3(scene: Dict[str, Any]) -> None:
    cv = Canvas(2100, 1620, scale=2)
    mf_m = scene["mf0"]
    planner = scene["planner"]
    fp_t = replace(mf_m.params, mode="task_only")
    mf_t = meas_infofield.condition_meas_field(planner.scene, planner.unit_normals, planner.task_prior, fp_t)
    Vw, T, center = scene["Vw"], scene["T"], scene["center"]

    xs = np.linspace(100.0, 1100.0, 180)
    zs = np.linspace(80.0, 1100.0, 140)
    X, Z = np.meshgrid(xs, zs)
    grid_pts = np.column_stack([X.ravel(), np.full(X.size, center[1]), Z.ravel()])
    lo, hi = Vw.min(0), Vw.max(0)
    excl_r = max(float(np.linalg.norm(hi - lo)) * 0.5 + 60.0, 0.75 * 490.0)
    dist_c = np.linalg.norm(grid_pts - center[None, :], axis=1)
    below = grid_pts[:, 2] <= 75.0
    valid = (~below.reshape(Z.shape)) & (dist_c.reshape(Z.shape) >= excl_r)

    scores_m = meas_infofield.field_scores(mf_m, grid_pts, axis=None)
    scores_t = meas_infofield.field_scores(mf_t, grid_pts, axis=None)
    lm = np.log10(np.maximum(scores_m.reshape(Z.shape), 1e-12))
    lt = np.log10(np.maximum(scores_t.reshape(Z.shape), 1e-12))
    lm_vmin, lm_vmax = float(np.percentile(lm[valid], 10)), float(np.percentile(lm[valid], 99.0))
    lt_vmin, lt_vmax = float(np.percentile(lt[valid], 10)), float(np.percentile(lt[valid], 99.0))

    # Precompute cross-section line segments at Y = center_y.
    v0, v1, v2 = Vw[T[:, 0]], Vw[T[:, 1]], Vw[T[:, 2]]
    segs_2d = []
    for e_a, e_b in ((v0, v1), (v1, v2), (v2, v0)):
        ya, yb = e_a[:, 1], e_b[:, 1]
        cross = (ya - center[1]) * (yb - center[1]) <= 0
        m_idx = np.flatnonzero(cross)
        for ti in m_idx:
            s = (center[1] - ya[ti]) / (yb[ti] - ya[ti]) if abs(yb[ti] - ya[ti]) > 1e-12 else 0.5
            segs_2d.append(e_a[ti] + s * (e_b[ti] - e_a[ti]))
    # Group per-triangle intersections into segments: easier direct triangle loop on subset of crossing tris.
    cross_tris = []
    yc = center[1]
    for ti in range(len(T)):
        ys_tri = (v0[ti, 1] - yc, v1[ti, 1] - yc, v2[ti, 1] - yc)
        if ys_tri[0] * ys_tri[1] <= 0 and ys_tri[1] * ys_tri[2] <= 0 and ys_tri[0] * ys_tri[2] <= 0:
            continue  # whole triangle on one side
        tri_pts = (v0[ti], v1[ti], v2[ti])
        pts_t = []
        for a, b in ((tri_pts[0], tri_pts[1]), (tri_pts[1], tri_pts[2]), (tri_pts[2], tri_pts[0])):
            if (a[1] - yc) * (b[1] - yc) <= 0 and abs(b[1] - a[1]) > 1e-9:
                t = (yc - a[1]) / (b[1] - a[1])
                pts_t.append(a + t * (b - a))
        if len(pts_t) == 2:
            cross_tris.append((pts_t[0], pts_t[1]))

    specs = [
        ("(a)", "MIF log10 J", lm, lm_vmin, lm_vmax, (120, 125, 600, 665), 624),
        ("(b)", "Task-only log10 J", lt, lt_vmin, lt_vmax, (790, 125, 1270, 665), 1294),
    ]
    for tag, title, larr, lo_v, hi_v, box, cb_x in specs:
        cv.panel_tag(box[0] - 30, 30, tag, title)
        heatmap_panel(cv, box, np.where(valid, larr, lo_v), vmin=lo_v, vmax=hi_v, cmap_kind="teal")
        # Draw valid contours (clipped to valid cells).
        levels = np.linspace(lo_v + 0.2, hi_v - 0.15, 8)
        for lev in levels:
            for p_a, p_b, ci, cj in _contour_segments(larr, float(lev)):
                if not valid[cj, ci]:
                    continue
                xa = box[0] + (xs[0] + p_a[0] / (len(xs) - 1) * (xs[-1] - xs[0]) - 100.0) / 1000.0 * (box[2] - box[0])
                # Simpler direct mapping from grid-index coordinate:
                gx_a = box[0] + (p_a[0] / (len(xs) - 1)) * (box[2] - box[0])
                gz_a = box[3] - (p_a[1] / (len(zs) - 1)) * (box[3] - box[1])
                gx_b = box[0] + (p_b[0] / (len(xs) - 1)) * (box[2] - box[0])
                gz_b = box[3] - (p_b[1] / (len(zs) - 1)) * (box[3] - box[1])
                cv.line([(gx_a, gz_a), (gx_b, gz_b)], color=TEAL_DARK, width=1.5)
        # Grey mask cells for exclusion shell / table margin (drawn crisp).
        for iz in range(len(zs) - 1):
            for ix in range(len(xs) - 1):
                if not valid[iz, ix]:
                    px_a = box[0] + ix / (len(xs) - 1) * (box[2] - box[0])
                    px_b = box[0] + (ix + 1) / (len(xs) - 1) * (box[2] - box[0]) + 0.8
                    py_b = box[3] - iz / (len(zs) - 1) * (box[3] - box[1])
                    py_a = box[3] - (iz + 1) / (len(zs) - 1) * (box[3] - box[1]) - 0.8
                    cv.box(px_a, py_a, px_b, py_b, fill="#DCE2E6")
        # Exclusion shell outline.
        shell_r = excl_r
        th = np.linspace(0.0, math.pi, 200)
        arc_pts = []
        for ang in th:
            wx = center[0] - shell_r * math.cos(ang)
            wz = center[2] + shell_r * math.sin(ang)
            if box[0] <= box[0] + (wx - 100.0) / 1000.0 * (box[2] - box[0]) <= box[2]:
                px = box[0] + (wx - 100.0) / 1000.0 * (box[2] - box[0])
                py = box[3] - (wz - 80.0) / 1020.0 * (box[3] - box[1])
                if py >= box[1]:
                    arc_pts.append((px, py))
        if len(arc_pts) > 2:
            cv.line(arc_pts, color=GREY, width=2.5, dash=(8, 6))
        # Cross-section contour segments.
        for a, b in cross_tris:
            px0 = box[0] + (a[0] - 100.0) / 1000.0 * (box[2] - box[0])
            py0 = box[3] - (a[2] - 80.0) / 1020.0 * (box[3] - box[1])
            px1 = box[0] + (b[0] - 100.0) / 1000.0 * (box[2] - box[0])
            py1 = box[3] - (b[2] - 80.0) / 1020.0 * (box[3] - box[1])
            cv.line([(px0, py0), (px1, py1)], color="#102A38", width=4)
        cv.box(box[0], box[1], box[2], box[3], fill=None, outline=INK, width=2)
        # Axis ticks & labels cleanly spaced.
        for xv in (200, 400, 600, 800, 1000):
            px = box[0] + (xv - 100.0) / 1000.0 * (box[2] - box[0])
            cv.line([(px, box[3]), (px, box[3] + 8)], color=INK, width=2)
            cv.text(px, box[3] + 12, str(xv), size=22, color=INK, anchor="ma")
        cv.text((box[0] + box[2]) / 2, box[3] + 48, "World X (mm)", size=25, bold=True, anchor="ma")
        for zv in (200, 400, 600, 800, 1000):
            py = box[3] - (zv - 80.0) / 1020.0 * (box[3] - box[1])
            cv.text(box[0] - 12, py, str(zv), size=22, color=INK, anchor="rm")
        cv.vtext(box[0] - 62, (box[1] + box[3]) / 2, "World Z (mm)", size=25, bold=True)
        draw_colorbar(cv, (cb_x, box[1], cb_x + 24, box[3]), lo_v, hi_v, cmap_kind="teal",
                      ticks=np.linspace(lo_v, hi_v, 5), label="", fmt="{:.1f}")
        cv.text(cb_x + 12, box[3] + 48, "log10 J", size=22, bold=True, anchor="ma")

    cv.text(60, 752, "Contours: 8 log-spaced levels. Dashed arc / grey zone: planner exclusion shell (radius "
            + f"{excl_r:.0f} mm) and below-table margin. Dark outline: workpiece cross-section at Y = {center[1]:.0f} mm.",
            size=23, color=INK_SOFT)

    # (c) Zoomed inner trace in workspace XZ.
    cv.panel_tag(1420, 30, "(c)", "Inner path in workspace")
    tpos = np.array(scene["data"]["trace_pos"])
    tlog = np.array(scene["data"]["trace_logj"])
    tout = np.array(scene["data"]["trace_outer"])
    tx_min, tx_max = float(tpos[:, 0].min()), float(tpos[:, 0].max())
    tz_min, tz_max = float(tpos[:, 2].min()), float(tpos[:, 2].max())
    x0l, x1l = tx_min - 60.0, tx_max + 135.0
    y0l, y1l = tz_min - 40.0, tz_max + 75.0
    xt_c = [float(round(v / 10.0) * 10) for v in (x0l + 10, 0.5 * (x0l + x1l), x1l - 10)]
    yt_c = [float(round(v / 10.0) * 10) for v in (y0l + 10, 0.5 * (y0l + y1l), y1l - 10)]
    axc = Axes(cv, (1520, 130, 2050, 665), (x0l, x1l), (y0l, y1l),
               xlabel="Optical centre X (mm)", ylabel="Z (mm)",
               xticks=xt_c, yticks=yt_c,
               xfmt="{:.0f}", yfmt="{:.0f}", tick_size=22, label_size=24, xlabel_offset=58, ylabel_offset=98)
    trace_pts = [(axc.x(p[0]), axc.y(p[2])) for p in tpos]
    axc.cv.line(trace_pts, color=TEAL, width=6)
    best_i = int(np.argmax(tout))
    for i, (px, py) in enumerate(trace_pts):
        if i in (0, best_i, len(trace_pts) - 1):
            continue
        axc.cv.circle(px, py, 6, fill=WHITE, outline=TEAL_DARK, width=3)
    axc.cv.circle(trace_pts[0][0], trace_pts[0][1], 11, fill=TEAL, outline=WHITE, width=2)
    axc.cv.circle(trace_pts[-1][0], trace_pts[-1][1], 11, fill=BLUE, outline=WHITE, width=2)
    axc.cv.marker(axc.x(tpos[best_i][0]), axc.y(tpos[best_i][2]), "star", size=16, fill=CORAL)
    # Non-overlapping labels placed with offsets.
    axc.cv.text(trace_pts[0][0] + 18, trace_pts[0][1] + 14, "start q(0)", size=21, bold=True, color=TEAL_DARK, anchor="lm")
    axc.cv.text(trace_pts[-1][0] + 30, trace_pts[-1][1] - 34, "end of log-J ascent", size=21, bold=True, color=BLUE_DARK, anchor="mb")
    lbl_star = "max S (selected)"
    lx1, ly1 = axc.x1 - 16, axc.y0 + 26
    tw_s = axc.cv.text_width(lbl_star, 21, True)
    axc.cv.text(lx1 - tw_s, ly1, lbl_star, size=21, bold=True, color=CORAL, anchor="la")
    axc.cv.arrow(lx1 - tw_s + 12, ly1 + 36, axc.x(tpos[best_i][0]) + 14, axc.y(tpos[best_i][2]) - 12, color=CORAL, width=2.5, head=12)
    # Arrow toward workpiece centre (off to bottom-left/bottom).
    mid = axc.px(0.5 * (x0l + x1l), 0.5 * (y0l + y1l))
    cv.poly_arrow([(axc.x0 + 30, axc.y( y0l + (y1l - y0l) * 0.16)), (axc.x0 + 95, axc.y(y0l + (y1l - y0l) * 0.06))], color=BLUE_DARK, width=3, head=14)
    cv.text(axc.x0 + 14, axc.y(y0l + (y1l - y0l) * 0.16) - 32, "toward part", size=20, color=BLUE_DARK)

    # Bottom (d): normalised log10 J and outer score S along trace steps.
    cv.panel_tag(40, 835, "(d)", "Trace objectives along inner steps")
    axd = Axes(cv, (180, 1000, 930, 1395), (-0.5, max(8, len(tlog) - 0.5)), (-0.05, 1.10),
               xlabel="Accepted inner step index k", ylabel="Normalised value",
               xticks=[0, 4, 8, 12, 16] if len(tlog) > 16 else list(range(0, len(tlog), 3)),
               yticks=[0.0, 0.25, 0.5, 0.75, 1.0], xfmt="{:.0f}", yfmt="{:.2f}", tick_size=24, label_size=28,
               xlabel_offset=62, ylabel_offset=104)
    steps = np.arange(len(tlog), dtype=float)
    lj_n = (tlog - tlog.min()) / max(tlog.max() - tlog.min(), 1e-12)
    so_n = (tout - tout.min()) / max(tout.max() - tout.min(), 1e-12)
    axd.plot(steps, lj_n, color=BLUE, width=5)
    axd.plot(steps, so_n, color=TEAL, width=6)
    for i in np.linspace(0, len(steps) - 1, 5).round().astype(int):
        axd.cv.line([(axd.x(steps[i]), axd.y(0)), (axd.x(steps[i]), axd.y(1.0))], color=GREY_MID, width=2, dash=(5, 6))
    axd.cv.marker(axd.x(steps[best_i]), axd.y(so_n[best_i]), "star", size=16, fill=CORAL)
    # Legend in empty lower-right quadrant of the plot.
    leg_x, leg_y = axd.x(8.2 if len(steps) > 10 else 5.5), axd.y(0.52)
    axd.cv.box(leg_x - 20, leg_y - 32, axd.x1 - 16, axd.y(0.06), fill=WHITE, outline=BORDER, width=2, radius=8)
    axd.cv.legend(leg_x, leg_y - 22, [("log10 J_MIF (normalised)", BLUE, "line"), ("Outer score S (fixed scale)", TEAL, "line"), ("Selected max-S checkpoint", CORAL, "star")],
                  size=22, ncol=1, col_w=480, row_h=40)
    cv.text(120, 1512, f"log-J end gain: {(10**tlog[-1]/10**tlog[0]-1)*100:+.1f}%; q(0) is a checkpoint -> S never drops.",
            size=23, color=INK_SOFT)

    cv.panel_tag(1010, 835, "(e)", "Full 10-view sequence on AUBO i10")
    pos = np.array(scene["data"]["positions_mm"])
    axs = np.array(scene["data"]["axes"])
    qs = np.array(scene["data"]["q_list"])
    render_cell_3d(cv, (1010, 910, 2060, 1490), arm=scene["arm"], q=qs[0], workpiece_V=Vw, workpiece_T=T,
                   view_positions=pos, view_axes=axs, frustum_indices=[0, 4, 8],
                   cam_eye=(-900, -1780, 1380), cam_target=(350, 0, 380), fov_deg=32.0, workpiece_color="#8FB8D4")
    cv.box(1030, 1470, 2040, 1555, fill=WHITE, outline=BORDER, width=2, radius=8)
    cv.text(1050, 1512, f"Selected views: {len(pos)}  |  Mean inner log-J gain: {scene['data']['stats'].get('mean_j_gain_inner_pct', 0):.1f}%  |  0 infeasible / below-table views",
            size=23, color=INK, anchor="lm")

    cv.save(FIG / "fig3_field_manifold", dpi=600, pdf=True)
    print("Saved fig3_field_manifold")
