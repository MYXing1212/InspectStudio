#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Supplementary Information blocks (Tables S1--S21) for the Round-2 MIF-ARM manuscript.

Table numbers are fixed and sequential by construction; every value is generated
programmatically from frozen parameters, raw Round-2 result JSON/NPZ files and the
part metadata loader so that Supplementary Information matches the main text.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List

import numpy as np

from paper_manuscript_lib import H, P, ITEMS, TAB
from paper_manuscript_v2_content import V2Ctx, ORDER10, NICE_M, DEV_PARTS, HOLD_PARTS, _ci_str, fsci
from analyze_infofield_v2_rounds import holm_adjust, budget_curve_table


def build_supplementary_v2(c: V2Ctx) -> List[dict]:
    B: List[dict] = []
    B.append(P(
        "This supplementary document accompanies the manuscript *Coverage–travel trade-offs of measurement-aware viewpoint "
        "planning for robot-mounted structured-light inspection: a controlled simulation study*. All values are generated "
        "programmatically from the archived simulation artefacts (`round_22.json`--`round_41.json` and per-probe error arrays "
        "under `data/rounds_v2/`), the frozen parameter file `frozen_params_v2.json` and mesh/placement metadata, so they agree "
        "numerically with the main manuscript. Development-stage mechanism comparisons use the reference preset (`mif_v2_ref`), "
        "whereas the freezing stage and all subsequent held-out experiments use the frozen configuration (`mif_arm_frozen`). "
        "Archive file names, study-round identifiers (R22--R41) and internal configuration or method keys are retained in the "
        "supplementary tables so that every value can be traced directly to the archived logs; the main text uses descriptive "
        "names. The main-text terminology 'model-based fused uncertainty' refers to the stored metric labelled `gum_std_unc_mm`, "
        "an inverse-variance fused standard uncertainty that follows GUM weighting but excludes Type B components."
    ))

    # ---------------- S1: frozen PlanParams ----------------
    B.append(H(1, "Frozen configuration and integrity digests"))
    from dataclasses import fields
    from sim import mif_arm_planner as mp
    defaults = {f.name: f.default for f in fields(mp.PlanParams)}
    v2ref_desc = {
        "pool_mode": "Multi-standoff pool (legacy = normal shell)",
        "pool_standoffs_mm": "Candidate standoff distances (mm)",
        "pool_max_size": "Maximum verified poses retained in pool",
        "pool_candidate_budget": "Initial IK candidate attempt budget",
        "pool_cone_angles_deg": "Normal-cone half-angles for pool sampling (deg)",
        "pool_target_count": "FPS target points for pool construction",
        "pool_shortlist": "Vectorised pool shortlist before exact outer scoring",
        "pool_min_q_dist": "Minimum joint-space separation between selected pool poses (rad)",
        "fov_profile": "Smooth rectangular FOV gate vs legacy circle cone",
        "flange_basis_field": "Align field image basis to previous flange camera y-axis",
        "use_flange_rcam": "Use true FK flange camera basis R_cam",
        "optimize_roll": "Search roll offsets around optical axis",
        "enable_self_collision": "Enforce non-adjacent capsule self-collision margins",
        "segment_safe": "Enforce interpolated joint-segment safety",
        "segment_steps": "Interior interpolation points checked per segment (11 -> t=j/12)",
        "gs_noisy_obs": "Build Gaussian prior from noisy/dropout point clouds",
        "coverage_state": "Residual coverage state (posterior / observed / model)",
        "belief_prior_mean": "Grid Gaussian prior mean reflectance",
        "belief_prior_sigma": "Grid Gaussian prior reflectance standard deviation",
        "belief_grid_n": "Number of reflectance posterior grid points",
        "use_belief_rho": "Modulate field & gain survival by posterior expected survival",
        "inner_iters": "Maximum accepted inner trust-region ascent steps",
        "inner_step_rad": "Inner manifold step size (rad)",
        "lambda_move_inner": "Inner tether weight to previous configuration",
        "refine_top_k": "Top discrete candidates receiving manifold inner refinement",
        "inner_checkpoints": "Checkpoints along inner trace re-ranked on outer score",
        "w_div": "Weight of D-optimal viewing-direction log-determinant gain",
        "div_mode": "Direction vector used in moment matrix (viewing_dir / normal)",
        "div_reg": "Regularisation trace scaling for log-determinant matrix",
        "move_cost_mode": "Outer motion cost metric (joint or cartesian)",
        "stop_at_target": "Enable early stopping at model target coverage (disabled by default)",
        "max_views": "Maximum budget set per cell (budget = 10 unless swept in the budget study)",
    }
    frows = []
    fp_sorted = sorted(c.fp.items())
    for k, v in fp_sorted:
        vs = json.dumps(v, ensure_ascii=False) if isinstance(v, (list, tuple)) else f"`{v}`" if isinstance(v, str) else f"{v}"
        dv = defaults.get(k, "--")
        dvs = json.dumps(list(dv), ensure_ascii=False) if isinstance(dv, tuple) else f"{dv}"
        diff_mark = " **yes**" if str(v) != str(list(dv) if isinstance(dv, tuple) else dv) else "no"
        frows.append([f"`{k}`", vs, dvs, diff_mark, v2ref_desc.get(k, "PlanParams model/planner parameter")])
    # S1 has 5 columns; keep compact role text.
    B.append(TAB("sp1", "Table S1. Frozen PlanParams dictionary (method `mif_arm_frozen`). Last columns compare against legacy PlanParams defaults (legacy defaults preserve the earlier prototype behaviour; the physical upgrades differ intentionally). Canonical JSON SHA-256 is listed below.",
                 ["Parameter", "Frozen value", "Legacy default", "Differs?", "Role"], frows, align="lllll",
                 note=f"param_sha256 = {c.frozen.get('param_sha256', '--')}; frozen timestamp = {c.frozen.get('frozen_at', '--')} (parameter freezing)."))

    # ---------------- S2: code hashes & determinism ----------------
    crows = []
    for rel, h in sorted((c.frozen.get("code_sha256") or {}).items()):
        crows.append([f"`{rel}`", f"`{h}`"])
    B.append(TAB("sp2", "Table S2. SHA-256 digests of planning, physics, metrology and driver source files recorded at parameter freezing. The driver verifies `param_sha256` before every held-out study.",
                 ["Source file", "SHA-256 at freeze"], crows, align="ll",
                 note=f"Determinism replay: max |Δq| = {c.doc(41)['result']['replay_max_abs_q_diff']:.3e} rad, max metric diff = {c.doc(41)['result']['replay_max_abs_metric_diff']:.3e}."))

    # ---------------- S3: metrology & sensor constants ----------------
    s3rows = [
        ["FOV (horizontal × vertical)", "38.26° × 21.94°", "Smooth rectangular frustum (logistic edge) in `probe_observation`"],
        ["DOF window (mm)", "350 – 650", "Nominal depth of field"],
        ["Max incidence angle", "45°", "Ray-to-normal angle $\\theta$"],
        ["Working distance $d_{\\mathrm{ref}}$", "490 mm", "Reference standoff for intensity & noise scaling"],
        ["Reference reflectance $\\rho_{\\mathrm{nom}}$", "0.85", "Planner prior reflectance (unknown spatial truth differs)"],
        ["n_probes (planner) / n_reference", "3000 / 8000", "Separate surface point samples"],
        ["Feature probe subset", "Top 25% curvature rank", "Normal-dispersion kNN (k=10) angle proxy, percentile=75"],
        ["Nominal dropout weights", "(2.0, -1.2, -2.4, 1.6)", "$(w_0, w_d, w_\\theta, w_I)$ logistic model"],
        ["Spatial reflectance $A_{\\mathrm{dark}}, \\rho_{\\min}$", "0.50, 0.20", "Dark patch depth/min clip; sinusoidal base 0.80, amplitude 0.18"],
        ["Stress dropout weights", "(2.8, -2.0, -5.5, 5.5)", "Steeper intensity/incidence sensitivity"],
        ["Stress $A_{\\mathrm{dark}}, \\rho_{\\min}$", "0.65, 0.12", "Stronger low-reflectance patch"],
        ["Noise $\\sigma_0$ (nom/spat; stress)", "0.030 mm; 0.045 mm", "Base range noise at reference distance and incidence"],
        ["Bias $b_0$ (nom/spat; stress)", "0.040 mm; 0.060 mm", "Oblique-incidence systematic phase bias scale"],
        ["Segment safety check points", "11 interior ($t=j/12$)", "Identical audit for MIF-ARM and all baselines"],
        ["URDF robot models", "AUBO i10 / i7 / i5", "Worktable z = 60 / 40 / 40 mm, base x = 600 / 460 / 330 mm"],
    ]
    B.append(TAB("sp3", "Table S3. Physical sensor, photometric regime and kinematic audit constants used throughout the study.",
                 ["Quantity", "Value", "Description"], s3rows, align="lll"))

    # ---------------- S4-S6: R37 full metrics per regime ----------------
    B.append(H(1, "Extended held-out benchmark tables"))
    for num, reg, title_r in ((4, "nominal", "nominal albedo"), (5, "spatial", "spatial albedo"), (6, "stress", "photometric stress")):
        rows = []
        for m in ORDER10:
            rows.append([
                NICE_M[m],
                c.fmt_ms(37, m, "effective_coverage", reg),
                f"{c.mean_sd(37, m, 'eff_over_geom_ceiling', reg)[0]:.3f}",
                c.fmt_ms(37, m, "feature_effective_coverage", reg),
                c.fmt_ms(37, m, "accuracy_rmse_mm", reg),
                c.fmt_ms(37, m, "gum_std_unc_mm", reg),
                c.fmt_ms(37, m, "joint_travel_rad", reg, nd=2),
                f"{c.mean_sd(37, m, 'view_count', reg)[0]:.2f}",
            ])
        B.append(TAB(f"sp{num}", f"Table S{num}. Full held-out results under {title_r} (6 held-out parts × 5 seeds = 30 runs per method, mean ± SD).",
                     ["Method", "Eff. cov.", "Eff/$U_{\\mathrm{geom}}$", "Feat. eff.", "RMSE (mm)", "Fused $u_c$ (mm)", "Travel (rad)", "Views"],
                     rows, align="lccccccc"))

    # ---------------- S7-S8: per-part breakdown ----------------
    B.append(H(1, "Per-workpiece coverage breakdowns on held-out parts"))
    for num, reg in ((7, "spatial"), (8, "stress")):
        rows = []
        for m in ORDER10:
            vals = [c.part_means(37, m, "effective_coverage", reg)[pt] for pt in HOLD_PARTS]
            rows.append([NICE_M[m]] + [f"{v:.4f}" for v in vals])
        hdr = ["Method", "Fanuc base", "Turntable", "Linear rail", "Battery tray", "Shock tower", "Car door"]
        B.append(TAB(f"sp{num}", f"Table S{num}. Per-workpiece mean effective coverage on the six held-out parts under {reg} regime (5 seeds per cell).",
                     hdr, rows, align="lcccccc"))

    # ---------------- S9: pairwise common-mask RMSE full stats ----------------
    rows9 = []
    for reg in ("nominal", "spatial", "stress"):
        baselines = [m for m in ORDER10 if m != "mif_arm_frozen"]
        holm_map = {}
        raw_ps, names = [], []
        cms = {}
        for m in baselines:
            st = c.cm_rmse(37, "mif_arm_frozen", m, reg)
            cms[m] = st
            raw_ps.append(st["p_raw"])
            names.append(m)
        adj = holm_adjust(raw_ps)
        for m, pa in zip(names, adj):
            st = cms[m]
            rows9.append([
                NICE_M[m], reg,
                f"{st['mean_a']:.4f}", f"{st['mean_b']:.4f}",
                f"{st['mean_diff_a_minus_b']:+.5f}", _ci_str(st, 5),
                f"{pa:.4f}" if pa < 1 else "1.0000",
            ])
    B.append(TAB("sp9", "Table S9. Pairwise common-mask RMSE paired comparison on held-out workpieces. For each (method, part, seed), RMSE is computed only on probes fused by BOTH MIF-ARM and that baseline. Δ = MIF-ARM minus baseline (negative favours MIF-ARM). Holm p adjusts seed-level Wilcoxon over the 9 baselines within each regime.",
                 ["Baseline", "Regime", "MIF cm-RMSE", "Base cm-RMSE", "Δ (mm)", "95% CI (mm)", "Holm p"],
                 rows9, align="lcccccc"))

    # ---------------- S10: extended motion & safety metrics ----------------
    rows10 = []
    for m in ORDER10:
        rr = c.rows(37, method=m, reg="stress")
        st_v = sum(r.get("station_collision_violations", 0) + r.get("station_self_violations", 0) + r.get("station_table_violations", 0) for r in rr)
        in_f = sum(r.get("interp_safety_failures", 0) for r in rr)
        in_t = sum(r.get("interp_safety_checks", 0) for r in rr)
        rows10.append([
            NICE_M[m],
            f"{c.mean_sd(37, m, 'plan_time_s', 'spatial')[0]:.2f}±{c.mean_sd(37, m, 'plan_time_s', 'spatial')[1]:.2f}",
            f"{c.mean_sd(37, m, 'cycle_time_s', 'stress')[0]:.2f}",
            f"{c.mean_sd(37, m, 'joint_smoothness', 'stress')[0]:.4f}",
            f"{c.mean_sd(37, m, 'min_clearance_mm', 'stress')[0]:.1f}",
            f"{st_v}", f"{in_f}/{in_t}",
        ])
    B.append(TAB("sp10", "Table S10. Extended motion, planning-time and safety audit on held-out workpieces (stress regime unless noted).",
                 ["Method", "Plan (s, spat.)", "Cycle (s)", "Smoothness", "Min clr (mm)", "Station viol.", "Interp fail/check"],
                 rows10, align="lcccccc"))

    # ---------------- S11: R25 DEV landscape full ----------------
    B.append(H(1, "Development-stage study tables"))
    r25_ms = ["mif_v2_ref"] + [m for m in ORDER10 if m != "mif_arm_frozen"]
    rows11 = []
    for m in r25_ms:
        rows11.append([
            NICE_M.get(m, m),
            c.fmt_ms(25, m, "effective_coverage", "spatial"),
            c.fmt_ms(25, m, "feature_effective_coverage", "spatial"),
            c.fmt_ms(25, m, "eff_over_geom_ceiling", "spatial"),
            f"{c.mean_sd(25, m, 'effective_coverage', 'stress')[0]:.4f}",
            f"{c.mean_sd(25, m, 'gum_std_unc_mm', 'stress')[0]:.4f}",
            f"{c.mean_sd(25, m, 'joint_travel_rad', 'spatial')[0]:.2f}",
        ])
    B.append(TAB("sp11", "Table S11. Development baseline landscape, mean ± SD on AUBO i10 (6 development parts × 5 seeds).",
                 ["Method", "Eff. (spat.)", "Feat eff. (spat.)", "Eff/$U_{\\mathrm{geom}}$ (spat.)", "Eff. (stress)", "Fused $u_c$ (stress)", "Travel (spat.)"],
                 rows11, align="lcccccc"))

    # ---------------- S12: R22 full ----------------
    r22_ms = ["phys_legacy", "phys_fov_rect", "phys_plus_flange_basis", "phys_plus_rcam",
              "phys_plus_roll", "phys_plus_safety", "phys_full_v2ref"]
    rows12 = []
    for m in r22_ms:
        rows12.append([
            f"`{m}`", c.fmt_ms(22, m, "effective_coverage", "spatial"),
            c.fmt_ms(22, m, "feature_effective_coverage", "spatial"),
            c.fmt_ms(22, m, "accuracy_rmse_mm", "spatial"),
            c.fmt_ms(22, m, "gum_std_unc_mm", "spatial"),
            c.fmt_ms(22, m, "joint_travel_rad", "spatial", nd=2),
            f"{c.mean_sd(22, m, 'plan_time_s', 'spatial')[0]:.1f}",
        ])
    B.append(TAB("sp12", "Table S12. Full physical-consistency cumulative upgrade results on development parts under spatial albedo (5 seeds, mean ± SD).",
                 ["Variant", "Eff. cov.", "Feat. eff.", "RMSE (mm)", "Fused $u_c$ (mm)", "Travel (rad)", "Plan (s)"],
                 rows12, align="lcccccc"))

    # ---------------- S13: R29 Yang thresholds ----------------
    r29_ms = sorted({r["method"] for r in c.rows(29, reg="spatial")})
    # Sort mif_v2_ref last.
    r29_ms = sorted(r29_ms, key=lambda m: (m == "mif_v2_ref", m))
    rows13 = []
    for m in r29_ms:
        rows13.append([
            f"`{m}`",
            f"{c.mean_sd(29, m, 'effective_coverage', 'nominal')[0]:.4f}",
            f"{c.mean_sd(29, m, 'effective_coverage', 'spatial')[0]:.4f}",
            f"{c.mean_sd(29, m, 'view_count', 'spatial')[0]:.2f}",
            f"{c.mean_sd(29, m, 'gum_std_unc_mm', 'spatial')[0]:.4f}",
            f"{c.mean_sd(29, m, 'joint_travel_rad', 'spatial')[0]:.2f}",
            f"{c.mean_sd(29, m, 'plan_time_s', 'spatial')[0]:.1f}",
        ])
    B.append(TAB("sp13", "Table S13. Threshold and stopping sensitivity on development parts under nominal and spatial albedo (3 seeds): Yang degeneracy early-stop under gamma_obs/gamma_ov/gamma_n and weight perturbations, MIF model-target early stopping, MIF reference preset.",
                 ["Variant", "Eff. (nom.)", "Eff. (spat.)", "Views (spat.)", "Fused $u_c$ (spat.)", "Travel (spat.)", "Plan (s)"],
                 rows13, align="lcccccc"))

    # ---------------- S14: R26/R27 extended metric details ----------------
    rows14 = []
    for m in ["cl_open_loop", "cl_model_nominal", "cl_obs_nominal", "belief_post_s025",
              "div_vie_wd0.0", "div_vie_wd0.6", "div_nor_wd0.6"]:
        if not c.rows(26, method=m):
            continue
        rows14.append([
            f"`{m}`", f"{c.mean_sd(26, m, 'eff_over_geom_ceiling', 'spatial')[0]:.3f}",
            c.fmt_ms(26, m, "feature_rmse_mm", "stress"),
            c.fmt_ms(26, m, "accuracy_rmse_mm", "stress"),
            f"{c.mean_sd(26, m, 'prefix_auc_eff', 'stress')[0]:.4f}",
            f"{c.mean_sd(26, m, 'view_count', 'stress')[0]:.2f}",
            f"{c.mean_sd(26, m, 'plan_time_s', 'stress')[0]:.1f}",
        ])
    B.append(TAB("sp14", "Table S14. Extended precision and prefix-AUC metrics for key posterior-feedback belief variants (stress regime, mean ± SD where applicable).",
                 ["Variant", "Eff/$U_{\\mathrm{geom}}$ (spat.)", "Feat RMSE (mm)", "RMSE (mm)", "Prefix AUC eff", "Views", "Plan (s)"],
                 rows14, align="lcccccc"))

    # ---------------- S15: R31-R33 combined ----------------
    rows15 = []
    for tag, ms in (
        ("R31 outer", sorted({r["method"] for r in c.rows(31, reg="stress")})),
        ("R32 inner", sorted({r["method"] for r in c.rows(32, reg="stress")})),
        ("R33 GS prior", sorted({r["method"] for r in c.rows(33, reg="stress")})),
    ):
        for m in ms:
            rows15.append([
                {"R31 outer": "Outer weights", "R32 inner": "Inner trust region", "R33 GS prior": "Gaussian prior"}[tag], f"`{m}`",
                f"{c.mean_sd(31 if tag.startswith('R31') else 32 if tag.startswith('R32') else 33, m, 'effective_coverage', 'spatial')[0]:.4f}",
                f"{c.mean_sd(31 if tag.startswith('R31') else 32 if tag.startswith('R32') else 33, m, 'effective_coverage', 'stress')[0]:.4f}",
                f"{c.mean_sd(31 if tag.startswith('R31') else 32 if tag.startswith('R32') else 33, m, 'gum_std_unc_mm', 'stress')[0]:.4f}",
                f"{c.mean_sd(31 if tag.startswith('R31') else 32 if tag.startswith('R32') else 33, m, 'joint_travel_rad', 'stress')[0]:.2f}",
                f"{c.mean_sd(31 if tag.startswith('R31') else 32 if tag.startswith('R32') else 33, m, 'plan_time_s', 'stress')[0]:.1f}",
            ])
    B.append(TAB("sp15", "Table S15. Combined outer-weight, manifold inner trust-region/roll and Gaussian-prior (field-scale) sweeps on development parts (3 seeds per cell).",
                 ["Study", "Variant", "Eff. (spat.)", "Eff. (stress)", "Fused $u_c$ (stress)", "Travel (stress)", "Plan (s)"],
                 rows15, align="llccccc"))

    # ---------------- S16: cross-arm comparisons ----------------
    rows16 = []
    for a in ("i10", "i7", "i5"):
        # Paired per-arm stats vs MIF on stress effective coverage (Holm across 4 baselines).
        base_ms = [m for m in ("nbv", "visibility_cone", "degeneracy_nbv", "yang_obs_fill") if c.rows(38, method=m, arm=a)]
        raw_ps = [c.paired(38, "mif_arm_frozen", m, "effective_coverage", "stress", hb=True, arm=a)["p_raw"] for m in base_ms]
        adj = holm_adjust(raw_ps) if raw_ps else []
        for m, pa in zip(base_ms, adj):
            st = c.paired(38, "mif_arm_frozen", m, "effective_coverage", "stress", hb=True, arm=a)
            rows16.append([
                a, NICE_M.get(m, m),
                f"{c.mean_sd(38, m, 'effective_coverage', 'spatial', arm=a)[0]:.4f}",
                f"{c.mean_sd(38, m, 'effective_coverage', 'stress', arm=a)[0]:.4f}",
                f"{c.mean_sd(38, m, 'gum_std_unc_mm', 'stress', arm=a)[0]:.4f}",
                f"{st['mean_diff_a_minus_b']:+.4f} {_ci_str(st)}",
                f"{pa:.4f}",
            ])
    B.append(TAB("sp16", "Table S16. Cross-arm baseline comparisons (all 12 parts per arm, 5 seeds): baseline coverages and MIF-minus-baseline paired coverage difference with 95% part-cluster bootstrap CI and Holm-adjusted seed Wilcoxon p on stress coverage.",
                 ["Arm", "Baseline", "Eff (spat.)", "Eff (stress)", "Fused $u_c$ (stress)", "MIF−base Δ [CI]", "Holm p"],
                 rows16, align="llccccc"))

    # ---------------- S17: R35 sensitivity ----------------
    b35 = c.mean_sd(35, "base_candidate", "effective_coverage", "stress")[0]
    rows17 = []
    r35_ms = sorted({r["method"] for r in c.rows(35, reg="stress")}, key=lambda m: (m != "base_candidate", m))
    for m in r35_ms:
        v = c.mean_sd(35, m, "effective_coverage", "stress")[0]
        rows17.append([
            f"`{m}`",
            f"{c.mean_sd(35, m, 'effective_coverage', 'nominal')[0]:.4f}",
            f"{c.mean_sd(35, m, 'effective_coverage', 'spatial')[0]:.4f}",
            f"{v:.4f}", f"{v - b35:+.4f}",
            f"{c.mean_sd(35, m, 'gum_std_unc_mm', 'stress')[0]:.4f}",
            f"{c.mean_sd(35, m, 'joint_travel_rad', 'stress')[0]:.2f}",
        ])
    B.append(TAB("sp17", "Table S17. ±20% one-at-a-time hyperparameter sensitivity on development parts (3 seeds). Δ column is stress effective coverage minus `base_candidate`.",
                 ["Perturbation", "Eff (nom.)", "Eff (spat.)", "Eff (stress)", "Δ stress", "Fused $u_c$ (stress)", "Travel (stress)"],
                 rows17, align="lcccccc"))

    # ---------------- S18: R39 full ablation ----------------
    abl_ms = [m for m in ["abl_full", "abl_no_manifold_inner", "abl_task_only_field", "abl_no_closed_loop",
                          "abl_no_gs_prior", "abl_circle_fov_field", "abl_no_roll_opt", "abl_no_div_diversity",
                          "abl_no_belief_nominal", "abl_obs_cov_instead", "abl_legacy_pool", "abl_no_self_seg_safety"]]
    rows18 = []
    for m in abl_ms:
        rows18.append([
            f"`{m}`",
            c.fmt_ms(39, m, "effective_coverage", "spatial"),
            c.fmt_ms(39, m, "effective_coverage", "stress"),
            c.fmt_ms(39, m, "feature_effective_coverage", "stress"),
            c.fmt_ms(39, m, "accuracy_rmse_mm", "stress"),
            c.fmt_ms(39, m, "gum_std_unc_mm", "stress"),
            c.fmt_ms(39, m, "joint_travel_rad", "stress", nd=2),
        ])
    B.append(TAB("sp18", "Table S18. Full held-out ablation matrix (6 held-out parts × 5 seeds, mean ± SD). fused $u_c$ and RMSE are on surviving fused probes and must be interpreted together with effective coverage.",
                 ["Variant", "Eff. (spat.)", "Eff. (stress)", "Feat eff. (stress)", "RMSE (mm)", "Fused $u_c$ (mm)", "Travel (rad)"],
                 rows18, align="lcccccc"))

    # ---------------- S19: R40 full budget curves ----------------
    rows19 = []
    ms40 = [m for m in ORDER10 if c.rows(40, method=m, reg="stress")]
    # Keep to R40's 7 actual methods.
    ms40 = [m for m in ORDER10 if m in {r["method"] for r in c.rows(40, reg="stress")}]
    for m in ms40:
        for b in (4, 6, 8, 10, 12):
            rows19.append([
                NICE_M[m], str(b),
                f"{c.mean_sd(40, m, 'effective_coverage', 'nominal', budget=b)[0]:.4f}",
                f"{c.mean_sd(40, m, 'effective_coverage', 'spatial', budget=b)[0]:.4f}",
                f"{c.mean_sd(40, m, 'effective_coverage', 'stress', budget=b)[0]:.4f}",
                f"{c.mean_sd(40, m, 'gum_std_unc_mm', 'stress', budget=b)[0]:.4f}",
                f"{c.mean_sd(40, m, 'joint_travel_rad', 'stress', budget=b)[0]:.2f}",
            ])
    B.append(TAB("sp19", "Table S19. Complete view-budget scaling table on held-out workpieces (3 seeds per budget and part): coverage in all three photometric regimes, stress fused uncertainty and stress travel.",
                 ["Method", "K", "Eff (nom.)", "Eff (spat.)", "Eff (stress)", "Fused $u_c$ (stress)", "Travel (stress)"],
                 rows19, align="lcccccc"))

    # ---------------- S20: round-by-round execution log ----------------
    B.append(H(1, "Execution audit, placements and reference ceilings"))
    rows20 = []
    for rid in range(22, 42):
        doc = c.doc(rid)
        mt = doc.get("meta", {})
        nrows = len(doc.get("rows", [])) if rid != 41 else "audit"
        nb = mt.get("n_bundles", "--")
        errs = len(doc.get("errors", [])) if rid != 41 else 0
        fsha = (mt.get("frozen_param_sha256") or "--")
        fsha_s = f"{fsha[:12]}…" if fsha != "--" else "--"
        title_s = mt.get("title", f"R{rid}")
        if len(title_s) > 62:
            title_s = title_s[:60] + "…"
        rows20.append([
            f"R{rid}", title_s, str(nrows), str(nb),
            f"{doc.get('wall_time_s', 0):.1f}", str(errs), fsha_s,
        ])
    B.append(TAB("sp20", "Table S20. Per-study execution log. All cells are archived under `paper/infofield_mif_arm/data/rounds_v2/`; wall time is elapsed multiprocess wall time including planning, execution and metrology. Study identifiers and titles in this table are reproduced verbatim from the archived log for traceability; they are internal labels and are not used in the main text.",
                 ["Study ID", "Study title (archived)", "Rows", "Bundles", "Wall (s)", "Errors", "Frozen SHA"],
                 rows20, align="llrrrrl"))

    # ---------------- S21: placements & reference ceilings ----------------
    rows21 = []
    for p in DEV_PARTS + HOLD_PARTS:
        pm = c.part_meta.get(p, {})
        pls = pm.get("placements", {})
        def pstr(a):
            pl = pls.get(a)
            return f"({pl[0]:.0f}, {pl[1]:.0f}, {pl[2]:.0f})" if pl else "--"
        ceil = pm.get("ceilings_i10", {})
        rows21.append([
            f"`{p}`", "development" if p in DEV_PARTS else "held-out",
            pstr("i10"), pstr("i7"), pstr("i5"),
            f"{ceil.get('spatial', float('nan')):.4f}",
            f"{ceil.get('stress', float('nan')):.4f}",
        ])
    B.append(TAB("sp21", "Table S21. Reach-verified workpiece placement coordinates (mm; table z equals placement z, with x and y listed) and reference geometric visibility ceiling $U_{\\mathrm{geom}}$ on AUBO i10. Development and held-out parts use the identical placement rule.",
                 ["Workpiece", "Split", "i10 place (x,y,z)", "i7 place", "i5 place", "$U_{\\mathrm{geom}}$ spat.", "$U_{\\mathrm{geom}}$ stress"],
                 rows21, align="lccccc c".replace(" ", "")))

    # ---------------- S22: baseline provenance ----------------
    prov_rows = [
        ["Normal raster", "in-house", "--", "mesh-normal samples, coverage + proximity ordering"],
        ["Visibility-cone cover", "in-house", "standard greedy set cover", "visibility cone per probe, 14 mm grid, target fraction 0.98"],
        ["Greedy NBV", "in-house", "--", "GSD/incidence-weighted new area minus travel cost (weight 0.02)"],
        ["3DGS-splat NBV", "mesh-derived surrogate", "Kerbl et al. 2023; Li et al. 2024", "Gaussian field rendered from CAD mesh, not trained from images"],
        ["Feature FMQ", "published-planner reimplementation", "Zhang et al. 2026 (Opt. Laser Technol.)", "feature clustering, cone viewpoints, greedy feature coverage, native stop"],
        ["Degeneracy NBV", "in-house heuristic", "Yang, Gai & Da 2026 (IEEE TVCG)", "point-to-plane Hessian conditioning over candidate subsets"],
        ["Gain frontier", "in-house heuristic", "Dosi et al. 2026", "weakest-first uncovered branch, centroid aiming, gain vs travel"],
        ["Yang degeneracy NBV", "published-planner reimplementation", "Yang, Gai & Da 2026 (IEEE TVCG)", "Eqs. (20)–(34), native degeneracy early stopping"],
        ["Yang score (full budget)", "author-defined variant", "Yang, Gai & Da 2026 (IEEE TVCG)", "same score, all stopping triggers disabled, fills budget K"],
    ]
    B.append(TAB("sp22", "Table S22. Provenance of the nine baseline configurations. Only two are reimplementations of published planners; the rest are in-house heuristics or an author-defined variant. None was tuned on held-out workpieces or under an explicit travel budget.",
                 ["Baseline", "Provenance class", "Source", "Key settings / note"], prov_rows, align="llll"))

    # ---------------- Verification & tests section ----------------
    B.append(H(1, "Unit tests, provenance and reproduction notes"))
    B.append(P(
        "Three dedicated pytest modules guard the information-field planner, physical consistency and planning/metrology mechanisms "
        "(`tests/test_infofield_bc.py`, `tests/test_t72_infofield3d.py` and `tests/test_infofield_v2.py`, 36 tests total). "
        "In addition to analytic-vs-finite-difference gradient checks, rectangular FOV basis orthogonality, URDF forward "
        "kinematics consistency, table-clearance and singularity rejection, Bayesian posterior direction and normalisation, "
        "Yang observability/diversity formulas and segment-gate behaviour, `test_infofield_v2.py` explicitly verifies that "
        "default `PlanParams()` values reproduce the legacy planner behaviour and that a `multi_shell` pool with posterior belief "
        "and diversity enabled produces deterministic, segment-safe trajectories across two independent runs."
    ))
    B.append(P(
        "Yang NBV provenance statement: `sim/yang_nbv.py` was written independently from Eqs. (20)--(34) of Yang, Gai & Da, "
        "IEEE TVCG 32(12):10642–10656, 2026 (doi:10.1109/TVCG.2026.3741083). The authors' public repository "
        "(https://github.com/dancelycs/VCMB-PCR) was **not** cloned, downloaded or inspected during implementation; zero "
        "source lines were copied. All meshes and their licences are listed in main Table 1 and in the project licence "
        "review ledger (Section 16 under `docs/`). Full reproduction commands, environment variables and runtime guidance are given in "
        "`paper/infofield_mif_arm/README_REPRODUCE.md`."
    ))
    return B
