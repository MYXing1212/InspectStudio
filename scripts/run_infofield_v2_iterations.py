#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Round-2 (R22-R41) iterative study driver for measurement-aware MIF-ARM.

Discipline enforced by code:
* R22-R35 only use the 6 DEV parts (never HOLDOUT_PARTS).
* R36 freezes the hyperparameter dict from ``frozen_choice_v2.json`` into
  ``frozen_params_v2.json`` together with its canonical SHA256 and code hashes.
* R37-R41 load ONLY the frozen parameters and verify the SHA256 before running.
* All 20 rounds write independent JSON + compressed per-probe error arrays under
  ``paper/infofield_mif_arm/data/rounds_v2/`` (never overwriting Round-1 R00-R21
  evidence) and append to ``iterations_log_v2.md``.
* Multi-process bundles group all draw seeds of one unique plan into a single
  worker task so planning runs once per unique configuration (cold-cache timed)
  and draw-seed evaluations reuse the plan deterministically.

Usage:
    PYTHONPATH=. ./.venv/Scripts/python.exe scripts/run_infofield_v2_iterations.py \
        --rounds 22-35 --workers 12
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "python"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import infofield_v2_harness as H  # noqa: E402

DATA_DIR = ROOT / "paper" / "infofield_mif_arm" / "data"
OUT_DIR = DATA_DIR / "rounds_v2"
FROZEN_CHOICE_JSON = DATA_DIR / "frozen_choice_v2.json"
FROZEN_JSON = DATA_DIR / "frozen_params_v2.json"

SEEDS3 = [11, 23, 37]
SEEDS5 = list(H.SEEDS5)

# Canonical un-frozen MIF v2 preset used as reference across ablation rounds.
V2_REF = dict(
    H.V2_BASE,
    stop_at_target=False,
    pool_mode="multi_shell",
    pool_standoffs_mm=(380.0, 440.0, 500.0),
    pool_max_size=220,
    pool_candidate_budget=420,
    w_cov=3.0,
    w_info=0.4,
    w_div=0.6,
    div_mode="viewing_dir",
    lambda_move=0.03,
    coverage_state="posterior",
    belief_prior_mean=0.55,
    belief_prior_sigma=0.25,
    use_belief_rho=True,
    optimize_on_manifold=True,
    inner_iters=4,
    inner_step_rad=0.03,
    lambda_move_inner=0.2,
    refine_top_k=4,
    inner_checkpoints=7,
)


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _code_hashes() -> Dict[str, str]:
    files = [
        "sim/meas_infofield.py", "sim/mif_arm_planner.py", "sim/arm_feasible.py",
        "sim/scan_metrology.py", "sim/yang_nbv.py", "sim/fair_baselines.py",
        "scripts/infofield_v2_harness.py", "scripts/run_infofield_v2_iterations.py",
    ]
    out = {}
    for rel in files:
        p = ROOT / rel
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"
    return out


def load_frozen() -> Dict[str, Any]:
    if not FROZEN_JSON.exists():
        raise FileNotFoundError(
            f"{FROZEN_JSON} not found. Run R36 after writing {FROZEN_CHOICE_JSON}."
        )
    data = json.loads(FROZEN_JSON.read_text(encoding="utf-8"))
    digest = _sha256_text(_canon(data["params"]))
    if digest != data.get("param_sha256"):
        raise RuntimeError("Frozen parameter integrity check failed (param_sha256 mismatch).")
    return data


def _mpayload(label: str, **overrides: Any) -> Tuple[str, str, Dict[str, Any]]:
    p = dict(V2_REF)
    p.update(overrides)
    return label, "variant", p


def _b(label: str, **extra: Any) -> Tuple[str, str, Dict[str, Any]]:
    pay = dict(H.BASELINE_PAYLOADS[label])
    pay.update(extra)
    return label, "yang" if label.startswith("yang_") else "baseline", pay


def _yang_fill(label: str = "yang_obs_fill", **extra: Any) -> Tuple[str, str, Dict[str, Any]]:
    pay = dict(H.BASELINE_PAYLOADS["yang_obs_fill"])
    pay["_fixed_budget"] = True
    for k, v in extra.items():
        if k in ("gamma_obs", "gamma_ov", "gamma_n", "kappa", "eta_new", "eta_obs", "eta_cost"):
            yd = dict(pay.get("_yang_params", {}))
            yd[k] = v
            pay["_yang_params"] = yd
        else:
            pay[k] = v
    return label, "yang", pay


def _build_cells(
    specs: Sequence[Tuple[str, str, Dict[str, Any]]],
    parts: Sequence[str],
    regimes: Sequence[str],
    *,
    arm_key: str = "i10",
    seeds: Sequence[int] = SEEDS5,
    max_views: int = 10,
    collect_prefix: bool = True,
) -> List[Dict[str, Any]]:
    cells = []
    for reg in regimes:
        for p in parts:
            for label, kind, pay in specs:
                cells.append({
                    "part": p, "arm_key": arm_key, "regime": reg,
                    "label": label, "kind": kind, "payload": pay,
                    "max_views": int(max_views), "seeds": list(seeds),
                    "collect_prefix": bool(collect_prefix),
                })
    return cells


def _dedup_cells(cells: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for c in cells:
        key = (c["part"], c["arm_key"], c["regime"], c["label"], c["max_views"])
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


# ---------------------------------------------------------------------------
# Round definitions (R22-R41)
# ---------------------------------------------------------------------------
def round_meta(rid: int, frozen: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    dev, hold = H.DEV_PARTS, H.HOLDOUT_PARTS
    S3, S5 = SEEDS3, SEEDS5
    F = frozen or {}
    fp = F.get("params", V2_REF)

    def vfl(**kw):
        return dict(fp, **kw)

    meta: Dict[str, Any] = {"round": rid, "dev_only": rid <= 35}

    if rid == 22:
        meta["title"] = "R22 Physical-consistency upgrade audit (field, flange R_cam, roll, self/segment safety)"
        meta["goal"] = "Isolate contributions of individual physical-model consistency switches from the legacy configuration on DEV parts."
        specs = [
            ("phys_legacy", "variant", {**V2_REF, "pool_mode": "legacy", "fov_profile": "circle", "flange_basis_field": False,
                                         "use_flange_rcam": False, "optimize_roll": False, "enable_self_collision": False,
                                         "segment_safe": False, "gs_noisy_obs": False, "coverage_state": "model",
                                         "use_belief_rho": False, "w_div": 0.0}),
            ("phys_fov_rect", "variant", {**V2_REF, "pool_mode": "legacy", "flange_basis_field": False,
                                           "use_flange_rcam": False, "optimize_roll": False, "enable_self_collision": False,
                                           "segment_safe": False, "gs_noisy_obs": False, "coverage_state": "model",
                                           "use_belief_rho": False, "w_div": 0.0}),
            ("phys_plus_flange_basis", "variant", {**V2_REF, "pool_mode": "legacy", "use_flange_rcam": False,
                                                    "optimize_roll": False, "enable_self_collision": False,
                                                    "segment_safe": False, "gs_noisy_obs": False, "coverage_state": "model",
                                                    "use_belief_rho": False, "w_div": 0.0}),
            ("phys_plus_rcam", "variant", {**V2_REF, "pool_mode": "legacy", "optimize_roll": False,
                                            "enable_self_collision": False, "segment_safe": False, "gs_noisy_obs": False,
                                            "coverage_state": "model", "use_belief_rho": False, "w_div": 0.0}),
            ("phys_plus_roll", "variant", {**V2_REF, "pool_mode": "legacy", "enable_self_collision": False,
                                            "segment_safe": False, "gs_noisy_obs": False, "coverage_state": "model",
                                            "use_belief_rho": False, "w_div": 0.0}),
            ("phys_plus_safety", "variant", {**V2_REF, "pool_mode": "legacy", "gs_noisy_obs": False,
                                              "coverage_state": "model", "use_belief_rho": False, "w_div": 0.0}),
            _mpayload("phys_full_v2ref"),
        ]
        meta["cells"] = _build_cells(specs, dev, ["spatial"], seeds=S5)

    elif rid == 23:
        meta["title"] = "R23 Information-field FOV geometry and conditioning ablation"
        meta["goal"] = "Compare exact rectangular tangent FOV vs inscribed circular cone and flange-aligned basis on the multi-shell manifold planner."
        specs = [
            _mpayload("fov_circle_nobasis", fov_profile="circle", flange_basis_field=False),
            _mpayload("fov_circle_basis", fov_profile="circle", flange_basis_field=True),
            _mpayload("fov_rect_worldup", fov_profile="rect", flange_basis_field=False),
            _mpayload("fov_rect_flangebasis", fov_profile="rect", flange_basis_field=True),
            _mpayload("field_task_only", field_mode="task_only"),
            _mpayload("field_meas_nobasis", field_mode="measurement", flange_basis_field=False),
        ]
        meta["cells"] = _build_cells(specs, dev, ["spatial"], seeds=S5)

    elif rid == 24:
        meta["title"] = "R24 Candidate-pool geometry and motion-cost model study"
        meta["goal"] = "Evaluate narrow normal-shell legacy pool vs diverse multi-standoff pool, and joint vs Cartesian motion penalties."
        specs = [
            _mpayload("pool_legacy_wi04", pool_mode="legacy", w_info=0.4),
            _mpayload("pool_legacy_wi12", pool_mode="legacy", w_info=1.2),
            _mpayload("pool_ms_wi02", pool_mode="multi_shell", w_info=0.2),
            _mpayload("pool_ms_wi04", pool_mode="multi_shell", w_info=0.4),
            _mpayload("pool_ms_wi08", pool_mode="multi_shell", w_info=0.8),
            _mpayload("pool_ms_joint_lm0", pool_mode="multi_shell", move_cost_mode="joint", lambda_move=0.0),
            _mpayload("pool_ms_joint_lm015", pool_mode="multi_shell", move_cost_mode="joint", lambda_move=0.15),
            _mpayload("pool_ms_cart_lm02", pool_mode="multi_shell", move_cost_mode="cartesian", lambda_move=0.2),
            _mpayload("pool_ms_cart_lm05", pool_mode="multi_shell", move_cost_mode="cartesian", lambda_move=0.5),
        ]
        meta["cells"] = _build_cells(specs, dev, ["nominal", "spatial"], seeds=S3)

    elif rid == 25:
        meta["title"] = "R25 Fair execution-verified baseline landscape (Round-2 protocol)"
        meta["goal"] = "Benchmark all 9 shared-gate baselines (exact verified q binding, full-budget subset/ordering, 11-sample segment safety) against V2_REF."
        specs = [_b(m) for m in [
            "normal_raster", "visibility_cone", "nbv", "gs_nbv", "feature_fmq",
            "degeneracy_nbv", "gain_frontier", "yang_degeneracy_nbv",
        ]] + [_yang_fill("yang_obs_fill"), _mpayload("mif_v2_ref")]
        meta["cells"] = _build_cells(specs, dev, ["nominal", "spatial", "stress"], seeds=S5)

    elif rid == 26:
        meta["title"] = "R26 Closed-loop feedback source and Bayesian reflectance belief study"
        meta["goal"] = "Quantify closed-loop gain vs open-loop and compare nominal, observed-survival and Bayesian posterior coverage states under spatial and stress albedo."
        specs = [
            _mpayload("cl_open_loop", closed_loop=False, use_gs_prior=False),
            _mpayload("cl_model_nominal", coverage_state="model", use_belief_rho=False, feedback_source="model"),
            _mpayload("cl_obs_nominal", coverage_state="observed", use_belief_rho=False, feedback_source="observed"),
            _mpayload("cl_hybrid_fb", coverage_state="model", use_belief_rho=False, feedback_source="hybrid"),
            _mpayload("belief_model_s025", coverage_state="model", use_belief_rho=True, feedback_source="model"),
            _mpayload("belief_post_s015", coverage_state="posterior", use_belief_rho=True, belief_prior_sigma=0.15),
            _mpayload("belief_post_s025", coverage_state="posterior", use_belief_rho=True, belief_prior_sigma=0.25),
            _mpayload("belief_post_s040", coverage_state="posterior", use_belief_rho=True, belief_prior_sigma=0.40),
            _mpayload("belief_post_mean05", coverage_state="posterior", use_belief_rho=True, belief_prior_mean=0.50),
        ]
        meta["cells"] = _build_cells(specs, dev, ["spatial", "stress"], seeds=S5)

    elif rid == 27:
        meta["title"] = "R27 D-optimal viewing-direction diversity mechanism tuning"
        meta["goal"] = "Sweep diversity weight w_div and geometric direction vs surface normal moment mode on DEV parts in stress and spatial regimes."
        specs = []
        for wdiv in (0.0, 0.2, 0.4, 0.6, 0.8, 1.2):
            for dmode in ("viewing_dir", "normal"):
                specs.append(_mpayload(f"div_{dmode[:3]}_wd{wdiv}", w_div=wdiv, div_mode=dmode))
        specs.append(_mpayload("div_wi03_wd06", w_div=0.6, div_mode="viewing_dir", w_info=0.3))
        specs.append(_mpayload("div_wi06_wd06", w_div=0.6, div_mode="viewing_dir", w_info=0.6))
        meta["cells"] = _build_cells(specs, dev, ["spatial", "stress"], seeds=S3)

    elif rid == 28:
        meta["title"] = "R28 Metrology metric audit and survivor-bias quantification"
        meta["goal"] = "Compare naive surviving-only RMSE, pairwise common-mask RMSE, GUM u_c, feature RMSE and ceiling-normalised coverage on DEV parts."
        specs = [
            _b("normal_raster"), _b("visibility_cone"), _b("nbv"), _b("degeneracy_nbv"),
            _b("yang_degeneracy_nbv"), _yang_fill("yang_obs_fill"),
            _mpayload("mif_v2_ref"),
        ]
        meta["cells"] = _build_cells(specs, dev, ["nominal", "spatial", "stress"], seeds=S5)

    elif rid == 29:
        meta["title"] = "R29 Yang degeneracy threshold and stopping-criterion sensitivity"
        meta["goal"] = "Replicate Yang et al. threshold sensitivity (gamma_obs, gamma_ov, gamma_n) on our task and contrast registration early-stop with fixed metrology budget."
        specs = [
            ("yang_orig_eb", "yang", {**H.BASELINE_PAYLOADS["yang_degeneracy_nbv"], "_fixed_budget": False}),
            _mpayload("mif_stop_t045", stop_at_target=True, target_eff_cov=0.45),
            _mpayload("mif_stop_t055", stop_at_target=True, target_eff_cov=0.55),
            _mpayload("mif_stop_t065", stop_at_target=True, target_eff_cov=0.65),
        ]
        for yg in (0.001, 0.002, 0.005):
            for gy in (0.30, 0.45, 0.60):
                lbl = f"yang_gobs{yg}_gov{gy}"
                pay = {**H.BASELINE_PAYLOADS["yang_degeneracy_nbv"], "_fixed_budget": False,
                       "_yang_params": {"gamma_obs": yg, "gamma_ov": gy}}
                specs.append((lbl, "yang", pay))
        for gn in (0.01, 0.04):
            pay = {**H.BASELINE_PAYLOADS["yang_degeneracy_nbv"], "_fixed_budget": False,
                   "_yang_params": {"gamma_n": gn}}
            specs.append((f"yang_gn{gn}", "yang", pay))
        for yn, yo in ((0.55, 0.30), (0.25, 0.60)):
            pay = {**H.BASELINE_PAYLOADS["yang_obs_fill"], "_fixed_budget": True,
                   "_yang_params": {"eta_new": yn, "eta_obs": yo, "eta_cost": 0.15}}
            specs.append((f"yangfill_eta{yn}_{yo}", "yang", pay))
        specs.append(_mpayload("mif_v2_ref"))
        meta["cells"] = _build_cells(specs, dev, ["nominal", "spatial"], seeds=S3)

    elif rid == 30:
        meta["title"] = "R30 Self-collision and interpolated-path safety constraint audit"
        meta["goal"] = "Quantify trajectory collision exposure (station + 11-point interpolation) with and without self-collision and segment constraints."
        specs = [
            _mpayload("safe_full_v2", enable_self_collision=True, segment_safe=True),
            _mpayload("safe_no_seg_only", enable_self_collision=True, segment_safe=False),
            _mpayload("safe_no_self_only", enable_self_collision=False, segment_safe=True),
            _mpayload("safe_unconstrained", enable_self_collision=False, segment_safe=False),
            ("base_nbv_seg_off", "baseline", {**H.BASELINE_PAYLOADS["nbv"], "_base_method": "nbv", "_gate_kwargs": {"enable_self_collision": True, "segment_safe": False}}),
            ("base_visc_seg_off", "baseline", {**H.BASELINE_PAYLOADS["visibility_cone"], "_base_method": "visibility_cone", "_gate_kwargs": {"enable_self_collision": True, "segment_safe": False}}),
        ]
        meta["cells"] = _build_cells(specs, dev, ["spatial"], seeds=S3)

    elif rid == 31:
        meta["title"] = "R31 Outer-objective joint weight refinement on DEV (stage 1)"
        meta["goal"] = "Fine-tune w_div, w_info, w_cov and lambda_move jointly around the Round-27 Pareto region using only DEV parts."
        specs = []
        for wdiv in (0.4, 0.6, 0.8):
            for wi in (0.3, 0.4, 0.5):
                specs.append(_mpayload(f"j_wd{wdiv}_wi{wi}_lm03", w_div=wdiv, w_info=wi, lambda_move=0.03))
        for lm in (0.0, 0.015, 0.06):
            specs.append(_mpayload(f"j_wd06_wi04_lm{lm}", w_div=0.6, w_info=0.4, lambda_move=lm))
        specs.append(_mpayload("j_wcov4", w_cov=4.0, w_div=0.6, w_info=0.4, lambda_move=0.02))
        meta["cells"] = _build_cells(specs, dev, ["nominal", "spatial", "stress"], seeds=S3)

    elif rid == 32:
        meta["title"] = "R32 Manifold inner-loop trust region and roll refinement tuning on DEV"
        meta["goal"] = "Select trust-region inner_iters/step/checkpoints and roll exploration settings that maximise manifold inner-loop ablation benefit."
        specs = []
        for iters, step in ((3, 0.03), (4, 0.03), (6, 0.03), (4, 0.05)):
            for lmi in (0.15, 0.3):
                for tk, nc in ((4, 7), (6, 9)):
                    lbl = f"in_it{iters}_st{step}_lmi{lmi}_tk{tk}_nc{nc}"
                    specs.append(_mpayload(lbl, inner_iters=iters, inner_step_rad=step, lambda_move_inner=lmi, refine_top_k=tk, inner_checkpoints=nc))
        specs += [
            _mpayload("in_om_off", optimize_on_manifold=False),
            _mpayload("in_roll_off", optimize_roll=False),
            _mpayload("in_roll_wide", roll_offsets_rad=(-0.9, -0.45, 0.0, 0.45, 0.9)),
        ]
        meta["cells"] = _build_cells(specs, dev, ["spatial", "stress"], seeds=S3)

    elif rid == 33:
        meta["title"] = "R33 Gaussian-prior confidence feedback and field-scale ablation"
        meta["goal"] = "Assess 3DGS/noisy-cloud prior confidence contribution and spatial kernel scale on the continuous information field."
        specs = [
            _mpayload("gs_on_base"),
            _mpayload("gs_off", use_gs_prior=False),
            _mpayload("gs_bw30", gs_bandwidth_mm=30.0),
            _mpayload("gs_bw65", gs_bandwidth_mm=65.0),
            _mpayload("gs_gamma05", gs_gamma=0.5),
            _mpayload("gs_gamma2", gs_gamma=2.0),
            _mpayload("gs_clean_truth", gs_noisy_obs=False),
            _mpayload("field_sigma4", sigma_mm=4.0),
            _mpayload("field_sigma9", sigma_mm=9.0),
        ]
        meta["cells"] = _build_cells(specs, dev, ["spatial", "stress"], seeds=S3)

    elif rid == 34:
        meta["title"] = "R34 Cross-arm placement-verified transfer on DEV (pre-freeze)"
        meta["goal"] = "Validate that automatic reach-verified placement removes cross-arm failures and frozen-candidate behaviour transfers across i10/i7/i5."
        specs = [_mpayload("mif_v2_cand"), _b("nbv"), _yang_fill("yang_obs_fill")]
        cells = []
        for arm_k in ("i10", "i7", "i5"):
            cells.extend(_build_cells(specs, dev, ["spatial"], arm_key=arm_k, seeds=S3))
        meta["cells"] = _dedup_cells(cells)

    elif rid == 35:
        meta["title"] = "R35 +/-20% one-at-a-time hyperparameter sensitivity (Yang Table IX protocol)"
        meta["goal"] = "Measure local parameter sensitivity of a DEV candidate configuration by perturbing each major hyperparameter by +/-20%."
        from dataclasses import asdict
        from sim import mif_arm_planner as mp
        base_c = {**asdict(mp.PlanParams()), **V2_REF}
        perturbs = [
            ("base_candidate", {}),
            ("w_cov_minus20", {"w_cov": base_c["w_cov"] * 0.8}), ("w_cov_plus20", {"w_cov": base_c["w_cov"] * 1.2}),
            ("w_info_minus20", {"w_info": base_c["w_info"] * 0.8}), ("w_info_plus20", {"w_info": base_c["w_info"] * 1.2}),
            ("w_div_minus20", {"w_div": base_c["w_div"] * 0.8}), ("w_div_plus20", {"w_div": base_c["w_div"] * 1.2}),
            ("lambda_move_minus20", {"lambda_move": base_c["lambda_move"] * 0.8}), ("lambda_move_plus20", {"lambda_move": base_c["lambda_move"] * 1.2}),
            ("cov_gamma_minus20", {"cov_gamma": base_c["cov_gamma"] * 0.8}), ("cov_gamma_plus20", {"cov_gamma": base_c["cov_gamma"] * 1.2}),
            ("gs_bw_minus20", {"gs_bandwidth_mm": base_c["gs_bandwidth_mm"] * 0.8}), ("gs_bw_plus20", {"gs_bandwidth_mm": base_c["gs_bandwidth_mm"] * 1.2}),
            ("bp_sigma_minus20", {"belief_prior_sigma": base_c["belief_prior_sigma"] * 0.8}), ("bp_sigma_plus20", {"belief_prior_sigma": base_c["belief_prior_sigma"] * 1.2}),
            ("prec_w_minus20", {"prec_weight": base_c["prec_weight"] * 0.8}), ("prec_w_plus20", {"prec_weight": base_c["prec_weight"] * 1.2}),
        ]
        specs = [_mpayload(n, **kw) for n, kw in perturbs]
        meta["cells"] = _build_cells(specs, dev, ["nominal", "spatial", "stress"], seeds=S3)

    elif rid == 36:
        meta["title"] = "R36 Frozen-parameter checkpoint on DEV (pre-holdout lock)"
        meta["goal"] = "Evaluate frozen parameter set on DEV across all photometric regimes and lock frozen_params_v2.json with integrity hashes."
        meta["uses_frozen"] = True
        specs = [
            _b("normal_raster"), _b("visibility_cone"), _b("nbv"), _b("gs_nbv"),
            _b("feature_fmq"), _b("degeneracy_nbv"), _b("gain_frontier"),
            _b("yang_degeneracy_nbv"), _yang_fill("yang_obs_fill"),
            ("mif_arm_frozen", "variant", dict(fp)),
        ]
        meta["cells"] = _build_cells(specs, dev, ["nominal", "spatial", "stress"], seeds=S5)

    elif rid == 37:
        meta["title"] = "R37 Strict held-out generalisation test (6 unseen parts, frozen params)"
        meta["goal"] = "Primary generalisation evidence on 6 never-tuned parts with frozen parameters vs all 9 fair baselines (5 draw seeds, 3 photometric regimes)."
        meta["uses_frozen"] = True
        specs = [
            _b("normal_raster"), _b("visibility_cone"), _b("nbv"), _b("gs_nbv"),
            _b("feature_fmq"), _b("degeneracy_nbv"), _b("gain_frontier"),
            _b("yang_degeneracy_nbv"), _yang_fill("yang_obs_fill"),
            ("mif_arm_frozen", "variant", dict(fp)),
        ]
        meta["cells"] = _build_cells(specs, hold, ["nominal", "spatial", "stress"], seeds=S5)

    elif rid == 38:
        meta["title"] = "R38 Cross-arm frozen generalisation (i10/i7/i5 with reach-verified placement)"
        meta["goal"] = "Frozen parameter cross-arm transfer on all 12 parts under spatial and stress regimes."
        meta["uses_frozen"] = True
        specs = [
            _b("nbv"), _b("visibility_cone"), _b("degeneracy_nbv"),
            _yang_fill("yang_obs_fill"), ("mif_arm_frozen", "variant", dict(fp)),
        ]
        cells = []
        for arm_k in ("i10", "i7", "i5"):
            for reg in ("spatial", "stress"):
                for p in hold + dev:
                    for lbl, kind, pay in specs:
                        cells.append({"part": p, "arm_key": arm_k, "regime": reg, "label": lbl,
                                      "kind": kind, "payload": pay, "max_views": 10, "seeds": S5,
                                      "collect_prefix": True})
        meta["cells"] = _dedup_cells(cells)

    elif rid == 39:
        meta["title"] = "R39 Full module ablation matrix on held-out parts"
        meta["goal"] = "Unbiased ablation of each proposed module by removing one component at a time from the frozen configuration on HOLDOUT parts."
        meta["uses_frozen"] = True
        specs = [
            ("abl_full", "variant", dict(fp)),
            ("abl_no_manifold_inner", "variant", vfl(optimize_on_manifold=False)),
            ("abl_task_only_field", "variant", vfl(field_mode="task_only")),
            ("abl_no_closed_loop", "variant", vfl(closed_loop=False)),
            ("abl_no_gs_prior", "variant", vfl(use_gs_prior=False)),
            ("abl_circle_fov_field", "variant", vfl(fov_profile="circle", flange_basis_field=False)),
            ("abl_no_roll_opt", "variant", vfl(optimize_roll=False)),
            ("abl_no_div_diversity", "variant", vfl(w_div=0.0)),
            ("abl_no_belief_nominal", "variant", vfl(use_belief_rho=False, coverage_state="model")),
            ("abl_obs_cov_instead", "variant", vfl(coverage_state="observed", use_belief_rho=False)),
            ("abl_legacy_pool", "variant", vfl(pool_mode="legacy")),
            ("abl_no_self_seg_safety", "variant", vfl(enable_self_collision=False, segment_safe=False)),
        ]
        meta["cells"] = _build_cells(specs, hold, ["spatial", "stress"], seeds=S5)

    elif rid == 40:
        meta["title"] = "R40 Budget-vs-coverage-precision curves and photometric stress on HOLDOUT"
        meta["goal"] = "Evaluate coverage/accuracy/cycle-time across budgets K in {4,6,8,10,12} on HOLDOUT parts to test non-myopic scaling and adaptive stopping."
        meta["uses_frozen"] = True
        cells = []
        for mv in (4, 6, 8, 10, 12):
            specs = [
                _b("normal_raster"), _b("visibility_cone"), _b("nbv"), _b("degeneracy_nbv"),
                _b("yang_degeneracy_nbv"), _yang_fill("yang_obs_fill"),
                ("mif_arm_frozen", "variant", dict(fp)),
            ]
            for reg in ("nominal", "spatial", "stress"):
                for p in hold:
                    for lbl, kind, pay in specs:
                        cells.append({"part": p, "arm_key": "i10", "regime": reg, "label": lbl,
                                      "kind": kind, "payload": pay, "max_views": mv, "seeds": S3,
                                      "collect_prefix": True})
        meta["cells"] = _dedup_cells(cells)

    elif rid == 41:
        meta["title"] = "R41 Deterministic replay, uncontended cold-timing and summary audit"
        meta["goal"] = "Verify bit-level trajectory/metric reproducibility across fresh processes and measure single-process uncontended cold planning times."
        meta["uses_frozen"] = True
        meta["special"] = "replay_and_cold_timing"
        meta["cells"] = []
    else:
        raise ValueError(f"unknown round {rid}")

    return meta


# ---------------------------------------------------------------------------
# Worker entry points (module-level for Windows spawn pickling)
# ---------------------------------------------------------------------------
def run_plan_bundle(bundle: Mapping[str, Any]) -> Dict[str, Any]:
    """Run all seeds of one unique plan inside a worker (plan cached once)."""
    cells = list(bundle["cells"])
    rows_out: List[Tuple[Tuple, Dict[str, Any], List[Any]]] = []
    errors: List[Dict[str, Any]] = []
    t0 = time.time()
    for c in cells:
        task = {
            "part": c["part"], "arm_key": c["arm_key"], "regime": c["regime"],
            "label": c["label"], "kind": c["kind"], "payload": c["payload"],
            "max_views": c["max_views"], "collect_prefix": c["collect_prefix"],
        }
        for seed in c["seeds"]:
            t = dict(task, seed=int(seed))
            try:
                row, err = H.run_cell(t)
                sk = (row["part"], row["arm"], row["regime"], row["method"], row["budget_views"], int(seed))
                rows_out.append((sk, row, err))
            except Exception as exc:  # keep other cells alive; report honestly
                errors.append({"cell": t, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc(limit=6)})
    return {"key": bundle["bundle_id"], "items": rows_out, "errors": errors, "elapsed_s": round(time.time() - t0, 2)}


def _make_bundles(cells: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple, List[Dict[str, Any]]] = {}
    order: List[Tuple] = []
    for c in cells:
        k = (c["part"], c["arm_key"], c["regime"], c["label"], c["kind"],
             _canon(c["payload"]), c["max_views"])
        if k not in groups:
            groups[k] = []
            order.append(k)
        groups[k].append(c)
    bundles = []
    for i, k in enumerate(order):
        bundles.append({"bundle_id": f"b{i:04d}", "cells": groups[k]})
    return bundles


def _pre_round_ceilings(rid: int, workers: int) -> None:
    if rid == 34:
        print(f"[R34] ensuring i7/i5 ceilings on DEV parts (spatial)...", flush=True)
        H.ensure_ceilings(H.DEV_PARTS, arms=["i7", "i5"], regimes=["spatial"], workers=min(workers, 12))
    elif rid == 38:
        print(f"[R38] ensuring i7/i5 ceilings on HOLDOUT parts (spatial/stress)...", flush=True)
        H.ensure_ceilings(H.HOLDOUT_PARTS, arms=["i7", "i5"], regimes=["spatial", "stress"], workers=min(workers, 12))


def _summarize_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    by_m: Dict[Tuple[str, str, int, str], List[Mapping[str, Any]]] = {}
    for r in rows:
        k = (str(r["regime"]), str(r.get("arm", "i10")), int(r.get("budget_views", 10)), str(r["method"]))
        by_m.setdefault(k, []).append(r)
    keys = ["effective_coverage", "coverage", "feature_effective_coverage", "accuracy_rmse_mm",
            "gum_std_unc_mm", "joint_travel_rad", "cycle_time_s", "plan_time_s",
            "eff_over_geom_ceiling", "feat_over_feat_ceiling", "view_count", "prefix_auc_eff"]
    out = []
    for (reg, arm_k, bviews, m) in sorted(by_m):
        sub = by_m[(reg, arm_k, bviews, m)]
        rec: Dict[str, Any] = {"regime": reg, "arm_key": arm_k, "budget_views": bviews, "method": m, "n": len(sub)}
        for k in keys:
            vals = [float(r[k]) for r in sub if r.get(k) is not None and math.isfinite(float(r[k]))]
            rec[k] = round(float(np.mean(vals)), 5) if vals else None
        rec["interp_fail_total"] = int(sum(int(r.get("interp_safety_failures", 0)) for r in sub))
        rec["station_viol_total"] = int(sum(int(r.get("station_collision_violations", 0)) + int(r.get("station_self_violations", 0)) for r in sub))
        out.append(rec)
    return out


def _append_log(text: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_p = OUT_DIR / "iterations_log_v2.md"
    if not log_p.exists():
        log_p.write_text("# Round-2 Iteration Log (R22–R41)\n\nAll rounds executed by `scripts/run_infofield_v2_iterations.py`.\n", encoding="utf-8")
    with log_p.open("a", encoding="utf-8") as f:
        f.write(text)


def run_round(rid: int, workers: int, force: bool = False) -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jpath = OUT_DIR / f"round_{rid:02d}.json"
    npath = OUT_DIR / f"round_{rid:02d}_err.npz"
    if jpath.exists() and npath.exists() and not force:
        print(f"[R{rid}] already exists (skip with --resume default; use --force to re-run).", flush=True)
        return json.loads(jpath.read_text(encoding="utf-8"))

    if rid == 36:
        if not FROZEN_CHOICE_JSON.exists():
            raise FileNotFoundError(f"R36 requires frozen choice file {FROZEN_CHOICE_JSON}")
        choice = json.loads(FROZEN_CHOICE_JSON.read_text(encoding="utf-8"))
        p_ch = json.loads(json.dumps(choice["params"]))
        frozen = {"params": p_ch, "param_sha256": _sha256_text(_canon(p_ch))}
    elif rid > 36:
        frozen = load_frozen()
    else:
        frozen = None
    spec = round_meta(rid, frozen=frozen)
    if rid < 36 and spec.get("dev_only") and any(c["part"] in H.HOLDOUT_PARTS for c in spec["cells"]):
        raise RuntimeError(f"Leakage guard: R{rid} contains HOLDOUT part before R36 freeze!")
    labels_seen = set()
    for c in spec["cells"]:
        lk = (c["part"], c["arm_key"], c["regime"], c["label"], c["max_views"])
        if lk in labels_seen:
            raise RuntimeError(f"Duplicate cell label key in R{rid}: {lk}")
        labels_seen.add(lk)

    print(f"\n==================== R{rid}: {spec['title']} ====================", flush=True)
    _pre_round_ceilings(rid, workers)
    t0 = time.time()

    if spec.get("special") == "replay_and_cold_timing":
        result = _run_r41_special(frozen, workers)
        payload = {"meta": {k: v for k, v in spec.items() if k != "cells"}, "result": result,
                   "wall_time_s": round(time.time() - t0, 2), "timestamp": dt.datetime.now().isoformat()}
        jpath.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        np.savez_compressed(npath, errs=np.zeros((0, 0), dtype=np.float32), keys=np.array([], dtype="<U8"))
        _append_log(f"\n## R{rid} {spec['title']}\n\n- 耗时 {payload['wall_time_s']} s\n- 确定性最大关节差: `{result['replay_max_abs_q_diff']}`，指标差: `{result['replay_max_abs_metric_diff']}`\n")
        print(f"[R41] completed in {payload['wall_time_s']}s", flush=True)
        return payload

    bundles = _make_bundles(spec["cells"])
    print(f"[R{rid}] {len(spec['cells'])} cells -> {len(bundles)} unique plan bundles, workers={workers}", flush=True)
    all_items: List[Tuple[Tuple, Dict[str, Any], List[Any]]] = []
    all_errors: List[Dict[str, Any]] = []
    done_b = 0
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_plan_bundle, b): b["bundle_id"] for b in bundles}
        for fut in cf.as_completed(futs):
            bid = futs[fut]
            try:
                res = fut.result()
                all_items.extend(res["items"])
                all_errors.extend(res["errors"])
            except Exception as exc:
                all_errors.append({"bundle_id": bid, "error": f"WorkerCrash: {type(exc).__name__}: {exc}"})
            done_b += 1
            if done_b % 5 == 0 or done_b == len(bundles):
                el = time.time() - t0
                print(f"[R{rid}] progress {done_b}/{len(bundles)} bundles, rows={len(all_items)}, errors={len(all_errors)}, elapsed={el:.0f}s", flush=True)

    # Deterministic canonical ordering independent of completion order.
    all_items.sort(key=lambda it: (it[0], str(it[1].get("payload_hash", "")), json.dumps(it[1], sort_keys=True)[:0]))
    rows = [it[1] for it in all_items]
    errs = np.array([[np.nan if e is None else float(e) for e in it[2]] for it in all_items], dtype=np.float32)
    keys = np.array(["|".join(str(x) for x in it[0]) for it in all_items], dtype="<U128")
    summary = _summarize_rows(rows)

    elapsed = round(time.time() - t0, 2)
    payload = {
        "meta": {k: v for k, v in spec.items() if k != "cells"} | {
            "n_cells": len(spec["cells"]), "n_bundles": len(bundles),
            "seeds": sorted({c["seeds"][0] for c in spec["cells"] if c["seeds"]}),
            "code_sha256": _code_hashes(),
            "frozen_param_sha256": frozen.get("param_sha256") if frozen else None,
        },
        "wall_time_s": elapsed,
        "timestamp": dt.datetime.now().isoformat(),
        "summary": summary,
        "errors": all_errors,
        "rows": rows,
    }
    tmp_j = jpath.with_suffix(".json.tmp")
    tmp_j.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_j.replace(jpath)
    np.savez_compressed(npath, errs=errs, keys=keys)

    # Lock frozen params at R36 after dev evaluation.
    if rid == 36:
        frozen_doc = {
            "round": 36,
            "frozen_at": dt.datetime.now().isoformat(),
            "params": frozen["params"],
            "param_sha256": _sha256_text(_canon(frozen["params"])),
            "code_sha256": _code_hashes(),
            "dev_summary": summary,
        }
        FROZEN_JSON.write_text(json.dumps(frozen_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    # Markdown log table (sorted by effective_coverage desc for readability only).
    lines = [f"\n## R{rid} {spec['title']}\n", f"**目标**：{spec['goal']}\n",
             f"- 轮次编号：R{rid}；单元数 {len(rows)}；独立规划配置 {len(bundles)}；失败数 {len(all_errors)}；墙钟耗时 {elapsed} s",
             f"- 光度区间/零件集：{'开发集 DEV' if spec.get('dev_only') else ('冻结 DEV 确认' if rid == 36 else '留出 HOLDOUT / 跨臂')}\n",
             "| 方法 | 有效覆盖 | 特征有效覆盖 | 天花板归一 eff/gc | RMSE(mm) | GUM u_c(mm) | 行程(rad) | 规划耗时(s) | 插值碰撞点 | 站位违规 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    lines = [l for l in lines if not l.startswith("|")]
    lines += [
        "| 区间 | 机械臂 | 预算K | 方法 | 有效覆盖 | 特征有效覆盖 | eff/gc | RMSE(mm) | GUM u_c(mm) | 行程(rad) | 规划耗时(s) | 插值碰撞点 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in sorted(summary, key=lambda z: (z["regime"], z["arm_key"], z["budget_views"], -(z["effective_coverage"] or 0.0))):
        fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else "--"
        lines.append(f"| {s['regime']} | {s['arm_key']} | {s['budget_views']} | {s['method']} | {fmt(s['effective_coverage'])} | {fmt(s['feature_effective_coverage'])} | {fmt(s['eff_over_geom_ceiling'])} | {fmt(s['accuracy_rmse_mm'])} | {fmt(s['gum_std_unc_mm'])} | {fmt(s['joint_travel_rad'])} | {fmt(s['plan_time_s'])} | {s['interp_fail_total']} |")
    _append_log("\n".join(lines) + "\n")
    print(f"[R{rid}] saved {jpath.name} & npz, errors={len(all_errors)}, wall={elapsed}s", flush=True)
    return payload


# ---------------------------------------------------------------------------
# R41 special audit
# ---------------------------------------------------------------------------
def _r41_single_process_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """Runs inside an isolated subprocess: fresh context, 2x replay + cold timing."""
    part = task["part"]
    frozen_params = dict(task["frozen_params"])
    # Deterministic replay in TWO completely fresh contexts.
    replay_diffs = []
    metric_diffs = []
    for rep in range(2):
        H._CTX_CACHE.clear()
        Vw, T, arm, met, tz, _ = H.get_context(part, "i10", "spatial")
        # Force fresh ArmModel + metrology instances bypassing cache.
        place_mm, table_z = H.get_placement(part, "i10")
        urdf_rel = H.ARM_CONFIGS["i10"][0]
        arm = H.arm_feasible.ArmModel(str(H.ROOT / urdf_rel), min_table_clearance_mm=15.0)
        arm.attach_workpiece(Vw, T, table_z_mm=table_z)
        met = H.make_metrology(Vw, T, table_z, "spatial")
        from dataclasses import replace
        from sim import mif_arm_planner as mp
        params = replace(mp.PlanParams(max_views=10), **frozen_params)
        pl = mp.MifArmPlanner(vertices_mm=Vw, triangles=T, arm=arm, met=met, params=params,
                              workpiece_center_mm=(Vw.min(0) + Vw.max(0)) * 0.5)
        out = pl.plan(f"replay_{rep}")
        replay_diffs.append(out)
    q_dmax = 0.0
    if len(replay_diffs[0].q_list) == len(replay_diffs[1].q_list):
        for qa, qb in zip(replay_diffs[0].q_list, replay_diffs[1].q_list):
            q_dmax = max(q_dmax, float(np.max(np.abs(np.asarray(qa) - np.asarray(qb)))))
    else:
        q_dmax = float("inf")
    # Uncontended cold-cache planning times in THIS single process.
    cold_times: Dict[str, float] = {}
    labels_order = task["labels_order"]
    for lbl, kind, pay in labels_order:
        # Clear all internal caches before each method for fair cold wall-clock timing.
        Vw, T, arm, met, tz, _ = H.get_context(part, "i10", "spatial")
        arm._ik_cache.clear()
        arm._cache.clear()
        if hasattr(arm, "_clr_cache"):
            arm._clr_cache.clear()
        out, ps = H._plan_trajectory(lbl, kind, pay, Vw, T, arm, met, 10)
        cold_times[lbl] = round(float(ps), 4)
    m1 = H.get_context(part, "i10", "spatial")[3].evaluate_views(replay_diffs[0].positions_mm, replay_diffs[0].axes, seed=11)
    m2 = H.get_context(part, "i10", "spatial")[3].evaluate_views(replay_diffs[1].positions_mm, replay_diffs[1].axes, seed=11)
    mdiff = max(abs(float(m1[k]) - float(m2[k])) for k in ("coverage", "effective_coverage", "accuracy_rmse_mm"))
    return {"part": part, "q_dmax": q_dmax, "metric_diff": mdiff, "cold_times": cold_times}


def _run_r41_special(frozen: Optional[Dict[str, Any]], workers: int) -> Dict[str, Any]:
    assert frozen is not None
    fp = frozen["params"]
    B = H.BASELINE_PAYLOADS
    labels_order = [
        ("mif_arm_frozen", "variant", dict(fp)),
        _b("normal_raster"), _b("visibility_cone"), _b("nbv"), _b("gs_nbv"),
        _b("feature_fmq"), _b("degeneracy_nbv"), _b("gain_frontier"),
        _b("yang_degeneracy_nbv"), _yang_fill("yang_obs_fill"),
    ]
    parts = ["flange", "link_1"] + list(H.HOLDOUT_PARTS[:4])
    tasks = [{"part": p, "frozen_params": fp, "labels_order": labels_order} for p in parts]
    # Run each part's audit in a separate fresh single-process child (no contention inside timing loop).
    results = []
    for t in tasks:
        with cf.ProcessPoolExecutor(max_workers=1) as ex:
            results.append(ex.submit(_r41_single_process_worker, t).result())
    q_dmax = max(r["q_dmax"] for r in results)
    m_dmax = max(r["metric_diff"] for r in results)
    cold_mean = {lbl: round(float(np.mean([r["cold_times"][lbl] for r in results])), 3) for lbl, _, _ in labels_order}
    return {
        "replay_max_abs_q_diff": q_dmax,
        "replay_max_abs_metric_diff": m_dmax,
        "cold_timing_mode": "strictly sequential fresh child process per part, caches cleared before each method",
        "cold_plan_time_mean_s": cold_mean,
        "per_part": results,
        "n_ref_probes": 8000,
    }


def parse_rounds(expr: str) -> List[int]:
    out = set()
    for tok in expr.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            for r in range(int(a), int(b) + 1):
                out.add(r)
        else:
            out.add(int(tok))
    return sorted(r for r in out if 22 <= r <= 41)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", default="22-41", help="e.g. 22-35 or 36-41")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--force", action="store_true", help="re-run rounds even if output JSON exists")
    args = ap.parse_args()
    rids = parse_rounds(args.rounds)
    print(f"Round-2 driver starting: rounds={rids}, workers={args.workers}, force={args.force}", flush=True)
    for rid in rids:
        run_round(rid, args.workers, force=args.force)
    print("All requested Round-2 iterations finished.", flush=True)


if __name__ == "__main__":
    main()
