#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compute all statistics, CSV tables and evidence bundle for the MIF-ARM paper.

Reads the raw JSON rounds produced by run_infofield_bc_study.py and the
supplementary scripts, performs paired Wilcoxon signed-rank tests with
Holm-Bonferroni correction and 10,000-resample bootstrap confidence intervals,
and writes everything into paper/infofield_mif_arm/data/ (tracked by git even
though results/ is gitignored).
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "research" / "infofield_bc"
DST = ROOT / "paper" / "infofield_mif_arm"
DATA = DST / "data"

MAIN_METHODS = [
    "mif_default", "nbv", "degeneracy_nbv", "visibility_cone",
    "feature_fmq", "gain_frontier", "gs_nbv", "normal_raster",
]
METRICS = [
    "view_count", "coverage", "effective_coverage", "feature_effective_coverage",
    "accuracy_rmse_mm", "accuracy_mae_mm", "p95_error_mm", "completeness_nn_mm",
    "density_uniformity", "joint_travel_rad", "joint_smoothness", "max_joint_step_rad",
    "cycle_time_s", "plan_time_s", "min_clearance_mm", "min_table_clearance_mm",
]
KEY_METRICS = ["effective_coverage", "feature_effective_coverage", "accuracy_rmse_mm", "joint_travel_rad", "joint_smoothness"]


def load_round(n: int) -> Dict[str, Any]:
    return json.loads((SRC / "rounds" / f"round_{n:02d}.json").read_text(encoding="utf-8"))


def paired_arrays(rows: Sequence[Mapping[str, Any]], m1: str, m2: str, metric: str) -> Tuple[np.ndarray, np.ndarray]:
    a_map = {(r["part"], r["seed"], r.get("arm", "i10")): r for r in rows if r["method"] == m1}
    b_map = {(r["part"], r["seed"], r.get("arm", "i10")): r for r in rows if r["method"] == m2}
    keys = sorted(set(a_map) & set(b_map))
    a = np.array([a_map[k][metric] for k in keys], dtype=float)
    b = np.array([b_map[k][metric] for k in keys], dtype=float)
    return a, b


def paired_test(a: np.ndarray, b: np.ndarray, n_boot: int = 10000) -> Dict[str, float]:
    diff = a - b
    n = len(diff)
    try:
        p_raw = float(wilcoxon(a, b).pvalue) if np.any(np.abs(diff) > 1e-12) else 1.0
    except ValueError:
        p_raw = 1.0
    # Matched-pairs rank-biserial correlation.
    nz = np.abs(diff) > 1e-12
    if np.any(nz):
        ranks = np.argsort(np.argsort(np.abs(diff[nz]))) + 1.0
        r_pos = float(ranks[diff[nz] > 0].sum())
        r_neg = float(ranks[diff[nz] < 0].sum())
        rank_biserial = (r_pos - r_neg) / (r_pos + r_neg)
    else:
        rank_biserial = 0.0
    rng = np.random.default_rng(20270101)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    wins = int(np.sum(diff > 1e-9))
    losses = int(np.sum(diff < -1e-9))
    return {
        "n_pairs": n,
        "mean_diff": float(diff.mean()),
        "p_raw": p_raw,
        "rank_biserial": float(rank_biserial),
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "wins": wins,
        "losses": losses,
        "ties": int(n - wins - losses),
    }


def holm_adjust(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running = max(running, val)
        adj[idx] = running
    return adj


def summarise_block(rows: Sequence[Mapping[str, Any]], methods: Sequence[str], reference: str = "mif_default") -> Dict[str, Any]:
    methods_present = [m for m in methods if any(r["method"] == m for r in rows)]
    out: Dict[str, Any] = {"methods": methods_present, "overall": {}, "by_part": {}, "paired_vs_ref": {}}
    parts = sorted({r["part"] for r in rows})
    for m in methods_present:
        sub = [r for r in rows if r["method"] == m]
        out["overall"][m] = {}
        for met in METRICS:
            vals = np.array([r[met] for r in sub if r.get(met) is not None], dtype=float)
            out["overall"][m][met] = {
                "mean": float(vals.mean()) if len(vals) else float("nan"),
                "sd": float(vals.std()) if len(vals) else float("nan"),
            }
        out["overall"][m]["table_violations_sum"] = int(sum(r["table_violations"] for r in sub))
        out["overall"][m]["infeasible_exec_sum"] = int(sum(r["infeasible_exec_views"] for r in sub))
        drop = [r["posthoc_drop_fraction"] for r in sub if r.get("posthoc_drop_fraction") is not None]
        if drop:
            out["overall"][m]["posthoc_drop_fraction_mean"] = float(np.mean(drop))
        out["by_part"][m] = {}
        for p in parts:
            ps = [r for r in sub if r["part"] == p]
            out["by_part"][m][p] = {
                met: float(np.mean([r[met] for r in ps if r.get(met) is not None]))
                for met in ("effective_coverage", "feature_effective_coverage", "accuracy_rmse_mm",
                            "joint_travel_rad", "joint_smoothness", "view_count")
            }
    if reference in methods_present:
        comps = [m for m in methods_present if m != reference]
        raw_by_met: Dict[str, List[float]] = {met: [] for met in KEY_METRICS}
        for m in comps:
            out["paired_vs_ref"][m] = {}
            for met in KEY_METRICS:
                a, b = paired_arrays(rows, reference, m, met)
                res = paired_test(a, b)
                out["paired_vs_ref"][m][met] = res
                raw_by_met[met].append(res["p_raw"])
        for met in KEY_METRICS:
            adj = holm_adjust(raw_by_met[met])
            for m, pa in zip(comps, adj):
                out["paired_vs_ref"][m][met]["p_holm"] = pa
    return out


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "rounds").mkdir(exist_ok=True)
    # Preserve raw evidence inside a git-tracked directory.
    for p in sorted((SRC / "rounds").glob("round_*.json")):
        shutil.copy2(p, DATA / "rounds" / p.name)
    shutil.copy2(SRC / "iterations_log.md", DATA / "iterations_log.md")
    for extra in ("supp_budget.json", "supp_spatial5.json", "supp_posthoc_fill.json", "supp_prefix_curves.json", "supp_nominal_fb.json"):
        if (SRC / extra).exists():
            shutil.copy2(SRC / extra, DATA / extra)

    stats: Dict[str, Any] = {}
    r20 = load_round(20)
    r21 = load_round(21)

    # 1. Main benchmark (6 parts x 5 seeds = 30 pairs).
    stats["main"] = summarise_block(r20["rows"], MAIN_METHODS, "mif_default")
    write_csv(DATA / "table_main_overall.csv", [
        {"method": m, **{k: round(stats["main"]["overall"][m][k]["mean"], 5) for k in METRICS}}
        for m in MAIN_METHODS
    ], ["method"] + METRICS)
    parts6 = r20["parts"]
    write_csv(DATA / "table_main_per_part.csv", [
        {"part": p, "method": m, **{k: round(stats["main"]["by_part"][m][p][k], 5) for k in
                                   ("effective_coverage", "feature_effective_coverage", "accuracy_rmse_mm", "joint_travel_rad", "joint_smoothness", "view_count")}}
        for p in parts6 for m in MAIN_METHODS
    ], ["part", "method", "effective_coverage", "feature_effective_coverage", "accuracy_rmse_mm", "joint_travel_rad", "joint_smoothness", "view_count"])

    # Free-space geometric observability upper bound (independent of robot/view budget/dropout).
    uf_path = SRC / "free_space_upper_bound.json"
    if uf_path.exists():
        uf = json.loads(uf_path.read_text(encoding="utf-8"))
        shutil.copy2(uf_path, DATA / "free_space_upper_bound.json")
        stats["ufree"] = uf
        stats["ufree_mean"] = float(np.mean(list(uf.values())))
        um = {(r["part"], r["seed"]): r for r in r20["rows"] if r["method"] == "mif_default"}
        stats["main_norm_ufree"] = {}
        comps = [m for m in MAIN_METHODS if m != "mif_default"]
        for m in comps:
            om = {(r["part"], r["seed"]): r for r in r20["rows"] if r["method"] == m}
            ks = sorted(set(um) & set(om))
            a = np.array([um[k]["effective_coverage"] / uf[k[0]] for k in ks])
            b = np.array([om[k]["effective_coverage"] / uf[k[0]] for k in ks])
            stats["main_norm_ufree"][m] = paired_test(a, b)
        m_geoms = {p: float(np.mean([r["coverage"] for r in r20["rows"] if r["method"] == "mif_default" and r["part"] == p])) for p in r20["parts"]}
        stats["mif_geom_over_ufree"] = {p: m_geoms[p] / uf[p] for p in r20["parts"]}
        stats["mif_geom_over_ufree_mean"] = float(np.mean(list(stats["mif_geom_over_ufree"].values())))

    # Cross-process determinism check between R20 and R21 for mif_default.
    a20 = {(r["part"], r["seed"]): r for r in r20["rows"] if r["method"] == "mif_default"}
    a21 = {(r["part"], r["seed"]): r for r in r21["rows"] if r["method"] == "mif_default"}
    max_diff = 0.0
    for k in a20:
        for met in ("effective_coverage", "feature_effective_coverage", "coverage", "accuracy_rmse_mm", "joint_travel_rad"):
            max_diff = max(max_diff, abs(float(a20[k][met]) - float(a21[k][met])))
    stats["determinism_r20_r21_max_abs_diff"] = max_diff

    # 2. Ablation (R21 + posthoc_fill supplementary on identical 6x5 keys).
    ab_rows = list(r21["rows"])
    if (SRC / "supp_posthoc_fill.json").exists():
        pf = json.loads((SRC / "supp_posthoc_fill.json").read_text(encoding="utf-8"))
        ab_rows = ab_rows + [r for r in pf["rows"] if r["method"] == "posthoc_fill"]
    ab_methods = [
        "mif_default", "posthoc_batch", "posthoc_fill", "mif_j_only_inner",
        "mif_no_loop", "mif_no_gs", "mif_no_manifold", "mif_task_only_field", "mif_no_loop_no_gs",
    ]
    stats["ablation"] = summarise_block(ab_rows, ab_methods, "mif_default")
    write_csv(DATA / "table_ablation.csv", [
        {"method": m, **{k: round(stats["ablation"]["overall"][m][k]["mean"], 5) for k in
                         ("view_count", "coverage", "effective_coverage", "feature_effective_coverage", "accuracy_rmse_mm", "joint_travel_rad", "joint_smoothness", "cycle_time_s", "plan_time_s")}}
        for m in stats["ablation"]["methods"]
    ], ["method", "view_count", "coverage", "effective_coverage", "feature_effective_coverage", "accuracy_rmse_mm", "joint_travel_rad", "joint_smoothness", "cycle_time_s", "plan_time_s"])

    # 3. Albedo mismatch (spatial5, 6x5).
    sp = json.loads((SRC / "supp_spatial5.json").read_text(encoding="utf-8"))
    sp_methods = ["mif_default", "fb_obs", "fb_hybrid", "mif_no_loop", "mif_no_gs", "mif_no_loop_no_gs", "nbv", "visibility_cone"]
    stats["spatial5"] = summarise_block(sp["rows"], sp_methods, "mif_default")
    # Also add fb_obs as an alternative reference (observed feedback vs open-loop & model feedback).
    stats["spatial5_fb_obs_vs_openloop"] = {
        m: paired_test(*paired_arrays(sp["rows"], "fb_obs", m, "effective_coverage")) for m in ("mif_no_loop", "mif_default")
    }
    for m in ("mif_no_loop", "mif_no_loop_no_gs"):
        stats["spatial5_fb_obs_vs_openloop"][m + "_feat"] = paired_test(*paired_arrays(sp["rows"], "fb_obs", m, "feature_effective_coverage"))
    if (SRC / "supp_nominal_fb.json").exists():
        nf = json.loads((SRC / "supp_nominal_fb.json").read_text(encoding="utf-8"))
        stats["nominal_fb"] = summarise_block(nf["rows"], sp_methods, "mif_default")
        # Paired uniform-vs-spatial sensitivity for each method (same part & seed).
        stats["rho_shift_sensitivity"] = {}
        for m in sp_methods:
            a, b = paired_arrays(sp["rows"], m, m, "effective_coverage")
            # paired_arrays filters by method inside one list; do explicit join for cross-dataset pairing.
            um = {(r["part"], r["seed"]): r for r in nf["rows"] if r["method"] == m}
            sm = {(r["part"], r["seed"]): r for r in sp["rows"] if r["method"] == m}
            ks = sorted(set(um) & set(sm))
            au = np.array([um[k]["effective_coverage"] for k in ks])
            bs = np.array([sm[k]["effective_coverage"] for k in ks])
            afu = np.array([um[k]["feature_effective_coverage"] for k in ks])
            bfs = np.array([sm[k]["feature_effective_coverage"] for k in ks])
            stats["rho_shift_sensitivity"][m] = {
                "eff_uniform_mean": float(au.mean()), "eff_spatial_mean": float(bs.mean()),
                "eff_drop_mean": float((bs - au).mean()),
                "feat_uniform_mean": float(afu.mean()), "feat_spatial_mean": float(bfs.mean()),
                "feat_drop_mean": float((bfs - afu).mean()),
                "eff_drop_p": float(wilcoxon(au, bs).pvalue) if np.any(np.abs(au - bs) > 1e-12) else 1.0,
                "feat_drop_p": float(wilcoxon(afu, bfs).pvalue) if np.any(np.abs(afu - bfs) > 1e-12) else 1.0,
            }
    write_csv(DATA / "table_spatial5.csv", [
        {"method": m, **{k: round(stats["spatial5"]["overall"][m][k]["mean"], 5) for k in
                         ("view_count", "effective_coverage", "feature_effective_coverage", "accuracy_rmse_mm", "joint_travel_rad", "joint_smoothness")}}
        for m in sp_methods
    ], ["method", "view_count", "effective_coverage", "feature_effective_coverage", "accuracy_rmse_mm", "joint_travel_rad", "joint_smoothness"])

    # 4. Cross-arm: i10 from R20, i7 from R18, i5 from R19 (corrected reach layout).
    r18, r19 = load_round(18), load_round(19)
    cross = {}
    for key, label, rows in (("i10", "AUBO i10", r20["rows"]), ("i7", "AUBO i7", r18["rows"]), ("i5", "AUBO i5", r19["rows"])):
        methods = ["mif_default", "nbv", "degeneracy_nbv", "visibility_cone", "feature_fmq", "gs_nbv"]
        cross[key] = summarise_block(rows, methods, "mif_default")
        cross[key]["label"] = label
        # Common 4 development parts for strict apples-to-apples cross-arm figures.
        common4 = ["flange", "bracket", "plate", "demo_part"]
        sub4 = [r for r in rows if r["part"] in common4]
        cross[key]["common4_overall"] = {
            m: {met: float(np.mean([r[met] for r in sub4 if r["method"] == m])) for met in
                ("effective_coverage", "feature_effective_coverage", "joint_travel_rad", "joint_smoothness", "view_count")}
            for m in methods
        }
    stats["cross_arm"] = cross
    write_csv(DATA / "table_cross_arm.csv", [
        {"arm": k, "part_scope": "all 6 parts" if k == "i10" else "4 development parts",
         "method": m,
         **{met: round(cross[k]["overall"][m][met]["mean"], 5) for met in
            ("view_count", "effective_coverage", "feature_effective_coverage", "accuracy_rmse_mm", "joint_travel_rad", "joint_smoothness")}}
        for k in ("i10", "i7", "i5") for m in cross[k]["methods"]
    ], ["arm", "part_scope", "method", "view_count", "effective_coverage", "feature_effective_coverage", "accuracy_rmse_mm", "joint_travel_rad", "joint_smoothness"])

    # 5. Budget sweep.
    sb = json.loads((SRC / "supp_budget.json").read_text(encoding="utf-8"))
    stats["budget"] = {}
    for mv, s in sb["budget_summary"].items():
        stats["budget"][mv] = {v["method"]: {met: v[met] for met in ("effective_coverage", "feature_effective_coverage", "accuracy_rmse_mm", "joint_travel_rad", "joint_smoothness", "view_count")} for v in s}
    write_csv(DATA / "table_budget.csv", [
        {"max_views": int(mv), "method": m, **{k: round(stats["budget"][mv][m][k], 5) for k in
                                              ("view_count", "effective_coverage", "feature_effective_coverage", "accuracy_rmse_mm", "joint_travel_rad", "joint_smoothness")}}
        for mv in sorted(stats["budget"], key=int) for m in ("mif_default", "nbv", "visibility_cone")
    ], ["max_views", "method", "view_count", "effective_coverage", "feature_effective_coverage", "accuracy_rmse_mm", "joint_travel_rad", "joint_smoothness"])

    # 6. Iteration trajectory R02..R21 + in-round sensitivity summaries.
    iters = []
    for rn in range(2, 22):
        d = load_round(rn)
        summ = {v["method"]: v for v in d.get("summary", [])}
        entry = {"round": rn, "note": d["note"], "wall_s": d.get("total_s"), "parts": d["parts"], "seeds": d["seeds"],
                 "arm": d.get("arm") or "i10", "rho_mode": d.get("rho_mode") or "uniform", "methods": {}}
        for m, v in summ.items():
            entry["methods"][m] = {k: v.get(k) for k in ("view_count", "coverage", "effective_coverage", "feature_effective_coverage", "accuracy_rmse_mm", "joint_travel_rad", "joint_smoothness", "plan_time_s")}
        iters.append(entry)
    stats["iterations"] = iters
    write_csv(DATA / "table_iterations.csv", [
        {"round": e["round"], "eff_mif": (e["methods"].get("mif_default") or e["methods"].get("r08_base") or {}).get("effective_coverage"),
         "feat_mif": (e["methods"].get("mif_default") or e["methods"].get("r08_base") or {}).get("feature_effective_coverage"),
         "note": e["note"][:200]} for e in iters
    ], ["round", "eff_mif", "feat_mif", "note"])

    # 7. Sensitivity summaries from R14 and R15 (each compared to R14 mif_default on identical 4 parts/seed).
    for rn in (14, 15):
        d = load_round(rn)
        stats[f"sensitivity_r{rn}"] = {v["method"]: v for v in d["summary"]}

    (DATA / "paper_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote stats bundle ->", DATA)
    print("Determinism max abs diff (R20 vs R21):", max_diff)
    print("Total table violations across ALL R20 runs:", sum(stats["main"]["overall"][m]["table_violations_sum"] for m in MAIN_METHODS))
    print("Total infeasible executed views across ALL R20 runs:", sum(stats["main"]["overall"][m]["infeasible_exec_sum"] for m in MAIN_METHODS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
