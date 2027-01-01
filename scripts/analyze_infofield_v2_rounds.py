#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Statistical analysis for Round-2 (R22-R41) MIF-ARM iterations.

Statistical rigour features addressing Round-1 review weaknesses:
* Two complementary units of analysis: per-seed paired Wilcoxon (n = n_parts * n_seeds)
  with Holm family-wise error correction, and conservative part-mean Wilcoxon on
  independent workpiece clusters (n = n_parts), plus part-level cluster bootstrap
  percentile 95% confidence intervals (B=2000 resamples over parts).
* Effect sizes: matched-pairs rank-biserial correlation and Cliff's delta.
* Pairwise common-mask RMSE (evaluated strictly on reference probes with valid
  fused error in BOTH methods of a pair), eliminating survivor-bias from naive
  per-method surviving-only RMSE.
* Ceiling-normalised effective coverage (eff / geom_ceiling), prefix-budget AUC,
  travel/cycle-time efficiency ratios, cross-arm and hyperparameter sensitivity tables.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "paper" / "infofield_mif_arm" / "data"
ROUNDS_DIR = DATA_DIR / "rounds_v2"

BASELINES_ALL = [
    "normal_raster", "visibility_cone", "nbv", "gs_nbv", "feature_fmq",
    "degeneracy_nbv", "gain_frontier", "yang_degeneracy_nbv", "yang_obs_fill",
]

METRIC_KEYS = [
    "effective_coverage", "coverage", "feature_effective_coverage",
    "accuracy_rmse_mm", "feature_rmse_mm", "gum_std_unc_mm", "p95_error_mm",
    "joint_travel_rad", "cycle_time_s", "joint_smoothness", "max_joint_step_rad",
    "plan_time_s", "view_count", "eff_over_geom_ceiling", "feat_over_feat_ceiling",
    "coverage_over_geom_ceiling", "prefix_auc_eff", "completeness_nn_mm", "density_uniformity",
]


class RoundData:
    def __init__(self, rid: int) -> None:
        self.rid = rid
        jpath = ROUNDS_DIR / f"round_{rid:02d}.json"
        self.doc = json.loads(jpath.read_text(encoding="utf-8"))
        self.rows: List[Dict[str, Any]] = self.doc.get("rows", [])
        self.meta = self.doc.get("meta", {})
        self.n_ref = 0
        self.idx_map: Dict[Tuple, int] = {}
        self.errs = np.zeros((0, 0), dtype=float)
        npath = ROUNDS_DIR / f"round_{rid:02d}_err.npz"
        if npath.exists() and self.rows:
            z = np.load(npath, allow_pickle=False)
            self.errs = np.asarray(z["errs"], dtype=float)
            self.n_ref = self.errs.shape[1] if self.errs.ndim == 2 and self.errs.size else 8000
        for i, r in enumerate(self.rows):
            k = (r["part"], r["arm"], r["regime"], r["method"], int(r["budget_views"]), int(r["seed"]))
            self.idx_map[k] = i

    def row_index(self, part: str, arm: str, regime: str, method: str, bviews: int, seed: int) -> Optional[int]:
        return self.idx_map.get((part, arm, regime, method, bviews, seed))

    def filter_rows(self, method: Optional[str] = None, regime: Optional[str] = None,
                    arm: Optional[str] = None, budget: Optional[int] = None) -> List[Dict[str, Any]]:
        out = []
        for r in self.rows:
            if method is not None and r["method"] != method:
                continue
            if regime is not None and r["regime"] != regime:
                continue
            if arm is not None and r["arm"] != arm:
                continue
            if budget is not None and int(r["budget_views"]) != int(budget):
                continue
            out.append(r)
        return out


def holm_adjust(pvals: Sequence[float]) -> List[float]:
    n = len(pvals)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: pvals[i])
    adj = [0.0] * n
    prev = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * float(pvals[idx])
        prev = max(prev, val)
        adj[idx] = min(1.0, prev)
    return adj


def rank_biserial(diffs: np.ndarray) -> float:
    d = diffs[np.abs(diffs) > 1e-12]
    if len(d) == 0:
        return 0.0
    # Rank by absolute magnitude with average ranks for ties.
    absd = np.abs(d)
    order = np.argsort(absd)
    ranks = np.empty(len(d), dtype=float)
    i = 0
    while i < len(d):
        j = i
        while j + 1 < len(d) and abs(absd[order[j + 1]] - absd[order[i]]) <= 1e-12:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    w_plus = float(np.sum(ranks[d > 0]))
    w_minus = float(np.sum(ranks[d < 0]))
    denom = w_plus + w_minus
    return (w_plus - w_minus) / denom if denom > 0 else 0.0


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return 0.0
    diff = a[:, None] - b[None, :]
    return float((np.sum(diff > 1e-12) - np.sum(diff < -1e-12)) / (len(a) * len(b)))


def paired_stats(a_vals: Sequence[float], b_vals: Sequence[float], parts: Sequence[str],
                 higher_better: bool = True, B: int = 2000, rng_seed: int = 202701) -> Dict[str, Any]:
    """Compare method A vs B (positive diff = A better if higher_better else negative diff better).

    We orient `oriented = (a - b)` and report raw mean difference `a - b` plus
    `a_better_rate` accounting for metric direction.
    """
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    parts_arr = np.asarray(parts, dtype=object)[ok]
    n = len(a)
    if n < 2:
        return {"n": n, "mean_a": float(a.mean()) if n else None, "mean_b": float(b.mean()) if n else None,
                "mean_diff": None, "p_raw": 1.0, "p_part_wilcoxon": 1.0}
    diff = a - b
    oriented = diff if higher_better else -diff
    if np.all(np.abs(diff) < 1e-15):
        p_seed = 1.0
    else:
        p_seed = float(wilcoxon(diff, zero_method="wilcox").pvalue)
    rb = rank_biserial(diff)  # positive = A has larger values
    # Part-cluster aggregation.
    uparts = sorted(set(parts_arr.tolist()))
    part_diffs = []
    for pt in uparts:
        sel = parts_arr == pt
        part_diffs.append(float(np.mean(diff[sel])))
    pd = np.asarray(part_diffs, dtype=float)
    p_part = float(wilcoxon(pd, zero_method="wilcox").pvalue) if (len(pd) >= 3 and np.any(np.abs(pd) > 1e-15)) else 1.0
    rng = np.random.default_rng(rng_seed)
    boots = np.empty(B, dtype=float)
    for bi in range(B):
        idx = rng.integers(0, len(pd), size=len(pd))
        boots[bi] = float(np.mean(pd[idx]))
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return {
        "n": n, "n_parts": len(uparts),
        "mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)),
        "mean_diff_a_minus_b": float(np.mean(diff)),
        "mean_diff_sd": float(np.std(diff, ddof=1)),
        "boot95_lo": round(ci_lo, 6), "boot95_hi": round(ci_hi, 6),
        "part_mean_diffs": {pt: round(d, 6) for pt, d in zip(uparts, part_diffs)},
        "p_raw": p_seed, "p_part_wilcoxon": round(p_part, 6),
        "rank_biserial": round(rb, 4), "cliffs_delta": round(cliffs_delta(a, b), 4),
        "oriented_effect_rb": round(rb if higher_better else -rb, 4),
        "wins": int(np.sum(oriented > 1e-12)), "losses": int(np.sum(oriented < -1e-12)), "ties": int(np.sum(np.abs(oriented) <= 1e-12)),
    }


def apply_holm_to_table(entries: List[Dict[str, Any]]) -> None:
    idxs = [i for i, e in enumerate(entries) if e.get("paired") and "p_raw" in e["paired"]]
    adj = holm_adjust([entries[i]["paired"]["p_raw"] for i in idxs])
    for i, pa in zip(idxs, adj):
        entries[i]["paired"]["p_holm"] = round(float(pa), 6)


def overview_table(rd: RoundData, methods: Sequence[str], regimes: Sequence[str],
                   arm: str = "i10", budget: Optional[int] = 10) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for reg in regimes:
        out[reg] = {}
        for m in methods:
            rows = rd.filter_rows(method=m, regime=reg, arm=arm, budget=budget)
            rec: Dict[str, Any] = {"n": len(rows)}
            for k in METRIC_KEYS:
                vals = np.array([float(r[k]) for r in rows if r.get(k) is not None and math.isfinite(float(r[k]))], dtype=float)
                if len(vals):
                    rec[k] = {"mean": round(float(np.mean(vals)), 5), "sd": round(float(np.std(vals)), 5)}
            # Derived efficiency ratios.
            eff = [r["effective_coverage"] for r in rows]
            trav = [max(float(r["joint_travel_rad"]), 1e-3) for r in rows]
            vcnt = [max(float(r["view_count"]), 1.0) for r in rows]
            rec["eff_per_rad"] = {"mean": round(float(np.mean(np.array(eff) / np.array(trav))), 5)}
            rec["eff_per_view"] = {"mean": round(float(np.mean(np.array(eff) / np.array(vcnt))), 5)}
            out[reg][m] = rec
    return out


def compare_against_ref(rd: RoundData, ref: str, methods: Sequence[str], regimes: Sequence[str],
                        metric: str = "effective_coverage", higher_better: bool = True,
                        arm: str = "i10", budget: Optional[int] = 10) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for reg in regimes:
        entries = []
        for m in methods:
            if m == ref:
                continue
            # Match on (part, seed).
            rows_m = {(r["part"], int(r["seed"])): r for r in rd.filter_rows(method=m, regime=reg, arm=arm, budget=budget)}
            rows_r = {(r["part"], int(r["seed"])): r for r in rd.filter_rows(method=ref, regime=reg, arm=arm, budget=budget)}
            keys = sorted(set(rows_m) & set(rows_r))
            va = [float(rows_r[k][metric]) if rows_r[k].get(metric) is not None else float("nan") for k in keys]
            vb = [float(rows_m[k][metric]) if rows_m[k].get(metric) is not None else float("nan") for k in keys]
            pts = [k[0] for k in keys]
            st = paired_stats(va, vb, pts, higher_better=higher_better)
            entries.append({"baseline": m, "ref": ref, "metric": metric, "paired": st})
        apply_holm_to_table(entries)
        out[reg] = entries
    return out


def common_mask_rmse_compare(rd: RoundData, ref: str, methods: Sequence[str], regimes: Sequence[str],
                             arm: str = "i10", budget: Optional[int] = 10) -> Dict[str, Any]:
    """Pairwise common-mask RMSE: for pair (ref, m) evaluate RMSE only on probes
    with finite fused error in BOTH runs of the same (part, seed)."""
    out: Dict[str, Any] = {}
    if not rd.errs.size:
        return out
    for reg in regimes:
        entries = []
        for m in methods:
            if m == ref:
                continue
            ra_list, rb_list, pts = [], [], []
            rows_ref = rd.filter_rows(method=ref, regime=reg, arm=arm, budget=budget)
            for rr in rows_ref:
                rm_idx = rd.row_index(rr["part"], rr["arm"], rr["regime"], m, int(rr["budget_views"]), int(rr["seed"]))
                if rm_idx is None:
                    continue
                ir = int(rr["_row_idx"]) if "_row_idx" in rr else rd.rows.index(rr)
                ea = rd.errs[ir]
                eb = rd.errs[rm_idx]
                ok = np.isfinite(ea) & np.isfinite(eb)
                if int(ok.sum()) < 20:
                    continue
                ra = math.sqrt(float(np.mean(ea[ok] ** 2)))
                rb = math.sqrt(float(np.mean(eb[ok] ** 2)))
                ra_list.append(ra)
                rb_list.append(rb)
                pts.append(rr["part"])
            if ra_list:
                st = paired_stats(ra_list, rb_list, pts, higher_better=False)
                entries.append({"baseline": m, "ref": ref, "metric": "pairwise_common_mask_rmse_mm",
                                "mean_common_probes_frac": round(float(np.mean([len(p) for p in pts])), 1) if False else None,
                                "paired": st})
        apply_holm_to_table(entries)
        out[reg] = entries
    return out


def add_internal_indices(rd: RoundData) -> None:
    for i, r in enumerate(rd.rows):
        r["_row_idx"] = i


def clean_internal(rd: RoundData) -> None:
    for r in rd.rows:
        r.pop("_row_idx", None)


def per_part_table(rd: RoundData, methods: Sequence[str], regimes: Sequence[str],
                   metric: str = "effective_coverage", arm: str = "i10", budget: Optional[int] = 10) -> Dict[str, Any]:
    parts = sorted({r["part"] for r in rd.rows})
    out: Dict[str, Any] = {}
    for reg in regimes:
        out[reg] = {}
        for m in methods:
            out[reg][m] = {}
            for p in parts:
                rows = [r for r in rd.filter_rows(method=m, regime=reg, arm=arm, budget=budget) if r["part"] == p]
                vals = [float(r[metric]) for r in rows if r.get(metric) is not None and math.isfinite(float(r[metric]))]
                out[reg][m][p] = round(float(np.mean(vals)), 5) if vals else None
    return out


def budget_curve_table(rd: RoundData, methods: Sequence[str], regimes: Sequence[str], arm: str = "i10") -> Dict[str, Any]:
    budgets = sorted({int(r["budget_views"]) for r in rd.rows})
    out: Dict[str, Any] = {}
    trapz = getattr(np, "trapezoid", None) or np.trapz
    for reg in regimes:
        out[reg] = {}
        for m in methods:
            curves = {}
            aucs_eff = []
            aucs_rmse = []
            for b in budgets:
                rows = rd.filter_rows(method=m, regime=reg, arm=arm, budget=b)
                e = np.mean([r["effective_coverage"] for r in rows]) if rows else float("nan")
                f = np.mean([r["feature_effective_coverage"] for r in rows]) if rows else float("nan")
                rm_vals = [r["accuracy_rmse_mm"] for r in rows if r.get("accuracy_rmse_mm") is not None]
                rm = np.mean(rm_vals) if rm_vals else float("nan")
                tr = np.mean([r["joint_travel_rad"] for r in rows]) if rows else float("nan")
                curves[str(b)] = {"eff": round(float(e), 5), "feat": round(float(f), 5),
                                  "rmse": round(float(rm), 5) if math.isfinite(rm) else None,
                                  "trav": round(float(tr), 4)}
            ks = np.array(budgets, dtype=float)
            es = np.array([curves[str(b)]["eff"] for b in budgets], dtype=float)
            aucs_eff = float(trapz(es, ks) / max(float(ks[-1] - ks[0]), 1.0)) if len(ks) > 1 else float(es[0])
            out[reg][m] = {"by_budget": curves, "auc_eff_over_K": round(aucs_eff, 5)}
    return out


def analyze_round(rid: int, frozen_method: str = "mif_arm_frozen") -> Dict[str, Any]:
    rd = RoundData(rid)
    add_internal_indices(rd)
    rows = rd.rows
    regimes = sorted({r["regime"] for r in rows})
    arms = sorted({r["arm"] for r in rows})
    budgets = sorted({int(r["budget_views"]) for r in rows})
    methods = sorted({r["method"] for r in rows})
    res: Dict[str, Any] = {
        "round": rid, "title": rd.doc["meta"].get("title", ""),
        "wall_time_s": rd.doc.get("wall_time_s"), "n_rows": len(rows),
        "n_errors": len(rd.doc.get("errors", [])), "regimes": regimes, "arms": arms, "budgets": budgets,
    }
    if rid == 41:
        res["result"] = rd.doc.get("result", {})
        return res

    res["overview"] = overview_table(rd, methods, regimes, arm=arms[0], budget=budgets[0]) if len(budgets) == 1 else None
    res["per_part_eff"] = per_part_table(rd, methods, regimes, metric="effective_coverage", arm=arms[0], budget=budgets[0])

    # Comparisons against obvious reference in each round.
    ref = None
    if rid in (25, 28):
        ref = "mif_v2_ref" if "mif_v2_ref" in methods else None
    elif rid in (36, 37) and frozen_method in methods:
        ref = frozen_method
    elif rid == 39 and "abl_full" in methods:
        ref = "abl_full"
    elif rid == 23:
        ref = "fov_rect_flangebasis"
    elif rid == 26:
        ref = "belief_post_s025"
    elif rid == 33:
        ref = "gs_on_base"
    elif rid == 30:
        ref = "safe_full_v2"
    if ref is not None and ref in methods:
        for met, hb in (("effective_coverage", True), ("feature_effective_coverage", True),
                        ("accuracy_rmse_mm", False), ("gum_std_unc_mm", False), ("joint_travel_rad", False)):
            res.setdefault("paired_vs_ref", {})[met] = compare_against_ref(rd, ref, methods, regimes, metric=met, higher_better=hb)
        res["common_mask_rmse_vs_ref"] = common_mask_rmse_compare(rd, ref, methods, regimes)

    # Cross-arm summary (R34, R38): compare MIF vs baselines per arm and per part-arm reachability.
    if rid in (34, 38) and len(arms) > 1:
        cross: Dict[str, Any] = {}
        mref = frozen_method if frozen_method in methods else "mif_v2_cand"
        for a in arms:
            cross[a] = {}
            for reg in regimes:
                cross[a][reg] = compare_against_ref(rd, mref, [m for m in methods if m != mref], [reg], metric="effective_coverage", higher_better=True, arm=a)
        res["cross_arm_vs_ref"] = {"ref": mref, "table": cross}
        res["cross_arm_overview"] = {a: overview_table(rd, methods, regimes, arm=a, budget=10) for a in arms}
        res["cross_arm_per_part_eff"] = {a: per_part_table(rd, methods, regimes, metric="effective_coverage", arm=a, budget=10) for a in arms}

    if rid == 40:
        res["budget_curves"] = budget_curve_table(rd, methods, regimes, arm="i10")

    clean_internal(rd)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", default="", help="comma-separated list; default = all existing round files")
    args = ap.parse_args()
    if args.rounds:
        rids = sorted({int(x) for x in args.rounds.split(",") if x.strip()})
    else:
        rids = sorted(int(p.stem.split("_")[1]) for p in ROUNDS_DIR.glob("round_*.json") if not p.name.endswith(".running.json"))
    stats = {}
    for rid in rids:
        if (ROUNDS_DIR / f"round_{rid:02d}.json").exists():
            try:
                stats[f"R{rid}"] = analyze_round(rid)
                print(f"analyzed R{rid}: n_rows={stats[f'R{rid}']['n_rows']} errors={stats[f'R{rid}']['n_errors']}", flush=True)
            except Exception as e:
                print(f"failed analyzing R{rid}: {type(e).__name__}: {e}", flush=True)
    out_json = DATA_DIR / "round2_stats.json"
    out_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_json} with {len(stats)} rounds.", flush=True)


if __name__ == "__main__":
    main()
