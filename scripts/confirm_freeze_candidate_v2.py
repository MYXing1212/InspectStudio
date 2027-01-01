#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pre-freeze DEV candidate confirmation (strictly before R36, DEV parts only).

Compares a small fixed shortlist of 4 MIF-ARM parameter candidates plus the
strongest DEV baseline (`yang_obs_fill`) on all 6 DEV parts, 3 photometric regimes
and all 5 draw seeds (SEEDS5), using the exact same bundle/cold-cache protocol as
formal rounds. This reduces seed-subsample (3-seed) noise before selecting the
single parameter dictionary written to `frozen_choice_v2.json`.

Never touches HOLDOUT_PARTS (asserted at runtime). Does not write or modify
`frozen_choice_v2.json` — the researcher records the chosen dictionary and
rationale explicitly in that file.
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import concurrent.futures as cf
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
for _p in (str(ROOT), str(ROOT / "python"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import infofield_v2_harness as H  # noqa: E402
from run_infofield_v2_iterations import V2_REF  # noqa: E402
from analyze_infofield_v2_rounds import paired_stats  # noqa: E402

DATA = ROOT / "paper" / "infofield_mif_arm" / "data"
# Shortlist grounded in R24/R26/R27/R31 DEV evidence (documented in DECISIONS_FOR_USER.md):
# R27/R31 showed w_div=0.8, w_info=0.3 strong on spatial; R31 j_wcov4 (w_cov=4.0, lambda_move=0.02)
# gave the highest mean effective coverage across all three regimes with low GUM and travel.
CANDS = {
    "cand_ref_v2ref": dict(V2_REF),
    "cand_wcov4": {**V2_REF, "w_cov": 4.0, "lambda_move": 0.02},
    "cand_wcov4_only": {**V2_REF, "w_cov": 4.0},
    "cand_wd08_wi03": {**V2_REF, "w_div": 0.8, "w_info": 0.3},
    "cand_wcov4_wd08_wi03": {**V2_REF, "w_cov": 4.0, "lambda_move": 0.02, "w_div": 0.8, "w_info": 0.3},
}
SEEDS5 = [11, 23, 37, 51, 67]


def _bundle_task(bundle):
    rows = []
    for seed in SEEDS5:
        task = dict(bundle["task"], seed=seed)
        r, _ = H.run_cell(task)
        rows.append(r)
    return rows


def main() -> int:
    parts = list(H.DEV_PARTS)
    assert not (set(parts) & set(H.HOLDOUT_PARTS)), "Leakage guard: HOLDOUT in pre-freeze confirmation"
    bundles = []
    for reg in ("nominal", "spatial", "stress"):
        for p in parts:
            for lbl, pay in CANDS.items():
                bundles.append({"task": {"part": p, "arm_key": "i10", "regime": reg, "label": lbl,
                                         "kind": "variant", "payload": pay, "max_views": 10,
                                         "collect_prefix": True}})
            bundles.append({"task": {"part": p, "arm_key": "i10", "regime": reg, "label": "yang_obs_fill",
                                     "kind": "yang", "payload": {**H.BASELINE_PAYLOADS["yang_obs_fill"], "_fixed_budget": True},
                                     "max_views": 10, "collect_prefix": True}})
    t0 = time.time()
    all_rows = []
    print(f"Pre-freeze DEV confirmation: {len(bundles)} bundles x {len(SEEDS5)} seeds = {len(bundles) * len(SEEDS5)} runs", flush=True)
    with cf.ProcessPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_bundle_task, b) for b in bundles]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            all_rows.extend(fut.result())
            if i % 15 == 0 or i == len(bundles):
                print(f"  {i}/{len(bundles)} bundles, rows={len(all_rows)}, elapsed={time.time() - t0:.0f}s", flush=True)

    labels = list(CANDS.keys()) + ["yang_obs_fill"]
    summary = {}
    for reg in ("nominal", "spatial", "stress"):
        summary[reg] = {}
        for lbl in labels:
            rr = [r for r in all_rows if r["method"] == lbl and r["regime"] == reg]
            def ms(k):
                vs = [float(r[k]) for r in rr if r.get(k) is not None and np.isfinite(float(r[k]))]
                return round(float(np.mean(vs)), 5) if vs else None
            summary[reg][lbl] = {
                "eff": ms("effective_coverage"), "feat": ms("feature_effective_coverage"),
                "eff_gc": ms("eff_over_geom_ceiling"), "rmse": ms("accuracy_rmse_mm"),
                "gum": ms("gum_std_unc_mm"), "trav": ms("joint_travel_rad"),
                "plan": ms("plan_time_s"), "n": len(rr),
            }
    # Paired comparisons of each MIF candidate vs yang_obs_fill on stress and spatial.
    paired = {}
    for reg in ("nominal", "spatial", "stress"):
        paired[reg] = {}
        for lbl in CANDS:
            d_a = {(r["part"], int(r["seed"])): r for r in all_rows if r["method"] == lbl and r["regime"] == reg}
            d_b = {(r["part"], int(r["seed"])): r for r in all_rows if r["method"] == "yang_obs_fill" and r["regime"] == reg}
            ks = sorted(set(d_a) & set(d_b))
            for met, hb in (("effective_coverage", True), ("gum_std_unc_mm", False), ("joint_travel_rad", False)):
                st = paired_stats([float(d_a[k][met]) for k in ks], [float(d_b[k][met]) for k in ks],
                                  [k[0] for k in ks], higher_better=hb)
                paired[reg][f"{lbl}__vs_yangfill__{met}"] = {
                    "diff": round(st["mean_diff_a_minus_b"], 5), "ci": [st["boot95_lo"], st["boot95_hi"]],
                    "p_part": st["p_part_wilcoxon"], "wins": st["wins"], "losses": st["losses"],
                }
    doc = {
        "purpose": "Pre-freeze DEV model selection support (R36 predecessor; DEV parts only, never holdout)",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "wall_time_s": round(time.time() - t0, 2),
        "candidates": {k: v for k, v in CANDS.items()},
        "seeds": SEEDS5,
        "summary": summary,
        "paired_vs_yang_obs_fill": paired,
        "rows": all_rows,
    }
    (DATA / "dev_freeze_confirmation.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== Summary (eff / gum / trav) ===")
    for reg in ("nominal", "spatial", "stress"):
        print(f"-- {reg} --")
        for lbl in labels:
            s = summary[reg][lbl]
            print(f"  {lbl:24s} eff={s['eff']:.4f} feat={s['feat']:.4f} gum={s['gum']:.4f} trav={s['trav']:.2f} plan={s['plan']:.1f}s")
    print(f"Saved {DATA / 'dev_freeze_confirmation.json'} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
