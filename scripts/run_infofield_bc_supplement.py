#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Supplementary experiments for the MIF-ARM paper (separate JSON outputs, no log race).

Modes:
  spatial5  -- albedo mismatch on 6 parts x 5 draw seeds (closed-loop feedback variants).
  budget    -- view-budget sweep (max_views in 4, 6, 8; 10 comes from Round 20).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "python"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_infofield_bc_study as drv  # noqa: E402
from sim import mif_arm_planner as mp  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["spatial5", "budget"])
    args = ap.parse_args()

    out_root = ROOT / "results" / "research" / "infofield_bc"
    parts6 = ["flange", "bracket", "plate", "demo_part", "link_1", "link_3"]
    seeds5 = [11, 23, 37, 51, 67]
    t0 = time.perf_counter()

    if args.kind == "spatial5":
        cache = {}
        variants = {
            "mif_default": {},
            "fb_obs": {"feedback_source": "observed"},
            "fb_hybrid": {"feedback_source": "hybrid"},
            "mif_no_loop": {"closed_loop": False},
            "mif_no_gs": {"use_gs_prior": False},
            "mif_no_loop_no_gs": {"closed_loop": False, "use_gs_prior": False},
        }
        tasks = [(k, "variant", v) for k, v in variants.items()] + [
            (b, "baseline", dict(drv.BASELINES[b])) for b in ("nbv", "visibility_cone")
        ]
        rows = []
        for part in parts6:
            for label, kind, payload in tasks:
                for sd in seeds5:
                    rows.append(drv.run_single(part, label, kind, payload, sd, 10, cache, rho_mode="spatial"))
            print(f"[spatial5] {part} done ({time.perf_counter() - t0:.1f}s)", flush=True)
        rec = {
            "kind": "spatial5", "rho_mode": "spatial", "parts": parts6, "seeds": seeds5,
            "total_s": round(time.perf_counter() - t0, 2),
            "summary": drv.aggregate(rows), "by_part": {p: drv.aggregate([r for r in rows if r["part"] == p]) for p in parts6},
            "rows": rows,
        }
        (out_root / "supp_spatial5.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        rows = []
        for mv in (4, 6, 8):
            cache = {}
            tasks = [("mif_default", "variant", {})] + [
                (b, "baseline", dict(drv.BASELINES[b], max_views=int(mv)))
                for b in ("nbv", "visibility_cone")
            ]
            for part in parts6:
                for label, kind, payload in tasks:
                    for sd in seeds5:
                        row = drv.run_single(part, label, kind, payload, sd, mv, cache, rho_mode="uniform")
                        row["budget_max_views"] = mv
                        rows.append(row)
            print(f"[budget] max_views={mv} done ({time.perf_counter() - t0:.1f}s)", flush=True)
        rec = {
            "kind": "budget", "parts": parts6, "seeds": seeds5,
            "total_s": round(time.perf_counter() - t0, 2), "rows": rows,
        }
        # Aggregate by (max_views, method).
        budget_summary = {}
        for mv in (4, 6, 8, 10):
            if mv == 10:
                r20 = json.loads((out_root / "rounds" / "round_20.json").read_text(encoding="utf-8"))
                sub = [r for r in r20["rows"] if r["method"] in ("mif_default", "nbv", "visibility_cone")]
            else:
                sub = [r for r in rows if int(r["budget_max_views"]) == mv]
            if not sub:
                continue
            budget_summary[str(mv)] = drv.aggregate(sub)
        rec["budget_summary"] = budget_summary
        (out_root / "supp_budget.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    print("done ->", args.kind)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
