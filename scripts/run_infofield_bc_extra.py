#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Additional paired evidence for the MIF-ARM paper (run after spatial5/budget).

Produces two standalone JSON files (never touches shared iteration log):
  1. supp_posthoc_fill.json : posthoc_fill on 6 parts x 5 seeds (paired with R20/R21).
  2. supp_prefix_curves.json: cumulative effective & feature effective coverage as a
     function of executed view index k=1..10, under both nominal (uniform rho) and
     spatially varying unknown albedo (spatial rho), across 3 evaluation seeds.
"""

from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "python"), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_infofield_bc_study as drv  # noqa: E402
from sim import mif_arm_planner as mp  # noqa: E402


def main() -> int:
    out_root = ROOT / "results" / "research" / "infofield_bc"
    parts6 = ["flange", "bracket", "plate", "demo_part", "link_1", "link_3"]
    seeds5 = [11, 23, 37, 51, 67]
    t0 = time.perf_counter()

    # 1. posthoc_fill on full 6x5 protocol (run once per part).
    cache = {}
    rows = []
    for part in parts6:
        for sd in seeds5:
            rows.append(drv.run_single(part, "posthoc_fill", "variant", {"_posthoc": "fill"}, sd, 10, cache))
        print(f"[extra] posthoc_fill {part} done ({time.perf_counter() - t0:.1f}s)", flush=True)
    rec = {
        "kind": "posthoc_fill", "parts": parts6, "seeds": seeds5,
        "total_s": round(time.perf_counter() - t0, 2),
        "summary": drv.aggregate(rows), "rows": rows,
    }
    (out_root / "supp_posthoc_fill.json").write_text(__import__("json").dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Prefix cumulative coverage curves (planner executed sequence prefixes).
    variants = {
        "mif_default": {},
        "fb_obs": {"feedback_source": "observed"},
        "fb_hybrid": {"feedback_source": "hybrid"},
        "mif_no_loop_no_gs": {"closed_loop": False, "use_gs_prior": False},
    }
    seeds3 = [11, 23, 37]
    curves = []
    for rho_mode in ("uniform", "spatial"):
        for part in parts6:
            seqs = {}
            Vw, T = drv.load_part(part, drv.ARM_CONFIGS["i10"][1])
            from sim import arm_feasible, scan_metrology
            table_z = drv.ARM_CONFIGS["i10"][2]
            for label, payload in variants.items():
                arm = arm_feasible.ArmModel(str(drv.ROOT / drv.ARM_CONFIGS["i10"][0]), min_table_clearance_mm=15.0)
                arm.attach_workpiece(Vw, T, table_z_mm=table_z)
                met = scan_metrology.ScanMetrology(
                    Vw, T, config=scan_metrology.MetrologyConfig(table_z_mm=table_z, rho_mode=rho_mode),
                    n_probes=3000, n_reference=5000, seed=20261231,
                )
                params = replace(mp.PlanParams(max_views=10), **dict(payload))
                planner = mp.MifArmPlanner(
                    vertices_mm=Vw, triangles=T, arm=arm, met=met, params=params,
                    workpiece_center_mm=(Vw.min(0) + Vw.max(0)) * 0.5,
                )
                out = planner.plan(label)
                seqs[label] = (out.positions_mm, out.axes, met)
            # NBV baseline sequence (independent reconstruction).
            arm = arm_feasible.ArmModel(str(drv.ROOT / drv.ARM_CONFIGS["i10"][0]), min_table_clearance_mm=15.0)
            table_z = drv.ARM_CONFIGS["i10"][2]
            arm.attach_workpiece(Vw, T, table_z_mm=table_z)
            met_nbv = scan_metrology.ScanMetrology(
                Vw, T, config=scan_metrology.MetrologyConfig(table_z_mm=table_z, rho_mode=rho_mode),
                n_probes=3000, n_reference=5000, seed=20261231,
            )
            out_nbv = mp.run_baseline("nbv", vertices_mm=Vw, triangles_mm=T, arm=arm, met=met_nbv, max_views=10, options=dict(drv.BASELINES["nbv"]))
            seqs["nbv"] = (out_nbv.positions_mm, out_nbv.axes, met_nbv)

            for label, (pos, axs, met) in seqs.items():
                for sd in seeds3:
                    cum_eff, cum_feat, cum_cov = [], [], []
                    for k in range(1, len(pos) + 1):
                        m = met.evaluate_views(pos[:k], axs[:k], seed=sd)
                        cum_eff.append(float(m["effective_coverage"]))
                        cum_feat.append(float(m["feature_effective_coverage"]))
                        cum_cov.append(float(m["coverage"]))
                    curves.append({
                        "rho_mode": rho_mode, "part": part, "method": label, "seed": sd,
                        "view_k": list(range(1, len(pos) + 1)),
                        "cum_effective_coverage": cum_eff,
                        "cum_feature_effective_coverage": cum_feat,
                        "cum_geometric_coverage": cum_cov,
                    })
            print(f"[extra] prefix curves {rho_mode} {part} done ({time.perf_counter() - t0:.1f}s)", flush=True)
    (out_root / "supp_prefix_curves.json").write_text(__import__("json").dumps({"curves": curves}, indent=2), encoding="utf-8")
    print(f"[extra] all done in {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
