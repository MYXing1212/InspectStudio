#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare qualitative 3D viewpoint + surface survival assets for Round-2 figures.

Runs AFTER parameter freezing (reads frozen_params_v2.json for MIF-ARM) on held-out
parts under the stress photometric regime, and saves per-reference-probe survival
masks, per-view camera poses/axes/rotations and robot joint configurations so the
figure script can render 3D views coloured by actual simulated measurement survival.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "python"), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import infofield_v2_harness as H  # noqa: E402
from sim import mif_arm_planner as mp  # noqa: E402

DATA = ROOT / "paper" / "infofield_mif_arm" / "data"


def run_one_asset(part: str, regime: str) -> dict:
    frozen = json.loads((DATA / "frozen_params_v2.json").read_text(encoding="utf-8"))
    Vw, T, arm, met, table_z, place_mm = H.get_context(part, "i10", regime)
    center = (Vw.min(0) + Vw.max(0)) * 0.5
    methods = [
        ("mif_arm_frozen", "variant", dict(frozen["params"]), "MIF-ARM (proposed)"),
        ("nbv", "baseline", dict(H.BASELINE_PAYLOADS["nbv"]), "Greedy NBV (fair)"),
        ("yang_obs_fill", "yang", {**H.BASELINE_PAYLOADS["yang_obs_fill"], "_fixed_budget": True}, "Yang view score (full budget)"),
        ("yang_degeneracy_nbv", "yang", {**H.BASELINE_PAYLOADS["yang_degeneracy_nbv"], "_fixed_budget": False}, "Yang degeneracy NBV (orig. stop)"),
    ]
    out_methods = []
    for label, kind, pay, disp in methods:
        oc, ps = H._plan_trajectory(label, kind, pay, Vw, T, arm, met, 10)
        rcams = getattr(oc, "r_cams", None) or [arm.sensor_frame(q)[2] for q in oc.q_list]
        m = met.evaluate_views(oc.positions_mm, oc.axes, seed=11, rotations=rcams, return_details=True)
        tr = mp.trajectory_metrics(np.asarray(oc.q_list, dtype=float)) if oc.q_list else {"joint_travel_rad": 0.0}
        out_methods.append({
            "label": label, "display": disp, "kind": kind,
            "positions_mm": [np.asarray(p, dtype=float).tolist() for p in oc.positions_mm],
            "axes": [np.asarray(a, dtype=float).tolist() for a in oc.axes],
            "r_cams": [np.asarray(r, dtype=float).tolist() for r in rcams],
            "q_list": [np.asarray(q, dtype=float).tolist() for q in oc.q_list],
            "surviving_mask": np.asarray(m["surviving_mask"], dtype=bool).tolist(),
            "probe_err_mm": [None if not np.isfinite(x) else round(float(x), 5) for x in m["probe_err_mm"]],
            "metrics": {
                "eff": round(m["effective_coverage"], 5),
                "feat": round(m["feature_effective_coverage"], 5),
                "cov": round(m["coverage"], 5),
                "rmse": round(m["accuracy_rmse_mm"], 5) if np.isfinite(m["accuracy_rmse_mm"]) else None,
                "gum": round(m["gum_std_unc_mm"], 5) if np.isfinite(m["gum_std_unc_mm"]) else None,
                "trav": round(float(tr["joint_travel_rad"]), 3),
                "views": len(oc.positions_mm),
            },
        })
    # Reference probe positions & triangle->nearest probe mapping for per-face colouring.
    from scipy.spatial import cKDTree
    tri_c = Vw[T].mean(axis=1)
    _, nn = cKDTree(met.ref_points).query(tri_c, k=1)
    return {
        "part": part, "regime": regime, "place_mm": list(place_mm), "table_z": float(table_z),
        "methods": out_methods,
        "_Vw": Vw.tolist(), "_T": T.tolist(), "_tri_nn": np.asarray(nn, dtype=int).tolist(),
        "_ref_pts": np.asarray(met.ref_points, dtype=float).tolist(),
        "_rho_local": np.asarray(met.local_reflectance(met.ref_points), dtype=float).tolist(),
    }


def main() -> None:
    # Two contrasting held-out parts: a complex curved automotive tower and a tray/panel.
    targets = [("shock_tower", "stress"), ("car_door", "stress"), ("flange", "stress")]
    results = []
    for part, reg in targets:
        print(f"Running figure assets for {part} ({reg})...", flush=True)
        r = run_one_asset(part, reg)
        for m in r["methods"]:
            print(f"  {m['label']:24s} views={m['metrics']['views']:2d} eff={m['metrics']['eff']:.4f} trav={m['metrics']['trav']:.2f}", flush=True)
        results.append(r)

    npz_dict = {}
    meta = []
    for r in results:
        tag = f"{r['part']}_{r['regime']}"
        npz_dict[f"{tag}_Vw"] = np.asarray(r["_Vw"], dtype=np.float32)
        npz_dict[f"{tag}_T"] = np.asarray(r["_T"], dtype=np.int32)
        npz_dict[f"{tag}_tri_nn"] = np.asarray(r["_tri_nn"], dtype=np.int32)
        npz_dict[f"{tag}_ref_pts"] = np.asarray(r["_ref_pts"], dtype=np.float32)
        npz_dict[f"{tag}_rho_local"] = np.asarray(r["_rho_local"], dtype=np.float32)
        mm = []
        for m in r["methods"]:
            mm.append({k: v for k, v in m.items() if k not in ("surviving_mask",)})
        meta.append({"part": r["part"], "regime": r["regime"], "place_mm": r["place_mm"],
                     "table_z": r["table_z"], "methods": mm})
        for m in r["methods"]:
            npz_dict[f"{tag}_{m['label']}_surv"] = np.asarray(m["surviving_mask"], dtype=bool)
    np.savez_compressed(DATA / "v2_figure_assets.npz", **npz_dict)
    (DATA / "v2_figure_assets.json").write_text(json.dumps({"scenes": meta}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved v2_figure_assets.npz and .json", flush=True)


if __name__ == "__main__":
    main()
