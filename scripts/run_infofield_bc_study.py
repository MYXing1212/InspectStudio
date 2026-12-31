#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Driver for the MIF-ARM (InfoField3D cut B + C) study and 20-iteration log.

Examples
--------
Single configuration run (development suite):

    .venv/Scripts/python.exe scripts/run_infofield_bc_study.py \
        --out results/research/infofield_bc --round 3 \
        --note "inner travel regularisation decoupled from outer score" \
        --variants mif_default,mif_no_manifold --suite dev

Full benchmark for the final paper tables:

    .venv/Scripts/python.exe scripts/run_infofield_bc_study.py \
        --out results/research/infofield_bc --round 20 --suite full \
        --variants mif_default --baselines visibility_cone,nbv,feature_fmq,gs_nbv,normal_raster,degeneracy_nbv

Every invocation writes ``rounds/round_XX.json`` (all raw runs + per-method
aggregates + parameter payloads + timing) and appends a human-readable block to
``iterations_log.md``.  Nothing under ``results/research`` is used by planners at
runtime.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import inspect_studio  # noqa: E402,F401  -- registers CUDA/kernel DLL directories
import open3d as o3d  # noqa: E402

from sim import arm_feasible, mif_arm_planner as mp, scan_metrology  # noqa: E402

# Fixed experiment cell (declared, not hidden in code paths).
ARM_URDF = ROOT / "resources" / "URDF" / "aubo_i10" / "aubo_i10.urdf"
WORKPIECE_PLACE_MM = np.array([600.0, 0.0, 60.0])   # AABB bottom-centre placement on the table
TABLE_Z_MM = 60.0

# Optional alternative arms for cross-robot generalisation (placement chosen by
# reach envelope so that the nominal 490 mm standoff lies inside the workspace).
ARM_CONFIGS: Dict[str, tuple[str, List[float], float]] = {
    "i10": ("resources/URDF/aubo_i10/aubo_i10.urdf", [600.0, 0.0, 60.0], 60.0),
    "i7": ("resources/URDF/aubo_i7/aubo_i7.urdf", [460.0, 0.0, 40.0], 40.0),
    "i5": ("resources/URDF/aubo_i5/aubo_i5.urdf", [330.0, 0.0, 40.0], 40.0),
}

# Catalogue of workpieces (label -> STL path relative to repo).
PARTS: Dict[str, str] = {
    "flange": "tests/data/flange_housing.stl",
    "bracket": "tests/data/structural_bracket.stl",
    "plate": "tests/data/gantry_plate.stl",
    "demo_part": "configs/demo_part.stl",
    "link_1": "tests/data/fanuc_crx10ia_link_1_mm.stl",
    "link_3": "tests/data/fanuc_crx10ia_link_3_mm.stl",
}

# Named variants for our planner (all are explicit parameter payloads).
VARIANTS: Dict[str, Dict[str, Any]] = {
    "mif_default": {},  # full MIF-ARM defaults from PlanParams
    "mif_no_manifold": {"optimize_on_manifold": False},
    "mif_no_loop": {"closed_loop": False},
    "mif_no_gs": {"use_gs_prior": False},
    "mif_task_only_field": {"field_mode": "task_only"},
    "mif_no_move_cost": {"lambda_move": 0.0},
    "mif_post_filter_only": {"optimize_on_manifold": False, "closed_loop": False, "use_gs_prior": False},
}

BASELINES: Dict[str, Dict[str, Any]] = {
    "normal_raster": {"spacing_mm": 18.0},
    "visibility_cone": {"spacing_mm": 14.0, "target_fraction": 0.98},
    "nbv": {"spacing_mm": 14.0, "target_fraction": 0.98},
    "gs_nbv": {"spacing_mm": 14.0, "target_fraction": 0.98, "top_k": 24, "render_width": 96, "render_height": 64},
    "feature_fmq": {"spacing_mm": 14.0, "max_views": 10},
    "degeneracy_nbv": {"spacing_mm": 14.0, "max_views": 10, "max_candidates": 120},
    "gain_frontier": {"spacing_mm": 14.0, "max_views": 10},
}


def load_part(name: str, place_mm: Sequence[float] = WORKPIECE_PLACE_MM) -> np.ndarray:
    mesh = o3d.io.read_triangle_mesh(str(ROOT / PARTS[name]))
    v = np.asarray(mesh.vertices, dtype=float)
    t = np.asarray(mesh.triangles, dtype=np.int64)
    cx, cy = 0.5 * (v.min(0) + v.max(0))[:2]
    shift = np.asarray(place_mm, dtype=float) - np.array([cx, cy, v.min(0)[2]])
    return v + shift, t


def run_single(
    part_name: str,
    method_label: str,
    kind: str,                 # "variant" | "baseline"
    payload: Mapping[str, Any],
    seed: int,
    max_views: int,
    cache: Dict[Any, Any],
    rho_mode: str = "uniform",
    arm_key: str = "i10",
) -> Dict[str, Any]:
    """Run one (part, method, seed) combination and compute independent metrics.

    Planners are deterministic functions of (part, URDF, params, prior model);
    for multiple metrology draw seeds we plan once per configuration and evaluate
    each draw seed independently on the held-out reference probes.
    """
    urdf_rel, place_mm, table_z = ARM_CONFIGS[arm_key]
    part_key = (part_name, rho_mode, arm_key)
    if part_key not in cache:
        Vw, T = load_part(part_name, place_mm)
        arm = arm_feasible.ArmModel(str(ROOT / urdf_rel), min_table_clearance_mm=15.0)
        arm.attach_workpiece(Vw, T, table_z_mm=table_z)
        met_cfg = scan_metrology.MetrologyConfig(table_z_mm=table_z, rho_mode=rho_mode)
        met = scan_metrology.ScanMetrology(Vw, T, config=met_cfg, n_probes=3000, n_reference=5000, seed=20261231)
        cache[part_key] = (Vw, T, arm, met)
    Vw, T, arm, met = cache[part_key]

    plan_key = ("plan", part_key, method_label, kind, json.dumps(dict(payload), sort_keys=True), int(max_views))
    if plan_key not in cache:
        # Cold-cache timing fairness: never let earlier methods' IK/feasibility cache
        # entries leak into a later method's reported planning time.
        arm._ik_cache.clear()
        arm._cache.clear()
        if hasattr(arm, "_clr_cache"):
            arm._clr_cache.clear()
        if kind == "variant":
            payload_d = dict(payload)
            posthoc_mode = payload_d.pop("_posthoc", None)
            params = mp.PlanParams(max_views=int(max_views))
            params = replace(params, **payload_d) if payload_d else params
            planner = mp.MifArmPlanner(
                vertices_mm=Vw, triangles=T, arm=arm, met=met, params=params,
                workpiece_center_mm=(Vw.min(0) + Vw.max(0)) * 0.5,
            )
            out = planner.plan_posthoc(posthoc_mode) if posthoc_mode else planner.plan(method_label)
        else:
            out = mp.run_baseline(
                str(method_label), vertices_mm=Vw, triangles_mm=T, arm=arm, met=met,
                max_views=int(max_views), options=dict(payload),
            )
        cache[plan_key] = (out, out.plan_time_s, out.stats)
    out, plan_time, pstats = cache[plan_key]
    t0 = time.perf_counter()

    # Independent metrology on the held-out reference probes (multiple draw seeds
    # are handled by caller-supplied `seed`).
    m = met.evaluate_views(out.positions_mm, out.axes, seed=int(seed))
    q_series = np.asarray(out.q_list, dtype=float) if out.q_list else np.zeros((0, 6))
    tr = mp.trajectory_metrics(q_series)

    # Joint path travel and execution feasibility of the executed sequence.
    min_clear = float("inf")
    min_tbl = float("inf")
    collisions = 0
    table_viol = 0
    for q in out.q_list:
        clr, tclr = arm.clearance_detail(q)
        min_clear = min(min_clear, clr)
        min_tbl = min(min_tbl, tclr)
        if tclr < arm.min_table_clearance_mm:
            table_viol += 1
        if not arm.feasible(q):
            collisions += 1
    # Approximate cycle time: move segments with v_max = 2 rad/s, a_max = 4 rad/s^2
    # trapezoidal profile + 0.2 s frame acquisition per station.
    v_max, a_max = 2.0, 4.0
    move_t = 0.0
    for i in range(1, len(q_series)):
        d = np.abs(q_series[i] - q_series[i - 1])
        # Peak-joint trapezoidal estimate per axis.
        t_axis = np.where(d > v_max * v_max / a_max, d / v_max + v_max / a_max, 2.0 * np.sqrt(d / a_max))
        move_t += float(np.max(t_axis)) if len(t_axis) else 0.0
    cycle_time = move_t + 0.2 * len(q_series)

    row: Dict[str, Any] = {
        "part": part_name,
        "arm": arm_key,
        "method": method_label,
        "kind": kind,
        "seed": int(seed),
        "plan_time_s": round(float(plan_time), 4),
        "wall_s": round(time.perf_counter() - t0, 4),
        "view_count": int(len(out.positions_mm)),
        "coverage": round(m["coverage"], 5),
        "effective_coverage": round(m["effective_coverage"], 5),
        "feature_effective_coverage": round(m["feature_effective_coverage"], 5),
        "accuracy_rmse_mm": round(m["accuracy_rmse_mm"], 5),
        "accuracy_mae_mm": round(m["accuracy_mae_mm"], 5),
        "p95_error_mm": round(m["p95_error_mm"], 5) if math.isfinite(m["p95_error_mm"]) else None,
        "completeness_nn_mm": round(m["completeness_nn_mm"], 4),
        "density_uniformity": round(m["density_uniformity"], 4),
        "joint_travel_rad": round(tr["joint_travel_rad"], 4),
        "joint_smoothness": round(tr["joint_smoothness"], 4),
        "max_joint_step_rad": round(tr["max_joint_step_rad"], 4),
        "cycle_time_s": round(cycle_time, 3),
        "min_clearance_mm": round(min_clear, 2) if math.isfinite(min_clear) else None,
        "min_table_clearance_mm": round(min_tbl, 2) if math.isfinite(min_tbl) else None,
        "table_violations": int(table_viol),
        "infeasible_exec_views": int(collisions),
        "rejected_ik_total": int(pstats.get("rejected_ik_total", pstats.get("rejected_execution_views", 0))),
        "mean_j_gain_inner_pct": round(float(pstats.get("mean_j_gain_inner_pct", 0.0)), 2),
        "stop_reason": pstats.get("stop_reason", ""),
        "posthoc_drop_fraction": pstats.get("posthoc_drop_fraction"),
        "posthoc_cartesian_proposed": pstats.get("posthoc_cartesian_proposed", 0),
        "gate_calls": int(pstats.get("gate_calls", 0)),
        "gate_pass": int(pstats.get("gate_pass", 0)),
        "gate_ik_fail": int(pstats.get("gate_ik_fail", 0)),
        "gate_limits": int(pstats.get("gate_limits", 0)),
        "gate_collision": int(pstats.get("gate_collision", 0)),
        "gate_singular": int(pstats.get("gate_singular", 0)),
        "gate_table": int(pstats.get("gate_table", 0)),
    }
    return row


def aggregate(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    by_method: Dict[str, List[Mapping[str, Any]]] = {}
    for r in rows:
        by_method.setdefault(str(r["method"]), []).append(r)
    keys = [
        "coverage", "effective_coverage", "feature_effective_coverage",
        "accuracy_rmse_mm", "accuracy_mae_mm", "p95_error_mm", "completeness_nn_mm",
        "view_count", "joint_travel_rad", "joint_smoothness", "max_joint_step_rad",
        "cycle_time_s", "plan_time_s", "infeasible_exec_views", "density_uniformity", "table_violations",
    ]
    summary = []
    for method in sorted(by_method):
        items = by_method[method]
        entry: Dict[str, Any] = {"method": method, "runs": len(items)}
        for k in keys:
            vals = [float(i[k]) for i in items if i.get(k) is not None and math.isfinite(float(i[k]))]
            entry[k] = round(float(np.mean(vals)), 5) if vals else None
            entry[k + "_std"] = round(float(np.std(vals)), 5) if vals else None
        # Reachability/rejection diagnostics only exist for some methods.
        rej = [float(i["rejected_ik_total"]) for i in items]
        entry["mean_rejected_candidates"] = round(float(np.mean(rej)), 2)
        summary.append(entry)
    summary.sort(key=lambda e: (-(e["effective_coverage"] or 0.0)))
    return summary


def format_table(summary: Sequence[Mapping[str, Any]]) -> str:
    cols = [
        ("method", "method"), ("view_count", "views"), ("coverage", "cov"),
        ("effective_coverage", "eff_cov"), ("feature_effective_coverage", "feat_cov"),
        ("accuracy_rmse_mm", "rmse"), ("joint_travel_rad", "travel"),
        ("joint_smoothness", "smooth"), ("cycle_time_s", "cycle_s"),
        ("plan_time_s", "plan_s"), ("infeasible_exec_views", "infeas"),
    ]
    head = " | ".join(label for _k, label in cols)
    sep = "|".join("---" for _ in cols)
    lines = [head, sep]
    for row in summary:
        cells = []
        for key, _label in cols:
            v = row.get(key)
            if isinstance(v, float):
                cells.append(f"{v:.4f}" if abs(v) < 10 else f"{v:.2f}")
            else:
                cells.append(str(v))
        lines.append(" | ".join(cells))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/research/infofield_bc")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--suite", default="dev", choices=["dev", "full"])
    ap.add_argument("--parts", default="")
    ap.add_argument("--variants", default="mif_default")
    ap.add_argument("--baselines", default="")
    ap.add_argument("--max-views", type=int, default=10)
    ap.add_argument("--draw-seeds", default="11")
    ap.add_argument("--rho-mode", default="uniform", choices=["uniform", "spatial"])
    ap.add_argument("--arm", default="i10", choices=sorted(ARM_CONFIGS))
    ap.add_argument("--variant-overrides", default="{}",
                    help='JSON: {"variant_name": {"param": value}} extra overrides for named variants')
    ap.add_argument("--extra-variants", default="{}",
                    help='JSON: {"new_name": {"param": value}} ad-hoc variants for this round')
    args = ap.parse_args(argv)

    out_root = Path(args.out)
    (out_root / "rounds").mkdir(parents=True, exist_ok=True)

    if args.parts:
        parts = [p for p in args.parts.split(",") if p in PARTS]
    elif args.suite == "full":
        parts = ["flange", "bracket", "plate", "demo_part"]
    else:
        parts = ["flange", "bracket"]

    tasks: List[tuple[str, str, Dict[str, Any]]] = []
    all_variants = dict(VARIANTS)
    all_variants.update(json.loads(args.extra_variants))
    overrides = json.loads(args.variant_overrides)
    for name in [v for v in args.variants.split(",") if v]:
        if name not in all_variants:
            raise SystemExit(f"unknown variant {name!r}; known: {sorted(all_variants)}")
        payload = dict(all_variants[name])
        payload.update(overrides.get(name, {}))
        tasks.append((name, "variant", payload))
    baseline_names = [b for b in args.baselines.split(",") if b] if args.baselines else []
    for b in baseline_names:
        if b not in BASELINES:
            raise SystemExit(f"unknown baseline {b!r}")
        tasks.append((b, "baseline", dict(BASELINES[b])))

    seeds = [int(s) for s in args.draw_seeds.split(",") if s]
    rows: List[Dict[str, Any]] = []
    cache: Dict[str, Any] = {}
    t_all = time.perf_counter()
    for part in parts:
        for label, kind, payload in tasks:
            for sd in seeds:
                row = run_single(part, label, kind, payload, sd, args.max_views, cache, rho_mode=args.rho_mode, arm_key=args.arm)
                rows.append(row)
        print(f"[round {args.round}] part {part} done ({len(rows)} runs, {time.perf_counter() - t_all:.1f}s)", flush=True)

    summary = aggregate(rows)
    by_part: Dict[str, List[Dict[str, Any]]] = {}
    for part in parts:
        by_part[part] = aggregate([r for r in rows if r["part"] == part])
    record = {
        "by_part": by_part,
        "round": int(args.round),
        "note": args.note,
        "suite": args.suite,
        "parts": parts,
        "seeds": seeds,
        "max_views": int(args.max_views),
        "rho_mode": args.rho_mode,
        "arm": args.arm,
        "variants": {name: payload for name, _kind, payload in tasks},
        "total_s": round(time.perf_counter() - t_all, 2),
        "summary": summary,
        "rows": rows,
    }
    path = out_root / "rounds" / f"round_{int(args.round):02d}.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    table = format_table(summary)
    log_path = out_root / "iterations_log.md"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"\n## Round {int(args.round):02d} -- {args.note}\n\n")
        fh.write(f"- suite `{args.suite}`, parts={parts}, draw seeds={seeds}, max_views={args.max_views}, wall={record['total_s']}s\n")
        fh.write("- variants/params:\n")
        for name, _kind, payload in tasks:
            fh.write(f"  - `{name}`: `{json.dumps(payload, ensure_ascii=False)}`\n")
        fh.write("\n" + table + "\n")

    print("\n" + table)
    print(f"saved -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
