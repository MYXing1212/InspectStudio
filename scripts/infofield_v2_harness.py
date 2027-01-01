#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared experimental harness for Round-2 (R22-R41) MIF-ARM iterations.

Provides:
* explicit dev (6 parts) vs strictly held-out (6 unseen parts) catalogue with
  license/attribution metadata;
* per-(part, arm) reach-verified automatic placement search (eliminates arbitrary
  placement artefacts such as the i7 plate 0-view failure in round 1);
* explicit metrology regimes (``nominal``, ``spatial``, ``stress``) with all
  photometric parameters serialised;
* independent geometric/survival coverage upper-bound ceilings computed from a
  dense pool of verified executable poses (context normaliser, not planner info);
* unified cell runner returning all metrology + trajectory + interpolated-path
  safety metrics, prefix coverage curves and per-probe error arrays for
  common-mask RMSE comparisons.

Pure NumPy + Open3D + existing project modules; no new dependencies.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import replace

# Prevent OpenBLAS/MKL thread oversubscription when running multi-process workers.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "python"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import inspect_studio  # noqa: E402,F401
import open3d as o3d  # noqa: E402

from sim import arm_feasible, fair_baselines as fb, mif_arm_planner as mp, scan_metrology  # noqa: E402
from sim.fair_baselines import ExecutableGate  # noqa: E402

ARM_CONFIGS: Dict[str, Tuple[str, List[float], float]] = {
    "i10": ("resources/URDF/aubo_i10/aubo_i10.urdf", [600.0, 0.0, 60.0], 60.0),
    "i7": ("resources/URDF/aubo_i7/aubo_i7.urdf", [460.0, 0.0, 40.0], 40.0),
    "i5": ("resources/URDF/aubo_i5/aubo_i5.urdf", [330.0, 0.0, 40.0], 40.0),
}

# Plausible horizontal placement grid per arm (bottom-centre x coordinate in mm).
ARM_PLACE_X_GRID: Dict[str, Tuple[float, ...]] = {
    "i10": (360.0, 430.0, 500.0, 570.0, 640.0),
    "i7": (250.0, 320.0, 390.0, 460.0, 530.0),
    "i5": (190.0, 250.0, 310.0, 370.0, 430.0),
}

PART_SPECS: Dict[str, Dict[str, Any]] = {
    # ---- Development suite (6 parts, used for tuning and ablation design) ----
    "flange": {"path": "tests/data/flange_housing.stl", "split": "dev", "license": "Apache-2.0", "origin": "InspectStudio generated"},
    "bracket": {"path": "tests/data/structural_bracket.stl", "split": "dev", "license": "Apache-2.0", "origin": "InspectStudio generated"},
    "plate": {"path": "tests/data/gantry_plate.stl", "split": "dev", "license": "CC-BY-SA-4.0", "origin": "InspectStudio sample parts"},
    "demo_part": {"path": "configs/demo_part.stl", "split": "dev", "license": "Apache-2.0", "origin": "InspectStudio demo asset"},
    "link_1": {"path": "tests/data/fanuc_crx10ia_link_1_mm.stl", "split": "dev", "license": "BSD-3-Clause", "origin": "ROS-Industrial Fanuc"},
    "link_3": {"path": "tests/data/fanuc_crx10ia_link_3_mm.stl", "split": "dev", "license": "BSD-3-Clause", "origin": "ROS-Industrial Fanuc"},
    # ---- Strictly held-out test suite (never used for hyperparameter tuning) ----
    "fanuc_base": {"path": "tests/data/fanuc_crx10ia_base_link_mm.stl", "split": "holdout", "license": "BSD-3-Clause", "origin": "ROS-Industrial Fanuc"},
    "turntable_220": {"path": "resources/models/inspection_turntable_220mm.stl", "split": "holdout", "license": "Apache-2.0", "origin": "InspectStudio generated resource model"},
    "linear_rail": {"path": "resources/models/linear_axis_rail_600mm.stl", "split": "holdout", "license": "Apache-2.0", "origin": "InspectStudio generated resource model"},
    "battery_tray": {"path": "tests/data/battery_tray.stl", "split": "holdout", "license": "Apache-2.0", "origin": "InspectStudio generated"},
    "shock_tower": {"path": "paper/infofield_mif_arm/parts/shock_tower_x3p2.stl", "split": "holdout", "license": "MIT", "origin": "NVIDIA-Omniverse/RC-Car-CAD (MIT), 3.2x uniform scale (see parts/shock_tower_manifest.json)"},
    "car_door": {"path": "tests/data/car_door_inner_panel.stl", "split": "holdout", "license": "Apache-2.0", "origin": "InspectStudio generated", "rot_z_deg": 90.0},
}

DEV_PARTS = ["flange", "bracket", "plate", "demo_part", "link_1", "link_3"]
HOLDOUT_PARTS = ["fanuc_base", "turntable_220", "linear_rail", "battery_tray", "shock_tower", "car_door"]
SEEDS5 = [11, 23, 37, 51, 67]

MET_REGIMES: Dict[str, Dict[str, Any]] = {
    "nominal": {},
    "spatial": {"rho_mode": "spatial"},
    "stress": {
        "rho_mode": "spatial",
        "dropout_weights": [2.8, -2.0, -5.5, 5.5],
        "rho_dark_amp": 0.65,
        "rho_clip_min": 0.12,
        "base_sigma_mm": 0.045,
        "bias0_mm": 0.06,
    },
}

# v2 base parameter preset: physical consistency upgrades ON; closed-loop
# feedback and photometric belief options are explicitly toggled by variants.
V2_BASE: Dict[str, Any] = {
    "field_mode": "measurement",
    "fov_profile": "rect",
    "flange_basis_field": True,
    "use_flange_rcam": True,
    "optimize_roll": True,
    "enable_self_collision": True,
    "segment_safe": True,
    "segment_steps": 11,
    "gs_noisy_obs": True,
    "optimize_on_manifold": True,
    "closed_loop": True,
    "use_gs_prior": True,
    "feedback_source": "model",
    "use_belief_rho": False,
}

BASELINE_PAYLOADS: Dict[str, Dict[str, Any]] = {
    "normal_raster": {"spacing_mm": 18.0},
    "visibility_cone": {"spacing_mm": 14.0, "target_fraction": 0.98},
    "nbv": {"spacing_mm": 14.0, "target_fraction": 0.98, "travel_weight": 0.02},
    "gs_nbv": {"spacing_mm": 14.0, "target_fraction": 0.98, "top_k": 24, "render_width": 96, "render_height": 64},
    "feature_fmq": {"spacing_mm": 14.0, "max_views": 10},
    "degeneracy_nbv": {"spacing_mm": 14.0, "max_views": 10, "max_candidates": 120},
    "gain_frontier": {"spacing_mm": 14.0, "max_views": 10},
    "yang_degeneracy_nbv": {"spacing_mm": 14.0},
    "yang_obs_fill": {"spacing_mm": 14.0},
}

FAIR_GATE_KWARGS = {"enable_self_collision": True, "segment_safe": True}

_CTX_CACHE: Dict[Tuple[str, str, str], Tuple[Any, ...]] = {}
_PLACE_JSON = ROOT / "paper" / "infofield_mif_arm" / "data" / "placements_v2.json"
_CTX_JSON = ROOT / "paper" / "infofield_mif_arm" / "data" / "v2_ceilings.json"


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float).reshape(3)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, -1.0])


def load_part_local(part_name: str) -> Tuple[np.ndarray, np.ndarray]:
    spec = PART_SPECS[part_name]
    mesh = o3d.io.read_triangle_mesh(str(ROOT / spec["path"]))
    v = np.asarray(mesh.vertices, dtype=np.float64).copy()
    t = np.asarray(mesh.triangles, dtype=np.int64).copy()
    s = float(spec.get("scale", 1.0))
    if s != 1.0:
        v = v * s
    rz = math.radians(float(spec.get("rot_z_deg", 0.0)))
    if abs(rz) > 1e-12:
        c, sn = math.cos(rz), math.sin(rz)
        R = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        v = v @ R.T
    # Bottom-centre to origin in local coordinates.
    v = v - np.array([0.5 * (v[:, 0].min() + v[:, 0].max()), 0.5 * (v[:, 1].min() + v[:, 1].max()), v[:, 2].min()])
    return v, t


def load_part_placed(part_name: str, place_mm: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    v0, t = load_part_local(part_name)
    return v0 + np.asarray(place_mm, dtype=float)[None, :], t


def _placement_score(
    v_local: np.ndarray, t: np.ndarray, arm_key: str, px: float, py: float, table_z: float, probe_views: np.ndarray
) -> Tuple[int, int]:
    urdf_rel = ARM_CONFIGS[arm_key][0]
    place = np.array([px, py, table_z], dtype=float)
    Vw = v_local + place[None, :]
    arm = arm_feasible.ArmModel(str(ROOT / urdf_rel), min_table_clearance_mm=15.0, enable_self_collision=True)
    arm.attach_workpiece(Vw, t, table_z_mm=table_z)
    center = (Vw.min(0) + Vw.max(0)) * 0.5
    ok_count = 0
    above_ok = 0
    for d in probe_views:
        eye = center + d * 490.0
        if eye[2] <= table_z + 40.0:
            continue
        a = _unit(center - eye)
        q, ok, _pe, _ae = arm.ik(eye, a, seed=None, check_collision=False)
        if ok and arm.feasible(q) and arm.within_limits(q, 0.025):
            ok_count += 1
            # Count how many distinct azimuth sectors are reachable.
            az = math.atan2(d[1], d[0])
            above_ok += (1 if abs(d[2]) > 0.3 or abs(az) <= math.pi else 0)
    return ok_count, above_ok


def compute_placement_for_part_arm(args: Tuple[str, str]) -> Dict[str, Any]:
    part_name, arm_key = args
    _urdf, _def_place, table_z = ARM_CONFIGS[arm_key]
    v_local, t = load_part_local(part_name)
    # Deterministic Fibonacci-like upper hemisphere probe directions.
    dirs = []
    for el_deg in (25.0, 45.0, 62.0):
        el = math.radians(el_deg)
        for ai in range(12):
            az = 2.0 * math.pi * ai / 12.0
            dirs.append(np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]))
    best_px = float(ARM_PLACE_X_GRID[arm_key][len(ARM_PLACE_X_GRID[arm_key]) // 2])
    best_sc = (-1, -1)
    scores = []
    for px in ARM_PLACE_X_GRID[arm_key]:
        sc = _placement_score(v_local, t, arm_key, px, 0.0, table_z, dirs)
        scores.append({"px": px, "reachable_views": sc[0]})
        if (sc[0], sc[1]) > (best_sc[0], best_sc[1]):
            best_sc = (sc[0], sc[1])
            best_px = px
    return {
        "part": part_name, "arm": arm_key,
        "place_mm": [float(best_px), 0.0, float(table_z)],
        "table_z_mm": float(table_z),
        "reachable_view_samples": int(best_sc[0]),
        "total_direction_samples": len(dirs),
        "grid_scores": scores,
    }


def ensure_placements(parts: Sequence[str], arms: Sequence[str] = ("i10",), workers: int = 12) -> Dict[str, Any]:
    _PLACE_JSON.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(_PLACE_JSON.read_text(encoding="utf-8")) if _PLACE_JSON.exists() else {}
    todo = [(p, a) for p in parts for a in arms if f"{p}@{a}" not in data]
    if todo:
        import concurrent.futures as cf
        with cf.ProcessPoolExecutor(max_workers=min(workers, len(todo))) as ex:
            for res in ex.map(compute_placement_for_part_arm, todo):
                data[f"{res['part']}@{res['arm']}"] = res
        _PLACE_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data


def get_placement(part_name: str, arm_key: str) -> Tuple[List[float], float]:
    data = json.loads(_PLACE_JSON.read_text(encoding="utf-8")) if _PLACE_JSON.exists() else {}
    key = f"{part_name}@{arm_key}"
    if key in data:
        return list(data[key]["place_mm"]), float(data[key]["table_z_mm"])
    res = compute_placement_for_part_arm((part_name, arm_key))
    return list(res["place_mm"]), float(res["table_z_mm"])


def make_metrology(Vw: np.ndarray, T: np.ndarray, table_z: float, regime: str, seed: int = 20261231) -> scan_metrology.ScanMetrology:
    kwargs = dict(MET_REGIMES[regime])
    cfg = scan_metrology.MetrologyConfig(table_z_mm=table_z, **kwargs)
    return scan_metrology.ScanMetrology(Vw, T, config=cfg, n_probes=3000, n_reference=8000, seed=seed)


def compute_ceiling_entry(args: Tuple[str, str, str]) -> Dict[str, Any]:
    """Compute context-only geometric and survival ceilings on reference probes."""
    part_name, arm_key, regime = args
    place_mm, table_z = get_placement(part_name, arm_key)
    Vw, T = load_part_placed(part_name, place_mm)
    urdf_rel = ARM_CONFIGS[arm_key][0]
    arm = arm_feasible.ArmModel(str(ROOT / urdf_rel), min_table_clearance_mm=15.0)
    arm.attach_workpiece(Vw, T, table_z_mm=table_z)
    met = make_metrology(Vw, T, table_z, regime)
    gate = ExecutableGate(arm=arm, met=met, enable_self_collision=True, segment_safe=True)

    # Dense surface-spread candidate directions independent of any planner pool.
    from scipy.spatial import cKDTree
    pts = met.planner_points
    # 40 farthest-point seeds.
    seeds_idx = [int(np.argmax(np.linalg.norm(pts - pts.mean(0), axis=1)))]
    dmin = np.linalg.norm(pts - pts[seeds_idx[0]], axis=1)
    for _ in range(39):
        nxt = int(np.argmax(dmin))
        seeds_idx.append(nxt)
        dmin = np.minimum(dmin, np.linalg.norm(pts - pts[nxt], axis=1))
    tang = []
    for idx in seeds_idx:
        n = _unit(met.planner_normals[idx])
        ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        t1 = _unit(np.cross(ref, n))
        t2 = np.cross(n, t1)
        for ang_deg, na in ((0.0, 1), (24.0, 4), (40.0, 4)):
            th = math.radians(ang_deg)
            for ai in range(na):
                phi = 2.0 * math.pi * ai / max(na, 1) + 0.2 * (idx % 5)
                d = n if na == 1 else _unit(math.cos(th) * n + math.sin(th) * (math.cos(phi) * t1 + math.sin(phi) * t2))
                eye = pts[idx] + d * 490.0
                if eye[2] > table_z + 40.0:
                    gate.reachable(pts[idx], eye)
    # Unique executable poses from gate cache.
    uniq_q: List[np.ndarray] = []
    for q, _p, _a, _R in gate.q_cache.values():
        if not any(float(np.linalg.norm(q - qu)) < 0.06 for qu in uniq_q):
            uniq_q.append(q)
    n_ref = len(met.ref_points)
    vis_any = np.zeros(n_ref, dtype=bool)
    log_fail = np.zeros(n_ref, dtype=float)
    feat_mask = met.feature_mask
    feat_w = met.ref_areas[feat_mask]
    feat_area = max(float(feat_w.sum()), 1e-12)
    for q in uniq_q:
        pos, axis, R_cam, _, _ = arm.sensor_frame(q)
        obs = met.probe_observation(pos, axis, met.ref_points, met.ref_normals, R_cam=R_cam)
        vis_any |= obs["geom"]
        pf = np.where(obs["geom"], obs["p_survive"], 0.0)
        log_fail += np.log(np.clip(1.0 - pf, 1e-6, 1.0))
    p_surv_union = 1.0 - np.exp(log_fail)
    geom_ceil = float(np.sum(met.ref_areas[vis_any]))
    feat_ceil = float(np.sum(met.ref_areas[feat_mask & vis_any]) / feat_area)
    surv_ceil = float(np.sum(met.ref_areas * p_surv_union))
    return {
        "part": part_name, "arm": arm_key, "regime": regime,
        "executable_pool_size": int(len(uniq_q)),
        "geom_ceiling": geom_ceil,
        "feature_geom_ceiling": feat_ceil,
        "surv_prob_ceiling": surv_ceil,
    }


def ensure_ceilings(parts: Sequence[str], arms: Sequence[str] = ("i10",), regimes: Sequence[str] = ("nominal",), workers: int = 12) -> Dict[str, Any]:
    ensure_placements(parts, arms, workers=workers)
    data = json.loads(_CTX_JSON.read_text(encoding="utf-8")) if _CTX_JSON.exists() else {}
    todo = [(p, a, r) for p in parts for a in arms for r in regimes if f"{p}@{a}@{r}" not in data]
    if todo:
        import concurrent.futures as cf
        with cf.ProcessPoolExecutor(max_workers=min(workers, len(todo))) as ex:
            futs = [ex.submit(compute_ceiling_entry, t) for t in todo]
            for f in cf.as_completed(futs):
                r = f.result()
                data[f"{r['part']}@{r['arm']}@{r['regime']}"] = r
                _CTX_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data


_CEILINGS_CACHE: Optional[Dict[str, Any]] = None


def _get_ceilings() -> Dict[str, Any]:
    global _CEILINGS_CACHE
    if _CEILINGS_CACHE is None:
        _CEILINGS_CACHE = json.loads(_CTX_JSON.read_text(encoding="utf-8")) if _CTX_JSON.exists() else {}
    return _CEILINGS_CACHE


def get_context(part_name: str, arm_key: str, regime: str):
    key = (part_name, arm_key, regime)
    if key not in _CTX_CACHE:
        place_mm, table_z = get_placement(part_name, arm_key)
        Vw, T = load_part_placed(part_name, place_mm)
        urdf_rel = ARM_CONFIGS[arm_key][0]
        arm = arm_feasible.ArmModel(str(ROOT / urdf_rel), min_table_clearance_mm=15.0)
        arm.attach_workpiece(Vw, T, table_z_mm=table_z)
        met = make_metrology(Vw, T, table_z, regime)
        _CTX_CACHE[key] = (Vw, T, arm, met, table_z, place_mm)
        # Bounded LRU-ish context cache (cap at 6 contexts per worker).
        while len(_CTX_CACHE) > 6:
            oldest = next(iter(_CTX_CACHE))
            _CTX_CACHE.pop(oldest, None)
    else:
        # refresh insertion order
        val = _CTX_CACHE.pop(key)
        _CTX_CACHE[key] = val
    return _CTX_CACHE[key]


def _traj_cycle_time(q_series: np.ndarray) -> float:
    if len(q_series) < 2:
        return 0.2 * len(q_series)
    v_max, a_max = 2.0, 4.0
    move_t = 0.0
    for i in range(1, len(q_series)):
        d = np.abs(q_series[i] - q_series[i - 1])
        t_axis = np.where(d > v_max * v_max / a_max, d / v_max + v_max / a_max, 2.0 * np.sqrt(d / a_max))
        move_t += float(np.max(t_axis))
    return float(move_t + 0.2 * len(q_series))


def _plan_trajectory(
    label: str, kind: str, payload: Mapping[str, Any],
    Vw: np.ndarray, T: np.ndarray, arm: Any, met: Any, max_views: int,
) -> Tuple[Any, float]:
    # Cold-cache planning timing fairness across all methods (round-12+ protocol).
    arm._ik_cache.clear()
    arm._cache.clear()
    if hasattr(arm, "_clr_cache"):
        arm._clr_cache.clear()
    if kind == "variant":
        payload_d = dict(payload)
        posthoc_mode = payload_d.pop("_posthoc", None)
        params = replace(mp.PlanParams(max_views=int(max_views)), **payload_d)
        planner = mp.MifArmPlanner(
            vertices_mm=Vw, triangles=T, arm=arm, met=met, params=params,
            workpiece_center_mm=(Vw.min(0) + Vw.max(0)) * 0.5,
        )
        out = planner.plan_posthoc(posthoc_mode) if posthoc_mode else planner.plan(label)
        r_cams = [arm.sensor_frame(q)[2] for q in out.q_list]
        out.r_cams = r_cams  # type: ignore[attr-defined]
    elif kind == "yang":
        from sim import yang_nbv
        fixed_budget = bool(payload.get("_fixed_budget", label == "yang_obs_fill"))
        opts = {k: v for k, v in payload.items() if not k.startswith("_") and k != "max_views"}
        yp_d = payload.get("_yang_params", None)
        yp = yang_nbv.YangNbvParams(**dict(yp_d)) if yp_d else None
        gate_kw = dict(FAIR_GATE_KWARGS)
        if payload.get("_gate_kwargs"):
            gate_kw.update(dict(payload["_gate_kwargs"]))
        out = fb.run_yang_baseline_fair(
            vertices_mm=Vw, triangles_mm=T, arm=arm, met=met, max_views=int(max_views),
            options=opts, fixed_budget=fixed_budget, yang_params=yp, **gate_kw,
        )
    else:
        gate_kw = dict(FAIR_GATE_KWARGS)
        if payload.get("_gate_kwargs"):
            gate_kw.update(dict(payload["_gate_kwargs"]))
        opts = {k: v for k, v in payload.items() if not k.startswith("_") and k != "max_views"}
        base_method = str(payload.get("_base_method", label))
        out = fb.run_baseline_fair(
            base_method, vertices_mm=Vw, triangles_mm=T, arm=arm, met=met,
            max_views=int(max_views), options=opts, **gate_kw,
        )
    return out, float(out.plan_time_s)


_PLAN_CACHE: Dict[Tuple, Tuple[Any, float]] = {}


def run_cell(task: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[float]]:
    part_name = str(task["part"])
    arm_key = str(task.get("arm_key", "i10"))
    regime = str(task.get("regime", "nominal"))
    label = str(task["label"])
    kind = str(task.get("kind", "variant"))
    payload = dict(task.get("payload", {}))
    max_views = int(task.get("max_views", 10))
    seed = int(task["seed"])
    collect_prefix = bool(task.get("collect_prefix", True))

    Vw, T, arm, met, table_z, place_mm = get_context(part_name, arm_key, regime)
    pk = (part_name, arm_key, regime, label, kind, json.dumps(payload, sort_keys=True), max_views)
    if pk not in _PLAN_CACHE:
        _PLAN_CACHE[pk] = _plan_trajectory(label, kind, payload, Vw, T, arm, met, max_views)
    out, plan_s = _PLAN_CACHE[pk]

    rcams = getattr(out, "r_cams", None)
    if rcams is None or len(rcams) != len(out.positions_mm):
        rcams = [arm.sensor_frame(q)[2] for q in out.q_list]
    m = met.evaluate_views(out.positions_mm, out.axes, seed=seed, rotations=rcams, return_details=True)
    prefix = met.evaluate_prefix_curve(out.positions_mm, out.axes, seed=seed, rotations=rcams) if collect_prefix else {}

    q_series = np.asarray(out.q_list, dtype=float) if out.q_list else np.zeros((0, 6))
    tr = mp.trajectory_metrics(q_series)

    # Uniform physical safety audit across all methods (self-collision ON).
    prev_sc = arm.enable_self_collision
    arm.enable_self_collision = True
    min_clr, min_tbl, min_self = float("inf"), float("inf"), float("inf")
    st_collision, st_table, st_self = 0, 0, 0
    for q in out.q_list:
        clr, tclr = arm.clearance_detail(q)
        sm = arm.self_collision_margin_mm(q)
        min_clr, min_tbl, min_self = min(min_clr, clr), min(min_tbl, tclr), min(min_self, sm)
        if clr < arm.min_clearance_mm:
            st_collision += 1
        if tclr < arm.min_table_clearance_mm:
            st_table += 1
        if sm < 0.0:
            st_self += 1
    interp_fail = 0
    interp_total = 0
    for i in range(1, len(out.q_list)):
        qa, qb = np.asarray(out.q_list[i - 1]), np.asarray(out.q_list[i])
        for k in range(1, 12):
            qi = qa + (k / 12.0) * (qb - qa)
            interp_total += 1
            if not arm.feasible(qi):
                interp_fail += 1
    arm.enable_self_collision = prev_sc

    ceilings_all = _get_ceilings()
    ceil = ceilings_all.get(f"{part_name}@{arm_key}@{regime}", {})
    gc = ceil.get("geom_ceiling", None)
    fc = ceil.get("feature_geom_ceiling", None)

    row: Dict[str, Any] = {
        "part": part_name, "arm": arm_key, "regime": regime,
        "method": label, "kind": kind, "seed": seed, "budget_views": max_views,
        "plan_time_s": round(plan_s, 4),
        "view_count": int(len(out.positions_mm)),
        "coverage": round(m["coverage"], 5),
        "effective_coverage": round(m["effective_coverage"], 5),
        "feature_effective_coverage": round(m["feature_effective_coverage"], 5),
        "accuracy_rmse_mm": round(m["accuracy_rmse_mm"], 5) if math.isfinite(m["accuracy_rmse_mm"]) else None,
        "feature_rmse_mm": round(m["feature_rmse_mm"], 5) if math.isfinite(m["feature_rmse_mm"]) else None,
        "gum_std_unc_mm": round(m["gum_std_unc_mm"], 5) if math.isfinite(m["gum_std_unc_mm"]) else None,
        "accuracy_mae_mm": round(m["accuracy_mae_mm"], 5) if math.isfinite(m["accuracy_mae_mm"]) else None,
        "p95_error_mm": round(m["p95_error_mm"], 5) if m.get("p95_error_mm") is not None and math.isfinite(m["p95_error_mm"]) else None,
        "completeness_nn_mm": round(m["completeness_nn_mm"], 4) if math.isfinite(m["completeness_nn_mm"]) else None,
        "density_uniformity": round(m["density_uniformity"], 4),
        "joint_travel_rad": round(tr["joint_travel_rad"], 4),
        "joint_smoothness": round(tr["joint_smoothness"], 4),
        "max_joint_step_rad": round(tr["max_joint_step_rad"], 4),
        "cycle_time_s": round(_traj_cycle_time(q_series), 3),
        "min_clearance_mm": round(min_clr, 2) if math.isfinite(min_clr) else None,
        "min_table_clearance_mm": round(min_tbl, 2) if math.isfinite(min_tbl) else None,
        "min_self_margin_mm": round(min_self, 2) if math.isfinite(min_self) else None,
        "station_collision_violations": st_collision,
        "station_table_violations": st_table,
        "station_self_violations": st_self,
        "interp_safety_checks": interp_total,
        "interp_safety_failures": interp_fail,
        "geom_ceiling": gc, "feature_geom_ceiling": fc,
        "eff_over_geom_ceiling": round(m["effective_coverage"] / gc, 5) if gc and gc > 1e-6 else None,
        "feat_over_feat_ceiling": round(m["feature_effective_coverage"] / fc, 5) if fc and fc > 1e-6 else None,
        "coverage_over_geom_ceiling": round(m["coverage"] / gc, 5) if gc and gc > 1e-6 else None,
        "stop_reason": out.stats.get("stop_reason", ""),
        "rejected_segment_total": int(out.stats.get("rejected_segment_total", 0)),
        "place_mm": [round(float(x), 2) for x in place_mm],
    }
    if collect_prefix and prefix:
        row["prefix_eff"] = [round(x, 5) for x in prefix["effective_coverage"]]
        row["prefix_cov"] = [round(x, 5) for x in prefix["coverage"]]
        row["prefix_auc_eff"] = round(float(np.mean(prefix["effective_coverage"])), 5)
        row["prefix_feat"] = [round(x, 5) for x in prefix["feature_effective_coverage"]]
        row["prefix_rmse"] = [round(x, 5) if math.isfinite(x) else None for x in prefix["accuracy_rmse_mm"]]
    err_arr = np.asarray(m.get("probe_err_mm", np.full(len(met.ref_points), np.nan)), dtype=float)
    return row, [None if not math.isfinite(x) else float(x) for x in err_arr]
