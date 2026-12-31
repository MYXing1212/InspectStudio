#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compute additional verified facts for the MIF-ARM manuscript.

Writes ``paper/infofield_mif_arm/data/paper_extra_facts.json``.  Every number is
derived directly from the frozen result JSON files and the workpiece meshes so
that the manuscript builder never has to hard-code derived quantities.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_infofield_bc_study import ARM_CONFIGS, PARTS  # noqa: E402

DATA = ROOT / "paper" / "infofield_mif_arm" / "data"


def _mean(rows, key):
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def _sd(rows, key):
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def main() -> int:
    ps = json.loads((DATA / "paper_stats.json").read_text(encoding="utf-8"))
    r20 = json.loads((DATA / "rounds" / "round_20.json").read_text(encoding="utf-8"))
    r21 = json.loads((DATA / "rounds" / "round_21.json").read_text(encoding="utf-8"))
    r08 = json.loads((DATA / "rounds" / "round_08.json").read_text(encoding="utf-8"))
    pf = json.loads((DATA / "supp_posthoc_fill.json").read_text(encoding="utf-8"))

    # 1. Workpiece geometry, down-facing / table-contact fractions, spatial rho range.
    _, place_mm, table_z = ARM_CONFIGS["i10"]
    parts_geom = {}
    for name, rel_path in PARTS.items():
        mesh = o3d.io.read_triangle_mesh(str(ROOT / rel_path))
        v0 = np.asarray(mesh.vertices, dtype=float)
        t = np.asarray(mesh.triangles, dtype=np.int64)
        cx, cy = 0.5 * (v0.min(0) + v0.max(0))[:2]
        shift = np.asarray(place_mm, dtype=float) - np.array([cx, cy, v0.min(0)[2]])
        v = v0 + shift
        a = v[t[:, 0]]
        b = v[t[:, 1]]
        c = v[t[:, 2]]
        cross = np.cross(b - a, c - a)
        dbl_area = np.linalg.norm(cross, axis=1)
        area = 0.5 * dbl_area
        total_area = float(area.sum())
        n = cross / np.maximum(dbl_area[:, None], 1e-30)
        nz = n[:, 2]
        tri_zmin = np.minimum(np.minimum(a[:, 2], b[:, 2]), c[:, 2])
        down_20 = area[nz < -0.2].sum() / total_area
        down_50 = area[nz < -0.5].sum() / total_area
        flat_contact = area[(nz < -0.98) & (tri_zmin <= table_z + 0.5)].sum() / total_area
        # Local reflectance formula on triangle centroids (spatial rho mode).
        cent = (a + b + c) / 3.0
        lo, hi = v.min(0), v.max(0)
        rho_center = 0.5 * (lo + hi)
        rho_halfspan = np.maximum(0.5 * (hi - lo), 1.0)
        u = (cent - rho_center[None, :]) / rho_halfspan[None, :]
        nx, ny = u[:, 0], u[:, 1]
        rho = 0.80 + 0.18 * np.sin(3.1 * nx) * np.cos(3.1 * ny) - 0.50 * np.exp(
            -((nx - 0.15) ** 2 + (ny + 0.10) ** 2) / 0.18
        )
        rho_clip = np.clip(rho, 0.20, 0.98)
        w_mean = float(np.sum(rho_clip * area) / total_area)
        # Area-weighted share of surface area below nominal prior 0.85.
        frac_below_prior = float(np.sum(area[rho_clip < 0.85]) / total_area)
        parts_geom[name] = {
            "stl": rel_path,
            "aabb_size_mm": [round(float(x), 2) for x in (v.max(0) - v.min(0))],
            "table_z_mm": float(table_z),
            "surface_area_mm2": round(total_area, 1),
            "down_facing_nz_lt_m02_frac": round(float(down_20), 4),
            "down_facing_nz_lt_m05_frac": round(float(down_50), 4),
            "flat_table_contact_frac": round(float(flat_contact), 4),
            "spatial_rho_min_clip": round(float(rho_clip.min()), 4),
            "spatial_rho_max_clip": round(float(rho_clip.max()), 4),
            "spatial_rho_unclipped_min": round(float(rho.min()), 4),
            "spatial_rho_area_weighted_mean": round(w_mean, 4),
            "spatial_area_frac_below_085": round(frac_below_prior, 4),
        }

    # 2. R20 safety & feasibility audit across all 240 executed runs.
    r20_rows = r20["rows"]
    safety = {
        "n_runs": len(r20_rows),
        "table_violations_total": int(sum(r["table_violations"] for r in r20_rows)),
        "infeasible_exec_views_total": int(sum(r["infeasible_exec_views"] for r in r20_rows)),
        "runs_with_table_violation": int(sum(1 for r in r20_rows if r["table_violations"] > 0)),
        "min_link_workpiece_clearance_mm": round(min(float(r["min_clearance_mm"]) for r in r20_rows), 2),
        "min_table_clearance_mm": round(min(float(r["min_table_clearance_mm"]) for r in r20_rows), 2),
        "min_clearance_by_method_mm": {
            m: round(min(float(r["min_clearance_mm"]) for r in r20_rows if r["method"] == m), 2)
            for m in sorted({r["method"] for r in r20_rows})
        },
        "min_table_clearance_by_method_mm": {
            m: round(min(float(r["min_table_clearance_mm"]) for r in r20_rows if r["method"] == m), 2)
            for m in sorted({r["method"] for r in r20_rows})
        },
    }
    assert safety["n_runs"] == 240
    assert safety["table_violations_total"] == 0
    assert safety["infeasible_exec_views_total"] == 0

    # 3. Post-hoc Cartesian proposal rejection / drop fractions.
    ph = {}
    for label, rows in (
        ("posthoc_batch", [r for r in r21["rows"] if r["method"] == "posthoc_batch"]),
        ("posthoc_fill", [r for r in pf["rows"] if r["method"] == "posthoc_fill"]),
    ):
        drops = [float(r["posthoc_drop_fraction"]) for r in rows if r.get("posthoc_drop_fraction") is not None]
        props = [float(r["posthoc_cartesian_proposed"]) for r in rows if r.get("posthoc_cartesian_proposed") is not None]
        ph[label] = {
            "n_runs": len(rows),
            "mean_drop_fraction": float(np.mean(drops)) if drops else None,
            "min_drop_fraction": float(np.min(drops)) if drops else None,
            "max_drop_fraction": float(np.max(drops)) if drops else None,
            "mean_cartesian_proposed": float(np.mean(props)) if props else None,
            "mean_view_count": _mean(rows, "view_count"),
            "mean_plan_time_s": _mean(rows, "plan_time_s"),
            "mean_cycle_time_s": _mean(rows, "cycle_time_s"),
        }

    # 4. R08 prec_weight sensitivity (r08_base is default prec_weight = 0.45).
    r8_prec = {}
    for m in ("r08_base", "prec_w03", "prec_w06", "prec_w10"):
        rows = [r for r in r08["rows"] if r["method"] == m]
        r8_prec[m] = {
            "payload": r08["variants"][m],
            "n": len(rows),
            "effective_coverage": _mean(rows, "effective_coverage"),
            "feature_effective_coverage": _mean(rows, "feature_effective_coverage"),
            "accuracy_rmse_mm": _mean(rows, "accuracy_rmse_mm"),
            "p95_error_mm": _mean(rows, "p95_error_mm"),
            "joint_travel_rad": _mean(rows, "joint_travel_rad"),
            "joint_smoothness": _mean(rows, "joint_smoothness"),
        }

    # 5. Determinism max diff including smoothness, cycle time, MAE, P95, max step (excluding wall-clock times).
    a20 = {(r["part"], r["seed"]): r for r in r20_rows if r["method"] == "mif_default"}
    a21 = {(r["part"], r["seed"]): r for r in r21["rows"] if r["method"] == "mif_default"}
    assert set(a20) == set(a21) and len(a20) == 30
    det_keys = (
        "effective_coverage", "feature_effective_coverage", "coverage",
        "accuracy_rmse_mm", "accuracy_mae_mm", "p95_error_mm",
        "joint_travel_rad", "joint_smoothness", "max_joint_step_rad", "cycle_time_s", "view_count",
    )
    det_max = {k: max(abs(float(a20[key][k]) - float(a21[key][k])) for key in a20) for k in det_keys}

    # 6. Extra stats conveniences: main & spatial5 & cross-arm paired p_holm tables.
    main_p = {}
    for m, blk in ps["main"]["paired_vs_ref"].items():
        main_p[m] = {
            met: {"mean_diff": b.get("mean_diff"), "ci_lo": (b.get("ci95") or [None, None])[0], "ci_hi": (b.get("ci95") or [None, None])[1],
                  "p_raw": b.get("p_raw"), "p_holm": b.get("p_holm"), "wins": b.get("wins"), "losses": b.get("losses"), "ties": b.get("ties")}
            for met, b in blk.items()
        }
    # Inspect exact keys of one paired entry so builder uses real field names.
    sample_pair = next(iter(next(iter(ps["main"]["paired_vs_ref"].values())).values()))

    ab_p = {}
    for m, blk in ps["ablation"]["paired_vs_ref"].items():
        ab_p[m] = {
            met: {"mean_diff": b.get("mean_diff"), "p_raw": b.get("p_raw"), "p_holm": b.get("p_holm"),
                  "wins": b.get("wins"), "losses": b.get("losses"), "ties": b.get("ties")}
            for met, b in blk.items()
        }

    # R21 + fill combined raw rows for exact non-Holm or additional checks.
    ab_all_rows = list(r21["rows"]) + list(pf["rows"])

    cross_p = {}
    for arm_key, blk in ps["cross_arm"].items():
        cross_p[arm_key] = {
            "paired_keys": list(blk.keys()) if isinstance(blk, dict) else type(blk).__name__,
        }

    # 7. Workpiece-level paired Wilcoxon (n = 6 workpiece means) to guard against pseudoreplication.
    from scipy.stats import wilcoxon

    def _holm(pvals):
        m = len(pvals)
        order = sorted(range(m), key=lambda i: pvals[i])
        adj = [1.0] * m
        cur = 0.0
        for rank, idx in enumerate(order):
            cur = max(cur, (m - rank) * pvals[idx])
            adj[idx] = min(1.0, cur)
        return adj

    main_methods = [m for m in ps["main"]["overall"] if m != "mif_default"]
    key_mets = ["effective_coverage", "feature_effective_coverage", "accuracy_rmse_mm", "joint_travel_rad", "joint_smoothness"]
    wp: dict = {m: {} for m in main_methods}
    for met in key_mets:
        a_map = {(r["part"], r["seed"]): r[met] for r in r20["rows"] if r["method"] == "mif_default"}
        parts_sorted = sorted({k[0] for k in a_map})
        m_a = np.array([np.mean([v for (pt, _s), v in a_map.items() if pt == p]) for p in parts_sorted])
        for m in main_methods:
            b_map = {(r["part"], r["seed"]): r[met] for r in r20["rows"] if r["method"] == m}
            m_b = np.array([np.mean([v for (pt, _s), v in b_map.items() if pt == p]) for p in parts_sorted])
            d = m_a - m_b
            p_raw = float(wilcoxon(m_a, m_b).pvalue) if np.any(np.abs(d) > 1e-12) else 1.0
            better_dir = (m_a > m_b) if met in ("effective_coverage", "feature_effective_coverage") else (m_a < m_b)
            wp[m][met] = {"mean_diff_wp": float(d.mean()), "p_wp_raw": p_raw, "part_better": int(better_dir.sum())}
    for met in key_mets:
        for m, adj in zip(main_methods, _holm([wp[m][met]["p_wp_raw"] for m in main_methods])):
            wp[m][met]["p_wp_holm"] = adj

    # 8. Integer rejection counts encountered by post-hoc modes before stopping.
    ph_cnt = {}
    for label, rows in (
        ("posthoc_batch", [r for r in r21["rows"] if r["method"] == "posthoc_batch"]),
        ("posthoc_fill", [r for r in pf["rows"] if r["method"] == "posthoc_fill"]),
    ):
        cnt = [round(float(r["posthoc_drop_fraction"]) * float(r["posthoc_cartesian_proposed"]), 6) for r in rows]
        ph_cnt[label] = {
            "pool_size": int(rows[0]["posthoc_cartesian_proposed"]),
            "rejected_min": float(min(cnt)),
            "rejected_mean": float(np.mean(cnt)),
            "rejected_max": float(max(cnt)),
        }

    out = {
        "parts_geometry": parts_geom,
        "r20_safety": safety,
        "posthoc": ph,
        "posthoc_rejected_counts": ph_cnt,
        "workpiece_level_paired_n6": wp,
        "r08_prec_weight": r8_prec,
        "determinism_r20_r21_all_metric_max_diff": det_max,
        "determinism_r20_r21_checked_metric_max_diff": ps["determinism_r20_r21_max_abs_diff"],
        "paired_sample_entry": sample_pair,
    }
    (DATA / "paper_extra_facts.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
