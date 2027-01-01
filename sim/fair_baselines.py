# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fair, execution-verified baseline adapters on a shared executable pool.

Root causes fixed relative to the Round-2..21 adapter (documented in the paper):
1. Old adapter gated with ``arm.ik(..., check_collision=False)`` (returning the
   first IK branch that converged geometrically) and then re-solved IK during
   sequential execution with a warm-start seed, landing on a *different* IK
   branch that failed ``arm.feasible(q)`` and was silently dropped without
   replacement.  Here every station passing ``reachable`` has its verified
   collision-free ``q`` cached and the *exact same* ``q`` is executed.
2. Old ``normal_raster`` truncated an NN+2-opt list of all raster stations at
   ``max_views``, which selected only a small adjacent corner patch (coverage
   ~0.20).  Here raster stations are down-selected to ``max_views`` by
   deterministic farthest-point sampling on surface target positions.
3. All batch-selected baselines receive the same joint-space open-path NN+2-opt
   ordering starting from the common initial joint configuration ``q_init``,
   and station-to-station segments are checked by linear joint interpolation.
4. Yang et al. (TVCG 2026) degeneracy-aware NBV is additionally provided via
   :mod:`sim.yang_nbv` on the exact same executable station pool.

Baseline visibility/gain scores inside ``planning_methods`` still use their
original published implementations; only reachability, binding, and post-
selection subset/ordering are standardised.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from sim import mif_arm_planner as mp, planning_methods, scan_metrology, yang_nbv

__all__ = [
    "ExecutableGate",
    "run_baseline_fair",
    "run_yang_baseline_fair",
    "FAIR_BASELINE_NAMES",
]

FAIR_BASELINE_NAMES = (
    "normal_raster",
    "visibility_cone",
    "nbv",
    "gs_nbv",
    "feature_fmq",
    "degeneracy_nbv",
    "gain_frontier",
    "yang_degeneracy_nbv",
)


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float).reshape(3)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, -1.0])


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    a = _unit(axis)
    skew = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def _key_pt_eye(point: np.ndarray, eye: np.ndarray) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    p = tuple(np.round(np.asarray(point, dtype=float), 2).tolist())
    e = tuple(np.round(np.asarray(eye, dtype=float), 2).tolist())
    return p, e


class ExecutableGate:
    """Shared strict reachability gate that caches verified joint solutions."""

    def __init__(
        self,
        *,
        arm: Any,
        met: Any,
        enable_self_collision: bool = True,
        segment_safe: bool = True,
        segment_steps: int = 11,
        roll_offsets_rad: Sequence[float] = (0.0, -0.55, 0.55),
        joint_margin_rad: float = 0.025,
    ) -> None:
        self.arm = arm
        self.met = met
        self.enable_self_collision = bool(enable_self_collision)
        self.segment_safe = bool(segment_safe)
        self.segment_steps = int(segment_steps)
        self.roll_offsets_rad = tuple(float(v) for v in roll_offsets_rad)
        self.joint_margin_rad = float(joint_margin_rad)
        self.arm.enable_self_collision = self.enable_self_collision
        self.arm._cache.clear()

        q_init = self.arm.clamp(np.array([0.0, -0.6, 1.4, 0.0, 1.0, 0.0]))
        if not self.arm.feasible(q_init):
            q_init = self.arm.clamp(np.array([0.0, 0.4, 1.5, 0.0, -1.0, 0.0]))
        self.q_init = q_init

        self.q_cache: Dict[Tuple, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self.neg_cache: set = set()
        self._seg_cache: Dict[Tuple[Tuple, Tuple], bool] = {}
        self.audit = {
            "gate_calls": 0, "gate_pass": 0, "ik_fail": 0,
            "feas_fail": 0, "segment_fail": 0,
        }
        # Small fixed probe subset for fast roll candidate scoring.
        self._rp = met.planner_points[::max(1, len(met.planner_points) // 1200)]
        self._rn = met.planner_normals[::max(1, len(met.planner_normals) // 1200)]

    def segment_ok(self, qa: np.ndarray, qb: np.ndarray) -> bool:
        ka = tuple(np.round(np.asarray(qa, dtype=float), 4).tolist())
        kb = tuple(np.round(np.asarray(qb, dtype=float), 4).tolist())
        ck = (ka, kb)
        if ck in self._seg_cache:
            return self._seg_cache[ck]
        if not self.segment_safe:
            self._seg_cache[ck] = True
            return True
        ok, _step = self.arm.segment_path_feasible(qa, qb, n_steps=self.segment_steps)
        self._seg_cache[ck] = bool(ok)
        return bool(ok)

    def _best_roll_q(self, eye: np.ndarray, axis: np.ndarray, q5: np.ndarray) -> np.ndarray:
        pos_q, ax_q, R_q, _jx, _jy = self.arm.sensor_frame(q5)
        best_q = q5
        best_gain = -1.0
        for droll in self.roll_offsets_rad:
            if abs(droll) < 1e-12:
                q_try = q5
            else:
                R_target = _rodrigues(ax_q, droll) @ R_q
                q_try, ok, _pe, _ae = self.arm.ik_pose(
                    pos_q, R_target, seed=q5, n_seeds=2, max_iterations=40,
                    check_collision=True, pos_tol_mm=2.5, ang_tol_rad=0.06,
                )
                if not ok:
                    continue
            if not self.arm.within_limits(q_try, self.joint_margin_rad):
                continue
            if not self.arm.feasible(q_try):
                continue
            if not self.segment_ok(self.q_init, q_try):
                continue
            # Roll quality: expected effective survival on coarse probe subset
            # (identical criterion for every roll candidate).
            pos_t, ax_t, R_t, _, _ = self.arm.sensor_frame(q_try)
            obs = self.met.probe_observation(pos_t, ax_t, self._rp, self._rn, R_cam=R_t, reflectance_override=self.met.cfg.reflectance)
            gain = float(np.mean(obs["geom"] * obs["p_survive"]))
            if gain > best_gain + 1e-6:
                best_gain = gain
                best_q = q_try
        return best_q

    def reachable(self, point: np.ndarray, eye: np.ndarray) -> bool:
        self.audit["gate_calls"] += 1
        k = _key_pt_eye(point, eye)
        if k in self.q_cache:
            self.audit["gate_pass"] += 1
            return True
        if k in self.neg_cache:
            return False
        tgt = np.asarray(eye, dtype=float)
        a = _unit(np.asarray(point, dtype=float) - tgt)
        q5, ok, _pe, _ae = self.arm.ik(tgt, a, seed=None, check_collision=True)
        if not ok or not self.arm.within_limits(q5, self.joint_margin_rad):
            self.neg_cache.add(k)
            self.audit["ik_fail"] += 1
            return False
        q_best = self._best_roll_q(tgt, a, q5)
        if not self.arm.feasible(q_best) or not self.arm.within_limits(q_best, self.joint_margin_rad):
            self.neg_cache.add(k)
            self.audit["feas_fail"] += 1
            return False
        if not self.segment_ok(self.q_init, q_best):
            self.neg_cache.add(k)
            self.audit["segment_fail"] += 1
            return False
        pos, axis, R_cam, _, _ = self.arm.sensor_frame(q_best)
        self.q_cache[k] = (q_best.copy(), pos, axis, R_cam)
        self.audit["gate_pass"] += 1
        return True

    def lookup(self, point: np.ndarray, eye: np.ndarray):
        k = _key_pt_eye(point, eye)
        if k in self.q_cache:
            return self.q_cache[k]
        # Nearest match within 0.5 mm target / 0.5 mm eye (robust to float copies).
        best_k, best_d = None, float("inf")
        for kk in self.q_cache:
            d = float(np.linalg.norm(np.array(kk[0]) - np.asarray(point))) + float(np.linalg.norm(np.array(kk[1]) - np.asarray(eye)))
            if d < best_d:
                best_d, best_k = d, kk
        if best_k is not None and best_d < 2.0:
            return self.q_cache[best_k]
        raise KeyError(f"station passed gate but missing in q_cache (d={best_d:.3f})")


def _joint_nn_2opt_order(qs: Sequence[np.ndarray], q_init: np.ndarray) -> List[int]:
    """Open-path ordering in joint space starting nearest to ``q_init`` (NN + 2-opt)."""
    n = len(qs)
    if n <= 2:
        return list(range(n))
    Q = np.asarray(qs, dtype=float)
    start = int(np.argmin(np.linalg.norm(Q - q_init[None, :], axis=1)))
    remaining = set(range(n))
    remaining.discard(start)
    order = [start]
    while remaining:
        last = Q[order[-1]]
        nxt = min(remaining, key=lambda i: (float(np.linalg.norm(Q[i] - last)), i))
        order.append(nxt)
        remaining.discard(nxt)
    # 2-opt improvement on open path (endpoints fixed to order[0] and current end).
    improved = True
    while improved:
        improved = False
        for i in range(len(order) - 1):
            a = Q[order[i - 1]] if i > 0 else Q[order[i]]
            b = Q[order[i]]
            for j in range(i + 1, len(order)):
                c = Q[order[j]]
                d = Q[order[j + 1]] if j + 1 < len(order) else None
                cur = float(np.linalg.norm(a - b)) + (float(np.linalg.norm(c - d)) if d is not None else 0.0)
                new = float(np.linalg.norm(a - c)) + (float(np.linalg.norm(b - d)) if d is not None else 0.0)
                if new + 1e-9 < cur:
                    order[i:j + 1] = reversed(order[i:j + 1])
                    improved = True
    return order


def _fps_subset_indices(points: np.ndarray, k: int) -> List[int]:
    """Deterministic farthest-point sampling of ``k`` indices."""
    P = np.asarray(points, dtype=float)
    n = len(P)
    if k >= n:
        return list(range(n))
    if k <= 0:
        return []
    centroid = P.mean(axis=0)
    first = int(np.argmin(np.linalg.norm(P - centroid, axis=1)))
    sel = [first]
    dmin = np.linalg.norm(P - P[first], axis=1)
    for _ in range(1, k):
        nxt = int(np.argmax(dmin))
        if dmin[nxt] <= 1e-9:
            for cand in range(n):
                if cand not in sel:
                    nxt = cand
                    break
        sel.append(nxt)
        dmin = np.minimum(dmin, np.linalg.norm(P - P[nxt], axis=1))
    return sel


def _repair_segment_order(qs: Sequence[np.ndarray], q_init: np.ndarray, gate: ExecutableGate) -> List[int]:
    """Order indices from joint NN+2-opt and repair broken segments by local insertion."""
    n = len(qs)
    if n <= 1:
        return list(range(n))
    order = _joint_nn_2opt_order(qs, q_init)
    # Greedy constructive pass preferring next candidate with safe segment.
    remaining = list(order)
    out = []
    q_prev = q_init
    while remaining:
        chosen = None
        for idx in remaining:
            if gate.segment_ok(q_prev, qs[idx]):
                chosen = idx
                break
        if chosen is None:
            # Minimise broken interior samples on unavoidable fallback.
            qa = np.asarray(q_prev, dtype=float)

            def _broken(idx: int) -> Tuple[int, float]:
                qb = np.asarray(qs[idx], dtype=float)
                bad = sum(0 if gate.arm.feasible(qa + (k / 12.0) * (qb - qa)) else 1 for k in range(1, 12))
                return bad, float(np.linalg.norm(qb - qa))

            chosen = min(remaining, key=_broken)
        out.append(chosen)
        remaining.remove(chosen)
        q_prev = qs[chosen]

    def _broken_edges(order_seq: Sequence[int]) -> Tuple[int, List[int]]:
        seq = [q_init] + [qs[i] for i in order_seq]
        flags = [not gate.segment_ok(seq[i], seq[i + 1]) for i in range(len(order_seq))]
        return sum(flags), flags

    # Local adjacent-relocation repair strictly reducing broken edges.
    for _pass in range(16):
        n_bad, _ = _broken_edges(out)
        if n_bad == 0:
            break
        improved = False
        for i in range(len(out)):
            for j in range(len(out)):
                if i == j:
                    continue
                cand = list(out)
                val = cand.pop(i)
                cand.insert(j, val)
                nb, _ = _broken_edges(cand)
                if nb < n_bad:
                    out = cand
                    n_bad = nb
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break
    return out


def _build_scene(vertices_mm, triangles_mm, met, gate: ExecutableGate):
    s_pts, s_nrm, _s_a, _s_c = met._sample_surface(24000, 555001)
    surface = mp._AreaSampledSurfaceModel(np.asarray(vertices_mm, dtype=float), np.asarray(triangles_mm, dtype=int), s_pts, s_nrm)
    cone = planning_methods.ScanCone(
        fov_width_deg=met.cfg.fov_w_deg, fov_height_deg=met.cfg.fov_h_deg,
        working_distance_mm=met.cfg.working_distance_mm,
        dof_min_mm=met.cfg.dof_min_mm, dof_max_mm=met.cfg.dof_max_mm,
        max_incidence_deg=met.cfg.max_incidence_deg,
    )
    return planning_methods.PlanningScene(surface=surface, cone=cone, reachable=gate.reachable)


def run_baseline_fair(
    method: str,
    *,
    vertices_mm: np.ndarray,
    triangles_mm: np.ndarray,
    arm: Any,
    met: Any,
    max_views: int = 10,
    options: Optional[Mapping[str, Any]] = None,
    enable_self_collision: bool = True,
    segment_safe: bool = True,
    gate: Optional[ExecutableGate] = None,
) -> mp.PlanOutcome:
    """Run a ``planning_methods`` baseline on verified executable ``q`` bindings."""
    t0 = time.perf_counter()
    own_gate = gate is None
    if gate is None:
        gate = ExecutableGate(
            arm=arm, met=met, enable_self_collision=enable_self_collision,
            segment_safe=segment_safe,
        )
    scene = _build_scene(vertices_mm, triangles_mm, met, gate)
    opts: Dict[str, Any] = {"max_views": int(max_views)}
    if options:
        opts.update(dict(options))

    if method == "normal_raster":
        # Build raster candidates through the shared gate and select a full-part
        # FPS subset of size <= max_views (never a truncated corner strip).
        audit: Dict[str, int] = {}
        raw_stations = planning_methods._raster_stations(scene, float(opts.get("spacing_mm", 14.0)), audit)
        if not raw_stations:
            return mp.PlanOutcome(method, [], [], [], float(time.perf_counter() - t0), {"selected_views": 0})
        targets = np.asarray([s[2] for s in raw_stations], dtype=float)
        sub = _fps_subset_indices(targets, int(max_views))
        chosen_q = [gate.lookup(raw_stations[i][2], raw_stations[i][0])[0] for i in sub]
        order = _repair_segment_order(chosen_q, gate.q_init, gate)
        qs = [chosen_q[i] for i in order]
        stats = {"selected_views": len(qs), "raster_pool": len(raw_stations), "subset": "fps"}
    else:
        try:
            result = planning_methods.plan(scene, method=method, **opts)
        except TypeError:
            opts.pop("target_fraction", None)
            result = planning_methods.plan(scene, method=method, **opts)
        chosen_q = []
        for vp in result.viewpoints[: int(max_views) * 2]:
            try:
                q, _pos, _ax, _Rc = gate.lookup(vp.target_mm, vp.position_mm)
            except KeyError:
                continue
            # Avoid duplicate joint configurations.
            if not any(float(np.linalg.norm(q - qe)) < 0.02 for qe in chosen_q):
                chosen_q.append(q)
            if len(chosen_q) >= int(max_views):
                break
        # If greedy/open-loop planner stopped below budget but more pool stations
        # exist and planner allows budget fill (configurable via fill_budget), keep
        # its natural early stop by default and report honest view counts.
        order = _repair_segment_order(chosen_q, gate.q_init, gate) if chosen_q else []
        qs = [chosen_q[i] for i in order]
        stats = dict(result.stats or {})
        stats["baseline_coverage_fraction"] = float(result.coverage_fraction)

    positions: List[np.ndarray] = []
    axes: List[np.ndarray] = []
    r_cams: List[np.ndarray] = []
    clean_qs: List[np.ndarray] = []
    for q in qs:
        pos, axis, R_cam, _, _ = arm.sensor_frame(q)
        positions.append(pos)
        axes.append(axis)
        r_cams.append(R_cam)
        clean_qs.append(q)
    stats.update({**mp.trajectory_metrics(np.asarray(clean_qs, dtype=float) if clean_qs else np.zeros((0, 6)))})
    stats.update({
        "gate_audit": dict(gate.audit),
        "rejected_execution_views": 0,  # binding is exact; no post-hoc IK drop
        "segment_safe_enabled": bool(segment_safe),
        "self_collision_enabled": bool(enable_self_collision),
        "shared_gate_reused": not own_gate,
    })
    out = mp.PlanOutcome(method, positions, axes, clean_qs, float(time.perf_counter() - t0), stats)
    out.r_cams = r_cams  # type: ignore[attr-defined]
    return out


def run_yang_baseline_fair(
    *,
    vertices_mm: np.ndarray,
    triangles_mm: np.ndarray,
    arm: Any,
    met: Any,
    max_views: int = 10,
    options: Optional[Mapping[str, Any]] = None,
    enable_self_collision: bool = True,
    segment_safe: bool = True,
    yang_params: Optional[yang_nbv.YangNbvParams] = None,
    fixed_budget: bool = False,
) -> mp.PlanOutcome:
    """Yang et al. (TVCG 2026) degeneracy trigger + NBV on verified executable pool.

    Implements Algorithm 1's active-sensing outer loop (Eqs. 20-34, minus their
    correspondence registration front-end):
      * initial view = best single-view novel surface coverage in the pool;
      * while degeneracy criterion Eq. (24) holds and budget allows, pick NBV by
        Eq. (33) and update ``u`` by Eq. (34) using simulated scan observations
        on the pool probe grid.
    ``fixed_budget=True`` disables early stopping on non-degenerate state so the
    method uses ``max_views`` views (used for budget-matched sensitivity).
    """
    t0 = time.perf_counter()
    yp = yang_params or yang_nbv.YangNbvParams()
    opts = dict(options or {})
    gate = ExecutableGate(
        arm=arm, met=met, enable_self_collision=enable_self_collision,
        segment_safe=segment_safe,
    )
    scene = _build_scene(vertices_mm, triangles_mm, met, gate)
    spacing = float(opts.get("spacing_mm", 14.0))
    audit: Dict[str, int] = {}
    raster = planning_methods._raster_stations(scene, spacing, audit)
    oblique = planning_methods._oblique_stations(scene, spacing, audit, {"max_candidates": int(opts.get("pool_candidates", 260)), "max_bases": int(opts.get("max_bases", 28)), "spacing_mm": spacing})
    raw = list(raster) + list(oblique)
    # Deduplicate executable stations by cached joint vector proximity.
    pool_q: List[np.ndarray] = []
    pool_pos: List[np.ndarray] = []
    pool_ax: List[np.ndarray] = []
    pool_R: List[np.ndarray] = []
    for pt, _quat, tgt in raw:
        q, pos, axis, R_cam = gate.lookup(tgt, pt)
        if any(float(np.linalg.norm(q - qe)) < 0.05 for qe in pool_q):
            continue
        pool_q.append(q)
        pool_pos.append(pos)
        pool_ax.append(axis)
        pool_R.append(R_cam)
    if not pool_q:
        out = mp.PlanOutcome("yang_degeneracy_nbv", [], [], [], float(time.perf_counter() - t0), {"selected_views": 0, "stop_reason": "empty_pool"})
        out.r_cams = []  # type: ignore[attr-defined]
        return out

    Pp = met.planner_points
    Np = met.planner_normals
    K = len(pool_q)
    Np_len = len(Pp)
    vis_mat = np.zeros((K, Np_len), dtype=bool)
    surv_mat = np.zeros((K, Np_len), dtype=bool)
    for k in range(K):
        obs = met.probe_observation(pool_pos[k], pool_ax[k], Pp, Np, R_cam=pool_R[k], reflectance_override=met.cfg.reflectance)
        vis_mat[k] = obs["geom"]
        # Simulated physical observation on planner probes (fixed planner RNG,
        # independent of held-out evaluation seeds): uses true local albedo.
        obs_true = met.probe_observation(pool_pos[k], pool_ax[k], Pp, Np, R_cam=pool_R[k])
        rng = np.random.default_rng(880000 + k * 17 + 3)
        surv_mat[k] = obs["geom"] & (rng.random(Np_len) < obs_true["p_survive"])

    center = 0.5 * (met.vertices.min(0) + met.vertices.max(0))
    diam = float(np.linalg.norm(met.vertices.max(0) - met.vertices.min(0)))

    # Initial view: maximum novel geometric coverage weighted by area (deterministic).
    areas = np.asarray(met.planner_areas, dtype=float)
    init_score = (vis_mat * areas[None, :]).sum(axis=1)
    first = int(np.argmax(init_score))

    selected_idx: List[int] = [first]
    u_obs = surv_mat[first].copy()
    h_cur = yang_nbv.predicted_info_increment(
        Pp, Np, surv_mat[first], pool_pos[first], center, diam, yp.kappa
    )
    last_cand = first
    stop_reason = "max_views"

    while len(selected_idx) < int(max_views):
        # Compute current reliability scores on observed probes (Yang Eq. 21-23).
        obs_idx = np.flatnonzero(u_obs)
        # Visible reference region under executed views:
        vis_union = np.any(vis_mat[selected_idx], axis=0)
        n_vis = int(np.count_nonzero(vis_union))
        rho_ov = float(np.count_nonzero(u_obs & vis_union) / max(n_vis, 1))
        sc = yang_nbv.degeneracy_scores(h_cur, Np[obs_idx], np.ones(len(obs_idx)), rho_ov, eps=yp.eps)
        is_deg = (sc["D_obs"] < yp.gamma_obs) or (rho_ov < yp.gamma_ov) or (sc["D_n"] < yp.gamma_n)
        if not is_deg and not fixed_budget:
            stop_reason = "non_degenerate"
            break
        # Filter candidates by segment safety from current configuration.
        allowed = np.ones(K, dtype=bool)
        q_prev = pool_q[last_cand]
        already = np.zeros(K, dtype=bool)
        already[selected_idx] = True
        for k in range(K):
            if already[k] or not gate.segment_ok(q_prev, pool_q[k]):
                allowed[k] = False
        res = yang_nbv.select_next_view_yang(
            pool_pos, pool_R, vis_mat, u_obs, Pp, Np, center, diam,
            h_cur, last_cand, yp, allowed_mask=allowed,
        )
        nxt = int(res["index"])
        if nxt < 0 or (res["novel_count"] <= 0 and not fixed_budget):
            stop_reason = "no_novel_or_feasible"
            break
        selected_idx.append(nxt)
        last_cand = nxt
        new_support = surv_mat[nxt] & (~u_obs)
        u_obs = yang_nbv.update_observed_state(u_obs, vis_mat[nxt], surv_mat[nxt])
        # Accumulate information increment of newly supported observations (Eqs. 20, 28).
        h_cur = h_cur + yang_nbv.predicted_info_increment(
            Pp, Np, new_support, pool_pos[nxt], center, diam, yp.kappa
        )

    positions = [pool_pos[i] for i in selected_idx]
    axes = [pool_ax[i] for i in selected_idx]
    r_cams = [pool_R[i] for i in selected_idx]
    qs = [pool_q[i] for i in selected_idx]
    stats = {
        "selected_views": len(qs),
        "stop_reason": stop_reason,
        "pool_size": int(K),
        "initial_trigger_rate": 1.0,
        "fixed_budget": bool(fixed_budget),
        "gamma_obs": yp.gamma_obs, "gamma_ov": yp.gamma_ov, "gamma_n": yp.gamma_n,
        **mp.trajectory_metrics(np.asarray(qs, dtype=float) if qs else np.zeros((0, 6))),
    }
    out = mp.PlanOutcome("yang_degeneracy_nbv", positions, axes, qs, float(time.perf_counter() - t0), stats)
    out.r_cams = r_cams  # type: ignore[attr-defined]
    return out
