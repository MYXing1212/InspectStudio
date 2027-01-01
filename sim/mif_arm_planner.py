# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MIF-ARM: measurement-aware information-field planning on an arm manifold.

This module implements the proposed planner and the baseline adapters used by
the study.  It never modifies the C++ kernel or ``planning_methods`` defaults.

Two nested levels
-----------------
* **Outer sequence selection** -- at each step ``t`` a pool of candidate
  viewpoints is proposed, each is mapped to the arm joint space (and refined on
  the manifold in ``mode='joint'``), scored by

      S = w_cov * gain_eff(q)  +  w_info * log(J_MIF(x(q), a(q)) / J_ref)
          - lambda_move * ||q - q_{t-1}||^2  - lambda_smooth * ||q - 2q_{t-1} + q_{t-2}||

  where ``gain_eff`` is the expected new *effective* coverage on the planner's
  own probe set (from the shared geometric + dropout model).
* **Inner manifold refinement** (``optimize_on_manifold=True``) -- projected
  gradient ascent in joint space with line search on
  ``F(q) = w_info * log J_MIF(x(q), a(q)) - lambda_move * ||q - q_{t-1}||^2``
  using the analytic gradients ``dJ/dx``, ``dJ/da`` and the analytic joint
  Jacobians ``J_x = dx/dq``, ``J_a = da/dq``.  Steps are projected onto joint
  limits and rejected (backtracked) if collision or singularity checks fail.

Closed loop and 3DGS prior
--------------------------
After each executed view the planner updates:
1. ``covered_prob`` -- expected coverage probability from the views already
   executed (drives NBV-style feedback ``(1 - covered_prob)^gamma``);
2. a Gaussian-prior confidence field: measured points from the simulated scan
   are represented as a Gaussian field (positions, per-axis covariance scales
   and opacities, i.e. the 3DGS primitive parameterisation, built by
   ``GaussianSplatScene``).  Per probe, Gaussian overlap gives ``gs_conf`` in
   [0, 1]; the next task relevance is weighted by ``(1 - gs_conf)^gamma_gs``.

Baselines
---------
``run_baseline`` wraps ``sim.planning_methods`` methods on a shared
``PlanningScene`` with a shared ``scene.reachable`` arm-reachability gate, then
binds the selected viewpoints to joint vectors through the same IK solver and
discards/reports viewpoints that fail execution checks (``rejected_views``).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from sim import meas_infofield, planning_methods

def gscene_rotations(gscene: Any) -> np.ndarray:
    w, x, y, z = gscene.rotations[:, 0], gscene.rotations[:, 1], gscene.rotations[:, 2], gscene.rotations[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1),
    ], axis=1)


__all__ = [
    "PlanParams",
    "PlanOutcome",
    "MifArmPlanner",
    "run_baseline",
    "trajectory_metrics",
]


@dataclass
class PlanParams:
    # Structural switches (ablation knobs).
    field_mode: str = "measurement"      # "measurement" | "task_only"
    optimize_on_manifold: bool = True    # inner joint-space refinement
    closed_loop: bool = True             # feedback from observations
    feedback_source: str = "model"       # "model" (modelled survival prob) | "observed" (simulated reconstructions) | "hybrid"
    obs_feedback_gain: float = 0.85
    gs_noisy_obs: bool = False           # perturb GS prior points by measurement bias/noise model
    use_gs_prior: bool = True            # Gaussian-prior confidence feedback
    # Sequence objective weights.
    w_cov: float = 3.0
    w_info: float = 0.30
    lambda_move: float = 0.20
    lambda_smooth: float = 0.05
    lambda_move_inner: float = 0.02
    prec_weight: float = 0.45               # blend expected-precision weighting into gain_eff scoring
    travel_ref_rad2: float = 4.0
    smooth_ref_rad2: float = 1.0
    coarse_pool: int = 14
    # Feedback parameters.
    cov_gamma: float = 1.0
    gs_gamma: float = 1.0
    gs_bandwidth_mm: float = 45.0
    gs_max_points: int = 2500
    # Budgets and proposal pool.
    max_views: int = 10
    stop_at_target: bool = True
    target_eff_cov: float = 0.85
    num_sphere: int = 14
    num_uncovered: int = 6
    cand_mode: str = "legacy"              # "legacy" | "cluster_ring" | "dual"
    uncovered_seed_count: int = 10
    cone_angles_deg: tuple = (0.0, 24.0, 40.0)
    cone_azimuths: int = 4
    nms_pos_mm: float = 40.0
    nms_axis_deg: float = 12.0
    field_quota_frac: float = 0.5
    free_space_starts: int = 3
    refine_top_k: int = 5
    inner_iters: int = 16
    inner_step_rad: float = 0.10
    inner_mode: str = "path"                # "path" (outer-aligned path search) | "j_only" (unconditional log J)
    inner_checkpoints: int = 5
    # Field construction.
    max_units: int = 120
    degree: int = 4
    sigma_mm: float = 6.0
    standoff_mm: float = 490.0
    # Measurement-quality field parameters (mirrors sensor spec).
    max_incidence_deg: float = 45.0
    dof_min_mm: float = 350.0
    dof_max_mm: float = 650.0
    fov_w_deg: float = 38.26
    fov_h_deg: float = 21.94
    k_inc: float = 18.0
    k_dof: float = 0.05
    k_fov: float = 150.0
    # Reachability margin.
    joint_margin_rad: float = 0.05
    # ---- Round-2 (v2) upgrades: default False = legacy Round-2..21 behaviour ----
    fov_profile: str = "circle"          # "circle" (inscribed cone) | "rect" (exact tangent half-angles)
    flange_basis_field: bool = False     # field basis_up from flange y_cam so field FOV aligns with tool roll
    use_flange_rcam: bool = False        # probe_observation uses true flange R_cam(q) instead of world-up frame
    optimize_roll: bool = False          # roll offsets explored via 6-DoF IK on top outer candidates
    roll_offsets_rad: tuple = (-0.6, -0.3, 0.0, 0.3, 0.6)
    enable_self_collision: bool = False  # non-adjacent link capsule self-collision check
    segment_safe: bool = False           # linear joint-interpolation collision check on transitions
    use_belief_rho: bool = False         # Bayesian spatial reflectance posterior from Bernoulli survival draws
    belief_prior_sigma: float = 0.12     # initial std of per-probe reflectance prior
    belief_grid_n: int = 32
    belief_prior_mean: float = -1.0      # <0 -> nominal self.refl; else explicit prior mean
    coverage_state: str = "model"        # "model" (legacy) | "observed" | "posterior" (measured-once residual)
    segment_steps: int = 6               # interior samples k/(segment_steps+1) for segment checks
    pool_mode: str = "legacy"              # "legacy" | "multi_shell" pre-verified diverse pool
    pool_max_size: int = 200             # max verified poses in multi_shell pool
    pool_candidate_budget: int = 360     # max raw (eye, axis) probes during pool build
    pool_target_count: int = 48          # FPS surface target seeds for pool generation
    pool_standoffs_mm: tuple = (460.0, 520.0)
    pool_cone_angles_deg: tuple = (0.0, 24.0, 38.0)
    pool_hemisphere_dirs: int = 8
    pool_shortlist: int = 32             # pool Stage-1 candidates evaluated in outer score
    pool_min_q_dist: float = 0.10        # min joint distance from already executed poses (rad)
    move_cost_mode: str = "joint"            # "joint" (squared dq^2/ref) | "cartesian" (Yang Eqs. 30-31 style)
    cart_d_max_mm: float = 1500.0
    cart_theta_max_deg: float = 90.0
    cart_beta_r: float = 0.7
    w_div: float = 0.0                    # D-optimal viewing-direction diversity weight (0 = off)
    div_mode: str = "viewing_dir"          # "viewing_dir" (camera->point ray) | "normal"
    div_reg: float = 0.05                 # Tikhonov regulariser relative to part scale


@dataclass
class PlanOutcome:
    method: str
    positions_mm: List[np.ndarray]
    axes: List[np.ndarray]
    q_list: List[np.ndarray]
    plan_time_s: float
    stats: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, -1.0])


def _fibonacci_dirs(n: int, phase: float = 0.0) -> np.ndarray:
    n = max(1, int(n))
    i = np.arange(n, dtype=float) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = (math.pi * (3.0 - math.sqrt(5.0))) * i + phase
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def _surface_normals_for_points(met: Any) -> Tuple[np.ndarray, np.ndarray]:
    return met.planner_points, met.planner_normals


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------
class MifArmPlanner:
    """One planner instance bound to a workpiece, arm and metrology simulator."""

    def __init__(
        self,
        *,
        vertices_mm: np.ndarray,
        triangles: np.ndarray,
        arm: Any,
        met: Any,
        params: PlanParams,
        workpiece_center_mm: Sequence[float],
        reflectance_prior: float = 0.85,
    ) -> None:
        self.arm = arm
        self.met = met
        self.params = params
        self.vertices = np.asarray(vertices_mm, dtype=float)
        self.triangles = np.asarray(triangles, dtype=int)
        self.center = np.asarray(workpiece_center_mm, dtype=float).reshape(3)
        self.refl = float(reflectance_prior)

        points = met.planner_points
        normals = met.planner_normals
        areas = np.full(len(points), float(met._face_geometry()[3].sum()) / len(points), dtype=float)
        self.points = points
        self.normals = normals
        self.areas = areas
        self.area_sum = float(areas.sum())

        # MIF local-unit scene (shared unit partition across steps).
        self.scene, self.unit_normals = meas_infofield.build_meas_scene(
            points, normals, areas,
            max_units=int(params.max_units), min_units_per_geometry=2,
            degree=int(params.degree), sigma_mm=float(params.sigma_mm),
        )
        # Map per-probe curvature to a gentle task relevance prior (all > 0).
        self.task_prior = self._task_prior(points, normals)
        self.field_params = meas_infofield.MeasFieldParams(
            mode=params.field_mode,
            max_incidence_deg=params.max_incidence_deg,
            dof_min_mm=params.dof_min_mm,
            dof_max_mm=params.dof_max_mm,
            fov_w_deg=params.fov_w_deg,
            fov_h_deg=params.fov_h_deg,
            k_inc=params.k_inc,
            k_dof=params.k_dof,
            k_fov=params.k_fov,
            fov_profile=params.fov_profile,
            reflectance=self.refl,
        )

    @staticmethod
    def _task_prior(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        # Slight geometric-feature emphasis (1 + curvature-like term), positive everywhere.
        from scipy.spatial import cKDTree

        k = min(9, len(points))
        _d, idx = cKDTree(points).query(points, k=k)
        idx = np.asarray(idx, dtype=int)
        dots = np.einsum("ijk,ik->ij", normals[idx], normals)
        ang = np.arccos(np.clip(dots[:, 1:], -1.0, 1.0)).mean(axis=1)
        peak = max(float(np.percentile(ang, 90)), 1e-6)
        return 1.0 + 0.5 * np.clip(ang / peak, 0.0, 1.0)

    # -- Gaussian prior confidence -----------------------------------------
    def _gs_confidence(self, points_mm: np.ndarray, measured_pts: List[np.ndarray]) -> Tuple[np.ndarray, Any]:
        """Gaussian-prior confidence from a GaussianSplatScene built on measured points.

        Returns ``(confidence[0..1], gs_scene_or_None)``.  Each measured point is
        a flattened Gaussian splat (scale = (bw, bw, 0.22*bw), orientation from
        the local surface normal); confidence is the overlap integral of the
        Gaussians at the query probe in the local Gaussian frame.
        """
        from sim import gsplat_scene
        from scipy.spatial import cKDTree

        if not measured_pts or not self.params.use_gs_prior:
            return np.zeros(len(points_mm), dtype=float), None
        pts = np.vstack(measured_pts)
        if len(pts) > self.params.gs_max_points:
            sel = np.linspace(0, len(pts) - 1, self.params.gs_max_points).astype(int)
            pts = pts[sel]
        # Estimate local normal from neighbouring measured points via PCA (smallest eigenvector).
        n_sub = min(len(pts), 900)
        sel = np.linspace(0, len(pts) - 1, n_sub).astype(int)
        p_sub = pts[sel]
        tree = cKDTree(p_sub)
        bw = float(self.params.gs_bandwidth_mm)
        _dd, nn = tree.query(p_sub, k=min(8, len(p_sub)))
        nb_pts = p_sub[nn]                                # (M, K, 3)
        centered = nb_pts - nb_pts.mean(axis=1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", centered, centered) / max(float(nn.shape[1]), 1.0)
        try:
            _w, vec = np.linalg.eigh(cov)                 # batched eigen-decomposition
            normals = vec[:, :, 0]
        except np.linalg.LinAlgError:
            normals = np.tile(np.array([[0.0, 0.0, 1.0]]), (len(p_sub), 1))
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.maximum(norms, 1e-12)
        rot = gsplat_scene._quaternion_from_z(normals)
        scales = np.column_stack([np.full(n_sub, bw), np.full(n_sub, bw), np.full(n_sub, 0.22 * bw)])
        gscene = gsplat_scene.GaussianSplatScene(
            positions=p_sub, scales=scales, rotations=rot,
            opacities=np.full(n_sub, 0.95), colors=np.full((n_sub, 3), 0.7),
            metadata={"source": "measured_point_cloud_prior", "bw_mm": bw},
        )
        rmat = gscene_rotations(gscene)
        _d, idx = tree.query(points_mm, k=min(24, n_sub))
        idx = np.asarray(idx, dtype=int)
        if idx.ndim == 1:
            idx = idx[:, None]
        diff = points_mm[:, None, :] - p_sub[idx]          # (P, K, 3) world
        local = np.einsum("pkji,pkj->pki", rmat[idx], diff)  # world->local: R^T diff
        expo = -0.5 * np.sum((local / scales[idx]) ** 2, axis=-1)
        overlap = np.exp(expo).sum(axis=1)
        conf = 1.0 - np.exp(-overlap * 0.5)
        return np.clip(conf, 0.0, 1.0), gscene

    # -- free-space MIF optimisation (proposals only) ----------------------
    def _free_space_proposals(self, mf: meas_infofield.MeasField, bounds: np.ndarray, center: np.ndarray, radius: float) -> List[Tuple[np.ndarray, np.ndarray]]:
        from scipy.optimize import minimize

        out: List[Tuple[np.ndarray, np.ndarray]] = []
        # Un-covered-weighted aiming point.
        w_unc = (self.task_prior * self._last_rel_extra) if hasattr(self, "_last_rel_extra") else self.task_prior
        aim = (self.points * w_unc[:, None]).sum(0) / max(float(w_unc.sum()), 1e-12)

        starts = _fibonacci_dirs(max(self.params.free_space_starts * 2, 6), phase=0.4)[:max(1, self.params.free_space_starts)]
        for direction in starts:
            x0 = center + direction * float(self.params.standoff_mm)
            x0 = np.clip(x0, bounds[:, 0] + 5.0, bounds[:, 1] - 5.0)

            def obj(x: np.ndarray):
                a = _unit(aim - x)
                val, gx, _ga = meas_infofield.value_and_gradient(x, a, mf)
                # Maximise J directly (bounded below by 1e-12).
                return -float(val), -np.asarray(gx, dtype=float)

            try:
                res = minimize(obj, x0, jac=True, method="SLSQP", bounds=bounds.tolist(), options={"maxiter": 30, "ftol": 1e-7})
                x = np.asarray(res.x, dtype=float)
            except Exception:
                x = x0
            a = _unit(aim - x)
            out.append((x, a))
        return out

    def _legacy_pool(self, mf: meas_infofield.MeasField, bounds: np.ndarray, center: np.ndarray, t: int):
        xa, _sl = self._legacy_pool_and_shortlist(mf, bounds, center, t)
        return xa

    def _legacy_pool_and_shortlist(self, mf: meas_infofield.MeasField, bounds: np.ndarray, center: np.ndarray, t: int):
        p = self.params
        radius = float(np.linalg.norm(self.vertices.max(0) - self.vertices.min(0))) * 0.5
        cand_xa: List[Tuple[np.ndarray, np.ndarray]] = []
        for x, a in self._free_space_proposals(mf, bounds, center, radius):
            cand_xa.append((x, a))
        cand_probes: List[int] = []
        # Uncovered-biased relevance for probe proposals (falls back to task prior).
        rel_local = getattr(self, "_last_rel_extra", self.task_prior)
        order = np.argsort(-rel_local, kind="stable")
        for idx in order:
            if not cand_probes:
                cand_probes.append(int(idx))
                continue
            dmin = float(np.min(np.linalg.norm(self.points[cand_probes] - self.points[idx], axis=1)))
            if dmin > 45.0:
                cand_probes.append(int(idx))
            if len(cand_probes) >= max(p.num_uncovered * 2, 12):
                break
        for idx in cand_probes[:max(1, p.num_uncovered * 2)]:
            nrm = _unit(self.normals[idx])
            if nrm[2] < 0.0:
                nrm = -nrm
            x_c = self.points[idx] + nrm * p.standoff_mm
            x_c = np.clip(x_c, bounds[:, 0], bounds[:, 1])
            cand_xa.append((x_c, _unit(self.points[idx] - x_c)))
        dirs = _fibonacci_dirs(p.num_sphere, phase=0.3 * (t % 5))
        for d in dirs:
            d_up = d.copy()
            if d_up[2] < -0.15:
                continue
            x_c = self.center + d_up * p.standoff_mm
            x_c = np.clip(x_c, bounds[:, 0], bounds[:, 1])
            cand_xa.append((x_c, _unit(self.center - x_c)))
        raw_scores = []
        for i_c, (x_c, a_c) in enumerate(cand_xa):
            j_val = float(meas_infofield.field_scores(mf, x_c[None, :], axis=a_c)[0])
            raw_scores.append((j_val, i_c))
        raw_scores.sort(key=lambda item: -item[0])
        shortlist = [i_c for _j, i_c in raw_scores[:max(p.coarse_pool, p.refine_top_k * 2)][:max(6, p.coarse_pool)]]
        tail = [i_c for i_c in range(len(cand_xa)) if i_c not in shortlist]
        shortlist = list(dict.fromkeys(shortlist + tail[::max(1, len(tail) // 6)][:6]))
        return cand_xa, shortlist

    def _cluster_ring_proposals(self, rel: np.ndarray, bounds: np.ndarray, table_z_min: float, n_clusters: int = 4) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Weighted farthest-point seeds + local uncovered centroids, ringed at two elevations."""
        p = self.params
        w = np.maximum(np.asarray(rel, dtype=float), 1e-6)
        wn = w / w.sum()
        order = np.argsort(-wn, kind="stable")
        seeds: List[int] = []
        for idx in order:
            if not seeds or float(np.min(np.linalg.norm(self.points[seeds] - self.points[idx], axis=1))) > 55.0:
                seeds.append(int(idx))
            if len(seeds) >= n_clusters:
                break
        # Two weighted Lloyd passes to move seeds onto local relevance centroids.
        centers = self.points[seeds].copy()
        for _ in range(2):
            dmat = np.linalg.norm(self.points[:, None, :] - centers[None, :, :], axis=2)
            assign = np.argmin(dmat, axis=1)
            for k in range(len(centers)):
                mask = assign == k
                if np.any(mask):
                    ww = wn[mask]
                    centers[k] = (self.points[mask] * ww[:, None]).sum(0) / max(float(ww.sum()), 1e-12)
        out: List[Tuple[np.ndarray, np.ndarray]] = []
        table_min_z = table_z_min + float(getattr(self.arm, "min_table_clearance_mm", 15.0)) + 25.0
        azimuths = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False) + 0.22
        for ck in centers:
            for el_deg in (28.0, 52.0):
                el = math.radians(el_deg)
                for az in azimuths:
                    d = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
                    eye = np.clip(ck + d * p.standoff_mm, bounds[:, 0], bounds[:, 1])
                    if eye[2] < table_min_z:
                        continue
                    out.append((eye, _unit(ck - eye)))
        return out

    def _dual_candidate_pool(self, mf: meas_infofield.MeasField, rel: np.ndarray, bounds: np.ndarray, radius: float):
        """Two-channel proposals: field-driven + uncovered multi-angle cone ring."""
        p = self.params
        field_cands: List[Tuple[np.ndarray, np.ndarray]] = list(
            self._free_space_proposals(mf, bounds, self.center, radius)
        )
        # Field-weighted probe directions (top relevance, spaced apart).
        order = np.argsort(-rel, kind="stable")
        seeds: List[int] = []
        target_seeds = max(p.uncovered_seed_count, p.num_uncovered * 2, 12)
        for idx in order:
            if not seeds:
                seeds.append(int(idx))
            else:
                dmin = float(np.min(np.linalg.norm(self.points[seeds] - self.points[idx], axis=1)))
                if dmin > 40.0:
                    seeds.append(int(idx))
            if len(seeds) >= target_seeds:
                break

        unc_cands: List[Tuple[np.ndarray, np.ndarray]] = []
        table_min_z = float(getattr(self.arm, "table_z_mm", 0.0)) + float(getattr(self.arm, "min_table_clearance_mm", 15.0)) + 25.0
        for idx in seeds:
            pt = self.points[idx]
            n = _unit(self.normals[idx])
            # Tangent basis on the outward normal.
            ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            t1 = _unit(np.cross(ref, n))
            t2 = np.cross(n, t1)
            for ang_deg in p.cone_angles_deg:
                th = math.radians(float(ang_deg))
                ring_n = 1 if ang_deg <= 1e-6 else max(2, int(p.cone_azimuths))
                for ai in range(ring_n):
                    phi = 2.0 * math.pi * ai / ring_n + 0.35 * (idx % 3)
                    direction = math.cos(th) * n + math.sin(th) * (math.cos(phi) * t1 + math.sin(phi) * t2)
                    direction = _unit(direction)
                    eye = pt + direction * p.standoff_mm
                    if eye[2] < table_min_z:
                        # Lift eye vertically above the support plane and re-aim.
                        dz = table_min_z - eye[2]
                        eye = eye + np.array([0.0, 0.0, dz])
                        eye = np.clip(eye, bounds[:, 0], bounds[:, 1])
                    a_c = _unit(pt - eye)
                    unc_cands.append((eye, a_c))
        # Light global sphere proposals aimed at uncovered-weighted centroid.
        w = np.maximum(rel, 1e-6)
        aim = (self.points * w[:, None]).sum(0) / float(w.sum())
        for d in _fibonacci_dirs(max(8, p.num_sphere // 2), phase=0.25):
            if d[2] < 0.05:
                continue
            eye = np.clip(aim + d * p.standoff_mm, bounds[:, 0], bounds[:, 1])
            if eye[2] < table_min_z:
                continue
            unc_cands.append((eye, _unit(aim - eye)))

        # Non-maximum suppression in joint (position, axis) proposal space.
        def _nms(items: List[Tuple[np.ndarray, np.ndarray]]) -> List[Tuple[np.ndarray, np.ndarray]]:
            keep: List[Tuple[np.ndarray, np.ndarray]] = []
            cos_lim = math.cos(math.radians(p.nms_axis_deg))
            for x, a in items:
                dup = False
                for xk, ak in keep:
                    if float(np.linalg.norm(x - xk)) < p.nms_pos_mm and float(np.dot(a, ak)) > cos_lim:
                        dup = True
                        break
                if not dup:
                    keep.append((x, a))
            return keep

        return _nms(field_cands), _nms(unc_cands)

    # -- inner manifold refinement -----------------------------------------
    def _manifold_objective(self, q: np.ndarray, mf: meas_infofield.MeasField, q_prev: np.ndarray, aim: np.ndarray):
        pos, axis, jp, ja = self.arm.sensor_state(q)
        # Use a look-at aiming direction projected through the current sensor axis blend
        # so the field's optical-axis gradient can act on q (not only position).
        ax_eff = axis
        val, gx, ga = meas_infofield.value_and_gradient(pos, ax_eff, mf)
        eps = 1e-12
        logj = math.log(max(val, eps))
        grad_log_pos = gx / max(val, eps)
        grad_log_axis = ga / max(val, eps)
        gq = jp.T @ grad_log_pos + ja.T @ grad_log_axis
        dq = q - q_prev
        f = logj - self.params.lambda_move_inner * float(np.dot(dq, dq))
        gq = gq - 2.0 * self.params.lambda_move_inner * dq
        _ = aim
        return f, gq, pos, axis, val

    def _refine_on_manifold(self, q0: np.ndarray, mf: meas_infofield.MeasField, q_prev: np.ndarray, aim: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        q = self.arm.clamp(q0, self.params.joint_margin_rad)
        f, g, _p, _a, j_val = self._manifold_objective(q, mf, q_prev, aim)
        f_start = f
        j_start = j_val
        accepted = 0
        trace: List[Tuple[np.ndarray, float]] = [(q.copy(), float(j_val))]
        for _ in range(int(self.params.inner_iters)):
            gn = float(np.linalg.norm(g))
            if gn < 1e-8:
                break
            step = g / gn * float(self.params.inner_step_rad)
            ok_step = False
            for shrink in (1.0, 0.5, 0.25, 0.1):
                q_try = self.arm.clamp(q + step * shrink, self.params.joint_margin_rad)
                f_try, g_try, _pt, _at, jt = self._manifold_objective(q_try, mf, q_prev, aim)
                if f_try >= f - 1e-9 and self.arm.feasible(q_try):
                    q, f, g = q_try, f_try, g_try
                    j_val = jt
                    ok_step = True
                    accepted += 1
                    trace.append((q.copy(), float(j_val)))
                    break
            if not ok_step:
                break
        stats = {
            "f_gain": float(f - f_start),
            "j_start": float(j_start),
            "j_end": float(j_val),
            "accepted_iters": int(accepted),
            "trace": trace,
        }
        return q, stats

    def _pose_tuple(self, q: np.ndarray):
        if self.params.use_flange_rcam:
            pos, axis, R_cam, _jx, _jy = self.arm.sensor_frame(q)
            return pos, axis, R_cam
        pos, axis, _jp, _ja = self.arm.sensor_state(q)
        return pos, axis, None

    def _field_basis_up(self, q_prev: np.ndarray):
        if not self.params.flange_basis_field:
            return (0.0, 0.0, 1.0)
        _p, _a, R_cam, _jx, _jy = self.arm.sensor_frame(q_prev)
        yv = R_cam[:, 1]
        return (float(yv[0]), float(yv[1]), float(yv[2]))

    def _init_rho_belief(self) -> None:
        p = self.params
        g = max(8, int(p.belief_grid_n))
        self.rho_grid = np.linspace(0.06, 1.0, g, dtype=float)
        pm = float(self.refl) if float(p.belief_prior_mean) < 0.0 else float(p.belief_prior_mean)
        pm = float(np.clip(pm, 0.05, 1.0))
        log_prior = -0.5 * ((self.rho_grid - pm) / float(p.belief_prior_sigma)) ** 2
        prior_row = np.exp(log_prior - log_prior.max())
        prior_row /= prior_row.sum()
        self.post_rho = np.tile(prior_row[None, :], (len(self.points), 1))

    def _surv_prob_grid(self, obs: Mapping[str, Any]) -> np.ndarray:
        """Dropout survival probability for each grid reflectance value (n_probes, G)."""
        model = self.met._import_dropout()
        inc = np.asarray(obs["incidence_deg"], dtype=float)
        dist = np.asarray(obs["distance_mm"], dtype=float)
        eta_g = np.cos(np.radians(inc))
        ratio = (float(self.met.cfg.working_distance_mm) / np.maximum(dist, 1.0)) ** 2
        I_grid = np.clip(self.rho_grid[None, :] * eta_g[:, None] * ratio[:, None], 0.0, 1.0)
        pg = np.asarray(
            model.probability(np.broadcast_to(dist[:, None], I_grid.shape), np.broadcast_to(inc[:, None], I_grid.shape), I_grid),
            dtype=float,
        )
        geom = np.asarray(obs["geom"], dtype=bool)
        return np.where(geom[:, None], pg, 0.0)

    def _posterior_pred_surv(self, obs: Mapping[str, Any]) -> np.ndarray:
        return np.sum(self.post_rho * self._surv_prob_grid(obs), axis=1)

    def _update_rho_posterior(self, obs_true: Mapping[str, Any], surv: np.ndarray) -> None:
        geom = np.asarray(obs_true["geom"], dtype=bool)
        if not np.any(geom):
            return
        model = self.met._import_dropout()
        inc = np.asarray(obs_true["incidence_deg"], dtype=float)[geom]
        dist = np.asarray(obs_true["distance_mm"], dtype=float)[geom]
        eta_g = np.cos(np.radians(inc))
        ratio = (float(self.met.cfg.working_distance_mm) / np.maximum(dist, 1.0)) ** 2
        I_grid = np.clip(self.rho_grid[None, :] * eta_g[:, None] * ratio[:, None], 0.0, 1.0)
        pg = np.asarray(
            model.probability(np.broadcast_to(dist[:, None], I_grid.shape), np.broadcast_to(inc[:, None], I_grid.shape), I_grid),
            dtype=float,
        )
        y = np.asarray(surv, dtype=float)[geom][:, None]
        lik = y * pg + (1.0 - y) * (1.0 - pg)
        post = self.post_rho[geom] * lik
        s = post.sum(axis=1, keepdims=True)
        post = np.where(s > 1e-30, post / np.maximum(s, 1e-30), self.post_rho[geom])
        new_post = self.post_rho.copy()
        new_post[geom] = post
        self.post_rho = new_post

    def _unit_reflectance_belief(self):
        if not self.params.use_belief_rho or self.post_rho is None:
            return None
        mean_rho = np.sum(self.post_rho * self.rho_grid[None, :], axis=1)
        out = np.array([
            float(np.mean(mean_rho[g])) if len(g) else self.refl for g in self.scene.groups
        ], dtype=float)
        return out

    def _fps_targets(self, n_target: int) -> np.ndarray:
        P = np.asarray(self.points, dtype=float)
        n = len(P)
        n_target = min(int(n_target), n)
        idx0 = int(np.argmax(np.linalg.norm(P - P.mean(0), axis=1)))
        sel = [idx0]
        dmin = np.linalg.norm(P - P[idx0], axis=1)
        for _ in range(1, n_target):
            nxt = int(np.argmax(dmin))
            sel.append(nxt)
            dmin = np.minimum(dmin, np.linalg.norm(P - P[nxt], axis=1))
        return np.asarray(sel, dtype=int)

    def _build_multi_shell_pool(self, q_init: np.ndarray, need_belief: bool) -> Dict[str, Any]:
        """Build a diverse, pre-verified executable pool over multiple standoffs/baselines.

        Mirrors the shared-gate verification used by fair baselines (6-DoF IK pose
        attempts + roll candidates + segment feasibility from q_init), then caches
        per-pose geometric observables so per-step scoring is vectorised.
        """
        arm, met, p = self.arm, self.met, self.params
        t0 = time.perf_counter()
        prev_sc = arm.enable_self_collision
        arm.enable_self_collision = bool(p.enable_self_collision)
        tgt_idx = self._fps_targets(p.pool_target_count)
        table_z = float(getattr(arm, "table_z_mm", 0.0))

        raw: List[Tuple[np.ndarray, np.ndarray]] = []
        fib_all = _fibonacci_dirs(36, phase=0.41)
        fib_up = [d for d in fib_all if d[2] >= 0.08]
        n_hd = min(int(p.pool_hemisphere_dirs), len(fib_up))
        hd_idx = np.linspace(0, len(fib_up) - 1, max(n_hd, 1)).round().astype(int) if n_hd else []
        fib = [fib_up[int(i)] for i in hd_idx]
        for ti, idx in enumerate(tgt_idx):
            pt = self.points[idx]
            nrm = _unit(self.normals[idx])
            up_ref = np.array([0.0, 0.0, 1.0]) if abs(nrm[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            t1 = _unit(np.cross(up_ref, nrm))
            t2 = np.cross(nrm, t1)
            for ai, ang_deg in enumerate(p.pool_cone_angles_deg):
                th = math.radians(float(ang_deg))
                naz = 1 if ai == 0 else 3
                for az in range(naz):
                    phi = 2.0 * math.pi * az / naz + 0.37 * (ti % 5)
                    d = nrm if th == 0.0 else _unit(math.cos(th) * nrm + math.sin(th) * (math.cos(phi) * t1 + math.sin(phi) * t2))
                    st = float(p.pool_standoffs_mm[(ti + ai + az) % len(p.pool_standoffs_mm)])
                    eye = pt + d * st
                    if eye[2] > table_z + 60.0:
                        raw.append((eye, _unit(pt - eye)))
            for di, d in enumerate(fib):
                st = float(p.pool_standoffs_mm[(ti + di) % len(p.pool_standoffs_mm)])
                eye = pt + d * st
                if eye[2] > table_z + 60.0:
                    raw.append((eye, _unit(pt - eye)))
        # Deterministic interleave so truncation preserves geometric diversity.
        rng_ord = np.random.default_rng(20270131)
        perm = rng_ord.permutation(len(raw))
        raw = [raw[int(i)] for i in perm[:max(int(p.pool_candidate_budget), int(p.pool_max_size))]]

        q_init_c = np.asarray(q_init, dtype=float)
        seg_n = int(p.segment_steps) if p.segment_safe else 1
        roll_offs = (0.0, -0.55, 0.55) if p.use_flange_rcam else (0.0,)
        q_list: List[np.ndarray] = []
        pos_list: List[np.ndarray] = []
        ax_list: List[np.ndarray] = []
        r_list: List[np.ndarray] = []
        for eye, a_dir in raw:
            if len(q_list) >= int(p.pool_max_size):
                break
            q5, ok5, _pe, _ae = arm.ik(eye, a_dir, seed=None, check_collision=True, n_seeds=5)
            if not ok5 or not arm.within_limits(q5, 0.02) or not arm.feasible(q5):
                continue
            best_q = None
            best_gain_r = -1.0
            sub_p = self.points[::max(1, len(self.points) // 1200)]
            sub_n = self.normals[::max(1, len(self.normals) // 1200)]
            for droll in roll_offs:
                if abs(droll) < 1e-12:
                    q_try = q5
                else:
                    _pq, _aq, R_q5, _, _ = arm.sensor_frame(q5)
                    K_s = np.array([[0.0, -_aq[2], _aq[1]], [_aq[2], 0.0, -_aq[0]], [-_aq[1], _aq[0], 0.0]])
                    ang = float(droll)
                    R_rot = np.eye(3) + math.sin(ang) * K_s + (1.0 - math.cos(ang)) * (K_s @ K_s)
                    q_try, ok_t, _pe2, _ae2 = arm.ik_pose(
                        _pq, R_rot @ R_q5, seed=q5, n_seeds=2, max_iterations=40,
                        check_collision=True, pos_tol_mm=2.5, ang_tol_rad=0.06,
                    )
                    if not ok_t:
                        continue
                if not arm.within_limits(q_try, 0.02) or not arm.feasible(q_try):
                    continue
                if p.segment_safe and not arm.segment_path_feasible(q_init_c, q_try, n_steps=seg_n)[0]:
                    continue
                _pt, _at, _Rt, _, _ = arm.sensor_frame(q_try)
                _obsr = met.probe_observation(_pt, _at, sub_p, sub_n, R_cam=_Rt, reflectance_override=met.cfg.reflectance)
                g_r = float(np.sum(_obsr["p_survive"] * _obsr["geom"]))
                if g_r > best_gain_r + 1e-6:
                    best_gain_r = g_r
                    best_q = q_try
            if best_q is None:
                continue
            if any(float(np.linalg.norm(best_q - qe)) < 0.07 for qe in q_list):
                continue
            pos_q, ax_q, R_q, _, _ = arm.sensor_frame(best_q)
            q_list.append(np.asarray(best_q, dtype=float).copy())
            pos_list.append(pos_q)
            ax_list.append(ax_q)
            r_list.append(R_q)

        arm.enable_self_collision = prev_sc
        K = len(q_list)
        q_mat = np.asarray(q_list, dtype=float).reshape(K, 6)
        pos_mat = np.asarray(pos_list, dtype=float).reshape(K, 3)
        ax_mat = np.asarray(ax_list, dtype=float).reshape(K, 3)
        exp_sig = np.zeros((K, len(self.points)), dtype=float)
        geom_mat = np.zeros((K, len(self.points)), dtype=bool)
        ps_nom = np.zeros((K, len(self.points)), dtype=float)
        pg_all = np.zeros((K, len(self.points), len(self.rho_grid)), dtype=np.float32) if (need_belief and K > 0) else None
        for k in range(K):
            obs = met.probe_observation(pos_mat[k], ax_mat[k], self.points, self.normals, reflectance_override=self.met.cfg.reflectance, R_cam=r_list[k])
            geom_mat[k] = obs["geom"]
            exp_sig[k] = obs["expected_sigma_mm"]
            ps_nom[k] = obs["p_survive"]
            if pg_all is not None:
                pg_all[k] = self._surv_prob_grid(obs).astype(np.float32)
        return {
            "q": q_mat, "pos": pos_mat, "axis": ax_mat, "R": r_list,
            "exp_sig": exp_sig, "geom": geom_mat, "ps_nom": ps_nom, "pg_all": pg_all,
            "build_time_s": float(time.perf_counter() - t0),
        }

    def _div_outer_sum(self, pos: np.ndarray, idx_mask: np.ndarray, weights: np.ndarray) -> np.ndarray:
        pts = self.points[idx_mask]
        if self.params.div_mode == "normal":
            v = self.normals[idx_mask]
        else:
            v = pts - np.asarray(pos, dtype=float)[None, :]
            v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        return (v * (weights * self.areas[idx_mask] / self.area_sum)[:, None]).T @ v

    def _div_logdet_gain(self, m_cum: np.ndarray, pos: np.ndarray, p_surv_k: np.ndarray, c_state: np.ndarray) -> float:
        geom_k = p_surv_k > 0.0
        if not np.any(geom_k):
            return 0.0
        # Smooth posterior novel-observation weight for diversity increment.
        w = (p_surv_k[geom_k] * (1.0 - np.clip(c_state[geom_k], 0.0, 0.999)))
        dm = self._div_outer_sum(pos, geom_k, w)
        scale = max(float(np.trace(m_cum)) / 3.0, 1e-9)
        m0 = m_cum + float(self.params.div_reg) * scale * np.eye(3)
        s0 = max(float(np.linalg.slogdet(m0)[1]), -50.0)
        s1 = float(np.linalg.slogdet(m0 + dm)[1])
        return max(0.0, s1 - s0)

    def _move_cost_norm(self, q: np.ndarray, pos: np.ndarray, R_cam: Any, q_prev: np.ndarray, pos_prev: np.ndarray, R_prev: np.ndarray) -> float:
        dq = np.asarray(q, dtype=float) - np.asarray(q_prev, dtype=float)
        if self.params.move_cost_mode == "cartesian" and R_cam is not None:
            dp = float(np.linalg.norm(np.asarray(pos) - np.asarray(pos_prev))) / max(float(self.params.cart_d_max_mm), 1.0)
            tr = float(np.trace(np.asarray(R_prev).T @ np.asarray(R_cam)))
            th = math.acos(min(1.0, max(-1.0, (tr - 1.0) * 0.5)))
            return dp + float(self.params.cart_beta_r) * th / math.radians(float(self.params.cart_theta_max_deg))
        return float(np.dot(dq, dq)) / max(float(self.params.travel_ref_rad2), 1e-6)

    def _precision_gain(self, obs: Mapping[str, Any], covered_prob: np.ndarray) -> float:
        """Expected new effective coverage weighted by relative measurement precision."""
        pw = float(self.params.prec_weight)
        ps = obs["p_survive"]
        w = np.ones_like(ps)
        if pw > 0.0:
            ratio = self.met.cfg.base_sigma_mm / np.maximum(obs["expected_sigma_mm"], 1e-6)
            q_prec = 1.0 / (1.0 + ratio ** (-4.0))  # (base_sigma/sigma)^4 / (1 + ...) = 1/(1+(sigma/base)^4)
            w = (1.0 - pw) + pw * q_prec
        return float(np.sum(self.areas * ps * (1.0 - covered_prob) * w) / self.area_sum)

    # -- outer sequence planning -------------------------------------------
    def plan(self, method_name: str = "mif_arm") -> PlanOutcome:
        t0 = time.perf_counter()
        p = self.params
        arm = self.arm
        arm.enable_self_collision = bool(p.enable_self_collision)
        arm._cache.clear()
        self.post_rho = None
        need_belief = bool(p.use_belief_rho or p.coverage_state == "posterior")
        if need_belief:
            self._init_rho_belief()

        # Workpiece AABB bounds for the free-space proposal search.
        lo, hi = self.vertices.min(0), self.vertices.max(0)
        radius = float(np.linalg.norm(hi - lo)) * 0.5
        span = max(radius + 200.0, 1.3 * p.standoff_mm)
        bounds = np.array([
            [self.center[0] - span, self.center[0] + span],
            [self.center[1] - span, self.center[1] + span],
            [max(lo[2] + 40.0, self.center[2] - 200.0), hi[2] + span],
        ], dtype=float)
        exclusion = (self.center, max(radius + 60.0, 0.75 * p.standoff_mm))

        # Initial arm configuration (feasible, above table).
        q_init = arm.clamp(np.array([0.0, -0.6, 1.4, 0.0, 1.0, 0.0]))
        if not arm.feasible(q_init):
            q_init = arm.clamp(np.array([0.0, 0.4, 1.5, 0.0, -1.0, 0.0]))
        q_prev = q_init
        q_prev2 = q_init
        pos_prev = arm.sensor_state(q_prev)[0]

        n_p = len(self.points)
        covered_prob = np.zeros(n_p, dtype=float)
        measured_once = np.zeros(n_p, dtype=bool)
        m_dir_cum = np.zeros((3, 3), dtype=float)
        obs_cov = np.zeros(n_p, dtype=float)   # belief updated from observed surviving points
        geom_covered = np.zeros(n_p, dtype=bool)
        measured_pts: List[np.ndarray] = []
        gs_scene = None

        positions: List[np.ndarray] = []
        axes: List[np.ndarray] = []
        qs: List[np.ndarray] = []
        rejected_ik = 0
        rejected_feas = 0
        rejected_seg = 0
        inner_stats: List[Dict[str, float]] = []
        proposal_stats: List[Dict[str, float]] = []
        stop_reason = "max_views"
        multi_pool = None
        selected_pool_idx: set = set()
        pool_build_s = 0.0
        if p.pool_mode == "multi_shell":
            multi_pool = self._build_multi_shell_pool(q_init, need_belief)
            pool_build_s = float(multi_pool["build_time_s"])

        for t in range(int(p.max_views)):
            c_state = measured_once.astype(float) if p.coverage_state in ("observed", "posterior") else covered_prob
            R_prev = arm.sensor_frame(q_prev)[2]
            # -- relevance weights (closed loop + Gaussian prior) ----------
            rel = self.task_prior.copy()
            self._last_rel_extra = rel.copy()
            if p.closed_loop:
                if p.feedback_source == "observed":
                    cov_for_rel = obs_cov
                elif p.feedback_source == "hybrid":
                    cov_for_rel = 0.5 * (covered_prob + obs_cov)
                else:
                    cov_for_rel = covered_prob
                if p.coverage_state in ("observed", "posterior"):
                    cov_for_rel = measured_once.astype(float)
                rel = rel * ((1.0 - np.clip(cov_for_rel, 0.0, 0.999)) ** p.cov_gamma)
            if p.use_gs_prior and measured_pts:
                gs_conf, gs_scene = self._gs_confidence(self.points, measured_pts)
                gs_conf = np.where(np.isfinite(gs_conf), gs_conf, 0.0)
                rel = rel * ((1.0 - np.clip(gs_conf, 0.0, 0.999)) ** p.gs_gamma + 0.05)
            rel = np.maximum(rel, 1e-4)
            self._last_rel_extra = rel / max(float(rel.max()), 1e-12)
            mf = meas_infofield.condition_meas_field(
                self.scene, self.unit_normals, rel, self.field_params,
                unit_reflectance=self._unit_reflectance_belief(),
                basis_up=self._field_basis_up(q_prev),
            )

            # -- candidate pool & Stage 1 ----------------------------------
            stage1: List[Dict[str, Any]] = []
            n_ik_fail_this_step = 0
            n_feas_fail_this_step = 0
            n_seg_fail = 0
            if multi_pool is not None:
                q_all = multi_pool["q"]
                K_pool = len(q_all)
                if K_pool == 0:
                    break
                if need_belief and multi_pool["pg_all"] is not None:
                    ps_all = np.einsum("ng,kng->kn", self.post_rho, multi_pool["pg_all"]).astype(float)
                else:
                    ps_all = multi_pool["ps_nom"]
                j_all = np.asarray([
                    float(meas_infofield.value_and_gradient(multi_pool["pos"][k], multi_pool["axis"][k], mf)[0])
                    for k in range(K_pool)
                ])
                ljs_all = np.log(np.maximum(j_all, 1e-12) / 1e-3)
                lj_min0, lj_span0 = float(ljs_all.min()), max(float(ljs_all.max() - ljs_all.min()), 1e-9)
                if p.move_cost_mode == "cartesian":
                    dp_all = np.linalg.norm(np.asarray(multi_pool["pos"]) - pos_prev[None, :], axis=1) / max(float(p.cart_d_max_mm), 1.0)
                    tr_rot = np.einsum("ij,kji->k", R_prev, np.asarray(multi_pool["R"]))
                    th_all = np.arccos(np.clip((tr_rot - 1.0) * 0.5, -1.0, 1.0))
                    mc_all = dp_all + float(p.cart_beta_r) * th_all / math.radians(float(p.cart_theta_max_deg))
                else:
                    dq_all = q_all - q_prev[None, :]
                    mc_all = np.einsum("ki,ki->k", dq_all, dq_all) / max(p.travel_ref_rad2, 1e-6)
                tr_all = mc_all * max(p.travel_ref_rad2, 1e-6)
                ds_all = q_all - (2.0 * q_prev - q_prev2)[None, :]
                sm_all = np.einsum("ki,ki->k", ds_all, ds_all)
                gain_all = np.asarray([
                    self._precision_gain({"p_survive": ps_all[k], "expected_sigma_mm": multi_pool["exp_sig"][k]}, c_state)
                    for k in range(K_pool)
                ])
                w_cov_t = p.w_cov * gain_all + p.w_info * (ljs_all - lj_min0) / lj_span0 \
                    - p.lambda_move * mc_all \
                    - p.lambda_smooth * sm_all / max(p.smooth_ref_rad2, 1e-6)
                order_pool = np.argsort(-w_cov_t, kind="stable")
                qs_so_far = np.asarray(qs, dtype=float).reshape(-1, 6)
                n_seg_fail = 0
                shortlist_p: List[int] = []
                for kk in order_pool:
                    k = int(kk)
                    if k in selected_pool_idx:
                        continue
                    if p.pool_min_q_dist > 0.0 and len(qs_so_far):
                        if float(np.min(np.linalg.norm(qs_so_far - q_all[k], axis=1))) < float(p.pool_min_q_dist):
                            continue
                    if p.segment_safe and not arm.segment_path_feasible(q_prev, q_all[k], n_steps=int(p.segment_steps))[0]:
                        n_seg_fail += 1
                        continue
                    shortlist_p.append(k)
                    if len(shortlist_p) >= max(int(p.pool_shortlist), int(p.coarse_pool)):
                        break
                div_gain_all = np.zeros(K_pool, dtype=float)
                if p.w_div > 0.0:
                    for k in range(K_pool):
                        div_gain_all[k] = self._div_logdet_gain(m_dir_cum, multi_pool["pos"][k], ps_all[k], c_state)
                for k in shortlist_p:
                    q_eval = q_all[k]
                    info = arm.feasibility_detail(q_eval)
                    if not info["feasible"]:
                        n_feas_fail_this_step += 1
                        continue
                    ps_k = ps_all[k]
                    dq = q_eval - q_prev
                    stage1.append({
                        "div_gain": float(div_gain_all[k]),
                        "pool_idx": k, "q": q_eval, "pos": multi_pool["pos"][k],
                        "axis": multi_pool["axis"][k], "R_cam": multi_pool["R"][k], "j": float(j_all[k]),
                        "gain_eff": float(gain_all[k]),
                        "travel_q2": float(np.dot(dq, dq)),
                        "move_cost_norm": float(mc_all[k]),
                        "smooth": float(np.sum((q_eval - 2.0 * q_prev + q_prev2) ** 2)),
                        "p_survive": ps_k, "geom": multi_pool["geom"][k],
                        "expected_sigma_mm": multi_pool["exp_sig"][k],
                        "expected_bias_mm": np.zeros_like(ps_k),
                    })
            else:
                cand_xa: List[Tuple[np.ndarray, np.ndarray]] = []
                shortlist: List[int] = []
                if p.cand_mode == "cluster_ring":
                    cand_xa = self._legacy_pool(mf, bounds, self.center, t)
                    n_base = len(cand_xa)
                    ring_cands = self._cluster_ring_proposals(rel, bounds, table_z_min=float(getattr(arm, "table_z_mm", 0.0)))
                    cand_xa = cand_xa + ring_cands
                    n_all = len(cand_xa)
                    j_all_l = np.asarray([
                        float(meas_infofield.field_scores(mf, x[None, :], axis=a)[0])
                        for x, a in cand_xa
                    ]) if n_all else np.zeros(0)
                    base_idx = list(np.argsort(-j_all_l[:n_base], kind="stable")[:max(6, p.coarse_pool)]) if n_base else []
                    tail = [i for i in range(n_base) if i not in base_idx]
                    base_short = list(dict.fromkeys(base_idx + tail[::max(1, len(tail) // 6)][:6]))
                    ring_scores = sorted(((float(j_all_l[n_base + i]), i) for i in range(len(ring_cands))), key=lambda z: -z[0])
                    ring_short = [n_base + i for _s, i in ring_scores[:8]]
                    shortlist = list(dict.fromkeys(base_short + ring_short))
                elif p.cand_mode == "dual":
                    field_cands, unc_cands = self._dual_candidate_pool(mf, rel, bounds, radius)
                    all_cands = field_cands + unc_cands
                    j_vals = np.asarray([
                        float(meas_infofield.field_scores(mf, x[None, :], axis=a)[0]) for x, a in all_cands
                    ]) if all_cands else np.zeros(0)
                    n_field = len(field_cands)
                    quota = max(p.coarse_pool, p.refine_top_k * 2)
                    n_field_pick = int(round(quota * p.field_quota_frac))
                    f_idx = list(np.argsort(-j_vals[:n_field], kind="stable")[:n_field_pick]) if n_field else []
                    u_local = list(np.argsort(-j_vals[n_field:], kind="stable")[:max(quota - len(f_idx), 6)]) if unc_cands else []
                    shortlist = list(dict.fromkeys(f_idx + [n_field + int(i) for i in u_local]))[:max(quota, 12)]
                    cand_xa = all_cands
                else:
                    cand_xa, shortlist = self._legacy_pool_and_shortlist(mf, bounds, self.center, t)
                for i_c in shortlist:
                    x_c, a_c = cand_xa[i_c]
                    q0, ok_ik, _pe, _ae = arm.ik(x_c, a_c, seed=q_prev, check_collision=False)
                    if not ok_ik:
                        n_ik_fail_this_step += 1
                        continue
                    q_eval = self.arm.clamp(q0, p.joint_margin_rad) if p.optimize_on_manifold else q0
                    info = arm.feasibility_detail(q_eval)
                    if not info["feasible"] or not arm.within_limits(q_eval, p.joint_margin_rad * 0.5):
                        n_feas_fail_this_step += 1
                        continue
                    if p.segment_safe and not arm.segment_path_feasible(q_prev, q_eval, n_steps=int(p.segment_steps))[0]:
                        n_seg_fail += 1
                        continue
                    pos, axis, R_cam = self._pose_tuple(q_eval)
                    j_val, _, _ = meas_infofield.value_and_gradient(pos, axis, mf)
                    obs = self.met.probe_observation(pos, axis, self.points, self.normals, reflectance_override=self.met.cfg.reflectance, R_cam=R_cam)
                    p_surv_plan = self._posterior_pred_surv(obs) if need_belief else obs["p_survive"]
                    gain_eff = self._precision_gain({**obs, "p_survive": p_surv_plan}, c_state)
                    dq = q_eval - q_prev
                    travel_q2 = float(np.dot(dq, dq))
                    smooth = float(np.sum((q_eval - 2.0 * q_prev + q_prev2) ** 2))
                    div_g = self._div_logdet_gain(m_dir_cum, pos, p_surv_plan, c_state) if p.w_div > 0.0 else 0.0
                    stage1.append({
                        "div_gain": div_g,
                        "pool_idx": -1, "q": q_eval, "pos": pos, "axis": axis, "R_cam": R_cam, "j": float(j_val),
                            "gain_eff": gain_eff, "travel_q2": travel_q2,
                        "move_cost_norm": self._move_cost_norm(q_eval, pos, R_cam, q_prev, pos_prev, R_prev),
                        "smooth": smooth,
                        "p_survive": p_surv_plan, "geom": obs["geom"],
                        "expected_sigma_mm": obs["expected_sigma_mm"], "expected_bias_mm": obs["expected_bias_mm"],
                    })

            # Rank stage-1 candidates by a normalised joint objective to choose
            # which ones deserve inner manifold refinement.
            def _outer_score(rec: Mapping[str, Any], logj_min: float, logj_span: float) -> float:
                lj = math.log(max(rec["j"], 1e-12) / 1e-3)
                info_norm = (lj - logj_min) / logj_span if logj_span > 1e-9 else 0.0
                return (
                    p.w_cov * rec["gain_eff"]
                    + p.w_info * info_norm
                    + p.w_div * float(rec.get("div_gain", 0.0))
                    - p.lambda_move * rec.get("move_cost_norm", rec["travel_q2"] / max(p.travel_ref_rad2, 1e-6))
                    - p.lambda_smooth * rec["smooth"] / max(p.smooth_ref_rad2, 1e-6)
                )

            if stage1:
                ljs = [math.log(max(r["j"], 1e-12) / 1e-3) for r in stage1]
                lj_min0, lj_span0 = min(ljs), max(max(ljs) - min(ljs), 1e-9)
                for r in stage1:
                    r["score0"] = _outer_score(r, lj_min0, lj_span0)
                stage1.sort(key=lambda r: -r["score0"])
                to_refine = stage1[:max(0, p.refine_top_k)] if p.optimize_on_manifold else []
                path_mode = p.inner_mode == "path"
                for r in to_refine:
                    if path_mode:
                        _q_last, st = self._refine_on_manifold(r["q"], mf, q_prev, self.center)
                        trace = st.pop("trace", [(r["q"], r["j"])])
                        nc = max(2, int(p.inner_checkpoints))
                        if len(trace) > nc:
                            pick = np.linspace(0, len(trace) - 1, nc).round().astype(int)
                            checkpoints = [trace[int(i)] for i in sorted(set(pick.tolist()))]
                        else:
                            checkpoints = trace
                        # Evaluate every checkpoint on the outer objective with
                        # the fixed pre-refinement normalisation and keep the best
                        # (index 0 is the unrefined q0, guaranteeing monotone gain).
                        best_rec = None
                        for q_c, _jc in checkpoints:
                            pos_c, axis_c, R_cam_c = self._pose_tuple(q_c)
                            if not arm.feasible(q_c):
                                continue
                            if p.segment_safe and not arm.segment_path_feasible(q_prev, q_c, n_steps=int(p.segment_steps))[0]:
                                continue
                            j_c, _, _ = meas_infofield.value_and_gradient(pos_c, axis_c, mf)
                            obs_c = self.met.probe_observation(pos_c, axis_c, self.points, self.normals, reflectance_override=self.met.cfg.reflectance, R_cam=R_cam_c)
                            psp_c = self._posterior_pred_surv(obs_c) if need_belief else obs_c["p_survive"]
                            dq_c = q_c - q_prev
                            rec_c = {
                                "div_gain": self._div_logdet_gain(m_dir_cum, pos_c, psp_c, c_state) if p.w_div > 0.0 else 0.0,
                                "q": q_c, "pos": pos_c, "axis": axis_c, "R_cam": R_cam_c, "j": float(j_c),
                                "gain_eff": self._precision_gain({**obs_c, "p_survive": psp_c}, c_state),
                                "travel_q2": float(np.dot(dq_c, dq_c)),
                                "move_cost_norm": self._move_cost_norm(q_c, pos_c, R_cam_c, q_prev, pos_prev, R_prev),
                                "smooth": float(np.sum((q_c - 2.0 * q_prev + q_prev2) ** 2)),
                                "p_survive": psp_c, "geom": obs_c["geom"],
                                "expected_sigma_mm": obs_c["expected_sigma_mm"], "expected_bias_mm": obs_c["expected_bias_mm"],
                            }
                            rec_c["score"] = _outer_score(rec_c, lj_min0, lj_span0)
                            if best_rec is None or rec_c["score"] > best_rec["score"]:
                                best_rec = rec_c
                        st["accepted_path_best_score_gain"] = (
                            float(best_rec["score"] - r["score0"]) if best_rec is not None else 0.0
                        )
                        inner_stats.append(st)
                        if best_rec is not None:
                            for k in ("q", "pos", "axis", "R_cam", "j", "gain_eff", "travel_q2", "smooth", "p_survive", "geom", "expected_sigma_mm", "expected_bias_mm"):
                                r[k] = best_rec[k]
                    else:
                        q_ref, st = self._refine_on_manifold(r["q"], mf, q_prev, self.center)
                        st.pop("trace", None)
                        inner_stats.append(st)
                        pos, axis, R_cam_r = self._pose_tuple(q_ref)
                        info = arm.feasibility_detail(q_ref)
                        if not info["feasible"] or (p.segment_safe and not arm.segment_path_feasible(q_prev, q_ref, n_steps=6)[0]):
                            continue
                        j_val, _, _ = meas_infofield.value_and_gradient(pos, axis, mf)
                        obs = self.met.probe_observation(pos, axis, self.points, self.normals, reflectance_override=self.met.cfg.reflectance, R_cam=R_cam_r)
                        psp_r = self._posterior_pred_surv(obs) if need_belief else obs["p_survive"]
                        r["q"], r["pos"], r["axis"], r["R_cam"], r["j"] = q_ref, pos, axis, R_cam_r, float(j_val)
                        r["gain_eff"] = self._precision_gain({**obs, "p_survive": psp_r}, c_state)
                        r["div_gain"] = self._div_logdet_gain(m_dir_cum, pos, psp_r, c_state) if p.w_div > 0.0 else 0.0
                        dq = q_ref - q_prev
                        r["travel_q2"] = float(np.dot(dq, dq))
                        r["move_cost_norm"] = self._move_cost_norm(q_ref, pos, R_cam_r, q_prev, pos_prev, R_prev)
                        r["smooth"] = float(np.sum((q_ref - 2.0 * q_prev + q_prev2) ** 2))
                        r["p_survive"], r["geom"] = psp_r, obs["geom"]
                        r["expected_sigma_mm"], r["expected_bias_mm"] = obs["expected_sigma_mm"], obs["expected_bias_mm"]
                if p.optimize_roll and stage1:
                    stage1.sort(key=lambda r: -float(r.get("score", r.get("score0", 0.0))))
                    roll_top = min(len(stage1), max(p.refine_top_k, 5))
                    for r in stage1[:roll_top]:
                        q_cur = r["q"]
                        pos_q, ax_q, R_q = self._pose_tuple(q_cur)
                        if R_q is None:
                            R_q = np.column_stack([self.arm.sensor_frame(q_cur)[2]])
                        best_r = r
                        for droll in p.roll_offsets_rad:
                            if abs(float(droll)) < 1e-9:
                                continue
                            # Rotate current R_cam about current optical axis ax_q.
                            ang = float(droll)
                            K_s = np.array([[0.0, -ax_q[2], ax_q[1]], [ax_q[2], 0.0, -ax_q[0]], [-ax_q[1], ax_q[0], 0.0]])
                            R_rot = np.eye(3) + math.sin(ang) * K_s + (1.0 - math.cos(ang)) * (K_s @ K_s)
                            R_target = R_rot @ R_q
                            q_try, ok_t, _pe, _ae = arm.ik_pose(
                                pos_q, R_target, seed=q_cur, n_seeds=2, max_iterations=40,
                                check_collision=True, pos_tol_mm=2.5, ang_tol_rad=0.06,
                            )
                            if not ok_t or not arm.within_limits(q_try, p.joint_margin_rad * 0.5):
                                continue
                            if not arm.feasible(q_try) or (p.segment_safe and not arm.segment_path_feasible(q_prev, q_try, n_steps=6)[0]):
                                continue
                            pos_t, axis_t, R_t = self._pose_tuple(q_try)
                            j_t, _, _ = meas_infofield.value_and_gradient(pos_t, axis_t, mf)
                            obs_t = self.met.probe_observation(pos_t, axis_t, self.points, self.normals, reflectance_override=self.met.cfg.reflectance, R_cam=R_t)
                            psp_t = self._posterior_pred_surv(obs_t) if need_belief else obs_t["p_survive"]
                            dq_t = q_try - q_prev
                            rec_t = {
                                "div_gain": self._div_logdet_gain(m_dir_cum, pos_t, psp_t, c_state) if p.w_div > 0.0 else 0.0,
                                "q": q_try, "pos": pos_t, "axis": axis_t, "R_cam": R_t, "j": float(j_t),
                                "gain_eff": self._precision_gain({**obs_t, "p_survive": psp_t}, c_state),
                                "travel_q2": float(np.dot(dq_t, dq_t)),
                                "move_cost_norm": self._move_cost_norm(q_try, pos_t, R_t, q_prev, pos_prev, R_prev),
                                "smooth": float(np.sum((q_try - 2.0 * q_prev + q_prev2) ** 2)),
                                "p_survive": psp_t, "geom": obs_t["geom"],
                                "expected_sigma_mm": obs_t["expected_sigma_mm"], "expected_bias_mm": obs_t["expected_bias_mm"],
                            }
                            rec_t["score"] = _outer_score(rec_t, lj_min0, lj_span0)
                            if rec_t["score"] > float(best_r.get("score", best_r.get("score0", -1e18))) + 1e-9:
                                best_r = rec_t
                        if best_r is not r:
                            r.update(best_r)
                if not path_mode:
                    ljs = [math.log(max(r["j"], 1e-12) / 1e-3) for r in stage1]
                    lj_min, lj_span = min(ljs), max(max(ljs) - min(ljs), 1e-9)
                else:
                    lj_min, lj_span = lj_min0, lj_span0
                best = None
                for r in stage1:
                    r["score"] = _outer_score(r, lj_min, lj_span)
                    if best is None or r["score"] > best["score"]:
                        best = r
            else:
                best = None

            rejected_ik += n_ik_fail_this_step
            rejected_feas += n_feas_fail_this_step
            rejected_seg += n_seg_fail
            proposal_stats.append({
                "candidates_evaluated": len(stage1),
                "ik_failed": n_ik_fail_this_step,
                "infeasible": n_feas_fail_this_step,
            })
            if best is None:
                stop_reason = "no_feasible_candidate"
                break

            # Expected effective coverage stopping test (planner's own estimate).
            new_cov = 1.0 - (1.0 - covered_prob) * (1.0 - best["p_survive"])
            eff_est = float(np.sum(self.areas * new_cov) / self.area_sum)
            if p.stop_at_target and eff_est >= p.target_eff_cov and len(positions) >= 1:
                # Still execute this view (it achieved the target) then stop.
                execute_then_stop = True
            else:
                execute_then_stop = False

            positions.append(best["pos"])
            axes.append(best["axis"])
            qs.append(best["q"])
            if int(best.get("pool_idx", -1)) >= 0:
                selected_pool_idx.add(int(best["pool_idx"]))
            # Update coverage estimates & simulated measured points for GS prior.
            covered_prob = new_cov
            geom_covered |= best["geom"]
            # Simulate which probes survive from the planner's viewpoint to feed the
            # Gaussian prior (deterministic draw from planner step index and run seed).
            # Physical measurement outcome at the executed pose: uses TRUE local
            # reflectance (may differ from planner's nominal prior).  Prediction
            # used reflectance_override; feedback uses reality.
            obs_true = self.met.probe_observation(best["pos"], best["axis"], self.points, self.normals, R_cam=best.get("R_cam"))
            rng_draw = np.random.default_rng(770000 + t * 131 + 11)
            surv = obs_true["geom"] & (rng_draw.random(len(self.points)) < obs_true["p_survive"])
            best["obs_surv"] = surv
            if p.closed_loop and p.feedback_source in ("observed", "hybrid"):
                obs_cov = 1.0 - (1.0 - obs_cov) * (1.0 - surv.astype(float) * p.obs_feedback_gain)
            if p.w_div > 0.0:
                _w_covm = best["p_survive"] * (1.0 - np.clip(c_state, 0.0, 0.999))
                _gm = np.asarray(best["geom"], dtype=bool) & (_w_covm > 0.0)
                if np.any(_gm):
                    m_dir_cum = m_dir_cum + self._div_outer_sum(best["pos"], _gm, _w_covm[_gm])
            measured_once |= surv
            if need_belief:
                self._update_rho_posterior(obs_true, surv)
            if np.any(surv):
                if p.gs_noisy_obs:
                    sig = obs_true["expected_sigma_mm"][surv]
                    bias = obs_true["expected_bias_mm"][surv]
                    off = rng_draw.normal(0.0, 1.0, size=(int(surv.sum()), 1)) * sig[:, None] + bias[:, None]
                    measured_pts.append(self.points[surv] + self.normals[surv] * off)
                else:
                    measured_pts.append(self.points[surv])
            q_prev2 = q_prev
            q_prev = best["q"]
            pos_prev = best["pos"]

            if execute_then_stop:
                stop_reason = "target_reached"
                break

        elapsed = time.perf_counter() - t0
        stats: Dict[str, Any] = {
            "rejected_ik_total": int(rejected_ik),
            "rejected_feas_total": int(rejected_feas),
            "rejected_segment_total": int(rejected_seg),
            "pool_build_time_s": round(pool_build_s, 4),
            "pool_size": int(len(multi_pool["q"])) if multi_pool is not None else 0,
            "stop_reason": stop_reason,
            "selected_views": len(positions),
            "mean_f_gain_inner": float(np.mean([s["f_gain"] for s in inner_stats])) if inner_stats else 0.0,
            "mean_j_gain_inner_pct": float(np.mean([(s["j_end"] - s["j_start"]) / max(s["j_start"], 1e-12) for s in inner_stats]) * 100.0) if inner_stats else 0.0,
            "proposals": proposal_stats,
        }
        return PlanOutcome(method_name, positions, axes, qs, float(elapsed), stats)

    def plan_posthoc(self, mode: str = "batch", cartesian_steps: int = 40) -> PlanOutcome:
        """Post-hoc feasibility filtering baseline on the SAME MIF field.

        The planner runs in *Cartesian* space (sequential field maximisation via
        candidate scoring on planner probes, with closed-loop relevance update
        but **no IK and no joint-space travel cost**).  Afterwards a rigid
        post-filter maps each Cartesian pose to a joint vector through ``arm.ik``
        and rejects infeasible configurations:
          * ``mode="batch"``: filter a batch of ``max_views`` Cartesian-optimal
            views and execute only the survivors (classic plan-then-filter).
          * ``mode="fill"``: walk down a ``cartesian_steps`` Cartesian ranking and
            accept the first ``max_views`` views that pass IK+feasibility (pays
            for all IK rejections; poses are accepted as found, never refined).
        """
        t0 = time.perf_counter()
        p = self.params
        arm = self.arm
        lo, hi = self.vertices.min(0), self.vertices.max(0)
        radius = float(np.linalg.norm(hi - lo)) * 0.5
        span = max(radius + 200.0, 1.3 * p.standoff_mm)
        bounds = np.array([
            [self.center[0] - span, self.center[0] + span],
            [self.center[1] - span, self.center[1] + span],
            [max(lo[2] + 40.0, self.center[2] - 200.0), hi[2] + span],
        ], dtype=float)
        n_steps = int(p.max_views if mode == "batch" else cartesian_steps)
        covered_prob = np.zeros(len(self.points), dtype=float)
        measured_pts: List[np.ndarray] = []
        cart_views: List[Tuple[np.ndarray, np.ndarray]] = []
        n_raw_ik_calls = 0

        for t in range(n_steps):
            rel = self.task_prior.copy()
            if p.closed_loop:
                rel = rel * ((1.0 - np.clip(covered_prob, 0.0, 0.999)) ** p.cov_gamma)
            if p.use_gs_prior and measured_pts:
                gs_conf, _ = self._gs_confidence(self.points, measured_pts)
                gs_conf = np.where(np.isfinite(gs_conf), gs_conf, 0.0)
                rel = rel * ((1.0 - np.clip(gs_conf, 0.0, 0.999)) ** p.gs_gamma + 0.05)
            rel = np.maximum(rel, 1e-4)
            mf = meas_infofield.condition_meas_field(self.scene, self.unit_normals, rel, self.field_params)
            field_cands, unc_cands = self._dual_candidate_pool(mf, rel, bounds, radius)
            legacy = self._legacy_pool(mf, bounds, self.center, t)
            pool = legacy + unc_cands
            # Cartesian stage-1 scoring (NO IK / NO joint limits): score by field
            # and expected new coverage, analogous to unconstrained field NBV.
            scored = []
            for x, a in pool:
                j_val = float(meas_infofield.field_scores(mf, x[None, :], axis=a)[0])
                obs = self.met.probe_observation(x, a, self.points, self.normals)
                gain = float(np.sum(self.areas * obs["p_survive"] * (1.0 - covered_prob)) / self.area_sum)
                # Cartesian normalised information term (same [0,1] scale idea).
                scored.append((x, a, j_val, gain, obs))
            ljs = [math.log(max(s[2], 1e-12) / 1e-3) for s in scored]
            lmin, lspan = min(ljs), max(max(ljs) - min(ljs), 1e-9)
            scored.sort(key=lambda s: -(p.w_cov * (s[3] / 0.15) * 0.15 + p.w_info * (math.log(max(s[2], 1e-12) / 1e-3) - lmin) / lspan))
            # Use the same weighting convention as the arm planner's score0.
            def _c_score(s):
                lj = math.log(max(s[2], 1e-12) / 1e-3)
                info_norm = (lj - lmin) / lspan if lspan > 1e-9 else 0.0
                return p.w_cov * s[3] + p.w_info * info_norm
            scored.sort(key=lambda s: -_c_score(s))
            # Pick top Cartesian view without spatial IK check; deduplicate near-repeats.
            chosen = None
            for cand in scored:
                x, a = cand[0], cand[1]
                if any(float(np.linalg.norm(x - c[0])) < 15.0 and float(np.dot(a, c[1])) > 0.995 for c in cart_views):
                    continue
                chosen = cand
                break
            if chosen is None:
                break
            x, a, _j, _g, obs = chosen
            cart_views.append((x, a))
            covered_prob = 1.0 - (1.0 - covered_prob) * (1.0 - obs["p_survive"])
            rng_draw = np.random.default_rng(770000 + t * 131 + 11)
            surv = obs["geom"] & (rng_draw.random(len(self.points)) < obs["p_survive"])
            if np.any(surv):
                measured_pts.append(self.points[surv])

        positions: List[np.ndarray] = []
        axes: List[np.ndarray] = []
        qs: List[np.ndarray] = []
        rej_ik, rej_feas = 0, 0
        q_seed = arm.clamp(np.array([0.0, -0.6, 1.4, 0.0, 1.0, 0.0]))
        # Travel of the Cartesian plan order (kept in original sequence, no 2-opt repair).
        for (x, a) in cart_views:
            q, ok, _pe, _ae = arm.ik(x, a, seed=q_seed, check_collision=False)
            n_raw_ik_calls += 1
            if not ok:
                rej_ik += 1
                continue
            if not arm.feasible(q) or not arm.within_limits(q, p.joint_margin_rad * 0.5):
                rej_feas += 1
                continue
            pos, axis, _jp, _ja = arm.sensor_state(q)
            positions.append(pos)
            axes.append(axis)
            qs.append(q)
            q_seed = q
            if mode == "batch" and len(positions) >= int(p.max_views):
                break
            if mode == "fill" and len(positions) >= int(p.max_views):
                break

        elapsed = time.perf_counter() - t0
        n_cart = len(cart_views)
        stats = {
            "rejected_ik_total": int(rej_ik),
            "rejected_feas_total": int(rej_feas),
            "posthoc_cartesian_proposed": int(n_cart),
            "posthoc_drop_fraction": float((rej_ik + rej_feas) / max(n_cart, 1)),
            "posthoc_ik_calls": int(n_raw_ik_calls),
            "selected_views": len(positions),
            "stop_reason": "posthoc_filtered",
        }
        return PlanOutcome(f"posthoc_{mode}", positions, axes, qs, float(elapsed), stats)


# ---------------------------------------------------------------------------
# Baseline adapters (shared reachable gate + shared execution binding)
# ---------------------------------------------------------------------------
class _AreaSampledSurfaceModel(planning_methods.SurfaceModel):
    """SurfaceModel whose ``sample()`` returns area-weighted surface probes.

    The stock ``SurfaceModel.sample`` voxel-thins **STL vertices**, which on a
    coarse CAD tessellation are concentrated on corners and creases (a small
    plate then yields only a handful of probe points).  Here we pre-sample the
    triangle interiors area-weightedly and voxel-thin *those* probes at the
    requested spacing, so baselines judge visibility and coverage on genuine
    surface samples instead of a handful of corner vertices.  Only ``sample``
    is overridden; occlusion meshes, curvature and planner code are untouched.
    """

    def __init__(self, vertices: np.ndarray, triangles: np.ndarray, samples: np.ndarray, sample_normals: np.ndarray):
        super().__init__(vertices, triangles, np.zeros((1, 3)))
        self._sample_points = np.asarray(samples, dtype=float)
        self._sample_normals = np.asarray(sample_normals, dtype=float)

    def sample(self, spacing_mm: float, limit: int = 600):
        spacing = max(1e-3, float(spacing_mm))
        keys = np.floor(self._sample_points / spacing).astype(np.int64)
        _uniq, idx = np.unique(keys, axis=0, return_index=True)
        idx = np.sort(idx)
        if len(idx) > int(limit):
            # Deterministic spatial spread (linspace on sorted voxel order).
            idx = idx[np.linspace(0, len(idx) - 1, int(limit)).astype(int)]
        return self._sample_points[idx], self._sample_normals[idx]


def run_baseline(
    method: str,
    *,
    vertices_mm: np.ndarray,
    triangles_mm: np.ndarray,
    arm: Any,
    met: Any,
    max_views: int = 10,
    target_fraction: float = 0.97,
    options: Optional[Mapping[str, Any]] = None,
) -> PlanOutcome:
    t0 = time.perf_counter()
    s_pts, s_nrm, _s_a, _s_c = met._sample_surface(24000, 555001)
    surface = _AreaSampledSurfaceModel(
        np.asarray(vertices_mm, dtype=float), np.asarray(triangles_mm, dtype=int), s_pts, s_nrm
    )
    cone = planning_methods.ScanCone(
        fov_width_deg=met.cfg.fov_w_deg, fov_height_deg=met.cfg.fov_h_deg,
        working_distance_mm=met.cfg.working_distance_mm,
        dof_min_mm=met.cfg.dof_min_mm, dof_max_mm=met.cfg.dof_max_mm,
        max_incidence_deg=met.cfg.max_incidence_deg,
    )

    # Reachability gate: IK + joint-limit/collision/singularity check.  The IK
    # solutions are cached by the arm model, so selected stations reuse them.
    gate_stats = {"calls": 0, "pass": 0, "ik_fail": 0, "limits": 0, "collision": 0, "singular": 0, "table": 0}

    def reachable(point: np.ndarray, eye: np.ndarray) -> bool:
        gate_stats["calls"] += 1
        tgt = np.asarray(eye, dtype=float)
        # Aim at the candidate's own surface target point (matches the planner's
        # look-at orientation for this station, not a single global centroid).
        a = _unit(np.asarray(point, dtype=float) - tgt)
        q, ok, _pe, _ae = arm.ik(tgt, a, seed=None, check_collision=False)
        if not ok:
            gate_stats["ik_fail"] += 1
            return False
        detail = arm.feasibility_detail(q)
        if detail["feasible"]:
            gate_stats["pass"] += 1
            return True
        for r in detail["reasons"]:
            gate_stats[r] = gate_stats.get(r, 0) + 1
        return False

    scene = planning_methods.PlanningScene(surface=surface, cone=cone, reachable=reachable)
    opts: Dict[str, Any] = {"max_views": int(max_views)}
    if options:
        opts.update(dict(options))
    try:
        result = planning_methods.plan(scene, method=method, **opts)
    except TypeError:
        opts.pop("target_fraction", None)
        result = planning_methods.plan(scene, method=method, **opts)

    # Bind to arm joint vectors in sequence (ignore planner's internal 2-opt reorder
    # cost? keep given order to reflect the method's own sequencing).
    positions: List[np.ndarray] = []
    axes: List[np.ndarray] = []
    qs: List[np.ndarray] = []
    rejected = 0
    q_seed = arm.clamp(np.array([0.0, -0.6, 1.4, 0.0, 1.0, 0.0]))
    for vp in result.viewpoints[:max_views]:
        eye = np.asarray(vp.position_mm, dtype=float)
        tgt = np.asarray(vp.target_mm, dtype=float)
        a = _unit(tgt - eye)
        q, ok, _pe, _ae = arm.ik(eye, a, seed=q_seed, check_collision=False)
        if not ok or not arm.feasible(q):
            rejected += 1
            continue
        pos, axis, _jp, _ja = arm.sensor_state(q)
        positions.append(pos)
        axes.append(axis)
        qs.append(q)
        q_seed = q

    # Station-to-station joint metrics (same convention for all methods).
    q_series = np.asarray(qs, dtype=float) if qs else np.zeros((0, 6))
    traj = trajectory_metrics(q_series)
    stats = dict(result.stats or {})
    # Drop bulky arrays from stats to keep JSON light.
    stats = {k: v for k, v in stats.items() if isinstance(v, (int, float, str, bool, list, dict))}
    stats.update({
        "baseline_coverage_fraction": float(result.coverage_fraction),
        "rejected_execution_views": int(rejected),
        "gate_calls": int(gate_stats["calls"]),
        "gate_pass": int(gate_stats["pass"]),
        "gate_ik_fail": int(gate_stats["ik_fail"]),
        "gate_limits": int(gate_stats["limits"]),
        "gate_collision": int(gate_stats["collision"]),
        "gate_singular": int(gate_stats["singular"]),
        "gate_table": int(gate_stats["table"]),
        "selected_views": len(positions),
        **traj,
    })
    return PlanOutcome(method, positions, axes, qs, float(time.perf_counter() - t0), stats)


def trajectory_metrics(q_series: np.ndarray) -> Dict[str, float]:
    q = np.asarray(q_series, dtype=float).reshape(-1, 6)
    if len(q) < 2:
        return {"joint_travel_rad": 0.0, "joint_smoothness": 0.0, "max_joint_step_rad": 0.0, "exec_views_with_q": float(len(q))}
    dq = np.diff(q, axis=0)
    travel = float(np.linalg.norm(dq, axis=1).sum())
    max_step = float(np.max(np.linalg.norm(dq, axis=1)))
    smooth = float(np.mean(np.sum(np.diff(q, n=2, axis=0) ** 2, axis=1))) if len(q) >= 3 else 0.0
    return {
        "joint_travel_rad": travel,
        "joint_smoothness": smooth,
        "max_joint_step_rad": max_step,
        "exec_views_with_q": float(len(q)),
    }
