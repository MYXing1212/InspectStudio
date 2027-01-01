# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Forward structured-light measurement simulation and metrology metrics.

A single deterministic measurement model is shared by every viewpoint-planning
method in the study so that comparisons reflect *planning* quality rather than
per-method evaluators.

Model
-----
For an observation from sensor origin ``x`` with optical axis ``a``:

1. **Visibility** -- a probe ``p`` is geometrically measurable iff it lies
   inside the rectangular FOV (half-angles ``atan2``), the depth-of-field
   interval, within the incidence limit ``eta = n.p_view >= cos(theta_max)``
   and the segment ``[x, p]`` is not occluded by other triangles of the part
   (Open3D Embree ray casting).
2. **Intensity prior** -- ``I = clip(rho * eta * (d_ref / r)^2, 0, 1)``.
3. **Survival (depth dropout)** -- ``P(survive) = DropoutModel.probability(r,
   incidence_deg, I)`` from :mod:`sim.measurement_quality` (four-parameter
   logistic sensor-return model).  A probe survives a view when a deterministic
   uniform draw (seeded by ``(seed, view_index, probe_index)``) falls below
   ``P(survive)``.
4. **Point error** -- the surviving depth sample is displaced along its normal
   by ``e = bias + noise`` with
   ``sigma = base_sigma * (r/d_ref)^2 * (1/eta)^2 * (rho0/rho)``
   and a systematic bias ``bias = b0 * (1/eta - 1) * (r/d_ref)^2 * (rho0/rho)``
   along the surface normal (modulation/indirect-illumination bias growing with
   obliquity, cf. Zhang et al. 2026 Section 2.1).  Repeated observations of
   the same probe from multiple views are averaged (multi-view fusion), which
   reduces zero-mean noise but not systematic bias.

Independent metrology reference
-------------------------------
* ``accuracy_rmse_mm`` / ``accuracy_mae_mm``: distances of the fused measured
  points to the *exact reference mesh* (Open3D closest-point distances), not to
  the planning probes;
* ``coverage`` / ``effective_coverage``: area-weighted fraction of surface
  probes geometrically measured / surviving at least once, measured on a
  **held-out reference probe set** that is never used by any planner;
* ``feature_effective_coverage``: effective coverage on the high-curvature
  quartile of the reference probes;
* ``density_uniformity``: 1 minus coefficient of variation of fused-observation
  counts per probe over covered probes (higher = more even coverage).

Pure Python/NumPy + Open3D (already a project dependency).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "MetrologyConfig",
    "ScanMetrology",
]


@dataclass(frozen=True)
class MetrologyConfig:
    fov_w_deg: float = 38.26
    fov_h_deg: float = 21.94
    dof_min_mm: float = 350.0
    dof_max_mm: float = 650.0
    working_distance_mm: float = 490.0
    max_incidence_deg: float = 45.0
    reflectance: float = 0.85
    base_sigma_mm: float = 0.03
    bias0_mm: float = 0.04
    occlusion_tol_mm: float = 3.0
    feature_percentile: float = 75.0
    min_survival_prob: float = 0.0
    table_z_mm: Optional[float] = None   # solid support plane: rays below/at plane are blocked
    rho_mode: str = "uniform"            # "uniform" | "spatial" (unknown spatially varying albedo)
    dropout_weights: Optional[Tuple[float, float, float, float]] = None  # override logistic weights
    rho_base: float = 0.80               # spatial albedo baseline (spatial mode)
    rho_amp: float = 0.18                # spatial sinusoidal amplitude
    rho_dark_amp: float = 0.50           # spatial dark-patch depth
    rho_clip_min: float = 0.20
    rho_clip_max: float = 0.98


class ScanMetrology:
    """Reusable simulator + independent metric evaluator for one workpiece."""

    def __init__(
        self,
        vertices_mm: Sequence[Sequence[float]],
        triangles: Sequence[Sequence[int]],
        *,
        config: MetrologyConfig = MetrologyConfig(),
        n_probes: int = 4000,
        n_reference: int = 6000,
        seed: int = 20261231,
    ) -> None:
        import open3d as o3d

        self.cfg = config
        self.o3d = o3d
        v = np.asarray(vertices_mm, dtype=np.float64).reshape(-1, 3)
        t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
        self.vertices = v
        self.triangles = t
        lo, hi = v.min(0), v.max(0)
        self.rho_center = 0.5 * (lo + hi)
        self.rho_halfspan = np.maximum(0.5 * (hi - lo), 1.0)
        mesh = o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(t.astype(np.int32))
        )
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(mesh)
        self.scene_mesh = mesh

        # Reference probe set (independent ground-truth sampling, seed offset).
        ref_pts, ref_n, ref_areas, ref_curv = self._sample_surface(n_reference, seed + 991)
        self.ref_points = ref_pts
        self.ref_normals = ref_n
        self.ref_areas = ref_areas / max(float(ref_areas.sum()), 1e-12)
        # Local normal-variation curvature proxy on reference probes (kNN mean
        # normal angle).  Unlike vertex-vs-face normal difference, this does not
        # collapse to exact zeros on tessellated flats; we still select by rank
        # (top feature_percentile share) so feature_mask is a strict subset.
        from scipy.spatial import cKDTree

        _d, knn = cKDTree(ref_pts).query(ref_pts, k=min(11, len(ref_pts)))
        knn = np.asarray(knn)
        if knn.ndim == 1:
            knn = knn[:, None]
        nb = knn[:, 1:] if knn.shape[1] > 1 else knn
        dots = np.clip(np.einsum("nk,ik->n" if False else "nki,ni->nk", ref_n[nb], ref_n), -1.0, 1.0)
        disp = np.arccos(dots).mean(axis=1)
        self.ref_curvature = disp
        n_feat = max(1, int(round(len(disp) * (100.0 - self.cfg.feature_percentile) / 100.0)))
        order = np.argsort(-disp, kind="stable")[:n_feat]
        self.feature_mask = np.zeros(len(disp), dtype=bool)
        self.feature_mask[order] = True

        # Planner probe set (a separate sample; planners may use its statistics).
        p, n, a, _c = self._sample_surface(n_probes, seed)
        self.planner_points = p
        self.planner_normals = n
        self.planner_areas = a / max(float(a.sum()), 1e-12)
        # Distance from each reference probe to its nearest planner probe: not
        # used in metrics, kept for diagnostics.

        # Reference points' KD-tree is built per fused cloud in evaluation.
        self._dropout = None

    # ------------------------------------------------------------------
    def _import_dropout(self):
        if self._dropout is None:
            from sim import measurement_quality

            if self.cfg.dropout_weights is not None:
                self._dropout = measurement_quality.DropoutModel(np.asarray(self.cfg.dropout_weights, dtype=float))
            else:
                self._dropout = measurement_quality.default_model()
        return self._dropout

    def _face_geometry(self):
        v, t = self.vertices, self.triangles
        a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        cross = np.cross(b - a, c - a)
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        normals = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)
        return a, b, c, areas, normals

    def _sample_surface(self, count: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        v, t = self.vertices, self.triangles
        a, b, c, areas, fnormals = self._face_geometry()
        total = float(areas.sum())
        rng = np.random.default_rng(int(seed))
        # Area-weighted vertex normals for interpolated probe normals.
        fn_cross = np.cross(b - a, c - a)
        vn = np.zeros_like(v)
        for k in range(3):
            np.add.at(vn, t[:, k], fn_cross)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)

        count = int(count)
        pick = rng.choice(len(t), size=count, p=areas / total)
        r1 = np.sqrt(rng.random(count))
        r2 = rng.random(count)
        w0, w1, w2 = 1.0 - r1, r1 * (1.0 - r2), r1 * r2
        tri = t[pick]
        pts = w0[:, None] * a[pick] + w1[:, None] * b[pick] + w2[:, None] * c[pick]
        # Interpolated normals (average for sampling consistency), then measure
        # curvature from neighbour normals of interpolated vertex normals.
        norms = w0[:, None] * vn[tri[:, 0]] + w1[:, None] * vn[tri[:, 1]] + w2[:, None] * vn[tri[:, 2]]
        norms /= np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1e-12)
        # Curvature proxy: angle between interpolated vertex normal and face normal.
        cosang = np.einsum("ij,ij->i", norms, fnormals[pick])
        curv = np.arccos(np.clip(cosang, -1.0, 1.0))
        areas_per = np.full(count, total / count, dtype=float)
        return pts, norms, areas_per, curv

    # ------------------------------------------------------------------
    def camera_frame(self, axis: Sequence[float]) -> np.ndarray:
        a = np.asarray(axis, dtype=float).reshape(3)
        a = a / max(float(np.linalg.norm(a)), 1e-12)
        up = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
        x_cam = np.cross(up, a)
        x_cam /= max(float(np.linalg.norm(x_cam)), 1e-12)
        y_cam = np.cross(a, x_cam)
        return np.column_stack([x_cam, y_cam, a])  # columns: x_cam, y_cam, z_cam(=a)

    def local_reflectance(self, points_mm: np.ndarray) -> np.ndarray:
        """Surface reflectance field at probe positions.

        ``uniform``: constant prior ``cfg.reflectance`` (nominal sensor model).
        ``spatial``: smooth spatial variation plus a dark low-reflectance patch
        (in [0.20, 0.98]) unknown to the planner's predictive model.
        """
        if self.cfg.rho_mode == "uniform":
            return np.full(len(points_mm), float(self.cfg.reflectance), dtype=float)
        u = (np.asarray(points_mm, dtype=float) - self.rho_center[None, :]) / self.rho_halfspan[None, :]
        nx, ny = u[:, 0], u[:, 1]
        cfg = self.cfg
        rho = cfg.rho_base + cfg.rho_amp * np.sin(3.1 * nx) * np.cos(3.1 * ny) - cfg.rho_dark_amp * np.exp(
            -((nx - 0.15) ** 2 + (ny + 0.10) ** 2) / 0.18
        )
        return np.clip(rho, cfg.rho_clip_min, cfg.rho_clip_max)

    def probe_observation(
        self,
        eye: Sequence[float],
        axis: Sequence[float],
        points: np.ndarray,
        normals: np.ndarray,
        *,
        reflectance_override: Optional[float] = None,
        R_cam: Optional[np.ndarray] = None,
        rho_field_override: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Deterministic geometric measurability and survival probability.

        Shared by the planner (on its own probe set) and by the metrology
        evaluator (on the held-out reference set), so that geometric rules
        are identical everywhere.  Returns masks/arrays for all probes.
        """
        o3d = self.o3d
        cfg = self.cfg
        eye = np.asarray(eye, dtype=float).reshape(3)
        P = np.asarray(points, dtype=float)
        N = np.asarray(normals, dtype=float)
        R_use = self.camera_frame(axis) if R_cam is None else np.asarray(R_cam, dtype=float).reshape(3, 3)
        rel = P - eye[None, :]
        dist = np.linalg.norm(rel, axis=1)
        u = rel / np.maximum(dist, 1e-9)[:, None]
        local = rel @ R_use
        zc = np.maximum(local[:, 2], 1e-6)
        horiz = np.abs(np.degrees(np.arctan2(local[:, 0], zc)))
        vert = np.abs(np.degrees(np.arctan2(local[:, 1], zc)))
        eta = np.einsum("ij,ij->i", N, -u)
        incidence_deg = np.degrees(np.arccos(np.clip(eta, -1.0, 1.0)))
        in_cone = (
            (horiz <= cfg.fov_w_deg * 0.5)
            & (vert <= cfg.fov_h_deg * 0.5)
            & (dist >= cfg.dof_min_mm)
            & (dist <= cfg.dof_max_mm)
            & (incidence_deg <= cfg.max_incidence_deg)
        )
        # Solid support plane at table_z_mm: the camera cannot look through the
        # table (a camera below table_z_mm is itself non-physical and its rays
        # crossing the plane are blocked).
        if cfg.table_z_mm is not None:
            if eye[2] <= cfg.table_z_mm + 1e-6:
                in_cone[:] = False
            else:
                in_cone &= P[:, 2] >= cfg.table_z_mm - 1e-3
        cand = np.flatnonzero(in_cone)
        geom = np.zeros(len(P), dtype=bool)
        if len(cand):
            origins = np.repeat(eye[None, :], len(cand), axis=0).astype(np.float32)
            directions = u[cand].astype(np.float32)
            rays = np.concatenate([origins, directions], axis=1)
            t_hit = self.scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
            target_t = dist[cand].astype(np.float32)
            geom[cand[t_hit >= (target_t - float(cfg.occlusion_tol_mm))]] = True
        p_surv = np.zeros(len(P), dtype=float)
        if rho_field_override is not None:
            rho_l = np.asarray(rho_field_override, dtype=float).reshape(len(P))
        else:
            rho_l = np.full(len(P), float(reflectance_override), dtype=float) if reflectance_override is not None else self.local_reflectance(P)
        gidx = np.flatnonzero(geom)
        if len(gidx):
            intensity = np.clip(
                rho_l[gidx] * np.maximum(eta[gidx], 0.02)
                * (cfg.working_distance_mm / np.maximum(dist[gidx], 1.0)) ** 2,
                0.0, 1.0,
            )
            p_surv[gidx] = np.asarray(
                self._import_dropout().probability(dist[gidx], incidence_deg[gidx], intensity),
                dtype=float,
            )
        return {
            "geom": geom,
            "p_survive": p_surv,
            "rho_local": rho_l,
            "incidence_deg": incidence_deg,
            "distance_mm": dist,
            "expected_sigma_mm": cfg.base_sigma_mm * ((dist / cfg.working_distance_mm) ** 2) / np.maximum((np.cos(np.radians(incidence_deg))) ** 2, 1e-4) * (cfg.reflectance / np.maximum(rho_l, 0.05)),
            "expected_bias_mm": cfg.bias0_mm * (1.0 / np.maximum(np.cos(np.radians(incidence_deg)), 0.05) - 1.0) * ((dist / cfg.working_distance_mm) ** 2) * (cfg.reflectance / np.maximum(rho_l, 0.05)),
        }

    def evaluate_views(
        self,
        positions_mm: Sequence[Sequence[float]],
        axes: Sequence[Sequence[float]],
        *,
        seed: int = 0,
        compute_metrics: bool = True,
        rotations: Optional[Sequence[np.ndarray]] = None,
        return_details: bool = False,
    ) -> Dict[str, Any]:
        """Simulate scans from ``len(positions_mm)`` views and compute metrics.

        ``axes`` are optical axes (unit vectors pointing from camera into the
        scene).  Every view uses the same deterministic draw sequence, so two
        methods producing identical views get identical simulated clouds.
        """
        o3d = self.o3d
        cfg = self.cfg
        n_ref = len(self.ref_points)
        P = self.ref_points
        N = self.ref_normals
        positions = np.asarray(positions_mm, dtype=float).reshape(-1, 3)
        axes_arr = np.asarray(axes, dtype=float).reshape(-1, 3)
        geometric = np.zeros(n_ref, dtype=bool)
        surviving = np.zeros(n_ref, dtype=bool)
        obs_sum = np.zeros((n_ref, 3), dtype=float)
        obs_wsum = np.zeros((n_ref, 3), dtype=float)
        obs_w = np.zeros(n_ref, dtype=float)
        obs_count = np.zeros(n_ref, dtype=float)
        per_view_stats: List[Dict[str, Any]] = []

        for vi in range(len(positions)):
            eye = positions[vi]
            Rv = None if rotations is None else np.asarray(rotations[vi], dtype=float)
            obs = self.probe_observation(eye, axes_arr[vi], P, N, R_cam=Rv)
            geom = obs["geom"]
            rng = np.random.default_rng(
                (int(seed) * 1000003 + (vi + 1) * 7919 + 17) & 0xFFFFFFFF
            )
            draws = rng.random(n_ref)
            surv = geom & (draws < obs["p_survive"])
            surviving |= surv
            geometric |= geom
            sidx = np.flatnonzero(surv)
            if len(sidx):
                measured = P[sidx] + N[sidx] * 0.0  # base positions
                # Recompute normal-direction displacement with exact per-probe
                # distance/angle features (identical formula to docstring).
                dist_s = obs["distance_mm"][sidx]
                inc_s = obs["incidence_deg"][sidx]
                eta_s = np.maximum(np.cos(np.radians(inc_s)), 0.05)
                sigma = obs["expected_sigma_mm"][sidx]
                bias = obs["expected_bias_mm"][sidx]
                noise = rng.normal(0.0, 1.0, size=len(sidx)) * sigma
                measured = P[sidx] + N[sidx] * (bias + noise)[:, None]
                obs_sum[sidx] += measured
                # GUM inverse-variance weights: oblique/far observations carry
                # larger variance sigma^2 and are down-weighted in multi-view fusion.
                w_iv = 1.0 / np.maximum(sigma, 1e-4) ** 2
                obs_wsum[sidx] += measured * w_iv[:, None]
                obs_w[sidx] += w_iv
                obs_count[sidx] += 1.0
            per_view_stats.append({
                "view": vi,
                "geometric_probes": int(np.count_nonzero(geom)),
                "surviving_probes": int(np.count_nonzero(surv)),
            })

        result: Dict[str, Any] = {"per_view": per_view_stats, "view_count": int(len(positions))}
        if not compute_metrics:
            return result

        areas = self.ref_areas
        cov = float(np.sum(areas[geometric]))
        eff = float(np.sum(areas[surviving]))
        feat_eff = float(np.sum(areas[surviving & self.feature_mask]) / max(np.sum(areas[self.feature_mask]), 1e-12))

        fused_mask = obs_count > 0
        fused_pts = obs_wsum[fused_mask] / np.maximum(obs_w[fused_mask, None], 1e-12)
        probe_err = np.full(n_ref, np.nan, dtype=float)
        if len(fused_pts):
            ans = self.scene.compute_closest_points(o3d.core.Tensor(fused_pts.astype(np.float32)))
            err_vec = fused_pts - ans["points"].numpy().astype(float)
            dists = np.linalg.norm(err_vec, axis=1)
            probe_err[fused_mask] = dists
            rmse = float(np.sqrt(np.mean(dists ** 2)))
            mae = float(np.mean(dists))
            p95 = float(np.percentile(dists, 95.0))
        else:
            rmse, mae, p95, fused_pts = float("nan"), float("nan"), float("nan"), np.zeros((0, 3))

        feat_fused = fused_mask & self.feature_mask
        feature_rmse = float(np.sqrt(np.mean(probe_err[feat_fused] ** 2))) if np.any(feat_fused) else float("nan")
        u_c = 1.0 / np.sqrt(np.maximum(obs_w[fused_mask], 1e-12))
        gum_std_unc = float(np.sum(areas[fused_mask] * u_c) / max(np.sum(areas[fused_mask]), 1e-30)) if len(u_c) else float("nan")

        counts_cov = obs_count[obs_count > 0]
        cv = float(np.std(counts_cov) / max(np.mean(counts_cov), 1e-12)) if len(counts_cov) > 1 else 1.0

        completeness = float("nan")
        if len(fused_pts):
            from scipy.spatial import cKDTree

            dmin, _ = cKDTree(fused_pts).query(self.ref_points, k=1)
            completeness = float(np.mean(dmin))

        result.update({
            "coverage": cov,
            "effective_coverage": eff,
            "feature_effective_coverage": feat_eff,
            "accuracy_rmse_mm": rmse,
            "accuracy_mae_mm": mae,
            "p95_error_mm": p95,
            "completeness_nn_mm": completeness,
            "density_uniformity": 1.0 - cv,
            "observed_probe_fraction": float(eff),
            "feature_rmse_mm": feature_rmse,
            "gum_std_unc_mm": gum_std_unc,
        })
        if return_details:
            result["probe_err_mm"] = probe_err
            result["fused_mask"] = fused_mask
            result["surviving_mask"] = surviving
        return result

    def evaluate_prefix_curve(
        self,
        positions_mm: Sequence[Sequence[float]],
        axes: Sequence[Sequence[float]],
        *,
        seed: int = 0,
        rotations: Optional[Sequence[np.ndarray]] = None,
    ) -> Dict[str, List[float]]:
        """Exact prefix metrics for k = 1..len(positions) in a single O(K) pass.

        Uses the identical per-view random draw streams as ``evaluate_views``
        (so prefix ``k = len(positions)`` reproduces ``evaluate_views`` exactly).
        """
        import open3d as o3d

        cfg = self.cfg
        n_ref = len(self.ref_points)
        P, N = self.ref_points, self.ref_normals
        pos = np.asarray(positions_mm, dtype=float).reshape(-1, 3)
        ax = np.asarray(axes, dtype=float).reshape(-1, 3)
        surviving = np.zeros(n_ref, dtype=bool)
        obs_wsum = np.zeros((n_ref, 3), dtype=float)
        obs_w = np.zeros(n_ref, dtype=float)
        out: Dict[str, List[float]] = {
            "k": [], "coverage": [], "effective_coverage": [],
            "feature_effective_coverage": [], "accuracy_rmse_mm": [],
            "feature_rmse_mm": [], "gum_std_unc_mm": [],
        }
        geom = np.zeros(n_ref, dtype=bool)
        for vi in range(len(pos)):
            Rv = None if rotations is None else np.asarray(rotations[vi], dtype=float)
            obs = self.probe_observation(pos[vi], ax[vi], P, N, R_cam=Rv)
            rng = np.random.default_rng((int(seed) * 1000003 + (vi + 1) * 7919 + 17) & 0xFFFFFFFF)
            draws = rng.random(n_ref)
            surv = obs["geom"] & (draws < obs["p_survive"])
            surviving |= surv
            geom |= obs["geom"]
            sidx = np.flatnonzero(surv)
            if len(sidx):
                sigma = obs["expected_sigma_mm"][sidx]
                bias = obs["expected_bias_mm"][sidx]
                noise = rng.normal(0.0, 1.0, size=len(sidx)) * sigma
                measured = P[sidx] + N[sidx] * (bias + noise)[:, None]
                w_iv = 1.0 / np.maximum(sigma, 1e-4) ** 2
                obs_wsum[sidx] += measured * w_iv[:, None]
                obs_w[sidx] += w_iv
            k = vi + 1
            out["k"].append(k)
            out["coverage"].append(float(np.sum(self.ref_areas[geom])))
            out["effective_coverage"].append(float(np.sum(self.ref_areas[surviving])))
            out["feature_effective_coverage"].append(
                float(np.sum(self.ref_areas[surviving & self.feature_mask]) / max(np.sum(self.ref_areas[self.feature_mask]), 1e-12))
            )
            fmask = obs_w > 0
            if np.any(fmask):
                fpts = obs_wsum[fmask] / obs_w[fmask, None]
                ans = self.scene.compute_closest_points(o3d.core.Tensor(fpts.astype(np.float32)))
                d = np.linalg.norm(fpts - ans["points"].numpy().astype(float), axis=1)
                out["accuracy_rmse_mm"].append(float(np.sqrt(np.mean(d ** 2))))
                uc = 1.0 / np.sqrt(np.maximum(obs_w[fmask], 1e-12))
                out["gum_std_unc_mm"].append(float(np.sum(self.ref_areas[fmask] * uc) / max(np.sum(self.ref_areas[fmask]), 1e-30)))
            else:
                out["accuracy_rmse_mm"].append(float("nan"))
                out["gum_std_unc_mm"].append(float("nan"))
            ff = fmask & self.feature_mask
            if np.any(ff):
                fpts_f = obs_wsum[ff] / obs_w[ff, None]
                ans_f = self.scene.compute_closest_points(o3d.core.Tensor(fpts_f.astype(np.float32)))
                df = np.linalg.norm(fpts_f - ans_f["points"].numpy().astype(float), axis=1)
                out["feature_rmse_mm"].append(float(np.sqrt(np.mean(df ** 2))))
            else:
                out["feature_rmse_mm"].append(float("nan"))
        return out

    def describe_reference(self) -> Dict[str, Any]:
        return {
            "reference_probes": int(len(self.ref_points)),
            "feature_probe_fraction": float(np.mean(self.feature_mask)),
            "total_area_mm2": float(self._face_geometry()[3].sum()),
        }
