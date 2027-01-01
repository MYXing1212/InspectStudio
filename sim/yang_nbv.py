# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Degeneracy-aware view selection faithful to Yang, Gai & Da (IEEE TVCG 2026).

Implements Eqs. (20)-(34) of *Visibility-Constrained Model-Based Point Cloud
Registration With Degeneracy-Aware View Planning for Robotic Manipulation*
(IEEE TVCG 32(12):10642-10656, 2026, doi:10.1109/TVCG.2026.3741083) as a
**degeneracy detector and NBV criterion** on a precomputed executable viewpoint
pool.

Scope of comparison (declared):
* Only the degeneracy trigger and NBV scoring module of Yang et al. are reused;
  their correspondence/registration front-end (pGW region screening, directed
  3-clique hypotheses, visibility-constrained refinement) is not part of a
  viewpoint-planning comparison.
* All equations are re-derived and implemented from the paper equations by this
  project (Apache-2.0).  Zero source code was copied from the authors' repository
  (https://github.com/dancelycs/VCMB-PCR).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np

__all__ = [
    "YangNbvParams",
    "information_matrix_point_to_point",
    "degeneracy_scores",
    "update_observed_state",
    "select_next_view_yang",
]


@dataclass(frozen=True)
class YangNbvParams:
    # Paper Section IV-A.5 parameter values.
    gamma_obs: float = 0.002
    gamma_ov: float = 0.45
    gamma_n: float = 0.02
    kappa: float = 2.0
    d_max_mm: float = 1500.0
    theta_max_rad: float = math.pi / 2.0
    beta_r: float = 0.7
    eta_new: float = 0.35
    eta_obs: float = 0.45
    eta_cost: float = 0.20
    eps: float = 1e-12
    min_novel_gain: float = 1e-6


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=float)


def _point_jacobians(points_centered: np.ndarray, diam: float) -> np.ndarray:
    """Stacked (N,3,6) point-to-point Jacobians ``J_i = [-[z_i]_x / L, I_3]``.

    ``z_i`` are positions relative to the object centroid divided by object
    diameter ``L`` (Section III-C.1: rotational coordinates normalised by the
    object diameter).
    """
    n = len(points_centered)
    J = np.zeros((n, 3, 6), dtype=float)
    z = points_centered / float(diam)
    for i in range(n):
        J[i, :, :3] = -_skew(z[i])
        J[i, :, 3:] = np.eye(3)
    return J


def information_matrix_point_to_point(
    points_mm: np.ndarray,
    weights: np.ndarray,
    center_mm: np.ndarray,
    diam_mm: float,
) -> np.ndarray:
    """``H = sum_i w_i J_i^T J_i`` (6x6 Gauss-Newton information matrix, Eq. 20)."""
    pts = np.asarray(points_mm, dtype=float).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros((6, 6), dtype=float)
    w = np.asarray(weights, dtype=float).reshape(-1)
    J = _point_jacobians(pts - np.asarray(center_mm, dtype=float)[None, :], float(diam_mm))
    return np.einsum("i,ijk,ijl->kl", w, J, J)


def predicted_info_increment(
    probe_pts: np.ndarray,
    probe_nrm: np.ndarray,
    novel_mask: np.ndarray,
    eye_mm: np.ndarray,
    center_mm: np.ndarray,
    diam_mm: float,
    kappa: float,
) -> np.ndarray:
    """Predicted information increment ``Delta H(V)`` (Eqs. 27-28)."""
    sel = np.flatnonzero(novel_mask)
    if len(sel) == 0:
        return np.zeros((6, 6), dtype=float)
    p = probe_pts[sel]
    n = probe_nrm[sel]
    diff = eye_mm[None, :] - p
    r_mm = np.maximum(np.linalg.norm(diff, axis=1), 1e-9)
    v = diff / r_mm[:, None]
    eta = np.maximum(0.0, np.einsum("ij,ij->i", n, v))
    r_norm = r_mm / float(diam_mm)
    omega = (eta ** float(kappa)) / (r_norm ** 2 + 1e-12)
    J = _point_jacobians(p - center_mm[None, :], diam_mm)
    return np.einsum("i,ijk,ijl->kl", omega, J, J)


def _minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    span = float(x.max() - x.min())
    if span <= 1e-12:
        return np.zeros_like(x)
    return (x - x.min()) / span


def degeneracy_scores(
    h_mat: np.ndarray,
    probe_normals_obs: np.ndarray,
    probe_weights_obs: np.ndarray,
    rho_ov: float,
    *,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Yang's three reliability scores (Eqs. 21, 23, and overlap Eq. 22).

    ``rho_ov`` is the discrete effective-overlap ratio on visible reference
    points supported by the observed cloud (Eq. 22 with distance threshold).
    ``D_obs = lambda_min(H)/(lambda_max(H)+eps)``; ``D_n`` is the eigenvalue
    ratio of the weighted normal second-moment matrix ``M_n = sum w_i n_i n_i^T``.
    """
    ev_h = np.linalg.eigvalsh(np.asarray(h_mat, dtype=float))
    d_obs = float(ev_h[0] / (ev_h[-1] + eps)) if len(ev_h) else 0.0
    N = np.asarray(probe_normals_obs, dtype=float).reshape(-1, 3)
    if len(N) == 0:
        d_n = 0.0
    else:
        w = np.asarray(probe_weights_obs, dtype=float).reshape(-1)
        wsum = max(float(w.sum()), eps)
        mn = (N * (w / wsum)[:, None]).T @ N
        ev_n = np.linalg.eigvalsh(mn)
        d_n = float(ev_n[0] / (ev_n[-1] + eps))
    return {"D_obs": d_obs, "rho_ov": float(rho_ov), "D_n": d_n}


def update_observed_state(
    u_mask: np.ndarray,
    cand_geom_vis: np.ndarray,
    cand_surv_mask: np.ndarray,
) -> np.ndarray:
    """Eq. (34): ``u_i <- u_i OR (vi(V+) AND supported by newly acquired cloud)``.

    ``cand_geom_vis`` is ``vi(V+)`` on the reference probe set and
    ``cand_surv_mask`` is the simulated acquired cloud support.
    """
    return np.asarray(u_mask, dtype=bool) | (np.asarray(cand_geom_vis, dtype=bool) & np.asarray(cand_surv_mask, dtype=bool))


def select_next_view_yang(
    candidate_positions_mm: np.ndarray,
    candidate_rotations: Sequence[np.ndarray],
    vis_matrix: np.ndarray,
    u_observed: np.ndarray,
    probe_pts: np.ndarray,
    probe_normals: np.ndarray,
    center_mm: np.ndarray,
    diam_mm: float,
    h_current: np.ndarray,
    last_index: Optional[int],
    params: YangNbvParams = YangNbvParams(),
    allowed_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Select next view index maximising Yang's Eq. (33).

    Returns dict with ``index``, gains and normalised scores for auditing.
    """
    pos = np.asarray(candidate_positions_mm, dtype=float)
    K = len(pos)
    vis = np.asarray(vis_matrix, dtype=bool)
    u = np.asarray(u_observed, dtype=bool)
    novel = vis & (~u)[None, :]
    unseen_total = max(float(np.count_nonzero(~u)), 1.0)

    g_new = novel.sum(axis=1).astype(float) / (unseen_total + params.eps)  # Eq. 26

    # G_obs: lambda_min(H + Delta H) - lambda_min(H) per candidate (Eq. 29).
    lam_h0 = float(np.linalg.eigvalsh(h_current)[0])
    g_obs = np.zeros(K, dtype=float)
    for k in range(K):
    # Only novel visible points contribute to Delta H (Eq. 28 uses m_i = vi(V)(1-u_i)).
        nh = novel[k]
        if not np.any(nh):
            continue
        dh = predicted_info_increment(
            probe_pts, probe_normals, nh, pos[k], center_mm, diam_mm, params.kappa
        )
        g_obs[k] = float(np.linalg.eigvalsh(h_current + dh)[0]) - lam_h0

    # G_cost (Eqs. 30-31).
    g_cost = np.zeros(K, dtype=float)
    if last_index is None:
        g_cost[:] = 0.0
    else:
        p0 = pos[int(last_index)]
        r0 = np.asarray(candidate_rotations[int(last_index)], dtype=float)
        for k in range(K):
            dp = float(np.linalg.norm(pos[k] - p0)) / float(params.d_max_mm)
            q0t_q = r0.T @ np.asarray(candidate_rotations[k], dtype=float)
            th = math.acos(min(1.0, max(-1.0, (float(np.trace(q0t_q)) - 1.0) * 0.5)))
            g_cost[k] = dp + params.beta_r * th / params.theta_max_rad

    n_new = _minmax(g_new)
    n_obs = _minmax(g_obs)
    n_cost = _minmax(g_cost)
    score = params.eta_new * n_new + params.eta_obs * n_obs - params.eta_cost * n_cost  # Eq. 33
    valid = np.ones(K, dtype=bool) if allowed_mask is None else np.asarray(allowed_mask, dtype=bool)
    score_masked = np.where(valid, score, -1e18)
    best = int(np.argmax(score_masked))
    if not np.any(valid):
        best = -1
    return {
        "index": best,
        "g_new": float(g_new[best]) if best >= 0 else 0.0,
        "g_obs": float(g_obs[best]) if best >= 0 else 0.0,
        "g_cost": float(g_cost[best]) if best >= 0 else 0.0,
        "score": float(score[best]) if best >= 0 else 0.0,
        "novel_count": int(novel[best].sum()) if best >= 0 else 0,
    }
