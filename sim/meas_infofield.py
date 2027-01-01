# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measurement-aware differentiable information field (MIF).

Extends InfoField3D (:mod:`sim.infofield3d`, arXiv:2611.29230, MIT) from a
*task-relevance* field to a *measurement-quality* field for structured-light
scanning, without touching the upstream module.

For each local unit ``u`` (centre ``c_u``, outward unit normal ``n_u``,
reflectance prior ``rho_u``) the field is

    J(x, a) = (1 / scale) * sum_u T_u(x) * phi_pos( r_u(d) * q_u(x, a) ),

where ``T_u(x)`` is InfoField3D's Beer-Lambert transmittance along the ray
from the camera position ``x`` to unit ``u`` (Gaussian line integrals, own
unit excluded), ``r_u(d)`` is the spherical-harmonic directional response of
the unit (``d`` the unit vector from unit ``u`` to ``x``) and ``q_u`` is the
smooth measurement-quality response

    q_u = rho_u * s_inc(eta_u) * s_near(r_u) * s_far(r_u) * s_fov(chi_u),

    eta_u = n_u . d_u          (incidence cosine; negative = back face)
    r_u   = |x - c_u|          (standoff distance in mm)
    chi_u = -a . d_u           (cosine of angle to the optical axis ``a``)

with logistic sigmoids.  ``mode="task_only"`` sets ``q_u = 1`` identically,
recovering InfoField3D's original objective exactly (used as an ablation and
as a regression anchor for the analytic derivatives).

Both the spatial gradient ``dJ/dx`` (mm^-1, field computed in mm units unless
scaled) and the optical-axis gradient ``dJ/da`` are analytic.  Units are
millimetres throughout this module (``infofield3d.build_scene`` is called with
mm coordinates); callers using metres should scale accordingly.

Pure NumPy/SciPy, deterministic, no new dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from sim import infofield3d

__all__ = [
    "MeasFieldParams",
    "MeasField",
    "build_meas_scene",
    "condition_meas_field",
    "value_and_gradient",
    "field_scores",
]


@dataclass(frozen=True)
class MeasFieldParams:
    """Smooth measurement-quality response parameters.

    ``k_inc``, ``k_dof``, ``k_fov`` are logistic steepness values chosen so the
    transition band around a physical threshold spans a few degrees / a few
    centimetres instead of being a discontinuous step (keeps the field smooth
    for local gradient optimisation).
    """

    mode: str = "measurement"           # "measurement" | "task_only"
    max_incidence_deg: float = 45.0
    dof_min_mm: float = 350.0
    dof_max_mm: float = 650.0
    fov_w_deg: float = 38.26
    fov_h_deg: float = 21.94
    k_inc: float = 18.0
    k_dof: float = 0.05                 # per mm
    k_fov: float = 150.0                # per cosine unit (circular profile)
    fov_profile: str = "circle"         # "circle" (inscribed cone) | "rect" (exact tangent half-angles)
    k_fov_ang: float = 90.0             # per radian (rectangular profile)
    reflectance: float = 0.85
    tau0: float = 3.0
    tau_power: float = 4.0

    @property
    def incidence_cos(self) -> float:
        return math.cos(math.radians(self.max_incidence_deg))

    @property
    def fov_cos(self) -> float:
        # Inscribed circular FOV of a rectangular field.
        half = 0.5 * min(float(self.fov_w_deg), float(self.fov_h_deg))
        return math.cos(math.radians(half))


@dataclass
class MeasField:
    """Task-conditioned measurement field (single channel)."""

    field: Any                          # infofield3d.Field (units in caller units)
    normals: np.ndarray                 # (U, 3) unit normals per unit
    reflectance: np.ndarray             # (U,) reflectance prior per unit
    params: MeasFieldParams
    length_scale: float = 1.0           # multiply positions in / field units: J uses mm internally
    scale_value: float = 1.0
    basis_up: Tuple[float, float, float] = (0.0, 0.0, 1.0)  # reference up for rectangular camera x_cam


def build_meas_scene(
    points_mm: np.ndarray,
    normals: np.ndarray,
    areas_mm2: np.ndarray,
    *,
    max_units: int = 160,
    min_units_per_geometry: int = 4,
    degree: int = 4,
    sigma_mm: float = 4.0,
    opacity: float = 3.0,
) -> Tuple[Any, np.ndarray]:
    """Fit InfoField3D local units on millimetre surface samples.

    Returns ``(scene, unit_normals)`` where ``unit_normals[u]`` is the
    area-weighted unit normal of unit ``u``.  ``geometry_ids`` is left at the
    default single group (the caller samples a single rigid workpiece).
    """
    scene = infofield3d.build_scene(
        np.asarray(points_mm, dtype=float),
        np.asarray(normals, dtype=float),
        np.asarray(areas_mm2, dtype=float),
        max_units=int(max_units),
        min_units_per_geometry=int(min_units_per_geometry),
        degree=int(degree),
        sigma=float(sigma_mm) / 1000.0 * 1000.0,  # sigma expressed in scene units (mm)
        opacity=float(opacity),
    )
    unit_normals = np.zeros((len(scene.centers), 3), dtype=float)
    normals = np.asarray(normals, dtype=float)
    for index, group in enumerate(scene.groups):
        vec = (normals[group] * areas_mm2[group][:, None]).sum(axis=0)
        norm = float(np.linalg.norm(vec))
        unit_normals[index] = vec / norm if norm > 1e-12 else normals[group[0]]
    return scene, unit_normals


def condition_meas_field(
    scene: Any,
    unit_normals: np.ndarray,
    relevance: np.ndarray,
    params: MeasFieldParams = MeasFieldParams(),
    *,
    unit_reflectance: Optional[np.ndarray] = None,
    basis_up: Tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> MeasField:
    """Bind per-point relevance to a measurement field (single task channel)."""
    base = scene.condition(np.asarray(relevance, dtype=float).reshape(-1))
    rho = (
        np.asarray(unit_reflectance, dtype=float).reshape(-1).copy()
        if unit_reflectance is not None
        else np.full(len(unit_normals), float(params.reflectance), dtype=float)
    )
    rho = np.clip(rho, 0.02, 1.0)
    scale = float(np.asarray(base.scales, dtype=float).reshape(-1)[0])
    return MeasField(base, unit_normals, rho, params, 1.0, max(scale, 1e-12), tuple(float(v) for v in basis_up))


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=float)


def _rect_camera_basis(a: np.ndarray, up: np.ndarray):
    """Right-handed camera basis ``(x_cam, y_cam, J_x, J_y)`` for optical axis ``a``.

    ``x_cam = normalize(up x a)``, ``y_cam = a x x_cam`` (columns ``[x_cam, y_cam, a]``
    match ``ScanMetrology.camera_frame``).  ``J_x = dx_cam/da`` and ``J_y = dy_cam/da``
    are exact 3x3 Jacobians at unit vector ``a``.
    """
    c = np.cross(up, a)
    L = max(float(np.linalg.norm(c)), 1e-12)
    x_cam = c / L
    y_cam = np.cross(a, x_cam)
    J_c = _skew(up)
    J_x = (np.eye(3) - np.outer(x_cam, x_cam)) @ (J_c / L)
    # dy_cam/da_k = e_k x x_cam + a x (dx_cam/da_k)
    J_y = -_skew(x_cam) + np.column_stack([np.cross(a, J_x[:, k]) for k in range(3)])
    return x_cam, y_cam, J_x, J_y


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def _positive(u: np.ndarray, eps: float) -> Tuple[np.ndarray, np.ndarray]:
    """InfoField3D smooth positive projection and its derivative."""
    eps2 = eps * eps
    root = np.sqrt(u * u + eps2)
    denom = np.clip(root - u, 1e-300, None)
    positive = np.where(u >= 0.0, 0.5 * (u + root), 0.5 * eps2 / denom)
    dp = positive / root
    return positive, dp


def _occlusion(x: np.ndarray, F: Any, tau0: float, p: float):
    """Transmittance and the ray-integral partials used by InfoField3D."""
    delta = x - F.sources
    length = np.sqrt(np.maximum((delta * delta).sum(-1), 1e-24))
    d = delta / length[:, None]
    precision_flat = F.precision.reshape(-1, 3).T
    qd = (d @ precision_flat).reshape(len(d), -1, 3)
    a = np.einsum("si,sui->su", d, qd)
    b = np.einsum("si,sui->su", d, F.qr)
    integral, da, db, last = infofield3d.segment_partials(
        a, b, F.quadratic, length[:, None], F.amplitudes[None, :], np
    )
    tau = (F.keep * integral).sum(-1)
    qsym = (d @ F.sym.T).reshape(len(d), -1, 3)
    gd = np.einsum("su,sui->si", F.keep * da, qsym)
    gd += np.einsum("su,sui->si", F.keep * db, F.qr)
    end_density = (F.keep * last).sum(-1)
    u = 1.0 + (tau / tau0) ** p
    attenuation = u ** (-1.0 / p)
    trans = np.exp(-tau * attenuation)
    return trans, d, length, gd, end_density, attenuation / u


def _value_and_gradient_mm(
    x: np.ndarray,
    axis: np.ndarray,
    mf: MeasField,
    *,
    with_grad: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray]:
    F = mf.field
    params = mf.params
    x = np.asarray(x, dtype=float).reshape(3)
    a = np.asarray(axis, dtype=float).reshape(3)
    a_norm = float(np.linalg.norm(a))
    a = a / a_norm if a_norm > 1e-12 else np.array([0.0, 0.0, -1.0])

    trans, d, length, gd, end_density, att_over_u = _occlusion(
        x, F, params.tau0, params.tau_power
    )
    mono = infofield3d.monomials(d, F.powers, F.degree, np)
    # F.response: [S, C, terms, 4] -> contract over terms, keep the 4 (value, d/dx, d/dy, d/dz).
    response = np.einsum("st,stk->sk", mono, F.response[:, 0, :, :])
    raw = response[:, 0]
    raw_d = response[:, 1:]

    normals = mf.normals
    if params.mode == "task_only":
        q = np.ones_like(raw)
        dq_dd = np.zeros_like(d)
        dq_dr = np.zeros_like(raw)
        dq_da = np.zeros((len(raw), 3), dtype=float)
    else:
        eta = (normals * d).sum(-1)
        r = length
        c_ax = -(d @ a)
        s_inc = _sigmoid(params.k_inc * (eta - params.incidence_cos))
        s_near = _sigmoid(params.k_dof * (r - params.dof_min_mm))
        s_far = _sigmoid(params.k_dof * (params.dof_max_mm - r))
        rho = mf.reflectance
        ds_inc = params.k_inc * s_inc * (1.0 - s_inc)
        ds_near = params.k_dof * s_near * (1.0 - s_near)
        ds_far = -params.k_dof * s_far * (1.0 - s_far)
        if params.fov_profile == "rect":
            up = np.asarray(mf.basis_up, dtype=float).reshape(3)
            x_cam, y_cam, J_x, J_y = _rect_camera_basis(a, up)
            zc = np.maximum(-(d @ a), 1e-6)
            ux = -(d @ x_cam) / zc
            uy = -(d @ y_cam) / zc
            ax_ang, ay_ang = np.arctan(ux), np.arctan(uy)
            half_w = math.radians(0.5 * float(params.fov_w_deg))
            half_h = math.radians(0.5 * float(params.fov_h_deg))
            eps_a = 0.01
            rx = np.sqrt(ax_ang * ax_ang + eps_a * eps_a)
            ry = np.sqrt(ay_ang * ay_ang + eps_a * eps_a)
            gx_f = _sigmoid(params.k_fov_ang * (half_w - rx))
            gy_f = _sigmoid(params.k_fov_ang * (half_h - ry))
            s_fov = gx_f * gy_f
            # Gradients w.r.t. unit view direction s = -d (before tangent projection).
            c_fac = -params.k_fov_ang * gx_f * (1.0 - gx_f) * (ax_ang / (rx * (1.0 + ux * ux))) / zc
            dx_ds = c_fac[:, None] * (x_cam[None, :] - ux[:, None] * a[None, :])
            c_fay = -params.k_fov_ang * gy_f * (1.0 - gy_f) * (ay_ang / (ry * (1.0 + uy * uy))) / zc
            dy_ds = c_fay[:, None] * (y_cam[None, :] - uy[:, None] * a[None, :])
            ds_fov_ds = gy_f[:, None] * dx_ds + gx_f[:, None] * dy_ds
            # Gradients w.r.t. optical axis a (including basis dependence on a).
            # d(ux)/da holding d fixed: dpx/da = (s @ J_x) = -d @ J_x (row vectors)
            dpx_da = -d @ J_x
            dpy_da = -d @ J_y
            dzc_da = (-d)  # zc = s.a, d(zc)/da = s = -d
            dux_da = (dpx_da - ux[:, None] * dzc_da) / zc[:, None]
            duy_da = (dpy_da - uy[:, None] * dzc_da) / zc[:, None]
            dax_da = dux_da / (1.0 + ux * ux)[:, None]
            day_da = duy_da / (1.0 + uy * uy)[:, None]
            dgx_da = (-params.k_fov_ang * gx_f * (1.0 - gx_f) * ax_ang / rx)[:, None] * dax_da
            dgy_da = (-params.k_fov_ang * gy_f * (1.0 - gy_f) * ay_ang / ry)[:, None] * day_da
            ds_fov_da = gy_f[:, None] * dgx_da + gx_f[:, None] * dgy_da
            dq_dd = (
                (rho * ds_inc * s_near * s_far * s_fov)[:, None] * normals
                - (rho * s_inc * s_near * s_far)[:, None] * ds_fov_ds
            )
            dq_da = (rho * s_inc * s_near * s_far)[:, None] * ds_fov_da
        else:
            s_fov = _sigmoid(params.k_fov * (c_ax - params.fov_cos))
            ds_fov = params.k_fov * s_fov * (1.0 - s_fov)
            dq_dd = (
                (rho * ds_inc * s_near * s_far * s_fov)[:, None] * normals
                + (rho * s_inc * s_near * s_far * ds_fov)[:, None] * (-a[None, :])
            )
            dq_da = (rho * s_inc * s_near * s_far * ds_fov)[:, None] * (-d)
        q = rho * s_inc * s_near * s_far * s_fov
        dq_dr = rho * s_inc * s_fov * (ds_near * s_far + s_near * ds_far)

    u_val = raw * q
    positive, dp_u = _positive(u_val, float(np.asarray(F.positive_eps).reshape(-1)[0]))
    positive = positive * np.asarray(F.active_channels, dtype=float)[0]
    dp_u = dp_u * np.asarray(F.active_channels, dtype=float)[0]

    inv_scale = 1.0 / mf.scale_value
    values = trans * positive * inv_scale
    score = float(values.sum())
    if not with_grad:
        return score, np.zeros(3), np.zeros(3)

    # Tangential projection of a vector field evaluated on the unit sphere d.
    def _tan(vec):
        return (vec - d * (vec * d).sum(-1)[:, None]) / length[:, None]

    # dT_s/dx from InfoField3D's closed form (verified against upstream q=1).
    dt_dx = -trans[:, None] * (_tan(gd) + d * end_density[:, None]) * att_over_u[:, None]

    # d q / d x = tangential(dq/dd)/r + dq/dr * d
    dq_dx = _tan(dq_dd) + dq_dr[:, None] * d

    # du/dx where u = raw*q.
    raw_grad_x = _tan(raw_d)
    u_grad_x = q[:, None] * raw_grad_x + raw[:, None] * dq_dx

    grad_x = inv_scale * (
        (positive[:, None] * dt_dx).sum(axis=0)
        + ((trans * dp_u)[:, None] * u_grad_x).sum(axis=0)
    )
    # Optical-axis gradient: only q depends on a.  ``a`` is normalised inside,
    # so return the tangent gradient on the unit sphere (used by sphere optim).
    grad_a_raw = inv_scale * (
        (trans * dp_u * raw)[:, None] * dq_da
    ).sum(axis=0)
    grad_a = grad_a_raw - a * float(np.dot(grad_a_raw, a))
    return score, grad_x, grad_a


def value_and_gradient(
    x: np.ndarray, axis: np.ndarray, mf: MeasField
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Return ``(J, dJ/dx, dJ/da)``; ``x`` and ``mf`` share length units (mm)."""
    score, gx, ga = _value_and_gradient_mm(x, axis, mf, with_grad=True)
    if not (math.isfinite(score) and np.all(np.isfinite(gx)) and np.all(np.isfinite(ga))):
        raise ValueError("measurement field evaluation produced non-finite values")
    return score, gx, ga


def field_scores(mf: MeasField, xyz_mm: np.ndarray, axis: Optional[np.ndarray] = None) -> np.ndarray:
    """Score-only evaluation for many positions sharing optical axis ``axis``.

    The axis defaults to pointing from each position to the weighted unit
    centre centroid (per-position look-at), matching view planning where the
    scanner aims at the part.  Vectorised per block.
    """
    points = np.asarray(xyz_mm, dtype=float).reshape(-1, 3)
    F = mf.field
    params = mf.params
    out = np.empty(len(points), dtype=float)
    precision_flat = F.precision.reshape(-1, 3).T
    eps = float(np.asarray(F.positive_eps).reshape(-1)[0])
    active = float(np.asarray(F.active_channels, dtype=float).reshape(-1)[0])
    inv_scale = 1.0 / mf.scale_value
    from scipy.special import erf

    for start in range(0, len(points), 64):
        block = points[start:start + 64]
        r_vec = block[:, None, :] - F.sources[None, :, :]       # (B, S, 3)
        length = np.linalg.norm(r_vec, axis=2, keepdims=True)
        d = r_vec / np.maximum(length, 1e-12)
        a = np.einsum("bsi,bsui->bsu", d, (d @ precision_flat).reshape(*d.shape[:2], -1, 3))
        b = np.einsum("bsi,sui->bsu", d, F.qr)
        root = np.sqrt(2 * a)
        integral = (
            np.sqrt(np.pi) * F.amplitudes
            * np.exp(-0.5 * np.maximum(F.quadratic - b * b / a, 0))
        )
        tau = (
            F.keep * integral
            * (erf((a * length + b) / root) - erf(b / root)) / root
        ).sum(-1)
        trans = np.exp(-tau / (1 + (tau / 3.0) ** 4) ** 0.25)
        mono = infofield3d.monomials(d.reshape(-1, 3), F.powers, F.degree, np)
        nb = len(block)
        mono = mono.reshape(nb, d.shape[1], -1)
        raw = np.einsum("bsk,sk->bs", mono, F.response[:, 0, :, 0])
        if axis is None:
            c = (F.sources * mf.reflectance[:, None]).sum(0) / max(mf.reflectance.sum(), 1e-12)
            # Use mass-weighted centre for aiming.
            c = F.sources.mean(axis=0)
            av = c[None, :] - block
        else:
            av = np.broadcast_to(np.asarray(axis, dtype=float), block.shape).copy()
        anorm = np.linalg.norm(av, axis=1, keepdims=True)
        av = av / np.maximum(anorm, 1e-12)
        if params.mode == "task_only":
            q = np.ones_like(raw)
        else:
            eta = np.einsum("bsi,si->bs", d, mf.normals)
            rr = length[..., 0]
            c_ax = -np.einsum("bi,bsi->bs", av, d)
            if params.fov_profile == "rect":
                up = np.asarray(mf.basis_up, dtype=float).reshape(3)
                cc = np.cross(up[None, :], av)
                cc = cc / np.maximum(np.linalg.norm(cc, axis=1, keepdims=True), 1e-12)
                yy = np.cross(av, cc)
                zc = np.maximum(-np.einsum("bsi,bi->bs", d, av), 1e-6)
                ux = -np.einsum("bsi,bi->bs", d, cc) / zc
                uy = -np.einsum("bsi,bi->bs", d, yy) / zc
                ax_ang, ay_ang = np.arctan(ux), np.arctan(uy)
                half_w = math.radians(0.5 * float(params.fov_w_deg))
                half_h = math.radians(0.5 * float(params.fov_h_deg))
                eps_a = 0.01
                gx_f = _sigmoid(params.k_fov_ang * (half_w - np.sqrt(ax_ang * ax_ang + eps_a * eps_a)))
                gy_f = _sigmoid(params.k_fov_ang * (half_h - np.sqrt(ay_ang * ay_ang + eps_a * eps_a)))
                s_fov_b = gx_f * gy_f
            else:
                s_fov_b = _sigmoid(params.k_fov * (c_ax - params.fov_cos))
            q = (
                mf.reflectance[None, :]
                * _sigmoid(params.k_inc * (eta - params.incidence_cos))
                * _sigmoid(params.k_dof * (rr - params.dof_min_mm))
                * _sigmoid(params.k_dof * (params.dof_max_mm - rr))
                * s_fov_b
            )
        u_val = raw * q
        root_u = np.hypot(u_val, eps)
        positive = 0.5 * (u_val + root_u) * active
        out[start:start + len(block)] = (trans * positive).sum(1) * inv_scale
    return out
