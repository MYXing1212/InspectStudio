# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from InfoField3D (https://github.com/lhfbest/InfoField3D,
# arXiv:2611.29230), Copyright (c) 2026 InfoField3D contributors, MIT License.
# The upstream license text ships in third_party/InfoField3D-LICENSE.txt.
# Local changes: package docstring, __all__ export list, and the score-only
# ``field_scores`` helper used by the interactive volume visualiser.  The
# geometry field, analytic gradient and optimizer are unchanged.
"""InfoField3D | Task-conditioned view planning on an oriented point cloud.

Lyu & Luo, "InfoField3D: Differentiable Information Field for Embodied
Task-Oriented View Planning" (arXiv:2611.29230, 2026).

A task-weighted oriented point cloud is partitioned into local units; each
unit contributes an anisotropic Gaussian occupancy and a spherical-harmonic
directional response.  Integrating the occupancy along a camera ray gives a
Beer-Lambert transmittance for occlusion; rotating the directional response
to the ray and integrating it gives the expected task information seen from a
camera position ``x``.  The resulting field ``J(x)`` is continuous and
differentiable almost everywhere, and :func:`value_and_gradient` returns its
analytic spatial gradient.  View planning is then a constrained continuous
maximisation over a workspace box minus an exclusion ball (:func:`recommend`).
"""

from dataclasses import dataclass
import math
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize, shgo
from scipy import special

__all__ = [
    "Scene",
    "Field",
    "build_scene",
    "prepare_field",
    "sh_transform",
    "sh_value_jacobian",
    "monomials",
    "segment_partials",
    "value_and_gradient",
    "field_scores",
    "recommend",
]


def _partition(points, areas, ids, limit, minimum):
    """Median PCA splits, ordered by area-weighted principal variance."""
    def spread(idx):
        p, w = points[idx], areas[idx]
        r = p - np.average(p, axis=0, weights=w)
        val, vec = np.linalg.eigh((r.T * w) @ r / w.sum())
        axis = vec[:, -1]
        if axis[np.argmax(abs(axis))] < 0:
            axis = -axis
        return val[-1], axis

    def refine(groups, budget):
        axes = [spread(idx) for idx in groups]
        while len(groups) < budget:
            candidates = [(v, -i) for i, (v, _) in enumerate(axes)
                          if len(groups[i]) >= 16 and v > 1e-20]
            if not candidates:
                break
            i = -max(candidates)[1]
            idx = groups[i]
            order = np.argsort(points[idx] @ axes[i][1], kind="stable")
            left, right = np.split(idx[order], [len(idx) // 2])
            groups[i] = left
            groups.append(right)
            axes[i] = spread(left)
            axes.append(spread(right))
        return groups

    groups = []
    for label in np.unique(ids):
        parts = refine([np.flatnonzero(ids == label)], minimum)
        if len(parts) < minimum:
            raise ValueError("Not enough distinct samples for min_units_per_geometry")
        groups.extend(parts)
    if len(groups) > limit:
        raise ValueError("Increase max_units to cover all geometry groups")
    return refine(groups, limit)


@dataclass
class Scene:
    """Geometry and angular features shared across tasks."""
    centers: np.ndarray
    precision: np.ndarray
    amplitudes: np.ndarray
    groups: list
    areas: np.ndarray
    basis: np.ndarray
    degree: int

    def condition(self, relevance):
        """Bind nonnegative per-point relevance, shape (N,) or (N, roles)."""
        weights = np.asarray(relevance, dtype=float)
        if weights.ndim == 1:
            weights = weights[:, None]
        if (weights.ndim != 2 or len(weights) != len(self.areas) or not weights.shape[1]
                or not np.isfinite(weights).all() or np.any(weights < 0)):
            raise ValueError("Expected finite, nonnegative relevance for each point")
        weighted = self.areas[:, None] * weights
        masses = np.array([weighted[g].sum(0) for g in self.groups])
        if np.any(masses.sum(0) <= 0):
            raise ValueError("Each task role needs positive total mass")
        ids = np.flatnonzero(masses.sum(1) > 0)
        coeff = np.array([self.basis[g].T @ weighted[g] for g in self.groups])
        return prepare_field(self.centers, self.precision, self.amplitudes, coeff,
                             masses, 2 * masses.sum(0), ids, self.degree, 1e-8, 1e-12)


def build_scene(points, normals, areas, geometry_ids=None, *, max_units=600,
                min_units_per_geometry=1, degree=4, sigma=0.004, opacity=3.0):
    """Fit local units and encode the normal rays on their reference spheres."""
    p, n, a = (np.asarray(v, dtype=float) for v in (points, normals, areas))
    if (p.ndim != 2 or p.shape[1] != 3 or not len(p) or n.shape != p.shape
            or a.shape != (len(p),) or np.any(a <= 0)
            or not all(np.isfinite(v).all() for v in (p, n, a))):
        raise ValueError("Expect finite points and normals (N,3), positive areas (N,)")
    lengths = np.linalg.norm(n, axis=1)
    if np.any(lengths < 1e-12):
        raise ValueError("Zero surface normal")
    n = n / lengths[:, None]
    ids = np.zeros(len(p), int) if geometry_ids is None else np.asarray(geometry_ids)
    if ids.shape != a.shape or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("geometry_ids must be an integer array of length N")
    if (not all(isinstance(i, (int, np.integer)) for i in (degree, max_units, min_units_per_geometry))
            or not 0 <= degree <= 12 or not 1 <= min_units_per_geometry <= max_units
            or not 0 < sigma < np.inf or not 0 <= opacity < np.inf):
        raise ValueError("Invalid degree, partition budget, Gaussian width or opacity")
    groups = _partition(p, a, ids, max_units, min_units_per_geometry)
    centers, covs, amplitudes = [], [], []
    mapped = np.empty_like(p)
    for g in groups:
        w = a[g]
        center = np.average(p[g], axis=0, weights=w)
        r = p[g] - center
        radius = 1.5 * max(np.linalg.norm(r, axis=1).max(), sigma)
        b = (r * n[g]).sum(1)
        t = np.sqrt(b**2 + radius**2 - (r * r).sum(1)) - b
        mapped[g] = (r + t[:, None] * n[g]) / radius
        cov = (r.T * w) @ r / w.sum() + sigma**2 * np.eye(3)
        centers.append(center)
        covs.append(cov)
        amplitudes.append(opacity * w.sum() / np.sqrt((2 * np.pi)**3 * np.linalg.det(cov)))

    # Funk–Hecke multipliers for K(t) = 2 exp(2(t - 1)).
    x, w = np.polynomial.legendre.leggauss(96)
    legendre = np.polynomial.legendre.legvander(x, degree)
    factors = 2 * np.pi * ((w * 2 * np.exp(2 * (x - 1))) @ legendre)
    powers, transform = sh_transform(degree)
    basis = np.empty((len(mapped), (degree+1)**2))
    weights = transform[:, :, 0].copy().T
    for start in range(0, len(mapped), 8192):
        chunk = slice(start, start + 8192)
        basis[chunk] = monomials(mapped[chunk], powers, degree, np) @ weights
    basis *= np.repeat(factors, 2 * np.arange(degree + 1) + 1)
    return Scene(np.array(centers), np.linalg.inv(covs), np.array(amplitudes),
                 groups, a.copy(), basis, degree)


@dataclass
class Field:
    sources: np.ndarray             # [S, 3], task-source centers
    precision: np.ndarray           # [U, 3, 3], SPD Gaussian precision
    qr: np.ndarray                  # [S, U, 3], Q_u (s_i - mu_u)
    quadratic: np.ndarray           # [S, U], (s_i - mu_u)^T Q_u (s_i - mu_u)
    amplitudes: np.ndarray          # [U], nonnegative Gaussian amplitudes
    keep: np.ndarray                # [S, U], excludes each source's own unit
    coefficients: np.ndarray        # [S, (degree+1)^2, C], frozen task SH
    positive_eps: np.ndarray        # [S, C], positive projection smoothing
    active_channels: np.ndarray     # [S, C], source task mass > 0
    scales: np.ndarray              # [C], positive frozen normalizers
    degree: int
    score_epsilon: float
    sym: np.ndarray
    powers: np.ndarray
    response: np.ndarray


def prepare_field(centers, precision, amplitudes, coefficients, task_masses,
                  scales, source_indices, degree, positive_epsilon, score_epsilon):
    """Cache query-independent terms; inputs contain task channels only."""
    centers, precision, amplitudes, coefficients, task_masses, scales = (
        np.asarray(v, dtype=np.float64) for v in
        (centers, precision, amplitudes, coefficients, task_masses, scales))
    ids = np.asarray(source_indices, dtype=int)
    sources = centers[ids]
    offsets = sources[:, None, :] - centers[None, :, :]
    qr = np.einsum('uij,suj->sui', precision, offsets)
    masses = task_masses[ids]
    eps = np.where(masses > 0, 2 * masses * positive_epsilon, positive_epsilon)
    powers, transform = sh_transform(degree)
    response = np.einsum("shc,hkj->sckj", coefficients[ids], transform)
    return Field(sources, precision, qr, np.sum(offsets * qr, axis=-1),
                 amplitudes, ids[:, None] != np.arange(len(centers))[None, :],
                 coefficients[ids], eps, masses > 0, scales, degree, score_epsilon,
                 (precision+precision.swapaxes(1,2)).reshape(-1,3), powers, response)


@lru_cache(maxsize=13)
def sh_transform(degree):
    """Expand real SH and Cartesian derivatives in monomials x^i y^j z^k."""
    from numpy.polynomial import Legendre, Polynomial
    terms = [(i,j,k) for i in range(degree+1)
             for j in range(degree+1-i) for k in range(degree+1-i-j)]
    idx = {e: n for n,e in enumerate(terms)}
    matrix = np.zeros(((degree+1)**2, len(terms), 4))
    for ell in range(degree+1):
        for m in range(ell+1):
            poly = Legendre.basis(ell).deriv(m).convert(kind=Polynomial)
            norm = math.sqrt((2*ell+1) * (2 if m else 1) / (4*math.pi)
                             * math.factorial(ell-m) / math.factorial(ell+m))
            # Even y powers give Re[(x+iy)^m], odd powers give Im[(x+iy)^m].
            for j in range(m+1):
                h = ell*(ell+1) + (-m if j%2 else m)
                scale = (-1)**(m+j//2) * math.comb(m,j) * norm
                for k,c in enumerate(poly.coef):
                    exp = [m-j,j,k]
                    matrix[h,idx[tuple(exp)],0] += scale*c
                    for axis,n in enumerate(exp):
                        if n:
                            lower = exp.copy()
                            lower[axis] -= 1
                            matrix[h,idx[tuple(lower)],axis+1] += n*scale*c
    return np.array(terms, dtype=np.int64).T.copy(), matrix


def monomials(d, powers, degree, xp):
    seq = [xp.ones_like(d)]
    for _ in range(degree):
        seq.append(seq[-1]*d)
    x,y,z = xp.stack(seq, -1).swapaxes(0,1)
    return x[:,powers[0]] * y[:,powers[1]] * z[:,powers[2]]


def sh_value_jacobian(d, degree):
    powers, transform = sh_transform(degree)
    values = np.einsum("sk,hkj->shj",monomials(d,powers,degree,np),transform)
    return values[:,:,0], values[:,:,1:]


def segment_partials(a, b, c, length, amplitude, xp=np):
    """Integral of A exp[-(a*t^2 + 2*b*t + c)/2], t in [0, length]."""
    erf, erfc = (special.erf, special.erfc) if xp is np else (xp.erf, xp.erfc)
    root = xp.sqrt(2*a)
    z0, z1 = b/root, (a*length+b)/root
    if xp is np:
        # Complementary tails avoid cancellation on same-sign intervals.
        negative = z1 <= 0
        cross = (z0 < 0) & ~negative
        diff = np.asarray(erfc(abs(z0)) - erfc(abs(z1)))
        np.negative(diff, out=diff, where=negative)
        diff[cross] = erf(z1[cross])-erf(z0[cross])
    else:
        tails = erfc(abs(z0))-erfc(abs(z1))
        diff = xp.where(z0>=0, tails, xp.where(z1<=0, -tails, erf(z1)-erf(z0)))
    perp = c-b*b/a
    ratio = xp.where(perp>=0,b/a,0.)
    exponent = -0.5*perp.clip(min=0)
    integral = (math.sqrt(math.pi)*amplitude) * xp.exp(exponent) / root * diff
    rho0 = amplitude * xp.exp(exponent-z0*z0)
    rho1 = amplitude * xp.exp(exponent-z1*z1)
    db = ratio*integral+(rho1-rho0)/a
    da = ((a*length-b)*rho1+b*rho0)/(2*a*a)-0.5*integral*(1/a+ratio*ratio)
    return integral, da, db, rho1


def value_and_gradient(x, F, tau0=3.0, p=4.0):
    """Return InfoField3D score and its analytic XYZ gradient at x."""
    x = np.asarray(x, dtype=float)
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError("Camera position must be a finite XYZ vector")
    if np.any(np.all(x == F.sources, axis=1)):
        raise ValueError("Camera position coincides with a task source")
    if not tau0 > 0 or not 0 < p < np.inf:
        raise ValueError("Invalid optical depth parameters")
    score, grad = _evaluate(x, F, tau0, p, np)
    return float(score), grad


def _evaluate(x, F, tau0, p, xp, integrate=None):
    """Shared NumPy / PyTorch computation of J(x) and its spatial derivative."""
    delta = x - F.sources
    length = xp.sqrt((delta * delta).sum(-1))
    d = delta / length[:, None]


    if integrate is not None:
        tau, end_density, gd = integrate(d, length)
    else:
        # Finite Gaussian ray integrals and their explicit spatial derivatives.
        Qd = (d @ F.precision.reshape(-1,3).T).reshape(len(d),-1,3)
        a = xp.einsum('si,sui->su',d,Qd)
        b = xp.einsum('si,sui->su',d,F.qr)
        I, Ia, Ib, IL = segment_partials(a, b, F.quadratic,
                                        length[:, None], F.amplitudes[None, :], xp)
        tau = (F.keep * I).sum(-1)
        Qsym = (d @ F.sym.T).reshape(len(d),-1,3)
        gd = xp.einsum('su,sui->si', F.keep*Ia, Qsym)
        gd += xp.einsum('su,sui->si', F.keep*Ib, F.qr)
        end_density = (F.keep * IL).sum(-1)

    # tau0=np.inf recovers the uncapped Beer–Lambert transmittance.
    u = 1 + (tau/tau0)**p
    attenuation = u**(-1/p)
    T = xp.exp(-tau * attenuation)

    # Task-conditioned directional response and stable positive projection.
    mono = monomials(d, F.powers, F.degree, xp)
    response = xp.einsum('sk,sckj->scj', mono, F.response)
    raw = response[:,:,0]
    eps2 = F.positive_eps**2
    root = xp.sqrt(raw**2 + eps2)
    # The rational form avoids cancellation on the negative branch.
    denom = (root - raw).clip(min=1e-300)
    positive = xp.where(raw >= 0, 0.5 * (raw + root), 0.5 * eps2 / denom)
    dp = positive / root
    positive *= F.active_channels
    dp *= F.active_channels

    # Geometric mean over task channels, including the floor's derivative.
    channels = (T[:, None]*positive).sum(0) / F.scales
    safe = channels.clip(min=F.score_epsilon)
    score = xp.exp(xp.log(safe).mean())
    w = score*(channels >= F.score_epsilon) / (len(safe)*safe*F.scales)
    grad = xp.einsum('sc,scj->sj', dp*w[None, :],response[:,:,1:])
    occlusion = (positive*w[None, :]).sum(-1)*attenuation/u
    grad -= occlusion[:, None]*gd
    tangent = (grad - d*(grad*d).sum(-1)[:,None])/length[:,None]
    gradient = (T[:,None]*(tangent-d*(occlusion*end_density)[:,None])).sum(0)
    return score, gradient


def field_scores(field, xyz, block=64):
    """Score-only evaluation of a single-channel field at many points.

    Returns ``J(x)`` for each row of ``xyz`` (N, 3) without computing spatial
    derivatives.  Adapted from upstream ``semantics.preview_scores``; numbers
    match ``value_and_gradient(x, field)[0]`` to floating-point precision.
    The Studio dashboard samples ~1 000 candidate camera positions, where
    gradients would be wasted work.
    """
    if int(field.scales.shape[0]) != 1:
        raise ValueError("field_scores supports single-channel fields only")
    from scipy.special import erf

    points = np.asarray(xyz, dtype=float).reshape(-1, 3)
    if len(points) == 0:
        return np.zeros(0, dtype=float)
    precision_flat = field.precision.reshape(-1, 3).T
    out = []
    for start in range(0, len(points), max(1, int(block))):
        r = points[start:start + block, None, :] - field.sources
        length = np.linalg.norm(r, axis=2, keepdims=True)
        d = r / length
        a = np.einsum(
            "bsi,bsui->bsu", d, (d @ precision_flat).reshape(*d.shape[:2], -1, 3)
        )
        b = np.einsum("bsi,sui->bsu", d, field.qr)
        root = np.sqrt(2 * a)
        integral = (
            np.sqrt(np.pi)
            * field.amplitudes
            * np.exp(-0.5 * np.maximum(field.quadratic - b * b / a, 0))
        )
        tau = (
            field.keep
            * integral
            * (erf((a * length + b) / root) - erf(b / root))
            / root
        ).sum(-1)
        trans = np.exp(-tau / (1 + (tau / 3) ** 4) ** 0.25)
        mono = monomials(d.reshape(-1, 3), field.powers, field.degree, np)
        raw = np.einsum(
            "bsk,sk->bs", mono.reshape(*d.shape[:2], -1), field.response[:, 0, :, 0]
        )
        positive = 0.5 * (raw + np.hypot(raw, field.positive_eps[:, 0]))
        out.append(
            np.maximum(
                (trans * positive).sum(1) / field.scales[0], field.score_epsilon
            )
        )
    return np.concatenate(out)


def _global_search(fun, bounds, constraints, local):
    options = dict(n=100, iters=1, sampling_method="sobol",
                   constraints=constraints or None, minimizer_kwargs=local)
    # SciPy 1.x builds a graph from Delaunay simplices. Convert each key once
    # without changing its order, the sampling rule or the minimizer pool.
    try:
        from scipy.optimize._shgo import SHGO
    except ImportError:
        SHGO = None
    if SHGO is not None:
        with SHGO(fun, bounds, **options) as opt:
            graph = getattr(opt, "HC", None)
            connect = getattr(graph, "vf_to_vv", None)
            if connect is not None and hasattr(opt, "LMC"):
                graph.vf_to_vv = lambda v, s: connect(list(map(tuple, v)), s.tolist())
                opt.iterate_all()
                if opt.break_routine or not opt.LMC.xl_maps:
                    raise RuntimeError("No feasible minimizer found")
                return opt.res.x, opt.res.fun
    result = shgo(fun, bounds, **options)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x, result.fun


def recommend(field, bounds, *, exclude=None, start=None, callback=None):
    """Maximize over a box minus a ball. A start requests local SLSQP only."""
    bounds = np.asarray(bounds, dtype=float)
    if (bounds.shape != (3, 2) or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] >= bounds[:, 1])):
        raise ValueError("Provide a finite (lower, upper) pair for each axis")
    constraints = []
    if exclude is not None:
        center, radius = exclude
        center = np.asarray(center, dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all() or not 0 < radius < np.inf:
            raise ValueError("Expected an exclusion ball (XYZ center, positive radius)")
        constraints.append(dict(type="ineq", fun=lambda x: np.sum((x-center)**2) - radius**2,
                                jac=lambda x: 2 * (x-center)))

    query = field if callable(field) else lambda x: value_and_gradient(x, field)
    cache = {}

    def loss(x):
        key = tuple(x)
        if key not in cache:
            score, gradient = query(x)
            cache[key] = -score, -gradient
        return cache[key]

    local = dict(method="SLSQP", bounds=bounds.tolist(), constraints=constraints)
    if start is None:
        if callback is not None:
            raise ValueError("Iteration callback requires a local start")
        local["jac"] = lambda x: loss(x)[1]
        position, loss_value = _global_search(lambda x: loss(x)[0], bounds.tolist(), constraints, local)
    else:
        result = minimize(lambda x: loss(x)[0], start, jac=lambda x: loss(x)[1],
                          callback=callback, **local)
        if not result.success:
            raise RuntimeError(result.message)
        position, loss_value = result.x, result.fun
    if not np.isfinite(loss_value) or not np.isfinite(position).all():
        raise RuntimeError("Non-finite optimizer result")
    if any(c["fun"](position) < -1e-7 for c in constraints):
        raise RuntimeError("Infeasible position returned by optimizer")
    return position, float(-loss_value)
