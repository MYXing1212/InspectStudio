# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Degeneracy-aware next-best-view planning for model-based registration.

Implements the observation-side of Yang, Gai & Da, *Visibility-Constrained
Model-Based Point Cloud Registration With Degeneracy-Aware View Planning for
Robotic Manipulation*, IEEE TVCG 32(12):10642-10656 (2026):

* a view's point-to-plane registration information is the 6x6 matrix
  ``H = sum_i w_i J_i^T J_i`` with ``J_i = [n_i, ((p_i - c) x n_i) / L]``
  (translation and length-normalised rotation, so both blocks are comparable);
* single-view reliability is judged from the local information matrix
  (rank / condition number), effective overlap and normal diversity;
* when a view is degenerate, the next-best view jointly maximises novel
  visibility and observability improvement and penalises robot travel.  A view
  that only adds points in already-constrained directions does not count as a
  degeneracy repair, so a physically unobservable scene (e.g. a single plane)
  stops once coverage is met instead of burning the view budget.

The module is pure NumPy, deterministic, and independent of the C++ kernel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "PoseObservability",
    "pose_information_matrix",
    "normal_diversity",
    "observability_from_matrix",
    "analyze_observability",
    "d_optimal_gain",
    "select_degeneracy_views",
]


@dataclass(frozen=True)
class PoseObservability:
    """Summary of registration observability for a point/normal set."""

    information: np.ndarray
    eigenvalues: Tuple[float, ...]
    eigenvectors: np.ndarray
    condition_number: float
    rank: int
    reliable: bool
    effective_overlap: float
    normal_diversity: float
    effective_points: int
    degenerate_modes: Tuple[Dict[str, Any], ...]

    @property
    def min_eigenvalue(self) -> float:
        return float(self.eigenvalues[0]) if self.eigenvalues else 0.0

    @property
    def max_eigenvalue(self) -> float:
        return float(self.eigenvalues[-1]) if self.eigenvalues else 0.0

    def to_payload(self) -> Dict[str, Any]:
        condition = (
            round(float(self.condition_number), 6)
            if math.isfinite(float(self.condition_number))
            else None
        )
        return {
            "rank": int(self.rank),
            "reliable": bool(self.reliable),
            "condition_number": condition,
            "eigenvalues": [round(float(v), 8) for v in self.eigenvalues],
            "min_eigenvalue": round(float(self.min_eigenvalue), 8),
            "max_eigenvalue": round(float(self.max_eigenvalue), 8),
            "effective_overlap": round(float(self.effective_overlap), 6),
            "normal_diversity": round(float(self.normal_diversity), 6),
            "effective_points": int(self.effective_points),
            "degenerate_modes": [dict(mode) for mode in self.degenerate_modes],
        }


def _as_points(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return np.zeros((0, 3), dtype=float)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3)")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _as_normals(values: Any, count: int) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if count == 0:
        return np.zeros((0, 3), dtype=float)
    if array.ndim == 1:
        array = array.reshape(1, 3)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError("normals must have shape (N, 3) or (3,)")
    if len(array) == 1 and count > 1:
        array = np.repeat(array, count, axis=0)
    if len(array) != count:
        raise ValueError("normals count must match points")
    if not np.all(np.isfinite(array)):
        raise ValueError("normals must be finite")
    lengths = np.linalg.norm(array, axis=1)
    if np.any(lengths < 1e-12):
        raise ValueError("normals must be non-zero")
    return array / lengths[:, None]


def normal_diversity(normals: Any) -> float:
    """``1 - ||mean(unit normals)||`` in ``[0, 1]``.

    Zero for a single normal direction (e.g. a plane), approaching one for an
    isotropic set of viewing normals.
    """

    array = np.asarray(normals, dtype=float)
    if array.size == 0:
        return 0.0
    array = array.reshape(-1, 3)
    lengths = np.linalg.norm(array, axis=1)
    valid = lengths > 1e-12
    if not np.any(valid):
        return 0.0
    unit = array[valid] / lengths[valid, None]
    resultant = float(np.linalg.norm(unit.mean(axis=0)))
    return float(min(1.0, max(0.0, 1.0 - resultant)))


def _rotation_length_scale(
    points: np.ndarray, weights: np.ndarray, center: np.ndarray
) -> float:
    if len(points) == 0:
        return 1.0
    squared = np.sum((points - center) ** 2, axis=1)
    total = float(weights.sum())
    if total > 1e-12:
        value = float(math.sqrt(max(0.0, float(np.dot(weights, squared)) / total)))
        return value if value > 1e-9 else 1.0
    value = float(math.sqrt(max(0.0, float(np.mean(squared)))))
    return value if value > 1e-9 else 1.0


def pose_information_matrix(
    points: Any,
    normals: Any,
    *,
    weights: Optional[Any] = None,
    rotation_center: Optional[Any] = None,
    length_scale_mm: Optional[float] = None,
) -> np.ndarray:
    """Point-to-plane registration information matrix ``H`` (6x6).

    Each point contributes ``w * J^T J`` with ``J = [n, ((p-c) x n) / L]``.
    ``L`` normalises the rotation block to length units of ``L`` so that
    translation and rotation eigenvalues are comparable; when omitted it is
    the weighted RMS distance of the points from the rotation centre.
    """

    pts = _as_points(points, "points")
    norms = _as_normals(normals, len(pts))
    info = np.zeros((6, 6), dtype=float)
    if len(pts) == 0:
        return info
    if weights is None:
        w = np.ones(len(pts), dtype=float)
    else:
        w = np.asarray(weights, dtype=float).reshape(-1)
        if len(w) != len(pts):
            raise ValueError("weights count must match points")
        if not np.all(np.isfinite(w)):
            raise ValueError("weights must be finite")
        if np.any(w < 0.0):
            raise ValueError("weights must be non-negative")
    if rotation_center is None:
        total = float(w.sum())
        if total > 1e-12:
            center = (pts * w[:, None]).sum(axis=0) / total
        else:
            center = pts.mean(axis=0)
    else:
        center = np.asarray(rotation_center, dtype=float).reshape(3)
        if not np.all(np.isfinite(center)):
            raise ValueError("rotation_center must be finite")
    if length_scale_mm is None:
        scale = _rotation_length_scale(pts, w, center)
    else:
        scale = float(length_scale_mm)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("length_scale_mm must be positive and finite")
    relative = (pts - center) / scale
    rotational = np.cross(relative, norms)
    jacobian = np.concatenate([norms, rotational], axis=1)
    info = (jacobian * w[:, None]).T @ jacobian
    return 0.5 * (info + info.T)


def _validate_reliability_settings(
    min_overlap: float = 0.2,
    min_normal_diversity: float = 0.08,
    max_condition: float = 1e3,
    degeneracy_ratio: float = 1e-3,
    absolute_floor: float = 1e-9,
) -> Dict[str, float]:
    """Validates the reliability thresholds shared by every entry point."""
    values = {
        "min_overlap": _as_float_option(min_overlap, "min_overlap"),
        "min_normal_diversity": _as_float_option(
            min_normal_diversity, "min_normal_diversity"
        ),
        "max_condition": _as_float_option(max_condition, "max_condition"),
        "degeneracy_ratio": _as_float_option(degeneracy_ratio, "degeneracy_ratio"),
        "absolute_floor": _as_float_option(absolute_floor, "absolute_floor"),
    }
    for name in ("min_overlap", "min_normal_diversity"):
        value = values[name]
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    if not math.isfinite(values["max_condition"]) or values["max_condition"] <= 0.0:
        raise ValueError("max_condition must be positive and finite")
    if not math.isfinite(values["degeneracy_ratio"]) or values["degeneracy_ratio"] < 0.0:
        raise ValueError("degeneracy_ratio must be non-negative and finite")
    if not math.isfinite(values["absolute_floor"]) or values["absolute_floor"] < 0.0:
        raise ValueError("absolute_floor must be non-negative and finite")
    return values


def observability_from_matrix(
    info_matrix: Any,
    *,
    effective_overlap: float = 1.0,
    normal_diversity_value: float = 0.0,
    effective_points: int = 0,
    min_overlap: float = 0.2,
    min_normal_diversity: float = 0.08,
    max_condition: float = 1e3,
    degeneracy_ratio: float = 1e-3,
    absolute_floor: float = 1e-9,
) -> PoseObservability:
    """Classifies a 6x6 information matrix into reliable / degenerate."""

    info = np.asarray(info_matrix, dtype=float)
    if info.shape != (6, 6):
        raise ValueError("info_matrix must have shape (6, 6)")
    if not np.all(np.isfinite(info)):
        raise ValueError("info_matrix must be finite")
    settings = _validate_reliability_settings(
        min_overlap,
        min_normal_diversity,
        max_condition,
        degeneracy_ratio,
        absolute_floor,
    )
    absolute_floor_v = settings["absolute_floor"]
    info = 0.5 * (info + info.T)
    eigenvalues_raw, eigenvectors = np.linalg.eigh(info)
    eigenvalues = np.maximum(eigenvalues_raw, 0.0)
    max_eigen = float(eigenvalues[-1])
    min_eigen = float(eigenvalues[0])
    if max_eigen <= absolute_floor_v:
        rank = 0
        condition = float("inf")
        threshold = absolute_floor_v
    else:
        threshold = max(absolute_floor_v, settings["degeneracy_ratio"] * max_eigen)
        rank = int(np.sum(eigenvalues > threshold))
        condition = float(max_eigen / max(min_eigen, absolute_floor_v))

    modes: List[Dict[str, Any]] = []
    for column in range(6):
        if float(eigenvalues[column]) > threshold:
            continue
        vector = eigenvectors[:, column]
        translation = float(np.linalg.norm(vector[:3]))
        rotation = float(np.linalg.norm(vector[3:]))
        if translation >= rotation:
            axis = int(np.argmax(np.abs(vector[:3])))
            label = "T" + "xyz"[axis]
        else:
            axis = int(np.argmax(np.abs(vector[3:])))
            label = "R" + "xyz"[axis]
        modes.append(
            {
                "label": label,
                "eigenvalue": round(float(eigenvalues[column]), 10),
                "translation_weight": round(translation, 6),
                "rotation_weight": round(rotation, 6),
            }
        )

    overlap = float(effective_overlap)
    diversity = float(normal_diversity_value)
    reliable = bool(
        int(effective_points) > 0
        and overlap >= settings["min_overlap"] - 1e-12
        and diversity >= settings["min_normal_diversity"] - 1e-12
        and rank == 6
        and condition <= settings["max_condition"]
    )
    return PoseObservability(
        information=info,
        eigenvalues=tuple(float(v) for v in eigenvalues),
        eigenvectors=eigenvectors,
        condition_number=condition,
        rank=int(rank),
        reliable=reliable,
        effective_overlap=overlap,
        normal_diversity=diversity,
        effective_points=int(effective_points),
        degenerate_modes=tuple(modes),
    )


def analyze_observability(
    points: Any,
    normals: Any,
    *,
    weights: Optional[Any] = None,
    visibility: Optional[Any] = None,
    rotation_center: Optional[Any] = None,
    length_scale_mm: Optional[float] = None,
    min_overlap: float = 0.2,
    min_normal_diversity: float = 0.08,
    max_condition: float = 1e3,
    degeneracy_ratio: float = 1e-3,
    absolute_floor: float = 1e-9,
) -> PoseObservability:
    """Computes information matrix + reliability for one visibility mask.

    Passing a *fixed* ``rotation_center`` and ``length_scale_mm`` is required
    when adding information from several views (the planning method does so).
    """

    pts = _as_points(points, "points")
    norms = _as_normals(normals, len(pts))
    total = len(pts)
    if total == 0:
        info = np.zeros((6, 6), dtype=float)
        return observability_from_matrix(
            info,
            effective_overlap=0.0,
            normal_diversity_value=0.0,
            effective_points=0,
            min_overlap=min_overlap,
            min_normal_diversity=min_normal_diversity,
            max_condition=max_condition,
            degeneracy_ratio=degeneracy_ratio,
            absolute_floor=absolute_floor,
        )
    if weights is None:
        weights_array = np.ones(total, dtype=float)
    else:
        weights_array = np.asarray(weights, dtype=float).reshape(-1)
        if len(weights_array) != total:
            raise ValueError("weights count must match points")
        if not np.all(np.isfinite(weights_array)) or np.any(weights_array < 0.0):
            raise ValueError("weights must be finite and non-negative")
    if visibility is None:
        visible = np.ones(total, dtype=bool)
    else:
        visibility_array = np.asarray(visibility)
        if visibility_array.dtype != bool:
            visibility_array = visibility_array.astype(bool)
        visibility_array = visibility_array.reshape(-1)
        if len(visibility_array) != total:
            raise ValueError("visibility count must match points")
        visible = visibility_array
    overlap = float(visible.sum()) / float(total) if total else 0.0
    if not np.any(visible):
        info = np.zeros((6, 6), dtype=float)
        return observability_from_matrix(
            info,
            effective_overlap=overlap,
            normal_diversity_value=0.0,
            effective_points=0,
            min_overlap=min_overlap,
            min_normal_diversity=min_normal_diversity,
            max_condition=max_condition,
            degeneracy_ratio=degeneracy_ratio,
            absolute_floor=absolute_floor,
        )
    visible_points = pts[visible]
    visible_normals = norms[visible]
    visible_weights = weights_array[visible]
    if rotation_center is None:
        total_weight = float(visible_weights.sum())
        if total_weight > 1e-12:
            center = (visible_points * visible_weights[:, None]).sum(axis=0) / total_weight
        else:
            center = visible_points.mean(axis=0)
    else:
        center = np.asarray(rotation_center, dtype=float).reshape(3)
        if not np.all(np.isfinite(center)):
            raise ValueError("rotation_center must be finite")
    if length_scale_mm is None:
        scale = _rotation_length_scale(visible_points, visible_weights, center)
    else:
        scale = float(length_scale_mm)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("length_scale_mm must be positive and finite")
    info = pose_information_matrix(
        visible_points,
        visible_normals,
        weights=visible_weights,
        rotation_center=center,
        length_scale_mm=scale,
    )
    return observability_from_matrix(
        info,
        effective_overlap=overlap,
        normal_diversity_value=normal_diversity(visible_normals),
        effective_points=int(visible.sum()),
        min_overlap=min_overlap,
        min_normal_diversity=min_normal_diversity,
        max_condition=max_condition,
        degeneracy_ratio=degeneracy_ratio,
        absolute_floor=absolute_floor,
    )


def d_optimal_gain(
    info_before: Any, info_after: Any, *, ridge: float = 1e-2
) -> float:
    """Per-DOF log-determinant gain ``logdet(H+ridge I)`` (nats)."""
    before = np.asarray(info_before, dtype=float)
    after = np.asarray(info_after, dtype=float)
    if before.shape != (6, 6) or after.shape != (6, 6):
        raise ValueError("information matrices must have shape (6, 6)")
    ridge_value = float(ridge)
    if not math.isfinite(ridge_value) or ridge_value <= 0.0:
        raise ValueError("ridge must be positive and finite")
    eye = np.eye(6) * ridge_value
    sign_before, log_before = np.linalg.slogdet(0.5 * (before + before.T) + eye)
    sign_after, log_after = np.linalg.slogdet(0.5 * (after + after.T) + eye)
    if sign_before <= 0.0 or sign_after <= 0.0:
        return 0.0
    gain = (float(log_after) - float(log_before)) / 6.0
    return float(max(0.0, gain)) if math.isfinite(gain) else 0.0


def _as_float_option(value: Any, name: str) -> float:
    """Numeric option parser: rejects ``None`` / strings / booleans cleanly."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a number")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number") from None


def _as_int_option(value: Any, name: str, *, minimum: int = 0) -> int:
    number = _as_float_option(value, name)
    if not math.isfinite(number) or number != math.floor(number):
        raise ValueError(f"{name} must be an integer")
    result = int(number)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _validate_weight(name: str, value: float) -> float:
    number = _as_float_option(value, name)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be non-negative and finite")
    return number


def select_degeneracy_views(
    positions: Any,
    visibility: Any,
    probes: Any,
    normals: Any,
    *,
    quality: Optional[Any] = None,
    target_fraction: float = 0.98,
    max_views: int = 24,
    novel_weight: float = 1.0,
    observability_weight: float = 1.0,
    degeneracy_weight: float = 2.0,
    travel_weight: float = 0.05,
    ridge: float = 1e-2,
    min_degeneracy_gain: float = 1e-6,
    stop_when_reliable: bool = True,
    reliability_kwargs: Optional[Mapping[str, Any]] = None,
    rotation_center: Optional[Any] = None,
    length_scale_mm: Optional[float] = None,
    travel_scale_mm: Optional[float] = None,
    start_position: Optional[Any] = None,
) -> Tuple[List[int], Dict[str, Any]]:
    """Greedy degeneracy-aware view selection.

    Returns ``(selected_candidate_indices, stats)``.  Every step scores each
    remaining view by

    ``novel_weight * novel_visibility_fraction
      + observability_weight * D-optimal_observability_gain
      + degeneracy_weight * min_eigenvalue_gain
      - travel_weight * travel / travel_scale``

    Once the coverage target is met, only views with a positive worst-mode
    eigenvalue gain (``> min_degeneracy_gain``) remain eligible while the pose
    is unreliable.  This is what makes an unrecoverable plane stop at coverage
    completion rather than adding redundant same-plane views.
    """

    points = _as_points(probes, "probes")
    normal_array = _as_normals(normals, len(points))
    eye_positions = _as_points(positions, "positions")
    matrix = np.asarray(visibility)
    if matrix.dtype != bool:
        matrix = matrix.astype(bool)
    if matrix.ndim != 2:
        raise ValueError("visibility must be a 2D (views x probes) matrix")
    view_count, probe_count = matrix.shape
    if probe_count != len(points):
        raise ValueError("visibility columns must match probes")
    if view_count != len(eye_positions):
        raise ValueError("visibility rows must match positions")
    target = _as_float_option(target_fraction, "target_fraction")
    if not math.isfinite(target) or not 0.0 < target <= 1.0:
        raise ValueError("target_fraction must be in (0, 1]")
    budget = _as_int_option(max_views, "max_views", minimum=0)
    novel_w = _validate_weight("novel_weight", novel_weight)
    obs_w = _validate_weight("observability_weight", observability_weight)
    deg_w = _validate_weight("degeneracy_weight", degeneracy_weight)
    travel_w = _validate_weight("travel_weight", travel_weight)
    ridge_value = _as_float_option(ridge, "ridge")
    if not math.isfinite(ridge_value) or ridge_value <= 0.0:
        raise ValueError("ridge must be positive and finite")
    min_gain = _as_float_option(min_degeneracy_gain, "min_degeneracy_gain")
    if not math.isfinite(min_gain) or min_gain < 0.0:
        raise ValueError("min_degeneracy_gain must be non-negative and finite")
    rel = dict(reliability_kwargs or {})
    allowed = {
        "min_overlap",
        "min_normal_diversity",
        "max_condition",
        "degeneracy_ratio",
        "absolute_floor",
    }
    unknown = set(rel) - allowed
    if unknown:
        raise ValueError(f"unknown reliability option(s): {sorted(unknown)}")
    rel = _validate_reliability_settings(**rel)
    if quality is not None:
        quality_array = np.asarray(quality, dtype=float).reshape(-1)
        if len(quality_array) != view_count:
            raise ValueError("quality count must match views")
        if not np.all(np.isfinite(quality_array)) or np.any(quality_array < 0.0):
            raise ValueError("quality must be finite and non-negative")
    else:
        quality_array = np.ones(view_count, dtype=float)

    if rotation_center is None:
        center = points.mean(axis=0) if len(points) else np.zeros(3)
    else:
        center = np.asarray(rotation_center, dtype=float).reshape(3)
        if not np.all(np.isfinite(center)):
            raise ValueError("rotation_center must be finite")
    if length_scale_mm is None:
        if len(points):
            scale = float(np.max(np.linalg.norm(points - center, axis=1)))
        else:
            scale = 1.0
        scale = scale if scale > 1e-9 else 1.0
    else:
        scale = _as_float_option(length_scale_mm, "length_scale_mm")
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("length_scale_mm must be positive and finite")
    if travel_scale_mm is None:
        travel_scale = scale
    else:
        travel_scale = _as_float_option(travel_scale_mm, "travel_scale_mm")
        if not math.isfinite(travel_scale) or travel_scale <= 0.0:
            raise ValueError("travel_scale_mm must be positive and finite")
    if start_position is None:
        current_position = center.copy()
    else:
        current_position = np.asarray(start_position, dtype=float).reshape(3)
        if not np.all(np.isfinite(current_position)):
            raise ValueError("start_position must be finite")

    # Per-point incidence weight for each view (only visible points count).
    view_weights = np.zeros((view_count, probe_count), dtype=float)
    for view_index in range(view_count):
        delta = eye_positions[view_index] - points
        distance = np.linalg.norm(delta, axis=1)
        safe = np.maximum(distance, 1e-9)
        view_direction = delta / safe[:, None]
        cosine = np.clip(np.einsum("ij,ij->i", normal_array, view_direction), 0.0, 1.0)
        row = np.where(matrix[view_index], cosine, 0.0) * quality_array[view_index]
        view_weights[view_index] = row

    candidate_info: List[np.ndarray] = []
    for view_index in range(view_count):
        candidate_info.append(
            pose_information_matrix(
                points,
                normal_array,
                weights=view_weights[view_index],
                rotation_center=center,
                length_scale_mm=scale,
            )
        )

    def summarize(info_matrix: np.ndarray, covered_mask: np.ndarray) -> PoseObservability:
        overlap = float(covered_mask.mean()) if probe_count else 1.0
        diversity = (
            normal_diversity(normal_array[covered_mask])
            if bool(np.any(covered_mask))
            else 0.0
        )
        return observability_from_matrix(
            info_matrix,
            effective_overlap=overlap,
            normal_diversity_value=diversity,
            effective_points=int(covered_mask.sum()),
            **rel,
        )

    zero_info = np.zeros((6, 6), dtype=float)
    empty_covered = np.zeros(probe_count, dtype=bool)
    initial = summarize(zero_info, empty_covered)

    info = np.zeros((6, 6), dtype=float)
    covered = np.zeros(probe_count, dtype=bool)
    selected: List[int] = []
    chosen = np.zeros(view_count, dtype=bool)
    events: List[Dict[str, Any]] = []
    current = initial
    stop_reason = "no_candidates" if view_count == 0 else "budget_exhausted"

    while len(selected) < budget and view_count:
        coverage_fraction = float(covered.mean()) if probe_count else 1.0
        coverage_done = coverage_fraction >= target - 1e-12
        min_eigen_now = current.min_eigenvalue
        if len(selected) > 0 and coverage_done:
            if not stop_when_reliable:
                stop_reason = "coverage_met"
                break
            if current.reliable:
                stop_reason = "reliable_and_coverage_met"
                break

        best_index = -1
        best_score = -1e18
        best_payload: Dict[str, Any] = {}
        for view_index in range(view_count):
            if chosen[view_index]:
                continue
            candidate_visible = matrix[view_index] & ~covered
            novel_points = int(candidate_visible.sum())
            novel_visibility = float(novel_points) / probe_count if probe_count else 0.0
            candidate_info_matrix = candidate_info[view_index]
            info_next = info + candidate_info_matrix
            eigenvalues_next = np.maximum(np.linalg.eigvalsh(info_next), 0.0)
            min_eigen_next = float(eigenvalues_next[0])
            observability_gain = d_optimal_gain(info, info_next, ridge=ridge_value)
            degeneracy_gain = max(0.0, min_eigen_next - min_eigen_now)
            if coverage_done and stop_when_reliable and not current.reliable:
                # Only a view that lifts the worst constrained pose direction
                # counts as supplementary sensing; extra same-plane points do
                # not repair an unobservable direction.
                if degeneracy_gain <= min_gain:
                    continue
            else:
                if novel_points == 0:
                    if current.reliable or degeneracy_gain <= min_gain:
                        continue
            travel = float(
                np.linalg.norm(eye_positions[view_index] - current_position)
            )
            score = (
                novel_w * novel_visibility
                + obs_w * observability_gain
                + deg_w * degeneracy_gain
                - travel_w * (travel / travel_scale)
            )
            if score > best_score + 1e-12:
                best_index = view_index
                best_score = float(score)
                best_payload = {
                    "novel_points": novel_points,
                    "novel_visibility": round(novel_visibility, 6),
                    "observability_gain": round(observability_gain, 8),
                    "degeneracy_gain": round(degeneracy_gain, 8),
                    "travel_mm": round(travel, 4),
                    "score": round(float(score), 8),
                }
        if best_index < 0:
            stop_reason = "no_eligible_view"
            break
        chosen[best_index] = True
        selected.append(best_index)
        covered |= matrix[best_index]
        info = info + candidate_info[best_index]
        current = summarize(info, covered)
        event = {
            "step": len(events) + 1,
            "view_index": int(best_index),
            **best_payload,
            "min_eigenvalue_after": round(current.min_eigenvalue, 8),
            "rank_after": int(current.rank),
            "reliable_after": bool(current.reliable),
            "condition_after": (
                round(float(current.condition_number), 6)
                if math.isfinite(float(current.condition_number))
                else None
            ),
        }
        events.append(event)
        current_position = eye_positions[best_index]

    final = summarize(info, covered)
    final_coverage = float(covered.mean()) if probe_count else 0.0
    stats: Dict[str, Any] = {
        "degeneracy_aware": True,
        "candidate_views": int(view_count),
        "probes": int(probe_count),
        "target_fraction": target,
        "coverage_fraction": final_coverage,
        "coverage_basis": "surface_probes",
        "stop_reason": str(stop_reason),
        "max_views": budget,
        "selected_views": int(len(selected)),
        "selection_steps": int(len(events)),
        "selected_indices": [int(i) for i in selected],
        "initial_observability": initial.to_payload(),
        "observability": final.to_payload(),
        "final_reliable": bool(final.reliable),
        "final_rank": int(final.rank),
        "degeneracy_repair_events": int(
            sum(1 for event in events if float(event["degeneracy_gain"]) > min_gain)
        ),
        "reliability": dict(rel),
        "weights": {
            "novel": novel_w,
            "observability": obs_w,
            "degeneracy": deg_w,
            "travel": travel_w,
            "ridge": ridge_value,
            "travel_scale_mm": float(travel_scale),
            "length_scale_mm": float(scale),
        },
        "first_event": events[0] if events else {},
        "events": events,
    }
    return selected, stats
