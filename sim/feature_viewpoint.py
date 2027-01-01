# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Feature-oriented measurement-quality (FMQ) viewpoint planning.

Implements the viewpoint-planning core of Zhang et al., *Feature-oriented
automatic viewpoint planning for structured-light 3D measurement*, Optics &
Laser Technology 203 (2026) 116282.  The paper plans around what is actually
measured -- a feature contour -- instead of around whole-surface coverage:

* a feature is a sequence of contour sample points with a viewing normal and
  an inward (depth-consistency) direction;
* a point is effectively measurable from a view only when the nominal point is
  measurable *and* the depth-offset point ``p + d_thr * n_in`` is still visible
  through the same sensor cone (depth-consistency test);
* the feature is feasible when contour completeness exceeds ``c_thr`` and the
  Kolmogorov-Smirnov deviation between the measurable-point distribution and
  the nominal uniform contour stays below ``k_thr``;
* candidate viewpoints are generated per feature cluster (angular, depth and
  planar partitioning) on a cone around the local normal, at the optimal
  standpoint; a deterministic greedy pass maximises
  ``lambda_f * feature_gain + lambda_p * point_gain``.

Everything is pure NumPy and deterministic.  Explicit feature contours come
from :class:`FeatureRegion` on :class:`sim.planning_methods.PlanningScene`;
when none are supplied, high-curvature mesh regions are clustered into feature
regions automatically (and a planar mesh falls back to a single surface
feature).  No C++ contract or planner JSON key is touched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "FeatureRegion",
    "FeatureCandidate",
    "feature_uniformity",
    "feature_metrics",
    "extract_feature_regions",
    "generate_feature_candidates",
    "feature_measurable_mask",
    "plan_feature_fmq",
]

#: Default random seed for the Gaussian direction jitter (deterministic).
DEFAULT_SEED = 20261229
#: Default number of contour points kept for an auto-extracted feature.
DEFAULT_MAX_FEATURE_POINTS = 64


def _mapping_bool(value: Any, *, default: bool) -> bool:
    """Parses JSON-style booleans ("false" must not become ``True``)."""
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ValueError("boolean option must be finite")
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "yes", "on"}:
            return True
        if text in {"false", "0", "no", "off"}:
            return False
    raise ValueError(f"cannot interpret {value!r} as a boolean")


def _as_float_option(value: Any, name: str) -> float:
    """Numeric option parser: rejects ``None`` / strings / booleans cleanly."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a number")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number") from None


def _as_int_option(value: Any, name: str, *, minimum: int = 0) -> int:
    """Integer option parser: rejects ``1.5``-style truncation."""
    number = _as_float_option(value, name)
    if not math.isfinite(number) or number != math.floor(number):
        raise ValueError(f"{name} must be an integer")
    result = int(number)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


@dataclass(frozen=True)
class FeatureRegion:
    """One nominal feature contour and its measurement directions.

    ``points`` are ordered along the contour (arc-length order); ``normals``
    are the surface/viewing normals used by the incidence and FOV/DOF
    constraints.  ``inward_normals`` is the in-feature direction used for the
    depth-consistency check ``p + depth_threshold_mm * inward_normal``.  When
    omitted it falls back to ``normals``.  Set ``closed`` for a closed contour
    (the KS uniformity statistic then treats the index list cyclically).
    """

    points: np.ndarray
    normals: np.ndarray
    inward_normals: Optional[np.ndarray] = None
    feature_id: str = ""
    kind: str = "contour"
    closed: bool = True
    depth_threshold_mm: float = 2.0

    def __post_init__(self) -> None:
        points = np.asarray(self.points, dtype=float)
        if points.size == 0:
            points = np.zeros((0, 3), dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("FeatureRegion.points must have shape (N, 3)")
        if len(points) and not np.all(np.isfinite(points)):
            raise ValueError("FeatureRegion.points must be finite")
        normals = np.asarray(self.normals, dtype=float)
        if normals.ndim == 1:
            normals = normals.reshape(1, 3)
        if normals.ndim != 2 or normals.shape[1] != 3:
            raise ValueError("FeatureRegion.normals must have shape (N, 3) or (3,)")
        if not len(points):
            normals = np.zeros((0, 3), dtype=float)
            inward = np.zeros((0, 3), dtype=float)
        else:
            if len(normals) == 1 and len(points) > 1:
                normals = np.repeat(normals, len(points), axis=0)
            if len(normals) != len(points):
                raise ValueError("FeatureRegion.normals count must match points")
            if not np.all(np.isfinite(normals)):
                raise ValueError("FeatureRegion.normals must be finite")
            lengths = np.linalg.norm(normals, axis=1)
            if np.any(lengths < 1e-12):
                raise ValueError("FeatureRegion.normals must be non-zero")
            normals = normals / lengths[:, None]

            inward_raw = self.inward_normals
            if inward_raw is None:
                inward = normals.copy()
            else:
                inward = np.asarray(inward_raw, dtype=float)
                if inward.ndim == 1:
                    inward = inward.reshape(1, 3)
                if inward.ndim != 2 or inward.shape[1] != 3:
                    raise ValueError(
                        "FeatureRegion.inward_normals must have shape (N, 3) or (3,)"
                    )
                if len(inward) == 1 and len(points) > 1:
                    inward = np.repeat(inward, len(points), axis=0)
                if len(inward) != len(points):
                    raise ValueError(
                        "FeatureRegion.inward_normals count must match points"
                    )
                if not np.all(np.isfinite(inward)):
                    raise ValueError("FeatureRegion.inward_normals must be finite")
                lengths = np.linalg.norm(inward, axis=1)
                if np.any(lengths < 1e-12):
                    raise ValueError("FeatureRegion.inward_normals must be non-zero")
                inward = inward / lengths[:, None]

        threshold = float(self.depth_threshold_mm)
        if not math.isfinite(threshold) or threshold < 0.0:
            raise ValueError("FeatureRegion.depth_threshold_mm must be non-negative")
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "normals", normals)
        object.__setattr__(self, "inward_normals", inward)
        object.__setattr__(self, "depth_threshold_mm", threshold)
        object.__setattr__(self, "feature_id", str(self.feature_id or ""))
        object.__setattr__(self, "kind", str(self.kind or "contour"))
        object.__setattr__(self, "closed", _mapping_bool(self.closed, default=True))

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "FeatureRegion":
        """Builds a feature from a JSON-like mapping (bundle / tool payload)."""
        points = payload.get("points", payload.get("vertices"))
        normals = payload.get("normals", payload.get("normal"))
        if points is None or normals is None:
            raise ValueError("FeatureRegion mapping needs points and normals")
        inward = payload.get("inward_normals", payload.get("inward_normal"))
        return cls(
            points=np.asarray(points, dtype=float),
            normals=np.asarray(normals, dtype=float),
            inward_normals=None if inward is None else np.asarray(inward, dtype=float),
            feature_id=str(payload.get("feature_id", payload.get("id", ""))),
            kind=str(payload.get("kind", "contour")),
            closed=_mapping_bool(payload.get("closed", True), default=True),
            depth_threshold_mm=float(payload.get("depth_threshold_mm", 2.0)),
        )

    def __len__(self) -> int:
        return len(self.points)


@dataclass(frozen=True)
class FeatureCandidate:
    """One feature-generated camera candidate."""

    eye: np.ndarray
    quaternion: Tuple[float, ...]
    target: np.ndarray
    feature_index: int
    cluster_index: int


# ---------------------------------------------------------------------------
# FMQ metrics
# ---------------------------------------------------------------------------
def feature_uniformity(mask: Sequence[bool] | np.ndarray, closed: bool = True) -> float:
    """KS deviation between the measurable-point and nominal-contour CDFs.

    The paper compares cumulative distributions over the contour
    (Kolmogorov-Smirnov distance).  For a binary mask with ``n_vis`` ones on
    ``n`` nominal samples the signed increment of each sample is
    ``m_i / n_vis - 1 / n`` and the prefix sum is ``F_vis - F_nom``:

    * closed contour: every cyclic interval is admissible, so the worst
      interval mass difference is the prefix range (``max - min``);
    * open contour: the statistic is ``max_i |F_vis(i) - F_nom(i)|``.

    Both are computed in O(n) instead of O(n^2), which matters because the
    greedy selector reevaluates every candidate view at every step.

    Returns 0 for a fully measured contour, 1 when nothing is measurable, and
    a larger value for one contiguous gap than for the same number of missing
    points scattered around the contour.
    """

    values = np.asarray(mask, dtype=bool).reshape(-1)
    count = int(values.size)
    if count == 0:
        return 1.0
    visible = int(values.sum())
    if visible == 0:
        return 1.0
    if visible == count:
        return 0.0
    increments = values.astype(float) / float(visible) - 1.0 / float(count)
    prefix = np.concatenate(([0.0], np.cumsum(increments)))
    if closed:
        return float(min(1.0, max(0.0, float(prefix.max() - prefix.min()))))
    return float(min(1.0, max(0.0, float(np.max(np.abs(prefix))))))


def feature_metrics(
    mask: Sequence[bool] | np.ndarray,
    *,
    closed: bool = True,
    completeness_threshold: float = 0.80,
    uniformity_threshold: float = 0.35,
) -> Dict[str, Any]:
    """Completeness, uniformity and feasibility of one feature contour."""
    values = np.asarray(mask, dtype=bool).reshape(-1)
    completeness = float(values.mean()) if values.size else 0.0
    uniformity = feature_uniformity(values, closed=closed)
    return {
        "measurable": int(values.sum()),
        "points": int(values.size),
        "completeness": completeness,
        "uniformity": uniformity,
        "feasible": bool(
            completeness >= float(completeness_threshold) - 1e-12
            and uniformity < float(uniformity_threshold)
        ),
    }


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=float).reshape(3)
    length = float(np.linalg.norm(vector))
    if not math.isfinite(length) or length < 1e-12:
        raise ValueError("zero or non-finite vector has no direction")
    return vector / length


def _basis(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    normal = _unit(axis)
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(normal[2])) >= 0.9:
        reference = np.array([0.0, 1.0, 0.0])
    first = np.cross(reference, normal)
    first = _unit(first)
    second = _unit(np.cross(normal, first))
    return first, second, normal


def _sampled_variation(points: np.ndarray, normals: np.ndarray, neighbours: int = 8) -> np.ndarray:
    """Mean normal disagreement with the nearest sampled neighbours."""
    count = len(points)
    total = np.zeros(count)
    if count <= 1:
        return total
    count_neighbours = min(int(neighbours), count - 1)
    chunk = 256
    for start in range(0, count, chunk):
        stop = min(count, start + chunk)
        block = points[start:stop]
        distances = np.linalg.norm(block[:, None, :] - points[None, :, :], axis=2)
        rows = np.arange(stop - start)
        distances[rows, start + rows] = np.inf
        order = np.argsort(distances, axis=1)[:, :count_neighbours]
        dots = np.einsum("ijk,ik->ij", normals[order], normals[start:stop])
        total[start:stop] = np.mean(np.arccos(np.clip(dots, -1.0, 1.0)), axis=1)
    return total


def _bounding_diagonal(surface: Any) -> float:
    vertices = getattr(surface, "vertices", None)
    if vertices is None or len(vertices) == 0:
        return 0.0
    bounds = np.asarray(vertices, dtype=float).max(axis=0) - np.asarray(
        vertices, dtype=float
    ).min(axis=0)
    return float(np.linalg.norm(bounds))


def _order_cluster_points(
    points: np.ndarray, normals: np.ndarray, *, max_points: int
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Orders one auto-extracted cluster along its contour and caps its size."""
    if len(points) <= 1:
        return points, normals, False
    centre = points.mean(axis=0)
    mean_vec = normals.mean(axis=0)
    if math.isfinite(float(np.linalg.norm(mean_vec))) and float(np.linalg.norm(mean_vec)) >= 1e-12:
        mean_normal = _unit(mean_vec)
    else:
        # Opposing normals on a symmetric rim can cancel out in the cluster mean.
        # Use the best-fit plane normal of the point positions (deterministic SVD),
        # oriented consistently with a reference normal so contour order is fixed.
        _u, _s, vt = np.linalg.svd(points - centre, full_matrices=False)
        cand = np.asarray(vt[-1], dtype=float) if len(vt) == 3 else np.array([0.0, 0.0, 1.0])
        ref = next((n for n in normals if float(np.linalg.norm(n)) >= 1e-12), np.array([0.0, 0.0, 1.0]))
        if float(np.dot(cand, ref)) < 0.0:
            cand = -cand
        mean_normal = _unit(cand)
    first, second, _normal = _basis(mean_normal)
    relative = points - centre
    coords = np.column_stack([relative @ first, relative @ second])
    covariance = coords.T @ coords / max(1, len(coords))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    smallest = max(float(eigenvalues[0]), 0.0)
    largest = max(float(eigenvalues[1]), 0.0)
    elongation = math.sqrt(largest / smallest) if smallest > 1e-12 else math.inf
    if elongation >= 1.8:
        # A crease / open edge: order along the principal axis.
        axis = eigenvectors[:, 1]
        order = np.argsort(coords @ axis, kind="stable")
        closed = False
    else:
        # A loop / patch: order around the centroid.
        order = np.argsort(np.arctan2(coords[:, 1], coords[:, 0]), kind="stable")
        closed = True
    if len(order) > int(max_points):
        keep = np.linspace(0, len(order) - 1, int(max_points)).round().astype(int)
        order = order[keep]
    return points[order], normals[order], closed


def extract_feature_regions(
    surface: Any,
    *,
    spacing_mm: float = 20.0,
    max_features: int = 6,
    max_points_per_feature: int = DEFAULT_MAX_FEATURE_POINTS,
    curvature_percentile: float = 85.0,
    min_curvature_deg: float = 12.0,
    depth_threshold_mm: float = 0.0,
    cluster_radius_mm: Optional[float] = None,
) -> List[FeatureRegion]:
    """Finds feature-sized high-curvature regions on a triangulated surface.

    A mesh has no parametric contour, so the fallback selects vertices whose
    local normal disagreement is above both ``min_curvature_deg`` and the
    ``curvature_percentile`` percentile, clusters them by single-linkage
    distance and orders each cluster.  A mesh with no such region yields one
    whole-surface feature with zero depth threshold, keeping the FMQ method
    usable on a flat plate while remaining explicit about the fallback.
    """

    spacing = float(spacing_mm)
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("spacing_mm must be positive and finite")
    limit_features = int(max_features)
    if limit_features <= 0:
        return []
    max_points = max(2, int(max_points_per_feature))
    points, normals = surface.sample(spacing, limit=400)
    if len(points) == 0:
        return []
    variation = _sampled_variation(points, normals)
    cut = max(
        math.radians(float(min_curvature_deg)),
        float(np.percentile(variation, float(curvature_percentile))),
    )
    candidates = np.flatnonzero(variation >= cut - 1e-12)
    if len(candidates) == 0:
        return [
            FeatureRegion(
                points=points,
                normals=normals,
                inward_normals=normals,
                feature_id="auto:surface",
                kind="surface",
                closed=False,
                depth_threshold_mm=0.0,
            )
        ]

    diagonal = _bounding_diagonal(surface)
    radius = (
        float(cluster_radius_mm)
        if cluster_radius_mm is not None
        else max(2.5 * spacing, 0.08 * diagonal)
    )
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("cluster_radius_mm must be positive and finite")

    subset = points[candidates]
    visited = np.zeros(len(candidates), dtype=bool)
    components: List[List[int]] = []
    for start in range(len(candidates)):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        component: List[int] = []
        while stack:
            current = stack.pop()
            component.append(current)
            distances = np.linalg.norm(subset - subset[current], axis=1)
            for neighbour in np.flatnonzero(distances <= radius):
                index = int(neighbour)
                if not visited[index]:
                    visited[index] = True
                    stack.append(index)
        components.append(sorted(component))
    components.sort(key=lambda comp: (-len(comp), comp[0]))
    regions: List[FeatureRegion] = []
    for order_index, component in enumerate(components[:limit_features]):
        source = candidates[np.asarray(component, dtype=int)]
        ordered_points, ordered_normals, closed = _order_cluster_points(
            points[source], normals[source], max_points=max_points
        )
        if len(ordered_points) == 0:
            continue
        regions.append(
            FeatureRegion(
                points=ordered_points,
                normals=ordered_normals,
                inward_normals=ordered_normals,
                feature_id=f"auto:{order_index}",
                kind="auto_loop" if closed else "auto_edge",
                closed=closed,
                depth_threshold_mm=float(depth_threshold_mm),
            )
        )
    return regions


# ---------------------------------------------------------------------------
# View-dependent measurability
# ---------------------------------------------------------------------------
def _points_in_cone(
    scene: Any,
    eye: np.ndarray,
    quaternion: Sequence[float],
    points: np.ndarray,
    normals: np.ndarray,
) -> np.ndarray:
    """DOF, incidence, GSD and FOV test for a fixed candidate pose."""
    from sim import planning_methods as pm

    points = np.asarray(points, dtype=float).reshape(-1, 3)
    normals = np.asarray(normals, dtype=float).reshape(-1, 3)
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    cone = scene.cone
    offset = points - eye
    distance = np.linalg.norm(offset, axis=1)
    valid = distance > 1e-6
    view = -offset / np.maximum(distance, 1e-9)[:, None]
    low, high = float(cone.dof_min_mm), float(cone.dof_max_mm)
    if high <= low:
        centre = cone.standoff_mm()
        low, high = centre * 0.6, centre * 1.4
    valid &= (distance >= low) & (distance <= high)
    cosine = np.einsum("ij,ij->i", normals, view)
    valid &= cosine >= math.cos(math.radians(float(cone.max_incidence_deg))) - 1e-12
    width_mm = 2.0 * distance * math.tan(math.radians(float(cone.fov_width_deg)) * 0.5)
    gsd = width_mm / max(1, int(cone.detector_width_px))
    valid &= gsd <= float(cone.max_gsd_mm) + 1e-12
    rotation = pm._rotation(quaternion)
    local = (points - eye) @ rotation
    depth = -local[:, 2]
    valid &= depth > 1e-6
    safe_depth = np.maximum(depth, 1e-9)
    half_w = math.tan(math.radians(float(cone.fov_width_deg)) * 0.5)
    half_h = math.tan(math.radians(float(cone.fov_height_deg)) * 0.5)
    valid &= np.abs(local[:, 0]) <= half_w * safe_depth + 1e-9
    valid &= np.abs(local[:, 1]) <= half_h * safe_depth + 1e-9
    return valid


def _visible_through(
    points: np.ndarray,
    eye: np.ndarray,
    quaternion: Sequence[float],
    depth_buffer: np.ndarray,
    cone: Any,
) -> np.ndarray:
    """Visibility of free-space points (depth-consistency offset points).

    Unlike :func:`sim.planning_methods._visible_mask`, the query points do not
    have to lie exactly on the mesh: a point is visible unless the rasterised
    surface is *closer* to the camera than the point at its pixel.  Background
    pixels (no surface) therefore leave a point inside an opening visible.
    """

    from sim import planning_methods as pm

    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    height, width = depth_buffer.shape
    rotation = pm._rotation(quaternion)
    local = (points - eye) @ rotation
    depths = -local[:, 2]
    focal = 0.5 * height / math.tan(
        math.radians(float(cone.raster_vertical_fov())) * 0.5
    )
    u = np.floor(0.5 * width + focal * local[:, 0] / np.maximum(depths, 1e-9)).astype(int)
    v = np.floor(0.5 * height - focal * local[:, 1] / np.maximum(depths, 1e-9)).astype(int)
    inside = (depths > 1e-3) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    visible = np.zeros(len(points), dtype=bool)
    if not np.any(inside):
        return visible
    sample = depth_buffer[np.clip(v, 0, height - 1), np.clip(u, 0, width - 1)]
    tolerance = np.maximum(2.0, depths * 0.01)
    blocked = (sample > pm._BACKGROUND) & (sample < depths - tolerance)
    visible[inside] = ~blocked[inside]
    return visible


def feature_measurable_mask(
    scene: Any,
    feature: FeatureRegion,
    eye: Sequence[float],
    quaternion: Sequence[float],
    *,
    depth_threshold_mm: Optional[float] = None,
    depth_buffer: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Effective measurability of every contour point from one camera pose."""
    from sim import planning_methods as pm

    eye_array = np.asarray(eye, dtype=float).reshape(3)
    if len(feature.points) == 0:
        return np.zeros(0, dtype=bool)
    if depth_buffer is None:
        size = pm._raster_size(scene)
        depth_buffer = pm._depth_buffer(scene, eye_array, quaternion, size)
    nominal = _points_in_cone(
        scene, eye_array, quaternion, feature.points, feature.normals
    ) & pm._visible_mask(feature.points, eye_array, quaternion, depth_buffer, scene.cone)
    threshold = (
        float(feature.depth_threshold_mm)
        if depth_threshold_mm is None
        else float(depth_threshold_mm)
    )
    if threshold <= 0.0:
        return nominal
    shifted = feature.points + threshold * feature.inward_normals
    auxiliary = _points_in_cone(
        scene, eye_array, quaternion, shifted, feature.normals
    ) & _visible_through(shifted, eye_array, quaternion, depth_buffer, scene.cone)
    return nominal & auxiliary


# ---------------------------------------------------------------------------
# Feature-guided adaptive candidate generation
# ---------------------------------------------------------------------------
def generate_feature_candidates(
    scene: Any,
    features: Sequence[FeatureRegion],
    *,
    spacing_mm: float = 20.0,
    view_angle_step_deg: float = 30.0,
    directions_per_cluster: int = 4,
    max_tilt_deg: Optional[float] = None,
    jitter_deg: float = 1.5,
    seed: int = DEFAULT_SEED,
    max_candidates: int = 96,
    depth_layer_mm: float = 50.0,
    audit: Optional[Dict[str, int]] = None,
) -> Tuple[List[FeatureCandidate], Dict[str, Any]]:
    """Hierarchical feature clustering and candidate viewpoint generation.

    Each feature is partitioned by viewing-angle similarity (greedy angular
    grouping at ``view_angle_step_deg``), then by depth layer, then into
    planar cells matching the sensor footprint at standoff.  Each resulting
    cluster emits viewpoints on a cone around its mean normal: tilt rings up
    to ``max_tilt_deg`` and ``directions_per_cluster`` azimuths per ring,
    with deterministic Gaussian jitter.  Candidates failing the cone or
    reachability test are counted in ``audit``.
    """

    from sim import planning_methods as pm

    audit = audit if audit is not None else {}
    step = _as_float_option(view_angle_step_deg, "view_angle_step_deg")
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("view_angle_step_deg must be positive and finite")
    azimuth_count = _as_int_option(directions_per_cluster, "directions_per_cluster", minimum=1)
    jitter = _as_float_option(jitter_deg, "jitter_deg")
    if not math.isfinite(jitter) or jitter < 0.0:
        raise ValueError("jitter_deg must be non-negative and finite")
    cap = _as_int_option(max_candidates, "max_candidates", minimum=1)
    layer_width = _as_float_option(depth_layer_mm, "depth_layer_mm")
    if not math.isfinite(layer_width) or layer_width <= 0.0:
        raise ValueError("depth_layer_mm must be positive and finite")
    spacing = _as_float_option(spacing_mm, "spacing_mm")
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("spacing_mm must be positive and finite")
    seed = _as_int_option(seed, "seed", minimum=-2**31) if seed is not None else DEFAULT_SEED

    cone = scene.cone
    standoff = float(cone.standoff_mm())
    footprint_width = (
        2.0 * standoff * math.tan(math.radians(float(cone.fov_width_deg)) * 0.5) * 0.8
    )
    footprint_height = (
        2.0 * standoff * math.tan(math.radians(float(cone.fov_height_deg)) * 0.5) * 0.8
    )
    cell_width = max(1.0, footprint_width)
    cell_height = max(1.0, footprint_height)
    if max_tilt_deg is None:
        requested_tilt = min(45.0, float(cone.max_incidence_deg) * 0.75)
    else:
        requested_tilt = float(max_tilt_deg)
    if not math.isfinite(requested_tilt) or requested_tilt < 0.0:
        raise ValueError("max_tilt_deg must be non-negative and finite")
    tilt_limit = min(requested_tilt, float(cone.max_incidence_deg) * 0.98)
    tilt_limit_rad = math.radians(tilt_limit)

    angular_groups = 0
    depth_groups = 0
    planar_cells = 0
    dedup: Dict[Tuple[float, ...], int] = {}
    candidates: List[FeatureCandidate] = []
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    sigma = math.radians(jitter)
    cosine_tolerance = math.cos(math.radians(step))

    for feature_index, feature in enumerate(features):
        if len(feature) == 0:
            continue
        normals = feature.normals
        groups: List[List[int]] = []
        centres: List[np.ndarray] = []
        for index in range(len(feature)):
            normal = normals[index]
            assigned = False
            for group_index, centre in enumerate(centres):
                if float(np.dot(normal, centre)) >= cosine_tolerance - 1e-12:
                    groups[group_index].append(index)
                    updated = _unit(normals[groups[group_index]].mean(axis=0))
                    centres[group_index] = updated
                    assigned = True
                    break
            if not assigned:
                groups.append([index])
                centres.append(normal.copy())
        angular_groups += len(groups)

        for group, centre_normal in zip(groups, centres):
            axis = _unit(centre_normal)
            projections = feature.points[group] @ axis
            layer_spacing = max(1e-6, layer_width)
            layer_bins = np.floor(
                (projections - float(projections.min())) / layer_spacing + 1e-9
            ).astype(int)
            for layer_bin in np.unique(layer_bins):
                layer_indices = [
                    group[i] for i in range(len(group)) if layer_bins[i] == layer_bin
                ]
                depth_groups += 1
                layer_points = feature.points[layer_indices]
                layer_normals = feature.normals[layer_indices]
                cluster_normal = _unit(layer_normals.mean(axis=0))
                centroid = layer_points.mean(axis=0)
                first, second, _normal = _basis(cluster_normal)
                relative = layer_points - centroid
                coords_u = relative @ first
                coords_v = relative @ second
                cell_u = np.floor(
                    (coords_u - float(coords_u.min())) / cell_width + 1e-9
                ).astype(int)
                cell_v = np.floor(
                    (coords_v - float(coords_v.min())) / cell_height + 1e-9
                ).astype(int)
                cell_keys = sorted(set(zip(cell_u.tolist(), cell_v.tolist())))
                for key_u, key_v in cell_keys:
                    cell_positions = [
                        i
                        for i in range(len(layer_indices))
                        if cell_u[i] == key_u and cell_v[i] == key_v
                    ]
                    if not cell_positions:
                        continue
                    cluster_points = layer_points[np.asarray(cell_positions, dtype=int)]
                    cluster_normal = _unit(
                        layer_normals[np.asarray(cell_positions, dtype=int)].mean(axis=0)
                    )
                    centroid = cluster_points.mean(axis=0)
                    planar_cells += 1
                    first, second, _normal = _basis(cluster_normal)
                    if tilt_limit_rad <= 1e-9:
                        tilt_values = [0.0]
                    else:
                        levels = max(2, int(math.ceil(tilt_limit / step)) + 1)
                        tilt_values = [
                            float(v) for v in np.linspace(0.0, tilt_limit_rad, levels)
                        ]
                    for tilt in tilt_values:
                        ring_count = 1 if tilt <= 1e-9 else azimuth_count
                        for azimuth_index in range(ring_count):
                            azimuth = (
                                0.0
                                if ring_count == 1
                                else 2.0 * math.pi * float(azimuth_index) / float(ring_count)
                            )
                            jittered_tilt = tilt
                            jittered_azimuth = azimuth
                            if sigma > 0.0:
                                jittered_tilt += float(rng.normal(0.0, sigma))
                                jittered_azimuth += float(rng.normal(0.0, sigma))
                            jittered_tilt = float(
                                np.clip(jittered_tilt, 0.0, tilt_limit_rad)
                            )
                            direction = (
                                math.cos(jittered_tilt) * cluster_normal
                                + math.sin(jittered_tilt)
                                * (
                                    math.cos(jittered_azimuth) * first
                                    + math.sin(jittered_azimuth) * second
                                )
                            )
                            direction = _unit(direction)
                            eye = centroid + direction * standoff
                            quaternion = pm._look_at_quaternion(eye, centroid)
                            accepted, reason = pm._cone_accepts(
                                scene, centroid, cluster_normal, eye
                            )
                            if not accepted:
                                audit[reason] = audit.get(reason, 0) + 1
                                continue
                            reachable = getattr(scene, "reachable", None)
                            if reachable is not None and not reachable(centroid, eye):
                                audit["unreachable"] = audit.get("unreachable", 0) + 1
                                continue
                            dedup_key = tuple(
                                [round(float(v), 4) for v in eye]
                                + [round(float(v), 5) for v in quaternion]
                            )
                            if dedup_key in dedup:
                                continue
                            dedup[dedup_key] = len(candidates)
                            candidates.append(
                                FeatureCandidate(
                                    eye=eye,
                                    quaternion=tuple(float(v) for v in quaternion),
                                    target=centroid.copy(),
                                    feature_index=feature_index,
                                    cluster_index=planar_cells - 1,
                                )
                            )
    raw_count = len(candidates)
    clipped = raw_count > cap
    if clipped:
        # Fair truncation: every feature that produced candidates keeps at
        # least one slot, the remaining slots are shared proportionally to
        # how many candidates each feature produced, and within a feature the
        # kept candidates are spread evenly over the emission order.
        per_feature: Dict[int, List[int]] = {}
        for position, candidate in enumerate(candidates):
            per_feature.setdefault(int(candidate.feature_index), []).append(position)
        order = sorted(per_feature)
        allocation: Dict[int, int] = {}
        remaining = cap
        if remaining < len(order):
            picks = np.linspace(0, len(order) - 1, remaining).round().astype(int)
            kept_features = [order[int(p)] for p in picks]
            for feature_index in kept_features:
                allocation[feature_index] = 1
        else:
            for feature_index in order:
                allocation[feature_index] = 1
            remaining -= len(order)
            extra_pool = {
                feature_index: len(per_feature[feature_index]) - 1
                for feature_index in order
            }
            extra_total = sum(max(0, value) for value in extra_pool.values())
            if extra_total > 0 and remaining > 0:
                for feature_index in order:
                    share = remaining * max(0, extra_pool[feature_index]) / extra_total
                    allocation[feature_index] += int(math.floor(share))
                used = sum(allocation.values())
                for feature_index in order:
                    if used >= cap:
                        break
                    if allocation[feature_index] < len(per_feature[feature_index]):
                        allocation[feature_index] += 1
                        used += 1
        keep_indices: List[int] = []
        for feature_index in order:
            quota = allocation.get(feature_index, 0)
            positions = per_feature[feature_index]
            quota = min(quota, len(positions))
            if quota <= 0:
                continue
            if quota >= len(positions):
                chosen = list(positions)
            elif quota == 1:
                chosen = [positions[len(positions) // 2]]
            else:
                picks = np.linspace(0, len(positions) - 1, quota).round().astype(int)
                chosen = []
                for pick in picks.tolist():
                    position = positions[int(pick)]
                    if position not in chosen:
                        chosen.append(position)
            keep_indices.extend(chosen)
        keep_indices = sorted(set(keep_indices))
        candidates = [candidates[index] for index in keep_indices[:cap]]
    stats = {
        "angular_groups": int(angular_groups),
        "depth_groups": int(depth_groups),
        "planar_cells": int(planar_cells),
        "clusters": int(planar_cells),
        "raw_candidates": int(raw_count),
        "clipped_candidates": int(clipped),
    }
    return candidates, stats


# ---------------------------------------------------------------------------
# FMQ greedy viewpoint selection
# ---------------------------------------------------------------------------
def _empty_stats(
    *,
    c_thr: float,
    k_thr: float,
    lambda_f: float,
    lambda_p: float,
    max_views: int,
    auto_features: bool,
) -> Dict[str, Any]:
    return {
        "features": 0,
        "feature_feasible": 0,
        "feature_total": 0,
        "feature_reports": [],
        "auto_features": bool(auto_features),
        "candidates": 0,
        "clusters": 0,
        "angular_groups": 0,
        "depth_groups": 0,
        "planar_cells": 0,
        "probes": 0,
        "coverage_basis": "feature_points",
        "selection_steps": 0,
        "max_views": int(max_views),
        "completeness_threshold": float(c_thr),
        "uniformity_threshold": float(k_thr),
        "feature_weight": float(lambda_f),
        "point_weight": float(lambda_p),
        "depth_threshold_mm": None,
        "fmq_all_feasible": False,
        "first_event": {},
        "events": [],
    }


def plan_feature_fmq(scene: Any, options: Mapping[str, Any]) -> Any:
    """Runs the FMQ planner and returns a ``PlanResult`` via ``planning_methods``."""
    from sim import planning_methods as pm

    audit: Dict[str, int] = {}
    spacing = _as_float_option(options.get("spacing_mm", 20.0), "spacing_mm")
    max_views = _as_int_option(options.get("max_views", 24), "max_views", minimum=0)
    c_thr = _as_float_option(
        options.get("completeness_threshold", 0.80), "completeness_threshold"
    )
    k_thr = _as_float_option(
        options.get("uniformity_threshold", 0.35), "uniformity_threshold"
    )
    lambda_f = _as_float_option(options.get("feature_weight", 4.0), "feature_weight")
    lambda_p = _as_float_option(options.get("point_weight", 1.0), "point_weight")
    view_step = _as_float_option(
        options.get("view_angle_step_deg", 30.0), "view_angle_step_deg"
    )
    directions = _as_int_option(
        options.get("directions_per_cluster", 4), "directions_per_cluster", minimum=1
    )
    max_tilt = options.get("max_tilt_deg")
    max_tilt = (
        None if max_tilt is None else _as_float_option(max_tilt, "max_tilt_deg")
    )
    jitter = _as_float_option(options.get("jitter_deg", 1.5), "jitter_deg")
    seed = _as_int_option(
        options.get("seed", DEFAULT_SEED), "seed", minimum=-2**31
    )
    max_candidates = _as_int_option(
        options.get("max_candidates", 96), "max_candidates", minimum=1
    )
    depth_layer = _as_float_option(options.get("depth_layer_mm", 50.0), "depth_layer_mm")
    depth_override = options.get("depth_threshold_mm")
    max_features = _as_int_option(
        options.get("max_features", 6), "max_features", minimum=0
    )
    curvature_percentile = _as_float_option(
        options.get("curvature_percentile", 85.0), "curvature_percentile"
    )
    min_curvature_deg = _as_float_option(
        options.get("min_curvature_deg", 12.0), "min_curvature_deg"
    )
    max_points_per_feature = _as_int_option(
        options.get("max_points_per_feature", DEFAULT_MAX_FEATURE_POINTS),
        "max_points_per_feature",
        minimum=2,
    )
    cluster_radius = options.get("cluster_radius_mm")
    cluster_radius = (
        None
        if cluster_radius is None
        else _as_float_option(cluster_radius, "cluster_radius_mm")
    )

    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("spacing_mm must be positive and finite")
    if max_views < 0:
        raise ValueError("max_views must be non-negative")
    if not math.isfinite(c_thr) or not 0.0 < c_thr <= 1.0:
        raise ValueError("completeness_threshold must be in (0, 1]")
    if not math.isfinite(k_thr) or not 0.0 < k_thr <= 1.0:
        raise ValueError("uniformity_threshold must be in (0, 1]")
    if lambda_f < 0.0 or lambda_p < 0.0 or not math.isfinite(lambda_f + lambda_p):
        raise ValueError("feature_weight and point_weight must be non-negative")
    if lambda_f + lambda_p <= 0.0:
        raise ValueError("at least one of feature_weight / point_weight must be positive")
    if depth_override is not None:
        depth_override = _as_float_option(depth_override, "depth_threshold_mm")
        if not math.isfinite(depth_override) or depth_override < 0.0:
            raise ValueError("depth_threshold_mm must be non-negative and finite")
    if max_features < 0:
        raise ValueError("max_features must be non-negative")
    if not math.isfinite(curvature_percentile) or not 0.0 <= curvature_percentile <= 100.0:
        raise ValueError("curvature_percentile must be in [0, 100]")
    if not math.isfinite(min_curvature_deg) or min_curvature_deg < 0.0:
        raise ValueError("min_curvature_deg must be non-negative and finite")
    if max_points_per_feature < 2:
        raise ValueError("max_points_per_feature must be at least 2")
    if cluster_radius is not None:
        if not math.isfinite(cluster_radius) or cluster_radius <= 0.0:
            raise ValueError("cluster_radius_mm must be positive and finite")

    explicit = list(getattr(scene, "features", ()) or ())
    auto_features = not bool(explicit)
    if explicit:
        features = [
            item if isinstance(item, FeatureRegion) else FeatureRegion.from_mapping(item)
            for item in explicit
        ]
    else:
        features = extract_feature_regions(
            scene.surface,
            spacing_mm=spacing,
            max_features=max_features,
            max_points_per_feature=max_points_per_feature,
            curvature_percentile=curvature_percentile,
            min_curvature_deg=min_curvature_deg,
            depth_threshold_mm=0.0 if depth_override is None else depth_override,
            cluster_radius_mm=cluster_radius,
        )
    if not features:
        return pm._finalise(
            "feature_fmq",
            [],
            0.0,
            audit,
            _empty_stats(
                c_thr=c_thr,
                k_thr=k_thr,
                lambda_f=lambda_f,
                lambda_p=lambda_p,
                max_views=max_views,
                auto_features=auto_features,
            ),
        )

    candidates, candidate_stats = generate_feature_candidates(
        scene,
        features,
        spacing_mm=spacing,
        view_angle_step_deg=view_step,
        directions_per_cluster=directions,
        max_tilt_deg=None if max_tilt is None else float(max_tilt),
        jitter_deg=jitter,
        seed=seed,
        max_candidates=max_candidates,
        depth_layer_mm=depth_layer,
        audit=audit,
    )

    thresholds = [
        float(feature.depth_threshold_mm) if depth_override is None else depth_override
        for feature in features
    ]
    offsets: List[Tuple[int, int]] = []
    cursor = 0
    point_blocks: List[np.ndarray] = []
    normal_blocks: List[np.ndarray] = []
    inward_blocks: List[np.ndarray] = []
    for feature in features:
        offsets.append((cursor, cursor + len(feature)))
        cursor += len(feature)
        point_blocks.append(feature.points)
        normal_blocks.append(feature.normals)
        inward_blocks.append(feature.inward_normals)
    points_all = (
        np.vstack(point_blocks) if point_blocks else np.zeros((0, 3), dtype=float)
    )
    normals_all = (
        np.vstack(normal_blocks) if normal_blocks else np.zeros((0, 3), dtype=float)
    )
    inward_all = (
        np.vstack(inward_blocks) if inward_blocks else np.zeros((0, 3), dtype=float)
    )
    total_points = int(len(points_all))
    aux_check = np.zeros(total_points, dtype=bool)
    for index, (start, stop) in enumerate(offsets):
        if thresholds[index] > 0.0:
            aux_check[start:stop] = True
    aux_points = points_all + np.repeat(
        np.asarray(thresholds, dtype=float),
        [stop - start for start, stop in offsets],
    )[:, None] * inward_all

    base_stats = {
        "features": len(features),
        "feature_total": len(features),
        "auto_features": auto_features,
        "candidates": len(candidates),
        "clusters": int(candidate_stats.get("clusters", 0)),
        "angular_groups": int(candidate_stats.get("angular_groups", 0)),
        "depth_groups": int(candidate_stats.get("depth_groups", 0)),
        "planar_cells": int(candidate_stats.get("planar_cells", 0)),
        "probes": total_points,
        "coverage_basis": "feature_points",
        "selection_steps": 0,
        "max_views": max_views,
        "completeness_threshold": c_thr,
        "uniformity_threshold": k_thr,
        "feature_weight": lambda_f,
        "point_weight": lambda_p,
        "depth_threshold_mm": None if depth_override is None else depth_override,
        "fmq_all_feasible": False,
        "first_event": {},
        "events": [],
    }

    measurable = np.zeros((len(candidates), total_points), dtype=bool)
    if len(candidates) and total_points:
        size = pm._raster_size(scene)
        for index, candidate in enumerate(candidates):
            depth = pm._depth_buffer(scene, candidate.eye, candidate.quaternion, size)
            nominal_ok = _points_in_cone(
                scene,
                candidate.eye,
                candidate.quaternion,
                points_all,
                normals_all,
            ) & pm._visible_mask(
                points_all,
                candidate.eye,
                candidate.quaternion,
                depth,
                scene.cone,
            )
            if np.any(aux_check):
                aux_ok = _points_in_cone(
                    scene,
                    candidate.eye,
                    candidate.quaternion,
                    aux_points,
                    normals_all,
                ) & _visible_through(
                    aux_points,
                    candidate.eye,
                    candidate.quaternion,
                    depth,
                    scene.cone,
                )
                measurable[index] = nominal_ok & (~aux_check | aux_ok)
            else:
                measurable[index] = nominal_ok

    closed_flags = [bool(feature.closed) for feature in features]

    def feasibility(covered_mask: np.ndarray) -> List[bool]:
        flags = []
        for (start, stop), is_closed in zip(offsets, closed_flags):
            metrics = feature_metrics(
                covered_mask[start:stop],
                closed=is_closed,
                completeness_threshold=c_thr,
                uniformity_threshold=k_thr,
            )
            flags.append(bool(metrics["feasible"]))
        return flags

    covered = np.zeros(total_points, dtype=bool)
    selected: List[int] = []
    selected_mask = np.zeros(len(candidates), dtype=bool)
    events: List[Dict[str, Any]] = []
    while len(selected) < max_views and len(candidates):
        current_flags = feasibility(covered)
        if all(current_flags):
            break
        best_index = -1
        best_score = -1.0
        best_feature_gain = 0
        best_point_gain = 0
        for index in range(len(candidates)):
            if selected_mask[index]:
                continue
            candidate_mask = covered | measurable[index]
            point_gain = int(np.count_nonzero(candidate_mask & ~covered))
            if point_gain <= 0:
                continue
            feature_gain = 0
            for feature_index, (start, stop) in enumerate(offsets):
                if current_flags[feature_index]:
                    continue
                metrics = feature_metrics(
                    candidate_mask[start:stop],
                    closed=closed_flags[feature_index],
                    completeness_threshold=c_thr,
                    uniformity_threshold=k_thr,
                )
                if metrics["feasible"]:
                    feature_gain += 1
            score = lambda_f * float(feature_gain) + lambda_p * float(point_gain)
            if score > best_score + 1e-12:
                best_index = index
                best_score = float(score)
                best_feature_gain = feature_gain
                best_point_gain = point_gain
        if best_index < 0:
            break
        selected.append(best_index)
        selected_mask[best_index] = True
        covered |= measurable[best_index]
        event = {
            "step": len(events) + 1,
            "candidate": int(best_index),
            "feature_gain": int(best_feature_gain),
            "point_gain": int(best_point_gain),
            "score": round(float(best_score), 6),
            "view_position_mm": [
                round(float(v), 3) for v in candidates[best_index].eye
            ],
        }
        events.append(event)

    reports: List[Dict[str, Any]] = []
    feasible_count = 0
    for feature_index, ((start, stop), feature) in enumerate(zip(offsets, features)):
        metrics = feature_metrics(
            covered[start:stop],
            closed=closed_flags[feature_index],
            completeness_threshold=c_thr,
            uniformity_threshold=k_thr,
        )
        reports.append(
            {
                "id": feature.feature_id or f"feature-{feature_index}",
                "kind": feature.kind,
                "closed": bool(closed_flags[feature_index]),
                "points": int(stop - start),
                "measurable": int(metrics["measurable"]),
                "completeness": round(float(metrics["completeness"]), 6),
                "uniformity": round(float(metrics["uniformity"]), 6),
                "feasible": bool(metrics["feasible"]),
                "depth_threshold_mm": round(float(thresholds[feature_index]), 3),
            }
        )
        feasible_count += int(bool(metrics["feasible"]))

    coverage = float(covered.mean()) if total_points else 0.0
    event_by_candidate = {int(event["candidate"]): event for event in events}
    stations = []
    for index in selected:
        candidate = candidates[index]
        event = event_by_candidate.get(index, {})
        stations.append(
            (
                candidate.eye,
                tuple(float(v) for v in candidate.quaternion),
                candidate.target,
                float(event.get("score", 0.0)),
                int(event.get("point_gain", 0)),
            )
        )
    stats = dict(base_stats)
    stats.update(
        {
            "feature_feasible": int(feasible_count),
            "feature_reports": reports,
            "selection_steps": int(len(selected)),
            "fmq_all_feasible": bool(feasible_count == len(features)),
            "first_event": events[0] if events else {},
            "events": events,
        }
    )
    return pm._finalise("feature_fmq", stations, coverage, audit, stats)
