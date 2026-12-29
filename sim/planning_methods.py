# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Switchable viewpoint-planning methods for robotic 3D scanning.

The kernel planner owns trajectory/IK/collision; this module is the *viewpoint
front-end* that decides where to look and in which order.  Different literature
families answer that question differently, and a measuring cell wants to compare
them on its own part, so every method is registered under a name and shares one
``PlanningScene -> PlanResult`` contract.

Implemented methods (survey sheet "机械臂扫描规划"):

``normal_raster``
    Uniform normal-aligned raster.  The industrial baseline: feature-agnostic,
    dense, predictable (cf. *Feature-Aware Bidirectional Raster Path Planning*).

``visibility_cone``
    Per-probe visibility cone (incidence, FOV, depth of field, occlusion) plus
    greedy set cover -- 可视性锥 + 区域生长聚类 + 覆盖贪心
    (北京理工大学学报 2026), and GSD/k-coverage constraints
    (*Ground Sample Distance Constrained k-Coverage Viewpoint Planning*).

``nbv``
    Greedy next-best-view: each step maximises newly covered area weighted by
    measurement quality (GSD/incidence) minus travel cost
    (*Robot-Assisted Multiview Collaborative Measurement and Planning*).

``feature_density``
    Curvature-adaptive spacing: fine sampling on high-curvature features,
    coarse on flat regions (*Feature-Aware Bidirectional Raster Path Planning*).

``gs_nbv``
    Next-best-view scored by *rendering* a 3D Gaussian-splat field (alpha +
    splat depth decide visibility) instead of ray tests
    (*Informative Object-centric NBV for 3DGS*, *AGILE-GS*).  The field is built
    from the CAD mesh by :func:`sim.gsplat_scene.splat_from_mesh`, so a
    reconstructed splat can replace it without touching this module.

``gain_frontier``
    IntelX-style local coverage-gain frontier
    (Dosi et al., arXiv:2612.40651, MIT): estimate the *new* probe coverage of
    every candidate view from the visibility matrix, clear the most
    constrained uncovered branch first (``weakest-first``) and aim each next
    view at that branch's local centroid while scoring gain against travel.
    Probes no candidate can measure are reported as explicit ``undecidable``
    blind spots (:mod:`sim.scan_verdict`) instead of being folded into a
    generic uncovered count.

``feature_fmq``
    Feature-oriented measurement-quality planning
    (*Feature-oriented automatic viewpoint planning for structured-light 3D
    measurement*, Zhang et al., Optics & Laser Technology 203, 2026): cluster
    feature contours, generate candidates on a cone around each cluster
    normal, test nominal + depth-offset measurability, and greedily satisfy
    contour completeness / KS uniformity per feature.

``degeneracy_nbv``
    Degeneracy-aware next-best-view planning
    (*Visibility-Constrained Model-Based Point Cloud Registration With
    Degeneracy-Aware View Planning*, Yang et al., IEEE TVCG 32(12), 2026):
    score candidate views by novel visibility, D-optimal information gain and
    worst-mode observability gain while penalising motion; stop adding views
    once the pose is reliable or no candidate can repair the degenerate modes.

Everything is pure NumPy and deterministic (fixed seeds, stable tie-breaking);
occlusion is evaluated with one coarse depth buffer per candidate, which keeps
a 60-view plan in the tens of milliseconds instead of thousands of ray casts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from sim import (
    camera_sim,
    degeneracy_view,
    feature_viewpoint,
    gsplat_scene,
    scan_verdict,
    viewpoint_sampling,
)

__all__ = [
    "ScanCone",
    "SurfaceModel",
    "PlanningScene",
    "Viewpoint",
    "PlanResult",
    "PLANNING_METHODS",
    "METHOD_LABELS",
    "available_methods",
    "plan",
    "compare_methods",
    "audit_views",
]

#: Names accepted by :func:`plan`, in menu order.
PLANNING_METHODS: Tuple[str, ...] = (
    "normal_raster",
    "visibility_cone",
    "nbv",
    "feature_density",
    "gs_nbv",
    "gain_frontier",
    "feature_fmq",
    "degeneracy_nbv",
)

#: Human-readable labels for the Studio combo.
METHOD_LABELS: Dict[str, str] = {
    "normal_raster": "法向光栅（基线）",
    "visibility_cone": "可视性锥 + 覆盖贪心",
    "nbv": "贪心 NBV（增益/行程）",
    "feature_density": "特征自适应密度",
    "gs_nbv": "3DGS 辐射场 NBV",
    "gain_frontier": "覆盖增益前沿（weakest-first）",
    "feature_fmq": "特征测量质量（FMQ）",
    "degeneracy_nbv": "退化感知 NBV（可观性）",
}

#: Background sentinel of the coarse depth buffer (same as camera_sim).
_BACKGROUND = 1.0


def available_methods() -> List[Dict[str, str]]:
    """``[{name, label}]`` for every registered method."""
    return [{"name": name, "label": METHOD_LABELS.get(name, name)} for name in PLANNING_METHODS]


# ---------------------------------------------------------------------------
# Scene / sensor description
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ScanCone:
    """The measurement cone a structured-light head really needs."""

    fov_width_deg: float = 45.0
    fov_height_deg: float = 30.0
    working_distance_mm: float = 500.0
    dof_min_mm: float = 350.0
    dof_max_mm: float = 650.0
    max_incidence_deg: float = 45.0
    detector_width_px: int = 2048
    max_gsd_mm: float = 0.6

    @classmethod
    def from_params(cls, params: Any, **overrides: Any) -> "ScanCone":
        """Builds a cone from the kernel sensor-parameter object."""
        from sim import scan_coverage

        geometry = scan_coverage.sensor_geometry(params)
        if geometry is None:
            return cls(**overrides)
        values = dict(
            fov_width_deg=float(geometry.fov_width_deg),
            fov_height_deg=float(geometry.fov_height_deg),
            working_distance_mm=float(geometry.working_distance_mm),
            dof_min_mm=float(geometry.dof_min_mm),
            dof_max_mm=float(geometry.dof_max_mm),
        )
        values.update(overrides)
        return cls(**values)

    def standoff_mm(self) -> float:
        value = float(self.working_distance_mm)
        if value <= 0.0 or not math.isfinite(value):
            value = max(1.0, math.sqrt(max(1.0, self.dof_min_mm * self.dof_max_mm)))
        return value

    def gsd_mm(self, distance_mm: float) -> float:
        """Ground sample distance in part coordinates (mm per pixel)."""
        distance = max(1e-6, float(distance_mm))
        width_mm = 2.0 * distance * math.tan(math.radians(self.fov_width_deg) * 0.5)
        return width_mm / max(1, int(self.detector_width_px))

    def inside_dof(self, distance_mm: float) -> bool:
        low = float(self.dof_min_mm)
        high = float(self.dof_max_mm)
        if high <= low:
            centre = self.standoff_mm()
            low, high = centre * 0.6, centre * 1.4
        return low <= float(distance_mm) <= high

    def raster_vertical_fov(self) -> float:
        """Vertical FOV the depth rasteriser is asked for (``camera_sim``)."""
        return max(1e-3, float(self.fov_height_deg))


@dataclass
class SurfaceModel:
    """Triangulated part with area-weighted normals."""

    vertices: np.ndarray
    triangles: np.ndarray
    normals: np.ndarray

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=float).reshape(-1, 3)
        self.triangles = np.asarray(self.triangles, dtype=int).reshape(-1, 3)
        candidates = np.asarray(self.normals, dtype=float).reshape(-1, 3)
        if len(candidates) != len(self.vertices):
            candidates = _vertex_normals(self.vertices, self.triangles)
        lengths = np.linalg.norm(candidates, axis=1)
        self.normals = np.divide(
            candidates, np.where(lengths > 1e-12, lengths, 1.0)[:, None],
            out=np.zeros_like(candidates), where=lengths[:, None] > 1e-12,
        )

    @classmethod
    def from_mapping(cls, mesh: Mapping[str, Any]) -> "SurfaceModel":
        return cls(
            np.asarray(mesh.get("vertices") or [], dtype=float).reshape(-1, 3),
            np.asarray(mesh.get("triangles") or [], dtype=int).reshape(-1, 3),
            np.zeros((0, 3)),
        )

    def __len__(self) -> int:
        return len(self.vertices)

    # -- sampling --------------------------------------------------------
    def sample(self, spacing_mm: float, limit: int = 600) -> Tuple[np.ndarray, np.ndarray]:
        """Vertex lattice thinned to ``spacing_mm`` (deterministic order).

        An imported STL is already tessellated at the feature scale, so its
        vertices are the cheapest honest sampling frame.  The voxel thinning
        keeps a dense CAD tessellation from exploding the candidate count, and
        ``limit`` bounds the deterministic subset used by the greedy solvers.
        """
        if len(self.vertices) == 0:
            return np.zeros((0, 3)), np.zeros((0, 3))
        spacing = max(1e-3, float(spacing_mm))
        keys = np.floor(self.vertices / spacing).astype(np.int64)
        _, unique = np.unique(keys, axis=0, return_index=True)
        unique = np.sort(unique)
        if len(unique) > int(limit):
            unique = unique[np.linspace(0, len(unique) - 1, int(limit)).astype(int)]
        return self.vertices[unique], self.normals[unique]

    def curvature(self) -> np.ndarray:
        """Per-vertex normal disagreement with its closest neighbours.

        Topology-free on purpose: a folded sheet built from two triangle sets
        shares no vertices at the crease, so a one-ring measure would report a
        perfectly flat part.  Distance-based neighbours see the fold.
        """
        if len(self.vertices) == 0:
            return np.zeros(0)
        points = self.vertices
        normals = self.normals
        count = len(points)
        total = np.zeros(count)
        neighbours = min(8, count - 1)
        if neighbours <= 0:
            return total
        # Brute force is fine: sampling caps the field at a few hundred rows.
        chunk = 256
        for start in range(0, count, chunk):
            block = points[start:start + chunk]
            distances = np.linalg.norm(block[:, None, :] - points[None, :, :], axis=2)
            rows = np.arange(len(block))
            distances[rows, start + rows] = np.inf  # never compare a vertex with itself
            order = np.argsort(distances, axis=1)[:, :neighbours]
            dot = np.einsum("ijk,ik->ij", normals[order], normals[start:start + chunk])
            total[start:start + chunk] = np.mean(
                np.arccos(np.clip(dot, -1.0, 1.0)), axis=1
            )
        return total


def _vertex_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals (degenerate rows fall back to +Z)."""
    normals = np.zeros_like(vertices)
    if len(triangles) == 0:
        normals[:, 2] = 1.0
        return normals
    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]
    face = np.cross(b - a, c - a)
    for corner in range(3):
        np.add.at(normals, triangles[:, corner], face)
    lengths = np.linalg.norm(normals, axis=1)
    flat = lengths < 1e-12
    normals[flat] = np.array([0.0, 0.0, 1.0])
    lengths = np.where(flat, 1.0, lengths)
    return normals / lengths[:, None]


@dataclass
class PlanningScene:
    """Everything a method is allowed to know about the cell."""

    surface: SurfaceModel
    cone: ScanCone = field(default_factory=ScanCone)
    #: Optional reachability test applied to every candidate (IK/C-space).
    reachable: Optional[Callable[[np.ndarray, np.ndarray], bool]] = None
    #: Radiance field for ``gs_nbv``; built from the mesh when omitted.
    splat: Optional[gsplat_scene.GaussianSplatScene] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    #: Optional explicit feature contours for ``feature_fmq`` (FeatureRegion-like).
    features: Tuple[Any, ...] = ()

    def occluder(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.surface.vertices, self.surface.triangles

    def splat_field(self, spacing_mm: float = 8.0) -> gsplat_scene.GaussianSplatScene:
        if self.splat is None or len(self.splat) == 0:
            self.splat = gsplat_scene.splat_from_mesh(
                self.surface.vertices, self.surface.triangles, spacing_mm=spacing_mm
            )
        return self.splat


@dataclass(frozen=True)
class Viewpoint:
    """One measurement station candidate."""

    position_mm: Tuple[float, float, float]
    quaternion_wxyz: Tuple[float, float, float, float]
    target_mm: Tuple[float, float, float]
    score: float = 0.0
    gain: int = 0

    def as_camera(self, fov_deg: float = 60.0) -> Dict[str, Any]:
        return {
            "position_mm": [float(v) for v in self.position_mm],
            "quaternion_wxyz": [float(v) for v in self.quaternion_wxyz],
            "fov_deg": float(fov_deg),
        }

    def to_payload(self) -> Dict[str, Any]:
        return {
            "position_mm": [float(v) for v in self.position_mm],
            "quaternion_wxyz": [float(v) for v in self.quaternion_wxyz],
            "target_mm": [float(v) for v in self.target_mm],
            "score": float(self.score),
            "gain": int(self.gain),
        }


@dataclass
class PlanResult:
    method: str
    viewpoints: List[Viewpoint]
    coverage_fraction: float
    path_length_mm: float
    audit: Dict[str, int]
    stats: Dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "label": METHOD_LABELS.get(self.method, self.method),
            "count": len(self.viewpoints),
            "coverage_fraction": float(self.coverage_fraction),
            "path_length_mm": float(self.path_length_mm),
            "audit": dict(self.audit),
            "stats": dict(self.stats),
            "viewpoints": [view.to_payload() for view in self.viewpoints],
        }


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _look_at_quaternion(eye: np.ndarray, target: np.ndarray) -> Tuple[float, ...]:
    """Camera quaternion whose local ``-Z`` points from ``eye`` to ``target``."""
    forward = np.asarray(target, dtype=float) - eye
    norm = float(np.linalg.norm(forward))
    if norm < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    z_axis = -forward / norm  # camera +Z points backwards
    up = np.array([0.0, 0.0, 1.0])
    # Looking straight down/up makes the world-up reference degenerate; +Y is
    # then the honest reference and keeps the roll at zero (identity for a
    # straight-down view), so a station's yaw stays predictable.
    reference = up if abs(float(np.dot(-z_axis, up))) < 0.99 else np.array([0.0, 1.0, 0.0])
    right = np.cross(reference, z_axis)
    right_norm = float(np.linalg.norm(right))
    if right_norm < 1e-9:
        right = np.array([1.0, 0.0, 0.0])
        right_norm = 1.0
    right = right / right_norm
    true_up = np.cross(z_axis, right)
    matrix = np.column_stack([right, true_up, z_axis])
    return tuple(float(v) for v in gsplat_scene._matrix_quaternion(matrix))


def _rotation(quaternion: Sequence[float]) -> np.ndarray:
    return gsplat_scene._quaternion_matrix(quaternion)


def _camera_pose(eye: np.ndarray, quaternion: Sequence[float], fov_deg: float) -> Dict[str, Any]:
    return {
        "position_mm": [float(v) for v in eye],
        "quaternion_wxyz": [float(v) for v in quaternion],
        "fov_deg": float(fov_deg),
    }


def _cone_accepts(
    scene: PlanningScene, point: np.ndarray, normal: np.ndarray, eye: np.ndarray
) -> Tuple[bool, str]:
    """Visibility-cone test for one surface point seen from ``eye``."""
    offset = eye - point
    distance = float(np.linalg.norm(offset))
    if distance < 1e-6:
        return False, "distance"
    view = offset / distance
    if not scene.cone.inside_dof(distance):
        return False, "dof"
    incidence = math.degrees(math.acos(float(np.clip(normal @ view, -1.0, 1.0))))
    if incidence > scene.cone.max_incidence_deg:
        return False, "incidence"
    if scene.cone.gsd_mm(distance) > scene.cone.max_gsd_mm:
        return False, "gsd"
    quaternion = _look_at_quaternion(eye, point)
    rotation = _rotation(quaternion)
    local = rotation.T @ (point - eye)
    depth = -float(local[2])
    if depth <= 1e-6:
        return False, "fov"
    half_w = math.tan(math.radians(scene.cone.fov_width_deg) * 0.5)
    half_h = math.tan(math.radians(scene.cone.fov_height_deg) * 0.5)
    if abs(float(local[0]) / depth) > half_w or abs(float(local[1]) / depth) > half_h:
        return False, "fov"
    return True, "ok"


# ---------------------------------------------------------------------------
# Depth-buffer visibility (one raster per candidate, then vectorised sampling)
# ---------------------------------------------------------------------------
def _raster_size(scene: PlanningScene, width: int = 128) -> Tuple[int, int]:
    aspect = math.tan(math.radians(scene.cone.fov_width_deg) * 0.5) / max(
        1e-6, math.tan(math.radians(scene.cone.fov_height_deg) * 0.5)
    )
    return int(width), max(24, int(round(width / max(0.2, aspect))))


def _depth_buffer(
    scene: PlanningScene, eye: np.ndarray, quaternion: Sequence[float], size: Tuple[int, int]
) -> np.ndarray:
    vertices, triangles = scene.occluder()
    if len(triangles) == 0:
        return np.zeros((size[1], size[0]))
    try:
        depth = camera_sim.depth_from_geometry(
            {"vertices": vertices, "triangles": triangles}, {},
            _camera_pose(eye, quaternion, scene.cone.raster_vertical_fov()),
            scene.cone.raster_vertical_fov(), size[0], size[1],
        )
        return np.asarray(depth, dtype=float).reshape(size[1], size[0])
    except Exception:  # pragma: no cover - rasteriser failure must not stop planning
        return np.zeros((size[1], size[0]))


def _visible_mask(
    probes: np.ndarray,
    eye: np.ndarray,
    quaternion: Sequence[float],
    depth: np.ndarray,
    cone: ScanCone,
) -> np.ndarray:
    """True where the probe is the first surface the camera sees."""
    height, width = depth.shape
    rotation = _rotation(quaternion)
    local = (probes - eye) @ rotation
    depth_values = -local[:, 2]
    # Depth-buffer sensitivity: ``camera_sim`` derives the focal length from the
    # *height* (vertical FOV), so the pixel mapping must do the same here.
    fx = 0.5 * height / math.tan(math.radians(cone.raster_vertical_fov()) * 0.5)
    fy = fx
    u = (0.5 * width + fx * local[:, 0] / np.maximum(depth_values, 1e-9)).astype(int)
    v = (0.5 * height - fy * local[:, 1] / np.maximum(depth_values, 1e-9)).astype(int)
    inside = (depth_values > 1e-3) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    visible = np.zeros(len(probes), dtype=bool)
    if not np.any(inside):
        return visible
    # A silhouette vertex can miss the raster footprint by one pixel: accept
    # it when any neighbour in a 3x3 window carries its depth.  Without the
    # dilation every edge point of a flat plate read as "occluded".
    best = np.full(len(probes), np.inf)
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            uu = np.clip(u + du, 0, width - 1)
            vv = np.clip(v + dv, 0, height - 1)
            sampled = depth[vv, uu]
            candidate = np.where(sampled > _BACKGROUND, np.abs(sampled - depth_values), np.inf)
            best = np.minimum(best, candidate)
    tolerance = np.maximum(2.0, depth_values * 0.01)
    visible[inside] = best[inside] <= tolerance[inside]
    return visible


def _station_for(
    point: np.ndarray, normal: np.ndarray, cone: ScanCone
) -> Tuple[np.ndarray, Tuple[float, ...]]:
    eye = point + normal * cone.standoff_mm()
    return eye, _look_at_quaternion(eye, point)


def _raster_stations(
    scene: PlanningScene, spacing_mm: float, audit: Dict[str, int]
) -> List[Tuple[np.ndarray, Tuple[float, ...], np.ndarray]]:
    """Normal-aligned stations that pass the cone test and are not occluded."""
    points, normals = scene.surface.sample(spacing_mm)
    size = _raster_size(scene)
    stations: List[Tuple[np.ndarray, Tuple[float, ...], np.ndarray]] = []
    for point, normal in zip(points, normals):
        eye, quaternion = _station_for(point, normal, scene.cone)
        accepted, reason = _cone_accepts(scene, point, normal, eye)
        if not accepted:
            audit[reason] = audit.get(reason, 0) + 1
            continue
        if scene.reachable is not None and not scene.reachable(point, eye):
            audit["unreachable"] = audit.get("unreachable", 0) + 1
            continue
        depth = _depth_buffer(scene, eye, quaternion, size)
        if not bool(_visible_mask(point[None, :], eye, quaternion, depth, scene.cone)[0]):
            audit["occluded"] = audit.get("occluded", 0) + 1
            continue
        stations.append((eye, quaternion, point))
    return stations


def _visibility_matrix(
    scene: PlanningScene,
    stations: Sequence[Tuple[np.ndarray, Tuple[float, ...], np.ndarray]],
    probes: np.ndarray,
    normals: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """``(visible[Nc, Np], quality[Nc])`` from one depth raster per station."""
    size = _raster_size(scene)
    matrix = np.zeros((len(stations), len(probes)), dtype=bool)
    quality = np.zeros(len(stations))
    for index, (eye, quaternion, _target) in enumerate(stations):
        # Incidence is measured against the direction *towards* the camera.
        offset = eye - probes
        distance = np.linalg.norm(offset, axis=1)
        view = offset / np.maximum(distance, 1e-9)[:, None]
        incidence = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", normals, view), -1, 1)))
        facing = incidence <= scene.cone.max_incidence_deg
        depth = _depth_buffer(scene, eye, quaternion, size)
        visible = _visible_mask(probes, eye, quaternion, depth, scene.cone) & facing
        matrix[index] = visible
        quality[index] = (
            float(np.mean(np.cos(np.radians(incidence[visible])))) if np.any(visible) else 0.05
        )
    return matrix, quality


def _order_viewpoints(positions: Sequence[np.ndarray]) -> Tuple[List[int], float]:
    """Nearest-neighbour + 2-opt open path; deterministic and dependency-free."""
    if len(positions) <= 1:
        return list(range(len(positions))), 0.0
    points = np.asarray(positions, dtype=float)
    remaining = set(range(len(points)))
    order = [0]
    remaining.discard(0)
    while remaining:
        last = points[order[-1]]
        nearest = min(remaining, key=lambda i: (float(np.linalg.norm(points[i] - last)), i))
        order.append(nearest)
        remaining.discard(nearest)
    improved = True
    while improved:
        improved = False
        for i in range(len(order) - 1):
            for j in range(i + 2, len(order)):
                a, b = order[i], order[i + 1]
                c, d = order[j], order[(j + 1) % len(order)]
                current = np.linalg.norm(points[a] - points[b]) + np.linalg.norm(points[c] - points[d])
                swapped = np.linalg.norm(points[a] - points[c]) + np.linalg.norm(points[b] - points[d])
                if swapped + 1e-9 < current:
                    order[i + 1:j + 1] = reversed(order[i + 1:j + 1])
                    improved = True
    length = sum(
        float(np.linalg.norm(points[order[k]] - points[order[k + 1]])) for k in range(len(order) - 1)
    )
    return order, length


def _finalise(
    method: str,
    stations: List[Tuple[np.ndarray, Tuple[float, ...], np.ndarray, float, int]],
    coverage: float,
    audit: Dict[str, int],
    stats: Dict[str, Any],
) -> PlanResult:
    order, length = _order_viewpoints([item[0] for item in stations])
    viewpoints = [
        Viewpoint(
            position_mm=tuple(float(v) for v in stations[index][0]),
            quaternion_wxyz=tuple(float(v) for v in stations[index][1]),
            target_mm=tuple(float(v) for v in stations[index][2]),
            score=float(stations[index][3]),
            gain=int(stations[index][4]),
        )
        for index in order
    ]
    return PlanResult(method, viewpoints, float(coverage), float(length), audit, stats)


def _plain(stations: Sequence[Tuple[np.ndarray, Tuple[float, ...], np.ndarray]]):
    return [(eye, quat, target, 1.0, 1) for eye, quat, target in stations]


def _coverage(scene: PlanningScene, stations, probes, normals) -> float:
    if len(probes) == 0:
        return 1.0
    if not stations:
        return 0.0
    matrix, _quality = _visibility_matrix(scene, stations, probes, normals)
    return float(np.mean(np.any(matrix, axis=0))) if len(matrix) else 0.0


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------
def _plan_normal_raster(scene: PlanningScene, options: Mapping[str, Any]) -> PlanResult:
    audit: Dict[str, int] = {}
    spacing = float(options.get("spacing_mm", 25.0))
    stations = _raster_stations(scene, spacing, audit)
    probes, normals = scene.surface.sample(spacing)
    covered = _coverage(scene, stations, probes, normals)
    return _finalise("normal_raster", _plain(stations), covered, audit,
                     {"spacing_mm": spacing, "probes": int(len(probes))})


def _plan_visibility_cone(scene: PlanningScene, options: Mapping[str, Any]) -> PlanResult:
    audit: Dict[str, int] = {}
    spacing = float(options.get("spacing_mm", 20.0))
    target = float(options.get("target_fraction", 0.98))
    stations = _raster_stations(scene, spacing, audit)
    probes, normals = scene.surface.sample(spacing)
    if not stations or len(probes) == 0:
        return _finalise("visibility_cone", [], 0.0, audit, {"candidates": len(stations)})
    matrix, _quality = _visibility_matrix(scene, stations, probes, normals)
    cover = viewpoint_sampling.greedy_set_cover(matrix, target_fraction=target)
    selected = [stations[index] for index in cover.selected]
    return _finalise(
        "visibility_cone", _plain(selected), cover.covered_fraction, audit,
        {"candidates": len(stations), "probes": int(len(probes)),
         "set_cover_steps": int(cover.steps)},
    )


def _plan_nbv(scene: PlanningScene, options: Mapping[str, Any]) -> PlanResult:
    audit: Dict[str, int] = {}
    spacing = float(options.get("spacing_mm", 20.0))
    target = float(options.get("target_fraction", 0.97))
    travel_weight = float(options.get("travel_weight", 0.02))
    max_views = int(options.get("max_views", 32))
    candidates = _raster_stations(scene, spacing, audit)
    probes, normals = scene.surface.sample(spacing)
    if not candidates or len(probes) == 0:
        return _finalise("nbv", [], 0.0, audit, {"candidates": len(candidates)})
    matrix, quality = _visibility_matrix(scene, candidates, probes, normals)
    positions = np.asarray([item[0] for item in candidates], dtype=float)
    covered = np.zeros(len(probes), dtype=bool)
    selected: List[int] = []
    position = positions.mean(axis=0)
    while len(selected) < max_views:
        remaining = np.flatnonzero(~covered)
        if len(remaining) == 0:
            break
        gain = np.count_nonzero(matrix[:, remaining], axis=1)
        if not np.any(gain > 0):
            break
        travel = np.linalg.norm(positions - position, axis=1)
        scores = (gain * quality) / (1.0 + travel_weight * travel)
        scores[gain == 0] = -1.0
        best = int(np.argmax(scores))
        if scores[best] <= 0.0:
            break
        selected.append(best)
        covered |= matrix[best]
        position = positions[best]
        if float(np.count_nonzero(covered)) / len(probes) >= target:
            break
    stations = [
        (candidates[i][0], candidates[i][1], candidates[i][2],
         float(quality[i]), int(np.count_nonzero(matrix[i])))
        for i in selected
    ]
    fraction = float(np.count_nonzero(covered) / len(probes))
    return _finalise("nbv", stations, fraction, audit,
                     {"candidates": len(candidates), "probes": int(len(probes)),
                      "target_fraction": target})


def _plan_feature_density(scene: PlanningScene, options: Mapping[str, Any]) -> PlanResult:
    audit: Dict[str, int] = {}
    base = float(options.get("spacing_mm", 25.0))
    finest = float(options.get("min_spacing_mm", max(3.0, base * 0.35)))
    curvature = scene.surface.curvature()
    if len(scene.surface.vertices) == 0:
        return _finalise("feature_density", [], 0.0, audit, {"spacing_mm": base})
    peak = float(np.percentile(curvature, 95)) if len(curvature) else 0.0
    weights = curvature / peak if peak > 1e-9 else np.zeros(len(curvature))
    weights = np.clip(weights, 0.0, 1.0)

    # Features are placed first, so the greedy thinning can never discard a
    # crease in favour of a flat neighbour that happened to come earlier.
    accepted: List[np.ndarray] = []
    accepted_normals: List[np.ndarray] = []
    radii: List[float] = []
    curvature_hits = 0
    for index in np.argsort(-weights, kind="stable"):
        point = scene.surface.vertices[index]
        normal = scene.surface.normals[index]
        weight = float(weights[index])
        radius = finest + (base - finest) * (1.0 - weight)
        if accepted:
            distances = np.linalg.norm(np.asarray(accepted) - point, axis=1)
            if np.any(distances < 0.5 * np.maximum(radius, np.asarray(radii))):
                continue
        accepted.append(point)
        accepted_normals.append(normal)
        radii.append(radius)
        if weight < 0.5:
            continue
        curvature_hits += 1
        # A feature gets a second look from an oblique tangent so a groove or
        # edge is not skipped between lattice cells.
        tangent = np.cross(normal, np.array([0.0, 0.0, 1.0]))
        norm_t = float(np.linalg.norm(tangent))
        if norm_t < 1e-6:
            continue
        tangent /= norm_t
        for sign in (-1.0, 1.0):
            accepted.append(point + sign * tangent * radius * 0.5)
            accepted_normals.append(normal)
            radii.append(radius)
    size = _raster_size(scene)
    stations: List[Tuple[np.ndarray, Tuple[float, ...], np.ndarray]] = []
    for point, normal in zip(accepted, accepted_normals):
        eye, quaternion = _station_for(point, normal, scene.cone)
        accepted_cone, reason = _cone_accepts(scene, point, normal, eye)
        if not accepted_cone:
            audit[reason] = audit.get(reason, 0) + 1
            continue
        if not bool(_visible_mask(point[None, :], eye, quaternion,
                                  _depth_buffer(scene, eye, quaternion, size), scene.cone)[0]):
            audit["occluded"] = audit.get("occluded", 0) + 1
            continue
        stations.append((eye, quaternion, point))
    probes, probe_normals = scene.surface.sample(base)
    covered = _coverage(scene, stations, probes, probe_normals)
    return _finalise("feature_density", _plain(stations), covered, audit,
                     {"spacing_mm": base, "min_spacing_mm": finest,
                      "high_curvature_points": int(curvature_hits)})


def _plan_gs_nbv(scene: PlanningScene, options: Mapping[str, Any]) -> PlanResult:
    """NBV scored by rendering the Gaussian field (alpha decides visibility)."""
    audit: Dict[str, int] = {}
    spacing = float(options.get("spacing_mm", 20.0))
    target = float(options.get("target_fraction", 0.97))
    max_views = int(options.get("max_views", 20))
    width = int(options.get("render_width", 128))
    height = int(options.get("render_height", 96))
    top_k = int(options.get("top_k", 8))
    limit = int(options.get("max_gaussians", 600))
    splat = scene.splat_field(spacing_mm=max(6.0, spacing * 0.5))
    if len(splat) > limit:
        keep = np.linspace(0, len(splat) - 1, limit).astype(int)
        splat = gsplat_scene.GaussianSplatScene(
            splat.positions[keep], splat.scales[keep], splat.rotations[keep],
            splat.opacities[keep], splat.colors[keep], dict(splat.metadata),
        )
    candidates = _raster_stations(scene, spacing, audit)
    probes, normals = scene.surface.sample(spacing)
    if not candidates or len(probes) == 0:
        return _finalise("gs_nbv", [], 0.0, audit, {"candidates": len(candidates)})
    geometry, _quality = _visibility_matrix(scene, candidates, probes, normals)
    positions = np.asarray([item[0] for item in candidates], dtype=float)
    covered = np.zeros(len(probes), dtype=bool)
    selected: List[int] = []
    visited: set = set()
    position = positions.mean(axis=0)
    backend = "numpy"
    while len(selected) < max_views:
        remaining = np.flatnonzero(~covered)
        if len(remaining) == 0:
            break
        ranked = sorted(
            (float(np.linalg.norm(positions[i] - position)), i)
            for i in range(len(candidates)) if i not in visited
        )[: max(1, top_k)]
        best, best_score = -1, 0.0
        for _distance, index in ranked:
            gain = int(np.count_nonzero(geometry[index] & ~covered))
            if gain == 0:
                continue
            try:
                image = gsplat_scene.render(
                    splat,
                    _camera_pose(candidates[index][0], candidates[index][1],
                                 scene.cone.fov_width_deg),
                    width, height,
                )
            except Exception:  # pragma: no cover - keep planning if a backend dies
                image = {"alpha": np.zeros((height, width)), "backend": "numpy"}
            backend = str(image.get("backend", "numpy"))
            confidence = _render_confidence(scene, candidates[index][0], probes, image, width, height)
            score = gain * max(0.05, confidence) / (1.0 + 0.02 * _distance)
            if score > best_score:
                best, best_score = index, score
        if best < 0:
            break
        visited.add(best)
        selected.append(best)
        covered |= geometry[best]
        position = positions[best]
        if float(np.count_nonzero(covered)) / len(probes) >= target:
            break
    stations = [
        (candidates[i][0], candidates[i][1], candidates[i][2],
         float(np.count_nonzero(geometry[i])), int(np.count_nonzero(geometry[i])))
        for i in selected
    ]
    fraction = float(np.count_nonzero(covered) / len(probes))
    return _finalise("gs_nbv", stations, fraction, audit,
                     {"candidates": len(candidates), "probes": int(len(probes)),
                      "gaussians": int(len(splat)), "render_backend": backend,
                      "render_size": [width, height]})


def _component_radius(scene: PlanningScene, spacing_mm: float) -> float:
    """Neighbourhood radius for a local coverage branch."""
    vertices = scene.surface.vertices
    diagonal = (
        float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
        if len(vertices)
        else 0.0
    )
    return max(2.5 * float(spacing_mm), min(25.0, 0.02 * diagonal))


def _plan_gain_frontier(scene: PlanningScene, options: Mapping[str, Any]) -> PlanResult:
    """Weakest-first coverage-frontier planning (IntelX rule-layer analogue).

    The visibility matrix is the gain field: ``matrix[:, probe] == True`` means
    that view adds that probe's coverage.  Each step measures how many
    remaining candidate views can still cover every uncovered probe, picks the
    probe with the **fewest** covering views (the most constrained branch),
    takes the local uncovered component around it as the target branch
    centroid, and selects the view that maximises ``component_gain * quality /
    (1 + travel_weight * travel)`` among views that can cover the weakest
    probe.  Probes no candidate view can cover are reported as explicit
    ``undecidable`` blind spots instead of being counted as ordinary
    uncovered points.
    """
    audit: Dict[str, int] = {}
    spacing = float(options.get("spacing_mm", 20.0))
    target = float(options.get("target_fraction", 0.97))
    travel_weight = float(options.get("travel_weight", 0.02))
    max_views = int(options.get("max_views", 32))
    radius_override = options.get("component_radius_mm")
    candidates = _raster_stations(scene, spacing, audit)
    probes, normals = scene.surface.sample(spacing)
    if not candidates or len(probes) == 0:
        _empty_codes, verdicts = scan_verdict.classify_scan_verdicts(
            np.zeros((len(candidates), len(probes)), dtype=bool)
        )
        return _finalise(
            "gain_frontier",
            [],
            0.0,
            audit,
            {
                "candidates": len(candidates),
                "probes": int(len(probes)),
                "target_fraction": target,
                "weakest_first": True,
                "weakest_steps": 0,
                "components_cleared": 0,
                "component_radius_mm": 0.0,
                "undecidable_probes": int(verdicts["undecidable"]),
                "verdicts": verdicts,
                "first_branch": {},
            },
        )
    matrix, quality = _visibility_matrix(scene, candidates, probes, normals)
    positions = np.asarray([item[0] for item in candidates], dtype=float)
    radius = (
        max(0.0, float(radius_override))
        if radius_override is not None
        else _component_radius(scene, spacing)
    )
    covered = np.zeros(len(probes), dtype=bool)
    # The number of candidate views that can measure a probe does not depend
    # on selection state (a probe leaves the set only when it becomes
    # covered), so maintain the full column sum once instead of re-summing
    # the whole matrix on every weakest-first step.
    cover_counts_all = matrix.sum(axis=0).astype(int)
    selected: List[int] = []
    position = positions.mean(axis=0)
    components_cleared = 0
    weakest_events: List[Dict[str, Any]] = []
    while len(selected) < max_views:
        remaining = np.flatnonzero(~covered)
        if len(remaining) == 0:
            break
        remaining_counts = cover_counts_all[remaining]
        coverable = remaining_counts > 0
        if not bool(np.any(coverable)):
            break
        branch = remaining[coverable]
        counts = remaining_counts[coverable]
        # Smallest cover count first; ties break on the lower probe index so
        # the traversal never depends on hash/order side effects.
        order = np.lexsort((branch, counts))
        weakest = int(branch[int(order[0])])
        distances = np.linalg.norm(probes[remaining] - probes[weakest], axis=1)
        component = (
            remaining[distances <= radius]
            if radius > 0.0
            else remaining[remaining == weakest]
        )
        if len(component) == 0:
            component = np.asarray([weakest], dtype=int)
        gains = matrix[:, component].sum(axis=1)
        eligible = matrix[:, weakest] & (gains > 0)
        if not bool(np.any(eligible)):
            eligible = matrix[:, weakest]
        travel = np.linalg.norm(positions - position, axis=1)
        scores = np.where(
            eligible,
            gains.astype(float) * quality / (1.0 + travel_weight * travel),
            -1.0,
        )
        best = int(np.argmax(scores))
        if scores[best] <= 0.0:
            break
        newly = int(np.count_nonzero(matrix[best] & ~covered))
        selected.append(best)
        covered |= matrix[best]
        position = positions[best]
        components_cleared += 1
        weakest_events.append(
            {
                "weakest_probe": weakest,
                "cover_count": int(counts[int(order[0])]),
                "component_probes": int(len(component)),
                "view_index": best,
            }
        )
        if float(np.count_nonzero(covered)) / len(probes) >= target:
            break
    stations = [
        (candidates[i][0], candidates[i][1], candidates[i][2],
         float(quality[i]), int(np.count_nonzero(matrix[i])))
        for i in selected
    ]
    fraction = float(np.count_nonzero(covered) / len(probes))
    _codes, verdicts = scan_verdict.classify_scan_verdicts(matrix, selected)
    stats = {
        "candidates": len(candidates),
        "probes": int(len(probes)),
        "target_fraction": target,
        "weakest_first": True,
        "weakest_steps": len(selected),
        "components_cleared": components_cleared,
        "component_radius_mm": float(radius),
        "undecidable_probes": int(verdicts["undecidable"]),
        "verdicts": verdicts,
        "first_branch": weakest_events[0] if weakest_events else {},
    }
    return _finalise("gain_frontier", stations, fraction, audit, stats)


def _tangent_basis(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic orthonormal frame ``(t1, t2, unit_axis)``."""
    normal = np.asarray(axis, dtype=float).reshape(3)
    norm = float(np.linalg.norm(normal))
    if norm < 1e-12:
        raise ValueError("axis must be non-zero")
    normal = normal / norm
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(normal[2])) >= 0.9:
        reference = np.array([0.0, 1.0, 0.0])
    first = np.cross(reference, normal)
    first = first / max(float(np.linalg.norm(first)), 1e-12)
    second = np.cross(normal, first)
    second = second / max(float(np.linalg.norm(second)), 1e-12)
    return first, second, normal


def _spatial_spread_indices(points: np.ndarray, limit: int) -> List[int]:
    """Deterministically picks sample indices spread over the part surface.

    Farthest-point sampling: start from the sample nearest the centroid, then
    repeatedly add the sample whose distance to the chosen set is largest
    (ties resolved by the lower index).  Bucketing by normal instead collapses
    a planar part -- every normal is identical -- onto the first ``limit``
    samples, which all sit in one corner of the plate.
    """
    count = len(points)
    budget = max(1, int(limit))
    if count == 0:
        return []
    if count <= budget:
        return list(range(count))
    centroid = np.mean(points, axis=0)
    first = int(np.argmin(np.linalg.norm(points - centroid, axis=1)))
    chosen = [first]
    nearest = np.linalg.norm(points - points[first], axis=1)
    nearest[first] = -1.0
    while len(chosen) < budget:
        nxt = int(np.argmax(nearest))
        if float(nearest[nxt]) < 0.0:
            break
        chosen.append(nxt)
        distance = np.linalg.norm(points - points[nxt], axis=1)
        nearest = np.minimum(nearest, distance)
        nearest[chosen] = -1.0
    return chosen


def _option_float(options: Mapping[str, Any], key: str, default: float) -> float:
    value = options.get(key, default)
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{key} must be a number")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number") from None


def _option_int(
    options: Mapping[str, Any], key: str, default: int, *, minimum: int = 0
) -> int:
    number = _option_float(options, key, default)
    if not math.isfinite(number) or number != math.floor(number):
        raise ValueError(f"{key} must be an integer")
    result = int(number)
    if result < minimum:
        raise ValueError(f"{key} must be at least {minimum}")
    return result


def _oblique_stations(
    scene: PlanningScene,
    spacing_mm: float,
    audit: Dict[str, int],
    options: Mapping[str, Any],
) -> List[Tuple[np.ndarray, Tuple[float, ...], np.ndarray]]:
    """Normal-aligned plus tilted stations for observability experiments."""
    points, normals = scene.surface.sample(spacing_mm, limit=400)
    if len(points) == 0:
        return []
    max_bases = _option_int(options, "max_bases", 18, minimum=1)
    azimuths = _option_int(options, "azimuth_samples", 4, minimum=1)
    tilt_levels = _option_int(options, "tilt_levels", 2, minimum=1)
    capacity = _option_int(options, "max_candidates", 72, minimum=1)
    if "max_tilt_deg" in options and options["max_tilt_deg"] is not None:
        requested_tilt = _option_float(options, "max_tilt_deg", 45.0)
    else:
        requested_tilt = min(45.0, float(scene.cone.max_incidence_deg) * 0.85)
    if not math.isfinite(requested_tilt) or requested_tilt < 0.0:
        raise ValueError("max_tilt_deg must be non-negative and finite")
    tilt_limit = min(requested_tilt, float(scene.cone.max_incidence_deg) * 0.98)
    tilt_limit_rad = math.radians(tilt_limit)
    if tilt_limit_rad <= 1e-6:
        tilts = [0.0]
    else:
        count = max(2, tilt_levels)
        tilts = [float(v) for v in np.linspace(0.0, tilt_limit_rad, count)]
    standoff = float(scene.cone.standoff_mm())
    bases = _spatial_spread_indices(points, max_bases)
    seen: set = set()
    stations: List[Tuple[np.ndarray, Tuple[float, ...], np.ndarray]] = []
    for index in bases:
        point = points[index]
        normal = normals[index]
        first, second, _normal = _tangent_basis(normal)
        for tilt in tilts:
            ring = 1 if tilt <= 1e-9 else azimuths
            for azimuth_index in range(ring):
                azimuth = (
                    0.0
                    if ring == 1
                    else 2.0 * math.pi * float(azimuth_index) / float(ring)
                )
                direction = (
                    math.cos(tilt) * normal
                    + math.sin(tilt)
                    * (math.cos(azimuth) * first + math.sin(azimuth) * second)
                )
                direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
                eye = point + direction * standoff
                quaternion = _look_at_quaternion(eye, point)
                accepted, reason = _cone_accepts(scene, point, normal, eye)
                if not accepted:
                    audit[reason] = audit.get(reason, 0) + 1
                    continue
                if scene.reachable is not None and not scene.reachable(point, eye):
                    audit["unreachable"] = audit.get("unreachable", 0) + 1
                    continue
                key = tuple(round(float(v), 4) for v in eye) + tuple(
                    round(float(v), 3) for v in point
                )
                if key in seen:
                    continue
                seen.add(key)
                stations.append((eye, quaternion, point.copy()))
    if len(stations) > capacity:
        keep = np.linspace(0, len(stations) - 1, capacity).round().astype(int)
        unique: List[int] = []
        for item in keep.tolist():
            if not unique or int(item) != unique[-1]:
                unique.append(int(item))
        stations = [stations[item] for item in unique]
    return stations


def _plan_feature_fmq(scene: PlanningScene, options: Mapping[str, Any]) -> PlanResult:
    return feature_viewpoint.plan_feature_fmq(scene, options)


def _plan_degeneracy_nbv(scene: PlanningScene, options: Mapping[str, Any]) -> PlanResult:
    """Next-best-view that targets registration observability as well as coverage."""
    audit: Dict[str, int] = {}
    spacing = _option_float(options, "spacing_mm", 20.0)
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("spacing_mm must be positive and finite")
    target = _option_float(options, "target_fraction", 0.97)
    if not math.isfinite(target) or not 0.0 < target <= 1.0:
        raise ValueError("target_fraction must be in (0, 1]")
    max_views = _option_int(options, "max_views", 24, minimum=0)
    probes, normals = scene.surface.sample(spacing)
    candidates = _oblique_stations(scene, spacing, audit, options)
    if candidates:
        matrix, quality = _visibility_matrix(scene, candidates, probes, normals)
    else:
        matrix = np.zeros((0, len(probes)), dtype=bool)
        quality = np.zeros(0, dtype=float)
    positions = (
        np.asarray([item[0] for item in candidates], dtype=float)
        if candidates
        else np.zeros((0, 3), dtype=float)
    )
    reliability_kwargs: Dict[str, Any] = {}
    for key in (
        "min_overlap",
        "min_normal_diversity",
        "max_condition",
        "degeneracy_ratio",
        "absolute_floor",
    ):
        if key in options and options[key] is not None:
            reliability_kwargs[key] = _option_float(options, key, 0.0)
    selection_kwargs: Dict[str, Any] = {}
    for key in ("rotation_center", "start_position"):
        value = options.get(key)
        if value is not None:
            selection_kwargs[key] = value
    for key in ("length_scale_mm", "travel_scale_mm"):
        if key in options and options[key] is not None:
            selection_kwargs[key] = _option_float(options, key, 1.0)
    selected, selection_stats = degeneracy_view.select_degeneracy_views(
        positions,
        matrix,
        probes,
        normals,
        quality=quality,
        target_fraction=target,
        max_views=max_views,
        novel_weight=_option_float(options, "novel_weight", 1.0),
        observability_weight=_option_float(options, "observability_weight", 1.0),
        degeneracy_weight=_option_float(options, "degeneracy_weight", 2.0),
        travel_weight=_option_float(options, "travel_weight", 0.05),
        ridge=_option_float(options, "ridge", 1e-2),
        min_degeneracy_gain=_option_float(options, "min_degeneracy_gain", 1e-6),
        stop_when_reliable=bool(options.get("stop_when_reliable", True)),
        reliability_kwargs=reliability_kwargs,
        **selection_kwargs,
    )
    events_by_index = {
        int(event["view_index"]): event
        for event in selection_stats.get("events", [])
        if isinstance(event, Mapping)
    }
    covered = np.zeros(len(probes), dtype=bool)
    stations: List[Tuple[np.ndarray, Tuple[float, ...], np.ndarray, float, int]] = []
    for index in selected:
        eye, quaternion, target_point = candidates[index]
        covered |= matrix[index]
        event = events_by_index.get(int(index), {})
        stations.append(
            (
                eye,
                quaternion,
                target_point,
                float(event.get("score", 0.0)),
                int(matrix[index].sum()),
            )
        )
    coverage = float(covered.mean()) if len(probes) else 0.0
    stats = dict(selection_stats)
    stats.update(
        {
            "candidates": int(len(candidates)),
            "candidate_views": int(len(candidates)),
            "probes": int(len(probes)),
            "spacing_mm": spacing,
            "coverage_fraction": coverage,
        }
    )
    return _finalise("degeneracy_nbv", stations, coverage, audit, stats)


def _render_confidence(
    scene: PlanningScene,
    eye: np.ndarray,
    probes: np.ndarray,
    image: Mapping[str, Any],
    width: int,
    height: int,
) -> float:
    """Mean splat alpha under the probe pixels: how solid the field looks there."""
    alpha = np.asarray(image.get("alpha") if image.get("alpha") is not None else [], dtype=float)
    if alpha.size == 0:
        return 1.0
    quaternion = _look_at_quaternion(eye, np.mean(probes, axis=0))
    local = (probes - eye) @ _rotation(quaternion)
    depth = -local[:, 2]
    keep = depth > 1e-6
    if not np.any(keep):
        return 1.0
    fx = 0.5 * height / math.tan(math.radians(scene.cone.fov_width_deg) * 0.5)
    u = np.clip((0.5 * width + fx * local[keep, 0] / depth[keep]).astype(int), 0, width - 1)
    v = np.clip((0.5 * height - fx * local[keep, 1] / depth[keep]).astype(int), 0, height - 1)
    values = alpha[v, u]
    return float(np.mean(values)) if values.size else 1.0


_METHODS = {
    "normal_raster": _plan_normal_raster,
    "visibility_cone": _plan_visibility_cone,
    "nbv": _plan_nbv,
    "feature_density": _plan_feature_density,
    "gs_nbv": _plan_gs_nbv,
    "gain_frontier": _plan_gain_frontier,
    "feature_fmq": _plan_feature_fmq,
    "degeneracy_nbv": _plan_degeneracy_nbv,
}


def plan(scene: PlanningScene, method: str = "normal_raster", **options: Any) -> PlanResult:
    """Runs one registered method; ``method`` is the switch."""
    key = str(method or "normal_raster")
    if key not in _METHODS:
        raise ValueError(
            f"unknown planning method {key!r}; available: {', '.join(PLANNING_METHODS)}"
        )
    for name in (
        "spacing_mm",
        "min_spacing_mm",
        "travel_weight",
        "target_fraction",
        "component_radius_mm",
        "depth_threshold_mm",
        "completeness_threshold",
        "uniformity_threshold",
        "feature_weight",
        "point_weight",
        "view_angle_step_deg",
        "directions_per_cluster",
        "max_tilt_deg",
        "jitter_deg",
        "max_candidates",
        "depth_layer_mm",
        "novel_weight",
        "observability_weight",
        "degeneracy_weight",
        "ridge",
        "min_degeneracy_gain",
        "min_overlap",
        "min_normal_diversity",
        "max_condition",
        "degeneracy_ratio",
        "absolute_floor",
        "max_bases",
        "azimuth_samples",
        "tilt_levels",
        "length_scale_mm",
        "travel_scale_mm",
        "max_features",
        "curvature_percentile",
        "min_curvature_deg",
        "max_points_per_feature",
        "cluster_radius_mm",
    ):
        if name in options and options[name] is not None:
            try:
                numeric = float(options[name])
            except (TypeError, ValueError):
                raise ValueError(f"{name} must be a number") from None
            if numeric < 0.0:
                raise ValueError(f"{name} must be non-negative")
    if "max_views" in options and options["max_views"] is not None:
        views = _option_float(options, "max_views", 0.0)
        if not math.isfinite(views) or views != math.floor(views) or views < 0:
            raise ValueError("max_views must be a non-negative integer")
    if "target_fraction" in options and options["target_fraction"] is not None:
        target = _option_float(options, "target_fraction", 1.0)
        if not 0.0 < target <= 1.0:
            raise ValueError("target_fraction must be in (0, 1]")
    return _METHODS[key](scene, options)


def compare_methods(
    scene: PlanningScene, methods: Sequence[str] = PLANNING_METHODS, **options: Any
) -> List[PlanResult]:
    """Runs several methods on the same scene (menu: '对比全部方法')."""
    return [plan(scene, name, **options) for name in methods]


def audit_views(
    scene: PlanningScene, cameras: Sequence[Mapping[str, Any]]
) -> List[Dict[str, Any]]:
    """Diagnoses why a given pose set would (not) measure the part.

    The simulation-environment half of the survey: every pose is reported with
    its facing/occluded probe counts, mean incidence and GSD, so a bad station
    is explained instead of silently missing coverage.
    """
    probes, normals = scene.surface.sample(20.0)
    size = _raster_size(scene)
    report: List[Dict[str, Any]] = []
    for camera in cameras:
        eye = np.asarray(camera.get("position_mm", [0, 0, 0]), dtype=float).reshape(3)
        quaternion = camera.get("quaternion_wxyz") or _look_at_quaternion(
            eye, np.mean(probes, axis=0) if len(probes) else np.zeros(3)
        )
        offset = eye - probes
        distance = np.linalg.norm(offset, axis=1)
        view = offset / np.maximum(distance, 1e-9)[:, None]
        incidence = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", normals, view), -1, 1)))
        facing = incidence <= scene.cone.max_incidence_deg
        depth = _depth_buffer(scene, eye, quaternion, size)
        visible = _visible_mask(probes, eye, quaternion, depth, scene.cone) & facing
        median = float(np.median(distance)) if len(distance) else 0.0
        report.append({
            "visible_points": int(np.count_nonzero(visible)),
            "blocked_points": int(np.count_nonzero(facing & ~visible)),
            "facing_points": int(np.count_nonzero(facing)),
            "mean_incidence_deg": float(np.mean(incidence[facing])) if np.any(facing) else 90.0,
            "gsd_mm": float(scene.cone.gsd_mm(median)) if median else 0.0,
            "inside_dof": bool(scene.cone.inside_dof(median)) if median else False,
        })
    return report
