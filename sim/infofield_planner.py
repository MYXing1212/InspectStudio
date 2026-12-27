# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""InfoField3D adapter for InspectStudio workpieces.

The upstream algorithm (:mod:`sim.infofield3d`) consumes an oriented point
cloud with non-negative per-point task relevance and a camera workspace
(box minus an exclusion ball).  InspectStudio stores a workpiece as a CAD
triangle mesh in millimetres, so this module owns the bridge:

1. sample the current mesh into area-weighted oriented surface points;
2. turn an inspection task into non-negative relevance weights
   (high-curvature edges / uniform / near payload targets / up-facing);
3. derive a camera workspace from the workpiece bounds and the live scanner
   working distance;
4. run InfoField3D's ``Scene.condition`` -> ``value_and_gradient`` ->
   ``recommend`` pipeline and keep everything the Studio needs to draw the
   four stages (weights, field volume, feasible region, optimisation path).

The numeric model and optimizer live in :mod:`sim.infofield3d` and are kept
faithful to the upstream implementation.  InspectStudio has no CLIP/VLM
encoder, so "task relevance" comes from deterministic geometric priors
instead of text similarity; this is the only semantic substitution.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from sim import infofield3d

__all__ = [
    "INFOFIELD_TASK_MODES",
    "INFOFIELD_TASK_LABELS",
    "INFOFIELD_START_LABELS",
    "INFOFIELD_START_DIRECTIONS",
    "InfoFieldResult",
    "sample_surface",
    "task_weights",
    "camera_workspace",
    "start_position",
    "run_infofield",
    "summary_lines",
    "workpiece_digest",
]

#: Task-relevance modes offered by the Studio InfoField3D window.  They are
#: the InspectStudio analogue of the upstream VLM relevance: deterministic
#: inspection-task priors that are always available for any imported mesh.
INFOFIELD_TASK_MODES: Tuple[str, ...] = ("curvature", "all", "targets", "up")
INFOFIELD_TASK_LABELS: Dict[str, str] = {
    "curvature": "高曲率棱边",
    "all": "全表面均匀",
    "targets": "检测目标附近",
    "up": "朝上表面",
}

#: Camera start presets: yaw offsets relative to the live 3D view direction.
#: ``(label, dyaw, pitch_override)`` -- ``None`` keeps the current camera pitch.
INFOFIELD_START_LABELS: Tuple[str, ...] = (
    "当前视角方向",
    "左偏 60°",
    "右偏 60°",
    "正上方俯视",
)
INFOFIELD_START_DIRECTIONS: Tuple[Tuple[str, float, Optional[float]], ...] = (
    ("current", 0.0, None),
    ("left", 1.0471975511965976, None),
    ("right", -1.0471975511965976, None),
    ("top", 0.0, 1.30),
)

#: Colour-independent labels used in summaries and the dashboard.
_TASK_NOTES: Dict[str, str] = {
    "curvature": "邻域法向夹角 → 棱边/高曲率权重",
    "all": "所有表面采样等权",
    "targets": "距载荷检测目标越近权重越高",
    "up": "朝上表面（normal·Z）权重更高",
}


@dataclass
class InfoFieldResult:
    """One complete InfoField3D run, including arrays for visualisation."""

    task_mode: str
    task_label: str
    task_note: str
    weights: np.ndarray                 # (N,) relevance in [0, 1]-ish
    points_mm: np.ndarray               # (N, 3) sampled surface points
    normals: np.ndarray                 # (N, 3) unit normals
    areas_mm2: np.ndarray               # (N,) area represented by each sample
    start_mm: np.ndarray                # (3,)
    best_mm: np.ndarray                 # (3,)
    look_at_mm: np.ndarray              # (3,) weighted surface centroid
    start_score: float
    best_score: float
    gradient_start: np.ndarray          # (3,) dJ/dx at start (per metre)
    gradient_best: np.ndarray           # (3,) dJ/dx at best
    path_mm: np.ndarray                 # (K, 3) accepted iterates, start first
    path_scores: np.ndarray             # (K,)
    iterations: int                     # raw SLSQP callback steps
    elapsed_s: float
    bounds_mm: np.ndarray               # (3, 2) camera workspace box
    ball_center_mm: np.ndarray          # (3,)
    ball_radius_mm: float
    field_grid_shape: Tuple[int, int, int]
    field_grid_values: np.ndarray       # (nx, ny, nz) J sampled on the box
    units: int                          # InfoField3D local units (sources)
    points_count: int
    standoff_mm: float
    fov_deg: float
    workpiece_digest: str
    targets_used: int = 0
    seed: int = 7

    # -- derived helpers -------------------------------------------------
    def to_payload(self) -> Dict[str, Any]:
        """Small JSON-friendly summary; arrays stay with the in-app result."""
        return {
            "task_mode": self.task_mode,
            "task_label": self.task_label,
            "task_note": self.task_note,
            "points": int(self.points_count),
            "units": int(self.units),
            "start_mm": [round(float(v), 2) for v in self.start_mm],
            "best_mm": [round(float(v), 2) for v in self.best_mm],
            "look_at_mm": [round(float(v), 2) for v in self.look_at_mm],
            "start_score": round(float(self.start_score), 6),
            "best_score": round(float(self.best_score), 6),
            "gain_fraction": round(float(self.gain_fraction), 6),
            "path_points": int(len(self.path_mm)),
            "path_length_mm": round(float(self.path_length_mm), 2),
            "iterations": int(self.iterations),
            "elapsed_s": round(float(self.elapsed_s), 3),
            "bounds_mm": [[round(float(v), 2) for v in row] for row in self.bounds_mm],
            "ball_center_mm": [round(float(v), 2) for v in self.ball_center_mm],
            "ball_radius_mm": round(float(self.ball_radius_mm), 2),
            "field_grid_shape": list(self.field_grid_shape),
            "field_range": [
                round(float(np.min(self.field_grid_values)), 6),
                round(float(np.max(self.field_grid_values)), 6),
            ],
            "standoff_mm": round(float(self.standoff_mm), 2),
            "fov_deg": round(float(self.fov_deg), 2),
            "targets_used": int(self.targets_used),
        }

    @property
    def gain_fraction(self) -> float:
        base = max(float(self.start_score), 1e-12)
        return (float(self.best_score) - float(self.start_score)) / base

    @property
    def path_length_mm(self) -> float:
        if len(self.path_mm) < 2:
            return 0.0
        return float(np.linalg.norm(np.diff(self.path_mm, axis=0), axis=1).sum())


# ---------------------------------------------------------------------------
# Mesh -> oriented surface samples
# ---------------------------------------------------------------------------
def workpiece_digest(vertices: np.ndarray, triangles: np.ndarray) -> str:
    """Stable digest of the displayed workpiece geometry (for overlay freshness)."""
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    h = hashlib.sha1()
    h.update(np.round(v, 3).astype(np.float32).tobytes())
    h.update(t.astype(np.int32).tobytes())
    return h.hexdigest()[:16]


def sample_surface(
    vertices_mm: Sequence[Sequence[float]],
    triangles: Sequence[Sequence[int]],
    *,
    target_points: int = 900,
    seed: int = 7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Area-weighted oriented surface sampling of a triangle mesh.

    Returns ``(points_mm, normals, areas_mm2)``.  A deterministic RNG draws
    triangles proportionally to their area and a uniform barycentric point
    inside each; the normal is the barycentric interpolation of area-weighted
    vertex normals.  Sampling is used instead of raw CAD vertices so that a
    2 700-triangle STL and a 24-vertex stand-in box both become an evenly
    weighted point cloud, exactly what InfoField3D's local-unit partitioning
    expects.  ``areas_mm2`` is the mesh area each sample stands for.
    """
    v = np.asarray(vertices_mm, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if len(v) == 0 or len(t) == 0:
        raise ValueError("工件没有三角面，无法构建信息场")
    t = t[np.all((t >= 0) & (t < len(v)), axis=1)]
    if len(t) == 0:
        raise ValueError("工件三角面索引无效")
    a = v[t[:, 0]]
    b = v[t[:, 1]]
    c = v[t[:, 2]]
    cross = np.cross(b - a, c - a)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total_area = float(areas.sum())
    if not np.isfinite(total_area) or total_area <= 1e-9:
        raise ValueError("工件三角面面积为零，无法构建信息场")

    # Vertex normals: area-weighted, with a degenerate fallback to +Z.
    vn = np.zeros_like(v)
    for corner in range(3):
        np.add.at(vn, t[:, corner], cross)
    lengths = np.linalg.norm(vn, axis=1)
    zero = lengths < 1e-12
    vn[zero] = (0.0, 0.0, 1.0)
    lengths = np.where(zero, 1.0, lengths)
    vn = vn / lengths[:, None]

    count = int(max(16, min(4000, int(target_points))))
    rng = np.random.default_rng(int(seed))
    picked = rng.choice(len(t), size=count, p=areas / total_area)
    r1 = np.sqrt(rng.random(count))
    r2 = rng.random(count)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2
    points = w0[:, None] * a[picked] + w1[:, None] * b[picked] + w2[:, None] * c[picked]
    normals = (
        w0[:, None] * vn[t[picked, 0]]
        + w1[:, None] * vn[t[picked, 1]]
        + w2[:, None] * vn[t[picked, 2]]
    )
    nlen = np.linalg.norm(normals, axis=1)
    bad = nlen < 1e-9
    if np.any(bad):
        face = cross[picked[bad]]
        flen = np.linalg.norm(face, axis=1)
        normals[bad] = np.divide(
            face, np.where(flen > 1e-12, flen, 1.0)[:, None]
        )
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    per_sample_area = np.full(count, total_area / count, dtype=np.float64)
    return points, normals, per_sample_area


# ---------------------------------------------------------------------------
# Task relevance (upstream: VLM text similarity; here: geometric task priors)
# ---------------------------------------------------------------------------
def _curvature_weights(points_mm: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Normal-disagreement with the k nearest surface samples, robustly scaled."""
    n = len(points_mm)
    if n == 0:
        return np.zeros(0)
    try:
        from scipy.spatial import cKDTree

        k = min(13, n)
        _dist, idx = cKDTree(points_mm).query(points_mm, k=k)
        idx = np.asarray(idx, dtype=int).reshape(n, k)
    except Exception:  # pragma: no cover - scipy is a declared dependency
        idx = np.tile(np.arange(n), (min(13, n), 1)).T
    dots = np.einsum("ijk,ik->ij", normals[idx], normals)
    angles = np.arccos(np.clip(dots, -1.0, 1.0))
    # Exclude self (distance 0) from the mean.
    curvature = angles[:, 1:].mean(axis=1) if angles.shape[1] > 1 else angles[:, 0]
    curvature = np.nan_to_num(curvature, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.percentile(curvature, 95)) if n else 0.0
    level = np.clip(curvature / peak, 0.0, 1.0) if peak > 1e-12 else np.zeros(n)
    # A small floor keeps every surface region represented (condition() needs
    # positive mass per task channel); edges stay clearly dominant.
    return 0.04 + 0.96 * level


def task_weights(
    mode: str,
    points_mm: np.ndarray,
    normals: np.ndarray,
    target_positions_mm: Optional[Sequence[Sequence[float]]] = None,
) -> Tuple[np.ndarray, str, str]:
    """Turn an inspection task mode into finite, non-negative point weights.

    Returns ``(weights, note, task_label)``.  ``targets`` falls back to
    curvature with an explicit note when the payload carries no target points
    (never invents a target location).
    """
    key = str(mode)
    if key not in INFOFIELD_TASK_MODES:
        key = "curvature"
    label = INFOFIELD_TASK_LABELS[key]
    points = np.asarray(points_mm, dtype=np.float64).reshape(-1, 3)
    normals = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    n = len(points)
    if key == "all":
        return np.ones(n, dtype=np.float64), _TASK_NOTES[key], label
    if key == "up":
        nz = np.clip(normals[:, 2], 0.0, 1.0)
        return 0.02 + nz * nz, _TASK_NOTES[key], label
    if key == "curvature":
        return _curvature_weights(points, normals), _TASK_NOTES[key], label
    # targets
    raw = []
    if target_positions_mm is not None:
        for item in target_positions_mm:
            arr = np.asarray(item, dtype=np.float64).reshape(-1, 3)
            if len(arr):
                raw.append(arr)
    if not raw:
        w = _curvature_weights(points, normals)
        return w, "载荷没有检测目标点 → 回退高曲率棱边", label
    targets = np.concatenate(raw, axis=0)
    finite = np.all(np.isfinite(targets), axis=1)
    targets = targets[finite]
    if len(targets) == 0:
        w = _curvature_weights(points, normals)
        return w, "载荷检测目标位置无效 → 回退高曲率棱边", label
    diag = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0))) if n else 0.0
    sigma = max(25.0, 0.10 * diag)
    dist = np.min(
        np.linalg.norm(points[:, None, :] - targets[None, :, :], axis=2), axis=1
    )
    w = 0.02 + 0.98 * np.exp(-0.5 * (dist / sigma) ** 2)
    note = f"{len(targets)} 个检测目标点 · 影响半径 σ={sigma:.0f} mm"
    return w, note, label


# ---------------------------------------------------------------------------
# Camera workspace and start pose
# ---------------------------------------------------------------------------
def _as_limits(bounds_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return bounds_m[:, 0].copy(), bounds_m[:, 1].copy()


def camera_workspace(
    points_mm: np.ndarray,
    *,
    standoff_mm: float = 500.0,
    clearance_mm: float = 80.0,
) -> Dict[str, Any]:
    """Feasible camera box minus the workpiece exclusion ball (in mm and m).

    The box is centred on the workpiece AABB with enough room for the live
    scanner's working distance; the exclusion ball keeps the camera outside
    the part itself.  This mirrors InfoField3D's ``bounds``/``exclude`` pair:
    the continuous optimizer only ever runs inside this feasible domain.
    """
    pts = np.asarray(points_mm, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        raise ValueError("工件没有可用于构建工作空间的表面点")
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    center = 0.5 * (lo + hi)
    radius_mm = 0.5 * float(np.linalg.norm(hi - lo))
    standoff = float(np.clip(max(float(standoff_mm), radius_mm * 1.6), 300.0, 1500.0))
    ball_radius = max(radius_mm + float(clearance_mm), 0.90 * standoff)
    reach = max(radius_mm + 300.0, 1.30 * standoff)
    z_low = float(lo[2]) + 20.0
    z_high = float(hi[2]) + 1.15 * standoff
    if z_high <= z_low + 20.0:
        z_high = z_low + 20.0 + standoff
    bounds = np.array(
        [
            [center[0] - reach, center[0] + reach],
            [center[1] - reach, center[1] + reach],
            [z_low, z_high],
        ],
        dtype=np.float64,
    )
    start_distance = max(ball_radius + 120.0, 1.05 * standoff)
    # Keep a start distance that still fits the box; pull in only if needed.
    span = min(reach, start_distance)
    start_distance = min(start_distance, max(ball_radius + 40.0, span))
    return {
        "center_mm": center,
        "radius_mm": radius_mm,
        "standoff_mm": standoff,
        "ball_center_mm": center,
        "ball_radius_mm": float(ball_radius),
        "bounds_mm": bounds,
        "bounds_m": bounds / 1000.0,
        "ball_center_m": center / 1000.0,
        "ball_radius_m": float(ball_radius) / 1000.0,
        "start_distance_mm": float(min(start_distance, reach)),
    }


def start_position(
    workspace: Mapping[str, Any],
    *,
    yaw: float = -0.85,
    pitch: float = 0.42,
    dyaw: float = 0.0,
    pitch_override: Optional[float] = None,
    distance_mm: Optional[float] = None,
) -> np.ndarray:
    """Start camera position at the given view direction, clamped feasible."""
    center = np.asarray(workspace["center_mm"], dtype=np.float64)
    ball_c = np.asarray(workspace["ball_center_mm"], dtype=np.float64)
    ball_r = float(workspace["ball_radius_mm"])
    bounds = np.asarray(workspace["bounds_mm"], dtype=np.float64)
    pitch_use = float(np.clip(pitch if pitch_override is None else pitch_override, 0.12, 1.35))
    yaw_use = float(yaw) + float(dyaw)
    direction = np.array(
        [
            np.cos(yaw_use) * np.cos(pitch_use),
            np.sin(yaw_use) * np.cos(pitch_use),
            np.sin(pitch_use),
        ],
        dtype=np.float64,
    )
    dist = float(distance_mm if distance_mm is not None else workspace["start_distance_mm"])
    dist = max(dist, ball_r + 20.0)
    p = center + direction * dist
    p = np.clip(p, bounds[:, 0], bounds[:, 1])
    delta = p - ball_c
    norm = float(np.linalg.norm(delta))
    if norm < ball_r + 1e-3:
        if norm < 1e-9:
            delta = direction
            norm = 1.0
        p = ball_c + delta / norm * (ball_r + 1e-3)
        p = np.clip(p, bounds[:, 0], bounds[:, 1])
    return p


# ---------------------------------------------------------------------------
# Optimization run
# ---------------------------------------------------------------------------
def _feasible(point_m: np.ndarray, bounds_m: np.ndarray, ball_center_m: np.ndarray, ball_radius_m: float) -> bool:
    if not np.all(np.isfinite(point_m)):
        return False
    if np.any(point_m < bounds_m[:, 0] - 1e-7) or np.any(point_m > bounds_m[:, 1] + 1e-7):
        return False
    return float(np.linalg.norm(point_m - ball_center_m)) >= ball_radius_m - 1e-6


def run_infofield(
    vertices_mm: Sequence[Sequence[float]],
    triangles: Sequence[Sequence[int]],
    *,
    task_mode: str = "curvature",
    yaw: float = -0.85,
    pitch: float = 0.42,
    start_dyaw: float = 0.0,
    start_pitch: Optional[float] = None,
    target_positions_mm: Optional[Sequence[Sequence[float]]] = None,
    standoff_mm: float = 500.0,
    target_points: int = 900,
    max_units: int = 160,
    field_grid: Tuple[int, int, int] = (12, 12, 8),
    fov_deg: float = 45.0,
    seed: int = 7,
) -> InfoFieldResult:
    """Run InfoField3D on the current workpiece and return everything to draw.

    Pipeline (faithful to upstream ``example.solve`` + ``viewer``):
    mesh -> area-weighted oriented samples -> task weights -> ``build_scene``
    -> ``scene.condition(weights)`` -> analytic ``value_and_gradient`` ->
    SLSQP maximisation from the requested camera start -> optimiser path and
    ``field_scores`` volume for the four-stage dashboard.

    Raises ``ValueError`` for unusable geometry and ``RuntimeError`` when the
    local optimizer cannot find a feasible improving position.
    """
    t0 = time.perf_counter()
    vertices = np.asarray(vertices_mm, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    digest = workpiece_digest(vertices, tris)
    points_mm, normals, areas_mm2 = sample_surface(
        vertices, tris, target_points=target_points, seed=seed
    )
    weights, note, label = task_weights(
        task_mode, points_mm, normals, target_positions_mm
    )
    if not np.isfinite(weights).all() or np.any(weights < 0) or float(weights.sum()) <= 0:
        raise ValueError("任务权重无效（需要有限非负且总和为正）")

    points_m = points_mm / 1000.0
    areas_m2 = areas_mm2 / 1e6
    scene = infofield3d.build_scene(
        points_m, normals, areas_m2, max_units=int(max_units), degree=4, sigma=0.004, opacity=3.0
    )
    field = scene.condition(weights)

    workspace = camera_workspace(points_mm, standoff_mm=standoff_mm)
    start_m = start_position(
        workspace,
        yaw=yaw,
        pitch=pitch,
        dyaw=start_dyaw,
        pitch_override=start_pitch,
    ) / 1000.0
    bounds_m = np.asarray(workspace["bounds_m"], dtype=np.float64)
    ball_center_m = np.asarray(workspace["ball_center_m"], dtype=np.float64)
    ball_radius_m = float(workspace["ball_radius_m"])
    if not _feasible(start_m, bounds_m, ball_center_m, ball_radius_m):
        raise RuntimeError("起始机位不在可行域内，请更换起始方向")

    raw_steps: List[np.ndarray] = []

    def _callback(x: np.ndarray) -> None:
        raw_steps.append(np.asarray(x, dtype=np.float64).copy())

    try:
        best_m, best_score = infofield3d.recommend(
            field,
            bounds_m,
            exclude=(ball_center_m, ball_radius_m),
            start=start_m,
            callback=_callback,
        )
    except Exception as exc:  # surface a useful message instead of a stack trace
        raise RuntimeError(f"InfoField3D 优化未收敛：{exc}") from exc
    best_m = np.asarray(best_m, dtype=np.float64).reshape(3)
    if not _feasible(best_m, bounds_m, ball_center_m, ball_radius_m):
        raise RuntimeError("优化结果落在可行域之外，已终止本次运行")

    start_score, grad_start = infofield3d.value_and_gradient(start_m, field)
    best_score = float(best_score)
    best_grad = infofield3d.value_and_gradient(best_m, field)[1]

    # Keep the accepted/improving iterates for the drawn path.  SLSQP's
    # callback also reports rejected line-search trials; upstream's example
    # filters those the same way, keeping the trace honest and readable.
    raw_points = [start_m] + [np.asarray(p, dtype=np.float64).reshape(3) for p in raw_steps] + [best_m]
    trace: List[np.ndarray] = []
    trace_scores: List[float] = []
    best_seen = float("-inf")
    for point in raw_points:
        if not _feasible(point, bounds_m, ball_center_m, ball_radius_m):
            continue
        score = float(infofield3d.value_and_gradient(point, field)[0])
        if not np.isfinite(score):
            continue
        if not trace:
            trace.append(point)
            trace_scores.append(score)
            best_seen = score
            continue
        if score > best_seen + 1e-9:
            if np.linalg.norm(point - trace[-1]) < 1e-7:
                continue
            trace.append(point)
            trace_scores.append(score)
            best_seen = score
    if not trace:
        trace = [start_m]
        trace_scores = [start_score]
    if np.linalg.norm(trace[-1] - best_m) > 1e-7 and best_score > trace_scores[-1] + 1e-9:
        trace.append(best_m)
        trace_scores.append(best_score)
    elif np.linalg.norm(trace[-1] - best_m) <= 1e-7:
        trace[-1] = best_m
        trace_scores[-1] = best_score
    path_mm = np.asarray(trace, dtype=np.float64) * 1000.0
    path_scores = np.asarray(trace_scores, dtype=np.float64)

    # Weighted surface centroid is the camera aim used by upstream's viewer.
    mass = float(weights.sum())
    look_at = (
        (points_mm * weights[:, None]).sum(axis=0) / mass
        if mass > 0
        else 0.5 * (points_mm.min(axis=0) + points_mm.max(axis=0))
    )

    # Dense field volume for the "information field"/"feasible region" views.
    nx, ny, nz = (int(max(3, v)) for v in field_grid)
    xs = np.linspace(bounds_m[0, 0], bounds_m[0, 1], nx)
    ys = np.linspace(bounds_m[1, 0], bounds_m[1, 1], ny)
    zs = np.linspace(bounds_m[2, 0], bounds_m[2, 1], nz)
    grid_m = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)
    values = infofield3d.field_scores(field, grid_m.reshape(-1, 3)).reshape(nx, ny, nz)

    return InfoFieldResult(
        task_mode=str(task_mode) if task_mode in INFOFIELD_TASK_MODES else "curvature",
        task_label=label,
        task_note=note,
        weights=np.asarray(weights, dtype=np.float64),
        points_mm=points_mm,
        normals=normals,
        areas_mm2=areas_mm2,
        start_mm=start_m * 1000.0,
        best_mm=best_m * 1000.0,
        look_at_mm=np.asarray(look_at, dtype=np.float64),
        start_score=float(start_score),
        best_score=float(best_score),
        gradient_start=np.asarray(grad_start, dtype=np.float64),
        gradient_best=np.asarray(best_grad, dtype=np.float64),
        path_mm=path_mm,
        path_scores=path_scores,
        iterations=int(len(raw_steps)),
        elapsed_s=float(time.perf_counter() - t0),
        bounds_mm=np.asarray(workspace["bounds_mm"], dtype=np.float64),
        ball_center_mm=np.asarray(workspace["ball_center_mm"], dtype=np.float64),
        ball_radius_mm=float(workspace["ball_radius_mm"]),
        field_grid_shape=(nx, ny, nz),
        field_grid_values=np.asarray(values, dtype=np.float64),
        units=int(len(field.sources)),
        points_count=int(len(points_mm)),
        standoff_mm=float(workspace["standoff_mm"]),
        fov_deg=float(fov_deg),
        workpiece_digest=digest,
        targets_used=(
            int(len(np.asarray(target_positions_mm, dtype=float).reshape(-1, 3)))
            if target_positions_mm is not None and mode_has_targets(task_mode)
            else 0
        ),
        seed=int(seed),
    )


def mode_has_targets(mode: str) -> bool:
    return str(mode) == "targets"


def summary_lines(result: InfoFieldResult) -> List[str]:
    """Chinese status/metrics lines shared by the window, log and README demos."""
    gain = result.gain_fraction * 100.0
    distance = float(np.linalg.norm(result.best_mm - result.ball_center_mm))
    return [
        f"任务权重：{result.task_label} · {result.task_note}",
        f"表面采样：{result.points_count} 点（面积加权） → {result.units} 个信息单元 · "
        f"视场 {result.fov_deg:.0f}° · 工作距基准 {result.standoff_mm:.0f} mm",
        f"J(x)：起始 {result.start_score:.4f} → 最优 {result.best_score:.4f}"
        f"（{'+' if gain >= 0 else ''}{gain:.1f}%） · 迭代 {result.iterations} 次"
        f" · 优化路径 {result.path_length_mm:.0f} mm · {result.elapsed_s:.2f} s",
        f"最优机位：X={result.best_mm[0]:.1f} · Y={result.best_mm[1]:.1f} · "
        f"Z={result.best_mm[2]:.1f} mm · 距工件中心 {distance:.0f} mm",
        f"可行域：工作空间盒 − 禁入球（R={result.ball_radius_mm:.0f} mm）"
        f" · 相机视线指向任务加权表面质心",
    ]
