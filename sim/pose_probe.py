# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measurement layer behind :mod:`sim.pose_score` -- real geometry, no guesses.

Everything the HUD counts is measured here from the same data the viewport
draws, so a number on the panel can always be traced back to a triangle, a
marker or a joint:

* **collision** -- the kernel's own self-built BVH ``CollisionChecker`` over the
  workpiece and obstacle triangles that are on screen, with the capsule set
  built from the *drawn* arm's link frames.  Per-link queries enumerate the
  offending pairs, because the single ``CollisionHit`` only carries the global
  minimum.
* **tracker** -- markers are the cage balls at their current world pose; each
  one is projected with the same pinhole model the previews use and then
  ray-cast against the scene triangles (Möller-Trumbore) to decide whether the
  workpiece, an obstacle or the fixture actually blocks the line of sight.  The
  recognition/matching counts come from :func:`sim.camera_sim.stereo_detections`
  -- the exact function that paints the Tracker previews -- so "matched" on the
  HUD and the ring drawn on the frame cannot disagree.
* **coverage** -- the kernel ``SensorModel.is_measurable`` verdicts already
  computed by :class:`sim.scan_coverage.ScanOverlay` (FOV / DOF / incidence /
  self-occlusion), bucketed into the five reasons the panel lists.
* **smoothness** -- the same pose read as a work posture: the numerical
  Jacobian's singular-value ratio, the posture comfort over the joints' travel
  ranges, and how much of its own travel the worst joint has spent.  A single
  frame, so it needs no history (that is ``continuity``).
* **continuity** -- joint-space differences over the observed pose series, with
  speed and acceleration only when the series carries real times, plus the
  numerical Jacobian's singular-value ratio at the current pose.

Costs on the reference cell (RTX 4070 Ti SUPER host, 20 markers / 2 cameras /
12-triangle placeholder part): collision 0.3 ms, tracker 1.5 ms, continuity
0.2 ms, coverage is the pre-existing overlay pass.  A 5 k-triangle imported part
raises tracker occlusion to ~8 ms, which is why the engine is throttled by the
caller and not run per frame.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from sim import camera_sim
from sim import pose_score
from sim import urdf_visual

__all__ = [
    "DEFAULT_CAMERA_SIZE",
    "MAX_OCCLUDER_TRIANGLES",
    "CollisionProbe",
    "ContinuityProbe",
    "PoseInputs",
    "ScoreEngine",
    "VisualSelfCollisionModel",
    "coverage_report",
    "marker_visibility",
    "markers_world_positions",
    "occlusion_hits",
    "singular_ratio",
]

#: Preview frame size the detection counts are computed at.  Matching is an
#: angular test, but the pixel diameter is not: a marker is only "confidently
#: detected" if it covers enough pixels, so the size has to be the real one.
DEFAULT_CAMERA_SIZE: Tuple[int, int] = (640, 400)

#: Above this the exact per-marker ray cast is replaced by a coarser pass and
#: the report says so: at ~15 numpy ops per triangle-marker pair a 200 k
#: triangle CAD body would cost seconds per evaluation.
MAX_OCCLUDER_TRIANGLES = 40000

#: A marker counts as hidden when fewer than this share of its disc is seen
#: (the same gate ``camera_sim.MarkerDetectionModel.min_visible_fraction``
#: applies to the rings, so the score and the picture cannot disagree).
RAY_MIN_VISIBLE_FRACTION = 0.65


def _as_vertices(values: Any) -> np.ndarray:
    return np.asarray(values if values is not None else [], dtype=float).reshape(-1, 3)


def _as_triangles(values: Any) -> np.ndarray:
    return np.asarray(values if values is not None else [], dtype=int).reshape(-1, 3)


# ---------------------------------------------------------------------------
# Tracker: markers, projection, occlusion
# ---------------------------------------------------------------------------
def markers_world_positions(
    marker_dataset: Mapping[str, Any], sensor_frame: Optional[np.ndarray]
) -> Dict[str, Any]:
    """Cage markers in world coordinates for the current sensor frame.

    The cage positions are stored in the *cage* frame; the sensor frame carries
    them into the cell exactly as the 3D scene and the previews do.  A missing
    frame returns the cage-frame points unchanged and an empty id list, so a
    caller without a robot cannot silently claim "0 visible".
    """
    ids = [str(value) for value in (marker_dataset.get("ids") or [])]
    local = _as_vertices(marker_dataset.get("positions"))
    if len(local) == 0 or len(ids) != len(local):
        return {"ids": [], "positions": [], "diameter_mm": float(marker_dataset.get("diameter_mm") or 8.0)}
    if sensor_frame is None:
        return {"ids": [], "positions": [], "diameter_mm": float(marker_dataset.get("diameter_mm") or 8.0)}
    frame = np.asarray(sensor_frame, dtype=float).reshape(4, 4)
    if not np.all(np.isfinite(frame)):
        return {"ids": [], "positions": [], "diameter_mm": float(marker_dataset.get("diameter_mm") or 8.0)}
    world = local @ frame[:3, :3].T + frame[:3, 3]
    return {
        "ids": ids,
        "positions": world.tolist(),
        "diameter_mm": float(marker_dataset.get("diameter_mm") or 8.0),
    }


def occlusion_hits(
    origin: Sequence[float],
    targets: np.ndarray,
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    epsilon_mm: float = 0.05,
) -> np.ndarray:
    """True where a triangle lies strictly between ``origin`` and a target.

    One vectorised Möller-Trumbore pass per target (rays sharing an origin share
    their three triangle vectors, so the per-target loop is the cheap axis).
    ``epsilon_mm`` keeps the marker's own surface and the ray's far end from
    counting as an occluder: a target sitting *on* a triangle is visible.
    """
    points = np.asarray(targets, dtype=float).reshape(-1, 3)
    blocked = np.zeros(len(points), dtype=bool)
    if len(points) == 0 or len(triangles) == 0 or len(vertices) == 0:
        return blocked
    tris = triangles
    v0 = vertices[tris[:, 0]]
    v1 = vertices[tris[:, 1]]
    v2 = vertices[tris[:, 2]]
    edge1 = v1 - v0
    edge2 = v2 - v0
    source = np.asarray(origin, dtype=float).reshape(3)
    for index, target in enumerate(points):
        direction = target - source
        length = float(np.linalg.norm(direction))
        if length <= 1e-9:
            continue
        pvec = np.cross(direction, edge2)
        det = np.einsum("ij,ij->i", edge1, pvec)
        usable = np.abs(det) > 1e-12
        if not np.any(usable):
            continue
        inv_det = np.where(usable, 1.0 / np.where(usable, det, 1.0), 0.0)
        tvec = source - v0
        u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
        qvec = np.cross(tvec, edge1)
        v = np.einsum("ij,ij->i", direction[None, :], qvec) * inv_det
        t = np.einsum("ij,ij->i", edge2, qvec) * inv_det
        # t is in units of |direction|: 0 at the camera, 1 at the marker.
        hit = (
            usable
            & (u >= 0.0)
            & (v >= 0.0)
            & (u + v <= 1.0)
            & (t > epsilon_mm / max(1e-9, length))
            & (t < 1.0 - epsilon_mm / max(1e-9, length))
        )
        blocked[index] = bool(np.any(hit))
    return blocked


def marker_visibility(
    markers: Mapping[str, Any],
    cameras: Sequence[Mapping[str, Any]],
    occluders: Sequence[Tuple[Any, Any]] = (),
    *,
    width: int = DEFAULT_CAMERA_SIZE[0],
    height: int = DEFAULT_CAMERA_SIZE[1],
    margin_px: int = 14,
    min_diameter_px: float = 5.0,
    ray_occluder: Optional[camera_sim.RayOccluder] = None,
    ray_fractions: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Projects every marker into every camera and ray-casts the scene.

    A marker counts as *visible* when at least one camera sees it inside the
    frame margin and nothing blocks the line of sight.  The reasons a visible
    marker still fails to be matched are counted here too (``out_of_frame`` /
    ``behind_camera`` / ``occluded`` / ``too_small``), because "18/20 matched"
    without a cause is exactly the kind of number this feature is meant to
    replace.

    ``ray_occluder`` is the exact line-of-sight test against everything the
    cell draws (arm, wrist, cage truss, part).  It replaces ``occluders``:
    the mesh layers only know the part, so the score used to call a marker
    hidden behind the wrist "visible".
    """
    ids = [str(value) for value in (markers.get("ids") or [])]
    points = _as_vertices(markers.get("positions"))
    diameter = float(markers.get("diameter_mm") or 8.0)
    result: Dict[str, Any] = {
        "ids": ids,
        "visible": [],
        "per_camera": [],
        "reasons": {},
        "min_diameter_px": None,
        "occluder_triangles": 0,
        "approximate": False,
    }
    if not ids or len(points) != len(ids):
        return result

    layers: List[Tuple[np.ndarray, np.ndarray]] = []
    triangle_total = 0
    for verts, tris in occluders:
        layer_verts, layer_tris = _as_vertices(verts), _as_triangles(tris)
        if len(layer_verts) and len(layer_tris):
            layers.append((layer_verts, layer_tris))
            triangle_total += len(layer_tris)
    approximate = triangle_total > MAX_OCCLUDER_TRIANGLES and ray_occluder is None
    result["occluder_triangles"] = triangle_total
    result["approximate"] = bool(approximate)

    reasons: Dict[str, int] = {}
    smallest: Optional[float] = None
    visible_ids: List[str] = []
    worst_seen = np.zeros(len(ids), dtype=bool)
    for side_index, camera in enumerate(list(cameras)[:2]):
        fov = float(camera.get("fov_deg") or 60.0)
        u, v, depth = camera_sim.project_with_distortion(
            points, camera, fov, width, height
        )
        _fx, fy, _cx, _cy = camera_sim.camera_intrinsics(fov, width, height)
        inside_frame = (
            (depth > 1.0)
            & (u >= margin_px)
            & (u < width - margin_px)
            & (v >= margin_px)
            & (v < height - margin_px)
        )
        behind = depth <= 1.0
        if np.any(behind):
            reasons["behind_camera"] = reasons.get("behind_camera", 0) + int(np.count_nonzero(behind))
        if np.any(~behind & ~inside_frame):
            reasons["out_of_frame"] = reasons.get("out_of_frame", 0) + int(
                np.count_nonzero(~behind & ~inside_frame)
            )
        origin = np.asarray(camera.get("position_mm") or (0.0, 0.0, 0.0), dtype=float).reshape(3)
        blocked = np.zeros(len(ids), dtype=bool)
        if ray_fractions is not None and side_index < len(ray_fractions):
            blocked = np.asarray(ray_fractions[side_index]) < RAY_MIN_VISIBLE_FRACTION
        elif ray_occluder is not None:
            raw_normals = markers.get("normals")
            facing = (
                np.asarray(raw_normals, dtype=float).reshape(-1, 3)
                if raw_normals is not None and len(raw_normals) == len(ids)
                else None
            )
            fractions = ray_occluder.visible_fractions(
                origin, points, facing, np.full(len(ids), 0.5 * diameter)
            )
            blocked = fractions < RAY_MIN_VISIBLE_FRACTION
        elif not approximate:
            for layer_verts, layer_tris in layers:
                blocked |= occlusion_hits(origin, points, layer_verts, layer_tris)
        candidate = inside_frame & ~blocked
        if np.any(inside_frame & blocked):
            reasons["occluded"] = reasons.get("occluded", 0) + int(
                np.count_nonzero(inside_frame & blocked)
            )
        diameters = np.where(
            inside_frame,
            np.maximum(1.0, fy * diameter / np.maximum(1.0, depth)),
            0.0,
        )
        too_small = candidate & (diameters < min_diameter_px)
        if np.any(too_small):
            reasons["too_small"] = reasons.get("too_small", 0) + int(np.count_nonzero(too_small))
        candidate &= ~too_small
        if np.any(candidate):
            smallest = (
                float(np.min(diameters[candidate]))
                if smallest is None
                else min(smallest, float(np.min(diameters[candidate])))
            )
        worst_seen |= candidate
        result["per_camera"].append(
            {
                "id": str(camera.get("id") or ""),
                "detections": int(np.count_nonzero(candidate)),
                "ids": [ids[index] for index in np.flatnonzero(candidate)],
                "fov_deg": fov,
            }
        )
    for index, marker_id in enumerate(ids):
        if worst_seen[index]:
            visible_ids.append(marker_id)
    result["visible"] = visible_ids
    result["reasons"] = dict(sorted(reasons.items(), key=lambda item: -item[1]))
    result["min_diameter_px"] = smallest
    return result


# ---------------------------------------------------------------------------
# Collision
# ---------------------------------------------------------------------------
def _collision_mode(core: Any, level: str) -> Any:
    """Maps the fidelity level onto the kernel's collision tier.

    The kernel's own ``collision_mode_from_fidelity`` takes a ``FidelityLevel``
    enum, not the project's plain string, so the mapping is written out here
    instead of being guessed at each call site.  An unknown level keeps the
    checker's default (balanced) rather than silently going to the cheapest
    tier -- a scoring readout must not get faster by getting sloppier.
    """
    modes = getattr(core, "CollisionMode", None)
    if modes is None:
        return None
    table = {"low": "FAST", "mid": "BALANCED", "high": "PRECISE"}
    name = table.get(str(level), "BALANCED")
    return getattr(modes, name, None)


#: Lattice spacing (mm) and penetration tolerance (mm) of the visual
#: self-collision model.  The tolerance absorbs the sampling quantisation (at
#: most half a lattice cell) and is deliberately larger than the default 5 mm
#: planning margin so a benign joint housing overlap never flips the score.
_VISUAL_SAMPLE_SPACING_MM = 10.0
_VISUAL_CLASH_TOLERANCE_MM = 10.0
#: Sample points per bounding-ball chunk in the :meth:`visual clear` broad
#: phase.  Chunks are spatially compact halves of a primitive's lattice; a
#: chunk whose centre is too far inside/outside the target primitive for any of
#: its points to cross the tolerance is skipped (or reported as a hit) without
#: touching the individual samples.
_VISUAL_CHUNK_POINTS = 192


def _rpy_matrix(rpy: Sequence[float]) -> np.ndarray:
    """URDF roll-pitch-yaw to a 3x3 rotation (matches ``urdf_visual``)."""
    roll, pitch, yaw = (float(value) for value in rpy)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


class VisualSelfCollisionModel:
    """Self-collision measured on the URDF prints the canvas actually draws.

    Why this exists on top of the kernel capsules
    --------------------------------------------
    The planner's capsule radii (``configs/robot.json::link_radii_mm``) are
    placeholder numbers with no relation to the URDF visuals.  Measured on the
    demo arm at the operator's screenshot pose (q = [0, 61.0, 70.1, 53.6, 0, 0]
    deg) the capsules stayed 50 mm apart while link_3's forearm sleeve was
    65 mm inside link_2's elbow knuckle -- so the HUD reported "碰撞 100" on a
    visibly interpenetrating arm.  The score is supposed to describe what the
    operator sees, and what the operator sees is the visual primitives.

    Rule
    ----
    Every visual primitive (sphere / cylinder / box) is sampled on a 10 mm
    lattice in its link frame and the lattice is transformed by the live link
    frames on every measure.  Penetration depth is the largest distance of a
    sampled point below the other primitive's surface.

    * Links that do not share a joint pivot must not interpenetrate at all.
    * Two links that share a joint pivot are allowed to interpenetrate inside
      the *joint housing ball*: a sphere around the pivot whose radius is
      measured from the model's own zero pose (the furthest point at which any
      two links of that pivot already overlap at q = 0, plus the tolerance).
      Real URDF visuals bury the joint knuckle at q = 0 -- the ball is that
      authored nesting envelope, extended for `tolerance_mm`.  A point further
      out than the ball that is still inside the other link is the members
      running into each other (elbow folding into the knuckle, boom folding
      into the base column, forearm into the upper arm).

    The zero-pose envelope is measured once per URDF load; a measure costs
    ~4-10 ms on the demo arm (31 primitives, 55 k samples), which is why the
    engine only calls it on the throttled score tick.
    """

    def __init__(
        self,
        robot: Any,
        *,
        spacing_mm: float = _VISUAL_SAMPLE_SPACING_MM,
        tolerance_mm: float = _VISUAL_CLASH_TOLERANCE_MM,
    ) -> None:
        self.robot = robot
        self.spacing_mm = float(spacing_mm)
        self.tolerance_mm = float(tolerance_mm)
        self.links = list(getattr(robot, "links", ()) or ())
        self.link_names = [str(getattr(link, "name", f"link_{i}")) for i, link in enumerate(self.links)]
        self.link_index = {name: i for i, name in enumerate(self.link_names)}
        self.prims: List[List[Tuple[Any, ...]]] = []
        self.samples: List[List[np.ndarray]] = []
        self.centres: List[np.ndarray] = []
        self.bounds: List[List[float]] = []
        for link in self.links:
            prims: List[Tuple[Any, ...]] = []
            samples: List[np.ndarray] = []
            centres: List[np.ndarray] = []
            bounds: List[float] = []
            for visual in getattr(link, "visuals", ()) or ():
                prim = self._primitive_local(visual)
                if prim is None:
                    continue
                prims.append(prim)
                samples.append(self._sample_primitive(prim))
                centres.append(np.asarray(prim[2], dtype=float))
                bounds.append(self._bound_radius(prim))
            self.prims.append(prims)
            self.samples.append(samples)
            self.centres.append(np.asarray(centres) if centres else np.zeros((0, 3)))
            self.bounds.append(bounds)
        self.zero_frames = self._zero_frames(robot)
        self._pivots = self._pivot_groups(robot)
        #: ``(i, j) -> (pivot in link i local, housing radius mm)``; a pair is
        #: joint-connected iff it is in here.
        self._pair_info: Dict[Tuple[int, int], Tuple[np.ndarray, float]] = {}
        self._build_pair_info()
        #: ``(source, target) -> per-primitive sample lattices`` pre-filtered
        #: to points outside the joint housing ball.  For a joint-connected
        #: link pair the housing rule only depends on the source link frame,
        #: so the mask is pose-invariant; storing it here keeps the boolean
        #: :meth:`clear` path free of the per-pose world-space copy.
        self._clear_samples: Dict[Tuple[int, int], List[np.ndarray]] = {}
        self._build_clear_samples()
        #: Flattened primitive tables for the one-shot vectorised broad phase
        #: of :meth:`clear`: primitive centres stay in their link frames and
        #: are moved to world space with the live frames in one gather.
        flat_prims: List[Tuple[Any, ...]] = []
        flat_link: List[int] = []
        flat_centres: List[np.ndarray] = []
        flat_bounds: List[float] = []
        self._link_offsets: List[int] = []
        for index, prims in enumerate(self.prims):
            self._link_offsets.append(len(flat_prims))
            for prim_index, prim in enumerate(prims):
                flat_prims.append(prim)
                flat_link.append(index)
                flat_centres.append(self.centres[index][prim_index])
                flat_bounds.append(float(self.bounds[index][prim_index]))
        self._flat_prims = flat_prims
        self._prim_link = flat_link
        prim_count = len(flat_prims)
        if prim_count:
            self._prim_centres_local = np.asarray(flat_centres, dtype=float)
            bounds_arr = np.asarray(flat_bounds, dtype=float)
            self._prim_bounds_sum = bounds_arr[:, None] + bounds_arr[None, :] + 0.5
            link_arr = np.asarray(flat_link, dtype=int)
            self._prim_pair_mask = np.triu(
                np.ones((prim_count, prim_count), dtype=bool), 1
            ) & (link_arr[:, None] != link_arr[None, :])
        else:
            self._prim_centres_local = np.zeros((0, 3))
            self._prim_bounds_sum = np.zeros((0, 0))
            self._prim_pair_mask = np.zeros((0, 0), dtype=bool)
        self._build_clear_index()
        self.sample_count = sum(len(row) for link in self.samples for row in link)
        self.available = self.sample_count > 0
        #: Idle cache: the score tick keeps running while the arm is still, so
        #: the same frozen link frames must not redo the 10 ms lattice pass.
        self._cache_key: Optional[Tuple[Any, ...]] = None
        self._cache_rows: Optional[List[Dict[str, Any]]] = None

    # -- geometry setup --------------------------------------------------
    @staticmethod
    def _primitive_local(visual: Any) -> Optional[Tuple[Any, ...]]:
        kind = str(getattr(visual, "kind", "") or "")
        params = getattr(visual, "params", {}) or {}
        try:
            origin = urdf_visual._visual_origin_matrix(visual)
        except Exception:  # pragma: no cover - malformed visual origin
            return None
        rot, pos = origin[:3, :3], origin[:3, 3]
        if kind == "sphere":
            radius = float(params.get("radius_mm", 0.0) or 0.0)
            if radius <= 0.0:
                return None
            return ("sphere", rot, pos, radius)
        if kind == "cylinder":
            radius = float(params.get("radius_mm", 0.0) or 0.0)
            height = float(params.get("height_mm", 0.0) or 0.0)
            if radius <= 0.0 or height <= 0.0:
                return None
            return ("cylinder", rot, pos, radius, height)
        if kind == "box":
            size = [float(value) for value in (params.get("size_mm") or (0.0, 0.0, 0.0))]
            if len(size) != 3 or min(size) <= 0.0:
                return None
            return ("box", rot, pos, size[0], size[1], size[2])
        # ``mesh`` visuals carry no analytic primitive; ignored rather than
        # approximated, and the model reports available=False if nothing is
        # left so the caller falls back to the capsule check.
        return None

    @staticmethod
    def _bound_radius(prim: Tuple[Any, ...]) -> float:
        kind = prim[0]
        if kind == "sphere":
            return float(prim[3])
        if kind == "cylinder":
            return float(math.hypot(prim[3], prim[4] / 2.0))
        return 0.5 * float(math.sqrt(prim[3] ** 2 + prim[4] ** 2 + prim[5] ** 2))

    def _sample_primitive(self, prim: Tuple[Any, ...]) -> np.ndarray:
        spacing = max(1e-3, self.spacing_mm)
        kind, rot, pos = prim[0], prim[1], prim[2]
        if kind == "sphere":
            radius = prim[3]
            n = max(3, int(math.ceil(2.0 * radius / spacing)) + 1)
            axis = np.linspace(-radius, radius, n)
            grid_x, grid_y, grid_z = np.meshgrid(axis, axis, axis, indexing="ij")
            points = np.stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()], axis=1)
            points = points[np.linalg.norm(points, axis=1) <= radius]
        elif kind == "cylinder":
            radius, height = prim[3], prim[4]
            n = max(3, int(math.ceil(2.0 * radius / spacing)) + 1)
            nz = max(2, int(math.ceil(height / spacing)) + 1)
            axis = np.linspace(-radius, radius, n)
            grid_x, grid_y = np.meshgrid(axis, axis, indexing="ij")
            inside = np.hypot(grid_x.ravel(), grid_y.ravel()) <= radius
            xy = np.stack([grid_x.ravel()[inside], grid_y.ravel()[inside]], axis=1)
            points = np.concatenate(
                [
                    np.column_stack([xy, np.full(len(xy), z)])
                    for z in np.linspace(-height / 2.0, height / 2.0, nz)
                ]
            )
        else:
            sx, sy, sz = prim[3], prim[4], prim[5]
            nx = max(2, int(math.ceil(sx / spacing)) + 1)
            ny = max(2, int(math.ceil(sy / spacing)) + 1)
            nz = max(2, int(math.ceil(sz / spacing)) + 1)
            grid_x, grid_y, grid_z = np.meshgrid(
                np.linspace(-sx / 2.0, sx / 2.0, nx),
                np.linspace(-sy / 2.0, sy / 2.0, ny),
                np.linspace(-sz / 2.0, sz / 2.0, nz),
                indexing="ij",
            )
            points = np.stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()], axis=1)
        return points @ rot.T + pos

    @staticmethod
    def _depth_local(prim: Tuple[Any, ...], local: np.ndarray) -> np.ndarray:
        """Signed depth (>0 inside) of points already in the primitive frame."""
        kind = prim[0]
        if kind == "sphere":
            return prim[3] - np.linalg.norm(local, axis=1)
        if kind == "cylinder":
            return np.minimum(
                prim[3] - np.hypot(local[:, 0], local[:, 1]),
                prim[4] / 2.0 - np.abs(local[:, 2]),
            )
        return np.minimum(
            np.minimum(prim[3] / 2.0 - np.abs(local[:, 0]), prim[4] / 2.0 - np.abs(local[:, 1])),
            prim[5] / 2.0 - np.abs(local[:, 2]),
        )

    @staticmethod
    def _depth(prim: Tuple[Any, ...], points_world_in_local: np.ndarray) -> np.ndarray:
        """Signed depth (>0 inside) of world points expressed in the link frame."""
        kind, rot, pos = prim[0], prim[1], prim[2]
        local = (points_world_in_local - pos) @ rot
        return VisualSelfCollisionModel._depth_local(prim, local)

    def _zero_frames(self, robot: Any) -> List[np.ndarray]:
        frames: Dict[str, np.ndarray] = {name: np.eye(4) for name in self.link_names}
        for joint in getattr(robot, "joints", ()) or ():
            parent = str(getattr(joint, "parent", ""))
            child = str(getattr(joint, "child", ""))
            if parent not in frames or child not in frames:
                continue
            xyz = [float(value) for value in getattr(joint, "origin_xyz_mm", (0.0, 0.0, 0.0))]
            rpy = [float(value) for value in getattr(joint, "origin_rpy_rad", (0.0, 0.0, 0.0))]
            origin = np.eye(4)
            origin[:3, :3] = _rpy_matrix(rpy)
            origin[:3, 3] = xyz
            frames[child] = frames[parent] @ origin
        return [frames[name] for name in self.link_names]

    def _pivot_groups(self, robot: Any) -> List[Tuple[np.ndarray, List[int]]]:
        """Joint pivots grouped by world position; members are incident links."""
        groups: Dict[Tuple[float, float, float], Dict[str, Any]] = {}
        for joint in getattr(robot, "joints", ()) or ():
            parent = self.link_index.get(str(getattr(joint, "parent", "")))
            child = self.link_index.get(str(getattr(joint, "child", "")))
            if parent is None or child is None:
                continue
            xyz = [float(value) for value in getattr(joint, "origin_xyz_mm", (0.0, 0.0, 0.0))]
            rpy = [float(value) for value in getattr(joint, "origin_rpy_rad", (0.0, 0.0, 0.0))]
            origin = np.eye(4)
            origin[:3, :3] = _rpy_matrix(rpy)
            origin[:3, 3] = xyz
            world = (self.zero_frames[parent] @ origin)[:3, 3]
            key = tuple(np.round(world, 3).tolist())
            entry = groups.get(key)
            if entry is None:
                entry = {"world": world, "members": set()}
                groups[key] = entry
            entry["members"].update((parent, child))
        return [(entry["world"], sorted(entry["members"])) for entry in groups.values()]

    def _world_geometry(
        self, frames: Sequence[np.ndarray]
    ) -> Tuple[List[np.ndarray], List[List[np.ndarray]]]:
        centres: List[np.ndarray] = []
        samples: List[List[np.ndarray]] = []
        for index, frame in enumerate(frames):
            rot = frame[:3, :3]
            pos = frame[:3, 3]
            centres.append(
                self.centres[index] @ rot.T + pos
                if len(self.centres[index])
                else np.zeros((0, 3))
            )
            samples.append(
                [points @ rot.T + pos if len(points) else points for points in self.samples[index]]
            )
        return centres, samples

    def _max_overlap_radius(
        self,
        members: Sequence[int],
        world: np.ndarray,
        centres: Sequence[np.ndarray],
        samples: Sequence[Sequence[np.ndarray]],
        frames: Sequence[np.ndarray],
    ) -> float:
        """Furthest point of the zero-pose overlap among links sharing a pivot."""
        furthest = 0.0
        for i, j in itertools.combinations(members, 2):
            if not self.prims[i] or not self.prims[j]:
                continue
            for a in range(len(self.prims[i])):
                for b in range(len(self.prims[j])):
                    if (
                        np.linalg.norm(centres[i][a] - centres[j][b])
                        > self.bounds[i][a] + self.bounds[j][b] + 0.5
                    ):
                        continue
                    for source, prim_a, target, prim_b in (
                        (i, a, j, b),
                        (j, b, i, a),
                    ):
                        points = samples[source][prim_a]
                        if not len(points):
                            continue
                        target_frame = frames[target]
                        local = (points - target_frame[:3, 3]) @ target_frame[:3, :3]
                        depth = self._depth(self.prims[target][prim_b], local)
                        mask = depth > 0.0
                        if not np.any(mask):
                            continue
                        radius = float(np.linalg.norm(points[mask] - world, axis=1).max())
                        if radius > furthest:
                            furthest = radius
        return furthest

    def _build_pair_info(self) -> None:
        centres, samples = self._world_geometry(self.zero_frames)
        for world, members in self._pivots:
            housing = 0.0
            if len(members) > 1:
                housing = self._max_overlap_radius(
                    members, world, centres, samples, self.zero_frames
                )
            radius = float(housing + self.tolerance_mm)
            for i, j in itertools.combinations(members, 2):
                frame = self.zero_frames[i]
                pivot_local = frame[:3, :3].T @ (world - frame[:3, 3])
                existing = self._pair_info.get((i, j))
                if existing is None or radius > existing[1]:
                    self._pair_info[(i, j)] = (pivot_local, radius)

    def _build_clear_samples(self) -> None:
        for (i, j), (pivot_local_i, housing) in self._pair_info.items():
            if housing <= 0.0:
                continue
            frame_i = self.zero_frames[i]
            frame_j = self.zero_frames[j]
            world_pivot = frame_i[:3, :3] @ pivot_local_i + frame_i[:3, 3]
            pivot_local_j = (world_pivot - frame_j[:3, 3]) @ frame_j[:3, :3]
            for source, target, pivot_local in (
                (i, j, pivot_local_i),
                (j, i, pivot_local_j),
            ):
                kept: List[np.ndarray] = []
                for points in self.samples[source]:
                    if len(points):
                        mask = np.linalg.norm(points - pivot_local, axis=1) > housing
                        kept.append(points[mask])
                    else:
                        kept.append(points)
                self._clear_samples[(source, target)] = kept

    @staticmethod
    def _chunk_points(points: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        """Split a sample cloud into compact chunks with tight bounding balls.

        Recursive median split along the widest axis: O(n log n) once per
        model load, and every chunk's bounding ball is minimal enough for the
        Lipschitz prune of :meth:`clear` to drop it when far from the target.
        """
        if not len(points):
            return []
        chunks: List[Tuple[np.ndarray, np.ndarray, float]] = []
        stack = [np.arange(len(points))]
        while stack:
            indices = stack.pop()
            subset = points[indices]
            if len(indices) <= _VISUAL_CHUNK_POINTS:
                centre = subset.mean(axis=0)
                radius = float(np.linalg.norm(subset - centre, axis=1).max())
                chunks.append((subset, centre, radius))
                continue
            extent = subset.max(axis=0) - subset.min(axis=0)
            axis = int(np.argmax(extent))
            order = np.argsort(subset[:, axis], kind="stable")
            middle = len(indices) // 2
            stack.append(indices[order[middle:]])
            stack.append(indices[order[:middle]])
        return chunks

    def _build_clear_index(self) -> None:
        """Precompute the chunk/task tables the boolean :meth:`clear` walks.

        Chunks are per (source primitive, point-set variant): the raw lattice
        for unrestricted pairs and the joint-housing filtered lattice for
        pivot-sharing link pairs.  Tasks are the static (chunk -> target
        primitive) pairs grouped contiguously per ordered primitive pair, so
        at run time only the chunks of the primitive pairs that survived the
        broad phase are evaluated on the pose.
        """
        self._clear_chunk_points: List[np.ndarray] = []
        chunk_link: List[int] = []
        chunk_centre: List[np.ndarray] = []
        chunk_radius: List[float] = []
        chunk_prim: List[int] = []
        chunk_cache: Dict[Tuple[int, int], List[int]] = {}

        def chunks_for(
            prim_index: int, link_index: int, points: np.ndarray, variant: int
        ) -> List[int]:
            key = (prim_index, variant)
            hit = chunk_cache.get(key)
            if hit is not None:
                return hit
            ids: List[int] = []
            for subset, centre, radius in self._chunk_points(points):
                ids.append(len(self._clear_chunk_points))
                self._clear_chunk_points.append(subset)
                chunk_link.append(link_index)
                chunk_centre.append(centre)
                chunk_radius.append(radius)
                chunk_prim.append(prim_index)
            chunk_cache[key] = ids
            return ids

        task_chunk: List[int] = []
        task_target: List[int] = []
        self._task_ids: Dict[Tuple[int, int], np.ndarray] = {}
        offsets = self._link_offsets
        for i, prims_i in enumerate(self.prims):
            if not prims_i:
                continue
            for j, prims_j in enumerate(self.prims):
                if i == j or not prims_j:
                    continue
                key = (i, j) if i < j else (j, i)
                info = self._pair_info.get(key)
                if info is not None and info[1] > 0.0:
                    source_sets = self._clear_samples.get((i, j))
                    variant = j
                else:
                    source_sets = self.samples[i]
                    variant = -1
                if source_sets is None:
                    continue
                for a in range(len(prims_i)):
                    ids = chunks_for(offsets[i] + a, i, source_sets[a], variant)
                    if not ids:
                        continue
                    for b in range(len(prims_j)):
                        target = offsets[j] + b
                        start = len(task_chunk)
                        task_chunk.extend(ids)
                        task_target.extend([target] * len(ids))
                        self._task_ids[(offsets[i] + a, target)] = np.arange(
                            start, len(task_chunk)
                        )
        self._task_chunk = np.asarray(task_chunk, dtype=int)
        self._task_target = np.asarray(task_target, dtype=int)
        self._chunk_link = np.asarray(chunk_link, dtype=int)
        self._chunk_prim = np.asarray(chunk_prim, dtype=int)
        self._chunk_centre = (
            np.asarray(chunk_centre, dtype=float)
            if chunk_centre
            else np.zeros((0, 3))
        )
        self._chunk_radius = np.asarray(chunk_radius, dtype=float)
        count = len(self._flat_prims)
        kinds = np.zeros(count, dtype=int)
        dims = np.zeros((count, 3), dtype=float)
        rots = np.zeros((count, 3, 3), dtype=float)
        for gid, prim in enumerate(self._flat_prims):
            rots[gid] = prim[1]
            if prim[0] == "sphere":
                kinds[gid] = 0
                dims[gid, 0] = prim[3]
            elif prim[0] == "cylinder":
                kinds[gid] = 1
                dims[gid, 0] = prim[3]
                dims[gid, 1] = prim[4]
            else:
                kinds[gid] = 2
                dims[gid, 0] = prim[3]
                dims[gid, 1] = prim[4]
                dims[gid, 2] = prim[5]
        self._prim_kind = kinds
        self._prim_dims = dims
        self._prim_rots = rots

    @staticmethod
    def _flat_depth(
        kinds: np.ndarray, dims: np.ndarray, local: np.ndarray
    ) -> np.ndarray:
        """Signed depth for a batch of primitives (same formulas as _depth_local)."""
        depth = np.empty(len(local), dtype=float)
        sphere = kinds == 0
        if sphere.any():
            points = local[sphere]
            depth[sphere] = dims[sphere, 0] - np.linalg.norm(points, axis=1)
        cylinder = kinds == 1
        if cylinder.any():
            points = local[cylinder]
            values = dims[cylinder]
            depth[cylinder] = np.minimum(
                values[:, 0] - np.hypot(points[:, 0], points[:, 1]),
                values[:, 1] / 2.0 - np.abs(points[:, 2]),
            )
        box = kinds == 2
        if box.any():
            points = local[box]
            values = dims[box]
            depth[box] = np.minimum(
                np.minimum(
                    values[:, 0] / 2.0 - np.abs(points[:, 0]),
                    values[:, 1] / 2.0 - np.abs(points[:, 1]),
                ),
                values[:, 2] / 2.0 - np.abs(points[:, 2]),
            )
        return depth

    def clear(
        self,
        link_frames: Sequence[Any],
        *,
        tolerance_mm: Optional[float] = None,
    ) -> Optional[bool]:
        """Boolean form of ``measure(...) == []`` for the planner collision gate.

        Same sampled-lattice predicate and joint-housing rule as
        :meth:`measure`, but nothing is materialised in world coordinates: the
        tiny primitive centres are transformed for the broad phase, sample
        lattices stay in their link frames, each candidate pair is fused into
        one affine transform to the target primitive frame, and the first
        penetration deeper than ``tolerance`` returns ``False``.  ``None``
        means the frames cannot be scored (the caller falls back to capsules),
        exactly like :meth:`measure` returning ``None``.  The verdict agrees
        with ``not measure(...)``; only the cost differs (~8 ms -> ~1 ms).
        """
        if not self.available:
            return None
        if len(link_frames) != len(self.links):
            return None
        try:
            frames_arr = np.asarray(
                [np.asarray(frame, dtype=float).reshape(4, 4) for frame in link_frames],
                dtype=float,
            )
        except Exception:
            return None
        if not np.isfinite(frames_arr).all():
            return None
        tolerance = self.tolerance_mm if tolerance_mm is None else float(tolerance_mm)
        # Reuse an idle-cache verdict from ``measure`` for identical frames
        # (same rounded key that measure stores) without polluting its cache.
        cache_key = (tolerance, tuple(np.round(frames_arr, 3).ravel().tolist()))
        if cache_key == self._cache_key and self._cache_rows is not None:
            return not self._cache_rows
        # Broad phase in one vectorised pass: every primitive centre moved to
        # world space with its link frame, then the primitive-pair bound test
        # (identical predicate to ``measure``) keeps only pairs that are close.
        rotations = frames_arr[:, :3, :3]
        translations = frames_arr[:, :3, 3]
        world_centres = (
            np.einsum(
                "nij,nj->ni",
                rotations[np.asarray(self._prim_link, dtype=int)],
                self._prim_centres_local,
            )
            + translations[np.asarray(self._prim_link, dtype=int)]
        )
        distances = np.linalg.norm(
            world_centres[:, None, :] - world_centres[None, :, :], axis=2
        )
        near = np.argwhere(
            (distances <= self._prim_bounds_sum) & self._prim_pair_mask
        )
        if near.size == 0:
            return True
        # Narrow phase over chunk tasks: each chunk is a tight bounding ball
        # around a subset of one primitive's lattice.  ``depth`` is 1-Lipschitz
        # for all three primitive kinds, so a chunk with
        # ``depth(centre) + radius <= tolerance`` cannot hold a penetrating
        # point and one with ``depth(centre) - radius > tolerance`` guarantees
        # a hit; only the remaining borderline chunks evaluate their samples
        # with the exact per-point formula of ``measure``.
        active: List[np.ndarray] = []
        for ga, gb in near:
            first = self._task_ids.get((int(ga), int(gb)))
            if first is not None and len(first):
                active.append(first)
            second = self._task_ids.get((int(gb), int(ga)))
            if second is not None and len(second):
                active.append(second)
        if not active:
            return True
        task_ids = np.concatenate(active) if len(active) > 1 else active[0]
        chunk_ids = self._task_chunk[task_ids]
        targets = self._task_target[task_ids]
        chunk_links = self._chunk_link[chunk_ids]
        chunk_centres = (
            np.einsum(
                "nij,nj->ni",
                rotations[chunk_links],
                self._chunk_centre[chunk_ids],
            )
            + translations[chunk_links]
        )
        prim_link_arr = np.asarray(self._prim_link, dtype=int)
        world_rotations = np.einsum(
            "nij,njk->nik",
            rotations[prim_link_arr[targets]],
            self._prim_rots[targets],
        )
        local = np.einsum(
            "nj,njk->nk", chunk_centres - world_centres[targets], world_rotations
        )
        centre_depth = self._flat_depth(
            self._prim_kind[targets], self._prim_dims[targets], local
        )
        radii = self._chunk_radius[chunk_ids]
        eps = 1e-7
        if np.any(centre_depth - radii > tolerance + eps):
            return False
        upper = centre_depth + radii
        survivors = np.flatnonzero(upper > tolerance - eps)
        if not survivors.size:
            return True
        # Most-likely-penetrating chunks first so a colliding pose stops at
        # the first exact hit instead of sweeping every borderline chunk.
        survivors = survivors[np.argsort(-upper[survivors], kind="stable")]
        relative_cache: Dict[
            Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        link_of = self._prim_link
        flat_prims = self._flat_prims
        for row in survivors:
            row = int(row)
            chunk_id = int(chunk_ids[row])
            ga = int(self._chunk_prim[chunk_id])
            gb = int(targets[row])
            i = link_of[ga]
            j = link_of[gb]
            relative = relative_cache.get((i, j))
            if relative is None:
                rotation_i = rotations[i]
                rotation_j = rotations[j]
                relative = (
                    rotation_i.T @ rotation_j,
                    (translations[i] - translations[j]) @ rotation_j,
                    rotation_j.T @ rotation_i,
                    (translations[j] - translations[i]) @ rotation_i,
                )
                relative_cache[(i, j)] = relative
            relative_ij, offset_ij = relative[0], relative[1]
            prim_b = flat_prims[gb]
            points = self._clear_chunk_points[chunk_id]
            local_points = points @ (relative_ij @ prim_b[1]) + (
                offset_ij - prim_b[2]
            ) @ prim_b[1]
            if float(self._depth_local(prim_b, local_points).max()) > tolerance:
                return False
        return True

    # -- per-pose measurement -------------------------------------------
    def measure(
        self,
        link_frames: Sequence[Any],
        *,
        tolerance_mm: Optional[float] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Returns one row per colliding link pair, or ``None`` if unusable.

        ``None`` means the frames do not match the URDF topology (or the URDF
        had no analytic primitives); the caller then falls back to the capsule
        pass instead of pretending the arm is clear.
        """
        if not self.available:
            return None
        if len(link_frames) != len(self.links):
            return None
        try:
            frames = [np.asarray(frame, dtype=float).reshape(4, 4) for frame in link_frames]
        except Exception:
            return None
        if not all(np.all(np.isfinite(frame)) for frame in frames):
            return None
        tolerance = self.tolerance_mm if tolerance_mm is None else float(tolerance_mm)
        cache_key = (
            tolerance,
            tuple(np.round(np.concatenate([frame.ravel() for frame in frames]), 3).tolist()),
        )
        if cache_key == self._cache_key and self._cache_rows is not None:
            return [dict(row) for row in self._cache_rows]
        centres, samples = self._world_geometry(frames)
        hits: Dict[Tuple[int, int], Tuple[float, Tuple[int, int], bool, Optional[float]]] = {}
        for i, j in itertools.combinations(range(len(self.links)), 2):
            if not self.prims[i] or not self.prims[j]:
                continue
            info = self._pair_info.get((i, j))
            if info is not None:
                pivot_local, housing = info
                pivot = frames[i][:3, :3] @ pivot_local + frames[i][:3, 3]
            else:
                pivot = None
                housing = 0.0
            ci, cj = centres[i], centres[j]
            for a in range(len(self.prims[i])):
                for b in range(len(self.prims[j])):
                    if (
                        np.linalg.norm(ci[a] - cj[b])
                        > self.bounds[i][a] + self.bounds[j][b] + 0.5
                    ):
                        continue
                    deepest = 0.0
                    for source, prim_a, target, prim_b in (
                        (i, a, j, b),
                        (j, b, i, a),
                    ):
                        points = samples[source][prim_a]
                        if not len(points):
                            continue
                        target_frame = frames[target]
                        local = (points - target_frame[:3, 3]) @ target_frame[:3, :3]
                        depth = self._depth(self.prims[target][prim_b], local)
                        if pivot is not None and housing > 0.0:
                            outside = np.linalg.norm(points - pivot, axis=1) > housing
                            if not np.any(outside):
                                continue
                            depth = depth[outside]
                        if depth.size:
                            value = float(depth.max())
                            if value > deepest:
                                deepest = value
                    if deepest <= tolerance:
                        continue
                    key = (i, j)
                    previous = hits.get(key)
                    if previous is None or deepest > previous[0]:
                        hits[key] = (deepest, (a, b), info is not None, housing)
        rows = [
            {
                "link_index": int(i),
                "other_index": int(j),
                "depth_mm": float(depth),
                "primitives": primitives,
                "connected": bool(connected),
                "housing_radius_mm": float(housing),
            }
            for (i, j), (depth, primitives, connected, housing) in sorted(
                hits.items(), key=lambda item: -item[1][0]
            )
        ]
        self._cache_key = cache_key
        self._cache_rows = rows
        return [dict(row) for row in rows]


class CollisionProbe:
    """Kernel BVH collision over the geometry the viewport is drawing.

    The checker is built from the *dataset* meshes (workpiece + obstacles), not
    from a scenario object: the studio never builds a plan to be shown, and the
    score must describe what the operator sees.  Capsules come from the drawn
    arm's own link frames — the URDF teaching model when one is loaded, the
    payload's kernel frames otherwise — so the HUD and the metal on screen can
    never disagree about where the links are.
    """

    def __init__(self, core: Any = None) -> None:
        self._core = core
        self._checker: Any = None
        self._signature: Optional[Tuple[Any, ...]] = None
        self._radii: List[float] = []
        #: Obstacle names, in ``mesh_index`` order, so a hit can say which.
        self._names: List[str] = []
        #: URDF visual-geometry model (None until a URDF is configured, or
        #: when that URDF has no analytic primitives).
        self._visual: Optional[VisualSelfCollisionModel] = None
        self.available = True
        self.detail = ""
        self.mode_name = "balanced"

    def _import_core(self) -> Any:
        if self._core is not None:
            return self._core
        try:
            import inspect_core as core  # type: ignore

            self._core = core
            return core
        except Exception as exc:  # pragma: no cover - install dependent
            self.available = False
            self.detail = f"内核不可用：{type(exc).__name__}"
            return None

    def configure(
        self,
        workpiece: Mapping[str, Any],
        obstacles: Sequence[Mapping[str, Any]],
        radii_mm: Sequence[float],
        *,
        fidelity: str = "mid",
        urdf: Any = None,
    ) -> bool:
        """(Re)builds the BVH when the geometry actually changed.

        ``configure`` is called from the pump after an import or a replan, i.e.
        on a frame the operator is already waiting on; the signature short-cut
        keeps a re-plan of the same part from paying for the build twice.

        ``urdf`` is the parsed :class:`sim.urdf_visual.UrdfRobotVisual` of the
        arm on screen.  Its visual primitives become the self-collision model;
        without it (payload frames only) the capsule self pass stays in charge.
        """
        core = self._import_core()
        if core is None:
            return False
        verts = _as_vertices(workpiece.get("vertices"))
        tris = _as_triangles(workpiece.get("triangles"))
        if len(verts) == 0 or len(tris) == 0:
            self.available = False
            self.detail = "工件网格缺失，碰撞评分不可用"
            self._checker = None
            return False
        # Obstacles include moving external axes/fixtures whose count stays the
        # same while their world vertices change; hashing only ``len`` would
        # reuse a stale BVH for the old carriage/rail pose.
        obstacle_signature = []
        for obstacle in obstacles:
            overts = _as_vertices(obstacle.get("vertices"))
            otris = _as_triangles(obstacle.get("triangles"))
            if len(overts) and len(otris):
                obstacle_signature.append(
                    (
                        len(overts),
                        len(otris),
                        tuple(np.round(overts[0], 2).tolist()),
                        tuple(np.round(overts[-1], 2).tolist()),
                    )
                )
        signature = (
            int(len(verts)),
            int(len(tris)),
            tuple(np.round(verts[0], 3).tolist()),
            tuple(np.round(verts[-1], 3).tolist()),
            tuple(round(float(value), 3) for value in radii_mm),
            len(obstacles),
            tuple(obstacle_signature),
            id(urdf) if urdf is not None else 0,
        )
        if signature == self._signature and self._checker is not None:
            return True
        try:
            scene = core.Scene()
            mesh = core.Mesh()
            mesh.id = "workpiece"
            mesh.vertices = verts.tolist()
            mesh.triangles = tris.tolist()
            scene.workpiece = mesh
            scene.workpiece_geometry_complete = True
            obstacle_meshes = []
            for index, obstacle in enumerate(obstacles):
                og_verts = _as_vertices(obstacle.get("vertices"))
                og_tris = _as_triangles(obstacle.get("triangles"))
                if len(og_verts) == 0 or len(og_tris) == 0:
                    continue
                other = core.Mesh()
                other.id = str(obstacle.get("id") or f"obstacle_{index}")
                other.vertices = og_verts.tolist()
                other.triangles = og_tris.tolist()
                obstacle_meshes.append(other)
            scene.obstacles = obstacle_meshes
            scene.obstacle_geometry_complete = True
            radii = [float(value) for value in radii_mm if float(value) > 0.0]
            checker = (
                core.CollisionChecker(scene, radii) if radii else core.CollisionChecker(scene)
            )
            checker.set_self_collision_enabled(True)
            mode = _collision_mode(core, str(fidelity))
            if mode is not None:
                try:
                    checker.set_default_mode(mode)
                except Exception:  # pragma: no cover - older kernel
                    pass
            checker.build()
        except Exception as exc:
            self.available = False
            self.detail = f"碰撞检查不可用：{type(exc).__name__}: {exc}"
            self._checker = None
            return False
        self._checker = checker
        self._signature = signature
        self._radii = [float(value) for value in radii_mm]
        self._visual = None
        if urdf is not None:
            try:
                model = VisualSelfCollisionModel(urdf)
                if model.available:
                    self._visual = model
            except Exception:  # pragma: no cover - malformed URDF visuals
                self._visual = None
        self.available = True
        self.detail = ""
        self.mode_name = str(fidelity)
        return True

    @property
    def built(self) -> bool:
        return self._checker is not None

    def measure(
        self,
        link_frames: Sequence[Any],
        *,
        safety_margin_mm: float = 5.0,
        sensor_offset_mm: float = 0.0,
    ) -> pose_score.CollisionReport:
        """Per-link clearances plus the arm's self-collision verdict."""
        if self._checker is None:
            return pose_score.CollisionReport(
                available=False,
                detail=self.detail or "碰撞检查尚未建立",
                safety_margin_mm=float(safety_margin_mm),
            )
        frames = [
            np.asarray(frame, dtype=float).reshape(4, 4).tolist() for frame in link_frames
        ]
        if len(frames) < 2:
            return pose_score.CollisionReport(
                available=False,
                detail="连杆帧不足，无法建立胶囊体",
                safety_margin_mm=float(safety_margin_mm),
            )
        core = self._core
        mode = _collision_mode(core, self.mode_name)
        try:
            capsules = self._checker.build_link_capsules(frames, float(sensor_offset_mm))
            query = self._checker.make_query(capsules)
            query.safety_margin_mm = float(safety_margin_mm)
            if mode is not None:
                query.mode = mode
        except Exception as exc:
            return pose_score.CollisionReport(
                available=False,
                detail=f"碰撞查询失败：{type(exc).__name__}",
                safety_margin_mm=float(safety_margin_mm),
            )
        pairs: List[pose_score.CollisionPair] = []
        minimum: Optional[float] = None
        collided = False
        names = self._mesh_names()
        notes: List[str] = []
        #: True when the kernel's verdict came *only* from a self hit we reject.
        rejected_self = False
        try:
            overall = self._checker.query(query)
            collided = bool(overall.collided)
            self_pairs: List[pose_score.CollisionPair] = []
            self_min: Optional[float] = None
            self_note = ""
            visual_rows: Optional[List[Dict[str, Any]]] = None
            if self._visual is not None:
                visual_rows = self._visual.measure(
                    frames, tolerance_mm=_VISUAL_CLASH_TOLERANCE_MM
                )
            if visual_rows is not None:
                # The drawn arm's own visual primitives are the authority for
                # self collision whenever a URDF is loaded: the capsule radii
                # are unconfirmed placeholders, and at the operator's reported
                # pose they stayed 50 mm apart on a visibly interpenetrating
                # elbow.  ``visual_rows == []`` is a real "clear" verdict, not
                # a fallback.
                self_note = "自碰撞按 URDF 视觉图元判定（关节枢轴球内嵌套豁免）"
                for row in visual_rows:
                    first = int(row["link_index"])
                    second = int(row["other_index"])
                    primitives = tuple(int(value) for value in row.get("primitives", ()))
                    self_pairs.append(
                        pose_score.CollisionPair(
                            link_index=first,
                            target=f"自碰撞（连杆 {first + 1} 与连杆 {second + 1}）",
                            distance_mm=-float(row["depth_mm"]),
                            self_collision=True,
                            other_link_index=second,
                            primitives=(primitives[0], primitives[1])
                            if len(primitives) >= 2
                            else (),
                        )
                    )
                if self_pairs:
                    self_min = min(pair.distance_mm for pair in self_pairs)
            else:
                self_pairs, self_min, self_note = self._self_collision(
                    capsules, safety_margin_mm
                )
            if self_note and self_pairs:
                notes.append(self_note)
            if overall.self_collision:
                # The kernel called *something* a self hit.  Either we agree
                # (a pair was added) or we must say why we did not, because a
                # silent disagreement here is exactly the "arm always in
                # collision" defect this refinement exists to remove.
                if not self_pairs:
                    notes.append(
                        "内核胶囊自碰撞判定未采纳：以 URDF 视觉图元判定为准"
                        if visual_rows is not None
                        else "内核自碰撞判定未采纳：命中对在关节处共享端点（零长度连杆）"
                    )
                    # ``mesh_index == -2`` means the hit was between two links,
                    # so nothing else can justify the flag: the arm is exactly as
                    # clear as the geometric pass says.  Keep the flag only when
                    # the hit involves the workpiece (-1) or an obstacle (>= 0).
                    if int(getattr(overall, "mesh_index", 0)) == -2:
                        collided = False
                        rejected_self = True
            collided = collided or bool(self_pairs)
            if self_min is not None and (minimum is None or self_min < minimum):
                minimum = self_min
            pairs.extend(self_pairs)
            # The single hit only carries the global minimum; one query per
            # capsule is what turns it into a list of offending links.
            for capsule in capsules:
                single = self._checker.make_query([capsule])
                single.safety_margin_mm = float(safety_margin_mm)
                if mode is not None:
                    single.mode = mode
                hit = self._checker.query(single)
                distance = float(hit.min_distance_mm)
                if not math.isfinite(distance):
                    continue
                if minimum is None or distance < minimum:
                    minimum = distance
                collided = collided or bool(hit.collided)
                if distance <= max(float(safety_margin_mm), 0.0) + 2.0:
                    pairs.append(
                        pose_score.CollisionPair(
                            link_index=int(getattr(capsule, "link_index", -1)),
                            target=names(hit.mesh_index),
                            distance_mm=distance,
                        )
                    )
        except Exception as exc:
            return pose_score.CollisionReport(
                available=False,
                detail=f"碰撞查询失败：{type(exc).__name__}: {exc}",
                safety_margin_mm=float(safety_margin_mm),
            )
        if minimum is None and not rejected_self and math.isfinite(float(overall.min_distance_mm)):
            # The global minimum is only a usable clearance when the kernel's
            # own verdict was not a rejected self hit -- otherwise this would
            # put the phantom ``-(r_a + r_b)`` straight back on the HUD.
            minimum = float(overall.min_distance_mm)
        if minimum is None and not collided:
            # Nothing inside the margin: the clearance is at least the margin
            # plus whatever the exact tier reported as its lower bound.
            minimum = None
        dedup: Dict[Tuple[int, str], pose_score.CollisionPair] = {}
        for pair in sorted(pairs, key=lambda item: item.distance_mm):
            dedup.setdefault((pair.link_index, pair.target), pair)
        return pose_score.CollisionReport(
            available=True,
            collided=collided or (minimum is not None and minimum <= 0.0),
            min_distance_mm=minimum,
            safety_margin_mm=float(safety_margin_mm),
            pairs=list(dedup.values()),
            detail=" · ".join([text for text in [self.detail, *notes] if text]),
            link_source="link_frames",
        )

    def clear(
        self,
        link_frames: Sequence[Any],
        *,
        safety_margin_mm: float = 5.0,
        sensor_offset_mm: float = 0.0,
    ) -> bool:
        """Boolean form of the ``measure(...)`` clearance verdict.

        ``measure`` enumerates every offending link pair for the HUD and pays
        one collision query per capsule for that list.  The planner only needs
        ``available and not collided and not pairs``, which is equivalent to
        "no capsule comes within ``margin + 2 mm`` of the scene and no
        non-adjacent capsule pair self-collides within ``margin``".  One scene
        query (``query_scene_only``, no self-collision override) plus the
        geometric self pass decides exactly that without the per-capsule
        enumeration.
        """
        if self._checker is None:
            return False
        raw_frames = list(link_frames)
        try:
            frames = [
                np.asarray(frame, dtype=float).reshape(4, 4).tolist()
                for frame in raw_frames
            ]
        except Exception:
            return False
        if len(frames) < 2:
            return False
        core = self._core
        mode = _collision_mode(core, self.mode_name)
        margin = float(safety_margin_mm)
        threshold = max(margin, 0.0) + 2.0
        try:
            capsules = self._checker.build_link_capsules(frames, float(sensor_offset_mm))
            query = self._checker.make_query(capsules)
            query.safety_margin_mm = threshold
            if mode is not None:
                query.mode = mode
            scene_clear = getattr(self._checker, "query_scene_clear", None)
            if callable(scene_clear):
                # Margin-pruned boolean traversal: same predicate as
                # ``querySceneOnly(...).collided`` without tracking the exact
                # minimum distance over the whole scene.
                if not bool(scene_clear(query)):
                    return False
            else:
                hit = self._checker.query_scene_only(query)
                distance = float(hit.min_distance_mm)
                if bool(hit.collided) or (math.isfinite(distance) and distance <= threshold):
                    return False
        except Exception:
            return False
        if self._visual is not None:
            verdict = self._visual.clear(
                raw_frames, tolerance_mm=_VISUAL_CLASH_TOLERANCE_MM
            )
            if verdict is not None:
                return bool(verdict)
        try:
            self_clear = getattr(self._checker, "self_collision_clear", None)
            if callable(self_clear):
                return bool(self_clear(capsules, margin))
            pairs, _minimum, _note = self._self_collision(capsules, margin)
        except Exception:
            return False
        return not pairs

    @staticmethod
    def _segment_distance(
        first: Tuple[np.ndarray, np.ndarray], second: Tuple[np.ndarray, np.ndarray]
    ) -> float:
        """Shortest distance between two 3D segments (Ericson, clamped)."""
        p1, q1 = first
        p2, q2 = second
        d1 = q1 - p1
        d2 = q2 - p2
        r = p1 - p2
        a = float(d1 @ d1)
        e = float(d2 @ d2)
        f = float(d2 @ r)
        tiny = 1e-12
        if a <= tiny and e <= tiny:
            return float(np.linalg.norm(r))
        if a <= tiny:
            s = 0.0
            t = min(1.0, max(0.0, f / e))
        else:
            c = float(d1 @ r)
            if e <= tiny:
                t = 0.0
                s = min(1.0, max(0.0, -c / a))
            else:
                b = float(d1 @ d2)
                denominator = a * e - b * b
                s = (
                    min(1.0, max(0.0, (b * f - c * e) / denominator))
                    if denominator > tiny
                    else 0.0
                )
                t = (b * s + f) / e
                if t < 0.0:
                    t = 0.0
                    s = min(1.0, max(0.0, -c / a))
                elif t > 1.0:
                    t = 1.0
                    s = min(1.0, max(0.0, (b - c) / a))
        return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))

    def _self_collision(
        self, capsules: Sequence[Any], margin_mm: float
    ) -> Tuple[List[pose_score.CollisionPair], Optional[float], str]:
        """Non-adjacent capsule pairs that actually touch, and the closest one.

        The kernel's own pass skips pairs whose ``link_index`` differs by <= 1,
        which assumes every capsule spans a *distinct* frame pair.  A URDF with
        a zero-length link breaks that assumption: two capsules that share a
        frame point are then two indices apart and get reported as a deep
        penetration at every pose (measured on the demo arm at q=0: link 1 vs
        link 3, -125 mm, i.e. exactly ``-(r_a + r_b)``).

        The rule here is geometric instead of index-based: capsules that meet at
        a shared endpoint are *connected* -- the arm cannot collide with itself
        at a joint -- everything else must clear the margin.  The capsule set is
        still the kernel's (``build_link_capsules``), so the envelope is the one
        the planner uses; only the adjacency test is refined.

        The pairwise geometry is evaluated for all capsule pairs at once; the
        Ericson closest-point branches run element-wise with the same
        operations as the scalar reference.
        """
        rows = list(capsules)
        count = len(rows)
        if count < 2:
            return [], None, ""

        def xyz(value: Any) -> np.ndarray:
            return np.asarray(value, dtype=float).reshape(3)

        a = np.asarray([xyz(getattr(row, "a", (0.0, 0.0, 0.0))) for row in rows])
        b = np.asarray([xyz(getattr(row, "b", (0.0, 0.0, 0.0))) for row in rows])
        radii = np.asarray(
            [float(getattr(row, "radius_mm", 0.0) or 0.0) for row in rows], dtype=float
        )
        first_idx, second_idx = np.triu_indices(count, 1)
        p1 = a[first_idx]
        q1 = b[first_idx]
        p2 = a[second_idx]
        q2 = b[second_idx]
        connected = (
            (np.linalg.norm(p1 - p2, axis=1) <= 1e-6)
            | (np.linalg.norm(p1 - q2, axis=1) <= 1e-6)
            | (np.linalg.norm(q1 - p2, axis=1) <= 1e-6)
            | (np.linalg.norm(q1 - q2, axis=1) <= 1e-6)
        )
        d1 = q1 - p1
        d2 = q2 - p2
        r = p1 - p2
        aa = np.einsum("ij,ij->i", d1, d1)
        ee = np.einsum("ij,ij->i", d2, d2)
        ff = np.einsum("ij,ij->i", d2, r)
        cc = np.einsum("ij,ij->i", d1, r)
        bb = np.einsum("ij,ij->i", d1, d2)
        tiny = 1e-12
        both = (aa <= tiny) & (ee <= tiny)
        a_small = (aa <= tiny) & ~both
        e_small = (ee <= tiny) & ~both
        general = ~both & ~a_small & ~e_small
        safe_a = np.where(aa > tiny, aa, 1.0)
        safe_e = np.where(ee > tiny, ee, 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_a = np.clip(ff / safe_e, 0.0, 1.0)
            s_e = np.clip(-cc / safe_a, 0.0, 1.0)
            denom = aa * ee - bb * bb
            s_g = np.where(denom > tiny, (bb * ff - cc * ee) / np.where(denom > tiny, denom, 1.0), 0.0)
            s_g = np.clip(s_g, 0.0, 1.0)
            t_g = (bb * s_g + ff) / safe_e
            t_neg = t_g < 0.0
            t_pos = t_g > 1.0
            s_neg = np.clip(-cc / safe_a, 0.0, 1.0)
            s_pos = np.clip((bb - cc) / safe_a, 0.0, 1.0)
        s_g = np.where(t_neg, s_neg, s_g)
        t_g = np.where(t_neg, 0.0, t_g)
        s_g = np.where(t_pos, s_pos, s_g)
        t_g = np.where(t_pos, 1.0, t_g)
        s = np.select([both, a_small, e_small, general], [0.0, 0.0, s_e, s_g], default=0.0)
        t = np.select([both, a_small, e_small, general], [0.0, t_a, 0.0, t_g], default=0.0)
        delta = (p1 + d1 * s[:, None]) - (p2 + d2 * t[:, None])
        distance = (
            np.linalg.norm(delta, axis=1) - radii[first_idx] - radii[second_idx]
        )
        valid = ~connected
        minimum = float(np.min(distance[valid])) if bool(np.any(valid)) else None
        hit = valid & (distance <= max(0.0, float(margin_mm)))
        pairs: List[pose_score.CollisionPair] = []
        for index in np.flatnonzero(hit):
            i = int(first_idx[index])
            j = int(second_idx[index])
            first = rows[i]
            second = rows[j]
            first_link = int(getattr(first, "link_index", i)) + 1
            second_link = int(getattr(second, "link_index", j)) + 1
            pairs.append(
                pose_score.CollisionPair(
                    link_index=int(getattr(first, "link_index", i)),
                    target=f"自碰撞（连杆 {first_link} 与连杆 {second_link}）",
                    distance_mm=float(distance[index]),
                    self_collision=True,
                    other_link_index=int(getattr(second, "link_index", j)),
                )
            )
        note = ""
        if pairs:
            note = "自碰撞按几何相邻性判定（共享端点的连杆视为连接，不计碰撞）"
        return pairs, minimum, note

    def _mesh_names(self) -> Callable[[int], str]:
        """``mesh_index`` -> human name (-1 workpiece, >=0 obstacle, -2 self)."""
        names = list(self._names)

        def resolve(index: int) -> str:
            if index == -1:
                return "工件"
            if index == -2:
                return "机械臂自身"
            if 0 <= index < len(names):
                return names[index]
            return f"障碍物 {index}"

        return resolve


# ---------------------------------------------------------------------------
# Continuity
# ---------------------------------------------------------------------------
def singular_ratio(
    forward: Callable[[Sequence[float]], Any],
    q: Sequence[float],
    *,
    step: float = 1e-4,
    length_scale_mm: float = 400.0,
) -> Optional[float]:
    """``sigma_min / sigma_max`` of the numerical 6xN Jacobian at ``q``.

    A ratio rather than an absolute smallest singular value: the useful
    information is "how close is this pose to a rank-deficient configuration",
    and that is scale-free.  ``None`` when the caller has no forward kinematics
    (a bare test workspace), so the metric can be honestly absent instead of
    being invented as 1.0.

    The linear block is in mm/rad and the angular block in rad/rad, so the raw
    matrix has two different units in it and its smallest singular value is
    meaningless without a length to divide by -- at the demo arm the raw ratio
    sat at 3e-4 *everywhere*, singular or not.  Dividing the linear rows by
    ``length_scale_mm`` (the arm's characteristic lever length, default 400 mm)
    makes the comparison dimensionless; measured on the demo arm over 3000
    random poses the ratio then spans 0.000 (a genuinely singular pose) to
    ~0.039, so a 0.02 threshold separates the last decile.
    """
    if forward is None:
        return None
    base = np.asarray(q, dtype=float).reshape(-1)
    if base.size == 0:
        return None
    scale = float(length_scale_mm) if math.isfinite(float(length_scale_mm)) else 400.0
    if scale <= 0.0:
        scale = 400.0
    try:
        home = np.asarray(forward(base), dtype=float)
    except Exception:
        return None
    if home.shape != (4, 4) or not np.all(np.isfinite(home)):
        return None
    columns: List[np.ndarray] = []
    for index in range(base.size):
        probe = base.copy()
        probe[index] += step
        try:
            moved = np.asarray(forward(probe), dtype=float)
        except Exception:
            return None
        if moved.shape != (4, 4) or not np.all(np.isfinite(moved)):
            return None
        linear = (moved[:3, 3] - home[:3, 3]) / step / scale
        delta = moved[:3, :3] @ home[:3, :3].T
        angle = math.acos(max(-1.0, min(1.0, (float(np.trace(delta)) - 1.0) * 0.5)))
        if abs(angle) < 1e-9:
            angular = np.zeros(3)
        else:
            axis = np.array(
                [
                    delta[2, 1] - delta[1, 2],
                    delta[0, 2] - delta[2, 0],
                    delta[1, 0] - delta[0, 1],
                ]
            )
            norm = float(np.linalg.norm(axis))
            axis = axis / norm if norm > 1e-12 else np.zeros(3)
            angular = axis * (angle / step)
        columns.append(np.concatenate([linear, angular]))
    matrix = np.column_stack(columns)
    try:
        values = np.linalg.svd(matrix, compute_uv=False)
    except np.linalg.LinAlgError:  # pragma: no cover - non-finite input
        return None
    if len(values) == 0:
        return None
    largest = float(values[0])
    if largest <= 0.0:
        return 0.0
    return float(values[-1]) / largest


@dataclass
class ContinuityProbe:
    """Rolling joint-space history, plus the planned series' own smoothness."""

    capacity: int = 240
    times: List[float] = field(default_factory=list)
    poses: List[List[float]] = field(default_factory=list)

    def clear(self) -> None:
        self.times.clear()
        self.poses.clear()

    def push(self, now: float, q: Sequence[float]) -> bool:
        """Records one pose; a repeated vector is not a new sample."""
        values = [float(value) for value in q]
        if self.poses and self.poses[-1] == values:
            return False
        self.times.append(float(now))
        self.poses.append(values)
        overflow = len(self.poses) - max(2, int(self.capacity))
        if overflow > 0:
            del self.times[:overflow]
            del self.poses[:overflow]
        return True


def _series_metrics(
    poses: Sequence[Sequence[float]],
    times: Optional[Sequence[Optional[float]]],
    *,
    hard_jump: float,
) -> Tuple[List[pose_score.JumpEvent], float, int, int, float, float]:
    """Jump list, maximum jump (and where), plus peak speed and acceleration."""
    jumps: List[pose_score.JumpEvent] = []
    maximum = 0.0
    max_at = -1
    max_joint = -1
    peak_speed = 0.0
    peak_accel = 0.0
    #: One entry per measured segment: ``(speed_deg_s, midpoint_time)``.  The
    #: midpoint matters: a segment's speed belongs to the middle of its time
    #: interval, so acceleration is a difference of adjacent segment speeds
    #: over the distance between their midpoints -- not over the raw station
    #: gap, which double-counts the span.
    segments: List[Tuple[float, Optional[float]]] = []
    for index in range(1, len(poses)):
        previous = np.asarray(poses[index - 1], dtype=float)
        current = np.asarray(poses[index], dtype=float)
        if previous.shape != current.shape:
            continue
        delta = np.abs(current - previous)
        delta = np.where(np.isfinite(delta), delta, 0.0)
        if delta.size == 0:
            continue
        joint = int(np.argmax(delta))
        jump = float(np.degrees(delta[joint]))
        if jump > maximum:
            maximum, max_at, max_joint = jump, index - 1, joint
        speed = 0.0
        midpoint: Optional[float] = None
        if times is not None:
            first = times[index - 1] if index - 1 < len(times) else None
            second = times[index] if index < len(times) else None
            if first is not None and second is not None:
                span = float(second) - float(first)
                if span > 1e-6:
                    speed = jump / span
                    midpoint = 0.5 * (float(first) + float(second))
        segments.append((speed, midpoint))
        if jump > hard_jump * 0.5 or speed > 0.0:
            jumps.append(
                pose_score.JumpEvent(
                    index=index - 1, jump_deg=jump, joint=joint, speed_deg_s=speed
                )
            )
        peak_speed = max(peak_speed, speed)
    for index in range(1, len(segments)):
        previous_speed, previous_mid = segments[index - 1]
        current_speed, current_mid = segments[index]
        if previous_mid is None or current_mid is None:
            continue
        delta_t = current_mid - previous_mid
        if delta_t <= 1e-6:
            continue
        peak_accel = max(
            peak_accel, abs(current_speed - previous_speed) / delta_t
        )
    jumps.sort(key=lambda event: -event.jump_deg)
    return jumps, maximum, max_at, max_joint, peak_speed, peak_accel


def _limit_fraction(
    q: Sequence[float], limits: Optional[Sequence[Sequence[float]]]
) -> Tuple[float, int]:
    """Largest share of its own travel range any joint has consumed."""
    if not limits:
        return 0.0, -1
    worst = 0.0
    worst_index = -1
    for index, value in enumerate(q):
        if index >= len(limits):
            break
        low, high = float(limits[index][0]), float(limits[index][1])
        if not (high > low):
            continue
        middle = 0.5 * (low + high)
        half = 0.5 * (high - low)
        fraction = abs(float(value) - middle) / half
        if fraction > worst:
            worst, worst_index = fraction, index
    return min(1.0, worst), worst_index


def _padded_limits(
    q: Sequence[float], limits: Optional[Sequence[Sequence[float]]]
) -> List[Tuple[float, float]]:
    """One ``(low, high)`` per joint, defaulting a missing row to ``[-pi, pi]``.

    A pose is often scored before the URDF limits are wired in (a head-less
    test, a payload without ``joint_limits``).  Inventing "no travel" there
    would make every pose look like it sits on a stop, and skipping the joint
    would silently drop it from the comfort average, so the widest symmetric
    travel a revolute joint can have is used instead.
    """
    rows: List[Tuple[float, float]] = []
    for index in range(len(q)):
        pair: Any = limits[index] if (limits and index < len(limits)) else None
        low, high = -math.pi, math.pi
        if pair is not None:
            try:
                low, high = float(pair[0]), float(pair[1])
            except (TypeError, IndexError, ValueError):
                low, high = -math.pi, math.pi
        if not (high > low):
            low, high = -math.pi, math.pi
        rows.append((low, high))
    return rows


def _comfort(q: Sequence[float], limits: Sequence[Sequence[float]]) -> float:
    """0..1 posture comfort: 1 at mid-travel, 0 near a joint limit.

    Same travel fraction the target-pose sampler uses (``fraction =
    |q - centre| / half``), but the cost blends the mean fourth power with
    the **worst** joint's fourth power (weight 0.6).  The mean alone dilutes
    one twisted joint across five comfortable ones -- a wrist wound to 264°
    still averaged 85 % comfortable, which is exactly the "别扭位姿却得高分"
    report.  The linear knee ``1 - 3c`` hits 0 where the posture is genuinely
    cramped, so the panel shows a percentage an operator can argue with.
    """
    if not len(q) or len(limits) != len(q):
        return 0.0
    total = 0.0
    worst = 0.0
    for index, value in enumerate(q):
        low, high = float(limits[index][0]), float(limits[index][1])
        middle = 0.5 * (low + high)
        half = max(0.5 * (high - low), 1e-6)
        fraction = min(1.0, abs(float(value) - middle) / half)
        fourth = fraction ** 4
        total += fourth
        worst = max(worst, fourth)
    cost = total / float(len(q)) + 0.6 * worst
    return max(0.0, 1.0 - 3.0 * cost)


# ---------------------------------------------------------------------------
# Coverage mapping
# ---------------------------------------------------------------------------
_BUCKETS: Dict[str, str] = {
    "out_of_fov": "fov",
    "behind_sensor": "fov",
    "projector_outside_fov": "fov",
    "out_of_dof": "dof",
    "incidence": "incidence",
    "projector_incidence": "incidence",
    "occluded": "occluded",
    "low_modulation": "quality",
    "low_contrast": "quality",
    "specular_glare": "quality",
    "saturated": "quality",
}


def coverage_report(
    scan_result: Any, *, target: float = 0.95, overlap_ratio: float = 0.0
) -> pose_score.CoverageReport:
    """Maps a :class:`sim.scan_coverage.ScanResult` onto the score's vocabulary."""
    if scan_result is None:
        return pose_score.CoverageReport(available=False, target=float(target), detail="覆盖尚未评估")
    if not getattr(scan_result, "available", False):
        return pose_score.CoverageReport(
            available=False,
            target=float(target),
            detail=str(getattr(scan_result, "detail", "") or "覆盖不可用"),
        )
    reasons = {str(key): int(value) for key, value in (getattr(scan_result, "reasons", None) or {}).items()}
    buckets: Dict[str, int] = {}
    for code, count in reasons.items():
        bucket = _BUCKETS.get(code)
        if bucket is None:
            bucket = "quality"
        buckets[bucket] = buckets.get(bucket, 0) + int(count)
    return pose_score.CoverageReport(
        available=True,
        total=int(getattr(scan_result, "total", 0) or 0),
        covered=int(getattr(scan_result, "covered", 0) or 0),
        ratio=float(getattr(scan_result, "ratio", 0.0) or 0.0),
        target=float(target),
        overlap_ratio=float(overlap_ratio),
        reasons=reasons,
        buckets=buckets,
        detail=str(getattr(scan_result, "detail", "") or ""),
    )


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
@dataclass
class PoseInputs:
    """Everything one evaluation needs, assembled by the workspace."""

    joint_angles: Sequence[float] = ()
    external_axis_deg: float = 0.0
    link_frames: Sequence[Any] = ()
    sensor_matrix: Optional[np.ndarray] = None
    markers: Mapping[str, Any] = field(default_factory=dict)
    cameras: Sequence[Mapping[str, Any]] = ()
    coverage: Any = None
    coverage_target: float = 0.95
    overlap_ratio: float = 0.0
    safety_margin_mm: float = 5.0
    sensor_offset_mm: float = 0.0
    limits: Sequence[Sequence[float]] = ()
    station_index: int = -1
    timestamp: float = 0.0
    #: Planned station series ``[(q, t)]``; when present the continuity score
    #: describes the plan rather than the last few manual jogs.
    series: Optional[Sequence[Tuple[Sequence[float], Optional[float]]]] = None
    series_index: int = -1
    #: Skip the collision / tracker passes (playback heatmap fills the panel
    #: one station per tick and must not also pay for the live pose).
    collision: bool = True
    tracker: bool = True
    #: Shared exact line-of-sight test (``camera_sim.RayOccluder``) or None.
    occluder: Any = None
    #: Mesh occluder layers ``[(vertices, triangles), ...]`` used only when
    #: ``occluder`` is None (head-less workspaces without a drawable scene).
    #: The workspace fills this with the workpiece *and* the imported turntable /
    #: rail / fixture bodies so a marker hidden behind a rail is still blocked
    #: on the mesh-only fallback path.
    occluders: Sequence[Tuple[Any, Any]] = ()


def _pixel_ray_cached(
    model: Tuple[np.ndarray, np.ndarray, float, float, float, float],
    u: float,
    v: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Same ray as ``camera_sim._pixel_ray`` from a precomputed camera basis.

    The per-marker triangulation used to rebuild the quaternion matrix and
    intrinsics for every candidate; the basis is fixed for the whole gate.
    """
    origin, rotation, fx, fy, cx, cy = model
    direction = rotation @ np.array([(u - cx) / fx, -(v - cy) / fy, -1.0])
    norm = float(np.linalg.norm(direction))
    return origin, direction / (norm if norm > 1e-12 else 1.0)


class ScoreEngine:
    """Owns the probes, the configuration and the running history.

    One instance per workspace.  Every public method is safe to call on a
    head-less box: a probe that cannot run returns an ``available=False``
    report with the reason, which the panel prints instead of a zero.
    """

    def __init__(
        self,
        config: Optional[pose_score.ScoreConfig] = None,
        *,
        core: Any = None,
        forward_kinematics: Optional[Callable[[Sequence[float]], Any]] = None,
    ) -> None:
        self.config = config or pose_score.load_config()
        self.forward_kinematics = forward_kinematics
        self.collision = CollisionProbe(core)
        self.continuity = ContinuityProbe()
        self.history = pose_score.ScoreHistory(capacity=96)
        self.last: Optional[pose_score.PoseStateSnapshot] = None
        #: The five raw reports behind :attr:`last`.  The panel needs them to
        #: turn "碰撞 0 分" into "关节 3 ↔ 工件, -25 mm" and an alert's
        #: 「定位」 into a real jump instead of a label guess.
        self.last_reports: Dict[str, Any] = {}
        self._sequence = 0
        self._station_time: Dict[int, float] = {}

    # -- scene ---------------------------------------------------------
    def configure_scene(
        self,
        workpiece: Mapping[str, Any],
        obstacles: Sequence[Mapping[str, Any]],
        radii_mm: Sequence[float],
        *,
        fidelity: str = "mid",
        obstacle_names: Sequence[str] = (),
        urdf: Any = None,
    ) -> bool:
        self.collision._names = [str(name) for name in obstacle_names]
        return self.collision.configure(
            workpiece, obstacles, radii_mm, fidelity=fidelity, urdf=urdf
        )

    # -- per-dimension measures ----------------------------------------
    def measure_collision(
        self, frames: Sequence[Any], *, margin_mm: float, sensor_offset_mm: float = 0.0
    ) -> pose_score.CollisionReport:
        return self.collision.measure(
            frames, safety_margin_mm=margin_mm, sensor_offset_mm=sensor_offset_mm
        )

    def tracker_at_least(
        self,
        markers: Mapping[str, Any],
        cameras: Sequence[Mapping[str, Any]],
        *,
        required: int,
        ray_occluder: Any = None,
    ) -> bool:
        """Cheap boolean form of ``measure_tracker(...).matched >= required``.

        ``matched`` is a per-marker conjunction -- both cameras' visibility
        gates, the stereo detection gates and triangulation consistency -- so
        the count can stop as soon as ``required`` markers are proven, and the
        expensive 9-probe occlusion rays are only cast for the few markers that
        first pass every projection / incidence / size gate.  Returns the same
        boolean as the full report; callers that need the counts keep using
        :meth:`measure_tracker`.
        """
        ids = [str(value) for value in (markers.get("ids") or [])]
        expected = len(ids)
        required = max(1, int(required))
        if expected == 0 or required > expected:
            return False
        positions = np.asarray(markers.get("positions"), dtype=float).reshape(-1, 3)
        if len(positions) != expected or ray_occluder is None:
            return False
        raw_normals = markers.get("normals")
        normals: Optional[np.ndarray] = None
        if raw_normals is not None and len(raw_normals) == expected:
            normals = np.asarray(raw_normals, dtype=float).reshape(-1, 3)
            lengths = np.linalg.norm(normals, axis=1)
            normals = np.divide(
                normals,
                np.where(lengths > 1e-9, lengths, 1.0)[:, None],
                out=np.zeros_like(normals),
                where=lengths[:, None] > 1e-9,
            )
        diameter = float(markers.get("diameter_mm") or 8.0)
        diameters = list(markers.get("diameters_mm") or [])
        radii = np.asarray(
            [
                0.5 * (float(diameters[i]) if len(diameters) == expected else diameter)
                for i in range(expected)
            ],
            dtype=float,
        )
        camera_list = list(cameras)[:2]
        if len(camera_list) < 2:
            return False
        model = camera_sim.MarkerDetectionModel()
        width, height = DEFAULT_CAMERA_SIZE
        margin_px = 14
        min_px = float(self.config.tracker_min_marker_px)
        min_cosine = math.cos(math.radians(float(model.max_incidence_deg)))
        detector_focal = model.detector_focal()
        # Per-camera cheap geometry: everything except the occlusion rays and
        # the stereo triangulation.  Each tuple holds arrays aligned to ids.
        geometry: List[Tuple[Any, ...]] = []
        for camera in camera_list:
            fov = float(camera.get("fov_deg") or 60.0)
            origin = np.asarray(
                camera.get("position_mm") or (0.0, 0.0, 0.0), dtype=float
            ).reshape(3)
            k1 = float(camera.get("k1", 0.0))
            k2 = float(camera.get("k2", 0.0))
            p1 = float(camera.get("p1", 0.0))
            p2 = float(camera.get("p2", 0.0))
            if k1 == 0.0 and k2 == 0.0 and p1 == 0.0 and p2 == 0.0:
                # Ideal lens: the distortion pass reduces to x*1+0 / y*1+0
                # and the visibility pass is the same pinhole projection, so
                # one projection and one intrinsics call serve both gates.
                u, v, depth = camera_sim.project_with_distortion(
                    positions, camera, fov, width, height
                )
                _fx, fy, _cx, _cy = camera_sim.camera_intrinsics(
                    fov, width, height
                )
                vu, vv, vdepth = u, v, depth
                vfy = fy
            else:
                u, v, depth = camera_sim.project_with_distortion(
                    positions, camera, fov, width, height, k1, k2, p1, p2
                )
                _fx, fy, _cx, _cy = camera_sim.camera_intrinsics(
                    fov, width, height
                )
                # The visibility pass projects with the ideal pinhole (no lens
                # coefficients) exactly like ``marker_visibility``.
                vu, vv, vdepth = camera_sim.project_with_distortion(
                    positions, camera, fov, width, height
                )
                _vfx, vfy, _vcx, _vcy = camera_sim.camera_intrinsics(
                    fov, width, height
                )
            inside = (
                (vdepth > 1.0)
                & (vu >= margin_px)
                & (vu < width - margin_px)
                & (vv >= margin_px)
                & (vv < height - margin_px)
            )
            vis_diameters = np.where(
                inside,
                np.maximum(1.0, vfy * diameter / np.maximum(1.0, vdepth)),
                0.0,
            )
            vis_ok = inside & ~(vis_diameters < min_px)
            stereo_ok = (
                (depth > 1.0)
                & (depth <= float(model.max_range_mm))
                & (u >= margin_px)
                & (u < width - margin_px)
                & (v >= margin_px)
                & (v < height - margin_px)
            )
            shape_score = np.ones(expected, dtype=float)
            if normals is not None:
                to_camera = origin[None, :] - positions
                distance = np.linalg.norm(to_camera, axis=1)
                safe = np.where(distance > 1e-9, distance, 1.0)
                view = to_camera / safe[:, None]
                cosine = np.einsum("ij,ij->i", normals, view)
                near = distance <= 1e-9
                stereo_ok &= near | (
                    (cosine >= min_cosine)
                    & (np.abs(cosine) >= model.min_ellipse_ratio)
                )
                shape_score = np.where(
                    near,
                    1.0,
                    np.clip(
                        (np.abs(cosine) - model.min_ellipse_ratio)
                        / max(1e-6, 1.0 - model.min_ellipse_ratio),
                        0.0,
                        1.0,
                    ),
                )
            blob_px = detector_focal * diameter / np.maximum(1.0, depth)
            stereo_ok &= blob_px >= model.min_blob_px
            size_score = np.clip(
                (blob_px - model.min_blob_px)
                / max(1e-6, 3.0 * model.min_blob_px),
                0.0,
                1.0,
            )
            geometry.append(
                (origin, fov, u, v, shape_score, size_score, vis_ok & stereo_ok)
            )
        left, right = geometry
        # Per-camera pixel-ray basis (origin, rotation, intrinsics) built once
        # for the triangulation of every candidate marker.
        ray_models = []
        for camera, geom in zip(camera_list, geometry):
            fx_c, fy_c, cx_c, cy_c = camera_sim.camera_intrinsics(
                geom[1], width, height
            )
            ray_models.append(
                (
                    np.asarray(
                        camera.get("position_mm", [0.0, 0.0, 0.0]), dtype=float
                    ),
                    camera_sim.sensor_views.quaternion_to_matrix(
                        camera.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
                    ),
                    fx_c,
                    fy_c,
                    cx_c,
                    cy_c,
                )
            )
        # A marker can only match when both sides pass every non-occlusion
        # condition and even perfect visibility clears the quality gate.
        upper_left = 0.40 * left[4] + 0.35 * left[5] + 0.25
        upper_right = 0.40 * right[4] + 0.35 * right[5] + 0.25
        candidates = np.flatnonzero(
            left[6]
            & right[6]
            & (upper_left >= model.min_quality)
            & (upper_right >= model.min_quality)
        )
        if candidates.size < required:
            return False
        # Strongest-looking markers first so the early exit triggers after a
        # handful of ray casts; the count itself is order-independent.
        strength = upper_left[candidates] + upper_right[candidates]
        order = candidates[np.argsort(-strength, kind="stable")]
        matched = 0
        cursor = 0
        total = int(order.size)
        min_visible = float(model.min_visible_fraction)
        while cursor < total:
            # Cast rays for a small chunk of markers at once (one call per
            # camera) so the numpy/BVH call overhead is amortised while the
            # early exit still stops after about ``required`` matches.
            need = required - matched
            chunk_size = max(1, min(total - cursor, max(need, 8)))
            chunk = order[cursor : cursor + chunk_size]
            cursor += chunk_size
            fractions: List[np.ndarray] = []
            for origin, _fov, _u, _v, _shape, _size, _ok in geometry:
                fractions.append(
                    np.asarray(
                        ray_occluder.visible_fractions(
                            origin,
                            positions[chunk],
                            normals[chunk] if normals is not None else None,
                            radii[chunk],
                        ),
                        dtype=float,
                    )
                )
            for local_index in range(len(chunk)):
                index = int(chunk[local_index])
                if any(
                    float(side[local_index]) < min_visible for side in fractions
                ):
                    continue
                accepted = True
                for side_index, side in enumerate(geometry):
                    value = float(fractions[side_index][local_index])
                    shape_score = float(side[4][index])
                    size_score = float(side[5][index])
                    visibility_score = float(
                        np.clip(
                            (value - model.min_visible_fraction)
                            / max(1e-6, 1.0 - model.min_visible_fraction),
                            0.0,
                            1.0,
                        )
                    )
                    quality = (
                        0.40 * shape_score + 0.35 * size_score + 0.25 * visibility_score
                    )
                    if quality < model.min_quality:
                        accepted = False
                        break
                if not accepted:
                    continue
                left_geom, right_geom = geometry
                u0 = float(left_geom[2][index])
                v0 = float(left_geom[3][index])
                u1 = float(right_geom[2][index])
                v1 = float(right_geom[3][index])
                ray_left = _pixel_ray_cached(ray_models[0], u0, v0)
                ray_right = _pixel_ray_cached(ray_models[1], u1, v1)
                model_point = np.asarray(positions[index], dtype=float).reshape(3)
                miss = max(
                    camera_sim._ray_point_distance(ray_left, model_point),
                    camera_sim._ray_point_distance(ray_right, model_point),
                )
                if miss > float(model.max_triangulation_mm):
                    continue
                point, _residual = camera_sim._triangulate(ray_left, ray_right)
                error = (
                    float(np.linalg.norm(point - model_point))
                    if point is not None
                    else miss
                )
                if error > float(model.max_triangulation_mm):
                    continue
                matched += 1
                if matched >= required:
                    return True
        return False

    def measure_tracker(
        self,
        markers: Mapping[str, Any],
        cameras: Sequence[Mapping[str, Any]],
        *,
        occluders: Sequence[Tuple[Any, Any]] = (),
        required: Optional[int] = None,
        ray_occluder: Optional[camera_sim.RayOccluder] = None,
    ) -> pose_score.TrackerReport:
        expected = len(markers.get("ids") or [])
        if expected == 0:
            return pose_score.TrackerReport(available=False, detail="没有可识别的标志点")
        # Both passes below need the same per-camera visibility fractions:
        # ``marker_visibility`` gates the marker map and ``stereo_detections``
        # scores each blob.  Computing the rays once instead of twice halves
        # the occlusion cost of every evaluated pose without changing either
        # verdict (same probe layout, same radii).
        shared_fractions: Optional[List[Any]] = None
        if ray_occluder is not None:
            try:
                marker_ids = [str(value) for value in (markers.get("ids") or [])]
                positions = np.asarray(markers.get("positions"), dtype=float).reshape(-1, 3)
                diameters = list(markers.get("diameters_mm") or [])
                diameter = float(markers.get("diameter_mm") or 8.0)
                raw_normals = markers.get("normals")
                facing = (
                    np.asarray(raw_normals, dtype=float).reshape(-1, 3)
                    if raw_normals is not None and len(raw_normals) == len(marker_ids)
                    else None
                )
                radii = np.asarray(
                    [
                        0.5 * (float(diameters[i]) if len(diameters) == len(marker_ids) else diameter)
                        for i in range(len(marker_ids))
                    ],
                    dtype=float,
                )
                shared_fractions = []
                for camera in list(cameras)[:2]:
                    origin = np.asarray(
                        camera.get("position_mm") or (0.0, 0.0, 0.0), dtype=float
                    ).reshape(3)
                    shared_fractions.append(
                        ray_occluder.visible_fractions(origin, positions, facing, radii)
                    )
            except Exception:  # pragma: no cover - fall back to per-pass rays
                shared_fractions = None
        visibility = marker_visibility(
            markers,
            cameras,
            occluders,
            min_diameter_px=self.config.tracker_min_marker_px,
            ray_occluder=ray_occluder,
            ray_fractions=shared_fractions,
        )
        visible_ids = list(visibility.get("visible") or [])
        # Recognition *geometry* comes from the same function the Tracker
        # previews draw: it projects every marker into both cameras, applies
        # the frame margin and pairs the survivors by ID.  Its per-camera lists
        # are taken unfiltered (``visible_ids=None``) because its verdict knows
        # nothing about occlusion or pixel size -- those are the two physical
        # filters this pass adds, and applying them *after* the shared
        # projection is what keeps "matched" on the HUD equal to the rings the
        # operator can count on the frame.
        reference = camera_sim.stereo_detections(
            cameras,
            markers,
            None,
            DEFAULT_CAMERA_SIZE[0],
            DEFAULT_CAMERA_SIZE[1],
            ray_occluder=ray_occluder,
            ray_fractions=shared_fractions,
        )
        per_camera = list(visibility.get("per_camera") or [])
        candidates = [
            set(str(value) for value in (entry.get("ids") or [])) for entry in per_camera
        ]
        while len(candidates) < 2:
            candidates.append(set())
        left_ids = [
            str(item["id"])
            for item in list(reference.get("left") or [])
            if str(item["id"]) in candidates[0]
        ]
        right_ids = [
            str(item["id"])
            for item in list(reference.get("right") or [])
            if str(item["id"]) in candidates[1]
        ]
        paired = [value for value in left_ids if value in set(right_ids)]
        left_only = [value for value in left_ids if value not in set(right_ids)]
        right_only = [value for value in right_ids if value not in set(left_ids)]
        reasons: Dict[str, int] = dict(visibility.get("reasons") or {})
        # A marker one camera saw and the other did not is a *stereo* failure,
        # which is a different fact from "no camera saw it".
        single = len(left_only) + len(right_only)
        if single:
            reasons["single_camera_only"] = single
        unseen = max(0, expected - len(visible_ids))
        if unseen:
            reasons["not_visible"] = unseen
        minimum = visibility.get("min_diameter_px")
        marker_ids = [str(value) for value in (markers.get("ids") or [])]
        paired_set = set(paired)
        return pose_score.TrackerReport(
            available=True,
            expected=expected,
            visible=len(visible_ids),
            detected=len(set(left_ids) | set(right_ids)),
            matched=len(paired),
            mismatched=0,
            left_only=len(left_only),
            right_only=len(right_only),
            min_confidence=(
                float(minimum) / max(1e-6, self.config.tracker_min_marker_px)
                if minimum is not None
                else 0.0
            ),
            required=int(required if required is not None else self.config.tracker_min_matched),
            detail=(
                f"遮挡几何 {visibility.get('occluder_triangles', 0)} 三角面"
                + ("（超出上限，近似）" if visibility.get("approximate") else "")
            ),
            reasons=reasons,
            missing=[value for value in marker_ids if value not in paired_set],
        )

    def measure_continuity(
        self,
        q: Sequence[float],
        *,
        limits: Sequence[Sequence[float]] = (),
        series: Optional[Sequence[Tuple[Sequence[float], Optional[float]]]] = None,
        series_index: int = -1,
        now: Optional[float] = None,
    ) -> pose_score.ContinuityReport:
        if series is not None and len(series) >= 2:
            poses = [list(item[0]) for item in series]
            times = [item[1] for item in series]
            jumps, maximum, max_at, max_joint, speed, accel = _series_metrics(
                poses, times, hard_jump=self.config.max_jump_deg
            )
            target = series_index if series_index >= 0 else len(poses) - 1
            current = poses[min(max(0, target), len(poses) - 1)]
            report = pose_score.ContinuityReport(
                available=True,
                samples=len(poses),
                max_jump_deg=maximum,
                max_jump_index=max_at,
                max_jump_joint=max_joint,
                max_speed_deg_s=speed,
                max_accel_deg_s2=accel,
                jumps=jumps,
                detail="站点序列（规划轨迹）",
            )
        else:
            if not self.continuity.poses:
                return pose_score.ContinuityReport(
                    available=False, detail="尚未观察到位姿变化"
                )
            current = list(q) if len(q) else list(self.continuity.poses[-1])
            jumps, maximum, max_at, max_joint, speed, accel = _series_metrics(
                self.continuity.poses, self.continuity.times, hard_jump=self.config.max_jump_deg
            )
            report = pose_score.ContinuityReport(
                available=True,
                samples=len(self.continuity.poses),
                max_jump_deg=maximum,
                max_jump_index=max_at,
                max_jump_joint=max_joint,
                max_speed_deg_s=speed,
                max_accel_deg_s2=accel,
                jumps=jumps,
                detail="示教位姿序列（实时）",
            )
        fraction, joint = _limit_fraction(current, limits)
        report.limit_fraction = fraction
        report.limit_joint = joint
        report.min_singular_ratio = singular_ratio(self.forward_kinematics, current)
        return report

    def measure_smoothness(
        self,
        q: Sequence[float],
        *,
        limits: Sequence[Sequence[float]] = (),
    ) -> pose_score.SmoothnessReport:
        """How comfortable *this pose* is, with no history involved.

        Three reads off the same pose: the numerical Jacobian's singular-value
        ratio (``None`` when there is no forward kinematics -- honestly absent
        rather than invented as 1.0), the posture comfort over the joints'
        travel ranges, and the largest share of its own travel any joint has
        spent.  Limits that were not supplied fall back to ``[-pi, pi]`` per
        joint, so a workspace without a URDF still gets a usable number.
        """
        values = [float(value) for value in q] if q is not None else []
        if not values:
            return pose_score.SmoothnessReport(
                available=False, detail="没有关节角"
            )
        static_limits = _padded_limits(values, limits)
        fraction, joint = _limit_fraction(values, static_limits)
        return pose_score.SmoothnessReport(
            available=True,
            singular_ratio=singular_ratio(self.forward_kinematics, values),
            limit_fraction=fraction,
            limit_joint=joint,
            comfort=_comfort(values, static_limits),
            detail="姿态平顺度（单姿态，非时序）",
        )

    # -- one snapshot --------------------------------------------------
    def observe(self, inputs: PoseInputs) -> pose_score.PoseStateSnapshot:
        """Scores one pose and records it in the history ring."""
        now = float(inputs.timestamp or time.monotonic())
        if inputs.collision:
            collision = self.measure_collision(
                inputs.link_frames,
                margin_mm=float(inputs.safety_margin_mm),
                sensor_offset_mm=float(inputs.sensor_offset_mm),
            )
        else:
            collision = pose_score.CollisionReport(
                available=False, detail="本次仅评估覆盖与姿态"
            )
        if inputs.tracker:
            tracker = self.measure_tracker(
                inputs.markers, inputs.cameras, required=self.config.tracker_min_matched,
                occluders=inputs.occluders,
                ray_occluder=inputs.occluder,
            )
        else:
            tracker = pose_score.TrackerReport(available=False, detail="本次未评估 Tracker")
        coverage = coverage_report(
            inputs.coverage,
            target=float(inputs.coverage_target or self.config.coverage_target),
            overlap_ratio=float(inputs.overlap_ratio),
        )
        continuity = self.measure_continuity(
            inputs.joint_angles,
            limits=inputs.limits,
            series=inputs.series,
            series_index=inputs.series_index,
            now=now,
        )
        smoothness = self.measure_smoothness(inputs.joint_angles, limits=inputs.limits)
        subs = [
            pose_score.score_collision(collision, self.config),
            pose_score.score_tracker(tracker, self.config),
            pose_score.score_coverage(coverage, self.config),
            pose_score.score_smoothness(smoothness, self.config),
            pose_score.score_continuity(continuity, self.config),
        ]
        self.last_reports = {
            "collision": collision,
            "tracker": tracker,
            "coverage": coverage,
            "smoothness": smoothness,
            "continuity": continuity,
        }
        self._sequence += 1
        snapshot = pose_score.combine(
            subs,
            self.config,
            timestamp=now,
            joint_angles=inputs.joint_angles,
            external_axis_deg=inputs.external_axis_deg,
            sensor_pose=(
                np.asarray(inputs.sensor_matrix, dtype=float).tolist()
                if inputs.sensor_matrix is not None
                else None
            ),
            tracker_markers=int(tracker.matched),
            station_index=int(inputs.station_index),
            sequence=self._sequence,
        )
        key = int(inputs.station_index) if inputs.station_index >= 0 else -1
        self.history.put(
            key,
            snapshot.total,
            {
                sub.key: (sub.score if sub.available else None)
                for sub in snapshot.sub_scores()
            },
        )
        self.last = snapshot
        return snapshot

    # -- planned series -------------------------------------------------
    def series_of(self, payload: Mapping[str, Any]) -> Optional[List[Tuple[Sequence[float], Optional[float]]]]:
        """``[(q, t)]`` for the planned stations, times from ``motion_timing``.

        Both come from the payload the CLI already publishes; nothing is
        recomputed here, so the heatmap describes the plan that was exported,
        not a second opinion about it.
        """
        stations = payload.get("station_joint_angles") or []
        if len(stations) < 2:
            return None
        times = self._station_times(payload, len(stations))
        return [
            ([float(value) for value in station], times[index] if times else None)
            for index, station in enumerate(stations)
        ]

    @staticmethod
    def _station_times(
        payload: Mapping[str, Any], count: int
    ) -> Optional[List[float]]:
        timing = payload.get("motion_timing") or {}
        for key in ("waypoint_times_s", "station_times_s", "waypoint_times"):
            values = timing.get(key)
            if isinstance(values, list) and len(values) >= count:
                try:
                    return [float(value) for value in values[:count]]
                except (TypeError, ValueError):
                    return None
        return None

    def overlap_for(self, masks: Mapping[int, Any], index: int) -> float:
        """Share of *covered* samples that another station already covered.

        Real redundancy, not a plan-level guess: the masks are the per-sample
        verdicts the overlay already produced while filling the heatmap.
        """
        current = masks.get(int(index))
        if current is None:
            return 0.0
        flags = np.asarray(current, dtype=bool)
        covered = int(np.count_nonzero(flags))
        if covered == 0:
            return 0.0
        repeated = np.zeros(flags.shape, dtype=bool)
        for other_index, other in masks.items():
            if int(other_index) == int(index):
                continue
            other_flags = np.asarray(other, dtype=bool)
            if other_flags.shape != flags.shape:
                continue
            repeated |= flags & other_flags
        return float(np.count_nonzero(repeated)) / float(covered)
