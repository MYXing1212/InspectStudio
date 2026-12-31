"""Camera-image products for the Studio sensor previews.

The images in this module are deterministic simulation products, not vendor
camera footage.  They share the millimetre world and camera poses used by the
planner so that a marker drawn at ``(u, v)`` really is the projection of that
marker's 3D position.  Rendering itself is done by Open3D in ``studio_gui``;
this module owns everything that can be tested without a display: intrinsics,
stereo detection/matching, lens artefacts and view-mode conversion.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from sim import sensor_views

__all__ = [
    "VIEW_MODES",
    "ViewFrame",
    "DEFAULT_MAX_INCIDENCE_DEG",
    "MarkerDetectionModel",
    "camera_intrinsics",
    "project_with_distortion",
    "lens_effects",
    "mesh_blocks_segment",
    "stereo_detections",
    "overlay_detections",
    "overlay_markers",
    "overlay_pair_banner",
    "depth_colormap",
    "depth_to_points",
    "depth_image_from_points",
    "depth_from_geometry",
    "apply_view_mode",
]

VIEW_MODES: Tuple[str, ...] = ("rgb", "gray", "depth", "pointcloud")

#: Cached ``(vignette, noise)`` per ``(height, width, seed)`` -- see
#: :func:`_lens_field`. Bounded: the working set is one entry per feed and
#: station seed.
_LENS_FIELDS: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}

_DEPTH_STOPS: Tuple[Tuple[float, Tuple[int, int, int]], ...] = (
    (0.00, (18, 44, 126)),
    (0.25, (28, 168, 214)),
    (0.50, (74, 214, 122)),
    (0.75, (250, 208, 64)),
    (1.00, (236, 72, 58)),
)


@dataclass
class ViewFrame:
    """One rendered camera frame plus the depth buffer it came from."""

    rgb: np.ndarray
    pose: Mapping[str, Any] = field(default_factory=dict)
    fov_deg: float = 60.0
    depth_mm: Optional[np.ndarray] = None
    label: str = ""

    @property
    def shape(self) -> Tuple[int, int]:
        return tuple(int(v) for v in self.rgb.shape[:2])  # type: ignore[return-value]


def camera_intrinsics(fov_deg: float, width: int, height: int) -> Tuple[float, float, float, float]:
    """Returns ``(fx, fy, cx, cy)`` for square pixels and a vertical FOV."""
    fy = 0.5 * float(height) / math.tan(math.radians(float(fov_deg)) * 0.5)
    return fy, fy, 0.5 * float(width), 0.5 * float(height)


def project_with_distortion(
    points: Sequence[Sequence[float]],
    pose: Mapping[str, Any],
    fov_deg: float,
    width: int,
    height: int,
    k1: float = 0.0,
    k2: float = 0.0,
    p1: float = 0.0,
    p2: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Brown-Conrarty radial/tangential projection of world points.

    The camera looks along local ``-Z``.  ``depth <= 0`` means "behind the
    camera"; callers must filter before drawing, exactly as with
    :func:`sensor_views.project_points`.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(pts) == 0:
        empty = np.zeros(0)
        return empty, empty, empty
    origin = np.asarray(pose.get("position_mm", [0.0, 0.0, 0.0]), dtype=float).reshape(3)
    rotation = sensor_views.quaternion_to_matrix(
        pose.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
    )
    camera = (pts - origin) @ rotation
    depth = -camera[:, 2]
    safe = np.where(np.abs(depth) > 1e-9, depth, 1e-9)
    x = camera[:, 0] / safe
    y = camera[:, 1] / safe
    r2 = x * x + y * y
    radial = 1.0 + float(k1) * r2 + float(k2) * r2 * r2
    xd = x * radial + 2.0 * float(p1) * x * y + float(p2) * (r2 + 2.0 * x * x)
    yd = y * radial + float(p1) * (r2 + 2.0 * y * y) + 2.0 * float(p2) * x * y
    fx, fy, cx, cy = camera_intrinsics(fov_deg, width, height)
    return cx + fx * xd, cy - fy * yd, depth


def _lens_field(height: int, width: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Vignette and noise for one sensor geometry, built once and reused.

    Both terms are functions of ``(height, width, seed)`` only -- the seed is
    the camera's fixed identity (``studio_gui._seed_for``), not a frame
    counter. Rebuilding them per frame cost 14 ms per preview (a 2 MB
    ``mgrid`` plus 256k Gaussian samples), more than the GPU read-back it was
    decorating, and two previews per pose frame were the largest single cost
    of a teach drag. The pixels are bit-identical to the uncached version.
    """
    key = (int(height), int(width), int(seed) & 0xFFFFFFFF)
    cached = _LENS_FIELDS.get(key)
    if cached is not None:
        return cached
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx / max(1, width - 1) - 0.5) * 2.0
    ny = (yy / max(1, height - 1) - 0.5) * 2.0
    radius2 = nx * nx + ny * ny
    vignette = np.clip(1.0 - 0.28 * radius2, 0.55, 1.0)[:, :, None]
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    noise = rng.normal(0.0, 2.0, size=(height, width, 1)).astype(np.float32)
    if len(_LENS_FIELDS) >= 8:
        # Four feeds x two station seeds is the honest working set; a URDF or
        # window-size change is rare enough that dropping everything is fine.
        _LENS_FIELDS.clear()
    _LENS_FIELDS[key] = (vignette, noise)
    return vignette, noise


def lens_effects(rgb: np.ndarray, seed: int) -> np.ndarray:
    """Adds deterministic vignetting and sensor noise to a rendered frame."""
    image = np.asarray(rgb, dtype=np.uint8)
    height, width = image.shape[:2]
    vignette, noise = _lens_field(height, width, int(seed))
    # In-place: three 640x400 float32 temporaries cost ~1 ms more per preview
    # than reusing one buffer, and this runs twice per pose frame.
    shaded = image.astype(np.float32)
    shaded *= vignette
    shaded += noise
    np.clip(shaded, 0.0, 255.0, out=shaded)
    return shaded.astype(np.uint8)


def _visible_set(visible_ids: Optional[Sequence[str]], ids: Sequence[str]) -> set:
    if visible_ids is None:
        return set(str(value) for value in ids)
    return set(str(value) for value in visible_ids)


#: Default maximum angle between a target normal and the line of sight.  A
#: retro-reflective ball is still readable at a graze, but the cage/dome
#: geometry around it is not: beyond this the detector loses the target.
DEFAULT_MAX_INCIDENCE_DEG = 75.0


def mesh_blocks_segment(
    origin: Sequence[float],
    target: Sequence[float],
    vertices: Any,
    triangles: Any,
    eps: float = 1e-4,
) -> bool:
    """True when a triangle of the mesh intersects the open segment.

    Vectorised Möller-Trumbore over the whole mesh, so a single marker test
    costs one pass over the triangles (a few thousand) instead of a Python
    loop.  Used to model occlusion: a ball hidden behind the workpiece must
    not be reported as detected.
    """
    tris = np.asarray(triangles, dtype=int).reshape(-1, 3)
    verts = np.asarray(vertices, dtype=float).reshape(-1, 3)
    if len(tris) == 0 or len(verts) == 0:
        return False
    start = np.asarray(origin, dtype=float).reshape(3)
    end = np.asarray(target, dtype=float).reshape(3)
    direction = end - start
    length = float(np.linalg.norm(direction))
    if length <= eps:
        return False
    direction = direction / length
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    edge1 = v1 - v0
    edge2 = v2 - v0
    pvec = np.cross(direction, edge2)
    det = np.einsum("ij,ij->i", edge1, pvec)
    parallel = np.abs(det) <= 1e-9
    inv = np.where(parallel, 0.0, 1.0 / np.where(parallel, 1.0, det))
    tvec = start - v0
    u = np.einsum("ij,ij->i", tvec, pvec) * inv
    qvec = np.cross(tvec, edge1)
    v = np.einsum("j,ij->i", direction, qvec) * inv
    t = np.einsum("ij,ij->i", edge2, qvec) * inv
    hit = (
        ~parallel
        & (u >= -1e-9) & (u <= 1.0 + 1e-9)
        & (v >= -1e-9) & (u + v <= 1.0 + 1e-9)
        & (t > eps) & (t < length - eps)
    )
    return bool(np.any(hit))


def _pixel_ray(
    camera: Mapping[str, Any], u: float, v: float, fov: float, width: int, height: int
) -> Tuple[np.ndarray, np.ndarray]:
    """World-space ray through a pixel (pinhole, distortion ignored).

    The stereo gate only needs sub-millimetre consistency, and the tracker
    lenses in the simulation carry no distortion by default; using the ideal
    pinhole here matches what a calibrated tracker does before it applies its
    undistortion map.
    """
    fx, fy, cx, cy = camera_intrinsics(fov, width, height)
    rotation = sensor_views.quaternion_to_matrix(
        camera.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
    )
    origin = np.asarray(camera.get("position_mm", [0.0, 0.0, 0.0]), dtype=float)
    direction = rotation @ np.array([(u - cx) / fx, -(v - cy) / fy, -1.0])
    norm = float(np.linalg.norm(direction))
    return origin, direction / (norm if norm > 1e-12 else 1.0)


def _pixel_ray_model(
    camera: Mapping[str, Any], fov: float, width: int, height: int
) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Per-camera constants of :func:`_pixel_ray` (origin, rotation, intrinsics)."""
    fx, fy, cx, cy = camera_intrinsics(fov, width, height)
    rotation = sensor_views.quaternion_to_matrix(
        camera.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
    )
    origin = np.asarray(camera.get("position_mm", [0.0, 0.0, 0.0]), dtype=float)
    return origin, rotation, fx, fy, cx, cy


def _pixel_ray_from_model(
    model: Tuple[np.ndarray, np.ndarray, float, float, float, float],
    u: float,
    v: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Same arithmetic as :func:`_pixel_ray` with the camera constants prebuilt."""
    origin, rotation, fx, fy, cx, cy = model
    direction = rotation @ np.array([(u - cx) / fx, -(v - cy) / fy, -1.0])
    norm = float(np.linalg.norm(direction))
    return origin, direction / (norm if norm > 1e-12 else 1.0)


def _triangulate(
    ray_a: Tuple[np.ndarray, np.ndarray], ray_b: Tuple[np.ndarray, np.ndarray]
) -> Tuple[Optional[np.ndarray], float]:
    """Midpoint of the closest approach of two rays + its residual."""
    origin_a, direction_a = ray_a
    origin_b, direction_b = ray_b
    w = origin_a - origin_b
    a = float(direction_a @ direction_a)
    b = float(direction_a @ direction_b)
    c = float(direction_b @ direction_b)
    d = float(direction_a @ w)
    e = float(direction_b @ w)
    denominator = a * c - b * b
    if abs(denominator) < 1e-12:  # parallel rays: no stereo depth
        return None, float("inf")
    s = (b * e - c * d) / denominator
    t = (a * e - b * d) / denominator
    point_a = origin_a + s * direction_a
    point_b = origin_b + t * direction_b
    return 0.5 * (point_a + point_b), float(np.linalg.norm(point_a - point_b))


def _ray_point_distance(
    ray: Tuple[np.ndarray, np.ndarray], point: np.ndarray
) -> float:
    """Perpendicular distance from ``point`` to a ray (reprojection residual)."""
    origin, direction = ray
    offset = np.asarray(point, dtype=float) - origin
    along = float(offset @ direction)
    return float(np.linalg.norm(offset - along * direction))


def _union_occluder(occluder: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Merges one occluder mapping or a list of them into one mesh pair."""
    items = []
    if isinstance(occluder, Mapping):
        items = [occluder]
    elif isinstance(occluder, (list, tuple)):
        items = [item for item in occluder if isinstance(item, Mapping)]
    verts: List[np.ndarray] = []
    tris: List[np.ndarray] = []
    base = 0
    for item in items:
        v = np.asarray(item.get("vertices") or [], dtype=float).reshape(-1, 3)
        t = np.asarray(item.get("triangles") or [], dtype=int).reshape(-1, 3)
        if v.size == 0 or t.size == 0:
            continue
        verts.append(v)
        tris.append(t + base)
        base += len(v)
    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
    return np.vstack(verts), np.vstack(tris)


#: Probe points per marker for the ray-cast visibility test: the disc centre
#: plus a ring at this fraction of the disc radius, in the disc plane.
_RAY_PROBE_RING = 8
_RAY_PROBE_RADIUS_FRACTION = 0.7
_PROBE_ANGLES = np.arange(_RAY_PROBE_RING) * (2.0 * math.pi / _RAY_PROBE_RING)
#: Probe offsets in the disc plane: centre (0, 0) then the ring, precomputed
#: once instead of rebuilt on every 4-marker ray batch.
_RAY_PROBE_COS = np.concatenate(([0.0], _RAY_PROBE_RADIUS_FRACTION * np.cos(_PROBE_ANGLES)))
_RAY_PROBE_SIN = np.concatenate(([0.0], _RAY_PROBE_RADIUS_FRACTION * np.sin(_PROBE_ANGLES)))
#: A probe is hidden only when something is hit this far *in front of* it.
#: The discs sit on their pod facets, so the surface right behind a probe is
#: part of the marker's own mount, not an occluder.
_RAY_PROBE_TOLERANCE_MM = 0.8


def visible_fractions_from_first_hit(
    first_hit: Any,
    origin: Sequence[float],
    centres: np.ndarray,
    normals: Optional[np.ndarray],
    radii_mm: np.ndarray,
) -> np.ndarray:
    """Visibility fractions for a generic ``first_hit(origin, probes)`` caster.

    Shared by :class:`RayOccluder` (world-space triangle soup) and composite
    occluders that carry several rigid-body BVHs (see ``sim.tracker_match``).
    The probe layout is the contract: nine samples per disc -- centre plus an
    eight-point ring at 70 % of the radius laid out in the disc plane.
    """
    count = len(centres)
    if count == 0:
        return np.zeros(0)
    centres = np.asarray(centres, dtype=np.float64).reshape(-1, 3)
    radii = np.asarray(radii_mm, dtype=np.float64).reshape(-1)
    eye = np.asarray(origin, dtype=np.float64).reshape(3)
    view = eye - centres
    view_len = np.linalg.norm(view, axis=1)
    view = view / np.where(view_len > 1e-9, view_len, 1.0)[:, None]
    axis = view if normals is None else np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    # Helpers are +Z unless the axis is nearly parallel to Z, then +X.  The
    # two cross products are written out per component: np.cross spends its
    # time in moveaxis/transpose bookkeeping, which dominated this function
    # for the small 4-marker chunks the stereo gate casts at a time.
    axis_x = axis[:, 0]
    axis_y = axis[:, 1]
    axis_z = axis[:, 2]
    z_helper = np.where(np.abs(axis_z) < 0.9, 1.0, 0.0)
    x_helper = 1.0 - z_helper
    e1_x = -z_helper * axis_y
    e1_y = z_helper * axis_x - x_helper * axis_z
    e1_z = x_helper * axis_y
    e1_norm = np.maximum(
        np.sqrt(e1_x * e1_x + e1_y * e1_y + e1_z * e1_z), 1e-12
    )
    e1_x = e1_x / e1_norm
    e1_y = e1_y / e1_norm
    e1_z = e1_z / e1_norm
    e2_x = axis_y * e1_z - axis_z * e1_y
    e2_y = axis_z * e1_x - axis_x * e1_z
    e2_z = axis_x * e1_y - axis_y * e1_x
    step_x = _RAY_PROBE_COS[None, :] * e1_x[:, None] + _RAY_PROBE_SIN[None, :] * e2_x[:, None]
    step_y = _RAY_PROBE_COS[None, :] * e1_y[:, None] + _RAY_PROBE_SIN[None, :] * e2_y[:, None]
    step_z = _RAY_PROBE_COS[None, :] * e1_z[:, None] + _RAY_PROBE_SIN[None, :] * e2_z[:, None]
    probes = np.empty((count, len(_RAY_PROBE_COS), 3), dtype=np.float64)
    probes[:, :, 0] = centres[:, None, 0] + radii[:, None] * step_x
    probes[:, :, 1] = centres[:, None, 1] + radii[:, None] * step_y
    probes[:, :, 2] = centres[:, None, 2] + radii[:, None] * step_z
    probes = probes.reshape(-1, 3)
    length = np.linalg.norm(probes - eye, axis=1)
    threshold = length - _RAY_PROBE_TOLERANCE_MM - 1e-4 * length
    # Occluded probes only need "is anything closer than the limit", not the
    # nearest distance; occluders expose an exact early-exit query for that.
    owner = getattr(first_hit, "__self__", None)
    blocked_query = getattr(owner, "blocked_before", None) if owner is not None else None
    if callable(blocked_query):
        try:
            blocked = np.asarray(blocked_query(eye, probes, threshold), dtype=bool)
            if blocked.shape == (len(probes),):
                return (~blocked).reshape(count, len(_RAY_PROBE_COS)).mean(axis=1)
        except Exception:
            pass
    hit = first_hit(eye, probes)
    seen = hit >= threshold
    return seen.reshape(count, len(_RAY_PROBE_COS)).mean(axis=1)


class RayOccluder:
    """Exact line-of-sight test against the geometry the cell really draws.

    ``stereo_detections`` used to judge occlusion from a rendered depth buffer
    that held only the workpiece and the marker balls (the GPU depth read-back
    is unusable on this driver stack), so the arm, the wrist flange and the
    cage truss never hid anything: a marker behind the wrist kept its ring.
    This wraps every solid in **world space** in one Embree scene, so a probe
    ray from the camera to a marker is blocked by exactly what the rasteriser
    draws in front of it, independent of pixel size and render timing.
    """

    def __init__(self, vertices: Any, triangles: Any) -> None:
        verts = np.ascontiguousarray(np.asarray(vertices, dtype=np.float32).reshape(-1, 3))
        tris = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
        if len(tris):
            keep = ((tris >= 0) & (tris < len(verts))).all(axis=1)
            tris = tris[keep]
        if len(tris):
            corners = verts[tris].astype(np.float64)
            area2 = np.linalg.norm(
                np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]),
                axis=1,
            )
            tris = tris[area2 > 1e-12]
        if len(tris) == 0:
            raise ValueError("occluder has no usable triangles")
        self.triangle_count = int(len(tris))
        #: Local-frame AABB of the mesh (used to prune query rays per body
        #: before they reach the BVH).
        self.bounds = (
            verts.reshape(-1, 3).min(axis=0).astype(np.float64),
            verts.reshape(-1, 3).max(axis=0).astype(np.float64),
        )
        self._o3d = None
        self._scene = None
        self._native = None
        core = _import_inspect_core()
        if core is not None:
            try:
                caster = core.RayCaster()
                caster.build(
                    np.ascontiguousarray(verts, dtype=np.float64),
                    np.ascontiguousarray(tris, dtype=np.int32),
                )
                self._native = caster
                return
            except Exception:  # pragma: no cover - fall back to Open3D
                self._native = None
        o3d = _import_raycast()
        if o3d is None:
            raise RuntimeError("Open3D raycasting is unavailable")
        mesh = o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(verts), o3d.core.Tensor(np.ascontiguousarray(tris, dtype=np.uint32))
        )
        self._o3d = o3d
        self._scene = o3d.t.geometry.RaycastingScene()
        self._scene.add_triangles(mesh)

    @classmethod
    def from_meshes(cls, meshes: Sequence[Tuple[Any, Any]]) -> Optional["RayOccluder"]:
        """Builds one occluder from ``(vertices, triangles)`` pairs, or ``None``."""
        verts: List[np.ndarray] = []
        tris: List[np.ndarray] = []
        base = 0
        for vertices, triangles in meshes:
            v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
            t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
            if len(v) == 0 or len(t) == 0:
                continue
            verts.append(v)
            tris.append(t + base)
            base += len(v)
        if not verts:
            return None
        try:
            return cls(np.vstack(verts), np.vstack(tris))
        except Exception:  # pragma: no cover - Open3D build without raycasting
            return None

    def first_hit(self, origin: Sequence[float], targets: np.ndarray) -> np.ndarray:
        """Distance from ``origin`` to the first surface towards each target.

        ``inf`` where the ray leaves the scene.  The distance is measured along
        the unit direction, i.e. in millimetres, so it compares directly with
        the origin-to-target length.
        """
        points = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
        start = np.asarray(origin, dtype=np.float64).reshape(3)
        if self._native is not None:
            return np.asarray(self._native.first_hit(start, points), dtype=np.float64)
        delta = points - start
        length = np.linalg.norm(delta, axis=1)
        direction = delta / np.where(length > 1e-9, length, 1.0)[:, None]
        rays = np.empty((len(points), 6), dtype=np.float32)
        rays[:, :3] = start.astype(np.float32)
        rays[:, 3:] = direction.astype(np.float32)
        answer = self._scene.cast_rays(self._o3d.core.Tensor(rays))
        return np.asarray(answer["t_hit"].numpy(), dtype=np.float64)

    def blocked_before(
        self,
        origin: Sequence[float],
        targets: np.ndarray,
        thresholds: np.ndarray,
    ) -> np.ndarray:
        """Per target: True when the first surface lies strictly below its limit.

        Same predicate as ``first_hit(origin, targets) < thresholds``, but the
        kernel traversal returns at the first blocking triangle instead of
        finishing the nearest-hit search.
        """
        points = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
        start = np.asarray(origin, dtype=np.float64).reshape(3)
        limits = np.ascontiguousarray(np.asarray(thresholds, dtype=np.float64).reshape(-1))
        if len(limits) != len(points):
            raise ValueError("thresholds must match targets")
        if self._native is not None:
            return np.asarray(
                self._native.any_hit_before(start, points, limits), dtype=bool
            )
        return self.first_hit(start, points) < limits

    def visible_fractions(
        self,
        origin: Sequence[float],
        centres: np.ndarray,
        normals: Optional[np.ndarray],
        radii_mm: np.ndarray,
    ) -> np.ndarray:
        """Fraction of each marker disc the camera sees (0..1).

        Nine probes per marker -- the centre and a ring at 70 % of the disc
        radius, laid out **in the disc plane** (the plane the target really
        occupies), not in the image plane.  A probe counts as seen when the
        first surface along its ray is not meaningfully in front of it.
        """
        return visible_fractions_from_first_hit(
            self.first_hit, origin, centres, normals, radii_mm
        )


@dataclass
class MarkerDetectionModel:
    """What a real stereo tracker needs before it reports a marker.

    A target is accepted only when the detector would actually see a usable
    blob: the target facing the camera closely enough to stay round (a disc
    seen at a graze projects as a thin ellipse the blob extractor rejects),
    big enough in the detector image to fit a sub-pixel centroid, not hidden
    by the workpiece, and -- combining all of the above -- above a minimum
    quality score.  Thresholds are deliberately physical, not tuned to the
    preview raster: ``detector_width_px`` describes the real camera.
    """

    #: Geometric gate: angle between the target normal and the line of sight.
    max_incidence_deg: float = 70.0
    #: Apparent minor/major ratio of the blob.  cos(60°) = 0.5: a target
    #: beyond 60° of incidence is a sliver, not a circle.
    min_ellipse_ratio: float = 0.50
    #: Smallest blob the centroid stage accepts, in detector pixels.
    min_blob_px: float = 5.0
    #: Fraction of the blob that must be unoccluded.
    min_visible_fraction: float = 0.65
    #: Combined score gate (incidence / size / visibility).
    min_quality: float = 0.50
    #: Real detector used to turn millimetres into pixels.  A modern tracker
    #: head is ~2 kpx wide; scaling the thresholds to the 640-px preview raster
    #: would reject every physically valid target.
    detector_width_px: int = 2048
    detector_fov_deg: float = 60.0
    #: Beyond this stand-off a retro-reflective target's contrast collapses.
    max_range_mm: float = 9000.0
    #: Stereo gate: a left/right pair is reported as ``matched`` only when the
    #: triangulated point lands this close to the model marker.  This is the
    #: consistency check every optical tracker runs (epipolar + 3D residual);
    #: it is what turns two independent blob lists into one stereo measurement.
    max_triangulation_mm: float = 1.5
    #: Blob-centroid measurement noise (0 = ideal projection).  Real centroids
    #: carry ~0.2-0.5 px; a non-zero value lets the stereo gate do real work.
    measurement_noise_px: float = 0.0

    def detector_focal(self) -> float:
        return 0.5 * float(self.detector_width_px) / math.tan(
            math.radians(float(self.detector_fov_deg)) * 0.5
        )


def stereo_detections(
    cameras: Sequence[Mapping[str, Any]],
    markers: Mapping[str, Any],
    visible_ids: Optional[Sequence[str]] = None,
    width: int = 640,
    height: int = 400,
    margin_px: int = 14,
    max_incidence_deg: Optional[float] = None,
    occluder: Any = None,
    model: Optional[MarkerDetectionModel] = None,
    depth_frames: Optional[Sequence[Any]] = None,
    ray_occluder: Optional[RayOccluder] = None,
    ray_fractions: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Detects ball markers in both cameras and pairs them by marker ID.

    A marker is detected by *one* camera only when a physical detector would
    keep it (see :class:`MarkerDetectionModel`): planner-visible, inside the
    image, facing the camera closely enough to stay round, large enough for a
    reliable blob, and not hidden by the workpiece.  Only markers detected by
    **both** cameras are ``matched`` -- that is the count a stereo tracker
    reports, and it is why the two sides can legitimately differ (a target
    near an edge is seen by one eye only).

    ``markers`` may carry optional ``normals`` (one world-space unit vector per
    marker) and ``diameters_mm``.  ``occluder`` is one ``{vertices, triangles}``
    mapping or a list of them (workpiece, robot links, ...).  Without normals
    the roundness gate is skipped (the target counts as facing the camera);
    without an occluder only geometry and size are judged.

    ``ray_occluder`` (:class:`RayOccluder`) is the exact line-of-sight test
    against everything the cell draws (arm, wrist flange, cage truss, part).
    When given it **replaces** ``occluder`` / ``depth_frames``: those are
    approximations (a depth buffer holding only the part and the marker balls)
    that cannot see the robot, so a marker behind the wrist kept its ring.
    """
    ids = [str(value) for value in (markers.get("ids") or [])]
    positions = list(markers.get("positions") or [])
    raw_normals = list(markers.get("normals") or [])
    diameters = list(markers.get("diameters_mm") or [])
    diameter = float(markers.get("diameter_mm") or 8.0)
    visible = _visible_set(visible_ids, ids)
    if model is None:
        model = MarkerDetectionModel()
    if max_incidence_deg is not None:
        model = MarkerDetectionModel(**{
            **model.__dict__, "max_incidence_deg": float(max_incidence_deg),
        })
    normals: Optional[np.ndarray] = None
    if raw_normals and len(raw_normals) == len(positions):
        normals = np.asarray(raw_normals, dtype=float).reshape(-1, 3)
        lengths = np.linalg.norm(normals, axis=1)
        normals = np.divide(
            normals,
            np.where(lengths > 1e-9, lengths, 1.0)[:, None],
            out=np.zeros_like(normals),
            where=lengths[:, None] > 1e-9,
        )
    # Per-marker rows as Python floats: the scalar gate below runs once per
    # marker and side, where a single 3-vector numpy ufunc costs more than the
    # arithmetic itself.  Converting the arrays once keeps every elementary
    # operation (subtraction, division, dot order, clip) bit-identical.
    position_rows = np.asarray(positions, dtype=float).reshape(-1, 3).tolist()
    normal_rows = normals.tolist() if normals is not None else None
    marker_diameters = (
        [float(value) for value in diameters] if len(diameters) == len(ids) else None
    )
    occ_vertices, occ_triangles = _union_occluder(occluder)
    has_occluder = len(occ_vertices) > 0 and len(occ_triangles) > 0
    min_cosine = math.cos(math.radians(float(model.max_incidence_deg)))
    detector_focal = model.detector_focal()
    sides: Dict[str, List[Dict[str, Any]]] = {"left": [], "right": []}
    rejected: Dict[str, int] = {
        "normal": 0, "flat": 0, "small": 0, "occluded": 0,
        "quality": 0, "fov": 0, "hidden": 0, "stereo": 0,
    }
    #: Offsets probed on each blob for partial occlusion (centre + ring).
    probe_offsets = [(0.0, 0.0)]
    for step in range(8):
        angle = math.tau * step / 8.0
        probe_offsets.append((0.65 * math.cos(angle), 0.65 * math.sin(angle)))
    # One coarse depth buffer per camera, built once and sampled for every
    # marker: casting a ray per probe would cost ~0.7 ms each (9 probes x 20
    # markers x 2 cameras), while a quarter-resolution raster of the same
    # occluders is a few milliseconds in total.
    occlusion_size = (max(64, int(width) // 4), max(40, int(height) // 4))
    for side_index, (side, camera) in enumerate(zip(("left", "right"), list(cameras)[:2])):
        if not ids or not positions:
            continue
        # The rendered feed already contains every solid in front of the
        # tracker (arm, turntable, cage truss), so its depth buffer is the most
        # faithful occluder available.  Mesh-based occlusion only knows the
        # workpiece and therefore used to paint markers on top of the turntable.
        side_depth = None
        if depth_frames is not None and side_index < len(depth_frames):
            candidate = depth_frames[side_index]
            if candidate is not None and np.size(candidate):
                side_depth = np.asarray(candidate, dtype=float)
        fov = float(camera.get("fov_deg") or 60.0)
        origin = np.asarray(camera.get("position_mm", [0.0, 0.0, 0.0]), dtype=float)
        rotation = sensor_views.quaternion_to_matrix(
            camera.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
        )
        side_fractions: Optional[Any] = None
        if ray_fractions is not None and side_index < len(ray_fractions):
            side_fractions = ray_fractions[side_index]
        elif ray_occluder is not None:
            try:
                radii = np.asarray(
                    [
                        0.5 * (float(diameters[i]) if len(diameters) == len(ids) else diameter)
                        for i in range(len(ids))
                    ],
                    dtype=float,
                )
                side_fractions = ray_occluder.visible_fractions(
                    origin,
                    np.asarray(positions, dtype=float).reshape(-1, 3),
                    normals,
                    radii,
                )
            except Exception:  # pragma: no cover - raycast failure fallback
                side_fractions = None
        use_rays = side_fractions is not None
        if use_rays:
            side_depth = None
        occlusion_depth: Optional[np.ndarray] = None
        if has_occluder and not use_rays:
            try:
                occlusion_depth = depth_from_geometry(
                    {"vertices": occ_vertices, "triangles": occ_triangles},
                    {}, camera, fov, occlusion_size[0], occlusion_size[1],
                )
            except Exception:  # pragma: no cover - rasteriser failure fallback
                occlusion_depth = None
        u, v, depth = project_with_distortion(
            positions, camera, fov, width, height,
            float(camera.get("k1", 0.0)), float(camera.get("k2", 0.0)),
            float(camera.get("p1", 0.0)), float(camera.get("p2", 0.0)),
        )
        _fx, fy, _cx, _cy = camera_intrinsics(fov, width, height)
        u_list = u.tolist() if hasattr(u, "tolist") else list(u)
        v_list = v.tolist() if hasattr(v, "tolist") else list(v)
        depth_list = depth.tolist() if hasattr(depth, "tolist") else list(depth)
        ox, oy, oz = origin.tolist()
        fractions_list = None
        if side_fractions is not None:
            fractions_list = (
                side_fractions.tolist()
                if hasattr(side_fractions, "tolist")
                else list(side_fractions)
            )
        for index, marker_id in enumerate(ids):
            if marker_id not in visible:
                rejected["hidden"] += 1
                continue
            depth_mm = depth_list[index]
            if depth_mm <= 1.0 or depth_mm > model.max_range_mm:
                rejected["hidden" if depth_mm <= 1.0 else "small"] += 1
                continue
            x, y = u_list[index], v_list[index]
            if not (margin_px <= x < width - margin_px and margin_px <= y < height - margin_px):
                rejected["fov"] += 1
                continue
            marker_diameter = (
                marker_diameters[index] if marker_diameters is not None else diameter
            )
            if model.measurement_noise_px > 0.0:
                # Deterministic per (marker, camera): the blob centroid of a
                # real detector never sits exactly on the projection, yet the
                # same frame must always reproduce the same pixels.
                rng = np.random.default_rng(zlib.crc32(f"{marker_id}|{side}".encode()))
                x += float(rng.normal(0.0, model.measurement_noise_px))
                y += float(rng.normal(0.0, model.measurement_noise_px))
            if side_depth is not None:
                frame_h, frame_w = side_depth.shape[:2]
                sx = int(min(frame_w - 1, max(0, round(x * frame_w / float(width)))))
                sy = int(min(frame_h - 1, max(0, round(y * frame_h / float(height)))))
                # Nearest surface within one pixel: a ball is a *sphere*, so
                # its silhouette sits about one radius in front of its centre.
                window = side_depth[
                    max(0, sy - 1):min(frame_h, sy + 2),
                    max(0, sx - 1):min(frame_w, sx + 2),
                ]
                nearer = window[(window > 1.0) & (window < depth_mm)]
                if nearer.size and float(np.min(nearer)) < depth_mm - max(
                    6.0, 0.75 * marker_diameter
                ):
                    rejected["occluded"] += 1
                    continue
            px, py, pz = position_rows[index]
            # --- apparent shape -------------------------------------------------
            ratio = 1.0
            angle_deg = 0.0
            incidence_deg = 0.0
            if normals is not None:
                tx = ox - px
                ty = oy - py
                tz = oz - pz
                distance = math.sqrt(tx * tx + ty * ty + tz * tz)
                if distance > 1e-9:
                    view_x = tx / distance
                    view_y = ty / distance
                    view_z = tz / distance
                    nx, ny, nz = normal_rows[index]
                    cosine = nx * view_x + ny * view_y + nz * view_z
                    incidence_deg = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
                    if cosine < min_cosine:
                        rejected["normal"] += 1
                        continue
                    # A flat disc projects with minor/major = |cos|; a target
                    # near the silhouette becomes a sliver no centroid can use.
                    ratio = max(0.0, abs(cosine))
                    if ratio < model.min_ellipse_ratio:
                        rejected["flat"] += 1
                        continue
                    normal_cam = rotation.T @ normals[index]
                    # Minor axis follows the projected normal; the major axis
                    # (what the ring is drawn along) is perpendicular to it.
                    angle_deg = math.degrees(
                        math.atan2(-float(normal_cam[1]), float(normal_cam[0]))
                        + math.pi / 2.0
                    )
            # --- blob size in the *real* detector --------------------------------
            blob_px = detector_focal * marker_diameter / max(1.0, depth_mm)
            if blob_px < model.min_blob_px:
                rejected["small"] += 1
                continue
            # --- partial occlusion ----------------------------------------------
            visible_fraction = 1.0
            if use_rays:
                visible_fraction = fractions_list[index]
                if visible_fraction < model.min_visible_fraction:
                    rejected["occluded"] += 1
                    continue
            elif has_occluder:
                radius_px = max(1.5, 0.5 * fy * marker_diameter / max(1.0, depth_mm))
                if occlusion_depth is not None:
                    occ_h, occ_w = occlusion_depth.shape[:2]
                    scale_x = occ_w / float(width)
                    scale_y = occ_h / float(height)
                    unblocked = 0
                    for dx, dy in probe_offsets:
                        sx = int(min(occ_w - 1, max(0, (x + dx * radius_px) * scale_x)))
                        sy = int(min(occ_h - 1, max(0, (y + dy * radius_px) * scale_y)))
                        scene_depth = float(occlusion_depth[sy, sx])
                        # 0 = background; a nearer surface in front of the
                        # target means that probe of the blob is hidden.
                        if scene_depth <= 1.0 or scene_depth >= depth_mm - 3.0:
                            unblocked += 1
                    visible_fraction = unblocked / float(len(probe_offsets))
                elif mesh_blocks_segment(origin, (px, py, pz), occ_vertices, occ_triangles):
                    visible_fraction = 0.0
                if visible_fraction < model.min_visible_fraction:
                    rejected["occluded"] += 1
                    continue
            # --- combined quality ------------------------------------------------
            shape_value = (
                (ratio - model.min_ellipse_ratio) / max(1e-6, 1.0 - model.min_ellipse_ratio)
            )
            shape_score = 0.0 if shape_value < 0.0 else (
                1.0 if shape_value > 1.0 else shape_value
            )
            size_value = (
                (blob_px - model.min_blob_px) / max(1e-6, 3.0 * model.min_blob_px)
            )
            size_score = 0.0 if size_value < 0.0 else (
                1.0 if size_value > 1.0 else size_value
            )
            visibility_value = (
                (visible_fraction - model.min_visible_fraction)
                / max(1e-6, 1.0 - model.min_visible_fraction)
            )
            visibility_score = 0.0 if visibility_value < 0.0 else (
                1.0 if visibility_value > 1.0 else visibility_value
            )
            quality = 0.40 * shape_score + 0.35 * size_score + 0.25 * visibility_score
            if quality < model.min_quality:
                rejected["quality"] += 1
                continue
            sides[side].append(
                {
                    "id": marker_id,
                    "index": index,
                    "u": x,
                    "v": y,
                    "diameter_px": max(4.0, fy * marker_diameter / max(1.0, depth_mm)),
                    "depth_mm": depth_mm,
                    "blob_px": float(blob_px),
                    "ellipse_ratio": float(ratio),
                    "angle_deg": float(angle_deg),
                    "incidence_deg": float(incidence_deg),
                    "visible_fraction": float(visible_fraction),
                    "quality": float(quality),
                }
            )
    left_ids = [item["id"] for item in sides["left"]]
    right_ids = [item["id"] for item in sides["right"]]
    right_by_id = {item["id"]: item for item in sides["right"]}
    camera_list = list(cameras)[:2]
    fovs = [float(camera.get("fov_deg") or 60.0) for camera in camera_list]
    ray_models = [
        _pixel_ray_model(camera, fov, width, height)
        for camera, fov in zip(camera_list, fovs)
    ]
    matched: List[str] = []
    # Stereo consistency: two individually plausible blobs are only one marker
    # when their rays intersect at the model point.  A pair whose rays miss it
    # by more than ``max_triangulation_mm`` is a false correspondence and must
    # not be counted (this is the gate optical trackers use after blob
    # extraction, e.g. OpenCV triangulatePoints + reprojection residual).
    for item in sides["left"]:
        other = right_by_id.get(item["id"])
        if other is None or len(camera_list) < 2:
            continue
        ray_left = _pixel_ray_from_model(ray_models[0], item["u"], item["v"])
        ray_right = _pixel_ray_from_model(ray_models[1], other["u"], other["v"])
        model_point = np.asarray(positions[item["index"]], dtype=float).reshape(3)
        # Reprojection residual is the primary test: it stays valid for a
        # degenerate baseline (both feeds identical) where triangulation has no
        # unique solution.
        miss = max(
            _ray_point_distance(ray_left, model_point),
            _ray_point_distance(ray_right, model_point),
        )
        if miss > model.max_triangulation_mm:
            rejected["stereo"] += 1
            continue
        point, residual = _triangulate(ray_left, ray_right)
        error = float(np.linalg.norm(point - model_point)) if point is not None else miss
        if error > model.max_triangulation_mm:
            rejected["stereo"] += 1
            continue
        item["triangulation_error_mm"] = error
        other["triangulation_error_mm"] = error
        item["ray_residual_mm"] = residual
        other["ray_residual_mm"] = residual
        matched.append(item["id"])
    left_set = set(matched)
    right_set = set(matched)
    return {
        "left": sides["left"],
        "right": sides["right"],
        "matched": matched,
        "left_only": [value for value in left_ids if value not in left_set],
        "right_only": [value for value in right_ids if value not in right_set],
        "visible_ids": sorted(visible),
        "rejected": rejected,
    }


_FONT_CACHE: Dict[int, Any] = {}


def _font(size: int):
    """Returns a PIL font able to draw the mixed Chinese/digit HUD labels.

    The overlays are Chinese (左目 / 检测 / 匹配 …); Consolas contains no CJK
    glyphs and PIL would draw empty boxes, so the CJK-capable font is tried
    first and the Latin monospace face is only a fallback.  Fonts are cached
    per size because loading a TTC from disk on every preview frame was a
    measurable share of the HUD cost.
    """
    cached = _FONT_CACHE.get(int(size))
    if cached is not None:
        return cached
    try:
        from PIL import ImageFont

        font: Any = None
        for candidate in (
            "C:/Windows/Fonts/msyh.ttc",
            "C:/Windows/Fonts/msyhbd.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/consola.ttf",
        ):
            try:
                font = ImageFont.truetype(candidate, size)
                break
            except OSError:
                continue
        if font is None:
            font = ImageFont.load_default()
        _FONT_CACHE[int(size)] = font
        return font
    except ImportError:  # pragma: no cover - Pillow is a declared dependency
        return None


def _draw_marker_ring(
    draw: Any,
    x: float,
    y: float,
    radius: float,
    colour: Tuple[int, ...],
    ratio: float = 1.0,
    angle: float = 0.0,
    width: int = 2,
) -> None:
    """Draws one detected blob: a circle, or the ellipse it really projects.

    A retro-reflective target is a *disc*, so at an angle of incidence its
    image is an ellipse with minor/major = cos(incidence).  Drawing that shape
    is what shows the operator why a target reads poorly -- a nearly straight
    sliver instead of a circular blob.  ``angle`` is the major-axis direction
    in image space (radians).
    """
    if ratio >= 0.97:
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            outline=colour, width=max(1, int(width)),
        )
        draw.line((x - radius - 5, y, x - radius + 5, y), fill=colour, width=1)
        draw.line((x + radius - 5, y, x + radius + 5, y), fill=colour, width=1)
        draw.line((x, y - radius - 5, x, y - radius + 5), fill=colour, width=1)
        draw.line((x, y + radius - 5, x, y + radius + 5), fill=colour, width=1)
        return
    minor = max(1.0, radius * ratio)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    polygon = []
    for step in range(36):
        theta = math.tau * step / 36.0
        px = radius * math.cos(theta)
        py = minor * math.sin(theta)
        polygon.append((x + px * cos_a - py * sin_a, y + px * sin_a + py * cos_a))
    polygon.append(polygon[0])
    draw.line(polygon, fill=colour, width=max(1, int(width)))
    # Ticks follow the major axis so a flat ellipse stays readable.
    ux, uy = cos_a, sin_a
    draw.line(
        (x - (radius + 5) * ux, y - (radius + 5) * uy,
         x - (radius - 5) * ux, y - (radius - 5) * uy),
        fill=colour, width=1,
    )
    draw.line(
        (x + (radius - 5) * ux, y + (radius - 5) * uy,
         x + (radius + 5) * ux, y + (radius + 5) * uy),
        fill=colour, width=1,
    )


def overlay_detections(
    image: np.ndarray,
    detections: Sequence[Mapping[str, Any]],
    matched: Sequence[str],
    side: str,
    total_markers: int,
    show: bool = True,
    show_ids: bool = True,
) -> np.ndarray:
    """Draws marker IDs, matched/unmatched state and a stereo HUD.

    ``show_ids`` hides only the ID labels next to each marker ring: an
    operator watching the tracking quality wants the rings and the HUD, but
    240 labels on one frame is noise.  The rings and the status bars always
    follow ``show`` alone.
    """
    result = np.asarray(image, dtype=np.uint8).copy()
    if not show:
        return result
    try:
        from PIL import Image, ImageDraw

        pil = Image.fromarray(result)
        draw = ImageDraw.Draw(pil, "RGBA")
    except ImportError:  # pragma: no cover
        return result
    height, width = result.shape[:2]
    font = _font(14)
    def short_id(value: Any) -> str:
        text = str(value)
        return text.split("_")[-1] if "_" in text else text

    matched_ids = set(str(value) for value in matched)
    for item in detections:
        x, y = float(item["u"]), float(item["v"])
        radius = max(5.0, 0.5 * float(item["diameter_px"]))
        is_match = str(item["id"]) in matched_ids
        colour = (52, 226, 188, 255) if is_match else (255, 176, 64, 255)
        _draw_marker_ring(
            draw, x, y, radius, colour,
            float(item.get("ellipse_ratio", 1.0) or 1.0),
            math.radians(float(item.get("angle_deg", 0.0) or 0.0)),
        )
        label = f"{short_id(item['id'])}#{item['index']}"
        if show_ids:
            draw.rectangle(
                (x + radius + 2, y - 12, x + radius + 8 + 7 * len(label), y + 2),
                fill=(8, 14, 24, 190),
            )
            draw.text((x + radius + 4, y - 11), label, fill=colour, font=font)
    draw.rectangle((0, 0, width, 30), fill=(6, 12, 22, 205))
    draw.rectangle((0, height - 26, width, height), fill=(6, 12, 22, 205))
    side_name = "左目" if str(side).lower() == "left" else "右目"
    draw.text(
        (8, 6),
        f"{side_name}   检测 {len(detections)}/{total_markers}   匹配 {len(matched_ids)}",
        fill=(225, 238, 252, 255), font=font,
    )
    label = "匹配: " + (",".join(short_id(value) for value in matched) if matched else "无")
    draw.text((8, height - 21), label[:100], fill=(92, 228, 196, 255), font=font)
    result[:] = np.asarray(pil.convert("RGB"))
    return result


def overlay_markers(
    image: np.ndarray,
    points: Sequence[Mapping[str, Any]],
    *,
    show_ids: bool = True,
    show_markers: bool = True,
    font_size: int = 20,
) -> np.ndarray:
    """Draws re-projected markers on an already-zoomed stereo canvas.

    Unlike :func:`overlay_detections`, the ``points`` here carry final canvas
    coordinates.  That lets the enlarged Tracker view redraw rings and IDs at
    a constant screen size after a zoom, instead of magnifying the small
    baked-in glyphs into unreadable blocks.  Rings are always drawn for every
    point; ID labels are placed greedily without overlap (matched points
    first) so a dense marker cloud never becomes a pile of unreadable text.
    No HUD strips are drawn: the matched IDs live in one shared table below
    the picture.
    """
    result = np.asarray(image, dtype=np.uint8).copy()
    if not show_markers or not points:
        return result
    try:
        from PIL import Image, ImageDraw
    except ImportError:  # pragma: no cover - Pillow is a declared dependency
        return result
    pil = Image.fromarray(result)
    draw = ImageDraw.Draw(pil, "RGBA")
    height, width = result.shape[:2]
    font = _font(max(10, int(font_size)))
    drawn_points: List[Tuple[Mapping[str, Any], float, float, float, Tuple[int, ...]]] = []
    for point in points:
        try:
            x, y = float(point["x"]), float(point["y"])
            radius = float(point.get("radius", 6.0))
        except (KeyError, TypeError, ValueError):
            continue
        colour = (
            (52, 226, 188, 255) if point.get("matched")
            else (255, 176, 64, 255)
        )
        ratio = float(point.get("ellipse_ratio", 1.0) or 1.0)
        angle = math.radians(float(point.get("angle_deg", 0.0) or 0.0))
        _draw_marker_ring(
            draw, x, y, radius, colour, ratio, angle,
            width=2 if point.get("matched") else 1,
        )
        drawn_points.append((point, x, y, radius, colour))
    if show_ids:
        def overlaps(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
            return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])

        # Matched markers first, then lower detection indices: if space is
        # tight, the labels an operator needs to cross-check the table win.
        drawn_points.sort(
            key=lambda item: (
                0 if item[0].get("matched") else 1,
                int(item[0].get("index", 0) or 0),
                item[2],
                item[1],
            )
        )
        placed: List[Tuple[int, int, int, int]] = []
        for point, x, y, radius, colour in drawn_points:
            label = str(point.get("label") or point.get("id") or "")
            if not label:
                continue
            try:
                bbox = draw.textbbox((0, 0), label, font=font)
            except Exception:  # pragma: no cover - older Pillow fallback
                bbox = (0, 0, 8 * len(label), int(font_size))
            text_w = max(1, int(bbox[2] - bbox[0]))
            text_h = max(1, int(bbox[3] - bbox[1]))
            box_w, box_h = text_w + 6, text_h + 4
            gap = 4.0
            candidates = (
                (x + radius + gap, y - box_h / 2.0),          # right
                (x - radius - gap - box_w, y - box_h / 2.0),  # left
                (x - box_w / 2.0, y - radius - gap - box_h),  # above
                (x - box_w / 2.0, y + radius + gap),          # below
            )
            for lx, ly in candidates:
                x0, y0 = int(round(lx)), int(round(ly))
                x1, y1 = x0 + box_w, y0 + box_h
                if x0 < 2 or y0 < 34 or x1 > width - 2 or y1 > height - 2:
                    continue
                padded = (x0 - 2, y0 - 2, x1 + 2, y1 + 2)
                if any(overlaps(padded, other) for other in placed):
                    continue
                placed.append(padded)
                # A thin leader keeps a label in a dense cluster tied to its
                # own ring instead of to whichever marker happens to be next.
                centre_x, centre_y = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                delta_x, delta_y = x - centre_x, y - centre_y
                length = math.hypot(delta_x, delta_y)
                if length > 1e-6:
                    draw.line(
                        (
                            centre_x, centre_y,
                            x - delta_x / length * max(radius, 1.0),
                            y - delta_y / length * max(radius, 1.0),
                        ),
                        fill=(*colour[:3], 120), width=1,
                    )
                draw.rectangle(
                    (x0, y0, x1, y1), fill=(8, 14, 24, 215),
                )
                draw.text(
                    (x0 + 3 - bbox[0], y0 + 2 - bbox[1]), label,
                    fill=colour, font=font,
                )
                break
    result[:] = np.asarray(pil.convert("RGB"))
    return result


def overlay_pair_banner(
    image: np.ndarray,
    captions: Sequence[Tuple[str, str]],
    *,
    font_size: int = 22,
) -> np.ndarray:
    """Draws one dark caption strip per feed at the top of the enlarged pair.

    ``captions`` is ``[(x, text), ...]`` in final canvas pixels.  The matched
    ID list is deliberately *not* drawn here: it belongs in the single shared
    table below the picture, not repeated at the foot of each camera view.
    """
    result = np.asarray(image, dtype=np.uint8).copy()
    if not captions:
        return result
    try:
        from PIL import Image, ImageDraw
    except ImportError:  # pragma: no cover - Pillow is a declared dependency
        return result
    pil = Image.fromarray(result)
    draw = ImageDraw.Draw(pil, "RGBA")
    font = _font(max(10, int(font_size)))
    height = int(font_size * 1.7)
    for x, text in captions:
        width = int(12 * len(str(text)) + 18)
        draw.rectangle(
            (int(x), 0, int(x) + width, height), fill=(6, 12, 22, 205)
        )
        draw.text(
            (int(x) + 8, 3), str(text), fill=(225, 238, 252, 255), font=font
        )
    result[:] = np.asarray(pil.convert("RGB"))
    return result


#: Ramp resolution for the depth colormap LUT (uint8 channels: 16 k entries is
#: far finer than the 8-bit output, so quantisation shifts a channel by at
#: most one code and only for values sitting on an integer boundary).
_COLORMAP_LUT_SIZE = 16384
_COLORMAP_LUT_CACHE: Dict[Tuple[float, float], np.ndarray] = {}


def _colormap_lut(lo: float, hi: float) -> np.ndarray:
    """Cached ``(16384, 3)`` uint8 lookup table for one depth window."""
    key = (float(lo), float(hi))
    cached = _COLORMAP_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    positions = np.asarray([stop[0] for stop in _DEPTH_STOPS], dtype=np.float32)
    colours = np.asarray([stop[1] for stop in _DEPTH_STOPS], dtype=np.float32)
    grid = np.linspace(0.0, 1.0, _COLORMAP_LUT_SIZE, dtype=np.float32)
    segment = np.clip(
        np.searchsorted(positions[:-1], grid, side="right") - 1, 0, len(positions) - 2
    ).astype(np.intp)
    span = np.maximum(positions[segment + 1] - positions[segment], np.float32(1e-9))
    ratio = np.clip((grid - positions[segment]) / span, np.float32(0.0), np.float32(1.0))
    blended = (
        colours[segment] * (np.float32(1.0) - ratio)[:, None]
        + colours[segment + 1] * ratio[:, None]
    )
    lut = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    if len(_COLORMAP_LUT_CACHE) >= 8:
        _COLORMAP_LUT_CACHE.clear()
    _COLORMAP_LUT_CACHE[key] = lut
    return lut


def depth_colormap(
    depth_mm: Optional[np.ndarray],
    near_mm: Optional[float] = None,
    far_mm: Optional[float] = None,
) -> np.ndarray:
    """Colourises a depth buffer with a fixed blue→red perceptual ramp."""
    if depth_mm is None:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    depth = np.asarray(depth_mm, dtype=np.float32)
    height, width = depth.shape[:2]
    result = np.zeros((height, width, 3), dtype=np.uint8)
    result[:] = (8, 12, 20)
    finite = np.isfinite(depth) & (depth > 1.0)
    if not np.any(finite):
        return result
    lo = float(np.percentile(depth[finite], 2)) if near_mm is None else float(near_mm)
    hi = float(np.percentile(depth[finite], 98)) if far_mm is None else float(far_mm)
    if hi - lo < 1e-6:
        hi = lo + 1.0
    # One gather from a cached 16 k uint8 ramp replaces the five full-image
    # stop masks of the original implementation (21 ms/frame on 640x400).  The
    # ramp is resolution-independent, so the LUT is rebuilt only when the
    # depth window changes.  Source values below ``lo`` / above ``hi`` clamp to
    # the first/last knot just like the scalar ramp did.
    values = depth[finite]
    t = np.clip(
        (values - np.float32(lo)) / np.float32(hi - lo), np.float32(0.0), np.float32(1.0)
    ).astype(np.float32, copy=False)
    lut = _colormap_lut(lo, hi)
    indices = np.rint(t * np.float32(_COLORMAP_LUT_SIZE - 1)).astype(np.int32)
    picked = np.empty((len(indices), 3), dtype=np.uint8)
    np.take(lut, indices, axis=0, out=picked)
    result[finite] = picked
    return result


def depth_to_points(
    frame: ViewFrame, stride: int = 4, max_points: int = 12000
) -> Tuple[np.ndarray, np.ndarray]:
    """Unprojects a depth buffer into world-space points with camera colours."""
    if frame.depth_mm is None:
        return np.zeros((0, 3)), np.zeros((0, 3))
    depth = np.asarray(frame.depth_mm, dtype=np.float32)
    height, width = depth.shape[:2]
    step = max(1, int(stride))
    ys, xs = np.mgrid[0:height:step, 0:width:step]
    values = depth[ys, xs]
    valid = np.isfinite(values) & (values > 1.0)
    ys, xs, values = ys[valid], xs[valid], values[valid]
    if len(values) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    if len(values) > int(max_points):
        chosen = np.linspace(0, len(values) - 1, int(max_points)).astype(int)
        ys, xs, values = ys[chosen], xs[chosen], values[chosen]
    fx, fy, cx, cy = camera_intrinsics(frame.fov_deg, width, height)
    camera_points = np.column_stack(
        [((xs - cx) * values / fx), ((cy - ys) * values / fy), -values]
    )
    origin = np.asarray(frame.pose.get("position_mm", [0.0, 0.0, 0.0]), dtype=float)
    rotation = sensor_views.quaternion_to_matrix(
        frame.pose.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
    )
    world = camera_points @ rotation.T + origin
    rgb = np.asarray(frame.rgb, dtype=np.float32)[ys, xs] / 255.0
    return world, np.clip(rgb, 0.0, 1.0)


def depth_image_from_points(
    points: np.ndarray,
    pose: Mapping[str, Any],
    fov_deg: float,
    width: int,
    height: int,
    fov_width_deg: Optional[float] = None,
    fov_height_deg: Optional[float] = None,
) -> np.ndarray:
    """Rasterises the nearest depth of sampled points into an image buffer."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    result = np.zeros((height, width), dtype=np.float32)
    if len(pts) == 0:
        return result
    nearest = np.full((height, width), np.inf, dtype=np.float32)
    u, v, depth = sensor_views.project_points(
        pts,
        pose.get("position_mm", [0.0, 0.0, 0.0]),
        pose.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0]),
        fov_deg, width, height,
        fov_width_deg=fov_width_deg,
        fov_height_deg=fov_height_deg,
    )
    inside = (depth > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if not np.any(inside):
        return result
    indices = (np.floor(v[inside]).astype(int) * width + np.floor(u[inside]).astype(int))
    np.minimum.at(nearest.reshape(-1), indices, depth[inside])
    valid = np.isfinite(nearest)
    result[valid] = nearest[valid]
    return result


#: Single-entry cache for the compiled raycast scene and the camera ray grid.
#: The three open previews (Tracker L/R + Scanner) rasterise the same
#: workpiece from three poses, so the BVH is built once per preview refresh
#: rather than three times.
_RAYCAST_SCENE: Dict[str, Any] = {"key": None, "scene": None}
_RAY_GRID_CACHE: Dict[Tuple[float, int, int], np.ndarray] = {}


def _geometry_array(workpiece: Mapping[str, Any], key: str, dtype: Any) -> np.ndarray:
    """Reads a geometry field that may be a list, an ndarray, or absent."""
    value = workpiece.get(key)
    if value is None:
        return np.zeros((0, 3), dtype=dtype)
    return np.asarray(value, dtype=dtype).reshape(-1, 3)


def _import_raycast() -> Optional[Any]:
    try:
        import open3d as o3d  # type: ignore
    except Exception:  # pragma: no cover - Open3D is a declared dependency
        return None
    geometry = getattr(getattr(o3d, "t", None), "geometry", None)
    if geometry is None or not hasattr(geometry, "RaycastingScene"):
        return None
    return o3d


def _import_inspect_core() -> Optional[Any]:
    """Kernel BVH ray caster (``inspect_core.RayCaster``) when available.

    It answers the same first-hit query as the Open3D raycasting scene but
    avoids building a fresh Embree scene per robot pose, which dominated the
    stereo tracker evaluation time.
    """
    try:
        import inspect_core as core  # type: ignore
    except Exception:  # pragma: no cover - optional native accelerator
        return None
    return core if hasattr(core, "RayCaster") else None


def _pixel_directions(fov_deg: float, width: int, height: int) -> np.ndarray:
    """Camera-space ray directions through every pixel centre (cached).

    Local -Z is forward, so a direction of ``(x, y, -1)`` reaches pixel
    ``(u, v)`` when ``x = (u + 0.5 - cx) / fx`` and ``y = (cy - v - 0.5) / fy``.
    The ``z = -1`` makes the ray parameter ``t`` equal the optical-axis depth
    ``-z`` -- the same number the CPU rasteriser interpolates.
    """
    key = (round(float(fov_deg), 9), int(width), int(height))
    cached = _RAY_GRID_CACHE.get(key)
    if cached is None:
        fx, fy, cx, cy = camera_intrinsics(fov_deg, width, height)
        xs = (np.arange(width, dtype=np.float32) + np.float32(0.5) - np.float32(cx)) / np.float32(fx)
        ys = (np.float32(cy) - np.arange(height, dtype=np.float32) - np.float32(0.5)) / np.float32(fy)
        grid = np.empty((height, width, 3), dtype=np.float32)
        grid[:, :, 0] = xs[None, :]
        grid[:, :, 1] = ys[:, None]
        grid[:, :, 2] = np.float32(-1.0)
        cached = np.ascontiguousarray(grid.reshape(-1, 3))
        if len(_RAY_GRID_CACHE) >= 8:
            _RAY_GRID_CACHE.clear()
        _RAY_GRID_CACHE[key] = cached
    return cached


def _raycast_scene(o3d: Any, vertices: np.ndarray, triangles: np.ndarray) -> Any:
    verts = np.ascontiguousarray(vertices, dtype=np.float32)
    tris = np.ascontiguousarray(triangles, dtype=np.uint32)
    key = (
        verts.shape,
        tris.shape,
        hash(verts.tobytes()),
        hash(tris.tobytes()),
    )
    if _RAYCAST_SCENE["key"] == key and _RAYCAST_SCENE["scene"] is not None:
        return _RAYCAST_SCENE["scene"]
    mesh = o3d.t.geometry.TriangleMesh(
        o3d.core.Tensor(verts), o3d.core.Tensor(tris)
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh)
    _RAYCAST_SCENE["key"] = key
    _RAYCAST_SCENE["scene"] = scene
    return scene


def _raycast_depth_triangles(
    vertices: np.ndarray,
    triangles: np.ndarray,
    pose: Mapping[str, Any],
    fov_deg: float,
    width: int,
    height: int,
) -> Optional[np.ndarray]:
    """Depth buffer through Open3D's compiled (Embree) raycasting scene.

    The old CPU rasteriser was a Python loop over triangles with an
    ``np.meshgrid`` per triangle: ~118 ms for the 2748-triangle reference
    part, paid three times per preview refresh (Tracker L/R + Scanner).  The
    raycast moves the per-pixel work into Open3D's multi-threaded C++ kernel
    and the whole 640x400 buffer costs a few milliseconds.  Returns ``None``
    when the raycasting API is unavailable or raises, so the caller can fall
    back to the deterministic NumPy rasteriser.
    """
    o3d = _import_raycast()
    if o3d is None:
        return None
    try:
        tris = triangles
        if len(tris) and (int(tris.min()) < 0 or int(tris.max()) >= len(vertices)):
            in_range = ((tris >= 0) & (tris < len(vertices))).all(axis=1)
            tris = tris[in_range]
        if len(tris) == 0:
            return None
        corners = vertices[tris]
        edge1 = corners[:, 1] - corners[:, 0]
        edge2 = corners[:, 2] - corners[:, 0]
        area2 = np.linalg.norm(np.cross(edge1, edge2), axis=1)
        tris = tris[area2 > 1e-12]
        if len(tris) == 0:
            return None
        rotation = sensor_views.quaternion_to_matrix(
            pose.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
        )
        origin = np.asarray(
            pose.get("position_mm", [0.0, 0.0, 0.0]), dtype=float
        ).reshape(3)
        # The NumPy rasteriser drops any triangle with a vertex behind the
        # near plane; mirror that here so both paths agree near the camera.
        camera_z = (vertices - origin) @ rotation[:, 2]
        in_front = (-camera_z[tris]) > 1.0
        tris = tris[in_front.all(axis=1)]
        if len(tris) == 0:
            return None
        scene = _raycast_scene(o3d, vertices, tris)
        grid = _pixel_directions(fov_deg, width, height)
        rot32 = np.asarray(rotation, dtype=np.float32)
        rays = np.empty((grid.shape[0], 6), dtype=np.float32)
        rays[:, :3] = origin.astype(np.float32)
        rays[:, 3:] = grid @ rot32.T
        answer = scene.cast_rays(o3d.core.Tensor(rays))
        hit = np.asarray(answer["t_hit"].numpy(), dtype=np.float32).reshape(
            height, width
        )
        depth = np.zeros((height, width), dtype=np.float32)
        valid = np.isfinite(hit) & (hit > 1.0)
        depth[valid] = hit[valid]
        return depth
    except Exception:  # pragma: no cover - depends on the Open3D build
        return None


def _rasterise_depth_numpy(
    vertices: np.ndarray,
    triangles: np.ndarray,
    pose: Mapping[str, Any],
    fov_deg: float,
    width: int,
    height: int,
) -> np.ndarray:
    """Reference CPU triangle rasteriser (fallback when raycasting fails)."""
    nearest = np.full((height, width), np.inf, dtype=np.float32)
    u, v, depth = project_with_distortion(vertices, pose, fov_deg, width, height)
    for tri in triangles:
        ids = [int(value) for value in tri]
        if any(value < 0 or value >= len(vertices) for value in ids):
            continue
        if any(depth[value] <= 1.0 for value in ids):
            continue
        p0, p1, p2 = [(u[value], v[value]) for value in ids]
        x0 = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))))
        x1 = min(width - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))))
        y0 = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))))
        y1 = min(height - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))))
        if x1 < x0 or y1 < y0 or (x1 - x0 + 1) * (y1 - y0 + 1) > 4000000:
            continue
        xs, ys = np.meshgrid(
            np.arange(x0, x1 + 1, dtype=np.float32) + 0.5,
            np.arange(y0, y1 + 1, dtype=np.float32) + 0.5,
        )

        def edge(a: Tuple[float, float], b: Tuple[float, float]) -> np.ndarray:
            return (b[0] - a[0]) * (ys - a[1]) - (b[1] - a[1]) * (xs - a[0])

        e0, e1, e2 = edge(p0, p1), edge(p1, p2), edge(p2, p0)
        area = float((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
        if abs(area) < 1e-9:
            continue
        sign = 1.0 if area > 0 else -1.0
        inside = (sign * e0 >= 0) & (sign * e1 >= 0) & (sign * e2 >= 0)
        if not np.any(inside):
            continue
        w0 = sign * e1 / abs(area)
        w1 = sign * e2 / abs(area)
        w2 = sign * e0 / abs(area)
        # Perspective-correct depth: interpolate the *inverse* depth and
        # take the reciprocal, the same way the GPU does.  Linear depth in
        # screen space over-estimates the middle of a large triangle and
        # made the CPU depth buffer disagree with the rendered pixels.
        inv_depth = 1.0 / np.maximum(depth[ids], 1e-6)
        interpolated = 1.0 / np.maximum(
            w0 * inv_depth[0] + w1 * inv_depth[1] + w2 * inv_depth[2], 1e-9
        )
        block = nearest[y0 : y1 + 1, x0 : x1 + 1]
        np.minimum(block, np.where(inside, interpolated, np.inf), out=block)
    result = np.zeros((height, width), dtype=np.float32)
    valid = np.isfinite(nearest)
    result[valid] = nearest[valid]
    return result


def _splat_markers(
    nearest: np.ndarray,
    markers: Mapping[str, Any],
    pose: Mapping[str, Any],
    fov_deg: float,
    width: int,
    height: int,
) -> None:
    """Composites the marker spheres into a ``nearest`` depth buffer in place."""
    positions = list(markers.get("positions") or [])
    if not positions:
        return
    u, v, depth = project_with_distortion(positions, pose, fov_deg, width, height)
    _fx, fy, _cx, _cy = camera_intrinsics(fov_deg, width, height)
    diameter = float(markers.get("diameter_mm") or 8.0)
    for index in range(len(positions)):
        if depth[index] <= 1.0:
            continue
        x, y = float(u[index]), float(v[index])
        radius = max(2.0, 0.5 * fy * diameter / depth[index])
        x0, x1 = max(0, int(x - radius)), min(width - 1, int(x + radius))
        y0, y1 = max(0, int(y - radius)), min(height - 1, int(y + radius))
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(
            np.arange(x0, x1 + 1, dtype=np.float32) + 0.5,
            np.arange(y0, y1 + 1, dtype=np.float32) + 0.5,
        )
        inside = (xs - x) ** 2 + (ys - y) ** 2 <= radius * radius
        block = nearest[y0 : y1 + 1, x0 : x1 + 1]
        np.minimum(
            block,
            np.where(inside, np.float32(depth[index]), np.inf),
            out=block,
        )


def depth_from_geometry(
    workpiece: Mapping[str, Any],
    markers: Mapping[str, Any],
    pose: Mapping[str, Any],
    fov_deg: float,
    width: int,
    height: int,
) -> np.ndarray:
    """Rasterises workpiece triangles and marker spheres into a depth buffer.

    Open3D's offscreen depth buffer is unreliable on some Vulkan drivers, so
    the preview modes use this CPU depth instead.  Triangles go through the
    compiled Embree raycast (a few ms); the deterministic NumPy rasteriser is
    the fallback.  It is the same geometry the planner evaluates, projected
    with the same camera pose.
    """
    vertices = _geometry_array(workpiece, "vertices", float)
    triangles = _geometry_array(workpiece, "triangles", int)
    depth: Optional[np.ndarray] = None
    if len(vertices) and len(triangles):
        depth = _raycast_depth_triangles(
            vertices, triangles, pose, fov_deg, width, height
        )
        if depth is None:
            depth = _rasterise_depth_numpy(
                vertices, triangles, pose, fov_deg, width, height
            )
    if depth is None:
        depth = np.zeros((height, width), dtype=np.float32)
    if not list(markers.get("positions") or []):
        return depth
    nearest = np.full((height, width), np.inf, dtype=np.float32)
    seen = depth > 0.0
    nearest[seen] = depth[seen]
    _splat_markers(nearest, markers, pose, fov_deg, width, height)
    result = np.zeros((height, width), dtype=np.float32)
    valid = np.isfinite(nearest)
    result[valid] = nearest[valid]
    return result


def apply_view_mode(frame: ViewFrame, mode: str) -> np.ndarray:
    """Converts one camera frame into the selected preview mode."""
    selected = str(mode)
    if selected not in VIEW_MODES:
        selected = "rgb"
    rgb = np.asarray(frame.rgb, dtype=np.uint8)
    if selected == "rgb":
        return rgb.copy()
    if selected == "gray":
        grey = (
            0.2126 * rgb[:, :, 0].astype(np.float32)
            + 0.7152 * rgb[:, :, 1].astype(np.float32)
            + 0.0722 * rgb[:, :, 2].astype(np.float32)
        )
        return np.repeat(np.clip(grey, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)
    if selected == "depth":
        return depth_colormap(frame.depth_mm)
    points, colours = depth_to_points(frame)
    if len(points) == 0:
        result = np.zeros_like(rgb)
        result[:] = (10, 16, 28)
        return result
    return sensor_views.render_pointcloud_image(
        points, colours, width=rgb.shape[1], height=rgb.shape[0],
        pose=frame.pose, fov_deg=frame.fov_deg,
    )
