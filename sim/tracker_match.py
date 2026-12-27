"""Stereo Tracker matching gate for planned measurement stations.

The Studio's pose-score HUD already models a real stereo head: every ball-cage
target is projected into both cameras, checked for incidence/ellipse/size,
occlusion by the whole drawn cell and stereo triangulation consistency, and
only pairs that survive are counted as ``matched``.  Planning used to rely
exclusively on the kernel's geometric marker visibility (which has no camera
image model at all), so a station could be accepted with only a handful of
stereo pairs while the HUD reported the true -- far lower -- count.

This module gives the planner the *same* matched count the HUD shows:

* the marker layout and tool-frame transform come from the same functions the
  3D scene draws (:func:`sim.scene_props.cage_marker_world_positions` /
  ``cage_marker_world_normals`` and ``cage_kwargs_from_dataset``);
* the occluder is the union of workpiece, external obstacles, the URDF arm
  meshes (posed with the same ``RobotKinematics.link_frames`` used for the
  drawn arm) and the scanner body/cage, filtered by the same skip prefixes as
  the HUD's ``_scene_ray_occluder``;
* the decision is :meth:`sim.pose_probe.ScoreEngine.measure_tracker` on the
  same preview camera poses, so ``matched`` agrees with the HUD number.

Everything is expressed relative to the loaded dataset/URDF, never to one
robot, scanner or fixture.  Geometry that stays fixed (workpiece, obstacles,
link-local primitives, scanner-local primitives, marker-local seats) is built
once and only rigidly transformed per pose, which keeps evaluating a station
in the ~10 ms range instead of rebuilding meshes every time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Keep in lockstep with ``sim.studio_gui._OCCLUDER_SKIP_PREFIXES`` /
# ``_OCCLUDER_SKIP_NAMES``: targets, the Tracker housing itself, overlays and
# glows are not occluders.
_OCCLUDER_SKIP_PREFIXES = (
    "tracker_",
    "scanner_cage_marker",
    "scanner_cage_glow",
    "scanner_fov",
    "extaxis_",
    "collision_hl_",
)
_OCCLUDER_SKIP_NAMES = frozenset({"__grid__", "coverage_heatmap", "markers_visible"})

#: Fallback minimum matched markers when no configuration supplies one.  It is
#: the same fail-closed default ``configs/score.json`` uses for localisation.
DEFAULT_MIN_MATCHED = 4


@dataclass
class TrackerMatchResult:
    """Per-pose stereo matched-marker verdict."""

    matched: int = 0
    expected: int = 0
    visible: int = 0
    detected: int = 0
    left_only: int = 0
    right_only: int = 0
    threshold: int = DEFAULT_MIN_MATCHED
    available: bool = False
    reasons: Dict[str, int] = field(default_factory=dict)
    detail: str = ""

    @property
    def ok(self) -> bool:
        return bool(self.available and self.matched >= self.threshold)

    @property
    def ratio(self) -> float:
        return float(self.matched) / float(self.expected) if self.expected else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "matched": int(self.matched),
            "expected": int(self.expected),
            "visible": int(self.visible),
            "detected": int(self.detected),
            "left_only": int(self.left_only),
            "right_only": int(self.right_only),
            "ratio": round(float(self.ratio), 4),
            "threshold": int(self.threshold),
            "ok": bool(self.ok),
            "available": bool(self.available),
            "reasons": {str(k): int(v) for k, v in self.reasons.items()},
            "detail": str(self.detail),
        }


def _mesh_arrays(objects: Any) -> Tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(getattr(objects, "vertices", []), dtype=float).reshape(-1, 3)
    triangles = np.asarray(getattr(objects, "triangles", []), dtype=np.int64).reshape(-1, 3)
    if len(vertices) == 0 or len(triangles) == 0:
        return np.zeros((0, 3), dtype=float), np.zeros((0, 3), dtype=np.int64)
    return vertices, triangles


class TrackerStereoMatcher:
    """Evaluates the HUD's stereo matched-marker count for joint vectors.

    Parameters:
        dataset: The scenario ``dataset`` mapping (workpiece, obstacles,
            cameras, optional ball-cage overrides).
        urdf_path: Optional URDF model; when omitted only fixed scene occluders
            are used (no arm / tool frame, so the tool frame is identity).
        threshold: Minimum matched markers a station must reach to be usable.
    """

    def __init__(
        self,
        dataset: Mapping[str, Any],
        *,
        urdf_path: Optional[str] = None,
        threshold: int = DEFAULT_MIN_MATCHED,
    ) -> None:
        self.dataset = dataset
        self.urdf_path = str(urdf_path) if urdf_path else None
        self.threshold = max(1, int(threshold))
        self._ready = False
        self._error = ""
        self._engine: Any = None
        self._robot: Any = None
        self._kin: Any = None
        self._cameras: List[Dict[str, Any]] = []
        self._static_parts: List[Tuple[np.ndarray, np.ndarray]] = []
        self._link_parts: List[Tuple[int, np.ndarray, np.ndarray]] = []
        self._scanner_parts: List[Tuple[np.ndarray, np.ndarray]] = []
        self._static_occluder: Any = None
        self._scanner_occluder: Any = None
        self._link_occluders: List[Tuple[int, Any]] = []
        self._occluder_triangles = 0
        self._local_positions = np.zeros((0, 3), dtype=float)
        self._local_normals = np.zeros((0, 3), dtype=float)
        self._marker_radius_mm = 6.0
        self._expected = 0
        self._threshold_warning = ""

    @property
    def available(self) -> bool:
        self._prepare()
        return self._ready

    @property
    def error(self) -> str:
        self._prepare()
        return self._error

    def _prepare(self) -> None:
        if self._ready or self._error:
            return
        try:
            import open3d as o3d
            from sim import camera_sim, pose_probe, scene_props, urdf_visual
            from sim.robot_kinematics import RobotKinematics

            self._o3d = o3d
            dataset = self.dataset or {}
            # ----- cameras (same preview orientation the HUD consumes) -----
            cameras: List[Dict[str, Any]] = []
            for raw in list(dataset.get("cameras") or [])[:2]:
                camera = dict(raw)
                camera["position_mm"] = list(
                    camera.get("position_mm") or camera.get("translation_mm") or []
                )
                camera["quaternion_wxyz"] = camera.get(
                    "preview_quaternion_wxyz"
                ) or camera.get("quaternion_wxyz")
                camera["fov_deg"] = float(camera.get("fov_deg") or 60.0)
                cameras.append(camera)
            if len(cameras) < 2 or not cameras[0].get("position_mm"):
                raise RuntimeError("dataset has no configured stereo tracker cameras")
            self._cameras = cameras

            # ----- fixed occluders: workpiece + obstacles ------------------
            static_parts: List[Tuple[np.ndarray, np.ndarray]] = []
            for key in ("workpiece",):
                entry = dataset.get(key)
                if isinstance(entry, Mapping):
                    vertices = np.asarray(entry.get("vertices") or [], dtype=float).reshape(-1, 3)
                    triangles = np.asarray(entry.get("triangles") or [], dtype=np.int64).reshape(-1, 3)
                    if len(vertices) and len(triangles):
                        static_parts.append((vertices, triangles))
            for entry in list(dataset.get("obstacles") or []):
                if not isinstance(entry, Mapping):
                    continue
                vertices = np.asarray(entry.get("vertices") or [], dtype=float).reshape(-1, 3)
                triangles = np.asarray(entry.get("triangles") or [], dtype=np.int64).reshape(-1, 3)
                if len(vertices) and len(triangles):
                    static_parts.append((vertices, triangles))
            self._static_parts = static_parts

            # ----- tool cage layout (local seats) --------------------------
            cage_kwargs = scene_props.cage_kwargs_from_dataset(dataset)
            eye = np.eye(4, dtype=float)
            self._local_positions = np.asarray(
                scene_props.cage_marker_world_positions(eye, **cage_kwargs), dtype=float
            ).reshape(-1, 3)
            local_normals = np.asarray(
                scene_props.cage_marker_world_normals(eye, **cage_kwargs), dtype=float
            ).reshape(-1, 3)
            if len(local_normals) != len(self._local_positions):
                local_normals = np.zeros_like(self._local_positions)
            self._local_normals = local_normals
            self._marker_radius_mm = float(
                cage_kwargs.get("marker_radius_mm")
                or scene_props.DEFAULT_CAGE_MARKER_RADIUS_MM
            )
            self._expected = int(len(self._local_positions))

            # ----- scanner prop in tool-local coordinates ------------------
            scanner_parts: List[Tuple[np.ndarray, np.ndarray]] = []
            for name, geometry, _colour, _shader in scene_props.build_scanner_prop(
                o3d, eye, sensor_frame=None, focus=None, show_zones=False, **cage_kwargs
            ):
                if name.startswith(_OCCLUDER_SKIP_PREFIXES) or name in _OCCLUDER_SKIP_NAMES:
                    continue
                vertices, triangles = _mesh_arrays(geometry)
                if len(vertices) and len(triangles):
                    scanner_parts.append((vertices, triangles))
            self._scanner_parts = scanner_parts

            # ----- arm link meshes in link-local coordinates ---------------
            link_parts: List[Tuple[int, np.ndarray, np.ndarray]] = []
            if self.urdf_path:
                robot = urdf_visual.parse_urdf_visual(self.urdf_path)
                tip = urdf_visual.default_tip_link(robot)
                self._robot = robot
                self._kin = RobotKinematics(robot, tip_link=tip)
                owner_of = {
                    f"urdf:{link.name}:{part}": index
                    for index, link in enumerate(robot.links)
                    for part in range(len(link.visuals))
                }
                identity_frames = [
                    np.eye(4, dtype=float).tolist() for _ in range(len(robot.links))
                ]
                for name, geometry, _colour in urdf_visual.build_link_meshes(
                    o3d, robot, identity_frames
                ):
                    owner = owner_of.get(name)
                    if owner is None:
                        continue
                    vertices, triangles = _mesh_arrays(geometry)
                    if len(vertices) and len(triangles):
                        link_parts.append((int(owner), vertices, triangles))
            self._link_parts = link_parts
            if not static_parts and not scanner_parts and not link_parts:
                raise RuntimeError("no occluder geometry available for stereo matching")
            # One BVH per rigid body, built once in that body's own frame.
            # A pose then only rigidly transforms the query rays into each
            # frame (distances are invariant), instead of rebuilding a merged
            # world-space BVH of every vertex for every pose.
            if static_parts:
                self._static_occluder = camera_sim.RayOccluder.from_meshes(static_parts)
            if scanner_parts:
                self._scanner_occluder = camera_sim.RayOccluder.from_meshes(scanner_parts)
            grouped: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
            for owner, vertices, triangles in link_parts:
                grouped.setdefault(int(owner), []).append((vertices, triangles))
            for owner, layers in sorted(grouped.items()):
                built = camera_sim.RayOccluder.from_meshes(layers)
                if built is not None:
                    self._link_occluders.append((owner, built))
            self._occluder_triangles = int(
                (self._static_occluder.triangle_count if self._static_occluder is not None else 0)
                + (self._scanner_occluder.triangle_count if self._scanner_occluder is not None else 0)
                + sum(int(occ.triangle_count) for _owner, occ in self._link_occluders)
            )
            self._engine = pose_probe.ScoreEngine()

            # Resolve the score engine's own required threshold too, so a
            # config mismatch between fidelity and score.json cannot flip a
            # pass/fail verdict between caller and report.
            try:
                self._engine.config.tracker_min_matched = int(self.threshold)
            except Exception:
                pass
            self._ready = True
        except Exception as exc:  # pragma: no cover - depends on host geometry
            self._error = f"{type(exc).__name__}: {exc}"

    def _tool_frames(self, q: Sequence[float]) -> Tuple[List[np.ndarray], np.ndarray]:
        if self._kin is None:
            return [], np.eye(4, dtype=float)
        frames = [
            np.asarray(frame, dtype=float).reshape(4, 4)
            for frame in self._kin.link_frames(np.asarray(q, dtype=float))
        ]
        if not frames:
            return [], np.eye(4, dtype=float)
        return frames, frames[-1]

    def _parts(self, frames: Sequence[np.ndarray], tool: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
        parts = list(self._static_parts)
        rotation = tool[:3, :3]
        translation = tool[:3, 3]
        for vertices, triangles in self._scanner_parts:
            world = vertices @ rotation.T + translation
            parts.append((world, triangles))
        for owner, vertices, triangles in self._link_parts:
            if 0 <= owner < len(frames):
                frame = frames[owner]
                world = vertices @ frame[:3, :3].T + frame[:3, 3]
            else:
                world = vertices
            parts.append((world, triangles))
        return parts

    def _posed_occluder(
        self, frames: Sequence[np.ndarray], tool: np.ndarray
    ) -> Any:
        """World-space query view over the per-body local BVHs at this pose.

        Returns ``None`` when no local BVH could be built (so the caller falls
        back to the historical per-pose merged occluder).
        """
        if self._occluder_triangles <= 0:
            return None
        bodies: List[Tuple[Any, Optional[np.ndarray], Optional[np.ndarray]]] = []
        if self._static_occluder is not None:
            bodies.append((self._static_occluder, None, None))
        if self._scanner_occluder is not None:
            bodies.append(
                (
                    self._scanner_occluder,
                    np.asarray(tool[:3, :3], dtype=np.float64),
                    np.asarray(tool[:3, 3], dtype=np.float64),
                )
            )
        for owner, occluder in self._link_occluders:
            if 0 <= owner < len(frames):
                frame = frames[owner]
                bodies.append(
                    (
                        occluder,
                        np.asarray(frame[:3, :3], dtype=np.float64),
                        np.asarray(frame[:3, 3], dtype=np.float64),
                    )
                )
            else:
                bodies.append((occluder, None, None))
        return _PosedRayOccluder(bodies, self._occluder_triangles)

    def ok(self, q: Sequence[float]) -> bool:
        """Boolean gate: same verdict as ``evaluate_joints(q).ok`` with early exit.

        Used by the planner's smooth-route gate, which only needs the boolean
        and evaluates hundreds of near-identical station candidates; the full
        report stays available through :meth:`evaluate_joints`.
        """
        self._prepare()
        if not self._ready or self._expected <= 0:
            return False
        try:
            frames, tool = self._tool_frames(q)
            occluder = self._posed_occluder(frames, tool)
            if occluder is None:
                parts = self._parts(frames, tool)
                occluder = camera_sim_ray_occluder(parts)
            rotation = tool[:3, :3]
            translation = tool[:3, 3]
            positions = self._local_positions @ rotation.T + translation
            normals = self._local_normals @ rotation.T
            markers = {
                "ids": [f"m{index}" for index in range(self._expected)],
                "positions": positions,
                "normals": normals,
                "diameter_mm": 2.0 * self._marker_radius_mm,
            }
            return bool(
                self._engine.tracker_at_least(
                    markers,
                    self._cameras,
                    required=self.threshold,
                    ray_occluder=occluder,
                )
            )
        except Exception:
            return False

    def evaluate_joints(self, q: Sequence[float]) -> TrackerMatchResult:
        """Stereo matched-marker count for one joint vector."""
        self._prepare()
        if not self._ready:
            return TrackerMatchResult(
                threshold=self.threshold, available=False, detail=self._error
            )
        frames, tool = self._tool_frames(q)
        try:
            occluder = self._posed_occluder(frames, tool)
            if occluder is None:
                parts = self._parts(frames, tool)
                occluder = camera_sim_ray_occluder(parts)
            rotation = tool[:3, :3]
            translation = tool[:3, 3]
            positions = self._local_positions @ rotation.T + translation
            normals = self._local_normals @ rotation.T
            markers = {
                "ids": [f"m{index}" for index in range(self._expected)],
                "positions": positions.tolist(),
                "normals": normals.tolist(),
                "diameter_mm": 2.0 * self._marker_radius_mm,
            }
            report = self._engine.measure_tracker(
                markers,
                self._cameras,
                required=self.threshold,
                ray_occluder=occluder,
            )
        except Exception as exc:  # pragma: no cover - malformed geometry
            return TrackerMatchResult(
                threshold=self.threshold,
                available=False,
                detail=f"{type(exc).__name__}: {exc}",
            )
        return TrackerMatchResult(
            matched=int(report.matched),
            expected=int(report.expected),
            visible=int(report.visible),
            detected=int(report.detected),
            left_only=int(report.left_only),
            right_only=int(report.right_only),
            threshold=int(self.threshold),
            available=bool(report.available),
            reasons={str(k): int(v) for k, v in dict(report.reasons or {}).items()},
            detail=str(report.detail or ""),
        )

    def evaluate_many(self, joints: Sequence[Sequence[float]]) -> List[TrackerMatchResult]:
        return [self.evaluate_joints(q) for q in joints]


class _PosedRayOccluder:
    """Composite occluder: one prebuilt BVH per rigid body, posed per query.

    Queries stay in world coordinates; each body transforms the ray origin and
    target into its local frame.  A rigid transform preserves the distance
    along the unit ray, so ``first_hit`` (and therefore the probe visibility
    fractions) is the pointwise minimum over the bodies -- identical to a
    single merged world-space occluder without rebuilding any BVH per pose.
    """

    def __init__(
        self,
        bodies: Sequence[Tuple[Any, Optional[np.ndarray], Optional[np.ndarray]]],
        triangle_count: int,
    ) -> None:
        self._bodies = [entry for entry in bodies if entry[0] is not None]
        self.triangle_count = int(triangle_count)
        # Native multi-body query: one C++ call transforms the probes and takes
        # the minimum over every rigid body instead of per-body numpy work.
        self._native: Any = None
        try:
            import inspect_core as core

            posed_cls = getattr(core, "PosedRayCaster", None)
            if posed_cls is not None and self._bodies:
                casters: List[Tuple[Any, Optional[np.ndarray], Optional[np.ndarray]]] = []
                for occluder, rotation, translation in self._bodies:
                    caster = getattr(occluder, "_native", None)
                    if caster is None:
                        casters = []
                        break
                    casters.append((caster, rotation, translation))
                if casters:
                    posed = posed_cls()
                    for caster, rotation, translation in casters:
                        if rotation is None or translation is None:
                            posed.add_static(caster)
                        else:
                            posed.add_body(
                                caster,
                                np.asarray(rotation, dtype=np.float64),
                                np.asarray(translation, dtype=np.float64),
                            )
                    self._native = posed
        except Exception:
            self._native = None

    def first_hit(self, origin: Sequence[float], targets: np.ndarray) -> np.ndarray:
        points = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
        start = np.asarray(origin, dtype=np.float64).reshape(3)
        if self._native is not None:
            try:
                return np.asarray(self._native.first_hit(start, points), dtype=np.float64)
            except Exception:
                self._native = None
        best: Optional[np.ndarray] = None
        for occluder, rotation, translation in self._bodies:
            if rotation is None or translation is None:
                hits = occluder.first_hit(start, points)
            else:
                hits = occluder.first_hit(
                    (start - translation) @ rotation,
                    (points - translation) @ rotation,
                )
            hits = np.asarray(hits, dtype=np.float64)
            best = hits if best is None else np.minimum(best, hits)
        if best is None:
            return np.full(len(points), np.inf, dtype=np.float64)
        return best

    def blocked_before(
        self,
        origin: Sequence[float],
        targets: np.ndarray,
        thresholds: np.ndarray,
    ) -> np.ndarray:
        """Per target: True when any body blocks the ray before its limit."""
        points = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
        start = np.asarray(origin, dtype=np.float64).reshape(3)
        limits = np.ascontiguousarray(np.asarray(thresholds, dtype=np.float64).reshape(-1))
        if len(limits) != len(points):
            raise ValueError("thresholds must match targets")
        if self._native is not None:
            try:
                return np.asarray(
                    self._native.any_hit_before(start, points, limits), dtype=bool
                )
            except Exception:
                self._native = None
        return self.first_hit(start, points) < limits

    def visible_fractions(
        self,
        origin: Sequence[float],
        centres: np.ndarray,
        normals: Optional[np.ndarray],
        radii_mm: np.ndarray,
    ) -> np.ndarray:
        from sim import camera_sim

        return camera_sim.visible_fractions_from_first_hit(
            self.first_hit, origin, centres, normals, radii_mm
        )


def camera_sim_ray_occluder(parts: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Any:
    """Builds the Embree occluder from ``(vertices, triangles)`` pairs."""
    from sim import camera_sim

    return camera_sim.RayOccluder.from_meshes(parts)
