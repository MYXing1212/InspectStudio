# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Open3D visualization for InspectStudio (scene, heat-map, markers, path).

Rendering policy
----------------
This module must run in CI and on a head-less build machine, so it never opens a
window by default. It renders through
``open3d.visualization.rendering.OffscreenRenderer`` (Filament, offscreen), which
needs no X11/Wayland display and no GLFW window.

If the offscreen renderer cannot be created at all – a machine without a Vulkan
or OpenGL driver, or an Open3D wheel with rendering stripped – the module
**does not pretend to have succeeded**. It falls back to exporting coloured PLY
files and returns ``status="degraded"`` together with the concrete reason, which
the CLI prints and records in the report. An interactive window is available
only when the caller explicitly asks for it *and* the environment has a display.

Layers
------
``workpiece``      solid light-grey mesh
``obstacles``      darker grey meshes
``arm``            link-capsule skeleton for one configuration
``tracker``        camera frusta at their world poses
``markers``        ball-cage markers, green = visible from the Tracker,
                   red = occluded / rejected for the shown detection stations
``heatmap``        every detection sample coloured by ``per_point_best_quality``,
                   with ``per_point_covered`` as the mask (uncovered samples are
                   neutral grey); both read from ``CoverageReport.to_json()``
``path``           trajectory polyline, one colour per segment, blocked
                   segments in alarm red
``stations``       a sensor frame (X red / Y green / Z blue) per measurement
                   station

Units are millimetres throughout, matching the kernel.
"""

from __future__ import annotations

import contextlib
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "COLOR_BACKGROUND",
    "COLOR_COLLISION",
    "COLOR_MARKER_INVISIBLE",
    "COLOR_MARKER_VISIBLE",
    "COLOR_PATH",
    "COLOR_STATION_X",
    "COLOR_STATION_Y",
    "COLOR_STATION_Z",
    "DEFAULT_HEIGHT",
    "DEFAULT_WIDTH",
    "VisualizationResult",
    "VisualizationUnavailable",
    "available",
    "render",
    "render_interactive",
    "InteractiveViewer",
]

# The pure interaction state lives in a sibling module with no Open3D import,
# so its transitions can be unit-tested on a head-less machine. Load it by file
# path when ``sim`` is not an installed package (same situation as this module).
def _load_interactive_module() -> Any:
    import importlib.util

    try:
        import importlib as _importlib

        return _importlib.import_module("sim.interactive")
    except Exception:
        pass
    module_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "interactive.py")
    spec = importlib.util.spec_from_file_location("inspect_studio_interactive", module_path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot load interaction state from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_interactive = _load_interactive_module()

DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 800

COLOR_BACKGROUND: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
COLOR_WORKPIECE: Tuple[float, float, float] = (0.78, 0.78, 0.80)
COLOR_OBSTACLE: Tuple[float, float, float] = (0.35, 0.35, 0.38)
COLOR_ARM: Tuple[float, float, float] = (0.20, 0.45, 0.85)
COLOR_TRACKER: Tuple[float, float, float] = (0.65, 0.25, 0.75)
COLOR_MARKER_VISIBLE: Tuple[float, float, float] = (0.10, 0.70, 0.25)
COLOR_MARKER_INVISIBLE: Tuple[float, float, float] = (0.85, 0.10, 0.10)
COLOR_UNCOVERED: Tuple[float, float, float] = (0.55, 0.55, 0.55)
COLOR_PATH: Tuple[float, float, float] = (1.00, 0.55, 0.00)
COLOR_COLLISION: Tuple[float, float, float] = (0.90, 0.00, 0.00)
COLOR_STATION_X: Tuple[float, float, float] = (0.90, 0.15, 0.15)
COLOR_STATION_Y: Tuple[float, float, float] = (0.15, 0.70, 0.20)
COLOR_STATION_Z: Tuple[float, float, float] = (0.15, 0.25, 0.90)

#: One-line-per-key help printed by the interactive window's H key.
INTERACTIVE_HELP = (
    "InspectStudio interactive keys:",
    "  1-8  toggle workpiece/obstacles/arm/tracker/markers/heatmap/path/stations",
    "  0    show all / hide all",
    "  <- -> previous / next measurement station",
    "  SPACE play / pause station replay",
    "  F1/F2/F3 request low/mid/high fidelity (replans; rejected if it fails)",
    "  R    reset view    H    show this help",
)

#: Length of a station frame axis and of a camera frustum edge, in mm.
STATION_AXIS_MM = 60.0
CAMERA_FRUSTUM_MM = 120.0

#: Offset applied to the coverage heat-map points along their surface normal
#: (mm), so they are not swallowed by the workpiece triangles they lie on.
HEATMAP_NORMAL_OFFSET_MM = 0.8

#: Point size in pixels for point-cloud layers.
POINT_SIZE_PX = 9.0


class VisualizationUnavailable(RuntimeError):
    """Raised when Open3D itself cannot be imported.

    A missing renderer is *not* fatal: :func:`render` degrades to PLY export.
    A missing Open3D is fatal for this module and is reported as such.
    """


@dataclass
class VisualizationResult:
    """Outcome of one render attempt.

    Attributes:
        status: ``"rendered"`` when a PNG was produced, ``"degraded"`` when only
            geometry files were written.
        png_path: Path of the rendered image, or ``None``.
        geometry_paths: PLY files written (always populated when possible).
        reason: Why the status is ``degraded``; ``None`` when rendered.
        width: Image width in pixels (0 when not rendered).
        height: Image height in pixels (0 when not rendered).
        layers: Layer name → number of primitives drawn, for the report.
        interaction: Final interactive-state snapshot (only for interactive
            windows); absent from offscreen renders.
    """

    status: str
    png_path: Optional[str] = None
    geometry_paths: Dict[str, str] = field(default_factory=dict)
    reason: Optional[str] = None
    width: int = 0
    height: int = 0
    layers: Dict[str, int] = field(default_factory=dict)
    interaction: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Returns the JSON-serialisable status block embedded in the report."""
        payload: Dict[str, Any] = {
            "status": self.status,
            "layers": dict(sorted(self.layers.items())),
        }
        if self.png_path is not None:
            payload["png"] = os.path.basename(self.png_path)
        if self.reason is not None:
            payload["reason"] = self.reason
        if self.geometry_paths:
            payload["geometry"] = {
                name: os.path.basename(path)
                for name, path in sorted(self.geometry_paths.items())
            }
        if self.width and self.height:
            payload["resolution_px"] = [self.width, self.height]
        if self.interaction is not None:
            payload["interaction"] = dict(self.interaction)
        return payload


# ---------------------------------------------------------------------------
# Open3D import
# ---------------------------------------------------------------------------
def _import_open3d() -> Any:
    """Imports Open3D lazily so ``--headless``-less runs never pay for it.

    Raises:
        VisualizationUnavailable: When Open3D is not installed.
    """
    try:
        import open3d as o3d  # noqa: F401  (presence check)
    except ImportError as exc:  # pragma: no cover - install dependent
        raise VisualizationUnavailable(
            "open3d is not installed; run 'python -m pip install open3d==0.20.0' "
            "(see README third-party notices)"
        ) from exc
    return o3d


def available() -> Tuple[bool, Optional[str]]:
    """Reports whether Open3D (and thus rendering) is usable.

    Returns:
        ``(True, None)`` when Open3D imports, else ``(False, reason)``.
    """
    try:
        _import_open3d()
    except VisualizationUnavailable as exc:
        return False, str(exc)
    return True, None


@contextlib.contextmanager
def _stdout_to_stderr() -> Iterator[None]:
    """Redirects the process's stdout file descriptor to stderr.

    Open3D's Filament engine prints a multi-line banner ("FEngine resolved
    backend: Vulkan", the selected GPU, ...) straight to file descriptor 1 when
    the offscreen renderer is constructed. The CLI's stdout must stay a single
    parseable JSON document, so the banner is diverted to stderr for the duration
    of the render and the original descriptor is restored afterwards.

    The redirection is done with ``os.dup2`` rather than by rebinding
    ``sys.stdout`` because the banner comes from native code that writes to fd 1
    directly. If the platform refuses the descriptor juggling the context manager
    degrades to a no-op instead of failing the render.
    """
    try:
        sys.stdout.flush()
    except Exception:  # pragma: no cover - closed stream
        pass
    try:
        saved = os.dup(1)
    except Exception:  # pragma: no cover - exotic platform
        yield
        return
    try:
        os.dup2(2, 1)
        yield
    finally:
        try:
            sys.stdout.flush()
        except Exception:  # pragma: no cover - closed stream
            pass
        try:
            os.dup2(saved, 1)
        finally:
            os.close(saved)


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------
def _heatmap_color(quality: float, maximum: float, covered: bool = True) -> List[float]:
    """Maps a per-point quality onto a blue → green → red ramp.

    Args:
        quality: ``per_point_best_quality`` for the point.
        maximum: Largest quality in the set; ``<= 0`` means "nothing covered".
        covered: ``per_point_covered`` for the point. An uncovered sample is
            painted with the neutral grey of :data:`COLOR_UNCOVERED` instead of
            the low end of the ramp, so "measured badly" and "never measured"
            are distinguishable in a screenshot.

    Returns:
        An RGB triple in ``[0, 1]``.
    """
    if not covered or maximum <= 0.0:
        return list(COLOR_UNCOVERED)
    ratio = max(0.0, min(1.0, quality / maximum))
    # Piecewise ramp: 0.0 -> blue, 0.5 -> green, 1.0 -> red.
    if ratio <= 0.5:
        local = ratio / 0.5
        return [0.10 + 0.00 * local, 0.25 + 0.55 * local, 0.85 - 0.35 * local]
    local = (ratio - 0.5) / 0.5
    return [0.10 + 0.80 * local, 0.80 - 0.60 * local, 0.50 - 0.45 * local]


def _station_frame(origin: Sequence[float], quaternion_wxyz: Sequence[float]) -> List[List[float]]:
    """Returns the three world-space axis segments of a pose.

    Args:
        origin: Frame origin in mm.
        quaternion_wxyz: Unit quaternion ordered ``[w, x, y, z]``.

    Returns:
        Three ``[start, end]`` segment pairs (X, Y, Z axes of the frame).
    """
    w, x, y, z = (float(value) for value in quaternion_wxyz)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 1e-12:
        w, x, y, z, norm = 1.0, 0.0, 0.0, 0.0, 1.0
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    rotation = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )
    origin_list = [float(value) for value in origin]
    segments: List[List[float]] = []
    for column in range(3):
        endpoint = [
            origin_list[row] + STATION_AXIS_MM * rotation[row][column]
            for row in range(3)
        ]
        segments.append([list(origin_list), endpoint])
    return segments


# ---------------------------------------------------------------------------
# Layer construction
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Crisp / smooth normals (crease-aware shading)
# ---------------------------------------------------------------------------
#: Faces meeting at an angle sharper than this keep separate vertex normals.
#: Shared-vertex meshes (welded STL, subdivided scan-overlay meshes, B-rep
#: tessellations) normally go through Open3D's ``compute_vertex_normals``,
#: which blends *every* meeting face into one normal.  Around a hole rim or a
#: stamped flange that pulls the whole surrounding plane's corner normals off
#: axis and shades it as a wedge/stripe that slides with the camera -- the
#: "fabric-like streaks on the part" report.  Splitting normals above this
#: angle keeps hard edges crisp while gentle curvature stays smooth.
CREASE_ANGLE_DEG = 35.0


def _unit_rows(vectors: Any) -> Any:
    """Row-wise normalisation that maps zero-length rows to +Z."""
    import numpy as np

    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe = np.where(lengths > 1e-12, lengths, 1.0)
    unit = vectors / safe
    zero = (lengths[:, 0] <= 1e-12)
    if np.any(zero):
        unit[zero] = (0.0, 0.0, 1.0)
    return unit


def _crease_normals(vertices: Any, triangles: Any, structure: Mapping[str, Any]) -> Any:
    """Area-weighted normals for the split vertices described by ``structure``."""
    import numpy as np

    corner_face = structure["corner_face"]
    corner_slot = structure["corner_slot"]
    slot_count = int(structure["slot_count"])
    corners = vertices[triangles]
    face_cross = np.cross(
        corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    )
    accumulated = np.zeros((slot_count, 3), dtype=float)
    np.add.at(accumulated, corner_slot, face_cross[corner_face])
    return _unit_rows(accumulated)


def crease_surface(
    vertices: Sequence[Sequence[float]],
    triangles: Sequence[Sequence[int]],
    *,
    angle_deg: float = CREASE_ANGLE_DEG,
) -> Dict[str, Any]:
    """Builds a split-normal surface from shared-vertex geometry.

    Returns a dict with

    * ``vertices`` / ``triangles``: the render mesh (vertices split only where
      faces meet sharper than ``angle_deg``);
    * ``normals``: one unit normal per split vertex, area-weighted over the
      faces assigned to that vertex's smooth cluster;
    * ``source``: for every split vertex, its original vertex index (used to
      project per-vertex colours onto the split mesh);
    * ``structure``: the corner-to-slot table :func:`refresh_crease_normals`
      needs to recompute normals in place when the vertices move (turntable).

    Pure NumPy and deterministic: corner order is face order, so repeated calls
    on the same mesh return identical arrays.
    """
    import numpy as np

    raw_vertices = np.asarray(vertices, dtype=float).reshape(-1, 3)
    raw_triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    vertex_count = len(raw_vertices)
    triangle_count = len(raw_triangles)
    if vertex_count == 0 or triangle_count == 0:
        return {
            "vertices": raw_vertices.copy(),
            "triangles": raw_triangles.copy(),
            "normals": np.tile((0.0, 0.0, 1.0), (vertex_count, 1)),
            "source": np.arange(vertex_count, dtype=np.int64),
            "structure": {
                "corner_face": np.zeros(0, dtype=np.int64),
                "corner_slot": np.zeros(0, dtype=np.int64),
                "slot_count": vertex_count,
            },
        }
    corners = raw_vertices[raw_triangles]                     # (M, 3, 3)
    face_cross = np.cross(
        corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    )                                                          # 2*area*normal
    areas = 0.5 * np.linalg.norm(face_cross, axis=1)
    face_unit = _unit_rows(face_cross)
    degenerate = areas <= 1e-12
    if np.any(degenerate):
        face_unit[degenerate] = (0.0, 0.0, 1.0)
    corner_face = np.repeat(np.arange(triangle_count, dtype=np.int64), 3)
    corner_vertex = raw_triangles.reshape(-1)                 # (3M,)
    cos_limit = math.cos(math.radians(min(180.0, max(0.0, float(angle_deg)))))
    # Conservative softness test: if every corner normal lies within half the
    # crease angle of the vertex mean, every pair is within the full angle.
    mean_accumulated = np.zeros((vertex_count, 3), dtype=float)
    np.add.at(mean_accumulated, corner_vertex, face_cross[corner_face])
    mean_unit = _unit_rows(mean_accumulated)
    corner_dots = np.einsum(
        "ij,ij->i", face_unit[corner_face], mean_unit[corner_vertex]
    )
    min_dots = np.ones(vertex_count, dtype=float)
    np.minimum.at(min_dots, corner_vertex, corner_dots)
    smooth_limit = math.cos(math.radians(min(90.0, max(0.0, angle_deg * 0.5))))
    corner_cluster = np.zeros(len(corner_vertex), dtype=np.int64)
    # Only vertices that fail the conservative test need a greedy clustering
    # pass; in a CAD mesh those are the edges, hole rims and corners.
    hard_vertices = np.flatnonzero(min_dots < smooth_limit - 1e-9)
    if len(hard_vertices):
        order = np.argsort(corner_vertex, kind="stable")
        sorted_vertex = corner_vertex[order]
        known, starts, counts = np.unique(
            sorted_vertex, return_index=True, return_counts=True
        )
        positions = np.searchsorted(known, hard_vertices)
        for position, vertex in zip(positions.tolist(), hard_vertices.tolist()):
            start = int(starts[position])
            count = int(counts[position])
            incident = order[start:start + count]
            representatives: List[Any] = []
            assignments: List[int] = []
            for corner in incident.tolist():
                normal = face_unit[corner_face[corner]]
                chosen = -1
                for index, representative in enumerate(representatives):
                    if float(np.dot(normal, representative)) >= cos_limit - 1e-9:
                        chosen = index
                        break
                if chosen < 0:
                    chosen = len(representatives)
                    representatives.append(normal)
                assignments.append(chosen)
            corner_cluster[incident] = assignments
    stride = int(corner_cluster.max()) + 1
    keys = corner_vertex * stride + corner_cluster
    unique_keys, corner_slot = np.unique(keys, return_inverse=True)
    source = (unique_keys // stride).astype(np.int64)
    split_triangles = corner_slot.reshape(-1, 3).astype(np.int64)
    structure: Dict[str, Any] = {
        "corner_face": corner_face,
        "corner_slot": corner_slot.astype(np.int64),
        "slot_count": int(len(source)),
    }
    split_vertices = raw_vertices[source].copy()
    normals = _crease_normals(split_vertices, split_triangles, structure)
    return {
        "vertices": split_vertices,
        "triangles": split_triangles,
        "normals": normals,
        "source": source,
        "structure": structure,
    }


def refresh_crease_normals(
    vertices: Sequence[Sequence[float]],
    triangles: Sequence[Sequence[int]],
    structure: Mapping[str, Any],
) -> Any:
    """Recomputes the normals of a crease surface after its vertices moved."""
    import numpy as np

    moved = np.asarray(vertices, dtype=float).reshape(-1, 3)
    faces = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    return _crease_normals(moved, faces, structure)


def build_crease_mesh(
    o3d: Any,
    surface: Mapping[str, Any],
    color: Sequence[float],
) -> Any:
    """Creates an Open3D mesh from :func:`crease_surface` output."""
    import numpy as np

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(
        np.ascontiguousarray(surface["vertices"], dtype=float)
    )
    mesh.triangles = o3d.utility.Vector3iVector(
        np.ascontiguousarray(surface["triangles"], dtype=np.int64)
    )
    rgb = [float(channel) for channel in list(color)[:3]]
    mesh.vertex_colors = o3d.utility.Vector3dVector(
        np.tile(np.asarray(rgb, dtype=float), (len(surface["vertices"]), 1))
    )
    mesh.vertex_normals = o3d.utility.Vector3dVector(
        np.ascontiguousarray(surface["normals"], dtype=float)
    )
    return mesh


def _make_mesh(o3d: Any, vertices: Sequence[Sequence[float]],
               triangles: Sequence[Sequence[int]],
               color: Sequence[float]) -> Any:
    """Builds a uniformly coloured triangle mesh with crease-aware normals.

    A shared-vertex mesh handed to ``compute_vertex_normals`` blends every
    meeting face, so hole rims and folded edges drag whole planes' normals off
    axis and light them as wedges/stripes.  The crease split keeps those edges
    sharp (see :func:`crease_surface`); single-plane meshes are unchanged.
    """
    return build_crease_mesh(o3d, crease_surface(vertices, triangles), color)


def _make_lines(o3d: Any, segments: Sequence[Sequence[Sequence[float]]],
                color: Sequence[float]) -> Any:
    """Builds a coloured line set from ``[[p0, p1], ...]`` segments."""
    points: List[List[float]] = []
    indices: List[List[int]] = []
    for start, end in segments:
        indices.append([len(points), len(points) + 1])
        points.append([float(value) for value in start])
        points.append([float(value) for value in end])
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(points)
    line_set.lines = o3d.utility.Vector2iVector(indices)
    line_set.paint_uniform_color(list(color))
    return line_set


def _make_point_cloud(o3d: Any, positions: Sequence[Sequence[float]],
                      colors: Sequence[Sequence[float]]) -> Any:
    """Builds a point cloud with per-point colours."""
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(
        [[float(v) for v in row] for row in positions]
    )
    cloud.colors = o3d.utility.Vector3dVector(
        [[float(v) for v in row] for row in colors]
    )
    return cloud


def _material(o3d: Any, shader: str, *, point_size: float = POINT_SIZE_PX,
              line_width: float = 4.0) -> Any:
    """Builds a Filament material record, guarding optional attributes."""
    record = o3d.visualization.rendering.MaterialRecord()
    record.shader = shader
    if hasattr(record, "point_size"):
        record.point_size = float(point_size)
    if hasattr(record, "line_width"):
        record.line_width = float(line_width)
    return record


def _build_layers(
    o3d: Any,
    *,
    scene_dataset: Mapping[str, Any],
    coverage_payload: Mapping[str, Any],
    trajectory_payload: Mapping[str, Any],
    marker_visibility: Optional[Mapping[str, Any]],
    link_frames: Optional[Sequence[Sequence[Sequence[float]]]] = None,
) -> Tuple[List[Tuple[str, Any, str]], Dict[str, int]]:
    """Builds every renderable layer.

    Args:
        o3d: The imported Open3D module.
        scene_dataset: ``Scenario.dataset`` mirror (workpiece/obstacles/markers/
            cameras/targets).
        coverage_payload: ``json.loads(CoverageReport.to_json())``.
        trajectory_payload: ``json.loads(Trajectory.to_json())``.
        marker_visibility: ``{"visible_ids": [...], "invisible_ids": [...]}`` or
            ``None`` to colour every marker as visible.
        link_frames: ``dof + 1`` 4x4 matrices for the arm skeleton.

    Returns:
        ``(layers, counts)``: layers are ``(name, geometry, shader)`` triples.
    """
    layers: List[Tuple[str, Any, str]] = []
    counts: Dict[str, int] = {}

    workpiece = scene_dataset.get("workpiece") or {}
    if workpiece.get("triangles"):
        layers.append(
            (
                "workpiece",
                _make_mesh(
                    o3d,
                    workpiece.get("vertices", []),
                    workpiece.get("triangles", []),
                    COLOR_WORKPIECE,
                ),
                "defaultLit",
            )
        )
        counts["workpiece_triangles"] = len(workpiece.get("triangles", []))

    obstacle_triangles = 0
    for index, obstacle in enumerate(scene_dataset.get("obstacles") or []):
        if not obstacle.get("triangles"):
            continue
        layers.append(
            (
                f"obstacle_{index}",
                _make_mesh(
                    o3d,
                    obstacle.get("vertices", []),
                    obstacle.get("triangles", []),
                    COLOR_OBSTACLE,
                ),
                "defaultLit",
            )
        )
        obstacle_triangles += len(obstacle["triangles"])
    counts["obstacle_triangles"] = obstacle_triangles

    # Arm skeleton: one capsule axis per link, drawn as a thick line.
    arm_segments: List[List[List[float]]] = []
    if link_frames:
        for index in range(len(link_frames) - 1):
            start = [float(link_frames[index][row][3]) for row in range(3)]
            end = [float(link_frames[index + 1][row][3]) for row in range(3)]
            arm_segments.append([start, end])
    if arm_segments:
        layers.append(("arm_skeleton", _make_lines(o3d, arm_segments, COLOR_ARM), "unlitLine"))
        counts["arm_links"] = len(arm_segments)

    # Tracker camera frusta.
    camera_segments: List[List[List[float]]] = []
    for camera in scene_dataset.get("cameras") or []:
        origin = camera.get("position_mm", [0.0, 0.0, 0.0])
        axes = _station_frame(origin, camera.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0]))
        for axis in axes:
            camera_segments.append(
                [axis[0], [
                    axis[0][0] + (axis[1][0] - axis[0][0]) * CAMERA_FRUSTUM_MM / STATION_AXIS_MM,
                    axis[0][1] + (axis[1][1] - axis[0][1]) * CAMERA_FRUSTUM_MM / STATION_AXIS_MM,
                    axis[0][2] + (axis[1][2] - axis[0][2]) * CAMERA_FRUSTUM_MM / STATION_AXIS_MM,
                ]]
            )
    if camera_segments:
        layers.append(("tracker_cameras", _make_lines(o3d, camera_segments, COLOR_TRACKER), "unlitLine"))
        counts["tracker_cameras"] = len(scene_dataset.get("cameras") or [])

    # Ball-cage markers, split into visible / invisible.
    markers = scene_dataset.get("markers") or {}
    marker_positions = markers.get("positions") or []
    if marker_positions:
        visible_ids = set((marker_visibility or {}).get("visible_ids") or [])
        visible_positions: List[List[float]] = []
        invisible_positions: List[List[float]] = []
        for index, position in enumerate(marker_positions):
            marker_id = (
                str(markers.get("ids", [])[index])
                if index < len(markers.get("ids", []))
                else f"marker[{index}]"
            )
            if not marker_visibility or marker_id in visible_ids:
                visible_positions.append(list(position))
            else:
                invisible_positions.append(list(position))
        if visible_positions:
            layers.append(
                (
                    "markers_visible",
                    _make_point_cloud(
                        o3d,
                        visible_positions,
                        [list(COLOR_MARKER_VISIBLE)] * len(visible_positions),
                    ),
                    "defaultUnlit",
                )
            )
        if invisible_positions:
            layers.append(
                (
                    "markers_invisible",
                    _make_point_cloud(
                        o3d,
                        invisible_positions,
                        [list(COLOR_MARKER_INVISIBLE)] * len(invisible_positions),
                    ),
                    "defaultUnlit",
                )
            )
        counts["markers_visible"] = len(visible_positions)
        counts["markers_invisible"] = len(invisible_positions)

    # Coverage heat-map. The samples sit exactly on the workpiece surface, so
    # they are nudged along their normal by a fraction of a millimetre: without
    # the offset the depth buffer resolves the triangle and the point in the same
    # pixel and the heat-map disappears into the mesh.
    points: List[List[float]] = []
    for target in scene_dataset.get("targets") or []:
        target_positions = target.get("positions") or []
        target_normals = target.get("normals") or []
        for index, position in enumerate(target_positions):
            normal = (
                target_normals[index]
                if index < len(target_normals)
                else [0.0, 0.0, 1.0]
            )
            points.append(
                [
                    float(position[axis]) + HEATMAP_NORMAL_OFFSET_MM * float(normal[axis])
                    for axis in range(3)
                ]
            )
    qualities = list(coverage_payload.get("per_point_best_quality") or [])
    covered_flags = list(coverage_payload.get("per_point_covered") or [])
    if len(covered_flags) != len(points):
        # A mask of the wrong length would silently paint the wrong samples, so
        # it is dropped rather than misaligned (the quality vector is still a
        # valid colour source on its own).
        covered_flags = []
    if points:
        maximum = max((float(value) for value in qualities), default=0.0)
        colors: List[List[float]] = []
        uncovered = 0
        for index in range(len(points)):
            quality = float(qualities[index]) if index < len(qualities) else 0.0
            covered = bool(covered_flags[index]) if covered_flags else quality > 0.0
            if not covered:
                uncovered += 1
            colors.append(_heatmap_color(quality, maximum, covered))
        layers.append(
            ("coverage_heatmap", _make_point_cloud(o3d, points, colors), "defaultUnlit")
        )
        counts["heatmap_points"] = len(points)
        counts["heatmap_uncovered_points"] = uncovered

    # Trajectory polyline, one LineSet for free segments and one for blocked.
    waypoints = trajectory_payload.get("waypoints") or []
    segments = trajectory_payload.get("segments") or []
    free_segments: List[List[List[float]]] = []
    blocked_segments: List[List[List[float]]] = []
    for segment in segments:
        start_index = int(segment.get("start_waypoint", 0))
        end_index = int(segment.get("end_waypoint", 0))
        if not (0 <= start_index < len(waypoints) and 0 <= end_index < len(waypoints)):
            continue
        start = _pose_position(waypoints[start_index])
        end = _pose_position(waypoints[end_index])
        if start is None or end is None:
            continue
        # A pure turntable-rotation segment holds the arm still: both end
        # points coincide, so it has no polyline to draw (and a zero-extent
        # line would just vanish into Filament's empty-AABB guard).
        if sum((a - b) ** 2 for a, b in zip(start, end)) <= 1e-12:
            continue
        if segment.get("collision_free", True):
            free_segments.append([start, end])
        else:
            blocked_segments.append([start, end])
    if free_segments:
        layers.append(("path", _make_lines(o3d, free_segments, COLOR_PATH), "unlitLine"))
        counts["path_segments"] = len(free_segments)
    if blocked_segments:
        layers.append(
            ("path_collision", _make_lines(o3d, blocked_segments, COLOR_COLLISION), "unlitLine")
        )
        counts["collision_segments"] = len(blocked_segments)

    # Measurement station frames.
    station_axes: Dict[int, List[List[List[float]]]] = {0: [], 1: [], 2: []}
    for waypoint in waypoints:
        if not waypoint.get("is_measurement", True):
            continue
        pose = waypoint.get("sensor_pose") or {}
        position = pose.get("position_mm")
        orientation = pose.get("orientation") or {}
        if position is None:
            continue
        quaternion = [
            orientation.get("qw", 1.0),
            orientation.get("qx", 0.0),
            orientation.get("qy", 0.0),
            orientation.get("qz", 0.0),
        ]
        for axis_index, axis in enumerate(_station_frame(position, quaternion)):
            station_axes[axis_index].append(axis)
    station_colors = (COLOR_STATION_X, COLOR_STATION_Y, COLOR_STATION_Z)
    for axis_index, axis_segments in station_axes.items():
        if axis_segments:
            layers.append(
                (
                    f"stations_axis_{axis_index}",
                    _make_lines(o3d, axis_segments, station_colors[axis_index]),
                    "unlitLine",
                )
            )
    if station_axes[0]:
        counts["measurement_stations"] = len(station_axes[0])

    return layers, counts


# Filament's first offscreen read-back can be an all-black (or partially torn)
# buffer even though the scene is complete; the Studio already retries the same
# renderer in that case.  Reuse the same thresholds here and keep the attempt
# count small so a genuinely broken driver still degrades in bounded time.
OFFSCREEN_RENDER_ATTEMPTS = 3
OFFSCREEN_BLANK_MEAN_THRESHOLD = 1.5
OFFSCREEN_MAX_UNLIT_FRACTION = 0.01


def _frame_problem(image: Any) -> str:
    """Classifies a damaged offscreen read-back (empty string means usable).

    Mirrors ``sim.studio_gui``'s ``_blank_frame`` / ``_frame_problem`` checks:
    an all-black frame has a near-zero RGB mean, and a partially torn frame has
    more than 1% of pixels with all channels below 3.  A valid render uses the
    white background so its mean is far above the threshold.
    """
    import numpy as np

    try:
        array = np.asarray(image)
    except Exception:
        return "unreadable"
    if array.ndim < 3 or array.size == 0:
        return "blank"
    rgb = array[:, :, :3]
    if rgb.size == 0:
        return "blank"
    if float(np.mean(rgb)) < OFFSCREEN_BLANK_MEAN_THRESHOLD:
        return "blank"
    unlit = float(np.mean(np.max(rgb, axis=2) < 3))
    if unlit > OFFSCREEN_MAX_UNLIT_FRACTION:
        return f"torn ({unlit:.0%} unlit)"
    return ""


def _pose_position(waypoint: Mapping[str, Any]) -> Optional[List[float]]:
    """Extracts the translation of a serialised waypoint pose.

    Returns ``None`` when the waypoint carries no pose yet: legacy axis-only
    plans (no URDF chain, no measurement stations with a tool pose) serialise
    ``sensor_pose: null``.  Inventing ``[0, 0, 0]`` for those turned the
    trajectory polyline into zero-extent segments at the origin, which the
    Filament scene rejects ("AABB can't be empty").
    """
    pose = waypoint.get("sensor_pose") or {}
    position = pose.get("position_mm")
    if not position or len(position) < 3:
        return None
    return [float(value) for value in position]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def render(
    out_png: str | os.PathLike[str],
    *,
    scene_dataset: Mapping[str, Any],
    coverage_payload: Mapping[str, Any],
    trajectory_payload: Mapping[str, Any],
    marker_visibility: Optional[Mapping[str, Any]] = None,
    link_frames: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    geometry_dir: Optional[str | os.PathLike[str]] = None,
) -> VisualizationResult:
    """Renders the full scene offscreen and writes a PNG.

    Args:
        out_png: Destination image path.
        scene_dataset: ``Scenario.dataset`` mirror.
        coverage_payload: Parsed ``CoverageReport.to_json()``; supplies
            ``per_point_best_quality`` (colour) and ``per_point_covered`` (mask)
            for the heat-map — the kernel serialises both, so the renderer never
            needs a side channel.
        trajectory_payload: Parsed ``Trajectory.to_json()``.
        marker_visibility: ``{"visible_ids": [...], "invisible_ids": [...]}``.
        link_frames: ``dof + 1`` 4x4 matrices of the arm configuration to draw.
        width: Image width in pixels.
        height: Image height in pixels.
        geometry_dir: Directory for the PLY fallback (defaults to the directory
            of ``out_png``).

    Returns:
        A :class:`VisualizationResult`; ``status == "degraded"`` means no PNG was
        written and ``reason`` explains why.

    Raises:
        VisualizationUnavailable: When Open3D is not installed at all.
    """
    o3d = _import_open3d()
    layers, counts = _build_layers(
        o3d,
        scene_dataset=scene_dataset,
        coverage_payload=coverage_payload,
        trajectory_payload=trajectory_payload,
        marker_visibility=marker_visibility,
        link_frames=link_frames,
    )

    png_path = str(out_png)
    directory = os.path.dirname(os.path.abspath(png_path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    ply_dir = str(geometry_dir) if geometry_dir is not None else directory
    if ply_dir:
        os.makedirs(ply_dir, exist_ok=True)

    if not layers:
        return VisualizationResult(
            status="degraded",
            reason="nothing to draw: the scene and trajectory are both empty",
            layers=counts,
        )

    with _stdout_to_stderr():
        # Filament's Vulkan offscreen read-back can return all-black buffers
        # after a few hundred frames; the OpenGL backend is reliable on the
        # same host.  Select it before the process-wide engine is created (see
        # sim/render_backend.py).  Best-effort: no-op on other builds.
        try:
            from sim import render_backend

            render_backend.select_opengl_backend()
        except Exception:  # pragma: no cover - best-effort, direct execution
            pass
        try:
            renderer = o3d.visualization.rendering.OffscreenRenderer(
                int(width), int(height)
            )
        except Exception as exc:  # pragma: no cover - depends on GPU driver
            return _degrade_to_ply(
                o3d,
                layers,
                counts,
                ply_dir,
                reason=(
                    "OffscreenRenderer unavailable "
                    f"({type(exc).__name__}: {exc}); exported coloured PLY instead"
                ),
            )

        try:
            renderer.scene.set_background(list(COLOR_BACKGROUND))
            for name, geometry, shader in layers:
                renderer.scene.add_geometry(name, geometry, _material(o3d, shader))
            bounds = renderer.scene.bounding_box
            center = bounds.get_center()
            extent = bounds.get_extent()
            radius = max(float(extent[0]), float(extent[1]), float(extent[2])) * 0.5
            radius = max(radius, 1.0)
            fov = 60.0
            # Distance that makes the bounding sphere fit the vertical field of
            # view, with a small margin: using the sphere radius (not the box
            # diagonal) keeps the interesting region from shrinking to a few
            # pixels when the Tracker sits 1.5 m above the cell.
            distance = radius / math.sin(math.radians(fov) * 0.5) * 1.05
            direction = (0.55, -0.75, 0.55)
            norm = math.sqrt(sum(component * component for component in direction))
            eye = [
                float(center[axis]) + distance * direction[axis] / norm
                for axis in range(3)
            ]
            up = [0.0, 0.0, 1.0]
            renderer.setup_camera(fov, center, eye, up)
            image = None
            problem = "blank"
            for _attempt in range(OFFSCREEN_RENDER_ATTEMPTS):
                image = renderer.render_to_image()
                problem = _frame_problem(image)
                if not problem:
                    break
            if problem:
                raise RuntimeError(
                    "offscreen read-back stayed "
                    f"{problem} after {OFFSCREEN_RENDER_ATTEMPTS} attempts"
                )
            written = o3d.io.write_image(png_path, image, 9)
            if not written:
                raise RuntimeError(f"o3d.io.write_image returned False for {png_path}")
        except Exception as exc:  # pragma: no cover - depends on GPU driver
            try:
                renderer.scene.clear_geometry()
            except Exception:  # pragma: no cover - best effort cleanup
                pass
            return _degrade_to_ply(
                o3d,
                layers,
                counts,
                ply_dir,
                reason=(
                    "offscreen render failed "
                    f"({type(exc).__name__}: {exc}); exported coloured PLY instead"
                ),
            )
        finally:
            try:
                renderer.scene.clear_geometry()
            except Exception:  # pragma: no cover - best effort cleanup
                pass

    return VisualizationResult(
        status="rendered",
        png_path=png_path,
        width=int(width),
        height=int(height),
        layers=counts,
    )


def _degrade_to_ply(
    o3d: Any,
    layers: Sequence[Tuple[str, Any, str]],
    counts: Mapping[str, int],
    directory: str,
    *,
    reason: str,
) -> VisualizationResult:
    """Writes every layer as PLY so the geometry is still inspectable.

    Args:
        o3d: The imported Open3D module.
        layers: ``(name, geometry, shader)`` triples.
        counts: Layer statistics.
        directory: Destination directory.
        reason: Why rendering was skipped; recorded verbatim.

    Returns:
        A ``status="degraded"`` result with the written paths.
    """
    written: Dict[str, str] = {}
    if directory:
        os.makedirs(directory, exist_ok=True)
    for name, geometry, _shader in layers:
        target = os.path.join(directory, f"{name}.ply")
        try:
            if isinstance(geometry, o3d.geometry.TriangleMesh):
                o3d.io.write_triangle_mesh(target, geometry, write_vertex_colors=True)
            elif isinstance(geometry, o3d.geometry.PointCloud):
                o3d.io.write_point_cloud(target, geometry, write_ascii=False)
            else:
                # LineSet has no PLY writer; keep its vertices as a point cloud.
                cloud = o3d.geometry.PointCloud()
                cloud.points = geometry.points
                o3d.io.write_point_cloud(target, cloud, write_ascii=False)
            written[name] = target
        except Exception:  # pragma: no cover - defensive
            continue
    return VisualizationResult(
        status="degraded",
        geometry_paths=written,
        reason=reason,
        layers=dict(counts),
    )


class InteractiveViewer:
    """Drives one interactive Open3D window from :mod:`sim.interactive` state.

    The class owns the geometry-to-window mapping; all decisions (which layer
    is visible, which station is current) are made by the pure state object and
    merely mirrored here. Keeping the split lets the full control flow be
    tested without a display.

    Args:
        o3d: Imported Open3D module.
        layers: ``(name, geometry, shader)`` triples from :func:`_build_layers`.
        state: The interaction state to drive.
        station_link_frames: Per-measurement-station arm link frames (each a
            list of ``dof+1`` 4x4 matrices). When supplied, playback updates the
            arm skeleton to the current station's configuration.
        on_fidelity_change: Optional callback taking a tier name and returning a
            replacement payload mapping (``scene_dataset``, ``coverage_payload``,
            ``trajectory_payload``, ``marker_visibility``, ``link_frames``). When
            absent, a tier request is rejected instead of pretending to apply.
    """

    #: Open3D key callback fires on press (1) and repeat (2); release is ignored
    #: so one key press produces exactly one state transition.
    _PRESS_ACTIONS = (1,)

    def __init__(
        self,
        o3d: Any,
        layers: Sequence[Tuple[str, Any, str]],
        state: Any,
        *,
        station_link_frames: Optional[Sequence[Sequence[Sequence[Sequence[float]]]]] = None,
        on_fidelity_change: Any = None,
    ) -> None:
        self.o3d = o3d
        self.state = state
        self._layers = list(layers)
        self._geometry: Dict[str, Any] = {name: geometry for name, geometry, _ in layers}
        self._shaders: Dict[str, str] = {name: shader for name, _, shader in layers}
        self._station_link_frames = list(station_link_frames or [])
        self._on_fidelity_change = on_fidelity_change
        self._vis: Any = None
        self._shown: set = set()  # concrete layers currently added to the window
        self._frame_ticks = 0
        self._PLAYBACK_FRAMES_PER_STATION = 25  # ~0.4 s at 60 fps

    def snapshot(self) -> Dict[str, Any]:
        """Returns the state snapshot plus layer counts for the report."""
        payload: Dict[str, Any] = dict(self.state.to_dict())
        payload["layers_drawn"] = len(self._geometry)
        return payload

    def _add(self, vis: Any, name: str) -> None:
        geometry = self._geometry.get(name)
        if geometry is None or name in self._shown:
            return
        vis.add_geometry(geometry, False)  # keep the user's camera on toggles
        self._shown.add(name)

    def _remove(self, vis: Any, name: str) -> None:
        geometry = self._geometry.get(name)
        if geometry is None or name not in self._shown:
            return
        try:
            vis.remove_geometry(geometry, False)
        except Exception:  # pragma: no cover - geometry not in scene
            pass
        self._shown.discard(name)

    def sync_visibility(self, vis: Any) -> None:
        """Adds/removes *only changed* geometry to match the logical state.

        Re-adding an already shown geometry on every key press both resets its
        scene slot and wastes a GPU upload, so the set of shown names is tracked
        explicitly and the diff is applied.
        """
        wanted = set(_interactive.ordered_visible(list(self._geometry), self.state))
        for name in sorted(wanted - self._shown):
            self._add(vis, name)
        for name in sorted(self._shown - wanted):
            self._remove(vis, name)

    def _set_arm_configuration(self, station_index: int) -> None:
        """Rebuilds the arm skeleton geometry for the selected station."""
        if station_index < 0 or station_index >= len(self._station_link_frames):
            return
        geometry = self._geometry.get("arm_skeleton")
        frames = self._station_link_frames[station_index]
        if geometry is None or not frames:
            return
        segments: List[List[List[float]]] = []
        for index in range(len(frames) - 1):
            start = [float(frames[index][row][3]) for row in range(3)]
            end = [float(frames[index + 1][row][3]) for row in range(3)]
            segments.append([start, end])
        if not segments:
            return
        geometry.points = self.o3d.utility.Vector3dVector(
            [[float(value) for value in point] for segment in segments for point in segment]
        )
        geometry.lines = self.o3d.utility.Vector2iVector(
            [[2 * index, 2 * index + 1] for index in range(len(segments))]
        )

    def on_key(self, vis: Any, key: int, action: int, _mods: int = 0) -> bool:
        """GLFW key callback: maps the key to a state action and mirrors it.

        Returns:
            ``True`` when Open3D should redraw (a state change happened).
        """
        if int(action) not in self._PRESS_ACTIONS:
            return False
        mapped = _interactive.action_for_key(int(key))
        if mapped is None:
            return False
        kind, argument = mapped
        if kind == "fidelity":
            self._request_fidelity(argument)
        elif kind == "view" and argument == "reset":
            vis.reset_view_point(True)
            self.state.last_action = "view:reset"
        elif kind == "view" and argument == "help":
            self.state.last_action = "view:help"
            for line in INTERACTIVE_HELP:
                print(line, file=sys.stderr)
        else:
            _interactive.apply_action(self.state, mapped)

        if kind == "station" and self.state.station_index >= 0:
            self._set_arm_configuration(self.state.station_index)
        self.sync_visibility(vis)
        return True

    def _request_fidelity(self, level: str) -> None:
        """Requests a fidelity change without claiming it has been applied."""
        if not self.state.request_fidelity(level):  # pragma: no cover - bound keys are valid
            return
        replacement = None
        if self._on_fidelity_change is not None:
            try:
                replacement = self._on_fidelity_change(level)
            except Exception:  # pragma: no cover - replan may fail on bad config
                replacement = None
        if replacement is None:
            self.state.reject_fidelity()
            self.state.last_action = f"fidelity:rejected:{level}"
            return
        self._rebuild_from_payload(replacement)
        self.state.confirm_fidelity()
        self.state.last_action = f"fidelity:applied:{level}"

    def _rebuild_from_payload(self, payload: Mapping[str, Any]) -> None:
        """Replaces the displayed layers from a replan payload."""
        layers, _counts = _build_layers(
            self.o3d,
            scene_dataset=payload.get("scene_dataset", {}),
            coverage_payload=payload.get("coverage_payload", {}),
            trajectory_payload=payload.get("trajectory_payload", {}),
            marker_visibility=payload.get("marker_visibility"),
            link_frames=payload.get("link_frames"),
        )
        # Remove using the OLD geometry references before swapping the map;
        # otherwise _remove would look up the new objects and miss the scene slots.
        if self._vis is not None:
            for name in sorted(self._shown):
                old = self._geometry.get(name)
                if old is not None:
                    try:
                        self._vis.remove_geometry(old, False)
                    except Exception:  # pragma: no cover - stale slot
                        pass
        self._shown.clear()
        self._layers = list(layers)
        self._geometry = {name: geometry for name, geometry, _ in layers}
        self._shaders = {name: shader for name, _, shader in layers}
        self._station_link_frames = list(payload.get("station_link_frames") or [])
        tier = payload.get("fidelity_level")
        if tier in _interactive.FIDELITY_LEVELS:
            self.state.set_fidelity_display(tier)
        stations = _interactive.station_indices(payload.get("trajectory_payload") or {})
        self.state.set_station_count(len(stations))
        if self._vis is not None:
            self.sync_visibility(self._vis)

    def on_animation(self, vis: Any) -> bool:
        """Advances station playback at a fixed frame cadence."""
        if not self.state.playing:
            return False
        self._frame_ticks += 1
        if self._frame_ticks < self._PLAYBACK_FRAMES_PER_STATION:
            return False
        self._frame_ticks = 0
        self.state.next_station()
        if self.state.station_index >= 0:
            self._set_arm_configuration(self.state.station_index)
        return True

    def install(self, vis: Any) -> None:
        """Registers all key/animation callbacks on a real window."""
        self._vis = vis
        for key in _interactive.KEY_ACTIONS:
            vis.register_key_action_callback(int(key), self.on_key)
        vis.register_animation_callback(self.on_animation)


def render_interactive(
    *,
    scene_dataset: Mapping[str, Any],
    coverage_payload: Mapping[str, Any],
    trajectory_payload: Mapping[str, Any],
    marker_visibility: Optional[Mapping[str, Any]] = None,
    link_frames: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    window_name: str = "InspectStudio",
    station_link_frames: Optional[Sequence[Sequence[Sequence[Sequence[float]]]]] = None,
    on_fidelity_change: Any = None,
    fidelity_level: str = "mid",
) -> VisualizationResult:
    """Opens an interactive window; requires a display.

    Interactive viewing is never the default: CI machines have no display and a
    blocked window would hang the run. Callers that request it explicitly get a
    degraded result (with the reason) when the window cannot be created.

    Args:
        scene_dataset: ``Scenario.dataset`` mirror.
        coverage_payload: Parsed coverage report.
        trajectory_payload: Parsed trajectory.
        marker_visibility: Marker visibility split.
        link_frames: Arm configuration to draw.
        window_name: Window title.
        station_link_frames: Per-station arm link frames for playback.
        on_fidelity_change: Optional replan callback for tier switching.
        fidelity_level: Tier the displayed data was planned with.

    Returns:
        ``status="rendered"`` when the window opened and was closed by the user,
        else ``status="degraded"`` with the reason. The result carries an extra
        ``interaction`` key with the final state snapshot when a window opened.
    """
    o3d = _import_open3d()
    layers, counts = _build_layers(
        o3d,
        scene_dataset=scene_dataset,
        coverage_payload=coverage_payload,
        trajectory_payload=trajectory_payload,
        marker_visibility=marker_visibility,
        link_frames=link_frames,
    )
    stations = _interactive.station_indices(trajectory_payload)
    state = _interactive.InteractiveState(
        station_count=len(stations),
        fidelity_level=str(fidelity_level),
    )
    viewer = InteractiveViewer(
        o3d,
        layers,
        state,
        station_link_frames=station_link_frames,
        on_fidelity_change=on_fidelity_change,
    )
    try:
        vis = o3d.visualization.VisualizerWithKeyCallback()
        created = vis.create_window(
            window_name=window_name,
            width=DEFAULT_WIDTH,
            height=DEFAULT_HEIGHT,
        )
        if not created:
            return VisualizationResult(
                status="degraded",
                reason="visualizer could not create a window (no display/GPU?)",
                layers=dict(counts),
            )
        viewer.install(vis)
        viewer.sync_visibility(vis)
        # Fit the initial scene once; later toggles keep the camera via
        # add_geometry(..., False).
        vis.reset_view_point(True)
        with _stdout_to_stderr():
            vis.run()
            vis.destroy_window()
    except Exception as exc:  # pragma: no cover - depends on display
        return VisualizationResult(
            status="degraded",
            reason=f"interactive window unavailable ({type(exc).__name__}: {exc}); "
            "re-run with --headless to export a PNG instead",
            layers=dict(counts),
        )
    return VisualizationResult(
        status="rendered", layers=dict(counts), interaction=viewer.snapshot()
    )
