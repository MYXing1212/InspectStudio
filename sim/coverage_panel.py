"""Coverage-area overview panel for the Studio viewport.

The panel renders the workpiece CAD surface and paints which part of it has
already been measured by the planned trajectory:

* cumulative mode -- every waypoint from the first one up to the *current*
  trajectory point is shown in the history colour, while the current point
  gets its own highlight colour;
* history mode -- the operator picks one earlier waypoint and only that
  point's measured area is highlighted.

Geometry rendering uses Open3D's Embree raycasting scene (one ray per pixel,
a few milliseconds for a 5 k-triangle part) so the panel is independent of
the main Filament renderer and can be refreshed on every orbit/zoom step.
The image is composed with Pillow, including a bottom-left ViewCube whose
cells can be hit-tested by the workspace.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "COVERAGE_PANEL_W",
    "COVERAGE_PANEL_H",
    "COVERAGE_PANEL_MIN_H",
    "COVERAGE_PANEL_GAP",
    "COVERAGE_TEX_W",
    "COVERAGE_TEX_H",
    "COVERAGE_PANEL_CHROME_H",
    "COLOR_BASE",
    "COLOR_HISTORY",
    "COLOR_CURRENT",
    "CoveragePanelModel",
    "viewcube_zones",
    "viewcube_hit",
]

#: Panel geometry in DPG points.  The panel is anchored directly above the
#: floating teach pendant and shares its width so the right edge stays flush.
COVERAGE_PANEL_W = 380
COVERAGE_PANEL_GAP = 10
COVERAGE_PANEL_MIN_H = 140
COVERAGE_TEX_W = 364
COVERAGE_TEX_H = 218
#: Header row + window padding + item spacing inside the card.  The status
#: caption is painted inside the picture (top-right), so the card spends its
#: height on the CAD view instead of a second DPG text row.
COVERAGE_PANEL_CHROME_H = 60
COVERAGE_PANEL_H = COVERAGE_TEX_H + COVERAGE_PANEL_CHROME_H

#: Render palette (linear RGB, multiplied by simple Lambert shading).
COLOR_BASE: Tuple[float, float, float] = (0.50, 0.55, 0.62)
COLOR_HISTORY: Tuple[float, float, float] = (0.05, 0.72, 0.90)
COLOR_CURRENT: Tuple[float, float, float] = (1.00, 0.48, 0.06)
COLOR_BG: Tuple[int, int, int] = (15, 20, 27)
COLOR_TEXT: Tuple[int, int, int] = (226, 232, 240)
COLOR_TEXT_DIM: Tuple[int, int, int] = (150, 163, 180)

#: Vertical field of view of the overview camera (degrees).
CAMERA_FOV_DEG = 36.0
#: Default isometric-like view; a flat panel (the car door) is still readable
#: from above while the depth of stamped features shows up.
HOME_YAW = -0.85
HOME_PITCH = 0.86
#: ViewCube geometry inside the panel image (pixels).
CUBE_SIZE = 66
CUBE_MARGIN = 8

#: Face id -> (glyph, preset) -- same convention as the main viewport cube.
_CUBE_FACES: Tuple[Tuple[str, str, str], ...] = (
    ("top", "顶", "top"),
    ("left", "左", "left"),
    ("front", "前", "front"),
    ("right", "右", "right"),
    ("bottom", "底", "bottom"),
)
_CUBE_PRESETS: Dict[str, Tuple[float, float]] = {
    "top": (-math.pi / 2.0, 1.16),
    "bottom": (-math.pi / 2.0, -1.16),
    "front": (-math.pi / 2.0, 0.12),
    "back": (math.pi / 2.0, 0.12),
    "left": (math.pi, 0.12),
    "right": (0.0, 0.12),
}
#: Camera direction of each cube preset, used to light the active face.
_CUBE_DIRECTIONS: Dict[str, Tuple[float, float, float]] = {
    "top": (0.0, 0.0, 1.0),
    "bottom": (0.0, 0.0, -1.0),
    "front": (0.0, -1.0, 0.0),
    "left": (-1.0, 0.0, 0.0),
    "right": (1.0, 0.0, 0.0),
}

Rect = Tuple[int, int, int, int]


def _unit(vector: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if not math.isfinite(length) or length < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return np.asarray(vector, dtype=float) / length


def _view_direction(yaw: float, pitch: float) -> np.ndarray:
    """Unit vector from the orbit target towards the camera eye."""
    return _unit(
        np.array(
            [
                math.cos(pitch) * math.cos(yaw),
                math.cos(pitch) * math.sin(yaw),
                math.sin(pitch),
            ],
            dtype=float,
        )
    )


def _camera_basis(
    yaw: float, pitch: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(forward, right, up)`` in world space for the orbit camera."""
    direction = _view_direction(yaw, pitch)
    forward = -direction
    world_up = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(forward, world_up))) > 0.98:
        world_up = np.array([0.0, 1.0, 0.0], dtype=float)
    right = _unit(np.cross(forward, world_up))
    up = _unit(np.cross(right, forward))
    return forward, right, up


def viewcube_zones(
    width: int,
    height: int,
    size: int = CUBE_SIZE,
    margin: int = CUBE_MARGIN,
) -> Dict[str, Rect]:
    """Hit boxes of the bottom-left ViewCube inside the panel image."""
    width, height = max(1, int(width)), max(1, int(height))
    side = max(24, min(int(size), width, height))
    cell = side // 3
    left = max(0, int(margin))
    top = max(0, height - side - int(margin))
    zones: Dict[str, Rect] = {}
    for face, _glyph, _preset in _CUBE_FACES:
        if face == "top":
            column, row = 1, 0
        elif face == "bottom":
            column, row = 1, 2
        elif face == "left":
            column, row = 0, 1
        elif face == "right":
            column, row = 2, 1
        else:
            column, row = 1, 1
        zones[face] = (left + column * cell, top + row * cell, cell, cell)
    return zones


def viewcube_hit(
    x: float,
    y: float,
    width: int,
    height: int,
    size: int = CUBE_SIZE,
    margin: int = CUBE_MARGIN,
) -> Optional[str]:
    """Preset name under an image pixel, or ``None``."""
    px, py = float(x), float(y)
    for face, _glyph, preset in _CUBE_FACES:
        zx, zy, zw, zh = viewcube_zones(width, height, size, margin)[face]
        if zx <= px < zx + zw and zy <= py < zy + zh:
            return preset
    return None


def _face_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    if len(triangles) == 0:
        return np.zeros((0, 3), dtype=float)
    p0 = vertices[triangles[:, 0]]
    p1 = vertices[triangles[:, 1]]
    p2 = vertices[triangles[:, 2]]
    normals = np.cross(p1 - p0, p2 - p0)
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-12
    normals[valid] /= lengths[valid, None]
    normals[~valid] = (0.0, 0.0, 1.0)
    return normals


def _face_areas(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    if len(triangles) == 0:
        return np.zeros(0, dtype=float)
    p0 = vertices[triangles[:, 0]]
    p1 = vertices[triangles[:, 1]]
    p2 = vertices[triangles[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)


def placeholder_image(width: int, height: int) -> np.ndarray:
    """Dark placeholder used before any CAD mesh reaches the panel."""
    image = np.empty((max(1, int(height)), max(1, int(width)), 3), dtype=np.uint8)
    image[:, :] = np.asarray(COLOR_BG, dtype=np.uint8)
    return image


@dataclass
class _MeshScene:
    vertices: np.ndarray
    triangles: np.ndarray
    normals: np.ndarray
    areas: np.ndarray
    scene: Any = None


class CoveragePanelModel:
    """State and renderer behind the coverage-area overview panel.

    The model owns no DearPyGui widgets and no kernel sensor.  Coverage masks
    are supplied by the workspace (which evaluates the kernel sensor for one
    waypoint at a time), keeping this module deterministic and head-less
    testable.
    """

    def __init__(self) -> None:
        self._mesh: Optional[_MeshScene] = None
        self._geometry_key: Optional[Tuple[Any, ...]] = None
        self._waypoints: List[np.ndarray] = []
        self._waypoint_key: Optional[Tuple[Any, ...]] = None
        #: waypoint index -> per-vertex coverage (bool, length == vertices)
        self._coverage: Dict[int, np.ndarray] = {}
        self._face_masks: Dict[int, np.ndarray] = {}
        self._coverage_version = 0
        #: Cached per-vertex highlight colours for pixel-interpolated shading.
        self._vertex_style_key: Optional[Tuple[Any, ...]] = None
        self._vertex_style: Optional[Tuple[np.ndarray, np.ndarray]] = None
        # --- orbit camera -------------------------------------------------
        self._center = np.zeros(3, dtype=float)
        self._radius = 500.0
        self._home_distance = 1800.0
        self.yaw = HOME_YAW
        self.pitch = HOME_PITCH
        self.distance = self._home_distance
        self.target = self._center.copy()
        self.dirty = True

    # -- geometry / waypoints -----------------------------------------
    @property
    def has_geometry(self) -> bool:
        return self._mesh is not None and len(self._mesh.triangles) > 0

    @property
    def vertex_count(self) -> int:
        return 0 if self._mesh is None else int(len(self._mesh.vertices))

    @property
    def triangle_count(self) -> int:
        return 0 if self._mesh is None else int(len(self._mesh.triangles))

    @property
    def waypoint_count(self) -> int:
        return len(self._waypoints)

    @property
    def waypoints(self) -> List[np.ndarray]:
        return self._waypoints

    @property
    def coverage_version(self) -> int:
        return int(self._coverage_version)

    def set_geometry(
        self, vertices: Any, triangles: Any, *, o3d: Any = None
    ) -> bool:
        """Installs the CAD mesh; returns True when the geometry changed."""
        verts = np.asarray(vertices, dtype=float).reshape(-1, 3)
        tris = np.asarray(triangles, dtype=int).reshape(-1, 3)
        if len(verts) and len(tris):
            valid = (tris >= 0).all(axis=1) & (tris < len(verts)).all(axis=1)
            tris = tris[valid]
        key = (
            len(verts),
            len(tris),
            hash(verts.tobytes()),
            hash(tris.tobytes()),
        )
        if key == self._geometry_key and self._mesh is not None:
            return False
        if len(verts) == 0 or len(tris) == 0:
            self._mesh = None
            self._geometry_key = key
            self._coverage.clear()
            self._face_masks.clear()
            self._coverage_version += 1
            self.dirty = True
            return True
        normals = _face_normals(verts, tris)
        areas = _face_areas(verts, tris)
        self._mesh = _MeshScene(verts, tris, normals, areas)
        self._geometry_key = key
        self._coverage.clear()
        self._face_masks.clear()
        self._coverage_version += 1
        low, high = verts.min(axis=0), verts.max(axis=0)
        self._center = 0.5 * (low + high)
        self._radius = max(
            1.0,
            float(np.linalg.norm(verts - self._center, axis=1).max()),
        )
        half_fov = math.radians(CAMERA_FOV_DEG) * 0.5
        self._home_distance = max(
            60.0, self._radius / max(1e-6, math.tan(half_fov)) * 1.12
        )
        self.fit_view()
        self.dirty = True
        return True

    def set_waypoints(self, matrices: Sequence[Any]) -> bool:
        """Installs one 4x4 sensor matrix per trajectory point."""
        parsed: List[np.ndarray] = []
        for raw in matrices or ():
            try:
                matrix = np.asarray(raw, dtype=float).reshape(4, 4)
            except (TypeError, ValueError):
                continue
            if np.all(np.isfinite(matrix)):
                parsed.append(matrix)
        key = tuple(
            tuple(round(float(value), 4) for value in matrix.reshape(-1))
            for matrix in parsed
        )
        if key == self._waypoint_key:
            return False
        self._waypoints = parsed
        self._waypoint_key = key
        self._coverage.clear()
        self._face_masks.clear()
        self._coverage_version += 1
        self.dirty = True
        return True

    def clear_coverage(self) -> None:
        self._coverage.clear()
        self._face_masks.clear()
        self._coverage_version += 1
        self.dirty = True

    # -- coverage cache ------------------------------------------------
    def has_coverage(self, index: int) -> bool:
        return int(index) in self._coverage

    def set_coverage(self, index: int, coverage: Any) -> bool:
        """Stores one waypoint's per-vertex verdict and builds its face mask."""
        mesh = self._mesh
        if mesh is None:
            return False
        values = np.asarray(coverage, dtype=float).reshape(-1)
        if len(values) != len(mesh.vertices):
            return False
        mask = values > 0.0
        self._coverage[int(index)] = mask
        face_mask = np.zeros(len(mesh.triangles), dtype=bool)
        if len(mesh.triangles):
            face_values = mask[mesh.triangles].mean(axis=1)
            face_mask = face_values >= 0.5
        self._face_masks[int(index)] = face_mask
        self._coverage_version += 1
        self.dirty = True
        return True

    def face_mask(self, index: int) -> Optional[np.ndarray]:
        return self._face_masks.get(int(index))

    def _vertex_highlight_style(
        self,
        mode: str,
        current_index: int,
        history_index: int,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Per-vertex ``(colours, hot_weight)`` for barycentric pixel shading.

        The card used to colour whole triangles from a majority face state,
        which is why a stretched STL facet showed up as a hard coloured
        block.  Interpolating per-vertex highlight weights across each hit
        triangle keeps the boundary smooth and matches how the main 3D view
        blends its vertex colours.  ``hot_weight`` (0 base .. 1 highlight)
        drives the gentler highlight lighting factor.
        """
        mesh = self._mesh
        if mesh is None:
            return None
        count = len(mesh.vertices)
        key = (
            str(mode),
            int(current_index),
            int(history_index),
            int(self._coverage_version),
            id(mesh),
        )
        if key == self._vertex_style_key and self._vertex_style is not None:
            return self._vertex_style
        played = np.zeros(count, dtype=bool)
        active = np.zeros(count, dtype=bool)
        if mode == "history":
            mask = self._coverage.get(int(history_index))
            if mask is not None and len(mask) == count:
                played = mask
        else:
            current = int(current_index)
            for index in range(0, current):
                mask = self._coverage.get(index)
                if mask is not None and len(mask) == count:
                    played |= mask
            mask = self._coverage.get(current)
            if mask is not None and len(mask) == count:
                active = mask
        colors = np.empty((count, 3), dtype=np.float32)
        colors[:] = np.asarray(COLOR_BASE, dtype=np.float32)
        colors[played] = np.asarray(COLOR_HISTORY, dtype=np.float32)
        colors[active] = np.asarray(COLOR_CURRENT, dtype=np.float32)
        hot = np.zeros(count, dtype=np.float32)
        hot[played | active] = 1.0
        self._vertex_style_key = key
        self._vertex_style = (colors, hot)
        return self._vertex_style

    def replay_masks(
        self, current_index: int
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Per-vertex (played, current) masks for the 3D replay highlight.

        ``played`` unions every trajectory point before ``current_index``;
        ``current`` is the active point's mask.  Returns ``None`` before any
        waypoint coverage was evaluated or when the mesh is not installed, so
        the caller can keep the live scan overlay instead of greying the part.
        """
        mesh = self._mesh
        if mesh is None or len(mesh.vertices) == 0 or not self._coverage:
            return None
        vertex_count = len(mesh.vertices)
        current = max(0, int(current_index))
        played = np.zeros(vertex_count, dtype=bool)
        for index in range(0, current):
            mask = self._coverage.get(index)
            if mask is not None and len(mask) == vertex_count:
                played |= mask
        active = self._coverage.get(current)
        if active is None or len(active) != vertex_count:
            active = np.zeros(vertex_count, dtype=bool)
        return played, np.asarray(active, dtype=bool)

    def union_ratio(self, indices: Sequence[int]) -> float:
        mesh = self._mesh
        if mesh is None or len(mesh.triangles) == 0:
            return 0.0
        total = float(mesh.areas.sum())
        if total <= 1e-12:
            return 0.0
        union = np.zeros(len(mesh.triangles), dtype=bool)
        for index in indices:
            mask = self._face_masks.get(int(index))
            if mask is not None and len(mask) == len(union):
                union |= mask
        return float(mesh.areas[union].sum() / total)

    def pending_indices(
        self, indices: Sequence[int]
    ) -> List[int]:
        return [int(index) for index in indices if int(index) not in self._coverage]

    # -- camera controls ----------------------------------------------
    def fit_view(self) -> None:
        self.yaw = HOME_YAW
        self.pitch = HOME_PITCH
        self.distance = float(self._home_distance)
        self.target = self._center.copy()
        self.dirty = True

    def preset(self, name: str) -> bool:
        preset = _CUBE_PRESETS.get(str(name))
        if preset is None:
            return False
        self.yaw, self.pitch = preset
        self.dirty = True
        return True

    def orbit(self, dx: float, dy: float) -> None:
        self.yaw -= float(dx) * 0.008
        self.pitch = max(-1.45, min(1.45, self.pitch + float(dy) * 0.008))
        self.dirty = True

    def pan(self, dx: float, dy: float, width: int, height: int) -> None:
        forward, right, up = _camera_basis(self.yaw, self.pitch)
        del forward
        world_per_px = (
            2.0
            * float(self.distance)
            * math.tan(math.radians(CAMERA_FOV_DEG) * 0.5)
            / max(1.0, float(height))
        )
        step = (-float(dx) * right + float(dy) * up) * world_per_px
        target = self.target + step
        offset = target - self._center
        span = float(np.linalg.norm(offset))
        limit = max(1.0, self._radius * 1.6)
        if span > limit:
            target = self._center + offset * (limit / span)
        self.target = target
        self.dirty = True

    def zoom(self, steps: float) -> None:
        factor = math.exp(-float(steps) * 0.14)
        minimum = max(20.0, self._radius * 0.28)
        maximum = max(minimum * 4.0, self._radius * 12.0)
        self.distance = max(minimum, min(maximum, self.distance * factor))
        self.dirty = True

    def zoom_direction(self, direction: int) -> None:
        self.zoom(float(direction) * 2.2)

    # -- rendering -----------------------------------------------------
    def _ensure_scene(self, o3d: Any = None) -> Any:
        mesh = self._mesh
        if mesh is None:
            return None
        if mesh.scene is not None:
            return mesh.scene
        if o3d is None:
            try:
                import open3d as o3d  # type: ignore
            except Exception:  # pragma: no cover - install dependent
                return None
        try:
            tensor_mesh = o3d.t.geometry.TriangleMesh(
                o3d.core.Tensor(np.ascontiguousarray(mesh.vertices, dtype=np.float32)),
                o3d.core.Tensor(np.ascontiguousarray(mesh.triangles, dtype=np.int32)),
            )
            scene = o3d.t.geometry.RaycastingScene()
            scene.add_triangles(tensor_mesh)
            mesh.scene = scene
        except Exception:  # pragma: no cover - Open3D build dependent
            mesh.scene = None
        return mesh.scene

    def _face_states(
        self,
        mode: str,
        current_index: int,
        history_index: int,
    ) -> np.ndarray:
        mesh = self._mesh
        if mesh is None:
            return np.zeros(0, dtype=np.int8)
        states = np.zeros(len(mesh.triangles), dtype=np.int8)
        if mode == "history":
            mask = self._face_masks.get(int(history_index))
            if mask is not None:
                states[mask] = 1
            return states
        current = int(current_index)
        if current > 0:
            for index in range(0, current):
                mask = self._face_masks.get(index)
                if mask is not None:
                    states[mask] = 1
        current_mask = self._face_masks.get(current)
        if current_mask is not None:
            states[current_mask] = 2
        return states

    def render(
        self,
        width: int = COVERAGE_TEX_W,
        height: int = COVERAGE_TEX_H,
        *,
        mode: str = "cumulative",
        current_index: int = 0,
        history_index: int = 0,
        font: Any = None,
        small_font: Any = None,
        status_text: str = "",
        o3d: Any = None,
    ) -> np.ndarray:
        """Renders the CAD model, coverage highlights, legend and ViewCube."""
        width = max(32, int(width))
        height = max(32, int(height))
        mesh = self._mesh
        if mesh is None:
            return self._compose_placeholder(width, height, font)

        forward, right, up = _camera_basis(self.yaw, self.pitch)
        eye = self.target + float(self.distance) * _view_direction(self.yaw, self.pitch)
        rgb = self._raycast_image(
            mesh, width, height, eye, forward, right, up,
            mode=mode, current_index=current_index, history_index=history_index,
            o3d=o3d,
        )
        return self._compose_overlays(
            rgb,
            mode=mode,
            current_index=current_index,
            history_index=history_index,
            font=font,
            small_font=small_font,
            status_text=status_text,
        )

    def _raycast_image(
        self,
        mesh: _MeshScene,
        width: int,
        height: int,
        eye: np.ndarray,
        forward: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        *,
        mode: str,
        current_index: int,
        history_index: int,
        o3d: Any = None,
    ) -> np.ndarray:
        background = np.asarray(COLOR_BG, dtype=np.uint8)
        image = np.empty((height, width, 3), dtype=np.uint8)
        image[:, :] = background
        scene = self._ensure_scene(o3d)
        if scene is None:
            return image
        if o3d is None:
            try:
                import open3d as o3d  # type: ignore
            except Exception:  # pragma: no cover - install dependent
                return image

        aspect = float(width) / float(max(1, height))
        tan_half = math.tan(math.radians(CAMERA_FOV_DEG) * 0.5)
        xs = (np.arange(width, dtype=np.float32) + 0.5) / float(width) * 2.0 - 1.0
        ys = 1.0 - (np.arange(height, dtype=np.float32) + 0.5) / float(height) * 2.0
        # Build rays row-major (height, width): d = f + r*x + u*y.
        dirs = (
            forward.astype(np.float32)[None, None, :]
            + right.astype(np.float32)[None, None, :]
            * (xs[None, :, None] * np.float32(tan_half * aspect))
            + up.astype(np.float32)[None, None, :]
            * (ys[:, None, None] * np.float32(tan_half))
        )
        lengths = np.linalg.norm(dirs, axis=2, keepdims=True)
        dirs = dirs / np.maximum(lengths, np.float32(1e-9))
        rays = np.empty((height * width, 6), dtype=np.float32)
        rays[:, :3] = eye.astype(np.float32)
        rays[:, 3:] = dirs.reshape(-1, 3)
        try:
            answer = scene.cast_rays(o3d.core.Tensor(rays))
            primitive_ids = answer["primitive_ids"].numpy().astype(np.int64).reshape(-1)
            t_hit = answer["t_hit"].numpy().astype(np.float32).reshape(-1)
            normals = answer["primitive_normals"].numpy().astype(np.float32).reshape(-1, 3)
            try:
                primitive_uvs = (
                    answer["primitive_uvs"].numpy().astype(np.float32).reshape(-1, 2)
                )
            except Exception:  # pragma: no cover - older Open3D without uvs
                primitive_uvs = None
        except Exception:  # pragma: no cover - Open3D build dependent
            return image

        hit = (
            np.isfinite(t_hit)
            & (primitive_ids >= 0)
            & (primitive_ids < len(mesh.triangles))
            & (primitive_ids < (1 << 31))
        )
        hit_rows = np.nonzero(hit)[0]
        if len(hit_rows) == 0:
            return image

        # Shade only the hit pixels: most of the card is background, and the
        # whole-frame gathers used to touch every pixel for nothing.
        tri_ids = primitive_ids[hit_rows]
        tri_verts = mesh.triangles[tri_ids]
        style = self._vertex_highlight_style(mode, current_index, history_index)
        if (
            primitive_uvs is not None
            and len(primitive_uvs) == len(hit)
            and style is not None
        ):
            # Barycentric interpolation of per-vertex highlight colours: the
            # highlight boundary becomes a smooth gradient across each face
            # instead of a staircase of whole-triangle colour blocks.
            uv = primitive_uvs[hit_rows]
            # Open3D reports barycentric uv as (weight of vertex 1, weight of
            # vertex 2); vertex 0 gets the remainder.
            w1 = uv[:, 0]
            w2 = uv[:, 1]
            w0 = np.clip(1.0 - w1 - w2, 0.0, 1.0)
            vertex_colors, vertex_hot = style
            c0 = vertex_colors[tri_verts[:, 0]]
            c1 = vertex_colors[tri_verts[:, 1]]
            c2 = vertex_colors[tri_verts[:, 2]]
            colors = (
                c0 * w0[:, None] + c1 * w1[:, None] + c2 * w2[:, None]
            )
            hot = (
                vertex_hot[tri_verts[:, 0]] * w0
                + vertex_hot[tri_verts[:, 1]] * w1
                + vertex_hot[tri_verts[:, 2]] * w2
            )
        else:
            states = self._face_states(mode, current_index, history_index)
            face_colors = np.empty((len(mesh.triangles), 3), dtype=np.float32)
            face_colors[:] = np.asarray(COLOR_BASE, dtype=np.float32)
            face_colors[states == 1] = np.asarray(COLOR_HISTORY, dtype=np.float32)
            face_colors[states == 2] = np.asarray(COLOR_CURRENT, dtype=np.float32)
            colors = face_colors[tri_ids]
            hot = (states[tri_ids] > 0).astype(np.float32)

        # Camera-relative key light so the part stays readable from every side.
        light = _unit(-forward + 0.48 * up - 0.32 * right).astype(np.float32)
        hit_normals = normals[hit_rows]
        hit_normals = hit_normals / np.maximum(
            np.linalg.norm(hit_normals, axis=1, keepdims=True), np.float32(1e-9)
        )
        lambert = np.clip(hit_normals @ light, 0.0, 1.0)
        base_shade = 0.42 + 0.58 * lambert
        hot_shade = 0.66 + 0.34 * lambert
        shade = base_shade + hot * (hot_shade - base_shade)
        colors = colors * shade[:, None]
        # Gentle depth cue keeps the far side of the CAD body from flattening.
        near = float(self.distance) - float(self._radius)
        far = float(self.distance) + float(self._radius)
        depth_t = np.clip(
            (t_hit[hit_rows] - near) / max(1e-6, far - near), 0.0, 1.0
        )
        colors = colors * (0.86 + 0.14 * (1.0 - depth_t))[:, None]
        image.reshape(-1, 3)[hit_rows] = np.clip(
            colors * 255.0, 0.0, 255.0
        ).astype(np.uint8)
        return image

    # -- 2D overlays ---------------------------------------------------
    def _active_cube_face(self) -> str:
        direction = _view_direction(self.yaw, self.pitch)
        best_face, best_dot = "front", -2.0
        for face, target in _CUBE_DIRECTIONS.items():
            score = float(np.dot(direction, np.asarray(target, dtype=float)))
            if score > best_dot:
                best_face, best_dot = face, score
        return best_face

    def _compose_placeholder(
        self, width: int, height: int, font: Any
    ) -> np.ndarray:
        from PIL import Image, ImageDraw

        image = Image.fromarray(placeholder_image(width, height))
        draw = ImageDraw.Draw(image)
        text = "未加载工件模型"
        self._draw_centered_text(draw, text, width, height, font, COLOR_TEXT_DIM)
        return np.asarray(image, dtype=np.uint8)

    def _compose_overlays(
        self,
        rgb: np.ndarray,
        *,
        mode: str,
        current_index: int,
        history_index: int,
        font: Any,
        small_font: Any,
        status_text: str = "",
    ) -> np.ndarray:
        try:
            from PIL import Image, ImageDraw
        except Exception:  # pragma: no cover - Pillow ships with the GUI stack
            return rgb
        height, width = rgb.shape[:2]
        base = Image.fromarray(np.ascontiguousarray(rgb)).convert("RGBA")
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # --- legend, top-left -----------------------------------------
        rows: List[Tuple[Tuple[int, int, int], str]] = []
        if self._waypoints:
            if mode == "history":
                rows.append(
                    (
                        self._rgb255(COLOR_HISTORY),
                        f"历史点 P{int(history_index) + 1:02d}",
                    )
                )
            else:
                rows.append((self._rgb255(COLOR_HISTORY), "历史覆盖"))
                rows.append((self._rgb255(COLOR_CURRENT), "当前轨迹点"))
        else:
            rows.append((COLOR_TEXT_DIM, "CAD 模型 · 尚无轨迹点"))
        line_h = 18
        box_w = 128 if self._waypoints and mode != "history" else 112
        box_h = len(rows) * line_h + 12
        draw.rounded_rectangle(
            [6, 6, 6 + box_w, 6 + box_h],
            radius=6,
            fill=(10, 14, 20, 178),
            outline=(70, 84, 104, 180),
            width=1,
        )
        for row, (colour, label) in enumerate(rows):
            top = 12 + row * line_h
            draw.rounded_rectangle(
                [12, top + 3, 22, top + 13],
                radius=2,
                fill=(*colour, 255),
                outline=(235, 240, 248, 200),
                width=1,
            )
            draw.text((28, top), label, font=small_font or font, fill=(*COLOR_TEXT, 255))

        # --- ViewCube, bottom-left -----------------------------------
        self._draw_viewcube(draw, width, height, font)

        # --- status caption, top-right -------------------------------
        if status_text:
            self._draw_status(draw, width, status_text, small_font or font)

        # --- interaction hint, bottom-right --------------------------
        hint = "左键旋转 · 中键平移 · 滚轮缩放"
        self._draw_hint(draw, width, height, hint, small_font or font)

        blended = Image.alpha_composite(base, overlay).convert("RGB")
        return np.asarray(blended, dtype=np.uint8)

    @staticmethod
    def _rgb255(colour: Sequence[float]) -> Tuple[int, int, int]:
        return tuple(int(max(0, min(255, round(float(value) * 255.0)))) for value in colour[:3])

    def _draw_viewcube(
        self, draw: Any, width: int, height: int, font: Any
    ) -> None:
        zones = viewcube_zones(width, height)
        if not zones:
            return
        xs = [box[0] for box in zones.values()] + [box[0] + box[2] for box in zones.values()]
        ys = [box[1] for box in zones.values()] + [box[1] + box[3] for box in zones.values()]
        left, top = min(xs) - 4, min(ys) - 4
        right, bottom = max(xs) + 4, max(ys) + 4
        draw.rounded_rectangle(
            [left, top, right, bottom],
            radius=8,
            fill=(11, 16, 23, 196),
            outline=(86, 103, 126, 230),
            width=1,
        )
        active = self._active_cube_face()
        for face, glyph, _preset in _CUBE_FACES:
            zx, zy, zw, zh = zones[face]
            is_active = face == active
            fill = (28, 105, 128, 240) if is_active else (30, 38, 50, 225)
            outline = (110, 205, 225, 255) if is_active else (96, 112, 132, 255)
            draw.rectangle(
                [zx + 2, zy + 2, zx + zw - 3, zy + zh - 3],
                fill=fill,
                outline=outline,
                width=1,
            )
            if font is not None:
                bbox = draw.textbbox((0, 0), glyph, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                draw.text(
                    (
                        zx + (zw - tw) / 2.0 - bbox[0],
                        zy + (zh - th) / 2.0 - bbox[1],
                    ),
                    glyph,
                    font=font,
                    fill=(*COLOR_TEXT, 255),
                )

    def _draw_status(
        self, draw: Any, width: int, text: str, font: Any
    ) -> None:
        """Paints the mode / coverage caption in the top-right corner."""
        if font is None:
            return
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad_x, pad_y = 6, 3
        x1 = width - 6
        x0 = max(6, x1 - tw - 2 * pad_x)
        y0 = 6
        draw.rounded_rectangle(
            [x0, y0, x0 + tw + 2 * pad_x, y0 + th + 2 * pad_y],
            radius=5,
            fill=(10, 14, 20, 178),
            outline=(70, 84, 104, 170),
            width=1,
        )
        draw.text(
            (x0 + pad_x - bbox[0], y0 + pad_y - bbox[1]),
            text,
            font=font,
            fill=(*COLOR_TEXT, 255),
        )

    def _draw_hint(
        self, draw: Any, width: int, height: int, text: str, font: Any
    ) -> None:
        if font is None:
            return
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad_x, pad_y = 7, 4
        x0 = max(8, width - tw - 2 * pad_x - 8)
        y0 = height - th - 2 * pad_y - 8
        draw.rounded_rectangle(
            [x0, y0, x0 + tw + 2 * pad_x, y0 + th + 2 * pad_y],
            radius=5,
            fill=(10, 14, 20, 168),
        )
        draw.text((x0 + pad_x - bbox[0], y0 + pad_y - bbox[1]), text, font=font, fill=(*COLOR_TEXT_DIM, 255))

    @staticmethod
    def _draw_centered_text(
        draw: Any,
        text: str,
        width: int,
        height: int,
        font: Any,
        colour: Tuple[int, int, int],
    ) -> None:
        if font is None:
            return
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(
            ((width - tw) / 2.0 - bbox[0], (height - th) / 2.0 - bbox[1]),
            text,
            font=font,
            fill=colour,
        )
