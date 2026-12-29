"""Crease-aware normals for rendered parts (surface streak artifact fix).

The Studio viewport showed wedge/stripe shading bands sliding over the car
door inner panel when the camera moved.  Root cause: the scan-overlay mesh
weld + long-edge subdivision shares vertices, and Open3D's
``compute_vertex_normals`` blends *every* adjacent face into one vertex
normal.  Hole rims and stamped flanges therefore dragged whole planes' corner
normals off axis, shading flat faces as bright/dark wedges.

These tests pin the crease split (hard edges keep separate normals, gentle
curvature stays smooth), its determinism, the colour projection through the
split map, and the Studio integration (rebuild vs. in-place move, replay
highlight vertex count, geometry reset).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim import scan_coverage as sc  # noqa: E402
from sim import studio_gui, studio_state, visualizer  # noqa: E402


def _fold_mesh():
    """Two quads meeting at 90 degrees sharing edge vertices 0 and 1."""
    vertices = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
    ])
    triangles = np.array([
        [0, 1, 3],
        [0, 3, 2],   # floor, normal +Z
        [0, 4, 5],
        [0, 5, 1],   # wall, normal -Y
    ])
    return vertices, triangles


def _cylinder(segments: int = 16):
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    ring = np.stack(
        [np.cos(angles), np.sin(angles), np.zeros(segments)], axis=1
    )
    vertices = np.vstack([ring, ring + (0.0, 0.0, 2.0)])
    triangles = []
    for index in range(segments):
        nxt = (index + 1) % segments
        a, b = index, nxt
        c, d = index + segments, nxt + segments
        triangles.append([a, b, d])
        triangles.append([a, d, c])
    return vertices, np.asarray(triangles, dtype=np.int64)


def _count_normal(normals, vector) -> int:
    mask = np.all(np.isclose(normals, vector, atol=1e-9), axis=1)
    return int(np.sum(mask))


def _face_dots(mesh) -> np.ndarray:
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    normals = np.asarray(mesh.vertex_normals)
    cross = np.cross(
        vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
        vertices[triangles[:, 2]] - vertices[triangles[:, 0]],
    )
    unit = cross / np.maximum(np.linalg.norm(cross, axis=1), 1e-12)[:, None]
    return np.einsum("fij,fj->fi", normals[triangles], unit)


def test_single_plane_is_unchanged() -> None:
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    triangles = np.array([[0, 1, 2]])
    surface = visualizer.crease_surface(vertices, triangles)
    assert np.array_equal(surface["source"], np.arange(3))
    assert np.array_equal(surface["vertices"], vertices)
    assert np.array_equal(surface["triangles"], triangles)
    assert np.allclose(surface["normals"], np.tile((0.0, 0.0, 1.0), (3, 1)))
    assert surface["structure"]["slot_count"] == 3


def test_hard_edge_splits_normals_and_keeps_flats_perfect() -> None:
    vertices, triangles = _fold_mesh()
    surface = visualizer.crease_surface(vertices, triangles)
    # Shared edge vertices 0 and 1 split into one slot per face (2 faces),
    # the other four vertices keep a single slot each -> 6 + 2 = 8.
    assert len(surface["vertices"]) == 8
    assert len(surface["triangles"]) == 4
    normals = surface["normals"]
    assert _count_normal(normals, (0.0, 0.0, 1.0)) == 4
    assert _count_normal(normals, (0.0, 1.0, 0.0)) == 4
    assert np.isfinite(normals).all()
    # Every split vertex still sits on its original source vertex.
    source = surface["source"]
    assert len(source) == len(surface["vertices"])
    assert np.array_equal(surface["vertices"], vertices[source])
    assert set(source.tolist()) == set(range(6))
    # No blended corner normals: each corner normal is exactly its face normal.
    o3d = pytest.importorskip("open3d")
    mesh = visualizer.build_crease_mesh(o3d, surface, (0.8, 0.8, 0.8))
    assert np.allclose(_face_dots(mesh), 1.0, atol=1e-9)


def test_smooth_cylinder_stays_unsplit_and_smooth() -> None:
    vertices, triangles = _cylinder(16)
    surface = visualizer.crease_surface(vertices, triangles)
    # 22.5 degree facets are below the 35 degree crease angle -> no split.
    assert np.array_equal(surface["source"], np.arange(len(vertices)))
    normals = surface["normals"]
    assert np.allclose(normals[:, 2], 0.0, atol=1e-9)
    angles = np.degrees(np.arctan2(normals[:, 1], normals[:, 0]))
    expected = np.degrees(
        np.arctan2(vertices[:, 1], vertices[:, 0])
    )
    delta = (angles - expected + 180.0) % 360.0 - 180.0
    # Area-weighted mean is exact up to the fan asymmetry of the triangulation.
    assert np.max(np.abs(delta)) < 4.0


def test_surface_is_deterministic_and_handles_empty_input() -> None:
    vertices, triangles = _fold_mesh()
    first = visualizer.crease_surface(vertices, triangles)
    second = visualizer.crease_surface(vertices, triangles)
    for key in ("vertices", "triangles", "normals", "source"):
        assert np.array_equal(first[key], second[key])
    assert np.array_equal(
        first["structure"]["corner_slot"], second["structure"]["corner_slot"]
    )
    empty = visualizer.crease_surface(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
    assert len(empty["vertices"]) == 0 and len(empty["triangles"]) == 0
    assert len(empty["normals"]) == 0
    assert empty["structure"]["slot_count"] == 0


def test_refresh_crease_normals_follows_rotation() -> None:
    vertices, triangles = _fold_mesh()
    surface = visualizer.crease_surface(vertices, triangles)
    rotated = vertices.copy()
    rotated[:, 1:] *= -1.0  # 180 degree turn about X
    normals = visualizer.refresh_crease_normals(
        rotated, triangles, surface["structure"]
    )
    assert len(normals) == len(surface["normals"])
    assert np.allclose(normals, surface["normals"] * (1.0, -1.0, -1.0), atol=1e-9)
    dots = _face_dots_for(rotated, triangles, surface, normals)
    assert np.allclose(dots, 1.0, atol=1e-9)


def _face_dots_for(vertices, triangles, surface, normals):
    cross = np.cross(
        vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
        vertices[triangles[:, 2]] - vertices[triangles[:, 0]],
    )
    unit = cross / np.maximum(np.linalg.norm(cross, axis=1), 1e-12)[:, None]
    return np.einsum("fij,fj->fi", normals[surface["triangles"]], unit)


def test_make_mesh_uses_explicit_crease_normals() -> None:
    o3d = pytest.importorskip("open3d")
    vertices, triangles = _fold_mesh()
    mesh = visualizer._make_mesh(o3d, vertices, triangles, (0.5, 0.6, 0.7))
    assert len(mesh.vertices) == 8
    assert len(mesh.vertex_normals) == 8
    assert np.allclose(np.asarray(mesh.vertex_colors), (0.5, 0.6, 0.7))
    assert np.allclose(_face_dots(mesh), 1.0, atol=1e-9)
    # Open3D's plain mean normal would have blended the shared edge to 45 deg.
    plain = o3d.geometry.TriangleMesh()
    plain.vertices = o3d.utility.Vector3dVector(vertices)
    plain.triangles = o3d.utility.Vector3iVector(triangles)
    plain.compute_vertex_normals()
    assert np.min(_face_dots(plain)) < 0.8


# ---------------------------------------------------------------------------
# Studio integration
# ---------------------------------------------------------------------------


class _FoldOverlay:
    available = True

    def __init__(self):
        self.vertices, self.triangles = _fold_mesh()

    def display_mesh(self):
        return self.vertices.copy(), self.triangles.copy()


class _SceneRecorder:
    def __init__(self):
        self.calls = []

    def add_geometry(self, name, geometry, material):
        self.calls.append(("add", name))

    def remove_geometry(self, name):
        self.calls.append(("remove", name))


def _workspace(overlay):
    o3d = pytest.importorskip("open3d")
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.o3d = o3d
    ws._scan = overlay
    ws._scan_mesh = None
    ws._scan_mesh_key = (0, 0)
    ws._scan_mesh_source = None
    ws._scan_crease = None
    ws._imported_mesh = None
    ws._imported_bounds = None
    ws.scene = _SceneRecorder()
    ws.rendering = types.SimpleNamespace(
        MaterialRecord=lambda: type("Material", (), {})()
    )
    ws._added_props = {}
    ws._trace_scene_item = lambda *a: None
    ws._urdf = None
    ws._scene_signature_cache = None
    ws.state = studio_state.StudioState()
    return ws


def _result(count: int):
    coverage = np.linspace(0.0, 1.0, count)
    return sc.ScanResult(
        coverage=coverage, ratio=0.5, covered=count // 2, total=count, available=True
    )


def test_apply_scan_colors_projects_colors_onto_split_vertices() -> None:
    overlay = _FoldOverlay()
    ws = _workspace(overlay)
    result = _result(6)
    studio_gui._StudioWorkspace._apply_scan_colors(ws, result)
    mesh = ws._scan_mesh
    assert mesh is not None
    assert len(mesh.vertices) == 8 and len(mesh.triangles) == 4
    assert len(ws._scan_mesh_source) == 8
    assert ws._scan_mesh_key == (6, 4)
    assert np.allclose(_face_dots(mesh), 1.0, atol=1e-9)
    expected = sc.vertex_colors(result.coverage)[ws._scan_mesh_source]
    assert np.allclose(np.asarray(mesh.vertex_colors), expected)

    # Second evaluation with the same topology must reuse the cached mesh
    # instead of re-splitting/re-tessellating it on every coverage update.
    first_mesh = mesh
    studio_gui._StudioWorkspace._apply_scan_colors(ws, _result(6))
    assert ws._scan_mesh is first_mesh


def test_apply_scan_colors_moved_part_updates_vertices_and_normals() -> None:
    overlay = _FoldOverlay()
    ws = _workspace(overlay)
    studio_gui._StudioWorkspace._apply_scan_colors(ws, _result(6))
    mesh = ws._scan_mesh
    source = ws._scan_mesh_source

    moved = overlay.vertices.copy()
    moved[:, 1:] *= -1.0
    overlay.vertices = moved
    studio_gui._StudioWorkspace._apply_scan_colors(ws, _result(6))
    assert ws._scan_mesh is mesh  # in-place move, no rebuild
    assert np.allclose(np.asarray(mesh.vertices), moved[source])
    normals = np.asarray(mesh.vertex_normals)
    assert _count_normal(normals, (0.0, 0.0, -1.0)) == 4
    assert _count_normal(normals, (0.0, -1.0, 0.0)) == 4


def test_paint_scan_mesh_projects_display_length_palette() -> None:
    overlay = _FoldOverlay()
    ws = _workspace(overlay)
    studio_gui._StudioWorkspace._apply_scan_colors(ws, _result(6))
    mesh = ws._scan_mesh
    palette = np.arange(18, dtype=float).reshape(6, 3)
    studio_gui._StudioWorkspace._paint_scan_mesh(ws, mesh, palette)
    expected = palette[ws._scan_mesh_source]
    assert np.allclose(np.asarray(mesh.vertex_colors), expected)
    # Already-split palette passes through untouched.
    split_palette = np.arange(24, dtype=float).reshape(8, 3)
    studio_gui._StudioWorkspace._paint_scan_mesh(ws, mesh, split_palette)
    assert np.allclose(np.asarray(mesh.vertex_colors), split_palette)


def test_replay_highlight_asks_for_display_vertex_count() -> None:
    overlay = _FoldOverlay()
    ws = _workspace(overlay)
    studio_gui._StudioWorkspace._apply_scan_colors(ws, _result(6))
    requested = []

    def fake_replay_colors(vertex_count=None):
        requested.append(vertex_count)
        return np.zeros((int(vertex_count), 3), dtype=float)

    ws._replay_colors = fake_replay_colors
    assert studio_gui._StudioWorkspace._refresh_replay_highlight(ws) is True
    assert requested == [6]  # display mesh count, not the 8 split vertices
    assert len(np.asarray(ws._scan_mesh.vertex_colors)) == 8


def test_sync_scan_geometry_resets_crease_cache() -> None:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._scan = None  # early-out path still documents the contract
    ws._scan_mesh = object()
    ws._scan_mesh_key = (6, 4)
    ws._scan_mesh_source = np.arange(8)
    ws._scan_crease = {"slot_count": 8}
    studio_gui._StudioWorkspace._sync_scan_geometry(ws)
    # No overlay -> untouched; the real reset happens in the full method.
    assert ws._scan_mesh is not None
    overlay = types.SimpleNamespace(
        set_geometry=lambda *a: None,
        set_occluders=lambda *a: None,
        probes=types.SimpleNamespace(size=6),
    )
    ws._scan = overlay
    ws._scan_surface = lambda: _fold_mesh()
    ws._scan_occluders = lambda: []
    ws._sync_coverage_geometry = lambda *a, **k: None
    ws._current_scan_axis_key = lambda: ("axis",)
    ws._log_event = lambda *a, **k: None
    studio_gui._StudioWorkspace._sync_scan_geometry(ws)
    assert ws._scan_mesh is None and ws._scan_mesh_key == (0, 0)
    assert ws._scan_mesh_source is None and ws._scan_crease is None
