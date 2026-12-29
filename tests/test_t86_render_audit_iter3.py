"""Render correctness audit, iteration 3.

Covers the edges the crease-normal fix introduced around the scan overlay:

* reason-coloured diagnostics atlas (``scan_reason_colors``) is indexed by the
  display mesh's shared vertices and must project through the split map too;
* a foreign/stale colour array must be dropped silently instead of raising
  inside the render loop (Open3D raises on length mismatch);
* external-axis body meshes now use the same crease-aware builder instead of
  ``compute_vertex_normals`` so shared-vertex imports cannot stripe either.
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
        [0, 3, 2],
        [0, 4, 5],
        [0, 5, 1],
    ])
    return vertices, triangles


class _FoldOverlay:
    available = True

    def display_mesh(self):
        return _fold_mesh()


def _workspace():
    o3d = pytest.importorskip("open3d")
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.o3d = o3d
    ws._scan = _FoldOverlay()
    ws._scan_mesh = None
    ws._scan_mesh_key = (0, 0)
    ws._scan_mesh_source = None
    ws._scan_crease = None
    ws._imported_mesh = None
    ws._imported_bounds = None
    ws.scene = types.SimpleNamespace(
        add_geometry=lambda *a, **k: None, remove_geometry=lambda *a, **k: None
    )
    ws.rendering = types.SimpleNamespace(
        MaterialRecord=lambda: type("Material", (), {})()
    )
    ws._added_props = {}
    ws._prop_boxes = {}
    ws._trace_scene_item = lambda *a: None
    ws._urdf = None
    ws._scene_signature_cache = None
    ws.state = studio_state.StudioState()
    return ws


def _result(count: int, *, reasons_seed: int | None = None):
    coverage = np.linspace(0.0, 1.0, count)
    reason_codes = None
    if reasons_seed is not None:
        pool = np.array(
            [
                sc.COVERED_CODE,
                sc.FOV_CODE,
                sc.DOF_CODE,
                sc.INCIDENCE_CODE,
                sc.OCCLUDED_CODE,
                sc.QUALITY_CODE,
            ],
            dtype=np.uint8,
        )
        rng = np.random.default_rng(reasons_seed)
        reason_codes = rng.choice(pool, size=count).astype(np.uint8)
    return sc.ScanResult(
        coverage=coverage,
        ratio=0.5,
        covered=count // 2,
        total=count,
        available=True,
        reason_codes=reason_codes,
    )


def test_reason_colour_diagnostics_project_onto_split_vertices() -> None:
    ws = _workspace()
    ws.state.scan_reason_colors = True
    result = _result(6, reasons_seed=11)
    studio_gui._StudioWorkspace._apply_scan_colors(ws, result)
    mesh = ws._scan_mesh
    source = ws._scan_mesh_source
    assert len(mesh.vertices) == 8 and len(source) == 8
    expected = sc.vertex_colors_by_reason(result.coverage, result.reason_codes)[source]
    assert np.allclose(np.asarray(mesh.vertex_colors), expected)


def test_foreign_or_stale_palette_is_dropped_without_raising() -> None:
    ws = _workspace()
    studio_gui._StudioWorkspace._apply_scan_colors(ws, _result(6))
    mesh = ws._scan_mesh
    before = np.asarray(mesh.vertex_colors).copy()

    # Wrong length: neither display count (6) nor rendered count (8).
    studio_gui._StudioWorkspace._paint_scan_mesh(ws, mesh, np.zeros((5, 3)))
    assert np.allclose(np.asarray(mesh.vertex_colors), before)

    # Display-length palette but a corrupt split map indexing out of range.
    ws._scan_mesh_source = np.array([0, 1, 2, 3, 4, 5, 99, 0], dtype=np.int64)
    studio_gui._StudioWorkspace._paint_scan_mesh(ws, mesh, np.zeros((6, 3)))
    assert np.allclose(np.asarray(mesh.vertex_colors), before)

    # A consistent map works again.
    ws._scan_mesh_source = np.array([0, 1, 0, 2, 3, 2, 4, 5], dtype=np.int64)
    palette = np.arange(18, dtype=float).reshape(6, 3)
    studio_gui._StudioWorkspace._paint_scan_mesh(ws, mesh, palette)
    assert np.allclose(np.asarray(mesh.vertex_colors), palette[ws._scan_mesh_source])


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


def test_external_body_mesh_uses_crease_normals() -> None:
    pytest.importorskip("open3d")
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.o3d = pytest.importorskip("open3d")
    ws.state = studio_state.StudioState()
    ws.state.show_external_axes = False
    ws.state.external_objects = [
        {"id": "ext_1", "kind": "fixture", "model_path": "fake.stl"}
    ]
    vertices, triangles = _fold_mesh()
    ws._external_mesh = lambda path: (vertices, triangles)
    props = studio_gui._StudioWorkspace._external_scene_props(ws)
    by_name = {entry[0]: entry for entry in props}
    body = by_name["ext:ext_1:body"][1]
    assert len(body.vertices) == 8, "crease split keeps flat faces crisp"
    assert np.allclose(_face_dots(body), 1.0, atol=1e-9)
    assert np.allclose(np.asarray(body.vertex_colors), (0.58, 0.46, 0.32))


def test_scan_crease_stays_valid_under_successive_repaints() -> None:
    ws = _workspace()
    first = _result(6, reasons_seed=3)
    studio_gui._StudioWorkspace._apply_scan_colors(ws, first)
    mesh = ws._scan_mesh
    colors = np.asarray(mesh.vertex_colors).copy()
    # Repainting the same result keeps the same object and exact colours.
    studio_gui._StudioWorkspace._apply_scan_colors(ws, first)
    assert ws._scan_mesh is mesh
    assert np.allclose(np.asarray(mesh.vertex_colors), colors)
    # And a new result only changes colours, not geometry.
    vertices = np.asarray(mesh.vertices).copy()
    second = _result(6, reasons_seed=9)
    studio_gui._StudioWorkspace._apply_scan_colors(ws, second)
    assert ws._scan_mesh is mesh
    assert np.allclose(np.asarray(mesh.vertices), vertices)
    got = np.asarray(mesh.vertex_colors)
    # Default mode ignores reason codes, so the amber/neutral atlas applies.
    expected = sc.vertex_colors(second.coverage)[ws._scan_mesh_source]
    assert np.allclose(got, expected)
