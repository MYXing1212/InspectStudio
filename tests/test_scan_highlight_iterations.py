"""Iterative fixes for the scanner scan-area highlight on the workpiece.

Five focused iterations (recorded under ``results/verification/scan_highlight``)
covered the "unobserved regions are highlighted too" report:

1. default overlay may only tint the measurable surface; rejected vertices
   keep the neutral workpiece tone instead of saturated reason colours;
2. reason-coded diagnosis is an explicit opt-in mode, never the default;
3. exact self-occlusion also runs for large meshes through the Embree raycast
   backend so hidden cavities cannot stay highlighted;
4. strided sampling propagates coverage/reason onto unsampled display vertices
   so large meshes do not develop dark holes or false patches;
5. rotating the workpiece/turntable refreshes overlay normals as well as its
   vertices, keeping lighting and the highlighted patch attached to the part.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim import scan_coverage as sc  # noqa: E402
from sim import studio_gui, studio_state, visualizer  # noqa: E402


class _OverlayStub:
    available = True

    def display_mesh(self):
        return (
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            np.array([[0, 1, 2]]),
        )


class _SceneRecorder:
    def __init__(self):
        self.calls = []

    def add_geometry(self, name, geometry, material):
        self.calls.append(("add", name))

    def remove_geometry(self, name):
        self.calls.append(("remove", name))


def _apply_ws(result):
    """Minimal workspace able to run ``_apply_scan_colors`` offscreen."""
    o3d = pytest.importorskip("open3d")
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.o3d = o3d
    ws._scan = _OverlayStub()
    ws._scan_mesh = None
    ws._scan_mesh_key = (0, 0)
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
    studio_gui._StudioWorkspace._apply_scan_colors(ws, result)
    return ws


def test_iter1_default_overlay_only_tints_measurable_vertices() -> None:
    """Iteration 1: zero-coverage surface stays the neutral workpiece tone."""
    result = sc.ScanResult(
        coverage=np.array([0.0, 0.85, 1.0, 0.0], dtype=float),
        ratio=0.5, covered=2, total=4, available=True,
    )
    colors = sc.vertex_colors(result.coverage)
    assert colors.shape == (4, 3)
    assert np.allclose(colors[0], sc.COLOR_UNSCANNABLE)
    assert np.allclose(colors[3], sc.COLOR_UNSCANNABLE)
    assert np.allclose(colors[2], sc.COLOR_SCANNABLE)
    # The neutral must match the workpiece's own rendered material.
    assert tuple(sc.COLOR_UNSCANNABLE) == tuple(visualizer.COLOR_WORKPIECE)
    # Highlight is amber and rises strictly above neutral on the red channel.
    assert sc.COLOR_SCANNABLE[0] > sc.COLOR_SCANNABLE[1] > sc.COLOR_SCANNABLE[2]
    assert sc.COLOR_SCANNABLE[0] > sc.COLOR_UNSCANNABLE[0]


def test_iter1_gui_default_scan_colors_use_coverage_not_reason_palette() -> None:
    """Iteration 1: the default GUI paint ignores rejection reason colours."""
    result = sc.ScanResult(
        coverage=np.array([0.0, 0.9, 0.0], dtype=float),
        ratio=0.33, covered=1, total=3, available=True,
        reason_codes=np.array([
            sc.FOV_CODE, sc.COVERED_CODE, sc.DOF_CODE
        ], dtype=np.uint8),
    )
    ws = _apply_ws(result)
    assert ws._scan_mesh is not None
    colors = np.asarray(ws._scan_mesh.vertex_colors, dtype=float)
    expected = sc.vertex_colors(result.coverage)
    assert np.allclose(colors, expected)
    assert np.allclose(colors[0], sc.COLOR_UNSCANNABLE)
    assert np.allclose(colors[2], sc.COLOR_UNSCANNABLE)
    assert colors[1][0] > colors[1][1] > colors[1][2], "measured area is amber"
    # No purple/red/yellow rejection colour leaks into the default paint.
    for code in (
        sc.FOV_CODE, sc.DOF_CODE, sc.INCIDENCE_CODE,
        sc.OCCLUDED_CODE, sc.QUALITY_CODE,
    ):
        assert not np.allclose(colors[0], sc.REASON_COLORS[code])
        assert not np.allclose(colors[2], sc.REASON_COLORS[code])


def test_iter1_zero_coverage_leaves_whole_part_neutral() -> None:
    """A pose that observes nothing must produce no highlighted region."""
    coverage = np.zeros(3, dtype=float)
    colors = sc.vertex_colors(coverage)
    assert np.allclose(colors, np.asarray(sc.COLOR_UNSCANNABLE, dtype=float))
    # Guard the old failure: reason colours would still have been saturated.
    result = sc.ScanResult(
        coverage=coverage, ratio=0.0, covered=0, total=3, available=True,
        reason_codes=np.full(3, sc.DOF_CODE, dtype=np.uint8),
    )
    ws = _apply_ws(result)
    painted = np.asarray(ws._scan_mesh.vertex_colors, dtype=float)
    assert np.allclose(painted, np.asarray(sc.COLOR_UNSCANNABLE, dtype=float))
    assert not np.allclose(painted, np.asarray(sc.REASON_COLORS[sc.DOF_CODE]))


# ---------------------------------------------------------------------------
# Iteration 2 -- reason-coded diagnosis becomes an explicit opt-in mode
# ---------------------------------------------------------------------------
def test_iter2_reason_colors_are_opt_in_state_and_action() -> None:
    state = studio_state.StudioState()
    assert state.scan_reason_colors is False
    assert state.to_dict()["scan_reason_colors"] is False

    description = studio_state.apply_action(
        state, {"kind": "scan_reason_colors", "value": True}
    )
    assert description == "scan_reason_colors:on"
    assert state.scan_reason_colors is True
    assert state.to_dict()["scan_reason_colors"] is True
    assert studio_state.apply_action(
        state, {"kind": "scan_reason_colors", "value": False}
    ) == "scan_reason_colors:off"
    assert state.scan_reason_colors is False
    # Default value missing => toggle.
    studio_state.apply_action(state, {"kind": "scan_reason_colors"})
    assert state.scan_reason_colors is True


def test_iter2_gui_switches_between_coverage_and_reason_palette() -> None:
    result = sc.ScanResult(
        coverage=np.array([1.0, 0.0, 0.0], dtype=float),
        ratio=0.33, covered=1, total=3, available=True,
        reason_codes=np.array([
            sc.COVERED_CODE, sc.DOF_CODE, sc.FOV_CODE,
        ], dtype=np.uint8),
    )
    ws = _apply_ws(result)
    colors = np.asarray(ws._scan_mesh.vertex_colors, dtype=float)
    assert np.allclose(colors, sc.vertex_colors(result.coverage))

    ws.state.scan_reason_colors = True
    studio_gui._StudioWorkspace._apply_scan_colors(ws, result)
    colors = np.asarray(ws._scan_mesh.vertex_colors, dtype=float)
    assert np.allclose(colors[0], sc.REASON_COLORS[sc.COVERED_CODE])
    assert np.allclose(colors[1], sc.REASON_COLORS[sc.DOF_CODE])
    assert np.allclose(colors[2], sc.REASON_COLORS[sc.FOV_CODE])

    # Switching back restores the default coverage paint.
    ws.state.scan_reason_colors = False
    studio_gui._StudioWorkspace._apply_scan_colors(ws, result)
    colors = np.asarray(ws._scan_mesh.vertex_colors, dtype=float)
    assert np.allclose(colors, sc.vertex_colors(result.coverage))


def test_iter2_reason_colors_fall_back_when_codes_missing() -> None:
    result = sc.ScanResult(
        coverage=np.array([0.0, 0.8, 0.0], dtype=float),
        ratio=0.33, covered=1, total=3, available=True, reason_codes=None,
    )
    ws = _apply_ws(result)
    ws.state.scan_reason_colors = True
    studio_gui._StudioWorkspace._apply_scan_colors(ws, result)
    colors = np.asarray(ws._scan_mesh.vertex_colors, dtype=float)
    assert np.allclose(colors, sc.vertex_colors(result.coverage))


def test_iter2_view_tab_exposes_the_diagnostic_checkbox() -> None:
    from test_t17_studio_layout import _workspace

    ws = _workspace()
    ws._build_view_tab()
    assert "chk_scan_reason_colors" in ws.dpg.callbacks


# ---------------------------------------------------------------------------
# Iteration 3 -- exact self-occlusion for large meshes (Embree raycast)
# ---------------------------------------------------------------------------
def _large_floor(rows: int = 80, cols: int = 80, span: float = 160.0):
    xs, ys = np.meshgrid(
        np.linspace(-span, span, cols), np.linspace(-span, span, rows)
    )
    vertices = np.column_stack(
        [xs.ravel(), ys.ravel(), np.zeros(rows * cols, dtype=float)]
    )
    triangles = []
    for row in range(rows - 1):
        for col in range(cols - 1):
            a = row * cols + col
            triangles += [[a, a + 1, a + cols], [a + 1, a + cols + 1, a + cols]]
    return vertices, np.asarray(triangles, dtype=int)


def _overhead_occluder(z: float = 250.0, half: float = 120.0):
    vertices = np.array([
        [-half, -half, z], [half, -half, z],
        [half, half, z], [-half, half, z],
    ])
    return vertices, np.array([[0, 1, 2], [0, 2, 3]], dtype=int)


def _large_overlay(monkeypatch, floor_vertices, floor_triangles, occluder):
    from test_t19_scan_coverage import _AlwaysMeasurable

    overlay = sc.ScanOverlay("", "")
    overlay.available = True
    overlay._vertices = floor_vertices
    overlay._triangles = floor_triangles
    overlay.probes = sc.build_probe_set(floor_vertices, floor_triangles)
    overlay.occluders = [occluder]
    overlay._sensor = _AlwaysMeasurable()
    overlay._profile = None
    overlay._core = SimpleNamespace(pose_from_matrix=lambda matrix: object())
    overlay._cache_key = None
    overlay._cache = None
    monkeypatch.setattr(overlay, "_build_kernel_objects", lambda: True)
    return overlay


def test_iter3_large_mesh_gets_exact_self_occlusion_through_raycast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("open3d")
    from test_t19_scan_coverage import _AlwaysMeasurable, _look_down

    vertices, triangles = _large_floor()
    assert len(triangles) > sc.DEPTH_TRIANGLE_LIMIT
    occluder = _overhead_occluder()
    matrix = _look_down(520.0)
    overlay = _large_overlay(monkeypatch, vertices, triangles, occluder)
    assert overlay.refine_useful is True

    fast = overlay.update(matrix, depth_occlusion=False)
    assert fast.ratio == pytest.approx(1.0)
    assert fast.reasons.get("occluded", 0) == 0
    assert fast.detail == ""

    refined = overlay.update(matrix, depth_occlusion=True)
    assert refined is not fast
    assert refined.ratio < fast.ratio - 0.10
    assert refined.reasons.get("occluded", 0) > 0
    assert refined.detail == ""
    # Points in the occluder's shadow must no longer be painted as measurable.
    hidden = (np.abs(vertices[:, 0]) < 60.0) & (np.abs(vertices[:, 1]) < 60.0)
    assert hidden.any()
    assert not np.any(refined.coverage[hidden] > 0.0)


def test_iter3_without_raycast_large_mesh_stays_fast_tier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test_t19_scan_coverage import _look_down

    vertices, triangles = _large_floor(rows=60, cols=60, span=80.0)
    assert len(triangles) > sc.DEPTH_TRIANGLE_LIMIT
    occluder = _overhead_occluder()
    overlay = _large_overlay(monkeypatch, vertices, triangles, occluder)
    monkeypatch.setattr(sc, "_import_raycast", lambda: None)
    assert overlay.refine_useful is False
    result = overlay.update(_look_down(520.0), depth_occlusion=True)
    # The NumPy fallback is intentionally capped; the user is told it is an
    # approximation instead of blocking the paint with a 400 ms pass.
    assert result.reasons.get("occluded", 0) == 0
    assert "网格过大" in result.detail


def test_iter3_small_mesh_refinement_limit_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    overlay = sc.ScanOverlay("", "")
    overlay._triangles = np.zeros((100, 3), dtype=int)
    assert overlay.refine_useful is True
    monkeypatch.setattr(sc, "_import_raycast", lambda: None)
    assert overlay.refine_useful is True
    overlay._triangles = np.zeros((sc.DEPTH_TRIANGLE_LIMIT + 1, 3), dtype=int)
    assert overlay.refine_useful is False
    monkeypatch.setattr(sc, "_import_raycast", lambda: object())
    assert overlay.refine_useful is True
    overlay._triangles = np.zeros((sc.RAYCAST_TRIANGLE_LIMIT + 1, 3), dtype=int)
    assert overlay.refine_useful is False


# ---------------------------------------------------------------------------
# Iteration 4 -- strided large meshes: no unsampled holes in coverage/reason
# ---------------------------------------------------------------------------
def _dense_grid(side: int = 100):
    xs, ys = np.meshgrid(
        np.linspace(-100.0, 100.0, side), np.linspace(-100.0, 100.0, side)
    )
    vertices = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(side * side)])
    triangles = []
    for row in range(side - 1):
        for col in range(side - 1):
            a = row * side + col
            triangles += [[a, a + 1, a + side], [a + 1, a + side + 1, a + side]]
    return vertices, np.asarray(triangles, dtype=int)


class _HalfPlaneSensor:
    """Measurable on x >= 0; rejected with out_of_fov on x < 0."""

    def is_measurable(self, point, _normal, _pose, _profile):
        ok = float(point[0]) >= 0.0
        return SimpleNamespace(
            measurable=ok, quality=1.0, reason="ok" if ok else "out_of_fov"
        )

    def params(self):
        return SimpleNamespace(
            fov_width_deg=40.0, fov_height_deg=30.0,
            working_distance_mm=400.0, dof_min_mm=200.0, dof_max_mm=800.0,
            frame_width_mm=300.0, frame_height_mm=200.0,
        )


def test_iter4_strided_mesh_reason_codes_fill_unsampled_vertices() -> None:
    vertices, triangles = _dense_grid(100)
    probes = sc.build_probe_set(vertices, triangles)
    assert probes.mode == "strided"
    assert probes.size < len(vertices)

    result = sc.evaluate_coverage(
        probes, vertices, triangles, _HalfPlaneSensor(), object(), None,
        occlusion=False,
    )
    codes = result.reason_codes
    assert codes is not None and len(codes) == len(vertices)
    assert not np.any(codes == sc.UNSAMPLED_CODE), "no dark holes on covered mesh"
    right = vertices[:, 0] >= 5.0
    left = vertices[:, 0] <= -5.0
    assert np.all(codes[right] == sc.COVERED_CODE)
    assert np.all(codes[left] == sc.FOV_CODE)
    # Interpolated vertex coverage agrees with the reason buckets at the edges.
    assert np.all(result.coverage[right] > 0.0)
    assert np.all(result.coverage[left] == 0.0)

    colors = sc.vertex_colors_by_reason(result.coverage, codes)
    assert colors is not None
    assert np.allclose(colors[right], sc.REASON_COLORS[sc.COVERED_CODE])
    assert np.allclose(colors[left], sc.REASON_COLORS[sc.FOV_CODE])
    assert not np.any(np.all(colors == sc.REASON_COLORS[sc.UNSAMPLED_CODE], axis=1))


def test_iter4_strided_default_colors_highlight_only_measured_side() -> None:
    vertices, triangles = _dense_grid(100)
    probes = sc.build_probe_set(vertices, triangles)
    result = sc.evaluate_coverage(
        probes, vertices, triangles, _HalfPlaneSensor(), object(), None,
        occlusion=False,
    )
    colors = sc.vertex_colors(result.coverage)
    neutral = np.asarray(sc.COLOR_UNSCANNABLE, dtype=float)
    amber = np.asarray(sc.COLOR_SCANNABLE, dtype=float)
    left = vertices[:, 0] <= -5.0
    right = vertices[:, 0] >= 5.0
    assert np.allclose(colors[left], neutral)
    assert np.allclose(colors[right], amber)


def test_iter4_isolated_unsampled_vertex_remains_unsampled() -> None:
    from sim import scan_coverage

    probes = SimpleNamespace(
        mode="strided",
        probe_indices=np.array([0, 2], dtype=int),
        size=2,
    )
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    triangles = np.array([[0, 1, 2]], dtype=int)
    codes = np.array([sc.COVERED_CODE, sc.FOV_CODE], dtype=np.uint8)
    mapped = scan_coverage._reason_map(
        probes, codes, 3, triangles, np.array([0.5, 0.0, 0.0])
    )
    assert mapped is not None
    # Vertex 1 is connected to sampled 0 and 2 -> inherits a real bucket.
    assert mapped[1] != sc.UNSAMPLED_CODE
    # Without triangles a vertex with no sample has no evidence.
    orphan = scan_coverage._reason_map(probes, codes, 3, None, None)
    assert orphan is not None and orphan[1] == sc.UNSAMPLED_CODE


# ---------------------------------------------------------------------------
# Iteration 5 -- moved workpiece keeps normals (and lighting) in sync
# ---------------------------------------------------------------------------
class _MutableOverlay:
    available = True

    def __init__(self, vertices):
        self.vertices = np.asarray(vertices, dtype=float)

    def display_mesh(self):
        return self.vertices, np.array([[0, 1, 2]], dtype=int)


def test_iter5_moving_workpiece_recomputes_overlay_normals() -> None:
    result = sc.ScanResult(
        coverage=np.array([0.0, 1.0, 0.0], dtype=float),
        ratio=1.0 / 3.0, covered=1, total=3, available=True,
    )
    ws = object.__new__(studio_gui._StudioWorkspace)
    o3d = pytest.importorskip("open3d")
    ws.o3d = o3d
    ws._scan = _MutableOverlay([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    ws._scan_mesh = None
    ws._scan_mesh_key = (0, 0)
    ws._imported_mesh = None
    ws._imported_bounds = None
    ws.scene = _SceneRecorder()
    ws.rendering = types.SimpleNamespace(MaterialRecord=lambda: type("M", (), {})())
    ws._added_props = {}
    ws._trace_scene_item = lambda *a: None
    ws._urdf = None
    ws.state = studio_state.StudioState()

    studio_gui._StudioWorkspace._apply_scan_colors(ws, result)
    mesh = ws._scan_mesh
    assert mesh is not None
    before = np.array(mesh.vertex_normals, dtype=float, copy=True)
    assert np.allclose(before, np.tile([0.0, 0.0, 1.0], (3, 1)), atol=1e-6)

    # Rotate the part 90 deg about X: a normal (0, 0, 1) must become (0, -1, 0).
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    ws._scan.vertices = ws._scan.vertices @ rotation.T
    studio_gui._StudioWorkspace._apply_scan_colors(ws, result)
    after = np.asarray(ws._scan_mesh.vertex_normals, dtype=float)
    assert np.allclose(after, np.tile([0.0, -1.0, 0.0], (3, 1)), atol=1e-6)
    assert not np.allclose(after, before)
    # Colours stay attached to the same vertex indexing after the move.
    colors = np.asarray(ws._scan_mesh.vertex_colors, dtype=float)
    assert np.allclose(colors[0], sc.COLOR_UNSCANNABLE)
    assert np.allclose(colors[1], sc.COLOR_SCANNABLE)
