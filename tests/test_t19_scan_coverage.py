"""T19: live "what can the scanner measure from here?" surface highlight.

The overlay answers one question for the operator: with the tool at *this*
pose, which part of the workpiece surface is still inside the structured-light
measurement volume? The predicate must be the kernel's, not a Python copy, so
these tests pin three things:

* the sampling strategy (a 12-triangle box cannot be judged from 8 corners);
* the rejection reasons -- back faces, depth-of-field, and self-occlusion --
  really do remove surface, and the area-weighted percentage follows the
  surface, not the tessellation;
* the workspace wiring: the layer toggle gates the work, a moved pose
  recomputes, and the painted mesh replaces the plain workpiece.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import scan_coverage as sc  # noqa: E402
from sim import studio_gui, studio_state  # noqa: E402
from test_t17_studio_layout import _workspace  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _plane(size: float = 200.0, y: float = 0.0, z: float = 0.0):
    """One square facing +Z, centred at ``(0, y, z)``."""
    half = size / 2.0
    vertices = [
        [-half, y - half, z],
        [half, y - half, z],
        [half, y + half, z],
        [-half, y + half, z],
    ]
    return vertices, [[0, 1, 2], [0, 2, 3]]


def _box(size: float = 200.0):
    """Closed box sitting on ``z = 0``, 24 duplicated corners, outward winding.

    The winding matters: every triangle must be counter-clockwise seen from
    *outside* so :func:`sc.vertex_normals` produces outward normals. A box with
    inward normals would have its top face culled as a back face, which is the
    opposite of what the overlay is supposed to do.
    """
    half = size / 2.0
    corners = [
        (-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0),
        (-half, -half, size), (half, -half, size), (half, half, size), (-half, half, size),
    ]
    quads = [
        (0, 3, 2, 1),  # bottom, -Z
        (4, 5, 6, 7),  # top, +Z
        (0, 1, 5, 4),  # front, -Y
        (1, 2, 6, 5),  # right, +X
        (2, 3, 7, 6),  # back, +Y
        (3, 0, 4, 7),  # left, -X
    ]
    vertices, triangles = [], []
    for quad in quads:
        base = len(vertices)
        for index in quad:
            vertices.append(list(corners[index]))
        triangles += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
    return vertices, triangles


def _look_down(distance: float, centre=(0.0, 0.0, 0.0)):
    """4x4 pose of a sensor ``distance`` above ``centre`` looking straight down.

    The sensor model measures along local +Z, so the frame is rotated 180 deg
    about X: local +Z then points along world -Z.
    """
    matrix = np.eye(4)
    matrix[:3, :3] = np.diag([1.0, -1.0, -1.0])
    matrix[:3, 3] = [centre[0], centre[1], centre[2] + distance]
    return matrix


class _AlwaysMeasurable:
    """Sensor stand-in: every point is measurable (occlusion tested separately)."""

    def is_measurable(self, _point, _normal, _pose, _profile):
        return SimpleNamespace(measurable=True, quality=1.0, reason="ok")

    def params(self):
        return SimpleNamespace(
            fov_width_deg=40.0,
            fov_height_deg=30.0,
            working_distance_mm=400.0,
            dof_min_mm=200.0,
            dof_max_mm=800.0,
            frame_width_mm=300.0,
            frame_height_mm=200.0,
        )


# ---------------------------------------------------------------------------
# Sensor geometry
# ---------------------------------------------------------------------------
def test_sensor_geometry_reproduces_the_kernel_rectangular_fov():
    params = _AlwaysMeasurable().params()
    geometry = sc.sensor_geometry(params)
    assert geometry is not None
    fx, fy, cx, cy = geometry.intrinsics(240, 160)
    assert fx > 0 and fy > 0
    # A point exactly on the horizontal FOV edge must land on the image border.
    # The probe is placed ``depth`` in *front* of the sensor: the sensor measures
    # along local +Z, which points at the z = 0 plane for this pose.
    depth = 400.0
    half_w = depth * np.tan(np.radians(40.0) / 2.0)
    u, _v, d = sc.project(
        np.array([[half_w, 0.0, 400.0 - depth]]), _look_down(400.0), geometry, 240, 160
    )
    assert d[0] == pytest.approx(depth)
    assert u[0] == pytest.approx(2 * cx, abs=0.5)
    # ... and one millimetre inside that edge is inside the image, not outside.
    u_in, _v_in, _d_in = sc.project(
        np.array([[half_w - 1.0, 0.0, 0.0]]), _look_down(400.0), geometry, 240, 160
    )
    assert 0.0 <= u_in[0] < 2 * cx


def test_sensor_geometry_derives_fov_for_a_frame_based_head():
    """The multi-line head publishes a frame size, not an FOV."""
    params = SimpleNamespace(
        fov_width_deg=None,
        fov_height_deg=None,
        working_distance_mm=500.0,
        dof_min_mm=400.0,
        dof_max_mm=600.0,
        frame_width_mm=500.0,
        frame_height_mm=300.0,
    )
    geometry = sc.sensor_geometry(params)
    assert geometry is not None
    assert geometry.fov_width_deg == pytest.approx(53.13, abs=0.05)
    assert geometry.fov_height_deg == pytest.approx(33.40, abs=0.05)


def test_sensor_geometry_is_unavailable_without_a_working_distance():
    params = SimpleNamespace(
        fov_width_deg=None,
        fov_height_deg=None,
        working_distance_mm=None,
        dof_min_mm=None,
        dof_max_mm=None,
        frame_width_mm=610.0,
        frame_height_mm=640.0,
    )
    assert sc.sensor_geometry(params) is None


# ---------------------------------------------------------------------------
# Sampling strategy
# ---------------------------------------------------------------------------
def test_a_coarse_mesh_is_subdivided_so_the_boundary_is_visible():
    vertices, triangles = _box(200.0)
    probes = sc.build_probe_set(vertices, triangles)
    assert probes.mode == "subdivided"
    assert probes.size >= sc.MIN_SAMPLES
    display_vertices, display_triangles = probes.display_mesh()
    # Subdivision must not move the surface, only add vertices to it.
    assert len(display_vertices) == probes.size
    assert len(display_triangles) > len(triangles)
    assert np.allclose(
        np.asarray(display_vertices, dtype=float).min(axis=0),
        np.asarray(vertices, dtype=float).min(axis=0),
    )


def test_a_dense_mesh_is_probed_at_its_own_vertices():
    vertices, triangles = _box(200.0)
    refined, refined_tris, parents = vertices, triangles, np.arange(len(triangles))
    while len(refined) < sc.MIN_SAMPLES:
        refined, refined_tris, parents = sc._subdivide_once(refined, refined_tris, parents)
    probes = sc.build_probe_set(refined, refined_tris)
    assert probes.mode == "vertex"
    assert probes.size == len(refined)
    display_vertices, _ = probes.display_mesh()
    assert display_vertices.shape == (len(refined), 3)


def _face_normals(vertices, triangles) -> np.ndarray:
    points = np.asarray(vertices, dtype=float)
    faces = np.asarray(triangles, dtype=int)
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    normal = np.cross(b - a, c - a)
    return normal / np.linalg.norm(normal, axis=1)[:, None]


def _edge_multiplicities(triangles) -> np.ndarray:
    faces = np.asarray(triangles, dtype=int)
    edges = np.sort(
        np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1
    )
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return counts


def test_welding_merges_unshared_stl_corners_without_moving_the_surface():
    vertices, triangles = _box(200.0)
    welded, welded_tris = sc._weld_mesh(vertices, triangles)
    assert len(welded) == 8
    assert len(welded_tris) == len(triangles)
    assert sc.face_areas(welded, welded_tris).sum() == pytest.approx(6 * 200.0 ** 2)
    # The closed box stays closed: every edge is shared by exactly two faces.
    assert np.all(_edge_multiplicities(welded_tris) == 2)


def test_surface_refinement_keeps_area_winding_and_watertightness():
    vertices, triangles = _box(200.0)
    welded, welded_tris = sc._weld_mesh(vertices, triangles)
    target_edge = 20.0
    refined, refined_tris, parents = sc._refine_display_mesh(
        welded, welded_tris,
        target_edge=target_edge, min_vertices=0, max_vertices=12000,
    )
    assert len(refined) > len(welded)
    areas = sc.face_areas(refined, refined_tris)
    # Every face is below the target area and the surface did not move.
    assert areas.max() <= 0.4330127018922193 * target_edge ** 2 + 1e-9
    assert areas.sum() == pytest.approx(sc.face_areas(welded, welded_tris).sum())
    # Each sub-triangle inherits its parent's outward winding (no flipped faces).
    parent_normals = _face_normals(welded, welded_tris)[parents]
    dots = np.einsum("ij,ij->i", parent_normals, _face_normals(refined, refined_tris))
    assert dots.min() == pytest.approx(1.0)
    # Shared edges get one midpoint, so no T-junctions open a closed mesh.
    assert np.all(_edge_multiplicities(refined_tris) == 2)
    assert int(refined_tris.max()) == len(refined) - 1


def test_surface_refinement_stops_at_its_vertex_budget():
    vertices, triangles = _box(200.0)
    welded, welded_tris = sc._weld_mesh(vertices, triangles)
    refined, refined_tris, _ = sc._refine_display_mesh(
        welded, welded_tris,
        target_edge=1.0, min_vertices=0, max_vertices=60,
    )
    assert len(refined) <= 60
    assert len(refined) > len(welded)
    assert int(refined_tris.max()) < len(refined)
    assert sc.face_areas(refined, refined_tris).sum() == pytest.approx(
        sc.face_areas(welded, welded_tris).sum()
    )


def test_the_display_probe_set_welds_and_refines_unshared_stl_triangles():
    vertices, triangles = _box(200.0)
    probes = sc.build_probe_set(vertices, triangles, refine_surface=True)
    assert probes.mode == "subdivided"
    assert probes.size <= sc.REFINE_MAX_VERTICES
    display_vertices, display_triangles = probes.display_mesh()
    assert display_vertices.shape == probes.points.shape
    assert len(display_triangles) > len(triangles)
    # Welded + refined: the display mesh is closed (no cracks from STL corners).
    assert np.all(_edge_multiplicities(display_triangles) == 2)
    assert sc.face_areas(display_vertices, display_triangles).sum() == pytest.approx(
        6 * 200.0 ** 2
    )


def test_an_oversized_mesh_is_strided_not_evaluated_in_full():
    grid = 120  # 14400 vertices
    xs, ys = np.meshgrid(np.arange(grid, dtype=float), np.arange(grid, dtype=float))
    vertices = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(grid * grid)])
    triangles = []
    for row in range(grid - 1):
        for column in range(grid - 1):
            a = row * grid + column
            triangles += [[a, a + 1, a + grid], [a + 1, a + grid + 1, a + grid]]
    probes = sc.build_probe_set(vertices, np.asarray(triangles), max_samples=2000)
    assert probes.mode == "strided"
    assert probes.size <= 2000
    assert probes.size > 1000
    # The stride must cover the whole part, not just the first block of indices.
    assert probes.probe_indices.min() == 0
    assert probes.probe_indices.max() > len(vertices) * 0.9


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------
def test_a_surface_facing_away_from_the_sensor_is_never_measurable():
    """The kernel's incidence test uses |cos|, so back faces need their own cull."""
    vertices, triangles = _box(200.0)
    probes = sc.build_probe_set(vertices, triangles)
    result = sc.evaluate_coverage(
        probes, vertices, triangles, _AlwaysMeasurable(), None, None,
        sensor_pose_matrix=_look_down(400.0, centre=(0.0, 0.0, 100.0)),
    )
    # sanity: without a pose the overlay refuses to lie
    assert result.available is False

    class _Pose:
        pass

    result = sc.evaluate_coverage(
        probes, vertices, triangles, _AlwaysMeasurable(), _Pose(), None,
        sensor_pose_matrix=_look_down(400.0, centre=(0.0, 0.0, 100.0)),
    )
    assert result.available is True
    assert result.reasons.get("occluded", 0) > 0
    points = sc._as_vertices(probes.points)
    bottom = points[:, 2] < 1e-6
    assert bottom.any()
    assert not result.coverage[bottom].any(), "the face pointing away must be culled"
    # Seen from directly above the centre, only the top face survives: the four
    # side faces are edge-on back faces and the bottom one points downwards.
    assert result.ratio == pytest.approx(1.0 / 6.0, abs=0.02)


def test_a_plate_in_front_marks_the_samples_behind_it_occluded():
    vertices, triangles = _plane(200.0)
    probes = sc.build_probe_set(vertices, triangles)
    matrix = _look_down(600.0)

    class _Pose:
        pass

    clear = sc.evaluate_coverage(
        probes, vertices, triangles, _AlwaysMeasurable(), _Pose(), None,
        sensor_pose_matrix=matrix, depth_occlusion=True,
    )
    wall_vertices = [[-150.0, -150.0, 400.0], [150.0, -150.0, 400.0],
                     [150.0, 150.0, 400.0], [-150.0, 150.0, 400.0]]
    wall_triangles = [[0, 1, 2], [0, 2, 3]]
    blocked = sc.evaluate_coverage(
        probes, vertices, triangles, _AlwaysMeasurable(), _Pose(), None,
        occluders=[(wall_vertices, wall_triangles)],
        sensor_pose_matrix=matrix, depth_occlusion=True,
    )
    assert clear.ratio > 0.9
    assert blocked.ratio == 0.0
    assert blocked.reasons.get("occluded", 0) == blocked.total


def test_the_percentage_is_area_weighted_not_sample_weighted():
    """A finely meshed patch must not dominate a coarse flat face."""
    big_vertices, big_triangles = _plane(400.0, z=0.0)  # 160000 mm^2, 4 corners
    # A 20 x 20 mm face 600 mm up -- far outside the measurement volume -- but
    # meshed finely on purpose so it carries most of the *samples*.
    side, grid = 20.0, 21
    xs, ys = np.meshgrid(
        np.linspace(-side / 2.0, side / 2.0, grid), np.linspace(-side / 2.0, side / 2.0, grid)
    )
    small_vertices = np.column_stack([xs.ravel(), ys.ravel(), np.full(grid * grid, 600.0)])
    small_triangles = []
    for row in range(grid - 1):
        for column in range(grid - 1):
            a = row * grid + column
            small_triangles += [[a, a + 1, a + grid], [a + 1, a + grid + 1, a + grid]]

    vertices = np.vstack([np.asarray(big_vertices, dtype=float), small_vertices])
    triangles = np.vstack(
        [np.asarray(big_triangles, dtype=int), np.asarray(small_triangles, dtype=int) + 4]
    )
    probes = sc.build_probe_set(vertices, triangles, min_samples=1)
    assert probes.mode == "vertex"
    # Sanity: counting samples instead of area would report almost nothing.
    assert 4.0 / probes.size < 0.05

    class _Pose:
        pass

    class _AboveOnly:
        """Measurable only on the large z = 0 face."""

        def is_measurable(self, point, _normal, _pose, _profile):
            ok = float(point[2]) < 1.0
            return SimpleNamespace(measurable=ok, quality=1.0, reason="ok" if ok else "no")

        def params(self):
            return _AlwaysMeasurable().params()

    result = sc.evaluate_coverage(
        probes, vertices, triangles, _AboveOnly(), _Pose(), None,
        sensor_pose_matrix=_look_down(400.0), occlusion=False,
    )
    surface = sc.face_areas(vertices, triangles)
    expected = surface[:2].sum() / surface.sum()
    assert result.ratio == pytest.approx(expected, abs=0.02)
    assert result.ratio > 0.9, "the two big covered faces outweigh the small ones"
    assert result.covered < result.total / 2, "most samples live on the tiny face"


def test_colours_run_from_slate_to_amber():
    colors = sc.vertex_colors(np.array([0.0, 1.0]))
    assert np.allclose(colors[0], sc.COLOR_UNSCANNABLE)
    assert np.allclose(colors[1], sc.COLOR_SCANNABLE)
    assert colors[1][0] > colors[1][1] > colors[1][2], "the highlight must read as amber"


# ---------------------------------------------------------------------------
# Session helper
# ---------------------------------------------------------------------------
def test_a_session_without_configuration_reports_why_it_cannot_run():
    overlay = sc.ScanOverlay("", "")
    overlay.set_geometry(*_plane())
    result = overlay.update(_look_down(400.0))
    assert result.available is False
    assert "不可用" in result.summary()
    assert overlay.available is False


def test_the_same_pose_is_evaluated_once():
    inspect_core = pytest.importorskip("inspect_core")
    root = Path(__file__).resolve().parents[1]
    sensors = (root / "configs" / "sensors.json").read_text(encoding="utf-8-sig")
    fidelity = (root / "configs" / "fidelity.json").read_text(encoding="utf-8-sig")
    overlay = sc.ScanOverlay(sensors, fidelity, "mid")
    assert inspect_core is not None
    overlay.set_geometry(*_plane(300.0))
    matrix = _look_down(400.0)

    first = overlay.update(matrix)
    assert first.available is True
    assert first.total > 0
    assert overlay.update(matrix) is first, "an unchanged pose must not re-evaluate"
    moved = matrix.copy()
    moved[0, 3] += 5.0
    assert overlay.update(moved) is not first


def test_area_sensor_prefilter_matches_per_point_kernel_verdicts():
    """The vectorised depth/FOV pre-cull must decide exactly like the kernel.

    A single station keeps only ~9% of visible samples inside its DOF and
    rectangular FOV; rejecting the rest in numpy is what keeps the finer
    display mesh fast.  It is only legitimate if the counts and reasons are
    identical to calling ``is_measurable`` point by point, which is the
    authority this test pins.
    """
    pytest.importorskip("inspect_core")
    root = Path(__file__).resolve().parents[1]
    sensors = (root / "configs" / "sensors.json").read_text(encoding="utf-8-sig")
    fidelity = (root / "configs" / "fidelity.json").read_text(encoding="utf-8-sig")
    overlay = sc.ScanOverlay(sensors, fidelity, "mid")
    overlay.set_geometry(*_plane(300.0))
    matrix = _look_down(400.0)
    result = overlay.update(matrix)
    assert result.available is True

    sensor = overlay._sensor
    pose = overlay._core.pose_from_matrix(matrix)
    profile = overlay._resolve_geometric_profile() or overlay._profile
    probes = overlay.probes
    points = probes.points
    normals = probes.normals
    origin = matrix[:3, 3]
    facing = np.einsum("ij,ij->i", normals, origin[None, :] - points)
    visible = np.nonzero(facing > 0.0)[0]
    expected_reasons: dict[str, int] = {}
    expected_covered = 0
    for index in visible:
        verdict = sensor.is_measurable(
            points[index], normals[index], pose, profile
        )
        if bool(verdict.measurable):
            expected_covered += 1
        else:
            reason = str(verdict.reason)
            expected_reasons[reason] = expected_reasons.get(reason, 0) + 1
    hidden = int(probes.size - visible.size)
    if hidden:
        expected_reasons["occluded"] = hidden
    assert result.covered == expected_covered
    assert result.reasons == expected_reasons
    # The pre-cull must actually fire on this fixture or the comparison above
    # would be vacuous.
    assert result.reasons.get("out_of_fov", 0) > 0


# ---------------------------------------------------------------------------
# Workspace wiring
# ---------------------------------------------------------------------------
class _StubOverlay:
    """Records how often the workspace asks for a new evaluation."""

    available = True
    refine_useful = True

    def __init__(self):
        self.calls = []
        self.last_result = None

    @property
    def geometry_ready(self):
        return True

    def update(self, _frame, *, depth_occlusion=False, force=False):
        self.calls.append(bool(depth_occlusion))
        self.last_result = sc.ScanResult(
            coverage=np.zeros(4), ratio=0.5, covered=2, total=4, available=True
        )
        return self.last_result

    def display_mesh(self):
        vertices, _ = _plane(100.0)
        return np.asarray(vertices, dtype=float), np.zeros((0, 3), dtype=int)


def _scan_workspace():
    ws = _workspace()
    ws._scan = _StubOverlay()
    ws._scan_mesh = None
    ws._scan_mesh_key = (0, 0)
    ws._scan_result = None
    ws._scan_last_tick = 0.0
    ws._scan_last_pose = None
    ws._scan_refined_pose = None
    ws._scan_last_detail = ""
    ws._imported_geometry = None
    ws.payload = {"link_frames": [[[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]]}
    ws._scan_dirty = False
    return ws


def _move_tool(ws, offset: float) -> None:
    """Puts the tool ``offset`` mm along world X so the pose key changes."""
    matrix = np.eye(4)
    matrix[0, 3] = float(offset)
    ws.payload["link_frames"] = [matrix.tolist()]


def test_the_overlay_is_evaluated_when_the_pose_moves_and_throttled_when_it_does_not():
    ws = _scan_workspace()
    ws._update_scan_overlay(now=10.0)
    assert ws._scan.calls == [False], "the first pose must be evaluated once"
    # Same pose, still inside the throttle window: nothing new.
    ws._update_scan_overlay(now=10.01)
    assert ws._scan.calls == [False]
    # Same pose but not settled yet: the ~110 ms exact pass still waits, or a
    # slow drag would alternate 10 ms and 110 ms frames.
    ws._update_scan_overlay(now=10.1)
    assert ws._scan.calls == [False], "a stopped pose must settle before the exact pass"
    # Settled: the exact occlusion pass runs, exactly once.
    ws._update_scan_overlay(now=11.0)
    assert ws._scan.calls == [False, True]
    ws._update_scan_overlay(now=12.0)
    assert ws._scan.calls == [False, True], "a settled pose is not refined twice"


def test_a_moving_pose_is_evaluated_at_most_once_per_window():
    ws = _scan_workspace()
    ws._update_scan_overlay(now=10.0)
    for step in range(1, 4):
        _move_tool(ws, 0.5 * step)
        ws._update_scan_overlay(now=10.0 + 0.005 * step)
    assert ws._scan.calls == [False], "sub-window motion keeps the previous colours"
    _move_tool(ws, 9.0)
    ws._update_scan_overlay(now=10.5)
    assert ws._scan.calls == [False, False], "a move past the window re-evaluates fast"


def test_switching_the_layer_off_stops_the_work():
    ws = _scan_workspace()
    studio_state.apply_action(
        ws.state, {"kind": "layer", "name": "scan_coverage", "value": False}
    )
    assert ws._update_scan_overlay(now=10.0) is False
    assert ws._scan.calls == []
    assert ws._scan_percent_text() == "关"
    studio_state.apply_action(
        ws.state, {"kind": "layer", "name": "scan_coverage", "value": True}
    )
    assert ws._scan_active() is True


def test_the_status_bar_reports_the_surface_share():
    ws = _scan_workspace()
    assert ws._scan_percent_text() == "—"
    ws._scan_result = sc.ScanResult(
        coverage=np.zeros(3), ratio=0.426, covered=20, total=47, available=True
    )
    assert ws._scan_percent_text() == "42.6%"
    ws._scan_result = sc.ScanResult(coverage=np.zeros(0), available=False, detail="缺少参数")
    assert ws._scan_percent_text() == "不可用"


def test_a_rejected_pose_never_paints_colours():
    """An unavailable result must leave the previous colours alone."""
    ws = _scan_workspace()
    ws._scan = _StubOverlay()
    ws._apply_scan_colors(
        sc.ScanResult(coverage=np.zeros(0), available=False, detail="x")
    )
    # display_mesh() has no triangles here, so the guard must not raise.
    assert ws._scan_mesh is None


def test_the_scan_layer_is_registered_in_the_tree_and_the_view_tab():
    assert "scan_coverage" in studio_state.StudioState().layers
    assert ("scene_scan_cover", "可扫描区域 (Scan Coverage)", "scan_coverage") in (
        studio_state.SCENE_TREE
    )
    ws = _workspace()
    ws._build_view_tab()
    # 场景树是图层开关唯一入口：视图页构建后不得出现任何 layer_chk_*；
    # 树内 tree_chk_* 的注册契约由 test_t15 的回调清单钉住。
    assert not any(
        str(tag).startswith("layer_chk_") for tag in ws.dpg.callbacks
    )
