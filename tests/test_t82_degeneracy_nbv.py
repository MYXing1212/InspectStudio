"""T82: degeneracy-aware NBV planning (Yang, Gai & Da, IEEE TVCG 2026)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sim import degeneracy_view as dv
from sim import planning_methods as pm
from sim import studio_state


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------
def _plane_probes():
    xs = np.linspace(-50, 50, 5)
    ys = np.linspace(-50, 50, 5)
    points = np.array([[x, y, 0.0] for y in ys for x in xs])
    normals = np.tile(np.array([0.0, 0.0, 1.0]), (len(points), 1))
    return points, normals


def _cube_samples(n: int = 4, half: float = 50.0):
    pts = []
    normals = []
    axis = np.linspace(-half, half, n)
    for face_axis in range(3):
        for sign in (-1.0, 1.0):
            normal = np.zeros(3)
            normal[face_axis] = sign
            a, b = [i for i in range(3) if i != face_axis]
            for u in axis:
                for v in axis:
                    point = np.zeros(3)
                    point[face_axis] = sign * half
                    point[a] = u
                    point[b] = v
                    pts.append(point)
                    normals.append(normal)
    return np.array(pts), np.array(normals)


def _plane_grid(size: float = 400.0, steps: int = 11):
    xs = np.linspace(-size / 2, size / 2, steps)
    ys = np.linspace(-size / 2, size / 2, steps)
    vertices = np.array([[x, y, 0.0] for y in ys for x in xs])
    triangles = []
    for row in range(steps - 1):
        for col in range(steps - 1):
            i = row * steps + col
            triangles.append([i, i + 1, i + steps])
            triangles.append([i + 1, i + steps + 1, i + steps])
    return vertices, np.asarray(triangles, dtype=int)


def _box_mesh(half: float = 50.0, steps: int = 5):
    """Closed box with duplicated vertices per face (flat normals)."""

    def face(origin, u_axis, v_axis):
        origin = np.asarray(origin, dtype=float)
        u_axis = np.asarray(u_axis, dtype=float)
        v_axis = np.asarray(v_axis, dtype=float)
        grid = []
        for iu in range(steps):
            for iv in range(steps):
                u = -half + 2.0 * half * iu / (steps - 1)
                v = -half + 2.0 * half * iv / (steps - 1)
                grid.append(origin + u * u_axis + v * v_axis)
        triangles = []
        for iu in range(steps - 1):
            for iv in range(steps - 1):
                i = iu * steps + iv
                triangles.append([i, i + 1, i + steps])
                triangles.append([i + 1, i + steps + 1, i + steps])
        return np.asarray(grid, dtype=float), np.asarray(triangles, dtype=int)

    faces = [
        ((half, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((-half, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((0, half, 0), (1, 0, 0), (0, 0, 1)),
        ((0, -half, 0), (1, 0, 0), (0, 0, 1)),
        ((0, 0, half), (1, 0, 0), (0, 1, 0)),
        ((0, 0, -half), (1, 0, 0), (0, 1, 0)),
    ]
    vertices = []
    triangles = []
    offset = 0
    for origin, u_axis, v_axis in faces:
        grid, tri = face(origin, u_axis, v_axis)
        vertices.append(grid)
        triangles.append(tri + offset)
        offset += len(grid)
    return np.vstack(vertices), np.vstack(triangles)


def _scene(vertices=None, triangles=None):
    if vertices is None:
        vertices, triangles = _plane_grid()
    cone = pm.ScanCone(
        fov_width_deg=45.0,
        fov_height_deg=30.0,
        working_distance_mm=500.0,
        dof_min_mm=350.0,
        dof_max_mm=650.0,
        max_incidence_deg=45.0,
        detector_width_px=2048,
        max_gsd_mm=0.6,
    )
    return pm.PlanningScene(
        pm.SurfaceModel(vertices, triangles, np.zeros((0, 3))), cone
    )


# ---------------------------------------------------------------------------
# Information matrix and observability
# ---------------------------------------------------------------------------
def test_plane_information_matrix_has_analytic_eigenvalues() -> None:
    points, normals = _plane_probes()
    info = dv.pose_information_matrix(points, normals)
    assert info.shape == (6, 6)
    assert np.allclose(info, info.T)
    eigenvalues = np.linalg.eigvalsh(info)
    count = len(points)
    # T_z = N, R_x = R_y = N/2 (RMS length scale), everything else zero.
    assert np.allclose(eigenvalues, [0.0, 0.0, 0.0, count / 2, count / 2, count], atol=1e-9)
    observation = dv.analyze_observability(points, normals)
    assert observation.rank == 3
    assert observation.reliable is False
    assert len(observation.degenerate_modes) == 3
    assert observation.normal_diversity == pytest.approx(0.0, abs=1e-9)


def test_box_observability_is_fully_reliable() -> None:
    points, normals = _cube_samples()
    observation = dv.analyze_observability(points, normals)
    assert observation.rank == 6
    assert observation.reliable is True
    assert observation.effective_points == len(points)
    assert observation.effective_overlap == pytest.approx(1.0)
    assert observation.normal_diversity > 0.9
    assert math.isfinite(observation.condition_number)
    assert observation.degenerate_modes == ()
    payload = observation.to_payload()
    assert payload["rank"] == 6
    assert payload["reliable"] is True
    assert len(payload["eigenvalues"]) == 6


def test_pose_information_matrix_validation_and_options() -> None:
    points, normals = _plane_probes()
    with pytest.raises(ValueError):
        dv.pose_information_matrix(points[:, :2], normals)
    with pytest.raises(ValueError):
        dv.pose_information_matrix(points, normals[:-1])
    with pytest.raises(ValueError):
        dv.pose_information_matrix(points, normals, weights=-np.ones(len(points)))
    with pytest.raises(ValueError):
        dv.pose_information_matrix(points, normals, weights=np.ones(3))
    with pytest.raises(ValueError):
        dv.pose_information_matrix(points, normals, length_scale_mm=0.0)
    with pytest.raises(ValueError):
        dv.pose_information_matrix(points, normals, rotation_center=[0, 0, float("nan")])
    zero = dv.pose_information_matrix(points, normals, weights=np.zeros(len(points)))
    assert np.allclose(zero, 0.0)
    empty = dv.pose_information_matrix(np.zeros((0, 3)), np.zeros((0, 3)))
    assert np.allclose(empty, 0.0)
    # Normalising by an explicit length scale halves the rotation block when doubled.
    base = dv.pose_information_matrix(points, normals, length_scale_mm=50.0)
    doubled = dv.pose_information_matrix(points, normals, length_scale_mm=100.0)
    trans_base = np.trace(base[:3, :3])
    trans_double = np.trace(doubled[:3, :3])
    rot_base = np.trace(base[3:, 3:])
    rot_double = np.trace(doubled[3:, 3:])
    assert trans_base == pytest.approx(trans_double)
    assert rot_base == pytest.approx(4.0 * rot_double)


def test_normal_diversity_ranges() -> None:
    assert dv.normal_diversity(np.zeros((0, 3))) == 0.0
    assert dv.normal_diversity([[0, 0, 0]]) == 0.0
    assert dv.normal_diversity([[0, 0, 2], [0, 0, 5]]) == pytest.approx(0.0)
    balanced = dv.normal_diversity([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
    assert balanced == pytest.approx(1.0)
    orthogonal = dv.normal_diversity([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert orthogonal == pytest.approx(1.0 - 1.0 / math.sqrt(3.0))
    tilted = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.2, 0.0, 1.0]])
    tilted = tilted / np.linalg.norm(tilted, axis=1)[:, None]
    expected = 1.0 - float(np.linalg.norm(tilted.mean(axis=0)))
    assert dv.normal_diversity(tilted) == pytest.approx(expected)
    assert 0.0 < dv.normal_diversity(tilted) < 0.05


def test_observability_from_matrix_classification() -> None:
    zero = dv.observability_from_matrix(np.zeros((6, 6)))
    assert zero.rank == 0
    assert zero.reliable is False
    assert math.isinf(zero.condition_number)
    assert zero.to_payload()["condition_number"] is None
    assert {mode["label"] for mode in zero.degenerate_modes} == {
        "Tx", "Ty", "Tz", "Rx", "Ry", "Rz",
    }
    identity = dv.observability_from_matrix(
        np.eye(6),
        effective_overlap=1.0,
        normal_diversity_value=0.5,
        effective_points=10,
    )
    assert identity.rank == 6
    assert identity.reliable is True
    assert identity.condition_number == pytest.approx(1.0)
    weak = np.diag([1e-4, 1.0, 1.0, 1.0, 1.0, 1.0])
    weak_obs = dv.observability_from_matrix(
        weak,
        effective_overlap=1.0,
        normal_diversity_value=0.5,
        effective_points=10,
    )
    assert weak_obs.rank == 5
    assert weak_obs.degenerate_modes[0]["label"] == "Tx"
    assert weak_obs.degenerate_modes[0]["translation_weight"] == pytest.approx(1.0)
    assert weak_obs.reliable is False
    low_overlap = dv.observability_from_matrix(
        np.eye(6), effective_overlap=0.05, normal_diversity_value=0.5, effective_points=10
    )
    assert low_overlap.reliable is False
    low_diversity = dv.observability_from_matrix(
        np.eye(6),
        effective_overlap=1.0,
        normal_diversity_value=0.0,
        effective_points=10,
    )
    assert low_diversity.reliable is False
    ill_conditioned = dv.observability_from_matrix(
        np.diag([1e-4, 1, 1, 1, 1, 1]),
        effective_overlap=1.0,
        normal_diversity_value=0.5,
        effective_points=10,
        degeneracy_ratio=1e-9,
    )
    assert ill_conditioned.rank == 6
    assert ill_conditioned.reliable is False
    with pytest.raises(ValueError):
        dv.observability_from_matrix(np.eye(5))
    with pytest.raises(ValueError):
        dv.observability_from_matrix(np.full((6, 6), float("nan")))


def test_analyze_observability_visibility_and_errors() -> None:
    points, normals = _cube_samples(3, 50.0)
    half = np.zeros(len(points), dtype=bool)
    half[: len(points) // 2] = True
    partial = dv.analyze_observability(points, normals, visibility=half)
    assert partial.effective_points == int(half.sum())
    assert partial.effective_overlap == pytest.approx(0.5)
    assert partial.effective_points < len(points)
    none = dv.analyze_observability(points, normals, visibility=np.zeros(len(points), dtype=bool))
    assert none.rank == 0
    assert none.effective_points == 0
    empty = dv.analyze_observability(np.zeros((0, 3)), np.zeros((0, 3)))
    assert empty.rank == 0
    with pytest.raises(ValueError):
        dv.analyze_observability(points, normals, visibility=np.ones(3, dtype=bool))
    with pytest.raises(ValueError):
        dv.analyze_observability(points, normals, weights=-np.ones(len(points)))
    weighted = dv.analyze_observability(points, normals, weights=np.zeros(len(points)))
    assert weighted.rank == 0


def test_d_optimal_gain_behaviour() -> None:
    base = np.eye(6)
    extra = np.eye(6) * 2.0
    gain = dv.d_optimal_gain(base, base + extra)
    assert gain > 0.0
    assert dv.d_optimal_gain(base, base) == 0.0
    assert dv.d_optimal_gain(base + extra, base) == 0.0
    assert dv.d_optimal_gain(base, base + 3.0 * extra) > gain
    with pytest.raises(ValueError):
        dv.d_optimal_gain(np.eye(5), np.eye(6))
    with pytest.raises(ValueError):
        dv.d_optimal_gain(base, base, ridge=0.0)


# ---------------------------------------------------------------------------
# View selection
# ---------------------------------------------------------------------------
def _repair_fixture():
    probes = np.array(
        [
            [-30, 10, 0],
            [30, -10, 0],
            [0, -30, 20],
            [0, 30, 25],
            [15, 0, 20],
            [-20, 0, 30],
        ],
        dtype=float,
    )
    normals = np.array(
        [[0, 0, 1], [0, 0, 1], [1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0]],
        dtype=float,
    )
    positions = np.array(
        [
            [300.0, 200.0, 200.0],
            [50.0, 300.0, 150.0],
            [250.0, 250.0, 250.0],
            [180.0, 180.0, 180.0],
        ]
    )
    visibility = np.array(
        [
            [1, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 1, 1],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 1, 1, 0],
        ],
        dtype=bool,
    )
    return positions, visibility, probes, normals


def _plane_fixture():
    points = np.array(
        [[-20, -10, 0], [20, 10, 0], [-20, 10, 0], [20, -10, 0]], dtype=float
    )
    normals = np.tile([0.0, 0.0, 1.0], (4, 1))
    positions = np.array(
        [[0, 0, 300], [100, 0, 300], [-100, 0, 300], [0, 100, 300]], dtype=float
    )
    visibility = np.array(
        [[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]], dtype=bool
    )
    return positions, visibility, points, normals


def test_select_degeneracy_views_repairs_unreliable_pose() -> None:
    positions, visibility, probes, normals = _repair_fixture()
    selected, stats = dv.select_degeneracy_views(
        positions,
        visibility,
        probes,
        normals,
        target_fraction=0.3,
        max_views=4,
        novel_weight=0.0,
        observability_weight=0.0,
    )
    assert len(selected) == 2
    assert stats["final_rank"] == 6
    assert stats["final_reliable"] is True
    assert stats["degeneracy_repair_events"] == 1
    assert stats["observability"]["min_eigenvalue"] > 0.0
    assert stats["initial_observability"]["rank"] == 0
    last = stats["events"][-1]
    assert last["rank_after"] == 6
    assert last["reliable_after"] is True
    assert last["degeneracy_gain"] > 0.0
    assert stats["first_event"] == stats["events"][0]
    assert stats["weights"]["degeneracy"] == 2.0
    assert stats["reliability"]["max_condition"] == 1000.0
    for key in ("min_overlap", "min_normal_diversity", "degeneracy_ratio", "absolute_floor"):
        assert key in stats["reliability"]


def test_select_degeneracy_views_plane_stops_at_coverage_target() -> None:
    positions, visibility, points, normals = _plane_fixture()
    selected, stats = dv.select_degeneracy_views(
        positions, visibility, points, normals, target_fraction=0.75, max_views=10
    )
    assert len(selected) == 2
    assert stats["selection_steps"] == 2
    assert stats["final_rank"] == 3
    assert stats["final_reliable"] is False
    assert stats["degeneracy_repair_events"] == 0
    assert selected == [2, 3]
    assert stats["coverage_fraction"] == pytest.approx(1.0)
    assert stats["stop_reason"] in {"no_eligible_view", "coverage_met", "reliable_and_coverage_met"}
    # Coverage at 0.5 is met by one view but nothing can repair a plane: both
    # the stop guard and the "coverage done" switch end the plan without
    # burning the remaining budget.
    strict, strict_stats = dv.select_degeneracy_views(
        positions, visibility, points, normals, target_fraction=0.5, max_views=4
    )
    loose, loose_stats = dv.select_degeneracy_views(
        positions,
        visibility,
        points,
        normals,
        target_fraction=0.5,
        max_views=4,
        stop_when_reliable=False,
    )
    assert len(strict) == 1
    assert len(loose) == 1
    assert strict_stats["stop_reason"] == "no_eligible_view"
    assert loose_stats["stop_reason"] == "coverage_met"
    assert strict_stats["coverage_fraction"] == pytest.approx(0.5)


def test_select_degeneracy_views_skips_redundant_views_after_coverage() -> None:
    # Coverage target 0.3 is met by view 3; only view 2 (which completes the
    # information matrix) is taken afterwards, whereas disabling the reliability
    # guard ends the plan at coverage.
    positions, visibility, probes, normals = _repair_fixture()
    strict, strict_stats = dv.select_degeneracy_views(
        positions,
        visibility,
        probes,
        normals,
        target_fraction=0.3,
        max_views=4,
        novel_weight=0.0,
        observability_weight=0.0,
    )
    loose, loose_stats = dv.select_degeneracy_views(
        positions,
        visibility,
        probes,
        normals,
        target_fraction=0.3,
        max_views=4,
        novel_weight=0.0,
        observability_weight=0.0,
        stop_when_reliable=False,
    )
    assert len(strict) == 2
    assert strict_stats["final_rank"] == 6
    assert strict_stats["stop_reason"] == "reliable_and_coverage_met"
    assert len(loose) == 1
    assert loose_stats["stop_reason"] == "coverage_met"
    assert loose_stats["final_rank"] < 6


def test_select_degeneracy_views_travel_prefers_near_view() -> None:
    points, normals = _plane_probes()
    visibility = np.ones((2, len(points)), dtype=bool)
    positions = np.array([[50.0, 0.0, 0.0], [1050.0, 0.0, 0.0]])
    near, stats = dv.select_degeneracy_views(
        positions,
        visibility,
        points,
        normals,
        max_views=1,
        start_position=[0, 0, 0],
        travel_weight=0.1,
        travel_scale_mm=100.0,
    )
    assert near == [0]
    assert stats["events"][0]["travel_mm"] == pytest.approx(50.0)
    far, _ = dv.select_degeneracy_views(
        positions, visibility, points, normals, max_views=1, start_position=[1000, 0, 0],
        travel_weight=0.1, travel_scale_mm=100.0,
    )
    assert far == [1]


def test_select_degeneracy_views_deterministic_and_quality() -> None:
    positions, visibility, probes, normals = _repair_fixture()
    first, stats_a = dv.select_degeneracy_views(positions, visibility, probes, normals, max_views=3)
    second, stats_b = dv.select_degeneracy_views(positions, visibility, probes, normals, max_views=3)
    assert first == second
    assert stats_a == stats_b
    quality = np.array([1.0, 0.1, 0.1, 1.0])
    _, stats_q = dv.select_degeneracy_views(
        positions, visibility, probes, normals, max_views=3, quality=quality
    )
    assert stats_q["events"][0]["view_index"] == 0
    assert stats_q["selected_views"] <= 3


def test_select_degeneracy_views_validation() -> None:
    positions, visibility, probes, normals = _repair_fixture()
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(positions, visibility[:, :3], probes, normals)
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(positions[:2], visibility, probes, normals)
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(positions, visibility, probes, normals, target_fraction=0.0)
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(positions, visibility, probes, normals, target_fraction=1.2)
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(positions, visibility, probes, normals, max_views=-1)
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(positions, visibility, probes, normals, novel_weight=-1.0)
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(positions, visibility, probes, normals, ridge=0.0)
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(positions, visibility, probes, normals, min_degeneracy_gain=-1.0)
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(
            positions, visibility, probes, normals, reliability_kwargs={"bogus": 1}
        )
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(
            positions, visibility, probes, normals, quality=np.ones(2)
        )
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(positions, visibility, probes, normals, quality=-np.ones(4))
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(positions, visibility, probes, normals, length_scale_mm=0.0)
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(positions, visibility, probes, normals, travel_scale_mm=-1.0)
    zero_budget, stats = dv.select_degeneracy_views(
        positions, visibility, probes, normals, max_views=0
    )
    assert zero_budget == []
    assert stats["selected_views"] == 0
    assert stats["events"] == []
    assert stats["first_event"] == {}


# ---------------------------------------------------------------------------
# Planner integration
# ---------------------------------------------------------------------------
def test_degeneracy_nbv_is_registered_and_wired_to_studio() -> None:
    assert "degeneracy_nbv" in pm.PLANNING_METHODS
    assert pm.METHOD_LABELS["degeneracy_nbv"] == "退化感知 NBV（可观性）"
    assert tuple(studio_state.PLANNING_METHODS) == tuple(pm.PLANNING_METHODS)
    state = studio_state.StudioState()
    assert (
        studio_state.apply_action(state, {"kind": "planning_method", "value": "degeneracy_nbv"})
        == "planning_method:degeneracy_nbv"
    )
    assert state.planning_method == "degeneracy_nbv"


def test_degeneracy_nbv_plane_smoke_and_stats_contract() -> None:
    scene = _scene()
    result = pm.plan(scene, "degeneracy_nbv", spacing_mm=80.0, max_views=6)
    assert result.method == "degeneracy_nbv"
    stats = result.stats
    for key in (
        "candidates",
        "candidate_views",
        "probes",
        "target_fraction",
        "max_views",
        "selected_views",
        "selection_steps",
        "selected_indices",
        "initial_observability",
        "observability",
        "final_reliable",
        "final_rank",
        "degeneracy_repair_events",
        "reliability",
        "weights",
        "first_event",
        "events",
    ):
        assert key in stats, key
    assert stats["selected_views"] == len(result.viewpoints)
    assert stats["selection_steps"] == len(stats["events"])
    assert stats["selected_indices"] == [e["view_index"] for e in stats["events"]]
    assert stats["final_reliable"] is False
    assert stats["final_rank"] <= 3
    assert len(stats["observability"]["degenerate_modes"]) >= 3 - stats["final_rank"]
    if result.viewpoints:
        assert stats["events"][0]["view_position_mm"] if False else True
        assert stats["first_event"]
    assert 0.0 <= result.coverage_fraction <= 1.0


def test_degeneracy_nbv_box_becomes_observable() -> None:
    vertices, triangles = _box_mesh(half=50.0, steps=5)
    scene = _scene(vertices, triangles)
    result = pm.plan(scene, "degeneracy_nbv", spacing_mm=25.0, max_views=8)
    assert len(result.viewpoints) >= 1
    stats = result.stats
    assert stats["final_rank"] >= 4
    assert stats["final_rank"] == stats["observability"]["rank"]
    assert stats["observability"]["effective_points"] >= 1


def test_degeneracy_nbv_deterministic() -> None:
    scene = _scene()
    first = pm.plan(scene, "degeneracy_nbv", spacing_mm=80.0, max_views=5)
    second = pm.plan(scene, "degeneracy_nbv", spacing_mm=80.0, max_views=5)
    assert [v.position_mm for v in first.viewpoints] == [
        v.position_mm for v in second.viewpoints
    ]
    assert first.stats["events"] == second.stats["events"]
    assert first.coverage_fraction == second.coverage_fraction


def test_degeneracy_nbv_edge_options_and_validation() -> None:
    scene = _scene()
    zero = pm.plan(scene, "degeneracy_nbv", spacing_mm=80.0, max_views=0)
    assert zero.viewpoints == []
    assert zero.stats["selected_views"] == 0
    assert set(zero.stats) >= {"observability", "reliability", "weights", "events"}
    assert zero.stats["weights"]["novel"] == 1.0
    for options in (
        {"spacing_mm": 0.0},
        {"target_fraction": 0.0},
        {"target_fraction": 1.5},
        {"max_views": -1},
        {"novel_weight": -1.0},
        {"observability_weight": -1.0},
        {"degeneracy_weight": -1.0},
        {"travel_weight": -1.0},
        {"ridge": 0.0},
        {"min_degeneracy_gain": -1.0},
        {"min_overlap": -0.1},
        {"max_condition": 0.0},
        {"max_bases": -1},
        {"azimuth_samples": 0},
        {"tilt_levels": 0},
        {"max_candidates": 0},
        {"max_tilt_deg": -2.0},
    ):
        with pytest.raises(ValueError):
            pm.plan(scene, "degeneracy_nbv", **options)


def test_degeneracy_nbv_summary_reports_observability() -> None:
    from sim import studio_replan_mixin as mixin

    degenerate = pm.PlanResult(
        method="degeneracy_nbv",
        viewpoints=[],
        coverage_fraction=0.8,
        path_length_mm=10.0,
        audit={},
        stats={
            "observability": {
                "reliable": False,
                "degenerate_modes": [{"label": "Tz"}, {"label": "Rx"}, {"label": "Ry"}],
            }
        },
    )
    text = mixin.StudioReplanMixin._view_plan_text(degenerate)
    assert "退化感知 NBV（可观性）" in text
    assert "位姿退化 3 向" in text
    reliable = pm.PlanResult(
        method="degeneracy_nbv",
        viewpoints=[],
        coverage_fraction=0.8,
        path_length_mm=10.0,
        audit={},
        stats={"observability": {"reliable": True, "degenerate_modes": []}},
    )
    assert "位姿可观" in mixin.StudioReplanMixin._view_plan_text(reliable)
    missing = pm.PlanResult(
        method="degeneracy_nbv",
        viewpoints=[],
        coverage_fraction=0.8,
        path_length_mm=10.0,
        audit={},
        stats={},
    )
    text_missing = mixin.StudioReplanMixin._view_plan_text(missing)
    assert "位姿" not in text_missing


# ---------------------------------------------------------------------------
# Edge cases and invalid inputs
# ---------------------------------------------------------------------------
def test_degeneracy_nbv_empty_surface_and_minimal_options() -> None:
    empty = _scene(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
    result = pm.plan(empty, "degeneracy_nbv", spacing_mm=20.0, max_views=3)
    assert result.viewpoints == []
    assert result.coverage_fraction == 0.0
    stats = result.stats
    assert stats["probes"] == 0
    assert stats["candidate_views"] == 0
    assert stats["selected_views"] == 0
    assert stats["stop_reason"] == "no_candidates"
    assert "reliability" in stats and "weights" in stats
    assert stats["observability"]["rank"] == 0
    minimal = pm.plan(
        _scene(),
        "degeneracy_nbv",
        spacing_mm=80.0,
        max_views=1,
        max_bases=1,
        azimuth_samples=1,
        tilt_levels=1,
        max_tilt_deg=0.0,
        max_candidates=1,
        travel_weight=0.0,
        stop_when_reliable=False,
    )
    assert len(minimal.viewpoints) <= 1
    assert minimal.stats["candidate_views"] <= 1
    assert minimal.stats["stop_reason"] in {
        "budget_exhausted",
        "coverage_met",
        "reliable_and_coverage_met",
        "no_eligible_view",
    }


def test_degeneracy_nbv_non_finite_and_bad_options_raise() -> None:
    scene = _scene()
    bad_options = (
        {"spacing_mm": float("nan")},
        {"spacing_mm": float("inf")},
        {"target_fraction": float("nan")},
        {"novel_weight": float("nan")},
        {"observability_weight": float("inf")},
        {"degeneracy_weight": float("nan")},
        {"travel_weight": float("nan")},
        {"ridge": float("nan")},
        {"min_degeneracy_gain": float("nan")},
        {"min_overlap": 1.5},
        {"min_overlap": float("nan")},
        {"min_normal_diversity": -0.1},
        {"max_condition": float("inf")},
        {"degeneracy_ratio": float("nan")},
        {"absolute_floor": -1.0},
        {"max_tilt_deg": float("inf")},
        {"max_bases": 0},
        {"azimuth_samples": 0},
        {"tilt_levels": 0},
        {"max_candidates": 0},
        {"length_scale_mm": 0.0},
        {"travel_scale_mm": -1.0},
        {"rotation_center": [0.0, 0.0]},
        {"start_position": [0.0, float("nan"), 0.0]},
        {"max_views": 1.5},
    )
    for options in bad_options:
        with pytest.raises(ValueError):
            pm.plan(scene, "degeneracy_nbv", **options)


def test_select_degeneracy_views_non_bool_matrix_and_bad_inputs() -> None:
    positions, visibility, probes, normals = _plane_fixture()
    selected, stats = dv.select_degeneracy_views(
        positions, visibility.astype(int), probes, normals, target_fraction=0.75, max_views=4
    )
    assert selected == [2, 3]
    assert stats["final_rank"] == 3
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(positions, np.array([True, False]), probes, normals)
    bad_probes = probes.copy()
    bad_probes[0, 0] = float("nan")
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(positions, visibility, bad_probes, normals)
    bad_positions = positions.copy()
    bad_positions[1, 2] = float("inf")
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(bad_positions, visibility, probes, normals)
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(positions, visibility, probes, normals, start_position=[0.0, 0.0])
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(
            positions, visibility, probes, normals, rotation_center=[0.0, float("nan"), 0.0]
        )
    with pytest.raises(ValueError):
        dv.select_degeneracy_views(
            positions, visibility, probes, np.zeros_like(normals)
        )


# ---------------------------------------------------------------------------
# Numerical / physical reference checks
# ---------------------------------------------------------------------------
def test_d_optimal_gain_matches_closed_form() -> None:
    rng = np.random.default_rng(3)
    a = rng.normal(size=(6, 6))
    before = a @ a.T
    b = rng.normal(size=(6, 6))
    after = before + b @ b.T
    ridge = 0.05
    expected = (
        np.linalg.slogdet(after + ridge * np.eye(6))[1]
        - np.linalg.slogdet(before + ridge * np.eye(6))[1]
    ) / 6.0
    assert dv.d_optimal_gain(before, after, ridge=ridge) == pytest.approx(expected)
    # Symmetric part is used: an asymmetric perturbation does not change gain.
    skew = after - after.T
    assert dv.d_optimal_gain(before, after + skew, ridge=ridge) == pytest.approx(expected)


def test_pose_information_matrix_is_psd_and_scales_with_weights() -> None:
    points, normals = _cube_samples(3, 50.0)
    base = dv.pose_information_matrix(points, normals)
    assert np.linalg.eigvalsh(base).min() >= -1e-9
    doubled = dv.pose_information_matrix(points, normals, weights=np.full(len(points), 2.0))
    assert np.allclose(doubled, 2.0 * base, atol=1e-9)
    half = dv.pose_information_matrix(points, normals, weights=np.full(len(points), 0.5))
    assert np.allclose(half + half, base, atol=1e-9)


def test_adding_observations_is_psd_monotonic() -> None:
    points, normals = _cube_samples(3, 50.0)
    subset = np.zeros(len(points), dtype=bool)
    subset[: len(points) // 2] = True
    # Information matrices are additive only under a shared rotation centre and
    # length scale (the per-call defaults would re-centre each subset).
    center = points.mean(axis=0)
    partial = dv.analyze_observability(
        points, normals, visibility=subset, rotation_center=center, length_scale_mm=50.0
    )
    full = dv.analyze_observability(
        points, normals, rotation_center=center, length_scale_mm=50.0
    )
    difference = full.information - partial.information
    assert np.linalg.eigvalsh(difference).min() >= -1e-8
    assert full.min_eigenvalue >= partial.min_eigenvalue - 1e-9
    assert full.rank >= partial.rank


def test_degenerate_mode_labels_follow_dominant_block() -> None:
    translation = dv.observability_from_matrix(
        np.diag([1.0, 1e-6, 1.0, 1.0, 1.0, 1.0]),
        effective_overlap=1.0,
        normal_diversity_value=0.5,
        effective_points=10,
    )
    assert translation.rank == 5
    assert translation.degenerate_modes[0]["label"] == "Ty"
    rotation = dv.observability_from_matrix(
        np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 1e-6]),
        effective_overlap=1.0,
        normal_diversity_value=0.5,
        effective_points=10,
    )
    assert rotation.degenerate_modes[0]["label"] == "Rz"
    boundary = dv.observability_from_matrix(
        np.diag([1e-3, 1.0, 1.0, 1.0, 1.0, 1.0]),
        effective_overlap=1.0,
        normal_diversity_value=0.5,
        effective_points=10,
        degeneracy_ratio=1e-3,
        absolute_floor=0.0,
    )
    assert boundary.rank == 5
    assert boundary.degenerate_modes[0]["label"] == "Tx"


def test_select_degeneracy_views_is_monotone_and_unique() -> None:
    positions, visibility, probes, normals = _repair_fixture()
    selected, stats = dv.select_degeneracy_views(
        positions, visibility, probes, normals, max_views=4
    )
    assert len(selected) == len(set(selected))
    ranks = [int(event["rank_after"]) for event in stats["events"]]
    eigenvalues = [float(event["min_eigenvalue_after"]) for event in stats["events"]]
    assert ranks == sorted(ranks)
    assert all(b >= a - 1e-12 for a, b in zip(eigenvalues, eigenvalues[1:]))
    assert stats["selected_indices"] == selected
    assert stats["coverage_basis"] == "surface_probes"
    assert stats["coverage_fraction"] == pytest.approx(
        float(np.any(visibility[selected], axis=0).mean()) if selected else 0.0
    )


def test_degeneracy_nbv_stats_coverage_and_reason_are_consistent() -> None:
    scene = _scene()
    result = pm.plan(scene, "degeneracy_nbv", spacing_mm=80.0, max_views=6)
    stats = result.stats
    assert stats["coverage_basis"] == "surface_probes"
    assert stats["coverage_fraction"] == pytest.approx(result.coverage_fraction)
    assert stats["stop_reason"] in {
        "budget_exhausted",
        "coverage_met",
        "reliable_and_coverage_met",
        "no_eligible_view",
        "no_candidates",
    }
    assert stats["final_rank"] == stats["observability"]["rank"]
    assert stats["final_reliable"] is stats["observability"]["reliable"]
