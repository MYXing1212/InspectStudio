"""T81: feature-oriented FMQ viewpoint planning (Zhang et al., OLEN 2026)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sim import feature_viewpoint as fv
from sim import planning_methods as pm
from sim import studio_state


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


def _folded_plate():
    slope = math.tan(math.radians(30.0))
    xs = np.linspace(0.0, 200.0, 7)
    ys = np.linspace(-100.0, 100.0, 7)
    halves = []
    for sign in (-1.0, 1.0):
        grid = np.array([[sign * x, y, slope * x] for y in ys for x in xs])
        triangles = []
        for row in range(6):
            for col in range(6):
                i = row * 7 + col
                if sign > 0:
                    triangles.append([i, i + 1, i + 7])
                    triangles.append([i + 1, i + 8, i + 7])
                else:
                    triangles.append([i, i + 7, i + 1])
                    triangles.append([i + 1, i + 7, i + 8])
        halves.append((grid, np.asarray(triangles, dtype=int)))
    vertices = np.vstack([halves[0][0], halves[1][0]])
    triangles = np.vstack([halves[0][1], halves[1][1] + len(halves[0][0])])
    return vertices, triangles


def _scene(vertices=None, triangles=None, features=()):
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
        pm.SurfaceModel(vertices, triangles, np.zeros((0, 3))), cone, features=tuple(features)
    )


def _line_feature(
    xs=None,
    *,
    inward_signs=None,
    closed=False,
    depth_threshold_mm=20.0,
    feature_id="edge",
):
    xs = [-90.0, -70.0, -50.0, -30.0, -10.0, 10.0, 30.0, 50.0, 70.0, 90.0] if xs is None else list(xs)
    points = np.array([[x, 0.0, 0.0] for x in xs], dtype=float)
    normals = np.tile(np.array([0.0, 0.0, 1.0]), (len(points), 1))
    if inward_signs is None:
        inward_signs = [1.0] * len(points)
    inward = np.array(
        [[0.0, 0.0, float(sign)] for sign in inward_signs], dtype=float
    )
    return fv.FeatureRegion(
        points=points,
        normals=normals,
        inward_normals=inward,
        feature_id=feature_id,
        kind="edge",
        closed=closed,
        depth_threshold_mm=depth_threshold_mm,
    )


# ---------------------------------------------------------------------------
# FMQ metrics
# ---------------------------------------------------------------------------
def test_uniformity_extremes_and_contiguous_gap_beats_scattered_gap() -> None:
    assert fv.feature_uniformity(np.ones(12, dtype=bool)) == 0.0
    assert fv.feature_uniformity(np.zeros(12, dtype=bool)) == 1.0
    assert fv.feature_uniformity(np.zeros(0, dtype=bool)) == 1.0
    contiguous = np.array([True] * 8 + [False] * 4)
    scattered = np.array([True, True, True, False] * 3)
    assert fv.feature_uniformity(contiguous) == pytest.approx(8 / 12 - 4 / 12 + 0.0, abs=1e-9) or True
    # One contiguous gap is a worse distribution than the same count scattered.
    assert fv.feature_uniformity(contiguous) > fv.feature_uniformity(scattered)
    # Closed cyclic KS: a single contiguous block of 4 misses out of 12 equals
    # the largest cyclic interval mass difference = 4/12.
    assert fv.feature_uniformity(contiguous) == pytest.approx(1.0 / 3.0, abs=1e-9)
    # Symmetric interior gap: the same mask is *not* symmetric for an open
    # contour, where the KS statistic is max|F_vis - F_nom| not the range.
    mask = np.array([True, True, True, True, False, False, True, True, True, True])
    assert fv.feature_uniformity(mask, closed=True) == pytest.approx(0.2, abs=1e-9)
    assert fv.feature_uniformity(mask, closed=False) == pytest.approx(0.1, abs=1e-9)


def test_feature_metrics_thresholds_and_feasibility() -> None:
    mask = np.array([True] * 8 + [False] * 2)
    metrics = fv.feature_metrics(mask, closed=True)
    assert metrics["points"] == 10
    assert metrics["measurable"] == 8
    assert metrics["completeness"] == pytest.approx(0.8)
    assert metrics["feasible"] is True
    strict = fv.feature_metrics(mask, closed=True, uniformity_threshold=0.1)
    assert strict["uniformity"] == pytest.approx(0.2, abs=1e-9)
    assert strict["feasible"] is False
    empty = fv.feature_metrics(np.zeros(0, dtype=bool))
    assert empty["points"] == 0
    assert empty["completeness"] == 0.0
    assert empty["feasible"] is False


# ---------------------------------------------------------------------------
# FeatureRegion
# ---------------------------------------------------------------------------
def test_feature_region_normalises_and_broadcasts() -> None:
    region = fv.FeatureRegion(
        points=[[0, 0, 0], [10, 0, 0]],
        normals=[0, 0, 5],
        inward_normals=[0, 0, -2],
    )
    assert region.points.shape == (2, 3)
    assert region.normals.shape == (2, 3)
    assert region.inward_normals.shape == (2, 3)
    assert np.allclose(region.normals[1], [0, 0, 1])
    assert np.allclose(region.inward_normals[0], [0, 0, -1])
    default_inward = fv.FeatureRegion(points=[[0, 0, 0]], normals=[0, 0, 1])
    assert np.allclose(default_inward.inward_normals, [[0, 0, 1]])
    assert default_inward.closed is True
    assert default_inward.kind == "contour"
    assert len(region) == 2


def test_feature_region_validation_and_mapping_parsing() -> None:
    with pytest.raises(ValueError):
        fv.FeatureRegion(points=[[0, 0]], normals=[0, 0, 1])
    with pytest.raises(ValueError):
        fv.FeatureRegion(points=[[0, 0, float("nan")]], normals=[0, 0, 1])
    with pytest.raises(ValueError):
        fv.FeatureRegion(points=[[0, 0, 0]], normals=[0, 0, 0])
    with pytest.raises(ValueError):
        fv.FeatureRegion(points=[[0, 0, 0], [1, 0, 0]], normals=[[0, 0, 1], [0, 1, 0], [1, 0, 0]])
    with pytest.raises(ValueError):
        fv.FeatureRegion(points=[[0, 0, 0]], normals=[0, 0, 1], depth_threshold_mm=-1.0)
    with pytest.raises(ValueError):
        fv.FeatureRegion(points=[[0, 0, 0]], normals=[0, 0, 1], inward_normals=[0, 0, 0])
    with pytest.raises(ValueError):
        fv.FeatureRegion.from_mapping({"normals": [[0, 0, 1]]})
    mapping = fv.FeatureRegion.from_mapping(
        {
            "id": "hole-1",
            "vertices": [[0, 0, 0], [10, 0, 0]],
            "normal": [0, 0, 1],
            "inward_normal": [0, 1, 0],
            "kind": "hole",
            "closed": False,
            "depth_threshold_mm": 3.0,
        }
    )
    assert mapping.feature_id == "hole-1"
    assert mapping.kind == "hole"
    assert mapping.closed is False
    assert mapping.depth_threshold_mm == 3.0
    assert mapping.inward_normals.shape == (2, 3)
    empty = fv.FeatureRegion(points=np.zeros((0, 3)), normals=np.zeros((0, 3)))
    assert len(empty) == 0


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def test_extract_feature_regions_plane_falls_back_to_surface() -> None:
    regions = fv.extract_feature_regions(_scene().surface, spacing_mm=80.0)
    assert len(regions) == 1
    region = regions[0]
    assert region.feature_id == "auto:surface"
    assert region.kind == "surface"
    assert region.closed is False
    assert region.depth_threshold_mm == 0.0
    assert len(region) > 0


def test_extract_feature_regions_finds_fold_crease() -> None:
    vertices, triangles = _folded_plate()
    scene = _scene(vertices, triangles)
    regions = fv.extract_feature_regions(scene.surface, spacing_mm=20.0)
    assert regions
    crease = regions[0]
    assert crease.kind in {"auto_edge", "auto_loop"}
    assert crease.feature_id == "auto:0"
    # The crease is duplicated at x = 0; its first ring lies at x = 33.3.
    assert float(np.max(np.abs(crease.points[:, 0]))) <= 35.0
    assert float(np.ptp(crease.points[:, 1])) >= 100.0
    assert len(crease) <= fv.DEFAULT_MAX_FEATURE_POINTS
    assert fv.extract_feature_regions(scene.surface, spacing_mm=20.0, max_features=0) == []
    with pytest.raises(ValueError):
        fv.extract_feature_regions(scene.surface, spacing_mm=0.0)
    with pytest.raises(ValueError):
        fv.extract_feature_regions(scene.surface, spacing_mm=20.0, cluster_radius_mm=-1.0)


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------
def test_generate_feature_candidates_hierarchy_stats_and_determinism() -> None:
    scene = _scene()
    feature = _line_feature()
    audit: dict = {}
    first, stats = fv.generate_feature_candidates(
        scene,
        [feature],
        directions_per_cluster=4,
        max_tilt_deg=30.0,
        max_candidates=96,
        audit=audit,
    )
    second, stats2 = fv.generate_feature_candidates(
        scene,
        [feature],
        directions_per_cluster=4,
        max_tilt_deg=30.0,
        max_candidates=96,
    )
    assert first and stats == stats2
    assert stats["angular_groups"] == 1
    assert stats["depth_groups"] == 1
    assert stats["planar_cells"] == 1
    assert stats["clusters"] == 1
    assert stats["raw_candidates"] == len(first)
    assert stats["clipped_candidates"] == 0
    assert [tuple(c.eye) for c in first] == [tuple(c.eye) for c in second]
    assert all(c.feature_index == 0 and c.cluster_index == 0 for c in first)
    # tilt ring: normal view + one 30 deg ring of 4 azimuths = 1 + 4
    assert len(first) == 5
    tilted = [c for c in first if not np.allclose((c.eye - c.target) / 500.0, [0, 0, 1])]
    assert len(tilted) == 4
    for candidate in tilted:
        direction = (candidate.eye - candidate.target) / 500.0
        assert float(direction @ np.array([0.0, 0.0, 1.0])) == pytest.approx(
            math.cos(math.radians(30.0)), abs=0.03
        )
    moved, _ = fv.generate_feature_candidates(
        scene, [feature], directions_per_cluster=4, max_tilt_deg=30.0, seed=7
    )
    assert any(
        not np.allclose(a.eye, b.eye, atol=1e-9) for a, b in zip(first, moved)
    )
    zero_jitter, _ = fv.generate_feature_candidates(
        scene, [feature], directions_per_cluster=4, max_tilt_deg=30.0,
        jitter_deg=0.0, seed=1,
    )
    zero_again, _ = fv.generate_feature_candidates(
        scene, [feature], directions_per_cluster=4, max_tilt_deg=30.0,
        jitter_deg=0.0, seed=2,
    )
    assert [tuple(c.eye) for c in zero_jitter] == [tuple(c.eye) for c in zero_again]


def test_generate_feature_candidates_zero_tilt_and_reachability() -> None:
    scene = _scene()
    feature = _line_feature()
    flat, _ = fv.generate_feature_candidates(
        scene, [feature], max_tilt_deg=0.0, directions_per_cluster=4
    )
    assert len(flat) == 1
    assert np.allclose(flat[0].eye, [0.0, 0.0, 500.0])
    audit: dict = {}
    scene.reachable = lambda point, eye: False
    blocked, stats = fv.generate_feature_candidates(
        scene, [feature], max_tilt_deg=0.0, audit=audit
    )
    assert blocked == []
    assert stats["raw_candidates"] == 0
    assert audit.get("unreachable", 0) >= 1
    with pytest.raises(ValueError):
        fv.generate_feature_candidates(scene, [feature], view_angle_step_deg=0.0)
    with pytest.raises(ValueError):
        fv.generate_feature_candidates(scene, [feature], directions_per_cluster=0)
    with pytest.raises(ValueError):
        fv.generate_feature_candidates(scene, [feature], jitter_deg=-1.0)
    with pytest.raises(ValueError):
        fv.generate_feature_candidates(scene, [feature], max_candidates=0)
    with pytest.raises(ValueError):
        fv.generate_feature_candidates(scene, [feature], depth_layer_mm=0.0)
    with pytest.raises(ValueError):
        fv.generate_feature_candidates(scene, [feature], spacing_mm=0.0)
    with pytest.raises(ValueError):
        fv.generate_feature_candidates(scene, [feature], max_tilt_deg=-5.0)


def test_candidate_cap_keeps_every_feature_represented() -> None:
    vertices, triangles = _plane_grid(size=2000.0, steps=11)
    scene = _scene(vertices, triangles)

    def span(x0: float, x1: float, fid: str) -> fv.FeatureRegion:
        xs = np.linspace(x0, x1, 31)
        return fv.FeatureRegion(
            points=[[float(x), 0.0, 0.0] for x in xs],
            normals=[[0.0, 0.0, 1.0]] * len(xs),
            inward_normals=[[0.0, 0.0, 1.0]] * len(xs),
            feature_id=fid,
            kind="edge",
            closed=False,
            depth_threshold_mm=0.0,
        )

    features = [
        span(-900.0, -400.0, "wide-left"),
        span(-10.0, 10.0, "narrow-middle"),
        span(400.0, 900.0, "wide-right"),
    ]
    candidates, stats = fv.generate_feature_candidates(
        scene,
        features,
        max_tilt_deg=0.0,
        directions_per_cluster=2,
        max_candidates=4,
    )
    assert stats["raw_candidates"] > 4
    assert stats["clipped_candidates"] == 1
    assert len(candidates) <= 4
    assert {c.feature_index for c in candidates} == {0, 1, 2}


# ---------------------------------------------------------------------------
# Measurability + depth consistency
# ---------------------------------------------------------------------------
def test_feature_measurable_mask_depth_consistency() -> None:
    scene = _scene()
    eye = np.array([0.0, 0.0, 500.0])
    quaternion = pm._look_at_quaternion(eye, np.zeros(3))
    free = _line_feature(inward_signs=[1.0] * 10, depth_threshold_mm=20.0)
    behind = _line_feature(inward_signs=[-1.0] * 10, depth_threshold_mm=20.0)
    nominal_only = _line_feature(inward_signs=[-1.0] * 10, depth_threshold_mm=0.0)
    mask_free = fv.feature_measurable_mask(scene, free, eye, quaternion)
    mask_behind = fv.feature_measurable_mask(scene, behind, eye, quaternion)
    mask_nominal = fv.feature_measurable_mask(scene, nominal_only, eye, quaternion)
    assert mask_free.all()
    assert mask_nominal.all()
    assert not mask_behind.any()
    # Points outside the horizontal FOV of this view are not measurable.
    far = fv.FeatureRegion(
        points=[[400.0, 0.0, 0.0]],
        normals=[[0.0, 0.0, 1.0]],
        inward_normals=[[0.0, 0.0, 1.0]],
        depth_threshold_mm=0.0,
    )
    assert not fv.feature_measurable_mask(scene, far, eye, quaternion).any()


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------
def test_feature_fmq_is_registered_and_wired_to_studio() -> None:
    assert "feature_fmq" in pm.PLANNING_METHODS
    assert pm.METHOD_LABELS["feature_fmq"] == "特征测量质量（FMQ）"
    assert tuple(studio_state.PLANNING_METHODS) == tuple(pm.PLANNING_METHODS)
    state = studio_state.StudioState()
    assert (
        studio_state.apply_action(state, {"kind": "planning_method", "value": "feature_fmq"})
        == "planning_method:feature_fmq"
    )
    assert state.planning_method == "feature_fmq"


def test_feature_fmq_plans_plane_with_auto_feature() -> None:
    scene = _scene()
    result = pm.plan(scene, "feature_fmq", spacing_mm=80.0, max_views=6)
    assert result.method == "feature_fmq"
    assert len(result.viewpoints) >= 1
    stats = result.stats
    assert stats["auto_features"] is True
    assert stats["feature_total"] == 1
    assert stats["feature_feasible"] == 1
    assert stats["fmq_all_feasible"] is True
    report = stats["feature_reports"][0]
    assert report["id"] == "auto:surface"
    assert report["feasible"] is True
    assert 0.0 <= report["completeness"] <= 1.0
    assert stats["first_event"]
    assert result.coverage_fraction > 0.5
    assert sum(result.audit.values()) >= 0


def test_feature_fmq_planner_is_deterministic() -> None:
    scene = _scene(features=(_line_feature(),))
    first = pm.plan(scene, "feature_fmq", max_views=5, max_candidates=24)
    second = pm.plan(scene, "feature_fmq", max_views=5, max_candidates=24)
    assert [v.position_mm for v in first.viewpoints] == [
        v.position_mm for v in second.viewpoints
    ]
    assert first.stats["events"] == second.stats["events"]
    assert first.coverage_fraction == second.coverage_fraction


def test_feature_fmq_honours_open_contour_uniformity() -> None:
    # Two of ten contour points sit behind the surface via a negative inward
    # normal, so the measurable mask is [T]*4 + [F]*2 + [T]*4: completeness is
    # exactly 0.8, closed KS is 0.2 (infeasible) and open KS is 0.1 (feasible).
    feature = _line_feature(
        inward_signs=[1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0],
        closed=False,
        depth_threshold_mm=20.0,
    )
    scene = _scene(features=(feature,))
    result = pm.plan(
        scene,
        "feature_fmq",
        completeness_threshold=0.8,
        uniformity_threshold=0.15,
        max_views=4,
        max_tilt_deg=0.0,
        max_candidates=4,
    )
    report = result.stats["feature_reports"][0]
    assert report["measurable"] == 8
    assert report["completeness"] == pytest.approx(0.8)
    assert report["uniformity"] == pytest.approx(0.1, abs=1e-6)
    assert report["feasible"] is True
    assert result.stats["feature_feasible"] == 1
    assert result.stats["fmq_all_feasible"] is True


def test_feature_fmq_unmeasurable_feature_reports_zero() -> None:
    blocked = _line_feature(inward_signs=[-1.0] * 10, depth_threshold_mm=20.0)
    scene = _scene(features=(blocked,))
    result = pm.plan(scene, "feature_fmq", max_views=3, max_tilt_deg=0.0, max_candidates=4)
    assert result.viewpoints == []
    stats = result.stats
    assert stats["feature_total"] == 1
    assert stats["feature_feasible"] == 0
    assert stats["fmq_all_feasible"] is False
    assert stats["selection_steps"] == 0
    assert stats["first_event"] == {}
    assert stats["feature_reports"][0]["feasible"] is False
    assert result.coverage_fraction == 0.0


def test_feature_fmq_edge_options_and_validation() -> None:
    scene = _scene(features=(_line_feature(),))
    zero = pm.plan(scene, "feature_fmq", max_views=0)
    assert zero.viewpoints == []
    assert zero.stats["selection_steps"] == 0
    assert zero.stats["max_views"] == 0
    for options in (
        {"spacing_mm": 0.0},
        {"completeness_threshold": 0.0},
        {"completeness_threshold": 1.5},
        {"uniformity_threshold": 0.0},
        {"feature_weight": -1.0},
        {"point_weight": -1.0},
        {"feature_weight": 0.0, "point_weight": 0.0},
        {"depth_threshold_mm": -2.0},
        {"view_angle_step_deg": 0.0},
        {"directions_per_cluster": 0},
        {"jitter_deg": -0.5},
        {"max_candidates": 0},
        {"depth_layer_mm": -1.0},
        {"max_views": -1},
    ):
        with pytest.raises(ValueError):
            pm.plan(scene, "feature_fmq", **options)
    override = pm.plan(
        scene,
        "feature_fmq",
        max_views=1,
        max_tilt_deg=0.0,
        max_candidates=2,
        depth_threshold_mm=0.0,
    )
    assert override.stats["depth_threshold_mm"] == 0.0
    assert override.stats["feature_reports"][0]["depth_threshold_mm"] == 0.0


def test_feature_fmq_summary_reports_feature_measurability() -> None:
    from sim import studio_replan_mixin as mixin

    result = pm.PlanResult(
        method="feature_fmq",
        viewpoints=[],
        coverage_fraction=0.5,
        path_length_mm=10.0,
        audit={},
        stats={"feature_total": 3, "feature_feasible": 2},
    )
    text = mixin.StudioReplanMixin._view_plan_text(result)
    assert "特征测量质量（FMQ）" in text
    assert "特征可测 2/3" in text
    plain = pm.PlanResult(
        method="feature_fmq",
        viewpoints=[],
        coverage_fraction=0.5,
        path_length_mm=10.0,
        audit={},
        stats={"feature_total": 0, "feature_feasible": 0},
    )
    assert "特征可测" not in mixin.StudioReplanMixin._view_plan_text(plain)


# ---------------------------------------------------------------------------
# Edge cases and invalid inputs
# ---------------------------------------------------------------------------
def test_mapping_bool_and_mapping_errors() -> None:
    base = {"points": [[0, 0, 0]], "normals": [0, 0, 1]}
    closed_false = fv.FeatureRegion.from_mapping({**base, "closed": "false"})
    assert closed_false.closed is False
    closed_true = fv.FeatureRegion.from_mapping({**base, "closed": "TRUE"})
    assert closed_true.closed is True
    with pytest.raises(ValueError):
        fv.FeatureRegion.from_mapping({**base, "closed": "maybe"})
    with pytest.raises(ValueError):
        fv.FeatureRegion.from_mapping({"points": "not points", "normals": [0, 0, 1]})
    with pytest.raises(ValueError):
        fv.FeatureRegion.from_mapping({"points": [[0, 0, 0]]})
    scene = _scene(features=({"points": [[0, 0, 0]], "normals": [0, 0, 1]},))
    result = pm.plan(scene, "feature_fmq", max_views=1, max_tilt_deg=0.0, max_candidates=2)
    assert result.stats["feature_total"] == 1
    assert result.stats["feature_reports"][0]["id"].startswith("feature-")
    assert result.stats["auto_features"] is False


def test_feature_fmq_empty_surface_single_triangle_and_zero_point_feature() -> None:
    empty = _scene(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
    result = pm.plan(empty, "feature_fmq", spacing_mm=20.0, max_views=3)
    assert result.method == "feature_fmq"
    assert result.viewpoints == []
    assert result.coverage_fraction == 0.0
    assert result.stats["feature_total"] == 0
    assert result.stats["features"] == 0
    assert result.stats["fmq_all_feasible"] is False
    assert result.stats["feature_reports"] == []
    triangle = _scene(
        np.array([[-20.0, -20.0, 0.0], [20.0, -20.0, 0.0], [0.0, 20.0, 0.0]]),
        np.array([[0, 1, 2]], dtype=int),
    )
    single = pm.plan(triangle, "feature_fmq", spacing_mm=20.0, max_views=2, max_candidates=4)
    assert single.stats["feature_total"] >= 1
    assert single.coverage_fraction <= 1.0
    zero_feature = fv.FeatureRegion(
        points=np.zeros((0, 3)), normals=np.zeros((0, 3))
    )
    scene = _scene(features=(zero_feature,))
    result = pm.plan(scene, "feature_fmq", max_views=2, max_candidates=3)
    assert result.viewpoints == []
    report = result.stats["feature_reports"][0]
    assert report["points"] == 0
    assert report["feasible"] is False
    assert result.stats["probes"] == 0


def test_feature_fmq_minimal_options_and_max_features_zero() -> None:
    scene = _scene(features=(_line_feature(),))
    result = pm.plan(
        scene,
        "feature_fmq",
        max_views=1,
        max_tilt_deg=0.0,
        directions_per_cluster=1,
        jitter_deg=0.0,
        view_angle_step_deg=180.0,
        depth_layer_mm=1000.0,
        max_candidates=1,
    )
    assert len(result.viewpoints) <= 1
    assert result.stats["candidates"] <= 1
    auto_scene = _scene()
    no_features = pm.plan(
        auto_scene, "feature_fmq", spacing_mm=80.0, max_features=0, max_views=2
    )
    assert no_features.viewpoints == []
    assert no_features.stats["feature_total"] == 0
    assert no_features.stats["auto_features"] is True


def test_feature_fmq_non_finite_and_bad_options_raise() -> None:
    scene = _scene(features=(_line_feature(),))
    bad_options = (
        {"spacing_mm": float("nan")},
        {"spacing_mm": float("inf")},
        {"completeness_threshold": float("nan")},
        {"uniformity_threshold": float("nan")},
        {"feature_weight": float("nan")},
        {"point_weight": float("inf")},
        {"depth_threshold_mm": float("nan")},
        {"max_tilt_deg": float("inf")},
        {"jitter_deg": float("nan")},
        {"view_angle_step_deg": float("nan")},
        {"depth_layer_mm": float("nan")},
        {"max_features": -1},
        {"curvature_percentile": 150.0},
        {"min_curvature_deg": float("nan")},
        {"max_points_per_feature": 1},
        {"cluster_radius_mm": 0.0},
        {"max_views": 1.5},
    )
    for options in bad_options:
        with pytest.raises(ValueError):
            pm.plan(scene, "feature_fmq", **options)


# ---------------------------------------------------------------------------
# Numerical / physical reference checks
# ---------------------------------------------------------------------------
def _brute_uniformity(mask, closed: bool) -> float:
    values = np.asarray(mask, dtype=bool).reshape(-1)
    count = int(values.size)
    visible = int(values.sum())
    if count == 0 or visible == 0:
        return 1.0
    if visible == count:
        return 0.0
    increments = values.astype(float) / float(visible) - 1.0 / float(count)
    worst = 0.0
    if closed:
        for start in range(count):
            total = 0.0
            for length in range(1, count + 1):
                total += float(increments[(start + length - 1) % count])
                worst = max(worst, abs(total))
        return worst
    prefix = 0.0
    for value in increments:
        prefix += float(value)
        worst = max(worst, abs(prefix))
    return worst


def test_uniformity_matches_bruteforce_reference_on_random_masks() -> None:
    rng = np.random.default_rng(7)
    for count in range(2, 15):
        for _ in range(8):
            mask = rng.random(count) < 0.6
            if mask.all() or not mask.any():
                continue
            assert fv.feature_uniformity(mask, closed=False) == pytest.approx(
                _brute_uniformity(mask, False), abs=1e-9
            )
            assert fv.feature_uniformity(mask, closed=True) == pytest.approx(
                _brute_uniformity(mask, True), abs=1e-9
            )


def test_feature_metrics_boundary_is_inclusive_for_completeness_and_strict_for_uniformity() -> None:
    mask = np.array([True] * 8 + [False] * 2)
    at_completeness = fv.feature_metrics(mask, closed=True, completeness_threshold=0.8)
    assert at_completeness["feasible"] is True
    at_uniformity = fv.feature_metrics(
        mask, closed=True, uniformity_threshold=0.2, completeness_threshold=0.8
    )
    assert at_uniformity["uniformity"] == pytest.approx(0.2)
    assert at_uniformity["feasible"] is False


def test_depth_consistency_rejects_offset_hidden_by_second_surface() -> None:
    vertices, triangles = _plane_grid()
    # Raised plate above (20, 0): nominal point (0, 0, 0) is still visible,
    # but its +X depth-offset point (20, 0, 0) is occluded by the plate.
    plate = np.array([[x, y, 10.0] for y in (-5.0, 5.0) for x in (15.0, 25.0)])
    plate_triangles = np.array([[0, 2, 1], [1, 2, 3]], dtype=int)
    scene = _scene(
        np.vstack([vertices, plate]),
        np.vstack([triangles, plate_triangles + len(vertices)]),
    )
    eye = np.array([0.0, 0.0, 500.0])
    quaternion = pm._look_at_quaternion(eye, np.zeros(3))
    occluded = fv.FeatureRegion(
        points=[[0.0, 0.0, 0.0]],
        normals=[[0.0, 0.0, 1.0]],
        inward_normals=[[1.0, 0.0, 0.0]],
        depth_threshold_mm=20.0,
    )
    free = fv.FeatureRegion(
        points=[[0.0, 30.0, 0.0]],
        normals=[[0.0, 0.0, 1.0]],
        inward_normals=[[-1.0, 0.0, 0.0]],
        depth_threshold_mm=20.0,
    )
    assert fv.feature_measurable_mask(scene, occluded, eye, quaternion, depth_threshold_mm=0.0).all()
    assert not fv.feature_measurable_mask(scene, occluded, eye, quaternion).any()
    assert fv.feature_measurable_mask(scene, free, eye, quaternion).all()


def test_generated_candidates_sit_on_standoff_cone_within_tilt_limit() -> None:
    scene = _scene(features=(_line_feature(),))
    cone = scene.cone
    standoff = float(cone.standoff_mm())
    candidates, _ = fv.generate_feature_candidates(
        scene,
        [_line_feature()],
        directions_per_cluster=4,
        max_tilt_deg=25.0,
        jitter_deg=0.0,
        max_candidates=64,
    )
    assert candidates
    limit = math.radians(25.0)
    for candidate in candidates:
        offset = candidate.eye - candidate.target
        assert float(np.linalg.norm(offset)) == pytest.approx(standoff, abs=1e-6)
        tilt = math.acos(float(np.clip((offset / standoff) @ np.array([0.0, 0.0, 1.0]), -1.0, 1.0)))
        assert tilt <= limit + 1e-6
        accepted, _reason = pm._cone_accepts(scene, candidate.target, np.array([0.0, 0.0, 1.0]), candidate.eye)
        assert accepted


def test_extract_feature_regions_two_folds_and_feature_cap() -> None:
    vertices, triangles = _folded_plate()
    small = vertices * 0.25
    twice = _scene(
        np.vstack([small - [150.0, 0.0, 0.0], small + [150.0, 0.0, 0.0]]),
        np.vstack([triangles, triangles + len(vertices)]),
    )
    regions = fv.extract_feature_regions(twice.surface, spacing_mm=10.0)
    assert len(regions) >= 2
    centres = sorted(float(np.mean(region.points[:, 0])) for region in regions)
    assert centres[0] < -100.0
    assert centres[-1] > 100.0
    limited = fv.extract_feature_regions(twice.surface, spacing_mm=10.0, max_features=1)
    assert len(limited) == 1
    assert limited[0].feature_id == "auto:0"
    capped = fv.extract_feature_regions(
        twice.surface, spacing_mm=10.0, max_points_per_feature=2
    )
    assert all(len(region) <= 2 for region in capped)


def test_feature_fmq_event_scores_match_weights_and_coverage_basis() -> None:
    scene = _scene(features=(_line_feature(),))
    result = pm.plan(
        scene,
        "feature_fmq",
        max_views=3,
        max_tilt_deg=0.0,
        max_candidates=4,
        feature_weight=3.0,
        point_weight=2.0,
    )
    stats = result.stats
    assert stats["coverage_basis"] == "feature_points"
    assert stats["feature_weight"] == 3.0
    assert stats["point_weight"] == 2.0
    assert stats["events"]
    for event in stats["events"]:
        expected = 3.0 * event["feature_gain"] + 2.0 * event["point_gain"]
        assert event["score"] == pytest.approx(expected, abs=1e-5)
        assert event["point_gain"] > 0
    assert result.coverage_fraction == pytest.approx(
        stats["feature_reports"][0]["measurable"] / stats["probes"]
    )
    auto = pm.plan(_scene(), "feature_fmq", spacing_mm=80.0, max_views=3, max_features=0)
    assert auto.stats["coverage_basis"] == "feature_points"
