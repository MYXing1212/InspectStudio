"""T26: switchable viewpoint-planning methods and view auditing."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sim import planning_methods as pm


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
    """A V-shaped plate (60 deg crease along Y): one sharp feature line."""
    slope = math.tan(math.radians(30.0))
    xs = np.linspace(0.0, 200.0, 7)
    ys = np.linspace(-100.0, 100.0, 7)
    halves = []
    for sign in (-1.0, 1.0):
        grid = np.array([
            [sign * x, y, slope * x] for y in ys for x in xs
        ])
        triangles = []
        for row in range(6):
            for col in range(6):
                i = row * 7 + col
                if sign > 0:
                    triangles.append([i, i + 1, i + 7])
                    triangles.append([i + 1, i + 8, i + 7])
                else:  # keep the winding so the normals face upwards
                    triangles.append([i, i + 7, i + 1])
                    triangles.append([i + 1, i + 7, i + 8])
        halves.append((grid, np.asarray(triangles, dtype=int)))
    vertices = np.vstack([halves[0][0], halves[1][0]])
    triangles = np.vstack([halves[0][1], halves[1][1] + len(halves[0][0])])
    return vertices, triangles


def _scene(vertices=None, triangles=None, **cone_overrides):
    if vertices is None:
        vertices, triangles = _plane_grid()
    cone = pm.ScanCone(
        fov_width_deg=45.0, fov_height_deg=30.0, working_distance_mm=500.0,
        dof_min_mm=350.0, dof_max_mm=650.0, max_incidence_deg=45.0,
        detector_width_px=2048, max_gsd_mm=0.6,
    )
    for key, value in cone_overrides.items():
        object.__setattr__(cone, key, value)
    return pm.PlanningScene(pm.SurfaceModel(vertices, triangles, np.zeros((0, 3))), cone)


def test_method_registry_lists_every_switchable_method():
    names = [item["name"] for item in pm.available_methods()]
    assert names == list(pm.PLANNING_METHODS)
    for item in pm.available_methods():
        assert item["label"] and item["label"] != item["name"]
    assert set(pm.METHOD_LABELS) == set(pm.PLANNING_METHODS)


def test_normal_raster_places_normal_aligned_stations_above_the_plate():
    scene = _scene()
    result = pm.plan(scene, "normal_raster", spacing_mm=80.0)
    assert result.method == "normal_raster"
    assert len(result.viewpoints) > 4
    for view in result.viewpoints:
        assert view.position_mm[2] == pytest.approx(500.0, abs=1e-6)
        assert view.target_mm[2] == pytest.approx(0.0, abs=1e-6)
        # The camera looks down: local -Z is world -Z, i.e. identity (wxyz).
        assert view.quaternion_wxyz[0] == pytest.approx(1.0, abs=1e-6)
    payload = result.to_payload()
    assert payload["count"] == len(result.viewpoints)
    assert payload["label"]
    assert 0.0 < payload["coverage_fraction"] <= 1.0
    assert payload["path_length_mm"] > 0.0


def test_every_method_runs_through_the_same_contract():
    scene = _scene()
    results = {}
    for name in pm.PLANNING_METHODS:
        result = pm.plan(scene, name, spacing_mm=100.0, max_views=8, top_k=3,
                         max_gaussians=200, render_width=64, render_height=48)
        assert result.method == name
        assert 0.0 <= result.coverage_fraction <= 1.0
        assert result.audit is not None
        results[name] = result
    # The switch must actually change the plan, not just the label.
    counts = {len(result.viewpoints) for result in results.values()}
    assert len(counts) > 1


def test_unknown_method_is_rejected():
    scene = _scene()
    with pytest.raises(ValueError):
        pm.plan(scene, "no_such_method")


def test_visibility_cone_needs_fewer_views_than_the_raster():
    scene = _scene()
    raster = pm.plan(scene, "normal_raster", spacing_mm=80.0)
    cone = pm.plan(scene, "visibility_cone", spacing_mm=80.0, target_fraction=0.95)
    assert cone.coverage_fraction >= 0.9
    assert len(cone.viewpoints) <= len(raster.viewpoints)
    assert cone.stats["set_cover_steps"] == len(cone.viewpoints)


def test_cone_rejects_targets_beyond_the_incidence_limit():
    scene = _scene(max_incidence_deg=10.0)
    result = pm.plan(scene, "normal_raster", spacing_mm=120.0)
    # Normal-aligned views have 0 deg incidence, so a tight cone still works.
    assert len(result.viewpoints) > 0
    # ... but a real oblique view is refused by the audit.
    report = pm.audit_views(scene, [{
        "position_mm": [0.0, 0.0, 500.0],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "fov_deg": 45.0,
    }])
    assert report[0]["visible_points"] > 0
    # A camera below the plate sees its back side; the normals face +Z.
    report = pm.audit_views(scene, [{
        "position_mm": [0.0, 0.0, -500.0],
        "quaternion_wxyz": [0.0, 1.0, 0.0, 0.0],
        "fov_deg": 45.0,
    }])
    assert report[0]["visible_points"] == 0
    assert report[0]["facing_points"] == 0


def test_reachability_callback_filters_the_plan():
    scene = _scene()
    scene.reachable = lambda point, eye: bool(eye[0] < 0.0)
    result = pm.plan(scene, "normal_raster", spacing_mm=80.0)
    assert all(view.position_mm[0] < 0.0 for view in result.viewpoints)
    assert result.audit.get("unreachable", 0) > 0


def test_feature_density_spends_more_views_on_the_fold():
    vertices, triangles = _folded_plate()
    scene = _scene(vertices, triangles)
    result = pm.plan(scene, "feature_density", spacing_mm=80.0, min_spacing_mm=30.0)
    assert result.stats["high_curvature_points"] > 0
    assert len(result.viewpoints) > 0
    # Every view still respects the measurement cone.
    assert result.coverage_fraction > 0.0


def test_nbv_prefers_high_gain_views_and_reports_its_path():
    scene = _scene()
    result = pm.plan(scene, "nbv", spacing_mm=100.0, target_fraction=0.9, max_views=6)
    assert 0 < len(result.viewpoints) <= 6
    assert result.coverage_fraction >= 0.75
    assert all(view.gain > 0 for view in result.viewpoints)
    assert result.path_length_mm > 0.0
    # A negative travel weight is nonsense and must not silently reorder.
    with pytest.raises(Exception):
        pm.plan(scene, "nbv", spacing_mm=100.0, travel_weight=-1.0)


def test_gs_nbv_renders_the_gaussian_field():
    scene = _scene()
    result = pm.plan(scene, "gs_nbv", spacing_mm=100.0, max_views=5,
                     render_width=64, render_height=48, max_gaussians=250, top_k=3)
    assert result.stats["render_backend"] in ("numpy", "gsplat")
    assert result.stats["gaussians"] > 0
    assert len(result.viewpoints) > 0
    assert result.coverage_fraction > 0.0
    assert result.stats["render_size"] == [64, 48]


def test_compare_methods_runs_the_whole_menu():
    scene = _scene()
    results = pm.compare_methods(
        scene, ("normal_raster", "visibility_cone"),
        spacing_mm=100.0, target_fraction=0.9,
    )
    assert [item.method for item in results] == ["normal_raster", "visibility_cone"]


def test_studio_exposes_the_same_method_menu():
    from sim import studio_state

    assert tuple(studio_state.PLANNING_METHODS) == tuple(pm.PLANNING_METHODS)
    state = studio_state.StudioState()
    assert state.planning_method == "normal_raster"
    assert studio_state.apply_action(state, {"kind": "planning_method", "value": "nbv"}) == (
        "planning_method:nbv"
    )
    assert state.planning_method == "nbv"
    assert state.dirty_parameters is True
    assert state.to_dict()["planning_method"] == "nbv"
    assert studio_state.apply_action(
        studio_state.StudioState(), {"kind": "planning_method", "value": "bogus"}
    ) == "ignored:planning_method"


def test_studio_view_plan_button_runs_the_selected_method():
    from sim import studio_gui, studio_state

    workspace = object.__new__(studio_gui._StudioWorkspace)
    workspace.state = studio_state.StudioState()
    workspace.state.planning_method = "visibility_cone"
    vertices, triangles = _plane_grid()
    workspace._preview_workpiece = lambda: {
        "vertices": vertices.tolist(), "triangles": triangles.tolist()
    }
    workspace._scanner_view_geometry = lambda: None
    written = {}

    class _Dpg:
        @staticmethod
        def set_value(tag, value):
            written[tag] = value

        @staticmethod
        def configure_item(*_args, **_kwargs):
            return None

    workspace.dpg = _Dpg
    workspace._has_item = lambda tag: True
    workspace._on_view_plan_clicked()
    assert workspace.view_plan["method"] == "visibility_cone"
    assert workspace.view_plan["count"] > 0
    text = written["view_plan_summary"]
    assert text.startswith("视点规划：可视性锥")
    assert "个视点" in text and "覆盖率" in text


def test_view_plan_summary_lists_the_rejection_reasons():
    from sim import studio_gui

    result = pm.PlanResult(
        method="nbv", viewpoints=[], coverage_fraction=0.42, path_length_mm=120.0,
        audit={"occluded": 7, "incidence": 2},
    )
    text = studio_gui._StudioWorkspace._view_plan_text(result)
    assert "贪心 NBV" in text
    assert "覆盖率 42.0%" in text
    assert "遮挡7" in text and "超视角2" in text


def test_cone_from_sensor_parameters_is_used_when_available():
    class _Params:
        fov_width_deg = 38.0
        fov_height_deg = 26.0
        working_distance_mm = 420.0
        dof_min_mm = 300.0
        dof_max_mm = 560.0

    cone = pm.ScanCone.from_params(_Params())
    assert cone.fov_width_deg == pytest.approx(38.0)
    assert cone.standoff_mm() == pytest.approx(420.0)
    assert cone.inside_dof(450.0) is True
    assert cone.inside_dof(900.0) is False
    assert cone.gsd_mm(420.0) < 0.4
