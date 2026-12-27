# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T72 -- InfoField3D task-weighted differentiable information field integration.

Covers three layers:
* the vendored upstream core (analytic gradient vs finite differences,
  score-only volume evaluation, constrained SLSQP viewpoint search);
* the InspectStudio adapter (mesh sampling, task relevance modes, camera
  workspace, full run, four-stage Pillow dashboard);
* the Studio wiring (Ribbon token, pump commands, floating-window registry,
  optional main-canvas overlay, dependency/license evidence).
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim import (  # noqa: E402
    infofield3d,
    infofield_planner,
    infofield_view,
    scene_builder,
    studio_gui,
    studio_state,
    studio_ui,
)

DEMO_STL = ROOT / "configs" / "demo_part.stl"


# ---------------------------------------------------------------------------
# Fixtures: the demo part used by the Studio demo + one full InfoField run
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def demo_mesh():
    data = scene_builder.SceneBuilder().load_mesh(str(DEMO_STL))
    return (
        np.asarray(data.vertices, dtype=float).reshape(-1, 3),
        np.asarray(data.triangles, dtype=int).reshape(-1, 3),
    )


@pytest.fixture(scope="module")
def demo_result(demo_mesh):
    vertices, triangles = demo_mesh
    return infofield_planner.run_infofield(
        vertices,
        triangles,
        task_mode="targets",
        # two task targets on the demo part's base/boss region
        target_positions_mm=[[320.0, -130.0, 100.0], [360.0, -130.0, 160.0]],
        target_points=600,
        field_grid=(9, 9, 6),
        seed=7,
    )


# ---------------------------------------------------------------------------
# 1. Vendored core is the real InfoField3D algorithm
# ---------------------------------------------------------------------------
def test_vendored_core_analytic_gradient_matches_finite_differences():
    rng = np.random.default_rng(4)
    points = rng.normal(size=(180, 3)) * 0.08
    normals = rng.normal(size=(180, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    areas = np.full(180, 2.0e-4)
    scene = infofield3d.build_scene(points, normals, areas, max_units=40)
    field = scene.condition(np.linspace(0.2, 1.0, 180))

    x = np.array([0.16, -0.12, 0.25])
    value, gradient = infofield3d.value_and_gradient(x, field)
    eps = 1e-6
    fd = np.array(
        [
            (
                infofield3d.value_and_gradient(x + eps * axis, field)[0]
                - infofield3d.value_and_gradient(x - eps * axis, field)[0]
            )
            / (2.0 * eps)
            for axis in np.eye(3)
        ]
    )
    assert np.linalg.norm(gradient - fd) <= 1e-5 * max(1.0, np.linalg.norm(fd))
    assert value > 0.0

    candidates = rng.normal(size=(32, 3)) * 0.2
    fast = infofield3d.field_scores(field, candidates)
    slow = np.array([infofield3d.value_and_gradient(p, field)[0] for p in candidates])
    np.testing.assert_allclose(fast, slow, atol=1e-12, rtol=1e-10)


def test_vendored_recommend_respects_bounds_and_exclusion_ball_and_improves():
    rng = np.random.default_rng(5)
    points = rng.normal(size=(120, 3)) * 0.07
    normals = rng.normal(size=(120, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    scene = infofield3d.build_scene(points, normals, np.full(120, 2.0e-4), max_units=32)
    field = scene.condition(np.ones(120))
    bounds = np.array([[-0.5, 0.5], [-0.5, 0.5], [0.02, 0.9]])
    ball = (np.zeros(3), 0.30)
    start = np.array([0.38, -0.30, 0.45])
    start_value = infofield3d.value_and_gradient(start, field)[0]
    steps = []
    best, score = infofield3d.recommend(
        field, bounds, exclude=ball, start=start,
        callback=lambda p: steps.append(np.asarray(p, dtype=float).copy()),
    )
    assert score >= start_value - 1e-9
    assert np.all(best >= bounds[:, 0] - 1e-7) and np.all(best <= bounds[:, 1] + 1e-7)
    assert np.linalg.norm(best - ball[0]) >= ball[1] - 1e-6
    assert len(steps) >= 1
    # SLSQP mutations are the differentiable field's gradient, not a black box.
    assert "SLSQP" in (infofield3d.recommend.__doc__ or "")


# ---------------------------------------------------------------------------
# 2. Adapter: sampling / task weights / full pipeline / image
# ---------------------------------------------------------------------------
def test_surface_sampling_is_area_weighted_oriented_and_deterministic():
    vertices = np.array(
        [[0, 0, 0], [100, 0, 0], [100, 100, 0], [0, 100, 0]], dtype=float
    )
    triangles = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    p1, n1, a1 = infofield_planner.sample_surface(vertices, triangles, target_points=200, seed=3)
    p2, n2, a2 = infofield_planner.sample_surface(vertices, triangles, target_points=200, seed=3)
    p3, _n3, _a3 = infofield_planner.sample_surface(vertices, triangles, target_points=200, seed=9)
    assert p1.shape == (200, 3) and n1.shape == (200, 3) and a1.shape == (200,)
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_allclose(a1.sum(), 100.0 * 100.0, rtol=1e-9)  # square area mm^2
    assert np.all(np.abs(p1[:, 2]) < 1e-9)  # all samples lie on the surface
    assert np.all(n1[:, 2] > 0.99)  # counter-clockwise winding -> +Z normals
    assert not np.array_equal(p1, p3)
    with pytest.raises(ValueError):
        infofield_planner.sample_surface([], [])


def test_task_weight_modes_condition_the_field_faithfully(demo_mesh):
    vertices, triangles = demo_mesh
    points, normals, _areas = infofield_planner.sample_surface(
        vertices, triangles, target_points=300, seed=2
    )
    all_w, _note, _label = infofield_planner.task_weights("all", points, normals)
    assert np.allclose(all_w, 1.0)
    up_w, _note, _label = infofield_planner.task_weights("up", points, normals)
    up_mask = normals[:, 2] > 0.8
    side_mask = np.abs(normals[:, 2]) < 0.2
    if np.any(up_mask) and np.any(side_mask):
        assert up_w[up_mask].mean() > up_w[side_mask].mean()
    curv_w, _note, label = infofield_planner.task_weights("curvature", points, normals)
    assert label == "高曲率棱边"
    assert np.isfinite(curv_w).all() and np.all(curv_w > 0) and np.ptp(curv_w) > 0.1
    # A target placed on one sampled point makes that neighbourhood dominate.
    target = points[np.argmax(points[:, 2])][None, :]
    target_w, note, label = infofield_planner.task_weights(
        "targets", points, normals, target
    )
    nearest = int(np.argmin(np.linalg.norm(points - target[0], axis=1)))
    assert label == "检测目标附近" and "检测目标" in note
    assert target_w[nearest] == target_w.max()
    assert target_w.max() > target_w.min() + 0.2
    # No target points -> explicit curvature fallback, never invented targets.
    fallback, note, _label = infofield_planner.task_weights("targets", points, normals, None)
    assert "回退" in note
    np.testing.assert_allclose(fallback, curv_w)


def test_camera_workspace_and_start_pose_are_feasible():
    points = np.array([[0, 0, 0], [300, 0, 0], [0, 200, 0], [0, 0, 180]], dtype=float)
    ws = infofield_planner.camera_workspace(points, standoff_mm=500.0)
    assert ws["bounds_mm"].shape == (3, 2)
    assert ws["ball_radius_mm"] > ws["radius_mm"]
    assert ws["ball_radius_mm"] < ws["start_distance_mm"]
    start = infofield_planner.start_position(ws, yaw=-0.85, pitch=0.42)
    assert np.all(start >= ws["bounds_mm"][:, 0] - 1e-6)
    assert np.all(start <= ws["bounds_mm"][:, 1] + 1e-6)
    assert np.linalg.norm(start - ws["ball_center_mm"]) >= ws["ball_radius_mm"]
    # A top-down preset stays inside the same feasible box.
    top = infofield_planner.start_position(ws, yaw=-0.85, pitch=0.42, pitch_override=1.30)
    assert np.all(top >= ws["bounds_mm"][:, 0] - 1e-6)
    assert np.all(top <= ws["bounds_mm"][:, 1] + 1e-6)


def test_run_infofield_on_demo_part_is_feasible_improving_and_deterministic(demo_mesh, demo_result):
    result = demo_result
    assert result.task_mode == "targets"
    assert result.task_label == "检测目标附近"
    assert result.points_count == 600 and result.units > 4
    assert result.start_mm.shape == (3,) and result.best_mm.shape == (3,)
    assert result.path_mm.shape[1] == 3 and len(result.path_mm) >= 2
    assert np.allclose(result.path_mm[0], result.start_mm)
    assert np.allclose(result.path_mm[-1], result.best_mm, atol=1e-6)
    assert np.all(np.diff(result.path_scores) >= -1e-8)
    assert result.best_score >= result.start_score - 1e-9
    assert result.gain_fraction > 0.0  # a real optimisation trace, not a copy
    assert result.iterations >= 1
    assert np.all(result.best_mm >= result.bounds_mm[:, 0] - 1e-6)
    assert np.all(result.best_mm <= result.bounds_mm[:, 1] + 1e-6)
    assert np.linalg.norm(result.best_mm - result.ball_center_mm) >= result.ball_radius_mm - 1e-5
    assert result.field_grid_shape == (9, 9, 6)
    values = result.field_grid_values
    assert values.shape == (9, 9, 6)
    assert np.isfinite(values).all() and values.max() > 0.0
    assert len(result.workpiece_digest) == 16
    assert result.targets_used == 2

    payload = result.to_payload()
    assert payload["task_mode"] == "targets" and payload["points"] == 600
    assert payload["best_score"] == pytest.approx(result.best_score, rel=1e-5)
    lines = infofield_planner.summary_lines(result)
    assert any("J(x)" in line for line in lines)
    assert any("最优机位" in line for line in lines)

    # Determinism: same mesh/options -> identical field/optimisation numbers.
    vertices, triangles = demo_mesh
    again = infofield_planner.run_infofield(
        vertices, triangles, task_mode="targets",
        target_positions_mm=[[320.0, -130.0, 100.0], [360.0, -130.0, 160.0]],
        target_points=600, field_grid=(9, 9, 6), seed=7,
    )
    np.testing.assert_allclose(again.best_mm, result.best_mm)
    assert again.best_score == pytest.approx(result.best_score, rel=1e-9)
    assert again.path_mm.shape == result.path_mm.shape


def test_dashboard_placeholder_and_four_stages_render_real_figures(demo_result):
    placeholder = infofield_view.render_dashboard(None, "overview")
    assert placeholder.shape == (900, 1400, 3)
    assert placeholder.dtype == np.uint8 and placeholder.max() > 20

    overview = infofield_view.render_dashboard(demo_result, "overview")
    assert overview.shape == (900, 1400, 3)
    assert overview.std() > 5.0
    images = {"overview": overview}
    for stage in ("weights", "field", "feasible", "optimize"):
        image = infofield_view.render_dashboard(demo_result, stage)
        assert image.shape == (900, 1400, 3)
        assert image.std() > 5.0
        images[stage] = image
    # Four stages are genuinely different visualisations, not the same bitmap.
    for a, b in (("weights", "field"), ("field", "feasible"), ("feasible", "optimize")):
        assert not np.array_equal(images[a], images[b])
    assert not np.array_equal(images["overview"], images["weights"])


# ---------------------------------------------------------------------------
# 3. Studio wiring: Ribbon, pump, floating window guard, overlay, invalidation
# ---------------------------------------------------------------------------
def test_ribbon_and_pump_route_infofield_commands():
    items = {
        item.tag: item
        for page in studio_ui.RIBBON_PAGES
        for group in page.groups
        for item in group.items
    }
    item = items["btn_ribbon_infofield"]
    assert item.command == "infofield" and item.icon == "points"
    assert "InfoField3D" in item.tip and "information field" not in item.tip.lower()
    assert "infofield" in studio_ui.ribbon_commands()

    seen = []
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._toggle_infofield_window = lambda: seen.append("toggle")
    studio_gui._StudioWorkspace._run_ribbon_command(ws, "infofield")
    assert seen == ["toggle"]

    ws2 = object.__new__(studio_gui._StudioWorkspace)
    ws2._pending_commands = [
        "infofield:run", "infofield:stage", "infofield:overlay",
        "infofield:close", "infofield:show",
    ]
    routed = []
    ws2._handle_infofield_command = lambda action: routed.append(action)
    studio_gui._StudioWorkspace._pump_commands(ws2)
    assert routed == ["run", "stage", "overlay", "close", "show"]


def test_infofield_window_is_a_floating_view_like_console_and_preview_popup():
    assert "infofield_window" in studio_gui._FLOATING_VIEW_TAGS
    assert "preview_popout" in studio_gui._FLOATING_VIEW_TAGS


class _DpgFake:
    def __init__(self):
        self.values = {}
        self.set_calls = {}

    def does_item_exist(self, tag):
        return True

    def get_value(self, tag):
        return self.values.get(tag)

    def get_item_configuration(self, tag):
        return {"show": True}

    def set_value(self, tag, value):
        self.values[tag] = value
        self.set_calls[tag] = value


def _box_workpiece():
    verts = [
        [0, 0, 0], [100, 0, 0], [100, 80, 0], [0, 80, 0],
        [0, 0, 60], [100, 0, 60], [100, 80, 60], [0, 80, 60],
    ]
    tris = [
        [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
        [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0],
    ]
    return {"vertices": verts, "triangles": tris}


def test_mixin_run_infofield_plan_updates_result_texture_summary_and_overlay_version():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _DpgFake()
    ws.state = studio_state.StudioState()
    ws.payload = {}
    ws._yaw = -0.85
    ws._pitch = 0.42
    ws._infofield_result = None
    ws._infofield_open = False
    ws._infofield_stage = "overview"
    ws._infofield_overlay_enabled = True
    ws._infofield_overlay_version = 0
    ws._infofield_task_mode = "curvature"
    ws._infofield_start_key = "current"
    ws._infofield_image = None
    ws._infofield_last_error = ""
    ws._infofield_placeholder_reason = ""
    ws._infofield_window_ready = False
    ws._infofield_img_size = (1023, 658)
    ws._scene_signature_cache = object()
    ws._scene_dirty = False
    ws._preview_workpiece = lambda: _box_workpiece()  # type: ignore[method-assign]
    ws._planning_cone = lambda: types.SimpleNamespace(  # type: ignore[method-assign]
        standoff_mm=lambda: 500.0, fov_width_deg=45.0
    )
    ws._ensure_3d_scene = lambda: None  # type: ignore[method-assign]
    ws._refresh_labels = lambda: None  # type: ignore[method-assign]
    ws._log_event = lambda *a, **k: None  # type: ignore[method-assign]

    ws._run_infofield_plan()

    result = ws._infofield_result
    assert result is not None, ws._infofield_last_error
    assert result.task_mode == "curvature"
    assert result.points_count == 900
    assert ws._infofield_image is not None and ws._infofield_image.shape == (900, 1400, 3)
    assert "infofield_tex" in ws.dpg.set_calls
    assert ws._infofield_overlay_version == 1
    assert ws._scene_signature_cache is None and ws._scene_dirty is True
    assert "InfoField3D" in ws._status_hint
    assert "J(x)" in ws.dpg.set_calls["infofield_summary"]
    assert "运行失败" not in ws._infofield_last_error

    # A new workpiece invalidates the study, resets the image/text and bumps
    # the overlay token so the old path/frustum cannot survive in the scene.
    previous_image = ws._infofield_image
    ws._invalidate_infofield("工件已更换，请重新运行 InfoField3D")
    assert ws._infofield_result is None
    assert ws._infofield_overlay_version == 2
    assert "工件已更换" in ws._infofield_placeholder_reason
    assert "工件已更换" in ws.dpg.set_calls["infofield_summary"]
    assert ws._infofield_image is not None
    assert not np.array_equal(ws._infofield_image, previous_image)
    assert ws._infofield_scene_token()[:1] == (0,)


def test_overlay_geometries_are_added_only_for_the_current_workpiece(demo_mesh, demo_result):
    o3d = pytest.importorskip("open3d")
    vertices, triangles = demo_mesh
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.o3d = o3d
    ws.payload = {}
    ws.state = studio_state.StudioState()
    ws._imported_mesh = None
    ws._infofield_result = demo_result
    ws._infofield_overlay_enabled = True
    ws._infofield_overlay_version = 1
    ws._preview_workpiece = lambda: {  # type: ignore[method-assign]
        "vertices": vertices.tolist(), "triangles": triangles.tolist()
    }
    names = []
    ws._add_material = lambda name, geometry, shader="defaultLit", **kwargs: names.append(name)

    # Current digest matches -> all overlay layers; status is honest.
    assert ws._infofield_current_digest() == demo_result.workpiece_digest
    ws._add_infofield_overlay()
    assert names == [
        "infofield_weights", "infofield_path", "infofield_camera",
        "infofield_camera_start", "infofield_markers",
    ]
    geometries = {name: geom for name, geom, _shader, _opts in ws._infofield_overlay_geometries(demo_result)}
    assert len(geometries["infofield_weights"].points) == demo_result.points_count
    assert len(geometries["infofield_path"].lines) == len(demo_result.path_mm) - 1
    assert len(geometries["infofield_camera"].lines) == 8
    assert len(geometries["infofield_markers"].points) == 3

    # A different current workpiece (the box) must not inherit a stale overlay.
    names.clear()
    ws._preview_workpiece = lambda: _box_workpiece()  # type: ignore[method-assign]
    ws._add_infofield_overlay()
    assert names == []

    token_on = ws._infofield_scene_token()
    ws._infofield_overlay_enabled = False
    assert ws._infofield_scene_token() == (0, 0)
    ws._infofield_overlay_enabled = True
    ws._infofield_overlay_version = 2
    assert ws._infofield_scene_token() != token_on


# ---------------------------------------------------------------------------
# 4. Dependency / license evidence for the integrated algorithm
# ---------------------------------------------------------------------------
def test_scipy_and_infofield3d_are_registered_in_dependency_and_license_ledgers():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"scipy==1.18.1"' in text
    constraints = (ROOT / "requirements" / "constraints-py313-win-amd64.txt").read_text(encoding="utf-8")
    assert "scipy==1.18.1 --hash=sha256:" in constraints
    license_file = ROOT / "third_party" / "InfoField3D-LICENSE.txt"
    assert license_file.exists()
    assert "MIT License" in license_file.read_text(encoding="utf-8")
    source = (ROOT / "sim" / "infofield3d.py").read_text(encoding="utf-8")
    assert "InfoField3D" in source[:1200] and "MIT" in source[:1200]
    evidence = json.loads((ROOT / "docs" / "license-evidence.json").read_text(encoding="utf-8"))
    names = {item["name"]: item for item in evidence["direct_dependencies"]}
    assert names["scipy"]["status"] == "green" and names["scipy"]["license"] == "BSD-3-Clause"
    algorithms = {item["name"]: item for item in evidence["third_party_algorithms"]}
    assert algorithms["InfoField3D"]["status"] == "green"
    assert algorithms["InfoField3D"]["license"] == "MIT"
