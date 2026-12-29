"""T79: IntelX-style gain-frontier planning + JunctionAgent scan verdicts."""

from __future__ import annotations

import numpy as np
import pytest

from sim import planning_methods as pm
from sim import scan_verdict as sv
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


def _scene(**cone_overrides):
    vertices, triangles = _plane_grid()
    cone = pm.ScanCone(
        fov_width_deg=45.0, fov_height_deg=30.0, working_distance_mm=500.0,
        dof_min_mm=350.0, dof_max_mm=650.0, max_incidence_deg=45.0,
        detector_width_px=2048, max_gsd_mm=0.6,
    )
    for key, value in cone_overrides.items():
        object.__setattr__(cone, key, value)
    return pm.PlanningScene(pm.SurfaceModel(vertices, triangles, np.zeros((0, 3))), cone)


def test_gain_frontier_is_registered_in_planning_and_studio() -> None:
    assert "gain_frontier" in pm.PLANNING_METHODS
    assert pm.METHOD_LABELS["gain_frontier"]
    assert tuple(studio_state.PLANNING_METHODS) == tuple(pm.PLANNING_METHODS)
    state = studio_state.StudioState()
    assert studio_state.apply_action(
        state, {"kind": "planning_method", "value": "gain_frontier"}
    ) == "planning_method:gain_frontier"
    assert state.planning_method == "gain_frontier"


def test_gain_frontier_covers_plane_with_weakest_first_and_no_undecidable() -> None:
    scene = _scene()
    result = pm.plan(
        scene, "gain_frontier", spacing_mm=80.0, target_fraction=0.95, max_views=12
    )
    assert result.method == "gain_frontier"
    assert len(result.viewpoints) > 0
    assert result.coverage_fraction >= 0.9
    stats = result.stats
    assert stats["weakest_first"] is True
    assert stats["weakest_steps"] == len(result.viewpoints)
    assert stats["components_cleared"] == len(result.viewpoints)
    assert stats["undecidable_probes"] == 0
    verdicts = stats["verdicts"]
    assert verdicts["probes"] == stats["probes"]
    assert verdicts["undecidable"] == 0
    assert verdicts["covered"] + verdicts["uncovered"] == stats["probes"]
    assert verdicts["covered_fraction"] == pytest.approx(result.coverage_fraction, abs=0.05)
    assert all(view.gain > 0 for view in result.viewpoints)
    assert stats["first_branch"]["component_probes"] >= 1
    assert stats["first_branch"]["cover_count"] >= 1


def test_gain_frontier_is_deterministic() -> None:
    scene = _scene()
    first = pm.plan(scene, "gain_frontier", spacing_mm=80.0, max_views=8)
    second = pm.plan(scene, "gain_frontier", spacing_mm=80.0, max_views=8)
    assert [view.position_mm for view in first.viewpoints] == [
        view.position_mm for view in second.viewpoints
    ]
    assert first.coverage_fraction == second.coverage_fraction
    assert first.stats["verdicts"] == second.stats["verdicts"]


def test_gain_frontier_reports_structurally_undecidable_probes() -> None:
    scene = _scene()
    # Every candidate on the +X half is unreachable, so probes there have no
    # candidate view at all: those are *undecidable*, not ordinary uncovered.
    scene.reachable = lambda point, eye: bool(eye[0] < 0.0)
    result = pm.plan(scene, "gain_frontier", spacing_mm=80.0, max_views=8)
    assert result.audit.get("unreachable", 0) > 0
    verdicts = result.stats["verdicts"]
    assert verdicts["undecidable"] > 0
    assert result.stats["undecidable_probes"] == verdicts["undecidable"]
    assert (
        verdicts["undecidable"] + verdicts["covered"] + verdicts["uncovered"]
        == result.stats["probes"]
    )
    # Covered fraction only counts probes a selected view actually measures.
    assert result.coverage_fraction <= 1.0


def test_gain_frontier_rejects_negative_component_radius() -> None:
    scene = _scene()
    with pytest.raises(ValueError):
        pm.plan(scene, "gain_frontier", component_radius_mm=-1.0)


def test_gain_frontier_respects_max_views_and_zero_radius() -> None:
    scene = _scene()
    result = pm.plan(
        scene,
        "gain_frontier",
        spacing_mm=80.0,
        max_views=1,
        component_radius_mm=0.0,
    )
    assert len(result.viewpoints) == 1
    stats = result.stats
    assert stats["component_radius_mm"] == 0.0
    assert stats["weakest_steps"] == 1
    assert stats["components_cleared"] == 1
    assert stats["first_branch"]["component_probes"] == 1
    verdicts = stats["verdicts"]
    assert (
        verdicts["covered"] + verdicts["uncovered"] + verdicts["undecidable"]
        == stats["probes"]
    )
    assert result.coverage_fraction < 1.0


def test_scan_verdict_classification_and_summary() -> None:
    matrix = np.array(
        [
            [True, False, False, False],
            [False, True, False, False],
        ],
        dtype=bool,
    )
    codes, summary = sv.classify_scan_verdicts(matrix, selected=[0])
    assert codes.tolist() == [
        sv.VERDICT_COVERED,
        sv.VERDICT_UNCOVERED,
        sv.VERDICT_UNDECIDABLE,
        sv.VERDICT_UNDECIDABLE,
    ]
    assert summary["covered"] == 1
    assert summary["uncovered"] == 1
    assert summary["undecidable"] == 2
    assert summary["probes"] == 4
    assert summary["views"] == 2
    assert summary["selected_views"] == 1
    assert summary["covered_fraction"] == pytest.approx(0.25)
    assert summary["undecidable_fraction"] == pytest.approx(0.5)
    # No selection means every view is active: coverable probes are covered.
    full_codes, full_summary = sv.classify_scan_verdicts(matrix)
    assert full_codes.tolist() == [
        sv.VERDICT_COVERED,
        sv.VERDICT_COVERED,
        sv.VERDICT_UNDECIDABLE,
        sv.VERDICT_UNDECIDABLE,
    ]
    assert full_summary["covered"] == 2
    assert full_summary["uncovered"] == 0
    assert full_summary["undecidable"] == 2


def test_scan_verdict_handles_empty_inputs_and_out_of_range_selection() -> None:
    codes, summary = sv.classify_scan_verdicts(np.zeros((0, 0), dtype=bool))
    assert codes.size == 0
    assert summary["probes"] == 0
    assert summary["covered_fraction"] == 0.0
    matrix = np.array([[True, False], [True, True]], dtype=bool)
    codes, summary = sv.classify_scan_verdicts(matrix, selected=[-1, 99])
    assert codes.tolist() == [sv.VERDICT_UNCOVERED, sv.VERDICT_UNCOVERED]
    assert summary["selected_views"] == 0
    assert summary["uncovered"] == 2
    with pytest.raises(ValueError):
        sv.classify_scan_verdicts(np.array([True, False]))


def test_view_plan_summary_reports_undecidable_blind_spots() -> None:
    from sim import studio_gui

    result = pm.PlanResult(
        method="gain_frontier",
        viewpoints=[],
        coverage_fraction=0.5,
        path_length_mm=10.0,
        audit={},
        stats={"verdicts": {"undecidable": 3}},
    )
    text = studio_gui._StudioWorkspace._view_plan_text(result)
    assert "覆盖增益前沿" in text
    assert "无法判定 3" in text
    assert "不可判定" not in text
