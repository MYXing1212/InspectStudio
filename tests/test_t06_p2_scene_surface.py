# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T06 P2 — coverage must evaluate the surface the ray actually hit.

Before this step the evaluator called predictMeasurement at the nominal target
sample even when a workpiece existed. That made `footprintBasis=kNominalPlane`
an honest label but prevented the coverage number from reflecting a surface at
a different standoff. These tests pin both branches: empty scene keeps the
nominal plane (and zero deviation), real geometry switches to kSceneSurface
and derives the point/normal from the mesh intersection.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import inspect_core as core

from test_t03_core import fidelity_profile, looking_down, plane_target
from test_t06_p0b_radiometric import _plane_scene

ROOT = Path(__file__).resolve().parents[1]
SENSORS = (ROOT / "configs" / "sensors.json").read_text(encoding="utf-8")


def _sensor():
    return core.make_area_sensor(SENSORS)


def _center_target(z_mm):
    """One on-axis sample; its ray distance equals the z separation exactly."""
    samples = core.SamplePointSet()
    samples.positions = [[0.0, 0.0, z_mm]]
    samples.normals = [[0.0, 0.0, 1.0]]
    samples.weights = [1.0]
    samples.ids = ["center"]
    tolerance = core.Tolerance()
    tolerance.position_tol_mm = 0.05
    tolerance.angular_tol_rad = 0.35
    tolerance.coverage_threshold = 1.0
    target = core.DetectionTarget()
    target.id = "target_center"
    target.kind = core.TargetKind.CAD_FACE
    target.samples = samples
    target.tolerance = tolerance
    return target


def _report(scene, target=None):
    return core.AreaCoverageEvaluator().evaluate(
        [target or plane_target(z_mm=0.0)], [looking_down(490.0)],
        _sensor(), scene, fidelity_profile())


def test_empty_scene_keeps_the_nominal_basis():
    report = _report(core.Scene())
    assert report.footprint_basis == core.FootprintBasis.NOMINAL_PLANE
    assert report.standoff_deviation_mm == 0.0
    assert report.global_coverage > 0.0


def test_workpiece_switches_to_scene_surface():
    report = _report(_plane_scene(z=0.0), _center_target(0.0))
    assert report.footprint_basis == core.FootprintBasis.SCENE_SURFACE
    assert report.standoff_deviation_mm < 1e-6
    assert report.global_coverage > 0.0


def test_offset_workpiece_is_hit_but_out_of_standoff():
    report = _report(_plane_scene(z=200.0), _center_target(200.0))
    assert report.footprint_basis == core.FootprintBasis.SCENE_SURFACE
    # Pose sits at z=490 and the formal working distance is 490 mm. The ray
    # lands on z=200 (290 mm standoff), so the signed deviation is -200 mm.
    assert report.standoff_deviation_mm == pytest.approx(-200.0)
    # Hitting the real surface is not the same as measuring it: 290 mm is
    # outside the configured depth of field, so no point may be covered.
    assert report.global_coverage == 0.0
    missing = int(core.MeasurementFailure.NO_SURFACE_HIT)
    assert all(code != missing for code in report.per_point_worst_failure)
    assert any(code != 0 for code in report.per_point_worst_failure)


def test_no_surface_hit_is_recorded_not_silently_measured():
    report = _report(_plane_scene(z=-1000.0), _center_target(0.0))
    assert report.footprint_basis == core.FootprintBasis.SCENE_SURFACE
    assert report.global_coverage == 0.0
    missing = int(core.MeasurementFailure.NO_SURFACE_HIT)
    assert all(code == missing for code in report.per_point_worst_failure)


def test_first_hit_on_a_different_surface_does_not_cover_the_target():
    """A ray landing on another face must not be credited to the sample.

    The sample sits 20 mm below the top face (an underside point hidden by the
    part). The camera ray is clear and hits the top face at the nominal 490 mm
    standoff, so the hit itself is valid -- but it acquired the top face, not
    the requested sample. Before the surface-match gate this reported full
    coverage for a target the scanner cannot see.
    """
    samples = core.SamplePointSet()
    samples.positions = [[0.0, 0.0, -20.0]]
    samples.normals = [[0.0, 0.0, -1.0]]
    samples.weights = [1.0]
    samples.ids = ["hidden_under_top"]
    tolerance = core.Tolerance()
    tolerance.position_tol_mm = 0.05
    tolerance.angular_tol_rad = 0.35
    tolerance.coverage_threshold = 1.0
    target = core.DetectionTarget()
    target.id = "target_under_top"
    target.kind = core.TargetKind.CAD_FACE
    target.samples = samples
    target.tolerance = tolerance

    report = _report(_plane_scene(z=0.0), target)
    assert report.footprint_basis == core.FootprintBasis.SCENE_SURFACE
    assert report.global_coverage == 0.0
    assert report.per_point_covered == [False]
    assert report.per_point_worst_failure[0] == int(
        core.MeasurementFailure.SURFACE_MISMATCH
    )


def test_scene_surface_report_is_byte_deterministic():
    scene = _plane_scene(z=0.0)
    first = _report(scene, _center_target(0.0)).to_json()
    second = _report(scene, _center_target(0.0)).to_json()
    assert first == second


def test_footprint_basis_serializes_as_a_stable_string():
    payload = json.loads(_report(_plane_scene(z=0.0), _center_target(0.0)).to_json())
    assert payload["footprintBasis"] == "kSceneSurface"
    assert isinstance(payload["footprintBasis"], str)
    assert payload["standoffDeviationMm"] == pytest.approx(0.0, abs=1e-6)


def _one_sample_target(normal):
    samples = core.SamplePointSet()
    samples.positions = [[0.0, 0.0, 0.0]]
    samples.normals = [list(normal)]
    samples.weights = [1.0]
    samples.ids = ["sheet_point"]
    tolerance = core.Tolerance()
    tolerance.position_tol_mm = 0.05
    tolerance.angular_tol_rad = 0.35
    tolerance.coverage_threshold = 1.0
    target = core.DetectionTarget()
    target.id = "target_sheet"
    target.kind = core.TargetKind.CAD_FACE
    target.samples = samples
    target.tolerance = tolerance
    return target


@pytest.mark.parametrize("scene_factory", [core.Scene, lambda: _plane_scene(z=0.0)])
def test_a_sample_viewed_from_behind_is_not_covered(scene_factory):
    """Open sheet: the ray lands on the sample itself, from its back side.

    The sensor predicates use |cos(incidence)|, so before the back-face gate
    the planner credited the underside normal (-Z) to a sensor above the sheet,
    while the Studio overlay and the native measurability chain rejected it.
    """
    behind = _report(scene_factory(), _one_sample_target((0.0, 0.0, -1.0)))
    assert behind.global_coverage == 0.0
    assert behind.per_point_worst_failure[0] == int(core.MeasurementFailure.INCIDENCE)

    facing = _report(scene_factory(), _one_sample_target((0.0, 0.0, 1.0)))
    assert facing.global_coverage == pytest.approx(1.0)
