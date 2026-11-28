# Copyright (c) 2026 InspectStudio Team. All rights reserved.
"""T06 P0-a3: footprint-basis declaration is SHAPE ONLY.

The two new CoverageReport keys must not change a single existing value or
shake any coverage number. The byte-level hash gate lives in the two golden
trajectory tests (test_t04_external_axis.py / test_t04_l3_fallback_contract.py);
this file pins the contract at the report and footprint level.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import inspect_core as core

ROOT = Path(__file__).resolve().parents[1]
SENSORS = (ROOT / "configs" / "sensors.json").read_text(encoding="utf-8")

#: Frozen key set before P0-a3. The test below refuses any *additional* key,
#: so "only the declared stage keys were added" is an assertion, not a claim in
#: a commit log. P0-a3 added two, P0-b added three more.
PRE_A3_KEYS = {
    "backend", "diagnostic", "dispatch", "global_coverage",
    "per_point_best_quality", "per_point_covered", "per_pose_gain",
    "per_target_coverage", "selected_pose_indices", "sweep_phases_used",
    "uncovered_point_ids",
}
NEW_KEYS = {
    "footprintBasis", "standoffDeviationMm",
    "imagingDiagnostic", "per_point_best_sigma_mm", "per_point_worst_failure",
}


def _looking_down(z_mm: float) -> core.Pose:
    matrix = np.eye(4)
    matrix[1, 1] = -1.0
    matrix[2, 2] = -1.0
    matrix[2, 3] = z_mm
    return core.pose_from_matrix(matrix)


def test_coverage_report_adds_only_the_declared_shape_only_keys():
    payload = json.loads(core.CoverageReport().to_json())
    assert set(payload) == PRE_A3_KEYS | NEW_KEYS
    # Stable strings, never enum ordinals (design §7.4 prerequisite ①).
    assert payload["footprintBasis"] == "kNominalPlane"
    assert payload["standoffDeviationMm"] == 0.0
    assert isinstance(payload["footprintBasis"], str)
    assert isinstance(payload["standoffDeviationMm"], float)
    # P0-b additions keep fail-closed defaults on a bare report.
    assert payload["imagingDiagnostic"] == "geometric_proxy"
    assert payload["per_point_best_sigma_mm"] == []
    assert payload["per_point_worst_failure"] == []


def test_report_fields_are_mutable_but_remain_stable_strings():
    report = core.CoverageReport()
    report.footprint_basis = core.FootprintBasis.SCENE_SURFACE
    report.standoff_deviation_mm = -12.5
    payload = json.loads(report.to_json())
    assert payload["footprintBasis"] == "kSceneSurface"
    assert payload["standoffDeviationMm"] == -12.5
    # Round trip through the enum's stable spelling, not its integer value.
    assert core.FootprintBasis.NOMINAL_PLANE != core.FootprintBasis.SCENE_SURFACE


@pytest.mark.parametrize("factory,working_distance", [
    (core.make_area_sensor, 490.0),
    (core.make_multiline_sensor, 610.0),
])
def test_v13_a1_sample_footprint_lies_on_the_nominal_plane(factory,
                                                             working_distance):
    """The contract from §2.5.5: every point has z == working_distance_mm.

    This is what makes `footprintBasis=kNominalPlane` an honest declaration
    instead of an arbitrary label. It is deliberately a per-point assertion,
    not a count or a mean.
    """
    sensor = factory(SENSORS)
    params = (core.AreaSensorParams if factory is core.make_area_sensor
              else core.MultiLineSensorParams).from_config(SENSORS)
    assert params.working_distance_mm == working_distance

    pose = _looking_down(working_distance)
    footprint = sensor.sample_footprint(pose, core.FidelityProfile())
    # The binding flattens Vec3Vec and returns WORLD coordinates. Bring them
    # back into the sensor frame to check the nominal-plane contract.
    inverse = np.linalg.inv(np.asarray(core.pose_matrix(pose), dtype=float))
    points = np.asarray(footprint.points, dtype=float).reshape(-1, 3)
    local = np.column_stack((points, np.ones(len(points)))) @ inverse.T
    assert points.shape[1] == 3
    assert len(points) > 0
    assert np.all(local[:, 2] == pytest.approx(working_distance, abs=1e-9))
