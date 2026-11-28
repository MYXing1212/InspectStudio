# Copyright (c) 2026 InspectStudio Team. All rights reserved.
"""T06 P0-a2': single rejection source B -- multi-line vertical swath (E13).

Only `frame_width_station` changes between the two runs (nominal = the old
1.61x-wide gate, max = the declared station semantics). Everything else --
pose, fan, stripe, fidelity, normals -- is identical, so the delta is
attributable to one source only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import inspect_core as core

ROOT = Path(__file__).resolve().parents[1]
SENSORS = (ROOT / "configs" / "sensors.json").read_text(encoding="utf-8")


def _pose(z_mm: float) -> core.Pose:
    matrix = np.eye(4)
    matrix[1, 1] = -1.0
    matrix[2, 2] = -1.0
    matrix[2, 3] = z_mm
    return core.pose_from_matrix(matrix)


def _sensor(station) -> core.MultiLineStructuredLightSensor:
    params = core.MultiLineSensorParams.from_config(SENSORS)
    params.frame_width_station = station
    return core.MultiLineStructuredLightSensor(params)


def test_source_b_declared_max_tightens_the_vertical_gate():
    before = _sensor(core.FrameWidthStation.NOMINAL)
    after = _sensor(core.FrameWidthStation.MAX)
    assert after.params().frame_width_station == core.FrameWidthStation.MAX
    pose = _pose(610.0)  # nominal station: world z=610 -> sensor depth 610
    fp = core.FidelityProfile()

    # Stay on a stripe centre (line 58 at azimuth 0.15 deg) so the ONLY
    # possible rejection source is the vertical gate under test.
    x = 610.0 * np.tan(np.radians(0.15))
    n_before = n_after = 0
    newly_rejected = []
    for y in np.linspace(-320.0, 320.0, 65):
        point = [float(x), float(y), 0.0]
        normal = [0.0, 0.0, 1.0]
        a = before.is_measurable(point, normal, pose, fp)
        b = after.is_measurable(point, normal, pose, fp)
        n_before += int(a.measurable)
        n_after += int(b.measurable)
        if a.measurable and not b.measurable:
            newly_rejected.append((float(y), b.reason))

    assert n_after <= n_before
    assert newly_rejected, "E13 gate did not reject any point (dead branch)"
    assert {reason for _, reason in newly_rejected} == {"out_of_fov"}
    print(f"\n[P0-a2' attribution] before={n_before} after={n_after} "
          f"newly_rejected={len(newly_rejected)} "
          f"y_range=({min(y for y,_ in newly_rejected):.1f}, "
          f"{max(y for y,_ in newly_rejected):.1f})")


def test_far_station_math_follows_the_declared_max_semantics():
    params = core.MultiLineSensorParams.from_config(SENSORS)
    fan_half_deg = 0.5 * (params.line_count - 1) * params.line_spacing_deg
    far_station = 0.5 * params.frame_width_mm / np.tan(np.radians(fan_half_deg))
    assert far_station == pytest.approx(982.3, abs=1.0)
    # At the nominal station the corrected half-height is 198.7 mm, not 320.
    expected = 0.5 * params.frame_height_mm * params.working_distance_mm / far_station
    assert expected == pytest.approx(198.7, abs=1.0)
    assert 320.0 / expected == pytest.approx(1.61, abs=0.02)
