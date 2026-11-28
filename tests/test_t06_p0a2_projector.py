# Copyright (c) 2026 InspectStudio Team. All rights reserved.
"""T06 P0-a2: single rejection source A -- the projector side.

Attribution is done by changing ONLY `projector_baseline_mm`: baseline 0 means
"no projector criterion" (the pre-a2 verdict), baseline 333 means the new
criterion. No other parameter, scene, pose or fidelity setting changes, so the
measured delta is attributable to one source and one source only.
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


def _sensor(baseline_mm: float) -> core.AreaStructuredLightSensor:
    params = core.AreaSensorParams.from_config(SENSORS)
    params.projector_baseline_mm = baseline_mm
    return core.AreaStructuredLightSensor(params)


def _grid():
    for row in range(13):
        for col in range(13):
            x = -170.0 + 340.0 * col / 12.0
            y = -95.0 + 190.0 * row / 12.0
            # z=100 -> sensor depth 390 mm (inside DOF, near the near end,
            # where the projector sits off-axis enough to reject corners).
            yield np.array([x, y, 100.0]), np.array([0.0, 0.0, 1.0])


def test_projector_baseline_is_resolved_with_provenance():
    params = core.AreaSensorParams.from_config(SENSORS)
    assert params.projector_baseline_mm == pytest.approx(333.0)
    assert params.projector_baseline_mm > 0.0  # never silently disabled


def test_source_a_only_tightens_the_measurable_set():
    """Directional assertion from design §7.4 template C: `<=`, never `==`."""
    before = _sensor(0.0)
    after = _sensor(333.0)
    pose = _pose(490.0)
    fp = core.FidelityProfile()
    fp.level = core.FidelityLevel.MID

    n_before = n_after = 0
    newly_rejected = []
    relaxed = []
    for point, normal in _grid():
        a = before.is_measurable(point.tolist(), normal.tolist(), pose, fp)
        b = after.is_measurable(point.tolist(), normal.tolist(), pose, fp)
        n_before += int(a.measurable)
        n_after += int(b.measurable)
        if a.measurable and not b.measurable:
            newly_rejected.append(b.reason)
        if b.measurable and not a.measurable:
            relaxed.append((point.tolist(), a.reason, b.reason))

    assert n_after <= n_before, f"{len(relaxed)} points became measurable"
    assert not relaxed
    # A non-empty rejection set is mandatory: a criterion that rejects nothing
    # on the golden grid is E1's dead branch again.
    assert newly_rejected, "projector criterion rejected no point (dead branch)"
    assert set(newly_rejected) <= {"projector_incidence", "projector_outside_fov"}
    print(f"\n[P0-a2 attribution] grid=169 before={n_before} after={n_after} "
          f"newly_rejected={len(newly_rejected)} "
          f"reasons={sorted(set(newly_rejected))}")


def test_low_fidelity_disables_the_projector_source_entirely():
    pose = _pose(490.0)
    fp = core.FidelityProfile()
    fp.level = core.FidelityLevel.LOW
    before = _sensor(0.0)
    after = _sensor(333.0)
    for point, normal in _grid():
        a = before.is_measurable(point.tolist(), normal.tolist(), pose, fp)
        b = after.is_measurable(point.tolist(), normal.tolist(), pose, fp)
        assert a.measurable == b.measurable
        assert a.quality == pytest.approx(b.quality)


def test_projector_shadow_requires_the_scene_mesh():
    """The shadow half of source A: only the wall changes, not the camera ray."""
    sensor = _sensor(333.0)
    pose = _pose(490.0)
    fp = core.FidelityProfile()
    fp.level = core.FidelityLevel.MID
    point = np.array([0.0, 0.0, 0.0])
    scene = core.Scene()
    assert sensor.projector_shadowed(point.tolist(), pose, scene, fp) is False

    # Triangle on the projector->point ray at its midpoint, tilted so it does
    # not intersect the camera ray (which runs straight down x=0).
    centre = np.array([166.5, 0.0, 245.0])
    ray = np.array([-333.0, 0.0, -490.0])
    ray /= np.linalg.norm(ray)
    perp = np.array([490.0, 0.0, -333.0])
    perp /= np.linalg.norm(perp)
    wall = core.Mesh()
    wall.vertices = [
        (centre + 30.0 * perp).tolist(),
        (centre - 30.0 * perp).tolist(),
        (centre + 30.0 * np.array([0.0, 1.0, 0.0])).tolist(),
    ]
    wall.triangles = [[0, 1, 2]]
    scene.obstacles = [wall]
    assert sensor.projector_shadowed(point.tolist(), pose, scene, fp) is True

    # low switches this off without touching the geometry.
    fp.level = core.FidelityLevel.LOW
    assert sensor.projector_shadowed(point.tolist(), pose, scene, fp) is False
