"""T06 P0-a1 ① — fan-label fix with acceptance set UNCHANGED (design §2.5.4 / V3a).

The multi-line sensor used to carry a dead lateral ``|x| > halfWidth`` branch
and reported fan-exterior points as ``between_lines``. Both are wrong: the fan
clamp below is strictly tighter, so the lateral branch could never fire, and a
point outside the fan cannot be rescued by nudging half a line spacing.

This module re-derives the PRE-FIX verdict in pure Python from the same public
parameters, then asserts:
  * V3a: ``measurable`` and ``quality`` are bit-for-bit identical to the old
    kernel on a dense grid (only ``reason`` is allowed to change);
  * the only reason strings that changed are the two named in the design;
  * fan-exterior points now say ``out_of_fov`` (not ``between_lines``), while
    genuine line-gap points keep ``between_lines``.

Nothing here touches coverage / trajectory output — the golden SHA256 gate is
covered by the existing T04 tests.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import inspect_core as core

ROOT = Path(__file__).resolve().parents[1]
SENSORS = (ROOT / "configs" / "sensors.json").read_text(encoding="utf-8")

HALF_FAN_DEG = 0.5 * (116 - 1) * 0.30  # 17.25 deg from config line_count/spacing


def _identity_pose():
    """Sensor at origin, optical +Z along world +Z: p_sensor == p_world."""
    return core.pose_from_matrix(np.eye(4))


@pytest.fixture(scope="module")
def multiline():
    return core.make_multiline_sensor(SENSORS)


def _params():
    return json.loads(SENSORS)["sensors"]["multi_line_structured_light"]


def _legacy_verdict(p_sensor, spacing=0.30, line_count=116, stripe=3.0,
                    frame_width=610.0, frame_height=640.0, wd=610.0,
                    dof=(300.0, 900.0), max_inc=45.0):
    """Reimplementation of the pre-P0-a1 kernel, from public parameters only.

    Mirrors SensorModel.cpp at commit 8d36f4b: lateral |x| branch, |y| branch,
    nearest-line clamp reporting between_lines, stripe gap reporting
    between_lines. ``fp`` is the default profile (no degradation), so the
    quality formula reduces to the raw score exactly.
    """
    x, y, depth = p_sensor
    if not depth > 0.0:
        return False, 0.0, "behind_sensor"
    if depth < dof[0] or depth > dof[1]:
        return False, 0.0, "out_of_dof"

    scale = depth / wd
    half_width = 0.5 * frame_width * scale
    half_height = 0.5 * frame_height * scale
    if abs(x) > half_width or abs(y) > half_height:
        return False, 0.0, "out_of_fov"

    azimuth = np.degrees(np.arctan2(x, depth))
    half_stripe = np.degrees(np.arctan(0.5 * stripe / depth))
    centred = azimuth + 0.5 * (line_count - 1) * spacing
    line_index = centred / spacing
    nearest = round(line_index)
    if nearest < 0 or nearest > line_count - 1:
        return False, 0.0, "between_lines"  # <- old (wrong) label
    offset = abs(line_index - nearest) * spacing
    if offset > half_stripe:
        return False, 0.0, "between_lines"

    # normal == [0,0,1] == optical axis under identity pose -> incidence 0 deg
    incidence = 0.0
    if max_inc > 0.0 and incidence > max_inc:
        return False, 0.0, "incidence"
    stripe_ratio = min(1.0, max(0.0, offset / half_stripe)) if half_stripe > 0 else 0.0
    inc_ratio = incidence / max_inc if max_inc > 0 else 0.0
    raw = 1.0 - 0.35 * stripe_ratio - 0.65 * inc_ratio
    if not raw > 0.0:
        return False, 0.0, "quality"
    return True, raw, "ok"


def _grid_points():
    """Dense grid spanning DOF, full fan, and beyond — including dead-branch zone."""
    pts = []
    for depth in (320.0, 450.0, 610.0, 880.0):
        # sweep x across and beyond both the fan edge and the old halfWidth
        for x in np.linspace(-0.6 * depth, 0.6 * depth, 41):
            for y in (0.0, 0.3 * depth, -0.55 * depth):
                pts.append((float(x), float(y), depth))
    return pts


def test_v3a_measurable_and_quality_are_bitwise_identical(multiline):
    """The whole point of a1: acceptance set must not move by one bit."""
    fp = core.FidelityProfile()
    pose = _identity_pose()
    changed_reasons = set()
    for x, y, depth in _grid_points():
        # Sensor pose at origin: p_sensor.x/y/z == world x/y/z.
        fresh = multiline.is_measurable([x, y, depth], [0.0, 0.0, 1.0], pose, fp)
        old = _legacy_verdict((x, y, depth))
        assert fresh.measurable == old[0], (
            f"measurable flipped at {(x, y, depth)}: {old[2]} -> {fresh.reason}")
        assert abs(fresh.quality - old[1]) < 1e-12, (
            f"quality moved at {(x, y, depth)}: {old[1]} -> {fresh.quality}")
        if fresh.reason != old[2]:
            changed_reasons.add((old[2], fresh.reason))

    # Only the two sanctioned relabels may appear, and in the right direction.
    assert changed_reasons == {("between_lines", "out_of_fov")}, changed_reasons


def test_fan_exterior_points_are_out_of_fov(multiline):
    """Beyond the physical fan edge the reason must be out_of_fov, not a line gap."""
    fp = core.FidelityProfile()
    pose = _identity_pose()
    # At d=610, fan half-edge ~189.4 mm; pick x beyond it but within old halfWidth 305.
    checked = 0
    for x in (200.0, 250.0, 300.0):
        verdict = multiline.is_measurable([x, 0.0, 610.0], [0.0, 0.0, 1.0], pose, fp)
        assert verdict.measurable is False
        assert verdict.reason == "out_of_fov", (x, verdict.reason)
        checked += 1
    assert checked == 3


def test_line_gap_points_keep_between_lines(multiline):
    """A genuine inter-stripe gap must still report between_lines."""
    fp = core.FidelityProfile()
    pose = _identity_pose()
    spacing = 0.30
    # Midway between two lines: line_index = 58.5 -> offset = 0.15 deg, while
    # half stripe = atan(1.5/610) ~= 0.141 deg -> genuine gap. azimuth 0.30
    # keeps the nearest line (58/59) inside [0,115], so the fan clamp does not
    # fire first and the point stays a real between_lines case.
    azimuth = 0.30  # deg, one full spacing
    x = 610.0 * np.tan(np.radians(azimuth))
    verdict = multiline.is_measurable([x, 0.0, 610.0], [0.0, 0.0, 1.0], pose, fp)
    assert verdict.measurable is False
    assert verdict.reason == "between_lines", verdict.reason
