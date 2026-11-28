# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T06 P1 — heterodyne, Gray-code and U1–U6 unwrap criteria.

The tests target the *thresholds*, not just the happy path: U4 must flip across
zero margin, U5 across pi/2 residual, U6 across one finest fringe period, and
the codeword channel must not reject a clean direct image merely because we
normalised L_g away (design 06 §2.3.3–§2.4, V4/V5b/V11).
"""

from __future__ import annotations

import json
import math

import pytest

import inspect_core as core

from test_t06_p0b_radiometric import _pose, _predict, _sensor, radiometric_params


def _analysis(sigma=0.02):
    pattern = core.PatternPlan()
    pattern.periods_px = [8, 64, 512]
    return core.analyze_heterodyne(pattern, sigma)


def test_heterodyne_periods_and_gain_follow_2_8_and_2_10():
    a = _analysis()
    t1, t2, t3 = 8.0, 64.0, 512.0
    t12 = t1 * t2 / (t2 - t1)
    t23 = t2 * t3 / (t3 - t2)
    t123 = t12 * t23 / (t23 - t12)
    assert a.valid is True
    assert a.t12 == t12
    assert a.t23 == t23
    assert a.t123 == t123
    assert a.noise_gain == 2.0 * t123 / t1


def test_u4_margin_is_strict_and_flips_across_zero():
    a = _analysis()
    threshold = 0.5 * 2.0 * math.pi / (3.0 * a.noise_gain)
    below = _analysis(threshold * 0.99)
    above = _analysis(threshold * 1.01)
    assert below.margin_periods > 0.0
    assert above.margin_periods < 0.0
    assert core.measurement_failure_from_reason(
        "unwrap_order_ambiguity") == core.MeasurementFailure.UNWRAP_ORDER_AMBIGUITY


def test_short_or_degenerate_plan_never_judges_u4():
    pattern = core.PatternPlan()
    pattern.periods_px = [8]
    short = core.analyze_heterodyne(pattern, 1.0)
    assert short.valid is False
    assert short.margin_periods == 0.5
    pattern.periods_px = [8, 8, 16]
    assert core.analyze_heterodyne(pattern, 1.0).valid is False


def test_u4_rejects_an_unstable_coarse_order_in_the_prediction():
    params = radiometric_params()
    params.pattern.kind = core.PatternKind.PHASE_SHIFT
    params.pattern.codeword_bits = 0
    # Drive sigma_phi far past the C2 bound while keeping B non-zero.
    params.camera.read_noise_grey = 500.0
    prediction = _predict(_sensor(params))
    assert prediction.unwrap_noise_gain > 0.0
    assert prediction.unwrap_margin_periods < 0.0
    assert prediction.reason == "unwrap_order_ambiguity"


def test_u5_residual_flips_across_pi_over_two():
    # The pure kernel isolates U5 from U4: without a codeword the coarse order
    # multiplies sigma_phi by G; with one, only the finest phase noise remains.
    assert core.unwrap_residual_rad(1.0, 3.0, False) > 0.5 * math.pi
    assert core.unwrap_residual_rad(1.0, 3.0, True) < 0.5 * math.pi
    assert (core.measurement_failure_from_reason("unwrap_residual")
            == core.MeasurementFailure.UNWRAP_RESIDUAL)


def test_codeword_margin_uses_the_global_component_not_a_normalised_one():
    assert math.isinf(core.codeword_margin_ratio(1.0, 0.0, 0.0))
    assert core.codeword_margin_ratio(0.4, 0.0, 0.0) == 0.0
    assert core.codeword_margin_ratio(0.8, 0.4, 0.2) == pytest.approx(15.0)


def test_codeword_channel_accepts_clean_direct_image():
    params = radiometric_params()  # k = 0, in-focus stub
    params.pattern.codeword_bits = 10
    prediction = _predict(_sensor(params))
    assert prediction.reason == "ok"
    assert prediction.worst_bit_margin_ratio > 1.0
    assert prediction.unwrap_residual_rad < 0.5 * math.pi


def test_u6_crossing_one_finest_period_is_a_discontinuity():
    assert core.discontinuity_beyond_range(8.0, 8) is False
    assert core.discontinuity_beyond_range(8.01, 8) is True
    assert (core.measurement_failure_from_reason("discontinuity_beyond_range")
            == core.MeasurementFailure.DISCONTINUITY_BEYOND_RANGE)


def test_noise_tiers_keep_the_margin_ordered():
    margins = []
    for read_noise in (2.0, 4.0, 8.0):
        params = radiometric_params()
        params.pattern.kind = core.PatternKind.PHASE_SHIFT
        params.pattern.codeword_bits = 0
        params.camera.read_noise_grey = read_noise
        prediction = _predict(_sensor(params))
        margins.append(prediction.unwrap_margin_periods)
    assert margins[0] > margins[1] > margins[2]


def test_prediction_serializes_the_unwrap_diagnostics():
    params = radiometric_params()
    payload = json.loads(_predict(_sensor(params)).serialize_json())
    for key in ("unwrap_margin_periods", "unwrap_noise_gain",
                "phase_order_fraction", "worst_bit_margin_ratio",
                "unwrap_residual_rad"):
        assert key in payload, key
