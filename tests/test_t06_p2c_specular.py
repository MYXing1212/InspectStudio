# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T06 S5/S6 — high-fidelity Phong glare is a point-level rejection.

The enum `MeasurementFailure.kSpecularGlare` already existed, but nothing ever
emitted it. These tests pin the missing half-vector/lobe decision and the
design's fidelity rule: low/mid keep the Lambert-type path; only high rejects.
"""

from __future__ import annotations

import json
import math

import numpy as np

import inspect_core as core

from test_t06_p0b_radiometric import _predict, _sensor


def _profile(level):
    profile = core.FidelityProfile()
    profile.level = level
    return profile


def _phong_params(roughness_rad, specular_fraction=0.5):
    params = core.ImagingParams()
    params.mode = core.ImagingMode.RADIOMETRIC
    params.camera.intrinsics.width_px = 1920
    params.camera.intrinsics.height_px = 1080
    params.camera.intrinsics.fx_px = 1400.0
    params.camera.intrinsics.fy_px = 1400.0
    params.camera.intrinsics.cx_px = 960.0
    params.camera.intrinsics.cy_px = 540.0
    params.camera.aperture_na = 0.05
    params.camera.focus_distance_mm = 490.0
    params.camera.read_noise_grey = 2.0
    params.camera.full_well_grey = 4095.0
    params.camera.shot_noise_grey_ref = 20.0
    params.camera.exposure_gain = 1.0
    params.projector.intrinsics.width_px = 1920
    params.projector.intrinsics.height_px = 1080
    params.projector.intrinsics.fx_px = 1400.0
    params.projector.intrinsics.fy_px = 1400.0
    params.projector.intrinsics.cx_px = 960.0
    params.projector.intrinsics.cy_px = 540.0
    params.projector.aperture_na = 0.05
    params.projector.focus_distance_mm = 490.0
    params.projector.black_level_grey = 5.0
    params.pattern.kind = core.PatternKind.PHASE_SHIFT_WITH_CODEWORD
    params.pattern.steps = 4
    params.pattern.periods_px = [8, 64, 512]
    params.default_material.albedo = 0.5
    params.default_material.brdf = core.Brdf.PHONG
    params.default_material.specular_fraction = specular_fraction
    params.default_material.roughness_rad = roughness_rad
    params.modulation_reference_grey = 180.0
    params.quality_reference_mm = 0.003
    params.reference_distance_mm = 490.0
    params.blur_coefficient = 0.0
    return params


def _half_angle_rad():
    """Angle between the test normal (0,0,-1) and the Phong half vector."""
    baseline = _sensor().params().projector_baseline_mm
    depth = 490.0
    to_camera = np.array([0.0, 0.0, -1.0])
    to_projector = np.array([baseline, 0.0, -depth])
    to_projector /= np.linalg.norm(to_projector)
    half = to_camera + to_projector
    half /= np.linalg.norm(half)
    normal = np.array([0.0, 0.0, -1.0])
    return math.acos(float(np.clip(abs(np.dot(normal, half)), -1.0, 1.0)))


def _result(roughness_rad, level, specular_fraction=0.5):
    sensor = _sensor()
    sensor.set_imaging(_phong_params(roughness_rad, specular_fraction))
    return _predict(sensor, fp=_profile(level))


def test_high_fidelity_phong_rejects_when_the_lobe_hits_the_camera():
    angle = _half_angle_rad()
    inside = _result(angle + 0.05, core.FidelityLevel.HIGH)
    assert inside.measurable is False
    assert inside.reason == "specular_glare"


def test_high_fidelity_phong_accepts_just_outside_the_lobe():
    angle = _half_angle_rad()
    outside = _result(max(0.0, angle - 0.05), core.FidelityLevel.HIGH)
    assert outside.measurable is True
    assert outside.reason == "ok"


def test_mid_fidelity_never_applies_the_glare_rejection():
    angle = _half_angle_rad()
    result = _result(angle + 0.2, core.FidelityLevel.MID)
    assert result.measurable is True
    assert result.reason != "specular_glare"


def test_lambert_never_applies_the_glare_rejection():
    params = _phong_params(_half_angle_rad() + 0.2)
    params.default_material.brdf = core.Brdf.LAMBERT
    sensor = _sensor()
    sensor.set_imaging(params)
    result = _predict(sensor, fp=_profile(core.FidelityLevel.HIGH))
    assert result.measurable is True
    assert result.reason != "specular_glare"


def test_zero_specular_fraction_is_not_a_glare_condition():
    result = _result(_half_angle_rad() + 0.2, core.FidelityLevel.HIGH,
                     specular_fraction=0.0)
    assert result.measurable is True
    assert result.reason != "specular_glare"


def test_glare_reason_maps_to_the_stable_failure_code():
    angle = _half_angle_rad()
    result = _result(angle + 0.05, core.FidelityLevel.HIGH)
    payload = json.loads(result.serialize_json())
    assert payload["reason"] == "specular_glare"
    code = core.measurement_failure_from_reason(payload["reason"])
    assert code == core.MeasurementFailure.SPECULAR_GLARE
    assert core.measurement_failure_name(code) == "specular_glare"
