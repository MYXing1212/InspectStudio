"""T06 P0-b — radiometric forward chain (design §6 / §4 V1, V5, V7, V10).

The geometric proxy is deliberately kept byte-equivalent for the default
configuration; this module switches a sensor to kRadiometric explicitly and
verifies the physical chain with scale laws rather than magic numbers:
  * sigma ∝ sigma_I, 1/B, Z^2, 1/b, T_1 and N^-1/2;
  * point-level and frame-level paths share one covariance kernel (V7);
  * degradation knobs never improve sigma / bias / invalid count (V10).
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import inspect_core as core

ROOT = Path(__file__).resolve().parents[1]
SENSORS = (ROOT / "configs" / "sensors.json").read_text(encoding="utf-8")


def _pose():
    return core.pose_from_matrix(np.eye(4))


def radiometric_params():
    """A fully-stubbed optical config. Every number is passed in, none inferred."""
    params = core.ImagingParams()
    params.mode = core.ImagingMode.RADIOMETRIC

    cam = params.camera
    cam.intrinsics.width_px = 1920
    cam.intrinsics.height_px = 1080
    cam.intrinsics.fx_px = 1400.0
    cam.intrinsics.fy_px = 1400.0
    cam.intrinsics.cx_px = 960.0
    cam.intrinsics.cy_px = 540.0
    cam.aperture_na = 0.05
    cam.focus_distance_mm = 490.0
    cam.read_noise_grey = 2.0
    cam.full_well_grey = 4095.0
    cam.shot_noise_grey_ref = 20.0
    cam.exposure_gain = 1.0

    proj = params.projector
    proj.intrinsics.width_px = 1920
    proj.intrinsics.height_px = 1080
    proj.intrinsics.fx_px = 1400.0
    proj.intrinsics.cx_px = 960.0
    proj.intrinsics.cy_px = 540.0
    proj.aperture_na = 0.05
    proj.focus_distance_mm = 490.0
    proj.black_level_grey = 5.0

    params.pattern.kind = core.PatternKind.PHASE_SHIFT_WITH_CODEWORD
    params.pattern.steps = 4
    params.pattern.periods_px = [8, 64, 512]
    params.default_material.albedo = 0.5
    params.modulation_reference_grey = 180.0
    params.quality_reference_mm = 0.003
    params.reference_distance_mm = 490.0
    params.blur_coefficient = 0.0  # in-focus stub; defocus is swept separately
    params.interreflection_phase_rad = 0.0
    params.calib_baseline_sigma_mm = 0.0
    params.calib_rotation_sigma_rad = 0.0
    params.calib_focal_sigma_px = 0.0
    return params


def _sensor(params=None):
    sensor = core.make_area_sensor(SENSORS)
    sensor.set_imaging(params or radiometric_params())
    return sensor


def _predict(sensor, depth=490.0, normal=(0.0, 0.0, -1.0), fp=None):
    return sensor.predict_measurement([0.0, 0.0, depth], list(normal),
                                      _pose(), fp or core.FidelityProfile())


def _slope(xs, ys):
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mean_x = sum(lx) / len(lx)
    mean_y = sum(ly) / len(ly)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(lx, ly))
    denominator = sum((x - mean_x) ** 2 for x in lx)
    return numerator / denominator


def _plane_scene(z=490.0):
    mesh = core.Mesh()
    mesh.id = "plane"
    mesh.vertices = [
        [-1000.0, -1000.0, z],
        [1000.0, -1000.0, z],
        [1000.0, 1000.0, z],
        [-1000.0, 1000.0, z],
    ]
    mesh.normals = [[0.0, 0.0, -1.0]] * 4
    mesh.triangles = [[0, 1, 2], [0, 2, 3]]
    scene = core.Scene()
    scene.workpiece = mesh
    return scene


# ---------------------------------------------------------------------------
# V1 / smoke: a flat normal-incidence target predicts a finite, positive sigma
# ---------------------------------------------------------------------------

def test_radiometric_point_is_measurable_with_attributable_budget():
    pred = _predict(_sensor())
    assert pred.availability == core.MeasurementAvailability.RADIOMETRIC
    assert pred.measurable is True
    assert pred.reason == "ok"
    assert pred.quality > 0.0
    assert pred.modulation_grey > 0.0
    assert pred.sigma_normal_mm > 0.0
    assert pred.lateral_limit_mm == pytest.approx(490.0 / 1400.0)
    terms = json.loads(pred.variance_terms_json())
    assert "phase_noise" in terms
    assert "calib_intrinsic" in terms
    # Trace contributions must add up to trace(covariance) (design §3.3).
    assert sum(terms.values()) == pytest.approx(
        float(np.trace(pred.covariance_mm2)), rel=1e-12)


def test_config_gaps_fail_closed_even_in_radiometric_mode():
    params = radiometric_params()
    params.projector.intrinsics.fx_px = 0.0
    pred = _predict(_sensor(params))
    assert pred.measurable is False
    assert pred.reason == "config_incomplete"
    assert pred.sigma_normal_mm == 0.0


# ---------------------------------------------------------------------------
# V5: scale exponents, independent of absolute constants
# ---------------------------------------------------------------------------

def test_v5_intensity_noise_exponent_is_one():
    scales = (10.0, 100.0, 1000.0)  # above the 1/sqrt(12) quantisation floor
    sigmas = []
    for scale in scales:
        cam = radiometric_params().camera
        cam.read_noise_grey = 3.0 * scale
        cam.shot_noise_grey_ref = 0.0
        sigmas.append(core.intensity_sigma_grey(cam, 100.0))
    assert _slope(scales, sigmas) == pytest.approx(1.0, abs=0.05)


def test_v5_phase_noise_exponents():
    assert _slope([0.1, 1.0, 10.0],
                  [core.phase_noise_rad(4, 2.0, 100.0 * s)
                   for s in (0.1, 1.0, 10.0)]) == pytest.approx(-1.0, abs=0.05)
    assert _slope([4, 16, 64],
                  [core.phase_noise_rad(n, 2.0, 100.0) for n in (4, 16, 64)]
                  ) == pytest.approx(-0.5, abs=0.05)


def test_v5_depth_and_baseline_exponents():
    assert _slope([100.0, 200.0, 400.0],
                  [core.area_depth_sensitivity(z, 333.0)
                   for z in (100.0, 200.0, 400.0)]
                  ) == pytest.approx(2.0, abs=0.05)
    assert _slope([100.0, 200.0, 400.0],
                  [core.area_depth_sensitivity(490.0, b)
                   for b in (100.0, 200.0, 400.0)]
                  ) == pytest.approx(-1.0, abs=0.05)


def test_v5_fringe_period_and_defocus_exponents():
    # σ_κ ∝ T_1, so σ_n ∝ T_1 once every other knob is fixed.
    values = []
    for period in (8, 64, 512):
        params = radiometric_params()
        params.pattern.periods_px = [period]
        params.pattern.kind = core.PatternKind.PHASE_SHIFT_WITH_CODEWORD
        values.append(_predict(_sensor(params)).sigma_normal_mm)
    assert _slope([8, 64, 512], values) == pytest.approx(1.0, abs=0.05)

    blurs = [core.blur_sigma_px(0.05, 490.0, 600.0, 1400.0, c)
             for c in (0.1, 1.0, 10.0)]
    assert _slope([0.1, 1.0, 10.0], blurs) == pytest.approx(1.0, abs=0.05)


# ---------------------------------------------------------------------------
# V7: point mode and frame mode share the same kernel
# ---------------------------------------------------------------------------

def test_v7_frame_covariance_matches_point_prediction():
    sensor = _sensor()
    capture = sensor.simulate_capture(_pose(), _plane_scene(),
                                      core.FidelityProfile())
    assert capture.valid_count > 0
    point = capture.measured_points[0]
    # simulateCapture judges a hit with the hit triangle's surface normal
    # (it used to substitute the reversed ray, which disabled the incidence
    # gates), so the point query uses the plane's own normal.
    normal = [0.0, 0.0, -1.0]
    pred = sensor.predict_measurement(list(point), normal, _pose(),
                                      core.FidelityProfile())
    assert pred.measurable is True
    np.testing.assert_allclose(pred.covariance_mm2,
                               capture.covariance_mm2[0], rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(pred.bias_mm, capture.bias_mm[0],
                               rtol=1e-12, atol=0.0)


def test_frame_mode_applies_the_incidence_gate_with_the_surface_normal():
    """A plane tilted 70 deg is beyond the 45 deg incidence limit.

    With the reversed ray as normal every hit looked head-on and the whole
    frame was reported measurable.
    """
    # The explicit incidence limit belongs to the geometric proxy; the
    # radiometric chain models the same effect through modulation instead.
    sensor = core.make_area_sensor(SENSORS)
    proxy = core.ImagingParams()
    proxy.mode = core.ImagingMode.GEOMETRIC_PROXY
    sensor.set_imaging(proxy)
    tilt = math.radians(70.0)
    normal = [math.sin(tilt), 0.0, -math.cos(tilt)]
    centre = np.array([0.0, 0.0, 490.0])
    u = np.array([math.cos(tilt), 0.0, math.sin(tilt)])
    v = np.array([0.0, 1.0, 0.0])
    mesh = core.Mesh()
    mesh.id = "tilted"
    mesh.vertices = [
        (centre + 2000.0 * (sx * u + sy * v)).tolist()
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    mesh.normals = [normal] * 4
    mesh.triangles = [[0, 1, 2], [0, 2, 3]]
    scene = core.Scene()
    scene.workpiece = mesh
    capture = sensor.simulate_capture(_pose(), scene, core.FidelityProfile())
    payload = json.loads(capture.serialize_json())
    assert capture.valid_count == 0
    counts = payload["summary"]["failure_counts"]
    assert any("incidence" in reason for reason in counts), counts

    head_on = sensor.simulate_capture(_pose(), _plane_scene(), core.FidelityProfile())
    assert head_on.valid_count > 0


def test_v6a_capture_is_byte_deterministic():
    sensor = _sensor()
    scene = _plane_scene()
    first = sensor.simulate_capture(_pose(), scene, core.FidelityProfile())
    second = sensor.simulate_capture(_pose(), scene, core.FidelityProfile())
    assert first.serialize_json() == second.serialize_json()


# ---------------------------------------------------------------------------
# V10: degradation directions may plateau but never improve
# ---------------------------------------------------------------------------

def test_v10_ambient_never_improves_precision_or_validity():
    readings = []
    for ambient in (0.0, 40.0, 120.0):
        params = radiometric_params()
        params.ambient_offset_grey = ambient
        pred = _predict(_sensor(params))
        # An invalid point is worse than any finite sigma.
        readings.append(pred.sigma_normal_mm if pred.measurable else 1e6)
    assert all(a <= b + 1e-12 for a, b in zip(readings, readings[1:]))


def test_v10_interreflection_increases_systematic_bias():
    biases = []
    for k in (0.01, 0.1, 1.0):
        params = radiometric_params()
        params.interreflection_k = k
        params.interreflection_phase_rad = 0.5
        biases.append(abs(_predict(_sensor(params)).bias_normal_mm))
    assert all(a <= b + 1e-12 for a, b in zip(biases, biases[1:]))


def test_v10_calibration_sigma_only_worsens_sigma():
    readings = []
    for sigma in (0.0, 0.5, 2.0):
        params = radiometric_params()
        params.calib_baseline_sigma_mm = sigma
        readings.append(_predict(_sensor(params)).sigma_normal_mm)
    assert all(a <= b + 1e-12 for a, b in zip(readings, readings[1:]))


def test_failure_reason_mapping_is_fail_closed_for_unknown_causes():
    assert core.measurement_failure_from_reason("ok") == core.MeasurementFailure.NONE
    assert (core.measurement_failure_from_reason("projector_shadow")
            == core.MeasurementFailure.PROJECTOR_SHADOW)
    # A newly introduced reason must never be silently reported as "none".
    assert (core.measurement_failure_from_reason("brand_new_cause")
            == core.MeasurementFailure.CONFIG_INCOMPLETE)


def test_coverage_report_carries_radiometric_per_point_attribution():
    from test_t03_core import fidelity_profile, looking_down, plane_target

    sensor = _sensor()
    report = core.AreaCoverageEvaluator().evaluate(
        [plane_target(z_mm=0.0)], [looking_down(490.0)], sensor,
        _plane_scene(z=0.0), fidelity_profile())
    payload = json.loads(report.to_json())
    n = len(payload["per_point_best_quality"])
    assert len(payload["per_point_best_sigma_mm"]) == n
    assert len(payload["per_point_worst_failure"]) == n
    assert payload["imagingDiagnostic"] == "radiometric"
    assert any(value > 0.0 for value in payload["per_point_best_sigma_mm"])
