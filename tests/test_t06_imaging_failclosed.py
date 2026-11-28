"""T06 P0-b — proxy equivalence and fail-closed radiometric config.

The base SensorModel default implementations remain fail-closed for future
subclasses that forget to override (design §1.4.1). The two shipped sensors now
override both entry points: in kGeometricProxy they must reproduce the frozen
isMeasurable predicate bit-for-bit; in kRadiometric an incomplete optical
config refuses to judge (reason="config_incomplete", measurable=false).
"""

import json
from pathlib import Path

import numpy as np
import inspect_core as core

ROOT = Path(__file__).resolve().parents[1]
SENSORS = (ROOT / "configs" / "sensors.json").read_text(encoding="utf-8")
CELL = (ROOT / "configs" / "cell.json").read_text(encoding="utf-8")


def _pose():
    return core.pose_from_matrix(np.eye(4))


def _proxy_sensor(sensor):
    """Pin the explicit compatibility mode; radiometric is the shipped default."""
    params = core.ImagingParams()
    params.mode = core.ImagingMode.GEOMETRIC_PROXY
    sensor.set_imaging(params)
    return sensor


def test_proxy_prediction_matches_is_measurable():
    sensor = _proxy_sensor(core.make_area_sensor(SENSORS))
    point = [0.0, 0.0, 490.0]
    normal = [0.0, 0.0, 1.0]
    pred = sensor.predict_measurement(point, normal, _pose(),
                                      core.FidelityProfile())
    verdict = sensor.is_measurable(point, normal, _pose(),
                                   core.FidelityProfile())
    assert pred.availability == core.MeasurementAvailability.GEOMETRIC_APPROXIMATION
    assert pred.measurable == verdict.measurable
    assert pred.quality == verdict.quality
    assert pred.reason == verdict.reason


def test_proxy_prediction_serializes_with_unit_suffixes():
    sensor = _proxy_sensor(core.make_area_sensor(SENSORS))
    pred = sensor.predict_measurement([0.0, 0.0, 490.0], [0.0, 0.0, 1.0],
                                      _pose(), core.FidelityProfile())
    payload = json.loads(pred.serialize_json())
    for key in ("depth_mm", "incidence_rad", "projector_incidence_rad",
                "sigma_normal_mm", "bias_normal_mm", "lateral_limit_mm",
                "phase_noise_rad"):
        assert key in payload, key
    assert payload["availability"] == "geometric_approximation"
    assert payload["reason"] == "ok"


def test_radiometric_mode_without_optical_config_refuses_to_judge():
    sensor = core.make_area_sensor(SENSORS)
    params = core.ImagingParams()
    params.mode = core.ImagingMode.RADIOMETRIC
    sensor.set_imaging(params)
    pred = sensor.predict_measurement([0.0, 0.0, 490.0], [0.0, 0.0, 1.0],
                                      _pose(), core.FidelityProfile())
    assert pred.availability == core.MeasurementAvailability.NOT_PROVIDED
    assert pred.measurable is False
    assert pred.quality == 0.0
    assert pred.reason == "config_incomplete"


def test_empty_scene_capture_reports_no_surface_hit():
    sensor = _proxy_sensor(core.make_area_sensor(SENSORS))
    capture = sensor.simulate_capture(_pose(), core.Scene(),
                                      core.FidelityProfile())
    assert capture.availability == core.CaptureFidelity.GEOMETRIC_APPROXIMATION
    assert capture.valid_count == 0
    assert capture.invalid_count > 0
    assert capture.measured_points == []
    assert capture.model_status == "evaluated"
    assert capture.model_diagnostic == "geometric_proxy"
    summary = json.loads(capture.summary_json())
    assert summary["failure_counts"]["no_surface_hit"] == capture.invalid_count
    assert summary["valid_fraction"] == 0.0


def test_capture_serializes_stable_shape():
    sensor = _proxy_sensor(core.make_multiline_sensor(SENSORS))
    capture = sensor.simulate_capture(_pose(), core.Scene(), core.FidelityProfile())
    payload = json.loads(capture.serialize_json())
    assert payload["availability"] == "geometric_approximation"
    assert payload["valid_count"] == 0
    assert payload["model_status"] == "evaluated"
    assert set(payload) == {"availability", "valid_count", "invalid_count",
                            "coverage_delta", "summary", "model_diagnostic",
                            "model_status"}


def test_imaging_params_roundtrip_and_radiometric_default():
    params = core.ImagingParams()
    # P0-c (D-T06-1 选 B): radiometric ships as the default; geometric_proxy
    # remains an explicit opt-out for compatibility tests.
    assert params.mode == core.ImagingMode.RADIOMETRIC
    params.mode = core.ImagingMode.GEOMETRIC_PROXY
    params.modulation_min_grey = 9.0
    params.pattern.steps = 5
    params.pattern.periods_px = [8, 64, 512]
    params.default_material.albedo = 0.4
    sensor = core.make_area_sensor(SENSORS)
    sensor.set_imaging(params)
    got = sensor.imaging()
    assert got.mode == core.ImagingMode.GEOMETRIC_PROXY
    assert got.modulation_min_grey == 9.0
    assert got.pattern.steps == 5
    assert got.pattern.periods_px == [8, 64, 512]
    assert got.default_material.albedo == 0.4
    payload = json.loads(got.serialize_json())
    assert payload["mode"] == "geometric_proxy"
    assert payload["modulation_min_grey"] == 9.0


def test_pinhole_serialization_has_unit_suffixes():
    block = core.PinholeBlock()
    block.width_px = 1920
    block.fx_px = 1400.0
    payload = json.loads(block.serialize_json())
    assert payload["width_px"] == 1920
    assert payload["fx_px"] == 1400.0
    assert "width" not in {k for k in payload if k.endswith("_px")} - {
        "width_px", "height_px", "fx_px", "fy_px", "cx_px", "cy_px"}


def test_measurement_failure_names_are_stable():
    assert core.measurement_failure_name(core.MeasurementFailure.NONE) == "none"
    assert core.measurement_failure_name(
        core.MeasurementFailure.BETWEEN_LINES) == "between_lines"
    assert core.measurement_failure_name(
        core.MeasurementFailure.IMAGING_NOT_IMPLEMENTED
    ) == "imaging_not_implemented"


def test_is_measurable_still_works_after_fail_closed_wiring():
    """P0-a1 must not touch the existing coverage decision path."""
    sensor = core.make_area_sensor(SENSORS)
    verdict = sensor.is_measurable([0.0, 0.0, 490.0], [0.0, 0.0, 1.0],
                                   _pose(), core.FidelityProfile())
    assert verdict.measurable is True
    assert verdict.reason == "ok"
