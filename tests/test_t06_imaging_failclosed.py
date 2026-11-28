"""T06 P0-a1 ⑤ — fail-closed measurement entry points (design §1.4.1).

The base SensorModel default implementations of predictMeasurement /
simulateCapture must NEVER return a plausible-looking "measured" value. A
future derived class that forgets to override gets a loud, honest failure:
  * predictMeasurement -> availability NOT_PROVIDED, measurable=false,
    quality=0, reason="imaging_not_implemented";
  * simulateCapture -> no points, validCount=0, modelStatus="not_implemented",
    summary.failure_counts={"imaging_not_implemented": 0}.

P0-a1 deliberately does NOT wire these into CoverageEvaluator (that is P0-b),
so this module also checks that the existing isMeasurable path is unaffected.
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


def test_default_predict_measurement_is_fail_closed():
    sensor = core.make_area_sensor(SENSORS)
    pred = sensor.predict_measurement([0.0, 0.0, 490.0], [0.0, 0.0, 1.0],
                                      _pose(), core.FidelityProfile())
    assert pred.availability == core.MeasurementAvailability.NOT_PROVIDED
    assert pred.measurable is False
    assert pred.quality == 0.0
    assert pred.reason == "imaging_not_implemented"


def test_default_predict_measurement_serializes_with_unit_suffixes():
    sensor = core.make_multiline_sensor(SENSORS)
    pred = sensor.predict_measurement([0.0, 0.0, 610.0], [0.0, 0.0, 1.0],
                                      _pose(), core.FidelityProfile())
    payload = json.loads(pred.serialize_json())
    for key in ("depth_mm", "incidence_rad", "projector_incidence_rad",
                "sigma_normal_mm", "bias_normal_mm", "lateral_limit_mm",
                "phase_noise_rad"):
        assert key in payload, key
    assert payload["reason"] == "imaging_not_implemented"


def test_default_simulate_capture_is_fail_closed():
    sensor = core.make_area_sensor(SENSORS)
    scene = core.Scene()
    capture = sensor.simulate_capture(_pose(), scene, core.FidelityProfile())
    assert capture.availability == core.CaptureFidelity.GEOMETRIC_APPROXIMATION
    assert capture.valid_count == 0
    assert capture.invalid_count == 0
    assert capture.measured_points == []
    assert capture.model_status == "not_implemented"
    assert capture.model_diagnostic == "imaging_not_implemented"
    summary = json.loads(capture.summary_json())
    counts = summary["failure_counts"]
    assert counts["imaging_not_implemented"] == 0


def test_default_capture_serializes_stable_shape():
    sensor = core.make_multiline_sensor(SENSORS)
    capture = sensor.simulate_capture(_pose(), core.Scene(), core.FidelityProfile())
    payload = json.loads(capture.serialize_json())
    assert payload["availability"] == "geometric_approximation"
    assert payload["valid_count"] == 0
    assert payload["model_status"] == "not_implemented"
    assert set(payload) == {"availability", "valid_count", "invalid_count",
                            "coverage_delta", "summary", "model_diagnostic",
                            "model_status"}


def test_imaging_params_roundtrip_and_proxy_default():
    params = core.ImagingParams()
    # Default stays geometric proxy until P0-c (design §1.3.4).
    assert params.mode == core.ImagingMode.GEOMETRIC_PROXY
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
