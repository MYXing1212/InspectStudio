"""T06 P0-a1 ⑥ — frame-width station semantics (V9-c1, design §2.5.4.1).

`frame_width_mm` is the same key on two devices with different station
semantics: nominal (area, 340@490) vs max (multi-line, far-field swath). Before
P0-a1 the multi-line lateral check was a dead branch, so the declared value had
no consumer and no declared meaning. This module pins:
  * each device's declared station is parsed from the formal config field;
  * the V9-c1 check reports a violation for each device lacking a declaration,
    and none when both are declared;
  * the declaration is a FORMAL config field, never filled from
    simulation_assumptions (§1.6 "assumptions may compute, never judge").
"""

import json
from pathlib import Path

import inspect_core as core

ROOT = Path(__file__).resolve().parents[1]
SENSORS = (ROOT / "configs" / "sensors.json").read_text(encoding="utf-8")


def test_area_declares_nominal_station():
    params = core.AreaSensorParams.from_config(SENSORS)
    assert params.frame_width_station == core.FrameWidthStation.NOMINAL


def test_multiline_declares_max_station():
    params = core.MultiLineSensorParams.from_config(SENSORS)
    assert params.frame_width_station == core.FrameWidthStation.MAX


def test_v9c1_no_violation_when_both_declared():
    area = core.AreaSensorParams.from_config(SENSORS).frame_width_station
    multi = core.MultiLineSensorParams.from_config(SENSORS).frame_width_station
    violations = core.validate_frame_width_station(area, multi)
    assert violations == []


def test_v9c1_one_violation_per_missing_device():
    declared = core.FrameWidthStation.NOMINAL
    missing = core.FrameWidthStation.UNSPECIFIED

    only_area_missing = core.validate_frame_width_station(missing, declared)
    assert len(only_area_missing) == 1
    assert only_area_missing[0].problem == "frame_width_station_missing"
    assert "area" in only_area_missing[0].field

    only_multi_missing = core.validate_frame_width_station(declared, missing)
    assert len(only_multi_missing) == 1
    assert "multi_line" in only_multi_missing[0].field

    both_missing = core.validate_frame_width_station(missing, missing)
    assert len(both_missing) == 2


def test_violation_serializes_to_stable_json():
    violation = core.validate_frame_width_station(
        core.FrameWidthStation.UNSPECIFIED, core.FrameWidthStation.MAX)[0]
    payload = json.loads(violation.to_json())
    assert payload["problem"] == "frame_width_station_missing"
    assert set(payload) == {"field", "problem", "value", "bound", "message"}


def test_station_is_formal_field_not_simulation_assumption():
    """A station value present only in simulation_assumptions is NOT accepted.

    The declaration is a semantic claim about the formal field, so a value
    smuggled into the assumption block must resolve fail-closed.
    """
    root = json.loads(SENSORS)
    # Put a declaration only in the assumption block; remove the formal field.
    mutated = json.loads(SENSORS)
    for device in ("area_structured_light", "multi_line_structured_light"):
        mutated["sensors"][device].pop("frame_width_station", None)
        mutated.setdefault("simulation_assumptions", {}).setdefault(device, {})[
            "frame_width_station"] = "nominal"
    params = core.AreaSensorParams.from_config(json.dumps(mutated))
    assert params.frame_width_station == core.FrameWidthStation.UNSPECIFIED


def test_missing_declaration_is_fail_closed():
    mutated = json.loads(SENSORS)
    for device in ("area_structured_light", "multi_line_structured_light"):
        mutated["sensors"][device].pop("frame_width_station", None)
    area = core.AreaSensorParams.from_config(json.dumps(mutated)).frame_width_station
    multi = core.MultiLineSensorParams.from_config(
        json.dumps(mutated)).frame_width_station
    assert area == core.FrameWidthStation.UNSPECIFIED
    assert multi == core.FrameWidthStation.UNSPECIFIED
    assert len(core.validate_frame_width_station(area, multi)) == 2
