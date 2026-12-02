# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ScannerCapability contract (GPU-first scanner design §5, §10.1-§10.3).

One capability model per scanner, one effective FOV at run time, one digest
authority. Everything asserted here is a design requirement, not an
implementation detail: units, finiteness, cross-field constraints, the FOV
precedence (profile > consistent angles+footprint > single), the no-extrapolation
rule, CONFIG_INCOMPLETE vs CONFIG_INVALID, and byte agreement of the kernel
SHA-256 with hashlib.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from pathlib import Path

import pytest

import inspect_core as core
from inspect_studio import cli

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = core.CapabilityValidation.REQUIRED
DRAFT = core.CapabilityValidation.DRAFT


# ---------------------------------------------------------------------------
# Fixtures: the §10.1 example and minimal variants
# ---------------------------------------------------------------------------
def _design_example() -> dict:
    """The §10.1 schema 2.0 example, verbatim (profile representation)."""
    return {
        "schema_version": "2.0",
        "template_id": "scanner-area-template",
        "config_version": 3,
        "model_name": "TODO_CONFIRM",
        "sensor_type": "area_structured_light",
        "units": {"length": "mm", "angle": "deg", "time": "s"},
        "fov": {
            "shape": "rectangle",
            "representation": "profile",
            "horizontal_deg": 38.26,
            "vertical_deg": 21.94,
            "reference_working_distance_mm": 490.0,
            "reference_footprint_mm": {"width": 340.0, "height": 190.0},
            "vs_working_distance": [
                {"working_distance_mm": 350.0, "width": 240.0, "height": 130.0},
                {"working_distance_mm": 490.0, "width": 340.0, "height": 190.0},
                {"working_distance_mm": 650.0, "width": 455.0, "height": 252.0},
            ],
        },
        "working_distance": {"min_mm": 300.0, "max_mm": 700.0, "best_mm": 490.0, "min_scan_distance_mm": 300.0},
        "dof": {"near_mm": 350.0, "far_mm": 650.0},
        "incidence": {"best_deg": 0.0, "max_deg": 45.0},
        "occlusion": {"policy": "reject", "tolerance": 0.0, "margin_mm": 0.0},
        "resolution": {"point_spacing_mm": 0.08, "lateral_resolution_mm": 0.08, "depth_resolution_mm": 0.015},
        "extensions": {"structured_light": {"phase_steps": 4}},
        "provenance": {"status": "simulation_assumption", "source": "TODO_CONFIRM", "calibration_id": None},
        "audit": {"created_by": "placeholder", "modified_by": "placeholder", "created_at_utc": "2026-12-01T00:00:00Z",
                  "modified_at_utc": "2026-12-01T00:00:00Z", "change_set": []},
    }


def _angles_only() -> dict:
    doc = _design_example()
    fov = doc["fov"]
    fov["representation"] = "angles"
    fov.pop("vs_working_distance")
    fov.pop("reference_footprint_mm")
    fov.pop("reference_working_distance_mm")
    return doc


def _consistent_angles_plus_footprint(tolerance: float | None = None) -> dict:
    doc = _design_example()
    fov = doc["fov"]
    fov["representation"] = "footprint"
    fov.pop("vs_working_distance")
    # exact pinhole relation so the default 1e-6 tolerance holds
    fov["reference_footprint_mm"] = {
        "width": 2.0 * 490.0 * math.tan(math.radians(38.26) / 2.0),
        "height": 2.0 * 490.0 * math.tan(math.radians(21.94) / 2.0),
    }
    if tolerance is not None:
        fov["consistency_tolerance"] = tolerance
    return doc


def _parse(doc: dict):
    return core.parse_scanner_capability(json.dumps(doc, ensure_ascii=False), source=doc.get("template_id", ""))


def _payload(exc) -> dict:
    return exc.value.args[0]


def _details(exc) -> dict:
    return json.loads(_payload(exc)["details"])


# ---------------------------------------------------------------------------
# SHA-256
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text", ["", "abc", "The quick brown fox jumps over the lazy dog", "中文注释", "a" * 1000])
def test_sha256_agrees_with_hashlib(text):
    assert core.sha256_hex(text) == "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_sha256_handles_block_boundaries_and_long_input():
    rng = random.Random(42)
    for length in (55, 56, 63, 64, 65, 119, 120, 128, 100_000, 1_000_000):
        data = bytes(rng.randrange(1, 128) for _ in range(min(length, 4096)))  # ASCII: str binding is UTF-8
        data = (data * (length // max(1, len(data)) + 1))[:length]
        text = data.decode("ascii")
        got = core.sha256_hex(text).split(":", 1)[1]
        assert got == hashlib.sha256(data).hexdigest()
    assert len(core.sha256_hex("x")) == 7 + 64


def test_known_answer_vectors():
    assert core.sha256_hex("") == "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert core.sha256_hex("abc") == "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


# ---------------------------------------------------------------------------
# Parse: units, finiteness, presence
# ---------------------------------------------------------------------------
def test_design_example_parses_validates_and_round_trips():
    cap = _parse(_design_example())
    core.validate_scanner_capability(cap, REQUIRED)
    assert cap.scanner_id == "scanner-area-template"
    assert cap.sensor_type == "area_structured_light"
    assert cap.status == core.CapabilityStatus.SIMULATION_ASSUMPTION
    assert not cap.is_production_ready()
    assert cap.missing_fields() == []
    assert cap.fov_representation == core.FovRepresentation.PROFILE
    assert len(cap.fov_vs_working_distance) == 3
    assert cap.projector_baseline_mm == 0.0 and cap.frame_time_s == 0.0
    # radian accessors
    assert cap.fov_horizontal_rad == pytest.approx(math.radians(38.26))
    assert cap.max_incidence_rad == pytest.approx(math.radians(45.0))
    # round trip: serialize -> parse (design §10.3 spelling, JSON text) -> same digest
    again = core.scanner_capability_from_json(cap.to_json(), "rt")
    assert again.digest() == cap.digest()
    assert again.to_json() == cap.to_json()


def test_units_other_than_deg_mm_are_rejected():
    doc = _angles_only()
    doc["units"]["angle"] = "rad"
    with pytest.raises(core.InspectRuntimeError) as exc:
        _parse(doc)
    assert _payload(exc)["code"] == "CONFIG_INVALID"
    assert _details(exc)["field"] == "units.angle"
    doc = _angles_only()
    doc["units"]["length"] = "m"
    with pytest.raises(core.InspectRuntimeError) as exc:
        _parse(doc)
    assert _details(exc)["field"] == "units.length"


def test_non_finite_numbers_are_rejected_even_when_smuggled_as_nan_literals():
    for field_path in (("working_distance", "best_mm"), ("incidence", "max_deg"), ("resolution", "point_spacing_mm")):
        doc = _angles_only()
        node = doc
        for key in field_path[:-1]:
            node = node[key]
        node[field_path[-1]] = float("nan")
        with pytest.raises(core.InspectRuntimeError) as exc:
            core.parse_scanner_capability(json.dumps(doc), source="x")  # json.dumps writes NaN
        assert _payload(exc)["code"] == "CONFIG_INVALID"


def test_unknown_sensor_type_and_empty_identity_are_rejected():
    doc = _angles_only()
    doc["sensor_type"] = "tof"
    with pytest.raises(core.InspectRuntimeError) as exc:
        _parse(doc)
    assert _details(exc)["field"] == "sensor_type"
    assert set(_details(exc)["allowed"]) == {"area_structured_light", "multi_line_structured_light"}
    doc = _angles_only()
    doc["model_name"] = ""
    with pytest.raises(core.InspectRuntimeError) as exc:
        _parse(doc)
    assert _details(exc)["field"] == "model_name"


def test_missing_judging_quantities_are_config_incomplete_not_invalid():
    doc = _angles_only()
    del doc["dof"]["far_mm"]
    del doc["resolution"]["point_spacing_mm"]
    cap = _parse(doc)  # draft parse accepts presence gaps
    assert cap.missing_fields() == ["dof.far_mm", "resolution.point_spacing_mm"]
    core.validate_scanner_capability(cap, DRAFT)
    with pytest.raises(core.InspectRuntimeError) as exc:
        core.validate_scanner_capability(cap, REQUIRED)
    assert _payload(exc)["code"] == "CONFIG_INCOMPLETE"
    details = _details(exc)
    assert details["missing"] == ["dof.far_mm", "resolution.point_spacing_mm"]
    assert details["scanner_id"] == "scanner-area-template"


def test_null_means_unknown_and_is_reported_not_guessed():
    doc = _angles_only()
    doc["working_distance"]["min_mm"] = None
    doc["working_distance"]["max_mm"] = None
    cap = _parse(doc)
    assert cap.min_working_distance_mm == 0.0 and cap.max_working_distance_mm == 0.0
    assert "working_distance.min_mm" in cap.missing_fields() and "working_distance.max_mm" in cap.missing_fields()


def test_invalid_json_is_config_invalid_with_source():
    with pytest.raises(core.InspectRuntimeError) as exc:
        core.parse_scanner_capability("{not json", source="bad.json")
    assert _payload(exc)["code"] == "CONFIG_INVALID"
    assert _details(exc)["source"] == "bad.json"


# ---------------------------------------------------------------------------
# FOV: shape exclusivity, precedence, consistency, no extrapolation
# ---------------------------------------------------------------------------
def test_circle_fov_rejects_rectangular_fields_and_vice_versa():
    doc = _angles_only()
    doc["fov"] = {"shape": "circle", "representation": "angles", "diameter_deg": 30.0}
    cap = _parse(doc)
    assert cap.fov_shape == core.FovShape.CIRCLE
    assert cap.fov_diameter_rad == pytest.approx(math.radians(30.0))
    shape_at_400 = cap.effective_fov().footprint(400.0)
    assert shape_at_400.diameter == pytest.approx(2.0 * 400.0 * math.tan(math.radians(15.0)))
    assert shape_at_400.width == 0.0 and shape_at_400.height == 0.0

    bad = _angles_only()
    bad["fov"]["diameter_deg"] = 30.0
    with pytest.raises(core.InspectRuntimeError) as exc:
        _parse(bad)
    assert _details(exc)["field"] == "fov.diameter_deg"
    bad = _angles_only()
    bad["fov"]["shape"] = "circle"
    with pytest.raises(core.InspectRuntimeError) as exc:
        _parse(bad)
    assert _details(exc)["field"] == "fov.horizontal_deg"
    bad = _angles_only()
    bad["fov"].update({"shape": "circle", "representation": "footprint", "horizontal_deg": None, "vertical_deg": None,
                       "reference_working_distance_mm": 400.0, "reference_footprint_mm": {"width": 200.0, "height": 100.0}})
    with pytest.raises(core.InspectRuntimeError) as exc:
        _parse(bad)
    assert _details(exc)["field"] == "fov.reference_footprint_mm"


def test_angles_only_yields_angle_model_with_exact_boundary():
    cap = _parse(_angles_only())
    fov = cap.effective_fov()
    assert fov.representation == core.FovRepresentation.ANGLES
    half_w = 490.0 * math.tan(math.radians(38.26) / 2.0)
    half_h = 490.0 * math.tan(math.radians(21.94) / 2.0)
    inside = core.evaluate_fov(fov, half_w * 0.5, -half_h * 0.5, 490.0)
    assert inside.inside and inside.margin_mm > 0 and 0 < inside.margin_ratio < 1
    edge = core.evaluate_fov(fov, half_w, half_h, 490.0)
    assert edge.inside and edge.margin_mm == pytest.approx(0.0, abs=1e-9)
    outside = core.evaluate_fov(fov, half_w * 1.01, 0.0, 490.0)
    assert not outside.inside and outside.margin_mm < 0 and not outside.profile_out_of_range
    behind = core.evaluate_fov(fov, 0.0, 0.0, -10.0)
    assert not behind.inside and behind.margin_mm == -math.inf
    nan = core.evaluate_fov(fov, float("nan"), 0.0, 490.0)
    assert not nan.inside


def test_consistent_angles_and_footprint_use_the_footprint_model():
    cap = _parse(_consistent_angles_plus_footprint())
    fov = cap.effective_fov()
    assert fov.representation == core.FovRepresentation.FOOTPRINT
    assert fov.reference_wd_mm == 490.0
    wide = fov.footprint(980.0)  # pinhole: doubles with depth
    assert wide.width == pytest.approx(4.0 * 490.0 * math.tan(math.radians(38.26) / 2.0))
    assert wide.height == pytest.approx(4.0 * 490.0 * math.tan(math.radians(21.94) / 2.0))


def test_inconsistent_angles_and_footprint_are_config_invalid_not_last_wins():
    doc = _design_example()
    doc["fov"]["representation"] = "footprint"
    doc["fov"].pop("vs_working_distance")  # 38.26 deg vs 340 mm differ by ~2e-4 > 1e-6
    with pytest.raises(core.InspectRuntimeError) as exc:
        _parse(doc)
    assert _payload(exc)["code"] == "CONFIG_INVALID"
    details = _details(exc)
    assert details["field"] == "fov.reference_footprint_mm"
    assert details["relative_error"] == pytest.approx(2.09e-4, rel=1e-2)
    assert details["tolerance"] == 1e-6
    # an explicitly declared engineering tolerance is honoured ...
    doc["fov"]["consistency_tolerance"] = 1e-3
    cap = _parse(doc)
    assert cap.fov_consistency_tolerance == 1e-3
    assert cap.effective_fov().representation == core.FovRepresentation.FOOTPRINT
    # ... but must itself lie in (0, 1)
    doc["fov"]["consistency_tolerance"] = 1.5
    with pytest.raises(core.InspectRuntimeError) as exc:
        _parse(doc)
    assert _details(exc)["field"] == "fov.consistency_tolerance"


def test_profile_wins_over_angles_and_never_extrapolates():
    cap = _parse(_design_example())  # has angles, footprint AND profile
    fov = cap.effective_fov()
    assert fov.representation == core.FovRepresentation.PROFILE
    assert fov.wd_mm == [350.0, 490.0, 650.0]
    # exact samples
    assert fov.footprint(490.0).width == pytest.approx(340.0)
    # piecewise linear between 490 and 650
    mid = fov.footprint(570.0)
    assert mid.width == pytest.approx((340.0 + 455.0) / 2.0)
    assert mid.height == pytest.approx((190.0 + 252.0) / 2.0)
    # no extrapolation on either side
    assert fov.footprint(349.0) is None and fov.footprint(651.0) is None
    out = core.evaluate_fov(fov, 0.0, 0.0, 700.0)
    assert out.profile_out_of_range and not out.inside
    # profile endpoints bound the measurable depth even inside the DOF
    inside = core.evaluate_fov(fov, 100.0, 50.0, 650.0)
    assert inside.inside
    assert cap.max_footprint_dimension_mm() == pytest.approx(455.0)


def test_profile_must_be_strictly_increasing_with_positive_sizes():
    doc = _design_example()
    doc["fov"]["vs_working_distance"][2]["working_distance_mm"] = 490.0
    with pytest.raises(core.InspectRuntimeError) as exc:
        _parse(doc)
    assert _details(exc)["field"] == "fov.vs_working_distance" and _details(exc)["index"] == 2
    doc = _design_example()
    doc["fov"]["vs_working_distance"][0]["height"] = 0.0
    with pytest.raises(core.InspectRuntimeError) as exc:
        _parse(doc)
    assert "needs width and height" in _payload(exc)["message"]
    doc = _design_example()
    doc["fov"]["vs_working_distance"][0].update({"width": 0.0, "height": 0.0})
    with pytest.raises(core.InspectRuntimeError) as exc:
        _parse(doc)
    assert "positive size" in _payload(exc)["message"]


def test_near_far_footprints_form_a_two_point_profile():
    doc = _angles_only()
    doc["fov"].update({"representation": "footprint", "horizontal_deg": None, "vertical_deg": None,
                       "near_footprint_mm": {"width": 240.0, "height": 130.0}, "far_footprint_mm": {"width": 455.0, "height": 252.0}})
    cap = _parse(doc)  # wd min/max 300/700 from the example
    fov = cap.effective_fov()
    assert fov.representation == core.FovRepresentation.PROFILE
    assert fov.wd_mm == [300.0, 700.0]
    assert fov.footprint(300.0).width == pytest.approx(240.0)
    assert fov.footprint(700.0).width == pytest.approx(455.0)


# ---------------------------------------------------------------------------
# Cross-field constraints (§5.2)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "patch, field",
    [
        ({"working_distance": {"min_mm": 500.0}}, "working_distance.min_mm <= working_distance.best_mm"),
        ({"working_distance": {"best_mm": 800.0}}, "working_distance.best_mm <= working_distance.max_mm"),
        ({"dof": {"near_mm": 360.0, "far_mm": 340.0}}, "dof.near_mm <= dof.far_mm"),
        ({"dof": {"near_mm": 200.0}}, "min_scan_distance_mm <= dof.near_mm"),
        ({"dof": {"far_mm": 800.0}}, "dof.far_mm <= working_distance.max_mm"),
        ({"incidence": {"max_deg": 95.0}}, "incidence.max_deg"),
        ({"incidence": {"best_deg": 60.0}}, "incidence.best_deg"),
        ({"incidence": {"best_deg": -1.0}}, "incidence.best_deg"),
        ({"occlusion": {"tolerance": 1.5}}, "occlusion.tolerance"),
        ({"occlusion": {"margin_mm": -0.1}}, "occlusion.margin_mm"),
        ({"resolution": {"point_spacing_mm": 600.0}}, "resolution.point_spacing_mm"),
        ({"resolution": {"lateral_resolution_mm": -0.1}}, "resolution.lateral_resolution_mm"),
    ],
)
def test_cross_field_violations_raise_config_invalid_with_field(patch, field):
    doc = _angles_only()
    for section, values in patch.items():
        doc[section].update(values)
    with pytest.raises(core.InspectRuntimeError) as exc:
        _parse(doc)
    assert _payload(exc)["code"] == "CONFIG_INVALID"
    assert _details(exc)["field"] == field


def test_disjoint_dof_and_working_range_is_invalid():
    doc = _angles_only()
    doc["dof"] = {"near_mm": 350.0, "far_mm": 650.0}
    # best_mm unknown (schema 0.1 never had it) so no ordering rule fires first
    doc["working_distance"].update({"min_mm": 700.0, "max_mm": 900.0, "best_mm": None})
    with pytest.raises(core.InspectRuntimeError) as exc:
        _parse(doc)
    assert "do not intersect" in _payload(exc)["message"]
    assert _details(exc)["field"] == "dof.far_mm"


def test_explicit_zero_for_a_required_positive_quantity_is_unknown_not_a_value():
    """The parser maps null/0 of a judging quantity to "unknown"; it surfaces
    through CONFIG_INCOMPLETE, never as a silently accepted zero."""
    doc = _angles_only()
    doc["incidence"]["max_deg"] = 0.0
    cap = _parse(doc)
    assert "incidence.max_deg" in cap.missing_fields()
    with pytest.raises(core.InspectRuntimeError) as exc:
        core.validate_scanner_capability(cap, REQUIRED)
    assert _payload(exc)["code"] == "CONFIG_INCOMPLETE"


def test_enum_strings_round_trip():
    for enum_type, to_string in (
        (core.FovShape, core.fov_shape_to_string),
        (core.FovRepresentation, core.fov_representation_to_string),
        (core.OcclusionPolicy, core.occlusion_policy_to_string),
        (core.CapabilityStatus, core.capability_status_to_string),
        (core.CalibrationStatus, core.calibration_status_to_string),
    ):
        for name in dir(enum_type):
            if name.isupper():
                assert to_string(getattr(enum_type, name)) == name.lower()
    doc = _angles_only()
    doc["occlusion"]["policy"] = "maybe"
    with pytest.raises(core.InspectRuntimeError) as exc:
        _parse(doc)
    assert _details(exc)["field"] == "occlusion.policy"


# ---------------------------------------------------------------------------
# Digest: single authority, identity-free, documentation-free
# ---------------------------------------------------------------------------
def test_digest_is_pure_and_identity_free():
    doc = _design_example()
    base = _parse(doc).digest()
    assert base.startswith("sha256:") and len(base) == 7 + 64
    # key order / whitespace / audit / identity do not matter
    rng = random.Random(7)
    for _ in range(20):
        shuffled = json.loads(json.dumps(doc, sort_keys=bool))
        def shuffle(value):
            if isinstance(value, dict):
                items = [(k, shuffle(v)) for k, v in value.items()]
                rng.shuffle(items)
                return dict(items)
            if isinstance(value, list):
                return [shuffle(v) for v in value]
            return value
        variant = shuffle(shuffled)
        variant["template_id"] = "renamed"
        variant["config_version"] = 99
        variant["audit"]["modified_by"] = "someone"
        assert _parse(variant).digest() == base
    # documentation inside extensions is not content
    noted = copy.deepcopy(doc)
    noted["extensions"]["structured_light"]["_note"] = "说明"
    noted["extensions"]["_note_1"] = "x"
    noted["extensions"]["structured_light"]["source_note"] = "ui"
    assert _parse(noted).digest() == base
    assert "_note" not in core.parse_scanner_capability(json.dumps(noted)).to_json()
    # every judged quantity moves it
    for mutate in (
        lambda d: d["incidence"].__setitem__("max_deg", 40.0),
        lambda d: d["provenance"].__setitem__("status", "unverified"),
        lambda d: d["extensions"]["structured_light"].__setitem__("frame_time_s", 0.3),
        lambda d: d["extensions"]["structured_light"].__setitem__("phase_steps", 3),
        lambda d: d["fov"]["vs_working_distance"][0].__setitem__("width", 241.0),
        lambda d: d["resolution"].__setitem__("point_spacing_mm", 0.09),
    ):
        changed = copy.deepcopy(doc)
        mutate(changed)
        assert _parse(changed).digest() != base


def test_serialization_is_canonical_json_sorted_keys():
    cap = _parse(_design_example())
    text = cap.to_json()
    data = json.loads(text)
    assert json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False) == text
    assert data["schema_version"] == "2.0"
    assert data["fov"]["horizontal_deg"] == 38.26
    assert data["fov"]["vs_working_distance"][2]["width"] == 455.0
    assert data["provenance"]["status"] == "simulation_assumption"
    assert data["units"] == {"length": "mm", "angle": "deg", "time": "s"}


# ---------------------------------------------------------------------------
# Production readiness and the legacy bridge
# ---------------------------------------------------------------------------
def test_production_ready_requires_configured_status_and_every_quantity():
    cap = _parse(_design_example())
    assert cap.status == core.CapabilityStatus.SIMULATION_ASSUMPTION
    assert not cap.is_production_ready() and not core.is_scanner_production_ready(cap)
    cap.status = core.CapabilityStatus.CONFIGURED
    cap.calibration_status = core.CalibrationStatus.CALIBRATED
    assert cap.is_production_ready()
    cap.calibration_status = core.CalibrationStatus.UNVERIFIED
    assert not cap.is_production_ready()
    cap.calibration_status = core.CalibrationStatus.CALIBRATED
    cap.status = core.CapabilityStatus.UNVERIFIED
    assert not cap.is_production_ready()
    # configured but incomplete is not production ready either
    doc = _angles_only()
    doc["provenance"]["status"] = "configured"
    del doc["dof"]["far_mm"]
    cap = _parse(doc)
    assert not cap.is_production_ready()
    assert "dof.far_mm" in cap.missing_fields()


def test_legacy_area_sensor_bridge_keeps_simulation_assumption_state():
    params = core.AreaSensorParams()
    params.fov_width_deg = 38.26
    params.fov_height_deg = 21.94
    params.frame_width_mm = 340.0
    params.frame_height_mm = 190.0
    params.working_distance_mm = 490.0
    params.dof_min_mm = 350.0
    params.dof_max_mm = 650.0
    params.max_incidence_deg = 45.0
    params.accuracy_mm = 0.015
    params.projector_baseline_mm = 333.0
    params.dof_from_config = True
    params.swath_from_config = True
    cap = core.capability_from_area_sensor_params(params, "legacy")
    assert cap.scanner_id == "legacy"
    # both judging quantities came from confirmed config -> configured
    assert cap.status == core.CapabilityStatus.CONFIGURED
    params.dof_from_config = False
    cap = core.capability_from_area_sensor_params(params, "legacy")
    assert cap.status == core.CapabilityStatus.SIMULATION_ASSUMPTION
    assert not cap.is_production_ready()
    assert cap.fov_consistency_tolerance == 1e-3  # rounded legacy angles
    assert cap.projector_baseline_mm == 333.0
    assert cap.resolution.depth_resolution_mm == 0.015
    # 0.1 has no working-distance range: unknown, never guessed
    assert cap.min_working_distance_mm == 0.0 and cap.max_working_distance_mm == 0.0
    assert "working_distance.min_mm" in cap.missing_fields()
    core.validate_scanner_capability(cap, DRAFT)
    with pytest.raises(core.InspectRuntimeError) as exc:
        core.validate_scanner_capability(cap, REQUIRED)
    assert _payload(exc)["code"] == "CONFIG_INCOMPLETE"
    # the bridge output is a valid schema 2.0 document
    again = core.scanner_capability_from_json(cap.to_json(), "legacy")
    assert again.digest() == cap.digest()


def test_shipped_presets_parse_with_declared_tolerance_and_match_stored_digest():
    for name in ("area_structured_light.json", "multi_line_structured_light.json"):
        path = ROOT / "configs" / "scanners" / name
        text = path.read_text(encoding="utf-8-sig")
        stored = json.loads(text)["capability_digest"]
        cap = core.parse_scanner_capability(text, source=name)
        assert cap.digest() == stored, name
        assert cap.missing_fields() == []
        assert cap.status == core.CapabilityStatus.SIMULATION_ASSUMPTION
    area = core.parse_scanner_capability((ROOT / "configs" / "scanners" / "area_structured_light.json").read_text(encoding="utf-8-sig"))
    assert area.fov_consistency_tolerance == 1e-3
    assert area.projector_baseline_mm == 333.0 and area.frame_time_s == 0.2


def test_projector_baseline_conflict_between_spellings_is_invalid():
    doc = _angles_only()
    doc["extensions"] = {"structured_light": {"projector_baseline_mm": 300.0}, "simulation_assumptions": {"projector_baseline_mm": 333.0}}
    with pytest.raises(core.InspectRuntimeError) as exc:
        _parse(doc)
    assert _details(exc)["field"] == "extensions.structured_light.projector_baseline_mm"
    doc["extensions"]["structured_light"]["projector_baseline_mm"] = 333.0
    assert _parse(doc).projector_baseline_mm == 333.0
    doc["extensions"]["structured_light"].pop("projector_baseline_mm")
    assert _parse(doc).projector_baseline_mm == 333.0


# ---------------------------------------------------------------------------
# Error codes and CLI mapping (§10.5)
# ---------------------------------------------------------------------------
def test_new_error_codes_are_bound_and_stable():
    for name in ("CONFIG_INCOMPLETE", "VERSION_UNSUPPORTED", "TEMPLATE_CONFLICT", "TEMPLATE_IO_ERROR", "TARGET_INVALID", "PROOF_INCOMPLETE",
                 "PLAN_STALE", "PLAN_REQUIRED", "GPU_OUT_OF_MEMORY", "GPU_TIMEOUT", "BACKEND_PARITY_FAILED", "SIMULATION_FAILED",
                 "EXPORT_BLOCKED", "CALIBRATION_UNVERIFIED", "DETERMINISM_VIOLATION"):
        assert hasattr(core.ErrorCode, name)
    # existing numeric values are frozen (append-only contract)
    assert int(core.ErrorCode.CONFIG_INVALID) == 0 and int(core.ErrorCode.INTERNAL) == 7
    assert int(core.ErrorCode.DETERMINISM_VIOLATION) == 22


def test_cli_exit_codes_follow_design_10_5():
    assert cli.exit_code_for("CONFIG_INCOMPLETE") == cli.EXIT_CONFIG
    assert cli.exit_code_for("TEMPLATE_CONFLICT") == cli.EXIT_CONFIG
    assert cli.exit_code_for("VERSION_UNSUPPORTED") == cli.EXIT_CONFIG
    assert cli.exit_code_for("CALIBRATION_UNVERIFIED") == cli.EXIT_CONFIG
    assert cli.exit_code_for("TARGET_INVALID") == cli.EXIT_CONFIG
    assert cli.exit_code_for("EXPORT_BLOCKED") == cli.EXIT_INFEASIBLE
    assert cli.exit_code_for("PROOF_INCOMPLETE") == cli.EXIT_INFEASIBLE
    assert cli.exit_code_for("SIMULATION_FAILED") == cli.EXIT_INFEASIBLE
    assert cli.exit_code_for("PLAN_STALE") == cli.EXIT_INFEASIBLE
    assert cli.exit_code_for("PLAN_REQUIRED") == cli.EXIT_INFEASIBLE
    assert cli.exit_code_for("GPU_OUT_OF_MEMORY") == cli.EXIT_BACKEND
    assert cli.exit_code_for("GPU_TIMEOUT") == cli.EXIT_BACKEND
    assert cli.exit_code_for("BACKEND_PARITY_FAILED") == cli.EXIT_BACKEND
    assert cli.exit_code_for("DETERMINISM_VIOLATION") == cli.EXIT_INTERNAL
    # every kernel code has an explicit mapping
    for name in dir(core.ErrorCode):
        if name.isupper():
            assert cli.exit_code_for(name) in {cli.EXIT_CONFIG, cli.EXIT_INFEASIBLE, cli.EXIT_BACKEND, cli.EXIT_INTERNAL}
