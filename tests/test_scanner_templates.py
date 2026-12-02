# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scanner template lifecycle and sensors.json migration tests (design §11.1/§11.2).

Run from the repository root:
    python -m pytest tests/test_scanner_templates.py -q

Everything writes into ``tmp_path``; the real ``configs/`` directory is only
read (``configs/sensors.json`` and the shipped presets).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import tempfile
from pathlib import Path

import pytest

from inspect_studio import scanner_templates as st
from inspect_studio import schema_migrations as sm
from inspect_studio.config import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[1]
SENSORS_JSON = REPO_ROOT / "configs" / "sensors.json"

LEGACY_FRAGMENT = {
    "type": "area_structured_light",
    "enabled": True,
    "model_name": "TODO_CONFIRM",
    "fov_width_deg": 38.26,
    "fov_height_deg": 21.94,
    "dof_min_mm": None,
    "dof_max_mm": None,
    "working_distance_mm": 490.0,
    "max_incidence_deg": None,
    "accuracy_mm": 0.015,
    "point_spacing_mm": 0.08,
    "repeatability_mm": 0.003,
    "frame_width_mm": 340.0,
    "frame_height_mm": 190.0,
    "frame_width_station": "nominal",
    "frame_time_s": 0.2,
    "pattern": "TODO_CONFIRM",
}


def _code(error: ConfigError) -> str:
    return error.to_payload()["code"]


def _legacy_document() -> dict:
    return {
        "schema_version": "0.1",
        "_note": "legacy",
        "units": {"angle": "deg (仅本文件允许 *_deg 后缀)", "length": "mm", "time": "s"},
        "active_sensor": "TODO_CONFIRM",
        "sensors": {
            "area_structured_light": dict(LEGACY_FRAGMENT, _note="sensor note"),
            "multi_line_structured_light": {
                "type": "multi_line_structured_light",
                "model_name": "TODO_CONFIRM",
                "line_count": 116,
                "line_spacing_deg": None,
                "dof_min_mm": None,
                "dof_max_mm": None,
                "working_distance_mm": None,
                "max_incidence_deg": None,
                "accuracy_mm": 0.02,
                "frame_width_mm": 610.0,
                "frame_height_mm": 640.0,
                "frame_width_station": "max",
                "laser_color": "blue",
            },
        },
        "simulation_assumptions": {
            "_note": "assumptions are not measurements",
            "area_structured_light": {
                "dof_min_mm": 350.0,
                "dof_max_mm": 650.0,
                "max_incidence_deg": 45.0,
                "footprint_grid_cols": 21,
                "imaging": {"mode": "radiometric", "_note_computed_not_measured": "x"},
            },
            "multi_line_structured_light": {"working_distance_mm": 610.0, "sweep_steps": 8},
        },
        "_notes": {
            "area_structured_light.fov_width_deg": "38.26 deg = 2*atan(170/490)",
            "sweep_steps": "未公开",
        },
    }


def _area_preset() -> dict:
    return copy.deepcopy(next(p["template"] for p in st.list_presets() if p["preset_id"] == "area_structured_light"))


def _hard(template: dict) -> list:
    return [item for item in st.validate_template(template) if not item.startswith("[unverified]")]


def _write_json(path: Path, document, *, bom: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document, ensure_ascii=False, indent=2)
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8"))


# ---------------------------------------------------------------------------
# Version detection and migration
# ---------------------------------------------------------------------------
def test_detect_schema_version_normalises_scalars():
    assert sm.detect_schema_version({"schema_version": " 0.1 "}) == "0.1"
    assert sm.detect_schema_version({"schema_version": 2}) == "2.0"
    assert sm.detect_schema_version({"schema_version": 0.1}) == "0.1"
    assert sm.LATEST_SCHEMA_VERSION == "2.0"


@pytest.mark.parametrize("document", [{}, {"schema_version": None}, {"schema_version": True}, {"schema_version": [2]}, "text"])
def test_detect_schema_version_rejects_missing_or_non_scalar(document):
    with pytest.raises(ConfigError) as info:
        sm.detect_schema_version(document)
    assert _code(info.value) == "CONFIG_INVALID"


def test_migration_maps_every_field_and_keeps_station_semantics():
    result = sm.migrate_sensors_document(_legacy_document())
    area = result.document["sensors"]["area_structured_light"]

    assert (result.source_version, result.target_version, result.compat_mode) == ("0.1", "2.0", True)
    assert result.document["schema_version"] == "2.0"
    assert area["schema_version"] == "2.0"
    assert area["template_id"] == "area_structured_light"
    assert area["sensor_type"] == "area_structured_light"
    assert area["model_name"] == "TODO_CONFIRM"
    assert area["units"] == {"length": "mm", "angle": "deg", "time": "s"}

    assert area["fov"]["horizontal_deg"] == 38.26
    assert area["fov"]["vertical_deg"] == 21.94
    assert area["fov"]["representation"] == "angles"
    assert area["fov"]["reference_footprint_mm"] == {"width": 340.0, "height": 190.0}
    assert area["fov"]["reference_footprint_station"] == "nominal"
    assert area["fov"]["reference_working_distance_mm"] == 490.0

    assert area["working_distance"]["best_mm"] == 490.0
    assert area["dof"] == {"near_mm": None, "far_mm": None}
    assert area["incidence"] == {"best_deg": 0.0, "max_deg": None}
    assert area["resolution"] == {
        "point_spacing_mm": 0.08,
        "lateral_resolution_mm": None,
        "depth_resolution_mm": 0.015,
        "repeatability_mm": 0.003,
    }
    assert area["occlusion"] == {"policy": "reject", "tolerance": 0.0, "margin_mm": 0.0}

    structured = area["extensions"]["structured_light"]
    assert structured["frame_time_s"] == 0.2
    assert structured["pattern"] == "TODO_CONFIRM"
    assert area["extensions"]["legacy_sensor"]["enabled"] is True

    multi = result.document["sensors"]["multi_line_structured_light"]
    assert multi["extensions"]["structured_light"]["line_count"] == 116
    assert multi["extensions"]["structured_light"]["laser_color"] == "blue"
    assert multi["extensions"]["structured_light"]["line_spacing_deg"] is None
    assert multi["fov"]["reference_footprint_station"] == "max"
    assert multi["fov"]["representation"] == "footprint"

    assert area["provenance"]["status"] == "simulation_assumption"
    assert area["provenance"]["source"] == "migrated_from_schema_0.1"
    assert area["provenance"]["source_note"] == "sensor note"
    assert area["provenance"]["source_notes"] == {"area_structured_light.fov_width_deg": "38.26 deg = 2*atan(170/490)"}
    assert area["audit"] == {
        "created_by": "migrated",
        "modified_by": "migrated",
        "created_at_utc": "2026-12-01T00:00:00Z",
        "modified_at_utc": "2026-12-01T00:00:00Z",
        "change_set": [],
        "source_preset": None,
    }
    assert result.document["migration"]["compat_mode"] is True


def test_migration_carries_simulation_assumptions_verbatim_with_notes():
    result = sm.migrate_sensors_document(_legacy_document())
    assumptions = result.document["sensors"]["area_structured_light"]["extensions"]["simulation_assumptions"]
    assert assumptions["_note"] == "assumptions are not measurements"
    assert assumptions["dof_min_mm"] == 350.0
    assert assumptions["imaging"]["_note_computed_not_measured"] == "x"
    assert assumptions["footprint_grid_cols"] == 21
    # the block moved next to its sensor, it is not a top-level key any more
    assert "simulation_assumptions" not in result.document
    assert "simulation_assumptions_are_not_calibration" in result.migration_warnings


def test_migration_reports_required_warnings():
    warnings = sm.migrate_sensors_document(_legacy_document()).migration_warnings
    assert warnings == sorted(set(warnings))
    for code in (
        "working_distance_range_incomplete",
        "best_incidence_ui_default",
        "dof_incomplete",
        "max_incidence_missing",
        "compat_mode_simulation_only",
        "simulation_assumptions_are_not_calibration",
    ):
        assert code in warnings
    details = sm.migrate_sensors_document(_legacy_document()).warning_details
    best = [item for item in details if item["code"] == "best_incidence_ui_default"]
    assert best and "UI default" in best[0]["message"] and "not a hardware-optimum" in best[0]["message"]


def test_migration_never_fills_null_with_simulation_values():
    result = sm.migrate_sensors_document(_legacy_document())
    area = result.document["sensors"]["area_structured_light"]
    multi = result.document["sensors"]["multi_line_structured_light"]

    # the assumptions say 350/650 and 45 but the formal fields were null
    assert area["dof"] == {"near_mm": None, "far_mm": None}
    assert area["incidence"]["max_deg"] is None
    assert area["working_distance"]["min_mm"] is None and area["working_distance"]["max_mm"] is None
    assert area["resolution"]["lateral_resolution_mm"] is None
    # multi-line has an assumed 610 mm but no formal working distance
    assert multi["working_distance"]["best_mm"] is None
    assert multi["extensions"]["simulation_assumptions"]["working_distance_mm"] == 610.0
    assert multi["dof"] == {"near_mm": None, "far_mm": None}
    assert "working_distance_best_missing" in result.migration_warnings


def test_migration_does_not_mutate_input_and_is_deterministic():
    document = _legacy_document()
    snapshot = copy.deepcopy(document)
    first = sm.migrate_sensors_document(document)
    assert document == snapshot
    second = sm.migrate_sensors_document(document)
    assert first.document == second.document
    first.document["sensors"]["area_structured_light"]["fov"]["horizontal_deg"] = 1.0
    assert document == snapshot


@pytest.mark.parametrize("version", ["3.0", "2.1", "2.0.1", "1.0", "0.2", "0.0", "abc", ""])
def test_unsupported_versions_are_rejected_without_downgrade(version):
    document = _legacy_document()
    document["schema_version"] = version
    with pytest.raises(ConfigError) as info:
        sm.migrate_sensors_document(document)
    assert _code(info.value) == "VERSION_UNSUPPORTED"
    assert info.value.to_payload()["details"]["latest_supported"] == "2.0"
    with pytest.raises(ConfigError) as info2:
        sm.sensor_document_to_capabilities(document)
    assert _code(info2.value) == "VERSION_UNSUPPORTED"


def test_latest_schema_is_returned_as_deep_copy_without_warnings():
    migrated = sm.migrate_sensors_document(_legacy_document()).document
    result = sm.migrate_sensors_document(migrated)
    assert result.compat_mode is False
    assert result.migration_warnings == []
    assert (result.source_version, result.target_version) == ("2.0", "2.0")
    assert result.document == migrated
    result.document["sensors"].clear()
    assert migrated["sensors"]


def test_migrate_sensors_file_missing_file_is_config_invalid():
    with pytest.raises(ConfigError) as info:
        sm.migrate_sensors_file(REPO_ROOT / "does_not_exist_for_test.json")
    assert _code(info.value) == "CONFIG_INVALID"

    # the real shipped file (read only)
    result = sm.migrate_sensors_file(SENSORS_JSON)
    assert result.compat_mode is True
    area = result.document["sensors"]["area_structured_light"]
    assert area["fov"]["horizontal_deg"] == 38.26
    assert area["dof"]["near_mm"] is None
    assert area["extensions"]["simulation_assumptions"]["dof_min_mm"] == 350.0
    assert "working_distance_range_incomplete" in result.migration_warnings


def test_migrate_sensors_file_handles_bom_and_broken_json(tmp_path):
    good = tmp_path / "bom.json"
    _write_json(good, _legacy_document(), bom=True)
    assert sm.migrate_sensors_file(good).compat_mode is True

    bad = tmp_path / "bad.json"
    bad.write_text('{"schema_version": "0.1", "sensors": ', encoding="utf-8")
    with pytest.raises(ConfigError) as info:
        sm.migrate_sensors_file(bad)
    assert _code(info.value) == "CONFIG_INVALID"

    non_object = tmp_path / "list.json"
    non_object.write_text("[]", encoding="utf-8")
    with pytest.raises(ConfigError):
        sm.migrate_sensors_file(non_object)


def test_sensor_document_to_capabilities_requires_migrated_schema():
    with pytest.raises(ConfigError) as info:
        sm.sensor_document_to_capabilities(_legacy_document())
    assert _code(info.value) == "VERSION_UNSUPPORTED"

    migrated = sm.migrate_sensors_document(_legacy_document()).document
    capabilities = sm.sensor_document_to_capabilities(migrated)
    assert set(capabilities) == {"area_structured_light", "multi_line_structured_light"}
    assert capabilities["area_structured_light"] == migrated["sensors"]["area_structured_light"]
    capabilities["area_structured_light"]["fov"]["horizontal_deg"] = 0.0
    assert migrated["sensors"]["area_structured_light"]["fov"]["horizontal_deg"] == 38.26


# ---------------------------------------------------------------------------
# new_template / validate_template
# ---------------------------------------------------------------------------
def test_new_template_has_safe_defaults_and_unverified_hardware():
    template = st.new_template(template_id="draft-1")
    assert template["template_id"] == "draft-1"
    assert template["schema_version"] == "2.0"
    assert template["config_version"] == 1
    assert template["fov"]["shape"] == "rectangle"
    assert template["fov"]["representation"] == "angles"
    assert template["incidence"]["best_deg"] == 0.0
    assert template["occlusion"] == {"policy": "reject", "tolerance": 0.0, "margin_mm": 0.0}
    assert template["provenance"]["status"] == "unverified"
    for dotted in (
        "fov.horizontal_deg",
        "working_distance.best_mm",
        "dof.near_mm",
        "dof.far_mm",
        "incidence.max_deg",
        "resolution.point_spacing_mm",
    ):
        node = template
        for part in dotted.split("."):
            node = node[part]
        assert node is None, dotted
    issues = st.validate_template(template)
    assert issues and all(item.startswith("[unverified]") for item in issues)

    auto = st.new_template(sensor_type="multi_line_structured_light")
    assert auto["sensor_type"] == "multi_line_structured_light"
    assert auto["template_id"].startswith("multi_line_structured_light-")
    assert auto["template_id"] != st.new_template()["template_id"]

    with pytest.raises(ConfigError) as info:
        st.new_template(sensor_type="lidar")
    assert _code(info.value) == "CONFIG_INVALID"
    with pytest.raises(ConfigError):
        st.new_template(template_id="../evil")
    with pytest.raises(ConfigError) as info2:
        st.new_template(base_preset="no_such_preset")
    assert _code(info2.value) == "CONFIG_INVALID"


def test_new_template_from_preset_keeps_provenance_and_resets_audit():
    template = st.new_template(base_preset="area_structured_light", template_id="area-copy")
    assert template["template_id"] == "area-copy"
    assert template["config_version"] == 1
    assert template["audit"]["source_preset"] == "area_structured_light"
    assert template["audit"]["change_set"] == []
    assert template["provenance"]["status"] == "simulation_assumption"
    assert template["fov"]["horizontal_deg"] == 38.26
    assert st.semantic_digest(template) == st.semantic_digest(_area_preset())

    multi = st.new_template(base_preset="multi_line_structured_light")
    assert multi["sensor_type"] == "multi_line_structured_light"
    assert multi["extensions"]["structured_light"]["line_count"] == 116
    with pytest.raises(ConfigError):
        st.new_template(base_preset="multi_line_structured_light", sensor_type="lidar")


@pytest.mark.parametrize(
    "pointer, value, fragment",
    [
        ("/occlusion/tolerance", 1.5, "occlusion.tolerance"),
        ("/occlusion/margin_mm", -0.1, "occlusion.margin_mm"),
        ("/incidence/max_deg", 90.0, "incidence.max_deg"),
        ("/incidence/max_deg", 0.0, "incidence.max_deg"),
        ("/incidence/best_deg", 60.0, "incidence"),
        ("/working_distance/min_mm", 500.0, "working_distance"),
        ("/working_distance/max_mm", 400.0, "working_distance"),
        ("/working_distance/min_scan_distance_mm", 360.0, "working_distance"),
        ("/dof/near_mm", 500.0, "dof"),
        ("/dof/far_mm", 480.0, "dof"),
        ("/resolution/point_spacing_mm", 0.0, "resolution.point_spacing_mm"),
        ("/resolution/point_spacing_mm", 400.0, "resolution.point_spacing_mm"),
        ("/resolution/depth_resolution_mm", "0.015", "resolution.depth_resolution_mm"),
        ("/occlusion/policy", "ignore", "occlusion.policy"),
        ("/fov/shape", "triangle", "fov.shape"),
        ("/sensor_type", "lidar", "sensor_type"),
        ("/schema_version", "0.1", "schema_version"),
        ("/template_id", "../x", "template_id"),
        ("/config_version", 0, "config_version"),
    ],
)
def test_validate_template_rejects_invalid_values(tmp_path, pointer, value, fragment):
    target_dir = tmp_path / "scanners"
    template = _area_preset()
    node = template
    parts = [p for p in pointer.split("/") if p]
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value
    problems = _hard(template)
    assert problems, pointer
    assert any(item.startswith(fragment) for item in problems), (pointer, problems)
    with pytest.raises(ConfigError) as info:
        st.save_template(template, target_dir)
    assert _code(info.value) == "CONFIG_INVALID"
    assert not target_dir.exists()


def test_validate_template_rejects_nan_and_inf(tmp_path):
    for bad in (math.nan, math.inf, -math.inf):
        template = _area_preset()
        template["occlusion"]["tolerance"] = bad
        problems = _hard(template)
        assert any("occlusion.tolerance" in item and "finite" in item for item in problems)
        with pytest.raises(ConfigError) as info:
            st.semantic_digest(template)
        assert _code(info.value) == "CONFIG_INVALID"
        with pytest.raises(ConfigError):
            st.export_template(template, tmp_path / "nan.json")
    assert not list(tmp_path.iterdir())
    # NaN must not slip through the comparison gates either
    template = _area_preset()
    template["working_distance"]["min_mm"] = math.nan
    assert any("finite" in item for item in _hard(template))


def test_validate_template_accepts_legitimate_zero_and_none():
    template = _area_preset()
    template["occlusion"]["tolerance"] = 0.0
    template["occlusion"]["margin_mm"] = 0.0
    template["incidence"]["best_deg"] = 0.0
    template["resolution"]["repeatability_mm"] = 0.0
    assert st.validate_template(template) == []


def test_unverified_draft_can_be_saved_but_configured_with_holes_cannot(tmp_path):
    draft = st.new_template(template_id="draft")
    path = st.save_template(draft, tmp_path / "scanners")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    issues = st.validate_template(loaded)
    assert issues and all(item.startswith("[unverified]") for item in issues)
    assert loaded["provenance"]["status"] == "unverified"

    claiming = copy.deepcopy(draft)
    claiming["provenance"]["status"] = "configured"
    problems = _hard(claiming)
    assert any(item.startswith("provenance.status") for item in problems)
    with pytest.raises(ConfigError) as info:
        st.save_template(claiming, tmp_path / "scanners")
    assert _code(info.value) == "CONFIG_INVALID"
    assert sorted(p.name for p in (tmp_path / "scanners").iterdir()) == ["draft.json"]


def test_validate_template_profile_rules():
    template = _area_preset()
    template["fov"]["representation"] = "profile"
    template["fov"]["vs_working_distance"] = [
        {"working_distance_mm": 350.0, "width": 240.0, "height": 130.0},
        {"working_distance_mm": 490.0, "width": 340.0, "height": 190.0},
    ]
    assert st.validate_template(template) == []
    template["fov"]["vs_working_distance"].reverse()
    assert any("strictly increase" in item for item in _hard(template))
    template["fov"]["vs_working_distance"] = [{"working_distance_mm": 350.0, "width": 240.0, "height": 130.0}]
    assert any("at least 2" in item for item in _hard(template))
    del template["fov"]["vs_working_distance"]
    template["fov"]["representation"] = "angles"
    template["fov"]["vs_working_distance"] = [{"working_distance_mm": 1.0, "width": 1.0, "height": 1.0}]
    assert any("only valid with representation 'profile'" in item for item in _hard(template))


# ---------------------------------------------------------------------------
# Digests and change set
# ---------------------------------------------------------------------------
def test_semantic_digest_ignores_time_identity_and_notes():
    template = _area_preset()
    base = st.semantic_digest(template)
    assert base.startswith("sha256:") and len(base) == len("sha256:") + 64

    stamped = st.touch_audit(template, "alice", [])
    assert stamped["config_version"] == template["config_version"] + 1
    assert stamped["audit"]["modified_by"] == "alice"
    assert st.semantic_digest(stamped) == base

    noted = copy.deepcopy(stamped)
    noted["audit"]["modified_at_utc"] = "2099-01-01T00:00:00Z"
    noted["fov"]["_note_extra"] = "说明"
    noted["provenance"]["source_note"] = "changed"
    noted["extensions"]["structured_light"]["_note"] = "changed"
    assert st.semantic_digest(noted) == base

    cloned = st.copy_template(stamped, "area-copy")
    assert cloned["template_id"] == "area-copy"
    assert cloned["config_version"] == 1
    assert cloned["audit"]["copied_from"] == "area_structured_light"
    assert st.semantic_digest(cloned) == base

    with pytest.raises(ConfigError):
        st.copy_template(stamped, "bad id/with slash")
    with pytest.raises(ConfigError):
        st.touch_audit(template, "", [])


def test_canonical_semantic_json_is_sorted_compact_and_utf8():
    left = {"b": 1, "a": {"y": [1, 2], "x": 0.1}, "_note": "n", "audit": {"modified_at_utc": "z"}, "template_id": "t", "config_version": 7}
    right = {"audit": {"modified_at_utc": "a"}, "config_version": 1, "template_id": "u", "a": {"x": 0.1, "y": [1, 2]}, "b": 1}
    assert st.canonical_semantic_json(left) == st.canonical_semantic_json(right) == '{"a":{"x":0.1,"y":[1,2]},"b":1}'
    assert st.canonical_semantic_json({"k": "中文"}) == '{"k":"中文"}'
    assert st.canonical_semantic_json({"k": 1.50}) == '{"k":1.5}'
    assert st.canonical_semantic_json({"k": 1e-7}) == '{"k":1e-07}'
    assert st.canonical_semantic_json({"k": 38.26}) == json.dumps({"k": 38.26}, separators=(",", ":"))


@pytest.mark.parametrize(
    "patch",
    [
        {"fov": {"horizontal_deg": 38.27}},
        {"fov": {"reference_footprint_mm": {"width": 341.0}}},
        {"fov": {"shape": "circle", "horizontal_deg": None, "vertical_deg": None, "diameter_deg": 40.0, "reference_footprint_mm": {"diameter": 300.0}}},
        {"working_distance": {"best_mm": 491.0}},
        {"dof": {"near_mm": 351.0}},
        {"incidence": {"max_deg": 44.0}},
        {"occlusion": {"policy": "score"}},
        {"resolution": {"point_spacing_mm": 0.09}},
        {"model_name": "RealModel"},
        {"sensor_type": "multi_line_structured_light"},
        {"extensions": {"structured_light": {"frame_time_s": 0.3}}},
        {"provenance": {"status": "unverified"}},
    ],
)
def test_any_semantic_change_changes_the_digest(patch):
    template = _area_preset()
    edited, change_set = st.edit_template(template, patch)
    assert st.semantic_digest(edited) != st.semantic_digest(template), patch
    assert change_set, patch
    assert st.semantic_digest(template) == st.semantic_digest(_area_preset())


def test_capability_digest_is_the_kernel_digest_and_follows_every_judged_quantity():
    template = _area_preset()
    base = st.capability_digest(template)
    assert base != st.semantic_digest(template)
    # single authority: the stored digest is what the kernel will fingerprint
    assert base == st.kernel_capability(template).digest()
    # identity-only edits never move it (renaming a template keeps its plans)
    renamed = dict(template, template_id="renamed", config_version=99)
    assert st.capability_digest(renamed) == base
    # every quantity the kernel judges – or needs in order to judge – moves it,
    # including sampling-relevant extensions a narrower hash would have missed
    for patch in (
        {"incidence": {"max_deg": 40.0}},
        {"provenance": {"status": "unverified"}},
        {"extensions": {"structured_light": {"frame_time_s": 0.5}}},
        {"extensions": {"simulation_assumptions": {"footprint_grid_cols": 31}}},
    ):
        edited, _ = st.edit_template(template, patch)
        assert st.capability_digest(edited) != base, patch
    # documentation never moves it, wherever it sits
    noted = copy.deepcopy(template)
    noted["extensions"]["structured_light"]["_note_x"] = "说明"
    noted["extensions"]["simulation_assumptions"]["source_note"] = "ui only"
    assert st.capability_digest(noted) == base


def test_kernel_rejects_inconsistent_fov_edit_even_when_lint_passes():
    """The kernel is the fail-closed gate: an angle-only edit contradicts the
    reference footprint; nothing may be saved in that state."""
    template = _area_preset()
    edited, _ = st.edit_template(template, {"fov": {"horizontal_deg": 41.0}})
    problems = st.validate_template(edited)
    hard = [item for item in problems if not item.startswith("[unverified]")]
    assert hard and "fov.reference_footprint_mm" in hard[0]
    assert "disagree" in hard[0]
    with pytest.raises(ConfigError) as info:
        st.save_template(edited, Path(tempfile.mkdtemp()) / "scanners")
    assert _code(info.value) == "CONFIG_INVALID"
    violations = info.value.to_payload()["details"]["violations"]
    assert any(item["field"] == "fov.reference_footprint_mm" for item in violations)
    # a consistent edit of both representations is accepted
    width = 2.0 * 490.0 * math.tan(math.radians(41.0) / 2.0)
    consistent, _ = st.edit_template(template, {"fov": {"horizontal_deg": 41.0, "reference_footprint_mm": {"width": width}}})
    assert [item for item in st.validate_template(consistent) if not item.startswith("[unverified]")] == []
    assert st.capability_digest(consistent) != st.capability_digest(template)


def test_default_consistency_tolerance_is_strict_unless_declared():
    """Without a declared tolerance the kernel judges at 1e-6; the preset's
    rounded angles only pass because it declares 1e-3 explicitly."""
    template = _area_preset()
    assert template["fov"]["consistency_tolerance"] == 1e-3
    strict = copy.deepcopy(template)
    del strict["fov"]["consistency_tolerance"]
    assert st.kernel_problems(strict) and "disagree" in st.kernel_problems(strict)[0]
    assert st.kernel_problems(template) == []


def test_change_set_is_sorted_by_json_pointer_and_ignores_ui_only_fields():
    template = _area_preset()
    before = copy.deepcopy(template)
    patch = {
        "resolution": {"point_spacing_mm": 0.09, "_note": "说明改了"},
        "audit": {"modified_at_utc": "2099-01-01T00:00:00Z", "modified_by": "bob"},
        "fov": {"vertical_deg": 22.0, "_note": "x"},
        "provenance": {"source_note": "ui only"},
        "template_id": "renamed",
        "config_version": 99,
        "incidence": {"max_deg": 30.0},
        "extensions": {"structured_light": {"frame_time_s": 0.25}},
    }
    edited, change_set = st.edit_template(template, patch)
    assert template == before
    pointers = [item["pointer"] for item in change_set]
    assert pointers == sorted(pointers)
    assert pointers == [
        "/extensions/structured_light/frame_time_s",
        "/fov/vertical_deg",
        "/incidence/max_deg",
        "/resolution/point_spacing_mm",
    ]
    assert [item["op"] for item in change_set] == ["replace"] * 4
    by_pointer = {item["pointer"]: item for item in change_set}
    assert by_pointer["/fov/vertical_deg"]["before"] == 21.94
    assert by_pointer["/fov/vertical_deg"]["after"] == 22.0
    assert by_pointer["/incidence/max_deg"]["after"] == 30.0
    assert edited["template_id"] == "renamed" and edited["audit"]["modified_by"] == "bob"
    assert edited["fov"]["_note"] == "x"

    # nothing semantic -> empty change set
    same, empty = st.edit_template(template, {"fov": {"_note": "n"}, "audit": {"change_set": [{"x": 1}]}})
    assert empty == []
    assert st.semantic_digest(same) == st.semantic_digest(template)

    # add / remove / nested escape
    escaped, _ = st.edit_template(template, {"extensions": {"a/b~c": {"value": 1}}})
    removed, removed_set = st.edit_template(escaped, {"extensions": {"a/b~c": None}})
    assert [item["pointer"] for item in removed_set] == ["/extensions/a~1b~0c"]
    assert removed_set[0]["op"] == "replace" and removed_set[0]["after"] is None
    added, add_set = st.edit_template(template, {"extensions": {"brand_new": {"k": 1}}})
    assert add_set == [{"pointer": "/extensions/brand_new", "op": "add", "after": {"k": 1}}]
    removed_tree = copy.deepcopy(added)
    del removed_tree["extensions"]["brand_new"]
    assert st.semantic_change_set(added, removed_tree) == [
        {"pointer": "/extensions/brand_new", "op": "remove", "before": {"k": 1}}
    ]
    assert st.semantic_digest(removed_tree) == st.semantic_digest(template)
    with pytest.raises(ConfigError):
        st.edit_template(template, "not an object")
    with pytest.raises(ConfigError):
        st.edit_template("not a template", {})


def test_touch_audit_bumps_version_and_sorts_change_set():
    template = _area_preset()
    change_set = [
        {"pointer": "/resolution/point_spacing_mm", "op": "replace", "before": 0.08, "after": 0.09},
        {"pointer": "/fov/vertical_deg", "op": "replace", "before": 21.94, "after": 22.0},
    ]
    stamped = st.touch_audit(template, "carol", change_set)
    assert [item["pointer"] for item in stamped["audit"]["change_set"]] == ["/fov/vertical_deg", "/resolution/point_spacing_mm"]
    assert stamped["audit"]["modified_by"] == "carol"
    assert stamped["audit"]["created_by"] == template["audit"]["created_by"]
    assert stamped["audit"]["modified_at_utc"].endswith("Z") and stamped["audit"]["modified_at_utc"] >= "2026-12-01T00:00:00Z"
    assert stamped["config_version"] == 2
    assert template["config_version"] == 1 and template["audit"]["change_set"] == []
    edited, _ = st.edit_template(template, {"fov": {"vertical_deg": 22.0}}, actor="dave")
    assert edited["config_version"] == 2 and edited["audit"]["modified_by"] == "dave"


# ---------------------------------------------------------------------------
# Save / conflict / atomicity
# ---------------------------------------------------------------------------
def _tmp_store(tmp_path):
    return st.TemplateStore(tmp_path / "scanners")


def test_crud_round_trip(tmp_path):
    store = _tmp_store(tmp_path)
    assert store.list() == []

    template = st.new_template(base_preset="area_structured_light", template_id="lab-scanner")
    path = store.put(template)
    assert path == tmp_path / "scanners" / "lab-scanner.json"
    assert path.is_file()

    listing = store.list()
    assert [item["template_id"] for item in listing] == ["lab-scanner"]
    assert listing[0]["provenance_status"] == "simulation_assumption"
    assert listing[0]["sensor_type"] == "area_structured_light"
    assert listing[0]["config_version"] == 1

    loaded = store.get("lab-scanner")
    assert st.semantic_digest(loaded) == st.semantic_digest(template)
    assert loaded["audit"]["source_digest"] == st.source_digest(path.read_text(encoding="utf-8-sig"))

    # A semantic edit that keeps every cross-field constraint satisfied (an
    # angle-only edit would contradict the reference footprint and be rejected
    # by the kernel gate, see test_kernel_rejects_inconsistent_fov_edit).
    edited, change_set = st.edit_template(loaded, {"incidence": {"max_deg": 40.0}, "model_name": "Confirmed-1"}, actor="erin")
    assert [item["pointer"] for item in change_set] == ["/incidence/max_deg", "/model_name"]
    # saving the edit over the previous version needs explicit confirmation
    with pytest.raises(ConfigError) as info:
        store.put(edited)
    assert _code(info.value) == "TEMPLATE_CONFLICT"
    store.put(edited, overwrite=True)
    assert store.get("lab-scanner")["incidence"]["max_deg"] == 40.0
    assert store.get("lab-scanner")["config_version"] == 2
    assert store.get("lab-scanner")["audit"]["modified_by"] == "erin"
    assert [item["pointer"] for item in store.get("lab-scanner")["audit"]["change_set"]] == ["/incidence/max_deg", "/model_name"]

    clone = st.copy_template(store.get("lab-scanner"), "lab-scanner-copy")
    store.put(clone)
    assert [item["template_id"] for item in store.list()] == ["lab-scanner", "lab-scanner-copy"]

    exported = store.export("lab-scanner", tmp_path / "out" / "export.json")
    assert exported.is_file()
    store.delete("lab-scanner-copy")
    assert [item["template_id"] for item in store.list()] == ["lab-scanner"]
    with pytest.raises(ConfigError) as info2:
        store.get("lab-scanner-copy")
    assert _code(info2.value) == "CONFIG_INVALID"
    with pytest.raises(ConfigError):
        store.delete("lab-scanner-copy")
    with pytest.raises(ConfigError):
        store.get("../../etc/passwd")


def test_same_id_different_digest_conflicts_and_keeps_both_versions(tmp_path):
    store = _tmp_store(tmp_path)
    original = st.new_template(base_preset="area_structured_light", template_id="dup")
    store.put(original)
    disk_bytes = (tmp_path / "scanners" / "dup.json").read_bytes()

    other = st.new_template(base_preset="multi_line_structured_light", template_id="dup")
    with pytest.raises(ConfigError) as info:
        store.put(other)
    assert _code(info.value) == "TEMPLATE_CONFLICT"
    details = info.value.to_payload()["details"]
    assert details["disk"]["semantic_digest"] == st.semantic_digest(original)
    assert details["memory"]["semantic_digest"] == st.semantic_digest(other)
    assert details["disk"]["capability_digest"] != details["memory"]["capability_digest"]
    assert {item["pointer"] for item in details["diff"]} >= {"/sensor_type", "/fov/horizontal_deg", "/dof/near_mm"}
    assert info.value.field == "dup"
    assert (tmp_path / "scanners" / "dup.json").read_bytes() == disk_bytes


def test_same_semantics_is_idempotent_even_with_other_timestamps(tmp_path):
    store = _tmp_store(tmp_path)
    template = st.new_template(base_preset="area_structured_light", template_id="same")
    store.put(template)
    first = (tmp_path / "scanners" / "same.json").read_text(encoding="utf-8")

    restamped = st.touch_audit(template, "someone", [])
    restamped["fov"]["_note"] = "only documentation"
    restamped["template_id"] = "same"
    store.put(restamped)
    second = (tmp_path / "scanners" / "same.json").read_text(encoding="utf-8")
    assert json.loads(first)["semantic_digest"] == json.loads(second)["semantic_digest"]
    assert json.loads(second)["audit"]["modified_by"] == "someone"
    assert json.loads(second)["source_digest"] != json.loads(first)["source_digest"]


def test_overwrite_rejects_stale_base_version(tmp_path):
    store = _tmp_store(tmp_path)
    store.put(st.new_template(base_preset="area_structured_light", template_id="race"))
    stale = store.get("race")
    fresh = store.get("race")
    store.put(st.edit_template(fresh, {"incidence": {"max_deg": 41.0}}, actor="a")[0], overwrite=True)
    with pytest.raises(ConfigError) as info:
        store.put(st.edit_template(stale, {"incidence": {"max_deg": 42.0}}, actor="b")[0], overwrite=True)
    assert _code(info.value) == "TEMPLATE_CONFLICT"
    assert "changed on disk" in info.value.message
    assert store.get("race")["incidence"]["max_deg"] == 41.0


def test_atomic_save_failure_never_reports_success(tmp_path, monkeypatch):
    target_dir = tmp_path / "scanners"
    template = st.new_template(base_preset="area_structured_light", template_id="atomic")
    path = st.save_template(template, target_dir)
    good_bytes = path.read_bytes()

    def boom(src, dst):
        raise OSError("replace blocked")

    monkeypatch.setattr(st.os, "replace", boom)
    edited = st.edit_template(template, {"incidence": {"max_deg": 40.0}})[0]
    with pytest.raises(ConfigError) as info:
        st.save_template(edited, target_dir, overwrite=True)
    assert _code(info.value) == "TEMPLATE_IO_ERROR"
    assert info.value.to_payload()["details"]["retryable"] is True
    assert path.read_bytes() == good_bytes
    assert sorted(p.name for p in target_dir.iterdir()) == ["atomic.json"]
    assert not list(target_dir.glob("*.tmp")) and not list(target_dir.glob(".*.tmp"))

    # a brand new file: nothing is left behind either
    with pytest.raises(ConfigError) as info2:
        st.save_template(st.new_template(base_preset="area_structured_light", template_id="atomic-2"), target_dir)
    assert _code(info2.value) == "TEMPLATE_IO_ERROR"
    assert not (target_dir / "atomic-2.json").exists()
    assert sorted(p.name for p in target_dir.iterdir()) == ["atomic.json"]

    # a failing write (not just replace) is reported the same way
    monkeypatch.undo()
    monkeypatch.setattr(st.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("fsync failed")))
    with pytest.raises(ConfigError) as info3:
        st.save_template(edited, target_dir, overwrite=True)
    assert _code(info3.value) == "TEMPLATE_IO_ERROR"
    assert path.read_bytes() == good_bytes
    assert sorted(p.name for p in target_dir.iterdir()) == ["atomic.json"]


def test_save_rejects_invalid_template_before_touching_disk(tmp_path):
    target_dir = tmp_path / "scanners"
    template = st.new_template(base_preset="area_structured_light", template_id="bad")
    template["incidence"]["max_deg"] = 95.0
    with pytest.raises(ConfigError) as info:
        st.save_template(template, target_dir)
    assert _code(info.value) == "CONFIG_INVALID"
    assert any(v["field"] == "incidence.max_deg" for v in info.value.violations)
    assert not target_dir.exists()


# ---------------------------------------------------------------------------
# Import / export
# ---------------------------------------------------------------------------
def test_import_legacy_fragment_migrates_and_does_not_write(tmp_path):
    fragment_path = tmp_path / "fragment.json"
    _write_json(fragment_path, LEGACY_FRAGMENT)
    template = st.import_template(fragment_path)

    assert template["schema_version"] == "2.0"
    assert template["template_id"] == "area_structured_light"
    assert template["provenance"]["status"] == "simulation_assumption"
    assert template["provenance"]["source"] == "migrated_from_schema_0.1"
    assert template["fov"]["horizontal_deg"] == 38.26
    assert template["dof"] == {"near_mm": None, "far_mm": None}
    assert template["working_distance"]["min_mm"] is None
    assert template["incidence"] == {"best_deg": 0.0, "max_deg": None}
    assert template["extensions"]["structured_light"]["frame_time_s"] == 0.2
    assert "working_distance_range_incomplete" in template["audit"]["migration_warnings"]
    assert template["audit"]["source_digest"] == st.source_digest(fragment_path.read_text(encoding="utf-8"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fragment.json"]
    assert not _hard(template)
    assert st.list_presets()  # the real preset directory is untouched


def test_import_legacy_document_needs_a_sensor_choice(tmp_path):
    path = tmp_path / "sensors.json"
    _write_json(path, _legacy_document())
    with pytest.raises(ConfigError) as info:
        st.import_template(path)
    assert _code(info.value) == "CONFIG_INVALID"
    multi = st.import_template(path, sensor_key="multi_line_structured_light")
    assert multi["template_id"] == "multi_line_structured_light"
    assert multi["extensions"]["structured_light"]["line_count"] == 116
    assert multi["extensions"]["simulation_assumptions"]["sweep_steps"] == 8

    single = _legacy_document()
    single["sensors"] = {"area_structured_light": single["sensors"]["area_structured_light"]}
    _write_json(path, single)
    assert st.import_template(path)["template_id"] == "area_structured_light"

    active = _legacy_document()
    active["active_sensor"] = "multi_line_structured_light"
    _write_json(path, active)
    assert st.import_template(path)["template_id"] == "multi_line_structured_light"


def test_import_rejects_unsupported_broken_and_tampered_files(tmp_path):
    newer = tmp_path / "newer.json"
    _write_json(newer, {"schema_version": "2.1", "template_id": "x"})
    with pytest.raises(ConfigError) as info:
        st.import_template(newer)
    assert _code(info.value) == "VERSION_UNSUPPORTED"

    older = tmp_path / "older.json"
    _write_json(older, {"schema_version": "1.0", "template_id": "x"})
    with pytest.raises(ConfigError) as info2:
        st.import_template(older)
    assert _code(info2.value) == "VERSION_UNSUPPORTED"

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError) as info3:
        st.import_template(broken)
    assert _code(info3.value) == "CONFIG_INVALID"

    with pytest.raises(ConfigError) as info4:
        st.import_template(tmp_path / "missing.json")
    assert _code(info4.value) == "CONFIG_INVALID"

    # hand-edited value without recomputing the digests
    tampered = tmp_path / "tampered.json"
    st.export_template(_area_preset(), tampered)
    document = json.loads(tampered.read_text(encoding="utf-8"))
    document["incidence"]["max_deg"] = 60.0
    _write_json(tampered, document)
    with pytest.raises(ConfigError) as info5:
        st.import_template(tampered)
    assert _code(info5.value) == "CONFIG_INVALID"
    assert any("semantic_digest" in v["field"] for v in info5.value.violations)
    with pytest.raises(ConfigError) as info6:
        st.list_presets(tampered.parent)
    assert _code(info6.value) == "CONFIG_INVALID"


def test_export_contains_three_digests_and_round_trips(tmp_path):
    template = st.touch_audit(_area_preset(), "frank", [{"pointer": "/fov/vertical_deg", "op": "replace"}])
    out = tmp_path / "deep" / "area.json"
    assert st.export_template(template, out) == out
    document = json.loads(out.read_text(encoding="utf-8"))

    for key in ("capability_digest", "semantic_digest", "source_digest"):
        assert document[key].startswith("sha256:") and len(document[key]) == 71
    assert document["semantic_digest"] == st.semantic_digest(template)
    assert document["capability_digest"] == st.capability_digest(template)
    assert document["audit"]["modified_by"] == "frank"

    body = {k: v for k, v in document.items() if k != "source_digest"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert document["source_digest"] == "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    raw = out.read_bytes()
    assert st.source_digest(out.read_text(encoding="utf-8")) == st.source_digest(raw)
    assert document["source_digest"] != st.source_digest(raw)  # content digest vs. raw file bytes
    assert st.source_digest("abc") == st.source_digest(b"abc")

    imported = st.import_template(out)
    assert st.semantic_digest(imported) == document["semantic_digest"]
    assert st.capability_digest(imported) == document["capability_digest"]
    assert imported["audit"]["source_path"] == str(out)
    # export replaces an existing file (explicit user action) atomically
    assert st.export_template(_area_preset(), out) == out
    assert json.loads(out.read_text(encoding="utf-8"))["audit"]["modified_by"] == "preset"
    assert sorted(p.name for p in out.parent.iterdir()) == ["area.json"]
    with pytest.raises(ConfigError):
        st.export_template({"schema_version": "2.0"}, out)


def test_presets_load_and_validate():
    presets = st.list_presets()
    assert tuple(item["preset_id"] for item in presets) == st.PRESET_IDS == ("area_structured_light", "multi_line_structured_light")
    assert all(Path(item["path"]).parent == REPO_ROOT / "configs" / "scanners" for item in presets)
    for item in presets:
        template = item["template"]
        assert st.validate_template(template) == []
        assert template["model_name"] == "TODO_CONFIRM"
        assert template["provenance"]["status"] == "simulation_assumption"
        assert template["schema_version"] == "2.0"
        assert template["sensor_type"] == item["preset_id"]
        assert template["audit"]["modified_at_utc"] == "2026-12-01T00:00:00Z"

    area = presets[0]["template"]
    assert area["fov"]["horizontal_deg"] == 38.26 and area["fov"]["vertical_deg"] == 21.94
    assert area["working_distance"]["best_mm"] == 490.0
    assert area["fov"]["reference_footprint_mm"] == {"width": 340.0, "height": 190.0}
    assert (area["dof"]["near_mm"], area["dof"]["far_mm"]) == (350.0, 650.0)
    assert area["incidence"]["max_deg"] == 45.0
    assert area["resolution"] == {
        "point_spacing_mm": 0.08,
        "lateral_resolution_mm": None,
        "depth_resolution_mm": 0.015,
        "repeatability_mm": 0.003,
        "_note": area["resolution"]["_note"],
    }
    assert area["extensions"]["structured_light"]["frame_time_s"] == 0.2

    multi = presets[1]["template"]
    assert multi["extensions"]["structured_light"]["line_count"] == 116
    assert multi["extensions"]["structured_light"]["line_spacing_deg"] == 0.30
    assert multi["extensions"]["structured_light"]["sweep_steps"] == 8
    assert multi["extensions"]["structured_light"]["stripe_width_mm"] == 3.0
    assert (multi["dof"]["near_mm"], multi["dof"]["far_mm"]) == (300.0, 900.0)
    assert multi["working_distance"]["best_mm"] == 610.0
    assert multi["fov"]["reference_footprint_mm"] == {"width": 610.0, "height": 640.0}
    assert multi["fov"]["reference_footprint_station"] == "max"
    assert multi["resolution"]["point_spacing_mm"] == 0.02
    assert multi["resolution"]["depth_resolution_mm"] == 0.02


def test_scanner_directory_can_be_overridden(tmp_path, monkeypatch):
    override = tmp_path / "custom"
    override.mkdir()
    monkeypatch.setenv(st.SCANNER_DIR_ENV, str(override))
    assert st.default_scanner_dir() == override
    assert st.list_presets() == []
    with pytest.raises(ConfigError):
        st.new_template(base_preset="area_structured_light")
    (override / "area_structured_light.json").write_bytes((REPO_ROOT / "configs" / "scanners" / "area_structured_light.json").read_bytes())
    assert st.new_template(base_preset="area_structured_light")["fov"]["horizontal_deg"] == 38.26
    monkeypatch.delenv(st.SCANNER_DIR_ENV)
    monkeypatch.setenv(st.CONFIG_DIR_ENV, str(tmp_path / "cfg"))
    assert st.default_scanner_dir() == tmp_path / "cfg" / "scanners"
    monkeypatch.delenv(st.CONFIG_DIR_ENV)
    assert st.default_scanner_dir() == REPO_ROOT / "configs" / "scanners"


# ---------------------------------------------------------------------------
# Property / fuzz (§11.2)
# ---------------------------------------------------------------------------
def _shuffle_keys(value, rng):
    if isinstance(value, dict):
        items = [(k, _shuffle_keys(v, rng)) for k, v in value.items()]
        rng.shuffle(items)
        return dict(items)
    if isinstance(value, list):
        return [_shuffle_keys(v, rng) for v in value]
    return value


def _insert_notes(value, rng, path="/"):
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            out[k] = _insert_notes(v, rng, path + k + "/")
            if rng.random() < 0.25:
                out["_note_" + str(rng.randrange(1000))] = "说明 " + str(rng.random())
        if rng.random() < 0.3:
            out["source_note"] = "ui only"
        return out
    if isinstance(value, list):
        return [_insert_notes(v, rng, path) for v in value]
    return value


_CAPABILITY_LEAVES = [
    ("fov", "horizontal_deg"), ("fov", "vertical_deg"), ("fov", "reference_working_distance_mm"),
    ("working_distance", "min_mm"), ("working_distance", "best_mm"), ("working_distance", "max_mm"),
    ("dof", "near_mm"), ("dof", "far_mm"), ("incidence", "best_deg"), ("incidence", "max_deg"),
    ("occlusion", "tolerance"), ("occlusion", "margin_mm"), ("resolution", "point_spacing_mm"),
]


def test_property_key_order_and_notes_do_not_change_digests():
    rng = random.Random(42)
    for preset in st.list_presets():
        template = preset["template"]
        base_semantic = st.semantic_digest(template)
        base_capability = st.capability_digest(template)
        canonical = st.canonical_semantic_json(template)
        for _ in range(50):
            variant = _insert_notes(_shuffle_keys(template, rng), rng)
            variant["audit"]["modified_at_utc"] = "20%03d-01-01T00:00:00Z" % rng.randrange(0, 999)
            variant["audit"]["change_set"] = [{"pointer": "/x", "op": "replace", "before": rng.random()}]
            variant["config_version"] = rng.randrange(1, 10**6)
            variant["template_id"] = "renamed-%d" % rng.randrange(10)
            assert st.semantic_digest(variant) == base_semantic
            assert st.capability_digest(variant) == base_capability
            assert st.canonical_semantic_json(variant) == canonical
            assert st.validate_template(variant) == []


def test_property_any_semantic_leaf_change_changes_digest():
    rng = random.Random(42)
    for preset in st.list_presets():
        template = preset["template"]
        base = st.semantic_digest(template)
        base_cap = st.capability_digest(template)
        for _ in range(200):
            variant = _shuffle_keys(template, rng)
            section, leaf = rng.choice(_CAPABILITY_LEAVES)
            old = variant[section][leaf]
            if old is None:
                continue
            new = old + rng.uniform(1e-9, 5.0)
            variant[section][leaf] = new
            change_set = st.semantic_change_set(template, variant)
            assert st.semantic_digest(variant) != base
            # A leaf that contradicts another representation (angle vs.
            # footprint) is not a capability at all: the kernel refuses it,
            # which is a stronger statement than "a different digest".
            try:
                assert st.capability_digest(variant) != base_cap
            except ConfigError:
                assert st.kernel_problems(variant)
            assert [item["pointer"] for item in change_set] == [f"/{section}/{leaf}"]
            assert change_set[0]["op"] == "replace"
            assert st.semantic_change_set(template, variant) == st.semantic_change_set(_shuffle_keys(template, rng), _insert_notes(variant, rng))


def test_property_json_round_trip_is_stable():
    rng = random.Random(42)
    for preset in st.list_presets():
        template = preset["template"]
        for _ in range(20):
            text = json.dumps(_shuffle_keys(template, rng), ensure_ascii=False, indent=rng.choice([None, 1, 4]))
            reloaded = json.loads(text)
            assert st.semantic_digest(reloaded) == st.semantic_digest(template)
            assert st.capability_digest(reloaded) == st.capability_digest(template)
