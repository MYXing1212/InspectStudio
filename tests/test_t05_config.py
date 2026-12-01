# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T05 configuration and scenario tests.

Run from the repository root:
    python -m pytest tests/test_t05_config.py -v

Covers the T05 acceptance item "配置改一个参数无需改代码即可生效" (a T02 item that
T05 must not regress) plus the structural rules of ``docs/design/02`` §7 step 3.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import inspect_core as core

from inspect_studio.config import (
    CONFIG_FILE_NAMES,
    CONFIG_ROOT_KEYS,
    FIDELITY_LEVELS,
    ConfigError,
    apply_overrides,
    load_config,
    parse_override,
    validate_structure,
)
from inspect_studio.scenario import (
    build_fidelity_profile,
    build_scenario,
    candidate_joint_angles,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def documents() -> dict:
    """Parses the four shipped configuration files without validating them."""
    return {
        root: json.loads((CONFIGS / CONFIG_FILE_NAMES[root]).read_text(encoding="utf-8"))
        for root in CONFIG_ROOT_KEYS
    }


def violations_of(payload: dict) -> list:
    """Validates a mutated document set and returns the violation list."""
    with pytest.raises(ConfigError) as excinfo:
        validate_structure(payload)
    return list(excinfo.value.violations)


# ---------------------------------------------------------------------------
# 1. Loading and provenance
# ---------------------------------------------------------------------------
def test_loads_four_documents_and_reports_provenance():
    config = load_config()
    provenance = config.to_dict()

    assert set(provenance["files"]) == set(CONFIG_ROOT_KEYS)
    assert all(name.endswith(".json") for name in provenance["files"].values())
    assert set(provenance["file_digests"]) == set(provenance["files"].values())
    for digest in provenance["file_digests"].values():
        assert len(digest) == 64
        int(digest, 16)  # hex
    assert len(provenance["combined_digest"]) == 64
    assert provenance["fidelity_level"] == "mid"

    # Absolute paths must never leak into a report (byte-reproducibility).
    serialised = json.dumps(provenance)
    assert str(CONFIGS) not in serialised
    assert str(ROOT) not in serialised


def test_typed_accessors_match_the_shipped_configuration():
    config = load_config()

    assert config.dof() == 6
    assert config.seed() == 42
    assert config.link_radii_mm() == [70.0, 65.0, 55.0, 45.0, 38.0, 32.0, 30.0]
    assert len(config.link_radii_mm()) == config.dof() + 1
    assert config.safety_margin_mm() == pytest.approx(5.0)
    assert config.collision_mode() == "balanced"
    assert config.brep_triangulation_tolerance_mm() == pytest.approx(0.02)
    assert config.workpiece_dimensions_mm() == {
        "length_mm": 400.0,
        "width_mm": 300.0,
        "height_mm": 200.0,
    }
    # active_sensor is still a placeholder -> the first enabled block is used and
    # the fallback is recorded instead of being hidden.
    assert config.resolve_active_sensor() == ("area_structured_light", "enabled_default")
    assert config.resolve_active_sensor("multi_line_structured_light") == (
        "multi_line_structured_light",
        "requested",
    )


def test_placeholder_scan_lists_null_and_todo_fields_deterministically():
    config = load_config()
    unresolved = config.unresolved_fields()

    assert unresolved == sorted(unresolved)
    assert unresolved, "the shipped configuration still has placeholders"
    assert "robot.robot.model_name" in unresolved
    assert "cell.ball_cage.marker_count" in unresolved
    # Documentation keys are never reported.
    assert not any("_note" in field for field in unresolved)
    assert not any("_notes" in field for field in unresolved)
    # A concrete value is not a placeholder.
    assert "cell.seed" not in unresolved
    assert "cell.scene.brep_triangulation_tolerance_mm" not in unresolved


# ---------------------------------------------------------------------------
# 2. Overrides: one parameter, no code change
# ---------------------------------------------------------------------------
def test_override_changes_a_single_parameter():
    config = load_config(overrides=["cell.seed=7"])
    assert config.seed() == 7
    assert config.to_dict()["applied_overrides"] == {"cell.seed=7": "cell.seed"}

    config = load_config(overrides=["robot.collision.safety_margin_mm=11.5"])
    assert config.safety_margin_mm() == pytest.approx(11.5)

    config = load_config(overrides=["sensors.active_sensor=multi_line_structured_light"])
    assert config.resolve_active_sensor() == (
        "multi_line_structured_light",
        "config",
    )


def test_override_can_fill_a_placeholder_field():
    baseline = load_config()
    assert baseline.candidate_pose_count() is None

    config = load_config(overrides=["cell.scene.candidate_pose_count=8"])
    assert config.candidate_pose_count() == 8
    assert "cell.scene.candidate_pose_count" not in config.unresolved_fields()


def test_override_preserves_every_other_value():
    baseline = load_config()
    changed = load_config(overrides=["cell.seed=7"])

    for root in CONFIG_ROOT_KEYS:
        if root == "cell":
            continue
        assert changed.documents[root] == baseline.documents[root]
    assert changed.dof() == baseline.dof()
    assert changed.link_radii_mm() == baseline.link_radii_mm()


def test_override_changes_the_combined_digest():
    baseline = load_config()
    changed = load_config(overrides=["cell.seed=7"])
    assert changed.digest != baseline.digest
    assert load_config().digest == baseline.digest  # stable for identical input


def test_provenance_separates_source_and_effective_documents(tmp_path):
    paths = {}
    for index, root in enumerate(CONFIG_ROOT_KEYS):
        directory = tmp_path / f"root_{index}"
        directory.mkdir()
        target = directory / "same.json"
        shutil.copy(CONFIGS / CONFIG_FILE_NAMES[root], target)
        paths[root] = target

    baseline = load_config(paths=paths)
    changed = load_config(paths=paths, overrides=("cell.seed=7",))

    assert set(baseline.to_dict()["source_file_digests"]) == set(CONFIG_ROOT_KEYS)
    assert set(baseline.to_dict()["effective_file_digests"]) == set(CONFIG_ROOT_KEYS)
    assert baseline.source_file_digests == changed.source_file_digests
    assert changed.effective_file_digests["cell"] != baseline.effective_file_digests["cell"]
    assert changed.effective_file_digests["robot"] == baseline.effective_file_digests["robot"]
    assert changed.digest == changed.to_dict()["combined_digest"]


def test_value_parsing_uses_json_then_falls_back_to_string():
    assert parse_override("cell.seed=7") == ("cell", ("seed",), 7)
    assert parse_override("cell.seed=true") == ("cell", ("seed",), True)
    assert parse_override("sensors.active_sensor=area_structured_light") == (
        "sensors",
        ("active_sensor",),
        "area_structured_light",
    )
    assert parse_override('cell.ball_cage.layout="ring"') == (
        "cell",
        ("ball_cage", "layout"),
        "ring",
    )


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("seed=7", "overrides[0]"),
        ("nope.seed=7", "overrides[0].root"),
        ("cell..seed=7", "overrides[0].path"),
        ("no_equals_sign", "overrides[0]"),
    ],
)
def test_malformed_override_is_a_config_error_with_the_field_name(text, field):
    with pytest.raises(ConfigError) as excinfo:
        load_config(overrides=[text])
    error = excinfo.value
    assert error.code == "CONFIG_INVALID"
    assert error.to_payload()["details"]["field"] == field


def test_override_cannot_descend_through_a_scalar():
    with pytest.raises(ConfigError) as excinfo:
        apply_overrides({"cell": {"seed": 42}}, ["cell.seed.value=1"])
    assert excinfo.value.field == "cell.seed"


def test_unknown_fidelity_level_is_rejected():
    with pytest.raises(ConfigError) as excinfo:
        load_config(fidelity_level="ultra")
    assert excinfo.value.field == "fidelity.default_level"


def test_missing_configuration_file_is_reported_by_name(tmp_path):
    for name in CONFIG_FILE_NAMES.values():
        if name != "sensors.json":
            shutil.copy(CONFIGS / name, tmp_path / name)
    with pytest.raises(ConfigError) as excinfo:
        load_config(tmp_path)
    error = excinfo.value
    assert error.field == "sensors"
    assert "sensors.json" in error.message


def test_invalid_json_is_reported_with_the_file_name(tmp_path):
    for name in CONFIG_FILE_NAMES.values():
        shutil.copy(CONFIGS / name, tmp_path / name)
    (tmp_path / "robot.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError) as excinfo:
        load_config(tmp_path)
    assert excinfo.value.field == "robot"
    assert "robot.json" in excinfo.value.message


# ---------------------------------------------------------------------------
# 3. Structural validation (contract §7 step 3)
# ---------------------------------------------------------------------------
def test_shipped_configuration_passes_structural_validation():
    validate_structure(documents())  # must not raise


def test_dof_must_be_six():
    payload = documents()
    payload["robot"]["robot"]["dof"] = 5
    fields = [item["field"] for item in violations_of(payload)]
    assert "robot.robot.dof" in fields


def test_joint_count_and_order_are_enforced():
    payload = documents()
    payload["robot"]["joints"] = payload["robot"]["joints"][:5]
    assert "robot.joints" in [item["field"] for item in violations_of(payload)]

    payload = documents()
    payload["robot"]["joints"][2]["index"] = 4
    assert "robot.joints[2].index" in [item["field"] for item in violations_of(payload)]


def test_joint_limits_must_be_ordered():
    payload = documents()
    payload["robot"]["joints"][0]["q_min_rad"] = 1.0
    payload["robot"]["joints"][0]["q_max_rad"] = 0.5
    assert "robot.joints[0].q_min_rad" in [
        item["field"] for item in violations_of(payload)
    ]


def test_sensor_depth_of_field_must_be_ordered():
    payload = documents()
    block = payload["sensors"]["sensors"]["area_structured_light"]
    block["dof_min_mm"] = 900.0
    block["dof_max_mm"] = 400.0
    assert "sensors.sensors.area_structured_light.dof_max_mm" in [
        item["field"] for item in violations_of(payload)
    ]


def test_zero_quaternion_is_rejected():
    payload = documents()
    quaternion = payload["robot"]["flange_to_sensor"]["rotation_quat"]
    for key in ("qx", "qy", "qz", "qw"):
        quaternion[key] = 0.0
    assert "robot.flange_to_sensor.rotation_quat" in [
        item["field"] for item in violations_of(payload)
    ]


def test_two_kinematics_sources_are_mutually_exclusive():
    payload = documents()
    payload["robot"]["robot"]["kinematics_source"] = "dh"
    payload["robot"]["urdf_reference"]["path"] = "robot.urdf"
    assert "robot.dh_parameters" in [item["field"] for item in violations_of(payload)]


def test_tracker_must_be_a_fixed_stereo_pair():
    payload = documents()
    payload["cell"]["tracker"]["cameras"] = payload["cell"]["tracker"]["cameras"][:1]
    assert "cell.tracker.cameras" in [item["field"] for item in violations_of(payload)]

    payload = documents()
    payload["cell"]["tracker"]["cameras"][0]["attached_to_arm"] = True
    assert "cell.tracker.cameras[0].attached_to_arm" in [
        item["field"] for item in violations_of(payload)
    ]


def test_workpiece_envelope_is_enforced():
    payload = documents()
    payload["cell"]["scene"]["workpiece_dimensions_mm"]["length_mm"] = 900.0
    assert "cell.scene.workpiece_dimensions_mm.length_mm" in [
        item["field"] for item in violations_of(payload)
    ]


def test_brep_tolerance_must_be_in_the_unit_interval():
    payload = documents()
    payload["cell"]["scene"]["brep_triangulation_tolerance_mm"] = 0.0
    assert "cell.scene.brep_triangulation_tolerance_mm" in [
        item["field"] for item in violations_of(payload)
    ]


def test_capsule_radius_count_must_equal_dof_plus_one():
    payload = documents()
    payload["robot"]["collision"]["link_radii_mm"] = [10.0, 10.0]
    assert "robot.collision.link_radii_mm" in [
        item["field"] for item in violations_of(payload)
    ]


def test_fidelity_tiers_must_all_be_present():
    payload = documents()
    del payload["fidelity"]["levels"]["high"]
    assert "fidelity.levels.high" in [item["field"] for item in violations_of(payload)]


def test_all_violations_are_reported_at_once():
    payload = documents()
    payload["robot"]["robot"]["dof"] = 5
    payload["cell"]["scene"]["brep_triangulation_tolerance_mm"] = 9.0
    payload["fidelity"]["default_level"] = "ultra"
    violations = violations_of(payload)
    fields = {item["field"] for item in violations}
    assert {"robot.robot.dof", "cell.scene.brep_triangulation_tolerance_mm",
            "fidelity.default_level"} <= fields
    assert len(violations) >= 3


def test_missing_schema_version_is_rejected():
    payload = documents()
    del payload["sensors"]["schema_version"]
    assert "sensors.schema_version" in [item["field"] for item in violations_of(payload)]


# ---------------------------------------------------------------------------
# 4. Scenario assembly is deterministic
# ---------------------------------------------------------------------------
def test_candidate_lattice_is_deterministic_and_limit_clamped():
    config = load_config()
    first = candidate_joint_angles(config)
    second = candidate_joint_angles(config)
    assert first == second
    assert len(first) == 28
    assert all(len(row) == config.dof() for row in first)

    limits = config.simulation_assumptions("robot")["joint_limits_rad"]
    for angles in first:
        for index, value in enumerate(angles):
            low, high = limits[index]
            assert low - 1e-12 <= value <= high + 1e-12


def test_candidate_pose_count_and_sampling_density_change_effective_inputs():
    baseline = build_scenario(load_config())
    configured = load_config(
        overrides=(
            "cell.scene.candidate_pose_count=5",
            "cell.scene.sampling_density_per_mm2=0.00025",
        )
    )
    first = build_scenario(configured)
    second = build_scenario(load_config(
        overrides=(
            "cell.scene.candidate_pose_count=5",
            "cell.scene.sampling_density_per_mm2=0.00025",
        )
    ))

    assert len(baseline.candidate_poses) == 28
    assert len(first.candidate_poses) == 5
    assert first.candidate_joint_angles == second.candidate_joint_angles
    assert len(first.targets[0].samples.positions) == 12
    assert first.dataset["targets"][0]["configured_sampling_density_per_mm2"] == 0.00025
    assert first.dataset["targets"][0]["sampling_density_per_mm2"] == pytest.approx(
        12.0 / 48000.0
    )
    first = build_scenario(load_config())
    second = build_scenario(load_config())

    assert first.candidate_joint_angles == second.candidate_joint_angles
    assert json.dumps(first.dataset, sort_keys=True) == json.dumps(
        second.dataset, sort_keys=True
    )
    for left, right in zip(first.candidate_poses, second.candidate_poses):
        assert np.array_equal(
            np.array(left.to_isometry(), dtype=float),
            np.array(right.to_isometry(), dtype=float),
        )


def test_scenario_geometry_matches_the_contract():
    scenario = build_scenario(load_config())
    dataset = scenario.dataset

    assert scenario.sensor_type == "area_structured_light"
    assert scenario.sensor_source == "enabled_default"
    assert len(dataset["workpiece"]["triangles"]) == 12  # closed box
    assert len(dataset["targets"]) == 1
    assert len(dataset["targets"][0]["point_ids"]) == 9
    assert len(dataset["markers"]["positions"]) == 8
    assert len(dataset["cameras"]) == 2
    assert dataset["cameras"][0]["id"].startswith("sim_cam")
    assert scenario.profile_payload["tracker_n_min"] == 4
    # Tracker cameras come from the explicitly labelled simulation block.
    # The row also carries its producer: these two scene assumptions are the
    # Python side's own, not the kernel's, and the two are counted separately.
    assert scenario.value_sources["tracker.cameras"] == {
        "source": "simulation_assumptions",
        "origin": "python",
    }


def test_fidelity_profile_follows_the_requested_tier():
    config = load_config()
    for tier in ("low", "mid", "high"):
        profile, payload = build_fidelity_profile(config, tier)
        assert payload["level"] == tier
        assert profile.tracker_n_min == payload["tracker_n_min"]
        assert profile.coverage_tolerance == payload["coverage_tolerance"]
    low, _ = build_fidelity_profile(config, "low")
    high, _ = build_fidelity_profile(config, "high")
    assert low.occlusion_enabled is True and high.occlusion_enabled is True


#: The nine ``FidelityProfile`` members ``build_fidelity_profile`` used to drop.
#:
#: The kernel returns the profile as an object now, so there is nothing left to
#: copy and nothing left to forget -- but that is only true for as long as nobody
#: reintroduces a JSON round trip with a hand-written field list. This table is
#: the guard: each row gives one member a value the tier does *not* already have,
#: addresses it through the ``fidelity.json`` path that supplies it, and names the
#: attribute that must come back holding it. Field by field, because the defect
#: was field by field -- "8 of 17" is invisible to a test that compares totals.
#: Keyed by payload key so a failure names the member in the report's language.
FORMERLY_DROPPED_MEMBERS: dict[str, tuple[tuple[str, str], object, str]] = {
    "noise_sigma_mm": (("noise", "sigma_mm"), 0.37, "noise_sigma"),
    "angular_noise_sigma_rad": (
        ("noise", "angular_sigma_rad"), 0.0011, "angular_noise_sigma"),
    "optical_degradation": (("optical_degradation", "enabled"), True,
                            "optical_degradation"),
    "reflectance_model": (("optical_degradation", "reflectance_model"),
                          "lambertian", "reflectance_model"),
    "optical_intensity": (("optical_degradation", "intensity"), 0.42,
                          "optical_intensity"),
    "ambient_light": (("optical_degradation", "ambient_light"), 12.5,
                      "ambient_light"),
    "calibration_error_enabled": (("calibration_error", "enabled"), True,
                                  "calibration_error_enabled"),
    "calibration_error_mm": (("calibration_error", "translation_sigma_mm"), 0.75,
                             "calibration_error"),
    "calibration_rotation_sigma_rad": (
        ("calibration_error", "rotation_sigma_rad"), 0.0035,
        "calibration_rotation_sigma"),
}


def _config_with_mid_tier_values(tmp_path, assignments):
    """Copies the shipped configuration and rewrites ``levels.mid``.

    Args:
        tmp_path: Directory to write the copied documents into.
        assignments: Payload key -> ``(path, value, attribute)``, i.e. a table
            shaped like :data:`FORMERLY_DROPPED_MEMBERS`.

    Returns:
        A :class:`LoadedConfig` whose ``mid`` tier states ``assignments``.
    """
    for name in CONFIG_FILE_NAMES.values():
        shutil.copy(CONFIGS / name, tmp_path / name)
    fidelity = json.loads((CONFIGS / "fidelity.json").read_text(encoding="utf-8"))
    tier = fidelity["levels"]["mid"]
    for path, value, _attr in assignments.values():
        tier.setdefault(path[0], {})[path[1]] = value
    (tmp_path / "fidelity.json").write_text(
        json.dumps(fidelity, indent=2), encoding="utf-8"
    )
    return load_config(tmp_path)


def test_every_profile_member_travels_from_the_tier_to_the_kernel_object(tmp_path):
    """The nine members the old hand-written copy skipped reach the profile.

    ``fidelity.json`` leaves all of these ``null`` in the shipped tiers, so the
    skipped members and the copied ones happened to agree: 0.0 either way. Only a
    tier that actually states them tells the two paths apart, which is why this
    test writes one.
    """
    config = _config_with_mid_tier_values(tmp_path, FORMERLY_DROPPED_MEMBERS)
    profile, payload = build_fidelity_profile(config, "mid")

    for payload_key, (_path, value, attr) in FORMERLY_DROPPED_MEMBERS.items():
        assert payload[payload_key] == value, payload_key
        assert getattr(profile, attr) == value, payload_key


def test_the_report_payload_is_a_rendering_of_the_profile_that_ran():
    """Payload and profile are one document seen twice, for every tier."""
    config = load_config()
    for tier in FIDELITY_LEVELS:
        profile, payload = build_fidelity_profile(config, tier)
        assert json.loads(core.fidelity_profile_json_of(profile)) == payload
        # Seventeen members: level, twelve scalars, three thresholds, quality.
        assert len(payload) == 17, sorted(payload)


def test_the_two_fidelity_entry_points_cannot_disagree():
    """The JSON-text helper is a rendering of ``make_fidelity_profile``.

    Two entry points are fine as long as one of them cannot resolve the
    configuration on its own; if it could, the pair would eventually describe
    different profiles and nothing would say which one the kernels used.
    """
    text = (CONFIGS / "fidelity.json").read_text(encoding="utf-8")
    for tier in FIDELITY_LEVELS:
        profile = core.make_fidelity_profile(text, tier)
        assert core.fidelity_profile_json_of(profile) == core.make_fidelity_profile_json(
            text, tier
        )


def test_the_mid_tier_optical_degradation_reaches_the_kernel():
    """The one skipped member that was not numerically silent.

    ``fidelity.json`` enables optical degradation for ``mid`` and ``high``; the
    hand-written copy dropped the flag, so the report printed
    ``optical_degradation: true`` while the kernels ran with ``false``. The value
    is harmless today only because the matching intensity is ``null`` and
    therefore multiplies by exactly 1.0 -- a coincidence, not a contract.
    """
    config = load_config()
    expected = {"low": False, "mid": True, "high": True}
    for tier, flag in expected.items():
        profile, payload = build_fidelity_profile(config, tier)
        assert profile.optical_degradation is flag, tier
        assert payload["optical_degradation"] is flag, tier
        assert profile.calibration_error_enabled is flag, tier


def test_scenario_rejects_an_unknown_sensor_type():
    with pytest.raises(ConfigError) as excinfo:
        build_scenario(load_config(), "laser_triangulation")
    assert excinfo.value.code == "CONFIG_INVALID"
