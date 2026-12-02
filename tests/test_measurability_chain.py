# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified measurability chain and heat-map model (design §6.2-§6.5).

The chain is the only place a threshold is judged. These tests pin the
evaluation order, the 64-bit reason mask, the three-level classification, the
threshold evidence, and the determinism the GPU parity gate relies on.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import inspect_core as core

REASONS = core.MeasurabilityReason
CLASS = core.MeasurabilityClass


# ---------------------------------------------------------------------------
# Helpers: one capability, one planar workpiece, one scanner looking down
# ---------------------------------------------------------------------------
def _capability(**overrides) -> core.ScannerCapability:
    cap = core.ScannerCapability()
    cap.scanner_id = "test-scanner"
    cap.model_name = "unit-test"
    cap.sensor_type = "area_structured_light"
    cap.fov_shape = core.FovShape.RECTANGLE
    cap.fov_representation = core.FovRepresentation.ANGLES
    cap.fov_horizontal_deg = 60.0
    cap.fov_vertical_deg = 45.0
    cap.min_working_distance_mm = 300.0
    cap.max_working_distance_mm = 700.0
    cap.best_working_distance_mm = 490.0
    cap.min_scan_distance_mm = 300.0
    cap.dof_mm = core.RangeMm(350.0, 650.0)
    cap.best_incidence_deg = 10.0
    cap.max_incidence_deg = 45.0
    cap.resolution.point_spacing_mm = 0.1
    cap.calibration_status = core.CalibrationStatus.SIMULATION_IDEAL
    cap.status = core.CapabilityStatus.SIMULATION_ASSUMPTION
    for key, value in overrides.items():
        setattr(cap, key, value)
    return cap


def _pose(z=500.0, x=0.0, y=0.0, tilt_deg=0.0):
    """Scanner at (x, y, z) looking straight down (-Z), optionally tilted."""
    base = np.array([[1.0, 0.0, 0.0, 0.0],
                     [0.0, -1.0, 0.0, 0.0],
                     [0.0, 0.0, -1.0, 0.0],
                     [0.0, 0.0, 0.0, 1.0]])
    if tilt_deg:
        theta = math.radians(tilt_deg)
        rot = np.array([[math.cos(theta), 0.0, math.sin(theta), 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [-math.sin(theta), 0.0, math.cos(theta), 0.0],
                        [0.0, 0.0, 0.0, 1.0]])
        base = rot @ base
    base[0, 3] = x
    base[1, 3] = y
    base[2, 3] = z
    return base


def _plane_scene(size=2000.0):
    """A flat workpiece at z=0 facing +Z (two triangles), no obstacles."""
    scene = core.Scene()
    mesh = core.Mesh()
    mesh.id = "plate"
    half = size * 0.5
    # Mesh.vertices/normals are aligned vectors exposed by value: assign the
    # whole list (appending to the returned copy has no effect).
    mesh.vertices = [np.array(corner, dtype=float)
                     for corner in ((-half, -half, 0.0), (half, -half, 0.0),
                                    (half, half, 0.0), (-half, half, 0.0))]
    mesh.normals = [np.array((0.0, 0.0, 1.0)) for _ in range(4)]
    mesh.triangles = [[0, 1, 2], [0, 2, 3]]
    scene.workpiece = mesh
    return scene


def _empty_scene():
    return core.Scene()


def _policy(**overrides):
    policy = core.MeasurabilityPolicy()
    for key, value in overrides.items():
        setattr(policy, key, value)
    return policy


def _evaluate(point, normal=(0.0, 0.0, 1.0), *, cap=None, pose=None, scene=None,
              policy=None, ik=1, axis=1, collision=1):
    cap = cap or _capability()
    fov = core.make_effective_fov(cap)
    return core.evaluate_measurability(
        np.array(point, dtype=float), np.array(normal, dtype=float),
        core.Pose.from_isometry(pose if pose is not None else _pose()),
        cap, fov, scene, policy or _policy(),
        ik, axis, collision, "pose-1")


def _mask(verdict) -> int:
    return verdict.reason_mask


def _has(verdict, reason) -> bool:
    return (_mask(verdict) & core.measurability_reason_bit(reason)) != 0


# ---------------------------------------------------------------------------
# Reason mask contract (§6.4)
# ---------------------------------------------------------------------------
def test_reason_bits_are_the_frozen_values():
    expected = {
        REASONS.BEHIND_SENSOR: 1 << 0,
        REASONS.BELOW_MIN_SCAN_DISTANCE: 1 << 1,
        REASONS.OUT_OF_DOF: 1 << 2,
        REASONS.OUT_OF_FOV: 1 << 3,
        REASONS.INCIDENCE_EXCEEDED: 1 << 4,
        REASONS.PROJECTOR_OUT_OF_FOV: 1 << 5,
        REASONS.PROJECTOR_SHADOWED: 1 << 6,
        REASONS.OCCLUDED: 1 << 7,
        REASONS.IK_UNREACHABLE: 1 << 8,
        REASONS.AXIS_UNREACHABLE: 1 << 9,
        REASONS.COLLISION_DETECTED: 1 << 10,
        REASONS.LOW_MODULATION: 1 << 11,
        REASONS.LOW_CONTRAST: 1 << 12,
        REASONS.SATURATED: 1 << 13,
        REASONS.LOW_QUALITY: 1 << 14,
        REASONS.RESOLUTION_INSUFFICIENT: 1 << 15,
        REASONS.CONFIG_INCOMPLETE: 1 << 16,
        REASONS.PROOF_INCOMPLETE: 1 << 17,
        REASONS.CALIBRATION_UNVERIFIED: 1 << 18,
        REASONS.FOV_PROFILE_OUT_OF_RANGE: 1 << 19,
        REASONS.NO_SURFACE_HIT: 1 << 20,
        REASONS.BACKEND_PARITY_FAILED: 1 << 21,
        REASONS.INPUT_INVALID: 1 << 22,
    }
    for reason, bit in expected.items():
        assert core.measurability_reason_bit(reason) == bit, reason
    assert len(set(expected.values())) == len(expected)
    assert len(core.reason_names(0)) == 1 and core.reason_names(0) == ["ok"]


def test_primary_reason_follows_evaluation_order_not_bit_value():
    # OUT_OF_FOV (bit 3) and INPUT_INVALID (bit 22): order says input first.
    mask = (1 << 3) | (1 << 22)
    assert core.primary_reason_name(mask) == "input_invalid"
    assert core.reason_names(mask) == ["input_invalid", "out_of_fov"]
    # IK_UNREACHABLE (8) before COLLISION_DETECTED (10)
    assert core.primary_reason_name((1 << 10) | (1 << 8)) == "ik_unreachable"
    assert core.primary_reason_name(0) == "ok"


def test_classification_strings_round_trip():
    for value in (CLASS.BEST_MEASURABLE, CLASS.DEGRADED_MEASURABLE, CLASS.UNMEASURABLE):
        text = core.measurability_class_to_string(value)
        assert text in {"best_measurable", "degraded_measurable", "unmeasurable"}
        assert core.measurability_class_from_string(text) == value


# ---------------------------------------------------------------------------
# The chain, stage by stage (§6.2)
# ---------------------------------------------------------------------------
def test_centre_point_is_best_measurable_with_full_evidence():
    verdict = _evaluate((0.0, 0.0, 0.0), scene=_empty_scene())
    assert verdict.classification == CLASS.BEST_MEASURABLE
    assert _mask(verdict) == 0 and verdict.primary_reason == "ok"
    assert verdict.effective_score == pytest.approx(verdict.quality_score)
    assert verdict.quality_score > 0.9
    names = [item.name for item in verdict.evidence]
    assert {"wd_mm", "fov_margin_mm", "incidence_rad", "occlusion_ratio", "quality_score"} <= set(names)
    for item in verdict.evidence:
        assert item.source in {"scanner_capability", "quality_policy", "pose_verdict", "not_evaluated"}
        assert 0.0 <= item.confidence <= 1.0
    wd = [item for item in verdict.evidence if item.name == "wd_mm"]
    assert wd[0].actual == pytest.approx(500.0) and wd[0].unit == "mm"
    assert verdict.pose_id == "pose-1"


def test_point_behind_the_sensor_is_rejected_first():
    verdict = _evaluate((0.0, 0.0, 800.0))  # above the scanner at z=500
    assert _has(verdict, REASONS.BEHIND_SENSOR)
    assert verdict.classification == CLASS.UNMEASURABLE and verdict.effective_score == 0.0
    assert verdict.primary_reason == "behind_sensor"


def test_below_min_scan_distance_is_distinct_from_out_of_dof():
    cap = _capability(min_working_distance_mm=200.0, min_scan_distance_mm=450.0,
                      dof_mm=core.RangeMm(200.0, 650.0))
    verdict = _evaluate((0.0, 0.0, 0.0), cap=cap, scene=_empty_scene())  # depth 500 >= 450
    assert _mask(verdict) == 0
    near = _evaluate((0.0, 0.0, 200.0), cap=cap, scene=_empty_scene())  # depth 300 < 450
    assert _has(near, REASONS.BELOW_MIN_SCAN_DISTANCE)
    assert not _has(near, REASONS.OUT_OF_DOF)


def test_out_of_dof_and_out_of_fov_are_distinguished():
    far = _evaluate((0.0, 0.0, -160.0), scene=_empty_scene())  # depth 660 > dof.far 650
    assert _has(far, REASONS.OUT_OF_DOF)
    assert far.primary_reason == "out_of_dof"

    sideways = _evaluate((400.0, 0.0, 0.0), scene=_empty_scene())  # 400 mm lateral at depth 500
    assert _has(sideways, REASONS.OUT_OF_FOV)
    assert sideways.primary_reason == "out_of_fov"
    margin = [item for item in sideways.evidence if item.name == "fov_margin_mm"][0]
    assert margin.passed is False and margin.actual < 0


def test_profile_beyond_its_range_is_not_extrapolated():
    cap = _capability(
        fov_representation=core.FovRepresentation.PROFILE,
        fov_vs_working_distance=[
            core.FovProfileSample(400.0, core.FootprintMm(520.0, 390.0, 0.0)),
            core.FovProfileSample(600.0, core.FootprintMm(780.0, 585.0, 0.0)),
        ],
    )
    # profile spans 400..600 mm; depth 500 is inside, depth 350 is below it
    assert _has(_evaluate((0.0, 0.0, 150.0), cap=cap, scene=_empty_scene()),
                REASONS.FOV_PROFILE_OUT_OF_RANGE)
    inside = _evaluate((0.0, 0.0, 0.0), cap=cap, scene=_empty_scene())  # depth 500
    assert _mask(inside) == 0


def test_incidence_beyond_max_fails_and_beyond_best_degrades():
    # Tilt the plate normal by 60 deg about Y: incidence 60 > max 45.
    normal = (math.sin(math.radians(60.0)), 0.0, math.cos(math.radians(60.0)))
    steep = _evaluate((0.0, 0.0, 0.0), normal=normal, scene=_empty_scene())
    assert _has(steep, REASONS.INCIDENCE_EXCEEDED)

    # 20 deg: above best (10) but below max (45) -> measurable, degraded.
    normal = (math.sin(math.radians(20.0)), 0.0, math.cos(math.radians(20.0)))
    shallow = _evaluate((0.0, 0.0, 0.0), normal=normal, scene=_empty_scene())
    assert _mask(shallow) == 0
    assert shallow.classification == CLASS.DEGRADED_MEASURABLE
    inc = [item for item in shallow.evidence if item.name == "incidence_rad"][0]
    assert inc.unit == "rad" and inc.passed is True
    assert inc.actual == pytest.approx(math.radians(20.0), abs=1e-9)


def test_projector_out_of_fov_and_shadow_are_reported():
    cap = _capability(projector_baseline_mm=333.0)
    # Straight down the axis is inside the projector FOV.
    assert _mask(_evaluate((0.0, 0.0, 0.0), cap=cap, scene=_empty_scene())) == 0

    # A wall at mid depth between the camera and the point. The camera ray
    # from (0,0,500) to (0,0,0) is vertical, the projector ray starts at
    # (-333,0,500) and is inclined: a wall around x=-100 blocks only the latter.
    scene = _empty_scene()
    wall = core.Mesh()
    wall.id = "wall"
    wall.vertices = [np.array(corner, dtype=float)
                     for corner in ((-200.0, -400.0, 250.0), (-120.0, -400.0, 250.0),
                                    (-120.0, 400.0, 250.0), (-200.0, 400.0, 250.0))]
    wall.normals = [np.array((0.0, 0.0, 1.0)) for _ in range(4)]
    wall.triangles = [[0, 1, 2], [0, 2, 3]]
    scene.obstacles = [wall]

    shadowed = _evaluate((0.0, 0.0, 0.0), cap=cap, scene=scene)
    assert shadowed.occlusion_evaluated is True
    assert _has(shadowed, REASONS.PROJECTOR_SHADOWED)
    assert not _has(shadowed, REASONS.OCCLUDED)
    assert shadowed.occlusion_ratio == pytest.approx(0.5)

    # With a scanner-level tolerance, one blocked ray is accepted as degraded
    # evidence rather than silently using the policy default.
    tolerant = _evaluate(
        (0.0, 0.0, 0.0), cap=_capability(
            projector_baseline_mm=333.0,
            occlusion_policy=core.OcclusionPolicy.TOLERANCE,
            occlusion_tolerance=0.5,
        ), scene=scene)
    assert tolerant.measurable and tolerant.classification == CLASS.DEGRADED_MEASURABLE
    occ = [item for item in tolerant.evidence if item.name == "occlusion_ratio"][0]
    assert occ.limit == pytest.approx(0.5)

    # Putting the wall across the camera ray as well occludes both.
    wall.vertices = [np.array(corner, dtype=float)
                     for corner in ((-300.0, -400.0, 250.0), (300.0, -400.0, 250.0),
                                    (300.0, 400.0, 250.0), (-300.0, 400.0, 250.0))]
    scene.obstacles = [wall]
    blocked = _evaluate((0.0, 0.0, 0.0), cap=cap, scene=scene)
    assert _has(blocked, REASONS.OCCLUDED)
    assert blocked.occlusion_ratio == pytest.approx(1.0)


def test_occlusion_not_evaluated_is_proof_incomplete_not_clear():
    no_scene = _evaluate((0.0, 0.0, 0.0), scene=None)
    assert _has(no_scene, REASONS.PROOF_INCOMPLETE)
    assert no_scene.classification == CLASS.UNMEASURABLE
    assert no_scene.occlusion_evaluated is False

    zero_budget = _evaluate((0.0, 0.0, 0.0), scene=_plane_scene(), policy=_policy(max_triangle_tests=0))
    assert _has(zero_budget, REASONS.PROOF_INCOMPLETE)

    exhausted = _evaluate((0.0, 0.0, 0.0), scene=_plane_scene(), policy=_policy(max_triangle_tests=1))
    assert _has(exhausted, REASONS.PROOF_INCOMPLETE)
    assert exhausted.occlusion_evaluated is False

    # The flat plate does not occlude its own surface when the budget suffices.
    assert _mask(_evaluate((0.0, 0.0, 0.0), scene=_plane_scene(), policy=_policy())) == 0


def test_pose_flags_of_the_verdict_are_hard_constraints():
    assert _has(_evaluate((0.0, 0.0, 0.0), scene=_empty_scene(), ik=0), REASONS.IK_UNREACHABLE)
    assert _has(_evaluate((0.0, 0.0, 0.0), scene=_empty_scene(), axis=0), REASONS.AXIS_UNREACHABLE)
    assert _has(_evaluate((0.0, 0.0, 0.0), scene=_empty_scene(), collision=0), REASONS.COLLISION_DETECTED)
    unknown = _evaluate((0.0, 0.0, 0.0), scene=_empty_scene(), ik=-1)
    assert _has(unknown, REASONS.PROOF_INCOMPLETE)
    assert unknown.classification == CLASS.UNMEASURABLE
    item = [entry for entry in unknown.evidence if entry.name == "ik_reachable"][0]
    assert item.source == "pose_verdict"
    assert item.confidence == 0.0  # not evaluated
    # a proven flag keeps full confidence
    proven = _evaluate((0.0, 0.0, 0.0), scene=_empty_scene(), ik=1)
    assert [entry for entry in proven.evidence if entry.name == "ik_reachable"][0].confidence == 1.0


def test_missing_judging_quantity_is_config_incomplete_not_a_guess():
    cap = _capability(dof_mm=core.RangeMm(0.0, 0.0))
    verdict = _evaluate((0.0, 0.0, 0.0), cap=cap, scene=_empty_scene())
    assert _has(verdict, REASONS.CONFIG_INCOMPLETE)
    assert verdict.classification == CLASS.UNMEASURABLE


def test_quality_below_minimum_is_low_quality():
    # Far from the best working distance: reward is low but the point is still
    # measurable; force the minimum above what it can reach.
    policy = _policy(quality_min_threshold=0.99, quality_best_threshold=0.995,
                     wd_best_window_mm=5.0, weight_occlusion=0.0)
    verdict = _evaluate((0.0, 0.0, 0.0), scene=_empty_scene(), policy=policy,
                        pose=_pose(z=650.0))
    assert _has(verdict, REASONS.LOW_QUALITY)
    assert verdict.classification == CLASS.UNMEASURABLE
    quality = [item for item in verdict.evidence if item.name == "quality_score"]
    assert len(quality) == 2 and quality[0].passed is False


def test_input_validity_is_checked_before_everything():
    verdict = _evaluate((float("nan"), 0.0, 0.0), scene=_empty_scene())
    assert _has(verdict, REASONS.INPUT_INVALID)
    assert verdict.primary_reason == "input_invalid"
    zero_normal = _evaluate((0.0, 0.0, 0.0), normal=(0.0, 0.0, 0.0), scene=_empty_scene())
    assert _has(zero_normal, REASONS.INPUT_INVALID)


# ---------------------------------------------------------------------------
# Policy and batches
# ---------------------------------------------------------------------------
def test_policy_rejects_out_of_range_values_instead_of_clamping():
    with pytest.raises(core.InspectRuntimeError):
        core.MeasurabilityPolicy.from_json(json.dumps({"quality_best_threshold": 1.5}))
    with pytest.raises(core.InspectRuntimeError):
        core.MeasurabilityPolicy.from_json(json.dumps({"quality_min_threshold": 0.9,
                                                       "quality_best_threshold": 0.5}))
    with pytest.raises(core.InspectRuntimeError):
        core.MeasurabilityPolicy.from_json(json.dumps({"weight_distance": 0.0, "weight_incidence": 0.0,
                                                        "weight_occlusion": 0.0, "weight_resolution": 0.0}))
    policy = core.MeasurabilityPolicy.from_json(json.dumps({"occlusion_tolerance": 0.2, "project_shadow": False}))
    assert policy.occlusion_tolerance == 0.2 and policy.project_shadow is False
    assert json.loads(policy.to_json())["max_triangle_tests"] == 200000


def test_batch_picks_best_pose_and_keeps_union_of_reasons():
    samples = core.SampleBatch()
    samples.ids = ["s0:best", "s1:degraded", "s2:hidden"]
    samples.positions_world_mm = [np.array((0.0, 0.0, 0.0)), np.array((0.0, 0.0, 0.0)), np.array((900.0, 0.0, 0.0))]
    samples.normals_world = [np.array((0.0, 0.0, 1.0))] * 3
    samples.weights = [1.0, 1.0, 1.0]
    samples.validate()

    poses = core.PoseBatch()
    poses.ids = ["pose-a", "pose-b"]
    poses.scanner_to_base = [_pose(z=490.0), _pose(z=650.0)]
    poses.ik_reachable = [1, 1]
    poses.axis_reachable = [1, 1]
    poses.collision_free = [1, 1]
    poses.validate()

    result = core.evaluate_measurability_batch(samples, poses, _capability(), _empty_scene(), _policy())
    assert [verdict.sample_id for verdict in result.verdicts] == ["s0:best", "s1:degraded", "s2:hidden"]
    assert result.verdicts[0].classification == CLASS.BEST_MEASURABLE
    assert result.verdicts[0].pose_id == "pose-a"  # closer to the best WD
    assert result.verdicts[1].pose_id == "pose-a"
    assert len(result.all_pose_verdicts) == 3
    assert [verdict.pose_id for verdict in result.all_pose_verdicts[0]] == ["pose-a", "pose-b"]
    assert sum(verdict.measurable for verdict in result.all_pose_verdicts[0]) == 2
    aggregate = core.HeatmapDataset.from_batch(samples, result)
    assert list(aggregate.coverage_count) == [2, 2, 0]
    assert aggregate.selected_pose_ids[0] == ["pose-a", "pose-b"]
    hidden = result.verdicts[2]
    assert hidden.classification == CLASS.UNMEASURABLE
    assert hidden.pose_id == ""
    assert _has(hidden, REASONS.OUT_OF_FOV)
    counts = json.loads(result.classification_counts)
    assert counts == {"best_measurable": 2, "degraded_measurable": 0, "unmeasurable": 1}
    assert json.loads(result.reason_counts)["out_of_fov"] == 1

    # With the near/best pose proven unreachable, the same points fall back to
    # the far pose and are correctly downgraded instead of being dropped.
    poses.ik_reachable = [0, 1]
    fallback = core.evaluate_measurability_batch(samples, poses, _capability(), _empty_scene(), _policy())
    assert fallback.verdicts[0].pose_id == "pose-b"
    assert fallback.verdicts[0].classification == CLASS.DEGRADED_MEASURABLE
    assert json.loads(fallback.classification_counts)["degraded_measurable"] == 2
    assert result.backend_name == "cpu-ref-v1"
    assert json.loads(result.dispatch_json)["requested_backend"] == "cpu"


def test_batch_validation_rejects_malformed_input():
    samples = core.SampleBatch()
    samples.ids = ["a"]
    samples.positions_world_mm = [np.array((0.0, 0.0, 0.0))]
    samples.normals_world = []
    samples.weights = [1.0]
    with pytest.raises(core.InspectRuntimeError) as exc:
        samples.validate()
    assert exc.value.args[0]["code"] == "TARGET_INVALID"

    good = core.SampleBatch()
    good.ids = ["a"]
    good.positions_world_mm = [np.array((0.0, 0.0, 0.0))]
    good.normals_world = [np.array((0.0, 0.0, 1.0))]
    good.weights = [0.0]
    with pytest.raises(core.InspectRuntimeError):
        good.validate()  # total weight must be positive

    poses = core.PoseBatch()
    poses.ids = ["p"]
    poses.scanner_to_base = [_pose()]
    poses.ik_reachable = [2]  # invalid flag
    poses.axis_reachable = [1]
    poses.collision_free = [1]
    with pytest.raises(core.InspectRuntimeError):
        poses.validate()

    empty = core.PoseBatch()
    with pytest.raises(core.InspectRuntimeError):
        core.evaluate_measurability_batch(good, empty, _capability(), _empty_scene(), _policy())


# ---------------------------------------------------------------------------
# Heat map (§6.5)
# ---------------------------------------------------------------------------
def _batch():
    samples = core.SampleBatch()
    samples.ids = ["face-A:p000001", "face-A:p000002"]
    samples.positions_world_mm = [np.array((0.0, 0.0, 0.0)), np.array((700.0, 0.0, 0.0))]
    samples.normals_world = [np.array((0.0, 0.0, 1.0))] * 2
    samples.weights = [1.0, 1.0]
    poses = core.PoseBatch()
    poses.ids = ["pose-03"]
    poses.scanner_to_base = [_pose()]
    poses.ik_reachable = [1]
    poses.axis_reachable = [1]
    poses.collision_free = [1]
    return samples, poses


def test_heatmap_is_index_parallel_and_serialises_the_contract():
    samples, poses = _batch()
    result = core.evaluate_measurability_batch(samples, poses, _capability(), _empty_scene(), _policy())
    dataset = core.HeatmapDataset.from_batch(samples, result)
    dataset.plan_version = "plan-000042"
    dataset.target_spec_digest = "sha256:" + "1" * 64
    dataset.sampling_source = "cad_face"
    dataset.validate()
    assert dataset.size == 2
    payload = json.loads(dataset.to_json())
    assert payload["schema_version"] == "1.0"
    assert payload["coordinate_frame"] == "base" and payload["unit"] == "mm"
    assert payload["sample_ids"] == ["face-A:p000001", "face-A:p000002"]
    assert payload["classification"] == ["best_measurable", "unmeasurable"]
    assert payload["reason_mask_u64"][0] == 0
    assert payload["coverage_count"] == [1, 0]
    assert payload["selected_pose_ids"][0] == ["pose-03"] and payload["selected_pose_ids"][1] == []
    assert payload["backend"]["effective"] == "cpu-ref-v1"
    assert payload["heatmap_digest"] == dataset.digest()


def test_heatmap_digest_ignores_plan_version_but_follows_data():
    samples, poses = _batch()
    result = core.evaluate_measurability_batch(samples, poses, _capability(), _empty_scene(), _policy())
    first = core.HeatmapDataset.from_batch(samples, result)
    first.plan_version = "plan-000001"
    second = core.HeatmapDataset.from_batch(samples, result)
    second.plan_version = "plan-000002"
    assert first.digest() == second.digest()
    # A different verdict changes the digest.
    other = core.evaluate_measurability_batch(samples, poses, _capability(), _empty_scene(),
                                               _policy(quality_best_threshold=0.99))
    third = core.HeatmapDataset.from_batch(samples, other)
    assert third.digest() != first.digest()
    assert third.same_verdicts_as(first) is False


def test_heatmap_validate_rejects_non_parallel_arrays():
    samples, poses = _batch()
    result = core.evaluate_measurability_batch(samples, poses, _capability(), _empty_scene(), _policy())
    core.HeatmapDataset.from_batch(samples, result).validate()
    # one verdict short of the sample count: the arrays could not be zipped
    single = core.SampleBatch()
    single.ids = samples.ids[:1]
    single.positions_world_mm = samples.positions_world_mm[:1]
    single.normals_world = samples.normals_world[:1]
    single.weights = samples.weights[:1]
    with pytest.raises(core.InspectRuntimeError) as exc:
        core.HeatmapDataset.from_batch(single, result)
    assert exc.value.args[0]["code"] == "TARGET_INVALID"


# ---------------------------------------------------------------------------
# Determinism and parity with the legacy sensor predicate
# ---------------------------------------------------------------------------
def test_evaluation_is_deterministic_byte_for_byte():
    samples, poses = _batch()
    payloads = []
    for _ in range(5):
        result = core.evaluate_measurability_batch(samples, poses, _capability(), _plane_scene(), _policy())
        payloads.append(json.dumps([verdict.to_json() for verdict in result.verdicts], sort_keys=False))
    assert len(set(payloads)) == 1
    dataset = core.HeatmapDataset.from_batch(samples, result)
    assert dataset.digest() == core.HeatmapDataset.from_batch(samples, result).digest()


def test_chain_agrees_with_the_legacy_sensor_predicate_on_geometry():
    """The chain must not contradict SensorModel.isMeasurable for the geometry
    it also judges (FOV, DOF, incidence). Occlusion is disabled by using an
    empty scene, which the legacy predicate does not model either."""
    params = core.AreaSensorParams()
    params.fov_width_deg = 60.0
    params.fov_height_deg = 45.0
    params.dof_min_mm = 350.0
    params.dof_max_mm = 650.0
    params.working_distance_mm = 490.0
    params.max_incidence_deg = 45.0
    params.frame_width_mm = 2.0 * 490.0 * math.tan(math.radians(30.0))
    params.frame_height_mm = 2.0 * 490.0 * math.tan(math.radians(22.5))
    sensor = core.AreaStructuredLightSensor(params)
    pose = core.Pose.from_isometry(_pose())
    profile = core.FidelityProfile()
    cap = _capability()
    fov = core.make_effective_fov(cap)
    policy = _policy()

    checked = 0
    for x, y in ((0.0, 0.0), (100.0, 60.0), (-150.0, -80.0), (320.0, 0.0), (0.0, 260.0)):
        point = np.array((x, y, 0.0))
        normal = np.array((0.0, 0.0, 1.0))
        legacy = sensor.is_measurable(point, normal, pose, profile)
        verdict = core.evaluate_measurability(point, normal, pose, cap, fov, _empty_scene(),
                                              policy, 1, 1, 1, "pose-1")
        assert verdict.measurable == legacy.measurable, (x, y, legacy.reason, verdict.primary_reason)
        checked += 1
    assert checked == 5
