# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T03 evaluation-kernel tests: sensors, coverage, Tracker visibility, FK/IK.

Run from the repository root:
    python -m pytest tests/test_t03_core.py -v
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import inspect_core as core

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"

ROBOT = (CONFIGS / "robot.json").read_text(encoding="utf-8")
SENSORS = (CONFIGS / "sensors.json").read_text(encoding="utf-8")
CELL = (CONFIGS / "cell.json").read_text(encoding="utf-8")
FIDELITY = (CONFIGS / "fidelity.json").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def looking_down(z_mm: float, x_mm: float = 0.0, y_mm: float = 0.0) -> core.Pose:
    """Sensor pose whose optical +Z axis points toward world -Z."""
    matrix = np.eye(4)
    matrix[1, 1] = -1.0
    matrix[2, 2] = -1.0
    matrix[0, 3] = x_mm
    matrix[1, 3] = y_mm
    matrix[2, 3] = z_mm
    return core.pose_from_matrix(matrix)


def plane_target(z_mm: float, half_x: float = 120.0, half_y: float = 60.0,
                 cols: int = 5, rows: int = 5, far_point: bool = False):
    """Builds a DetectionTarget on a flat plane with stable point ids."""
    positions, normals, weights, ids = [], [], [], []
    for row in range(rows):
        for col in range(cols):
            x = -half_x + 2.0 * half_x * col / (cols - 1)
            y = -half_y + 2.0 * half_y * row / (rows - 1)
            positions.append([x, y, z_mm])
            normals.append([0.0, 0.0, 1.0])
            weights.append(1.0)
            ids.append(f"p_{row}_{col}")
    if far_point:
        positions.append([400.0, 0.0, z_mm])
        normals.append([0.0, 0.0, 1.0])
        weights.append(1.0)
        ids.append("far_point")

    samples = core.SamplePointSet()
    samples.positions = positions
    samples.normals = normals
    samples.weights = weights
    samples.ids = ids

    tolerance = core.Tolerance()
    tolerance.position_tol_mm = 0.05
    tolerance.angular_tol_rad = 0.35
    tolerance.coverage_threshold = 1.0

    target = core.DetectionTarget()
    target.id = "target_plane"
    target.kind = core.TargetKind.CAD_FACE
    target.samples = samples
    target.tolerance = tolerance
    return target


def profile_from_text(text: str, level: str = "mid") -> core.FidelityProfile:
    """Fidelity profile built from an arbitrary fidelity.json text.

    Values come from the kernel's own resolver (make_fidelity_profile_json), so
    the JSON text stays the single source of truth and no threshold is
    duplicated here.
    """
    payload = json.loads(core.make_fidelity_profile_json(text, level))
    profile = core.FidelityProfile()
    profile.level = {
        "low": core.FidelityLevel.LOW,
        "mid": core.FidelityLevel.MID,
        "high": core.FidelityLevel.HIGH,
    }[level]
    profile.occlusion_enabled = payload["occlusion_enabled"]
    profile.occlusion_ray_cast = payload["occlusion_ray_cast"]
    profile.tracker_n_min = payload["tracker_n_min"]
    profile.noncoplanarity_threshold = payload["noncoplanarity_threshold"]
    profile.coverage_tolerance = payload["coverage_tolerance"]
    quality = core.VisibilityQuality()
    quality.fim_enabled = payload["visibility_quality"]["fim_enabled"]
    quality.log_det_fim_min = payload["visibility_quality"]["log_det_fim_min"]
    quality.min_rank = payload["visibility_quality"]["min_rank"]
    quality.gdop_max = payload["visibility_quality"]["gdop_max"]
    quality.probabilistic_visibility_min = payload["visibility_quality"][
        "probabilistic_visibility_min"]
    profile.visibility = quality
    return profile


def fidelity_profile(level: str = "mid") -> core.FidelityProfile:
    """Fidelity profile with config-driven visibility thresholds."""
    return profile_from_text(FIDELITY, level)


def sphere_markers(count: int = 8, radius: float = 60.0) -> core.MarkerSet:
    """Deterministic Fibonacci-sphere ball-cage layout (cage-local frame)."""
    markers = core.MarkerSet()
    positions, ids = [], []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for index in range(count):
        y = 1.0 - 2.0 * index / max(1, count - 1)
        ring = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * index
        positions.append([radius * ring * math.cos(theta), radius * y,
                          radius * ring * math.sin(theta)])
        ids.append(f"sim_marker:{index:04d}")
    markers.positions = positions
    markers.ids = ids
    markers.diameter_mm = 8.0
    return markers


def planar_markers(count: int = 8, radius: float = 60.0) -> core.MarkerSet:
    """All markers share z = 0 -> covariance rank 2 (fails non-coplanar)."""
    markers = core.MarkerSet()
    positions, ids = [], []
    for index in range(count):
        theta = 2.0 * math.pi * index / count
        positions.append([radius * math.cos(theta), radius * math.sin(theta), 0.0])
        ids.append(f"planar_marker:{index:04d}")
    markers.positions = positions
    markers.ids = ids
    markers.diameter_mm = 8.0
    return markers


def occlusion_wall() -> core.Mesh:
    """A vertical wall between the left camera and the ball cage.

    The wall spans x = 120 mm and z in [0, 1400] mm so every ray from the left
    camera (x = +250 mm) to the cage near z ~ 490 mm crosses it, while the right
    camera (x = -250 mm) never does. Result: each marker is seen by one camera
    only, so the fixed-stereo N_min gate rejects the pose as occluded.
    """
    mesh = core.Mesh()
    mesh.id = "occluder_wall"
    mesh.vertices = [
        [120.0, -400.0, 0.0],
        [120.0, 400.0, 0.0],
        [120.0, 400.0, 1400.0],
        [120.0, -400.0, 1400.0],
    ]
    mesh.normals = [[1.0, 0.0, 0.0]] * 4
    mesh.triangles = [[0, 1, 2], [0, 2, 3]]
    return mesh


def scene_with(markers: core.MarkerSet, occluder: bool = False) -> core.Scene:
    scene = core.Scene()
    scene.ball_cage_markers = markers
    if occluder:
        scene.obstacles = [occlusion_wall()]
    return scene


# ---------------------------------------------------------------------------
# 1. Build surface / stage gate
# ---------------------------------------------------------------------------
def test_t03_surface_present_without_t04_t05_business_logic():
    assert "T03 kernel" in core.t03_info()
    # T04-2a 已合法交付 Planner 与 Trajectory，故从本闸门移出；
    # 闸门只表达"尚未交付的能力不得提前存在"，当前未交付的只剩 T05 的 Visualizer。
    for forbidden in ("Visualizer",):
        assert not hasattr(core, forbidden), f"{forbidden} belongs to T04/T05"


# ---------------------------------------------------------------------------
# 2. Two sensor golden cases (coverage + uncovered point ids)
# ---------------------------------------------------------------------------
def test_area_sensor_golden_case_reports_coverage_and_uncovered_ids():
    target = plane_target(z_mm=0.0, far_point=True)  # 26 points
    sensor = core.make_area_sensor(SENSORS)
    assert sensor.type() == core.SensorType.AREA_STRUCTURED_LIGHT

    evaluator = core.AreaCoverageEvaluator()
    evaluator.use_backend("cpu")
    report = evaluator.evaluate(
        [target], [looking_down(490.0), looking_down(2000.0)], sensor,
        core.Scene(), fidelity_profile())

    # 25 near points are inside 340x190 mm @ 490 mm; the far point is not.
    assert report.global_coverage == pytest.approx(25.0 / 26.0, abs=1e-9)
    assert report.uncovered_point_ids == ["far_point"]
    assert report.selected_pose_indices == [0]  # pose at 2000 mm is useless
    assert report.backend_name == "cpu"
    assert report.diagnostic == "ok"


def test_multiline_sensor_golden_case_covers_plane_via_sweep_union():
    target = plane_target(z_mm=0.0, far_point=True)
    sensor = core.make_multiline_sensor(SENSORS)
    assert sensor.type() == core.SensorType.MULTI_LINE_STRUCTURED_LIGHT

    evaluator = core.MultiLineCoverageEvaluator()
    evaluator.use_backend("cpu")
    report = evaluator.evaluate(
        [target], [looking_down(610.0)], sensor, core.Scene(),
        fidelity_profile())

    assert report.global_coverage == pytest.approx(25.0 / 26.0, abs=1e-9)
    assert report.uncovered_point_ids == ["far_point"]
    # The union over all configured sweep phases is what achieves coverage.
    assert report.sweep_phases_used == [8]


def test_area_sensor_predicate_rejects_out_of_dof_and_incidence():
    sensor = core.make_area_sensor(SENSORS)
    fp = fidelity_profile()
    pose = looking_down(490.0)

    # depth 100 mm < dof_min 350 mm
    verdict = sensor.is_measurable([0.0, 0.0, 390.0], [0.0, 0.0, 1.0], pose, fp)
    assert verdict.measurable is False
    assert verdict.reason == "out_of_dof"

    # oblique surface normal -> incidence beyond the configured limit
    normal = np.array([math.sin(math.radians(80.0)), 0.0,
                       math.cos(math.radians(80.0))])
    verdict = sensor.is_measurable([0.0, 0.0, 100.0], normal, pose, fp)
    assert verdict.measurable is False
    assert verdict.reason in {"incidence", "out_of_fov"}


def test_sensor_footprint_is_deterministic_and_fidelity_aware():
    sensor = core.make_area_sensor(SENSORS)
    base = sensor.sample_footprint(looking_down(490.0), core.FidelityProfile())
    again = sensor.sample_footprint(looking_down(490.0), core.FidelityProfile())
    assert np.allclose(np.array(base.points), np.array(again.points))
    assert len(base.points) == 21 * 12
    assert base.phase == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 3. Visibility hard pruning happens BEFORE coverage evaluation
# ---------------------------------------------------------------------------
def test_occluded_pose_is_pruned_before_coverage_with_reason():
    pose = looking_down(490.0)
    fp = fidelity_profile()
    # P0-a2: keep the plane near the optical axis so the projector-side
    # incidence criterion does not become a second, unrelated rejection source
    # in this Tracker-visibility test. This fixture tests VISIBILITY pruning,
    # not projector geometry.
    target = plane_target(z_mm=100.0, half_x=40.0, half_y=40.0)
    sensor = core.make_area_sensor(SENSORS)
    # This test isolates Tracker visibility pruning, not radiometric depth
    # response: pin the imaging mode so a future optical backfill cannot turn
    # it into a second, unrelated rejection source.
    proxy = core.ImagingParams()
    proxy.mode = core.ImagingMode.GEOMETRIC_PROXY
    sensor.set_imaging(proxy)
    evaluator = core.AreaCoverageEvaluator()

    clean_scene = scene_with(sphere_markers())
    checker = core.make_tracker_visibility_checker(CELL, FIDELITY, "mid")
    assert checker.is_pose_visible(pose, clean_scene, fp).ok is True

    # With the wall the left camera is blocked -> count 0 -> vis_occluded.
    occluded_scene = scene_with(sphere_markers(), occluder=True)
    result = checker.is_pose_visible(pose, occluded_scene, fp)
    assert result.ok is False
    assert result.fail_reason == "vis_occluded"

    detailed = checker.filter_candidates_detailed(
        [pose], occluded_scene, fp)
    assert detailed.visible == []
    assert detailed.rejected_reasons == ["vis_occluded"]
    assert json.loads(detailed.to_json())["reason_counts"]["vis_occluded"] == 1

    # The occluded pose WOULD cover the target completely ...
    direct = evaluator.evaluate([target], [pose], sensor, clean_scene, fp)
    assert direct.global_coverage == pytest.approx(1.0)

    # ... but because filterCandidates removes it first, the coverage numerator
    # (which counts only poses fed to evaluate) is zero.
    visible = checker.filter_candidates([pose], occluded_scene, fp)
    filtered = evaluator.evaluate([target], visible, sensor, occluded_scene, fp)
    assert visible == []
    assert filtered.global_coverage == 0.0
    assert len(filtered.uncovered_point_ids) == target.samples.size()


def test_n_min_count_gate_has_pass_and_fail_cases():
    pose = looking_down(490.0)
    scene = scene_with(sphere_markers())
    checker = core.make_tracker_visibility_checker(CELL, FIDELITY, "mid")

    passing = fidelity_profile()
    passing.tracker_n_min = 4
    assert checker.is_pose_visible(pose, scene, passing).ok is True

    failing = fidelity_profile()
    failing.tracker_n_min = 20  # only 8 markers exist
    verdict = checker.is_pose_visible(pose, scene, failing)
    assert verdict.ok is False
    assert verdict.fail_reason == "vis_count"


def test_non_coplanar_gate_has_pass_and_fail_cases():
    pose = looking_down(490.0)
    checker = core.make_tracker_visibility_checker(CELL, FIDELITY, "mid")
    fp = fidelity_profile()

    sphere = checker.is_pose_visible(pose, scene_with(sphere_markers()), fp)
    assert sphere.ok is True
    assert sphere.non_coplanar is True
    assert sphere.min_eigenvalue_mm > fp.noncoplanarity_threshold

    planar = checker.is_pose_visible(pose, scene_with(planar_markers()), fp)
    assert planar.ok is False
    assert planar.fail_reason == "vis_coplanar"


# ---------------------------------------------------------------------------
# 4. FIM / GDOP configuration-quality gate (core innovation)
# ---------------------------------------------------------------------------
def test_fim_gate_pass_fail_and_disabled_low_tier():
    pose = looking_down(490.0)
    scene = scene_with(sphere_markers())
    checker = core.make_tracker_visibility_checker(CELL, FIDELITY, "mid")

    baseline = checker.is_pose_visible(pose, scene, fidelity_profile())
    assert baseline.ok is True
    assert baseline.fim_rank == 3
    assert baseline.log_det_fim > 0.0
    assert baseline.gdop == pytest.approx(baseline.gdop)  # finite

    strict = fidelity_profile()
    strict.visibility.log_det_fim_min = baseline.log_det_fim + 1.0
    rejected = checker.is_pose_visible(pose, scene, strict)
    assert rejected.ok is False
    assert rejected.fail_reason == "vis_fim"

    # Low tier may disable the FIM gate entirely; the pose then passes.
    disabled = fidelity_profile("low")
    disabled.visibility.fim_enabled = False
    disabled.visibility.log_det_fim_min = 1e9
    assert checker.is_pose_visible(pose, scene, disabled).ok is True


@pytest.mark.parametrize("disabled_value", [-1.0, 0.0])
def test_non_positive_fim_thresholds_are_disabled_consistently(disabled_value):
    pose = looking_down(490.0)
    scene = scene_with(sphere_markers())
    checker = core.make_tracker_visibility_checker(CELL, FIDELITY, "mid")
    profile = fidelity_profile()
    profile.visibility.log_det_fim_min = disabled_value
    profile.visibility.gdop_max = disabled_value

    verdict = checker.is_pose_visible(pose, scene, profile)

    assert verdict.ok is True
    assert (
        "quality_gate_disabled:log_det_fim_min"
        in verdict.effective_thresholds.warnings
    )
    assert "quality_gate_disabled:gdop_max" in verdict.effective_thresholds.warnings


def test_probabilistic_visibility_rejects_high_dropout_markers():
    pose = looking_down(490.0)
    scene = scene_with(sphere_markers())
    checker = core.make_tracker_visibility_checker(CELL, FIDELITY, "high")
    fp = fidelity_profile("high")
    fp.visibility.probabilistic_visibility_min = 0.5
    checker.set_marker_dropout_probability(0.95)
    verdict = checker.is_pose_visible(pose, scene, fp)
    assert verdict.ok is False
    assert verdict.fail_reason == "vis_probability"


# ---------------------------------------------------------------------------
# 5. ComputeBackend dispatch for both evaluators and the visibility checker
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["area", "multiline"])
def test_coverage_kernels_are_dispatched_through_backend(kind):
    if kind == "area":
        sensor = core.make_area_sensor(SENSORS)
        evaluator = core.AreaCoverageEvaluator()
        pose = looking_down(490.0)
    else:
        sensor = core.make_multiline_sensor(SENSORS)
        evaluator = core.MultiLineCoverageEvaluator()
        pose = looking_down(610.0)

    evaluator.use_backend("cpu")
    report = evaluator.evaluate([plane_target(z_mm=0.0)], [pose], sensor,
                                core.Scene(), fidelity_profile())
    dispatch = json.loads(report.dispatch_log_json)
    assert dispatch["coverage_sample"] > 0
    assert dispatch["visibility_raycast"] > 0
    assert report.backend_name == "cpu"
    assert json.loads(evaluator.dispatch_log_json()) == dispatch


def test_visibility_checker_dispatches_raycasts_through_backend():
    checker = core.make_tracker_visibility_checker(CELL, FIDELITY, "mid")
    verdict = checker.is_pose_visible(looking_down(490.0),
                                      scene_with(sphere_markers()),
                                      fidelity_profile())
    assert verdict.ok is True
    assert verdict.backend_name == "cpu"
    assert json.loads(checker.dispatch_log_json())["visibility_raycast"] > 0


# ---------------------------------------------------------------------------
# 6. FK -> IK -> FK round trip (>= 3 poses, error < tolerance)
# ---------------------------------------------------------------------------
def test_fk_ik_round_trip_error_below_tolerance():
    chain = core.KinematicChain.from_simulation_config(ROBOT)
    assert chain.dof() == 6
    assert chain.external_axis_count() == 0

    seeds = [
        [0.10, -0.20, 0.30, 0.40, -0.50, 0.60],
        [0.50, 0.60, -0.70, 0.20, 0.30, -0.40],
        [-0.30, 0.40, 0.50, -0.60, 0.20, 0.70],
        [0.00, 0.25, -0.35, 0.15, 0.45, -0.10],
    ]
    for seed in seeds:
        q = np.array(seed)
        assert chain.within_limits(q) is True
        goal = chain.forward_kinematics(q)
        solution = chain.inverse_kinematics(goal, q + 0.01)
        assert solution is not None
        achieved = chain.forward_kinematics(solution)
        error_mm = np.linalg.norm(np.array(goal.position) -
                                  np.array(achieved.position))
        assert error_mm < 1e-3


def test_urdf_chain_can_be_built_from_parsed_joint_data():
    pytest.importorskip("sim.scene_builder")
    from sim.scene_builder import SceneBuilder

    xml = '<?xml version="1.0"?><robot name="six_axis">'
    xml += '<link name="base"/>'
    previous = "base"
    for index in range(6):
        child = f"link{index}"
        xml += f'<link name="{child}"/>'
        xml += (f'<joint name="j{index}" type="revolute">'
                f'<parent link="{previous}"/><child link="{child}"/>'
                f'<axis xyz="0 0 1"/>'
                f'<origin xyz="0 0 {100 if index == 0 else 50}" rpy="0 0 0"/>'
                f'<limit lower="-3.14" upper="3.14" effort="10" velocity="1"/>'
                f'</joint>')
        previous = child
    xml += "</robot>"

    parsed = SceneBuilder().load_urdf(xml)
    chain = core.KinematicChain.from_parsed_urdf_json(json.dumps(parsed))
    assert chain.dof() == 6
    pose = chain.forward_kinematics(np.zeros(6))
    assert np.all(np.isfinite(np.array(pose.position)))


def test_joint_limit_violation_is_rejected():
    chain = core.KinematicChain.from_simulation_config(ROBOT)
    assert chain.within_limits(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])) is True
    assert chain.within_limits(np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0])) is False


# ---------------------------------------------------------------------------
# 7. Fidelity tier values must override the simulation fallback
# ---------------------------------------------------------------------------
def fidelity_variant(tier_level: str | None = None,
                     tier_key: str | None = None,
                     tier_value=None,
                     sim_key: str | None = None,
                     sim_value=None) -> str:
    """Returns fidelity.json text with one tier and/or one sim field mutated."""
    config = json.loads(FIDELITY)
    if tier_level is not None and tier_key is not None:
        config["levels"][tier_level][tier_key] = tier_value
    if sim_key is not None:
        config["simulation_assumptions"][sim_key] = sim_value
    return json.dumps(config, ensure_ascii=False)


def resolved(text: str, level: str) -> dict:
    return json.loads(core.make_fidelity_profile_json(text, level))


def test_tier_tracker_n_min_overrides_simulation_fallback():
    # Explicit tier value wins over a different simulation fallback.
    assert resolved(fidelity_variant("mid", "tracker_n_min", 6,
                                     "tracker_n_min", 4), "mid")[
        "tracker_n_min"] == 6
    # And it wins even when the simulation fallback is larger.
    assert resolved(fidelity_variant("mid", "tracker_n_min", 6,
                                     "tracker_n_min", 99), "mid")[
        "tracker_n_min"] == 6


def test_null_tier_tracker_n_min_is_backfilled_from_simulation():
    assert resolved(fidelity_variant("mid", "tracker_n_min", None,
                                     "tracker_n_min", 4), "mid")[
        "tracker_n_min"] == 4


def test_tiers_do_not_leak_into_each_other():
    text = fidelity_variant("high", "tracker_n_min", 7, "tracker_n_min", 4)
    assert resolved(text, "high")["tracker_n_min"] == 7
    # mid is still null in the same document -> simulation fallback applies.
    assert resolved(text, "mid")["tracker_n_min"] == 4
    assert resolved(text, "low")["tracker_n_min"] == 4


def test_all_tiers_noncoplanarity_threshold_override_fallback():
    for tier in ("low", "mid", "high"):
        text = fidelity_variant(tier, "noncoplanarity_threshold", 5.0,
                                "noncoplanarity_threshold_mm", 1.0)
        assert resolved(text, tier)["noncoplanarity_threshold"] == pytest.approx(5.0)
    # null tier still backfilled from simulation_assumptions.
    text = fidelity_variant("mid", "noncoplanarity_threshold", None,
                            "noncoplanarity_threshold_mm", 2.5)
    assert resolved(text, "mid")["noncoplanarity_threshold"] == pytest.approx(2.5)


def test_empty_tier_field_is_really_null_and_uses_simulation_value():
    payload = resolved(FIDELITY, "mid")
    assert payload["tracker_n_min"] == 4      # simulation_assumptions value
    assert payload["noncoplanarity_threshold"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 7b. Interface trap: the caller-supplied profile is what takes effect
# ---------------------------------------------------------------------------
def test_caller_profile_wins_over_checker_internal_parse_interface_trap():
    """is_pose_visible() 只认调用方传入的 fp，checker 自己解析的那份被静默丢弃。

    [注意] 本用例把一个**已知接口陷阱显式化**，不是在规定期望行为。

    现状（读码 + 本用例实证）：make_tracker_visibility_checker(cell, fidelity,
    level) 内部会按 fidelity 文本解析出一个 FidelityProfile，但该对象在工厂
    返回时即被丢弃 —— TrackerVisibilityChecker 里没有任何 FidelityProfile 成员。
    其后 is_pose_visible(pose, scene, fp) 的全部阈值都只看 fp，且 fp 中缺省的
    字段退到内置默认值（tracker_n_min = 4），而不是工厂那份解析结果。
    于是"调用方 A 造 checker、B 造 profile"时 A 的配置直接被忽略，而**结果看
    起来完全正常**——这正是"两处来源、其中一处被静默丢弃"的典型形态。

    若将来内核改为让 checker 内部 profile 生效（即消除该陷阱），本用例会变红：
    届时请把断言改成"A 生效"并删掉这段说明，**不要**为了留住本用例而回退内核。
    """
    pose = looking_down(490.0)
    scene = scene_with(sphere_markers())                     # exactly 8 markers
    permissive = fidelity_variant("mid", "tracker_n_min", 4)   # 4 <= 8 -> pass
    impossible = fidelity_variant("mid", "tracker_n_min", 9)   # 9 >  8 -> reject

    fp_permissive = profile_from_text(permissive)
    fp_impossible = profile_from_text(impossible)
    assert fp_permissive.tracker_n_min == 4
    assert fp_impossible.tracker_n_min == 9

    checker_from_permissive = core.make_tracker_visibility_checker(
        CELL, permissive, "mid")
    checker_from_impossible = core.make_tracker_visibility_checker(
        CELL, impossible, "mid")

    # (trap) 两份配置各自的 checker，在同一个 fp 下判决完全一致 —— 说明 checker
    # 内部那次解析对结果零贡献，外壳只贡献 cell 侧配置（外参/相机/丢点率）。
    for checker in (checker_from_permissive, checker_from_impossible):
        assert checker.is_pose_visible(pose, scene, fp_permissive).ok is True
        rejected = checker.is_pose_visible(pose, scene, fp_impossible)
        assert rejected.ok is False
        assert rejected.fail_reason == "vis_count"
        assert rejected.count == 8

    # (trap) 用默认构造的 fp 调用 impossible 配置的 checker：拿到的是内置默认
    # N_min = 4 的判决，与配置里的 9 无关 —— 被丢弃的配置不会报错，只会"看起来
    # 正常"。这条断言就是该陷阱的可观测后果。
    assert core.FidelityProfile().tracker_n_min == 4
    default_verdict = checker_from_impossible.is_pose_visible(
        pose, scene, core.FidelityProfile())
    assert default_verdict.ok is True, (
        "default-constructed FidelityProfile should behave exactly like the "
        "N_min=4 profile; if it does not, the built-in defaults changed")
    assert default_verdict.ok == checker_from_impossible.is_pose_visible(
        pose, scene, fp_permissive).ok

    # 第二条轴（共面性阈值）证明不是单字段巧合：同样只认 fp。
    for checker in (checker_from_permissive, checker_from_impossible):
        loose = profile_from_text(permissive)
        loose.noncoplanarity_threshold = 1e-3                 # 30.06 mm >> 1e-3
        assert checker.is_pose_visible(pose, scene, loose).ok is True

        tight = profile_from_text(permissive)
        tight.noncoplanarity_threshold = 1e6
        coplanar = checker.is_pose_visible(pose, scene, tight)
        assert coplanar.ok is False
        assert coplanar.fail_reason == "vis_coplanar"


# ---------------------------------------------------------------------------
# 8. Serialised coverage must carry per-point quality (not just booleans)
# ---------------------------------------------------------------------------
def test_coverage_report_json_includes_per_point_best_quality():
    report = core.AreaCoverageEvaluator().evaluate(
        [plane_target(z_mm=0.0)], [looking_down(490.0)],
        core.make_area_sensor(SENSORS), core.Scene(), fidelity_profile())
    payload = json.loads(report.to_json())

    assert "per_point_best_quality" in payload
    assert len(payload["per_point_best_quality"]) == len(payload["per_point_covered"])
    assert len(payload["per_point_best_quality"]) == len(
        list(report.per_point_best_quality))
    assert payload["per_point_best_quality"] == pytest.approx(
        list(report.per_point_best_quality))
    assert any(value > 0.0 for value in payload["per_point_best_quality"])


def test_empty_coverage_report_json_has_aligned_quality_array():
    payload = json.loads(core.CoverageReport().to_json())
    assert "per_point_best_quality" in payload
    assert payload["per_point_best_quality"] == []
    assert len(payload["per_point_best_quality"]) == len(payload["per_point_covered"])
