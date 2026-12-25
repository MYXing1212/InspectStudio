"""T66: URDF-backed planning chain, target-oriented station sampler and GUI
coverage readback after an imported plan.

Regression cover for the 2026-12-22 report that ``flange_housing_out`` planned
stations never saw the workpiece (every station scored coverage 0):

1. the kernel evaluated the DH assumption arm from ``robot.json`` while the
   Studio drew ``configs/demo_arm.urdf`` -- a shared ``q`` landed the sensor
   somewhere else, so no scanned pose faced the part;
2. the kernel URDF chain put ``<origin>`` after ``R(axis, q)`` (URDF semantics
   is ``T_parent * T_origin * R(q)``) and ``SceneBuilder.load_urdf`` kept
   ``<origin xyz>`` in metres, scaling the arm down 1000x;
3. the 28-pose DH lattice stayed as the candidate set for a URDF arm; the
   target-oriented sampler now appends forward-kinematics poses that the
   kernel's own coverage evaluator confirms can see the targets;
4. the planner dropped reachable URDF FK poses as ``ik_unreachable`` because
   local IK missed their branch -- ``Planner.set_candidate_joints`` passes the
   generating joint vectors as verified seeds;
5. the Studio skipped the live coverage overlay whenever a timeline frame was
   present, so legacy compatible bundles (``evidence.measurability = unknown``)
   left ``_scan_result`` at 0 % and the bottom-bar capsules at their initial
   "—" (``configure_item(tag, value=...)`` is rejected by DearPyGui for text
   items; only ``set_value`` works).
"""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import inspect_studio  # noqa: E402,F401  (registers CUDA DLL dirs before inspect_core)
import inspect_core as core  # noqa: E402

from inspect_studio import cli as cli_module  # noqa: E402
from inspect_studio import config as config_module  # noqa: E402
from inspect_studio import scenario as scenario_module  # noqa: E402
from inspect_studio import scanner_templates  # noqa: E402
from inspect_studio import target_pose_sampler as sampler  # noqa: E402
from inspect_studio import target_spec  # noqa: E402
from sim import robot_kinematics, scan_coverage, studio_gui, urdf_visual  # noqa: E402
from sim.scene_builder import SceneBuilder  # noqa: E402

URDF = ROOT / "configs" / "demo_arm.urdf"
PART = ROOT / "tests" / "data" / "flange_housing.stl"
SPEC = (
    ROOT
    / "results"
    / "verification"
    / "uiux_joint_dock_three_parts"
    / "flange_housing_spec.json"
)
PART_OFFSET = [320.0, -130.0, 36.0]


@pytest.fixture(scope="module")
def config():
    return config_module.load_config(
        str(ROOT / "configs"),
        overrides=[
            f"cell.scene.workpiece_mesh_path={PART.as_posix()}",
            "cell.scene.workpiece_format=stl",
            f"cell.scene.workpiece_translation_mm={json.dumps(PART_OFFSET)}",
        ],
    )


@pytest.fixture(scope="module")
def sampled(config):
    """One real flange scenario sampled twice to pin determinism too."""
    scenario = scenario_module.build_scenario(
        config,
        "area_structured_light",
        target_spec_path=str(SPEC),
        urdf_path=str(URDF),
    )
    first_stats = sampler.augment_scenario_with_target_candidates(scenario)
    first_joints = [list(q) for q in scenario.candidate_joint_angles]
    repeat_stats = sampler.augment_scenario_with_target_candidates(scenario)
    return {
        "scenario": scenario,
        "stats": first_stats,
        "repeat_stats": repeat_stats,
        "first_joints": first_joints,
    }


# ---------------------------------------------------------------------------
# 一、URDF chain convention / units (kernel == Studio display)
# ---------------------------------------------------------------------------
def test_urdf_loader_converts_origin_xyz_metres_to_millimetres():
    parsed = SceneBuilder().load_urdf(str(URDF))
    moving = [j for j in parsed["joints"] if str(j.get("type", "revolute")) != "fixed"]
    assert len(moving) == 6
    # The arm is ~0.5 m tall; raw URDF origins would be <= 0.47 and every
    # joint would sit at the base origin once interpreted as millimetres.
    assert max(max(abs(float(v)) for v in j["origin_xyz_mm"]) for j in moving) > 100.0
    for joint in moving:
        assert len(joint["origin_xyz_mm"]) == 3


def test_urdf_chain_fk_matches_studio_urdf_kinematics(config):
    chain = scenario_module.build_kinematics(config, str(URDF))
    assert chain.dof() == 6
    kin = robot_kinematics.RobotKinematics(urdf_visual.parse_urdf_visual(str(URDF)))
    tool = core.Pose()
    payload = scenario_module._flange_to_sensor_payload(config)
    assert payload == {
        "translation_mm": [0.0, 0.0, 120.0],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
    }
    tool.position = payload["translation_mm"]
    tool.orientation = payload["quaternion_wxyz"]
    flange_to_sensor = np.asarray(tool.to_isometry(), dtype=float)

    rng = np.random.default_rng(7)
    samples = [np.zeros(6, dtype=float)]
    samples += [rng.uniform(-0.9, 0.9, 6) for _ in range(24)]
    for q in samples:
        fk = np.asarray(
            chain.forward_kinematics(np.asarray(q, dtype=float)).to_isometry(),
            dtype=float,
        )
        expected = (
            np.asarray(kin.link_frames(np.asarray(q, dtype=float))[-1], dtype=float)
            @ flange_to_sensor
        )
        assert np.allclose(fk, expected, atol=1e-6), f"q={q.tolist()}"


# ---------------------------------------------------------------------------
# 二、DH lattice must not seed a URDF scenario
# ---------------------------------------------------------------------------
def test_build_scenario_urdf_path_replaces_dh_lattice(config):
    with_urdf = scenario_module.build_scenario(
        config, "area_structured_light", target_spec_path=str(SPEC), urdf_path=str(URDF)
    )
    generation = with_urdf.dataset["candidate_generation"]
    assert generation["urdf_path"] == str(URDF)
    assert generation["source"] == "urdf_chain_forward_kinematics"
    assert generation["lattice_count"] == 0
    assert with_urdf.candidate_joint_angles == []
    assert with_urdf.candidate_poses == []

    reference = scenario_module.build_scenario(
        config, "area_structured_light", target_spec_path=str(SPEC)
    )
    ref_generation = reference.dataset["candidate_generation"]
    assert ref_generation["source"] == "reference_lattice_forward_kinematics"
    assert ref_generation["lattice_count"] == len(
        scenario_module.candidate_joint_angles(config)
    )
    assert len(reference.candidate_joint_angles) == ref_generation["lattice_count"] > 0


# ---------------------------------------------------------------------------
# 三、Target-oriented sampler: reachable, covering, deterministic
# ---------------------------------------------------------------------------
def test_target_oriented_sampler_appends_fk_reachable_candidates(sampled):
    scenario = sampled["scenario"]
    stats = sampled["stats"]
    assert stats["sample_count"] >= sampler._SAMPLES
    assert 0 < stats["feasible_samples"] <= stats["sample_count"]
    assert stats["target_points"] == 16
    assert stats["kernel_evaluated"] <= sampler._MAX_KERNEL_EVAL
    assert stats["selected_candidates"] == len(sampled["first_joints"])
    assert len(sampled["first_joints"]) > 0

    generation = scenario.dataset["candidate_generation"]
    assert generation["source"] == "urdf_chain_with_target_oriented_candidates"
    assert generation["lattice_count"] == 0
    assert generation["target_oriented_count"] == len(sampled["first_joints"])
    assert generation["target_oriented_sampling"]["selected_candidates"] == len(
        sampled["first_joints"]
    )

    chain = scenario.chain
    assert len(scenario.candidate_poses) == len(scenario.candidate_joint_angles)
    for index, q in enumerate(sampled["first_joints"]):
        vector = np.asarray(q, dtype=float)
        assert chain.within_limits(vector)
        fk = np.asarray(
            chain.forward_kinematics(vector).to_isometry(), dtype=float
        )
        pose = np.asarray(
            scenario.candidate_poses[index].to_isometry(), dtype=float
        )
        assert np.allclose(fk, pose, atol=1e-9), f"candidate {index} pose != FK(q)"


def test_target_oriented_sampler_keeps_covering_the_targets(sampled):
    scenario = sampled["scenario"]
    stats = sampled["stats"]
    # The flange housing's 16th point (tilted hole wall) is outside the
    # incidence envelope; the other 15 are visible from the sampled stations.
    assert stats["coverable_points"] >= 12
    assert stats["coverable_points"] <= stats["target_points"]
    assert stats.get("covered_points_after_selection", 0) >= 12
    assert stats["covered_points_after_selection"] == stats["coverable_points"]
    # The sampler only proposes: the kernel evaluator re-checks every pose on
    # the real scene (occlusion accounted for).
    assert stats["kernel_evaluated"] > 0
    assert stats["target_points"] == len(scenario.targets[0].samples.positions)
    assert scenario.scene.workpiece.triangles, "sampler needs the workpiece mesh"


def test_target_oriented_sampler_is_deterministic(sampled):
    scenario = sampled["scenario"]
    first = sampled["first_joints"]
    repeat = [list(q) for q in scenario.candidate_joint_angles[len(first):]]
    assert len(repeat) == len(first)
    assert repeat == first
    assert sampled["repeat_stats"]["selected_candidates"] == len(first)


# ---------------------------------------------------------------------------
# 四、Planner candidate-joint seeds
# ---------------------------------------------------------------------------
def test_planner_adopts_verified_candidate_joints_as_seeds():
    import test_t04_planner as t04

    scene, target, poses, _golden = t04.golden_scene()
    indices = [0, 1]
    report = t04.fabricated_report(indices, poses, [1.0, 1.0], [1.0], 1.0)
    seeds = [[float(v) for v in t04.CANDIDATE_QS[i]] for i in indices]

    planner = t04.make_planner(
        scene, report, target_coverage=1.0, kinematics=t04.chain()
    )
    planner.set_candidate_joints(seeds)
    trajectory = planner.plan(
        [target], [poses[i] for i in indices], scene, core.RuleBasedPolicy()
    )
    assert trajectory.valid
    stations = [list(w.q) for w in trajectory.waypoints if w.is_measurement]
    assert len(stations) == len(seeds)
    for q in stations:
        # Seeded stations come back as the exact generating joint vector
        # (station order follows the route, so compare as a set).
        assert any(np.allclose(q, seed, atol=1e-9) for seed in seeds), q
    assert len({tuple(round(float(v), 6) for v in q) for q in stations}) == len(seeds)

    # A seed whose FK does not match the pose must be rejected, not adopted:
    # local IK still finds a valid solution and the result stays valid.
    wrong = t04.make_planner(
        scene, report, target_coverage=1.0, kinematics=t04.chain()
    )
    wrong.set_candidate_joints([[0.0] * 6, [0.0] * 6])
    fallback = wrong.plan(
        [target], [poses[i] for i in indices], scene, core.RuleBasedPolicy()
    )
    assert fallback.valid
    for waypoint in fallback.waypoints:
        if waypoint.is_measurement:
            assert np.max(np.abs(np.asarray(waypoint.q, dtype=float))) > 0.1


# ---------------------------------------------------------------------------
# 五、Studio coverage readback for imported plans
# ---------------------------------------------------------------------------
def test_frame_scan_result_accepts_only_evaluated_evidence():
    frame_value = studio_gui._StudioWorkspace._frame_scan_result
    assert frame_value({}) is None
    assert frame_value({"evidence": {}}) is None
    legacy = {
        "evidence": {
            "measurability": {
                "status": "unknown",
                "reason": "scanner_evidence_missing",
            }
        }
    }
    assert frame_value(legacy) is None
    evaluated = {
        "evidence": {
            "measurability": {
                "status": "evaluated",
                "best": 5,
                "degraded": 1,
                "unmeasurable": 2,
            }
        }
    }
    result = frame_value(evaluated)
    assert result is not None
    assert result.available is True
    assert (result.covered, result.total) == (6, 8)
    assert result.ratio == pytest.approx(0.75)
    assert result.detail == "native_timeline_frame"


class _StubOverlay:
    available = True
    geometry_ready = True
    refine_useful = False

    def __init__(self, result):
        self.result = result
        self.calls = []

    def update(self, frame, *, depth_occlusion=False, force=False):
        self.calls.append(bool(depth_occlusion))
        return self.result


def _overlay_workspace(result, timeline_frame):
    ws = object.__new__(studio_gui._StudioWorkspace)
    overlay = _StubOverlay(result)
    ws._scan = overlay
    ws.state = types.SimpleNamespace(layers={"scan_coverage": True})
    ws._scan_last_pose = None
    ws._scan_last_tick = 0.0
    ws._scan_refined_pose = None
    ws._scan_last_detail = ""
    ws._scan_result = None
    ws._timeline_frame = timeline_frame
    ws._scan_tool_frame = lambda: np.eye(4)
    ws._apply_scan_colors = lambda _result: None
    ws._note_scan_result = lambda _result: None
    notified = []
    ws._notify_scan_coverage = lambda value: notified.append(value)
    return ws, overlay, notified


def test_update_scan_overlay_evaluates_live_pose_for_legacy_frames():
    live = scan_coverage.ScanResult(
        coverage=np.zeros(4), ratio=0.25, covered=1, total=4
    )
    legacy_frame = {
        "evidence": {
            "measurability": {
                "status": "unknown",
                "reason": "scanner_evidence_missing",
            }
        }
    }
    ws, overlay, notified = _overlay_workspace(live, legacy_frame)
    changed = studio_gui._StudioWorkspace._update_scan_overlay(ws, now=100.0)
    assert changed is True
    assert ws._scan_result is live
    assert overlay.calls == [False]
    assert notified == [live]


def test_update_scan_overlay_takes_evaluated_frame_evidence():
    live = scan_coverage.ScanResult(
        coverage=np.zeros(4), ratio=0.25, covered=1, total=4
    )
    evaluated_frame = {
        "evidence": {
            "measurability": {
                "status": "evaluated",
                "best": 3,
                "degraded": 1,
                "unmeasurable": 4,
            }
        }
    }
    ws, overlay, notified = _overlay_workspace(live, evaluated_frame)
    changed = studio_gui._StudioWorkspace._update_scan_overlay(ws, now=100.0)
    assert changed is True
    assert overlay.calls == [], "native evidence is authoritative"
    assert ws._scan_result.covered == 4
    assert ws._scan_result.total == 8
    assert ws._scan_result.detail == "native_timeline_frame"
    assert notified and notified[-1] is ws._scan_result
    # Re-reading the same immutable frame does not churn the HUD.
    again = studio_gui._StudioWorkspace._update_scan_overlay(ws, now=100.1)
    assert again is False


# ---------------------------------------------------------------------------
# 五、Capability-adapted sensor parity (2026-12-24 workpiece iteration 1)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def capability_spec(config, tmp_path_factory):
    """Self-contained upward-face spec for the flange at the configured offset."""
    mesh = SceneBuilder().load_mesh(str(PART))
    vertices = [
        [p[0] + PART_OFFSET[0], p[1] + PART_OFFSET[1], p[2] + PART_OFFSET[2]]
        for p in mesh.vertices
    ]
    document = target_spec.auto_target_spec_from_mesh(
        vertices, mesh.triangles, coverage_threshold=0.2, min_up=0.8, max_points=16
    )
    path = tmp_path_factory.mktemp("capability_spec") / "flange_upward.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_capability_adapted_sensor_inherits_imaging(config, capability_spec):
    """A bare sensor built from capability params must not fail closed.

    ``AreaSensorParams`` alone leaves ``ImagingParams`` default-constructed
    (``radiometric`` mode with empty intrinsics); the radiometric predictor
    then rejects every sample, so the URDF target sampler produced zero
    candidates and the CLI reported ``VISIBILITY_FAIL``.
    """
    scenario = scenario_module.build_scenario(
        config, "area_structured_light",
        target_spec_path=str(capability_spec), urdf_path=str(URDF),
    )
    stats = sampler.augment_scenario_with_target_candidates(scenario)
    assert stats["selected_candidates"] > 0

    template = scanner_templates.import_template(
        scanner_templates.default_scanner_dir() / "area_structured_light.json",
        sensor_key="area_structured_light",
    )
    capability = scanner_templates.kernel_capability(template)
    base = scenario.sensor_model()
    adapted = cli_module._sensor_from_capability(scenario, capability)
    assert adapted is not None

    evaluator = sampler._evaluator_for_sensor(scenario.sensor_type)
    covered_any = False
    for pose in scenario.candidate_poses[:8]:
        expected = evaluator.evaluate(
            scenario.targets, [pose], base, scenario.scene, scenario.profile
        )
        actual = evaluator.evaluate(
            scenario.targets, [pose], adapted, scenario.scene, scenario.profile
        )
        assert list(actual.per_point_covered) == list(expected.per_point_covered)
        assert np.allclose(actual.per_point_best_quality, expected.per_point_best_quality)
        covered_any = covered_any or any(bool(v) for v in actual.per_point_covered)
    assert covered_any, "the configured imaging chain must measure real targets"


def test_urdf_planning_with_scanner_preset_reaches_a_valid_plan(config, capability_spec):
    """The CLI's URDF + default scanner preset path must produce stations."""
    parser = cli_module.build_parser()
    args = parser.parse_args([
        "run", "--config", "configs/cell.json", "--urdf", str(URDF),
        "--fidelity", "mid", "--headless", "--target-coverage", "0.2",
        "--target-spec", str(capability_spec),
    ])
    planned = cli_module._plan_core(args, config, "cpu")
    assert len(planned["scenario"].candidate_poses) > 0
    assert planned["trajectory"].valid
    assert planned["trajectory"].measurement_station_count > 0


def test_visibility_fail_names_the_real_candidate_generation_failure():
    class _Trajectory:
        warnings = []

    trajectory = _Trajectory()
    code, message = cli_module._infeasibility(
        trajectory, 0,
        {
            "urdf_path": str(URDF), "lattice_count": 0,
            "target_oriented_count": 0,
            "target_oriented_sampling": {
                "feasible_samples": 414, "coverable_points": 0,
                "selected_candidates": 0,
            },
        },
    )
    assert code == "VISIBILITY_FAIL"
    assert "coverable_points=0" in message
    assert "tracker_n_min" not in message

    code, message = cli_module._infeasibility(
        trajectory, 0, {"urdf_path": str(URDF), "lattice_count": 0}
    )
    assert "URDF chain produced no candidate pose" in message

    _, message = cli_module._infeasibility(
        trajectory, 0, {"lattice_count": 28}
    )
    assert "tracker_n_min" in message


def test_target_oriented_sampler_uses_authoritative_native_chain(config, capability_spec):
    """Candidate proposals must agree with the native measurability authority."""
    scenario = scenario_module.build_scenario(
        config, "area_structured_light",
        target_spec_path=str(capability_spec), urdf_path=str(URDF),
    )
    template = scanner_templates.import_template(
        scanner_templates.default_scanner_dir() / "area_structured_light.json",
        sensor_key="area_structured_light",
    )
    capability = scanner_templates.kernel_capability(template)
    stats = sampler.augment_scenario_with_target_candidates(
        scenario, capability=capability
    )
    assert stats["kernel_source"] == "native_measurability"
    assert stats["coverable_points"] > 0
    assert stats["selected_candidates"] > 0
    native = cli_module._native_measurability_for_poses(
        scenario, capability, scenario.candidate_poses,
        [f"p{i}" for i in range(len(scenario.candidate_poses))],
        scenario.candidate_joint_angles, backend="cpu",
    )
    covered = sum(1 for verdict in native["result"].verdicts if verdict.measurable)
    assert covered >= stats["coverable_points"] - 1


# ---------------------------------------------------------------------------
# 五、Sampler hardening: closed-mesh detection, collision/tracker gates, polish
# ---------------------------------------------------------------------------
def test_target_spec_closed_detection_accepts_unwelded_triangle_soup():
    """The door STL stores every triangle with its own vertices; closure must
    be judged after welding positions, not by raw vertex index."""
    # Unit tetrahedron, each face with three private vertices -> 12 vertices.
    corners = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    soup = np.concatenate([corners[list(face)] for face in faces], axis=0)
    index_faces = np.arange(len(soup), dtype=np.int64).reshape(-1, 3)
    assert target_spec._is_closed(index_faces, soup) is True
    # One open face missing -> open sheet.
    assert target_spec._is_closed(index_faces[:-1], soup) is False
    # Flipping one triangle breaks the consistent orientation check.
    flipped = soup.copy()
    flipped[0:3] = flipped[0:3][::-1]
    assert target_spec._is_closed(index_faces, flipped) is False


def test_target_pose_sampler_wraps_full_turn_joint_to_nearest_branch():
    limits = [
        (-math.pi, math.pi),
        (-2.5, 2.5),
        (-2.5, 2.5),
        (-math.pi, math.pi),
        (-2.0, 2.0),
        (-2.0 * math.pi, 2.0 * math.pi),
    ]
    previous = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 3.5 * math.pi])
    wrapped = sampler._unwrap_full_turn(
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), previous, limits
    )
    assert wrapped[5] == pytest.approx(2.0 * math.pi)
    assert abs(wrapped[5] - previous[5]) == pytest.approx(1.5 * math.pi)


def test_select_candidates_ignores_points_no_allowed_pose_can_cover():
    quality = np.array([[0.8, 0.0], [0.6, 0.0]], dtype=np.float32)
    joints = np.array([[0.0, 0.0], [0.5, 0.0]])
    allowed = np.array([True, True])
    chosen, covered, usable = sampler._select_candidates(
        quality, joints, max_candidates=8, allowed=allowed
    )
    assert len(chosen) == 1
    assert covered[0] > 0
    assert covered[1] == 0


def test_sampler_reports_collision_tracker_and_polish_gates(sampled):
    stats = sampled["stats"]
    assert stats["collision_filter"] is True
    assert stats["tracker_filter"] is True
    assert stats["polished_candidates"] >= 0
    assert stats["candidate_pool"] >= stats["selected_candidates"]
    assert 0.0 <= stats["comfort_floor"] <= 0.65


# ---------------------------------------------------------------------------
# 六、Algorithm portability: robot / scanner / workpiece independent
# ---------------------------------------------------------------------------
def test_sensor_geometry_comes_from_the_active_kernel_sensor_params():
    """Swapping the scanner config changes the envelope, with no area-scanner
    constant baked into the sampler."""

    class _Model:
        def __init__(self, params):
            self._params = params

        def params(self):
            return self._params

    area = types.SimpleNamespace(
        fov_width_deg=30.0,
        fov_height_deg=15.0,
        dof_min_mm=200.0,
        dof_max_mm=800.0,
        working_distance_mm=400.0,
        max_incidence_deg=35.0,
        projector_baseline_mm=250.0,
    )
    scenario = types.SimpleNamespace(sensor_model=lambda: _Model(area))
    geometry = sampler._sensor_geometry(scenario, None)
    assert geometry == {
        "working": 400.0,
        "dof_min": 200.0,
        "dof_max": 800.0,
        "fov_w": 30.0,
        "fov_h": 15.0,
        "max_incidence": 35.0,
        "baseline": 250.0,
    }

    # A frame-based head (multi-line) has no explicit FOV and no stereo
    # projector baseline: the FOV is derived from its frame size and the
    # projector geometry is left out instead of inheriting the area values.
    multiline = types.SimpleNamespace(
        frame_width_mm=500.0,
        frame_height_mm=300.0,
        working_distance_mm=500.0,
        dof_min_mm=300.0,
        dof_max_mm=900.0,
        max_incidence_deg=45.0,
    )
    scenario = types.SimpleNamespace(sensor_model=lambda: _Model(multiline))
    geometry = sampler._sensor_geometry(scenario, None)
    assert geometry["fov_w"] == pytest.approx(53.13, abs=0.05)
    assert geometry["fov_h"] == pytest.approx(33.40, abs=0.05)
    assert geometry["baseline"] == 0.0
    assert geometry["dof_max"] == 900.0


def test_full_turn_joints_fold_and_unwrap_for_asymmetric_limits():
    turn = 2.0 * math.pi
    limits = [(0.0, turn), (-math.pi, math.pi)]
    folded = sampler._canonical_joints(
        np.array([[3.0 * math.pi, 2.0 * math.pi], [-0.5, -0.5]]), limits
    )
    assert 0.0 <= folded[0, 0] <= turn
    assert abs(folded[0, 0] - math.pi) < 1e-9  # 3*pi is physically pi
    assert 0.0 <= folded[1, 0] <= turn
    assert abs(folded[1, 0] - (turn - 0.5)) < 1e-9

    # Multi-turn asymmetric range [4, 4+4*pi]: the equivalent branch k=1 sits
    # 2*pi away and is inside the limits, so it is preferred over k=0.
    multi = [(4.0, 4.0 + 2.0 * turn)]
    previous = np.array([4.0 + turn + 0.05])
    wrapped = sampler._unwrap_full_turn(np.array([4.1]), previous, multi)
    assert wrapped[0] == pytest.approx(4.1 + turn)
    assert abs(wrapped[0] - previous[0]) < 0.2
    # A joint that cannot complete a turn is never shifted.
    limited = [(0.0, 1.5 * math.pi)]
    untouched = sampler._unwrap_full_turn(
        np.array([2.0]), np.array([-1.0]), limited
    )
    assert untouched[0] == pytest.approx(2.0)


def test_closed_mesh_detection_is_scale_and_noise_robust():
    corners = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    soup = np.concatenate([corners[list(face)] for face in faces], axis=0)
    index_faces = np.arange(len(soup), dtype=np.int64).reshape(-1, 3)
    # Same part at millimetre and metre scale, with per-corner float noise
    # 1e-8 of the diagonal: coincident corners still weld, closure holds.
    diagonal = float(np.linalg.norm(corners.max(0) - corners.min(0)))
    rng = np.random.default_rng(1)
    for scale in (1e-3, 1.0, 1e3):
        noisy = soup * scale + rng.normal(
            0.0, 1e-8 * diagonal * scale, size=soup.shape
        )
        assert target_spec._is_closed(index_faces, noisy) is True
        # An open copy is still detected as open at every scale.
        assert target_spec._is_closed(index_faces[:-1], noisy) is False


def test_station_ordering_prefers_joint_continuity_over_tool_distance():
    """Three real FK poses on the golden demo arm: tool-space shortest path is
    A-B-C, joint-space continuity picks the mirrored wrist branch first.  The
    blended cost is derived from the chain's own reach, no per-robot weight."""
    import test_t04_planner as t04

    scene, target, poses, _golden = t04.golden_scene()
    kinematics = t04.chain()
    a, b, c = 0, 1, 4
    seeds = [
        [float(v) for v in t04.CANDIDATE_QS[index]] for index in (a, b, c)
    ]
    local_poses = [poses[a], poses[b], poses[c]]
    report = t04.fabricated_report([0, 1, 2], local_poses, [3.0, 2.0, 1.0], [1.0], 1.0)
    planner = t04.make_planner(
        scene, report, target_coverage=1.0, kinematics=kinematics
    )
    planner.set_candidate_joints(seeds)
    trajectory = planner.plan([target], local_poses, scene, core.RuleBasedPolicy())
    assert trajectory.valid
    stations = [np.asarray(w.q, dtype=float) for w in trajectory.waypoints
                if w.is_measurement]
    assert len(stations) == 3
    order = [int(np.argmin([np.max(np.abs(q - seed)) for seed in seeds]))
             for q in stations]
    # Open path direction is symmetric: either (b, a, c) or its reverse.  The
    # pure tool-distance order (a, b, c) is not accepted.
    assert order in ([1, 0, 2], [2, 0, 1])
