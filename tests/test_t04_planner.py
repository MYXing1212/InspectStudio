# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T04-2a planner tests: trajectory contract, L2 ordering, L3 joint-space path.

Run from the repository root:
    python -m pytest tests/test_t04_planner.py -v

The six acceptance items from the task brief are covered by:
    1. test_golden_scenario_yields_valid_trajectory
    2. test_trajectory_json_is_byte_identical_across_runs
    3. test_waypoint_joint_angles_reproduce_the_sensor_pose
    4. test_blocked_straight_line_fails_explicitly
    5. test_station_ordering_never_regresses
    6. test_valid_requires_both_coverage_and_collision_free
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

import inspect_core as core

from proof_keys import PROOF_WARNING
ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"

ROBOT = (CONFIGS / "robot.json").read_text(encoding="utf-8")
SENSORS = (CONFIGS / "sensors.json").read_text(encoding="utf-8")

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def chain() -> core.KinematicChain:
    return core.KinematicChain.from_simulation_config(ROBOT)


# Deterministic candidate set: 28 joint-space lattice points plus one extra
# wrist configuration. Every pose is produced by forward kinematics of the same
# chain, so `q -> pose` is exact by construction and the test never depends on
# hand-tuned Cartesian poses being reachable.
CANDIDATE_QS: list[list[float]] = []
for _q0 in (-0.6, -0.3, 0.0, 0.3, 0.6, 0.9, 1.2):
    for _q1 in (1.2, 1.5):
        for _q2 in (-1.4, -0.9):
            CANDIDATE_QS.append([_q0, _q1, _q2, 0.0, 1.4, 0.0])
CANDIDATE_QS.append([1.2, 1.2, -0.9, 0.0, 1.8, 0.0])

# Target grid on the plate (mm). 3 x 3 points spread over 220..460 x -280..-80.
GOLDEN_GRID = [(x, y) for y in (-280.0, -180.0, -80.0)
               for x in (220.0, 340.0, 460.0)]
PLATE = (120.0, 520.0, -320.0, 60.0, 100.0)  # x0, x1, y0, y1, z


def candidate_poses(kinematics: core.KinematicChain) -> list[core.Pose]:
    return [kinematics.forward_kinematics(np.array(q, dtype=float))
            for q in CANDIDATE_QS]


def plate(x0: float, x1: float, y0: float, y1: float, z: float) -> core.Mesh:
    """Two-triangle horizontal plate at height `z` (mm)."""
    mesh = core.Mesh()
    mesh.id = "workpiece_plate"
    mesh.vertices = [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]
    mesh.normals = [[0.0, 0.0, 1.0]] * 4
    mesh.triangles = [[0, 1, 2], [0, 2, 3]]
    return mesh


def box(center: tuple[float, float, float], half: float,
        mesh_id: str = "blocker") -> core.Mesh:
    """Axis-aligned box of 12 triangles centred on `center` (mm)."""
    cx, cy, cz = center
    vertices = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                vertices.append([cx + sx * half, cy + sy * half, cz + sz * half])
    mesh = core.Mesh()
    mesh.id = mesh_id
    mesh.vertices = vertices
    mesh.normals = [[0.0, 0.0, 1.0]] * 8
    mesh.triangles = [
        [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
        [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
        [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
    ]
    return mesh


def target_grid(points, z: float = 100.0,
                name: str = "plate_target") -> core.DetectionTarget:
    samples = core.SamplePointSet()
    samples.positions = [[x, y, z] for (x, y) in points]
    samples.normals = [[0.0, 0.0, 1.0] for _ in points]
    samples.weights = [1.0 for _ in points]
    samples.ids = [f"p{index:02d}" for index in range(len(points))]

    tolerance = core.Tolerance()
    tolerance.position_tol_mm = 0.05
    tolerance.angular_tol_rad = 0.35
    tolerance.coverage_threshold = 1.0

    target = core.DetectionTarget()
    target.id = name
    target.kind = core.TargetKind.CAD_FACE
    target.samples = samples
    target.tolerance = tolerance
    return target


def golden_scene() -> tuple[core.Scene, core.DetectionTarget,
                            list[core.Pose], core.CoverageReport]:
    """Plate + 3x3 target + the T03 coverage report over the candidate set."""
    scene = core.Scene()
    scene.workpiece = plate(*PLATE)
    target = target_grid(GOLDEN_GRID)
    kinematics = chain()
    poses = candidate_poses(kinematics)

    sensor = core.make_area_sensor(SENSORS)
    evaluator = core.AreaCoverageEvaluator()
    evaluator.use_backend("cpu")
    report = evaluator.evaluate([target], poses, sensor, scene,
                                core.FidelityProfile())
    return scene, target, poses, report


def fabricated_report(indices: list[int], poses: list[core.Pose],
                      gains: list[float], per_target: list[float],
                      global_coverage: float) -> core.CoverageReport:
    """A CoverageReport shaped by hand.

    The planner consumes the report contract, so a hand-built report is the
    precise way to test the planner's own logic (segment validation, `valid`
    semantics) without entangling the test with sensor geometry.
    """
    report = core.CoverageReport()
    report.selected_pose_indices = list(indices)
    report.selected_poses = [poses[index] for index in indices]
    report.per_pose_gain = list(gains)
    report.per_target_coverage = list(per_target)
    report.global_coverage = global_coverage
    return report


def make_planner(scene: core.Scene, report: core.CoverageReport,
                 target_coverage: float = 1.0,
                 kinematics: core.KinematicChain | None = None,
                 with_collision: bool = True,
                 checker: core.CollisionChecker | None = None) -> core.Planner:
    planner = core.Planner(scene)
    planner.set_kinematics(kinematics if kinematics is not None else chain())
    planner.set_coverage_report(report)
    if with_collision:
        if checker is not None:
            planner.set_collision_checker(checker)
        else:
            planner.set_link_radii_mm([70.0, 65.0, 55.0, 45.0, 38.0, 32.0, 30.0])
            planner.set_safety_margin_mm(5.0)
    settings = core.PlannerSettings()
    settings.target_coverage = target_coverage
    settings.seed = 42
    planner.set_settings(settings)
    return planner


def toy_target() -> core.DetectionTarget:
    """Single-point target: only its sample weights are used by the planner."""
    return target_grid([(0.0, 0.0)], z=100.0, name="toy")


def error_code(excinfo) -> str:
    return excinfo.value.args[0]["code"]


def error_details(excinfo) -> dict:
    return json.loads(excinfo.value.args[0]["details"])


def collision_checker(scene: core.Scene) -> core.CollisionChecker:
    checker = core.CollisionChecker.from_config(scene, ROBOT)
    checker.build()
    return checker


def configuration_collides(checker: core.CollisionChecker,
                           kinematics: core.KinematicChain,
                           q) -> bool:
    frames = kinematics.link_frames(np.array(q, dtype=float))
    capsules = checker.build_link_capsules(frames, 0.0)
    query = checker.make_query(capsules)
    query.mode = core.CollisionMode.PRECISE
    return checker.query(query).collided


def pose_matrix(pose: core.Pose) -> np.ndarray:
    return np.array(core.pose_matrix(pose), dtype=float)


def nearest_neighbor_length(stations: np.ndarray) -> float:
    """Independent reconstruction of the nearest-neighbour start (baseline for
    the 2-opt assertion in item 5). Deliberately re-implemented in the test."""
    remaining = list(range(len(stations)))
    order = [remaining.pop(0)]
    total = 0.0
    while remaining:
        current = stations[order[-1]]
        distances = [float(np.linalg.norm(stations[j] - current))
                     for j in remaining]
        best = int(np.argmin(distances))
        total += distances[best]
        order.append(remaining.pop(best))
    return total


# ---------------------------------------------------------------------------
# 0. Build surface / stage marker
# ---------------------------------------------------------------------------
def test_t04_planner_surface_and_stage_marker():
    info = core.build_info()
    # Pin the *shape* of the stage marker, not one literal value: the marker is
    # bumped by every delivery, so a hard-coded "stage=T04-2b" turns each bump
    # into a false failure without checking anything extra.
    assert re.search(r"stage=T\d\d-[A-Za-z0-9-]+", info), info
    assert "T04-2b planner" in core.t04_planner_info()
    for name in ("Planner", "PlannerSettings", "RuleBasedPolicy", "Trajectory",
                 "Waypoint", "TrajectorySegment", "PlannerPolicy",
                 "PlannerState", "PlannerAction", "StationOrdering"):
        assert hasattr(core, name), f"{name} is missing from the T04-2a surface"
    # RRT-Connect (T04-2b) and external-axis search (T04-2c) must NOT be here.
    assert "rrt_fallback=T04-2b" in core.t04_planner_info()


# ---------------------------------------------------------------------------
# 1. Golden scenario -> valid trajectory
# ---------------------------------------------------------------------------
def test_golden_scenario_yields_valid_trajectory():
    scene, target, poses, report = golden_scene()
    assert report.global_coverage == pytest.approx(1.0), report.uncovered_point_ids

    planner = make_planner(scene, report)
    policy = core.RuleBasedPolicy()
    trajectory = planner.plan([target], poses, scene, policy)

    assert trajectory.valid is True, list(trajectory.warnings)
    assert trajectory.measurement_station_count >= 1
    assert trajectory.measurement_station_count == len(trajectory.waypoints)
    assert trajectory.global_coverage >= 1.0 - 1e-12
    assert len(trajectory.segments) == len(trajectory.waypoints) - 1
    assert trajectory.planner_name == "sequential_station"
    assert trajectory.ordering_method in {
        "held_karp", "nearest_neighbor+2opt", "none"}
    assert trajectory.rng_seed == 42
    # P0-c's radiometric model can cover the whole grid from one station,
    # so zero travel is a legitimate optimum; the old geometric proxy
    # needed three stations. What must hold is a non-negative, finite cost.
    assert trajectory.total_travel_mm >= 0.0
    assert math.isfinite(trajectory.total_travel_mm)
    assert trajectory.ik_solve_count >= trajectory.measurement_station_count
    assert trajectory.collision_query_count > 0
    # The only permitted warning on the golden path is the honest
    # "proof is partial" notice (strict swept CCD and robot self-collision are
    # unmodeled); any planning warning (ik/collision/coverage) is a regression.
    assert list(trajectory.warnings) == [PROOF_WARNING], list(trajectory.warnings)
    assert trajectory.collision_proof_status in {"partial", "approximate"}
    assert "strict_swept_ccd" in trajectory.collision_unmodeled_entities

    for index, segment in enumerate(trajectory.segments):
        assert segment.start_waypoint == index
        assert segment.end_waypoint == index + 1
        assert segment.collision_free is True, (
            f"segment {index} unexpectedly blocked: {list(segment.diagnostics)}")
        assert segment.requires_rrt_fallback is False
        assert segment.cartesian_length_mm >= 0.0
        assert segment.max_joint_span_rad >= 0.0

    # Waypoints are ordered by actual Cartesian travel, not by candidate index.
    for index in range(1, len(trajectory.waypoints)):
        previous = pose_matrix(trajectory.waypoints[index - 1].sensor_pose)
        current = pose_matrix(trajectory.waypoints[index].sensor_pose)
        measured = float(np.linalg.norm(current[:3, 3] - previous[:3, 3]))
        assert trajectory.waypoints[index].travel_from_prev_mm == pytest.approx(
            measured, abs=1e-9)
    assert trajectory.total_travel_mm == pytest.approx(
        sum(waypoint.travel_from_prev_mm for waypoint in trajectory.waypoints),
        abs=1e-9)

    # Cumulative coverage is monotone and ends on the report's value.
    cumulative = [waypoint.cumulative_coverage for waypoint in trajectory.waypoints]
    assert cumulative == sorted(cumulative)
    assert cumulative[-1] == pytest.approx(trajectory.global_coverage, abs=1e-12)
    for value in cumulative:
        assert 0.0 <= value <= 1.0


# ---------------------------------------------------------------------------
# 2. Byte-identical JSON for the same scene + seed + candidate set
# ---------------------------------------------------------------------------
def test_trajectory_json_is_byte_identical_across_runs():
    scene, target, poses, report = golden_scene()

    def serialise() -> str:
        planner = make_planner(scene, report)  # fresh planner, fresh policy
        policy = core.RuleBasedPolicy()
        return planner.plan([target], poses, scene, policy).to_json()

    first = serialise()
    second = serialise()
    assert isinstance(first, str)
    assert first == second, "trajectory JSON differs between identical runs"

    payload = json.loads(first)
    assert payload["rng_seed"] == 42
    assert payload["planner_name"] == "sequential_station"
    assert payload["valid"] is True
    assert len(payload["waypoints"]) == payload["measurement_station_count"]
    assert len(payload["segments"]) == len(payload["waypoints"]) - 1
    # Orientation is serialised as a quaternion with qw last (contract §1.3).
    assert set(payload["waypoints"][0]["sensor_pose"]["orientation"]) == {
        "qx", "qy", "qz", "qw"}


# ---------------------------------------------------------------------------
# 3. Waypoint q reproduces the stored sensor pose exactly
# ---------------------------------------------------------------------------
def test_waypoint_joint_angles_reproduce_the_sensor_pose():
    scene, target, poses, report = golden_scene()
    kinematics = chain()
    planner = make_planner(scene, report, kinematics=kinematics)
    trajectory = planner.plan([target], poses, scene, core.RuleBasedPolicy())
    assert trajectory.waypoints, "golden scenario produced no waypoint"

    for index, waypoint in enumerate(trajectory.waypoints):
        q = np.array(waypoint.q, dtype=float)
        assert q.shape == (kinematics.dof(),)
        assert waypoint.is_measurement is True
        achieved = pose_matrix(kinematics.forward_kinematics(q))
        stored = pose_matrix(waypoint.sensor_pose)
        deviation = float(np.max(np.abs(achieved - stored)))
        assert deviation <= 1e-9, (
            f"waypoint {index} (source pose {waypoint.source_pose_index}): "
            f"max |FK(q) - sensor_pose| = {deviation:.3e}")

        # The stored pose must also be the candidate pose that was selected.
        candidate = pose_matrix(poses[waypoint.source_pose_index])
        position_error = float(np.linalg.norm(
            achieved[:3, 3] - candidate[:3, 3]))
        assert position_error <= 1e-3, (
            f"waypoint {index} drifted from candidate "
            f"{waypoint.source_pose_index} by {position_error:.3e} mm")

    visited = sorted(waypoint.source_pose_index for waypoint in trajectory.waypoints)
    selected = sorted(report.selected_pose_indices)
    assert visited == selected


# ---------------------------------------------------------------------------
# 4. A blocked straight line must fail explicitly (no silent success)
# ---------------------------------------------------------------------------
# Two configurations ~500 mm apart. The blocker sits on the wrist frame of the
# interpolated mid configuration, so both endpoints are free but the straight
# joint-space path must cross it.
BLOCKED_Q_FROM = [-0.6, 1.5, -1.9, 0.0, 1.4, 0.0]
BLOCKED_Q_TO = [1.2, 1.2, -0.9, 0.0, 1.8, 0.0]


def blocked_setup():
    kinematics = chain()
    poses = [kinematics.forward_kinematics(np.array(q, dtype=float))
             for q in (BLOCKED_Q_FROM, BLOCKED_Q_TO)]
    middle = [0.5 * (a + b) for a, b in zip(BLOCKED_Q_FROM, BLOCKED_Q_TO)]
    frames = np.array(kinematics.link_frames(np.array(middle, dtype=float)))
    blocker_center = tuple(float(value) for value in frames[4][:3, 3])

    scene = core.Scene()
    scene.workpiece = box(blocker_center, 60.0, "blocker_wrist")
    report = fabricated_report([0, 1], poses, [1.0, 1.0], [1.0], 1.0)
    target = toy_target()
    return scene, target, poses, report, kinematics


def test_blocked_straight_line_fails_explicitly():
    scene, target, poses, report, kinematics = blocked_setup()
    checker = collision_checker(scene)
    planner = make_planner(scene, report, kinematics=kinematics,
                           checker=checker)
    # This case pins the T04-2a "straight line blocked -> explicit failure"
    # semantics, so the L3 RRT fallback is switched OFF here. With the fallback
    # on, a detour may exist and the segment could become valid; that behaviour
    # is covered by the T04-2b fallback tests below.
    settings = planner.settings()
    settings.enable_rrt_fallback = False
    planner.set_settings(settings)
    trajectory = planner.plan([target], poses, scene, core.RuleBasedPolicy())

    # Precondition: the two endpoint configurations themselves are collision
    # free, so what fails below is the PATH, not the stations.
    for index, waypoint in enumerate(trajectory.waypoints):
        assert not configuration_collides(checker, kinematics, waypoint.q), (
            f"waypoint {index} is itself in collision; the scenario would not "
            "isolate the segment check")

    assert trajectory.valid is False, "a blocked trajectory must not be valid"
    assert trajectory.global_coverage >= 1.0 - 1e-12, (
        "coverage is fine here; valid must be false because of the collision")

    blocked = [segment for segment in trajectory.segments
               if segment.requires_rrt_fallback]
    assert blocked, (
        "no segment requested the T04-2b fallback: "
        f"{[(s.collision_free, list(s.diagnostics)) for s in trajectory.segments]}")

    for segment in blocked:
        assert segment.collision_free is False
        assert list(segment.diagnostics), "blocked segment has no diagnostics"
        text = " ".join(segment.diagnostics)
        assert "segment_blocked" in text, text
        assert "t=" in text and "link=" in text and "triangle=" in text, text
        # The first blocking interpolation parameter must be inside (0, 1).
        probe = dict(item.split("=", 1) for item in text.split()
                     if "=" in item)
        first_blocked = float(probe["t"])
        assert 0.0 < first_blocked < 1.0, text

        # Design 03 §3.6 rows 11-12: a sample-pass-blocked segment carries exactly
        # one `segment_blocked` and exactly one `bisection`, written one after the
        # other with no branch between them. Selected by PREFIX, not by position:
        # `joint_sampling_truncated` (§3.6 row 26) is deliberately written BEFORE
        # any verdict, so a positional assertion here would have encoded an
        # ordering the product no longer guarantees -- green today only because
        # this fixture does not hit the sampling cap.
        blocked_entries = [entry for entry in segment.diagnostics
                           if entry.startswith("segment_blocked ")]
        bisected = [entry for entry in segment.diagnostics
                    if entry.startswith("bisection ")]
        truncated = [entry for entry in segment.diagnostics
                     if entry.startswith("joint_sampling_truncated:")]
        assert len(blocked_entries) == 1, list(segment.diagnostics)
        assert len(bisected) == 1, list(segment.diagnostics)
        if truncated:
            # At most one truncation EXISTS today (one `CheckExtendedSegment`
            # call computes one `SamplePlan`, and the repair path re-assigns
            # `check` wholesale rather than appending), and the other three
            # assertions here would all pass with TWO of them. That "at most one"
            # is a property of the implementation, not a fact anyone asserted --
            # and this round's whole lesson is that those two drift apart. Hence
            # the count, inside this branch: this fixture legitimately carries
            # none (default step), so equality belongs where one is observed.
            assert len(truncated) == 1, list(segment.diagnostics)
            # Truncation describes the RESOLUTION, not the verdict: it applies to
            # free segments too, so it is written before any verdict and
            # therefore sits at the front. Pinning that order is what stops a
            # future edit from moving it after the verdict, where a reader would
            # take it for a consequence rather than a precondition.
            assert segment.diagnostics[0] is truncated[0], list(segment.diagnostics)
        else:
            # Without truncation these two ARE the whole list. The per-prefix
            # counts above would tolerate a third, unrelated entry appearing on a
            # blocked segment, so the total is asserted exactly where it still
            # holds -- otherwise the prefix rewrite would be weaker than the
            # positional check it replaced.
            assert len(segment.diagnostics) == 2, list(segment.diagnostics)
        bracket = dict(item.split("=", 1)
                       for item in bisected[0].split()
                       if "=" in item)
        t_free = float(bracket["t_free"])
        t_blocked = float(bracket["t_blocked"])
        samples = int(bracket["samples"])
        assert 0.0 <= t_free < t_blocked <= 1.0, bisected[0]
        # The site reported by `segment_blocked` IS the upper end of the
        # bracket (the code formats `highT`), so the two lines must agree on
        # it. A regression that reported a bisection midpoint here would make
        # the diagnostic point at a parameter the sampler never visited.
        assert t_blocked == first_blocked, (bisected[0], text)
        # Both stop conditions of the loop (interval <= 1e-4, or 24 halvings)
        # leave the bracket at most 1e-4 wide: 24 halvings shrink anything
        # <= 1 to <= 6e-8, so the iteration cap can never be the looser one.
        assert t_blocked - t_free <= 1e-4 + 1e-12, bisected[0]
        assert int(bracket["iterations"]) <= 24, bisected[0]
        assert samples >= 1, bisected[0]
        # The field must quote the mode that was actually in force (`sampleMode`,
        # not `validateMode`): this fixture runs the default kFast sampler, and
        # a regression that printed the validation tier here would send the
        # reader to the wrong half of the two-pass design.
        expected_mode = {core.CollisionMode.FAST: "fast",
                         core.CollisionMode.BALANCED: "balanced",
                         core.CollisionMode.PRECISE: "precise"}[
                             planner.settings().sample_mode]
        assert bracket["sample_mode"] == expected_mode, bisected[0]

    assert trajectory.warnings, "a blocked trajectory must carry a warning"
    assert any("collision_detected" in warning
               for warning in trajectory.warnings), list(trajectory.warnings)


def test_a_finer_configured_step_than_the_cap_allows_is_announced():
    """The sampling cap is reachable from a legal CONFIGURATION, not from geometry.

    `setSettings` only requires `jointSampleStepRad` to be finite and positive --
    there is deliberately no lower bound -- so `1e-5` is legal input. The sample
    count is then capped at 20000, which means a caller who configures a *finer*
    step to be safer silently receives a *coarser* grid than the default 0.05:
    that is the failure direction that punishes exactly the careful user. It has
    to be recorded, and it has to be recorded BEFORE any verdict, because the
    coarsening applies whether the segment turns out free or blocked.

    The numbers are checked against independent sources rather than against each
    other only:
      * `span_rad` is recomputed here from the two emitted waypoints, so it can
        disagree with the planner's own arithmetic;
      * `requested_steps` must equal `ceil(span_rad / configured_step_rad)`,
        which ties the three fields to one another;
      * `effective_step_rad` must equal `span_rad / cap`, which is what
        "truncated" means.
    A test that only parsed the string would pass with any numbers in it.
    """
    scene, target, poses, report, kinematics = blocked_setup()
    checker = collision_checker(scene)
    planner = make_planner(scene, report, kinematics=kinematics, checker=checker)
    settings = planner.settings()
    settings.enable_rrt_fallback = False
    CONFIGURED_STEP = 1e-5
    settings.joint_sample_step_rad = CONFIGURED_STEP
    planner.set_settings(settings)

    # Negative control on the SAME fixture: with the default step the label must
    # be absent, otherwise "always emitted" would also pass the assertions below.
    default_planner = make_planner(scene, report, kinematics=kinematics,
                                  checker=checker)
    default_settings = default_planner.settings()
    default_settings.enable_rrt_fallback = False
    default_planner.set_settings(default_settings)
    default_trajectory = default_planner.plan([target], poses, scene,
                                              core.RuleBasedPolicy())
    default_text = " ".join(" ".join(segment.diagnostics)
                            for segment in default_trajectory.segments)
    assert "joint_sampling_truncated" not in default_text, default_text

    trajectory = planner.plan([target], poses, scene, core.RuleBasedPolicy())
    segments = [segment for segment in trajectory.segments
                if any(entry.startswith("joint_sampling_truncated")
                       for entry in segment.diagnostics)]
    assert segments, [list(s.diagnostics) for s in trajectory.segments]
    segment = segments[0]
    # Recorded first: it describes the resolution of the check that follows, and
    # a blocked segment must not hide it behind the verdict.
    assert segment.diagnostics[0].startswith("joint_sampling_truncated"), (
        segment.diagnostics)
    fields = dict(item.split("=", 1)
                  for item in segment.diagnostics[0].split()
                  if "=" in item)

    # span_rad from an independent source: the emitted waypoints.
    from_q = np.array(trajectory.waypoints[segment.start_waypoint].q,
                      dtype=float)
    to_q = np.array(trajectory.waypoints[segment.end_waypoint].q, dtype=float)
    measured_span = float(np.max(np.abs(to_q - from_q)))
    assert float(fields["span_rad"]) == pytest.approx(measured_span, abs=1e-9)

    configured = float(fields["configured_step_rad"])
    cap = int(fields["cap"])
    requested = int(fields["requested_steps"])
    effective = float(fields["effective_step_rad"])
    assert configured == pytest.approx(CONFIGURED_STEP)
    assert cap == 20000
    assert requested == int(np.ceil(measured_span / CONFIGURED_STEP))
    assert requested > cap, "the fixture must actually exceed the cap"
    assert effective == pytest.approx(measured_span / cap, rel=1e-12)
    # The fail-open direction, stated as an assertion: the grid the caller got is
    # coarser than the one they asked for.
    assert effective > configured
    assert fields["driver"] == "joint", fields
    # No axis is enabled here, so the axis addendum must be absent rather than
    # printed as zeros (a zero span would read like a measured value).
    assert "axis_span=" not in segment.diagnostics[0], segment.diagnostics[0]


def test_a_free_segment_still_reports_the_truncated_resolution():
    """The regression that the "written before any verdict" rule exists for.

    A colliding segment at least fails loudly. A FREE segment carries no
    diagnostics at all, so a resolution that was silently coarsened there is
    invisible: the trajectory says `valid`, every segment says `collision_free`,
    and yet the check that produced those verdicts was 12x coarser than the
    operator configured. This is the one case where nobody would ever notice, so
    it gets its own test rather than riding on the blocked fixture.

    The scene has no collision triangles, which is why the whole thing is cheap
    (40k queries against an empty broadphase) and also why `valid` stays true:
    the truncation is a statement about resolution, never about the verdict.
    """
    kinematics = chain()
    poses = [kinematics.forward_kinematics(np.array(q, dtype=float))
             for q in (BLOCKED_Q_FROM, BLOCKED_Q_TO)]
    scene = core.Scene()
    report = fabricated_report([0, 1], poses, [1.0, 1.0], [1.0], 1.0)
    planner = make_planner(scene, report, kinematics=kinematics)
    settings = planner.settings()
    settings.joint_sample_step_rad = 1e-5
    planner.set_settings(settings)

    trajectory = planner.plan([toy_target()], poses, scene, core.RuleBasedPolicy())
    assert len(trajectory.segments) == 1
    segment = trajectory.segments[0]
    assert segment.collision_free is True
    # Exactly one entry: a free segment has nothing else to say, so the
    # truncation must be the whole diagnostic list, not one item among many.
    assert len(segment.diagnostics) == 1, list(segment.diagnostics)
    entry = segment.diagnostics[0]
    assert entry.startswith("joint_sampling_truncated: seg=0 "), entry
    fields = dict(item.split("=", 1) for item in entry.split() if "=" in item)
    assert float(fields["effective_step_rad"]) > float(
        fields["configured_step_rad"]), entry
    # Degraded resolution must not turn into a failed verdict, and the trajectory
    # stays valid -- with the E8 warning saying why `valid` is not a certificate
    # in a geometry-free scene.
    assert trajectory.valid is True, list(trajectory.warnings)
    assert any(warning.startswith("no_collision_geometry")
               for warning in trajectory.warnings), list(trajectory.warnings)


def test_an_unreachable_station_is_reported_and_dropped():
    """`ik_unreachable` is the last "reachable but never produced" label in §3.6.

    The reachable input is a pose outside the arm's workspace in a caller-supplied
    pose list. It is deliberately NOT the "put a box far away" detour: the label
    means "this pose has no inverse kinematics", so the fixture must be an
    unreachable POSE, otherwise the test would be exercising a different failure
    and could keep passing after this branch broke.

    The shipped CLI cannot produce this (its candidate poses are forward
    kinematics of a joint lattice, `scenario.py`), which is exactly why it needs
    a test: nothing on the CLI path would ever exercise it.

    It also extends the `cumulative[-1] == global_coverage` invariant (asserted on
    the golden path only, because that path never drops a station) to a DROPPED
    fixture. That invariant used to be declared global and verified on exactly one
    scenario where it could not fail -- the same "claimed as global, checked in
    one fixture" shape this project has been cleaning out.
    """
    kinematics = chain()
    reachable = kinematics.forward_kinematics(
        np.array(BLOCKED_Q_FROM, dtype=float))
    unreachable = core.Pose()
    # 20 m away: no IK branch reaches it from any of the three seeds.
    unreachable.position = [20000.0, 0.0, 0.0]
    unreachable.orientation = reachable.orientation

    poses = [reachable, unreachable]
    scene = core.Scene()
    report = fabricated_report([0, 1], poses, [1.0, 1.0], [1.0], 1.0)
    planner = make_planner(scene, report, kinematics=kinematics)
    trajectory = planner.plan([toy_target()], poses, scene, core.RuleBasedPolicy())

    dropped = [warning for warning in trajectory.warnings
               if warning.startswith("ik_unreachable")]
    assert len(dropped) == 1, list(trajectory.warnings)
    assert "candidate_pose_index=1" in dropped[0], dropped[0]
    # The station is REMOVED, not kept with a placeholder configuration: the
    # report promised two stations and the trajectory emits one.
    assert trajectory.measurement_station_count == 1
    assert len(trajectory.waypoints) == 1
    # §2 constraint 3/8: a trajectory that could not visit a report station is
    # never valid, and there is no segment left to blame -- so `valid == false`
    # here can only come from the drop.
    assert trajectory.valid is False
    assert trajectory.segments == []

    # The coverage claim must be RETRACTED, not merely invalidated. Before this
    # was fixed the trajectory said `global_coverage = 1.0` (the report's value,
    # adopted before the drop was known) while its own cumulative curve ended at
    # 0.5 -- a self-contradiction with no warning pointing at it. See the
    # coverage-retraction commit (`cause=station_dropped`).
    # 0.5 exactly: two stations of equal gain, one dropped, so the retraction is
    # `1.0 * alive/total`. Pinned rather than bounded by `< 1.0` because the
    # comment at the shortfall guard below quotes this value as the fixture that
    # proves "estimate below target but not proven => no `coverage_shortfall`".
    # A comment that quotes a number the test does not assert is the exact
    # drift this round is cleaning out.
    assert trajectory.global_coverage == pytest.approx(0.5, abs=1e-12)
    retracted = [warning for warning in trajectory.warnings
                 if warning.startswith("coverage_unverified")]
    assert len(retracted) == 1, list(trajectory.warnings)
    # The cause must be the DROP, not "the policy selected too few stations":
    # the policy did select both. Getting this wrong would send the reader to
    # the selection logic for a failure that happened during execution.
    assert "cause=station_dropped" in retracted[0], retracted[0]
    # How far the claim had to be withdrawn has to be readable off the line:
    # `dropped` vs `executed` is the arithmetic, not a sentence to reconstruct.
    assert "dropped=1" in retracted[0], retracted[0]
    assert "executed=1" in retracted[0], retracted[0]
    # A retracted figure is an ESTIMATE, and an estimate is not a verdict. This
    # fixture sits at 0.5 against a target of 1.0, so a naive `if (!coverageOk)`
    # shortfall guard would announce "proven insufficient" here on the strength
    # of a number nobody proved. The `coverageProven &&` on that guard is what
    # keeps it silent; see the comment there.
    assert not any(warning.startswith("coverage_shortfall")
                   for warning in trajectory.warnings), list(trajectory.warnings)
    # The invariant that holds everywhere else must hold HERE too. It only can
    # if the cumulative curve is normalised by the gain that actually executed:
    # dividing by the selected total caps the curve at 0.5 * global_coverage.
    assert [waypoint.cumulative_coverage for waypoint in trajectory.waypoints][-1] == (
        pytest.approx(trajectory.global_coverage, abs=1e-12))


# ---------------------------------------------------------------------------
# 5. Ordering quality: 2-opt <= nearest-neighbour start, Held-Karp <= 2-opt
# ---------------------------------------------------------------------------
def test_station_ordering_never_regresses():
    rng = np.random.default_rng(42)
    stations = rng.uniform(-500.0, 500.0, size=(8, 3))

    nearest = core.station_order(stations.tolist(), "nearest_neighbor+2opt")
    exact = core.station_order(stations.tolist(), "held_karp")
    baseline = nearest_neighbor_length(stations)

    assert sorted(nearest.order) == list(range(8))
    assert sorted(exact.order) == list(range(8))
    assert nearest.travel_mm <= baseline + 1e-9, (
        f"2-opt ({nearest.travel_mm:.3f}) is worse than its nearest-neighbour "
        f"start ({baseline:.3f})")
    assert exact.travel_mm <= nearest.travel_mm + 1e-9, (
        f"Held-Karp ({exact.travel_mm:.3f}) is worse than 2-opt "
        f"({nearest.travel_mm:.3f})")
    assert nearest.method == "nearest_neighbor+2opt"
    assert exact.method == "held_karp"

    # The reported length is the length of the reported order.
    points = [np.array(point, dtype=float) for point in stations.tolist()]
    assert core.station_path_length(points, exact.order) == pytest.approx(
        exact.travel_mm, abs=1e-9)
    assert core.station_path_length(points, nearest.order) == pytest.approx(
        nearest.travel_mm, abs=1e-9)

    # Determinism: same input -> identical order, run after run.
    assert core.station_order(stations.tolist(), "held_karp").order == exact.order
    assert (core.station_order(stations.tolist(), "nearest_neighbor+2opt").order
            == nearest.order)

    # "auto" dispatch: exact up to 10 stations, heuristic beyond that.
    small = stations[:6].tolist()
    assert core.station_order(small, "auto").method == "held_karp"
    large = rng.uniform(-500.0, 500.0, size=(12, 3)).tolist()
    assert core.station_order(large, "auto").method == "nearest_neighbor+2opt"
    auto_large = core.station_order(large, "auto")
    heuristic_large = core.station_order(large, "nearest_neighbor+2opt")
    assert auto_large.order == heuristic_large.order


def test_planner_uses_the_heuristic_when_exact_ordering_is_disabled():
    scene, target, poses, report = golden_scene()
    planner = make_planner(scene, report)
    settings = planner.settings()
    settings.use_exact_ordering = False
    planner.set_settings(settings)
    trajectory = planner.plan([target], poses, scene, core.RuleBasedPolicy())
    assert trajectory.ordering_method == "nearest_neighbor+2opt"
    assert trajectory.valid is True, list(trajectory.warnings)
    assert len(trajectory.segments) == len(trajectory.waypoints) - 1


def test_unknown_ordering_method_is_config_invalid():
    with pytest.raises(core.InspectRuntimeError) as excinfo:
        core.station_order([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], "bfs")
    assert error_code(excinfo) == "CONFIG_INVALID"
    details = error_details(excinfo)
    assert details["field"] == "ordering_method"
    assert details["value"] == "bfs"
    assert set(details["allowed"]) == {"auto", "held_karp",
                                       "nearest_neighbor+2opt"}


# ---------------------------------------------------------------------------
# 6. `valid` must require BOTH coverage and collision-freedom
# ---------------------------------------------------------------------------
def test_valid_requires_both_coverage_and_collision_free():
    kinematics = chain()
    poses = [kinematics.forward_kinematics(np.array(q, dtype=float))
             for q in (BLOCKED_Q_FROM, BLOCKED_Q_TO)]
    target = toy_target()

    # (a) coverage satisfied, one segment blocked -> invalid
    blocked_scene, _, blocked_poses, blocked_report, _ = blocked_setup()
    planner = make_planner(blocked_scene, blocked_report,
                           kinematics=kinematics,
                           checker=collision_checker(blocked_scene))
    # Isolate the collision-free-vs-coverage semantics from the L3 fallback.
    blocked_settings = planner.settings()
    blocked_settings.enable_rrt_fallback = False
    planner.set_settings(blocked_settings)
    blocked = planner.plan([target], blocked_poses, blocked_scene,
                           core.RuleBasedPolicy())
    assert blocked.global_coverage >= 1.0 - 1e-12
    assert any(not segment.collision_free for segment in blocked.segments)
    assert blocked.valid is False

    # (b) all segments free, coverage below target -> invalid
    clean_scene = core.Scene()
    shortfall_report = fabricated_report([0, 1], poses, [1.0, 1.0], [0.5], 0.5)
    planner = make_planner(clean_scene, shortfall_report,
                           target_coverage=1.0,
                           kinematics=kinematics,
                           checker=collision_checker(clean_scene))
    shortfall = planner.plan([target], poses, clean_scene,
                             core.RuleBasedPolicy())
    assert shortfall.segments, "the shortfall case still produces segments"
    assert all(segment.collision_free for segment in shortfall.segments)
    assert shortfall.global_coverage < 1.0
    assert shortfall.valid is False
    assert any("coverage_shortfall" in warning
               for warning in shortfall.warnings), list(shortfall.warnings)

    # (c) same scene, target relaxed to the achieved coverage -> valid
    planner = make_planner(clean_scene, shortfall_report,
                           target_coverage=0.5,
                           kinematics=kinematics,
                           checker=collision_checker(clean_scene))
    relaxed = planner.plan([target], poses, clean_scene,
                           core.RuleBasedPolicy())
    assert all(segment.collision_free for segment in relaxed.segments)
    assert relaxed.valid is True, list(relaxed.warnings)


# ---------------------------------------------------------------------------
# 7. Policy plumbing (D6): the rule policy is auditable and replaceable
# ---------------------------------------------------------------------------
def test_rule_based_policy_trace_records_every_decision():
    scene, target, poses, report = golden_scene()
    planner = make_planner(scene, report)
    policy = core.RuleBasedPolicy()
    assert policy.trace_size() == 0

    trajectory = planner.plan([target], poses, scene, policy)
    records = json.loads(policy.trace_json())

    assert len(records) == trajectory.measurement_station_count
    assert policy.trace_size() == len(records)
    for index, record in enumerate(records):
        assert record["step_index"] == index
        assert record["candidate_pose_index"] in report.selected_pose_indices
        assert record["gain"] > 0.0
        assert record["reward"] > 0.0
        assert record["coverage_after"] >= record["coverage_before"]
    assert records[-1]["coverage_after"] == pytest.approx(1.0, abs=1e-9)

    # The trace is a diagnostic, not planner state: resetting it changes nothing.
    policy.reset_trace()
    assert policy.trace_size() == 0
    second = planner.plan([target], poses, scene, policy)
    assert second.to_json() == trajectory.to_json()


class _FirstCandidatePolicy(core.PlannerPolicy):
    """Test stub: always takes the lowest-index remaining candidate."""

    def __init__(self) -> None:
        super().__init__()
        self.decisions: list[int] = []

    def observe(self, ctx):
        state = core.PlannerState()
        state.remaining_candidate_indices = list(ctx.remaining_candidates)
        state.candidate_gains = list(ctx.remaining_gains)
        state.candidate_travel_mm = list(ctx.remaining_travel_mm)
        state.step_index = ctx.step_index
        state.travel_so_far_mm = ctx.travel_so_far_mm
        return state

    def decide(self, state):
        action = core.PlannerAction()
        if state.remaining_candidate_indices:
            action.candidate_pose_index = state.remaining_candidate_indices[0]
        return action

    def reward(self, state, action, next_state):
        self.decisions.append(action.candidate_pose_index)
        return 1.0


def test_python_policy_can_replace_the_rule_policy():
    scene = core.Scene()
    kinematics = chain()
    poses = [kinematics.forward_kinematics(np.array(q, dtype=float))
             for q in (BLOCKED_Q_FROM, BLOCKED_Q_TO)]
    report = fabricated_report([0, 1], poses, [1.0, 1.0], [1.0], 1.0)
    planner = make_planner(scene, report, kinematics=kinematics)
    target = toy_target()

    policy = _FirstCandidatePolicy()
    trajectory = planner.plan([target], poses, scene, policy)
    assert policy.decisions == [0, 1]
    assert trajectory.measurement_station_count == 2
    assert trajectory.valid is True, list(trajectory.warnings)

    # A policy that stops immediately yields an empty, invalid trajectory but
    # never a silently successful one.
    class _StopPolicy(_FirstCandidatePolicy):
        def decide(self, state):
            return core.PlannerAction()  # candidate_pose_index == -1 -> stop

    stopped = planner.plan([target], poses, scene, _StopPolicy())
    assert stopped.waypoints == []
    assert stopped.segments == []
    assert stopped.measurement_station_count == 0
    assert stopped.valid is False
    assert any("no_station_selected" in warning
               for warning in stopped.warnings), list(stopped.warnings)
    # `policy_stopped_early` is a DIFFERENT fact from `no_station_selected`, and
    # the two must not be collapsed: "nothing was selected" is true whenever the
    # outcome is empty, while "the policy returned -1 with candidates left" says
    # why. Here two report stations remain untouched when `decide` answers -1 at
    # step 0, so the label has to be there -- otherwise a reader who sees an
    # empty trajectory cannot tell "the scene had nothing to measure" from "the
    # policy declined", which are opposite next steps.
    assert any("policy_stopped_early" in warning
               for warning in stopped.warnings), list(stopped.warnings)
    # Design 03 §2 constraint 8: zero measurement stations is the state in which
    # `allSegmentsFree` is vacuously true (no segments), so `valid` would fall
    # through as true without a dedicated gate. The gate is a warning, and it
    # must fire even when `valid` is already false for another reason -- the
    # warning is what tells the operator the trajectory measured nothing.
    assert any("no_measurement_station" in warning
               for warning in stopped.warnings), list(stopped.warnings)

    # A policy returning something outside the remaining set is a contract
    # violation, not something the planner silently repairs.
    class _BadPolicy(_FirstCandidatePolicy):
        def decide(self, state):
            action = core.PlannerAction()
            action.candidate_pose_index = 99
            return action

    with pytest.raises(core.InspectRuntimeError) as excinfo:
        planner.plan([target], poses, scene, _BadPolicy())
    assert error_code(excinfo) == "CONFIG_INVALID"
    details = error_details(excinfo)
    assert details["field"] == "PlannerPolicy.decide"
    assert details["candidate_pose_index"] == 99


# ---------------------------------------------------------------------------
# 8. Settings / dependency validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("attribute", "value", "field"),
    [
        ("target_coverage", 0.0, "planner.target_coverage"),
        ("target_coverage", 1.5, "planner.target_coverage"),
        ("joint_sample_step_rad", 0.0, "planner.joint_sample_step_rad"),
        ("joint_sample_step_rad", -0.1, "planner.joint_sample_step_rad"),
    ],
)
def test_settings_reject_out_of_range_values(attribute, value, field):
    scene = core.Scene()
    planner = core.Planner(scene)
    settings = core.PlannerSettings()
    setattr(settings, attribute, value)
    with pytest.raises(core.InspectRuntimeError) as excinfo:
        planner.set_settings(settings)
    assert error_code(excinfo) == "CONFIG_INVALID"
    assert error_details(excinfo)["field"] == field


def test_settings_reject_unknown_collision_mode():
    planner = core.Planner(core.Scene())
    settings = core.PlannerSettings()
    settings.sample_mode = core.CollisionMode(999)
    with pytest.raises(core.InspectRuntimeError) as excinfo:
        planner.set_settings(settings)
    assert error_code(excinfo) == "CONFIG_INVALID"
    details = error_details(excinfo)
    assert details["field"] == "planner.sample_mode"
    assert details["mode"] == 999


def test_plan_rejects_missing_dependencies_with_config_invalid():
    scene = core.Scene()
    kinematics = chain()
    poses = [kinematics.forward_kinematics(np.array(q, dtype=float))
             for q in (BLOCKED_Q_FROM, BLOCKED_Q_TO)]
    report = fabricated_report([0, 1], poses, [1.0, 1.0], [1.0], 1.0)
    target = toy_target()

    # (a) no kinematic chain
    planner = core.Planner(scene)
    planner.set_coverage_report(report)
    planner.set_link_radii_mm([70.0, 65.0, 55.0, 45.0, 38.0, 32.0, 30.0])
    with pytest.raises(core.InspectRuntimeError) as excinfo:
        planner.plan([target], poses, scene, core.RuleBasedPolicy())
    assert error_code(excinfo) == "CONFIG_INVALID"
    assert error_details(excinfo)["field"] == "kinematics"

    # (b) no coverage report
    planner = core.Planner(scene)
    planner.set_kinematics(kinematics)
    planner.set_link_radii_mm([70.0, 65.0, 55.0, 45.0, 38.0, 32.0, 30.0])
    with pytest.raises(core.InspectRuntimeError) as excinfo:
        planner.plan([target], poses, scene, core.RuleBasedPolicy())
    assert error_code(excinfo) == "CONFIG_INVALID"
    assert error_details(excinfo)["field"] == "coverage_report"

    # (c) collision checking required but no radii configured: refusing is the
    #     whole point (skipping would make `valid` meaningless).
    planner = core.Planner(scene)
    planner.set_kinematics(kinematics)
    planner.set_coverage_report(report)
    assert planner.collision_configured() is False
    with pytest.raises(core.InspectRuntimeError) as excinfo:
        planner.plan([target], poses, scene, core.RuleBasedPolicy())
    assert error_code(excinfo) == "CONFIG_INVALID"
    assert error_details(excinfo)["field"] == "collision.link_radii_mm"

    # (d) the opt-out is explicit and recorded at BOTH levels: the segment keeps
    #     its own `collision_check_disabled_by_settings` trace (design 02), and the
    #     trajectory carries an aggregate warning so a report reader who only sees
    #     `valid=true` is not misled into treating it as a certificate (E6).
    planner = core.Planner(scene)
    planner.set_kinematics(kinematics)
    planner.set_coverage_report(report)
    settings = core.PlannerSettings()
    settings.target_coverage = 1.0
    settings.require_collision_free = False
    planner.set_settings(settings)
    unchecked = planner.plan([target], poses, scene, core.RuleBasedPolicy())
    assert unchecked.segments
    assert all(segment.collision_free for segment in unchecked.segments)
    assert any("collision_check_disabled_by_settings" in line
               for segment in unchecked.segments
               for line in segment.diagnostics)
    # The aggregate must exist even though every segment looks free: that is
    # exactly the case where `valid=true` is vacuous.
    assert unchecked.valid is True
    assert any(line.startswith("collision_check_disabled:")
               for line in unchecked.warnings), unchecked.warnings
    # And the opt-out must not have started issuing queries behind our back.
    assert unchecked.collision_query_count == 0


def test_plan_rejects_a_report_that_references_unknown_poses():
    scene = core.Scene()
    kinematics = chain()
    poses = [kinematics.forward_kinematics(np.array(BLOCKED_Q_FROM, dtype=float))]
    report = core.CoverageReport()
    report.selected_pose_indices = [0, 7]  # 7 does not exist in `poses`
    report.selected_poses = [poses[0]]
    report.per_pose_gain = [1.0, 1.0]
    report.per_target_coverage = [1.0]
    report.global_coverage = 1.0
    planner = make_planner(scene, report, kinematics=kinematics)
    with pytest.raises(core.InspectRuntimeError) as excinfo:
        planner.plan([toy_target()], poses, scene, core.RuleBasedPolicy())
    assert error_code(excinfo) == "CONFIG_INVALID"
    details = error_details(excinfo)
    assert details["field"] == "coverage.selected_pose_indices"
    assert details["index"] == 7
    assert details["pose_count"] == 1


def test_empty_report_yields_an_invalid_but_well_formed_trajectory():
    scene = core.Scene()
    kinematics = chain()
    poses = [kinematics.forward_kinematics(np.array(BLOCKED_Q_FROM, dtype=float))]
    report = fabricated_report([], poses, [], [1.0], 0.0)
    planner = make_planner(scene, report, kinematics=kinematics)
    trajectory = planner.plan([toy_target()], poses, scene,
                              core.RuleBasedPolicy())
    assert trajectory.waypoints == []
    assert trajectory.segments == []
    assert trajectory.measurement_station_count == 0
    assert trajectory.ordering_method == "none"
    assert trajectory.valid is False
    assert trajectory.total_travel_mm == 0.0
    payload = json.loads(trajectory.to_json())
    assert payload["waypoints"] == []
    assert payload["segments"] == []


# ---------------------------------------------------------------------------
# 9. Fidelity layering is wired the way design 03 §4 requires
# ---------------------------------------------------------------------------
def test_default_modes_keep_precise_out_of_the_sampling_loop():
    settings = core.PlannerSettings()
    assert settings.sample_mode == core.CollisionMode.FAST
    assert settings.validate_mode == core.CollisionMode.PRECISE
    assert settings.joint_sample_step_rad == pytest.approx(0.05)
    assert settings.use_exact_ordering is True
    assert settings.require_collision_free is True

    # "Precise stays out of the sampling loop" is a claim about *where the
    # queries happen*, so it is asserted on the per-call-site counters. Reading
    # it off the settings would only restate the defaults above and could never
    # fail.  Contract: design 03 §3 item 8 --
    #   queries_by_mode[kFast] == sample_pass_queries
    #   queries_by_mode[kPrecise] == validate_pass_queries
    scene, target, poses, _ = golden_scene()
    # This assertion is about query placement on a SEGMENT. The radiometric
    # default can cover the grid in one station (no segment), so pin the
    # historical three-station selection with a hand-shaped report.
    report = fabricated_report([22, 16, 17], poses,
                               [1.0, 1.0, 1.0], [1.0], 1.0)
    default = make_planner(scene, report)
    default_trajectory = default.plan([target], poses, scene,
                                      core.RuleBasedPolicy())
    assert default_trajectory.valid is True, list(default_trajectory.warnings)
    timing = default.last_timing()
    modes = timing["queries_by_mode"]
    assert timing["collision_query_calls"] == sum(modes)
    assert timing["sample_pass_queries"] > 0
    assert timing["validate_pass_queries"] > 0, (
        "no precise query was issued; the equality below would be vacuous")
    assert modes[0] == timing["sample_pass_queries"], timing
    assert modes[2] == timing["validate_pass_queries"], timing
    assert modes[1] == 0, timing

    # Move the sampling tier to BALANCED.  If the counters are attributed at the
    # call site, every sampling query must move to index 1 and kFast must drop
    # to zero; a counter back-filled from the settings would keep reporting the
    # old tier.
    relocated = make_planner(scene, report)
    relocated_settings = relocated.settings()
    relocated_settings.sample_mode = core.CollisionMode.BALANCED
    relocated.set_settings(relocated_settings)
    relocated_trajectory = relocated.plan([target], poses, scene,
                                         core.RuleBasedPolicy())
    assert relocated_trajectory.valid is True, list(relocated_trajectory.warnings)
    moved = relocated.last_timing()
    moved_modes = moved["queries_by_mode"]
    assert moved["sample_pass_queries"] > 0
    assert moved_modes[1] == moved["sample_pass_queries"], moved
    assert moved_modes[2] == moved["validate_pass_queries"], moved
    assert moved_modes[0] == 0, moved

    # A smaller joint step samples more configurations and therefore issues more
    # collision queries (that is what bounds the CCD step in T04-2b).
    coarse = make_planner(scene, report)
    coarse_settings = coarse.settings()
    coarse_settings.joint_sample_step_rad = 0.20
    coarse.set_settings(coarse_settings)
    coarse_trajectory = coarse.plan([target], poses, scene,
                                    core.RuleBasedPolicy())

    fine = make_planner(scene, report)
    fine_settings = fine.settings()
    fine_settings.joint_sample_step_rad = 0.02
    fine.set_settings(fine_settings)
    fine_trajectory = fine.plan([target], poses, scene, core.RuleBasedPolicy())

    assert fine_trajectory.collision_query_count > \
        coarse_trajectory.collision_query_count
    for segment in fine_trajectory.segments:
        assert segment.collision_free is True
    assert fine_trajectory.valid is True


# ---------------------------------------------------------------------------
# 10. T04-2b: L3 fallback (bidirectional RRT-Connect + shortcut + revalidate)
# ---------------------------------------------------------------------------
def _fallback_planner(scene, report, kinematics, *, fallback=True,
                      max_iterations=5000, shortcut=200, seed=42):
    """Planner wired with the L3 fallback settings for the detour scenarios."""
    planner = make_planner(scene, report, kinematics=kinematics,
                           checker=collision_checker(scene))
    settings = planner.settings()
    settings.enable_rrt_fallback = fallback
    settings.rrt_max_iterations = max_iterations
    settings.shortcut_iterations = shortcut
    settings.seed = seed
    planner.set_settings(settings)
    return planner


def test_t04_2b_settings_defaults_match_the_contract():
    settings = core.PlannerSettings()
    assert settings.enable_rrt_fallback is True
    assert settings.rrt_max_iterations == 5000
    assert settings.rrt_step_rad == pytest.approx(0.15)
    assert settings.rrt_goal_bias == pytest.approx(0.05)
    assert settings.rrt_connect_tol_rad == pytest.approx(0.05)
    assert settings.shortcut_iterations == 200


@pytest.mark.parametrize(
    ("attribute", "value", "field"),
    [
        ("rrt_max_iterations", -1, "planner.rrt_max_iterations"),
        ("rrt_step_rad", 0.0, "planner.rrt_step_rad"),
        ("rrt_step_rad", -0.1, "planner.rrt_step_rad"),
        ("rrt_goal_bias", -0.01, "planner.rrt_goal_bias"),
        ("rrt_goal_bias", 1.5, "planner.rrt_goal_bias"),
        ("rrt_connect_tol_rad", 0.0, "planner.rrt_connect_tol_rad"),
        ("shortcut_iterations", -1, "planner.shortcut_iterations"),
    ],
)
def test_t04_2b_settings_validation(attribute, value, field):
    planner = core.Planner(core.Scene())
    settings = core.PlannerSettings()
    setattr(settings, attribute, value)
    with pytest.raises(core.InspectRuntimeError) as excinfo:
        planner.set_settings(settings)
    assert error_code(excinfo) == "CONFIG_INVALID"
    assert error_details(excinfo)["field"] == field


def test_t04_2b_detour_is_found_and_marked_as_fallback():
    scene, target, poses, report, kinematics = blocked_setup()
    planner = _fallback_planner(scene, report, kinematics)
    trajectory = planner.plan([target], poses, scene, core.RuleBasedPolicy())
    timing = planner.last_timing()

    # (1) the straight line was blocked, yet a detour exists -> valid, all free.
    assert trajectory.valid is True, list(trajectory.warnings)
    assert trajectory.measurement_station_count == 2
    assert trajectory.segments
    assert all(segment.collision_free for segment in trajectory.segments)
    assert len(trajectory.segments) == len(trajectory.waypoints) - 1

    # The replacement is marked, so "valid" proves the fallback really ran (the
    # straight line could not have become free by accident).
    fallback = [index for index, segment in enumerate(trajectory.segments)
                if segment.requires_rrt_fallback]
    assert fallback, "the fallback path must be marked requires_rrt_fallback"
    assert fallback == list(range(fallback[0], fallback[-1] + 1)), (
        "the replaced original segment must expand into a contiguous run")

    assert timing["rrt_segments"] == 1
    assert timing["rrt_iterations"] > 0

    # Transition waypoints are well formed (contract §2 features + task brief).
    transitions = [index for index, wp in enumerate(trajectory.waypoints)
                   if not wp.is_measurement]
    assert transitions, "RRT replacement must insert transition waypoints"
    previous_coverage = trajectory.waypoints[0].cumulative_coverage
    for index in transitions:
        wp = trajectory.waypoints[index]
        assert wp.source_pose_index == -1
        assert wp.coverage_gain == 0.0
        assert len(wp.q) == kinematics.dof()
        assert np.allclose(pose_matrix(wp.sensor_pose),
                           pose_matrix(kinematics.forward_kinematics(
                               np.array(wp.q, dtype=float))), atol=1e-9)
        assert wp.cumulative_coverage == pytest.approx(previous_coverage)
    # The default planner records the deferred continuous-proof boundary while
    # preserving sampled feasibility.
    assert any("collision_proof_partial" in warning
               for warning in trajectory.warnings)


GOLDEN_PAYLOAD_PATH = Path(__file__).resolve().parent / "data" / "golden_trajectory.json"

#: Fields that record effort rather than geometry. They are compared by value,
#: not folded into the structural equality: a query-count change and a
#: waypoint change are different events and must produce different diffs.
EFFORT_FIELDS = ("collision_query_count", "ik_solve_count")


def test_golden_trajectory_matches_the_stored_payload():
    """E5: store the payload, not just the hash (f75a4ba's lesson).

    A bare sha256 tells you "something moved"; it cannot tell you what. QA hit
    exactly that on the detour scenario: travel/segments/iterations matched to 13
    digits while the hash moved on a single `collision_query_count`, and nobody
    could prove which key changed because only the old hash had been kept.
    """
    stored = json.loads(GOLDEN_PAYLOAD_PATH.read_text(encoding="utf-8"))

    scene, target, poses, report = golden_scene()
    planner = make_planner(scene, report)
    payload = json.loads(
        planner.plan([target], poses, scene, core.RuleBasedPolicy()).to_json())

    def structural(document: dict) -> dict:
        return {key: value for key, value in document.items()
                if key not in EFFORT_FIELDS}

    assert structural(payload) == structural(stored)

    # Effort fields are asserted explicitly, so a change is visible as itself.
    # P0-c's radiometric selection needs one station instead of the old three.
    assert payload["collision_query_count"] == stored["collision_query_count"] == 1
    assert payload["ik_solve_count"] == stored["ik_solve_count"] == 1


def test_t04_2b_fallback_is_deterministic():
    scene, target, poses, report, kinematics = blocked_setup()

    def digest() -> str:
        planner = _fallback_planner(scene, report, kinematics)
        trajectory = planner.plan([target], poses, scene,
                                  core.RuleBasedPolicy())
        assert trajectory.valid is True, list(trajectory.warnings)
        return hashlib.sha256(trajectory.to_json().encode("utf-8")).hexdigest()

    assert digest() == digest()


def test_t04_2b_exhaustion_fails_explicitly():
    scene, target, poses, report, kinematics = blocked_setup()
    # A one-iteration budget guarantees exhaustion; the detour (found with the
    # default budget) is unreachable in a single step.
    planner = _fallback_planner(scene, report, kinematics, max_iterations=1)
    trajectory = planner.plan([target], poses, scene, core.RuleBasedPolicy())
    timing = planner.last_timing()

    assert trajectory.valid is False
    assert timing["rrt_segments"] == 0
    blocked = [segment for segment in trajectory.segments
               if not segment.collision_free]
    assert blocked, "exhaustion must leave an explicit blocked segment"
    text = " ".join(" ".join(segment.diagnostics) for segment in blocked)
    assert "rrt_exhausted@seg=" in text, text
    assert any("collision_detected" in warning
               for warning in trajectory.warnings), list(trajectory.warnings)


def test_t04_2b_shortcut_never_worsens_travel():
    scene, target, poses, report, kinematics = blocked_setup()

    def plan_with(shortcut: int):
        planner = _fallback_planner(scene, report, kinematics,
                                    shortcut=shortcut)
        return planner.plan([target], poses, scene, core.RuleBasedPolicy())

    unsmoothed = plan_with(0)
    smoothed = plan_with(200)

    assert unsmoothed.valid is True, list(unsmoothed.warnings)
    assert smoothed.valid is True, list(smoothed.warnings)
    # Removing waypoints can only shorten the Cartesian polyline (triangle
    # inequality), so smoothing must never increase travel.
    assert smoothed.total_travel_mm <= unsmoothed.total_travel_mm + 1e-9, (
        f"smoothed travel {smoothed.total_travel_mm:.3f} exceeds unsmoothed "
        f"{unsmoothed.total_travel_mm:.3f}")
    assert len(smoothed.waypoints) <= len(unsmoothed.waypoints)


def test_t04_2b_timing_counts_are_per_call_site():
    scene, target, poses, report, kinematics = blocked_setup()
    planner = _fallback_planner(scene, report, kinematics)
    trajectory = planner.plan([target], poses, scene, core.RuleBasedPolicy())
    timing = planner.last_timing()

    modes = timing["queries_by_mode"]
    assert timing["collision_query_calls"] > 0
    assert timing["fk_capsule_calls"] == timing["collision_query_calls"]
    assert timing["collision_query_calls"] == sum(modes)
    # Sampling (including the RRT internals and shortcut edges) uses kFast only;
    # terminal validation uses kPrecise only.
    assert modes[0] == timing["sample_pass_queries"], timing
    assert modes[2] == timing["validate_pass_queries"], timing
    assert timing["rrt_iterations"] > 0
    assert timing["rrt_segments"] == 1
    assert trajectory.collision_query_count == timing["collision_query_calls"]


def test_zero_gain_report_stations_are_replayed_to_keep_coverage_proven():
    """A greedy policy skips zero-gain stations, but the report still scores them.

    Design 03 §2 constraint 7: the report's globalCoverage certifies a
    trajectory only when every scored station runs. The planner must therefore
    replay those stations as certificate visits instead of silently retracting
    the coverage proof (the old `selection_not_superset` path).
    """
    kinematics = chain()
    qs = CANDIDATE_QS[:3]
    poses = [kinematics.forward_kinematics(np.array(q, dtype=float)) for q in qs]
    report = fabricated_report([0, 1, 2], poses, [1.0, 0.0, 0.0], [1.0], 1.0)
    planner = make_planner(core.Scene(), report, kinematics=kinematics)

    trajectory = planner.plan([toy_target()], poses, core.Scene(), core.RuleBasedPolicy())
    assert trajectory.measurement_station_count == 3
    assert any("coverage_certificate_stations_appended: count=2" in item
               for item in trajectory.warnings)
    assert not any("coverage_unverified" in item for item in trajectory.warnings)
    assert trajectory.global_coverage == pytest.approx(1.0)
    assert trajectory.valid is True


def test_a_policy_declining_positive_gain_stations_still_loses_the_proof():
    """Certificate replay is not a repair for a real policy refusal."""
    kinematics = chain()
    qs = CANDIDATE_QS[:2]
    poses = [kinematics.forward_kinematics(np.array(q, dtype=float)) for q in qs]
    report = fabricated_report([0, 1], poses, [1.0, 1.0], [1.0], 1.0)
    planner = make_planner(core.Scene(), report, kinematics=kinematics)

    class _StopPolicy(core.PlannerPolicy):
        def observe(self, ctx):
            state = core.PlannerState()
            state.remaining_candidate_indices = list(ctx.remaining_candidates)
            state.candidate_gains = list(ctx.remaining_gains)
            return state

        def decide(self, _state):
            return core.PlannerAction()  # decline every candidate

        def reward(self, _state, _action, _next_state):
            return 0.0

    trajectory = planner.plan([toy_target()], poses, core.Scene(), _StopPolicy())
    assert any("coverage_unverified: cause=selection_not_superset" in item
               for item in trajectory.warnings)
    assert not any("coverage_certificate_stations_appended" in item
                   for item in trajectory.warnings)
    assert trajectory.valid is False
