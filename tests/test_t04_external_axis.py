# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T04-2c external axis discretisation tests.

Run from the repository root:
    python -m pytest tests/test_t04_external_axis.py -v

Coverage of the seven acceptance items in docs/design/03 §6.4:

    1. test_axis_free_trajectory_matches_the_t04_2b_baseline
       (byte identity once `external_axis_values: []` is stripped from the JSON;
        the SHA256 is the one frozen in the design change log)
    2. test_rotary_table_makes_a_blocked_station_reachable
    3. test_axis_values_stay_inside_the_limits
    4. test_extended_segment_sampling_grows_with_the_axis_span
    5. test_carried_object_axis_is_rejected_with_the_axis_id
    6. test_grid_overflow_is_rejected_instead_of_widening_the_step
    7. test_external_axis_trajectory_is_byte_identical_across_runs

Plus the structural checks the contract states in §6.1/§6.3:
    * `sensor_pose == applyExternalAxes(forwardKinematics(q), values)` and the
      axis values never enter `q`
      (test_axis_motion_is_layered_on_top_of_the_flange)
    * a blocked extended segment goes through the extended RRT-Connect fallback
      (test_blocked_extended_segment_uses_the_extended_rrt_fallback)
    * `enableExternalAxisSearch = false` pins every axis at `limitMin`
      (test_search_disabled_pins_the_axis_at_limit_min)

The scenes here are built from `simulation_assumptions` in configs/robot.json
(the same golden kinematics the rest of T04 uses) plus one rotary table. Nothing
is hard-coded to a robot model.
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest

import inspect_core as core

from proof_keys import PRE_PROOF_SHA256, strip_proof_keys

from test_t04_planner import (  # noqa: I001  (test helpers live next to us)
    ROBOT,
    box,
    error_code,
    error_details,
    fabricated_report,
    golden_scene,
    make_planner,
    toy_target,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Table rotation used to *construct* the candidate poses. The poses themselves
#: are plain Cartesian poses; the rotation only makes the reachability of the
#: joint solution depend on the table angle (see `probe` below).
V_REF = math.pi / 4.0

#: Deliberately tight wrist limit: a station built with a 45 deg table rotation
#: cannot be reached with the table at 0, because that would need joint 6 at
#: 0.785 rad. It becomes reachable once the table carries part of the rotation.
Q5_LIMIT = 0.5

#: Rotary grid: 15 deg steps over [0, 90 deg] -> 7 points (0, 15, ..., 90).
ROTARY_STEP = 0.2618
ROTARY_LIMIT_MAX = 1.5707963267948966

#: Two wrist configurations that differ ONLY in joint 6 (by 0.3 rad), so the two
#: stations stay 15 mm apart in Cartesian space. Station 0 ends up needing the
#: table at 30 deg, station 1 is reachable with the table at 0 -> the single
#: segment genuinely has different axis values at its two ends.
Q_FIRST = [0.3, 1.3, -1.0, 0.0, 1.2, 0.0]
Q_SECOND = [0.35, 1.32, -1.02, 0.0, 1.22, -0.3]

#: Far-apart pair used by the fallback test: same joint-6 trick, 200 mm apart.
Q_FAR = [1.1, 1.5, -1.3, 0.0, 1.4, -0.3]

LINK_RADII = [70.0, 65.0, 55.0, 45.0, 38.0, 32.0, 30.0]

#: SHA256 of the golden trajectory JSON without the T04-2c key
#: (docs/design/03 §7, 2026-11-28 "黄金轨迹基线更新").
BASELINE_SHA256 = (
    "7fa01976b32d1c2ea920bdacc2d13421785c428f56b4f2296f055335854eca71")
#: T06 P0-a3 added two CoverageReport keys, P0-b added three more, P0-c
#: flipped the default to radiometric, and P2 redefined standoffDeviationMm as
#: the signed median of (actual standoff - working distance) over ray hits.
#: BASELINE_SHA256 / P0B_SHA256 are historical stages for the attribution table
#: in docs/design/03; after P0-c the five keys carry NEW VALUES, so
#: "strip keys -> old baseline" is no longer true. Stripping the five current
#: keys must still return P0C_STRIPPED_SHA256.
A3_KEYS = ('"footprintBasis":"kSceneSurface",',
           '"standoffDeviationMm":45.1911235421901,')
P0B_KEYS = (
    '"imagingDiagnostic":"radiometric",',
    '"per_point_best_sigma_mm":[0.004272799955462896,0.0033473258462562053,'
    '0.004895021938237843,0.004765722282876934,0.003427050054518451,'
    '0.003757653630711721,0.0055140615655534225,0.0037416693236062646,'
    '0.003390809285629659],',
    '"per_point_worst_failure":[18,18,18,18,18,18,18,18,18],')
REPORT_KEYS = A3_KEYS + P0B_KEYS
P0B_SHA256 = (
    "733889646008c358afd326f016a3a98a6f87393a5d04e9f0400e278c9d2e1501")
P0C_STRIPPED_SHA256 = (
    "748b3a6a077955f95884d0f8b6c7cba20a0298e6e2a5638aa705900c48e64b88")
#: 17-key trajectory (proof bookkeeping appended). Strip with
#: proof_keys.strip_proof_keys to recover PRE_PROOF_SHA256.
CURRENT_SHA256 = (
    "5f342cfa7475960307d98e3870ea650647c920a51432b2bba08985ec95cf1e0a")
AXIS_KEY = "external_axis_values"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def rotary_chain(carried_object: bool = False,
                 joint6_limit: float = Q5_LIMIT) -> core.KinematicChain:
    """Golden kinematics + one enabled rotary table (carrying the arm)."""
    chain = core.KinematicChain.from_simulation_config(ROBOT)
    axis = core.ExternalAxisSpec()
    axis.id = "table_rotary"
    axis.kind = core.AxisKind.ROTATIONAL
    axis.limit_min = 0.0
    axis.limit_max = ROTARY_LIMIT_MAX
    axis.enabled = True
    axis.carried_object = carried_object
    chain.add_external_axis(axis)
    chain.set_joint_limits(
        [-math.pi, -2.5, -2.5, -math.pi, -2.0, -joint6_limit],
        [math.pi, 2.5, 2.5, math.pi, 2.0, joint6_limit])
    return chain


def station_pose(chain: core.KinematicChain, q) -> core.Pose:
    """Candidate pose as T03 would emit it: FK(q) with the table at V_REF."""
    return chain.apply_external_axes(
        chain.forward_kinematics(np.array(q, dtype=float)), [V_REF])


def axis_transform(chain: core.KinematicChain, value: float) -> np.ndarray:
    """A(v) = applyExternalAxes(identity, [v]) as a 4x4 matrix."""
    return np.array(core.pose_matrix(chain.apply_external_axes(core.Pose(), [value])),
                    dtype=float)


def pose_matrix(pose: core.Pose) -> np.ndarray:
    return np.array(core.pose_matrix(pose), dtype=float)


def reachable(chain: core.KinematicChain, pose: core.Pose,
              axis_value: float) -> bool:
    """Independent re-implementation of the planner's station feasibility test.

    Deliberately written against the public API only: the IK target is
    `pose * A(v)^-1`, the solution must respect the joint limits, and FK must
    reproduce the target. Used to assert the *premise* of item 2 (the station is
    genuinely unreachable at `limitMin`) instead of assuming it.
    """
    target = pose_matrix(pose) @ np.linalg.inv(axis_transform(chain, axis_value))
    seeds = [np.zeros(6), np.array([0.3, -0.3, 0.3, 0.0, 0.3, 0.0]),
             np.array([0.6, 0.9, -0.5, 0.0, 1.0, 0.0])]
    for seed in seeds:
        solution = chain.inverse_kinematics(core.pose_from_matrix(target.tolist()),
                                            seed)
        if solution is None:
            continue
        solution = np.array(solution, dtype=float)
        if not chain.within_limits(solution):
            continue
        achieved = pose_matrix(chain.forward_kinematics(solution))
        if np.linalg.norm(achieved[:3, 3] - target[:3, 3]) > 1e-3:
            continue
        return True
    return False


def axis_settings(chain: core.KinematicChain | None = None) -> core.PlannerSettings:
    """Settings used by the axis scenarios.

    `joint_sample_step_rad = 0.5` is deliberately coarser than the 0.3 rad joint
    difference between the two stations, so the *axis* span is what drives the
    extended sample count. That is what makes item 4 falsifiable.
    """
    settings = core.PlannerSettings()
    settings.target_coverage = 1.0
    settings.seed = 42
    settings.joint_sample_step_rad = 0.5
    return settings


def axis_planner(scene: core.Scene, report: core.CoverageReport,
                 chain: core.KinematicChain,
                 settings: core.PlannerSettings | None = None) -> core.Planner:
    planner = core.Planner(scene)
    planner.set_kinematics(chain)
    planner.set_coverage_report(report)
    planner.set_link_radii_mm(LINK_RADII)
    planner.set_safety_margin_mm(5.0)
    planner.set_settings(settings if settings is not None else axis_settings())
    return planner


def two_station_setup(q_second=None):
    """Empty scene + a two-station report over the axis-sensitive pair."""
    chain = rotary_chain()
    first = station_pose(chain, Q_FIRST)
    second = station_pose(chain, list(Q_SECOND if q_second is None else q_second))
    poses = [first, second]
    report = fabricated_report([0, 1], poses, [1.0, 1.0], [1.0], 1.0)
    scene = core.Scene()
    return chain, scene, poses, report


def axis_values_of(trajectory: core.Trajectory) -> list[list[float]]:
    return [list(waypoint.external_axis_values) for waypoint in trajectory.waypoints]


# ---------------------------------------------------------------------------
# 1. The hard regression gate: no enabled axis => byte-identical trajectory
# ---------------------------------------------------------------------------
def test_axis_free_trajectory_matches_the_t04_2b_baseline():
    scene, target, poses, report = golden_scene()
    planner = make_planner(scene, report)
    trajectory = planner.plan([target], poses, scene, core.RuleBasedPolicy())
    assert trajectory.valid is True, list(trajectory.warnings)

    text = trajectory.to_json()

    # Every waypoint carries the key, always as an array (never omitted), and it
    # is empty because no external axis is enabled.
    document = json.loads(text)
    assert len(document["waypoints"]) == trajectory.measurement_station_count
    for waypoint in document["waypoints"]:
        assert AXIS_KEY in waypoint
        assert waypoint[AXIS_KEY] == []

    # Strip exactly the one key T04-2c adds; the remaining bytes must be the
    # frozen T04-2b baseline. This is the "external axis support must not
    # pollute axis-free scenes" gate, checked at the byte level.
    assert text.count(f'"{AXIS_KEY}":[]') == len(document["waypoints"])
    stripped = text.replace(f'"{AXIS_KEY}":[],', "")
    assert AXIS_KEY not in stripped
    digest = hashlib.sha256(stripped.encode("utf-8")).hexdigest()
    assert digest == CURRENT_SHA256

    # Attribution: the only difference to the pre-proof baseline is the four
    # appended proof keys plus the partial-proof warning. Everything else must
    # be byte-identical to the 13-key payload.
    before_proof = strip_proof_keys(stripped)
    assert (hashlib.sha256(before_proof.encode("utf-8")).hexdigest()
            == PRE_PROOF_SHA256)

    # P2 hard gate: the five report keys are still the ONLY added keys, but
    # their values now come from the radiometric chain. Stripping them must
    # reproduce the P2 stripped baseline; the older baselines are attribution
    # records in docs/design/03, not reachable by byte stripping any more.
    for key in REPORT_KEYS:
        assert text.count(key) == 1
    before_a3 = before_proof
    for key in REPORT_KEYS:
        before_a3 = before_a3.replace(key, "")
    assert (hashlib.sha256(before_a3.encode("utf-8")).hexdigest()
            == P0C_STRIPPED_SHA256)

    # And with the key present the digest is stable across processes as well.
    scene_b, target_b, poses_b, report_b = golden_scene()
    planner_b = make_planner(scene_b, report_b)
    trajectory_b = planner_b.plan([target_b], poses_b, scene_b,
                                  core.RuleBasedPolicy())
    assert trajectory_b.to_json() == text


# ---------------------------------------------------------------------------
# 2. Turning the table makes an otherwise unreachable station reachable
# ---------------------------------------------------------------------------
def test_rotary_table_makes_a_blocked_station_reachable():
    chain, scene, poses, report = two_station_setup()

    # Premise, asserted rather than assumed: with the table at limitMin the
    # first station has no in-limit joint solution, with the table turned it has.
    assert reachable(chain, poses[0], 0.0) is False
    assert reachable(chain, poses[0], ROTARY_STEP * 2) is True

    planner = axis_planner(scene, report, chain)
    trajectory = planner.plan([toy_target()], poses, scene, core.RuleBasedPolicy())

    assert trajectory.valid is True, list(trajectory.warnings)
    assert trajectory.measurement_station_count == 2
    assert len(trajectory.segments) == len(trajectory.waypoints) - 1
    for segment in trajectory.segments:
        assert segment.collision_free is True, list(segment.diagnostics)

    by_source = {waypoint.source_pose_index: waypoint
                 for waypoint in trajectory.waypoints if waypoint.is_measurement}
    assert set(by_source) == {0, 1}

    first = list(by_source[0].external_axis_values)
    second = list(by_source[1].external_axis_values)
    # The station that needs the table was moved off limitMin, inside the limits,
    # and the two stations really do differ (otherwise the extended path would
    # never be exercised).
    assert len(first) == 1
    assert 0.0 <= first[0] <= ROTARY_LIMIT_MAX
    assert first[0] != pytest.approx(0.0)
    assert first[0] == pytest.approx(ROTARY_STEP * 2, abs=1e-12)
    assert second[0] == pytest.approx(0.0, abs=1e-12)
    assert first != second


# ---------------------------------------------------------------------------
# 3. Every axis value produced by the planner is inside the limits
# ---------------------------------------------------------------------------
def test_axis_values_stay_inside_the_limits():
    chain, scene, poses, report = two_station_setup()

    # The grid itself: generated by the planner, re-checked point by point. If a
    # value ever sat outside [limit_min, limit_max] the internal Clamp in
    # applyExternalAxes would silently rescue it; asserting membership here is
    # what makes "Clamp never fires" a property instead of a hope.
    #
    # 6 points fit: floor(1.5707963 / 0.2618) + 1 == 6 (a 7th point at 1.5708
    # would already be past limit_max, so the generator stops).
    expected = [ROTARY_STEP * index for index in range(6)]
    assert all(0.0 <= value <= ROTARY_LIMIT_MAX for value in expected)
    assert expected[0] == pytest.approx(0.0)
    assert expected[-1] < ROTARY_LIMIT_MAX
    assert expected[-1] + ROTARY_STEP > ROTARY_LIMIT_MAX

    planner = axis_planner(scene, report, chain)
    trajectory = planner.plan([toy_target()], poses, scene, core.RuleBasedPolicy())
    assert trajectory.valid is True, list(trajectory.warnings)

    for values in axis_values_of(trajectory):
        assert len(values) == 1  # exactly the enabled axes, in declaration order
        assert 0.0 <= values[0] <= ROTARY_LIMIT_MAX

    # The values chosen by the axis search are grid points (a station selection
    # never invents a value); the interpolation inside a segment may not be.
    for waypoint in trajectory.waypoints:
        if not waypoint.is_measurement:
            continue
        value = float(waypoint.external_axis_values[0])
        steps = value / ROTARY_STEP
        assert abs(steps - round(steps)) < 1e-9


# ---------------------------------------------------------------------------
# 4. Extended-space sampling: the axis span drives the sample count
# ---------------------------------------------------------------------------
def test_extended_segment_sampling_grows_with_the_axis_span():
    chain, scene, poses, report = two_station_setup()

    settings_fine = axis_settings()
    settings_fine.external_axis_rotary_step_rad = ROTARY_STEP
    planner_fine = axis_planner(scene, report, chain, settings_fine)
    trajectory_fine = planner_fine.plan([toy_target()], poses, scene,
                                        core.RuleBasedPolicy())
    timing_fine = planner_fine.last_timing()
    assert trajectory_fine.valid is True, list(trajectory_fine.warnings)

    # Halving the axis resolution keeps the same two stations and the same joint
    # solutions, so any change in the query counts comes from the axis span.
    settings_coarse = axis_settings()
    settings_coarse.external_axis_rotary_step_rad = ROTARY_STEP * 2.0
    planner_coarse = axis_planner(scene, report, chain, settings_coarse)
    trajectory_coarse = planner_coarse.plan([toy_target()], poses, scene,
                                            core.RuleBasedPolicy())
    timing_coarse = planner_coarse.last_timing()
    assert trajectory_coarse.valid is True, list(trajectory_coarse.warnings)
    assert axis_values_of(trajectory_fine) == axis_values_of(trajectory_coarse)

    # Recompute the expected extended sample count independently.
    waypoints = trajectory_fine.waypoints
    axis_delta = abs(float(waypoints[1].external_axis_values[0]) -
                     float(waypoints[0].external_axis_values[0]))
    joint_span = trajectory_fine.segments[0].max_joint_span_rad
    joint_samples = max(1, math.ceil(joint_span / settings_fine.joint_sample_step_rad))
    axis_samples = max(1, math.ceil(axis_delta /
                                    settings_fine.external_axis_rotary_step_rad))
    assert axis_samples == 2 and joint_samples == 1
    expected = max(joint_samples, axis_samples)

    # One sampled configuration per step on the sampling pass; the axis term is
    # what raises the count above the joint-only value.
    assert timing_fine["sample_pass_queries"] == expected
    assert timing_coarse["sample_pass_queries"] == 1
    assert timing_fine["sample_pass_queries"] > timing_coarse["sample_pass_queries"]

    # The sampling pass ran at kFast only, and every sample was re-checked at
    # kPrecise -- i.e. the segment verdict is the kPrecise one.
    assert timing_fine["queries_by_mode"][0] == timing_fine["sample_pass_queries"]
    assert timing_fine["queries_by_mode"][2] >= timing_fine["sample_pass_queries"]
    assert timing_fine["validate_pass_queries"] >= timing_fine["sample_pass_queries"]
    assert trajectory_fine.segments[0].collision_free is True


# ---------------------------------------------------------------------------
# 5. An axis that carries the workpiece is rejected, never treated as false
# ---------------------------------------------------------------------------
def test_carried_object_axis_is_rejected_with_the_axis_id():
    chain = rotary_chain(carried_object=True)
    first = station_pose(chain, Q_FIRST)
    poses = [first]
    report = fabricated_report([0], poses, [1.0], [1.0], 1.0)
    scene = core.Scene()
    planner = axis_planner(scene, report, chain)

    with pytest.raises(core.InspectRuntimeError) as excinfo:
        planner.plan([toy_target()], poses, scene, core.RuleBasedPolicy())
    assert error_code(excinfo) == "CONFIG_INVALID"
    details = error_details(excinfo)
    assert details["axis_id"] == "table_rotary"
    assert details["supported"] is False
    # Nothing was planned: the error is raised before any station is selected.
    assert planner.last_timing()["collision_query_calls"] == 0


# ---------------------------------------------------------------------------
# 6. A grid larger than the cap is an error, not a silently coarser step
# ---------------------------------------------------------------------------
def test_grid_overflow_is_rejected_instead_of_widening_the_step():
    chain, scene, poses, report = two_station_setup()
    settings = axis_settings()
    settings.external_axis_grid_max_per_axis = 4  # 6 points are needed
    planner = axis_planner(scene, report, chain, settings)

    with pytest.raises(core.InspectRuntimeError) as excinfo:
        planner.plan([toy_target()], poses, scene, core.RuleBasedPolicy())
    assert error_code(excinfo) == "CONFIG_INVALID"
    details = error_details(excinfo)
    assert details["axis_id"] == "table_rotary"
    assert details["grid_points"] == 6
    assert details["limit"] == 4
    # The configured step is echoed back unchanged: the planner did not widen it.
    assert details["step"] == pytest.approx(ROTARY_STEP)
    assert details["limit_min"] == pytest.approx(0.0)
    assert details["limit_max"] == pytest.approx(ROTARY_LIMIT_MAX)


# ---------------------------------------------------------------------------
# 7. Determinism with axes enabled
# ---------------------------------------------------------------------------
def test_external_axis_trajectory_is_byte_identical_across_runs():
    def run() -> str:
        chain, scene, poses, report = two_station_setup()
        planner = axis_planner(scene, report, chain)
        trajectory = planner.plan([toy_target()], poses, scene,
                                  core.RuleBasedPolicy())
        assert trajectory.valid is True, list(trajectory.warnings)
        return trajectory.to_json()

    first = run()
    second = run()
    assert first == second
    assert AXIS_KEY in first
    # The axis values are part of the serialised contract.
    values = [waypoint[AXIS_KEY] for waypoint in json.loads(first)["waypoints"]]
    assert values == [[ROTARY_STEP * 2.0], [0.0]]


# ---------------------------------------------------------------------------
# Structural checks stated in §6.1 / §6.3
# ---------------------------------------------------------------------------
def test_axis_motion_is_layered_on_top_of_the_flange():
    chain, scene, poses, report = two_station_setup()
    planner = axis_planner(scene, report, chain)
    trajectory = planner.plan([toy_target()], poses, scene, core.RuleBasedPolicy())
    assert trajectory.valid is True, list(trajectory.warnings)

    for waypoint in trajectory.waypoints:
        q = np.array(waypoint.q, dtype=float)
        assert q.shape == (6,)
        # Contract §2 constraint 3 (T04-2c): the axis motion is layered on the FK
        # result, the axis value is NOT part of q.
        expected = pose_matrix(chain.apply_external_axes(
            chain.forward_kinematics(q), list(waypoint.external_axis_values)))
        actual = pose_matrix(waypoint.sensor_pose)
        assert np.linalg.norm(actual[:3, 3] - expected[:3, 3]) < 1e-6
        assert np.linalg.norm(actual[:3, :3] - expected[:3, :3]) < 1e-6

    # The station that needed the table has a different joint solution than the
    # one it would have had with the table at zero (i.e. the axis actually did
    # work instead of being folded into the joints).
    by_source = {waypoint.source_pose_index: waypoint
                 for waypoint in trajectory.waypoints if waypoint.is_measurement}
    turned = np.array(by_source[0].q, dtype=float)
    assert abs(float(turned[5]) -
               (V_REF - float(by_source[0].external_axis_values[0]))) < 1e-6


def test_blocked_extended_segment_uses_the_extended_rrt_fallback():
    chain = rotary_chain()
    first = station_pose(chain, Q_FIRST)
    second = station_pose(chain, Q_FAR)
    poses = [first, second]
    report = fabricated_report([0, 1], poses, [1.0, 1.0], [1.0], 1.0)

    p0 = pose_matrix(first)[:3, 3]
    p1 = pose_matrix(second)[:3, 3]
    mid = (p0 + p1) / 2.0
    scene = core.Scene()
    scene.workpiece = box(tuple(float(value) for value in mid), 25.0, "barrier")

    planner = axis_planner(scene, report, chain)
    trajectory = planner.plan([toy_target()], poses, scene, core.RuleBasedPolicy())
    timing = planner.last_timing()

    assert trajectory.valid is True, list(trajectory.warnings)
    assert timing["rrt_segments"] == 1
    assert timing["rrt_iterations"] > 0
    assert len(trajectory.segments) == len(trajectory.waypoints) - 1
    assert all(segment.collision_free for segment in trajectory.segments)
    assert all(segment.requires_rrt_fallback for segment in trajectory.segments)

    transitions = [waypoint for waypoint in trajectory.waypoints
                   if not waypoint.is_measurement]
    assert transitions, "the fallback must splice in transition waypoints"
    start = float(trajectory.waypoints[0].external_axis_values[0])
    goal = float(trajectory.waypoints[-1].external_axis_values[0])
    low, high = min(start, goal), max(start, goal)
    for waypoint in transitions:
        assert waypoint.source_pose_index == -1
        assert waypoint.coverage_gain == 0.0
        value = float(waypoint.external_axis_values[0])
        # Interpolated synchronously inside the limits, never outside them.
        assert 0.0 <= value <= ROTARY_LIMIT_MAX
        assert low - 1e-9 <= value <= high + 1e-9


def test_search_disabled_pins_the_axis_at_limit_min():
    chain, scene, poses, report = two_station_setup()
    settings = axis_settings()
    settings.enable_external_axis_search = False
    planner = axis_planner(scene, report, chain, settings)
    trajectory = planner.plan([toy_target()], poses, scene, core.RuleBasedPolicy())

    # With the search off the station that needs the table cannot be reached, so
    # it is dropped -- and the dropped station makes the report's coverage
    # unprovable, which must not be reported as valid.
    assert trajectory.valid is False
    warnings = list(trajectory.warnings)
    infeasible = [warning for warning in warnings
                  if warning.startswith("external_axis_infeasible")]
    assert infeasible, warnings
    # E7: the old text claimed "no reachable, collision-free (pose, axis)
    # combination" for every case. With the search pinned to `limit_min` the
    # honest statement is "we tried one value", and "collision-free" is only
    # meaningful when collision was actually evaluated.
    assert "axis grid points=1" in infeasible[0], infeasible[0]
    assert "search: disabled" in infeasible[0], infeasible[0]
    assert "collision checked: yes" in infeasible[0], infeasible[0]
    assert any(warning.startswith("coverage_unverified")
               for warning in warnings), warnings
    for values in axis_values_of(trajectory):
        assert values == [0.0]


# ---------------------------------------------------------------------------
# Settings surface (defaults frozen by §6.2, validation from §6.2)
# ---------------------------------------------------------------------------
def test_inverted_axis_limits_are_rejected():
    chain = core.KinematicChain.from_simulation_config(ROBOT)
    axis = core.ExternalAxisSpec()
    axis.id = "table_rotary"
    axis.kind = core.AxisKind.ROTATIONAL
    axis.limit_min = 1.0
    axis.limit_max = 0.0  # inverted
    axis.enabled = True
    chain.add_external_axis(axis)
    poses = [station_pose(chain, Q_FIRST)]
    report = fabricated_report([0], poses, [1.0], [1.0], 1.0)
    scene = core.Scene()
    planner = axis_planner(scene, report, chain)

    with pytest.raises(core.InspectRuntimeError) as excinfo:
        planner.plan([toy_target()], poses, scene, core.RuleBasedPolicy())
    assert error_code(excinfo) == "CONFIG_INVALID"
    assert error_details(excinfo)["axis_id"] == "table_rotary"


def test_external_axis_settings_defaults():
    settings = core.PlannerSettings()
    assert settings.enable_external_axis_search is True
    assert settings.external_axis_rotary_step_rad == pytest.approx(0.2618)
    assert settings.external_axis_linear_step_mm == pytest.approx(100.0)
    assert settings.external_axis_grid_max_per_axis == 24


@pytest.mark.parametrize("field,value", [
    ("external_axis_rotary_step_rad", 0.0),
    ("external_axis_rotary_step_rad", -0.1),
    ("external_axis_rotary_step_rad", float("nan")),
    ("external_axis_rotary_step_rad", float("inf")),
    ("external_axis_linear_step_mm", 0.0),
    ("external_axis_linear_step_mm", -100.0),
    ("external_axis_linear_step_mm", float("nan")),
    ("external_axis_grid_max_per_axis", 1),
    ("external_axis_grid_max_per_axis", 0),
    ("external_axis_grid_max_per_axis", -3),
])
def test_external_axis_settings_validation(field, value):
    chain, scene, poses, report = two_station_setup()
    planner = axis_planner(scene, report, chain)
    settings = core.PlannerSettings()
    setattr(settings, field, value)
    with pytest.raises(core.InspectRuntimeError) as excinfo:
        planner.set_settings(settings)
    assert error_code(excinfo) == "CONFIG_INVALID"
    details = error_details(excinfo)
    assert details["field"].startswith("planner.")
