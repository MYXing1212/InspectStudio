# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""L3 fallback contract tests: design 03 §3 rules 9 and 10.

Run from the repository root:
    python -m pytest tests/test_t04_l3_fallback_contract.py -v

The four defects these tests pin down (found by QA + team-lead while reviewing
T04-2b) all shared one root cause: a verdict was written without being checked.

    rule 9  -- every edge that ends up in the path is collision checked,
               including the one implied by the connect-tolerance early return.
    rule 10 -- a path rejected by terminal validation does not end the segment;
               `rrt_exhausted` may only be written when the iteration budget was
               really consumed, and `rrtSegments` counts successful replacements
               only (`rrtPathsProduced` counts produced paths).

The enclosing-box scenario reproduces the original report exactly: at
`half = 65/70/75` the planner used to fail with 401/510/720 iterations out of
5000 and the diagnostic `rrt_exhausted@seg=0`. The real cause is that the JOINT
CONFIGURATION the station IK picked for the second station is itself in
collision, so no path to it can exist -- the goal waypoint is that very
configuration. That is now proved with one query and reported as
`rrt_goal_in_collision`, which points at the actual next step instead of telling
the user to raise the budget.

So the verdict has three shapes, and the tests cover all three:

    valid + transitions          the detour fitted into the budget (half 60/63)
    rrt_goal_in_collision        the goal itself collides: infeasible by
                                 construction, one query, zero iterations
    rrt_exhausted, iterations == budget
                                 the goal is free, the search simply ran out
                                 (half 63 with a 15x smaller step)

The ladder is FOUR-way, and the rung names are load-bearing:

    endpoint infeasible            rrt_goal_in_collision / rrt_start_in_collision
    budget consumed                rrt_exhausted (rejected_paths= as a field)
    produced but all rejected      rrt_paths_all_rejected
    returned without consuming     rrt_search_returned_early  (unreachable: the
                                   fail-closed rung; see the proof at the
                                   `iterations <= 0` break in Planner.cpp)

`rrt_paths_all_rejected` (diagnostics) and `rrt_path_rejected` (warnings only)
are deliberately spelled differently: the first means "this segment died", the
second "a later attempt rescued it". Using one token for both would make the
report unable to distinguish a failure from a recovery.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

import inspect_core as core

from proof_keys import PRE_PROOF_SHA256, strip_proof_keys
from test_t04_planner import (  # noqa: I001  (helpers live next to us)
    _fallback_planner,
    blocked_setup,
    box,
    chain,
    collision_checker,
    fabricated_report,
    golden_scene,
    make_planner,
    toy_target,
)
from test_t04_external_axis import (  # noqa: I001  (one fixture borrowed, see E1)
    Q_FAR,
    Q_FIRST,
    axis_planner,
    pose_matrix,
    rotary_chain,
    station_pose,
)

#: SHA256 of the golden trajectory JSON with the T04-2c key stripped
#: (docs/design/03 §7). The L3 fix must not touch the no-fallback path.
BASELINE_SHA256 = (
    "7fa01976b32d1c2ea920bdacc2d13421785c428f56b4f2296f055335854eca71")
#: T06 P0-a3 added two CoverageReport keys, P0-b added three more, P0-c
#: flipped the default to radiometric, and P2 redefined standoffDeviationMm as
#: the signed median of (actual standoff - working distance) over ray hits.
#: The historical stages stay in the attribution table (docs/design/03);
#: stripping the five current keys must return P0C_STRIPPED_SHA256.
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

#: QA's enclosure reproducer (a 12-triangle axis-aligned box).
ENCLOSURE_CENTRE = (177.224, -207.435, 782.342)
ENCLOSURE_QA = [-0.45, 1.34, -1.56, 0.05, 1.31, 0.09]
ENCLOSURE_QB = [1.04, 1.12, -1.08, -0.06, 1.71, -0.11]

MARGIN_MM = 5.0  # configs/robot.json collision.safety_margin_mm

MIN_DISTANCE_RE = re.compile(r"min_distance_mm=(-?\d+\.\d+|-?inf)")

#: `branches_tried=<n>` payload of the endpoint diagnostics (design 03 §3 rule 11).
BRANCHES_TRIED_RE = re.compile(r"branches_tried=(\d+)")

#: The mutual-exclusion vocabulary of failed-segment main causes (E2/rule 12).
#:
#: Five members. Note the spelling difference between `rrt_paths_all_rejected`
#: (diagnostics: every produced path was refused and the budget had room) and
#: `rrt_path_rejected` (warnings only: a later attempt rescued the segment). The
#: two used to be one string with two meanings, which is worse than an awkward
#: plural -- a reader cannot tell "this segment failed" from "this segment was
#: saved" if both print the same token.
#:
#: `rrt_search_returned_early` IS in the vocabulary even though it can never be
#: written: leaving it out would make E2 fail with "zero labels" when the real
#: message is "a caller invariant broke", i.e. a false accusation.
MAIN_CAUSE_RE = re.compile(
    r"^(rrt_(?:goal_in_collision|start_in_collision|exhausted|"
    r"paths_all_rejected|search_returned_early))@seg=")
EXHAUSTED_RE = re.compile(
    r"rrt_exhausted@seg=(\d+) iterations=(\d+) budget=(\d+)")
#: Zero-hit sentinel ONLY. This label is unreachable by contract, so a test that
#: expected it to match would be green forever and prove nothing.
RETURNED_EARLY_RE = re.compile(r"rrt_search_returned_early@seg=\d+")

#: A step size small enough that the enclosure detour at `half = 63` no longer
#: fits into the iteration budget: the honest "budget really ran out" case.
TINY_STEP_RAD = 0.01


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def enclosure_report():
    kinematics = chain()
    poses = [kinematics.forward_kinematics(np.array(ENCLOSURE_QA, dtype=float)),
             kinematics.forward_kinematics(np.array(ENCLOSURE_QB, dtype=float))]
    report = fabricated_report([0, 1], poses, [1.0, 1.0], [1.0], 1.0)
    return kinematics, poses, report


def enclosure_planner(half: float, seed: int = 42, max_iterations: int = 5000,
                      shortcut: int = 200, step_rad: float | None = None):
    kinematics, poses, report = enclosure_report()
    scene = core.Scene()
    scene.workpiece = box(ENCLOSURE_CENTRE, half, "blocker")
    planner = _fallback_planner(scene, report, kinematics,
                                max_iterations=max_iterations,
                                shortcut=shortcut, seed=seed)
    if step_rad is not None:
        settings = planner.settings()
        settings.rrt_step_rad = step_rad
        planner.set_settings(settings)
    return planner, scene, poses


def segment_diagnostics(trajectory: core.Trajectory, needle: str) -> list[str]:
    """Every diagnostic string that mentions `needle`, in report order."""
    return [entry
            for segment in trajectory.segments
            for entry in segment.diagnostics
            if needle in entry]


def diagnostics_text(trajectory: core.Trajectory) -> str:
    return " ".join(" ".join(segment.diagnostics)
                    for segment in trajectory.segments)


def transitions(trajectory: core.Trajectory) -> list:
    return [waypoint for waypoint in trajectory.waypoints
            if not waypoint.is_measurement]


def clearance_mm(kinematics, q, half: float,
                 centre=ENCLOSURE_CENTRE) -> float:
    """Independent clearance probe of one configuration (kPrecise)."""
    scene = core.Scene()
    scene.workpiece = box(centre, half, "blocker")
    checker = collision_checker(scene)
    frames = kinematics.link_frames(np.array(q, dtype=float))
    capsules = checker.build_link_capsules(frames, 0.0)
    query = checker.make_query(capsules)
    query.mode = core.CollisionMode.PRECISE
    return float(checker.query(query).min_distance_mm)


# ---------------------------------------------------------------------------
# The hard regression gate: the no-fallback path is untouched
# ---------------------------------------------------------------------------
def test_golden_trajectory_is_unchanged_by_the_l3_fix():
    scene, target, poses, report = golden_scene()
    planner = make_planner(scene, report)
    trajectory = planner.plan([target], poses, scene, core.RuleBasedPolicy())
    assert trajectory.valid is True, list(trajectory.warnings)

    stripped = trajectory.to_json().replace('"external_axis_values":[],', "")
    assert hashlib.sha256(stripped.encode("utf-8")).hexdigest() == CURRENT_SHA256

    # Attribution of the 13 -> 17 key change: strip the appended proof keys
    # and the partial-proof warning and the pre-proof baseline must reappear.
    before_proof = strip_proof_keys(stripped)
    assert (hashlib.sha256(before_proof.encode("utf-8")).hexdigest()
            == PRE_PROOF_SHA256)

    # P2 hard gate: only the five added keys exist, but their values now
    # come from radiometrics; stripping them returns the P2 stripped baseline.
    before_a3 = before_proof
    for key in REPORT_KEYS:
        assert trajectory.to_json().count(key) == 1
        before_a3 = before_a3.replace(key, "")
    assert (hashlib.sha256(before_a3.encode("utf-8")).hexdigest()
            == P0C_STRIPPED_SHA256)

    # No fallback ran, so the new counters stay at zero and the query totals are
    # exactly what T04-2a/2b produced (the endpoint pre-check only runs on a
    # segment that is already blocked).
    timing = planner.last_timing()
    assert timing["rrt_segments"] == 0
    assert timing["rrt_paths_produced"] == 0
    assert timing["rrt_iterations"] == 0
    # P0-c: the radiometric report selects one station instead of the former
    # three; the no-fallback path still issues exactly one query per station.
    assert timing["collision_query_calls"] == 1
    assert timing["queries_by_mode"] == [0, 0, 1]


def test_a_sealed_first_station_is_reported_at_zero_cost():
    """Waypoint 0 gets the same treatment, and the search never starts.

    Sealing station 0's tool makes every branch of its pose collide, so the
    station-level repair fails. Segment 0 must then NOT run 5000 iterations from a
    configuration it already knows is in collision: the start probe is reused
    (not re-issued) and the label carries the branch count that proves the
    enumeration actually happened.
    """
    kinematics, poses, report = enclosure_report()
    station_position = tuple(np.array(poses[0].position))
    scene = core.Scene()
    scene.workpiece = box(station_position, 50.0, "sealed0")
    planner = _fallback_planner(scene, report, kinematics, seed=42)
    trajectory = planner.plan([toy_target()], poses, scene,
                              core.RuleBasedPolicy())
    timing = planner.last_timing()
    text = diagnostics_text(trajectory)

    assert trajectory.valid is False
    warnings = " ".join(trajectory.warnings)
    assert "station_collision: waypoint=0" in warnings, trajectory.warnings
    assert "branches_tried=9" in warnings, trajectory.warnings

    assert "rrt_start_in_collision@seg=0" in text, text
    start = segment_diagnostics(trajectory, "rrt_start_in_collision@seg=0")
    assert len(start) == 1, start
    branches = BRANCHES_TRIED_RE.search(start[0])
    assert branches is not None, start[0]
    # Same number as the station-level repair: the verdict was reused, not
    # re-derived, and the claim is still backed by a real enumeration.
    assert int(branches.group(1)) == 9, start[0]

    # Rule 11 corollary: no budget is spent on a search whose root cannot exist.
    assert timing["rrt_iterations"] == 0
    assert timing["rrt_paths_produced"] == 0
    assert timing["rrt_segments"] == 0
    assert "rrt_exhausted" not in text, text
    assert transitions(trajectory) == []


def test_t04_2b_detour_numbers_are_pinned():
    """The detour is the only evidence that attempt 0's random stream is intact.

    Every number here is a fingerprint of the RRT sampling stream: the iteration
    count, the sample-query count and the travel length all move if the stream,
    the seed derivation or the step logic is perturbed. Nothing else in the suite
    notices that, so it is pinned here.

    T04-2d moved exactly one of them, by exactly one query: the *validate* count
    went 131 -> 130, because the start-side endpoint probe at segment 0 used to
    re-measure waypoint 0 -- the very configuration the station-level block had
    already probed with the same mode. It is the same query charged twice, so it
    was removed. The RNG fingerprint (434 iterations, 3879 sample queries) and
    the travel length are unchanged, which is what "attempt 0 was not disturbed"
    actually means.
    """
    scene, target, poses, report, kinematics = blocked_setup()
    planner = _fallback_planner(scene, report, kinematics)
    trajectory = planner.plan([target], poses, scene, core.RuleBasedPolicy())
    timing = planner.last_timing()

    assert trajectory.valid is True, list(trajectory.warnings)
    assert len(trajectory.waypoints) == 5
    assert len(trajectory.segments) == 4
    assert trajectory.total_travel_mm == pytest.approx(1177.066977, abs=1e-6)
    assert timing["rrt_segments"] == 1
    assert timing["rrt_paths_produced"] == 1
    assert timing["rrt_iterations"] == 434
    assert timing["collision_query_calls"] == 4009
    assert timing["queries_by_mode"] == [3879, 0, 130]


# ---------------------------------------------------------------------------
# QA's enclosure case: a colliding endpoint is a WRONG BRANCH, not a dead end
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("half", [64.0, 65.0, 70.0, 75.0])
def test_enclosure_goal_branch_is_repaired_not_declared_infeasible(half):
    """T04-2d (design 03 §3 rule 11): lazy endpoint branch repair.

    Before the repair these halves reported "the goal configuration collides",
    which was true but incomplete: the SAME sensor pose has another IK branch with
    80+ mm clearance. The planner picked the first branch that converged, not the
    first that was free.
    """
    planner, scene, poses = enclosure_planner(half)
    trajectory = planner.plan([toy_target()], poses, scene,
                              core.RuleBasedPolicy())
    timing = planner.last_timing()
    text = diagnostics_text(trajectory)
    kinematics = chain()

    # The instance is solvable again, and the detour really was re-planned.
    assert trajectory.valid is True, list(trajectory.warnings)
    assert all(segment.collision_free for segment in trajectory.segments)
    assert len(trajectory.segments) == len(trajectory.waypoints) - 1
    assert timing["rrt_segments"] == 1
    assert timing["rrt_paths_produced"] >= 1
    assert timing["rrt_iterations"] > 0
    assert transitions(trajectory)

    # The repair is announced, never silent: a different IK branch is a real
    # change of what the machine will do.
    repaired = [warning for warning in trajectory.warnings
                if warning.startswith("station_branch_repaired@seg=0")]
    assert len(repaired) == 1, list(trajectory.warnings)
    assert "branches_tried=2" in repaired[0], repaired[0]
    assert "station_collision" not in " ".join(trajectory.warnings)
    assert "rrt_goal_in_collision" not in text, text
    assert "rrt_exhausted" not in text, text

    goal = trajectory.waypoints[-1]
    goal_q = np.array(goal.q, dtype=float)
    goal_pose = poses[1]
    first_q = np.array(trajectory.waypoints[0].q, dtype=float)

    # Claim 1 (independent): the configuration that is emitted is free.
    assert clearance_mm(kinematics, goal_q, half) > MARGIN_MM

    # Claim 2: the repair did not move the station -- FK(q) is still the pose the
    # report asked for, to the IK tolerance.
    achieved = kinematics.forward_kinematics(goal_q)
    residual = float(np.linalg.norm(np.array(achieved.position) -
                                    np.array(goal_pose.position)))
    assert residual < 1e-3, residual

    # Claim 3: the branch the planner originally took really does collide. This
    # re-derives it instead of trusting the diagnostic: the warm start of station
    # 1 is station 0's configuration, so solving with that seed reproduces the
    # branch the plan used before the repair.
    original = kinematics.inverse_kinematics(goal_pose, first_q)
    assert original is not None, "the original branch must be reproducible"
    original_q = np.array(original, dtype=float)
    assert clearance_mm(kinematics, original_q, half) <= MARGIN_MM
    # ... and the two branches are genuinely different, not a rounding artefact.
    assert float(np.max(np.abs(original_q - goal_q))) > 0.1


def test_a_pose_whose_every_branch_collides_still_reports_infeasibility():
    """The `rrt_goal_in_collision` label must stay reachable after T04-2d.

    Sealing the goal station inside a solid box makes every IK branch of that
    pose collide, so the repair has nothing to offer and the honest verdict is
    "this station configuration cannot exist" -- with the branch count that proves
    the enumeration was actually run.
    """
    kinematics, poses, report = enclosure_report()
    goal_position = tuple(np.array(poses[1].position))
    scene = core.Scene()
    scene.workpiece = box(goal_position, 50.0, "sealed")
    planner = _fallback_planner(scene, report, kinematics, seed=42)
    trajectory = planner.plan([toy_target()], poses, scene,
                              core.RuleBasedPolicy())
    timing = planner.last_timing()
    text = diagnostics_text(trajectory)

    assert trajectory.valid is False
    assert "rrt_goal_in_collision@seg=0" in text, text
    assert transitions(trajectory) == []
    # The search was never started: an endpoint that cannot exist cannot be the
    # end of a path, and spending the budget to "discover" it would be theatre.
    assert timing["rrt_iterations"] == 0
    assert timing["rrt_paths_produced"] == 0
    assert timing["rrt_segments"] == 0
    assert "rrt_exhausted" not in text, text

    endpoint = segment_diagnostics(trajectory, "rrt_goal_in_collision@seg=0")
    assert len(endpoint) == 1, endpoint
    branches = BRANCHES_TRIED_RE.search(endpoint[0])
    assert branches is not None, endpoint[0]
    assert int(branches.group(1)) >= 3, endpoint[0]

    # The reported depth is a measurement of that same configuration, not a
    # narrative: recompute it with an independent kPrecise probe.
    match = MIN_DISTANCE_RE.search(endpoint[0])
    assert match is not None, endpoint[0]
    goal_q = np.array(trajectory.waypoints[-1].q, dtype=float)
    assert float(match.group(1)) == pytest.approx(
        clearance_mm(kinematics, goal_q, 50.0, centre=goal_position), abs=1e-6)

    # Independent recount: no seed finds a free configuration at this pose, so
    # "every branch collides" is a measurement, not the planner's opinion.
    goal_pose = poses[1]
    rng = np.random.default_rng(20260101)
    free = []
    for _ in range(120):
        seed = rng.uniform(-1.5, 1.5, size=6)
        solution = kinematics.inverse_kinematics(goal_pose, seed)
        if solution is None:
            continue
        candidate = np.array(solution, dtype=float)
        if not bool(kinematics.within_limits(candidate)):
            continue
        if clearance_mm(kinematics, candidate, 50.0,
                        centre=goal_position) > MARGIN_MM:
            free.append(candidate.tolist())
    assert free == [], free


@pytest.mark.parametrize("half", [60.0, 63.0])
def test_enclosure_below_the_threshold_still_produces_a_detour(half):
    planner, scene, poses = enclosure_planner(half)
    trajectory = planner.plan([toy_target()], poses, scene,
                              core.RuleBasedPolicy())
    timing = planner.last_timing()

    # These two used to pass and must keep passing (the fix must not turn a
    # solved instance into a failure).
    assert trajectory.valid is True, list(trajectory.warnings)
    assert len(trajectory.segments) == len(trajectory.waypoints) - 1
    assert all(segment.collision_free for segment in trajectory.segments)
    assert timing["rrt_segments"] == 1
    assert timing["rrt_paths_produced"] >= 1
    assert timing["rrt_iterations"] > 0
    assert transitions(trajectory), "a replaced segment must show transitions"


def test_enclosure_verdict_is_stable_across_seeds():
    """The branch repair is a property of the geometry, not of the RNG.

    IK is deterministic, so every seed must land on the same repaired goal
    configuration; only the detour itself may differ (different random stream).
    """
    goals = []
    for seed in (42, 7, 99, 123, 2024):
        planner, scene, poses = enclosure_planner(65.0, seed=seed)
        trajectory = planner.plan([toy_target()], poses, scene,
                                  core.RuleBasedPolicy())
        text = diagnostics_text(trajectory)
        assert trajectory.valid is True, (seed, list(trajectory.warnings))
        assert "rrt_goal_in_collision" not in text, (seed, text)
        assert "rrt_exhausted" not in text, (seed, text)
        assert len(trajectory.segments) == len(trajectory.waypoints) - 1
        assert all(segment.collision_free for segment in trajectory.segments)
        goals.append(np.round(np.array(trajectory.waypoints[-1].q,
                                       dtype=float), 6).tolist())
    assert goals[1:] == goals[:-1], goals


# ---------------------------------------------------------------------------
# Global invariants (these are worth more than any single scenario)
# ---------------------------------------------------------------------------
def _scenarios():
    """(name, planner, scene, poses) covering every fallback outcome."""
    out = []

    scene, target, poses, report = golden_scene()
    out.append(("golden_no_fallback", make_planner(scene, report), scene, poses,
                target))

    scene, target, poses, report, kinematics = blocked_setup()
    out.append(("detour_replaced", _fallback_planner(scene, report, kinematics),
                scene, poses, target))

    scene, target, poses, report, kinematics = blocked_setup()
    out.append(("detour_budget_1",
                _fallback_planner(scene, report, kinematics, max_iterations=1),
                scene, poses, target))

    for half in (63.0, 65.0, 70.0):
        planner, scene, poses = enclosure_planner(half)
        out.append((f"enclosure_{int(half)}", planner, scene, poses,
                    toy_target()))

    # A genuinely exhausted budget: at half = 63 a detour exists (447 iterations
    # at the default step) but the same instance explored with a 15x smaller step
    # needs more than the 5000 iterations available. The goal configuration is
    # free here, so this is the case where "budget ran out" is the true story.
    planner, scene, poses = enclosure_planner(63.0, step_rad=TINY_STEP_RAD)
    out.append(("enclosure_tiny_step_exhausted", planner, scene, poses,
                toy_target()))

    # Every IK branch of the goal pose collides: `rrt_goal_in_collision` has to
    # stay reachable, otherwise the E2 completeness assertion below would only
    # ever see one of the four labels.
    kinematics, sealed_poses, sealed_report = enclosure_report()
    sealed_scene = core.Scene()
    sealed_scene.workpiece = box(tuple(np.array(sealed_poses[1].position)), 50.0,
                                 "sealed")
    out.append(("sealed_goal",
                _fallback_planner(sealed_scene, sealed_report, kinematics,
                                  seed=42),
                sealed_scene, sealed_poses, toy_target()))
    return out


def test_rrt_exhausted_implies_the_budget_was_really_consumed():
    """Design 03 §3 rule 10: `rrt_exhausted` must never be an inference.

    This is the assertion that would have caught the original defect: the
    enclosure case reported `rrt_exhausted` after 401 of 5000 iterations.

    Judged PER SEGMENT, from the numbers the label itself publishes. The global
    `timing["rrt_iterations"]` is a trajectory-wide sum while `budget` is per
    segment, so comparing them would false-red as soon as two segments each spend
    a legal 3000 of their own 5000.
    """
    checked = 0
    for name, planner, scene, poses, target in _scenarios():
        trajectory = planner.plan([target], poses, scene,
                                  core.RuleBasedPolicy())
        budget = planner.settings().rrt_max_iterations
        text = diagnostics_text(trajectory)
        for match in EXHAUSTED_RE.finditer(text):
            segment_index, iterations, labelled_budget = (int(g) for g in
                                                          match.groups())
            assert labelled_budget == budget, (
                f"{name}: seg {segment_index} labels budget={labelled_budget} "
                f"but the setting is {budget}")
            assert iterations == labelled_budget, (
                f"{name}: seg {segment_index} says rrt_exhausted after "
                f"{iterations} of {labelled_budget} iterations -- the label is "
                f"lying about what exhausted means")
            checked += 1
        # Zero-hit sentinel for the fail-closed rung. Not a "must appear" check --
        # that would be green forever -- but it belongs here, next to the
        # exhaustion invariant, because both ask "did the ladder report the right
        # reason this segment died?".
        assert not RETURNED_EARLY_RE.search(text), (
            f"{name}: rrt_search_returned_early appeared. That label is "
            f"unreachable by contract: one of the three starvation channels was "
            f"opened (see the proof at the `iterations <= 0` break).")
    assert checked >= 1, "no scenario exercised exhaustion; the invariant is vacuous"


def test_rrt_segments_counts_only_successful_replacements():
    """Design 03 §3 rule 10: `rrtSegments` is the evidence the fallback ran.

    The E1 identity is asserted here as an IDENTITY, not as a conditional guard.
    For an axis-free segment `produced == replaced` is a theorem, not an
    observation:

      * every edge that ends up in the path is checked when it is built --
        `edgeFree(zNear, zNew)` for an extension, `edgeFree(initial, zTarget)`
        before the connect-tolerance early return, and the final bridge
        `edgeFree(treeB[indexB], treeA[indexA])`;
      * `ValidateJointPath` re-checks the same edges through the SAME
        `StraightLineCollisionFree`, whose step count `ceil(span / step)` does not
        depend on the mode, and the mode only reaches
        `QueryConfiguration(...).collided` -- so the three tiers agree and a
        second look cannot disagree with the first;
      * the joint-only path has no numerical round trip at all: the nodes are bare
        `VecXd`, `toJoint(rrtPath)` only strips `.q`.

    With an external axis enabled the last point stops holding:
    `PlanRrtConnectExtended` stores normalised `z = x / step` and restores with
    `fromZ`, where `x / step * step` is not bit-exact for a non-power-of-two step.
    The endpoints are overwritten with the caller's own configs, so the two edges
    touching them can differ by 1 ulp between "checked" and "re-validated" -- which
    is the one theoretical channel for a rejection, and it exists only here. So the
    axis case asserts the weaker `produced >= replaced`.

    A red here does NOT mean "an E1 label is missing". It means rule 9 is broken or
    the 1 ulp endpoint rewrite has surfaced -- the second is a real finding, not a
    flake. Neither is fixed by relaxing this assertion.
    """
    axis_free_scenarios = 0
    axis_scenarios = 0
    scenarios = _scenarios()
    for name, planner, scene, poses, target in scenarios:
        trajectory = planner.plan([target], poses, scene,
                                  core.RuleBasedPolicy())
        timing = planner.last_timing()
        inserted = transitions(trajectory)
        if inserted:
            assert timing["rrt_segments"] >= 1, name
        else:
            assert timing["rrt_segments"] == 0, (
                f"{name}: rrt_segments={timing['rrt_segments']} but the "
                f"trajectory contains no transition waypoint")
        if any(waypoint.external_axis_values for waypoint in trajectory.waypoints):
            assert timing["rrt_paths_produced"] >= timing["rrt_segments"], name
            axis_scenarios += 1
        else:
            assert timing["rrt_paths_produced"] == timing["rrt_segments"], (
                f"{name}: {timing['rrt_paths_produced']} produced, "
                f"{timing['rrt_segments']} replaced, on an axis-free segment. "
                f"Inspect rule 9 (checked edges vs re-validated edges) and the "
                f"1 ulp endpoint rewrite, not the smoother.")
            axis_free_scenarios += 1
    # Both arms must have run, or the theorem quietly turns into a no-op when the
    # scenario list changes. Deliberately not a hardcoded total.
    assert axis_free_scenarios + axis_scenarios == len(scenarios)
    assert axis_free_scenarios >= 1, (
        "every scenario now carries an external axis, so the identity arm is "
        "vacuous -- add an axis-free fallback scenario")

    # The weaker arm needs a blocked segment WITH an enabled axis, and none of
    # `_scenarios()` has one. The scenario is built HERE rather than added to
    # `_scenarios()` on purpose: that list is shared by five other tests, so a new
    # entry would move E2's `seen`, the `== len(_scenarios())` accounting and every
    # per-scenario assertion at once, and nothing about this change would be
    # attributable afterwards. Borrowed verbatim from
    # `test_t04_external_axis.py::test_blocked_extended_segment_uses_the_extended_rrt_fallback`.
    axis_chain = rotary_chain()
    axis_first = station_pose(axis_chain, Q_FIRST)
    axis_second = station_pose(axis_chain, Q_FAR)
    axis_poses = [axis_first, axis_second]
    axis_report = fabricated_report([0, 1], axis_poses, [1.0, 1.0], [1.0], 1.0)
    midpoint = (pose_matrix(axis_first)[:3, 3] + pose_matrix(axis_second)[:3, 3]) / 2.0
    axis_scene = core.Scene()
    axis_scene.workpiece = box(tuple(float(value) for value in midpoint), 25.0,
                               "barrier")
    axis_planner_instance = axis_planner(axis_scene, axis_report, axis_chain)
    axis_trajectory = axis_planner_instance.plan(
        [toy_target()], axis_poses, axis_scene, core.RuleBasedPolicy())
    axis_timing = axis_planner_instance.last_timing()

    # It really is the axis case, and the extended search really ran (a segment
    # with no fallback would make the comparison below trivially 0 >= 0).
    assert any(waypoint.external_axis_values
               for waypoint in axis_trajectory.waypoints)
    assert axis_trajectory.valid is True, list(axis_trajectory.warnings)
    assert axis_timing["rrt_iterations"] > 0
    assert axis_timing["rrt_segments"] >= 1
    # The weaker form, because this is the branch where `fromZ(toZ(x))` can differ
    # from `x` by 1 ulp on the two edges that touch the rewritten endpoints.
    # The four assertions above are what makes the axis arm non-vacuous: without
    # `rrt_iterations > 0` the comparison below could pass as `0 >= 0`.
    assert axis_timing["rrt_paths_produced"] >= axis_timing["rrt_segments"], (
        f"axis scenario: {axis_timing['rrt_paths_produced']} produced, "
        f"{axis_timing['rrt_segments']} replaced")


def test_every_failed_segment_carries_exactly_one_main_cause():
    """E2: a failed segment **on which the fallback was attempted** never falls
    through the diagnostic ladder.

    Two labels on one segment are two conflicting instructions (raise the budget?
    go investigate validation?), and a reader follows whichever comes first. Zero
    labels is worse: the segment looks like it never tried. So: exactly one
    main-cause label, from the ladder's vocabulary, per failed segment.

    Scope note: the one-label rule is asserted only where the fallback *ran*
    (`enable_rrt_fallback && rrt_max_iterations > 0`). A plain blocked segment with
    the fallback switched off carries no `rrt_` label by design -- the honest
    report there is `collision_detected` plus, when it applies, the endpoint
    attribution. Widening this assertion to those segments would force a label
    onto a search that was never allowed to start.
    """
    seen = set()
    for name, planner, scene, poses, target in _scenarios():
        trajectory = planner.plan([target], poses, scene,
                                  core.RuleBasedPolicy())
        settings = planner.settings()
        for index, segment in enumerate(trajectory.segments):
            if segment.collision_free:
                # A free segment must not carry a failure label.
                assert not [entry for entry in segment.diagnostics
                            if MAIN_CAUSE_RE.match(entry)], (name, index)
                continue
            causes = [entry for entry in segment.diagnostics
                      if MAIN_CAUSE_RE.match(entry)]
            if settings.enable_rrt_fallback and settings.rrt_max_iterations > 0:
                assert len(causes) == 1, (
                    f"{name}: segment {index} carries {len(causes)} main-cause "
                    f"labels: {causes}")
                seen.add(MAIN_CAUSE_RE.match(causes[0]).group(1))
    # Two directional assertions rather than a frozen observation set. Freezing
    # the set (e.g. `len(seen) == 2`) would red the day a scenario legitimately
    # covers `rrt_start_in_collision` or `rrt_paths_all_rejected` (both reachable,
    # neither covered by the current scenario list) -- and it would blame the
    # ladder for a gap in the fixtures.
    assert seen <= {"rrt_goal_in_collision", "rrt_start_in_collision",
                    "rrt_exhausted", "rrt_paths_all_rejected"}, seen
    assert "rrt_search_returned_early" not in seen, seen


def test_one_iteration_of_one_is_exhaustion_not_a_stall():
    """A budget of one IS consumed, so the label must be exhaustion.

    `max_iterations = 1` looks like "the search could not move", but it is the
    opposite: the single attempt runs its one iteration and then reports
    `iterations=1 budget=1`. That is exhaustion -- the money really was spent --
    and the fail-closed rung (`rrt_search_returned_early`) must NOT appear.

    Why the name matters: a search that ran out of budget and a search that
    returned without touching its budget point at opposite next steps ("raise
    `rrt_max_iterations`" vs "a caller invariant is broken, report it"). The
    second is structurally unreachable in `plan()` -- see the proof at the
    `iterations <= 0` break in `Planner.cpp` -- so this test guards the reverse
    direction: it proves the fail-closed rung does not swallow an exhaustion. It
    does not exercise that rung, and must not be read as if it did.
    """
    planner, scene, poses = enclosure_planner(63.0, step_rad=TINY_STEP_RAD,
                                              max_iterations=1)
    trajectory = planner.plan([toy_target()], poses, scene,
                              core.RuleBasedPolicy())
    text = diagnostics_text(trajectory)
    # With budget 1 the single attempt runs one iteration and finds nothing:
    # `iterations == budget`, so exhaustion is the correct label here.
    assert "rrt_exhausted@seg=0" in text, text
    assert f"iterations=1 budget=1" in text, text
    assert "rrt_search_returned_early" not in text, text


def test_an_exhausted_budget_really_reaches_the_last_iteration():
    """The other half of rule 10: exhaustion must be reachable *and* honest.

    `half = 63` is solvable (447 iterations at the default step), so the goal
    configuration is free and this is not the endpoint-infeasibility shortcut.
    Explored with a 15x smaller step the search needs more than the budget and
    has to spend every iteration before saying so -- the "401 of 5000" shape of
    the original defect is exactly what this asserts against.
    """
    planner, scene, poses = enclosure_planner(63.0, step_rad=TINY_STEP_RAD)
    trajectory = planner.plan([toy_target()], poses, scene,
                              core.RuleBasedPolicy())
    timing = planner.last_timing()
    budget = planner.settings().rrt_max_iterations
    text = diagnostics_text(trajectory)

    assert trajectory.valid is False
    assert "rrt_exhausted@seg=0" in text, text
    assert "rrt_goal_in_collision" not in text, text
    assert timing["rrt_iterations"] == budget, (timing["rrt_iterations"], budget)
    assert timing["rrt_segments"] == 0
    assert transitions(trajectory) == []

    exhausted = segment_diagnostics(trajectory, "rrt_exhausted@seg=0")
    assert len(exhausted) == 1, exhausted
    assert f"iterations={budget}" in exhausted[0], exhausted[0]
    assert f"budget={budget}" in exhausted[0], exhausted[0]


# ---------------------------------------------------------------------------
# E3/E4: the aggregate warning and the endpoint attribution
# ---------------------------------------------------------------------------
def test_endpoint_attribution_survives_the_fallback_switch():
    """E4: turning the fallback off must not hide *why* the segment is blocked.

    The endpoint probe used to live inside the fallback branch, so with
    `enable_rrt_fallback=False` the user got "1 of 1 segments are not collision
    free" and nothing else -- no hint that the station configuration itself
    collides. Attribution is a verdict, not a fallback feature.
    """
    planner, scene, poses = enclosure_planner(65.0)
    settings = planner.settings()
    settings.enable_rrt_fallback = False
    planner.set_settings(settings)
    # NOTE: with the fallback off the *branch repair* still runs (it is a verdict
    # fix, not a fallback feature), so `half = 65` on its own no longer produces a
    # colliding goal. The sealed pose does: every IK branch of it collides.
    kinematics, poses, report = enclosure_report()
    scene = core.Scene()
    scene.workpiece = box(tuple(np.array(poses[1].position)), 50.0, "sealed")
    planner = _fallback_planner(scene, report, kinematics, seed=42,
                                fallback=False)

    trajectory = planner.plan([toy_target()], poses, scene,
                              core.RuleBasedPolicy())
    timing = planner.last_timing()
    text = diagnostics_text(trajectory)
    warnings = " ".join(trajectory.warnings)

    assert trajectory.valid is False
    assert "rrt_goal_in_collision@seg=0" in text, text
    assert "branches_tried=" in text, text
    # No search ran, so no budget was spent and no counter moved.
    assert timing["rrt_iterations"] == 0
    assert timing["rrt_paths_produced"] == 0
    assert timing["rrt_segments"] == 0
    # ... and the aggregate warning must not ask the user to use the fallback it
    # was told to disable.
    assert "(RRT fallback: disabled by settings)" in warnings, warnings

    # `stationConfigurationFree` must not keep claiming the stations are fine
    # while a segment says they are not: `valid` is false for the right reason.
    assert trajectory.warnings, "the warning channel must not be empty here"


@pytest.mark.parametrize(("case", "expected"), [
    ("disabled", "disabled by settings"),
    ("exhausted", "exhausted budget"),
    ("infeasible", "proved infeasible - see segment diagnostics"),
])
def test_aggregate_warning_names_the_real_cause(case, expected):
    """E3: the `collision_detected` trunk must not prescribe the fallback.

    It said "…require the T04-2b RRT fallback" in three states where that advice
    is wrong: the caller disabled it, it already spent its budget, or it was
    proved useless. The warning is what the CLI prints, so it is the first thing
    the user reads.

    Two further suffixes exist and have no case here, because no legal input
    produces the rungs they belong to: `rrt_paths_all_rejected` ("all produced
    paths were rejected - see segment diagnostics", reachable only through the
    axis-path 1 ulp hole) and `rrt_search_returned_early` ("a caller invariant is
    broken - see segment diagnostics", unreachable by the proof at the
    `iterations <= 0` break). The sixth suffix, the bare "see segment
    diagnostics", is the fallthrough and is likewise unexercised.
    """
    if case == "disabled":
        planner, scene, poses = enclosure_planner(65.0)
        settings = planner.settings()
        settings.enable_rrt_fallback = False
        planner.set_settings(settings)
    elif case == "exhausted":
        planner, scene, poses = enclosure_planner(63.0, step_rad=TINY_STEP_RAD)
    else:
        kinematics, poses, report = enclosure_report()
        scene = core.Scene()
        scene.workpiece = box(tuple(np.array(poses[1].position)), 50.0, "sealed")
        planner = _fallback_planner(scene, report, kinematics, seed=42)

    trajectory = planner.plan([toy_target()], poses, scene,
                              core.RuleBasedPolicy())
    aggregate = [warning for warning in trajectory.warnings
                 if warning.startswith("collision_detected:")]
    assert len(aggregate) == 1, trajectory.warnings
    assert f"(RRT fallback: {expected})" in aggregate[0], aggregate[0]
    assert "require" not in aggregate[0], aggregate[0]


def test_the_new_counters_stay_out_of_the_serialised_trajectory():
    """`rrtPathsProduced`/`rrtIterations` are diagnostics, not contract fields.

    Design 03 §7 freezes the trajectory JSON, so the trace-only counters must
    never leak into it (the golden hash would move for a non-behavioural
    reason).
    """
    settings = core.PlannerSettings()
    assert settings.rrt_max_iterations == 5000

    planner, scene, poses = enclosure_planner(63.0)
    trajectory = planner.plan([toy_target()], poses, scene,
                              core.RuleBasedPolicy())
    timing = planner.last_timing()
    payload = trajectory.to_json()
    assert "rrt_paths_produced" in timing
    assert "rrt_iterations" in timing
    assert "rrt_paths_produced" not in payload
    assert "rrt_iterations" not in payload
    assert "rrt_segments" not in payload


# ---------------------------------------------------------------------------
# T1: the travel figure must belong to the waypoint that is actually emitted
# ---------------------------------------------------------------------------
# The fixture is a thin plate that blocks exactly one IK branch of the second
# station's sensor pose and leaves another branch of the SAME pose free. That
# makes the segment *survive*, so it exercises the success path -- and before T1
# the success path emitted the station table's travel figure, computed between
# the ORIGINAL branch poses, while the waypoint that went into the trajectory was
# the repaired branch. The two branches reach the same pose only to the IK
# tolerance, so the stale number is wrong by ~2e-11 mm: too small to see at any
# "is the geometry consistent" tolerance, large enough to be detected with a
# discriminant tightened to 1e-12 (see `test_a_repaired_waypoint_reports_...`).
T1_PLATE_CENTRE = (34.888, -80.849, 724.057)
T1_PLATE_HALF = (3.0, 10.0, 10.0)

#: Where the goal-branch repair of the enclosed plate lands when the STATION is
#: the colliding branch instead of the goal (single-station fixture below).
T1_STATION0_PLATE_CENTRE = (76.477, 121.226, 774.139)

#: Pre-fix clearance measurements of the two branches of the fixture's goal pose,
#: taken with an independent kPrecise probe (margin 0). The warm-start branch is
#: INSIDE the plate, the branch the repair picks is well clear of it.
T1_ORIGINAL_BRANCH_CLEARANCE_MM = -55.0
T1_REPAIRED_BRANCH_CLEARANCE_MM = 122.5357

#: `abs=` for the "geometry is consistent" claim.
T1_GEOMETRY_TOLERANCE_MM = 1e-9

#: `abs=` for the "the number was recomputed" claim. See the long comment in
#: `test_a_repaired_waypoint_reports_the_travel_of_the_pose_it_emits`.
T1_RECOMPUTE_TOLERANCE_MM = 1e-12


def slab(centre: tuple[float, float, float],
         half: tuple[float, float, float],
         mesh_id: str = "plate") -> core.Mesh:
    """Axis-aligned box with PER-AXIS half extents (12 triangles).

    `box()` from `test_t04_planner` takes a single `half`, so it cannot express
    the 3 x 10 x 10 mm plate this fixture needs.
    """
    cx, cy, cz = centre
    half_x, half_y, half_z = half
    vertices = []
    for sign_x in (-1.0, 1.0):
        for sign_y in (-1.0, 1.0):
            for sign_z in (-1.0, 1.0):
                vertices.append([cx + sign_x * half_x,
                                 cy + sign_y * half_y,
                                 cz + sign_z * half_z])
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


def slab_clearance_mm(kinematics, q, centre, half) -> float:
    """Independent clearance probe of one configuration against a slab."""
    scene = core.Scene()
    scene.workpiece = slab(centre, half)
    checker = collision_checker(scene)
    frames = kinematics.link_frames(np.array(q, dtype=float))
    capsules = checker.build_link_capsules(frames, 0.0)
    query = checker.make_query(capsules)
    query.mode = core.CollisionMode.PRECISE
    return float(checker.query(query).min_distance_mm)


def t1_planner(require_collision_free: bool = True):
    """The T1 fixture: two stations, the plate blocks one branch of the goal."""
    kinematics, poses, report = enclosure_report()
    scene = core.Scene()
    scene.workpiece = slab(T1_PLATE_CENTRE, T1_PLATE_HALF)
    planner = _fallback_planner(scene, report, kinematics)
    if not require_collision_free:
        # Turning the checks off is the cheapest oracle for the state T1 is about:
        # the same planner, the same scene, no repair -- i.e. the travel figure as
        # the station table computed it.
        settings = planner.settings()
        settings.require_collision_free = False
        planner.set_settings(settings)
    return planner, scene, poses


def t1_run(require_collision_free: bool = True):
    planner, scene, poses = t1_planner(require_collision_free)
    trajectory = planner.plan([toy_target()], poses, scene,
                              core.RuleBasedPolicy())
    return planner, scene, trajectory


def test_the_t1_fixture_saves_the_segment_without_any_rrt():
    """Group 1: the repair alone turns an infeasible goal into a valid segment.

    This is the case the lazy repair exists for, and it must not need the RRT
    fallback: the endpoint was the problem, so fixing the endpoint fixed the
    segment. Pinning `rrt_segments == rrt_iterations == 0` is what separates
    "the branch repair worked" from "the search papered over it".
    """
    planner, _, trajectory = t1_run()
    timing = planner.last_timing()

    assert trajectory.valid is True, list(trajectory.warnings)
    assert len(trajectory.segments) == 1
    assert len(transitions(trajectory)) == 0, "the segment must be a straight line"
    assert trajectory.segments[0].collision_free is True
    assert trajectory.segments[0].diagnostics == []
    assert trajectory.segments[0].requires_rrt_fallback is False

    warning = " ".join(trajectory.warnings)
    assert "station_branch_repaired@seg=0" in warning, trajectory.warnings
    # Two seeds converged (warm start = the colliding branch, zeros = the free
    # one), so the repair stopped at the second -- it does not enumerate the table
    # once it has a free branch.
    assert "branches_tried=2" in warning, trajectory.warnings

    assert timing["rrt_segments"] == 0
    assert timing["rrt_paths_produced"] == 0
    assert timing["rrt_iterations"] == 0
    # Cost of the repair, pinned: one verdict query for the goal, one probe that
    # proves the goal branch itself collides, then the free branch's own verdict
    # and the terminal validation. Nothing on this path is priced per station.
    assert timing["collision_query_calls"] == 66
    assert timing["queries_by_mode"] == [43, 0, 23]
    assert timing["sample_pass_queries"] == 43
    assert timing["validate_pass_queries"] == 23


def test_the_repaired_branch_is_a_different_branch_of_the_same_pose():
    """Group 2: prove the repair is a branch change, not a numerical nudge.

    Without this, group 3 could be satisfied by an IK solution that is 1e-9 away
    from the original -- which would make the travel difference meaningless.
    """
    kinematics, _, _ = enclosure_report()
    _, _, unchecked = t1_run(require_collision_free=False)
    _, _, repaired = t1_run()

    original_q = np.array(unchecked.waypoints[1].q, dtype=float)
    repaired_q = np.array(repaired.waypoints[1].q, dtype=float)

    # The original branch is inside the plate; the repaired one is clear of it.
    assert slab_clearance_mm(kinematics, original_q, T1_PLATE_CENTRE,
                             T1_PLATE_HALF) == pytest.approx(
        T1_ORIGINAL_BRANCH_CLEARANCE_MM, abs=1e-3)
    assert slab_clearance_mm(kinematics, repaired_q, T1_PLATE_CENTRE,
                             T1_PLATE_HALF) == pytest.approx(
        T1_REPAIRED_BRANCH_CLEARANCE_MM, abs=1e-3)

    # A genuine branch change: the joints differ by ~0.94 rad, i.e. an elbow /
    # shoulder flip, not solver noise.
    assert np.max(np.abs(repaired_q - original_q)) > 0.5

    # ... and yet both branches describe the SAME sensor pose, to IK tolerance.
    # That is exactly why the travel figure can be off by 2e-11 mm and still look
    # right at any ordinary tolerance.
    original_pose = np.array(unchecked.waypoints[1].sensor_pose.position,
                             dtype=float)
    repaired_pose = np.array(repaired.waypoints[1].sensor_pose.position,
                             dtype=float)
    assert np.linalg.norm(repaired_pose - original_pose) < 1e-6


def test_a_repaired_waypoint_reports_the_travel_of_the_pose_it_emits():
    """Group 3 (T1): the emitted travel must be measured on the emitted pose.

    Why `abs=1e-12` and not the usual `1e-9`:

      * `1e-9` is a *geometry consistency* tolerance -- "these two numbers describe
        the same motion". The stale figure (computed from the original branch) and
        the recomputed one differ by ~2.3e-11 mm, so at `1e-9` BOTH pass and the
        assertion cannot tell them apart. A test written that way would have been
        green before the fix, i.e. it would not have been a test.
      * `1e-12` is the *recompute-vs-no-recompute discriminant*. It is smaller
        than the only difference the fix can produce (the FK residual between two
        IK branches of one pose, ~1e-11 mm here) and far larger than the
        accumulation noise of the same expression computed twice, so it separates
        the two hypotheses and nothing else.

    The claim is therefore stated twice, on purpose: the emitted value equals the
    distance between the poses in the trajectory (at 1e-12), and it differs from
    the station table's value by more than 1e-12 (which is only true if the
    recompute happened). The extra `1e-9` assertion is not redundant -- it records
    WHY the sharper tolerance is needed.
    """
    _, _, unchecked = t1_run(require_collision_free=False)
    _, _, repaired = t1_run()

    previous_pose = np.array(repaired.waypoints[0].sensor_pose.position,
                             dtype=float)
    emitted_pose = np.array(repaired.waypoints[1].sensor_pose.position,
                            dtype=float)
    emitted_travel = repaired.waypoints[1].travel_from_prev_mm
    stale_travel = unchecked.waypoints[1].travel_from_prev_mm

    # 1. The number matches the motion of the waypoint chain that is emitted.
    assert emitted_travel == pytest.approx(
        float(np.linalg.norm(emitted_pose - previous_pose)),
        abs=T1_RECOMPUTE_TOLERANCE_MM)
    assert repaired.segments[0].cartesian_length_mm == emitted_travel

    # 2. It is NOT the station table's figure: the recompute really happened.
    #    This one depends on a property of the FIXTURE and the solver: the two IK
    #    branches of one pose agree only to ~2e-11 mm here. If it ever goes red,
    #    change the fixture, not the code -- a smaller gap would mean the "stale"
    #    number is also right, i.e. the test stopped discriminating.
    assert abs(emitted_travel - stale_travel) > T1_RECOMPUTE_TOLERANCE_MM

    # 3. But the stale figure is consistent with the same geometry at the usual
    #    tolerance -- which is the whole reason this test needs the discriminant.
    assert stale_travel == pytest.approx(emitted_travel,
                                         abs=T1_GEOMETRY_TOLERANCE_MM)

    # The motion itself is unchanged by the branch repair (same pose, same
    # straight line), so the total travel stays the pinned value.
    assert emitted_travel == pytest.approx(447.216068, abs=1e-6)
    assert repaired.total_travel_mm == pytest.approx(447.216068, abs=1e-6)


def test_a_sealed_first_station_is_repaired_before_any_search():
    """The station-0 form of the same repair, and it needs no RRT either.

    Waypoint 0 has no warm start from a previous waypoint, so its first seed is
    the zero configuration, which converges to the branch the plate blocks. The
    repair then walks the seed table and finds a free branch of the same pose --
    4 seeds deep here, i.e. it really did enumerate.
    """
    kinematics, poses, _ = enclosure_report()
    report = fabricated_report([1], poses, [1.0], [1.0], 1.0)
    scene = core.Scene()
    scene.workpiece = slab(T1_STATION0_PLATE_CENTRE, T1_PLATE_HALF)
    planner = _fallback_planner(scene, report, kinematics)
    trajectory = planner.plan([toy_target()], poses, scene,
                              core.RuleBasedPolicy())
    timing = planner.last_timing()

    assert trajectory.valid is True, list(trajectory.warnings)
    warning = " ".join(trajectory.warnings)
    assert "station_branch_repaired: waypoint=0" in warning, trajectory.warnings
    assert "branches_tried=4" in warning, trajectory.warnings
    assert "no free IK branch" not in warning, trajectory.warnings

    emitted_q = np.array(trajectory.waypoints[0].q, dtype=float)
    assert slab_clearance_mm(kinematics, emitted_q, T1_STATION0_PLATE_CENTRE,
                             T1_PLATE_HALF) > 0.0

    # The repair, not the fallback: one station, no segment, zero iterations.
    assert timing["rrt_segments"] == 0
    assert timing["rrt_iterations"] == 0
    assert timing["collision_query_calls"] == 5
    assert timing["queries_by_mode"] == [0, 0, 5]
