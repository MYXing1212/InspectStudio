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

`rrt_path_rejected` is the fourth label and belongs to "a path was produced but
terminal validation refused it"; with the shipped predicate contract all three
collision tiers agree on `collided`, so no scenario reaches it today. The label
and the counter invariant that guards it are pinned anyway, so a future
divergence is reported as a rejection instead of as an exhaustion.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

import inspect_core as core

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

#: SHA256 of the golden trajectory JSON with the T04-2c key stripped
#: (docs/design/03 §7). The L3 fix must not touch the no-fallback path.
BASELINE_SHA256 = (
    "7fa01976b32d1c2ea920bdacc2d13421785c428f56b4f2296f055335854eca71")

#: QA's enclosure reproducer (a 12-triangle axis-aligned box).
ENCLOSURE_CENTRE = (177.224, -207.435, 782.342)
ENCLOSURE_QA = [-0.45, 1.34, -1.56, 0.05, 1.31, 0.09]
ENCLOSURE_QB = [1.04, 1.12, -1.08, -0.06, 1.71, -0.11]

MARGIN_MM = 5.0  # configs/robot.json collision.safety_margin_mm

MIN_DISTANCE_RE = re.compile(r"min_distance_mm=(-?\d+\.\d+|-?inf)")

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


def clearance_mm(kinematics, q, half: float) -> float:
    """Independent clearance probe of one configuration (kPrecise)."""
    scene = core.Scene()
    scene.workpiece = box(ENCLOSURE_CENTRE, half, "blocker")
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
    assert hashlib.sha256(stripped.encode("utf-8")).hexdigest() == BASELINE_SHA256

    # No fallback ran, so the new counters stay at zero and the query totals are
    # exactly what T04-2a/2b produced (the endpoint pre-check only runs on a
    # segment that is already blocked).
    timing = planner.last_timing()
    assert timing["rrt_segments"] == 0
    assert timing["rrt_paths_produced"] == 0
    assert timing["rrt_iterations"] == 0
    assert timing["collision_query_calls"] == 35
    assert timing["queries_by_mode"] == [17, 0, 18]


# ---------------------------------------------------------------------------
# QA's enclosure case: the truth is "the goal configuration collides"
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("half", [65.0, 70.0, 75.0])
def test_enclosure_reports_a_colliding_goal_not_a_false_exhaustion(half):
    planner, scene, poses = enclosure_planner(half)
    trajectory = planner.plan([toy_target()], poses, scene,
                              core.RuleBasedPolicy())
    timing = planner.last_timing()
    text = diagnostics_text(trajectory)

    assert trajectory.valid is False
    assert "rrt_goal_in_collision@seg=0" in text, text
    # Rule 10: the budget was not consumed, so "exhausted" would be a lie.
    assert "rrt_exhausted" not in text, text
    assert timing["rrt_iterations"] == 0
    assert timing["rrt_paths_produced"] == 0
    assert timing["rrt_segments"] == 0
    assert transitions(trajectory) == []

    # The claim is checkable, not narrative: the goal configuration the planner
    # actually used is in collision, measured independently with kPrecise.
    goal_q = np.array(trajectory.waypoints[-1].q, dtype=float)
    kinematics = chain()
    clearance = clearance_mm(kinematics, goal_q, half)
    assert clearance <= MARGIN_MM, (clearance, half)

    # ... and the number in the diagnostic is that same measurement. Read it from
    # the endpoint diagnostic itself: `segment_blocked` above is a kFast probe of
    # a different configuration and must not be mistaken for it.
    endpoint = segment_diagnostics(trajectory, "rrt_goal_in_collision@seg=0")
    assert len(endpoint) == 1, endpoint
    match = MIN_DISTANCE_RE.search(endpoint[0])
    assert match is not None, endpoint[0]
    assert float(match.group(1)) == pytest.approx(clearance, abs=1e-6)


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
    for seed in (42, 7, 99, 123, 2024):
        planner, scene, poses = enclosure_planner(65.0, seed=seed)
        trajectory = planner.plan([toy_target()], poses, scene,
                                  core.RuleBasedPolicy())
        text = diagnostics_text(trajectory)
        assert trajectory.valid is False
        assert "rrt_goal_in_collision@seg=0" in text, (seed, text)
        assert "rrt_exhausted" not in text, (seed, text)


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
    return out


def test_rrt_exhausted_implies_the_budget_was_really_consumed():
    """Design 03 §3 rule 10: `rrt_exhausted` must never be an inference.

    This is the assertion that would have caught the original defect: the
    enclosure case reported `rrt_exhausted` after 401 of 5000 iterations.
    """
    checked = 0
    for name, planner, scene, poses, target in _scenarios():
        trajectory = planner.plan([target], poses, scene,
                                  core.RuleBasedPolicy())
        timing = planner.last_timing()
        budget = planner.settings().rrt_max_iterations
        text = diagnostics_text(trajectory)
        if "rrt_exhausted" in text:
            assert timing["rrt_iterations"] >= budget, (
                f"{name}: rrt_exhausted after {timing['rrt_iterations']} of "
                f"{budget} iterations -- the diagnostic is lying")
            checked += 1
        else:
            assert timing["rrt_iterations"] < budget, (
                f"{name}: budget fully consumed but no rrt_exhausted recorded")
    assert checked >= 1, "no scenario exercised exhaustion; the invariant is vacuous"


def test_rrt_segments_counts_only_successful_replacements():
    """Design 03 §3 rule 10: `rrtSegments` is the evidence the fallback ran."""
    for name, planner, scene, poses, target in _scenarios():
        trajectory = planner.plan([target], poses, scene,
                                  core.RuleBasedPolicy())
        timing = planner.last_timing()
        inserted = transitions(trajectory)
        text = diagnostics_text(trajectory)
        if inserted:
            assert timing["rrt_segments"] >= 1, name
        else:
            assert timing["rrt_segments"] == 0, (
                f"{name}: rrt_segments={timing['rrt_segments']} but the "
                f"trajectory contains no transition waypoint")
        # Produced paths are never fewer than replacements, and every path that
        # was produced without replacing a segment must be labelled as rejected
        # -- never silently dropped.
        assert timing["rrt_paths_produced"] >= timing["rrt_segments"], name
        if timing["rrt_paths_produced"] > timing["rrt_segments"]:
            assert "rrt_path_rejected" in text, (
                f"{name}: {timing['rrt_paths_produced']} paths produced but "
                f"only {timing['rrt_segments']} replaced and nothing was "
                f"labelled rrt_path_rejected")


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
