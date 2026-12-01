# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T04 verdict-contract tests: `valid=true` must never be vacuous.

Run from the repository root:
    python -m pytest tests/test_t04_verdict_contract.py -v

Three invariants, in the order they are worth having:

    I1-b  require_collision_free == false  =>  collision_query_count == 0
          The surgical boundary of E6. The opt-out reports a downgrade; it must
          not quietly start measuring. If someone "fixes" E6 by running the
          checker anyway, this goes red.
    I2    valid  =>  collision_triangle_count > 0, else `no_collision_geometry`
          "Checked and found free" vs "there was nothing to check".
    I1-a  require_collision_free == true   =>  valid => collision_query_count >= 1
          A `valid=true` that issued zero queries is not a verdict either.

The three states these guard (E6 opt-out, E8 empty geometry, E7 axis
infeasibility) all share one shape: the report looked fine because the question
was never asked. That is the same defect class as §2.0's "a verification
threshold must not collapse into a tautology".
"""

from __future__ import annotations

import pytest

import numpy as np

import inspect_core as core

from test_t04_planner import (  # noqa: I001  (helpers live next to us)
    blocked_setup,
    chain,
    collision_checker,
    fabricated_report,
    golden_scene,
    make_planner,
    toy_target,
)

#: The aggregate warnings that qualify a `valid=true`.
CERTIFICATE_WARNINGS = ("collision_check_disabled", "no_collision_geometry")


def _payload(scene, report, checker=None, *, require_collision_free=True,
             kinematics=None):
    """Plan the golden target/pose set against a (possibly empty) scene."""
    _, target, poses, _ = golden_scene()
    planner = make_planner(scene, report, kinematics=kinematics,
                           checker=checker)
    settings = planner.settings()
    settings.require_collision_free = require_collision_free
    planner.set_settings(settings)
    trajectory = planner.plan([target], poses, scene, core.RuleBasedPolicy())
    return planner, trajectory


def test_opt_out_never_issues_a_query():
    """I1-b: with the check switched off, the count is EXACTLY zero."""
    scene, _, _, report = golden_scene()
    planner, trajectory = _payload(scene, report, require_collision_free=False)

    assert trajectory.valid is True
    assert trajectory.collision_query_count == 0, (
        "the opt-out must not issue collision queries: reporting a downgrade is "
        "not the same as silently measuring anyway")
    assert all(segment.collision_free for segment in trajectory.segments)


def test_opt_out_is_announced_on_the_trajectory():
    """E6: `valid=true` with the check off must carry its own caveat.

    Pre-fix baseline, measured on the same fixture: `collision_query_count == 0`
    and the opt-out now carries explicit proof-limit warnings. Only the second
    number moved, and that is deliberate -- the fix is a disclosure, not a
    behaviour change. If `collision_query_count` ever starts moving here,
    ever starts moving here, someone has "fixed" E6 by measuring anyway, and
    `test_opt_out_never_issues_a_query` (I1-b) is the trip wire.
    """
    scene, _, _, _ = golden_scene()
    _, trajectory = _payload(scene, _multi_station_report(),
                             require_collision_free=False)

    aggregate = [warning for warning in trajectory.warnings
                 if warning.startswith("collision_check_disabled:")]
    assert len(aggregate) == 1, trajectory.warnings
    assert "not certified collision free" in aggregate[0], aggregate[0]
    # The segment-level trace stays (design 02 requires it); the trajectory-level
    # warning is an addition, not a replacement.
    assert any("collision_check_disabled_by_settings" in line
               for segment in trajectory.segments
               for line in segment.diagnostics)


def test_a_scene_without_geometry_is_never_a_certificate():
    """E8 + I2: 0 collision triangles makes every `collision_free` vacuous."""
    empty = core.Scene()
    checker = collision_checker(empty)
    assert checker.triangle_count() == 0

    scene, _, _, report = golden_scene()
    planner, trajectory = _payload(empty, report, checker=checker)

    assert planner.collision_triangle_count() == 0
    assert trajectory.valid is True  # correct answer to the question asked...
    aggregate = [warning for warning in trajectory.warnings
                 if warning.startswith("no_collision_geometry:")]
    assert len(aggregate) == 1, trajectory.warnings  # ... but not a certificate
    assert "not a collision certificate" in aggregate[0], aggregate[0]


def _multi_station_report():
    """A hand-shaped report for the tests that need segments.

    P0-c's radiometric default can cover the golden grid from a single station,
    which removes every segment. The verdict-contract claims about per-segment
    diagnostics must stay testable, so those tests supply a report with the
    historical three-station selection instead of depending on imaging values.
    """
    _, _, poses, _ = golden_scene()
    return fabricated_report([22, 16, 17], poses, [1.0, 1.0, 1.0], [1.0], 1.0)


#: The golden happy path's effort after P0-c (one radiometric station), measured
#: once and used as E8's yardstick: an empty scene must cost exactly this much
#: and conclude nothing from it. Before P0-c: 35 / [17, 0, 18] / 17 / 18.
GOLDEN_QUERY_COUNT = 1
GOLDEN_BY_MODE = [0, 0, 1]
GOLDEN_SAMPLE_QUERIES = 0
GOLDEN_VALIDATE_QUERIES = 1


def test_the_empty_scene_paid_the_full_price_for_nothing():
    """E8's pre-fix baseline, as numbers rather than as an anecdote.

    Before the fix this run reported `valid=true` and `warnings==[]`: a clean bill
    of health for a scene with nothing in it. The effort, however, was paid in
    full and is IDENTICAL to the golden happy path's -- same FK + capsule builds,
    same BVH queries, same split across the two passes:

        | scene           | queries | kFast | kPrecise | fk_capsule_calls | triangles |
        |-----------------|---------|-------|----------|------------------|-----------|
        | golden (2 tri)  |       1 |     0 |        1 |                1 |         2 |
        | empty (0 tri)   |       1 |     0 |        1 |                1 |         0 |

    Same cost, opposite conclusion. That is what "checked and found free" versus
    "there was nothing to check" looks like from the inside: the counters cannot
    tell them apart (they are equal), so the ONLY place E8 could be caught is the
    verdict text. A cheap empty-scene run would have been a hint, but a hint is
    not a guarantee -- and here there is not even a hint.

    DO NOT treat 1 as a universal constant. The query count grows with the number
    of stations, not with the number of triangles: the same E8 defect measured on
    the pre-P0-c three-station fixture gave `cqc=35`, on the current one-station
    fixture it is 1, and on a two-station detour fixture 71. What is constant is
    the RELATION (empty scene == golden scene, per-scenario), which is why it is
    asserted that way here.
    """
    empty = core.Scene()
    report = golden_scene()[3]
    bare_planner, bare = _payload(empty, report,
                                  checker=collision_checker(empty))
    bare_timing = bare_planner.last_timing()

    assert bare.valid is True
    assert bare_planner.collision_triangle_count() == 0
    # Identical effort to the golden path -- not "cheaper because there was
    # nothing to hit".
    assert bare.collision_query_count == GOLDEN_QUERY_COUNT
    assert bare_timing["collision_query_calls"] == GOLDEN_QUERY_COUNT
    assert bare_timing["queries_by_mode"] == GOLDEN_BY_MODE
    assert bare_timing["sample_pass_queries"] == GOLDEN_SAMPLE_QUERIES
    assert bare_timing["validate_pass_queries"] == GOLDEN_VALIDATE_QUERIES
    # One FK + capsule build per query: the geometry was really built and really
    # queried, it just had no triangles in it.
    assert bare_timing["fk_capsule_calls"] == GOLDEN_QUERY_COUNT

    # Now the golden scene, to show the effort really is the same number.
    scene, _, _, report = golden_scene()
    golden_planner, golden = _payload(scene, report)
    golden_timing = golden_planner.last_timing()
    assert golden_planner.collision_triangle_count() == 2
    assert golden.collision_query_count == GOLDEN_QUERY_COUNT
    assert golden_timing["queries_by_mode"] == GOLDEN_BY_MODE
    assert golden_timing["fk_capsule_calls"] == GOLDEN_QUERY_COUNT

    # The default planner records the deferred continuous-proof boundary while
    # preserving sampled feasibility.
    assert any("collision_proof_partial" in warning
               for warning in golden.warnings)
    bare_starts = [warning.split(":")[0] for warning in bare.warnings]
    assert "no_collision_geometry" in bare_starts, bare.warnings
    assert "collision_proof_partial" in bare_starts, bare.warnings


def test_valid_implies_geometry_and_queries():
    """I2 + I1-a over every scenario that can produce a `valid=true`."""
    scenarios = []

    scene, _, _, report = golden_scene()
    scenarios.append(("golden", *_payload(scene, report)))

    empty = core.Scene()
    scenarios.append(("empty_geometry",
                      *_payload(empty, report, checker=collision_checker(empty))))

    scene, _, _, report = golden_scene()
    scenarios.append(("opt_out",
                      *_payload(scene, report, require_collision_free=False)))

    scene, target, poses, report, kinematics = blocked_setup()
    planner = make_planner(scene, report, kinematics=kinematics)
    settings = planner.settings()
    settings.enable_rrt_fallback = True
    settings.rrt_max_iterations = 5000
    planner.set_settings(settings)
    scenarios.append(("detour", planner,
                      planner.plan([target], poses, scene,
                                   core.RuleBasedPolicy())))

    for name, planner, trajectory in scenarios:
        if not trajectory.valid:
            continue
        certificates = [warning for warning in trajectory.warnings
                        if warning.startswith(CERTIFICATE_WARNINGS)]
        if planner.collision_triangle_count() == 0:
            assert any(warning.startswith("no_collision_geometry")
                       for warning in certificates), (name, trajectory.warnings)
        else:
            assert certificates == [], (name, trajectory.warnings)
        if planner.settings().require_collision_free:
            assert trajectory.collision_query_count >= 1, (
                f"{name}: valid=true with zero collision queries is not a "
                f"verdict")
        else:
            assert trajectory.collision_query_count == 0, name


def test_the_two_certificate_warnings_are_independent():
    """Both can apply at once: the opt-out AND an empty scene.

    Two facts, two warnings -- collapsing them would hide one behind the other.
    """
    empty = core.Scene()
    report = golden_scene()[3]
    _, trajectory = _payload(empty, report, checker=collision_checker(empty),
                             require_collision_free=False)

    starts = [warning.split(":")[0] for warning in trajectory.warnings]
    assert "collision_check_disabled" in starts, trajectory.warnings
    assert "no_collision_geometry" in starts, trajectory.warnings
    assert trajectory.collision_query_count == 0


def test_an_unchecked_valid_trajectory_still_plans_real_waypoints():
    """The caveat must qualify a real trajectory, not mask an empty one."""
    scene, _, _, _ = golden_scene()
    _, trajectory = _payload(scene, _multi_station_report(),
                             require_collision_free=False)

    assert trajectory.measurement_station_count >= 1
    assert len(trajectory.segments) == len(trajectory.waypoints) - 1
    assert trajectory.total_travel_mm > 0.0
    # Stations are still solved by IK: switching the *collision* check off must
    # not switch the kinematics off.
    assert trajectory.ik_solve_count >= trajectory.measurement_station_count


@pytest.mark.parametrize("require_collision_free", [True, False])
def test_opt_out_is_the_only_thing_that_changes_the_query_count(
        require_collision_free):
    """Same scene, same report: the only difference is the query count."""
    scene, _, _, report = golden_scene()
    _, trajectory = _payload(scene, report,
                             require_collision_free=require_collision_free)

    assert trajectory.valid is True
    if require_collision_free:
        assert trajectory.collision_query_count == GOLDEN_QUERY_COUNT
        assert not [warning for warning in trajectory.warnings
                    if warning.startswith(CERTIFICATE_WARNINGS)]
    else:
        assert trajectory.collision_query_count == 0


def test_the_planner_exposes_the_geometry_counts():
    """I2 needs a queryable count; it must not be inferred from the scene.

    The count is only meaningful after `plan()` has built the BVH (before that the
    planner holds an unbuilt checker over the same scene, and `triangleCount()`
    is 0 by construction -- which is precisely why E8's check runs at the end of
    `plan()` and not at construction time).
    """
    scene, _, _, report = golden_scene()
    planner, trajectory = _payload(scene, report)
    assert trajectory.valid is True
    assert planner.collision_triangle_count() > 0
    assert planner.collision_bvh_node_count() > 0

    empty = core.Scene()
    bare, bare_trajectory = _payload(empty, report,
                                     checker=collision_checker(empty))
    assert bare_trajectory.valid is True
    assert bare.collision_triangle_count() == 0
    assert bare.collision_bvh_node_count() == 0


def test_opt_out_switches_off_collisions_not_kinematics():
    """A reachable station is still solved and still planned.

    "Not checking collisions" must never become "not checking anything": the
    opt-out drops only the collision filter (which is why a station set built with
    it is a SUPERSET of the checked one, and why E7's warning has to say how many
    axis grid points were actually tried).
    """
    kinematics = chain()
    pose = kinematics.forward_kinematics(
        np.array([0.0, 1.5, -0.9, 0.0, 1.4, 0.0], dtype=float))
    report = fabricated_report([0], [pose], [1.0], [1.0], 1.0)

    scene = core.Scene()
    planner = make_planner(scene, report, kinematics=kinematics,
                           checker=collision_checker(scene))
    settings = planner.settings()
    settings.require_collision_free = False
    planner.set_settings(settings)
    trajectory = planner.plan([toy_target()], [pose], scene,
                              core.RuleBasedPolicy())

    assert trajectory.measurement_station_count == 1
    assert trajectory.valid is True
    assert trajectory.collision_query_count == 0
    assert trajectory.ik_solve_count >= 1
