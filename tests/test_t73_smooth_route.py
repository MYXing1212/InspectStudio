# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T73: continuous joint-space route planner (beam walk) unit tests.

Uses a tiny 2-DOF synthetic coverage model so the tests are fast and do not
depend on a specific robot, scanner or part.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from inspect_studio.smooth_route import (  # noqa: E402
    SmoothRouteResult,
    SmoothRouteSettings,
    _BeamState,
    _joint_jump_deg,
    _prune_route,
    plan_smooth_route,
)

LIMITS = [(-0.5, 2.2), (-0.5, 0.5)]


def _points(count: int = 6, spacing: float = 0.3) -> np.ndarray:
    return np.array([[index * spacing, 0.0] for index in range(count)], dtype=float)


def _evaluate(points: np.ndarray, radius: float = 0.18):
    def evaluate_many(poses):
        rows = np.zeros((len(poses), len(points)), dtype=float)
        for index, pose in enumerate(poses):
            distance = np.linalg.norm(points - np.asarray(pose, float)[None, :], axis=1)
            rows[index, distance <= radius] = 1.0
        return rows

    return evaluate_many


def _identity(q):
    return np.asarray(q, dtype=float)


def _settings(**overrides):
    base = dict(
        max_joint_step_deg=30.0,
        samples_per_step=48,
        max_stations=10,
        beam_width=2,
        branch_per_state=2,
        refine_sweeps=0,
        time_budget_s=30.0,
    )
    base.update(overrides)
    return SmoothRouteSettings(**base)


def _run(seed=(0.0, 0.0), **overrides):
    points = _points()
    return plan_smooth_route(
        dof=2,
        limits=LIMITS,
        forward=_identity,
        evaluate_many=_evaluate(points),
        seed_joint=np.asarray(seed, dtype=float),
        goal_mask=np.ones(len(points), dtype=bool),
        rng=np.random.default_rng(7),
        settings=_settings(**overrides),
    )


def test_walk_covers_line_of_points_with_bounded_steps():
    result = _run()
    assert isinstance(result, SmoothRouteResult)
    assert result.reached_goal
    assert result.stopped_reason == "goal_covered"
    assert len(result.stations) >= 2
    assert np.allclose(result.stations[0], [0.0, 0.0])
    assert len(result.steps_deg) == len(result.stations) - 1
    limit = 30.0 + 1e-6
    for index in range(1, len(result.stations)):
        jump = _joint_jump_deg(result.stations[index], result.stations[index - 1])
        assert jump <= limit
        assert result.steps_deg[index - 1] == pytest.approx(jump, abs=1e-6)
    summary = result.summary(goal_points=6)
    assert summary["covered_points"] == 6
    assert summary["max_jump_deg"] <= limit
    assert set(summary) >= {
        "stations",
        "covered_points",
        "steps_deg",
        "max_jump_deg",
        "stopped_reason",
    }


def test_walk_is_deterministic_for_same_seed():
    first = _run()
    second = _run()
    assert len(first.stations) == len(second.stations)
    for left, right in zip(first.stations, second.stations):
        assert np.allclose(left, right)


def test_walk_respects_hard_gate_callbacks():
    points = _points()

    def valid(q):
        return bool(np.asarray(q)[0] <= 0.6)

    def station_ok(q, pose):
        return bool(np.asarray(q)[1] <= 0.05)

    result = plan_smooth_route(
        dof=2,
        limits=LIMITS,
        forward=_identity,
        evaluate_many=_evaluate(points),
        seed_joint=np.zeros(2),
        goal_mask=np.ones(len(points), dtype=bool),
        rng=np.random.default_rng(3),
        valid=valid,
        station_ok=station_ok,
        settings=_settings(max_stations=8),
    )
    assert not result.reached_goal
    for station in result.stations:
        assert station[0] <= 0.6 + 1e-9
        assert station[1] <= 0.05 + 1e-9
    assert int(result.covered.sum()) < len(points)
    assert int(result.covered.sum()) >= 1


def test_walk_stops_at_station_cap_and_time_budget():
    capped = _run(max_stations=1)
    assert capped.stopped_reason == "max_stations"
    assert len(capped.stations) == 1
    assert int(capped.covered.sum()) < 6

    expired = plan_smooth_route(
        dof=2,
        limits=LIMITS,
        forward=_identity,
        evaluate_many=_evaluate(_points()),
        seed_joint=np.zeros(2),
        goal_mask=np.ones(6, dtype=bool),
        rng=np.random.default_rng(1),
        settings=_settings(time_budget_s=0.0),
        clock=lambda: 0.0,
    )
    assert expired.stopped_reason == "time_budget"
    assert len(expired.stations) == 1


def test_prune_route_removes_redundant_stations_only_within_step_bound():
    station_a = np.array([0.0, 0.0])
    station_mid = np.array([0.1, 0.0])
    station_b = np.array([0.2, 0.0])
    mask_a = np.array([True, False, False])
    mask_mid = np.array([False, True, False])  # subset of b: no exclusive point
    mask_b = np.array([False, True, True])
    goal = np.array([True, True, True])
    state = _BeamState(
        stations=[station_a, station_mid, station_b],
        masks=[mask_a, mask_mid, mask_b],
        covered=goal.copy(),
        steps_deg=[
            _joint_jump_deg(station_a, station_mid),
            _joint_jump_deg(station_mid, station_b),
        ],
        joint_travel=0.2,
    )
    pruned = _prune_route(state, goal, math.radians(20.0))
    assert len(pruned.stations) == 2
    assert np.allclose(pruned.stations[0], station_a)
    assert np.allclose(pruned.stations[1], station_b)
    assert bool((pruned.covered & goal).all())

    far_mid = np.array([0.25, 0.0])
    station_c = np.array([0.5, 0.0])
    state_far = _BeamState(
        stations=[station_a, far_mid, station_c],
        masks=[mask_a, mask_mid, mask_b],
        covered=goal.copy(),
        steps_deg=[
            _joint_jump_deg(station_a, far_mid),
            _joint_jump_deg(far_mid, station_c),
        ],
        joint_travel=0.5,
    )
    kept = _prune_route(state_far, goal, math.radians(20.0))
    assert len(kept.stations) == 3  # bridge 0.5 rad > 20 deg bound


def test_goal_anchors_carry_walk_across_zero_gain_gap():
    points = np.array([[0.0, 0.0], [2.0, 0.0]], dtype=float)
    common = dict(
        dof=2,
        limits=LIMITS,
        forward=_identity,
        evaluate_many=_evaluate(points),
        seed_joint=np.zeros(2),
        goal_mask=np.ones(2, dtype=bool),
        rng=np.random.default_rng(11),
        settings=_settings(max_joint_step_deg=15.0, max_stations=24),
    )
    without = plan_smooth_route(**common)
    assert not without.reached_goal
    anchors = [np.array([[0.0, 0.0]]), np.array([[2.0, 0.0]])]
    with_anchors = plan_smooth_route(goal_anchors=anchors, **common)
    assert with_anchors.reached_goal
    assert int(with_anchors.covered.sum()) == 2
    bound = 15.0 + 1e-6
    for index in range(1, len(with_anchors.stations)):
        assert (
            _joint_jump_deg(with_anchors.stations[index], with_anchors.stations[index - 1])
            <= bound
        )
