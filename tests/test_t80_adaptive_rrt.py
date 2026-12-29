"""T80: FLIT*-inspired adaptive RRT-Connect sampling for turntable avoidance."""

from __future__ import annotations

import json

import numpy as np
import pytest

from inspect_studio import object_axis_plan as oap


class _FakeChain:
    dof_value = 2

    def dof(self) -> int:
        return self.dof_value

    def to_json(self) -> str:
        return json.dumps(
            {
                "joints": [
                    {"q_min": -3.1, "q_max": 3.1},
                    {"q_min": -3.1, "q_max": 3.1},
                ]
            }
        )


class _CorridorSweep:
    """Two-lane corridor: start -> goal is blocked except through a side lane."""

    def free_at(self, q, theta) -> bool:
        values = np.asarray(q, dtype=float).reshape(-1)
        if not np.all(np.isfinite(values)):
            return False
        return bool(
            abs(float(values[1])) > 1.8
            or abs(float(values[0])) < 0.2
            or abs(float(values[0]) - 1.0) < 0.2
        )


class _BlockedSweep:
    """Only the exact start and goal configurations are collision free."""

    def __init__(self, allow_endpoints: bool = True) -> None:
        self.allow_endpoints = allow_endpoints
        self.calls = 0

    def free_at(self, q, theta) -> bool:
        self.calls += 1
        if not self.allow_endpoints:
            return False
        values = np.asarray(q, dtype=float).reshape(-1)
        start = np.allclose(values, [0.0, 0.0], atol=1e-12)
        goal = np.allclose(values, [1.0, 0.0], atol=1e-12)
        return bool(start or goal)


def test_adaptive_rrt_finds_path_in_corridor_and_reports_sampling_stats() -> None:
    sweep = _CorridorSweep()
    chain = _FakeChain()
    stats: dict = {}
    path = oap._joint_rrt_connect(
        sweep,
        chain,
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0],
        np.random.default_rng(11),
        step_rad=0.3,
        dense_step=0.05,
        max_iterations=160,
        stats=stats,
    )
    assert path is not None
    assert np.allclose(path[0], [0.0, 0.0])
    assert np.allclose(path[-1], [1.0, 0.0])
    assert stats["succeeded"] is True
    assert stats["stop_reason"] == "connected"
    assert stats["iterations"] > 0
    assert stats["samples"] >= stats["iterations"]
    assert 0.0 < stats["invalid_sample_rate"] < 1.0
    assert stats["base_step_rad"] == pytest.approx(0.3)
    # Rejections must shrink the steer step below the nominal base step.
    assert stats["final_step_rad"] < stats["base_step_rad"]
    assert stats["max_batch"] >= 2
    for left, right in zip(path[:-1], path[1:]):
        for ratio in np.linspace(0.0, 1.0, 7):
            point = left + (right - left) * ratio
            assert sweep.free_at(point, [0.0])


def test_adaptive_rrt_failure_shrinks_step_and_widens_batch() -> None:
    sweep = _BlockedSweep()
    stats: dict = {}
    path = oap._joint_rrt_connect(
        sweep,
        _FakeChain(),
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0],
        np.random.default_rng(3),
        step_rad=0.3,
        dense_step=0.05,
        max_iterations=60,
        stats=stats,
    )
    assert path is None
    assert stats["succeeded"] is False
    assert stats["stop_reason"] == "max_iterations"
    # Persistent rejection drives the adaptive signal to its floor/ceiling.
    assert stats["invalid_sample_rate"] == pytest.approx(1.0)
    assert stats["final_step_rad"] == pytest.approx(0.3 * 0.55)
    assert stats["max_batch"] == 3
    assert stats["samples"] == stats["rejected_samples"]
    assert stats["samples"] > stats["iterations"]
    assert stats["nodes"] == 2


def test_adaptive_rrt_is_deterministic_for_same_seed() -> None:
    sweep = _CorridorSweep()
    first_stats: dict = {}
    second_stats: dict = {}
    first = oap._joint_rrt_connect(
        sweep, _FakeChain(), [0.0, 0.0], [1.0, 0.0], [0.0],
        np.random.default_rng(21), step_rad=0.3, stats=first_stats,
    )
    second = oap._joint_rrt_connect(
        sweep, _FakeChain(), [0.0, 0.0], [1.0, 0.0], [0.0],
        np.random.default_rng(21), step_rad=0.3, stats=second_stats,
    )
    assert first is not None and second is not None
    assert len(first) == len(second)
    for left, right in zip(first, second):
        assert np.allclose(left, right)
    assert first_stats == second_stats


def test_adaptive_rrt_endpoint_collision_and_dimension_mismatch_stats() -> None:
    stats: dict = {}
    result = oap._joint_rrt_connect(
        _BlockedSweep(allow_endpoints=False),
        _FakeChain(),
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0],
        np.random.default_rng(1),
        stats=stats,
    )
    assert result is None
    assert stats["stop_reason"] == "endpoint_collision"
    assert stats["succeeded"] is False

    stats = {}
    result = oap._joint_rrt_connect(
        _BlockedSweep(),
        _FakeChain(),
        [0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0],
        np.random.default_rng(1),
        stats=stats,
    )
    assert result is None
    assert stats["stop_reason"] == "dimension_mismatch"


def test_plan_arm_leg_forwards_stats_when_fallback_rrt_fails() -> None:
    stats: dict = {}
    leg = oap._plan_arm_leg(
        _BlockedSweep(allow_endpoints=False),
        _FakeChain(),
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0],
        np.random.default_rng(5),
        0.05,
        stats=stats,
    )
    assert leg is None
    assert stats["stop_reason"] == "endpoint_collision"


class _DetourSweep:
    """Minimal sweep double for the table-detour fast path."""

    class _Axis:
        limit_min = -3.141592653589793
        limit_max = 3.141592653589793

    axes = [_Axis()]
    kinds = ["rotational"]

    def check_sweep(
        self, q, theta_from, theta_to, step_deg=4.0, swept=False, linear_step=5.0
    ):
        return True, 12.5, None

    def free_at(self, q, theta) -> bool:
        return True


def test_turntable_detour_records_adaptive_rrt_stats(monkeypatch) -> None:
    calls = []

    def fake_rrt(sweep, chain, start, goal, theta, rng, **kwargs):
        calls.append(dict(kwargs))
        stats = kwargs.get("stats")
        if stats is not None:
            stats.update(
                {
                    "succeeded": True,
                    "stop_reason": "connected",
                    "samples": 7,
                    "rejected_samples": 3,
                    "invalid_sample_rate": 3.0 / 7.0,
                    "max_batch": 2,
                }
            )
        return [np.asarray([0.0, 0.0]), np.asarray([1.0, 0.0])]

    monkeypatch.setattr(oap, "_joint_rrt_connect", fake_rrt)
    monkeypatch.setattr(oap, "_segment_frames_free", lambda *args, **kwargs: True)
    detour = oap._plan_turntable_detour(
        _DetourSweep(),
        _FakeChain(),
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0],
        0.05,
    )
    assert detour is not None
    assert calls and calls[0]["stats"] is not None
    assert detour["clearance_mm"] == pytest.approx(12.5)
    assert len(detour["rrt_stats"]) == 1
    assert detour["rrt_stats"][0]["samples"] == 7
    assert detour["rrt_stats"][0]["max_batch"] == 2
    assert detour["path"][0] == [0.0, 0.0]
    assert detour["path"][-1] == [1.0, 0.0]
