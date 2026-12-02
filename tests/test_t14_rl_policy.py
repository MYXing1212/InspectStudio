# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T14 A: RL policy identity baseline, dead fields, injection, training (v1.1)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

import inspect_core as core

from inspect_studio import agent as agent_contract
from inspect_studio import policies, train_policy
from inspect_studio.cli import _plan_core
from inspect_studio.config import load_config
from inspect_studio.object_axis_plan import make_policy as object_axis_make_policy
from test_t04_planner import golden_scene, make_planner
from test_t13_object_axis_plan import _args, _config, _object_axis

ROOT = Path(__file__).resolve().parents[1]


class _SpyPolicy(core.PlannerPolicy):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.actions = []

    def observe(self, ctx):
        return self.inner.observe(ctx)

    def decide(self, state):
        action = self.inner.decide(state)
        self.actions.append(action.candidate_pose_index)
        return action

    def reward(self, state, action, next_state):
        return self.inner.reward(state, action, next_state)


def _state(gains, travels, gaps=None):
    state = core.PlannerState()
    state.remaining_candidate_indices = list(range(len(gains)))
    state.candidate_gains = list(gains)
    state.candidate_travel_mm = list(travels)
    state.coverage_gap = list(gaps or [0.5])
    state.budget_left = 500.0
    return state


def _sequence(weights_json, state, calls=30):
    policy = core.RlPolicy(weights_json)
    return [policy.decide(state).candidate_pose_index for _ in range(calls)]


def _cli(*args, cwd=ROOT, timeout=300.0):
    # Policy selection is compared across backends, not against a coverage
    # threshold the shipped capability cannot reach at target 1.0.
    if args and args[0] == "run" and "--target-coverage" not in args:
        if "--sensors" not in args and "--scanner-template" not in args:
            args = (*args, "--sensors", str(ROOT / "configs" / "sensors.json"))
        if "--target-coverage" not in args:
            args = (*args, "--target-coverage", "0.85")
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    environment["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, "-m", "inspect_studio", *args], cwd=str(cwd),
        env=environment, capture_output=True, text=True, encoding="utf-8", timeout=timeout,
    )


def test_identity_baseline_matches_rule_decisions():
    scene, target, poses, report = golden_scene()
    rule, rl = _SpyPolicy(core.RuleBasedPolicy()), _SpyPolicy(core.RlPolicy())
    rule_traj = make_planner(scene, report).plan([target], poses, scene, rule)
    rl_traj = make_planner(scene, report).plan([target], poses, scene, rl)
    assert rl_traj.to_json() == rule_traj.to_json()
    assert rl.actions == rule.actions
    assert json.loads(rl.inner.trace_json()) == json.loads(rule.inner.trace_json())
    assert json.loads(rl.inner.weights_json())["gain"] == 1.0
    assert json.loads(rl.inner.weights_json())["travel"] == 0.01


def test_identity_baseline_reproduces_golden_trajectory():
    scene, target, poses, report = golden_scene()
    stored = json.loads((ROOT / "tests" / "data" / "golden_trajectory.json").read_text(encoding="utf-8"))
    payload = json.loads(
        make_planner(scene, report).plan([target], poses, scene, core.RlPolicy()).to_json()
    )
    effort = ("collision_query_count", "ik_solve_count")
    structural = lambda doc: {k: v for k, v in doc.items() if k not in effort}
    assert structural(payload) == structural(stored)
    # 17 top-level keys: the 13 frozen ones plus the four collision-proof
    # bookkeeping keys appended afterwards (see tests/proof_keys.py).
    assert len(payload) == 17
    assert len(payload["waypoints"][0]) == 8
    assert all(len(segment) == 7 for segment in payload["segments"])


def test_epsilon_greedy_is_deterministic_and_seed_dependent():
    state = _state([3.0, 2.0, 1.0, 0.5], [100.0, 200.0, 50.0, 0.0])
    weights = json.dumps({"epsilon": 1.0, "seed": 11})
    assert _sequence(weights, state) == _sequence(weights, state)
    assert _sequence(weights, state) != _sequence(json.dumps({"epsilon": 1.0, "seed": 12}), state)


def test_epsilon_zero_consumes_no_rng():
    state = _state([3.0, 2.0, 1.0, 0.5], [100.0, 200.0, 50.0, 0.0])
    greedy = core.RlPolicy().decide(state).candidate_pose_index
    for seed in (0, 1, 999):
        policy = core.RlPolicy(json.dumps({"epsilon": 0.0, "seed": seed}))
        assert [policy.decide(state).candidate_pose_index for _ in range(3)] == [greedy] * 3


def test_dead_fields_not_used_in_scoring():
    state = _state([2.0, 1.0, 0.5], [0.0, 300.0, 900.0])
    baseline = core.RlPolicy().decide(state).candidate_pose_index
    for ok in (True, False):
        for free in (True, False):
            for budget in (0.0, 1e9):
                state.visibility.ok = ok
                state.collision_free = free
                state.budget_left = budget
                assert core.RlPolicy().decide(state).candidate_pose_index == baseline


def test_weights_json_roundtrip():
    policy = core.RlPolicy(json.dumps({"epsilon": 0.25, "coverageDelta": 0.3, "shaping": True}))
    restored = core.RlPolicy(policy.weights_json())
    assert restored.weights_json() == policy.weights_json()
    with pytest.raises(core.InspectRuntimeError) as excinfo:
        core.RlPolicy(json.dumps({"epsilon": 1.5}))
    assert excinfo.value.args[0]["code"] == "CONFIG_INVALID"


def test_transitions_record_shape():
    scene, target, poses, report = golden_scene()
    on = core.RlPolicy(json.dumps({"record_transitions": True}))
    trajectory = make_planner(scene, report).plan([target], poses, scene, on)
    records = json.loads(on.transitions_json())
    assert len(records) == on.trace_size() == trajectory.measurement_station_count
    for record in records:
        assert set(record) == {"state", "action", "reward", "next_state"}
        assert set(json.loads(core.RlTransitionRecord().to_json())) == set(record)
    off = core.RlPolicy()
    make_planner(scene, report).plan([target], poses, scene, off)
    assert off.transitions_json() == "[]"


def test_cli_policy_rule_is_golden_default(tmp_path):
    default = _cli("run", "--headless", "--out", str(tmp_path / "default"))
    explicit = _cli("run", "--headless", "--policy", "rule", "--out", str(tmp_path / "rule"))
    assert default.returncode == explicit.returncode == 0
    assert default.stdout == explicit.stdout
    payload = json.loads(default.stdout)
    assert "policy" not in json.dumps(payload["trajectory"])
    assert not (tmp_path / "default" / "transitions.json").exists()


def test_rl_policy_applies_on_object_axis_path(monkeypatch, tmp_path):
    calls = []
    real = object_axis_make_policy

    def counting(args):
        calls.append(getattr(args, "policy", "rule"))
        return real(args)

    monkeypatch.setattr("inspect_studio.object_axis_plan.make_policy", counting)
    args = _args()
    args.sensors = str(ROOT / "configs" / "sensors.json")
    args.policy, args.record_transitions, args.policy_weights = "rl", True, None
    planned = _plan_core(args, _config(tmp_path / "rl_axis", [_object_axis()]))
    assert calls == ["rl"] * 3
    assert len(planned["policies"]) == 3
    records = policies.collect_transitions(planned["policies"])
    assert records and all(set(item) == {"state", "action", "reward", "next_state"} for item in records)


def test_agent_schema_unchanged_by_policy_flag():
    schemas = json.loads(agent_contract.dumps_schemas())
    run_plan = next(item for item in schemas["tools"] if item["name"] == "run_plan")
    params = run_plan["parameters"]
    assert params["additionalProperties"] is False
    assert len(params["properties"]) == 7
    assert "policy" not in params["properties"]
    assert "time_law" not in params["properties"]


def test_feature_vector_cpp_python_parity():
    state = _state([2.0, 0.5, 1.5], [0.0, 400.0, 1200.0], [0.1, 0.9])
    state.visibility.ok = True
    payload = json.loads(state.to_json())
    state_json = json.dumps(payload, ensure_ascii=False)
    for index in range(3):
        cpp = core.RlPolicy.feature_vector_from_json(state_json, index)
        assert cpp == pytest.approx(list(policies.build_features(payload, index)), abs=1e-12)


def test_train_linear_q_is_deterministic(tmp_path):
    scene, target, poses, report = golden_scene()
    policy = core.RlPolicy(json.dumps({"record_transitions": True}))
    make_planner(scene, report).plan([target], poses, scene, policy)
    source = json.loads(policy.transitions_json())[0]
    payload = source["state"]
    state_json = json.dumps(payload, ensure_ascii=False)
    for index in range(len(payload["candidate_gains"])):
        assert core.RlPolicy.feature_vector_from_json(
            state_json, index
        ) == pytest.approx(list(policies.build_features(payload, index)), abs=1e-12)
    path = tmp_path / "transitions.json"
    path.write_text(policy.transitions_json(), encoding="utf-8")
    transitions = train_policy.load_transitions(path)
    first = train_policy.fit_linear_q_closed_form(transitions)
    second = train_policy.fit_linear_q_closed_form(transitions)
    assert first == second
    assert all(math.isfinite(value) for value in first.values() if isinstance(value, float))
    out = tmp_path / "weights.json"
    train_policy.save_weights(first, out)
    assert isinstance(core.RlPolicy(out.read_text(encoding="utf-8")), core.RlPolicy)


def test_closed_form_weights_load_without_error(tmp_path):
    state = {
        "candidate_gains": [1.0, 0.5],
        "candidate_travel_mm": [0.0, 200.0],
        "remaining_candidate_indices": [0, 1],
        "coverage_gap": [0.2],
    }
    action = {"candidate_pose_index": 0}
    record = {"state": state, "action": action, "reward": 0.8, "next_state": state}
    weights = train_policy.fit_linear_q_closed_form([record])
    assert weights["travel"] == 0.01
    out = tmp_path / "trained.json"
    train_policy.save_weights(weights, out)
    restored = core.RlPolicy(out.read_text(encoding="utf-8"))
    assert json.loads(restored.weights_json())["travel"] == 0.01
