# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Policy factory and the single training/inference feature contract (T14).

The default is ``rule`` so the golden path never depends on RL equivalence.
Both planner injection points call :func:`make_policy`; ``build_features`` is
the only Python-side definition of the scoring features (design/08 v1.1 §A.6).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import inspect_core as core
import numpy as np

from .config import ConfigError

__all__ = ["build_features", "collect_transitions", "make_policy"]

FEATURE_NAMES = ("gain", "coverageDelta", "stepCost", "bias")


def make_policy(args: Any) -> Any:
    """Builds the policy named by ``--policy`` from a CLI Namespace."""
    name = getattr(args, "policy", "rule") or "rule"
    if name == "rule":
        return core.RuleBasedPolicy()
    if name != "rl":
        raise ConfigError(
            f"unknown planner policy {name!r}; expected rule or rl", field="--policy"
        )
    path = getattr(args, "policy_weights", None)
    if path:
        try:
            text = Path(path).read_text(encoding="utf-8-sig")
        except OSError as exc:
            # A typo'd or unreadable path is a configuration problem, not an
            # internal failure: it must land on CONFIG_INVALID / exit 2 rather
            # than bubbling up to the catch-all INTERNAL handler.
            raise ConfigError(
                f"--policy-weights cannot be read: {exc.strerror or exc}",
                field="--policy-weights",
                violations=[
                    {"field": "--policy-weights", "message": f"unreadable path: {path}"}
                ],
            ) from exc
    else:
        text = "{}"
    try:
        weights = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"--policy-weights is not valid JSON: {exc.msg}", field="--policy-weights"
        ) from exc
    if not isinstance(weights, Mapping):
        raise ConfigError("--policy-weights must contain a JSON object", field="--policy-weights")
    weights = dict(weights)
    if getattr(args, "record_transitions", False):
        weights["record_transitions"] = True
    return core.RlPolicy(json.dumps(weights, ensure_ascii=False))


def build_features(state: Mapping[str, Any], candidate_index: int = 0) -> np.ndarray:
    """Four scoring features for one candidate; mirrors RlPolicy::Score (§A.4.2).

    ``coverageDelta`` uses the remaining gain sum because PlannerState is a
    frozen 11-field contract with no totalGain key; RlPolicy uses the context
    total when observe() supplies it. The contract test pins both forms.
    """
    gains = [float(value) for value in state.get("candidate_gains", [])]
    travels = [float(value) for value in state.get("candidate_travel_mm", [])]
    features = np.zeros(4, dtype=float)
    if candidate_index < 0 or candidate_index >= len(gains):
        return features
    gain = gains[candidate_index]
    travel = max(0.0, travels[candidate_index]) if candidate_index < len(travels) else 0.0
    total = max(sum(gains), 1e-12)
    features[0] = gain / (1.0 + 0.01 * travel)
    features[1] = float(np.clip(gain / total, 0.0, 1.0))
    features[2] = -1.0
    features[3] = 1.0
    return features


def collect_transitions(policies: Sequence[Any]) -> Optional[List[Mapping[str, Any]]]:
    """Merges opt-in (state, action, reward, next_state) records, if any."""
    records: List[Mapping[str, Any]] = []
    for policy in policies:
        if not hasattr(policy, "transitions_json"):
            continue
        records.extend(json.loads(policy.transitions_json()))
    return records or None
