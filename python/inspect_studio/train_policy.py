# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic numpy-only closed-form fitting for T14 linear-Q weights.

Input is ``transitions.json`` from ``--policy rl --record-transitions``. The
feature contract lives in :mod:`inspect_studio.policies`; this module never
redefines it. No torch, no gymnasium, no iterative initialisation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

from .policies import build_features

__all__ = [
    "fit_linear_q_closed_form",
    "load_transitions",
    "main",
    "save_weights",
]


def load_transitions(path: str | Path) -> List[Dict[str, Any]]:
    """Reads a transitions artefact; malformed records are rejected loudly."""
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(payload, list):
        raise ValueError("transitions file must contain a JSON array")
    for record in payload:
        if not isinstance(record, dict) or not {"state", "action", "reward", "next_state"} <= set(record):
            raise ValueError("each transition needs state/action/reward/next_state")
    return payload


def _positions(state: Mapping[str, Any], action: Mapping[str, Any]) -> List[int]:
    indices = [int(value) for value in state.get("remaining_candidate_indices", [])]
    pose = int(action.get("candidate_pose_index", -1))
    return [i for i, value in enumerate(indices) if value == pose]


def fit_linear_q_closed_form(
    transitions: Sequence[Mapping[str, Any]], ridge: float = 1e-6
) -> Dict[str, Any]:
    """Ridge least-squares Q fit: w = (Phi^T Phi + lambda I)^-1 Phi^T r.

    ``travel`` (the denominator lambda) is a policy hyper-parameter, not a
    linear feature, so it stays at its identity-baseline value 0.01.
    """
    if ridge <= 0.0 or not np.isfinite(ridge):
        raise ValueError("ridge must be finite and positive")
    rows: List[np.ndarray] = []
    targets: List[float] = []
    for record in transitions:
        positions = _positions(record["state"], record["action"])
        if not positions:
            continue
        rows.append(build_features(record["state"], positions[0]))
        targets.append(float(record["reward"]))
    if not rows:
        raise ValueError("no usable transitions: nothing to fit")
    phi = np.asarray(rows, dtype=float)
    reward = np.asarray(targets, dtype=float)
    gram = phi.T @ phi + ridge * np.eye(phi.shape[1])
    weights = np.linalg.solve(gram, phi.T @ reward)
    if not np.all(np.isfinite(weights)):
        raise ValueError("closed-form fit produced non-finite weights")
    return {
        "gain": float(weights[0]),
        "coverageDelta": float(weights[1]),
        "stepCost": float(weights[2]),
        "bias": float(weights[3]),
        "travel": 0.01,
        "epsilon": 0.0,
        "gamma": 0.9,
        "seed": 42,
        "record_transitions": False,
    }


def save_weights(weights: Mapping[str, Any], path: str | Path) -> None:
    """Writes a JSON file directly consumable by ``--policy-weights``."""
    Path(path).write_text(
        json.dumps(weights, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit linear-Q policy weights (numpy only).")
    parser.add_argument("--transitions", required=True, metavar="PATH")
    parser.add_argument("--out", required=True, metavar="PATH")
    parser.add_argument("--ridge", type=float, default=1e-6)
    args = parser.parse_args(argv)
    weights = fit_linear_q_closed_form(load_transitions(args.transitions), ridge=args.ridge)
    save_weights(weights, args.out)
    return 0


if __name__ == "__main__":  # pragma: no cover - console entry
    raise SystemExit(main())
