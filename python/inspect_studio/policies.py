# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Policy factory and the single training/inference feature contract (T14).

The default is ``rule`` so the golden path never depends on RL equivalence.
Both planner injection points call :func:`make_policy`; ``build_features`` is
the only Python-side definition of the scoring features (design/08 v1.1 §A.6).

``--policy-weights`` is validated here before it reaches
``core.RlPolicy(weights_json)``: the C++ parser ignores unknown keys, wraps
seeds above ``uint32`` and calls ``NaN``/``Infinity`` "not valid JSON". A typo
such as ``gains`` used to degrade silently into the identity baseline, so every
key must be known, correctly typed and finite.
"""

from __future__ import annotations

import difflib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import inspect_core as core
import numpy as np

from .config import ConfigError

__all__ = ["build_features", "collect_transitions", "make_policy"]

FEATURE_NAMES = ("gain", "coverageDelta", "stepCost", "bias")

#: Numeric weights parsed by ``RlPolicy(weightsJson)``; all are finite doubles.
_NUMERIC_WEIGHT_KEYS = (
    "gain", "travel", "coverageDelta", "stepCost", "bias", "epsilon", "gamma",
)
#: Boolean switches parsed by the same constructor.
_BOOL_WEIGHT_KEYS = ("record_transitions", "shaping")
_SEED_KEY = "seed"
#: ``RlHyper::seed`` is ``std::uint32_t``; larger values silently wrapped.
_SEED_MAX = 0xFFFFFFFF
_KNOWN_WEIGHT_KEYS = frozenset(
    _NUMERIC_WEIGHT_KEYS + _BOOL_WEIGHT_KEYS + (_SEED_KEY,)
)


class _NonFinite:
    """Marker returned by ``json.loads(parse_constant=...)`` for NaN/Infinity."""

    def __init__(self, token: str) -> None:
        self.token = token

    def __repr__(self) -> str:
        return self.token


class _DuplicateKeyError(ValueError):
    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


def _object_without_duplicates(pairs: Sequence[Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(key)
        result[key] = value
    return result


def _normalise_weight_key(key: str) -> str:
    return key.replace("_", "").replace("-", "").lower()


def _weight_key_suggestion(key: str) -> Optional[str]:
    known = sorted(_KNOWN_WEIGHT_KEYS)
    aliases = {_normalise_weight_key(candidate): candidate for candidate in known}
    alias = aliases.get(_normalise_weight_key(key))
    if alias is not None:
        return alias
    match = difflib.get_close_matches(key, known, n=1, cutoff=0.6)
    return match[0] if match else None


def _short_repr(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _reject_unknown_weight_keys(weights: Mapping[str, Any]) -> None:
    """Rejects unknown keys with a typo hint instead of silently ignoring them.

    The C++ parser only reads the ten known keys, so ``gains`` or
    ``recordTransitions`` used to leave the policy on the identity baseline
    with exit 0. ``_``-prefixed keys stay inert annotations (``_note``).
    """
    unknown = sorted(
        str(key)
        for key in weights
        if key not in _KNOWN_WEIGHT_KEYS
        and not (isinstance(key, str) and key.startswith("_"))
    )
    if not unknown:
        return
    described: List[str] = []
    for key in unknown:
        suggestion = _weight_key_suggestion(key)
        described.append(
            f"{key!r} (did you mean {suggestion!r}?)" if suggestion else repr(key)
        )
    raise ConfigError(
        f"--policy-weights has unknown key(s): {', '.join(described)}; "
        f"allowed keys: {', '.join(sorted(_KNOWN_WEIGHT_KEYS))}",
        field="--policy-weights",
        violations=[{"field": key, "message": "unknown key"} for key in unknown],
    )


def _weight_violation(key: str, value: Any) -> Optional[str]:
    """Returns one violation message for a known key, or ``None`` when valid."""
    if key in _BOOL_WEIGHT_KEYS:
        if not isinstance(value, bool):
            return f"{key} must be true or false, got {_short_repr(value)}"
        return None
    if key == _SEED_KEY:
        # ``True`` is an ``int`` in Python and a float such as ``42.0`` is not a
        # JSON integer token: both are rejected, and the whole uint32 range is
        # enforced because the kernel cast wraps silently.
        if isinstance(value, bool) or not isinstance(value, int):
            return (
                f"seed must be an integer in [0, {_SEED_MAX}], "
                f"got {_short_repr(value)}"
            )
        if not 0 <= value <= _SEED_MAX:
            return f"seed must be in [0, {_SEED_MAX}], got {value}"
        return None
    if isinstance(value, _NonFinite):
        return f"{key} must be a finite number, got {value!r}"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"{key} must be a number, got {_short_repr(value)}"
    try:
        number = float(value)
    except OverflowError:
        return f"{key} must be a finite number, got an integer outside the double range"
    if not math.isfinite(number):
        return f"{key} must be a finite number, got {_short_repr(value)}"
    if key == "travel" and number < 0.0:
        return f"travel must be >= 0, got {_short_repr(value)}"
    if key == "epsilon" and not 0.0 <= number <= 1.0:
        return f"epsilon must be within [0, 1], got {_short_repr(value)}"
    if key == "gamma" and number <= 0.0:
        return f"gamma must be > 0, got {_short_repr(value)}"
    return None


def _validate_weight_values(weights: Mapping[str, Any]) -> None:
    violations: List[Dict[str, str]] = []
    for key in sorted(weights):
        if key.startswith("_"):
            continue
        message = _weight_violation(key, weights[key])
        if message is not None:
            violations.append({"field": key, "message": message})
    if not violations:
        return
    shown = "; ".join(item["message"] for item in violations[:4])
    if len(violations) > 4:
        shown += f"; ... ({len(violations) - 4} more)"
    raise ConfigError(
        f"--policy-weights has {len(violations)} invalid value(s): {shown}",
        field="--policy-weights",
        violations=violations,
    )


def make_policy(args: Any) -> Any:
    """Builds the policy named by ``--policy`` from a CLI Namespace."""
    name = getattr(args, "policy", "rule") or "rule"
    weights_path = getattr(args, "policy_weights", None)
    record = bool(getattr(args, "record_transitions", False))
    if name == "rule":
        violations: List[Dict[str, str]] = []
        if weights_path:
            violations.append({
                "field": "--policy-weights",
                "message": "requires --policy rl (the rule policy has no weights)",
            })
        if record:
            violations.append({
                "field": "--record-transitions",
                "message": "requires --policy rl (the rule policy records no transitions)",
            })
        if violations:
            raise ConfigError(
                "; ".join(f"{item['field']} {item['message']}" for item in violations),
                field=violations[0]["field"],
                violations=violations,
            )
        return core.RuleBasedPolicy()
    if name != "rl":
        raise ConfigError(
            f"unknown planner policy {name!r}; expected rule or rl", field="--policy"
        )
    if weights_path:
        try:
            text = Path(weights_path).read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            # UnicodeDecodeError is a ValueError, not an OSError: a binary
            # weights file used to escape to the catch-all INTERNAL handler.
            raise ConfigError(
                f"--policy-weights is not UTF-8 text: {exc.reason} at byte {exc.start}",
                field="--policy-weights",
                violations=[
                    {
                        "field": "--policy-weights",
                        "message": f"invalid UTF-8 at byte {exc.start}",
                    }
                ],
            ) from exc
        except OSError as exc:
            # A typo'd or unreadable path is a configuration problem, not an
            # internal failure: it must land on CONFIG_INVALID / exit 2 rather
            # than bubbling up to the catch-all INTERNAL handler.
            raise ConfigError(
                f"--policy-weights cannot be read: {exc.strerror or exc}",
                field="--policy-weights",
                violations=[
                    {"field": "--policy-weights", "message": f"unreadable path: {weights_path}"}
                ],
            ) from exc
    else:
        text = "{}"
    try:
        weights = json.loads(
            text,
            parse_constant=_NonFinite,
            object_pairs_hook=_object_without_duplicates,
        )
    except _DuplicateKeyError as exc:
        raise ConfigError(
            f"--policy-weights has duplicate key {exc.key!r}",
            field="--policy-weights",
            violations=[{"field": exc.key, "message": "duplicate key"}],
        ) from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"--policy-weights is not valid JSON: {exc.msg}", field="--policy-weights"
        ) from exc
    if not isinstance(weights, Mapping):
        raise ConfigError("--policy-weights must contain a JSON object", field="--policy-weights")
    weights = dict(weights)
    _reject_unknown_weight_keys(weights)
    _validate_weight_values(weights)
    # ``_note``-style annotation keys are inert; the kernel only reads known keys.
    payload = {key: value for key, value in weights.items() if not key.startswith("_")}
    if record:
        payload["record_transitions"] = True
    try:
        return core.RlPolicy(json.dumps(payload, ensure_ascii=False, allow_nan=False))
    except core.InspectRuntimeError as exc:
        # Defence in depth: the gates above mirror every check in
        # RlPolicy(weightsJson); if the kernel ever rejects a value first it
        # still surfaces as a --policy-weights configuration error.
        info = exc.args[0] if exc.args and isinstance(exc.args[0], Mapping) else {}
        message = str(info.get("message", exc))
        raise ConfigError(
            f"--policy-weights rejected by the policy kernel: {message}",
            field="--policy-weights",
            violations=[{"field": "--policy-weights", "message": message}],
        ) from exc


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
