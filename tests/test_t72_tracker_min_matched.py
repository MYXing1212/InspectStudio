# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T72: configurable minimum stereo-matched Tracker markers hard gate.

Covers the configuration resolution (per-tier override, simulation assumption
fallback, validation), the Studio state/view plumbing that edits the value,
and the matched-marker verdict helper used by the planner gate.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import inspect_studio  # noqa: E402,F401  (registers CUDA DLL dirs)
from inspect_studio.config import (  # noqa: E402
    CONFIG_FILE_NAMES,
    CONFIG_ROOT_KEYS,
    ConfigError,
    load_config,
    validate_structure,
)
from sim.studio_constants import _PLAN_INPUT_KEYS  # noqa: E402
from sim.studio_state import StudioState, apply_action  # noqa: E402
from sim.studio_view import DIRTY_KIND_DOMAINS  # noqa: E402
from sim.tracker_match import DEFAULT_MIN_MATCHED, TrackerMatchResult  # noqa: E402

CONFIGS = ROOT / "configs"


def _documents() -> dict:
    return {
        root: json.loads((CONFIGS / CONFIG_FILE_NAMES[root]).read_text(encoding="utf-8"))
        for root in CONFIG_ROOT_KEYS
    }


def _violations(documents: dict) -> list:
    with pytest.raises(ConfigError) as excinfo:
        validate_structure(documents)
    return list(excinfo.value.violations)


def test_default_threshold_comes_from_simulation_assumptions():
    config = load_config(CONFIGS)
    assert config.tracker_min_matched() == DEFAULT_MIN_MATCHED == 4
    for level in ("low", "mid", "high"):
        assert config.tracker_min_matched(level) == 4


def test_per_tier_override_changes_only_that_tier():
    config = load_config(
        CONFIGS, overrides=["fidelity.levels.mid.tracker_min_matched=12"]
    )
    assert config.tracker_min_matched("mid") == 12
    assert config.tracker_min_matched() == 12
    assert config.tracker_min_matched("low") == 4
    assert config.tracker_min_matched("high") == 4


def test_simulation_assumption_override_applies_when_tier_is_null():
    config = load_config(
        CONFIGS, overrides=["fidelity.simulation_assumptions.tracker_min_matched=9"]
    )
    assert config.tracker_min_matched("low") == 9
    assert config.tracker_min_matched("mid") == 9
    assert config.tracker_min_matched("high") == 9


def test_tier_value_takes_precedence_over_assumption():
    config = load_config(
        CONFIGS,
        overrides=[
            "fidelity.simulation_assumptions.tracker_min_matched=9",
            "fidelity.levels.high.tracker_min_matched=15",
        ],
    )
    assert config.tracker_min_matched("high") == 15
    assert config.tracker_min_matched("mid") == 9


@pytest.mark.parametrize("bad", [0, -3, "many", True])
def test_invalid_tier_threshold_is_rejected(bad):
    documents = _documents()
    documents["fidelity"]["levels"]["mid"]["tracker_min_matched"] = bad
    fields = {item["field"] for item in _violations(documents)}
    assert "fidelity.levels.mid.tracker_min_matched" in fields


@pytest.mark.parametrize("bad", [0, -1, "many", False])
def test_invalid_assumption_threshold_is_rejected(bad):
    documents = _documents()
    documents["fidelity"]["simulation_assumptions"]["tracker_min_matched"] = bad
    fields = {item["field"] for item in _violations(documents)}
    assert "fidelity.simulation_assumptions.tracker_min_matched" in fields


def test_tracker_match_result_ok_requires_threshold_and_availability():
    unavailable = TrackerMatchResult(matched=20, expected=240, threshold=4, available=False)
    assert not unavailable.ok
    below = TrackerMatchResult(matched=3, expected=240, threshold=4, available=True)
    assert not below.ok
    assert below.to_dict()["ok"] is False
    at_threshold = TrackerMatchResult(matched=4, expected=240, threshold=4, available=True)
    assert at_threshold.ok
    payload = at_threshold.to_dict()
    assert payload["matched"] == 4 and payload["threshold"] == 4
    assert payload["ratio"] == pytest.approx(4 / 240, abs=1e-4)
    assert "reasons" in payload and "detail" in payload


def test_studio_state_and_view_plumb_tracker_min_matched():
    state = StudioState(station_count=2)
    assert state.tracker_min_matched == DEFAULT_MIN_MATCHED
    assert state.to_dict()["tracker_min_matched"] == DEFAULT_MIN_MATCHED
    assert "tracker_min_matched" in _PLAN_INPUT_KEYS
    assert DIRTY_KIND_DOMAINS["tracker_min_matched"][1] == "fidelity.tracker_min_matched"
    assert (
        apply_action(state, {"kind": "tracker_min_matched", "value": 0})
        == "tracker_min_matched:1"
    )
    assert state.tracker_min_matched == 1
    assert state.dirty_parameters is True
    assert apply_action(state, {"kind": "tracker_min_matched", "value": 12}) == "tracker_min_matched:12"
    assert state.tracker_min_matched == 12
