# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic mode: an infeasible plan is still handed to the viewer.

The CLI builds the report and the Studio payload from the same PlanningOutcome.
This module pins the hand-off: the viewer payload carries the kernel's real
infeasibility verdict, and the view model turns that verdict into a red banner
with a permanently closed export gate (tested in test_studio_view_model.py).
"""

from __future__ import annotations

import json
from pathlib import Path

from inspect_studio import cli
from inspect_studio.studio_view_model import StudioViewModel

ROOT = Path(__file__).resolve().parents[1]


def _planned_fixture():
    args = cli.build_parser().parse_args(
        [
            "run",
            "--sensors",
            str(ROOT / "configs" / "sensors.json"),
            "--headless",
        ]
    )
    args.target_coverage = 0.85
    config = cli._load(args)
    planned = cli._plan_core(args, config)
    return args, config, planned


def test_studio_payload_carries_the_host_diagnostic_unchanged():
    args, config, planned = _planned_fixture()
    diagnostic = {
        "infeasible": True,
        "code": "COVERAGE_SHORTFALL",
        "message": "the achieved coverage is below the configured threshold",
        "warnings": ["coverage_shortfall: global_coverage=0.888889 target=1.000000"],
        "global_coverage": 8.0 / 9.0,
        "target_coverage": 1.0,
        "plan_state": "NO_PLAN",
    }
    payload = cli._studio_payload(
        args,
        config,
        planned["scenario"],
        planned["trajectory"],
        planned["coverage"],
        planned["marker_visibility"],
        config.fidelity_level,
        plan_diagnostic=diagnostic,
    )
    assert payload["plan_diagnostic"] == diagnostic
    # Plain data only: the viewer may replay this payload from another thread.
    assert json.loads(json.dumps(payload))["plan_diagnostic"]["code"] == "COVERAGE_SHORTFALL"

    view = StudioViewModel()
    view.seed_plan(payload)
    data = view.to_dict()
    assert data["banner"]["severity"] == "error"
    assert "规划不可行" in data["banner"]["text"]
    assert data["export_enabled"] is False
    assert "PLAN_INFEASIBLE" in data["export_gate"]["blocking_reasons"]


def test_a_successful_run_sends_an_empty_diagnostic():
    args, config, planned = _planned_fixture()
    payload = cli._studio_payload(
        args,
        config,
        planned["scenario"],
        planned["trajectory"],
        planned["coverage"],
        planned["marker_visibility"],
        config.fidelity_level,
    )
    assert payload["plan_diagnostic"] == {}
    view = StudioViewModel()
    view.seed_plan(payload)
    assert view.to_dict()["diagnostic"] == {}
    assert "规划不可行" not in view.banner()["text"]


def test_infeasible_still_delivers_a_renderable_workcell():
    """A red banner must not come at the cost of an empty 3D scene.

    The Studio renderer reads the fixed Tracker cameras and the workpiece
    triangles only from ``scene_dataset``. Losing that key used to leave the
    workcell blank even though every visibility layer was switched on.
    """
    args, config, planned = _planned_fixture()
    payload = cli._studio_payload(
        args,
        config,
        planned["scenario"],
        planned["trajectory"],
        planned["coverage"],
        planned["marker_visibility"],
        config.fidelity_level,
        plan_diagnostic={"infeasible": True, "code": "COVERAGE_SHORTFALL"},
    )
    dataset = json.loads(json.dumps(payload))["scene_dataset"]
    assert len(dataset["cameras"]) >= 2
    assert dataset["workpiece"]["triangles"]
