# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opening the Studio workspace is an operator action, not a planning run.

The ribbon must show the real workcell while the operator chooses a target,
but no trajectory/coverage/gate evidence exists until 开始规划 (F5) is pressed.
"""

from __future__ import annotations

from pathlib import Path

from inspect_studio import cli
from inspect_studio.studio_view_model import StudioViewModel

ROOT = Path(__file__).resolve().parents[1]


def _args(*extra: str):
    return cli.build_parser().parse_args(
        [
            "run",
            "--config", str(ROOT / "configs" / "cell.json"),
            "--studio",
            *extra,
        ]
    )


class _FakeStudio:
    calls = []

    @classmethod
    def run_studio(cls, payload, **kwargs):
        cls.calls.append((payload, kwargs))
        return {"status": "ok"}


def test_studio_startup_defers_planning(monkeypatch):
    _FakeStudio.calls = []
    monkeypatch.setattr(cli, "_load_studio", lambda: _FakeStudio)

    def forbid_planning(*_args, **_kwargs):
        raise AssertionError("the planner must not run while opening Studio")

    monkeypatch.setattr(cli, "_plan_core", forbid_planning)

    assert cli._command_run(_args()) == 0
    assert len(_FakeStudio.calls) == 1
    payload, kwargs = _FakeStudio.calls[0]
    assert callable(kwargs["on_replan"]), "F5 must still reach the planner"
    # Geometry is real; every planning artefact is intentionally empty.
    assert payload["scene_dataset"]["cameras"]
    assert payload["coverage_payload"] == {}
    assert payload["trajectory_payload"]["waypoints"] == []
    assert payload["station_link_frames"] == []
    assert payload["simulation_timeline"] is None
    assert payload["input_fingerprint"] is None
    assert payload["plan_diagnostic"] == {}
    assert payload["export_gate"]["blocking_reasons"] == ["PLAN_REQUIRED"]


def test_empty_payload_stays_no_plan(monkeypatch):
    _FakeStudio.calls = []
    monkeypatch.setattr(cli, "_load_studio", lambda: _FakeStudio)
    args = _args()
    cli._run_studio_workbench(args, cli._load(args))
    payload = _FakeStudio.calls[0][0]

    view = StudioViewModel()
    view.seed_plan(payload)
    data = view.to_dict()
    assert data["state"] == "no_plan"
    assert data["export_enabled"] is False
    assert "尚无规划" in data["banner"]["text"]
    assert "规划不可行" not in data["banner"]["text"]


def test_plan_on_start_is_an_explicit_opt_in():
    assert _args().plan_on_start is False
    assert _args("--plan-on-start").plan_on_start is True
