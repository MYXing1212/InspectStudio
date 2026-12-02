# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CLI wiring tests for interactive fidelity replanning (T06-UI).

No window is opened: ``render_interactive`` is replaced with a recorder that
captures the replan callback and the per-station link frames, then invokes the
callback to prove that a fidelity switch really re-runs the pipeline instead of
relabelling a stale scene.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import pytest

from inspect_studio import cli

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def run_args():
    return cli.build_parser().parse_args(
        [
            "run",
            "--config", str(ROOT / "configs" / "cell.json"),
            "--fidelity", "mid",
            "--backend", "cpu",
            "--sensors", str(ROOT / "configs" / "sensors.json"),
            "--target-coverage", "0.85",
            "--visualize",
        ]
    )


def test_parser_exposes_visualize_and_headless(run_args):
    assert run_args.visualize is True
    assert run_args.headless is False


def test_station_link_frames_match_measurement_stations(run_args):
    planned = cli._plan_core(run_args, cli._load(run_args))
    frames = cli._station_link_frames(planned["scenario"], planned["trajectory"])
    stations = [wp for wp in planned["trajectory"].waypoints if wp.is_measurement]
    assert len(frames) == len(stations) > 0
    for frame in frames:
        assert len(frame) == planned["scenario"].chain.dof() + 1
        assert all(len(row) == 4 for row in frame)


def test_replan_payload_returns_all_viewer_keys_and_honours_tier(run_args):
    payload = cli._replan_payload(run_args, "low")
    assert payload is not None
    for key in (
        "coverage_payload", "trajectory_payload", "marker_visibility",
        "link_frames", "station_link_frames", "motion_timing",
        "export_gate", "plan_diagnostic",
    ):
        assert key in payload
    # The Studio renderer reads camera / workpiece / obstacle geometry only
    # from scene_dataset. Losing it blanks the fixed Tracker heads and the
    # part while all visibility layers remain on.
    dataset = payload["scene_dataset"]
    assert dataset["cameras"], "the two fixed Tracker cameras must be present"
    assert dataset["workpiece"]["triangles"], "the part must be a real mesh"
    assert payload["fidelity_level"] == "low"
    assert payload["station_link_frames"]
    # The payload must be plain data: the viewer replays it as JSON-shaped maps.
    json.dumps(payload)


def test_visualize_injects_replan_callback_and_station_frames(
    run_args, monkeypatch, capsys
):
    captured: Dict[str, Any] = {}

    class Result:
        status = "rendered"

        def to_dict(self):
            return {"status": "rendered", "interaction": {"fidelity_level": "mid"}}

    def fake_render(**kwargs):
        captured.update(kwargs)
        return Result()

    monkeypatch.setattr(cli, "_emit", lambda payload: None)
    monkeypatch.setattr(
        "sim.visualizer.render_interactive", fake_render
    )
    code = cli._command_run(run_args)
    assert code == 0
    assert captured, "render_interactive was never called"
    assert captured["station_link_frames"]
    assert callable(captured["on_fidelity_change"])

    switched = captured["on_fidelity_change"]("low")
    assert switched is not None
    assert switched["fidelity_level"] == "low"


def test_headless_visualize_does_not_open_interactive_window(
    run_args, monkeypatch
):
    run_args.headless = True
    seen = []

    def forbidden(**kwargs):
        seen.append(kwargs)
        raise AssertionError("interactive window must not open under --headless")

    monkeypatch.setattr(cli, "_emit", lambda payload: None)
    monkeypatch.setattr("sim.visualizer.render_interactive", forbidden)
    assert cli._command_run(run_args) == 0
    assert seen == []
