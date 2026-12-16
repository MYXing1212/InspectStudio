# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T62 -- iterative auditing of measurement path planning on industrial parts.

Iteration 1 uses ``tests/data/flange_housing.*`` and pins the defects found
while exercising the real fixture through the CLI: native IGES reader banners
polluting the JSON stdout, ``validate`` accepting a malformed workpiece
translation, the untranslated-CAD collision lacking an actionable placement
hint, and the Studio/bundle timeline disagreeing with the validated simulation
timeline (empty ``plan_version`` and diverging digest).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from inspect_studio import cli, plan_bundle

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"


def _run_cli(*args: str) -> tuple[int, dict]:
    env = dict(os.environ)
    paths = [str(ROOT), str(ROOT / "python")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    completed = subprocess.run(
        [sys.executable, "-m", "inspect_studio.cli", *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    return completed.returncode, json.loads(completed.stdout)


def test_iges_reader_keeps_cli_stdout_as_pure_json() -> None:
    """OCCT prints 'Total number of loaded entities' to fd 1; stdout must stay JSON."""
    env = dict(os.environ)
    paths = [str(ROOT), str(ROOT / "python")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    script = (
        "import json, sys;"
        "from sim.scene_builder import SceneBuilder;"
        "mesh = SceneBuilder().load_mesh(sys.argv[1]);"
        "print(json.dumps({'vertices': len(mesh.vertices), 'triangles': len(mesh.triangles)}))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, str(DATA / "flange_housing.igs")],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["vertices"] > 0 and payload["triangles"] > 0
    assert "Total number of loaded entities" not in completed.stdout


def test_validate_rejects_malformed_workpiece_translation() -> None:
    code, document = _run_cli(
        "validate", "--set", "cell.scene.workpiece_translation_mm=[1,2]"
    )
    assert code == 2
    assert document["status"] == "error"
    assert document["code"] == "CONFIG_INVALID"
    assert document["details"]["field"] == "cell.scene.workpiece_translation_mm"

    code, document = _run_cli(
        "validate", "--set", "cell.scene.workpiece_translation_mm=[320,-130,36]"
    )
    assert code == 0
    assert document["workpiece"]["translation_mm"] == [320.0, -130.0, 36.0]


def _config_for_part(*extra: str):
    args = cli.build_parser().parse_args(
        ["run", "--part", str(DATA / "flange_housing.stl"), "--headless", *extra]
    )
    cli._apply_part_as_workpiece(args)
    return cli._load(args)


def test_untranslated_cad_collision_reports_actionable_placement_hint() -> None:
    config = _config_for_part()
    scenario = SimpleNamespace(
        dataset={"workpiece": {"vertices": [[-92, -92, 0], [92, 92, 100]]}}
    )
    hint = cli._workpiece_placement_hint(config, scenario, [0, 1, 2])
    assert hint is not None
    assert hint["code"] == "WORKPIECE_AT_ORIGIN"
    assert hint["translation_mm"] == [0.0, 0.0, 0.0]
    assert hint["bounds_mm"] == {
        "min": [-92.0, -92.0, 0.0],
        "max": [92.0, 92.0, 100.0],
    }
    assert "--part-offset" in hint["option"]
    assert "--part-offset" in hint["message"]

    placed = _config_for_part("--part-offset", "320,-130,36")
    assert cli._workpiece_placement_hint(placed, scenario, [0, 1, 2]) is None
    assert cli._workpiece_placement_hint(config, scenario, []) is None


def test_studio_payload_reuses_validated_timeline_for_bundle_version() -> None:
    frame = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]

    class Scenario:
        dataset = {"markers": {"ids": []}, "workpiece": {"vertices": []}}

        def link_frames(self, _joint_angles):
            return [frame]

    trajectory = SimpleNamespace(
        waypoints=[SimpleNamespace(q=[0.0] * 6, is_measurement=True)],
        to_json=lambda: json.dumps({"measurement_station_count": 1, "valid": True}),
    )
    coverage = SimpleNamespace(to_json=lambda: json.dumps({"global_coverage": 1.0}))
    timeline = {
        "plan_version": "plan-iter1",
        "timeline_digest": "sha256:timeline-iter1",
        "frame_count": 1,
        "frames": [],
    }
    args = cli.build_parser().parse_args(["run", "--headless"])
    config = cli._load(args)
    payload = cli._studio_payload(
        args,
        config,
        Scenario(),
        trajectory,
        coverage,
        {},
        "low",
        simulation={"status": "passed_approximate", "timeline": timeline},
    )
    assert payload["simulation_timeline"] == timeline
    bundle = plan_bundle.build_plan_bundle(payload)
    assert bundle["plan_version"] == "plan-iter1"
    assert bundle["timeline_digest"] == "sha256:timeline-iter1"


def test_bundle_and_reproduce_fall_back_to_report_plan_version() -> None:
    from test_t61_plan_export_replay_video import _payload

    payload = _payload()
    payload["trajectory_payload"].pop("plan_version", None)
    payload["simulation_timeline"].pop("plan_version", None)
    report = {"plan_version": "plan-report-only", "trajectory": payload["trajectory_payload"]}
    bundle = plan_bundle.build_plan_bundle(payload, report=report)
    assert bundle["plan_version"] == "plan-report-only"
    _, summary = plan_bundle.reproduce_plan_bundle(bundle)
    assert summary["plan_version"] == "plan-report-only"


def test_target_coverage_help_names_the_gate_threshold_source() -> None:
    parser = cli.build_parser()
    run_parser = next(
        action
        for action in parser._subparsers._group_actions
        if getattr(action, "choices", None) and "run" in action.choices
    ).choices["run"]
    target_action = next(
        action for action in run_parser._actions if action.dest == "target_coverage"
    )
    assert "tolerance.coverage_threshold" in target_action.help


# ---------------------------------------------------------------------------
# Iteration 2 -- structural_bracket: replay offset override and bundle checks
# ---------------------------------------------------------------------------


def _placed_payload(tmp_path: Path) -> dict:
    from test_t61_plan_export_replay_video import _payload

    payload = _payload()
    workpiece = payload["scene_dataset"]["workpiece"]
    workpiece["vertices"] = [
        [300.0 + 320.0, -130.0 - 130.0, 100.0 + 36.0],
        [340.0 + 320.0, -130.0 - 130.0, 100.0 + 36.0],
        [340.0 + 320.0, -90.0 - 130.0, 100.0 + 36.0],
        [300.0 + 320.0, -90.0 - 130.0, 100.0 + 36.0],
        [300.0 + 320.0, -130.0 - 130.0, 140.0 + 36.0],
        [340.0 + 320.0, -130.0 - 130.0, 140.0 + 36.0],
        [340.0 + 320.0, -90.0 - 130.0, 140.0 + 36.0],
        [300.0 + 320.0, -90.0 - 130.0, 140.0 + 36.0],
    ]
    workpiece["translation_mm"] = [320.0, -130.0, 36.0]
    return payload


def test_replay_offset_is_absolute_not_accumulated(tmp_path: Path) -> None:
    payload = _placed_payload(tmp_path)
    original = [row[:] for row in payload["scene_dataset"]["workpiece"]["vertices"]]

    same = cli._override_workpiece_translation(payload, [320.0, -130.0, 36.0])
    assert same == [320.0, -130.0, 36.0]
    assert payload["scene_dataset"]["workpiece"]["vertices"] == original
    assert payload["scene_dataset"]["workpiece"]["translation_mm"] == [320.0, -130.0, 36.0]

    moved = cli._override_workpiece_translation(payload, [10.0, 20.0, 30.0])
    assert moved == [10.0, 20.0, 30.0]
    vertex = payload["scene_dataset"]["workpiece"]["vertices"][0]
    assert vertex == pytest.approx([300.0 + 10.0, -130.0 + 20.0, 100.0 + 30.0])
    assert payload["scene_dataset"]["workpiece"]["translation_mm"] == [10.0, 20.0, 30.0]

    restored = cli._override_workpiece_translation(payload, [0.0, 0.0, 0.0])
    assert restored == [0.0, 0.0, 0.0]
    raw = payload["scene_dataset"]["workpiece"]["vertices"]
    assert raw[0] == pytest.approx([300.0, -130.0, 100.0])
    assert max(row[0] for row in raw) == pytest.approx(340.0)


def test_cli_replay_reports_override_translation(tmp_path: Path) -> None:
    bundle_path = plan_bundle.export_plan_bundle(_placed_payload(tmp_path), tmp_path / "bundle")
    out_dir = tmp_path / "replay"
    code, document = _run_cli(
        "replay",
        "--input",
        str(bundle_path),
        "--part-offset",
        "320,-130,36",
        "--out",
        str(out_dir),
    )
    assert code == 0
    assert document["reproduced"] is True
    assert document["workpiece_translation_mm"] == [320.0, -130.0, 36.0]
    summary = json.loads((out_dir / "replay_summary.json").read_text(encoding="utf-8"))
    assert summary["workpiece_translation_mm"] == [320.0, -130.0, 36.0]
    assert "工件平移覆盖" in (out_dir / "summary.md").read_text(encoding="utf-8")

    code, untouched = _run_cli("replay", "--input", str(bundle_path))
    assert code == 0
    assert untouched["workpiece_translation_mm"] == [320.0, -130.0, 36.0]


def test_bundle_rejects_timeline_digest_and_station_count_mismatches() -> None:
    from test_t61_plan_export_replay_video import _payload

    bundle = plan_bundle.build_plan_bundle(_payload())
    wrong_timeline = json.loads(json.dumps(bundle))
    wrong_timeline["payload"]["simulation_timeline"]["timeline_digest"] = "sha256:other"
    with pytest.raises(plan_bundle.PlanBundleError) as info:
        plan_bundle.reproduce_plan_bundle(wrong_timeline)
    assert info.value.code == "PLAN_BUNDLE_INVALID"
    assert info.value.field == "timeline_digest"

    wrong_stations = json.loads(json.dumps(bundle))
    wrong_stations["station_count"] = 5
    with pytest.raises(plan_bundle.PlanBundleError) as info:
        plan_bundle.reproduce_plan_bundle(wrong_stations)
    assert info.value.code == "PLAN_BUNDLE_INVALID"
    assert info.value.field == "station_count"
