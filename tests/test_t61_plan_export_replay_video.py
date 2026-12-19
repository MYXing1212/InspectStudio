# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T61 -- portable plan bundles, re-import reproduction and video export."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inspect_studio import cli, config as config_module, plan_bundle, plan_video, scenario
from sim import studio_gui, studio_state, studio_view

ROOT = Path(__file__).resolve().parents[1]


def _matrix(x: float, y: float, z: float) -> list:
    return [
        [1.0, 0.0, 0.0, float(x)],
        [0.0, 1.0, 0.0, float(y)],
        [0.0, 0.0, 1.0, float(z)],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _payload(stations: int = 2) -> dict:
    frames = []
    for index in range(stations + 1):
        q = [0.05 * index] + [0.0] * 5
        link_frames = [_matrix(index * 10.0, -20.0, 100.0 + index * 5.0) for _ in range(7)]
        frames.append(
            {
                "time_s": float(index) * 0.5,
                "q_rad": q,
                "link_frames": link_frames,
                "sensor_pose": {
                    "position_mm": [index * 30.0, -40.0, 180.0],
                    "orientation": {"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0},
                },
                "cumulative_coverage": float(index) / float(stations + 1),
                "measurement_active": True,
                "waypoint_index": index,
            }
        )
    station_frames = [
        [_matrix(index * 25.0, -50.0, 150.0) for _ in range(7)] for index in range(stations)
    ]
    waypoints = [
        {
            "q_rad": [0.0] * 6,
            "is_measurement": True,
            "sensor_pose": {
                "position_mm": [index * 25.0, -50.0, 150.0],
                "orientation": {"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0},
            },
            "cumulative_coverage": float(index + 1) / stations,
        }
        for index in range(stations)
    ]
    trajectory = {
        "waypoints": waypoints,
        "segments": [],
        "measurement_station_count": stations,
        "plan_version": "test-plan-1",
        "valid": True,
    }
    timeline = {
        "frames": frames,
        "frame_count": len(frames),
        "timeline_digest": "sha256:timeline-test",
        "plan_version": "test-plan-1",
        "total_time_s": 1.0,
    }
    return {
        "scene_dataset": {
            "workpiece": {
                "id": "cube",
                "vertices": [
                    [300.0, -130.0, 100.0],
                    [340.0, -130.0, 100.0],
                    [340.0, -90.0, 100.0],
                    [300.0, -90.0, 100.0],
                    [300.0, -130.0, 140.0],
                    [340.0, -130.0, 140.0],
                    [340.0, -90.0, 140.0],
                    [300.0, -90.0, 140.0],
                ],
                "triangles": [
                    [0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7],
                    [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                    [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
                ],
            },
            "obstacles": [],
        },
        "trajectory_payload": trajectory,
        "coverage_payload": {"global_coverage": 0.9, "per_point_covered": [True, True]},
        "station_link_frames": station_frames,
        "station_joint_angles": [[0.0] * 6 for _ in range(stations)],
        "simulation_timeline": timeline,
        "export_gate": {"allowed": True, "blocking_reasons": []},
        "parameters": {"target_coverage": 0.9},
    }


def test_bundle_roundtrip_determinism_and_tamper_detection(tmp_path: Path) -> None:
    payload = _payload()
    report = {
        "plan_version": "test-plan-1",
        "trajectory": payload["trajectory_payload"],
    }
    first = plan_bundle.export_plan_bundle(payload, tmp_path / "a", report=report)
    second = plan_bundle.export_plan_bundle(payload, tmp_path / "b", report=report)
    assert first.name == plan_bundle.BUNDLE_FILENAME
    assert first.read_bytes() == second.read_bytes()

    loaded = plan_bundle.load_plan_bundle(first.parent)
    restored, summary = plan_bundle.reproduce_plan_bundle(loaded)
    assert restored["trajectory_payload"]["measurement_station_count"] == 2
    assert summary["reproduced"] is True
    assert summary["station_count"] == 2
    assert summary["frame_count"] == 3
    assert summary["plan_version"] == "test-plan-1"
    assert summary["coverage"] == pytest.approx(0.9)
    assert summary["digest"].startswith("sha256:")

    tampered = json.loads(first.read_text(encoding="utf-8"))
    tampered["payload"]["coverage_payload"]["global_coverage"] = 0.1
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(plan_bundle.PlanBundleError) as info:
        plan_bundle.load_plan_bundle(tampered_path)
    assert info.value.code == "PLAN_BUNDLE_DIGEST_MISMATCH"

    wrong_kind = json.loads(first.read_text(encoding="utf-8"))
    wrong_kind["kind"] = "other"
    bad_path = tmp_path / "bad_kind.json"
    bad_path.write_text(json.dumps(wrong_kind), encoding="utf-8")
    with pytest.raises(plan_bundle.PlanBundleError):
        plan_bundle.load_plan_bundle(bad_path)
    with pytest.raises(plan_bundle.PlanBundleError) as missing:
        plan_bundle.load_plan_bundle(tmp_path / "missing.json")
    assert missing.value.code == "PLAN_BUNDLE_MISSING"


def test_bundle_rejects_internal_inconsistencies(tmp_path: Path) -> None:
    payload = _payload()
    bundle = plan_bundle.build_plan_bundle(payload)
    payload_bad = json.loads(json.dumps(bundle))
    payload_bad["payload"]["simulation_timeline"]["frame_count"] = 99
    with pytest.raises(plan_bundle.PlanBundleError, match="frame_count"):
        plan_bundle.reproduce_plan_bundle(payload_bad)

    station_bad = json.loads(json.dumps(bundle))
    station_bad["payload"]["station_link_frames"] = station_bad["payload"][
        "station_link_frames"
    ][:1]
    with pytest.raises(plan_bundle.PlanBundleError):
        plan_bundle.reproduce_plan_bundle(station_bad)


def test_auto_export_is_content_addressed(tmp_path: Path) -> None:
    payload = _payload()
    first = plan_bundle.auto_export_plan(payload, root=tmp_path)
    second = plan_bundle.auto_export_plan(payload, root=tmp_path)
    assert first == second
    assert first.parent.name.startswith("plan_")
    for name in ("plan_bundle.json", "trajectory.json", "coverage.json", "summary.md"):
        assert (first.parent / name).is_file()
    changed = _payload()
    changed["coverage_payload"]["global_coverage"] = 0.5
    other = plan_bundle.auto_export_plan(changed, root=tmp_path)
    assert other != first


def test_render_plan_video_produces_multiframe_gif(tmp_path: Path) -> None:
    payload = _payload()
    target = tmp_path / "plan.gif"
    info = plan_video.render_plan_video(
        payload, target, width=320, height=240, fps=5.0, max_frames=3
    )
    assert target.is_file()
    assert info["frame_count"] == 3
    assert info["source_frame_count"] == 3
    assert info["width"] == 320 and info["height"] == 240
    image = Image.open(target)
    assert image.size == (320, 240)
    assert image.n_frames == 3
    assert image.info.get("loop") == 0
    assert plan_video.play_plan_video(tmp_path / "missing.gif") is False


def test_render_plan_video_uses_windows_font_and_rejects_empty_payload(tmp_path: Path) -> None:
    font = plan_video._load_font(12)
    assert font is not None
    with pytest.raises(plan_video.PlanVideoError):
        plan_video.render_plan_video({}, tmp_path / "empty.gif")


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


def test_cli_replay_roundtrip_and_error_envelope(tmp_path: Path, capsys) -> None:
    payload = _payload()
    bundle_path = plan_bundle.export_plan_bundle(payload, tmp_path / "bundle")
    out_dir = tmp_path / "replay"
    video = tmp_path / "replay.gif"
    code, document = _run_cli(
        "replay",
        "--input",
        str(bundle_path),
        "--out",
        str(out_dir),
        "--video",
        str(video),
        "--width",
        "320",
        "--height",
        "240",
        "--fps",
        "4",
    )
    assert code == 0
    assert document["reproduced"] is True
    assert document["summary"]["station_count"] == 2
    assert document["video"]["path"].endswith("replay.gif")
    assert video.is_file()
    for name in ("trajectory.json", "coverage.json", "timeline.json", "replay_summary.json"):
        assert (out_dir / name).is_file()

    tampered = json.loads(bundle_path.read_text(encoding="utf-8"))
    tampered["payload"]["trajectory_payload"]["valid"] = False
    bad = tmp_path / "tampered.json"
    bad.write_text(json.dumps(tampered), encoding="utf-8")
    code, error = _run_cli("replay", "--input", str(bad))
    assert code == 2
    assert error["status"] == "error"
    assert error["code"] == "CONFIG_INVALID"
    assert error["details"]["code"] == "PLAN_BUNDLE_DIGEST_MISMATCH"


def test_workpiece_translation_applies_to_scenario_mesh(tmp_path: Path) -> None:
    part = ROOT / "tests" / "data" / "flange_housing.stl"
    offset = [320.0, -130.0, 30.0]
    loaded = config_module.load_config(
        ROOT / "configs",
        overrides=(
            f"cell.scene.workpiece_mesh_path={part.as_posix()}",
            f"cell.scene.workpiece_translation_mm={json.dumps(offset)}",
        ),
    )
    mesh, dataset = scenario._workpiece_mesh(loaded, loaded.workpiece_dimensions_mm())
    raw = np.asarray(dataset["vertices"], dtype=float)
    assert raw.shape[1] == 3
    assert dataset["translation_mm"] == offset
    # The raw CAD fixture is centred near the origin; the placement moves it
    # onto the workcell plate.
    assert raw[:, 0].max() > 300.0
    assert np.asarray(mesh.vertices, dtype=float).tolist() == dataset["vertices"]

    default = config_module.load_config(ROOT / "configs")
    assert default.workpiece_translation_mm() == [0.0, 0.0, 0.0]
    invalid = config_module.load_config(
        ROOT / "configs",
        overrides=("cell.scene.workpiece_translation_mm=[1,2]",),
    )
    with pytest.raises(config_module.ConfigError):
        invalid.workpiece_translation_mm()


def test_cli_part_offset_and_auto_export_sidecar(tmp_path: Path, monkeypatch) -> None:
    args = cli.build_parser().parse_args(
        ["run", "--part-offset", "320,-130,30"]
    )
    cli._apply_part_as_workpiece(args)
    assert "cell.scene.workpiece_translation_mm=[320.0, -130.0, 30.0]" in args.overrides
    assert args.plan_part_offset == [320.0, -130.0, 30.0]

    bad = cli.build_parser().parse_args(["run", "--part-offset", "1,2"])
    with pytest.raises(cli.CliError):
        cli._apply_part_as_workpiece(bad)

    export_root = tmp_path / "exports"
    monkeypatch.setenv("INSPECT_STUDIO_EXPORT_DIR", str(export_root))
    payload = _payload()
    path = cli._auto_export_quietly(payload, report={"plan_version": "test-plan-1"})
    assert path is not None and path.is_file()
    assert path.parent.parent == export_root


def _studio_workspace(tmp_path: Path, monkeypatch) -> studio_gui._StudioWorkspace:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.payload = _payload()
    ws.state = studio_state.StudioState()
    ws._status_hint = ""
    ws._last_plan_export = None
    ws._last_plan_video = None
    ws._imported_plan_digest = ""
    ws._log_event = lambda *a, **k: None
    ws._refresh_labels = lambda: None
    ws._imported_mesh = None
    ws._imported_bounds = None
    ws._imported_geometry = None
    ws._scene_signature_cache = None
    ws._sync_tree_checks = lambda: None
    ws._queue_previews = lambda: None
    ws._reset_scan_overlay = lambda: None

    def _apply(replacement):
        ws.payload = dict(replacement)
        count = len(ws.payload.get("station_link_frames") or [])
        ws.state.station_count = count
        ws.state.station_index = 0 if count else -1

    ws._apply_committed_replan = _apply
    ws.dpg = type(
        "D",
        (),
        {
            "set_value": lambda self, tag, value: None,
            "get_value": lambda self, tag: None,
            "configure_item": lambda self, tag, **k: None,
        },
    )()
    monkeypatch.setenv("INSPECT_STUDIO_EXPORT_DIR", str(tmp_path / "exports"))
    return ws


def test_studio_export_writes_bundle_and_reports_path(tmp_path: Path, monkeypatch) -> None:
    ws = _studio_workspace(tmp_path, monkeypatch)
    path = ws._export_plan_bundle_now()
    assert path is not None
    assert Path(path).is_file()
    assert ws._last_plan_export == path
    loaded = plan_bundle.load_plan_bundle(path)
    assert loaded["kind"] == plan_bundle.BUNDLE_KIND


def test_studio_view_export_click_uses_bundle_hook(tmp_path: Path, monkeypatch) -> None:
    from test_studio_view_panel import _seeded_view, _workspace as view_workspace

    workspace = view_workspace(_seeded_view())
    workspace.dpg.themes.clear()
    view = workspace.view_model
    view._gate = lambda: {"allowed": True, "status": "allowed", "blocking_reasons": []}
    workspace._pump_view_model()
    expected = str(tmp_path / "plan_bundle.json")
    workspace._export_plan_bundle_now = lambda: expected
    workspace._on_export_clicked()
    assert expected in workspace._status_hint
    assert workspace._vm_pending[-1][0] == "export_attempt"


def test_studio_import_plan_replaces_payload_and_view_model(
    tmp_path: Path, monkeypatch
) -> None:
    ws = _studio_workspace(tmp_path, monkeypatch)
    bundle_path = plan_bundle.export_plan_bundle(_payload(), tmp_path / "bundle")
    ws._on_plan_selected(None, str(bundle_path))
    assert ws._pending_plan_import == str(bundle_path)

    assert ws._apply_imported_plan(str(bundle_path)) is True
    assert ws.payload["trajectory_payload"]["measurement_station_count"] == 2
    assert ws.state.station_count == 2
    assert ws.view_model is not None
    assert ws._imported_plan_digest.startswith("sha256:")
    assert "已导入规划结果" in ws._status_hint
    assert ws._last_plan_export == str(bundle_path.resolve())

    invalid = tmp_path / "bad.json"
    invalid.write_text("{not json", encoding="utf-8")
    assert ws._apply_imported_plan(str(invalid)) is False
    assert "导入规划结果失败" in ws._status_hint


def test_studio_video_generation_and_playback_hooks(tmp_path: Path, monkeypatch) -> None:
    ws = _studio_workspace(tmp_path, monkeypatch)
    generated = ws._on_generate_plan_video()
    assert generated is not None
    assert Path(generated).is_file()
    assert Image.open(generated).n_frames >= 1
    assert "规划视频已生成" in ws._status_hint

    opened = []
    monkeypatch.setattr(
        plan_video, "play_plan_video", lambda path: opened.append(str(path)) or True
    )
    assert ws._on_play_plan_video() is True
    assert opened == [generated]
    assert "已打开规划视频" in ws._status_hint


def test_studio_menu_exposes_plan_import_export_and_video_controls() -> None:
    import studio_source_helper

    source = studio_source_helper.studio_source()
    for token in (
        "导入规划结果…",
        "生成规划视频",
        "播放规划视频",
        "menu_import_plan",
        "menu_plan_video",
        "menu_play_video",
        "plan_dialog",
    ):
        assert token in source
