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
import numpy as np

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
    assert hint["suggested_translation_mm"] == [320.0, -130.0, 36.0]
    assert hint["base_clearance_mm"] == 75.0

    placed = _config_for_part("--part-offset", "320,-130,36")
    placed_scenario = SimpleNamespace(
        dataset={
            "workpiece": {
                "vertices": [
                    [-92 + 320, -92 - 130, 0 + 36],
                    [92 + 320, 92 - 130, 100 + 36],
                ]
            }
        }
    )
    assert cli._workpiece_placement_hint(placed, placed_scenario, [0, 1, 2]) is None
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


# ---------------------------------------------------------------------------
# Iteration 3 -- bearing_608zz: dense ROI sampling, artifact paths, placement UI
# ---------------------------------------------------------------------------


def test_point_cloud_roi_keeps_explicit_points_within_tolerance_stride() -> None:
    from inspect_studio import target_spec

    points = [
        [324.7285, -130.8501, 43.02],
        [309.8268, -129.0296, 43.02],
        [317.9159, -120.0005, 43.02],
        [316.0643, -139.4224, 43.02],
        [326.9319, -122.4916, 43.02],
        [324.2991, -138.7157, 43.02],
        [316.4496, -126.7522, 43.02],
        [315.3810, -133.2274, 43.02],
    ]
    spec = {
        "targets": [
            {
                "id": "bearing_upward_faces",
                "source_kind": "point_cloud_region",
                "points_mm": points,
                "normals": [[0.0, 0.0, 1.0]] * len(points),
                "tolerance": {
                    "position_tol_mm": 0.5,
                    "angular_tol_rad": 0.35,
                    "coverage_threshold": 0.6,
                },
            }
        ]
    }
    targets, datasets = target_spec.build_targets_from_spec(spec, 42)
    assert len(targets) == 1
    assert len(datasets[0]["point_ids"]) == len(points)
    assert datasets[0]["positions"][0] == pytest.approx(points[0])

    # Only coincident points are merged; nearby but distinct ROI points survive.
    duplicate = {
        "targets": [
            {
                "id": "dup",
                "source_kind": "point_cloud_region",
                "points_mm": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
            }
        ]
    }
    _, dup_datasets = target_spec.build_targets_from_spec(duplicate, 42)
    assert len(dup_datasets[0]["point_ids"]) == 2


def test_error_artifact_refs_keep_the_requested_out_directory(tmp_path: Path) -> None:
    out_dir = tmp_path / "nested" / "run"
    refs = cli._artifact_refs(
        out_dir,
        {"report": out_dir / "report.json", "coverage": out_dir / "coverage.json"},
    )
    assert refs["report"] == str(out_dir / "report.json")
    assert refs["coverage"] == str(out_dir / "coverage.json")
    relative = Path("results") / "run"
    relative_refs = cli._artifact_refs(relative, {"report": relative / "report.json"})
    assert relative_refs["report"] == str(relative / "report.json")


def test_studio_part_import_reports_applied_placement(tmp_path: Path) -> None:
    o3d = pytest.importorskip("open3d")
    from test_t11_gui_audit_fixes import _gui_workspace, _tiny_stl

    ws = _gui_workspace()
    ws.o3d = o3d
    ws._queue_previews = lambda: None
    ws._sync_tree_checks = lambda: None
    ws._center = [250.0, -150.0, 350.0]
    ws._distance = 1650.0
    part = tmp_path / "part.stl"
    _tiny_stl(part)

    ws._load_part(str(part), [320.0, -130.0, 36.0])
    assert ws._part_translation == (320.0, -130.0, 36.0)
    assert ws._imported_bounds[0] == pytest.approx([320.0, -130.0, 36.0])
    assert "平移 (320, -130, 36) mm" in ws.dpg.values["part_path_text"]
    assert "平移 (320, -130, 36) mm" in ws._status_hint

    ws._load_part(str(part))
    assert ws._part_translation == (0.0, 0.0, 0.0)
    assert "平移" not in ws.dpg.values["part_path_text"]
    assert ws._status_hint == f"已导入 {part.name}"


# ---------------------------------------------------------------------------
# Iteration 4 -- battery_tray: blank offscreen PNG and base-overlap placement
# ---------------------------------------------------------------------------


def test_placement_hint_handles_base_overlapping_translated_and_large_parts() -> None:
    offset = [320.0, -130.0, 36.0]
    placed = _config_for_part("--part-offset", ",".join(str(v) for v in offset))
    raw = _config_for_part()
    # Raw battery_tray bounds (640 x 490 x 97) translated to the legacy anchor:
    # world x 0..640, y -375..115 covers the robot base at the origin.
    tray_raw = [[-320, -245, 0], [320, 245, 97]]
    tray_world = [
        [tray_raw[0][0] + offset[0], tray_raw[0][1] + offset[1], tray_raw[0][2] + offset[2]],
        [tray_raw[1][0] + offset[0], tray_raw[1][1] + offset[1], tray_raw[1][2] + offset[2]],
    ]
    world_scenario = SimpleNamespace(dataset={"workpiece": {"vertices": tray_world}})
    hint = cli._workpiece_placement_hint(placed, world_scenario, [0, 1, 2])
    assert hint is not None
    assert hint["code"] == "WORKPIECE_OVERLAPS_ROBOT_BASE"
    assert hint["translation_mm"] == offset
    assert hint["suggested_translation_mm"] == [395.0, -320.0, 36.0]
    assert hint["base_clearance_mm"] == 75.0
    assert hint["option"] == "--part-offset 395,-320,36"
    assert "395,-320,36" in hint["message"]
    assert hint["bounds_mm"] == {
        "min": [0.0, -375.0, 36.0],
        "max": [640.0, 115.0, 133.0],
    }

    # The same clearance rule applies to the raw CAD origin suggestion.
    raw_scenario = SimpleNamespace(dataset={"workpiece": {"vertices": tray_raw}})
    origin_hint = cli._workpiece_placement_hint(raw, raw_scenario, [0, 1])
    assert origin_hint is not None
    assert origin_hint["code"] == "WORKPIECE_AT_ORIGIN"
    assert origin_hint["suggested_translation_mm"] == [395.0, -320.0, 36.0]

    # A part placed far from the base is not blamed on base overlap.
    far = _config_for_part("--part-offset", "1582.4,-170,-296.86")
    far_scenario = SimpleNamespace(
        dataset={"workpiece": {"vertices": [[256, -210, 36], [384, -50, 57]]}}
    )
    assert cli._workpiece_placement_hint(far, far_scenario, [0]) is None


def test_infeasible_run_logs_placement_hint_to_stderr(tmp_path: Path) -> None:
    env = dict(os.environ)
    paths = [str(ROOT), str(ROOT / "python")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["INSPECT_STUDIO_EXPORT_DIR"] = str(tmp_path / "exports")
    spec_path = tmp_path / "raw_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "seed": 42,
                "targets": [
                    {
                        "id": "raw_top",
                        "source_kind": "point_cloud_region",
                        "kind": "PCD_REGION",
                        "points_mm": [[0.0, 0.0, 100.02]],
                        "normals": [[0.0, 0.0, 1.0]],
                        "sensor_hint": [0.0, 0.0, 1.0],
                        "tolerance": {
                            "position_tol_mm": 0.5,
                            "angular_tol_rad": 0.35,
                            "coverage_threshold": 1.0,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "inspect_studio.cli",
            "run",
            "--part",
            str(DATA / "flange_housing.stl"),
            "--target-spec",
            str(spec_path),
            "--target-coverage",
            "1.0",
            "--fidelity",
            "low",
            "--headless",
            "--out",
            str(tmp_path / "raw_out"),
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    assert completed.returncode == 3
    document = json.loads(completed.stdout)
    hint = document["details"]["placement_hint"]
    assert hint["code"] == "WORKPIECE_AT_ORIGIN"
    assert f"placement hint [{hint['code']}]" in completed.stderr
    assert hint["option"] in completed.stderr
    assert "--part-offset 320,-130,36" in completed.stderr


def _visualizer_fake_renderer(monkeypatch, frames):
    visualizer = pytest.importorskip("sim.visualizer")
    open3d = pytest.importorskip("open3d")

    class _Bounds:
        def get_center(self):
            return [0.0, 0.0, 0.0]

        def get_extent(self):
            return [100.0, 100.0, 100.0]

    class _Scene:
        bounding_box = _Bounds()

        def __init__(self):
            self.cleared = 0

        def set_background(self, *_args):
            pass

        def add_geometry(self, *_args):
            pass

        def clear_geometry(self):
            self.cleared += 1

    class _Renderer:
        def __init__(self):
            self.scene = _Scene()
            self.calls = 0
            self.camera = None

        def setup_camera(self, fov, center, eye, up):
            self.camera = (fov, center, eye, up)

        def render_to_image(self):
            self.calls += 1
            frame = frames.pop(0) if len(frames) > 1 else frames[0]
            return open3d.geometry.Image(frame)

    renderer = _Renderer()
    constructed = []

    def _factory(width, height):
        constructed.append((width, height))
        return renderer

    monkeypatch.setattr(
        open3d.visualization.rendering, "OffscreenRenderer", _factory
    )
    return visualizer, renderer, constructed


def test_offscreen_render_retries_blank_and_torn_frames_on_same_renderer(
    tmp_path: Path, monkeypatch
) -> None:
    good = np.full((16, 16, 3), 220, dtype=np.uint8)
    black = np.zeros((16, 16, 3), dtype=np.uint8)
    torn = np.full((16, 16, 3), 220, dtype=np.uint8)
    torn[:4, :, :] = 0  # 25% unlit pixels -> torn buffer, not a real frame
    visualizer, renderer, constructed = _visualizer_fake_renderer(
        monkeypatch, [black.copy(), torn, good]
    )
    screenshot = tmp_path / "scene.png"
    result = visualizer.render(
        screenshot,
        scene_dataset={
            "workpiece": {
                "id": "unit_box",
                "vertices": [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 100.0, 0.0]],
                "triangles": [[0, 1, 2]],
            },
            "obstacles": [],
            "markers": {"positions": [], "ids": [], "diameter_mm": 8.0},
            "cameras": [],
        },
        coverage_payload={},
        trajectory_payload={"waypoints": [], "segments": []},
        width=32,
        height=24,
        geometry_dir=tmp_path,
    )
    assert result.status == "rendered", result.reason
    assert renderer.calls == 3
    assert len(constructed) == 1, "retries must reuse the same renderer"
    assert constructed[0] == (32, 24)
    assert screenshot.is_file()
    assert result.layers.get("workpiece_triangles") == 1


def test_offscreen_render_degrades_when_frames_stay_blank(
    tmp_path: Path, monkeypatch
) -> None:
    black = np.zeros((16, 16, 3), dtype=np.uint8)
    visualizer, renderer, constructed = _visualizer_fake_renderer(monkeypatch, [black])
    screenshot = tmp_path / "scene.png"
    result = visualizer.render(
        screenshot,
        scene_dataset={
            "workpiece": {
                "id": "unit_box",
                "vertices": [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 100.0, 0.0]],
                "triangles": [[0, 1, 2]],
            },
            "obstacles": [],
            "markers": {"positions": [], "ids": [], "diameter_mm": 8.0},
            "cameras": [],
        },
        coverage_payload={},
        trajectory_payload={"waypoints": [], "segments": []},
        geometry_dir=tmp_path,
    )
    assert result.status == "degraded"
    assert "stayed blank" in result.reason
    assert f"after {visualizer.OFFSCREEN_RENDER_ATTEMPTS} attempts" in result.reason
    assert renderer.calls == visualizer.OFFSCREEN_RENDER_ATTEMPTS
    assert len(constructed) == 1
    assert not screenshot.exists(), "a blank PNG must never be claimed as rendered"
    assert result.geometry_paths
    assert (tmp_path / "workpiece.ply").is_file()


def test_frame_problem_classifies_blank_torn_and_complete_frames() -> None:
    visualizer = pytest.importorskip("sim.visualizer")
    assert visualizer._frame_problem(np.zeros((4, 4, 3), dtype=np.uint8)) == "blank"
    assert visualizer._frame_problem(np.array([])) == "blank"
    torn = np.full((20, 20, 3), 220, dtype=np.uint8)
    torn[:6, :, :] = 0
    assert visualizer._frame_problem(torn).startswith("torn")
    assert visualizer._frame_problem(np.full((4, 4, 3), 220, dtype=np.uint8)) == ""


# ---------------------------------------------------------------------------
# Iteration 5 -- battery_case_tab5: placed target spec vs raw CAD mesh
# ---------------------------------------------------------------------------


def test_scenario_validation_refuses_targets_disjoint_from_placed_mesh() -> None:
    from inspect_studio import scenario
    from inspect_studio.config import ConfigError

    raw_mesh = {"vertices": [[-1326.4, 0.0, 332.86], [-1198.4, 80.0, 353.86]]}
    placed_targets = [{"positions": [[323.8, -136.1, 57.0]]}]
    with pytest.raises(ConfigError) as info:
        scenario._validate_targets_overlap_workpiece(raw_mesh, placed_targets)
    assert info.value.field == "target_spec"
    assert "--part-offset" in info.value.message
    assert "x[-1326.4, -1198.4]" in info.value.message
    assert "target bounds" in info.value.violations[0]["message"]
    assert len(info.value.violations) == 2

    placed_mesh = {"vertices": [[256.0, -210.0, 36.0], [384.0, -50.0, 57.0]]}
    # Point inside the placed bounds, or within the 10 mm surface margin, passes.
    scenario._validate_targets_overlap_workpiece(
        placed_mesh, [{"positions": [[300.0, -120.0, 50.0], [250.0, -120.0, 50.0]]}]
    )
    # A point well outside the margin must be refused.
    with pytest.raises(ConfigError):
        scenario._validate_targets_overlap_workpiece(
            placed_mesh, [{"positions": [[320.0 + 500.0, -130.0, 50.0]]}]
        )
    # Empty target datasets / datasets without positions are left to the
    # normal target-spec validation path.
    scenario._validate_targets_overlap_workpiece(placed_mesh, [{"positions": []}])
    scenario._validate_targets_overlap_workpiece(placed_mesh, [{"id": "no-positions"}])
    scenario._validate_targets_overlap_workpiece({"vertices": []}, placed_targets)


def test_cli_refuses_placed_target_spec_with_unplaced_mesh(tmp_path: Path) -> None:
    spec_path = tmp_path / "placed_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "seed": 42,
                "targets": [
                    {
                        "id": "placed_top",
                        "source_kind": "point_cloud_region",
                        "kind": "PCD_REGION",
                        "points_mm": [[323.8, -136.1, 57.0]],
                        "normals": [[0.0, 0.0, 1.0]],
                        "tolerance": {
                            "position_tol_mm": 0.5,
                            "angular_tol_rad": 0.35,
                            "coverage_threshold": 0.6,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    code, document = _run_cli(
        "run",
        "--part",
        str(DATA / "battery_case_tab5.step"),
        "--target-spec",
        str(spec_path),
        "--target-coverage",
        "0.6",
        "--fidelity",
        "mid",
        "--headless",
        "--out",
        str(tmp_path / "out"),
    )
    assert code == 2
    assert document["status"] == "error"
    assert document["code"] == "CONFIG_INVALID"
    assert document["details"]["field"] == "target_spec"
    assert "x[-1326.4, -1198.4]" in document["message"]
    assert "--part-offset" in document["message"]
    assert document["details"]["violation_count"] == 2


# ---------------------------------------------------------------------------
# Iteration 6 -- shock_tower_front: actionable coverage shortfall diagnostics
# ---------------------------------------------------------------------------


def test_coverage_shortfall_detail_lists_short_labels_and_truncates() -> None:
    ids = [f"pcd:PCD_REGION:abc:p{i:04d}" for i in range(15)]
    text = cli._coverage_shortfall_detail(0.375, 0.6, ids, 16)
    assert text.startswith(
        "coverage shortfall: achieved 0.3750 < target 0.6000; uncovered 15/16: p0000"
    )
    assert "p0011" in text
    assert "p0012" not in text
    assert "(+3 more)" in text
    assert cli._coverage_shortfall_detail(0.5, 1.0, [], 4).endswith("uncovered 0/4")


def test_cli_coverage_shortfall_logs_achieved_target_and_uncovered_points(
    tmp_path: Path,
) -> None:
    points = [
        [313.3793, -133.3333, 73.02], [353.7093, -123.84, 41.2221],
        [287.1307, -123.8913, 41.2221], [344.0383, -155.4599, 71.4524],
        [344.0383, -104.5401, 71.4524], [328.3708, -142.5005, 45.622],
        [297.7814, -104.2667, 63.1711], [295.7579, -155.8665, 62.6801],
        [327.99, -116.992, 48.2941], [289.6419, -133.3333, 73.02],
        [350.9569, -133.3333, 73.02], [297.9573, -142.6579, 45.1666],
        [313.3793, -152.6667, 73.02], [313.3793, -107.3333, 73.02],
        [344.0319, -140.3259, 52.5551], [328.3757, -155.0229, 64.6111],
    ]
    spec = tmp_path / "shock_spec.json"
    spec.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "seed": 42,
                "targets": [
                    {
                        "id": "shock_tower_top",
                        "source_kind": "point_cloud_region",
                        "kind": "PCD_REGION",
                        "points_mm": points,
                        "normals": [
                            [0.0, 0.0, 1.0], [0.0, 0.0, 1.0],
                            [0.0, 0.0, 1.0], [0.4638, -0.069, 0.8833],
                            [0.4638, 0.069, 0.8833], [-0.1245, 0.3546, 0.9267],
                            [-0.3679, 0.3076, 0.8775], [-0.1679, -0.3882, 0.9062],
                            [-0.1287, 0.4713, 0.8725], [0.0, 0.0, 1.0],
                            [0.0, 0.0, 1.0], [-0.3458, -0.3014, 0.8886],
                            [0.0, 0.0, 1.0], [-0.0, 0.0, 1.0],
                            [0.2697, -0.0627, 0.9609], [-0.1735, -0.1205, 0.9774],
                        ],
                        "sensor_hint": [0, 0, 1],
                        "tolerance": {
                            "position_tol_mm": 0.5,
                            "angular_tol_rad": 0.35,
                            "coverage_threshold": 0.6,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    env = dict(os.environ)
    paths = [str(ROOT), str(ROOT / "python")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    completed = subprocess.run(
        [
            sys.executable, "-m", "inspect_studio.cli", "run",
            "--part", str(DATA / "shock_tower_front.stp"),
            "--part-offset", "162.5,-130,6",
            "--target-spec", str(spec),
            "--target-coverage", "0.6",
            "--fidelity", "mid", "--headless",
            "--out", str(tmp_path / "out"),
        ],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
        encoding="utf-8", timeout=180,
    )
    assert completed.returncode == 3, completed.stderr
    document = json.loads(completed.stdout)
    assert document["code"] == "COVERAGE_SHORTFALL"
    assert document["details"]["global_coverage"] == pytest.approx(0.375)
    assert (
        "coverage shortfall: achieved 0.3750 < target 0.6000; uncovered 10/16: "
        "p0001, p0002, p0003, p0004, p0005, p0007, p0008, p0011, p0014, p0015"
    ) in completed.stderr


# ---------------------------------------------------------------------------
# Iteration 7 -- servo_futaba_s3003: placement suggestion in target mismatch
# ---------------------------------------------------------------------------


def test_workpiece_placement_suggestion_matches_hint_anchor_and_clearance() -> None:
    from inspect_studio import scenario

    # Raw servo mesh bounds: centre (0.75, 23.9), bottom -18.2 -> anchor placement.
    raw = {"min": [-27.3, 0.0, -18.2], "max": [28.8, 47.8, 18.2]}
    assert scenario.suggested_workpiece_translation(raw, clearance=75.0) == [
        319.25,
        -153.9,
        54.2,
    ]
    # Large tray whose anchor placement covers the base must be pushed clear.
    tray = {"min": [-320.0, -245.0, 0.0], "max": [320.0, 245.0, 97.0]}
    assert scenario.suggested_workpiece_translation(tray, clearance=75.0) == [
        395.0,
        -320.0,
        36.0,
    ]
    # A translated world AABB yields a replacement offset relative to the
    # current translation instead of double-applying it.
    placed = {"min": [0.0, -375.0, 36.0], "max": [640.0, 115.0, 133.0]}
    assert scenario.suggested_workpiece_translation(
        placed, clearance=75.0, translation=[320.0, -130.0, 36.0]
    ) == [395.0, -320.0, 36.0]
    assert scenario.format_part_offset_option([395.0, -320.0, 36.0]) == (
        "--part-offset 395,-320,36"
    )


def test_cli_target_mismatch_suggests_numeric_part_offset_for_iges(
    tmp_path: Path,
) -> None:
    spec = tmp_path / "placed_servo_spec.json"
    spec.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "seed": 42,
                "targets": [
                    {
                        "id": "placed_servo_top",
                        "source_kind": "point_cloud_region",
                        "kind": "PCD_REGION",
                        "points_mm": [[320.0, -130.0, 50.0]],
                        "normals": [[0.0, 0.0, 1.0]],
                        "tolerance": {
                            "position_tol_mm": 0.5,
                            "angular_tol_rad": 0.35,
                            "coverage_threshold": 0.3,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    env = dict(os.environ)
    paths = [str(ROOT), str(ROOT / "python")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    completed = subprocess.run(
        [
            sys.executable, "-m", "inspect_studio.cli", "run",
            "--part", str(DATA / "servo_futaba_s3003.iges"),
            "--target-spec", str(spec),
            "--target-coverage", "0.3",
            "--fidelity", "mid", "--headless",
            "--out", str(tmp_path / "out"),
        ],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
        encoding="utf-8", timeout=180,
    )
    assert completed.returncode == 2, completed.stderr
    document = json.loads(completed.stdout)
    assert document["code"] == "CONFIG_INVALID"
    assert document["details"]["field"] == "target_spec"
    assert (
        "suggested workbench placement: --part-offset 319.2321,-153.9,54.2499"
        in document["message"]
    )
    assert "--part-offset 319.2321,-153.9,54.2499" in (
        document["details"]["violations"][1]["message"]
    )


# ---------------------------------------------------------------------------
# Iteration 8 -- gantry_plate: explicit normals and first-hit surface identity
# ---------------------------------------------------------------------------

_GANTRY_POINTS = [
    [324.1704, -130.1476, 39.02],
    [287.7462, -98.7987, 39.02],
    [287.8429, -161.4989, 39.02],
    [351.4989, -97.8429, 39.02],
    [351.4989, -162.1571, 39.02],
    [290.3532, -129.9124, 39.02],
    [321.0833, -161.5667, 39.02],
    [321.2387, -99.6292, 39.02],
    [349.3, -130.0, 39.02],
    [306.4155, -145.853, 39.02],
    [304.4425, -114.2261, 39.02],
    [336.0096, -113.9717, 39.02],
    [335.9048, -148.1641, 39.02],
    [306.2296, -129.8524, 39.02],
    [303.3667, -160.3583, 39.02],
    [303.3667, -99.6417, 39.02],
    [320.0, -130.0, 36.0],
]
_GANTRY_NORMALS = [[0.0, 0.0, 1.0]] * 16 + [[0.0, 0.0, -1.0]]


def test_point_cloud_region_keeps_explicit_normals_against_sensor_hint() -> None:
    """The sensor hint disambiguates PCA normals, not caller-provided ones."""
    import inspect_core as core
    from inspect_studio import target_spec

    document = {
        "schema_version": "1.0",
        "seed": 42,
        "targets": [
            {
                "id": "underside_plate",
                "source_kind": "point_cloud_region",
                "kind": "PCD_REGION",
                "points_mm": [
                    [0.0, 0.0, 0.0],
                    [10.0, 0.0, 0.0],
                    [0.0, 10.0, 0.0],
                    [10.0, 10.0, 0.0],
                ],
                "normals": [[0.0, 0.0, -1.0]] * 4,
                "sensor_hint": [0.0, 0.0, 1.0],
                "tolerance": {
                    "position_tol_mm": 0.5,
                    "angular_tol_rad": 0.35,
                    "coverage_threshold": 1.0,
                },
            }
        ],
    }
    targets, datasets = target_spec.build_targets_from_spec(document, 42)
    assert [float(v) for v in targets[0].samples.normals[0]] == pytest.approx(
        [0.0, 0.0, -1.0]
    )
    assert [float(v) for v in datasets[0]["normals"][0]] == pytest.approx(
        [0.0, 0.0, -1.0]
    )

    # Without provided normals, PCA estimates still orient toward sensor_hint.
    region = core.PointCloudRegion()
    region.region_id = "pca_only"
    region.points = [
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [10.0, 10.0, 0.0],
    ]
    region.sensor_hint = [0.0, 0.0, 1.0]
    tolerance = core.Tolerance()
    tolerance.position_tol_mm = 0.5
    tolerance.angular_tol_rad = 0.35
    tolerance.coverage_threshold = 1.0
    pca_target = core.TargetNormalizer().from_point_cloud_region(region, tolerance)
    assert all(float(normal[2]) > 0.0 for normal in pca_target.samples.normals)


def test_cli_gantry_underside_target_reports_shortfall(tmp_path: Path) -> None:
    """A normal pointing at the workpiece underside must not be flipped upward.

    Point p0016 sits in the gantry plate's central hole with an explicit -Z
    normal. Before the fix ``OrientToward`` flipped it to +Z and the run
    reported 17/17 coverage (exit 0). After the fix the sample is unmeasurable
    (incidence_exceeded) and the CLI exits 3 with the shortfall diagnostic.
    """
    spec = tmp_path / "gantry_underside_spec.json"
    spec.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "seed": 42,
                "targets": [
                    {
                        "id": "gantry_plate_upward_faces",
                        "source_kind": "point_cloud_region",
                        "kind": "PCD_REGION",
                        "points_mm": _GANTRY_POINTS,
                        "normals": _GANTRY_NORMALS,
                        "sensor_hint": [0.0, 0.0, 1.0],
                        "tolerance": {
                            "position_tol_mm": 0.5,
                            "angular_tol_rad": 0.35,
                            "coverage_threshold": 1.0,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    env = dict(os.environ)
    paths = [str(ROOT), str(ROOT / "python")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["INSPECT_STUDIO_EXPORT_DIR"] = str(tmp_path / "exports")
    out = tmp_path / "out"
    completed = subprocess.run(
        [
            sys.executable, "-m", "inspect_studio.cli", "run",
            "--part", str(DATA / "gantry_plate.step"),
            "--part-offset", "320,-130,36",
            "--target-spec", str(spec),
            "--target-coverage", "1.0",
            "--fidelity", "mid", "--headless",
            "--out", str(out),
        ],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
        encoding="utf-8", timeout=180,
    )
    assert completed.returncode == 3, completed.stderr
    document = json.loads(completed.stdout)
    assert document["code"] == "COVERAGE_SHORTFALL"
    details = document["details"]
    assert details["global_coverage"] == pytest.approx(16.0 / 17.0)
    assert details["uncovered_point_ids"][0].endswith(":p0016")
    assert (
        "coverage shortfall: achieved 0.9412 < target 1.0000; "
        "uncovered 1/17: p0016"
    ) in completed.stderr
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    coverage = report["coverage"]
    assert coverage["per_point_covered"][-1] is False
    assert coverage["heatmap"]["classification"][-1] == "unmeasurable"
    assert coverage["classification"]["reason_counts"]["incidence_exceeded"] == 1


# ---------------------------------------------------------------------------
# Iteration 9 -- t8_housing_bracket: heatmap evidence linked to plan version
# ---------------------------------------------------------------------------

_T8_POINTS = [
    [320.9135, -135.0, 56.6006],
    [305.3271, -117.2295, 66.02],
    [334.6729, -117.2295, 66.02],
    [304.9963, -142.3324, 66.02],
    [335.0037, -142.3324, 66.02],
    [319.9387, -140.0, 40.33],
    [308.2955, -120.3851, 49.9656],
    [331.7045, -120.3851, 49.9656],
    [307.0188, -139.9366, 50.266],
    [333.7607, -140.9111, 50.8669],
    [320.2607, -125.0, 44.9353],
    [318.4529, -117.0634, 66.02],
    [316.6994, -141.0606, 66.02],
    [330.4395, -127.2652, 66.02],
    [309.4582, -127.1719, 66.02],
    [325.6667, -143.1094, 66.02],
]
_T8_NORMALS = [
    [-0.5156, 0.0, 0.8569],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, 1.0],
    [-0.3155, 0.4112, 0.8552],
    [0.3155, 0.4112, 0.8552],
    [0.5139, -0.0677, 0.8552],
    [-0.4641, 0.2311, 0.8551],
    [-0.0308, 0.0, 0.9995],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, 1.0],
]


def test_cli_heatmap_plan_version_matches_report_and_bundle(tmp_path: Path) -> None:
    """Native heatmap evidence must name the plan it belongs to.

    The heatmap is built from the native batch before the run fingerprint (and
    plan version) exists, so ``coverage.heatmap.plan_version`` used to be ``""``
    even though the report and bundle carried a real version. The digest is
    deliberately unchanged because it excludes plan_version.
    """
    spec = tmp_path / "t8_spec.json"
    spec.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "seed": 42,
                "targets": [
                    {
                        "id": "t8_housing_bracket_upward_faces",
                        "source_kind": "point_cloud_region",
                        "kind": "PCD_REGION",
                        "points_mm": _T8_POINTS,
                        "normals": _T8_NORMALS,
                        "sensor_hint": [0.0, 0.0, 1.0],
                        "tolerance": {
                            "position_tol_mm": 0.5,
                            "angular_tol_rad": 0.35,
                            "coverage_threshold": 0.3,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    env = dict(os.environ)
    paths = [str(ROOT), str(ROOT / "python")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["INSPECT_STUDIO_EXPORT_DIR"] = str(tmp_path / "exports")
    out = tmp_path / "out"
    completed = subprocess.run(
        [
            sys.executable, "-m", "inspect_studio.cli", "run",
            "--part", str(DATA / "t8_housing_bracket.step"),
            "--part-offset", "320,-130,50",
            "--target-spec", str(spec),
            "--target-coverage", "0.3",
            "--fidelity", "low", "--headless",
            "--out", str(out),
        ],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
        encoding="utf-8", timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    plan_version = report["plan_version"]
    assert plan_version.startswith("plan-")
    assert report["coverage"]["heatmap"]["plan_version"] == plan_version
    assert report["coverage"]["heatmap"]["heatmap_digest"].startswith("sha256:")
    coverage_file = json.loads((out / "coverage.json").read_text(encoding="utf-8"))
    assert coverage_file["heatmap"]["plan_version"] == plan_version
    bundle = json.loads((out / "plan_bundle.json").read_text(encoding="utf-8"))
    assert (
        bundle["payload"]["coverage_payload"]["heatmap"]["plan_version"]
        == plan_version
    )
    assert bundle["report"]["coverage"]["heatmap"]["plan_version"] == plan_version


# ---------------------------------------------------------------------------
# Iteration 10 -- car_door_inner_panel: large panel, .igs alias, reachability
# ---------------------------------------------------------------------------

_CAR_DOOR_POINTS = [
    [531.5495, -381.7708, 38.52],
    [81.5541, -99.5628, 38.52],
    [983.8092, -107.6185, 38.52],
    [83.3801, -593.0825, 38.52],
    [973.797, -600.5048, 38.52],
    [436.6667, -77.6667, 38.52],
    [262.9938, -389.9037, 42.02],
    [675.0103, -604.023, 38.52],
    [820.5268, -387.759, 38.52],
    [396.6333, -597.6667, 40.52],
    [675.0, -80.3333, 38.52],
    [84.0, -325.0, 38.52],
    [992.3333, -330.0, 38.52],
    [256.6077, -94.4246, 52.02],
    [858.3333, -221.3333, 52.02],
    [241.5476, -564.4698, 42.02],
]


def test_cli_car_door_igs_alias_keeps_large_panel_reachability_baseline(
    tmp_path: Path,
) -> None:
    """A 920x540 mm door panel placed per the workbench hint stays feasible.

    The panel is too large to both clear the robot base and sit under many of
    the fixed candidate stations, so 0.25 (4/16) is the honest reachability
    baseline: four targets on raised features near the station cluster are
    measurable, the rest fail out_of_fov / out_of_dof / below_min_scan_distance.
    This also pins the ``.igs`` spelling of the IGES container and verifies the
    heatmap evidence carries the same plan_version as the report.
    """
    spec = tmp_path / "car_door_spec.json"
    spec.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "seed": 42,
                "targets": [
                    {
                        "id": "car_door_inner_panel_upward_faces",
                        "source_kind": "point_cloud_region",
                        "kind": "PCD_REGION",
                        "points_mm": _CAR_DOOR_POINTS,
                        "normals": [[0.0, 0.0, 1.0]] * 16,
                        "sensor_hint": [0.0, 0.0, 1.0],
                        "tolerance": {
                            "position_tol_mm": 0.5,
                            "angular_tol_rad": 0.35,
                            "coverage_threshold": 0.2,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    env = dict(os.environ)
    paths = [str(ROOT), str(ROOT / "python")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["INSPECT_STUDIO_EXPORT_DIR"] = str(tmp_path / "exports")
    out = tmp_path / "out"
    completed = subprocess.run(
        [
            sys.executable, "-m", "inspect_studio.cli", "run",
            "--part", str(DATA / "car_door_inner_panel.igs"),
            "--part-offset", "535,-345,36",
            "--target-spec", str(spec),
            "--target-coverage", "0.2",
            "--fidelity", "low", "--headless",
            "--out", str(out),
        ],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
        encoding="utf-8", timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["status"] == "blocked"
    assert any(
        key.startswith("cell.scene.workpiece_format=IGES")
        for key in report["config"]["applied_overrides"]
    )
    assert report["scene"]["workpiece"]["triangle_count"] == 10378
    assert report["scene"]["workpiece"]["vertex_count"] == 7498
    # Greedy set-cover over the native verdicts certifies the same 4/16 targets
    # with 3 stations; the old certificate listed all 28 candidates.
    assert report["trajectory"]["measurement_station_count"] == 3
    coverage = report["coverage"]
    assert coverage["global_coverage"] == pytest.approx(0.25)
    assert coverage["per_target_coverage"] == [pytest.approx(0.25)]
    assert coverage["classification"]["class_counts"] == {
        "best_measurable": 2,
        "degraded_measurable": 2,
        "unmeasurable": 12,
    }
    assert coverage["classification"]["reason_counts"] == {
        "incidence_exceeded": 2,
        "ok": 4,
        "out_of_dof": 5,
        "out_of_fov": 10,
    }
    plan_version = report["plan_version"]
    assert plan_version.startswith("plan-")
    assert coverage["heatmap"]["plan_version"] == plan_version
    assert coverage["heatmap"]["heatmap_digest"].startswith("sha256:")


# ---------------------------------------------------------------------------
# Iteration 11 -- flange_housing + parametric_feature specs, strict spec keys
# ---------------------------------------------------------------------------
def _flange_parametric_spec(*, coverage_threshold: float = 0.25) -> dict:
    tol = {"position_tol_mm": 0.5, "angular_tol_rad": 0.35, "coverage_threshold": coverage_threshold}
    patch_tol = {"position_tol_mm": 0.1, "angular_tol_rad": 0.35, "coverage_threshold": coverage_threshold}
    return {
        "schema_version": "1.0",
        "seed": 42,
        "targets": [
            {
                "id": "flange_ring_patch",
                "source_kind": "parametric_feature",
                "shape": "PATCH",
                "origin_mm": [245.0, -130.0, 52.0],
                "axis": [0.0, 0.0, 1.0],
                "u_direction": [1.0, 0.0, 0.0],
                "extent_u_mm": 24.0,
                "extent_v_mm": 28.0,
                "tolerance": patch_tol,
            },
            {
                "id": "flange_top_patch",
                "source_kind": "parametric_feature",
                "shape": "PATCH",
                "origin_mm": [320.0, -177.5, 136.0],
                "axis": [0.0, 0.0, 1.0],
                "u_direction": [0.0, 1.0, 0.0],
                "extent_u_mm": 30.0,
                "extent_v_mm": 10.0,
                "tolerance": patch_tol,
            },
            {
                "id": "flange_top_circle",
                "source_kind": "parametric_feature",
                "shape": "CIRCLE",
                "origin_mm": [320.0, -130.0, 136.0],
                "axis": [0.0, 0.0, 1.0],
                "radius_mm": 47.5,
                "tolerance": tol,
            },
            {
                "id": "flange_outer_cylinder",
                "source_kind": "parametric_feature",
                "shape": "CYLINDER",
                "origin_mm": [320.0, -130.0, 88.0],
                "axis": [0.0, 0.0, 1.0],
                "u_direction": [1.0, 0.0, 0.0],
                "radius_mm": 55.0,
                "length_mm": 12.0,
                "tolerance": tol,
            },
        ],
    }


def test_target_spec_rejects_unknown_keys_and_bad_schema_version() -> None:
    """Typos such as ``tolerence`` / ``extentU_mm`` used to be dropped silently.

    The docstring promised unknown keys are rejected, but before iteration 11
    the adapter ignored them: a typo'd tolerance silently fell back to a 1.0
    coverage threshold and typo'd extents rendered the 40x30 mm default patch.
    """
    import copy

    from inspect_studio.config import ConfigError
    from inspect_studio import target_spec

    base = _flange_parametric_spec()

    typo_tolerance = copy.deepcopy(base)
    tol = typo_tolerance["targets"][0].pop("tolerance")
    typo_tolerance["targets"][0]["tolerence"] = tol
    with pytest.raises(ConfigError) as excinfo:
        target_spec.build_targets_from_spec(typo_tolerance, 42)
    assert excinfo.value.field == "target_spec.targets[0].tolerence"
    assert "unknown key" in excinfo.value.message
    assert "did you mean 'tolerance'?" in excinfo.value.message
    assert "allowed keys:" in excinfo.value.message

    typo_extent = copy.deepcopy(base)
    typo_extent["targets"] = [typo_extent["targets"][1]]
    entry = typo_extent["targets"][0]
    entry.pop("extent_u_mm")
    entry.pop("extent_v_mm")
    entry["extentU_mm"] = 30.0
    entry["extentV_mm"] = 10.0
    with pytest.raises(ConfigError) as excinfo:
        target_spec.build_targets_from_spec(typo_extent, 42)
    assert excinfo.value.field == "target_spec.targets[0].extentU_mm"
    assert "extentU_mm" in excinfo.value.message

    typo_tol_key = copy.deepcopy(base)
    typo_tol_key["targets"][0]["tolerance"]["tolerence"] = 0.3
    with pytest.raises(ConfigError) as excinfo:
        target_spec.build_targets_from_spec(typo_tol_key, 42)
    assert excinfo.value.field.endswith(".tolerance.tolerence")
    assert "unknown key" in excinfo.value.message
    assert "coverage_threshold" in excinfo.value.message

    unknown_top = copy.deepcopy(base)
    unknown_top["seeed"] = 7
    with pytest.raises(ConfigError) as excinfo:
        target_spec.build_targets_from_spec(unknown_top, 42)
    assert excinfo.value.field == "target_spec.seeed"
    assert "did you mean 'seed'?" in excinfo.value.message

    bad_schema = copy.deepcopy(base)
    bad_schema["schema_version"] = "2.0"
    with pytest.raises(ConfigError) as excinfo:
        target_spec.build_targets_from_spec(bad_schema, 42)
    assert excinfo.value.field == "target_spec.schema_version"
    assert "unsupported target spec schema_version" in excinfo.value.message

    bad_tolerance_shape = copy.deepcopy(base)
    bad_tolerance_shape["targets"][0]["tolerance"] = []
    with pytest.raises(ConfigError) as excinfo:
        target_spec.build_targets_from_spec(bad_tolerance_shape, 42)
    assert excinfo.value.field == "target_spec.targets[0].tolerance"

    # Leading-underscore annotations (configs/*.json convention) stay allowed.
    annotated = copy.deepcopy(base)
    annotated["_note"] = "demo annotation"
    annotated["targets"][0]["_hint"] = "patch on flange ring"
    annotated["targets"][0]["tolerance"]["_unit"] = "mm"
    annotated_targets, _ = target_spec.build_targets_from_spec(annotated, 42)
    assert len(annotated_targets) == 4

    # The clean document still normalizes to the expected parametric samples.
    targets, datasets = target_spec.build_targets_from_spec(base, 42)
    assert [len(t.samples.positions) for t in targets] == [9, 6, 24, 96]
    assert [d["kind"] for d in datasets] == ["PARAMETRIC"] * 4
    assert [d["source_kind"] for d in datasets] == ["parametric_feature"] * 4


def test_cli_flange_housing_parametric_targets_measurable_baseline(tmp_path: Path) -> None:
    """Iteration 11: real parametric PATCH/CIRCLE/CYLINDER targets on flange_housing."""
    spec = tmp_path / "flange_param_spec.json"
    spec.write_text(json.dumps(_flange_parametric_spec()), encoding="utf-8")
    env = dict(os.environ)
    paths = [str(ROOT), str(ROOT / "python")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["INSPECT_STUDIO_EXPORT_DIR"] = str(tmp_path / "exports")
    out = tmp_path / "out"
    completed = subprocess.run(
        [
            sys.executable, "-m", "inspect_studio.cli", "run",
            "--part", str(DATA / "flange_housing.stl"),
            "--part-offset", "320,-130,36",
            "--target-spec", str(spec),
            "--target-coverage", "0.25",
            "--fidelity", "low", "--headless",
            "--out", str(out),
        ],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
        encoding="utf-8", timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["status"] == "blocked"
    targets = report["scene"]["targets"]
    assert targets["count"] == 4
    assert targets["point_count"] == 135
    assert targets["ids"] == [
        "flange_ring_patch", "flange_top_patch",
        "flange_top_circle", "flange_outer_cylinder",
    ]
    assert report["trajectory"]["measurement_station_count"] == 3
    coverage = report["coverage"]
    assert coverage["global_coverage"] == pytest.approx(39 / 135)
    assert coverage["per_target_coverage"] == [
        pytest.approx(1.0), pytest.approx(1.0), pytest.approx(1.0), pytest.approx(0.0)
    ]
    assert coverage["classification"]["class_counts"] == {
        "best_measurable": 23,
        "degraded_measurable": 16,
        "unmeasurable": 96,
    }
    assert coverage["classification"]["reason_counts"] == {
        "incidence_exceeded": 96,
        "ok": 39,
        "out_of_fov": 72,
    }
    assert report["plan_version"].startswith("plan-")
    bundle = json.loads((out / "plan_bundle.json").read_text(encoding="utf-8"))
    dataset_targets = bundle["payload"]["scene_dataset"]["targets"]
    assert [t["source_kind"] for t in dataset_targets] == ["parametric_feature"] * 4
    assert [t["kind"] for t in dataset_targets] == ["PARAMETRIC"] * 4


# ---------------------------------------------------------------------------
# Iteration 12 -- structural_bracket + cad_face CAD_FACE/CAD_POINT/CAD_HOLE
# ---------------------------------------------------------------------------
def _bracket_cad_spec(*, coverage_threshold: float = 0.15) -> dict:
    face_tol = {"position_tol_mm": 0.1, "angular_tol_rad": 0.35, "coverage_threshold": coverage_threshold}
    point_tol = {"position_tol_mm": 0.5, "angular_tol_rad": 0.35, "coverage_threshold": coverage_threshold}
    return {
        "schema_version": "1.0",
        "seed": 42,
        "_note": "iteration 12 cad_face CAD_FACE/CAD_POINT/CAD_HOLE spec",
        "targets": [
            {
                "id": "bracket_base_face",
                "source_kind": "cad_face",
                "kind": "CAD_FACE",
                "support_points_mm": [
                    [300.0, -210.0, 48.02], [340.0, -210.0, 48.02],
                    [340.0, -196.0, 48.02], [300.0, -196.0, 48.02],
                ],
                "normal_hint": [0.0, 0.0, 1.0],
                "u_direction": [1.0, 0.0, 0.0],
                "tolerance": face_tol,
            },
            {
                "id": "bracket_top_face",
                "source_kind": "cad_face",
                "kind": "CAD_FACE",
                "support_points_mm": [
                    [276.0, -104.0, 114.02], [294.0, -104.0, 114.02],
                    [294.0, -90.0, 114.02], [276.0, -90.0, 114.02],
                ],
                "normal_hint": [0.0, 0.0, 1.0],
                "u_direction": [1.0, 0.0, 0.0],
                "tolerance": face_tol,
            },
            {
                "id": "bracket_point_samples",
                "source_kind": "cad_face",
                "kind": "CAD_POINT",
                "support_points_mm": [
                    [313.3519, -145.5951, 100.02],
                    [340.8391, -79.5284, 114.02],
                    [423.5334, -58.4624, 48.02],
                ],
                "normal_hint": [0.0, 0.0, 1.0],
                "tolerance": point_tol,
            },
            {
                "id": "bracket_bore_hole",
                "source_kind": "cad_face",
                "kind": "CAD_HOLE",
                "support_points_mm": [
                    [306.0, -130.0, 65.0], [334.0, -130.0, 65.0],
                    [320.0, -144.0, 65.0], [320.0, -116.0, 65.0],
                ],
                "normal_hint": [0.0, 0.0, 1.0],
                "radius_mm": 14.0,
                "length_mm": 16.0,
                "tolerance": point_tol,
            },
        ],
    }


def test_target_spec_cad_face_kind_routes_sampling_and_rejects_bad_kind() -> None:
    """Iteration 12: ``cad_face`` + ``kind`` used to only relabel the target.

    The adapter always sampled a CAD_FACE bounding-rectangle grid and then
    overwrote ``target.kind``: a CAD_POINT request expanded from 3 support
    points to 12 grid samples and a CAD_HOLE request collapsed to 4 flat face
    samples instead of the 48-point bore wall (16 angles x 3 levels, inward
    normals).
    """
    import copy
    import math

    from inspect_studio.config import ConfigError
    from inspect_studio import target_spec

    spec = _bracket_cad_spec()
    targets, datasets = target_spec.build_targets_from_spec(spec, 42)
    by_id = {t.id: t for t in targets}
    assert [len(t.samples.positions) for t in targets] == [6, 4, 3, 48]
    assert [t.kind.name for t in targets] == ["CAD_FACE", "CAD_FACE", "CAD_POINT", "CAD_HOLE"]
    assert [d["kind"] for d in datasets] == ["CAD_FACE", "CAD_FACE", "CAD_POINT", "CAD_HOLE"]
    assert [d["source_kind"] for d in datasets] == ["cad_face"] * 4
    assert [len(d["point_ids"]) for d in datasets] == [6, 4, 3, 48]

    point_target = by_id["bracket_point_samples"]
    assert all(":CAD_POINT:" in str(sample_id) for sample_id in datasets[2]["point_ids"])
    point_positions = [tuple(round(c, 4) for c in p) for p in point_target.samples.positions]
    assert point_positions == [
        (313.3519, -145.5951, 100.02),
        (340.8391, -79.5284, 114.02),
        (423.5334, -58.4624, 48.02),
    ]
    assert all(list(n) == [0.0, 0.0, 1.0] for n in point_target.samples.normals)

    hole = by_id["bracket_bore_hole"]
    assert all(":CAD_HOLE:" in str(sample_id) for sample_id in datasets[3]["point_ids"])
    z_levels = sorted({round(float(p[2]), 6) for p in hole.samples.positions})
    assert z_levels == [57.0, 65.0, 73.0]
    for position, normal in zip(hole.samples.positions, hole.samples.normals):
        dx = float(position[0]) - 320.0
        dy = float(position[1]) + 130.0
        assert math.hypot(dx, dy) == pytest.approx(14.0, abs=1e-6)
        # Inward radial normals: dot(normal, radial) == -radius.
        assert float(normal[0]) * dx + float(normal[1]) * dy == pytest.approx(-14.0, abs=1e-6)
        assert float(normal[2]) == pytest.approx(0.0, abs=1e-9)

    bad_kind = copy.deepcopy(spec)
    bad_kind["targets"] = [bad_kind["targets"][2]]
    bad_kind["targets"][0]["kind"] = "PARAMETRIC"
    with pytest.raises(ConfigError) as excinfo:
        target_spec.build_targets_from_spec(bad_kind, 42)
    assert excinfo.value.field == "target_spec.targets[0].kind"
    assert "must be one of" in excinfo.value.message
    assert "CAD_FACE" in excinfo.value.message


def test_target_spec_rejects_zero_direction_vectors() -> None:
    """Iteration 12: a zero hint/axis silently fell back to +Z/+X in C++.

    ``normal_hint [0,0,0]`` and ``axis [0,0,0]`` still produced a blocked plan
    facing +Z and ``sensor_hint [0,0,0]`` was accepted with 0% coverage. All
    direction fields now fail fast with the offending key named.
    """
    import copy

    from inspect_studio.config import ConfigError
    from inspect_studio import target_spec

    cad = copy.deepcopy(_bracket_cad_spec())
    cad["targets"] = [cad["targets"][0]]
    cad["targets"][0]["normal_hint"] = [0.0, 0.0, 0.0]
    with pytest.raises(ConfigError) as excinfo:
        target_spec.build_targets_from_spec(cad, 42)
    assert excinfo.value.field == "target_spec.targets[0].normal_hint"
    assert "non-zero direction vector" in excinfo.value.message
    assert excinfo.value.violations == [
        {"field": "target_spec.targets[0].normal_hint", "message": "zero vector cannot define a direction"}
    ]

    cad_u = copy.deepcopy(_bracket_cad_spec())
    cad_u["targets"] = [cad_u["targets"][0]]
    cad_u["targets"][0]["u_direction"] = [0.0, 0.0, 0.0]
    with pytest.raises(ConfigError) as excinfo:
        target_spec.build_targets_from_spec(cad_u, 42)
    assert excinfo.value.field == "target_spec.targets[0].u_direction"

    parametric = {
        "schema_version": "1.0",
        "seed": 42,
        "targets": [{
            "id": "zero_axis_patch", "source_kind": "parametric_feature", "shape": "PATCH",
            "origin_mm": [320.0, -202.0, 48.02], "axis": [0.0, 0.0, 0.0],
            "extent_u_mm": 20.0, "extent_v_mm": 10.0,
            "tolerance": {"position_tol_mm": 0.1, "angular_tol_rad": 0.35, "coverage_threshold": 0.15},
        }],
    }
    with pytest.raises(ConfigError) as excinfo:
        target_spec.build_targets_from_spec(parametric, 42)
    assert excinfo.value.field == "target_spec.targets[0].axis"
    assert "non-zero direction vector" in excinfo.value.message

    parametric_u = copy.deepcopy(parametric)
    parametric_u["targets"][0]["axis"] = [0.0, 0.0, 1.0]
    parametric_u["targets"][0]["u_direction"] = [0.0, 0.0, 0.0]
    with pytest.raises(ConfigError) as excinfo:
        target_spec.build_targets_from_spec(parametric_u, 42)
    assert excinfo.value.field == "target_spec.targets[0].u_direction"

    pcd = {
        "schema_version": "1.0",
        "seed": 42,
        "targets": [{
            "id": "zero_hint_region", "source_kind": "point_cloud_region",
            "points_mm": [[320.0, -202.0, 48.02], [324.0, -202.0, 48.02], [320.0, -198.0, 48.02]],
            "sensor_hint": [0.0, 0.0, 0.0],
            "tolerance": {"position_tol_mm": 0.5, "angular_tol_rad": 0.35, "coverage_threshold": 0.15},
        }],
    }
    with pytest.raises(ConfigError) as excinfo:
        target_spec.build_targets_from_spec(pcd, 42)
    assert excinfo.value.field == "target_spec.targets[0].sensor_hint"
    assert "non-zero direction vector" in excinfo.value.message


def test_cli_structural_bracket_cad_face_targets_baseline(tmp_path: Path) -> None:
    """Iteration 12: real cad_face CAD_FACE/CAD_POINT/CAD_HOLE targets on structural_bracket."""
    spec = tmp_path / "bracket_cad_spec.json"
    spec.write_text(json.dumps(_bracket_cad_spec()), encoding="utf-8")
    env = dict(os.environ)
    paths = [str(ROOT), str(ROOT / "python")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["INSPECT_STUDIO_EXPORT_DIR"] = str(tmp_path / "exports")
    out = tmp_path / "out"
    completed = subprocess.run(
        [
            sys.executable, "-m", "inspect_studio.cli", "run",
            "--part", str(DATA / "structural_bracket.stl"),
            "--part-offset", "320,-130,36",
            "--target-spec", str(spec),
            "--target-coverage", "0.15",
            "--fidelity", "low", "--headless",
            "--out", str(out),
        ],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
        encoding="utf-8", timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["status"] == "blocked"
    targets = report["scene"]["targets"]
    assert targets["count"] == 4
    assert targets["point_count"] == 61
    assert targets["ids"] == [
        "bracket_base_face", "bracket_top_face",
        "bracket_point_samples", "bracket_bore_hole",
    ]
    assert report["trajectory"]["measurement_station_count"] == 2
    assert report["trajectory"]["total_travel_mm"] == pytest.approx(111.35755277334415)
    coverage = report["coverage"]
    assert coverage["global_coverage"] == pytest.approx(10 / 61)
    assert coverage["per_target_coverage"] == [
        pytest.approx(0.5), pytest.approx(1.0), pytest.approx(1.0), pytest.approx(0.0)
    ]
    assert coverage["classification"]["class_counts"] == {
        "best_measurable": 9,
        "degraded_measurable": 1,
        "unmeasurable": 51,
    }
    assert coverage["classification"]["reason_counts"] == {
        "incidence_exceeded": 48,
        "ok": 10,
        "out_of_fov": 51,
        "projector_shadowed": 3,
    }
    assert report["plan_version"].startswith("plan-")
    assert report["export_gate"]["blocking_reasons"] == [
        "simulation_passed_approximate",
        "collision_proof_approximate",
        "collision_scope_incomplete",
        "scanner_capability_unverified",
        "calibration_unverified",
        "backend_parity_not_proven",
    ]
    bundle = json.loads((out / "plan_bundle.json").read_text(encoding="utf-8"))
    dataset_targets = bundle["payload"]["scene_dataset"]["targets"]
    assert [t["source_kind"] for t in dataset_targets] == ["cad_face"] * 4
    assert [t["kind"] for t in dataset_targets] == ["CAD_FACE", "CAD_FACE", "CAD_POINT", "CAD_HOLE"]
    assert [len(t["point_ids"]) for t in dataset_targets] == [6, 4, 3, 48]
    assert [t["point_ids"][0].split(":")[1] for t in dataset_targets] == [
        "CAD_FACE", "CAD_FACE", "CAD_POINT", "CAD_HOLE"
    ]

    # 0.25 threshold honestly reports COVERAGE_SHORTFALL once the bore wall's
    # 48 inaccessible points are actually sampled.
    spec25 = tmp_path / "bracket_cad_spec_cov25.json"
    spec25.write_text(json.dumps(_bracket_cad_spec(coverage_threshold=0.25)), encoding="utf-8")
    completed = subprocess.run(
        [
            sys.executable, "-m", "inspect_studio.cli", "run",
            "--part", str(DATA / "structural_bracket.stl"),
            "--part-offset", "320,-130,36",
            "--target-spec", str(spec25),
            "--target-coverage", "0.25",
            "--fidelity", "low", "--headless",
            "--out", str(tmp_path / "out25"),
        ],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
        encoding="utf-8", timeout=180,
    )
    assert completed.returncode == 3
    shortfall = json.loads(completed.stdout)
    assert shortfall["status"] == "error"
    assert shortfall["code"] == "COVERAGE_SHORTFALL"
    assert shortfall["details"]["global_coverage"] == pytest.approx(10 / 61)
    assert shortfall["details"]["target_coverage"] == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# Iteration 13 -- bearing_608zz + scanner-template lifecycle
# ---------------------------------------------------------------------------
def _bearing_spec() -> dict:
    points = [
        [324.7285, -130.8501, 43.02],
        [309.8268, -129.0296, 43.02],
        [317.9159, -120.0005, 43.02],
        [316.0643, -139.4224, 43.02],
        [326.9319, -122.4916, 43.02],
        [324.2991, -138.7157, 43.02],
        [316.4496, -126.7522, 43.02],
        [315.3810, -133.2274, 43.02],
    ]
    return {
        "schema_version": "1.0",
        "seed": 42,
        "targets": [{
            "id": "bearing_upward_faces",
            "source_kind": "point_cloud_region",
            "points_mm": points,
            "normals": [[0.0, 0.0, 1.0]] * len(points),
            "tolerance": {"position_tol_mm": 0.5, "angular_tol_rad": 0.35, "coverage_threshold": 0.6},
        }],
    }


def test_cli_scanner_template_edit_patch_errors_and_force_overwrite(tmp_path: Path) -> None:
    """Iteration 13: scanner-template edit/save CLI error envelopes and overwrite flow.

    Before the fix a missing or malformed patch file escaped as
    FileNotFoundError/JSONDecodeError (exit 5 INTERNAL, stage cli.main), and
    ``save --overwrite`` could never overwrite a template that had been edited
    from a separate source file because the stale-source guard compared
    ``audit.source_digest`` against the library file.
    """
    src = tmp_path / "src"
    lib = tmp_path / "lib"

    code, doc = _run_cli(
        "scanner-template", "new", "--template-id", "it13_draft",
        "--sensor-type", "area_structured_light", "--out", str(src / "draft.json"),
    )
    assert code == 0 and doc["status"] == "ok" and doc["template_id"] == "it13_draft"

    code, doc = _run_cli(
        "scanner-template", "edit", "--source", str(src / "draft.json"),
        "--patch", str(tmp_path / "no_such_patch.json"), "--out", str(src / "bad1.json"),
    )
    assert code == 2
    assert doc["code"] == "CONFIG_INVALID"
    assert doc["message"] == "patch file not found: no_such_patch.json"
    assert doc["details"]["stage"] == "scanner-template.edit"
    assert doc["details"]["field"] == "no_such_patch.json"

    broken = tmp_path / "broken.json"
    broken.write_text('{"model_name": "unterminated"', encoding="utf-8")
    code, doc = _run_cli(
        "scanner-template", "edit", "--source", str(src / "draft.json"),
        "--patch", str(broken), "--out", str(src / "bad2.json"),
    )
    assert code == 2
    assert doc["code"] == "CONFIG_INVALID"
    assert "broken.json: invalid JSON" in doc["message"]
    assert doc["details"]["field"] == "broken.json"
    assert doc["details"]["stage"] == "scanner-template.edit"

    array_patch = tmp_path / "array.json"
    array_patch.write_text("[1, 2, 3]", encoding="utf-8")
    code, doc = _run_cli(
        "scanner-template", "edit", "--source", str(src / "draft.json"),
        "--patch", str(array_patch), "--out", str(src / "bad3.json"),
    )
    assert code == 2
    assert doc["code"] == "CONFIG_INVALID"
    assert "patch must be a JSON object" in doc["message"]
    assert doc["details"]["field"] == "patch"

    # Patch files with a UTF-8 BOM must load like template files do.
    bom_patch = tmp_path / "bom_patch.json"
    bom_patch.write_text('{"model_name": "BOM edit"}', encoding="utf-8-sig")
    code, doc = _run_cli(
        "scanner-template", "edit", "--source", str(src / "draft.json"),
        "--patch", str(bom_patch), "--actor", "tester", "--out", str(src / "bom_edited.json"),
    )
    assert code == 0
    assert doc["change_set"] == [{
        "pointer": "/model_name", "op": "replace", "before": "TODO_CONFIRM", "after": "BOM edit",
    }]
    assert json.loads((src / "bom_edited.json").read_text(encoding="utf-8"))["model_name"] == "BOM edit"

    # Full lifecycle with a semantic overwrite onto an existing library file.
    good_patch = tmp_path / "good.json"
    good_patch.write_text(json.dumps({"model_name": "608ZZ bench scan"}), encoding="utf-8")
    conflict_patch = tmp_path / "conflict.json"
    conflict_patch.write_text(json.dumps({"model_name": "608ZZ bench scan v2"}), encoding="utf-8")
    code, doc = _run_cli(
        "scanner-template", "new", "--base-preset", "area_structured_light",
        "--template-id", "it13_preset", "--out", str(src / "preset.json"),
    )
    assert code == 0
    code, doc = _run_cli(
        "scanner-template", "copy", "--source", str(src / "preset.json"),
        "--new-id", "it13_copy", "--out", str(src / "copy.json"),
    )
    assert code == 0 and doc["template_id"] == "it13_copy"
    code, doc = _run_cli(
        "scanner-template", "edit", "--source", str(src / "copy.json"),
        "--patch", str(good_patch), "--actor", "tester", "--out", str(src / "edited.json"),
    )
    assert code == 0
    code, doc = _run_cli(
        "scanner-template", "import", "--source", str(src / "edited.json"),
        "--out", str(src / "imported.json"),
    )
    assert code == 0 and doc["template_id"] == "it13_copy" and doc["compatibility_mode"] is False
    code, doc = _run_cli(
        "scanner-template", "save", "--source", str(src / "imported.json"),
        "--directory", str(lib),
    )
    assert code == 0
    code, doc = _run_cli(
        "scanner-template", "edit", "--source", str(src / "copy.json"),
        "--patch", str(conflict_patch), "--actor", "tester", "--out", str(src / "conflict.json"),
    )
    assert code == 0
    code, doc = _run_cli(
        "scanner-template", "save", "--source", str(src / "conflict.json"),
        "--directory", str(lib),
    )
    assert code == 2 and doc["code"] == "TEMPLATE_CONFLICT"
    assert "different semantics" in doc["message"]
    code, doc = _run_cli(
        "scanner-template", "save", "--source", str(src / "conflict.json"),
        "--directory", str(lib), "--overwrite",
    )
    assert code == 2 and doc["code"] == "TEMPLATE_CONFLICT"
    assert "changed on disk after this template was loaded from it" in doc["message"]
    assert json.loads((lib / "it13_copy.json").read_text(encoding="utf-8"))["model_name"] == "608ZZ bench scan"

    code, doc = _run_cli(
        "scanner-template", "save", "--source", str(src / "conflict.json"),
        "--directory", str(lib), "--overwrite", "--force",
    )
    assert code == 0 and doc["status"] == "ok"
    code, doc = _run_cli("scanner-template", "list", "--directory", str(lib))
    assert code == 0
    assert [(t["template_id"], t["model_name"], t["config_version"]) for t in doc["templates"]] == [
        ("it13_copy", "608ZZ bench scan v2", 2)
    ]
    stored = json.loads((lib / "it13_copy.json").read_text(encoding="utf-8"))
    assert stored["model_name"] == "608ZZ bench scan v2"
    assert stored["audit"]["modified_by"] == "tester"


def test_cli_bearing_608zz_scanner_template_baseline(tmp_path: Path) -> None:
    """Iteration 13: bearing_608zz 8/8 baseline plus --scanner-template integration."""
    spec = tmp_path / "bearing_spec.json"
    spec.write_text(json.dumps(_bearing_spec()), encoding="utf-8")
    template = tmp_path / "bearing_preset.json"
    code, doc = _run_cli(
        "scanner-template", "new", "--base-preset", "area_structured_light",
        "--template-id", "it13_runner", "--out", str(template),
    )
    assert code == 0 and doc["status"] == "ok"

    env = dict(os.environ)
    paths = [str(ROOT), str(ROOT / "python")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["INSPECT_STUDIO_EXPORT_DIR"] = str(tmp_path / "exports")

    def run(extra=(), out_name="out"):
        completed = subprocess.run(
            [
                sys.executable, "-m", "inspect_studio.cli", "run",
                "--part", str(DATA / "bearing_608zz.stl"),
                "--part-offset", "320,-130,36",
                "--target-spec", str(spec),
                "--target-coverage", "0.6",
                "--fidelity", "mid", "--headless",
                "--out", str(tmp_path / out_name),
                *extra,
            ],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
            encoding="utf-8", timeout=180,
        )
        assert completed.returncode == 0, completed.stderr
        return json.loads(completed.stdout)

    default_report = run(out_name="default_out")
    report = run(("--scanner-template", str(template)), out_name="template_out")
    for payload in (default_report, report):
        assert payload["status"] == "blocked"
        # Path-independent fingerprint (see the fingerprint test at the end):
        # the same inputs must produce the same plan_version in any checkout.
        assert payload["plan_version"] == "plan-4cc0da9ffbfa"
        targets = payload["scene"]["targets"]
        assert targets["count"] == 1 and targets["point_count"] == 8
        assert targets["ids"] == ["bearing_upward_faces"]
        assert payload["trajectory"]["measurement_station_count"] == 1
        assert payload["trajectory"]["total_travel_mm"] == pytest.approx(0.0)
        coverage = payload["coverage"]
        assert coverage["global_coverage"] == pytest.approx(1.0)
        assert coverage["per_target_coverage"] == [pytest.approx(1.0)]
        assert coverage["classification"]["class_counts"] == {
            "best_measurable": 8, "degraded_measurable": 0, "unmeasurable": 0,
        }
        assert coverage["classification"]["reason_counts"] == {"ok": 8}
        assert payload["measurability"]["heatmap_digest"] == (
            "sha256:8cd8e4b34c121c58e07c2e5615dc130ee65d98928907907fbaebc6ed233219ab"
        )
        assert payload["trajectory"]["valid"] is True
        assert payload["export_gate"]["blocking_reasons"] == [
            "simulation_passed_approximate",
            "collision_proof_approximate",
            "collision_scope_incomplete",
            "scanner_capability_unverified",
            "calibration_unverified",
            "backend_parity_not_proven",
        ]
    assert default_report["scanner_capability"]["source"] == "scanner_preset"
    assert report["scanner_capability"]["source"] == "scanner_template"
    assert report["scanner_capability"]["id"] == "it13_runner"
    assert report["scanner_capability"]["status"] == "simulation_assumption"


# ---------------------------------------------------------------------------
# Iteration 14 -- battery_tray + strict --set overrides / --require-exportable
# ---------------------------------------------------------------------------
def _tray_spec() -> dict:
    points = [
        [395.6667, -343.3333, 92.02],
        [88.165, -92.6519, 133.02],
        [701.835, -92.6519, 133.02],
        [88.165, -547.3481, 133.02],
        [701.835, -547.3481, 133.02],
        [405.9271, -80.0228, 133.02],
        [621.6667, -296.6667, 40.02],
        [168.3333, -343.3333, 40.02],
        [341.0, -560.0, 133.02],
        [521.0, -492.0, 40.02],
        [269.0, -148.0, 40.02],
        [82.636, -276.1536, 133.02],
        [707.364, -363.8464, 133.02],
        [269.0, -443.0, 40.02],
        [521.0, -197.0, 40.02],
        [568.5938, -82.7037, 133.02],
    ]
    return {
        "schema_version": "1.0",
        "seed": 42,
        "targets": [{
            "id": "battery_tray_upward_faces",
            "source_kind": "point_cloud_region",
            "points_mm": points,
            "normals": [[0.0, 0.0, 1.0]] * len(points),
            "tolerance": {"position_tol_mm": 0.5, "angular_tol_rad": 0.35, "coverage_threshold": 0.3},
        }],
    }


def test_apply_overrides_rejects_unknown_readonly_and_conflicting_paths() -> None:
    """Iteration 14: --set may only touch real config keys and resolves once.

    Before the fix an unknown key such as ``cell.scene.tolerence_mm=0.1`` was
    written into the document and reported in ``applied_overrides`` while no
    planner code ever read it; a second override on the same path silently
    replaced the first (``--part-offset`` could mask an explicit ``--set``).
    """
    from inspect_studio import config as config_module

    with pytest.raises(config_module.ConfigError) as excinfo:
        config_module.load_config(overrides=["cell.scene.tolerence_mm=0.1"])
    error = excinfo.value
    assert error.code == "CONFIG_INVALID"
    assert error.field == "overrides[0]"
    assert error.violations[0]["path"] == "cell.scene.tolerence_mm"

    with pytest.raises(config_module.ConfigError) as excinfo:
        config_module.load_config(overrides=["cell.scene.candidate_pose_cnt=8"])
    error = excinfo.value
    assert error.field == "overrides[0]"
    assert "did you mean 'cell.scene.candidate_pose_count'?" in error.message
    assert error.violations[0]["suggestions"] == ["cell.scene.candidate_pose_count"]

    with pytest.raises(config_module.ConfigError) as excinfo:
        config_module.load_config(overrides=["cell. scene.candidate_pose_count=8"])
    assert excinfo.value.field == "overrides[0].path"
    assert "whitespace" in excinfo.value.message

    for text in ("cell._note=hello", "cell.schema_version=9.9"):
        with pytest.raises(config_module.ConfigError) as excinfo:
            config_module.load_config(overrides=[text])
        assert excinfo.value.field == "overrides[0]"
        assert "read-only" in excinfo.value.message

    with pytest.raises(config_module.ConfigError) as excinfo:
        config_module.load_config(overrides=["cell.scene=oops"])
    assert excinfo.value.field == "cell.scene"
    assert "object" in excinfo.value.message

    with pytest.raises(config_module.ConfigError) as excinfo:
        config_module.load_config(overrides=["robot.collision.link_radii_mm.0=70"])
    assert excinfo.value.field == "robot.collision.link_radii_mm"
    assert "list" in excinfo.value.message

    with pytest.raises(config_module.ConfigError) as excinfo:
        config_module.load_config(overrides=[
            "cell.scene.candidate_pose_count=8",
            "cell.scene.candidate_pose_count=6",
        ])
    error = excinfo.value
    assert error.field == "overrides[1]"
    assert error.violations[0]["path"] == "cell.scene.candidate_pose_count"
    assert error.violations[0]["first_override"] == "cell.scene.candidate_pose_count=8"
    assert error.violations[0]["second_override"] == "cell.scene.candidate_pose_count=6"

    # Descending through an existing scalar keeps the scalar's field name.
    with pytest.raises(config_module.ConfigError) as excinfo:
        config_module.load_config(overrides=["cell.seed.value=1"])
    assert excinfo.value.field == "cell.seed"

    identical = config_module.load_config(overrides=[
        "cell.scene.candidate_pose_count=8",
        "cell.scene.candidate_pose_count=8",
    ])
    assert identical.candidate_pose_count() == 8

    placed = config_module.load_config(
        overrides=["cell.scene.workpiece_translation_mm=[395,-320,36]"]
    )
    assert placed.workpiece_translation_mm() == [395.0, -320.0, 36.0]


def test_cli_validate_set_errors_and_battery_tray_require_exportable(tmp_path: Path) -> None:
    """Iteration 14: battery_tray baseline with --require-exportable and --set."""
    code, doc = _run_cli("validate", "--set", "cell.scene.tolerence_mm=0.1")
    assert code == 2 and doc["code"] == "CONFIG_INVALID"
    assert doc["details"]["field"] == "overrides[0]"
    assert doc["details"]["violations"][0]["path"] == "cell.scene.tolerence_mm"

    code, doc = _run_cli("validate", "--set", "cell.scene.candidate_pose_cnt=8")
    assert code == 2 and doc["code"] == "CONFIG_INVALID"
    assert "did you mean 'cell.scene.candidate_pose_count'?" in doc["message"]

    code, doc = _run_cli("validate", "--set", "cell. scene.candidate_pose_count=8")
    assert code == 2 and doc["details"]["field"] == "overrides[0].path"

    code, doc = _run_cli(
        "validate",
        "--set", "cell.scene.candidate_pose_count=8",
        "--set", "cell.scene.candidate_pose_count=6",
    )
    assert code == 2 and doc["code"] == "CONFIG_INVALID"
    assert doc["details"]["field"] == "overrides[1]"

    code, doc = _run_cli(
        "validate", "--set", "cell.scene.workpiece_translation_mm=[395,-320,36]"
    )
    assert code == 0 and doc["workpiece"]["translation_mm"] == [395.0, -320.0, 36.0]

    spec = tmp_path / "tray_spec_30.json"
    spec.write_text(json.dumps(_tray_spec()), encoding="utf-8")
    env = dict(os.environ)
    paths = [str(ROOT), str(ROOT / "python")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["INSPECT_STUDIO_EXPORT_DIR"] = str(tmp_path / "exports")

    def run(extra=(), out_name="out"):
        completed = subprocess.run(
            [
                sys.executable, "-m", "inspect_studio.cli", "run",
                "--part", str(DATA / "battery_tray.stl"),
                "--part-offset", "395,-320,36",
                "--target-spec", str(spec),
                "--target-coverage", "0.3",
                "--fidelity", "mid", "--headless",
                "--out", str(tmp_path / out_name),
                *extra,
            ],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
            encoding="utf-8", timeout=180,
        )
        return completed.returncode, json.loads(completed.stdout)

    gate_reasons = [
        "simulation_passed_approximate",
        "collision_proof_approximate",
        "collision_scope_incomplete",
        "scanner_capability_unverified",
        "calibration_unverified",
        "backend_parity_not_proven",
    ]
    req_dir = tmp_path / "req_out"
    code, doc = run(("--require-exportable",), out_name="req_out")
    assert code == 3 and doc["code"] == "EXPORT_BLOCKED"
    assert doc["details"]["blocking_reasons"] == gate_reasons
    assert doc["details"]["gate_code"] == "SIMULATION_FAILED"
    assert doc["details"]["plan_version"] == "plan-0a992ca985ca"
    assert doc["details"]["artifacts"]["report"] == str(req_dir / "report.json")
    saved = json.loads((req_dir / "report.json").read_text(encoding="utf-8"))
    assert saved["status"] == "blocked"
    assert saved["plan_version"] == "plan-0a992ca985ca"
    assert saved["scene"]["targets"]["point_count"] == 16
    assert saved["trajectory"]["measurement_station_count"] == 4
    assert saved["trajectory"]["valid"] is True
    assert saved["coverage"]["global_coverage"] == pytest.approx(0.3125)
    assert saved["coverage"]["per_target_coverage"] == [pytest.approx(0.3125)]
    assert saved["measurability"]["heatmap_digest"] == (
        "sha256:c6b1392ba7af1467e0f8487408a3bbc429a2cb0fbdd2a7102762c5d2e62b7967"
    )
    assert saved["export_gate"]["allowed"] is False
    assert saved["export_gate"]["blocking_reasons"] == gate_reasons
    for name in ("coverage.json", "plan_bundle.json", "report.json", "summary.md",
                 "timing.json", "trajectory.json", "uncovered_points.json"):
        assert (req_dir / name).is_file()

    # --set and --part-offset naming the same key with different values conflict.
    code, doc = run(
        ("--set", "cell.scene.workpiece_translation_mm=[320,-130,36]"),
        out_name="conflict_out",
    )
    assert code == 2 and doc["code"] == "CONFIG_INVALID"
    assert doc["details"]["field"] == "overrides[1]"
    assert doc["details"]["violations"][0]["path"] == "cell.scene.workpiece_translation_mm"
    assert "conflicts with override #0" in doc["message"]

    # A valid --set reaches planning: 8 candidates cover only 0.25 < 0.3.
    code, doc = run(
        ("--set", "cell.scene.candidate_pose_count=8"),
        out_name="set_pose_out",
    )
    assert code == 3 and doc["code"] == "COVERAGE_SHORTFALL"
    assert doc["details"]["candidate_count"] == 8
    assert doc["details"]["global_coverage"] == pytest.approx(0.25)
    assert doc["details"]["target_coverage"] == pytest.approx(0.3)
    assert doc["details"]["infeasible"] is True
    assert (tmp_path / "set_pose_out" / "plan_bundle.json").is_file()


# ---------------------------------------------------------------------------
# Iteration 15 -- battery_case_tab5 (STEP): --plan-video status, strict video
# options, replay/calibrate/quality error envelopes.
# ---------------------------------------------------------------------------
_CASE15_POINTS = [
    [323.7987, -136.1419, 57.0166],
    [257.2108, -92.1027, 57.0166],
    [256.9948, -167.4876, 57.0166],
    [382.5313, -91.7772, 57.0166],
    [382.9975, -167.4876, 57.0166],
    [303.2961, -96.2969, 39.2321],
    [298.5304, -168.9308, 57.0166],
    [339.9961, -91.2, 57.0166],
    [284.5597, -128.427, 57.0166],
    [344.3547, -168.4565, 57.0166],
    [381.8528, -129.6381, 57.0166],
    [351.7724, -120.5155, 57.0166],
    [262.6223, -117.0, 46.5564],
    [348.5073, -144.5311, 57.0166],
    [307.3559, -119.0265, 55.5166],
    [336.6961, -106.2031, 39.2321],
]


def _case15_spec(threshold: float = 0.6) -> dict:
    return {
        "schema_version": "1.0",
        "seed": 42,
        "targets": [{
            "id": "battery_case_top_faces",
            "source_kind": "point_cloud_region",
            "points_mm": _CASE15_POINTS,
            "normals": [[0.0, 0.0, 1.0]] * len(_CASE15_POINTS),
            "tolerance": {
                "position_tol_mm": 0.5,
                "angular_tol_rad": 0.35,
                "coverage_threshold": threshold,
            },
        }],
    }


def _case15_env(tmp_path: Path) -> dict:
    env = dict(os.environ)
    paths = [str(ROOT), str(ROOT / "python")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["INSPECT_STUDIO_EXPORT_DIR"] = str(tmp_path / "exports")
    env["PYTHONUTF8"] = "1"
    return env


def _case15_run(env: dict, *args: str, timeout: int = 240) -> tuple[int, dict]:
    completed = subprocess.run(
        [sys.executable, "-m", "inspect_studio.cli", *args],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )
    return completed.returncode, json.loads(completed.stdout)


def _case15_calibration(count: int = 10, seed: int = 20261217) -> dict:
    from sim import hand_eye

    def pose(rng: np.random.Generator, centre=None, spread: float = 200.0) -> np.ndarray:
        matrix = np.eye(4)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        matrix[:3, :3] = hand_eye._exp_rotvec(axis * rng.uniform(0.2, 2.5))
        if centre is None:
            matrix[:3, 3] = rng.uniform(-spread, spread, size=3)
        else:
            matrix[:3, 3] = np.asarray(centre, dtype=float) + rng.normal(0.0, spread, 3)
        return matrix

    rng = np.random.default_rng(seed)
    true_x = pose(rng, (40.0, 0.0, 120.0), 10.0)
    target = pose(rng, (320.0, -130.0, 100.0), 5.0)
    entries = []
    for index in range(count):
        robot = pose(rng)
        camera = np.linalg.inv(true_x) @ np.linalg.inv(robot) @ target
        entries.append({
            "index": index,
            "robot_pose": hand_eye.pose_from_matrix(robot),
            "target_pose_in_camera": hand_eye.pose_from_matrix(camera),
        })
    return {"convention": "eye_in_hand", "samples": entries}


def test_render_plan_video_validates_options_and_preflights_ffmpeg(tmp_path, monkeypatch):
    from inspect_studio import plan_video

    payload = {"simulation_timeline": {"frames": [{"time_s": 0.0}, {"time_s": 0.5}]}}
    for index, bad_fps in enumerate((0.0, -4.0, float("nan"), float("inf"))):
        output = tmp_path / f"bad_fps_{index}.gif"
        with pytest.raises(plan_video.PlanVideoError, match="fps"):
            plan_video.render_plan_video(payload, output, fps=bad_fps)
        assert not output.exists()
    for index, (bad_width, bad_height) in enumerate(((0, 240), (320, -1))):
        output = tmp_path / f"bad_size_{index}.gif"
        with pytest.raises(plan_video.PlanVideoError, match="width and height"):
            plan_video.render_plan_video(
                payload, output, width=bad_width, height=bad_height
            )
        assert not output.exists()

    monkeypatch.setattr(plan_video.shutil, "which", lambda name: None)
    mp4 = tmp_path / "clip.mp4"
    with pytest.raises(plan_video.PlanVideoError, match="ffmpeg"):
        plan_video.render_plan_video(
            payload, mp4, width=320, height=240, fps=2.0, max_frames=2
        )
    assert not mp4.exists()

    # An unknown container still falls back to GIF, but the report now carries
    # the GIF's real frame delay and playback length instead of 1/fps.
    info = plan_video.render_plan_video(
        payload, tmp_path / "clip.mov", width=320, height=240, fps=30.0, max_frames=2
    )
    assert info["path"].endswith("clip.gif") and info["format"] == "gif"
    assert Path(info["path"]).is_file()
    assert info["frame_count"] == 2 and info["source_frame_count"] == 2
    assert info["frame_delay_ms"] == 40
    assert info["duration_s"] == pytest.approx(0.08)


def test_cli_run_plan_video_records_status_and_calibrate_quality_errors(tmp_path):
    from sim import measurement_quality

    env = _case15_env(tmp_path)
    spec = tmp_path / "case15_spec.json"
    spec.write_text(json.dumps(_case15_spec()), encoding="utf-8")

    # --plan-video success: the video status is recorded in stdout, report.json
    # and the plan bundle instead of being logged and dropped.
    out_dir = tmp_path / "video_out"
    gif = out_dir / "plan_preview.gif"
    code, doc = _case15_run(
        env, "run", "--part", str(DATA / "battery_case_tab5.step"),
        "--part-offset", "1582.4,-170,-296.86",
        "--target-spec", str(spec), "--target-coverage", "0.6",
        "--fidelity", "low", "--headless", "--out", str(out_dir),
        "--plan-video", str(gif), "--video-fps", "4",
    )
    assert code == 0 and doc["status"] == "blocked"
    assert doc["coverage"]["global_coverage"] == pytest.approx(0.875)
    video = doc["plan_video"]
    assert video["status"] == "rendered"
    assert video["requested_path"] == str(gif)
    assert video["path"] == str(gif) and gif.is_file()
    assert video["format"] == "gif"
    assert video["fps"] == pytest.approx(4.0)
    assert (video["width"], video["height"]) == (960, 600)
    assert video["frame_count"] > 0
    assert video["source_frame_count"] >= video["frame_count"]
    assert video["frame_delay_ms"] == 250
    assert video["duration_s"] == pytest.approx(video["frame_count"] * 0.25)
    saved = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert saved["plan_video"] == video
    bundle = json.loads((out_dir / "plan_bundle.json").read_text(encoding="utf-8"))
    assert bundle["report"]["plan_video"] == video

    # --plan-video failure: the artefacts are written, the report records the
    # failed request and the CLI exits CONFIG_INVALID instead of 0.
    blocker = tmp_path / "blocker.txt"
    blocker.write_text("occupied", encoding="utf-8")
    fail_dir = tmp_path / "video_fail_out"
    code, doc = _case15_run(
        env, "run", "--part", str(DATA / "battery_case_tab5.step"),
        "--part-offset", "1582.4,-170,-296.86",
        "--target-spec", str(spec), "--target-coverage", "0.6",
        "--fidelity", "low", "--headless", "--out", str(fail_dir),
        "--plan-video", str(blocker / "preview.gif"),
    )
    assert code == 2 and doc["code"] == "CONFIG_INVALID"
    details = doc["details"]
    assert details["stage"] == "run.plan_video"
    assert details["field"] == "video.path"
    assert details["plan_version"] == saved["plan_version"]
    assert details["plan_video"]["status"] == "failed"
    assert details["plan_video"]["requested_path"] == str(blocker / "preview.gif")
    assert details["plan_video"]["error"]
    assert details["artifacts"]["report"] == str(fail_dir / "report.json")
    failed = json.loads((fail_dir / "report.json").read_text(encoding="utf-8"))
    assert failed["plan_video"] == details["plan_video"]

    # Invalid --video-fps / empty --plan-video are rejected before planning.
    for flag_value, expected_field, expected_message in (
        ("0", "video.fps", "fps"),
        ("nan", "video.fps", "fps"),
    ):
        code, doc = _case15_run(
            env, "run", "--part", str(DATA / "battery_case_tab5.step"),
            "--part-offset", "1582.4,-170,-296.86",
            "--target-spec", str(spec), "--target-coverage", "0.6",
            "--fidelity", "low", "--headless",
            "--plan-video", str(tmp_path / "x.gif"), "--video-fps", flag_value,
        )
        assert code == 2 and doc["code"] == "CONFIG_INVALID"
        assert doc["details"]["field"] == expected_field
        assert expected_message in doc["message"]
    code, doc = _case15_run(
        env, "run", "--part", str(DATA / "battery_case_tab5.step"),
        "--part-offset", "1582.4,-170,-296.86",
        "--target-spec", str(spec), "--target-coverage", "0.6",
        "--fidelity", "low", "--headless", "--plan-video", " ",
    )
    assert code == 2 and doc["code"] == "CONFIG_INVALID"
    assert doc["details"]["field"] == "video.path"

    # Replay: path/option errors are CONFIG_INVALID; success records the video.
    code, doc = _case15_run(env, "replay", "--input", str(out_dir / "plan_bundle.json"),
                            "--out", str(blocker))
    assert code == 2 and doc["code"] == "CONFIG_INVALID"
    assert doc["details"]["stage"] == "replay.out"
    assert doc["details"]["field"] == "out"
    code, doc = _case15_run(env, "replay", "--input", str(out_dir / "plan_bundle.json"),
                            "--video", str(tmp_path / "r.gif"), "--fps", "0")
    assert code == 2 and doc["details"]["field"] == "video.fps"
    code, doc = _case15_run(env, "replay", "--input", str(out_dir / "plan_bundle.json"),
                            "--video", str(tmp_path / "r.gif"), "--width", "-5")
    assert code == 2 and doc["details"]["field"] == "video.width"
    replay_out = tmp_path / "replay_out"
    replay_gif = replay_out / "replay.gif"
    code, doc = _case15_run(
        env, "replay", "--input", str(out_dir / "plan_bundle.json"),
        "--out", str(replay_out), "--video", str(replay_gif),
        "--width", "320", "--height", "240", "--fps", "4",
    )
    assert code == 0 and doc["reproduced"] is True
    assert doc["video"]["path"] == str(replay_gif) and replay_gif.is_file()
    assert (doc["video"]["width"], doc["video"]["height"]) == (320, 240)
    replay_summary = json.loads(
        (replay_out / "replay_summary.json").read_text(encoding="utf-8")
    )
    assert replay_summary["video"] == doc["video"]
    summary_md = (replay_out / "summary.md").read_text(encoding="utf-8")
    assert "规划视频" in summary_md and str(replay_gif) in summary_md

    # Calibrate: nested --out is created, a directory --out / negative
    # --exclude / malformed pose are CONFIG_INVALID instead of exit 5.
    calib = tmp_path / "calib.json"
    calib.write_text(json.dumps(_case15_calibration()), encoding="utf-8")
    calib_out = tmp_path / "nested" / "deeper" / "calib_result.json"
    code, doc = _case15_run(env, "calibrate", "--samples", str(calib),
                            "--out", str(calib_out))
    assert code == 0 and doc["status"] == "ok" and calib_out.is_file()
    code, doc = _case15_run(env, "calibrate", "--samples", str(calib),
                            "--out", str(tmp_path))
    assert code == 2 and doc["code"] == "CONFIG_INVALID"
    assert doc["details"]["stage"] == "calibrate"
    assert doc["details"]["field"] == "out"
    code, doc = _case15_run(env, "calibrate", "--samples", str(calib),
                            "--exclude", "-1")
    assert code == 2 and doc["code"] == "CONFIG_INVALID"
    assert doc["details"]["field"] == "exclude"
    assert doc["details"]["values"] == [-1]
    broken = _case15_calibration()
    broken["samples"][0]["robot_pose"]["position_mm"] = [0.0, 1.0]
    broken_path = tmp_path / "calib_broken.json"
    broken_path.write_text(json.dumps(broken), encoding="utf-8")
    code, doc = _case15_run(env, "calibrate", "--samples", str(broken_path))
    assert code == 2 and doc["code"] == "CONFIG_INVALID"
    assert "position_mm" in doc["message"]

    # Quality: bare sample arrays are accepted, --out errors are
    # CONFIG_INVALID, and string booleans are rejected instead of read as true.
    samples = [{
        "distance_mm": 400.0 + 20.0 * index,
        "incidence_deg": -10.0 + 4.0 * index,
        "intensity": round(0.2 + 0.05 * index, 3),
        "valid": index % 3 != 0,
        "area_mm2": 1.0 + index,
    } for index in range(12)]
    q_path = tmp_path / "quality.json"
    q_path.write_text(json.dumps(samples), encoding="utf-8")
    q_out = tmp_path / "q_nested" / "quality.json"
    code, doc = _case15_run(env, "quality", "--samples", str(q_path),
                            "--out", str(q_out))
    assert code == 0 and doc["status"] == "ok" and q_out.is_file()
    assert doc["fit"]["source"] == "fitted"
    code, doc = _case15_run(env, "quality", "--samples", str(q_path),
                            "--no-fit", "--out", str(tmp_path))
    assert code == 2 and doc["code"] == "CONFIG_INVALID"
    assert doc["details"]["stage"] == "quality"
    assert doc["details"]["field"] == "out"
    stringy = [{**item, "valid": "true" if index % 2 == 0 else "false"}
               for index, item in enumerate(samples)]
    str_path = tmp_path / "quality_strings.json"
    str_path.write_text(json.dumps({"samples": stringy}), encoding="utf-8")
    code, doc = _case15_run(env, "quality", "--samples", str(str_path), "--no-fit")
    assert code == 2 and doc["code"] == "CONFIG_INVALID"
    assert "boolean" in doc["message"]

    kwargs = {"distance_mm": 480.0, "incidence_deg": 12.0, "intensity": 0.5}
    assert measurement_quality.MeasurementSample.from_payload(
        {**kwargs, "valid": 1}).valid is True
    assert measurement_quality.MeasurementSample.from_payload(
        {**kwargs, "has_depth": 0}).valid is False
    for bad_verdict in ("false", "true", 2, None):
        with pytest.raises(ValueError):
            measurement_quality.MeasurementSample.from_payload(
                {**kwargs, "valid": bad_verdict})


# ---------------------------------------------------------------------------
# Iteration 16 -- shock_tower_front (.stp): plan_bundle tamper / corruption matrix
# ---------------------------------------------------------------------------


def _case16_bundle() -> dict:
    from test_t61_plan_export_replay_video import _payload

    return plan_bundle.build_plan_bundle(_payload())


def _case16_reseal(bundle: dict) -> dict:
    bundle["digest"] = plan_bundle._digest(bundle)
    return bundle


def test_reproduce_plan_bundle_rejects_malformed_counts_and_containers() -> None:
    """Re-sealed bundles with wrong count types or container shapes used to
    crash ``int()``/``list()`` (exit 5 INTERNAL) or pass silently (28.9 -> 28)."""
    base = _case16_bundle()

    def mutated(mutator):
        doc = json.loads(json.dumps(base))
        mutator(doc)
        return doc

    cases = [
        (lambda d: d.__setitem__("station_count", "abc"),
         "station_count", "must be an integer"),
        (lambda d: d.__setitem__("station_count", True),
         "station_count", "must be an integer"),
        (lambda d: d["payload"]["simulation_timeline"].__setitem__("frame_count", "abc"),
         "payload.simulation_timeline.frame_count", "must be an integer"),
        (lambda d: d["payload"]["simulation_timeline"].__setitem__("frame_count", 2.9),
         "payload.simulation_timeline.frame_count", "must be an integer"),
        (lambda d: d["payload"]["simulation_timeline"].__setitem__("frames", 5),
         "payload.simulation_timeline.frames", "must be a list"),
        (lambda d: d["payload"]["simulation_timeline"].__setitem__("frames", "abc"),
         "payload.simulation_timeline.frames", "must be a list"),
        (lambda d: d["payload"]["simulation_timeline"]["frames"].__setitem__(0, "oops"),
         "payload.simulation_timeline.frames[0]", "must be an object"),
        (lambda d: d["payload"]["simulation_timeline"]["frames"].__setitem__(0, None),
         "payload.simulation_timeline.frames[0]", "must be an object"),
        (lambda d: d["payload"].__setitem__("simulation_timeline", []),
         "payload.simulation_timeline", "must be an object"),
        (lambda d: d["payload"].__setitem__("station_link_frames", 7),
         "payload.station_link_frames", "must be a list"),
        (lambda d: d["payload"].__setitem__("station_joint_angles", 7),
         "payload.station_joint_angles", "must be a list"),
        (lambda d: d["payload"]["station_link_frames"].__setitem__(0, None),
         "payload.station_link_frames[0]", "must be a list"),
        (lambda d: d["payload"]["trajectory_payload"].__setitem__("measurement_station_count", "abc"),
         "payload.trajectory_payload.measurement_station_count", "must be an integer"),
        (lambda d: d["payload"]["trajectory_payload"].__setitem__("measurement_station_count", 2.9),
         "payload.trajectory_payload.measurement_station_count", "must be an integer"),
    ]
    for mutate, field, fragment in cases:
        with pytest.raises(plan_bundle.PlanBundleError) as info:
            plan_bundle.reproduce_plan_bundle(mutated(mutate))
        assert info.value.code == "PLAN_BUNDLE_INVALID"
        assert info.value.field == field
        assert fragment in info.value.message


def test_load_plan_bundle_accepts_utf8_bom_and_replay_cli_rejects_tampered_frames(
    tmp_path: Path,
) -> None:
    base = _case16_bundle()
    text = plan_bundle.dumps(base)
    bom_path = tmp_path / "bom_bundle.json"
    bom_path.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    loaded = plan_bundle.load_plan_bundle(bom_path)
    _, summary = plan_bundle.reproduce_plan_bundle(loaded)
    assert summary["reproduced"] is True and summary["station_count"] == 2

    code, document = _run_cli("replay", "--input", str(bom_path))
    assert code == 0 and document["reproduced"] is True
    assert document["summary"]["frame_count"] == 3

    out_dir = tmp_path / "nested" / "deeper" / "replay_out"
    code, document = _run_cli(
        "replay", "--input", str(bom_path), "--out", str(out_dir)
    )
    assert code == 0 and (out_dir / "replay_summary.json").is_file()

    scalar = json.loads(json.dumps(base))
    scalar["payload"]["simulation_timeline"]["frames"][0] = "oops"
    _case16_reseal(scalar)
    scalar_path = tmp_path / "scalar_frame.json"
    scalar_path.write_text(plan_bundle.dumps(scalar), encoding="utf-8")
    video_path = tmp_path / "should_not_render.gif"
    code, document = _run_cli(
        "replay", "--input", str(scalar_path), "--video", str(video_path)
    )
    assert code == 2 and document["code"] == "CONFIG_INVALID"
    assert document["details"]["code"] == "PLAN_BUNDLE_INVALID"
    assert document["details"]["field"] == "payload.simulation_timeline.frames[0]"
    assert not video_path.exists()


def test_plan_video_render_tolerates_malformed_payload_sections(tmp_path: Path) -> None:
    """Video rendering must stay total on tampered payloads instead of exit 5."""
    from inspect_studio import plan_video
    from test_t61_plan_export_replay_video import _payload

    payload = _payload()
    payload["scene_dataset"] = "oops"
    payload["trajectory_payload"]["waypoints"] = 5
    payload["simulation_timeline"]["frames"][0]["link_frames"] = 5
    payload["simulation_timeline"]["frames"][0]["sensor_pose"] = {
        "position_mm": ["x", 0.0, 0.0]
    }
    output = tmp_path / "robust.gif"
    info = plan_video.render_plan_video(
        payload, output, width=320, height=240, fps=2.0, max_frames=2
    )
    assert info["format"] == "gif" and info["frame_count"] == 2
    assert output.is_file() and info["bytes"] > 0

    mesh = _payload()
    mesh["scene_dataset"]["workpiece"]["vertices"] = "oops"
    mesh["scene_dataset"]["workpiece"]["triangles"] = [["a", 0, 0], [0, 1, 2]]
    mesh["scene_dataset"]["obstacles"] = 5
    mesh["simulation_timeline"]["frames"][0]["cumulative_coverage"] = "oops"
    mesh["simulation_timeline"]["frames"][0]["time_s"] = "oops"
    output_mesh = tmp_path / "robust_mesh.gif"
    info_mesh = plan_video.render_plan_video(
        mesh, output_mesh, width=320, height=240, fps=2.0, max_frames=2
    )
    assert info_mesh["frame_count"] == 2 and output_mesh.is_file()

    fallback = _payload()
    fallback["simulation_timeline"] = None
    fallback["station_times_s"] = "oops"
    output_fallback = tmp_path / "fallback.gif"
    info_fallback = plan_video.render_plan_video(
        fallback, output_fallback, width=320, height=240, fps=2.0, max_frames=2
    )
    assert info_fallback["source_frame_count"] == 2
    assert info_fallback["frame_count"] == 2 and output_fallback.is_file()


# ---------------------------------------------------------------------------
# Iteration 17 -- servo_futaba_s3003 (.iges): RL policy weights / transitions
# ---------------------------------------------------------------------------


def _case17_policy(weights_path, **overrides):
    from inspect_studio import policies

    attrs = {
        "policy": "rl",
        "policy_weights": str(weights_path),
        "record_transitions": False,
    }
    attrs.update(overrides)
    return policies.make_policy(SimpleNamespace(**attrs))


def _case17_weights(tmp_path: Path, text, name: str = "weights.json") -> Path:
    path = tmp_path / name
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def test_make_policy_validates_rl_weight_fields_strictly(tmp_path: Path) -> None:
    """Unknown keys, NaN/Infinity, wrong types and seed overflow used to be
    ignored, silently wrapped (uint32) or mislabelled 'not valid JSON'."""
    from inspect_studio.config import ConfigError

    good = _case17_weights(
        tmp_path,
        '{"_note": "ok", "gain": 0, "travel": 0, "coverageDelta": 0.5, "stepCost": 0.2,'
        ' "bias": -0.1, "epsilon": 1, "gamma": 1e-6, "seed": 4294967295, "shaping": true}',
        "good.json",
    )
    weights = json.loads(_case17_policy(good).weights_json())
    assert weights["gain"] == 0.0 and weights["seed"] == 4294967295
    assert weights["shaping"] is True and weights["epsilon"] == 1.0

    for raw, key, suggestion in (
        ('{"gains": 1.0}', "gains", "gain"),
        ('{"recordTransitions": true}', "recordTransitions", "record_transitions"),
        ('{"coverage_delta": 0.5}', "coverage_delta", "coverageDelta"),
        ('{"step_cost": 0.1}', "step_cost", "stepCost"),
    ):
        path = _case17_weights(tmp_path, raw, f"unknown_{key}.json")
        with pytest.raises(ConfigError) as info:
            _case17_policy(path)
        assert info.value.field == "--policy-weights"
        assert "unknown key" in info.value.message
        assert f"did you mean {suggestion!r}" in info.value.message
        assert info.value.violations == [{"field": key, "message": "unknown key"}]

    for raw, key in (
        ('{"gain": NaN}', "gain"),
        ('{"gamma": Infinity}', "gamma"),
        ('{"bias": -Infinity}', "bias"),
        ('{"travel": NaN}', "travel"),
        ('{"gain": ' + "1" + "0" * 400 + '}', "gain"),
    ):
        path = _case17_weights(tmp_path, raw, f"nonfinite_{key}.json")
        with pytest.raises(ConfigError) as info:
            _case17_policy(path)
        assert info.value.field == "--policy-weights"
        assert info.value.violations[0]["field"] == key
        assert "finite" in info.value.violations[0]["message"]

    value_cases = (
        ('{"gain": "1.5"}', "gain", "must be a number"),
        ('{"gain": true}', "gain", "must be a number"),
        ('{"gain": null}', "gain", "must be a number"),
        ('{"travel": -0.5}', "travel", "must be >= 0"),
        ('{"epsilon": 1.5}', "epsilon", "within [0, 1]"),
        ('{"epsilon": -0.1}', "epsilon", "within [0, 1]"),
        ('{"gamma": 0}', "gamma", "must be > 0"),
        ('{"gamma": -0.3}', "gamma", "must be > 0"),
        ('{"seed": -1}', "seed", "[0, 4294967295]"),
        ('{"seed": 4294967297}', "seed", "[0, 4294967295]"),
        ('{"seed": 1.5}', "seed", "must be an integer"),
        ('{"seed": 42.0}', "seed", "must be an integer"),
        ('{"seed": "42"}', "seed", "must be an integer"),
        ('{"seed": true}', "seed", "must be an integer"),
        ('{"record_transitions": "yes"}', "record_transitions", "true or false"),
        ('{"shaping": 0}', "shaping", "true or false"),
    )
    for index, (raw, key, fragment) in enumerate(value_cases):
        path = _case17_weights(tmp_path, raw, f"value_{index}_{key}.json")
        with pytest.raises(ConfigError) as info:
            _case17_policy(path)
        assert info.value.field == "--policy-weights"
        assert [item["field"] for item in info.value.violations] == [key]
        assert fragment in info.value.violations[0]["message"]

    multi = _case17_weights(
        tmp_path,
        '{"gain": "x", "travel": -1, "seed": -5, "record_transitions": 1, "epsilon": 2}',
        "multi.json",
    )
    with pytest.raises(ConfigError) as info:
        _case17_policy(multi)
    assert [item["field"] for item in info.value.violations] == [
        "epsilon", "gain", "record_transitions", "seed", "travel",
    ]
    assert "5 invalid value(s)" in info.value.message

    duplicate = _case17_weights(tmp_path, '{"gain": 1.0, "gain": 2.0}', "dup.json")
    with pytest.raises(ConfigError) as info:
        _case17_policy(duplicate)
    assert info.value.field == "--policy-weights"
    assert "duplicate key 'gain'" in info.value.message

    binary = _case17_weights(tmp_path, b"\xff\xfe\x00\x01\x80gain", "binary.json")
    with pytest.raises(ConfigError) as info:
        _case17_policy(binary)
    assert info.value.field == "--policy-weights"
    assert "not UTF-8" in info.value.message

    # A malformed record_transitions is still reported when the CLI flag is
    # set; the flag only overrides a valid value.
    bad_flag = _case17_weights(tmp_path, '{"record_transitions": "yes"}', "bad_flag.json")
    with pytest.raises(ConfigError) as info:
        _case17_policy(bad_flag, record_transitions=True)
    assert info.value.violations[0]["field"] == "record_transitions"
    good_flag = _case17_weights(tmp_path, '{"record_transitions": false}', "good_flag.json")
    forced = json.loads(_case17_policy(good_flag, record_transitions=True).weights_json())
    assert forced["record_transitions"] is True


def test_make_policy_rule_rejects_rl_only_options(tmp_path: Path) -> None:
    """--policy-weights/--record-transitions were silently ignored on rule."""
    from inspect_studio import policies
    from inspect_studio.config import ConfigError

    weights = _case17_weights(tmp_path, '{"gain": 1.0}', "rule_weights.json")
    with pytest.raises(ConfigError) as info:
        policies.make_policy(
            SimpleNamespace(policy="rule", policy_weights=str(weights), record_transitions=False)
        )
    assert info.value.field == "--policy-weights"
    assert "requires --policy rl" in info.value.message

    with pytest.raises(ConfigError) as info:
        policies.make_policy(
            SimpleNamespace(policy="rule", policy_weights=None, record_transitions=True)
        )
    assert info.value.field == "--record-transitions"
    assert "requires --policy rl" in info.value.message

    with pytest.raises(ConfigError) as info:
        policies.make_policy(
            SimpleNamespace(policy="rule", policy_weights=str(weights), record_transitions=True)
        )
    assert {item["field"] for item in info.value.violations} == {
        "--policy-weights", "--record-transitions",
    }

    with pytest.raises(ConfigError) as info:
        policies.make_policy(SimpleNamespace(policy="meta"))
    assert info.value.field == "--policy"

    assert policies.make_policy(SimpleNamespace(policy="rule")).__class__.__name__ == "RuleBasedPolicy"


def test_cli_rl_weight_errors_and_weights_driven_transition_export(tmp_path: Path) -> None:
    """CLI envelope for bad weights and export of weights-file-recorded
    transitions without the --record-transitions flag."""
    bad = _case17_weights(tmp_path, '{"gains": 1.0}', "cli_bad_weights.json")
    out = tmp_path / "bad_out"
    code, document = _run_cli(
        "run", "--headless", "--policy", "rl", "--policy-weights", str(bad),
        "--out", str(out),
    )
    assert code == 2 and document["code"] == "CONFIG_INVALID"
    assert document["details"]["field"] == "--policy-weights"
    assert "did you mean 'gain'" in document["message"]
    assert not out.exists()

    nan = _case17_weights(tmp_path, '{"gain": NaN}', "cli_nan_weights.json")
    code, document = _run_cli(
        "run", "--headless", "--policy", "rl", "--policy-weights", str(nan)
    )
    assert code == 2 and document["details"]["field"] == "--policy-weights"
    assert document["details"]["violations"][0]["field"] == "gain"
    assert "finite" in document["details"]["violations"][0]["message"]

    code, document = _run_cli("run", "--headless", "--policy", "rule", "--record-transitions")
    assert code == 2 and document["code"] == "CONFIG_INVALID"
    assert document["details"]["field"] == "--record-transitions"

    recorded = _case17_weights(
        tmp_path,
        '{"gain": 1.0, "travel": 0.01, "record_transitions": true}',
        "cli_recorded.json",
    )
    rec_out = tmp_path / "recorded_out"
    code, document = _run_cli(
        "run", "--headless", "--policy", "rl", "--policy-weights", str(recorded),
        "--sensors", str(ROOT / "configs" / "sensors.json"), "--target-coverage", "0.85",
        "--out", str(rec_out),
    )
    assert code == 0 and document.get("plan_version"), document.get("message")
    exported = rec_out / "transitions.json"
    assert exported.is_file()
    records = json.loads(exported.read_text(encoding="utf-8"))
    assert records and set(records[0]) == {"state", "action", "reward", "next_state"}
    assert len(records) == document["trajectory"]["measurement_station_count"]


# ---------------------------------------------------------------------------
# Iteration 18 -- gantry_plate (gantry_plate.step): target_spec tolerance and
# boundary hardening (huge integers, duplicate keys, seed, id, cell.seed)
# ---------------------------------------------------------------------------


def _case18_spec(**overrides):
    points = [list(p) for p in _GANTRY_POINTS[:16]]
    target = {
        "id": "roi-A",
        "source_kind": "point_cloud_region",
        "points_mm": points,
        "normals": [[0.0, 0.0, 1.0] for _ in points],
        "tolerance": {
            "position_tol_mm": 0.5,
            "angular_tol_rad": 0.35,
            "coverage_threshold": 0.6,
        },
    }
    target.update(overrides.pop("target", {}))
    document = {"schema_version": "1.0", "targets": [target]}
    document.update(overrides)
    return document


def _case18_write(tmp_path: Path, name: str, document) -> Path:
    path = tmp_path / name
    if isinstance(document, bytes):
        path.write_bytes(document)
    elif isinstance(document, str):
        path.write_text(document, encoding="utf-8")
    else:
        path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_target_spec_rejects_huge_integers_duplicate_keys_and_non_string_ids(
    tmp_path: Path,
) -> None:
    """10**400 tolerance/point/normal/radius values used to escape as
    OverflowError (INTERNAL, exit 5) instead of CONFIG_INVALID; duplicate JSON
    keys silently kept the last value; 123 / ['a'] / true / {'a': 1} ids were
    str()-coerced and accepted."""
    from inspect_studio import target_spec
    from inspect_studio.config import ConfigError

    huge = 10 ** 400
    number_cases = (
        ({"position_tol_mm": huge, "angular_tol_rad": 0.35, "coverage_threshold": 0.6},
         "target_spec.targets[0].tolerance.position_tol_mm"),
        ({"position_tol_mm": 0.5, "angular_tol_rad": huge, "coverage_threshold": 0.6},
         "target_spec.targets[0].tolerance.angular_tol_rad"),
        ({"position_tol_mm": 0.5, "angular_tol_rad": 0.35, "coverage_threshold": huge},
         "target_spec.targets[0].tolerance.coverage_threshold"),
        ({"position_tol_mm": -huge, "angular_tol_rad": 0.35, "coverage_threshold": 0.6},
         "target_spec.targets[0].tolerance.position_tol_mm"),
    )
    for tolerance, field in number_cases:
        with pytest.raises(ConfigError) as info:
            target_spec.build_targets_from_spec(
                _case18_spec(target={"tolerance": tolerance}), 42
            )
        assert info.value.field == field
        assert "must be finite" in info.value.message
        assert info.value.violations == [
            {"field": field, "message": "value must fit in a double"}
        ]

    huge_points = [list(p) for p in _GANTRY_POINTS[:16]]
    huge_points[0][0] = huge
    huge_normals = [[0.0, 0.0, 1.0] for _ in range(16)]
    huge_normals[0][2] = huge
    vector_cases = (
        ({"points_mm": huge_points}, "target_spec.targets[0].points_mm[0]"),
        ({"normals": huge_normals}, "target_spec.targets[0].normals[0]"),
        ({"sensor_hint": [huge, 0.0, 0.0]}, "target_spec.targets[0].sensor_hint"),
    )
    for override, field in vector_cases:
        with pytest.raises(ConfigError) as info:
            target_spec.build_targets_from_spec(_case18_spec(target=override), 42)
        assert info.value.field == field
        assert "outside the double range" in info.value.message
        assert info.value.violations == [
            {"field": field, "message": "component must fit in a double"}
        ]

    parametric = {
        "id": "hole-C", "source_kind": "parametric_feature", "shape": "CYLINDER",
        "origin_mm": [320.0, -130.0, 36.0], "axis": [0.0, 0.0, 1.0],
        "u_direction": [1.0, 0.0, 0.0], "radius_mm": huge, "length_mm": 20.0,
    }
    with pytest.raises(ConfigError) as info:
        target_spec.build_targets_from_spec(
            {"schema_version": "1.0", "targets": [parametric]}, 42
        )
    assert info.value.field == "target_spec.targets[0].radius_mm"
    assert "must be finite" in info.value.message

    patch = {
        "id": "face-P", "source_kind": "parametric_feature", "shape": "PATCH",
        "origin_mm": [320.0, -130.0, 36.0], "extent_u_mm": huge, "extent_v_mm": 10.0,
    }
    with pytest.raises(ConfigError) as info:
        target_spec.build_targets_from_spec(
            {"schema_version": "1.0", "targets": [patch]}, 42
        )
    assert info.value.field == "target_spec.targets[0].extent_u_mm"

    cad = {
        "id": "face-A", "source_kind": "cad_face", "kind": "CAD_FACE",
        "support_points_mm": [
            [huge, 0.0, 0.0], [10.0, 0.0, 0.0],
            [10.0, 10.0, 39.02], [0.0, 10.0, 39.02],
        ],
        "normal_hint": [0.0, 0.0, 1.0],
    }
    with pytest.raises(ConfigError) as info:
        target_spec.build_targets_from_spec(
            {"schema_version": "1.0", "targets": [cad]}, 42
        )
    assert info.value.field == "target_spec.targets[0].support_points_mm[0]"
    assert "outside the double range" in info.value.message

    # Duplicate JSON keys anywhere used to be resolved by "last one wins".
    base_text = json.dumps(_case18_spec(), indent=2)
    dup_tol = base_text.replace(
        '"position_tol_mm": 0.5,',
        '"position_tol_mm": 0.5,\n      "position_tol_mm": 5.0,', 1,
    )
    assert dup_tol.count('"position_tol_mm"') == 2
    dup_tol_obj = base_text.replace(
        '"tolerance": {',
        '"tolerance": {"position_tol_mm": 0.05, "angular_tol_rad": 0.35,'
        ' "coverage_threshold": 0.6},\n    "tolerance": {', 1,
    )
    for index, (text, key) in enumerate(
        ((dup_tol, "position_tol_mm"), (dup_tol_obj, "tolerance"))
    ):
        path = _case18_write(tmp_path, f"dup_{index}.json", text)
        with pytest.raises(ConfigError) as info:
            target_spec.load_target_spec(path)
        assert info.value.field == "target_spec.json"
        assert f"duplicate key {key!r}" in info.value.message
        assert info.value.violations == [{"field": key, "message": "duplicate key"}]
    top_dup = (
        '{"schema_version": "1.0", "seed": 42, "seed": 7, "targets": '
        + json.dumps(_case18_spec()["targets"]) + "}"
    )
    with pytest.raises(ConfigError) as info:
        target_spec.load_target_spec(_case18_write(tmp_path, "dup_seed.json", top_dup))
    assert info.value.violations == [{"field": "seed", "message": "duplicate key"}]

    for bad_id in (123, ["a"], True, {"a": 1}, None, "", "   "):
        with pytest.raises(ConfigError) as info:
            target_spec.build_targets_from_spec(
                _case18_spec(target={"id": bad_id}), 42
            )
        assert info.value.field == "target_spec.targets[0].id"
        assert "must be a non-empty string" in info.value.message
        assert info.value.violations[0]["message"] == "non-empty string required"

    with pytest.raises(ConfigError) as info:
        target_spec.load_target_spec(tmp_path)
    assert info.value.field == "target_spec.path"
    assert info.value.violations == [
        {"field": "target_spec.path", "message": "not a regular file"}
    ]


def test_target_spec_seed_is_validated_and_overrides_the_normalizer_seed() -> None:
    """``seed`` was a known top-level key nobody read: junk values exited 0
    and a valid seed 7 silently stayed on cell.seed. It now validates as an
    unsigned 64-bit integer and seeds TargetNormalizer (positions unchanged,
    stable point ids re-salted)."""
    from inspect_studio import target_spec
    from inspect_studio.config import ConfigError

    for bad in ("abc", "42", -5, 42.0, True, None, 2 ** 64):
        with pytest.raises(ConfigError) as info:
            target_spec.build_targets_from_spec(_case18_spec(seed=bad), 42)
        assert info.value.field == "target_spec.seed"
        assert info.value.violations[0]["field"] == "target_spec.seed"
        assert "18446744073709551615" in info.value.message

    _, base = target_spec.build_targets_from_spec(_case18_spec(), 42)
    _, fallback7 = target_spec.build_targets_from_spec(_case18_spec(), 7)
    _, seeded7 = target_spec.build_targets_from_spec(_case18_spec(seed=7), 42)
    assert seeded7[0]["point_ids"] == fallback7[0]["point_ids"]
    assert seeded7[0]["point_ids"] != base[0]["point_ids"]
    assert seeded7[0]["positions"] == base[0]["positions"]
    assert seeded7[0]["normals"] == base[0]["normals"]

    for spec_seed in (2 ** 32, 2 ** 64 - 1):
        _, seeded = target_spec.build_targets_from_spec(
            _case18_spec(seed=spec_seed), 42
        )
        assert seeded[0]["point_ids"] != base[0]["point_ids"]
        assert seeded[0]["positions"] == base[0]["positions"]


def test_config_cell_seed_is_bounded_to_int32() -> None:
    """cell.seed reaches PlanInputFingerprint::seed (signed 32-bit int) and
    PlannerSettings::seed (uint32); 2**31 passed validation and died inside a
    pybind11 setter (INTERNAL exit 5)."""
    from inspect_studio import config as config_module
    from inspect_studio.config import ConfigError

    for bad in (
        "cell.seed=2147483648",
        "cell.seed=4294967295",
        "cell.seed=4294967296",
        "cell.seed=18446744073709551615",
        "cell.seed=18446744073709551616",
        "cell.seed=-1",
        "cell.seed=1.5",
        "cell.seed=true",
    ):
        with pytest.raises(ConfigError) as info:
            config_module.load_config(overrides=[bad])
        assert info.value.field == "cell.seed"
        assert "[0, 2147483647]" in info.value.message
        assert info.value.violations[0]["field"] == "cell.seed"

    config = config_module.load_config(overrides=["cell.seed=2147483647"])
    assert config.seed() == 2147483647

    code, document = _run_cli("validate", "--set", "cell.seed=2147483647")
    assert code == 0

    code, document = _run_cli("validate", "--set", "cell.seed=2147483648")
    assert code == 2 and document["code"] == "CONFIG_INVALID"
    assert document["details"]["field"] == "cell.seed"
    assert document["details"]["violations"] == [
        {
            "field": "cell.seed",
            "message": "must be an integer in [0, 2147483647], got 2147483648",
        }
    ]
    assert "must be an integer in [0, 2147483647], got 2147483648" in document["message"]

    code, document = _run_cli("validate", "--set", "cell.seed=18446744073709551616")
    assert code == 2 and document["details"]["field"] == "cell.seed"


def test_cli_gantry_plate_spec_boundary_errors_and_seed_plan_version(tmp_path: Path) -> None:
    """CLI envelope for huge integers / duplicate keys / non-string ids / bad
    spec seed (all CONFIG_INVALID, exit 2) and the spec seed taking effect on
    plan_version while positions stay identical."""
    huge = 10 ** 400
    huge_spec = _case18_spec(
        target={"tolerance": {
            "position_tol_mm": huge, "angular_tol_rad": 0.35,
            "coverage_threshold": 0.6,
        }}
    )
    huge_path = _case18_write(tmp_path, "huge_tol.json", huge_spec)
    base_text = json.dumps(_case18_spec(), indent=2)
    dup_path = _case18_write(
        tmp_path, "dup_key.json",
        base_text.replace(
            '"position_tol_mm": 0.5,',
            '"position_tol_mm": 0.5,\n      "position_tol_mm": 5.0,', 1,
        ),
    )
    id_path = _case18_write(tmp_path, "id_number.json", _case18_spec(target={"id": 123}))
    seed_path = _case18_write(tmp_path, "seed_str.json", _case18_spec(seed="abc"))

    def run_spec(spec: Path, *extra: str):
        return _run_cli(
            "run", "--part", str(DATA / "gantry_plate.step"),
            "--part-offset", "320,-130,36", "--target-spec", str(spec),
            "--fidelity", "low", "--headless", *extra,
        )

    code, document = run_spec(huge_path)
    assert code == 2 and document["code"] == "CONFIG_INVALID"
    field = "target_spec.targets[0].tolerance.position_tol_mm"
    assert document["details"]["field"] == field
    assert "must be finite" in document["message"]
    assert document["details"]["violations"] == [
        {"field": field, "message": "value must fit in a double"}
    ]

    code, document = run_spec(dup_path)
    assert code == 2 and document["details"]["field"] == "target_spec.json"
    assert document["details"]["violations"] == [
        {"field": "position_tol_mm", "message": "duplicate key"}
    ]
    assert "duplicate key 'position_tol_mm'" in document["message"]

    code, document = run_spec(id_path)
    assert code == 2 and document["details"]["field"] == "target_spec.targets[0].id"
    assert "must be a non-empty string" in document["message"]

    code, document = run_spec(seed_path)
    assert code == 2 and document["details"]["field"] == "target_spec.seed"

    # A valid spec seed (7) differs from the default cell.seed (42) only in
    # the stable point-id salt and therefore in plan_version.
    out42, out7 = tmp_path / "out42", tmp_path / "out7"
    code, doc42 = run_spec(
        _case18_write(tmp_path, "seed_42.json", _case18_spec(seed=42)),
        "--target-coverage", "0.6", "--out", str(out42),
    )
    assert code == 0 and doc42.get("plan_version"), doc42.get("message")
    code, doc7 = run_spec(
        _case18_write(tmp_path, "seed_7.json", _case18_spec(seed=7)),
        "--target-coverage", "0.6", "--out", str(out7),
    )
    assert code == 0 and doc7.get("plan_version"), doc7.get("message")
    assert doc7["plan_version"] != doc42["plan_version"]
    assert doc7["coverage"]["global_coverage"] == doc42["coverage"]["global_coverage"]
    bundle42 = json.loads((out42 / "plan_bundle.json").read_text(encoding="utf-8"))
    bundle7 = json.loads((out7 / "plan_bundle.json").read_text(encoding="utf-8"))
    target42 = bundle42["payload"]["scene_dataset"]["targets"][0]
    target7 = bundle7["payload"]["scene_dataset"]["targets"][0]
    assert target7["id"] == target42["id"] == "roi-A"
    assert target7["point_ids"] != target42["point_ids"]
    assert len(target7["point_ids"]) == len(target42["point_ids"]) == 16
    assert target7["positions"] == target42["positions"]
    assert target7["normals"] == target42["normals"]


# ---------------------------------------------------------------------------
# Iteration 19 -- fanuc_crx10ia_base_link_mm + workpiece-side axis chain
# ---------------------------------------------------------------------------
_FANUC_BASE_POINTS = [
    [322.3765, -144.4881, 121.0],
    [347.4803, -102.7851, 121.0],
    [262.5512, -143.4035, 121.0],
    [259.455, -144.618, 121.0],
    [335.1383, -108.0992, 121.0],
    [369.2791, -151.5203, 121.0],
    [376.7207, -111.5784, 121.0],
    [286.0664, -148.6972, 121.0],
    [323.9448, -177.4682, 121.0],
    [323.1101, -59.8954, 121.0],
    [275.5658, -155.0609, 121.0],
    [243.0329, -125.8442, 119.6859],
    [242.8341, -144.2686, 119.1974],
    [261.3772, -77.0566, 118.6063],
    [242.6333, -150.8358, 118.547],
    [229.13, -118.6796, 111.6077],
]

_ITER19_AXIS_SETTING = (
    'robot.external_axes=[{"id":"table_rotary","kind":"rotational",'
    '"limit_min":0.0,"limit_max":6.283185307179586,"enabled":true,'
    '"carried_object":true,"mount_pose":{"position_mm":[0,0,0],'
    '"orientation_wxyz":[1,0,0,0]},"grid_step":3.141592653589793,'
    '"grid_max":4}]'
)


def _iter19_spec() -> dict:
    return {
        "schema_version": "1.0",
        "seed": 42,
        "targets": [
            {
                "id": "fanuc_base_upward_faces",
                "source_kind": "point_cloud_region",
                "points_mm": _FANUC_BASE_POINTS,
                "normals": [[0.0, 0.0, 1.0]] * len(_FANUC_BASE_POINTS),
                "tolerance": {
                    "position_tol_mm": 0.5,
                    "angular_tol_rad": 0.35,
                    "coverage_threshold": 0.6,
                },
            }
        ],
    }


def _iter19_env() -> dict:
    env = dict(os.environ)
    paths = [str(ROOT), str(ROOT / "python")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def test_cli_fanuc_base_link_workpiece_axis_native_measurability(
    tmp_path: Path,
) -> None:
    """Iteration 19: workpiece-side axis rotates targets, not the arm chain.

    The native measurability chain must evaluate each axis slice against the
    rotated targets/scene, skip the theta=pi orientation that has no measurable
    sample without poisoning the merged validity, and the C++ simulation frames
    must apply the same workpiece transform so the ``simulation_failed /
    COVERAGE_SHORTFALL / 0.0`` contradiction cannot come back.
    """
    spec = tmp_path / "fanuc_spec.json"
    spec.write_text(json.dumps(_iter19_spec()), encoding="utf-8")
    env = _iter19_env()
    env["INSPECT_STUDIO_EXPORT_DIR"] = str(tmp_path / "exports")
    out = tmp_path / "out"
    completed = subprocess.run(
        [
            sys.executable, "-m", "inspect_studio.cli", "run",
            "--part", str(DATA / "fanuc_crx10ia_base_link_mm.stl"),
            "--part-offset", "320,-130,36",
            "--target-spec", str(spec),
            "--target-coverage", "0.6",
            "--fidelity", "low", "--headless",
            "--set", _ITER19_AXIS_SETTING,
            "--out", str(out),
        ],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
        encoding="utf-8", timeout=240,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["status"] == "blocked"
    assert report["plan_version"] == "plan-94dbb8c10d27"
    trajectory = report["trajectory"]
    assert trajectory["valid"] is True
    assert trajectory["measurement_station_count"] == 4
    assert trajectory["total_travel_mm"] == pytest.approx(114.48488281261416)
    warnings = trajectory["warnings"]
    assert any(item.startswith("collision_proof_partial") for item in warnings)
    assert any(
        item.startswith("axis_slice_skipped") and "3.141592653589793" in item
        for item in warnings
    )
    assert not any(item.startswith("no_station_selected") for item in warnings)
    coverage = report["coverage"]
    assert coverage["authority"] == "native_measurability"
    assert coverage["global_coverage"] == pytest.approx(1.0)
    assert coverage["per_target_coverage"] == [pytest.approx(1.0)]
    assert coverage["classification"]["class_counts"] == {"best_measurable": 16}
    assert coverage["classification"]["reason_counts"] == {"ok": 16}
    assert coverage["selected_pose_indices"] == [17, 22]
    assert coverage["per_pose_gain"] == pytest.approx([2.0, 14.0])
    assert coverage["dispatch"] == {"measurability_sample": 1344}
    assert report["measurability"]["heatmap_digest"] == (
        "sha256:ad5dec6de5c07617f603229e3abd0db2bd2c86810ceedf251e9337d79ad8718a"
    )
    assert report["measurability"]["target_spec_digest"] == (
        "sha256:560b54f748e2a85954a623e773974ff4cf9c27ddfb29262c5491507c94acc8cc"
    )
    assert report["measurability"]["sampling_digest"] == (
        "sha256:88d4ed6a07ea9169bb9b717d399e635f54182b711924b90318f9f09b4261c14e"
    )
    simulation = report["simulation"]
    assert simulation["status"] == "passed_approximate"
    assert simulation["code"] == "ok"
    assert simulation["coverage"] == pytest.approx(1.0)
    assert simulation["frame_count"] == 240
    frames = simulation["timeline"]["frames"]
    assert frames[-1]["evidence"]["measurability"]["status"] == "evaluated"
    assert frames[-1]["cumulative_coverage"] == pytest.approx(1.0)
    assert frames[0]["cumulative_coverage"] < frames[-1]["cumulative_coverage"]
    sampled_axis = {round(float(frame["external_axis_values"][0]), 6) for frame in frames}
    assert 0.0 in sampled_axis and round(2 * 3.141592653589793, 6) in sampled_axis
    loaded = json.loads((out / "trajectory.json").read_text(encoding="utf-8"))
    axis_values = [waypoint["external_axis_values"] for waypoint in loaded["waypoints"]]
    assert axis_values == [[0.0], [0.0], [6.283185307179586], [6.283185307179586]]
    assert report["export_gate"]["allowed"] is False
    assert report["export_gate"]["blocking_reasons"] == [
        "simulation_passed_approximate",
        "collision_proof_approximate",
        "collision_scope_incomplete",
        "scanner_capability_unverified",
        "calibration_unverified",
        "backend_parity_not_proven",
    ]


def test_fanuc_axis_legacy_sensors_and_require_exportable_envelope(
    tmp_path: Path,
) -> None:
    """Iteration 19: --sensors keeps legacy evaluation; gate still refuses export."""
    spec = tmp_path / "fanuc_spec.json"
    spec.write_text(json.dumps(_iter19_spec()), encoding="utf-8")
    env = _iter19_env()
    env["INSPECT_STUDIO_EXPORT_DIR"] = str(tmp_path / "exports")

    def run(name: str, *extra: str):
        completed = subprocess.run(
            [
                sys.executable, "-m", "inspect_studio.cli", "run",
                "--part", str(DATA / "fanuc_crx10ia_base_link_mm.stl"),
                "--part-offset", "320,-130,36",
                "--target-spec", str(spec),
                "--target-coverage", "0.6",
                "--fidelity", "low", "--headless",
                "--set", _ITER19_AXIS_SETTING,
                *extra,
                "--out", str(tmp_path / name),
            ],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
            encoding="utf-8", timeout=240,
        )
        return completed.returncode, json.loads(completed.stdout)

    code, compat = run("compat", "--sensors", str(ROOT / "configs" / "sensors.json"))
    assert code == 0, compat
    assert compat["status"] == "blocked"
    capability = compat["scanner_capability"]
    assert capability["source"] == "legacy_sensors"
    assert capability["compatibility_mode"] is True
    assert compat["trajectory"]["valid"] is True
    assert compat["trajectory"]["measurement_station_count"] == 2
    assert compat["coverage"]["global_coverage"] == pytest.approx(1.0)
    assert compat["coverage"]["classification"]["available"] is False
    assert any(
        item.startswith("axis_slice_skipped")
        for item in compat["trajectory"]["warnings"]
    )

    code, blocked = run("required", "--require-exportable")
    assert code == 3 and blocked["code"] == "EXPORT_BLOCKED"
    details = blocked["details"]
    assert details["plan_version"] == "plan-94dbb8c10d27"
    assert details["gate_code"] == "SIMULATION_FAILED"
    assert details["blocking_reasons"] == [
        "simulation_passed_approximate",
        "collision_proof_approximate",
        "collision_scope_incomplete",
        "scanner_capability_unverified",
        "calibration_unverified",
        "backend_parity_not_proven",
    ]


def test_native_greedy_stations_prefers_best_quality_and_skips_zero_gain() -> None:
    """Only poses adding newly measurable samples enter the certificate."""
    classes = cli.core.MeasurabilityClass

    def verdict(kind):
        return SimpleNamespace(
            measurable=kind != classes.UNMEASURABLE, classification=kind
        )

    verdicts = [
        [verdict(classes.DEGRADED_MEASURABLE),
         verdict(classes.BEST_MEASURABLE),
         verdict(classes.UNMEASURABLE)],
        [verdict(classes.UNMEASURABLE),
         verdict(classes.UNMEASURABLE),
         verdict(classes.BEST_MEASURABLE)],
    ]
    result = SimpleNamespace(all_pose_verdicts=verdicts)
    selected, gains = cli._native_greedy_stations(result, 3)
    # pose0 covers sample0 only as degraded; pose1/2 tie on gain=1 with a best
    # verdict, so the deterministic tie-break picks pose1 then pose2.  pose0 is
    # never appended as a zero-gain certificate station.
    assert selected == [1, 2]
    assert gains == [1.0, 1.0]
    assert cli._native_greedy_stations(result, 3) == (selected, gains)

    empty = SimpleNamespace(
        all_pose_verdicts=[
            [verdict(classes.UNMEASURABLE)] * 3,
            [verdict(classes.UNMEASURABLE)] * 3,
        ]
    )
    assert cli._native_greedy_stations(empty, 3) == ([], [])


def test_axis_flag_and_single_station_native_collision_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    axis = SimpleNamespace(carried_object=True, limit_min=-1.0, limit_max=1.0)
    scene = SimpleNamespace(axes=[axis])

    def waypoint(values):
        return SimpleNamespace(external_axis_values=values)

    assert cli._axis_flag_for_waypoint(scene, waypoint([])) == 1
    assert cli._axis_flag_for_waypoint(scene, waypoint([0.5])) == 1
    assert cli._axis_flag_for_waypoint(scene, waypoint([-1.0])) == 1
    assert cli._axis_flag_for_waypoint(scene, waypoint([1.0001])) == 0
    assert cli._axis_flag_for_waypoint(scene, waypoint([float("nan")])) == 0
    assert cli._axis_flag_for_waypoint(scene, waypoint(["bad"])) == 0
    assert cli._axis_flag_for_waypoint(scene, waypoint([0.0, 0.0])) == -1

    captured: dict = {}

    def fake_for_poses(scenario, capability, poses, pose_ids, joints, **kwargs):
        captured.update(kwargs)
        return None

    monkeypatch.setattr(cli, "_native_measurability_for_poses", fake_for_poses)
    scenario = SimpleNamespace(scene=scene, chain=None)
    single = SimpleNamespace(
        waypoints=[
            SimpleNamespace(
                is_measurement=True, q=[0.0] * 6,
                sensor_pose=object(), external_axis_values=[0.5],
            )
        ],
        segments=[],
    )
    assert cli._native_measurability(scenario, single, object(), backend="cpu") is None
    assert captured["collision_flags"] == [1]
    assert captured["axis_flags"] == [1]

    def fake_segment(collision_free: bool):
        return SimpleNamespace(
            start_waypoint=0, end_waypoint=1, collision_free=collision_free
        )

    double = SimpleNamespace(
        waypoints=[
            SimpleNamespace(
                is_measurement=True, q=[0.0] * 6,
                sensor_pose=object(), external_axis_values=[0.5],
            ),
            SimpleNamespace(
                is_measurement=True, q=[0.0] * 6,
                sensor_pose=object(), external_axis_values=[2.0],
            ),
        ],
        segments=[fake_segment(True)],
    )
    cli._native_measurability(scenario, double, object(), backend="cpu")
    assert captured["collision_flags"] == [1, 1]
    assert captured["axis_flags"] == [1, 0]
    double.segments = [fake_segment(False)]
    cli._native_measurability(scenario, double, object(), backend="cpu")
    assert captured["collision_flags"] == [0, 0]


def _axis_slice_payload(
    *, covered, quality, selected_pose_indices, selected_poses, gains, dispatch
):
    return {
        "per_point_covered": covered,
        "per_point_best_quality": quality,
        "per_point_best_sigma_mm": [0.0] * len(covered),
        "per_point_worst_failure": [0] * len(covered),
        "selected_pose_indices": selected_pose_indices,
        "selected_poses": selected_poses,
        "per_pose_gain": gains,
        "sweep_phases_used": [],
        "dispatch": dispatch,
        "imagingDiagnostic": "geometric_proxy",
        "footprintBasis": "kNominalPlane",
        "standoffDeviationMm": 0.0,
        "backend": "cpu-ref-v1",
        "diagnostic": "ok",
        "global_coverage": sum(1 for item in covered if item) / len(covered),
    }


def test_merge_coverage_maps_slice_local_selection_and_skips_empty_slice() -> None:
    """Slice-local selected indices map through visible_indices; empty slices skip."""
    from inspect_studio.object_axis_merge import merge_coverage, merge_trajectories

    target = cli.core.DetectionTarget()
    target.samples.positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    target.samples.normals = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    target.samples.weights = [1.0, 1.0]
    target.samples.ids = ["p0", "p1"]
    pose = [cli.core.Pose() for _ in range(2)]
    first = {
        "visible_indices": [3, 7, 9],
        "coverage": _axis_slice_payload(
            covered=[1, 0], quality=[0.8, 0.0],
            selected_pose_indices=[0, 2], selected_poses=pose,
            gains=[1.0, 2.0], dispatch={"coverage_sample": 4},
        ),
    }
    second = {
        "visible_indices": [3, 7, 9],
        "coverage": _axis_slice_payload(
            covered=[0, 1], quality=[0.0, 0.6],
            selected_pose_indices=[1], selected_poses=pose[:1],
            gains=[0.8], dispatch={"coverage_sample": 3},
        ),
    }
    merged = merge_coverage([first, second], [target])
    assert merged.selected_pose_indices == [3, 7, 9]
    assert merged.per_pose_gain == [1.0, 0.8, 2.0]
    assert list(merged.per_point_covered) == [1, 1]
    assert json.loads(merged.dispatch_log_json) == {"coverage_sample": 7}

    active = cli.core.Trajectory()
    waypoint = cli.core.Waypoint()
    waypoint.q = [0.0] * 6
    waypoint.is_measurement = True
    waypoint.coverage_gain = 1.0
    active.waypoints = [waypoint]
    active.valid = True
    active.measurement_station_count = 1
    active.collision_proof_status = "approximate"
    active.warnings = []

    empty = cli.core.Trajectory()
    empty.valid = False
    empty.measurement_station_count = 0
    empty.collision_proof_status = "complete"
    empty.warnings = [
        "no_station_selected: the policy selected no measurement station",
        "coverage_shortfall: global_coverage=0.000000 target=0.600000",
    ]
    empty_coverage = cli.core.CoverageReport()
    empty_coverage.per_point_covered = [0, 0]
    empty_coverage.global_coverage = 0.0
    coverage = cli.core.CoverageReport()
    coverage.per_point_covered = [1, 1]
    coverage.global_coverage = 1.0
    merged_trajectory = merge_trajectories(
        [
            {"theta": [0.0], "trajectory": active, "coverage": merged},
            {
                "theta": [3.141592653589793],
                "trajectory": empty,
                "coverage": empty_coverage,
            },
        ],
        coverage,
    )
    assert merged_trajectory.valid is True
    assert merged_trajectory.measurement_station_count == 1
    assert merged_trajectory.collision_proof_status == "approximate"
    assert not any(
        item.startswith("no_station_selected")
        for item in merged_trajectory.warnings
    )
    skipped = [
        item
        for item in merged_trajectory.warnings
        if item.startswith("axis_slice_skipped")
    ]
    assert skipped == [
        "axis_slice_skipped: orientations with no measurable target: "
        "[[3.141592653589793]]"
    ]


def test_fingerprint_from_run_reads_resolved_documents_not_provenance() -> None:
    """Robot/axis/tracker changes must change digests and plan_version."""
    from inspect_studio.fingerprint import fingerprint_from_run, plan_version_for

    class _Config:
        def __init__(self, documents):
            self.documents = documents

        def seed(self):
            return 42

        def to_dict(self):
            raise AssertionError("provenance block must not be used when documents exist")

    scenario = SimpleNamespace(
        dataset={"targets": [], "workpiece": {}, "obstacles": [], "markers": {}},
        candidate_joint_angles=[[0.0] * 6],
        profile_payload={},
        sensor_type="area_structured_light",
    )

    def docs(*, axis=None, tool=None, tracker_n=4):
        robot = {"base": {"position_mm": [0.0, 0.0, 0.0]}}
        if axis is not None:
            robot["external_axes"] = axis
        if tool is not None:
            robot["tool"] = tool
        return {"robot": robot, "tracker": {"tracker_n_min": tracker_n}}

    base = fingerprint_from_run(scenario, _Config(docs()))
    with_axis = fingerprint_from_run(
        scenario,
        _Config(docs(axis=[{"id": "table_rotary", "kind": "rotational"}])),
    )
    with_tool = fingerprint_from_run(
        scenario, _Config(docs(tool={"length_mm": 120.0}))
    )
    with_tracker = fingerprint_from_run(scenario, _Config(docs(tracker_n=6)))

    assert base.cell_environment_digest != with_axis.cell_environment_digest
    assert with_axis.robot_tool_digest == base.robot_tool_digest
    assert with_tool.robot_tool_digest != base.robot_tool_digest
    assert with_tracker.tracker_digest != base.tracker_digest
    assert plan_version_for(with_axis) != plan_version_for(base)
    assert plan_version_for(with_tool) != plan_version_for(base)
    assert plan_version_for(with_tracker) != plan_version_for(base)


def test_fingerprint_ignores_the_checkout_path_of_the_workpiece() -> None:
    """Where the mesh file lives is provenance, not a plan input.

    The workpiece mirror records ``source_path``; hashing it made plan_version
    depend on the directory the repository was checked out in, so pinned
    versions passed in one workspace and failed in another.
    """
    from inspect_studio.fingerprint import fingerprint_from_run, plan_version_for

    class _Config:
        documents = {"robot": {"base": {"position_mm": [0.0, 0.0, 0.0]}}}

        def seed(self):
            return 42

    def scenario(path: str, vertices=None):
        return SimpleNamespace(
            dataset={
                "targets": [],
                "workpiece": {
                    "id": "workpiece",
                    "vertices": vertices or [[0.0, 0.0, 0.0]],
                    "source_path": path,
                },
                "obstacles": [],
                "markers": {},
            },
            candidate_joint_angles=[[0.0] * 6],
            profile_payload={},
            sensor_type="area_structured_light",
        )

    first = fingerprint_from_run(scenario(r"E:\other\checkout\part.stl"), _Config())
    second = fingerprint_from_run(
        scenario(r"D:\desktop\InspectStudio\tests\data\part.stl"), _Config()
    )
    assert first.workpiece_digest == second.workpiece_digest
    assert plan_version_for(first) == plan_version_for(second)
    # A real geometry change must still change the digest and the version.
    changed = fingerprint_from_run(
        scenario(r"D:\desktop\InspectStudio\tests\data\part.stl", [[1.0, 2.0, 3.0]]),
        _Config(),
    )
    assert changed.workpiece_digest != first.workpiece_digest
    assert plan_version_for(changed) != plan_version_for(first)
