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
    assert report["trajectory"]["measurement_station_count"] == 28
    coverage = report["coverage"]
    assert coverage["global_coverage"] == pytest.approx(0.25)
    assert coverage["per_target_coverage"] == [pytest.approx(0.25)]
    assert coverage["classification"]["class_counts"] == {
        "best_measurable": 3,
        "degraded_measurable": 1,
        "unmeasurable": 12,
    }
    assert coverage["classification"]["reason_counts"] == {
        "below_min_scan_distance": 11,
        "incidence_exceeded": 5,
        "ok": 4,
        "out_of_dof": 11,
        "out_of_fov": 12,
    }
    plan_version = report["plan_version"]
    assert plan_version.startswith("plan-")
    assert coverage["heatmap"]["plan_version"] == plan_version
    assert coverage["heatmap"]["heatmap_digest"].startswith("sha256:")
