# SPDX-License-Identifier: Apache-2.0
"""T75: workpiece turntable across Studio planning, UI and replay.

The Studio default workcell now carries the checking fixture and the part on a
360-degree turntable.  These tests pin the pieces that do not need a full plan
run (the planning pipeline itself is covered by the T13 object-axis suite):

* the auto target spec can sample every outward-facing facet (all_faces);
* the teach pendant exposes a turntable slider whose edits go through the same
  clamped state action as the kinematics tab;
* stepping through stations writes each waypoint's recorded external axis
  value back into the scene and the turntable geometry (with or without URDF);
* the fixture's visual/occlusion geometry rotates with the turntable while the
  planner obstacle stays in its base frame (the slice planner rotates it);
* the Studio payload/replan wires a default carried turntable and records
  station external axis values for replay.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from inspect_studio import cli, target_spec  # noqa: E402
from sim import studio_gui, studio_layout, studio_state, studio_ui  # noqa: E402
from test_t17_studio_layout import _workspace  # noqa: E402

PART = ROOT / "tests" / "data" / "flange_housing.stl"


def _box_vertices():
    return np.array(
        [
            [-20.0, -10.0, 0.0],
            [20.0, -10.0, 0.0],
            [20.0, 10.0, 0.0],
            [-20.0, 10.0, 0.0],
            [-20.0, -10.0, 30.0],
            [20.0, -10.0, 30.0],
            [20.0, 10.0, 30.0],
            [-20.0, 10.0, 30.0],
        ]
    )


def test_auto_targets_all_faces_samples_every_facet():
    vertices, _ = _box_vertices(), None
    faces = [
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ]
    document = target_spec.auto_target_spec_from_mesh(
        vertices, faces, coverage_threshold=0.9, max_points=60, all_faces=True
    )
    target = document["targets"][0]
    assert target["id"] == "studio_part_all_faces"
    points = np.asarray(target["points_mm"])
    normals = np.asarray(target["normals"])
    assert len(points) == 60
    # Every face normal direction appears in the sample set.
    rounded = {tuple(np.round(row, 1)) for row in normals}
    assert len(rounded) >= 5
    assert any(abs(n[2] + 1.0) < 0.1 for n in rounded), "underside sampled"
    assert any(abs(n[2] - 1.0) < 0.1 for n in rounded), "top sampled"
    # The legacy single-face default is unchanged.
    upward = target_spec.auto_target_spec_from_mesh(
        vertices, faces, coverage_threshold=0.9, max_points=12
    )
    assert upward["targets"][0]["id"] == "studio_part_upward_faces"
    assert np.allclose(np.asarray(upward["targets"][0]["points_mm"])[:, 2], 30.0)


def test_turntable_available_tracks_state_and_payload():
    ws = _workspace()
    assert ws._turntable_available() is False
    assert ws._joint_dock_extra_rows() == 0
    ws.state.turntable_enabled = True
    assert ws._turntable_available() is True
    assert ws._joint_dock_extra_rows() == 1
    ws2 = _workspace()
    ws2.payload = {"turntable": {"enabled": True}}
    assert ws2._turntable_available() is True
    ws3 = _workspace()
    ws3.payload = {"station_external_axis_values": [[0.0]]}
    assert ws3._turntable_available() is True
    assert studio_ui.joint_dock_height(6, True, extra_rows=1) == (
        studio_ui.joint_dock_height(6, True) + studio_ui.JOINT_DOCK_ROW_H
    )


def test_dock_builds_turntable_slider_and_edits_state():
    ws = _workspace()
    ws.state.turntable_enabled = True
    ws.state.turntable_angle_deg = 12.5
    ws._geo = studio_layout.compute_geometry(1920, 1080)
    ws._build_joint_dock(ws._geometry())
    ws._sync_joint_dock(ws._geometry())
    assert "kin_turntable_dock" in ws.dpg.kwargs
    assert "kin_turntable_dock_value" in ws.dpg.kwargs
    slider = ws.dpg.kwargs["kin_turntable_dock"]
    assert slider["min_value"] == pytest.approx(-360.0)
    assert slider["max_value"] == pytest.approx(360.0)
    # One extra row is budgeted in the card height.
    assert ws.dpg.config["joint_dock"]["height"] == studio_ui.joint_dock_height(
        6, True, extra_rows=1
    )
    callback = ws.dpg.callbacks["kin_turntable_dock"]
    params = callback
    # The fake DPG stores (callback, user_data); invoke through the helper
    # shape used by the other GUI tests.
    cb, user_data = params
    cb("sender", 45.0, user_data)
    assert ws.state.turntable_enabled is True
    assert ws.state.turntable_angle_deg == pytest.approx(45.0)
    assert ws._scene_dirty is True


def test_dock_without_turntable_keeps_original_row_budget():
    ws = _workspace()
    ws._geo = studio_layout.compute_geometry(1920, 1080)
    ws._build_joint_dock(ws._geometry())
    ws._sync_joint_dock(ws._geometry())
    assert "kin_turntable_dock" not in ws.dpg.kwargs
    assert ws.dpg.config["joint_dock"]["height"] == studio_ui.joint_dock_height(6, True)


def test_sync_kinematics_writes_dock_turntable_slider():
    ws = _workspace()
    ws.state.turntable_enabled = True
    ws.state.turntable_angle_deg = 90.0
    ws._add_joint_slider_rows()
    ws.state.turntable_angle_deg = -30.0
    ws._sync_kinematics(sync_sliders=True)
    assert ws.dpg.values["kin_turntable_dock"] == pytest.approx(-30.0)
    assert ws.dpg.values["kin_turntable_dock_value"] == pytest.approx(-30.0)


def test_station_replay_sets_turntable_without_urdf():
    ws = _workspace()
    ws.state.station_index = 0
    ws.payload = {
        "station_external_axis_values": [[math.radians(45.0)]],
        "station_joint_angles": [[0.0] * 6],
    }
    calls = {"kin": 0, "timeline": [], "previews": 0}
    ws._sync_kinematics = lambda sync_sliders=True: calls.__setitem__(
        "kin", calls["kin"] + 1
    )
    ws._sync_timeline_to_station = lambda index: calls["timeline"].append(index)
    ws._queue_previews = lambda: calls.__setitem__("previews", calls["previews"] + 1)
    ws._sync_station_pose()
    assert ws.state.turntable_enabled is True
    assert ws.state.turntable_angle_deg == pytest.approx(45.0)
    assert ws._turntable_geometry_stale is True
    assert ws._scene_dirty is True
    assert calls["previews"] == 1
    assert calls["kin"] >= 1
    assert calls["timeline"] == [0]


def test_station_replay_sets_joints_and_turntable_with_urdf():
    ws = _workspace()
    ws.state.station_index = 0
    ws._robot_kin = SimpleNamespace(dof=6)
    ws.payload = {
        "station_joint_angles": [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]],
        "station_external_axis_values": [[-math.pi / 2.0]],
    }
    ws._sync_kinematics = lambda sync_sliders=True: None
    ws._sync_timeline_to_station = lambda index: None
    ws._queue_previews = lambda: None
    ws._sync_station_pose()
    assert ws.state.joint_angles == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert ws.state.turntable_angle_deg == pytest.approx(-90.0)
    assert ws.state.turntable_enabled is True


def test_station_replay_ignores_missing_external_values():
    ws = _workspace()
    ws.state.turntable_enabled = False
    ws.state.turntable_angle_deg = 0.0
    ws.payload = {"station_joint_angles": [[0.0] * 6]}
    assert ws._sync_station_pose() is None
    assert ws.state.turntable_enabled is False
    assert ws.state.turntable_angle_deg == 0.0


def _fixture_workspace():
    ws = _workspace()
    ws._fixture_active = True
    ws.payload = {
        "scene_dataset": {
            "workpiece": {
                "vertices": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
                "triangles": [[0, 1, 2]],
            },
            "obstacles": [],
        }
    }
    geom = SimpleNamespace(
        vertices=np.array([[5.0, -5.0, 0.0], [15.0, -5.0, 0.0], [15.0, 5.0, 0.0]]),
        triangles=np.array([[0, 1, 2]]),
    )
    ws._fixture_props = lambda: [("obstacle_fixture_test", geom, (0.5, 0.5, 0.5))]
    return ws


def test_fixture_occluders_rotate_with_turntable_but_planner_stays_pristine():
    ws = _fixture_workspace()
    # Base pivot is the raw workpiece mean xy = (10, 0).
    base = ws._fixture_occluders(rotated=False)[0][0]
    assert np.allclose(base, np.array([[5.0, -5.0, 0.0], [15.0, -5.0, 0.0], [15.0, 5.0, 0.0]]))
    ws.state.turntable_enabled = True
    ws.state.turntable_angle_deg = 90.0
    rotated = ws._fixture_occluders()[0][0]
    # (x, y) around pivot (10, 0): (5,-5) -> (15,-5); (15,5) -> (5,5).
    assert np.allclose(rotated[0], [15.0, -5.0, 0.0], atol=1e-9)
    assert np.allclose(rotated[2], [5.0, 5.0, 0.0], atol=1e-9)
    planner = ws._fixture_planner_obstacles()
    assert np.allclose(planner[0]["vertices"], base)


def test_coverage_waypoint_axis_reads_trajectory_and_station_values():
    ws = _workspace()
    ws.payload = {
        "trajectory_payload": {
            "waypoints": [
                {"external_axis_values": [0.0]},
                {"external_axis_values": [math.pi / 3.0]},
            ]
        }
    }
    ws._displayed_trajectory = lambda: ws.payload["trajectory_payload"]
    assert ws._coverage_waypoint_axis(1) == pytest.approx((math.pi / 3.0,))
    assert ws._coverage_waypoint_axis(5) is None
    ws.payload["station_external_axis_values"] = [[-1.0]]
    ws.payload["trajectory_payload"]["waypoints"] = [{}]
    assert ws._coverage_waypoint_axis(0) == pytest.approx((-1.0,))


def test_coverage_geometry_for_axis_restores_state_and_sets_key():
    ws = _workspace()
    ws.state.turntable_enabled = False
    ws.state.turntable_angle_deg = 0.0
    seen = {}

    class _Overlay:
        def set_geometry(self, vertices, triangles):
            seen["geometry"] = (np.asarray(vertices), np.asarray(triangles))

        def set_occluders(self, occluders):
            seen["occluders"] = occluders

    ws._coverage_scan = _Overlay()
    ws._scan_surface = lambda: (
        [[float(ws.state.turntable_angle_deg), 0.0, 0.0]],
        [[0, 0, 0]],
    )
    ws._scan_occluders = lambda: []
    ws._apply_coverage_geometry_for_axis((math.radians(45.0),))
    assert ws.state.turntable_enabled is False
    assert ws.state.turntable_angle_deg == 0.0
    assert seen["geometry"][0][0, 0] == pytest.approx(45.0)
    assert ws._coverage_scan_axis == pytest.approx((math.radians(45.0),))


def _frame():
    return [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


def test_studio_payload_records_station_external_axis_values():
    class _Scenario:
        dataset = {"markers": {"ids": []}, "workpiece": {"vertices": []}}
        object_axis_meta = [
            SimpleNamespace(kind="rotational", id="door_turntable")
        ]

        def link_frames(self, _q):
            return [_frame()]

    waypoint = SimpleNamespace(
        q=[0.0] * 6, is_measurement=True, external_axis_values=[math.pi / 4.0]
    )
    transit = SimpleNamespace(q=[0.0] * 6, is_measurement=False, external_axis_values=[])
    trajectory = SimpleNamespace(
        waypoints=[waypoint, transit],
        to_json=lambda: json.dumps({"measurement_station_count": 1}),
    )
    coverage = SimpleNamespace(to_json=lambda: json.dumps({"global_coverage": 1.0}))
    args = cli.build_parser().parse_args(["run", "--sensor", "area_structured_light"])
    config = cli.load_config(cli.default_config_dir())
    payload = cli._studio_payload(
        args, config, _Scenario(), trajectory, coverage, {}, "mid"
    )
    assert payload["station_external_axis_values"] == [[math.pi / 4.0]]
    assert payload["turntable"]["enabled"] is True
    assert payload["turntable"]["axis_id"] == "door_turntable"


def _studio_args(tmp_path, *extra):
    return cli.build_parser().parse_args(
        ["run", "--studio", "--out", str(tmp_path / "out"), *extra]
    )


def test_studio_replan_adds_default_turntable_and_all_face_targets(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(
        cli,
        "_replan_payload",
        lambda args, level: captured.update(
            overrides=list(args.overrides), spec=args.target_spec
        )
        or {"studio_part_plan": {}},
    )
    result = cli._studio_replan(
        _studio_args(tmp_path),
        {
            "fidelity": "mid",
            "target_coverage": 0.9,
            "part_plan": {
                "path": str(PART),
                "translation": [320.0, -130.0, 36.0],
                "pose": np.eye(4).tolist(),
            },
        },
    )
    axis_entries = [
        item for item in captured["overrides"] if item.startswith("robot.external_axes=")
    ]
    assert len(axis_entries) == 1
    spec = json.loads(axis_entries[0].split("=", 1)[1])
    assert spec[0]["id"] == "door_turntable"
    assert spec[0]["kind"] == "rotational"
    assert spec[0]["carried_object"] is True
    assert spec[0]["limit_min"] == pytest.approx(-math.pi)
    assert spec[0]["limit_max"] == pytest.approx(math.pi)
    assert spec[0]["grid_step"] == pytest.approx(math.pi / 4.0)
    pivot = spec[0]["mount_pose"]["position_mm"]
    assert pivot[2] == 0.0
    assert 200.0 < pivot[0] < 400.0 and -200.0 < pivot[1] < 0.0
    document = target_spec.load_target_spec(captured["spec"])
    assert document["targets"][0]["id"] == "studio_part_all_faces"
    assert len(document["targets"][0]["points_mm"]) == 96
    plan = result["studio_part_plan"]
    assert plan["turntable_pivot"] == pytest.approx(pivot[:2])


def test_studio_replan_keeps_explicit_external_axes(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(
        cli,
        "_replan_payload",
        lambda args, level: captured.update(overrides=list(args.overrides)) or {},
    )
    monkeypatch.setattr(cli, "_route_studio_part", lambda *a, **k: ([], None, {"turntable_pivot": [0.0, 0.0]}))
    args = _studio_args(tmp_path, "--set", "robot.external_axes=[]")
    cli._studio_replan(
        args,
        {
            "fidelity": "mid",
            "target_coverage": 1.0,
            "part_plan": {
                "path": str(PART),
                "translation": [0.0, 0.0, 0.0],
                "pose": np.eye(4).tolist(),
            },
        },
    )
    assert not any(
        item.startswith("robot.external_axes=") and "door_turntable" in item
        for item in captured["overrides"]
    )


def test_workbench_payload_enables_turntable_for_default_scene(monkeypatch, tmp_path):
    captured = {}

    class _FakeStudio:
        @classmethod
        def run_studio(cls, payload, **kwargs):
            captured["payload"] = payload
            return {"status": "ok"}

    monkeypatch.setattr(cli, "_load_studio", lambda: _FakeStudio)
    args = cli.build_parser().parse_args(
        [
            "run", "--config", str(ROOT / "configs" / "cell.json"),
            "--studio", "--out", str(tmp_path / "out"),
        ]
    )
    assert cli._run_studio_workbench(args, cli._load(args)) == 0
    payload = captured["payload"]
    assert payload["turntable"]["enabled"] is True
    assert payload["turntable"]["axis_id"] == "door_turntable"
    assert payload["station_external_axis_values"] == []
    assert payload["parameters"]["target_coverage"] == pytest.approx(0.95)
