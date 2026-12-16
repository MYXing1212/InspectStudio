"""T64: imported-plan pose ownership and station/timeline/preview sync.

Regression cover for the three defects reported against importing a kernel
plan bundle (``car_step_mid_out/plan_bundle.json``) into Studio with the demo
URDF loaded:

1. the arm was drawn from two joint conventions at once (kernel
   ``R(q) @ T_origin`` timeline frame vs the URDF teaching model) -- joints
   visibly separated and the station axes crossed the links;
2. the displayed trajectory / station poses were never re-projected onto the
   URDF forward kinematics, so the pose score flagged a collision the planner
   had not reported;
3. 上一站/下一站, heat-map jumps and the timeline scrub moved the joint
   readout but left the playback cursor, ``state.station_index`` and the
   camera previews behind (the previews were never re-queued).

No DearPyGui window is created: the fake recorder from ``test_t09`` supplies
the widget surface and the payload builders mirror ``plan_bundle.json``.
"""

from __future__ import annotations

import copy
import inspect
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inspect_studio.studio_view_model import (  # noqa: E402
    StudioViewModel,
    _waypoint_times_from_frames,
    timeline_from_payload,
)
from sim import (  # noqa: E402
    capture_workflow,
    robot_kinematics,
    sensor_views,
    studio_gui,
    studio_state,
    urdf_visual,
)

from test_t09_studio_kinematics_ui import _FakeDpg  # noqa: E402,I001
from test_t11_gui_audit_fixes import _gui_workspace  # noqa: E402,I001

DEMO = Path(__file__).resolve().parents[1] / "configs" / "demo_arm.urdf"


def _workspace(*, with_urdf: bool = True):
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _FakeDpg()
    ws.payload = {}
    ws._replans = 0
    ws.state = studio_state.StudioState()
    if with_urdf:
        ws._robot_kin = robot_kinematics.RobotKinematics(
            urdf_visual.parse_urdf_visual(str(DEMO))
        )
        ws.state.joint_limits = [
            [joint.lower_rad, joint.upper_rad] for joint in ws._robot_kin.joints
        ]
    else:
        ws._robot_kin = None
    ws._scene_dirty = False
    return ws


def _native_payload(*, stations: int = 4, frames_per: int = 3, timing=None) -> dict:
    """Payload laid out like an exported kernel bundle with a native timeline.

    ``stations`` waypoints, ``frames_per`` timeline samples per waypoint; the
    first sample carrying waypoint ``i`` is frame ``i * frames_per`` so the
    derived waypoint times are ``(0, 3/11, 6/11, 9/11)`` for the defaults.
    """
    total = stations * frames_per
    times = [index / (total - 1) for index in range(total)]
    frames = []
    for index in range(total):
        station = index // frames_per
        frames.append(
            {
                "q_rad": [round(0.1 * (station + 1), 4)] * 6,
                "waypoint_index": station,
                "sensor_pose": {"position_mm": [float(index), 0.0, 0.0]},
            }
        )
    return {
        "fidelity_level": "mid",
        "coverage_payload": {
            "global_coverage": 0.8,
            "per_point_covered": [True] * 8,
            "per_point_best_quality": [1.0] * 8,
            "backend": "cpu",
        },
        "trajectory_payload": {
            "waypoints": [
                {
                    "q_rad": [round(0.1 * (station + 1), 4)] * 6,
                    "sensor_pose": {
                        "position_mm": [float(station), 0.0, 0.0],
                        "orientation": {
                            "qw": 1.0,
                            "qx": 0.0,
                            "qy": 0.0,
                            "qz": 0.0,
                            "convention": "wxyz",
                        },
                    },
                    "station": station,
                }
                for station in range(stations)
            ],
            "measurement_station_count": stations,
            "total_travel_mm": 100.0,
        },
        "motion_timing": dict(timing or {}),
        "simulation_timeline": {
            "sample_times_s": times,
            "frames": frames,
            "timeline_digest": "sha256:test64",
        },
        "station_joint_angles": [
            [round(0.1 * (station + 1), 4)] * 6 for station in range(stations)
        ],
        "station_link_frames": [
            [np.eye(4).tolist() for _ in range(7)] for _ in range(stations)
        ],
    }


def _flange_to_sensor() -> dict:
    return {
        "translation_mm": [0.0, 0.0, 120.0],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
    }


# ---------------------------------------------------------------------------
# 1. frame ownership: URDF teaching model vs frozen timeline frame
# ---------------------------------------------------------------------------
def test_urdf_teaching_model_owns_display_frames_and_sensor_composition():
    ws = _workspace()
    ws.payload = {"flange_to_sensor": _flange_to_sensor()}
    q = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2]
    ws.state.joint_angles = list(q)
    # A frozen kernel-convention frame must not win over the URDF teaching
    # model: its joint order tears the URDF meshes apart.
    ws._timeline_frame = {
        "link_frames": [np.eye(4).tolist() for _ in range(7)],
        "q_rad": [0.9] * 6,
    }

    frames = ws._current_frames()
    expected = ws._robot_kin.link_frames(np.array(q))
    assert len(frames) == len(expected)
    assert all(np.allclose(a, b) for a, b in zip(frames, expected))
    assert ws._pose_frame_source() == "kinematics"

    sensor = ws._sensor_frame()
    f2s = ws._flange_to_sensor_matrix()
    assert np.allclose(sensor, expected[-1] @ f2s)
    # flange_to_sensor is composed exactly once onto the URDF flange frame.
    assert np.allclose(sensor, np.asarray(frames[-1], dtype=float) @ f2s)
    assert not np.allclose(sensor[:3, 3], np.asarray(frames[-1], dtype=float)[:3, 3])


def test_payload_frames_are_used_verbatim_without_urdf():
    ws = _workspace(with_urdf=False)
    frames = [np.eye(4).tolist() for _ in range(7)]
    frames[6][0][3] = 500.0
    ws.payload = {}
    ws._timeline_frame = {"link_frames": frames}
    ws.state.joint_angles = [0.1] * 6

    current = ws._current_frames()
    assert np.allclose(current[6], frames[6])
    assert ws._pose_frame_source() == "payload"
    # The payload's last link frame already carries the tool offset.
    assert np.allclose(ws._sensor_frame(), np.asarray(frames[6], dtype=float))


# ---------------------------------------------------------------------------
# 2. displayed trajectory re-projected onto the URDF sensor frame
# ---------------------------------------------------------------------------
def test_display_trajectory_reprojects_waypoints_onto_the_urdf_sensor_frame():
    payload = _native_payload()
    payload["flange_to_sensor"] = _flange_to_sensor()
    ws = _workspace()
    ws.payload = payload
    ws.state.joint_angles = [0.1] * 6
    original = copy.deepcopy(payload["trajectory_payload"])

    displayed = ws._display_trajectory_payload(payload["trajectory_payload"])

    assert displayed is not payload["trajectory_payload"]
    # The source payload is never mutated: exports keep the kernel poses.
    assert payload["trajectory_payload"] == original
    f2s = ws._flange_to_sensor_matrix()
    waypoints = displayed["waypoints"]
    assert len(waypoints) == 4
    for index, waypoint in enumerate(waypoints):
        q = [round(0.1 * (index + 1), 4)] * 6
        sensor = ws._robot_kin.link_frames(np.array(q))[-1] @ f2s
        pose = waypoint["sensor_pose"]
        assert pose["position_mm"] == pytest.approx(list(sensor[:3, 3]))
        quaternion = sensor_views._matrix_to_quaternion(sensor[:3, :3])
        orientation = pose["orientation"]
        assert [
            orientation["qw"],
            orientation["qx"],
            orientation["qy"],
            orientation["qz"],
        ] == pytest.approx(quaternion)
        assert orientation["convention"] == "wxyz"
        # Untouched fields travel with the waypoint.
        assert waypoint["station"] == index
        assert waypoint["q_rad"] == payload["trajectory_payload"]["waypoints"][index]["q_rad"]
        # The kernel pose was [index, 0, 0]; the URDF FK pose is elsewhere.
        assert pose["position_mm"] != pytest.approx([float(index), 0.0, 0.0])


def test_display_trajectory_falls_back_and_noops_without_urdf():
    trajectory = {
        "waypoints": [
            {"q_rad": [0.1] * 6, "sensor_pose": {"position_mm": [1.0, 2.0, 3.0]}}
        ]
    }
    bare = _workspace(with_urdf=False)
    bare.payload = {"station_joint_angles": [[0.1] * 6]}
    assert bare._display_trajectory_payload(trajectory) is trajectory

    # A waypoint without ``q_rad`` falls back to the station joint vector.
    payload = _native_payload()
    payload["trajectory_payload"]["waypoints"][0].pop("q_rad")
    ws = _workspace()
    ws.payload = payload
    ws.state.joint_angles = [0.1] * 6
    displayed = ws._display_trajectory_payload(payload["trajectory_payload"])
    sensor = (
        ws._robot_kin.link_frames(np.array([0.1] * 6))[-1]
        @ ws._flange_to_sensor_matrix()
    )
    assert displayed["waypoints"][0]["sensor_pose"]["position_mm"] == pytest.approx(
        list(sensor[:3, 3])
    )
    assert displayed["waypoints"][0]["sensor_pose"]["position_mm"] != pytest.approx(
        [0.0, 0.0, 0.0]
    )


def test_scene_builder_feeds_the_display_trajectory_to_the_layers():
    source = inspect.getsource(studio_gui._StudioWorkspace._populate_scene)
    assert "_display_trajectory_payload" in source
    assert "_current_frames" in source


# ---------------------------------------------------------------------------
# 3. timeline waypoint stepping derived from frame stamps
# ---------------------------------------------------------------------------
def test_view_model_derives_waypoint_times_from_frame_stamps():
    payload = _native_payload()
    times, waypoints, basis = timeline_from_payload(payload)
    assert basis == "normalized"
    assert times == pytest.approx(tuple(index / 11 for index in range(12)))
    assert waypoints == pytest.approx((0.0, 3 / 11, 6 / 11, 9 / 11))

    view = StudioViewModel()
    view.seed_plan(payload)
    sim = view.simulation
    assert sim is not None and sim.waypoints_available
    assert sim.waypoint_times == pytest.approx((0.0, 3 / 11, 6 / 11, 9 / 11))

    assert view.dispatch("simulation", command="step_waypoint_forward") is True
    cursor = view.hud()["timeline_cursor"]
    assert cursor["time_s"] == pytest.approx(3 / 11)
    assert cursor["waypoint_index"] == 1
    assert cursor["waypoint_label"] == "2/4"
    assert cursor["frame"]["waypoint_index"] == 1

    assert view.dispatch("simulation", command="step_waypoint_backward") is True
    assert view.hud()["timeline_cursor"]["time_s"] == pytest.approx(0.0)


def test_reported_motion_timing_still_wins_over_frame_stamps():
    timing = {"waypoint_times_s": [0.0, 0.2, 0.5, 0.9]}
    payload = _native_payload(timing=timing)
    times, waypoints, basis = timeline_from_payload(payload)
    assert basis == "normalized"
    assert len(times) == 12
    assert waypoints == pytest.approx((0.0, 0.2, 0.5, 0.9))


@pytest.mark.parametrize(
    "stamps, stations, expected",
    [
        ([0, 0, 1, 1, 3, 3], 0, ()),  # missing index 2
        ([1, 1, 2, 2, 0, 0], 0, ()),  # first frame is not stamp 0
        ([0, 0, 1, 1, 2, 2], 4, ()),  # stamp count disagrees with stations
        ([0, 0, 0, 1, 1, 2], 3, (0.0, 0.6, 1.0)),
        ([0, 0, 1, 1, 2, 2], 0, (0.0, 0.4, 0.8)),  # unknown station count: skipped
    ],
)
def test_waypoint_times_derivation_validates_frame_stamps(stamps, stations, expected):
    times = tuple(index / 5 for index in range(6))
    timeline = {"frames": [{"waypoint_index": stamp} for stamp in stamps]}
    derived = _waypoint_times_from_frames(times, timeline, stations)
    if expected:
        assert derived == pytest.approx(expected)
    else:
        assert derived == ()


def test_waypoint_times_derivation_rejects_malformed_stamps():
    times = (0.0, 0.5, 1.0)
    assert _waypoint_times_from_frames(
        times,
        {
            "frames": [
                {"waypoint_index": 0},
                {"waypoint_index": "x"},
                {"waypoint_index": 1},
            ]
        },
        0,
    ) == ()
    assert _waypoint_times_from_frames(
        times,
        {
            "frames": [
                {"waypoint_index": 0},
                "not-a-frame",
                {"waypoint_index": 1},
            ]
        },
        0,
    ) == ()
    # Length mismatch and absence of any stamp both yield "no waypoint times".
    assert _waypoint_times_from_frames(
        times, {"frames": [{"waypoint_index": 0}, {"waypoint_index": 1}]}, 0
    ) == ()
    assert _waypoint_times_from_frames(
        times, {"frames": [{"other": 1}, {"other": 2}, {"other": 3}]}, 0
    ) == ()


# ---------------------------------------------------------------------------
# 4. station buttons / timeline cursor hand-over
# ---------------------------------------------------------------------------
def test_station_buttons_hand_over_to_the_timeline_cursor_and_queue_previews():
    payload = _native_payload()
    ws = _workspace()
    ws.payload = payload
    ws.view_windows = {name: True for name in studio_state.VIEW_NAMES}
    ws._previews_pending = []
    ws.state.station_count = 4
    ws.state.station_index = 0
    ws.state.joint_angles = [0.1] * 6
    ws.view_model = StudioViewModel()
    ws.view_model.seed_plan(payload)

    # 下一站 (relative step).
    ws._apply({"kind": "station", "value": 1})

    assert ws.state.station_index == 1
    assert ws.state.joint_angles == [0.2] * 6
    assert ws._status_hint == "站点 2/4"
    assert ws._scene_dirty is True
    assert ws._previews_dirty is True
    assert list(ws._previews_pending) == list(studio_state.VIEW_NAMES)

    sim = ws.view_model.simulation
    assert sim is not None
    assert sim.cursor.time_s == pytest.approx(3 / 11)
    assert sim.cursor.waypoint_index == 1
    cursor = ws.view_model.hud()["timeline_cursor"]
    assert cursor["waypoint_index"] == 1
    assert cursor["frame"]["waypoint_index"] == 1

    # Heat-map / alert quick jump (absolute station index).
    ws._previews_pending = []
    ws._apply({"kind": "station_index", "value": 3})
    assert ws.state.station_index == 3
    assert ws.state.joint_angles == [0.4] * 6
    assert ws.view_model.simulation.cursor.time_s == pytest.approx(9 / 11)
    assert ws.view_model.hud()["timeline_cursor"]["frame"]["waypoint_index"] == 3
    assert list(ws._previews_pending) == list(studio_state.VIEW_NAMES)


def test_legacy_station_timeline_maps_station_to_sample_time():
    ws = _workspace()
    ws.state.station_count = 3
    simulation = types.SimpleNamespace(
        sample_times=(0.0, 0.5, 1.0), frames=None, waypoint_times=(), cursor=None
    )
    assert ws._timeline_time_for_station(simulation, 2) == pytest.approx(1.0)
    assert ws._timeline_time_for_station(simulation, 3) is None


def test_timeline_cursor_updates_station_index_and_joint_readout():
    payload = _native_payload()
    ws = _workspace()
    ws.payload = payload
    ws.view_windows = {name: True for name in studio_state.VIEW_NAMES}
    ws._previews_pending = []
    ws.state.station_count = 4
    ws.state.station_index = 3
    ws.state.joint_angles = [0.4] * 6
    ws._score_final_dirty = False
    ws.view_model = StudioViewModel()
    ws.view_model.seed_plan(payload)
    # Scrub to 0.5 s -> frame 5 -> waypoint 1.
    ws.view_model.dispatch("simulation", command="seek_time", value=0.5)
    hud = ws.view_model.hud()

    ws._sync_simulation_pose(hud)

    assert ws._timeline_frame == hud["timeline_cursor"]["frame"]
    assert ws.state.station_index == 1
    assert ws.state.joint_angles == [0.2] * 6
    assert ws._scene_dirty is True
    assert ws._score_final_dirty is True
    assert list(ws._previews_pending) == list(studio_state.VIEW_NAMES)

    # Pumping the same cursor again is a no-op (no redundant repaint).
    ws._scene_dirty = False
    ws._score_final_dirty = False
    ws._previews_pending = []
    ws._sync_simulation_pose(ws.view_model.hud())
    assert ws._scene_dirty is False
    assert ws._score_final_dirty is False
    assert ws._previews_pending == []


def test_legacy_cursor_jump_adopts_station_joints_without_seeking_back():
    payload = {
        "station_joint_angles": [
            [round(0.1 * (index + 1), 4)] * 6 for index in range(4)
        ],
        "station_link_frames": [None] * 4,
    }
    ws = _workspace()
    ws.payload = payload
    ws.state.station_count = 4
    ws.state.station_index = 0
    ws.state.joint_angles = [0.0] * 6
    calls = []
    ws.view_model = types.SimpleNamespace(
        simulation=types.SimpleNamespace(cursor=None),
        dispatch=lambda *args, **kwargs: calls.append((args, kwargs)) or True,
    )

    ws._sync_simulation_pose({"timeline_cursor": {"frame_index": 2, "frame_count": 4}})

    assert ws.state.station_index == 2
    assert ws.state.joint_angles == [0.3] * 6
    assert calls == [], "the cursor-driven station jump must not seek the timeline back"
    assert ws._vm_cursor_key == (2, 4)

    # Same station, new cursor key: adopt the station pose without a re-seek.
    ws.state.joint_angles = [0.0] * 6
    ws._sync_simulation_pose({"timeline_cursor": {"frame_index": 2, "frame_count": 5}})
    assert ws.state.station_index == 2
    assert ws.state.joint_angles == [0.3] * 6
    assert calls == []

    # Same key again: early exit, nothing touched.
    ws.state.station_index = 0
    ws.state.joint_angles = [0.0] * 6
    ws._sync_simulation_pose({"timeline_cursor": {"frame_index": 2, "frame_count": 5}})
    assert ws.state.station_index == 0
    assert ws.state.joint_angles == [0.0] * 6


# ---------------------------------------------------------------------------
# 5. new plan / new URDF drop the stale frame lease
# ---------------------------------------------------------------------------
def test_replan_commit_drops_the_old_frame_lease_and_adopts_station_zero():
    payload = _native_payload()
    ws = _workspace()
    for name in (
        "_reset_scan_overlay",
        "_queue_previews",
        "_export_plan_bundle_now",
        "_refresh_labels",
    ):
        setattr(ws, name, lambda *args, **kwargs: None)
    ws._timeline_frame = {"q_rad": [0.5] * 6, "waypoint_index": 2}
    ws._vm_cursor_key = (5, 12, "sha256:old")
    ws._score_final_dirty = False
    ws._scene_dirty = False
    ws.state.station_count = 4
    ws.state.station_index = 2
    ws.state.joint_angles = [0.5] * 6

    ws._apply_committed_replan(payload)

    assert ws._timeline_frame is None
    assert ws._vm_cursor_key is None
    assert ws.state.station_count == 4
    assert ws.state.station_index == 0
    assert ws.state.joint_angles == [0.1] * 6
    assert ws._score_final_dirty is True
    assert ws._scene_dirty is True


def test_load_urdf_adopts_the_live_timeline_frame_pose():
    ws = _gui_workspace()
    ws.state.joint_limits = [[-3.14, 3.14]] * 6
    ws.state.joint_angles = [0.0] * 6
    frame_q = [0.2, -0.1, 0.3, 0.0, 0.1, -0.2]
    ws._timeline_frame = {"q_rad": list(frame_q), "waypoint_index": 2}
    ws._vm_cursor_key = (5, 12, "sha256:old")
    ws._score_final_dirty = False

    ws._load_urdf(str(DEMO))

    assert ws._robot_kin is not None
    assert ws.state.joint_angles == frame_q
    assert ws._vm_cursor_key is None
    assert ws._score_final_dirty is True
    assert ws._scene_dirty is True


def test_load_urdf_without_a_frame_adopts_the_selected_station_pose():
    ws = _gui_workspace()
    ws.state.joint_limits = [[-3.14, 3.14]] * 6
    ws.payload = {
        "station_joint_angles": [[0.1] * 6, [0.25] * 6],
        "station_link_frames": [None, None],
    }
    ws.state.station_count = 2
    ws.state.station_index = 1
    ws.state.joint_angles = [0.0] * 6
    ws._score_final_dirty = False

    ws._load_urdf(str(DEMO))

    assert ws._robot_kin is not None
    assert ws.state.joint_angles == [0.25] * 6
    assert ws._vm_cursor_key is None
    assert ws._score_final_dirty is True


def test_capture_station_source_uses_the_urdf_teaching_model_sensor_frame():
    payload = _native_payload()
    payload["flange_to_sensor"] = _flange_to_sensor()
    ws = _workspace()
    ws.payload = payload
    ws.state.joint_angles = [0.1] * 6
    resolved = capture_workflow.ResolvedCapture(
        source=capture_workflow.SOURCE_STATION,
        source_label="站点 2",
        station_index=1,
        group_index=0,
        point_index=0,
        view="scanner_camera",
        mode="rgb",
    )

    sensor, frames = ws._capture_pose_source(resolved)

    expected = ws._robot_kin.link_frames(np.array([0.2] * 6))
    assert len(frames) == len(expected)
    assert np.allclose(frames[-1], expected[-1])
    assert np.allclose(sensor, expected[-1] @ ws._flange_to_sensor_matrix())
