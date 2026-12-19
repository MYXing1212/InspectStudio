"""T65: expandable trajectory points in the scene tree + local waypoint edits.

Covers the two operator-facing requests:

1. the bottom preview windows drew ``???`` for every Chinese character (a
   Consolas mono font was bound to Chinese HUD labels) and two PIL overlays
   still printed English ``L CAM DET / MATCH`` / ``SCANNER`` text.  The guard
   tests pin the CJK font policy and the Chinese overlay labels.
2. the scene tree's 轨迹点 branch is expandable, lists every planned waypoint
   as ``P01 (x, y, z)`` in sensor millimetres, supports right-click
   edit / insert / delete (and position editing through IK) and double-click
   jumps the arm, timeline cursor and previews to that point.  Every local
   edit is marked *unverified*: the export gate closes, the simulation verdict
   is dropped, the timeline is rebuilt and no bundle is auto-exported.

No DearPyGui window is created.  A recording fake DPG mirrors the small API
surface the real widget layer uses (including handler registries, popups and
``delete_item``), and the payload builders keep the kernel bundle shape.
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import math
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inspect_studio.plan_bundle import (  # noqa: E402
    build_plan_bundle,
    load_plan_bundle,
    reproduce_plan_bundle,
)
from inspect_studio.studio_view_model import (  # noqa: E402
    StudioViewModel,
    timeline_from_payload,
)
from sim import (  # noqa: E402
    camera_sim,
    capture_workflow,
    plan_edit,
    robot_kinematics,
    sensor_views,
    studio_gui,
    studio_layout,
    studio_state,
    studio_ui,
    urdf_visual,
)

ROOT = Path(__file__).resolve().parents[1]
DEMO_URDF = ROOT / "configs" / "demo_arm.urdf"
REAL_BUNDLE = (
    ROOT / "results" / "verification" / "iteration10" / "car_step_mid_out" / "plan_bundle.json"
)

FLANGE_TO_SENSOR = {
    "translation_mm": [0.0, 0.0, 120.0],
    "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
}

#: Three in-limit demo-arm joint vectors used by the URDF workspace fixtures.
DEMO_QS: Tuple[Tuple[float, ...], ...] = (
    (0.2, 0.3, -0.4, 0.2, 0.3, 0.1),
    (0.3, -0.2, 0.5, 0.1, -0.3, 0.2),
    (0.4, 0.1, -0.3, 0.3, 0.2, 0.1),
)


# ---------------------------------------------------------------------------
# Payload fixtures
# ---------------------------------------------------------------------------
def _matrix_from_pose(pose: Dict[str, Any]) -> np.ndarray:
    orientation = pose.get("orientation") or {}
    quat = [
        orientation.get("qw", 1.0),
        orientation.get("qx", 0.0),
        orientation.get("qy", 0.0),
        orientation.get("qz", 0.0),
    ]
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = sensor_views.quaternion_to_matrix(quat)
    matrix[:3, 3] = [float(value) for value in pose.get("position_mm", [0.0, 0.0, 0.0])]
    return matrix


def _pose_from_matrix(matrix: np.ndarray) -> Dict[str, Any]:
    quat = sensor_views._matrix_to_quaternion(matrix[:3, :3])
    return {
        "position_mm": [float(value) for value in matrix[:3, 3]],
        "orientation": {
            "qw": float(quat[0]),
            "qx": float(quat[1]),
            "qy": float(quat[2]),
            "qz": float(quat[3]),
        },
    }


def _flange_to_sensor_matrix() -> np.ndarray:
    return _matrix_from_pose(
        {
            "position_mm": FLANGE_TO_SENSOR["translation_mm"],
            "orientation": {
                "qw": FLANGE_TO_SENSOR["quaternion_wxyz"][0],
                "qx": FLANGE_TO_SENSOR["quaternion_wxyz"][1],
                "qy": FLANGE_TO_SENSOR["quaternion_wxyz"][2],
                "qz": FLANGE_TO_SENSOR["quaternion_wxyz"][3],
            },
        }
    )


def _demo_kinematics() -> robot_kinematics.RobotKinematics:
    return robot_kinematics.RobotKinematics(urdf_visual.parse_urdf_visual(str(DEMO_URDF)))


def _sensor_position_for(kin: Optional[robot_kinematics.RobotKinematics], q: Sequence[float]) -> List[float]:
    if kin is None:
        raise ValueError("kinematics required")
    sensor = np.asarray(kin.link_frames(np.asarray(q, dtype=float))[-1], dtype=float) @ _flange_to_sensor_matrix()
    return [float(value) for value in sensor[:3, 3]]


def _make_payload(
    n: int = 3,
    *,
    kin: Optional[robot_kinematics.RobotKinematics] = None,
    qs: Optional[Sequence[Sequence[float]]] = None,
    positions: Optional[Sequence[Sequence[float]]] = None,
) -> Dict[str, Any]:
    """A Studio payload with a native timeline, station arrays and gate."""
    assert n >= 2, "timeline fixture needs at least two waypoints"
    f2s = _flange_to_sensor_matrix()
    waypoints: List[Dict[str, Any]] = []
    station_frames: List[List[List[List[float]]]] = []
    station_angles: List[List[float]] = []
    for index in range(n):
        if kin is not None:
            q = list(qs[index] if qs is not None else DEMO_QS[min(index, len(DEMO_QS) - 1)])
            raw = [np.asarray(frame, dtype=float) for frame in kin.link_frames(np.asarray(q, dtype=float))]
            sensor = raw[-1] @ f2s
            frames = [frame.tolist() for frame in raw]
            frames[-1] = sensor.tolist()
            pose = _pose_from_matrix(sensor)
        else:
            q = [round(0.1 * (index + 1), 4)] * 6
            point = (
                list(positions[index])
                if positions is not None
                else [100.0 + 40.0 * index, 5.0 * index, 300.0 + 10.0 * index]
            )
            pose = {
                "position_mm": [float(value) for value in point],
                "orientation": {"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0},
            }
            frames = [np.eye(4).tolist(), _matrix_from_pose(pose).tolist()]
        station_angles.append([float(value) for value in q])
        station_frames.append(frames)
        waypoints.append(
            {
                "q_rad": [float(value) for value in q],
                "sensor_pose": pose,
                "station": index,
                "coverage_gain": 0.1,
                "cumulative_coverage": round(0.1 * (index + 1), 3),
                "is_measurement": True,
                "external_axis_values": [],
                "travel_from_prev_mm": 0.0,
                "source_pose_index": index,
            }
        )

    positions_list = [wp["sensor_pose"]["position_mm"] for wp in waypoints]
    segments: List[Dict[str, Any]] = []
    for index in range(n - 1):
        span = max(
            abs(a - b)
            for a, b in zip(waypoints[index]["q_rad"], waypoints[index + 1]["q_rad"])
        )
        segments.append(
            {
                "start_waypoint": index,
                "end_waypoint": index + 1,
                "cartesian_length_mm": float(
                    np.linalg.norm(
                        np.asarray(positions_list[index + 1]) - np.asarray(positions_list[index])
                    )
                ),
                "max_joint_span_rad": float(span),
                "requires_rrt_fallback": False,
                "collision_free": True,
                "diagnostics": ["planner_checked"],
            }
        )
    times = [index / float(n - 1) for index in range(n)]
    frames_out = [
        {
            "time_s": times[index],
            "q_rad": list(waypoints[index]["q_rad"]),
            "waypoint_index": index,
            "segment_index": max(0, index - 1),
            "sensor_pose": copy.deepcopy(waypoints[index]["sensor_pose"]),
            "link_frames": copy.deepcopy(station_frames[index]),
            "external_axis_values": [],
            "evidence": {"scene": "test65"},
        }
        for index in range(n)
    ]
    timeline = {
        "sample_times_s": times,
        "frames": frames_out,
        "frame_count": len(frames_out),
        "total_time_s": times[-1],
        "time_basis": "normalized",
        "backend": "cpu",
        "plan_version": "test65",
        "timeline_digest": "sha256:old",
    }
    return {
        "fidelity_level": "mid",
        "scene_dataset": {"id": "test65"},
        "flange_to_sensor": copy.deepcopy(FLANGE_TO_SENSOR),
        "station_joint_angles": station_angles,
        "station_link_frames": station_frames,
        "trajectory_payload": {
            "valid": True,
            "waypoints": waypoints,
            "segments": segments,
            "measurement_station_count": n,
            "total_travel_mm": 0.0,
            "plan_version": "test65",
        },
        "coverage_payload": {
            "global_coverage": 0.75,
            "backend": "cpu",
            "per_point_covered": [True] * 4,
            "per_point_best_quality": [1.0] * 4,
            "per_pose_gain": [round(0.1 * (index + 1), 3) for index in range(n)],
            "selected_pose_indices": list(range(n)),
        },
        "marker_visibility": {
            "station_count": n,
            "by_station": [
                {
                    "station_index": index,
                    "visible_ids": ["m1", "m2"],
                    "invisible_ids": ["m3"],
                }
                for index in range(n)
            ],
        },
        "motion_timing": {
            "waypoint_times_s": [index / float(n - 1) for index in range(n)],
        },
        "simulation_timeline": timeline,
        "simulation": {
            "status": "passed",
            "code": "ok",
            "timeline": copy.deepcopy(timeline),
            "timeline_digest": "sha256:old",
            "frame_count": len(frames_out),
            "total_time_s": times[-1],
            "time_basis": "normalized",
            "failures": [],
            "warnings": [],
        },
        "export_gate": {"allowed": True, "blocking_reasons": []},
    }


# ---------------------------------------------------------------------------
# plan_edit: replace / insert / remove
# ---------------------------------------------------------------------------
def test_replace_waypoint_updates_pose_and_marks_everything_unverified():
    payload = _make_payload(3)
    snapshot = copy.deepcopy(payload)
    new_q = [0.2, 0.0, -0.1, 0.05, 0.1, 0.0]
    pose = {"position_mm": [222.0, 11.0, 333.0], "orientation": {"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0}}

    updated = plan_edit.replace_waypoint(payload, 1, new_q, sensor_pose=pose)

    assert payload == snapshot, "input payload must never be mutated"
    waypoints = updated["trajectory_payload"]["waypoints"]
    assert len(waypoints) == 3
    assert waypoints[1]["q_rad"] == new_q
    assert waypoints[1]["sensor_pose"]["position_mm"] == [222.0, 11.0, 333.0]
    assert waypoints[1]["coverage_gain"] == 0.0
    assert waypoints[1]["cumulative_coverage"] == waypoints[0]["cumulative_coverage"]
    assert waypoints[0] == snapshot["trajectory_payload"]["waypoints"][0]
    assert waypoints[2]["q_rad"] == snapshot["trajectory_payload"]["waypoints"][2]["q_rad"]
    assert waypoints[2]["sensor_pose"] == snapshot["trajectory_payload"]["waypoints"][2]["sensor_pose"]
    # travel distances are recomputed for the whole chain (wp1 moved away from wp2)
    assert waypoints[2]["travel_from_prev_mm"] == pytest.approx(
        float(
            np.linalg.norm(
                np.asarray([222.0, 11.0, 333.0], dtype=float)
                - np.asarray([180.0, 10.0, 320.0], dtype=float)
            )
        )
    )

    assert updated["station_joint_angles"][1] == new_q
    assert updated["station_joint_angles"][0] == snapshot["station_joint_angles"][0]
    assert updated["station_link_frames"][1][-1][0][3] == pytest.approx(222.0)
    assert updated["coverage_payload"]["per_pose_gain"][1] == 0.0
    assert updated["coverage_payload"]["per_pose_gain"][0] == snapshot["coverage_payload"]["per_pose_gain"][0]
    assert updated["marker_visibility"]["by_station"][1]["visible_ids"] == []
    assert updated["marker_visibility"]["by_station"][0] == snapshot["marker_visibility"]["by_station"][0]

    segments = updated["trajectory_payload"]["segments"]
    assert len(segments) == 2
    for segment in segments:
        assert "collision_free" not in segment, "edited segments carry no collision claim"
        assert "本地编辑" in segment["diagnostics"][0]

    assert updated["export_gate"]["allowed"] is False
    assert "local_edit_unverified" in updated["export_gate"]["blocking_reasons"]
    assert updated["simulation"]["status"] == "not_evaluated"
    assert updated["simulation"]["code"] == "local_edit"
    assert "local_edit_unverified" in updated["simulation"]["warnings"]
    assert "waypoint_times_s" not in updated["motion_timing"]
    edit = updated["trajectory_payload"]["local_edit"]
    assert edit["edited"] is True
    assert edit["verified"] is False
    assert edit["revision"] == 1
    assert edit["last_operation"] == "replace"
    assert "local_edit_unverified" in updated["trajectory_payload"]["warnings"]

    again = plan_edit.replace_waypoint(updated, 0, [0.0] * 6)
    assert again["trajectory_payload"]["local_edit"]["revision"] == 2


def test_replace_waypoint_rejects_bad_input_with_chinese_messages():
    payload = _make_payload(3)
    snapshot = copy.deepcopy(payload)

    with pytest.raises(ValueError, match="轨迹点索引越界"):
        plan_edit.replace_waypoint(payload, 3, [0.0] * 6)
    with pytest.raises(ValueError, match="轨迹点索引越界"):
        plan_edit.replace_waypoint(payload, -1, [0.0] * 6)
    with pytest.raises(ValueError, match="当前载荷没有可编辑的规划轨迹"):
        plan_edit.replace_waypoint({}, 0, [0.0] * 6)
    with pytest.raises(ValueError, match="sensor_pose 无效"):
        plan_edit.replace_waypoint(payload, 0, [0.0] * 6, sensor_pose={"orientation": {}})
    with pytest.raises(ValueError, match="q_rad 必须为非空"):
        plan_edit.replace_waypoint(payload, 0, [])
    with pytest.raises(ValueError, match="q_rad 必须为有限数值序列"):
        plan_edit.replace_waypoint(payload, 0, [0.0, float("nan"), 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="link_frames 必须为 4×4 位姿矩阵序列"):
        plan_edit.replace_waypoint(payload, 0, [0.0] * 6, link_frames=[np.eye(3).tolist()])
    with pytest.raises(ValueError, match="当前轨迹没有轨迹点"):
        empty = copy.deepcopy(payload)
        empty["trajectory_payload"]["waypoints"] = []
        plan_edit.replace_waypoint(empty, 0, [0.0] * 6)

    assert payload == snapshot


def test_replace_keeps_non_adjacent_segments_and_derives_pose_from_frames():
    payload = _make_payload(4)
    pose = {"position_mm": [180.0, 30.0, 310.0], "orientation": {"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0}}
    chain = [np.eye(4).tolist(), _matrix_from_pose(pose).tolist()]

    updated = plan_edit.replace_waypoint(payload, 0, [0.3] * 6, link_frames=chain)
    segments = updated["trajectory_payload"]["segments"]
    assert "collision_free" not in segments[0]
    assert segments[1]["collision_free"] is True
    assert segments[1]["diagnostics"] == ["planner_checked"]
    assert (segments[1]["start_waypoint"], segments[1]["end_waypoint"]) == (1, 2)
    assert segments[2]["collision_free"] is True
    assert updated["trajectory_payload"]["waypoints"][0]["sensor_pose"]["position_mm"] == pytest.approx(
        [180.0, 30.0, 310.0]
    )
    assert updated["station_link_frames"][0][-1][0][3] == pytest.approx(180.0)
    assert updated["station_link_frames"][1] == payload["station_link_frames"][1]


def test_insert_waypoint_shifts_arrays_and_rebuilds_only_touching_segments():
    payload = _make_payload(4)
    new_q = [0.15, 0.25, -0.35, 0.15, 0.25, 0.05]
    pose = {"position_mm": [175.0, 12.0, 315.0], "orientation": {"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0}}

    updated = plan_edit.insert_waypoint(payload, 2, new_q, sensor_pose=pose)

    waypoints = updated["trajectory_payload"]["waypoints"]
    assert len(waypoints) == 5
    assert waypoints[2]["q_rad"] == new_q
    assert waypoints[2]["sensor_pose"]["position_mm"] == [175.0, 12.0, 315.0]
    assert waypoints[2]["coverage_gain"] == 0.0
    assert waypoints[2]["is_measurement"] is True
    assert waypoints[2]["cumulative_coverage"] == waypoints[1]["cumulative_coverage"]
    assert waypoints[2]["source_pose_index"] == waypoints[1]["source_pose_index"]
    assert [wp["sensor_pose"]["position_mm"] for wp in waypoints[3:]] == [
        wp["sensor_pose"]["position_mm"] for wp in payload["trajectory_payload"]["waypoints"][2:]
    ]

    assert len(updated["station_joint_angles"]) == 5
    assert updated["station_joint_angles"][2] == new_q
    assert updated["station_joint_angles"][3] == payload["station_joint_angles"][2]
    assert len(updated["station_link_frames"]) == 5
    assert updated["station_link_frames"][2][-1][0][3] == pytest.approx(175.0)
    assert updated["station_link_frames"][3] == payload["station_link_frames"][2]
    assert len(updated["coverage_payload"]["per_pose_gain"]) == 5
    assert updated["coverage_payload"]["per_pose_gain"][2] == 0.0
    assert updated["coverage_payload"]["selected_pose_indices"][2] == -1
    by_station = updated["marker_visibility"]["by_station"]
    assert len(by_station) == 5
    assert by_station[2]["visible_ids"] == []
    assert [entry["station_index"] for entry in by_station] == [0, 1, 2, 3, 4]
    assert updated["marker_visibility"]["station_count"] == 5

    segments = updated["trajectory_payload"]["segments"]
    assert len(segments) == 4
    assert segments[0]["collision_free"] is True
    assert segments[0]["start_waypoint"] == 0 and segments[0]["end_waypoint"] == 1
    assert "collision_free" not in segments[1]
    assert "collision_free" not in segments[2]
    assert segments[3]["collision_free"] is True
    assert segments[3]["start_waypoint"] == 3 and segments[3]["end_waypoint"] == 4
    assert segments[3]["diagnostics"] == ["planner_checked"]
    assert updated["trajectory_payload"]["measurement_station_count"] == 5

    # travel distances are recomputed from the new neighbour chain
    total = 0.0
    for index in range(1, 5):
        delta = np.asarray(waypoints[index]["sensor_pose"]["position_mm"]) - np.asarray(
            waypoints[index - 1]["sensor_pose"]["position_mm"]
        )
        expected = float(np.linalg.norm(delta))
        assert waypoints[index]["travel_from_prev_mm"] == pytest.approx(expected)
        total += expected
    assert waypoints[0]["travel_from_prev_mm"] == 0.0
    assert updated["trajectory_payload"]["total_travel_mm"] == pytest.approx(total)


def test_insert_waypoint_at_head_and_tail_copies_neighbour_pose():
    payload = _make_payload(3)

    at_head = plan_edit.insert_waypoint(payload, 0)
    head_waypoints = at_head["trajectory_payload"]["waypoints"]
    assert len(head_waypoints) == 4
    assert head_waypoints[0]["q_rad"] == payload["trajectory_payload"]["waypoints"][0]["q_rad"]
    assert head_waypoints[0]["sensor_pose"]["position_mm"] == pytest.approx(
        payload["trajectory_payload"]["waypoints"][0]["sensor_pose"]["position_mm"]
    )
    head_segments = at_head["trajectory_payload"]["segments"]
    assert len(head_segments) == 3
    assert "collision_free" not in head_segments[0]
    assert head_segments[1]["collision_free"] is True
    assert (head_segments[1]["start_waypoint"], head_segments[1]["end_waypoint"]) == (1, 2)
    assert head_segments[2]["collision_free"] is True
    assert (head_segments[2]["start_waypoint"], head_segments[2]["end_waypoint"]) == (2, 3)

    at_tail = plan_edit.insert_waypoint(payload, 3)
    tail_waypoints = at_tail["trajectory_payload"]["waypoints"]
    assert len(tail_waypoints) == 4
    assert tail_waypoints[-1]["q_rad"] == payload["trajectory_payload"]["waypoints"][-1]["q_rad"]
    assert tail_waypoints[-1]["sensor_pose"]["position_mm"] == pytest.approx(
        payload["trajectory_payload"]["waypoints"][-1]["sensor_pose"]["position_mm"]
    )
    tail_segments = at_tail["trajectory_payload"]["segments"]
    assert tail_segments[0]["collision_free"] is True
    assert tail_segments[1]["collision_free"] is True
    assert "collision_free" not in tail_segments[2]

    with pytest.raises(ValueError, match="轨迹点索引越界"):
        plan_edit.insert_waypoint(payload, 4)
    with pytest.raises(ValueError, match="轨迹点索引越界"):
        plan_edit.insert_waypoint(payload, -1)


def test_insert_waypoint_without_pose_raises_when_neighbour_has_none():
    payload = _make_payload(2)
    for waypoint in payload["trajectory_payload"]["waypoints"]:
        waypoint.pop("sensor_pose", None)
    payload["station_link_frames"] = []
    with pytest.raises(ValueError, match="插入轨迹点缺少传感器位姿"):
        plan_edit.insert_waypoint(payload, 0, [0.1] * 6)


def test_remove_waypoint_first_middle_last_and_guards():
    payload = _make_payload(4)
    old_positions = [
        wp["sensor_pose"]["position_mm"] for wp in payload["trajectory_payload"]["waypoints"]
    ]

    middle = plan_edit.remove_waypoint(payload, 1)
    waypoints = middle["trajectory_payload"]["waypoints"]
    assert len(waypoints) == 3
    assert [wp["sensor_pose"]["position_mm"] for wp in waypoints] == [
        old_positions[0],
        old_positions[2],
        old_positions[3],
    ]
    segments = middle["trajectory_payload"]["segments"]
    assert len(segments) == 2
    assert "collision_free" not in segments[0], "the bridge segment has no collision claim"
    assert "本地编辑" in segments[0]["diagnostics"][0]
    assert segments[1]["collision_free"] is True
    assert segments[1]["diagnostics"] == ["planner_checked"]
    assert (segments[1]["start_waypoint"], segments[1]["end_waypoint"]) == (1, 2)
    assert middle["station_joint_angles"][1] == payload["station_joint_angles"][2]
    assert middle["station_link_frames"][1] == payload["station_link_frames"][2]
    assert len(middle["coverage_payload"]["per_pose_gain"]) == 3
    assert middle["marker_visibility"]["by_station"][1]["station_index"] == 1
    assert middle["trajectory_payload"]["measurement_station_count"] == 3
    assert middle["trajectory_payload"]["local_edit"]["last_operation"] == "remove"

    first = plan_edit.remove_waypoint(payload, 0)
    first_segments = first["trajectory_payload"]["segments"]
    assert len(first_segments) == 2
    assert first_segments[0]["collision_free"] is True
    assert first_segments[1]["collision_free"] is True
    assert [wp["sensor_pose"]["position_mm"] for wp in first["trajectory_payload"]["waypoints"]] == old_positions[1:]

    last = plan_edit.remove_waypoint(payload, 3)
    last_segments = last["trajectory_payload"]["segments"]
    assert len(last_segments) == 2
    assert last_segments[0]["collision_free"] is True
    assert last_segments[1]["collision_free"] is True
    assert [wp["sensor_pose"]["position_mm"] for wp in last["trajectory_payload"]["waypoints"]] == old_positions[:3]

    with pytest.raises(ValueError, match="轨迹点索引越界"):
        plan_edit.remove_waypoint(payload, 4)
    with pytest.raises(ValueError, match="规划载荷必须是映射类型"):
        plan_edit.remove_waypoint(None, 0)  # type: ignore[arg-type]

    two = plan_edit.remove_waypoint(payload, 0)
    two = plan_edit.remove_waypoint(two, 0)
    two = plan_edit.remove_waypoint(two, 0)
    assert len(two["trajectory_payload"]["waypoints"]) == 1
    with pytest.raises(ValueError, match="至少保留一个轨迹点"):
        plan_edit.remove_waypoint(two, 0)


def test_timeline_rebuild_uses_exact_waypoint_arrival_frames():
    payload = _make_payload(3)
    pose = {"position_mm": [150.0, 30.0, 340.0], "orientation": {"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0}}
    new_q = [0.25, 0.1, -0.2, 0.1, 0.2, 0.0]
    updated = plan_edit.replace_waypoint(payload, 1, new_q, sensor_pose=pose)

    timeline = updated["simulation_timeline"]
    frames = timeline["frames"]
    times = timeline["sample_times_s"]
    expected_frames = 1 + 2 * plan_edit.FRAMES_PER_SEGMENT
    assert len(frames) == expected_frames == timeline["frame_count"]
    assert len(times) == expected_frames
    assert times[0] == 0.0 and times[-1] == pytest.approx(1.0)
    assert all(later > earlier for earlier, later in zip(times, times[1:]))
    assert timeline["time_basis"] == "normalized"
    assert timeline["proof_status"] == "local_edit"
    assert timeline["total_time_s"] == pytest.approx(1.0)
    assert timeline["parity"] == "not_evaluated"
    assert timeline["timeline_digest"].startswith("sha256:")
    assert timeline["timeline_digest"] != "sha256:old"

    waypoints = updated["trajectory_payload"]["waypoints"]
    assert frames[0]["waypoint_index"] == 0
    assert frames[0]["q_rad"] == waypoints[0]["q_rad"]
    assert frames[0]["sensor_pose"]["position_mm"] == pytest.approx(waypoints[0]["sensor_pose"]["position_mm"])
    for station in range(1, 3):
        arrival = frames[station * plan_edit.FRAMES_PER_SEGMENT]
        assert arrival["waypoint_index"] == station
        assert arrival["q_rad"] == waypoints[station]["q_rad"]
        assert arrival["sensor_pose"]["position_mm"] == pytest.approx(
            waypoints[station]["sensor_pose"]["position_mm"]
        )
        assert arrival["sensor_pose_status"] == "local_edit"
        assert arrival["evidence"]["proof"] == "local_edit"
        assert arrival["collision_source"] == "not_evaluated"
    last = frames[-1]
    assert last["waypoint_index"] == 2
    assert last["link_frames"][-1][0][3] == pytest.approx(
        waypoints[2]["sensor_pose"]["position_mm"][0]
    )
    assert last["link_frames"][-1][1][3] == pytest.approx(
        waypoints[2]["sensor_pose"]["position_mm"][1]
    )
    assert updated["simulation"]["timeline"]["timeline_digest"] == timeline["timeline_digest"]
    assert updated["simulation"]["frame_count"] == expected_frames

    # removing the head keeps the rebuilt-timeline invariants and bumps revision
    trimmed = plan_edit.remove_waypoint(updated, 0)
    trimmed_frames = trimmed["simulation_timeline"]["frames"]
    assert len(trimmed_frames) == 1 + plan_edit.FRAMES_PER_SEGMENT == 9
    assert trimmed["trajectory_payload"]["local_edit"]["revision"] == 2
    assert trimmed_frames[0]["waypoint_index"] == 0
    assert trimmed_frames[0]["q_rad"] == new_q
    assert trimmed_frames[-1]["waypoint_index"] == 1


def test_single_waypoint_edit_has_two_frame_timeline_and_view_model_accepts_it():
    payload = _make_payload(2)
    single = plan_edit.remove_waypoint(payload, 1)
    timeline = single["simulation_timeline"]
    assert timeline["frame_count"] == 2
    assert timeline["sample_times_s"] == [0.0, 1.0]
    assert [frame["waypoint_index"] for frame in timeline["frames"]] == [0, 0]
    assert timeline["frames"][0]["sensor_pose"]["position_mm"] == pytest.approx(
        single["trajectory_payload"]["waypoints"][0]["sensor_pose"]["position_mm"]
    )
    assert timeline["timeline_digest"].startswith("sha256:")

    times, waypoint_times, basis = timeline_from_payload(single)
    assert times == (0.0, 1.0)
    assert waypoint_times == (0.0,)
    assert basis == "normalized"

    vm = StudioViewModel()
    vm.seed_plan(single)
    assert vm.simulation is not None
    assert vm.simulation.sample_times == (0.0, 1.0)
    assert vm.dispatch("simulation", command="seek_time", value=1.0) in (True, False)
    assert vm.simulation.cursor.time_s == pytest.approx(1.0)


def test_view_model_seed_after_edit_steps_waypoints_from_frame_stamps():
    payload = _make_payload(3)
    updated = plan_edit.replace_waypoint(
        payload,
        1,
        [0.3] * 6,
        sensor_pose={"position_mm": [160.0, 20.0, 330.0], "orientation": {"qw": 1.0}},
    )
    vm = StudioViewModel()
    vm.seed_plan(updated)
    assert vm.simulation is not None
    assert len(vm.simulation.sample_times) == 17
    assert vm.simulation.waypoint_times == pytest.approx(
        (0.0, 0.5, 1.0)
    ), "arrival frames 0 / 8 / 16 map onto 0 / 0.5 / 1.0 s"
    assert "local_edit_unverified" in (updated["simulation"]["warnings"] or [])


def test_edit_builds_reproducible_bundle_with_new_digests():
    payload = _make_payload(3)
    original_bundle = build_plan_bundle(payload)
    edited = plan_edit.insert_waypoint(
        payload,
        2,
        [0.2, 0.1, -0.2, 0.1, 0.1, 0.0],
        sensor_pose={"position_mm": [170.0, 15.0, 325.0], "orientation": {"qw": 1.0}},
    )
    edited_bundle = build_plan_bundle(edited)

    assert edited_bundle["digest"] != original_bundle["digest"]
    assert edited_bundle["station_count"] == 4
    assert edited_bundle["timeline_digest"] == edited["simulation_timeline"]["timeline_digest"]
    assert edited_bundle["timeline_digest"] != original_bundle["timeline_digest"]

    reproduced_payload, summary = reproduce_plan_bundle(edited_bundle)
    assert summary["reproduced"] is True
    assert summary["station_count"] == 4
    assert summary["frame_count"] == 1 + 3 * plan_edit.FRAMES_PER_SEGMENT
    assert summary["timeline_digest"] == edited_bundle["timeline_digest"]
    assert len(reproduced_payload["trajectory_payload"]["waypoints"]) == 4

    original_payload, original_summary = reproduce_plan_bundle(original_bundle)
    assert original_summary["station_count"] == 3
    assert original_payload["export_gate"]["allowed"] is True


def test_real_kernel_bundle_roundtrip_after_local_edit():
    if not REAL_BUNDLE.exists():
        pytest.skip("real plan_bundle.json not present (results/ is not tracked)")
    bundle = load_plan_bundle(REAL_BUNDLE)
    payload, summary = reproduce_plan_bundle(bundle)
    original_count = int(summary["station_count"])
    assert original_count >= 2

    inserted = plan_edit.insert_waypoint(payload, 1)
    assert len(inserted["trajectory_payload"]["waypoints"]) == original_count + 1
    assert inserted["export_gate"]["allowed"] is False
    assert inserted["simulation"]["status"] == "not_evaluated"
    inserted_bundle = build_plan_bundle(inserted)
    inserted_payload, inserted_summary = reproduce_plan_bundle(inserted_bundle)
    assert inserted_summary["reproduced"] is True
    assert inserted_summary["station_count"] == original_count + 1
    assert inserted_summary["timeline_digest"] == inserted["simulation_timeline"]["timeline_digest"]
    assert len(inserted_payload["station_link_frames"]) == original_count + 1

    removed = plan_edit.remove_waypoint(inserted, 1)
    assert len(removed["trajectory_payload"]["waypoints"]) == original_count
    removed_payload, removed_summary = reproduce_plan_bundle(build_plan_bundle(removed))
    assert removed_summary["station_count"] == original_count
    assert int(removed_payload["trajectory_payload"]["measurement_station_count"]) == original_count


# ---------------------------------------------------------------------------
# Recording fake DearPyGui for the Studio widget layer
# ---------------------------------------------------------------------------
class _TrajectoryDpg:
    mvMouseButton_Left = 0
    mvMouseButton_Right = 1

    def __init__(self, pointer: Optional[Tuple[float, float]] = (180.0, 260.0)):
        self.values: Dict[str, Any] = {}
        self.config: Dict[str, Dict[str, Any]] = {}
        self.callbacks: Dict[str, Any] = {}
        self.menu_items: List[Tuple[str, Any]] = []
        self.windows: Dict[str, Dict[str, Any]] = {}
        self.registries: Dict[str, List[Dict[str, Any]]] = {}
        self.bindings: Dict[str, str] = {}
        self.themes: List[Tuple[Any, str]] = []
        self.fonts: List[Tuple[Any, str]] = []
        self.deleted: List[Tuple[Any, bool]] = []
        self.tips: Dict[Any, str] = {}
        self.separators = 0
        self._menu_separators = 0
        self._pointer = pointer
        self._items: set = set()
        self._parents: Dict[str, str] = {}
        self._children: Dict[str, List[str]] = {}
        self._stack: List[Optional[str]] = []
        self._tip_stack: List[Any] = []
        self._auto = 0

    # -- containers ------------------------------------------------------
    def _new_tag(self, tag: Any) -> str:
        if tag is None or tag == 0:
            self._auto += 1
            return f"__auto_{self._auto}"
        return str(tag)

    def _touch(self, _tag: Any = None, **kwargs: Any) -> str:
        kw_tag = kwargs.pop("tag", None)
        name = self._new_tag(kw_tag if kw_tag is not None else _tag)
        self._items.add(name)
        cfg = self.config.setdefault(name, {})
        for key, value in kwargs.items():
            cfg[key] = value
        if "default_value" in kwargs:
            self.values.setdefault(name, kwargs["default_value"])
        return name

    @contextlib.contextmanager
    def _container(self, kind: str, **kwargs: Any):
        tag = self._new_tag(kwargs.get("tag"))
        parent = kwargs.get("parent")
        if not parent and self._stack:
            parent = self._stack[-1]
        self._touch(tag, **kwargs)
        if kind != "tooltip" and parent:
            self._parents[tag] = str(parent)
            self._children.setdefault(str(parent), []).append(tag)
        self._stack.append(tag)
        try:
            yield tag
        finally:
            self._stack.pop()

    def window(self, **kwargs: Any):
        tag = self._new_tag(kwargs.get("tag"))
        self.windows[tag] = dict(kwargs)
        return self._container("window", **kwargs)

    def group(self, **kwargs: Any):
        return self._container("group", **kwargs)

    def child_window(self, **kwargs: Any):
        return self._container("child_window", **kwargs)

    def file_dialog(self, **kwargs: Any):
        return self._container("file_dialog", **kwargs)

    @contextlib.contextmanager
    def tooltip(self, item: Any, **kwargs: Any):
        self._tip_stack.append(item)
        try:
            yield item
        finally:
            self._tip_stack.pop()

    # -- widgets ---------------------------------------------------------
    def _add(self, tag: Any = None, callback: Any = None, **kwargs: Any) -> str:
        name = self._touch(tag, **kwargs)
        if self._stack and self._stack[-1]:
            parent = self._stack[-1]
            self._parents[name] = parent
            self._children.setdefault(parent, []).append(name)
        if callback is not None:
            self.callbacks[name] = callback
        return name

    def add_text(self, text: str = "", tag: Any = None, **kwargs: Any) -> str:
        if self._tip_stack:
            self.tips[self._tip_stack[-1]] = str(text)
        return self._add(tag, None, label=text, **kwargs)

    def add_button(self, *, label: str = "", tag: Any = None, callback: Any = None, **kwargs: Any) -> str:
        return self._add(tag, callback, label=label, **kwargs)

    def add_selectable(
        self,
        *,
        label: str = "",
        tag: Any = None,
        callback: Any = None,
        default_value: bool = False,
        **kwargs: Any,
    ) -> str:
        return self._add(tag, callback, label=label, default_value=default_value, **kwargs)

    def add_input_text(
        self,
        *,
        tag: Any = None,
        callback: Any = None,
        default_value: str = "",
        **kwargs: Any,
    ) -> str:
        return self._add(tag, callback, default_value=default_value, **kwargs)

    def add_input_float(
        self,
        *,
        tag: Any = None,
        callback: Any = None,
        default_value: float = 0.0,
        **kwargs: Any,
    ) -> str:
        return self._add(tag, callback, default_value=default_value, **kwargs)

    def add_input_int(
        self,
        *,
        tag: Any = None,
        callback: Any = None,
        default_value: int = 0,
        **kwargs: Any,
    ) -> str:
        return self._add(tag, callback, default_value=default_value, **kwargs)

    def add_checkbox(
        self,
        *,
        tag: Any = None,
        callback: Any = None,
        default_value: bool = False,
        **kwargs: Any,
    ) -> str:
        return self._add(tag, callback, default_value=default_value, **kwargs)

    def add_combo(
        self,
        *,
        tag: Any = None,
        callback: Any = None,
        default_value: str = "",
        **kwargs: Any,
    ) -> str:
        return self._add(tag, callback, default_value=default_value, **kwargs)

    def add_slider_float(
        self,
        *,
        tag: Any = None,
        callback: Any = None,
        default_value: float = 0.0,
        **kwargs: Any,
    ) -> str:
        return self._add(tag, callback, default_value=default_value, **kwargs)

    def add_spacer(self, **kwargs: Any) -> str:
        return self._touch(kwargs.get("tag"), **kwargs)

    def add_separator(self, **kwargs: Any) -> str:
        self.separators += 1
        if self._stack and self._stack[-1] == "tp_context_menu":
            self._menu_separators += 1
        return self._touch(kwargs.get("tag"), **kwargs)

    def add_file_extension(self, extension: str, **kwargs: Any) -> str:
        return self._touch(None, label=extension, **kwargs)

    def add_menu_item(self, *, label: str = "", callback: Any = None, tag: Any = None, **kwargs: Any) -> str:
        name = self._add(tag, callback, label=label, **kwargs)
        self.menu_items.append((label, callback))
        return name

    # -- handler registries / bindings ------------------------------------
    def add_item_handler_registry(self, *, tag: Any = None, **kwargs: Any) -> str:
        name = self._touch(tag, **kwargs)
        self.registries[name] = []
        return name

    def add_item_clicked_handler(
        self,
        button: int = -1,
        *,
        parent: Any = None,
        callback: Any = None,
        user_data: Any = None,
        **kwargs: Any,
    ) -> str:
        self.registries.setdefault(str(parent), []).append(
            {"type": "clicked", "button": button, "callback": callback, "user_data": user_data}
        )
        return f"__handler_{len(self.registries[str(parent)])}"

    def add_item_double_clicked_handler(
        self,
        button: int = -1,
        *,
        parent: Any = None,
        callback: Any = None,
        user_data: Any = None,
        **kwargs: Any,
    ) -> str:
        self.registries.setdefault(str(parent), []).append(
            {"type": "double_clicked", "button": button, "callback": callback, "user_data": user_data}
        )
        return f"__handler_{len(self.registries[str(parent)])}"

    def bind_item_handler_registry(self, item: Any, registry: Any, **kwargs: Any) -> None:
        self.bindings[str(item)] = str(registry)

    def bind_item_theme(self, item: Any, theme: str) -> None:
        self.themes.append((str(item), str(theme)))

    def bind_item_font(self, item: Any, font: str) -> None:
        self.fonts.append((str(item), str(font)))

    # -- values / existence / deletion ------------------------------------
    def set_value(self, tag: Any, value: Any) -> None:
        self.values[str(tag)] = value

    def get_value(self, tag: Any) -> Any:
        return self.values.get(str(tag))

    def configure_item(self, tag: Any, **kwargs: Any) -> None:
        self.config.setdefault(str(tag), {}).update(kwargs)

    def does_item_exist(self, tag: Any) -> bool:
        return str(tag) in self._items

    def _descendants(self, tag: str) -> List[str]:
        found: List[str] = []
        for child in self._children.get(tag, []):
            found.append(child)
            found.extend(self._descendants(child))
        return found

    def delete_item(self, item: Any, *, children_only: bool = False, **kwargs: Any) -> None:
        name = str(item)
        self.deleted.append((item, children_only))
        victims = self._descendants(name) if children_only else [name] + self._descendants(name)
        for tag in victims:
            self._items.discard(tag)
            self._children.pop(tag, None)
            self._parents.pop(tag, None)
            self.config.pop(tag, None)
            self.callbacks.pop(tag, None)
            self.bindings.pop(tag, None)
            self.values.pop(tag, None)
            self.registries.pop(tag, None)
        if children_only:
            self._children[name] = []

    def get_mouse_pos(self, local: bool = False) -> Tuple[float, float]:
        if self._pointer is None:
            raise RuntimeError("pointer unavailable")
        return self._pointer

    # -- helpers for assertions --------------------------------------------
    def handler(self, item_tag: str, kind: str) -> Dict[str, Any]:
        registry = self.bindings[item_tag]
        for entry in self.registries[registry]:
            if entry["type"] == kind:
                return entry
        raise AssertionError(f"no {kind} handler bound to {item_tag}")

    def menu_callback(self, label: str) -> Any:
        for item_label, callback in self.menu_items:
            if item_label == label:
                return callback
        raise AssertionError(f"menu item {label!r} not created")


# ---------------------------------------------------------------------------
# Workspace fixtures
# ---------------------------------------------------------------------------
def _new_workspace(
    *,
    with_urdf: bool = False,
    payload: Optional[Dict[str, Any]] = None,
    seed_vm: bool = False,
    stub_refresh: bool = True,
) -> Any:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _TrajectoryDpg()
    kin: Optional[robot_kinematics.RobotKinematics] = None
    if with_urdf:
        kin = _demo_kinematics()
    ws._robot_kin = kin
    ws.payload = copy.deepcopy(payload) if payload is not None else _make_payload(3, kin=kin, qs=DEMO_QS)
    ws.state = studio_state.StudioState()
    ws._replans = 0
    ws._scene_dirty = False
    ws._score_final_dirty = False
    ws._status_hint = ""
    ws._previews_dirty = False
    ws._previews_pending = []
    ws._scene_signature_cache = None
    ws._timeline_frame = None
    ws._vm_cursor_key = None
    ws._vm_last_hud = None
    ws._vm_pending = None
    ws._vm_last_tick = 0.0
    ws._vm_scrub_until = 0.0
    ws._tp_selected = None
    ws._tp_expanded = True
    ws._tp_menu_index = None
    ws._tp_menu_request = False
    ws._tp_edit_index = None
    ws._tp_registries = []
    ws._tp_rows = 0
    ws._tp_row_labels = []
    ws._tree_name_width = 200
    ws._tree_filter_text = ""
    ws._tree_collapsed_groups = set()
    ws._refresh_calls = 0
    ws._preview_calls = 0
    ws._scan_resets = 0
    ws._log_entries = []
    ws._joint_slider_rows = 6
    if with_urdf and kin is not None:
        ws.state.joint_limits = [[joint.lower_rad, joint.upper_rad] for joint in kin.joints]
        ws.state.joint_angles = list(DEMO_QS[0])
        # Widgets the real kinematics panel creates up front; _sync_kinematics
        # mirrors into them whenever does_item_exist() says they are present.
        for joint_index in range(kin.dof):
            ws.dpg._touch(f"kin_angle_{joint_index}")
            ws.dpg._touch(f"kin_joint_{joint_index}")
            ws.dpg._touch(f"kin_value_{joint_index}")
        ws.dpg._touch("kin_tcp_pos")
        ws.dpg._touch("kin_tcp_rpy")
    ws.state.station_count = len(ws.payload.get("trajectory_payload", {}).get("waypoints") or [])
    ws.state.station_index = 0 if ws.state.station_count > 0 else -1

    if seed_vm:
        vm = StudioViewModel()
        vm.seed_plan(ws.payload)
        ws.view_model = vm

    def _refresh():
        ws._refresh_calls += 1

    def _previews():
        ws._previews_dirty = True
        ws._preview_calls += 1

    def _reset_scan():
        ws._scan_resets += 1

    def _log(level, message, source=""):
        ws._log_entries.append((level, message, source))

    ws._queue_previews = _previews
    ws._reset_scan_overlay = _reset_scan
    ws._log_event = _log
    if stub_refresh:
        ws._refresh_labels = _refresh
    return ws


def _make_workspace(**kwargs: Any) -> Any:
    with_tree = kwargs.pop("with_tree", True)
    ws = _new_workspace(**kwargs)
    if with_tree:
        ws._build_tree_panel(width=340, height=700)
        ws._build_trajectory_popups()
        ws._rebuild_trajectory_tree()
    return ws


def _poison_export(ws: Any) -> None:
    def _fail(*_args: Any, **_kwargs: Any):
        raise AssertionError("a local trajectory edit must not auto-export a bundle")

    ws._export_plan_bundle_now = _fail


# ---------------------------------------------------------------------------
# Studio: tree branch, rows, selection, toggle
# ---------------------------------------------------------------------------
def test_tree_branch_builds_expandable_parent_and_position_rows():
    ws = _make_workspace()
    dpg = ws.dpg
    for tag in (
        "tree_tp_branch",
        "tree_tp_parent_row",
        "tree_tp_expand",
        "tree_tp_title",
        "tree_tp_rows",
    ):
        assert dpg.does_item_exist(tag), tag
    assert dpg.config["tree_tp_rows"]["show"] is True
    assert dpg.config["tree_tp_title"]["label"] == "轨迹点 · 3"
    assert dpg.config["tree_tp_expand"]["label"] == studio_ui.TREE_CHEVRON_OPEN
    assert ws._tp_rows == 3
    assert len(ws._tp_registries) == 3
    positions = ws._trajectory_point_positions()
    assert positions == [(100.0, 0.0, 300.0), (140.0, 5.0, 310.0), (180.0, 10.0, 320.0)]

    for index, point in enumerate(positions):
        select_tag = f"tree_tp_sel_{index}"
        assert dpg.does_item_exist(select_tag)
        expected_label = f"P{index + 1:02d} ({point[0]:.0f}, {point[1]:.0f}, {point[2]:.0f})"
        assert dpg.config[select_tag]["label"] == expected_label
        assert ws._tp_row_labels[index] == expected_label
        assert dpg._parents[f"tree_tp_row_{index}"] == "tree_tp_rows"
        assert dpg._parents[select_tag] == f"tree_tp_row_{index}"
        assert dpg.bindings[select_tag] == f"tree_tp_registry_{index}"
        click = dpg.handler(select_tag, "clicked")
        double = dpg.handler(select_tag, "double_clicked")
        assert click["button"] == dpg.mvMouseButton_Right
        assert double["button"] == dpg.mvMouseButton_Left
        assert click["user_data"] == index and double["user_data"] == index
        assert select_tag in dpg.callbacks
        tip = dpg.tips[select_tag]
        assert f"轨迹点 P{index + 1:02d} / 3" in tip
        assert "传感器位置 (mm)" in tip
        assert "来源位姿 #" in tip
        assert "双击" in tip and "右键" in tip

    # first row is highlighted because station 0 is the active station
    assert dpg.values["tree_tp_sel_0"] is True
    assert dpg.values["tree_tp_sel_1"] is False
    assert dpg.config["tree_tp_row_0"]["horizontal"] is True
    assert dpg.config["tree_tp_elbow_2"]["label"] == studio_ui.TREE_BRANCH_LAST
    assert dpg.config["tree_tp_elbow_0"]["label"] == studio_ui.TREE_BRANCH
    themes = dict(dpg.themes)
    assert themes["tree_tp_sel_0"] == "studio_theme_tree_selected"
    assert themes["tree_tp_sel_1"] == "studio_theme_section"


def test_tree_toggle_and_expand_collapse_all_drive_trajectory_rows():
    ws = _make_workspace()
    dpg = ws.dpg

    ws._toggle_trajectory_tree()
    assert ws._tp_expanded is False
    assert dpg.config["tree_tp_rows"]["show"] is False
    assert dpg.config["tree_tp_expand"]["label"] == studio_ui.TREE_CHEVRON_CLOSED

    ws._toggle_trajectory_tree()
    assert ws._tp_expanded is True
    assert dpg.config["tree_tp_rows"]["show"] is True
    assert dpg.config["tree_tp_expand"]["label"] == studio_ui.TREE_CHEVRON_OPEN

    dpg.callbacks["tree_tp_title"](None, None, None)
    assert ws._tp_expanded is False

    ws._set_all_tree_groups(False)
    assert ws._tp_expanded is False
    assert dpg.config["tree_tp_rows"]["show"] is False
    ws._set_all_tree_groups(True)
    assert ws._tp_expanded is True
    assert dpg.config["tree_tp_rows"]["show"] is True
    assert dpg.config["tree_tp_expand"]["label"] == studio_ui.TREE_CHEVRON_OPEN


def test_single_click_selects_row_without_moving_scene():
    ws = _make_workspace()
    dpg = ws.dpg
    dpg.callbacks["tree_tp_sel_1"](None, None, 1)

    assert ws._tp_selected == 1
    assert dpg.values["tree_tp_sel_1"] is True
    assert dpg.values["tree_tp_sel_0"] is False
    assert dpg.values["tree_tp_sel_2"] is False
    themes = dict(dpg.themes)
    assert themes["tree_tp_sel_1"] == "studio_theme_tree_selected"
    assert themes["tree_tp_sel_0"] == "studio_theme_section"
    assert dpg.values["tree_selected_text"] == "选中：轨迹点 P02 (140.0, 5.0, 310.0) mm"
    assert "已选中轨迹点 P02" in ws._status_hint
    assert "双击" in ws._status_hint and "右键" in ws._status_hint
    assert ws._scene_dirty is False
    assert ws.state.station_index == 0, "selection alone does not move the station"
    assert ws._refresh_calls >= 1


def test_trajectory_tree_rebuild_replaces_rows_after_edit_and_keeps_selection():
    ws = _make_workspace()
    dpg = ws.dpg
    original_registries = list(ws._tp_registries)

    ws.payload["trajectory_payload"]["waypoints"].pop(2)
    ws.payload["station_link_frames"].pop(2)
    ws.payload["station_joint_angles"].pop(2)
    ws._rebuild_trajectory_tree()

    assert all((tag, False) in dpg.deleted for tag in original_registries)
    assert ("tree_tp_rows", True) in dpg.deleted
    assert not dpg.does_item_exist("tree_tp_sel_2")
    assert dpg.does_item_exist("tree_tp_sel_0") and dpg.does_item_exist("tree_tp_sel_1")
    assert "tree_tp_sel_2" not in dpg.bindings
    assert ws._tp_rows == 2
    assert len(ws._tp_registries) == 2
    assert dpg.config["tree_tp_title"]["label"] == "轨迹点 · 2"
    assert dpg.bindings["tree_tp_sel_1"] == "tree_tp_registry_1"
    assert ws._tp_selected == 0


# ---------------------------------------------------------------------------
# Studio: right-click context menu + double-click jump
# ---------------------------------------------------------------------------
def test_right_click_opens_popup_at_pointer_and_menu_action_queues():
    ws = _make_workspace()
    dpg = ws.dpg
    dpg._pointer = (321.0, 123.0)
    _poison_export(ws)
    handler = dpg.handler("tree_tp_sel_1", "clicked")
    handler["callback"](None, None, handler["user_data"])

    assert ws._tp_selected == 1
    assert ws._tp_menu_index == 1
    assert ws._tp_menu_request is True
    assert "请选择右键菜单中的操作" in ws._status_hint
    assert dpg.values["tree_tp_sel_1"] is True

    ws._pump_trajectory_menu()
    assert ws._tp_menu_request is False
    assert dpg.config["tp_context_menu"]["show"] is True
    assert dpg.config["tp_context_menu"]["pos"] == (321, 123)

    labels = [label for label, _callback in dpg.menu_items]
    assert labels == [
        "跳转到此轨迹点",
        "更新为当前位姿",
        "编辑位置…",
        "在此点之前插入当前位姿",
        "在此点之后插入当前位姿",
        "删除此轨迹点",
    ]
    assert ws.dpg._menu_separators == 2
    assert dpg.windows["tp_context_menu"]["popup"] is True
    assert dpg.windows["tp_context_menu"]["show"] is False
    assert dpg.windows["tp_edit_window"]["show"] is False
    for tag in ("tp_edit_x", "tp_edit_y", "tp_edit_z", "tp_edit_status", "tp_edit_apply_btn", "tp_edit_cancel_btn"):
        assert dpg.does_item_exist(tag), tag

    dpg.menu_callback("删除此轨迹点")(None, None, None)
    assert dpg.config["tp_context_menu"]["show"] is False
    assert ws._pending_commands[-1] == "tp_delete:1"

    ws._pump_commands()

    assert len(ws.payload["trajectory_payload"]["waypoints"]) == 2
    assert ws.state.station_count == 2
    assert ws.state.station_index == 1
    assert ws._tp_selected == 1
    assert ws._tp_rows == 2
    assert dpg.config["tree_tp_title"]["label"] == "轨迹点 · 2"
    assert not dpg.does_item_exist("tree_tp_sel_2")
    assert ws._scene_dirty is True
    assert ws._score_final_dirty is True
    assert ws._preview_calls >= 1
    assert ws._scan_resets == 1
    assert ws._status_hint == "已删除轨迹点 P02（本地编辑：未经规划器碰撞 / 覆盖 / 仿真校验）"
    assert ws.payload["export_gate"]["allowed"] is False
    assert ws.payload["simulation"]["status"] == "not_evaluated"
    assert ws.payload["trajectory_payload"]["local_edit"]["revision"] == 1
    assert ws.view_model is not None
    assert ws.view_model.simulation is not None
    assert len(ws.view_model.simulation.frames) == 1 + plan_edit.FRAMES_PER_SEGMENT


def test_pump_trajectory_menu_is_safe_without_popup_or_pointer():
    ws = _make_workspace(with_tree=False)
    ws._tp_menu_request = True
    ws._tp_menu_index = 0
    ws._pump_trajectory_menu()
    assert ws._tp_menu_request is False

    ws = _make_workspace()
    ws.dpg._pointer = None
    ws._tp_menu_index = 0
    ws._tp_menu_request = True
    ws._pump_trajectory_menu()
    assert ws._tp_menu_request is False
    assert ws.dpg.config["tp_context_menu"]["show"] is False, "no pointer, no popup"


def test_double_click_jumps_station_timeline_selection_and_previews():
    ws = _make_workspace(seed_vm=True)
    dpg = ws.dpg
    assert ws.view_model.simulation is not None
    ws.state.station_count = 1  # stale count must be repaired before clamping
    handler = dpg.handler("tree_tp_sel_2", "double_clicked")
    handler["callback"](None, None, handler["user_data"])

    assert ws._pending_commands == ["tp_jump:2"]
    ws._pump_commands()

    assert ws.state.station_index == 2
    assert ws.state.station_count == 3
    assert ws._tp_selected == 2
    assert dpg.values["tree_tp_sel_2"] is True
    assert dpg.values["tree_tp_sel_0"] is False
    assert dpg.values["tree_selected_text"] == "选中：轨迹点 P03 (180.0, 10.0, 320.0) mm"
    assert ws._scene_dirty is True
    assert ws._preview_calls >= 1
    assert ws._status_hint == "已定位到轨迹点 P03"
    assert ws.view_model.simulation.cursor.time_s == pytest.approx(1.0)


def test_double_click_jump_with_urdf_poses_teaching_model():
    ws = _make_workspace(with_urdf=True, seed_vm=True)
    ws._handle_trajectory_command("tp_jump:1")
    assert ws.state.station_index == 1
    assert ws.state.joint_angles == pytest.approx(list(DEMO_QS[1]), abs=1e-6)
    assert ws.dpg.values["kin_angle_0"] == f"{math.degrees(DEMO_QS[1][0]):.1f}°"
    assert ws._tp_selected == 1
    assert ws.view_model.simulation.cursor.time_s == pytest.approx(0.5)


def test_jump_to_missing_point_reports_warning_and_changes_nothing():
    ws = _make_workspace()
    ws._handle_trajectory_command("tp_jump:9")
    assert "轨迹点不存在：无法跳转" in ws._status_hint
    assert ws.state.station_index == 0
    assert any(level == "WARN" and "无法跳转" in message for level, message, _src in ws._log_entries)
    ws._handle_trajectory_command("tp_bogus:0")
    assert "未知的轨迹点命令：tp_bogus:0" in ws._status_hint


# ---------------------------------------------------------------------------
# Studio: local edits from the context menu / edit window
# ---------------------------------------------------------------------------
def test_update_current_and_insert_use_current_pose_snapshot():
    ws = _make_workspace(with_urdf=True, seed_vm=True)
    dpg = ws.dpg
    _poison_export(ws)
    ws.state.joint_angles = list(DEMO_QS[1])
    current_position = _sensor_position_for(ws._robot_kin, DEMO_QS[1])

    ws._handle_trajectory_command("tp_update_current:0")

    waypoints = ws.payload["trajectory_payload"]["waypoints"]
    assert len(waypoints) == 3
    assert waypoints[0]["q_rad"] == pytest.approx(list(DEMO_QS[1]))
    assert waypoints[0]["sensor_pose"]["position_mm"] == pytest.approx(current_position, abs=1e-3)
    assert ws.state.station_index == 0
    assert ws.state.joint_angles == pytest.approx(list(DEMO_QS[1]), abs=1e-6)
    assert ws._tp_selected == 0
    assert ws._status_hint == "已用当前位姿更新轨迹点 P01（本地编辑：未经规划器碰撞 / 覆盖 / 仿真校验）"
    assert dpg.config["tree_tp_sel_0"]["label"].startswith("P01 (")
    assert ws.payload["trajectory_payload"]["local_edit"]["revision"] == 1
    assert ws.payload["export_gate"]["allowed"] is False

    ws._handle_trajectory_command("tp_insert_after:2")
    waypoints = ws.payload["trajectory_payload"]["waypoints"]
    assert len(waypoints) == 4
    assert waypoints[3]["q_rad"] == pytest.approx(list(DEMO_QS[1]))
    assert waypoints[3]["sensor_pose"]["position_mm"] == pytest.approx(current_position, abs=1e-3)
    assert ws.state.station_count == 4
    assert ws.state.station_index == 3
    assert ws._tp_selected == 3
    assert ws._tp_rows == 4
    assert dpg.config["tree_tp_title"]["label"] == "轨迹点 · 4"
    assert ws._status_hint == "已在轨迹点 P03 之后插入当前位姿（本地编辑：未经规划器碰撞 / 覆盖 / 仿真校验）"
    assert ws.payload["trajectory_payload"]["local_edit"]["revision"] == 2
    assert dpg.does_item_exist("tree_tp_sel_3")

    ws._handle_trajectory_command("tp_insert_before:0")
    waypoints = ws.payload["trajectory_payload"]["waypoints"]
    assert len(waypoints) == 5
    assert waypoints[0]["sensor_pose"]["position_mm"] == pytest.approx(current_position, abs=1e-3)
    assert ws._status_hint == "已在轨迹点 P01 之前插入当前位姿（本地编辑：未经规划器碰撞 / 覆盖 / 仿真校验）"
    assert ws.state.station_count == 5
    assert ws._tp_rows == 5
    assert ws.payload["trajectory_payload"]["local_edit"]["revision"] == 3

    ws._handle_trajectory_command("tp_jump:4")
    assert ws.state.station_index == 4
    assert ws._status_hint == "已定位到轨迹点 P05"


def test_update_current_without_available_pose_reports_warning():
    ws = _make_workspace(with_urdf=False)
    _poison_export(ws)
    ws._current_frames = lambda *_args, **_kwargs: []
    before = copy.deepcopy(ws.payload)

    ws._handle_trajectory_command("tp_update_current:0")

    assert ws.payload == before
    assert ws._status_hint == "当前没有可用位姿：无法写入轨迹点"
    assert any(level == "WARN" and "当前没有可用位姿" in message for level, message, _src in ws._log_entries)


def test_edit_position_window_solves_ik_and_moves_waypoint():
    ws = _make_workspace(with_urdf=True, seed_vm=True)
    dpg = ws.dpg
    _poison_export(ws)
    original_position = _sensor_position_for(ws._robot_kin, DEMO_QS[1])
    original_q = list(ws.payload["trajectory_payload"]["waypoints"][1]["q_rad"])

    ws._handle_trajectory_command("tp_edit_position:1")
    assert ws._tp_edit_index == 1
    assert dpg.config["tp_edit_window"]["show"] is True
    assert dpg.values["tp_edit_x"] == pytest.approx(original_position[0])
    assert dpg.values["tp_edit_y"] == pytest.approx(original_position[1])
    assert dpg.values["tp_edit_z"] == pytest.approx(original_position[2])
    assert "轨迹点 P02" in dpg.values["tp_edit_status"]
    assert "正在编辑轨迹点 P02 的位置" in ws._status_hint

    target = [original_position[0] + 1.5, original_position[1] - 1.0, original_position[2] + 1.0]
    dpg.set_value("tp_edit_x", target[0])
    dpg.set_value("tp_edit_y", target[1])
    dpg.set_value("tp_edit_z", target[2])
    ws._handle_trajectory_command("tp_edit_apply")

    assert ws._tp_edit_index is None
    assert dpg.config["tp_edit_window"]["show"] is False
    assert dpg.values["tp_edit_status"].startswith("已应用：P02 →")
    waypoint = ws.payload["trajectory_payload"]["waypoints"][1]
    assert waypoint["sensor_pose"]["position_mm"] == pytest.approx(target, abs=0.5)
    assert waypoint["q_rad"] != original_q
    assert waypoint["q_rad"] == pytest.approx(list(ws.payload["station_joint_angles"][1]))
    assert waypoint["coverage_gain"] == 0.0
    assert ws.payload["trajectory_payload"]["local_edit"]["revision"] == 1
    assert ws.payload["export_gate"]["allowed"] is False
    assert ws._tp_selected == 1
    assert ws.state.station_index == 1
    assert ws.state.joint_angles == pytest.approx(list(waypoint["q_rad"]), abs=1e-6)
    row_label = dpg.config["tree_tp_sel_1"]["label"]
    assert row_label == "P02 ({:.0f}, {:.0f}, {:.0f})".format(*waypoint["sensor_pose"]["position_mm"])
    assert ws._tp_row_labels[1] == row_label
    assert ws.view_model.simulation is not None
    assert len(ws.view_model.simulation.frames) == 1 + 2 * plan_edit.FRAMES_PER_SEGMENT
    assert "已按位置编辑轨迹点 P02" in ws._status_hint
    assert "本地编辑：未经规划器碰撞 / 覆盖 / 仿真校验" in ws._status_hint


def test_edit_position_rejects_bad_numbers_and_unreachable_target():
    ws = _make_workspace(with_urdf=True)
    dpg = ws.dpg
    _poison_export(ws)
    original_position = _sensor_position_for(ws._robot_kin, DEMO_QS[0])
    snapshot = copy.deepcopy(ws.payload)

    ws._handle_trajectory_command("tp_edit_position:0")
    dpg.set_value("tp_edit_x", original_position[0])
    dpg.set_value("tp_edit_y", "abc")
    dpg.set_value("tp_edit_z", original_position[2])
    ws._handle_trajectory_command("tp_edit_apply")
    assert ws._tp_edit_index == 0
    assert "Y 坐标无效：请输入数值 (mm)" in dpg.values["tp_edit_status"]
    assert dpg.values["tp_edit_status"] == ws._status_hint
    assert ws.payload == snapshot

    dpg.set_value("tp_edit_y", original_position[1])
    dpg.set_value("tp_edit_z", float("nan"))
    ws._handle_trajectory_command("tp_edit_apply")
    assert "Z 坐标无效：请输入有限数值 (mm)" in dpg.values["tp_edit_status"]
    assert ws.payload == snapshot

    dpg.set_value("tp_edit_x", 5000.0)
    dpg.set_value("tp_edit_y", 5000.0)
    dpg.set_value("tp_edit_z", 5000.0)
    ws._handle_trajectory_command("tp_edit_apply")
    assert ws._tp_edit_index == 0
    assert dpg.config["tp_edit_window"]["show"] is True
    status = dpg.values["tp_edit_status"]
    assert "IK 未收敛" in status and "目标可能超出工作空间" in status
    assert status == ws._status_hint
    assert ws.payload == snapshot

    ws._handle_trajectory_command("tp_edit_cancel")
    assert ws._tp_edit_index is None
    assert dpg.config["tp_edit_window"]["show"] is False
    assert ws._status_hint == "已取消轨迹点位置编辑"

    ws._handle_trajectory_command("tp_edit_apply")
    assert ws._status_hint == "未打开轨迹点位置编辑窗口"
    assert ws.payload == snapshot


def test_edit_position_requires_urdf_and_valid_arguments():
    ws = _make_workspace(with_urdf=False)
    ws._handle_trajectory_command("tp_edit_position:0")
    assert ws._tp_edit_index is None
    assert ws._status_hint == "需要先加载 URDF 才能按位置编辑轨迹点"
    assert ws.dpg.windows["tp_edit_window"]["show"] is False
    assert ws._edit_trajectory_point_position(0, [1.0, 2.0, 3.0]) == (
        False,
        "需要先加载 URDF 才能按位置编辑轨迹点",
    )

    ws = _make_workspace(with_urdf=True)
    assert ws._edit_trajectory_point_position(None, [1.0, 2.0, 3.0]) == (
        False,
        "未选择要编辑的轨迹点",
    )
    assert ws._edit_trajectory_point_position(9, [1.0, 2.0, 3.0]) == (
        False,
        "轨迹点不存在：无法编辑",
    )
    assert ws._edit_trajectory_point_position(0, [1.0, 2.0]) == (
        False,
        "请输入有效的数值坐标 (mm)",
    )
    assert ws._edit_trajectory_point_position(0, [1.0, float("inf"), 3.0]) == (
        False,
        "请输入有效的数值坐标 (mm)",
    )


def test_local_edit_is_rejected_while_planning_or_without_trajectory():
    ws = _make_workspace(seed_vm=True)
    _poison_export(ws)
    ws.view_model = types.SimpleNamespace(controller=types.SimpleNamespace(planning=True))
    assert ws._apply_local_trajectory_edit("remove", 0) is False
    assert ws._status_hint == "规划任务进行中：请等待完成或取消后再编辑轨迹点"
    assert len(ws.payload["trajectory_payload"]["waypoints"]) == 3
    ws.view_model = None

    ws.payload = {}
    assert ws._apply_local_trajectory_edit("remove", 0) is False
    assert ws._status_hint == "当前没有可编辑的规划轨迹"

    ws.payload = {"trajectory_payload": {"waypoints": []}}
    assert ws._apply_local_trajectory_edit("insert", 0) is False
    assert ws._status_hint == "当前没有可编辑的规划轨迹"

    single = plan_edit.remove_waypoint(plan_edit.remove_waypoint(_make_payload(3), 0), 0)
    ws.payload = copy.deepcopy(single)
    assert ws._apply_local_trajectory_edit("remove", 0) is False
    assert "至少保留一个轨迹点" in ws._status_hint
    assert len(ws.payload["trajectory_payload"]["waypoints"]) == 1

    assert ws._apply_local_trajectory_edit("replace", 0, [0.1] * 6, sensor_pose={"position_mm": [1.0, 2.0, 3.0]}) is True
    assert ws._status_hint.startswith("本地编辑（本地编辑：未经规划器碰撞 / 覆盖 / 仿真校验）")
    # the fixture was already edited twice (two removes), so this replace is revision 3
    assert ws.payload["trajectory_payload"]["local_edit"]["revision"] == 3


# ---------------------------------------------------------------------------
# Studio: filters, geometry, refresh labels, rebuild hooks
# ---------------------------------------------------------------------------
def test_tree_filter_matches_trajectory_points_and_restores_open_state():
    ws = _make_workspace()
    dpg = ws.dpg
    leaves = sum(len(members) for members in studio_state.TREE_GROUPS.values()) + 3

    ws._apply_tree_filter("p03")
    assert dpg.config["tree_tp_row_2"]["show"] is True
    assert dpg.config["tree_tp_row_0"]["show"] is False
    assert dpg.config["tree_tp_row_1"]["show"] is False
    assert dpg.config["tree_tp_rows"]["show"] is True
    assert dpg.config["tree_tp_branch"]["show"] is True
    assert dpg.config["tree_tp_expand"]["label"] == studio_ui.TREE_CHEVRON_OPEN
    summary = dpg.values["tree_summary"]
    assert summary.startswith("匹配 ")
    assert summary.endswith(f"/ {leaves}")
    matched = int(summary.split()[1])
    assert matched >= 1

    ws._apply_tree_filter("轨迹点")
    for index in range(3):
        assert dpg.config[f"tree_tp_row_{index}"]["show"] is True

    ws._apply_tree_filter("不会命中的关键词zzz")
    assert dpg.config["tree_tp_row_0"]["show"] is False
    assert dpg.config["tree_tp_branch"]["show"] is False
    assert dpg.values["tree_summary"] == f"匹配 0 / {leaves}"

    ws._set_all_tree_groups(False)
    ws._apply_tree_filter("p02")
    assert dpg.config["tree_tp_row_1"]["show"] is True
    assert dpg.config["tree_tp_row_0"]["show"] is False
    ws._apply_tree_filter("")
    assert dpg.config["tree_tp_rows"]["show"] is False
    assert dpg.config["tree_tp_row_0"]["show"] is True
    assert dpg.config["tree_tp_expand"]["label"] == studio_ui.TREE_CHEVRON_CLOSED
    assert dpg.values["tree_summary"] == ws._tree_summary()


def test_apply_geometry_resizes_trajectory_rows_to_the_name_column():
    ws = _make_workspace()
    for name in (
        "_sync_status_row",
        "_sync_empty_state",
        "_sync_transport",
        "_sync_score_hud",
        "_sync_side_toggle",
        "_joint_scroll_height",
        "_joint_dock_height",
    ):
        setattr(ws, name, lambda *_args, **_kwargs: 200)
    geo = studio_layout.compute_geometry(1600, 1000, splitter_w=studio_layout.SPLITTER_W)
    ws._apply_geometry(geo)

    inner = max(120, geo.tree_w - 2 * studio_layout.WINDOW_PAD)
    name_w = studio_ui.tree_name_width(inner) - studio_ui.TREE_INDENT
    expected = max(80, name_w)
    assert ws._tree_name_width == studio_ui.tree_name_width(inner)
    assert ws.dpg.config["tree_tp_title"]["width"] == expected
    for index in range(ws._tp_rows):
        assert ws.dpg.config[f"tree_tp_sel_{index}"]["width"] == expected


def test_refresh_labels_reports_local_edit_revision_and_closed_gate():
    ws = _new_workspace(with_urdf=False, stub_refresh=False)
    ws._build_tree_panel(width=340, height=700)
    ws._build_trajectory_popups()
    ws._rebuild_trajectory_tree()
    dpg = ws.dpg
    for name in (
        "_sync_status_row",
        "_sync_primary_enabled",
        "_refresh_inspector",
        "_sync_empty_state",
        "_geometry",
        "_status_row_compact",
    ):
        setattr(ws, name, lambda *_args, **_kwargs: True)

    ws._refresh_labels()
    assert dpg.values["diag_trajectory"] == "轨迹有效：是"
    assert "passed" in dpg.values["diag_simulation"] and "允许" in dpg.values["diag_simulation"]

    assert ws._apply_local_trajectory_edit(
        "replace",
        1,
        [0.2] * 6,
        sensor_pose={"position_mm": [145.0, 5.0, 312.0], "orientation": {"qw": 1.0}},
    )
    assert dpg.values["diag_trajectory"] == "轨迹有效：是（本地编辑 第 1 版 · 未校验）"
    assert "not_evaluated" in dpg.values["diag_simulation"]
    assert "阻断" in dpg.values["diag_simulation"]

    assert ws._apply_local_trajectory_edit("remove", 0)
    assert dpg.values["diag_trajectory"] == "轨迹有效：是（本地编辑 第 2 版 · 未校验）"


def test_rebuild_hooks_fire_on_replan_import_and_urdf_load():
    ws = _make_workspace()
    calls: List[str] = []
    original = type(ws)._rebuild_trajectory_tree.__get__(ws)

    def _spy():
        calls.append("rebuild")
        original()

    ws._rebuild_trajectory_tree = _spy
    ws._sync_station_pose = lambda *_args, **_kwargs: None
    ws._reset_scan_overlay = lambda: None
    ws._queue_previews = lambda: None
    ws._export_plan_bundle_now = lambda: None
    ws._refresh_labels = lambda: None

    replacement = _make_payload(4)
    ws._apply_committed_replan(replacement)
    assert calls == ["rebuild"]
    assert ws._tp_rows == 4
    assert ws.dpg.config["tree_tp_title"]["label"] == "轨迹点 · 4"
    assert ws.dpg.does_item_exist("tree_tp_sel_3")

    # _load_urdf success path rebuilds the branch too.
    ws._sync_collision_highlight = lambda *_args, **_kwargs: None
    ws._rebuild_joint_sliders = lambda *_args, **_kwargs: None
    ws._load_urdf(str(DEMO_URDF))
    assert calls == ["rebuild", "rebuild"]
    assert ws._robot_kin is not None
    assert ws.state.urdf_path == str(DEMO_URDF)

    # _apply_imported_plan runs the real _apply_committed_replan (one rebuild)
    # and then rebuilds the branch once more for the imported payload.
    if not REAL_BUNDLE.exists():
        pytest.skip("real plan_bundle.json not present (results/ is not tracked)")
    from inspect_studio import plan_bundle as plan_bundle_module

    expected_count = len(
        reproduce_plan_bundle(plan_bundle_module.load_plan_bundle(str(REAL_BUNDLE)))[0][
            "trajectory_payload"
        ]["waypoints"]
    )
    ws._imported_mesh = None
    ws._imported_bounds = None
    ws._imported_geometry = None
    ws._part_translation = (0.0, 0.0, 0.0)
    ws._log_event = lambda *_args, **_kwargs: None
    ws.payload = {}
    ws.view_model = None
    assert ws._apply_imported_plan(str(REAL_BUNDLE)) is True
    assert len(calls) == 4, "replan hook + urdf hook + replan-in-import + import hook"
    assert ws._tp_rows == expected_count
    assert ws.dpg.config["tree_tp_title"]["label"] == f"轨迹点 · {expected_count}"
    assert ws.dpg.does_item_exist(f"tree_tp_sel_{expected_count - 1}")
    assert ws._status_hint.startswith(f"已导入规划结果：{expected_count} 站")


# ---------------------------------------------------------------------------
# Part A guards: Chinese preview labels and CJK font policy
# ---------------------------------------------------------------------------
def test_preview_overlay_labels_are_chinese():
    overlay_src = inspect.getsource(camera_sim.overlay_detections)
    assert "左目" in overlay_src and "右目" in overlay_src
    assert "检测" in overlay_src and "匹配: " in overlay_src
    assert '"无"' in overlay_src
    assert "L CAM" not in overlay_src and "MATCH" not in overlay_src

    tracker_src = inspect.getsource(sensor_views.render_tracker_image)
    assert "无标志点" in tracker_src
    assert "标志点 {drawn}/{len(ids)}" in tracker_src
    assert "TRACKER" not in tracker_src and " DET " not in tracker_src

    scanner_src = inspect.getsource(sensor_views.render_scanner_image)
    assert "扫描相机" in scanner_src
    assert "SCANNER" not in scanner_src and "triangles=" not in scanner_src

    cloud_src = inspect.getsource(sensor_views.render_pointcloud_image)
    assert "视场内无点云" in cloud_src and "扫描点云" in cloud_src
    assert "NO POINTS" not in cloud_src and "SCANNER POINTS" not in cloud_src

    evidence = capture_workflow.format_preview_evidence(
        pose_label="站点 1/3",
        visible_markers=2,
        total_markers=4,
        work_distance_mm=500.0,
        valid_points=12,
    )
    assert "标志点 2/4" in evidence
    assert "marker" not in evidence.lower()


def test_preview_hud_and_status_widgets_do_not_bind_mono_font():
    import studio_source_helper

    lines = studio_source_helper.studio_source().splitlines()
    creation_markers = (
        'tag=f"status_cap_val_{key}"',
        'tag=f"score_val_{key}"',
        'tag="preview_dock_summary"',
        'tag=f"hud_{name}"',
    )
    for marker in creation_markers:
        creation_lines = []
        for index, line in enumerate(lines):
            if marker not in line:
                continue
            context = "\n".join(lines[max(0, index - 3) : index + 1])
            if "add_text(" in context:
                creation_lines.append(index)
        assert creation_lines, f"no add_text creation found for {marker}"
        for index in creation_lines:
            window = "\n".join(lines[index : index + 5])
            assert "_mono_font" not in window, (
                f"{marker} must stay on the CJK font chain, not Consolas mono"
            )


def test_tracker_image_honours_visible_ids_semantics():
    camera = {
        "id": "左目",
        "position_mm": [0.0, 0.0, 500.0],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "fov_deg": 60.0,
    }
    markers = {
        "positions": [[0.0, 0.0, 350.0], [20.0, 0.0, 350.0]],
        "ids": ["m1", "m2"],
        "diameter_mm": 8.0,
    }
    green = np.array([72, 225, 160], dtype=np.uint8)
    red = np.array([230, 92, 104], dtype=np.uint8)

    def _count(image: np.ndarray, colour: np.ndarray) -> int:
        return int(np.all(image == colour, axis=-1).sum())

    all_visible = sensor_views.render_tracker_image(camera, markers, visible_ids=None)
    assert _count(all_visible, green) > 0
    assert _count(all_visible, red) == 0

    none_visible = sensor_views.render_tracker_image(camera, markers, visible_ids=[])
    assert _count(none_visible, green) == 0
    assert _count(none_visible, red) > 0

    partial = sensor_views.render_tracker_image(camera, markers, visible_ids=["m1"])
    assert _count(partial, green) > 0
    assert _count(partial, red) > 0


def test_scanner_preview_image_renders_with_chinese_hud():
    workpiece = {
        "vertices": [[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [0.0, 50.0, 0.0]],
        "triangles": [[0, 1, 2]],
    }
    pose = {
        "position_mm": [10.0, 10.0, 500.0],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
    }
    image = sensor_views.render_scanner_image(pose, workpiece, width=320, height=200, fov_deg=60.0)
    assert image.shape == (200, 320, 3)
    assert image.dtype == np.uint8
    # The HUD band is drawn through the shared CJK font, not an ASCII font.
    font = camera_sim._font(14)
    assert font is not None
    from PIL import ImageFont

    assert isinstance(font, ImageFont.FreeTypeFont)
    assert sensor_views.render_scanner_image(pose, {"vertices": [], "triangles": []}).shape == (400, 640, 3)
    points, colours = sensor_views.scanner_pointcloud(pose, workpiece)
    assert len(points) >= 0 and len(colours) == len(points)
    empty = sensor_views.render_pointcloud_image(np.zeros((0, 3)), np.zeros((0, 3)))
    assert empty.shape == (400, 640, 3)
