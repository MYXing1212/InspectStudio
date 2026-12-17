# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local, in-memory edits of a planned trajectory payload.

The scene tree lets an operator replace, insert or delete a single trajectory
waypoint without running the planner again.  This module holds the *data*
half of that feature as pure functions: they take a Studio payload, return a
deep-copied payload with the waypoint list, path segments, station arrays,
playback timeline and simulation block kept internally consistent, and never
touch DearPyGui, OpenGL or the file system.

A local edit is deliberately marked **unverified**:

* a new or changed waypoint reports ``coverage_gain = 0.0`` (coverage was not
  re-evaluated), resets its marker visibility entry (visibility was not
  re-evaluated) and closes the export gate;
* a new path segment omits ``collision_free`` entirely.  The renderer draws
  missing flags as a normal path line (no collision claim either way) and the
  segment's ``diagnostics`` says the planner did not check it;
* the simulation block drops its verdict (``status = "not_evaluated"``) so a
  playback of the edited path can never pass the simulation gate;
* the timeline is rebuilt with deterministic cubic-free linear interpolation
  (``FRAMES_PER_SEGMENT`` samples per segment) so stepping, previews and the
  ``frame 0 == waypoint 0`` invariant of the kernel timeline keep holding.

Every function raises :class:`ValueError` with an operator-readable Chinese
message when the payload or the requested edit is not valid, and leaves the
input payload untouched.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from sim import sensor_views

__all__ = [
    "FRAMES_PER_SEGMENT",
    "replace_waypoint",
    "insert_waypoint",
    "remove_waypoint",
    "waypoint_positions",
    "timeline_digest",
]

#: Samples taken per trajectory segment when the playback timeline is rebuilt.
FRAMES_PER_SEGMENT = 8

_IDENTITY_POSE: Dict[str, Any] = {
    "position_mm": [0.0, 0.0, 0.0],
    "orientation": {"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0},
}
_LOCAL_EDIT_NOTE = "本地编辑：未经规划器碰撞 / 覆盖 / 仿真校验"
_SEGMENT_NOTE = "本地编辑：未经规划器碰撞校验"
_LOCAL_EDIT_WARNING = "local_edit_unverified"


# ---------------------------------------------------------------------------
# Small validators / normalisers
# ---------------------------------------------------------------------------
def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _finite_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _normalize_position(value: Any) -> Optional[List[float]]:
    if not _is_sequence(value) or len(value) < 3:
        return None
    coords = [_finite_float(value[index]) for index in range(3)]
    if any(coord is None for coord in coords):
        return None
    return [float(coord) for coord in coords]  # type: ignore[arg-type]


def _normalize_quaternion(value: Any) -> List[float]:
    if isinstance(value, Mapping):
        raw = [
            value.get("qw", 1.0),
            value.get("qx", 0.0),
            value.get("qy", 0.0),
            value.get("qz", 0.0),
        ]
    elif _is_sequence(value) and len(value) >= 4:
        raw = list(value[:4])
    else:
        raw = [1.0, 0.0, 0.0, 0.0]
    numbers = [_finite_float(item) for item in raw]
    if any(number is None for number in numbers):
        return [1.0, 0.0, 0.0, 0.0]
    values = [float(number) for number in numbers]  # type: ignore[arg-type]
    norm = math.sqrt(sum(item * item for item in values))
    if norm <= 0.0:
        return [1.0, 0.0, 0.0, 0.0]
    return [item / norm for item in values]


def _normalize_q(value: Any) -> List[float]:
    if not _is_sequence(value) or len(value) == 0:
        raise ValueError("q_rad 必须为非空的有限数值序列")
    numbers = [_finite_float(item) for item in value]
    if any(number is None for number in numbers):
        raise ValueError("q_rad 必须为有限数值序列")
    return [float(number) for number in numbers]  # type: ignore[arg-type]


def _normalize_sensor_pose(value: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(value, Mapping):
        return None
    position = _normalize_position(value.get("position_mm"))
    if position is None:
        return None
    orientation = _normalize_quaternion(value.get("orientation"))
    return {
        "position_mm": position,
        "orientation": {
            "qw": orientation[0],
            "qx": orientation[1],
            "qy": orientation[2],
            "qz": orientation[3],
        },
    }


def _pose_matrix(pose: Mapping[str, Any]) -> np.ndarray:
    orientation = _normalize_quaternion(pose.get("orientation"))
    position = _normalize_position(pose.get("position_mm")) or [0.0, 0.0, 0.0]
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = sensor_views.quaternion_to_matrix(orientation)
    matrix[:3, 3] = position
    return matrix


def _pose_from_matrix(matrix: Any) -> Optional[Dict[str, Any]]:
    try:
        array = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.shape != (4, 4) or not np.all(np.isfinite(array)):
        return None
    quaternion = sensor_views._matrix_to_quaternion(array[:3, :3])
    return {
        "position_mm": [float(value) for value in array[:3, 3]],
        "orientation": {
            "qw": float(quaternion[0]),
            "qx": float(quaternion[1]),
            "qy": float(quaternion[2]),
            "qz": float(quaternion[3]),
        },
    }


def _normalize_frames(value: Any, label: str = "link_frames") -> Optional[List[List[List[float]]]]:
    """Validates a link-frame chain; ``None`` passes through unchanged."""
    if value is None:
        return None
    if not _is_sequence(value):
        raise ValueError(f"{label} 必须为 4×4 位姿矩阵序列")
    frames: List[List[List[float]]] = []
    for frame in value:
        try:
            array = np.asarray(frame, dtype=float)
        except (TypeError, ValueError):
            raise ValueError(f"{label} 必须为 4×4 位姿矩阵序列") from None
        if array.shape != (4, 4) or not np.all(np.isfinite(array)):
            raise ValueError(f"{label} 必须为 4×4 位姿矩阵序列")
        frames.append([[float(cell) for cell in row] for row in array])
    return frames


def _loose_frames(value: Any) -> List[List[List[float]]]:
    """Best-effort deep copy of a frame chain; ``[]`` when unusable."""
    try:
        frames = _normalize_frames(value)
    except ValueError:
        return []
    return frames or []


def _frames_with_pose(value: Any, pose: Mapping[str, Any]) -> Optional[List[List[List[float]]]]:
    """Copies a frame chain, replacing its last frame with ``pose``."""
    frames = _loose_frames(value)
    if not frames:
        return None
    frames[-1] = [[float(cell) for cell in row] for row in _pose_matrix(pose)]
    return frames


def _pose_from_frames(value: Any) -> Optional[Dict[str, Any]]:
    frames = _loose_frames(value)
    if not frames:
        return None
    return _pose_from_matrix(frames[-1])


def _distance(a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> float:
    if a is None or b is None:
        return 0.0
    return float(math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a[:3], b[:3]))))


def _number(value: Any, default: float = 0.0) -> float:
    number = _finite_float(value)
    return float(number) if number is not None else float(default)


def _waypoint_position(waypoint: Any) -> Optional[List[float]]:
    if not isinstance(waypoint, Mapping):
        return None
    pose = waypoint.get("sensor_pose")
    if not isinstance(pose, Mapping):
        return None
    return _normalize_position(pose.get("position_mm"))


def waypoint_positions(trajectory_payload: Any) -> List[Optional[List[float]]]:
    """Sensor positions (mm) of each waypoint in a trajectory payload."""
    if not isinstance(trajectory_payload, Mapping):
        return []
    waypoints = trajectory_payload.get("waypoints")
    if not _is_sequence(waypoints):
        return []
    return [_waypoint_position(waypoint) for waypoint in waypoints]


def _waypoint_q(waypoint: Any) -> List[float]:
    if not isinstance(waypoint, Mapping):
        return []
    q_values = waypoint.get("q_rad")
    if not _is_sequence(q_values) or len(q_values) == 0:
        return []
    numbers = [_finite_float(item) for item in q_values]
    if any(number is None for number in numbers):
        return []
    return [float(number) for number in numbers]  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Interpolation helpers (timeline rebuild)
# ---------------------------------------------------------------------------
def _slerp(a: Sequence[float], b: Sequence[float], fraction: float) -> List[float]:
    qa = _normalize_quaternion(list(a[:4]))
    qb = _normalize_quaternion(list(b[:4]))
    dot = sum(x * y for x, y in zip(qa, qb))
    if dot < 0.0:
        dot = -dot
        qb = [-value for value in qb]
    if dot > 0.9995:
        mixed = [x + (y - x) * fraction for x, y in zip(qa, qb)]
        norm = math.sqrt(sum(value * value for value in mixed))
        if norm <= 1e-12:
            return [1.0, 0.0, 0.0, 0.0]
        return [value / norm for value in mixed]
    dot = max(-1.0, min(1.0, dot))
    theta = math.acos(dot)
    sine = math.sin(theta)
    if sine <= 1e-9:
        return qa
    w_a = math.sin((1.0 - fraction) * theta) / sine
    w_b = math.sin(fraction * theta) / sine
    return [w_a * x + w_b * y for x, y in zip(qa, qb)]


def _lerp(a: float, b: float, fraction: float) -> float:
    return float(a) + (float(b) - float(a)) * float(fraction)


def _interp_pose(
    pose_a: Mapping[str, Any], pose_b: Mapping[str, Any], fraction: float
) -> Dict[str, Any]:
    pos_a = _normalize_position(pose_a.get("position_mm")) or [0.0, 0.0, 0.0]
    pos_b = _normalize_position(pose_b.get("position_mm")) or pos_a
    position = [_lerp(x, y, fraction) for x, y in zip(pos_a, pos_b)]
    orientation = _slerp(
        _normalize_quaternion(pose_a.get("orientation")),
        _normalize_quaternion(pose_b.get("orientation")),
        fraction,
    )
    return {
        "position_mm": position,
        "orientation": {
            "qw": orientation[0],
            "qx": orientation[1],
            "qy": orientation[2],
            "qz": orientation[3],
        },
    }


def _interp_q(q_a: Sequence[float], q_b: Sequence[float], fraction: float) -> List[float]:
    if q_a and q_b and len(q_a) == len(q_b):
        return [_lerp(x, y, fraction) for x, y in zip(q_a, q_b)]
    if q_a:
        return [float(value) for value in q_a]
    if q_b:
        return [float(value) for value in q_b]
    return []


def _interp_axes(axes_a: Any, axes_b: Any, fraction: float) -> List[float]:
    list_a = [_finite_float(item) for item in axes_a] if _is_sequence(axes_a) else []
    list_b = [_finite_float(item) for item in axes_b] if _is_sequence(axes_b) else []
    if list_a and list_b and len(list_a) == len(list_b) and all(
        item is not None for item in list_a + list_b
    ):
        return [
            _lerp(float(x), float(y), fraction)  # type: ignore[arg-type]
            for x, y in zip(list_a, list_b)
        ]
    source = list_a if list_a else list_b
    return [float(item) for item in source if item is not None]


def _interp_frames(
    frames_a: Any, frames_b: Any, fraction: float
) -> Optional[List[List[List[float]]]]:
    chain_a = _loose_frames(frames_a)
    chain_b = _loose_frames(frames_b)
    if not chain_a or not chain_b:
        return None
    count = min(len(chain_a), len(chain_b))
    chain: List[List[List[float]]] = []
    for index in range(count):
        matrix_a = np.asarray(chain_a[index], dtype=float)
        matrix_b = np.asarray(chain_b[index], dtype=float)
        quat_a = sensor_views._matrix_to_quaternion(matrix_a[:3, :3])
        quat_b = sensor_views._matrix_to_quaternion(matrix_b[:3, :3])
        quat = _slerp(quat_a, quat_b, fraction)
        matrix = np.eye(4, dtype=float)
        matrix[:3, :3] = sensor_views.quaternion_to_matrix(quat)
        matrix[:3, 3] = matrix_a[:3, 3] + (matrix_b[:3, 3] - matrix_a[:3, 3]) * fraction
        chain.append([[float(cell) for cell in row] for row in matrix])
    return chain


def timeline_digest(
    sample_times_s: Sequence[float], frames: Sequence[Mapping[str, Any]]
) -> str:
    """Content digest of a rebuilt timeline (normalised JSON, sha256)."""
    encoded = json.dumps(
        {"sample_times_s": list(sample_times_s), "frames": list(frames)},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Payload cloning / validation
# ---------------------------------------------------------------------------
def _clone_payload(payload: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not isinstance(payload, Mapping):
        raise ValueError("规划载荷必须是映射类型")
    try:
        clone = copy.deepcopy(dict(payload))
    except Exception:
        raise ValueError("规划载荷无法复制") from None
    trajectory = clone.get("trajectory_payload")
    if not isinstance(trajectory, Mapping):
        raise ValueError("当前载荷没有可编辑的规划轨迹")
    if not isinstance(trajectory, dict):
        trajectory = dict(trajectory)
        clone["trajectory_payload"] = trajectory
    waypoints = trajectory.get("waypoints")
    if not _is_sequence(waypoints) or not isinstance(waypoints, list):
        raise ValueError("当前载荷没有可编辑的规划轨迹")
    return clone, trajectory


def _require_waypoints(trajectory: Mapping[str, Any]) -> List[Dict[str, Any]]:
    waypoints = trajectory.get("waypoints")
    if not isinstance(waypoints, list) or not waypoints:
        raise ValueError("当前轨迹没有轨迹点")
    for index, waypoint in enumerate(waypoints):
        if not isinstance(waypoint, Mapping):
            raise ValueError(f"轨迹点 P{index + 1:02d} 数据损坏")
    return waypoints


def _check_index(index: Any, count: int, *, allow_end: bool = False) -> int:
    try:
        value = int(index)
    except (TypeError, ValueError):
        raise ValueError(f"轨迹点索引无效：{index!r}") from None
    upper = count if allow_end else count - 1
    if value < 0 or value > upper:
        raise ValueError(f"轨迹点索引越界：{value}（共 {count} 个）")
    return value


# ---------------------------------------------------------------------------
# Segments
# ---------------------------------------------------------------------------
def _fresh_segment(
    start: int,
    end: int,
    waypoints: Sequence[Mapping[str, Any]],
    positions: Sequence[Optional[Sequence[float]]],
) -> Dict[str, Any]:
    q_a = _waypoint_q(waypoints[start])
    q_b = _waypoint_q(waypoints[end])
    span = 0.0
    if q_a and q_b and len(q_a) == len(q_b):
        span = max(abs(x - y) for x, y in zip(q_a, q_b))
    return {
        "start_waypoint": int(start),
        "end_waypoint": int(end),
        "cartesian_length_mm": _distance(positions[start], positions[end]),
        "max_joint_span_rad": float(span),
        "requires_rrt_fallback": False,
        "diagnostics": [_SEGMENT_NOTE],
    }


def _old_segments(trajectory: Mapping[str, Any], expected: int) -> Optional[List[Any]]:
    segments = trajectory.get("segments")
    if not isinstance(segments, list) or len(segments) != expected:
        return None
    return segments


def _copy_segment(old_segment: Any, start: int, end: int) -> Dict[str, Any]:
    if isinstance(old_segment, Mapping):
        copied = copy.deepcopy(dict(old_segment))
    else:
        copied = {}
    copied["start_waypoint"] = int(start)
    copied["end_waypoint"] = int(end)
    return copied


def _replace_segments(
    trajectory: Mapping[str, Any],
    old_count: int,
    index: int,
    waypoints: Sequence[Mapping[str, Any]],
    positions: Sequence[Optional[Sequence[float]]],
) -> List[Dict[str, Any]]:
    new_len = max(0, len(waypoints) - 1)
    old = _old_segments(trajectory, old_count - 1)
    segments: List[Dict[str, Any]] = []
    for start in range(new_len):
        end = start + 1
        if old is None or start in (index - 1, index):
            segments.append(_fresh_segment(start, end, waypoints, positions))
        else:
            segments.append(_copy_segment(old[start], start, end))
    return segments


def _insert_segments(
    trajectory: Mapping[str, Any],
    old_count: int,
    index: int,
    waypoints: Sequence[Mapping[str, Any]],
    positions: Sequence[Optional[Sequence[float]]],
) -> List[Dict[str, Any]]:
    new_len = max(0, len(waypoints) - 1)
    old = _old_segments(trajectory, old_count - 1)
    segments: List[Dict[str, Any]] = []
    for start in range(new_len):
        end = start + 1
        touches_new = (index > 0 and start == index - 1) or (
            index <= new_len - 1 and start == index
        )
        if old is None or touches_new:
            segments.append(_fresh_segment(start, end, waypoints, positions))
        elif start < index - 1:
            segments.append(_copy_segment(old[start], start, end))
        else:
            segments.append(_copy_segment(old[start - 1], start, end))
    return segments


def _remove_segments(
    trajectory: Mapping[str, Any],
    old_count: int,
    index: int,
    waypoints: Sequence[Mapping[str, Any]],
    positions: Sequence[Optional[Sequence[float]]],
) -> List[Dict[str, Any]]:
    new_len = max(0, len(waypoints) - 1)
    old = _old_segments(trajectory, old_count - 1)
    segments: List[Dict[str, Any]] = []
    for start in range(new_len):
        end = start + 1
        bridges = 0 < index < old_count - 1 and start == index - 1
        if old is None or bridges:
            segments.append(_fresh_segment(start, end, waypoints, positions))
        elif start < index - 1:
            segments.append(_copy_segment(old[start], start, end))
        else:
            segments.append(_copy_segment(old[start + 1], start, end))
    return segments


# ---------------------------------------------------------------------------
# Station arrays / coverage / marker visibility / timeline
# ---------------------------------------------------------------------------
def _sync_station_arrays(
    clone: Dict[str, Any],
    op: str,
    index: int,
    q_new: Optional[Sequence[float]],
    frames_new: Optional[List[List[List[float]]]],
) -> None:
    waypoints = clone["trajectory_payload"]["waypoints"]
    angles = clone.get("station_joint_angles")
    if isinstance(angles, list):
        if op == "replace":
            if q_new is not None and 0 <= index < len(angles):
                angles[index] = [float(value) for value in q_new]
        elif op == "insert":
            angles.insert(
                min(index, len(angles)),
                [float(value) for value in q_new] if q_new is not None else [],
            )
        elif op == "remove":
            if 0 <= index < len(angles):
                angles.pop(index)
        waypoint_qs = [_waypoint_q(waypoint) for waypoint in waypoints]
        if waypoint_qs and all(waypoint_qs):
            # Every waypoint carries its joints: the waypoint list is the
            # single source of truth, so the parallel array cannot drift.
            clone["station_joint_angles"] = [
                list(q_values) for q_values in waypoint_qs
            ]
        else:
            clone["station_joint_angles"] = angles
    elif isinstance(clone.get("station_joint_angles"), tuple):
        clone["station_joint_angles"] = list(clone["station_joint_angles"])
    else:
        waypoint_qs = [_waypoint_q(waypoint) for waypoint in waypoints]
        if waypoint_qs and all(waypoint_qs):
            clone["station_joint_angles"] = [
                list(q_values) for q_values in waypoint_qs
            ]

    frames_list = clone.get("station_link_frames")
    if isinstance(frames_list, list):
        if op == "replace":
            if frames_new is not None and 0 <= index < len(frames_list):
                frames_list[index] = frames_new
        elif op == "insert":
            frames_list.insert(
                min(index, len(frames_list)),
                frames_new if frames_new is not None else [],
            )
        elif op == "remove":
            if 0 <= index < len(frames_list):
                frames_list.pop(index)


def _sync_coverage(clone: Dict[str, Any], op: str, index: int, new_count: int) -> None:
    coverage = clone.get("coverage_payload")
    if not isinstance(coverage, Mapping):
        return
    coverage = copy.deepcopy(dict(coverage))
    for key, fresh in (("per_pose_gain", 0.0), ("selected_pose_indices", -1)):
        items = coverage.get(key)
        if not isinstance(items, list):
            continue
        if op == "replace":
            if 0 <= index < len(items):
                items[index] = fresh
        elif op == "insert":
            items.insert(min(index, len(items)), fresh)
        elif op == "remove":
            if 0 <= index < len(items):
                items.pop(index)
        while len(items) < new_count:
            items.append(fresh)
        del items[new_count:]
        coverage[key] = items
    clone["coverage_payload"] = coverage


def _sync_marker_visibility(
    clone: Dict[str, Any], op: str, index: int, new_count: int
) -> None:
    visibility = clone.get("marker_visibility")
    if not isinstance(visibility, Mapping):
        return
    visibility = copy.deepcopy(dict(visibility))
    by_station = visibility.get("by_station")
    if isinstance(by_station, list):
        unknown = {"station_index": int(index), "visible_ids": [], "invisible_ids": []}
        if op == "replace":
            if 0 <= index < len(by_station):
                by_station[index] = unknown
        elif op == "insert":
            by_station.insert(min(index, len(by_station)), unknown)
        elif op == "remove":
            if 0 <= index < len(by_station):
                by_station.pop(index)
        while len(by_station) < new_count:
            by_station.append(
                {
                    "station_index": len(by_station),
                    "visible_ids": [],
                    "invisible_ids": [],
                }
            )
        del by_station[new_count:]
        for position, entry in enumerate(by_station):
            if isinstance(entry, dict):
                entry["station_index"] = position
        visibility["by_station"] = by_station
    visibility["station_count"] = int(new_count)
    clone["marker_visibility"] = visibility


def _timeline_frame(
    *,
    time_s: float,
    waypoint_index: int,
    segment_index: int,
    q_rad: Sequence[float],
    sensor_pose: Mapping[str, Any],
    external_axis_values: Sequence[float],
    cumulative_coverage: float,
    link_frames: Sequence[Any],
    scene: str,
) -> Dict[str, Any]:
    return {
        "time_s": float(time_s),
        "q_rad": [float(value) for value in q_rad],
        "waypoint_index": int(waypoint_index),
        "segment_index": int(segment_index),
        "sensor_pose": copy.deepcopy(dict(sensor_pose)),
        "external_axis_values": [float(value) for value in external_axis_values],
        "measurement_active": True,
        "collision_state": 0,
        "reachability_state": 0,
        "coverage_delta": 0.0,
        "cumulative_coverage": float(cumulative_coverage),
        "max_incidence_rad": 0.0,
        "collision_source": "not_evaluated",
        "sensor_pose_status": "local_edit",
        "fov_geometry": {},
        "link_frames": copy.deepcopy([frame for frame in link_frames]),
        "evidence": {
            "collision": "not_evaluated",
            "coverage": {"cumulative": float(cumulative_coverage), "status": "local_edit"},
            "fov": "not_evaluated",
            "incidence": {"max_rad": 0.0, "status": "not_evaluated", "worst_sample_id": ""},
            "measurability": {
                "best": 0,
                "degraded": 0,
                "status": "not_evaluated",
                "unmeasurable": 0,
            },
            "proof": "local_edit",
            "reachability": "not_evaluated",
            "scene": str(scene),
            "sensor_pose": "local_edit",
        },
    }


def _scene_id(clone: Mapping[str, Any], old_timeline: Mapping[str, Any]) -> str:
    frames = old_timeline.get("frames")
    if _is_sequence(frames):
        for frame in list(frames)[:1]:
            if isinstance(frame, Mapping):
                evidence = frame.get("evidence")
                if isinstance(evidence, Mapping) and evidence.get("scene"):
                    return str(evidence.get("scene"))
    dataset = clone.get("scene_dataset")
    if isinstance(dataset, Mapping) and dataset.get("id"):
        return str(dataset.get("id"))
    return ""


def _rebuild_timeline(clone: Dict[str, Any], trajectory: Mapping[str, Any]) -> None:
    waypoints = trajectory["waypoints"]
    count = len(waypoints)
    old_timeline = clone.get("simulation_timeline")
    if not isinstance(old_timeline, Mapping):
        old_timeline = clone.get("timeline")
    if not isinstance(old_timeline, Mapping):
        old_timeline = {}
    timeline = copy.deepcopy(dict(old_timeline))
    scene = _scene_id(clone, old_timeline)

    station_frames = clone.get("station_link_frames")
    station_frames = station_frames if isinstance(station_frames, list) else []

    poses: List[Dict[str, Any]] = []
    qs: List[List[float]] = []
    chains: List[List[List[List[float]]]] = []
    axes: List[List[float]] = []
    cumulatives: List[float] = []
    for index, waypoint in enumerate(waypoints):
        pose = (
            _normalize_sensor_pose(waypoint.get("sensor_pose"))
            if isinstance(waypoint, Mapping)
            else None
        )
        chain = (
            _loose_frames(station_frames[index])
            if index < len(station_frames)
            else []
        )
        if pose is None:
            pose = _pose_from_frames(chain)
        if pose is None:
            pose = copy.deepcopy(_IDENTITY_POSE)
        poses.append(pose)
        qs.append(_waypoint_q(waypoint))
        chains.append(chain)
        raw_axes = waypoint.get("external_axis_values") if isinstance(waypoint, Mapping) else None
        axes.append(_interp_axes(raw_axes, (), 0.0))
        cumulatives.append(
            _number(waypoint.get("cumulative_coverage"), 0.0)
            if isinstance(waypoint, Mapping)
            else 0.0
        )

    if count <= 1:
        times = [0.0, 1.0]
        first = _timeline_frame(
            time_s=0.0,
            waypoint_index=0,
            segment_index=0,
            q_rad=qs[0] if qs else [],
            sensor_pose=poses[0] if poses else _IDENTITY_POSE,
            external_axis_values=axes[0] if axes else [],
            cumulative_coverage=cumulatives[0] if cumulatives else 0.0,
            link_frames=chains[0] if chains else [],
            scene=scene,
        )
        last = copy.deepcopy(first)
        last["time_s"] = 1.0
        frames = [first, last]
    else:
        steps = FRAMES_PER_SEGMENT
        times = [k / float((count - 1) * steps) for k in range(1 + (count - 1) * steps)]
        frames = [
            _timeline_frame(
                time_s=0.0,
                waypoint_index=0,
                segment_index=0,
                q_rad=qs[0],
                sensor_pose=poses[0],
                external_axis_values=axes[0],
                cumulative_coverage=cumulatives[0],
                link_frames=chains[0],
                scene=scene,
            )
        ]
        for segment in range(count - 1):
            cum_a = cumulatives[segment]
            cum_b = cumulatives[segment + 1]
            for step in range(1, steps + 1):
                fraction = step / float(steps)
                time_s = (segment + fraction) / float(count - 1)
                cumulative = cum_a + (cum_b - cum_a) * fraction
                if step == steps:
                    frames.append(
                        _timeline_frame(
                            time_s=time_s,
                            waypoint_index=segment + 1,
                            segment_index=segment,
                            q_rad=qs[segment + 1],
                            sensor_pose=poses[segment + 1],
                            external_axis_values=axes[segment + 1],
                            cumulative_coverage=cum_b,
                            link_frames=chains[segment + 1],
                            scene=scene,
                        )
                    )
                    continue
                chain = _interp_frames(
                    chains[segment], chains[segment + 1], fraction
                )
                if chain is None:
                    chain = chains[segment] if fraction < 0.5 else chains[segment + 1]
                frames.append(
                    _timeline_frame(
                        time_s=time_s,
                        waypoint_index=segment,
                        segment_index=segment,
                        q_rad=_interp_q(qs[segment], qs[segment + 1], fraction),
                        sensor_pose=_interp_pose(
                            poses[segment], poses[segment + 1], fraction
                        ),
                        external_axis_values=_interp_axes(
                            axes[segment], axes[segment + 1], fraction
                        ),
                        cumulative_coverage=cumulative,
                        link_frames=chain,
                        scene=scene,
                    )
                )

    timeline["frames"] = frames
    timeline["sample_times_s"] = [float(value) for value in times]
    timeline["frame_count"] = len(frames)
    timeline["total_time_s"] = float(times[-1])
    timeline["time_basis"] = "normalized"
    timeline["proof_status"] = "local_edit"
    timeline["waypoint_index"] = [int(frame["waypoint_index"]) for frame in frames]
    timeline["measurement_active"] = [True] * len(frames)
    timeline["collision_state"] = [0] * len(frames)
    timeline["reachability_state"] = [0] * len(frames)
    timeline["coverage_delta"] = [0.0] * len(frames)
    timeline["max_incidence_rad"] = [0.0] * len(frames)
    timeline["measurability_summary"] = [[0, 0, 0] for _ in frames]
    timeline.setdefault("backend", "local_edit")
    timeline.setdefault("schema_version", "1.0")
    timeline.setdefault("plan_version", str(trajectory.get("plan_version") or ""))
    timeline["parity"] = "not_evaluated"
    timeline["timeline_digest"] = timeline_digest(timeline["sample_times_s"], frames)
    clone["simulation_timeline"] = timeline


def _sync_simulation_block(clone: Dict[str, Any]) -> None:
    simulation = clone.get("simulation")
    if not isinstance(simulation, Mapping):
        return
    simulation = copy.deepcopy(dict(simulation))
    timeline = clone.get("simulation_timeline")
    if isinstance(timeline, Mapping):
        simulation["timeline"] = copy.deepcopy(dict(timeline))
        simulation["timeline_digest"] = timeline.get("timeline_digest")
        simulation["frame_count"] = timeline.get("frame_count")
        simulation["total_time_s"] = timeline.get("total_time_s")
        simulation["time_basis"] = timeline.get("time_basis")
    simulation["status"] = "not_evaluated"
    simulation["code"] = "local_edit"
    simulation["proof_status"] = "local_edit"
    simulation["failures"] = []
    simulation["hard_failure_frames"] = 0
    simulation["unreachable_frames"] = 0
    warnings = simulation.get("warnings")
    warnings = list(warnings) if isinstance(warnings, (list, tuple)) else []
    if _LOCAL_EDIT_WARNING not in warnings:
        warnings.append(_LOCAL_EDIT_WARNING)
    simulation["warnings"] = warnings
    clone["simulation"] = simulation


def _close_export_gate(clone: Dict[str, Any]) -> None:
    gate = clone.get("export_gate")
    if not isinstance(gate, Mapping):
        return
    gate = copy.deepcopy(dict(gate))
    gate["allowed"] = False
    reasons = [str(item) for item in (gate.get("blocking_reasons") or [])]
    if _LOCAL_EDIT_WARNING not in reasons:
        reasons.append(_LOCAL_EDIT_WARNING)
    gate["blocking_reasons"] = reasons
    clone["export_gate"] = gate


def _finalize(
    clone: Dict[str, Any], trajectory: Dict[str, Any], op: str
) -> Dict[str, Any]:
    waypoints = trajectory["waypoints"]
    positions = waypoint_positions(trajectory)
    total_travel = 0.0
    for index, waypoint in enumerate(waypoints):
        if index == 0:
            waypoint["travel_from_prev_mm"] = 0.0
            continue
        distance = _distance(positions[index], positions[index - 1])
        waypoint["travel_from_prev_mm"] = float(distance)
        total_travel += distance
    trajectory["total_travel_mm"] = float(total_travel)
    trajectory["measurement_station_count"] = len(waypoints)

    previous = trajectory.get("local_edit")
    revision = 0
    if isinstance(previous, Mapping):
        revision = int(_number(previous.get("revision"), 0.0))
    trajectory["local_edit"] = {
        "edited": True,
        "revision": max(0, revision) + 1,
        "verified": False,
        "last_operation": str(op),
        "note": _LOCAL_EDIT_NOTE,
    }
    warnings = trajectory.get("warnings")
    warnings = list(warnings) if isinstance(warnings, (list, tuple)) else []
    if _LOCAL_EDIT_WARNING not in warnings:
        warnings.append(_LOCAL_EDIT_WARNING)
    trajectory["warnings"] = warnings

    _rebuild_timeline(clone, trajectory)
    _sync_simulation_block(clone)

    timing = clone.get("motion_timing")
    if isinstance(timing, Mapping):
        timing = copy.deepcopy(dict(timing))
        timing.pop("waypoint_times_s", None)
        clone["motion_timing"] = timing

    _close_export_gate(clone)
    return clone


# ---------------------------------------------------------------------------
# Public edit operations
# ---------------------------------------------------------------------------
def replace_waypoint(
    payload: Mapping[str, Any],
    index: int,
    q_rad: Optional[Sequence[float]] = None,
    *,
    sensor_pose: Optional[Mapping[str, Any]] = None,
    link_frames: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Replaces one waypoint's joints / sensor pose (returns a new payload).

    ``q_rad``, ``sensor_pose`` and ``link_frames`` are optional; whatever is
    omitted keeps the existing value.  When ``link_frames`` is given and
    ``sensor_pose`` is not, the pose is read from the chain's last frame.
    """
    clone, trajectory = _clone_payload(payload)
    waypoints = _require_waypoints(trajectory)
    old_count = len(waypoints)
    position = _check_index(index, old_count)
    existing = waypoints[position] if isinstance(waypoints[position], dict) else dict(waypoints[position])

    q_new = _normalize_q(q_rad) if q_rad is not None else None
    frames_new = _normalize_frames(link_frames) if link_frames is not None else None
    pose_new: Optional[Dict[str, Any]] = None
    if sensor_pose is not None:
        pose_new = _normalize_sensor_pose(sensor_pose)
        if pose_new is None:
            raise ValueError("sensor_pose 无效：需要 position_mm 与 orientation")
    elif frames_new is not None:
        pose_new = _pose_from_frames(frames_new)
        if pose_new is None:
            raise ValueError("link_frames 末帧无效")

    if q_new is not None:
        existing["q_rad"] = list(q_new)
    if pose_new is not None:
        existing["sensor_pose"] = pose_new
    existing["coverage_gain"] = 0.0
    previous = waypoints[position - 1] if position > 0 else None
    existing["cumulative_coverage"] = (
        _number(previous.get("cumulative_coverage"), 0.0)
        if isinstance(previous, Mapping)
        else 0.0
    )
    existing["is_measurement"] = bool(existing.get("is_measurement", True))
    existing.setdefault("external_axis_values", [])
    waypoints[position] = existing

    station_frames_new: Optional[List[List[List[float]]]] = None
    station_frames = clone.get("station_link_frames")
    if frames_new is not None:
        station_frames_new = frames_new
    elif pose_new is not None and isinstance(station_frames, list) and 0 <= position < len(station_frames):
        station_frames_new = _frames_with_pose(station_frames[position], pose_new)

    own_positions = [_waypoint_position(waypoint) for waypoint in waypoints]
    own_segments = _replace_segments(
        trajectory, old_count, position, waypoints, own_positions
    )
    trajectory["segments"] = own_segments
    trajectory["waypoints"] = waypoints

    _sync_station_arrays(clone, "replace", position, q_new, station_frames_new)
    _sync_coverage(clone, "replace", position, len(waypoints))
    _sync_marker_visibility(clone, "replace", position, len(waypoints))
    return _finalize(clone, trajectory, "replace")


def insert_waypoint(
    payload: Mapping[str, Any],
    index: int,
    q_rad: Optional[Sequence[float]] = None,
    *,
    sensor_pose: Optional[Mapping[str, Any]] = None,
    link_frames: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Inserts a new waypoint so that it ends up at ``index`` (0..n).

    The new point is always a measurement station (``is_measurement=True``).
    Missing joints / pose are copied from the previous waypoint (or the first
    one when inserting at the head).  The segments touching the new point are
    rebuilt without a collision claim.
    """
    clone, trajectory = _clone_payload(payload)
    waypoints = _require_waypoints(trajectory)
    old_count = len(waypoints)
    position = _check_index(index, old_count, allow_end=True)

    neighbour_index = position - 1 if position > 0 else 0
    neighbour = (
        waypoints[neighbour_index]
        if 0 <= neighbour_index < old_count
        else None
    )

    q_new: List[float]
    if q_rad is not None:
        q_new = _normalize_q(q_rad)
    elif neighbour is not None:
        q_new = _waypoint_q(neighbour)
    else:  # pragma: no cover - _require_waypoints guarantees non-empty
        q_new = []

    frames_new = _normalize_frames(link_frames) if link_frames is not None else None
    pose_new: Optional[Dict[str, Any]] = None
    if sensor_pose is not None:
        pose_new = _normalize_sensor_pose(sensor_pose)
        if pose_new is None:
            raise ValueError("sensor_pose 无效：需要 position_mm 与 orientation")
    elif frames_new is not None:
        pose_new = _pose_from_frames(frames_new)
        if pose_new is None:
            raise ValueError("link_frames 末帧无效")
    elif neighbour is not None and isinstance(neighbour.get("sensor_pose"), Mapping):
        pose_new = _normalize_sensor_pose(neighbour.get("sensor_pose"))
    if pose_new is None:
        raise ValueError("插入轨迹点缺少传感器位姿")

    previous = waypoints[position - 1] if position > 0 else None
    inherited_axes = (
        copy.deepcopy(neighbour.get("external_axis_values"))
        if neighbour is not None and _is_sequence(neighbour.get("external_axis_values"))
        else []
    )
    new_waypoint: Dict[str, Any] = {
        "coverage_gain": 0.0,
        "cumulative_coverage": (
            _number(previous.get("cumulative_coverage"), 0.0)
            if isinstance(previous, Mapping)
            else 0.0
        ),
        "external_axis_values": inherited_axes,
        "is_measurement": True,
        "q_rad": list(q_new),
        "sensor_pose": pose_new,
        "source_pose_index": (
            neighbour.get("source_pose_index")
            if isinstance(neighbour, Mapping)
            else None
        ),
        "travel_from_prev_mm": 0.0,
    }
    waypoints.insert(position, new_waypoint)

    station_frames_new: Optional[List[List[List[float]]]] = None
    station_frames = clone.get("station_link_frames")
    if frames_new is not None:
        station_frames_new = frames_new
    elif isinstance(station_frames, list):
        source_frames = None
        if 0 <= neighbour_index < len(station_frames):
            source_frames = station_frames[neighbour_index]
        elif 0 <= position < len(station_frames):
            source_frames = station_frames[position]
        if source_frames is not None:
            copied_frames = _loose_frames(source_frames)
            if copied_frames:
                station_frames_new = _frames_with_pose(copied_frames, pose_new) or copied_frames

    positions = [_waypoint_position(waypoint) for waypoint in waypoints]
    trajectory["segments"] = _insert_segments(
        trajectory, old_count, position, waypoints, positions
    )
    trajectory["waypoints"] = waypoints

    _sync_station_arrays(clone, "insert", position, q_new, station_frames_new)
    _sync_coverage(clone, "insert", position, len(waypoints))
    _sync_marker_visibility(clone, "insert", position, len(waypoints))
    return _finalize(clone, trajectory, "insert")


def remove_waypoint(payload: Mapping[str, Any], index: int) -> Dict[str, Any]:
    """Removes one waypoint (returns a new payload).

    The last remaining waypoint cannot be removed: a trajectory needs at least
    one station for playback and station stepping to mean anything.
    """
    clone, trajectory = _clone_payload(payload)
    waypoints = _require_waypoints(trajectory)
    old_count = len(waypoints)
    position = _check_index(index, old_count)
    if old_count <= 1:
        raise ValueError("至少保留一个轨迹点，不能删除最后一个轨迹点")
    waypoints.pop(position)

    positions = [_waypoint_position(waypoint) for waypoint in waypoints]
    trajectory["segments"] = _remove_segments(
        trajectory, old_count, position, waypoints, positions
    )
    trajectory["waypoints"] = waypoints

    _sync_station_arrays(clone, "remove", position, None, None)
    _sync_coverage(clone, "remove", position, len(waypoints))
    _sync_marker_visibility(clone, "remove", position, len(waypoints))
    return _finalize(clone, trajectory, "remove")
