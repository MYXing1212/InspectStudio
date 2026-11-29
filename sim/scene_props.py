# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Physical 3D props for the Studio scene: Tracker bodies and TCP scanner.

The planner only needs camera poses, so the frozen payload stores Tracker as
four coordinate frames and the scanner as a tool frame.  The viewer adds
solid bodies around those frames so an operator can *see* the sensors in the
3D canvas, the way they would in an industrial robot simulator.

Everything is expressed in millimetres, world frame Z-up.  A camera frame is
local -Z forward / +Y up (ROS/Open3D camera convention); helper functions
below convert that into world geometry without touching the planner.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from sim import sensor_views

__all__ = [
    "COLOR_TRACKER_BODY",
    "COLOR_TRACKER_LENS",
    "COLOR_SCANNER_BODY",
    "COLOR_SCANNER_LENS",
    "COLOR_SCANNER_FOV",
    "build_tracker_props",
    "build_scanner_prop",
    "pose_to_matrix",
    "camera_frustum_lines",
]

COLOR_TRACKER_BODY: Tuple[float, float, float] = (0.24, 0.16, 0.34)
COLOR_TRACKER_LENS: Tuple[float, float, float] = (0.62, 0.34, 0.78)
COLOR_SCANNER_BODY: Tuple[float, float, float] = (0.13, 0.16, 0.21)
COLOR_SCANNER_LENS: Tuple[float, float, float] = (0.92, 0.40, 0.08)
COLOR_SCANNER_FOV: Tuple[float, float, float] = (0.95, 0.62, 0.20)


def pose_to_matrix(pose: Mapping[str, Any]) -> np.ndarray:
    """Returns the 4x4 world transform of a camera pose dict."""
    transform = np.eye(4, dtype=float)
    rotation = sensor_views.quaternion_to_matrix(
        pose.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
    )
    transform[:3, :3] = rotation
    transform[:3, 3] = np.asarray(
        pose.get("position_mm", [0.0, 0.0, 0.0]), dtype=float
    ).reshape(3)
    return transform


def _place(
    o3d: Any,
    geometry: Any,
    transform: np.ndarray,
    local: np.ndarray,
    rotation: np.ndarray,
) -> Any:
    """Moves a primitive from camera-local coordinates into the world frame."""
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = local
    geometry.transform(transform @ matrix)
    return geometry


def _tint(geometry: Any, colour: Sequence[float]) -> Any:
    """Paints vertex colours so Filament cannot fall back to plain white."""
    try:
        geometry.paint_uniform_color([float(value) for value in colour[:3]])
    except (AttributeError, TypeError):  # LineSet keeps its segment colours
        pass
    return geometry


def _box(o3d: Any, size: Sequence[float], centre: Sequence[float]) -> Any:
    mesh = o3d.geometry.TriangleMesh.create_box(
        width=float(size[0]), height=float(size[1]), depth=float(size[2])
    )
    mesh.translate(np.asarray(centre, dtype=float) - np.asarray(size, dtype=float) / 2.0)
    return mesh


def _cylinder_z(o3d: Any, radius: float, length: float, centre: Sequence[float]) -> Any:
    """Cylinder whose axis is local +Z, centred at ``centre``."""
    mesh = o3d.geometry.TriangleMesh.create_cylinder(
        radius=float(radius), height=float(length), resolution=24
    )
    mesh.translate(np.asarray(centre, dtype=float))
    return mesh


def camera_frustum_lines(
    transform: np.ndarray,
    fov_deg: float = 55.0,
    length_mm: float = 420.0,
    aspect: float = 1.6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Four frustum rays from a camera pose (local -Z forward)."""
    half_angle = math.radians(float(fov_deg)) / 2.0
    half_h = float(length_mm) * math.tan(half_angle)
    half_w = half_h * float(aspect)
    corners = np.array(
        [
            [-half_w, -half_h, -length_mm],
            [half_w, -half_h, -length_mm],
            [half_w, half_h, -length_mm],
            [-half_w, half_h, -length_mm],
        ],
        dtype=float,
    )
    origin = transform[:3, 3]
    ends = (transform[:3, :3] @ corners.T).T + origin
    points = np.vstack([np.tile(origin, (4, 1)), ends])
    segments = np.array([[index, index + 4] for index in range(4)], dtype=int)
    return points, segments


def build_tracker_props(
    o3d: Any, cameras: Sequence[Mapping[str, Any]]
) -> List[Tuple[str, Any, Tuple[float, float, float]]]:
    """Creates a body, lens and floor stand for each fixed Tracker camera.

    Each camera is a small stereo head mounted on a column at the recorded
    pose.  The body's front face points along local -Z, matching the camera
    frame the planner uses for visibility checks.
    """
    props: List[Tuple[str, Any, Tuple[float, float, float]]] = []
    for index, camera in enumerate(cameras):
        transform = pose_to_matrix(camera)
        rotation = transform[:3, :3]
        head = _place(
            o3d,
            _box(o3d, (110.0, 78.0, 86.0), (0.0, 0.0, -20.0)),
            transform,
            np.zeros(3),
            rotation,
        )
        props.append((f"tracker_body_{index}", head, COLOR_TRACKER_BODY))
        # Two lenses, separated along camera-local X (stereo baseline).
        baseline = float(camera.get("baseline_mm", 90.0)) or 90.0
        for eye, sign in (("l", -1.0), ("r", 1.0)):
            lens = _cylinder_z(o3d, 19.0, 26.0, (0.0, 0.0, 0.0))
            lens.rotate(
                o3d.geometry.get_rotation_matrix_from_axis_angle(
                    np.array([math.pi / 2.0, 0.0, 0.0])
                ),
                np.zeros(3),
            )
            lens = _place(
                o3d,
                lens,
                transform,
                np.array([sign * baseline / 2.0, 0.0, -68.0]),
                rotation,
            )
            props.append((f"tracker_lens_{index}_{eye}", lens, COLOR_TRACKER_LENS))
        # Stand: vertical column from the head down to the floor plus a base.
        origin = transform[:3, 3]
        height = max(20.0, float(origin[2]))
        column = o3d.geometry.TriangleMesh.create_cylinder(
            radius=17.0, height=height, resolution=20
        )
        column.translate(np.array([origin[0], origin[1], height / 2.0]))
        props.append((f"tracker_stand_{index}", column, COLOR_TRACKER_BODY))
        base = o3d.geometry.TriangleMesh.create_cylinder(
            radius=52.0, height=12.0, resolution=28
        )
        base.translate(np.array([origin[0], origin[1], 6.0]))
        props.append((f"tracker_base_{index}", base, COLOR_TRACKER_BODY))
    return [
        (name, _tint(geometry, colour), colour) for name, geometry, colour in props
    ]


def build_scanner_prop(
    o3d: Any,
    tool_frame: Sequence[Sequence[float]],
    *,
    focus: Sequence[float] | None = None,
    fov_deg: float = 55.0,
) -> List[Tuple[str, Any, Tuple[float, float, float], str]]:
    """Creates a structured-light scanner mounted at the robot's tool flange.

    ``tool_frame`` is the last URDF link frame (4x4, mm).  The scanner hangs
    90 mm along local +Z from the flange, so it stays attached for every joint
    angle.  A translucent-looking frustum line set shows the measurement
    volume; the returned shader tells the caller to draw it as an unlit line.
    """
    frame = np.asarray(tool_frame, dtype=float).reshape(4, 4)
    props: List[Tuple[str, Any, Tuple[float, float, float], str]] = []
    neck = _place(
        o3d,
        _cylinder_z(o3d, 16.0, 72.0, (0.0, 0.0, 36.0)),
        frame,
        np.zeros(3),
        frame[:3, :3],
    )
    props.append(("scanner_mount", neck, COLOR_SCANNER_LENS, "defaultLit"))
    body = _place(
        o3d,
        _box(o3d, (108.0, 72.0, 52.0), (0.0, 0.0, 100.0)),
        frame,
        np.zeros(3),
        frame[:3, :3],
    )
    props.append(("scanner_body", body, COLOR_SCANNER_BODY, "defaultLit"))
    for eye, sign in (("proj", -1.0), ("cam", 1.0)):
        lens = _cylinder_z(o3d, 13.0, 18.0, (0.0, 0.0, 0.0))
        lens.rotate(
            o3d.geometry.get_rotation_matrix_from_axis_angle(
                np.array([math.pi / 2.0, 0.0, 0.0])
            ),
            np.zeros(3),
        )
        lens = _place(
            o3d,
            lens,
            frame,
            np.array([sign * 38.0, 0.0, 108.0]),
            frame[:3, :3],
        )
        props.append((f"scanner_lens_{eye}", lens, COLOR_SCANNER_LENS, "defaultLit"))

    # Aim the frustum at the workpiece centre when one is supplied; otherwise
    # point along the tool's local -Z.
    if focus is not None:
        from sim.sensor_views import look_at_camera_pose

        flange_pose = sensor_views.station_camera_pose(frame, offset_mm=(0.0, 0.0, 100.0))
        pose = look_at_camera_pose(flange_pose["position_mm"], focus)
        frustum_transform = pose_to_matrix(pose)
    else:
        frustum_transform = np.array(frame, dtype=float, copy=True)
        frustum_transform[:3, :3] = frustum_transform[:3, :3] @ np.array(
            [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]
        )
    points, segments = camera_frustum_lines(frustum_transform, fov_deg=fov_deg)
    fov = o3d.geometry.LineSet()
    fov.points = o3d.utility.Vector3dVector(points)
    fov.lines = o3d.utility.Vector2iVector(segments)
    fov.paint_uniform_color(list(COLOR_SCANNER_FOV))
    props.append(("scanner_fov", fov, COLOR_SCANNER_FOV, "unlitLine"))
    return [
        (name, _tint(geometry, colour), colour, shader)
        for name, geometry, colour, shader in props
    ]


def fit_camera_to_bounds(
    bounds_min: Sequence[float],
    bounds_max: Sequence[float],
    fov_deg: float = 50.0,
    minimum_mm: float = 600.0,
    maximum_mm: float = 3200.0,
) -> Tuple[np.ndarray, float]:
    """Returns a camera target and distance framing the given AABB."""
    low = np.asarray(bounds_min, dtype=float).reshape(3)
    high = np.asarray(bounds_max, dtype=float).reshape(3)
    centre = (low + high) / 2.0
    radius = float(np.linalg.norm(high - low)) / 2.0
    half_angle = max(1e-3, math.radians(float(fov_deg)) / 2.0)
    distance = radius / math.tan(half_angle) * 1.35
    return centre, float(max(minimum_mm, min(maximum_mm, distance)))
