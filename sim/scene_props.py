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
    "COLOR_CAGE_FRAME",
    "COLOR_CAGE_MARKER",
    "build_tracker_props",
    "build_scanner_prop",
    "cage_kwargs_from_dataset",
    "pose_to_matrix",
    "camera_frustum_lines",
]

COLOR_TRACKER_BODY: Tuple[float, float, float] = (0.24, 0.16, 0.34)
COLOR_TRACKER_LENS: Tuple[float, float, float] = (0.62, 0.34, 0.78)
COLOR_SCANNER_BODY: Tuple[float, float, float] = (0.13, 0.16, 0.21)
COLOR_SCANNER_LENS: Tuple[float, float, float] = (0.92, 0.40, 0.08)
COLOR_SCANNER_FOV: Tuple[float, float, float] = (0.95, 0.62, 0.20)
#: Cool blue-grey carbon-fibre wireframe for the tool-mounted ball cage. Kept
#: *darker* than the marker beads on purpose: a bright wireframe competes with
#: the amber spheres and both read as one pale blob. Darkening the frame to
#: this level measured +21% marker/frame contrast under the studio lighting
#: while still separating cleanly from the (0.09, 0.11, 0.15) background.
COLOR_CAGE_FRAME: Tuple[float, float, float] = (0.30, 0.34, 0.42)
#: Amber spheres on the cage. Deliberately *deeper* than the nominal
#: (1.00, 0.72, 0.12): Filament's tone map lifts bright saturated colours
#: toward white, so that value rendered as a pale cream (232, 215, 136).
#: Rendering an isolated bead with this input produces ~(227, 180, 38), which
#: restores the intended amber hue after tone mapping.
COLOR_CAGE_MARKER: Tuple[float, float, float] = (0.80, 0.35, 0.00)

#: Visual defaults. They are deliberately independent of the planner's
#: visibility model: this cage is a *visual* aid attached to the tool frame.
#: The sizes are chosen for legibility at the default ~1650 mm camera distance
#: (a 4 mm bead projected only ~3 px there, which read as "no markers"); a
#: valid config value still overrides these. Marker beads are drawn unlit so
#: their saturated amber never washes out under the scene's strong key light.
DEFAULT_CAGE_RADIUS_MM = 95.0
DEFAULT_CAGE_MARKER_COUNT = 20
DEFAULT_CAGE_MARKER_RADIUS_MM = 7.0
#: Cage centre in tool-frame-local coordinates (matches the scanner body).
_CAGE_CENTRE_LOCAL = (0.0, 0.0, 100.0)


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
) -> Any:
    """Moves a primitive from frame-local coordinates into the world frame.

    ``geometry`` must already be built in the target frame's local coordinates
    (including its own offset and any intrinsic rotation).  Deliberately no
    ``rotation`` parameter: an earlier version took one and every caller passed
    ``transform[:3, :3]`` again, so the transform applied ``R @ [R | local]`` --
    the offset moved correctly but the primitive's own vertices were rotated
    twice.  That put the scanner body 100 mm off to the side of the flange and
    left it floating beside the arm, and the tracker bodies ended up rotated
    against their own lenses.  One authority for the frame, no second guess.
    """
    matrix = np.eye(4, dtype=float)
    matrix[:3, 3] = local
    geometry.transform(transform @ matrix)
    return geometry


def _tint(geometry: Any, colour: Sequence[float]) -> Any:
    """Paints vertex colours so Filament cannot fall back to plain white.

    Open3D's ``create_box`` / ``create_cylinder`` / ``create_sphere`` return
    meshes **without** normals. Filament's lit shader then logs "using a shader
    with lighting but geometry has no normals" on every single frame (hundreds
    of warnings per second) and shades the prop flat. Every primitive in this
    module funnels through here, so computing the normals once at the choke
    point fixes all props; ``LineSet`` has no ``compute_vertex_normals`` and is
    skipped by the ``getattr`` guard.
    """
    compute = getattr(geometry, "compute_vertex_normals", None)
    has_normals = getattr(geometry, "has_vertex_normals", None)
    if callable(compute) and callable(has_normals) and not has_normals():
        compute()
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
        head = _place(
            o3d,
            _box(o3d, (110.0, 78.0, 86.0), (0.0, 0.0, -20.0)),
            transform,
            np.zeros(3),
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


def fibonacci_sphere_points(
    count: int, radius: float, centre: Sequence[float] = (0.0, 0.0, 0.0)
) -> np.ndarray:
    """Evenly distributed points on a sphere (deterministic Fibonacci spiral).

    Returns an ``(N, 3)`` array in the caller's local frame. This is the same
    layout rule as the planner's ``scene_builder._marker_layout``; the visual
    cage simply uses its own, legible marker count.
    """
    total = max(1, int(count))
    origin = np.asarray(centre, dtype=float).reshape(3)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    points: List[List[float]] = []
    for index in range(total):
        y = 1.0 - (2.0 * index) / (total - 1) if total > 1 else 0.0
        ring = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden_angle * index
        points.append(
            [
                float(radius * ring * math.cos(theta) + origin[0]),
                float(radius * y + origin[1]),
                float(radius * ring * math.sin(theta) + origin[2]),
            ]
        )
    return np.asarray(points, dtype=float)


def _cage_wireframe(o3d: Any, radius: float, centre: Sequence[float]) -> Any:
    """Latitude/longitude LineSet forming an open, see-through cage.

    A solid sphere would hide the marker beads and the scanner behind it; the
    wireframe keeps the cage readable from every orbit angle without adding a
    renderer rebuild (it is ordinary scene geometry).
    """
    origin = np.asarray(centre, dtype=float).reshape(3)
    points: List[List[float]] = []
    segments: List[List[int]] = []

    def _ring(samples: int) -> Tuple[int, int]:
        first = len(points)
        for index in range(samples):
            angle = 2.0 * math.pi * index / samples
            points.append([math.cos(angle), math.sin(angle), 0.0])
        return first, first + samples

    # Meridians: sample a half great circle for each azimuth.
    meridians = 12
    arc_samples = 24
    for index in range(meridians):
        azimuth = 2.0 * math.pi * index / meridians
        first = len(points)
        for step in range(arc_samples + 1):
            latitude = -math.pi / 2.0 + math.pi * step / arc_samples
            ring = math.cos(latitude)
            points.append(
                [
                    ring * math.cos(azimuth),
                    ring * math.sin(azimuth),
                    math.sin(latitude),
                ]
            )
        segments.extend(
            [first + step, first + step + 1] for step in range(arc_samples)
        )

    # Parallels: closed latitude rings, including the equator.
    for latitude_deg in (-60.0, -30.0, 0.0, 30.0, 60.0):
        latitude = math.radians(latitude_deg)
        ring = math.cos(latitude)
        first, end = _ring(48)
        for index in range(first, end):
            x, y, _ = points[index]
            points[index] = [
                radius * ring * x + origin[0],
                radius * ring * y + origin[1],
                radius * math.sin(latitude) + origin[2],
            ]
        segments.extend(
            [first + index, first + ((index + 1) % 48)] for index in range(48)
        )

    # Meridian points were added before the parallels; scale them in place.
    meridian_count = meridians * (arc_samples + 1)
    for index in range(meridian_count):
        x, y, z = points[index]
        points[index] = [
            radius * x + origin[0],
            radius * y + origin[1],
            radius * z + origin[2],
        ]

    cage = o3d.geometry.LineSet()
    cage.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=float))
    cage.lines = o3d.utility.Vector2iVector(np.asarray(segments, dtype=int))
    return cage


def build_scanner_prop(
    o3d: Any,
    tool_frame: Sequence[Sequence[float]],
    *,
    focus: Sequence[float] | None = None,
    fov_deg: float = 55.0,
    cage_radius_mm: float | None = None,
    marker_count: int | None = None,
    marker_radius_mm: float | None = None,
) -> List[Tuple[str, Any, Tuple[float, float, float], str]]:
    """Creates a structured-light scanner mounted at the robot's tool flange.

    ``tool_frame`` is the last URDF link frame (4x4, mm).  The scanner hangs
    90 mm along local +Z from the flange, so it stays attached for every joint
    angle.  A translucent-looking frustum line set shows the measurement
    volume; the returned shader tells the caller to draw it as an unlit line.

    A ball-cage wireframe with Fibonacci-distributed marker beads is mounted
    on the same tool frame, so the operator can actually see the tracked
    target and its markers move with the arm. Cage radius, marker count and
    bead radius come from the optional config-driven arguments; absent or
    invalid values fall back to the legible visual defaults.
    """
    radius = float(cage_radius_mm) if cage_radius_mm and cage_radius_mm > 0 else DEFAULT_CAGE_RADIUS_MM
    count = int(marker_count) if marker_count and marker_count > 0 else DEFAULT_CAGE_MARKER_COUNT
    bead = (
        float(marker_radius_mm)
        if marker_radius_mm and marker_radius_mm > 0
        else DEFAULT_CAGE_MARKER_RADIUS_MM
    )
    frame = np.asarray(tool_frame, dtype=float).reshape(4, 4)
    props: List[Tuple[str, Any, Tuple[float, float, float], str]] = []
    neck = _place(
        o3d,
        _cylinder_z(o3d, 16.0, 72.0, (0.0, 0.0, 36.0)),
        frame,
        np.zeros(3),
    )
    props.append(("scanner_mount", neck, COLOR_SCANNER_LENS, "defaultLit"))
    body = _place(
        o3d,
        _box(o3d, (108.0, 72.0, 52.0), (0.0, 0.0, 100.0)),
        frame,
        np.zeros(3),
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
        )
        props.append((f"scanner_lens_{eye}", lens, COLOR_SCANNER_LENS, "defaultLit"))

    # Tool-mounted ball cage: an open lat/long wireframe plus solid marker
    # beads. Both are transformed by ``frame`` so they follow every joint.
    cage = _cage_wireframe(o3d, radius, _CAGE_CENTRE_LOCAL)
    cage.transform(frame)
    props.append(("scanner_cage_frame", _tint(cage, COLOR_CAGE_FRAME),
                  COLOR_CAGE_FRAME, "unlitLine"))
    marker_centres = fibonacci_sphere_points(count, radius, _CAGE_CENTRE_LOCAL)
    for index, centre in enumerate(marker_centres):
        bead_mesh = o3d.geometry.TriangleMesh.create_sphere(
            radius=bead, resolution=12
        )
        bead_mesh = _place(o3d, bead_mesh, frame, centre)
        props.append((
            f"scanner_cage_marker_{index}",
            _tint(bead_mesh, COLOR_CAGE_MARKER),
            COLOR_CAGE_MARKER,
            "defaultUnlit",
        ))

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


def cage_kwargs_from_dataset(dataset: Mapping[str, Any] | None) -> Dict[str, Any]:
    """Optional tool-cage visual overrides from a scene dataset.

    The planner's ``ball_cage`` fields are frequently ``null`` (uncalibrated),
    so absent/invalid values are simply omitted and ``build_scanner_prop``
    uses its legible visual defaults. This never feeds back into planning.
    """
    cfg = (dataset or {}).get("ball_cage") or {}
    if not isinstance(cfg, Mapping):
        return {}
    params = cfg.get("layout_params") or {}
    kwargs: Dict[str, Any] = {}
    radius = cfg.get("radius_mm") or (params.get("radius_mm") if isinstance(params, Mapping) else None)
    if isinstance(radius, (int, float)) and radius > 0:
        kwargs["cage_radius_mm"] = float(radius)
    count = cfg.get("marker_count")
    if isinstance(count, int) and count > 0:
        kwargs["marker_count"] = count
    diameter = cfg.get("marker_diameter_mm")
    if isinstance(diameter, (int, float)) and diameter > 0:
        kwargs["marker_radius_mm"] = float(diameter) / 2.0
    return kwargs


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
