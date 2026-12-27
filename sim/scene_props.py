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

#: Props that need a specular response rather than the flat matte finish used
#: for targets and coverage overlays.  Carbon shell, machined panels, alloy
#: lens barrel: without a highlight the whole tool reads as one black blob.
GLOSSY_SCANNER_PROPS = frozenset({
    "scanner_body",
    "scanner_mount",
    "scanner_head",
    "scanner_cage_frame",
    "scanner_cage_pods",
    "scanner_cage_spokes",
})

__all__ = [
    "COLOR_TRACKER_BODY",
    "COLOR_TRACKER_LENS",
    "COLOR_TRACKER_MODULE",
    "COLOR_SCANNER_BODY",
    "COLOR_SCANNER_MOUNT",
    "COLOR_SCANNER_LENS",
    "COLOR_SCANNER_CAM",
    "COLOR_SCANNER_FOV",
    "COLOR_CAGE_FRAME",
    "COLOR_CAGE_POD",
    "COLOR_CAGE_MARKER",
    "COLOR_CAGE_MARKER_SOCKET",
    "COLOR_CAGE_GLOW",
    "GLOSSY_SCANNER_PROPS",
    "COLOR_TRAJECTORY",
    "COLOR_TRAJECTORY_IDLE",
    "DEFAULT_CAGE_MARKER_COUNT",
    "DEFAULT_CAGE_MARKER_RADIUS_MM",
    "DEFAULT_CAGE_MARKER_THICKNESS_MM",
    "build_tracker_props",
    "build_door_fixture_props",
    "tracker_pivot",
    "tracker_base_frame",
    "build_scanner_prop",
    "build_turntable_prop",
    "build_trajectory_prop",
    "ball_cage_lattice",
    "cage_faces",
    "marker_radius_for",
    "cage_kwargs_from_dataset",
    "cage_marker_world_positions",
    "cage_marker_world_normals",
    "pose_to_matrix",
    "camera_frustum_lines",
    "measurement_volume_lines",
]

#: Crossbar tracker housing: dark anodised metal, matching the product photo.
COLOR_TRACKER_BODY: Tuple[float, float, float] = (0.16, 0.17, 0.19)
#: Lens ring: deep red/magenta coating as on the reference stereo heads.
COLOR_TRACKER_LENS: Tuple[float, float, float] = (0.55, 0.08, 0.12)
#: Green status module in the centre of the crossbar.
COLOR_TRACKER_MODULE: Tuple[float, float, float] = (0.12, 0.55, 0.22)
COLOR_SCANNER_BODY: Tuple[float, float, float] = (0.055, 0.065, 0.082)
#: Flange collar on the wrist: anodised alloy, a step lighter than the barrel.
COLOR_SCANNER_MOUNT: Tuple[float, float, float] = (0.105, 0.112, 0.128)
#: Projector window: deep ruby-coated glass. A bright orange disc read as a
#: glowing lamp rather than an optical port.
COLOR_SCANNER_LENS: Tuple[float, float, float] = (0.260, 0.075, 0.095)
#: Camera window: dark blue-green coated glass.
COLOR_SCANNER_CAM: Tuple[float, float, float] = (0.070, 0.120, 0.230)
COLOR_SCANNER_FOV: Tuple[float, float, float] = (0.95, 0.62, 0.20)
#: Semantic scan-envelope zones (P1 visual legibility): green = optimal work
#: distance, amber = DOF envelope, red = DOF limits, cyan = grating direction.
COLOR_SCAN_OPTIMAL: Tuple[float, float, float] = (0.16, 0.86, 0.44)
COLOR_SCAN_DOF_LIMIT: Tuple[float, float, float] = (0.92, 0.24, 0.20)
COLOR_SCAN_GRATING: Tuple[float, float, float] = (0.12, 0.82, 0.95)
#: Laid-up carbon frame: ribs, node pucks, aperture lip and feet.  Kept dark
#: and desaturated: a bright frame competes with the white targets and the two
#: read as one pale blob.
COLOR_CAGE_FRAME: Tuple[float, float, float] = (0.026, 0.030, 0.036)
#: Node pods: the small convex caps bulging out of every frame vertex, one
#: step lighter than the carbon tubes so the two members separate at a glance.
COLOR_CAGE_POD: Tuple[float, float, float] = (0.052, 0.056, 0.062)
#: Retro-reflective target discs. These are *flat printed circles*, exactly what
#: the reference tooling shows: a matte near-white disc inside a dark bevelled
#: ring. They are thin cylinders, not spheres -- a sphere reads as a bearing
#: ball and is not what the tracker actually images.
COLOR_CAGE_MARKER: Tuple[float, float, float] = (0.93, 0.94, 0.90)
#: Dark green bezel printed around every target disc.
COLOR_CAGE_MARKER_SOCKET: Tuple[float, float, float] = (0.038, 0.078, 0.050)
#: Green LED ring in the two optical ports, plus the status pips on each pod.
COLOR_CAGE_GLOW: Tuple[float, float, float] = (0.10, 0.42, 0.26)
#: Hand-built trajectory: cyan against the planner's amber path, so "what I
#: taught" and "what the planner produced" never read as the same polyline.
COLOR_TRAJECTORY: Tuple[float, float, float] = (0.00, 0.62, 0.90)
COLOR_TRAJECTORY_IDLE: Tuple[float, float, float] = (0.00, 0.32, 0.48)
#: Door checking fixture: dark industrial blue frame, red toggle-clamp handles,
#: bright steel locating pins and black rubber contact pads.  The blue frame
#: separates the jig from the orange AUBO arm and the grey door panel.
COLOR_FIXTURE_FRAME: Tuple[float, float, float] = (0.045, 0.095, 0.170)
COLOR_FIXTURE_BEAM: Tuple[float, float, float] = (0.070, 0.140, 0.235)
COLOR_FIXTURE_CLAMP: Tuple[float, float, float] = (0.560, 0.070, 0.030)
COLOR_FIXTURE_STEEL: Tuple[float, float, float] = (0.460, 0.500, 0.550)
COLOR_FIXTURE_RUBBER: Tuple[float, float, float] = (0.022, 0.025, 0.030)

#: Visual defaults.  They are deliberately independent of the planner's
#: visibility model: this cage is a *visual* aid attached to the tool frame.
#: The sizes are chosen for legibility at the default ~1650 mm camera distance
#: (a 4 mm disc projected only ~3 px there, which read as "no markers").
#:
#: ``DEFAULT_CAGE_RADIUS_MM`` is the **circumradius of the frame**: the
#: distance from the geometric centre to a shell node.
DEFAULT_CAGE_RADIUS_MM = 125.0
#: The reference cage is an *open frame*: nothing but carbon tubes along the
#: 90 edges of a truncated icosahedron, with a small convex pod bulging out
#: of every one of the 60 nodes.  Every outer facet of a pod carries one flat
#: target disc, which is where 「数十个」 visible targets come from.
#: Seats per pod: the outward cap plus three side facets.
_CAGE_POD_SEATS = 4
_CAGE_NODE_COUNT = 60
DEFAULT_CAGE_MARKER_COUNT = _CAGE_NODE_COUNT * _CAGE_POD_SEATS
#: Disc radius (mm) at the default radius.  Sized for the pod facet, not for
#: the panel of the earlier closed shell -- the pods are small.
DEFAULT_CAGE_MARKER_RADIUS_MM = 6.0
#: Disc thickness (mm).  Thick enough to catch a rim highlight, thin enough
#: that it never reads as a target *ball*.
DEFAULT_CAGE_MARKER_THICKNESS_MM = 1.6
#: Cage centre in tool-frame-local coordinates, in *default-radius* units; the
#: geometry builders scale it with the radius.  The frame's rear pole lands
#: ~7 mm in front of the flange, so the ball never swallows the wrist link.
_CAGE_CENTRE_LOCAL = (0.0, 0.0, 100.0 + 0.26 * DEFAULT_CAGE_RADIUS_MM)
#: Scanner body centre: the instrument sits *inside* the frame, a little
#: behind its geometric centre so the lens pod can reach the front window.
_BODY_CENTRE_LOCAL = (0.0, 0.0, 100.0 + 0.30 * DEFAULT_CAGE_RADIUS_MM)
#: Body dimensions as fractions of the cage radius.
_BODY_RADIUS_RATIO = 0.260
_BODY_LENGTH_RATIO = 0.740
#: Frame proportions, as fractions of the cage radius.  The tubes span the gap
#: the pods leave on each edge, so tube + pod is one continuous member.
_TUBE_RADIUS_RATIO = 0.026
_POD_BASE_RATIO = 0.150
_POD_RISE_RATIO = 0.115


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


def _mesh_with_normals(
    o3d: Any,
    vertices: np.ndarray,
    triangles: np.ndarray,
    normals: np.ndarray,
) -> Any:
    """Builds a triangle mesh carrying explicit per-vertex normals.

    Open3D's ``create_box`` / ``create_cylinder`` share their primitive
    corners, so ``compute_vertex_normals`` blends adjacent faces: a box face
    gets diagonal corner normals (a brightness wedge sweeping across the face
    as the camera moves) and a cylinder cap leans towards its wall.  Lit in
    Filament those tilted normals read as blocky light/dark patches on the
    checking fixture.  Explicit normals pin every face flat / every cap planar
    while keeping the barrel smooth around its circumference.
    """
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(
        np.asarray(vertices, dtype=float).reshape(-1, 3)
    )
    mesh.triangles = o3d.utility.Vector3iVector(
        np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
    )
    mesh.vertex_normals = o3d.utility.Vector3dVector(
        np.asarray(normals, dtype=float).reshape(-1, 3)
    )
    return mesh


def _box(o3d: Any, size: Sequence[float], centre: Sequence[float]) -> Any:
    """Axis-aligned box with flat per-face normals (24 vertices / 12 tris).

    Four vertices per face carry the same outward normal, so each side is lit
    as one true plane.  A shared-corner box (Open3D's ``create_box``) averages
    the three meeting face normals into diagonal corner normals, which is what
    made the fixture boxes show view-dependent light/dark wedges.
    """
    sx, sy, sz = (float(value) for value in size)
    cx, cy, cz = (float(value) for value in centre)
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    z0, z1 = cz - hz, cz + hz
    faces = (
        ((1.0, 0.0, 0.0), ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1))),
        ((-1.0, 0.0, 0.0), ((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1))),
        ((0.0, 1.0, 0.0), ((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1))),
        ((0.0, -1.0, 0.0), ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1))),
        ((0.0, 0.0, 1.0), ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))),
        ((0.0, 0.0, -1.0), ((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0))),
    )
    vertices: List[Sequence[float]] = []
    normals: List[Sequence[float]] = []
    triangles: List[List[int]] = []
    for normal, corners in faces:
        base = len(vertices)
        vertices.extend(corners)
        normals.extend([normal] * 4)
        triangles.append([base, base + 1, base + 2])
        triangles.append([base, base + 2, base + 3])
    return _mesh_with_normals(
        o3d,
        np.asarray(vertices, dtype=float),
        np.asarray(triangles, dtype=int),
        np.asarray(normals, dtype=float),
    )


def _capped_cylinder_mesh(
    o3d: Any, radius: float, length: float, resolution: int = 24
) -> Any:
    """Closed cylinder along +Z: smooth barrel, flat caps, crisp rim normals.

    Side rings carry pure radial normals and the two end caps own separate rim
    copies with exact +-Z normals, so a cap never bends its shading towards
    the wall (the Open3D primitive shares the rim and tilts every cap normal
    to ~0.55 Z on a 24-gon).
    """
    r = float(radius)
    half = 0.5 * float(length)
    segments = max(3, int(resolution))
    angles = np.arange(segments, dtype=float) * (2.0 * math.pi / segments)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    nxt = (np.arange(segments) + 1) % segments

    radial = np.column_stack([cos_a, sin_a, np.zeros(segments)])
    bottom_ring = np.column_stack(
        [r * cos_a, r * sin_a, np.full(segments, -half)]
    )
    top_ring = np.column_stack([r * cos_a, r * sin_a, np.full(segments, half)])
    rows = np.arange(segments)
    side_vertices = np.vstack([bottom_ring, top_ring])
    side_normals = np.vstack([radial, radial])
    side_triangles = np.vstack(
        [
            np.column_stack([rows, nxt, segments + nxt]),
            np.column_stack([rows, segments + nxt, segments + rows]),
        ]
    )

    vertices_parts = [side_vertices]
    normals_parts = [side_normals]
    triangle_parts = [side_triangles]
    offset = len(side_vertices)
    for z_value, normal_z, flip in ((half, 1.0, False), (-half, -1.0, True)):
        rim = np.column_stack(
            [r * cos_a, r * sin_a, np.full(segments, z_value)]
        )
        cap_vertices = np.vstack([np.array([[0.0, 0.0, z_value]]), rim])
        cap_normals = np.tile(np.array([0.0, 0.0, normal_z]), (segments + 1, 1))
        center = np.zeros(segments, dtype=int)
        first = 1 + (nxt if flip else rows)
        second = 1 + (rows if flip else nxt)
        cap_triangles = np.column_stack([center, first, second]) + offset
        vertices_parts.append(cap_vertices)
        normals_parts.append(cap_normals)
        triangle_parts.append(cap_triangles)
        offset += len(cap_vertices)
    return _mesh_with_normals(
        o3d,
        np.vstack(vertices_parts),
        np.vstack(triangle_parts),
        np.vstack(normals_parts),
    )


def _cylinder_z(
    o3d: Any,
    radius: float,
    length: float,
    centre: Sequence[float],
    resolution: int = 24,
) -> Any:
    """Cylinder whose axis is local +Z, centred at ``centre``."""
    mesh = _capped_cylinder_mesh(o3d, radius, length, resolution)
    mesh.translate(np.asarray(centre, dtype=float).reshape(3))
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


def measurement_volume_lines(
    transform: np.ndarray,
    fov_width_deg: float,
    fov_height_deg: float,
    near_mm: float,
    far_mm: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rectangular measurement volume along local +Z (sensor convention).

    Returns ``(points, segments)`` with 8 points -- the near and far rectangle
    corners -- and 12 segments: the 4 corner rays plus the 4 edges of each
    end-cap rectangle.  This is the exact prism the kernel's
    ``AreaStructuredLightSensor`` tests a surface against (FOV pyramid
    truncated by the depth of field), drawn where the planner will measure.
    """
    near = float(near_mm)
    far = float(far_mm)
    if not (0.0 < near < far):
        near, far = 60.0, max(120.0, float(far_mm))
    half_w_near = near * math.tan(math.radians(float(fov_width_deg)) * 0.5)
    half_h_near = near * math.tan(math.radians(float(fov_height_deg)) * 0.5)
    half_w_far = far * math.tan(math.radians(float(fov_width_deg)) * 0.5)
    half_h_far = far * math.tan(math.radians(float(fov_height_deg)) * 0.5)

    def _quad(half_w: float, half_h: float, depth: float) -> np.ndarray:
        return np.array(
            [
                [-half_w, -half_h, depth],
                [half_w, -half_h, depth],
                [half_w, half_h, depth],
                [-half_w, half_h, depth],
            ],
            dtype=float,
        )

    near_corners = _quad(half_w_near, half_h_near, near)
    far_corners = _quad(half_w_far, half_h_far, far)
    rotation = np.asarray(transform, dtype=float)[:3, :3]
    origin = np.asarray(transform, dtype=float)[:3, 3]
    points = np.vstack(
        [
            (rotation @ near_corners.T).T + origin,
            (rotation @ far_corners.T).T + origin,
        ]
    )
    segments = np.vstack(
        [
            np.array([[index, index + 4] for index in range(4)], dtype=int),
            np.array([[index, (index + 1) % 4] for index in range(4)], dtype=int),
            np.array(
                [[4 + index, 4 + (index + 1) % 4] for index in range(4)], dtype=int
            ),
        ]
    )
    return points, segments


def measurement_volume_zones(
    transform: np.ndarray,
    fov_width_deg: float,
    fov_height_deg: float,
    near_mm: float,
    far_mm: float,
    optimal_fraction: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Colour-coded scan envelope: DOF limits, best working distance, grating.

    Returns ``(points, segments, colors)`` where each segment's two vertices
    carry the same RGB:

    * red   -- near / far depth-of-field caps (out of focus);
    * amber -- the four FOV corner rays spanning the DOF;
    * green -- the optimal working-distance rectangle (by default 45% into
      the DOF, matching the scanner's nominal stand-off), plus two lateral
      ticks so the plane reads even head-on;
    * cyan  -- the sensor's +Z normal / grating-projection arrow and two
      stripes on the optimal plane showing the grating direction (local X).

    Pure geometry/data so a unit test can assert the colour semantics and the
    arrow direction without a GPU.
    """
    near = float(near_mm)
    far = float(far_mm)
    if not (0.0 < near < far):
        near, far = 60.0, max(120.0, float(far_mm))
    best = near + (far - near) * max(0.1, min(0.9, float(optimal_fraction)))
    tan_w = math.tan(math.radians(float(fov_width_deg)) * 0.5)
    tan_h = math.tan(math.radians(float(fov_height_deg)) * 0.5)
    rotation = np.asarray(transform, dtype=float)[:3, :3]
    origin = np.asarray(transform, dtype=float)[:3, 3]

    def to_world(local: np.ndarray) -> np.ndarray:
        return (rotation @ np.asarray(local, dtype=float).T).T + origin

    def quad(depth: float) -> np.ndarray:
        hw, hh = depth * tan_w, depth * tan_h
        return to_world(
            np.array(
                [[-hw, -hh, depth], [hw, -hh, depth], [hw, hh, depth], [-hw, hh, depth]],
                dtype=float,
            )
        )

    near_cap, far_cap, best_cap = quad(near), quad(far), quad(best)
    pts: List[np.ndarray] = []
    segs: List[List[int]] = []
    cols: List[np.ndarray] = []

    def add(segment: np.ndarray, colour: Tuple[float, float, float]) -> None:
        start = len(pts)
        pts.extend([segment[0], segment[1]])
        segs.append([start, start + 1])
        rgb = np.asarray(colour, dtype=float)
        cols.extend([rgb, rgb])

    # DOF limits (red) and envelope rays (amber).
    for index in range(4):
        add(np.vstack([near_cap[index], far_cap[index]]), COLOR_SCANNER_FOV)
        add(
            np.vstack([near_cap[index], near_cap[(index + 1) % 4]]),
            COLOR_SCAN_DOF_LIMIT,
        )
        add(
            np.vstack([far_cap[index], far_cap[(index + 1) % 4]]),
            COLOR_SCAN_DOF_LIMIT,
        )
    # Optimal working-distance rectangle (green).
    for index in range(4):
        add(
            np.vstack([best_cap[index], best_cap[(index + 1) % 4]]),
            COLOR_SCAN_OPTIMAL,
        )
    # Two grating-direction stripes on the optimal plane (cyan, local X).
    for y_frac in (-0.35, 0.35):
        hw, hh = best * tan_w, best * tan_h
        add(
            to_world(
                np.array(
                    [[-0.7 * hw, y_frac * hh, best], [0.7 * hw, y_frac * hh, best]],
                    dtype=float,
                )
            ),
            COLOR_SCAN_GRATING,
        )
    # Normal / projection-axis arrow along local +Z (cyan).
    shaft_start = best * 0.35
    arrow_tip = min(far * 0.96, best * 1.25)
    origin_pt = to_world(np.array([[0.0, 0.0, shaft_start]], dtype=float))[0]
    tip_pt = to_world(np.array([[0.0, 0.0, arrow_tip]], dtype=float))[0]
    add(np.vstack([origin_pt, tip_pt]), COLOR_SCAN_GRATING)
    barb = 0.12 * max(1.0, arrow_tip - shaft_start)
    for sign in (-1.0, 1.0):
        wing = to_world(
            np.array([[sign * barb, 0.0, arrow_tip - 1.6 * barb]], dtype=float)
        )[0]
        add(np.vstack([wing, tip_pt]), COLOR_SCAN_GRATING)
    return (
        np.asarray(pts, dtype=float),
        np.asarray(segs, dtype=int),
        np.asarray(cols, dtype=float),
    )


def build_turntable_prop(
    o3d: Any,
    pivot: Sequence[float],
    radius: float = 240.0,
) -> List[Tuple[str, Any, Tuple[float, float, float], str]]:
    """A workpiece turntable: tabletop disc, pedestal and a centring cross.

    ``pivot`` is the world ``(x, y)`` the rotation axis passes through; the
    table sits on the floor (z = 0).  The cross marks the axis so an operator
    can see exactly where the part spins before touching the slider.
    """
    px, py = float(pivot[0]), float(pivot[1])
    r = float(radius)
    top = o3d.geometry.TriangleMesh.create_cylinder(radius=r, height=16.0, resolution=48)
    top.translate(np.array([px, py, 8.0]))
    pedestal = o3d.geometry.TriangleMesh.create_cylinder(
        radius=0.55 * r, height=60.0, resolution=36
    )
    pedestal.translate(np.array([px, py, -30.0]))
    cross_points = np.array(
        [
            [px - r, py, 17.0], [px + r, py, 17.0],
            [px, py - r, 17.0], [px, py + r, 17.0],
        ],
        dtype=float,
    )
    cross = o3d.geometry.LineSet()
    cross.points = o3d.utility.Vector3dVector(cross_points)
    cross.lines = o3d.utility.Vector2iVector([[0, 1], [2, 3]])
    colour: Tuple[float, float, float] = (0.36, 0.40, 0.46)
    cross.paint_uniform_color(list(colour))
    return [
        ("turntable_top", _tint(top, colour), colour, "defaultLit"),
        ("turntable_base", _tint(pedestal, colour), colour, "defaultLit"),
        ("turntable_cross", cross, colour, "unlitLine"),
    ]


def cage_marker_world_positions(
    tool_frame: Sequence[Sequence[float]],
    radius: float | None = None,
    count: int | None = None,
    centre_local: Sequence[float] = _CAGE_CENTRE_LOCAL,
) -> List[List[float]]:
    """World centres of the target balls shown on the tool-mounted cage.

    Mirrors exactly the beads :func:`build_scanner_prop` places in the 3D
    scene (same cluster layout, same frame transform), so the Tracker previews
    project the same markers the operator sees on the arm -- not a second,
    drifting copy of them.
    """
    cage_radius = float(radius) if radius and radius > 0 else DEFAULT_CAGE_RADIUS_MM
    bead_count = int(count) if count and count > 0 else DEFAULT_CAGE_MARKER_COUNT
    frame = np.asarray(tool_frame, dtype=float).reshape(4, 4)
    seats = cluster_marker_nodes(cage_radius)[:bead_count]
    centre = np.asarray(centre_local, dtype=float).reshape(3)
    world: List[List[float]] = []
    for node in seats:
        local = node + centre
        point = frame[:3, :3] @ local + frame[:3, 3]
        world.append([float(value) for value in point])
    return world


def cage_marker_world_normals(
    tool_frame: Sequence[Sequence[float]],
    radius: float | None = None,
    count: int | None = None,
) -> List[List[float]]:
    """World-space **facet normals** of the target discs, seat for seat.

    Same seats, same order and same frame transform as
    :func:`cage_marker_world_positions`.  Every disc lies flat on its pod
    facet, so its normal is the facet normal -- *not* the radial direction from
    the cage centre: the four seats of one pod (cap + three side facets) share
    nearly the same radial direction but face up to ~40 degrees apart.  Using
    the radial direction made a side-facet disc that turns away from the
    Tracker read as head-on, so its ring was drawn on a target the camera
    cannot see.
    """
    cage_radius = float(radius) if radius and radius > 0 else DEFAULT_CAGE_RADIUS_MM
    bead_count = int(count) if count and count > 0 else DEFAULT_CAGE_MARKER_COUNT
    frame = np.asarray(tool_frame, dtype=float).reshape(4, 4)
    seats = _marker_layout(cage_radius)[:bead_count]
    rotation = frame[:3, :3]
    normals: List[List[float]] = []
    for seat in seats:
        direction = rotation @ np.asarray(seat["normal"], dtype=float).reshape(3)
        length = float(np.linalg.norm(direction))
        if length > 1e-12:
            direction = direction / length
        normals.append([float(value) for value in direction])
    return normals


def tracker_pivot(cameras: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """World position of the tripod **head joint** under the crossbar.

    The collar (``tracker_base_0``) is a 26 mm cylinder centred at
    ``head_height - 66``; that is the pan/tilt joint a real tripod head turns
    at.  Keeping this in one helper means the props and the rotation gizmo can
    never pick different pivots.
    """
    if not cameras:
        return np.zeros(3, dtype=float)
    transforms = [pose_to_matrix(camera) for camera in cameras]
    origins = [matrix[:3, 3] for matrix in transforms]
    middle = 0.5 * (origins[0] + origins[-1])
    return np.array(
        [float(middle[0]), float(middle[1]), max(20.0, float(middle[2])) - 66.0],
        dtype=float,
    )


def tracker_base_frame(cameras: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Rigid frame of the unadjusted Tracker rig (crossbar midpoint, +Z optical)."""
    if not cameras:
        return np.eye(4, dtype=float)
    transforms = [pose_to_matrix(camera) for camera in cameras]
    origins = [matrix[:3, 3] for matrix in transforms]
    middle = 0.5 * (origins[0] + origins[-1])
    frame = np.eye(4, dtype=float)
    frame[:3, :3] = transforms[0][:3, :3]
    frame[:3, 3] = middle
    return frame


def build_door_fixture_props(
    o3d: Any,
    low: Sequence[float],
    high: Sequence[float],
) -> List[Tuple[str, Any, Tuple[float, float, float]]]:
    """Procedural checking fixture that holds an upright car door panel.

    Real automotive door inspection cells never lay the door on the floor: the
    panel is clamped vertically in a floor-standing checking fixture / jig so
    the robot-mounted scanner can reach both faces and the Tracker sees the
    tool ball cage over the panel.  The builder derives every member from the
    placed door AABB (world millimetres, Z up):

    * floor skid with levelling feet and cross beams;
    * two upright columns behind the door (+X) joined by top / lower beams and
      diagonal braces;
    * two bottom locating brackets with steel pins under the door edge;
    * four side toggle clamps and two top hold-down clamps with red handles,
      rubber contact pads and steel pivots.

    Props are named ``obstacle_fixture_*`` so they follow the scene-tree
    "obstacles" visibility group, act as preview occluders and can be handed
    to the scan-coverage overlay as real occluding bodies.
    """
    low_arr = np.asarray(low, dtype=float).reshape(3)
    high_arr = np.asarray(high, dtype=float).reshape(3)
    cx = 0.5 * float(low_arr[0] + high_arr[0])
    y0, y1 = float(low_arr[1]), float(high_arr[1])
    z0, z1 = float(low_arr[2]), float(high_arr[2])
    cy = 0.5 * (y0 + y1)
    width = max(80.0, y1 - y0)
    height = max(80.0, z1 - z0)

    props: List[Tuple[str, Any, Tuple[float, float, float]]] = []

    def add(name: str, geometry: Any, colour: Tuple[float, float, float]) -> None:
        props.append((name, _tint(geometry, colour), colour))

    # ---- floor skid -------------------------------------------------------
    base_x0, base_x1 = cx - 145.0, cx + 175.0
    base_y0, base_y1 = y0 - 95.0, y1 + 95.0
    foot_h = 14.0
    beam_h = 92.0
    beam_z = foot_h + 0.5 * beam_h
    for index, (px, py) in enumerate(
        (
            (base_x0 + 42.0, base_y0 + 42.0),
            (base_x0 + 42.0, base_y1 - 42.0),
            (base_x1 - 42.0, base_y0 + 42.0),
            (base_x1 - 42.0, base_y1 - 42.0),
        )
    ):
        add(
            f"obstacle_fixture_foot_{index}",
            _cylinder_z(o3d, 38.0, foot_h, [px, py, 0.5 * foot_h]),
            COLOR_FIXTURE_RUBBER,
        )
    for index, bx in enumerate((base_x0 + 48.0, base_x1 - 48.0)):
        add(
            f"obstacle_fixture_skid_long_{index}",
            _box(o3d, (72.0, base_y1 - base_y0, beam_h), [bx, cy, beam_z]),
            COLOR_FIXTURE_FRAME,
        )
    for index, by in enumerate((base_y0 + 46.0, base_y1 - 46.0)):
        add(
            f"obstacle_fixture_skid_cross_{index}",
            _box(o3d, (base_x1 - base_x0, 72.0, beam_h - 12.0), [cx + 15.0, by, beam_z]),
            COLOR_FIXTURE_FRAME,
        )

    # ---- uprights and bracing -------------------------------------------
    upright_x = cx + 78.0
    col_w = 70.0
    col_y_left = y0 - 58.0
    col_y_right = y1 + 58.0
    col_bottom = foot_h + beam_h
    col_top = z1 + 96.0
    col_h = max(120.0, col_top - col_bottom)
    for index, cy_col in enumerate((col_y_left, col_y_right)):
        add(
            f"obstacle_fixture_upright_{index}",
            _box(o3d, (col_w, col_w, col_h), [upright_x, cy_col, 0.5 * (col_bottom + col_top)]),
            COLOR_FIXTURE_BEAM,
        )
        # Gusset plates at the foot of each column.
        add(
            f"obstacle_fixture_gusset_{index}",
            _box(
                o3d,
                (120.0, 16.0, 120.0),
                [upright_x - 30.0, cy_col, col_bottom + 58.0],
            ),
            COLOR_FIXTURE_FRAME,
        )
        # Diagonal brace from the front of the skid up to the column.
        start = np.array([base_x0 + 55.0, cy_col, col_bottom - 6.0])
        end = np.array([upright_x - 10.0, cy_col, z0 + 0.42 * height])
        direction = end - start
        add(
            f"obstacle_fixture_brace_{index}",
            _oriented_tube(
                o3d,
                16.0,
                float(np.linalg.norm(direction)),
                0.5 * (start + end),
                direction,
                14,
            ),
            COLOR_FIXTURE_BEAM,
        )
    span_y = col_y_right - col_y_left + col_w
    add(
        "obstacle_fixture_top_beam",
        _box(o3d, (col_w, span_y, col_w), [upright_x, cy, z1 + 70.0]),
        COLOR_FIXTURE_BEAM,
    )
    add(
        "obstacle_fixture_lower_beam",
        _box(o3d, (58.0, span_y, 58.0), [upright_x, cy, z0 - 48.0]),
        COLOR_FIXTURE_FRAME,
    )

    # ---- bottom locating brackets + pins ---------------------------------
    for index, sy in enumerate((y0 + 0.24 * width, y1 - 0.24 * width)):
        post_top = z0 - 16.0
        add(
            f"obstacle_fixture_support_post_{index}",
            _box(
                o3d,
                (58.0, 62.0, max(40.0, post_top - col_bottom)),
                [cx + 42.0, sy, 0.5 * (col_bottom + post_top)],
            ),
            COLOR_FIXTURE_BEAM,
        )
        add(
            f"obstacle_fixture_support_arm_{index}",
            _box(o3d, (132.0, 74.0, 24.0), [cx + 4.0, sy, z0 - 12.0]),
            COLOR_FIXTURE_FRAME,
        )
        add(
            f"obstacle_fixture_support_pad_{index}",
            _box(o3d, (82.0, 82.0, 8.0), [cx, sy, z0 - 2.0]),
            COLOR_FIXTURE_RUBBER,
        )
        add(
            f"obstacle_fixture_locator_pin_{index}",
            _cylinder_z(o3d, 8.5, 46.0, [cx, sy, z0 + 4.0]),
            COLOR_FIXTURE_STEEL,
        )

    # ---- side toggle clamps (four) ---------------------------------------
    clamp_levels = (z0 + 0.22 * height, z0 + 0.78 * height)
    for side, edge_y, inward in (("L", y0, 1.0), ("R", y1, -1.0)):
        for level, cz in enumerate(clamp_levels):
            add(
                f"obstacle_fixture_clamp_mount_{side}{level}",
                _box(
                    o3d,
                    (78.0, 46.0, 96.0),
                    [cx + 42.0, edge_y + inward * 38.0, cz],
                ),
                COLOR_FIXTURE_FRAME,
            )
            add(
                f"obstacle_fixture_clamp_jaw_{side}{level}",
                _box(
                    o3d,
                    (86.0, 88.0, 38.0),
                    [cx, edge_y + inward * 30.0, cz],
                ),
                COLOR_FIXTURE_BEAM,
            )
            add(
                f"obstacle_fixture_clamp_pad_{side}{level}",
                _box(
                    o3d,
                    (62.0, 12.0, 48.0),
                    [cx, edge_y + inward * 1.0, cz],
                ),
                COLOR_FIXTURE_RUBBER,
            )
            pivot = np.array([cx + 44.0, edge_y + inward * 54.0, cz])
            add(
                f"obstacle_fixture_clamp_pivot_{side}{level}",
                _oriented_tube(o3d, 14.0, 74.0, pivot, [0.0, 1.0, 0.0], 16),
                COLOR_FIXTURE_STEEL,
            )
            handle_end = pivot + np.array([46.0, inward * 66.0, 82.0])
            handle_vec = handle_end - pivot
            add(
                f"obstacle_fixture_clamp_handle_{side}{level}",
                _oriented_tube(
                    o3d,
                    11.0,
                    float(np.linalg.norm(handle_vec)),
                    0.5 * (pivot + handle_end),
                    handle_vec,
                    14,
                ),
                COLOR_FIXTURE_CLAMP,
            )

    # ---- top hold-down clamps (two) --------------------------------------
    for index, sy in enumerate((y0 + 0.30 * width, y1 - 0.30 * width)):
        add(
            f"obstacle_fixture_top_clamp_body_{index}",
            _box(o3d, (62.0, 62.0, 86.0), [cx + 72.0, sy, z1 + 66.0]),
            COLOR_FIXTURE_FRAME,
        )
        add(
            f"obstacle_fixture_top_clamp_arm_{index}",
            _box(o3d, (132.0, 58.0, 40.0), [cx + 12.0, sy, z1 + 44.0]),
            COLOR_FIXTURE_BEAM,
        )
        add(
            f"obstacle_fixture_top_clamp_pad_{index}",
            _box(o3d, (62.0, 58.0, 14.0), [cx, sy, z1 + 6.0]),
            COLOR_FIXTURE_RUBBER,
        )
        pivot = np.array([cx + 78.0, sy, z1 + 76.0])
        handle_end = pivot + np.array([46.0, 0.0, 78.0])
        handle_vec = handle_end - pivot
        add(
            f"obstacle_fixture_top_clamp_handle_{index}",
            _oriented_tube(
                o3d,
                10.0,
                float(np.linalg.norm(handle_vec)),
                0.5 * (pivot + handle_end),
                handle_vec,
                14,
            ),
            COLOR_FIXTURE_CLAMP,
        )

    # ---- control / junction box on the skid ------------------------------
    box_y = base_y1 - 48.0
    add(
        "obstacle_fixture_control_box",
        _box(o3d, (128.0, 96.0, 132.0), [cx + 118.0, box_y, col_bottom + 66.0]),
        (0.035, 0.040, 0.050),
    )
    add(
        "obstacle_fixture_control_led",
        _cylinder_z(o3d, 9.0, 8.0, [cx + 118.0, box_y - 50.0, col_bottom + 104.0]),
        (0.05, 0.55, 0.18),
    )
    return props


def build_tracker_props(
    o3d: Any, cameras: Sequence[Mapping[str, Any]]
) -> List[Tuple[str, Any, Tuple[float, float, float]]]:
    """A single crossbar stereo Tracker on a tripod, matching the product photo.

    The two fixed cameras are the two ends of *one* rigid crossbar, not two
    independent cameras on two columns: that is how a survey Tracker is built
    and it is what the operator expects to see.  A short central column drops
    from the crossbar midpoint to a three-legged tripod; the head module in
    the middle carries the green status indicator.

    Optical convention: the visibility kernel accepts a marker only when its
    coordinate in the camera frame has ``z > 0`` (see
    ``TrackerVisibilityChecker``), so the tracker looks along **local +Z**.
    Each lens and its housing are placed on that side.  The legacy viewer's
    ``-Z forward`` comment was wrong and put the lenses on the back of the
    head; nothing here relies on it.

    Scene tags keep the historical ``tracker_body_<i>`` / ``tracker_lens_<i>_…
    / ``tracker_stand_0`` / ``tracker_base_<i>`` names so the visibility-layer
    mapping and existing snapshots stay stable.
    """
    props: List[Tuple[str, Any, Tuple[float, float, float]]] = []
    count = len(cameras)
    if count == 0:
        return props

    transforms = [pose_to_matrix(camera) for camera in cameras]
    origins = [transform[:3, 3] for transform in transforms]

    # -- one crossbar linking the two camera heads -------------------------
    if count >= 2:
        first, last = origins[0], origins[1]
        span = last - first
        span_length = float(np.linalg.norm(span))
        bar_axis = span / span_length if span_length > 1e-6 else np.array([1.0, 0.0, 0.0])
        bar_mid = 0.5 * (first + last)
        # Crossbar: a slim flattened tube along the line between the lenses.
        bar = _oriented_tube(
            o3d, 26.0, span_length, bar_mid, bar_axis, 20
        )
        props.append(("tracker_crossbar", bar, COLOR_TRACKER_BODY))
        # Central status module with the green indicator strip.
        module = _box(o3d, (132.0, 96.0, 74.0), (0.0, 0.0, 0.0))
        module.rotate(np.column_stack([
            bar_axis,
            np.cross(np.array([0.0, 0.0, 1.0]), bar_axis),
            np.array([0.0, 0.0, 1.0]),
        ]), np.zeros(3))
        module.translate(bar_mid)
        props.append(("tracker_module", module, COLOR_TRACKER_BODY))
        # Green status panel on the module, facing the workcell (+Z).  The
        # reference head has a bright green indicator window in its centre;
        # make it large enough to read from the default working distance.
        strip = _box(o3d, (76.0, 34.0, 6.0), bar_mid + np.array([0.0, 0.0, 40.0]))
        props.append(("tracker_status", strip, COLOR_TRACKER_MODULE))

    # -- camera heads and lenses -------------------------------------------
    for index, camera in enumerate(cameras):
        transform = transforms[index]
        # Housing: short cylinder whose axis is local +Z (the optical
        # convention used by the kernel), i.e. in front of the lens mount.
        head = _cylinder_z(o3d, 46.0, 118.0, (0.0, 0.0, 52.0))
        head = _place(o3d, head, transform, np.zeros(3))
        props.append((f"tracker_body_{index}", head, COLOR_TRACKER_BODY))
        # Lens ring at the front (+Z) face of each head.
        lens = _cylinder_z(o3d, 30.0, 12.0, (0.0, 0.0, 116.0))
        lens = _place(o3d, lens, transform, np.zeros(3))
        props.append((f"tracker_lens_{index}_r", lens, COLOR_TRACKER_LENS))
        # A second, smaller ring reads as the stereo aperture on the photo.
        inner = _cylinder_z(o3d, 14.0, 14.0, (0.0, 0.0, 120.0))
        inner = _place(o3d, inner, transform, np.zeros(3))
        props.append((f"tracker_lens_{index}_l", inner, COLOR_TRACKER_LENS))

    # -- tripod under the crossbar midpoint ---------------------------------
    # Where the tripod stands: crossbar midpoint for a stereo pair, otherwise
    # directly under the single camera.
    # Same head joint the rotate gizmo uses; deriving it twice is how the
    # handle would end up floating above (or inside) the collar.
    head_joint = tracker_pivot(cameras)
    px, py = float(head_joint[0]), float(head_joint[1])
    head_height = float(head_joint[2]) + 66.0
    # Central column from the floor to just below the crossbar.
    column = o3d.geometry.TriangleMesh.create_cylinder(
        radius=20.0, height=head_height - 60.0, resolution=20
    )
    column.translate(np.array([px, py, (head_height - 60.0) / 2.0]))
    props.append(("tracker_stand_0", column, COLOR_TRACKER_BODY))
    # Collar under the crossbar.
    collar = o3d.geometry.TriangleMesh.create_cylinder(
        radius=42.0, height=26.0, resolution=24
    )
    collar.translate(np.array([px, py, head_height - 66.0]))
    props.append(("tracker_base_0", collar, COLOR_TRACKER_BODY))
    # Three splayed legs, 120 degrees apart, from the collar down to the floor.
    leg_top = np.array([px, py, head_height - 120.0])
    leg_radius = min(360.0, 0.30 * head_height)
    for leg in range(3):
        angle = math.radians(90.0 + 120.0 * leg)
        foot = np.array([
            px + leg_radius * math.cos(angle),
            py + leg_radius * math.sin(angle),
            8.0,
        ])
        direction = foot - leg_top
        length = float(np.linalg.norm(direction))
        shaft = _oriented_tube(o3d, 13.0, length, 0.5 * (leg_top + foot), direction, 14)
        props.append((f"tracker_base_{leg + 1}", shaft, COLOR_TRACKER_BODY))
        pad = o3d.geometry.TriangleMesh.create_cylinder(
            radius=20.0, height=16.0, resolution=16
        )
        pad.translate(foot - np.array([0.0, 0.0, 8.0]))
        props.append((f"tracker_foot_{leg}", pad, COLOR_TRACKER_BODY))

    return [
        (name, _tint(geometry, colour), colour) for name, geometry, colour in props
    ]


_PHI = (1.0 + math.sqrt(5.0)) / 2.0


def _icosahedron() -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Unit icosahedron: 12 unit vertices and its 30 edges."""
    vertices = np.array(
        [
            [0.0, 1.0, _PHI], [0.0, -1.0, _PHI], [0.0, 1.0, -_PHI], [0.0, -1.0, -_PHI],
            [1.0, _PHI, 0.0], [-1.0, _PHI, 0.0], [1.0, -_PHI, 0.0], [-1.0, -_PHI, 0.0],
            [_PHI, 0.0, 1.0], [_PHI, 0.0, -1.0], [-_PHI, 0.0, 1.0], [-_PHI, 0.0, -1.0],
        ],
        dtype=float,
    )
    vertices /= np.linalg.norm(vertices, axis=1, keepdims=True)
    pairs = [
        (first, second)
        for first in range(len(vertices))
        for second in range(first + 1, len(vertices))
    ]
    lengths = np.array(
        [np.linalg.norm(vertices[a] - vertices[b]) for a, b in pairs], dtype=float
    )
    shortest = float(lengths.min())
    edges = [pair for pair, length in zip(pairs, lengths) if length <= shortest * 1.001]
    return vertices, edges


def ball_cage_lattice(radius: float) -> Tuple[np.ndarray, np.ndarray]:
    """Truncated-icosahedron carbon cage: 60 nodes and 90 ribs on a sphere.

    The real HyperScan cage is a *carbon-fibre integrated* part, not a wire
    sphere: the product page describes 「新型碳纤维一体化球笼」 with 360°
    target balls seated in it.  A truncated icosahedron (the buckyball) is the
    natural lattice for that -- 12 pentagons and 20 hexagons give the open
    windows the photo shows, every node has real material around it, and each
    of the 60 nodes carries at most one target ball.

    Construction: icosahedron edges cut at 1/3 and 2/3 give exactly the 60
    vertices of the truncated solid.  Each original edge contributes the rib
    between its two cut points (30), and the five cut points around each
    original vertex close a pentagon (12 x 5 = 60).  Total 90 ribs.

    Returns ``(nodes, ribs)`` in cage-local mm, centred on the origin.
    """
    scale = float(radius)
    ico, ico_edges = _icosahedron()
    nodes: List[np.ndarray] = []
    ribs: List[Tuple[int, int]] = []
    #: icosahedron vertex -> the five cut points that close its pentagon.
    pentagon_members: Dict[int, List[Tuple[int, np.ndarray]]] = {
        index: [] for index in range(len(ico))
    }
    for edge, (a, b) in enumerate(ico_edges):
        for owner, fraction in ((a, 1.0 / 3.0), (b, 2.0 / 3.0)):
            point = ico[a] + fraction * (ico[b] - ico[a])
            point = point / np.linalg.norm(point) * scale
            index = len(nodes)
            nodes.append(point)
            pentagon_members[owner].append((index, point))
        ribs.append((2 * edge, 2 * edge + 1))

    for vertex_index, members in pentagon_members.items():
        axis = ico[vertex_index]
        helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        first = np.cross(axis, helper)
        first /= np.linalg.norm(first)
        second = np.cross(axis, first)
        ordered = sorted(
            members,
            key=lambda item: math.atan2(float(item[1] @ second), float(item[1] @ first)),
        )
        for index in range(len(ordered)):
            ribs.append((ordered[index][0], ordered[(index + 1) % len(ordered)][0]))

    return np.asarray(nodes, dtype=float), np.asarray(ribs, dtype=int)


def marker_radius_for(radius: float) -> float:
    """Visual disc radius for a cage of ``radius`` mm.

    The default disc size is a *visual* legibility choice, so it scales with the
    cage: a 45 mm cage drawn with 7.5 mm discs would have the four targets on
    each pod overlapping each other.  A dataset that supplies
    ``marker_diameter_mm`` is stating the real hardware dimension instead, and
    that value is used verbatim.
    """
    return DEFAULT_CAGE_MARKER_RADIUS_MM * float(radius) / DEFAULT_CAGE_RADIUS_MM


def _unit(vector: Sequence[float]) -> np.ndarray:
    """Normalised copy of ``vector``; +Z for a degenerate input."""
    array = np.asarray(vector, dtype=float).reshape(3)
    length = float(np.linalg.norm(array))
    if length < 1e-12:
        return np.array([0.0, 0.0, 1.0])
    return array / length


def _icosahedron_faces() -> List[Tuple[int, int, int]]:
    """The 20 triangles of :func:`_icosahedron`, recovered from its edges."""
    _, edges = _icosahedron()
    edge_set = {tuple(sorted(pair)) for pair in edges}
    faces: List[Tuple[int, int, int]] = []
    for first in range(12):
        for second in range(first + 1, 12):
            for third in range(second + 1, 12):
                if (
                    (first, second) in edge_set
                    and (second, third) in edge_set
                    and (first, third) in edge_set
                ):
                    faces.append((first, second, third))
    return faces


def _cage_shell(radius: float) -> Tuple[np.ndarray, List[List[int]]]:
    """Truncated-icosahedron shell: 60 nodes and 32 faces (12 five-gons).

    The reference HyperScan cage is 「一个由多个多边形面片构成的类球状多面体
    框架」 -- a closed buckyball, not a ring and not a wire sphere.  Cutting an
    icosahedron at 1/3 and 2/3 along every edge gives exactly that solid: each
    original vertex becomes a pentagon (12), each original triangle a hexagon
    (20), and the 60 cut points are the frame nodes.

    The solid is then *oriented* so one pentagon faces tool +Z and spun so that
    pentagon's first corner lies on the +X axis.  Without that the aperture
    would wander between builds and every screenshot diff would be noise.
    """
    ico, edges = _icosahedron()
    adjacency: Dict[int, List[int]] = {index: [] for index in range(len(ico))}
    cut: Dict[Tuple[int, int], int] = {}
    points: List[np.ndarray] = []
    for first, second in edges:
        adjacency[first].append(second)
        adjacency[second].append(first)
        cut[(first, second)] = len(points)
        points.append(ico[first] + (ico[second] - ico[first]) / 3.0)
        cut[(second, first)] = len(points)
        points.append(ico[first] + 2.0 * (ico[second] - ico[first]) / 3.0)
    nodes = np.asarray(points, dtype=float)
    nodes /= np.linalg.norm(nodes, axis=1, keepdims=True)

    faces: List[List[int]] = []
    for vertex in range(len(ico)):
        axis = ico[vertex]
        helper = (
            np.array([0.0, 0.0, 1.0])
            if abs(axis[2]) < 0.9
            else np.array([1.0, 0.0, 0.0])
        )
        first = np.cross(axis, helper)
        first /= np.linalg.norm(first)
        second = np.cross(axis, first)
        members = sorted(
            (cut[(vertex, other)] for other in adjacency[vertex]),
            key=lambda index: math.atan2(
                float(nodes[index] @ second), float(nodes[index] @ first)
            ),
        )
        faces.append(members)
    for tail, head, tip in _icosahedron_faces():
        # Walk the triangle boundary; the cut point *near* each corner comes
        # first, so the six nodes come out in ring order.
        faces.append([
            cut[(tail, head)], cut[(head, tail)],
            cut[(head, tip)], cut[(tip, head)],
            cut[(tip, tail)], cut[(tail, tip)],
        ])

    pentagons = [face for face in faces if len(face) == 5]
    axes = np.asarray([nodes[face].mean(axis=0) for face in pentagons], dtype=float)
    front = int(np.argmax(axes[:, 2]))
    rotation = _rotation_z_to(axes[front] / float(np.linalg.norm(axes[front])))
    nodes = nodes @ rotation.T
    anchor = nodes[pentagons[front][0]]
    spin = _rotation_axis_angle(
        np.array([0.0, 0.0, 1.0]), -math.atan2(float(anchor[1]), float(anchor[0]))
    )
    nodes = nodes @ spin.T
    return nodes * float(radius), faces


def cage_faces(radius: float) -> List[Dict[str, Any]]:
    """Every panel of the shell, in cage-local mm.

    Each entry carries the ordered corners, the face centre, the outward
    normal and the ``u`` / ``v`` basis of the panel plane, so the mesh builder
    and the marker layout can both work in panel coordinates without ever
    re-deriving the projection.
    """
    nodes, faces = _cage_shell(radius)
    panels: List[Dict[str, Any]] = []
    for index, face in enumerate(faces):
        corners = np.asarray([nodes[vertex] for vertex in face], dtype=float)
        centre = corners.mean(axis=0)
        normal = _unit(centre)
        sideways = corners[0] - centre
        sideways -= float(sideways @ normal) * normal
        sideways /= float(np.linalg.norm(sideways))
        upright = np.cross(normal, sideways)
        order = sorted(
            range(len(corners)),
            key=lambda corner: math.atan2(
                float((corners[corner] - centre) @ upright),
                float((corners[corner] - centre) @ sideways),
            ),
        )
        panels.append({
            "index": index,
            "corners": corners[order],
            "centre": centre,
            "normal": normal,
            "u": sideways,
            "v": upright,
            "kind": "pentagon" if len(face) == 5 else "hexagon",
        })
    return panels


def _shell_frame(radius: float) -> Tuple[np.ndarray, List[Tuple[int, int]], List[List[Tuple[int, np.ndarray]]]]:
    """Frame graph of the shell: 60 nodes, 90 edges, per-node spoke vectors.

    ``adjacency[v]`` lists ``(neighbour_index, unit_vector)`` away from node
    ``v`` along each of its three edges.  The pods and the marker seats are
    both derived from these spokes, so a disc can never drift off the facet
    that visually carries it.
    """
    nodes, faces = _cage_shell(radius)
    edges = set()
    for face in faces:
        for index in range(len(face)):
            edges.add(tuple(sorted((face[index], face[(index + 1) % len(face)]))))
    ordered = sorted(edges)
    adjacency: List[List[Tuple[int, np.ndarray]]] = [[] for _ in nodes]
    for first, second in ordered:
        span = nodes[second] - nodes[first]
        span /= float(np.linalg.norm(span))
        adjacency[first].append((second, span))
        adjacency[second].append((first, -span))
    return nodes, ordered, adjacency


def _vertex_pods(radius: float) -> List[Dict[str, Any]]:
    """One pod per shell node: the bulged convex cap of every frame vertex.

    The reference cage is 「框架结构中间镂空」 with 「每个顶点处再鼓起一个
    多面体的凸包」.  Each pod is a triangular frustum: a base triangle whose
    corners sit *on the three tube axes* a fixed walk from the node, extruded
    outward along the radial direction.  That shape is a genuine convex hull,
    its cap faces away from the centre, and its three side facets face three
    different directions -- which is what lets a tracker see a target from
    any roll angle.
    """
    nodes, _edges, adjacency = _shell_frame(radius)
    pods: List[Dict[str, Any]] = []
    for index, node in enumerate(nodes):
        direction = node / float(np.linalg.norm(node))
        spokes = [unit for _neighbour, unit in adjacency[index]]
        base = [node + _POD_BASE_RATIO * radius * unit for unit in spokes]
        # Order the base corners around the radial axis so the side facets
        # wind consistently and their normals point outward.
        helper = np.cross(direction, base[0] - node)
        if float(np.linalg.norm(helper)) < 1e-9:
            helper = np.cross(direction, base[1] - node)
        helper /= float(np.linalg.norm(helper))
        order = sorted(
            range(len(base)),
            key=lambda corner: math.atan2(
                float((base[corner] - node) @ helper),
                float((base[corner] - node) @ direction),
            ),
        )
        ring = [base[corner] for corner in order]
        # The facet normals and the mesh winding both derive from this ring
        # order, so pin it once: the cross product of two consecutive edges
        # must point *outward*.  Without this every second pod had inward
        # facets and its discs were bonded into the solid.
        outward = np.mean(ring, axis=0) - node
        if float(np.cross(ring[1] - ring[0], ring[2] - ring[0]) @ outward) < 0.0:
            ring = ring[::-1]
        pods.append({
            "index": index,
            "centre": node,
            "direction": direction,
            "base": ring,
        })
    return pods


def _pod_marker_seats(
    pod: Mapping[str, Any], radius: float, per_face: int
) -> List[Dict[str, Any]]:
    """Target disc seats of one pod: cap first, then the three side facets."""
    direction = np.asarray(pod["direction"], dtype=float)
    base = np.asarray(pod["base"], dtype=float)
    rise = _POD_RISE_RATIO * float(radius)
    seats: List[Dict[str, Any]] = []
    cap_centre = base.mean(axis=0) + rise * direction
    seats.append({
        "position": cap_centre + 0.10 * rise * direction,
        "normal": direction,
        "face": f"pod{int(pod['index'])}cap",
    })
    count = len(base)
    for corner in range(count):
        follow = (corner + 1) % count
        quad_mid = 0.25 * (
            base[corner] + base[follow]
            + base[follow] + rise * direction
            + base[corner] + rise * direction
        )
        # Outward normal of the side facet.  The cross product is taken in
        # the same order as the mesh quad winding, then pinned outward against
        # the frustum centroid so a flipped ring order can never bond a disc
        # into the solid.
        edge_normal = np.cross(
            rise * direction,
            base[follow] - base[corner],
        )
        edge_normal /= float(np.linalg.norm(edge_normal))
        frustum_centre = base.mean(axis=0) + 0.5 * rise * direction
        if float(edge_normal @ (quad_mid - frustum_centre)) < 0.0:
            edge_normal = -edge_normal
        seats.append({
            "position": quad_mid
            + 0.10 * rise * edge_normal
            - 0.30 * rise * direction,
            "normal": edge_normal,
            "face": f"pod{int(pod['index'])}side{corner}",
        })
    return seats[: max(1, int(per_face))]


def _marker_layout(
    radius: float,
    cluster_count: int | None = None,
    per_cluster: int | None = None,
) -> List[Dict[str, Any]]:
    """Every target disc on the cage: four per node pod, 60 pods total."""
    pods = _vertex_pods(radius)
    per_face = (
        int(per_cluster)
        if per_cluster and int(per_cluster) > 0
        else _CAGE_POD_SEATS
    )
    if cluster_count and 0 < int(cluster_count) < len(pods):
        step = len(pods) / float(cluster_count)
        pods = [pods[int(round(index * step)) % len(pods)]
                for index in range(int(cluster_count))]
    seats: List[Dict[str, Any]] = []
    for pod in pods:
        seats.extend(_pod_marker_seats(pod, radius, per_face))
    return seats


def cluster_marker_nodes(
    radius: float,
    cluster_count: int | None = None,
    per_cluster: int | None = None,
) -> np.ndarray:
    """Centres of every flat target disc on the reference ring scanner.

    Analytic, so screenshots stay diffable; the visible discs, the bezels and
    the Tracker previews all consume this one function and can never drift
    apart.
    """
    seats = _marker_layout(radius, cluster_count, per_cluster)
    return np.asarray([seat["position"] for seat in seats], dtype=float)


class _MeshAccumulator:
    """Concatenates many primitives into one ``TriangleMesh``.

    The cage is ~100 primitives. As separate scene objects they would cost a
    draw call each and swamp the scene tree; merged they are one object with
    ~4k triangles, which is nothing for the offscreen renderer.
    """

    def __init__(self) -> None:
        self._vertices: List[np.ndarray] = []
        self._triangles: List[np.ndarray] = []
        self._offset = 0

    def add(self, mesh: Any) -> None:
        vertices = np.asarray(mesh.vertices, dtype=float)
        if vertices.size == 0:
            return
        triangles = np.asarray(mesh.triangles, dtype=np.int32)
        self._vertices.append(vertices)
        self._triangles.append(triangles + self._offset)
        self._offset += len(vertices)

    def build(self, o3d: Any) -> Any:
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(np.vstack(self._vertices))
        mesh.triangles = o3d.utility.Vector3iVector(np.vstack(self._triangles))
        return mesh


def _oriented_tube(
    o3d: Any,
    radius: float,
    length: float,
    centre: Sequence[float],
    direction: Sequence[float],
    resolution: int,
) -> Any:
    """Cylinder centred at ``centre`` with its axis along ``direction``."""
    mesh = _capped_cylinder_mesh(o3d, radius, length, resolution=int(resolution))
    axis = np.asarray(direction, dtype=float).reshape(3)
    axis /= np.linalg.norm(axis)
    helper = (
        np.array([0.0, 0.0, 1.0])
        if abs(axis[2]) < 0.9
        else np.array([1.0, 0.0, 0.0])
    )
    first = np.cross(helper, axis)
    first /= np.linalg.norm(first)
    second = np.cross(axis, first)
    mesh.rotate(np.column_stack([first, second, axis]), np.zeros(3))
    mesh.translate(np.asarray(centre, dtype=float).reshape(3))
    return mesh


def _rotation_z_to(normal: np.ndarray) -> np.ndarray:
    """Rotation matrix mapping local +Z onto ``normal``."""
    direction = np.asarray(normal, dtype=float).reshape(3)
    direction /= np.linalg.norm(direction)
    z_axis = np.array([0.0, 0.0, 1.0])
    cross = np.cross(z_axis, direction)
    sine = float(np.linalg.norm(cross))
    if sine < 1e-9:
        if direction[2] > 0:
            return np.eye(3)
        return _rotation_x_pi()
    axis = cross / sine
    angle = math.atan2(sine, float(z_axis @ direction))
    return _rotation_axis_angle(axis, angle)


def _rotation_x_pi() -> np.ndarray:
    """180-degree rotation about X; kept explicit to avoid an Open3D import."""
    return np.diag([1.0, -1.0, -1.0])


def _rotation_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix, independent of the renderer module."""
    axis = np.asarray(axis, dtype=float).reshape(3)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    return np.array([
        [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
        [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
        [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
    ])


def _marker_sockets(
    o3d: Any,
    radius: float,
    centre: Sequence[float],
    bead_radius: float,
    count: int | None = None,
) -> Any:
    """Merged dark-green bezel rings printed around every target disc."""
    ring = float(radius)
    seats = _marker_layout(ring)
    if count is not None:
        seats = seats[:count]
    parts = _MeshAccumulator()
    for seat in seats:
        normal = np.asarray(seat["normal"], dtype=float)
        bezel = o3d.geometry.TriangleMesh.create_torus(
            torus_radius=1.02 * bead_radius,
            tube_radius=0.22 * bead_radius,
            radial_resolution=18,
            tubular_resolution=8,
        )
        bezel.rotate(_rotation_z_to(normal), np.zeros(3))
        bezel.translate(
            np.asarray(seat["position"], dtype=float) - 0.10 * bead_radius * normal
        )
        parts.add(bezel)
    mesh = parts.build(o3d)
    mesh.translate(np.asarray(centre, dtype=float).reshape(3))
    return mesh


class _Soup:
    """Raw triangle soup for the shell panels.

    Corners are duplicated per face on purpose: sharing them would let
    ``compute_vertex_normals`` average a panel's outer face into its side wall
    and round off every machined edge, which turned the earlier carbon band
    into something that read as a moulded rubber gasket.
    """

    def __init__(self) -> None:
        self._vertices: List[Sequence[float]] = []
        self._triangles: List[List[int]] = []

    def quad(self, first: Any, second: Any, third: Any, fourth: Any) -> None:
        base = len(self._vertices)
        self._vertices.extend([first, second, third, fourth])
        self._triangles.append([base, base + 1, base + 2])
        self._triangles.append([base, base + 2, base + 3])

    def triangle(self, first: Any, second: Any, third: Any) -> None:
        base = len(self._vertices)
        self._vertices.extend([first, second, third])
        self._triangles.append([base, base + 1, base + 2])

    def mesh(self, o3d: Any) -> Any:
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(
            np.asarray(self._vertices, dtype=float)
        )
        mesh.triangles = o3d.utility.Vector3iVector(
            np.asarray(self._triangles, dtype=np.int32)
        )
        return mesh


def _cage_tubes(o3d: Any, radius: float) -> Any:
    """The 90 carbon tubes: the whole frame, nothing but members.

    「框架结构中间镂空」 -- unlike the earlier closed shell there is no panel
    anywhere: looking through the cage you see the far side of the frame and
    whatever is behind it.  Each tube spans exactly the gap the two end pods
    leave on its edge, so tube and pods read as one continuous member.
    """
    nodes, edges, _adjacency = _shell_frame(radius)
    tube_radius = _TUBE_RADIUS_RATIO * radius
    inset = _POD_BASE_RATIO * radius
    parts = _MeshAccumulator()
    for first, second in edges:
        span = nodes[second] - nodes[first]
        length = float(np.linalg.norm(span)) - 2.0 * inset
        direction = span / float(np.linalg.norm(span))
        parts.add(_oriented_tube(
            o3d, tube_radius, length,
            nodes[first] + inset * direction + 0.5 * length * direction,
            direction, 12,
        ))
    return parts.build(o3d)


def _cage_pods(o3d: Any, radius: float) -> Any:
    """The 60 convex node pods: triangular frustums bulging out of the frame.

    A closed solid per pod (cap, three side facets and the base), built as a
    triangle soup with duplicated corners so ``compute_vertex_normals`` keeps
    the machined edges sharp instead of rounding them into a blob.
    """
    soup = _Soup()
    rise = _POD_RISE_RATIO * radius
    for pod in _vertex_pods(radius):
        direction = np.asarray(pod["direction"], dtype=float)
        base = np.asarray(pod["base"], dtype=float)
        cap = [corner + rise * direction for corner in base]
        # Base triangle (faces the frame interior).
        soup.triangle(base[0], base[2], base[1])
        # Cap triangle, wound to face outward along the radial direction.
        soup.triangle(cap[0], cap[1], cap[2])
        # Three side facets as quads, each facing away from the pod axis.
        for corner in range(len(base)):
            follow = (corner + 1) % len(base)
            soup.quad(base[corner], cap[corner], cap[follow], base[follow])
    return soup.mesh(o3d)


def _cage_feet(o3d: Any, radius: float) -> Any:
    """Three adjustable standoffs under the shell, as in the product photos.

    Each leg is a strut out of the frame, a ball joint, a short knuckle and a
    rubber pad -- the "可调节的关节" the reference describes.  On a robot tool
    they double as calibration standoffs; visually they are what stops the
    ball reading as a floating sphere.
    """
    parts = _MeshAccumulator()
    elevation = math.radians(50.0)
    for degrees in (90.0, 210.0, 330.0):
        theta = math.radians(degrees)
        direction = np.array([
            math.cos(theta) * math.cos(elevation),
            math.sin(theta) * math.cos(elevation),
            -math.sin(elevation),
        ])
        start = 0.930 * radius * direction
        joint = 1.030 * radius * direction
        parts.add(_oriented_tube(
            o3d, 0.036 * radius, float(np.linalg.norm(joint - start)),
            0.5 * (start + joint), joint - start, 10,
        ))
        ball = o3d.geometry.TriangleMesh.create_sphere(
            radius=0.058 * radius, resolution=12
        )
        ball.translate(joint)
        parts.add(ball)
        foot = joint + np.array([0.0, 0.0, -0.140 * radius])
        parts.add(_oriented_tube(
            o3d, 0.026 * radius, float(np.linalg.norm(foot - joint)),
            0.5 * (joint + foot), foot - joint, 10,
        ))
        parts.add(_cylinder_z(o3d, 0.076 * radius, 0.030 * radius, foot))
    return parts.build(o3d)


def _cage_glow(o3d: Any, radius: float) -> Any:
    """Three green status LEDs on the lens plate.

    The only self-lit part of the tool.  They sit low on the plate, away from
    the objective: rings drawn around the optics turned the aperture into a
    face, which is not what a machined scan head looks like.
    """
    parts = _MeshAccumulator()
    for degrees in (150.0, 210.0, 270.0):
        theta = math.radians(degrees)
        pip = o3d.geometry.TriangleMesh.create_sphere(
            radius=0.014 * radius, resolution=10
        )
        pip.translate(np.array([
            0.196 * radius * math.cos(theta),
            0.196 * radius * math.sin(theta),
            0.872 * radius,
        ]))
        parts.add(pip)
    return parts.build(o3d)


def _rib(
    o3d: Any,
    start: np.ndarray,
    end: np.ndarray,
    width: float,
    thickness: float,
    overlap: float,
) -> Any:
    """One flat carbon rib: ``width`` tangential, ``thickness`` radial.

    A radial normal is what makes it read as a laid-up plate rather than a bar;
    the ends are extended by ``overlap`` so each rib is buried in the node pads
    it meets instead of butting against them with a hairline seam.
    """
    span = end - start
    length = float(np.linalg.norm(span)) + 2.0 * overlap
    axis = span / float(np.linalg.norm(span))
    middle = 0.5 * (start + end)
    radial = middle / float(np.linalg.norm(middle))
    normal = radial - float(radial @ axis) * axis
    normal /= float(np.linalg.norm(normal))
    sideways = np.cross(normal, axis)
    mesh = _box(o3d, (length, width, thickness), (0.0, 0.0, 0.0))
    mesh.rotate(np.column_stack([axis, sideways, normal]), np.zeros(3))
    mesh.translate(middle)
    return mesh


def _cage_markers(
    o3d: Any,
    radius: float,
    seats: Sequence[Mapping[str, Any]],
    bead: float,
    thickness: float,
) -> Any:
    """All target discs as one merged mesh.

    Ninety-odd separate scene objects would cost ninety draw calls per frame
    and swamp the scene tree, for geometry that never moves independently.
    Thin cylinders, not spheres: a tracker images a printed circle, and a
    sphere reads as a bearing ball.
    """
    parts = _MeshAccumulator()
    for seat in seats:
        disc = o3d.geometry.TriangleMesh.create_cylinder(
            radius=float(bead), height=float(thickness), resolution=20
        )
        disc.rotate(
            _rotation_z_to(np.asarray(seat["normal"], dtype=float)), np.zeros(3)
        )
        disc.translate(np.asarray(seat["position"], dtype=float))
        parts.add(disc)
    return parts.build(o3d)


def _cage_centre(radius: float) -> np.ndarray:
    """Cage centre in tool-local mm, scaled with the requested radius."""
    return (
        np.asarray(_CAGE_CENTRE_LOCAL, dtype=float)
        * float(radius)
        / DEFAULT_CAGE_RADIUS_MM
    )


def build_scanner_prop(
    o3d: Any,
    tool_frame: Sequence[Sequence[float]],
    *,
    focus: Sequence[float] | None = None,
    fov_deg: float = 55.0,
    cage_radius_mm: float | None = None,
    marker_count: int | None = None,
    marker_radius_mm: float | None = None,
    sensor_frame: Sequence[Sequence[float]] | None = None,
    fov_width_deg: float | None = None,
    fov_height_deg: float | None = None,
    near_mm: float | None = None,
    far_mm: float | None = None,
    show_zones: bool = True,
) -> List[Tuple[str, Any, Tuple[float, float, float], str]]:
    """Creates a structured-light scanner mounted at the robot's tool flange.

    ``tool_frame`` is the last URDF link frame (4x4, mm).  The scanner hangs
    90 mm along local +Z from the flange, so it stays attached for every joint
    angle.  A translucent line set shows the exact measurement volume the
    planner evaluates -- a rectangular FOV pyramid truncated by the depth of
    field (12 segments: 4 corner rays and the near/far end caps).

    ``sensor_frame`` is the exact sensor frame the planner uses (the flange
    frame composed with ``flange_to_sensor``); when given, the measurement
    volume is drawn there and *follows every joint rigidly* instead of being
    re-aimed.  ``fov_width_deg`` / ``fov_height_deg`` / ``near_mm`` /
    ``far_mm`` describe the rectangular measurement volume; without them the
    volume falls back to a 1.6-aspect pyramid from ``fov_deg`` over
    60..480 mm.  ``focus`` keeps the legacy re-aim behaviour for callers that
    still want the cone pointed at a world point.

    The tool-mounted cage is the HyperScan-style *closed* carbon shell: a
    truncated icosahedron (12 pentagons + 20 hexagons) whose panels carry flat
    target discs on their outward faces.  The instrument sits entirely inside
    the shell on the tool axis, and its lens pod reaches out through the one
    pentagon left open at +Z.  The seats come from
    :func:`cluster_marker_nodes`, which is also consumed by the Tracker
    previews, so the discs the operator sees are exactly the ones detected.
    ``marker_count`` truncates the seat list for callers that need fewer.
    """
    radius = float(cage_radius_mm) if cage_radius_mm and cage_radius_mm > 0 else DEFAULT_CAGE_RADIUS_MM
    count = int(marker_count) if marker_count and marker_count > 0 else DEFAULT_CAGE_MARKER_COUNT
    bead = (
        float(marker_radius_mm)
        if marker_radius_mm and marker_radius_mm > 0
        else marker_radius_for(radius)
    )
    frame = np.asarray(tool_frame, dtype=float).reshape(4, 4)
    props: List[Tuple[str, Any, Tuple[float, float, float], str]] = []
    cage_centre = _cage_centre(radius)

    # ---- Instrument, fully enclosed by the shell --------------------------
    # The barrel runs from the flange back into the ball; the rear pole of the
    # shell lands just in front of it, so the wrist never pokes through a
    # panel.  Everything below is placed in cage-local axes and then carried
    # into the tool frame in one transform.
    neck_length = max(0.25 * radius, float(cage_centre[2]) - 0.30 * radius)
    neck = _place(
        o3d,
        _cylinder_z(o3d, 0.190 * radius, neck_length,
                    (0.0, 0.0, 0.5 * neck_length)),
        frame,
        np.zeros(3),
    )
    props.append(("scanner_mount", neck, COLOR_SCANNER_MOUNT, "defaultLit"))
    body = _place(
        o3d,
        _cylinder_z(
            o3d, _BODY_RADIUS_RATIO * radius, _BODY_LENGTH_RATIO * radius,
            np.asarray(_BODY_CENTRE_LOCAL, dtype=float)
            * (radius / DEFAULT_CAGE_RADIUS_MM),
        ),
        frame,
        np.zeros(3),
    )
    props.append(("scanner_body", body, COLOR_SCANNER_BODY, "defaultLit"))
    # Bellows rings on the barrel wall.  Without them the body is a smooth
    # cylinder and, seen through the aperture, reads as a plain black disc.
    for step, z_ratio in enumerate((-0.300, -0.150, 0.000)):
        bellows = o3d.geometry.TriangleMesh.create_torus(
            torus_radius=_BODY_RADIUS_RATIO * radius - 0.004 * radius,
            tube_radius=0.020 * radius,
            radial_resolution=32,
            tubular_resolution=8,
        )
        bellows.translate(cage_centre + np.array([0.0, 0.0, z_ratio * radius]))
        props.append((
            f"scanner_rib_{step}",
            _place(o3d, bellows, frame, np.zeros(3)),
            COLOR_SCANNER_BODY,
            "defaultLit",
        ))
    # Optical head: a round lens plate that *closes* the aperture, with the
    # projector and camera barrels pushing out through it.  Leaving the plate
    # out exposed the inside of the far panels, which read as holes in the
    # model rather than as a machined aperture.
    head = _place(
        o3d,
        _cylinder_z(o3d, 0.255 * radius, 0.160 * radius, (0.0, 0.0, 0.0)),
        frame,
        cage_centre + np.array([0.0, 0.0, 0.790 * radius]),
    )
    props.append(("scanner_head", head, COLOR_SCANNER_BODY, "defaultLit"))
    # One large measuring lens on the axis plus a narrow pattern projector
    # beside it.  Two equal barrels read as a pair of eyes, which is what the
    # reference instrument never looks like: its aperture carries a single
    # dominant objective.
    objective = _place(
        o3d,
        _cylinder_z(o3d, 0.135 * radius, 0.300 * radius, (0.0, 0.0, 0.0)),
        frame,
        cage_centre + np.array([0.0, 0.0, 0.880 * radius]),
    )
    props.append(("scanner_lens_main", objective, COLOR_SCANNER_MOUNT, "defaultLit"))
    collar = o3d.geometry.TriangleMesh.create_torus(
        torus_radius=0.150 * radius, tube_radius=0.018 * radius,
        radial_resolution=40, tubular_resolution=10,
    )
    collar.translate(cage_centre + np.array([0.0, 0.0, 1.012 * radius]))
    props.append((
        "scanner_lens_collar", _place(o3d, collar, frame, np.zeros(3)),
        COLOR_SCANNER_BODY, "defaultLit",
    ))
    window = _place(
        o3d,
        _cylinder_z(o3d, 0.112 * radius, 0.016 * radius, (0.0, 0.0, 0.0)),
        frame,
        cage_centre + np.array([0.0, 0.0, 1.030 * radius]),
    )
    props.append(("scanner_window_main", window, COLOR_SCANNER_LENS, "defaultLit"))
    # Pattern projector: a shallow slot above the objective, the way a
    # structured-light head is actually laid out.
    projector = _place(
        o3d,
        _box(o3d, (0.150 * radius, 0.062 * radius, 0.030 * radius),
             (0.0, 0.0, 0.0)),
        frame,
        cage_centre + np.array([0.0, 0.185 * radius, 1.006 * radius]),
    )
    props.append(("scanner_projector", projector, COLOR_SCANNER_BODY, "defaultLit"))
    aperture = _place(
        o3d,
        _box(o3d, (0.118 * radius, 0.038 * radius, 0.012 * radius),
             (0.0, 0.0, 0.0)),
        frame,
        cage_centre + np.array([0.0, 0.185 * radius, 1.020 * radius]),
    )
    props.append(("scanner_projector_glass", aperture, COLOR_SCANNER_CAM, "defaultLit"))

    # ---- The open frame: tubes, node pods, feet, targets -------------------
    tubes = _tint(_cage_tubes(o3d, radius), COLOR_CAGE_FRAME)
    tubes = _place(o3d, tubes, frame, cage_centre)
    props.append(("scanner_cage_frame", tubes, COLOR_CAGE_FRAME, "defaultLit"))
    pods = _tint(_cage_pods(o3d, radius), COLOR_CAGE_POD)
    pods = _place(o3d, pods, frame, cage_centre)
    props.append(("scanner_cage_pods", pods, COLOR_CAGE_POD, "defaultLit"))
    feet = _tint(_cage_feet(o3d, radius), COLOR_CAGE_FRAME)
    feet = _place(o3d, feet, frame, cage_centre)
    props.append(("scanner_cage_spokes", feet, COLOR_CAGE_FRAME, "defaultLit"))
    glow = _tint(_cage_glow(o3d, radius), COLOR_CAGE_GLOW)
    glow = _place(o3d, glow, frame, cage_centre)
    props.append(("scanner_cage_glow", glow, COLOR_CAGE_GLOW, "defaultUnlit"))
    bezels = _marker_sockets(o3d, radius, cage_centre, bead, count)
    bezels.transform(frame)
    props.append((
        "scanner_cage_marker_sockets",
        _tint(bezels, COLOR_CAGE_MARKER_SOCKET),
        COLOR_CAGE_MARKER_SOCKET,
        "defaultLit",
    ))
    seats = _marker_layout(radius)[:count]
    discs = _cage_markers(
        o3d, radius, seats, bead, DEFAULT_CAGE_MARKER_THICKNESS_MM
    )
    discs = _place(o3d, _tint(discs, COLOR_CAGE_MARKER), frame, cage_centre)
    props.append(("scanner_cage_markers", discs, COLOR_CAGE_MARKER, "defaultLit"))

    # The measurement volume, in +Z sensor convention (the axis the kernel
    # measures along).  The exact sensor frame wins when supplied: the volume
    # then follows every joint rigidly instead of being re-aimed at the part.
    if sensor_frame is not None:
        volume_transform = np.asarray(sensor_frame, dtype=float).reshape(4, 4)
    elif focus is not None:
        from sim.sensor_views import look_at_camera_pose

        flange_pose = sensor_views.station_camera_pose(frame, offset_mm=(0.0, 0.0, 100.0))
        pose = look_at_camera_pose(flange_pose["position_mm"], focus)
        # The camera pose looks along local -Z; flip it so the volume's +Z
        # points at ``focus``.
        volume_transform = pose_to_matrix(pose) @ np.diag([-1.0, 1.0, -1.0, 1.0])
    else:
        volume_transform = np.array(frame, dtype=float, copy=True)
    width_fov = float(fov_width_deg) if fov_width_deg else float(fov_deg)
    height_fov = (
        float(fov_height_deg)
        if fov_height_deg
        else 2.0
        * math.degrees(math.atan(math.tan(math.radians(float(fov_deg)) * 0.5) * 1.6))
    )
    points, segments = measurement_volume_lines(
        volume_transform,
        fov_width_deg=width_fov,
        fov_height_deg=height_fov,
        near_mm=float(near_mm) if near_mm else 60.0,
        far_mm=float(far_mm) if far_mm else 480.0,
    )
    fov = o3d.geometry.LineSet()
    fov.points = o3d.utility.Vector3dVector(points)
    fov.lines = o3d.utility.Vector2iVector(segments)
    fov.paint_uniform_color(list(COLOR_SCANNER_FOV))
    props.append(("scanner_fov", fov, COLOR_SCANNER_FOV, "unlitLine"))
    # Semantic overlay: green optimal work distance, amber DOF envelope,
    # red DOF limits, cyan grating/normal arrow.  Separate prop so the
    # 12-segment ``scanner_fov`` geometry contract stays stable.
    if show_zones:
        z_pts, z_segs, z_cols = measurement_volume_zones(
            volume_transform, width_fov, height_fov,
            float(near_mm) if near_mm else 60.0,
            float(far_mm) if far_mm else 480.0,
        )
        zones = o3d.geometry.LineSet()
        zones.points = o3d.utility.Vector3dVector(z_pts)
        zones.lines = o3d.utility.Vector2iVector(z_segs)
        zones.colors = o3d.utility.Vector3dVector(z_cols)
        props.append(("scanner_fov_zones", zones, COLOR_SCAN_OPTIMAL, "unlitLine"))
    return [
        (name, _tint(geometry, colour), colour, shader)
        for name, geometry, colour, shader in props
    ]


def build_trajectory_prop(
    o3d: Any,
    book: Any,
    *,
    point_radius_mm: float = 8.0,
) -> List[Tuple[str, Any, str]]:
    """Draws the operator's hand-built trajectory groups.

    ``book`` is duck-typed (``groups`` / ``active_group``) so this module stays
    free of a ``sim.trajectory_model`` import: the props only need positions.

    Every group is drawn, not just the active one.  Showing only the active
    group made switching groups look like the other groups had been deleted;
    the inactive ones are simply drawn in a dimmer cyan.  Each group is its own
    pair of objects (``path_group_<i>_points`` / ``path_group_<i>_line``) so the
    scene cache can rebuild them all at once when ``TrajectoryBook.revision``
    changes -- and only then.

    Points are unlit spheres: a lit 8 mm sphere under the studio key light
    washes out to a pale grey blob, while the amber marker beads right next to
    it read as amber.  Lines are ``unlitLine`` for the same reason.
    """
    groups = list(getattr(book, "groups", []) or [])
    active = int(getattr(book, "active_group", 0))
    props: List[Tuple[str, Any, str]] = []
    for index, group in enumerate(groups):
        colour = COLOR_TRAJECTORY if index == active else COLOR_TRAJECTORY_IDLE
        points = [
            np.asarray(point.position_mm(), dtype=float).reshape(3)
            for point in list(getattr(group, "points", []) or [])
        ]
        if not points:
            continue
        spheres: Any = None
        for centre in points:
            sphere = o3d.geometry.TriangleMesh.create_sphere(
                radius=float(point_radius_mm), resolution=10
            )
            sphere.translate(centre)
            spheres = sphere if spheres is None else spheres + sphere
        props.append(
            (f"path_group_{index}_points", _tint(spheres, colour), "defaultUnlit")
        )
        if len(points) >= 2:
            line = o3d.geometry.LineSet()
            line.points = o3d.utility.Vector3dVector([list(row) for row in points])
            line.lines = o3d.utility.Vector2iVector(
                [[step, step + 1] for step in range(len(points) - 1)]
            )
            line.paint_uniform_color(list(colour))
            props.append((f"path_group_{index}_line", line, "unlitLine"))
    return props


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
