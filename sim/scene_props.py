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
    "COLOR_TRAJECTORY",
    "COLOR_TRAJECTORY_IDLE",
    "build_tracker_props",
    "build_scanner_prop",
    "build_turntable_prop",
    "build_trajectory_prop",
    "ball_cage_lattice",
    "cage_kwargs_from_dataset",
    "cage_marker_world_positions",
    "pose_to_matrix",
    "camera_frustum_lines",
    "measurement_volume_lines",
]

COLOR_TRACKER_BODY: Tuple[float, float, float] = (0.24, 0.16, 0.34)
COLOR_TRACKER_LENS: Tuple[float, float, float] = (0.62, 0.34, 0.78)
COLOR_SCANNER_BODY: Tuple[float, float, float] = (0.13, 0.16, 0.21)
COLOR_SCANNER_LENS: Tuple[float, float, float] = (0.92, 0.40, 0.08)
COLOR_SCANNER_FOV: Tuple[float, float, float] = (0.95, 0.62, 0.20)
#: Cool blue-grey carbon fibre for the tool-mounted ball cage. Kept *darker*
#: than the target balls on purpose: a bright frame competes with the amber
#: spheres and both read as one pale blob. This level measured +21%
#: marker/frame contrast under the studio lighting while still separating
#: cleanly from the (0.09, 0.11, 0.15) background.
COLOR_CAGE_FRAME: Tuple[float, float, float] = (0.19, 0.21, 0.26)
#: Amber target balls on the cage. Deliberately *deeper* than the nominal
#: (1.00, 0.72, 0.12): Filament's tone map lifts bright saturated colours
#: toward white, so that value rendered as a pale cream (232, 215, 136).
#: Rendering an isolated bead with this input produces ~(227, 180, 38), which
#: restores the intended amber hue after tone mapping.
COLOR_CAGE_MARKER: Tuple[float, float, float] = (0.80, 0.35, 0.00)
#: Hand-built trajectory: cyan against the planner's amber path, so "what I
#: taught" and "what the planner produced" never read as the same polyline.
COLOR_TRAJECTORY: Tuple[float, float, float] = (0.00, 0.62, 0.90)
COLOR_TRAJECTORY_IDLE: Tuple[float, float, float] = (0.00, 0.32, 0.48)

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
#: Scanner body half extents (mm) in cage-local axes. The lattice spokes start
#: on this box surface, so the cage is bolted to the head instead of floating
#: around it.
_BODY_HALF_EXTENT = (54.0, 36.0, 26.0)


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
    scene (same lattice, same farthest-point pick, same frame transform), so
    the Tracker previews project the same markers the operator sees on the
    arm -- not a second, drifting copy of them.
    """
    cage_radius = float(radius) if radius and radius > 0 else DEFAULT_CAGE_RADIUS_MM
    bead_count = int(count) if count and count > 0 else DEFAULT_CAGE_MARKER_COUNT
    frame = np.asarray(tool_frame, dtype=float).reshape(4, 4)
    lattice = ball_cage_lattice(cage_radius)
    nodes = lattice[0]
    directions = nodes / float(cage_radius)
    chosen = _farthest_point_indices(directions, np.arange(len(nodes)), bead_count)
    centre = np.asarray(centre_local, dtype=float).reshape(3)
    world: List[List[float]] = []
    for index in chosen:
        local = nodes[index] + centre
        point = frame[:3, :3] @ local + frame[:3, 3]
        world.append([float(value) for value in point])
    return world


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


def _farthest_point_indices(
    directions: np.ndarray,
    candidates: Sequence[int],
    count: int,
    seed: Sequence[float] = (0.0, 1.0, 0.0),
) -> List[int]:
    """Greedy maximin spread: deterministic, no random seed needed.

    Used for both the target balls and the mounting spokes so the layout is
    reproducible across runs and machine builds -- a scene that reshuffles
    itself on every rebuild would be un-diffable in screenshots.
    """
    pool = np.asarray(candidates, dtype=int)
    if len(pool) == 0:
        return []
    wanted = max(1, min(int(count), len(pool)))
    taken = np.zeros(len(directions), dtype=bool)
    chosen = [int(pool[int(np.argmax(directions[pool] @ np.asarray(seed, dtype=float)))])]
    taken[chosen[0]] = True
    while len(chosen) < wanted:
        separation = np.min(1.0 - directions[pool] @ directions[chosen].T, axis=1)
        separation[taken[pool]] = -np.inf
        pick = int(pool[int(np.argmax(separation))])
        chosen.append(pick)
        taken[pick] = True
    return chosen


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
    mesh = o3d.geometry.TriangleMesh.create_cylinder(
        radius=float(radius), height=float(length), resolution=int(resolution)
    )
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


def _body_surface_point(direction: np.ndarray) -> np.ndarray:
    """Where a ray from the body centre along ``direction`` leaves the body."""
    unit = direction / float(np.linalg.norm(direction))
    scales = [
        half / abs(component) if abs(component) > 1e-9 else math.inf
        for half, component in zip(_BODY_HALF_EXTENT, unit)
    ]
    return unit * min(scales)


def _cage_sections(radius: float) -> Tuple[float, float, float, float]:
    """Rib / pad cross-sections for a cage of this radius.

    Scaled with the radius so a 45 mm cage does not end up as thick-walled as a
    95 mm one, and floored so a tiny cage still has printable members.
    """
    return (
        max(2.5, 0.105 * radius),   # rib width, tangential
        max(1.2, 0.032 * radius),   # rib thickness, radial
        max(2.0, 0.095 * radius),   # node pad radius
        max(1.5, 0.045 * radius),   # node pad height
    )


def _ball_cage(
    o3d: Any, radius: float, centre: Sequence[float], lattice: Tuple[np.ndarray, np.ndarray]
) -> Any:
    """The cage itself: 90 carbon ribs and 60 node pads as one solid mesh.

    Kept separate from the mounting spokes because this mesh defines the part
    that is actually spherical: its bounding box has to stay ``2 * radius``
    wide so config overrides remain predictable.
    """
    nodes, ribs = lattice
    rib_width, rib_thickness, pad_radius, pad_height = _cage_sections(radius)
    directions = nodes / float(radius)

    parts = _MeshAccumulator()
    for first, second in ribs:
        parts.add(
            _rib(o3d, nodes[first], nodes[second], rib_width, rib_thickness, 0.45 * pad_radius)
        )
    for node, direction in zip(nodes, directions):
        # The pad's outer face has to clear the rib's outer face, otherwise the
        # rib corners poke through the node as little flaps and the part reads
        # as an assembly of sticks rather than a bonded joint.
        outer = radius + 0.5 * rib_thickness
        parts.add(
            _oriented_tube(
                o3d,
                pad_radius,
                pad_height,
                direction * (outer - 0.5 * pad_height),
                direction,
                12,
            )
        )
    mesh = parts.build(o3d)
    mesh.translate(np.asarray(centre, dtype=float).reshape(3))
    return mesh


def _cage_mount_spokes(
    o3d: Any, radius: float, centre: Sequence[float], lattice: Tuple[np.ndarray, np.ndarray]
) -> Any:
    """Six radial arms tying the cage to the scanner head.

    Built in the lattice's own frame, where the scanner body is centred on the
    origin, so each arm starts on the body surface and ends inside a node pad.
    An unattached ball floating around the head is exactly the kind of thing
    that reads as a modelling error, so the cage is bolted on rather than
    merely concentric.
    """
    nodes = lattice[0]
    _, rib_thickness, _, pad_height = _cage_sections(radius)
    spoke_radius = max(2.0, 0.050 * radius)
    directions = nodes / float(radius)
    # Node pad spans [radius + t/2 - pad_height, radius + t/2]; end the arm in
    # the middle of that band so it is genuinely welded into the pad.
    pad_middle = radius + 0.5 * rib_thickness - 0.5 * pad_height
    equator = np.flatnonzero(np.abs(directions[:, 2]) < 0.35)
    chosen = _farthest_point_indices(
        directions,
        equator if len(equator) >= 6 else np.arange(len(nodes)),
        6,
        seed=(1.0, 0.0, 0.0),
    )

    parts = _MeshAccumulator()
    for index in chosen:
        direction = directions[index]
        start = _body_surface_point(direction)
        end = direction * pad_middle
        length = float(np.linalg.norm(end - start))
        if length <= 1.0:
            continue
        parts.add(_oriented_tube(o3d, spoke_radius, length, 0.5 * (start + end), end - start, 10))
    mesh = parts.build(o3d)
    mesh.translate(np.asarray(centre, dtype=float).reshape(3))
    return mesh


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

    A carbon-fibre ball cage (see :func:`ball_cage_lattice`) is mounted on the
    same tool frame, with 360° target balls seated on its nodes -- the same
    arrangement the HyperScan product uses, so the operator can see the tracked
    target move with the arm.  ``marker_count`` is capped at the 60 lattice
    nodes: every ball has to sit on a node, and there is nowhere else to put
    one.  A request above that is served with one ball per node.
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

    # Tool-mounted carbon cage: ribs, node pads and mounting spokes as one
    # solid mesh, with target balls seated on selected lattice nodes. All of it
    # is transformed by ``frame`` so the assembly follows every joint.
    cage_centre = np.asarray(_CAGE_CENTRE_LOCAL, dtype=float)
    lattice = ball_cage_lattice(radius)
    nodes = lattice[0]
    cage = _ball_cage(o3d, radius, cage_centre, lattice)
    cage.transform(frame)
    props.append(("scanner_cage_frame", cage, COLOR_CAGE_FRAME, "defaultLit"))
    spokes = _cage_mount_spokes(o3d, radius, cage_centre, lattice)
    spokes.transform(frame)
    props.append(("scanner_cage_spokes", spokes, COLOR_CAGE_FRAME, "defaultLit"))
    directions = nodes / float(radius)
    for index, node in enumerate(nodes[_farthest_point_indices(directions, np.arange(len(nodes)), count)]):
        bead_mesh = o3d.geometry.TriangleMesh.create_sphere(
            radius=bead, resolution=12
        )
        bead_mesh = _place(o3d, bead_mesh, frame, node + cage_centre)
        props.append((
            f"scanner_cage_marker_{index}",
            _tint(bead_mesh, COLOR_CAGE_MARKER),
            COLOR_CAGE_MARKER,
            "defaultUnlit",
        ))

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
