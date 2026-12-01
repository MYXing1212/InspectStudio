# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T04-1 collision kernel tests: geometric primitives, BVH, precision tiers, CCD.

Coverage map (what QA re-checks):

1. Primitive correctness against analytic cases *and* an independent numpy
   reference implementation (point-triangle / segment-segment).
2. Degenerate triangles (collinear / coincident vertices) must never yield NaN.
3. BVH vs brute force: identical `collided` and `minDistanceMm` (1e-9) on a
   300-triangle random mesh with 50 random capsules, in every precision tier.
4. Precision-tier invariants (see CollisionChecker.h "Numeric contract"):
   balanced == precise; fast never misses a balanced collision; inside the
   safety margin fast is a true lower bound of the exact distance.
5. Config plumbing: robot.json `collision` block, radii-count validation with
   expected/actual in `details`, strict enum/string validation.
6. KinematicChain.link_frames (non-breaking T04 extension) and the capsule
   chain built from it; CCD sweep detection.

Run from the repository root:
    python -m pytest tests/test_t04_collision.py -v
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import inspect_core as core

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"

ROBOT = (CONFIGS / "robot.json").read_text(encoding="utf-8")
EXPECTED_RADII = [70.0, 65.0, 55.0, 45.0, 38.0, 32.0, 30.0]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _error_code(exc_info) -> str:
    """Extract `code` from the structured pybind11 exception payload."""
    value = exc_info.value
    for arg in value.args:
        if isinstance(arg, dict) and "code" in arg:
            return str(arg["code"])
    text = str(value)
    for candidate in ("CONFIG_INVALID", "COLLISION_DETECTED", "INTERNAL"):
        if candidate in text:
            return candidate
    return "UNKNOWN"


def _error_details(exc_info) -> dict:
    for arg in exc_info.value.args:
        if isinstance(arg, dict) and "details" in arg:
            return json.loads(arg["details"])
    return {}


def _mesh_from_triangles(triangles, mesh_id: str = "mesh") -> core.Mesh:
    """Builds a Mesh from an explicit list of (3, 3) triangle corner arrays."""
    vertices = []
    normals = []
    indices = []
    for corners in triangles:
        base = len(vertices)
        corner_array = np.asarray(corners, dtype=float)
        normal = np.cross(corner_array[1] - corner_array[0],
                          corner_array[2] - corner_array[0])
        length = float(np.linalg.norm(normal))
        normal = normal / length if length > 0.0 else np.zeros(3)
        for point in corner_array:
            vertices.append([float(value) for value in point])
            normals.append([float(value) for value in normal])
        indices.append([base, base + 1, base + 2])

    mesh = core.Mesh()
    mesh.id = mesh_id
    mesh.vertices = vertices
    mesh.normals = normals
    mesh.triangles = indices
    return mesh


def _scene(workpiece_triangles, obstacle_triangles=None) -> core.Scene:
    scene = core.Scene()
    scene.robot.dof = 6
    scene.workpiece = _mesh_from_triangles(workpiece_triangles, "workpiece")
    if obstacle_triangles:
        scene.obstacles = [_mesh_from_triangles(obstacle_triangles, "obstacle")]
    return scene


def _capsule(link_index: int, a, b, radius_mm: float) -> core.LinkCapsule:
    capsule = core.LinkCapsule()
    capsule.link_index = int(link_index)
    capsule.a = [float(value) for value in a]
    capsule.b = [float(value) for value in b]
    capsule.radius_mm = float(radius_mm)
    return capsule


def _query(capsules, margin_mm: float, mode) -> core.CollisionQuery:
    query = core.CollisionQuery()
    query.capsules = list(capsules)
    query.safety_margin_mm = float(margin_mm)
    query.mode = mode
    return query


def _open_wall(size: float = 60.0, z: float = 0.0):
    """Two triangles forming a solid quad in the plane z = const."""
    half = 0.5 * size
    p00 = [-half, -half, z]
    p10 = [half, -half, z]
    p11 = [half, half, z]
    p01 = [-half, half, z]
    return [[p00, p10, p11], [p00, p11, p01]]


# --- Independent numpy references -----------------------------------------
def _point_segment_distance(p, a, b) -> float:
    p, a, b = (np.asarray(value, dtype=float) for value in (p, a, b))
    ab = b - a
    denominator = float(ab @ ab)
    if denominator <= 0.0:
        return float(np.linalg.norm(p - a))
    t = max(0.0, min(1.0, float((p - a) @ ab) / denominator))
    return float(np.linalg.norm(p - (a + t * ab)))


def _reference_point_triangle_distance(p, a, b, c) -> float:
    """Independent reference: plane projection when inside, else the boundary."""
    p, a, b, c = (np.asarray(value, dtype=float) for value in (p, a, b, c))
    ab = b - a
    ac = c - a
    normal = np.cross(ab, ac)
    normal_squared = float(normal @ normal)
    if normal_squared > 0.0:
        height = float((p - a) @ normal) / math.sqrt(normal_squared)
        projected = p - height * normal / math.sqrt(normal_squared)
        d00 = float(ab @ ab)
        d01 = float(ab @ ac)
        d11 = float(ac @ ac)
        v2 = projected - a
        d20 = float(v2 @ ab)
        d21 = float(v2 @ ac)
        denominator = d00 * d11 - d01 * d01
        if denominator > 0.0:
            v = (d11 * d20 - d01 * d21) / denominator
            w = (d00 * d21 - d01 * d20) / denominator
            if v >= -1e-12 and w >= -1e-12 and v + w <= 1.0 + 1e-12:
                return abs(height)
    return min(
        _point_segment_distance(p, a, b),
        _point_segment_distance(p, b, c),
        _point_segment_distance(p, c, a),
    )


def _reference_segment_segment_distance(p0, p1, q0, q1, steps: int = 400) -> float:
    """Grid search over both parameters; accurate to ~(|u|+|v|)/(2*steps)."""
    p0, p1, q0, q1 = (np.asarray(value, dtype=float) for value in (p0, p1, q0, q1))
    parameters = np.linspace(0.0, 1.0, steps + 1)
    points_a = p0 + np.outer(parameters, p1 - p0)
    points_b = q0 + np.outer(parameters, q1 - q0)
    differences = points_a[:, None, :] - points_b[None, :, :]
    return float(np.sqrt((differences ** 2).sum(axis=2).min()))


def _reference_segment_triangle_hit(p0, p1, a, b, c) -> bool:
    p0, p1, a, b, c = (np.asarray(value, dtype=float) for value in (p0, p1, a, b, c))
    normal = np.cross(b - a, c - a)
    norm = float(np.linalg.norm(normal))
    if norm <= 0.0:
        return False
    normal = normal / norm
    d0 = float((p0 - a) @ normal)
    d1 = float((p1 - a) @ normal)
    if abs(d0 - d1) < 1e-12:
        return False  # parallel
    t = d0 / (d0 - d1)
    if t < -1e-9 or t > 1.0 + 1e-9:
        return False
    hit = p0 + t * (p1 - p0)
    for u, v in ((a, b), (b, c), (c, a)):
        if float(np.cross(v - u, hit - u) @ normal) < -1e-9:
            return False
    return True


# ---------------------------------------------------------------------------
# 1. Point / triangle
# ---------------------------------------------------------------------------
def test_point_triangle_distance_analytic_cases():
    a, b, c = [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]

    # On the face.
    assert core.geom.point_triangle_distance([1.0, 1.0, 0.0], a, b, c) == pytest.approx(0.0, abs=1e-12)
    # Above the interior: the answer is the height, not the distance to an edge.
    assert core.geom.point_triangle_distance([1.0, 1.0, 7.0], a, b, c) == pytest.approx(7.0)
    # Vertex region A (3-4-5 triangle).
    assert core.geom.point_triangle_distance([-3.0, -4.0, 0.0], a, b, c) == pytest.approx(5.0)
    # Edge region AB.
    assert core.geom.point_triangle_distance([5.0, -2.0, 0.0], a, b, c) == pytest.approx(2.0)
    # Edge region BC: closest point is the midpoint (5, 5, 0) of the hypotenuse.
    assert core.geom.point_triangle_distance([7.0, 7.0, 4.0], a, b, c) == pytest.approx(math.sqrt(24.0))
    # Vertex region C.
    assert core.geom.point_triangle_distance([0.0, 13.0, 0.0], a, b, c) == pytest.approx(3.0)


def test_point_triangle_distance_matches_numpy_reference():
    rng = np.random.default_rng(20261128)
    for _ in range(200):
        corners = rng.normal(scale=40.0, size=(3, 3))
        point = rng.normal(scale=60.0, size=3)
        expected = _reference_point_triangle_distance(
            point, corners[0], corners[1], corners[2]
        )
        actual = core.geom.point_triangle_distance(
            point, corners[0], corners[1], corners[2]
        )
        assert actual == pytest.approx(expected, abs=1e-9)


def test_degenerate_triangles_never_produce_nan():
    p = [3.0, -7.0, 12.0]

    # Three collinear points (zero area).
    collinear = ([0.0, 0.0, 0.0], [10.0, 10.0, 10.0], [20.0, 20.0, 20.0])
    value = core.geom.point_triangle_distance(p, *collinear)
    assert math.isfinite(value)
    # The answer must be the minimum distance to the three edges.
    edges = [
        _point_segment_distance(p, collinear[0], collinear[1]),
        _point_segment_distance(p, collinear[1], collinear[2]),
        _point_segment_distance(p, collinear[2], collinear[0]),
    ]
    assert value == pytest.approx(min(edges), abs=1e-9)

    # Two coincident vertices (still zero area).
    coincident = ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    assert math.isfinite(core.geom.point_triangle_distance(p, *coincident))

    # All three vertices identical.
    identical = ([2.0, 2.0, 2.0], [2.0, 2.0, 2.0], [2.0, 2.0, 2.0])
    value = core.geom.point_triangle_distance(p, *identical)
    assert value == pytest.approx(float(np.linalg.norm(np.array(p) - np.array([2.0, 2.0, 2.0]))))

    # Capsule vs degenerate triangle: finite signed distance, no NaN.
    for radius in (0.0, 1.0, 5.0):
        distance = core.geom.capsule_triangle_distance(
            [-5.0, 0.0, 0.0], [5.0, 0.0, 0.0], radius, *collinear
        )
        assert math.isfinite(distance)

    # Segment vs degenerate triangle never reports a spurious intersection
    # (the determinant vanishes, so the parallel branch must reject it).
    hit, parameter = core.geom.segment_triangle_intersect(
        [0.0, 0.0, -5.0], [0.0, 0.0, 5.0], *collinear
    )
    assert hit is False
    assert parameter == 0.0


# ---------------------------------------------------------------------------
# 2. Segment / triangle
# ---------------------------------------------------------------------------
def test_segment_triangle_intersection_cases():
    a, b, c = [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]

    # Orthogonal pierce through the interior: parameter must be the midpoint.
    hit, parameter = core.geom.segment_triangle_intersect(
        [2.0, 2.0, -4.0], [2.0, 2.0, 4.0], a, b, c
    )
    assert hit is True
    assert parameter == pytest.approx(0.5)

    # Same segment, reversed direction: still a hit (two-sided test).
    hit, parameter = core.geom.segment_triangle_intersect(
        [2.0, 2.0, 4.0], [2.0, 2.0, -4.0], a, b, c
    )
    assert hit is True
    assert parameter == pytest.approx(0.5)

    # Parallel to the plane, above it: no intersection.
    hit, _ = core.geom.segment_triangle_intersect(
        [-5.0, 2.0, 3.0], [15.0, 2.0, 3.0], a, b, c
    )
    assert hit is False

    # Orthogonal but passing outside the triangle (u out of range).
    hit, _ = core.geom.segment_triangle_intersect(
        [20.0, 2.0, -4.0], [20.0, 2.0, 4.0], a, b, c
    )
    assert hit is False

    # Endpoint exactly on a vertex counts as a graze.
    hit, parameter = core.geom.segment_triangle_intersect(
        [0.0, 0.0, 0.0], [0.0, 0.0, 6.0], a, b, c
    )
    assert hit is True
    assert parameter == pytest.approx(0.0)

    # Segment that ends before reaching the plane: no hit.
    hit, _ = core.geom.segment_triangle_intersect(
        [2.0, 2.0, -8.0], [2.0, 2.0, -1.0], a, b, c
    )
    assert hit is False

    # Cross-check against the independent reference on random input.
    rng = np.random.default_rng(7)
    for _ in range(200):
        corners = rng.normal(scale=30.0, size=(3, 3))
        p0 = rng.normal(scale=30.0, size=3)
        p1 = rng.normal(scale=30.0, size=3)
        expected = _reference_segment_triangle_hit(p0, p1, *corners)
        actual, _ = core.geom.segment_triangle_intersect(p0, p1, *corners)
        if expected != actual:
            # Allow disagreement only for grazing cases within 1e-9 of the event.
            distance = core.geom.capsule_triangle_distance(
                p0, p1, 0.0, *corners
            )
            assert abs(distance) < 1e-9
        else:
            assert actual is expected


# ---------------------------------------------------------------------------
# 3. Segment / segment
# ---------------------------------------------------------------------------
def test_segment_segment_distance_cases():
    # Perpendicular crossing -> 0.
    assert core.geom.segment_segment_distance(
        [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0]
    ) == pytest.approx(0.0, abs=1e-12)

    # Parallel offset -> the offset.
    assert core.geom.segment_segment_distance(
        [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 3.0], [10.0, 0.0, 3.0]
    ) == pytest.approx(3.0)

    # Skew segments, closest pair strictly inside both -> the perpendicular gap.
    assert core.geom.segment_segment_distance(
        [0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 3.0, -2.0], [2.0, 3.0, 2.0]
    ) == pytest.approx(3.0)

    # Clamped case: the projection falls outside the second segment.
    assert core.geom.segment_segment_distance(
        [0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 3.0, 2.0], [0.0, 3.0, 6.0]
    ) == pytest.approx(math.sqrt(13.0))

    # Degenerate second segment (a point).
    assert core.geom.segment_segment_distance(
        [0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 3.0, 0.0], [2.0, 3.0, 0.0]
    ) == pytest.approx(3.0)

    # Both degenerate to the same point.
    assert core.geom.segment_segment_distance(
        [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]
    ) == pytest.approx(0.0)


def test_segment_segment_distance_matches_grid_reference():
    rng = np.random.default_rng(99)
    for _ in range(6):
        p0 = rng.normal(scale=10.0, size=3)
        p1 = p0 + rng.normal(scale=10.0, size=3)
        q0 = rng.normal(scale=10.0, size=3)
        q1 = q0 + rng.normal(scale=10.0, size=3)
        actual = core.geom.segment_segment_distance(p0, p1, q0, q1)
        reference = _reference_segment_segment_distance(p0, p1, q0, q1)
        assert actual == pytest.approx(reference, abs=5e-3)


# ---------------------------------------------------------------------------
# 4. Capsule predicates
# ---------------------------------------------------------------------------
def test_capsule_aabb_overlap_cases():
    aabb_min = [-5.0, -5.0, -5.0]
    aabb_max = [5.0, 5.0, 5.0]

    # Axis crossing the box.
    assert core.geom.capsule_aabb_overlap(
        [-20.0, 0.0, 0.0], [20.0, 0.0, 0.0], 0.0, aabb_min, aabb_max
    )
    # Axis fully outside, but within radius.
    assert core.geom.capsule_aabb_overlap(
        [-20.0, 0.0, 7.0], [20.0, 0.0, 7.0], 3.0, aabb_min, aabb_max
    )
    # Axis fully outside and beyond the radius.
    assert not core.geom.capsule_aabb_overlap(
        [-20.0, 0.0, 7.0], [20.0, 0.0, 7.0], 1.0, aabb_min, aabb_max
    )
    # Axis parallel to a slab and outside it: the early exit must fire.
    assert not core.geom.capsule_aabb_overlap(
        [0.0, 0.0, 40.0], [0.0, 0.0, 60.0], 2.0, aabb_min, aabb_max
    )
    # Endpoint inside the box.
    assert core.geom.capsule_aabb_overlap(
        [0.0, 0.0, 0.0], [80.0, 0.0, 0.0], 0.0, aabb_min, aabb_max
    )


def test_capsule_triangle_distance_analytic():
    a, b, c = [0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [0.0, 40.0, 0.0]

    # Capsule axis hovering above the triangle interior: the answer is
    # height - radius, NOT (distance to an edge) - radius.
    assert core.geom.capsule_triangle_distance(
        [5.0, 5.0, 10.0], [15.0, 5.0, 10.0], 2.0, a, b, c
    ) == pytest.approx(8.0)

    # Axis piercing the triangle: the triangle sits radius deep in the capsule.
    assert core.geom.capsule_triangle_distance(
        [8.0, 8.0, -6.0], [8.0, 8.0, 6.0], 3.0, a, b, c
    ) == pytest.approx(-3.0)

    # Parallel to the plane and well outside the triangle: the closest pair is
    # (segment endpoint, triangle vertex a).
    assert core.geom.capsule_triangle_distance(
        [-100.0, 0.0, 0.0], [-100.0, 0.0, 40.0], 1.0, a, b, c
    ) == pytest.approx(99.0)

    # Touching exactly.
    assert core.geom.capsule_triangle_distance(
        [5.0, 5.0, 4.0], [15.0, 5.0, 4.0], 4.0, a, b, c
    ) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 5. KinematicChain.link_frames (non-breaking T04 extension)
# ---------------------------------------------------------------------------
def test_kinematic_chain_link_frames_matches_forward_kinematics():
    chain = core.KinematicChain.from_simulation_config(ROBOT)
    q = [0.3, -0.7, 1.1, 0.2, -0.9, 0.4]
    frames = chain.link_frames(q)

    assert len(frames) == chain.dof() + 1 == 7
    assert frames[0] == pytest.approx(np.eye(4))
    assert frames[-1] == pytest.approx(core.pose_matrix(chain.forward_kinematics(q)))

    for frame in frames:
        assert np.isfinite(frame).all()
        assert frame[3] == pytest.approx([0.0, 0.0, 0.0, 1.0])

    # Different configurations must give different frames (not a cached FK).
    other = chain.link_frames([value + 0.2 for value in q])
    assert not np.allclose(frames[-1], other[-1])


def test_kinematic_chain_link_frames_rejects_wrong_size():
    chain = core.KinematicChain.from_simulation_config(ROBOT)
    with pytest.raises(core.InspectRuntimeError) as exc_info:
        chain.link_frames([0.0, 0.0, 0.0])
    assert _error_code(exc_info) == "CONFIG_INVALID"


# ---------------------------------------------------------------------------
# 6. Configuration plumbing
# ---------------------------------------------------------------------------
def test_collision_config_from_robot_json():
    scene = _scene(_open_wall())
    checker = core.CollisionChecker.from_config(scene, ROBOT)

    assert checker.link_radii() == pytest.approx(EXPECTED_RADII)
    assert checker.link_radii_specified() is True
    assert checker.safety_margin_mm() == pytest.approx(5.0)
    assert checker.default_mode() == core.CollisionMode.BALANCED
    assert checker.expected_link_count() == 7

    checker.build()
    assert checker.built() is True
    assert checker.triangle_count() == 2
    assert checker.bvh_node_count() >= 1


def test_collision_config_rejects_wrong_link_radius_count():
    scene = _scene(_open_wall())
    checker = core.CollisionChecker(scene, [70.0, 65.0, 55.0, 45.0, 38.0, 32.0])
    with pytest.raises(core.InspectRuntimeError) as exc_info:
        checker.build()
    assert _error_code(exc_info) == "CONFIG_INVALID"
    details = _error_details(exc_info)
    assert details["expected"] == 7
    assert details["actual"] == 6
    assert details["field"] == "collision.link_radii_mm"

    # The configuration block is derived from robot.json, so a truncated array
    # in the config must be caught the same way.
    robot = json.loads(ROBOT)
    robot["collision"]["link_radii_mm"] = [70.0, 65.0]
    truncated = core.CollisionChecker.from_config(
        scene, json.dumps(robot, ensure_ascii=False)
    )
    with pytest.raises(core.InspectRuntimeError) as exc_info:
        truncated.build()
    details = _error_details(exc_info)
    assert details["expected"] == 7
    assert details["actual"] == 2


def test_collision_config_rejects_unknown_mode_and_missing_block():
    scene = _scene(_open_wall())

    robot = json.loads(ROBOT)
    robot["collision"]["mode"] = "turbo"
    with pytest.raises(core.InspectRuntimeError) as exc_info:
        core.CollisionChecker.from_config(scene, json.dumps(robot, ensure_ascii=False))
    assert _error_code(exc_info) == "CONFIG_INVALID"
    assert _error_details(exc_info)["allowed"] == ["fast", "balanced", "precise"]

    robot = json.loads(ROBOT)
    robot.pop("collision")
    with pytest.raises(core.InspectRuntimeError) as exc_info:
        core.CollisionChecker.from_config(scene, json.dumps(robot, ensure_ascii=False))
    assert _error_code(exc_info) == "CONFIG_INVALID"
    assert _error_details(exc_info)["field"] == "collision"


def test_fidelity_tier_maps_onto_collision_tier():
    assert core.collision_mode_from_fidelity(core.FidelityLevel.LOW) == core.CollisionMode.FAST
    assert core.collision_mode_from_fidelity(core.FidelityLevel.MID) == core.CollisionMode.BALANCED
    assert core.collision_mode_from_fidelity(core.FidelityLevel.HIGH) == core.CollisionMode.PRECISE

    robot = json.loads(ROBOT)
    fidelity = json.loads((CONFIGS / "fidelity.json").read_text(encoding="utf-8"))
    assert fidelity["levels"]  # config carries the three tiers
    assert robot["collision"]["mode"] in ("fast", "balanced", "precise")


def test_invalid_collision_mode_enum_raises_structured_error():
    scene = _scene(_open_wall())
    checker = core.CollisionChecker(scene, EXPECTED_RADII)
    checker.build()
    query = _query([_capsule(0, [0, 0, 20], [0, 0, 40], 5.0)], 0.0,
                   core.CollisionMode(999))
    with pytest.raises(core.InspectRuntimeError) as exc_info:
        checker.query(query)
    assert _error_code(exc_info) == "CONFIG_INVALID"
    details = _error_details(exc_info)
    assert details["mode"] == 999
    assert details["allowed"] == ["fast", "balanced", "precise"]


def test_malformed_capsule_and_negative_margin_rejected():
    scene = _scene(_open_wall())
    checker = core.CollisionChecker(scene, EXPECTED_RADII)
    checker.build()

    with pytest.raises(core.InspectRuntimeError) as exc_info:
        checker.query(_query([_capsule(0, [0, 0, 0], [0, 0, 10], 0.0)], 0.0,
                             core.CollisionMode.BALANCED))
    assert _error_code(exc_info) == "CONFIG_INVALID"

    with pytest.raises(core.InspectRuntimeError) as exc_info:
        checker.query(_query([_capsule(0, [0, 0, 0], [0, 0, 10], 2.0)], -1.0,
                             core.CollisionMode.BALANCED))
    assert _error_code(exc_info) == "CONFIG_INVALID"


# ---------------------------------------------------------------------------
# 7. BVH behaviour
# ---------------------------------------------------------------------------
def test_empty_scene_is_collision_free():
    scene = core.Scene()
    scene.robot.dof = 6
    checker = core.CollisionChecker(scene, EXPECTED_RADII)
    checker.build()
    assert checker.triangle_count() == 0
    assert checker.bvh_node_count() == 0

    for mode in (core.CollisionMode.FAST, core.CollisionMode.BALANCED,
                 core.CollisionMode.PRECISE):
        hit = checker.query(_query([_capsule(0, [-50, 0, 0], [50, 0, 0], 5.0)],
                                   1.0, mode))
        assert hit.collided is False
        assert math.isinf(hit.min_distance_mm)
        assert hit.link_index == -1
        assert hit.mesh_index == -1
        assert hit.proof_status == "partial"
        assert "workpiece_geometry" in hit.unmodeled_entities


def test_empty_workpiece_never_reports_complete_collision_proof():
    scene = core.Scene()
    scene.robot.dof = 6
    checker = core.CollisionChecker(scene, EXPECTED_RADII)
    checker.build()

    hit = checker.query(_query([
        _capsule(6, [0.0, 0.0, 20.0], [0.0, 0.0, 40.0], 5.0)
    ], 0.0, core.CollisionMode.PRECISE))

    assert hit.proof_status == "partial"
    assert "workpiece_geometry" in hit.unmodeled_entities


def test_static_collision_reports_provenance():
    scene = _scene(_open_wall(120.0))
    checker = core.CollisionChecker(scene, EXPECTED_RADII)
    checker.build()

    penetrating = _query([_capsule(3, [0.0, 0.0, -30.0], [0.0, 0.0, 30.0], 4.0)],
                         0.0, core.CollisionMode.PRECISE)
    hit = checker.query(penetrating)
    assert hit.collided is True
    assert hit.link_index == 3
    assert hit.mesh_index == -1  # workpiece
    assert hit.triangle_index in (0, 1)
    assert hit.min_distance_mm == pytest.approx(-4.0)

    # Same geometry as an obstacle: provenance flips to meshIndex 0.
    obstacle_scene = _scene([[[0.0, -1.0, -40.0], [1.0, 0.0, -40.0], [0.0, 1.0, -40.0]]],
                            _open_wall(120.0))
    obstacle_checker = core.CollisionChecker(obstacle_scene, EXPECTED_RADII)
    obstacle_checker.build()
    hit = obstacle_checker.query(penetrating)
    assert hit.collided is True
    assert hit.mesh_index == 0
    assert hit.triangle_index in (0, 1)

    report = json.loads(hit.to_json())
    assert report["collided"] is True
    assert report["mesh_index"] == 0
    assert report["min_distance_mm"] == pytest.approx(-4.0)


def test_bvh_matches_brute_force_on_random_mesh():
    """Requirement 3: BVH and the brute-force reference must agree exactly.

    Fixed seed 42 so the case is reproducible; 300 triangles, 50 capsules,
    all three precision tiers (150 comparisons).
    """
    rng = np.random.default_rng(42)
    triangles = []
    for _ in range(300):
        centre = rng.uniform(-80.0, 80.0, size=3)
        triangles.append(centre + rng.normal(scale=22.0, size=(3, 3)))

    scene = _scene(triangles)
    checker = core.CollisionChecker(scene, EXPECTED_RADII)
    checker.build()
    assert checker.triangle_count() == 300
    assert checker.bvh_node_count() > 1

    modes = (core.CollisionMode.FAST, core.CollisionMode.BALANCED,
             core.CollisionMode.PRECISE)
    compared = 0
    for _ in range(50):
        anchor = rng.uniform(-110.0, 110.0, size=3)
        endpoint = anchor + rng.normal(scale=35.0, size=3)
        margin = float(rng.choice([0.0, 1.0, 5.0]))
        for mode in modes:
            query = _query([_capsule(0, anchor, endpoint, float(rng.uniform(2.0, 30.0)))],
                           margin, mode)
            accelerated = checker.query(query)
            reference = checker.query_brute_force(query)
            assert accelerated.collided == reference.collided
            if math.isinf(reference.min_distance_mm):
                assert math.isinf(accelerated.min_distance_mm)
            else:
                assert accelerated.min_distance_mm == pytest.approx(
                    reference.min_distance_mm, abs=1e-9
                )
            if accelerated.collided:
                assert accelerated.min_distance_mm <= margin + 1e-9
                assert accelerated.link_index == 0
            compared += 1
    assert compared == 150


def test_precision_tier_invariants_on_random_queries():
    """Requirement 4: `fast.collided => balanced.collided => precise.collided`.

    FAST may prune aggressively but must never miss a collision; its reported
    distance is an AABB lower bound, not the exact clearance. A FAST miss is a
    hard failure and the offending capsule is printed.
    """
    rng = np.random.default_rng(20261129)
    triangles = []
    for _ in range(200):
        centre = rng.uniform(-60.0, 60.0, size=3)
        triangles.append(centre + rng.normal(scale=18.0, size=(3, 3)))
    scene = _scene(triangles)
    checker = core.CollisionChecker(scene, EXPECTED_RADII)
    checker.build()

    collisions = 0
    for iteration in range(60):
        anchor = rng.uniform(-90.0, 90.0, size=3)
        endpoint = anchor + rng.normal(scale=30.0, size=3)
        radius = float(rng.uniform(1.0, 25.0))
        margin = float(rng.choice([0.0, 2.0, 8.0]))
        capsules = [_capsule(0, anchor, endpoint, radius)]
        # Printed verbatim when an assertion fires (requirement 4).
        context = (
            f"iteration={iteration} "
            f"capsule(link=0, a={anchor.round(6).tolist()}, "
            f"b={endpoint.round(6).tolist()}, radius_mm={radius:.6f}) "
            f"margin_mm={margin}"
        )

        fast = checker.query(_query(capsules, margin, core.CollisionMode.FAST))
        balanced = checker.query(_query(capsules, margin, core.CollisionMode.BALANCED))
        precise = checker.query(_query(capsules, margin, core.CollisionMode.PRECISE))

        # --- Requirement 4: fast => balanced => precise -------------------
        # Consequence: a FAST miss (FAST=false while PRECISE=true) is a hard
        # failure, reported together with the offending capsule.
        if precise.collided:
            assert balanced.collided, (
                "balanced missed a precise collision (BALANCED=false, "
                f"PRECISE=true): {context}"
            )
            assert fast.collided, (
                "FAST missed a collision (FAST=false, PRECISE=true): " + context
            )
        if fast.collided:
            assert balanced.collided, (
                "FAST reported a collision the exact tier denies "
                f"(FAST=true, BALANCED=false): {context}"
            )
        if balanced.collided:
            assert precise.collided, (
                "precise missed a balanced collision (BALANCED=true, "
                f"PRECISE=false): {context}"
            )
            collisions += 1

        # --- balanced and precise are both exact -> identical numbers -----
        assert balanced.min_distance_mm == pytest.approx(
            precise.min_distance_mm, abs=1e-12, rel=0.0
        ), f"balanced/precise distance mismatch: {context}"

        # --- collided <=> inside the safety margin, in every tier ---------
        for label, hit in (("fast", fast), ("balanced", balanced),
                           ("precise", precise)):
            if hit.collided:
                assert hit.min_distance_mm <= margin + 1e-9, (
                    f"{label} collided but reports min_distance_mm="
                    f"{hit.min_distance_mm} > margin={margin}: {context}"
                )
            else:
                assert hit.min_distance_mm > margin, (
                    f"{label} did not collide but reports min_distance_mm="
                    f"{hit.min_distance_mm} <= margin={margin}: {context}"
                )

        # --- kFast reports +inf when nothing is inside the margin ---------
        if not fast.collided:
            assert math.isinf(fast.min_distance_mm), (
                f"kFast must report +inf when free: {context}"
            )

    # The random sample must actually exercise collisions, otherwise the
    # invariant test would be vacuous.
    assert collisions > 0, "random sample produced no collision at all"


# ---------------------------------------------------------------------------
# 8. Capsule chain + CCD
# ---------------------------------------------------------------------------
def test_build_link_capsules_from_link_frames():
    chain = core.KinematicChain.from_simulation_config(ROBOT)
    scene = _scene(_open_wall(400.0, z=-500.0))
    checker = core.CollisionChecker.from_config(scene, ROBOT)

    q = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    frames = chain.link_frames(q)
    capsules = checker.build_link_capsules(frames)

    assert len(capsules) == chain.dof()
    for index, capsule in enumerate(capsules):
        assert capsule.link_index == index
        assert capsule.radius_mm == pytest.approx(EXPECTED_RADII[index])
        assert capsule.is_valid()
        assert capsule.a == pytest.approx(list(frames[index][:3, 3]))
        assert capsule.b == pytest.approx(list(frames[index + 1][:3, 3]))

    # With a sensor offset the tool capsule is appended using the last radius.
    with_tool = checker.build_link_capsules(frames, sensor_offset_mm=120.0)
    assert len(with_tool) == chain.dof() + 1
    assert with_tool[-1].link_index == 6
    assert with_tool[-1].radius_mm == pytest.approx(EXPECTED_RADII[-1])
    assert np.linalg.norm(
        np.array(with_tool[-1].b) - np.array(with_tool[-1].a)
    ) == pytest.approx(120.0)

    # A frame count that disagrees with the radius count is rejected.
    with pytest.raises(core.InspectRuntimeError) as exc_info:
        checker.build_link_capsules(frames[:5])
    assert _error_code(exc_info) == "CONFIG_INVALID"

    # The chain is usable for a real query.
    checker.build()
    hit = checker.query(checker.make_query(capsules))
    assert hit.collided is False


def test_query_swept_detects_tunnelling():
    """Requirement 5: the swept query must never miss a wall crossing.

    The link travels from one side of the workpiece to the other. Both end
    configurations are collision free (static queries say "no"), yet the swept
    path crosses the wall -- a miss here is a failure by definition, since
    continuous collision detection exists only for this case.
    """
    scene = _scene(_open_wall(120.0, z=0.0))
    checker = core.CollisionChecker(scene, EXPECTED_RADII)
    checker.build()
    margin = 0.0

    before = _query([_capsule(2, [0.0, 0.0, -30.0], [0.0, 0.0, -10.0], 2.0)],
                    margin, core.CollisionMode.BALANCED)
    after = _query([_capsule(2, [0.0, 0.0, 10.0], [0.0, 0.0, 30.0], 2.0)],
                   margin, core.CollisionMode.BALANCED)

    # Both end configurations are collision free ...
    before_hit = checker.query(before)
    after_hit = checker.query(after)
    assert before_hit.collided is False, (
        f"start pose must be free, got min_distance_mm={before_hit.min_distance_mm}"
    )
    assert after_hit.collided is False, (
        f"end pose must be free, got min_distance_mm={after_hit.min_distance_mm}"
    )
    # ... but the swept query must catch the wall crossing in between.
    swept = checker.query_swept(before, after)
    assert swept.collided is True, (
        "CCD missed the sweep through the workpiece: "
        f"before.min={before_hit.min_distance_mm}, "
        f"after.min={after_hit.min_distance_mm}, "
        f"swept.min={swept.min_distance_mm}"
    )
    assert swept.link_index == 2
    assert swept.min_distance_mm < 0.0

    # A lateral sweep that stays far from the wall reports no collision.
    sideways = _query([_capsule(2, [200.0, 0.0, -30.0], [200.0, 0.0, -10.0], 2.0)],
                      margin, core.CollisionMode.BALANCED)
    assert checker.query_swept(before, sideways).collided is False


def test_query_swept_of_static_configuration_matches_static_query():
    scene = _scene(_open_wall(120.0, z=0.0))
    checker = core.CollisionChecker(scene, EXPECTED_RADII)
    checker.build()

    static = _query([_capsule(1, [-20.0, 0.0, -30.0], [20.0, 0.0, -30.0], 3.0)],
                    1.0, core.CollisionMode.BALANCED)
    swept = checker.query_swept(static, static)
    direct = checker.query(static)
    assert swept.collided == direct.collided
    assert swept.min_distance_mm == pytest.approx(direct.min_distance_mm, abs=1e-9)


def test_query_requires_build_first():
    scene = _scene(_open_wall())
    checker = core.CollisionChecker(scene, EXPECTED_RADII)
    query = _query([_capsule(0, [0.0, 0.0, 20.0], [0.0, 0.0, 40.0], 5.0)], 0.0,
                   core.CollisionMode.BALANCED)
    with pytest.raises(core.InspectRuntimeError) as exc_info:
        checker.query(query)
    assert _error_code(exc_info) == "INTERNAL"


# ---------------------------------------------------------------------------
# Independent capsule-vs-triangle oracle (D2)
#
# The three precision tiers share one exact predicate, so `fast == balanced ==
# precise` cannot detect an error *inside* that predicate.  The only way to
# falsify it is to compare the decision against an implementation that shares no
# code with the kernel.  The routines below use plain floats and a different
# formulation (plane projection + explicit edge enumeration + closed-form
# segment-segment), so an agreement is evidence rather than a restatement.
# ---------------------------------------------------------------------------
def _vsub(u, v):
    return (u[0] - v[0], u[1] - v[1], u[2] - v[2])


def _vdot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def _vcross(u, v):
    return (u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0])


def _vnorm(u):
    return math.sqrt(_vdot(u, u))


def _oracle_point_segment(p, a, b) -> float:
    ab = _vsub(b, a)
    denominator = _vdot(ab, ab)
    if denominator <= 0.0:
        return _vnorm(_vsub(p, a))
    t = max(0.0, min(1.0, _vdot(_vsub(p, a), ab) / denominator))
    return _vnorm((p[0] - (a[0] + t * ab[0]),
                   p[1] - (a[1] + t * ab[1]),
                   p[2] - (a[2] + t * ab[2])))


def _oracle_point_triangle(p, a, b, c) -> float:
    ab, ac = _vsub(b, a), _vsub(c, a)
    normal = _vcross(ab, ac)
    normal_length = _vnorm(normal)
    if normal_length > 0.0:
        unit = (normal[0] / normal_length, normal[1] / normal_length,
                normal[2] / normal_length)
        height = _vdot(_vsub(p, a), unit)
        projected = (p[0] - height * unit[0], p[1] - height * unit[1],
                     p[2] - height * unit[2])
        v2 = _vsub(projected, a)
        d00, d01, d11 = _vdot(ab, ab), _vdot(ab, ac), _vdot(ac, ac)
        denominator = d00 * d11 - d01 * d01
        if denominator > 0.0:
            v = (d11 * _vdot(v2, ab) - d01 * _vdot(v2, ac)) / denominator
            w = (d00 * _vdot(v2, ac) - d01 * _vdot(v2, ab)) / denominator
            if v >= -1e-12 and w >= -1e-12 and v + w <= 1.0 + 1e-12:
                return abs(height)
    return min(_oracle_point_segment(p, a, b),
               _oracle_point_segment(p, b, c),
               _oracle_point_segment(p, c, a))


def _oracle_segment_segment(p0, p1, q0, q1) -> float:
    """Closed-form closest points between two segments (no grid search)."""
    d1, d2, r = _vsub(p1, p0), _vsub(q1, q0), _vsub(p0, q0)
    a, e, f = _vdot(d1, d1), _vdot(d2, d2), _vdot(d2, r)
    if a <= 1e-18 and e <= 1e-18:
        return _vnorm(_vsub(p0, q0))
    if a <= 1e-18:
        s, t = 0.0, min(1.0, max(0.0, f / e))
    else:
        c = _vdot(d1, r)
        if e <= 1e-18:
            t, s = 0.0, min(1.0, max(0.0, -c / a))
        else:
            b = _vdot(d1, d2)
            denominator = a * e - b * b
            s = 0.0 if denominator <= 1e-18 else min(
                1.0, max(0.0, (b * f - c * e) / denominator))
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, min(1.0, max(0.0, -c / a))
            elif t > 1.0:
                t, s = 1.0, min(1.0, max(0.0, (b - c) / a))
    closest_a = (p0[0] + s * d1[0], p0[1] + s * d1[1], p0[2] + s * d1[2])
    closest_b = (q0[0] + t * d2[0], q0[1] + t * d2[1], q0[2] + t * d2[2])
    return _vnorm(_vsub(closest_a, closest_b))


def _oracle_segment_hits_triangle(p0, p1, a, b, c) -> bool:
    normal = _vcross(_vsub(b, a), _vsub(c, a))
    length = _vnorm(normal)
    if length <= 0.0:
        return False
    unit = (normal[0] / length, normal[1] / length, normal[2] / length)
    d0, d1 = _vdot(_vsub(p0, a), unit), _vdot(_vsub(p1, a), unit)
    if abs(d0 - d1) < 1e-12:
        return False
    t = d0 / (d0 - d1)
    if t < -1e-9 or t > 1.0 + 1e-9:
        return False
    hit = (p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]),
           p0[2] + t * (p1[2] - p0[2]))
    for u, v in ((a, b), (b, c), (c, a)):
        if _vdot(_vcross(_vsub(v, u), _vsub(hit, u)), unit) < -1e-9:
            return False
    return True


def _oracle_capsule_triangle(a, b, radius: float, triangle) -> float:
    """Signed clearance of a capsule surface to one triangle (negative inside)."""
    p, q, r = triangle
    if _oracle_segment_hits_triangle(a, b, p, q, r):
        return -float(radius)
    best = min(_oracle_point_triangle(a, p, q, r),
               _oracle_point_triangle(b, p, q, r),
               _oracle_segment_segment(a, b, p, q),
               _oracle_segment_segment(a, b, q, r),
               _oracle_segment_segment(a, b, r, p))
    return best - float(radius)


def _box_triangles(centre, half):
    cx, cy, cz = centre
    corners = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                corners.append((cx + sx * half, cy + sy * half, cz + sz * half))
    indices = ((0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),
               (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
               (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3))
    return [tuple(corners[i] for i in triangle) for triangle in indices]


def test_collided_decision_matches_independent_capsule_triangle_oracle():
    """2200 random capsules: engine `collided` must equal `distance <= radius+margin`."""
    triangles = (_box_triangles((35.0, -20.0, 25.0), 45.0)
                 + _box_triangles((-30.0, 40.0, -35.0), 30.0))
    scene = _scene(triangles)
    checker = core.CollisionChecker(scene, EXPECTED_RADII)
    checker.build()

    rng = np.random.default_rng(20261128)
    misses, false_positives, gaps = [], [], []
    collisions = 0
    cases = 2200
    anchors = [vertex for triangle in triangles for vertex in triangle]
    for index in range(cases):
        if index % 3 == 0:
            start = tuple(float(value) for value in rng.uniform(-130.0, 130.0, size=3))
        else:
            # Anchor most capsules on a triangle vertex and jitter, so that the
            # sample is dominated by grazing / penetrating configurations instead
            # of trivially separated ones.
            anchor = anchors[int(rng.integers(0, len(anchors)))]
            start = tuple(anchor[i] + float(rng.uniform(-30.0, 30.0)) for i in range(3))
        end = tuple(start[i] + float(rng.uniform(-80.0, 80.0)) for i in range(3))
        radius = float(rng.uniform(0.5, 25.0))
        margin = float(rng.choice([0.0, 2.5, 5.0]))

        expected = min(_oracle_capsule_triangle(start, end, radius, triangle)
                       for triangle in triangles)
        hit = checker.query(_query([_capsule(0, start, end, radius)], margin,
                                   core.CollisionMode.BALANCED))
        engine = bool(hit.collided)
        oracle = expected <= margin
        collisions += int(oracle)
        if oracle and not engine:
            misses.append((start, end, radius, margin, expected))
        if engine and not oracle:
            false_positives.append((start, end, radius, margin, expected,
                                    float(hit.min_distance_mm)))
        if abs(expected - margin) > 0.5:
            gaps.append(abs(float(hit.min_distance_mm) - expected))

    assert collisions > cases // 3, (
        f"only {collisions}/{cases} cases actually collided; the cross-check "
        "would be dominated by trivially separated capsules")
    assert not misses, (
        f"{len(misses)} missed collisions out of {cases} "
        f"(oracle collision, engine free): {misses[:3]}")
    assert not false_positives, (
        f"{len(false_positives)} false positives out of {cases} "
        f"(engine collided, oracle free): {false_positives[:3]}")
    assert max(gaps) < 1e-6, (
        f"reported distance disagrees with the oracle by up to {max(gaps):.3e} mm "
        f"over {len(gaps)} non-boundary cases")

    # The closed-form segment-segment used above is itself pinned against the
    # independent grid search on a handful of skew cases.
    grid_rng = np.random.default_rng(4242)
    for _ in range(40):
        p0, p1, q0, q1 = (grid_rng.uniform(-50.0, 50.0, size=3) for _ in range(4))
        closed = _oracle_segment_segment(tuple(p0), tuple(p1), tuple(q0), tuple(q1))
        grid = _reference_segment_segment_distance(p0, p1, q0, q1, steps=400)
        assert closed <= grid + 1e-9, (closed, grid)
        assert grid - closed <= 1.0, (closed, grid)
