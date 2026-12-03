"""T15: the tool-mounted open frame cage and its target discs.

The reference HyperScan fixture is 「框架结构中间镂空」: carbon tubes along the
90 edges of a truncated icosahedron, a small convex pod bulging out of every
one of the 60 nodes, and one flat target disc on each outer facet of every pod
-- 240 targets whose normals cover the whole sphere.  The instrument sits at
the geometric centre and its objective reaches out through the frame.

Three properties are easy to lose and all matter: the frame has to be *open*
(a closed shell is not this product), the pods have to be real convex solids
(the targets must not float in space), and every target has to be a thin disc
on its own facet (a sphere reads as a bearing ball).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import scene_props  # noqa: E402


def _frame(origin=(300.0, -200.0, 900.0)):
    frame = np.eye(4)
    frame[:3, 3] = origin
    return frame


def _props(**kwargs):
    o3d = pytest.importorskip("open3d")
    entries = scene_props.build_scanner_prop(o3d, kwargs.pop("frame", np.eye(4)),
                                             **kwargs)
    return o3d, entries, {item[0]: item[1] for item in entries}


def _tangent(normal):
    """Any unit vector perpendicular to ``normal`` (stable across platforms)."""
    helper = np.array([0.0, 0.0, 1.0])
    if abs(float(normal @ helper)) > 0.9:
        helper = np.array([1.0, 0.0, 0.0])
    tangent = np.cross(normal, helper)
    return tangent / float(np.linalg.norm(tangent))


# ---------------------------------------------------------------------------
def test_the_frame_is_an_open_skeleton():
    """Tubes along the 90 edges, pods on the 60 nodes, panels nowhere.

    The product's defining feature is that the cage is 「中间镂空」: looking at
    it head-on you see through to the far side.  A closed shell -- the previous
    attempt -- fails this even when its silhouette is a perfect ball.
    """
    o3d, entries, props = _props()
    for required in (
        "scanner_cage_frame",
        "scanner_cage_pods",
        "scanner_cage_markers",
        "scanner_cage_marker_sockets",
        "scanner_cage_spokes",
    ):
        assert required in props, required
    for item in entries:
        assert not item[0].startswith("scanner_cage_panel"), item[0]

    frame = props["scanner_cage_frame"]
    assert isinstance(frame, o3d.geometry.TriangleMesh)
    assert len(frame.triangles) > 100 * 20, "90 real tubes, not a line set"

    shader = {item[0]: item[3] for item in entries}
    for name in ("scanner_cage_frame", "scanner_cage_pods", "scanner_cage_markers"):
        assert shader[name] == "defaultLit", name


def test_the_shell_graph_is_a_truncated_icosahedron():
    """60 nodes on the sphere, 90 edges, three spokes per node."""
    radius = scene_props.DEFAULT_CAGE_RADIUS_MM
    nodes, faces = scene_props._cage_shell(radius)
    assert nodes.shape == (60, 3)
    assert np.allclose(np.linalg.norm(nodes, axis=1), radius, atol=1e-6)
    assert len(faces) == 32
    assert sum(len(face) for face in faces) == 180

    frame_nodes, edges, adjacency = scene_props._shell_frame(radius)
    assert len(edges) == 90
    assert len(frame_nodes) == 60
    assert all(len(spokes) == 3 for spokes in adjacency), "three edges per node"
    # Spokes are unit vectors pointing away from the node along each edge.
    for index, spokes in enumerate(adjacency):
        for neighbour, unit in spokes:
            chord = nodes[neighbour] - nodes[index]
            assert np.allclose(unit, chord / np.linalg.norm(chord), atol=1e-9)


def test_every_node_carries_a_convex_pod_with_four_discs():
    """「每个顶点处再鼓起一个多面体的凸包，每个面上有个圆形标志点」.

    Each pod is a triangular frustum: a cap facet facing outward along the
    radial direction and three side facets facing three different ways -- four
    seats per node, 60 nodes, no seat shared or duplicated.
    """
    radius = 95.0
    pods = scene_props._vertex_pods(radius)
    assert len(pods) == 60

    seats = scene_props._marker_layout(radius)
    assert len(seats) == scene_props.DEFAULT_CAGE_MARKER_COUNT == 240
    assert [seat["face"] for seat in seats[:4]] == [
        "pod0cap", "pod0side0", "pod0side1", "pod0side2",
    ]
    assert all(seat["face"].startswith("pod") for seat in seats)

    normals = np.asarray([seat["normal"] for seat in seats], dtype=float)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-9)
    # 240 genuinely different directions: the pods face every way at once.
    assert len({tuple(np.round(row, 4)) for row in normals}) == 240
    assert float(normals[:, 2].max()) > 0.9
    assert float(normals[:, 2].min()) < -0.9

    bead = scene_props.marker_radius_for(radius)
    for start in range(0, len(seats), 4):
        block = np.asarray(
            [seat["position"] for seat in seats[start:start + 4]], dtype=float
        )
        # Four non-coplanar seats: the pod's targets span 3D, so part of the
        # pod is visible from every roll angle.
        assert np.linalg.matrix_rank(block - block.mean(axis=0), tol=1e-8) == 3
        gaps = [
            float(np.linalg.norm(block[first] - block[second]))
            for first in range(4) for second in range(first + 1, 4)
        ]
        assert min(gaps) > 2.0 * bead


def test_the_pods_are_solid_convex_hulls_not_floating_discs():
    """The pod mesh must physically carry its own four marker seats."""
    pytest.importorskip("scipy")
    from scipy.spatial import ConvexHull  # noqa: PLC0415

    radius = 95.0
    pods = scene_props._vertex_pods(radius)
    seats = scene_props._marker_layout(radius)
    rise = scene_props._POD_RISE_RATIO * radius

    for index, pod in enumerate(pods):
        base = np.asarray(pod["base"], dtype=float)
        direction = np.asarray(pod["direction"], dtype=float)
        corners = np.vstack([base, base + rise * direction])
        hull = ConvexHull(corners)
        # A triangular frustum: 6 vertices, 8 triangular facets (5 real
        # faces; the base triangle is split by ConvexHull into coplanar
        # triangles plus the 3 side quads as 2 triangles each is possible).
        assert len(hull.vertices) == 6
        # A seat must be *bonded on* one facet: within a hair of some hull
        # plane (inward or outward), and never deep inside the solid.
        for seat in seats[4 * index: 4 * index + 4]:
            point = np.asarray(seat["position"], dtype=float)
            offsets = hull.equations[:, :3] @ point + hull.equations[:, 3]
            assert float(np.abs(offsets).min()) < 0.35 * rise, "seat off-facet"
            assert float(offsets.max()) > -0.05 * rise, "seat buried inside"


def test_target_discs_are_flat_printed_circles_not_balls():
    """Thin along the facet normal, a full circle across it."""
    o3d = pytest.importorskip("open3d")
    radius = scene_props.DEFAULT_CAGE_RADIUS_MM
    bead = scene_props.marker_radius_for(radius)
    thickness = scene_props.DEFAULT_CAGE_MARKER_THICKNESS_MM
    seat = scene_props._marker_layout(radius)[0]
    mesh = scene_props._cage_markers(o3d, radius, [seat], bead, thickness)
    vertices = np.asarray(mesh.vertices, dtype=float)
    normal = np.asarray(seat["normal"], dtype=float)
    assert float(np.ptp(vertices @ normal)) == pytest.approx(thickness, abs=0.05)
    across = _tangent(normal)
    assert float(np.ptp(vertices @ across)) >= 1.8 * bead


def test_the_instrument_is_enclosed_and_the_lens_reaches_out():
    """「扫描仪被完全内置并固定在球笼的几何中心，镜头从开口处伸出」."""
    _, _, props = _props()
    radius = scene_props.DEFAULT_CAGE_RADIUS_MM
    centre = np.asarray(scene_props._CAGE_CENTRE_LOCAL, dtype=float)

    pods = np.asarray(props["scanner_cage_pods"].vertices, dtype=float) - centre
    assert float(np.linalg.norm(pods, axis=1).max()) > 1.02 * radius

    body = np.asarray(props["scanner_body"].vertices, dtype=float) - centre
    assert float(np.linalg.norm(body, axis=1).max()) < 0.95 * radius

    # The objective passes through the open pentagon window: it must clear the
    # frame but not stick out like a chimney.
    lens = np.asarray(props["scanner_lens_main"].vertices, dtype=float) - centre
    assert float(lens[:, 2].max()) > radius, "the lens never clears the frame"
    assert float(lens[:, 2].max()) < 1.10 * radius
    assert np.allclose(lens[:, :2].mean(axis=0), 0.0, atol=1.0)


def test_cage_and_markers_transform_with_the_tool_frame():
    _, _, props_a = _props(frame=_frame())
    markers_a = np.asarray(props_a["scanner_cage_markers"].vertices, dtype=float)
    cage_a = np.asarray(props_a["scanner_cage_frame"].vertices, dtype=float)

    shift = np.array([10.0, 20.0, 30.0]) - _frame()[:3, 3]
    _, _, props_b = _props(frame=_frame((10.0, 20.0, 30.0)))
    markers_b = np.asarray(props_b["scanner_cage_markers"].vertices, dtype=float)
    cage_b = np.asarray(props_b["scanner_cage_frame"].vertices, dtype=float)
    assert markers_b == pytest.approx(markers_a + shift, abs=1e-3)
    assert cage_b == pytest.approx(cage_a + shift, abs=1e-3)

    # A rotated flange must rotate the cage too, not just translate it.
    first = _frame()
    rotated = np.eye(4)
    rotated[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    rotated[:3, 3] = first[:3, 3]
    _, _, props_r = _props(frame=rotated)
    markers_r = np.asarray(props_r["scanner_cage_markers"].vertices, dtype=float)
    local = (markers_a - first[:3, 3]) @ first[:3, :3]
    assert markers_r == pytest.approx(
        local @ rotated[:3, :3].T + rotated[:3, 3], abs=1e-6
    )


def test_config_overrides_and_null_defaults():
    o3d = pytest.importorskip("open3d")
    _, _, props = _props(
        frame=_frame(), focus=[320, -130, 60], cage_radius_mm=45.0,
        marker_count=16, marker_radius_mm=2.5,
    )
    discs = props["scanner_cage_markers"]
    # 16 discs of ~200 triangles each on the merged mesh.
    assert 16 * 150 < len(discs.triangles) < 16 * 260

    cage = props["scanner_cage_pods"]
    points = np.asarray(cage.vertices, dtype=float)
    span = np.ptp(points, axis=0)
    # An open ball: X and Y agree, and Z carries the lens plus the mount.
    assert span[0] == pytest.approx(2.18 * 45.0, rel=0.04), span
    assert span[1] == pytest.approx(span[0], rel=0.03), span
    assert 1.9 * 45.0 < span[2] < 2.3 * 45.0, span
    centre = 0.5 * (points.min(axis=0) + points.max(axis=0))
    assert abs(centre[0] - 300.0) < 1.0 and abs(centre[1] + 200.0) < 1.0

    # Every disc is drawn at the requested radius.
    seats = scene_props._marker_layout(45.0)[:1]
    single = scene_props._cage_markers(o3d, 45.0, seats, 2.5, 1.6)
    extent = np.asarray(single.get_max_bound()) - np.asarray(single.get_min_bound())
    assert float(extent.max()) >= 1.7 * 2.5

    # The planner's uncalibrated (null / TODO) config must not shrink the frame.
    assert scene_props.cage_kwargs_from_dataset({"ball_cage": {
        "marker_count": None, "radius_mm": None,
        "marker_diameter_mm": None, "layout_params": {"radius_mm": None},
    }}) == {}
    assert scene_props.cage_kwargs_from_dataset({"ball_cage": {
        "marker_count": 8, "radius_mm": 60.0, "marker_diameter_mm": 8.0,
    }}) == {
        "cage_radius_mm": 60.0, "marker_count": 8, "marker_radius_mm": 4.0,
    }


def test_visual_defaults_stay_large_enough_to_be_seen():
    """Guards the "markers invisible" fix: defaults must stay legible."""
    assert scene_props.DEFAULT_CAGE_MARKER_RADIUS_MM >= 4.5
    assert scene_props.DEFAULT_CAGE_RADIUS_MM >= 95.0

    o3d = pytest.importorskip("open3d")
    radius = scene_props.DEFAULT_CAGE_RADIUS_MM
    bead = scene_props.marker_radius_for(radius)
    seat = scene_props._marker_layout(radius)[0]
    disc = scene_props._cage_markers(
        o3d, radius, [seat], bead, scene_props.DEFAULT_CAGE_MARKER_THICKNESS_MM
    )
    extent = np.asarray(disc.get_max_bound()) - np.asarray(disc.get_min_bound())
    assert float(extent.max()) >= 1.8 * bead

    _, _, props = _props(frame=_frame(), focus=[320, -130, 60])
    cage = props["scanner_cage_frame"]
    span = np.ptp(np.asarray(cage.vertices, dtype=float), axis=0)
    assert float(span.max()) >= 2.0 * radius - 1.0

    overridden = scene_props.build_scanner_prop(
        o3d, _frame(), focus=[320, -130, 60], marker_radius_mm=4.0, cage_radius_mm=60.0
    )
    span_override = np.ptp(
        np.asarray(
            next(item[1] for item in overridden if item[0] == "scanner_cage_pods").vertices
        ),
        axis=0,
    )
    assert span_override[0] == pytest.approx(2.18 * 60.0, rel=0.04)
    assert span_override[1] == pytest.approx(span_override[0], rel=0.03)


def test_marker_count_is_capped_by_the_seat_list():
    """Every disc needs a seat, so the layout is the ceiling."""
    _, _, capped = _props(focus=None, marker_count=500)
    seats = scene_props.cluster_marker_nodes(scene_props.DEFAULT_CAGE_RADIUS_MM)
    assert len(seats) == scene_props.DEFAULT_CAGE_MARKER_COUNT
    discs = capped["scanner_cage_markers"]
    assert len(discs.triangles) > len(seats) * 40


def test_the_shell_stands_on_three_feet_and_the_set_is_balanced():
    """Three adjustable feet under the ball; the target set is centred."""
    _, _, props = _props()
    radius = scene_props.DEFAULT_CAGE_RADIUS_MM
    centre = np.asarray(scene_props._CAGE_CENTRE_LOCAL, dtype=float)

    feet = np.asarray(props["scanner_cage_spokes"].vertices, dtype=float) - centre
    assert float(feet[:, 2].min()) < -0.90 * radius
    assert float(np.linalg.norm(feet, axis=1).max()) > 1.0 * radius

    # The pod layout is balanced about the ball's centre: a cage that hung off
    # to one side would bias the pose solve.
    seats = scene_props.cluster_marker_nodes(radius)
    assert float(np.linalg.norm(seats.mean(axis=0))) < 0.05 * radius


def test_marker_radius_scales_with_the_cage():
    """A 45 mm frame drawn with 6 mm discs would have overlapping targets."""
    small = scene_props.marker_radius_for(45.0)
    large = scene_props.marker_radius_for(125.0)
    assert small < large
    assert small == pytest.approx(
        scene_props.DEFAULT_CAGE_MARKER_RADIUS_MM * 45.0 / 125.0
    )
    assert large == pytest.approx(scene_props.DEFAULT_CAGE_MARKER_RADIUS_MM)
