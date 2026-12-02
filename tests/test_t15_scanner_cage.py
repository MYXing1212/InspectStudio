"""T15 GUI fix #2: tool-mounted ball cage and marker beads.

The scanner used to be only a mount/body/lens plus an FOV wireframe -- the
tracked ball cage was a world-space point cloud at the cage-local origin, so
an operator could not see the target move with the arm. These tests assert
the visible cage is real geometry attached to the tool frame.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import robot_kinematics, scene_props, studio_gui, studio_state, urdf_visual  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "configs" / "demo_arm.urdf"


def _frame(origin=(300.0, -200.0, 900.0)):
    frame = np.eye(4)
    frame[:3, 3] = origin
    return frame


def _beads(props):
    return [item for item in props if item[0].startswith("scanner_cage_marker_")]


def test_scanner_prop_contains_a_solid_cage_and_target_balls():
    """The cage is a carbon-fibre lattice with material, not a wire sphere.

    HyperScan's cage is 「新型碳纤维一体化球笼」: ribs with real cross-section
    meeting in node pads, target balls seated on those nodes. The earlier
    latitude/longitude ``LineSet`` read as a completely hollow wire ball, which
    is the fidelity gap this guards against.
    """
    o3d = pytest.importorskip("open3d")
    props = scene_props.build_scanner_prop(o3d, _frame(), focus=[320, -130, 60])
    names = [item[0] for item in props]
    assert "scanner_cage_frame" in names
    assert "scanner_cage_spokes" in names
    assert len(_beads(props)) == scene_props.DEFAULT_CAGE_MARKER_COUNT

    cage = next(item[1] for item in props if item[0] == "scanner_cage_frame")
    assert isinstance(cage, o3d.geometry.TriangleMesh), "the cage must be solid geometry"
    assert len(cage.vertices) > 3000 and len(cage.triangles) > 6000
    assert np.asarray(cage.vertices).shape[1] == 3

    shader_by_name = {item[0]: item[3] for item in props}
    # Lit, not a line overlay: the whole point is that it has surfaces.
    assert shader_by_name["scanner_cage_frame"] == "defaultLit"
    for name, _geometry, _colour, shader in _beads(props):
        assert shader == "defaultUnlit", name

    colour_by_name = {item[0]: item[2] for item in props}
    assert colour_by_name["scanner_cage_frame"] == scene_props.COLOR_CAGE_FRAME
    assert all(
        colour_by_name[name] == scene_props.COLOR_CAGE_MARKER
        for name, *_ in _beads(props)
    )

    bead = _beads(props)[0][1]
    extent = np.asarray(bead.get_max_bound()) - np.asarray(bead.get_min_bound())
    assert np.allclose(extent, 2.0 * scene_props.DEFAULT_CAGE_MARKER_RADIUS_MM, atol=0.5)


def test_cage_and_markers_transform_with_the_tool_frame():
    o3d = pytest.importorskip("open3d")
    first = _frame()
    props_a = scene_props.build_scanner_prop(o3d, first, focus=[320, -130, 60])
    centre_a = np.asarray(_beads(props_a)[0][1].get_center())
    cage_a = next(item[1] for item in props_a if item[0] == "scanner_cage_frame")
    bounds_a = np.asarray(cage_a.vertices)

    second = _frame((10.0, 20.0, 30.0))
    props_b = scene_props.build_scanner_prop(o3d, second, focus=[320, -130, 60])
    centre_b = np.asarray(_beads(props_b)[0][1].get_center())
    cage_b = next(item[1] for item in props_b if item[0] == "scanner_cage_frame")
    bounds_b = np.asarray(cage_b.vertices)

    assert centre_b == pytest.approx(centre_a + np.array([-290.0, 220.0, -870.0]), abs=1e-3)
    assert bounds_b == pytest.approx(bounds_a + np.array([-290.0, 220.0, -870.0]), abs=1e-3)

    # A rotated flange must rotate the cage too, not just translate it.
    rotated = np.eye(4)
    rotated[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    rotated[:3, 3] = first[:3, 3]
    props_r = scene_props.build_scanner_prop(o3d, rotated, focus=[320, -130, 60])
    centre_r = np.asarray(_beads(props_r)[0][1].get_center())
    assert centre_r != pytest.approx(centre_a)
    # The balls now sit on lattice nodes, so the invariant is not "one bead on
    # the +Y pole" but "every local offset is carried by the frame's rotation".
    assert centre_r - rotated[:3, 3] == pytest.approx(
        rotated[:3, :3] @ (centre_a - first[:3, 3]), abs=1e-6
    )


def test_config_overrides_and_null_defaults():
    o3d = pytest.importorskip("open3d")
    props = scene_props.build_scanner_prop(
        o3d,
        _frame(),
        focus=[320, -130, 60],
        cage_radius_mm=45.0,
        marker_count=16,
        marker_radius_mm=3.0,
    )
    assert len(_beads(props)) == 16
    cage = next(item[1] for item in props if item[0] == "scanner_cage_frame")
    points = np.asarray(cage.vertices)
    # The lattice is a solid, so it overshoots the node sphere by half a rib
    # (~1 mm at this radius). What matters is that ``radius`` drives the size
    # and that the cage stays concentric with the scanner body.
    span = np.ptp(points, axis=0)
    # +1.07 mm per side: half a rib plus the node pad rim.
    assert np.allclose(span, 2.0 * 45.0, atol=3.0), span
    centre = 0.5 * (points.min(axis=0) + points.max(axis=0))
    assert np.allclose(centre, [300.0, -200.0, 1000.0], atol=1e-6)
    bead = _beads(props)[0][1]
    extent = np.asarray(bead.get_max_bound()) - np.asarray(bead.get_min_bound())
    assert np.allclose(extent, 6.0, atol=0.5)

    # The planner's uncalibrated (null / TODO) config must not shrink the visual cage.
    assert scene_props.cage_kwargs_from_dataset({"ball_cage": {
        "marker_count": None, "radius_mm": None,
        "marker_diameter_mm": None, "layout_params": {"radius_mm": None},
    }}) == {}
    assert scene_props.cage_kwargs_from_dataset({"ball_cage": {
        "marker_count": 8, "radius_mm": 60.0, "marker_diameter_mm": 8.0,
    }}) == {
        "cage_radius_mm": 60.0, "marker_count": 8, "marker_radius_mm": 4.0,
    }


def test_populate_scene_draws_cage_when_joint_moves():
    o3d = pytest.importorskip("open3d")
    rendering = pytest.importorskip("open3d.visualization.rendering")
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.o3d = o3d
    ws.rendering = rendering
    ws.dpg = types.SimpleNamespace(set_value=lambda *_a, **_k: None)
    ws.payload = {
        "scene_dataset": {"workpiece": {
            "vertices": [[0, 0, 0], [10, 0, 0], [0, 10, 0]],
            "triangles": [[0, 1, 2]],
        }},
        "coverage_payload": {},
        "trajectory_payload": {},
    }
    kin = robot_kinematics.RobotKinematics(urdf_visual.parse_urdf_visual(str(DEMO)))
    ws._robot_kin = kin
    ws._urdf = None
    ws._imported_mesh = None
    ws._imported_bounds = None
    ws._scene_signature_cache = None

    class _Scene:
        def __init__(self):
            self.items = {}

        def clear_geometry(self):
            self.items.clear()

        def add_geometry(self, name, geometry, material):
            self.items[name] = (geometry, material)

        def set_background(self, *_a):
            pass

        def set_lighting(self, *_a):
            pass

        def show_ground_plane(self, *_a):
            pass

    ws.scene = _Scene()
    ws.state = studio_state.StudioState()
    ws.state.joint_limits = [[j.lower_rad, j.upper_rad] for j in kin.joints]
    ws.state.joint_angles = [0.0] * kin.dof

    ws._populate_scene()
    assert "scanner_cage_frame" in ws.scene.items
    assert any(name.startswith("scanner_cage_marker_") for name in ws.scene.items)

    # A joint change rebuilds the scene (signature includes joint_angles) and
    # the marker beads land at the new tool pose.
    ws.state.joint_angles = [0.3, -0.2, 0.4, 0.0, 0.1, 0.0]
    ws._populate_scene()
    marker = ws.scene.items["scanner_cage_marker_0"][0]
    tool = np.asarray(ws._current_frames()[-1], dtype=float)
    cage_centre = tool[:3, :3] @ np.array([0.0, 0.0, 100.0]) + tool[:3, 3]
    offset = np.asarray(marker.get_center()) - cage_centre
    assert np.linalg.norm(offset) == pytest.approx(
        scene_props.DEFAULT_CAGE_RADIUS_MM, abs=1e-6
    )
    # And it must sit on one of the cluster seats, not float on the ideal
    # sphere between ribs: a ball in the middle of a cage window is the
    # failure mode here.
    seats = scene_props.cluster_marker_nodes(scene_props.DEFAULT_CAGE_RADIUS_MM)
    local = tool[:3, :3].T @ offset
    assert float(np.min(np.linalg.norm(seats - local, axis=1))) < 1e-6


def test_visual_defaults_stay_large_enough_to_be_seen():
    """Guards the "markers invisible" fix: defaults must stay legible.

    A 4 mm bead projected to ~3 px at the default 1650 mm camera distance and
    read as "no markers at all". These bounds keep the default cage and beads
    large enough to be visible, and keep the beads unlit so their amber colour
    is not washed out by the scene key light.
    """
    assert scene_props.DEFAULT_CAGE_MARKER_RADIUS_MM >= 7.0
    assert scene_props.DEFAULT_CAGE_RADIUS_MM >= 95.0

    o3d = pytest.importorskip("open3d")
    props = scene_props.build_scanner_prop(o3d, _frame(), focus=[320, -130, 60])
    bead = _beads(props)[0]
    assert bead[3] == "defaultUnlit"
    extent = np.asarray(bead[1].get_max_bound()) - np.asarray(bead[1].get_min_bound())
    assert float(extent.max()) >= 2.0 * scene_props.DEFAULT_CAGE_MARKER_RADIUS_MM - 0.5
    cage = next(item[1] for item in props if item[0] == "scanner_cage_frame")
    span = np.asarray(cage.vertices).max(axis=0) - np.asarray(cage.vertices).min(axis=0)
    assert float(span.max()) >= 2.0 * scene_props.DEFAULT_CAGE_RADIUS_MM - 1.0
    # Config overrides remain higher priority than the visual defaults.
    overridden = scene_props.build_scanner_prop(
        o3d, _frame(), focus=[320, -130, 60], marker_radius_mm=4.0, cage_radius_mm=60.0
    )
    assert _beads(overridden)[0][3] == "defaultUnlit"
    span_override = np.asarray(
        next(item[1] for item in overridden if item[0] == "scanner_cage_frame").vertices
    )
    assert np.ptp(span_override, axis=0).max() == pytest.approx(120.0, abs=3.0)


def _tilted_frame(origin=(300.0, -470.0, 500.0)):
    """Tool frame whose rotation is deliberately not its own inverse."""
    frame = robot_kinematics.rotation_axis_angle([1.0, 1.0, 0.0], 1.0471975511965976)
    frame[:3, 3] = origin
    return frame


def _centre(geometry):
    return 0.5 * (
        np.asarray(geometry.get_min_bound(), dtype=float)
        + np.asarray(geometry.get_max_bound(), dtype=float)
    )


def test_the_scanner_is_mounted_along_the_tool_axis_not_beside_it():
    """The body must sit on the flange, concentric with its own ball cage.

    Regression guard: ``_place`` used to take a rotation argument that every
    caller filled with ``frame[:3, :3]`` *as well as* passing the frame, so the
    transform applied ``R @ [R | local]``.  Offsets moved correctly but the
    primitive's own vertices were rotated twice -- with the demo tool frame that
    put the scanner body 100 mm off in world +X while the cage (transformed
    correctly) stayed on the tool axis, which read as a grey box floating beside
    the robot arm.
    """
    o3d = pytest.importorskip("open3d")
    frame = _tilted_frame()
    props = {item[0]: item[1] for item in scene_props.build_scanner_prop(o3d, frame, focus=None)}
    rotation = frame[:3, :3]
    on_axis = lambda local: rotation @ np.asarray(local, dtype=float) + frame[:3, 3]  # noqa: E731

    body_centre = _centre(props["scanner_body"])
    assert body_centre == pytest.approx(on_axis([0.0, 0.0, 100.0]), abs=1e-6)
    # The old double rotation would have landed 100 mm away: prove the test bites.
    doubled = rotation @ (rotation @ np.array([0.0, 0.0, 100.0])) + frame[:3, 3]
    assert np.linalg.norm(doubled - body_centre) > 50.0

    # The neck bridges flange -> body, so the assembly is one solid, not a gap.
    assert _centre(props["scanner_mount"]) == pytest.approx(on_axis([0.0, 0.0, 36.0]), abs=1e-6)

    # Body inside its cage, both on the tool axis.
    assert _centre(props["scanner_cage_frame"]) == pytest.approx(body_centre, abs=1e-6)


def test_the_cage_is_a_truncated_icosahedron_lattice():
    """60 nodes, 90 ribs, degree 3 everywhere -- the buckyball topology.

    This is what makes the part read as a carbon-fibre cage: 12 pentagons and
    20 hexagons give the open windows, and every node is a real three-way
    junction instead of a point on a smooth wire. Checking the topology also
    pins the lattice down: a future "just subdivide it" change would silently
    double the window count and lose the product look.
    """
    nodes, ribs = scene_props.ball_cage_lattice(95.0)
    assert nodes.shape == (60, 3)
    assert len(ribs) == 90
    assert len({tuple(int(value) for value in rib) for rib in ribs}) == 90, "no duplicate ribs"
    assert np.allclose(np.linalg.norm(nodes, axis=1), 95.0, atol=1e-9)
    assert np.allclose(nodes.mean(axis=0), 0.0, atol=1e-9), "cage must be centred"
    degree = np.bincount(ribs.ravel(), minlength=len(nodes))
    assert set(degree.tolist()) == {3}
    # Euler: V - E + F = 2 with F = 12 pentagons + 20 hexagons.
    assert len(nodes) - len(ribs) + 32 == 2
    # No rib may be long enough to be a miss: the buckyball's shortest and
    # longest edge differ, but every one of them has to be a real member.
    lengths = np.linalg.norm(nodes[ribs[:, 0]] - nodes[ribs[:, 1]], axis=1)
    assert lengths.min() > 20.0 and lengths.max() < 95.0


def test_marker_count_is_capped_by_the_cluster_seats():
    """Every target ball needs a seat, so the pod layout is the ceiling.

    The cap is asserted rather than silent: a config asking for 500 balls gets
    the full pod sequence and the caller can see why, instead of extra balls
    floating in the middle of a window.
    """
    o3d = pytest.importorskip("open3d")
    props = scene_props.build_scanner_prop(o3d, _frame(), focus=None, marker_count=500)
    seats = scene_props.cluster_marker_nodes(scene_props.DEFAULT_CAGE_RADIUS_MM)
    assert len(_beads(props)) == len(seats) == scene_props.DEFAULT_CAGE_MARKER_COUNT


def test_the_cage_is_bolted_to_the_scanner_head():
    """The arms must reach the head; a cage merely concentric with it floats.

    Spokes start on the scanner body surface and end inside a node pad, so the
    assembly is one part. Without them the cage reads as a ball hovering around
    the head -- indistinguishable from a modelling mistake.
    """
    o3d = pytest.importorskip("open3d")
    props = {item[0]: item[1] for item in scene_props.build_scanner_prop(o3d, np.eye(4), focus=None)}
    cage_centre = np.array([0.0, 0.0, 100.0])
    spokes = np.asarray(props["scanner_cage_spokes"].vertices, dtype=float) - cage_centre
    assert len(spokes) > 100, "the spokes must be real geometry"
    reach = np.linalg.norm(spokes, axis=1)
    # Body half extents are 54/36/26, so anything under ~40 is inside the head.
    assert reach.min() < 40.0, "spokes never touch the scanner head"
    assert reach.max() > 80.0, "spokes never reach the cage nodes"

    # And they must actually interpenetrate both parts, not butt against them.
    cage = np.asarray(props["scanner_cage_frame"].vertices, dtype=float) - cage_centre
    cage_reach = np.linalg.norm(cage, axis=1)
    assert reach.max() > cage_reach.min(), "spoke tips stop short of the lattice"
