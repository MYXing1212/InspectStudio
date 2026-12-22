# SPDX-License-Identifier: Apache-2.0
"""Tracker marker extraction: exact occlusion, facet normals, ring placement.

Regression for the enlarged Tracker pair showing extracted-marker rings on
targets the camera cannot see (behind the wrist, behind the cage truss, on
facets turned away).  Truth was established with a colour-swap render: the cage
discs repainted magenta, magenta blobs compared with the detections.  Before
the fix 19 of 39 left-eye detections had no visible disc behind them.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytest.importorskip("open3d")

from sim import camera_sim, pose_probe, scene_props, sensor_views  # noqa: E402


def _wall(x: float, y0: float, y1: float, z0: float, z1: float):
    """A single square wall perpendicular to X, as ``(vertices, triangles)``."""
    vertices = [[x, y0, z0], [x, y1, z0], [x, y1, z1], [x, y0, z1]]
    return vertices, [[0, 1, 2], [0, 2, 3]]


def _camera(position, target, fov=60.0):
    pose = sensor_views.look_at_camera_pose(position, target)
    return {
        "id": "cam",
        "position_mm": pose["position_mm"],
        "quaternion_wxyz": pose["quaternion_wxyz"],
        "fov_deg": fov,
    }


def _stereo_rig(target):
    return [
        _camera([-60.0, 0.0, 900.0], target),
        _camera([60.0, 0.0, 900.0], target),
    ]


def _markers(positions, normals=None, diameter=12.0):
    result = {
        "ids": [f"m{i}" for i in range(len(positions))],
        "positions": [list(map(float, p)) for p in positions],
        "diameter_mm": diameter,
    }
    if normals is not None:
        result["normals"] = [list(map(float, n)) for n in normals]
    return result


# ---------------------------------------------------------------------------
# RayOccluder
# ---------------------------------------------------------------------------
def test_ray_occluder_blocks_only_what_is_behind_a_surface():
    vertices, triangles = _wall(x=100.0, y0=-50.0, y1=50.0, z0=-50.0, z1=50.0)
    occluder = camera_sim.RayOccluder(vertices, triangles)
    centres = np.array([
        [300.0, 0.0, 0.0],     # behind the wall, seen from the origin
        [50.0, 0.0, 0.0],      # in front of the wall
        [300.0, 400.0, 0.0],   # beside the wall: clear line of sight
    ])
    fractions = occluder.visible_fractions(
        [0.0, 0.0, 0.0], centres, np.array([[-1.0, 0.0, 0.0]] * 3), np.full(3, 6.0)
    )
    assert fractions[0] == pytest.approx(0.0)
    assert fractions[1] == pytest.approx(1.0)
    assert fractions[2] == pytest.approx(1.0)


def test_ray_occluder_reports_partial_visibility_at_a_silhouette_edge():
    # The wall's edge cuts the disc in half: some probes pass, some do not.
    vertices, triangles = _wall(x=100.0, y0=-500.0, y1=0.0, z0=-500.0, z1=500.0)
    occluder = camera_sim.RayOccluder(vertices, triangles)
    fractions = occluder.visible_fractions(
        [0.0, 0.0, 0.0],
        np.array([[300.0, 0.0, 0.0]]),
        np.array([[-1.0, 0.0, 0.0]]),
        np.array([30.0]),
    )
    assert 0.2 < fractions[0] < 0.8


def test_ray_occluder_ignores_the_surface_the_disc_is_mounted_on():
    # A disc lying on its facet: the surface right behind the probes must not
    # count as an occluder (tolerance), a surface in front of them must.
    mount = ([[-50, -50, 0], [50, -50, 0], [50, 50, 0], [-50, 50, 0]], [[0, 1, 2], [0, 2, 3]])
    occluder = camera_sim.RayOccluder(*mount)
    eye = [0.0, 0.0, 500.0]
    on_surface = occluder.visible_fractions(
        eye, np.array([[0.0, 0.0, 0.3]]), np.array([[0.0, 0.0, 1.0]]), np.array([6.0])
    )
    below = occluder.visible_fractions(
        eye, np.array([[0.0, 0.0, -20.0]]), np.array([[0.0, 0.0, 1.0]]), np.array([6.0])
    )
    assert on_surface[0] == pytest.approx(1.0)
    assert below[0] == pytest.approx(0.0)


def test_from_meshes_merges_layers_and_skips_empty_ones():
    wall = _wall(100.0, -50.0, 50.0, -50.0, 50.0)
    occluder = camera_sim.RayOccluder.from_meshes([([], []), wall])
    assert occluder is not None and occluder.triangle_count == 2
    assert camera_sim.RayOccluder.from_meshes([([], [])]) is None


# ---------------------------------------------------------------------------
# stereo_detections with the exact occluder
# ---------------------------------------------------------------------------
def test_marker_behind_a_solid_is_not_detected_with_the_ray_occluder():
    """The wrist case: depth buffers without the arm kept the ring."""
    target = [0.0, 0.0, 0.0]
    cameras = _stereo_rig(target)
    markers = _markers([[0.0, 0.0, 0.0]], normals=[[0.0, 0.0, 1.0]])
    open_view = camera_sim.stereo_detections(cameras, markers, None, 640, 400)
    assert open_view["matched"] == ["m0"], "sanity: visible without an occluder"

    # A plate between the cameras (z=900) and the marker (z=0).
    plate = ([[-200, -200, 400], [200, -200, 400], [200, 200, 400], [-200, 200, 400]],
             [[0, 1, 2], [0, 2, 3]])
    occluder = camera_sim.RayOccluder(*plate)
    blocked = camera_sim.stereo_detections(
        cameras, markers, None, 640, 400, ray_occluder=occluder
    )
    assert blocked["matched"] == []
    assert blocked["left"] == [] and blocked["right"] == []
    assert blocked["rejected"]["occluded"] == 2


def test_ray_occluder_replaces_the_workpiece_only_depth_test():
    """A marker clear of the occluder keeps its ring, with full visibility."""
    cameras = _stereo_rig([0.0, 0.0, 0.0])
    markers = _markers([[0.0, 0.0, 0.0]], normals=[[0.0, 0.0, 1.0]])
    far_plate = ([[1000, 1000, 400], [1100, 1000, 400], [1100, 1100, 400]], [[0, 1, 2]])
    result = camera_sim.stereo_detections(
        cameras, markers, None, 640, 400, ray_occluder=camera_sim.RayOccluder(*far_plate)
    )
    assert result["matched"] == ["m0"]
    assert result["left"][0]["visible_fraction"] == pytest.approx(1.0)


def test_disc_turned_away_from_the_camera_is_rejected_by_its_own_normal():
    cameras = _stereo_rig([0.0, 0.0, 0.0])
    away = _markers([[0.0, 0.0, 0.0]], normals=[[0.0, 0.0, -1.0]])
    result = camera_sim.stereo_detections(cameras, away, None, 640, 400)
    assert result["matched"] == []
    assert result["rejected"]["normal"] == 2


def test_detected_centre_is_the_exact_projection():
    cameras = _stereo_rig([0.0, 0.0, 0.0])
    marker = [37.0, -22.0, 5.0]
    markers = _markers([marker], normals=[[0.0, 0.0, 1.0]])
    result = camera_sim.stereo_detections(cameras, markers, None, 640, 400)
    u, v, _depth = camera_sim.project_with_distortion(
        [marker], cameras[0], 60.0, 640, 400, 0.0, 0.0, 0.0, 0.0
    )
    assert result["left"][0]["u"] == pytest.approx(float(u[0]), abs=1e-9)
    assert result["left"][0]["v"] == pytest.approx(float(v[0]), abs=1e-9)


# ---------------------------------------------------------------------------
# Facet normals of the cage discs
# ---------------------------------------------------------------------------
def test_cage_marker_normals_match_positions_one_to_one_and_point_outward():
    frame = np.eye(4)
    positions = np.asarray(scene_props.cage_marker_world_positions(frame))
    normals = np.asarray(scene_props.cage_marker_world_normals(frame))
    assert normals.shape == positions.shape
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)
    centre = np.asarray(scene_props._CAGE_CENTRE_LOCAL, dtype=float)
    radial = positions - centre
    radial /= np.linalg.norm(radial, axis=1)[:, None]
    # Side facets of a pod are steep (the worst sits ~85 deg off radial) but
    # none points into the cage.
    assert float(np.min((normals * radial).sum(axis=1))) > 0.0, "every disc faces outward"


def test_facet_normals_differ_from_the_radial_direction_on_pod_sides():
    """The reason the radial shortcut was wrong: side facets tilt away."""
    frame = np.eye(4)
    positions = np.asarray(scene_props.cage_marker_world_positions(frame))
    normals = np.asarray(scene_props.cage_marker_world_normals(frame))
    centre = np.asarray(scene_props._CAGE_CENTRE_LOCAL, dtype=float)
    radial = positions - centre
    radial /= np.linalg.norm(radial, axis=1)[:, None]
    angle = np.degrees(np.arccos(np.clip((normals * radial).sum(axis=1), -1.0, 1.0)))
    assert float(angle.max()) > 25.0
    assert float(np.median(angle)) > 10.0


def test_cage_marker_normals_rotate_with_the_tool_frame():
    angle = math.radians(40.0)
    frame = np.eye(4)
    frame[:3, :3] = [
        [math.cos(angle), -math.sin(angle), 0.0],
        [math.sin(angle), math.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ]
    base = np.asarray(scene_props.cage_marker_world_normals(np.eye(4)))
    turned = np.asarray(scene_props.cage_marker_world_normals(frame))
    assert np.allclose(turned, base @ frame[:3, :3].T, atol=1e-9)


# ---------------------------------------------------------------------------
# Pose score uses the same occluder
# ---------------------------------------------------------------------------
def test_marker_visibility_counts_a_hidden_marker_as_hidden():
    cameras = _stereo_rig([0.0, 0.0, 0.0])
    markers = _markers(
        [[0.0, 0.0, 0.0], [300.0, 0.0, 0.0]],
        normals=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        diameter=40.0,  # big enough to clear the 5 px minimum blob at 900 mm
    )
    plate = ([[-100, -100, 400], [100, -100, 400], [100, 100, 400], [-100, 100, 400]],
             [[0, 1, 2], [0, 2, 3]])
    occluder = camera_sim.RayOccluder(*plate)
    open_view = pose_probe.marker_visibility(markers, cameras)
    assert open_view["visible"] == ["m0", "m1"]
    shut = pose_probe.marker_visibility(markers, cameras, ray_occluder=occluder)
    assert shut["visible"] == ["m1"]
    assert shut["reasons"].get("occluded", 0) >= 1


# ---------------------------------------------------------------------------
# Studio: which props occlude
# ---------------------------------------------------------------------------
class _Geometry:
    def __init__(self, vertices, triangles):
        self.vertices = np.asarray(vertices, dtype=float)
        self.triangles = np.asarray(triangles, dtype=np.int32)


class _FakeScene:
    def __init__(self, transforms=None, hidden=()):
        self.transforms = dict(transforms or {})
        self.hidden = set(hidden)

    def get_geometry_transform(self, name):
        return self.transforms.get(name, np.eye(4))

    def geometry_is_visible(self, name):
        return name not in self.hidden


def _workspace(props, scene):
    from sim import studio_gui

    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._added_props = {name: (geometry, None) for name, geometry in props.items()}
    ws.scene = scene
    return ws


def _plate_geometry(z=400.0, half=200.0):
    vertices, triangles = (
        [[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]],
        [[0, 1, 2], [0, 2, 3]],
    )
    return _Geometry(vertices, triangles)


def _blocked_by(occluder):
    fractions = occluder.visible_fractions(
        [0.0, 0.0, 900.0], np.array([[0.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 1.0]]), np.array([6.0]),
    )
    return fractions[0] < 0.5


def test_studio_occluder_uses_arm_links_at_their_current_transform():
    link = _plate_geometry(z=0.0, half=50.0)  # built at the reference pose
    lift = np.eye(4)
    lift[2, 3] = 500.0  # the joint moved it between camera and marker
    ws = _workspace({"urdf:link_3:0": link}, _FakeScene({"urdf:link_3:0": lift}))
    occluder = ws._scene_ray_occluder()
    assert occluder is not None and _blocked_by(occluder)

    at_rest = _workspace({"urdf:link_3:0": link}, _FakeScene())
    assert not _blocked_by(at_rest._scene_ray_occluder())


def test_studio_occluder_skips_tracker_housing_markers_and_overlays():
    plate = _plate_geometry()
    ignored = {
        "tracker_body_0": plate,
        "scanner_cage_markers": plate,
        "scanner_cage_marker_sockets": plate,
        "scanner_cage_glow": plate,
        "scanner_fov": plate,
        "__collision_hl__:urdf:link_2:0": plate,
    }
    ws = _workspace(ignored, _FakeScene())
    assert ws._scene_ray_occluder() is None

    solid = dict(ignored, scanner_cage_frame=plate)
    ws = _workspace(solid, _FakeScene())
    occluder = ws._scene_ray_occluder()
    assert occluder is not None and occluder.triangle_count == 2


def test_studio_occluder_ignores_hidden_layers_and_is_cached_per_pose():
    plate = _plate_geometry()
    ws = _workspace({"workpiece": plate}, _FakeScene(hidden={"workpiece"}))
    assert ws._scene_ray_occluder() is None

    ws = _workspace({"workpiece": plate}, _FakeScene())
    first = ws._scene_ray_occluder()
    assert ws._scene_ray_occluder() is first, "static pose reuses the Embree scene"
    ws.scene.transforms["workpiece"] = np.eye(4) + np.diag([0, 0, 0, 0])
    ws.scene.transforms["workpiece"][0, 3] = 25.0
    assert ws._scene_ray_occluder() is not first, "a moved prop rebuilds it"
