"""T22: simulation fidelity -- sensor frames, rectangular FOV, turntable.

Pins the contracts the fidelity rework introduced:

* every projection module agrees pixel-for-pixel with the Open3D renderer
  (vertical FOV, square pixels) and with the kernel's rectangular FOV test;
* the scanner previews measure along the true sensor frame (flange composed
  with ``flange_to_sensor``), which follows every joint instead of re-aiming;
* the Tracker markers the previews draw are the same balls the 3D scene shows
  on the arm (manual mode) or the planner's cage markers on the station frame
  (station mode);
* the workpiece turntable rotates the part in every consumer (scene, overlay,
  previews) around a pivot on the floor.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import (  # noqa: E402
    camera_sim,
    scan_coverage,
    scene_props,
    sensor_views,
    studio_gui,
    studio_state,
)

CAMERA_QUAT = [1.0, 0.0, 0.0, 0.0]


# ---------------------------------------------------------------------------
# Projection semantics: one FOV, one pixel
# ---------------------------------------------------------------------------
def test_project_points_agrees_with_camera_sim_pixel_for_pixel():
    """sensor_views and camera_sim must share the vertical-FOV convention."""
    points = [[100.0, 50.0, -500.0], [-220.0, 90.0, -700.0], [0.0, 0.0, -500.0]]
    pose = {"position_mm": [0.0, 0.0, 0.0], "quaternion_wxyz": CAMERA_QUAT}
    u1, v1, d1 = sensor_views.project_points(points, [0, 0, 0], CAMERA_QUAT, 60.0, 640, 400)
    u2, v2, d2 = camera_sim.project_with_distortion(points, pose, 60.0, 640, 400)
    assert np.allclose(u1, u2)
    assert np.allclose(v1, v2)
    assert np.allclose(d1, d2)


def test_project_points_rectangular_fov_matches_kernel_projection():
    """The rectangular projection and scan_coverage.project agree up to the
    camera flip: same focal lengths, same depth, mirrored ``u`` (the camera
    pose rotates 180° about Y to look along the sensor's +Z, which mirrors
    the image horizontally -- the vertical axis and depth are untouched).
    """
    sensor = scan_coverage.SensorGeometry(38.26, 21.94, 490.0, 350.0, 650.0)
    # Camera convention (-Z looks) -> sensor convention (+Z measures).
    camera_matrix = np.eye(4)
    camera_matrix[:3, 3] = [300.0, -200.0, 1000.0]
    sensor_matrix = camera_matrix @ np.diag([-1.0, 1.0, -1.0, 1.0])
    camera_pose = sensor_views.station_camera_pose(camera_matrix)
    points = [[380.0, -160.0, 650.0], [220.0, -240.0, 600.0], [300.0, -200.0, 550.0]]
    u1, v1, d1 = sensor_views.project_points(
        points,
        camera_pose["position_mm"],
        camera_pose["quaternion_wxyz"],
        60.0, 640, 400,
        fov_width_deg=38.26, fov_height_deg=21.94,
    )
    u2, v2, d2 = scan_coverage.project(points, sensor_matrix, sensor, 640, 400)
    assert np.allclose(u1 + u2, 640.0)
    assert np.allclose(v1, v2)
    assert np.allclose(d1, d2)


def test_rectangular_fov_filters_the_pointcloud_by_the_true_window():
    """A point inside the square cone but outside the sensor rectangle is dropped."""
    pose = {"position_mm": [0.0, 0.0, 0.0], "quaternion_wxyz": CAMERA_QUAT}
    workpiece = {
        "vertices": [[-260.0, 0.0, -500.0], [260.0, 0.0, -500.0], [0.0, 260.0, -500.0]],
        "triangles": [[0, 1, 2]],
    }
    cone, _ = sensor_views.scanner_pointcloud(
        pose, workpiece, max_points=900, fov_deg=60.0, seed=7
    )
    assert len(cone) > 0
    window, _ = sensor_views.scanner_pointcloud(
        pose, workpiece, max_points=900, fov_deg=60.0, seed=7,
        fov_width_deg=40.0, fov_height_deg=40.0,
    )
    assert 0 < len(window) < len(cone)
    half = math.tan(math.radians(20.0))
    lateral = np.abs(window[:, 0])  # depth == 500 for every sample
    assert np.all(lateral <= half * 500.0 + 1e-6)


# ---------------------------------------------------------------------------
# Measurement volume and cage markers
# ---------------------------------------------------------------------------
def test_measurement_volume_is_a_dof_truncated_rectangular_prism():
    points, segments = scene_props.measurement_volume_lines(
        np.eye(4), 38.26, 21.94, 350.0, 650.0
    )
    assert points.shape == (8, 3)
    assert segments.shape == (12, 2)
    assert np.allclose(points[:4, 2], 350.0)
    assert np.allclose(points[4:, 2], 650.0)
    # Rays connect matching near/far corners.
    assert set(map(tuple, segments[:4].tolist())) == {(0, 4), (1, 5), (2, 6), (3, 7)}


def test_cage_marker_world_positions_follow_the_tool_frame():
    frame = np.eye(4)
    frame[:3, 3] = [300.0, -200.0, 900.0]
    positions = scene_props.cage_marker_world_positions(frame)
    assert len(positions) == scene_props.DEFAULT_CAGE_MARKER_COUNT
    points = np.asarray(positions, dtype=float)
    # Ring/crossarm pod seats are not all at the same radius; they must still
    # transform rigidly with the tool frame.
    seats = scene_props.cluster_marker_nodes(scene_props.DEFAULT_CAGE_RADIUS_MM)
    local = seats + np.asarray(scene_props._CAGE_CENTRE_LOCAL, dtype=float)
    expected = (local @ frame[:3, :3].T) + frame[:3, 3]
    assert np.allclose(points, expected, atol=1e-9)
    # A moved frame moves the markers by exactly the same translation.
    moved = np.array(frame, copy=True)
    moved[:3, 3] += [10.0, -5.0, 7.0]
    delta = np.asarray(scene_props.cage_marker_world_positions(moved)) - points
    assert np.allclose(delta, [10.0, -5.0, 7.0], atol=1e-9)


def test_turntable_prop_is_a_table_under_the_pivot():
    o3d = pytest.importorskip("open3d")
    props = scene_props.build_turntable_prop(o3d, [100.0, 50.0], radius=240.0)
    names = {item[0] for item in props}
    assert {"turntable_top", "turntable_base", "turntable_cross"} <= names
    top = next(item[1] for item in props if item[0] == "turntable_top")
    vertices = np.asarray(top.vertices)
    assert np.allclose(vertices[:, :2].mean(axis=0), [100.0, 50.0], atol=1e-6)
    assert vertices[:, 2].max() == pytest.approx(16.0, abs=1e-6)


# ---------------------------------------------------------------------------
# State: turntable actions
# ---------------------------------------------------------------------------
def test_turntable_actions_clamp_and_toggle():
    state = studio_state.StudioState()
    assert studio_state.apply_action(state, {"kind": "turntable", "value": 90.0}) == "turntable:90.00"
    assert state.turntable_enabled is True
    assert state.turntable_angle_deg == pytest.approx(90.0)
    # Clamped to +-180.
    studio_state.apply_action(state, {"kind": "turntable", "value": 540.0})
    assert state.turntable_angle_deg == pytest.approx(180.0)
    assert studio_state.apply_action(state, {"kind": "turntable_toggle"}) == "turntable:off"
    assert state.turntable_enabled is False
    assert "turntable_enabled" in state.to_dict()


def test_turntable_layer_is_in_the_scene_tree():
    assert ("external_turntable", "工件转台 (Turntable)", "turntable") in studio_state.SCENE_TREE
    assert "turntable" in studio_state.StudioState().layers
    assert studio_state.tree_group_layers("root_external") == ("turntable",)


# ---------------------------------------------------------------------------
# Workspace wiring
# ---------------------------------------------------------------------------
class _KinStub:
    """Minimal URDF kinematics stand-in for the sensor-frame composition test."""

    def __init__(self, frames):
        self.dof = 6
        self._frames = frames

    def link_frames(self, _q):
        return self._frames


def _frame_at(x, y, z):
    matrix = np.eye(4)
    matrix[:3, 3] = [float(x), float(y), float(z)]
    return matrix


def _workspace(payload=None, kin=None):
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.state = studio_state.StudioState()
    ws.payload = dict(payload or {})
    ws._robot_kin = kin
    ws._imported_geometry = None
    return ws


def test_sensor_frame_composes_flange_to_sensor_on_the_urdf_path_only():
    flange = _frame_at(1.0, 2.0, 3.0)
    payload = {
        "flange_to_sensor": {
            "translation_mm": [0.0, 0.0, 120.0],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        }
    }
    # URDF kinematics active: the last frame is the flange, the offset applies.
    ws = _workspace(payload, kin=_KinStub([flange]))
    sensor = ws._sensor_frame()
    assert np.asarray(sensor)[:3, 3] == pytest.approx([1.0, 2.0, 123.0])
    assert ws._scan_tool_frame() is not None
    assert np.allclose(np.asarray(ws._scan_tool_frame()), sensor)
    # Payload frames already carry the transform: no second application.
    ws = _workspace({"link_frames": [flange.tolist()], **payload}, kin=None)
    sensor = ws._sensor_frame()
    assert np.asarray(sensor)[:3, 3] == pytest.approx([1.0, 2.0, 3.0])
    # Missing offset block degrades to the identity, never a crash.
    ws = _workspace({}, kin=_KinStub([flange]))
    assert np.allclose(ws._flange_to_sensor_matrix(), np.eye(4))
    assert np.asarray(ws._sensor_frame())[:3, 3] == pytest.approx([1.0, 2.0, 3.0])


def test_preview_markers_are_the_visual_beads_in_manual_mode():
    flange = _frame_at(300.0, -200.0, 900.0)
    ws = _workspace(kin=_KinStub([flange]))
    markers, visible = ws._preview_markers([flange])
    assert visible is None  # geometric detection decides
    assert len(markers["ids"]) == scene_props.DEFAULT_CAGE_MARKER_COUNT
    expected = scene_props.cage_marker_world_positions(flange)
    assert markers["positions"] == expected
    assert markers["diameter_mm"] == pytest.approx(
        2.0 * scene_props.DEFAULT_CAGE_MARKER_RADIUS_MM
    )


def test_preview_markers_use_the_planner_cage_on_the_station_frame():
    flange = _frame_at(300.0, -200.0, 900.0)
    stored = {
        "ids": ["sim_marker:0000", "sim_marker:0001"],
        "positions": [[60.0, 0.0, 0.0], [0.0, 60.0, 0.0]],
        "diameter_mm": 8.0,
    }
    ws = _workspace(
        {
            "link_frames": [flange.tolist()],
            "scene_dataset": {"markers": stored},
            "marker_visibility": {"visible_ids": ["sim_marker:0000"]},
        },
        kin=None,
    )
    markers, visible = ws._preview_markers([flange])
    assert visible == ["sim_marker:0000"]
    assert markers["ids"] == stored["ids"]
    # Cage-local positions placed on the world sensor frame.
    assert markers["positions"][0] == pytest.approx([360.0, -200.0, 900.0])
    assert markers["positions"][1] == pytest.approx([300.0, -140.0, 900.0])


def test_turntable_rotates_the_scan_surface_around_the_floor_pivot():
    vertices = [
        [0.0, 0.0, 0.0],
        [200.0, 0.0, 0.0],
        [200.0, 100.0, 0.0],
        [0.0, 100.0, 0.0],
    ]
    ws = _workspace(
        {"scene_dataset": {"workpiece": {"vertices": vertices, "triangles": [[0, 1, 2]]}}}
    )
    ws.state.turntable_enabled = True
    ws.state.turntable_angle_deg = 90.0
    # Pivot = AABB centre (100, 50) on the floor.
    assert ws._turntable_pivot() == pytest.approx((100.0, 50.0))
    rotated, triangles = ws._scan_surface()
    assert triangles == [[0, 1, 2]]
    # (0, 0, 0) orbits the pivot to (150, -50, 0) under a +90 deg rotation.
    assert rotated[0] == pytest.approx([150.0, -50.0, 0.0], abs=1e-9)
    # The turntable never moves the part vertically.
    assert np.allclose([row[2] for row in rotated], 0.0)
    # Disabled: identity.
    ws.state.turntable_enabled = False
    raw, _ = ws._scan_surface()
    assert raw[0] == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)


def test_measurement_window_is_drawn_at_the_rectangular_fov_pixels():
    rgb = np.zeros((400, 640, 3), dtype=np.uint8) + 40
    out = studio_gui._StudioWorkspace._draw_measurement_window(rgb, 30.0, 20.0, 40.0)
    fy = 0.5 * 400.0 / math.tan(math.radians(20.0))
    u0 = 320.0 - fy * math.tan(math.radians(15.0))
    v0 = 200.0 - fy * math.tan(math.radians(10.0))
    assert np.any(np.all(out == (255, 176, 64), axis=2))  # something was drawn
    # The left edge passes through (u0, 200); PIL anti-aliases the fractional
    # coordinate across a couple of pixels, so check a small neighbourhood.
    edge_pixels = {tuple(out[200, x]) for x in range(int(u0) - 2, int(u0) + 3)}
    assert (255, 176, 64) in edge_pixels
    # Inside the window but off the cross lines: untouched background.
    inside_x, inside_y = int(u0 + 30), int(v0 + 30)
    assert tuple(out[inside_y, inside_x]) == (40, 40, 40)
    # The rectangle sits strictly inside the rendered frame (the render FOV
    # covers the whole sensor window by construction).
    assert int(u0) > 0 and int(v0) > 0
    assert 320.0 + fy * math.tan(math.radians(15.0)) < 640.0
    assert 200.0 + fy * math.tan(math.radians(10.0)) < 400.0


def test_median_work_distance_reads_the_centre_region():
    depth = np.zeros((100, 160), dtype=np.float32)
    depth[40:60, 64:96] = 500.0
    depth[0:10, 0:10] = 20.0  # outliers outside the centre region
    assert studio_gui._StudioWorkspace._median_work_distance(depth) == pytest.approx(500.0)
    assert studio_gui._StudioWorkspace._median_work_distance(None) is None
