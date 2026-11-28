"""T07: deterministic Tracker / Scanner preview imagery."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import sensor_views  # noqa: E402

CAMERA = {
    "id": "sim_cam_left",
    "position_mm": [250.0, 0.0, 1500.0],
    "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
    "fov_deg": 60.0,
}
MARKERS = {
    "ids": ["m0", "m1"],
    "positions": [[250.0, 0.0, 0.0], [1000.0, 0.0, 0.0]],
    "diameter_mm": 8.0,
}
WORKPIECE = {
    "vertices": [
        [0.0, 0.0, 0.0],
        [100.0, 0.0, 0.0],
        [100.0, 100.0, 0.0],
        [0.0, 100.0, 0.0],
    ],
    "triangles": [[0, 1, 2], [0, 2, 3]],
}
POSE = {"position_mm": [50.0, 50.0, 500.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}


def test_quaternion_identity_and_projection_center():
    assert np.allclose(sensor_views.quaternion_to_matrix([1.0, 0.0, 0.0, 0.0]), np.eye(3))
    u, v, depth = sensor_views.project_points(
        [[0.0, 0.0, -500.0]], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], 60.0, 640, 400
    )
    assert u[0] == pytest.approx(320.0)
    assert v[0] == pytest.approx(200.0)
    assert depth[0] == pytest.approx(500.0)


def test_tracker_image_is_deterministic_and_encodes_visibility():
    first = sensor_views.render_tracker_image(CAMERA, MARKERS, ["m0"])
    second = sensor_views.render_tracker_image(CAMERA, MARKERS, ["m0"])
    assert np.array_equal(first, second)
    assert first.shape == (400, 640, 3)
    visible = sensor_views.render_tracker_image(CAMERA, MARKERS, ["m0", "m1"])
    assert not np.array_equal(first, visible)


def test_tracker_image_without_markers_reports_empty_state():
    image = sensor_views.render_tracker_image(CAMERA, {})
    assert image.shape == (400, 640, 3)
    assert image.dtype == np.uint8


def test_scanner_image_is_deterministic():
    first = sensor_views.render_scanner_image(POSE, WORKPIECE)
    second = sensor_views.render_scanner_image(POSE, WORKPIECE)
    assert np.array_equal(first, second)
    assert first.shape == (400, 640, 3)


def test_pointcloud_sampling_is_deterministic_and_depth_filtered():
    points_a, colours_a = sensor_views.scanner_pointcloud(POSE, WORKPIECE, max_points=200)
    points_b, colours_b = sensor_views.scanner_pointcloud(POSE, WORKPIECE, max_points=200)
    assert np.array_equal(points_a, points_b)
    assert np.array_equal(colours_a, colours_b)
    assert points_a.shape == (len(points_a), 3)
    assert 0 < len(points_a) <= 200
    camera = (points_a - np.array(POSE["position_mm"])) @ sensor_views.quaternion_to_matrix(
        POSE["quaternion_wxyz"]
    )
    depth = -camera[:, 2]
    assert np.all(depth >= 350.0)


def test_empty_geometry_yields_empty_pointcloud_and_preview():
    points, colours = sensor_views.scanner_pointcloud(POSE, {})
    assert len(points) == 0 and len(colours) == 0
    image = sensor_views.render_pointcloud_image(points, colours, pose=POSE)
    assert image.shape == (400, 640, 3)


def test_pointcloud_preview_has_coloured_pixels_for_visible_points():
    points, colours = sensor_views.scanner_pointcloud(POSE, WORKPIECE, max_points=500)
    image = sensor_views.render_pointcloud_image(points, colours, pose=POSE)
    assert image.shape == (400, 640, 3)
    assert np.any(image[:, :, 0] > 120)


def test_look_at_pose_aims_local_minus_z_at_target():
    pose = sensor_views.look_at_camera_pose([0.0, 0.0, 1000.0], [200.0, 0.0, 0.0])
    rotation = sensor_views.quaternion_to_matrix(pose["quaternion_wxyz"])
    forward = -rotation[:, 2]
    expected = np.array([200.0, 0.0, -1000.0])
    expected /= np.linalg.norm(expected)
    assert np.allclose(forward, expected, atol=1e-6)
