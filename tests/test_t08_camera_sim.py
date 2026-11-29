"""T08: camera simulation products and stereo detection contracts."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import camera_sim, sensor_views, studio_state  # noqa: E402

LEFT = {"id": "L", "position_mm": [0.0, 0.0, 1000.0], "quaternion_wxyz": [1, 0, 0, 0], "fov_deg": 60.0}
RIGHT = {"id": "R", "position_mm": [500.0, 0.0, 1000.0], "quaternion_wxyz": [1, 0, 0, 0], "fov_deg": 60.0}
MARKERS = {
    "ids": ["m0", "m1", "m2"],
    "positions": [[0.0, 0.0, 0.0], [500.0, 0.0, 0.0], [900.0, 0.0, 0.0]],
    "diameter_mm": 8.0,
}


def test_intrinsics_and_distortion_are_deterministic():
    fx, fy, cx, cy = camera_sim.camera_intrinsics(60.0, 640, 400)
    assert fx == pytest.approx(fy)
    assert (cx, cy) == (320.0, 200.0)
    u, v, depth = camera_sim.project_with_distortion(
        [[0.0, 0.0, -500.0]], {"position_mm": [0, 0, 0], "quaternion_wxyz": [1, 0, 0, 0]},
        60.0, 640, 400,
    )
    assert (u[0], v[0], depth[0]) == pytest.approx((320.0, 200.0, 500.0))
    ud, vd, _ = camera_sim.project_with_distortion(
        [[100.0, 0.0, -500.0]], {"position_mm": [0, 0, 0], "quaternion_wxyz": [1, 0, 0, 0]},
        60.0, 640, 400, k1=0.2,
    )
    assert ud[0] > u[0] * 1.0 + 50.0
    assert vd[0] == pytest.approx(200.0)


def test_lens_effects_are_deterministic_and_vignette_darkens_corners():
    base = np.full((80, 120, 3), 200, dtype=np.uint8)
    first = camera_sim.lens_effects(base, 42)
    second = camera_sim.lens_effects(base, 42)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, base)
    assert float(first[40, 60].mean()) > float(first[0, 0].mean()) + 15.0


def test_stereo_detection_pairs_only_markers_seen_by_both_cameras():
    result = camera_sim.stereo_detections([LEFT, RIGHT], MARKERS, None, 640, 400)
    left_ids = [item["id"] for item in result["left"]]
    right_ids = [item["id"] for item in result["right"]]
    assert "m0" in left_ids and "m1" in left_ids
    assert "m2" in right_ids
    assert result["matched"] == ["m0", "m1"]
    assert result["left_only"] == []
    assert result["right_only"] == ["m2"]


def test_stereo_detection_honours_planner_visibility():
    result = camera_sim.stereo_detections([LEFT, RIGHT], MARKERS, ["m1"], 640, 400)
    assert [item["id"] for item in result["left"]] == ["m1"]
    assert result["matched"] == ["m1"]


def test_overlay_encodes_match_state_and_can_be_disabled():
    result = camera_sim.stereo_detections([LEFT, RIGHT], MARKERS, None, 640, 400)
    image = np.zeros((400, 640, 3), dtype=np.uint8) + 40
    overlay = camera_sim.overlay_detections(image, result["left"], result["matched"], "left", 3)
    assert overlay.shape == image.shape
    assert not np.array_equal(overlay, image)
    assert np.array_equal(
        camera_sim.overlay_detections(image, result["left"], result["matched"], "left", 3, show=False),
        image,
    )


def test_depth_colormap_marks_invalid_pixels_and_uses_ramp():
    depth = np.array([[0.0, 500.0], [600.0, 700.0]], dtype=np.float32)
    image = camera_sim.depth_colormap(depth, near_mm=500.0, far_mm=700.0)
    assert image.shape == (2, 2, 3)
    assert tuple(image[0, 0]) == (8, 12, 20)
    assert not np.array_equal(image[0, 1], image[1, 1])


def test_depth_unprojection_uses_camera_pose_and_colours():
    height, width = 40, 60
    depth = np.full((height, width), 500.0, dtype=np.float32)
    rgb = np.full((height, width, 3), 180, dtype=np.uint8)
    frame = camera_sim.ViewFrame(
        rgb=rgb, depth_mm=depth, pose={"position_mm": [10.0, 20.0, 0.0], "quaternion_wxyz": [1, 0, 0, 0]},
        fov_deg=60.0,
    )
    points, colours = camera_sim.depth_to_points(frame, stride=4)
    assert len(points) > 0 and len(points) == len(colours)
    assert np.allclose(points[:, 2], -500.0)
    fx, _fy, cx, _cy = camera_sim.camera_intrinsics(60.0, width, height)
    xs = np.arange(0, width, 4)
    expected_x = 10.0 + (float(xs.mean()) - cx) * 500.0 / fx
    assert np.allclose(points[:, 0].mean(), expected_x, atol=1.0)
    assert np.allclose(colours, 180.0 / 255.0, atol=1e-6)


def test_depth_image_from_points_keeps_nearest_depth():
    pose = {"position_mm": [0.0, 0.0, 0.0], "quaternion_wxyz": [1, 0, 0, 0]}
    points = np.array([[0.0, 0.0, -400.0], [0.0, 0.0, -600.0]])
    depth = camera_sim.depth_image_from_points(points, pose, 60.0, 64, 40)
    assert depth.shape == (40, 64)
    assert depth[20, 32] == pytest.approx(400.0)


def test_depth_rasterisation_covers_workpiece_and_markers():
    pose = {"position_mm": [0.0, 0.0, 1000.0], "quaternion_wxyz": [1, 0, 0, 0]}
    workpiece = {
        "vertices": [[-100.0, -100.0, 0.0], [100.0, -100.0, 0.0], [0.0, 100.0, 0.0]],
        "triangles": [[0, 1, 2]],
    }
    markers = {"ids": ["m0"], "positions": [[0.0, 0.0, 0.0]], "diameter_mm": 8.0}
    depth = camera_sim.depth_from_geometry(workpiece, markers, pose, 60.0, 640, 400)
    assert depth.shape == (400, 640)
    assert int(np.count_nonzero(depth > 0)) > 500
    assert depth[200, 320] == pytest.approx(1000.0)


def test_all_preview_modes_are_distinct_and_deterministic():
    height, width = 60, 96
    yy, xx = np.mgrid[0:height, 0:width]
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[:, :, 0] = 60 + xx * 2
    rgb[:, :, 1] = 90 + yy
    rgb[:, :, 2] = 140
    depth = np.full((height, width), 480.0 + yy, dtype=np.float32)
    frame = camera_sim.ViewFrame(
        rgb=rgb, depth_mm=depth,
        pose={"position_mm": [0.0, 0.0, 0.0], "quaternion_wxyz": [1, 0, 0, 0]},
        fov_deg=60.0,
    )
    images = {mode: camera_sim.apply_view_mode(frame, mode) for mode in camera_sim.VIEW_MODES}
    assert all(value.shape == (height, width, 3) for value in images.values())
    assert not np.array_equal(images["rgb"], images["gray"])
    assert not np.array_equal(images["rgb"], images["depth"])
    assert not np.array_equal(images["rgb"], images["pointcloud"])
    assert np.array_equal(camera_sim.apply_view_mode(frame, "bad-mode"), images["rgb"])


def test_studio_state_tracks_preview_mode_and_detection_overlay():
    state = studio_state.StudioState()
    assert studio_state.apply_action(state, {"kind": "view_mode", "name": "tracker_left", "value": "depth"}) == "view_mode:tracker_left:depth"
    assert state.view_modes["tracker_left"] == "depth"
    assert studio_state.apply_action(state, {"kind": "view_mode", "name": "tracker_left", "value": "bad"}) == "ignored:view_mode"
    assert studio_state.apply_action(state, {"kind": "detections", "value": False}) == "detections:off"
    assert state.show_detections is False
    assert "view_modes" in state.to_dict()
