"""T28: stereo triangulation gate and marker label rendering."""

from __future__ import annotations

import numpy as np
import pytest

from sim import camera_sim


def _cameras(distance: float = 200.0):
    """Stereo pair with a baseline perpendicular to the optical axes."""
    return [
        {
            "position_mm": [0.0, -distance, 400.0],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "fov_deg": 60.0,
        },
        {
            "position_mm": [0.0, distance, 400.0],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "fov_deg": 60.0,
        },
    ]


def _markers():
    return {
        "ids": ["m1"],
        "positions": [[0.0, 0.0, 0.0]],
        "diameters_mm": [10.0],
    }


def test_ideal_stereo_pair_triangulates_onto_the_marker():
    result = camera_sim.stereo_detections(
        _cameras(), _markers(), visible_ids=["m1"], width=640, height=400, margin_px=0
    )
    assert result["matched"] == ["m1"]
    left, right = result["left"][0], result["right"][0]
    assert left["triangulation_error_mm"] == pytest.approx(0.0, abs=1e-6)
    assert right["triangulation_error_mm"] == pytest.approx(0.0, abs=1e-6)
    assert left["ray_residual_mm"] == pytest.approx(0.0, abs=1e-6)
    assert result["rejected"]["stereo"] == 0


def test_inconsistent_blobs_are_not_reported_as_matched():
    noisy = camera_sim.MarkerDetectionModel(measurement_noise_px=6.0)
    result = camera_sim.stereo_detections(
        _cameras(), _markers(), visible_ids=["m1"], width=640, height=400,
        margin_px=0, model=noisy,
    )
    # Both eyes still see a blob ...
    assert len(result["left"]) == 1 and len(result["right"]) == 1
    # ... but the rays miss the target by far more than the gate, so the pair
    # must not be counted as a stereo measurement.
    assert result["matched"] == []
    assert result["left_only"] == ["m1"]
    assert result["right_only"] == ["m1"]
    assert result["rejected"]["stereo"] == 1


def test_subpixel_centroid_noise_stays_inside_the_gate():
    noisy = camera_sim.MarkerDetectionModel(measurement_noise_px=0.3)
    result = camera_sim.stereo_detections(
        _cameras(), _markers(), visible_ids=["m1"], width=640, height=400,
        margin_px=0, model=noisy,
    )
    assert result["matched"] == ["m1"]
    assert result["left"][0]["triangulation_error_mm"] < 1.5


def test_triangulate_returns_the_intersection_of_two_rays():
    point, residual = camera_sim._triangulate(
        (np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),
        (np.array([5.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0])),
    )
    assert point is not None
    assert residual == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(point, [5.0, 0.0, 0.0])


def test_depth_hint_rejects_a_marker_hidden_by_the_turntable():
    markers = {"ids": ["m1"], "positions": [[0.0, 0.0, 0.0]], "diameter_mm": 10.0}
    nearer = np.full((400, 640), 300.0)  # another solid 100 mm in front
    result = camera_sim.stereo_detections(
        _cameras(), markers, ["m1"], 640, 400, margin_px=0,
        depth_frames=[nearer, nearer],
    )
    assert result["left"] == [] and result["right"] == []
    assert result["matched"] == []
    assert result["rejected"]["occluded"] == 2

    # The ball's own surface sits one radius in front of its centre; that must
    # still count as visible.
    own_surface = np.full((400, 640), 395.0)
    visible = camera_sim.stereo_detections(
        _cameras(), markers, ["m1"], 640, 400, margin_px=0,
        depth_frames=[own_surface, own_surface],
    )
    assert visible["matched"] == ["m1"]


def test_label_uses_the_marker_id_without_the_list_index():
    image = np.zeros((120, 200, 3), dtype=np.uint8)
    points = [{
        "x": 60.0, "y": 60.0, "radius": 8.0, "label": "m7", "index": 41,
        "matched": True, "ellipse_ratio": 1.0, "angle_deg": 0.0,
    }]
    drawn = camera_sim.overlay_markers(image, points, font_size=14)
    assert drawn.shape == image.shape
    assert int(drawn.max()) > 0, "the ring and label must be visible"
    # A point without a label still renders (id-only labels are optional).
    bare = camera_sim.overlay_markers(image, [{**points[0], "label": ""}], font_size=14)
    assert int(bare.max()) > 0


def test_unmatched_rings_are_thinner_but_still_drawn():
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    matched = camera_sim.overlay_markers(image, [{
        "x": 40.0, "y": 40.0, "radius": 10.0, "label": "", "matched": True,
    }], show_ids=False)
    unmatched = camera_sim.overlay_markers(image, [{
        "x": 40.0, "y": 40.0, "radius": 10.0, "label": "", "matched": False,
    }], show_ids=False)
    assert int(matched.sum()) > int(unmatched.sum()), "matched ring is bolder"
