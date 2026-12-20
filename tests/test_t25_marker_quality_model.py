"""Tests for the Tracker marker *quality* model (T25).

The Tracker must not report a marker merely because it falls inside the frame:
a target can be too oblique (the blob is a sliver, not a circle), too small in
the detector, or partly hidden behind the workpiece.  These tests pin each
gate down with hand-computed geometry, and check that the overlay draws the
real projected shape so the operator can see why a marker is rejected.
"""

from __future__ import annotations

import math

import numpy as np

from sim import camera_sim, pair_zoom

#: Detector focal length of the physical model (2048 px wide, 60 deg).
_DETECTOR_FOCAL = 0.5 * 2048.0 / math.tan(math.radians(60.0) * 0.5)


def _camera(position, quaternion=(1.0, 0.0, 0.0, 0.0), fov_deg=60.0):
    return {
        "id": "cam",
        "position_mm": list(position),
        "quaternion_wxyz": list(quaternion),
        "fov_deg": fov_deg,
    }


def _detect(markers, cameras, **kwargs):
    return camera_sim.stereo_detections(
        cameras, markers, kwargs.pop("visible_ids", None),
        640, 400, occluder=kwargs.pop("occluder", None), **kwargs
    )


def test_default_model_is_the_physical_one():
    model = camera_sim.MarkerDetectionModel()
    assert model.max_incidence_deg == 70.0
    assert model.min_ellipse_ratio == 0.50
    assert model.min_blob_px == 5.0
    assert model.min_visible_fraction == 0.65
    assert model.detector_width_px == 2048
    assert abs(model.detector_focal() - _DETECTOR_FOCAL) < 1e-6


def test_a_grazing_target_is_rejected_as_a_flat_blob():
    # Camera at (-500,0,0) looks along -Z at a marker 1 m ahead.  The target
    # normal is tilted 65 deg off that line of sight: cos(65) = 0.42 < 0.50,
    # i.e. a sliver, though still inside the 70 deg facing gate.
    view = np.array([-0.4472, 0.0, 0.8944])
    tangent = np.array([view[2], 0.0, -view[0]])
    normal = 0.4226 * view + 0.9063 * tangent
    markers = {
        "ids": ["m0"],
        "positions": [[0.0, 0.0, -1000.0]],
        "normals": [normal.tolist()],
        "diameter_mm": 12.0,
    }
    left = _camera([-500.0, 0.0, 0.0])
    result = _detect(markers, [left])
    assert result["left"] == []
    assert result["rejected"]["flat"] == 1
    assert result["matched"] == []


def test_a_round_enough_target_is_kept_and_reports_its_shape():
    # Target at (0,0,-1154) facing +Z: each eye sits 23.5 deg off axis, so the
    # blob stays round enough (cos 23.5 = 0.92) and large enough (~17 px).
    markers = {
        "ids": ["m0"],
        "positions": [[0.0, 0.0, -1154.0]],
        "normals": [[0.0, 0.0, 1.0]],
        "diameter_mm": 12.0,
    }
    left = _camera([-500.0, 0.0, 0.0])
    right = _camera([500.0, 0.0, 0.0])
    result = _detect(markers, [left, right])
    assert [item["id"] for item in result["left"]] == ["m0"]
    assert result["matched"] == ["m0"]
    item = result["left"][0]
    assert 0.8 <= item["ellipse_ratio"] < 1.0
    assert item["incidence_deg"] > 20.0
    assert item["visible_fraction"] == 1.0
    assert item["quality"] >= 0.5
    assert item["blob_px"] > 5.0
    assert "angle_deg" in item


def test_a_target_too_far_for_the_detector_is_rejected_as_small():
    markers = {"ids": ["m0"], "positions": [[0.0, 0.0, -6500.0]], "diameter_mm": 8.0}
    camera = _camera([0.0, 0.0, 0.0])
    result = _detect(markers, [camera, camera])
    # 1774 px focal * 8 mm / 6500 mm = 2.2 px < 5 px.
    assert result["left"] == []
    assert result["rejected"]["small"] >= 1


def test_a_half_hidden_target_fails_the_visibility_gate():
    # A plane at z=-500 covers x>=0 only: exactly half of the blob is hidden.
    occluder = {
        "vertices": [
            [0.0, -400.0, -500.0], [400.0, -400.0, -500.0],
            [400.0, 400.0, -500.0], [0.0, 400.0, -500.0],
        ],
        "triangles": [[0, 1, 2], [0, 2, 3]],
    }
    markers = {"ids": ["m0"], "positions": [[0.0, 0.0, -1000.0]], "diameter_mm": 12.0}
    # No normals: the size gate passes, so occlusion is the only rejecter.
    camera = _camera([0.0, 0.0, 0.0])
    result = _detect(markers, [camera, camera], occluder=occluder)
    assert result["left"] == []
    assert result["rejected"]["occluded"] >= 1


def test_a_fully_visible_target_next_to_an_occluder_is_kept():
    occluder = {
        "vertices": [
            [200.0, -400.0, -500.0], [600.0, -400.0, -500.0],
            [600.0, 400.0, -500.0], [200.0, 400.0, -500.0],
        ],
        "triangles": [[0, 1, 2], [0, 2, 3]],
    }
    markers = {"ids": ["m0"], "positions": [[0.0, 0.0, -1000.0]], "diameter_mm": 12.0}
    camera = _camera([0.0, 0.0, 0.0])
    result = _detect(markers, [camera, camera], occluder=occluder)
    assert [item["id"] for item in result["left"]] == ["m0"]
    assert result["left"][0]["visible_fraction"] == 1.0
    assert result["rejected"]["occluded"] == 0


def test_occluder_can_be_a_list_of_meshes():
    plane = {
        "vertices": [
            [-400.0, -400.0, -500.0], [400.0, -400.0, -500.0],
            [400.0, 400.0, -500.0], [-400.0, 400.0, -500.0],
        ],
        "triangles": [[0, 1, 2], [0, 2, 3]],
    }
    markers = {"ids": ["m0"], "positions": [[0.0, 0.0, -1000.0]], "diameter_mm": 12.0}
    camera = _camera([0.0, 0.0, 0.0])
    result = _detect(markers, [camera], occluder=[{}, plane])
    assert result["left"] == []
    assert result["rejected"]["occluded"] >= 1


def test_matched_requires_both_eyes_to_pass_the_quality_gates():
    # Target faces +Z, so both eyes see it within ~19 deg and the blob is
    # ~13 px: it must be reported by both and counted once.
    markers = {
        "ids": ["m0"],
        "positions": [[0.0, 0.0, -1500.0]],
        "normals": [[0.0, 0.0, 1.0]],
        "diameter_mm": 12.0,
    }
    left = _camera([-500.0, 0.0, 0.0])
    right = _camera([500.0, 0.0, 0.0])
    result = _detect(markers, [left, right])
    assert result["matched"] == ["m0"]
    assert result["left_only"] == [] and result["right_only"] == []
    for side in ("left", "right"):
        item = result[side][0]
        assert item["quality"] >= 0.5
        assert 0.05 < item["ellipse_ratio"] <= 1.0


def test_a_one_eyed_target_only_appears_on_that_side():
    # Facing the left eye head-on; the right eye sees it at ~72 deg (a sliver)
    # and off to the side, so it can never be "matched".
    markers = {
        "ids": ["m0"],
        "positions": [[-300.0, 0.0, -900.0]],
        "normals": [[-0.3162, 0.0, 0.9487]],
        "diameter_mm": 12.0,
    }
    left = _camera([-600.0, 0.0, 0.0])
    right = _camera([900.0, 0.0, 0.0])
    result = _detect(markers, [left, right])
    assert [item["id"] for item in result["left"]] == ["m0"]
    assert result["right"] == []
    assert result["matched"] == []
    assert result["left_only"] == ["m0"]


def test_a_legacy_payload_without_normals_still_detects():
    markers = {"ids": ["m0", "m1"], "positions": [[0.0, 0.0, -900.0], [60.0, 0.0, -900.0]]}
    camera = _camera([0.0, 0.0, 0.0])
    result = _detect(markers, [camera, camera])
    assert [item["id"] for item in result["left"]] == ["m0", "m1"]
    assert result["matched"] == ["m0", "m1"]
    for item in result["left"]:
        # Missing normals means "assume the target faces the camera", but the
        # shape/quality fields are still published for the HUD and overlay.
        assert item["ellipse_ratio"] == 1.0
        assert item["quality"] > 0.0


def test_rejected_classes_are_counted_separately():
    markers = {
        "ids": ["flat", "small", "far", "ok"],
        "positions": [
            [0.0, 0.0, -1000.0],
            [0.0, 0.0, -6500.0],
            [0.0, 0.0, 12000.0],
            [0.0, 0.0, -1200.0],
        ],
        "normals": [
            # 65 deg off the line of sight -> flat blob.
            [0.9063, 0.0, 0.4226],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        "diameter_mm": 12.0,
    }
    camera = _camera([0.0, 0.0, 0.0])
    result = _detect(markers, [camera])
    assert [item["id"] for item in result["left"]] == ["ok"]
    assert result["rejected"]["flat"] == 1
    assert result["rejected"]["small"] == 1
    assert result["rejected"]["hidden"] == 1


def test_overlay_draws_a_flattened_ellipse_instead_of_a_circle():
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    point = {
        "x": 100.0, "y": 100.0, "radius": 40.0,
        "ellipse_ratio": 0.25, "angle_deg": 0.0,
    }
    rendered = camera_sim.overlay_markers(
        image, [point], show_ids=False, show_markers=True
    )
    assert rendered is not None
    ink = rendered.reshape(-1, 3).sum(axis=1) > 0
    canvas = ink.reshape(200, 200)
    # Major axis is horizontal (radius 40), minor is 10: ink at (60,100) and
    # (140,100), nothing at (100,80) or (100,120).
    assert canvas[95:105, 55:66].any()
    assert canvas[95:105, 135:146].any()
    assert not canvas[70:80, 95:105].any()
    assert not canvas[120:130, 95:105].any()


def test_pair_overlay_passes_the_ellipse_shape_through():
    layout = {"offsets": [0, 0], "side_scales": [1.0, 1.0], "height": 400}
    fit = pair_zoom.fit_layout(640, 400, 720, 400)
    points = pair_zoom.overlay_points(
        [{"id": "m0", "u": 320.0, "v": 200.0, "diameter_px": 24.0,
          "ellipse_ratio": 0.4, "angle_deg": 12.0, "quality": 0.8}],
        ["m0"], layout, fit, "left", 1.0, 0.0, 0.0,
    )
    assert len(points) == 1
    assert abs(points[0]["ellipse_ratio"] - 0.4) < 1e-9
    assert abs(points[0]["angle_deg"] - 12.0) < 1e-9
    assert abs(points[0]["quality"] - 0.8) < 1e-9
