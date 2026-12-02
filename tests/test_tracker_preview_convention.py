"""Tracker camera convention boundary: kernel +Z vs renderer -Z.

The visibility checker accepts a marker when its camera-local Z is positive;
every Open3D/DearPyGui preview looks down local -Z. Publishing the two poses
under different keys is what keeps the same piece of hardware looking at the
workcell in both places without mixing conventions.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inspect_studio import scenario  # noqa: E402
from inspect_studio.config import load_config  # noqa: E402
from sim import camera_sim, sensor_views  # noqa: E402


def _shipped_scenario():
    return scenario.build_scenario(load_config())


def test_tracker_cameras_publish_a_separate_preview_pose():
    dataset = _shipped_scenario().dataset
    cameras = dataset.get("cameras") or []
    assert len(cameras) == 2
    flip = np.diag([-1.0, 1.0, -1.0])
    for camera in cameras:
        kernel_q = np.asarray(camera["quaternion_wxyz"], dtype=float)
        preview_q = np.asarray(camera["preview_quaternion_wxyz"], dtype=float)
        assert np.isclose(np.linalg.norm(kernel_q), 1.0)
        assert np.isclose(np.linalg.norm(preview_q), 1.0)
        kernel_r = sensor_views.quaternion_to_matrix(kernel_q.tolist())
        preview_r = sensor_views.quaternion_to_matrix(preview_q.tolist())
        assert np.allclose(preview_r, kernel_r @ flip, atol=1e-9), (
            "preview pose must be the kernel pose rotated 180 deg about local Y"
        )


def test_preview_pose_sees_the_cage_while_the_kernel_pose_does_not():
    """Numerical guard for the all-black Tracker feeds.

    Before the boundary field existed the renderer consumed the +Z quaternion
    directly and projected zero markers in both feeds, which looked like an
    unlit camera. Using the preview pose restores detections.
    """
    scenario_obj = _shipped_scenario()
    dataset = scenario_obj.dataset
    cameras = dataset.get("cameras") or []
    markers = dataset.get("markers") or {}
    if len(cameras) < 2 or not markers.get("positions"):
        pytest.skip("shipped scenario has no stereo Tracker dataset")

    positions = np.asarray(markers["positions"], dtype=float).reshape(-1, 3)
    # Place cage-local markers on the first station's sensor frame.
    pose = scenario_obj.candidate_poses[0]
    rotation = np.asarray(pose.rotation_matrix, dtype=float).reshape(3, 3)
    translation = np.asarray(pose.position, dtype=float).reshape(3)
    world = (positions @ rotation.T + translation).tolist()
    marker_set = {
        "ids": markers["ids"],
        "positions": world,
        "diameter_mm": markers.get("diameter_mm", 8.0),
    }

    def detected(quaternion_key):
        pair = []
        for camera in cameras[:2]:
            item = dict(camera)
            item["quaternion_wxyz"] = camera[quaternion_key]
            pair.append(item)
        result = camera_sim.stereo_detections(pair, marker_set, None, 640, 400)
        return len(result["left"]), len(result["right"]), len(result["matched"])

    kernel = detected("quaternion_wxyz")
    preview = detected("preview_quaternion_wxyz")
    assert kernel[2] == 0, "the +Z kernel pose must not be consumed by the renderer"
    assert preview[0] > 0 and preview[1] > 0 and preview[2] > 0, (
        f"preview pose must see both feeds, got {preview}"
    )


def test_stereo_bar_is_perpendicular_to_the_optical_axes():
    """The crossbar must not be aimed along the camera axes.

    With the baseline on X the two lens barrels looked one inward and one
    outward ("shun-guai"): the optical axes were only 26/39 degrees off the
    bar, so the housings never read as a real stereo bar.  Shipping the
    baseline on Y keeps both barrels across the workcell and pointing down at
    it, without changing visibility or coverage.
    """
    cameras = _shipped_scenario().dataset.get("cameras") or []
    assert len(cameras) == 2
    positions = [
        np.asarray(camera["position_mm"], dtype=float).reshape(3) for camera in cameras
    ]
    bar = positions[1] - positions[0]
    bar /= np.linalg.norm(bar)
    axes = []
    for camera in cameras:
        rotation = sensor_views.quaternion_to_matrix(camera["quaternion_wxyz"])
        axes.append(rotation[:, 2])  # kernel +Z optical axis
    for axis in axes:
        alignment = abs(float(np.dot(axis, bar)))
        assert alignment < 0.5, (
            f"optical axis must be mostly across the bar, dot={alignment:.3f}"
        )
    # Both barrels still converge on roughly the same workcell direction.
    assert float(np.dot(axes[0], axes[1])) > 0.8
