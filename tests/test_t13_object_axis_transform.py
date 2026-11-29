# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T13 A: rigid algebra for workpiece-side axes (A2 / A3.6)."""

from __future__ import annotations

import math

import numpy as np
import pytest

import inspect_core as core

from inspect_studio.config import load_config
from inspect_studio.scenario import build_scenario, probe_kernel_params

CONFIGS = "configs"


def _axis(pivot=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0),
          kind=None, low=0.0, high=math.tau) -> core.ExternalAxisSpec:
    axis = core.ExternalAxisSpec()
    axis.id = "table"
    axis.kind = kind or core.AxisKind.ROTATIONAL
    axis.limit_min = low
    axis.limit_max = high
    axis.enabled = True
    axis.carried_object = True
    axis.has_mount_pose = True
    pose = core.Pose()
    pose.position = np.asarray(pivot, dtype=float)
    pose.orientation = np.asarray(quat, dtype=float)
    axis.mount_pose = pose
    return axis


def _matrix(transform: np.ndarray) -> np.ndarray:
    return np.asarray(transform, dtype=float)


def test_identity_at_zero():
    identity = _matrix(core.workpiece_object_transform([], []))
    np.testing.assert_allclose(identity, np.eye(4), atol=1e-12)
    axis = _axis(pivot=(320.0, -130.0, 40.0))
    zero = _matrix(core.workpiece_object_transform([axis], [0.0]))
    np.testing.assert_allclose(zero, np.eye(4), atol=1e-12)


def test_rotation_about_pivot():
    pivot = np.array([320.0, -130.0, 40.0])
    point = np.array([420.0, -130.0, 40.0])
    axis = _axis(pivot=tuple(pivot))
    transform = _matrix(core.workpiece_object_transform([axis], [math.pi / 2]))
    expected = pivot + np.array([0.0, 100.0, 0.0])
    actual = transform[:3, :3] @ point + transform[:3, 3]
    np.testing.assert_allclose(actual, expected, atol=1e-9)


def test_pure_translation_axis():
    # 90 deg mount rotation turns the axis-local +X motion into world +Y.
    axis = _axis(
        quat=(math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)),
        kind=core.AxisKind.LINEAR,
        high=200.0,
    )
    transform = _matrix(core.workpiece_object_transform([axis], [100.0]))
    np.testing.assert_allclose(transform[:3, 3], [0.0, 100.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(transform[:3, :3], np.eye(3), atol=1e-12)


def test_normal_transform_is_unit():
    axis = _axis(pivot=(10.0, 20.0, 30.0), quat=(math.sqrt(0.5), 0, 0, math.sqrt(0.5)))
    transform = _matrix(core.workpiece_object_transform([axis], [1.0]))
    normal = np.array([0.0, 0.0, 1.0])
    rotated = transform[:3, :3] @ normal
    rotated /= np.linalg.norm(rotated)
    assert abs(float(np.linalg.norm(rotated)) - 1.0) < 1e-12
    target = core.DetectionTarget()
    target.samples.positions = [[1.0, 2.0, 3.0]]
    target.samples.normals = [[0.0, 0.0, 1.0]]
    target.samples.weights = [1.0]
    target.samples.ids = ["p0"]
    moved = core.transform_detection_targets([target], transform)
    np.testing.assert_allclose(np.linalg.norm(moved[0].samples.normals[0]), 1.0, atol=1e-12)


def test_multi_axis_order():
    first = _axis(pivot=(0.0, 0.0, 0.0))
    second = _axis(pivot=(100.0, 0.0, 0.0))
    forward = _matrix(core.workpiece_object_transform([first, second], [0.5, 0.3]))
    reverse = _matrix(core.workpiece_object_transform([second, first], [0.3, 0.5]))
    r_first = np.array([
        [math.cos(0.5), -math.sin(0.5), 0.0],
        [math.sin(0.5), math.cos(0.5), 0.0],
        [0.0, 0.0, 1.0],
    ])
    r_second = np.array([
        [math.cos(0.3), -math.sin(0.3), 0.0],
        [math.sin(0.3), math.cos(0.3), 0.0],
        [0.0, 0.0, 1.0],
    ])
    identity = np.eye(4)
    first_homogeneous = identity.copy()
    first_homogeneous[:3, :3] = r_first
    pivot = identity.copy()
    pivot[:3, 3] = [100.0, 0.0, 0.0]
    second_homogeneous = identity.copy()
    second_homogeneous[:3, :3] = r_second
    expected = (
        first_homogeneous
        @ pivot @ second_homogeneous @ np.linalg.inv(pivot)
    )
    np.testing.assert_allclose(forward, expected, atol=1e-9)
    assert not np.allclose(forward, reverse, atol=1e-9)


def test_scene_copy_preserves_obstacles_and_markers():
    scenario = build_scenario(load_config(CONFIGS))
    scene = scenario.scene
    result = core.transform_scene_workpiece(scene, np.eye(4))
    assert [m.id for m in result.obstacles] == [m.id for m in scene.obstacles]
    assert [list(m.vertices) for m in result.obstacles] == [
        list(m.vertices) for m in scene.obstacles
    ]
    assert list(result.ball_cage_markers.ids) == list(scene.ball_cage_markers.ids)
    assert [camera.id for camera in result.cameras] == [
        camera.id for camera in scene.cameras
    ]
    assert result.active_fidelity.level == scene.active_fidelity.level
    assert result.robot.model_name == scene.robot.model_name
    assert len(result.axes) == len(scene.axes)


def test_targets_transform_preserves_ids_weights_order():
    target = core.DetectionTarget()
    target.id = "face"
    target.samples.positions = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    target.samples.normals = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
    target.samples.weights = [0.3, 0.7]
    target.samples.ids = ["a", "b"]
    transform = np.eye(4)
    transform[:3, 3] = [10.0, 20.0, 30.0]
    moved = core.transform_detection_targets([target], transform)[0]
    assert moved.id == target.id
    assert list(moved.samples.ids) == ["a", "b"]
    assert list(moved.samples.weights) == [0.3, 0.7]
    assert moved.kind == target.kind
    np.testing.assert_allclose(moved.samples.positions[0], [11.0, 22.0, 33.0])


def test_probes_are_consistent_after_fix():
    params = probe_kernel_params(load_config(CONFIGS))
    assert params.is_consistent() is True
    assert params.thresholds == [0.6]
