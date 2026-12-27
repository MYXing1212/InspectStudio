# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T74: mesh-derived surface coverage probes (auxiliary planning goals)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from inspect_studio.surface_probes import build_surface_probes  # noqa: E402


def _cube(size: float = 100.0):
    unit = np.array(
        [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # bottom (-Z)
            [4, 5, 6], [4, 6, 7],  # top (+Z)
            [0, 1, 5], [0, 5, 4],  # y = 0 (-Y)
            [1, 2, 6], [1, 6, 5],  # x = 1 (+X)
            [2, 3, 7], [2, 7, 6],  # y = 1 (+Y)
            [3, 0, 4], [3, 4, 7],  # x = 0 (-X)
        ],
        dtype=np.int64,
    )
    return unit * float(size), faces


def _top_targets():
    positions = [[50.0, 50.0, 100.0]]
    normals = [[0.0, 0.0, 1.0]]
    return positions, normals


def test_probes_stay_on_the_target_facing_face():
    vertices, faces = _cube()
    positions, normals = _top_targets()
    points, probe_normals = build_surface_probes(
        vertices, faces, positions, normals, max_points=12
    )
    assert len(points) == 12
    assert np.allclose(points[:, 2], 100.0)
    assert np.all(probe_normals[:, 2] > 0.5)
    assert np.allclose(np.linalg.norm(probe_normals, axis=1), 1.0)
    # Farthest-point sampling spreads the probes over the face.
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    assert float(distances.min()) > 15.0


def test_rim_probes_carry_welded_smoothed_normals():
    vertices, faces = _cube()
    positions, normals = _top_targets()
    points, probe_normals = build_surface_probes(
        vertices, faces, positions, normals, max_points=16
    )
    # Corner vertices are shared with the side faces after welding, so their
    # smoothed normal tilts away from the flat +Z face normal.
    assert float(probe_normals[:, 2].min()) < 0.95
    near_corner = (points[:, 0] < 5.0) & (points[:, 1] < 5.0)
    if bool(near_corner.any()):
        assert float(probe_normals[near_corner, 2].min()) < 0.95


def test_open_sheet_orientation_is_resolved_against_targets():
    vertices = np.array(
        [[0, 0, 0], [100, 0, 0], [100, 100, 0], [0, 100, 0]], dtype=float
    )
    faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)  # wound -Z
    positions = [[50.0, 50.0, 0.0]]
    normals = [[0.0, 0.0, 1.0]]
    points, probe_normals = build_surface_probes(
        vertices, faces, positions, normals, max_points=6
    )
    assert len(points) == 6
    assert np.allclose(points[:, 2], 0.0)
    assert np.all(probe_normals[:, 2] > 0.99)


def test_probe_sampling_is_deterministic():
    vertices, faces = _cube()
    positions, normals = _top_targets()
    first = build_surface_probes(vertices, faces, positions, normals, max_points=10)
    second = build_surface_probes(vertices, faces, positions, normals, max_points=10)
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])


def test_empty_or_degenerate_inputs_return_empty_probe_set():
    vertices, faces = _cube()
    positions, normals = _top_targets()
    for args in (
        (None, faces, positions, normals),
        (vertices, None, positions, normals),
        (vertices, faces, positions, None),
        (np.zeros((0, 3)), faces, positions, normals),
        (vertices, np.zeros((0, 3), dtype=int), positions, normals),
    ):
        points, probe_normals = build_surface_probes(*args, max_points=8)
        assert points.shape == (0, 3)
        assert probe_normals.shape == (0, 3)
    points, _ = build_surface_probes(vertices, faces, positions, normals, max_points=0)
    assert points.shape == (0, 3)
