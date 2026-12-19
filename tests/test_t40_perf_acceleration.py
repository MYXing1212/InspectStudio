# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T40 -- execution-efficiency round: accelerated paths stay numerically honest.

The round replaces the hottest Python loops with compiled / vectorised paths:

* preview depth rasterisation and scan-coverage occlusion use Open3D's Embree
  raycasting (``RaycastingScene``), with the original NumPy rasterisers kept
  as fallbacks;
* the scanner point-cloud sampler batches its RNG draws and the point-cloud
  preview splats its points with NumPy instead of Python loops;
* the depth colormap evaluates its piecewise ramp without per-stop masks;
* the workstation pose helper and preview downscale skip per-row Python
  loops / expensive resampling filters.

Every test here pins the *result*: accelerated output must match the legacy
reference to the same pixel or the documented tolerance.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from sim import camera_sim, scan_coverage, sensor_views, studio_gui

ROOT = Path(__file__).resolve().parents[1]
import studio_source_helper  # noqa: E402

GUI_SRC = studio_source_helper.studio_source()  # studio_gui.py + its mixins


# ---------------------------------------------------------------------------
# camera_sim: depth colormap + raycast depth buffer
# ---------------------------------------------------------------------------
def _legacy_colormap(depth: np.ndarray, lo: float, hi: float) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    result = np.zeros(depth.shape + (3,), dtype=np.uint8)
    result[:] = (8, 12, 20)
    finite = np.isfinite(depth) & (depth > 1.0)
    if not np.any(finite):
        return result
    t = np.clip(
        (depth - np.float32(lo)) / np.float32(hi - lo), np.float32(0.0), np.float32(1.0)
    )
    ramp = np.zeros(depth.shape + (3,), dtype=np.float32)
    stops = camera_sim._DEPTH_STOPS
    for (start, c0), (end, c1) in zip(stops[:-1], stops[1:]):
        segment = (t >= np.float32(start)) & (t <= np.float32(end))
        ratio = np.clip(
            (t - np.float32(start)) / np.float32(end - start), np.float32(0.0), np.float32(1.0)
        )
        colour = (
            np.asarray(c0, dtype=np.float32) * (1.0 - ratio)[..., None]
            + np.asarray(c1, dtype=np.float32) * ratio[..., None]
        )
        ramp[segment] = colour[segment]
    result[finite] = np.clip(ramp[finite], 0.0, 255.0).astype(np.uint8)
    return result


def test_depth_colormap_vectorised_ramp_matches_the_stop_by_stop_reference():
    rng = np.random.default_rng(7)
    depth = rng.uniform(300.0, 700.0, size=(60, 80)).astype(np.float32)
    depth[depth < 320.0] = 0.0
    depth[0, :5] = np.nan
    fast = camera_sim.depth_colormap(depth, near_mm=350.0, far_mm=650.0)
    reference = _legacy_colormap(depth, 350.0, 650.0)
    # The LUT quantises the ramp; 16 k steps keep every channel within one
    # 8-bit code of the stop-by-stop float ramp, and invalid pixels identical.
    diff = np.abs(fast.astype(int) - reference.astype(int))
    assert int(diff.max()) <= 1
    invalid = ~(np.isfinite(depth) & (depth > 1.0))
    assert np.array_equal(fast[invalid], reference[invalid])
    # Stop colours land on the ramp knots (one code of LUT quantisation).
    knots = np.array([[350.0, 400.0, 450.0, 500.0, 550.0]], dtype=np.float32)
    image = camera_sim.depth_colormap(knots, near_mm=350.0, far_mm=550.0)
    for index, (_position, colour) in enumerate(camera_sim._DEPTH_STOPS):
        got = tuple(int(v) for v in image[0, index])
        assert all(abs(a - b) <= 1 for a, b in zip(got, colour))
    # Values outside the window clamp to the end knots.
    clamped = camera_sim.depth_colormap(
        np.array([[100.0, 900.0]], dtype=np.float32), near_mm=350.0, far_mm=550.0
    )
    for got, colour in (
        (tuple(int(v) for v in clamped[0, 0]), camera_sim._DEPTH_STOPS[0][1]),
        (tuple(int(v) for v in clamped[0, 1]), camera_sim._DEPTH_STOPS[-1][1]),
    ):
        assert all(abs(a - b) <= 1 for a, b in zip(got, colour))
    # All-invalid depth stays the baseline colour.
    empty = camera_sim.depth_colormap(np.zeros((8, 8), dtype=np.float32))
    assert np.all(empty == np.array([8, 12, 20], dtype=np.uint8))


def test_depth_from_geometry_raycast_matches_the_numpy_rasteriser(monkeypatch):
    from sim import camera_sim

    pose = {"position_mm": [0.0, 0.0, 1000.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
    workpiece = {
        "vertices": [
            [-100.0, -100.0, 0.0],
            [100.0, -100.0, 0.0],
            [0.0, 100.0, 0.0],
            [-20.0, -20.0, 120.0],
            [30.0, -20.0, 120.0],
            [0.0, 40.0, 120.0],
        ],
        "triangles": [[0, 1, 2], [3, 4, 5]],
    }
    markers = {"ids": ["m0"], "positions": [[0.0, 0.0, 0.0]], "diameter_mm": 8.0}
    vertices = np.asarray(workpiece["vertices"], dtype=float)
    triangles = np.asarray(workpiece["triangles"], dtype=int)
    raycast = camera_sim._raycast_depth_triangles(vertices, triangles, pose, 60.0, 320, 200)
    fallback = camera_sim._rasterise_depth_numpy(vertices, triangles, pose, 60.0, 320, 200)
    assert raycast is not None
    covered_ray = raycast > 0
    covered_np = fallback > 0
    assert int(np.count_nonzero(covered_ray)) == int(np.count_nonzero(covered_np))
    assert np.array_equal(covered_ray, covered_np)
    assert float(np.abs(raycast[covered_ray] - fallback[covered_np]).max()) < 0.01

    full = camera_sim.depth_from_geometry(workpiece, markers, pose, 60.0, 320, 200)
    assert full.shape == (200, 320)
    assert full[110, 160] == pytest.approx(1000.0)

    monkeypatch.setattr(camera_sim, "_import_raycast", lambda: None)
    cpu_only = camera_sim.depth_from_geometry(workpiece, markers, pose, 60.0, 320, 200)
    valid = full > 0
    assert np.array_equal(valid, cpu_only > 0)
    assert float(np.abs(full[valid] - cpu_only[valid]).max()) < 0.01


# ---------------------------------------------------------------------------
# sensor_views: batched point-cloud sampling and vectorised splat
# ---------------------------------------------------------------------------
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


def _legacy_pointcloud(pose, workpiece, max_points=4000, depth_min=350.0, depth_max=650.0, seed=42):
    value_v = workpiece.get("vertices")
    value_t = workpiece.get("triangles")
    vertices = np.zeros((0, 3)) if value_v is None else np.asarray(value_v, dtype=float).reshape(-1, 3)
    triangles = np.zeros((0, 3), dtype=int) if value_t is None else np.asarray(value_t, dtype=int).reshape(-1, 3)
    rng = np.random.default_rng(int(seed))
    per = max(1, int(max_points) // max(1, len(triangles)))
    samples = []
    for tri in triangles:
        ids = [int(v) for v in tri]
        if any(v < 0 or v >= len(vertices) for v in ids):
            continue
        a, b, c = [vertices[v] for v in ids]
        r1 = rng.random(per)
        r2 = rng.random(per)
        s = np.sqrt(r1)
        samples.append(
            (1.0 - s)[:, None] * a[None, :]
            + (s * (1.0 - r2))[:, None] * b[None, :]
            + (s * r2)[:, None] * c[None, :]
        )
    points = np.concatenate(samples, axis=0)
    origin = np.asarray(pose["position_mm"], dtype=float)
    rotation = sensor_views.quaternion_to_matrix(pose["quaternion_wxyz"])
    camera = (points - origin) @ rotation
    depth = -camera[:, 2]
    keep = (depth > depth_min) & (depth < depth_max)
    half = math.tan(math.radians(60.0) * 0.5)
    keep &= np.maximum(np.abs(camera[:, 0]), np.abs(camera[:, 1])) <= half * np.maximum(depth, 1e-6)
    points, depth = points[keep], depth[keep]
    colours = np.zeros((len(points), 3), dtype=np.float32)
    if len(points):
        ramp = np.clip((depth - depth_min) / max(1.0, depth_max - depth_min), 0.0, 1.0)
        colours[:, 0] = 0.15 + 0.85 * ramp
        colours[:, 1] = 0.85 - 0.35 * ramp
        colours[:, 2] = 0.95 - 0.75 * ramp
    return points, colours


def test_scanner_pointcloud_batched_rng_is_bit_identical_to_per_triangle_loop():
    fast_points, fast_colours = sensor_views.scanner_pointcloud(POSE, WORKPIECE, max_points=400)
    legacy_points, legacy_colours = _legacy_pointcloud(POSE, WORKPIECE, max_points=400)
    assert np.array_equal(fast_points, legacy_points)
    assert np.array_equal(fast_colours, legacy_colours)
    # Out-of-range triangle rows are skipped without consuming RNG draws, so
    # the remaining triangles still sample exactly like the legacy loop.
    broken = {
        "vertices": WORKPIECE["vertices"],
        "traces": None,
        "triangles": [[0, 1, 2], [0, 1, 99], [0, 2, 3]],
    }
    points_bad, _ = sensor_views.scanner_pointcloud(POSE, broken, max_points=400)
    points_ref, _ = _legacy_pointcloud(POSE, broken, max_points=400)
    assert np.array_equal(points_bad, points_ref)
    # NumPy-array geometry is accepted (the old code choked on `or []`).
    as_arrays = {
        "vertices": np.asarray(WORKPIECE["vertices"], dtype=float),
        "triangles": np.asarray(WORKPIECE["triangles"], dtype=int),
    }
    points_arr, colours_arr = sensor_views.scanner_pointcloud(POSE, as_arrays, max_points=400)
    assert np.array_equal(points_arr, fast_points)
    assert np.array_equal(colours_arr, fast_colours)


def _legacy_render_pointcloud(points, colours, pose, width=640, height=400):
    image = sensor_views._blank_image(width, height)
    if len(points) == 0:
        sensor_views._draw_text(image, "视场内无点云", 12, 12, (255, 128, 128))
        return image
    u, v, depth = sensor_views.project_points(
        points, pose["position_mm"], pose["quaternion_wxyz"], 60.0, width, height
    )
    inside = (depth > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    indices = np.flatnonzero(inside)
    order = indices[np.argsort(depth[indices])[::-1]]
    for index in order:
        colour = colours[index] if index < len(colours) else np.array([0.8, 0.8, 0.8])
        pixel = (int(round(u[index])), int(round(v[index])))
        radius = 1 if depth[index] > 500.0 else 2
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                x, y = pixel[0] + dx, pixel[1] + dy
                if 0 <= x < width and 0 <= y < height:
                    image[y, x] = (
                        int(255 * float(np.clip(colour[0], 0.0, 1.0))),
                        int(255 * float(np.clip(colour[1], 0.0, 1.0))),
                        int(255 * float(np.clip(colour[2], 0.0, 1.0))),
                    )
    sensor_views._draw_text(image, f"扫描点云  {len(indices)}", 10, 10, (220, 232, 248))
    return image


def test_render_pointcloud_image_vectorised_splat_is_pixel_identical():
    rng = np.random.default_rng(11)
    # Mix near (<=500 mm, 5x5 stamp) and far (>500 mm, 3x3 stamp) points so the
    # two painter blocks and their overlap are exercised.
    points = np.column_stack(
        [
            rng.uniform(-60.0, 160.0, size=420),
            rng.uniform(-60.0, 160.0, size=420),
            rng.uniform(-160.0, 260.0, size=420),
        ]
    )
    colours = rng.random((420, 3)).astype(np.float32)
    fast = sensor_views.render_pointcloud_image(points, colours, pose=POSE)
    legacy = _legacy_render_pointcloud(points, colours, POSE)
    assert np.array_equal(fast, legacy)
    # Points past the end of the colour array fall back to light grey.
    short = sensor_views.render_pointcloud_image(points, colours[:50], pose=POSE)
    legacy_short = _legacy_render_pointcloud(points, colours[:50], POSE)
    assert np.array_equal(short, legacy_short)
    assert np.any(np.all(short == np.array([204, 204, 204], dtype=np.uint8), axis=2))


# ---------------------------------------------------------------------------
# scan_coverage: Embree occlusion buffer with NumPy fallback
# ---------------------------------------------------------------------------
def _legacy_raster(geometry_list, pose, sensor, width=scan_coverage.DEPTH_WIDTH, height=scan_coverage.DEPTH_HEIGHT):
    nearest = np.full((height, width), np.inf, dtype=np.float32)
    fx, fy, cx, cy = sensor.intrinsics(width, height)
    matrix = np.asarray(pose, dtype=float).reshape(4, 4)
    rotation, origin = matrix[:3, :3], matrix[:3, 3]
    for vertices, triangles in geometry_list:
        verts = scan_coverage._as_vertices(vertices)
        tris = scan_coverage._as_triangles(triangles)
        if len(verts) == 0 or len(tris) == 0:
            continue
        camera = (verts - origin) @ rotation
        depth = camera[:, 2]
        safe = np.where(np.abs(depth) > 1e-9, depth, 1e-9)
        u = cx + fx * camera[:, 0] / safe
        v = cy - fy * camera[:, 1] / safe
        for tri in tris:
            ids = (int(tri[0]), int(tri[1]), int(tri[2]))
            if min(ids) < 0 or max(ids) >= len(verts):
                continue
            if depth[ids[0]] <= 1.0 or depth[ids[1]] <= 1.0 or depth[ids[2]] <= 1.0:
                continue
            p0 = (float(u[ids[0]]), float(v[ids[0]]))
            p1 = (float(u[ids[1]]), float(v[ids[1]]))
            p2 = (float(u[ids[2]]), float(v[ids[2]]))
            x0 = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))))
            x1 = min(width - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))))
            y0 = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))))
            y1 = min(height - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))))
            if x1 < x0 or y1 < y0:
                continue
            xs, ys = np.meshgrid(
                np.arange(x0, x1 + 1, dtype=np.float32) + 0.5,
                np.arange(y0, y1 + 1, dtype=np.float32) + 0.5,
            )
            area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
            if abs(area) < 1e-9:
                continue
            sign = 1.0 if area > 0.0 else -1.0

            def edge(a, b):
                return (b[0] - a[0]) * (ys - a[1]) - (b[1] - a[1]) * (xs - a[0])

            e0, e1, e2 = edge(p0, p1), edge(p1, p2), edge(p2, p0)
            inside = (sign * e0 >= 0) & (sign * e1 >= 0) & (sign * e2 >= 0)
            if not np.any(inside):
                continue
            w0 = sign * e1 / abs(area)
            w1 = sign * e2 / abs(area)
            w2 = sign * e0 / abs(area)
            corners = np.array([depth[ids[0]], depth[ids[1]], depth[ids[2]]])
            inv_depth = 1.0 / np.maximum(corners, 1e-6)
            interpolated = (
                1.0 / np.maximum(w0 * inv_depth[0] + w1 * inv_depth[1] + w2 * inv_depth[2], 1e-9)
            ).astype(np.float32)
            block = nearest[y0 : y1 + 1, x0 : x1 + 1]
            np.minimum(block, np.where(inside, interpolated, np.inf), out=block)
    buffer = np.zeros((height, width), dtype=np.float32)
    valid = np.isfinite(nearest)
    buffer[valid] = nearest[valid]
    return buffer


SENSOR = scan_coverage.SensorGeometry(
    fov_width_deg=40.0,
    fov_height_deg=30.0,
    working_distance_mm=400.0,
    dof_min_mm=200.0,
    dof_max_mm=800.0,
)


def _look_down(distance: float = 400.0) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = np.diag([1.0, -1.0, -1.0])
    matrix[:3, 3] = [0.0, 0.0, distance]
    return matrix


def test_rasterise_depth_raycast_matches_the_edge_function_reference(monkeypatch):
    face = {
        "vertices": [[-80.0, -50.0, 0.0], [80.0, -50.0, 0.0], [0.0, 70.0, 0.0]],
        "triangles": [[0, 1, 2]],
    }
    raised = {
        "vertices": [[-10.0, -10.0, 60.0], [20.0, -10.0, 60.0], [0.0, 25.0, 60.0]],
        "triangles": [[0, 1, 2]],
    }
    layers = [
        (face["vertices"], face["triangles"]),
        (raised["vertices"], raised["triangles"]),
    ]
    pose = _look_down(400.0)
    # Clear the scene cache so this geometry is actually built.
    scan_coverage._RAYCAST_SCENE["key"] = None
    scan_coverage._RAYCAST_SCENE["scene"] = None
    fast = scan_coverage.rasterise_depth(layers, pose, SENSOR, 120, 80)
    legacy = _legacy_raster(layers, pose, SENSOR, 120, 80)
    covered_fast = fast > 0
    covered_legacy = legacy > 0
    assert np.array_equal(covered_fast, covered_legacy)
    assert float(np.abs(fast[covered_fast] - legacy[covered_legacy]).max()) < 0.02
    # The raised triangle occludes the face behind it (nearer depth wins).
    middle = fast[40, 60]
    assert 0.0 < middle < 399.0

    # Forced fallback path must reproduce the NumPy buffer exactly.
    monkeypatch.setattr(scan_coverage, "_import_raycast", lambda: None)
    fallback = scan_coverage.rasterise_depth(layers, pose, SENSOR, 120, 80)
    assert np.array_equal(fallback, legacy)


def test_rasterise_depth_falls_back_when_geometry_touches_the_near_plane(monkeypatch):
    straddling = {
        "vertices": [[-50.0, -50.0, 400.0], [50.0, -50.0, 0.0], [0.0, 50.0, 0.0]],
        "triangles": [[0, 1, 2]],
    }
    pose = _look_down(400.0)
    layers = [(straddling["vertices"], straddling["triangles"])]
    assert scan_coverage._raycast_depth(
        layers, pose, *SENSOR.intrinsics(80, 60), 80, 60
    ) is None
    result = scan_coverage.rasterise_depth(layers, pose, SENSOR, 80, 60)
    assert np.array_equal(
        result, _legacy_raster(layers, pose, SENSOR, 80, 60)
    )


# ---------------------------------------------------------------------------
# studio_gui: vectorised pose transform and cheaper preview downscale
# ---------------------------------------------------------------------------
def test_rotate_surface_points_returns_float_lists_for_identity_and_pose():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._workpiece_transform = lambda: np.eye(4)
    vertices = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    identity = ws._rotate_surface_points(vertices)
    assert identity == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert all(isinstance(row, list) for row in identity)
    assert isinstance(identity[0][0], float)

    transform = np.eye(4)
    transform[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    transform[:3, 3] = [10.0, 20.0, 30.0]
    ws._workpiece_transform = lambda: transform
    rotated = ws._rotate_surface_points(np.asarray(vertices, dtype=float))
    expected = (np.asarray(vertices, dtype=float) @ transform[:3, :3].T + transform[:3, 3]).tolist()
    assert rotated == expected
    assert all(isinstance(row, list) for row in rotated)


def test_preview_downscale_uses_a_cheap_box_filter_not_lanczos():
    body = GUI_SRC.split("def _render_camera_frame(", 1)[1].split("\n    def ", 1)[0]
    assert '"BOX"' in body
    assert "LANCZOS" not in body
