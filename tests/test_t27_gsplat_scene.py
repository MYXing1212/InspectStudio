"""T27: 3D Gaussian Splatting scene, PLY I/O and rasteriser backends."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sim import camera_sim, gsplat_scene


def _plane(size: float = 200.0, steps: int = 8):
    xs = np.linspace(-size / 2, size / 2, steps)
    ys = np.linspace(-size / 2, size / 2, steps)
    grid = np.array([[x, y, 0.0] for y in ys for x in xs])
    triangles = []
    for row in range(steps - 1):
        for col in range(steps - 1):
            i = row * steps + col
            triangles.append([i, i + 1, i + steps])
            triangles.append([i + 1, i + steps + 1, i + steps])
    return grid, np.asarray(triangles, dtype=int)


def _splat():
    vertices, triangles = _plane()
    return gsplat_scene.splat_from_mesh(vertices, triangles, spacing_mm=25.0, seed=3)


def test_splat_from_mesh_is_a_valid_field():
    scene = _splat()
    assert len(scene) > 20
    assert np.all(scene.scales > 0.0)
    assert np.allclose(np.linalg.norm(scene.rotations, axis=1), 1.0)
    assert np.all((scene.opacities >= 0.0) & (scene.opacities <= 1.0))
    covariance = scene.covariances()
    assert covariance.shape == (len(scene), 3, 3)
    # A flattened surface Gaussian: the normal axis is the thin one.
    assert np.allclose(covariance[:, 2, 2], scene.scales[:, 2] ** 2, atol=1e-9)
    payload = scene.to_payload()
    assert payload["count"] == len(scene)
    assert len(payload["position_bounds_mm"]) == 2


def test_ply_round_trip_preserves_the_field(tmp_path):
    scene = _splat()
    path = str(tmp_path / "splat.ply")
    gsplat_scene.save_ply(scene, path)
    loaded = gsplat_scene.load_ply(path)
    assert len(loaded) == len(scene)
    assert np.allclose(loaded.positions, scene.positions, atol=1e-4)
    assert np.allclose(loaded.opacities, scene.opacities, atol=1e-3)
    assert np.allclose(loaded.colors, scene.colors, atol=1e-3)
    assert np.allclose(loaded.scales, scene.scales, rtol=1e-4)


def test_ply_reader_rejects_a_non_gaussian_mesh(tmp_path):
    path = tmp_path / "plain.ply"
    header = (
        "ply\nformat ascii 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "end_header\n0 0 0\n"
    )
    path.write_text(header, encoding="ascii")
    with pytest.raises(ValueError):
        gsplat_scene.load_ply(str(path))


def test_numpy_render_looks_at_the_scene():
    scene = _splat()
    camera = {
        "position_mm": [0.0, 0.0, 300.0],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "fov_deg": 60.0,
    }
    image = gsplat_scene.render(scene, camera, 160, 120, backend="numpy")
    assert image["backend"] == "numpy"
    assert image["rgb"].shape == (120, 160, 3)
    assert image["alpha"].shape == (120, 160)
    center = image["alpha"][55:65, 75:85]
    assert float(center.mean()) > 0.3, "the plane fills the middle of the frame"
    depth = image["depth_mm"][55:65, 75:85]
    assert abs(float(np.median(depth)) - 300.0) < 25.0
    # Camera behind the plane (looking away) sees nothing.
    behind = dict(camera, position_mm=[0.0, 0.0, -300.0])
    empty = gsplat_scene.render(scene, behind, 160, 120, backend="numpy")
    assert float(empty["alpha"].max()) == 0.0


def test_render_backend_dispatch_and_unknown_backend():
    scene = _splat()
    camera = {"position_mm": [0.0, 0.0, 300.0], "quaternion_wxyz": [1, 0, 0, 0], "fov_deg": 60}
    auto = gsplat_scene.render(scene, camera, 80, 60, backend="auto")
    assert auto["backend"] in ("numpy", "gsplat")
    with pytest.raises(ValueError):
        gsplat_scene.render(scene, camera, 80, 60, backend="magic")
    if not gsplat_scene.available_backends().get("gsplat"):
        with pytest.raises(gsplat_scene.GSplatUnavailable):
            gsplat_scene.render(scene, camera, 80, 60, backend="gsplat")


def test_backend_registry_reports_the_numpy_fallback():
    backends = gsplat_scene.available_backends()
    assert backends["numpy"] is True
    assert set(backends) == {"numpy", "gsplat"}
    assert gsplat_scene.active_backend() in ("numpy", "gsplat")


def test_rigid_transform_moves_points_and_keeps_shapes():
    scene = _splat()
    angle = math.radians(90.0)
    frame = np.eye(4)
    frame[:3, :3] = np.array([
        [math.cos(angle), -math.sin(angle), 0.0],
        [math.sin(angle), math.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])
    frame[:3, 3] = [10.0, 20.0, 30.0]
    moved = scene.transformed(frame)
    expected = scene.positions @ frame[:3, :3].T + frame[:3, 3]
    assert np.allclose(moved.positions, expected, atol=1e-6)
    assert np.allclose(moved.scales, scene.scales, atol=1e-9)
    assert np.allclose(np.linalg.det(moved.covariances()), np.linalg.det(scene.covariances()), atol=1e-6)


_GPU_BACKEND = gsplat_scene.available_backends().get("gsplat", False)


@pytest.mark.skipif(not _GPU_BACKEND, reason="gsplat CUDA backend not installed")
def test_gsplat_backend_renders_the_same_scene_on_cuda():
    """The upstream rasteriser must agree with the NumPy reference."""
    scene = _splat()
    camera = {
        "position_mm": [0.0, 0.0, 300.0],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "fov_deg": 60.0,
    }
    reference = gsplat_scene.render(scene, camera, 160, 120, backend="numpy")
    gpu = gsplat_scene.render(scene, camera, 160, 120, backend="gsplat")
    assert gpu["backend"] == "gsplat"
    assert gpu["rgb"].shape == reference["rgb"].shape
    assert float(gpu["alpha"][55:65, 75:85].mean()) > 0.3
    # The GPU path publishes alpha/colour only (gsplat's per-Gaussian depths are
    # not a pixel buffer); depth consumers stay on the NumPy backend.
    assert not np.any(gpu["depth_mm"])
    # Silhouette agreement: the alpha masks must overlap almost completely.
    a = reference["alpha"] > 0.2
    b = gpu["alpha"] > 0.2
    union = float(np.count_nonzero(a | b))
    assert union > 0
    assert float(np.count_nonzero(a & b)) / union > 0.9


@pytest.mark.skipif(not _GPU_BACKEND, reason="gsplat CUDA backend not installed")
def test_active_backend_switches_to_gsplat_when_cuda_is_present():
    assert gsplat_scene.active_backend() == "gsplat"


def test_camera_convention_matches_camera_sim():
    camera = {
        "position_mm": [100.0, -50.0, 400.0],
        "quaternion_wxyz": [0.9238795, 0.0, 0.3826834, 0.0],
        "fov_deg": 55.0,
    }
    rotation, translation = gsplat_scene.camera_view_matrix(camera)
    point = np.array([[12.0, 7.0, -30.0]])
    local = point @ rotation + translation
    u, v, depth = camera_sim.project_with_distortion(point, camera, 55.0, 640, 400)
    fx, fy, cx, cy = gsplat_scene._intrinsics(camera, 640, 400)
    assert abs(float(-local[0, 2]) - float(depth[0])) < 1e-6
    assert abs(float(cx + fx * local[0, 0] / -local[0, 2]) - float(u[0])) < 1e-3
    assert abs(float(cy - fy * local[0, 1] / -local[0, 2]) - float(v[0])) < 1e-3
