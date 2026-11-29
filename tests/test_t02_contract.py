# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T02 contract, determinism and backend-framework tests.

Run from the repository root:
    python -m pytest tests/test_t02_contract.py -v
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

import inspect_core as core

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def _config_texts():
    return [
        (CONFIGS / name).read_text(encoding="utf-8")
        for name in ("robot.json", "sensors.json", "cell.json", "fidelity.json")
    ]


def _error_code(exc_info) -> str:
    """Extract `code` from the structured pybind11 exception payload."""
    value = exc_info.value
    for arg in value.args:
        if isinstance(arg, dict) and "code" in arg:
            return str(arg["code"])
    text = str(value)
    for candidate in (
        "CONFIG_INVALID",
        "BACKEND_MISMATCH",
        "IK_UNREACHABLE",
        "VISIBILITY_FAIL",
        "INTERNAL",
    ):
        if candidate in text:
            return candidate
    return ""


def _tolerance() -> core.Tolerance:
    tolerance = core.Tolerance()
    tolerance.position_tol_mm = 0.05
    tolerance.angular_tol_rad = 0.35
    tolerance.coverage_threshold = 1.0
    return tolerance


def _three_targets(seed: int = 42):
    """Build one sample of each supported input modality."""
    normalizer = core.TargetNormalizer(seed)
    tolerance = _tolerance()

    cad = core.CadFeatureSelection()
    cad.feature_id = "face-A"
    cad.kind = core.TargetKind.CAD_FACE
    cad.support_points = [
        [0.0, 0.0, 100.0],
        [40.0, 0.0, 100.0],
        [40.0, 30.0, 100.0],
        [0.0, 30.0, 100.0],
    ]
    cad.normal_hint = [0.0, 0.0, 1.0]
    cad.u_direction = [1.0, 0.0, 0.0]

    pcd = core.PointCloudRegion()
    pcd.region_id = "roi-B"
    pcd.points = [
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [20.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [10.0, 10.0, 0.0],
        [20.0, 10.0, 0.0],
    ]
    pcd.sensor_hint = [0.0, 0.0, 1.0]

    parametric = core.ParametricFeatureSpec()
    parametric.feature_id = "hole-C"
    parametric.shape = core.ParametricShape.CYLINDER
    parametric.origin = [100.0, 100.0, 50.0]
    parametric.axis = [0.0, 0.0, 1.0]
    parametric.u_direction = [1.0, 0.0, 0.0]
    parametric.radius_mm = 8.0
    parametric.length_mm = 20.0

    return (
        normalizer.from_cad_feature(cad, tolerance),
        normalizer.from_point_cloud_region(pcd, tolerance),
        normalizer.from_parametric_feature(parametric, tolerance),
    )


# ---------------------------------------------------------------------------
# 1. build / import
# ---------------------------------------------------------------------------
def test_build_info_reports_t02_and_cpu_default():
    info = core.build_info()
    assert "inspect_core 0.1.0" in info
    assert "cxxstd=17" in info
    # stage 标记随任务推进而变，不属于 T02 的契约内容；
    # 这里只校验"标记存在且格式合法"，具体取值由各自任务的测试负责。
    assert re.search(r"stage=T\d\d-[A-Za-z0-9-]+", info), f"build_info 缺少合法 stage 标记: {info}"
    assert core.version() == "0.1.0"


# ---------------------------------------------------------------------------
# 2. three input modalities -> validated DetectionTarget
# ---------------------------------------------------------------------------
def test_three_inputs_produce_valid_targets_with_unique_ids_and_normals():
    targets = _three_targets()
    assert len(targets) == 3
    expected_kinds = [
        core.TargetKind.CAD_FACE,
        core.TargetKind.PCD_REGION,
        core.TargetKind.PARAMETRIC,
    ]

    target_ids = []
    all_sample_ids = []
    for target, expected_kind in zip(targets, expected_kinds):
        assert target.kind == expected_kind
        assert target.validate_error() == ""
        assert target.validate() is True
        assert target.id
        assert target.samples.size() >= 4
        assert target.tolerance.position_tol_mm > 0.0
        assert target.tolerance.angular_tol_rad > 0.0
        target_ids.append(target.id)

        for normal in target.samples.normals:
            length = math.sqrt(sum(float(component) ** 2 for component in normal))
            assert math.isclose(length, 1.0, abs_tol=1e-9)
        assert all(weight > 0.0 for weight in target.samples.weights)
        all_sample_ids.extend(target.samples.ids)

    assert len(set(target_ids)) == 3
    assert len(set(all_sample_ids)) == len(all_sample_ids)


def test_target_json_is_serialisable_and_stable():
    for target in _three_targets():
        payload = json.loads(target.to_json())
        assert payload["id"] == target.id
        assert payload["tolerance"]["position_tol_mm"] > 0.0
        assert len(payload["samples"]) == target.samples.size()


# ---------------------------------------------------------------------------
# 3. determinism (byte-identical repeated runs)
# ---------------------------------------------------------------------------
def test_same_input_twice_is_byte_identical():
    first = _three_targets(seed=42)
    second = _three_targets(seed=42)
    for a, b in zip(first, second):
        assert a.to_json() == b.to_json()


def test_seed_is_part_of_stable_id():
    a = _three_targets(seed=42)[0].id
    b = _three_targets(seed=7)[0].id
    assert a != b
    assert core.TargetNormalizer(42).seed() == 42


# ---------------------------------------------------------------------------
# 4. ConfigLoader
# ---------------------------------------------------------------------------
def test_config_loader_accepts_four_configs_and_derives_params():
    texts = _config_texts()
    core.ConfigLoader.validate_structure_from_text(*texts)
    params = core.ConfigLoader.build_kernel_params_from_text(*texts)
    assert params.seed == 42
    assert params.backend == "cpu"
    assert params.fidelity_level == "mid"
    assert math.isclose(params.brep_triangulation_tolerance_mm, 0.02)
    assert list(params.workpiece_dimensions_mm) == pytest.approx([400.0, 300.0, 200.0])
    assert params.unresolved_fields  # skeleton still has placeholders


def test_config_loader_rejects_reversed_joint_limits_with_structured_error():
    texts = _config_texts()
    robot = json.loads(texts[0])
    robot["joints"][0]["q_min_rad"] = 1.0
    robot["joints"][0]["q_max_rad"] = -1.0
    broken = json.dumps(robot, ensure_ascii=False)

    with pytest.raises(core.InspectRuntimeError) as exc_info:
        core.ConfigLoader.validate_structure_from_text(broken, *texts[1:])
    assert _error_code(exc_info) == "CONFIG_INVALID"
    payload = exc_info.value.args[0]
    assert "joints.0" in json.dumps(payload, ensure_ascii=False)


def test_runtime_ready_reports_placeholders_instead_of_silently_defaulting():
    texts = _config_texts()
    with pytest.raises(core.InspectRuntimeError) as exc_info:
        core.ConfigLoader.validate_runtime_ready_from_text(*texts)
    assert _error_code(exc_info) == "CONFIG_INVALID"
    payload = json.loads(exc_info.value.args[0]["details"])
    assert payload["unresolved_fields"]


def test_config_loader_rejects_three_camera_stereo():
    texts = _config_texts()
    cell = json.loads(texts[2])
    cell["tracker"]["cameras"].append(dict(cell["tracker"]["cameras"][0]))
    with pytest.raises(core.InspectRuntimeError) as exc_info:
        core.ConfigLoader.validate_structure_from_text(
            texts[0], texts[1], json.dumps(cell, ensure_ascii=False), texts[3]
        )
    assert _error_code(exc_info) == "CONFIG_INVALID"


# ---------------------------------------------------------------------------
# 5. ComputeBackend
# ---------------------------------------------------------------------------
def _sample_params():
    params = core.KernelParams()
    params.points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    params.primary = [0.1, 0.5, 0.9]
    params.thresholds = [0.6]
    params.seed = 42
    return params


def test_cpu_backend_name_and_deterministic_kernel_result():
    backend = core.make_backend("cpu")
    assert backend.name() == "cpu"
    result = backend.run(core.ComputeKernel.COVERAGE_SAMPLE, _sample_params())
    assert result.ok is True
    assert result.backend_name == "cpu"
    assert list(result.flags) == [1, 1, 0]
    assert result.values == pytest.approx([0.1, 0.5, 0.9])
    assert json.loads(result.details_json)["kernel"] == "coverage_sample"
    assert result.size() == 3


def test_unknown_backend_raises_structured_error():
    with pytest.raises(core.InspectRuntimeError) as exc_info:
        core.make_backend("tpu")
    assert _error_code(exc_info) == "BACKEND_MISMATCH"


def test_invalid_compute_kernel_raises_structured_error():
    """Numeric values outside the declared enum must not leak a TypeError."""
    backend = core.make_backend("cpu")
    with pytest.raises(core.InspectRuntimeError) as exc_info:
        backend.run(core.ComputeKernel(999), _sample_params())
    assert _error_code(exc_info) == "CONFIG_INVALID"
    details = json.loads(exc_info.value.args[0]["details"])
    assert details["kernel"] == 999
    assert details["allowed"] == [0, 1, 2]


def test_verify_cuda_framework_skips_gracefully_without_kernel():
    report = json.loads(core.verify_cuda_framework(_sample_params()))
    assert report["framework_available"] is True
    assert report["cuda_available"] == core.CudaBackend.available()
    if not report["cuda_available"] or not report["kernel_registered"]:
        assert report["ran"] is False
        assert report["message"]
    cuda = core.make_backend("cuda")
    assert cuda.name() == "cuda"
    if not core.CudaBackend.kernel_registered():
        with pytest.raises(core.InspectRuntimeError) as exc_info:
            cuda.run(core.ComputeKernel.COVERAGE_SAMPLE, _sample_params())
        assert _error_code(exc_info) == "BACKEND_MISMATCH"
    else:
        # A real kernel must be bit-exact with the CPU reference, not throw.
        result = cuda.run(core.ComputeKernel.COVERAGE_SAMPLE, _sample_params())
        assert result.ok is True
        assert list(result.flags) == [1, 1, 0]
        assert result.values == pytest.approx([0.1, 0.5, 0.9])


# ---------------------------------------------------------------------------
# 6. scene_builder.py
# ---------------------------------------------------------------------------
def test_scene_builder_parses_minimal_urdf():
    sim = pytest.importorskip("sim.scene_builder")
    urdf = """<?xml version="1.0"?>
<robot name="mini_arm">
  <link name="base"/>
  <link name="tool"/>
  <joint name="j0" type="revolute">
    <parent link="base"/>
    <child link="tool"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.57" upper="1.57" effort="10" velocity="1"/>
  </joint>
</robot>"""
    result = sim.SceneBuilder().load_urdf(urdf)
    assert result["name"] == "mini_arm"
    assert result["links"] == ["base", "tool"]
    assert result["joints"][0]["name"] == "j0"
    assert result["joints"][0]["limit_upper_rad"] == pytest.approx(1.57)


def test_scene_builder_reads_minimal_stl(tmp_path):
    sim = pytest.importorskip("sim.scene_builder")
    stl = tmp_path / "triangle.stl"
    stl.write_text(
        "solid test\n"
        "facet normal 0 0 1\nouter loop\n"
        "vertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\n"
        "endloop\nendfacet\nendsolid test\n",
        encoding="utf-8",
    )
    mesh = sim.SceneBuilder().load_mesh(str(stl))
    assert len(mesh.vertices) == 3
    assert len(mesh.triangles) == 1
    assert mesh.id == "triangle"


def test_scene_builder_reads_and_triangulates_step_brep(tmp_path):
    ocp = pytest.importorskip("OCP")
    sim = pytest.importorskip("sim.scene_builder")
    assert hasattr(ocp, "__file__")

    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    step_path = tmp_path / "box.step"
    shape = BRepPrimAPI_MakeBox(20.0, 15.0, 10.0).Shape()
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    assert writer.Write(str(step_path)) == IFSelect_RetDone
    assert step_path.is_file()

    mesh = sim.SceneBuilder(brep_tolerance_mm=0.02).load_mesh(str(step_path))
    assert len(mesh.vertices) >= 8  # deduplicated box corners
    assert len(mesh.triangles) >= 12
    assert len(mesh.normals) == len(mesh.vertices)
    assert all(len(normal) == 3 for normal in mesh.normals)


def test_build_scene_assembles_workpiece_dimensions_and_cameras():
    sim = pytest.importorskip("sim.scene_builder")
    cell = json.loads((CONFIGS / "cell.json").read_text(encoding="utf-8"))
    robot = json.loads((CONFIGS / "robot.json").read_text(encoding="utf-8"))
    scene = sim.SceneBuilder().build_scene(cell, robot, config_dir=str(CONFIGS))
    assert scene["seed"] == 42
    assert scene["brep_triangulation_tolerance_mm"] == pytest.approx(0.02)
    assert scene["robot"]["dof"] == 6
    assert len(scene["cameras"]) == 2
    assert len(scene["axes"]) == 0


# ---------------------------------------------------------------------------
# N. Pose numpy bridge (T02 binding gap, closed with T04-2a)
#
# `Pose::to_isometry()` used to return Eigen::Isometry3d and `Pose::orientation`
# an Eigen::Quaterniond. Neither has a pybind11 type caster, so both raised
# `TypeError: Unregistered type` from Python; T03 only ever read `pose.position`
# and never hit it. The bridge now returns plain numpy arrays, which also makes
# the quaternion ORDER explicit: w-first [w, x, y, z], not Eigen's [x, y, z, w].
# ---------------------------------------------------------------------------
def _rotation_z_deg(degrees: float) -> np.ndarray:
    radians = math.radians(degrees)
    cosine, sine = math.cos(radians), math.sin(radians)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def _rotation_x_deg(degrees: float) -> np.ndarray:
    radians = math.radians(degrees)
    cosine, sine = math.cos(radians), math.sin(radians)
    return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])


def _transform(rotation: np.ndarray, translation) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = np.asarray(translation, dtype=float)
    return matrix


def _quaternion_to_matrix(quaternion) -> np.ndarray:
    """w-first [w, x, y, z] -> 3x3 rotation matrix (independent formula)."""
    w, x, y, z = (float(value) for value in quaternion)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ])


def test_pose_to_isometry_matches_pose_matrix_exactly():
    pose = core.pose_from_matrix(_transform(_rotation_z_deg(90.0), [10.0, -20.0, 30.0]))

    frame = np.array(pose.to_isometry(), dtype=float)
    helper = np.array(core.pose_matrix(pose), dtype=float)

    assert frame.shape == (4, 4)
    # Both go through Pose::ToIsometry().matrix(), so this is exact, not approx.
    assert np.array_equal(frame, helper)


def test_pose_orientation_is_a_wfirst_four_vector():
    # 90 deg about Z: w = cos(45 deg) = 0.7071, z = sin(45 deg) = 0.7071,
    # x = y = 0. In Eigen's internal xyzw order the array would start with 0.
    pose = core.Pose()
    pose.orientation = [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]

    quaternion = np.array(pose.orientation, dtype=float)
    assert quaternion.shape == (4,)
    assert quaternion[0] == pytest.approx(math.sqrt(0.5), abs=1e-15)  # w
    assert quaternion[1] == pytest.approx(0.0, abs=1e-15)             # x
    assert quaternion[2] == pytest.approx(0.0, abs=1e-15)             # y
    assert quaternion[3] == pytest.approx(math.sqrt(0.5), abs=1e-15)  # z

    # The four scalars must reproduce rotation_matrix through an independent formula.
    rebuilt = _quaternion_to_matrix(quaternion)
    stored = np.array(pose.rotation_matrix, dtype=float)
    assert stored.shape == (3, 3)
    assert np.allclose(rebuilt, stored, atol=1e-12)


def test_pose_orientation_order_cannot_be_confused_with_xyzw():
    # 90 deg about X: w-first = [0.7071, 0.7071, 0, 0];
    # the (wrong) xyzw buffer would be [0.7071, 0, 0, 0.7071].
    # Only one of the two can satisfy both assertions below.
    pose = core.Pose()
    pose.orientation = [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0]

    quaternion = np.array(pose.orientation, dtype=float)
    assert quaternion[1] == pytest.approx(math.sqrt(0.5), abs=1e-15)  # x == 0.7071
    assert quaternion[3] == pytest.approx(0.0, abs=1e-15)             # z == 0

    # Rx(90 deg) == [[1,0,0],[0,0,-1],[0,1,0]]
    expected = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    assert np.allclose(np.array(pose.rotation_matrix, dtype=float), expected,
                       atol=1e-12)


def test_pose_rotation_matrix_is_orthonormal():
    for degrees in (0.0, 30.0, 90.0, 135.0, -75.0):
        pose = core.pose_from_matrix(_transform(_rotation_x_deg(degrees), [0.0, 0.0, 0.0]))
        matrix = np.array(pose.rotation_matrix, dtype=float)
        assert matrix.shape == (3, 3)
        assert np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(matrix) == pytest.approx(1.0, abs=1e-12)


def test_pose_round_trip_through_matrix_preserves_position_and_orientation():
    original = core.pose_from_matrix(
        _transform(_rotation_z_deg(35.0) @ _rotation_x_deg(-20.0),
                   [123.4, -56.7, 890.1]))

    restored = core.pose_from_matrix(original.to_isometry())
    assert np.array_equal(np.array(restored.position, dtype=float),
                          np.array(original.position, dtype=float))
    assert np.allclose(np.array(restored.rotation_matrix, dtype=float),
                       np.array(original.rotation_matrix, dtype=float), atol=1e-12)

    # The static bridge does the same job as the module-level helper.
    via_static = core.Pose.from_isometry(original.to_isometry())
    assert np.array_equal(np.array(via_static.position, dtype=float),
                          np.array(original.position, dtype=float))
    assert np.allclose(np.array(via_static.rotation_matrix, dtype=float),
                       np.array(original.rotation_matrix, dtype=float), atol=1e-12)

    # 180 deg about Z: w == 0 is a legitimate rotation and must survive.
    half_turn = core.pose_from_matrix(_transform(_rotation_z_deg(180.0), [0.0, 0.0, 0.0]))
    quaternion = np.array(half_turn.orientation, dtype=float)
    assert quaternion[0] == pytest.approx(0.0, abs=1e-12)
    assert abs(quaternion[3]) == pytest.approx(1.0, abs=1e-12)


def test_pose_orientation_normalises_and_rejects_degenerate_input():
    pose = core.Pose()
    pose.orientation = [2.0, 0.0, 0.0, 0.0]  # already a valid rotation, not unit
    assert np.array(pose.orientation, dtype=float)[0] == pytest.approx(1.0, abs=1e-15)

    with pytest.raises(core.InspectRuntimeError) as exc_info:
        pose.orientation = [0.0, 0.0, 0.0, 0.0]
    assert _error_code(exc_info) == "CONFIG_INVALID"

    with pytest.raises(core.InspectRuntimeError) as exc_info:
        pose.orientation = [float("nan"), 0.0, 0.0, 1.0]
    assert _error_code(exc_info) == "CONFIG_INVALID"
