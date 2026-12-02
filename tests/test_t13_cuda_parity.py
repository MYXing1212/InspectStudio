# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T13 B: primitive CUDA parity and wheel licence gate.

The CUDA checks in this module cover only the legacy elementwise primitive API.
They are deliberately separate from semantic StageKind parity and business
parity; primitive success must not open production GPU export.
"""

from __future__ import annotations

import json
from importlib import metadata

from pathlib import Path

import pytest

import inspect_core as core

requires_cuda = pytest.mark.skipif(
    not core.CudaBackend.kernel_registered(),
    reason="CUDA kernel is compiled only in a USE_CUDA=ON build",
)

KERNELS = [
    core.ComputeKernel.COVERAGE_SAMPLE,
    core.ComputeKernel.VISIBILITY_RAYCAST,
    core.ComputeKernel.COLLISION_BROADPHASE,
]


def _params(primary, threshold=0.6, seed=42):
    params = core.KernelParams()
    params.points = [[float(value), 0.0, 0.0] for value in primary]
    params.normals = [[0.0, 0.0, 1.0] for _ in primary]
    params.primary = [float(value) for value in primary]
    if threshold is not None:
        params.thresholds = [float(threshold)]
    params.seed = seed
    return params


def test_cuda_backend_flag_matches_build():
    info = core.build_info()
    assert core.CudaBackend.available() == ("cuda=ON" in info)
    assert core.CudaBackend.kernel_registered() == ("cuda=ON" in info)


def test_cpu_kernel_golden_unchanged():
    result = core.CpuBackend().run(core.ComputeKernel.COVERAGE_SAMPLE,
                                   _params([0.1, 0.5, 0.9]))
    assert result.ok is True
    assert list(result.flags) == [1, 1, 0]
    assert result.values == pytest.approx([0.1, 0.5, 0.9])
    assert json.loads(result.details_json)["kernel"] == "coverage_sample"


@requires_cuda
def test_parity_all_three_kernels():
    params = _params([0.1, 0.5, 0.9])
    cpu = core.CpuBackend()
    cuda = core.CudaBackend()
    for kernel in KERNELS:
        expected = cpu.run(kernel, params)
        actual = cuda.run(kernel, params)
        assert actual.ok is True
        assert list(actual.flags) == list(expected.flags)
        assert list(actual.values) == list(expected.values)
        assert actual.details_json == expected.details_json
        assert actual.backend_name == "cuda"


@requires_cuda
def test_parity_equal_to_threshold():
    params = _params([0.6, -1.0, 0.0])
    cpu = core.CpuBackend()
    cuda = core.CudaBackend()
    # Semantics from CpuBackend::run (ComputeBackend.cpp:42-56):
    #   coverage: value <= threshold; visibility: value > 0;
    #   collision: value < threshold.
    # For [0.6, -1.0, 0.0] with threshold=0.6:
    #   coverage -> [1,1,1]; visibility -> [1,0,0]; collision -> [0,1,1].
    for kernel, expected in zip(
        KERNELS, ([1, 1, 1], [1, 0, 0], [0, 1, 1])
    ):
        assert list(cpu.run(kernel, params).flags) == expected
        assert list(cuda.run(kernel, params).flags) == expected


@requires_cuda
def test_parity_empty_array():
    params = _params([])
    params.thresholds = []
    cpu = core.CpuBackend().run(core.ComputeKernel.COVERAGE_SAMPLE, params)
    cuda = core.CudaBackend().run(core.ComputeKernel.COVERAGE_SAMPLE, params)
    assert cuda.ok is True
    assert list(cuda.flags) == []
    assert list(cuda.values) == []
    assert cpu.details_json == cuda.details_json
    assert json.loads(cuda.details_json)["count"] == 0


@requires_cuda
def test_parity_infinity_threshold():
    params = _params([-1.0, 0.0, 1.0], threshold=None)
    # threshold defaults to +inf when thresholds is empty (ComputeBackend.cpp:35-37).
    # coverage: value <= inf -> [1,1,1]; visibility: value > 0 -> [0,0,1];
    # collision: value < inf -> [1,1,1] (every finite value is below +inf).
    for kernel, expected in zip(
        KERNELS, ([1, 1, 1], [0, 0, 1], [1, 1, 1])
    ):
        actual = core.CudaBackend().run(kernel, params)
        assert list(actual.flags) == expected
        assert actual.details_json == core.CpuBackend().run(
            kernel, params
        ).details_json


@requires_cuda
def test_parity_100k_points():
    primary = [index / 100000.0 for index in range(100000)]
    params = _params(primary)
    for kernel in KERNELS:
        expected = core.CpuBackend().run(kernel, params)
        actual = core.CudaBackend().run(kernel, params)
        assert list(actual.flags) == list(expected.flags)
        assert list(actual.values) == list(expected.values)


@requires_cuda
def test_verify_cuda_runs_when_registered():
    report = json.loads(core.verify_cuda_framework(_params([0.1, 0.5, 0.9])))
    assert report["ran"] is True
    assert report["consistent"] is True
    assert "3/3" in report["message"]


def test_wheel_has_no_cuda_toolchain_binaries():
    # Scan only files owned by this distribution. Other site-packages (cmake
    # ships CMakeCUDACompilerABI.cu) are not part of our wheel.
    installed = metadata.files("inspect-studio")
    assert installed is not None
    forbidden = []
    for item in installed:
        name = Path(str(item)).name.lower()
        if (name.startswith("nvcc") or name.startswith("cudart")
                or name.endswith(".cu")):
            forbidden.append(str(item))
    assert forbidden == []
