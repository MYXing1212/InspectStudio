# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T58 -- CUDA build enablement and runtime DLL resolution.

The build now enables CUDA by default (falling back to the CPU-only backend
with a warning when no toolkit is installed) and the runtime resolves the
dynamically linked ``cudart64_12.dll`` without bundling it into the wheel,
which the licence ledger forbids.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

import inspect_core as core
import inspect_studio

ROOT = Path(__file__).resolve().parents[1]
CMAKE_SRC = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
BUILD_SCRIPT = (ROOT / "scripts" / "build_core.sh").read_text(encoding="utf-8")


def test_cmake_enables_cuda_by_default_with_a_cpu_fallback():
    match = re.search(r"option\(USE_CUDA\s+\"[^\"]*\"\s+(ON|OFF)\)", CMAKE_SRC)
    assert match is not None
    assert match.group(1) == "ON"
    # No toolkit available: compile the same target with CUDA disabled.
    assert "message(WARNING" in CMAKE_SRC and "no CUDA compiler was found" in CMAKE_SRC
    assert "INSPECT_USE_CUDA=0" in CMAKE_SRC
    # Toolkit available: compile the bridge and link the dynamic runtime only.
    assert "cpp/cuda/KernelBridge.cu" in CMAKE_SRC
    assert "CUDA::cudart" in CMAKE_SRC
    assert "CUDA::cudart_static" not in CMAKE_SRC


def test_cmake_ignores_a_stale_cuda_compiler_path():
    assert "ignoring stale CMAKE_CUDA_COMPILER env" in CMAKE_SRC
    assert 'DEFINED ENV{CMAKE_CUDA_COMPILER}' in CMAKE_SRC
    assert 'DEFINED ENV{CUDA_PATH}' in CMAKE_SRC


def test_build_script_prefers_venv_and_matches_the_configured_toolchain():
    assert ".venv/Scripts/python.exe" in BUILD_SCRIPT
    # MSVC environment follows the generator instance recorded in the cache
    # (a VS2022 tree must not be built with a different Visual Studio).
    assert "CMAKE_GENERATOR_INSTANCE" in BUILD_SCRIPT
    assert "INSPECT_CORE_VCVARS" in BUILD_SCRIPT
    # A stale machine-wide CMAKE_CUDA_COMPILER is dropped before CMake runs.
    assert "ignoring stale CMAKE_CUDA_COMPILER" in BUILD_SCRIPT
    # The load check registers the CUDA runtime directory before importing.
    assert BUILD_SCRIPT.index("import inspect_studio") < BUILD_SCRIPT.index(
        "import inspect_core as c"
    )


def test_runtime_registers_cuda_dll_directory_from_cuda_path(monkeypatch, tmp_path):
    fake_home = tmp_path / "CUDA" / "v99.0"
    (fake_home / "bin").mkdir(parents=True)
    monkeypatch.setenv("CUDA_PATH", str(fake_home))
    candidates = inspect_studio._cuda_bin_candidates()
    assert candidates[0] == str(fake_home / "bin")
    # Idempotent: directories already registered are not added twice.
    first = inspect_studio.register_cuda_dll_directories()
    second = inspect_studio.register_cuda_dll_directories()
    assert second == []
    if os.name == "nt":
        assert all(os.path.isdir(path) for path in first)
        assert all(path in inspect_studio._CUDA_DLL_DIRECTORIES for path in first)


def test_launcher_probe_registers_cuda_runtime_before_importing_the_kernel():
    launcher = (ROOT / "启动InspectStudio.bat").read_text(encoding="utf-8", errors="replace")
    probe = launcher.split(":probe", 1)[1]
    assert "add_dll_directory" in probe
    assert probe.index("add_dll_directory") < probe.index("import inspect_core")


def test_cuda_build_exposes_primitive_kernels_but_semantics_stay_fail_closed():
    if "cuda=ON" not in core.build_info():
        pytest.skip("built without a CUDA toolkit; CPU fallback build")
    assert core.CudaBackend.available() is True
    assert core.CudaBackend.kernel_registered() is True
    # The bridge ships primitive elementwise kernels only; semantic stage
    # kernels must remain fail-closed even in a CUDA build.
    assert core.stage_cuda_available() is False
