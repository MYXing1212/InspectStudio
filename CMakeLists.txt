cmake_minimum_required(VERSION 3.20)

project(inspect_core
        VERSION 0.1.0
        DESCRIPTION "InspectStudio C++ kernel pybind11 extension (CPU backend + optional CUDA)"
        LANGUAGES CXX)

# --- Language standard -------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# --- Options -----------------------------------------------------------------
# USE_CUDA gates the CUDA acceleration branch. It defaults to ON so a normal
# build uses the GPU when a CUDA toolkit is present; machines without nvcc fall
# back to the deterministic CPU backend with a warning (and can force it with
# -DUSE_CUDA=OFF). The CPU-only build remains the required quality gate.
option(USE_CUDA "Enable the CUDA acceleration backend when a toolkit is present" ON)
message(STATUS "[inspect_core] USE_CUDA=${USE_CUDA}")

# Must be set before pybind11_add_module() creates the target, otherwise the
# generated CUDA target has no CUDA_ARCHITECTURES and the ON build fails.
# CACHE without FORCE lets other GPUs override with -DCMAKE_CUDA_ARCHITECTURES=75.
set(CMAKE_CUDA_ARCHITECTURES "89" CACHE STRING "Target GPU architecture")

# --- Dependencies ------------------------------------------------------------
# Python headers and pybind11 come from pip wheels. Eigen 3.4.0 and
# nlohmann/json 3.11.3 are vendored under third_party/ so the build is fully
# offline/reproducible (no FetchContent network dependency).
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

set(INSPECT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include")
set(INSPECT_EIGEN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen-3.4.0")
set(INSPECT_THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party")

if(NOT EXISTS "${INSPECT_EIGEN_DIR}/Eigen/Core" OR NOT EXISTS "${INSPECT_THIRD_PARTY_DIR}/nlohmann/json.hpp")
    message(FATAL_ERROR "[inspect_core] vendored headers missing under third_party/; "
                        "restore Eigen 3.4.0 and nlohmann/json 3.11.3 before building.")
endif()

# --- Extension module --------------------------------------------------------
pybind11_add_module(inspect_core
        cpp/bindings/bindings.cpp
        cpp/src/DetectionTarget.cpp
        cpp/src/ConfigLoader.cpp
        cpp/src/ComputeBackend.cpp
        cpp/src/SensorModel.cpp
        cpp/src/Imaging.cpp
        cpp/src/CoverageEvaluator.cpp
        cpp/src/TrackerVisibilityChecker.cpp
        cpp/src/KinematicChain.cpp
        cpp/src/GeometryPrimitives.cpp
        cpp/src/RayCaster.cpp
        cpp/src/CollisionChecker.cpp
        cpp/src/Planner.cpp
        cpp/src/RlPolicy.cpp
        cpp/src/TimeParameterization.cpp
        cpp/src/WorkpieceAxisTransform.cpp
        # GPU-first scanner design: capability contract, effective FOV and the
        # FIPS 180-4 digest used by every kernel content hash.
        cpp/src/Sha256.cpp
        cpp/src/ScannerCapability.cpp
        cpp/src/EffectiveFov.cpp
        cpp/bindings/scanner_bindings.cpp
        # Measurability chain + heat-map model (design §6).
        cpp/src/Measurability.cpp
        cpp/src/HeatmapDataset.cpp
        cpp/bindings/measurability_bindings.cpp
        # Plan fingerprint + fail-closed export gate (design §7.2, §10.4).
        cpp/src/ExportGate.cpp
        cpp/bindings/plan_bindings.cpp
        # Layered stage kernels: SoA batches, chunking, CPU reference + parity
        # (design §9.2-§9.5).
        cpp/src/StageKernels.cpp
        cpp/bindings/stage_bindings.cpp
        # Deterministic simulation timeline + simulation gate (design §8).
        cpp/src/Simulation.cpp
        cpp/bindings/simulation_bindings.cpp)

target_include_directories(inspect_core PRIVATE
        "${INSPECT_INCLUDE_DIR}"
        "${INSPECT_EIGEN_DIR}"
        "${INSPECT_THIRD_PARTY_DIR}")

# Eigen is dual-licensed MPL-2.0 / LGPL-3.0. Selecting MPL-2.0 is mandatory
# for the closed-source-commercial rule (开发规则 §2, 许可证审查记录 §1).
target_compile_definitions(inspect_core PRIVATE
        EIGEN_MPL2_ONLY
        # MSVC 14.44 (VS2022 17.14) asserts on std::aligned_storage with
        # extended alignment unless this compatibility macro is defined.
        # Harmless on older MSVC and on the default CPU-only toolchain.
        _ENABLE_EXTENDED_ALIGNED_STORAGE
        INSPECT_CORE_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
        INSPECT_CORE_VERSION_MINOR=${PROJECT_VERSION_MINOR}
        INSPECT_CORE_VERSION_PATCH=${PROJECT_VERSION_PATCH}
        INSPECT_CXX_STANDARD=${CMAKE_CXX_STANDARD})

# nlohmann/json's single header can exceed the default MSVC object-file limit.
if(MSVC)
    # /utf-8 keeps Chinese doc comments warning-free; /bigobj accommodates
    # nlohmann/json. CUDA path must wrap them with -Xcompiler, otherwise nvcc
    # treats them as input files (MSB3721 "A single input file is required").
    target_compile_options(inspect_core PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
            $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()

# --- CUDA switch -------------------------------------------------------------
if(USE_CUDA)
    # A machine-wide CMAKE_CUDA_COMPILER env/cache entry may point at a toolkit
    # that is no longer installed (e.g. v12.5 while only v12.8 exists). Drop
    # stale paths so compiler detection can find the real nvcc; prefer the
    # active CUDA_PATH below when detection alone would miss it.
    if(DEFINED ENV{CMAKE_CUDA_COMPILER} AND NOT EXISTS "$ENV{CMAKE_CUDA_COMPILER}")
        message(STATUS "[inspect_core] ignoring stale CMAKE_CUDA_COMPILER env: $ENV{CMAKE_CUDA_COMPILER}")
        unset(ENV{CMAKE_CUDA_COMPILER})
    endif()
    if(CMAKE_CUDA_COMPILER AND NOT EXISTS "${CMAKE_CUDA_COMPILER}")
        message(STATUS "[inspect_core] ignoring stale CMAKE_CUDA_COMPILER cache: ${CMAKE_CUDA_COMPILER}")
        unset(CMAKE_CUDA_COMPILER CACHE)
    endif()
    if(NOT CMAKE_CUDA_COMPILER AND DEFINED ENV{CUDA_PATH})
        if(EXISTS "$ENV{CUDA_PATH}/bin/nvcc.exe")
            set(CMAKE_CUDA_COMPILER "$ENV{CUDA_PATH}/bin/nvcc.exe" CACHE FILEPATH
                    "CUDA compiler (from CUDA_PATH)")
        endif()
    endif()
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        target_sources(inspect_core PRIVATE
                cpp/cuda/KernelBridge.cu)
        # Dynamic cudart only: static would bundle proprietary binaries into
        # the wheel, which the licence ledger forbids. The runtime DLL is
        # resolved from the toolkit bin directory at import time (see
        # inspect_studio.__init__); it is never copied into the wheel.
        target_link_libraries(inspect_core PRIVATE CUDA::cudart)
        target_compile_definitions(inspect_core PRIVATE
                INSPECT_USE_CUDA=1
                # The current .cu bridge exposes primitive elementwise kernels
                # only; semantic StageKind kernels remain fail-closed.
                INSPECT_SEMANTIC_CUDA=0)
        message(STATUS "[inspect_core] CUDA compiler found: ${CMAKE_CUDA_COMPILER}; primitive kernels compiled, semantic stage kernels unavailable.")
    else()
        target_compile_definitions(inspect_core PRIVATE
                INSPECT_USE_CUDA=0
                INSPECT_SEMANTIC_CUDA=0)
        message(WARNING "[inspect_core] USE_CUDA=ON but no CUDA compiler was found; semantic and primitive CUDA paths are unavailable.")
    endif()
else()
    target_compile_definitions(inspect_core PRIVATE
            INSPECT_USE_CUDA=0
            INSPECT_SEMANTIC_CUDA=0)
    message(STATUS "[inspect_core] CPU-only branch (USE_CUDA=OFF); semantic stage kernels unavailable.")
endif()

# --- Install -----------------------------------------------------------------
# scikit-build-core maps DESTINATION "." to the wheel root, i.e. site-packages.
install(TARGETS inspect_core DESTINATION .)
