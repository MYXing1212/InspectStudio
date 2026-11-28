cmake_minimum_required(VERSION 3.20)

project(inspect_core
        VERSION 0.1.0
        DESCRIPTION "InspectStudio C++ kernel pybind11 extension (T02 core data model / deterministic backend)"
        LANGUAGES CXX)

# --- Language standard -------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# --- Options -----------------------------------------------------------------
# USE_CUDA gates the CUDA scheduling branch. T02 ships the framework and a
# --verify-cuda comparison entry point but no CUDA kernel entity (P1).
option(USE_CUDA "Enable the optional CUDA acceleration backend (kernels arrive in later tasks)" OFF)
message(STATUS "[inspect_core] USE_CUDA=${USE_CUDA}")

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
        cpp/src/CollisionChecker.cpp
        cpp/src/Planner.cpp)

target_include_directories(inspect_core PRIVATE
        "${INSPECT_INCLUDE_DIR}"
        "${INSPECT_EIGEN_DIR}"
        "${INSPECT_THIRD_PARTY_DIR}")

# Eigen is dual-licensed MPL-2.0 / LGPL-3.0. Selecting MPL-2.0 is mandatory
# for the closed-source-commercial rule (开发规则 §2, 许可证审查记录 §1).
target_compile_definitions(inspect_core PRIVATE
        EIGEN_MPL2_ONLY
        INSPECT_CORE_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
        INSPECT_CORE_VERSION_MINOR=${PROJECT_VERSION_MINOR}
        INSPECT_CORE_VERSION_PATCH=${PROJECT_VERSION_PATCH}
        INSPECT_CXX_STANDARD=${CMAKE_CXX_STANDARD})

# nlohmann/json's single header can exceed the default MSVC object-file limit.
if(MSVC)
    # /utf-8 keeps Chinese doc comments and third-party headers warning-free;
    # /bigobj accommodates nlohmann/json's large template instantiations.
    target_compile_options(inspect_core PRIVATE /utf-8 /bigobj)
endif()

# --- CUDA switch -------------------------------------------------------------
if(USE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        target_compile_definitions(inspect_core PRIVATE INSPECT_USE_CUDA=1)
        message(STATUS "[inspect_core] CUDA compiler found: ${CMAKE_CUDA_COMPILER}; scheduling branch enabled (no kernels in T02).")
    else()
        target_compile_definitions(inspect_core PRIVATE INSPECT_USE_CUDA=0)
        message(WARNING "[inspect_core] USE_CUDA=ON but no CUDA compiler was found; falling back to the CPU-only branch.")
    endif()
else()
    target_compile_definitions(inspect_core PRIVATE INSPECT_USE_CUDA=0)
    message(STATUS "[inspect_core] CPU-only branch (USE_CUDA=OFF).")
endif()

# --- Install -----------------------------------------------------------------
# scikit-build-core maps DESTINATION "." to the wheel root, i.e. site-packages.
install(TARGETS inspect_core DESTINATION .)
