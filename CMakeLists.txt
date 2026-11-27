cmake_minimum_required(VERSION 3.20)

project(inspect_core
        VERSION 0.1.0
        DESCRIPTION "InspectStudio C++ kernel pybind11 extension (T01 build skeleton)"
        LANGUAGES CXX)

# --- Language standard -------------------------------------------------------
# T01 only builds the minimal binding unit, but the standard is fixed here so
# that T02-T04 kernel sources compile with the same settings.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# --- Options -----------------------------------------------------------------
# USE_CUDA is a pure switch in T01: ON/OFF branches exist, but no CUDA kernel
# entity is compiled yet (CPU correctness path is the default, decision D9).
option(USE_CUDA "Enable the optional CUDA acceleration backend (kernels arrive in later tasks)" OFF)
message(STATUS "[inspect_core] USE_CUDA=${USE_CUDA}")

# --- Dependencies ------------------------------------------------------------
# Python headers and pybind11 are both supplied by pip wheels. In T02+ Eigen3
# and nlohmann/json will be added here; T01 needs neither.
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

# --- Extension module --------------------------------------------------------
pybind11_add_module(inspect_core
        cpp/bindings/bindings.cpp)

target_compile_definitions(inspect_core PRIVATE
        INSPECT_CORE_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
        INSPECT_CORE_VERSION_MINOR=${PROJECT_VERSION_MINOR}
        INSPECT_CORE_VERSION_PATCH=${PROJECT_VERSION_PATCH}
        INSPECT_CXX_STANDARD=${CMAKE_CXX_STANDARD})

# --- CUDA switch (no kernel implementation in T01) ---------------------------
if(USE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        target_compile_definitions(inspect_core PRIVATE INSPECT_USE_CUDA=1)
        message(STATUS "[inspect_core] CUDA compiler found: ${CMAKE_CUDA_COMPILER}; CUDA branch enabled (no kernels in T01).")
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
# Installing every artifact kind (RUNTIME/LIBRARY/ARCHIVE) via the plain form
# keeps the Windows .pyd and the Linux/Mac .so importable from any directory.
install(TARGETS inspect_core DESTINATION .)
