// Minimal pybind11 binding for the T01 build skeleton.
//
// Scope deliberately limited: only version() and build_info() are exposed so
// that `import inspect_core` can be accepted. The complete C++ API binding is
// T04 and must NOT be implemented here.

#include <pybind11/pybind11.h>

#include <string>

namespace py = pybind11;

namespace inspect_studio {
namespace {

#ifndef INSPECT_CORE_VERSION_MAJOR
#define INSPECT_CORE_VERSION_MAJOR 0
#endif
#ifndef INSPECT_CORE_VERSION_MINOR
#define INSPECT_CORE_VERSION_MINOR 1
#endif
#ifndef INSPECT_CORE_VERSION_PATCH
#define INSPECT_CORE_VERSION_PATCH 0
#endif
#ifndef INSPECT_CXX_STANDARD
#define INSPECT_CXX_STANDARD 17
#endif
#ifndef INSPECT_USE_CUDA
#define INSPECT_USE_CUDA 0
#endif

// Returns the semantic version shared with pyproject.toml and the Python
// package. Values originate from CMake's project() version.
std::string Version() {
  return std::to_string(INSPECT_CORE_VERSION_MAJOR) + "." +
         std::to_string(INSPECT_CORE_VERSION_MINOR) + "." +
         std::to_string(INSPECT_CORE_VERSION_PATCH);
}

// Reports which conditional branch of CMakeLists.txt produced this binary.
// Useful for the T01 acceptance check and for later CPU/CUDA report labelling.
std::string BuildInfo() {
  return "inspect_core " + Version() +
         " | cxxstd=" + std::to_string(INSPECT_CXX_STANDARD) +
         " | cuda=" + (INSPECT_USE_CUDA ? "ON" : "OFF") +
         " | stage=T01-skeleton";
}

}  // namespace
}  // namespace inspect_studio

PYBIND11_MODULE(inspect_core, m) {
  m.doc() = "inspect_core: T01 minimal build skeleton. Full API bindings arrive in T04.";

  m.def("version", &inspect_studio::Version,
        "Return the inspect_core semantic version as a string.");
  m.def("build_info", &inspect_studio::BuildInfo,
        "Return build metadata (version, C++ standard, CUDA switch, stage).");
}
