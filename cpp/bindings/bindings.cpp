// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// inspect_core bindings. T02 exposes only the frozen data-model/config/backend
// contract needed to exercise this task from Python. Full planner / coverage /
// visualisation bindings remain T04 and are deliberately absent here.

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "inspect/ComputeBackend.h"
#include "inspect/CollisionChecker.h"
#include "inspect/ConfigLoader.h"
#include "inspect/ConfigResolution.h"
#include "inspect/CoverageEvaluator.h"
#include "inspect/DetectionTarget.h"
#include "inspect/GeometryPrimitives.h"
#include "inspect/KinematicChain.h"
#include "inspect/Planner.h"
#include "inspect/RayCaster.h"
#include "inspect/RlPolicy.h"
#include "inspect/Scene.h"
#include "inspect/SensorModel.h"
#include "inspect/TrackerVisibilityChecker.h"
#include "inspect/TimeParameterization.h"
#include "inspect/Trajectory.h"
#include "inspect/Types.h"
#include "inspect/WorkpieceAxisTransform.h"

#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace inspect_studio;

/// Defined in scanner_bindings.cpp (GPU-first scanner design §5).
void BindScannerCapability(py::module_& m);
/// Defined in measurability_bindings.cpp (design §6).
void BindMeasurability(py::module_& m);
void BindStageKernels(py::module_& m);
void BindSimulation(py::module_& m);
/// Defined in plan_bindings.cpp (design §7.2, §10.4).
void BindPlanGate(py::module_& m);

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

std::string Version() {
  return std::to_string(INSPECT_CORE_VERSION_MAJOR) + "." +
         std::to_string(INSPECT_CORE_VERSION_MINOR) + "." +
         std::to_string(INSPECT_CORE_VERSION_PATCH);
}

std::string BuildInfo() {
  // The stage marker advances with every delivered task (T02 -> T03 -> T04-1
  // -> T04-2a -> ...). Keep it in sync when a task lands: README/acceptance
  // reports quote this string. `t04_info()` / `t04_planner_info()` below carry
  // the per-task detail.
  return "inspect_core " + Version() +
         " | cxxstd=" + std::to_string(INSPECT_CXX_STANDARD) +
         " | cuda=" + (INSPECT_USE_CUDA ? "ON" : "OFF") +
         " | stage=T04-2c";
}

std::string ErrorCodeName(const InspectError& error) {
  return std::string(error.codeName());
}

std::string ErrorDetails(const InspectError& error) {
  return error.details().dump();
}

std::string VerifyCudaFrameworkJson(const KernelParams& params) {
  return VerifyCudaFramework(params).ToJson().dump();
}

/// One serialization of a resolved profile.
///
/// `FidelityProfile::Serialize()` is the only place that knows the wire names,
/// so this is a formatter, not a second producer. It exists so a caller that
/// already holds a profile can describe *that* profile (which is what a report
/// claims to do) instead of re-resolving the configuration text and describing
/// whatever a fresh parse would have produced.
std::string FidelityProfileJsonOf(const FidelityProfile& profile) {
  return profile.Serialize().dump();
}

/// T03 verification helper: fidelity profile with config-driven visibility
/// thresholds, returned as JSON text (no custom nlohmann caster required).
///
/// Delegates to the two functions above, so there is exactly one place that
/// builds a `FidelityProfile` from configuration and exactly one place that
/// serializes it. A JSON-text helper that resolved the config on its own would
/// be a second construction path -- the very thing that let `scenario.py` hand-
/// copy 8 of the profile's 17 members without anyone noticing.
///
/// This is a forwarder, not a second producer: "one construction source" and
/// "one rendering" are different requirements, and only the first one is a
/// correctness rule. Keeping the old name costs nothing while
/// `test_the_two_fidelity_entry_points_cannot_disagree` proves the two names
/// return the same bytes.
///
/// **Deletion trigger**: once `cli.py`, `tests/test_t03_core.py`,
/// `tests/test_t05_config_resolution.py` and the `.workbuddy` probes all call
/// `make_fidelity_profile` / `fidelity_profile_json_of` directly, delete this
/// function, its `m.def`, and the equivalence test above -- in a cleanup commit
/// of its own, with the deletion stated as a public API removal. Deleting it
/// while four call sites still use it would force that churn into a change that
/// has to stay attributable to one thing.
std::string MakeFidelityProfileJson(const std::string& fidelityText,
                                    const std::string& level) {
  return FidelityProfileJsonOf(
      MakeFidelityFromConfig(fidelityText, level, nullptr));
}

/// The namespace closed set, as the kernel has it.
///
/// Without this the only published copy of `kConfigScopes` is the code block in
/// design 02 §10.4, which makes the document the authority and the code the
/// thing nobody checks. A test could then assert "the doc lists `kinematics`"
/// and stay green after someone deleted the entry from the array -- source and
/// document silently forked. With the set exported, a test can require all three
/// (kernel, document, actual keys) to agree, and no single source is allowed to
/// certify itself.
///
/// Read-only: it copies the array out and cannot change it.
std::vector<std::string> ConfigScopes() {
  std::vector<std::string> scopes;
  for (const char* scope : kConfigScopes) scopes.emplace_back(scope);
  return scopes;
}

/// Aggregate config-resolution entry point: one pass, two outlets.
///
/// A single ConfigResolutionLog is walked through the same parse functions one
/// `inspect-studio run` touches, and both outlets of that one pass are returned
/// -- the human warnings and the structured sources table. No field is resolved
/// here: every value comes from the function that owns it, so this cannot drift
/// from what the kernel actually used.
///
/// Nothing is printed. The existing entry points keep their stderr behaviour;
/// this one is a query, and a caller that wants the warnings on stderr already
/// gets them from the functions above.
nlohmann::json ResolveConfigWarnings(const std::string& cellText,
                                     const std::string& sensorsText,
                                     const std::string& fidelityText,
                                     const std::string& level) {
  ConfigResolutionLog resolution;

  // Both structured-light devices are resolved: one sensors.json describes
  // both, and a report has to be able to explain either of them.
  const nlohmann::json sensors =
      ConfigLoader::ParseJson(sensorsText, "sensors.json");
  const nlohmann::json areaSensor =
      detail::SensorConfigBlock(sensors, "area_structured_light");
  const nlohmann::json areaAssumption =
      detail::SensorAssumptionBlock(sensors, "area_structured_light");
  (void)AreaSensorParams::FromConfig(areaSensor, areaAssumption, &resolution);
  (void)imaging::ResolveImagingParams(areaSensor, areaAssumption, "sensor.area",
                                      &resolution);
  const nlohmann::json multiSensor =
      detail::SensorConfigBlock(sensors, "multi_line_structured_light");
  const nlohmann::json multiAssumption =
      detail::SensorAssumptionBlock(sensors, "multi_line_structured_light");
  (void)MultiLineSensorParams::FromConfig(multiSensor, multiAssumption,
                                          &resolution);
  (void)imaging::ResolveImagingParams(multiSensor, multiAssumption,
                                      "sensor.multiline", &resolution);

  const nlohmann::json cell = ConfigLoader::ParseJson(cellText, "cell.json");
  (void)MakeFidelityFromConfig(fidelityText, level, &resolution);
  TrackerVisibilityChecker checker("cpu");  ConfigureTrackerFromCellJson(cell, checker, level, &resolution);

  nlohmann::json warnings = nlohmann::json::array();
  for (const std::string& warning : resolution.Warnings()) {
    warnings.push_back(warning);
  }
  return {{"config_warnings", warnings},
          {"value_sources", resolution.ValueSourcesJson()}};
}

/// Recursively copy a JSON value into Python objects. Scalars keep their type;
/// arrays/objects are represented as list/dict so provenance rows can carry
/// enum strings and pixel-period arrays without coercion.
py::object JsonToPy(const nlohmann::json& value, int depth = 0) {
  if (depth > kMaxJsonDepth) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "JSON nesting exceeds the maximum depth while converting to Python",
        nlohmann::json{{"max_depth", kMaxJsonDepth}});
  }
  if (value.is_null()) return py::none();
  if (value.is_boolean()) return py::bool_(value.get<bool>());
  if (value.is_string()) return py::str(value.get<std::string>());
  if (value.is_number_integer()) return py::int_(value.get<long long>());
  if (value.is_number_unsigned()) {
    return py::int_(static_cast<long long>(value.get<unsigned long long>()));
  }
  if (value.is_number_float()) return py::float_(value.get<double>());
  if (value.is_array()) {
    py::list out;
    for (const nlohmann::json& item : value) out.append(JsonToPy(item, depth + 1));
    return out;
  }
  py::dict out;
  for (auto entry = value.begin(); entry != value.end(); ++entry) {
    out[py::str(entry.key())] = JsonToPy(entry.value(), depth + 1);
  }
  return out;
}

/// Adapter only: nlohmann::json has no pybind11 caster in this module (the rest
/// of the binding surface crosses the boundary as JSON text), so the two
/// containers are copied across field by field. Integer values stay integers.
py::dict ResolveConfigWarningsDict(const std::string& cellText,
                                   const std::string& sensorsText,
                                   const std::string& fidelityText,
                                   const std::string& level) {
  const nlohmann::json payload =
      ResolveConfigWarnings(cellText, sensorsText, fidelityText, level);
  py::list warnings;
  for (const nlohmann::json& warning : payload.at("config_warnings")) {
    warnings.append(warning.get<std::string>());
  }
  py::dict sources;
  for (auto entry = payload.at("value_sources").begin();
       entry != payload.at("value_sources").end(); ++entry) {
    py::dict row;
    row["source"] = entry.value().at("source").get<std::string>();
    row["origin"] = entry.value().at("origin").get<std::string>();
    row["value"] = JsonToPy(entry.value().at("value"));
    sources[py::str(entry.key())] = row;
  }
  py::dict out;
  out["config_warnings"] = warnings;
  out["value_sources"] = sources;
  return out;
}

KinematicChain ChainFromParsedUrdfJson(const std::string& text) {
  return KinematicChain::FromParsedUrdf(ConfigLoader::ParseJson(text, "urdf"));
}

/// Rejects a 4x4 that is not a rigid transform before it becomes a Pose.
///
/// Eigen's matrix->quaternion conversion on a degenerate linear block (all
/// zeros, a reflection, a scale) produces NaN or a non-rotation. A NaN pose
/// compares false against every collision margin, so a "valid" call could
/// report a collision-free trajectory that is physically meaningless.
void RequireRigidTransform(const Eigen::Matrix4d& matrix) {
  const auto reject = [](const char* message) {
    throw InspectError(ErrorCode::kConfigInvalid, message,
                       nlohmann::json{{"field", "transform"},
                                      {"requirement", "rigid 4x4 isometry"}});
  };
  if (!matrix.allFinite()) reject("transform matrix must be finite");
  const Eigen::Matrix3d linear = matrix.topLeftCorner<3, 3>();
  const Eigen::Matrix3d gram = linear.transpose() * linear;
  if (!gram.isApprox(Eigen::Matrix3d::Identity(), 1e-6)) {
    reject("transform rotation block must be orthonormal (no scale/shear)");
  }
  if (linear.determinant() < 0.0) {
    reject("transform rotation block must not be a reflection");
  }
  for (int column = 0; column < 3; ++column) {
    if (std::abs(matrix(3, column)) > 1e-12) {
      reject("transform bottom row must be [0, 0, 0, 1]");
    }
  }
  if (std::abs(matrix(3, 3) - 1.0) > 1e-12) {
    reject("transform bottom row must be [0, 0, 0, 1]");
  }
}

/// Builds a Pose from a plain 4x4 numpy matrix. pybind11's Eigen caster does
/// not expose Eigen::Isometry3d to Python by default, so the T03 verification
/// surface provides this explicit bridge.
Pose PoseFromMatrix4(const Eigen::Matrix4d& matrix) {
  RequireRigidTransform(matrix);
  Isometry3d transform = Isometry3d::Identity();
  transform.matrix() = matrix;
  return Pose::FromIsometry(transform);
}

Eigen::Matrix4d PoseMatrix4(const Pose& pose) {
  return pose.ToIsometry().matrix();
}

/// Quaternion bridge in **w-first** order [w, x, y, z].
///
/// Eigen stores the coefficients as [x, y, z, w] (Quaterniond::coeffs()), so
/// returning that buffer directly would silently give Python an xyzw tuple that
/// looks plausible but has the scalar in the wrong slot. The reordering is the
/// whole point of this helper; `tests/test_t02_contract.py` pins it with a
/// 90-degree-about-Z case (w == z == 0.7071, x == y == 0) and a
/// 90-degree-about-X case (w == x == 0.7071, z == 0) which cannot both pass if
/// the order is wrong.
Eigen::Vector4d PoseOrientationWxyz(const Pose& pose) {
  const Quat& orientation = pose.orientation;
  return Eigen::Vector4d(orientation.w(), orientation.x(), orientation.y(),
                         orientation.z());
}

/// Accepts [w, x, y, z] and normalises it. A degenerate or non-finite
/// quaternion is rejected instead of producing a non-rotation matrix later.
void SetPoseOrientationWxyz(Pose& pose, const Eigen::Vector4d& value) {
  if (!value.allFinite()) {
    throw InspectError(ErrorCode::kConfigInvalid,
                       "Pose.orientation must be finite",
                       nlohmann::json{{"field", "pose.orientation"},
                                      {"value", {value[0], value[1], value[2],
                                                 value[3]}}});
  }
  const double norm = value.norm();
  if (!(norm > 0.0)) {
    throw InspectError(ErrorCode::kConfigInvalid,
                       "Pose.orientation must have a non-zero norm",
                       nlohmann::json{{"field", "pose.orientation"},
                                      {"value", {value[0], value[1], value[2],
                                                 value[3]}}});
  }
  Quat orientation(value[0] / norm, value[1] / norm, value[2] / norm,
                   value[3] / norm);
  pose.orientation = orientation;
}

Eigen::Matrix3d PoseRotationMatrix(const Pose& pose) {
  Quat orientation = pose.orientation;
  orientation.normalize();
  return orientation.toRotationMatrix();
}

/// Reject values such as ComputeKernel(999) at the language boundary.
/// pybind11 casts numeric values into enum classes without checking whether
/// they correspond to a declared enumerator; passing one through would
/// otherwise silently produce an "unknown" kernel result (or a raw TypeError).
void ValidateComputeKernel(ComputeKernel kernel) {
  switch (kernel) {
    case ComputeKernel::kCoverageSample:
    case ComputeKernel::kVisibilityRaycast:
    case ComputeKernel::kCollisionBroadphase:
      return;
    default:
      throw InspectError(
          ErrorCode::kConfigInvalid,
          "Invalid ComputeKernel value passed to ComputeBackend::run",
          nlohmann::json{{"kernel", static_cast<int>(kernel)},
                         {"allowed", {0, 1, 2}}});
  }
}

/// T04 mirror of ValidateComputeKernel: reject CollisionMode(999) at the
/// language boundary instead of silently treating it as an unknown tier.
void ValidateCollisionMode(CollisionMode mode) {
  if (IsValidCollisionMode(mode)) return;
  throw InspectError(
      ErrorCode::kConfigInvalid,
      "Invalid CollisionMode value passed to CollisionChecker::query",
      nlohmann::json{{"mode", static_cast<int>(mode)},
                     {"allowed", {"fast", "balanced", "precise"}}});
}

/// Bridges a Python list of 4x4 numpy matrices to the Isometry3d sequence used
/// by the C++ kernel (an explicit bridge keeps the binding free of a
/// std::vector<Eigen::Transform> caster dependency).
std::vector<Isometry3d> MatricesToLinkFrames(
    const std::vector<Eigen::Matrix4d>& matrices) {
  std::vector<Isometry3d> frames;
  frames.reserve(matrices.size());
  for (const Eigen::Matrix4d& matrix : matrices) {
    Isometry3d transform = Isometry3d::Identity();
    transform.matrix() = matrix;
    frames.push_back(transform);
  }
  return frames;
}

/// Inverse bridge: link frames -> list of 4x4 numpy matrices.
std::vector<Eigen::Matrix4d> LinkFramesToMatrices(
    const std::vector<Isometry3d>& frames) {
  std::vector<Eigen::Matrix4d> matrices;
  matrices.reserve(frames.size());
  for (const Isometry3d& frame : frames) matrices.push_back(frame.matrix());
  return matrices;
}

// pybind11 3.x exception translators are plain function pointers, so the
// Python exception class is held here instead of captured by a lambda.
PyObject* g_inspect_error_class = nullptr;
// pybind11 3.x exception translators are plain function pointers whose
// signature is `void(std::exception_ptr)` (detail/internals.h), so the
// by-value parameter is required by the binding ABI; passing a const reference
// would fail to compile. Copying the handle is a single refcount increment.
// NOLINTNEXTLINE(performance-unnecessary-value-param)
void TranslateInspectError(std::exception_ptr pointer) {
  if (!pointer) return;
  try {
    std::rethrow_exception(pointer);
  } catch (const InspectError& error) {
    if (g_inspect_error_class == nullptr) return;
    py::dict payload;
    payload["code"] = std::string(error.codeName());
    payload["message"] = std::string(error.what());
    payload["details"] = error.details().dump();
    PyErr_SetObject(g_inspect_error_class, payload.ptr());
  }
}

}  // namespace

/// Trampoline so a Python subclass of PlannerPolicy can override the three
/// frozen methods (architecture §4.4: "切换策略只改一行注入"). Without it the
/// C++ pure virtual would be called on the Python subclass and abort.
class PyPlannerPolicy : public PlannerPolicy {
 public:
  PlannerState observe(const PlannerContext& ctx) override {
    PYBIND11_OVERRIDE_PURE(PlannerState, PlannerPolicy, observe, ctx);
  }
  PlannerAction decide(const PlannerState& s) override {
    PYBIND11_OVERRIDE_PURE(PlannerAction, PlannerPolicy, decide, s);
  }
  double reward(const PlannerState& s, const PlannerAction& a,
                const PlannerState& sNext) override {
    PYBIND11_OVERRIDE_PURE(double, PlannerPolicy, reward, s, a, sNext);
  }
};

PYBIND11_MODULE(inspect_core, m) {
  m.doc() =
      "inspect_core: T02 data models, deterministic target normalisation, "
      "config loading and compute-backend framework. Full planning API arrives in T04.";

  // --- Errors --------------------------------------------------------------
  py::exception<InspectError> inspectError(m, "InspectRuntimeError");
  inspectError.attr("__doc__") = "Raised for every structured C++ kernel error.";
  g_inspect_error_class = inspectError.ptr();
  py::register_exception_translator(&TranslateInspectError);

  // --- Build metadata ------------------------------------------------------
  m.def("version", &Version, "Return the semantic version string.");
  m.def("build_info", &BuildInfo,
        "Return build metadata (version, C++ standard, CUDA switch, stage).");

  // --- Primitive types -----------------------------------------------------
  py::enum_<ErrorCode>(m, "ErrorCode")
      .value("CONFIG_INVALID", ErrorCode::kConfigInvalid)
      .value("IK_UNREACHABLE", ErrorCode::kIkUnreachable)
      .value("VISIBILITY_FAIL", ErrorCode::kVisibilityFail)
      .value("COVERAGE_SHORTFALL", ErrorCode::kCoverageShortfall)
      .value("COLLISION_DETECTED", ErrorCode::kCollisionDetected)
      .value("BACKEND_MISMATCH", ErrorCode::kBackendMismatch)
      .value("PLANNING_TIMEOUT", ErrorCode::kPlanningTimeout)
      .value("INTERNAL", ErrorCode::kInternal)
      // GPU-first scanner design §10.5: appended, existing values frozen.
      .value("CONFIG_INCOMPLETE", ErrorCode::kConfigIncomplete)
      .value("VERSION_UNSUPPORTED", ErrorCode::kVersionUnsupported)
      .value("TEMPLATE_CONFLICT", ErrorCode::kTemplateConflict)
      .value("TEMPLATE_IO_ERROR", ErrorCode::kTemplateIoError)
      .value("TARGET_INVALID", ErrorCode::kTargetInvalid)
      .value("PROOF_INCOMPLETE", ErrorCode::kProofIncomplete)
      .value("PLAN_STALE", ErrorCode::kPlanStale)
      .value("PLAN_REQUIRED", ErrorCode::kPlanRequired)
      .value("GPU_OUT_OF_MEMORY", ErrorCode::kGpuOutOfMemory)
      .value("GPU_TIMEOUT", ErrorCode::kGpuTimeout)
      .value("BACKEND_PARITY_FAILED", ErrorCode::kBackendParityFailed)
      .value("SIMULATION_FAILED", ErrorCode::kSimulationFailed)
      .value("EXPORT_BLOCKED", ErrorCode::kExportBlocked)
      .value("CALIBRATION_UNVERIFIED", ErrorCode::kCalibrationUnverified)
      .value("DETERMINISM_VIOLATION", ErrorCode::kDeterminismViolation)
      .export_values();

  py::class_<InspectError>(m, "InspectError")
      .def("code", &ErrorCodeName)
      .def("message", [](const InspectError& e) { return std::string(e.what()); })
      .def("details_json", &ErrorDetails)
      .def("to_json", [](const InspectError& e) { return e.ToJson().dump(); });

  py::class_<Pose>(m, "Pose")
      .def(py::init<>())
      .def_readwrite("position", &Pose::position)
      // Quaternion as a 4-element array, **w-first** [w, x, y, z]. Eigen's
      // internal order is [x, y, z, w]; the binding reorders deliberately so the
      // scalar can never land in the wrong slot (contract §1.3: qw last in JSON,
      // w-first in the numpy bridge).
      .def_property("orientation", &PoseOrientationWxyz, &SetPoseOrientationWxyz,
                    "Rotation quaternion as a 4-element float64 array in w-first "
                    "order [w, x, y, z] (NOT Eigen's [x, y, z, w]). Assigning "
                    "normalises the value; a zero or non-finite quaternion is "
                    "rejected with CONFIG_INVALID.")
      .def_property_readonly("rotation_matrix", &PoseRotationMatrix,
                             "3x3 float64 rotation matrix.")
      .def("to_isometry", &PoseMatrix4,
           "4x4 float64 homogeneous transform (same values as pose_matrix()).")
      .def_static("from_isometry", &PoseFromMatrix4, py::arg("matrix4x4"),
                  "Builds a Pose from a 4x4 homogeneous transform.")
      .def("is_finite", &Pose::IsFinite);

  py::enum_<Level>(m, "FidelityLevel")
      .value("LOW", Level::kLow)
      .value("MID", Level::kMid)
      .value("HIGH", Level::kHigh)
      .export_values();

  py::class_<VisibilityQuality>(m, "VisibilityQuality")
      .def(py::init<>())
      .def_readwrite("fim_enabled", &VisibilityQuality::fimEnabled)
      .def_readwrite("log_det_fim_min", &VisibilityQuality::logDetFimMin)
      .def_readwrite("min_rank", &VisibilityQuality::minRank)
      .def_readwrite("gdop_max", &VisibilityQuality::gdopMax)
      .def_readwrite("probabilistic_visibility_min",
                     &VisibilityQuality::probabilisticVisibilityMin)
      .def("serialize_json",
           [](const VisibilityQuality& q) { return q.Serialize().dump(); });

  py::class_<EffectiveThresholds>(m, "EffectiveThresholds")
      .def(py::init<>())
      .def_readwrite("tracker_n_min", &EffectiveThresholds::trackerNMin)
      .def_readwrite("noncoplanarity_threshold",
                     &EffectiveThresholds::noncoplanarityThreshold)
      .def_readwrite("fim_enabled", &EffectiveThresholds::fimEnabled)
      .def_readwrite("log_det_fim_min", &EffectiveThresholds::logDetFimMin)
      .def_readwrite("min_rank", &EffectiveThresholds::minRank)
      .def_readwrite("gdop_max", &EffectiveThresholds::gdopMax)
      .def_readwrite("probabilistic_visibility_min",
                     &EffectiveThresholds::probabilisticVisibilityMin)
      .def_readwrite("occlusion_enabled", &EffectiveThresholds::occlusionEnabled)
      .def_readwrite("occlusion_ray_cast", &EffectiveThresholds::occlusionRayCast)
      .def_readwrite("optical_degradation", &EffectiveThresholds::opticalDegradation)
      .def_readwrite("warnings", &EffectiveThresholds::warnings)
      .def("serialize_json", [](const EffectiveThresholds& value) {
        return value.Serialize().dump();
      });

  py::class_<FidelityProfile>(m, "FidelityProfile")
      .def(py::init<>())
      .def_readwrite("level", &FidelityProfile::level)
      .def_readwrite("noise_sigma", &FidelityProfile::noiseSigma)
      .def_readwrite("angular_noise_sigma", &FidelityProfile::angularNoiseSigma)
      .def_readwrite("occlusion_enabled", &FidelityProfile::occlusionEnabled)
      .def_readwrite("occlusion_ray_cast", &FidelityProfile::occlusionRayCast)
      .def_readwrite("occlusion_margin_mm", &FidelityProfile::occlusionMarginMm)
      .def_readwrite("optical_degradation", &FidelityProfile::opticalDegradation)
      // The five members below were not exposed before, which made the bound
      // attribute list a mirror of the 8 fields `scenario.py` used to hand-copy:
      // anything the copy forgot was invisible from Python, so the divergence
      // could not even be asserted against. The whole struct is exposed now, so
      // "the profile carries every member the report describes" is checkable.
      .def_readwrite("reflectance_model", &FidelityProfile::reflectanceModel)
      .def_readwrite("optical_intensity", &FidelityProfile::opticalIntensity)
      .def_readwrite("ambient_light", &FidelityProfile::ambientLight)
      .def_readwrite("calibration_error_enabled",
                     &FidelityProfile::calibrationErrorEnabled)
      .def_readwrite("calibration_rotation_sigma",
                     &FidelityProfile::calibrationRotationSigma)
      .def_readwrite("calibration_error", &FidelityProfile::calibrationError)
      .def_readwrite("tracker_n_min", &FidelityProfile::trackerNMin)
      .def_readwrite("noncoplanarity_threshold",
                     &FidelityProfile::noncoplanarityThreshold)
      .def_readwrite("coverage_tolerance", &FidelityProfile::coverageTolerance)
      .def_readwrite("visibility", &FidelityProfile::visibility)
      .def("serialize_json",
           [](const FidelityProfile& p) { return p.Serialize().dump(); });

  py::class_<RngFactory>(m, "RngFactory")
      .def(py::init<std::uint64_t>(), py::arg("seed") = kDefaultSeed)
      .def("seed", &RngFactory::seed)
      .def("derive_salt", &RngFactory::DeriveSalt);

  // --- Scene types (data only; no algorithms) ------------------------------
  py::class_<Mesh>(m, "Mesh")
      .def(py::init<>())
      .def_readwrite("id", &Mesh::id)
      .def_readwrite("vertices", &Mesh::vertices)
      .def_readwrite("normals", &Mesh::normals)
      .def_readwrite("triangles", &Mesh::triangles)
      .def("validate", &Mesh::Validate);

  py::class_<RobotReference>(m, "RobotReference")
      .def(py::init<>())
      .def_readwrite("model_name", &RobotReference::modelName)
      .def_readwrite("kinematics_source", &RobotReference::kinematicsSource)
      .def_readwrite("dof", &RobotReference::dof)
      .def_readwrite("flange_to_sensor", &RobotReference::flangeToSensor)
      .def("validate", &RobotReference::Validate);

  py::class_<MarkerSet>(m, "MarkerSet")
      .def(py::init<>())
      .def_readwrite("positions", &MarkerSet::positions)
      .def_readwrite("ids", &MarkerSet::ids)
      .def_readwrite("diameter_mm", &MarkerSet::diameterMm)
      .def("size", &MarkerSet::size)
      .def("validate", &MarkerSet::Validate);

  py::class_<ExternalAxisSpec>(m, "ExternalAxisSpec")
      .def(py::init<>())
      .def_readwrite("id", &ExternalAxisSpec::id)
      .def_readwrite("kind", &ExternalAxisSpec::kind)
      .def_readwrite("limit_min", &ExternalAxisSpec::limitMin)
      .def_readwrite("limit_max", &ExternalAxisSpec::limitMax)
      .def_readwrite("enabled", &ExternalAxisSpec::enabled)
      // T04-2c: an axis that carries the WORKPIECE is rejected by the planner
      // with CONFIG_INVALID (design 03 §6.1 item 2), so the flag has to be
      // settable from Python -- otherwise a test could not express the case.
      .def_readwrite("carried_object", &ExternalAxisSpec::carriedObject)
      // Workpiece-side opt-in. Exposed as w-first Pose objects (the internal
      // members stay Isometry3d); no new key enters KinematicChain::ToJson().
      .def_property(
          "mount_pose",
          [](const ExternalAxisSpec& axis) {
            return Pose::FromIsometry(axis.mountPose);
          },
          [](ExternalAxisSpec& axis, const Pose& pose) {
            axis.mountPose = pose.ToIsometry();
          })
      .def_readwrite("has_mount_pose", &ExternalAxisSpec::hasMountPose)
      .def_property(
          "object_mount",
          [](const ExternalAxisSpec& axis) {
            return Pose::FromIsometry(axis.objectMount);
          },
          [](ExternalAxisSpec& axis, const Pose& pose) {
            axis.objectMount = pose.ToIsometry();
          })
      .def("validate", &ExternalAxisSpec::Validate);

  py::enum_<AxisKind>(m, "AxisKind")
      .value("LINEAR", AxisKind::kLinear)
      .value("ROTATIONAL", AxisKind::kRotational)
      .export_values();

  py::class_<TrackerCamera>(m, "TrackerCamera")
      .def(py::init<>())
      .def_readwrite("id", &TrackerCamera::id)
      .def_readwrite("extrinsic", &TrackerCamera::extrinsic)
      .def_readwrite("fov_deg", &TrackerCamera::fovDeg)
      .def_readwrite("attached_to_arm", &TrackerCamera::attachedToArm)
      .def("validate", &TrackerCamera::Validate);

  py::class_<Scene>(m, "Scene")
      .def(py::init<>())
      .def_readwrite("robot", &Scene::robot)
      .def_readwrite("obstacles", &Scene::obstacles)
      .def_readwrite("workpiece", &Scene::workpiece)
      .def_readwrite("axes", &Scene::axes)
      .def_readwrite("ball_cage_markers", &Scene::ballCageMarkers)
      .def_readwrite("tracker_extrinsic", &Scene::trackerExtrinsic)
      .def_readwrite("cameras", &Scene::cameras)
      .def_readwrite("workpiece_geometry_complete",
                     &Scene::workpieceGeometryComplete)
      .def_readwrite("obstacle_geometry_complete",
                     &Scene::obstacleGeometryComplete)
      .def_readwrite("unmodeled_collision_entities",
                     &Scene::unmodeledCollisionEntities)
      .def_readwrite("active_fidelity", &Scene::activeFidelity)
      .def("validate", &Scene::Validate);

  // --- Detection targets ---------------------------------------------------
  py::enum_<TargetKind>(m, "TargetKind")
      .value("CAD_FACE", TargetKind::kCadFace)
      .value("CAD_HOLE", TargetKind::kCadHole)
      .value("CAD_POINT", TargetKind::kCadPoint)
      .value("PCD_REGION", TargetKind::kPcdRegion)
      .value("PARAMETRIC", TargetKind::kParametric)
      .export_values();

  py::class_<Tolerance>(m, "Tolerance")
      .def(py::init<>())
      .def_readwrite("position_tol_mm", &Tolerance::positionTolMm)
      .def_readwrite("angular_tol_rad", &Tolerance::angularTolRad)
      .def_readwrite("coverage_threshold", &Tolerance::coverageThreshold)
      .def("is_valid", &Tolerance::IsValid);

  py::class_<SamplePointSet>(m, "SamplePointSet")
      .def(py::init<>())
      .def_readwrite("positions", &SamplePointSet::positions)
      .def_readwrite("normals", &SamplePointSet::normals)
      .def_readwrite("weights", &SamplePointSet::weights)
      .def_readwrite("ids", &SamplePointSet::ids)
      .def("size", &SamplePointSet::size);

  py::class_<DetectionTarget>(m, "DetectionTarget")
      .def(py::init<>())
      .def_readwrite("id", &DetectionTarget::id)
      .def_readwrite("kind", &DetectionTarget::kind)
      .def_readwrite("samples", &DetectionTarget::samples)
      .def_readwrite("tolerance", &DetectionTarget::tolerance)
      .def("validate", &DetectionTarget::Validate)
      .def("validate_error", &DetectionTarget::ValidateError)
      .def("to_json", [](const DetectionTarget& target) {
        return target.ToJson().dump();
      });

  py::class_<CadFeatureSelection>(m, "CadFeatureSelection")
      .def(py::init<>())
      .def_readwrite("feature_id", &CadFeatureSelection::featureId)
      .def_readwrite("kind", &CadFeatureSelection::kind)
      .def_readwrite("support_points", &CadFeatureSelection::supportPoints)
      .def_readwrite("normal_hint", &CadFeatureSelection::normalHint)
      .def_readwrite("u_direction", &CadFeatureSelection::uDirection)
      .def_readwrite("radius_mm", &CadFeatureSelection::radiusMm)
      .def_readwrite("length_mm", &CadFeatureSelection::lengthMm);

  py::class_<PointCloudRegion>(m, "PointCloudRegion")
      .def(py::init<>())
      .def_readwrite("region_id", &PointCloudRegion::regionId)
      .def_readwrite("points", &PointCloudRegion::points)
      .def_readwrite("normals", &PointCloudRegion::normals)
      .def_readwrite("sensor_hint", &PointCloudRegion::sensorHint);

  py::enum_<ParametricShape>(m, "ParametricShape")
      .value("PLANE", ParametricShape::kPlane)
      .value("CIRCLE", ParametricShape::kCircle)
      .value("CYLINDER", ParametricShape::kCylinder)
      .value("PATCH", ParametricShape::kPatch)
      .export_values();

  py::class_<ParametricFeatureSpec>(m, "ParametricFeatureSpec")
      .def(py::init<>())
      .def_readwrite("feature_id", &ParametricFeatureSpec::featureId)
      .def_readwrite("shape", &ParametricFeatureSpec::shape)
      .def_readwrite("origin", &ParametricFeatureSpec::origin)
      .def_readwrite("axis", &ParametricFeatureSpec::axis)
      .def_readwrite("u_direction", &ParametricFeatureSpec::uDirection)
      .def_readwrite("radius_mm", &ParametricFeatureSpec::radiusMm)
      .def_readwrite("extent_u_mm", &ParametricFeatureSpec::extentUMm)
      .def_readwrite("extent_v_mm", &ParametricFeatureSpec::extentVMm)
      .def_readwrite("length_mm", &ParametricFeatureSpec::lengthMm);

  py::class_<TargetNormalizer>(m, "TargetNormalizer")
      .def(py::init<std::uint64_t>(), py::arg("seed") = kDefaultSeed)
      .def("seed", &TargetNormalizer::seed)
      .def("from_cad_feature", &TargetNormalizer::FromCadFeature)
      .def("from_point_cloud_region", &TargetNormalizer::FromPointCloudRegion)
      .def("from_parametric_feature", &TargetNormalizer::FromParametricFeature)
      .def("make_target_id", &TargetNormalizer::MakeTargetId);

  // --- Compute backend framework ------------------------------------------
  py::enum_<ComputeKernel>(m, "ComputeKernel")
      .value("COVERAGE_SAMPLE", ComputeKernel::kCoverageSample)
      .value("VISIBILITY_RAYCAST", ComputeKernel::kVisibilityRaycast)
      .value("COLLISION_BROADPHASE", ComputeKernel::kCollisionBroadphase)
      .export_values();

  py::class_<KernelParams>(m, "KernelParams")
      .def(py::init<>())
      .def_readwrite("points", &KernelParams::points)
      .def_readwrite("normals", &KernelParams::normals)
      .def_readwrite("primary", &KernelParams::primary)
      .def_readwrite("thresholds", &KernelParams::thresholds)
      .def_readwrite("seed", &KernelParams::seed)
      .def("extra_json",
           [](const KernelParams& params) { return params.extra.dump(); })
      .def("is_consistent", &KernelParams::IsConsistent);

  py::class_<Result>(m, "ComputeResult")
      .def(py::init<>())
      .def_readwrite("ok", &Result::ok)
      .def_readwrite("flags", &Result::flags)
      .def_readwrite("values", &Result::values)
      .def_readwrite("backend_name", &Result::backendName)
      .def_readwrite("message", &Result::message)
      .def_readwrite("details_json", &Result::detailsJson)
      .def("size", &Result::size);

  py::class_<ComputeBackend, std::unique_ptr<ComputeBackend>>(m, "ComputeBackend")
      .def("name", &ComputeBackend::name)
      .def("run", [](ComputeBackend& self, ComputeKernel kernel,
                     const KernelParams& params) {
        ValidateComputeKernel(kernel);
        return self.run(kernel, params);
      });

  py::class_<CpuBackend, ComputeBackend>(m, "CpuBackend").def(py::init<>());
  py::class_<CudaBackend, ComputeBackend>(m, "CudaBackend")
      .def(py::init<>())
      .def_static("available", &CudaBackend::Available)
      .def_static("kernel_registered", &CudaBackend::KernelRegistered);

  m.def("make_backend", &MakeBackend, py::arg("name"));
  m.def("verify_cuda_framework", &VerifyCudaFrameworkJson, py::arg("sample"));

  // --- Config loading ------------------------------------------------------
  py::class_<KernelConfig>(m, "KernelConfig")
      .def(py::init<>())
      .def_readwrite("seed", &KernelConfig::seed)
      .def_readwrite("backend", &KernelConfig::backend)
      .def_readwrite("fidelity_level", &KernelConfig::fidelityLevel)
      .def_readwrite("fidelity", &KernelConfig::fidelity)
      .def_readwrite("effective_thresholds", &KernelConfig::effectiveThresholds)
      .def_readwrite("sampling_density_per_mm2", &KernelConfig::samplingDensityPerMm2)
      .def_readwrite("brep_triangulation_tolerance_mm",
                     &KernelConfig::brepTriangulationToleranceMm)
      .def_readwrite("workpiece_dimensions_mm", &KernelConfig::workpieceDimensionsMm)
      .def_readwrite("tracker_n_min", &KernelConfig::trackerNMin)
      .def_readwrite("noncoplanarity_threshold",
                     &KernelConfig::noncoplanarityThreshold)
      .def_readwrite("coverage_tolerance", &KernelConfig::coverageTolerance)
      .def_readwrite("unresolved_fields", &KernelConfig::unresolvedFields);

  py::class_<ConfigLoader>(m, "ConfigLoader")
      .def_static(
          "parse_json",
          [](const std::string& text, const std::string& sourceName) {
            return ConfigLoader::ParseJson(text, sourceName).dump();
          },
          py::arg("text"), py::arg("source_name") = "json")
      .def_static("load_json_file_as_text", &ConfigLoader::LoadJsonFileAsText)
      .def_static("validate_structure_from_text",
                  &ConfigLoader::ValidateStructureFromText)
      .def_static("validate_runtime_ready_from_text",
                  &ConfigLoader::ValidateRuntimeReadyFromText)
      .def_static("build_kernel_params_from_text",
                  &ConfigLoader::BuildKernelParamsFromText,
                  py::arg("robot_text"), py::arg("sensors_text"),
                  py::arg("cell_text"), py::arg("fidelity_text"),
                  py::arg("require_runtime_ready") = false);

  // =======================================================================
  // T03 evaluation-kernel surface. This is intentionally the narrow subset
  // needed to exercise sensors / coverage / visibility / kinematics from
  // Python. Planner, CollisionChecker, CLI and the full result API remain T04
  // / T05 and are deliberately NOT exposed here.
  // =======================================================================
  m.def("t03_info", []() {
    return std::string("inspect_core T03 kernel | sensors=area+multiline | "
                       "coverage=greedy_set_cover | visibility=fim_gdop | "
                       "kinematics=dh+urdf");
  });
  m.def("pose_from_matrix", &PoseFromMatrix4, py::arg("matrix4x4"));
  m.def("pose_matrix", &PoseMatrix4, py::arg("pose"));

  py::enum_<SensorType>(m, "SensorType")
      .value("AREA_STRUCTURED_LIGHT", SensorType::kAreaStructuredLight)
      .value("MULTI_LINE_STRUCTURED_LIGHT",
             SensorType::kMultiLineStructuredLight)
      .export_values();

  // T06 P0-a1 ⑥: frame-width station semantics + V9-c1 structural check.
  py::enum_<FrameWidthStation>(m, "FrameWidthStation")
      .value("UNSPECIFIED", FrameWidthStation::kUnspecified)
      .value("NOMINAL", FrameWidthStation::kNominal)
      .value("MAX", FrameWidthStation::kMax)
      .export_values();

  py::class_<ImagingViolation>(m, "ImagingViolation")
      .def(py::init<>())
      .def_readwrite("field", &ImagingViolation::field)
      .def_readwrite("problem", &ImagingViolation::problem)
      .def_readwrite("value", &ImagingViolation::value)
      .def_readwrite("bound", &ImagingViolation::bound)
      .def_readwrite("message", &ImagingViolation::message)
      .def("to_json", [](const ImagingViolation& v) { return v.ToJson().dump(); });

  m.def("validate_frame_width_station", &imaging::ValidateFrameWidthStation,
        py::arg("area_station"), py::arg("multiline_station"),
        "V9-c1: report a violation for each device whose frame width has no "
        "station-semantics declaration.");
  m.def("validate_imaging_params",
        [](const ImagingParams& ip, const AreaSensorParams& legacy) {
          return imaging::ValidateImagingParams(ip, legacy);
        },
        py::arg("imaging"), py::arg("sensor_params"));
  m.def("validate_imaging_params",
        [](const ImagingParams& ip, const MultiLineSensorParams& legacy) {
          return imaging::ValidateImagingParams(ip, legacy);
        },
        py::arg("imaging"), py::arg("sensor_params"));

  // P0-b pure radiometric kernels (design §1.4.2) -- exposed so V1/V5/V10
  // can be verified independently of a full scene.
  m.def("intensity_sigma_grey", &imaging::IntensitySigmaGrey,
        py::arg("camera"), py::arg("background_grey"));
  m.def("blur_sigma_px", &imaging::BlurSigmaPx, py::arg("aperture_na"),
        py::arg("focus_distance_mm"), py::arg("depth_mm"), py::arg("focal_px"),
        py::arg("blur_coefficient"));
  m.def("modulation_grey", &imaging::ModulationGrey, py::arg("imaging"),
        py::arg("material"), py::arg("cos_theta_camera"),
        py::arg("cos_theta_projector"), py::arg("range_camera_mm"),
        py::arg("range_projector_mm"));
  m.def("phase_noise_rad", &imaging::PhaseNoiseRad, py::arg("steps"),
        py::arg("intensity_sigma_grey"), py::arg("modulation_grey"));
  m.def("sample_gaussian_offset", &imaging::SampleGaussianOffset,
        py::arg("covariance_mm2"), py::arg("tag"),
        py::arg("seed") = kDefaultSeed);
  m.def("analyze_heterodyne", &imaging::AnalyzeHeterodyne, py::arg("pattern"),
        py::arg("sigma_phi_rad"));
  m.def("codeword_margin_ratio", &imaging::CodewordMarginRatio,
        py::arg("alpha"), py::arg("beta"), py::arg("global_to_direct"));
  m.def("unwrap_residual_rad", &imaging::UnwrapResidualRad,
        py::arg("sigma_phi_rad"), py::arg("noise_gain"),
        py::arg("codeword_channel"));
  m.def("discontinuity_beyond_range", &imaging::DiscontinuityBeyondRange,
        py::arg("delta_columns_px"), py::arg("finest_period_px"));
  m.def("area_depth_sensitivity", &imaging::AreaDepthSensitivity,
        py::arg("depth_mm"), py::arg("baseline_mm"));

  // ---- T06 imaging forward-model vocabulary (P0-a1 skeleton) -------------
  py::enum_<CaptureFidelity>(m, "CaptureFidelity")
      .value("GEOMETRIC_APPROXIMATION", CaptureFidelity::kGeometricApproximation)
      .value("RADIOMETRIC", CaptureFidelity::kRadiometric)
      .value("FULL_PHASE", CaptureFidelity::kFullPhase)
      .export_values();

  py::enum_<MeasurementFailure>(m, "MeasurementFailure")
      .value("NONE", MeasurementFailure::kNone)
      .value("BEHIND_SENSOR", MeasurementFailure::kBehindSensor)
      .value("OUT_OF_DOF", MeasurementFailure::kOutOfDof)
      .value("OUT_OF_FOV", MeasurementFailure::kOutOfFov)
      .value("INCIDENCE", MeasurementFailure::kIncidence)
      .value("LOW_QUALITY", MeasurementFailure::kLowQuality)
      .value("BETWEEN_LINES", MeasurementFailure::kBetweenLines)
      .value("PROJECTOR_OUTSIDE_FOV", MeasurementFailure::kProjectorOutsideFov)
      .value("PROJECTOR_SHADOW", MeasurementFailure::kProjectorShadow)
      .value("FAN_NOT_REACHED", MeasurementFailure::kFanNotReached)
      .value("LOW_MODULATION", MeasurementFailure::kLowModulation)
      .value("LOW_CONTRAST", MeasurementFailure::kLowContrast)
      .value("SATURATED", MeasurementFailure::kSaturated)
      .value("UNWRAP_ORDER_AMBIGUITY", MeasurementFailure::kUnwrapOrderAmbiguity)
      .value("UNWRAP_RESIDUAL", MeasurementFailure::kUnwrapResidual)
      .value("DISCONTINUITY_BEYOND_RANGE",
             MeasurementFailure::kDiscontinuityBeyondRange)
      .value("DEFOCUS_BEYOND_LIMIT", MeasurementFailure::kDefocusBeyondLimit)
      .value("SPECULAR_GLARE", MeasurementFailure::kSpecularGlare)
      .value("INTERREFLECTION_LIMITED",
             MeasurementFailure::kInterreflectionLimited)
      .value("TRIANGULATION_DEGENERATE",
             MeasurementFailure::kTriangulationDegenerate)
      .value("CONFIG_INCOMPLETE", MeasurementFailure::kConfigIncomplete)
      .value("IMAGING_NOT_IMPLEMENTED", MeasurementFailure::kImagingNotImplemented)
      .value("NO_SURFACE_HIT", MeasurementFailure::kNoSurfaceHit)
      .value("SURFACE_MISMATCH", MeasurementFailure::kSurfaceMismatch)
      .export_values();
  m.def("measurement_failure_name", &MeasurementFailureName,
        py::arg("failure"));
  m.def("measurement_failure_from_reason", &MeasurementFailureFromReason,
        py::arg("reason"));

  py::enum_<FootprintBasis>(m, "FootprintBasis")
      .value("NOMINAL_PLANE", FootprintBasis::kNominalPlane)
      .value("SCENE_SURFACE", FootprintBasis::kSceneSurface)
      .export_values();

  py::class_<PinholeBlock>(m, "PinholeBlock")
      .def(py::init<>())
      .def_readwrite("width_px", &PinholeBlock::widthPx)
      .def_readwrite("height_px", &PinholeBlock::heightPx)
      .def_readwrite("fx_px", &PinholeBlock::fxPx)
      .def_readwrite("fy_px", &PinholeBlock::fyPx)
      .def_readwrite("cx_px", &PinholeBlock::cxPx)
      .def_readwrite("cy_px", &PinholeBlock::cyPx)
      .def_readwrite("k1", &PinholeBlock::k1)
      .def("serialize_json", [](const PinholeBlock& b) { return b.Serialize().dump(); });

  py::class_<ProjectorBlock>(m, "ProjectorBlock")
      .def(py::init<>())
      .def_readwrite("intrinsics", &ProjectorBlock::intrinsics)
      .def_readwrite("aperture_na", &ProjectorBlock::apertureNa)
      .def_readwrite("focus_distance_mm", &ProjectorBlock::focusDistanceMm)
      .def_readwrite("gamma", &ProjectorBlock::gamma)
      .def_readwrite("grey_levels", &ProjectorBlock::greyLevels)
      .def_readwrite("black_level_grey", &ProjectorBlock::blackLevelGrey);

  py::class_<CameraBlock>(m, "CameraBlock")
      .def(py::init<>())
      .def_readwrite("intrinsics", &CameraBlock::intrinsics)
      .def_readwrite("aperture_na", &CameraBlock::apertureNa)
      .def_readwrite("focus_distance_mm", &CameraBlock::focusDistanceMm)
      .def_readwrite("read_noise_grey", &CameraBlock::readNoiseGrey)
      .def_readwrite("full_well_grey", &CameraBlock::fullWellGrey)
      .def_readwrite("shot_noise_grey_ref", &CameraBlock::shotNoiseGreyRef)
      .def_readwrite("exposure_gain", &CameraBlock::exposureGain);

  py::enum_<PatternPlan::Kind>(m, "PatternKind")
      .value("PHASE_SHIFT", PatternPlan::Kind::kPhaseShift)
      .value("PHASE_SHIFT_WITH_CODEWORD",
             PatternPlan::Kind::kPhaseShiftWithCodeword)
      .export_values();

  py::class_<PatternPlan>(m, "PatternPlan")
      .def(py::init<>())
      .def_readwrite("kind", &PatternPlan::kind)
      .def_readwrite("steps", &PatternPlan::steps)
      .def_readwrite("periods_px", &PatternPlan::periodsPx)
      .def_readwrite("phase_offset_rad0", &PatternPlan::phaseOffsetRad0)
      .def_readwrite("codeword_bits", &PatternPlan::codewordBits)
      .def_readwrite("codeword_inverted", &PatternPlan::codewordInverted);

  py::class_<imaging::HeterodyneAnalysis>(m, "HeterodyneAnalysis")
      .def(py::init<>())
      .def_readwrite("t12", &imaging::HeterodyneAnalysis::t12)
      .def_readwrite("t23", &imaging::HeterodyneAnalysis::t23)
      .def_readwrite("t123", &imaging::HeterodyneAnalysis::t123)
      .def_readwrite("noise_gain", &imaging::HeterodyneAnalysis::noiseGain)
      .def_readwrite("margin_periods", &imaging::HeterodyneAnalysis::marginPeriods)
      .def_readwrite("valid", &imaging::HeterodyneAnalysis::valid);

  py::enum_<MaterialOptics::Brdf>(m, "Brdf")
      .value("LAMBERT", MaterialOptics::Brdf::kLambert)
      .value("PHONG", MaterialOptics::Brdf::kPhong)
      .export_values();

  py::class_<MaterialOptics>(m, "MaterialOptics")
      .def(py::init<>())
      .def_readwrite("brdf", &MaterialOptics::brdf)
      .def_readwrite("albedo", &MaterialOptics::albedo)
      .def_readwrite("specular_fraction", &MaterialOptics::specularFraction)
      .def_readwrite("roughness_rad", &MaterialOptics::roughnessRad);

  py::enum_<ImagingParams::Mode>(m, "ImagingMode")
      .value("GEOMETRIC_PROXY", ImagingParams::Mode::kGeometricProxy)
      .value("RADIOMETRIC", ImagingParams::Mode::kRadiometric)
      .export_values();

  py::class_<ImagingParams>(m, "ImagingParams")
      .def(py::init<>())
      .def_readwrite("projector", &ImagingParams::projector)
      .def_readwrite("camera", &ImagingParams::camera)
      .def_readwrite("pattern", &ImagingParams::pattern)
      .def_readwrite("default_material", &ImagingParams::defaultMaterial)
      .def_readwrite("modulation_min_grey", &ImagingParams::modulationMinGrey)
      .def_readwrite("contrast_min_ratio", &ImagingParams::contrastMinRatio)
      .def_readwrite("saturation_grey", &ImagingParams::saturationGrey)
      .def_readwrite("ambient_offset_grey", &ImagingParams::ambientOffsetGrey)
      .def_readwrite("interreflection_k", &ImagingParams::interreflectionK)
      .def_readwrite("unwrap_margin_div", &ImagingParams::unwrapMarginDiv)
      .def_readwrite("modulation_reference_grey",
                     &ImagingParams::modulationReferenceGrey)
      .def_readwrite("quality_reference_mm", &ImagingParams::qualityReferenceMm)
      .def_readwrite("blur_coefficient", &ImagingParams::blurCoefficient)
      .def_readwrite("reference_distance_mm",
                     &ImagingParams::referenceDistanceMm)
      .def_readwrite("interreflection_phase_rad",
                     &ImagingParams::interreflectionPhaseRad)
      .def_readwrite("calib_baseline_sigma_mm",
                     &ImagingParams::calibBaselineSigmaMm)
      .def_readwrite("calib_rotation_sigma_rad",
                     &ImagingParams::calibRotationSigmaRad)
      .def_readwrite("calib_focal_sigma_px", &ImagingParams::calibFocalSigmaPx)
      .def_readwrite("mode", &ImagingParams::mode)
      .def("serialize_json", [](const ImagingParams& p) { return p.Serialize().dump(); });

  py::enum_<MeasurementPrediction::Availability>(m, "MeasurementAvailability")
      .value("NOT_PROVIDED", MeasurementPrediction::Availability::kNotProvided)
      .value("GEOMETRIC_APPROXIMATION",
             MeasurementPrediction::Availability::kGeometricApproximation)
      .value("RADIOMETRIC", MeasurementPrediction::Availability::kRadiometric)
      .value("FULL_PHASE", MeasurementPrediction::Availability::kFullPhase)
      .export_values();

  py::class_<MeasurementPrediction>(m, "MeasurementPrediction")
      .def(py::init<>())
      .def_readwrite("availability", &MeasurementPrediction::availability)
      .def_readwrite("measurable", &MeasurementPrediction::measurable)
      .def_readwrite("reason", &MeasurementPrediction::reason)
      .def_readwrite("quality", &MeasurementPrediction::quality)
      .def_readwrite("depth_mm", &MeasurementPrediction::depthMm)
      .def_readwrite("background_grey", &MeasurementPrediction::backgroundGrey)
      .def_readwrite("modulation_grey", &MeasurementPrediction::modulationGrey)
      .def_readwrite("phase_noise_rad", &MeasurementPrediction::phaseNoiseRad)
      .def_readwrite("unwrap_margin_periods",
                     &MeasurementPrediction::unwrapMarginPeriods)
      .def_readwrite("unwrap_noise_gain",
                     &MeasurementPrediction::unwrapNoiseGain)
      .def_readwrite("phase_order_fraction",
                     &MeasurementPrediction::phaseOrderFraction)
      .def_readwrite("worst_bit_margin_ratio",
                     &MeasurementPrediction::worstBitMarginRatio)
      .def_readwrite("unwrap_residual_rad",
                     &MeasurementPrediction::unwrapResidualRad)
      .def_readwrite("incidence_rad", &MeasurementPrediction::incidenceRad)
      .def_readwrite("projector_incidence_rad",
                     &MeasurementPrediction::projectorIncidenceRad)
      .def_readwrite("ray_norm", &MeasurementPrediction::rayNorm)
      .def_readwrite("covariance_mm2", &MeasurementPrediction::covarianceMm2)
      .def_readwrite("bias_mm", &MeasurementPrediction::biasMm)
      .def_readwrite("bias_normal_mm", &MeasurementPrediction::biasNormalMm)
      .def_readwrite("sigma_normal_mm", &MeasurementPrediction::sigmaNormalMm)
      .def_readwrite("lateral_limit_mm", &MeasurementPrediction::lateralLimitMm)
      .def("variance_terms_json", [](const MeasurementPrediction& p) {
        return p.varianceTerms.dump();
      })
      .def("bias_terms_json", [](const MeasurementPrediction& p) {
        return p.biasTerms.dump();
      })
      .def("serialize_json", [](const MeasurementPrediction& p) {
        return p.Serialize().dump();
      });

  py::class_<CaptureResult>(m, "CaptureResult")
      .def(py::init<>())
      .def_readwrite("availability", &CaptureResult::availability)
      .def_readwrite("valid_count", &CaptureResult::validCount)
      .def_readwrite("invalid_count", &CaptureResult::invalidCount)
      .def_readwrite("footprint", &CaptureResult::footprint)
      .def_readwrite("measured_points", &CaptureResult::measuredPoints)
      .def_readwrite("sampled_points", &CaptureResult::sampledPoints)
      .def_readwrite("covariance_mm2", &CaptureResult::covarianceMm2)
      .def_readwrite("bias_mm", &CaptureResult::biasMm)
      .def_readwrite("phase_absolute_rad", &CaptureResult::phaseAbsoluteRad)
      .def_readwrite("failure_code", &CaptureResult::failureCode)
      .def_readwrite("failure_reason", &CaptureResult::failureReason)
      .def("summary_json", [](const CaptureResult& c) { return c.summary.dump(); })
      .def_readwrite("model_diagnostic", &CaptureResult::modelDiagnostic)
      .def_readwrite("model_status", &CaptureResult::modelStatus)
      .def("serialize_json", [](const CaptureResult& c) { return c.Serialize().dump(); });

  py::class_<Measurability>(m, "Measurability")
      .def(py::init<>())
      .def_readwrite("measurable", &Measurability::measurable)
      .def_readwrite("quality", &Measurability::quality)
      .def_readwrite("reason", &Measurability::reason)
      .def("serialize_json",
           [](const Measurability& value) { return value.Serialize().dump(); });

  py::class_<Footprint>(m, "Footprint")
      .def(py::init<>())
      .def_readwrite("points", &Footprint::points)
      .def_readwrite("normals", &Footprint::normals)
      .def_readwrite("phases", &Footprint::phases)
      .def_readwrite("phase", &Footprint::phase)
      .def("serialize_json",
           [](const Footprint& value) { return value.Serialize().dump(); });

  py::class_<AreaSensorParams>(m, "AreaSensorParams")
      .def(py::init<>())
      .def_readwrite("fov_width_deg", &AreaSensorParams::fovWidthDeg)
      .def_readwrite("fov_height_deg", &AreaSensorParams::fovHeightDeg)
      .def_readwrite("dof_min_mm", &AreaSensorParams::dofMinMm)
      .def_readwrite("dof_max_mm", &AreaSensorParams::dofMaxMm)
      .def_readwrite("working_distance_mm", &AreaSensorParams::workingDistanceMm)
      .def_readwrite("max_incidence_deg", &AreaSensorParams::maxIncidenceDeg)
      .def_readwrite("accuracy_mm", &AreaSensorParams::accuracyMm)
      .def_readwrite("frame_width_mm", &AreaSensorParams::frameWidthMm)
      .def_readwrite("frame_height_mm", &AreaSensorParams::frameHeightMm)
      .def_readwrite("grid_cols", &AreaSensorParams::gridCols)
      .def_readwrite("grid_rows", &AreaSensorParams::gridRows)
      .def_readwrite("frame_width_station", &AreaSensorParams::frameWidthStation)
      .def_readwrite("projector_baseline_mm",
                     &AreaSensorParams::projectorBaselineMm)
      .def_readwrite("dof_from_config", &AreaSensorParams::dofFromConfig)
      .def_readwrite("swath_from_config", &AreaSensorParams::swathFromConfig)
      .def_static("from_config", [](const std::string& text) {
        return MakeAreaSensorFromConfig(text)->params();
      });

  py::class_<MultiLineSensorParams>(m, "MultiLineSensorParams")
      .def(py::init<>())
      .def_readwrite("line_count", &MultiLineSensorParams::lineCount)
      .def_readwrite("line_spacing_deg", &MultiLineSensorParams::lineSpacingDeg)
      .def_readwrite("sweep_steps", &MultiLineSensorParams::sweepSteps)
      .def_readwrite("stripe_width_mm", &MultiLineSensorParams::stripeWidthMm)
      .def_readwrite("dof_min_mm", &MultiLineSensorParams::dofMinMm)
      .def_readwrite("dof_max_mm", &MultiLineSensorParams::dofMaxMm)
      .def_readwrite("working_distance_mm",
                     &MultiLineSensorParams::workingDistanceMm)
      .def_readwrite("max_incidence_deg",
                     &MultiLineSensorParams::maxIncidenceDeg)
      .def_readwrite("accuracy_mm", &MultiLineSensorParams::accuracyMm)
      .def_readwrite("frame_width_mm", &MultiLineSensorParams::frameWidthMm)
      .def_readwrite("frame_height_mm", &MultiLineSensorParams::frameHeightMm)
      .def_readwrite("phase_steps", &MultiLineSensorParams::phaseSteps)
      .def_readwrite("footprint_cols", &MultiLineSensorParams::footprintCols)
      .def_readwrite("footprint_rows", &MultiLineSensorParams::footprintRows)
      .def_readwrite("frame_width_station",
                     &MultiLineSensorParams::frameWidthStation)
      .def_readwrite("dof_from_config", &MultiLineSensorParams::dofFromConfig)
      .def_readwrite("line_gauge_from_config",
                     &MultiLineSensorParams::lineGaugeFromConfig)
      .def_static("from_config", [](const std::string& text) {
        return MakeMultiLineSensorFromConfig(text)->params();
      });

  py::class_<SensorModel, std::unique_ptr<SensorModel>>(m, "SensorModel")
      .def("type", &SensorModel::type)
      .def("is_measurable", &SensorModel::isMeasurable)
      .def("projector_shadowed", &SensorModel::projectorShadowed,
           py::arg("p_world"), py::arg("sensor_pose"), py::arg("scene"),
           py::arg("fidelity"))
      .def("sample_footprint", &SensorModel::sampleFootprint)
      .def("set_fidelity", &SensorModel::setFidelity)
      .def("fidelity_set", &SensorModel::fidelitySet)
      .def("predict_measurement", &SensorModel::predictMeasurement,
           py::arg("p_world"), py::arg("n_world"), py::arg("sensor_pose"),
           py::arg("fidelity"))
      .def("simulate_capture", &SensorModel::simulateCapture,
           py::arg("sensor_pose"), py::arg("scene"), py::arg("fidelity"))
      .def("set_imaging", &SensorModel::setImaging, py::arg("params"))
      .def("imaging", &SensorModel::imaging,
           py::return_value_policy::reference_internal);

  py::class_<AreaStructuredLightSensor, SensorModel>(m,
                                                     "AreaStructuredLightSensor")
      .def(py::init<AreaSensorParams>(), py::arg("params"))
      .def("params", &AreaStructuredLightSensor::params);

  py::class_<MultiLineStructuredLightSensor, SensorModel>(
      m, "MultiLineStructuredLightSensor")
      .def(py::init<MultiLineSensorParams>(), py::arg("params"))
      .def("params", &MultiLineStructuredLightSensor::params)
      .def("set_phase", &MultiLineStructuredLightSensor::setPhase)
      .def("phase", &MultiLineStructuredLightSensor::phase);

  m.def("make_area_sensor", &MakeAreaSensorFromConfig, py::arg("sensors_json"));
  m.def("make_multiline_sensor", &MakeMultiLineSensorFromConfig,
        py::arg("sensors_json"));

  py::class_<CoverageReport>(m, "CoverageReport")
      .def(py::init<>())
      .def_readwrite("per_target_coverage", &CoverageReport::perTargetCoverage)
      .def_readwrite("global_coverage", &CoverageReport::globalCoverage)
      .def_readwrite("uncovered_point_ids", &CoverageReport::uncoveredPointIds)
      .def_readwrite("selected_pose_indices",
                     &CoverageReport::selectedPoseIndices)
      .def_readwrite("selected_poses", &CoverageReport::selectedPoses)
      .def_readwrite("per_point_covered", &CoverageReport::perPointCovered)
      .def_readwrite("per_point_best_quality",
                     &CoverageReport::perPointBestQuality)
      .def_readwrite("per_point_best_sigma_mm",
                     &CoverageReport::perPointBestSigmaMm)
      .def_readwrite("per_point_worst_failure",
                     &CoverageReport::perPointWorstFailure)
      .def_readwrite("imaging_diagnostic", &CoverageReport::imagingDiagnostic)
      .def_readwrite("per_pose_gain", &CoverageReport::perPoseGain)
      .def_readwrite("sweep_phases_used", &CoverageReport::sweepPhasesUsed)
      .def_readwrite("backend_name", &CoverageReport::backendName)
      .def_readwrite("dispatch_log_json", &CoverageReport::dispatchLogJson)
      .def_readwrite("diagnostic", &CoverageReport::diagnostic)
      .def_readwrite("footprint_basis", &CoverageReport::footprintBasis)
      .def_readwrite("standoff_deviation_mm", &CoverageReport::standoffDeviationMm)
      .def("to_json", [](const CoverageReport& report) {
        return report.ToJson().dump();
      });

  py::class_<CoverageEvaluator, std::unique_ptr<CoverageEvaluator>>(
      m, "CoverageEvaluator")
      .def("evaluate", &CoverageEvaluator::evaluate)
      .def("use_backend", &CoverageEvaluator::useBackend)
      .def("backend_name", &CoverageEvaluator::backendName)
      .def("dispatch_log_json", &CoverageEvaluator::dispatchLogJson)
      .def("set_travel_cost_weight", &CoverageEvaluator::setTravelCostWeight)
      .def("travel_cost_weight", &CoverageEvaluator::travelCostWeight);

  py::class_<AreaCoverageEvaluator, CoverageEvaluator>(m,
                                                       "AreaCoverageEvaluator")
      .def(py::init<>());
  py::class_<MultiLineCoverageEvaluator, CoverageEvaluator>(
      m, "MultiLineCoverageEvaluator")
      .def(py::init<>());
  py::class_<CoverageEvaluatorFactory>(m, "CoverageEvaluatorFactory")
      .def_static("create", &CoverageEvaluatorFactory::create);

  py::class_<VisibilityResult>(m, "VisibilityResult")
      .def(py::init<>())
      .def_readwrite("ok", &VisibilityResult::ok)
      .def_readwrite("visible_marker_ids", &VisibilityResult::visibleMarkerIds)
      .def_readwrite("count", &VisibilityResult::count)
      .def_readwrite("non_coplanar", &VisibilityResult::nonCoplanar)
      .def_readwrite("fail_reason", &VisibilityResult::failReason)
      .def_readwrite("probability", &VisibilityResult::probability)
      .def_readwrite("fim_rank", &VisibilityResult::rank)
      .def_readwrite("log_det_fim", &VisibilityResult::logDetFim)
      .def_readwrite("gdop", &VisibilityResult::gdop)
      .def_readwrite("min_eigenvalue_mm", &VisibilityResult::minEigenvalueMm)
      .def_readwrite("backend_name", &VisibilityResult::backendName)
      .def_readwrite("effective_thresholds", &VisibilityResult::effectiveThresholds)
      .def("to_json",
           [](const VisibilityResult& value) { return value.ToJson().dump(); });

  py::class_<VisibilityFilterReport>(m, "VisibilityFilterReport")
      .def(py::init<>())
      .def_readwrite("visible", &VisibilityFilterReport::visible)
      .def_readwrite("rejected_reasons",
                     &VisibilityFilterReport::rejectedReasons)
      .def_readwrite("rejected_indices",
                     &VisibilityFilterReport::rejectedIndices)
      .def_readwrite("reason_counts", &VisibilityFilterReport::reasonCounts)
      .def_readwrite("effective_thresholds",
                     &VisibilityFilterReport::effectiveThresholds)
      .def_readwrite("warnings", &VisibilityFilterReport::warnings)
      .def_readwrite("dispatch_log_json",
                     &VisibilityFilterReport::dispatchLogJson)
      .def("to_json", [](const VisibilityFilterReport& value) {
        return value.ToJson().dump();
      });

  py::class_<TrackerVisibilityChecker>(m, "TrackerVisibilityChecker")
      .def(py::init<const std::string&>(), py::arg("backend") = "cpu")
      .def("is_pose_visible", &TrackerVisibilityChecker::isPoseVisible)
      .def("filter_candidates", &TrackerVisibilityChecker::filterCandidates)
      .def("filter_candidates_detailed",
           &TrackerVisibilityChecker::filterCandidatesDetailed)
      .def("add_camera", &TrackerVisibilityChecker::addCamera)
      .def("set_backend", &TrackerVisibilityChecker::setBackend)
      .def("use_configured_cameras",
           &TrackerVisibilityChecker::useConfiguredCameras)
      .def("set_tracker_extrinsic",
           &TrackerVisibilityChecker::setTrackerExtrinsic)
      .def("set_cage_to_sensor", &TrackerVisibilityChecker::setCageToSensor)
      .def("set_cage_markers_are_local",
           &TrackerVisibilityChecker::setCageMarkersAreLocal)
      .def("set_required_cameras",
           &TrackerVisibilityChecker::setRequiredCameras)
      .def("set_n_min", &TrackerVisibilityChecker::setNMin)
      .def("set_noncoplanarity_threshold",
           &TrackerVisibilityChecker::setNoncoplanarityThreshold)
      .def("set_marker_dropout_probability",
           &TrackerVisibilityChecker::setMarkerDropoutProbability)
      .def("backend_name", &TrackerVisibilityChecker::backendName)
      .def("dispatch_log_json", &TrackerVisibilityChecker::dispatchLogJson)
      .def("camera_count", &TrackerVisibilityChecker::cameraCount);

  // `py::overload_cast` pins this binding to the level-taking overload now that
  // a profile-taking one exists; a bare `&MakeTrackerVisibilityChecker` is
  // ambiguous. The bound name, the argument names, their order and the default
  // are unchanged -- cli.py's four positional arguments still land here.
  m.def("make_tracker_visibility_checker",
        py::overload_cast<const std::string&, const std::string&,
                          const std::string&, const std::string&>(
            &MakeTrackerVisibilityChecker),
        py::arg("cell_json"), py::arg("fidelity_json"), py::arg("level"),
        py::arg("backend") = "cpu");
  // A separate Python name rather than a second overload on the name above.
  // Python cannot tell two same-name overloads apart, so a caller that passes
  // the wrong argument would only find out at run time, from a TypeError in an
  // unrelated line. Reusing a resolved profile deserves its own name.
  m.def("make_tracker_visibility_checker_with_profile",
        py::overload_cast<const std::string&, const FidelityProfile&,
                          const std::string&>(&MakeTrackerVisibilityChecker),
        py::arg("cell_json"), py::arg("profile"), py::arg("backend") = "cpu");
  m.def("make_fidelity_profile_json", &MakeFidelityProfileJson,
        py::arg("fidelity_json"), py::arg("level"));
  // The only way to obtain a `FidelityProfile` from configuration. Returning the
  // object (rather than JSON text that the caller re-assembles field by field)
  // is what makes every one of the profile's members travel together: the
  // previous JSON-text-only surface forced `scenario.py` to copy members by
  // hand, and 9 of 17 were quietly dropped, `optical_degradation` among them.
  m.def(
      "make_fidelity_profile",
      [](const std::string& fidelityJson, const std::string& level) {
        return MakeFidelityFromConfig(fidelityJson, level, nullptr);
      },
      py::arg("fidelity_json"), py::arg("level"));
  m.def("fidelity_profile_json_of", &FidelityProfileJsonOf, py::arg("profile"));
  // One config-resolution pass with both outlets: the human warnings and the
  // structured sources table, rendered from the same records.
  m.def("resolve_config_warnings", &ResolveConfigWarningsDict,
        py::arg("cell_json"), py::arg("sensors_json"), py::arg("fidelity_json"),
        py::arg("level"));
  // Read-only view of `kConfigScopes`, so the closed set has a source other than
  // the document that describes it. Adding a namespace without registering it
  // here (or registering one without documenting it) now fails a test instead of
  // forking silently.
  m.def("config_scopes", &ConfigScopes,
        "The configuration namespaces the resolver recognises, in priority "
        "order (longest prefix first).");

  py::class_<JointSpec>(m, "JointSpec")
      .def(py::init<>())
      .def_readwrite("q_min_rad", &JointSpec::qMinRad)
      .def_readwrite("q_max_rad", &JointSpec::qMaxRad)
      .def_readwrite("dh_or_urdf_ref", &JointSpec::dhOrUrdfRef);

  py::class_<DhParameters>(m, "DhParameters")
      .def(py::init<>())
      .def_readwrite("a_mm", &DhParameters::aMm)
      .def_readwrite("alpha_rad", &DhParameters::alphaRad)
      .def_readwrite("d_mm", &DhParameters::dMm)
      .def_readwrite("theta_offset_rad", &DhParameters::thetaOffsetRad);

  py::class_<ChainJoint>(m, "ChainJoint")
      .def(py::init<>())
      .def_readwrite("fixed_before", &ChainJoint::fixedBefore)
      .def_readwrite("fixed_after", &ChainJoint::fixedAfter)
      .def_readwrite("axis", &ChainJoint::axis)
      .def_readwrite("offset", &ChainJoint::offset)
      .def_readwrite("q_min", &ChainJoint::qMin)
      .def_readwrite("q_max", &ChainJoint::qMax)
      .def_readwrite("revolute", &ChainJoint::revolute);

  py::class_<IkSettings>(m, "IkSettings")
      .def(py::init<>())
      .def_readwrite("tolerance_mm", &IkSettings::toleranceMm)
      .def_readwrite("max_iterations", &IkSettings::maxIterations)
      .def_readwrite("damping", &IkSettings::damping)
      .def_readwrite("max_step_rad", &IkSettings::maxStepRad)
      .def_readwrite("finite_difference_step",
                     &IkSettings::finiteDifferenceStep);

  py::class_<KinematicChain>(m, "KinematicChain")
      .def(py::init<>())
      .def("set_joints", &KinematicChain::setJoints)
      .def("set_from_dh", &KinematicChain::setFromDH)
      .def("set_joint_limits", &KinematicChain::setJointLimits)
      .def("set_tool_transform",
           [](KinematicChain& chain, const Eigen::Matrix4d& matrix) {
             Isometry3d transform = Isometry3d::Identity();
             transform.matrix() = matrix;
             chain.setToolTransform(transform);
           })
      .def("set_ik_settings", &KinematicChain::setIkSettings)
      .def_static("from_parsed_urdf_json", &ChainFromParsedUrdfJson)
      .def_static("from_simulation_config",
                  &KinematicChain::FromSimulationConfig)
      .def("forward_kinematics", &KinematicChain::forwardKinematics)
      // Batch TCP transforms as an (N, 16) matrix of row-major 4x4 blocks:
      // the sampler's 320k-pose sweeps otherwise pay one Python/KinematicChain
      // binding round-trip plus a Pose -> Isometry conversion per row.
      .def(
          "forward_kinematics_batch",
          [](const KinematicChain& chain,
             const Eigen::Ref<const Eigen::MatrixXd>& joints) {
            if (joints.cols() !=
                static_cast<Eigen::Index>(chain.dof())) {
              throw std::invalid_argument(
                  "joints columns must equal chain DOF");
            }
            const Eigen::Index rows = joints.rows();
            Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> out(rows,
                                                                      16);
            for (Eigen::Index row = 0; row < rows; ++row) {
              const VecXd q = joints.row(row).transpose();
              const Eigen::Matrix4d matrix =
                  PoseMatrix4(chain.forwardKinematics(q));
              for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                  out(row, r * 4 + c) = matrix(r, c);
                }
              }
            }
            return out;
          },
          py::arg("joints"))
      .def("inverse_kinematics", &KinematicChain::inverseKinematics)
      .def("within_limits", &KinematicChain::withinLimits)
      .def("add_external_axis", &KinematicChain::addExternalAxis)
      .def("external_axis_count", &KinematicChain::externalAxisCount)
      .def("apply_external_axes", &KinematicChain::applyExternalAxes)
      .def("dof", &KinematicChain::dof)
      .def("link_frames", [](const KinematicChain& chain, const VecXd& q) {
        return LinkFramesToMatrices(chain.linkFrames(q));
      })
      .def("to_json",
           [](const KinematicChain& chain) { return chain.ToJson().dump(); });

  // Workpiece-side rigid helpers (ADR-001). The arm chain and its frozen JSON
  // keys stay exactly as they were.
  m.def("carries_workpiece", &CarriesWorkpiece, py::arg("axis"));
  // Eigen::Isometry3d has no pybind11 caster in this module; reuse the existing
  // 4x4 matrix bridge so callers always see plain numpy arrays.
  m.def("workpiece_object_transform",
        [](const ExternalAxisSpecVec& axes, const DoubleVec& values) {
          return PoseMatrix4(
              Pose::FromIsometry(WorkpieceObjectTransform(axes, values)));
        },
        py::arg("axes"), py::arg("values"));
  m.def("transform_scene_workpiece",
        [](const Scene& scene, const Eigen::Matrix4d& matrix) {
          return TransformSceneWorkpiece(
              scene, PoseFromMatrix4(matrix).ToIsometry());
        },
        py::arg("scene"), py::arg("transform"));
  m.def("transform_detection_targets",
        [](const std::vector<DetectionTarget>& targets,
           const Eigen::Matrix4d& matrix) {
          return TransformDetectionTargets(
              targets, PoseFromMatrix4(matrix).ToIsometry());
        },
        py::arg("targets"), py::arg("transform"));

  // =======================================================================
  // T04-1 collision kernel: dependency-free geometric primitives, the
  // self-built BVH CollisionChecker (D14), and the KinematicChain link-frame
  // extension it consumes. Planner / trajectory output remain T04-2 / T05.
  // =======================================================================
  m.def("t04_info", []() {
    return std::string("inspect_core T04-1 collision | primitives=eigen_only | "
                       "bvh=flat_array_median_split | modes=fast|balanced|"
                       "precise | ccd=swept_capsule");
  });

  py::module_ geomModule = m.def_submodule(
      "geom", "Dependency-free geometric predicates (T04 collision kernel).");

  geomModule.def("point_triangle_distance", &geom::PointTriangleDistance,
                 py::arg("p"), py::arg("a"), py::arg("b"), py::arg("c"),
                 "Closest distance between a point and a triangle (mm).");
  geomModule.def(
      "segment_triangle_intersect",
      [](const Vec3& p0, const Vec3& p1, const Vec3& a, const Vec3& b,
         const Vec3& c) {
        double t = 0.0;
        const bool hit = geom::SegmentTriangleIntersect(p0, p1, a, b, c, &t);
        return py::make_tuple(hit, t);
      },
      py::arg("p0"), py::arg("p1"), py::arg("a"), py::arg("b"), py::arg("c"),
      "Returns (hit, t) with t the normalised segment parameter of the "
      "crossing point (clamped to [0, 1]); t is 0.0 when hit is False.");
  geomModule.def("segment_segment_distance", &geom::SegmentSegmentDistance,
                 py::arg("p0"), py::arg("p1"), py::arg("q0"), py::arg("q1"),
                 "Closest distance between two segments (mm).");
  geomModule.def("capsule_aabb_overlap", &geom::CapsuleAabbOverlap,
                 py::arg("cap_a"), py::arg("cap_b"), py::arg("radius"),
                 py::arg("aabb_min"), py::arg("aabb_max"),
                 "Conservative capsule vs AABB overlap test (slab method).");
  geomModule.def("capsule_triangle_distance", &geom::CapsuleTriangleDistance,
                 py::arg("cap_a"), py::arg("cap_b"), py::arg("radius"),
                 py::arg("a"), py::arg("b"), py::arg("c"),
                 "Signed capsule vs triangle distance (negative = penetration "
                 "depth).");
  geomModule.def("point_aabb_distance", &geom::PointAabbDistance,
                 py::arg("p"), py::arg("aabb_min"), py::arg("aabb_max"));
  geomModule.def("segment_aabb_lower_bound",
                 &geom::SegmentAabbDistanceLowerBound, py::arg("p0"),
                 py::arg("p1"), py::arg("aabb_min"), py::arg("aabb_max"));

  py::enum_<CollisionMode>(m, "CollisionMode")
      .value("FAST", CollisionMode::kFast)
      .value("BALANCED", CollisionMode::kBalanced)
      .value("PRECISE", CollisionMode::kPrecise)
      .export_values();

  m.def("collision_mode_from_fidelity", &CollisionModeFromFidelity,
        py::arg("level"),
        "Maps the project-wide fidelity level onto the collision tier "
        "(low->fast, mid->balanced, high->precise).");

  py::class_<LinkCapsule>(m, "LinkCapsule")
      .def(py::init<>())
      .def_readwrite("link_index", &LinkCapsule::linkIndex)
      .def_readwrite("a", &LinkCapsule::a)
      .def_readwrite("b", &LinkCapsule::b)
      .def_readwrite("radius_mm", &LinkCapsule::radiusMm)
      .def("is_valid", &LinkCapsule::IsValid);

  py::class_<CollisionQuery>(m, "CollisionQuery")
      .def(py::init<>())
      .def_readwrite("capsules", &CollisionQuery::capsules)
      .def_readwrite("safety_margin_mm", &CollisionQuery::safetyMarginMm)
      .def_readwrite("mode", &CollisionQuery::mode);

  py::class_<CollisionHit>(m, "CollisionHit")
      .def(py::init<>())
      .def_readwrite("collided", &CollisionHit::collided)
      .def_readwrite("min_distance_mm", &CollisionHit::minDistanceMm)
      .def_readwrite("link_index", &CollisionHit::linkIndex)
      .def_readwrite("mesh_index", &CollisionHit::meshIndex)
      .def_readwrite("triangle_index", &CollisionHit::triangleIndex)
      .def_readwrite("self_collision", &CollisionHit::selfCollision)
      .def_readwrite("proof_status", &CollisionHit::proofStatus)
      .def_readwrite("collision_sources", &CollisionHit::collisionSources)
      .def_readwrite("checked_scope", &CollisionHit::checkedScope)
      .def_readwrite("unmodeled_entities", &CollisionHit::unmodeledEntities)
      .def_readwrite("strict_ccd", &CollisionHit::strictCcd)
      .def("to_json",
           [](const CollisionHit& hit) { return hit.ToJson().dump(); });

  py::class_<CollisionChecker>(m, "CollisionChecker")
      .def(py::init<const Scene&>(), py::arg("scene"), py::keep_alive<1, 2>())
      .def(py::init<const Scene&, const DoubleVec&>(), py::arg("scene"),
           py::arg("link_radii_mm"), py::keep_alive<1, 2>())
      .def_static("from_config", &CollisionChecker::FromConfig, py::arg("scene"),
                  py::arg("robot_json"), py::keep_alive<0, 1>())
      .def("set_link_radii", &CollisionChecker::setLinkRadii,
           py::arg("link_radii_mm"))
      .def("link_radii", &CollisionChecker::linkRadii)
      .def("link_radii_specified", &CollisionChecker::linkRadiiSpecified)
      .def("expected_link_count", &CollisionChecker::expectedLinkCount)
      .def("set_safety_margin_mm", &CollisionChecker::setSafetyMarginMm,
           py::arg("safety_margin_mm"))
      .def("safety_margin_mm", &CollisionChecker::safetyMarginMm)
      .def("tool_envelope_length_mm", &CollisionChecker::toolEnvelopeLengthMm)
      .def("self_collision_enabled", &CollisionChecker::selfCollisionEnabled)
      .def("set_self_collision_enabled",
           &CollisionChecker::setSelfCollisionEnabled, py::arg("enabled"))
      .def("set_tool_envelope_length_mm", &CollisionChecker::setToolEnvelopeLengthMm,
           py::arg("length_mm"))
      .def("set_default_mode", &CollisionChecker::setDefaultMode,
           py::arg("mode"))
      .def("default_mode", &CollisionChecker::defaultMode)
      .def("make_query", &CollisionChecker::makeQuery, py::arg("capsules"))
      .def("build_link_capsules",
           [](const CollisionChecker& self,
              const std::vector<Eigen::Matrix4d>& linkFrames,
              double sensorOffsetMm) {
             return self.buildLinkCapsules(MatricesToLinkFrames(linkFrames),
                                           sensorOffsetMm);
           },
           py::arg("link_frames"), py::arg("sensor_offset_mm") = 0.0)
      .def("build", &CollisionChecker::build)
      .def("built", &CollisionChecker::built)
      .def("query",
           [](const CollisionChecker& self, const CollisionQuery& query) {
             ValidateCollisionMode(query.mode);
             return self.query(query);
           },
           py::arg("query"))
      .def("query_scene_only",
           [](const CollisionChecker& self, const CollisionQuery& query) {
             ValidateCollisionMode(query.mode);
             return self.querySceneOnly(query);
           },
           py::arg("query"))
      .def("query_scene_clear", [](const CollisionChecker& self, const CollisionQuery& query) {
        ValidateCollisionMode(query.mode);
        return self.sceneClear(query);
      }, py::arg("query"))
      .def("self_collision_clear", [](const CollisionChecker& self, const std::vector<LinkCapsule>& capsules, double marginMm) {
        return self.selfCollisionClear(capsules, marginMm);
      }, py::arg("capsules"), py::arg("margin_mm") = 0.0)
      .def("query_brute_force",
           [](const CollisionChecker& self, const CollisionQuery& query) {
             ValidateCollisionMode(query.mode);
             return self.queryBruteForce(query);
           },
           py::arg("query"))
      .def("query_swept",
           [](const CollisionChecker& self, const CollisionQuery& prev,
              const CollisionQuery& curr) {
             ValidateCollisionMode(prev.mode);
             ValidateCollisionMode(curr.mode);
             return self.querySwept(prev, curr);
           },
           py::arg("prev"), py::arg("curr"))
      .def("bvh_node_count", &CollisionChecker::bvhNodeCount)
      .def("triangle_count", &CollisionChecker::triangleCount);

  // =======================================================================
  // T04-2a/2b/2c planning layer: trajectory type contract (docs/design/03 §2),
  // the sequential station planner (L1 replay / L2 ordering / L3 joint-space
  // straight line + bisection + RRT-Connect + shortcut), and T04-2c external
  // axis discretisation (docs/design/03 §6).
  // =======================================================================
  m.def("t04_planner_info", []() {
    return std::string("inspect_core T04-2b planner | name=sequential_station | "
                       "L1=policy_replay(coverage_report) | "
                       "L2=held_karp|nearest_neighbor+2opt | "
                       "L3=joint_linear+bisection+rrt_connect+shortcut+"
                       "external_axis | "
                       "rrt_fallback=T04-2b | external_axis=T04-2c");
  });

  py::class_<Waypoint>(m, "Waypoint")
      .def(py::init<>())
      .def_readwrite("q", &Waypoint::q)
      .def_readwrite("sensor_pose", &Waypoint::sensorPose)
      .def_readwrite("source_pose_index", &Waypoint::sourcePoseIndex)
      .def_readwrite("is_measurement", &Waypoint::isMeasurement)
      .def_readwrite("cumulative_coverage", &Waypoint::cumulativeCoverage)
      .def_readwrite("coverage_gain", &Waypoint::coverageGain)
      .def_readwrite("travel_from_prev_mm", &Waypoint::travelFromPrevMm)
      // T04-2c: values of the enabled external axes in declaration order
      // (kLinear in mm, kRotational in rad). Empty when no axis is enabled; the
      // JSON key is always present (an empty array), never omitted.
      .def_readwrite("external_axis_values", &Waypoint::externalAxisValues)
      .def("to_json", [](const Waypoint& value) {
        return value.ToJson().dump();
      });

  // --- T14 time parameterisation: side channel, like last_timing below. ---
  // MotionTiming is NOT a field of Trajectory and never appears in
  // Trajectory.to_json() (byte stability). Waypoint/Trajectory deliberately
  // have no py::dynamic_attr(), so timing cannot be attached to a waypoint.
  py::enum_<TimeLawMethod>(m, "TimeLawMethod")
      .value("off", TimeLawMethod::kOff)
      .value("trapezoidal", TimeLawMethod::kTrapezoidal)
      .value("scurve", TimeLawMethod::kScurve);
  py::class_<MotionTiming>(m, "MotionTiming")
      .def(py::init<>())
      .def_readwrite("method", &MotionTiming::method)
      .def_readwrite("status", &MotionTiming::status)
      .def_readwrite("skip_reason", &MotionTiming::skipReason)
      .def_readwrite("source", &MotionTiming::source)
      .def_readwrite("total_duration_s", &MotionTiming::totalDurationS)
      .def_readwrite("waypoint_times_s", &MotionTiming::waypointTimesS)
      .def("to_json", [](const MotionTiming& value) { return value.ToJson().dump(); });
  m.def("compute_time_law", &ComputeTimeLaw, py::arg("trajectory"), py::arg("method"),
        py::arg("velocity_max_rad_s"), py::arg("acceleration_max_rad_s2"),
        py::arg("jerk_max_rad_s3"),
        "Time parameterisation computed from an existing trajectory. "
        "This is a side channel: MotionTiming is NOT a field of Trajectory and "
        "never appears in Trajectory.to_json() (byte stability).");

  py::class_<TrajectorySegment>(m, "TrajectorySegment")
      .def(py::init<>())
      .def_readwrite("start_waypoint", &TrajectorySegment::startWaypoint)
      .def_readwrite("end_waypoint", &TrajectorySegment::endWaypoint)
      .def_readwrite("cartesian_length_mm", &TrajectorySegment::cartesianLengthMm)
      .def_readwrite("max_joint_span_rad", &TrajectorySegment::maxJointSpanRad)
      .def_readwrite("collision_free", &TrajectorySegment::collisionFree)
      .def_readwrite("requires_rrt_fallback",
                     &TrajectorySegment::requiresRrtFallback)
      .def_readwrite("diagnostics", &TrajectorySegment::diagnostics)
      .def("to_json", [](const TrajectorySegment& value) {
        return value.ToJson().dump();
      });

  py::class_<Trajectory>(m, "Trajectory")
      .def(py::init<>())
      .def_readwrite("waypoints", &Trajectory::waypoints)
      .def_readwrite("segments", &Trajectory::segments)
      .def_readwrite("coverage", &Trajectory::coverage)
      .def_readwrite("total_travel_mm", &Trajectory::totalTravelMm)
      .def_readwrite("global_coverage", &Trajectory::globalCoverage)
      .def_readwrite("measurement_station_count",
                     &Trajectory::measurementStationCount)
      .def_readwrite("valid", &Trajectory::valid)
      .def_readwrite("warnings", &Trajectory::warnings)
      .def_readwrite("rng_seed", &Trajectory::rngSeed)
      .def_readwrite("planner_name", &Trajectory::plannerName)
      .def_readwrite("ordering_method", &Trajectory::orderingMethod)
      .def_readwrite("ik_solve_count", &Trajectory::ikSolveCount)
      .def_readwrite("collision_query_count", &Trajectory::collisionQueryCount)
      .def_readwrite("collision_proof_status", &Trajectory::collisionProofStatus)
      .def_readwrite("collision_sources", &Trajectory::collisionSources)
      .def_readwrite("collision_scope", &Trajectory::collisionScope)
      .def_readwrite("collision_unmodeled_entities",
                     &Trajectory::collisionUnmodeledEntities)
      // Serialised as a JSON string (same convention as every other
      // `to_json()` in this module) so the byte-reproducibility acceptance
      // item can compare strings directly.
      .def("to_json", [](const Trajectory& value) {
        return value.ToJson().dump();
      });

  py::class_<PlannerSettings>(m, "PlannerSettings")
      .def(py::init<>())
      .def_readwrite("target_coverage", &PlannerSettings::targetCoverage)
      .def_readwrite("joint_sample_step_rad", &PlannerSettings::jointSampleStepRad)
      .def_readwrite("use_exact_ordering", &PlannerSettings::useExactOrdering)
      .def_readwrite("sample_mode", &PlannerSettings::sampleMode)
      .def_readwrite("validate_mode", &PlannerSettings::validateMode)
      .def_readwrite("seed", &PlannerSettings::seed)
      .def_readwrite("max_planning_time_s",
                     &PlannerSettings::maxPlanningTimeS)
      .def_readwrite("require_collision_free",
                     &PlannerSettings::requireCollisionFree)
      // T04-2b L3 fallback settings (design 03 §3).
      .def_readwrite("enable_rrt_fallback",
                     &PlannerSettings::enableRrtFallback)
      .def_readwrite("rrt_max_iterations",
                     &PlannerSettings::rrtMaxIterations)
      .def_readwrite("rrt_step_rad", &PlannerSettings::rrtStepRad)
      .def_readwrite("rrt_goal_bias", &PlannerSettings::rrtGoalBias)
      .def_readwrite("rrt_connect_tol_rad",
                     &PlannerSettings::rrtConnectTolRad)
      .def_readwrite("shortcut_iterations",
                     &PlannerSettings::shortcutIterations)
      // Audit M2/M3: deterministic high-DOF reach estimate (dof > 8 only).
      .def_readwrite("arm_reach_sample_count",
                     &PlannerSettings::armReachSampleCount)
      .def_readwrite("arm_reach_seed", &PlannerSettings::armReachSeed)
      // T04-2c external axis discretisation settings (design 03 §6.2).
      .def_readwrite("enable_external_axis_search",
                     &PlannerSettings::enableExternalAxisSearch)
      .def_readwrite("external_axis_rotary_step_rad",
                     &PlannerSettings::externalAxisRotaryStepRad)
      .def_readwrite("external_axis_linear_step_mm",
                     &PlannerSettings::externalAxisLinearStepMm)
      .def_readwrite("external_axis_grid_max_per_axis",
                     &PlannerSettings::externalAxisGridMaxPerAxis);

  py::class_<PlannerAction>(m, "PlannerAction")
      .def(py::init<>())
      .def_readwrite("candidate_pose_index", &PlannerAction::candidatePoseIndex)
      .def_readwrite("external_axis_delta", &PlannerAction::externalAxisDelta)
      .def("to_json", [](const PlannerAction& value) {
        return value.ToJson().dump();
      });

  py::class_<PlannerState>(m, "PlannerState")
      .def(py::init<>())
      .def_readwrite("coverage_gap", &PlannerState::coverageGap)
      .def_readwrite("current_pose", &PlannerState::currentPose)
      .def_readwrite("current_q", &PlannerState::currentQ)
      .def_readwrite("visibility", &PlannerState::visibility)
      .def_readwrite("collision_free", &PlannerState::collisionFree)
      .def_readwrite("travel_so_far_mm", &PlannerState::travelSoFarMm)
      .def_readwrite("budget_left", &PlannerState::budgetLeft)
      .def_readwrite("step_index", &PlannerState::stepIndex)
      .def_readwrite("remaining_candidate_indices",
                     &PlannerState::remainingCandidateIndices)
      .def_readwrite("candidate_gains", &PlannerState::candidateGains)
      .def_readwrite("candidate_travel_mm", &PlannerState::candidateTravelMm)
      .def("to_json", [](const PlannerState& value) {
        return value.ToJson().dump();
      });

  py::class_<StationOrdering>(m, "StationOrdering")
      .def(py::init<>())
      .def_readwrite("order", &StationOrdering::order)
      .def_readwrite("travel_mm", &StationOrdering::travelMm)
      .def_readwrite("method", &StationOrdering::method)
      .def("to_json", [](const StationOrdering& value) {
        return nlohmann::json{{"order", value.order},
                              {"travel_mm", value.travelMm},
                              {"method", value.method}}
            .dump();
      });

  m.def("station_order", &OrderStations, py::arg("stations"),
        py::arg("method") = "auto", py::arg("exact_ordering_limit") = 10,
        "Deterministic L2 station ordering. method: auto | held_karp | "
        "nearest_neighbor+2opt.");
  m.def("station_path_length", &StationPathLength, py::arg("stations"),
        py::arg("order"), "Open-path length (mm) of an ordering.");

  py::class_<PlannerContext>(m, "PlannerContext")
      .def(py::init<>())
      // The three raw pointers (targets / candidatePoses / coverage) are
      // deliberately NOT exposed: they alias objects owned by plan() and a
      // Python policy can hold its own references instead.
      .def_readwrite("remaining_candidates", &PlannerContext::remainingCandidates)
      .def_readwrite("visited_candidates", &PlannerContext::visitedCandidates)
      .def_readwrite("remaining_gains", &PlannerContext::remainingGains)
      .def_readwrite("remaining_travel_mm", &PlannerContext::remainingTravelMm)
      .def_readwrite("current_q", &PlannerContext::currentQ)
      .def_readwrite("current_pose", &PlannerContext::currentPose)
      .def_readwrite("travel_so_far_mm", &PlannerContext::travelSoFarMm)
      .def_readwrite("covered_weight", &PlannerContext::coveredWeight)
      .def_readwrite("total_weight", &PlannerContext::totalWeight)
      .def_readwrite("global_coverage", &PlannerContext::globalCoverage)
      .def_readwrite("covered_gain", &PlannerContext::coveredGain)
      .def_readwrite("total_gain", &PlannerContext::totalGain)
      .def_readwrite("budget_mm", &PlannerContext::budgetMm)
      .def_readwrite("step_index", &PlannerContext::stepIndex)
      .def_readwrite("collision_free", &PlannerContext::collisionFree);

  py::class_<PlannerPolicy, PyPlannerPolicy>(m, "PlannerPolicy")
      .def(py::init<>())
      .def("observe", &PlannerPolicy::observe)
      .def("decide", &PlannerPolicy::decide)
      .def("reward", &PlannerPolicy::reward);

  py::class_<RuleBasedPolicy, PlannerPolicy>(m, "RuleBasedPolicy")
      .def(py::init<double>(), py::arg("travel_penalty") = 0.01)
      .def("travel_penalty", &RuleBasedPolicy::travelPenalty)
      .def("set_travel_penalty", &RuleBasedPolicy::setTravelPenalty)
      .def("trace_json", &RuleBasedPolicy::traceJson)
      .def("trace_size", &RuleBasedPolicy::traceSize)
      .def("reset_trace", &RuleBasedPolicy::resetTrace);

  py::class_<RlTransitionRecord>(m, "RlTransitionRecord")
      .def(py::init<>())
      .def_readwrite("state", &RlTransitionRecord::state)
      .def_readwrite("action", &RlTransitionRecord::action)
      .def_readwrite("reward", &RlTransitionRecord::reward)
      .def_readwrite("next_state", &RlTransitionRecord::nextState)
      .def("serialize", &RlTransitionRecord::Serialize)
      .def("to_json", [](const RlTransitionRecord& value) {
        return value.Serialize().dump();
      });

  py::class_<RlPolicy, PlannerPolicy>(m, "RlPolicy")
      .def(py::init<>())
      .def(py::init<const std::string&>(), py::arg("weights_json"))
      .def("trace_json", &RlPolicy::traceJson)
      .def("trace_size", &RlPolicy::traceSize)
      .def("reset_trace", &RlPolicy::resetTrace)
      .def("transitions_json", &RlPolicy::transitionsJson)
      .def("clear_transitions", &RlPolicy::clearTransitions)
      .def("weights_json", &RlPolicy::weightsJson)
      .def_static("feature_vector_from_json", &RlPolicy::FeatureVectorFromJson,
           py::arg("state_json"), py::arg("candidate_index") = 0);

  py::class_<Planner>(m, "Planner")
      .def(py::init<const Scene&>(), py::arg("scene"), py::keep_alive<1, 2>())
      .def("plan", &Planner::plan, py::arg("targets"), py::arg("poses"),
           py::arg("scene"), py::arg("policy"))
      .def("set_settings", &Planner::setSettings, py::arg("settings"))
      .def("settings", [](const Planner& self) { return self.settings(); })
      .def("set_kinematics", &Planner::setKinematics, py::arg("chain"))
      .def("kinematics_set", &Planner::kinematicsSet)
      .def("set_coverage_report", &Planner::setCoverageReport,
           py::arg("report"))
      .def("coverage_report_set", &Planner::coverageReportSet)
      .def(
          "set_candidate_joints",
          [](Planner& self, const std::vector<std::vector<double>>& rows) {
            std::vector<VecXd> joints;
            joints.reserve(rows.size());
            for (const std::vector<double>& row : rows) {
              VecXd vector(static_cast<Eigen::Index>(row.size()));
              for (std::size_t i = 0; i < row.size(); ++i) {
                vector[static_cast<Eigen::Index>(i)] = row[i];
              }
              joints.push_back(std::move(vector));
            }
            self.setCandidateJoints(joints);
          },
          py::arg("joints"))
      .def("set_collision_checker", &Planner::setCollisionChecker,
           py::arg("checker"))
      .def("set_link_radii_mm", &Planner::setLinkRadiiMm,
           py::arg("link_radii_mm"))
      .def("set_safety_margin_mm", &Planner::setSafetyMarginMm,
           py::arg("safety_margin_mm"))
      .def("set_sensor_offset_mm", &Planner::setSensorOffsetMm,
           py::arg("sensor_offset_mm"))
      .def("sensor_offset_mm", &Planner::sensorOffsetMm)
      .def("collision_configured", &Planner::collisionConfigured)
      .def("collision_bvh_node_count", &Planner::collisionBvhNodeCount)
      .def("collision_triangle_count", &Planner::collisionTriangleCount)
      // T04-2a2 performance attribution (design 03 §3 item 8). Returned as a
      // plain dict so it stays a diagnostic side channel: it is never a field of
      // Trajectory and never appears in Trajectory.to_json() (byte stability).
      .def("last_timing",
           [](const Planner& self) {
             const PlanTiming timing = self.lastTiming();
             py::dict out;
             out["fk_capsule_ms"] = timing.fkCapsuleMs;
             out["collision_query_ms"] = timing.collisionQueryMs;
             out["fk_capsule_calls"] = timing.fkCapsuleCalls;
             out["collision_query_calls"] = timing.collisionQueryCalls;
             py::list queriesByMode;
             for (int value : timing.queriesByMode) queriesByMode.append(value);
             out["queries_by_mode"] = queriesByMode;
             out["sample_pass_queries"] = timing.samplePassQueries;
             out["validate_pass_queries"] = timing.validatePassQueries;
             out["rrt_segments"] = timing.rrtSegments;
             // Design 03 §3 rule 10: produced-but-rejected paths are counted
             // here, never in rrt_segments (which must stay the evidence that a
             // segment was really replaced).
             out["rrt_paths_produced"] = timing.rrtPathsProduced;
             out["rrt_iterations"] = timing.rrtIterations;
             return out;
           },
           "Performance attribution for the most recent plan() call. "
           "queries_by_mode is indexed [fast, balanced, precise].");

  // Self-built BVH ray caster (stereo tracker + overlay occlusion queries).
  py::class_<RayCaster>(m, "RayCaster")
      .def(py::init<>())
      .def(
          "build",
          [](RayCaster& self, const Eigen::Ref<const Eigen::MatrixXd>& vertices,
             const Eigen::Ref<const Eigen::MatrixXi>& triangles) {
            if (vertices.cols() != 3 || triangles.cols() != 3) {
              throw std::invalid_argument(
                  "RayCaster.build expects vertices (N,3) and triangles (M,3)");
            }
            self.Build(vertices, triangles);
          },
          py::arg("vertices"), py::arg("triangles"),
          "Indexes a triangle soup (vertices Nx3, triangles Mx3).")
      .def(
          "first_hit",
          [](const RayCaster& self, const Eigen::Vector3d& origin,
             const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, 3>>& targets) {
            return self.FirstHit(origin, targets);
          },
          py::arg("origin"), py::arg("targets"),
          "Distance to the first surface along each unit ray towards targets "
          "(+inf when clear).")
      .def(
          "any_hit_before",
          [](const RayCaster& self, const Eigen::Vector3d& origin,
             const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, 3>>& targets,
             const Eigen::Ref<const Eigen::VectorXd>& thresholds) {
            return self.AnyHitBeforeTargets(origin, targets, thresholds);
          },
          py::arg("origin"), py::arg("targets"), py::arg("thresholds"),
          "Per target 1 when a surface lies strictly before its threshold "
          "(early-exit twin of first_hit < thresholds).")
      .def_property_readonly("triangle_count", &RayCaster::triangle_count)
      .def_property_readonly("node_count", &RayCaster::node_count);

  py::class_<PosedRayCaster>(m, "PosedRayCaster")
      .def(py::init<>())
      .def("clear", &PosedRayCaster::Clear)
      .def("add_static", &PosedRayCaster::AddStatic, py::arg("caster"),
           py::keep_alive<1, 2>())
      .def("add_body", &PosedRayCaster::AddBody, py::arg("caster"),
           py::arg("rotation"), py::arg("translation"), py::keep_alive<1, 2>())
      .def_property_readonly("body_count", &PosedRayCaster::body_count)
      .def(
          "first_hit",
          [](const PosedRayCaster& self, const Eigen::Vector3d& origin,
             const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, 3>>& targets) {
            return self.FirstHit(origin, targets);
          },
          py::arg("origin"), py::arg("targets"),
          "Minimum first-hit distance over all bodies, each rigidly posed.")
      .def(
          "any_hit_before",
          [](const PosedRayCaster& self, const Eigen::Vector3d& origin,
             const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, 3>>& targets,
             const Eigen::Ref<const Eigen::VectorXd>& thresholds) {
            return self.AnyHitBeforeTargets(origin, targets, thresholds);
          },
          py::arg("origin"), py::arg("targets"), py::arg("thresholds"),
          "Per target 1 when any posed body blocks the ray strictly before "
          "its threshold (early-exit twin of first_hit < thresholds).");

  // GPU-first scanner design §5: capability contract + effective FOV.
  BindScannerCapability(m);
  // GPU-first scanner design §6: unified measurability chain + heat map.
  BindMeasurability(m);
  BindStageKernels(m);
  BindSimulation(m);
  // GPU-first scanner design §7.2/§10.4: fingerprint + export gate.
  BindPlanGate(m);
}
