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
#include "inspect/ConfigLoader.h"
#include "inspect/DetectionTarget.h"
#include "inspect/Scene.h"
#include "inspect/Types.h"

#include <cstdint>
#include <exception>
#include <memory>
#include <string>

namespace py = pybind11;
using namespace inspect_studio;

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
  return "inspect_core " + Version() +
         " | cxxstd=" + std::to_string(INSPECT_CXX_STANDARD) +
         " | cuda=" + (INSPECT_USE_CUDA ? "ON" : "OFF") +
         " | stage=T02-core";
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

// pybind11 3.x exception translators are plain function pointers, so the
// Python exception class is held here instead of captured by a lambda.
PyObject* g_inspect_error_class = nullptr;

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
      .value("INTERNAL", ErrorCode::kInternal)
      .export_values();

  py::class_<InspectError>(m, "InspectError")
      .def("code", &ErrorCodeName)
      .def("message", [](const InspectError& e) { return std::string(e.what()); })
      .def("details_json", &ErrorDetails)
      .def("to_json", [](const InspectError& e) { return e.ToJson().dump(); });

  py::class_<Pose>(m, "Pose")
      .def(py::init<>())
      .def_readwrite("position", &Pose::position)
      .def_readwrite("orientation", &Pose::orientation)
      .def("to_isometry", &Pose::ToIsometry)
      .def_static("from_isometry", &Pose::FromIsometry)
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

  py::class_<FidelityProfile>(m, "FidelityProfile")
      .def(py::init<>())
      .def_readwrite("level", &FidelityProfile::level)
      .def_readwrite("noise_sigma", &FidelityProfile::noiseSigma)
      .def_readwrite("angular_noise_sigma", &FidelityProfile::angularNoiseSigma)
      .def_readwrite("occlusion_enabled", &FidelityProfile::occlusionEnabled)
      .def_readwrite("occlusion_ray_cast", &FidelityProfile::occlusionRayCast)
      .def_readwrite("occlusion_margin_mm", &FidelityProfile::occlusionMarginMm)
      .def_readwrite("optical_degradation", &FidelityProfile::opticalDegradation)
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
}
