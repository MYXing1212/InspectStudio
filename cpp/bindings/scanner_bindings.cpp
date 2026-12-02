// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Bindings for the unified scanner capability contract (GPU-first scanner
// design §5): one capability model per scanner, one effective FOV at run time.
// Kept in its own translation unit so bindings.cpp stays the frozen T02+T04
// surface; the module entry point calls BindScannerCapability() once.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "inspect/ScannerCapability.h"
#include "inspect/SensorModel.h"
#include "inspect/Sha256.h"
#include "inspect/Types.h"

#include <string>

namespace py = pybind11;
using namespace inspect_studio;

namespace {

// Serialise through dump() so Python receives plain str (the convention used
// by every other JSON bridge in this module) and nlohmann objects never leak.
std::string Dump(const nlohmann::json& value) { return value.dump(); }

ScannerCapability ParseText(const std::string& text, const std::string& source) {
  nlohmann::json node;
  try {
    node = nlohmann::json::parse(text);
  } catch (const nlohmann::json::parse_error& error) {
    throw InspectError(ErrorCode::kConfigInvalid,
                       std::string("scanner template is not valid JSON: ") +
                           error.what(),
                       nlohmann::json{{"source", source}});
  }
  return ParseScannerCapability(node, source);
}

}  // namespace

void BindScannerCapability(py::module_& m) {
  // --- Hashing ---------------------------------------------------------------
  m.def("sha256_hex", &Sha256Hex, py::arg("text"),
        "Return 'sha256:<hex>' over the UTF-8 bytes of `text` (FIPS 180-4). "
        "Agrees byte for byte with Python hashlib.sha256.");

  // --- Enumerations (stable string forms are the wire contract) -------------
  py::enum_<FovShape>(m, "FovShape")
      .value("RECTANGLE", FovShape::kRectangle)
      .value("CIRCLE", FovShape::kCircle)
      .export_values();

  py::enum_<FovRepresentation>(m, "FovRepresentation")
      .value("ANGLES", FovRepresentation::kAngles)
      .value("FOOTPRINT", FovRepresentation::kFootprint)
      .value("PROFILE", FovRepresentation::kProfile)
      .export_values();

  py::enum_<OcclusionPolicy>(m, "OcclusionPolicy")
      .value("REJECT", OcclusionPolicy::kReject)
      .value("SCORE", OcclusionPolicy::kScore)
      .value("TOLERANCE", OcclusionPolicy::kTolerance)
      .export_values();

  py::enum_<CapabilityStatus>(m, "CapabilityStatus")
      .value("CONFIGURED", CapabilityStatus::kConfigured)
      .value("SIMULATION_ASSUMPTION", CapabilityStatus::kSimulationAssumption)
      .value("UNVERIFIED", CapabilityStatus::kUnverified)
      .value("INVALID", CapabilityStatus::kInvalid)
      .export_values();

  py::enum_<CalibrationStatus>(m, "CalibrationStatus")
      .value("SIMULATION_IDEAL", CalibrationStatus::kSimulationIdeal)
      .value("CALIBRATED", CalibrationStatus::kCalibrated)
      .value("UNVERIFIED", CalibrationStatus::kUnverified)
      .export_values();

  py::enum_<CapabilityValidation>(m, "CapabilityValidation")
      .value("DRAFT", CapabilityValidation::kDraft)
      .value("REQUIRED", CapabilityValidation::kRequired)
      .export_values();

  m.def("fov_shape_to_string", &FovShapeToString, py::arg("value"));
  m.def("fov_representation_to_string", &FovRepresentationToString,
        py::arg("value"));
  m.def("occlusion_policy_to_string", &OcclusionPolicyToString,
        py::arg("value"));
  m.def("capability_status_to_string", &CapabilityStatusToString,
        py::arg("value"));
  m.def("calibration_status_to_string", &CalibrationStatusToString,
        py::arg("value"));

  // --- Value objects ---------------------------------------------------------
  py::class_<RangeMm>(m, "RangeMm")
      .def(py::init<>())
      .def(py::init<double, double>(), py::arg("min"), py::arg("max"))
      .def_readwrite("min", &RangeMm::min)
      .def_readwrite("max", &RangeMm::max);

  py::class_<FootprintMm>(m, "FootprintMm")
      .def(py::init<>())
      .def(py::init<double, double, double>(), py::arg("width"),
           py::arg("height"), py::arg("diameter"))
      .def_readwrite("width", &FootprintMm::width)
      .def_readwrite("height", &FootprintMm::height)
      .def_readwrite("diameter", &FootprintMm::diameter)
      .def("max_dimension", &FootprintMm::MaxDimension,
           "Largest lateral extent in mm (what point spacing is compared to).")
      .def("__repr__", [](const FootprintMm& f) {
        return "FootprintMm(width=" + std::to_string(f.width) +
               ", height=" + std::to_string(f.height) +
               ", diameter=" + std::to_string(f.diameter) + ")";
      });

  py::class_<FovProfileSample>(m, "FovProfileSample")
      .def(py::init<>())
      .def(py::init<double, FootprintMm>(), py::arg("working_distance_mm"),
           py::arg("footprint"))
      .def_readwrite("working_distance_mm", &FovProfileSample::workingDistanceMm)
      .def_readwrite("footprint", &FovProfileSample::footprint);

  py::class_<ResolutionSpec>(m, "ResolutionSpec")
      .def(py::init<>())
      .def_readwrite("point_spacing_mm", &ResolutionSpec::pointSpacingMm)
      .def_readwrite("lateral_resolution_mm", &ResolutionSpec::lateralResolutionMm)
      .def_readwrite("depth_resolution_mm", &ResolutionSpec::depthResolutionMm)
      .def_readwrite("repeatability_mm", &ResolutionSpec::repeatabilityMm)
      .def_readwrite("samples_per_frame", &ResolutionSpec::samplesPerFrame);

  py::class_<ScannerCapability>(m, "ScannerCapability")
      .def(py::init<>())
      .def_readwrite("scanner_id", &ScannerCapability::scannerId)
      .def_readwrite("model_name", &ScannerCapability::modelName)
      .def_readwrite("sensor_type", &ScannerCapability::sensorType)
      .def_readwrite("fov_shape", &ScannerCapability::fovShape)
      .def_readwrite("fov_representation", &ScannerCapability::fovRepresentation)
      .def_readwrite("fov_horizontal_deg", &ScannerCapability::fovHorizontalDeg)
      .def_readwrite("fov_vertical_deg", &ScannerCapability::fovVerticalDeg)
      .def_readwrite("fov_diameter_deg", &ScannerCapability::fovDiameterDeg)
      .def_readwrite("near_footprint_mm", &ScannerCapability::nearFootprintMm)
      .def_readwrite("far_footprint_mm", &ScannerCapability::farFootprintMm)
      .def_readwrite("reference_footprint_mm",
                     &ScannerCapability::referenceFootprintMm)
      .def_readwrite("reference_working_distance_mm",
                     &ScannerCapability::referenceWorkingDistanceMm)
      .def_readwrite("fov_vs_working_distance",
                     &ScannerCapability::fovVsWorkingDistance)
      .def_readwrite("fov_consistency_tolerance",
                     &ScannerCapability::fovConsistencyTolerance)
      .def_readwrite("min_working_distance_mm", &ScannerCapability::minWorkingDistanceMm)
      .def_readwrite("max_working_distance_mm", &ScannerCapability::maxWorkingDistanceMm)
      .def_readwrite("best_working_distance_mm", &ScannerCapability::bestWorkingDistanceMm)
      .def_readwrite("min_scan_distance_mm", &ScannerCapability::minScanDistanceMm)
      .def_readwrite("dof_mm", &ScannerCapability::dofMm)
      .def_readwrite("best_incidence_deg", &ScannerCapability::bestIncidenceDeg)
      .def_readwrite("max_incidence_deg", &ScannerCapability::maxIncidenceDeg)
      .def_readwrite("occlusion_tolerance", &ScannerCapability::occlusionTolerance)
      .def_readwrite("occlusion_margin_mm", &ScannerCapability::occlusionMarginMm)
      .def_readwrite("occlusion_policy", &ScannerCapability::occlusionPolicy)
      .def_readwrite("resolution", &ScannerCapability::resolution)
      .def_readwrite("frame_time_s", &ScannerCapability::frameTimeS)
      .def_readwrite("projector_baseline_mm", &ScannerCapability::projectorBaselineMm)
      .def_readwrite("calibration_status", &ScannerCapability::calibrationStatus)
      .def_readwrite("status", &ScannerCapability::status)
      .def_readwrite("provenance_source", &ScannerCapability::provenanceSource)
      .def_readwrite("calibration_id", &ScannerCapability::calibrationId)
      .def_property("extensions_json",
                    [](const ScannerCapability& c) { return Dump(c.extensions); },
                    [](ScannerCapability& c, const std::string& text) {
                      c.extensions = nlohmann::json::parse(text);
                    })
      .def_readwrite("capability_digest", &ScannerCapability::capabilityDigest)
      .def_property_readonly("fov_horizontal_rad", &ScannerCapability::FovHorizontalRad)
      .def_property_readonly("fov_vertical_rad", &ScannerCapability::FovVerticalRad)
      .def_property_readonly("fov_diameter_rad", &ScannerCapability::FovDiameterRad)
      .def_property_readonly("best_incidence_rad", &ScannerCapability::BestIncidenceRad)
      .def_property_readonly("max_incidence_rad", &ScannerCapability::MaxIncidenceRad)
      .def("max_footprint_dimension_mm", &ScannerCapability::MaxFootprintDimensionMm,
           "Largest footprint this scanner can produce at dof.far; 0 when unknown.")
      .def("missing_fields", &ScannerCapabilityMissingFields,
           "Names of the required judging quantities that are absent/zero.")
      .def("is_production_ready", &IsProductionReady,
           "True when every judging quantity is present and nothing is a "
           "simulation assumption. Only then may a capability feed a production export.")
      .def("validate", &ValidateScannerCapability,
           py::arg("validation") = CapabilityValidation::kRequired,
           "Raise CONFIG_INVALID on a violated cross-field constraint or "
           "CONFIG_INCOMPLETE when a judging quantity is missing (kRequired).")
      .def("to_json", [](const ScannerCapability& c) {
        return Dump(SerializeScannerCapability(c));
      })
      .def("digest", &ScannerCapabilityDigest)
      .def("effective_fov", &MakeEffectiveFov,
           "The ONE run-time FOV. Requires a validated capability.");

  py::class_<EffectiveFov>(m, "EffectiveFov")
      .def(py::init<>())
      .def_readwrite("shape", &EffectiveFov::shape)
      .def_readwrite("representation", &EffectiveFov::representation)
      .def_readwrite("tan_half_width", &EffectiveFov::tanHalfWidth)
      .def_readwrite("tan_half_height", &EffectiveFov::tanHalfHeight)
      .def_readwrite("tan_half_radius", &EffectiveFov::tanHalfRadius)
      .def_readwrite("reference_wd_mm", &EffectiveFov::referenceWdMm)
      .def_readwrite("half_width_ref_mm", &EffectiveFov::halfWidthRefMm)
      .def_readwrite("half_height_ref_mm", &EffectiveFov::halfHeightRefMm)
      .def_readwrite("radius_ref_mm", &EffectiveFov::radiusRefMm)
      .def_readwrite("wd_mm", &EffectiveFov::wdMm)
      .def_readwrite("half_width_mm", &EffectiveFov::halfWidthMm)
      .def_readwrite("half_height_mm", &EffectiveFov::halfHeightMm)
      .def_readwrite("radius_mm", &EffectiveFov::radiusMm)
      .def("footprint",
           [](const EffectiveFov& fov, double zMm) -> py::object {
             FootprintMm out;
             if (!fov.Footprint(zMm, &out)) return py::none();
             return py::cast(out);
           }, py::arg("z_mm"),
           "Full footprint at depth z (mm). None outside a profile range "
           "(no extrapolation).")
      .def("to_json", [](const EffectiveFov& fov) { return Dump(fov.ToJson()); });

  py::class_<FovEvaluation>(m, "FovEvaluation")
      .def(py::init<>())
      .def_readonly("inside", &FovEvaluation::inside)
      .def_readonly("profile_out_of_range", &FovEvaluation::profileOutOfRange)
      .def_readonly("depth_mm", &FovEvaluation::depthMm)
      .def_readonly("margin_mm", &FovEvaluation::marginMm)
      .def_readonly("margin_ratio", &FovEvaluation::marginRatio)
      .def_readonly("footprint", &FovEvaluation::footprint);

  // --- Free functions --------------------------------------------------------
  m.def("parse_scanner_capability", &ParseText, py::arg("text"),
        py::arg("source") = std::string(),
        "Parse a schema 2.0 scanner template (design §10.1). Type, unit and "
        "finiteness errors raise CONFIG_INVALID with the field in details. "
        "Presence is NOT checked here: call cap.validate().");

  // Design §10.3 spells the entry point `scanner_capability_from_json(text,
  // source=...)`: it takes the JSON text, exactly like the Python side.
  m.def("scanner_capability_from_json", &ParseText, py::arg("text"),
        py::arg("source") = std::string(),
        "Parse a schema 2.0 scanner template given as JSON text (alias of "
        "parse_scanner_capability; design §10.3 spelling).");

  m.def("validate_scanner_capability", &ValidateScannerCapability,
        py::arg("capability"),
        py::arg("validation") = CapabilityValidation::kRequired);

  m.def("scanner_capability_missing_fields", &ScannerCapabilityMissingFields,
        py::arg("capability"));

  m.def("is_scanner_production_ready", &IsProductionReady, py::arg("capability"));

  m.def("scanner_capability_json", [](const ScannerCapability& c) {
    return Dump(SerializeScannerCapability(c));
  }, py::arg("capability"), "Pure function: same capability -> same JSON (sorted keys).");

  m.def("scanner_capability_digest", &ScannerCapabilityDigest,
        py::arg("capability"),
        "'sha256:<hex>' over the canonical serialization without the digest field.");

  m.def("capability_from_area_sensor_params", &CapabilityFromAreaSensorParams,
        py::arg("params"), py::arg("scanner_id") = std::string("area_sensor"),
        "Bridge from the legacy sensors.json 0.1 area-sensor parameters. "
        "Simulation-assumption values keep the capability in "
        "SIMULATION_ASSUMPTION state; min/max working distance stay unknown (0).");

  m.def("make_effective_fov", &MakeEffectiveFov, py::arg("capability"));

  m.def("evaluate_fov", &EvaluateFov, py::arg("fov"), py::arg("x_mm"),
        py::arg("y_mm"), py::arg("z_mm"),
        "Point (x, y, z) in the sensor frame (+z = optical axis). Boundary "
        "points (margin == 0) are measurable.");
}
