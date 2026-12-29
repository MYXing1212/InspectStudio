// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// ScannerCapability parse / validate / serialize / digest
// (GPU-first scanner design §5.1-§5.4, §10.1). Effective-FOV evaluation lives
// in EffectiveFov.cpp.

#include "inspect/ScannerCapability.h"

#include "inspect/SensorModel.h"  // detail::FindJsonPath
#include "inspect/Sha256.h"

#include <algorithm>
#include <exception>
#include <utility>

namespace inspect_studio {

namespace {

InspectError Invalid(const std::string& field, const std::string& message,
                     nlohmann::json extra = nlohmann::json::object()) {
  nlohmann::json details = {{"field", field}};
  for (auto it = extra.begin(); it != extra.end(); ++it) {
    details[it.key()] = it.value();
  }
  return InspectError(ErrorCode::kConfigInvalid, message, details);
}

bool IsFiniteNumber(const nlohmann::json* value) noexcept {
  return value != nullptr && value->is_number() &&
         std::isfinite(value->get<double>());
}

const nlohmann::json* Find(const nlohmann::json& root,
                           const std::string& path) {
  return detail::FindJsonPath(root, path);
}

/// Absent/null -> 0 (unknown). Present but not finite -> CONFIG_INVALID.
double OptionalNumber(const nlohmann::json& root, const std::string& path) {
  const nlohmann::json* value = Find(root, path);
  if (value == nullptr || value->is_null()) return 0.0;
  if (!IsFiniteNumber(value)) {
    throw Invalid(path, path + " must be a finite number");
  }
  return value->get<double>();
}

std::string OptionalString(const nlohmann::json& root, const std::string& path) {
  const nlohmann::json* value = Find(root, path);
  if (value == nullptr || value->is_null()) return std::string();
  if (!value->is_string()) throw Invalid(path, path + " must be a string");
  return value->get<std::string>();
}

std::string RequiredString(const nlohmann::json& root, const std::string& path) {
  const std::string text = OptionalString(root, path);
  if (text.empty()) throw Invalid(path, path + " must be a non-empty string");
  return text;
}

FootprintMm ParseFootprint(const nlohmann::json& node, const std::string& field) {
  if (!node.is_object()) throw Invalid(field, field + " must be an object");
  FootprintMm footprint;
  footprint.width = OptionalNumber(node, "width");
  footprint.height = OptionalNumber(node, "height");
  footprint.diameter = OptionalNumber(node, "diameter");
  if (!(footprint.width >= 0.0) || !(footprint.height >= 0.0) ||
      !(footprint.diameter >= 0.0)) {
    throw Invalid(field, field + " entries must be non-negative");
  }
  return footprint;
}

nlohmann::json FootprintToJson(const FootprintMm& footprint) {
  nlohmann::json node = nlohmann::json::object();
  if (footprint.width > 0.0) node["width"] = footprint.width;
  if (footprint.height > 0.0) node["height"] = footprint.height;
  if (footprint.diameter > 0.0) node["diameter"] = footprint.diameter;
  return node;
}

bool IsKnownSensorType(const std::string& text) {
  return text == SensorTypeToString(SensorType::kAreaStructuredLight) ||
         text == SensorTypeToString(SensorType::kMultiLineStructuredLight);
}

/// True for documentation-only keys. Must stay identical to
/// `_is_non_semantic_key` in python/inspect_studio/scanner_templates.py so the
/// kernel digest and the Python semantic digest agree on what is "a comment".
bool IsNonSemanticKey(const std::string& key) {
  return key.rfind("_note", 0) == 0 || key == "source_note" ||
         key == "source_notes";
}

void StripNonSemantic(nlohmann::json& node, int depth = 0) {
  // `extensions` comes from a template document the user may edit or import.
  // Bound the walk so an absurdly nested object fails closed instead of
  // exhausting the stack.
  if (depth > kMaxJsonDepth) {
    throw Invalid("extensions",
                  "extensions JSON nesting exceeds the maximum depth",
                  {{"max_depth", kMaxJsonDepth}});
  }
  if (node.is_object()) {
    for (auto it = node.begin(); it != node.end();) {
      if (IsNonSemanticKey(it.key())) {
        it = node.erase(it);
      } else {
        StripNonSemantic(it.value(), depth + 1);
        ++it;
      }
    }
  } else if (node.is_array()) {
    for (nlohmann::json& item : node) StripNonSemantic(item, depth + 1);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Enumerations
// ---------------------------------------------------------------------------

const char* FovShapeToString(FovShape value) noexcept {
  return value == FovShape::kRectangle ? "rectangle" : "circle";
}

const char* FovRepresentationToString(FovRepresentation value) noexcept {
  switch (value) {
    case FovRepresentation::kAngles: return "angles";
    case FovRepresentation::kFootprint: return "footprint";
    case FovRepresentation::kProfile: return "profile";
  }
  return "angles";
}

const char* OcclusionPolicyToString(OcclusionPolicy value) noexcept {
  switch (value) {
    case OcclusionPolicy::kReject: return "reject";
    case OcclusionPolicy::kScore: return "score";
    case OcclusionPolicy::kTolerance: return "tolerance";
  }
  return "reject";
}

const char* CapabilityStatusToString(CapabilityStatus value) noexcept {
  switch (value) {
    case CapabilityStatus::kConfigured: return "configured";
    case CapabilityStatus::kSimulationAssumption: return "simulation_assumption";
    case CapabilityStatus::kUnverified: return "unverified";
    case CapabilityStatus::kInvalid: return "invalid";
  }
  return "unverified";
}

const char* CalibrationStatusToString(CalibrationStatus value) noexcept {
  switch (value) {
    case CalibrationStatus::kSimulationIdeal: return "simulation_ideal";
    case CalibrationStatus::kCalibrated: return "calibrated";
    case CalibrationStatus::kUnverified: return "unverified";
  }
  return "unverified";
}

FovShape FovShapeFromString(const std::string& text) {
  if (text == "rectangle") return FovShape::kRectangle;
  if (text == "circle") return FovShape::kCircle;
  throw InspectError(ErrorCode::kConfigInvalid, "Unknown FOV shape: " + text,
                     nlohmann::json{{"field", "fov.shape"},
                                    {"allowed", {"rectangle", "circle"}}});
}

FovRepresentation FovRepresentationFromString(const std::string& text) {
  if (text == "angles") return FovRepresentation::kAngles;
  if (text == "footprint") return FovRepresentation::kFootprint;
  if (text == "profile") return FovRepresentation::kProfile;
  throw InspectError(
      ErrorCode::kConfigInvalid, "Unknown FOV representation: " + text,
      nlohmann::json{{"field", "fov.representation"},
                     {"allowed", {"angles", "footprint", "profile"}}});
}

OcclusionPolicy OcclusionPolicyFromString(const std::string& text) {
  if (text == "reject") return OcclusionPolicy::kReject;
  if (text == "score") return OcclusionPolicy::kScore;
  if (text == "tolerance") return OcclusionPolicy::kTolerance;
  throw InspectError(ErrorCode::kConfigInvalid,
                     "Unknown occlusion policy: " + text,
                     nlohmann::json{{"field", "occlusion.policy"},
                                    {"allowed", {"reject", "score", "tolerance"}}});
}

CalibrationStatus CalibrationStatusFromString(const std::string& text) {
  if (text == "simulation_ideal") return CalibrationStatus::kSimulationIdeal;
  if (text == "calibrated") return CalibrationStatus::kCalibrated;
  if (text == "unverified") return CalibrationStatus::kUnverified;
  throw InspectError(
      ErrorCode::kConfigInvalid, "Unknown calibration status: " + text,
      nlohmann::json{{"field", "provenance.calibration_status"},
                     {"allowed", {"simulation_ideal", "calibrated", "unverified"}}});
}

// ---------------------------------------------------------------------------
// Parse
// ---------------------------------------------------------------------------

namespace {

/// Parses the template without the caller-supplied source label; the public
/// entry point below adds that label to every error it raises.
ScannerCapability ParseScannerCapabilityFields(const nlohmann::json& templateJson) {
  if (!templateJson.is_object()) {
    throw Invalid("template", "scanner template must be a JSON object");
  }
  // sensors.json has always been degrees / millimetres. Another unit is a
  // hard error so a number can never be read in the wrong unit by accident.
  const std::string angleUnit = OptionalString(templateJson, "units.angle");
  if (!angleUnit.empty() && angleUnit != "deg" && angleUnit.rfind("deg", 0) != 0) {
    throw Invalid("units.angle",
                  "scanner templates are written in degrees (units.angle=deg)",
                  {{"value", angleUnit}});
  }
  const std::string lengthUnit = OptionalString(templateJson, "units.length");
  if (!lengthUnit.empty() && lengthUnit != "mm") {
    throw Invalid("units.length",
                  "scanner templates are written in millimetres (units.length=mm)",
                  {{"value", lengthUnit}});
  }

  ScannerCapability capability;
  capability.scannerId = RequiredString(templateJson, "template_id");
  capability.modelName = RequiredString(templateJson, "model_name");
  capability.sensorType = RequiredString(templateJson, "sensor_type");
  if (!IsKnownSensorType(capability.sensorType)) {
    throw Invalid("sensor_type", "Unknown sensor type: " + capability.sensorType,
                  {{"allowed", {SensorTypeToString(SensorType::kAreaStructuredLight),
                                SensorTypeToString(SensorType::kMultiLineStructuredLight)}}});
  }

  // --- fov ---------------------------------------------------------------
  const nlohmann::json* fov = Find(templateJson, "fov");
  if (fov != nullptr && !fov->is_null()) {
    if (!fov->is_object()) throw Invalid("fov", "fov must be an object");
    const std::string shape = OptionalString(*fov, "shape");
    capability.fovShape =
        FovShapeFromString(shape.empty() ? "rectangle" : shape);
    const std::string representation = OptionalString(*fov, "representation");
    capability.fovRepresentation =
        representation.empty() ? FovRepresentation::kAngles
                               : FovRepresentationFromString(representation);
    capability.fovHorizontalDeg = OptionalNumber(*fov, "horizontal_deg");
    capability.fovVerticalDeg = OptionalNumber(*fov, "vertical_deg");
    capability.fovDiameterDeg = OptionalNumber(*fov, "diameter_deg");
    capability.referenceWorkingDistanceMm =
        OptionalNumber(*fov, "reference_working_distance_mm");
    const nlohmann::json* reference = Find(*fov, "reference_footprint_mm");
    if (reference != nullptr && !reference->is_null()) {
      capability.referenceFootprintMm =
          ParseFootprint(*reference, "fov.reference_footprint_mm");
    }
    const nlohmann::json* nearNode = Find(*fov, "near_footprint_mm");
    const nlohmann::json* farNode = Find(*fov, "far_footprint_mm");
    if (nearNode != nullptr && !nearNode->is_null()) {
      capability.nearFootprintMm = ParseFootprint(*nearNode, "fov.near_footprint_mm");
    }
    if (farNode != nullptr && !farNode->is_null()) {
      capability.farFootprintMm = ParseFootprint(*farNode, "fov.far_footprint_mm");
    }
    const nlohmann::json* profile = Find(*fov, "vs_working_distance");
    if (profile != nullptr && !profile->is_null()) {
      if (!profile->is_array()) {
        throw Invalid("fov.vs_working_distance", "must be an array");
      }
      for (const nlohmann::json& sample : *profile) {
        if (!sample.is_object()) {
          throw Invalid("fov.vs_working_distance",
                        "each profile sample must be an object");
        }
        FovProfileSample parsed;
        parsed.workingDistanceMm = OptionalNumber(sample, "working_distance_mm");
        parsed.footprint = ParseFootprint(sample, "fov.vs_working_distance");
        capability.fovVsWorkingDistance.push_back(parsed);
      }
    }
    const double tolerance = OptionalNumber(*fov, "consistency_tolerance");
    capability.fovConsistencyTolerance = tolerance > 0.0 ? tolerance : 1e-6;
  }

  // --- working distance / DOF / incidence / occlusion ---------------------
  capability.minWorkingDistanceMm =
      OptionalNumber(templateJson, "working_distance.min_mm");
  capability.maxWorkingDistanceMm =
      OptionalNumber(templateJson, "working_distance.max_mm");
  capability.bestWorkingDistanceMm =
      OptionalNumber(templateJson, "working_distance.best_mm");
  capability.minScanDistanceMm =
      OptionalNumber(templateJson, "working_distance.min_scan_distance_mm");
  capability.dofMm.min = OptionalNumber(templateJson, "dof.near_mm");
  capability.dofMm.max = OptionalNumber(templateJson, "dof.far_mm");
  capability.bestIncidenceDeg = OptionalNumber(templateJson, "incidence.best_deg");
  capability.maxIncidenceDeg = OptionalNumber(templateJson, "incidence.max_deg");
  capability.occlusionTolerance = OptionalNumber(templateJson, "occlusion.tolerance");
  capability.occlusionMarginMm = OptionalNumber(templateJson, "occlusion.margin_mm");
  const std::string policy = OptionalString(templateJson, "occlusion.policy");
  if (!policy.empty()) {
    capability.occlusionPolicy = OcclusionPolicyFromString(policy);
  }

  // --- resolution / timing -----------------------------------------------
  capability.resolution.pointSpacingMm =
      OptionalNumber(templateJson, "resolution.point_spacing_mm");
  capability.resolution.lateralResolutionMm =
      OptionalNumber(templateJson, "resolution.lateral_resolution_mm");
  capability.resolution.depthResolutionMm =
      OptionalNumber(templateJson, "resolution.depth_resolution_mm");
  capability.resolution.repeatabilityMm =
      OptionalNumber(templateJson, "resolution.repeatability_mm");
  const nlohmann::json* samples =
      Find(templateJson, "resolution.samples_per_frame");
  if (samples != nullptr && !samples->is_null()) {
    if (!samples->is_number_integer()) {
      throw Invalid("resolution.samples_per_frame", "must be an integer");
    }
    capability.resolution.samplesPerFrame = samples->get<int>();
  }
  capability.frameTimeS = OptionalNumber(templateJson, "frame_time_s");
  if (!(capability.frameTimeS > 0.0)) {
    capability.frameTimeS = OptionalNumber(
        templateJson, "extensions.structured_light.frame_time_s");
  }
  // Projector baseline is a judging quantity of the imaging chain. Design
  // §5.3 homes it under extensions.structured_light; migrated/preset
  // documents carry it under extensions.simulation_assumptions. Both spellings
  // are read, and two different values are a conflict rather than a silent
  // "last one wins".
  {
    const double primary = OptionalNumber(
        templateJson, "extensions.structured_light.projector_baseline_mm");
    const double legacy = OptionalNumber(
        templateJson, "extensions.simulation_assumptions.projector_baseline_mm");
    if (primary > 0.0 && legacy > 0.0 && std::abs(primary - legacy) > 1e-9) {
      throw Invalid("extensions.structured_light.projector_baseline_mm",
                    "projector baseline is given twice with different values",
                    {{"structured_light_mm", primary},
                     {"simulation_assumptions_mm", legacy}});
    }
    capability.projectorBaselineMm = primary > 0.0 ? primary : legacy;
  }

  // --- provenance --------------------------------------------------------
  const std::string status = OptionalString(templateJson, "provenance.status");
  if (status.empty() || status == "unverified") {
    capability.status = CapabilityStatus::kUnverified;
  } else if (status == "simulation_assumption") {
    capability.status = CapabilityStatus::kSimulationAssumption;
  } else if (status == "configured" || status == "calibrated") {
    capability.status = CapabilityStatus::kConfigured;
  } else {
    throw Invalid("provenance.status",
                  "Unknown capability status: " + status,
                  {{"allowed",
                     {"configured", "simulation_assumption", "unverified", "calibrated"}}});
  }
  const std::string calibration =
      OptionalString(templateJson, "provenance.calibration_status");
  if (!calibration.empty()) {
    capability.calibrationStatus = CalibrationStatusFromString(calibration);
  } else if (capability.status == CapabilityStatus::kConfigured) {
    capability.calibrationStatus = CalibrationStatus::kUnverified;
  } else {
    capability.calibrationStatus = CalibrationStatus::kSimulationIdeal;
  }
  capability.provenanceSource = OptionalString(templateJson, "provenance.source");
  capability.calibrationId = OptionalString(templateJson, "provenance.calibration_id");
  const nlohmann::json* extensions = Find(templateJson, "extensions");
  if (extensions != nullptr && extensions->is_object()) {
    capability.extensions = extensions->get<nlohmann::json::object_t>();
    // Design §5.4: the digest ignores `_note*` and UI-only provenance text.
    // They are dropped at the source so neither the digest nor the
    // canonical serialisation can be moved by a comment.
    StripNonSemantic(capability.extensions);
  }

  ValidateScannerCapability(capability, CapabilityValidation::kDraft);
  capability.capabilityDigest = ScannerCapabilityDigest(capability);
  return capability;
}

}  // namespace

ScannerCapability ParseScannerCapability(const nlohmann::json& templateJson,
                                         const std::string& source) {
  try {
    return ParseScannerCapabilityFields(templateJson);
  } catch (const InspectError& error) {
    if (source.empty()) throw;
    // Carry the template origin into the error context so callers can tell a
    // bad preset apart from sensors.json without parsing the message text.
    nlohmann::json details = error.details();
    if (details.is_object() && !details.contains("source")) {
      details["source"] = source;
    }
    throw InspectError(error.code(), error.what(), std::move(details));
  }
}

// ---------------------------------------------------------------------------
// Validate
// ---------------------------------------------------------------------------

std::vector<std::string> ScannerCapabilityMissingFields(
    const ScannerCapability& capability) {
  std::vector<std::string> missing;
  const bool hasProfile = !capability.fovVsWorkingDistance.empty();
  const bool hasReference = capability.referenceFootprintMm.MaxDimension() > 0.0 &&
                            capability.referenceWorkingDistanceMm > 0.0;
  const bool hasNear = capability.nearFootprintMm.MaxDimension() > 0.0;
  const bool hasFar = capability.farFootprintMm.MaxDimension() > 0.0;
  const bool hasNearFar = hasNear && hasFar;
  if (hasNear != hasFar) {
    if (!hasNear) missing.push_back("fov.near_footprint_mm");
    if (!hasFar) missing.push_back("fov.far_footprint_mm");
  }
  if (capability.referenceFootprintMm.MaxDimension() > 0.0 &&
      !(capability.referenceWorkingDistanceMm > 0.0)) {
    missing.push_back("fov.reference_working_distance_mm");
  }
  if (capability.fovShape == FovShape::kRectangle) {
    if (!hasProfile && !hasReference && !hasNearFar) {
      if (!(capability.fovHorizontalDeg > 0.0)) missing.push_back("fov.horizontal_deg");
      if (!(capability.fovVerticalDeg > 0.0)) missing.push_back("fov.vertical_deg");
    }
  } else if (!hasProfile && !hasReference && !hasNearFar) {
    if (!(capability.fovDiameterDeg > 0.0)) missing.push_back("fov.diameter_deg");
  }
  if (!(capability.minWorkingDistanceMm > 0.0)) {
    missing.push_back("working_distance.min_mm");
  }
  if (!(capability.maxWorkingDistanceMm > 0.0)) {
    missing.push_back("working_distance.max_mm");
  }
  if (!(capability.bestWorkingDistanceMm > 0.0)) {
    missing.push_back("working_distance.best_mm");
  }
  if (!(capability.minScanDistanceMm > 0.0)) {
    missing.push_back("working_distance.min_scan_distance_mm");
  }
  if (!(capability.dofMm.min > 0.0)) missing.push_back("dof.near_mm");
  if (!(capability.dofMm.max > 0.0)) missing.push_back("dof.far_mm");
  if (!(capability.maxIncidenceDeg > 0.0)) missing.push_back("incidence.max_deg");
  if (!(capability.resolution.pointSpacingMm > 0.0)) {
    missing.push_back("resolution.point_spacing_mm");
  }
  return missing;
}

bool IsProductionReady(const ScannerCapability& capability) noexcept {
  if (capability.status != CapabilityStatus::kConfigured ||
      capability.calibrationStatus != CalibrationStatus::kCalibrated) {
    return false;
  }
  try {
    ValidateScannerCapability(capability, CapabilityValidation::kRequired);
  } catch (const InspectError&) {
    return false;
  } catch (const std::exception&) {
    // `noexcept` is part of the Python binding contract: an exception escaping
    // here would std::terminate() the whole interpreter. Any unexpected STL or
    // JSON failure is reported as "not production ready" (fail-closed), never
    // as a process abort.
    return false;
  } catch (...) {
    return false;
  }
  return true;
}

double ScannerCapability::MaxFootprintDimensionMm() const {
  if (!(dofMm.max > 0.0)) return 0.0;
  FootprintMm footprint;
  if (!MakeEffectiveFov(*this).Footprint(dofMm.max, &footprint)) return 0.0;
  return footprint.MaxDimension();
}

void ValidateScannerCapability(const ScannerCapability& capability,
                               CapabilityValidation validation) {
  if (capability.scannerId.empty()) {
    throw Invalid("template_id", "template_id must be a non-empty string");
  }
  if (capability.modelName.empty()) {
    throw Invalid("model_name", "model_name must be a non-empty string");
  }
  if (!IsKnownSensorType(capability.sensorType)) {
    throw Invalid("sensor_type", "Unknown sensor type: " + capability.sensorType);
  }

  // Finiteness first: NaN passes every "x > 0" test, so it must never get
  // further than this table.
  const std::pair<const char*, double> numbers[] = {
      {"fov.horizontal_deg", capability.fovHorizontalDeg},
      {"fov.vertical_deg", capability.fovVerticalDeg},
      {"fov.diameter_deg", capability.fovDiameterDeg},
      {"fov.consistency_tolerance", capability.fovConsistencyTolerance},
      {"fov.reference_working_distance_mm", capability.referenceWorkingDistanceMm},
      {"working_distance.min_mm", capability.minWorkingDistanceMm},
      {"working_distance.max_mm", capability.maxWorkingDistanceMm},
      {"working_distance.best_mm", capability.bestWorkingDistanceMm},
      {"working_distance.min_scan_distance_mm", capability.minScanDistanceMm},
      {"dof.near_mm", capability.dofMm.min},
      {"dof.far_mm", capability.dofMm.max},
      {"incidence.best_deg", capability.bestIncidenceDeg},
      {"incidence.max_deg", capability.maxIncidenceDeg},
      {"occlusion.tolerance", capability.occlusionTolerance},
      {"occlusion.margin_mm", capability.occlusionMarginMm},
      {"resolution.point_spacing_mm", capability.resolution.pointSpacingMm},
      {"resolution.lateral_resolution_mm", capability.resolution.lateralResolutionMm},
      {"resolution.depth_resolution_mm", capability.resolution.depthResolutionMm},
      {"resolution.repeatability_mm", capability.resolution.repeatabilityMm},
      {"frame_time_s", capability.frameTimeS},
      {"projector_baseline_mm", capability.projectorBaselineMm}};
  for (const auto& entry : numbers) {
    if (!std::isfinite(entry.second)) {
      throw Invalid(entry.first, std::string(entry.first) + " must be finite");
    }
  }
  const auto validateFootprintNumbers = [&](const FootprintMm& footprint,
                                             const char* field) {
    for (const auto& entry : {std::pair<const char*, double>{"width", footprint.width},
                              {"height", footprint.height},
                              {"diameter", footprint.diameter}}) {
      if (!std::isfinite(entry.second)) {
        throw Invalid(std::string(field) + "." + entry.first,
                      std::string(field) + "." + entry.first + " must be finite");
      }
      if (entry.second < 0.0) {
        throw Invalid(std::string(field) + "." + entry.first,
                      std::string(field) + "." + entry.first + " must be non-negative");
      }
    }
  };
  validateFootprintNumbers(capability.referenceFootprintMm,
                           "fov.reference_footprint_mm");
  validateFootprintNumbers(capability.nearFootprintMm, "fov.near_footprint_mm");
  validateFootprintNumbers(capability.farFootprintMm, "fov.far_footprint_mm");
  for (const FovProfileSample& sample : capability.fovVsWorkingDistance) {
    validateFootprintNumbers(sample.footprint, "fov.vs_working_distance");
    if (!std::isfinite(sample.workingDistanceMm)) {
      throw Invalid("fov.vs_working_distance.working_distance_mm",
                    "profile working distance must be finite");
    }
  }
  const auto angleIfPresent = [&](double value, const char* field) {
    if (value != 0.0 && !(value > 0.0 && value < 180.0)) {
      throw Invalid(field, std::string(field) + " must lie in (0, 180) when present");
    }
  };
  angleIfPresent(capability.fovHorizontalDeg, "fov.horizontal_deg");
  angleIfPresent(capability.fovVerticalDeg, "fov.vertical_deg");
  angleIfPresent(capability.fovDiameterDeg, "fov.diameter_deg");
  const auto positiveIfPresent = [&](double value, const char* field) {
    if (value != 0.0 && !(value > 0.0)) {
      throw Invalid(field, std::string(field) + " must be positive when present");
    }
  };
  positiveIfPresent(capability.referenceWorkingDistanceMm,
                   "fov.reference_working_distance_mm");
  positiveIfPresent(capability.minWorkingDistanceMm, "working_distance.min_mm");
  positiveIfPresent(capability.maxWorkingDistanceMm, "working_distance.max_mm");
  positiveIfPresent(capability.bestWorkingDistanceMm, "working_distance.best_mm");
  positiveIfPresent(capability.minScanDistanceMm,
                   "working_distance.min_scan_distance_mm");
  positiveIfPresent(capability.dofMm.min, "dof.near_mm");
  positiveIfPresent(capability.dofMm.max, "dof.far_mm");
  positiveIfPresent(capability.resolution.pointSpacingMm,
                   "resolution.point_spacing_mm");
  // An engineering tolerance of 0 would demand bit equality; one of >= 1 would
  // accept a footprint twice the size of what the angles describe.
  if (!(capability.fovConsistencyTolerance > 0.0 &&
        capability.fovConsistencyTolerance < 1.0)) {
    throw Invalid("fov.consistency_tolerance",
                  "must lie in (0, 1); the kernel default is 1e-6",
                  {{"value", capability.fovConsistencyTolerance}});
  }

  const bool rectangle = capability.fovShape == FovShape::kRectangle;
  // A circular FOV takes diameter only; a rectangle takes width/height only.
  const auto checkShape = [&](const FootprintMm& footprint, const char* field) {
    if (footprint.MaxDimension() <= 0.0) return;
    if (rectangle && footprint.diameter > 0.0) {
      throw Invalid(field, "a rectangular FOV must not carry a diameter");
    }
    if (!rectangle && (footprint.width > 0.0 || footprint.height > 0.0)) {
      throw Invalid(field, "a circular FOV must not carry width/height");
    }
  };
  if (rectangle && capability.fovDiameterDeg > 0.0) {
    throw Invalid("fov.diameter_deg", "a rectangular FOV must not carry a diameter");
  }
  if (!rectangle && (capability.fovHorizontalDeg > 0.0 ||
                     capability.fovVerticalDeg > 0.0)) {
    throw Invalid("fov.horizontal_deg",
                  "a circular FOV must be described by diameter_deg");
  }
  checkShape(capability.referenceFootprintMm, "fov.reference_footprint_mm");
  checkShape(capability.nearFootprintMm, "fov.near_footprint_mm");
  checkShape(capability.farFootprintMm, "fov.far_footprint_mm");
  // A footprint that is present must be complete for its shape: a rectangle
  // with height 0 (or a circle with diameter 0) covers nothing and would make
  // every point "outside the FOV" for a reason the user cannot see.
  const auto checkComplete = [&](const FootprintMm& footprint, const char* field) {
    if (footprint.MaxDimension() <= 0.0) return;
    if (rectangle && !(footprint.width > 0.0 && footprint.height > 0.0)) {
      throw Invalid(field, "a rectangular footprint needs width and height");
    }
    if (!rectangle && !(footprint.diameter > 0.0)) {
      throw Invalid(field, "a circular footprint needs a diameter");
    }
  };
  checkComplete(capability.referenceFootprintMm, "fov.reference_footprint_mm");
  checkComplete(capability.nearFootprintMm, "fov.near_footprint_mm");
  checkComplete(capability.farFootprintMm, "fov.far_footprint_mm");

  // Profile: strictly increasing WD, positive sizes, consistent shape.
  for (std::size_t i = 0; i < capability.fovVsWorkingDistance.size(); ++i) {
    const FovProfileSample& sample = capability.fovVsWorkingDistance[i];
    const std::string field = "fov.vs_working_distance";
    if (!(sample.workingDistanceMm > 0.0)) {
      throw Invalid(field, "profile working distances must be positive",
                    {{"index", static_cast<int>(i)}});
    }
    if (i > 0 && !(sample.workingDistanceMm >
                   capability.fovVsWorkingDistance[i - 1].workingDistanceMm)) {
      throw Invalid(field,
                    "profile working distances must be strictly increasing",
                    {{"index", static_cast<int>(i)}});
    }
    if (sample.footprint.MaxDimension() <= 0.0) {
      throw Invalid(field, "profile samples need a positive size",
                    {{"index", static_cast<int>(i)}});
    }
    checkShape(sample.footprint, field.c_str());
    checkComplete(sample.footprint, field.c_str());
  }

  // Angles vs. reference footprint (§5.2): both present -> they must agree.
  // Only a document that actually declares angles can be cross-checked: a
  // footprint-only template deliberately has null angles (read back as 0), so
  // comparing them would reject every multi-line preset. Conversely setting
  // representation="footprint" does not excuse angles that are present and
  // disagree with the declared frame.
  const bool anglesDeclared = capability.fovHorizontalDeg > 0.0 ||
                              capability.fovVerticalDeg > 0.0 ||
                              capability.fovDiameterDeg > 0.0;
  if (anglesDeclared &&
      capability.referenceFootprintMm.MaxDimension() > 0.0 &&
      capability.referenceWorkingDistanceMm > 0.0 &&
      capability.fovVsWorkingDistance.empty()) {
    double relativeError = 0.0;
    if (rectangle) {
      const double widthAtRef =
          2.0 * capability.referenceWorkingDistanceMm *
          std::tan(capability.FovHorizontalRad() * 0.5);
      const double heightAtRef =
          2.0 * capability.referenceWorkingDistanceMm *
          std::tan(capability.FovVerticalRad() * 0.5);
      const double widthError =
          std::abs(widthAtRef - capability.referenceFootprintMm.width) /
          capability.referenceFootprintMm.width;
      const double heightError =
          std::abs(heightAtRef - capability.referenceFootprintMm.height) /
          capability.referenceFootprintMm.height;
      relativeError = std::max(widthError, heightError);
      if (relativeError > capability.fovConsistencyTolerance) {
        throw Invalid(
            "fov.reference_footprint_mm",
            "angles and reference footprint disagree at the reference WD",
            {{"width_from_angles_mm", widthAtRef},
             {"width_footprint_mm", capability.referenceFootprintMm.width},
             {"height_from_angles_mm", heightAtRef},
             {"height_footprint_mm", capability.referenceFootprintMm.height},
             {"relative_error", relativeError},
             {"tolerance", capability.fovConsistencyTolerance}});
      }
    } else {
      const double diameterAtRef =
          2.0 * capability.referenceWorkingDistanceMm *
          std::tan(capability.FovDiameterRad() * 0.5);
      relativeError =
          std::abs(diameterAtRef - capability.referenceFootprintMm.diameter) /
          capability.referenceFootprintMm.diameter;
      if (relativeError > capability.fovConsistencyTolerance) {
        throw Invalid(
            "fov.reference_footprint_mm",
            "angles and reference footprint disagree at the reference WD",
            {{"diameter_from_angles_mm", diameterAtRef},
             {"diameter_footprint_mm", capability.referenceFootprintMm.diameter},
             {"relative_error", relativeError},
             {"tolerance", capability.fovConsistencyTolerance}});
      }
    }
  }

  // Ordering, checked only among the values that are present (> 0).
  const auto ordered = [&](double low, double high, const char* field) {
    if (low > 0.0 && high > 0.0 && !(low <= high)) {
      throw Invalid(field, std::string(field) + " is violated",
                    {{"low", low}, {"high", high}});
    }
  };
  ordered(capability.minScanDistanceMm, capability.minWorkingDistanceMm,
          "min_scan_distance_mm <= working_distance.min_mm");
  ordered(capability.minWorkingDistanceMm, capability.bestWorkingDistanceMm,
          "working_distance.min_mm <= working_distance.best_mm");
  ordered(capability.bestWorkingDistanceMm, capability.maxWorkingDistanceMm,
          "working_distance.best_mm <= working_distance.max_mm");
  ordered(capability.dofMm.min, capability.dofMm.max, "dof.near_mm <= dof.far_mm");
  ordered(capability.dofMm.min, capability.bestWorkingDistanceMm,
          "dof.near_mm <= working_distance.best_mm");
  ordered(capability.bestWorkingDistanceMm, capability.dofMm.max,
          "working_distance.best_mm <= dof.far_mm");
  ordered(capability.minScanDistanceMm, capability.dofMm.min,
          "min_scan_distance_mm <= dof.near_mm");
  ordered(capability.dofMm.max, capability.maxWorkingDistanceMm,
          "dof.far_mm <= working_distance.max_mm");
  // The hardware range and the effective DOF must intersect.
  if (capability.dofMm.max > 0.0 && capability.minWorkingDistanceMm > 0.0 &&
      !(capability.dofMm.max >= capability.minWorkingDistanceMm)) {
    throw Invalid("dof.far_mm",
                  "the effective DOF and the hardware working range do not intersect",
                  {{"dof.far_mm", capability.dofMm.max},
                   {"working_distance.min_mm", capability.minWorkingDistanceMm}});
  }

  if (capability.maxIncidenceDeg != 0.0 &&
      !(capability.maxIncidenceDeg > 0.0 && capability.maxIncidenceDeg < 90.0)) {
    throw Invalid("incidence.max_deg", "must satisfy 0 < max_deg < 90",
                  {{"value", capability.maxIncidenceDeg}});
  }
  if (capability.bestIncidenceDeg < 0.0 ||
      (capability.maxIncidenceDeg > 0.0 &&
       !(capability.bestIncidenceDeg <= capability.maxIncidenceDeg))) {
    throw Invalid("incidence.best_deg", "must satisfy 0 <= best_deg <= max_deg",
                  {{"best_deg", capability.bestIncidenceDeg},
                   {"max_deg", capability.maxIncidenceDeg}});
  }
  if (capability.occlusionTolerance < 0.0 || capability.occlusionTolerance > 1.0) {
    throw Invalid("occlusion.tolerance", "must lie in [0, 1]",
                  {{"value", capability.occlusionTolerance}});
  }
  if (capability.occlusionMarginMm < 0.0) {
    throw Invalid("occlusion.margin_mm", "must be non-negative");
  }
  positiveIfPresent(capability.resolution.lateralResolutionMm,
                    "resolution.lateral_resolution_mm");
  positiveIfPresent(capability.resolution.depthResolutionMm,
                    "resolution.depth_resolution_mm");
  positiveIfPresent(capability.resolution.repeatabilityMm,
                    "resolution.repeatability_mm");
  positiveIfPresent(capability.frameTimeS, "frame_time_s");
  positiveIfPresent(capability.projectorBaselineMm, "projector_baseline_mm");
  if (capability.resolution.samplesPerFrame < 0) {
    throw Invalid("resolution.samples_per_frame", "must be positive when present");
  }

  if (validation == CapabilityValidation::kRequired) {
    const std::vector<std::string> missing =
        ScannerCapabilityMissingFields(capability);
    if (!missing.empty()) {
      nlohmann::json list = nlohmann::json::array();
      for (const std::string& field : missing) list.push_back(field);
      throw InspectError(
          ErrorCode::kConfigIncomplete,
          "scanner capability is missing judging quantities",
          nlohmann::json{{"scanner_id", capability.scannerId}, {"missing", list}});
    }
  }

  // Judged whenever both operands are present (draft or required): a point
  // spacing larger than the whole footprint is a unit error, not a gap.
  const double farDimension = capability.MaxFootprintDimensionMm();
  if (farDimension > 0.0 &&
      !(capability.resolution.pointSpacingMm < farDimension)) {
    throw Invalid("resolution.point_spacing_mm",
                  "point spacing must be smaller than the far footprint",
                  {{"point_spacing_mm", capability.resolution.pointSpacingMm},
                   {"far_footprint_max_mm", farDimension}});
  }
}

// ---------------------------------------------------------------------------
// Serialize / digest
// ---------------------------------------------------------------------------

nlohmann::json SerializeScannerCapability(const ScannerCapability& capability) {
  nlohmann::json out;
  out["schema_version"] = "2.0";
  out["template_id"] = capability.scannerId;
  out["model_name"] = capability.modelName;
  out["sensor_type"] = capability.sensorType;
  out["units"] = {{"length", "mm"}, {"angle", "deg"}, {"time", "s"}};

  nlohmann::json fov;
  fov["shape"] = std::string(FovShapeToString(capability.fovShape));
  fov["representation"] =
      std::string(FovRepresentationToString(capability.fovRepresentation));
  if (capability.fovHorizontalDeg > 0.0) {
    fov["horizontal_deg"] = capability.fovHorizontalDeg;
  }
  if (capability.fovVerticalDeg > 0.0) {
    fov["vertical_deg"] = capability.fovVerticalDeg;
  }
  if (capability.fovDiameterDeg > 0.0) {
    fov["diameter_deg"] = capability.fovDiameterDeg;
  }
  if (capability.referenceFootprintMm.MaxDimension() > 0.0) {
    fov["reference_footprint_mm"] =
        FootprintToJson(capability.referenceFootprintMm);
    if (capability.referenceWorkingDistanceMm > 0.0) {
      fov["reference_working_distance_mm"] = capability.referenceWorkingDistanceMm;
    }
  }
  if (capability.nearFootprintMm.MaxDimension() > 0.0) {
    fov["near_footprint_mm"] = FootprintToJson(capability.nearFootprintMm);
  }
  if (capability.farFootprintMm.MaxDimension() > 0.0) {
    fov["far_footprint_mm"] = FootprintToJson(capability.farFootprintMm);
  }
  if (!capability.fovVsWorkingDistance.empty()) {
    nlohmann::json profile = nlohmann::json::array();
    for (const FovProfileSample& sample : capability.fovVsWorkingDistance) {
      nlohmann::json node = FootprintToJson(sample.footprint);
      node["working_distance_mm"] = sample.workingDistanceMm;
      profile.push_back(node);
    }
    fov["vs_working_distance"] = profile;
  }
  if (capability.fovConsistencyTolerance != 1e-6) {
    fov["consistency_tolerance"] = capability.fovConsistencyTolerance;
  }
  out["fov"] = fov;

  nlohmann::json workingDistance;
  if (capability.minWorkingDistanceMm > 0.0) {
    workingDistance["min_mm"] = capability.minWorkingDistanceMm;
  }
  if (capability.maxWorkingDistanceMm > 0.0) {
    workingDistance["max_mm"] = capability.maxWorkingDistanceMm;
  }
  if (capability.bestWorkingDistanceMm > 0.0) {
    workingDistance["best_mm"] = capability.bestWorkingDistanceMm;
  }
  if (capability.minScanDistanceMm > 0.0) {
    workingDistance["min_scan_distance_mm"] = capability.minScanDistanceMm;
  }
  out["working_distance"] = workingDistance;
  out["dof"] = {{"near_mm", capability.dofMm.min},
                {"far_mm", capability.dofMm.max}};
  out["incidence"] = {{"best_deg", capability.bestIncidenceDeg},
                      {"max_deg", capability.maxIncidenceDeg}};
  out["occlusion"] = {
      {"policy", std::string(OcclusionPolicyToString(capability.occlusionPolicy))},
      {"tolerance", capability.occlusionTolerance},
      {"margin_mm", capability.occlusionMarginMm}};

  nlohmann::json resolution;
  if (capability.resolution.pointSpacingMm > 0.0) {
    resolution["point_spacing_mm"] = capability.resolution.pointSpacingMm;
  }
  if (capability.resolution.lateralResolutionMm > 0.0) {
    resolution["lateral_resolution_mm"] = capability.resolution.lateralResolutionMm;
  }
  if (capability.resolution.depthResolutionMm > 0.0) {
    resolution["depth_resolution_mm"] = capability.resolution.depthResolutionMm;
  }
  if (capability.resolution.repeatabilityMm > 0.0) {
    resolution["repeatability_mm"] = capability.resolution.repeatabilityMm;
  }
  if (capability.resolution.samplesPerFrame > 0) {
    resolution["samples_per_frame"] = capability.resolution.samplesPerFrame;
  }
  out["resolution"] = resolution;
  if (capability.frameTimeS > 0.0) out["frame_time_s"] = capability.frameTimeS;
  out["extensions"] = capability.extensions;

  nlohmann::json provenance;
  provenance["status"] =
      std::string(CapabilityStatusToString(capability.status));
  provenance["calibration_status"] =
      std::string(CalibrationStatusToString(capability.calibrationStatus));
  if (!capability.provenanceSource.empty()) {
    provenance["source"] = capability.provenanceSource;
  }
  provenance["calibration_id"] = capability.calibrationId.empty()
                                     ? nlohmann::json()
                                     : nlohmann::json(capability.calibrationId);
  out["provenance"] = provenance;
  if (!capability.capabilityDigest.empty()) {
    out["capability_digest"] = capability.capabilityDigest;
  }
  return out;
}

std::string ScannerCapabilityDigest(const ScannerCapability& capability) {
  nlohmann::json canonical = SerializeScannerCapability(capability);
  // Identity, not content: renaming a template must not invalidate its plans
  // (design §5.4 lists template_id alongside the audit keys as non-semantic).
  // The id travels next to the digest in report.json (§10.4), never inside it.
  canonical.erase("capability_digest");
  canonical.erase("template_id");
  return Sha256Hex(canonical.dump());
}

}  // namespace inspect_studio
