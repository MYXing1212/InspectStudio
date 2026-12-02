// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Unified scanner capability contract (GPU-first scanner design §5).
//
// One capability model per scanner. It accepts an angular FOV, a reference
// footprint, or a footprint-vs-working-distance profile, but at run time it
// yields exactly ONE effective FOV (`MakeEffectiveFov`). Every cross-field
// constraint in §5.2 is enforced by `ValidateScannerCapability`, so a
// capability that passed validation can be consumed without re-checking.
//
// Units: mm and rad inside the kernel. JSON keeps `*_deg` for compatibility
// with sensors.json; the parser converts on construction.

#ifndef INSPECT_SCANNER_CAPABILITY_H_
#define INSPECT_SCANNER_CAPABILITY_H_

#include "inspect/Types.h"

#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace inspect_studio {

// ---------------------------------------------------------------------------
// Enumerations (stable string forms are the wire contract)
// ---------------------------------------------------------------------------

enum class FovShape { kRectangle, kCircle };
enum class FovRepresentation { kAngles, kFootprint, kProfile };
enum class OcclusionPolicy { kReject, kScore, kTolerance };
enum class CapabilityStatus {
  kConfigured,            // every judging quantity came from confirmed data
  kSimulationAssumption,  // at least one judging quantity is a simulation value
  kUnverified,            // required quantities are missing
  kInvalid,
};
enum class CalibrationStatus { kSimulationIdeal, kCalibrated, kUnverified };

const char* FovShapeToString(FovShape value) noexcept;
const char* FovRepresentationToString(FovRepresentation value) noexcept;
const char* OcclusionPolicyToString(OcclusionPolicy value) noexcept;
const char* CapabilityStatusToString(CapabilityStatus value) noexcept;
const char* CalibrationStatusToString(CalibrationStatus value) noexcept;

FovShape FovShapeFromString(const std::string& text);
FovRepresentation FovRepresentationFromString(const std::string& text);
OcclusionPolicy OcclusionPolicyFromString(const std::string& text);
CalibrationStatus CalibrationStatusFromString(const std::string& text);

// ---------------------------------------------------------------------------
// Value objects
// ---------------------------------------------------------------------------

struct RangeMm {
  double min = 0.0;
  double max = 0.0;
};

/// A footprint at one depth. A rectangle fills width/height (diameter == 0),
/// a circle fills diameter (width/height == 0).
struct FootprintMm {
  double width = 0.0;
  double height = 0.0;
  double diameter = 0.0;

  /// Largest lateral extent; what `pointSpacingMm` is compared against.
  double MaxDimension() const noexcept {
    return std::max(std::max(width, height), diameter);
  }
};

struct FovProfileSample {
  double workingDistanceMm = 0.0;
  FootprintMm footprint;
};

struct ResolutionSpec {
  double pointSpacingMm = 0.0;       // required, > 0
  double lateralResolutionMm = 0.0;  // optional, > 0 when present
  double depthResolutionMm = 0.0;    // optional, > 0 when present
  double repeatabilityMm = 0.0;      // optional, > 0 when present
  int samplesPerFrame = 0;           // optional, > 0 when present
};

struct ScannerCapability {
  std::string scannerId;
  std::string modelName;
  std::string sensorType;  // area_structured_light | multi_line_structured_light

  FovShape fovShape = FovShape::kRectangle;
  FovRepresentation fovRepresentation = FovRepresentation::kAngles;
  double fovHorizontalDeg = 0.0;  // rectangle only
  double fovVerticalDeg = 0.0;    // rectangle only
  double fovDiameterDeg = 0.0;    // circle only
  FootprintMm nearFootprintMm;    // optional (two-point profile with far)
  FootprintMm farFootprintMm;     // optional
  /// Reference footprint at `referenceWorkingDistanceMm`. Together with the
  /// angles it forms the "consistency model" of §5.2 (both must agree).
  FootprintMm referenceFootprintMm;
  double referenceWorkingDistanceMm = 0.0;
  std::vector<FovProfileSample> fovVsWorkingDistance;
  /// Relative tolerance for "angles vs. reference footprint agree" (§5.2).
  double fovConsistencyTolerance = 1e-6;

  double minWorkingDistanceMm = 0.0;
  double maxWorkingDistanceMm = 0.0;
  double bestWorkingDistanceMm = 0.0;
  double minScanDistanceMm = 0.0;
  RangeMm dofMm;  // effective interval, near/far inclusive

  double bestIncidenceDeg = 0.0;  // >= 0
  double maxIncidenceDeg = 0.0;   // hard limit, < 90
  double occlusionTolerance = 0.0;  // [0, 1]
  double occlusionMarginMm = 0.0;   // >= 0
  OcclusionPolicy occlusionPolicy = OcclusionPolicy::kReject;

  ResolutionSpec resolution;
  double frameTimeS = 0.0;  // optional, > 0 for time estimates
  /// Stereo baseline between camera and projector, mm. 0 = no projector.
  double projectorBaselineMm = 0.0;

  CalibrationStatus calibrationStatus = CalibrationStatus::kUnverified;
  CapabilityStatus status = CapabilityStatus::kUnverified;
  std::string provenanceSource;  // file / preset / "migrated_from_schema_0.1"
  std::string calibrationId;
  /// Everything the model does not judge (line_count, imaging, notes...).
  /// Round-tripped untouched; part of the digest so a change invalidates plans.
  nlohmann::json extensions = nlohmann::json::object();
  /// Set by Parse/Serialize callers; never part of the digest itself.
  std::string capabilityDigest;

  /// Largest footprint this scanner can produce (at dof.far), 0 when unknown.
  /// Needed by validation (point spacing < footprint) and by the GUI.
  double MaxFootprintDimensionMm() const;

  // Radian accessors (the kernel never judges in degrees).
  double FovHorizontalRad() const noexcept { return fovHorizontalDeg * kDegToRad; }
  double FovVerticalRad() const noexcept { return fovVerticalDeg * kDegToRad; }
  double FovDiameterRad() const noexcept { return fovDiameterDeg * kDegToRad; }
  double BestIncidenceRad() const noexcept { return bestIncidenceDeg * kDegToRad; }
  double MaxIncidenceRad() const noexcept { return maxIncidenceDeg * kDegToRad; }

  static constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
};

// ---------------------------------------------------------------------------
// Parse / validate / serialize / digest
// ---------------------------------------------------------------------------

/// Strictness of `ValidateScannerCapability`.
enum class CapabilityValidation {
  /// Only the fields that are present are checked (an editable template).
  kDraft,
  /// Every judging quantity must be present (a capability that will be used
  /// to produce a plan). Missing fields raise CONFIG_INCOMPLETE.
  kRequired,
};

/// Parses a schema 2.0 scanner template (design §10.1). Type, unit and
/// finiteness errors raise CONFIG_INVALID with the JSON field in `details`.
/// Presence is NOT checked here; see ValidateScannerCapability.
ScannerCapability ParseScannerCapability(const nlohmann::json& templateJson,
                                         const std::string& source);

/// Throws InspectError(CONFIG_INVALID) on any violated constraint, or
/// CONFIG_INCOMPLETE under kRequired when a judging quantity is missing.
void ValidateScannerCapability(const ScannerCapability& capability,
                               CapabilityValidation validation);

/// Names of the required judging quantities that are absent/zero.
std::vector<std::string> ScannerCapabilityMissingFields(
    const ScannerCapability& capability);

/// True when every judging quantity is present AND nothing is a simulation
/// assumption. Only then may a capability feed a production export.
bool IsProductionReady(const ScannerCapability& capability) noexcept;

/// Pure function: same capability -> same JSON (sorted keys, no clock, no
/// paths). Schema 2.0 template shape, angles in degrees.
nlohmann::json SerializeScannerCapability(const ScannerCapability& capability);

/// "sha256:<hex>" over the canonical serialization without the digest field.
std::string ScannerCapabilityDigest(const ScannerCapability& capability);

/// Bridge from the legacy sensors.json 0.1 area-sensor parameters. Values that
/// came from simulation assumptions keep the capability in
/// simulation_assumption state; min/max working distance stay unknown (0).
ScannerCapability CapabilityFromAreaSensorParams(
    const struct AreaSensorParams& params, const std::string& scannerId);

// ---------------------------------------------------------------------------
// Effective FOV (the ONE run-time FOV derived from a validated capability)
// ---------------------------------------------------------------------------

struct EffectiveFov {
  FovShape shape = FovShape::kRectangle;
  FovRepresentation representation = FovRepresentation::kAngles;
  // Angle model
  double tanHalfWidth = 0.0;
  double tanHalfHeight = 0.0;
  double tanHalfRadius = 0.0;
  // Footprint model (pinhole scaling from one reference sample)
  double referenceWdMm = 0.0;
  double halfWidthRefMm = 0.0;
  double halfHeightRefMm = 0.0;
  double radiusRefMm = 0.0;
  // Profile model (piecewise linear, strictly increasing WD, no extrapolation)
  std::vector<double> wdMm;
  std::vector<double> halfWidthMm;
  std::vector<double> halfHeightMm;
  std::vector<double> radiusMm;

  /// Footprint at depth `zMm` (z > 0), in mm. False when a profile is asked
  /// outside its measured range; `out` is then left untouched (no
  /// extrapolation, design §5.2).
  bool Footprint(double zMm, FootprintMm* out) const noexcept;

  nlohmann::json ToJson() const;
};

/// Requires a validated capability. Precedence (§5.2):
/// profile > consistent angles + reference footprint > single angles /
/// footprint. near/far footprints form a two-point profile.
EffectiveFov MakeEffectiveFov(const ScannerCapability& capability);

struct FovEvaluation {
  bool inside = false;
  bool profileOutOfRange = false;
  double depthMm = 0.0;      // z in the sensor frame
  double marginMm = 0.0;     // > 0 inside, < 0 outside
  double marginRatio = 0.0;  // margin / smallest half extent
  FootprintMm footprint;
};

/// Point (x, y, z) in the sensor frame (+z = optical axis).
FovEvaluation EvaluateFov(const EffectiveFov& fov, double xMm, double yMm,
                          double zMm) noexcept;

}  // namespace inspect_studio

#endif  // INSPECT_SCANNER_CAPABILITY_H_
