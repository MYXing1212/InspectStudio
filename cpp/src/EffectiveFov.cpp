// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// The ONE effective FOV derived from a validated ScannerCapability
// (GPU-first scanner design §5.2), plus the legacy sensors.json bridge.

#include "inspect/ScannerCapability.h"

#include "inspect/SensorModel.h"

#include <algorithm>
#include <limits>

namespace inspect_studio {

bool EffectiveFov::Footprint(double zMm, FootprintMm* out) const noexcept {
  if (out == nullptr || !std::isfinite(zMm) || !(zMm > 0.0)) return false;
  switch (representation) {
    case FovRepresentation::kProfile: {
      if (wdMm.empty()) return false;
      // No extrapolation outside the measured range (§5.2).
      if (zMm < wdMm.front() || zMm > wdMm.back()) return false;
      std::size_t index = 0;
      double t = 0.0;
      if (wdMm.size() == 1) {
        // One sample: pinhole scaling from that depth.
        const double scale = zMm / wdMm.front();
        out->width = 2.0 * halfWidthMm[0] * scale;
        out->height = 2.0 * halfHeightMm[0] * scale;
        out->diameter = 2.0 * radiusMm[0] * scale;
        return true;
      }
      const auto upperIt = std::lower_bound(wdMm.begin(), wdMm.end(), zMm);
      const std::ptrdiff_t last = static_cast<std::ptrdiff_t>(wdMm.size()) - 1;
      const std::size_t upper =
          static_cast<std::size_t>(std::min(upperIt - wdMm.begin(), last));
      if (wdMm[upper] == zMm) {
        index = upper;
      } else {
        index = upper - 1;
        const double span = wdMm[upper] - wdMm[index];
        t = span > 0.0 ? (zMm - wdMm[index]) / span : 0.0;
      }
      const std::size_t next = std::min(index + 1, wdMm.size() - 1);
      out->width = 2.0 * (halfWidthMm[index] + t * (halfWidthMm[next] - halfWidthMm[index]));
      out->height =
          2.0 * (halfHeightMm[index] + t * (halfHeightMm[next] - halfHeightMm[index]));
      out->diameter = 2.0 * (radiusMm[index] + t * (radiusMm[next] - radiusMm[index]));
      return true;
    }
    case FovRepresentation::kFootprint: {
      // Pinhole model: the footprint scales linearly with depth.
      if (!(referenceWdMm > 0.0)) return false;
      const double scale = zMm / referenceWdMm;
      out->width = 2.0 * halfWidthRefMm * scale;
      out->height = 2.0 * halfHeightRefMm * scale;
      out->diameter = 2.0 * radiusRefMm * scale;
      return true;
    }
    case FovRepresentation::kAngles:
    default: {
      out->width = 2.0 * zMm * tanHalfWidth;
      out->height = 2.0 * zMm * tanHalfHeight;
      out->diameter = 2.0 * zMm * tanHalfRadius;
      return true;
    }
  }
}

nlohmann::json EffectiveFov::ToJson() const {
  nlohmann::json profile = nlohmann::json::array();
  for (std::size_t sample = 0; sample < wdMm.size(); ++sample) {
    nlohmann::json node;
    node["working_distance_mm"] = wdMm[sample];
    if (halfWidthMm[sample] > 0.0) node["width_mm"] = 2.0 * halfWidthMm[sample];
    if (halfHeightMm[sample] > 0.0) node["height_mm"] = 2.0 * halfHeightMm[sample];
    if (radiusMm[sample] > 0.0) node["diameter_mm"] = 2.0 * radiusMm[sample];
    profile.push_back(node);
  }
  return {{"shape", std::string(FovShapeToString(shape))},
          {"representation", std::string(FovRepresentationToString(representation))},
          {"tan_half_width", tanHalfWidth},
          {"tan_half_height", tanHalfHeight},
          {"tan_half_radius", tanHalfRadius},
          {"reference_wd_mm", referenceWdMm},
          {"profile", profile}};
}

EffectiveFov MakeEffectiveFov(const ScannerCapability& capability) {
  EffectiveFov fov;
  fov.shape = capability.fovShape;

  std::vector<FovProfileSample> samples = capability.fovVsWorkingDistance;
  // near/far footprints are a two-point profile when no explicit profile exists.
  if (samples.empty() && capability.nearFootprintMm.MaxDimension() > 0.0 &&
      capability.farFootprintMm.MaxDimension() > 0.0 &&
      capability.minWorkingDistanceMm > 0.0 &&
      capability.maxWorkingDistanceMm >= capability.minWorkingDistanceMm) {
    samples = {{capability.minWorkingDistanceMm, capability.nearFootprintMm},
               {capability.maxWorkingDistanceMm, capability.farFootprintMm}};
  }
  if (!samples.empty()) {
    fov.representation = FovRepresentation::kProfile;
    for (const FovProfileSample& sample : samples) {
      fov.wdMm.push_back(sample.workingDistanceMm);
      fov.halfWidthMm.push_back(sample.footprint.width * 0.5);
      fov.halfHeightMm.push_back(sample.footprint.height * 0.5);
      fov.radiusMm.push_back(sample.footprint.diameter * 0.5);
    }
    return fov;
  }
  if (capability.referenceFootprintMm.MaxDimension() > 0.0 &&
      capability.referenceWorkingDistanceMm > 0.0) {
    // Angles and a consistent reference footprint: the pinhole model is exact
    // for both, so the physical quantity (the footprint) is used.
    fov.representation = FovRepresentation::kFootprint;
    fov.referenceWdMm = capability.referenceWorkingDistanceMm;
    fov.halfWidthRefMm = capability.referenceFootprintMm.width * 0.5;
    fov.halfHeightRefMm = capability.referenceFootprintMm.height * 0.5;
    fov.radiusRefMm = capability.referenceFootprintMm.diameter * 0.5;
    return fov;
  }
  fov.representation = FovRepresentation::kAngles;
  fov.tanHalfWidth = std::tan(capability.FovHorizontalRad() * 0.5);
  fov.tanHalfHeight = std::tan(capability.FovVerticalRad() * 0.5);
  fov.tanHalfRadius = std::tan(capability.FovDiameterRad() * 0.5);
  return fov;
}

FovEvaluation EvaluateFov(const EffectiveFov& fov, double xMm, double yMm,
                          double zMm) noexcept {
  FovEvaluation result;
  result.depthMm = zMm;
  if (!(zMm > 0.0) || !std::isfinite(xMm) || !std::isfinite(yMm)) {
    result.inside = false;
    result.marginMm = -std::numeric_limits<double>::infinity();
    result.marginRatio = -std::numeric_limits<double>::infinity();
    return result;
  }
  FootprintMm footprint;
  if (!fov.Footprint(zMm, &footprint)) {
    result.inside = false;
    result.profileOutOfRange = true;
    return result;
  }
  result.footprint = footprint;
  double smallestHalf = 0.0;
  if (fov.shape == FovShape::kCircle) {
    const double radius = footprint.diameter * 0.5;
    result.marginMm = radius - std::sqrt(xMm * xMm + yMm * yMm);
    smallestHalf = radius;
  } else {
    const double halfWidth = footprint.width * 0.5;
    const double halfHeight = footprint.height * 0.5;
    result.marginMm = std::min(halfWidth - std::abs(xMm), halfHeight - std::abs(yMm));
    smallestHalf = std::min(halfWidth, halfHeight);
  }
  result.marginRatio = smallestHalf > 0.0 ? result.marginMm / smallestHalf : 0.0;
  // The boundary itself is measurable: `>= 0`, not `> 0`.
  result.inside = result.marginMm >= 0.0;
  return result;
}

ScannerCapability CapabilityFromAreaSensorParams(const AreaSensorParams& params,
                                                 const std::string& scannerId) {
  ScannerCapability capability;
  capability.scannerId = scannerId.empty() ? "area_structured_light" : scannerId;
  capability.modelName = "TODO_CONFIRM";
  capability.sensorType = SensorTypeToString(SensorType::kAreaStructuredLight);
  capability.fovShape = FovShape::kRectangle;
  capability.fovRepresentation = FovRepresentation::kAngles;
  capability.fovHorizontalDeg = params.fovWidthDeg;
  capability.fovVerticalDeg = params.fovHeightDeg;
  if (params.frameWidthMm > 0.0 && params.frameHeightMm > 0.0 &&
      params.workingDistanceMm > 0.0) {
    capability.referenceFootprintMm.width = params.frameWidthMm;
    capability.referenceFootprintMm.height = params.frameHeightMm;
    capability.referenceWorkingDistanceMm = params.workingDistanceMm;
  }
  // The legacy file has a single working distance and no hardware range: the
  // range stays unknown (0) and the capability is never production ready.
  capability.bestWorkingDistanceMm = params.workingDistanceMm;
  capability.dofMm.min = params.dofMinMm;
  capability.dofMm.max = params.dofMaxMm;
  capability.minScanDistanceMm = params.dofMinMm;
  capability.bestIncidenceDeg = 0.0;
  capability.maxIncidenceDeg = params.maxIncidenceDeg;
  // The legacy angles are back-calculated from the footprint and rounded to
  // two decimals (38.26 deg vs. the exact 38.2573...), a relative error of
  // ~5.6e-4. The software default (1e-6, design §14.2 unconfirmed) would
  // reject the shipped file, so the bridge states the engineering tolerance
  // explicitly instead of silently loosening the default.
  capability.fovConsistencyTolerance = 1e-3;
  capability.occlusionPolicy = OcclusionPolicy::kReject;
  capability.resolution.pointSpacingMm = 0.0;  // not carried by the legacy block
  capability.resolution.depthResolutionMm = params.accuracyMm;
  capability.projectorBaselineMm = params.projectorBaselineMm;
  capability.calibrationStatus = CalibrationStatus::kSimulationIdeal;
  // DOF/angles that came from simulation assumptions keep the capability in
  // the simulation-assumption state; nothing here is a confirmed value.
  capability.status = (params.dofFromConfig && params.swathFromConfig)
                          ? CapabilityStatus::kConfigured
                          : CapabilityStatus::kSimulationAssumption;
  capability.provenanceSource = "sensors.json:0.1";
  ValidateScannerCapability(capability, CapabilityValidation::kDraft);
  capability.capabilityDigest = ScannerCapabilityDigest(capability);
  return capability;
}

}  // namespace inspect_studio
