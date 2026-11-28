// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inspect/Imaging.h"

#include "inspect/SensorModel.h"
#include "inspect/Scene.h"

#include <iostream>

namespace inspect_studio {

// ---------------------------------------------------------------------------
// P0-a1 ⑤: fail-closed default implementations on SensorModel.
//
// These must never return a plausible-looking "measured" value: a derived
// class that forgets to override gets a loud, honest failure (design §1.4.1).
// ---------------------------------------------------------------------------

MeasurementPrediction SensorModel::predictMeasurement(
    const Vec3&, const Vec3&, const Pose&, const FidelityProfile&) const {
  MeasurementPrediction result;
  result.availability = MeasurementPrediction::Availability::kNotProvided;
  result.measurable = false;
  result.quality = 0.0;
  result.reason = "imaging_not_implemented";
  std::cerr << "[imaging] imaging_not_implemented: SensorModel subclass did "
               "not override predictMeasurement(); returning fail-closed "
               "prediction"
            << std::endl;
  return result;
}

CaptureResult SensorModel::simulateCapture(const Pose&, const Scene&,
                                           const FidelityProfile&) const {
  CaptureResult result;
  result.availability = CaptureFidelity::kGeometricApproximation;
  result.validCount = 0;
  result.invalidCount = 0;
  result.modelStatus = "not_implemented";
  result.modelDiagnostic = "imaging_not_implemented";
  result.summary = nlohmann::json::object();
  result.summary["failure_counts"] = {{"imaging_not_implemented", 0}};
  std::cerr << "[imaging] imaging_not_implemented: SensorModel subclass did "
               "not override simulateCapture(); returning fail-closed capture"
            << std::endl;
  return result;
}

void SensorModel::setImaging(const ImagingParams& params) {
  // P0-a1: store only. Full ValidateImagingParams lands with the optical chain
  // in P0-b; until then the skeleton keeps the fail-closed geometric-proxy
  // default and no numeric verdict is taken from these fields.
  imaging_ = params;
}

namespace imaging {

std::vector<ImagingViolation> ValidateFrameWidthStation(
    FrameWidthStation areaStation, FrameWidthStation multiLineStation) {
  std::vector<ImagingViolation> out;
  if (areaStation == FrameWidthStation::kUnspecified) {
    ImagingViolation violation;
    violation.field = "sensors.area_structured_light.frame_width_station";
    violation.problem = "frame_width_station_missing";
    violation.value = static_cast<double>(areaStation);
    violation.bound = 0.0;  // must be one of {nominal, max}
    violation.message =
        "area frame_width_mm has no station declaration; expected nominal";
    out.push_back(violation);
  }
  if (multiLineStation == FrameWidthStation::kUnspecified) {
    ImagingViolation violation;
    violation.field = "sensors.multi_line_structured_light.frame_width_station";
    violation.problem = "frame_width_station_missing";
    violation.value = static_cast<double>(multiLineStation);
    violation.bound = 0.0;
    violation.message =
        "multi-line frame_width_mm has no station declaration; expected max";
    out.push_back(violation);
  }
  return out;
}

}  // namespace imaging
}  // namespace inspect_studio
