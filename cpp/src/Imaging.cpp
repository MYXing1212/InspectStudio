// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inspect/Imaging.h"

namespace inspect_studio {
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
