// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// T06 structured-light imaging forward model: shared vocabulary for the
// configuration self-consistency check (V9) and the fail-closed measurement
// entry points. P0-a1 lands the station-semantics declaration (V9-c1) and the
// violation record; later P0-a steps extend this module with the optical chain
// and radiometric kernels. No optical constant is embedded here -- all values
// come from configs/sensors.json via ConfigResolutionLog.

#ifndef INSPECT_IMAGING_H_
#define INSPECT_IMAGING_H_

#include "inspect/ConfigResolution.h"
#include "inspect/Types.h"

#include <string>
#include <vector>

namespace inspect_studio {

/// Station semantics of a declared frame width/height (V9-c1, §2.5.4.1).
/// The same key name `frame_width_mm` carries different meanings on the two
/// devices: nominal (area, derived from 340@490) vs max (multi-line, the
/// far-field single-frame swath). An undeclared value is a fail-closed
/// violation, never silently treated as nominal.
enum class FrameWidthStation {
  kUnspecified = -1,  ///< not declared -> V9-c1 violation
  kNominal = 0,       ///< declared at working_distance_mm
  kMax = 1,           ///< declared at the far end of the DOF
};

inline const char* FrameWidthStationName(FrameWidthStation station) noexcept {
  switch (station) {
    case FrameWidthStation::kNominal: return "nominal";
    case FrameWidthStation::kMax: return "max";
    case FrameWidthStation::kUnspecified: return "unspecified";
  }
  return "unspecified";
}

/// One configuration self-consistency violation. `problem` is a stable,
/// non-localised identifier (docs/design/02 §1.3); `message` is human text.
/// Mirrors the record shape in design/06 §1.4.2 so later V9 checks can append
/// to the same list.
struct ImagingViolation {
  std::string field;
  std::string problem;
  double value = 0.0;
  double bound = 0.0;
  std::string message;

  nlohmann::json ToJson() const {
    return {{"field", field},
            {"problem", problem},
            {"value", value},
            {"bound", bound},
            {"message", message}};
  }
};

namespace imaging {

/// V9-c1: each device's frame width/height must carry a station-semantics
/// declaration. An undeclared device produces one violation; a declared one
/// produces none. This check is purely structural -- it never consults a
/// simulation assumption to decide (§1.6 "assumptions may compute, never
/// judge").
std::vector<ImagingViolation> ValidateFrameWidthStation(
    FrameWidthStation areaStation, FrameWidthStation multiLineStation);

}  // namespace imaging

}  // namespace inspect_studio

#endif  // INSPECT_IMAGING_H_
