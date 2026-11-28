// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Two structured-light predicates and their deterministic sampling footprints.
// All optical constants come from configs/sensors.json; any missing value is
// taken from the explicitly-labelled simulation_assumptions block and the
// fallback is reported to the caller as a warning string.

#include "inspect/SensorModel.h"

#include "inspect/ConfigLoader.h"
#include "inspect/CoverageEvaluator.h"  // SegmentBlocked (shared ray primitive)

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>

namespace inspect_studio {
namespace {

double IncidenceDegrees(const Vec3& normalInSensor) {
  const double cosine = detail::Clamp(std::abs(normalInSensor.z()), -1.0, 1.0);
  return std::acos(cosine) * detail::kRadToDeg;
}

/// Fidelity degrades confidence but never silently promotes an out-of-range
/// point to measurable. Low fidelity has all degradation knobs switched off.
double ApplyFidelity(double quality, const FidelityProfile& fp,
                     double accuracyMm) {
  double result = detail::Clamp(quality, 0.0, 1.0);
  if (fp.opticalDegradation) {
    result *= detail::Clamp(1.0 - 0.5 * fp.opticalIntensity, 0.25, 1.0);
  }
  if (fp.noiseSigma > 0.0 && accuracyMm > 0.0) {
    const double ratio = fp.noiseSigma / accuracyMm;
    result *= detail::Clamp(1.0 - 0.05 * ratio, 0.25, 1.0);
  }
  if (fp.calibrationError > 0.0 && accuracyMm > 0.0) {
    result *= detail::Clamp(1.0 - 0.02 * fp.calibrationError / accuracyMm,
                            0.25, 1.0);
  }
  return detail::Clamp(result, 0.0, 1.0);
}

/// P0-a1 ⑥: read the frame-width station declaration from the device's own
/// config block. It is a static semantic declaration, NOT a simulation
/// assumption, so it is read only from `sensorNode` -- never from the
/// assumption block (§1.6 "assumptions may compute, never judge"). Missing or
/// unknown values resolve fail-closed to kUnspecified and are recorded so the
/// V9-c1 check can report them. `log` may be null (silent resolution).
inline FrameWidthStation ParseFrameWidthStation(const nlohmann::json& sensorNode,
                                                ConfigResolutionLog* log,
                                                const std::string& key) {
  const nlohmann::json* value = detail::FindJsonPath(sensorNode, "frame_width_station");
  FrameWidthStation station = FrameWidthStation::kUnspecified;
  ValueSource source = ValueSource::kBuiltinDefault;
  if (value != nullptr && value->is_string()) {
    const std::string text = value->get<std::string>();
    if (text == "nominal") station = FrameWidthStation::kNominal;
    if (text == "max") station = FrameWidthStation::kMax;
    source = ValueSource::kConfig;
  }
  // Stored as an integer ordinal so the warning renderer uses the standard
  // `field '...' missing` sentence -- a custom message breaks the round-trip
  // contract between the warnings and value_sources outlets (§10.3).
  if (log != nullptr) {
    log->RecordInt(key, source, static_cast<int>(station));
  }
  return station;
}

}  // namespace

// ---------------------------------------------------------------------------
// Config-derived parameters
// ---------------------------------------------------------------------------

AreaSensorParams AreaSensorParams::FromConfig(
    const nlohmann::json& sensorNode, const nlohmann::json& assumptionNode,
    ConfigResolutionLog* log) {
  AreaSensorParams params;
  const auto num = [&](const char* path, double fallback) {
    return detail::NumberWithFallback(sensorNode, assumptionNode, path, fallback,
                                      log, "sensor.area");
  };
  const auto integer = [&](const char* path, int fallback) {
    return detail::IntWithFallback(sensorNode, assumptionNode, path, fallback,
                                   log, "sensor.area");
  };
  params.fovWidthDeg = num("fov_width_deg", 38.26);
  params.fovHeightDeg = num("fov_height_deg", 21.94);
  params.dofMinMm = num("dof_min_mm", 350.0);
  params.dofMaxMm = num("dof_max_mm", 650.0);
  params.workingDistanceMm = num("working_distance_mm", 490.0);
  params.maxIncidenceDeg = num("max_incidence_deg", 45.0);
  params.accuracyMm = num("accuracy_mm", 0.015);
  params.frameWidthMm = num("frame_width_mm", 340.0);
  params.frameHeightMm = num("frame_height_mm", 190.0);
  params.gridCols = integer("footprint_grid_cols", 21);
  params.gridRows = integer("footprint_grid_rows", 12);
  params.frameWidthStation = ParseFrameWidthStation(
      sensorNode, log, "sensor.area.frame_width_station");
  // P0-a2: the projector baseline is a simulation assumption today. It is
  // resolved through the SAME provenance chain as every other key, so a
  // missing value appears in value_sources/config_warnings instead of being
  // silently treated as "no projector" (design §1.6, D-T06-2 B).
  params.projectorBaselineMm = num("imaging.projector_baseline_mm", 333.0);

  INSPECT_CHECK(params.dofMaxMm > params.dofMinMm, ErrorCode::kConfigInvalid,
                "area sensor dof_max_mm must exceed dof_min_mm");
  INSPECT_CHECK(params.workingDistanceMm > 0.0, ErrorCode::kConfigInvalid,
                "area sensor working_distance_mm must be positive");
  INSPECT_CHECK(params.maxIncidenceDeg > 0.0, ErrorCode::kConfigInvalid,
                "area sensor max_incidence_deg must be positive");
  INSPECT_CHECK(params.gridCols >= 2 && params.gridRows >= 2,
                ErrorCode::kConfigInvalid,
                "area sensor footprint grid must be at least 2x2");
  return params;
}

MultiLineSensorParams MultiLineSensorParams::FromConfig(
    const nlohmann::json& sensorNode, const nlohmann::json& assumptionNode,
    ConfigResolutionLog* log) {
  MultiLineSensorParams params;
  const auto num = [&](const char* path, double fallback) {
    return detail::NumberWithFallback(sensorNode, assumptionNode, path, fallback,
                                      log, "sensor.multiline");
  };
  const auto integer = [&](const char* path, int fallback) {
    return detail::IntWithFallback(sensorNode, assumptionNode, path, fallback,
                                   log, "sensor.multiline");
  };
  params.lineCount = integer("line_count", 116);
  params.lineSpacingDeg = num("line_spacing_deg", 0.30);
  params.sweepSteps = integer("sweep_steps", 8);
  params.stripeWidthMm = num("stripe_width_mm", 3.0);
  params.dofMinMm = num("dof_min_mm", 300.0);
  params.dofMaxMm = num("dof_max_mm", 900.0);
  params.workingDistanceMm = num("working_distance_mm", 610.0);
  params.maxIncidenceDeg = num("max_incidence_deg", 45.0);
  params.accuracyMm = num("accuracy_mm", 0.02);
  params.frameWidthMm = num("frame_width_mm", 610.0);
  params.frameHeightMm = num("frame_height_mm", 640.0);
  params.phaseSteps = integer("phase_steps", 4);
  params.footprintCols = integer("footprint_grid_cols", 25);
  params.footprintRows = integer("footprint_grid_rows", 25);
  params.frameWidthStation = ParseFrameWidthStation(
      sensorNode, log, "sensor.multiline.frame_width_station");

  INSPECT_CHECK(params.lineCount >= 2, ErrorCode::kConfigInvalid,
                "multi-line sensor line_count must be at least 2");
  INSPECT_CHECK(params.sweepSteps >= 1, ErrorCode::kConfigInvalid,
                "multi-line sensor sweep_steps must be at least 1");
  INSPECT_CHECK(params.lineSpacingDeg > 0.0, ErrorCode::kConfigInvalid,
                "multi-line sensor line_spacing_deg must be positive");
  INSPECT_CHECK(params.stripeWidthMm > 0.0, ErrorCode::kConfigInvalid,
                "multi-line sensor stripe_width_mm must be positive");
  INSPECT_CHECK(params.dofMaxMm > params.dofMinMm, ErrorCode::kConfigInvalid,
                "multi-line sensor dof_max_mm must exceed dof_min_mm");
  return params;
}

// ---------------------------------------------------------------------------
// Area structured light
// ---------------------------------------------------------------------------

AreaStructuredLightSensor::AreaStructuredLightSensor(AreaSensorParams params)
    : params_(params) {}

SensorType AreaStructuredLightSensor::type() const {
  return SensorType::kAreaStructuredLight;
}

Measurability AreaStructuredLightSensor::isMeasurable(
    const Vec3& p_world, const Vec3& n_world, const Pose& sensor_pose,
    const FidelityProfile& fp) const {
  const Isometry3d inverse = sensor_pose.ToIsometry().inverse();
  const Vec3 p_sensor = inverse * p_world;
  const Vec3 n_sensor = inverse.linear() * n_world;
  const double depth = p_sensor.z();

  if (!(depth > 0.0)) return {false, 0.0, "behind_sensor"};
  if (depth < params_.dofMinMm || depth > params_.dofMaxMm) {
    return {false, 0.0, "out_of_dof"};
  }

  const double halfWidth =
      depth * std::tan(0.5 * params_.fovWidthDeg * detail::kDegToRad);
  const double halfHeight =
      depth * std::tan(0.5 * params_.fovHeightDeg * detail::kDegToRad);
  if (std::abs(p_sensor.x()) > halfWidth ||
      std::abs(p_sensor.y()) > halfHeight) {
    return {false, 0.0, "out_of_fov"};
  }

  // P0-a2 (single rejection source A): the projector is offset from the
  // camera, so "camera sees it" does not imply "it was illuminated". The
  // projector optical axis points at the nominal working-distance point;
  // its angular FOV reuses the camera's (documented assumption, recorded via
  // config provenance). low fidelity turns this check off entirely (§7.1).
  // NOTE: projector-side SHADOW (needs Scene) lives in CoverageEvaluator,
  // which owns the scene raycast; this entry is the out-of-FOV half.
  if (fp.level != Level::kLow &&
      params_.projectorBaselineMm > 0.0) {
    const double baseline = params_.projectorBaselineMm;
    const double nominal = params_.workingDistanceMm;
    const double length = std::hypot(baseline, nominal);
    const double cosTheta = nominal / length;
    const double sinTheta = -baseline / length;
    // q = R_y(theta)^T * (p_sensor - projector_origin)
    const Vec3 offset = p_sensor - Vec3(baseline, 0.0, 0.0);
    const double qx = cosTheta * offset.x() - sinTheta * offset.z();
    const double qy = offset.y();
    const double qz = sinTheta * offset.x() + cosTheta * offset.z();
    const bool inside = qz > 0.0 &&
        std::abs(qx / qz) <=
            std::tan(0.5 * params_.fovWidthDeg * detail::kDegToRad) &&
        std::abs(qy / qz) <=
            std::tan(0.5 * params_.fovHeightDeg * detail::kDegToRad);
    if (!inside) return {false, 0.0, "projector_outside_fov"};

    // Grazing projector illumination is the dominant structural-light drop-out
    // on the side away from the projector. Reusing maxIncidenceDeg keeps this
    // a single, documented threshold; the asymmetry comes from the baseline
    // and is what makes the camera/projector sets different (design §7.3 ②).
    const Vec3 toProjector = (Vec3(baseline, 0.0, 0.0) - p_sensor).normalized();
    const double projectorIncidence =
        std::acos(detail::Clamp(std::abs(n_sensor.dot(toProjector)), -1.0, 1.0)) *
        detail::kRadToDeg;
    if (params_.maxIncidenceDeg > 0.0 &&
        projectorIncidence > params_.maxIncidenceDeg) {
      return {false, 0.0, "projector_incidence"};
    }
  }

  const double incidence = IncidenceDegrees(n_sensor);
  if (params_.maxIncidenceDeg > 0.0 && incidence > params_.maxIncidenceDeg) {
    return {false, 0.0, "incidence"};
  }

  // Confidence falls off with incidence angle and with distance from the
  // configured working distance (both normalised by their allowed ranges).
  const double incidenceRatio =
      params_.maxIncidenceDeg > 0.0 ? incidence / params_.maxIncidenceDeg : 0.0;
  const double span = std::max(params_.dofMaxMm - params_.workingDistanceMm,
                               params_.workingDistanceMm - params_.dofMinMm);
  const double depthRatio =
      span > 0.0 ? std::abs(depth - params_.workingDistanceMm) / span : 0.0;
  const double raw = 1.0 - 0.6 * incidenceRatio - 0.4 * depthRatio;
  const double quality = ApplyFidelity(raw, fp, params_.accuracyMm);
  if (!(quality > 0.0)) return {false, 0.0, "quality"};
  return {true, quality, "ok"};
}

bool AreaStructuredLightSensor::projectorShadowed(
    const Vec3& p_world, const Pose& sensor_pose, const Scene& scene,
    const FidelityProfile& fp) const {
  if (fp.level == Level::kLow ||
      !(params_.projectorBaselineMm > 0.0)) {
    return false;  // low explicitly disables projector shadow (design §7.1)
  }
  const Vec3 originSensor(params_.projectorBaselineMm, 0.0, 0.0);
  const Vec3 originWorld = sensor_pose.ToIsometry() * originSensor;
  return SegmentBlocked(originWorld, p_world, scene, fp.occlusionMarginMm);
}

Footprint AreaStructuredLightSensor::sampleFootprint(
    const Pose& sensor_pose, const FidelityProfile& fp) const {
  Footprint result;
  result.phase = 1.0;
  const Isometry3d transform = sensor_pose.ToIsometry();
  const double depth = params_.workingDistanceMm;
  const double halfW = 0.5 * params_.frameWidthMm;
  const double halfH = 0.5 * params_.frameHeightMm;
  const int cols = std::max(2, params_.gridCols);
  const int rows = std::max(2, params_.gridRows);

  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < cols; ++col) {
      const double u = static_cast<double>(col) / static_cast<double>(cols - 1);
      const double v = static_cast<double>(row) / static_cast<double>(rows - 1);
      const Vec3 local(-halfW + 2.0 * halfW * u, -halfH + 2.0 * halfH * v,
                       depth);
      result.points.push_back(transform * local);
      result.normals.push_back(transform.linear() * Vec3(0.0, 0.0, -1.0));
      result.phases.push_back(0.0);
    }
  }

  // Low-fidelity mode keeps the ideal deterministic grid; higher levels add a
  // small, deterministic optical jitter scaled by the configured noise sigma.
  if (fp.noiseSigma > 0.0 && params_.accuracyMm > 0.0) {
    const double jitter =
        std::min(fp.noiseSigma, 2.0 * params_.accuracyMm);
    for (std::size_t i = 0; i < result.points.size(); ++i) {
      const double sign = (static_cast<int>(i % 2U) == 0) ? 1.0 : -1.0;
      result.points[i].x() += sign * jitter;
    }
  }
  return result;
}

// ---------------------------------------------------------------------------
// Multi-line structured light
// ---------------------------------------------------------------------------

MultiLineStructuredLightSensor::MultiLineStructuredLightSensor(
    MultiLineSensorParams params)
    : params_(params) {}

SensorType MultiLineStructuredLightSensor::type() const {
  return SensorType::kMultiLineStructuredLight;
}

Measurability MultiLineStructuredLightSensor::isMeasurable(
    const Vec3& p_world, const Vec3& n_world, const Pose& sensor_pose,
    const FidelityProfile& fp) const {
  const Isometry3d inverse = sensor_pose.ToIsometry().inverse();
  const Vec3 p_sensor = inverse * p_world;
  const Vec3 n_sensor = inverse.linear() * n_world;
  const double depth = p_sensor.z();

  if (!(depth > 0.0)) return {false, 0.0, "behind_sensor"};
  if (depth < params_.dofMinMm || depth > params_.dofMaxMm) {
    return {false, 0.0, "out_of_dof"};
  }

  // P0-a1 ①: the lateral `|x| > halfWidth` test was a dead branch. The fan
  // clamp below is strictly tighter (half fan angle <= 17.5125 deg => |x| <=
  // 0.3154*d < 0.5*d), so that comparison could never fire; its only effect
  // was to make frame_width_mm look like a live criterion. Removed together
  // with the now-unused halfWidth. The `|y|` branch is LIVE; its 1.61x
  // over-width (E13) is corrected in P0-a2' below, in its own commit as the
  // single rejection source B.
  // P0-a2′ (single rejection source B, E13): V9-c1 declares frame_width_station
  // = max for this device, and the SAME declaration governs frame_height_mm.
  // A `max` swath belongs at the far station, not at workingDistanceMm, so the
  // old nominal scaling widened the gate by ~1.61x (640@982.3 treated as
  // 640@610). Derive the far station from the live fan geometry instead of
  // hard-coding 982.3. Nominal-declared devices keep the previous formula.
  double halfHeight = 0.0;
  if (params_.frameWidthStation == FrameWidthStation::kMax) {
    const double fanHalfDeg =
        0.5 * static_cast<double>(params_.lineCount - 1) *
        params_.lineSpacingDeg;
    const double tangent = std::tan(fanHalfDeg * detail::kDegToRad);
    if (!(tangent > 0.0)) return {false, 0.0, "out_of_fov"};
    const double farStationMm = 0.5 * params_.frameWidthMm / tangent;
    halfHeight = 0.5 * params_.frameHeightMm * depth / farStationMm;
  } else {
    halfHeight = 0.5 * params_.frameHeightMm *
                 (depth / params_.workingDistanceMm);
  }
  if (std::abs(p_sensor.y()) > halfHeight) {
    return {false, 0.0, "out_of_fov"};
  }

  // Laser planes fan out around the sensor's vertical axis. A sweep phase
  // shifts the whole fan by a fraction of one line spacing; the union over
  // sweepSteps covers the gaps between adjacent stripe bands.
  const double phaseShift =
      params_.sweepSteps > 0
          ? static_cast<double>(phase_ % params_.sweepSteps) *
                params_.lineSpacingDeg / static_cast<double>(params_.sweepSteps)
          : 0.0;
  const double azimuth = std::atan2(p_sensor.x(), depth) * detail::kRadToDeg;
  const double halfStripeDeg =
      std::atan(0.5 * params_.stripeWidthMm / depth) * detail::kRadToDeg;
  const double spacing = params_.lineSpacingDeg;
  const double centred = azimuth - phaseShift + 0.5 * (params_.lineCount - 1) * spacing;
  const double lineIndex = centred / spacing;
  const double nearest = std::round(lineIndex);
  // P0-a1 ①: this clamp is the real fan boundary. A point outside the fan
  // cannot be rescued by moving half a line spacing, so the reason must be
  // out_of_fov -- not between_lines (which would route diagnosis into the
  // "nudge slightly" branch). The acceptance set is UNCHANGED: only reason
  // strings change, never `measurable`/`quality`.
  if (nearest < 0.0 || nearest > static_cast<double>(params_.lineCount - 1)) {
    return {false, 0.0, "out_of_fov"};
  }
  const double offsetDeg = std::abs(lineIndex - nearest) * spacing;
  if (offsetDeg > halfStripeDeg) return {false, 0.0, "between_lines"};

  const double incidence = IncidenceDegrees(n_sensor);
  if (params_.maxIncidenceDeg > 0.0 && incidence > params_.maxIncidenceDeg) {
    return {false, 0.0, "incidence"};
  }

  const double stripeRatio =
      halfStripeDeg > 0.0 ? detail::Clamp(offsetDeg / halfStripeDeg, 0.0, 1.0)
                          : 0.0;
  const double incidenceRatio =
      params_.maxIncidenceDeg > 0.0 ? incidence / params_.maxIncidenceDeg : 0.0;
  const double raw = 1.0 - 0.35 * stripeRatio - 0.65 * incidenceRatio;
  const double quality = ApplyFidelity(raw, fp, params_.accuracyMm);
  if (!(quality > 0.0)) return {false, 0.0, "quality"};
  return {true, quality, "ok"};
}

Footprint MultiLineStructuredLightSensor::sampleFootprint(
    const Pose& sensor_pose, const FidelityProfile& fp) const {
  Footprint result;
  const Isometry3d transform = sensor_pose.ToIsometry();
  const int cols = std::max(2, params_.footprintCols);
  const int rows = std::max(2, params_.footprintRows);
  const double depth = params_.workingDistanceMm;
  result.phase = static_cast<double>(std::max(1, params_.sweepSteps));

  for (int phase = 0; phase < std::max(1, params_.sweepSteps); ++phase) {
    const double shift =
        params_.sweepSteps > 0
            ? phase * params_.lineSpacingDeg / params_.sweepSteps
            : 0.0;
    for (int row = 0; row < rows; ++row) {
      for (int col = 0; col < cols; ++col) {
        const double u = static_cast<double>(col) / static_cast<double>(cols - 1);
        const double v = static_cast<double>(row) / static_cast<double>(rows - 1);
        const double azimuthDeg =
            (u - 0.5) * (params_.lineCount - 1) * params_.lineSpacingDeg + shift;
        const Vec3 local(depth * std::tan(azimuthDeg * detail::kDegToRad),
                         (v - 0.5) * params_.frameHeightMm, depth);
        result.points.push_back(transform * local);
        result.normals.push_back(transform.linear() * Vec3(0.0, 0.0, -1.0));
        result.phases.push_back(static_cast<double>(phase));
      }
    }
  }

  if (fp.noiseSigma > 0.0) {
    const double jitter = std::min(fp.noiseSigma, 10.0 * params_.accuracyMm);
    for (std::size_t i = 0; i < result.points.size(); ++i) {
      const double sign = (static_cast<int>(i % 2U) == 0) ? 1.0 : -1.0;
      result.points[i].y() += sign * jitter;
    }
  }
  return result;
}

// ---------------------------------------------------------------------------
// Factory helpers
// ---------------------------------------------------------------------------

std::unique_ptr<AreaStructuredLightSensor> MakeAreaSensorFromConfig(
    const std::string& sensorsJsonText) {
  const nlohmann::json root = ConfigLoader::ParseJson(sensorsJsonText, "sensors.json");
  ConfigResolutionLog log;
  AreaSensorParams params = AreaSensorParams::FromConfig(
      detail::SensorConfigBlock(root, "area_structured_light"),
      detail::SensorAssumptionBlock(root, "area_structured_light"), &log);
  log.EmitTo(std::cerr);
  return std::unique_ptr<AreaStructuredLightSensor>(
      new AreaStructuredLightSensor(params));
}

std::unique_ptr<MultiLineStructuredLightSensor> MakeMultiLineSensorFromConfig(
    const std::string& sensorsJsonText) {
  const nlohmann::json root = ConfigLoader::ParseJson(sensorsJsonText, "sensors.json");
  ConfigResolutionLog log;
  MultiLineSensorParams params = MultiLineSensorParams::FromConfig(
      detail::SensorConfigBlock(root, "multi_line_structured_light"),
      detail::SensorAssumptionBlock(root, "multi_line_structured_light"), &log);
  log.EmitTo(std::cerr);
  return std::unique_ptr<MultiLineStructuredLightSensor>(
      new MultiLineStructuredLightSensor(params));
}

}  // namespace inspect_studio
