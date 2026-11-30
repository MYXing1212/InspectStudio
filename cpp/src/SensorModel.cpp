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
#include "inspect/Imaging.h"            // P0-b radiometric kernels
#include "inspect/Scene.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>

namespace inspect_studio {
namespace {

/// Stable pose digest for V6d noise tags. Hash the IEEE-754 bit pattern of the
/// 4x4 pose matrix in row-major order so the tag does not depend on locale or
/// floating text formatting.
std::uint64_t PoseDigest(const Pose& pose) {
  constexpr std::uint64_t kFnvBasis = 1469598103934665603ULL;
  constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
  std::uint64_t hash = kFnvBasis;
  const Eigen::Matrix4d matrix = pose.ToIsometry().matrix();
  for (int row = 0; row < 4; ++row) {
    for (int col = 0; col < 4; ++col) {
      std::uint64_t bits = 0;
      const double value = matrix(row, col);
      std::memcpy(&bits, &value, sizeof(bits));
      for (int byte = 0; byte < 8; ++byte) {
        hash ^= (bits >> (8 * byte)) & 0xffULL;
        hash *= kFnvPrime;
      }
    }
  }
  return hash;
}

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

// ---------------------------------------------------------------------------
// P0-b: prediction adapters. In geometric-proxy mode predictMeasurement must
// reproduce isMeasurable BIT-FOR-BIT (design §1.1 invariant), which is what
// makes the evaluator switch in this commit behaviour-preserving.
// ---------------------------------------------------------------------------
MeasurementPrediction ProxyPrediction(const Measurability& verdict,
                                       const Vec3& p_sensor,
                                       const Vec3& n_sensor) {
  MeasurementPrediction prediction;
  prediction.availability =
      MeasurementPrediction::Availability::kGeometricApproximation;
  prediction.measurable = verdict.measurable;
  prediction.quality = verdict.quality;
  prediction.reason = verdict.reason;
  prediction.depthMm = p_sensor.z();
  prediction.incidenceRad =
      std::acos(detail::Clamp(std::abs(n_sensor.z()), -1.0, 1.0));
  prediction.rayNorm = p_sensor.norm();
  return prediction;
}

MeasurementPrediction FailClosedPrediction(const char* reason,
                                            const Vec3& p_sensor,
                                            const Vec3& n_sensor) {
  MeasurementPrediction prediction;
  prediction.availability = MeasurementPrediction::Availability::kNotProvided;
  prediction.measurable = false;
  prediction.reason = reason;
  prediction.depthMm = p_sensor.z();
  prediction.incidenceRad =
      std::acos(detail::Clamp(std::abs(n_sensor.z()), -1.0, 1.0));
  prediction.rayNorm = p_sensor.norm();
  return prediction;
}

Isometry3d EffectiveProjector(const ImagingParams& ip, double baselineMm,
                              double nominalMm) {
  Isometry3d transform = ip.projector.tSensorProjector;
  double baseline = transform.translation().norm();
  if (!(baseline > 0.0)) baseline = baselineMm;
  if (transform.translation().norm() <= 0.0 && baseline > 0.0) {
    const double length = std::hypot(baseline, nominalMm);
    const double theta = -std::atan2(baseline, nominalMm);
    transform = Isometry3d(Eigen::AngleAxisd(theta, Vec3::UnitY()));
    transform.translation() = Vec3(baseline, 0.0, 0.0);
  }
  return transform;
}

MeasurementPrediction RadiometricPrediction(
    const ImagingParams& ip, const Isometry3d& sensorInverse,
    const Isometry3d& projectorInSensor, const Vec3& p_world,
    const Vec3& n_world, const FidelityProfile& fp,
    double baselineMm) {
  const Vec3 p = sensorInverse * p_world;
  const Vec3 n = sensorInverse.linear() * n_world;
  const double depth = p.z();
  if (!(depth > 0.0)) return FailClosedPrediction("behind_sensor", p, n);

  const double fx = ip.camera.intrinsics.fxPx;
  const double fpProj = ip.projector.intrinsics.fxPx;
  if (!(fx > 0.0) || !(fpProj > 0.0) || !(ip.qualityReferenceMm > 0.0) ||
      !(ip.modulationReferenceGrey > 0.0) || ip.pattern.periodsPx.empty() ||
      !(ip.pattern.steps >= 2)) {
    return FailClosedPrediction("config_incomplete", p, n);
  }

  const Vec3 toProjector = projectorInSensor.translation() - p;
  const double rangeProjector = toProjector.norm();
  const double rangeCamera = p.norm();
  const double cosCamera = detail::Clamp(std::abs(n.z()), -1.0, 1.0);
  const double cosProjector =
      rangeProjector > 1e-9
          ? detail::Clamp(std::abs(n.dot(toProjector) / rangeProjector),
                          -1.0, 1.0)
          : 0.0;

  MeasurementPrediction prediction =
      FailClosedPrediction("imaging_not_evaluated", p, n);
  prediction.availability =
      MeasurementPrediction::Availability::kRadiometric;
  prediction.incidenceRad = std::acos(cosCamera);
  prediction.projectorIncidenceRad = std::acos(cosProjector);
  prediction.rayNorm = rangeCamera;

  const MaterialOptics& material = ip.defaultMaterial;
  const double B = imaging::ModulationGrey(
      ip, material, cosCamera, cosProjector, rangeCamera, rangeProjector);
  // §2.6: ambient is additive and attenuated by the camera-side Lambert and
  // inverse-square factors; black level scales with exposure, B already does.
  const double cameraFalloff =
      ip.referenceDistanceMm > 0.0
          ? std::pow(ip.referenceDistanceMm / rangeCamera, 2.0)
          : 0.0;
  const double ambient = std::max(0.0, ip.ambientOffsetGrey) *
                         std::max(0.0, material.albedo) * cosCamera *
                         cameraFalloff;
  const double exposure =
      ip.camera.exposureGain > 0.0 ? ip.camera.exposureGain : 1.0;
  const double blackLevel =
      std::max(0.0, ip.projector.blackLevelGrey) * exposure;
  const double A = B + ambient + blackLevel;
  prediction.modulationGrey = B;
  prediction.backgroundGrey = A;

  if (B < ip.modulationMinGrey) {
    prediction.reason = "low_modulation";
    return prediction;
  }
  if (A > 0.0 && B / A < ip.contrastMinRatio) {
    prediction.reason = "low_contrast";
    return prediction;
  }
  if (A + B >= ip.saturationGrey) {
    prediction.reason = "saturated";
    return prediction;
  }

  // S5/S6: a Phong lobe that sweeps over the camera direction kills the whole
  // point. High fidelity only (design §7.1): mid keeps the Lambert/albedo
  // path, and specularFraction == 0 or an unmeasured lobe width is "not
  // modelled", never an excuse to invent a glare.
  if (fp.level == Level::kHigh &&
      material.brdf == MaterialOptics::Brdf::kPhong &&
      material.specularFraction > 0.0 && material.roughnessRad > 0.0 &&
      rangeCamera > 1e-9 && rangeProjector > 1e-9) {
    const Vec3 toCamera = -p / rangeCamera;
    const Vec3 toProjectorUnit = toProjector / rangeProjector;
    const Vec3 halfVector = toCamera + toProjectorUnit;
    if (halfVector.norm() > 1e-9 && n.norm() > 1e-9) {
      const double cosine = detail::Clamp(
          std::abs(n.normalized().dot(halfVector.normalized())), -1.0, 1.0);
      if (std::acos(cosine) <= material.roughnessRad) {
        prediction.reason = "specular_glare";
        return prediction;
      }
    }
  }

  const double sigmaI = imaging::IntensitySigmaGrey(ip.camera, A);
  const double sigmaPhi = imaging::PhaseNoiseRad(ip.pattern.steps, sigmaI, B);
  prediction.phaseNoiseRad = sigmaPhi;

  // P1: U4/U5. The heterodyne chain is judged only when three increasing
  // periods exist. With a Gray channel the coarse order comes from the code,
  // so the residual is bounded by the finest-phase noise instead of by the
  // heterodyne gain; its bit reliability is checked with Gupta–Nayar (2.12).
  const imaging::HeterodyneAnalysis heterodyne =
      imaging::AnalyzeHeterodyne(ip.pattern, sigmaPhi);
  prediction.unwrapMarginPeriods = heterodyne.marginPeriods;
  prediction.unwrapNoiseGain = heterodyne.noiseGain;
  prediction.phaseOrderFraction = heterodyne.valid
      ? std::fmod(std::max(0.0, sigmaPhi * heterodyne.noiseGain), 1.0)
      : 0.0;
  if (heterodyne.valid && heterodyne.marginPeriods <= 0.0) {
    prediction.reason = "unwrap_order_ambiguity";
    return prediction;
  }

  const bool hasCodeword =
      ip.pattern.kind == PatternPlan::Kind::kPhaseShiftWithCodeword;
  double residual =
      imaging::UnwrapResidualRad(sigmaPhi, heterodyne.noiseGain, hasCodeword);
  if (hasCodeword &&
      ip.pattern.codewordBits > 1) {
    const double widthPx = ip.projector.intrinsics.widthPx > 0
        ? static_cast<double>(ip.projector.intrinsics.widthPx)
        : static_cast<double>(ip.camera.intrinsics.widthPx);
    const double bitPeriod =
        widthPx / std::pow(2.0, ip.pattern.codewordBits - 1);
    const double sigmaC = imaging::BlurSigmaPx(
        ip.camera.apertureNa, ip.camera.focusDistanceMm, rangeCamera,
        ip.camera.intrinsics.fxPx, ip.blurCoefficient);
    const double sigmaP = imaging::BlurSigmaPx(
        ip.projector.apertureNa, ip.projector.focusDistanceMm, rangeProjector,
        ip.projector.intrinsics.fxPx, ip.blurCoefficient);
    const double alpha =
        bitPeriod > 0.0 && (sigmaC > 0.0 || sigmaP > 0.0)
            ? std::exp(-2.0 * detail::kPi * detail::kPi *
                       (sigmaC * sigmaC + sigmaP * sigmaP) /
                       (bitPeriod * bitPeriod))
            : 1.0;
    const double k = std::max(0.0, ip.interreflectionK);
    const double beta = k / (1.0 + k);
    const double rho = imaging::CodewordMarginRatio(alpha, beta, k);
    prediction.worstBitMarginRatio = rho;
    // rho == 1 is the ideal case (alpha = 1, no interreflection): the bit is
    // exactly determined, so it is accepted rather than treated as borderline.
    if (rho + 1e-12 < 1.0) {
      prediction.reason = "interreflection_limited";
      return prediction;
    }
  }
  prediction.unwrapResidualRad = residual;
  if (residual > 0.5 * detail::kPi) {
    prediction.reason = "unwrap_residual";
    return prediction;
  }

  const double period = ip.pattern.periodsPx.front();
  const double sigmaKappa =
      period > 0 ? static_cast<double>(period) * sigmaPhi /
                       (2.0 * detail::kPi * fpProj)
                 : 0.0;
  const double effectiveBaseline =
      projectorInSensor.translation().norm() > 0.0
          ? projectorInSensor.translation().norm()
          : baselineMm;
  const double dZDkappa =
      imaging::AreaDepthSensitivity(depth, effectiveBaseline);
  if (!(effectiveBaseline > 0.0)) {
    prediction.reason = "triangulation_degenerate";
    return prediction;
  }

  // §3.3: every random term is a rank-1 variance along the viewing ray;
  // intrinsic calibration also has a lateral component. No hidden constant:
  // all sigmas come from ImagingParams or FidelityProfile.
  imaging::DepthVarianceTerms depthTerms;
  const double phaseVariance =
      std::pow(dZDkappa * sigmaKappa, 2.0);
  depthTerms.emplace_back("phase_noise", phaseVariance);
  double baselineSigma = ip.calibBaselineSigmaMm;
  if (fp.calibrationErrorEnabled) baselineSigma += fp.calibrationError;
  if (baselineSigma > 0.0) {
    const double variance =
        std::pow(depth * baselineSigma / effectiveBaseline, 2.0);
    depthTerms.emplace_back("calib_baseline", variance);
  }
  if (ip.calibRotationSigmaRad > 0.0) {
    const double variance = std::pow(
        depth * depth * ip.calibRotationSigmaRad / effectiveBaseline, 2.0);
    depthTerms.emplace_back("calib_rotation", variance);
  }
  const double focalSigma =
      ip.calibFocalSigmaPx > 0.0 ? ip.calibFocalSigmaPx : 0.0;
  const double intrinsicDepthVariance = std::pow(
      depth * depth * focalSigma / (effectiveBaseline * fx), 2.0);
  const double lateralVariance = std::pow(depth * focalSigma / fx, 2.0);
  depthTerms.emplace_back("calib_intrinsic", intrinsicDepthVariance);
  prediction.covarianceMm2 = imaging::AssembleCovariance(
      depthTerms, p, fp.noiseSigma, lateralVariance, Vec3::UnitX(),
      &prediction.varianceTerms);

  // S8: a single secondary path with measured phase; ΔΦ is the first-order
  // interreflection bias. No phase means "no bias measured", not zero-phase
  // with a made-up amplitude.
  double biasDepth = 0.0;
  if (ip.interreflectionPhaseRad != 0.0 && ip.interreflectionK > 0.0) {
    const double k = ip.interreflectionK;
    const double delta = ip.interreflectionPhaseRad;
    const double deltaPhi = std::atan2(
        k * std::sin(delta), 1.0 + k * std::cos(delta));
    biasDepth = dZDkappa * period / (2.0 * detail::kPi) * deltaPhi;
  }
  Vec3 biasVector = Vec3::Zero();
  if (p.norm() > 1e-9) biasVector = p.normalized() * biasDepth;
  prediction.biasMm = biasVector;
  const double biasNormal = static_cast<double>(n.dot(prediction.biasMm));
  prediction.biasNormalMm = biasNormal;
  prediction.biasTerms["interreflection"] = biasNormal;
  const double normalVariance =
      static_cast<double>(n.transpose() * prediction.covarianceMm2 * n);
  prediction.sigmaNormalMm = std::sqrt(std::max(0.0, normalVariance));
  prediction.lateralLimitMm = depth / fx;
  prediction.quality = detail::Clamp(
      ip.qualityReferenceMm /
          (std::abs(biasNormal) + 3.0 * prediction.sigmaNormalMm),
      0.0, 1.0);
  if (!(prediction.quality > 0.0)) {
    prediction.reason = "low_quality";
    return prediction;
  }
  prediction.measurable = true;
  prediction.reason = "ok";
  return prediction;
}

/// P0-b V7 helper: nearest ray/triangle hit in a mesh (Möller-Trumbore).
bool RayHitDistance(const Vec3& origin, const Vec3& direction, double maxT,
                    const Mesh& mesh, double* hitT) {
  bool found = false;
  double best = maxT;
  const std::size_t vertexCount = mesh.vertices.size();
  for (const std::array<int, 3>& triangle : mesh.triangles) {
    if (!detail::TriangleInRange(triangle, vertexCount)) continue;
    const Vec3& a = mesh.vertices[triangle[0]];
    const Vec3& b = mesh.vertices[triangle[1]];
    const Vec3& c = mesh.vertices[triangle[2]];
    const Vec3 edge1 = b - a;
    const Vec3 edge2 = c - a;
    const Vec3 pvec = direction.cross(edge2);
    const double determinant = edge1.dot(pvec);
    if (std::abs(determinant) < 1e-12) continue;
    const double inverse = 1.0 / determinant;
    const Vec3 tvec = origin - a;
    const double u = tvec.dot(pvec) * inverse;
    if (u < -1e-9 || u > 1.0 + 1e-9) continue;
    const Vec3 qvec = tvec.cross(edge1);
    const double v = direction.dot(qvec) * inverse;
    if (v < -1e-9 || u + v > 1.0 + 1e-9) continue;
    const double t = edge2.dot(qvec) * inverse;
    if (t > 1e-6 && t < best) {
      best = t;
      found = true;
    }
  }
  if (found) *hitT = best;
  return found;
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

/// True only when a finite value exists in the FORMAL sensor block. V9 may
/// judge with this value; a simulation_assumption may compute but never judge.
inline bool HasFormalNumber(const nlohmann::json& sensorNode,
                            const char* path) {
  return detail::IsFiniteNumber(detail::FindJsonPath(sensorNode, path));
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
  params.dofFromConfig = HasFormalNumber(sensorNode, "dof_min_mm") &&
                         HasFormalNumber(sensorNode, "dof_max_mm");
  params.swathFromConfig =
      HasFormalNumber(sensorNode, "frame_width_mm") &&
      HasFormalNumber(sensorNode, "fov_width_deg") &&
      HasFormalNumber(sensorNode, "working_distance_mm");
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
  // Same failure mode as the multi-line sensor: a zero frame makes the derived
  // half-width zero and the |x|/|y| FOV gates reject everything, while a NaN
  // makes them accept everything. Neither is a usable configuration.
  INSPECT_CHECK(std::isfinite(params.frameWidthMm) && params.frameWidthMm > 0.0,
                ErrorCode::kConfigInvalid,
                "area sensor frame_width_mm must be finite and positive");
  INSPECT_CHECK(std::isfinite(params.frameHeightMm) && params.frameHeightMm > 0.0,
                ErrorCode::kConfigInvalid,
                "area sensor frame_height_mm must be finite and positive");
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
  params.dofFromConfig = HasFormalNumber(sensorNode, "dof_min_mm") &&
                         HasFormalNumber(sensorNode, "dof_max_mm");
  params.lineGaugeFromConfig =
      HasFormalNumber(sensorNode, "line_spacing_deg") &&
      HasFormalNumber(sensorNode, "stripe_width_mm");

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
  // A zero/negative frame size made `farStationMm` zero and the derived
  // half-height infinite (or 0/0 NaN); `abs(p.y) > NaN` is always false, so the
  // |y| gate silently accepted every out-of-FOV point instead of rejecting the
  // bad configuration.
  INSPECT_CHECK(std::isfinite(params.frameWidthMm) && params.frameWidthMm > 0.0,
                ErrorCode::kConfigInvalid,
                "multi-line sensor frame_width_mm must be finite and positive");
  INSPECT_CHECK(std::isfinite(params.frameHeightMm) && params.frameHeightMm > 0.0,
                ErrorCode::kConfigInvalid,
                "multi-line sensor frame_height_mm must be finite and positive");
  INSPECT_CHECK(std::isfinite(params.workingDistanceMm) &&
                    params.workingDistanceMm > 0.0,
                ErrorCode::kConfigInvalid,
                "multi-line sensor working_distance_mm must be finite and positive");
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
// P0-b: derived overrides. Geometric proxy delegates to the frozen predicate
// (byte-equivalent); radiometric uses the physical chain above.
// ---------------------------------------------------------------------------
MeasurementPrediction AreaStructuredLightSensor::predictMeasurement(
    const Vec3& p_world, const Vec3& n_world, const Pose& sensor_pose,
    const FidelityProfile& fp) const {
  const Isometry3d inverse = sensor_pose.ToIsometry().inverse();
  const Vec3 p = inverse * p_world;
  const Vec3 n = inverse.linear() * n_world;
  if (imaging().mode != ImagingParams::Mode::kRadiometric) {
    return ProxyPrediction(isMeasurable(p_world, n_world, sensor_pose, fp),
                           p, n);
  }
  return RadiometricPrediction(
      imaging(), inverse,
      EffectiveProjector(imaging(), params_.projectorBaselineMm,
                         params_.workingDistanceMm),
      p_world, n_world, fp, params_.projectorBaselineMm);
}

MeasurementPrediction MultiLineStructuredLightSensor::predictMeasurement(
    const Vec3& p_world, const Vec3& n_world, const Pose& sensor_pose,
    const FidelityProfile& fp) const {
  const Isometry3d inverse = sensor_pose.ToIsometry().inverse();
  const Vec3 p = inverse * p_world;
  const Vec3 n = inverse.linear() * n_world;
  if (imaging().mode != ImagingParams::Mode::kRadiometric) {
    return ProxyPrediction(isMeasurable(p_world, n_world, sensor_pose, fp),
                           p, n);
  }
  // Multi-line has no second projector: its angular fan supplies the baseline
  // for a first-order triangulation sensitivity.
  const double angularBaseline =
      std::max(1e-6, params_.lineSpacingDeg * detail::kDegToRad * p.z());
  return RadiometricPrediction(
      imaging(), inverse,
      EffectiveProjector(imaging(), angularBaseline,
                         params_.workingDistanceMm),
      p_world, n_world, fp, angularBaseline);
}

CaptureResult CaptureFromRays(const SensorModel& sensor, const Pose& pose,
                              const Scene& scene, const FidelityProfile& fp,
                              const std::vector<Vec3>& raysSensor) {
  CaptureResult result;
  result.availability = sensor.imaging().mode == ImagingParams::Mode::kRadiometric
                            ? CaptureFidelity::kRadiometric
                            : CaptureFidelity::kGeometricApproximation;
  result.modelStatus = "evaluated";
  result.modelDiagnostic =
      result.availability == CaptureFidelity::kRadiometric
          ? "radiometric_first_order"
          : "geometric_proxy";
  result.summary = nlohmann::json::object();
  nlohmann::json failureCounts = nlohmann::json::object();
  std::vector<double> sigmas;
  const Isometry3d transform = pose.ToIsometry();
  const Vec3 origin = transform.translation();
  const Mat3 rotation = transform.linear();
  double varianceSum = 0.0;
  double dominantMax = 0.0;
  std::string dominantTerm = "none";
  const std::uint64_t poseDigest = PoseDigest(pose);
  const bool emitSamples = fp.level != Level::kLow;
  const std::string sensorTag = SensorTypeToString(sensor.type());
  std::size_t rayIndex = 0;

  for (const Vec3& localRay : raysSensor) {
    const std::size_t thisRay = rayIndex++;
    if (!(localRay.norm() > 1e-9)) {
      ++result.invalidCount;
      failureCounts["behind_sensor"] =
          failureCounts.value("behind_sensor", 0) + 1;
      continue;
    }
    const Vec3 direction = (rotation * localRay).normalized();
    double hit = 2000.0;
    bool found = RayHitDistance(origin, direction, hit, scene.workpiece, &hit);
    for (const Mesh& obstacle : scene.obstacles) {
      if (RayHitDistance(origin, direction, hit, obstacle, &hit)) found = true;
    }
    if (!found) {
      ++result.invalidCount;
      failureCounts["no_surface_hit"] =
          failureCounts.value("no_surface_hit", 0) + 1;
      continue;
    }
    const Vec3 pWorld = origin + direction * hit;
    const Vec3 nWorld = -(rotation * localRay).normalized();
    const MeasurementPrediction prediction =
        sensor.predictMeasurement(pWorld, nWorld, pose, fp);
    result.failureReason.push_back(prediction.reason);
    result.failureCode.push_back(0);
    if (!prediction.measurable) {
      ++result.invalidCount;
      failureCounts[prediction.reason] =
          failureCounts.value(prediction.reason, 0) + 1;
      continue;
    }
    ++result.validCount;
    result.measuredPoints.push_back(pWorld);
    const Mat3 worldCovariance = rotation * prediction.covarianceMm2 *
                                 rotation.transpose();
    const Vec3 worldBias = rotation * prediction.biasMm;
    result.covarianceMm2.push_back(worldCovariance);
    result.biasMm.push_back(worldBias);
    if (emitSamples) {
      const std::string tag = sensorTag + ":" + std::to_string(poseDigest) +
                              ":ray:" + std::to_string(thisRay) +
                              ":position";
      result.sampledPoints.push_back(
          pWorld + worldBias +
          imaging::SampleGaussianOffset(worldCovariance, tag, kDefaultSeed));
    }
    result.phaseAbsoluteRad.push_back(prediction.phaseNoiseRad);
    sigmas.push_back(prediction.sigmaNormalMm);
    varianceSum += prediction.sigmaNormalMm * prediction.sigmaNormalMm;
    for (auto item = prediction.varianceTerms.begin();
         item != prediction.varianceTerms.end(); ++item) {
      const double value = item.value().get<double>();
      if (value > dominantMax) {
        dominantMax = value;
        dominantTerm = item.key();
      }
    }
  }

  result.summary["failure_counts"] = failureCounts;
  result.summary["valid_fraction"] =
      raysSensor.empty()
          ? 0.0
          : static_cast<double>(result.validCount) /
                static_cast<double>(raysSensor.size());
  result.summary["dominant_variance_term"] = dominantTerm;
  result.summary["variance_total_mm2"] = varianceSum;
  result.summary["noise_sampler"] =
      emitSamples ? "id_derived_box_muller_cholesky" : "disabled_low";
  result.summary["noise_seed"] = kDefaultSeed;
  result.summary["sampled_point_count"] = result.sampledPoints.size();
  std::sort(sigmas.begin(), sigmas.end());
  auto percentile = [&sigmas](double fraction) {
    if (sigmas.empty()) return 0.0;
    const std::size_t index = std::min<std::size_t>(
        sigmas.size() - 1,
        static_cast<std::size_t>(fraction * (sigmas.size() - 1)));
    return sigmas[index];
  };
  result.summary["sigma_normal_mm"] = {{"p50", percentile(0.5)},
                                       {"p95", percentile(0.95)},
                                       {"max", percentile(1.0)}};
  return result;
}

CaptureResult AreaStructuredLightSensor::simulateCapture(
    const Pose& sensor_pose, const Scene& scene,
    const FidelityProfile& fp) const {
  std::vector<Vec3> rays;
  const int cols = std::max(2, params_.gridCols);
  const int rows = std::max(2, params_.gridRows);
  const bool useIntrinsics =
      imaging().mode == ImagingParams::Mode::kRadiometric &&
      imaging().camera.intrinsics.fxPx > 0.0;
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < cols; ++col) {
      const double u = static_cast<double>(col) / (cols - 1);
      const double v = static_cast<double>(row) / (rows - 1);
      if (useIntrinsics) {
        const PinholeBlock& cam = imaging().camera.intrinsics;
        const double fy = cam.fyPx > 0.0 ? cam.fyPx : cam.fxPx;
        rays.push_back(Vec3(u * cam.widthPx - cam.cxPx,
                            v * cam.heightPx - cam.cyPx, fy));
      } else {
        rays.push_back(Vec3((u - 0.5) * params_.frameWidthMm,
                            (v - 0.5) * params_.frameHeightMm,
                            params_.workingDistanceMm));
      }
    }
  }
  return CaptureFromRays(*this, sensor_pose, scene, fp, rays);
}

CaptureResult MultiLineStructuredLightSensor::simulateCapture(
    const Pose& sensor_pose, const Scene& scene,
    const FidelityProfile& fp) const {
  std::vector<Vec3> rays;
  const int rows = std::max(2, params_.footprintRows);
  for (int line = 0; line < params_.lineCount; ++line) {
    const double azimuth =
        (static_cast<double>(line) -
         0.5 * static_cast<double>(params_.lineCount - 1)) *
        params_.lineSpacingDeg * detail::kDegToRad;
    for (int row = 0; row < rows; ++row) {
      const double v = static_cast<double>(row) / (rows - 1);
      const double lateral = (v - 0.5) * params_.frameHeightMm;
      rays.push_back(Vec3(params_.workingDistanceMm * std::tan(azimuth),
                          lateral, params_.workingDistanceMm));
    }
  }
  return CaptureFromRays(*this, sensor_pose, scene, fp, rays);
}

// ---------------------------------------------------------------------------
// Factory helpers
// ---------------------------------------------------------------------------

std::unique_ptr<AreaStructuredLightSensor> MakeAreaSensorFromConfig(
    const std::string& sensorsJsonText) {
  const nlohmann::json root = ConfigLoader::ParseJson(sensorsJsonText, "sensors.json");
  ConfigResolutionLog log;
  const nlohmann::json sensorBlock =
      detail::SensorConfigBlock(root, "area_structured_light");
  const nlohmann::json assumptionBlock =
      detail::SensorAssumptionBlock(root, "area_structured_light");
  AreaSensorParams params =
      AreaSensorParams::FromConfig(sensorBlock, assumptionBlock, &log);
  const ImagingParams imaging = imaging::ResolveImagingParams(
      sensorBlock, assumptionBlock, "sensor.area", &log);
  log.EmitTo(std::cerr);
  std::unique_ptr<AreaStructuredLightSensor> sensor(
      new AreaStructuredLightSensor(params));
  sensor->setImaging(imaging);
  return sensor;
}

std::unique_ptr<MultiLineStructuredLightSensor> MakeMultiLineSensorFromConfig(
    const std::string& sensorsJsonText) {
  const nlohmann::json root = ConfigLoader::ParseJson(sensorsJsonText, "sensors.json");
  ConfigResolutionLog log;
  const nlohmann::json sensorBlock =
      detail::SensorConfigBlock(root, "multi_line_structured_light");
  const nlohmann::json assumptionBlock =
      detail::SensorAssumptionBlock(root, "multi_line_structured_light");
  MultiLineSensorParams params =
      MultiLineSensorParams::FromConfig(sensorBlock, assumptionBlock, &log);
  const ImagingParams imaging = imaging::ResolveImagingParams(
      sensorBlock, assumptionBlock, "sensor.multiline", &log);
  log.EmitTo(std::cerr);
  std::unique_ptr<MultiLineStructuredLightSensor> sensor(
      new MultiLineStructuredLightSensor(params));
  sensor->setImaging(imaging);
  return sensor;
}

}  // namespace inspect_studio
