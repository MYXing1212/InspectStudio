// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inspect/Imaging.h"

#include "inspect/SensorModel.h"
#include "inspect/Scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>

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

MeasurementFailure MeasurementFailureFromReason(
    const std::string& reason) noexcept {
  if (reason == "ok" || reason.empty()) return MeasurementFailure::kNone;
  if (reason == "behind_sensor") return MeasurementFailure::kBehindSensor;
  if (reason == "out_of_dof") return MeasurementFailure::kOutOfDof;
  if (reason == "out_of_fov") return MeasurementFailure::kOutOfFov;
  if (reason == "incidence") return MeasurementFailure::kIncidence;
  if (reason == "low_quality") return MeasurementFailure::kLowQuality;
  if (reason == "between_lines") return MeasurementFailure::kBetweenLines;
  if (reason == "projector_outside_fov")
    return MeasurementFailure::kProjectorOutsideFov;
  if (reason == "projector_shadow") return MeasurementFailure::kProjectorShadow;
  if (reason == "fan_not_reached") return MeasurementFailure::kFanNotReached;
  if (reason == "low_modulation") return MeasurementFailure::kLowModulation;
  if (reason == "low_contrast") return MeasurementFailure::kLowContrast;
  if (reason == "saturated") return MeasurementFailure::kSaturated;
  if (reason == "unwrap_order_ambiguity")
    return MeasurementFailure::kUnwrapOrderAmbiguity;
  if (reason == "unwrap_residual") return MeasurementFailure::kUnwrapResidual;
  if (reason == "discontinuity_beyond_range")
    return MeasurementFailure::kDiscontinuityBeyondRange;
  if (reason == "defocus_beyond_limit")
    return MeasurementFailure::kDefocusBeyondLimit;
  if (reason == "specular_glare") return MeasurementFailure::kSpecularGlare;
  if (reason == "interreflection_limited")
    return MeasurementFailure::kInterreflectionLimited;
  if (reason == "triangulation_degenerate")
    return MeasurementFailure::kTriangulationDegenerate;
  if (reason == "imaging_not_implemented")
    return MeasurementFailure::kImagingNotImplemented;
  if (reason == "no_surface_hit")
    return MeasurementFailure::kNoSurfaceHit;
  return MeasurementFailure::kConfigIncomplete;
}

namespace imaging {

double IntensitySigmaGrey(const CameraBlock& cam, double backgroundGrey) {
  const double read = std::max(0.0, cam.readNoiseGrey);
  const double shot = cam.fullWellGrey > 0.0 && cam.shotNoiseGreyRef > 0.0
                          ? cam.shotNoiseGreyRef *
                                std::sqrt(std::max(0.0, backgroundGrey) /
                                          cam.fullWellGrey)
                          : 0.0;
  const double quantisation = 1.0 / std::sqrt(12.0);
  return std::sqrt(read * read + shot * shot +
                   quantisation * quantisation);
}

double BlurSigmaPx(double apertureNa, double focusDistanceMm, double depthMm,
                   double focalPx, double blurCoefficient) {
  if (!(focalPx > 0.0) || !(apertureNa > 0.0) || !(blurCoefficient > 0.0)) {
    return 0.0;
  }
  return blurCoefficient * apertureNa * std::abs(depthMm - focusDistanceMm) *
         focalPx / std::max(depthMm, 1e-9);
}

double ModulationGrey(const ImagingParams& ip, const MaterialOptics& mat,
                      double cosThetaCamera, double cosThetaProjector,
                      double rangeCameraMm, double rangeProjectorMm) {
  if (!(ip.modulationReferenceGrey > 0.0) || !(ip.referenceDistanceMm > 0.0) ||
      !(mat.albedo > 0.0) || !(rangeCameraMm > 0.0) ||
      !(rangeProjectorMm > 0.0)) {
    return 0.0;  // fail closed: no calibrated reference, no B
  }
  const double albedoRatio = mat.albedo;  // ρ_ref normalised to 1
  const double geometry = std::max(0.0, cosThetaCamera) *
                          std::max(0.0, cosThetaProjector);
  const double inverseSquare =
      std::pow(ip.referenceDistanceMm / rangeCameraMm, 2.0) *
      std::pow(ip.referenceDistanceMm / rangeProjectorMm, 2.0);
  const double sigmaC = BlurSigmaPx(
      ip.camera.apertureNa, ip.camera.focusDistanceMm, rangeCameraMm,
      ip.camera.intrinsics.fxPx, ip.blurCoefficient);
  const double sigmaP = BlurSigmaPx(
      ip.projector.apertureNa, ip.projector.focusDistanceMm, rangeProjectorMm,
      ip.projector.intrinsics.fxPx, ip.blurCoefficient);
  const int period = ip.pattern.periodsPx.empty() ? 0 : ip.pattern.periodsPx.front();
  double mtf = 1.0;
  if (period > 0 && (sigmaC > 0.0 || sigmaP > 0.0)) {
    const double squared = sigmaC * sigmaC + sigmaP * sigmaP;
    mtf = std::exp(-2.0 * detail::kPi * detail::kPi * squared /
                   (static_cast<double>(period) * period));
  }
  // Exposure ratio is multiplicative on the fringe amplitude only; ambient
  // light is additive and must NOT be folded into B (design §2.6推论 2).
  const double exposure =
      ip.camera.exposureGain > 0.0 ? ip.camera.exposureGain : 1.0;
  return ip.modulationReferenceGrey * albedoRatio * geometry * inverseSquare *
         mtf * exposure;
}

double PhaseNoiseRad(int steps, double intensitySigmaGrey,
                     double modulationGrey) {
  if (steps < 2 || !(modulationGrey > 0.0)) return 0.0;
  return std::sqrt(2.0 / static_cast<double>(steps)) * intensitySigmaGrey /
         modulationGrey;
}

HeterodyneAnalysis AnalyzeHeterodyne(const PatternPlan& plan,
                                     double sigmaPhiRad) {
  HeterodyneAnalysis out;
  if (plan.periodsPx.size() < 3) return out;  // no chain -> U4 is not judged
  const double t1 = static_cast<double>(plan.periodsPx[0]);
  const double t2 = static_cast<double>(plan.periodsPx[1]);
  const double t3 = static_cast<double>(plan.periodsPx[2]);
  if (!(t1 > 0.0) || !(t2 > t1) || !(t3 > t2)) return out;
  const double t12 = t1 * t2 / (t2 - t1);
  const double t23 = t2 * t3 / (t3 - t2);
  if (!(t23 > t12)) return out;
  const double t123 = t12 * t23 / (t23 - t12);
  if (!(t123 > 0.0)) return out;
  out.t12 = t12;
  out.t23 = t23;
  out.t123 = t123;
  out.noiseGain = 2.0 * t123 / t1;
  out.marginPeriods =
      0.5 - 3.0 * std::max(0.0, sigmaPhiRad) * out.noiseGain /
                (2.0 * detail::kPi);
  out.valid = true;
  return out;
}

double CodewordMarginRatio(double alpha, double beta,
                           double globalToDirectRatio) {
  if (!(alpha > 0.5) || !(beta < 0.5)) return 0.0;
  const double denominator = (1.0 - 2.0 * beta) *
                             std::max(0.0, globalToDirectRatio);
  if (!(denominator > 0.0)) {
    return std::numeric_limits<double>::infinity();  // L_g == 0: no ambiguity
  }
  return (2.0 * alpha - 1.0) / denominator;
}

double UnwrapResidualRad(double sigmaPhiRad, double noiseGain,
                         bool codewordChannel) {
  if (codewordChannel) return std::max(0.0, sigmaPhiRad);
  return std::max(0.0, sigmaPhiRad) * std::max(1.0, noiseGain);
}

bool DiscontinuityBeyondRange(double deltaColumnsPx, int finestPeriodPx) {
  return finestPeriodPx > 0 && std::abs(deltaColumnsPx) >
                                   static_cast<double>(finestPeriodPx);
}

double AreaDepthSensitivity(double depthMm, double baselineMm) {
  if (!(baselineMm > 0.0)) return 0.0;
  return depthMm * depthMm / baselineMm;
}

Mat3 AssembleCovariance(const DepthVarianceTerms& depthTermsMm2,
                        const Vec3& rayDirection, double fidelitySigmaMm,
                        double lateralVarianceMm2, const Vec3& lateralAxis,
                        nlohmann::json* terms) {
  Mat3 covariance = Mat3::Zero();
  if (terms != nullptr) *terms = nlohmann::json::object();
  if (rayDirection.norm() > 1e-12) {
    const Vec3 unit = rayDirection.normalized();
    for (const auto& term : depthTermsMm2) {
      // Keep zero-valued keys so the budget schema is stable across configs.
      if (terms != nullptr) (*terms)[term.first] = term.second;
      if (!(term.second > 0.0)) continue;
      covariance += term.second * unit * unit.transpose();
    }
  }
  if (lateralVarianceMm2 > 0.0 && lateralAxis.norm() > 1e-12) {
    const Vec3 axis = lateralAxis.normalized();
    // Remove the component already represented by the depth direction so
    // the two rank-1 terms stay orthogonal.
    const Vec3 transverse = axis - axis.dot(rayDirection.normalized()) *
                                       rayDirection.normalized();
    if (transverse.norm() > 1e-12) {
      const Vec3 unit = transverse.normalized();
      covariance += lateralVarianceMm2 * unit * unit.transpose();
      if (terms != nullptr) {
        (*terms)["calib_intrinsic"] =
            terms->value("calib_intrinsic", 0.0) + lateralVarianceMm2;
      }
    }
  }
  if (fidelitySigmaMm > 0.0) {
    const double variance = fidelitySigmaMm * fidelitySigmaMm;
    covariance += variance * Mat3::Identity();
    if (terms != nullptr) (*terms)["fidelity_noise"] = 3.0 * variance;
  }
  return covariance;
}

Mat3 AssembleCovariance(double sigmaDepthMm, const Vec3& rayDirection,
                        double fidelitySigmaMm, nlohmann::json* terms) {
  return AssembleCovariance({{"phase_noise", sigmaDepthMm * sigmaDepthMm}},
                            rayDirection, fidelitySigmaMm, 0.0,
                            Vec3::UnitX(), terms);
}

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

namespace {

ImagingViolation MissingInput(const char* field, const char* message) {
  ImagingViolation violation;
  violation.field = field;
  violation.problem = "missing_input";
  violation.message = message;
  return violation;
}

ImagingViolation Violation(const char* field, const char* problem,
                           double value, double bound,
                           const char* message) {
  ImagingViolation violation;
  violation.field = field;
  violation.problem = problem;
  violation.value = value;
  violation.bound = bound;
  violation.message = message;
  return violation;
}

void AppendCommonChecks(const ImagingParams& ip,
                        std::vector<ImagingViolation>* out) {
  // V9-a / e / f / g / k need formally backfilled inputs. Assumptions may
  // compute but never judge (design §1.6), so they are "missing input", not
  // violations.
  if (!(ip.modulationReferenceGrey > 0.0) || !(ip.referenceDistanceMm > 0.0)) {
    out->push_back(MissingInput("imaging.modulation_reference_grey",
                                "V9-a/e: no calibrated B_ref or Z_ref; "
                                "accuracy/repeatability consistency cannot be judged"));
  }
  if (ip.pattern.periodsPx.empty()) {
    out->push_back(MissingInput("imaging.fringe_periods_px",
                                "V9-f/g: no fringe periods; sampling and "
                                "codeword-bit checks cannot be judged"));
  }
  out->push_back(MissingInput("imaging._notes.source",
                              "V9-k: evidence-level source cross-check needs "
                              "the Python-side provenance table"));

  // V9-b: full-width unambiguity. C1 requires T_123 <= W_px unless a codeword
  // channel is present.
  if (ip.pattern.kind == PatternPlan::Kind::kPhaseShift &&
      ip.pattern.periodsPx.size() >= 2 && ip.camera.intrinsics.widthPx > 0) {
    double product = 1.0;
    for (int period : ip.pattern.periodsPx) {
      if (period <= 0) {
        product = -1.0;
        break;
      }
      product *= static_cast<double>(period);
    }
    if (product > 0.0 && product > ip.camera.intrinsics.widthPx) {
      // C1 only applies without a codeword channel; C2 (codeword sufficiency)
      // is P1 and is reported as missing input until those values exist.
      out->push_back(Violation(
          "imaging.fringe_periods_px", "full_width_unambiguous_infeasible",
          product, ip.camera.intrinsics.widthPx,
          "T_123 exceeds sensor width; a codeword channel is required"));
    }
  } else if (ip.camera.intrinsics.widthPx <= 0 ||
             ip.pattern.periodsPx.size() < 2) {
    out->push_back(MissingInput(
        "imaging.fringe_periods_px",
        "V9-b: sensor width / at least two fringe periods are required"));
  }
}

}  // namespace

std::vector<ImagingViolation> ValidateImagingParams(
    const ImagingParams& ip, const AreaSensorParams& legacy) {
  std::vector<ImagingViolation> out;
  AppendCommonChecks(ip, &out);

  // V9-c1 is structural: the declaration is a FORMAL field, so a missing one
  // is a real violation (not "missing input").
  if (legacy.frameWidthStation == FrameWidthStation::kUnspecified) {
    out.push_back(Violation(
        "sensors.area_structured_light.frame_width_station",
        "frame_width_station_missing", 0.0, 0.0,
        "area frame_width_mm has no station declaration; expected nominal"));
  }

  // V9-c2: dof lives only in simulation_assumptions today -> missing input,
  // never a verdict on the formal frame width (design §1.6 / E8).
  if (!legacy.dofFromConfig) {
    out.push_back(MissingInput(
        "area_structured_light.dof_mm",
        "V9-c2: dof_min/dof_max are simulation assumptions; cannot judge "
        "swath semantics"));
  }

  // V9-h: two FORMAL gauges of the same nominal swath must agree.
  if (!legacy.swathFromConfig) {
    out.push_back(MissingInput(
        "area_structured_light.fov_width_deg",
        "V9-h: frame_width/working_distance/fov_width must all be formal "
        "config values to judge the nominal swath"));
  } else {
    const double fromAngle =
        2.0 * legacy.workingDistanceMm *
        std::tan(0.5 * legacy.fovWidthDeg * detail::kDegToRad);
    const double relative =
        std::abs(fromAngle - legacy.frameWidthMm) / legacy.frameWidthMm;
    if (relative > 1e-3) {
      out.push_back(Violation(
          "area_structured_light.frame_width_mm", "area_swath_gauges_disagree",
          relative, 1e-3,
          "2*working_distance*tan(fov_width/2) disagrees with frame_width_mm "
          "at the nominal station"));
    }
  }
  return out;
}

std::vector<ImagingViolation> ValidateImagingParams(
    const ImagingParams& ip, const MultiLineSensorParams& legacy) {
  std::vector<ImagingViolation> out;
  AppendCommonChecks(ip, &out);
  if (legacy.frameWidthStation == FrameWidthStation::kUnspecified) {
    out.push_back(Violation(
        "sensors.multi_line_structured_light.frame_width_station",
        "frame_width_station_missing", 0.0, 0.0,
        "multi-line frame_width_mm has no station declaration; expected max"));
  }

  if (!legacy.dofFromConfig) {
    out.push_back(MissingInput(
        "multi_line_structured_light.dof_mm",
        "V9-c2: dof_min/dof_max are simulation assumptions; cannot judge "
        "the declared max swath"));
  }

  // V9-d: line spacing / stripe width. Both inputs are assumptions today;
  // reporting 1.065 as a violation would judge with assumption-only data.
  if (!legacy.lineGaugeFromConfig) {
    out.push_back(MissingInput(
        "multi_line_structured_light.line_spacing_deg",
        "V9-d: line_spacing_deg and stripe_width_mm are simulation "
        "assumptions; the 1.2 line-merging bound cannot be judged"));
  } else if (legacy.stripeWidthMm > 0.0) {
    const double ratio = legacy.frameWidthMm *
                         std::tan(legacy.lineSpacingDeg * detail::kDegToRad) /
                         legacy.stripeWidthMm;
    if (ratio < 1.2) {
      out.push_back(Violation(
          "multi_line_structured_light.line_spacing_deg",
          "line_stripe_ratio_too_low", ratio, 1.2,
          "line spacing versus stripe width is at the line-merging threshold"));
    }
  }

  out.push_back(MissingInput(
      "multi_line_structured_light.fov_height_deg",
      "V9-j: vertical swath has no angular gauge; only the nominal value exists"));
  return out;
}

// ---------------------------------------------------------------------------
// P0-c: one eager resolver for every imaging.* field.
// ---------------------------------------------------------------------------
namespace {

bool IsUsableJson(const nlohmann::json* value) noexcept {
  return value != nullptr && !value->is_null();
}

/// Like NumberWithFallbackKeyed, but the formal and assumption JSON paths are
/// allowed to differ: `phase_steps` is a legacy top-level formal field while
/// the imaging assumptions are nested under `imaging.*` (design §1.6).
double NumberTwoPaths(const nlohmann::json& primary,
                      const nlohmann::json& assumption,
                      const std::string& primaryPath,
                      const std::string& assumptionPath, double fallback,
                      ConfigResolutionLog* log, const std::string& key) {
  const nlohmann::json* a = detail::FindJsonPath(primary, primaryPath);
  if (detail::IsFiniteNumber(a)) {
    const double value = a->get<double>();
    if (log != nullptr) log->Record(key, ValueSource::kConfig, value);
    return value;
  }
  const nlohmann::json* b = detail::FindJsonPath(assumption, assumptionPath);
  if (detail::IsFiniteNumber(b)) {
    const double value = b->get<double>();
    if (log != nullptr) {
      log->Record(key, ValueSource::kSimulationAssumption, value);
    }
    return value;
  }
  if (log != nullptr) log->Record(key, ValueSource::kBuiltinDefault, fallback);
  return fallback;
}

nlohmann::json JsonTwoPaths(const nlohmann::json& primary,
                            const nlohmann::json& assumption,
                            const std::string& primaryPath,
                            const std::string& assumptionPath,
                            nlohmann::json fallback,
                            ConfigResolutionLog* log, const std::string& key) {
  const nlohmann::json* a = detail::FindJsonPath(primary, primaryPath);
  if (IsUsableJson(a)) {
    const nlohmann::json value = *a;
    if (log != nullptr) log->RecordJson(key, ValueSource::kConfig, value);
    return value;
  }
  const nlohmann::json* b = detail::FindJsonPath(assumption, assumptionPath);
  if (IsUsableJson(b)) {
    const nlohmann::json value = *b;
    if (log != nullptr) {
      log->RecordJson(key, ValueSource::kSimulationAssumption, value);
    }
    return value;
  }
  if (log != nullptr) {
    log->RecordJson(key, ValueSource::kBuiltinDefault, fallback);
  }
  return fallback;
}

double JsonNumber(const nlohmann::json& value, std::size_t index,
                  double fallback) {
  if (value.is_number()) return value.get<double>();
  if (value.is_array() && value.size() > index &&
      value[index].is_number()) {
    return value[index].get<double>();
  }
  return fallback;
}

void ApplyPinholePair(const nlohmann::json& value, double* first,
                      double* second, double fallback) {
  const double a = JsonNumber(value, 0, fallback);
  const double b = JsonNumber(value, 1, fallback);
  *first = a;
  *second = b;
}

}  // namespace

ImagingParams ResolveImagingParams(const nlohmann::json& sensorBlock,
                                   const nlohmann::json& assumptionBlock,
                                   const std::string& keyPrefix,
                                   ConfigResolutionLog* log) {
  ImagingParams ip;
  const auto key = [&keyPrefix](const char* path) {
    return MakeConfigKey(keyPrefix, std::string("imaging.") + path);
  };
  const auto num = [&](const char* path, double fallback) {
    const std::string jsonPath = std::string("imaging.") + path;
    return NumberTwoPaths(sensorBlock, assumptionBlock, jsonPath, jsonPath,
                          fallback, log, key(path));
  };
  const auto integer = [&](const char* path, int fallback) {
    const std::string jsonPath = std::string("imaging.") + path;
    return detail::IntWithFallbackKeyed(sensorBlock, assumptionBlock, jsonPath,
                                        fallback, log, key(path));
  };
  const auto raw = [&](const char* path, nlohmann::json fallback) {
    const std::string jsonPath = std::string("imaging.") + path;
    return JsonTwoPaths(sensorBlock, assumptionBlock, jsonPath, jsonPath,
                        std::move(fallback), log, key(path));
  };

  // Enum strings are recorded verbatim: a numeric enum would make the
  // provenance row unreadable and would not survive adding a new mode.
  const std::string modeName =
      JsonTwoPaths(sensorBlock, assumptionBlock, "imaging.mode", "imaging.mode",
                   nlohmann::json("radiometric"), log, key("mode"))
          .get<std::string>();
  ip.mode = modeName == "geometric_proxy" ? ImagingParams::Mode::kGeometricProxy
                                          : ImagingParams::Mode::kRadiometric;

  const std::string patternName =
      JsonTwoPaths(sensorBlock, assumptionBlock, "pattern", "imaging.pattern",
                   nlohmann::json("phase_shift_with_codeword"), log,
                   MakeConfigKey(keyPrefix, "imaging.pattern"))
          .get<std::string>();
  ip.pattern.kind = patternName == "phase_shift"
                        ? PatternPlan::Kind::kPhaseShift
                        : PatternPlan::Kind::kPhaseShiftWithCodeword;
  ip.pattern.steps = static_cast<int>(NumberTwoPaths(
      sensorBlock, assumptionBlock, "phase_steps", "imaging.phase_steps", 4.0,
      log, MakeConfigKey(keyPrefix, "imaging.phase_steps")));
  const nlohmann::json periods =
      raw("fringe_periods_px", nlohmann::json::array({8, 64}));
  if (periods.is_array()) {
    for (const nlohmann::json& period : periods) {
      if (period.is_number_integer()) {
        ip.pattern.periodsPx.push_back(period.get<int>());
      }
    }
  }
  ip.pattern.codewordBits = integer("codeword_bits", 10);

  const nlohmann::json projectorPrincipal =
      raw("projector_principal_px", nlohmann::json::array({2125.0, 1412.0}));
  ApplyPinholePair(projectorPrincipal, &ip.projector.intrinsics.cxPx,
                   &ip.projector.intrinsics.cyPx, 0.0);
  const nlohmann::json projectorResolution =
      raw("projector_resolution_px", nlohmann::json::array({4250.0, 2824.0}));
  double projectorWidth = 0.0;
  double projectorHeight = 0.0;
  ApplyPinholePair(projectorResolution, &projectorWidth, &projectorHeight, 0.0);
  ip.projector.intrinsics.widthPx = static_cast<int>(projectorWidth);
  ip.projector.intrinsics.heightPx = static_cast<int>(projectorHeight);
  ip.projector.intrinsics.fxPx = num("projector_focal_px", 6125.0);
  ip.projector.intrinsics.fyPx = ip.projector.intrinsics.fxPx;
  // The chain evaluates blur against the Euclidean projector-to-point range,
  // so the documented assumption focuses at hypot(333, 490) = 592.7 mm, not at
  // the camera working distance. Otherwise the default MTF is numerically zero
  // at the nominal station and radiometric mode rejects every point.
  ip.projector.apertureNa = num("projector_aperture_na", 0.002);
  ip.projector.focusDistanceMm = num("projector_focus_distance_mm", 592.7);
  ip.projector.gamma = num("projector_gamma", 1.0);
  ip.projector.greyLevels = integer("projector_grey_levels", 255);
  ip.projector.blackLevelGrey = 0.0;  // no measured black level; never assumed

  const nlohmann::json cameraPrincipal =
      raw("camera_principal_px", nlohmann::json::array({2125.0, 1412.0}));
  ApplyPinholePair(cameraPrincipal, &ip.camera.intrinsics.cxPx,
                   &ip.camera.intrinsics.cyPx, 0.0);
  const nlohmann::json cameraResolution =
      raw("camera_resolution_px", nlohmann::json::array({4250.0, 2824.0}));
  double cameraWidth = 0.0;
  double cameraHeight = 0.0;
  ApplyPinholePair(cameraResolution, &cameraWidth, &cameraHeight, 0.0);
  ip.camera.intrinsics.widthPx = static_cast<int>(cameraWidth);
  ip.camera.intrinsics.heightPx = static_cast<int>(cameraHeight);
  ip.camera.intrinsics.fxPx = num("camera_focal_px", 6125.0);
  ip.camera.intrinsics.fyPx = ip.camera.intrinsics.fxPx;
  ip.camera.apertureNa = num("camera_aperture_na", 0.002);
  ip.camera.focusDistanceMm = num("camera_focus_distance_mm", 490.0);
  ip.camera.readNoiseGrey = num("camera_read_noise_grey", 3.0);
  ip.camera.fullWellGrey = num("camera_full_well_grey", 255.0);
  ip.camera.shotNoiseGreyRef = num("camera_shot_noise_grey_ref", 3.0);
  ip.camera.exposureGain = num("camera_exposure_gain", 1.0);

  ip.modulationMinGrey = num("modulation_min_grey", 6.0);
  ip.contrastMinRatio = num("contrast_min_ratio", 0.02);
  ip.saturationGrey = num("saturation_grey", 250.0);
  ip.ambientOffsetGrey = num("ambient_offset_grey", 0.0);
  ip.interreflectionK = num("interreflection_k", 0.0);
  ip.unwrapMarginDiv = integer("unwrap_margin_div", 6);

  ip.modulationReferenceGrey = num("modulation_reference_grey", 180.0);
  ip.qualityReferenceMm = num("quality_reference_mm", 0.015);
  ip.blurCoefficient = num("blur_coefficient", 1.0);
  ip.referenceDistanceMm = num("reference_distance_mm", 490.0);
  ip.interreflectionPhaseRad = num("interreflection_phase_rad", 0.0);

  ip.calibBaselineSigmaMm = num("calib_baseline_sigma_mm", 0.0);
  ip.calibRotationSigmaRad = num("calib_rotation_sigma_rad", 0.0);
  ip.calibFocalSigmaPx = num("calib_focal_sigma_px", 0.0);

  const std::string brdf =
      JsonTwoPaths(sensorBlock, assumptionBlock, "imaging.default_brdf",
                   "imaging.default_brdf", nlohmann::json("lambert"), log,
                   key("default_brdf"))
          .get<std::string>();
  ip.defaultMaterial.brdf = brdf == "phong" ? MaterialOptics::Brdf::kPhong
                                            : MaterialOptics::Brdf::kLambert;
  ip.defaultMaterial.albedo = num("default_albedo", 0.8);
  ip.defaultMaterial.specularFraction = num("default_specular_fraction", 0.0);
  ip.defaultMaterial.roughnessRad = num("default_roughness_rad", 0.0);
  return ip;
}

// ---------------------------------------------------------------------------
// V6d deterministic noise sampler (design §9.3). Everything is explicit so a
// platform's <random> distribution cannot silently change the stream.
// ---------------------------------------------------------------------------
Vec3 SampleGaussianOffset(const Mat3& covarianceMm2, const std::string& tag,
                          std::uint64_t seed) {
  static constexpr std::uint64_t kGamma = 0x9e3779b97f4a7c15ULL;
  static constexpr double kTwoPi = 6.283185307179586476925286766559;
  static constexpr double kTwoPow32 = 4294967296.0;

  std::uint64_t state = RngFactory(seed).DeriveSalt(tag);
  auto nextUint = [&state]() {
    state += kGamma;
    std::uint64_t mixed = state;
    mixed = (mixed ^ (mixed >> 30)) * 0xbf58476d1ce4e5b9ULL;
    mixed = (mixed ^ (mixed >> 27)) * 0x94d049bb133111ebULL;
    return mixed ^ (mixed >> 31);
  };
  auto unit = [&nextUint]() {
    return (static_cast<double>(nextUint() >> 32) + 0.5) / kTwoPow32;
  };
  std::array<double, 3> z{};
  for (double& value : z) {
    const double radius = std::sqrt(-2.0 * std::log(unit()));
    value = radius * std::cos(kTwoPi * unit());
  }

  // Closed-form lower Cholesky with a fixed row order; no pivoting and no
  // Eigen decomposition (design §9.3 rule 4). Degenerate/non-PSD inputs emit
  // zero rather than a plausible-looking sample.
  const double c00 = covarianceMm2(0, 0);
  const double c01 = covarianceMm2(0, 1);
  const double c02 = covarianceMm2(0, 2);
  const double c11 = covarianceMm2(1, 1);
  const double c12 = covarianceMm2(1, 2);
  const double c22 = covarianceMm2(2, 2);
  const double scale = std::max({1.0, std::abs(c00), std::abs(c11),
                                 std::abs(c22)});
  const double tolerance = 1e-15 * scale;
  // Off-diagonal terms need the finite check too: every comparison against NaN
  // is false, so a NaN correlation used to slip past both the "diagonal only"
  // guard below and the residual guards, and produced NaN samples that were
  // then averaged into the diagnostics.
  if (!std::isfinite(c00) || !std::isfinite(c11) || !std::isfinite(c22) ||
      !std::isfinite(c01) || !std::isfinite(c02) || !std::isfinite(c12) ||
      c00 < -tolerance || c11 < -tolerance || c22 < -tolerance) {
    return Vec3::Zero();
  }

  double l00 = 0.0;
  double l10 = 0.0;
  double l20 = 0.0;
  double l11 = 0.0;
  double l21 = 0.0;
  double l22 = 0.0;
  if (c00 > tolerance) {
    l00 = std::sqrt(c00);
    l10 = c01 / l00;
    l20 = c02 / l00;
    const double residual11 = c11 - l10 * l10;
    if (residual11 < -tolerance) return Vec3::Zero();
    l11 = std::sqrt(std::max(0.0, residual11));
    if (l11 > tolerance) {
      l21 = (c12 - l20 * l10) / l11;
    } else if (std::abs(c12 - l20 * l10) > tolerance) {
      return Vec3::Zero();
    }
    const double residual22 = c22 - l20 * l20 - l21 * l21;
    if (residual22 < -tolerance) return Vec3::Zero();
    l22 = std::sqrt(std::max(0.0, residual22));
  } else {
    // Diagonal-only covariance: still sample the surviving variances.
    if (std::abs(c01) > tolerance || std::abs(c02) > tolerance ||
        std::abs(c12) > tolerance) {
      return Vec3::Zero();
    }
    l11 = std::sqrt(std::max(0.0, c11));
    l22 = std::sqrt(std::max(0.0, c22));
  }

  return Vec3(l00 * z[0],
              l10 * z[0] + l11 * z[1],
              l20 * z[0] + l21 * z[1] + l22 * z[2]);
}

}  // namespace imaging
}  // namespace inspect_studio
