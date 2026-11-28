// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inspect/Imaging.h"

#include "inspect/SensorModel.h"
#include "inspect/Scene.h"

#include <cmath>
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

}  // namespace imaging
}  // namespace inspect_studio
