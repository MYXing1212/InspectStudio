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
#include <utility>
#include <vector>

namespace inspect_studio {

// ---------------------------------------------------------------------------
// T06 §1.3: optical chain, pattern, material, aggregate params
// ---------------------------------------------------------------------------

/// Pinhole calibration. Length mm, angles rad, focal in px.
struct PinholeBlock {
  int widthPx = 0;
  int heightPx = 0;
  double fxPx = 0.0;
  double fyPx = 0.0;  // 0 means "use fx"
  double cxPx = 0.0;
  double cyPx = 0.0;
  double k1 = 0.0;  // radial distortion, ignored at first order (recorded only)

  nlohmann::json Serialize() const {
    return {{"width_px", widthPx}, {"height_px", heightPx},
            {"fx_px", fxPx},       {"fy_px", fyPx},
            {"cx_px", cxPx},       {"cy_px", cyPx},
            {"k1", k1}};
  }
};

/// Projector intrinsics + sensor-relative transform + radiometric constants.
struct ProjectorBlock {
  PinholeBlock intrinsics;
  Isometry3d tSensorProjector = Isometry3d::Identity();  // T_sensor_proj
  double apertureNa = 0.0;
  double focusDistanceMm = 0.0;
  double gamma = 1.0;
  int greyLevels = 255;
  double blackLevelGrey = 0.0;
};

/// Camera intrinsics + radiometric constants.
struct CameraBlock {
  PinholeBlock intrinsics;
  double apertureNa = 0.0;
  double focusDistanceMm = 0.0;
  double readNoiseGrey = 0.0;
  double fullWellGrey = 0.0;
  double shotNoiseGreyRef = 0.0;
  double exposureGain = 0.0;
};

/// Fringe / codeword pattern plan. Needs validation (§2.3.5).
struct PatternPlan {
  enum class Kind { kPhaseShift, kPhaseShiftWithCodeword };
  Kind kind = Kind::kPhaseShift;
  int steps = 4;                 // N (phase-shift count)
  IntVec periodsPx;              // T_k, projector pixels, ascending
  double phaseOffsetRad0 = 0.0;
  int codewordBits = 0;
  bool codewordInverted = true;
};

/// Per-target surface optics.
struct MaterialOptics {
  enum class Brdf { kLambert, kPhong };
  Brdf brdf = Brdf::kLambert;
  double albedo = 0.0;           // rho in (0, 1]
  double specularFraction = 0.0;
  double roughnessRad = 0.0;
};

/// Aggregate imaging parameters, resolved once at SensorModel construction.
/// P0-a1 lands the skeleton with fail-closed defaults; the optical chain is
/// populated from config in later steps and never from an assumption when the
/// value is used to judge (design §1.6).
struct ImagingParams {
  enum class Mode { kGeometricProxy, kRadiometric };

  ProjectorBlock projector;
  CameraBlock camera;
  PatternPlan pattern;
  MaterialOptics defaultMaterial;

  // Decision thresholds -- defaults on the fail-closed side (design §2.0).
  double modulationMinGrey = 6.0;
  double contrastMinRatio = 0.02;
  double saturationGrey = 250.0;
  double ambientOffsetGrey = 0.0;
  double interreflectionK = 0.0;
  int unwrapMarginDiv = 6;

  // P0-b radiometric reference points. Zero means "not calibrated" -> the
  // radiometric mode refuses to judge (fail-closed, design §1.6).
  double modulationReferenceGrey = 0.0;  // B_ref at Z_ref, normal incidence
  double qualityReferenceMm = 0.0;       // q_ref in quality = q_ref/(|bias|+3σ)
  double blurCoefficient = 0.0;          // c_blur in §2.6
  double referenceDistanceMm = 0.0;      // Z_ref
  // Phase of the secondary interreflection path [rad]. Zero means "no
  // secondary path measured" -> the systematic bias is not evaluated rather
  // than silently assigned a magic constant (design §1.6).
  double interreflectionPhaseRad = 0.0;

  // Calibration error (random, first order into covariance).
  double calibBaselineSigmaMm = 0.0;
  double calibRotationSigmaRad = 0.0;
  double calibFocalSigmaPx = 0.0;

  // P0-c (D-T06-1 选 B): radiometric is the shipped default. A caller that
  // has no calibrated optics still fails closed inside RadiometricPrediction;
  // configuring `imaging.mode: geometric_proxy` remains an explicit override.
  Mode mode = Mode::kRadiometric;

  nlohmann::json Serialize() const {
    return {{"mode", mode == Mode::kRadiometric ? "radiometric"
                                                : "geometric_proxy"},
            {"modulation_min_grey", modulationMinGrey},
            {"contrast_min_ratio", contrastMinRatio},
            {"saturation_grey", saturationGrey},
            {"unwrap_margin_div", unwrapMarginDiv}};
  }
};

// ---------------------------------------------------------------------------
// T06 §1.3.5-1.3.6: per-point / per-frame outputs
// ---------------------------------------------------------------------------

/// Sensor footprint at one pose. `phases[i]` is the phase of point i; `phase`
/// is the number of sweep phases represented by this footprint. Moved here
/// from SensorModel.h so CaptureResult can hold it by value.
struct Footprint {
  Vec3Vec points;
  Vec3Vec normals;
  DoubleVec phases;
  double phase = 0.0;

  nlohmann::json Serialize() const {
    return {{"point_count", points.size()},
            {"phase_count", phase},
            {"reason", "footprint"}};
  }
};

enum class CaptureFidelity {
  kGeometricApproximation,
  kRadiometric,
  kFullPhase,
};

enum class MeasurementFailure {
  kNone = 0,
  kBehindSensor,
  kOutOfDof,
  kOutOfFov,
  kIncidence,
  kLowQuality,
  kBetweenLines,
  kProjectorOutsideFov,
  kProjectorShadow,
  kFanNotReached,
  kLowModulation,
  kLowContrast,
  kSaturated,
  kUnwrapOrderAmbiguity,
  kUnwrapResidual,
  kDiscontinuityBeyondRange,
  kDefocusBeyondLimit,
  kSpecularGlare,
  kInterreflectionLimited,
  kTriangulationDegenerate,
  kConfigIncomplete,
  kImagingNotImplemented,  // T06 P0-a1 fail-closed sentinel
  kNoSurfaceHit,           // 求交模式下相机射线没有命中工件（P2）
  kSurfaceMismatch         // 首中表面与目标采样点距离超出位置公差（P2 追加）
};

/// Stable reason string -> failure enum. Unknown reasons map to
/// kConfigIncomplete rather than to kNone, so a new cause can never be
/// reported as a successful measurement.
MeasurementFailure MeasurementFailureFromReason(const std::string& reason) noexcept;

inline const char* MeasurementFailureName(MeasurementFailure failure) noexcept {
  switch (failure) {
    case MeasurementFailure::kNone: return "none";
    case MeasurementFailure::kBehindSensor: return "behind_sensor";
    case MeasurementFailure::kOutOfDof: return "out_of_dof";
    case MeasurementFailure::kOutOfFov: return "out_of_fov";
    case MeasurementFailure::kIncidence: return "incidence";
    case MeasurementFailure::kLowQuality: return "quality";
    case MeasurementFailure::kBetweenLines: return "between_lines";
    case MeasurementFailure::kProjectorOutsideFov: return "projector_outside_fov";
    case MeasurementFailure::kProjectorShadow: return "projector_shadow";
    case MeasurementFailure::kFanNotReached: return "fan_not_reached";
    case MeasurementFailure::kLowModulation: return "low_modulation";
    case MeasurementFailure::kLowContrast: return "low_contrast";
    case MeasurementFailure::kSaturated: return "saturated";
    case MeasurementFailure::kUnwrapOrderAmbiguity: return "unwrap_order_ambiguity";
    case MeasurementFailure::kUnwrapResidual: return "unwrap_residual";
    case MeasurementFailure::kDiscontinuityBeyondRange:
      return "discontinuity_beyond_range";
    case MeasurementFailure::kDefocusBeyondLimit: return "defocus_beyond_limit";
    case MeasurementFailure::kSpecularGlare: return "specular_glare";
    case MeasurementFailure::kInterreflectionLimited:
      return "interreflection_limited";
    case MeasurementFailure::kTriangulationDegenerate:
      return "triangulation_degenerate";
    case MeasurementFailure::kConfigIncomplete: return "config_incomplete";
    case MeasurementFailure::kImagingNotImplemented: return "imaging_not_implemented";
    case MeasurementFailure::kNoSurfaceHit: return "no_surface_hit";
    case MeasurementFailure::kSurfaceMismatch: return "surface_mismatch";
  }
  return "imaging_not_implemented";
}

enum class FootprintBasis { kNominalPlane, kSceneSurface };

/// Per-point measurement prediction. Default = fail-closed: "not provided".
struct MeasurementPrediction {
  enum class Availability {
    kNotProvided,
    kGeometricApproximation,
    kRadiometric,
    kFullPhase,
  };

  Availability availability = Availability::kNotProvided;
  bool measurable = false;
  std::string reason = "not_evaluated";
  double quality = 0.0;

  // Geometry (all modes).
  double depthMm = 0.0;
  double incidenceRad = 0.0;
  double projectorIncidenceRad = 0.0;
  double rayNorm = 1.0;

  // Radiometry (meaningful only at availability >= kRadiometric).
  double modulationGrey = 0.0;
  double backgroundGrey = 0.0;
  double phaseNoiseRad = 0.0;
  double unwrapMarginPeriods = 0.0;
  double unwrapNoiseGain = 0.0;       // G = 2·T_123/T_1 (§2.10)
  double phaseOrderFraction = 0.0;    // |k − round(k)| diagnostic (U4)
  double worstBitMarginRatio = 0.0;   // ρ_min from the Gray channel (§2.12)
  double unwrapResidualRad = 0.0;     // U5 residual bound

  // Output position.
  Mat3 covarianceMm2 = Mat3::Zero();
  Vec3 biasMm = Vec3::Zero();
  double sigmaNormalMm = 0.0;
  double biasNormalMm = 0.0;
  double lateralLimitMm = 0.0;

  nlohmann::json varianceTerms = nlohmann::json::object();
  nlohmann::json biasTerms = nlohmann::json::object();

  /// JSON output uses unit suffixes consistently (design §1.3.5).
  nlohmann::json Serialize() const {
    const char* availabilityText = "not_provided";
    switch (availability) {
      case Availability::kGeometricApproximation:
        availabilityText = "geometric_approximation"; break;
      case Availability::kRadiometric:
        availabilityText = "radiometric"; break;
      case Availability::kFullPhase:
        availabilityText = "full_phase"; break;
      default: break;
    }
    return {{"availability", availabilityText},
            {"measurable", measurable},
            {"reason", reason},
            {"quality", quality},
            {"depth_mm", depthMm},
            {"incidence_rad", incidenceRad},
            {"projector_incidence_rad", projectorIncidenceRad},
            {"ray_norm", rayNorm},
            {"modulation_grey", modulationGrey},
            {"background_grey", backgroundGrey},
            {"phase_noise_rad", phaseNoiseRad},
            {"unwrap_margin_periods", unwrapMarginPeriods},
            {"unwrap_noise_gain", unwrapNoiseGain},
            {"phase_order_fraction", phaseOrderFraction},
            {"worst_bit_margin_ratio", worstBitMarginRatio},
            {"unwrap_residual_rad", unwrapResidualRad},
            {"sigma_normal_mm", sigmaNormalMm},
            {"bias_normal_mm", biasNormalMm},
            {"lateral_limit_mm", lateralLimitMm},
            {"variance_terms", varianceTerms},
            {"bias_terms", biasTerms}};
  }
};

/// Frame-level capture result. Default arrays are empty (fail-closed).
struct CaptureResult {
  CaptureFidelity availability = CaptureFidelity::kGeometricApproximation;
  Footprint footprint;
  DoubleVec modulation;
  DoubleVec incidentCos;
  double coverageDelta = 0.0;

  Vec3Vec measuredPoints;
  /// V6d: p̂ + bias + deterministic noise sample, index-aligned with
  /// measuredPoints. Empty at low fidelity (only the analytic Σ is emitted).
  Vec3Vec sampledPoints;
  Mat3Vec covarianceMm2;
  Vec3Vec biasMm;
  DoubleVec phaseAbsoluteRad;
  IntVec failureCode;
  StringVec failureReason;
  int validCount = 0;
  int invalidCount = 0;
  nlohmann::json summary = nlohmann::json::object();
  std::string modelDiagnostic = "";
  std::string modelStatus = "not_evaluated";

  nlohmann::json Serialize() const {
    const char* fidelityText = "geometric_approximation";
    switch (availability) {
      case CaptureFidelity::kRadiometric: fidelityText = "radiometric"; break;
      case CaptureFidelity::kFullPhase: fidelityText = "full_phase"; break;
      default: break;
    }
    return {{"availability", fidelityText},
            {"valid_count", validCount},
            {"invalid_count", invalidCount},
            {"coverage_delta", coverageDelta},
            {"summary", summary},
            {"model_diagnostic", modelDiagnostic},
            {"model_status", modelStatus}};
  }
};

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

struct AreaSensorParams;
struct MultiLineSensorParams;

namespace imaging {

/// V9-c1: each device's frame width/height must carry a station-semantics
/// declaration. An undeclared device produces one violation; a declared one
/// produces none. This check is purely structural -- it never consults a
/// simulation assumption to decide (§1.6 "assumptions may compute, never
/// judge").
std::vector<ImagingViolation> ValidateFrameWidthStation(
    FrameWidthStation areaStation, FrameWidthStation multiLineStation);

// ---------------------------------------------------------------------------
// P0-b pure kernels (design §1.4.2). No hidden optical constants: every input
// comes from ImagingParams / MaterialOptics / FidelityProfile.
// ---------------------------------------------------------------------------

/// σ_I from read noise, shot noise and quantisation, all in grey levels.
double IntensitySigmaGrey(const CameraBlock& cam, double backgroundGrey);

/// Gaussian defocus sigma, in pixels (§2.6).
double BlurSigmaPx(double apertureNa, double focusDistanceMm, double depthMm,
                   double focalPx, double blurCoefficient);

/// Modulation B at a point (§2.6, first-order Lambert chain).
double ModulationGrey(const ImagingParams& ip, const MaterialOptics& mat,
                      double cosThetaCamera, double cosThetaProjector,
                      double rangeCameraMm, double rangeProjectorMm);

/// σ_Φ = sqrt(2/N) σ_I / B  [rad].
double PhaseNoiseRad(int steps, double intensitySigmaGrey, double modulationGrey);

/// Multi-frequency heterodyne analysis (design §2.3.3–§2.3.4).
///
/// `T_12`, `T_23`, `T_123` follow (2.8); `noiseGain` is G = 2·T_123/T_1
/// (2.10) and `marginPeriods` is U4's 0.5 − 3σ_Φ·G/(2π). A plan with fewer
/// than three periods has no heterodyne chain: `valid=false`, `margin=0.5`,
/// and U4 must not fire. All three periods must be increasing and distinct.
struct HeterodyneAnalysis {
  double t12 = 0.0;
  double t23 = 0.0;
  double t123 = 0.0;
  double noiseGain = 0.0;
  double marginPeriods = 0.5;
  bool valid = false;
};
HeterodyneAnalysis AnalyzeHeterodyne(const PatternPlan& plan,
                                     double sigmaPhiRad);

/// Gupta–Nayar bit margin ρ_j (design §2.3.5, eq. 2.12), evaluated at the
/// highest-frequency Gray bit. `alpha` is the defocus MTF at that bit period,
/// `beta` the interreflection share and `globalToDirect = L_g/L_d`. With no
/// global component the ratio is unbounded (a clean direct image), not 1:
/// dropping L_g from the denominator would falsely reject an in-focus scan.
/// Values <= 1 mean the bit cannot be binarised reliably; 0 means "defocused".
double CodewordMarginRatio(double alpha, double beta,
                           double globalToDirectRatio);

/// U5 first-order residual bound: the codeword channel resolves the integer
/// order, leaving only the finest-phase noise; without it the heterodyne gain
/// multiplies the same noise (design §2.4 U5).
double UnwrapResidualRad(double sigmaPhiRad, double noiseGain,
                         bool codewordChannel);

/// U6: two neighbouring rays separated by more than one finest fringe period
/// in projector-column space cannot be distinguished from a surface step.
bool DiscontinuityBeyondRange(double deltaColumnsPx, int finestPeriodPx);

/// V6d deterministic 3D Gaussian offset N(0, covarianceMm2).
///
/// The stream is counter-based and derived from (seed, tag): calling with the
/// same tag always returns the same offset regardless of traversal order or
/// thread count (design §9.3). `tag` must contain a stable point/pixel ID and
/// component name; callers compose it from the pose digest, point ID and
/// component. No std::normal_distribution is used -- Box-Muller is explicit.
Vec3 SampleGaussianOffset(const Mat3& covarianceMm2, const std::string& tag,
                          std::uint64_t seed = kDefaultSeed);

using DepthVarianceTerms = std::vector<std::pair<std::string, double>>;

/// Assemble the depth-direction variances (mm², stable §3.3 keys) plus an
/// isotropic fidelity term and an optional lateral intrinsic term.
/// `terms` receives TRACE contributions in mm² (design §3.3): an isotropic
/// σ² I contributes 3σ², not σ².
Mat3 AssembleCovariance(const DepthVarianceTerms& depthTermsMm2,
                        const Vec3& rayDirection, double fidelitySigmaMm,
                        double lateralVarianceMm2, const Vec3& lateralAxis,
                        nlohmann::json* terms);

/// Backward-compatible convenience overload: a single phase term with no
/// lateral contribution.
Mat3 AssembleCovariance(double sigmaDepthMm, const Vec3& rayDirection,
                        double fidelitySigmaMm, nlohmann::json* terms);

/// First-order depth sensitivity dZ/dkappa for a stereo projector (§2.3).
double AreaDepthSensitivity(double depthMm, double baselineMm);

/// Full V9 self-consistency check (a/b/c1/c2/d/h/i/j/k). Columns that need
/// un-backfilled inputs are reported as `problem="missing_input"` rather than
/// as violations -- assumptions may compute but never judge (design §1.6).
std::vector<ImagingViolation> ValidateImagingParams(
    const ImagingParams& ip, const AreaSensorParams& legacy);
std::vector<ImagingViolation> ValidateImagingParams(
    const ImagingParams& ip, const MultiLineSensorParams& legacy);

/// Resolve every `imaging.*` field once, from the formal sensor block first
/// and from `simulation_assumptions.<device>.imaging` second. Every field is
/// recorded in `log` (when non-null) regardless of its source, so the report
/// can say which numbers were calibrated and which were computed assumptions.
/// `keyPrefix` is `sensor.area` or `sensor.multiline`; the two devices have
/// identically named optical fields and must never collapse onto one key.
ImagingParams ResolveImagingParams(const nlohmann::json& sensorBlock,
                                   const nlohmann::json& assumptionBlock,
                                   const std::string& keyPrefix,
                                   ConfigResolutionLog* log);

}  // namespace imaging

}  // namespace inspect_studio

#endif  // INSPECT_IMAGING_H_
