// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Public primitive types, enums, deterministic RNG and structured errors for
// the InspectStudio C++ kernel. This header is the single source of truth for
// the shared vocabulary used by T02-T04 (architecture docs §3.1 / §9).

#ifndef INSPECT_TYPES_H_
#define INSPECT_TYPES_H_

// Eigen is dual-licensed MPL-2.0 / LGPL-3.0. Selecting MPL-2.0 keeps this
// project inside the "free for closed-source commercial use" rule. CMake also
// injects this definition via target_compile_definitions; the guard here makes
// direct/standalone inclusion safe.
#ifndef EIGEN_MPL2_ONLY
#define EIGEN_MPL2_ONLY
#endif

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace inspect_studio {

// ---------------------------------------------------------------------------
// Shared constants
// ---------------------------------------------------------------------------

/// Default deterministic seed mandated by architecture §9.7.
inline constexpr std::uint64_t kDefaultSeed = 42ULL;

/// Maximum nesting depth accepted while walking an external JSON document
/// (configuration files, scanner templates, binding conversions). Walkers
/// fail closed with CONFIG_INVALID beyond this depth instead of recursing
/// further, so a hostile or broken document cannot exhaust the stack.
inline constexpr int kMaxJsonDepth = 64;

/// Sentinel used to mark unrealised / not-yet-calibrated values. Matches the
/// "TODO_CONFIRM" placeholder convention in configs/*.json.
inline const std::string kTodoConfirm = "TODO_CONFIRM";

// ---------------------------------------------------------------------------
// Eigen aliases and aligned containers
// ---------------------------------------------------------------------------

using Vec3 = Eigen::Vector3d;
using Quat = Eigen::Quaterniond;
using Mat3 = Eigen::Matrix3d;
using VecXd = Eigen::VectorXd;
using Isometry3d = Eigen::Isometry3d;

/// std::vector with Eigen's aligned allocator. Required for fixed-size Eigen
/// types with 16-byte alignment (Isometry3d) on MSVC.
template <typename T>
using AlignedVec = std::vector<T, Eigen::aligned_allocator<T>>;

using Vec3Vec = AlignedVec<Vec3>;
using QuatVec = AlignedVec<Quat>;
/// Aligned 3x3 matrices for per-point covariance (T06 CaptureResult).
using Mat3Vec = AlignedVec<Mat3>;
using DoubleVec = std::vector<double>;
using IntVec = std::vector<int>;
using StringVec = std::vector<std::string>;

// ---------------------------------------------------------------------------
// Error handling (architecture §9.5, contract §1.3)
// ---------------------------------------------------------------------------

enum class ErrorCode {
  kConfigInvalid,
  kIkUnreachable,
  kVisibilityFail,
  kCoverageShortfall,
  kCollisionDetected,
  kBackendMismatch,
  kPlanningTimeout,
  kInternal,
  // --- GPU-first scanner design §10.5 (appended: existing values frozen) ---
  kConfigIncomplete,        // CONFIG_INCOMPLETE
  kVersionUnsupported,      // VERSION_UNSUPPORTED
  kTemplateConflict,        // TEMPLATE_CONFLICT
  kTemplateIoError,         // TEMPLATE_IO_ERROR
  kTargetInvalid,           // TARGET_INVALID
  kProofIncomplete,         // PROOF_INCOMPLETE
  kPlanStale,               // PLAN_STALE
  kPlanRequired,            // PLAN_REQUIRED
  kGpuOutOfMemory,          // GPU_OUT_OF_MEMORY
  kGpuTimeout,              // GPU_TIMEOUT
  kBackendParityFailed,     // BACKEND_PARITY_FAILED
  kSimulationFailed,        // SIMULATION_FAILED
  kExportBlocked,           // EXPORT_BLOCKED
  kCalibrationUnverified,   // CALIBRATION_UNVERIFIED
  kDeterminismViolation,    // DETERMINISM_VIOLATION
};

/// Stable string form for the wire protocol. Keep in sync with the CLI JSON
/// `code` field; never localise these identifiers.
inline const char* ErrorCodeToString(ErrorCode code) noexcept {
  switch (code) {
    case ErrorCode::kConfigInvalid: return "CONFIG_INVALID";
    case ErrorCode::kIkUnreachable: return "IK_UNREACHABLE";
    case ErrorCode::kVisibilityFail: return "VISIBILITY_FAIL";
    case ErrorCode::kCoverageShortfall: return "COVERAGE_SHORTFALL";
    case ErrorCode::kCollisionDetected: return "COLLISION_DETECTED";
    case ErrorCode::kBackendMismatch: return "BACKEND_MISMATCH";
    case ErrorCode::kPlanningTimeout: return "PLANNING_TIMEOUT";
    case ErrorCode::kInternal: return "INTERNAL";
    case ErrorCode::kConfigIncomplete: return "CONFIG_INCOMPLETE";
    case ErrorCode::kVersionUnsupported: return "VERSION_UNSUPPORTED";
    case ErrorCode::kTemplateConflict: return "TEMPLATE_CONFLICT";
    case ErrorCode::kTemplateIoError: return "TEMPLATE_IO_ERROR";
    case ErrorCode::kTargetInvalid: return "TARGET_INVALID";
    case ErrorCode::kProofIncomplete: return "PROOF_INCOMPLETE";
    case ErrorCode::kPlanStale: return "PLAN_STALE";
    case ErrorCode::kPlanRequired: return "PLAN_REQUIRED";
    case ErrorCode::kGpuOutOfMemory: return "GPU_OUT_OF_MEMORY";
    case ErrorCode::kGpuTimeout: return "GPU_TIMEOUT";
    case ErrorCode::kBackendParityFailed: return "BACKEND_PARITY_FAILED";
    case ErrorCode::kSimulationFailed: return "SIMULATION_FAILED";
    case ErrorCode::kExportBlocked: return "EXPORT_BLOCKED";
    case ErrorCode::kCalibrationUnverified: return "CALIBRATION_UNVERIFIED";
    case ErrorCode::kDeterminismViolation: return "DETERMINISM_VIOLATION";
  }
  return "INTERNAL";
}

/// The only exception type crossing the C++ → pybind11 boundary.
class InspectError : public std::runtime_error {
 public:
  InspectError(ErrorCode code, const std::string& message,
               nlohmann::json details = nlohmann::json::object())
      : std::runtime_error(message),
        code_(code),
        details_(std::move(details)) {}

  ErrorCode code() const noexcept { return code_; }
  const char* codeName() const noexcept { return ErrorCodeToString(code_); }
  const nlohmann::json& details() const noexcept { return details_; }

  /// Structured form matching the CLI contract:
  /// {"status":"error","code":"...","message":"...","details":{...}}.
  nlohmann::json ToJson() const {
    nlohmann::json out;
    out["status"] = "error";
    out["code"] = std::string(ErrorCodeToString(code_));
    out["message"] = what();
    out["details"] = details_;
    return out;
  }

 private:
  ErrorCode code_;
  nlohmann::json details_;
};

#define INSPECT_CHECK(condition, code, message)                       \
  do {                                                                \
    if (!(condition)) {                                               \
      throw ::inspect_studio::InspectError((code), (message));         \
    }                                                                 \
  } while (false)

#define INSPECT_UNUSED(variable) ((void)(variable))
#define INSPECT_LOG_PREFIX "[inspect]"

// ---------------------------------------------------------------------------
// Deterministic RNG (architecture §9.7: one factory, one seed)
// ---------------------------------------------------------------------------

/// Small, dependency-free RNG factory. std::mt19937_64 is specified by the
/// C++ standard, so a given seed yields identical streams on every platform.
class RngFactory {
 public:
  explicit RngFactory(std::uint64_t seed = kDefaultSeed) noexcept
      : seed_(seed) {}

  std::uint64_t seed() const noexcept { return seed_; }

  std::mt19937_64 engine() const noexcept { return std::mt19937_64(seed_); }

  /// Deterministic 64-bit salt derived from the global seed and a stable tag.
  /// Used for stable sample/target IDs; FNV-1a keeps it byte-reproducible.
  std::uint64_t DeriveSalt(const std::string& tag) const noexcept {
    std::uint64_t hash = 1469598103934665603ULL;  // FNV-1a 64-bit offset basis
    for (unsigned char byte : tag) {
      hash ^= static_cast<std::uint64_t>(byte);
      hash *= 1099511628211ULL;
    }
    hash ^= seed_;
    hash *= 1099511628211ULL;
    return hash;
  }

 private:
  std::uint64_t seed_;
};

// ---------------------------------------------------------------------------
// Forward-looking structures (reserved for T03/T04; no algorithms here)
// ---------------------------------------------------------------------------

/// Fisher-information / GDOP marker-configuration quality and probabilistic
/// visibility. T03 implements the estimators; T02 only freezes the data shape
/// so downstream interfaces do not change later (research §2.2 ideas 3 & 4).
struct VisibilityQuality {
  // Verification gates fail closed. These defaults match the documented
  // simulation assumptions and are deliberately not permissive sentinels.
  bool fimEnabled = true;
  double logDetFimMin = 2.0;
  int minRank = 3;
  double gdopMax = 100.0;
  double probabilisticVisibilityMin = 0.5;

  nlohmann::json Serialize() const {
    nlohmann::json out;
    out["fim_enabled"] = fimEnabled;
    out["log_det_fim_min"] = logDetFimMin;
    out["min_rank"] = minRank;
    out["gdop_max"] = gdopMax;
    out["probabilistic_visibility_min"] = probabilisticVisibilityMin;
    return out;
  }
};

/// Reserved serialisable (state, action, reward, next_state) transition for a
/// future RL policy. Distinct from T04's in-loop PlannerState/PlannerAction so
/// the two tasks can evolve independently.
struct RlTransitionRecord {
  nlohmann::json state = nlohmann::json::object();
  nlohmann::json action = nlohmann::json::object();
  double reward = 0.0;
  nlohmann::json nextState = nlohmann::json::object();

  nlohmann::json Serialize() const {
    nlohmann::json out;
    out["state"] = state;
    out["action"] = action;
    out["reward"] = reward;
    out["next_state"] = nextState;
    return out;
  }
};

// ---------------------------------------------------------------------------
// Pose
// ---------------------------------------------------------------------------

/// Right-handed rigid transform; world frame == robot base frame (§9.1).
/// Angular units are rad, translation units are mm (§9.2).
struct Pose {
  Vec3 position = Vec3::Zero();
  Quat orientation = Quat::Identity();

  Isometry3d ToIsometry() const {
    Isometry3d transform = Isometry3d::Identity();
    transform.translation() = position;
    Quat normalised = orientation;
    normalised.normalize();
    transform.linear() = normalised.toRotationMatrix();
    return transform;
  }

  static Pose FromIsometry(const Isometry3d& transform) {
    Pose pose;
    pose.position = transform.translation();
    pose.orientation = Quat(transform.linear());
    pose.orientation.normalize();
    return pose;
  }

  bool IsFinite() const {
    return position.allFinite() && orientation.coeffs().allFinite();
  }
};

using PoseVec = AlignedVec<Pose>;

// ---------------------------------------------------------------------------
// Enums shared by model, sensors, markers and planner
// ---------------------------------------------------------------------------

enum class TargetKind {
  kCadFace,
  kCadHole,
  kCadPoint,
  kPcdRegion,
  kParametric,
};

inline const char* TargetKindToString(TargetKind kind) noexcept {
  switch (kind) {
    case TargetKind::kCadFace: return "CAD_FACE";
    case TargetKind::kCadHole: return "CAD_HOLE";
    case TargetKind::kCadPoint: return "CAD_POINT";
    case TargetKind::kPcdRegion: return "PCD_REGION";
    case TargetKind::kParametric: return "PARAMETRIC";
  }
  return "UNKNOWN";
}

enum class SensorType { kAreaStructuredLight, kMultiLineStructuredLight };

inline const char* SensorTypeToString(SensorType type) noexcept {
  return type == SensorType::kAreaStructuredLight
             ? "area_structured_light"
             : "multi_line_structured_light";
}

enum class AxisKind { kLinear, kRotational };

inline const char* AxisKindToString(AxisKind kind) noexcept {
  return kind == AxisKind::kLinear ? "linear" : "rotational";
}

// ---------------------------------------------------------------------------
// Fidelity profile (D7, architecture §9.9)
// ---------------------------------------------------------------------------

enum class Level { kLow, kMid, kHigh };

inline const char* LevelToString(Level level) noexcept {
  switch (level) {
    case Level::kLow: return "low";
    case Level::kMid: return "mid";
    case Level::kHigh: return "high";
  }
  return "mid";
}

inline Level LevelFromString(const std::string& name) {
  if (name == "low") return Level::kLow;
  if (name == "mid") return Level::kMid;
  if (name == "high") return Level::kHigh;
  throw InspectError(ErrorCode::kConfigInvalid,
                     "Unknown fidelity level: " + name,
                     nlohmann::json{{"field", "fidelity.level"},
                                    {"value", name}});
}

class Scene;  // forward declaration; ApplyTo is defined in ConfigLoader.cpp

/// Runtime fidelity knobs. Switching level must NOT change scene topology
/// (architecture §9.8); ApplyTo only records the active profile on the Scene.
struct FidelityProfile {
  Level level = Level::kMid;

  double noiseSigma = 0.0;            // mm
  double angularNoiseSigma = 0.0;     // rad
  bool occlusionEnabled = true;
  bool occlusionRayCast = true;
  double occlusionMarginMm = 0.0;
  bool opticalDegradation = true;
  std::string reflectanceModel = kTodoConfirm;
  double opticalIntensity = 0.0;
  double ambientLight = 0.0;
  bool calibrationErrorEnabled = false;
  double calibrationError = 0.0;      // translation, mm
  double calibrationRotationSigma = 0.0;  // rad
  int trackerNMin = 4;
  double noncoplanarityThreshold = 1.0;
  double coverageTolerance = 1e-6;

  VisibilityQuality visibility;

  /// Read low/mid/high from the already-parsed fidelity.json `levels` object.
  /// Implemented in ConfigLoader.cpp (keeps JSON parsing in one module).
  static FidelityProfile FromConfig(const nlohmann::json& levels,
                                    const std::string& level);

  /// Record this profile on `scene` without touching its geometry.
  void ApplyTo(Scene& scene) const;

  nlohmann::json Serialize() const {
    nlohmann::json out;
    out["level"] = std::string(LevelToString(level));
    out["noise_sigma_mm"] = noiseSigma;
    out["angular_noise_sigma_rad"] = angularNoiseSigma;
    out["occlusion_enabled"] = occlusionEnabled;
    out["occlusion_ray_cast"] = occlusionRayCast;
    out["occlusion_margin_mm"] = occlusionMarginMm;
    out["optical_degradation"] = opticalDegradation;
    out["reflectance_model"] = reflectanceModel;
    out["optical_intensity"] = opticalIntensity;
    out["ambient_light"] = ambientLight;
    out["calibration_error_enabled"] = calibrationErrorEnabled;
    out["calibration_error_mm"] = calibrationError;
    out["calibration_rotation_sigma_rad"] = calibrationRotationSigma;
    out["tracker_n_min"] = trackerNMin;
    out["noncoplanarity_threshold"] = noncoplanarityThreshold;
    out["coverage_tolerance"] = coverageTolerance;
    out["visibility_quality"] = visibility.Serialize();
    return out;
  }
};

/// Thresholds actually consumed by a visibility decision. Keeping this as a
/// value object prevents the checker and its diagnostic report from resolving
/// the same profile independently.
struct EffectiveThresholds {
  int trackerNMin = 4;
  double noncoplanarityThreshold = 1.0;
  bool fimEnabled = true;
  double logDetFimMin = 2.0;
  int minRank = 3;
  double gdopMax = 100.0;
  double probabilisticVisibilityMin = 0.5;
  bool occlusionEnabled = true;
  bool occlusionRayCast = true;
  bool opticalDegradation = true;
  StringVec warnings;

  nlohmann::json Serialize() const {
    return {{"tracker_n_min", trackerNMin},
            {"noncoplanarity_threshold", noncoplanarityThreshold},
            {"fim_enabled", fimEnabled},
            {"log_det_fim_min", logDetFimMin},
            {"min_rank", minRank},
            {"gdop_max", gdopMax},
            {"probabilistic_visibility_min", probabilisticVisibilityMin},
            {"occlusion_enabled", occlusionEnabled},
            {"occlusion_ray_cast", occlusionRayCast},
            {"optical_degradation", opticalDegradation}};
  }
};

/// Resolve the effective gate values once per decision path. Explicitly
/// disabled gates remain disabled, but produce an auditable warning.
inline EffectiveThresholds ResolveThresholds(const FidelityProfile& profile) {
  EffectiveThresholds result;
  result.trackerNMin = profile.trackerNMin;
  result.noncoplanarityThreshold = profile.noncoplanarityThreshold;
  result.fimEnabled = profile.visibility.fimEnabled;
  result.logDetFimMin = profile.visibility.logDetFimMin;
  result.minRank = profile.visibility.minRank;
  result.gdopMax = profile.visibility.gdopMax;
  result.probabilisticVisibilityMin =
      profile.visibility.probabilisticVisibilityMin;
  result.occlusionEnabled = profile.occlusionEnabled;
  result.occlusionRayCast = profile.occlusionRayCast;
  result.opticalDegradation = profile.opticalDegradation;
  if (result.trackerNMin <= 0) {
    result.warnings.push_back("quality_gate_disabled:tracker_n_min");
  }
  if (result.minRank <= 0) {
    result.warnings.push_back("quality_gate_disabled:fim_min_rank");
  }
  if (!(result.noncoplanarityThreshold > 0.0)) {
    result.warnings.push_back(
        "quality_gate_disabled:noncoplanarity_threshold");
  }
  if (!result.fimEnabled) {
    result.warnings.push_back("quality_gate_disabled:fim");
  }
  if (!(result.logDetFimMin > 0.0)) {
    result.warnings.push_back("quality_gate_disabled:log_det_fim_min");
  }
  if (!(result.gdopMax > 0.0) || !std::isfinite(result.gdopMax)) {
    result.warnings.push_back("quality_gate_disabled:gdop_max");
  }
  if (!(result.probabilisticVisibilityMin > 0.0)) {
    result.warnings.push_back(
        "quality_gate_disabled:probabilistic_visibility_min");
  }
  if (!result.occlusionEnabled) {
    result.warnings.push_back("quality_gate_disabled:occlusion");
  } else if (!result.occlusionRayCast) {
    result.warnings.push_back("quality_gate_disabled:occlusion_ray_cast");
  }
  if (!result.opticalDegradation) {
    result.warnings.push_back("quality_gate_disabled:optical_degradation");
  }
  return result;
}

}  // namespace inspect_studio

#endif  // INSPECT_TYPES_H_
