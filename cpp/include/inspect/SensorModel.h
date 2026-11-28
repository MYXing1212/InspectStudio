// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Unified structured-light sensor predicates (architecture §3.2 / §4.3,
// contract §2.2). The only geometry difference between the two supported
// sensors lives in isMeasurable()/sampleFootprint(); evaluators consume only
// this interface. Parameter values are read from configs/sensors.json and its
// explicitly-labelled "simulation_assumptions" block -- no hardware model or
// fixed optical constant is embedded in code.

#ifndef INSPECT_SENSOR_MODEL_H_
#define INSPECT_SENSOR_MODEL_H_

#include "inspect/ConfigResolution.h"
#include "inspect/Imaging.h"
#include "inspect/Types.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>

namespace inspect_studio {

struct Scene;  // forward declaration; simulateCapture takes const Scene&

// ---------------------------------------------------------------------------
// Shared, header-only helpers (used by T03 modules; no duplicate definitions)
// ---------------------------------------------------------------------------
namespace detail {

inline constexpr double kPi = 3.141592653589793238462643383279502884;
inline constexpr double kDegToRad = kPi / 180.0;
inline constexpr double kRadToDeg = 180.0 / kPi;

/// Resolve a dotted path through objects and integer-indexed arrays.
inline const nlohmann::json* FindJsonPath(const nlohmann::json& root,
                                          const std::string& path) {
  const nlohmann::json* current = &root;
  std::size_t start = 0;
  while (true) {
    const std::size_t dot = path.find('.', start);
    const std::string token = path.substr(start, dot - start);
    if (current->is_object()) {
      if (!current->contains(token)) return nullptr;
      current = &(*current)[token];
    } else if (current->is_array()) {
      char* end = nullptr;
      const long index = std::strtol(token.c_str(), &end, 10);
      if (end == token.c_str() || *end != '\0' || index < 0 ||
          static_cast<std::size_t>(index) >= current->size()) {
        return nullptr;
      }
      current = &(*current)[static_cast<std::size_t>(index)];
    } else {
      return nullptr;
    }
    if (dot == std::string::npos) break;
    start = dot + 1;
  }
  return current;
}

inline bool IsFiniteNumber(const nlohmann::json* value) noexcept {
  return value != nullptr && value->is_number() &&
         std::isfinite(value->get<double>());
}

/// Config-first number lookup with an explicitly logged simulation fallback.
///
/// The value is recorded in `log` for every outcome (config, simulation
/// assumption, built-in default) so the structured sources table is complete;
/// only the built-in-default case produces a warning. `log == nullptr` means
/// "resolve silently", which is what callers that never report anything use.
///
/// `key` is the record identity, passed in full because the JSON path and the
/// key are not always the same string: the Tracker reads
/// `ball_cage.t_sensor_cage...` out of `sim` but reports it under the `tracker`
/// namespace, so the caller has to say which key it means.
inline double NumberWithFallbackKeyed(const nlohmann::json& primary,
                                      const nlohmann::json& assumption,
                                      const std::string& path, double fallback,
                                      ConfigResolutionLog* log,
                                      const std::string& key) {
  const nlohmann::json* a = FindJsonPath(primary, path);
  if (IsFiniteNumber(a)) {
    const double value = a->get<double>();
    if (log != nullptr) log->Record(key, ValueSource::kConfig, value);
    return value;
  }
  const nlohmann::json* b = FindJsonPath(assumption, path);
  if (IsFiniteNumber(b)) {
    const double value = b->get<double>();
    if (log != nullptr) {
      log->Record(key, ValueSource::kSimulationAssumption, value);
    }
    return value;
  }
  if (log != nullptr) log->Record(key, ValueSource::kBuiltinDefault, fallback);
  return fallback;
}

/// Config-first lookup for a non-numeric JSON value (string or array), logged
/// under an explicit key for the same reason as the numeric variant.
inline nlohmann::json JsonWithFallbackKeyed(const nlohmann::json& primary,
                                            const nlohmann::json& assumption,
                                            const std::string& path,
                                            nlohmann::json fallback,
                                            ConfigResolutionLog* log,
                                            const std::string& key) {
  const nlohmann::json* a = FindJsonPath(primary, path);
  if (a != nullptr && !a->is_null()) {
    const nlohmann::json value = *a;
    if (log != nullptr) log->RecordJson(key, ValueSource::kConfig, value);
    return value;
  }
  const nlohmann::json* b = FindJsonPath(assumption, path);
  if (b != nullptr && !b->is_null()) {
    const nlohmann::json value = *b;
    if (log != nullptr) {
      log->RecordJson(key, ValueSource::kSimulationAssumption, value);
    }
    return value;
  }
  if (log != nullptr) log->RecordJson(key, ValueSource::kBuiltinDefault, fallback);
  return fallback;
}

/// Same, for an integer field.
inline int IntWithFallbackKeyed(const nlohmann::json& primary,
                                const nlohmann::json& assumption,
                                const std::string& path, int fallback,
                                ConfigResolutionLog* log,
                                const std::string& key) {
  const nlohmann::json* a = FindJsonPath(primary, path);
  if (a != nullptr && a->is_number_integer()) {
    const int value = a->get<int>();
    if (log != nullptr) log->RecordInt(key, ValueSource::kConfig, value);
    return value;
  }
  const nlohmann::json* b = FindJsonPath(assumption, path);
  if (b != nullptr && b->is_number_integer()) {
    const int value = b->get<int>();
    if (log != nullptr) {
      log->RecordInt(key, ValueSource::kSimulationAssumption, value);
    }
    return value;
  }
  if (log != nullptr) log->RecordInt(key, ValueSource::kBuiltinDefault, fallback);
  return fallback;
}

/// Config-first number lookup keyed as `<keyPrefix>.<path>`.
inline double NumberWithFallback(const nlohmann::json& primary,
                                 const nlohmann::json& assumption,
                                 const std::string& path, double fallback,
                                 ConfigResolutionLog* log = nullptr,
                                 const std::string& keyPrefix = std::string()) {
  return NumberWithFallbackKeyed(primary, assumption, path, fallback, log,
                                 MakeConfigKey(keyPrefix, path));
}

inline int IntWithFallback(const nlohmann::json& primary,
                           const nlohmann::json& assumption,
                           const std::string& path, int fallback,
                           ConfigResolutionLog* log = nullptr,
                           const std::string& keyPrefix = std::string()) {
  return IntWithFallbackKeyed(primary, assumption, path, fallback, log,
                              MakeConfigKey(keyPrefix, path));
}

/// The `simulation_assumptions.<key>` block for one sensor, or an empty object.
///
/// Inline so the aggregate config-resolution entry point can locate the same
/// blocks the factories read, instead of re-deriving the JSON paths.
inline nlohmann::json SensorAssumptionBlock(const nlohmann::json& root,
                                            const std::string& key) {
  const nlohmann::json* assumptions =
      FindJsonPath(root, "simulation_assumptions." + key);
  return assumptions != nullptr ? *assumptions : nlohmann::json::object();
}

/// The `sensors.<key>` block. Absence is a hard configuration error: the
/// device definition itself is not something a simulation assumption may fill
/// in.
inline nlohmann::json SensorConfigBlock(const nlohmann::json& root,
                                        const std::string& key) {
  const nlohmann::json* node = FindJsonPath(root, "sensors." + key);
  if (node == nullptr || !node->is_object()) {
    throw InspectError(ErrorCode::kConfigInvalid,
                       "sensors.json is missing sensors." + key,
                       nlohmann::json{{"field", "sensors." + key}});
  }
  return *node;
}

inline double Clamp(double value, double low, double high) noexcept {
  return std::max(low, std::min(high, value));
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Contract data structures (architecture §3.1 / contract §2.2)
// ---------------------------------------------------------------------------

/// Result of one sensor predicate evaluation in world coordinates.
struct Measurability {
  bool measurable = false;
  double quality = 0.0;  // [0, 1]; higher means better measurement confidence
  std::string reason = "not_evaluated";

  nlohmann::json Serialize() const {
    return {{"measurable", measurable},
            {"quality", quality},
            {"reason", reason}};
  }
};

// Footprint is defined in Imaging.h (included above); it lives there so
// CaptureResult can hold it without a circular dependency.

// ---------------------------------------------------------------------------
// Configuration-derived parameter blocks
// ---------------------------------------------------------------------------

struct AreaSensorParams {
  double fovWidthDeg = 0.0;
  double fovHeightDeg = 0.0;
  double dofMinMm = 0.0;
  double dofMaxMm = 0.0;
  double workingDistanceMm = 0.0;
  double maxIncidenceDeg = 0.0;
  double accuracyMm = 0.0;
  double frameWidthMm = 0.0;
  double frameHeightMm = 0.0;
  int gridCols = 0;
  int gridRows = 0;
  /// P0-a1 ⑥: station semantics of frame_width_mm (nominal for area).
  FrameWidthStation frameWidthStation = FrameWidthStation::kUnspecified;
  /// P0-a2: stereo baseline between camera and projector, mm. Resolved from
  /// `imaging.projector_baseline_mm` with an explicit source record; never a
  /// hidden constant. The projector FOV reuses fovWidthDeg/fovHeightDeg.
  double projectorBaselineMm = 333.0;

  // Evidence-level flags for V9: only `source == config` values may judge a
  // formal field (design §1.6). They are derived from the formal sensorNode,
  // never from simulation_assumptions.
  bool dofFromConfig = false;
  bool swathFromConfig = false;

  /// Reads home config first, then simulation_assumptions, then uses a
  /// documented fallback. Every field is recorded in `log` (nullptr = resolve
  /// silently); the fields that fell back become warnings.
  static AreaSensorParams FromConfig(const nlohmann::json& sensorNode,
                                     const nlohmann::json& assumptionNode,
                                     ConfigResolutionLog* log = nullptr);
};

struct MultiLineSensorParams {
  int lineCount = 0;
  double lineSpacingDeg = 0.0;
  int sweepSteps = 1;
  double stripeWidthMm = 0.0;
  double dofMinMm = 0.0;
  double dofMaxMm = 0.0;
  double workingDistanceMm = 0.0;
  double maxIncidenceDeg = 0.0;
  double accuracyMm = 0.0;
  double frameWidthMm = 0.0;
  double frameHeightMm = 0.0;
  int phaseSteps = 1;
  int footprintCols = 0;
  int footprintRows = 0;
  /// P0-a1 ⑥: station semantics of frame_width_mm (max for multi-line).
  FrameWidthStation frameWidthStation = FrameWidthStation::kUnspecified;

  /// V9 evidence level; see AreaSensorParams for the rationale.
  bool dofFromConfig = false;
  bool lineGaugeFromConfig = false;  // line_spacing_deg + stripe_width_mm

  static MultiLineSensorParams FromConfig(const nlohmann::json& sensorNode,
                                          const nlohmann::json& assumptionNode,
                                          ConfigResolutionLog* log = nullptr);
};

// ---------------------------------------------------------------------------
// Abstract sensor (contract §2.2: signatures frozen)
// ---------------------------------------------------------------------------

class SensorModel {
 public:
  virtual ~SensorModel() = default;

  virtual SensorType type() const = 0;
  virtual Measurability isMeasurable(const Vec3& p_world, const Vec3& n_world,
                                     const Pose& sensor_pose,
                                     const FidelityProfile& fp) const = 0;
  /// Nominal-plane footprint (T06 §2.5.5, P0-a3 contract): every returned
  /// point satisfies `p_sensor.z() == working_distance_mm`. The frozen
  /// signature has no Scene, so this is NOT a surface sample and must not be
  /// used for coverage counting or point-cloud export. The report declares
  /// this assumption via CoverageReport.footprintBasis = kNominalPlane;
  /// real surface intersection arrives with simulateCapture() in P0-b.
  virtual Footprint sampleFootprint(const Pose& sensor_pose,
                                    const FidelityProfile& fp) const = 0;

  /// P0-a2 (rejection source A): true when the projector cannot illuminate
  /// `p_world` because the workpiece/obstacle blocks the projector->point ray.
  /// The multi-line sensor has no separate projector (its laser fan boundary
  /// is already enforced in isMeasurable), so the base returns false.
  /// low fidelity disables this check entirely (design §7.1).
  virtual bool projectorShadowed(const Vec3& /*p_world*/,
                                 const Pose& /*sensor_pose*/,
                                 const Scene& /*scene*/,
                                 const FidelityProfile& /*fp*/) const {
    return false;
  }

  /// T06 P0-a1 ⑤: point-level imaging entry point. The base implementation is
  /// fail-closed (availability kNotProvided, measurable=false,
  /// reason="imaging_not_implemented") and emits a warning. Derived classes
  /// override only after the radiometric chain lands (P0-b); before that, a
  /// caller that switches to this entry gets a loud, honest failure rather
  /// than a plausible-looking default (design §1.4.1 D-T06-7).
  virtual MeasurementPrediction predictMeasurement(
      const Vec3& p_world, const Vec3& n_world, const Pose& sensor_pose,
      const FidelityProfile& fp) const;

  /// T06 P0-a1 ⑤: frame-level imaging entry point. Base implementation is
  /// fail-closed: no measured points, validCount=0,
  /// summary.failure_counts={"imaging_not_implemented": N}, warning emitted.
  virtual CaptureResult simulateCapture(const Pose& sensor_pose,
                                        const Scene& scene,
                                        const FidelityProfile& fp) const;

  /// Imaging params are set once; non-virtual so the validation runs exactly
  /// once. Unconfigured params stay kGeometricProxy.
  void setImaging(const ImagingParams& params);
  const ImagingParams& imaging() const noexcept { return imaging_; }

  /// Non-virtual unified fidelity entry point (contract §2.2).
  void setFidelity(const FidelityProfile& fp) {
    fidelity_ = fp;
    fidelitySet_ = true;
  }
  const FidelityProfile& fidelity() const noexcept { return fidelity_; }
  bool fidelitySet() const noexcept { return fidelitySet_; }

 protected:
  ImagingParams imaging_;

 private:
  FidelityProfile fidelity_;
  bool fidelitySet_ = false;
};

class AreaStructuredLightSensor final : public SensorModel {
 public:
  explicit AreaStructuredLightSensor(AreaSensorParams params);

  SensorType type() const override;
  Measurability isMeasurable(const Vec3& p_world, const Vec3& n_world,
                             const Pose& sensor_pose,
                             const FidelityProfile& fp) const override;
  Footprint sampleFootprint(const Pose& sensor_pose,
                            const FidelityProfile& fp) const override;
  bool projectorShadowed(const Vec3& p_world, const Pose& sensor_pose,
                         const Scene& scene,
                         const FidelityProfile& fp) const override;
  MeasurementPrediction predictMeasurement(
      const Vec3& p_world, const Vec3& n_world, const Pose& sensor_pose,
      const FidelityProfile& fp) const override;
  CaptureResult simulateCapture(const Pose& sensor_pose, const Scene& scene,
                                const FidelityProfile& fp) const override;

  const AreaSensorParams& params() const noexcept { return params_; }

 private:
  AreaSensorParams params_;
};

class MultiLineStructuredLightSensor final : public SensorModel {
 public:
  explicit MultiLineStructuredLightSensor(MultiLineSensorParams params);

  SensorType type() const override;
  Measurability isMeasurable(const Vec3& p_world, const Vec3& n_world,
                             const Pose& sensor_pose,
                             const FidelityProfile& fp) const override;
  Footprint sampleFootprint(const Pose& sensor_pose,
                            const FidelityProfile& fp) const override;
  MeasurementPrediction predictMeasurement(
      const Vec3& p_world, const Vec3& n_world, const Pose& sensor_pose,
      const FidelityProfile& fp) const override;
  CaptureResult simulateCapture(const Pose& sensor_pose, const Scene& scene,
                                const FidelityProfile& fp) const override;

  const MultiLineSensorParams& params() const noexcept { return params_; }

  /// Sweep phase used by MultiLineCoverageEvaluator: it rotates the whole
  /// laser fan by phase/sweepSteps of one line spacing and takes the union.
  void setPhase(int phase) noexcept { phase_ = phase; }
  int phase() const noexcept { return phase_; }

 private:
  MultiLineSensorParams params_;
  int phase_ = 0;
};

// ---------------------------------------------------------------------------
// Config-driven factories
// ---------------------------------------------------------------------------

std::unique_ptr<AreaStructuredLightSensor> MakeAreaSensorFromConfig(
    const std::string& sensorsJsonText);
std::unique_ptr<MultiLineStructuredLightSensor> MakeMultiLineSensorFromConfig(
    const std::string& sensorsJsonText);

}  // namespace inspect_studio

#endif  // INSPECT_SENSOR_MODEL_H_
