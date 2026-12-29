// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// JSON configuration parsing, two-tier validation and kernel-parameter
// derivation. Every failure is a structured InspectError(CONFIG_INVALID).

#include "inspect/ConfigLoader.h"

#include "inspect/Scene.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace inspect_studio {
namespace {

const nlohmann::json* FindPath(const nlohmann::json& root,
                               const std::string& dottedPath) {
  const nlohmann::json* current = &root;
  std::size_t start = 0;
  while (true) {
    const std::size_t dot = dottedPath.find('.', start);
    const std::string token = dottedPath.substr(start, dot - start);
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

bool IsNumber(const nlohmann::json* value) {
  return value != nullptr && value->is_number() &&
         std::isfinite(value->get<double>());
}

bool IsStringValue(const nlohmann::json* value) {
  return value != nullptr && value->is_string() &&
         !value->get<std::string>().empty() &&
         value->get<std::string>() != kTodoConfirm;
}

double NumberOr(const nlohmann::json& root, const std::string& path,
                double fallback) {
  const nlohmann::json* value = FindPath(root, path);
  return IsNumber(value) ? value->get<double>() : fallback;
}

int IntOr(const nlohmann::json& root, const std::string& path, int fallback) {
  const nlohmann::json* value = FindPath(root, path);
  return (value != nullptr && value->is_number_integer())
             ? value->get<int>()
             : fallback;
}

std::string StringOr(const nlohmann::json& root, const std::string& path,
                     const std::string& fallback) {
  const nlohmann::json* value = FindPath(root, path);
  return (value != nullptr && value->is_string())
             ? value->get<std::string>()
             : fallback;
}

[[noreturn]] void Fail(const std::string& file, const std::string& field,
                       const std::string& message) {
  throw InspectError(
      ErrorCode::kConfigInvalid, message,
      nlohmann::json{{"file", file}, {"field", field}});
}

void RequireTopLevel(const nlohmann::json& config, const std::string& file) {
  if (!config.is_object()) Fail(file, "<root>", "configuration must be a JSON object");
  const nlohmann::json* version = FindPath(config, "schema_version");
  const nlohmann::json* note = FindPath(config, "_note");
  if (!IsStringValue(version)) Fail(file, "schema_version", "missing or invalid schema_version");
  if (note == nullptr || !note->is_string() || note->get<std::string>().empty()) {
    Fail(file, "_note", "missing or empty _note");
  }
}

/// Fields that are intentionally optional in the T01 schema skeleton and must
/// not be reported as unresolved runtime placeholders.
bool IsOptionalPlaceholder(const std::string& key) {
  static const std::vector<std::string> optional = {
      "package",
      "home_rad",
      "velocity_max_rad_s",
      "acceleration_max_rad_s2",
      "exposure_time_s",
      "phase_period_s",
      "ambient_light",
      "k1",
      "k2",
      "azimuth_offset_deg",
      "dimension_scale_mm",
      "candidate_pose_count",
      "max_planning_time_s",
      "obstacle_mesh_paths",
      "model_name",  // model identity is optional; type/existence are validated
  };
  return std::find(optional.begin(), optional.end(), key) != optional.end();
}

}  // namespace

// ---------------------------------------------------------------------------
// FidelityProfile methods (declared in Types.h, implemented here)
// ---------------------------------------------------------------------------

FidelityProfile FidelityProfile::FromConfig(const nlohmann::json& levels,
                                            const std::string& level) {
  FidelityProfile profile;
  profile.level = LevelFromString(level);
  if (!levels.is_object() || !levels.contains(level)) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "fidelity.json has no tier named '" + level + "'",
        nlohmann::json{{"level", level}});
  }
  const nlohmann::json& tier = levels[level];

  profile.noiseSigma = NumberOr(tier, "noise.sigma_mm", 0.0);
  profile.angularNoiseSigma = NumberOr(tier, "noise.angular_sigma_rad", 0.0);
  profile.occlusionEnabled = tier.value("occlusion", nlohmann::json::object())
                                 .value("enabled", true);
  profile.occlusionRayCast = tier.value("occlusion", nlohmann::json::object())
                                 .value("ray_cast", true);
  profile.occlusionMarginMm = NumberOr(tier, "occlusion.margin_mm", 0.0);
  profile.opticalDegradation =
      tier.value("optical_degradation", nlohmann::json::object())
          .value("enabled", true);
  profile.reflectanceModel =
      StringOr(tier, "optical_degradation.reflectance_model", kTodoConfirm);
  profile.opticalIntensity =
      NumberOr(tier, "optical_degradation.intensity", 0.0);
  profile.ambientLight =
      NumberOr(tier, "optical_degradation.ambient_light", 0.0);
  profile.calibrationErrorEnabled =
      tier.value("calibration_error", nlohmann::json::object())
          .value("enabled", false);
  profile.calibrationError =
      NumberOr(tier, "calibration_error.translation_sigma_mm", 0.0);
  profile.calibrationRotationSigma =
      NumberOr(tier, "calibration_error.rotation_sigma_rad", 0.0);
  profile.trackerNMin = IntOr(tier, "tracker_n_min", 4);
  // A missing threshold must remain fail-closed until the tier or simulation
  // assumptions provide an explicit value. Keep this source default aligned
  // with FidelityProfile and EffectiveThresholds in Types.h.
  profile.noncoplanarityThreshold =
      NumberOr(tier, "noncoplanarity_threshold", 1.0);
  profile.coverageTolerance = NumberOr(tier, "coverage_tolerance", 1e-6);
  return profile;
}

FidelityProfile ConfigLoader::ResolveFidelityProfile(
    const nlohmann::json& fidelity, const std::string& level) {
  const nlohmann::json* levels = FindPath(fidelity, "levels");
  if (levels == nullptr || !levels->is_object()) {
    throw InspectError(ErrorCode::kConfigInvalid,
                       "fidelity.json has no levels object",
                       nlohmann::json{{"field", "levels"}});
  }
  FidelityProfile profile = FidelityProfile::FromConfig(*levels, level);
  const nlohmann::json* tier = FindPath(*levels, level);
  const nlohmann::json* assumptions =
      FindPath(fidelity, "simulation_assumptions");
  const nlohmann::json sim = assumptions != nullptr ? *assumptions
                                                    : nlohmann::json::object();
  const nlohmann::json* quality =
      FindPath(sim, "visibility_quality");
  if (quality != nullptr && quality->is_object()) {
    const nlohmann::json* enabled = FindPath(*quality, "fim_enabled");
    if (enabled != nullptr && enabled->is_boolean()) {
      profile.visibility.fimEnabled = enabled->get<bool>();
    }
    profile.visibility.logDetFimMin = NumberOr(
        *quality, "log_det_fim_min", profile.visibility.logDetFimMin);
    profile.visibility.minRank =
        IntOr(*quality, "min_rank", profile.visibility.minRank);
    profile.visibility.gdopMax =
        NumberOr(*quality, "gdop_max", profile.visibility.gdopMax);
    profile.visibility.probabilisticVisibilityMin = NumberOr(
        *quality, "probabilistic_visibility_min",
        profile.visibility.probabilisticVisibilityMin);
  }
  const auto tierNumberOrAssumption = [&](const std::string& tierPath,
                                           const std::string& assumptionPath,
                                           double fallback) {
    const double tierValue = NumberOr(
        tier != nullptr ? *tier : nlohmann::json::object(), tierPath,
        std::numeric_limits<double>::quiet_NaN());
    if (std::isfinite(tierValue)) return tierValue;
    return NumberOr(sim, assumptionPath, fallback);
  };
  const int tierNMin = IntOr(
      tier != nullptr ? *tier : nlohmann::json::object(), "tracker_n_min", -1);
  profile.trackerNMin = tierNMin >= 0
                            ? tierNMin
                            : IntOr(sim, "tracker_n_min", profile.trackerNMin);
  profile.noncoplanarityThreshold = tierNumberOrAssumption(
      "noncoplanarity_threshold", "noncoplanarity_threshold_mm",
      profile.noncoplanarityThreshold);
  profile.coverageTolerance = tierNumberOrAssumption(
      "coverage_tolerance", "coverage_tolerance", profile.coverageTolerance);
  return profile;
}

void FidelityProfile::ApplyTo(Scene& scene) const {
  // Record the active profile and its forward-looking visibility settings;
  // geometry/topology is intentionally untouched (architecture §9.8).
  scene.activeFidelity = *this;
  scene.visibilityQuality = visibility;
}

// ---------------------------------------------------------------------------
// Parsing / loading
// ---------------------------------------------------------------------------

nlohmann::json ConfigLoader::ParseJson(const std::string& text,
                                       const std::string& sourceName) {
  try {
    return nlohmann::json::parse(text);
  } catch (const nlohmann::json::exception& error) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "JSON parse failed for " + sourceName + ": " + error.what(),
        nlohmann::json{{"source", sourceName}});
  }
}

nlohmann::json ConfigLoader::LoadJsonFile(const std::string& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream.is_open()) {
    throw InspectError(ErrorCode::kConfigInvalid,
                       "Cannot open configuration file: " + path,
                       nlohmann::json{{"path", path}});
  }
  std::ostringstream buffer;
  buffer << stream.rdbuf();
  return ParseJson(buffer.str(), path);
}

LoadedConfigs ConfigLoader::LoadAll(const std::string& robotPath,
                                    const std::string& sensorsPath,
                                    const std::string& cellPath,
                                    const std::string& fidelityPath) {
  LoadedConfigs configs;
  configs.robot = LoadJsonFile(robotPath);
  configs.sensors = LoadJsonFile(sensorsPath);
  configs.cell = LoadJsonFile(cellPath);
  configs.fidelity = LoadJsonFile(fidelityPath);
  return configs;
}

// ---------------------------------------------------------------------------
// Structural validation (always runs; accepts the T01 skeleton)
// ---------------------------------------------------------------------------

void ConfigLoader::ValidateRobot(const nlohmann::json& robot) {
  const std::string file = "robot.json";
  RequireTopLevel(robot, file);
  if (IntOr(robot, "robot.dof", -1) != 6) {
    Fail(file, "robot.dof", "robot.dof must be 6 (decision D1)");
  }

  const nlohmann::json* source = FindPath(robot, "robot.kinematics_source");
  if (source != nullptr && source->is_string()) {
    const std::string value = source->get<std::string>();
    if (value != kTodoConfirm && value != "dh" && value != "urdf") {
      Fail(file, "robot.kinematics_source",
           "kinematics_source must be 'dh' or 'urdf'");
    }
    if (value == "dh") {
      const nlohmann::json* dh = FindPath(robot, "dh_parameters");
      if (dh == nullptr || !dh->is_array() || dh->size() != 6) {
        Fail(file, "dh_parameters", "dh source requires exactly 6 DH rows");
      }
      const nlohmann::json* urdfPath = FindPath(robot, "urdf_reference.path");
      if (urdfPath != nullptr && !urdfPath->is_null()) {
        Fail(file, "urdf_reference.path",
             "dh and urdf sources are mutually exclusive");
      }
    } else if (value == "urdf") {
      const nlohmann::json* urdfPath = FindPath(robot, "urdf_reference.path");
      if (!IsStringValue(urdfPath)) {
        Fail(file, "urdf_reference.path",
             "urdf source requires a non-placeholder URDF path");
      }
      const nlohmann::json* dh = FindPath(robot, "dh_parameters");
      if (dh != nullptr && !dh->is_null()) {
        Fail(file, "dh_parameters",
             "dh and urdf sources are mutually exclusive");
      }
    }
  }

  const nlohmann::json* joints = FindPath(robot, "joints");
  if (joints == nullptr || !joints->is_array() || joints->size() != 6) {
    Fail(file, "joints", "robot must declare exactly 6 joints (decision D1)");
  }
  for (std::size_t i = 0; i < 6; ++i) {
    const std::string base = "joints." + std::to_string(i);
    if (IntOr(robot, base + ".index", -1) != static_cast<int>(i)) {
      Fail(file, base + ".index", "joint indices must be 0..5 in order");
    }
    const nlohmann::json* lower = FindPath(robot, base + ".q_min_rad");
    const nlohmann::json* upper = FindPath(robot, base + ".q_max_rad");
    if (IsNumber(lower) && IsNumber(upper) &&
        lower->get<double>() >= upper->get<double>()) {
      Fail(file, base,
           "joint limit reversed: q_min_rad must be strictly < q_max_rad");
    }
    // T14: null is a legitimate placeholder (IsOptionalPlaceholder), but any
    // explicit motion limit must be finite and strictly positive.
    for (const char* limit : {"velocity_max_rad_s", "acceleration_max_rad_s2",
                              "jerk_max_rad_s3"}) {
      const nlohmann::json* value = FindPath(robot, base + "." + limit);
      if (value != nullptr && !value->is_null() &&
          (!IsNumber(value) || value->get<double>() <= 0.0)) {
        Fail(file, base + "." + limit, "motion limit must be finite and positive");
      }
    }
  }
  const nlohmann::json* assumptions =
      FindPath(robot, "simulation_assumptions.motion_limits");
  if (assumptions != nullptr && assumptions->is_object()) {
    for (const char* limit : {"velocity_max_rad_s", "acceleration_max_rad_s2",
                              "jerk_max_rad_s3"}) {
      const nlohmann::json* values = FindPath(*assumptions, limit);
      if (values == nullptr || !values->is_array()) continue;
      if (values->size() != 6) Fail(file, std::string("simulation_assumptions.motion_limits.") + limit,
                                    "motion limits must declare exactly 6 joints");
      for (std::size_t i = 0; i < values->size(); ++i) {
        if (!IsNumber(&(*values)[i]) || (*values)[i].get<double>() <= 0.0) {
          Fail(file, "simulation_assumptions.motion_limits." + std::string(limit) + "." +
                         std::to_string(i),
               "motion limit must be finite and positive");
        }
      }
    }
  }

  const nlohmann::json* quaternion =
      FindPath(robot, "flange_to_sensor.rotation_quat");
  if (quaternion != nullptr && quaternion->is_object()) {
    bool allNumbers = true;
    double normSq = 0.0;
    for (const char* component : {"qx", "qy", "qz", "qw"}) {
      const nlohmann::json* value = FindPath(*quaternion, component);
      if (!IsNumber(value)) {
        allNumbers = false;
        break;
      }
      normSq += value->get<double>() * value->get<double>();
    }
    if (allNumbers && !(normSq > 0.0) && std::isfinite(normSq)) {
      Fail(file, "flange_to_sensor.rotation_quat",
           "quaternion has zero norm and cannot be normalised");
    }
  }
}

void ConfigLoader::ValidateSensors(const nlohmann::json& sensors) {
  const std::string file = "sensors.json";
  RequireTopLevel(sensors, file);
  const nlohmann::json* active = FindPath(sensors, "active_sensor");
  if (active != nullptr && active->is_string()) {
    const std::string value = active->get<std::string>();
    if (value != kTodoConfirm && value != "area_structured_light" &&
        value != "multi_line_structured_light") {
      Fail(file, "active_sensor",
           "active_sensor must name one of the two supported sensors");
    }
  }

  for (const char* kind : {"area_structured_light", "multi_line_structured_light"}) {
    const std::string base = std::string("sensors.") + kind;
    const nlohmann::json* node = FindPath(sensors, base);
    if (node == nullptr || !node->is_object()) {
      Fail(file, base, "sensor definition missing");
    }
    const std::string expected = kind;
    if (StringOr(sensors, base + ".type", "") != expected) {
      Fail(file, base + ".type", "sensor type identifier is immutable");
    }
    const nlohmann::json* enabled = FindPath(sensors, base + ".enabled");
    if (enabled == nullptr || !enabled->is_boolean() || !enabled->get<bool>()) {
      Fail(file, base + ".enabled",
           "both structured-light sensors must stay enabled (decision D2)");
    }
    const nlohmann::json* near = FindPath(sensors, base + ".dof_min_mm");
    const nlohmann::json* far = FindPath(sensors, base + ".dof_max_mm");
    if (IsNumber(near) && IsNumber(far) &&
        near->get<double>() >= far->get<double>()) {
      Fail(file, base + ".dof_max_mm", "dof_max_mm must exceed dof_min_mm");
    }
    const nlohmann::json* accuracy = FindPath(sensors, base + ".accuracy_mm");
    if (IsNumber(accuracy) && !(accuracy->get<double>() > 0.0)) {
      Fail(file, base + ".accuracy_mm", "accuracy_mm must be positive");
    }
  }
}

void ConfigLoader::ValidateCell(const nlohmann::json& cell) {
  const std::string file = "cell.json";
  RequireTopLevel(cell, file);
  const nlohmann::json* deployment = FindPath(cell, "tracker.deployment");
  if (deployment == nullptr || !deployment->is_string()) {
    Fail(file, "tracker.deployment", "tracker.deployment is required");
  }
  const std::string deploymentValue = deployment->get<std::string>();
  if (deploymentValue != "fixed_stereo" && deploymentValue != "arm_mounted" &&
      deploymentValue != "multi_camera") {
    Fail(file, "tracker.deployment", "unknown tracker deployment mode");
  }

  const nlohmann::json* cameras = FindPath(cell, "tracker.cameras");
  if (cameras == nullptr || !cameras->is_array() || cameras->size() != 2) {
    Fail(file, "tracker.cameras",
         "fixed stereo tracker needs exactly 2 cameras (decision D4)");
  }
  for (std::size_t i = 0; i < cameras->size(); ++i) {
    const nlohmann::json* attached =
        FindPath((*cameras)[i], "attached_to_arm");
    if (attached == nullptr || !attached->is_boolean()) {
      Fail(file, "tracker.cameras." + std::to_string(i) + ".attached_to_arm",
           "attached_to_arm must be a boolean");
    }
    if (deploymentValue == "fixed_stereo" && attached->get<bool>()) {
      Fail(file, "tracker.cameras." + std::to_string(i) + ".attached_to_arm",
           "fixed_stereo cameras must not be arm-mounted");
    }
  }

  const nlohmann::json* ballCage = FindPath(cell, "ball_cage.enabled");
  if (ballCage == nullptr || !ballCage->is_boolean()) {
    Fail(file, "ball_cage.enabled", "ball_cage.enabled must be a boolean");
  }

  const nlohmann::json* dimensions =
      FindPath(cell, "scene.workpiece_dimensions_mm");
  if (dimensions != nullptr && !dimensions->is_null()) {
    if (!dimensions->is_object()) {
      Fail(file, "scene.workpiece_dimensions_mm", "must be an object");
    }
    for (const char* key : {"length_mm", "width_mm", "height_mm"}) {
      const nlohmann::json* value = FindPath(*dimensions, key);
      if (!IsNumber(value)) {
        Fail(file, std::string("scene.workpiece_dimensions_mm.") + key,
             "workpiece dimension must be a finite number");
      }
    }
    const double length = NumberOr(*dimensions, "length_mm", 0.0);
    const double width = NumberOr(*dimensions, "width_mm", 0.0);
    const double height = NumberOr(*dimensions, "height_mm", 0.0);
    if (length < 300.0 || length > 600.0 || width < 200.0 || width > 400.0 ||
        height < 100.0 || height > 300.0) {
      Fail(file, "scene.workpiece_dimensions_mm",
           "workpiece must stay in the 300~600 x 200~400 x 100~300 mm envelope");
    }
  }

  const nlohmann::json* tolerance =
      FindPath(cell, "scene.brep_triangulation_tolerance_mm");
  if (IsNumber(tolerance) &&
      !(tolerance->get<double>() > 0.0 && tolerance->get<double>() <= 1.0)) {
    Fail(file, "scene.brep_triangulation_tolerance_mm",
         "B-rep triangulation tolerance must be in (0, 1] mm");
  }
  const nlohmann::json* density =
      FindPath(cell, "scene.sampling_density_per_mm2");
  if (IsNumber(density) && !(density->get<double>() > 0.0)) {
    Fail(file, "scene.sampling_density_per_mm2", "sampling density must be positive");
  }
}

void ConfigLoader::ValidateFidelity(const nlohmann::json& fidelity) {
  const std::string file = "fidelity.json";
  RequireTopLevel(fidelity, file);
  const std::string defaultLevel = StringOr(fidelity, "default_level", "");
  if (defaultLevel != "low" && defaultLevel != "mid" && defaultLevel != "high") {
    Fail(file, "default_level", "default_level must be low | mid | high");
  }
  const nlohmann::json* levels = FindPath(fidelity, "levels");
  if (levels == nullptr || !levels->is_object()) {
    Fail(file, "levels", "fidelity levels object is required");
  }
  for (const char* tier : {"low", "mid", "high"}) {
    if (!levels->contains(tier) || !(*levels)[tier].is_object()) {
      Fail(file, std::string("levels.") + tier, "all three fidelity tiers are required");
    }
    for (const char* section :
         {"noise", "occlusion", "optical_degradation", "calibration_error"}) {
      if (!(*levels)[tier].contains(section) ||
          !(*levels)[tier][section].is_object()) {
        Fail(file, std::string("levels.") + tier + "." + section,
             "fidelity tier section missing");
      }
    }
    for (const char* key :
         {"tracker_n_min", "noncoplanarity_threshold", "coverage_tolerance"}) {
      if (!(*levels)[tier].contains(key)) {
        Fail(file, std::string("levels.") + tier + "." + key,
             "fidelity tier field missing");
      }
    }
    const nlohmann::json* rayCast = FindPath((*levels)[tier], "occlusion.ray_cast");
    if (rayCast == nullptr || !rayCast->is_boolean()) {
      Fail(file, std::string("levels.") + tier + ".occlusion.ray_cast",
           "occlusion.ray_cast must be a boolean in every tier");
    }
  }
}

void ConfigLoader::ValidateStructure(const LoadedConfigs& configs) {
  ValidateRobot(configs.robot);
  ValidateSensors(configs.sensors);
  ValidateCell(configs.cell);
  ValidateFidelity(configs.fidelity);
}

// ---------------------------------------------------------------------------
// Runtime readiness (placeholder detection)
// ---------------------------------------------------------------------------

void ConfigLoader::CollectPlaceholders(const nlohmann::json& node,
                                       const std::string& path,
                                       StringVec& out, int depth) {
  // Configuration files are external documents. A deeply nested value must
  // fail closed with a structured error rather than exhaust the call stack.
  if (depth > kMaxJsonDepth) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "configuration JSON nesting exceeds the maximum depth of " +
            std::to_string(kMaxJsonDepth),
        nlohmann::json{{"path", path}, {"max_depth", kMaxJsonDepth}});
  }
  if (node.is_null()) {
    out.push_back(path);
    return;
  }
  if (node.is_string() && node.get<std::string>() == kTodoConfirm) {
    out.push_back(path);
    return;
  }
  if (node.is_object()) {
    for (auto it = node.begin(); it != node.end(); ++it) {
      const std::string& key = it.key();
      if (!key.empty() && key[0] == '_') continue;  // documentation fields
      if (IsOptionalPlaceholder(key)) continue;
      std::string childPath;
      if (path.empty()) {
        childPath = key;
      } else {
        childPath.reserve(path.size() + 1 + key.size());
        childPath = path;
        childPath += '.';
        childPath += key;
      }
      CollectPlaceholders(it.value(), childPath, out, depth + 1);
    }
    return;
  }
  if (node.is_array()) {
    for (std::size_t i = 0; i < node.size(); ++i) {
      std::string childPath;
      childPath.reserve(path.size() + 1 + 20);
      childPath = path;
      childPath += '.';
      childPath += std::to_string(i);
      CollectPlaceholders(node[i], childPath, out, depth + 1);
    }
  }
}

void ConfigLoader::ValidateRuntimeReady(const LoadedConfigs& configs) {
  StringVec unresolved;
  CollectPlaceholders(configs.robot, "robot", unresolved);
  CollectPlaceholders(configs.sensors, "sensors", unresolved);
  CollectPlaceholders(configs.cell, "cell", unresolved);
  CollectPlaceholders(configs.fidelity, "fidelity", unresolved);
  if (!unresolved.empty()) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "configuration still contains " + std::to_string(unresolved.size()) +
            " unresolved placeholder(s); fill configs/*.json before planning",
        nlohmann::json{{"unresolved_fields", unresolved}});
  }
}

// ---------------------------------------------------------------------------
// Kernel parameter derivation
// ---------------------------------------------------------------------------

KernelConfig ConfigLoader::BuildKernelParams(const LoadedConfigs& configs,
                                             bool requireRuntimeReady) {
  KernelConfig params;
  StringVec unresolved;
  CollectPlaceholders(configs.robot, "robot", unresolved);
  CollectPlaceholders(configs.sensors, "sensors", unresolved);
  CollectPlaceholders(configs.cell, "cell", unresolved);
  CollectPlaceholders(configs.fidelity, "fidelity", unresolved);
  params.unresolvedFields = unresolved;

  if (requireRuntimeReady && !unresolved.empty()) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "configuration is not runtime-ready; " +
            std::to_string(unresolved.size()) + " placeholder(s) remain",
        nlohmann::json{{"unresolved_fields", unresolved}});
  }

  params.seed = static_cast<std::uint64_t>(
      IntOr(configs.cell, "seed", static_cast<int>(kDefaultSeed)));
  params.fidelityLevel = StringOr(configs.fidelity, "default_level", "mid");
  params.fidelity = ResolveFidelityProfile(configs.fidelity, params.fidelityLevel);
  params.effectiveThresholds = ResolveThresholds(params.fidelity);

  params.backend = "cpu";
  params.samplingDensityPerMm2 =
      NumberOr(configs.cell, "scene.sampling_density_per_mm2", 0.0);
  params.brepTriangulationToleranceMm = NumberOr(
      configs.cell, "scene.brep_triangulation_tolerance_mm", 0.02);

  const nlohmann::json* dimensions =
      FindPath(configs.cell, "scene.workpiece_dimensions_mm");
  if (dimensions != nullptr && dimensions->is_object()) {
    params.workpieceDimensionsMm =
        Vec3(NumberOr(*dimensions, "length_mm", 400.0),
             NumberOr(*dimensions, "width_mm", 300.0),
             NumberOr(*dimensions, "height_mm", 200.0));
  }

  params.trackerNMin = params.fidelity.trackerNMin;
  params.noncoplanarityThreshold =
      params.fidelity.noncoplanarityThreshold;
  params.coverageTolerance = params.fidelity.coverageTolerance;
  return params;
}

// ---------------------------------------------------------------------------
// Language-binding bridges
// ---------------------------------------------------------------------------

std::string ConfigLoader::LoadJsonFileAsText(const std::string& path) {
  return LoadJsonFile(path).dump();
}

void ConfigLoader::ValidateStructureFromText(const std::string& robotText,
                                             const std::string& sensorsText,
                                             const std::string& cellText,
                                             const std::string& fidelityText) {
  LoadedConfigs configs;
  configs.robot = ParseJson(robotText, "robot.json");
  configs.sensors = ParseJson(sensorsText, "sensors.json");
  configs.cell = ParseJson(cellText, "cell.json");
  configs.fidelity = ParseJson(fidelityText, "fidelity.json");
  ValidateStructure(configs);
}

void ConfigLoader::ValidateRuntimeReadyFromText(const std::string& robotText,
                                                const std::string& sensorsText,
                                                const std::string& cellText,
                                                const std::string& fidelityText) {
  LoadedConfigs configs;
  configs.robot = ParseJson(robotText, "robot.json");
  configs.sensors = ParseJson(sensorsText, "sensors.json");
  configs.cell = ParseJson(cellText, "cell.json");
  configs.fidelity = ParseJson(fidelityText, "fidelity.json");
  ValidateStructure(configs);
  ValidateRuntimeReady(configs);
}

KernelConfig ConfigLoader::BuildKernelParamsFromText(
    const std::string& robotText, const std::string& sensorsText,
    const std::string& cellText, const std::string& fidelityText,
    bool requireRuntimeReady) {
  LoadedConfigs configs;
  configs.robot = ParseJson(robotText, "robot.json");
  configs.sensors = ParseJson(sensorsText, "sensors.json");
  configs.cell = ParseJson(cellText, "cell.json");
  configs.fidelity = ParseJson(fidelityText, "fidelity.json");
  ValidateStructure(configs);
  return BuildKernelParams(configs, requireRuntimeReady);
}

}  // namespace inspect_studio
