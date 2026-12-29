// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// JSON configuration loading and validation (contract §7). Validation is
// deliberately two-tier: structural validation always runs on load and
// accepts the T01 skeleton, while runtime-readiness validation rejects any
// remaining `null` / "TODO_CONFIRM" placeholder immediately before planning.

#ifndef INSPECT_CONFIG_LOADER_H_
#define INSPECT_CONFIG_LOADER_H_

#include "inspect/Types.h"

#include <string>

namespace inspect_studio {

struct LoadedConfigs {
  nlohmann::json robot = nlohmann::json::object();
  nlohmann::json sensors = nlohmann::json::object();
  nlohmann::json cell = nlohmann::json::object();
  nlohmann::json fidelity = nlohmann::json::object();
};

/// Flattened kernel parameters derived from all four configuration files.
/// Only values the C++ kernel actually consumes are exposed here.
struct KernelConfig {
  std::uint64_t seed = kDefaultSeed;
  std::string backend = "cpu";
  std::string fidelityLevel = "mid";
  FidelityProfile fidelity;
  EffectiveThresholds effectiveThresholds;

  double samplingDensityPerMm2 = 0.0;
  double brepTriangulationToleranceMm = 0.02;
  Vec3 workpieceDimensionsMm = Vec3(400.0, 300.0, 200.0);

  int trackerNMin = 4;
  double noncoplanarityThreshold = 1.0;
  double coverageTolerance = 1e-6;

  /// Enumerates placeholder fields; empty means runtime-ready.
  StringVec unresolvedFields;
};

class ConfigLoader {
 public:
  // --- Parsing -------------------------------------------------------------
  static nlohmann::json ParseJson(const std::string& text,
                                  const std::string& sourceName = "json");
  static nlohmann::json LoadJsonFile(const std::string& path);

  static LoadedConfigs LoadAll(const std::string& robotPath,
                               const std::string& sensorsPath,
                               const std::string& cellPath,
                               const std::string& fidelityPath);

  // --- Validation ----------------------------------------------------------
  /// Always runs. Checks required top-level fields, fixed cardinalities,
  /// interval ordering, dh/urdf mutual exclusion, exactly-two stereo cameras
  /// and complete low/mid/high fidelity tier structure.
  static void ValidateStructure(const LoadedConfigs& configs);

  /// Runs only when planning is about to start. Collects every unresolved
  /// placeholder and throws CONFIG_INVALID listing them all.
  static void ValidateRuntimeReady(const LoadedConfigs& configs);

  // --- Derivation ----------------------------------------------------------
  /// The single fidelity/profile resolver used by all kernel entry points.
  static FidelityProfile ResolveFidelityProfile(
      const nlohmann::json& fidelity, const std::string& level);
  static KernelConfig BuildKernelParams(const LoadedConfigs& configs,
                                        bool requireRuntimeReady = false);

  // --- Language-binding bridges (JSON text in/out, no custom caster) -------
  static std::string LoadJsonFileAsText(const std::string& path);
  static void ValidateStructureFromText(const std::string& robotText,
                                        const std::string& sensorsText,
                                        const std::string& cellText,
                                        const std::string& fidelityText);
  static void ValidateRuntimeReadyFromText(const std::string& robotText,
                                           const std::string& sensorsText,
                                           const std::string& cellText,
                                           const std::string& fidelityText);
  static KernelConfig BuildKernelParamsFromText(
      const std::string& robotText, const std::string& sensorsText,
      const std::string& cellText, const std::string& fidelityText,
      bool requireRuntimeReady = false);

 private:
  static void ValidateRobot(const nlohmann::json& robot);
  static void ValidateSensors(const nlohmann::json& sensors);
  static void ValidateCell(const nlohmann::json& cell);
  static void ValidateFidelity(const nlohmann::json& fidelity);

  static void CollectPlaceholders(const nlohmann::json& node,
                                  const std::string& path,
                                  StringVec& out,
                                  int depth = 0);
};

}  // namespace inspect_studio

#endif  // INSPECT_CONFIG_LOADER_H_
