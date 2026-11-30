// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// T14 RL policy entity (design/08 v1.1 §A). Frozen PlannerPolicy methods stay
// in this new translation unit; Planner.cpp only keeps its original code.
// Identity baseline {gain=1, travel=0.01, 0, 0, 0} + epsilon=0 reproduces
// RuleBasedPolicy::decide bit for bit. Dead fields (visibility, collisionFree,
// budgetLeft) are never read by Score().
#ifndef INSPECT_RL_POLICY_H_
#define INSPECT_RL_POLICY_H_

#include "inspect/Planner.h"
#include "inspect/Types.h"

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace inspect_studio {

struct RlWeights {
  double gain = 1.0;           // weight of g_i / (1 + travel * t_i)
  double travel = 0.01;        // lambda in the denominator; must be >= 0
  double coverageDelta = 0.0;  // normalised marginal coverage
  double stepCost = 0.0;       // negative constant per step
  double bias = 0.0;
};

struct RlHyper {
  double epsilon = 0.0;           // 0 = greedy, consumes no RNG at all
  double gamma = 0.9;             // potential-based shaping discount
  std::uint32_t seed = 42;
  bool recordTransitions = false;
  /// Optional potential-based shaping F = gamma*Phi(s') - Phi(s),
  /// Phi(s) = -mean(coverageGap). Never affects decide().
  bool shaping = false;
};

class RlPolicy final : public PlannerPolicy {
 public:
  RlPolicy();
  RlPolicy(const RlWeights& weights, const RlHyper& hyper);
  /// JSON entry point for --policy-weights; invalid values raise CONFIG_INVALID.
  explicit RlPolicy(const std::string& weightsJson);

  PlannerState observe(const PlannerContext& ctx) override;
  PlannerAction decide(const PlannerState& s) override;
  double reward(const PlannerState& s, const PlannerAction& a,
                const PlannerState& sNext) override;
  /// Re-seeds the epsilon-greedy RNG so consecutive plan() runs on identical
  /// input produce identical station sequences.
  void ResetEpisode() override { rng_.seed(h_.seed); }

  const nlohmann::json& trace() const noexcept { return trace_; }
  std::string traceJson() const { return trace_.dump(); }
  void resetTrace() { trace_ = nlohmann::json::array(); }
  std::size_t traceSize() const noexcept { return trace_.size(); }
  std::string transitionsJson() const;
  void clearTransitions() { transitions_.clear(); }
  std::string weightsJson() const;
  RlWeights weights() const noexcept { return w_; }
  RlHyper hyper() const noexcept { return h_; }

  /// Four scoring features for one candidate, parsed from PlannerState::ToJson().
  /// Mirrors inspect_studio.policies.build_features (single training contract).
  static std::vector<double> FeatureVectorFromJson(const std::string& stateJson,
                                                   std::size_t candidateIndex = 0);

 private:
  double Score(const PlannerState& s, std::size_t index) const;
  double TotalGain(const PlannerState& s) const;

  RlWeights w_;
  RlHyper h_;
  std::mt19937 rng_;
  double lastTotalGain_ = 0.0;
  nlohmann::json trace_ = nlohmann::json::array();
  std::vector<RlTransitionRecord> transitions_;
};

/// Shared observe assembly, semantically identical to the original
/// RuleBasedPolicy::observe (Planner.cpp:349-381). Kept here so golden code does
/// not move; the parity test pins the two implementations together.
PlannerState BuildPlannerState(const PlannerContext& ctx);

}  // namespace inspect_studio

#endif  // INSPECT_RL_POLICY_H_
