// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "inspect/RlPolicy.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
namespace inspect_studio {
namespace {
[[noreturn]] void Invalid(const std::string& field, const std::string& value) {
  throw InspectError(ErrorCode::kConfigInvalid, "invalid RL policy configuration: " + field,
                     nlohmann::json{{"field", field}, {"value", value}});
}
double NumberField(const nlohmann::json& j, const char* key, double fallback) {
  if (!j.contains(key)) return fallback;
  if (!j[key].is_number()) Invalid(std::string("policy.") + key, j[key].dump());
  return j[key].get<double>();
}
bool BoolField(const nlohmann::json& j, const char* key, bool fallback) {
  if (!j.contains(key)) return fallback;
  if (!j[key].is_boolean()) Invalid(std::string("policy.") + key, j[key].dump());
  return j[key].get<bool>();
}
DoubleVec NumbersFromJson(const nlohmann::json& j, const char* key) {
  DoubleVec out;
  if (!j.contains(key) || !j[key].is_array()) return out;
  for (const auto& item : j[key]) out.push_back(item.is_number() ? item.get<double>() : 0.0);
  return out;
}
// The four scoring features defined in design/08 v1.1 §A.4.2. Dead fields are
// deliberately absent: this function never sees visibility/collisionFree/budget.
std::vector<double> ComputeFeatures(const DoubleVec& gains, const DoubleVec& travels,
                                    double totalGain, std::size_t index, const RlWeights& w) {
  std::vector<double> f(4, 0.0);
  if (index >= gains.size()) return f;
  const double gain = gains[index];
  const double travel = index < travels.size() ? std::max(0.0, travels[index]) : 0.0;
  f[0] = gain / (1.0 + w.travel * travel);
  f[1] = std::clamp(gain / std::max(totalGain, 1e-12), 0.0, 1.0);
  f[2] = -1.0;
  f[3] = 1.0;
  return f;
}
double MeanGap(const DoubleVec& gaps) {
  if (gaps.empty()) return 0.0;
  double sum = 0.0;
  for (double gap : gaps) sum += gap;
  return sum / static_cast<double>(gaps.size());
}
}  // namespace

PlannerState BuildPlannerState(const PlannerContext& ctx) {
  // Field-for-field copy of the original RuleBasedPolicy::observe. The golden
  // tests pin this against the untouched implementation in Planner.cpp.
  PlannerState s;
  s.currentPose = ctx.currentPose;
  s.currentQ = ctx.currentQ;
  s.visibility = ctx.visibility;
  s.collisionFree = ctx.collisionFree;
  s.travelSoFarMm = ctx.travelSoFarMm;
  s.budgetLeft = ctx.budgetMm >= 0.0 ? std::max(0.0, ctx.budgetMm - ctx.travelSoFarMm)
                                     : std::numeric_limits<double>::infinity();
  s.stepIndex = ctx.stepIndex;
  if (ctx.coverage != nullptr) {
    const double progress = ctx.totalGain > 0.0
                                ? std::min(1.0, std::max(0.0, ctx.coveredGain / ctx.totalGain))
                                : 1.0;
    s.coverageGap.clear();
    s.coverageGap.reserve(ctx.coverage->perTargetCoverage.size());
    for (double value : ctx.coverage->perTargetCoverage) {
      const double achieved = std::min(1.0, std::max(0.0, value)) * progress;
      s.coverageGap.push_back(std::min(1.0, std::max(0.0, 1.0 - achieved)));
    }
  }
  s.remainingCandidateIndices = ctx.remainingCandidates;
  s.candidateGains = ctx.remainingGains;
  s.candidateTravelMm = ctx.remainingTravelMm;
  return s;
}

RlPolicy::RlPolicy() : RlPolicy(RlWeights(), RlHyper()) {}
RlPolicy::RlPolicy(const RlWeights& w, const RlHyper& h)
    : w_(w), h_(h), rng_(h_.seed) {
  for (double v : {w_.gain, w_.travel, w_.coverageDelta, w_.stepCost, w_.bias})
    if (!std::isfinite(v)) Invalid("policy.weights", std::to_string(v));
  if (w_.travel < 0.0) Invalid("policy.travel", std::to_string(w_.travel));
  if (!std::isfinite(h_.epsilon) || h_.epsilon < 0.0 || h_.epsilon > 1.0)
    Invalid("policy.epsilon", std::to_string(h_.epsilon));
  if (!std::isfinite(h_.gamma) || h_.gamma <= 0.0)
    Invalid("policy.gamma", std::to_string(h_.gamma));
}
RlPolicy::RlPolicy(const std::string& weightsJson) : RlPolicy() {
  nlohmann::json j;
  try { j = nlohmann::json::parse(weightsJson); }
  catch (const std::exception&) { Invalid("policy.weights_json", "not valid JSON"); }
  if (!j.is_object()) Invalid("policy.weights_json", j.dump());
  w_ = RlWeights{NumberField(j, "gain", w_.gain), NumberField(j, "travel", w_.travel),
                 NumberField(j, "coverageDelta", w_.coverageDelta),
                 NumberField(j, "stepCost", w_.stepCost), NumberField(j, "bias", w_.bias)};
  RlHyper h = h_;
  h.epsilon = NumberField(j, "epsilon", h.epsilon);
  h.gamma = NumberField(j, "gamma", h.gamma);
  h.recordTransitions = BoolField(j, "record_transitions", h.recordTransitions);
  h.shaping = BoolField(j, "shaping", h.shaping);
  if (j.contains("seed")) {
    if (!j["seed"].is_number_integer() || j["seed"].get<std::int64_t>() < 0)
      Invalid("policy.seed", j["seed"].dump());
    h.seed = static_cast<std::uint32_t>(j["seed"].get<std::uint64_t>());
  }
  *this = RlPolicy(w_, h);
}
PlannerState RlPolicy::observe(const PlannerContext& ctx) {
  lastTotalGain_ = ctx.totalGain;
  return BuildPlannerState(ctx);
}
double RlPolicy::TotalGain(const PlannerState& s) const {
  if (lastTotalGain_ > 0.0) return lastTotalGain_;
  double sum = 0.0;
  for (double gain : s.candidateGains) sum += gain;
  return sum;
}
double RlPolicy::Score(const PlannerState& s, std::size_t index) const {
  const std::vector<double> f =
      ComputeFeatures(s.candidateGains, s.candidateTravelMm, TotalGain(s), index, w_);
  return w_.gain * f[0] + w_.coverageDelta * f[1] + w_.stepCost * f[2] + w_.bias * f[3];
}
PlannerAction RlPolicy::decide(const PlannerState& s) {
  PlannerAction action;
  const std::size_t n = s.remainingCandidateIndices.size();
  if (n == 0) return action;
  std::size_t chosen = n;
  if (h_.epsilon > 0.0) {  // epsilon == 0 never touches the RNG
    std::uniform_real_distribution<double> draw(0.0, 1.0);
    if (draw(rng_) < h_.epsilon)
      chosen = std::uniform_int_distribution<std::size_t>(0, n - 1)(rng_);
  }
  if (chosen == n) {
    double best = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
      // `remainingCandidateIndices` and `candidateGains` are independent
      // readwrite bindings, so a Python-built PlannerState can be shorter than
      // the index list. `reward()` already guards this; `decide()` did not and
      // read past the vector.
      const double gain =
          i < s.candidateGains.size() ? s.candidateGains[i] : 0.0;
      if (!(gain > 0.0)) continue;  // Planner.cpp:389
      const double score = Score(s, i);
      if (score > best + 1e-12) { best = score; chosen = i; }  // Planner.cpp:396
    }
  }
  if (chosen < n) action.candidatePoseIndex = s.remainingCandidateIndices[chosen];
  return action;
}
double RlPolicy::reward(const PlannerState& s, const PlannerAction& a,
                        const PlannerState& sNext) {
  double gain = 0.0, travel = 0.0;
  for (std::size_t i = 0; i < s.remainingCandidateIndices.size(); ++i) {
    if (s.remainingCandidateIndices[i] != a.candidatePoseIndex) continue;
    gain = i < s.candidateGains.size() ? s.candidateGains[i] : 0.0;
    travel = i < s.candidateTravelMm.size() ? s.candidateTravelMm[i] : 0.0;
    break;
  }
  const double meanBefore = MeanGap(s.coverageGap);
  const double meanAfter = MeanGap(sNext.coverageGap);
  const double coverageBefore = s.coverageGap.empty() ? 0.0 : 1.0 - meanBefore;
  const double coverageAfter = sNext.coverageGap.empty() ? 0.0 : 1.0 - meanAfter;
  double value = a.candidatePoseIndex < 0
                     ? 0.0
                     : gain / (1.0 + w_.travel * std::max(0.0, travel));
  if (h_.shaping) value += h_.gamma * (-meanAfter) - (-meanBefore);  // F = gamma*Phi'-Phi
  nlohmann::json record;
  record["step_index"] = s.stepIndex;
  record["candidate_pose_index"] = a.candidatePoseIndex;
  record["gain"] = gain;
  record["travel_mm"] = travel;
  record["coverage_before"] = coverageBefore;
  record["coverage_after"] = coverageAfter;
  record["coverage_delta"] = coverageAfter - coverageBefore;
  record["reward"] = value;
  trace_.push_back(std::move(record));
  if (h_.recordTransitions) {
    RlTransitionRecord transition;
    transition.state = s.ToJson();
    transition.action = a.ToJson();
    transition.reward = value;
    transition.nextState = sNext.ToJson();
    transitions_.push_back(std::move(transition));
  }
  return value;
}
std::string RlPolicy::transitionsJson() const {
  nlohmann::json out = nlohmann::json::array();
  for (const RlTransitionRecord& record : transitions_) out.push_back(record.Serialize());
  return out.dump();
}
std::string RlPolicy::weightsJson() const {
  return nlohmann::json{{"gain", w_.gain}, {"travel", w_.travel},
                        {"coverageDelta", w_.coverageDelta}, {"stepCost", w_.stepCost},
                        {"bias", w_.bias}, {"epsilon", h_.epsilon}, {"gamma", h_.gamma},
                        {"seed", h_.seed}, {"record_transitions", h_.recordTransitions},
                        {"shaping", h_.shaping}}
      .dump();
}
std::vector<double> RlPolicy::FeatureVectorFromJson(const std::string& stateJson,
                                                    std::size_t candidateIndex) {
  nlohmann::json j = nlohmann::json::parse(stateJson);
  const DoubleVec gains = NumbersFromJson(j, "candidate_gains");
  double total = 0.0;
  for (double gain : gains) total += gain;
  return ComputeFeatures(gains, NumbersFromJson(j, "candidate_travel_mm"),
                         total, candidateIndex, RlWeights());
}
}  // namespace inspect_studio
