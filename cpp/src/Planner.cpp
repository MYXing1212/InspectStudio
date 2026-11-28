// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// T04-2a sequential station planner implementation. See inspect/Planner.h for
// the layered structure (L1 station selection / L2 ordering / L3 segment path)
// and for the two documented deviations from docs/design/03.

#include "inspect/Planner.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace inspect_studio {
namespace {

/// Exact-ordering cutoff mandated by design 03 §1 L2 ("n <= 10 uses Held-Karp").
constexpr std::size_t kExactOrderingLimit = 10;

/// Hard cap for Held-Karp when called directly (2^15 * 15 doubles ≈ 4 MiB).
/// The "auto" dispatch never exceeds kExactOrderingLimit.
constexpr std::size_t kHeldKarpHardLimit = 15;

/// Bisection refinement budget for the first blocked interpolation parameter.
constexpr int kBisectionIterations = 24;
constexpr double kBisectionTolerance = 1e-4;

/// Upper bound on interpolation samples per segment. A 6-axis move of pi rad at
/// the default 0.05 rad step needs 63 samples, so this only protects against a
/// pathological jointSampleStepRad.
constexpr int kMaxSamplesPerSegment = 20000;

/// Residual acceptance for a station IK solution. The solver tolerance
/// (IkSettings::toleranceMm, 1e-7 mm) is far tighter, so a converged solution
/// always passes; this check exists to reject a solution that converged to a
/// *different* pose (the residual then is millimetres, not micrometres).
constexpr double kIkPositionToleranceMm = 1e-3;
constexpr double kIkOrientationToleranceRad = 1e-3;

/// Deterministic fallback seed used when the warm start fails. Not tuned to any
/// robot: it is only a different basin for the damped least-squares solver.
constexpr double kFallbackSeedValues[6] = {0.3, -0.3, 0.3, 0.0, 0.3, 0.0};

std::string FormatCollisionProbe(double t, const CollisionHit& hit) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(6);
  out << "t=" << t << " link=" << hit.linkIndex << " mesh=" << hit.meshIndex
      << " triangle=" << hit.triangleIndex << " min_distance_mm=";
  if (std::isfinite(hit.minDistanceMm)) {
    out << hit.minDistanceMm;
  } else {
    out << "inf";
  }
  return out.str();
}

}  // namespace

// ---------------------------------------------------------------------------
// L2 station ordering
// ---------------------------------------------------------------------------

double StationPathLength(const std::vector<Vec3>& stations, const IntVec& order) {
  double total = 0.0;
  for (std::size_t i = 1; i < order.size(); ++i) {
    const std::size_t previous = static_cast<std::size_t>(order[i - 1]);
    const std::size_t current = static_cast<std::size_t>(order[i]);
    total += (stations[current] - stations[previous]).norm();
  }
  return total;
}

StationOrdering OrderStationsNearestNeighbor2Opt(
    const std::vector<Vec3>& stations) {
  StationOrdering result;
  result.method = "nearest_neighbor+2opt";
  const std::size_t count = stations.size();
  if (count == 0) return result;

  // --- Nearest-neighbour construction from station 0 (deterministic) ------
  IntVec order;
  order.reserve(count);
  std::vector<char> used(count, 0);
  order.push_back(0);
  used[0] = 1;
  while (order.size() < count) {
    const std::size_t current = static_cast<std::size_t>(order.back());
    int best = -1;
    double bestDistance = std::numeric_limits<double>::infinity();
    for (std::size_t j = 0; j < count; ++j) {
      if (used[j] != 0) continue;
      const double distance = (stations[j] - stations[current]).norm();
      // Strict comparison: ties keep the smaller index -> reproducible.
      if (distance < bestDistance - 1e-12) {
        bestDistance = distance;
        best = static_cast<int>(j);
      }
    }
    if (best < 0) break;  // Defensive: cannot happen with finite coordinates.
    order.push_back(best);
    used[static_cast<std::size_t>(best)] = 1;
  }

  double length = StationPathLength(stations, order);

  // --- 2-opt on the open path --------------------------------------------
  // First-improvement scan in a fixed (i, k) order with strict acceptance.
  // The objective is recomputed from scratch per candidate move: O(n) per move
  // is cheaper than getting an incremental delta wrong, and n is small here.
  bool improved = true;
  int pass = 0;
  constexpr int kMaxPasses = 200;
  while (improved && pass < kMaxPasses) {
    improved = false;
    ++pass;
    for (std::size_t i = 0; i + 1 < order.size(); ++i) {
      for (std::size_t k = i + 1; k < order.size(); ++k) {
        IntVec candidate = order;
        std::reverse(candidate.begin() + static_cast<std::ptrdiff_t>(i),
                     candidate.begin() + static_cast<std::ptrdiff_t>(k) + 1);
        const double candidateLength = StationPathLength(stations, candidate);
        if (candidateLength < length - 1e-12) {
          order = candidate;
          length = candidateLength;
          improved = true;
        }
      }
    }
  }

  result.order = order;
  result.travelMm = length;
  return result;
}

StationOrdering OrderStationsHeldKarp(const std::vector<Vec3>& stations) {
  StationOrdering result;
  result.method = "held_karp";
  const std::size_t count = stations.size();
  if (count == 0) return result;
  if (count > kHeldKarpHardLimit) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "Held-Karp ordering is limited to " +
            std::to_string(kHeldKarpHardLimit) + " stations; use \"auto\"",
        nlohmann::json{{"field", "station_count"},
                       {"value", count},
                       {"limit", kHeldKarpHardLimit}});
  }

  const int n = static_cast<int>(count);
  const std::size_t maskCount = std::size_t(1) << n;
  const double kInfinity = std::numeric_limits<double>::infinity();
  std::vector<double> dp(maskCount * count, kInfinity);
  std::vector<int> parent(maskCount * count, -1);

  for (int j = 0; j < n; ++j) {
    dp[(std::size_t(1) << j) * count + static_cast<std::size_t>(j)] = 0.0;
  }
  for (std::size_t mask = 1; mask < maskCount; ++mask) {
    for (int j = 0; j < n; ++j) {
      if ((mask & (std::size_t(1) << j)) == 0) continue;
      const double base = dp[mask * count + static_cast<std::size_t>(j)];
      if (!std::isfinite(base)) continue;
      for (int k = 0; k < n; ++k) {
        if ((mask & (std::size_t(1) << k)) != 0) continue;
        const std::size_t nextMask = mask | (std::size_t(1) << k);
        const double candidate =
            base + (stations[static_cast<std::size_t>(j)] -
                    stations[static_cast<std::size_t>(k)])
                       .norm();
        double& slot = dp[nextMask * count + static_cast<std::size_t>(k)];
        // Strict improvement only: equal-cost predecessors keep the smaller
        // index, so the reconstruction is reproducible.
        if (candidate < slot - 1e-12) {
          slot = candidate;
          parent[nextMask * count + static_cast<std::size_t>(k)] = j;
        }
      }
    }
  }

  const std::size_t fullMask = maskCount - 1;
  int bestLast = -1;
  double best = kInfinity;
  for (int j = 0; j < n; ++j) {
    const double value = dp[fullMask * count + static_cast<std::size_t>(j)];
    if (value < best - 1e-12) {
      best = value;
      bestLast = j;
    }
  }
  if (bestLast < 0) {
    throw InspectError(ErrorCode::kInternal,
                       "Held-Karp failed to produce an open path");
  }

  IntVec reversed;
  std::size_t mask = fullMask;
  int node = bestLast;
  while (node >= 0) {
    reversed.push_back(node);
    const int previous = parent[mask * count + static_cast<std::size_t>(node)];
    mask ^= (std::size_t(1) << node);
    node = previous;
  }
  result.order.assign(reversed.rbegin(), reversed.rend());
  result.travelMm = best;
  return result;
}

StationOrdering OrderStations(const std::vector<Vec3>& stations,
                              const std::string& method,
                              std::size_t exactOrderingLimit) {
  if (method == "held_karp") return OrderStationsHeldKarp(stations);
  if (method == "nearest_neighbor+2opt") {
    return OrderStationsNearestNeighbor2Opt(stations);
  }
  if (method == "auto") {
    if (stations.size() <= exactOrderingLimit) {
      return OrderStationsHeldKarp(stations);
    }
    return OrderStationsNearestNeighbor2Opt(stations);
  }
  throw InspectError(
      ErrorCode::kConfigInvalid, "Unknown station ordering method: " + method,
      nlohmann::json{{"field", "ordering_method"},
                     {"value", method},
                     {"allowed", {"auto", "held_karp",
                                  "nearest_neighbor+2opt"}}});
}

// ---------------------------------------------------------------------------
// RuleBasedPolicy
// ---------------------------------------------------------------------------

RuleBasedPolicy::RuleBasedPolicy(double travelPenalty) {
  setTravelPenalty(travelPenalty);
}

void RuleBasedPolicy::setTravelPenalty(double travelPenalty) {
  if (!std::isfinite(travelPenalty) || travelPenalty < 0.0) {
    throw InspectError(ErrorCode::kConfigInvalid,
                       "travel penalty must be finite and non-negative",
                       nlohmann::json{{"field", "policy.travel_penalty"},
                                      {"value", travelPenalty}});
  }
  travelPenalty_ = travelPenalty;
}

PlannerState RuleBasedPolicy::observe(const PlannerContext& ctx) {
  PlannerState state;
  state.currentPose = ctx.currentPose;
  state.currentQ = ctx.currentQ;
  state.visibility = ctx.visibility;
  state.collisionFree = ctx.collisionFree;
  state.travelSoFarMm = ctx.travelSoFarMm;
  state.budgetLeft =
      ctx.budgetMm >= 0.0
          ? std::max(0.0, ctx.budgetMm - ctx.travelSoFarMm)
          : std::numeric_limits<double>::infinity();
  state.stepIndex = ctx.stepIndex;
  if (ctx.coverage != nullptr) {
    // Per-target gaps are scaled by the global progress ratio: the report has no
    // per-station/per-target breakdown, so a proportional split is the only
    // reconstruction available without re-running the evaluator (which design
    // 03 §1 forbids: L1 station selection is not recomputed here).
    const double progress =
        ctx.totalGain > 0.0
            ? std::min(1.0, std::max(0.0, ctx.coveredGain / ctx.totalGain))
            : 1.0;
    state.coverageGap.clear();
    state.coverageGap.reserve(ctx.coverage->perTargetCoverage.size());
    for (double value : ctx.coverage->perTargetCoverage) {
      const double achieved = std::min(1.0, std::max(0.0, value)) * progress;
      state.coverageGap.push_back(std::min(1.0, std::max(0.0, 1.0 - achieved)));
    }
  }
  state.remainingCandidateIndices = ctx.remainingCandidates;
  state.candidateGains = ctx.remainingGains;
  state.candidateTravelMm = ctx.remainingTravelMm;
  return state;
}

PlannerAction RuleBasedPolicy::decide(const PlannerState& s) {
  PlannerAction action;  // candidatePoseIndex == -1 -> "stop selecting"
  double bestScore = -std::numeric_limits<double>::infinity();
  std::size_t bestPosition = s.remainingCandidateIndices.size();
  for (std::size_t i = 0; i < s.remainingCandidateIndices.size(); ++i) {
    const double gain = i < s.candidateGains.size() ? s.candidateGains[i] : 0.0;
    if (!(gain > 0.0)) continue;
    const double travel =
        i < s.candidateTravelMm.size() ? s.candidateTravelMm[i] : 0.0;
    const double score =
        gain / (1.0 + travelPenalty_ * std::max(0.0, travel));
    // Strict improvement: ties keep the lower position, i.e. the smaller
    // candidate pose index (the remaining list is kept ascending).
    if (score > bestScore + 1e-12) {
      bestScore = score;
      bestPosition = i;
    }
  }
  if (bestPosition >= s.remainingCandidateIndices.size()) return action;
  action.candidatePoseIndex = s.remainingCandidateIndices[bestPosition];
  return action;
}

double RuleBasedPolicy::reward(const PlannerState& s, const PlannerAction& a,
                               const PlannerState& sNext) {
  double gain = 0.0;
  double travel = 0.0;
  for (std::size_t i = 0; i < s.remainingCandidateIndices.size(); ++i) {
    if (s.remainingCandidateIndices[i] != a.candidatePoseIndex) continue;
    gain = i < s.candidateGains.size() ? s.candidateGains[i] : 0.0;
    travel = i < s.candidateTravelMm.size() ? s.candidateTravelMm[i] : 0.0;
    break;
  }

  // Mean uncovered fraction is a monotone summary of the per-target gaps; the
  // reward only feeds the audit trace, never a decision.
  double gapBefore = 0.0;
  for (double gap : s.coverageGap) gapBefore += gap;
  double gapAfter = 0.0;
  for (double gap : sNext.coverageGap) gapAfter += gap;
  const double coverageBefore =
      s.coverageGap.empty()
          ? 0.0
          : 1.0 - gapBefore / static_cast<double>(s.coverageGap.size());
  const double coverageAfter =
      sNext.coverageGap.empty()
          ? 0.0
          : 1.0 - gapAfter / static_cast<double>(sNext.coverageGap.size());
  const double value =
      a.candidatePoseIndex < 0
          ? 0.0
          : gain / (1.0 + travelPenalty_ * std::max(0.0, travel));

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
  return value;
}

// ---------------------------------------------------------------------------
// Planner
// ---------------------------------------------------------------------------

Planner::Planner(const Scene& scene)
    : scene_(scene), checker_(std::make_unique<CollisionChecker>(scene)) {}

void Planner::setSettings(const PlannerSettings& settings) {
  if (!std::isfinite(settings.targetCoverage) ||
      settings.targetCoverage <= 0.0 || settings.targetCoverage > 1.0) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "PlannerSettings::targetCoverage must be finite and inside (0, 1]",
        nlohmann::json{{"field", "planner.target_coverage"},
                       {"value", settings.targetCoverage}});
  }
  if (!std::isfinite(settings.jointSampleStepRad) ||
      settings.jointSampleStepRad <= 0.0) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "PlannerSettings::jointSampleStepRad must be finite and positive",
        nlohmann::json{{"field", "planner.joint_sample_step_rad"},
                       {"value", settings.jointSampleStepRad}});
  }
  if (!IsValidCollisionMode(settings.sampleMode)) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "PlannerSettings::sampleMode is not a valid CollisionMode",
        nlohmann::json{{"field", "planner.sample_mode"},
                       {"mode", static_cast<int>(settings.sampleMode)},
                       {"allowed", {"fast", "balanced", "precise"}}});
  }
  if (!IsValidCollisionMode(settings.validateMode)) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "PlannerSettings::validateMode is not a valid CollisionMode",
        nlohmann::json{{"field", "planner.validate_mode"},
                       {"mode", static_cast<int>(settings.validateMode)},
                       {"allowed", {"fast", "balanced", "precise"}}});
  }
  // --- T04-2b L3 fallback settings (design 03 §3) -------------------------
  if (settings.rrtMaxIterations < 0) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "PlannerSettings::rrtMaxIterations must be non-negative",
        nlohmann::json{{"field", "planner.rrt_max_iterations"},
                       {"value", settings.rrtMaxIterations}});
  }
  if (!std::isfinite(settings.rrtStepRad) || settings.rrtStepRad <= 0.0) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "PlannerSettings::rrtStepRad must be finite and positive",
        nlohmann::json{{"field", "planner.rrt_step_rad"},
                       {"value", settings.rrtStepRad}});
  }
  if (!std::isfinite(settings.rrtGoalBias) || settings.rrtGoalBias < 0.0 ||
      settings.rrtGoalBias > 1.0) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "PlannerSettings::rrtGoalBias must be inside [0, 1]",
        nlohmann::json{{"field", "planner.rrt_goal_bias"},
                       {"value", settings.rrtGoalBias}});
  }
  if (!std::isfinite(settings.rrtConnectTolRad) ||
      settings.rrtConnectTolRad <= 0.0) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "PlannerSettings::rrtConnectTolRad must be finite and positive",
        nlohmann::json{{"field", "planner.rrt_connect_tol_rad"},
                       {"value", settings.rrtConnectTolRad}});
  }
  if (settings.shortcutIterations < 0) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "PlannerSettings::shortcutIterations must be non-negative",
        nlohmann::json{{"field", "planner.shortcut_iterations"},
                       {"value", settings.shortcutIterations}});
  }
  settings_ = settings;
}

void Planner::setKinematics(const KinematicChain& chain) {
  chain_ = chain;
  kinematicsSet_ = chain.dof() > 0;
}

void Planner::setCoverageReport(const CoverageReport& report) {
  report_ = report;
  coverageReportSet_ = true;
}

void Planner::setCollisionChecker(const CollisionChecker& checker) {
  checker_ = std::make_unique<CollisionChecker>(checker);
}

void Planner::setLinkRadiiMm(const DoubleVec& radiiMm) {
  checker_->setLinkRadii(radiiMm);
}

void Planner::setSafetyMarginMm(double safetyMarginMm) {
  if (!std::isfinite(safetyMarginMm) || safetyMarginMm < 0.0) {
    throw InspectError(ErrorCode::kConfigInvalid,
                       "safety margin must be finite and non-negative",
                       nlohmann::json{{"field", "collision.safety_margin_mm"},
                                      {"value", safetyMarginMm}});
  }
  checker_->setSafetyMarginMm(safetyMarginMm);
}

void Planner::setSensorOffsetMm(double sensorOffsetMm) {
  if (!std::isfinite(sensorOffsetMm) || sensorOffsetMm < 0.0) {
    throw InspectError(ErrorCode::kConfigInvalid,
                       "sensor offset must be finite and non-negative",
                       nlohmann::json{{"field", "planner.sensor_offset_mm"},
                                      {"value", sensorOffsetMm}});
  }
  sensorOffsetMm_ = sensorOffsetMm;
}

bool Planner::collisionConfigured() const noexcept {
  return checker_ != nullptr && checker_->linkRadiiSpecified();
}

std::size_t Planner::collisionBvhNodeCount() const noexcept {
  return checker_ != nullptr ? checker_->bvhNodeCount() : 0U;
}

std::size_t Planner::collisionTriangleCount() const noexcept {
  return checker_ != nullptr ? checker_->triangleCount() : 0U;
}

PlanTiming Planner::lastTiming() const { return timing_; }

bool Planner::SolveStationJoints(const Pose& pose, const VecXd& seed,
                                 int* solveCount, VecXd* qOut) const {
  const std::size_t dof = chain_.dof();
  if (dof == 0 || qOut == nullptr) return false;
  const Eigen::Index size = static_cast<Eigen::Index>(dof);

  VecXd fallback = VecXd::Zero(size);
  for (Eigen::Index i = 0; i < size && i < 6; ++i) {
    fallback[i] = kFallbackSeedValues[i];
  }

  std::array<VecXd, 3> seeds = {seed, VecXd::Zero(size), fallback};
  for (const VecXd& candidateSeed : seeds) {
    if (candidateSeed.size() != size) continue;
    if (solveCount != nullptr) ++(*solveCount);
    const std::optional<VecXd> solution =
        chain_.inverseKinematics(pose, candidateSeed);
    if (!solution.has_value()) continue;
    if (!chain_.withinLimits(*solution)) continue;
    const Pose achieved = chain_.forwardKinematics(*solution);
    if ((achieved.position - pose.position).norm() > kIkPositionToleranceMm) {
      continue;
    }
    if (achieved.orientation.angularDistance(pose.orientation) >
        kIkOrientationToleranceRad) {
      continue;
    }
    *qOut = *solution;
    return true;
  }
  return false;
}

CollisionHit Planner::QueryConfiguration(const VecXd& q, CollisionMode mode,
                                        PassKind pass) const {
  // Timing and pass attribution are recorded here, at the single point that
  // actually performs the work. This is the whole reason the counters are
  // trustworthy: there is exactly one place to update, so a query cannot be
  // issued without being counted, and the sample/validate split is bound to the
  // real call site rather than inferred from settings_.
  const auto fkStart = std::chrono::steady_clock::now();
  const std::vector<Isometry3d> frames = chain_.linkFrames(q);
  const std::vector<LinkCapsule> capsules =
      checker_->buildLinkCapsules(frames, sensorOffsetMm_);
  const auto fkEnd = std::chrono::steady_clock::now();
  timing_.fkCapsuleMs +=
      std::chrono::duration<double, std::milli>(fkEnd - fkStart).count();
  timing_.fkCapsuleCalls += 1;

  CollisionQuery query = checker_->makeQuery(capsules);
  query.mode = mode;
  const auto queryStart = std::chrono::steady_clock::now();
  const CollisionHit hit = checker_->query(query);
  const auto queryEnd = std::chrono::steady_clock::now();
  timing_.collisionQueryMs +=
      std::chrono::duration<double, std::milli>(queryEnd - queryStart).count();
  timing_.collisionQueryCalls += 1;

  const int modeIndex = static_cast<int>(mode);
  if (modeIndex >= 0 && modeIndex < 3) {
    timing_.queriesByMode[static_cast<std::size_t>(modeIndex)] += 1;
  }
  if (pass == PassKind::kSample) {
    timing_.samplePassQueries += 1;
  } else {
    timing_.validatePassQueries += 1;
  }
  return hit;
}

Planner::SegmentCheck Planner::CheckJointLineSegment(const VecXd& qFrom,
                                                     const VecXd& qTo,
                                                     int* queryCount) const {
  SegmentCheck result;
  const std::size_t dof = chain_.dof();
  if (qFrom.size() != qTo.size() ||
      static_cast<std::size_t>(qFrom.size()) != dof) {
    throw InspectError(
        ErrorCode::kInternal,
        "joint vector size mismatch while checking a trajectory segment",
        nlohmann::json{{"dof", dof}, {"from", qFrom.size()}, {"to", qTo.size()}});
  }
  if (!settings_.requireCollisionFree) {
    // Explicit opt-out: the caller asked for geometry-only planning.
    result.collisionFree = true;
    result.diagnostics.push_back("collision_check_disabled_by_settings");
    return result;
  }

  double span = 0.0;
  for (std::size_t i = 0; i < dof; ++i) {
    const Eigen::Index index = static_cast<Eigen::Index>(i);
    span = std::max(span, std::abs(qTo[index] - qFrom[index]));
  }
  int steps = static_cast<int>(std::ceil(span / settings_.jointSampleStepRad));
  steps = std::max(1, steps);
  steps = std::min(steps, kMaxSamplesPerSegment);

  const auto configurationAt = [&](double t) {
    VecXd q = VecXd::Zero(static_cast<Eigen::Index>(dof));
    for (std::size_t i = 0; i < dof; ++i) {
      const Eigen::Index index = static_cast<Eigen::Index>(i);
      q[index] = qFrom[index] + t * (qTo[index] - qFrom[index]);
    }
    return q;
  };
  const auto parameterAt = [&](int step) {
    return static_cast<double>(step) / static_cast<double>(steps);
  };

  // --- Sample pass at sampleMode (kFast by default) -----------------------
  int firstBlockedStep = -1;
  CollisionHit blockHit;
  for (int step = 1; step <= steps; ++step) {
    const CollisionHit hit =
        QueryConfiguration(configurationAt(parameterAt(step)),
                           settings_.sampleMode, PassKind::kSample);
    if (queryCount != nullptr) ++(*queryCount);
    if (hit.collided) {
      firstBlockedStep = step;
      blockHit = hit;
      break;
    }
  }

  if (firstBlockedStep >= 0) {
    // Adaptive bisection: narrow [t_free, t_blocked] down to 1e-4 so the
    // reported site is reproducible even if the sample grid changes.
    double lowT = parameterAt(firstBlockedStep - 1);
    double highT = parameterAt(firstBlockedStep);
    CollisionHit refined = blockHit;
    int iterations = 0;
    for (; iterations < kBisectionIterations &&
           (highT - lowT) > kBisectionTolerance;
         ++iterations) {
      const double midT = 0.5 * (lowT + highT);
      const CollisionHit hit =
          QueryConfiguration(configurationAt(midT), settings_.sampleMode,
                             PassKind::kSample);
      if (queryCount != nullptr) ++(*queryCount);
      if (hit.collided) {
        highT = midT;
        refined = hit;
      } else {
        lowT = midT;
      }
    }
    // kFast carries no provenance (see CollisionChecker.h: "no global minimum
    // resolution and no provenance"), so the blocking site is resolved once at
    // validateMode to fill link/mesh/triangle into the diagnostics. One extra
    // query per blocked segment is negligible and it is what makes the failure
    // actionable instead of just "something collided".
    CollisionHit exact =
        QueryConfiguration(configurationAt(highT), settings_.validateMode,
                           PassKind::kValidate);
    if (queryCount != nullptr) ++(*queryCount);
    if (!exact.collided) exact = refined;

    result.collisionFree = false;
    result.requiresRrtFallback = true;  // L3 fallback belongs to T04-2b
    result.diagnostics.push_back("segment_blocked " +
                                 FormatCollisionProbe(highT, exact));
    std::ostringstream bisection;
    bisection << std::fixed << std::setprecision(6)
              << "bisection t_free=" << lowT << " t_blocked=" << highT
              << " iterations=" << iterations
              << " samples=" << steps
              << " sample_mode=" << CollisionModeToString(settings_.sampleMode);
    result.diagnostics.push_back(bisection.str());
    return result;
  }

  // --- Terminal validation pass at validateMode (kPrecise by default) -----
  // Only segments that survived the sample pass reach this loop, and the loop
  // runs once per sample (not per candidate triangle), so the extra cost stays
  // bounded: design 03 §4 measures ~0.08-0.35 ms per query on 1.2k-19k triangle
  // workpieces, i.e. a few milliseconds for a typical station-to-station move.
  // Skipped when both modes coincide.
  if (settings_.validateMode != settings_.sampleMode) {
    for (int step = 1; step <= steps; ++step) {
      const double t = parameterAt(step);
      const CollisionHit hit =
          QueryConfiguration(configurationAt(t), settings_.validateMode,
                             PassKind::kValidate);
      if (queryCount != nullptr) ++(*queryCount);
      if (hit.collided) {
        // A coarse tier missed something the exact tier catches: never let the
        // segment through, but record the disagreement for triage.
        result.collisionFree = false;
        result.requiresRrtFallback = true;
        result.diagnostics.push_back(
            std::string("precise_recheck_collision ") +
            FormatCollisionProbe(t, hit) + " sample_mode=" +
            std::string(CollisionModeToString(settings_.sampleMode)));
        return result;
      }
    }
  }

  result.collisionFree = true;
  return result;
}

// ---------------------------------------------------------------------------
// L3 fallback: straight-edge sampling, deterministic bidirectional RRT-Connect,
// deterministic shortcut smoothing (design 03 §3 items 1-7).
// ---------------------------------------------------------------------------

double Planner::JointInfinityNorm(const VecXd& a, const VecXd& b) {
  double worst = 0.0;
  const Eigen::Index count = std::min(a.size(), b.size());
  for (Eigen::Index i = 0; i < count; ++i) {
    worst = std::max(worst, std::abs(a[i] - b[i]));
  }
  return worst;
}

bool Planner::StraightLineCollisionFree(const VecXd& qA, const VecXd& qB,
                                        CollisionMode mode,
                                        PassKind pass) const {
  if (!settings_.requireCollisionFree) return true;
  const std::size_t dof = chain_.dof();
  if (qA.size() != qB.size() ||
      static_cast<std::size_t>(qA.size()) != dof) {
    throw InspectError(
        ErrorCode::kInternal,
        "joint vector size mismatch while checking an RRT edge",
        nlohmann::json{{"dof", dof}, {"from", qA.size()}, {"to", qB.size()}});
  }
  double span = 0.0;
  for (std::size_t i = 0; i < dof; ++i) {
    const Eigen::Index index = static_cast<Eigen::Index>(i);
    span = std::max(span, std::abs(qB[index] - qA[index]));
  }
  int steps = static_cast<int>(std::ceil(span / settings_.jointSampleStepRad));
  steps = std::max(1, steps);
  steps = std::min(steps, kMaxSamplesPerSegment);
  for (int step = 1; step <= steps; ++step) {
    const double t =
        static_cast<double>(step) / static_cast<double>(steps);
    VecXd q = VecXd::Zero(static_cast<Eigen::Index>(dof));
    for (std::size_t i = 0; i < dof; ++i) {
      const Eigen::Index index = static_cast<Eigen::Index>(i);
      q[index] = qA[index] + t * (qB[index] - qA[index]);
    }
    if (QueryConfiguration(q, mode, pass).collided) return false;
  }
  return true;
}

bool Planner::ValidateJointPath(const std::vector<VecXd>& path,
                                CollisionMode mode, PassKind pass) const {
  if (path.size() < 2) return true;
  for (std::size_t i = 1; i < path.size(); ++i) {
    if (!StraightLineCollisionFree(path[i - 1], path[i], mode, pass)) {
      return false;
    }
  }
  return true;
}

std::vector<VecXd> Planner::PlanRrtConnect(const VecXd& qStart,
                                           const VecXd& qGoal,
                                           std::uint32_t seed,
                                           int* iterations) const {
  std::vector<VecXd> result;
  const std::size_t dof = chain_.dof();
  if (dof == 0 || qStart.size() != qGoal.size() ||
      static_cast<std::size_t>(qStart.size()) != dof) {
    return result;
  }

  // Determinism: a per-segment std::mt19937 seeded by the caller's derived seed.
  // No global rand(), no address/time dependence.
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> unit(0.0, 1.0);

  // Joint limits: sample uniformly inside [qMin, qMax] per axis, so every random
  // configuration is in-limits by construction. This avoids "clamp after
  // sampling", which would pile probability mass onto the box boundary.
  const std::vector<ChainJoint>& joints = chain_.joints();
  constexpr double kPi = 3.14159265358979323846;
  std::vector<double> lower(dof, -kPi);
  std::vector<double> upper(dof, kPi);
  for (std::size_t i = 0; i < dof; ++i) {
    const double lo = joints[i].qMin;
    const double hi = joints[i].qMax;
    if (std::isfinite(lo) && std::isfinite(hi) && hi > lo) {
      lower[i] = lo;
      upper[i] = hi;
    }
  }
  const auto sampleUniform = [&]() {
    VecXd q = VecXd::Zero(static_cast<Eigen::Index>(dof));
    for (std::size_t i = 0; i < dof; ++i) {
      const Eigen::Index index = static_cast<Eigen::Index>(i);
      q[index] = lower[i] + unit(rng) * (upper[i] - lower[i]);
    }
    return q;
  };

  struct Node {
    VecXd q;
    int parent = -1;
  };
  std::vector<Node> treeA;
  std::vector<Node> treeB;
  treeA.push_back(Node{qStart, -1});
  treeB.push_back(Node{qGoal, -1});
  bool aIsStart = true;

  const auto nearest = [&](const std::vector<Node>& tree,
                           const VecXd& q) -> int {
    int best = 0;
    double bestDistance = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < tree.size(); ++i) {
      const double distance = (tree[i].q - q).squaredNorm();
      // Strict comparison: ties keep the lower index -> reproducible.
      if (distance < bestDistance) {
        bestDistance = distance;
        best = static_cast<int>(i);
      }
    }
    return best;
  };

  // One extension step toward qTarget, capped at rrtStepRad in infinity norm.
  // Returns the new node index, or -1 when trapped (no progress / collision).
  const auto extend = [&](std::vector<Node>& tree,
                          const VecXd& qTarget) -> int {
    const int nearIndex = nearest(tree, qTarget);
    const VecXd& qNear = tree[static_cast<std::size_t>(nearIndex)].q;
    const double distance = JointInfinityNorm(qNear, qTarget);
    if (distance < 1e-12) return -1;  // already there; no progress
    VecXd qNew = VecXd::Zero(static_cast<Eigen::Index>(dof));
    if (distance <= settings_.rrtStepRad) {
      qNew = qTarget;
    } else {
      const double scale = settings_.rrtStepRad / distance;
      qNew = qNear + scale * (qTarget - qNear);
    }
    // Interpolating between two in-box configurations cannot leave the box; this
    // is a defensive guard only.
    if (!chain_.withinLimits(qNew)) return -1;
    if (!StraightLineCollisionFree(qNear, qNew, settings_.sampleMode,
                                   PassKind::kSample)) {
      return -1;
    }
    tree.push_back(Node{qNew, nearIndex});
    return static_cast<int>(tree.size()) - 1;
  };

  // Grow `tree` toward qTarget until blocked or within the connect tolerance.
  const auto connect = [&](std::vector<Node>& tree,
                           const VecXd& qTarget) -> int {
    const int initial = nearest(tree, qTarget);
    if (JointInfinityNorm(tree[static_cast<std::size_t>(initial)].q, qTarget) <=
        settings_.rrtConnectTolRad) {
      return initial;
    }
    while (true) {
      const int index = extend(tree, qTarget);
      if (index < 0) return -1;
      if (JointInfinityNorm(tree[static_cast<std::size_t>(index)].q, qTarget) <=
          settings_.rrtConnectTolRad) {
        return index;
      }
    }
  };

  const int budget = std::max(0, settings_.rrtMaxIterations);
  for (int iteration = 0; iteration < budget; ++iteration) {
    if (iterations != nullptr) ++(*iterations);

    VecXd qRand;
    if (unit(rng) < settings_.rrtGoalBias) {
      // Bias toward the opposite tree's root, which is the far endpoint.
      qRand = aIsStart ? treeB.front().q : treeA.front().q;
    } else {
      qRand = sampleUniform();
    }

    const int indexA = extend(treeA, qRand);
    if (indexA >= 0) {
      const int indexB = connect(treeB, treeA[static_cast<std::size_t>(indexA)].q);
      // Contract §3 item 5: connection tolerance and step are independent, and
      // the bridging straight edge must still be collision-sampled.
      if (indexB >= 0 &&
          StraightLineCollisionFree(treeB[static_cast<std::size_t>(indexB)].q,
                                    treeA[static_cast<std::size_t>(indexA)].q,
                                    settings_.sampleMode, PassKind::kSample)) {
        const std::vector<Node>& startTree = aIsStart ? treeA : treeB;
        const std::vector<Node>& goalTree = aIsStart ? treeB : treeA;
        const int startIndex = aIsStart ? indexA : indexB;
        const int goalIndex = aIsStart ? indexB : indexA;

        std::vector<VecXd> head;
        for (int i = startIndex; i >= 0;
             i = startTree[static_cast<std::size_t>(i)].parent) {
          head.push_back(startTree[static_cast<std::size_t>(i)].q);
        }
        std::reverse(head.begin(), head.end());
        std::vector<VecXd> tail;
        for (int i = goalIndex; i >= 0;
             i = goalTree[static_cast<std::size_t>(i)].parent) {
          tail.push_back(goalTree[static_cast<std::size_t>(i)].q);
        }
        result = std::move(head);
        result.insert(result.end(), tail.begin(), tail.end());
        return result;
      }
    }

    // Alternate which tree grows next (classic RRT-Connect).
    std::swap(treeA, treeB);
    aIsStart = !aIsStart;
  }
  return result;  // exhausted: caller records an explicit failure
}

std::vector<VecXd> Planner::ShortcutPath(const std::vector<VecXd>& path,
                                         std::uint32_t seed) const {
  if (path.size() < 3 || settings_.shortcutIterations <= 0) return path;

  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::vector<VecXd> current = path;

  for (int iteration = 0; iteration < settings_.shortcutIterations; ++iteration) {
    const int count = static_cast<int>(current.size());
    if (count < 3) break;
    const int i = std::min(count - 1, static_cast<int>(unit(rng) * count));
    const int j = std::min(count - 1, static_cast<int>(unit(rng) * count));
    if (i >= j) continue;
    // Candidate: drop the intermediate nodes and keep the direct edge i -> j.
    // Sample that edge before accepting; the caller re-validates the whole path
    // at validateMode afterwards (contract §3 item 6).
    if (!StraightLineCollisionFree(current[static_cast<std::size_t>(i)],
                                   current[static_cast<std::size_t>(j)],
                                   settings_.sampleMode, PassKind::kSample)) {
      continue;
    }
    std::vector<VecXd> candidate;
    candidate.reserve(current.size() - static_cast<std::size_t>(j - i));
    candidate.insert(candidate.end(), current.begin(),
                     current.begin() + static_cast<std::ptrdiff_t>(i) + 1);
    candidate.insert(candidate.end(),
                     current.begin() + static_cast<std::ptrdiff_t>(j),
                     current.end());
    current.swap(candidate);
  }
  return current;
}

Planner::Selection Planner::SelectStations(
    const std::vector<DetectionTarget>& targets, const PoseVec& poses,
    PlannerPolicy& policy, double totalWeight) const {
  Selection selection;

  // Candidate stations come from the T03 report (L1 is not recomputed). The
  // report lists them in greedy selection order; sort by pose index so the
  // remaining-set ordering (and therefore every tie-break) is reproducible.
  std::vector<Station> all;
  all.reserve(report_.selectedPoseIndices.size());
  for (std::size_t i = 0; i < report_.selectedPoseIndices.size(); ++i) {
    Station station;
    station.poseIndex = report_.selectedPoseIndices[i];
    station.gain = i < report_.perPoseGain.size() ? report_.perPoseGain[i] : 0.0;
    station.pose = poses[static_cast<std::size_t>(station.poseIndex)];
    all.push_back(station);
  }
  std::stable_sort(all.begin(), all.end(),
                   [](const Station& lhs, const Station& rhs) {
                     return lhs.poseIndex < rhs.poseIndex;
                   });
  // Defensive de-duplication (the greedy loop cannot emit duplicates, but a
  // hand-built report could).
  all.erase(std::unique(all.begin(), all.end(),
                        [](const Station& lhs, const Station& rhs) {
                          return lhs.poseIndex == rhs.poseIndex;
                        }),
            all.end());

  IntVec remaining(all.size());
  std::iota(remaining.begin(), remaining.end(), 0);
  IntVec visited;
  Pose currentPose;
  const VecXd currentQ =
      VecXd::Zero(static_cast<Eigen::Index>(chain_.dof()));
  double travelSoFarMm = 0.0;
  double coveredWeight = 0.0;
  double totalGain = 0.0;
  for (const Station& station : all) totalGain += station.gain;
  int stepIndex = 0;

  while (!remaining.empty() &&
         stepIndex <= static_cast<int>(all.size())) {
    PlannerContext context;
    context.targets = &targets;
    context.candidatePoses = &poses;
    context.coverage = &report_;
    context.currentPose = currentPose;
    context.currentQ = currentQ;
    context.travelSoFarMm = travelSoFarMm;
    context.coveredWeight = coveredWeight;
    context.totalWeight = totalWeight;
    context.globalCoverage = report_.globalCoverage;
    context.coveredGain = coveredWeight;
    context.totalGain = totalGain;
    context.budgetMm = -1.0;  // no budget in T04-2a
    context.stepIndex = stepIndex;
    context.collisionFree = true;  // station geometry is validated later (L3)
    context.visitedCandidates = visited;
    for (int position : remaining) {
      const Station& station = all[static_cast<std::size_t>(position)];
      context.remainingCandidates.push_back(station.poseIndex);
      context.remainingGains.push_back(station.gain);
      context.remainingTravelMm.push_back(
          visited.empty() ? station.pose.position.norm()
                          : (station.pose.position - currentPose.position).norm());
    }

    const PlannerState state = policy.observe(context);
    const PlannerAction action = policy.decide(state);
    if (action.candidatePoseIndex < 0) break;  // policy stops selecting

    int chosenPosition = -1;
    for (std::size_t i = 0; i < remaining.size(); ++i) {
      if (all[static_cast<std::size_t>(remaining[i])].poseIndex ==
          action.candidatePoseIndex) {
        chosenPosition = static_cast<int>(i);
        break;
      }
    }
    if (chosenPosition < 0) {
      // A policy returning anything but a remaining candidate violates the
      // frozen contract; report it instead of silently repairing the decision.
      throw InspectError(
          ErrorCode::kConfigInvalid,
          "PlannerPolicy::decide returned a candidate outside the remaining set",
          nlohmann::json{{"field", "PlannerPolicy.decide"},
                         {"candidate_pose_index", action.candidatePoseIndex},
                         {"remaining", context.remainingCandidates},
                         {"step_index", stepIndex}});
    }

    const Station& picked = all[static_cast<std::size_t>(
        remaining[static_cast<std::size_t>(chosenPosition)])];
    travelSoFarMm +=
        visited.empty() ? picked.pose.position.norm()
                        : (picked.pose.position - currentPose.position).norm();
    coveredWeight += picked.gain;
    currentPose = picked.pose;
    visited.push_back(picked.poseIndex);
    selection.stations.push_back(picked);
    selection.gainSum += picked.gain;
    remaining.erase(remaining.begin() + chosenPosition);

    // Reward is an audit hook (design 03 §3): it observes the transition but
    // never influences the decision.
    PlannerContext nextContext = context;
    nextContext.travelSoFarMm = travelSoFarMm;
    nextContext.coveredWeight = coveredWeight;
    nextContext.coveredGain = coveredWeight;
    nextContext.stepIndex = stepIndex + 1;
    nextContext.visitedCandidates = visited;
    nextContext.remainingCandidates.clear();
    nextContext.remainingGains.clear();
    nextContext.remainingTravelMm.clear();
    for (int position : remaining) {
      const Station& station = all[static_cast<std::size_t>(position)];
      nextContext.remainingCandidates.push_back(station.poseIndex);
      nextContext.remainingGains.push_back(station.gain);
      nextContext.remainingTravelMm.push_back(
          (station.pose.position - currentPose.position).norm());
    }
    const PlannerState nextState = policy.observe(nextContext);
    static_cast<void>(policy.reward(state, action, nextState));

    ++stepIndex;
  }

  selection.policyStoppedEarly = !remaining.empty();

  // Compare the policy's choice with the report's station set.
  IntVec chosenIndices;
  chosenIndices.reserve(selection.stations.size());
  for (const Station& station : selection.stations) {
    chosenIndices.push_back(station.poseIndex);
  }
  std::sort(chosenIndices.begin(), chosenIndices.end());
  chosenIndices.erase(std::unique(chosenIndices.begin(), chosenIndices.end()),
                      chosenIndices.end());
  IntVec reportIndices = report_.selectedPoseIndices;
  std::sort(reportIndices.begin(), reportIndices.end());
  reportIndices.erase(std::unique(reportIndices.begin(), reportIndices.end()),
                      reportIndices.end());
  selection.sameSetAsReport = chosenIndices == reportIndices;
  // Design 03 §2 constraint 7: the report's globalCoverage is a proven lower
  // bound for this trajectory only when every report station is actually
  // visited (report set is a subset of the visited set). std::includes requires
  // both ranges sorted (they are) and treats an empty report as a subset of
  // anything, which is exactly the intended semantics.
  selection.reportSetIsSubset =
      std::includes(chosenIndices.begin(), chosenIndices.end(),
                    reportIndices.begin(), reportIndices.end());
  return selection;
}

Trajectory Planner::plan(const std::vector<DetectionTarget>& targets,
                         const PoseVec& poses, const Scene& scene,
                         PlannerPolicy& policy) {
  // Reset attribution counters for this run only (design 03 §3 item 8).
  timing_ = PlanTiming{};

  // --- Preconditions ------------------------------------------------------
  if (!kinematicsSet_ || chain_.dof() == 0) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "Planner::plan requires a kinematic chain; call setKinematics() first",
        nlohmann::json{{"field", "kinematics"}, {"dof", chain_.dof()}});
  }
  if (scene.robot.dof != static_cast<int>(chain_.dof())) {
    throw InspectError(ErrorCode::kConfigInvalid,
                       "robot dof does not match the kinematic chain",
                       nlohmann::json{{"field", "robot.dof"},
                                      {"expected", chain_.dof()},
                                      {"actual", scene.robot.dof}});
  }
  if (!coverageReportSet_) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "Planner::plan requires the T03 coverage report; call "
        "setCoverageReport() first (L1 station selection is not recomputed)",
        nlohmann::json{{"field", "coverage_report"}});
  }
  if (targets.empty()) {
    throw InspectError(ErrorCode::kConfigInvalid,
                       "Planner::plan requires at least one detection target",
                       nlohmann::json{{"field", "targets"}, {"count", 0}});
  }
  if (report_.selectedPoseIndices.size() != report_.perPoseGain.size()) {
    throw InspectError(
        ErrorCode::kInternal,
        "coverage report selected_pose_indices and per_pose_gain differ in size",
        nlohmann::json{{"field", "coverage.per_pose_gain"},
                       {"selected", report_.selectedPoseIndices.size()},
                       {"gains", report_.perPoseGain.size()}});
  }
  for (int index : report_.selectedPoseIndices) {
    if (index < 0 || static_cast<std::size_t>(index) >= poses.size()) {
      throw InspectError(
          ErrorCode::kConfigInvalid,
          "coverage report references a candidate pose that was not supplied",
          nlohmann::json{{"field", "coverage.selected_pose_indices"},
                         {"index", index},
                         {"pose_count", poses.size()}});
    }
  }
  if (settings_.requireCollisionFree) {
    if (!collisionConfigured()) {
      // Deliberately fatal: silently skipping the check would make `valid`
      // meaningless, which is exactly what a verification tool must not do.
      throw InspectError(
          ErrorCode::kConfigInvalid,
          "collision checking is required but no capsule radii are configured",
          nlohmann::json{
              {"field", "collision.link_radii_mm"},
              {"hint",
               "call setCollisionChecker(CollisionChecker::from_config(...)) "
               "or setLinkRadiiMm(...)"}});
    }
    if (!checker_->built()) checker_->build();
  }

  Trajectory trajectory;
  trajectory.rngSeed = settings_.seed;
  trajectory.plannerName = "sequential_station";
  trajectory.coverage = report_;
  trajectory.globalCoverage = report_.globalCoverage;

  double totalWeight = 0.0;
  for (const DetectionTarget& target : targets) {
    for (double weight : target.samples.weights) totalWeight += weight;
  }

  // --- L1 + policy replay -------------------------------------------------
  const Selection selection =
      SelectStations(targets, poses, policy, totalWeight);

  if (selection.stations.empty()) {
    trajectory.orderingMethod = "none";
    trajectory.warnings.push_back("no_station_selected: the policy selected no "
                                  "measurement station");
  }
  if (selection.policyStoppedEarly) {
    trajectory.warnings.push_back(
        "policy_stopped_early: decide() returned -1 while candidates remained");
  }
  // --- Coverage: proven lower bound vs. diagnostic estimate ---------------
  // Design 03 §2 constraint 7. `trajectory.coverage` / `report_.globalCoverage`
  // describe the report's station set, so they only describe THIS trajectory
  // when the visited set contains every report station.
  bool coverageProven = false;
  if (selection.reportSetIsSubset) {
    // Proven floor: coverage is monotone non-decreasing in the visited pose set
    // (union only grows), and visited ⊇ report, so true coverage >= report
    // value. Use it directly as a lower bound.
    trajectory.globalCoverage = report_.globalCoverage;
    coverageProven = true;
    if (!selection.sameSetAsReport) {
      // Visited a strict superset: still a proven lower bound, but not the
      // exact value of this trajectory.
      trajectory.warnings.push_back(
          "coverage_lower_bound: policy visited a superset of the report "
          "stations; global_coverage is a proven lower bound");
    }
  } else {
    // The report no longer describes this trajectory. `gainSum / totalWeight`
    // re-sums marginal gains over a different subset, double-counting points
    // already covered, so it can OVER-estimate; min(report, estimate) cannot
    // stop an inflated estimate from crossing the threshold. Keep it for
    // diagnosis only and never let it certify validity.
    const double estimate =
        totalWeight > 0.0
            ? std::min(report_.globalCoverage, selection.gainSum / totalWeight)
            : 0.0;
    trajectory.globalCoverage = std::max(0.0, estimate);
    coverageProven = false;
    std::ostringstream out;
    out << std::fixed << std::setprecision(6)
        << "coverage_unverified: policy selection is not a superset of the "
           "coverage report station set; global_coverage="
        << trajectory.globalCoverage
        << " is an estimate and cannot be used to claim valid";
    trajectory.warnings.push_back(out.str());
  }

  // --- L2 ordering --------------------------------------------------------
  std::vector<Station> ordered = selection.stations;
  if (!ordered.empty()) {
    std::vector<Vec3> positions;
    positions.reserve(ordered.size());
    for (const Station& station : ordered) {
      positions.push_back(station.pose.position);
    }
    const std::string method =
        settings_.useExactOrdering ? "auto" : "nearest_neighbor+2opt";
    const StationOrdering ordering =
        OrderStations(positions, method, kExactOrderingLimit);
    trajectory.orderingMethod = ordering.method;
    std::vector<Station> reordered;
    reordered.reserve(ordered.size());
    for (int position : ordering.order) {
      reordered.push_back(ordered[static_cast<std::size_t>(position)]);
    }
    ordered.swap(reordered);
    trajectory.totalTravelMm = ordering.travelMm;
  }

  // --- IK + waypoints -----------------------------------------------------
  int ikSolveCount = 0;
  int collisionQueryCount = 0;
  bool stationDropped = false;
  bool stationConfigurationFree = true;

  VecXd seed = VecXd::Zero(static_cast<Eigen::Index>(chain_.dof()));
  Pose previousPose;
  bool havePrevious = false;
  double cumulativeGain = 0.0;
  double cumulativeCoverage = 0.0;
  double travelSum = 0.0;

  // The report stores per-pose gains as weighted counts ("gain at the moment of
  // selection"). Re-normalising by the total gain keeps the cumulative curve
  // proportional to the real marginal gains AND exact at both endpoints (the
  // last station lands on globalCoverage), which a raw gain/totalWeight ratio
  // does not: a gain is weight*quality, so it under-reports whenever quality<1.
  double totalGainSum = 0.0;
  for (const Station& station : ordered) totalGainSum += station.gain;

  for (const Station& station : ordered) {
    VecXd q;
    if (!SolveStationJoints(station.pose, seed, &ikSolveCount, &q)) {
      std::ostringstream out;
      out << "ik_unreachable: candidate_pose_index=" << station.poseIndex
          << " (station dropped from the trajectory)";
      trajectory.warnings.push_back(out.str());
      stationDropped = true;
      continue;
    }
    Waypoint waypoint;
    waypoint.q = q;
    // Contract §2 constraint 3: sensorPose is exactly FK(q) (tool included).
    waypoint.sensorPose = chain_.forwardKinematics(q);
    waypoint.sourcePoseIndex = station.poseIndex;
    waypoint.isMeasurement = true;
    cumulativeGain += station.gain;
    const double fraction = totalGainSum > 0.0 ? cumulativeGain / totalGainSum : 0.0;
    cumulativeCoverage = std::max(
        cumulativeCoverage,
        std::min(1.0, std::min(trajectory.globalCoverage,
                              trajectory.globalCoverage * fraction)));
    waypoint.cumulativeCoverage = cumulativeCoverage;
    waypoint.coverageGain = station.gain;
    if (havePrevious) {
      waypoint.travelFromPrevMm =
          (waypoint.sensorPose.position - previousPose.position).norm();
    }
    travelSum += waypoint.travelFromPrevMm;
    previousPose = waypoint.sensorPose;
    havePrevious = true;
    seed = q;
    trajectory.waypoints.push_back(waypoint);
  }

  // Travel is measured on the actual visit order (the L2 value uses sensor
  // positions too, but recomputing here keeps the two paths in sync).
  trajectory.totalTravelMm = travelSum;

  // --- L3: station configurations + inter-station segments ---------------
  if (settings_.requireCollisionFree && !trajectory.waypoints.empty()) {
    const bool collides =
        QueryConfiguration(trajectory.waypoints.front().q,
                           settings_.validateMode, PassKind::kValidate)
            .collided;
    ++collisionQueryCount;
    if (collides) {
      stationConfigurationFree = false;
      trajectory.warnings.push_back(
          "station_collision: waypoint=0 configuration is already in collision");
    }
  }

  bool allSegmentsFree = true;
  int blockedSegments = 0;

  // Rebuild the waypoint/segment chain so an RRT-replaced segment can splice in
  // transition waypoints while keeping segments.size() == waypoints.size() - 1.
  std::vector<Waypoint> finalWaypoints;
  std::vector<TrajectorySegment> finalSegments;
  if (!trajectory.waypoints.empty()) {
    finalWaypoints.push_back(trajectory.waypoints.front());
    for (std::size_t i = 1; i < trajectory.waypoints.size(); ++i) {
      const Waypoint& from = trajectory.waypoints[i - 1];
      const Waypoint& to = trajectory.waypoints[i];
      const VecXd& qFrom = from.q;
      const VecXd& qTo = to.q;
      const SegmentCheck check =
          CheckJointLineSegment(qFrom, qTo, &collisionQueryCount);
      const std::size_t segIndex = finalSegments.size();

      if (!check.collisionFree && settings_.enableRrtFallback &&
          settings_.rrtMaxIterations > 0) {
        int iterations = 0;
        // Per-segment derived seed: changing one segment must not perturb the
        // random stream of the others (design 03 §3 item 7).
        const std::uint32_t subSeed =
            settings_.seed ^
            (static_cast<std::uint32_t>(i - 1) * 2654435761u);
        std::vector<VecXd> rrtPath =
            PlanRrtConnect(qFrom, qTo, subSeed, &iterations);
        timing_.rrtIterations += iterations;

        bool replaced = false;
        if (!rrtPath.empty()) {
          timing_.rrtSegments += 1;
          std::vector<VecXd> chosenPath = rrtPath;
          bool validated = false;
          if (settings_.shortcutIterations > 0) {
            std::vector<VecXd> smoothed =
                ShortcutPath(rrtPath, subSeed ^ 0x9e3779b9u);
            if (smoothed.size() < rrtPath.size()) {
              if (ValidateJointPath(smoothed, settings_.validateMode,
                                    PassKind::kValidate)) {
                chosenPath = std::move(smoothed);
                validated = true;
              } else {
                // Smoothing failed precise re-validation: discard it, keep the
                // pre-smoothing path (contract §3 item 6 -- a downgrade, so it
                // is a warning, not a blocking diagnostic).
                trajectory.warnings.push_back(
                    "shortcut_rejected@seg=" + std::to_string(segIndex));
              }
            }
          }
          if (!validated) {
            validated = ValidateJointPath(chosenPath, settings_.validateMode,
                                          PassKind::kValidate);
          }
          if (validated) {
            Pose previous = finalWaypoints.back().sensorPose;
            const double inheritedCoverage =
                finalWaypoints.back().cumulativeCoverage;
            for (std::size_t k = 1; k + 1 < chosenPath.size(); ++k) {
              Waypoint transition;
              transition.q = chosenPath[k];
              transition.sensorPose = chain_.forwardKinematics(chosenPath[k]);
              transition.sourcePoseIndex = -1;
              transition.isMeasurement = false;
              transition.coverageGain = 0.0;
              transition.cumulativeCoverage = inheritedCoverage;
              transition.travelFromPrevMm =
                  (transition.sensorPose.position - previous.position).norm();
              previous = transition.sensorPose;
              const int startWp = static_cast<int>(finalWaypoints.size()) - 1;
              finalWaypoints.push_back(transition);
              TrajectorySegment segment;
              segment.startWaypoint = startWp;
              segment.endWaypoint = startWp + 1;
              segment.cartesianLengthMm = transition.travelFromPrevMm;
              segment.maxJointSpanRad = JointInfinityNorm(
                  finalWaypoints[static_cast<std::size_t>(startWp)].q,
                  transition.q);
              segment.collisionFree = true;
              // Marked as part of an RRT-replaced segment so callers can prove
              // the fallback actually ran (contract §5 item 1).
              segment.requiresRrtFallback = true;
              finalSegments.push_back(segment);
            }
            Waypoint goal = to;
            goal.travelFromPrevMm =
                (goal.sensorPose.position - previous.position).norm();
            const int startWp = static_cast<int>(finalWaypoints.size()) - 1;
            finalWaypoints.push_back(goal);
            TrajectorySegment segment;
            segment.startWaypoint = startWp;
            segment.endWaypoint = startWp + 1;
            segment.cartesianLengthMm = goal.travelFromPrevMm;
            segment.maxJointSpanRad = JointInfinityNorm(
                finalWaypoints[static_cast<std::size_t>(startWp)].q, goal.q);
            segment.collisionFree = true;
            segment.requiresRrtFallback = true;
            finalSegments.push_back(segment);
            replaced = true;
          }
        }

        if (!replaced) {
          // RRT exhausted its budget (or produced no precise-valid path): record
          // an explicit failure. Never return an unvalidated "success".
          const int startWp = static_cast<int>(finalWaypoints.size()) - 1;
          finalWaypoints.push_back(to);
          TrajectorySegment segment;
          segment.startWaypoint = startWp;
          segment.endWaypoint = startWp + 1;
          segment.cartesianLengthMm = to.travelFromPrevMm;
          segment.maxJointSpanRad = JointInfinityNorm(from.q, to.q);
          segment.collisionFree = false;
          segment.requiresRrtFallback = true;
          segment.diagnostics = check.diagnostics;
          segment.diagnostics.push_back(
              "rrt_exhausted@seg=" + std::to_string(segIndex));
          finalSegments.push_back(segment);
          allSegmentsFree = false;
          ++blockedSegments;
        }
        continue;
      }

      // Plain straight-line segment: free, or the fallback is off/unavailable.
      Waypoint goal = to;
      const int startWp = static_cast<int>(finalWaypoints.size()) - 1;
      finalWaypoints.push_back(goal);
      TrajectorySegment segment;
      segment.startWaypoint = startWp;
      segment.endWaypoint = startWp + 1;
      segment.cartesianLengthMm = goal.travelFromPrevMm;
      segment.maxJointSpanRad = JointInfinityNorm(from.q, to.q);
      segment.collisionFree = check.collisionFree;
      segment.requiresRrtFallback = check.requiresRrtFallback;
      segment.diagnostics = check.diagnostics;
      finalSegments.push_back(segment);
      if (!segment.collisionFree) {
        allSegmentsFree = false;
        ++blockedSegments;
      }
    }
  }
  trajectory.waypoints = std::move(finalWaypoints);
  trajectory.segments = std::move(finalSegments);

  // Travel over the final chain (transition waypoints included). For an
  // unmodified straight chain this equals the value computed above.
  double finalTravel = 0.0;
  for (std::size_t k = 1; k < trajectory.waypoints.size(); ++k) {
    finalTravel += trajectory.waypoints[k].travelFromPrevMm;
  }
  trajectory.totalTravelMm = finalTravel;

  trajectory.measurementStationCount = 0;
  for (const Waypoint& waypoint : trajectory.waypoints) {
    if (waypoint.isMeasurement) ++trajectory.measurementStationCount;
  }

  if (trajectory.measurementStationCount == 0) {
    // Design 03 §2 constraint 8: an empty trajectory silently satisfies
    // `allSegmentsFree` (vacuously true over zero segments), so without this
    // gate a trajectory that measured nothing would be reported as valid.
    trajectory.warnings.push_back(
        "no_measurement_station: trajectory contains zero measurement stations; "
        "valid is forced false");
  }

  const bool coverageOk =
      coverageProven &&
      (trajectory.globalCoverage + 1e-12 >= settings_.targetCoverage);
  if (coverageProven && !coverageOk) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(6)
        << "coverage_shortfall: global_coverage=" << trajectory.globalCoverage
        << " target=" << settings_.targetCoverage;
    trajectory.warnings.push_back(out.str());
  }
  if (!allSegmentsFree) {
    std::ostringstream out;
    out << "collision_detected: " << blockedSegments << " of "
        << trajectory.segments.size()
        << " segments are not collision free and require the T04-2b RRT "
           "fallback";
    trajectory.warnings.push_back(out.str());
  }

  trajectory.valid = allSegmentsFree && coverageOk && coverageProven &&
                     !stationDropped && stationConfigurationFree &&
                     trajectory.measurementStationCount > 0;
  trajectory.ikSolveCount = ikSolveCount;
  // Every collision query issued during plan() flows through QueryConfiguration,
  // which increments timing_.collisionQueryCalls exactly once per query.
  trajectory.collisionQueryCount = timing_.collisionQueryCalls;
  return trajectory;
}

}  // namespace inspect_studio
