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
#include <cstdint>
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

/// Joint-space weight for station ordering when the caller supplied a joint
/// solution for each candidate pose (the URDF target-oriented sampler).  A
/// station sequence that is short in tool Cartesian space can still demand a
/// wrist flip or an elbow swap between two adjacent stations.  The weight is
/// not a robot-specific millimetre constant: it is this fraction of the
/// arm's own measured reach (maximum tool radius over its joint box), so
/// "one radian of RMS joint motion costs this much tool travel" means the
/// same thing on a 0.6 m desktop arm and on a 3 m industrial arm.
constexpr double kReachJointWeight = 0.4;

/// Maximum distance from the arm base to the tool over its joint box.
///
/// Used only to scale the joint-space ordering weight to the mechanism in
/// hand.  For up to 8 joints the exact joint-box corners are enumerated
/// (2^8 = 256 FK calls); higher-DOF chains use a fixed-seed deterministic
/// sample so planning stays reproducible and the cost bounded. This estimate
/// only sizes the joint-travel cost weight; it is not a safety bound and the
/// fixed seed is not a secret (audit M2/M3).
double ArmReachMm(const KinematicChain& chain, const PlannerSettings& settings) {
  const std::vector<ChainJoint>& joints = chain.joints();
  const std::size_t dof = joints.size();
  if (dof == 0) return 0.0;
  const auto radius = [&](const VecXd& q) {
    return chain.forwardKinematics(q).position.norm();
  };
  double reach = 0.0;
  VecXd mid(static_cast<Eigen::Index>(dof));
  for (std::size_t i = 0; i < dof; ++i) {
    mid[static_cast<Eigen::Index>(i)] = 0.5 * (joints[i].qMin + joints[i].qMax);
  }
  reach = std::max(reach, radius(VecXd::Zero(static_cast<Eigen::Index>(dof))));
  reach = std::max(reach, radius(mid));
  if (dof <= 8) {
    const std::size_t combos = std::size_t(1) << dof;
    VecXd q(static_cast<Eigen::Index>(dof));
    for (std::size_t mask = 0; mask < combos; ++mask) {
      for (std::size_t i = 0; i < dof; ++i) {
        q[static_cast<Eigen::Index>(i)] =
            ((mask >> i) & 1U) != 0U ? joints[i].qMax : joints[i].qMin;
      }
      reach = std::max(reach, radius(q));
    }
  } else {
    // Deterministic sampling only: no security or safety decision uses these
    // draws, and the caller can change seed/count through PlannerSettings.
    std::mt19937 engine(settings.armReachSeed);
    VecXd q(static_cast<Eigen::Index>(dof));
    for (int sample = 0; sample < settings.armReachSampleCount; ++sample) {
      for (std::size_t i = 0; i < dof; ++i) {
        std::uniform_real_distribution<double> box(joints[i].qMin,
                                                   joints[i].qMax);
        q[static_cast<Eigen::Index>(i)] = box(engine);
      }
      reach = std::max(reach, radius(q));
    }
  }
  return reach;
}

/// Hard cap for Held-Karp when called directly (2^15 * 15 doubles ≈ 4 MiB).
/// The "auto" dispatch never exceeds kExactOrderingLimit.
constexpr std::size_t kHeldKarpHardLimit = 15;

/// Bisection refinement budget for the first blocked interpolation parameter.
constexpr int kBisectionIterations = 24;
constexpr double kBisectionTolerance = 1e-4;

/// Upper bound on interpolation samples per segment. A 6-axis move of pi rad at
/// the default 0.05 rad step needs 63 samples, so this only protects against a
/// pathological jointSampleStepRad.
///
/// "Pathological" is a CONFIGURATION property, not a geometric one
/// (`setSettings` only requires jointSampleStepRad to be finite and positive),
/// so this cap is reachable with legal input: 0.05 rad over a 1.8 rad segment
/// asks for 36000 samples and silently gets 20000, i.e. a 2.5x coarser grid than
/// configured. `CheckExtendedSegment` therefore reports
/// `joint_sampling_truncated` whenever the cap bites. This constant is shared
/// with `StraightLineCollisionFree` (RRT edges and `ValidateJointPath`), which
/// has no diagnostics channel -- see the comment there for why that is
/// acceptable and what it costs.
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

/// T04-2d: extra branch seeds for the lazy endpoint repair (design 03 §3 rule
/// 11). Only consulted AFTER the three seeds above -- which keep their T04-2a
/// order -- and only when an endpoint has already been proved to collide, so the
/// happy path never pays for them.
///
/// The table is a fixed constant, not a random draw: the row order IS the
/// branch priority, so "the first collision-free branch wins" is reproducible to
/// the bit. The rows are deliberately boring poses covering the elbow flip
/// (q2), the shoulder flip (q1) and a base rotation (q0); every entry is inside
/// `simulation_assumptions.joint_limits_rad`. Enumeration is best effort: a 6R
/// arm has up to 8 IK branches and this table makes no claim to find them all.
constexpr double kBranchSeedValues[6][6] = {
    {0.0, 1.5, -1.0, 0.0, 1.0, 0.0},    // shoulder forward, elbow below
    {0.0, 1.5, 1.0, 0.0, 1.0, 0.0},     // shoulder forward, elbow above
    {0.0, -1.5, 1.0, 0.0, 1.0, 0.0},    // shoulder back, elbow flipped
    {0.0, -1.5, -1.0, 0.0, 1.0, 0.0},   // shoulder back, elbow below
    {1.5, 1.5, -1.4, 0.0, 1.5, 0.0},    // base rotated, elbow below
    {-1.5, 1.5, -1.4, 0.0, 1.5, 0.0},   // base rotated the other way
};

/// Per-attempt seed salt for the L3 fallback retry loop (design 03 §3 rule 10).
/// Attempt 0 keeps the segment seed untouched, so a first-attempt success is
/// bit-identical to T04-2b; every later attempt gets an independent, still
/// deterministic random stream.
constexpr std::uint32_t kRrtAttemptSalt = 0x9e3779b9u;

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

void AppendUnique(StringVec* values, const StringVec& additions) {
  for (const std::string& value : additions) {
    if (std::find(values->begin(), values->end(), value) == values->end()) {
      values->push_back(value);
    }
  }
}

/// One station IK attempt, accepted purely on kinematics: converged, inside the
/// joint limits, and actually at the requested pose. The last check matters
/// because a damped least-squares solve can converge to a *different* pose -- the
/// residual is then millimetres, not micrometres.
///
/// Shared by `SolveStationJoints` and `SolveStationJointsFree` so the definition
/// of "this seed produced a usable configuration" exists exactly once; the two
/// differ only in what they do with the result (first kinematic solution vs.
/// first collision-free solution).
bool SolveStationSeed(const KinematicChain& chain, const Pose& pose,
                      const VecXd& candidateSeed, VecXd* qOut) {
  const std::optional<VecXd> solution = chain.inverseKinematics(pose, candidateSeed);
  if (!solution.has_value()) return false;
  if (!chain.withinLimits(*solution)) return false;
  const Pose achieved = chain.forwardKinematics(*solution);
  if ((achieved.position - pose.position).norm() > kIkPositionToleranceMm) {
    return false;
  }
  if (achieved.orientation.angularDistance(pose.orientation) >
      kIkOrientationToleranceRad) {
    return false;
  }
  *qOut = *solution;
  return true;
}

/// Seed rows that follow the caller's warm start, in contract order:
/// `0` -> zeros, `1` -> `kFallbackSeedValues`, `2..7` -> `kBranchSeedValues`.
/// Together with the warm start that is the 9-seed budget of the repair.
/// A chain shorter than 6 DOF only uses the rows it can fill, and rows that the
/// chain cannot use are dropped by the DOF check in the caller -- the table never
/// invents values for a robot it does not know.
int StationBranchSeedCount(std::size_t dof) {
  if (dof == 0) return 0;
  return dof >= 6 ? 8 : 2;
}

VecXd StationBranchSeed(std::size_t dof, int row) {
  const Eigen::Index size = static_cast<Eigen::Index>(dof);
  VecXd value = VecXd::Zero(size);
  for (Eigen::Index i = 0; i < size && i < 6; ++i) {
    if (row == 1) {
      value[i] = kFallbackSeedValues[i];
    } else if (row >= 2) {
      value[i] = kBranchSeedValues[row - 2][i];
    }
  }
  return value;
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

/// Nearest-neighbour + 2-opt over a caller-supplied symmetric cost matrix.
///
/// Used when the stations carry a known joint configuration: the cost blends
/// tool travel with weighted joint-space distance so a route does not hop
/// between wrist/elbow branches whose sensor positions happen to be adjacent.
/// `travelMm` is still the tool-path length of the produced order (the
/// reported metric stays comparable with the axis-free path).
StationOrdering OrderStationsNearestNeighbor2OptByCost(
    const std::vector<Vec3>& stations,
    const std::vector<std::vector<double>>& cost) {
  StationOrdering result;
  result.method = "nearest_neighbor+2opt";
  const std::size_t count = stations.size();
  if (count == 0) return result;
  auto pathCost = [&](const IntVec& order) {
    double total = 0.0;
    for (std::size_t i = 1; i < order.size(); ++i) {
      total += cost[static_cast<std::size_t>(order[i - 1])]
                  [static_cast<std::size_t>(order[i])];
    }
    return total;
  };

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
      const double distance = cost[current][j];
      if (distance < bestDistance - 1e-12) {
        bestDistance = distance;
        best = static_cast<int>(j);
      }
    }
    if (best < 0) break;
    order.push_back(best);
    used[static_cast<std::size_t>(best)] = 1;
  }

  double length = pathCost(order);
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
        const double candidateLength = pathCost(candidate);
        if (candidateLength < length - 1e-12) {
          order = candidate;
          length = candidateLength;
          improved = true;
        }
      }
    }
  }

  result.order = order;
  result.travelMm = StationPathLength(stations, order);
  return result;
}

/// Min-max-edge route over a caller-supplied primary edge metric.
///
/// A sum-of-edges objective (Held-Karp / nearest-neighbour+2-opt) can prefer a
/// route with one large wrist/elbow jump if the remaining legs are short: that
/// is the "back-and-forth" trajectory an operator rejects even when total
/// travel looks good.  This ordering minimises the **largest** primary edge
/// first and breaks ties by total secondary cost (lexicographic
/// `(max_primary, total_secondary, total_primary)`):
///
/// * greedy nearest-neighbour (by primary, then secondary) from every possible
///   start station, keeping the best lexicographic path;
/// * 2-opt reversals accepted only when they improve that triple.
///
/// The caller supplies the primary metric separately from the blended tool +
/// joint cost so smoothing can bound the actually reported quantity (largest
/// single-joint change between consecutive stations) while the blended cost
/// still chooses among equal-bottleneck routes for short travel.  The method
/// label stays the one selected by settings so the report/tests that name the
/// planning mode keep a stable vocabulary.
StationOrdering OrderStationsMinMaxEdgeByCost(
    const std::vector<Vec3>& stations,
    const std::vector<std::vector<double>>& primary,
    const std::vector<std::vector<double>>& secondary,
    const std::string& method) {
  StationOrdering result;
  result.method = method;
  const std::size_t count = stations.size();
  if (count == 0) return result;
  struct Metrics {
    double worstPrimary;
    double totalSecondary;
    double totalPrimary;
  };
  auto pathMetrics = [&](const IntVec& order) {
    Metrics metrics{0.0, 0.0, 0.0};
    for (std::size_t i = 1; i < order.size(); ++i) {
      const std::size_t a = static_cast<std::size_t>(order[i - 1]);
      const std::size_t b = static_cast<std::size_t>(order[i]);
      const double edge = primary[a][b];
      metrics.totalPrimary += edge;
      if (edge > metrics.worstPrimary) metrics.worstPrimary = edge;
      metrics.totalSecondary += secondary[a][b];
    }
    return metrics;
  };
  auto better = [](const Metrics& lhs, const Metrics& rhs) {
    constexpr double kTie = 1e-9;
    if (lhs.worstPrimary < rhs.worstPrimary - kTie) return true;
    if (lhs.worstPrimary > rhs.worstPrimary + kTie) return false;
    if (lhs.totalSecondary < rhs.totalSecondary - kTie) return true;
    if (lhs.totalSecondary > rhs.totalSecondary + kTie) return false;
    return lhs.totalPrimary < rhs.totalPrimary - kTie;
  };
  // Local search only looks at the bottleneck (tie: total primary).  Using
  // the blended travel cost as a tie-break here let the 2-opt loop settle in
  // a local minimum whose max jump was worse: two equal-bottleneck routes
  // lead to different next reversals, and the travel-preferred one could have
  // no improving reversal while the other did.  Travel is optimised after the
  // bottleneck is final, under an explicit cap.
  auto betterBottleneck = [](const Metrics& lhs, const Metrics& rhs) {
    constexpr double kTie = 1e-9;
    if (lhs.worstPrimary < rhs.worstPrimary - kTie) return true;
    if (lhs.worstPrimary > rhs.worstPrimary + kTie) return false;
    return lhs.totalPrimary < rhs.totalPrimary - kTie;
  };
  IntVec best;
  Metrics bestMetrics{std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::infinity()};
  for (std::size_t start = 0; start < count; ++start) {
    IntVec order;
    order.reserve(count);
    std::vector<char> used(count, 0);
    order.push_back(static_cast<int>(start));
    used[start] = 1;
    while (order.size() < count) {
      const std::size_t current = static_cast<std::size_t>(order.back());
      int next = -1;
      double bestPrimary = std::numeric_limits<double>::infinity();
      double bestSecondary = std::numeric_limits<double>::infinity();
      for (std::size_t j = 0; j < count; ++j) {
        if (used[j] != 0) continue;
        const double edge = primary[current][j];
        const double blend = secondary[current][j];
        if (edge < bestPrimary - 1e-12 ||
            (std::abs(edge - bestPrimary) <= 1e-12 &&
             blend < bestSecondary - 1e-12)) {
          bestPrimary = edge;
          bestSecondary = blend;
          next = static_cast<int>(j);
        }
      }
      if (next < 0) break;
      order.push_back(next);
      used[static_cast<std::size_t>(next)] = 1;
    }
    const Metrics metrics = pathMetrics(order);
    if (best.empty() || better(metrics, bestMetrics)) {
      best = order;
      bestMetrics = metrics;
    }
  }
  bool improved = true;
  int pass = 0;
  constexpr int kMaxPasses = 200;
  while (improved && pass < kMaxPasses) {
    improved = false;
    ++pass;
    for (std::size_t i = 0; i + 1 < best.size(); ++i) {
      for (std::size_t k = i + 1; k < best.size(); ++k) {
        IntVec candidate = best;
        std::reverse(candidate.begin() + static_cast<std::ptrdiff_t>(i),
                     candidate.begin() + static_cast<std::ptrdiff_t>(k) + 1);
        const Metrics metrics = pathMetrics(candidate);
        if (betterBottleneck(metrics, bestMetrics)) {
          best = candidate;
          bestMetrics = metrics;
          improved = true;
        }
      }
    }
  }
  // Travel secondary optimisation under the bottleneck cap: keep the proven
  // maximum jump and reduce total tool travel with reversal and relocation
  // moves that never raise any edge primary cost above the cap.  A purely
  // lexicographic search found a minimum-bottleneck route but then stopped at
  // the first minimum, which left a longer tool path than necessary.
  const double cap = bestMetrics.worstPrimary * (1.0 + 1e-9);
  auto pathSecondary = [&](const IntVec& order) {
    double total = 0.0;
    for (std::size_t i = 1; i < order.size(); ++i) {
      total += secondary[static_cast<std::size_t>(order[i - 1])]
                       [static_cast<std::size_t>(order[i])];
    }
    return total;
  };
  auto withinCap = [&](const IntVec& order) {
    for (std::size_t i = 1; i < order.size(); ++i) {
      if (primary[static_cast<std::size_t>(order[i - 1])]
                 [static_cast<std::size_t>(order[i])] >
          cap) {
        return false;
      }
    }
    return true;
  };
  if (best.size() > 1 && std::isfinite(cap)) {
    double currentSecondary = pathSecondary(best);
    bool improvedTravel = true;
    int travelPass = 0;
    constexpr int kMaxTravelPasses = 60;
    while (improvedTravel && travelPass < kMaxTravelPasses) {
      improvedTravel = false;
      ++travelPass;
      for (std::size_t i = 0; i + 1 < best.size(); ++i) {
        for (std::size_t k = i + 1; k < best.size(); ++k) {
          IntVec candidate = best;
          std::reverse(candidate.begin() + static_cast<std::ptrdiff_t>(i),
                       candidate.begin() + static_cast<std::ptrdiff_t>(k) + 1);
          if (!withinCap(candidate)) continue;
          const double value = pathSecondary(candidate);
          if (value < currentSecondary - 1e-9) {
            best = candidate;
            currentSecondary = value;
            improvedTravel = true;
          }
        }
      }
      for (std::size_t from = 0; from < best.size(); ++from) {
        for (std::size_t to = 0; to < best.size(); ++to) {
          if (from == to) continue;
          IntVec candidate = best;
          const int moved = candidate[from];
          candidate.erase(candidate.begin() + static_cast<std::ptrdiff_t>(from));
          candidate.insert(candidate.begin() + static_cast<std::ptrdiff_t>(to),
                           moved);
          if (!withinCap(candidate)) continue;
          const double value = pathSecondary(candidate);
          if (value < currentSecondary - 1e-9) {
            best = candidate;
            currentSecondary = value;
            improvedTravel = true;
          }
        }
      }
    }
    bestMetrics = pathMetrics(best);
  }
  result.order = best;
  result.travelMm = StationPathLength(stations, result.order);
  return result;
}

/// Exact open-path Held-Karp over a caller-supplied symmetric cost matrix.
///
/// Same DP, iteration order, strict-improvement comparison and tie-breaking
/// as `OrderStationsHeldKarp`, so small plans keep the exact ordering method
/// while still measuring joint-space continuity (a <= 10 station plan that
/// uses nearest-neighbour-only ordering would otherwise be the odd one out).
StationOrdering OrderStationsHeldKarpByCost(
    const std::vector<Vec3>& stations,
    const std::vector<std::vector<double>>& cost) {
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
            base + cost[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)];
        double& slot = dp[nextMask * count + static_cast<std::size_t>(k)];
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
  result.travelMm = StationPathLength(stations, result.order);
  return result;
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
    // Deliberately NO lower bound (2026-11-29). The useful floor depends on the
    // arm's real travel and on how long a segment may take, and inventing one
    // would reject configurations that are legal today. The honest cost of not
    // having it is that a very fine step asks for more samples than
    // `kMaxSamplesPerSegment` allows and is silently coarsened -- so instead of
    // guessing a floor, the coarsening is reported as
    // `joint_sampling_truncated` (see `CheckExtendedSegment`). Add the bound here
    // only when it has a measured basis, and keep the warning: they answer
    // different questions ("is this a typo?" vs "what did I actually get?").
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
  if (!std::isfinite(settings.maxPlanningTimeS) ||
      settings.maxPlanningTimeS < 0.0) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "PlannerSettings::maxPlanningTimeS must be finite and non-negative",
        nlohmann::json{{"field", "planner.max_planning_time_s"},
                       {"value", settings.maxPlanningTimeS}});
  }
  // --- T04-2b L3 fallback settings (design 03 §3) -------------------------
  if (settings.rrtMaxIterations < 0) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "PlannerSettings::rrtMaxIterations must be non-negative",
        nlohmann::json{{"field", "planner.rrt_max_iterations"},
                       {"value", settings.rrtMaxIterations}});
  }
  if (settings.armReachSampleCount <= 0) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "PlannerSettings::armReachSampleCount must be positive",
        nlohmann::json{{"field", "planner.arm_reach_sample_count"},
                       {"value", settings.armReachSampleCount}});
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
  // --- T04-2c external axis settings (design 03 §6.2) ----------------------
  // Two separate steps on purpose: a single scalar mixing mm and rad would make
  // one edit change the resolution of both axis kinds at once.
  if (!std::isfinite(settings.externalAxisRotaryStepRad) ||
      settings.externalAxisRotaryStepRad <= 0.0) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "PlannerSettings::externalAxisRotaryStepRad must be finite and positive",
        nlohmann::json{{"field", "planner.external_axis_rotary_step_rad"},
                       {"value", settings.externalAxisRotaryStepRad}});
  }
  if (!std::isfinite(settings.externalAxisLinearStepMm) ||
      settings.externalAxisLinearStepMm <= 0.0) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "PlannerSettings::externalAxisLinearStepMm must be finite and positive",
        nlohmann::json{{"field", "planner.external_axis_linear_step_mm"},
                       {"value", settings.externalAxisLinearStepMm}});
  }
  if (settings.externalAxisGridMaxPerAxis < 2) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "PlannerSettings::externalAxisGridMaxPerAxis must be >= 2 "
        "(a one-point grid cannot represent a search)",
        nlohmann::json{{"field", "planner.external_axis_grid_max_per_axis"},
                       {"value", settings.externalAxisGridMaxPerAxis},
                       {"minimum", 2}});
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

void Planner::setCandidateJoints(const std::vector<VecXd>& joints) {
  candidateJoints_ = joints;
}

void Planner::setCollisionChecker(const CollisionChecker& checker) {
  checker_ = std::make_unique<CollisionChecker>(checker);
  sensorOffsetMm_ = checker.toolEnvelopeLengthMm();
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

void Planner::CheckPlanningDeadline(const char* stage) const {
  if (!planningDeadlineEnabled_) return;
  if (std::chrono::steady_clock::now() <= planningDeadline_) return;
  const double elapsed = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - planningStart_).count();
  throw InspectError(
      ErrorCode::kPlanningTimeout,
      "planning deadline exceeded",
      nlohmann::json{{"stage", stage},
                     {"max_planning_time_s", settings_.maxPlanningTimeS},
                     {"elapsed_s", elapsed},
                     {"partial_result_discarded", true}});
}

// ---------------------------------------------------------------------------
// T04-2c: external axis discretisation (design 03 §6)
// ---------------------------------------------------------------------------

std::vector<ExternalAxisSpec> Planner::EnabledExternalAxes() const {
  // Declaration order is the value order of every axis array (design 03 §6.1
  // item 1); disabled axes simply do not appear.
  std::vector<ExternalAxisSpec> enabled;
  for (const ExternalAxisSpec& axis : chain_.externalAxes()) {
    if (axis.enabled) enabled.push_back(axis);
  }
  return enabled;
}

double Planner::ExternalAxisStep(const ExternalAxisSpec& axis) const {
  return axis.kind == AxisKind::kRotational ? settings_.externalAxisRotaryStepRad
                                           : settings_.externalAxisLinearStepMm;
}

void Planner::ValidateExternalAxes() const {
  for (const ExternalAxisSpec& axis : chain_.externalAxes()) {
    if (!axis.enabled) continue;
    // An inverted or non-finite limit pair would make the grid generator emit a
    // single point and silently disable the search, so it is a configuration
    // error rather than "no feasible station".
    if (!axis.Validate()) {
      throw InspectError(
          ErrorCode::kConfigInvalid,
          "enabled external axis has non-finite or inverted limits",
          nlohmann::json{{"field", "robot.external_axes.limit"},
                         {"axis_id", axis.id},
                         {"axis_kind", AxisKindToString(axis.kind)},
                         {"limit_min", axis.limitMin},
                         {"limit_max", axis.limitMax}});
    }
    // Design 03 §6.1 item 2: an axis that carries the WORKPIECE would require
    // transforming the targets instead of the sensor pose -- the opposite of what
    // applyExternalAxes does. Treating it as carriedObject == false silently
    // produces a geometrically wrong pose that still looks "valid", so this is a
    // hard configuration error, never a downgrade.
    if (axis.carriedObject) {
      throw InspectError(
          ErrorCode::kConfigInvalid,
          "external axis carries the workpiece (carriedObject = true); T04-2c "
          "only supports axes that carry the manipulator",
          nlohmann::json{{"field", "robot.external_axes.carried_object"},
                         {"axis_id", axis.id},
                         {"axis_kind", AxisKindToString(axis.kind)},
                         {"supported", false}});
    }
  }
}

Isometry3d Planner::ExternalAxisTransform(const DoubleVec& values) const {
  // Reuse the kinematic implementation instead of re-deriving Rz / Tx here, so
  // the planner and applyExternalAxes can never disagree about the motion.
  return chain_.applyExternalAxes(Pose(), values).ToIsometry();
}

Pose Planner::StationIkTarget(const Pose& sensorPose,
                              const DoubleVec& values) const {
  if (values.empty()) return sensorPose;
  const Isometry3d target = sensorPose.ToIsometry() *
                            ExternalAxisTransform(values).inverse();
  return Pose::FromIsometry(target);
}

Pose Planner::SensorPoseFor(const VecXd& q,
                            const DoubleVec& axisValues) const {
  Pose fk = chain_.forwardKinematics(q);
  if (axisValues.empty()) return fk;
  // Contract §2 constraint 3 (T04-2c): the axis motion is layered on top of the
  // 6-axis FK result; the axis values never enter `q`.
  return chain_.applyExternalAxes(fk, axisValues);
}

std::vector<DoubleVec> Planner::ExternalAxisGrid() const {
  std::vector<DoubleVec> grid;
  for (const ExternalAxisSpec& axis : EnabledExternalAxes()) {
    const double step = ExternalAxisStep(axis);
    const double span = axis.limitMax - axis.limitMin;
    // Closed-form point count first, so a pathological range cannot make the
    // planner allocate a huge vector before failing.
    const double intervals = std::floor(span / step + 1e-9);
    const double pointCount = intervals + 1.0;
    // Design 03 §6.2: never widen the step silently ("I configured 15 deg but it
    // searched at 30 deg"). Report the count and let the user fix the config.
    if (pointCount > static_cast<double>(settings_.externalAxisGridMaxPerAxis)) {
      throw InspectError(
          ErrorCode::kConfigInvalid,
          "external axis grid exceeds externalAxisGridMaxPerAxis; widen the "
          "step in the configuration instead of letting the planner widen it",
          nlohmann::json{{"field", "planner.external_axis_grid_max_per_axis"},
                         {"axis_id", axis.id},
                         {"axis_kind", AxisKindToString(axis.kind)},
                         {"grid_points",
                          static_cast<std::int64_t>(
                              std::min(pointCount, 9.0e18))},
                         {"limit", settings_.externalAxisGridMaxPerAxis},
                         {"step", step},
                         {"limit_min", axis.limitMin},
                         {"limit_max", axis.limitMax}});
    }
    DoubleVec values;
    const std::size_t reserveCount = pointCount > 0.0
                                         ? static_cast<std::size_t>(pointCount)
                                         : std::size_t{0};
    values.reserve(reserveCount);
    // `pointCount` is the exact number of grid points (floor + 1), so the loop
    // bound is `<` -- the old `<=` relied on the in-body break to swallow one
    // extra iteration, which would emit an out-of-range point the day that
    // guard is relaxed.
    for (std::size_t k = 0; k < reserveCount; ++k) {
      const double value =
          axis.limitMin + static_cast<double>(k) * step;
      // Floating-point guard, not a limit clamp: stop before emitting a point
      // that would sit outside [limitMin, limitMax]. No grid value is ever
      // produced out of range, so applyExternalAxes' internal Clamp never fires
      // (design 03 §6.1 item 3).
      if (value > axis.limitMax) break;
      values.push_back(value);
    }
    grid.push_back(values);
  }
  return grid;
}

std::vector<Planner::Station> Planner::BuildStationCandidates(
    const PoseVec& poses, int* ikSolveCount, StringVec* warnings) const {
  CheckPlanningDeadline("station_candidates");
  const std::vector<ExternalAxisSpec> enabled = EnabledExternalAxes();

  // Base list: the T03 report stations in pose-index order (the ordering and the
  // de-duplication happen in SelectStations, exactly as in T04-2a).
  std::vector<Station> base;
  base.reserve(report_.selectedPoseIndices.size());
  for (std::size_t i = 0; i < report_.selectedPoseIndices.size(); ++i) {
    Station station;
    station.poseIndex = report_.selectedPoseIndices[i];
    station.gain = i < report_.perPoseGain.size() ? report_.perPoseGain[i] : 0.0;
    station.pose = poses[static_cast<std::size_t>(station.poseIndex)];
    // A caller-supplied joint solution for this exact pose (aligned by pose
    // index) is kept as the first IK seed; it is verified in the IK pre-pass.
    if (station.poseIndex >= 0 &&
        static_cast<std::size_t>(station.poseIndex) < candidateJoints_.size()) {
      const VecXd& seedQ = candidateJoints_[static_cast<std::size_t>(station.poseIndex)];
      if (seedQ.size() == static_cast<Eigen::Index>(chain_.dof())) {
        station.seedQ = seedQ;
        station.hasSeedQ = true;
      }
    }
    base.push_back(station);
  }

  if (enabled.empty()) {
    // Axis-free path: verbatim T04-2a/2b behaviour. No extra IK filtering is
    // introduced here, because that would change which stations reach the policy
    // (and therefore the trajectory) for scenes that do not use external axes.
    return base;
  }

  // The grid is built once: it is a pure function of the configuration.
  std::vector<DoubleVec> grid;
  if (settings_.enableExternalAxisSearch) {
    grid = ExternalAxisGrid();
  } else {
    // Explicit opt-out: every enabled axis pinned at limitMin.
    for (const ExternalAxisSpec& axis : enabled) {
      grid.push_back(DoubleVec{axis.limitMin});
    }
  }

  const VecXd seed = VecXd::Zero(static_cast<Eigen::Index>(chain_.dof()));
  std::vector<Station> expanded;
  for (const Station& station : base) {
    // Cartesian product over the axis grids; axis 0 varies slowest so the
    // enumeration order is reproducible (no hash iteration anywhere).
    std::size_t combinations = 1;
    for (const DoubleVec& values : grid) {
      const std::size_t size = values.size();
      if (size != 0 &&
          combinations > std::numeric_limits<std::size_t>::max() / size) {
        // Wrapping silently enumerated only a prefix of the (pose, axis) space
        // and dropped the rest without an `external_axis_infeasible` warning.
        throw InspectError(
            ErrorCode::kConfigInvalid,
            "external axis grid produces more combinations than size_t can "
            "enumerate; reduce grid points per axis",
            nlohmann::json{
                {"field", "planner.external_axis_grid_max_per_axis"},
                {"axes", grid.size()},
                {"max_per_axis", settings_.externalAxisGridMaxPerAxis}});
      }
      combinations *= size;
    }
    std::vector<std::size_t> index(grid.size(), 0);
    int feasible = 0;
    for (std::size_t c = 0; c < combinations; ++c) {
      CheckPlanningDeadline("external_axis_candidates");
      DoubleVec axisValues;
      axisValues.reserve(grid.size());
      for (std::size_t a = 0; a < grid.size(); ++a) {
        axisValues.push_back(grid[a][index[a]]);
      }
      const Pose target = StationIkTarget(station.pose, axisValues);
      VecXd q;
      if (SolveStationJoints(target, seed, ikSolveCount, &q)) {
        bool collides = false;
        if (settings_.requireCollisionFree) {
          // Counted inside QueryConfiguration (timing_.collisionQueryCalls), the
          // single place that issues a query. There is deliberately no local
          // mirror here: a second counter is a second truth.
          collides = QueryConfiguration(q, axisValues, settings_.validateMode,
                                       PassKind::kValidate)
                         .collided;
        }
        if (!collides) {
          Station feasibleStation = station;
          feasibleStation.axisValues = axisValues;
          feasibleStation.q = q;
          feasibleStation.jointsSolved = true;
          expanded.push_back(feasibleStation);
          ++feasible;
        }
      }
      // Odometer increment (deterministic, no recursion).
      for (std::size_t a = grid.size(); a > 0; --a) {
        const std::size_t position = a - 1;
        index[position] += 1;
        if (index[position] < grid[position].size()) break;
        index[position] = 0;
      }
    }
    if (feasible == 0 && warnings != nullptr) {
      // E7: say what was actually tried. The old text claimed "no reachable,
      // collision-free (pose, axis) combination" unconditionally, but collision
      // was only evaluated when `requireCollisionFree` was set, and with
      // `enableExternalAxisSearch == false` the grid is a single pinned value --
      // "no combination" then means "we tried one value". Note the second-order
      // effect too: with checking off the candidate set is not merely
      // un-filtered, it is LARGER (only unreachable poses drop out), so a later
      // `valid=true` describes a different station set, not the same set with one
      // query skipped.
      std::ostringstream out;
      out << "external_axis_infeasible: candidate_pose_index="
          << station.poseIndex
          << " has no feasible (pose, axis) combination (collision checked: "
          << (settings_.requireCollisionFree ? "yes" : "no")
          << ", axis grid points=" << combinations
          << ", search: "
          << (settings_.enableExternalAxisSearch ? "enabled" : "disabled")
          << ")";
      warnings->push_back(out.str());
    }
  }
  return expanded;
}

Planner::SamplePlan Planner::PlanSamples(const ExtendedConfig& a,
                                         const ExtendedConfig& b) const {
  const std::size_t dof = chain_.dof();
  SamplePlan plan;
  double span = 0.0;
  for (std::size_t i = 0; i < dof; ++i) {
    const Eigen::Index index = static_cast<Eigen::Index>(i);
    span = std::max(span, std::abs(b.q[index] - a.q[index]));
  }
  plan.jointSpanRad = span;
  // `requestedSteps` must keep the *true* request so the truncation diagnostic
  // can say "you asked for 180000, the cap is 20000". Only a value the int
  // cannot represent is clamped: `ceil(span / step)` with a tiny step is ~1e10
  // and `static_cast<int>` of that is UB (x86-64 yields INT_MIN), which then
  // collapsed the segment to a single sample -- the exact opposite of the cap.
  const double jointSteps = std::ceil(span / settings_.jointSampleStepRad);
  const double kMaxRepresentableSteps =
      static_cast<double>(std::numeric_limits<int>::max());
  int requested = jointSteps >= kMaxRepresentableSteps
                      ? std::numeric_limits<int>::max()
                      : static_cast<int>(jointSteps);
  if (requested < 1) requested = 1;
  // Axis coordinates are normalised by their OWN step: a 90 deg table move at a
  // 15 deg step needs 6 extra samples, it is not squeezed into the joint count
  // (design 03 §6.3 item 3).
  std::vector<ExternalAxisSpec> enabled = EnabledExternalAxes();
  const std::size_t count =
      std::min(enabled.size(), std::min(a.axisValues.size(), b.axisValues.size()));
  for (std::size_t i = 0; i < count; ++i) {
    const double step = ExternalAxisStep(enabled[i]);
    const double delta = std::abs(b.axisValues[i] - a.axisValues[i]);
    const double rawAxisSteps = std::ceil(delta / step);
    const int axisSteps = rawAxisSteps >= kMaxRepresentableSteps
                              ? std::numeric_limits<int>::max()
                              : static_cast<int>(rawAxisSteps);
    if (axisSteps > requested) {
      requested = axisSteps;
      plan.axisIndex = static_cast<int>(i);
      plan.axisSpan = delta;
      plan.axisStep = step;
    }
  }
  // The driver is the joints unless an axis overtook them; `axisIndex` starts at
  // -1 and is only set when it strictly beats the joint count, so a tie reports
  // the joints (the dimension that is always present, hence always meaningful).
  plan.requestedSteps = std::max(1, requested);
  plan.steps = std::min(plan.requestedSteps, kMaxSamplesPerSegment);
  return plan;
}

int Planner::ExtendedSampleSteps(const ExtendedConfig& a,
                                 const ExtendedConfig& b) const {
  return PlanSamples(a, b).steps;
}

Planner::ExtendedConfig Planner::InterpolateExtended(
    const ExtendedConfig& a, const ExtendedConfig& b, double t) const {
  const std::size_t dof = chain_.dof();
  ExtendedConfig result;
  result.q = VecXd::Zero(static_cast<Eigen::Index>(dof));
  for (std::size_t i = 0; i < dof; ++i) {
    const Eigen::Index index = static_cast<Eigen::Index>(i);
    result.q[index] = a.q[index] + t * (b.q[index] - a.q[index]);
  }
  // Joints and axis values are interpolated over the same t, i.e. each is
  // normalised by its own span (design 03 §6.3 item 3). Interpolating the two
  // with different normalisations would let the arm arrive while the table is
  // still turning, which is exactly the penetration case the contract calls out.
  const std::size_t count =
      std::min(a.axisValues.size(), b.axisValues.size());
  result.axisValues.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    result.axisValues.push_back(a.axisValues[i] +
                                t * (b.axisValues[i] - a.axisValues[i]));
  }
  return result;
}

bool Planner::ExtendedLineCollisionFree(const ExtendedConfig& a,
                                        const ExtendedConfig& b,
                                        CollisionMode mode,
                                        PassKind pass) const {
  // `true` here means "NOT CHECKED", not "checked and free". Every caller is
  // already guarded on `requireCollisionFree`, so this is unreachable today; it
  // exists only to keep the predicates total. Do not read it as a checker -- the
  // trajectory-level verdict carries `collision_check_disabled` for this case.
  if (!settings_.requireCollisionFree) return true;
  const int steps = ExtendedSampleSteps(a, b);
  for (int step = 1; step <= steps; ++step) {
    const double t = static_cast<double>(step) / static_cast<double>(steps);
    const ExtendedConfig sample = InterpolateExtended(a, b, t);
    if (QueryConfiguration(sample.q, sample.axisValues, mode, pass).collided) {
      return false;
    }
  }
  return true;
}

bool Planner::ValidateExtendedPath(const std::vector<ExtendedConfig>& path,
                                   CollisionMode mode, PassKind pass) const {
  if (path.size() < 2) return true;
  for (std::size_t i = 1; i < path.size(); ++i) {
    if (!ExtendedLineCollisionFree(path[i - 1], path[i], mode, pass)) {
      return false;
    }
  }
  return true;
}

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
    if (SolveStationSeed(chain_, pose, candidateSeed, qOut)) return true;
  }
  return false;
}

bool Planner::SolveStationJointsFree(const Pose& pose, const VecXd& seed,
                                     const DoubleVec& axisValues, VecXd* qOut,
                                     int* branchesTried, int* solveCount) const {
  const std::size_t dof = chain_.dof();
  if (branchesTried != nullptr) *branchesTried = 0;
  if (dof == 0 || qOut == nullptr) return false;
  const Eigen::Index size = static_cast<Eigen::Index>(dof);

  // "Reachable at all" is answered separately from "reachable and free": the
  // caller needs the distinction for its diagnostics, and merging the two would
  // turn "every branch of a reachable pose collides" into a silent
  // `ik_unreachable`.
  bool haveKinematic = false;
  VecXd firstKinematic = VecXd::Zero(size);
  const int rows = StationBranchSeedCount(dof);
  for (int row = -1; row < rows; ++row) {
    // Row -1 is the caller's warm start: keeping it first is what makes a pose
    // whose first branch is already free come back bit-identical to
    // SolveStationJoints (design 03 §3 rule 11).
    const VecXd candidateSeed = row < 0 ? seed : StationBranchSeed(dof, row);
    if (candidateSeed.size() != size) continue;
    if (branchesTried != nullptr) ++(*branchesTried);
    if (solveCount != nullptr) ++(*solveCount);
    VecXd candidate = VecXd::Zero(size);
    if (!SolveStationSeed(chain_, pose, candidateSeed, &candidate)) continue;
    if (!haveKinematic) {
      firstKinematic = candidate;
      haveKinematic = true;
    }
    // The lazy part: a collision query is issued only for a pose that already
    // reached this path, i.e. only for an endpoint that was proved to collide.
    // `requireCollisionFree == false` means "not checked", not "checked and
    // free": the caller is responsible for having guarded on it.
    const bool collides =
        settings_.requireCollisionFree &&
        QueryConfiguration(candidate, axisValues, settings_.validateMode,
                           PassKind::kValidate)
            .collided;
    if (collides) continue;
    *qOut = candidate;
    return true;
  }

  // Failure path: `*qOut` is the first configuration that solved
  // KINEMATICALLY (converged + inside the joint limits + at the requested pose).
  // It is NOT collision free -- do not rename this to something that suggests it
  // is. Handing it back lets the caller tell "every branch of a reachable pose
  // collides" apart from "this pose has no IK solution at all", which are
  // different next steps for the user.
  if (haveKinematic) *qOut = firstKinematic;
  return false;
}

CollisionHit Planner::QueryConfiguration(const VecXd& q, CollisionMode mode,
                                        PassKind pass) const {
  // Axis-free overload: delegate so there is still exactly one place that
  // issues (and therefore counts) a collision query.
  return QueryConfiguration(q, DoubleVec{}, mode, pass);
}

CollisionHit Planner::QueryConfiguration(const VecXd& q,
                                        const DoubleVec& axisValues,
                                        CollisionMode mode,
                                        PassKind pass) const {
  CheckPlanningDeadline("collision_query");
  // Timing and pass attribution are recorded here, at the single point that
  // actually performs the work. This is the whole reason the counters are
  // trustworthy: there is exactly one place to update, so a query cannot be
  // issued without being counted, and the sample/validate split is bound to the
  // real call site rather than inferred from settings_.
  const auto fkStart = std::chrono::steady_clock::now();
  std::vector<Isometry3d> frames = chain_.linkFrames(q);
  if (!axisValues.empty()) {
    // The external axis is layered on the flange frame, exactly like
    // applyExternalAxes layers it on the sensor pose: the LAST link frame is the
    // tool frame, so the flange->sensor body capsule (and anything attached to
    // the flange) travels with the axis. `q` is never touched (design 03 §6.1).
    frames.back() = frames.back() * ExternalAxisTransform(axisValues);
  }
  const std::vector<LinkCapsule> capsules =
      checker_->buildLinkCapsules(frames, sensorOffsetMm_);
  const auto fkEnd = std::chrono::steady_clock::now();
  timing_.fkCapsuleMs +=
      std::chrono::duration<double, std::milli>(fkEnd - fkStart).count();
  timing_.fkCapsuleCalls += 1;

  CollisionQuery query = checker_->makeQuery(capsules);
  query.mode = mode;
  const auto queryStart = std::chrono::steady_clock::now();
  CollisionHit hit = checker_->query(query);
  // A pointwise configuration query cannot prove the motion between samples.
  // Keep the limitation on the planner result even when the static query has
  // complete geometry coverage; strict swept CCD is intentionally not claimed.
  if (!hit.strictCcd) {
    hit.proofStatus = "approximate";
    AppendUnique(&hit.unmodeledEntities, StringVec{"strict_swept_ccd"});
  }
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
  if (hit.proofStatus == "approximate") {
    collisionProofStatus_ = "approximate";
  } else if (hit.proofStatus == "partial" &&
             collisionProofStatus_ == "complete") {
    collisionProofStatus_ = "partial";
  }
  AppendUnique(&collisionSources_, hit.collisionSources);
  AppendUnique(&collisionScope_, hit.checkedScope);
  AppendUnique(&collisionUnmodeledEntities_, hit.unmodeledEntities);
  return hit;
}

Planner::SegmentCheck Planner::CheckExtendedSegment(const ExtendedConfig& from,
                                                   const ExtendedConfig& to,
                                                   int segmentIndex) const {
  SegmentCheck result;
  const std::size_t dof = chain_.dof();
  if (from.q.size() != to.q.size() ||
      static_cast<std::size_t>(from.q.size()) != dof) {
    throw InspectError(
        ErrorCode::kInternal,
        "joint vector size mismatch while checking a trajectory segment",
        nlohmann::json{{"dof", dof},
                       {"from", from.q.size()},
                       {"to", to.q.size()}});
  }
  if (!settings_.requireCollisionFree) {
    // Explicit opt-out: the caller asked for geometry-only planning.
    result.collisionFree = true;
    result.diagnostics.push_back("collision_check_disabled_by_settings");
    return result;
  }

  // Sample count over the EXTENDED space: the joint span and every axis span
  // are normalised by their own step (T04-2c, design 03 §6.3 item 3). With no
  // enabled axis this is exactly the T04-2a/2b joint-only count.
  const SamplePlan plan = PlanSamples(from, to);
  const int steps = plan.steps;

  // --- The configured step may not be honoured ---------------------------
  // `steps` is capped at `kMaxSamplesPerSegment`, so a fine `jointSampleStepRad`
  // (or a fine axis step) silently yields a COARSER grid than the caller asked
  // for: `requested_steps > cap` means the real step is span/cap, not the
  // configured one. This is fail-OPEN -- the operator who configures a finer
  // step to be safer gets the opposite -- so it must be recorded, and recorded
  // BEFORE any verdict: the degradation applies whether the segment turns out
  // free or blocked, and a free segment (which otherwise carries no diagnostics
  // at all) is exactly the case where nobody would ever notice.
  //
  // Both numbers appear in one string on purpose: `configured_step_rad` alone
  // cannot tell the reader how far off it is, and `effective_step_rad` alone
  // looks like a value somebody chose. The pair makes the truncation a
  // subtraction. `driver` names the dimension that asked for the samples -- if
  // an external axis drives the count, the joint step may be finer than the
  // configured value while the axis step is coarser, so the reader needs to know
  // which pair to compare.
  //
  // Reachability of the two drivers, measured rather than assumed:
  //   * joints: legal input reaches it. `setSettings` puts no lower bound on
  //     `jointSampleStepRad`, so 1e-5 over a 2.4 rad segment asks for ~241k
  //     samples and gets 20000 (12x coarser than the 0.05 default). Covered by
  //     `test_a_finer_configured_step_than_the_cap_allows_is_announced`.
  //   * axis: reachable only once `externalAxisGridMaxPerAxis > 20001`, because
  //     two grid values differ by at most `(gridMax - 1) * step` and the
  //     requested axis steps are therefore `<= gridMax - 1`. At the default 24
  //     it is arithmetically impossible, and the config that would allow it also
  //     enumerates ~20k (pose, axis) candidates per station, so no test
  //     exercises the `axis_*` fields. They exist so that raising the grid cap
  //     cannot silently produce a mis-attributed diagnosis, not because a user
  //     is expected to hit them today.
  if (plan.requestedSteps > plan.steps) {
    std::ostringstream truncation;
    truncation << std::defaultfloat << std::setprecision(10)
               << "joint_sampling_truncated: seg=" << segmentIndex
               << " requested_steps=" << plan.requestedSteps
               << " cap=" << kMaxSamplesPerSegment
               << " driver="
               << (plan.axisIndex < 0 ? std::string("joint")
                                      : "axis" + std::to_string(plan.axisIndex))
               << " span_rad=" << plan.jointSpanRad
               << " configured_step_rad=" << settings_.jointSampleStepRad
               << " effective_step_rad="
               << (plan.jointSpanRad / static_cast<double>(plan.steps));
    if (plan.axisIndex >= 0) {
      truncation << " axis_span=" << plan.axisSpan
                 << " axis_configured_step=" << plan.axisStep
                 << " axis_effective_step="
                 << (plan.axisSpan / static_cast<double>(plan.steps));
    }
    truncation << " (the configured step cannot be honoured; collision "
                  "resolution along this segment is coarser than requested)";
    result.diagnostics.push_back(truncation.str());
  }

  const auto configurationAt = [&](double t) {
    return InterpolateExtended(from, to, t);
  };
  const auto parameterAt = [&](int step) {
    return static_cast<double>(step) / static_cast<double>(steps);
  };

  // --- Sample pass at sampleMode (kFast by default) -----------------------
  int firstBlockedStep = -1;
  CollisionHit blockHit;
  for (int step = 1; step <= steps; ++step) {
    CheckPlanningDeadline("segment_sampling");
    const ExtendedConfig sample = configurationAt(parameterAt(step));
    const CollisionHit hit =
        QueryConfiguration(sample.q, sample.axisValues, settings_.sampleMode,
                           PassKind::kSample);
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
      CheckPlanningDeadline("segment_bisection");
      const double midT = 0.5 * (lowT + highT);
      const ExtendedConfig sample = configurationAt(midT);
      const CollisionHit hit =
          QueryConfiguration(sample.q, sample.axisValues, settings_.sampleMode,
                             PassKind::kSample);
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
    const ExtendedConfig blockedAt = configurationAt(highT);
    CollisionHit exact =
        QueryConfiguration(blockedAt.q, blockedAt.axisValues,
                           settings_.validateMode, PassKind::kValidate);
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
    if (!from.axisValues.empty() || !to.axisValues.empty()) {
      // Only present when an external axis actually moved, so the axis-free
      // diagnostics stay byte-identical to T04-2a/2b.
      bisection << " axis_values_from=[";
      for (std::size_t i = 0; i < from.axisValues.size(); ++i) {
        if (i != 0) bisection << " ";
        bisection << from.axisValues[i];
      }
      bisection << "] axis_values_to=[";
      for (std::size_t i = 0; i < to.axisValues.size(); ++i) {
        if (i != 0) bisection << " ";
        bisection << to.axisValues[i];
      }
      bisection << "]";
    }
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
      const ExtendedConfig sample = configurationAt(t);
      const CollisionHit hit =
          QueryConfiguration(sample.q, sample.axisValues, settings_.validateMode,
                             PassKind::kValidate);
      if (hit.collided) {
        // The two tiers return different verdicts for the SAME configuration,
        // which rule 9 says cannot happen -- this is a collision-kernel defect,
        // not a sampling-density complaint. Never let the segment through;
        // report it.
        //
        // Why it is a defect and not a triage event: this loop re-queries the
        // very configurations the sample loop just cleared (same `steps`, same
        // `parameterAt`, same `configurationAt`), so the only difference between
        // the two verdicts is `mode`. Design 03 §3 rule 9 and
        // CollisionChecker.h's numeric contract ("collided: fast == balanced ==
        // precise") say the mode may change how much work is done and whether
        // provenance is resolved, never the verdict: the broadphase only prunes
        // at `radius + margin`, and the surviving candidates go through the
        // exact `CapsuleTriangleDistance`. A disagreement therefore means the
        // pruning rejected a real hit (a false negative). Do NOT read this
        // label as "use a finer tier" -- raising `collision.mode` cannot fix a
        // kernel that answers differently for identical input.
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
  // Same as ExtendedLineCollisionFree: `true` means "NOT CHECKED". Callers are
  // guarded; this branch is a totality guard, not a verdict.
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
  // Same double-domain clamp as PlanSamples: casting an out-of-range step
  // count to int is UB and used to collapse the check to one sample.
  const double rawSteps = std::ceil(span / settings_.jointSampleStepRad);
  int steps = rawSteps >= static_cast<double>(kMaxSamplesPerSegment)
                  ? kMaxSamplesPerSegment
                  : static_cast<int>(rawSteps);
  steps = std::max(1, steps);
  // Same cap as the segment-level sampler, applied to the same formula. This
  // function is the RRT edge check and, through `ValidateJointPath`, the
  // terminal re-check of a produced path; it returns a bare bool and has no
  // diagnostics channel. Emitting one `joint_sampling_truncated` per edge would
  // flood the segment record (hundreds of edges) and the segment-level label
  // already states the fact once, so the truncation is reported at the segment,
  // not here. Consequence to keep in mind: with a step fine enough to hit the
  // cap, edge checks are ALSO coarser than configured -- the label describes the
  // segment's resolution, and the edges inherit it.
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
                                           int* iterations,
                                           int maxIterations) const {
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
      // Design 03 §3 rule 9: this early return also puts an edge into the final
      // path, so it has to be collision checked like every other one. Skipping
      // it means the whole segment dies at terminal validation while the budget
      // is barely used.
      if (!StraightLineCollisionFree(
              tree[static_cast<std::size_t>(initial)].q, qTarget,
              settings_.sampleMode, PassKind::kSample)) {
        return -1;
      }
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

  // Budget for THIS attempt. The per-segment total is enforced by the retry loop
  // in plan() (design 03 §3 rule 10), which hands out the remaining budget.
  const int budget = std::max(0, maxIterations);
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

// ---------------------------------------------------------------------------
// T04-2c: RRT-Connect and shortcut smoothing in the EXTENDED configuration
// space (joints + enabled external axes).
//
// Deliberately separate routines: PlanRrtConnect must keep consuming exactly the
// random stream it consumed in T04-2b. Any extra axis draw would perturb that
// stream, change the RRT path and break the deterministic acceptance gate, so
// the axis-free path is never routed through here (and these are only reached
// when the two segment endpoints carry DIFFERENT axis values).
// ---------------------------------------------------------------------------

std::vector<Planner::ExtendedConfig> Planner::PlanRrtConnectExtended(
    const ExtendedConfig& start, const ExtendedConfig& goal,
    std::uint32_t seed, int* iterations, int maxIterations) const {
  std::vector<ExtendedConfig> result;
  const std::size_t dof = chain_.dof();
  if (dof == 0 || start.q.size() != goal.q.size() ||
      static_cast<std::size_t>(start.q.size()) != dof) {
    return result;
  }
  const std::vector<ExternalAxisSpec> axes = EnabledExternalAxes();
  const std::size_t axisCount = axes.size();
  if (axisCount == 0 || start.axisValues.size() != axisCount ||
      goal.axisValues.size() != axisCount) {
    return result;
  }

  // Normalised coordinates: joints in rad, every axis in units of its OWN grid
  // step. "One step" therefore means "one grid step" for every coordinate, and
  // mm and rad are never added into the same scalar (design 03 §6.2).
  std::vector<double> axisStep(axisCount, 1.0);
  for (std::size_t a = 0; a < axisCount; ++a) {
    axisStep[a] = ExternalAxisStep(axes[a]);
  }
  const std::size_t total = dof + axisCount;
  const Eigen::Index totalIndex = static_cast<Eigen::Index>(total);

  const auto toZ = [&](const ExtendedConfig& config) {
    VecXd z = VecXd::Zero(totalIndex);
    for (std::size_t i = 0; i < dof; ++i) {
      z[static_cast<Eigen::Index>(i)] = config.q[static_cast<Eigen::Index>(i)];
    }
    for (std::size_t a = 0; a < axisCount; ++a) {
      z[static_cast<Eigen::Index>(dof + a)] = config.axisValues[a] / axisStep[a];
    }
    return z;
  };
  const auto fromZ = [&](const VecXd& z) {
    ExtendedConfig config;
    config.q = VecXd::Zero(static_cast<Eigen::Index>(dof));
    for (std::size_t i = 0; i < dof; ++i) {
      config.q[static_cast<Eigen::Index>(i)] = z[static_cast<Eigen::Index>(i)];
    }
    config.axisValues.reserve(axisCount);
    for (std::size_t a = 0; a < axisCount; ++a) {
      config.axisValues.push_back(z[static_cast<Eigen::Index>(dof + a)] *
                                  axisStep[a]);
    }
    return config;
  };

  // Per-coordinate step used by the infinity norm: rrtStepRad for joints, one
  // grid step for each axis.
  std::vector<double> coordStep(total, settings_.rrtStepRad);
  VecXd lower = VecXd::Zero(totalIndex);
  VecXd upper = VecXd::Zero(totalIndex);
  {
    constexpr double kPi = 3.14159265358979323846;
    const std::vector<ChainJoint>& joints = chain_.joints();
    for (std::size_t i = 0; i < dof; ++i) {
      const Eigen::Index index = static_cast<Eigen::Index>(i);
      double low = -kPi;
      double high = kPi;
      if (std::isfinite(joints[i].qMin) && std::isfinite(joints[i].qMax) &&
          joints[i].qMax > joints[i].qMin) {
        low = joints[i].qMin;
        high = joints[i].qMax;
      }
      lower[index] = low;
      upper[index] = high;
      coordStep[i] = settings_.rrtStepRad;
    }
    for (std::size_t a = 0; a < axisCount; ++a) {
      const Eigen::Index index = static_cast<Eigen::Index>(dof + a);
      // Axis limits live in the axis' own unit; convert to grid-step units.
      lower[index] = axes[a].limitMin / axisStep[a];
      upper[index] = axes[a].limitMax / axisStep[a];
      coordStep[dof + a] = 1.0;
    }
  }

  const auto distance = [&](const VecXd& a, const VecXd& b) {
    double worst = 0.0;
    for (std::size_t i = 0; i < total; ++i) {
      const Eigen::Index index = static_cast<Eigen::Index>(i);
      worst = std::max(worst, std::abs(a[index] - b[index]) / coordStep[i]);
    }
    return worst;
  };
  const auto within = [&](const VecXd& z) {
    for (std::size_t i = 0; i < total; ++i) {
      const Eigen::Index index = static_cast<Eigen::Index>(i);
      if (z[index] < lower[index] - 1e-12 || z[index] > upper[index] + 1e-12) {
        return false;
      }
    }
    return true;
  };

  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  const auto sampleUniform = [&]() {
    VecXd z = VecXd::Zero(totalIndex);
    for (std::size_t i = 0; i < total; ++i) {
      const Eigen::Index index = static_cast<Eigen::Index>(i);
      z[index] = lower[index] + unit(rng) * (upper[index] - lower[index]);
    }
    return z;
  };

  struct Node {
    VecXd z;
    int parent = -1;
  };
  std::vector<Node> treeA;
  std::vector<Node> treeB;
  treeA.push_back(Node{toZ(start), -1});
  treeB.push_back(Node{toZ(goal), -1});
  bool aIsStart = true;

  const auto nearest = [&](const std::vector<Node>& tree, const VecXd& z) -> int {
    int best = 0;
    double bestDistance = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < tree.size(); ++i) {
      const double d = distance(tree[i].z, z);
      if (d < bestDistance) {
        bestDistance = d;
        best = static_cast<int>(i);
      }
    }
    return best;
  };

  const auto edgeFree = [&](const VecXd& a, const VecXd& b) {
    return ExtendedLineCollisionFree(fromZ(a), fromZ(b), settings_.sampleMode,
                                     PassKind::kSample);
  };

  const auto extend = [&](std::vector<Node>& tree, const VecXd& zTarget) -> int {
    const int nearIndex = nearest(tree, zTarget);
    const VecXd& zNear = tree[static_cast<std::size_t>(nearIndex)].z;
    const double d = distance(zNear, zTarget);
    if (d < 1e-12) return -1;
    VecXd zNew = VecXd::Zero(totalIndex);
    if (d <= 1.0) {
      zNew = zTarget;
    } else {
      zNew = zNear + (zTarget - zNear) / d;
    }
    if (!within(zNew)) return -1;
    if (!edgeFree(zNear, zNew)) return -1;
    tree.push_back(Node{zNew, nearIndex});
    return static_cast<int>(tree.size()) - 1;
  };

  const auto connect = [&](std::vector<Node>& tree, const VecXd& zTarget) -> int {
    const int initial = nearest(tree, zTarget);
    if (distance(tree[static_cast<std::size_t>(initial)].z, zTarget) <=
        settings_.rrtConnectTolRad) {
      // Same rule 9 obligation as in the joint-space RRT: the edge implied by
      // the connect-tolerance early return enters the final path, so it is
      // checked before being used.
      if (!edgeFree(tree[static_cast<std::size_t>(initial)].z, zTarget)) {
        return -1;
      }
      return initial;
    }
    while (true) {
      const int index = extend(tree, zTarget);
      if (index < 0) return -1;
      if (distance(tree[static_cast<std::size_t>(index)].z, zTarget) <=
          settings_.rrtConnectTolRad) {
        return index;
      }
    }
  };

  const int budget = std::max(0, maxIterations);
  for (int iteration = 0; iteration < budget; ++iteration) {
    if (iterations != nullptr) ++(*iterations);

    VecXd zRand;
    if (unit(rng) < settings_.rrtGoalBias) {
      zRand = aIsStart ? treeB.front().z : treeA.front().z;
    } else {
      zRand = sampleUniform();
    }

    const int indexA = extend(treeA, zRand);
    if (indexA >= 0) {
      const int indexB =
          connect(treeB, treeA[static_cast<std::size_t>(indexA)].z);
      if (indexB >= 0 &&
          edgeFree(treeB[static_cast<std::size_t>(indexB)].z,
                   treeA[static_cast<std::size_t>(indexA)].z)) {
        const std::vector<Node>& startTree = aIsStart ? treeA : treeB;
        const std::vector<Node>& goalTree = aIsStart ? treeB : treeA;
        const int startIndex = aIsStart ? indexA : indexB;
        const int goalIndex = aIsStart ? indexB : indexA;

        std::vector<VecXd> head;
        for (int i = startIndex; i >= 0;
             i = startTree[static_cast<std::size_t>(i)].parent) {
          head.push_back(startTree[static_cast<std::size_t>(i)].z);
        }
        std::reverse(head.begin(), head.end());
        std::vector<VecXd> tail;
        for (int i = goalIndex; i >= 0;
             i = goalTree[static_cast<std::size_t>(i)].parent) {
          tail.push_back(goalTree[static_cast<std::size_t>(i)].z);
        }
        result.reserve(head.size() + tail.size());
        for (const VecXd& z : head) result.push_back(fromZ(z));
        for (const VecXd& z : tail) result.push_back(fromZ(z));
        // The endpoints are written into the trajectory verbatim, so they must be
        // the caller's own configurations, not their z-round-trip: `x / s * s` is
        // not guaranteed to be bit-identical for a non-power-of-two step, and the
        // contract is "the object that was validated is the object that is
        // written" (design 03 §3 rule 9). `startTree`/`goalTree` already resolve
        // the aIsStart swap, so head always begins at `start` and tail always ends
        // at `goal`. The interior nodes keep the round-trip: for them there is no
        // original matrix to prefer.
        if (!result.empty()) {
          result.front() = start;
          result.back() = goal;
        }
        return result;
      }
    }

    std::swap(treeA, treeB);
    aIsStart = !aIsStart;
  }
  return result;  // exhausted: caller records an explicit failure
}

std::vector<Planner::ExtendedConfig> Planner::ShortcutExtendedPath(
    const std::vector<ExtendedConfig>& path, std::uint32_t seed) const {
  if (path.size() < 3 || settings_.shortcutIterations <= 0) return path;

  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::vector<ExtendedConfig> current = path;

  for (int iteration = 0; iteration < settings_.shortcutIterations; ++iteration) {
    const int count = static_cast<int>(current.size());
    if (count < 3) break;
    const int i = std::min(count - 1, static_cast<int>(unit(rng) * count));
    const int j = std::min(count - 1, static_cast<int>(unit(rng) * count));
    if (i >= j) continue;
    if (!ExtendedLineCollisionFree(current[static_cast<std::size_t>(i)],
                                   current[static_cast<std::size_t>(j)],
                                   settings_.sampleMode, PassKind::kSample)) {
      continue;
    }
    std::vector<ExtendedConfig> candidate;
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
    PlannerPolicy& policy, double totalWeight,
    const std::vector<Station>& candidates) const {
  Selection selection;

  // Candidate stations come from the T03 report (L1 is not recomputed), already
  // expanded over the external axis grid when axes are enabled. The report lists
  // them in greedy selection order; sort by (pose index, axis values) so the
  // remaining-set ordering (and therefore every tie-break) is reproducible. With
  // no enabled axis the axis component is always empty and this reduces to the
  // T04-2a sort by pose index alone.
  std::vector<Station> all = candidates;
  std::stable_sort(all.begin(), all.end(),
                   [](const Station& lhs, const Station& rhs) {
                     if (lhs.poseIndex != rhs.poseIndex) {
                       return lhs.poseIndex < rhs.poseIndex;
                     }
                     return std::lexicographical_compare(
                         lhs.axisValues.begin(), lhs.axisValues.end(),
                         rhs.axisValues.begin(), rhs.axisValues.end());
                   });
  // Defensive de-duplication (the greedy loop cannot emit duplicates, but a
  // hand-built report could, and the axis expansion never repeats a combination).
  all.erase(std::unique(all.begin(), all.end(),
                        [](const Station& lhs, const Station& rhs) {
                          return lhs.poseIndex == rhs.poseIndex &&
                                 lhs.axisValues == rhs.axisValues;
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
    CheckPlanningDeadline("station_selection");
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
    // Mutual exclusion (design 03 §6.3 item 2): visiting one (pose, axis values)
    // pair excludes every OTHER axis value of the same candidate pose. The two
    // describe the same field of view, so counting both would double-count the
    // same coverage gain. With one entry per pose index -- always the case when
    // no axis is enabled -- this drops exactly the chosen entry, as in T04-2a.
    IntVec kept;
    kept.reserve(remaining.size());
    for (std::size_t i = 0; i < remaining.size(); ++i) {
      if (i == static_cast<std::size_t>(chosenPosition)) continue;
      const Station& other = all[static_cast<std::size_t>(remaining[i])];
      if (other.poseIndex == picked.poseIndex) continue;
      kept.push_back(remaining[i]);
    }
    remaining.swap(kept);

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

  // A greedy policy stops as soon as no remaining candidate has positive
  // marginal gain (RuleBasedPolicy and RlPolicy both use `gain > 0`). The T03
  // report can nevertheless score zero-gain stations -- ties, per-target
  // contributions, or a newly narrowed capability FOV all leave such entries
  // in `selected_pose_indices`. Design 03 §2 constraint 7 only lets the report
  // certify this trajectory when EVERY scored station actually runs, and L1 is
  // forbidden from re-running the evaluator to re-score a smaller set. The
  // only honest repair is to visit those stations: travel is observable, while
  // skipping them silently retracts the coverage proof.
  //
  // This deliberately does NOT repair a custom policy that declines a
  // POSITIVE-gain candidate: that is a real decision, and `selection_not_superset`
  // must keep reporting it. Certificate stations are recorded separately and
  // announced in the trajectory warnings so the audit trail still shows which
  // stops were the policy's and which were the report's.
  IntVec reportIndices = report_.selectedPoseIndices;
  std::sort(reportIndices.begin(), reportIndices.end());
  reportIndices.erase(std::unique(reportIndices.begin(), reportIndices.end()),
                      reportIndices.end());
  if (selection.policyStoppedEarly) {
    for (int reportPose : reportIndices) {
      if (std::find(visited.begin(), visited.end(), reportPose) != visited.end()) {
        continue;  // already selected by the policy
      }
      int certificatePosition = -1;
      for (std::size_t i = 0; i < remaining.size(); ++i) {
        const Station& station =
            all[static_cast<std::size_t>(remaining[i])];
        if (station.poseIndex == reportPose) {
          certificatePosition = static_cast<int>(i);
          break;
        }
      }
      if (certificatePosition < 0) continue;  // not a candidate: IK/axis filtered
      const Station& certificate =
          all[static_cast<std::size_t>(remaining[static_cast<std::size_t>(certificatePosition)])];
      if (certificate.gain > 0.0) continue;  // a scored gain the policy declined
      selection.stations.push_back(certificate);
      selection.gainSum += certificate.gain;
      visited.push_back(certificate.poseIndex);
      ++selection.certificateStationsAppended;
      // Mutual exclusion: one pose index may contribute only one station,
      // regardless of how many external-axis values remain for it.
      IntVec kept;
      kept.reserve(remaining.size());
      for (int position : remaining) {
        if (all[static_cast<std::size_t>(position)].poseIndex != reportPose) {
          kept.push_back(position);
        }
      }
      remaining.swap(kept);
    }
  }

  // Compare the policy's choice (plus certificate stations) with the report's
  // station set.
  IntVec chosenIndices;
  chosenIndices.reserve(selection.stations.size());
  for (const Station& station : selection.stations) {
    chosenIndices.push_back(station.poseIndex);
  }
  std::sort(chosenIndices.begin(), chosenIndices.end());
  chosenIndices.erase(std::unique(chosenIndices.begin(), chosenIndices.end()),
                      chosenIndices.end());
  selection.sameSetAsReport = chosenIndices == reportIndices;
  // Design 03 §2 constraint 7: the report's globalCoverage is a proven lower
  // bound for this trajectory only when every report station is actually
  // visited (report set is a subset of the visited set). std::includes requires
  // both ranges sorted (they are) and treats an empty report as a subset of
  // anything, which is exactly the intended semantics.
  selection.reportSetIsSubset =
      std::includes(chosenIndices.begin(), chosenIndices.end(),
                    reportIndices.begin(), reportIndices.end());
  // The same two de-duplicated vectors answer "how much bigger" -- the counts
  // exist so the `coverage_lower_bound` warning can turn the gap into a
  // subtraction instead of leaving the reader to compare station lists.
  selection.visitedPoseCount = chosenIndices.size();
  selection.reportPoseCount = reportIndices.size();
  return selection;
}

Trajectory Planner::plan(const std::vector<DetectionTarget>& targets,
                         const PoseVec& poses, const Scene& scene,
                         PlannerPolicy& policy) {
  // Reset attribution counters for this run only (design 03 §3 item 8).
  timing_ = PlanTiming{};
  collisionSources_.clear();
  collisionScope_.clear();
  collisionUnmodeledEntities_.clear();
  collisionProofStatus_ = "partial";
  planningStart_ = std::chrono::steady_clock::now();
  planningDeadlineEnabled_ = settings_.maxPlanningTimeS > 0.0;
  planningDeadline_ = planningDeadlineEnabled_
                          ? planningStart_ + std::chrono::duration_cast<
                                std::chrono::steady_clock::duration>(
                                std::chrono::duration<double>(
                                    settings_.maxPlanningTimeS))
                          : std::chrono::steady_clock::time_point{};
  CheckPlanningDeadline("plan_start");
  // A policy may hold sampling state (RlPolicy's epsilon-greedy RNG). Without
  // this hook that state carried over between plan() calls, so the same input
  // and the same policy produced a different station set the second time --
  // breaking the "same input, same output" contract the golden gate relies on.
  policy.ResetEpisode();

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
  // T04-2c: reject the axis configurations this planner cannot represent BEFORE
  // any work is done (no trajectory is produced on the error path).
  ValidateExternalAxes();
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

  // --- L1 candidate set (T04-2c: pose x external-axis grid expansion) -----
  // With no enabled external axis this is the report station list verbatim and
  // produces no warnings, so the axis-free trajectory stays bit-identical.
  int ikSolveCount = 0;
  StringVec candidateWarnings;
  const std::vector<Station> candidates =
      BuildStationCandidates(poses, &ikSolveCount, &candidateWarnings);
  CheckPlanningDeadline("station_candidates_complete");
  for (const std::string& warning : candidateWarnings) {
    trajectory.warnings.push_back(warning);
  }

  // --- L1 + policy replay -------------------------------------------------
  const Selection selection =
      SelectStations(targets, poses, policy, totalWeight, candidates);
  CheckPlanningDeadline("station_selection_complete");

  if (selection.stations.empty()) {
    trajectory.orderingMethod = "none";
    trajectory.warnings.push_back("no_station_selected: the policy selected no "
                                  "measurement station");
  }
  if (selection.policyStoppedEarly) {
    trajectory.warnings.push_back(
        "policy_stopped_early: decide() returned -1 while candidates remained");
  }
  if (selection.certificateStationsAppended > 0) {
    std::ostringstream certificate;
    certificate << "coverage_certificate_stations_appended: count="
                << selection.certificateStationsAppended
                << " (zero-gain report stations replayed so the coverage "
                   "report's global_coverage remains a proven lower bound; "
                   "these were policy refusals, not new decisions)";
    trajectory.warnings.push_back(certificate.str());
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
    const bool wantsNearest =
        method == "nearest_neighbor+2opt" ||
        (method == "auto" && ordered.size() > kExactOrderingLimit);
    const bool wantsExact =
        method == "held_karp" ||
        (method == "auto" && ordered.size() <= kExactOrderingLimit);
    // A joint-aware cost needs a joint configuration for every station on the
    // route; if even one is missing the axis-free ordering is used unchanged.
    bool jointAware = !candidateJoints_.empty() && !ordered.empty() &&
                      EnabledExternalAxes().empty() &&
                      (wantsNearest || wantsExact);
    if (jointAware) {
      for (const Station& station : ordered) {
        if (!station.hasSeedQ ||
            station.seedQ.size() != static_cast<Eigen::Index>(chain_.dof())) {
          jointAware = false;
          break;
        }
      }
    }
    StationOrdering ordering;
    if (jointAware) {
      const std::size_t count = ordered.size();
      std::vector<std::vector<double>> cost(
          count, std::vector<double>(count, 0.0));
      std::vector<std::vector<double>> jointJump(
          count, std::vector<double>(count, 0.0));
      const std::vector<ChainJoint>& joints = chain_.joints();
      const double twoPi = 2.0 * 3.14159265358979323846;
      // Robot-size-derived scale: a longer arm tolerates more joint travel per
      // millimetre of tool path, and the ratio stays dimensionless.
      const double jointWeightMmPerRad =
          kReachJointWeight *
          ArmReachMm(chain_, settings_);
      for (std::size_t i = 0; i < count; ++i) {
        for (std::size_t j = i + 1; j < count; ++j) {
          double jointSquared = 0.0;
          double worstJoint = 0.0;
          for (std::size_t axis = 0; axis < joints.size(); ++axis) {
            double delta =
                ordered[i].seedQ[static_cast<Eigen::Index>(axis)] -
                ordered[j].seedQ[static_cast<Eigen::Index>(axis)];
            if (joints[axis].qMax - joints[axis].qMin >= twoPi - 1e-6) {
              delta = std::remainder(delta, twoPi);
            }
            jointSquared += delta * delta;
            worstJoint = std::max(worstJoint, std::abs(delta));
          }
          const double tcp = (positions[i] - positions[j]).norm();
          const double blended =
              tcp + jointWeightMmPerRad * std::sqrt(jointSquared);
          cost[i][j] = blended;
          cost[j][i] = blended;
          // Primary metric: the largest single-joint change between the two
          // stations -- exactly the jump the operator sees reported.
          jointJump[i][j] = worstJoint;
          jointJump[j][i] = worstJoint;
        }
      }
      // Minimise the largest joint jump first so a chain of nearby stations
      // is not reordered into a back-and-forth route just to shave total
      // travel; ties fall back to the blended edge sum.
      ordering = OrderStationsMinMaxEdgeByCost(
          positions, jointJump, cost,
          wantsExact ? "held_karp" : "nearest_neighbor+2opt");
    } else {
      ordering = OrderStations(positions, method, kExactOrderingLimit);
    }
    trajectory.orderingMethod = ordering.method;
    std::vector<Station> reordered;
    reordered.reserve(ordered.size());
    for (int position : ordering.order) {
      reordered.push_back(ordered[static_cast<std::size_t>(position)]);
    }
    ordered.swap(reordered);
    trajectory.totalTravelMm = ordering.travelMm;
  }

  // --- IK pre-pass: which report stations can actually be EXECUTED --------
  // The coverage claim below must describe the stations that run, not the ones
  // the policy picked, so survivorship has to be known before the claim is made.
  // Solving here is bit-identical to solving inside the waypoint loop: same
  // traversal order, same `seed` chaining (`seed = q` after each success, never
  // touched on a failure), same three-seed fallback -- so `ik_solve_count` and
  // every emitted configuration are unchanged. Golden trajectories therefore
  // keep byte-identical JSON.
  std::vector<char> stationAlive(ordered.size(), 1);
  std::vector<VecXd> stationQ(ordered.size());
  bool stationDropped = false;
  double allGainSum = 0.0;
  double aliveGainSum = 0.0;
  VecXd seed = VecXd::Zero(static_cast<Eigen::Index>(chain_.dof()));
  for (std::size_t index = 0; index < ordered.size(); ++index) {
    CheckPlanningDeadline("ik_prepass");
    const Station& station = ordered[index];
    allGainSum += station.gain;
    VecXd q;
    if (station.jointsSolved) {
      // T04-2c: the configuration validated during station selection IS the
      // configuration that is executed. Re-solving here with a different warm
      // start could land in another IK branch whose collision verdict was never
      // checked, which is exactly the kind of silent divergence a verification
      // tool must not introduce.
      q = station.q;
    } else if (station.hasSeedQ && station.seedQ.size() == chain_.dof() &&
               chain_.withinLimits(station.seedQ) &&
               [&]() {
                 const Pose achieved = chain_.forwardKinematics(station.seedQ);
                 return (achieved.position - station.pose.position).norm() <=
                            kIkPositionToleranceMm &&
                        achieved.orientation.angularDistance(
                            station.pose.orientation) <=
                            kIkOrientationToleranceRad;
               }()) {
      // The candidate generator already knows a joint configuration that
      // reaches this pose exactly.  Accepting it after the same limits + pose
      // tolerance check keeps the reachability guarantee the sampler proved;
      // without this hint local IK could miss the branch and drop the station.
      q = station.seedQ;
    } else if (!SolveStationJoints(station.pose, seed, &ikSolveCount, &q)) {
      std::ostringstream out;
      out << "ik_unreachable: candidate_pose_index=" << station.poseIndex
          << " (station dropped from the trajectory)";
      trajectory.warnings.push_back(out.str());
      stationDropped = true;
      stationAlive[index] = 0;
      continue;
    }
    stationQ[index] = q;
    aliveGainSum += station.gain;
    seed = q;
  }
  int executedStations = 0;
  for (char alive : stationAlive) executedStations += alive != 0 ? 1 : 0;
  const int droppedStations =
      static_cast<int>(ordered.size()) - executedStations;

  // --- Coverage: proven lower bound vs. diagnostic estimate ---------------
  // Design 03 §2 constraint 7. `report_.globalCoverage` describes the report's
  // station set, so it describes THIS trajectory only when every report station
  // was both SELECTED and EXECUTED. Two independent ways to lose that, and they
  // are not the same event:
  //   * selection_not_superset -- the policy visited fewer stations than the
  //     report scored (a station was filtered out before the policy saw it);
  //   * station_dropped        -- the policy selected it, but no IK branch
  //     reached it, so it never ran.
  // Both retract the claim; only the second also shrinks the gain base that the
  // cumulative curve is normalised by. Collapsing them into one message would
  // put a cause in the text that is false for the other path.
  bool coverageProven = false;
  double coverageValue = 0.0;
  std::string unverifiedCauses;
  if (selection.reportSetIsSubset) {
    // Proven floor: coverage is monotone non-decreasing in the visited pose set
    // (union only grows), and visited ⊇ report, so true coverage >= report
    // value. Use it directly as a lower bound.
    coverageValue = report_.globalCoverage;
    coverageProven = true;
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
    coverageValue = std::max(0.0, estimate);
    unverifiedCauses = "selection_not_superset";
  }
  if (droppedStations > 0) {
    // A dropped station is still part of the figure that was just adopted, so
    // the claim is retracted proportionally to the gain that actually ran. This
    // is an ESTIMATE and is labelled as one: assuming removed gain maps linearly
    // to removed coverage is the simplest defensible reading, and the true value
    // is unknowable without re-evaluating the coverage of the executed set.
    // The linear reading errs in BOTH directions, so this number is neither a
    // lower nor an upper bound: a dropped high-gain station whose points were
    // also witnessed by a surviving station barely moves true coverage (the
    // estimate UNDER-shoots), while dropping the only witness for its points
    // removes more than its gain share (the estimate OVER-shoots). Do not let a
    // caller bracket `valid` with it -- it is diagnosis, and the only reason it
    // is not left at the report's value is that the trajectory would otherwise
    // contradict its own cumulative curve.
    // Behaviour change, and the reason for the pre-pass: without it the number
    // stayed at the report's value while the emitted cumulative curve ended
    // lower, i.e. the trajectory contradicted itself and said nothing.
    coverageValue *= allGainSum > 0.0 ? aliveGainSum / allGainSum : 0.0;
    coverageProven = false;
    unverifiedCauses = unverifiedCauses.empty()
                           ? "station_dropped"
                           : unverifiedCauses + ",station_dropped";
  }
  trajectory.globalCoverage = coverageValue;
  if (!coverageProven) {
    // The labels below are only emitted for the reachable causes. Somewhere in
    // here sits `coverage_lower_bound`, which needs the visited set to be a
    // STRICT SUPERSET of the report set -- CONTRACT-UNREACHABLE (2026-11-29,
    // proven while auditing this label): `BuildStationCandidates` builds the
    // candidate list FROM `report_.selectedPoseIndices`, so every station the
    // policy can pick has a report index and `chosen ⊆ report` holds by
    // construction. With both vectors de-duplicated and sorted,
    // `std::includes(chosen, report)` is therefore equivalent to
    // `chosen == report`, i.e. to `sameSetAsReport`. That branch can only fire
    // if the candidate set ever gains a pose the report never scored: a
    // contract change, not a scenario. Keep it as a sentinel (same family as
    // `precise_recheck_collision` / `shortcut_rejected`), never as a state a
    // user can reach. Its two counts stay because they ARE the evidence:
    // `visited > reported` is the arithmetic shape of the broken contract, and
    // they come from the same de-duplicated vectors that decide the subset
    // test, so the numbers cannot drift from the verdict.
    if (selection.reportSetIsSubset && !selection.sameSetAsReport) {
      std::ostringstream lowerBound;
      lowerBound << "coverage_lower_bound: visited="
                 << selection.visitedPoseCount
                 << " reported=" << selection.reportPoseCount
                 << " (the visited station set is a strict superset of the "
                    "coverage report's; global_coverage is a proven lower "
                    "bound, and this should be impossible -- treat as a defect)";
      trajectory.warnings.push_back(lowerBound.str());
    }
    std::ostringstream out;
    out << std::fixed << std::setprecision(6)
        << "coverage_unverified: cause=" << unverifiedCauses
        << " global_coverage=" << trajectory.globalCoverage
        << " dropped=" << droppedStations
        << " executed=" << executedStations
        << " (an estimate over the stations that actually ran; it may "
           "over- or under-estimate, so it cannot be used to claim valid)";
    trajectory.warnings.push_back(out.str());
  }

  // --- Waypoints ----------------------------------------------------------
  bool stationConfigurationFree = true;

  Pose previousPose;
  bool havePrevious = false;
  double cumulativeGain = 0.0;
  double cumulativeCoverage = 0.0;
  double travelSum = 0.0;

  // The report stores per-pose gains as weighted counts ("gain at the moment of
  // selection"). Re-normalising by the gain that EXECUTED keeps the cumulative
  // curve proportional to the real marginal gains AND exact at both endpoints:
  // the last surviving station must land on `globalCoverage`, and it can only do
  // so if the denominator excludes the stations that never ran. Using the total
  // selected gain instead caps the curve at `aliveGainSum / allGainSum` and the
  // trajectory then contradicts its own `global_coverage` -- which is exactly
  // the defect this denominator exists to prevent. A gain is weight*quality, so
  // a raw gain/totalWeight ratio would under-report whenever quality < 1.
  double totalGainSum = aliveGainSum;

  for (std::size_t index = 0; index < ordered.size(); ++index) {
    if (stationAlive[index] == 0) continue;  // dropped in the IK pre-pass
    const Station& station = ordered[index];
    const VecXd& q = stationQ[index];
    Waypoint waypoint;
    waypoint.q = q;
    // Contract §2 constraint 3: sensorPose is exactly FK(q) (tool included);
    // with enabled external axes it is applyExternalAxes(FK(q), axisValues),
    // because the axis motion is layered on the flange and never folded into q.
    waypoint.sensorPose = SensorPoseFor(q, station.axisValues);
    waypoint.externalAxisValues = station.axisValues;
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
    trajectory.waypoints.push_back(waypoint);
  }

  // Travel is measured on the actual visit order (the L2 value uses sensor
  // positions too, but recomputing here keeps the two paths in sync).
  trajectory.totalTravelMm = travelSum;

  // --- L3: station configurations + inter-station segments ---------------
  // Waypoint 0's verdict is remembered: it IS the start of segment 0, so the
  // segment loop can reuse it instead of issuing the same query twice, and it can
  // still refuse to search from a configuration that is known to collide.
  bool stationStartColliding = false;
  int stationBranchesTried = 0;
  CollisionHit stationStartHit;
  if (settings_.requireCollisionFree && !trajectory.waypoints.empty()) {
    Waypoint& first = trajectory.waypoints.front();
    const CollisionHit firstHit =
        QueryConfiguration(first.q, first.externalAxisValues,
                           settings_.validateMode, PassKind::kValidate);
    const bool collides = firstHit.collided;
    if (collides) {
      // T04-2d (design 03 §3 rule 11): a colliding station configuration is not
      // by itself proof that the station is unusable -- the same sensor pose can
      // have another IK branch that is free. The repair is lazy: it only runs
      // here because the query above already proved a collision, so the happy
      // path pays nothing and `collision_query_calls` (part of the frozen
      // trajectory JSON) does not move. Waypoint 0 is the only station that can
      // still be re-configured at this point: every later waypoint is pinned by
      // the incoming segment that precedes it.
      VecXd repaired = VecXd::Zero(static_cast<Eigen::Index>(chain_.dof()));
      int branchesTried = 0;
      if (SolveStationJointsFree(first.sensorPose, first.q,
                                 first.externalAxisValues, &repaired,
                                 &branchesTried, &ikSolveCount)) {
        std::ostringstream out;
        out << "station_branch_repaired: waypoint=0 branches_tried="
            << branchesTried
            << " (the warm-start branch collides; a free IK branch of the same "
               "sensor pose was used instead)";
        trajectory.warnings.push_back(out.str());
        first.q = repaired;
        // Contract §2 constraint 3: sensorPose is exactly FK(q) (with the axis
        // motion layered on the flange). Recomputing keeps that identity exact
        // for the new branch instead of inheriting the old branch's pose.
        first.sensorPose = SensorPoseFor(repaired, first.externalAxisValues);
      } else {
        stationConfigurationFree = false;
        stationStartColliding = true;
        stationBranchesTried = branchesTried;
        stationStartHit = firstHit;
        std::ostringstream out;
        out << "station_collision: waypoint=0 configuration is already in "
               "collision (branches_tried="
            << branchesTried << ", no free IK branch for this sensor pose)";
        trajectory.warnings.push_back(out.str());
      }
    }
  }

  bool allSegmentsFree = true;
  int blockedSegments = 0;
  // Why the blocked segments are blocked. Used by the aggregate
  // `collision_detected` warning (E3), which must NOT tell the user to "use the
  // RRT fallback" when the fallback is disabled, already spent, or proved
  // useless.
  bool anyEndpointInfeasible = false;
  bool anyExhausted = false;
  bool anyPathsAllRejected = false;
  bool anyReturnedEarly = false;

  // Rebuild the waypoint/segment chain so an RRT-replaced segment can splice in
  // transition waypoints while keeping segments.size() == waypoints.size() - 1.
  std::vector<Waypoint> finalWaypoints;
  std::vector<TrajectorySegment> finalSegments;
  if (!trajectory.waypoints.empty()) {
    finalWaypoints.push_back(trajectory.waypoints.front());
    for (std::size_t i = 1; i < trajectory.waypoints.size(); ++i) {
      CheckPlanningDeadline("segment_planning");
      const Waypoint& from = trajectory.waypoints[i - 1];
      // T04-2d: the target is a mutable COPY because a lazy branch repair may
      // replace its joint configuration. It stays byte-identical to the original
      // waypoint unless a repair actually happens.
      Waypoint target = trajectory.waypoints[i];
      const VecXd& qFrom = from.q;
      const ExtendedConfig fromConfig{qFrom, from.externalAxisValues};
      ExtendedConfig toConfig{target.q, target.externalAxisValues};
      // Equal axis values (always the case when no axis is enabled) degenerate
      // the extended space to the joint space: the joint-only routines are then
      // used verbatim so the RNG stream, the query counts and every diagnostic
      // string stay identical to T04-2a/2b.
      const bool sameAxisValues =
          from.externalAxisValues == target.externalAxisValues;
      // The index is needed by the check itself (the sampling-cap diagnostic is
      // per segment), and it is just `finalSegments.size()` -- a pure read, so
      // hoisting it above the call changes nothing.
      const std::size_t segIndex = finalSegments.size();
      SegmentCheck check = CheckExtendedSegment(
          fromConfig, toConfig, static_cast<int>(segIndex));

      // --- T04-2d: lazy endpoint branch repair (design 03 §3 rule 11) -------
      // A colliding endpoint is not a verdict on the station: the same sensor
      // pose can have another IK branch that is free (the warm start picks the
      // first branch that converges, not the first that is free). The repair runs
      // only inside a segment that is already blocked, so the happy path issues
      // no extra query and `collision_query_calls` -- frozen into the trajectory
      // JSON -- does not move.
      std::string endpointDiagnostic;
      if (settings_.requireCollisionFree && !check.collisionFree) {
        const CollisionHit goalHit =
            QueryConfiguration(toConfig.q, toConfig.axisValues,
                               settings_.validateMode, PassKind::kValidate);
        if (goalHit.collided) {
          VecXd repaired = VecXd::Zero(static_cast<Eigen::Index>(chain_.dof()));
          int branchesTried = 0;
          // Warm start = the configuration the original station solve used (the
          // previous waypoint), so the branch that is already known to collide is
          // the first one tried and the order stays the T04-2a one.
          if (SolveStationJointsFree(target.sensorPose, fromConfig.q,
                                     toConfig.axisValues, &repaired,
                                     &branchesTried, &ikSolveCount)) {
            target.q = repaired;
            // Contract §2 constraint 3: sensorPose IS FK(q); recomputing keeps
            // that identity exact for the new branch instead of inheriting the
            // old branch's pose (the branches agree only to the IK tolerance).
            target.sensorPose =
                SensorPoseFor(repaired, target.externalAxisValues);
            toConfig = ExtendedConfig{target.q, target.externalAxisValues};
            // MANDATORY: `check` is the verdict for `toConfig`. Rebuilding the
            // configuration without recomputing the verdict would leave
            // `segment.diagnostics` describing a configuration that is no longer
            // in the trajectory, and `maxJointSpanRad` measuring a span that is
            // no longer travelled. The dependency is one-way and total: config
            // changes -> check changes, in the same statement block.
            check = CheckExtendedSegment(fromConfig, toConfig,
                                         static_cast<int>(segIndex));
            // T1: the travel figure belongs to the waypoint that is actually
            // emitted, so it is recomputed ONCE, here, where the pose changes.
            // The station table computed it between the ORIGINAL branch poses;
            // the IK branches agree only to the solver tolerance, so after a
            // repair the stored number no longer measures the motion that is
            // travelled. Done at the mutation site (not at the two emission
            // sites) so an unrepaired waypoint keeps its original value and no
            // code path can forget to refresh it.
            target.travelFromPrevMm =
                (target.sensorPose.position -
                 finalWaypoints.back().sensorPose.position)
                    .norm();
            std::ostringstream repairedNote;
            repairedNote
                << "station_branch_repaired@seg=" << segIndex
                << " branches_tried=" << branchesTried
                << " (the warm-start branch of the goal station collides; a "
                   "free IK branch of the same sensor pose was used instead)";
            trajectory.warnings.push_back(repairedNote.str());
          } else {
            std::ostringstream out;
            out << "rrt_goal_in_collision@seg=" << segIndex
                << " branches_tried=" << branchesTried << " "
                << FormatCollisionProbe(1.0, goalHit);
            endpointDiagnostic = out.str();
          }
        } else if (segIndex > 0 || stationStartColliding) {
          // Segment i starts at station waypoint i. A repair there would move a
          // configuration that an already finalised segment has consumed, so it
          // is deliberately not attempted (rule 11: no cross-segment repair) --
          // `branches_tried=0` says exactly that. At segIndex 0 the start IS
          // waypoint 0: its verdict, its probe payload and the number of branches
          // the repair already tried there are REUSED instead of re-measured
          // (same configuration, same mode, same answer -- a second query would be
          // the same fact charged twice).
          const CollisionHit startHit =
              segIndex == 0
                  ? stationStartHit
                  : QueryConfiguration(fromConfig.q, fromConfig.axisValues,
                                       settings_.validateMode,
                                       PassKind::kValidate);
          if (startHit.collided) {
            std::ostringstream out;
            out << "rrt_start_in_collision@seg=" << segIndex
                << " branches_tried="
                << (segIndex == 0 ? stationBranchesTried : 0) << " "
                << FormatCollisionProbe(0.0, startHit);
            endpointDiagnostic = out.str();
          }
        }
      }

      // Axis values are carried alongside the joint path in both cases, so the
      // splicing code below has exactly one shape.
      const auto toExtended = [&](const std::vector<VecXd>& jointPath) {
        std::vector<ExtendedConfig> out;
        out.reserve(jointPath.size());
        for (const VecXd& q : jointPath) {
          out.push_back(ExtendedConfig{q, from.externalAxisValues});
        }
        return out;
      };
      const auto toJoint = [](const std::vector<ExtendedConfig>& path) {
        std::vector<VecXd> out;
        out.reserve(path.size());
        for (const ExtendedConfig& config : path) out.push_back(config.q);
        return out;
      };

      if (!check.collisionFree && settings_.enableRrtFallback &&
          settings_.rrtMaxIterations > 0) {
        // Per-segment derived seed: changing one segment must not perturb the
        // random stream of the others (design 03 §3 item 7). Retry attempt 0 uses
        // this seed verbatim, so a first-attempt success is bit-identical to
        // T04-2b.
        const std::uint32_t subSeed =
            settings_.seed ^
            (static_cast<std::uint32_t>(i - 1) * 2654435761u);
        const int budget = std::max(0, settings_.rrtMaxIterations);

        bool replaced = false;
        int spent = 0;         // iterations actually consumed, across attempts
        // Captured at the fail-closed break ONLY (see `lastZeroProgress` below).
        // -1 means "never captured": if the level-4 label ever prints -1 the
        // ladder reached it without going through that break, which is itself a
        // finding. A hoisted running value would silently print "the previous
        // attempt's count" the first time an assignment was missed.
        int lastZeroProgressIterations = -1;
        int attempts = 0;
        int produced = 0;      // paths the search produced (before validation)
        bool anyRejected = false;  // terminal validation refused a produced path

        // Rule 10: a path that fails terminal validation must NOT end the
        // segment. Keep searching with the budget that is left, deriving a fresh
        // sub-seed per attempt (a new random stream, same deterministic
        // derivation), until either a path passes validation or the budget is
        // genuinely exhausted.
        while (endpointDiagnostic.empty() && !replaced && spent < budget) {
          const std::uint32_t attemptSeed =
              subSeed ^
              (static_cast<std::uint32_t>(attempts) * kRrtAttemptSalt);
          const int remaining = budget - spent;
          int iterations = 0;
          std::vector<ExtendedConfig> rrtPath =
              sameAxisValues
                  ? toExtended(PlanRrtConnect(qFrom, toConfig.q, attemptSeed,
                                              &iterations, remaining))
                  : PlanRrtConnectExtended(fromConfig, toConfig, attemptSeed,
                                           &iterations, remaining);
          spent += iterations;
          ++attempts;
          if (iterations <= 0) {
            // Capture point and decision point are the same line on purpose: the
            // value cannot drift away from the condition that gives it meaning.
            lastZeroProgressIterations = iterations;
            break;   // fail-closed; see the proof below
          }
          // Why this break is not dead code, and why it cannot fire in `plan()`
          // (design 03 §3.2 -- read this before deleting it):
          //
          //   MAIN LINE. The `while` condition is `spent < budget`, so on entry
          //   `remaining = budget - spent >= 1`. Both `PlanRrtConnect` and
          //   `PlanRrtConnectExtended` have the same loop head,
          //   `for (iteration = 0; iteration < budget; ++iteration)` with
          //   `if (iterations) ++(*iterations);` as its first statement, so ANY
          //   entry into the body consumes at least one iteration. A return with
          //   `iterations == 0` therefore requires never entering the loop, i.e.
          //   one of the early returns placed before it. There are three:
          //     1. `dof == 0 || qStart.size() != qGoal.size() || size != dof`
          //        -- `dof == 0` fails `plan()` earlier, and a size mismatch is
          //        already rejected by `CheckExtendedSegment` (called above,
          //        unconditionally) which throws `kInternal`;
          //     2. `axisCount == 0` -- the caller only reaches the extended
          //        routine under `!sameAxisValues`, which requires a non-empty
          //        axis vector on at least one side; with no enabled axis both
          //        sides are empty and the joint-only routine is used instead;
          //     3. `start/goal.axisValues.size() != axisCount` -- the station
          //        grid is generated FROM `EnabledExternalAxes()` (one value per
          //        enabled axis, or a single `limitMin` when the search is off),
          //        the repair block never changes the width, and RRT nodes are
          //        written with exactly `axisCount` values by `fromZ`.
          //   Those three are the only channels, so the guard cannot fire. It
          //   stays because a `while` around a routine that may return having
          //   done nothing must be fail-closed: without it, a broken invariant
          //   becomes an infinite loop instead of a reported defect. If it ever
          //   fires, one of the three above has been broken, and the ladder
          //   reports it -- `rrt_paths_all_rejected` if an earlier attempt had
          //   produced a path that terminal validation refused, otherwise
          //   `rrt_search_returned_early`. Both name the invariant, from whatever
          //   state the segment happens to be in.
          if (rrtPath.empty()) continue;  // this attempt used up its share
          ++produced;

          std::vector<ExtendedConfig> chosenPath = rrtPath;
          bool validated = false;
          // S1: whether THIS attempt's smoothed path failed terminal validation.
          // The verdict is recorded here but reported only after the source path
          // has been validated on its own (see below) -- the timing of the write
          // is the whole point.
          bool shortcutDropped = false;
          if (settings_.shortcutIterations > 0) {
            const std::uint32_t shortcutSeed = attemptSeed ^ 0x9e3779b9u;
            std::vector<ExtendedConfig> smoothed =
                sameAxisValues
                    ? toExtended(ShortcutPath(toJoint(rrtPath), shortcutSeed))
                    : ShortcutExtendedPath(rrtPath, shortcutSeed);
            if (smoothed.size() < rrtPath.size()) {
              const bool smoothedValid =
                  sameAxisValues
                      ? ValidateJointPath(toJoint(smoothed),
                                          settings_.validateMode,
                                          PassKind::kValidate)
                      : ValidateExtendedPath(smoothed, settings_.validateMode,
                                             PassKind::kValidate);
              if (smoothedValid) {
                chosenPath = std::move(smoothed);
                validated = true;
              } else {
                // Design 03 §3 item 6 -- a downgrade, so it is a warning, not a
                // blocking diagnostic. The LABEL is not written here: at this
                // point the source path (the RRT output) has not been validated
                // yet, so `smoothedValid == false` may simply be inheriting a
                // bad edge from an input that is itself unusable. Writing now
                // would blame smoothing for a defect of the search (that is
                // exactly the mis-attribution that produced the old
                // "65/70 归因到平滑" readings). Defer to the statement after the
                // source validation below.
                shortcutDropped = true;
              }
            }
          }
          if (!validated) {
            // Design 03 §3 rule 9: the whole path is re-checked at validateMode,
            // including the bridge edge and the edges produced by the
            // connect-tolerance early return. A rejection is not a verdict, it
            // just means this attempt produced nothing usable.
            validated = sameAxisValues
                            ? ValidateJointPath(toJoint(chosenPath),
                                                settings_.validateMode,
                                                PassKind::kValidate)
                            : ValidateExtendedPath(chosenPath,
                                                   settings_.validateMode,
                                                   PassKind::kValidate);
          }
          if (!validated) {
            anyRejected = true;
            continue;
          }

          if (shortcutDropped) {
            // S1: reachable only when `smoothedValid == false && validated ==
            // true`, i.e. the smoothing output was refused while its own input
            // passed the same check. `ShortcutExtendedPath` only deletes nodes
            // (the surviving sequence is a subsequence of the input) and checks
            // every new chord at `sampleMode`, so a child that fails where the
            // parent passes cannot be explained by the geometry: the strong
            // proposition is "平滑不通过 ⟺ 输入不通过" (design 03 §3 item 6), and
            // this line is its counter-example. Kept as a SENTINEL, not as an
            // instruction: there is no setting to raise and no user action that
            // makes sense, so the text says defect.
            //
            // The proposition rests on three invariants, each of which somebody
            // could break while "optimising" the coarse tier:
            //   1. `ExtendedSampleSteps` / `InterpolateExtended` take no mode at
            //      all -- a chord's step count is mode independent;
            //   2. a mode only ever reaches `QueryConfiguration(...).collided`,
            //      i.e. the three tiers agree on the boolean (rule 9);
            //   3. the shortcut's chord check and the terminal validation call
            //      the SAME `ExtendedLineCollisionFree`.
            // If one of those stops holding this sentinel starts firing for a
            // tier disagreement instead of a defect -- which is why the two mode
            // fields are written: equal modes point at a node being replaced
            // between the two checks, different modes point at the tier
            // agreement contract. They are CONTEXT, not a causal claim; the
            // label does not say the modes caused anything.
            //
            // It was NOT always unreachable: before `1e02112` (rule 9) the input
            // path could carry unchecked edges, and the smoothing label was the
            // first one such a path ran into -- that is what the 65/70 readings
            // were attributing to smoothing. Rule 9 closing those edges is what
            // made this line a pure sentinel, so do not delete it as a dead
            // string: it is the witness for the three invariants above.
            std::ostringstream shortcutRejected;
            shortcutRejected
                << "shortcut_rejected@seg=" << segIndex
                << " attempt=" << (attempts - 1)
                << " sample_mode=" << CollisionModeToString(settings_.sampleMode)
                << " validate_mode="
                << CollisionModeToString(settings_.validateMode)
                << " (smoothed path failed terminal validation while the "
                   "source path passed -- this should be impossible, treat as a "
                   "defect; equal modes point at node mutation between checks, "
                   "different modes point at the tier-agreement contract)";
            trajectory.warnings.push_back(shortcutRejected.str());
          }

          Pose previous = finalWaypoints.back().sensorPose;
          const double inheritedCoverage =
              finalWaypoints.back().cumulativeCoverage;
          for (std::size_t k = 1; k + 1 < chosenPath.size(); ++k) {
            Waypoint transition;
            transition.q = chosenPath[k].q;
            transition.externalAxisValues = chosenPath[k].axisValues;
            transition.sensorPose =
                SensorPoseFor(chosenPath[k].q, chosenPath[k].axisValues);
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
          Waypoint goal = target;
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

        timing_.rrtIterations += spent;
        timing_.rrtPathsProduced += produced;
        // Design 03 §3 rule 10: `rrtSegments` is the evidence that the fallback
        // really replaced a segment, so it counts SUCCESSFUL replacements only --
        // never "produced a path".
        if (replaced) {
          timing_.rrtSegments += 1;
          if (anyRejected) {
            // E1: `anyRejected` must never be dropped. The segment was saved by a
            // later attempt, so this is not a failure attribution -- it is a
            // "succeeded, but the contract was violated on the way" event, which
            // is exactly the `warnings` bucket (same shape as
            // `shortcut_rejected`). Without this line the counters would report
            // `paths_produced=2, segments=1` with zero labels, i.e. one produced
            // path would vanish from the record.
            //
            // This is now the ONLY place the string `rrt_path_rejected` exists:
            // the diagnostics side folded into `rrt_search_returned_early`, so
            // one label no longer means two different things depending on the
            // bucket it was written to.
            //
            // Coverage note: no test can reach this line on the shipped
            // predicate contract, and that is a theorem rather than an
            // observation for axis-free segments -- every edge is checked with
            // `StraightLineCollisionFree(..., sampleMode, kSample)` and
            // re-validated by `ValidateJointPath` through the SAME function whose
            // step count does not depend on the mode, so a rejection would mean
            // rule 9 is broken. See
            // `test_rrt_segments_counts_only_successful_replacements`, which
            // asserts `produced == replaced` as an identity instead of pretending
            // to exercise this branch.
            std::ostringstream rejected;
            rejected << "rrt_path_rejected@seg=" << segIndex
                     << " attempts=" << attempts
                     << " paths_produced=" << produced
                     << " iterations=" << spent
                     << " (a later attempt replaced the segment)";
            trajectory.warnings.push_back(rejected.str());
          }
          continue;
        }

        // --- Explicit failure. Never return an unvalidated "success" --------
        const int startWp = static_cast<int>(finalWaypoints.size()) - 1;
        finalWaypoints.push_back(target);
        TrajectorySegment segment;
        segment.startWaypoint = startWp;
        segment.endWaypoint = startWp + 1;
        segment.cartesianLengthMm = target.travelFromPrevMm;
        segment.maxJointSpanRad = JointInfinityNorm(from.q, target.q);
        segment.collisionFree = false;
        segment.requiresRrtFallback = true;
        segment.diagnostics = check.diagnostics;
        // --- Exactly ONE main-cause label per failed segment -----------------
        // E2/(v): two labels on one segment are two conflicting instructions
        // ("raise rrt_max_iterations" vs "go find out why validation refused
        // this path"), and a reader follows whichever comes first. Secondary
        // facts ride along as fields of the ONE label instead.
        //
        // Priority: (1) endpoint infeasible -- the search never started, so no
        // amount of budget helps; (2) budget consumed -- money ran out;
        // (3) paths produced but every one rejected, budget left; (4) the search
        // returned without consuming anything -- structurally impossible, see the
        // proof at the `iterations <= 0` break above. Level (4) exists so the
        // ladder can never fall through silently: a failed segment always carries
        // exactly one `rrt_` label.
        //
        // Levels (3) and (4) look mergeable but are NOT, because the `else` would
        // then cover two states that point at two different broken invariants:
        // `!anyRejected` (one of the three starvation channels opened) and
        // `anyRejected` (rule 9 or the extended-space 1 ulp broke). A label tells
        // one story; merging lets the first story hide the second.
        if (!endpointDiagnostic.empty()) {
          // Provable infeasibility: the search was never started.
          segment.diagnostics.push_back(endpointDiagnostic);
          anyEndpointInfeasible = true;
          // E4: a station configuration that cannot exist is not "free", whatever
          // the station-level pre-check said about waypoint 0. The flag feeds
          // `valid`, and its name must describe every station, not just the first.
          stationConfigurationFree = false;
        } else if (spent >= budget) {
          // Design 03 §3 rule 10: `rrt_exhausted` may only be written when the
          // iteration budget really was consumed. `rejected_paths` absorbs the
          // "we also produced paths that were refused" fact, so it does not have
          // to occupy a second line.
          std::ostringstream exhausted;
          exhausted << "rrt_exhausted@seg=" << segIndex
                    << " iterations=" << spent << " budget=" << budget
                    << " attempts=" << attempts
                    << " rejected_paths=" << (anyRejected ? 1 : 0);
          segment.diagnostics.push_back(exhausted.str());
          anyExhausted = true;
        } else if (anyRejected) {
          // Paths were produced and every one was refused by terminal validation,
          // and the budget still had room. The `seg`-suffixed name differs from
          // the warnings-only `rrt_path_rejected` on purpose: same event family,
          // two fates ("this segment failed" vs "a later attempt rescued it"), and
          // one string must not mean both. This is the extended-space branch's
          // business -- see the 1 ulp hole documented at rule 9.
          std::ostringstream allRejected;
          allRejected << "rrt_paths_all_rejected@seg=" << segIndex
                      << " attempts=" << attempts
                      << " produced=" << produced
                      << " iterations=" << spent
                      << " budget=" << budget;
          segment.diagnostics.push_back(allRejected.str());
          anyPathsAllRejected = true;
        } else {
          // The only remaining state: the loop left through `iterations <= 0`
          // while the budget still had room, having produced nothing. Cannot
          // happen (see the proof at that break); if it does, it is a broken
          // caller invariant, not a verdict.
          //
          // The fields are chosen to be evidence, not decoration:
          // `last_iterations=0` is the direct observation "this call consumed no
          // budget", and `spent` is the segment total (which may be > 0 because an
          // EARLIER attempt did consume) -- without `spent` a reader would conclude
          // the segment never ran at all. `produced`/`rejected_paths` are NOT
          // printed here: under `!anyRejected` they are constant 0, and printing a
          // constant reads as "it tried and found nothing", which is precisely the
          // opposite of what happened (it never entered the loop).
          std::ostringstream returnedEarly;
          returnedEarly << "rrt_search_returned_early@seg=" << segIndex
                        << " attempts=" << attempts
                        << " last_iterations=" << lastZeroProgressIterations
                        << " spent=" << spent << " budget=" << budget
                        << " (PlanRrtConnect* returned without consuming its "
                           "budget; a caller invariant is broken - please "
                           "report)";
          segment.diagnostics.push_back(returnedEarly.str());
          anyReturnedEarly = true;
        }
        finalSegments.push_back(segment);
        allSegmentsFree = false;
        ++blockedSegments;
        continue;
      }


      // Plain straight-line segment: free, or the fallback is off/unavailable.
      Waypoint goal = target;
      const int startWp = static_cast<int>(finalWaypoints.size()) - 1;
      finalWaypoints.push_back(goal);
      TrajectorySegment segment;
      segment.startWaypoint = startWp;
      segment.endWaypoint = startWp + 1;
      segment.cartesianLengthMm = goal.travelFromPrevMm;
      segment.maxJointSpanRad = JointInfinityNorm(from.q, target.q);
      segment.collisionFree = check.collisionFree;
      segment.requiresRrtFallback = check.requiresRrtFallback;
      segment.diagnostics = check.diagnostics;
      if (!segment.collisionFree && !endpointDiagnostic.empty()) {
        // E4: the endpoint attribution is computed for every blocked segment,
        // whether or not the fallback is enabled. With the fallback off this is
        // the ONLY way the user learns that the station configuration itself
        // collides instead of just "some segment is blocked" -- and it costs
        // nothing on the happy path, because a free segment never runs the probe.
        segment.diagnostics.push_back(endpointDiagnostic);
        anyEndpointInfeasible = true;
        stationConfigurationFree = false;
      }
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

  // --- An estimate is never a verdict (STRUCTURAL) -------------------------
  // `coverageProven` is written twice below -- once inside `coverageOk`, once
  // on the shortfall guard -- and both are load-bearing:
  //   * drop it from `coverageOk` and an ESTIMATED `global_coverage` that
  //     happens to clear `target_coverage` rescues `valid`, which is the one
  //     thing `coverage_unverified` exists to prevent;
  //   * drop it from the guard and an estimate BELOW target gets reported as
  //     `coverage_shortfall`, i.e. as "proven insufficient" -- a proof nobody
  //     holds.
  // Neither half is enforced by the type system or by a single call site, so a
  // rewrite that loses one `&&` silently promotes an estimate to a judgement.
  // The dropped-station fixture pins the second half: it sits at 0.5 with
  // target 1.0 and must NOT emit `coverage_shortfall`
  // (`test_an_unreachable_station_is_reported_and_dropped`).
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
    // E3: the neutral trunk plus a cause-specific suffix. "…and require the
    // T04-2b RRT fallback" was false in three different states: the fallback was
    // switched off by the caller, it already ran and ran out, or it was proved
    // useless (the station configuration cannot exist). Sending the user to "use
    // the fallback" in all three is the same misattribution this round is
    // cleaning out of the diagnostics -- the warning is the CLI's main output, so
    // it has to carry the same truth.
    std::string cause;
    if (!settings_.enableRrtFallback || settings_.rrtMaxIterations <= 0) {
      cause = "disabled by settings";
    } else if (anyEndpointInfeasible) {
      cause = "proved infeasible - see segment diagnostics";
    } else if (anyExhausted) {
      cause = "exhausted budget";
    } else if (anyPathsAllRejected) {
      // Reachable only through the extended-space 1 ulp hole, so it reads like a
      // defect too -- but it is not "the search never ran", so it gets its own
      // suffix instead of borrowing the one below.
      cause = "all produced paths were rejected - see segment diagnostics";
    } else if (anyReturnedEarly) {
      // A search that returned without consuming its budget is not a user
      // problem: the suffix must not suggest one. It points at the defect.
      cause = "a caller invariant is broken - see segment diagnostics";
    } else {
      cause = "see segment diagnostics";
    }
    std::ostringstream out;
    out << "collision_detected: " << blockedSegments << " of "
        << trajectory.segments.size()
        << " segments are not collision free (RRT fallback: " << cause << ")";
    trajectory.warnings.push_back(out.str());
  }

  // `valid` is the sampled-planning feasibility result. It deliberately does
  // not require a complete collision proof: pointwise configuration checks do
  // not execute strict swept CCD, and optional tool/ball-cage geometry may be
  // absent. Those limitations remain explicit in collisionProofStatus,
  // collisionUnmodeledEntities and the warnings below, so callers cannot treat
  // a feasible sampled plan as a complete continuous no-collision certificate.
  //
  // `requireCollisionFree` is NOT a term here on purpose: with the check
  // switched off, `true` is the correct answer to the question that was asked
  // (the E6/E8 block below says out loud that it is not a certificate).
  // Folding the flag into the conjunction made every opt-out plan
  // `valid=false` and contradicted the comment it shipped with.
  trajectory.valid = allSegmentsFree && coverageOk && coverageProven &&
                     !stationDropped && stationConfigurationFree &&
                     trajectory.measurementStationCount > 0;

  // --- E6/E8: `valid=true` must never be vacuous --------------------------
  // `valid` means "this trajectory is collision free". There are two states in
  // which that sentence is not supported by any measurement, and both used to be
  // silent:
  //   E6 -- the caller switched the check off (`requireCollisionFree=false`);
  //   E8 -- there is nothing to check (`0` collision triangles: an empty or
  //         workpiece-less scene makes every query trivially "free").
  // The `valid` FLAG keeps its documented meaning (with the check off, `true` is
  // the correct answer to the question that was asked); what changes is that the
  // report now says out loud that it is not a certificate. Without these two
  // lines a consumer reading `valid` alone cannot tell a verified trajectory from
  // an unchecked one -- a fail-open default, which is the same defect class as
  // §2.0's "verification thresholds must not collapse into tautologies".
  if (!settings_.requireCollisionFree) {
    trajectory.warnings.push_back(
        "collision_check_disabled: valid=true was computed with collision "
        "checking off (require_collision_free=false); the trajectory is not "
        "certified collision free");
  }
  if (collisionTriangleCount() == 0) {
    trajectory.warnings.push_back(
        "no_collision_geometry: the scene contains 0 collision triangles, so "
        "collision_free=true is vacuous (valid is not a collision certificate)");
  }
  if (!collisionUnmodeledEntities_.empty()) {
    trajectory.warnings.push_back(
        "collision_proof_partial: unmodeled collision entities prevent a "
        "complete no-collision proof");
  }

  trajectory.ikSolveCount = ikSolveCount;
  // Every collision query issued during plan() flows through QueryConfiguration,
  // which increments timing_.collisionQueryCalls exactly once per query.
  trajectory.collisionQueryCount = timing_.collisionQueryCalls;
  trajectory.collisionProofStatus = collisionProofStatus_;
  trajectory.collisionSources = collisionSources_;
  trajectory.collisionScope = collisionScope_;
  trajectory.collisionUnmodeledEntities = collisionUnmodeledEntities_;
  if (!settings_.requireCollisionFree) {
    trajectory.collisionProofStatus = "partial";
    trajectory.collisionUnmodeledEntities.push_back(
        "collision_check_disabled_by_settings");
  }
  return trajectory;
}

}  // namespace inspect_studio
