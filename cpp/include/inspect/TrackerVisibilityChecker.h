// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Fixed-stereo Tracker visibility hard filter (architecture §4.1, research
// §2.2 ideas 3-4). Runs BEFORE IK and coverage evaluation; rejected poses never
// enter the coverage numerator. Includes marker projection, FOV, occlusion
// raycasts (via ComputeBackend), N_min, non-coplanarity, FIM/GDOP and optional
// probabilistic visibility.

#ifndef INSPECT_TRACKER_VISIBILITY_CHECKER_H_
#define INSPECT_TRACKER_VISIBILITY_CHECKER_H_

#include "inspect/ComputeBackend.h"
#include "inspect/ConfigResolution.h"
#include "inspect/Scene.h"
#include "inspect/Types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace inspect_studio {

class RayCaster;

/// Per-pose Tracker verdict. The five base fields match the class diagram in
/// architecture §3.1; the remaining fields expose FIM/GDOP diagnostics that
/// the Planner can consume as P(tracker_valid | pose).
struct VisibilityResult {
  bool ok = false;
  StringVec visibleMarkerIds;
  int count = 0;
  bool nonCoplanar = false;
  std::string failReason = "";  // "" | vis_occluded | vis_count | ...

  double probability = 0.0;      // P(tracker_valid | pose), probabilistic mode
  int rank = 0;                  // rank of the Fisher information matrix
  double logDetFim = 0.0;        // log det(J^T J)
  double gdop = 0.0;             // sqrt(trace(FIM^-1))
  double minEigenvalueMm = 0.0;  // sqrt of smallest covariance eigenvalue
  std::string backendName = "none";
  EffectiveThresholds effectiveThresholds;

  nlohmann::json ToJson() const {
    nlohmann::json ids = nlohmann::json::array();
    for (const std::string& id : visibleMarkerIds) ids.push_back(id);
    return {{"ok", ok},
            {"visible_marker_ids", ids},
            {"count", count},
            {"non_coplanar", nonCoplanar},
            {"fail_reason", failReason},
            {"probability", probability},
            {"fim_rank", rank},
            {"log_det_fim", logDetFim},
            {"gdop", gdop},
            {"min_eigenvalue_mm", minEigenvalueMm},
            {"backend", backendName},
            {"effective_thresholds", effectiveThresholds.Serialize()},
            {"warnings", effectiveThresholds.warnings}};
  }
};

/// Diagnostic companion for the batch filter. Keeps the contract's
/// filterCandidates() signature untouched while exposing rejection reasons.
struct VisibilityFilterReport {
  PoseVec visible;
  StringVec rejectedReasons;  // one per input pose; "" when accepted
  IntVec rejectedIndices;
  nlohmann::json reasonCounts = nlohmann::json::object();
  EffectiveThresholds effectiveThresholds;
  StringVec warnings;
  std::string dispatchLogJson = "{}";

  nlohmann::json ToJson() const {
    nlohmann::json reasons = nlohmann::json::array();
    for (const std::string& reason : rejectedReasons) reasons.push_back(reason);
    return {{"visible_count", visible.size()},
            {"rejected_reasons", reasons},
            {"reason_counts", reasonCounts},
            {"effective_thresholds", effectiveThresholds.Serialize()},
            {"warnings", warnings},
            {"dispatch", nlohmann::json::parse(dispatchLogJson)}};
  }
};

/// Contract §2.2: isPoseVisible/filterCandidates/addCamera signatures frozen.
class TrackerVisibilityChecker {
 public:
  explicit TrackerVisibilityChecker(const std::string& backendName = "cpu");

  VisibilityResult isPoseVisible(const Pose& sensorPose, const Scene& scene,
                                 const FidelityProfile& fp) const;
  PoseVec filterCandidates(const PoseVec& poses, const Scene& scene,
                           const FidelityProfile& fp) const;
  void addCamera(const TrackerCamera& cam);

  /// Diagnostic overload (does not alter the contract method above).
  VisibilityFilterReport filterCandidatesDetailed(const PoseVec& poses,
                                                  const Scene& scene,
                                                  const FidelityProfile& fp) const;

  // --- Configuration-driven setup ----------------------------------------
  void setBackend(const std::string& name);
  void useConfiguredCameras(const TrackerCameraVec& cameras) { cameras_ = cameras; }
  void setTrackerExtrinsic(const Isometry3d& transform) {
    trackerExtrinsicOverride_ = transform;
    hasTrackerExtrinsicOverride_ = true;
  }
  /// transform is T_sensor_cage (cage -> sensor), applied after the candidate
  /// sensor pose: world = sensorPose * T_sensor_cage * p_cage.
  void setCageToSensor(const Isometry3d& transform) {
    cageToSensor_ = transform;
  }
  void setCageMarkersAreLocal(bool local) noexcept { cageMarkersAreLocal_ = local; }
  void setRequiredCameras(int count) noexcept { requiredCameras_ = count; }
  void setNMin(int count) noexcept { nMinOverride_ = count; }
  void setNoncoplanarityThreshold(double value) noexcept {
    noncoplanarityOverride_ = value;
  }
  /// Dropout probability, clamped to [0, 1].
  ///
  /// Non-finite input is *not* merely clamped: `Clamp()` reduces NaN to its
  /// upper bound (`std::min` compares with `<`, so NaN "fails" and the max is
  /// used), which would turn NaN dropout into probability 1.0 and claim every
  /// marker is perfectly visible. Falling back to full dropout keeps the
  /// failure conservative (markers lost) instead of optimistic.
  void setMarkerDropoutProbability(double probability) noexcept {
    markerDropoutProbability_ =
        std::isfinite(probability) ? std::min(1.0, std::max(0.0, probability))
                                   : 1.0;
  }

  std::string backendName() const noexcept {
    return backend_ != nullptr ? backend_->name() : "none";
  }
  std::string dispatchLogJson() const noexcept { return dispatch_.dump(); }
  std::size_t cameraCount() const noexcept { return cameras_.size(); }

 private:
  struct CameraFrame {
    TrackerCamera camera;
    Isometry3d worldTransform = Isometry3d::Identity();
  };

  std::vector<CameraFrame> BuildCameraFrames(const Scene& scene) const;
  Result DispatchRays(const KernelParams& params) const;
  VisibilityResult IsPoseVisibleImpl(const Pose& sensorPose, const Scene& scene,
                                     const FidelityProfile& fp,
                                     const RayCaster* occluder) const;
  /// Cached BVH over the scene workpiece + obstacles, keyed by the Scene
  /// address and a byte-level geometry signature so repeated visibility calls
  /// on the same scene share one build.
  const RayCaster* SceneOccluder(const Scene& scene) const;

  TrackerCameraVec cameras_;
  std::shared_ptr<ComputeBackend> backend_;
  Isometry3d cageToSensor_ = Isometry3d::Identity();
  Isometry3d trackerExtrinsicOverride_ = Isometry3d::Identity();
  bool hasTrackerExtrinsicOverride_ = false;
  bool cageMarkersAreLocal_ = true;
  int requiredCameras_ = 2;
  int nMinOverride_ = -1;
  double noncoplanarityOverride_ = -1.0;
  double markerDropoutProbability_ = 0.0;
  mutable nlohmann::json dispatch_ = nlohmann::json::object();
  mutable const Scene* cachedScene_ = nullptr;
  mutable std::uint64_t cachedSceneSignature_ = 0;
  mutable std::shared_ptr<RayCaster> cachedOccluder_;
};

/// FidelityProfile with visibility-quality thresholds overlaid from the
/// explicitly-labelled fidelity.json simulation_assumptions block.
///
/// With `log == nullptr` the resolved profile owns a private log and prints its
/// warnings to stderr, which is the behaviour every existing caller relies on.
/// With `log != nullptr` the fields are recorded there and nothing is printed:
/// the caller owns both emission and the structured sources view.
FidelityProfile MakeFidelityFromConfig(const std::string& fidelityJsonText,
                                       const std::string& level,
                                       ConfigResolutionLog* log = nullptr);

/// Parses cell.json's `simulation_assumptions` block into `checker`.
///
/// Split out of MakeTrackerVisibilityChecker so a caller that already has a
/// FidelityProfile can configure a checker without deriving the profile a
/// second time, and so the aggregate config-resolution entry point can reuse
/// this exact parsing instead of keeping a parallel copy of it. `level` picks
/// the per-tier marker dropout probability.
void ConfigureTrackerFromCellJson(const nlohmann::json& cell,
                                  TrackerVisibilityChecker& checker,
                                  const std::string& level,
                                  ConfigResolutionLog* log = nullptr);

/// Builds a fully configured checker from cell.json + fidelity.json
/// simulation_assumptions so no Tracker extrinsic/FOV value is hard-coded in
/// C++ or in tests.
std::unique_ptr<TrackerVisibilityChecker> MakeTrackerVisibilityChecker(
    const std::string& cellJsonText, const std::string& fidelityJsonText,
    const std::string& level, const std::string& backendName = "cpu");

/// Same, for a caller that has already resolved the FidelityProfile.
///
/// This overload does NOT call MakeFidelityFromConfig. The CLI builds the
/// profile once for the report and once for the checker; going through the
/// level-taking overload made the kernel resolve (and warn about) the very same
/// fidelity fields twice in a single run.
std::unique_ptr<TrackerVisibilityChecker> MakeTrackerVisibilityChecker(
    const std::string& cellJsonText, const FidelityProfile& profile,
    const std::string& backendName = "cpu");

}  // namespace inspect_studio

#endif  // INSPECT_TRACKER_VISIBILITY_CHECKER_H_
