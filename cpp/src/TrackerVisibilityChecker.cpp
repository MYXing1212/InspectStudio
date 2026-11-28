// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Fixed-stereo Tracker visibility hard filter. Marker projection, FOV test,
// occlusion raycasts (dispatched through ComputeBackend), N_min / non-coplanar
// gates, FIM/GDOP configuration quality and optional probabilistic visibility.
// This is the FIRST filter in the planning pipeline (architecture §4.1).

#include "inspect/TrackerVisibilityChecker.h"

#include "inspect/ConfigLoader.h"
#include "inspect/CoverageEvaluator.h"
#include "inspect/SensorModel.h"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace inspect_studio {
namespace {

void EmitWarnings(const StringVec& warnings) {
  for (const std::string& warning : warnings) std::cerr << warning << std::endl;
}

Quat ReadQuat(const nlohmann::json& node, const std::string& path,
              StringVec* warnings) {
  Quat quaternion = Quat::Identity();
  const nlohmann::json* value = detail::FindJsonPath(node, path);
  if (value == nullptr || !value->is_object()) {
    warnings->push_back("[TrackerVisibilityChecker] WARN '" + path +
                        "' missing; using identity quaternion (simulation default)");
    return quaternion;
  }
  double components[4] = {0.0, 0.0, 0.0, 1.0};
  const char* names[4] = {"qx", "qy", "qz", "qw"};
  bool allFinite = true;
  for (int i = 0; i < 4; ++i) {
    const nlohmann::json* component = detail::FindJsonPath(*value, names[i]);
    if (!detail::IsFiniteNumber(component)) {
      allFinite = false;
      break;
    }
    components[i] = component->get<double>();
  }
  if (!allFinite || !(components[0] * components[0] +
                          components[1] * components[1] +
                          components[2] * components[2] +
                          components[3] * components[3] >
                      0.0)) {
    warnings->push_back("[TrackerVisibilityChecker] WARN '" + path +
                        "' is not a normalisable quaternion; using identity");
    return quaternion;
  }
  quaternion = Quat(components[3], components[0], components[1], components[2]);
  quaternion.normalize();
  return quaternion;
}

Isometry3d ReadTransform(const nlohmann::json& node, const std::string& path,
                         StringVec* warnings) {
  Isometry3d transform = Isometry3d::Identity();
  transform.translation().x() = detail::NumberWithFallback(
      node, nlohmann::json::object(), path + ".translation_mm.x", 0.0, warnings,
      "[TrackerVisibilityChecker]");
  transform.translation().y() = detail::NumberWithFallback(
      node, nlohmann::json::object(), path + ".translation_mm.y", 0.0, warnings,
      "[TrackerVisibilityChecker]");
  transform.translation().z() = detail::NumberWithFallback(
      node, nlohmann::json::object(), path + ".translation_mm.z", 0.0, warnings,
      "[TrackerVisibilityChecker]");
  transform.linear() = ReadQuat(node, path + ".rotation_quat", warnings)
                           .toRotationMatrix();
  return transform;
}

/// FIM from bearing measurements: each (camera, visible marker) pair adds
/// w * (I - u u^T) with w = (d_ref / d)^2, i.e. a D-optimal design normalised
/// to be scale-invariant. Eigen values are used for rank, log-determinant and
/// GDOP (research §2.2 idea 3).
struct FimMetrics {
  int rank = 0;
  double logDeterminant = -std::numeric_limits<double>::infinity();
  double gdop = std::numeric_limits<double>::infinity();
};

FimMetrics ComputeFim(const std::vector<Vec3>& directions,
                      const DoubleVec& probabilities) {
  FimMetrics metrics;
  if (directions.empty()) return metrics;
  double meanDistance = 0.0;
  for (const Vec3& item : directions) meanDistance += item.norm();
  meanDistance /= static_cast<double>(directions.size());
  if (!(meanDistance > 0.0)) return metrics;

  Mat3 fim = Mat3::Zero();
  for (std::size_t i = 0; i < directions.size(); ++i) {
    const double distance = directions[i].norm();
    if (!(distance > 0.0)) continue;
    const Vec3 unit = directions[i] / distance;
    const double ratio = meanDistance / distance;
    const double weight = ratio * ratio *
                          (i < probabilities.size() ? probabilities[i] : 1.0);
    fim += weight * (Mat3::Identity() - unit * unit.transpose());
  }

  Eigen::SelfAdjointEigenSolver<Mat3> solver(fim);
  if (solver.info() != Eigen::Success) return metrics;
  const Eigen::Vector3d values = solver.eigenvalues();
  const double maxValue = std::max({values[0], values[1], values[2]});
  if (!(maxValue > 0.0)) return metrics;
  const double epsilon = 1e-6 * maxValue;
  double logDeterminant = 0.0;
  double inverseTrace = 0.0;
  metrics.rank = 0;
  for (int i = 0; i < 3; ++i) {
    if (values[i] > epsilon) {
      ++metrics.rank;
      logDeterminant += std::log(values[i]);
      inverseTrace += 1.0 / values[i];
    }
  }
  metrics.logDeterminant = logDeterminant;
  metrics.gdop = metrics.rank == 3 ? std::sqrt(inverseTrace)
                                   : std::numeric_limits<double>::infinity();
  return metrics;
}

}  // namespace

// ---------------------------------------------------------------------------
// Construction / configuration
// ---------------------------------------------------------------------------

TrackerVisibilityChecker::TrackerVisibilityChecker(
    const std::string& backendName) {
  setBackend(backendName);
}

void TrackerVisibilityChecker::setBackend(const std::string& name) {
  backend_ = std::shared_ptr<ComputeBackend>(MakeBackend(name).release());
}

void TrackerVisibilityChecker::addCamera(const TrackerCamera& cam) {
  cameras_.push_back(cam);
}

std::vector<TrackerVisibilityChecker::CameraFrame>
TrackerVisibilityChecker::BuildCameraFrames(const Scene& scene) const {
  std::vector<CameraFrame> frames;
  const TrackerCameraVec& cameras = cameras_.empty() ? scene.cameras : cameras_;
  const Isometry3d tracker =
      hasTrackerExtrinsicOverride_ ? trackerExtrinsicOverride_
                                   : scene.trackerExtrinsic;
  for (const TrackerCamera& camera : cameras) {
    if (!camera.Validate()) continue;
    CameraFrame frame;
    frame.camera = camera;
    frame.worldTransform = tracker * camera.extrinsic;
    frames.push_back(frame);
  }
  return frames;
}

Result TrackerVisibilityChecker::DispatchRays(const KernelParams& params) const {
  if (backend_ == nullptr) {
    throw InspectError(ErrorCode::kBackendMismatch,
                       "TrackerVisibilityChecker has no compute backend");
  }
  Result result = backend_->run(ComputeKernel::kVisibilityRaycast, params);
  if (!dispatch_.contains("visibility_raycast")) dispatch_["visibility_raycast"] = 0;
  dispatch_["visibility_raycast"] =
      dispatch_["visibility_raycast"].get<int>() +
      static_cast<int>(params.points.size());
  return result;
}

// ---------------------------------------------------------------------------
// Single-pose visibility (contract §2.2 signature)
// ---------------------------------------------------------------------------

VisibilityResult TrackerVisibilityChecker::isPoseVisible(
    const Pose& sensorPose, const Scene& scene, const FidelityProfile& fp) const {
  VisibilityResult result;
  const std::vector<CameraFrame> frames = BuildCameraFrames(scene);
  if (frames.empty()) {
    result.failReason = "vis_no_cameras";
    return result;
  }
  const Vec3Vec& cageMarkers = scene.ballCageMarkers.positions;
  if (cageMarkers.empty()) {
    result.failReason = "vis_count";
    return result;
  }

  // Ball-cage markers are rigidly mounted on the scanner: apply the candidate
  // sensor pose and the configured T_sensor_cage (architecture §9.1).
  const Isometry3d cageTransform =
      cageMarkersAreLocal_ ? sensorPose.ToIsometry() * cageToSensor_
                           : cageToSensor_;
  Vec3Vec worldMarkers;
  worldMarkers.reserve(cageMarkers.size());
  for (const Vec3& marker : cageMarkers) {
    worldMarkers.push_back(cageTransform * marker);
  }

  const std::size_t cameraCount = frames.size();
  const std::size_t markerCount = worldMarkers.size();
  const double margin = fp.occlusionEnabled ? fp.occlusionMarginMm : 0.0;

  KernelParams rayParams;
  rayParams.points.reserve(cameraCount * markerCount);
  rayParams.primary.reserve(cameraCount * markerCount);
  std::vector<Vec3> rayDirections;
  rayDirections.reserve(cameraCount * markerCount);
  DoubleVec rayProbabilities;
  for (const CameraFrame& frame : frames) {
    for (const Vec3& marker : worldMarkers) {
      const Vec3 origin = frame.worldTransform.translation();
      const Vec3 delta = marker - origin;
      const double distance = delta.norm();
      rayParams.points.push_back(origin);
      if (!(distance > 1e-9)) {
        rayParams.primary.push_back(-1.0);
        rayDirections.push_back(Vec3::Zero());
        rayProbabilities.push_back(0.0);
        continue;
      }
      // Positive scalar == ray reached the marker; negative == occluded.
      const bool blocked = fp.occlusionEnabled && fp.occlusionRayCast &&
                           SegmentBlocked(origin, marker, scene, margin);
      rayParams.primary.push_back(blocked ? -1.0 : distance);
      rayDirections.push_back(delta);
      double dropout = markerDropoutProbability_;
      if (fp.opticalDegradation) {
        dropout = detail::Clamp(dropout * (1.0 + 0.5 * fp.opticalIntensity),
                                0.0, 0.95);
      }
      rayProbabilities.push_back(detail::Clamp(1.0 - dropout, 0.0, 1.0));
    }
  }
  rayParams.seed = kDefaultSeed;
  const Result rayResult = DispatchRays(rayParams);
  INSPECT_CHECK(rayResult.ok && rayResult.flags.size() == rayParams.primary.size(),
                ErrorCode::kInternal,
                "visibility raycast backend returned an inconsistent result");
  result.backendName = backend_ != nullptr ? backend_->name() : "none";

  // Two-stage count: (a) in-FOV + unoccluded per camera, (b) at least
  // requiredCameras cameras for the same physical marker (fixed stereo).
  std::vector<int> seenCount(markerCount, 0);
  DoubleVec markerProbability(markerCount, 0.0);
  bool anyGeometricVisibility = false;
  for (std::size_t c = 0; c < cameraCount; ++c) {
    const Isometry3d inverse = frames[c].worldTransform.inverse();
    const double halfFov = 0.5 * frames[c].camera.fovDeg;
    for (std::size_t m = 0; m < markerCount; ++m) {
      const std::size_t index = c * markerCount + m;
      if (rayResult.flags[index] == 0U) continue;
      const Vec3 pCamera = inverse * worldMarkers[m];
      if (!(pCamera.z() > 0.0)) continue;
      const double angle = std::atan(std::hypot(pCamera.x(), pCamera.y()) /
                                     pCamera.z()) *
                           detail::kRadToDeg;
      if (angle > halfFov) continue;
      anyGeometricVisibility = true;
      ++seenCount[m];
      const double probability = rayProbabilities[index];
      markerProbability[m] =
          markerProbability[m] == 0.0
              ? probability
              : markerProbability[m] * probability;
    }
  }

  const double probabilityMin = fp.visibility.probabilisticVisibilityMin;
  bool anyStereoVisible = false;
  for (std::size_t m = 0; m < markerCount; ++m) {
    if (seenCount[m] < requiredCameras_) continue;
    anyStereoVisible = true;
    if (probabilityMin > 0.0 && markerProbability[m] + 1e-12 < probabilityMin) {
      continue;
    }
    result.visibleMarkerIds.push_back(scene.ballCageMarkers.ids[m]);
  }
  result.count = static_cast<int>(result.visibleMarkerIds.size());
  if (result.count > 0) {
    double total = 0.0;
    for (const std::string& id : result.visibleMarkerIds) {
      for (std::size_t m = 0; m < markerCount; ++m) {
        if (scene.ballCageMarkers.ids[m] == id) {
          total += markerProbability[m];
          break;
        }
      }
    }
    result.probability = total / static_cast<double>(result.count);
  }

  const int nMin = nMinOverride_ >= 0 ? nMinOverride_ : fp.trackerNMin;
  if (result.count < nMin) {
    if (result.count > 0) {
      // Enough geometry is visible but below the configured N_min count.
      result.failReason = "vis_count";
    } else if (anyStereoVisible) {
      // Markers reached both cameras but probabilistic visibility dropped them.
      result.failReason = "vis_probability";
    } else {
      // Never enough cameras saw any marker: occlusion / FOV.
      result.failReason = "vis_occluded";
    }
    INSPECT_UNUSED(anyGeometricVisibility);
    return result;
  }

  // --- Non-coplanarity gate ----------------------------------------------
  Vec3 centroid = Vec3::Zero();
  for (const std::string& id : result.visibleMarkerIds) {
    for (std::size_t m = 0; m < markerCount; ++m) {
      if (scene.ballCageMarkers.ids[m] == id) {
        centroid += worldMarkers[m];
        break;
      }
    }
  }
  centroid /= static_cast<double>(result.count);
  Mat3 covariance = Mat3::Zero();
  for (const std::string& id : result.visibleMarkerIds) {
    for (std::size_t m = 0; m < markerCount; ++m) {
      if (scene.ballCageMarkers.ids[m] == id) {
        const Vec3 offset = worldMarkers[m] - centroid;
        covariance += offset * offset.transpose();
        break;
      }
    }
  }
  covariance /= static_cast<double>(result.count);
  Eigen::SelfAdjointEigenSolver<Mat3> solver(covariance);
  if (solver.info() != Eigen::Success) {
    result.failReason = "vis_coplanar";
    return result;
  }
  const double smallest = std::max(0.0, solver.eigenvalues()[0]);
  result.minEigenvalueMm = std::sqrt(smallest);
  const double noncoplanarity =
      noncoplanarityOverride_ >= 0.0 ? noncoplanarityOverride_
                                     : fp.noncoplanarityThreshold;
  result.nonCoplanar = result.minEigenvalueMm >= noncoplanarity;
  if (!result.nonCoplanar) {
    result.failReason = "vis_coplanar";
    return result;
  }

  // --- FIM / GDOP configuration quality (core innovation) ------------------
  std::vector<Vec3> fimDirections;
  DoubleVec fimProbabilities;
  for (std::size_t c = 0; c < cameraCount; ++c) {
    const Vec3 origin = frames[c].worldTransform.translation();
    for (std::size_t m = 0; m < markerCount; ++m) {
      if (seenCount[m] < requiredCameras_) continue;
      bool selected = false;
      for (const std::string& id : result.visibleMarkerIds) {
        if (id == scene.ballCageMarkers.ids[m]) {
          selected = true;
          break;
        }
      }
      if (!selected) continue;
      const std::size_t index = c * markerCount + m;
      if (rayResult.flags[index] == 0U) continue;
      const Vec3 pCamera = frames[c].worldTransform.inverse() * worldMarkers[m];
      if (!(pCamera.z() > 0.0)) continue;
      const double angle = std::atan(std::hypot(pCamera.x(), pCamera.y()) /
                                     pCamera.z()) *
                           detail::kRadToDeg;
      if (angle > 0.5 * frames[c].camera.fovDeg) continue;
      fimDirections.push_back(worldMarkers[m] - origin);
      fimProbabilities.push_back(rayProbabilities[index]);
    }
  }
  const FimMetrics metrics = ComputeFim(fimDirections, fimProbabilities);
  result.rank = metrics.rank;
  result.logDetFim = metrics.logDeterminant;
  result.gdop = metrics.gdop;

  const VisibilityQuality& quality = fp.visibility;
  if (quality.fimEnabled) {
    if (metrics.rank < quality.minRank) {
      result.failReason = "vis_rank";
      return result;
    }
    if (!(metrics.logDeterminant >= quality.logDetFimMin)) {
      result.failReason = "vis_fim";
      return result;
    }
    if (!(metrics.gdop <= quality.gdopMax)) {
      result.failReason = "vis_gdop";
      return result;
    }
  }

  result.ok = true;
  result.failReason = "";
  return result;
}

// ---------------------------------------------------------------------------
// Batch hard pruning (contract §2.2 signature)
// ---------------------------------------------------------------------------

VisibilityFilterReport TrackerVisibilityChecker::filterCandidatesDetailed(
    const PoseVec& poses, const Scene& scene, const FidelityProfile& fp) const {
  VisibilityFilterReport report;
  for (std::size_t i = 0; i < poses.size(); ++i) {
    const VisibilityResult verdict = isPoseVisible(poses[i], scene, fp);
    if (verdict.ok) {
      report.visible.push_back(poses[i]);
      report.rejectedReasons.push_back("");
    } else {
      const std::string reason = verdict.failReason.empty()
                                     ? "vis_unknown"
                                     : verdict.failReason;
      report.rejectedReasons.push_back(reason);
      report.rejectedIndices.push_back(static_cast<int>(i));
      if (!report.reasonCounts.contains(reason)) report.reasonCounts[reason] = 0;
      report.reasonCounts[reason] =
          report.reasonCounts[reason].get<int>() + 1;
    }
  }
  report.dispatchLogJson = dispatch_.dump();
  return report;
}

PoseVec TrackerVisibilityChecker::filterCandidates(
    const PoseVec& poses, const Scene& scene, const FidelityProfile& fp) const {
  return filterCandidatesDetailed(poses, scene, fp).visible;
}

// ---------------------------------------------------------------------------
// Config-driven factory: all Tracker extrinsics / FOVs come from JSON
// ---------------------------------------------------------------------------

FidelityProfile MakeFidelityFromConfig(const std::string& fidelityJsonText,
                                       const std::string& level) {
  const nlohmann::json fidelity =
      ConfigLoader::ParseJson(fidelityJsonText, "fidelity.json");
  StringVec warnings;
  const nlohmann::json* levels = detail::FindJsonPath(fidelity, "levels");
  INSPECT_CHECK(levels != nullptr && levels->is_object(),
                ErrorCode::kConfigInvalid, "fidelity.json has no levels object");
  FidelityProfile profile = FidelityProfile::FromConfig(*levels, level);

  const nlohmann::json* qualityNode =
      detail::FindJsonPath(fidelity, "simulation_assumptions.visibility_quality");
  if (qualityNode != nullptr && qualityNode->is_object()) {
    const nlohmann::json* enabled =
        detail::FindJsonPath(*qualityNode, "fim_enabled");
    if (enabled != nullptr && enabled->is_boolean()) {
      profile.visibility.fimEnabled = enabled->get<bool>();
    }
    profile.visibility.logDetFimMin = detail::NumberWithFallback(
        *qualityNode, nlohmann::json::object(), "log_det_fim_min", 0.0,
        &warnings, "[TrackerVisibilityChecker]");
    profile.visibility.minRank = detail::IntWithFallback(
        *qualityNode, nlohmann::json::object(), "min_rank", 3, &warnings,
        "[TrackerVisibilityChecker]");
    profile.visibility.gdopMax = detail::NumberWithFallback(
        *qualityNode, nlohmann::json::object(), "gdop_max", 1e6, &warnings,
        "[TrackerVisibilityChecker]");
    profile.visibility.probabilisticVisibilityMin = detail::NumberWithFallback(
        *qualityNode, nlohmann::json::object(), "probabilistic_visibility_min",
        0.0, &warnings, "[TrackerVisibilityChecker]");
  }
  const nlohmann::json* assumptions =
      detail::FindJsonPath(fidelity, "simulation_assumptions");
  const nlohmann::json sim = assumptions != nullptr ? *assumptions
                                                    : nlohmann::json::object();

  // Priority is tier > simulation_assumptions > built-in default (contract
  // §7.5: fidelity.levels.* overrides cell.json; simulation_assumptions are
  // only a fallback for tiers that are still null). Detect "tier explicitly
  // provided" by inspecting the key instead of relying on a numeric default,
  // otherwise a filled tier value is silently overwritten by the fallback.
  const nlohmann::json* tierNode = detail::FindJsonPath(*levels, level);
  INSPECT_CHECK(tierNode != nullptr && tierNode->is_object(),
                ErrorCode::kConfigInvalid,
                "fidelity.json has no tier named '" + level + "'");
  const auto tierProvides = [&](const char* key) {
    const nlohmann::json* value = detail::FindJsonPath(*tierNode, key);
    return value != nullptr && value->is_number();
  };

  if (!tierProvides("tracker_n_min")) {
    profile.trackerNMin = detail::IntWithFallback(
        sim, nlohmann::json::object(), "tracker_n_min", profile.trackerNMin,
        &warnings, "[TrackerVisibilityChecker]");
  }
  if (!tierProvides("noncoplanarity_threshold")) {
    profile.noncoplanarityThreshold = detail::NumberWithFallback(
        sim, nlohmann::json::object(), "noncoplanarity_threshold_mm",
        profile.noncoplanarityThreshold, &warnings,
        "[TrackerVisibilityChecker]");
  }
  if (!tierProvides("coverage_tolerance")) {
    profile.coverageTolerance = detail::NumberWithFallback(
        sim, nlohmann::json::object(), "coverage_tolerance",
        profile.coverageTolerance, &warnings, "[TrackerVisibilityChecker]");
  }
  EmitWarnings(warnings);
  return profile;
}

std::unique_ptr<TrackerVisibilityChecker> MakeTrackerVisibilityChecker(
    const std::string& cellJsonText, const std::string& fidelityJsonText,
    const std::string& level, const std::string& backendName) {
  const nlohmann::json cell = ConfigLoader::ParseJson(cellJsonText, "cell.json");
  StringVec warnings;
  const FidelityProfile profile = MakeFidelityFromConfig(fidelityJsonText, level);

  std::unique_ptr<TrackerVisibilityChecker> checker(
      new TrackerVisibilityChecker(backendName));
  const nlohmann::json* assumptions =
      detail::FindJsonPath(cell, "simulation_assumptions");
  const nlohmann::json sim = assumptions != nullptr ? *assumptions
                                                    : nlohmann::json::object();

  checker->setTrackerExtrinsic(ReadTransform(sim, "tracker.t_world_tracker",
                                              &warnings));
  checker->setCageToSensor(
      ReadTransform(sim, "ball_cage.t_sensor_cage", &warnings));
  checker->setRequiredCameras(detail::IntWithFallback(
      sim, nlohmann::json::object(), "tracker.required_cameras", 2, &warnings,
      "[TrackerVisibilityChecker]"));
  // N_min / non-coplanarity thresholds come from the FidelityProfile (contract
  // §7.5: fidelity overrides cell.json). MakeFidelityFromConfig() has already
  // populated them from config, so the checker keeps its "no override" default.

  const std::string dropoutPath = "tracker.marker_dropout_probability." + level;
  checker->setMarkerDropoutProbability(detail::NumberWithFallback(
      sim, nlohmann::json::object(), dropoutPath, 0.0, &warnings,
      "[TrackerVisibilityChecker]"));

  const nlohmann::json* camerasNode = detail::FindJsonPath(sim, "tracker.cameras");
  if (camerasNode != nullptr && camerasNode->is_array()) {
    TrackerCameraVec cameras;
    for (const nlohmann::json& item : *camerasNode) {
      TrackerCamera camera;
      camera.id = item.value("id", std::string(kTodoConfirm));
      camera.extrinsic = ReadTransform(item, "extrinsic", &warnings);
      camera.fovDeg = detail::NumberWithFallback(
          item, nlohmann::json::object(), "fov_deg", 60.0, &warnings,
          "[TrackerVisibilityChecker]");
      camera.attachedToArm = item.value("attached_to_arm", false);
      cameras.push_back(camera);
    }
    checker->useConfiguredCameras(cameras);
  }
  EmitWarnings(warnings);
  return checker;
}

}  // namespace inspect_studio
