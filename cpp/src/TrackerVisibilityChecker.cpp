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
#include "inspect/RayCaster.h"
#include "inspect/SensorModel.h"

#include <array>
#include <cstdint>

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace inspect_studio {
namespace {

Quat ReadQuat(const nlohmann::json& node, const std::string& path,
              const std::string& key, ConfigResolutionLog* log) {
  Quat quaternion = Quat::Identity();
  const nlohmann::json* value = detail::FindJsonPath(node, path);
  if (value == nullptr || !value->is_object()) {
    // One row, one warning: an orientation is not a scalar, so the record
    // carries a sentence instead of the standard numeric one. Keeping it in the
    // same log is what lets the text outlet and the sources table stay equal.
    if (log != nullptr) {
      log->RecordWithMessage(
          key, ValueSource::kBuiltinDefault, quaternion.w(),
          "field '" + detail::PathOfKey(key) +
              "' missing; using identity quaternion (simulation default)");
    }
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
    // The configured value was rejected, so what is used is the built-in
    // identity -- the source is the default, not the config. Recording it as
    // kConfig would silently drop the warning, because only defaulted fields
    // produce one.
    if (log != nullptr) {
      log->RecordWithMessage(
          key, ValueSource::kBuiltinDefault, quaternion.w(),
          "field '" + detail::PathOfKey(key) +
              "' is not a normalisable quaternion; using identity");
    }
    return quaternion;
  }
  quaternion = Quat(components[3], components[0], components[1], components[2]);
  quaternion.normalize();
  if (log != nullptr) log->Record(key, ValueSource::kConfig, quaternion.w());
  return quaternion;
}

/// `path` is where the transform lives inside `node`; `keyPrefix` is the record
/// identity it is reported under. They differ whenever the JSON block and the
/// device namespace disagree (everything here is reported under `tracker`).
Isometry3d ReadTransform(const nlohmann::json& node, const std::string& path,
                         const std::string& keyPrefix,
                         ConfigResolutionLog* log) {
  Isometry3d transform = Isometry3d::Identity();
  transform.translation().x() = detail::NumberWithFallbackKeyed(
      node, nlohmann::json::object(), path + ".translation_mm.x", 0.0, log,
      keyPrefix + ".translation_mm.x");
  transform.translation().y() = detail::NumberWithFallbackKeyed(
      node, nlohmann::json::object(), path + ".translation_mm.y", 0.0, log,
      keyPrefix + ".translation_mm.y");
  transform.translation().z() = detail::NumberWithFallbackKeyed(
      node, nlohmann::json::object(), path + ".translation_mm.z", 0.0, log,
      keyPrefix + ".translation_mm.z");
  transform.linear() =
      ReadQuat(node, path + ".rotation_quat", keyPrefix + ".rotation_quat", log)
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
  const Eigen::Vector3d& values = solver.eigenvalues();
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

/// O(1) geometry signature: counts plus evenly sampled vertices/triangles.
/// A cached BVH is keyed by the Scene address and this signature; a rebuilt
/// or edited scene changes the address, the counts, or the sampled data.  A
/// full byte hash was measured at ~0.7 ms per pose on the door cell, which
/// would swallow the savings of a single-pose visibility call, so the sample
/// is capped at 32 vertices and 32 triangles per mesh (microseconds).
std::uint64_t SceneGeometrySignature(const Scene& scene) {
  std::uint64_t hash = 1469598103934665603ULL;
  const auto mix = [&hash](const void* data, std::size_t bytes) {
    const unsigned char* bytesPtr = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
      hash ^= static_cast<std::uint64_t>(bytesPtr[i]);
      hash *= 1099511628211ULL;
    }
  };
  const auto addMesh = [&mix](const Mesh& mesh) {
    const std::size_t vertexCount = mesh.vertices.size();
    const std::size_t triangleCount = mesh.triangles.size();
    mix(&vertexCount, sizeof(vertexCount));
    mix(&triangleCount, sizeof(triangleCount));
    constexpr std::size_t kSamples = 32;
    if (vertexCount > 0) {
      const std::size_t stride =
          vertexCount > kSamples ? vertexCount / kSamples : 1;
      for (std::size_t i = 0; i < vertexCount; i += stride) {
        mix(&mesh.vertices[i], sizeof(Vec3));
      }
      mix(&mesh.vertices.back(), sizeof(Vec3));
    }
    if (triangleCount > 0) {
      const std::size_t stride =
          triangleCount > kSamples ? triangleCount / kSamples : 1;
      for (std::size_t i = 0; i < triangleCount; i += stride) {
        mix(&mesh.triangles[i], sizeof(std::array<int, 3>));
      }
      mix(&mesh.triangles.back(), sizeof(std::array<int, 3>));
    }
  };
  addMesh(scene.workpiece);
  const std::size_t obstacleCount = scene.obstacles.size();
  mix(&obstacleCount, sizeof(obstacleCount));
  for (const Mesh& mesh : scene.obstacles) addMesh(mesh);
  return hash;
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

const RayCaster* TrackerVisibilityChecker::SceneOccluder(
    const Scene& scene) const {
  const std::uint64_t signature = SceneGeometrySignature(scene);
  if (cachedScene_ == &scene && cachedSceneSignature_ == signature &&
      cachedOccluder_ != nullptr) {
    return cachedOccluder_->empty() ? nullptr : cachedOccluder_.get();
  }
  cachedScene_ = &scene;
  cachedSceneSignature_ = signature;
  cachedOccluder_ = std::make_shared<RayCaster>();
  std::size_t vertexTotal = 0;
  std::size_t triangleTotal = 0;
  if (!scene.workpiece.triangles.empty()) {
    vertexTotal += scene.workpiece.vertices.size();
    triangleTotal += scene.workpiece.triangles.size();
  }
  for (const Mesh& mesh : scene.obstacles) {
    if (mesh.triangles.empty()) continue;
    vertexTotal += mesh.vertices.size();
    triangleTotal += mesh.triangles.size();
  }
  if (triangleTotal == 0) return nullptr;
  Eigen::Matrix<double, Eigen::Dynamic, 3> vertices(
      static_cast<Eigen::Index>(vertexTotal), 3);
  Eigen::Matrix<int, Eigen::Dynamic, 3> triangles(
      static_cast<Eigen::Index>(triangleTotal), 3);
  std::size_t vBase = 0;
  std::size_t tBase = 0;
  const auto append = [&](const Mesh& mesh) {
    if (mesh.triangles.empty()) return;
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
      vertices.row(static_cast<Eigen::Index>(vBase + i)) =
          mesh.vertices[i].transpose();
    }
    for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
      const std::array<int, 3>& tri = mesh.triangles[i];
      triangles.row(static_cast<Eigen::Index>(tBase + i)) <<
          static_cast<int>(vBase) + tri[0],
          static_cast<int>(vBase) + tri[1],
          static_cast<int>(vBase) + tri[2];
    }
    vBase += mesh.vertices.size();
    tBase += mesh.triangles.size();
  };
  if (!scene.workpiece.triangles.empty()) append(scene.workpiece);
  for (const Mesh& mesh : scene.obstacles) append(mesh);
  cachedOccluder_->Build(vertices, triangles);
  return cachedOccluder_->empty() ? nullptr : cachedOccluder_.get();
}

VisibilityResult TrackerVisibilityChecker::isPoseVisible(
    const Pose& sensorPose, const Scene& scene, const FidelityProfile& fp) const {
  return IsPoseVisibleImpl(sensorPose, scene, fp, SceneOccluder(scene));
}

VisibilityResult TrackerVisibilityChecker::IsPoseVisibleImpl(
    const Pose& sensorPose, const Scene& scene, const FidelityProfile& fp,
    const RayCaster* occluder) const {
  VisibilityResult result;
  const EffectiveThresholds thresholds = ResolveThresholds(fp);
  result.effectiveThresholds = thresholds;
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
  const double margin = thresholds.occlusionEnabled ? fp.occlusionMarginMm : 0.0;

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
      bool blocked = false;
      if (thresholds.occlusionEnabled && thresholds.occlusionRayCast) {
        if (occluder != nullptr) {
          const double maxT = distance - margin - 1e-4 * distance;
          if (maxT > 0.0) {
            blocked = occluder->BlockedBefore(origin, delta / distance, maxT);
          }
        } else {
          blocked = SegmentBlocked(origin, marker, scene, margin);
        }
      }
      rayParams.primary.push_back(blocked ? -1.0 : distance);
      rayDirections.push_back(delta);
      double dropout = markerDropoutProbability_;
      if (thresholds.opticalDegradation) {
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
  // Product over cameras. 0.0 used to double as the "not initialised" sentinel,
  // so a camera whose ray probability was exactly 0 (dropout clamped to 1)
  // reset the joint probability to the *next* camera's value instead of
  // driving the product to zero. Track initialisation separately.
  DoubleVec markerProbability(markerCount, 1.0);
  std::vector<char> probabilitySeen(markerCount, 0);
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
      if (probabilitySeen[m] == 0) {
        markerProbability[m] = probability;
        probabilitySeen[m] = 1;
      } else {
        markerProbability[m] *= probability;
      }
    }
  }

  const double probabilityMin = thresholds.probabilisticVisibilityMin;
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

  const int nMin = nMinOverride_ >= 0 ? nMinOverride_ : thresholds.trackerNMin;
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
                                     : thresholds.noncoplanarityThreshold;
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

  if (thresholds.fimEnabled) {
    if (thresholds.minRank > 0 && metrics.rank < thresholds.minRank) {
      result.failReason = "vis_rank";
      return result;
    }
    if (thresholds.logDetFimMin > 0.0 &&
        !(metrics.logDeterminant >= thresholds.logDetFimMin)) {
      result.failReason = "vis_fim";
      return result;
    }
    if (thresholds.gdopMax > 0.0 && std::isfinite(thresholds.gdopMax) &&
        !(metrics.gdop <= thresholds.gdopMax)) {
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
  report.effectiveThresholds = ResolveThresholds(fp);
  report.warnings = report.effectiveThresholds.warnings;
  const RayCaster* occluder = SceneOccluder(scene);
  for (std::size_t i = 0; i < poses.size(); ++i) {
    const VisibilityResult verdict = IsPoseVisibleImpl(poses[i], scene, fp, occluder);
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
                                       const std::string& level,
                                       ConfigResolutionLog* log) {
  // One private log when the caller does not supply one, so the stderr
  // behaviour of the level-taking entry points is unchanged.
  ConfigResolutionLog localLog;
  ConfigResolutionLog* sink = log != nullptr ? log : &localLog;

  const nlohmann::json fidelity =
      ConfigLoader::ParseJson(fidelityJsonText, "fidelity.json");
  const nlohmann::json* levels = detail::FindJsonPath(fidelity, "levels");
  INSPECT_CHECK(levels != nullptr && levels->is_object(),
                ErrorCode::kConfigInvalid, "fidelity.json has no levels object");
  FidelityProfile profile =
      ConfigLoader::ResolveFidelityProfile(fidelity, level);

  const nlohmann::json* qualityNode =
      detail::FindJsonPath(fidelity, "simulation_assumptions.visibility_quality");
  if (qualityNode != nullptr && qualityNode->is_object()) {
    const nlohmann::json* enabled =
        detail::FindJsonPath(*qualityNode, "fim_enabled");
    if (enabled != nullptr && enabled->is_boolean()) {
      profile.visibility.fimEnabled = enabled->get<bool>();
    }
    // Every threshold lookup goes back through the resolution log: the bare
    // FindJsonPath reads below were silent, which dropped four
    // `tracker.*` rows from `value_sources` and made the gate thresholds
    // unauditable. The fallback is the struct default the remediation chose
    // (VisibilityQuality), so the resolved VALUES are unchanged; only the
    // provenance rows come back.
    profile.visibility.logDetFimMin = detail::NumberWithFallback(
        *qualityNode, nlohmann::json::object(), "log_det_fim_min",
        profile.visibility.logDetFimMin, sink, "tracker");
    profile.visibility.minRank = detail::IntWithFallback(
        *qualityNode, nlohmann::json::object(), "min_rank",
        profile.visibility.minRank, sink, "tracker");
    profile.visibility.gdopMax = detail::NumberWithFallback(
        *qualityNode, nlohmann::json::object(), "gdop_max",
        profile.visibility.gdopMax, sink, "tracker");
    profile.visibility.probabilisticVisibilityMin = detail::NumberWithFallback(
        *qualityNode, nlohmann::json::object(), "probabilistic_visibility_min",
        profile.visibility.probabilisticVisibilityMin, sink, "tracker");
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
        sink, "tracker");
  }
  if (!tierProvides("noncoplanarity_threshold")) {
    profile.noncoplanarityThreshold = detail::NumberWithFallback(
        sim, nlohmann::json::object(), "noncoplanarity_threshold_mm",
        profile.noncoplanarityThreshold, sink, "tracker");
  }
  if (!tierProvides("coverage_tolerance")) {
    profile.coverageTolerance = detail::NumberWithFallback(
        sim, nlohmann::json::object(), "coverage_tolerance",
        profile.coverageTolerance, sink, "tracker");
  }
  if (log == nullptr) localLog.EmitTo(std::cerr);
  return profile;
}

void ConfigureTrackerFromCellJson(const nlohmann::json& cell,
                                  TrackerVisibilityChecker& checker,
                                  const std::string& level,
                                  ConfigResolutionLog* log) {
  const nlohmann::json* assumptions =
      detail::FindJsonPath(cell, "simulation_assumptions");
  const nlohmann::json sim = assumptions != nullptr ? *assumptions
                                                    : nlohmann::json::object();

  checker.setTrackerExtrinsic(ReadTransform(sim, "tracker.t_world_tracker",
                                            "tracker.t_world_tracker", log));
  checker.setCageToSensor(ReadTransform(sim, "ball_cage.t_sensor_cage",
                                        "tracker.ball_cage.t_sensor_cage", log));
  checker.setRequiredCameras(detail::IntWithFallbackKeyed(
      sim, nlohmann::json::object(), "tracker.required_cameras", 2, log,
      "tracker.required_cameras"));
  // N_min / non-coplanarity thresholds come from the FidelityProfile (contract
  // §7.5: fidelity overrides cell.json). The profile has already populated
  // them, so the checker keeps its "no override" default.

  const std::string dropoutPath = "tracker.marker_dropout_probability." + level;
  checker.setMarkerDropoutProbability(detail::NumberWithFallbackKeyed(
      sim, nlohmann::json::object(), dropoutPath, 0.0, log, dropoutPath));

  const nlohmann::json* camerasNode = detail::FindJsonPath(sim, "tracker.cameras");
  if (camerasNode != nullptr && camerasNode->is_array()) {
    TrackerCameraVec cameras;
    // The camera index is part of the field identity: without it the two
    // cameras' `fov_deg` fallbacks would collapse into one indistinguishable
    // warning, the same defect the sensor namespaces exist to prevent.
    std::size_t cameraIndex = 0;
    for (const nlohmann::json& item : *camerasNode) {
      const std::string cameraKey =
          "tracker.cameras." + std::to_string(cameraIndex);
      TrackerCamera camera;
      camera.id = item.value("id", std::string(kTodoConfirm));
      camera.extrinsic =
          ReadTransform(item, "extrinsic", cameraKey + ".extrinsic", log);
      camera.fovDeg = detail::NumberWithFallbackKeyed(
          item, nlohmann::json::object(), "fov_deg", 60.0, log,
          cameraKey + ".fov_deg");
      camera.attachedToArm = item.value("attached_to_arm", false);
      cameras.push_back(camera);
      ++cameraIndex;
    }
    checker.useConfiguredCameras(cameras);
  }
}

std::unique_ptr<TrackerVisibilityChecker> MakeTrackerVisibilityChecker(
    const std::string& cellJsonText, const std::string& fidelityJsonText,
    const std::string& level, const std::string& backendName) {
  const nlohmann::json cell = ConfigLoader::ParseJson(cellJsonText, "cell.json");
  ConfigResolutionLog log;
  // The profile is derived here because this overload's contract is "you give
  // me the level text, I resolve everything". Callers that already have the
  // profile use the overload below, which is what removes the double parse.
  MakeFidelityFromConfig(fidelityJsonText, level, &log);

  std::unique_ptr<TrackerVisibilityChecker> checker(
      new TrackerVisibilityChecker(backendName));
  ConfigureTrackerFromCellJson(cell, *checker, level, &log);
  log.EmitTo(std::cerr);
  return checker;
}

std::unique_ptr<TrackerVisibilityChecker> MakeTrackerVisibilityChecker(
    const std::string& cellJsonText, const FidelityProfile& profile,
    const std::string& backendName) {
  const nlohmann::json cell = ConfigLoader::ParseJson(cellJsonText, "cell.json");
  std::unique_ptr<TrackerVisibilityChecker> checker(
      new TrackerVisibilityChecker(backendName));
  ConfigResolutionLog log;
  // The tier still selects the per-tier marker dropout probability, and the
  // profile is the only place a caller has already told us which tier is live.
  ConfigureTrackerFromCellJson(cell, *checker,
                               std::string(LevelToString(profile.level)), &log);
  log.EmitTo(std::cerr);
  return checker;
}

}  // namespace inspect_studio
