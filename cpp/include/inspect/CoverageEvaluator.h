// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Coverage evaluation kernel (architecture §3.2 / §4.1 / §4.3 / research §2.2
// ideas 1-2). The visibility matrix is `pose x sample point`; greedy set cover
// uses "newly covered weighted points per unit travel cost". Occlusion-aware
// information gain is computed through ComputeBackend::run(kVisibilityRaycast).

#ifndef INSPECT_COVERAGE_EVALUATOR_H_
#define INSPECT_COVERAGE_EVALUATOR_H_

#include "inspect/ComputeBackend.h"
#include "inspect/DetectionTarget.h"
#include "inspect/Imaging.h"
#include "inspect/SensorModel.h"
#include "inspect/Scene.h"
#include "inspect/Types.h"

#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace inspect_studio {

/// Coverage result. `globalCoverage` and `perTargetCoverage` are weighted
/// fractions in [0, 1]; the numerator counts ONLY sample points acquired from
/// poses supplied to evaluate() (i.e. poses that already passed the mandatory
/// Tracker visibility hard filter, architecture §4.1).
struct CoverageReport {
  DoubleVec perTargetCoverage;
  double globalCoverage = 0.0;
  StringVec uncoveredPointIds;

  // --- T03 diagnostic extensions -----------------------------------------
  IntVec selectedPoseIndices;              // greedy set-cover order
  PoseVec selectedPoses;                   // same order, world coordinates
  // Best achieved measurement quality per flattened target/sample point,
  // index-aligned with perPointCovered (both have the same length and order).
  // perPointCovered only says whether a point was acquired; this array carries
  // the quality that makes a coverage heat-map / post-hoc audit meaningful.
  DoubleVec perPointBestQuality;
  // T06 P0-b: sigma (mm) of the pose/phase that achieved perPointBestQuality,
  // and the most severe failure code observed while trying to measure the
  // point. Both are index-aligned with perPointBestQuality; zero means
  // "no measurement / no failure observed".
  DoubleVec perPointBestSigmaMm;
  IntVec perPointWorstFailure;
  std::string imagingDiagnostic = "geometric_proxy";
  std::vector<std::uint8_t> perPointCovered;
  DoubleVec perPoseGain;                   // IG at the moment of selection
  std::vector<int> sweepPhasesUsed;        // >1 only for the multi-line sensor
  std::string backendName = "none";
  std::string dispatchLogJson = "{}";
  std::string diagnostic = "";

  // --- T06 P0-a3: declare the geometric assumption behind the numbers ----
  // `sampleFootprint()` can only lay points on the nominal plane
  // z = working_distance_mm (its frozen signature has no Scene). These two
  // fields make that limitation machine-readable in the report; they do NOT
  // change any coverage number. P0-b replaces the basis with kSceneSurface
  // when simulateCapture() performs real surface intersection.
  FootprintBasis footprintBasis = FootprintBasis::kNominalPlane;
  // Median (actual standoff - working_distance_mm) over the ray/surface hits
  // used by this evaluation, signed, in mm. Zero when no surface was hit.
  // Uses the sensor's formal working distance, not the nominal target plane.
  double standoffDeviationMm = 0.0;

  nlohmann::json ToJson() const {
    nlohmann::json targets = nlohmann::json::array();
    for (double value : perTargetCoverage) targets.push_back(value);
    nlohmann::json covered = nlohmann::json::array();
    for (std::uint8_t flag : perPointCovered) covered.push_back(flag != 0U);
    nlohmann::json quality = nlohmann::json::array();
    for (double value : perPointBestQuality) quality.push_back(value);
    nlohmann::json sigma = nlohmann::json::array();
    for (double value : perPointBestSigmaMm) sigma.push_back(value);
    nlohmann::json failures = nlohmann::json::array();
    for (int value : perPointWorstFailure) failures.push_back(value);
    nlohmann::json gains = nlohmann::json::array();
    for (double value : perPoseGain) gains.push_back(value);
    nlohmann::json phases = nlohmann::json::array();
    for (int value : sweepPhasesUsed) phases.push_back(value);
    return {{"per_target_coverage", targets},
            {"global_coverage", globalCoverage},
            {"uncovered_point_ids", uncoveredPointIds},
            {"selected_pose_indices", selectedPoseIndices},
            {"per_point_covered", covered},
            {"per_point_best_quality", quality},
            {"per_point_best_sigma_mm", sigma},
            {"per_point_worst_failure", failures},
            {"imagingDiagnostic", imagingDiagnostic},
            {"per_pose_gain", gains},
            {"sweep_phases_used", phases},
            {"backend", backendName},
            {"dispatch", nlohmann::json::parse(dispatchLogJson)},
            {"diagnostic", diagnostic},
            {"footprintBasis", footprintBasis == FootprintBasis::kSceneSurface
                                   ? "kSceneSurface"
                                   : "kNominalPlane"},
            {"standoffDeviationMm", standoffDeviationMm}};
  }
};

/// Shared ray/geometry primitive: true when segment origin->target is blocked
/// by the workpiece or any obstacle (beyond `marginMm` of the target surface).
/// Defined inline here and reused by TrackerVisibilityChecker so occlusion
/// semantics are identical in coverage and in visibility filtering.
namespace detail {

/// True when all three indices address real vertices.
///
/// `Mesh::Validate()` exists but nothing calls it on the ray paths, so a
/// Python-built `Scene` with one vertex and `triangles = {{0, 1, 2}}` used to
/// read past the array inside every ray query. These loops are hot, so the
/// guard is a per-triangle compare rather than an up-front full scan.
inline bool TriangleInRange(const std::array<int, 3>& triangle,
                            std::size_t vertexCount) noexcept {
  return triangle[0] >= 0 && triangle[1] >= 0 && triangle[2] >= 0 &&
         static_cast<std::size_t>(triangle[0]) < vertexCount &&
         static_cast<std::size_t>(triangle[1]) < vertexCount &&
         static_cast<std::size_t>(triangle[2]) < vertexCount;
}

/// Möller-Trumbore ray/triangle intersection, bounded by `maxT`.
inline bool RayHitsMesh(const Vec3& origin, const Vec3& direction, double maxT,
                        const Mesh& mesh) {
  if (mesh.IsEmpty()) return false;
  const std::size_t vertexCount = mesh.vertices.size();
  for (const std::array<int, 3>& triangle : mesh.triangles) {
    if (!TriangleInRange(triangle, vertexCount)) continue;
    const Vec3& a = mesh.vertices[triangle[0]];
    const Vec3& b = mesh.vertices[triangle[1]];
    const Vec3& c = mesh.vertices[triangle[2]];
    const Vec3 edge1 = b - a;
    const Vec3 edge2 = c - a;
    const Vec3 pvec = direction.cross(edge2);
    const double determinant = edge1.dot(pvec);
    if (std::abs(determinant) < 1e-12) continue;
    const double inverse = 1.0 / determinant;
    const Vec3 tvec = origin - a;
    const double u = tvec.dot(pvec) * inverse;
    if (u < -1e-9 || u > 1.0 + 1e-9) continue;
    const Vec3 qvec = tvec.cross(edge1);
    const double v = direction.dot(qvec) * inverse;
    if (v < -1e-9 || u + v > 1.0 + 1e-9) continue;
    const double t = edge2.dot(qvec) * inverse;
    if (t > 1e-6 && t < maxT) return true;
  }
  return false;
}

/// Nearest surface hit, with barycentric normal interpolation when the mesh
/// carries vertex normals. Used when coverage must answer "what point did the
/// camera ray actually land on", not "where would a nominal plane have been".
inline bool RayHitSurface(const Vec3& origin, const Vec3& direction,
                          double maxT, const Mesh& mesh, Vec3* hitPoint,
                          Vec3* hitNormal) {
  if (mesh.IsEmpty()) return false;
  bool found = false;
  double bestT = maxT;
  Vec3 bestPoint = Vec3::Zero();
  Vec3 bestNormal = Vec3::Zero();
  const std::size_t vertexCount = mesh.vertices.size();
  const bool hasNormals = mesh.normals.size() == mesh.vertices.size();
  for (const std::array<int, 3>& triangle : mesh.triangles) {
    if (!TriangleInRange(triangle, vertexCount)) continue;
    const Vec3& a = mesh.vertices[triangle[0]];
    const Vec3& b = mesh.vertices[triangle[1]];
    const Vec3& c = mesh.vertices[triangle[2]];
    const Vec3 edge1 = b - a;
    const Vec3 edge2 = c - a;
    const Vec3 pvec = direction.cross(edge2);
    const double determinant = edge1.dot(pvec);
    if (std::abs(determinant) < 1e-12) continue;
    const double inverse = 1.0 / determinant;
    const Vec3 tvec = origin - a;
    const double u = tvec.dot(pvec) * inverse;
    if (u < -1e-9 || u > 1.0 + 1e-9) continue;
    const Vec3 qvec = tvec.cross(edge1);
    const double v = direction.dot(qvec) * inverse;
    if (v < -1e-9 || u + v > 1.0 + 1e-9) continue;
    const double t = edge2.dot(qvec) * inverse;
    if (t <= 1e-6 || t >= bestT) continue;
    found = true;
    bestT = t;
    bestPoint = origin + direction * t;
    if (hasNormals) {
      bestNormal = (mesh.normals[triangle[0]] * (1.0 - u - v) +
                    mesh.normals[triangle[1]] * u +
                    mesh.normals[triangle[2]] * v).normalized();
    } else {
      bestNormal = edge1.cross(edge2).normalized();
    }
  }
  if (found) {
    if (hitPoint != nullptr) *hitPoint = bestPoint;
    if (hitNormal != nullptr) *hitNormal = bestNormal;
  }
  return found;
}

inline bool SegmentBlocked(const Vec3& origin, const Vec3& target,
                           const Scene& scene, double marginMm) {
  const Vec3 delta = target - origin;
  const double distance = delta.norm();
  if (!(distance > 1e-9)) return false;
  const Vec3 direction = delta / distance;
  const double maxT = distance - marginMm - 1e-4 * distance;
  if (!(maxT > 0.0)) return false;
  if (RayHitsMesh(origin, direction, maxT, scene.workpiece)) return true;
  for (const Mesh& mesh : scene.obstacles) {
    if (RayHitsMesh(origin, direction, maxT, mesh)) return true;
  }
  return false;
}

}  // namespace detail

inline bool SegmentBlocked(const Vec3& origin, const Vec3& target,
                           const Scene& scene, double marginMm) {
  return detail::SegmentBlocked(origin, target, scene, marginMm);
}

/// Contract §2.2: evaluate() signature is frozen.
class CoverageEvaluator {
 public:
  virtual ~CoverageEvaluator() = default;

  virtual CoverageReport evaluate(const std::vector<DetectionTarget>& targets,
                                  const PoseVec& candidatePoses,
                                  const SensorModel& sensor,
                                  const Scene& scene,
                                  const FidelityProfile& fp) = 0;

  /// Selects the backend used for coverage sampling and occlusion raycasts.
  void useBackend(const std::string& name) {
    backend_ = std::shared_ptr<ComputeBackend>(MakeBackend(name).release());
  }
  std::string backendName() const noexcept {
    return backend_ != nullptr ? backend_->name() : "none";
  }
  std::string dispatchLogJson() const noexcept { return dispatch_.dump(); }

  /// Research §2.2 idea 2: U(v) = IG_occ(v) - lambda * travel_cost(v).
  /// lambda is configurable; larger values penalise long repositioning.
  void setTravelCostWeight(double lambda) noexcept { travelCostWeight_ = lambda; }
  double travelCostWeight() const noexcept { return travelCostWeight_; }

 protected:
  CoverageEvaluator();

  /// Every hot-path computation goes through ComputeBackend::run. Dispatch
  /// counts are recorded for deterministic diagnostics / QA verification.
  Result Dispatch(ComputeKernel kernel, const KernelParams& params);

  std::shared_ptr<ComputeBackend> backend_;
  nlohmann::json dispatch_ = nlohmann::json::object();
  double travelCostWeight_ = 0.01;
};

/// Area structured light: one frame per pose; occupancy is the union of all
/// sample points measurable in that single frame.
class AreaCoverageEvaluator final : public CoverageEvaluator {
 public:
  CoverageReport evaluate(const std::vector<DetectionTarget>& targets,
                          const PoseVec& candidatePoses,
                          const SensorModel& sensor, const Scene& scene,
                          const FidelityProfile& fp) override;
};

/// Multi-line structured light: each pose contributes the UNION over all
/// sweep phases; the number of phases needed is reported for cycle-time
/// estimation (architecture §4.3).
class MultiLineCoverageEvaluator final : public CoverageEvaluator {
 public:
  CoverageReport evaluate(const std::vector<DetectionTarget>& targets,
                          const PoseVec& candidatePoses,
                          const SensorModel& sensor, const Scene& scene,
                          const FidelityProfile& fp) override;
};

class CoverageEvaluatorFactory {
 public:
  static std::unique_ptr<CoverageEvaluator> create(SensorType type);
};

}  // namespace inspect_studio

#endif  // INSPECT_COVERAGE_EVALUATOR_H_
