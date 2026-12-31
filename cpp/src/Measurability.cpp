// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Unified surface measurability chain (GPU-first scanner design §6).
// Deterministic CPU reference: no clock, no RNG, and no container whose
// iteration order depends on addresses. The GPU stage (design §9) must
// reproduce this function's verdicts bit for bit for the same input.

#include "inspect/Measurability.h"

#include "inspect/RayCaster.h"

#include "inspect/GeometryPrimitives.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace inspect_studio {

namespace {

constexpr double kPi = 3.14159265358979323846;

/// Möller-Trumbore reports a hit for a segment that merely touches its far
/// endpoint; a ray ending on the surface that starts it must not count itself.
constexpr double kEndpointEpsilon = 1e-6;

InspectError Invalid(const std::string& field, const std::string& message,
                     nlohmann::json extra = nlohmann::json::object()) {
  nlohmann::json details = {{"field", field}};
  for (auto it = extra.begin(); it != extra.end(); ++it) {
    details[it.key()] = it.value();
  }
  return InspectError(ErrorCode::kConfigInvalid, message, details);
}

double Clamp01(double value) noexcept {
  if (!(value > 0.0)) return 0.0;
  return value > 1.0 ? 1.0 : value;
}

bool IsRigidTransform(const Isometry3d& transform) noexcept {
  if (!transform.matrix().allFinite()) return false;
  const Mat3 rotation = transform.linear();
  const Mat3 orthogonality = rotation.transpose() * rotation;
  return (orthogonality - Mat3::Identity()).norm() <= 1e-8 &&
         std::abs(rotation.determinant() - 1.0) <= 1e-8;
}

void ValidatePolicy(const MeasurabilityPolicy& policy) {
  const auto unitInterval = [](double value, const char* field, bool open) {
    const bool valid = std::isfinite(value) &&
                       (open ? (value > 0.0 && value < 1.0)
                             : (value >= 0.0 && value <= 1.0));
    if (!valid) throw Invalid(field, std::string(field) + " is out of range");
  };
  unitInterval(policy.qualityBestThreshold, "quality_best_threshold", true);
  unitInterval(policy.qualityMinThreshold, "quality_min_threshold", true);
  if (policy.qualityMinThreshold > policy.qualityBestThreshold) {
    throw Invalid("quality_min_threshold", "quality_min_threshold exceeds quality_best_threshold");
  }
  if (!std::isfinite(policy.wdBestWindowMm) || policy.wdBestWindowMm <= 0.0) {
    throw Invalid("wd_best_window_mm", "wd_best_window_mm must be positive");
  }
  for (const auto& entry : {std::pair<const char*, double>{"weight_distance", policy.weightDistance},
                            {"weight_incidence", policy.weightIncidence},
                            {"weight_occlusion", policy.weightOcclusion},
                            {"weight_resolution", policy.weightResolution}}) {
    if (!std::isfinite(entry.second) || entry.second < 0.0) {
      throw Invalid(entry.first, std::string(entry.first) + " must be finite and non-negative");
    }
  }
  if (!(policy.weightDistance + policy.weightIncidence + policy.weightOcclusion +
        policy.weightResolution > 0.0)) {
    throw Invalid("weight_distance", "at least one quality weight must be positive");
  }
}

/// Angle between a surface normal and the direction from the surface to the
/// sensor. Always finite: opposite/parallel cases clamp to 0/pi.
double IncidenceRad(const Vec3& unitNormal, const Vec3& toSensorUnit) noexcept {
  const double cosine = -unitNormal.dot(toSensorUnit);
  return std::acos(std::max(-1.0, std::min(1.0, cosine)));
}

enum class RayResult : std::uint8_t { kClear, kBlocked, kUnknown };

/// True when any triangle of `mesh` blocks the segment [from, to].
/// A hit at the far endpoint is the sample's own triangle, not an occluder.
/// A triangle whose indices do not resolve is skipped: an unassembled mesh
/// must not turn a coverage query into a crash (the scene builder reports the
/// topology error before any of this runs).
RayResult MeshBlocked(const Mesh& mesh, const Vec3& from, const Vec3& to,
                      std::size_t budget, std::size_t* tests) {
  const int vertexCount = static_cast<int>(mesh.vertices.size());
  for (const std::array<int, 3>& tri : mesh.triangles) {
    if (tri[0] < 0 || tri[1] < 0 || tri[2] < 0 || tri[0] >= vertexCount ||
        tri[1] >= vertexCount || tri[2] >= vertexCount) {
      continue;
    }
    if (*tests >= budget) return RayResult::kUnknown;
    ++*tests;
    double t = 0.0;
    if (!geom::SegmentTriangleIntersect(from, to, mesh.vertices[tri[0]],
                                        mesh.vertices[tri[1]],
                                        mesh.vertices[tri[2]], &t)) {
      continue;
    }
    if (t < 1.0 - kEndpointEpsilon) return RayResult::kBlocked;
  }
  return RayResult::kClear;
}

/// Both surfaces are solid occluders; callers pass which set to test.
/// `tests` is charged for every triangle actually tested and is the only
/// reason the answer can be "unknown" (budget exhausted).
RayResult CastRay(const Scene& scene, bool includeWorkpiece, bool includeObstacles,
                  const Vec3& from, const Vec3& to, std::size_t budget,
                  std::size_t* tests) {
  if (includeObstacles) {
    for (const Mesh& mesh : scene.obstacles) {
      const RayResult result = MeshBlocked(mesh, from, to, budget, tests);
      if (result != RayResult::kClear) return result;
    }
  }
  if (includeWorkpiece && !scene.workpiece.triangles.empty()) {
    return MeshBlocked(scene.workpiece, from, to, budget, tests);
  }
  return RayResult::kClear;
}

Vec3 OcclusionEndpoint(const Vec3& from, const Vec3& to,
                       double marginMm) noexcept {
  const Vec3 ray = to - from;
  const double length = ray.norm();
  if (!(length > 0.0) || !(marginMm > 0.0)) return to;
  const double shortened = std::max(0.0, length - marginMm);
  return from + ray * (shortened / length);
}

MeasurabilityPolicy PolicyFromNode(const nlohmann::json& node) {
  MeasurabilityPolicy policy;
  if (node.is_null()) return policy;
  if (!node.is_object()) {
    throw Invalid("measurability", "measurability policy must be a JSON object");
  }
  const auto number = [&](const char* key, double low, double high, bool openLow,
                          bool openHigh) -> double {
    auto it = node.find(key);
    if (it == node.end() || it->is_null()) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    if (!it->is_number() || !std::isfinite(it->get<double>())) {
      throw Invalid(std::string("measurability.") + key,
                    std::string("measurability.") + key +
                        " must be a finite number");
    }
    const double value = it->get<double>();
    const bool tooLow = openLow ? !(value > low) : !(value >= low);
    const bool tooHigh = openHigh ? !(value < high) : !(value <= high);
    if (tooLow || tooHigh) {
      throw Invalid(std::string("measurability.") + key,
                    std::string("measurability.") + key + " is out of range",
                    {{"value", value}, {"low", low}, {"high", high}});
    }
    return value;
  };

  double value = number("quality_best_threshold", 0.0, 1.0, true, true);
  if (std::isfinite(value)) policy.qualityBestThreshold = value;
  value = number("quality_min_threshold", 0.0, 1.0, true, true);
  if (std::isfinite(value)) policy.qualityMinThreshold = value;
  value = number("wd_best_window_mm", 0.0, 1e6, true, false);
  if (std::isfinite(value)) policy.wdBestWindowMm = value;
  value = number("occlusion_tolerance", 0.0, 1.0, false, false);
  if (std::isfinite(value)) policy.occlusionTolerance = value;
  value = number("weight_distance", 0.0, 1.0, false, false);
  if (std::isfinite(value)) policy.weightDistance = value;
  value = number("weight_incidence", 0.0, 1.0, false, false);
  if (std::isfinite(value)) policy.weightIncidence = value;
  value = number("weight_occlusion", 0.0, 1.0, false, false);
  if (std::isfinite(value)) policy.weightOcclusion = value;
  value = number("weight_resolution", 0.0, 1.0, false, false);
  if (std::isfinite(value)) policy.weightResolution = value;
  value = number("max_triangle_tests", 0.0, 1e9, false, false);
  if (std::isfinite(value)) policy.maxTriangleTests = static_cast<std::size_t>(value);

  auto flag = node.find("project_shadow");
  if (flag != node.end() && !flag->is_null()) {
    if (!flag->is_boolean()) {
      throw Invalid("measurability.project_shadow",
                    "measurability.project_shadow must be a boolean");
    }
    policy.projectShadow = flag->get<bool>();
  }

  if (!(policy.qualityMinThreshold <= policy.qualityBestThreshold)) {
    throw Invalid("measurability.quality_min_threshold",
                  "quality_min_threshold must not exceed quality_best_threshold",
                  {{"min", policy.qualityMinThreshold},
                   {"best", policy.qualityBestThreshold}});
  }
  const double weightSum = policy.weightDistance + policy.weightIncidence +
                           policy.weightOcclusion + policy.weightResolution;
  if (!(weightSum > 0.0)) {
    throw Invalid("measurability.weight_distance",
                  "at least one quality weight must be positive");
  }
  return policy;
}

}  // namespace

// ---------------------------------------------------------------------------
// Reason mask
// ---------------------------------------------------------------------------
namespace {

struct ReasonEntry {
  MeasurabilityReason reason;
  const char* name;
};

/// Evaluation order of §6.2. `PrimaryReasonName` walks this table, so the
/// reported reason never depends on the numeric bit value.
const ReasonEntry kReasonTable[] = {
    {MeasurabilityReason::kInputInvalid, "input_invalid"},
    {MeasurabilityReason::kBehindSensor, "behind_sensor"},
    {MeasurabilityReason::kBelowMinScanDistance, "below_min_scan_distance"},
    {MeasurabilityReason::kOutOfDof, "out_of_dof"},
    {MeasurabilityReason::kFovProfileOutOfRange, "fov_profile_out_of_range"},
    {MeasurabilityReason::kOutOfFov, "out_of_fov"},
    {MeasurabilityReason::kIncidenceExceeded, "incidence_exceeded"},
    {MeasurabilityReason::kProjectorOutOfFov, "projector_out_of_fov"},
    {MeasurabilityReason::kProjectorShadowed, "projector_shadowed"},
    {MeasurabilityReason::kOccluded, "occluded"},
    {MeasurabilityReason::kIkUnreachable, "ik_unreachable"},
    {MeasurabilityReason::kAxisUnreachable, "axis_unreachable"},
    {MeasurabilityReason::kCollisionDetected, "collision_detected"},
    {MeasurabilityReason::kProofIncomplete, "proof_incomplete"},
    {MeasurabilityReason::kConfigIncomplete, "config_incomplete"},
    {MeasurabilityReason::kCalibrationUnverified, "calibration_unverified"},
    {MeasurabilityReason::kBackendParityFailed, "backend_parity_failed"},
    {MeasurabilityReason::kNoSurfaceHit, "no_surface_hit"},
    {MeasurabilityReason::kLowModulation, "low_modulation"},
    {MeasurabilityReason::kLowContrast, "low_contrast"},
    {MeasurabilityReason::kSaturated, "saturated"},
    {MeasurabilityReason::kResolutionInsufficient, "resolution_insufficient"},
    {MeasurabilityReason::kLowQuality, "low_quality"},
};

}  // namespace

const char* ReasonName(MeasurabilityReason reason) noexcept {
  for (const ReasonEntry& entry : kReasonTable) {
    if (entry.reason == reason) return entry.name;
  }
  return "unknown";
}

const char* PrimaryReasonName(ReasonMask mask) noexcept {
  if (mask == 0) return "ok";
  for (const ReasonEntry& entry : kReasonTable) {
    if ((mask & ReasonBit(entry.reason)) != 0) return entry.name;
  }
  return "unknown";
}

std::vector<std::string> ReasonNames(ReasonMask mask) {
  std::vector<std::string> names;
  if (mask == 0) {
    names.emplace_back("ok");
    return names;
  }
  for (const ReasonEntry& entry : kReasonTable) {
    if ((mask & ReasonBit(entry.reason)) != 0) names.emplace_back(entry.name);
  }
  return names;
}

const char* MeasurabilityClassToString(MeasurabilityClass value) noexcept {
  switch (value) {
    case MeasurabilityClass::kBestMeasurable:
      return "best_measurable";
    case MeasurabilityClass::kDegradedMeasurable:
      return "degraded_measurable";
    case MeasurabilityClass::kUnmeasurable:
    default:
      return "unmeasurable";
  }
}

MeasurabilityClass MeasurabilityClassFromString(const std::string& text) {
  if (text == "best_measurable") return MeasurabilityClass::kBestMeasurable;
  if (text == "degraded_measurable") return MeasurabilityClass::kDegradedMeasurable;
  if (text == "unmeasurable") return MeasurabilityClass::kUnmeasurable;
  throw Invalid("classification", "unknown measurability classification: " + text,
                {{"allowed", {"best_measurable", "degraded_measurable", "unmeasurable"}}});
}

// ---------------------------------------------------------------------------
// Evidence and policy
// ---------------------------------------------------------------------------
nlohmann::json ThresholdEvidence::ToJson() const {
  return {{"name", name},     {"actual", actual},   {"limit", limit},
          {"unit", unit},     {"operator", op},     {"source", source},
          {"passed", passed}, {"confidence", confidence}};
}

MeasurabilityPolicy MeasurabilityPolicy::FromJson(const nlohmann::json& node) {
  return PolicyFromNode(node);
}

nlohmann::json MeasurabilityPolicy::ToJson() const {
  return {{"quality_best_threshold", qualityBestThreshold},
          {"quality_min_threshold", qualityMinThreshold},
          {"wd_best_window_mm", wdBestWindowMm},
          {"occlusion_tolerance", occlusionTolerance},
          {"weight_distance", weightDistance},
          {"weight_incidence", weightIncidence},
          {"weight_occlusion", weightOcclusion},
          {"weight_resolution", weightResolution},
          {"max_triangle_tests", maxTriangleTests},
          {"project_shadow", projectShadow}};
}

// ---------------------------------------------------------------------------
// Batches
// ---------------------------------------------------------------------------
void SampleBatch::Validate() const {
  const std::size_t n = ids.size();
  if (positionsWorldMm.size() != n || normalsWorld.size() != n ||
      weights.size() != n) {
    throw InspectError(
        ErrorCode::kTargetInvalid,
        "sample batch arrays must have the same length",
        {{"ids", n},
         {"positions", positionsWorldMm.size()},
         {"normals", normalsWorld.size()},
         {"weights", weights.size()}});
  }
  if (n == 0) {
    throw InspectError(ErrorCode::kTargetInvalid, "sample batch is empty");
  }
  double weightSum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (ids[i].empty()) {
      throw InspectError(ErrorCode::kTargetInvalid, "sample id must be non-empty",
                         {{"index", i}});
    }
    if (!positionsWorldMm[i].allFinite() || !normalsWorld[i].allFinite()) {
      throw InspectError(ErrorCode::kTargetInvalid,
                         "sample position and normal must be finite",
                         {{"index", i}, {"id", ids[i]}});
    }
    const double norm = normalsWorld[i].norm();
    if (!(norm > 1e-12)) {
      throw InspectError(ErrorCode::kTargetInvalid,
                         "sample normal must be normalisable",
                         {{"index", i}, {"id", ids[i]}, {"norm", norm}});
    }
    if (!(weights[i] >= 0.0) || !std::isfinite(weights[i])) {
      throw InspectError(ErrorCode::kTargetInvalid,
                         "sample weight must be finite and non-negative",
                         {{"index", i}, {"id", ids[i]}, {"weight", weights[i]}});
    }
    weightSum += weights[i];
  }
  if (!(weightSum > 0.0)) {
    throw InspectError(ErrorCode::kTargetInvalid,
                       "sample weights must sum to a positive value",
                       {{"weight_sum", weightSum}});
  }
}

void PoseBatch::Validate() const {
  const std::size_t n = ids.size();
  if (scannerToBase.size() != n || ikReachable.size() != n ||
      axisReachable.size() != n || collisionFree.size() != n) {
    throw InspectError(ErrorCode::kConfigInvalid,
                       "pose batch arrays must have the same length",
                       {{"ids", n},
                        {"scanner_to_base", scannerToBase.size()},
                        {"ik_reachable", ikReachable.size()},
                        {"axis_reachable", axisReachable.size()},
                        {"collision_free", collisionFree.size()}});
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (ids[i].empty()) {
      throw InspectError(ErrorCode::kConfigInvalid, "pose id must be non-empty",
                         {{"index", i}});
    }
    if (!IsRigidTransform(scannerToBase[i])) {
      throw InspectError(ErrorCode::kConfigInvalid,
                         "pose transform must be a finite rigid transform",
                         {{"index", i}, {"id", ids[i]}});
    }
    for (std::int8_t flag : {ikReachable[i], axisReachable[i], collisionFree[i]}) {
      if (flag != 1 && flag != 0 && flag != -1) {
        throw InspectError(
            ErrorCode::kConfigInvalid,
            "pose flags must be 1 (proven), 0 (impossible) or -1 (not evaluated)",
            {{"index", i}, {"value", static_cast<int>(flag)}});
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Chain
// ---------------------------------------------------------------------------
namespace {

void AddEvidence(std::vector<ThresholdEvidence>* out, const std::string& name,
                 double actual, double limit, const std::string& unit,
                 const std::string& op, const std::string& source, bool passed,
                 double confidence) {
  ThresholdEvidence evidence;
  evidence.name = name;
  evidence.actual = actual;
  evidence.limit = limit;
  evidence.unit = unit;
  evidence.op = op;
  evidence.source = source;
  evidence.passed = passed;
  evidence.confidence = confidence;
  out->push_back(std::move(evidence));
}

/// 1.0 at `best`, 0.0 at `worst`, linear in between.
double LinearScore(double value, double best, double worst) noexcept {
  if (!(worst > best)) return value <= best ? 1.0 : 0.0;
  return Clamp01((worst - value) / (worst - best));
}

}  // namespace

MeasurabilityVerdict EvaluateMeasurability(
    const Vec3& positionWorldMm, const Vec3& normalWorld,
    const Isometry3d& scannerToBase, const ScannerCapability& capability,
    const EffectiveFov& fov, const Scene* scene,
    const MeasurabilityPolicy& policy, const ReachabilityFlags& reachability,
    const std::string& poseId, const RayCaster* occluder) {
  MeasurabilityVerdict verdict;
  verdict.poseId = poseId;
  verdict.classification = MeasurabilityClass::kUnmeasurable;

  // --- 1. input validity ---------------------------------------------------
  if (!positionWorldMm.allFinite() || !normalWorld.allFinite() ||
      !(normalWorld.norm() > 1e-12) || !IsRigidTransform(scannerToBase) ||
      !reachability.IsValid()) {
    verdict.AddReason(MeasurabilityReason::kInputInvalid);
    verdict.primaryReason = PrimaryReasonName(verdict.reasonMask);
    return verdict;
  }
  ValidatePolicy(policy);
  if (!ScannerCapabilityMissingFields(capability).empty()) {
    verdict.AddReason(MeasurabilityReason::kConfigIncomplete);
    verdict.primaryReason = PrimaryReasonName(verdict.reasonMask);
    return verdict;
  }

  const Isometry3d baseToScanner = scannerToBase.inverse();
  const Vec3 p = baseToScanner * positionWorldMm;
  const Vec3 n = (baseToScanner.linear() * normalWorld).normalized();

  // --- 2. sensor frame and minimum scan distance --------------------------
  const double depth = p.z();
  if (!(depth > 0.0)) {
    verdict.AddReason(MeasurabilityReason::kBehindSensor);
    AddEvidence(&verdict.evidence, "depth_mm", depth, 0.0, "mm", ">",
                "scanner_capability", false, 1.0);
    verdict.primaryReason = PrimaryReasonName(verdict.reasonMask);
    return verdict;
  }
  const bool minScanKnown = capability.minScanDistanceMm > 0.0;
  const bool minScanOk = !minScanKnown || depth >= capability.minScanDistanceMm;
  AddEvidence(&verdict.evidence, "depth_mm", depth,
              capability.minScanDistanceMm, "mm", ">=", "scanner_capability",
              minScanOk, minScanKnown ? 1.0 : 0.0);
  if (!minScanOk) {
    verdict.AddReason(MeasurabilityReason::kBelowMinScanDistance);
    verdict.primaryReason = PrimaryReasonName(verdict.reasonMask);
    return verdict;
  }

  // --- 3. working distance / DOF ------------------------------------------
  const bool dofKnown = capability.dofMm.min > 0.0 && capability.dofMm.max > 0.0;
  if (!dofKnown) {
    // No effective DOF: nothing may be declared measurable on a guess.
    verdict.AddReason(MeasurabilityReason::kConfigIncomplete);
    AddEvidence(&verdict.evidence, "wd_mm", depth, 0.0, "mm", "<=",
                "scanner_capability", false, 0.0);
    verdict.primaryReason = PrimaryReasonName(verdict.reasonMask);
    return verdict;
  }
  const bool aboveNear = depth >= capability.dofMm.min;
  const bool belowFar = depth <= capability.dofMm.max;
  AddEvidence(&verdict.evidence, "wd_mm", depth, capability.dofMm.min, "mm",
              ">=", "scanner_capability", aboveNear, 1.0);
  AddEvidence(&verdict.evidence, "wd_mm", depth, capability.dofMm.max, "mm",
              "<=", "scanner_capability", belowFar, 1.0);
  if (!(aboveNear && belowFar)) {
    verdict.AddReason(MeasurabilityReason::kOutOfDof);
    verdict.primaryReason = PrimaryReasonName(verdict.reasonMask);
    return verdict;
  }

  // --- 4. FOV shape / profile ---------------------------------------------
  const FovEvaluation fovEvaluation = EvaluateFov(fov, p.x(), p.y(), depth);
  if (fovEvaluation.profileOutOfRange) {
    verdict.AddReason(MeasurabilityReason::kFovProfileOutOfRange);
    verdict.primaryReason = PrimaryReasonName(verdict.reasonMask);
    return verdict;
  }
  AddEvidence(&verdict.evidence, "fov_margin_mm", fovEvaluation.marginMm, 0.0,
              "mm", ">=", "scanner_capability", fovEvaluation.inside, 1.0);
  AddEvidence(&verdict.evidence, "fov_margin_ratio", fovEvaluation.marginRatio,
              0.0, "ratio", ">=", "scanner_capability", fovEvaluation.inside,
              1.0);
  if (!fovEvaluation.inside) {
    verdict.AddReason(MeasurabilityReason::kOutOfFov);
    verdict.primaryReason = PrimaryReasonName(verdict.reasonMask);
    return verdict;
  }

  // --- 5. camera and projector incidence ----------------------------------
  const Vec3 cameraDirection = p.normalized();  // sensor -> surface
  const double cameraIncidence = IncidenceRad(n, cameraDirection);
  const double bestIncidence = capability.BestIncidenceRad();
  const double maxIncidence = capability.MaxIncidenceRad();
  if (!(maxIncidence > 0.0)) {
    verdict.AddReason(MeasurabilityReason::kConfigIncomplete);
    verdict.primaryReason = PrimaryReasonName(verdict.reasonMask);
    return verdict;
  }
  const bool cameraIncidenceOk = cameraIncidence <= maxIncidence;
  AddEvidence(&verdict.evidence, "incidence_rad", cameraIncidence, maxIncidence,
              "rad", "<=", "scanner_capability", cameraIncidenceOk, 1.0);
  if (!cameraIncidenceOk) {
    verdict.AddReason(MeasurabilityReason::kIncidenceExceeded);
    verdict.primaryReason = PrimaryReasonName(verdict.reasonMask);
    return verdict;
  }
  const bool incidenceDegraded = bestIncidence > 0.0 && cameraIncidence > bestIncidence;

  // --- 6. projector reach and incidence ----------------------------------
  // The projector sits at -baseline on the x axis of the scanner frame and is
  // aimed at the best working-distance point on the optical axis. A parallel
  // axis is NOT usable: with a 333 mm baseline the projector would miss the
  // centre of the camera frame entirely. The aiming point is part of the
  // capability contract (`best_working_distance_mm`), so the assumption is
  // auditable rather than hidden.
  bool projectorDegraded = false;
  if (capability.projectorBaselineMm > 0.0) {
    const Vec3 projectorInScanner(-capability.projectorBaselineMm, 0.0, 0.0);
    const Vec3 toSurface = p - projectorInScanner;
    bool projectorInside = toSurface.z() > 0.0;
    if (projectorInside) {
      const double aimDepth =
          capability.bestWorkingDistanceMm > 0.0 ? capability.bestWorkingDistanceMm
                                                 : toSurface.z();
      const Vec3 aimPoint(0.0, 0.0, aimDepth);
      const Vec3 axis = (aimPoint - projectorInScanner).normalized();
      // Orthonormal projector frame; the world x axis is a safe helper because
      // the axis never aligns with it (baseline != 0).
      const Vec3 right = Vec3::UnitY().cross(axis).normalized();
      const Vec3 up = axis.cross(right).normalized();
      const Vec3 local(right.dot(toSurface), up.dot(toSurface), axis.dot(toSurface));
      const double localDepth = local.z();
      projectorInside = localDepth > 0.0;
      if (projectorInside) {
        const FovEvaluation projectorFov =
            EvaluateFov(fov, local.x(), local.y(), localDepth);
        projectorInside = projectorFov.inside;
        AddEvidence(&verdict.evidence, "projector_fov_margin_mm",
                    projectorFov.marginMm, 0.0, "mm", ">=",
                    "scanner_capability", projectorFov.inside, 1.0);
      }
    }
    AddEvidence(&verdict.evidence, "projector_fov_ok", projectorInside ? 1.0 : 0.0,
                1.0, "ratio", ">=", "scanner_capability", projectorInside, 1.0);
    if (!projectorInside) {
      verdict.AddReason(MeasurabilityReason::kProjectorOutOfFov);
      verdict.primaryReason = PrimaryReasonName(verdict.reasonMask);
      return verdict;
    }
    const double projectorIncidence = IncidenceRad(n, toSurface.normalized());
    const bool projectorIncidenceOk = projectorIncidence <= maxIncidence;
    AddEvidence(&verdict.evidence, "projector_incidence_rad", projectorIncidence,
                maxIncidence, "rad", "<=", "scanner_capability",
                projectorIncidenceOk, 1.0);
    if (!projectorIncidenceOk) {
      verdict.AddReason(MeasurabilityReason::kIncidenceExceeded);
      verdict.primaryReason = PrimaryReasonName(verdict.reasonMask);
      return verdict;
    }
    projectorDegraded = bestIncidence > 0.0 && projectorIncidence > bestIncidence;
  }

  // --- 7. ray occlusion ---------------------------------------------------
  // Rays are cast in BASE coordinates, the frame the scene geometry lives in;
  // the scanner-frame transform above is only for the FOV/DOF judging.
  // A stage that cannot be evaluated is never "clear": it raises
  // PROOF_INCOMPLETE, which keeps the point out of BEST_MEASURABLE.
  int raysTested = 0;
  int raysBlocked = 0;
  bool cameraBlocked = false;
  bool projectorBlocked = false;
  bool occlusionEvaluated = false;
  if (scene != nullptr && policy.maxTriangleTests > 0) {
    std::size_t tests = 0;
    bool budgetExhausted = false;
    // Both backends share the exact predicate, endpoint rule and budget
    // accounting; the BVH only skips triangles whose AABB cannot intersect.
    const auto trace = [&](const Vec3& origin, const Vec3& endpoint) -> RayResult {
      if (occluder != nullptr) {
        const SegmentStatus status = occluder->BlockedSegment(
            origin, endpoint, policy.maxTriangleTests, &tests);
        if (status == SegmentStatus::kBudgetExhausted) return RayResult::kUnknown;
        return status == SegmentStatus::kBlocked ? RayResult::kBlocked
                                                 : RayResult::kClear;
      }
      return CastRay(*scene, true, true, origin, endpoint,
                     policy.maxTriangleTests, &tests);
    };
    const Vec3 sensorOrigin = scannerToBase.translation();
    const Vec3 cameraEndpoint = OcclusionEndpoint(
        sensorOrigin, positionWorldMm, capability.occlusionMarginMm);
    const RayResult cameraRay = trace(sensorOrigin, cameraEndpoint);
    if (cameraRay == RayResult::kUnknown) {
      budgetExhausted = true;
    } else {
      ++raysTested;
      cameraBlocked = cameraRay == RayResult::kBlocked;
      if (cameraBlocked) ++raysBlocked;
    }

    if (!budgetExhausted && policy.projectShadow &&
        capability.projectorBaselineMm > 0.0) {
      const Vec3 projectorOrigin =
          scannerToBase * Vec3(-capability.projectorBaselineMm, 0.0, 0.0);
      const Vec3 projectorEndpoint = OcclusionEndpoint(
          projectorOrigin, positionWorldMm, capability.occlusionMarginMm);
      const RayResult projectorRay = trace(projectorOrigin, projectorEndpoint);
      if (projectorRay == RayResult::kUnknown) {
        budgetExhausted = true;
      } else {
        ++raysTested;
        projectorBlocked = projectorRay == RayResult::kBlocked;
        if (projectorBlocked) ++raysBlocked;
      }
    }
    occlusionEvaluated = raysTested > 0;
    if (budgetExhausted) verdict.AddReason(MeasurabilityReason::kProofIncomplete);
  } else {
    verdict.AddReason(MeasurabilityReason::kProofIncomplete);
  }

  const double occlusionRatio =
      raysTested > 0 ? static_cast<double>(raysBlocked) / static_cast<double>(raysTested)
                     : 0.0;
  verdict.occlusionRatio = occlusionRatio;
  verdict.occlusionEvaluated = occlusionEvaluated;
  const double occlusionTolerance = capability.occlusionTolerance;
  const bool occlusionWithinTolerance = occlusionRatio <= occlusionTolerance;
  AddEvidence(&verdict.evidence, "occlusion_ratio", occlusionRatio,
              occlusionTolerance, "ratio", "<=", "scanner_capability",
              occlusionWithinTolerance, occlusionEvaluated ? 1.0 : 0.0);
  AddEvidence(&verdict.evidence, "occlusion_margin_mm",
              capability.occlusionMarginMm, capability.occlusionMarginMm,
              "mm", "<=", "scanner_capability", true, 1.0);
  const bool blocked = cameraBlocked || projectorBlocked;
  if (blocked && (capability.occlusionPolicy == OcclusionPolicy::kReject ||
                  (capability.occlusionPolicy == OcclusionPolicy::kTolerance &&
                   !occlusionWithinTolerance))) {
    if (cameraBlocked) verdict.AddReason(MeasurabilityReason::kOccluded);
    if (projectorBlocked) verdict.AddReason(MeasurabilityReason::kProjectorShadowed);
  }

  // --- 8. pose reachability ------------------------------------------------
  const std::int8_t ikReachable = reachability.ikReachable;
  const std::int8_t axisReachable = reachability.axisReachable;
  const std::int8_t collisionFree = reachability.collisionFree;
  if (ikReachable == 0) verdict.AddReason(MeasurabilityReason::kIkUnreachable);
  if (axisReachable == 0) verdict.AddReason(MeasurabilityReason::kAxisUnreachable);
  if (ikReachable < 0 || axisReachable < 0) {
    verdict.AddReason(MeasurabilityReason::kProofIncomplete);
  }
  AddEvidence(&verdict.evidence, "ik_reachable", ikReachable == 1 ? 1.0 : 0.0, 1.0,
              "ratio", "==", "pose_verdict", ikReachable == 1,
              ikReachable < 0 ? 0.0 : 1.0);
  AddEvidence(&verdict.evidence, "axis_reachable",
              axisReachable == 1 ? 1.0 : 0.0, 1.0, "ratio", "==", "pose_verdict",
              axisReachable == 1, axisReachable < 0 ? 0.0 : 1.0);

  // --- 9. collision and proof completeness --------------------------------
  if (collisionFree == 0) verdict.AddReason(MeasurabilityReason::kCollisionDetected);
  if (collisionFree < 0) verdict.AddReason(MeasurabilityReason::kProofIncomplete);
  AddEvidence(&verdict.evidence, "collision_free",
              collisionFree == 1 ? 1.0 : 0.0, 1.0, "ratio", "==",
              "pose_verdict", collisionFree == 1, collisionFree < 0 ? 0.0 : 1.0);

  // --- 10. quality --------------------------------------------------------
  // Calibration status is NOT a measurability reason: an uncalibrated scanner
  // may still be simulated and inspected. It blocks the export gate instead
  // (design §10.5: CALIBRATION_UNVERIFIED = "只允许仿真/诊断").
  const double bestWd = capability.bestWorkingDistanceMm;
  const bool bestWdKnown = bestWd > 0.0;
  double distanceScore = 1.0;
  double distanceConfidence = 1.0;
  if (bestWdKnown) {
    const double halfSpan =
        std::max((capability.dofMm.max - capability.dofMm.min) * 0.5, 1e-9);
    distanceScore = Clamp01(1.0 - std::abs(depth - bestWd) / halfSpan);
  } else {
    distanceConfidence = 0.0;
  }
  const bool withinBestWindow =
      bestWdKnown && std::abs(depth - bestWd) <= policy.wdBestWindowMm;
  AddEvidence(&verdict.evidence, "wd_window_mm", depth, policy.wdBestWindowMm, "mm",
              "<=", "quality_policy", withinBestWindow, distanceConfidence);

  const double incidenceWorst = maxIncidence > 0.0 ? maxIncidence : kPi * 0.5;
  double incidenceScore = LinearScore(cameraIncidence, bestIncidence, incidenceWorst);
  if (projectorDegraded) incidenceScore = std::min(incidenceScore, 0.5);
  const double occlusionScore = occlusionEvaluated ? Clamp01(1.0 - occlusionRatio) : 0.0;

  double resolutionScore = 1.0;
  if (capability.resolution.pointSpacingMm > 0.0) {
    FootprintMm footprint;
    if (fov.Footprint(depth, &footprint)) {
      const double dimension = std::max(footprint.MaxDimension(), 1e-9);
      // Fraction of the frame left per point: 1.0 means the scanner resolves
      // the whole footprint with room to spare.
      resolutionScore = Clamp01(1.0 - capability.resolution.pointSpacingMm / dimension);
      AddEvidence(&verdict.evidence, "point_spacing_mm",
                  capability.resolution.pointSpacingMm, dimension, "mm", "<",
                  "scanner_capability",
                  capability.resolution.pointSpacingMm < dimension, 1.0);
    }
  }

  const double weightSum = policy.weightDistance + policy.weightIncidence +
                           policy.weightOcclusion + policy.weightResolution;
  verdict.qualityScore = (policy.weightDistance * distanceScore +
                          policy.weightIncidence * incidenceScore +
                          policy.weightOcclusion * occlusionScore +
                          policy.weightResolution * resolutionScore) /
                         weightSum;
  AddEvidence(&verdict.evidence, "quality_score", verdict.qualityScore,
              policy.qualityBestThreshold, "ratio", ">=", "quality_policy",
              verdict.qualityScore >= policy.qualityBestThreshold,
              distanceConfidence);
  AddEvidence(&verdict.evidence, "quality_score", verdict.qualityScore,
              policy.qualityMinThreshold, "ratio", ">=", "quality_policy",
              verdict.qualityScore >= policy.qualityMinThreshold, 1.0);

  // --- classification ----------------------------------------------------
  verdict.primaryReason = PrimaryReasonName(verdict.reasonMask);
  if (verdict.reasonMask != 0) {
    verdict.classification = MeasurabilityClass::kUnmeasurable;
    verdict.effectiveScore = 0.0;
    return verdict;
  }
  const bool incidenceBest = !incidenceDegraded && !projectorDegraded;
  const bool qualityBest = verdict.qualityScore >= policy.qualityBestThreshold;
  if (withinBestWindow && incidenceBest && qualityBest && occlusionWithinTolerance) {
    verdict.classification = MeasurabilityClass::kBestMeasurable;
    verdict.effectiveScore = verdict.qualityScore;
    return verdict;
  }
  if (verdict.qualityScore >= policy.qualityMinThreshold) {
    verdict.classification = MeasurabilityClass::kDegradedMeasurable;
    verdict.effectiveScore = verdict.qualityScore;
    return verdict;
  }
  verdict.AddReason(MeasurabilityReason::kLowQuality);
  verdict.classification = MeasurabilityClass::kUnmeasurable;
  verdict.effectiveScore = 0.0;
  verdict.primaryReason = PrimaryReasonName(verdict.reasonMask);
  return verdict;
}

// ---------------------------------------------------------------------------
// Result serialisation and batch evaluation
// ---------------------------------------------------------------------------
nlohmann::json MeasurabilityVerdict::ToJson() const {
  nlohmann::json evidenceJson = nlohmann::json::array();
  for (const ThresholdEvidence& item : evidence) {
    evidenceJson.push_back(item.ToJson());
  }
  nlohmann::json reasons = nlohmann::json::array();
  for (const std::string& name : ReasonNames(reasonMask)) {
    reasons.push_back(name);
  }
  return {{"sample_id", sampleId},
          {"pose_id", poseId},
          {"classification", MeasurabilityClassToString(classification)},
          {"reason_mask_u64", reasonMask},
          {"primary_reason", primaryReason},
          {"reasons", reasons},
          {"quality_score", qualityScore},
          {"effective_score", effectiveScore},
          {"occlusion_ratio", occlusionRatio},
          {"occlusion_evaluated", occlusionEvaluated},
          {"threshold_evidence", evidenceJson}};
}

nlohmann::json MeasurabilityBatchResult::classificationCounts() const {
  nlohmann::json counts = {{"best_measurable", 0},
                           {"degraded_measurable", 0},
                           {"unmeasurable", 0}};
  for (const MeasurabilityVerdict& verdict : verdicts) {
    const char* key = MeasurabilityClassToString(verdict.classification);
    counts[key] = counts[key].get<int>() + 1;
  }
  return counts;
}

nlohmann::json MeasurabilityBatchResult::reasonCounts() const {
  nlohmann::json counts = nlohmann::json::object();
  for (const MeasurabilityVerdict& verdict : verdicts) {
    for (const std::string& name : ReasonNames(verdict.reasonMask)) {
      counts[name] = counts.contains(name) ? counts[name].get<int>() + 1 : 1;
    }
  }
  return counts;
}

namespace {

/// Single-entry, content-addressed cache of the scene occlusion BVH.
///
/// Planning calls the batch evaluators hundreds of times against the same
/// immutable scene; rebuilding the triangle BVH on every call cost ~0.6 ms
/// even for a one-pose batch with a 2.5k-triangle workpiece.  The cache keeps
/// a byte-exact copy of the indexed geometry it was built from and compares
/// the live scene against it before reusing the BVH, so any in-place edit of
/// the scene meshes (the Scene fields are writable from Python) still forces
/// a rebuild and the result is identical to one built from scratch.
struct SceneBvhCache {
  std::mutex mutex;
  bool valid = false;
  std::vector<Eigen::Vector3d> vertices;
  std::vector<std::array<int, 3>> triangles;
  std::shared_ptr<const RayCaster> caster;
};

SceneBvhCache& SceneBvhCacheInstance() {
  static SceneBvhCache cache;
  return cache;
}

/// True when every mesh the builder indexes has the cached counts and bytes.
bool MatchesSceneCache(const Scene& scene, const SceneBvhCache& cache) {
  if (!cache.valid || cache.caster == nullptr) return false;
  std::size_t vBase = 0;
  std::size_t tBase = 0;
  const auto matches = [&](const Mesh& mesh) -> bool {
    if (mesh.triangles.empty()) return true;
    const std::size_t vc = mesh.vertices.size();
    const std::size_t tc = mesh.triangles.size();
    if (vBase + vc > cache.vertices.size() ||
        tBase + tc > cache.triangles.size()) {
      return false;
    }
    if (vc != 0 &&
        std::memcmp(mesh.vertices.data(), cache.vertices.data() + vBase,
                    vc * sizeof(Eigen::Vector3d)) != 0) {
      return false;
    }
    if (std::memcmp(mesh.triangles.data(), cache.triangles.data() + tBase,
                    tc * sizeof(std::array<int, 3>)) != 0) {
      return false;
    }
    vBase += vc;
    tBase += tc;
    return true;
  };
  if (!matches(scene.workpiece)) return false;
  for (const Mesh& mesh : scene.obstacles) {
    if (!matches(mesh)) return false;
  }
  return vBase == cache.vertices.size() && tBase == cache.triangles.size();
}

// One occlusion BVH per scene geometry: every (pose, sample) query of a call
// shares the same scene, and repeated calls share the cached build instead of
// paying it again (see ``SceneBvhCache``).
std::shared_ptr<const RayCaster> BuildSceneRayCaster(
    const Scene& scene, const MeasurabilityPolicy& policy) {
  if (!(policy.maxTriangleTests > 0)) return nullptr;
  SceneBvhCache& cache = SceneBvhCacheInstance();
  std::lock_guard<std::mutex> lock(cache.mutex);
  if (MatchesSceneCache(scene, cache)) return cache.caster;
  cache.valid = false;
  cache.caster.reset();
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
  cache.vertices.resize(vertexTotal);
  cache.triangles.resize(triangleTotal);
  std::size_t vBase = 0;
  std::size_t tBase = 0;
  const auto append = [&](const Mesh& mesh) {
    if (mesh.triangles.empty()) return;
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
      vertices.row(static_cast<Eigen::Index>(vBase + i)) =
          mesh.vertices[i].transpose();
      cache.vertices[vBase + i] = mesh.vertices[i];
    }
    for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
      const std::array<int, 3>& tri = mesh.triangles[i];
      triangles.row(static_cast<Eigen::Index>(tBase + i)) <<
          static_cast<int>(vBase) + tri[0],
          static_cast<int>(vBase) + tri[1],
          static_cast<int>(vBase) + tri[2];
      cache.triangles[tBase + i] = tri;
    }
    vBase += mesh.vertices.size();
    tBase += mesh.triangles.size();
  };
  if (!scene.workpiece.triangles.empty()) append(scene.workpiece);
  for (const Mesh& mesh : scene.obstacles) append(mesh);
  auto built = std::make_shared<RayCaster>();
  built->Build(vertices, triangles);
  if (built->triangle_count() <= 0) {
    cache.vertices.clear();
    cache.triangles.clear();
    return nullptr;
  }
  cache.caster = built;
  cache.valid = true;
  return cache.caster;
}

}  // namespace

std::shared_ptr<const RayCaster> BuildSceneOccluder(
    const Scene& scene, const MeasurabilityPolicy& policy) {
  return BuildSceneRayCaster(scene, policy);
}

MeasurabilityBatchResult EvaluateMeasurabilityBatch(
    const SampleBatch& samples, const PoseBatch& poses,
    const ScannerCapability& capability, const Scene& scene,
    const MeasurabilityPolicy& policy) {
  samples.Validate();
  poses.Validate();
  if (poses.Size() == 0) {
    throw InspectError(ErrorCode::kConfigInvalid,
                       "pose batch is empty: nothing can be measured");
  }
  ValidateScannerCapability(capability, CapabilityValidation::kDraft);
  ValidatePolicy(policy);
  const EffectiveFov fov = MakeEffectiveFov(capability);

  const std::shared_ptr<const RayCaster> accel =
      BuildSceneRayCaster(scene, policy);
  const RayCaster* occluder = accel.get();

  MeasurabilityBatchResult result;
  result.verdicts.reserve(samples.Size());
  result.allPoseVerdicts.reserve(samples.Size());
  result.dispatch = {{"stage", "measurability"},
                     {"requested_backend", "cpu"},
                     {"effective_backend", "cpu-ref-v1"},
                     {"fallback_reason", nullptr}};
  result.effectiveThresholds = policy.ToJson();
  result.qualityMatrix.assign(samples.Size() * poses.Size(), 0.0);

  for (std::size_t s = 0; s < samples.Size(); ++s) {
    MeasurabilityVerdict best;
    bool haveBest = false;
    ReasonMask unionMask = 0;
    std::vector<MeasurabilityVerdict> poseVerdicts;
    poseVerdicts.reserve(poses.Size());
    for (std::size_t p = 0; p < poses.Size(); ++p) {
      ReachabilityFlags reachability;
      reachability.ikReachable = poses.ikReachable[p];
      reachability.axisReachable = poses.axisReachable[p];
      reachability.collisionFree = poses.collisionFree[p];
      MeasurabilityVerdict verdict = EvaluateMeasurability(
          samples.positionsWorldMm[s], samples.normalsWorld[s],
          poses.scannerToBase[p], capability, fov, &scene, policy,
          reachability, poses.ids[p], occluder);
      unionMask |= verdict.reasonMask;
      if (verdict.Measurable() && verdict.qualityScore > 0.0) {
        result.qualityMatrix[s * poses.Size() + p] = verdict.qualityScore;
      }
      poseVerdicts.push_back(verdict);
      // Highest effective score wins; ties keep the earlier pose so the
      // result never depends on evaluation order.
      if (verdict.Measurable() &&
          (!haveBest || verdict.effectiveScore > best.effectiveScore)) {
        best = verdict;
        haveBest = true;
      }
    }
    result.allPoseVerdicts.push_back(poseVerdicts);
    if (!haveBest) {
      best.sampleId = samples.ids[s];
      best.poseId.clear();
      best.classification = MeasurabilityClass::kUnmeasurable;
      best.reasonMask = unionMask;
      best.primaryReason = PrimaryReasonName(unionMask);
      best.qualityScore = 0.0;
      best.effectiveScore = 0.0;
    }
    best.sampleId = samples.ids[s];
    result.verdicts.push_back(std::move(best));
  }
  return result;
}

namespace {

/// Score of one (sample, pose) pair on the same chain as
/// `EvaluateMeasurability`, with every per-pair validation, evidence string
/// and verdict bookkeeping hoisted out (the batch entry points already
/// validate the whole batch, and the caller only consumes `quality > 0`).
/// Returns `qualityScore` when the pair is measurable with a positive score,
/// `0.0` otherwise.  Every early return corresponds to a reason bit that makes
/// the verdict unmeasurable; the quality formula is kept verbatim.
double FastPairScore(const Vec3& positionWorldMm, const Vec3& normalWorld,
                     const Isometry3d& scannerToBase,
                     const Isometry3d& baseToScanner,
                     const ScannerCapability& capability,
                     const EffectiveFov& fov, const Scene* scene,
                     const MeasurabilityPolicy& policy,
                     const RayCaster* occluder,
                     const ReachabilityFlags& reachability) {
  const Vec3 p = baseToScanner * positionWorldMm;
  const Vec3 n = (baseToScanner.linear() * normalWorld).normalized();

  // --- 2. sensor frame and minimum scan distance --------------------------
  const double depth = p.z();
  if (!(depth > 0.0)) return 0.0;
  if (capability.minScanDistanceMm > 0.0 &&
      depth < capability.minScanDistanceMm) {
    return 0.0;
  }

  // --- 3. working distance / DOF ------------------------------------------
  if (!(capability.dofMm.min > 0.0 && capability.dofMm.max > 0.0)) return 0.0;
  if (!(depth >= capability.dofMm.min)) return 0.0;
  if (!(depth <= capability.dofMm.max)) return 0.0;

  // --- 4. FOV shape / profile ---------------------------------------------
  const FovEvaluation fovEvaluation = EvaluateFov(fov, p.x(), p.y(), depth);
  if (!fovEvaluation.inside) return 0.0;

  // --- 5. camera and projector incidence ----------------------------------
  const Vec3 cameraDirection = p.normalized();
  const double cameraIncidence = IncidenceRad(n, cameraDirection);
  const double bestIncidence = capability.BestIncidenceRad();
  const double maxIncidence = capability.MaxIncidenceRad();
  if (!(maxIncidence > 0.0)) return 0.0;
  if (!(cameraIncidence <= maxIncidence)) return 0.0;
  const bool incidenceDegraded =
      bestIncidence > 0.0 && cameraIncidence > bestIncidence;

  // --- 6. projector reach and incidence ----------------------------------
  bool projectorDegraded = false;
  if (capability.projectorBaselineMm > 0.0) {
    const Vec3 projectorInScanner(-capability.projectorBaselineMm, 0.0, 0.0);
    const Vec3 toSurface = p - projectorInScanner;
    bool projectorInside = toSurface.z() > 0.0;
    if (projectorInside) {
      const double aimDepth =
          capability.bestWorkingDistanceMm > 0.0
              ? capability.bestWorkingDistanceMm
              : toSurface.z();
      const Vec3 aimPoint(0.0, 0.0, aimDepth);
      const Vec3 axis = (aimPoint - projectorInScanner).normalized();
      const Vec3 right = Vec3::UnitY().cross(axis).normalized();
      const Vec3 up = axis.cross(right).normalized();
      const Vec3 local(right.dot(toSurface), up.dot(toSurface),
                       axis.dot(toSurface));
      const double localDepth = local.z();
      projectorInside = localDepth > 0.0;
      if (projectorInside) {
        const FovEvaluation projectorFov =
            EvaluateFov(fov, local.x(), local.y(), localDepth);
        projectorInside = projectorFov.inside;
      }
    }
    if (!projectorInside) return 0.0;
    const double projectorIncidence =
        IncidenceRad(n, toSurface.normalized());
    if (!(projectorIncidence <= maxIncidence)) return 0.0;
    projectorDegraded =
        bestIncidence > 0.0 && projectorIncidence > bestIncidence;
  }

  // --- 7. ray occlusion ---------------------------------------------------
  if (scene == nullptr || !(policy.maxTriangleTests > 0)) return 0.0;
  int raysTested = 0;
  int raysBlocked = 0;
  bool cameraBlocked = false;
  bool projectorBlocked = false;
  {
    std::size_t tests = 0;
    const auto trace = [&](const Vec3& origin, const Vec3& endpoint) -> RayResult {
      if (occluder != nullptr) {
        const SegmentStatus status = occluder->BlockedSegment(
            origin, endpoint, policy.maxTriangleTests, &tests);
        if (status == SegmentStatus::kBudgetExhausted) return RayResult::kUnknown;
        return status == SegmentStatus::kBlocked ? RayResult::kBlocked
                                                 : RayResult::kClear;
      }
      return CastRay(*scene, true, true, origin, endpoint,
                     policy.maxTriangleTests, &tests);
    };
    const Vec3 sensorOrigin = scannerToBase.translation();
    const Vec3 cameraEndpoint = OcclusionEndpoint(
        sensorOrigin, positionWorldMm, capability.occlusionMarginMm);
    // A budget-exhausted ray raises PROOF_INCOMPLETE -> unmeasurable.
    const RayResult cameraRay = trace(sensorOrigin, cameraEndpoint);
    if (cameraRay == RayResult::kUnknown) return 0.0;
    ++raysTested;
    cameraBlocked = cameraRay == RayResult::kBlocked;
    if (cameraBlocked) ++raysBlocked;

    if (policy.projectShadow && capability.projectorBaselineMm > 0.0) {
      const Vec3 projectorOrigin =
          scannerToBase * Vec3(-capability.projectorBaselineMm, 0.0, 0.0);
      const Vec3 projectorEndpoint = OcclusionEndpoint(
          projectorOrigin, positionWorldMm, capability.occlusionMarginMm);
      const RayResult projectorRay = trace(projectorOrigin, projectorEndpoint);
      if (projectorRay == RayResult::kUnknown) return 0.0;
      ++raysTested;
      projectorBlocked = projectorRay == RayResult::kBlocked;
      if (projectorBlocked) ++raysBlocked;
    }
  }
  const double occlusionRatio =
      raysTested > 0
          ? static_cast<double>(raysBlocked) / static_cast<double>(raysTested)
          : 0.0;
  const double occlusionTolerance = capability.occlusionTolerance;
  const bool occlusionWithinTolerance = occlusionRatio <= occlusionTolerance;
  const bool blocked = cameraBlocked || projectorBlocked;
  if (blocked && (capability.occlusionPolicy == OcclusionPolicy::kReject ||
                  (capability.occlusionPolicy == OcclusionPolicy::kTolerance &&
                   !occlusionWithinTolerance))) {
    return 0.0;
  }

  // --- 8./9. pose reachability and collision ------------------------------
  if (reachability.ikReachable == 0 || reachability.axisReachable == 0 ||
      reachability.collisionFree == 0) {
    return 0.0;
  }
  if (reachability.ikReachable < 0 || reachability.axisReachable < 0 ||
      reachability.collisionFree < 0) {
    return 0.0;
  }

  // --- 10. quality ---------------------------------------------------------
  const double bestWd = capability.bestWorkingDistanceMm;
  const bool bestWdKnown = bestWd > 0.0;
  double distanceScore = 1.0;
  if (bestWdKnown) {
    const double halfSpan =
        std::max((capability.dofMm.max - capability.dofMm.min) * 0.5, 1e-9);
    distanceScore = Clamp01(1.0 - std::abs(depth - bestWd) / halfSpan);
  }
  const bool withinBestWindow =
      bestWdKnown && std::abs(depth - bestWd) <= policy.wdBestWindowMm;

  const double incidenceWorst = maxIncidence > 0.0 ? maxIncidence : kPi * 0.5;
  double incidenceScore = LinearScore(cameraIncidence, bestIncidence, incidenceWorst);
  if (projectorDegraded) incidenceScore = std::min(incidenceScore, 0.5);
  // Occlusion was evaluated on every surviving path above.
  const double occlusionScore = Clamp01(1.0 - occlusionRatio);

  double resolutionScore = 1.0;
  if (capability.resolution.pointSpacingMm > 0.0) {
    // `EvaluateFov` above already filled the footprint for this depth.
    const double dimension = std::max(fovEvaluation.footprint.MaxDimension(), 1e-9);
    resolutionScore = Clamp01(1.0 - capability.resolution.pointSpacingMm / dimension);
  }

  const double weightSum = policy.weightDistance + policy.weightIncidence +
                           policy.weightOcclusion + policy.weightResolution;
  const double qualityScore =
      (policy.weightDistance * distanceScore +
       policy.weightIncidence * incidenceScore +
       policy.weightOcclusion * occlusionScore +
       policy.weightResolution * resolutionScore) /
      weightSum;

  // --- classification ------------------------------------------------------
  if (!(qualityScore > 0.0)) return 0.0;
  const bool incidenceBest = !incidenceDegraded && !projectorDegraded;
  const bool qualityBest = qualityScore >= policy.qualityBestThreshold;
  if (withinBestWindow && incidenceBest && qualityBest && occlusionWithinTolerance) {
    return qualityScore;
  }
  if (qualityScore >= policy.qualityMinThreshold) return qualityScore;
  return 0.0;
}

}  // namespace

std::vector<double> EvaluateMeasurabilityQualityMatrix(
    const SampleBatch& samples, const PoseBatch& poses,
    const ScannerCapability& capability, const Scene& scene,
    const MeasurabilityPolicy& policy) {
  samples.Validate();
  poses.Validate();
  if (poses.Size() == 0) {
    throw InspectError(ErrorCode::kConfigInvalid,
                       "pose batch is empty: nothing can be measured");
  }
  ValidateScannerCapability(capability, CapabilityValidation::kDraft);
  ValidatePolicy(policy);

  const std::size_t sampleCount = samples.Size();
  const std::size_t poseCount = poses.Size();
  std::vector<double> matrix(sampleCount * poseCount, 0.0);
  // Matches the per-pair `kConfigIncomplete` branch of EvaluateMeasurability:
  // a capability with missing fields measures nothing.
  if (!ScannerCapabilityMissingFields(capability).empty()) return matrix;

  const EffectiveFov fov = MakeEffectiveFov(capability);
  const std::shared_ptr<const RayCaster> accel =
      BuildSceneRayCaster(scene, policy);
  const RayCaster* occluder = accel.get();

  std::vector<Isometry3d> baseToScanner(poseCount);
  for (std::size_t p = 0; p < poseCount; ++p) {
    baseToScanner[p] = poses.scannerToBase[p].inverse();
  }
  // Every (sample, pose) entry is an independent pure computation over
  // read-only inputs (the BVH query is const), so splitting the sample rows
  // across threads leaves each matrix entry bit-identical to the serial
  // reference while using the idle cores of a candidate sweep.  Threads own
  // whole sample rows, so their writes never share a cache line.
  const auto evaluateRows = [&](std::size_t begin, std::size_t end) {
    for (std::size_t s = begin; s < end; ++s) {
      const Vec3& positionWorldMm = samples.positionsWorldMm[s];
      const Vec3& normalWorld = samples.normalsWorld[s];
      double* row = matrix.data() + s * poseCount;
      for (std::size_t p = 0; p < poseCount; ++p) {
        ReachabilityFlags reachability;
        reachability.ikReachable = poses.ikReachable[p];
        reachability.axisReachable = poses.axisReachable[p];
        reachability.collisionFree = poses.collisionFree[p];
        row[p] = FastPairScore(positionWorldMm, normalWorld,
                               poses.scannerToBase[p], baseToScanner[p],
                               capability, fov, &scene, policy, occluder,
                               reachability);
      }
    }
  };
  const unsigned hardware = std::thread::hardware_concurrency();
  const std::size_t pairCount = sampleCount * poseCount;
  // Scale the worker count with the work: the smooth-route expansion batches
  // are only ~10k pairs, too small for a fixed 8-way split to pay for the
  // thread spawns, while a 50k-pair sweep wants all of them.
  const std::size_t byWork = std::max<std::size_t>(1, pairCount / 1536);
  const std::size_t threadCount = std::max<std::size_t>(
      1, std::min<std::size_t>(std::min<unsigned>(hardware, 12u), byWork));
  if (threadCount <= 1 || pairCount < 3072) {
    evaluateRows(0, sampleCount);
    return matrix;
  }
  std::vector<std::thread> workers;
  workers.reserve(threadCount - 1);
  const std::size_t chunk = (sampleCount + threadCount - 1) / threadCount;
  for (std::size_t t = 1; t < threadCount; ++t) {
    const std::size_t begin = t * chunk;
    if (begin >= sampleCount) break;
    workers.emplace_back(evaluateRows, begin,
                         std::min(sampleCount, begin + chunk));
  }
  evaluateRows(0, std::min(sampleCount, chunk));
  for (std::thread& worker : workers) worker.join();
  return matrix;
}

}  // namespace inspect_studio
