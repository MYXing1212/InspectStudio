// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Unified surface measurability chain (GPU-first scanner design §6).
//
// ONE ordered decision chain per (sample, scanner pose). Python and the GUI
// never re-implement a threshold: they read the `ThresholdEvidence` this
// header produces, so a report line and a heat-map pixel can never disagree.
//
// Order (§6.2), and the reason bit each stage may raise:
//   1 input validity .......................... INPUT_INVALID
//   2 sensor frame / min scan distance ........ BEHIND_SENSOR, BELOW_MIN_SCAN_DISTANCE
//   3 WD / DOF ................................ OUT_OF_DOF
//   4 FOV shape / profile ..................... OUT_OF_FOV, FOV_PROFILE_OUT_OF_RANGE
//   5 camera + projector incidence ............ INCIDENCE_EXCEEDED
//   6 projector reach / shadow ................ PROJECTOR_OUT_OF_FOV, PROJECTOR_SHADOWED
//   7 ray occlusion (camera + projector) ...... OCCLUDED
//   8 pose reachability (IK / external axis) .. IK_UNREACHABLE, AXIS_UNREACHABLE
//   9 collision / proof completeness .......... COLLISION_DETECTED, PROOF_INCOMPLETE
//  10 imaging quality / resolution ............ LOW_QUALITY, RESOLUTION_INSUFFICIENT
//
// A stage that cannot be evaluated is never silently "passed": it records
// `PROOF_INCOMPLETE` (or `CONFIG_INCOMPLETE` for a missing judging quantity),
// which keeps the point out of BEST_MEASURABLE (§6.3).

#ifndef INSPECT_MEASURABILITY_H_
#define INSPECT_MEASURABILITY_H_

#include "inspect/ScannerCapability.h"
#include "inspect/Scene.h"
#include "inspect/Types.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace inspect_studio {

// ---------------------------------------------------------------------------
// Stable 64-bit reason mask (§6.4). Bit positions are frozen; new reasons are
// appended so an existing integer keeps its meaning for old consumers.
// ---------------------------------------------------------------------------
enum class MeasurabilityReason : std::uint64_t {
  kNone = 0,
  kBehindSensor = 1ULL << 0,
  kBelowMinScanDistance = 1ULL << 1,
  kOutOfDof = 1ULL << 2,
  kOutOfFov = 1ULL << 3,
  kIncidenceExceeded = 1ULL << 4,
  kProjectorOutOfFov = 1ULL << 5,
  kProjectorShadowed = 1ULL << 6,
  kOccluded = 1ULL << 7,
  kIkUnreachable = 1ULL << 8,
  kAxisUnreachable = 1ULL << 9,
  kCollisionDetected = 1ULL << 10,
  kLowModulation = 1ULL << 11,
  kLowContrast = 1ULL << 12,
  kSaturated = 1ULL << 13,
  kLowQuality = 1ULL << 14,
  kResolutionInsufficient = 1ULL << 15,
  kConfigIncomplete = 1ULL << 16,
  kProofIncomplete = 1ULL << 17,
  kCalibrationUnverified = 1ULL << 18,
  kFovProfileOutOfRange = 1ULL << 19,
  kNoSurfaceHit = 1ULL << 20,
  kBackendParityFailed = 1ULL << 21,
  kInputInvalid = 1ULL << 22,
};

using ReasonMask = std::uint64_t;

constexpr ReasonMask ReasonBit(MeasurabilityReason reason) noexcept {
  return static_cast<ReasonMask>(reason);
}

constexpr ReasonMask operator|(MeasurabilityReason a,
                               MeasurabilityReason b) noexcept {
  return ReasonBit(a) | ReasonBit(b);
}

/// "ok" for an empty mask, otherwise the highest-priority failed reason.
/// Priority is the evaluation order of §6.2, not the bit value: a scheduling
/// bug that flips a bit must not change which reason the user is told first.
const char* PrimaryReasonName(ReasonMask mask) noexcept;

/// All reason names in the mask, evaluation order. Empty mask -> "ok".
std::vector<std::string> ReasonNames(ReasonMask mask);

/// Stable wire name of one bit ("out_of_fov", ...). Unknown -> "unknown".
const char* ReasonName(MeasurabilityReason reason) noexcept;

// ---------------------------------------------------------------------------
// Three-level classification (§6.3)
// ---------------------------------------------------------------------------
enum class MeasurabilityClass {
  kBestMeasurable,
  kDegradedMeasurable,
  kUnmeasurable,
};

const char* MeasurabilityClassToString(MeasurabilityClass value) noexcept;
MeasurabilityClass MeasurabilityClassFromString(const std::string& text);

// ---------------------------------------------------------------------------
// Threshold evidence (§6.4)
// ---------------------------------------------------------------------------
struct ThresholdEvidence {
  std::string name;    // "wd_mm", "incidence_rad", "occlusion_ratio", ...
  double actual = 0.0;
  double limit = 0.0;
  std::string unit;    // "mm" | "rad" | "ratio" | "count"
  std::string op;      // ">=" | "<=" | "<" | ">"
  std::string source;  // "scanner_capability" | "quality_policy" | "pose_verdict"
  bool passed = false;
  /// 1.0 = the value came from confirmed data; < 1.0 marks a simulation
  /// assumption, 0 = unknown. Never silently 1.0.
  double confidence = 1.0;

  nlohmann::json ToJson() const;
};

// ---------------------------------------------------------------------------
// Batches (SoA, §9.1). Same layout the GPU stage kernels will consume.
// ---------------------------------------------------------------------------
struct SampleBatch {
  std::vector<std::string> ids;
  Vec3Vec positionsWorldMm;
  Vec3Vec normalsWorld;
  std::vector<double> weights;

  std::size_t Size() const noexcept { return ids.size(); }

  /// Throws TARGET_INVALID on length mismatch, non-finite values, a
  /// non-normalisable normal, a negative weight or a non-positive weight sum.
  void Validate() const;
};

/// Per-pose verdicts of the stages that need kinematics/collision (8 and 9).
/// `1` = proven; `0` = proven impossible; `-1` = not evaluated. A `-1` keeps
/// every sample of that pose out of BEST_MEASURABLE (fail closed).
struct PoseBatch {
  std::vector<std::string> ids;
  std::vector<Isometry3d> scannerToBase;
  std::vector<std::int8_t> ikReachable;      // 1 / 0 / -1
  std::vector<std::int8_t> axisReachable;    // 1 / 0 / -1
  std::vector<std::int8_t> collisionFree;    // 1 / 0 / -1

  std::size_t Size() const noexcept { return ids.size(); }

  void Validate() const;
};

/// Kinematic/collision evidence for one (sample, pose) evaluation. The same
/// 0/1/-1 tri-state semantics as `PoseBatch`; grouping them in a named struct
/// keeps call sites from silently swapping two adjacent integers (audit §3.2).
struct ReachabilityFlags {
  std::int8_t ikReachable = -1;      // 1 proven, 0 impossible, -1 not evaluated
  std::int8_t axisReachable = -1;    // 1 proven, 0 impossible, -1 not evaluated
  std::int8_t collisionFree = -1;    // 1 proven, 0 impossible, -1 not evaluated

  bool IsValid() const noexcept {
    const auto known = [](std::int8_t value) {
      return value == 1 || value == 0 || value == -1;
    };
    return known(ikReachable) && known(axisReachable) && known(collisionFree);
  }
};

// ---------------------------------------------------------------------------
// Quality policy (§6.3): every threshold the chain uses, with its source.
// ---------------------------------------------------------------------------
struct MeasurabilityPolicy {
  double qualityBestThreshold = 0.80;
  double qualityMinThreshold = 0.40;
  /// Depth window around `best_working_distance_mm` that still counts as best.
  double wdBestWindowMm = 50.0;
  /// Occlusion ratio accepted before a point is called "occluded". 0 = the
  /// design default "no occlusion at all" for BEST_MEASURABLE.
  double occlusionTolerance = 0.0;
  /// Weights of the quality score (§6.3); normalised on use, must sum > 0.
  double weightDistance = 0.30;
  double weightIncidence = 0.30;
  double weightOcclusion = 0.20;
  double weightResolution = 0.20;
  /// Triangle tests allowed per (sample, pose) before occlusion is reported as
  /// not evaluated (`PROOF_INCOMPLETE`) instead of "clear". 0 disables the
  /// occlusion stage outright, which also raises PROOF_INCOMPLETE.
  std::size_t maxTriangleTests = 200000;
  bool projectShadow = true;

  /// Reads optional overrides from JSON (`measurability` node). Every value is
  /// range-checked; a rejected value is CONFIG_INVALID, never clamped.
  static MeasurabilityPolicy FromJson(const nlohmann::json& node);
  nlohmann::json ToJson() const;
};

// ---------------------------------------------------------------------------
// Verdict
// ---------------------------------------------------------------------------
struct MeasurabilityVerdict {
  std::string sampleId;
  std::string poseId;  // empty when no pose could measure the point
  MeasurabilityClass classification = MeasurabilityClass::kUnmeasurable;
  ReasonMask reasonMask = 0;
  std::string primaryReason = "ok";
  double qualityScore = 0.0;     // raw synthetic score, [0, 1]
  double effectiveScore = 0.0;   // 0 whenever a hard constraint failed
  double occlusionRatio = 0.0;   // [0, 1] over the two rays
  bool occlusionEvaluated = false;
  std::vector<ThresholdEvidence> evidence;

  bool Measurable() const noexcept {
    return classification != MeasurabilityClass::kUnmeasurable;
  }

  /// Adds `reason` to the mask without touching the classification.
  void AddReason(MeasurabilityReason reason) noexcept {
    reasonMask |= ReasonBit(reason);
  }

  nlohmann::json ToJson() const;
};

struct MeasurabilityBatchResult {
  std::vector<MeasurabilityVerdict> verdicts;  // best verdict per sample, input order
  /// Every evaluated pose verdict, grouped by sample and kept in pose input
  /// order.  This is the authoritative source for coverage_count and
  /// selected_pose_ids; `verdicts` remains the backward-compatible best view.
  std::vector<std::vector<MeasurabilityVerdict>> allPoseVerdicts;
  /// Dense quality scores, sample-major: entry ``s * poses + p`` equals
  /// ``verdict.qualityScore`` when that (sample, pose) pair is measurable with
  /// a positive score and 0 otherwise.  Mirrors the Python verdict loop
  /// without constructing tens of thousands of verdict objects per call.
  std::vector<double> qualityMatrix;
  std::string backendName = "cpu-ref-v1";
  nlohmann::json dispatch = nlohmann::json::object();
  nlohmann::json effectiveThresholds = nlohmann::json::object();
  /// Counts per class, for `coverage.json.classification_counts` (§10.4).
  nlohmann::json classificationCounts() const;
  /// Counts per primary reason, for `coverage.json.reason_counts`.
  nlohmann::json reasonCounts() const;
};

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

class RayCaster;

/// Evaluates one (sample, pose) pair through the whole chain. `scene` may be
/// null, in which case occlusion is reported as not evaluated.  ``occluder``
/// is an optional prebuilt BVH over the same scene geometry; when given, the
/// occlusion rays use it (same predicate, same endpoint rule, same triangle
/// budget) instead of the brute-force scan.
MeasurabilityVerdict EvaluateMeasurability(
    const Vec3& positionWorldMm, const Vec3& normalWorld,
    const Isometry3d& scannerToBase, const ScannerCapability& capability,
    const EffectiveFov& fov, const Scene* scene,
    const MeasurabilityPolicy& policy, const ReachabilityFlags& reachability,
    const std::string& poseId = std::string(),
    const RayCaster* occluder = nullptr);

/// Returns the cached occlusion BVH for ``scene`` (built on first use, reused
/// while the scene geometry bytes are unchanged), or null when the policy
/// disables ray casting / the scene has no triangles.  Callers that evaluate
/// many poses against one scene (the simulation timeline) pass the returned
/// pointer as ``occluder`` to :func:`EvaluateMeasurability` instead of letting
/// every sample scan the triangle soup brute force.
std::shared_ptr<const RayCaster> BuildSceneOccluder(
    const Scene& scene, const MeasurabilityPolicy& policy);

/// Per sample: evaluates every pose and keeps the best measurable one
/// (highest effective score; ties resolve to the lowest pose index so the
/// result is deterministic). A point no pose can measure keeps the union of
/// the reasons seen, so the report can say *why*.
MeasurabilityBatchResult EvaluateMeasurabilityBatch(
    const SampleBatch& samples, const PoseBatch& poses,
    const ScannerCapability& capability, const Scene& scene,
    const MeasurabilityPolicy& policy);

/// Dense quality matrix only: entry ``s * poses + p`` equals
/// ``EvaluateMeasurabilityBatch(...).qualityMatrix[s * poses + p]`` (the same
/// decision chain, thresholds and numbers), but no per-pair verdict or
/// evidence objects are constructed.  Planning hot loops score thousands of
/// candidate poses per step and only consume the score matrix.
std::vector<double> EvaluateMeasurabilityQualityMatrix(
    const SampleBatch& samples, const PoseBatch& poses,
    const ScannerCapability& capability, const Scene& scene,
    const MeasurabilityPolicy& policy);

}  // namespace inspect_studio

#endif  // INSPECT_MEASURABILITY_H_
