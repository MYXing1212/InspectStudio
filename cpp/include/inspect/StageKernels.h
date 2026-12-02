// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Layered stage kernels (GPU-first scanner design §9.2-§9.5).
//
// Why stages instead of one kernel
// -------------------------------
// A single "measure everything" kernel would mix reproducible and
// non-reproducible branches, and a GPU reduction whose order depends on block
// scheduling is not reproducible at all. The design therefore splits the work
// into ordered layers, each with its own SoA batch and its own reduction rule:
//
//   1 TransformAndNormal   pose x sample transform, normal normalisation
//   2 FovWdDof             FOV shape (rect/circle/profile), depth window, min WD
//   3 IncidenceQuality     camera/projector angles, banding, initial quality
//   4 HeatmapReduce        best quality / reason OR / worst failure per sample
//
// Stages 5-9 of §9.2 (projector visibility, BVH occlusion, imaging prediction,
// reachability broadphase, animation frames) reuse these primitives and are
// declared here with their own entry points when they exist; they are NOT
// silently approximated by stage 1-4 output.
//
// Contract that makes chunking safe
// ---------------------------------
// Samples are processed in *stable index order*. Chunking only changes how many
// samples are in flight, never the order in which a sample's own result is
// computed, and the heat-map reduction accumulates in ascending sample index
// within and across chunks. Therefore `RunStage(..., chunk=1)` and
// `RunStage(..., chunk=1'000'000)` produce bit-identical results, which is what
// the tests assert instead of trusting the claim.
//
// Failure policy (§9.4)
// ---------------------
// * A stage that cannot run on the requested backend throws BACKEND_MISMATCH;
//   it never quietly returns CPU numbers labelled "cuda".
// * A budget/timeout abort returns **no partial result**: `StageRun::ok` is
//   false and `results` is empty, because a partial verdict must not reach the
//   planner.
// * `allowCpuFallback` re-runs the *whole* batch on the CPU reference from the
//   same immutable input and records `fallback_reason`; a GPU partial result is
//   never mixed with CPU numbers.

#ifndef INSPECT_STAGE_KERNELS_H_
#define INSPECT_STAGE_KERNELS_H_

#include "inspect/Measurability.h"
#include "inspect/ScannerCapability.h"
#include "inspect/Types.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace inspect_studio {

/// Semantic kernels of §9.2. Only the layered, BVH-free stages are implemented
/// here; the remaining ones are listed so a caller cannot mistake "not
/// implemented" for "approximated".
enum class StageKind {
  kTransformAndNormal = 0,
  kFovWdDof = 1,
  kIncidenceQuality = 2,
  kHeatmapReduce = 3,
};

inline const char* StageKindToString(StageKind kind) noexcept {
  switch (kind) {
    case StageKind::kTransformAndNormal: return "transform_and_normal";
    case StageKind::kFovWdDof: return "fov_wd_dof";
    case StageKind::kIncidenceQuality: return "incidence_quality";
    case StageKind::kHeatmapReduce: return "heatmap_reduce";
  }
  return "unknown";
}

/// Backend a stage may run on. `kAuto` never falls back silently: on a CPU-only
/// build it resolves to CPU and the dispatch record says so.
enum class StageBackend {
  kCpuReference = 0,
  kCuda = 1,
  kAuto = 2,
};

inline const char* StageBackendToString(StageBackend backend) noexcept {
  switch (backend) {
    case StageBackend::kCpuReference: return "cpu-ref-v1";
    case StageBackend::kCuda: return "cuda";
    case StageBackend::kAuto: return "auto";
  }
  return "unknown";
}

StageBackend StageBackendFromString(const std::string& text);

/// One stage invocation's budget and determinism knobs (§9.3).
struct StagePlan {
  /// Target samples per chunk. Actual size is the smaller of this and what the
  /// memory budget allows; it never changes the result, only the peak usage.
  std::size_t targetChunkSamples = 65536;
  /// Pose target per chunk (visibility/transform stages that iterate poses).
  std::size_t targetChunkPoses = 8192;
  /// 0 disables the check. Exceeding it aborts the whole stage (§9.4).
  double timeBudgetMs = 0.0;
  /// 0 disables the check. Exceeding it is GPU_OUT_OF_MEMORY, never a silent
  /// smaller-than-requested result.
  std::size_t memoryBudgetBytes = 0;
  /// Estimated bytes per in-flight sample, used for the chunk calculation.
  std::size_t bytesPerSample = 512;
  /// CPU re-run from the same immutable input when the device path aborts.
  bool allowCpuFallback = false;

  nlohmann::json ToJson() const;
};

/// What actually happened, recorded per dispatch (§9.2 last paragraph).
struct StageDispatch {
  std::string kernelName;
  std::string backendName;       // "cpu-ref-v1" | "cuda"
  std::string requestedBackend;  // what the caller asked for
  std::size_t batchSize = 0;
  std::size_t chunkSamples = 0;
  std::size_t chunkCount = 0;
  std::size_t deviceIndex = 0;
  std::string determinism = "fixed-order";  // never "atomic-sum"
  double elapsedMs = 0.0;
  std::string fallbackReason;  // empty when the requested backend ran

  nlohmann::json ToJson() const;
};

/// SoA inputs of the transform stage. Every array is parallel to `ids`.
struct TransformStageInput {
  SampleBatch samples;
  PoseBatch poses;
  /// Scanner-to-base transform is taken from `poses` (one pose per call when
  /// reducing a single measurement station).
  bool normaliseNormals = true;
};

/// Per-(sample, pose) scalar verdicts of stage 1-3.
///
/// Arrays are index-aligned with the *pair* enumeration: pair `k` is
/// `(sampleIndex[k], poseIndex[k])`, enumerated in ascending sample index and
/// then ascending pose index, so the order is a pure function of the input.
struct StagePairResult {
  IntVec sampleIndex;
  IntVec poseIndex;
  std::vector<std::uint8_t> finite;      // both position and normal finite
  std::vector<std::uint8_t> insideFov;   // rectangle/circle/profile test
  DoubleVec marginMm;                    // distance inside the footprint
  DoubleVec distanceMm;                  // standoff along the optical axis
  std::vector<std::uint8_t> depthOk;     // within [min, max] working distance
  std::vector<std::uint8_t> dofOk;       // inside the depth of field
  DoubleVec incidenceDeg;                // surface normal vs optical axis
  DoubleVec quality;                     // [0, 1], 0 when a hard test failed

  std::size_t size() const noexcept { return sampleIndex.size(); }
  bool IsAligned() const noexcept;
};

/// Per-sample reduction of stage 4. Index-aligned with the input samples.
struct HeatmapStageResult {
  DoubleVec bestQuality;       // max over poses, 0 when none measurable
  DoubleVec bestScore;         // quality weighted by the covering pose count
  IntVec coverageCount;        // how many poses measured the sample
  std::vector<std::uint64_t> reasonMask;  // OR of every failed pose reason
  IntVec worstFailure;         // max solver failure code observed
  std::size_t sampleCount = 0;

  std::size_t size() const noexcept { return bestQuality.size(); }
};

/// Result of a whole stage run. `ok == false` means *no* result is available:
/// `pairs`/`heatmap` are then empty on purpose (§9.4).
struct StageRun {
  bool ok = false;
  StageKind stage = StageKind::kTransformAndNormal;
  StagePairResult pairs;
  HeatmapStageResult heatmap;
  StageDispatch dispatch;
  std::string message;
  std::string detailsJson = "{}";

  nlohmann::json ToJson() const;
};

/// Inputs shared by the geometry stages: the scanner capability (effective FOV)
/// and the policy thresholds that decide `depthOk`/`dofOk`/quality bands.
///
/// The incidence and depth-of-field limits come from the *capability*
/// (`incidence.*` / `dof_mm` in the template), not from the measurability
/// policy: they describe the sensor, while the policy describes how strict the
/// verdict is. Keeping them apart is what lets a template change move the FOV
/// band without silently redefining the acceptance rules.
struct StageGeometry {
  EffectiveFov fov;
  MeasurabilityPolicy policy;
  double minWorkingDistanceMm = 0.0;
  double maxWorkingDistanceMm = 0.0;
  /// Nominal (best) working distance from the capability. It is a scalar here
  /// on purpose: `EffectiveFov.wdMm` is the *profile* abscissa and must never be
  /// read as "the" working distance.
  double bestWorkingDistanceMm = 0.0;
  /// Incidence band: at or below `bestDeg` the point is fully usable, at or
  /// above `maxDeg` it is not measurable at all.
  double incidenceBestDeg = 0.0;
  double incidenceMaxDeg = 0.0;
  /// Half width of the depth of field around the working distance; 0 disables
  /// the DOF test (no `dof_mm` declared in the capability).
  double dofHalfMm = 0.0;
  /// Footnote of the resolution term: the footprint the capability considers
  /// nominal (`reference_footprint_mm` at `reference_working_distance_mm`).
  double referenceFootprintMm = 0.0;

  /// Validates that the FOV is usable and the depth window is ordered.
  void Validate() const;
};

/// Runs a stage on the requested backend.
///
/// Args:
///   kind: Which layer to run.
///   geometry: Effective FOV plus thresholds.
///   samples: SoA samples (stable order).
///   poses: SoA poses (stable order).
///   plan: Budgets and chunk targets.
///   backend: Requested backend; `kAuto` resolves to CPU on a CPU-only build.
///
/// Returns:
///   A `StageRun`; on failure `ok == false` and no partial numbers.
StageRun RunStage(StageKind kind, const StageGeometry& geometry,
                  const SampleBatch& samples, const PoseBatch& poses,
                  const StagePlan& plan, StageBackend backend);

/// True when StageKind-specific semantic CUDA kernels are compiled in and
/// usable. Primitive elementwise kernels do not qualify. On the current
/// bridge this is false, so explicit stage CUDA requests fail closed.
bool StageCudaAvailable() noexcept;

// ---------------------------------------------------------------------------
// Parity (§9.5 stage level)
// ---------------------------------------------------------------------------
/// Declared tolerances for stage parity. These are engineering starting values,
/// confirmed by golden tests - never a claim about hardware accuracy.
struct StageTolerance {
  double angleRad = 1e-6;
  double distanceMm = 1e-5;
  double quality = 1e-6;

  nlohmann::json ToJson() const;
};

/// Comparison outcome. Booleans, classifications and reason masks are exact;
/// only numerics use `tolerance`.
struct StageParity {
  bool matches = true;
  std::size_t comparedPairs = 0;
  std::size_t exactMismatches = 0;
  std::size_t toleranceMismatches = 0;
  /// First few mismatches as `{"index", "field", "cpu", "device"}`.
  nlohmann::json firstMismatches = nlohmann::json::array();

  nlohmann::json ToJson() const;
};

/// Compares a CUDA stage run against the CPU reference run of the same input.
///
/// Args:
///   reference: Result of `RunStage(..., kCpuReference)`.
///   candidate: Result of `RunStage(..., kCuda)`.
///   tolerance: Numeric tolerances; booleans/masks are always exact.
///
/// Returns:
///   A `StageParity`; `matches == false` forbids production GPU export.
StageParity CompareStages(const StageRun& reference, const StageRun& candidate,
                          const StageTolerance& tolerance);

}  // namespace inspect_studio

#endif  // INSPECT_STAGE_KERNELS_H_
