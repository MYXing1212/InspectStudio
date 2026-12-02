// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Layered stage kernels: CPU reference implementation plus the dispatch /
// chunking / budget / parity machinery described in the header.

#include "inspect/StageKernels.h"

#include "inspect/CudaKernelBridge.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace inspect_studio {
namespace {

using Clock = std::chrono::steady_clock;

constexpr double kPi = 3.14159265358979323846;

InspectError Invalid(const std::string& field, const std::string& message) {
  return InspectError(ErrorCode::kConfigInvalid, message, {{"field", field}});
}

double ElapsedMs(Clock::time_point start) {
  const auto delta = Clock::now() - start;
  return std::chrono::duration<double, std::milli>(delta).count();
}

/// Incidence banding: 0 deg is best, `maxDeg` fails. Linear in the angle so a
/// grazing surface degrades smoothly instead of stepping.
double IncidenceQuality(double incidenceDeg, double bestDeg, double maxDeg) {
  if (!(maxDeg > 0.0)) return 1.0;           // no band declared: no penalty
  if (incidenceDeg >= maxDeg) return 0.0;
  if (incidenceDeg <= bestDeg) return 1.0;
  const double span = maxDeg - bestDeg;
  if (!(span > 0.0)) return 1.0;
  return std::clamp(1.0 - (incidenceDeg - bestDeg) / span, 0.0, 1.0);
}

/// Finite-ness of one position/normal pair. Rejects NaN and infinity, because a
/// non-finite value must never reach a comparison (`NaN >= x` is false and
/// would silently classify as "out of FOV" instead of "invalid input").
bool FinitePair(const Vec3& position, const Vec3& normal) {
  return position.allFinite() && normal.allFinite();
}

}  // namespace

// ---------------------------------------------------------------------------
// Small value objects
// ---------------------------------------------------------------------------
StageBackend StageBackendFromString(const std::string& text) {
  if (text == "cpu" || text == "cpu-ref-v1") return StageBackend::kCpuReference;
  if (text == "cuda" || text == "gpu") return StageBackend::kCuda;
  if (text == "auto") return StageBackend::kAuto;
  throw Invalid("backend", "unknown stage backend '" + text + "'");
}

nlohmann::json StagePlan::ToJson() const {
  return {{"target_chunk_samples", targetChunkSamples},
          {"target_chunk_poses", targetChunkPoses},
          {"time_budget_ms", timeBudgetMs},
          {"memory_budget_bytes", memoryBudgetBytes},
          {"bytes_per_sample", bytesPerSample},
          {"allow_cpu_fallback", allowCpuFallback}};
}

nlohmann::json StageDispatch::ToJson() const {
  nlohmann::json json = {{"kernel", kernelName},
                         {"backend", backendName},
                         {"requested_backend", requestedBackend},
                         {"batch_size", batchSize},
                         {"chunk_samples", chunkSamples},
                         {"chunk_count", chunkCount},
                         {"device_index", deviceIndex},
                         {"determinism", determinism},
                         {"elapsed_ms", elapsedMs}};
  // Only present when a fallback actually happened; an empty string would look
  // like "fallback to nothing".
  if (!fallbackReason.empty()) json["fallback_reason"] = fallbackReason;
  return json;
}

bool StagePairResult::IsAligned() const noexcept {
  const std::size_t count = sampleIndex.size();
  return poseIndex.size() == count && finite.size() == count &&
         insideFov.size() == count && marginMm.size() == count &&
         distanceMm.size() == count && depthOk.size() == count &&
         dofOk.size() == count && incidenceDeg.size() == count &&
         quality.size() == count;
}

nlohmann::json StageRun::ToJson() const {
  nlohmann::json json = {{"ok", ok},
                         {"stage", StageKindToString(stage)},
                         {"dispatch", dispatch.ToJson()},
                         {"message", message}};
  if (!detailsJson.empty()) json["details"] = nlohmann::json::parse(detailsJson);
  if (stage == StageKind::kHeatmapReduce) {
    json["sample_count"] = heatmap.sampleCount;
    json["coverage_count"] = heatmap.coverageCount;
    json["best_quality"] = heatmap.bestQuality;
    json["reason_mask_u64"] = heatmap.reasonMask;
    json["worst_failure"] = heatmap.worstFailure;
  } else {
    json["pair_count"] = pairs.size();
    json["quality"] = pairs.quality;
    json["incidence_deg"] = pairs.incidenceDeg;
  }
  return json;
}

nlohmann::json StageTolerance::ToJson() const {
  return {{"angle_rad", angleRad}, {"distance_mm", distanceMm}, {"quality", quality}};
}

nlohmann::json StageParity::ToJson() const {
  return {{"matches", matches},
          {"compared_pairs", comparedPairs},
          {"exact_mismatches", exactMismatches},
          {"tolerance_mismatches", toleranceMismatches},
          {"first_mismatches", firstMismatches}};
}

void StageGeometry::Validate() const {
  if (!(bestWorkingDistanceMm > 0.0)) {
    throw Invalid("geometry.fov.best_working_distance_mm",
                  "the nominal working distance must be positive");
  }
  if (!(minWorkingDistanceMm > 0.0) || !(maxWorkingDistanceMm > minWorkingDistanceMm)) {
    throw Invalid("geometry.working_distance",
                  "the working-distance window must be ordered and positive");
  }
  if (bestWorkingDistanceMm < minWorkingDistanceMm ||
      bestWorkingDistanceMm > maxWorkingDistanceMm) {
    throw Invalid("geometry.fov.best_working_distance_mm",
                  "the nominal working distance must lie inside the working window");
  }
  if (incidenceMaxDeg < 0.0 || incidenceBestDeg < 0.0 ||
      (incidenceMaxDeg > 0.0 && incidenceBestDeg > incidenceMaxDeg)) {
    throw Invalid("geometry.incidence",
                  "the incidence band must be 0 <= best <= max (max = 0 disables it)");
  }
  if (dofHalfMm < 0.0 || referenceFootprintMm < 0.0) {
    throw Invalid("geometry.dof_mm", "depth of field and reference footprint cannot be negative");
  }
  // Only the scalar (angle / reference footprint) model is checked here; the
  // profile vectors are validated by ParseScannerCapability (strictly
  // increasing, no extrapolation), so re-checking them would be a second,
  // weaker rule.
  const double scalars[] = {bestWorkingDistanceMm, minWorkingDistanceMm,
                            maxWorkingDistanceMm, fov.referenceWdMm,
                            fov.halfWidthRefMm, fov.halfHeightRefMm, fov.radiusRefMm,
                            fov.tanHalfWidth, fov.tanHalfHeight, fov.tanHalfRadius};
  for (const double value : scalars) {
    if (!std::isfinite(value)) {
      throw Invalid("geometry.fov", "the effective FOV contains a non-finite value");
    }
  }
  for (const double value : fov.wdMm) {
    if (!std::isfinite(value) || !(value > 0.0)) {
      throw Invalid("geometry.fov.profile",
                    "the FOV profile contains a non-positive working distance");
    }
  }
}

// ---------------------------------------------------------------------------
// CPU reference stages
// ---------------------------------------------------------------------------
namespace {

/// Stage 1-3 for one (sample, pose) pair, evaluated in the scanner frame.
void EvaluatePair(const StageGeometry& geometry, const Vec3& positionWorld,
                  const Vec3& normalWorld, const Isometry3d& scannerToBase,
                  std::uint8_t* finite, std::uint8_t* insideFov, double* marginMm,
                  double* distanceMm, std::uint8_t* depthOk, std::uint8_t* dofOk,
                  double* incidenceDeg, double* quality) {
  *finite = FinitePair(positionWorld, normalWorld) ? 1U : 0U;
  *insideFov = 0U;
  *marginMm = -std::numeric_limits<double>::infinity();
  *distanceMm = 0.0;
  *depthOk = 0U;
  *dofOk = 0U;
  *incidenceDeg = 180.0;
  *quality = 0.0;
  if (*finite == 0U) return;

  const Isometry3d baseToScanner = scannerToBase.inverse();
  const Vec3 positionScanner = baseToScanner * positionWorld;
  const Vec3 normalScanner = baseToScanner.linear() * normalWorld;
  const double normalNorm = normalScanner.norm();
  if (!(normalNorm > 0.0) || !std::isfinite(normalNorm)) return;

  const FovEvaluation evaluation =
      EvaluateFov(geometry.fov, positionScanner.x(), positionScanner.y(),
                  positionScanner.z());
  *insideFov = evaluation.inside ? 1U : 0U;
  *marginMm = evaluation.marginMm;
  *distanceMm = evaluation.depthMm;

  const double minWd = geometry.minWorkingDistanceMm;
  const double maxWd = geometry.maxWorkingDistanceMm;
  *depthOk = (evaluation.depthMm >= minWd && evaluation.depthMm <= maxWd) ? 1U : 0U;

  const double dofHalf = geometry.dofHalfMm;
  *dofOk = (!(dofHalf > 0.0) ||
            std::abs(evaluation.depthMm - geometry.bestWorkingDistanceMm) <= dofHalf)
               ? 1U
               : 0U;

  // Incidence is measured against the optical axis (+z in the scanner frame).
  // A surface facing the scanner head-on has a normal pointing back at it, i.e.
  // roughly -z, so the cosine is taken against -z.
  const Vec3 normalUnit = normalScanner / normalNorm;
  const double cosine = std::clamp(-normalUnit.z(), -1.0, 1.0);
  *incidenceDeg = std::acos(cosine) * 180.0 / kPi;

  if (*insideFov == 0U || *depthOk == 0U || *dofOk == 0U) return;
  if (geometry.incidenceMaxDeg > 0.0 && *incidenceDeg >= geometry.incidenceMaxDeg) return;

  const double incidenceTerm = IncidenceQuality(
      *incidenceDeg, geometry.incidenceBestDeg, geometry.incidenceMaxDeg);

  // Distance term: 1 inside the best window, falling linearly to 0 at the far
  // edge of the configured working-distance range relative to the best window.
  const double offset = std::abs(evaluation.depthMm - geometry.bestWorkingDistanceMm);
  double distanceTerm = 1.0;
  if (offset > geometry.policy.wdBestWindowMm) {
    const double outer = std::max(
        geometry.policy.wdBestWindowMm + 1e-9,
        std::max(geometry.bestWorkingDistanceMm - minWd,
                 maxWd - geometry.bestWorkingDistanceMm));
    distanceTerm = std::clamp(
        1.0 - (offset - geometry.policy.wdBestWindowMm) /
                  std::max(outer - geometry.policy.wdBestWindowMm, 1e-9),
        0.0, 1.0);
  }

  // Resolution term: a smaller footprint per pixel is better. The capability's
  // reference footprint at the reference working distance is the yardstick, so
  // the term is 1 when the sample is seen at (or finer than) nominal resolution
  // and decays with the area ratio squared inverse.
  double resolutionTerm = 1.0;
  FootprintMm footprint;
  if (geometry.referenceFootprintMm > 0.0 &&
      geometry.fov.Footprint(evaluation.depthMm, &footprint)) {
    const double actual = std::max(footprint.MaxDimension(), 1e-9);
    const double ratio = std::clamp(geometry.referenceFootprintMm / actual, 0.0, 1.0);
    resolutionTerm = ratio * ratio;
  }

  const double weightSum = geometry.policy.weightDistance + geometry.policy.weightIncidence +
                           geometry.policy.weightResolution;
  if (!(weightSum > 0.0)) return;
  *quality = std::clamp(
      (geometry.policy.weightIncidence * incidenceTerm +
       geometry.policy.weightDistance * distanceTerm +
       geometry.policy.weightResolution * resolutionTerm) / weightSum,
      0.0, 1.0);
}

}  // namespace

namespace {

/// Runs stages 1-3 over every (sample, pose) pair in stable order.
StagePairResult RunGeometryPairs(const StageGeometry& geometry,
                                 const SampleBatch& samples,
                                 const PoseBatch& poses) {
  StagePairResult result;
  const std::size_t sampleCount = samples.Size();
  const std::size_t poseCount = poses.Size();
  result.sampleIndex.reserve(sampleCount * poseCount);
  result.poseIndex.reserve(sampleCount * poseCount);
  result.finite.reserve(sampleCount * poseCount);
  result.insideFov.reserve(sampleCount * poseCount);
  result.marginMm.reserve(sampleCount * poseCount);
  result.distanceMm.reserve(sampleCount * poseCount);
  result.depthOk.reserve(sampleCount * poseCount);
  result.dofOk.reserve(sampleCount * poseCount);
  result.incidenceDeg.reserve(sampleCount * poseCount);
  result.quality.reserve(sampleCount * poseCount);

  for (std::size_t sample = 0; sample < sampleCount; ++sample) {
    for (std::size_t pose = 0; pose < poseCount; ++pose) {
      std::uint8_t finite = 0U;
      std::uint8_t insideFov = 0U;
      double marginMm = 0.0;
      double distanceMm = 0.0;
      std::uint8_t depthOk = 0U;
      std::uint8_t dofOk = 0U;
      double incidenceDeg = 0.0;
      double quality = 0.0;
      EvaluatePair(geometry, samples.positionsWorldMm[sample],
                   samples.normalsWorld[sample],
                   poses.scannerToBase[pose], &finite, &insideFov, &marginMm,
                   &distanceMm, &depthOk, &dofOk, &incidenceDeg, &quality);
      result.sampleIndex.push_back(static_cast<int>(sample));
      result.poseIndex.push_back(static_cast<int>(pose));
      result.finite.push_back(finite);
      result.insideFov.push_back(insideFov);
      result.marginMm.push_back(marginMm);
      result.distanceMm.push_back(distanceMm);
      result.depthOk.push_back(depthOk);
      result.dofOk.push_back(dofOk);
      result.incidenceDeg.push_back(incidenceDeg);
      result.quality.push_back(quality);
    }
  }
  return result;
}

/// Folds the pair results into the per-sample heat-map in ascending sample
/// index. The accumulation order is the enumeration order, so chunked and
/// monolithic runs produce identical bits (no atomic adds, no tree whose shape
/// depends on warp scheduling).
void AccumulateHeatmap(const StagePairResult& pairs, std::size_t sampleCount,
                       HeatmapStageResult* heatmap) {
  heatmap->sampleCount = sampleCount;
  heatmap->bestQuality.assign(sampleCount, 0.0);
  heatmap->bestScore.assign(sampleCount, 0.0);
  heatmap->coverageCount.assign(sampleCount, 0);
  heatmap->reasonMask.assign(sampleCount, 0ULL);
  heatmap->worstFailure.assign(sampleCount, 0);

  for (std::size_t index = 0; index < pairs.size(); ++index) {
    const int sample = pairs.sampleIndex[index];
    if (sample < 0 || static_cast<std::size_t>(sample) >= sampleCount) continue;
    const auto slot = static_cast<std::size_t>(sample);
    std::uint64_t reason = 0ULL;
    if (pairs.finite[index] == 0U) {
      reason |= static_cast<std::uint64_t>(MeasurabilityReason::kInputInvalid);
    }
    if (pairs.finite[index] != 0U && pairs.insideFov[index] == 0U) {
      reason |= static_cast<std::uint64_t>(MeasurabilityReason::kOutOfFov);
    }
    if (pairs.finite[index] != 0U && pairs.depthOk[index] == 0U) {
      // Outside the configured working-distance window is a depth-of-field
      // failure in the reason vocabulary; there is no separate bit for it.
      reason |= static_cast<std::uint64_t>(MeasurabilityReason::kOutOfDof);
    }
    if (pairs.finite[index] != 0U && pairs.dofOk[index] == 0U) {
      reason |= static_cast<std::uint64_t>(MeasurabilityReason::kOutOfDof);
    }
    const double quality = pairs.quality[index];
    if (quality > 0.0) {
      heatmap->coverageCount[slot] += 1;
      if (quality > heatmap->bestQuality[slot]) heatmap->bestQuality[slot] = quality;
      heatmap->bestScore[slot] += quality;
    } else if (reason == 0ULL) {
      // Every hard test passed but the score collapsed (for example an
      // incidence angle exactly on the band edge). An unmeasurable sample must
      // always carry a reason: "no reason" would read as "fine but empty".
      reason |= static_cast<std::uint64_t>(MeasurabilityReason::kLowQuality);
    }
    heatmap->reasonMask[slot] |= reason;
  }
  for (std::size_t sample = 0; sample < sampleCount; ++sample) {
    if (heatmap->coverageCount[sample] > 0) {
      heatmap->bestScore[sample] /= static_cast<double>(heatmap->coverageCount[sample]);
    }
  }
}

}  // namespace

bool StageCudaAvailable() noexcept {
#if defined(INSPECT_USE_CUDA) && INSPECT_USE_CUDA
  // Primitive elementwise kernels do not satisfy the StageKind contract.
  // Only a semantic bridge may make RunStage eligible for CUDA dispatch.
  return CudaSemanticKernelsCompiledIn();
#else
  return false;
#endif
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------
namespace {

StageBackend Resolve(StageBackend requested) {
  if (requested == StageBackend::kAuto) {
    return StageCudaAvailable() ? StageBackend::kCuda : StageBackend::kCpuReference;
  }
  return requested;
}

/// Chunk size that fits the memory budget, or 0 when even one sample does not.
std::size_t ChunkFor(const StagePlan& plan, std::size_t sampleCount) {
  std::size_t chunk = plan.targetChunkSamples > 0 ? plan.targetChunkSamples : sampleCount;
  if (chunk == 0) chunk = sampleCount;
  if (plan.memoryBudgetBytes > 0) {
    const std::size_t bytesPer = plan.bytesPerSample > 0 ? plan.bytesPerSample : 1;
    const std::size_t budgeted = plan.memoryBudgetBytes / bytesPer;
    chunk = std::min(chunk, std::max<std::size_t>(budgeted, 0));
  }
  return std::min(chunk, std::max<std::size_t>(sampleCount, 0));
}

StageRun Failure(StageKind kind, ErrorCode code, const std::string& message,
                 const StageDispatch& dispatch) {
  StageRun run;
  run.ok = false;
  run.stage = kind;
  run.dispatch = dispatch;
  run.message = message;
  run.detailsJson = nlohmann::json{{"code", ErrorCodeToString(code)}}.dump();
  return run;
}

}  // namespace

StageRun RunStage(StageKind kind, const StageGeometry& geometry,
                  const SampleBatch& samples, const PoseBatch& poses,
                  const StagePlan& plan, StageBackend backend) {
  const Clock::time_point started = Clock::now();
  StageDispatch dispatch;
  dispatch.kernelName = StageKindToString(kind);
  dispatch.requestedBackend = StageBackendToString(backend);
  dispatch.batchSize = samples.Size();
  dispatch.determinism = "fixed-order";

  geometry.Validate();
  samples.Validate();
  poses.Validate();
  if (samples.Size() == 0) {
    throw Invalid("samples", "a stage run needs at least one sample");
  }
  if (poses.Size() == 0) {
    throw Invalid("poses", "a stage run needs at least one pose");
  }

  const StageBackend resolved = Resolve(backend);
  if (backend == StageBackend::kAuto && resolved == StageBackend::kCpuReference) {
    // `auto` is allowed to choose the CPU, but the choice must remain visible
    // to reports and callers. This is not a semantic CUDA fallback after a
    // partial run: no CUDA stage was started and the immutable batch is run
    // once, completely, by the CPU reference.
    dispatch.fallbackReason = "CUDA_SEMANTIC_UNAVAILABLE";
  }
  if (resolved == StageBackend::kCuda && !StageCudaAvailable()) {
    // §9.4: primitive CUDA availability is not semantic stage availability.
    // An explicit request must fail before any CPU numbers are produced.
#if defined(INSPECT_USE_CUDA) && INSPECT_USE_CUDA
    const bool primitiveCudaAvailable = CudaKernelsCompiledIn();
#else
    const bool primitiveCudaAvailable = false;
#endif
    throw InspectError(
        ErrorCode::kBackendMismatch,
        "semantic CUDA stage kernels are not available in this build",
        {{"requested_backend", "cuda"},
         {"effective_backend", "none"},
         {"kernel", dispatch.kernelName},
         {"reason", "StageKind-specific semantic CUDA implementation is not available"},
         {"primitive_cuda_available", primitiveCudaAvailable}});
  }

  const std::size_t chunk = ChunkFor(plan, samples.Size());
  if (chunk == 0) {
    dispatch.backendName = StageBackendToString(resolved);
    const StageRun failed = Failure(
        kind, ErrorCode::kGpuOutOfMemory,
        "the memory budget cannot hold a single sample", dispatch);
    if (!plan.allowCpuFallback) return failed;
    StagePlan relaxed = plan;
    relaxed.memoryBudgetBytes = 0;
    StageRun fallback = RunStage(kind, geometry, samples, poses, relaxed,
                                 StageBackend::kCpuReference);
    fallback.dispatch.requestedBackend = dispatch.requestedBackend;
    fallback.dispatch.fallbackReason = "GPU_OUT_OF_MEMORY";
    return fallback;
  }

  dispatch.backendName = StageBackendToString(resolved);
  dispatch.chunkSamples = chunk;
  dispatch.chunkCount = (samples.Size() + chunk - 1) / chunk;

  StageRun run;
  run.ok = true;
  run.stage = kind;

  if (kind == StageKind::kHeatmapReduce) {
    // The reduction needs every pair; chunking still walks samples in order so
    // the accumulation sequence is identical to the monolithic run.
    StagePairResult pairs;
    for (std::size_t offset = 0; offset < samples.Size(); offset += chunk) {
      if (plan.timeBudgetMs > 0.0 && ElapsedMs(started) > plan.timeBudgetMs) {
        run.ok = false;
        run.dispatch = dispatch;
        run.dispatch.elapsedMs = ElapsedMs(started);
        run.message = "stage time budget exhausted; no partial heat-map is returned";
        run.detailsJson = nlohmann::json{
            {"code", "GPU_TIMEOUT"}, {"budget_ms", plan.timeBudgetMs}}.dump();
        if (!plan.allowCpuFallback) return run;
        StagePlan relaxed = plan;
        relaxed.timeBudgetMs = 0.0;
        StageRun fallback = RunStage(kind, geometry, samples, poses, relaxed,
                                     StageBackend::kCpuReference);
        fallback.dispatch.requestedBackend = dispatch.requestedBackend;
        fallback.dispatch.fallbackReason = "GPU_TIMEOUT";
        return fallback;
      }
      const std::size_t end = std::min(samples.Size(), offset + chunk);
      SampleBatch slice;
      slice.ids.assign(samples.ids.begin() + static_cast<std::ptrdiff_t>(offset),
                       samples.ids.begin() + static_cast<std::ptrdiff_t>(end));
      slice.positionsWorldMm.assign(
          samples.positionsWorldMm.begin() + static_cast<std::ptrdiff_t>(offset),
          samples.positionsWorldMm.begin() + static_cast<std::ptrdiff_t>(end));
      slice.normalsWorld.assign(
          samples.normalsWorld.begin() + static_cast<std::ptrdiff_t>(offset),
          samples.normalsWorld.begin() + static_cast<std::ptrdiff_t>(end));
      if (!samples.weights.empty()) {
        slice.weights.assign(
            samples.weights.begin() + static_cast<std::ptrdiff_t>(offset),
            samples.weights.begin() + static_cast<std::ptrdiff_t>(end));
      }
      StagePairResult partial = RunGeometryPairs(geometry, slice, poses);
      for (auto& index : partial.sampleIndex) index += static_cast<int>(offset);
      pairs.sampleIndex.insert(pairs.sampleIndex.end(), partial.sampleIndex.begin(),
                               partial.sampleIndex.end());
      pairs.poseIndex.insert(pairs.poseIndex.end(), partial.poseIndex.begin(),
                             partial.poseIndex.end());
      pairs.finite.insert(pairs.finite.end(), partial.finite.begin(), partial.finite.end());
      pairs.insideFov.insert(pairs.insideFov.end(), partial.insideFov.begin(),
                             partial.insideFov.end());
      pairs.marginMm.insert(pairs.marginMm.end(), partial.marginMm.begin(),
                            partial.marginMm.end());
      pairs.distanceMm.insert(pairs.distanceMm.end(), partial.distanceMm.begin(),
                              partial.distanceMm.end());
      pairs.depthOk.insert(pairs.depthOk.end(), partial.depthOk.begin(),
                           partial.depthOk.end());
      pairs.dofOk.insert(pairs.dofOk.end(), partial.dofOk.begin(), partial.dofOk.end());
      pairs.incidenceDeg.insert(pairs.incidenceDeg.end(), partial.incidenceDeg.begin(),
                                partial.incidenceDeg.end());
      pairs.quality.insert(pairs.quality.end(), partial.quality.begin(),
                           partial.quality.end());
    }
    run.pairs = pairs;
    AccumulateHeatmap(pairs, samples.Size(), &run.heatmap);
  } else {
    run.pairs = RunGeometryPairs(geometry, samples, poses);
    AccumulateHeatmap(run.pairs, samples.Size(), &run.heatmap);
  }

  if (plan.timeBudgetMs > 0.0 && ElapsedMs(started) > plan.timeBudgetMs) {
    run.ok = false;
    run.dispatch = dispatch;
    run.dispatch.elapsedMs = ElapsedMs(started);
    run.pairs = StagePairResult{};
    run.heatmap = HeatmapStageResult{};
    run.message = "stage time budget exhausted; no partial result is returned";
    run.detailsJson =
        nlohmann::json{{"code", "GPU_TIMEOUT"}, {"budget_ms", plan.timeBudgetMs}}.dump();
    if (!plan.allowCpuFallback) return run;
    StagePlan relaxed = plan;
    relaxed.timeBudgetMs = 0.0;
    StageRun fallback =
        RunStage(kind, geometry, samples, poses, relaxed, StageBackend::kCpuReference);
    fallback.dispatch.requestedBackend = dispatch.requestedBackend;
    fallback.dispatch.fallbackReason = "GPU_TIMEOUT";
    return fallback;
  }

  dispatch.elapsedMs = ElapsedMs(started);
  run.dispatch = dispatch;
  run.message = "ok";
  return run;
}

// ---------------------------------------------------------------------------
// Parity
// ---------------------------------------------------------------------------
StageParity CompareStages(const StageRun& reference, const StageRun& candidate,
                          const StageTolerance& tolerance) {
  StageParity parity;
  if (!reference.ok || !candidate.ok) {
    parity.matches = false;
    parity.firstMismatches.push_back(
        {{"field", "ok"}, {"cpu", reference.ok}, {"device", candidate.ok}});
    return parity;
  }
  if (reference.stage != candidate.stage) {
    parity.matches = false;
    parity.firstMismatches.push_back({{"field", "stage"},
                                      {"cpu", StageKindToString(reference.stage)},
                                      {"device", StageKindToString(candidate.stage)}});
    return parity;
  }

  const auto note = [&parity](const nlohmann::json& mismatch) {
    parity.matches = false;
    if (parity.firstMismatches.size() < 8) parity.firstMismatches.push_back(mismatch);
  };

  if (reference.stage == StageKind::kHeatmapReduce) {
    const HeatmapStageResult& cpu = reference.heatmap;
    const HeatmapStageResult& device = candidate.heatmap;
    if (cpu.size() != device.size()) {
      note({{"field", "heatmap.size"}, {"cpu", cpu.size()}, {"device", device.size()}});
      return parity;
    }
    for (std::size_t index = 0; index < cpu.size(); ++index) {
      parity.comparedPairs += 1;
      if (cpu.reasonMask[index] != device.reasonMask[index]) {
        parity.exactMismatches += 1;
        note({{"index", index},
              {"field", "reason_mask"},
              {"cpu", cpu.reasonMask[index]},
              {"device", device.reasonMask[index]}});
      }
      if (cpu.coverageCount[index] != device.coverageCount[index]) {
        parity.exactMismatches += 1;
        note({{"index", index},
              {"field", "coverage_count"},
              {"cpu", cpu.coverageCount[index]},
              {"device", device.coverageCount[index]}});
      }
      if (cpu.worstFailure[index] != device.worstFailure[index]) {
        parity.exactMismatches += 1;
        note({{"index", index},
              {"field", "worst_failure"},
              {"cpu", cpu.worstFailure[index]},
              {"device", device.worstFailure[index]}});
      }
      const double diff = std::abs(cpu.bestQuality[index] - device.bestQuality[index]);
      if (!(diff <= tolerance.quality)) {
        parity.toleranceMismatches += 1;
        note({{"index", index},
              {"field", "best_quality"},
              {"cpu", cpu.bestQuality[index]},
              {"device", device.bestQuality[index]},
              {"abs_diff", diff}});
      }
    }
    return parity;
  }

  const StagePairResult& cpu = reference.pairs;
  const StagePairResult& device = candidate.pairs;
  if (!cpu.IsAligned() || !device.IsAligned()) {
    note({{"field", "alignment"}, {"cpu", cpu.IsAligned()}, {"device", device.IsAligned()}});
    return parity;
  }
  if (cpu.size() != device.size()) {
    note({{"field", "pairs.size"}, {"cpu", cpu.size()}, {"device", device.size()}});
    return parity;
  }
  for (std::size_t index = 0; index < cpu.size(); ++index) {
    parity.comparedPairs += 1;
    const bool exactSame =
        cpu.sampleIndex[index] == device.sampleIndex[index] &&
        cpu.poseIndex[index] == device.poseIndex[index] &&
        cpu.finite[index] == device.finite[index] &&
        cpu.insideFov[index] == device.insideFov[index] &&
        cpu.depthOk[index] == device.depthOk[index] &&
        cpu.dofOk[index] == device.dofOk[index];
    if (!exactSame) {
      parity.exactMismatches += 1;
      note({{"index", index},
            {"field", "flags"},
            {"cpu_inside_fov", cpu.insideFov[index]},
            {"device_inside_fov", device.insideFov[index]},
            {"cpu_depth_ok", cpu.depthOk[index]},
            {"device_depth_ok", device.depthOk[index]}});
    }
    const double angleDiff = std::abs(cpu.incidenceDeg[index] - device.incidenceDeg[index]) *
                             kPi / 180.0;
    if (!(angleDiff <= tolerance.angleRad)) {
      parity.toleranceMismatches += 1;
      note({{"index", index},
            {"field", "incidence_deg"},
            {"cpu", cpu.incidenceDeg[index]},
            {"device", device.incidenceDeg[index]}});
    }
    const double distanceDiff = std::abs(cpu.distanceMm[index] - device.distanceMm[index]);
    if (!(distanceDiff <= tolerance.distanceMm)) {
      parity.toleranceMismatches += 1;
      note({{"index", index},
            {"field", "distance_mm"},
            {"cpu", cpu.distanceMm[index]},
            {"device", device.distanceMm[index]}});
    }
    const double qualityDiff = std::abs(cpu.quality[index] - device.quality[index]);
    if (!(qualityDiff <= tolerance.quality)) {
      parity.toleranceMismatches += 1;
      note({{"index", index},
            {"field", "quality"},
            {"cpu", cpu.quality[index]},
            {"device", device.quality[index]}});
    }
  }
  return parity;
}

}  // namespace inspect_studio
