// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Python surface of the layered stage kernels (design §9.2-§9.5).

#include "inspect/StageKernels.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string>

namespace py = pybind11;
using namespace inspect_studio;

namespace {

std::string Dump(const nlohmann::json& json) { return json.dump(); }

/// Named numeric limits of a `StageGeometry`. The pybind11 lambdas below are
/// the only positional adapters; keeping the C++ helpers on parameter structs
/// stops seven same-typed doubles from being passed in the wrong order
/// (audit §3.2).
struct StageGeometryLimits {
  double minWorkingDistanceMm = 0.0;
  double maxWorkingDistanceMm = 0.0;
  double bestWorkingDistanceMm = 0.0;
  double incidenceBestDeg = 0.0;
  double incidenceMaxDeg = 0.0;
  double dofHalfMm = 0.0;
  double referenceFootprintMm = 0.0;
};

/// Builds the Python-facing geometry from the same inputs the C++ caller uses.
StageGeometry MakeGeometry(const EffectiveFov& fov,
                           const MeasurabilityPolicy& policy,
                           const StageGeometryLimits& limits) {
  StageGeometry geometry;
  geometry.fov = fov;
  geometry.policy = policy;
  geometry.minWorkingDistanceMm = limits.minWorkingDistanceMm;
  geometry.maxWorkingDistanceMm = limits.maxWorkingDistanceMm;
  geometry.bestWorkingDistanceMm = limits.bestWorkingDistanceMm;
  geometry.incidenceBestDeg = limits.incidenceBestDeg;
  geometry.incidenceMaxDeg = limits.incidenceMaxDeg;
  geometry.dofHalfMm = limits.dofHalfMm;
  geometry.referenceFootprintMm = limits.referenceFootprintMm;
  return geometry;
}

/// Named budget inputs of a `StagePlan`; see StageGeometryLimits.
struct StagePlanLimits {
  std::size_t targetChunkSamples = 65536;
  std::size_t targetChunkPoses = 8192;
  double timeBudgetMs = 0.0;
  std::size_t memoryBudgetBytes = 0;
  std::size_t bytesPerSample = 512;
  bool allowCpuFallback = false;
};

StagePlan MakePlan(const StagePlanLimits& limits) {
  StagePlan plan;
  plan.targetChunkSamples = limits.targetChunkSamples;
  plan.targetChunkPoses = limits.targetChunkPoses;
  plan.timeBudgetMs = limits.timeBudgetMs;
  plan.memoryBudgetBytes = limits.memoryBudgetBytes;
  plan.bytesPerSample = limits.bytesPerSample;
  plan.allowCpuFallback = limits.allowCpuFallback;
  return plan;
}

}  // namespace

void BindStageKernels(py::module_& m) {
  py::enum_<StageKind>(m, "StageKind", "Layered stage kernel of design §9.2.")
      .value("TRANSFORM_AND_NORMAL", StageKind::kTransformAndNormal)
      .value("FOV_WD_DOF", StageKind::kFovWdDof)
      .value("INCIDENCE_QUALITY", StageKind::kIncidenceQuality)
      .value("HEATMAP_REDUCE", StageKind::kHeatmapReduce);

  m.def("stage_kind_name", [](StageKind kind) { return std::string(StageKindToString(kind)); },
        py::arg("kind"));

  py::enum_<StageBackend>(m, "StageBackend", "Backend a stage may run on.")
      .value("CPU_REFERENCE", StageBackend::kCpuReference)
      .value("CUDA", StageBackend::kCuda)
      .value("AUTO", StageBackend::kAuto);

  m.def("stage_backend_from_string", &StageBackendFromString, py::arg("text"),
        "Parses 'cpu' / 'cuda' / 'auto'; unknown text is CONFIG_INVALID.");
  m.def("stage_cuda_available", &StageCudaAvailable,
        "True only when StageKind-specific semantic CUDA kernels are compiled in and usable; primitive CUDA kernels do not qualify.");

  // The pybind11 lambdas below are the only positional adapters for the
  // frozen Python constructor signatures (`py::arg` names are the keyword
  // contract); the C++ helpers they call take named parameter structs.
  py::class_<StagePlan>(m, "StagePlan")
      .def(py::init([](std::size_t targetChunkSamples,  // NOLINT(bugprone-easily-swappable-parameters)
                       std::size_t targetChunkPoses, double timeBudgetMs,
                       std::size_t memoryBudgetBytes,
                       std::size_t bytesPerSample, bool allowCpuFallback) {
             StagePlanLimits limits;
             limits.targetChunkSamples = targetChunkSamples;
             limits.targetChunkPoses = targetChunkPoses;
             limits.timeBudgetMs = timeBudgetMs;
             limits.memoryBudgetBytes = memoryBudgetBytes;
             limits.bytesPerSample = bytesPerSample;
             limits.allowCpuFallback = allowCpuFallback;
             return MakePlan(limits);
           }),
           py::arg("target_chunk_samples") = 65536,
           py::arg("target_chunk_poses") = 8192, py::arg("time_budget_ms") = 0.0,
           py::arg("memory_budget_bytes") = 0, py::arg("bytes_per_sample") = 512,
           py::arg("allow_cpu_fallback") = false)
      .def_readwrite("target_chunk_samples", &StagePlan::targetChunkSamples)
      .def_readwrite("target_chunk_poses", &StagePlan::targetChunkPoses)
      .def_readwrite("time_budget_ms", &StagePlan::timeBudgetMs)
      .def_readwrite("memory_budget_bytes", &StagePlan::memoryBudgetBytes)
      .def_readwrite("bytes_per_sample", &StagePlan::bytesPerSample)
      .def_readwrite("allow_cpu_fallback", &StagePlan::allowCpuFallback)
      .def("to_json", [](const StagePlan& plan) { return Dump(plan.ToJson()); });

  py::class_<StageDispatch>(m, "StageDispatch")
      .def_readonly("kernel_name", &StageDispatch::kernelName)
      .def_readonly("backend_name", &StageDispatch::backendName)
      .def_readonly("requested_backend", &StageDispatch::requestedBackend)
      .def_readonly("batch_size", &StageDispatch::batchSize)
      .def_readonly("chunk_samples", &StageDispatch::chunkSamples)
      .def_readonly("chunk_count", &StageDispatch::chunkCount)
      .def_readonly("device_index", &StageDispatch::deviceIndex)
      .def_readonly("determinism", &StageDispatch::determinism)
      .def_readonly("elapsed_ms", &StageDispatch::elapsedMs)
      .def_readonly("fallback_reason", &StageDispatch::fallbackReason)
      .def("to_json", [](const StageDispatch& dispatch) { return Dump(dispatch.ToJson()); });

  py::class_<StageGeometry>(m, "StageGeometry")
      .def(py::init([](const EffectiveFov& fov,
                       const MeasurabilityPolicy& policy,
                       double minWorkingDistanceMm, double maxWorkingDistanceMm,  // NOLINT(bugprone-easily-swappable-parameters)
                       double bestWorkingDistanceMm, double incidenceBestDeg,
                       double incidenceMaxDeg, double dofHalfMm,
                       double referenceFootprintMm) {
             StageGeometryLimits limits;
             limits.minWorkingDistanceMm = minWorkingDistanceMm;
             limits.maxWorkingDistanceMm = maxWorkingDistanceMm;
             limits.bestWorkingDistanceMm = bestWorkingDistanceMm;
             limits.incidenceBestDeg = incidenceBestDeg;
             limits.incidenceMaxDeg = incidenceMaxDeg;
             limits.dofHalfMm = dofHalfMm;
             limits.referenceFootprintMm = referenceFootprintMm;
             return MakeGeometry(fov, policy, limits);
           }),
           py::arg("fov"), py::arg("policy"),
           py::arg("min_working_distance_mm"),
           py::arg("max_working_distance_mm"),
           py::arg("best_working_distance_mm"),
           py::arg("incidence_best_deg") = 0.0, py::arg("incidence_max_deg") = 0.0,
           py::arg("dof_half_mm") = 0.0, py::arg("reference_footprint_mm") = 0.0)
      .def_readwrite("fov", &StageGeometry::fov)
      .def_readwrite("policy", &StageGeometry::policy)
      .def_readwrite("min_working_distance_mm", &StageGeometry::minWorkingDistanceMm)
      .def_readwrite("max_working_distance_mm", &StageGeometry::maxWorkingDistanceMm)
      .def_readwrite("best_working_distance_mm", &StageGeometry::bestWorkingDistanceMm)
      .def_readwrite("incidence_best_deg", &StageGeometry::incidenceBestDeg)
      .def_readwrite("incidence_max_deg", &StageGeometry::incidenceMaxDeg)
      .def_readwrite("dof_half_mm", &StageGeometry::dofHalfMm)
      .def_readwrite("reference_footprint_mm", &StageGeometry::referenceFootprintMm)
      .def("validate", &StageGeometry::Validate,
           "CONFIG_INVALID when the depth window or the incidence band is unusable.");

  py::class_<StagePairResult>(m, "StagePairResult")
      .def_readonly("sample_index", &StagePairResult::sampleIndex)
      .def_readonly("pose_index", &StagePairResult::poseIndex)
      .def_readonly("finite", &StagePairResult::finite)
      .def_readonly("inside_fov", &StagePairResult::insideFov)
      .def_readonly("margin_mm", &StagePairResult::marginMm)
      .def_readonly("distance_mm", &StagePairResult::distanceMm)
      .def_readonly("depth_ok", &StagePairResult::depthOk)
      .def_readonly("dof_ok", &StagePairResult::dofOk)
      .def_readonly("incidence_deg", &StagePairResult::incidenceDeg)
      .def_readonly("quality", &StagePairResult::quality)
      .def("__len__", &StagePairResult::size);

  py::class_<HeatmapStageResult>(m, "HeatmapStageResult")
      .def_readonly("best_quality", &HeatmapStageResult::bestQuality)
      .def_readonly("best_score", &HeatmapStageResult::bestScore)
      .def_readonly("coverage_count", &HeatmapStageResult::coverageCount)
      .def_readonly("reason_mask", &HeatmapStageResult::reasonMask)
      .def_readonly("worst_failure", &HeatmapStageResult::worstFailure)
      .def_readonly("sample_count", &HeatmapStageResult::sampleCount)
      .def("__len__", &HeatmapStageResult::size);

  py::class_<StageRun>(m, "StageRun")
      .def_readonly("ok", &StageRun::ok)
      .def_readonly("stage", &StageRun::stage)
      .def_readonly("pairs", &StageRun::pairs)
      .def_readonly("heatmap", &StageRun::heatmap)
      .def_readonly("dispatch", &StageRun::dispatch)
      .def_readonly("message", &StageRun::message)
      .def_readonly("details_json", &StageRun::detailsJson)
      .def("to_json", [](const StageRun& run) { return Dump(run.ToJson()); });

  m.def(
      "run_stage",
      [](StageKind kind, const StageGeometry& geometry, const SampleBatch& samples,
         const PoseBatch& poses, const StagePlan& plan, StageBackend backend) {
        return RunStage(kind, geometry, samples, poses, plan, backend);
      },
      py::arg("kind"), py::arg("geometry"), py::arg("samples"), py::arg("poses"),
      py::arg("plan"), py::arg("backend") = StageBackend::kCpuReference,
      "Runs one layered stage. On failure `ok` is false and no partial numbers "
      "are returned (design §9.4).");

  py::class_<StageTolerance>(m, "StageTolerance")
      .def(py::init<>())
      .def_readwrite("angle_rad", &StageTolerance::angleRad)
      .def_readwrite("distance_mm", &StageTolerance::distanceMm)
      .def_readwrite("quality", &StageTolerance::quality)
      .def("to_json", [](const StageTolerance& tol) { return Dump(tol.ToJson()); });

  py::class_<StageParity>(m, "StageParity")
      .def_readonly("matches", &StageParity::matches)
      .def_readonly("compared_pairs", &StageParity::comparedPairs)
      .def_readonly("exact_mismatches", &StageParity::exactMismatches)
      .def_readonly("tolerance_mismatches", &StageParity::toleranceMismatches)
      .def("to_json", [](const StageParity& parity) { return Dump(parity.ToJson()); });

  m.def("compare_stages", &CompareStages, py::arg("reference"), py::arg("candidate"),
        py::arg("tolerance"),
        "Stage parity (§9.5): flags/masks exact, numerics within the declared "
        "tolerance. A mismatch forbids production GPU export.");
}
