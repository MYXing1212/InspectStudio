// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// CPU correctness backend and CUDA scheduling/verification framework.
// No CUDA kernel entity is compiled in T02 (P1 increment); every kernel is
// dispatched through ComputeBackend::run so T03/T04 stay backend-agnostic.

#include "inspect/ComputeBackend.h"

#include "inspect/CudaKernelBridge.h"

#include <algorithm>
#include <limits>
#include <string>
#include <utility>

namespace inspect_studio {
namespace {

/// One byte-identical details payload for both backends, so CPU/CUDA parity
/// compares provenance as well as verdicts.
std::string MakeKernelDetails(ComputeKernel kernel, std::size_t count,
                              std::uint64_t seed, double threshold) {
  nlohmann::json details;
  details["kernel"] = std::string(ComputeKernelToString(kernel));
  details["count"] = count;
  details["seed"] = seed;
  details["threshold"] = std::isfinite(threshold)
                             ? nlohmann::json(threshold)
                             : nlohmann::json(nullptr);
  return details.dump();
}

}  // namespace

std::string CpuBackend::name() const { return "cpu"; }

Result CpuBackend::run(ComputeKernel kernel, const KernelParams& params) {
  if (!params.IsConsistent()) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "KernelParams arrays have inconsistent lengths",
        nlohmann::json{{"points", params.points.size()},
                       {"normals", params.normals.size()},
                       {"primary", params.primary.size()}});
  }

  Result result;
  result.backendName = name();
  const std::size_t count = params.points.size();
  result.flags.assign(count, static_cast<std::uint8_t>(0));
  result.values.assign(count, 0.0);

  const double threshold = params.thresholds.empty()
                               ? std::numeric_limits<double>::infinity()
                               : params.thresholds.front();

  for (std::size_t i = 0; i < count; ++i) {
    const double value = i < params.primary.size() ? params.primary[i] : 0.0;
    result.values[i] = value;
    switch (kernel) {
      case ComputeKernel::kCoverageSample:
        // Backend-neutral primitive: caller-supplied quality value passes a
        // caller-supplied cut-off. Sensor predicates are layered in T03.
        result.flags[i] = (value <= threshold) ? 1U : 0U;
        break;
      case ComputeKernel::kVisibilityRaycast:
        // Positive depth from the caller means "ray reached the sample".
        result.flags[i] = (value > 0.0) ? 1U : 0U;
        break;
      case ComputeKernel::kCollisionBroadphase:
        // Caller-supplied clearance below the cut-off means potential hit.
        result.flags[i] = (value < threshold) ? 1U : 0U;
        break;
    }
  }

  result.ok = true;
  result.message = std::string("cpu kernel '") +
                   ComputeKernelToString(kernel) + "' completed";
  result.detailsJson =
      MakeKernelDetails(kernel, count, params.seed, threshold);
  return result;
}

std::string CudaBackend::name() const { return "cuda"; }

bool CudaBackend::Available() noexcept {
#if defined(INSPECT_USE_CUDA) && INSPECT_USE_CUDA
  return true;  // CUDA toolchain was detected at configure time.
#else
  return false;
#endif
}

bool CudaBackend::KernelRegistered() noexcept {
#if defined(INSPECT_USE_CUDA) && INSPECT_USE_CUDA
  return CudaKernelsCompiledIn();
#else
  return false;
#endif
}

Result CudaBackend::run(ComputeKernel kernel, const KernelParams& params) {
  if (!Available()) {
    throw InspectError(
        ErrorCode::kBackendMismatch,
        "CUDA backend is not available in this build; use --backend cpu",
        nlohmann::json{{"requested", "cuda"}, {"available", false}});
  }
  if (!KernelRegistered()) {
    throw InspectError(
        ErrorCode::kBackendMismatch,
        "CUDA scheduling framework is present but no kernel is registered (P1)",
        nlohmann::json{{"requested", "cuda"}, {"kernel_registered", false}});
  }
#if defined(INSPECT_USE_CUDA) && INSPECT_USE_CUDA
  if (!params.IsConsistent()) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "KernelParams arrays have inconsistent lengths",
        nlohmann::json{{"points", params.points.size()},
                       {"normals", params.normals.size()},
                       {"primary", params.primary.size()}});
  }
  const double threshold = params.thresholds.empty()
                               ? std::numeric_limits<double>::infinity()
                               : params.thresholds.front();
  // The CPU path treats `primary` as optional and pads missing entries with 0,
  // while the CUDA bridge derives its launch size from `primary.size()`. With
  // an empty (but legal) `primary` and non-empty `points` the two backends
  // returned different array lengths and the parity probe failed. Pad here so
  // both sides iterate over the same number of query points.
  const DoubleVec primary =
      params.primary.size() == params.points.size()
          ? params.primary
          : DoubleVec(params.points.size(), 0.0);
  Result result;
  result.backendName = name();
  result.ok = true;
  result.message = std::string("cuda kernel '") +
                   ComputeKernelToString(kernel) + "' completed";
  RunInspectElementwise(kernel, primary, threshold, &result.flags,
                        &result.values);
  result.detailsJson = MakeKernelDetails(kernel, params.points.size(),
                                         params.seed, threshold);
  return result;
#else
  INSPECT_UNUSED(kernel);
  INSPECT_UNUSED(params);
  // Unreachable: KernelRegistered() is false in a CPU-only build.
  throw InspectError(ErrorCode::kInternal, "CUDA kernel returned no result");
#endif
}

std::unique_ptr<ComputeBackend> MakeBackend(const std::string& name) {
  if (name.empty() || name == "cpu") {
    return std::unique_ptr<ComputeBackend>(new CpuBackend());
  }
  if (name == "cuda") {
    return std::unique_ptr<ComputeBackend>(new CudaBackend());
  }
  if (name == "auto") {
    if (CudaBackend::Available() && CudaBackend::KernelRegistered()) {
      return std::unique_ptr<ComputeBackend>(new CudaBackend());
    }
    return std::unique_ptr<ComputeBackend>(new CpuBackend());
  }
  throw InspectError(
      ErrorCode::kBackendMismatch, "Unknown compute backend: " + name,
      nlohmann::json{{"backend", name},
                     {"allowed", {"cpu", "cuda", "auto"}}});
}

VerifyCudaReport VerifyCudaFramework(const KernelParams& sample) {
  VerifyCudaReport report;
  report.frameworkAvailable = true;
  report.cudaAvailable = CudaBackend::Available();
  report.kernelRegistered = CudaBackend::KernelRegistered();

  if (!report.cudaAvailable) {
    report.message =
        "CUDA unavailable in this build; --verify-cuda skipped gracefully "
        "(CPU-only correctness path remains active)";
    return report;
  }
  if (!report.kernelRegistered) {
    report.message =
        "CUDA toolchain present but no kernel registered (P1); "
        "--verify-cuda skipped gracefully";
    return report;
  }

  try {
    CpuBackend cpu;
    CudaBackend cuda;
    const ComputeKernel kernels[] = {
        ComputeKernel::kCoverageSample, ComputeKernel::kVisibilityRaycast,
        ComputeKernel::kCollisionBroadphase};
    bool consistent = true;
    std::string mismatch;
    for (ComputeKernel kernel : kernels) {
      const Result cpu_result = cpu.run(kernel, sample);
      const Result cuda_result = cuda.run(kernel, sample);
      const bool matches =
          cpu_result.ok && cuda_result.ok &&
          cpu_result.flags == cuda_result.flags &&
          cpu_result.values.size() == cuda_result.values.size() &&
          cpu_result.values == cuda_result.values &&
          cpu_result.detailsJson == cuda_result.detailsJson;
      if (!matches) {
        consistent = false;
        mismatch = ComputeKernelToString(kernel);
        break;
      }
    }
    report.ran = true;
    report.consistent = consistent;
    report.message =
        consistent ? "CPU/CUDA results match (3/3 kernels)"
                   : "CPU/CUDA mismatch in " + mismatch + "; CUDA disabled";
  } catch (const InspectError& error) {
    report.ran = false;
    report.message = std::string("CUDA verification skipped: ") + error.what();
  }
  return report;
}

}  // namespace inspect_studio
