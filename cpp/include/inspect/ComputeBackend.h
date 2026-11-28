// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Backend abstraction for every hot path (architecture §4.5, contract §2.2).
// The signatures of ComputeBackend::name() and ComputeBackend::run() are
// frozen; T03/T04 dispatch coverage, visibility and collision work through
// them without knowing which backend is active.

#ifndef INSPECT_COMPUTE_BACKEND_H_
#define INSPECT_COMPUTE_BACKEND_H_

#include "inspect/Types.h"

#include <memory>
#include <string>
#include <vector>

namespace inspect_studio {

/// Generic kernels. T02 implements the deterministic scheduling framework and
/// backend-neutral primitives; sensor-specific predicates arrive in T03.
enum class ComputeKernel {
  kCoverageSample,
  kVisibilityRaycast,
  kCollisionBroadphase,
};

inline const char* ComputeKernelToString(ComputeKernel kernel) noexcept {
  switch (kernel) {
    case ComputeKernel::kCoverageSample: return "coverage_sample";
    case ComputeKernel::kVisibilityRaycast: return "visibility_raycast";
    case ComputeKernel::kCollisionBroadphase: return "collision_broadphase";
  }
  return "unknown";
}

/// Backend-neutral parameter bag. `primary` holds the caller-supplied scalar
/// per query point (depth, incidence, clearance...); `thresholds` holds the
/// corresponding backend-neutral cut-offs. No sensor semantics live here.
struct KernelParams {
  Vec3Vec points;
  Vec3Vec normals;
  DoubleVec primary;
  DoubleVec thresholds;
  std::uint64_t seed = kDefaultSeed;
  nlohmann::json extra = nlohmann::json::object();

  /// Rejects length mismatches before any backend is invoked.
  bool IsConsistent() const noexcept {
    if (!normals.empty() && normals.size() != points.size()) return false;
    if (!primary.empty() && primary.size() != points.size()) return false;
    return true;
  }
};

/// Result of one kernel invocation. `flags[i]` is the boolean verdict for
/// query point i; `values[i]` carries the supporting scalar when available.
struct Result {
  bool ok = false;
  std::vector<std::uint8_t> flags;
  DoubleVec values;
  std::string backendName;
  std::string message;
  std::string detailsJson = "{}";

  std::size_t size() const noexcept { return flags.size(); }
};

/// Abstract compute backend. Signatures match interface contract §2.2 exactly.
class ComputeBackend {
 public:
  virtual ~ComputeBackend() = default;
  virtual std::string name() const = 0;
  virtual Result run(ComputeKernel k, const KernelParams& p) = 0;
};

/// Default, always-compiled correctness backend.
class CpuBackend : public ComputeBackend {
 public:
  std::string name() const override;
  Result run(ComputeKernel k, const KernelParams& p) override;
};

/// CUDA scheduling framework. No kernel entity is compiled in T02 (P1
/// increment). When CUDA is unavailable or no kernel is registered, run()
/// throws InspectError(BACKEND_MISMATCH) instead of crashing.
class CudaBackend : public ComputeBackend {
 public:
  std::string name() const override;
  Result run(ComputeKernel k, const KernelParams& p) override;

  static bool Available() noexcept;
  static bool KernelRegistered() noexcept;
};

/// Factory used by the CLI/config layer. "auto" selects CUDA when usable and
/// otherwise returns the CPU backend.
std::unique_ptr<ComputeBackend> MakeBackend(const std::string& name);

struct VerifyCudaReport {
  bool frameworkAvailable = false;
  bool cudaAvailable = false;
  bool kernelRegistered = false;
  bool ran = false;
  bool consistent = false;
  std::string message;

  nlohmann::json ToJson() const {
    return {{"framework_available", frameworkAvailable},
            {"cuda_available", cudaAvailable},
            {"kernel_registered", kernelRegistered},
            {"ran", ran},
            {"consistent", consistent},
            {"message", message}};
  }
};

/// --verify-cuda framework entry point. Without CUDA this returns a report
/// with ran=false and a clear message; it never throws for a missing GPU.
VerifyCudaReport VerifyCudaFramework(const KernelParams& sample);

}  // namespace inspect_studio

#endif  // INSPECT_COMPUTE_BACKEND_H_
