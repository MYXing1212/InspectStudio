// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// In-house elementwise kernel (no code reused from 3DScanner/CUDA/*.cu,
// licence ledger BLOCK-1). Every thread writes only its own outputs: no
// atomics, no shared state, no reduction, so CPU/GPU verdicts are bit-exact.
// FP64 is deliberate; no --use_fast_math is passed to nvcc.

#include "inspect/CudaKernelBridge.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace inspect_studio {
namespace {

constexpr int kBlockThreads = 256;

[[noreturn]] void ThrowCudaError(cudaError_t error, int kernel,
                                 const char* operation) {
  throw InspectError(
      ErrorCode::kBackendMismatch,
      std::string("CUDA kernel invocation failed: ") + operation,
      nlohmann::json{{"kernel", kernel},
                     {"cuda_error", static_cast<int>(error)},
                     {"cuda_error_name", cudaGetErrorName(error)}});
}

void Check(cudaError_t error, int kernel, const char* operation) {
  if (error != cudaSuccess) ThrowCudaError(error, kernel, operation);
}

__global__ void inspectElementwiseKernel(
    int kernel, const double* __restrict__ primary, std::size_t count,
    double threshold, std::uint8_t* __restrict__ flags,
    double* __restrict__ values) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const double value = primary[index];
  values[index] = value;
  if (kernel == static_cast<int>(ComputeKernel::kCoverageSample)) {
    flags[index] = value <= threshold ? 1U : 0U;
  } else if (kernel == static_cast<int>(ComputeKernel::kVisibilityRaycast)) {
    flags[index] = value > 0.0 ? 1U : 0U;
  } else {
    flags[index] = value < threshold ? 1U : 0U;
  }
}

/// Single cleanup point: every successfully allocated device pointer is freed
/// by the destructor, including on exception paths.
struct DeviceBuffers {
  double* primary = nullptr;
  std::uint8_t* flags = nullptr;
  double* values = nullptr;

  ~DeviceBuffers() {
    if (primary != nullptr) cudaFree(primary);
    if (flags != nullptr) cudaFree(flags);
    if (values != nullptr) cudaFree(values);
  }

  DeviceBuffers() = default;
  DeviceBuffers(const DeviceBuffers&) = delete;
  DeviceBuffers& operator=(const DeviceBuffers&) = delete;
};

}  // namespace

bool CudaKernelsCompiledIn() noexcept { return true; }

// The bridge currently implements only the legacy primitive elementwise API.
// Do not advertise those kernels as semantic scanner stages: RunStage must
// fail closed until StageKind-specific CUDA kernels and parity evidence exist.
bool CudaSemanticKernelsCompiledIn() noexcept { return false; }

void RunInspectElementwise(ComputeKernel kernel, const DoubleVec& primary,
                           double threshold,
                           std::vector<std::uint8_t>* flags,
                           DoubleVec* values) {
  if (flags == nullptr || values == nullptr) {
    throw InspectError(ErrorCode::kBackendMismatch,
                       "CUDA kernel output buffers are null",
                       nlohmann::json{{"kernel", static_cast<int>(kernel)}});
  }
  const std::size_t count = primary.size();
  flags->assign(count, 0U);
  values->assign(count, 0.0);
  if (count == 0) return;  // same as the CPU empty loop: no launch at all

  const int kernel_id = static_cast<int>(kernel);
  DeviceBuffers device;
  Check(cudaMalloc(reinterpret_cast<void**>(&device.primary),
                   count * sizeof(double)),
        kernel_id, "cudaMalloc(primary)");
  Check(cudaMalloc(reinterpret_cast<void**>(&device.flags),
                   count * sizeof(std::uint8_t)),
        kernel_id, "cudaMalloc(flags)");
  Check(cudaMalloc(reinterpret_cast<void**>(&device.values),
                   count * sizeof(double)),
        kernel_id, "cudaMalloc(values)");

  const DoubleVec host_primary(primary);
  Check(cudaMemcpy(device.primary, host_primary.data(),
                   count * sizeof(double), cudaMemcpyHostToDevice),
        kernel_id, "cudaMemcpy(H2D)");

  const int blocks = static_cast<int>((count + kBlockThreads - 1) / kBlockThreads);
  inspectElementwiseKernel<<<blocks, kBlockThreads>>>(
      kernel_id, device.primary, count, threshold, device.flags,
      device.values);
  Check(cudaGetLastError(), kernel_id, "kernel launch");

  Check(cudaMemcpy(flags->data(), device.flags,
                   count * sizeof(std::uint8_t), cudaMemcpyDeviceToHost),
        kernel_id, "cudaMemcpy(flags D2H)");
  Check(cudaMemcpy(values->data(), device.values,
                   count * sizeof(double), cudaMemcpyDeviceToHost),
        kernel_id, "cudaMemcpy(values D2H)");
}

}  // namespace inspect_studio
