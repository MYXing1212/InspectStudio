// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Bridge to the in-house elementwise CUDA kernel. The header is intentionally
// empty in CPU-only builds so no CUDA symbol can leak into that translation
// unit; CMake only compiles KernelBridge.cu when INSPECT_USE_CUDA=1.

#ifndef INSPECT_CUDA_KERNEL_BRIDGE_H_
#define INSPECT_CUDA_KERNEL_BRIDGE_H_

#if defined(INSPECT_USE_CUDA) && INSPECT_USE_CUDA

#include "inspect/ComputeBackend.h"
#include "inspect/Types.h"

namespace inspect_studio {

/// Compile-time registration flag for the legacy primitive elementwise kernel.
/// This is intentionally separate from semantic scanner stage availability.
bool CudaKernelsCompiledIn() noexcept;

/// True only when StageKind-specific semantic CUDA kernels are compiled in.
/// The current CUDA bridge contains primitives only, so this remains false
/// until a real semantic implementation and parity evidence are delivered.
bool CudaSemanticKernelsCompiledIn() noexcept;

/// Runs the three-enum elementwise kernel. Never falls back to CPU: any CUDA
/// API failure throws InspectError(kBackendMismatch) with structured details.
void RunInspectElementwise(ComputeKernel kernel, const DoubleVec& primary,
                           double threshold,
                           std::vector<std::uint8_t>* flags,
                           DoubleVec* values);

}  // namespace inspect_studio

#endif  // INSPECT_USE_CUDA

#endif  // INSPECT_CUDA_KERNEL_BRIDGE_H_
