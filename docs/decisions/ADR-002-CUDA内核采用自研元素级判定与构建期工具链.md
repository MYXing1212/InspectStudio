# ADR-002: CUDA kernel 采用自研元素级判定与构建期工具链

## Status

Accepted (2026-11-29)

## Background

`CudaBackend` 已有调度与对拍框架（`cpp/src/ComputeBackend.cpp:75-166`），但 `KernelRegistered()`
恒 false（:83-87）、`run()` 必抛（:89-106）。`CMakeLists.txt:72-86` 只做 `check_language` /
`enable_language`，没有架构、工具包、链接或 `.cu` 源文件。

生产调用点的几何计算全在 CPU：射线-三角求交与遮挡写入 `KernelParams.primary`
（`CoverageEvaluator.cpp:174-188,196-236`；`TrackerVisibilityChecker.cpp:233-265`）。
backend 只做标量比较（`ComputeBackend.cpp:42-56`）。这决定了第一版 kernel 的边界。

许可证硬规则：所有代码必须可免费商业闭源使用；CUDA Toolkit 本体专有，仅构建期使用，
不得把 nvcc/cudart 二进制打进 wheel；`3DScanner/CUDA/*.cu` 归属未知（台账 BLOCK-1，
`docs/许可证审查记录.md:111`）禁止复用。

## Decision

1. **kernel 范围**：自研单个 `__global__` 元素级 kernel，覆盖 `ComputeKernel` 三个枚举，
   判定式与 `CpuBackend::run`（`ComputeBackend.cpp:43-55`）逐字对应；全程 `double`、无原子、
   无共享内存、无规约、无随机数；不开 `--use_fast_math`。grid=ceil(count/256)、block=256。
2. **CMake**：仅在 `USE_CUDA=ON` 且检测到 nvcc 时 `set(CMAKE_CUDA_ARCHITECTURES 89)`（本机
   nvcc 12.8 / sm_89 实测）、`find_package(CUDAToolkit REQUIRED)`、`target_sources(... .cu)`、
   `target_link_libraries(... CUDA::cudart)`。OFF 路径字节不变，宏仍为 `INSPECT_USE_CUDA=0`。
3. **一致性**：把 `detailsJson` 构造抽成共享 helper，CPU 与 CUDA 共用；`VerifyCudaFramework`
   由单 kernel 对拍扩展为三 kernel 全对拍，`VerifyCudaReport::ToJson` 六键不变。
4. **CLI**：`--backend` 默认 `cpu`；`_evaluator_for` 与 tracker checker 按传入 backend 选择。
   CPU-only 构建下 `--backend cuda` 仍抛 `BACKEND_MISMATCH`。
5. **合规**：链接动态 `CUDA::cudart`，禁止 `cudart_static`；wheel 二进制扫描门禁；
   在 `docs/许可证审查记录.md` 新增构建期依赖登记。

## Consequences

正面：
- 元素级判定天然 bit-exact，golden 与 CPU 数值对拍最容易保住。
- CPU-only 默认构建不引入任何 CUDA 编译单元或依赖，523 测试零改写。
- 对拍框架本来就在，接通后 `--verify-cuda` 立刻产生真实证据。

负面：
- 几何仍在 CPU，加速有限；第一版收益主要来自逐点判定的并行化与后续扩展空间。
- `CMAKE_CUDA_ARCHITECTURES=89` 绑定本机 GPU，换卡需重新配置（作为 CACHE 变量可覆盖）。
- 必须先修复 `scenario.py:927-932` 的对拍样本长度不一致，否则对拍永远 graceful skip。

## Related ADRs

ADR-001（工件侧转台采用显式 opt-in 配置与 Python 分片编排）
