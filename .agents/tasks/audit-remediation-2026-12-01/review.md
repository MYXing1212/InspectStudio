# Fidelity gates, collision proof, planning controls, and Studio station capture remediation

本次审查覆盖审计前状态到当前工作树的完整整改差异：FEAT-001 至 FEAT-004、后续 convergence 提交、当前未提交的 Studio 布局/状态/测试改动，以及任务目录中的计划、初始状态、FEAT 证据、整改摘要和提交验证记录。统一 FidelityProfile 解析、碰撞证明边界、配置控制与 provenance、Windows CPU 质量门和 Studio 站点取图接缝均已实现；审计前的 Studio 取图/预览/布局/状态增量仍在当前树中，没有被回退。**Watch for:** **confirmed** 原生安装、C++ 构建、pytest、CLI/headless smoke、确定性产物对拍和真实 Open3D/DearPyGui 取图仍未完成，跳过项不能视为通过；**confirmed** OCCT 分发材料和内部资产正式书面授权仍是 release blocker；**confirmed** 严格 swept CCD、完整 CUDA business parity、真实硬件/标定可信度、真实 GUI 性能以及 C++ BOM/external-axis property coverage 仍未验证。另有 **confirmed** CI 确定性 smoke 未检查第二输出目录的额外文件，不能完整证明产物集合一致。

**Verdict**: NEEDS_CHANGES

## High-level view

FEAT-001 已把 `ConfigLoader::ResolveFidelityProfile`、pybind profile 入口、Tracker 判定和报告接到同一份有效 profile；缺失阈值使用 fail-closed 默认值，显式关闭仍留下 warning。碰撞结果现在区分 sampled feasibility 与 proof completeness，记录来源、checked scope、未建模项和严格 CCD 状态；规划结果仍只能作为离散采样可行性，不能作为连续无碰撞证书。

FEAT-002 使显式候选数、无 target spec 时的参考采样密度和共享规划 deadline 真正进入运行链路，并把 source/effective digest 按配置 root 分开记录。外部轴分片保留阈值、warning、collision proof 和站点 marker payload；当前实现对超时采取结构化失败，不放行部分结果。

FEAT-003 补上了 Pillow 直接依赖、Python 3.13 Windows x64 约束哈希、CPU CI 和 release license gate。设计上把 CUDA job 保持 skipped/disabled，把 OCCT 和内部授权保持 pending；但当前环境没有足够的安装、扩展导入、测试和 CLI 证据批准可交付性。

FEAT-004 将每个实际测量站点的 marker verdict 保存在 payload，并让 station capture 将 resolved station index 同时用于 verdict 选择和 lens/noise seed。当前 UI station、capture station 与既有取图/预览/布局状态改动保持分离；真实 GUI 取图和 PNG smoke 仍未执行。

<details>
<summary>Issues (4)</summary>

1. **环境门禁尚未取得运行时证据** — **confirmed**：editable install/native build、targeted/full pytest、CLI help/validate/headless CPU smoke、确定性 artifact 对拍和真实 Studio capture/PNG export 均被当前环境阻断或跳过。应在隔离的 Python 3.13 Windows CPU 环境以及具备 Open3D/DearPyGui 的 GUI 环境分别执行这些门禁，并把 skipped 保持为未验证。
2. **Release 许可证证据仍不完整** — **confirmed**：OCCT 分发材料和内部资产签署授权仍为 pending，`check_license_evidence.py --release` 按设计失败。补齐源码/获取方式、动态替换证据和正式授权后再运行 release gate；在此之前保持 release-blocked。
3. **CI 确定性 smoke 未验证产物集合相等** — **confirmed**：workflow 只从目录 A 枚举非 `timing.json` 文件并读取目录 B 的同名文件，目录 B 额外生成的确定性产物不会被检测。比较两个目录排除 timing 后的完整相对路径集合，再比较每个文件的 hash。
4. **关键能力边界仍未被专项证明** — **confirmed**：严格 swept CCD、完整 CUDA 业务 parity、真实硬件/标定可信度、真实 GUI 性能、C++ BOM 行为和 external-axis property coverage 仍未验证。继续保留 `partial`/`approximate`/`skipped` 与 release/production gate，分别在目标环境补做专项验证，不得把元素级 CUDA 或仿真结果升级为完整业务/实机结论。

</details>

<details>
<summary>Details</summary>

### Unified FidelityProfile and fail-closed quality gates

`BuildKernelParams` 和 `MakeFidelityFromConfig` 现在都经过 `ConfigLoader::ResolveFidelityProfile`，Tracker filter report 与 visibility verdict 复用 `ResolveThresholds` 输出的有效阈值。稀疏 fidelity 配置的非共面阈值回退为文档规定的 `1.0`，而不是此前的 `0.0`；FIM/GDOP/min-rank/概率阈值以及显式关闭状态会在有效阈值 warning 中留下可审计信号。对应的 sparse-config、双入口 profile 对拍和关闭语义测试已经写入差异，但其 pytest/native 运行仍未在当前环境取得证据。

### Collision model scope is explicit but not a strict continuous proof

`CollisionChecker` 现在把工作件、配置障碍/夹具、机器人连杆胶囊、非相邻胶囊自碰和显式工具/球笼保守包络分别写入 `collision_sources`/`checked_scope`；缺失工作件三角网格或工具包络会进入 `unmodeled_entities`。规划器把点查询和近似 swept 查询中的 `strict_swept_ccd` 写入 proof limitations，外部轴合并也保留这些字段，因此 sampled trajectory 不会再被静默包装成完整无碰撞证明。

**confirmed limitation**：当前规划链没有严格 swept CCD；`querySwept` 是近似预筛，配置中的 120 mm 工具包络仍是 simulation assumption，完整球笼支撑/关节硬件实体、实机碰撞和标定可信度也未被证明。`proof_complete` 必须继续保持 false，除非未来实现并验证严格连续证明；当前环境也没有 CUDA 构建/GPU 来证明完整业务 parity。

### Configured candidate, sampling, deadline, and provenance seams

显式 `candidate_pose_count` 走 seed-stable joint-space sampling，未配置时继续使用历史 7×2×2 lattice；无 target spec 时 `sampling_density_per_mm2` 改变参考目标采样，显式 target spec 不被重采样。`max_planning_time_s` 从 Python stage deadline 传到 native planner，并覆盖普通规划与 external-axis slice；预算耗尽通过 `PLANNING_TIMEOUT` 丢弃部分结果，而不是返回 `status=ok`。

`load_config()` 记录磁盘原文的 root-keyed `source_file_digests` 和 override 后 canonical `effective_file_digests`，报告及 object-axis merge 使用有效输入的字段。外部轴过滤报告保留首个实际 slice 的有效阈值并稳定合并 warnings，collision proof 和站点 marker payload 也在 merge 边界保留。

### Packaging, CI, and license evidence

Pillow 已成为直接精确运行依赖；约束文件包含构建依赖和直接运行依赖的精确哈希，依赖锁脚本检查 11 个条目的 pin/hash 集合。CPU workflow 覆盖安装、`pip check`、源代码检查、pytest、CLI、双次 headless smoke 和 license evidence；CUDA job 明确关闭而不是伪造业务 parity。**confirmed gap**：双次 smoke 的 hash 逻辑没有检查输出集合的双向相等，额外产物可能被漏掉，需按 Issues 第 3 项修正。

**confirmed limitation**：当前记录的安装在 hash-bearing constraint 应用于 editable root 时被 pip 拒绝，去掉 constraint 后又因当前解释器缺少 `scikit_build_core.build` 而无法启动；`pip check` 还报告预存环境缺少 PyYAML。pytest、`inspect_studio` CLI、CMake/Ninja/MSVC、native extension import、GUI 依赖均不可用，因此历史通过数字和 CI 设计不能替代本轮运行证据。OCCT 分发材料和正式内部授权仍 pending，release gate 的失败是预期阻断，不是合规通过。

### Studio station capture and audit-before preservation

CLI 和 external-axis path 都保留 union marker ids 作为全局摘要，同时新增按实际 measurement-station 顺序排列的 `by_station` verdict。`_preview_context` 将 `ResolvedCapture.station_index` 传给 `_preview_markers` 和 `_render_preview_view`，Tracker/Scanner lens effects 使用同一个 resolved index；当当前 UI station 与 capture station 不同时，纯 plumbing 测试覆盖了该索引选择语义。

**confirmed limitation**：`test_t27_capture_workflow.py`、T28/既有 T09/T15/T17 测试和真实 Open3D/DearPyGui station capture/PNG export 在当前环境没有执行；RISK-007 的真实 GUI 性能也没有数据。审计前已存在的 `sim/studio_gui.py`、`sim/capture_workflow.py`、布局/状态文件和相关测试仍在当前工作树，当前未提交文件没有被整改覆盖或回退。

### Verification boundary

已记录并可追溯的静态/轻量证据包括选定 Python 文件 `py_compile`、依赖锁检查通过、预期的 license release block 和 `git diff --check`；这些证据不能替代 native build、pybind import、pytest、CLI smoke、确定性 artifact 对拍或 GUI smoke。RISK-003 的 C++ BOM 行为、RISK-005 的 external-axis property coverage、RISK-006 的完整 CUDA business parity、RISK-007 的真实 GUI 性能以及 RISK-001/RISK-002 的严格 CCD/实机可信度均必须继续以未验证或 deferred 状态表示。

</details>

<details>
<summary>Files changed</summary>

- `cpp/include/inspect/{Types,Scene,ConfigLoader,TrackerVisibilityChecker,CollisionChecker,Planner,Trajectory}.h`、对应 C++ sources 和 `cpp/bindings/bindings.cpp` — 统一 profile、质量门、碰撞 scope/proof、deadline 和轨迹语义。
- `python/inspect_studio/{config,scenario,cli,report,object_axis_plan,object_axis_merge}.py` — 配置生效、候选/采样、timeout、报告 provenance、external-axis/station merge。
- `pyproject.toml`、`CMakeLists.txt`、`requirements/constraints-py313-win-amd64.txt`、`.github/workflows/quality.yml`、`tools/check_dependency_lock.py`、`tools/check_license_evidence.py` — 打包、锁定、CPU CI 和 release evidence gate。
- `README.md`、设计/决策/许可证文档、四个 FEAT JSON 和 `remediation-summary.md` — 契约、限制、验证记录和整改状态。
- `sim/studio_gui.py`、`sim/capture_workflow.py`、`sim/studio_layout.py`、`sim/studio_state.py` 及 T09/T15/T17/T27/T28 tests — 保留并修复 Studio 取图、预览、布局和状态接缝。

完整输入差异：记录的 audit-before 状态到当前 `HEAD` 的完整 `git diff`，加上当前 working tree diff 和基线时已存在的未跟踪 Studio 文件；验证证据来自四个 FEAT JSON、`remediation-summary.md` 和整改提交消息。

</details>
