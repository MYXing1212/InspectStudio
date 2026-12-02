# GPU-first Scanner 实现审查与整改计划

## 审查范围与结论口径

本审查基于 `GPU_FIRST_SCANNER_DESIGN.md`、`docs/开发规则.md`、README、需求/决策/实施对照文档，以及当前工作区的 C++/CUDA、pybind、Python、配置、GUI 和测试源码。当前分支为 `master`，相对 `origin/master` ahead 9；审查开始时工作区已有大量用户/其他工具的修改和未跟踪 GPU Scanner 文件。本轮没有执行 reset、clean、checkout、删除、提交或推送，也没有修改源代码。

结论分三类：

- **confirmed bug（确认缺陷）**：从当前源码可直接证明会产生错误结果、错误门禁或错误契约行为；后续必须修复并补回归测试。
- **design deviation（设计偏差/未交付接缝）**：实现明确存在，但没有接入设计要求的权威链，或只覆盖了设计的简化子集；不能称为验收通过。
- **unverified risk（未验证风险）**：设计明确保留、或当前环境无法构建/运行证明的能力；不能靠代码注释或历史测试数字宣称完成。

## 当前验证证据

已执行：

- `python -m compileall -q python sim tests`：通过；仅证明 Python 文件可编译，不证明扩展、运行时依赖或 GUI 行为。
- `git diff --check`：退出码 0；输出仅有现有工作区的 LF/CRLF 转换警告。

环境阻断：

- `python -m pytest tests/... -q -p no:cacheprovider`：失败，当前解释器 `E:\PythonProjects\miniconda3\python.exe` 没有 `pytest`（`No module named pytest`）。
- `python -c "import inspect_core ..."`：失败，当前环境没有已安装 `inspect_core`（`ModuleNotFoundError`）。
- `python -m cmake --build build/skbuild --config Release --target inspect_core`：失败，当前解释器没有 `cmake` 模块（`No module named cmake`）。
- 因此本轮不把 C++ 构建、pybind 导入、CUDA、Open3D/DearPyGui、真实 RTX、全量测试或 GUI 截图写成已验证；后续 coder 必须在具备项目文档要求的依赖后重跑真实命令。

## 需求覆盖矩阵

| 设计域 | 当前证据 | 状态 | 审查结论/后续动作 |
|---|---|---|---|
| Scanner FOV/WD/DOF/倾角/遮挡/分辨率 | `ScannerCapability.{h,cpp}`、`EffectiveFov.cpp`、preset、`test_scanner_capability.py` | 部分具备 | C++/Python 草案可独立解析和校验，但 CLI/Planner 仍消费 legacy `sensors.json`；校验/圆形投影/production readiness 需补强并接线。 |
| 模板 CRUD/导入导出/审计/digest | `scanner_templates.py`、`schema_migrations.py`、`configs/scanners/*.json`、对应测试 | 部分具备 | 生命周期单测存在，但模板没有进入 CLI 正式规划输入；Python required 字段集与 C++ required 字段集不完全一致。 |
| 法线/光轴夹角、FOV/距离/DOF/遮挡/可达/碰撞统一判定 | `Measurability.cpp` | 未接入规划；部分具备 | 单点/批量 CPU 链存在，但 Planner/CoverageEvaluator 没消费它；occlusion policy/tolerance 和圆形 projector 判定有确认缺陷。 |
| 三级可检测性/reason bitmask/evidence/heatmap | `Measurability.*`、`HeatmapDataset.*` | 独立 API 部分具备 | batch 只保留每个样本一个最佳 pose，coverage_count/selected_pose_ids 不是全量覆盖事实；报告明确写 `classification_available=false`，说明正式 run 没有接入。 |
| target spec/采样来源/公差 | `target_spec.py`、`DetectionTarget.*`、fingerprint | 基础已有，链路缺失 | 新 Measurability API 只接 `SampleBatch`，未接 formal `TargetSpec`/sampling provenance/target tolerance 到规划与报告。 |
| 配置/模型/工装/工具/Tracker/规划变更 stale/replan | `fingerprint.py`、`replanning.py`、`studio_view_model.py`、GUI | Python 状态机部分具备 | 状态/审计/latest-wins 单测较完整；实际 CLI run 没有把 scanner capability/target/heatmap/fingerprint 结果传入 controller，GUI replan 仍是旧 payload 流。 |
| fingerprint/旧路径导出门禁/规划对比 | `ExportGate.*`、`report.py`、replanning tests | 有门禁但存在确认缺陷 | 空 digest 可比较相等；`passed_approximate` 与无未建模实体的 approximate proof 可被放行；报告仍可能 `status=ok` 而 export gate blocked。 |
| SimulationTimeline/播放/seek/step/loop/视角 | `Simulation.*`、`simulation_state.py`、`studio_view.py` | 播放状态具备，统一 timeline 未闭环 | C++ timeline 对插值帧复用航点 `sensor_pose`，没有 FK/FOV/coverage/incidence 逐帧派生；GUI 把 frame index 当 station index，未渲染统一 frame evidence。 |
| GPU-first SoA/CUDA/分块/显存/stream/同步/fallback/parity | `StageKernels.*`、`KernelBridge.cu`、CMake、stage tests | CPU 契约；CUDA business 未实现 | `RunStage` 解析到 CUDA 后仍执行 CPU `RunGeometryPairs`；CUDA 仅是旧通用 elementwise kernel，不能标为 semantic CUDA。必须 fail-closed 或实现真实 semantic kernel，不能伪造。 |
| 严格 swept CCD/完整碰撞实体 | `CollisionChecker.*`、`Trajectory.*`、设计/实施文档 | 明确未完成 | 继续保持 `approximate/partial` 和 export blocked；不能改名为 complete，不能用离散采样测试替代 strict CCD。 |
| JSON/C++/pybind/Python/报告/错误码兼容 | 各 bindings、report、CLI、测试 | 部分具备，未构建验证 | 需先恢复扩展构建，再检查重复 pybind 属性、异常映射、旧 Trajectory/Coverage 字段追加兼容。 |

## 已确认的主要问题

### Confirmed bug 1 — 正式规划链绕过 GPU Scanner 新契约

`cli.py::_plan_core` 仍通过 `_evaluator_for()` 调 `AreaCoverageEvaluator`/`MultiLineCoverageEvaluator`，通过 `_sensor_for()` 使用 legacy SensorModel；没有加载 `scanner_templates.py` 的 schema 2 模板，也没有调用 `EvaluateMeasurabilityBatch`/`HeatmapDataset`/`RunStage`。`report.py::coverage_section()` 反而固定输出 `classification.available=false`，`_plan_gate_section()` 通过 `getattr(outcome, ...)` 的默认值把 scanner 视为 `legacy_sensors`、production false、parity not evaluated。结果是新增能力只能被直接单测，真实 `run` 不会使用它，Scanner 参数变更也不能形成完整 semantic fingerprint。

**整改**：先统一 Scanner template → C++ capability → formal target/sample → CPU reference measurability/heatmap → Planner/report 的单一入口；旧 JSON 只走显式 migration/compatibility mode，不能静默替换。

### Confirmed bug 2 — CUDA stage 请求会返回 CPU 数字并标记为 CUDA

`StageKernels.cpp::RunStage()` 在 `Resolve()` 得到 `kCuda` 后仍执行 `RunGeometryPairs()` 和 `AccumulateHeatmap()`，只改变 `dispatch.backendName`；`KernelBridge.cu` 只实现旧的三个通用 elementwise kernel，没有 StageKind 的 Transform/FOV/Incidence/Heatmap semantic kernel。真实 CUDA build 下会产生“CPU 实现 + CUDA 标签”，违反 §9.4 和 parity 门禁。

**整改**：在 semantic CUDA kernel/CPU-GPU stage parity 真正实现前，CUDA stage 必须返回结构化 `BACKEND_MISMATCH`，或明确只暴露 primitive benchmark API；`auto` 只能选择 CPU 并记录 fallback，绝不把 CPU 数字标成 CUDA。补充 CUDA build smoke 和“禁止伪 CUDA dispatch”测试。

### Confirmed bug 3 — ExportGate 对空 fingerprint、approximate simulation/proof 放行过宽

`ExportGate.cpp::EvaluateExportGate()`：

1. `PlanInputFingerprint::Validate()`允许空域 digest，gate 只比较两个 `CacheKey()`；current/result 都是空域时会相等，缺失的输入不会产生 `PLAN_STALE`/`PLAN_REQUIRED`。
2. `simulationVerdict == passed_approximate` 只写 warning，不阻断；`collisionProofStatus == approximate/sampled` 在 `unmodeledEntities` 为空时也只写 warning。设计的生产门禁要求 strict proof，approximate 只能作为诊断 artifact。
3. gate 只相信调用者传入的 `scannerProductionReady`/`calibrationVerified`，没有把 status、完整 fingerprint 和 calibration status 做一致性校验；调用者构造错误证据时存在绕过面。

**整改**：production policy 下要求所有 fingerprint 域完整且 current/result 完全匹配；要求 simulation `passed`、strict swept proof、scanner configured/calibrated、backend parity passed；diagnostic policy 必须显式命名且不能被 `--require-exportable` 使用。每个缺口增加 C++ 和 Python/CLI 回归。

### Confirmed bug 4 — 统一可检测性忽略 capability occlusion policy，并错误处理圆形 projector FOV

`Measurability.cpp` 使用 `MeasurabilityPolicy::occlusionTolerance`，没有消费 `ScannerCapability::occlusionPolicy/occlusionTolerance/occlusionMarginMm`；只要 ray blocked 就加入 `OCCLUDED`/`PROJECTOR_SHADOWED`，`score/tolerance` 不能按 Scanner 模板生效。projector 检查无论 scanner FOV shape 都使用矩形 `abs(local.x/y)`，圆形 FOV 没有半径判定。

**整改**：把 capability occlusion contract 作为唯一阈值来源，明确 reject/score/tolerance 的 evidence 和 class；projector 使用与 effective FOV 相同的 shape/profile evaluator。边界、遮挡比例、圆/矩形两套测试必须覆盖。

### Confirmed bug 5 — batch heatmap 不是覆盖事实

`EvaluateMeasurabilityBatch()` 每个 sample 只保留最高 `effectiveScore` 的一个 verdict；`HeatmapDataset::FromBatch()` 因此把 `coverageCount` 固定成 0/1，把 `selectedPoseIds` 固定成空/单个最佳 pose。设计要求热图携带覆盖计数和 selected pose 集合，Planner/coverage 分母不能把“最佳 pose”当作“所有覆盖 pose”。批量结果也没有把最佳/失败 evidence 完整传入 HeatmapDataset。

**整改**：保留每 sample 的全量 pose verdict 或 deterministic aggregate（selected measurable pose IDs、coverage count、union reason、best/worst evidence index），并让报告/热图引用同一 aggregate；补多 pose 覆盖测试。

### Confirmed bug 6 — SimulationTimeline 的 frame 不是按实际姿态派生

`Simulation.cpp::BuildSimulationTimeline()` 对每个时间 sample 插值 `q`，但直接复制所属航点的 `sensorPose`、external axes、measurement/coverage 状态；没有 FK(q)+external axis，`maxIncidenceRad` 恒为默认 0，`measurabilitySummary` 恒为 `[-1,-1,-1]`，collision/reachability 也只是航段/整条 trajectory 的粗粒度状态。设计要求每帧状态可审计，渲染线程只消费已计算证据。

**整改**：引入不可变 scene/robot/scanner context，按 frame q 计算 link/sensor/FOV/coverage/collision/reachability/incidence；无法计算时写明确 unknown/proof incomplete，不复制邻近 waypoint 伪装成 frame evidence。验证 FK 等式、时间单调、FOV/coverage/碰撞状态变化。

### Confirmed bug 7 — GUI 把时间帧索引当作测量站点索引

`sim/studio_view.py::_sync_simulation_pose()` 读取 `cursor.frame_index`，用 `state.station_count` 限制并直接 `_apply({"kind": "station_index", "value": index})`。C++ timeline 默认每个计划有 240 个 sample，而测量站点通常远少于 240 个，因此中间帧会被丢弃，GUI 既不显示插值姿态，也不能保证播放帧与 timeline frame 同源。

**整改**：GUI 绑定 C++ `SimulationTimeline` 的 frame cursor；站点跳转和时间 sample 跳转分开，渲染使用 frame 的 q/link/sensor/FOV/coverage 状态，不再把 frame index 当 station index。播放/暂停/继续/停止/复位/seek/step/loop/速度和视角控制继续保持纯状态 + pump 约束。

### Confirmed bug 8 — report 的状态和真实门禁可能相互矛盾

`report.py::build_report()` 初始 `status` 只由 `trajectory.valid` 生成 `ok/infeasible`；随后 simulation/export gate 即使返回 `not_run`、`failed`、`EXPORT_BLOCKED`，也不会把 report status 改成设计规定的 `stale`/`simulation_failed`/`blocked`。CLI 未使用 `--require-exportable` 时可以退出 0，但报告仍必须明确是诊断结果而不是可交付结果。

**整改**：报告状态由轨迹、fingerprint currency、simulation verdict、export gate 按固定优先级派生；保留旧字段，只追加 `plan_version/input_fingerprint/scanner/backend/collision/simulation/export_gate`，并让 `--require-exportable` 与报告使用同一 gate decision。

### Confirmed bug 9 — `ScannerCapability` 的 production readiness 没有覆盖校准状态，Python/C++ required 字段集合漂移

C++ `IsProductionReady()` 只看 `status == configured` 和 `ScannerCapabilityMissingFields().empty()`，没有要求 `calibrationStatus == calibrated`；schema 中 `provenance.status=configured` 且未给 `calibration_status` 时可能被判 production ready。与此同时 Python `scanner_templates._REQUIRED_PATHS` 没有 C++ required 的 `working_distance.min_mm/max_mm/min_scan_distance_mm` 和完整 FOV presence，导致“可保存模板”和“可供生产规划的 capability”两套门槛不同。

**整改**：冻结一份 C++ authoritative required/policy contract，Python 只展示/调用该结果；configured 但未 calibrated/未验证必须 fail closed；draft 可以保存但不能进 production plan。

### Confirmed bug 10 — pybind/原生构建接缝尚未被验证，存在重复属性风险

`cpp/bindings/simulation_bindings.cpp` 对 `SimulationTimeline` 同时 `.def_readonly("total_time_s", ...)` 和 `.def_readwrite("total_time_s", ...)`；当前环境无法导入扩展验证该模块初始化行为。该问题至少是 confirmed design risk，必须在恢复构建后优先检查并用 binding smoke 固化。

**整改**：每个 pybind 属性只定义一次，决定 timeline 的可变性后统一绑定；构建后执行 `import inspect_core`、关键新 API smoke 和 CLI JSON error smoke。

## 设计偏差（不能宣称覆盖）

1. **统一可检测性未成为 Planner 唯一 verdict**：`CoverageEvaluator`/`Planner` 仍保留旧几何/质量口径，新 `MeasurabilityVerdict` 只是旁路 API。
2. **CUDA 仅 primitive/elementwise 框架**：没有 Transform/FOV/Incidence/Projector/Occlusion/Imaging/Heatmap/Animation 的真实 CUDA stage，也没有完整 CPU/GPU business parity；Stage tests 只在 CPU 上自比。
3. **GPU 资源模型未实现**：没有真实显存探测、70% budget、pinned memory、三 stream/event、kernel deadline/cancel、真实 OOM retry 或 process-level CUDA disable。当前 `memoryBudgetBytes` 是 CPU 侧估算，不能作为 GPU 显存证据。
4. **SimulationTimeline 未提供设计要求的完整 frame 数据**：缺少 link frames、FOV geometry、covered sample IDs、reason counts、真实 collision clearance、worst incidence/sample 证据。
5. **GUI 不是 timeline renderer**：GUI payload 仍来自 legacy trajectory/coverage，C++ timeline 只在 `simulation.py` 里生成报告摘要，没有把 timeline frame 传给 `studio_view/visualizer`。
6. **GUI 事件审计不完整**：`StudioViewModel._dispatch_simulation()` 只改变 `SimulationState`，没有为 pause/seek/start/fail/pass 写 `AuditEvent`；GUI replay 也没有把真实 SimulationValidator verdict 送入 controller 状态机。
7. **Heatmap/report schema 没有正式 run 数据**：`coverage_section()` 明确写 unavailable；Open3D/GUI 仍消费 legacy `per_point_covered/per_point_best_quality`，未消费 `HeatmapDataset`。
8. **target spec/fingerprint provenance 不闭环**：formal sampling provenance、target tolerance、model/tool/fixture/tracker/calibration semantic digests 没有统一从同一 immutable snapshot 生成。
9. **模板 CRUD 的原子保存/审计单测不等于运行集成**：没有 CLI/GUI 入口实际选择 preset、编辑后触发 stale、重新规划并生成新旧对比。
10. **错误码兼容未完成运行验证**：`CONFIG_INVALID/CONFIG_INCOMPLETE/BACKEND_MISMATCH/PROOF_INCOMPLETE/EXPORT_BLOCKED` 的 C++→pybind→CLI 统一 envelope 只有源码声明，当前扩展未安装。

## 未验证风险与明确保留边界

- **严格 swept CCD**：设计和当前 `CollisionChecker::querySwept()` 都明确它是近似预筛/离散复核；不能改成 `complete`，生产 export 默认保持 blocked。
- **完整 CUDA business parity**：当前没有真实 RTX/CUDA build 证据；primitive parity 不能替代 stage/business parity，不能把 `--verify-cuda` 的旧 probe 当成完整 parity。
- **真实 Scanner/Tracker/robot calibration**：preset 与 `configs/sensors.json` 含 simulation assumptions/TODO_CONFIRM/null；只能生成仿真/诊断结论，不得宣称硬件可信度。
- **完整碰撞范围**：球笼实体、Scanner 外壳、工装、环境、机器人自碰是否全部进入 CollisionModel 尚未形成完整证据；保留 `unmodeled_entities` 和 `PROOF_INCOMPLETE`。
- **真实 GUI/Open3D/Filament**：本机没有运行时依赖验证；黑帧/半帧驱动限制仍只能靠现有验帧策略防止显示坏帧，不能宣称驱动层修复。
- **性能目标**：100 万 sample 4x、50 万 ray 3x、70% 显存和 100K sample 30 FPS 都没有本轮 benchmark，不能以“GPU enabled”代替实测。
- **pybind import/build**：当前依赖阻断，`SimulationTimeline` binding、CUDA ON/OFF、MSVC/Ninja/PEP517 均未验证。

## 建议修复顺序

### 1. 先建立可重复基线与安全门

不改变已有用户修改；在具备依赖后执行 CPU native build、`import inspect_core`、全量 pytest、CLI validate/run smoke，并保存失败命令/环境。先修 ExportGate、Scanner required/production readiness、pybind 重复属性，让任何未证明结果都 fail closed。

### 2. 修复 C++ authoritative contracts

先修 `ScannerCapability`、`Measurability`、`HeatmapDataset`、`ExportGate`：统一 FOV/shape/profile、WD/DOF/角度/分辨率/遮挡阈值，补 rigid transform/finite/invariant validation，产出全量 deterministic verdict/evidence/coverage aggregate。新增或修正 native-facing tests 后再改 Python wrapper，避免 Python 复制规则。

### 3. 把新契约接入 CLI/Planner/report/fingerprint

在 `scanner_templates.py`/migration 层加载 explicit template；让 `cli.py` 生成 immutable capability/target/sample snapshot，Planner/Coverage 只消费统一 verdict；`report.py` 输出真实 heatmap/classification/evidence/backend/fingerprint，并把 status 与 export gate 统一。旧 sensors 只作为兼容仿真路径并显式标记。

### 4. 修复 GPU dispatch，再逐步开放真实 CUDA

在真实 semantic CUDA stage 未实现前，CUDA 请求不可返回 CPU 标签；实现时按 StageKind 分层、稳定 SoA index、chunk invariance、显存预算、stream/event、OOM/timeout full rerun、stage parity，再考虑 business parity。business parity 未过前，生产 GPU export 继续 blocked；CPU reference 是唯一正确性基准。

### 5. 完成统一 timeline 与 GUI 接缝

把 timeline frame 的 q/FK/sensor/FOV/coverage/collision/reachability/incidence evidence 在计算线程生成，GUI 只消费 immutable view-model；修正 frame-vs-station 映射，补事件审计、旧路径灰化、stale/replan、仿真 gate 和 export disable。视频/截图仍是可选项，不作为核心 gate。

### 6. 最后执行全矩阵验收并更新报告

顺序执行：

```powershell
python -m compileall -q python sim tests
python -m pytest tests/test_scanner_capability.py tests/test_scanner_templates.py tests/test_measurability_chain.py tests/test_export_gate.py -q -p no:cacheprovider
python -m pytest tests/test_stage_kernels.py tests/test_simulation.py tests/test_gui_simulation_controls.py tests/test_studio_view_model.py tests/test_studio_view_panel.py -q -p no:cacheprovider
python -m pytest tests -q -p no:cacheprovider
python -m cmake --build build/skbuild --config Release --target inspect_core
python tools/check_dependency_lock.py
python tools/check_license_evidence.py --release
```

Windows native build must use the repository's documented Python/CMake/Ninja/MSVC environment; CUDA job additionally runs `USE_CUDA=ON` with the target RTX/CUDA matrix. GUI job runs the documented offscreen snapshot command. Every unavailable command must remain listed with its exact error; no skipped environment may be presented as pass.

## Implementation plan

- [ ] 1. 修复 Scanner capability/Measurability/Heatmap/ExportGate 的 C++ 权威契约，补充边界、遮挡策略、圆形 FOV、全量 pose aggregate、完整 fingerprint 和 strict export gate 测试。
      Files: `cpp/include/inspect/ScannerCapability.h`, `cpp/src/ScannerCapability.cpp`, `cpp/src/EffectiveFov.cpp`, `cpp/include/inspect/Measurability.h`, `cpp/src/Measurability.cpp`, `cpp/include/inspect/HeatmapDataset.h`, `cpp/src/HeatmapDataset.cpp`, `cpp/include/inspect/ExportGate.h`, `cpp/src/ExportGate.cpp`, `cpp/bindings/simulation_bindings.cpp`, `tests/test_scanner_capability.py`, `tests/test_measurability_chain.py`, `tests/test_export_gate.py`.
      Verify: `python -m pytest tests/test_scanner_capability.py tests/test_measurability_chain.py tests/test_export_gate.py -q -p no:cacheprovider` and native build/import; approximate/empty-fingerprint/uncalibrated cases must block.

- [ ] 2. 将 schema 2 Scanner template、formal target/sampling 和统一 verdict 接入 CLI/Planner/report/fingerprint，并保持 legacy compatibility mode 显式 fail-closed。
      Files: `python/inspect_studio/scanner_templates.py`, `python/inspect_studio/schema_migrations.py`, `python/inspect_studio/fingerprint.py`, `python/inspect_studio/cli.py`, `python/inspect_studio/report.py`, `python/inspect_studio/replanning.py`, `tests/test_scanner_templates.py`, `tests/test_replan_invalidation.py`, `tests/test_t05_cli.py`，以及必要的 `configs/scanners/*.json`/`configs/sensors.json`。
      Verify: `python -m pytest tests/test_scanner_templates.py tests/test_replan_invalidation.py tests/test_t05_cli.py -q -p no:cacheprovider`; CLI schema 2 run 的 report 必须包含真实 capability digest/classification/heatmap evidence，legacy run 明确标 compatibility/blocked。

- [ ] 3. 使 GPU stage dispatch 诚实并实现可验证的 CPU/GPU 接缝；未实现 semantic CUDA 时返回 `BACKEND_MISMATCH`，不得以 CPU 数字冒充 CUDA。
      Files: `cpp/include/inspect/StageKernels.h`, `cpp/src/StageKernels.cpp`, `cpp/include/inspect/CudaKernelBridge.h`, `cpp/cuda/KernelBridge.cu`, `cpp/CMakeLists.txt`（若存在；当前实际为根 `CMakeLists.txt`）、`CMakeLists.txt`, `tests/test_stage_kernels.py`, `tests/test_t13_cuda_parity.py`。
      Verify: `python -m pytest tests/test_stage_kernels.py tests/test_t13_cuda_parity.py -q -p no:cacheprovider`; CPU-only explicit CUDA must fail structured, CUDA build must either run real stage kernel with stage parity or fail unsupported, never return `backend=cuda` from CPU code.

- [ ] 4. 让 SimulationTimeline 成为 GUI 唯一帧数据源，按 frame 计算 FK/sensor/FOV/coverage/collision/reachability/incidence，修复 frame/station 映射和事件审计。
      Files: `cpp/include/inspect/Simulation.h`, `cpp/src/Simulation.cpp`, `cpp/bindings/simulation_bindings.cpp`, `python/inspect_studio/simulation.py`, `python/inspect_studio/simulation_state.py`, `python/inspect_studio/studio_view_model.py`, `sim/studio_view.py`, `sim/studio_gui.py`, `tests/test_simulation.py`, `tests/test_gui_simulation_controls.py`, `tests/test_studio_view_model.py`, `tests/test_studio_view_panel.py`。
      Verify: `python -m pytest tests/test_simulation.py tests/test_gui_simulation_controls.py tests/test_studio_view_model.py tests/test_studio_view_panel.py -q -p no:cacheprovider` plus offscreen GUI smoke; interpolation frame 的 sensor pose 必须与 FK(q)+external axis 一致，GUI 不得把 frame index 当 station index。

- [ ] 5. 完成跨阶段集成回归、许可证/依赖门禁和审查报告，更新实施证据但保留 strict CCD、完整 CUDA business parity、真实硬件可信度为未验证边界。
      Files: `docs/design/GPU-first-scanner-implementation-plan.md`, `.agents/tasks/gpu-scanner-feature-2026-12-01/IMPLEMENTATION_REVIEW.md`，必要时 `README.md`、`docs/decisions/OPEN-DECISIONS.md`、相关 tests。
      Verify: `python -m pytest tests -q -p no:cacheprovider`, `python -m cmake --build build/skbuild --config Release --target inspect_core`, `python tools/check_dependency_lock.py`, `python tools/check_license_evidence.py --release`；把实际通过/阻断命令写入最终 review，不使用历史通过数。

## Digest

以下是 coder 需要编辑的已读代码块；行号不在本轮伪造，按函数/类签名定位即可。每个 feature 完成后必须只提交其真实修复，不回退工作区已有改动。

- `cpp/src/ScannerCapability.cpp`：`ParseScannerCapability`、`ScannerCapabilityMissingFields`、`IsProductionReady`、`ValidateScannerCapability`、`MakeEffectiveFov` 相关 serialization/digest；覆盖 FOV shape/representation、required fields、calibration readiness、canonical digest。Tests: `tests/test_scanner_capability.py`。Verify: native build + focused pytest。
- `cpp/src/EffectiveFov.cpp`：`MakeEffectiveFov`、`EvaluateFov`；覆盖圆/矩形/profile 的统一 footprint 语义和 profile boundary。Tests: scanner capability/measurability focused tests。
- `cpp/src/Measurability.cpp` 与 `cpp/include/inspect/Measurability.h`：`EvaluateMeasurability`、`EvaluateMeasurabilityBatch`、`MeasurabilityBatchResult`、`MeasurabilityPolicy`；覆盖 capability occlusion、projector shape、resolution/evidence、pose aggregate 和 fail-closed validation。Tests: `tests/test_measurability_chain.py`。
- `cpp/src/HeatmapDataset.cpp` 与 header：`FromBatch`、`Validate`、`ToJson`/`Digest`；覆盖 index-parallel arrays、finite values、classification/reason/evidence/coverage count。Tests: heatmap section in `tests/test_measurability_chain.py`。
- `cpp/src/ExportGate.cpp` 与 header：`PlanInputFingerprint::Validate`、`EvaluateExportGate`；覆盖 missing digest、stale comparison、strict simulation/CCD/calibration/parity gate。Tests: `tests/test_export_gate.py` and CLI require-exportable tests。
- `cpp/bindings/simulation_bindings.cpp`：`SimulationTimeline` pybind property declarations；删除重复 `total_time_s` registration，保持 Python wire name compatibility。Tests: extension import smoke and `tests/test_simulation.py`。
- `python/inspect_studio/scanner_templates.py` / `schema_migrations.py`：`kernel_capability`、`validate_template`、`save/import/export`；required field result must match C++ authority and compatibility status must survive. Tests: `tests/test_scanner_templates.py`。
- `python/inspect_studio/cli.py`：`_plan_core`、`_command_run`、payload/provenance assembly；must load capability/target snapshot and pass the same result to report/gate. Tests: `tests/test_t05_cli.py`。
- `python/inspect_studio/report.py`：`coverage_section`、`_simulation_section`、`_plan_gate_section`、`build_report`；single-source classification/evidence and status/gate consistency. Tests: CLI/report tests and final artifact comparison。
- `cpp/src/StageKernels.cpp` / `cpp/cuda/KernelBridge.cu` / `CMakeLists.txt`：`RunStage` dispatch and CUDA bridge; either real semantic stage implementation or explicit unsupported error, never mislabeled CPU. Tests: `tests/test_stage_kernels.py`, `tests/test_t13_cuda_parity.py`.
- `cpp/src/Simulation.cpp` / header and `python/inspect_studio/simulation.py`：`BuildSimulationTimeline`/`ValidateSimulationTimeline` and wrapper; per-frame FK/evidence, structural validation, fingerprint requirement. Tests: `tests/test_simulation.py`。
- `sim/studio_view.py` / `studio_view_model.py` / `studio_gui.py`：`_sync_simulation_pose`、`_dispatch_simulation`、timeline installation/render path；frame cursor and audit events must use immutable timeline data. Tests: GUI panel/view model tests and documented offscreen snapshot。
- `.agents/tasks/gpu-scanner-feature-2026-12-01/IMPLEMENTATION_REVIEW.md`：final review report, not source; must list confirmed bugs, fixes, files, commands/results, remaining strict-CCD/CUDA/hardware boundaries.

本文件是供后续 coder 执行的审查/整改计划；本轮仅完成阅读、审查与计划写入，未修改源代码。