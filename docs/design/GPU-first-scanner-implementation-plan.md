# GPU-first Scanner 实施计划与交付证据

> 依据：`.agents/tasks/gpu-scanner-feature-2026-12-01/GPU_FIRST_SCANNER_DESIGN.md`（冻结候选）。
> 本文是该设计的**实施对照表**：每一条交付物指向代码位置与测试证据，未完成项单独列出并说明为什么不能宣称完成。
> 基线：实施前 **1107 passed / 6 skipped**；当前 **1284 passed / 6 skipped**（6 skip 为 CPU-only 构建下的 CUDA 对拍用例）。

## 1. 阶段状态

| 阶段 | 范围 | 状态 | 主要产物 | 证据 |
|---|---|---|---|---|
| 0 | 可信基线（clean CPU build、golden hash、错误码契约） | 完成 | `build/skbuild`、`scripts/build_core.sh`、`docs/decisions/OPEN-DECISIONS.md` | 全量回归绿灯；`tests/test_t02_contract.py` |
| 1 | Scanner capability / template / target spec | 完成 | `cpp/{include,src}/ScannerCapability.*`、`EffectiveFov.*`、`python/inspect_studio/{scanner_templates,schema_migrations,target_spec}.py` | `test_scanner_capability.py`(29)、`test_scanner_templates.py`(42) |
| 2 | 统一可检测性与热图 | 完成 | `cpp/{include,src}/Measurability.*`、`HeatmapDataset.*`、`DetectionTarget.*` | `test_measurability_chain.py`(23) |
| 3 | 规划失效 / 重规划 / 导出闸门 | 完成 | `cpp/{include,src}/ExportGate.*`、`python/inspect_studio/{fingerprint,replanning}.py`、`report.py`、`cli.py --require-exportable` | `test_export_gate.py`(14)、`test_replan_invalidation.py`(42)、`test_t05_cli.py` |
| 4 | GPU stage kernels 与 parity | **部分**：CPU 契约完整，CUDA 实现未落地 | `cpp/{include,src}/StageKernels.*`、`bindings/stage_bindings.cpp` | `test_stage_kernels.py`(21) |
| 5 | timeline 仿真与 GUI | 完成（无头 + GUI） | `cpp/{include,src}/Simulation.*`、`python/inspect_studio/{simulation,simulation_state,studio_view_model}.py`、`sim/studio_view.py` | `test_simulation.py`(29)、`test_gui_simulation_controls.py`、`test_studio_view_model.py`(21)、`test_studio_view_panel.py`(13) |
| 6 | 严格 CCD / 发布证据 | **未完成** | 仅文档与门禁记录 | 见 §4 |

## 2. 模块对照

### 2.1 C++ 内核

| 设计条目 | 文件 | 说明 |
|---|---|---|
| §5 Scanner capability | `ScannerCapability.{h,cpp}`、`EffectiveFov.{h,cpp}` | 矩形/圆形 FOV、WD/DOF/倾角/遮挡/分辨率、profile 插值、digest |
| §6 判据链 | `Measurability.{h,cpp}` | 64-bit reason mask（bit0..22 冻结）、主因按 §6.2 顺序、三级分类、`ThresholdEvidence` |
| §6 热图 | `HeatmapDataset.{h,cpp}` | 逐点质量/分类/证据，schema 1.0 |
| §7 指纹与门禁 | `ExportGate.{h,cpp}` | `PlanInputFingerprint`、`ExportGateInput/Decision`，判定顺序固定 |
| §8 时间轴 | `Simulation.{h,cpp}` | 固定采样端点、`time_basis=complete|normalized`、`Digest()` 走 canonical JSON |
| §9 分层 kernel | `StageKernels.{h,cpp}` | SoA 64K 分块、固定顺序归约、预算/OOM/超时 fail-closed、CPU fallback、`CompareStages` |

### 2.2 Python 层

| 设计条目 | 文件 | 说明 |
|---|---|---|
| §7.1 指纹 | `fingerprint.py` | 8 域 digest、`cache_key`、`plan_version_for()`；唯一实现（旧 `plan_fingerprint.py` 已删除） |
| §7.3 状态机 | `replanning.py` | `ReplanController`、audit 事件、`export_gate_input()`、`kernel_export_decision()` |
| §7.6 报告 | `report.py` | `coverage` / `simulation` / `export_gate` / `plan` / `fingerprint` 单一来源；`coverage.json` 与 `report["coverage"]` 逐字节一致 |
| §8.3 播放状态 | `simulation_state.py` | 唯一 `SimulationState`（`simulation.py` 改为 re-export，消除两份 `cursor` 语义） |
| §10.6 view model | `studio_view_model.py` | 十一字段 + banner + `export_enabled` + `hud()` 轻量切片 |
| GUI | `sim/studio_view.py`、`sim/studio_gui.py` | 状态横幅、导出按钮门禁灰化、仿真 tab、`station_index` 绝对跳站、`snapshot()["view_model"]` |

### 2.3 契约版本

| 契约 | 版本 | 位置 |
|---|---|---|
| Scanner capability schema | 2.0（0.1 可迁移） | `ScannerCapability.h` |
| Heatmap dataset | 1.0 | `HeatmapDataset.h` |
| 指纹 | 1.0 | `fingerprint.py::FINGERPRINT_SCHEMA_VERSION` |
| View model | 1.1 | `studio_view_model.py::STUDIO_VIEW_SCHEMA_VERSION`（1.1 增 `diagnostic`） |
| 黄金轨迹 contract | 13 → 17 键，hash `5f342cfa…` | `tests/test_t02_contract.py`、`docs/decisions/OPEN-DECISIONS.md` |

## 3. 验收命令

```bash
# 内核（沙箱拦截 cl.exe 时的等效路径，见 OPEN-DECISIONS）
python -m cmake --build build/skbuild --config Release --target inspect_core
cp build/skbuild/Release/inspect_core.cp313-win_amd64.pyd \
   "$(python -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')"

# 全量回归（必须带 PYTHONPATH=，否则会命中另一套无 open3d 的 Python）
PYTHONPATH= python -m pytest tests -q -p no:cacheprovider

# 单阶段
PYTHONPATH= python -m pytest tests/test_stage_kernels.py tests/test_simulation.py -q
PYTHONPATH= python -m pytest tests/test_studio_view_model.py tests/test_studio_view_panel.py -q

# 许可证/依赖门禁
python tools/check_license_evidence.py --release   # 当前应为 RELEASE BLOCKED
python tools/check_dependency_lock.py

# GUI 离屏验收（需要桌面会话）
INSPECT_STUDIO_SNAPSHOT=results/gpu_scanner/studio.png \
INSPECT_STUDIO_SNAPSHOT_DELAY=1.2 \
python -m inspect_studio run --studio --out results/gpu_scanner/studio
```

## 4. 明确未完成（不得当成已完成）

| 项目 | 当前事实 | 解锁条件 |
|---|---|---|
| **严格 swept CCD** | `CollisionChecker::querySwept` 是"端点球扫掠 + 中轨迹 + 弧高补偿"的**预筛**；规划器随后用 `kPrecise` 离散复核。轨迹级 `proof_status` 恒为 `approximate`/`partial`，`strict_ccd=false` | 需先按 §14.7 决策实现方式（自研凸体 CCD vs 许可证可接受库），再用 property/fuzz 证明"无漏检"；在此之前改名为 `complete` 会让全部导出证据失效 |
| **CUDA 业务 parity** | 本机 `USE_CUDA=OFF`，`stage_cuda_available()` 为 false；`--backend cuda` 走 `BACKEND_MISMATCH` 并结构化降级 | 真实 RTX job（sm_89）上跑 primitive/stage/business 三级 parity，含 OOM/超时/fallback；未通过前不开放生产 GPU 导出 |
| **GUI 展示三段分类** | 内核重编后 `classification.class_counts` 已产出且报告 `available=true`；GUI 仍保守显示 0 并保留 `classification_available=false` 的旧语义 | 需要把内核分类数值纳入 GUI 展示契约和黄金基准，不能在 Python 侧按 quality 阈值推算 |
| **GUI 直接导出产物** | 导出按钮按门禁灰化，点击只写审计与状态提示；产物由 CLI `--out` / `--require-exportable` 写出 | GUI 没有 fingerprint/标定/CUDA parity 的构建上下文，自行写盘会绕过 fail-closed；需要把 report 构建下沉成可调用服务后再接 |
| **完整碰撞实体范围 / 自碰撞** | 自碰撞 opt-in 且默认关闭；关闭期间 `robot_self_collision` 写入 `unmodeled_entities` | 需确认的连杆包络与工装 CAD；属于发布门禁决策（§14.6） |
| **真实标定可信度** | 所有 threshold evidence 的 `confidence < 1` 表示仿真假设 | 真实标定数据与硬件 schema smoke |

## 5. 本轮增补的硬约束（实现时确立）

1. **回放不是仿真结论**：GUI 播放只移动游标，`PlanState` 不会进入 `SIM_PASSED`；导出保持 `SIM_NOT_PASSED`。
2. **唯一播放状态**：`inspect_studio.simulation.SimulationState` 只是 `simulation_state.SimulationState` 的 re-export，禁止再出现第二份 `cursor` 语义。
3. **单一 coverage 来源**：`report["coverage"]` 与 `coverage.json` 逐字节一致，不允许报告层再算一遍。
4. **归一化时间轴必须自报**：没有运动学时序时时间轴是 `[0,1]`，面板与 view model 都显式标注 `normalized`。
5. **原生依赖进台账**：Eigen（MPL-2.0，黄灯，`EIGEN_MPL2_ONLY`）、nlohmann（MIT）、pybind11（BSD-3-Clause）已补登 `docs/许可证审查记录.md` 与 `docs/license-evidence.json → native_dependencies`。

## 6. 用户决策 B + C（2026-12-02 晚）

| 决策 | 落地 | 证据 |
|---|---|---|
| B：修 planner 访问完整报告站点 | `Planner::SelectStations` 对零增益报告站点做 certificate replay；`Selection::certificateStationsAppended` + `coverage_certificate_stations_appended` 警告；正增益拒绝不被修复 | `cpp/src/Planner.cpp`、`tests/test_t04_planner.py` 两个新用例 |
| C：GUI 诊断模式 | CLI 预构造 `plan_diagnostic`；view model 1.1 红横幅 + `PLAN_INFEASIBLE` 关门；退出码 3 不变 | `python/inspect_studio/cli.py`、`studio_view_model.py`、`tests/test_cli_diagnostic_mode.py`、`tests/test_studio_view_model.py` |
