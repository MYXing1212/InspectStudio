# ADR-001: 工件侧转台采用显式 opt-in 配置与 Python 分片编排

## Status

Accepted (2026-11-29)

## Background

用户把此前冻结为分阶段项的"工件侧转台"晋级为当前开发范围。现有实现只支持"轴载机械臂"：
`KinematicChain::applyExternalAxes`（`cpp/src/KinematicChain.cpp:417-439`）把 Rz/Tx 层叠在传感器位姿上；
`Planner::StationIkTarget`（`cpp/src/Planner.cpp:678-684`）用 `sensorPose * A^-1` 反解。工件侧轴的
运动学方向恰好相反，必须变换目标点与工件遮挡网格，而不是变换传感器。

同时存在不可破坏的冻结契约：`tests/test_t04_external_axis.py:88-112` 的 SHA256、:398-413 的
`carried_object=true` 必抛 `CONFIG_INVALID`、`tests/data/golden_trajectory.json` 的逐字段比对，
以及 `CoverageEvaluator::evaluate` / `TrackerVisibilityChecker::filterCandidates` / `Planner::plan`
三个冻结签名（`CoverageEvaluator.h:208-217`、`TrackerVisibilityChecker.h:82-91`、`Planner.h:313-315`）。

## Decision

1. **配置 opt-in**：在 `ExternalAxisSpec`（`Scene.h:93-105`）新增 `mountPose` / `hasMountPose` /
   `objectMount`。`carried_object=true` 且无 mount 时保持原 fail-loud 文案与错误细节；
   仅在 mount 显式存在时进入工件侧路径。不把新字段写进任何 `ToJson`。
2. **变换链**：`T_world_obj(v) = Π_i [T_WP_i · M_i(v_i) · T_WP_i^{-1}] · T_obj_mount`，
   零位为恒等（工件按零位在世界系建模）。与文献变位器链 `T_WP·R(θ)·T_PT0·T_TObj` 等价。
3. **编排位置**：工件轴**不加入** `KinematicChain`；由新模块 `object_axis_plan.py` 在 Python 侧
   按轴网格分片，每片用 `TransformSceneWorkpiece` / `TransformDetectionTargets` 生成新场景与目标，
   调用现有 `evaluate` / `plan`，最后合并覆盖报告与轨迹。Planner 内部 `axisValues.empty()` 早返回
   分支（`Planner.cpp:680,689,1032`）原样复用。
4. **障碍物与球笼标志点不变换**：障碍物为工作单元固定物；标志点装在扫描器上
   （`TrackerVisibilityChecker.cpp:218-227`），只通过每片新场景的遮挡查询间接受影响。

## Consequences

正面：
- 冻结签名与所有 `ToJson` 键零改动，默认路径逐字节不变，523 测试无需改写。
- 每片就是已验证过的 axis-free 轨迹，不引入新的规划器分支，沉默逻辑错误面最小。
- 工件轴值复用 `Waypoint.external_axis_values` 已有字段（`Trajectory.h:71,87`），JSON 形状稳定。

负面：
- 覆盖评估调用次数变为 O(轴网格点数)，成本随网格线性增长；由 `grid_step`/`grid_max` 显式约束。
- 覆盖报告合并规则（并集 + best-of + provenance 单源）是一套新约定，需要定向测试守护。
- v1 拒绝机械臂侧与工件侧轴混用，能力上有限制。

## Related ADRs

ADR-002（CUDA kernel 采用自研元素级判定与构建期工具链）
