# 工件侧转台 / CUDA kernel 详细设计规格 v1.0

> 作者：高见远（首席架构师）｜日期：2026-11-29｜基线：HEAD `695f252`，全量 523 passed
> 性质：**规格即契约**。后端专家按本文件逐条实施；代码不在本文件内。
> 中文文案约束：不使用 emoji 作为功能图标；不使用紫色到粉色渐变方案；不写空洞占位文案。

---

## 0. RoleVerdict

```
verdict: pass

blocking:
  - 违反项: --verify-cuda 的对拍样本 KernelParams 长度不一致，kernel 注册后对拍永远跑不起来
    证据: python/inspect_studio/scenario.py:927-932 points=2/normals=2/primary=3；
          cpp/include/inspect/ComputeBackend.h:49-53 IsConsistent() 要求 primary.size()==points.size()；
          cpp/src/ComputeBackend.cpp:20-27 不一致即抛 CONFIG_INVALID；:161-164 被 catch 后 ran=false
    期望: 后端专家必须把 probe primary 改为 2 项并补 thresholds=[0.6]，否则 B 部分验收不成立

advisory:
  - 建议项: 混合轴配置（同时启用工件侧与机械臂侧外部轴）在 v1 直接拒绝
    理由: 两类轴的 IK 分叉相反（Planner.cpp:681-683 vs 本文档 A4），混用会产生静默几何错误
  - 建议项: test_t02_contract.py:273-277 的 "cuda.run 必抛" 断言需加 kernel_registered 条件
    理由: CUDA 构建下该断言会从绿变红；CPU-only 默认构建不受影响
  - 建议项: UI/GUI 与四条渲染硬约束本任务不触碰
    理由: 设计只落在 cpp 内核 / Python CLI / CMake / 文档，sim/ 零改动

evidence:
  - artifact_ref: cpp/include/inspect/Scene.h:93-105,125-158
    说明: ExternalAxisSpec 无 mount 字段；Scene 是冻结数据契约
  - artifact_ref: cpp/src/Planner.cpp:638-670
    说明: carriedObject=true 的 fail-loud 是唯一 C++ 拒绝点，必须原样保留
  - artifact_ref: tests/test_t04_external_axis.py:88-112,226-261,398-413
    说明: SHA256 / 剥键 / fail-loud 三重冻结
  - artifact_ref: cpp/src/ComputeBackend.cpp:19-71,83-166
    说明: CPU 元素级判定与 CUDA 对拍框架已就位，只差 kernel 实体
  - artifact_ref: CMakeLists.txt:72-86
    说明: 只有 check_language/enable_language，无架构/工具包/链接/.cu
```

---

## 1. 冻结边界与范围

### 1.1 绝对不可变（改动即 golden 红）

| 项 | 位置 | 约束 |
|---|---|---|
| 默认轨迹 SHA256 | `tests/test_t04_external_axis.py:88-112` | `CURRENT_SHA256` 逐字节；剥键后 `P0C_STRIPPED_SHA256` |
| L3 重复钉住 | `tests/test_t04_l3_fallback_contract.py:83-104` | 同上 |
| 结构化 golden | `tests/data/golden_trajectory.json`；`tests/test_t04_planner.py:1256-1280` | 除 `collision_query_count`/`ik_solve_count` 外逐字段相等 |
| 查询次数 | `tests/test_t04_verdict_contract.py:128-129,170-186` | `GOLDEN_QUERY_COUNT=1`、`GOLDEN_BY_MODE=[0,0,1]` |
| Waypoint JSON | `cpp/include/inspect/Trajectory.h:73-88` | 不得新增/删除键；`external_axis_values` 恒在且默认 `[]` |
| CoverageReport JSON | `cpp/include/inspect/CoverageEvaluator.h:70-103` | 不得新增/删除键；`dispatch` 内容也被 golden 比对 |
| CPU kernel golden | `tests/test_t02_contract.py:237-246` | flags `[1,1,0]`、values `[0.1,0.5,0.9]`、details `kernel=coverage_sample` |
| 工件轴拒绝 | `tests/test_t04_external_axis.py:398-413`；`tests/test_t12_capability_integration.py:206-208` | 无 mount 的 `carried_object=true` 必须继续抛错、错误细节不变 |
| 冻结签名 | `CoverageEvaluator.h:208-217`、`TrackerVisibilityChecker.h:82-91`、`Planner.h:313-315` | 一个参数都不改 |
| 双运动学约定 | 内核 `KinematicChain.cpp:288` vs GUI `sim/robot_kinematics.py` | 内核 `R(q)@T_origin`，GUI `T_parent@origin@R(axis,q)`；不得混用 |
| 四条渲染硬约束 | GUI（DPG 脏标志 / 黑帧回退 / CPU 光栅化深度 / 哑光材质） | 本任务零触碰，`sim/` 不改 |

### 1.2 本次不做（out-of-scope）

- 不改 `sim/` 任何文件；不碰 GUI 渲染。
- 不改 `KinematicChain` 的 6 轴 FK/IK、`AccumulateFrames`（cpp:267-297）或 DH/URDF 解析。
- 不把外部轴角加入 `q`（`Trajectory.h:68-71` 的语义保持）。
- 不复用 `3DScanner/CUDA/*.cu`（台账 BLOCK-1，`docs/许可证审查记录.md:111`）；三个 kernel 全部自研。
- 不把 nvcc / cudart 二进制打进 wheel；不新增运行期第三方 Python 依赖。
- 不做 GPU 几何求交；第一版 kernel 只做元素级标量判定。
- 不实现 GUI 上的转台可视化与交互。

---

# A. 工件侧转台（T_world_object）

## A0. 数据契约变更表

| 结构 | 文件:行 | 变更 | golden 影响 |
|---|---|---|---|
| `ExternalAxisSpec` | `cpp/include/inspect/Scene.h:93-105` | **新增 3 字段**：`Isometry3d mountPose`（T_WP）、`bool hasMountPose=false`、`Isometry3d objectMount=Identity`（T_obj_mount）；`Validate()` 仅在新字段参与时追加有限性检查 | 无：`KinematicChain::ToJson()`（`cpp/src/KinematicChain.cpp:441-459`）只写 5 键，**不得**把新字段写进去 |
| `Scene` | `cpp/include/inspect/Scene.h:125-158` | **零改动**；`scene.axes` 元素类型不变，自动获得新字段 | 无 |
| `Waypoint::externalAxisValues` | `cpp/include/inspect/Trajectory.h:71,87` | **复用**，不新增字段；工件轴的分片角写进这个已有数组 | 无：默认路径仍写 `[]` |
| `CoverageReport` | `cpp/include/inspect/CoverageEvaluator.h:31-103` | **零结构改动**；分片报告合并时只改现有字段的值 | 无：默认路径不进入合并分支 |
| `robot.json` 元素 schema | `configs/robot.json:134-142` | 新增 3 个**可选**键：`mount_pose`、`object_mount`、`grid_step`、`grid_max`；现有 7 键不变 | 无：`external_axes` 默认 `[]`（:91） |
| `KinematicChain::ToJson()` | `cpp/src/KinematicChain.cpp:441-459` | **禁止改动** | 无 |

**为什么加在 `ExternalAxisSpec` 而不是 `Scene`**：`Scene` 是 Python↔C++ 冻结数据契约（`Scene.h:125-126` 明写 "must not change these fields"），且 `build_scenario`（`scenario.py:837-845`）与 `build_kinematics`（:261-263）都从同一个 `_external_axes()` 列表取值——把 mount 语义挂在轴自身上，两个消费者一次同时获得，无需碰 `Scene` 布局。这是改动面最小的路径。

## A1. 显式 opt-in 配置格式与门控

### A1.1 配置样例

```json
"external_axes": [
  {
    "id": "table_rotary",
    "kind": "rotational",
    "limit_min": 0.0,
    "limit_max": 6.283185307179586,
    "limit_unit": "rad",
    "enabled": true,
    "carried_object": true,
    "mount_pose": {
      "position_mm": [320.0, -130.0, 40.0],
      "orientation_wxyz": [1.0, 0.0, 0.0, 0.0]
    },
    "object_mount": {
      "position_mm": [0.0, 0.0, 0.0],
      "orientation_wxyz": [1.0, 0.0, 0.0, 0.0]
    },
    "grid_step": 0.5235987755982988,
    "grid_max": 64
  }
]
```

- `mount_pose` 与 `grid_step` 是工件侧路径的**必需** opt-in 键；`object_mount` 可省略（默认 Identity）。
- 四元数用 **w-first** `[w,x,y,z]`，与 `cpp/bindings/bindings.cpp:424-433` 的 `core.Pose.orientation` 约定一致，不与 JSON 的 quat-last 混淆。
- `grid_step` 单位随 `kind`：rotational=rad，linear=mm；与 `PlannerSettings::ExternalAxisStep`（`cpp/src/Planner.cpp:633-636`）同语义但不复用（那条路径不经 CLI 配置）。

### A1.2 门控真值表（必须逐条实现）

| carried_object | has_mount_pose | 结果 |
|---|---|---|
| false | 任意 | 走现有机械臂侧路径，逐字节不变 |
| true | false（含键缺失、null、非有限值） | **原样 fail-loud**：Python `ConfigError("carried_object=true is not supported...")` 与 C++ `CONFIG_INVALID`（`supported=false`）保持现有文案与 details |
| true | true | 进入 A4 的分片编排路径 |
| true | true 且同时有机械臂侧 enabled 轴 | `CONFIG_INVALID`，新字段 `{"field":"robot.external_axes","reason":"mixed_carriage"}`（v1 拒绝混用） |

**实现位置**：`python/inspect_studio/scenario.py:151-228 _external_axes()`。把 :213-226 的无条件抛错改为"仅当无 mount 时抛同样错误"；有 mount 时填 `axis.mount_pose/axis.has_mount_pose/axis.object_mount` 并额外记录 `grid_step/grid_max` 到一个 Python 侧轻量数据对象（见 A3.7），不要把 grid 参数塞进 C++ `ExternalAxisSpec`（避免污染冻结元素 schema）。

**C++ 侧 `ValidateExternalAxes()`（`cpp/src/Planner.cpp:638-670`）一个字都不改**：工件轴不进入 `chain_`（见 A3.1），所以该函数看不到它们，:659-668 的 fail-loud 对直接构造 C++ 轴的调用方（`test_t04_external_axis.py:398-413`）继续生效。

## A2. T_world_object(θ) 完整代数与零位约定

### A2.1 单轴

文献《扫描几何约束下的机器人-变位器协同扫描规划方法》（计测技术）给出的变位器侧链：

```
T_WObj(θ) = T_WP · R(θ) · T_PT0 · T_TObj
```

本项目工件网格与检测点**按零位在世界系建模**（`scenario.py:825-834` 的 box 中心是世界坐标；`DetectionTarget.h:22-23` 明写 world/base coordinates），因此 `T_PT0 · T_TObj = T_WP^{-1} · T_obj_mount`。本规格采用等价且零位自动为恒等的形式：

```
T_world_obj(θ) = T_WP · Rz(θ) · T_WP^{-1} · T_obj_mount        （kind=rotational, 值单位 rad）
T_world_obj(s) = T_WP · Tx(s) · T_WP^{-1} · T_obj_mount        （kind=linear,    值单位 mm）
```

- `T_WP = mountPose.ToIsometry()`（`Types.h:224-231`）；`T_obj_mount = objectMount.ToIsometry()`，默认 Identity。
- **零位约定**：`T_world_obj(0) = T_obj_mount`；默认 `object_mount=I` 时 `T_world_obj(0)=I`，即"轴值 0 = 出厂世界系工件位姿"。这与 `applyExternalAxes`（`KinematicChain.cpp:417-439`，零位=世界原点）的语义一脉相承：本设计只是把旋转中心从世界原点推广到 `T_WP`，并把"载物"从末端翻转到工件。
- 法向变换用 `T.linear() * n` 再归一化（`Isometry3d` 线性部分是正交阵，归一化是保险）。

### A2.2 多轴（ declaration order，与 `applyExternalAxes:422-436` 一致）

```
T_world_obj(v) = Π_{i=0..N-1} [ T_WP_i · M_i(v_i) · T_WP_i^{-1} ] · T_obj_mount
```

轴 0 先作用、遍历顺序来自配置数组下标，无哈希迭代；`v_i` 用 `detail::Clamp(v_i, limitMin, limitMax)`（`KinematicChain.cpp:426-427`）后再代入——**与现有 `applyExternalAxes` 使用同一个 clamp 语义**。

### A2.3 与内核运动学约定的边界

- 本变换**只作用于工件侧几何**，绝不进入 `KinematicChain::AccumulateFrames`（`cpp/src/KinematicChain.cpp:267-297`）。机械臂 6 轴仍为 `R(q)@T_origin`。
- GUI `sim/robot_kinematics.py` 的标准 URDF `T_parent@origin@R(axis,q)` 不受影响；`mount_pose` 不喂给 GUI。

## A3. 注入点清单（逐点：文件:函数 → 改什么）

| # | 注入点 | 文件:函数 | 本方案的处置 |
|---|---|---|---|
| 1 | 轴配置解析 + opt-in 门 | `python/inspect_studio/scenario.py:151-228 _external_axes()` | 改 :213-226 条件；新增 mount/grid 解析；无 mount 时原文案照抛 |
| 2 | 机械臂链装配 | `python/inspect_studio/scenario.py:231-263 build_kinematics()` | 改 :261-262：只把 `carried_object=false` 的轴 `add_external_axis()`；工件轴不进链，规划器走 `axisValues.empty()` 早返回（`Planner.cpp:680,689`）——**IK/传感器位姿无需改一行** |
| 3 | Scene 装配 | `python/inspect_studio/scenario.py:837-845 build_scenario()` | **不改**：`scene.axes = _external_axes(...)` 照旧写入全部轴（含工件轴），作为 provenance |
| 4 | targets 采样点 | `cpp/src/CoverageEvaluator.cpp:34-51 FlattenTargets()` | **不改函数**；由新增 C++ helper `TransformDetectionTargets` 在 Python 分片前生成 `targets_k`，只改 `samples.positions` 与 `samples.normals`，保留 ids/weights/order/kind/tolerance（`DetectionTarget.h:24-55`） |
| 5 | 工件遮挡网格 | `cpp/include/inspect/CoverageEvaluator.h:141-199 RayHitSurface / SegmentBlocked` | **不改函数**；由新增 `TransformSceneWorkpiece` 生成 `scene_k`，只变换 `scene.workpiece.vertices/normals`；`RayHitSurface`（cpp:153-155）与 `SegmentBlocked`（h:194）自然读到新顶点 |
| 6 | 球笼标志点遮挡 | `cpp/src/TrackerVisibilityChecker.cpp:204-268 isPoseVisible()` | **不改函数**：标志点仍在扫描器上（:218-227 原文成立）；但每分片用 `scene_k` 重跑 `filter_candidates_detailed`，使 :253 的 `SegmentBlocked(origin, marker, scene_k, margin)` 看到旋转后的工件 |
| 7 | 障碍物 | `python/inspect_studio/scenario.py:835 _obstacles()` → `Scene.obstacles` | **明确不变换**：障碍物是工作单元固定物（安全围栏/立柱）。`TransformSceneWorkpiece` 必须逐字节复制 `obstacles`；若将来要把夹具也装到转台上，另立 `carried_obstacle_ids` 字段，v1 不做 |
| 8 | 碰撞 checker | `python/inspect_studio/cli.py:857-866`（`CollisionChecker::FromConfig`） | 每分片用 `core.CollisionChecker.from_config(scene_k, robot_json)` 重建；`link_radii`/`safety_margin`/`mode` 与 `_plan_core` 现逻辑逐字一致，不新增构造路径 |
| 9 | Planner 的 IK/传感器位姿分叉 | `cpp/src/Planner.cpp:678-693 StationIkTarget / SensorPoseFor`；:1021-1040 QueryConfiguration | **不改**：工件轴不进 `chain_`，`axisValues` 恒空 → 走 :680/:689/:1032 的早返回；传感器真的不动，工件在 `scene_k` 里动。这是对"双运动学约定"最安全的处理 |
| 10 | 轨迹轴值 | `cpp/include/inspect/Trajectory.h:71,87`；`cpp/bindings/bindings.cpp:1465` | 复用已有可写字段：每分片 plan 完成后 `for wp in traj_k.waypoints: wp.external_axis_values = list(theta_k)`；JSON 键不变 |
| 11 | 新增刚性代数 helper | 新建 `cpp/include/inspect/WorkpieceAxisTransform.h` / `cpp/src/WorkpieceAxisTransform.cpp` | 3 个自由函数（A3.6），单一职责，每文件 < 300 行 |
| 12 | pybind11 暴露 helper | `cpp/bindings/bindings.cpp`（新增 3 行，位置紧邻 :1297 `apply_external_axes`） | 只加绑定，不改任何已有绑定签名 |
| 13 | CMake 增源文件 | `CMakeLists.txt:36-48 pybind11_add_module` | 在源文件列表追加 `cpp/src/WorkpieceAxisTransform.cpp` 一行（与 USE_CUDA 无关，OFF 构建也编） |

### A3.6 新增 C++ helper（唯一新增的 C++ API，不动冻结签名）

```cpp
// cpp/include/inspect/WorkpieceAxisTransform.h
namespace inspect_studio {
bool CarriesWorkpiece(const ExternalAxisSpec& axis) noexcept;  // carriedObject && enabled && hasMountPose

Isometry3d WorkpieceObjectTransform(const ExternalAxisSpecVec& axes,
                                    const DoubleVec& values);  // A2.2 公式；长度不符抛 CONFIG_INVALID

Mesh TransformMesh(const Mesh& mesh, const Isometry3d& transform);         // 顶点+法向，三角索引/id 原样
Scene TransformSceneWorkpiece(const Scene& scene, const Isometry3d& t);   // 只转 workpiece；其余逐字段复制

std::vector<DetectionTarget> TransformDetectionTargets(
    const std::vector<DetectionTarget>& targets, const Isometry3d& t);
}
```

- `TransformSceneWorkpiece` 必须保持 `activeFidelity`、`visibilityQuality`、`robot`、`obstacles`、`ballCageMarkers`、`cameras`、`trackerExtrinsic`、`axes` 原值（逐一赋值，不用默认构造后只填一部分）。
- `WorkpieceObjectTransform` 不读 `grid_step`，只算位姿；网格步长由 Python 侧负责。

### A3.7 Python 分片编排（新增模块，不塞进 cli.py）

新建 `python/inspect_studio/object_axis_plan.py`（单一职责，< 300 行），导出：

```python
def has_object_axes(scene) -> bool
def axis_grid(axes_meta) -> List[List[float]]      # 闭区间网格，axis0 最慢，与 Planner.cpp:779-818 同序
def merge_coverage(reports, targets) -> Any        # A4.2 规则
def merge_trajectories(segments, coverage) -> Any  # A4.3 规则
def plan_object_axes(ctx) -> Dict[str, Any]        # A4.1 主流程
```

`cli.py:811-857 _plan_core()` 只加一个早分支：

```python
if has_object_axes(scenario.scene):
    return plan_object_axes(locals_based_ctx)   # 其余返回结构与现有 _plan_core 完全一致
# 以下原有代码逐字不动
```

`_command_run`（:1001-1045）与 `_replan_payload`（:912-930）都经 `_plan_core`，因此 CLI 与 GUI 重规划两条路自动一致；默认 `external_axes: []` 时 `has_object_axes()` 为 false，分支不进入。

## A4. 覆盖率从 per-pose 到 per-(pose, axisValue) 的最小方案

### A4.1 分片主流程（轴离散网格 × 每片独立评估 × 分段轨迹）

对 `axis_grid()` 生成的每个 θ_k（多轴为笛卡尔积，遍历顺序 axis0 最慢，与 `Planner.cpp:779-818` 完全同构）：

1. `T_k = core.workpiece_object_transform(scene.axes, θ_k)`
2. `scene_k = core.transform_scene_workpiece(scene, T_k)`；`targets_k = core.transform_detection_targets(targets, T_k)`
3. `filter_k = checker_k.filter_candidates_detailed(scene_k, ...)`（用同一个 `core.make_tracker_visibility_checker_with_profile(..., "cpu")`，见 A5 注）；得 `visible_poses_k`
4. `coverage_k = evaluator.evaluate(targets_k, visible_poses_k, sensor, scene_k, fp)` —— **冻结签名零改动**
5. `planner_k`：`setKinematics(chain_without_object_axes)` + `setCoverageReport(coverage_k)` + `setCollisionChecker(CollisionChecker::FromConfig(scene_k, robot_json))`；`plan(targets_k, visible_poses_k, scene_k, policy)` —— **冻结签名零改动**
6. 给 `trajectory_k` 每个 waypoint 写 `external_axis_values = θ_k`（复用已有字段）
7. 收集 `(scene_k, targets_k, filter_k, coverage_k, trajectory_k, θ_k)`

**性质**：每个分片内部就是一条已验证过的 axis-free 轨迹（走 `Planner.cpp:758-763` 的 verbatim 分支），因此不需要给 `Planner` 增加任何"工件轴"分支；轴值只作为分片标签出现在 waypoint 已有字段里。

### A4.2 覆盖报告合并规则（确定性，不新增 JSON 键）

按 `target index → sample index` 的 `FlattenTargets`（`CoverageEvaluator.cpp:34-51`）顺序索引 j：

| 字段 | 合并规则 |
|---|---|
| `perPointCovered[j]` | `OR_k coverage_k[j]`（跨分片并集） |
| `perPointBestQuality[j]` | `max_k quality_k[j]`；并列取最小 k |
| `perPointBestSigmaMm[j]` | 取上述 argmax 分片的 sigma（并列取最小 k） |
| `perPointWorstFailure[j]` | 若任一覆盖该点的分片存在：这些分片 failure 的**最小**值（best achieved 对应的残差）；否则全部分片 failure 的**最大**值 |
| `perTargetCoverage` / `globalCoverage` | 由合并后的 `perPointCovered` 按权重重算（**绝不跨分片求和**） |
| `uncoveredPointIds` | 由合并后 `perPointCovered` 与 `targets[*].samples.ids` 按原顺序重建 |
| `selectedPoseIndices` | 各分片索引**并集、升序、去重**（姿态下标在同一 `poses` 基底下可比，因为 `visible_poses_k` 都来自同一 `scenario.candidate_poses`；合并后要把"可见姿态列表"取并集并按原候选下标排序再喂给 planner） |
| `perPoseGain[i]` | 对并集中的每个 i，取选中了 i 的分片中 `gain_k[i]` 的最大值 |
| `sweepPhasesUsed` | 逐元素取各分片最大值 |
| `imagingDiagnostic` / `footprintBasis` / `standoffDeviationMm` | 取 `globalCoverage` 最大的分片（并列取最小 k），保持单一来源的 provenance |
| `backendName` | 取分片 0（所有分片同一 backend） |
| `dispatchLogJson` | 各分片 dispatch 计数**按 kernel 名逐项求和**，仍写在现有 `"dispatch"` 对象内；不新增顶层键 |
| `diagnostic` | 取分片 0 |

> 关键：`selectedPoseIndices` 的基底必须与喂给对应 `planner_k.plan()` 的姿态数组一致。分片 k 的报告索引指向 `visible_poses_k`；合并时先把每个索引映射回全局候选下标（`global_i = visible_indices_k[local_i]`），再取并集、升序。合并报告写出的索引统一改用 `0..len(scenario.candidate_poses)-1` 的**全局候选基底**，并在 `diagnostic` 之外的字段里不再声称指向某分片私有数组。
>
> **注意**：A4.1 的每个分片各自调用了一次 `plan()`（产生 `trajectory_k`），最终合并的 `trajectory` 不重新调用 `plan()`——它只是把 `trajectory_k` 的 waypoint/segments 串起来并挂上合并报告。这样避免"用合并报告再算一遍"导致查询次数翻倍。

### A4.3 轨迹合并规则

- `waypoints = concat(trajectory_k.waypoints)`，分片顺序 k 递增。
- `segment.startWaypoint/endWaypoint` 按 concat 后偏移重映射；`total_travel_mm` 累加，且**跨分片边界的第一点** `travelFromPrevMm` 用上一分片最后一点到本分片第一点的 `sensorPose` 距离重算，避免跨片行程丢失。
- `cumulativeCoverage` / `coverageGain` 按合并后的 per-point 覆盖顺序重算；`globalCoverage` 用合并值。
- `ik_solve_count`、`collision_query_count` 为各分片**求和**（这是 effort 字段，工件轴路径不受 golden 约束）。
- `valid = AND_k trajectory_k.valid`；`warnings = concat(unique)`；`rng_seed` / `planner_name` / `ordering_method` 取分片 0。
- `measurement_station_count` = 所有 `is_measurement=true` 的 waypoint 数。
- 返回结构与 `_plan_core` 保持一致：`scenario / filter_report / visible_indices / coverage / trajectory / timing / marker_visibility`，其中 `filter_report` 与 `visible_indices`、`marker_visibility` 也按分片拼接，字段名不变（CLI :1014-1020 与 output writer 不改）。

### A4.4 golden 保持论证（A 部分）

1. `configs/robot.json:91` 默认 `external_axes: []` → `_external_axes()` 返回 `[]` → `has_object_axes()` false → A3.7 的早分支不进入，`_plan_core` 余下代码逐字执行。
2. `ExternalAxisSpec` 新增字段**不进** `KinematicChain::ToJson()`（`cpp/src/KinematicChain.cpp:441-459` 保持 5 键）；`Waypoint::ToJson()`（`Trajectory.h:73-88`）与 `CoverageReport::ToJson()`（`CoverageEvaluator.h:70-103`）一行不改。
3. 工件轴不加入 `chain_`，`Planner.cpp:680/689/1032` 的 `axisValues.empty()` 早返回分支与今天完全一致 → 查询次数、遍历顺序、tie-break、seed 全部不变。
4. `CollisionChecker::FromConfig` 的默认调用路径（`cli.py:857-866`）在 axis-free 分支中逐字保留。
5. `CMakeLists.txt` 仅新增一个 `.cpp` 源文件；无宏变化、无编译定义变化。
6. 端到端验证命令：`python -m pytest tests/test_t04_external_axis.py tests/test_t04_l3_fallback_contract.py tests/test_t04_verdict_contract.py tests/test_t04_planner.py -q`（必须保留 523 全绿）。

## A5. 冻结签名与新增 helper 边界

| 类别 | 清单 |
|---|---|
| **保持不动** | `CoverageEvaluator::evaluate`（h:208-217）、`TrackerVisibilityChecker::isPoseVisible/filterCandidates`（h:82-91）、`Planner::plan`（h:313-315）、`KinematicChain::applyExternalAxes`（h:107）、`Waypoint::ToJson`（Trajectory.h:73-88）、`CoverageReport::ToJson`（h:70-103）、`KinematicChain::ToJson`（cpp:441-459）、`Planner::ValidateExternalAxes`（cpp:638-670） |
| **新增自由函数** | `WorkpieceObjectTransform` / `TransformMesh` / `TransformSceneWorkpiece` / `TransformDetectionTargets` / `CarriesWorkpiece`（新头文件，不动类的私有成员） |
| **新增 Python 模块** | `object_axis_plan.py`（编排、合并），不修改已有函数的签名，只在 `_plan_core` 顶部加分支 |
| **条件性新增** | `scenario.py:_external_axes()` 增加可选参数 `allow_object_carried=False`（默认值保证 T12 行为）；`build_kinematics()` 内过滤工件轴 |

> 注：A4.1 第 3 步的可见性 checker 固定传 `"cpu"`，与 `cli.py:835-837` 现状一致。工件轴路径下视觉判定也应与 CUDA backend 解耦，避免把 backend 选择引入几何分片（backend 只改判定速度，不改判定结果——见 B 部分 bit-exact 论证）。

## A6. 测试矩阵（A 部分）

| 文件 | 用例名 | 断言要点 |
|---|---|---|
| `tests/test_t13_object_axis_config.py`（新） | `test_object_axis_without_mount_is_still_rejected` | T12 原文案 `carried_object=true is not supported` 继续命中 |
| 同上 | `test_object_axis_with_mount_is_accepted` | `scene.axes[0].has_mount_pose is True`；`chain.external_axis_count()==0` |
| 同上 | `test_mixed_carriage_is_rejected` | `CONFIG_INVALID` + `reason=mixed_carriage` |
| 同上 | `test_nonfinite_mount_pose_is_rejected` | 非有限 position/quaternion → `CONFIG_INVALID` |
| `tests/test_t13_object_axis_transform.py`（新） | `test_identity_at_zero` | `T_world_obj([])` 逐元素 == Identity（object_mount 默认 I） |
| 同上 | `test_rotation_about_pivot` | 取 `T_WP=(t,0,0,0)`、θ=π/2，断言 `T_world_obj(θ) * p == T_WP + Rz(π/2)·(p−T_WP)`，误差 < 1e-9 |
| 同上 | `test_pure_translation_axis` | linear 轴 s=100 → 工件点整体 +100mm（mount 旋转生效） |
| 同上 | `test_normal_transform_is_unit` | 变换后法向仍为单位阵（1e-12） |
| 同上 | `test_multi_axis_order` | 两轴交换顺序结果不同，且与 A2.2 手算一致 |
| 同上 | `test_scene_copy_preserves_obstacles_and_markers` | `scene_k.obstacles == scene.obstacles`，markers/cameras/fidelity 逐字段相等 |
| 同上 | `test_targets_transform_preserves_ids_weights_order` | ids/weights/kind/tolerance 完全不变 |
| `tests/test_t13_object_axis_plan.py`（新） | `test_three_path_opt_in_plan` | 默认/无 mount/有 mount 三条路径分别走 verbatim / 抛错 / 分片，waypoint 的 `external_axis_values` 为配置 θ |
| 同上 | `test_grid_order_is_axis0_slowest` | 网格序列与 `Planner.cpp:779-818` 同构 |
| 同上 | `test_merge_coverage_union_not_sum` | `global_coverage <= 1`；`perPointCovered` 为并集 |
| 同上 | `test_no_new_json_keys` | `set(json.loads(traj.to_json())["waypoints"][0]) == set(default_keys)`；coverage 键集同理 |
| 同上 | `test_default_golden_unchanged` | `CURRENT_SHA256` + `P0C_STRIPPED_SHA256` + `GOLDEN_QUERY_COUNT=1` |
| 既有（回归） | `test_t04_external_axis.py::test_carried_object_axis_is_rejected_with_the_axis_id` | 原文案/details/0 次查询 |
| 既有（回归） | `test_t12_capability_integration.py::test_carried_object_axis_is_rejected_early` | Python 早抛 |
| 既有（回归） | `test_t04_planner.py::test_golden_trajectory_matches_the_stored_payload` | 结构化逐字段 |

---

# B. CUDA kernel 实体

## B0. 数据契约变更表

| 项 | 文件:行 | 变更 | golden 影响 |
|---|---|---|---|
| `ComputeKernel` | `cpp/include/inspect/ComputeBackend.h:22-26` | **不改**（3 枚举全覆盖） | 无 |
| `KernelParams` / `Result` / `ComputeBackend` | `ComputeBackend.h:40-75` | **不改**（冻结接口） | 无 |
| `CudaBackend::KernelRegistered()` | `cpp/src/ComputeBackend.cpp:83-87` | 由 `return false` 改为编译期布尔（宏=1 时 true） | CPU-only 构建仍 false |
| `CudaBackend::run()` | `cpp/src/ComputeBackend.cpp:89-106` | 补上真实调用（宏=1 分支）；宏=0 时错误文案/码逐字不变 | CPU-only 路径不变 |
| `VerifyCudaReport::ToJson()` | `ComputeBackend.h:108-115` | **不改 6 键**；`message` 文案可更新 | 测试只检查 `ran`/`message` 非空与 "skip" |
| `build_info` | `cpp/bindings/bindings.cpp:60-69` | **不改**（`cuda=ON/OFF` 已存在） | 无 |
| `probe_kernel_params` | `python/inspect_studio/scenario.py:914-932` | **必须修**：primary 2 项 + thresholds=[0.6] | 仅影响 verify，不进 golden |
| wheel 内容 | `pyproject.toml` | 无新依赖；静态校验不得含 cudart/nvcc 二进制 | 无 |

## B1. CMake 精确改造（USE_CUDA=OFF 零影响）

`CMakeLists.txt`：

1. `:36-48 pybind11_add_module` 源文件列表**不动**。CUDA 源用 `target_sources()` 在开关内追加，避免 OFF 构建出现任何 CUDA 条件。
2. 把 `:72-86` 整体替换为以下结构（保持 OFF/无编译器分支的 `message` 文案与宏值一致）：

```cmake
if(USE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        # 必须在 enable_language 之前设置，才能 Influencing the generated nvcc flags
        set(CMAKE_CUDA_ARCHITECTURES "89" CACHE STRING "Target GPU architecture" FORCE)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        target_sources(inspect_core PRIVATE
                cpp/cuda/KernelBridge.cu)
        target_link_libraries(inspect_core PRIVATE CUDA::cudart)
        target_compile_definitions(inspect_core PRIVATE INSPECT_USE_CUDA=1)
        message(STATUS "[inspect_core] CUDA compiler found: ${CMAKE_CUDA_COMPILER}; sm_89 kernel compiled in.")
    else()
        target_compile_definitions(inspect_core PRIVATE INSPECT_USE_CUDA=0)
        message(WARNING "[inspect_core] USE_CUDA=ON but no CUDA compiler was found; falling back to the CPU-only branch.")
    endif()
else()
    target_compile_definitions(inspect_core PRIVATE INSPECT_USE_CUDA=0)
    message(STATUS "[inspect_core] CPU-only branch (USE_CUDA=OFF).")
endif()
```

**证据与理由**：
- 本机实测 `nvcc 12.8 V12.8.93`、`nvidia-smi compute_cap=8.9`（RTX 4070 Ti SUPER）→ `89` 是实测值，不是猜的；CMake ≥3.20 支持 `CMAKE_CUDA_ARCHITECTURES`（`CMakeLists.txt:1`）。
- `find_package(CUDAToolkit REQUIRED)` 只在 CUDA 分支内；`CUDA::cudart` 是**动态**运行库 target，**不得**改用 `CUDA::cudart_static`（静态会把 cudart 二进制并入 `.pyd`，违反许可硬规则）。
- `INSPECT_USE_CUDA` 宏定义位置与值（`0`/`1`）保持，因此 `bindings.cpp:50-52,60-69` 的 `cuda=ON/OFF` 与 `cli.py:469` 的 `"cuda=OFF" in build_info` 判定继续成立。
- OFF 路径：不 `enable_language(CUDA)`、不链接 CUDA、不编译 `.cu`、`INSPECT_USE_CUDA=0` → 编译单元集合与今天完全一致。
- 构建命令（开发期）：`SKBUILD_CMAKE_DEFINE='USE_CUDA=ON' pip install -e . --no-build-isolation`（`pyproject.toml:48-54` 的 scikit-build-core 无 `cmake.define`，靠环境变量注入，不改 `pyproject.toml`）。

## B2. `.cu` kernel 与桥接头

### B2.1 文件

- `cpp/cuda/KernelBridge.cu`（唯一新增的 CUDA 源文件；< 150 行）
- `cpp/include/inspect/CudaKernelBridge.h`（仅当 `INSPECT_USE_CUDA=1` 时声明函数；否则空头）

### B2.2 kernel 签名与策略

```cuda
// 自研；无外部代码复用（台账 BLOCK-1: docs/许可证审查记录.md:111）
__global__ void inspectElementwiseKernel(
    int kernel,                       // 0/1/2 对应 ComputeKernel 三枚举
    const double* __restrict__ primary,
    std::size_t count,
    double threshold,
    std::uint8_t* __restrict__ flags,
    double* __restrict__ values);
```

- **grid/block**：`block=256`；`grid = (count + 255) / 256`（`count=0` 时直接返回成功，不 launch，与 CPU 空循环等价）。一维索引 `i = blockIdx.x * blockDim.x + threadIdx.x`，越界 `return`。
- **double 不用 float**：`primary`/`values`/`threshold` 全 `double`；sm_89 FP64 正确。
- **无原子、无共享内存、无规约、无随机数**；每线程只写自己的 `flags[i]`/`values[i]`，因此与 CPU 逐元素顺序无关，天然 bit-exact。
- **编译选项**：不传 `--use_fast_math`（NaN/Inf 语义与 CPU `std::numeric_limits<double>::infinity()` 保持一致）；不引入 Eigen/nlohmann 头。
- **三种判定与 `CpuBackend::run`（`cpp/src/ComputeBackend.cpp:42-56`）逐字对应**：

| kernel | CPU 表达式 | CUDA 表达式 |
|---|---|---|
| `kCoverageSample` | `value <= threshold` (:46) | `v <= threshold` |
| `kVisibilityRaycast` | `value > 0.0` (:50) | `v > 0.0` |
| `kCollisionBroadphase` | `value < threshold` (:54) | `v < threshold` |

- `values[i] = primary[i]` 原样回写（CPU :41 同样语义），保证对拍 values 相等。

### B2.3 桥接函数

```cpp
bool CudaKernelsCompiledIn() noexcept;                 // 编译期布尔，与 KernelRegistered 同值
void RunInspectElementwise(ComputeKernel k, const DoubleVec& primary,
                           double threshold,
                           std::vector<std::uint8_t>* flags,
                           DoubleVec* values);         // 失败抛 InspectError(kBackendMismatch)
```

- 主机侧：`cudaMalloc` ×3 → `cudaMemcpy(H2D)` → launch → `cudaMemcpy(D2H)` → `cudaFree`；所有错误路径走同一 cleanup（`RAII` 小 guard 或单一 `goto cleanup`，禁止半初始化泄漏）。
- 任一 CUDA API 返回非 `cudaSuccess`：抛 `InspectError(kBackendMismatch, "CUDA kernel invocation failed", {kernel, cuda_error, cuda_error_name})`，**绝不静默回退 CPU**（契约 §fail-loud）。
- `Available()` 仍按编译期宏（`ComputeBackend.cpp:75-81`）；无 GPU 的机器由 `cudaMalloc`/`cudaGetDeviceCount` 抛结构化错误，`VerifyCudaFramework` 的 `catch`（:161-164）会转成 `ran=false` + 可读消息，不会崩。

## B3. `ComputeBackend.cpp` 改造

1. **抽出共享 details helper**（放在匿名 namespace）：

```cpp
std::string MakeKernelDetails(ComputeKernel k, std::size_t count,
                              std::uint64_t seed, double threshold);
```

内容逐字照搬 `cpp/src/ComputeBackend.cpp:62-69`（`kernel`/`count`/`seed`/`threshold`，非有限阈值写 `null`）。CPU 与 CUDA 都调用它 → `detailsJson` 逐字节一致。CPU 的 `result.message` 仍为 `"cpu kernel '<name>' completed"`（:60-61），CUDA 为 `"cuda kernel '<name>' completed"`；`backendName` 分别为 `cpu`/`cuda`——这三项不属于对拍比较对象。

2. `KernelRegistered()`（:83-87）：

```cpp
bool CudaBackend::KernelRegistered() noexcept {
#if defined(INSPECT_USE_CUDA) && INSPECT_USE_CUDA
  return CudaKernelsCompiledIn();
#else
  return false;
#endif
}
```

3. `CudaBackend::run()`（:89-106）：保留 `!Available()` 与 `!KernelRegistered()` 的两个 throw **原文**；随后在 `#if` 内：
   - `params.IsConsistent()` 校验（与 CPU :20-27 同文案，保证 CONFIG_INVALID 一致）；
   - `threshold = params.thresholds.empty() ? infinity : front()`（与 CPU :35-37 同逻辑）；
   - 调 `RunInspectElementwise(...)`；
   - 填 `ok=true`、`flags`、`values`、`backendName="cuda"`、`message`、共享 `MakeKernelDetails(...)`；
   - `INSPECT_USE_CUDA=0` 时保留末尾 `throw InspectError(kInternal, ...)` 作为不可达分支（保持既有二进制行为）。

4. `VerifyCudaFramework()`（:127-166）：
   - 保留 :133-144 的两个 graceful skip 分支与原文案；
   - :146-150 的双跑由"只跑 `kCoverageSample`"改成**遍历 3 个枚举**：对每个枚举分别 `cpu.run` / `cuda.run`，全部满足 `flags` 逐字节相等、`values` 逐字节相等（比现有 `<=1e-6` 更严；自研 kernel 是数据拷贝，理应精确相等）才置 `consistent=true`；
   - `message` 用 `"CPU/CUDA results match (3/3 kernels)"` / `"CPU/CUDA mismatch in <kernel>; CUDA disabled"`，仍只有 6 个 JSON 键；
   - `catch` 文案保持 :163 格式。

## B4. `cli.py` 接通方案

1. `_command_run:1004`：`backend = _resolve_backend(args.backend)` **保留**；把 `backend` 作为新参数传给 `_plan_core(args, config, backend=backend)`。
2. `_plan_core`（:811）签名改为 `def _plan_core(args, config, backend: str = "cpu")`，默认值使现有调用者（`_replan_payload:926`、`_studio_replan:992/997`）零改动。
3. `_evaluator_for`（:480-493）签名改为 `def _evaluator_for(scenario, backend: str = "cpu")`；把 :492 的 `evaluator.use_backend("cpu")` 改为 `evaluator.use_backend(backend)`。
4. `_plan_core:848` 改为 `evaluator = _evaluator_for(scenario, backend)`；:835-837 的 tracker checker 也把 `"cpu"` 改为 `backend`（同一 backend 变量；CUDA kernel bit-exact，不影响可见性判定结果）。
5. `--verify-cuda`（:1023-1026）无需结构改动：`_verify_cuda`（:752-772）已经调用 `core.verify_cuda_framework(probe_kernel_params(config))`；kernel 注册后 `ran=true/consistent=true` 自动生效。**但必须先修 B0 表中的 `probe_kernel_params` 长度 bug**，否则永远 `ran=false`。
6. **golden 论证**：`--backend` 默认 `cpu`（:301-305）→ 所有既有 CLI 测试路径参数不变；`_resolve_backend` 在 CPU-only build 下对 `cuda` 抛 `BACKEND_MISMATCH`（:466-477）→ `test_t05_cli.py:460-467` 继续绿；`--verify-cuda` 在 CPU-only build 走 `VerifyCudaFramework:133-138` 的 skip → `test_t05_cli.py:442-457` 继续绿。

## B5. 对拍测试组织

- 保留 `tests/test_t02_contract.py:237-277` 全部用例；仅把 :273-277 包进 `if not core.CudaBackend.kernel_registered():`（CUDA 构建下改为断言 `result.ok is True` 且 flags/values 符合判定式）。
- 新增 `tests/test_t13_cuda_parity.py`：

| 用例名 | 条件 | 断言 |
|---|---|---|
| `test_cuda_backend_flag_matches_build` | 总是 | `core.CudaBackend.available() == ("cuda=ON" in core.build_info())`；`kernel_registered` 同值 |
| `test_cpu_kernel_golden_unchanged` | 总是 | flags `[1,1,0]`、values `[0.1,0.5,0.9]`、details `kernel=coverage_sample` |
| `test_parity_all_three_kernels` | skipif not registered | 3 枚举逐个：flags 逐字节相等、values 精确相等、`details_json` 逐字节相等 |
| `test_parity_equal_to_threshold` | skipif not registered | `value == threshold`：coverage flag=1、collision flag=0、visibility 取 `v>0` |
| `test_parity_empty_array` | skipif not registered | `count=0` → `ok=true`、空 flags/values、details `count=0` |
| `test_parity_infinity_threshold` | skipif not registered | `thresholds=[]` → coverage 全 1、collision 全 0，与 CPU 一致 |
| `test_parity_100k_points` | skipif not registered | 10 万点全比对，验证 grid 越界保护与显存路径 |
| `test_verify_cuda_runs_when_registered` | skipif not registered | `ran and consistent`，`message` 含 `3/3` |
| `test_wheel_has_no_cuda_toolchain_binaries` | 总是 | 扫描已安装包目录，不得出现 `nvcc*`、`cudart*.dll/.so`、`*.cu`（许可门禁） |

- 编译门（CI，非 pytest）：`USE_CUDA=OFF` 构建必须 523+ 全绿且 `build_info` 含 `cuda=OFF`；`USE_CUDA=ON` 构建在 sm_89 机器上 `test_t13_cuda_parity.py` 全绿，且 wheel 通过二进制扫描。
- 端到端验证：`SKBUILD_CMAKE_DEFINE='USE_CUDA=ON' pip install -e . --no-build-isolation && python -m pytest tests/test_t13_cuda_parity.py -q && python -m inspect_studio run --backend cuda --verify-cuda --out results/cuda/`（最后一条的 `cuda_verification.consistent` 必须为 `true`）。

## B6. golden 保持论证（B 部分）

1. `USE_CUDA=OFF` 默认构建：`KernelRegistered()` 仍 false，`CudaBackend::run` 两个 throw 原文保留，`VerifyCudaFramework` 前两个 skip 分支原文保留 → 所有既有 CUDA 相关测试逐字不变。
2. CPU kernel 判定式、`detailsJson` helper 的输出、`message`/`backendName` 的 CPU 分支全部照搬 `:19-71` → `test_t02_contract.py:237-246` 绿。
3. `.cu` 只在 CUDA 分支 `target_sources` 追加；`CMakeLists.txt:57-62` 的编译定义原样保留；`bindings.cpp:50-52,60-69` 不改 → `build_info` 与 CLI 的 `cuda=OFF` 检出逻辑不变。
4. CLI 默认 `--backend cpu`（:301-305）→ `_evaluator_for(scenario, "cpu")` 与今天完全等价；golden payload 的 `coverage.backend`、`dispatch` 计数不变。
5. 几何（射线-三角求交、`SegmentBlocked`、测量预测）仍在 CPU 算好写进 `primary`（`CoverageEvaluator.cpp:174-188,196-236`）；kernel 只做标量判定，因此 GPU 不会引入任何浮点几何差异。

## B7. 许可证登记（必须执行）

在 `docs/许可证审查记录.md` 新增第七节（不放进 §1 黄灯表，因为它是构建期工具而非分发依赖）：

| 日期 | 组件 | 版本 | 许可 | 用途 | 合规措施 |
|---|---|---|---|---|---|
| 2026-11-29 | CUDA Toolkit（nvcc / cudart headers） | 12.8 V12.8.93（实测） | NVIDIA EULA（专有） | **仅构建期**编译自研 kernel | ①不随 wheel 分发 nvcc、cudart 二进制；②链接 `CUDA::cudart` 动态库，禁止 `cudart_static`；③wheel 只含自研 .cu 编译产物；④终端用户需自备兼容 NVIDIA 驱动/运行库；⑤CI 加 wheel 二进制扫描（B5 用例） |

并在这节明确写入：`3DScanner/CUDA/*.cu`（10858 行，归属未知，`docs/许可证审查记录.md:111`，BLOCK-1）**禁止复用**；新 kernel 为自研，MIT/Apache-2.0 项目源码。同时在 §2 红灯规避表追加一行："CUDA 示例/第三方 kernel 二进制 → 禁用 → 自研元素级 kernel"。

---

# C. 实施顺序与依赖

| 阶段 | 任务 | 依赖 | 完成定义 |
|---|---|---|---|
| P0 | 后端：A0/A1 配置与 helper（`ExternalAxisSpec` 新字段、`WorkpieceAxisTransform.*`、3 个绑定、CMake 加一个 .cpp） | 无 | A 部分 transform 单测全绿；523 全绿 |
| P1 | 后端：A3.7 `object_axis_plan.py` + `_plan_core` 早分支 | P0 | 三路径用例绿；`test_default_golden_unchanged` 绿 |
| P2 | 后端：修 `probe_kernel_params`（scenario.py:927-932） | 无（可与 P0 并行） | 对拍样本 `IsConsistent()` 为 true；CPU-only CLI 测试仍绿 |
| P3 | 后端：CMake CUDA 开关 + `KernelBridge.cu` + `CudaKernelBridge.h` | P2 | USE_CUDA=OFF 全绿；USE_CUDA=ON 在 sm_89 编译通过 |
| P4 | 后端：`ComputeBackend.cpp` 三处改造 + `VerifyCudaFramework` 三枚举对拍 | P3 | `test_t13_cuda_parity.py` 全绿 |
| P5 | 后端：`cli.py` backend 接通 + `test_t02_contract.py:273-277` 条件化 | P4 | `--backend cuda --verify-cuda` 端到端 `consistent=true` |
| P6 | 后端：许可证台账第七节 + wheel 二进制扫描用例 | P3 | 文档与 CI 门禁落地 |
| P7 | QA：全量复验（523 + 新增用例），A/B 两条端到端 | P1,P5,P6 | 全绿；golden SHA256 不变 |

**提交粒度**：P0/P1 一组（工件轴），P2+P3+P4 一组（kernel 实体），P5+P6 一组（接通与合规），P7 交 QA。每组提交前跑一次 `python -m pytest -q`；任一 golden 用例红即回滚该组。

# D. 风险清单

| 风险 | 等级 | 证据 | 缓解 |
|---|---|---|---|
| `probe_kernel_params` 长度不一致导致对拍永远 skip | 高 | `scenario.py:930` 3 项 vs :928 2 项；`ComputeBackend.h:49-53` | P2 强制修；QA 用 `test_verify_cuda_runs_when_registered` 验收 |
| 合并覆盖报告时把跨分片增益**求和**导致 `global_coverage>1` | 高 | `CoverageEvaluator.cpp:31-33` 定义为加权分数 [0,1] | A4.2 明写并集+重算；新增 `test_merge_coverage_union_not_sum` |
| 把工件轴误加入 chain，触发 `Planner.cpp:659` 拒绝或改变 IK 目标 | 高 | `scenario.py:261-263` 当前无条件 add | P0 过滤；`test_object_axis_with_mount_is_accepted` 断言 `external_axis_count()==0` |
| `TransformSceneWorkpiece` 漏复制字段导致 fidelity/可见性静默漂移 | 高 | `Scene.h:127-158` 8 个字段；生成式代码"沉默逻辑错误"高发 | 显式逐字段赋值 + `test_scene_copy_preserves_obstacles_and_markers` |
| 新字段被误写进 `KinematicChain::ToJson` 或 `Waypoint::ToJson` | 高 | golden 逐键比对（`test_t04_external_axis.py:245-249`） | A0 明令禁止；`test_no_new_json_keys` |
| nvcc 静态链接 cudart 造成闭源分发违规 | 高 | `docs/许可证审查记录.md` 规则 2；`CMakeLists.txt:55-62` 已选 MPL | 只用 `CUDA::cudart`；wheel 二进制扫描用例 |
| 复用 `3DScanner/CUDA/*.cu` 触发 BLOCK-1 | 高 | `docs/许可证审查记录.md:111` | A 部分 out-of-scope 明令禁止；kernel 自研 < 150 行 |
| CUDA 构建下 `test_t02_contract.py:273-277` 从绿变红 | 中 | 该断言无条件期待 `BACKEND_MISMATCH` | P5 条件化 |
| 混合轴配置产生几何错误 | 中 | `Planner.cpp:681-683` 与 A2 公式方向相反 | A1.2 真值表拒绝；`test_mixed_carriage_is_rejected` |
| sm_89 之外 GPU 上 `CMAKE_CUDA_ARCHITECTURES=89` 不通用 | 中 | 本机实测 8.9 | 记为构建参数可覆盖；`set(... CACHE ... FORCE)` 改为不 FORCE 亦可，由 team-lead 定 |
| 跨分片行程丢失 | 低 | `Trajectory.h:67 travelFromPrevMm` | A4.3 明写跨片重算 |
