# GPU-first 结构光 3D Scanner 自动检测路径规划设计文档

> 文档类型：需求/开发任务书级设计（只读设计，不含实现）  
> 文档日期：2026-12-01  
> 项目：`e:\Hexagon\InspectStudio`  
> 当前轮次：仅设计；不修改源代码、配置、测试、构建文件，不提交、不推送、不创建 worktree，不宣称任何未验证能力已完成。

## 1. 概览

本设计把“结构光 3D Scanner 自动检测路径规划”定义为一个由配置、目标规格、可检测性评估、Tracker 可见性、运动学/碰撞、规划、仿真验证、导出门禁组成的可审计闭环。技术栈锁定为 C++17 + Eigen + nlohmann/json 的算法内核，pybind11 绑定，Python 3.13 编排，NumPy/Open3D 0.20.0/DearPyGui 2.3.1 负责配置、报告、仿真和 GUI，CUDA 12.8 作为可选 GPU 后端；CPU 是正确性基准，GPU 是可回退、可对拍、可禁用的加速实现。

本设计选择“统一批量评估内核 + 不可绕过的判定链 + 版本化不可变规划快照”而不是在 Python 和 C++/CUDA 中各写一套规则。Scanner 能力、target spec、工件/工装环境、机器人与工具坐标、Fidelity 和计算后端的有效摘要共同形成规划输入指纹；任一参与判定的语义输入变化都会使旧规划失效。规划结果只在可检测性、Tracker、可达性、碰撞、仿真和证据完整性均通过后才允许导出或下发。

设计明确保留三条未验证边界：现有 `CollisionChecker::querySwept()` 不是严格 swept CCD，不能宣称连续运动无碰撞证明；现有 CUDA 仅覆盖通用元素级 kernel/parity，不能宣称完整 SensorModel、CoverageEvaluator、Tracker、Planner 业务 parity；当前配置中的仿真假设、理想变换和公开参考值不能当作真实硬件型号、标定结果或生产可信度。默认安全策略对此采取 fail-closed。

## 2. 阅读范围、现状证据与设计假设

本轮只读检查了：

- 仓库规则：`docs/开发规则.md`；要求 C++ 内核、URDF 支持、IGES/STEP/STL、依赖许可证证据和文献/开源借鉴留痕。
- 需求与决策：`docs/requirements/00-需求澄清与决策清单.md`、`docs/decisions/OPEN-DECISIONS.md`；确认 D1–D15、仿真优先、面/多线双传感器、固定双目 Tracker、三类 target 输入、CPU 正确性优先、C++/pybind11、CLI/Open3D、可插拔外部轴和 T06 成像模型。
- 既有设计：`docs/design/01-系统架构与任务分解.md`、`docs/design/02-接口契约与配置规范.md`、`docs/design/03-轨迹规划层设计.md`、`docs/design/06-结构光成像正向模型.md`。
- 审计：`.agents/tasks/full-project-audit-2026-12-01.md`；特别核对了碰撞范围不足、配置控制项曾有未真正消费风险、未验证的严格 CCD、CUDA 完整 parity 缺口、仿真/标定可信度边界和 CI/GUI 环境限制。
- C++：`SensorModel.h/.cpp`、`CoverageEvaluator.h/.cpp`、`TrackerVisibilityChecker.h/.cpp`、`ComputeBackend.h/.cpp`、`Planner.h/.cpp`、`CMakeLists.txt`、`cpp/bindings/bindings.cpp`。
- Python/GUI：`python/inspect_studio/config.py`、`cli.py`、`report.py`、`scenario.py`、`sim/studio_gui.py`、`studio_state.py`、`interactive.py`、`trajectory_model.py`、`capture_workflow.py`、`visualizer.py`。
- 配置/测试：`configs/robot.json`、`sensors.json`、`cell.json`、`fidelity.json`、`tests/test_t13_cuda_parity.py`、`test_t06_interactive_cli.py`、`test_t07_studio_state.py` 及相关配置/规划/成像测试。

现状与假设的边界如下：

1. 代码中实际存在的能力才记为“部分具备”；设计文档中写“已交付”而本轮无法构建/运行验证的内容，均标记为“声明存在、运行未验证”。
2. 当前 `sensors.json` 已有 FOV、DOF、工作距离、最大入射角、精度、幅面、点距等字段，但面/圆 FOV、近端/远端/最佳 WD、最小扫描距离、最佳倾角、遮挡容忍、完整分辨率模型和统一约束尚未形成一份稳定的 Scanner 能力契约。
3. 当前 `CoverageEvaluator` 已串联点/法线、几何谓词、表面 ray hit、遮挡 raycast、质量和热图相关数组；它尚未提供本需求要求的三级可测分类、不可测原因位掩码、阈值证据、target spec 语义和热图版本契约。
4. 当前 Tracker 已有 `N_min`、非共面、FIM/GDOP、概率和 `effective_thresholds`，且在规划前筛选；Tracker 模型仍依赖仿真假设，球笼实体遮挡/完整工作单元碰撞范围不足。
5. 当前 `ComputeBackend` 的 CUDA 路径是 `kCoverageSample`、`kVisibilityRaycast`、`kCollisionBroadphase` 的通用元素级实现；`VerifyCudaFramework()` 是 3/3 通用 kernel 对拍，不是完整业务链对拍。
6. 当前 GUI 已有站点切换、固定帧率站点播放、0.25–4 倍播放速度、FOV/热图/路径等若干图层和重规划回调；`TrajectoryPlayer` 主要服务 Studio 手工示教轨迹，尚无本需求规定的完整时间轴、全路径连续姿态、FOV/碰撞/不可达实时状态模型。
7. 当前环境缺少完整可执行验证条件；本设计不把历史“passed”数字、当前机器存在 `nvcc`、或配置中的仿真值当作本轮验收证据。

## 3. 现状能力—用户需求—覆盖状态—设计缺口矩阵

| 需求域 | 当前可确认能力 | 覆盖状态 | 设计缺口/目标 |
|---|---|---|---|
| Scanner FOV/WD/DOF | `SensorModel` 支持矩形角 FOV、DOF 区间、working distance、最大入射角；配置优先、仿真假设回退 | 部分具备；未完整运行验证 | 统一 `ScannerCapability`，支持矩形/圆形、角度/幅面双表达、FOV 随 WD 曲线、最小/最大/最佳 WD、最小扫描距离、最佳倾角、遮挡容忍、分辨率/点距扩展和跨字段校验 |
| Scanner 模板 | `sensors.json` 有两个传感器节点和 `schema_version`；无完整模板 CRUD/审计工作流 | 部分具备 | 型号预设、模板新建/编辑/复制/保存/导入/导出、版本/修改人/时间/变更项/稳定 digest、迁移和冲突处理 |
| 可检测性判定 | 当前有 `isMeasurable`、radiometric `predictMeasurement`/`simulateCapture`、遮挡和表面 ray hit | 部分具备；硬件语义未验证 | 统一判定链、`BEST/DEGRADED/UNMEASURABLE` 三级、原因 bitmask、证据阈值、target spec/采样语义、可复现热图数据模型 |
| 法线/倾角 | `SensorModel.cpp` 计算法线与光轴夹角，存在面/多线差异 | 部分具备 | 明确法线朝向、相机视线/投影方向、角度定义、最佳/最大倾角分档，批量 SoA 版本和 CPU/GPU parity |
| FOV/WD/DOF/遮挡/可达/碰撞统一链 | Coverage 有 raycast；Planner 有 IK/限位/碰撞；Tracker 在 coverage 前筛选 | 部分具备 | 单一 `MeasurabilityEvidence`，固定顺序和失败短路/全量证据策略，规划器只消费统一 verdict；碰撞实体范围和严格 CCD 证明仍缺 |
| 不可测原因 | 当前 `reason` 字符串、`MeasurementFailure` 整数和少量 `perPointWorstFailure` | 部分具备 | 稳定 bitmask 可组合多个原因、主因排序、阈值证据、原因计数和迁移兼容 |
| 热力图 | `per_point_best_quality`、`per_point_covered`、Open3D heatmap、T19 扫描层 | 部分具备 | 独立 `HeatmapDataset` schema，目标/面片/采样点 ID、质量等级、原因、证据、backend、generation、单位和版本 |
| target spec | 三类输入由 `target_spec.py` 归一到 C++ `DetectionTarget` | 已有基础；未完全运行验证 | 显式 spec 语义、采样来源/法线/权重/公差版本化，目标 digest 进入 plan fingerprint，禁止参考点与正式 spec 混淆 |
| 规划失效 | `StudioState.dirty_parameters`、fidelity replan callback、报告 provenance/digest | 部分具备 | 全部触发矩阵、旧路径失效状态、并发 generation、差异模型、导出/下发门禁、审计事件和状态机 |
| 配置/规划版本关联 | `LoadedConfig` 有 source/effective digest；Trajectory 有 seed/名称等 | 部分具备 | `plan_version`、`planner_version`、完整输入 fingerprint、backend semantic version、target/scene/calibration digest、状态变迁记录 |
| 旧/新路径比较 | 当前报告可给覆盖率/路径/碰撞摘要；无专门 diff view-model | 缺口 | 覆盖率、路径长度、预计时间、不可测区域、碰撞、证明状态逐项差异和旧路径灰化/虚线 |
| 并发/缓存/确定性 | C++ 规划有 seed；Python 有 canonical digest；CUDA 仅通用对拍 | 部分具备 | 不可变输入快照、取消 token、latest-wins commit、缓存键和失效规则、GPU/CPU tolerance/parity、wall-clock 不进入 deterministic artifact |
| 动画 | `InteractiveState` 站点循环，`TrajectoryPlayer` 关节插值，Open3D 图层 | 部分具备 | 全时域 `SimulationTimeline`、机械臂/扫描器/工件/工装/环境/FOV/覆盖/原因/碰撞/不可达/倾角状态；播放控制和视角模式完整化 |
| 仿真门禁 | CLI/GUI 有可视化和 fidelity replan；无统一 simulation verdict gate | 缺口 | `simulation_status`、逐时刻证据、碰撞证明边界、失败定位；通过后才允许导出/下发 |
| GPU-first | `ComputeBackend` 接缝和通用 CUDA kernel 存在 | 仅框架/元素级 | 批量 GPU 数据模型、内存/分块/流/同步、成像/采样/可见性/热图/动画 kernel、能力探测、OOM/timeout 降级、完整业务 parity |
| 碰撞安全 | BVH、胶囊、采样/终验、RRT fallback、partial proof 字段设计存在 | 部分具备；审计确认范围不足 | 工件/工装/环境/球笼/传感器/机器人自碰统一 CollisionModel；严格 swept CCD 作为独立门，不在本设计宣称已完成 |
| 导出/下发 | CLI 导出 JSON/PNG/PLY 等；`Trajectory.valid` 与报告摘要 | 部分具备 | 仿真通过、证明完整、硬件/标定可信度满足 policy、plan 未过期、GPU parity 通过后才放行 |
| 测试/CI | Python 测试很多，CUDA parity 测试是通用 kernel 级；当前本机不能运行全套 | 部分具备 | native/CPU/GPU/GUI/真实 GPU 矩阵、property、压力、显存和门禁测试、CI 工作流 |

## 4. 总体架构与固定技术选择

### 4.1 分层

- **配置与版本层（Python）**：`config.py` 读取四类基础配置和 Scanner 模板，做 schema 迁移、模板 CRUD、canonical digest、审计元数据和输入 snapshot；任何 CLI/GUI 入口只能通过该层取得有效配置。
- **数据契约层（C++）**：新增/扩展 `ScannerCapability`、`ScannerTemplate`、`TargetSpec`、`MeasurabilityEvidence`、`HeatmapDataset`、`PlanInputFingerprint`、`SimulationTimeline`、`ExportGate`。C++ 负责有限性、单位、范围、相互约束和结果不变量。
- **GPU/CPU 评估层（C++/CUDA）**：`ComputeBackend` 继续是唯一后端接缝。业务层构造 batch，不直接调用 CUDA；CPU backend 是 reference implementation，CUDA backend 复用同一 kernel contract。
- **规划层（C++）**：保持“候选 → Tracker 硬筛 → IK/限位 → 统一可检测性/覆盖 → 站点选择/排序 → 段内碰撞 → trajectory proof”顺序。Planner 不自行解释 bitmask，不绕过 gate。
- **Python/GUI/仿真层**：`cli.py` 编排，`report.py` 导出，`sim/studio_state.py` 持有纯状态，`studio_gui.py` 只做事件和渲染，`visualizer.py` 消费 timeline/view-model；不会在 Python 重写 SensorModel 或碰撞判定。

### 4.2 选择 GPU-first 而非 Python GPU

选择 C++/CUDA 批量内核而不是 Python/CuPy/Open3D 自定义 GPU，原因是当前架构已有 C++ `ComputeBackend`、pybind11 和 Eigen 数据边界；将判定逻辑留在内核可避免 Python/C++ 两套口径。Open3D/DearPyGui 仍是可视化层，不作为规划正确性计算后端。若 GPU 不可用、能力不足、OOM、kernel timeout 或 parity 失败，本次运行切回 CPU，并把 `backend_requested`、`backend_effective`、`fallback_reason` 写入报告；如果 policy 要求 CUDA 不得回退，则以 `BACKEND_MISMATCH`/`GPU_*` 失败，而非静默放行。

### 4.3 保留现有规划算法取舍

不引入第二套 planner，也不把 RRT* 重新定义为站点选择器。站点选择继续使用已有覆盖报告/确定性规则策略，站点排序采用 `held_karp`（小规模）或 `nearest_neighbor+2opt`，段内先关节空间直线采样，必要时使用确定性 RRT-Connect。GPU 优先用于评估热路径，而不是把具有复杂分支和强顺序审计要求的 Planner 主循环整体 GPU 化。规划器消费批量 verdict/quality/coverage，策略仍由 C++ policy interface 注入。

## 5. Scanner 能力参数化

### 5.1 统一数据模型

新增 C++ 类型（建议放入 `cpp/include/inspect/ScannerCapability.h`，实现放入 `cpp/src/ScannerCapability.cpp`）：

```cpp
struct RangeMm { double min = 0.0; double max = 0.0; };
struct FootprintMm { double width = 0.0; double height = 0.0; double diameter = 0.0; };
struct FovProfileSample { double workingDistanceMm = 0.0; FootprintMm footprint; };

enum class FovShape { kRectangle, kCircle };
enum class FovRepresentation { kAngles, kFootprint, kProfile };
enum class OcclusionPolicy { kReject, kScore, kTolerance };

enum class CapabilityStatus { kConfigured, kSimulationAssumption, kUnverified, kInvalid };

struct ResolutionSpec {
  double pointSpacingMm = 0.0;       // >0
  double lateralResolutionMm = 0.0;  // optional, >0 if present
  double depthResolutionMm = 0.0;    // optional, >0 if present
  int samplesPerFrame = 0;           // optional, >0 if present
};

struct ScannerCapability {
  std::string scannerId;
  std::string modelName;
  std::string sensorType;             // area_structured_light | multi_line_structured_light
  FovShape fovShape = FovShape::kRectangle;
  FovRepresentation fovRepresentation = FovRepresentation::kAngles;
  double fovHorizontalDeg = 0.0;      // rectangle only
  double fovVerticalDeg = 0.0;        // rectangle only
  double fovDiameterDeg = 0.0;        // circle only
  FootprintMm nearFootprintMm;        // optional but required for footprint model
  FootprintMm farFootprintMm;
  std::vector<FovProfileSample> fovVsWorkingDistance;
  double minWorkingDistanceMm = 0.0;
  double maxWorkingDistanceMm = 0.0;
  double bestWorkingDistanceMm = 0.0;
  double minScanDistanceMm = 0.0;
  RangeMm dofMm;                       // effective interval, near/far inclusive
  double bestIncidenceDeg = 0.0;       // best-quality angle, normally >=0
  double maxIncidenceDeg = 0.0;        // hard limit, <90
  double occlusionTolerance = 0.0;     // [0,1], fraction/score according to policy
  double occlusionMarginMm = 0.0;      // >=0
  OcclusionPolicy occlusionPolicy = OcclusionPolicy::kReject;
  ResolutionSpec resolution;
  double frameTimeS = 0.0;              // optional, >0 for time estimate
  std::string calibrationStatus;        // simulation_ideal | calibrated | unverified
  CapabilityStatus status = CapabilityStatus::kUnverified;
  std::string capabilityDigest;
};
```

内部统一单位：mm、rad、s；JSON 为兼容现有 `sensors.json`，传感器配置仍允许 `*_deg`，C++ 构造后立即转 rad。所有有限数必须拒绝 NaN/Inf。`scannerId`、`modelName`、`sensorType` 必须非空；未知型号不自动推断参数。

### 5.2 FOV 语义与相互约束

选择“一个能力模型允许角度、幅面或 WD 曲线，但运行时只生成一个 effective FOV”的方案。优先级为：显式 `fov_vs_working_distance` > 同时存在角度与 reference footprint 的一致性模型 > 单一角度/圆直径模型。若多个表达同时存在，必须在 `Validate()` 中计算一致性；在参考 WD 上宽/高或直径相对误差超过 `fovConsistencyTolerance=1e-6`（或配置明确的工程 tolerance）则返回 `CONFIG_INVALID`，不采用“后出现字段覆盖前面字段”。

矩形 FOV：`|x| <= z*tan(horizontal/2)` 且 `|y| <= z*tan(vertical/2)`。圆形 FOV：`sqrt(x²+y²) <= z*tan(diameter/2)`。幅面模型通过近端、远端或分段线性 profile 得到半宽/半高/半径；profile 的 WD 必须严格递增，尺寸必须正，插值区间外不得外推，超出 profile 范围判为 `FOV_PROFILE_OUT_OF_RANGE`。圆形 FOV 不接受 width/height 作为等价字段，避免矩形误判。

`minScanDistanceMm > 0`；`minScanDistanceMm <= minWorkingDistanceMm <= bestWorkingDistanceMm <= maxWorkingDistanceMm`；`dof.nearMm <= bestWorkingDistanceMm <= dof.farMm`；若硬件工作区与有效 DOF 不相交，配置无效。`dof.nearMm >= minScanDistanceMm`，`dof.farMm <= maxWorkingDistanceMm`；若业务允许“机械可达但成像不可用”的更大区间，仍记录为机械区间，不扩大 effective DOF。`bestIncidenceDeg` 在 `[0,maxIncidenceDeg]`，`0 < maxIncidenceDeg < 90`。`occlusionTolerance` 在 `[0,1]`，`occlusionMarginMm >= 0`。resolution/point spacing 为正，且 `pointSpacingMm < maxFootprintDimension`。

默认值分两类：

- **模板/UI 默认**（安全且可编辑）：`fovShape=rectangle`、`fovRepresentation=angles`、`bestIncidenceDeg=0`、`occlusionPolicy=reject`、`occlusionTolerance=0`、`occlusionMarginMm=0`、`resolution` 可选；播放速度默认 1x，随机 seed 默认 42。
- **判定必填且无可信默认的硬件量**：FOV 数值、WD、DOF、max incidence、point spacing、校准变换等缺失时不能用“宽松内置值”生成生产可行结论。仿真模式可以读取 `simulation_assumptions`，但 effective status 必须是 `simulation_assumption`，生产导出/下发默认拒绝。现有代码中的 38.26/21.94 deg、350/650 mm、490 mm、45 deg、0.015 mm 等仅保留为参考配置或迁移默认，不能标记为硬件已确认。

### 5.3 兼容现有 `sensors.json`

schema 从 `0.1` 迁移到 `2.0`，迁移器保持旧字段：

- `fov_width_deg/fov_height_deg` → `fov.horizontal_deg/fov.vertical_deg`；
- `frame_width_mm/frame_height_mm` → `fov.reference_footprint_mm`，并携带现有 `frame_width_station` 语义；
- `dof_min_mm/dof_max_mm` → `dof.near_mm/far_mm`；
- `working_distance_mm` → `working_distance.best_mm`，没有旧的 min/max 时状态为 incomplete，不能猜测；
- `max_incidence_deg` → `incidence.max_deg`；`best_incidence_deg` 缺失使用 0 作为 UI 默认但不能作为硬件最优声明；
- `accuracy_mm/point_spacing_mm/repeatability_mm` → `resolution`；
- imaging、line_count、sweep_steps、stripe_width 等进入 `extensions.structured_light`，保留原始字段和来源。

迁移输出包含 `migration_warnings`；旧配置只在兼容模式下可用于仿真，不得绕过 schema/version/digest 记录。

### 5.4 型号预设与模板生命周期

新增 Python `python/inspect_studio/scanner_templates.py` 和模板目录 `configs/scanners/`，C++ 只消费已解析模板。提供：`list_presets()`、`new_template(base_preset=None)`、`edit_template(id, patch)`、`copy_template(id, new_id)`、`save_template(template)`、`import_template(path)`、`export_template(id,path)`。保存采用原子临时文件 + replace；导入先解析、迁移、校验、计算 digest，再由用户确认覆盖；同 id 不静默覆盖。

模板审计元数据：`template_id`、`schema_version`、`config_version`、`created_by`、`modified_by`、`created_at_utc`、`modified_at_utc`、`change_set[]`、`source_preset`、`capability_digest`。`created_at/modified_at` 不进入语义 digest；digest 对规范化后的语义字段排序序列化，统一 UTF-8、无空白、固定浮点格式、忽略 `_note`/UI-only 元数据。变更项按 JSON Pointer 排序，保存前比较旧/新语义树。

失败处理：路径不存在/无权限/JSON 语法错误为 `CONFIG_INVALID`，不可恢复但可由用户修正；导入 schema 太新为 `VERSION_UNSUPPORTED`，不可自动降级；digest 冲突为 `TEMPLATE_CONFLICT`，保留内存版本和磁盘版本供比较；原子 replace 失败为可重试的 `TEMPLATE_IO_ERROR`，不得报告保存成功。

## 6. 表面可检测性与统一判定链

### 6.1 显式 target spec 与参考采样

`TargetSpec` 是用户检测意图，`ReferenceSampling` 是由 CAD/点云/参数曲面得到的采样数据，二者分开：

```cpp
struct TargetSpec {
  std::string id;
  std::string sourceKind;             // cad_face | point_cloud_region | parametric_feature
  std::string geometryReference;      // stable model/face/ROI reference
  double coverageThreshold = 1.0;     // (0,1]
  double positionToleranceMm = 0.0;   // >0
  double angularToleranceRad = 0.0;   // >=0
  std::string samplingPolicyId;
  std::string semanticDigest;
};

struct ReferenceSample {
  std::string id;                     // targetId:stable sample id
  Vec3 positionWorldMm;
  Vec3 normalWorld;
  double weight = 1.0;
  int triangleIndex = -1;
  std::array<double,3> barycentric{};
};
```

正式 target spec 非空、ID 唯一、采样点/法线/权重等长、位置/法线有限、法线可归一化、权重非负且总权重 >0。CAD 面采样的三角面片 ID、法向来源、弦高误差和 density 必须写入 `sampling_provenance`；点云法线估计需记录邻域/算法版本；参数曲面需记录参数域与边界。没有 target spec 时只能生成“参考目标”并在报告标为 `reference_only`，不得作为正式检测合格证明。

### 6.2 统一判定顺序

每个 `(target sample, scanner pose)` 走同一顺序，返回完整可审计证据；硬判定不在 Python 重写：

1. 输入有限性/法线合法性/目标 ID：失败 `INPUT_INVALID`。
2. 坐标变换到 scanner frame，检查光轴前方和最小扫描距离：失败 `BEHIND_SENSOR` 或 `BELOW_MIN_SCAN_DISTANCE`。
3. WD/DOF：以点到 scanner 光轴的有效深度和配置 profile 判定；失败 `OUT_OF_DOF`。
4. FOV shape/profile：矩形或圆形统一返回 `fov_margin_mm`/`fov_margin_ratio`；失败 `OUT_OF_FOV` 或 `FOV_PROFILE_OUT_OF_RANGE`。
5. 相机光轴与表面法线夹角、投影/激光方向与表面法线夹角：超 `max` 失败 `INCIDENCE_EXCEEDED`；在 best 到 max 间降级。
6. 投影仪/激光可达和投影侧 FOV；面结构光增加 projector ray shadow；失败 `PROJECTOR_OUT_OF_FOV`、`PROJECTOR_SHADOWED`、`FAN_NOT_REACHED`。
7. 相机/投影仪 ray occlusion：按 `OcclusionPolicy` 和 tolerance 计算；默认 reject，失败 `OCCLUDED`，可容忍时进入质量下降并记录被遮挡比例。
8. 机械臂 IK/关节/外部轴可达：位姿级硬约束，失败 `IK_UNREACHABLE` 或 `AXIS_UNREACHABLE`。
9. 工件/工装/环境/工具/球笼/机器人自碰：静态和段内碰撞，失败 `COLLISION_DETECTED`；当前范围不完整时同时写 `PROOF_INCOMPLETE`。
10. 成像质量（调制度、离焦、分辨率、标定不确定度）和目标公差：质量为 0 失败 `LOW_QUALITY`、`RESOLUTION_INSUFFICIENT` 或 radiometric 原因；否则给质量分数。

Planner 只允许消费已通过 Tracker hard filter、IK、collision 和统一 verdict 的候选；CoverageEvaluator 不把不可见/不可达/碰撞位姿计入分子。若需要诊断完整原因，评估器继续计算并合并 bitmask；若进入安全短路模式，必须记录 `evaluation_short_circuit=true`。

### 6.3 三级分类

- `BEST_MEASURABLE`：所有硬约束通过；WD 位于最佳区或距离最佳不超过配置窗口；相机/投影角度不超过 best；无遮挡或遮挡分数为 0；质量 `q >= qualityBestThreshold`；分辨率满足 target tolerance。
- `DEGRADED_MEASURABLE`：硬约束通过但至少一个软质量项处于下降区（best/max incidence 之间、WD 偏离 best、遮挡在容忍区、质量低于 best threshold 但仍达到 `qualityMinThreshold`）。必须携带阈值证据，不能和最佳可测混淆。
- `UNMEASURABLE`：任一硬约束失败，或成像质量低于最低阈值，或无法证明可达/无碰撞。不可测原因可多选，主因按固定优先级输出。

`qualityScore` 为 `[0,1]`，由距离、角度、遮挡、分辨率和成像预测项按配置权重合成；硬约束失败时仍可保留 raw score，但 `effectiveScore=0`。不可把“几何可测”自动称为“真实测量可用”。

### 6.4 原因 bitmask 与阈值证据

定义稳定 64-bit `MeasurabilityReason`，低位保持旧 reason 映射，新增位不改变既有整数含义：

```text
BEHIND_SENSOR=1<<0, BELOW_MIN_SCAN_DISTANCE=1<<1, OUT_OF_DOF=1<<2,
OUT_OF_FOV=1<<3, INCIDENCE_EXCEEDED=1<<4, PROJECTOR_OUT_OF_FOV=1<<5,
PROJECTOR_SHADOWED=1<<6, OCCLUDED=1<<7, IK_UNREACHABLE=1<<8,
AXIS_UNREACHABLE=1<<9, COLLISION_DETECTED=1<<10, LOW_MODULATION=1<<11,
LOW_CONTRAST=1<<12, SATURATED=1<<13, LOW_QUALITY=1<<14,
RESOLUTION_INSUFFICIENT=1<<15, CONFIG_INCOMPLETE=1<<16,
PROOF_INCOMPLETE=1<<17, CALIBRATION_UNVERIFIED=1<<18,
FOV_PROFILE_OUT_OF_RANGE=1<<19, NO_SURFACE_HIT=1<<20,
BACKEND_PARITY_FAILED=1<<21, INPUT_INVALID=1<<22
```

`ThresholdEvidence` 对每个实际参与判定的阈值记录 `name`, `actual`, `limit`, `unit`, `operator`, `source`, `passed`, `confidence`。例如 `wd_mm=530`, `dof=[350,650]`, `max_incidence_rad=0.785`, `incidence_rad=0.42`, `occlusion_ratio=0.02`, `occlusion_tolerance=0.05`。报告和热图只引用同一份 evidence，不允许报告层重新推导。

### 6.5 热力图数据模型

新增 `HeatmapDataset`，JSON/二进制分离：

```json
{
  "schema_version": "1.0",
  "plan_version": "plan-000042",
  "target_spec_digest": "sha256:...",
  "coordinate_frame": "base",
  "unit": "mm",
  "sample_ids": ["face-A:p000001"],
  "positions_mm": [[1.0, 2.0, 3.0]],
  "normals": [[0.0, 0.0, 1.0]],
  "classification": ["best_measurable"],
  "quality_score": [0.93],
  "reason_mask_u64": [0],
  "primary_reason": ["ok"],
  "best_worst_evidence_index": [0],
  "coverage_count": [2],
  "selected_pose_ids": [["pose-03"]],
  "backend": {"requested": "cuda", "effective": "cuda", "parity": "passed"},
  "sampling_provenance": {"source": "cad_face", "version": "..."}
}
```

大数组可写 `.npz`/二进制 sidecar，但 JSON 必须带 shape、dtype、digest 和索引语义。Open3D 只消费该模型，不重新判定颜色；绿色/黄色/红色只是 UI 映射，机器判定看 classification/reason mask。

## 7. 规划失效、重规划、版本与并发

### 7.1 失效触发矩阵

以下任何语义变化都产生 `STALE`：

- Scanner capability/template：FOV、形状、WD/DOF、倾角、遮挡、分辨率、成像参数、模板 digest、型号/镜头 profile。
- 检测约束：target coverage、position/angular tolerance、sampling density、target spec 或采样/法线版本。
- 工件/工装/环境：CAD digest、网格三角化容差、工件位姿、夹具/障碍/环境实体、碰撞 margin/模型范围。
- 机器人/工具：URDF/DH、关节限位、速度/加速度、工具坐标、flange-to-sensor、球笼几何、Tracker 外参/相机参数、外部轴。
- Planner/Fidelity/backend semantic version、seed、collision mode、RRT 参数、候选生成策略、GPU parity policy。
- 校准状态从 ideal/simulation 变为 calibrated 或反向变化也必须新规划；硬件可信度变化不能沿用旧证据。

纯显示变化（相机视角、图层显隐、动画速度、窗口尺寸）不使计划失效；只改当前动画 playhead 不影响计划。

### 7.2 指纹与缓存

`PlanInputFingerprint` 包含：

```json
{
  "schema_version": "1.0",
  "scanner_capability_digest": "sha256:...",
  "target_spec_digest": "sha256:...",
  "sampling_digest": "sha256:...",
  "workpiece_digest": "sha256:...",
  "cell_environment_digest": "sha256:...",
  "robot_tool_digest": "sha256:...",
  "tracker_digest": "sha256:...",
  "fidelity_digest": "sha256:...",
  "planner_version": "planner-semver+gitsha",
  "backend_semantic_version": "cpu-ref-v1/cuda-v1",
  "seed": 42
}
```

缓存键是 fingerprint + `plan_policy`；缓存命中仍要重新检查当前 export policy 和 simulation verdict，不能以“缓存存在”替代门禁。digest 只来自 canonical semantic JSON，源文件 digest 和 effective digest 分开，沿用 `LoadedConfig.source_file_digests/effective_file_digests`。

### 7.3 状态机

状态：`NO_PLAN` → `PLANNING` → `PLAN_READY` → `SIM_PENDING` → `SIM_RUNNING` → `SIM_PASSED`/`SIM_FAILED`；任何输入变更：`PLAN_READY/SIM_*` → `STALE`；重规划失败：保留旧结果但状态为 `STALE`/`REPLAN_FAILED`，不得把失败的部分结果覆盖当前结果；重规划成功：新结果进入 `PLAN_READY`，旧结果归档为 `superseded`。

脏标记分层：`scanner_dirty`、`target_dirty`、`scene_dirty`、`robot_dirty`、`tracker_dirty`、`planner_dirty`、`simulation_dirty`、`export_dirty`。顶部状态显示最高优先级：`规划失效` > `仿真未通过` > `证据不完整` > `可导出`。每次状态转移写 `AuditEvent`，包括 actor、timestamp、old/new state、changed paths、old/new digest、plan version、reason。

### 7.4 UI 交互

参数改变后顶部显示“Scanner/检测约束/环境已改变，当前规划已失效”；三维视图中旧路径变灰色虚线，站点热图仍显示但标注 `stale`，导出/下发按钮禁用。弹窗提供：

- **立即重规划**：保存当前编辑值，生成 immutable snapshot，启动后台任务；
- **稍后处理**：关闭弹窗，保留 dirty 状态，禁止导出/下发；
- **查看差异**：显示字段、旧/新值、来源、digest 和影响域；
- **取消**：恢复本次未提交编辑到旧值，不产生新 plan；
- **一键重规划**：仅在所有必填参数有效时可用。

规划完成显示 `PlanComparisonViewModel`：旧/新覆盖率、最佳/下降/不可测点数量、路径长度、预计时间、站点数、碰撞命中、不可达数量、proof status、backend/parity、变化百分比和差异点列表。规划任务期间禁止编辑触发第二个可提交任务，允许取消；取消不改变当前旧结果。

### 7.5 并发与提交规则

每次规划分配递增 `generation_id` 和 immutable `PlanInputSnapshot`。worker 只写私有结果；commit 前检查 generation 仍为最新、snapshot digest 仍等于当前编辑后的有效 digest、未取消。非最新结果丢弃并记 `STALE_RESULT_DISCARDED`，不弹误导性成功提示。单进程 GUI 采用一个 planner worker，GPU stream 归该 worker 所有；CLI 可并行多个进程但每个进程独占 backend context。GPU/CPU fallback 发生时不能部分合并两个 backend 的数组。

## 8. 仿真动画与验证门禁

### 8.1 统一 timeline 数据模型

新增 C++/Python 对齐的 `SimulationTimeline`：

```text
SimulationTimeline {
  schema_version
  plan_version
  total_time_s
  sample_times_s[]
  frames[]: {q, external_axes, sensor_pose, link_frames, fov_geometry}
  waypoint_index[]
  measurement_active[]
  coverage_delta[] / covered_sample_ids[]
  measurability_summary[]: best/degraded/unmeasurable counts + reason_counts
  collision_state[]: free/near/hit + source + min_distance_mm
  reachability_state[]: reachable/unreachable + reason
  incidence_state[]: max_incidence_rad, worst_sample_id, warning
  proof_status / proof_limits
  backend/parity metadata
}
```

动画采用固定、确定性的时间采样。路径段时间由 `TimeParameterization` 和机器人/外部轴速度加速度限制计算；没有可信 motion limit 时只能显示 normalized simulation time，并把预计时间标为 assumption。`sample_times_s` 递增、首尾覆盖 `[0,total]`，每帧 q 长度等于 DOF，`sensor_pose == FK(q)+external_axis`。

### 8.2 画面内容

固定图层：机器人本体、扫描器实体、球笼/靶球、工件、工装、环境、Tracker、FOV 视锥或幅面、路径点/段、已覆盖区域热图、最佳/下降/不可测区域、碰撞命中/近碰撞、不可达点、倾角警告。FOV 图元由同一 `ScannerCapability` 生成，不能由 GUI 另算；圆形 FOV 用圆锥/圆盘，矩形用四棱台/幅面。

每帧 HUD 显示当前/总时间、速度、路径点/段、覆盖率、best/degraded/unmeasurable 数、最大倾角、当前 FOV 命中、碰撞状态/最小距离、不可达数量、proof status、backend。实时状态只显示 timeline 已计算证据，不在渲染线程重新执行判定。

### 8.3 控制与视角

纯状态对象 `SimulationState` 提供：播放、暂停、继续、停止/复位；速度快捷值 `0.25/0.5/1/2/4` 和连续 `[0.1,4]` 滑杆；时间进度拖动；单步前进/后退（按时间 sample，另有按 waypoint）；循环播放；当前/总时间；当前路径点/总点数；自由视角、跟随扫描器、俯视、正视。拖动时间轴期间暂停自动播放，松开后仅按用户选择继续。播放停止后复位到首帧，不能把旧帧当作新仿真结果。

视频/截图为可选扩展：截图必须带 plan version、时间、view、backend/proof watermark；视频编码失败不影响核心仿真 verdict，但导出记录 `MEDIA_EXPORT_FAILED`。核心导出不依赖视频。

### 8.4 仿真门禁

`SimulationValidator` 在后台对所有 timeline frames 计算：帧级碰撞、不可达、限位、FOV、WD/DOF、倾角、遮挡、覆盖进度和 warning。`SIM_PASSED` 要求：所有必经帧无硬失败、目标覆盖达到 threshold、碰撞 policy 通过、无未处理不可达/不可测点、timeline 完整、输入 fingerprint 与 plan 相同。若 collision proof 只有当前近似 swept 查询，状态为 `SIM_PASSED_APPROXIMATE` 而不是完整 passed；默认生产 export policy 要求 strict proof，因此仍不能导出。

本设计不声称严格 swept CCD 已实现。当前 `querySwept` 的端点胶囊+中轨迹近似只能作为预筛/诊断；严格 CCD（连续时间扫掠体与三角/BVH 的可靠求交）是独立里程碑，未完成前 `proof_status` 必须为 `approximate`/`partial`，不能改名为 `complete`。

## 9. GPU-first 数据模型、kernel、dispatch 与降级

### 9.1 批量 SoA

选择 Structure-of-Arrays，避免按点 AoS 导致不合并访问；每个 batch 带 `count/offset/ids_digest/coordinate_frame/unit/dtype`：

- `SampleBatch`：`x,y,z,nx,ny,nz,weight,target_index,triangle_index,barycentric`。
- `PoseBatch`：四元数/平移、pose id、candidate index、external axis values、FK/IK flags。
- `TriangleBatch/BvhBatch`：三角顶点、法线、AABB、BVH child/index；静态场景可常驻显存。
- `ScannerBatch`：effective capability scalar/profile、fov shape、WD/DOF/incidence/occlusion thresholds。
- `VerdictBatch`：classification uint8、reason_mask uint64、quality float/double、primary reason、evidence indices、sigma/bias。
- `HeatmapBatch`：按 stable sample id 排序的结果和 coverage count。
- `AnimationFrameBatch`：时间、q、link transforms、scanner pose、FOV bounds、coverage/collision flags。

ID 不在 device 上做字符串操作；host 预先稳定排序并使用整数索引，结果回传后按 index 恢复。GPU 不直接修改 Python 对象。

### 9.2 分层 kernel

按依赖分层，禁止一个巨大 kernel 同时混合不可复现分支：

1. `TransformAndNormalKernel`：pose×sample 变换、法线归一化、有限性标志。
2. `FovWdDofKernel`：矩形/圆形/profile FOV、深度区间、最小扫描距离，输出 margin 和原因。
3. `IncidenceQualityKernel`：相机/投影方向角度、best/max 分档、初始质量。
4. `ProjectorVisibilityKernel`：投影侧 FOV、激光 fan、投影 ray；与 `BvhRaycastKernel` 分离。
5. `OcclusionRaycastKernel`：相机/投影/Tracker 射线，固定 BVH traversal 顺序；先宽相位再精确候选。
6. `ImagingPredictionKernel`：调制度、离焦、相位噪声、协方差/质量；radiometric 模式按 capability 批量执行。
7. `ReachabilityCollisionKernel`：GPU 只做适合批量的候选粗筛/静态 broadphase；IK 主求解和严格 proof 可保留 CPU，不能因 GPU 版本缺失而跳过。
8. `HeatmapReduceKernel`：按 stable sample index 的 best quality、reason OR、worst failure、coverage count；归约采用固定顺序。
9. `AnimationFrameKernel`：批量 FK/工具变换/FOV/状态派生，渲染线程只上传已算好的 frame buffer。

`ComputeKernel` 扩展为上述 semantic kernel；旧的 `kCoverageSample/kVisibilityRaycast/kCollisionBroadphase` 保留兼容。每次 dispatch 返回 kernel name、batch size、stream、device、chunk、elapsed（性能单独记录）、determinism mode 和错误码。

### 9.3 内存、分块、stream 与同步

GPU 内存预算默认为可用显存的 70%，其余保留给 driver/renderer；每个 batch 估算 input + output + BVH + temporary，超过预算按 stable sample/pose 顺序切块。默认 chunk 目标 64K samples 或 8K poses，实际按预算取小值；不得动态改变结果顺序。静态 BVH 和 scanner profile 常驻；样本/结果使用 pinned host memory（若能力探测支持）。

使用三个 stream：`copy_stream`（H2D/D2H）、`geometry_stream`（transform/FOV/incidence）、`visibility_stream`（raycast/quality），通过 CUDA events 建立依赖；host 只在层边界同步：geometry 完成后才启动 visibility，visibility/quality 完成后才归约和提交。不得每个 kernel 后 `cudaDeviceSynchronize()`，也不得在未同步的 device buffer 上读回。

动画实时模式使用双缓冲 frame batch；上一帧仍在渲染时下一帧可在另一个 stream 更新，提交前等待对应 event。GUI/Open3D 线程不能直接持有可变 CUDA context；跨线程只传 immutable CPU view-model 或已完成的 host buffer。

### 9.4 能力探测、OOM、超时和 CPU fallback

能力探测输出：CUDA runtime/driver 版本、device name、compute capability、显存总量/可用量、支持的 kernel、fp64/atomics、最大 batch、编译架构。`USE_CUDA=OFF`、无 runtime、无 device、kernel 未注册均为可解释的 `BACKEND_MISMATCH`；`auto` 选择 CPU 并写 warning，显式 `--backend cuda` 默认失败而非偷偷切换。

- OOM：释放临时 buffer → 减小 chunk → 重试一次；仍失败则 `GPU_OUT_OF_MEMORY`。若 policy `allow_cpu_fallback=true`，从当前 immutable snapshot 全量 CPU 重跑，不接受 GPU partial result；否则规划失败。
- kernel launch/runtime error：记录 kernel/batch/stream/device，销毁当前 GPU context 的本次任务；可恢复策略是 CPU 重跑一次，反复失败为 fatal。
- timeout：每层用 CUDA event + host deadline；超时取消后续 dispatch，partial verdict 不得用于规划。允许 CPU fallback 时重跑；不允许时返回 `GPU_TIMEOUT`。
- parity mismatch：本次 GPU 结果作废，CPU reference 重跑；报告 `BACKEND_PARITY_FAILED`，将 GPU 标记为 disabled for process/run，直到配置/输入变化并重新通过 capability/parity。

### 9.5 确定性与 CPU/GPU parity

确定性要求：输入按 stable ID/index 排序；浮点非有限拒绝；随机 noise 使用 `seed + pose_id + sample_id` 的确定性 counter-based 生成；GPU 归约固定 tree/order，不能依赖未排序 atomic add；wall-clock 不写入轨迹/coverage deterministic JSON。

parity 分三级：

1. **Primitive parity**：旧三类通用 kernel，flags/values/details 完全一致，延续现有 T13。
2. **Stage parity**：Transform/FOV/Incidence/Visibility/Imaging/Heatmap 每 stage 对 CPU reference，对 bool/classification/reason mask 要求逐元素相同，数值按配置 tolerance。
3. **Business parity**：完整 `plan()` 在同一 snapshot 上 CPU/GPU 的 selected pose IDs、Trajectory waypoints、coverage、reason counts、collision/proof status 一致；浮点只允许在 declared tolerance 内，若选择/排序受差异影响则视为失败，不允许“差一点也算”。

`tolerance` 必须记录为报告证据：角度建议 `1e-6 rad`、距离 `1e-5 mm`、quality `1e-6` 仅作为起始工程值，最终需由 golden/property 测试确认；不能把 tolerance 当作硬件精度。完整 CUDA business parity 在门禁前未完成时，GPU 只允许 benchmark/实验模式，不允许生产 export。

### 9.6 性能目标（待实测确认，不是当前能力声明）

目标平台为 RTX 4070 Ti SUPER 16GB/CUDA 12.8；CPU 为 CI 指定 Windows x64 参考机。待建立基线后验收：100 万 sample 的 FOV/WD/DOF/倾角/质量 batch 相对 CPU reference 至少 4x；遮挡/visibility 在 50 万 ray 以上至少 3x；GPU 常驻/分块不超过 70% 显存；动画状态更新在 100K samples 下达到 30 FPS 目标。若实际输入规模/场景使目标不适用，应记录测量值、瓶颈和新的确认指标，不能用“GPU enabled”替代性能证据。

## 10. 接口与数据契约

### 10.1 配置 JSON schema 示例

以下为 schema 2 的 Scanner template 片段；数值是示例/模板默认，不是某型号认证值：

```json
{
  "schema_version": "2.0",
  "template_id": "scanner-area-template",
  "config_version": 3,
  "model_name": "TODO_CONFIRM",
  "sensor_type": "area_structured_light",
  "units": {"length": "mm", "angle": "deg", "time": "s"},
  "fov": {
    "shape": "rectangle",
    "representation": "profile",
    "horizontal_deg": 38.26,
    "vertical_deg": 21.94,
    "reference_working_distance_mm": 490.0,
    "reference_footprint_mm": {"width": 340.0, "height": 190.0},
    "vs_working_distance": [
      {"working_distance_mm": 350.0, "width": 240.0, "height": 130.0},
      {"working_distance_mm": 490.0, "width": 340.0, "height": 190.0},
      {"working_distance_mm": 650.0, "width": 455.0, "height": 252.0}
    ]
  },
  "working_distance": {
    "min_mm": 300.0,
    "max_mm": 700.0,
    "best_mm": 490.0,
    "min_scan_distance_mm": 300.0
  },
  "dof": {"near_mm": 350.0, "far_mm": 650.0},
  "incidence": {"best_deg": 0.0, "max_deg": 45.0},
  "occlusion": {"policy": "reject", "tolerance": 0.0, "margin_mm": 0.0},
  "resolution": {
    "point_spacing_mm": 0.08,
    "lateral_resolution_mm": 0.08,
    "depth_resolution_mm": 0.015
  },
  "extensions": {"structured_light": {"phase_steps": 4}},
  "provenance": {
    "status": "simulation_assumption",
    "source": "TODO_CONFIRM",
    "calibration_id": null
  },
  "audit": {
    "created_by": "placeholder",
    "modified_by": "placeholder",
    "created_at_utc": "2026-12-01T00:00:00Z",
    "modified_at_utc": "2026-12-01T00:00:00Z",
    "change_set": []
  }
}
```

导出 JSON 必须同时有 `capability_digest`、`semantic_digest` 和 `source_digest`；`semantic_digest` 不包含 audit 时间。导入 schema 0.1 通过迁移器进入 schema 2 后再校验，不允许直接把旧 JSON 当新契约。

### 10.2 C++ 类型、序列化和 API

C++ 新增/扩展接口：

```cpp
ScannerCapability ParseScannerCapability(const nlohmann::json&, const std::string& source);
void ValidateScannerCapability(const ScannerCapability&);
nlohmann::json SerializeScannerCapability(const ScannerCapability&);
std::string ScannerCapabilityDigest(const ScannerCapability&);

struct MeasurabilityBatchResult {
  std::vector<MeasurabilityEvidence> points;
  std::string backendName;
  nlohmann::json dispatch;
  nlohmann::json effectiveThresholds;
};
MeasurabilityBatchResult EvaluateMeasurabilityBatch(
    const SampleBatch&, const PoseBatch&, const ScannerCapability&,
    const Scene&, const FidelityProfile&, ComputeBackend&);

struct PlanInputFingerprint { /* fields in §7.2 */ };
struct PlanResult {
  Trajectory trajectory;
  CoverageReport coverage;
  HeatmapDataset heatmap;
  PlanInputFingerprint fingerprint;
  std::string planVersion;
  std::string status;
  nlohmann::json proof;
};
```

所有 `ToJson()` 字段使用 snake_case、带单位后缀；稳定枚举使用字符串，保留 legacy integer reason 字段供旧消费者读取。`Serialize()` 必须是纯函数，不写时间/主机名/绝对路径。长度/数组等长和有限性由 C++ `Validate` 再验一次，pybind 不能只信 Python。

### 10.3 Python/pybind API

pybind 暴露目标（未来实现，不是当前已完成 API）：

```python
cap = core.scanner_capability_from_json(text, source="sensors.json")
core.validate_scanner_capability(cap)
cap_json = core.scanner_capability_json(cap)
cap_digest = core.scanner_capability_digest(cap)

batch = core.evaluate_measurability_batch(samples, poses, cap, scene, profile,
                                          backend="cuda")
plan = core.plan_snapshot(targets, scene, cap, robot, tracker, profile,
                          planner_settings, backend="auto")
report = plan.to_json()
timeline = core.build_simulation_timeline(plan, motion_limits, sim_settings)
```

Python wrapper `scanner_templates.py`、`replanning.py`、`simulation.py` 负责文件/并发/UI model；不得在 wrapper 里复制几何规则。pybind 异常统一映射：`InspectError(code, message, details)` → Python `InspectRuntimeError`，CLI 输出单一 JSON error。

### 10.4 报告字段

`report.json` 增加：

```json
{
  "status": "ok|infeasible|stale|simulation_failed|blocked",
  "plan_version": "plan-000042",
  "input_fingerprint": {},
  "config_provenance": {},
  "scanner_capability": {"id": "...", "digest": "...", "status": "..."},
  "coverage": {
    "global_coverage": 0.98,
    "classification_counts": {"best_measurable": 800, "degraded_measurable": 120, "unmeasurable": 80},
    "reason_counts": {"out_of_fov": 50, "occluded": 30},
    "heatmap_digest": "sha256:..."
  },
  "planner": {"version": "...", "seed": 42, "effective_candidate_count": 32},
  "backend": {
    "requested": "auto", "effective": "cuda", "fallback_reason": null,
    "primitive_parity": "passed", "stage_parity": "passed", "business_parity": "passed"
  },
  "collision": {
    "status": "sampled|approximate|complete",
    "strict_swept_ccd": false,
    "checked_scope": [], "unmodeled_entities": []
  },
  "simulation": {"status": "passed_approximate", "timeline_digest": "sha256:..."},
  "export_gate": {"allowed": false, "blocking_reasons": ["strict_swept_ccd_unverified"]}
}
```

`coverage.json` 保留现有 `global_coverage`、`per_point_best_quality` 等字段，追加 `classification`、`reason_mask_u64`、`threshold_evidence` 和 `heatmap_schema_version`；旧消费者读取旧字段不崩，但不能由旧字段推断新三级状态。

### 10.5 错误码和状态码

错误码稳定、机器可读：

- `CONFIG_INVALID`：类型、单位、有限性、范围或跨字段约束失败；用户修正后可恢复。
- `VERSION_UNSUPPORTED`：schema 太新或无法迁移；需升级软件/手动迁移。
- `TEMPLATE_CONFLICT`/`TEMPLATE_IO_ERROR`：模板并发或文件失败；保留当前内存状态，可重试。
- `TARGET_INVALID`：target spec/采样数组/法线/公差无效。
- `VISIBILITY_FAIL`：Tracker 硬筛失败。
- `IK_UNREACHABLE`/`AXIS_UNREACHABLE`：运动学不可达。
- `COVERAGE_SHORTFALL`：正式目标覆盖未达门槛。
- `COLLISION_DETECTED`：离散/静态检查命中；是否可导出还看 proof policy。
- `PROOF_INCOMPLETE`：碰撞范围或严格 CCD 证据不足。
- `PLAN_STALE`/`PLAN_REQUIRED`：结果不匹配当前 fingerprint 或尚无计划。
- `BACKEND_MISMATCH`：请求后端不可用；`auto` 可转 CPU 并告警。
- `GPU_OUT_OF_MEMORY`/`GPU_TIMEOUT`/`BACKEND_PARITY_FAILED`：GPU 任务失败；按 policy 重跑 CPU 或终止。
- `SIMULATION_FAILED`：timeline 存在硬失败。
- `EXPORT_BLOCKED`：任一导出门禁未通过。
- `CALIBRATION_UNVERIFIED`：只允许仿真/诊断，不允许生产下发。
- `DETERMINISM_VIOLATION`/`INTERNAL`：开发/系统错误，不能降级为可行。

### 10.6 事件和 UI view-model

事件统一为：`CONFIG_CHANGED`、`PLAN_INVALIDATED`、`REPLAN_REQUESTED`、`REPLAN_PROGRESS`、`REPLAN_COMPLETED`、`REPLAN_FAILED`、`OLD_PLAN_SUPERSEDED`、`SIMULATION_STARTED/PAUSED/SEEKED/FAILED/PASSED`、`BACKEND_FALLBACK`、`PARITY_FAILED`、`EXPORT_BLOCKED`、`EXPORT_COMPLETED`。事件包含 `event_id/generation_id/plan_version/fingerprint/timestamp/actor/payload`。

`StudioViewModel` 最少字段：`top_status`、`state`、`dirty_domains`、`active_plan_summary`、`old_plan_summary`、`comparison`、`export_gate`、`simulation_controls`、`timeline_cursor`、`backend_status`、`audit_tail`。DearPyGui callback 只发送 action/dirty flag，不在 callback 线程读取大型场景或执行规划；耗时操作在 pump/worker，延续当前 T17/T18 GUI 约束。

## 11. 测试与验收设计

### 11.1 单元测试

- `ScannerCapability`：每字段类型/单位/有限性、矩形/圆形 FOV、profile 插值、WD/DOF/倾角/遮挡/分辨率约束、旧 schema 迁移、digest 排序稳定性。
- 模板 CRUD：新建/编辑/复制/保存/导入/导出、原子保存、冲突、权限/损坏文件、audit change set、相同语义不同时间 digest 不变。
- target spec：三种 source、ID/法线/权重/公差、参考采样与正式 spec 分离、重复/退化/大数组错误。
- 判定链：每个步骤边界和失败原因，圆/矩形/曲线 FOV，WD/DOF inclusive boundary，best/degraded/unmeasurable，reason OR/primary reason 稳定。
- `HeatmapDataset`：数组长度、sample ID 对齐、序列化/反序列化、单位/坐标系、空目标和无 surface hit。
- state machine：每类输入变化触发 stale，纯 UI 变化不触发，确认/取消/稍后，old plan 保留，latest-wins。

### 11.2 property / fuzz

- 随机有限点/法线/pose：无 NaN/越界访问；FOV 分类在 profile 单调性和刚体变换下保持不变量。
- `quality` 始终 `[0,1]`；增加遮挡/倾角/WD 偏差不应提高 effective quality（除非明确的模式/夹具条件并有证据）。
- target 样本重排只改变索引映射，不改变按 ID 聚合的覆盖率/摘要。
- 重复 plan 相同 seed/fingerprint 逐字节 deterministic artifact；不同 seed 只影响允许的随机阶段。
- chunk size 变化、CPU/GPU batch 分块变化不改变 flags/classification/selected station IDs。
- 配置 patch 的等价 canonical JSON digest 相同；语义字段任何变化 digest 必变。

### 11.3 CPU/GPU parity

按 primitive/stage/business 三层执行：空数组、单点、边界相等、100K/1M 点、大三角网格、多 chunk、圆形 FOV、遮挡、投影 shadow、退化法线、OOM 模拟、kernel error 注入、GPU timeout 注入。逐点对比 flags、reason mask、primary reason、quality tolerance、sigma/bias tolerance；业务级对比 coverage、pose selection、trajectory、collision/proof。任何选择顺序变化都判 parity fail，并测试 CPU fallback 产物。

### 11.4 GPU 性能/显存

真实 GPU job：RTX 4070 Ti SUPER 16GB、CUDA 12.8、目标 compute capability；记录 kernel time、H2D/D2H、stream overlap、peak memory、chunk count、fallback、温度/驱动信息。测试 10K/100K/1M/10M sample、不同三角面数、不同遮挡率和多 pose。显存预算 70% 断言、OOM chunk retry、timeout cancellation、结果无 partial commit。

### 11.5 配置变更失效/规划门禁

逐字段修改 Scanner FOV/WD/DOF/angle/occlusion/resolution、target coverage、target sample、工件/工装、URDF/tool/TCP/tracker、Fidelity/backend/seed，断言 stale 原因和旧路径灰化、导出禁用。仅修改窗口相机/播放速度/图层，不得 stale。并发启动 A/B/C 规划，断言只有最新 generation 可提交；失败/取消不覆盖旧计划。

### 11.6 可检测性、遮挡、碰撞、可达

构造正面/背面、FOV 边界、DOF 边界、最小扫描距离、best/max inclination、投影仪侧 FOV、工件自遮挡、工装遮挡、球笼遮挡、IK 不可达、关节限位、轴限位、静态碰撞和段内碰撞场景。每个场景断言分类、bitmask、阈值证据、热图和覆盖分母正确。对当前严格 CCD 未实现的场景，测试必须断言 proof 为 approximate/partial 且 export blocked，而不是断言 complete。

### 11.7 动画控制

纯 Python 测试覆盖 play/pause/resume/stop/reset、0.25/0.5/1/2/4/continuous、seek、step forward/back、loop、time/waypoint、视角模式、空轨迹/单点/不同 DOF、时间单调和 frame FK 等式。无头 Open3D smoke 验证图层数量、FOV/热图/碰撞/不可达/倾角图层；真实 GUI job 验证 DPG callback 只入队、窗口重开、黑帧/半帧防护、截图 watermark。

### 11.8 导出/回归/CI/环境矩阵

CPU Windows Python 3.13 + CMake/Ninja/MSVC：clean install、全部 Python/native tests、CLI validate/run、重复 hash、许可证/依赖 lock。CUDA job：USE_CUDA ON、sm_89、primitive/stage/business parity、性能/显存。无 GPU job：CUDA request 的结构化 fallback/error。真实 GUI/Open3D job：Open3D 0.20.0、DearPyGui 2.3.1、离屏渲染、交互窗口、截图。硬件/标定 job（若可用）：标定数据、实机输入 schema smoke，不把仿真假设测试当硬件验收。

发布门禁：`plan_status=PLAN_READY`、fingerprint current、formal target spec、coverage 达标、所有硬约束通过、simulation pass、collision proof 满足 policy、GPU parity 通过或允许 CPU reference、calibration status 满足目标环境、无 unresolved blocking warning。否则返回 `EXPORT_BLOCKED`，列出每个阻断原因和可操作下一步。

## 12. 未来实施文件与集成点（本轮不修改）

### 12.1 C++ 文件

- 新增：`cpp/include/inspect/ScannerCapability.h`、`ScannerTemplate.h`、`Measurability.h`、`HeatmapDataset.h`、`SimulationTimeline.h`、`ExportGate.h`；对应 `cpp/src/*.cpp`。
- 扩展：`cpp/include/inspect/Types.h`（枚举/错误码/单位类型）、`SensorModel.h/.cpp`（capability profile/统一 evidence）、`CoverageEvaluator.h/.cpp`（batch verdict/heatmap）、`TrackerVisibilityChecker.*`（统一 evidence/Tracker scope）、`ComputeBackend.h/.cpp`（semantic kernels/capability/fallback/parity）、`CollisionChecker.*`（CollisionModel scope/proof status，严格 CCD 独立接口）、`Planner.h/.cpp`（fingerprint/deadline/stale-safe result）、`Trajectory.h`（只追加不破坏旧字段的 proof/generation/timeline ref）。
- CUDA：扩展 `cpp/cuda/KernelBridge.cu`，必要时新增 `cpp/cuda/*.cu`；不得在 CUDA 中复制 Python 规则，所有 kernel 经 `ComputeBackend`。
- 绑定：`cpp/bindings/bindings.cpp` 新增 capability/template/evidence/heatmap/timeline/gate/diagnostic API，保留当前兼容符号。
- 构建：`CMakeLists.txt` 增加 CUDA source、architecture/feature flags、native tests target；本设计阶段不改。

### 12.2 Python 文件

- 配置/版本：`python/inspect_studio/config.py`、新增 `scanner_templates.py`、`schema_migrations.py`、`fingerprint.py`。
- 规划/报告：`cli.py`、`scenario.py`、`report.py`、新增 `replanning.py`、`simulation.py`、`export_gate.py`。
- GUI/仿真：`sim/studio_state.py`、`studio_gui.py`、`interactive.py`、`trajectory_model.py`、`visualizer.py`；新增 `simulation_state.py`、`simulation_view_model.py`、必要时从大文件拆出 `studio_replan.py`，但必须保持 DPG callback/pump 和现有黑帧恢复边界。
- 取图：`sim/capture_workflow.py` 继续作为纯选择/冻结结果层；站点级 marker visibility 必须与 selected station 同源，不能使用全站点并集。
- 测试：新增 `tests/test_scanner_capability.py`、`test_scanner_templates.py`、`test_measurability.py`、`test_heatmap_contract.py`、`test_replan_invalidation.py`、`test_simulation_timeline.py`、`test_export_gate.py`、`test_gpu_stage_parity.py`、`test_gpu_memory_fallback.py`、`test_gui_simulation_controls.py`；native tests 放 `cpp/tests/` 或 CTest。

### 12.3 配置/构建/文档

- `configs/sensors.json` 迁移为 schema 2 或提供并行 `configs/scanners/*.json`；`cell.json` 增加 explicit tool/fixture/environment/proof policy；`fidelity.json` 增加 quality thresholds/parity tolerance。
- `pyproject.toml`、constraints/lock、CI workflow、`docs/design/02`/`03`/`06` 更新为本设计的 canonical contract；新增 `docs/design/GPU-first-scanner-implementation-plan.md`（实施时拆任务）。
- 所有未来依赖仍须遵守 `docs/开发规则.md` 许可证和来源留痕；本轮不添加依赖。

## 13. 分阶段实施计划、依赖、风险与发布门禁

### 阶段 0：可信基线与契约冻结

依赖：无。交付：clean CPU build、测试/CI 环境、schema 2 草案、错误码/状态/版本契约、现状 golden。门禁：能运行 `inspect_core`、CLI validate/run、现有 CPU regression；未满足不得开始 GPU business kernel。

### 阶段 1：Scanner capability/template/target spec

依赖：阶段 0。交付：能力模型、迁移器、模板 CRUD/audit/digest、explicit target spec、C++/pybind 序列化；单元/property 通过。门禁：旧配置可迁移，正式字段与仿真假设来源分明，所有硬件未确认状态保持 blocked。

### 阶段 2：统一可检测性与热图

依赖：阶段 1、现有 SensorModel/CoverageEvaluator。交付：统一判定链、三级分类、reason mask、threshold evidence、heatmap schema、CPU reference batch。门禁：边界/遮挡/成像/target tests、CPU deterministic、Coverage/Planner 使用同一 verdict。

### 阶段 3：规划失效与重规划闭环

依赖：阶段 1–2、现有 Planner/report/GUI state。交付：fingerprint、状态机、stale triggers、generation/cancel/cache、diff view-model、old path/render、导出门禁初版。门禁：配置/环境/目标/工具变化全覆盖，失败不覆盖旧计划，导出不能绕过 stale。

### 阶段 4：GPU stage kernels 与 parity

依赖：阶段 2 CPU reference、阶段 3 immutable snapshot。交付：SoA/batch、memory budget、streams/events、FOV/WD/DOF/angle/visibility/heatmap/animation kernels、CPU fallback、stage parity。门禁：真实 RTX job、OOM/timeout/fallback、flags/reason/quality tolerance；business parity 未通过时不开放生产 GPU export。

### 阶段 5：完整 timeline 仿真与 GUI

依赖：阶段 3、阶段 2 heatmap、机器人 time parameterization、GPU animation optional。交付：timeline、播放/暂停/seek/step/speed/views、FOV/覆盖/碰撞/不可达/倾角状态、GUI view-model、截图/视频可选。门禁：headless + real GUI matrix，simulation gate 与 report 对齐。

### 阶段 6：碰撞证明与生产发布

依赖：阶段 3–5；若目标要求完整连续证明，必须有严格 CCD 实现和证据。交付：完整 CollisionModel（工件/夹具/环境/工具/球笼/机器人自碰）、严格 swept CCD、proof status、真实标定/硬件可信度门禁、CI/SBOM/license evidence。门禁：strict CCD 通过 property/fuzz，完整 business parity，正式标定数据，导出/下发 policy 全绿。

主要风险：

- **严格 CCD 风险**：当前近似可能漏检长步长/薄障碍；在阶段 6 前必须保持 `partial`，不能以采样通过代替连续证明。
- **GPU 数值/排序风险**：浮点差异可能改变贪心选站；先固定 CPU reference、稳定排序和 stage/business parity，失败即 CPU fallback。
- **显存风险**：大 CAD/高密度采样造成 OOM；预算、分块、常驻 BVH 和可重试策略必须先于性能宣传。
- **仿真可信度风险**：公开参考值/ideal transform/assumptions 会使结果看似精确；报告和 export policy 必须区分 simulation 与 calibrated/production。
- **GUI 回归风险**：`studio_gui.py` 大、Open3D/Filament 有坏帧/半帧历史问题；纯状态/离屏测试先行，回调不得执行重计算。
- **契约兼容风险**：已有 Trajectory/Coverage JSON 和黄金 hash；新增字段只追加，旧字段语义不暗改，所有 hash 变化需单因素归因。
- **许可证/供应链风险**：不新增未经审查的依赖；现有 OCCT/内部资产证据未闭合时发布门禁保持红灯。

## 14. 未决决策

1. 实际 Scanner 型号、镜头/模式、正式 FOV/幅面、WD/DOF、最佳/最大倾角、遮挡容忍和分辨率是否由标定还是厂家 datasheet 提供；在确认前只能 simulation status。
2. FOV 同时提供角度和近远端幅面时的一致性 tolerance 是 `1e-6`、工程 `1e-4` 还是由校准不确定度推导；本设计暂定 `1e-6` 作为软件内部一致性门，需产品确认。
3. “最佳可测/质量下降”的 quality threshold、距离窗口、遮挡评分权重和 target tolerance 的默认 policy；本设计只规定 fail-closed，不替硬件/工艺确认数值。
4. 圆形 FOV 的直径语义是全角、半角还是厂家幅面直径；schema 明确使用 full angle/diameter，但需与型号数据确认。
5. 是否把 projector shadow 作为所有 fidelity 档位硬约束；当前 low 档历史行为关闭部分退化，生产 policy 建议不允许关闭。
6. 完整碰撞范围是否必须包含球笼实体、Scanner 外壳、工装和机器人自碰，以及各实体 CAD/保守包络来源；这是发布门禁决策，不可由设计默认假设。
7. 严格 swept CCD 采用自研凸体/三角网格 CCD、保守细分，还是允许经过许可证审查的库；在决定前不得把现有近似升级命名为 strict。
8. GPU business parity 的数值 tolerance、允许的 CPU/GPU station selection 差异（本设计选择零差异）和真实目标 GPU 架构矩阵。
9. 仿真通过是否允许 `approximate` proof 的内部工程导出；本设计选择：可以生成诊断/内部 artifact，但默认生产导出/下发必须 strict proof。
10. 真实硬件下发协议、控制器接口、速度/加速度/急停/安全认证范围；当前需求只设计离线规划和门禁，不设计现场控制。
11. 计划比较是否保留多版本历史、差异报告的存储周期和审计系统落盘位置。
12. 视频/截图是否进入正式交付；本设计将其作为可选扩展，不影响核心 plan/simulation/export gate。

## 15. 本轮结论与明确边界

本设计完整覆盖 Scanner 参数化、模板生命周期、统一可检测性/热图、规划失效/重规划、全路径仿真控制、GPU-first 数据与 kernel 分层、CPU fallback/parity/内存/同步、接口契约、测试矩阵和分阶段实施计划。它是后续需求文档/开发任务书的冻结候选，不是代码实施报告。

当前项目可以复用的基础包括 C++17/pybind11/JSON 分层、`SensorModel`/`CoverageEvaluator`/`TrackerVisibilityChecker`/`Planner` 接缝、配置 provenance、Open3D/DearPyGui 纯状态测试和通用 CUDA 对拍框架；这些基础不能被解读为本需求已经交付。尤其以下内容在本轮明确保持“未验证/未完成”：严格 swept CCD、完整 CUDA 业务 parity、完整工作单元碰撞实体范围、真实 Scanner/Tracker/机器人标定可信度、真实硬件下发安全性和本机全量构建/GUI/CUDA 验收。

本轮只写设计文档到指定路径，未实施任何源代码、配置、测试、构建或 Git 操作。
