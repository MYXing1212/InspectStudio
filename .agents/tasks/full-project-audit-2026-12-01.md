# InspectStudio 全面工程审计报告

**审计对象**：`e:\Hexagon\InspectStudio` 当前工作区现状
**审计日期**：2026-12-01
**审计模式**：只读；未修改任何源代码、配置、文档或构建产物，未提交、未联网、未重启服务。
**基线**：`master`，HEAD `9b3a712 (T26 GitHub 开源调研落地：手眼标定 + 有效测量覆盖率 + 候选视点生成)`；远端显示 `origin/master` 与 HEAD 相同。

## 一、摘要结论

当前项目已经形成较完整的 C++/pybind11 + Python CLI + Open3D/DearPyGui 仿真架构，且源码中有大量结构化错误码、确定性输出、边界校验与回归测试意图。但当前工作区**不能作为已验证可交付基线**：本机 Python 环境缺少 `pytest`、`inspect_core`、Open3D、DearPyGui、URDF 解析器；PATH 中仅发现 CUDA `nvcc`，未发现 CMake、Ninja 或 `cl.exe`，因此本轮无法执行构建、扩展导入、CLI smoke 或测试套件。

本审计确认的最高优先级问题如下：

1. **碰撞模型覆盖范围不足（高）**：`Scene`/`CollisionChecker` 的几何输入只有工件和 `obstacles`，BVH 也只装载这两类网格；球笼实体、夹具/环境和机器人自碰撞没有进入规划碰撞判定。项目文档还明确承认球笼是视觉件、内核不知其 190 mm 壳体。这会使“轨迹无碰撞”在需求口径下可能是假阳性。
2. **保真度配置存在双解析路径和 fail-open 默认值（高）**：`FidelityProfile` 默认 `fimEnabled=false`、`noncoplanarityThreshold=0.0`、`opticalDegradation=false`；CLI 主路径通过 `MakeFidelityFromConfig` 补充仿真假设，但 `ConfigLoader::BuildKernelParams` 仍直接调用较旧的 `FidelityProfile::FromConfig`，未使用同一补全逻辑。公开绑定的两条路径可能给出不同运行语义，且质量门默认处于放行侧。
3. **多个配置控制项没有真正控制运行（高/中）**：`candidate_pose_count` 只进入报告，候选姿态仍由 `scenario.py` 中固定的 7×2×2 关节格点生成；默认目标采样点是硬编码 3×3；`sampling_density_per_mm2` 只被读入 `KernelConfig`，没有驱动目标采样；`max_planning_time_s` 没有规划超时实现。修改这些配置可能不会改变规划结果，违反配置驱动预期。
4. **当前未提交的取图功能存在站点语义风险（中）**：Studio 取图对所选站点重建了位姿，但 Tracker 预览仍使用 CLI 产生的“所有测量站点可见标志点并集”，而不是当前站点的可见集合；一个在其他站点可见、当前站点不可见的标志点会被错误标成可见。
5. **发布/构建保障缺口（高过程风险）**：没有 `.github/workflows` 或其他 CI 配置，没有锁文件，构建期依赖大量使用开放版本范围；当前没有可执行的本地构建/测试门禁。
6. **许可证证据链尚未闭合（中）**：内部资产授权记录明确写明正式书面授权尚待补齐，当前依据是口头/会话内确认；这与项目硬规则“免费商用闭源可用且留痕”不完全相符。

工作区状态本身也需要单独处理：审计开始和结束时均显示 5 个已修改跟踪文件、2 个未跟踪文件，主要是未提交的 Studio 取图功能及配套文档/测试。本报告没有修改它们，也没有把它们视为 HEAD 已验证内容。

## 二、审计范围、方法与当前工作区状态

覆盖了仓库规则和项目文档、CMake/PEP 517 配置、C++ 数据模型/配置解析/传感器/Tracker/碰撞/规划/CUDA、Python 配置/场景/CLI/报告/目标规格/外部轴编排、Studio GUI/相机仿真、示例配置、测试目录、许可证记录和未完成事项。

已阅读的主要文档包括：

- `README.md`：功能、安装、CLI、配置、产物、许可证与已知环境说明。
- `docs/开发规则.md`：许可证、URDF、尺寸、文献/开源审查等硬规则。
- `docs/requirements/00-需求澄清与决策清单.md`：D1–D15 基线、F01–F18 验收口径和风险。
- `docs/design/01-系统架构与任务分解.md`、`docs/design/02-接口契约与配置规范.md`：架构和接口契约，特别是 fail-closed、配置单一解析源、碰撞和确定性要求。
- `docs/decisions/OPEN-DECISIONS.md`：T17–T26 历史整改、遗留问题和已知限制。
- `docs/许可证审查记录.md`、`docs/内部资产复用授权记录.md`：第三方和内部资产许可状态。
- `CMakeLists.txt`、`pyproject.toml`、`.gitignore`、`third_party/README.md`、`启动InspectStudio.bat`。

审计期间只执行了读取、Git 只读查询、环境查询、依赖一致性查询和 `git diff --check`。没有安装依赖、没有生成 build 目录、没有运行服务器。

## 三、验证命令、结果与限制

### 3.1 已执行命令

| 命令 | 结果 | 结论/限制 |
|---|---|---|
| `git -C "e:\Hexagon\InspectStudio" status --short --branch` | `## master...origin/master`；5 个跟踪文件 modified，2 个未跟踪文件 | 工作区在审计前已脏；不能把这些改动归因于本轮审计 |
| `git -C "e:\Hexagon\InspectStudio" log -1 --oneline --decorate` | `9b3a712 ...` | HEAD 与 `origin/master` 同步 |
| `git -C "e:\Hexagon\InspectStudio" diff --check` | 通过；仅报告部分 LF→CRLF 警告 | 未发现空白错误；换行警告仍应由提交前门禁处理 |
| `python -m pytest -p no:cacheprovider -q` | 失败：`No module named pytest` | 未运行任何测试；没有使用会写 `.pytest_cache` 的方式重试 |
| `python -m inspect_studio --help` | 失败：`No module named inspect_studio` | 当前 Python 未安装项目包，且未设置 `PYTHONPATH=python`/未构建扩展 |
| `python -m pip check` | 失败：已安装的 ROS 相关包缺少 `pyyaml` | 当前环境不是项目隔离环境，存在外部依赖污染；没有修复 |
| `python -c` 模块探测 | `numpy=True`；`open3d=False`、`dearpygui=False`、`pytest=False`、`inspect_core=False`、`urdf_parser_py=False`、`OCP=False`；PIL 当前为 True | 无法执行 Python 集成链；当前 PIL 存在不代表干净安装会有它 |
| `Get-Command cmake,ninja,cl,nvcc` | 只找到 `nvcc.exe`：CUDA 12.8 路径 | 本 shell 不具备 README 所需 CPU/CMake 构建工具路径；未调用安装或 vcvars |
| `git -C ... grep ...` 测试函数计数 | 776 个 `def test_`/`Test` 匹配 | 仅为静态数量，不代表通过；历史文档中的 792 passed / 6 skipped 没有在本环境复现 |

### 3.2 验证限制

- 未运行 `pip install -e .` 或 `pip install -e ".[dev]"`，因为本轮禁止修改环境和生成构建产物。
- 未运行 CMake/Ninja/MSVC 构建；`cl.exe`、CMake、Ninja 未在当前 PATH 中。
- 未运行 `pytest`、CLI、Studio、Open3D 离屏渲染、STEP/IGES 实际导入或 CUDA parity。
- 未联网，因此未重新核验 PyPI、OCCT、外部参考仓库和许可证网页；本报告只审计仓库现有记录与当前源码。
- 未对未跟踪 `sim/capture_workflow.py` 和 `tests/test_t27_capture_workflow.py` 做可执行验证；只做了源码阅读。

## 四、已确认问题

### AUD-001 — 高 — 安全/可靠性/碰撞完整性：规划碰撞范围不满足需求口径

**证据**：

- `cpp/include/inspect/Scene.h:140-161` 的 `Scene` 只包含 `workpiece`、`obstacles`、`ballCageMarkers`、相机和轴；没有球笼实体网格、夹具/环境网格单独字段，也没有 robot self-collision 模型。
- `cpp/src/CollisionChecker.cpp:278-298` 的 `build()` 只调用 `AppendMesh(scene_.workpiece, -1)` 和遍历 `scene_.obstacles`，随后建立 BVH。
- `cpp/src/CollisionChecker.cpp:169-192` 的 `buildLinkCapsules()` 仅根据 `KinematicChain::linkFrames()` 构造连杆胶囊及可选传感器轴向胶囊；没有将球笼实体、相机、夹具或机器人连杆之间的自碰纳入三角/BVH 对象。
- `docs/decisions/OPEN-DECISIONS.md` 的 T21 记录明确写明：球笼是视觉件，规划内核的碰撞检查只用冻结的 tool frame，不知道 190 mm 壳体；深度折叠姿态可能与小臂穿插。
- 需求基线 `docs/requirements/00-需求澄清与决策清单.md` §2 将“机械臂本体、末端、传感器、球笼、外部轴、工件、夹具及环境之间无几何干涉”列为无碰撞定义。

**影响**：规划器返回 `valid=true` 或 `collision_free=true` 时，最多证明胶囊对工件/障碍网格无碰；不能证明需求定义的完整工作单元无碰。球笼与自身小臂穿插、工具与夹具/环境相交、机器人自碰均可能漏报，属于工业测量规划的安全性问题。

**置信度**：高，直接由场景字段和 BVH 装载路径确认；不是猜测。

**整改方向**：先冻结碰撞范围契约，至少把工具/球笼/传感器实体及夹具/环境加入统一 CollisionModel；随后增加 robot self-collision pair 规则、静态和 swept 查询、碰撞来源分类和回归夹具。若暂时只支持工件/obstacles，必须把输出状态和 CLI 文档明确降级为“部分碰撞证明”，禁止继续使用无条件“无碰撞”语义。

### AUD-002 — 高 — 数值正确性/配置解析：FidelityProfile 存在双解析源和 fail-open 质量门

**证据**：

- `cpp/include/inspect/Types.h:176-192` 中 `VisibilityQuality` 默认 `fimEnabled=false`、`logDetFimMin=0.0`、`gdopMax=inf`、`probabilisticVisibilityMin=0.0`。
- `cpp/include/inspect/Types.h:318-326`（当前文件实际对应 `FidelityProfile` 区域）中 `FidelityProfile` 默认 `opticalDegradation=false`、`noncoplanarityThreshold=0.0`。
- `cpp/src/ConfigLoader.cpp:127-167` 的 `FidelityProfile::FromConfig()` 从 `levels[level]` 读取；缺失值直接使用上述宽松默认，不读 `simulation_assumptions.visibility_quality`、`tracker_n_min` 或 `noncoplanarity_threshold_mm`。
- `cpp/src/ConfigLoader.cpp:553-586` 的 `BuildKernelParams()` 直接调用 `FidelityProfile::FromConfig()`，并单独从 `levels.*` 读 `KernelConfig` 阈值；它不是 CLI 主路径使用的 `MakeFidelityFromConfig()`。
- `cpp/src/TrackerVisibilityChecker.cpp:471-536` 的 `MakeFidelityFromConfig()` 另行读取 `simulation_assumptions.visibility_quality` 和仿真假设回退；这两条路径的输入和默认语义不同。
- `cpp/src/TrackerVisibilityChecker.cpp:415-428` 只有 `quality.fimEnabled` 为真才执行 FIM/GDOP 门；`cpp/src/TrackerVisibilityChecker.cpp:374-380` 直接比较非共面阈值，阈值为 0 时对所有非负特征值放行。
- `docs/design/02-接口契约与配置规范.md` §2.0 已明确要求质量门 fail-closed、阈值与配置同源、`FidelityProfile` 只能由一个地方生产，并要求报告中的 effective thresholds 与判决使用同一解析结果。

**影响**：不同 C++/Python API 调用者可能拿到不同 profile；一个直接调用 `build_kernel_params_from_text` 的使用者可能让 FIM/GDOP 和非共面门失效，而 CLI 运行使用另一条路径。验证工具在缺字段时更倾向“通过”而不是“拒绝/明确告警”，可能产生错误合格结论。

**置信度**：高；调用链和默认值均已读到。需要构建后补一条运行时对拍，确认当前绑定暴露的 `KernelConfig.fidelity` 与 `make_fidelity_profile` 的具体 JSON 差异，但问题本身已由源码结构确认。

**整改方向**：删除/改造旧解析路径，使 `BuildKernelParams`、`make_fidelity_profile`、Tracker checker、报告共同调用一个 `ResolveFidelityProfile`；将 fail-closed 默认和 `effective_thresholds` 固化；为每个质量门写“字段缺失、显式关闭、零阈值、仿真假设回退”的负向测试。

### AUD-003 — 高/中 — 配置契约：候选位姿数量、采样密度和规划时限没有真正生效

**证据**：

- `python/inspect_studio/scenario.py:96-100` 定义固定 `_LATTICE_JOINT_0`（7 个）、`_LATTICE_JOINT_1`（2 个）、`_LATTICE_JOINT_2`（2 个）和固定尾部。
- `python/inspect_studio/scenario.py:446-475` 的 `candidate_joint_angles()` 完全按固定格点生成候选，只按关节限位 clamp；没有读取 `config.candidate_pose_count()`。
- `python/inspect_studio/scenario.py:785-824` 的默认目标生成固定使用 `REFERENCE_TARGET_ROWS` 与 `REFERENCE_TARGET_COLUMNS`，即 3×3 点，权重和公差也在代码中固定。
- `python/inspect_studio/config.py:879-888` 只提供 `candidate_pose_count()`/`max_planning_time_s()` accessor；`candidate_pose_count` 后续只在 `python/inspect_studio/report.py:274-277` 作为 `joint_space_lattice` 报告值，`max_planning_time_s` 在源码调用链中没有规划器消费点。
- `cpp/src/ConfigLoader.cpp:562-565` 只把 `sampling_density_per_mm2` 放入 `KernelConfig`，没有看到它驱动目标采样；`cpp/src/ConfigLoader.cpp:113-117` 反而把候选数量和规划时间列为可选占位字段。
- `docs/design/01-系统架构与任务分解.md` §1.4 明确写“配置驱动”，`docs/design/02-接口契约与配置规范.md` §5 将采样密度、候选位姿数和规划耗时列为正式配置字段。

**影响**：用户改变这些配置时可能得到相同候选数量、相同默认目标和无限制规划时长；报告还能显示 `joint_space_lattice: null` 与实际候选数分离，造成“报告记录了配置但运行没有使用”的审计错觉。大模型/Agent 或部署脚本无法通过配置可靠控制计算量和 SLA。

**置信度**：高。

**整改方向**：确定每个字段的唯一语义：候选数应进入候选生成器并报告 effective count；采样密度应只在无 target spec 的参考场景中控制采样，不要与用户显式 spec 冲突；规划时限应贯穿 visibility/coverage/planner/RRT 并以结构化超时状态退出。补充“改变配置→结果/报告确实改变”的契约测试。

### AUD-004 — 高/中 — 发布打包：Pillow 被源码直接使用但没有项目直接依赖声明

**证据**：

- `pyproject.toml:26-38` 的 `[project].dependencies` 声明 NumPy、Open3D、URDF parser、OCP、DearPyGui，但没有 `Pillow`。
- `sim/preview_transform.py:17` 是顶层 `from PIL import Image`；`sim/studio_gui.py:1870-1940`、`sim/camera_sim.py:187-215`、`sim/sensor_views.py:188-295`、未提交的 `sim/capture_workflow.py` 配套 GUI 流程均直接依赖 PIL。
- `sim/studio_gui.py` 多处把 Pillow 视为“declared dependency”的注释依据，但项目 manifest 没有该声明。

**影响**：干净环境中 Open3D/DearPyGui 的传递依赖不保证提供 Pillow；Studio、取图、预览文字/图像转换可能在导入或运行时失败。当前环境恰好 `PIL=True`，不能证明新环境可用。

**置信度**：高（manifest 与直接 import 对比即可确认）；具体某个 Open3D wheel 是否传递 Pillow 未在本轮联网验证。

**整改方向**：将 `Pillow` 作为明确、版本约束的运行依赖；为 CLI headless、Studio 启动、取图导出分别做干净环境 smoke。若确实只想可选化，则所有顶层 import 和功能入口必须一致地降级，并把能力状态写入报告。

### AUD-005 — 中 — 可复现性/溯源：命令行覆盖后每文件 digest 仍是覆盖前内容

**证据**：

- `python/inspect_studio/config.py:1104-1117` 先读取文档并计算 `file_digests[path.name] = _canonical_digest(document)`，之后才在 `load_config()` 中调用 `apply_overrides(documents, overrides)`。
- `LoadedConfig.to_dict()`（`config.py:758-765`）将这些 digest 描述为实际报告使用的配置文件 digest，同时另有 `combined_digest` 基于覆盖后的 `documents`。
- `python/inspect_studio/config.py:725-729` 的类文档也写明 `file_digests` 是“canonical JSON actually used”。

**影响**：使用 `--set` 的报告会同时包含“合并摘要已变化”和“单文件 digest 仍对应原始文件”的混合 provenance。审计人员若按文件 digest 复算，无法得到实际运行输入；重复运行本身仍可能稳定，但溯源语义不正确。

**置信度**：高，代码顺序直接确认。

**整改方向**：明确区分 `source_file_digests`（磁盘原文）与 `effective_document_digests`（覆盖后）；或在覆盖后重算当前字段使用的 digest。报告字段名和文档必须同步，测试覆盖至少两个 root 的覆盖、重复 key 和文件名冲突。

### AUD-006 — 中 — 当前未提交取图功能：单站点 Tracker 可见性被错误地使用为多站点并集

**证据**：

- `python/inspect_studio/cli.py:654-668` 的 `_marker_visibility()` 对所有实际测量站点循环，并以 `visible.update(...)` 合并成一个 `visible_ids` 并集；该结果通过 `_studio_payload` 传给 Studio（`cli.py:1097-1100`、`1131-1157`）。
- `sim/studio_gui.py:1810-1815` 的 `_capture_pose_source()` 在取图时能按选定站点取 `station_link_frames[resolved.station_index]`。
- 但 `sim/studio_gui.py:4579-4583` 的 `_preview_markers()` 对 payload 直接读取 `self.payload.get("marker_visibility")`，不按当前 `frames_override`/所选站点重新求可见集合。
- `sim/studio_gui.py:4705-4724` 随后用这个集合绘制 Tracker 预览；因此“位姿是选定站点、可见集合是所有站点并集”。
- 该功能属于当前未跟踪的 `sim/capture_workflow.py`、`tests/test_t27_capture_workflow.py` 及 `sim/studio_gui.py` 大量未提交改动，不在 HEAD 的已验证历史中。

**影响**：操作员查看某站点的 Tracker 左/右目取图时，可能看到当前站点本应不可见的标志点被标记为可见，误判定位稳定性。取图功能的“来源=规划测量站点”契约不成立。

**置信度**：高。

**整改方向**：把每个测量站点的可见 marker ids 保存在 payload，或在 capture preview 使用与规划相同的 checker/profile/scene 对 selected pose 重新判定；`planner_visible` 与图像投影必须来自同一站点。增加至少两个站点、不同 visible ids 的回归测试。另：`sim/studio_gui.py:4706`/`4723` 的 lens seed 使用 `self.state.station_index`，应改为 capture resolved station index，否则同一站点在不同当前 UI 选择下输出可能不同。

### AUD-007 — 中 — 测试/集成门禁缺失：没有 CI，C++ 只通过 Python 扩展间接验证

**证据**：

- `git -C "e:\Hexagon\InspectStudio" ls-files ".github/*"` 没有工作流文件；仓库也没有 `CONTRIBUTING.md`、锁文件或独立 CTest 配置。
- 59 个测试文件均为 `tests/test_*.py`，源码树没有独立 C++ `*_test.cpp`；Python 测试可覆盖绑定调用，但不能替代编译器 sanitizer、C++ 异常边界、Windows ABI、CUDA 编译矩阵。
- `docs/开发规则.md:35-40` 将许可证扫描 CI 标为“后续任务”；`docs/decisions/OPEN-DECISIONS.md` 的 QA-A8 也记录没有 CI runner，只能作为建议。
- 本轮 `pytest` 因环境缺包无法执行，历史文档中的“792 passed / 6 skipped”无法作为当前工作区证据。

**影响**：PR/提交没有自动阻止构建破坏、接口漂移、许可证红灯、Python 包缺依赖、CUDA/CPU 不一致或未提交生成文件。当前 HEAD 与工作区 UI 增量都缺少可复现的绿灯证明。

**置信度**：高。

**整改方向**：先建立 CPU-only Windows CI（Python 3.13 + CMake/Ninja + clean install + pytest），再加入 `git diff --check`、包导入 smoke、重复运行 SHA256、许可证/SBOM、可选 CUDA job；对 C++ 增加至少 ASan/UBSan 等价的 Windows 检查或 native fixture。

### AUD-008 — 中 — 依赖可复现性/供应链：构建和开发依赖没有锁定

**证据**：

- `pyproject.toml:11-15` 使用 `scikit-build-core>=0.10`、`cmake>=3.20`、`ninja>=1.11`、`pybind11>=2.12,<4`。
- `pyproject.toml:27-40` 使用 `numpy>=2.0`、`pytest>=8`；部分 GUI/运行依赖虽固定，但没有 requirements lock、constraints 文件或 wheel hash。
- `README.md:62-87` 宣称 CMake/Ninja 由 pip wheel 提供和可复现，但开放范围仍允许未来解析到不同版本。

**影响**：同一 commit 可能在 CMake 4.x、pybind11 3.x、NumPy 新版或未来弃用版本上产生不同编译/数值/ABI 结果；项目无法准确重建历史产物，也无法快速排除依赖升级导致的回归。

**置信度**：高。

**整改方向**：为 CPU/CUDA/Studio/开发测试分别生成经过验证的 constraints/lock（含 Python/OS/架构和 hash），依赖升级走定期回归；不要仅用开放下界表达“已验证版本”。

### AUD-009 — 中 — 许可证合规：内部资产正式书面授权尚未补齐

**证据**：

- `docs/内部资产复用授权记录.md:17-18` 明确写“待补手续”，正式书面授权尚未附入；当前 §2 资产依据是“项目所有者已口头/会话内确认”。
- `docs/开发规则.md:31-40` 要求所有代码允许免费商用闭源，且依赖/复用必须有许可证全称、来源和合规留痕。
- `docs/许可证审查记录.md` 对 OCCT 黄灯列出了动态链接、替换和源码获取义务，但本轮没有验证产品分发包是否真的携带对应源码/获取材料。

**影响**：只要 `cpp/src/GeometryPrimitives.cpp` 或其他实现被认定为复用了 §2 内部资产，口头确认不足以支撑外部商业闭源交付的权利链；OCCT 的 LGPL 义务也可能在交付流程中遗漏。

**置信度**：高（文档自承缺项）；具体当前源码与内部资产的逐行相似性未在本轮做版权取证。

**整改方向**：在合并/发布前取得签署版授权并存档，逐个文件记录来源头注；建立第三方清单、SBOM、OCCT 源码/获取方式和用户可替换说明的发布检查项。没有正式授权时仅保留完全重写实现，不扩展复用范围。

### AUD-010 — 低 — 文档/构建配置仍有过期阶段描述

**证据**：

- `CMakeLists.txt:4-17` 的 project description 和注释仍写“T02 core data model / deterministic backend”“no CUDA kernel entity / kernels arrive in later tasks”，但同一文件后面 `if(USE_CUDA)` 明确加入 `cpp/cuda/KernelBridge.cu`，仓库 README/源码已进入 T26/T27 语义。
- `pyproject.toml:43-45` 仍写 `cli.py`“delivered in T05”“skeleton remains installable in T01”，但当前 CLI 已包含 run/validate/schema/calibrate/quality/studio 大量功能。
- `docs/requirements/00...md` §9 的历史文字一处称 12/12 决策，后文又称 15 项 D1–D15；这是历史文档需要标注版本，而不是实现错误。

**影响**：维护者可能按过期阶段说明判断 CUDA/CLI 是否存在，导致错误的构建或审查结论；文档与源码的“哪个是事实”边界变模糊。

**置信度**：高。

**整改方向**：每次任务完成后集中更新阶段性注释；在文档开头注明“历史记录/当前有效”；删除已失效的 T01/T02 描述，保留变更记录而不是让旧状态看起来仍有效。

## 五、需要进一步验证的风险（不要当作已确认 bug）

### RISK-001 — 高 — `querySwept()` 的几何覆盖不是严格 CCD，可能漏掉长步长中间碰撞

`cpp/include/inspect/CollisionChecker.h` 对 `querySwept()` 明确说明：端点胶囊 + 中轨迹近似，长单步的 swept body 仍可能漏检；严格凸包/GJK/EPA 未实现。Planner 文档称通过限制步长和终点 precise 复验来降低风险，但本轮没有构造极端长杆、快速旋转、薄障碍和不同步长的反例，也没有执行测试。需要专项几何 property/fuzz 验证，确认当前默认步长与机器人尺寸在目标工况中不会漏报。

### RISK-002 — 高 — 仿真假设值可能被误解为硬件可信度

`configs/cell.json`、`configs/sensors.json`、`configs/fidelity.json` 大量正式字段为 `null/TODO_CONFIRM`，运行时从 `simulation_assumptions` 补值；README 说会记录 unresolved，但实际规划仍能在假设值下运行。若调用方只读取 `status=ok`/`valid=true`，可能把非实测 Tracker 外参、景深、噪声、光学参数当成硬件结论。需要产品层明确“仿真可行”与“实机验收”的状态分离，并以门禁阻止未标定配置进入生产模式。

### RISK-003 — 中 — C++ 配置文件 BOM 与 Python 配置文件 BOM 行为不一致

`python/inspect_studio/config.py:1048-1053` 使用 `utf-8-sig`，而 `cpp/src/ConfigLoader.cpp:194-207` 直接以二进制读取后交给 nlohmann JSON。绑定主 CLI 通常先由 Python 读取再序列化，因此未必触发；但直接使用 C++ `LoadJsonFile()` 的调用者可能在带 BOM 的 Windows JSON 上失败。需构造 BOM 文件并分别测试两个 API，决定统一入口或明确边界。

### RISK-004 — 中 — Studio 广泛捕获 `Exception` 可能把驱动/生命周期错误降级成“不可用”

`sim/studio_gui.py`、`sim/visualizer.py`、`sim/studio_log.py` 和 `python/inspect_studio/cli.py` 多处用宽泛 `except Exception` 后继续、返回空帧或只写日志。这对 GUI 的抗崩有价值，但也可能吞掉真实资源生命周期、API 版本、数据契约错误。需按“可预期依赖缺失/关闭时序”与“程序错误”分开捕获，并对未知异常提供结构化诊断和测试断言。

### RISK-005 — 中 — 外部轴分片合并需要扩展 property 测试

`python/inspect_studio/object_axis_merge.py` 合并 per-point union、selected pose index、跨分片行程和 coverage curve；实现有大量索引重映射。当前源码已有针对跨分片首点距离的历史修复，但本轮没有运行 `test_t13_object_axis_*`，也没有验证多轴、空 slice、重复 pose、不同可见候选和 `selected_poses` 缺失时的数组长度不变量。该模块应作为独立的可靠性门，不应只依赖默认空轴路径。

### RISK-006 — 中 — CUDA 仅有元素级 parity，不等于完整规划 CPU/CUDA parity

`cpp/cuda/KernelBridge.cu` 当前是 elementwise kernel，`ComputeBackend.cpp` 的 `VerifyCudaFramework()` 只对 3 个通用 kernel 的 flags/values/details 做对拍。完整 SensorModel、CoverageEvaluator、Tracker、Planner、BVH 仍未证明在 CUDA 路径下与 CPU 一致；本轮也没有 CUDA 编译或运行。应将“通用 kernel parity”和“完整业务链 parity”分开命名和门禁。

### RISK-007 — 低 — Studio 大文件和高频渲染仍有维护/性能压力

`docs/decisions/OPEN-DECISIONS.md` 已记录 `sim/studio_gui.py` 约 1544 行、拆分延期且历史覆盖率约 34.5%。T23/T19 也记录 CPU 深度补算约 103–110 ms、转台路径仍可能约 29 ms/帧。T17/T18 已抽出布局和若干泵循环，不能把已记录的优化余量当成已解决。需要在真实 GPU/窗口环境用帧预算、渲染对象数量和内存快照持续验证。

## 六、测试、构建和文档缺口清单

1. **可执行回归缺口**：本机没有 pytest/inspect_core/Open3D/DearPyGui，历史 passed 数无法复现；需要 clean environment 重新建立基线，不能只相信文档数字。
2. **构建矩阵缺口**：CPU-only Windows 构建、CUDA OFF、CUDA ON + sm_89、不同 Python 3.13 wheel ABI 均未在本轮验证；当前 PATH 没有 CMake/Ninja/MSVC。
3. **测试层次缺口**：已有大量 Python/pybind 集成测试，但没有独立 native C++ 测试、sanitizer、压力/模糊测试、超大 mesh 内存上限测试、超长 swept path property 测试。
4. **配置契约缺口**：需要覆盖 `--set` 后 digest、配置控制项生效、旧/新 Fidelity profile 完全一致、仿真假设来源、BOM、NaN/Inf、空 mesh、缺失 collision geometry。
5. **目标输入缺口**：三种 target spec 适配器已有 Python loader，但本轮未执行真实 `inspect_core.TargetNormalizer`；需覆盖退化法向、共线/共面 parametric 输入、极大点集、重复 ID、面积/权重为零。
6. **可视化缺口**：需要真实 DPG/Open3D 环境的启动、预览关闭/重开、窗口 resize、黑帧恢复、取图站点可见性和 PNG 导出回归；未提交 T27 当前不应宣称已通过。
7. **许可与构建产物缺口**：缺少自动许可证扫描、SBOM、OCCT 源码/获取材料的交付检查；应避免把 `*.pyd/*.dll` 等构建物误纳入 release 而没有许可证记录。
8. **文档一致性缺口**：更新 CMake/pyproject 的过期 T01/T02 说明，统一需求文档 D12/D15 计数和当前任务状态，明确“历史整改记录”不等于当前 HEAD 已验证。

## 七、分阶段整改计划（按依赖排序）

### 批次 0：建立可信基线（先于任何修复合并）

- 将当前 5 个 tracked 修改和 2 个 untracked 文件单独标识为工作区增量；不在同一提交中混入无关文档、GUI 和核心算法修复。
- 建立隔离 Python 3.13 环境，按已验证版本安装并锁定依赖；执行 editable build，确认 `inspect_core.version()`、`build_info()`、`import inspect_studio`。
- CPU-only 构建成功后运行全量 pytest，记录真实 collected/passed/skipped；对当前增量单独跑 `test_t27_capture_workflow.py` 与受影响 GUI 测试。
- 生成默认配置的 CLI `validate`、headless `run`、重复运行 hash 对拍；保存不纳入源码的验证证据。

**依赖**：无。后续所有批次均依赖这个可执行基线。

### 批次 1：先修判定正确性和安全边界

- 统一 Fidelity profile 生产/序列化/报告路径，消除 `BuildKernelParams` 与 `MakeFidelityFromConfig` 双源；修 fail-closed 默认；增加 effective thresholds。
- 明确碰撞范围并实现至少一个完整工作单元模型：工件、障碍/夹具、传感器/球笼、外部设备、需要的 robot self-collision；若暂不实现，改结果语义和产品门禁，不能继续把 partial check 当完整 no-collision。
- 对 swept CCD 做极端构型验证；若不能证明当前近似安全，限制最大关节步长/轴步长并在报告中明确“近似预筛”，终验必须有可靠方法。

**依赖**：批次 0 的 native build 和碰撞/可见性测试能运行。

### 批次 2：恢复配置驱动和可审计 provenance

- 让 `candidate_pose_count`、`sampling_density_per_mm2`、`max_planning_time_s` 有单一语义和真实消费点；补配置变更有效性测试。
- 修复 file digest 语义，区分原始文件和 effective override 文档；对 `--set`、自定义 config 路径和同名文件做报告对拍。
- 将正式硬件配置、仿真假设、实机可用性分层；未标定配置只能返回 simulation/infeasible 等明确状态，不能与生产验收 `ok` 混淆。

**依赖**：批次 1 的 profile/collision 语义稳定。

### 批次 3：打包、CI 与质量门

- 在 manifest 中显式声明 Pillow，并对所有直接 import 做依赖审计。
- 建立 lock/constraints、Windows CPU CI、可选 CUDA CI；加 `git diff --check`、clean install、pytest、CLI JSON stdout、hash determinism、license/SBOM 和 artifact scan。
- 加 C++ native tests 或等价 ABI/sanitizer 门，覆盖 `ConfigLoader`, `CollisionChecker`, `TrackerVisibilityChecker`, `SensorModel`, CUDA error path。
- 补正式书面内部授权和 OCCT 交付材料，许可证扫描失败即阻断发布。

**依赖**：批次 0 的安装流程和批次 1/2 的契约稳定。

### 批次 4：Studio 当前增量与性能维护

- 修 T27 取图站点级 marker visibility；为每站点保存 verdict，修 capture seed 使用 selected station；增加双站点差异 fixture。
- 在真实 DPG/Open3D 环境执行窗口、预览、黑帧、resize、取图冻结/导出回归；通过后再纳入主分支。
- 批量化 CPU depth rasterization，继续拆分 `studio_gui.py`，保留 pump/callback 线程边界；用帧时间和内存预算验证，而不是只依赖截图。

**依赖**：批次 0 的 GUI 可执行环境；若取图依赖核心 marker verdict，则依赖批次 1 的可见性接口。

## 八、建议验证门禁

每个核心修复提交至少应满足：

```powershell
# 干净环境中，按项目 README 的安装方式建立/验证环境
python -m pip install -e ".[dev]" --no-build-isolation

# 代码和绑定回归
python -m pytest -q

# 构建产物/包入口
python -m inspect_studio --help
python -m inspect_studio validate --config configs/cell.json

# 默认 CPU headless smoke（写入临时输出目录）
python -m inspect_studio run --config configs/cell.json --robot configs/robot.json --sensors configs/sensors.json --fidelity mid --backend cpu --headless --out <temp-out>

# 可复现性：运行两次后比较 report/trajectory/coverage/uncovered/summary 的 SHA-256
# timing.json 单独标记 deterministic=false，不把它纳入字节相等门

# 重点回归
python -m pytest tests/test_t04_collision.py tests/test_t04_planner.py tests/test_t04_external_axis.py -q
python -m pytest tests/test_t05_config.py tests/test_t05_config_resolution.py tests/test_t05_cli.py -q
python -m pytest tests/test_t13_cuda_parity.py -q
python -m pytest tests/test_t27_capture_workflow.py tests/test_t09_studio_kinematics_ui.py -q
```

上面安装、构建和测试命令**本轮没有执行**，因为会改变环境/生成产物且当前环境缺少依赖；它们是整改后的验证门，不是当前通过证据。CUDA 门禁还需在存在 CUDA 构建扩展和可用 GPU 的机器执行 `--verify-cuda`，并增加完整业务链对拍。

## 九、结论

项目当前最适合被定义为“有大量回归意图和历史整改记录的仿真研发工作区”，而不是“已通过当前环境全量验证的工业交付版本”。最先处理碰撞范围和 Fidelity 双解析，因为它们直接影响合格/不合格判定；随后恢复配置项真实生效和 provenance；再补齐干净安装、锁定依赖、CI、许可证证据；最后合并并验证当前 Studio 取图增量和性能维护。

在上述批次 0–3 完成前，不建议对外宣称：完整无碰撞、实机可信、配置项全部生效、CUDA 完整 parity、或当前 HEAD 全量测试通过。未能在本轮验证的内容已经在“验证限制”和“需要进一步验证的风险”中明确列出。
