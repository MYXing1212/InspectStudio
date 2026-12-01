# InspectStudio — 结构光三维测量路径规划软件

> 阶段状态：**T01–T25 已完成**（构建骨架、内核、评估、规划、CLI、成像、Ribbon 工作台、运动学、3D 场景、审查整改、能力补齐、工件侧转台 + CUDA kernel 实体、RL 策略 + 轨迹时间律、T15 崩溃修复与双击启动脚本、T17 界面/交互全面整改、T18 三层健壮性审查整改、T19 可扫描区域实时高亮、T20 机械臂视觉几何修复、T21 碳纤维球笼实体化、T22 仿真保真度与转台、T23 渲染性能与拖动流畅性、T24 工具坐标系 Gizmo 与轨迹建模、T25 Console 日志窗口 + 半帧撕裂守卫 + 工件盒绕向修复）。全量回归 **818 passed / 6 skipped**（6 skip 为 CPU-only 构建下的 CUDA 对拍）。
> 仓库策略：单仓 monorepo，需求/设计/代码/配置同仓（决策 D10）。
> 技术路线：C++17 算法内核 + pybind11 绑定（`inspect_core`），Python 只做配置、CLI、Agent 契约与 Open3D 可视化（决策 D8）。
> 需求细化：`docs/requirements/00` 为冻结基线（15 项决策），`docs/requirements/01` 为工业级验收矩阵与实现差距分析。

## 1. 目标与范围

以仿真为先：对「机械臂（可带外部轴）搭载结构光传感器 + 球笼标志点 + 固定式双目 Tracker」的测量单元，输入待测特征/待扫区域后，规划出无碰撞、每个检测位 Tracker 均可稳定定位、且测量结果满足全部检测需求的机械臂轨迹。规则/RL 双策略已可注入（`--policy {rule,rl}`）；Agent 工具契约保持预留不变。

**已交付能力一览**（按任务，详见 §4 目录结构与各测试文件）：

| 阶段 | 交付 |
|---|---|
| T01–T02 | 构建链、配置骨架、公共类型、三类检测目标归一化、配置两层校验、CPU 后端 + CUDA 调度框架、URDF/STEP/IGES/STL 场景构建 |
| T03–T04 | 两种结构光覆盖评估、固定式双目可见性前置剪枝、6 轴 + 可插拔外部轴 FK/IK、自研 BVH 碰撞、三层轨迹规划（L1/L2/L3 + RRT-Connect）、完整 pybind11 绑定 |
| T05 | CLI（run/validate/schema）、Open3D 可视化、JSON/Markdown 报告、Agent 工具契约（仅 schema） |
| T06 | 成像正向模型：辐射链、多频相位展开、真实表面求交、确定性噪声、高光拒点，低/中/高三档 fail-closed |
| T07–T11 | Ribbon 工作台、四路相机预览（RGB/灰度/深度/点云）、标准 URDF 工业造型、运动学示教、3D 道具与零件导入、黑屏防护、审查整改（QA verdict=pass） |
| T12 | 三类检测目标命令行可达（`--target-spec`）、外部轴配置接线（`robot.json.external_axes` → 链 + Scene）、工业级需求细化矩阵 |
| T13 | 工件侧转台/导轨（`T_world_object` 变换链 + 显式 opt-in + Python 分片编排，工件轴不进运动链、Planner 零改动）；自研 CUDA kernel 实体（元素级判定、sm_89、三 kernel CPU/CUDA 逐字节对拍 9/9 通过、`--verify-cuda consistent=true`） |
| T15 / T17 | T15：旋转期 Filament 崩溃根治（renderer 零重建 + 帧回退）、Windows 双击启动 bat；T17：界面/交互全面整改——纯函数自适应布局（`sim/studio_layout.py`）、菜单栏顶带让位、3D 画布裁剪填充、四路预览三种排布、中文枚举标签、示教滑块/IK 字段可读性、禁用态可见化、场景树单一数据源、传感器预览隐藏自身外壳、双击复位视角 |
| T18 | **三层（GUI / Python 后端 / C++ 内核）健壮性审查整改**：配置层拒绝 NaN/Inf 与"0 被当缺省"（四元数 `qw=0`、`fov_deg`、轴限位）、BOM 容错、`--set` 不再跨次累积、argparse 错误也走 JSON 信封、跨分片行程不再静默丢弃、`PlanSamples`/`StraightLineCollisionFree` 的 double→int UB 消除、外部轴组合数溢出与 `reserveCount` 越界、CUDA 空 `primary` 维度错配、Tracker 概率哨兵与 `Clamp(NaN)` 导致"全可见"、三角索引越界、位姿矩阵合法性前置校验；GUI 侧把 IK/示教回读移入 `pump()` 命令队列、回收被 X 关掉的预览窗、站姿态回放写回关节角、模式/参数中文化、参数行随面板宽度自适应、预览平移 1:1 跟手 |
| T19 | **被测表面「可扫描区域」实时高亮**：`sim/scan_coverage.py` 逐采样点调用内核 `SensorModel.is_measurable`（与覆盖评估器同一谓词，Python 侧不复制 FOV/DOF/入射角判据）→ 背面剔除 → 可选 CPU 深度缓冲自遮挡 → 按**面积加权**百分比；粗网格自动中点细分到 ≥1500 采样点并用细分网格着色（12 面占位盒不再"只有 8 个色点"）；分快档（~10 ms，随关节拖动实时跟随）/ 精档（+深度缓冲，位姿静止 0.25 s 后补跑一次）两档；新增图层「可扫描区域 (Scan Coverage)」、状态栏占比读数、诊断页原因分解、帮助说明 |
| T20 | **机械臂/道具视觉几何修复**：①Open3D `create_box` 是**角点锚定**（`[0,size]`）而 URDF `<box>` 居中，之前直接 `create_box(*size)` 再接视觉 origin，导致每个盒子整体平移半个尺寸——240 mm 侧板偏 120 mm 变成悬空板、夹爪两指同向偏移挤成一块；改为居中构建（`_centred_box`，与 `scene_props._box` 同一约定）。②`scene_props._place` 让调用方在 `transform` 之外再传一次 `frame[:3,:3]`，实际执行 `R @ [R \| local]`：偏移转一次、顶点转两次，扫描头被甩到法兰侧方 100 mm 处与球笼分离（就是"臂旁飘着的大灰盒"），Tracker 机身相对自身镜头反向；删除该重复参数，帧只有唯一权威。③移除主臂上偏轴 70 mm 的装饰侧板（边缘凸出主臂 12.5 mm，任意相机角度都会被读成飘落板件）。新增 4 条几何约定回归测试，另加 `INSPECT_STUDIO_SCENE_DEBUG=1` 输出每个场景对象的世界包围盒，便于把画面上的一处异常直接对到对象名 |
| T21 | **碳纤维球笼实体化（对标中观 HyperScan）**：原先的球笼是经纬线 `LineSet`，看上去是"完全镂空"的细线球，与产品「新型碳纤维一体化球笼」不符。改为**截角二十面体（buckyball）实体桁架**——60 个节点分布在球面上、90 条实体碳纤维筋条、12 个五边形 + 20 个六边形镂空窗口，每个节点是一个三向节点盘；20 颗琥珀色靶球改为**坐在节点上**（不再浮在理想球面上），并由 6 条放射支臂把球笼栓到扫描头机身（此前球笼只是"套"在机身外面）。半径/标志点数量仍由 config 驱动，标志点数量上限为 60（=节点数），粗杆截面随半径缩放。新增 3 条断言：buckyball 拓扑（V=60/E=90/度数全 3/欧拉 32 面）、标志点落在节点上、支臂确实穿入机身与节点盘 |
| T22 | **仿真保真度与转台整改（Tracker/Scanner 精确成像 + 外部轴仿真）**：①**投影语义统一**——`sensor_views.project_points` 由水平 FOV 改为垂直 FOV（与 `camera_sim.camera_intrinsics`、Open3D `setup_camera` 逐像素一致），新增矩形 FOV（`fov_width_deg`/`fov_height_deg`）参数贯通 `scanner_pointcloud`/`render_pointcloud_image`/`depth_image_from_points`，与内核 `scan_coverage.project` 同焦距同景深；深度缓冲插值改为 **1/z 透视正确**（`camera_sim.depth_from_geometry`、`scan_coverage.rasterise_depth`）。②**测量体积精确化**——`scene_props.measurement_volume_lines` 生成 8 点 12 段矩形视锥棱柱（4 角射线 + 近/远端面），`build_scanner_prop` 改为挂在**真实传感器帧**（法兰 ⊕ `flange_to_sensor`(0,0,120)mm，payload 新增该字段）上随腕部刚性转动，不再每帧 look_at 重瞄工件中心；FOV/DOF 直接取 `sensors.json` 几何（38.26°×21.94°，350–650 mm）。③**Tracker 成像精确化**——双相机使用 cell.json 记录的固定位姿（不再重瞄）、标志点随关节实时更新：示教模式投影 3D 场景同一组球笼靶球（`cage_marker_world_positions` 与 3D 珠点逐点一致），站点模式投影规划器标志点（站点传感器帧）并按其可见性着色。④**Scanner 预览精确化**——相机预览以传感器帧翻转位姿渲染、矩形测量窗口 + 十字线叠加、HUD 实时工作距（中心区中位深度）与覆盖率；点云预览按矩形 FOV+DOF 过滤。⑤**外部轴（工件转台）仿真**——运动学页签新增转台区（启用开关、±180° 滑块、±90°/回零按钮），`StudioState`/`apply_action` 支持 `turntable`/`turntable_toggle`，工件绕地面枢轴（AABB 中心）旋转并贯通 3D 场景、扫描覆盖层、四路预览与状态栏；新图层「工件转台 (Turntable)」+ 转台圆盘道具。新增 14 条保真度断言（投影一致性/矩形过滤/传感器帧合成/标志点跟随/转台旋转/测量窗口像素） |
| T23 | **渲染性能整改（消除卡顿/黑屏，可测区域实时高亮）**：①**预览时间切片**——四路相机预览不再同帧各渲染一次（每路都是 1440×900 全场景离屏渲染，单帧 4 连发是拖动卡顿主因），改为每泵帧至多渲染一路、队列耗尽即停，拖动中每窗口 ~15 fps、静止后一次补全；②**3D 画布 30 fps 重绘预算**——位姿拖动期间重绘节流（`_SCENE_MIN_REPAINT_S`），标志保持置位、下一拍画最新位姿，杜绝事件堆积导致的 DPG 饥饿；③**黑屏根治**——预览渲染失败（GPU 抖动/全黑帧）不再绘制纯黑 fallback，改为保留上一帧并强制主画布重建（此前"偶尔黑屏"即该 fallback 所为）；④**覆盖高亮原位换色**——`_apply_scan_colors` 不再通过失效签名强制全场景重建（此前每次评估都要重铺机械臂/球笼/工件全部几何，~25 次/秒），改为对工件槽位 `remove_geometry`+`add_geometry` 原位换色；⑤**可测区域实时跟随**——扫描评估节流 50→40 ms，配合原位换色，琥珀色「当前位姿可测」高亮以 ~25 Hz 实时追随腕部/转台位姿变化。⑥**关节拖动零重建**——关节角从场景签名中移除（URDF 在位时），拖动时不再 `clear_geometry` + 重铺 76 个对象，改为按 `frame_now @ inv(frame_built)` 对机械臂 31 个 primitive 与扫描头 27 个道具逐个 `set_geometry_transform`（实测 0.16 ms / 57 个对象，顶点与重建结果逐位一致，偏差 0.000000000 mm）；⑦**空帧重试**——检测到全黑帧时先重渲一次再回退上一帧（实测 2/2 恢复），把 Filament 偶发丢帧变成不可见；新增 12 条性能回归断言（切片队列/泵帧预算/失败保留旧帧/原位换色不触发重建/姿态变换不重建/链变化失效/空帧重试/恢复道具重放变换） |
| T24 | **工具坐标系 Gizmo 与轨迹建模（对标工业示教器的笛卡尔拖动）**：①**测量坐标系对象**——在 3D Scanner 测量帧（法兰 ⊕ `flange_to_sensor` 0,0,120mm）处常显 RGB 三轴与字母标注；②**屏幕空间 Gizmo**——画布是 Open3D 离屏渲染 + DPG 纹理，没有场景图编辑器，故手柄**烘焙进像素缓冲**（`sim/tool_gizmo.py`：针孔相机 `GizmoCamera` 与 `setup_camera` 逐像素互逆，拾取/拖动/绘制共用同一组折线），这也让手柄在 `INSPECT_STUDIO_SNAPSHOT` 里可无头验收；③**平移与旋转两种模式**——平移沿帧自身轴解异面直线最近点，旋转用射线/圆环平面求交 + 带符号角；轴与视线近平行时返回 `None` 而不是给出爆炸步长；④**IK 反算跟随**——`RobotKinematics.follow_pose` 单种子、无重启（重启会换肘分支 = 视觉瞬移），并支持 `convergence`（position/rotation/both）与 `tool_offset_mm` 把受控点从法兰移到传感器原点（否则 8° 腕部漂移会让鼠标下的点跑 16mm）；⑤**轨迹点与轨迹组**——`sim/trajectory_model.py`：`TrajectoryPoint`（关节向量 + 16 元位姿）、`TrajectoryGroup`（有序点列，插入越界钳制）、`TrajectoryBook`（多组 + 选中 + 单调 `revision` 作场景缓存键）、`TrajectoryPlayer`（关节空间回放，段时长夹在 0.25–1.6 s）；「添加轨迹点 / 插入轨迹点（落在选中点之后）/ 回该点 / 删除点 / 清空本组 / 新建组 / 删除组 / 回放」全部走 `apply_action`，与规划器的 `Trajectory` 13 键契约完全解耦；⑥**演示臂自由度修正**——原模型 J5 与 J6 **完全同轴**（都绕法兰轴 roll）、J1/J2/J3 轴在零位全平行，雅可比最小奇异值恒为 0（实测秩 4–5，姿态不可达）。改为 **J1 竖直** + **J5 取局部 Y 轴**（只改一个 `<axis>`，不动任何 link origin 与构件朝向，T07 的 DH 链一致性断言全部保留），最小奇异值从 0 提升到 1e-6 量级；⑦**翻译/旋转各自的验收口径**——平移承诺毫米（`convergence=position`，实测 ≤0.3mm、3–4ms/次），旋转承诺姿态（`position_weight=0.05` 把工具点按在 0.2mm 内，姿态残差 1–3.9° 并按实上报 `position_error_mm`，13ms/次），绝不假装两者都完美。新增 46 条断言（投影互逆/拾取模式隔离/眼后无伪命中/拖动沿轴与旋转角/轨迹插入钳制与 revision/回放夹紧/单种子不换分支/工具点偏移受控/画布 cover-fit 映射/轨迹几何归入 path 图层） |
| T25 | **Console 日志窗口 + 半帧撕裂守卫 + 工件盒绕向修复**：①**Console 运行日志窗**（`sim/studio_log.py` + `F2`）——环形缓冲 `LogBuffer`（容量 800、`revision` 单调、`seq` 递增）+ `StderrTee` 镜像 `sys.stderr`（委托 `fileno()`/`isatty()`/`encoding`，Filament/Open3D 的 C 层日志因此也能进窗），窗口按 `revision` 增量追加、`seq` 不连续才重铺尾部 200 行、上限 400 行，级别下拉可过滤，并支持复制全文 / 清空 / 自动滚底；`INSPECT_STUDIO_CONSOLE=1` 启动即开、`INSPECT_STUDIO_LOG_FILE=path` 运行中每 0.5 s 覆写落盘（崩溃或任务管理器结束不会走 `finally`，所以不能只在退出时写）。②**黑屏真因：半帧撕裂**——`render_to_image()` 文档写「阻塞」，实测是「提交渲染 + 读回」之间没有栅栏，读回的是一条尚未写完的 swapchain 图像：整幅全 0（旧 `mean < 1.5` 能抓），或**上半全 0、下半正常**（`mean ≈ 7` 混过旧判据，于是被当成正常帧上传——正是用户截图里的大面积黑屏）。新判据按「任一通道 < 3 的像素占比」判定（纯黑在本场景不可能出现：背景 tone-map 后 (10,14,23)、最暗材质约 (40,44,50)），全场景实测每次读回约 70% 概率损坏；守卫策略改为**每帧只试一次 + 损坏则续期重试**（`_DAMAGE_RETRY_TICKS=6` 次后停手，避免无解驱动把 GPU 钉死），实测完整画面从 3.6 fps 提升到 5.6 fps，且**永不显示损坏帧**，首次绘制就损坏时给纯背景占位而非半帧黑块；快照导出走 `_complete_paint`（最多 8 次）保证交付的是完整帧。③**探测区域高亮的两个真 bug**——`scenario._box_mesh` 的三角形绕向是**朝内**的（签名体积为负），而 `sim/scan_coverage` 的背面剔除用 `n·(sensor−p) > 0`，于是**朝向传感器的一面被剔掉、背面被点亮**，就是「能测的没高亮、测不到的反而高亮」；同时 8 个顶点共享且法线全写死 `[0,0,1]`，而 `Mesh.normals` 被内核射线命中插值使用。改为 **24 顶点（每面独立 4 顶点）+ 精确外法线**：签名体积 +2.4e7（=400×300×200）、三角绕向与储存法线夹角 0.0°、顶面法线恰为 `[0,0,1]`；`vertex_normals` 另加签名体积自检，负体积整体翻转法线，防御任何内向绕向的导入网格。新增 26 条断言（环形缓冲容量/`revision`/`since`/级别过滤/超长截断、tee 行切分与 `fileno` 委托与幂等安装、三类帧判据、撕裂不落画布、损坏续期与停手上限、占位帧不被误判、快照重试、工件盒顶点数/体积/法线夹角、内向网格自动翻转） |

**分阶段项**：工件侧转台、CUDA kernel 已于 T13 实现并验证；RL 策略实体（D6）、轨迹动力学时间律（Q9）已于 T14 实现并验证，四项分阶段能力至此全部落地。全量回归 0 failed / golden 四件套不变。判定依据见 `docs/requirements/01-工业级需求细化与差距分析.md` §4；V-1/V-2 仍为内部工程风险项，留在 `docs/decisions/OPEN-DECISIONS.md`。

## 2. 环境准备

| 项目 | 要求 / 已验证环境 |
|---|---|
| Python | 3.13.14（要求 `>=3.10`） |
| 编译器 | VS2022 Community + BuildTools；MSVC 工具集 14.29.30133 / 14.44.35207 可用 |
| CMake / Ninja | **无需系统安装**，由 pip wheel 提供（架构 §1.3 首选方案） |
| Git | 任意现代版本（已验证 2.55.0） |
| 可选 GPU | RTX 4070 Ti SUPER / CUDA 12.8（sm_89）；`USE_CUDA=ON` 编译自研 kernel 实体（默认 OFF，CPU-only 交付）；三 kernel CPU/CUDA 逐字节对拍已通过 |

> `cl.exe` 不在 PATH：CMake 通常能自动发现 MSVC；若报找不到编译器，先运行 `vcvars64.bat` 再构建。

## 3. 安装

### 3.1 一次性环境设置（Windows / Git Bash）

```bash
# Bash 工具 PATH 残缺时补齐；同时清空宿主注入的 PYTHONPATH 安全垫片
export PATH="/c/Windows/System32:/c/Windows:/c/Users/10106/.workbuddy/binaries/PortableGit/versions/current/usr/bin:$PATH"
export PYTHONPATH=

# C: 空间紧张，所有下载/缓存/临时文件放到 E:
mkdir -p /e/tmp /e/pipcache
export TMPDIR="E:/tmp" TEMP="E:/tmp" TMP="E:/tmp"
export PIP_CACHE_DIR="E:/pipcache"
export PIP_INDEX_URL="https://mirrors.aliyun.com/pypi/simple/"
```

> **不要只用清华源**：清华源没有 open3d。open3d 固定 `0.20.0`，已验证有 `cp313-cp313-win_amd64` wheel。

### 3.2 构建与安装

```bash
# 构建期依赖（也可由 PEP 517 隔离环境自动拉取）
python -m pip install cmake ninja scikit-build-core pybind11

# 一步完成 CMake 配置 + 编译 + 安装（可编辑安装）
python -m pip install -e .
```

CUDA 分支（自研元素级 kernel 实体，默认 OFF，CPU-only 交付；需 CUDA 12.8 + sm_89 或按 GPU 覆盖架构）：

```bash
# VS2022 生成器 + 显式 nvcc（本机同时装有 VS2026 Insider，CUDA 12.8 不支持，须指定 VS2022）
SKBUILD_CMAKE_DEFINE='USE_CUDA=ON' \
CMAKE_GENERATOR='Visual Studio 17 2022' \
CMAKE_CUDA_COMPILER='C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/bin/nvcc.exe' \
python -m pip install -e . --no-build-isolation
# 其他 GPU 可覆盖架构：追加 -DCMAKE_CUDA_ARCHITECTURES=75（默认 89）
```

运行期：cuda=ON 版 `.pyd` 动态链接 `cudart64_12.dll`（不打包进 wheel），需 CUDA `bin` 目录在 DLL 搜索路径中；加载前用 `os.add_dll_directory(r"...\CUDA\v12.8\bin")` 注册。验证：`--backend cuda --verify-cuda` 应输出 `consistent: true`；`pytest tests/test_t13_cuda_parity.py -q` 在 ON 构建下 9/9 通过，CPU-only 下 6 例优雅跳过。

若需单独补装可视化依赖：

```bash
python -m pip install "open3d==0.20.0" -i https://mirrors.aliyun.com/pypi/simple/
python -m pip install -e ".[dev]"   # pytest 等开发依赖
```

## 4. 目录结构

```
InspectStudio/
├── docs/
│   ├── requirements/00-需求澄清与决策清单.md   # 需求基线 + D1–D12
│   └── design/
│       ├── 01-系统架构与任务分解.md             # 架构、类图、T01–T05
│       ├── 02-接口契约与配置规范.md             # T01：接口/配置字段字典
│       └── 03-轨迹规划层设计.md                 # T04-2：轨迹契约与三层规划方法论
├── cpp/include/inspect/                         # T02：Types / Scene / DetectionTarget / ComputeBackend / ConfigLoader
│                                                # T03：SensorModel / CoverageEvaluator / TrackerVisibilityChecker / KinematicChain
│                                                # T04-1：GeometryPrimitives / CollisionChecker
│                                                # T04-2a：Trajectory / Planner
│                                                # T06-P0-a1：Imaging（成像骨架 / V9-c1 / fail-closed）
├── cpp/src/                                     # T02：DetectionTarget / ConfigLoader / ComputeBackend
│                                                # T04-1：GeometryPrimitives / CollisionChecker
│                                                # T04-2a：Planner
├── cpp/bindings/bindings.cpp                    # T01 最小集 + T02 契约子集 + T03 评估内核 + T04-1 碰撞内核 + T04-2a 规划层
├── python/inspect_studio/__init__.py            # T01：包初始化与版本号
├── python/inspect_studio/config.py              # T05：配置加载 / 点路径覆盖 / 结构校验
├── python/inspect_studio/scenario.py            # T05：确定性参考场景装配（配置 → 内核对象）
├── python/inspect_studio/cli.py                 # T05：离线 CLI（run / validate / schema）
├── python/inspect_studio/report.py              # T05：结果导出（JSON + Markdown，字节可复现）
├── python/inspect_studio/agent.py               # T05：Agent 工具契约（仅 schema，D12 预留）
├── python/inspect_studio/__main__.py            # T05：python -m inspect_studio 入口
├── configs/                                     # T01 骨架 + T02 参考值回填 + T04 碰撞段
│   ├── robot.json
│   ├── sensors.json
│   ├── cell.json
│   ├── fidelity.json
│   └── demo_arm.urdf                             # T07：6 轴演示 URDF（仿真示意几何，非型号参数）
├── sim/scene_builder.py                         # T02/T10：URDF / OCP B-rep / Open3D 场景构建与零件导入
├── sim/scene_props.py                           # T10：Tracker 机身/支架、末端 Scanner 与视锥 3D 道具
├── sim/visualizer.py                            # T05：Open3D 离屏可视化 + T06-UI：交互式窗口（图层/回放/档位）
├── sim/interactive.py                           # T06-UI：纯交互状态层（无 Open3D 依赖，可单测）
├── sim/studio_gui.py                            # T07/T08/T17：Ribbon 工作台（页签/控件/四路预览 + Open3D 离屏 3D + 轨道交互 + 自适应布局接线）
├── sim/studio_layout.py                         # T17：自适应布局纯函数模块（三栏分栏 / 3D 画布裁剪 / 预览排布 / 视口规划，无 GUI 依赖）
├── sim/studio_state.py                          # T07/T08：Ribbon 纯状态层（含预览模式与叠加开关，可单测）
├── sim/urdf_visual.py                           # T07/T08/T09：URDF <visual> 多原语 industrial 造型 / 材质色解析
├── sim/robot_kinematics.py                      # T09：标准 URDF FK / 阻尼最小二乘 IK / 限位 / 示教插值
├── sim/sensor_views.py                          # T07：确定性采样点云与基础投影工具
├── sim/camera_sim.py                            # T08：相机画面处理 / 双目识别匹配 / RGB-灰度-深度-点云模式 / CPU 深度光栅化
├── sim/scan_coverage.py                         # T19：可扫描区域高亮（内核判据逐点求值 / 背剔除 / 深度缓冲自遮挡 / 面积加权 / 三档采样，无 GUI 依赖）
├── sim/tool_gizmo.py                            # T24：工具坐标系 Gizmo（针孔相机互逆 / 手柄几何 / 拾取 / 拖动求解 / 像素合成，纯 numpy+PIL）
├── sim/trajectory_model.py                      # T24：示教轨迹模型（点 / 组 / 多组簿 + revision + 关节空间回放，无 GUI 依赖）
├── sim/studio_log.py                            # T25：Console 日志缓冲（环形缓冲 + revision / stderr 镜像 tee / 级别过滤，纯标准库可单测）
├── tests/test_t02_contract.py                   # T02：契约与确定性测试
├── tests/test_t03_core.py                       # T03：传感器 / 覆盖 / 可见性 / FK-IK
├── tests/test_t04_collision.py                  # T04-1：几何原语 / BVH 对拍 / 三档精度 / CCD
├── tests/test_t04_planner.py                    # T04-2a：轨迹契约 / L2 排序 / L3 分段碰撞
├── tests/test_t04_external_axis.py              # T04-2c：外部轴离散化 / 扩展空间插值
├── tests/test_t05_config.py                     # T05：配置校验 / 覆盖 / 场景确定性
├── tests/test_t05_cli.py                        # T05：CLI 闭环 / 退出码 / 字节可复现 / 截图
├── tests/test_t05_agent_contract.py             # T05：Agent 工具 schema 与"仅契约"闸门
├── tests/test_t06_interactive.py                 # T06-UI：纯交互状态转移单测
├── tests/test_t06_interactive_view.py            # T06-UI：假窗口驱动的 GUI 接线单测
├── tests/test_t06_interactive_cli.py             # T06-UI：CLI 档位重规划接线单测
├── tests/test_t06_imaging_geometry.py            # T06-P0-a1：扇面标签修正的集合相等（V3a）
├── tests/test_t06_imaging_config.py              # T06-P0-a1：frame_width_station 站位语义（V9-c1）
├── tests/test_t06_imaging_failclosed.py          # T06-P0-a1/b：fail-closed 入口与几何代理等价性
├── tests/test_t06_p0b_radiometric.py             # T06-P0-b：辐射链幂律 / 点帧一致 / 退化单调
├── tests/test_t06_p0c_config_backfill.py         # T06-P0-c：imaging.* 溯源 / 正式字段优先 / radiometric 默认
├── tests/test_t06_p1_unwrap.py                   # T06-P1：多频外差 / Gray 码字 / U4–U6 展开判据
├── tests/test_t06_p2_scene_surface.py            # T06-P2-a：真实表面求交 / kSceneSurface / no_surface_hit / standoff 中位数
├── tests/test_t06_v6d_noise.py                   # T06-P2-b：tag 派生噪声流 / Box-Muller / Cholesky / 协方差分布门
├── tests/test_t06_p2c_specular.py                # T06-P2-c：Phong 半角叶瓣高光拒点 / 档位门 / 失败码映射
├── tests/test_t07_studio_state.py                # T07：Ribbon 状态转移 / 参数待应用语义（7 条）
├── tests/test_t07_urdf_visual.py                 # T07：URDF visual 解析 / mm 换算 / link 网格（7 条）
├── tests/test_t07_sensor_views.py                # T07：Tracker/Scanner 合成图像与点云确定性（8 条）
├── tests/test_t07_studio_cli.py                  # T07：--studio / --urdf / --views 与重规划接线（4 条）
├── tests/test_t08_camera_sim.py                  # T08：相机内参/畸变、双目识别匹配、深度与四模式切换（11 条）
├── tests/test_t08_studio_preview_modes.py        # T08：预览模式/识别叠加开关的 GUI 接线（2 条）
├── tests/test_t09_robot_kinematics.py            # T09：标准 URDF FK / IK / 限位 / 连杆连接性（10 条）
├── tests/test_t09_studio_kinematics_ui.py        # T09：关节滑块 / TCP 读数 / 示教点 / 演示运动（11 条）
├── tests/test_t10_studio_scene_upgrade.py        # T10：传感器道具 / 零件导入 / 黑帧恢复 / 常驻树（8 条）
├── tests/test_t17_studio_layout.py               # T17：自适应布局 / 组开关 / 禁用态 / 传感器预览隐藏外壳（63 条）
├── tests/test_t18_robustness.py                  # T18：配置/CLI/编排层健壮性（NaN、fov=0、BOM、跨分片行程等，18 条）
├── tests/test_t18_gui_regressions.py             # T18：GUI 命令队列 / 窗口回收 / 站姿态回写 / 参数行自适应（10 条）
├── tests/test_t19_scan_coverage.py               # T19：传感器几何等价性 / 三档采样 / 背剔除与遮挡 / 面积加权 / 图层与节流接线（18 条）
├── tests/test_t22_simulation_fidelity.py         # T22：投影语义一致 / 矩形 FOV / 传感器帧合成 / 标志点跟随 / 转台旋转 / 测量窗口像素（14 条）
├── tests/test_t23_render_performance.py          # T23：预览切片队列 / 泵帧重绘预算 / 失败保留旧帧 / 覆盖高亮原位换色 / 姿态零重建（12 条）
├── tests/test_t24_tool_gizmo.py                  # T24：Gizmo 投影/拾取/拖动、IK 单种子跟随、轨迹模型与回放（46 条）
├── tests/test_t25_console_and_frames.py          # T25：日志缓冲/stderr tee、损坏帧判据与守卫、工件盒绕向与法线（26 条）
├── third_party/                                 # 离线构建所需绿灯头文件（Eigen / nlohmann-json）
├── CMakeLists.txt                               # C++17 + pybind11 + USE_CUDA + EIGEN_MPL2_ONLY
├── pyproject.toml                               # PEP 517, scikit-build-core
└── README.md
```

T04-2a/2b/2c 已交付：三层轨迹规划（L1 站点选择重放 / L2 站点排序 / L3 段内路径），L3 含关节空间直线插值 + 碰撞二分定位、双向 RRT-Connect + 捷径平滑回退（`stage=T04-2b` 起），以及外部轴离散化（`stage=T04-2c`，`docs/design/03` §6）。`python/inspect_studio/` 的 CLI/报告/Agent 契约与 `sim/visualizer.py` 已随 T05 交付。

## 5. CLI 用法（T05 已交付）

```bash
# 一条命令完成：配置 → 场景 → 可见性剪枝 → 覆盖 → 规划 → 碰撞 → 导出/截图
python -m inspect_studio run \
  --config   configs/cell.json \
  --robot    configs/robot.json \
  --sensors  configs/sensors.json \
  --fidelity mid \
  --backend  cpu \
  --verify-cuda \
  --out      results/
```

- `python -m inspect_studio` 与 `inspect-studio`（`pyproject.toml` 声明的入口点）等价；`python -m inspect_studio.cli` 亦可。
- **stdout 只输出一份 JSON**（成功为报告、失败为结构化错误），可 `| jq`；人读日志与规划摘要行都走 stderr。
- 常用参数：`--fidelity low|mid|high`（档位切换）、`--backend cpu|cuda`、`--sensor area_structured_light|multi_line_structured_light`、`--target-coverage 0.95`、`--set robot.collision.safety_margin_mm=8`（点路径覆盖，`ROOT` 取 `cell|robot|sensors|fidelity`）、`--headless`（不弹窗，仅导出）、`--screenshot PATH`、`--visualize`。

- **三类待测输入（`--target-spec PATH`，T12）**：默认不指定时仍走参考 3×3 靶标（保证 golden SHA256 不变）。指定 JSON spec 后由 C++ `TargetNormalizer` 的三个适配器驱动，格式见 `python/inspect_studio/target_spec.py` 顶部文档与 `tests/test_t12_capability_integration.py`；`source_kind` 取 `cad_face` / `point_cloud_region` / `parametric_feature`，可在一个 spec 中混用多个目标。规格细化见 `docs/requirements/01` §2.2。
- 档位阈值（含可见点数下限 `tracker_n_min`）**只走配置**：`--set fidelity.levels.mid.tracker_n_min=99` 由内核 `make_fidelity_profile_json` 的档位解析生效，优先级为 `fidelity.json` 档位值 > `simulation_assumptions` 回退 > 内置默认；CLI 不再提供覆盖同一字段的开关，避免出现两条优先级不明的路径。
- `--out DIR` 产出：`report.json`、`trajectory.json`、`coverage.json`、`uncovered_points.json`、`timing.json`、`summary.md`、`scene.png`。除 `timing.json`（墙钟耗时归因，标注 `deterministic=false`）外，同一配置两次运行**逐字节相同**。
- 其他子命令：`python -m inspect_studio validate`（只做配置校验并打印溯源摘要）、`python -m inspect_studio schema`（打印 Agent 工具 schema，仅契约不实现）。

### 5.1 交互式可视化（`--visualize`）

`--visualize`（且未加 `--headless`）打开 Open3D 交互窗口。窗口内的操作只改变**显示**，不触碰规划判决；档位切换是唯一会触发重新规划的按键，且只有重规划成功才更新显示档位，失败时保持原场景并拒绝该请求。

| 按键 | 功能 |
|---|---|
| `1`–`8` | 切换工件 / 障碍 / 机械臂 / Tracker / 标志点 / 覆盖热图 / 轨迹 / 站点的显示 |
| `0` | 全部显示 / 全部隐藏 |
| `←` / `→` | 上一个 / 下一个检测站点（机械臂骨架随站点姿态更新） |
| `Space` | 播放 / 暂停站点回放（约 0.4 秒每站，循环） |
| `F1` / `F2` / `F3` | 请求 low / mid / high 档位：重新规划成功后刷新场景，失败则拒绝并保留原档位 |
| `R` | 重置视角 |
| `H` | 打印按键说明到 stderr |

无显示器或窗口创建失败时，CLI 记录 `visualization.status = "degraded"` 及原因，并继续走 `--screenshot` / `--out` 的离屏导出，不假装交互成功。交互结束时报告的 `visualization.interaction` 记录最终状态快照（图层开关、站点索引、档位及是否生效），便于回放问题定位。

### 5.2 Ribbon 工作台（`--studio`，T07 起）

**Windows 双击启动**：直接双击项目根目录的 `启动InspectStudio.bat`。脚本会切换到项目根目录、按优先级查找带齐依赖的 Python 解释器（`INSPECT_STUDIO_PYTHON` 环境变量 → `.venv` → PATH 中的 `python` → `py -3.13` → 常见 3.13 安装路径），每个候选都做真实 import 自检（内核 pyd 是 cp313 专用），选中后启动下面的 Ribbon 工作台命令。可用 `启动InspectStudio.bat check` 只做环境检查而不打开界面。

手动命令行等价形式：

```bash
python -m inspect_studio run --config configs/cell.json \
  --studio --urdf configs/demo_arm.urdf \
  --views tracker_left tracker_right scanner_camera scanner_pointcloud \
  --out results/studio
```

- 顶部为菜单，中间从左到右依次是 **3D 场景 / 常驻场景树 / 控制面板**，控制面板含五个页签：**规划**、**视图**、**URDF**、**运动学**、**诊断**。中文界面使用 26 px 微软雅黑（可用 `INSPECT_STUDIO_FONT_SIZE` 覆盖）与放大后的控件间距/命中区域，高 DPI 桌面上可直接阅读。参数控件改动后标记为“参数待应用”，只有点“重新规划并应用”且规划成功才刷新场景；失败保留当前场景。
- **自适应布局**（T17）：所有尺寸由 `sim/studio_layout.py`（纯函数、53 条纯函数单测、不 import GUI）按视口 client 尺寸算出，三栏在任何宽度下都不溢出；菜单栏占用的顶部条带由 `reserve_top` 让出，不会再压住 3D 面板第一行；3D 画布填满面板并用 `uv_min/uv_max` 居中裁剪，既不留黑带也不拉伸。四路预览窗口按屏幕宽度自动选择 **底部单排条 / 右侧 2×2 墙 / 屏内浮动**，任何时刻都在屏幕内。
- **快捷键**：`F1` 帮助（打开真实说明窗口）· `F2` 打开/关闭 Console 运行日志 · `F5` 重新规划并应用 · `F7` 导入零件 · `F8` 复位视角 · `F9` 播放/暂停回放；在 3D 区域**双击**也可复位视角（视口级 handler，pump 内做命中测试，双击滑块/树不会动相机）。所有按键只把动作入队，实际执行统一在主渲染循环里，绝不在 DPG 回调线程操作 GPU 或弹窗。
- **Console 运行日志窗**（T25，`F2`）：一个独立的可关窗口，实时显示本进程全部日志——工作台自身的事件（工作台就绪 / 扫描高亮几何 / 覆盖率变化 / 渲染帧损坏）与 **`sys.stderr` 的全部内容**（Filament 与 Open3D 的 C 层输出、DPG 警告、内核日志），排查问题时不必再开终端。顶部是级别下拉（全部 / 信息以上 / 警告以上 / 仅错误）、自动滚底勾选与「复制全文 / 清空 / 关闭」；底部一行显示总条数与警告/错误计数。数据源是 `sim/studio_log.py` 的环形缓冲（容量 800 条，纯标准库、可无头单测），窗口只在 `revision` 变化时增量追加（0.2 s 节流），`seq` 不连续才重铺尾部，超过 400 行收回到 200 行，因此长时间运行也不会拖慢渲染。`INSPECT_STUDIO_CONSOLE=1` 启动即打开；`INSPECT_STUDIO_LOG_FILE=path` 会把同一份日志在**运行中每 0.5 s 覆写**到文件——崩溃和任务管理器结束都不会走 `finally`，只有持续落盘才能在事后拿到现场。
- **黑屏守卫与「半帧撕裂」**（T25）：`render_to_image()` 的文档写「阻塞直到返回图像」，但这台机器上的 Filament/Vulkan 读回并没有等渲染写完，实测**约 70% 的读回是损坏的**——要么整幅全 0，要么上半全 0、下半正常。后者平均亮度 ~7，能骗过旧的「全黑」判据，于是被当成正常帧贴上画布，就是用户看到的「大面积黑屏」。现在每帧都按「任一通道亮度 < 3 的像素占比」验帧（纯黑在本场景不可能出现：背景 tone-map 后是 (10,14,23)、最暗材质约 (40,44,50)），损坏的帧**永不上画布**：立刻重试一次，仍坏就保留上一帧完整画面并把本帧标记为脏、下一拍再试（最多连试 6 拍后停手）；连一帧完整的都没有时（新开会话），画布给的是纯背景而不是半帧黑块。实测完整画面从 3.6 fps 提到 5.6 fps（把算力花在帧数上而不是同一毫秒内连试三次）。「诊断」页新增一行「读回：N 帧 · 损坏 M（X%）· 停留旧帧 K」，`INSPECT_STUDIO_SNAPSHOT` 导出也走最多 8 次重试，保证交付的快照是完整帧。
- **场景树常驻面板**（参考 InspectPlanner 的 Workcell Tree）：按 **机械臂 / 检测场景 / 传感器 / 轨迹 / 参考系** 分组列出所有场景对象，始终显示在 3D 画布右侧、无需切换页签。每个叶节点带可见性勾选（与「视图」页签图层双向同步）与点击选中（在 3D 视口中以轻微自发光高亮对应图层）。面板顶部即「导入零件…」入口。纯状态逻辑在 `sim/studio_state.py`，无 GUI 可测。
- **工具坐标系 Gizmo 与轨迹建模**（T24）：3D Scanner 的**测量坐标系**上常显 RGB 三轴（X/Y/Z 字母标注），运动学页签可切「平移 / 旋转」两种 Gizmo——拖箭头沿该轴移动工具坐标系、拖圆环绕该轴旋转，鼠标每移动一像素都经 `RobotKinematics.follow_pose`（单种子、无随机重启，因此不会忽然换肘分支）反算关节角，机械臂实时跟随。手柄是**烘焙进渲染像素缓冲**的覆盖层而非 3D 几何：扫描头坐标系埋在 108×72×52 mm 机身里、外面还有 190 mm 球笼，任何实体几何都只能露出一半；覆盖层还能出现在 `INSPECT_STUDIO_SNAPSHOT` 导出图里，便于无头验收。平移与旋转的口径不同且如实上报：平移保证毫米级（≤0.3 mm），旋转保证姿态（残差 1–3.9°）、工具点位置按可达性漂移并显示在 IK 状态行（该演示臂的腕部是秩亏的，两者无法同时精确，详见 `docs/decisions/OPEN-DECISIONS.md`）。同一页签下方是**轨迹建模**：一个轨迹组由多个轨迹点顺次构成，可「添加轨迹点」（追加到当前组末尾）、「插入轨迹点」（落在当前选中点之后）、「回该点」、「删除点」、「清空本组」、多组新建/删除/切换与关节空间回放；轨迹点在世界里画成青色小球 + 折线（活动组亮、其他组暗），归入「轨迹 (Trajectory)」图层，可随图层开关隐藏。轨迹模型只用于示教，**不喂给规划器**，规划器的 `Trajectory` 13 键契约保持冻结。
- **被测零件导入**：场景树面板的「导入零件…」或菜单可加载 **STL / OBJ / PLY / STEP / IGES**（`sim/scene_builder.py`：三角网格走 Open3D，STEP/IGES 走 OCP/OCCT 精确 B-rep + 0.02 mm 弦高三角化）。导入后替换规划链的占位盒子、自动隐藏失效的覆盖率热图，并把相机自动 fit 到零件 + 机械臂构成的工作单元。命令行可用 `--part configs/demo_part.stl` 在启动时导入。
- 3D 画布由 Open3D 离屏渲染，包含被测零件、标志点、**Tracker 双目机身/镜头/落地支架**、**安装在机械臂末端的 Scanner（机身/镜头/视锥）与碳纤维球笼**、轨迹与 **URDF `<visual>` 几何**。传感器实体由 `sim/scene_props.py` 按真实相机位姿和末端 link 帧生成，随关节运动实时跟随；「视图」页签可分别隐藏 `Tracker` / `末端 3D Scanner` 图层。渲染器对全黑帧做像素级检测，异常时自动重建一次并回退到上一有效帧，避免 3D 预览偶发黑屏后永久卡死。机械臂显示由 `sim/robot_kinematics.py` 的**标准 URDF 运动学**驱动：`child = parent @ origin @ R(axis,q)`，关节绕**自身原点**旋转而不移动子原点，因此任意关节角下每个连杆都从自身关节原点精确延伸到子关节原点（关节壳体、连杆、法兰、夹爪为一套连贯工业造型）。规划内核的 `R(q) @ origin` 顺序只用于冻结轨迹契约，不参与 GUI 渲染。默认 `configs/demo_arm.urdf` 为工业造型示意模型（非型号参数），也可导入外部 URDF。地面用稀疏低对比自定义网格线（替代 Open3D 内置密集 ground plane）以消除斜视摩尔纹，可在「场景树 → 参考系」中关闭。左键拖拽旋转、滚轮缩放，菜单/按钮提供等轴、顶视、正视预设。
- **末端碳纤维球笼**（T21）：扫描头外面那层笼子是**实体桁架**而非线框——截角二十面体拓扑（60 节点 / 90 条实体筋条 / 12 个五边形 + 20 个六边形镂空窗口），节点处是三向节点盘，20 颗琥珀色靶球坐在节点上（360° 可视，与产品「优化靶球设计，使标志点 360° 全方位更易识别」一致），另有 6 条放射支臂把球笼栓在扫描头机身上。截面尺寸随 `ball_cage.radius_mm` 缩放；`marker_count` 上限为 60（每个靶球必须落在一个节点上）。球笼会随关节实时跟随，并在 Tracker 预览画面里作为被跟踪目标出现（Scanner 自身预览会隐藏整组 `scanner_*` 道具，否则镜头只拍到自己外壳）。
- **可扫描区域高亮**（T19）：视图页新增「可扫描区域 (Scan Coverage)」图层（默认开），把**当前 Scanner 位姿下可测的工件表面**染成琥珀色、其余染成蓝灰，随关节滑块 / 站点回放 / IK / 演示运动实时跟随。判定直接调用内核 `SensorModel.is_measurable`（与覆盖评估器同一个谓词），Python 侧不重写 FOV/DOF/入射角判据，因此传感器参数一改两层不会漂移；内核入射角用 `|cos|` 判据、背面也能过，故模块自己再做**背面剔除**，闭合网格不会整圈亮起。分**快档**（内核判定 + 背剔除，约 10 ms，位姿一动就重算）与**精档**（额外加 CPU 深度缓冲自遮挡，约 110 ms，仅在位姿静止 0.25 s 后补跑一次）；状态栏显示面积占比，诊断页分解被拒原因（视场/景深/入射角/遮挡…）。粗网格（如 12 面占位盒）会自动中点细分到 ≥1500 采样点并**用细分网格着色**，否则边界只能是几个色点。百分比按**三角面积加权**而非采样点数，避免细网格小面吞掉粗网格大面。**T25 修正**：占位工件盒的三角形绕向此前是朝内的（签名体积为负），背剔除因此把朝向传感器的一面剔掉、把背面点亮——这就是「能测到的区域没高亮、测不到的区域反而高亮」；盒子现在按 **24 顶点 / 每面独立 4 顶点 + 精确外法线** 构建（顶面法线恰为 +Z、绕向与法线夹角 0.0°），`vertex_normals` 也会按签名体积自动翻转内向绕向的导入网格，扫描高亮与内核射线命中插值从此共用同一套正确法线。
- **运动学仿真页签**（对标工业示教器）：6 个关节滑块实时控制机械臂，右侧同步显示当前关节角（度）；TCP 位置/姿态 RPY 实时回读；回零、随机位姿、示教点记录/调用/清空；笛卡尔目标 IK（X/Y/Z mm + R/P/Y deg，阻尼最小二乘 + 关节限位 + 多次随机重启）；「演示运动」按正弦轨迹循环所有关节。滑块/IK 改动只走 studio_state 动作，经主循环延迟重绘 3D，不会在 DPG 事件回调或 teardown 中触碰 GPU。页签下半部是**工具 Gizmo（平移/旋转）与轨迹建模**区域（见下条）。关节状态也可通过 `INSPECT_STUDIO_Q=20,-30,25,10,-20,15`（度）与 `INSPECT_STUDIO_TAB=运动学`、`INSPECT_STUDIO_DEMO=1` 预设，便于自动化/展台运行。排查"画面上那个多出来的盒子是什么"时用 `INSPECT_STUDIO_SCENE_DEBUG=1`：每次重建场景都会把每个对象的世界包围盒中心与尺寸打到 stderr，可直接对到 `scanner_body` / `urdf:tool0:2` 这类对象名（T20 就是靠它把飘在臂旁的盒子认成扫描头而非机械臂网格）。该开关还会打一行 `[scene] rebuild: N objects`——**拖动关节时这行不应出现**：一旦出现，说明有东西把姿态变化变成了整场重建，那正是黑屏与卡顿的入口（T23 的零重建路径就是为了让它闭嘴）。
- 四个可单独关闭/重开的预览子窗口：Tracker 左目、Tracker 右目、Scanner 相机、Scanner 视场点云。画面由 Open3D **按相机真实位姿离屏渲染**，再叠加确定性镜头噪声/暗角；Tracker 画面叠加标志点识别结果（编号、检测状态）与双目匹配 HUD（`L/R CAM DET n/N MATCH m`、匹配编号），未匹配目标以橙色区分。
- 每个预览子窗口都有 **RGB / 灰度 / 深度 / 点云** 模式下拉框；深度图由 `sim/camera_sim.py` 对同一工件三角形/球笼标志点做 CPU 光栅化得到（本机 Vulkan 驱动的 Open3D 深度缓冲不可用），点云模式由该深度图按相机内参反投影生成，四种模式都逐像素确定。
- `--views` 可指定启动时打开的预览窗口；`--urdf` 可指定启动时加载的模型；`--part` 可指定启动时导入的被测零件。无桌面的 CI 环境可用 `INSPECT_STUDIO_SNAPSHOT=out.png` 在启动时导出实际 3D 渲染帧用于验证（T19 起改为在渲染循环内延迟导出，`INSPECT_STUDIO_SNAPSHOT_DELAY` 默认 0.8 s；此前在循环开始前截图，任何由 `pump()` 产生的内容——实时高亮、精档重算、回放——都不在画面里）。依赖 `dearpygui==2.3.1`（MIT，绿灯），仅用于 UI 容器；算法内核不依赖它。
- **健壮性整改**（T18）：`INSPECT_STUDIO_SNAPSHOT` 现在会打印成功/失败原因到 stderr，便于无头环境判定问题是渲染还是窗口捕获；被标题栏 X 关掉的预览窗与帮助窗会在下一帧被回收（勾选状态、视图页签、`--views` 入参三处同步）；切换 URDF 站点时回放会把 `station_joint_angles` 写回关节滑块，不再"播放了但机械臂不动"；IK / 示教回读改走命令队列在 `pump()` 内执行，事件回调里不再查询 DPG 状态；参数行宽度按面板宽度重算，日志里的"参数未应用"提示不再丢失具体失败原因。

**退出码（"参数错误"与"不可行"严格区分）**

| 码 | 含义 | 典型 `code` |
|---|---|---|
| 0 | 成功 | — |
| 2 | 参数/配置错误 | `CONFIG_INVALID` |
| 3 | 场景不可行 | `COVERAGE_SHORTFALL` / `COLLISION_DETECTED` / `VISIBILITY_FAIL` / `IK_UNREACHABLE` / `INFEASIBLE` |
| 4 | 后端不匹配（CUDA 构建缺失） | `BACKEND_MISMATCH` |
| 5 | 内部错误 | `INTERNAL` |

当前可用的 Python API：

```bash
python -c "import inspect_core; print(inspect_core.version()); print(inspect_core.build_info())"
python -c "import inspect_studio; print(inspect_studio.__version__)"
```

## 6. 配置说明

| 文件 | 内容 | 关键决策 |
|---|---|---|
| `configs/robot.json` | 6 轴臂 DH/URDF 引用、关节限位、法兰→传感器变换、外部轴数组（默认空）、碰撞段 `collision`（连杆胶囊半径/安全余量/精度档） | D1 / D14 |
| `configs/sensors.json` | 面结构光与多线结构光两套 FOV/景深/工作距离/精度/入射角/条纹与相位参数 | D2 |
| `configs/cell.json` | 球笼标志点排布与 N_min、固定式双目 Tracker 内外参、场景与采样密度、seed | D3/D4 |
| `configs/fidelity.json` | 低/中/高三档噪声、遮挡、光学退化、标定误差开关/强度与 N_min | D7 |

**占位约定**：未知数值用 `null`；未知枚举/字符串用 `"TODO_CONFIRM"`；可插拔列表默认 `[]`；可加 `_notes` 说明。必须运行前回填，禁止在代码中写死具体型号。逐字段含义、类型、必填性与回填流程见 `docs/design/02-接口契约与配置规范.md`。

## 7. 验收步骤

先做下面这组环境健康检查（构建一次成功、扩展可在工作目录外导入、配置可解析、包可导入）：

在**仓库根目录**下依次执行：

```bash
# 1) 构建安装一次成功
python -m pip install -e .

# 2) 非工作目录可导入 C++ 扩展（离开仓库根目录再试，排除"靠 cwd 才导入得到"）
cd ..
python -c "import inspect_core; print(inspect_core.version()); print(inspect_core.build_info())"

# 3) 全部配置可被 json.load 解析（回到仓库根目录）
cd -
python -c "import json,glob; [json.load(open(f,encoding='utf-8')) for f in glob.glob('configs/*.json')]; print('ok')"

# 4) 仓库已初始化且工作区干净
git status --short

# 5) Python 包可导入
python -c "import inspect_studio; print(inspect_studio.__version__)"
```

功能验收以全量回归为准（**818 passed / 6 skipped**，6 skip 为 CPU-only 构建下的 CUDA 对拍）：

```bash
PYTHONPATH= python -m pytest -q tests/
```

GUI 验收本机只能靠离屏快照（GPU 合成窗口抓不到）：`INSPECT_STUDIO_SNAPSHOT=out.png` 配合 `INSPECT_STUDIO_SNAPSHOT_DELAY` 延迟导出；运行日志可加 `INSPECT_STUDIO_LOG_FILE=run.log` 落盘，或直接按 `F2` 打开 Console 窗口。

## 8. 已知限制

- `inspect_core` 暴露 T02–T04 / T06 / T13 的内核能力（数据模型与配置、后端契约、传感器覆盖与可见性、自研 BVH 碰撞、三层轨迹规划、成像谓词、工件轴变换 helper）；T05 起的 CLI / 报告 / Agent 契约 / Ribbon 工作台 / 运动学 / 3D 场景 / Console 等全部随 Python 层交付（当前进度 T25）。详见 `docs/requirements/00` 与 `docs/design/`。
- **工件侧承载外部轴**（转台载工件）于 T13 实现：需在 `robot.json.external_axes` 提供 `mount_pose`（+可选 `object_mount`/`grid_step`/`grid_max`）显式 opt-in；无 mount 的 `carried_object=true` 仍抛 `CONFIG_INVALID`（不静默忽略）。工件轴不进运动链，采用 Python 分片编排（每轴角独立评估+规划后合并），Planner 与双运动学约定零改动。详见 `docs/design/07` 与 ADR-001。
- **CUDA kernel 实体**于 T13 实现：三枚举元素级 kernel（自研、sm_89、动态 cudart），CPU/CUDA 逐字节对拍 9/9 通过、`--verify-cuda consistent=true`；默认 CPU-only 构建（cuda=OFF）。
- **RL 策略实体**与**轨迹速度/加速度时间律**于 T14 实现并验证（D6/Q9）：C++ `RlPolicy` 规则/RL 双策略可注入，identity baseline 与规则策略逐位等价；时间律为独立产物（梯形 + 退化三角形 + 七段 S 曲线），不进 Trajectory 13 键。新增 CLI 参数：`--policy {rule,rl}`、`--policy-weights`、`--record-transitions`、`--time-law {off,trapezoidal,scurve}`、`--time-law-assume`。轨迹上限为 `null` 时不猜数，仅显式 `--time-law-assume` 才读仿真假设；详见 `docs/design/08` 与 `docs/requirements/01` §4。
- 配置中的待确认参数仍未回填（`null` / `"TODO_CONFIRM"`）：CLI 不做静默兜底，而是把它们逐条列在报告的 `config.unresolved_fields` 里；内核当前实际消费的是各配置文件中**显式标注**的 `simulation_assumptions` 仿真假设块，报告用 `value_sources` 记录每个回退值的来源。实机迁移前必须用标定结果回填正式字段。
- **数值合法性前置校验**（T18）：`cell.json` / `sensors.json` / `target-spec` 里的四元数分量、`fov_deg`、外部轴限位、传感器幅面与工作距离任一为非有限值（`NaN`/`Inf`）或取值退化（`fov_deg=0`、`limit_min >= limit_max`、幅面 ≤ 0）时直接抛 `CONFIG_INVALID` 并给出行路径。此前 `value or default` 会把合法的 `0.0`（例如 `qw=0.0` 的四元数）当成缺省改写，NaN 又能绕过所有 `<= 0` 比较门，两者都会让错误配置"看起来加载成功"。JSON 文件按 `utf-8-sig` 读取，Windows 记事本写入的 BOM 不再导致解析失败。
- 可视化在无 GPU/无显示器环境下走 Open3D 离屏渲染；若离屏渲染不可用，会降级为 PLY 导出并把原因写进 `visualization.reason`（不假装成功）。交互式窗口仅在显式 `--visualize` 且未加 `--headless` 时尝试。
- **本机桌面截图限制**：GPU 合成窗口（DearPyGui + Open3D 离屏纹理）无法被 `PrintWindow` / `BitBlt` 正确捕获，抓到的往往是纯白画面。核对界面内容请用 `INSPECT_STUDIO_SNAPSHOT=out.png`（在渲染循环内延迟 `INSPECT_STUDIO_SNAPSHOT_DELAY` 秒后导出真实 3D 画布，成功/失败都会打印到 stderr），布局几何由 `sim/studio_layout.py` 的纯函数单测覆盖。验证颜色类效果时**必须**先做一次换色判别（把待验色临时改成高饱和绿再跑），否则无法区分"高亮没生效"和"场景打光刚好也偏暖"。
- `USE_CUDA=ON` 编译自研 CUDA kernel 实体（三枚举元素级判定）；CUDA 为 opt-in 加速后端，默认 CPU-only 构建完整正确，无 GPU/无 kernel 时 `--verify-cuda` 优雅跳过（不静默降级）。
- 工件 STEP/IGES 三角化依赖 OCP/OCCT（黄灯），须遵守下方第三方许可声明。
- 碰撞检测（T04-1）为自研 BVH + capsule-vs-triangle 近似，**不引入 hpp-fcl/OMPL**（D14）：`configs/robot.json` 的 `collision.link_radii_mm` 为 `TODO_CONFIRM` 待标定占位值；`querySwept` 的连通域检查是粗筛（两端点球扫掠为精确包络，连杆体中部依赖旋转矢高修正），长步长仍需规划器用 `precise` 档逐帧复验。

## 9. 第三方许可声明

本产品使用了下列第三方组件；其许可与合规义务记录于 `docs/许可证审查记录.md`。

**Open CASCADE Technology（OCCT）** — 通过 `cadquery-ocp-novtk` / `cadquery-ocp-proxy` 绑定提供 STEP/IGES 精确 B-rep 读取与曲面三角化。
- 许可：OCCT 采用 **LGPL-2.1 + OCCT exception**；绑定代码为 Apache-2.0。
- 本产品使用方式：以独立 Python 扩展模块动态加载，**未修改 OCCT 源码**。
- 合规义务（LGPL section 6）：
  1. 本声明即在产品文档/About 中显著标明使用了 OCCT；
  2. 随产品提供所用 OCCT 版本的源码或获取方式（上游源码：<https://dev.opencascade.org/release>，对应 OCP 7.9.3.1.1 内置 OCCT 版本）；
  3. 用户可用修改版 OCCT 重新运行/重链接（动态加载，不静态链接）；
  4. 若后续对 OCCT 自身作出修改，将以 LGPL 公开该修改；
  5. OCCT exception 仅放宽“头文件内容并入目标代码并显著署名”，**不豁免**上述 LGPL 常规义务。
- 完全豁免上述义务需向 Open CASCADE 购买商业许可。

**未引入项（合规规避）**：未引入 `cadquery` 本体，因此未传递引入 casadi（LGPL）、VTK 等依赖；使用 `-novtk` 分发以保持依赖面最小。PyPI 上同名但无关的 `OCP==0.1.x` 是 Node.js IoT 平台，**不是** OCCT 绑定，禁止混用。

**绿灯组件**：Eigen 3.4.0（MPL-2.0，构建时定义 `EIGEN_MPL2_ONLY`，源码随 `third_party/` 提供）、nlohmann/json 3.11.3（MIT）、Open3D 0.20.0（MIT）、pybind11（BSD-3）、urdf_parser_py（BSD-3）、PyYAML（MIT）、lxml（BSD-3）、DearPyGui 2.3.1（MIT，仅 T07 Ribbon UI 容器，算法内核不依赖）。

**自有资产（见 `docs/内部资产复用授权记录.md`）** — 依决策 D13，下列内容为本单位（项目所有者）自有知识产权，已授权本项目以 Apache-2.0 复用，**不属于第三方组件**，在此登记以满足授权记录的合规要求：

| 本项目文件 | 来源 | 原始位置 | 说明 |
|---|---|---|---|
| `cpp/src/GeometryPrimitives.cpp` | 内部仓库 `E:\Hexagon\InspectPlanner` | `CollisionChecker.cpp:345-365`（`pointTriangleDistance`，Ericson） | 改用 `Eigen::Vector3d` 重写，非 `KDL::Vector`；补充退化输入数值保护 |
| 同上 | 同上 | `CollisionChecker.cpp:367-383`（`segmentTriangleIntersection`，Möller–Trumbore） | 同上；新增可选线段参数输出 |
| 同上 | 同上 | `CollisionChecker.cpp:400-417`（`segmentSegmentDistance`） | 同上；退化/近平行分支改为不可能除零 |
| 同上 | 同上 | `CollisionChecker.cpp:34-64`（`capsuleAABBOverlap`，slab 法） | 同上 |

来源仓库的其余部分（三档精度枚举、场景组织、`CollisionChecker` 整体逻辑）**不在授权范围**（授权记录 §3），本项目未复用。

**明确未引入**（D14：自研 BVH + 自研几何谓词，零第三方碰撞依赖）：hpp-fcl、python-fcl、FCL、OMPL、Boost.Geometry、CGAL。T04 碰撞检测的 BVH 结构、构建器、遍历与三档精度语义均为本项目原创；仅借鉴 `TubeInspectSimu` 的 `Geometry/SpatialIndex.h:131-300` 中"节点压进连续数组"的内存布局**思想**（该文件依赖 CGAL，代码未复用）。
