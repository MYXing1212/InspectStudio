# Open Decisions / Technical Debt

## FEAT-003 质量门与发布证据（2026-12-01）

- Pillow 11.3.0 已声明为直接运行依赖；Python 3.13 Windows x64 CPU 约束文件和 required CI 门禁已建立。约束版本现已附带目标平台 artifact 的 SHA-256，`tools/check_dependency_lock.py` 和 CI 在安装前强制检查每条精确约束均有哈希。
- `docs/license-evidence.json` 是许可证状态的单一机器可读入口。OCCT 动态链接/源码获取材料、内部资产正式书面授权缺失时，release gate 必须失败；CUDA 仅记录为构建期可选路径，不代表完整业务 parity。
- 本机未具备本轮所需的完整 MSVC/CMake/扩展环境，因此不把本地未执行的 build、严格 CCD 或实机可信度写成已验证。

Deferred items deliberately **not** executed in the current remediation round.
They are recorded here rather than in code to avoid high-risk refactors that
could regress the frozen GUI/3D contracts.

| Date | Source | Open Item | Related Constraints | Current Leaning | Blocked By | Resolves When | Status |
|------|--------|-----------|---------------------|-----------------|------------|---------------|--------|
| 2026-11-29 | A-04 (architect/QA audit) | Split `sim/studio_gui.py` (~1544 lines) into mixins/modules | Must not break hard constraints 1-5 (DPG callback/pump split, `_safe_render` black-frame recovery, CPU depth rasterisation, matte props, dual kinematics convention); file coverage only ~34.5% | **Partially done in T17**: every size/placement decision moved to the pure-function module `sim/studio_layout.py` (53 unit tests, no GUI import). The remaining split (tabs / scene / previews) is still deferred | Dedicated refactor window + QA re-verification capacity | A future maintenance iteration with a full GUI regression suite in place | open: layout seam extracted, widget split pending |
| 2026-11-29 | QA-A8 (QA audit) | Add a CI assertion on the collected test-case count | No CI runner is configured on this host | Record as recommendation only; do not add a brittle count assertion | CI pipeline provisioning | When a CI job is introduced and the baseline test count is intentionally locked | design-decision-to-evaluate |
| 2026-11-29 | A-09 / A-07 / A-08 (QA audit) | Move IK callback into pump; extract helpers; unify scene-tree data source | Hard constraint 1 (callbacks only set dirty flags / state) must be preserved | **A-07/A-08 done in T17**: the scene tree, the view tab and the group toggles all read `studio_state.SCENE_TREE`/`TREE_GROUPS`; row/spacing/cursor helpers extracted (`_form_row`, `_wrap`, `_pointer`, `_has_item`, `_set_disabled_look`). **A-09 done in T18**: `_on_ik_solve` / `_on_teach_recall` only append to `_pending_commands`; the DPG read + solve now run inside `pump()` via `_pump_commands()` | — | — | resolved (T18) |
| 2026-11-29 | A-11 (QA audit) | Tracker body purple colour scheme needs a design sign-off | Visual identity decision, out of scope for a bugfix round | **Resolved in T17 by the opposite route**: the colour was never the problem — the props were glossy, so the 17 mm stand columns caught a specular streak and rendered as two white bars. Mate props per the existing rule; the purple is unchanged | — | — | resolved (T17) |
| 2026-11-30 | docs/design/08 §A.5 (V-1) | `PlannerContext.visibility` is a default placeholder, never filled with a real verdict | Filling it from a checker would add raycasts/queries and move `GOLDEN_QUERY_COUNT=1`; Planner.h is frozen | Leave `ok=false` unchanged; policies must not read it as truth | A dedicated contract revision allowing new queries | Contract amendment + golden re-baseline | deferred: T14 explicitly does not handle |
| 2026-11-30 | docs/design/08 §A.5 (V-2) | `PlannerContext.collisionFree` / `budgetMm` are default placeholders (`true` / `-1`) | Same frozen-observation contract; three dead fields must be handled as one risk item | Leave both unchanged; annotate in Planner.h; no opt-in fill switch in T14 | Same contract revision as V-1 | Joint V-1/V-2 judgment with golden re-baseline | deferred: T14 explicitly does not handle |

## T17 界面/交互整改记录（2026-11-30）

一次"代码架构 + UI/UX 全面审查"整改，全部结论都在真实 GUI 上逐项截图核对过（`results/studio/scene_frame_v11.png`）。测试基线 597 → 659 passed / 6 skipped。

| 现象 | 根因 | 处置 |
|------|------|------|
| 3200×1200 固定视口，控制面板与状态栏被窗口右/下边缘裁掉 | 尺寸写死，未跟随屏幕 | 新增 `sim/studio_layout.py` 纯函数布局，按 client 尺寸算三栏，任何宽度下都不溢出 |
| 预览窗口开在屏幕外或压住面板 | 绝对坐标只对原显示器成立 | `arrange_workspace()` 三种策略（底部条 / 右侧 2×2 / 屏内浮动），窗口随屏宽自适应 |
| 3D 画布下方大片黑带 | 图像按 960×600 硬塞进高面板 | 画布填满面板 + `uv_min/uv_max` 居中裁剪，保持渲染纵横比不拉伸 |
| 菜单栏盖住 3D 面板第一行 | DPG 视口菜单栏绘制在 client 内，窗口放在 y=0 | `reserve_top` 顶带：工作区整体下移并把高度让出（`_menu_bar_height()` 取实测值） |
| 标签页文字被截断（"视图 / 图…"） | 标签文案过长 | 收为 规划 / 视图 / URDF / 运动学 / 诊断，内容首行保留完整说明 |
| 参数行标签跑到控件右侧、左右不齐 | DPG 把 `label` 画在控件右边 | `_form_row()` 左标签 + 固定宽控件，逐行对齐 |
| 传感器枚举显示 `area_structur`（被裁） | 原始英文枚举 + 200px 字段 | 中文显示标签（面结构光 / 多线结构光 / 低中高），状态仍是 wire 值 |
| 关节滑块数字被手柄盖住，像 "0(" | ImGui 把数值画在轨道中央，恰是 0° 时手柄的位置 | 滑块 `format=""`，行尾独立角度读数 |
| IK 输入框被挤到 ~30px，数值全被裁 | 一行三个 标签+输入+步进按钮 放不进 470px | 改为六行 `_form_row`（X/Y/Z/R/P/W），字段满宽 |
| 关节读数/播放按钮"看着能点却没反应" | 无站点时仍可点，且 DPG 的 `enabled=False` 不改变外观 | `_set_disabled_look()` 绑灰色主题 + 动作侧守卫（`_toggle_playback` 等），实测 DPG 2.3.1 会丢弃禁用控件的 item theme |
| 场景树与视图页各自维护图层清单 | 双份数据源 | 统一到 `studio_state.SCENE_TREE` / `TREE_GROUPS`；视图页补齐漏掉的 Scanner 图层 |
| Tracker 支架渲染成两条白柱 | 光泽材质在 17mm 圆柱上出高光 | 道具改哑光（既有规则），颜色不变 |
| Tracker/Scanner 预览只拍到自己的外壳 | 相机位姿在机身内部，共享场景含自身道具 | 预览渲染时临时隐藏同名 `tracker_*`/`scanner_*` 道具，渲完立刻放回（不重建 renderer） |
| 帮助写着"双击复位"但没实现 | 文档先行、代码缺失 | 补 `add_mouse_double_click_handler`，入队后在 pump 内做命中测试，只有 3D 区域生效 |
| 诊断页显示 `True` / 空值 | 直接 `str()` 布尔 | `_yes_no()` 本地化，界面区块补 窗口/画布/预览布局 三项 |

## T18 三层健壮性整改记录（2026-11-30）

第二轮「全方位审查」，与 T17 互补：T17 修的是**看得见的界面问题**，T18 修的是**配置/数值/契约层的静默错误**——这些缺陷都不会崩溃，只会让程序"安静地算错"。审查分三路（GUI 层 / Python 后端层 / C++ 内核层）产出约 60 条带行号发现，逐条复现后整改。测试基线 659 → **692 passed / 6 skipped**（新增 `tests/test_t18_robustness.py` 18 条、`tests/test_t18_gui_regressions.py` 11 条、`tests/test_t17_studio_layout.py` 追加 3 条）。

**批次 1 — 配置与数值正确性（Python）**

| 现象 | 根因 | 处置 |
|------|------|------|
| `cell.json` 里 `qw=0.0` 的四元数被改写成 `[1,0,1,0]`，Tracker 整体转 90° | `rotation.get(key, 1.0) or 1.0`：合法的 `0.0` 被 `or` 当缺失 | 新增 `_quaternion_component()`，只把 `None` 视为缺失；非数值/非有限值抛 `ConfigError` 并带 `cameras[i].extrinsics.qw` 路径 |
| `fov_deg: 0` 或 `NaN` 一路通过校验，投影矩阵退化成 inf | `_positive_fov` 用 `<= 0` 判断，NaN 比较恒 False | `math.isfinite` 前置 + `0 < fov < 180` |
| 外部轴 `limit_min >= limit_max` 时不报错，扫掠区间反向 | 只校验类型不校验序 | `_axis_limits()` 统一校验有限性 + 顺序 |
| `--target-spec` 的 NaN 坐标/尺寸绕过所有取值门 | `_number()` 的正负判定对 NaN 恒假 | `_vec3` / `_number` 补 `math.isfinite` |
| 记事本保存的 JSON 带 BOM 直接解析失败 | `read_text(encoding="utf-8")` | 全仓 JSON 读取改 `utf-8-sig`（config / target_spec / policies / train_policy） |
| `--policy-weights` 文件不存在时抛裸 `OSError` 栈 | 未包成 `ConfigError` | try/except 转 `CONFIG_INVALID` + `field="--policy-weights"` |
| argparse 报错直接 `SystemExit(2)` + 人类文本，Agent 拿不到 JSON | 默认 `ArgumentParser.error()` 行为 | `_JsonArgumentParser.error()` 抛 `_UsageError`，`main()` 转成 `{"status":"error","code":"CONFIG_INVALID","stage":"cli.parse_args"}` |
| `--set a=1 --set a=2` 累积成两次覆盖 | `action="append", default=[]` 共享可变默认 | `default=None` + `tuple(args.overrides or ())` |
| 多分片合并时首分片之外的首点跳距被丢弃 | `if position and waypoints:` 把 `(0,0,0)` 当缺省 | 显式判 `waypoint_index == 0`（新增 115 mm 跨分片行程断言） |
| Agent 契约的 `source_kind` 枚举是复数，与 `target_spec.SOURCE_KINDS` 不一致 | 两份清单各自演化的漂移 | 统一为单数（`cad_face` / `point_cloud_region` / `parametric_feature`） |

**批次 2 — C++ 内核加固**

| 现象 | 根因 | 处置 |
|------|------|------|
| 步长极小时整段被压成 1 个采样点（轨迹消失） | `static_cast<int>(ceil(1e10))` 是 UB，x86-64 得 `INT_MIN`，`max(1, INT_MIN)=1` | `PlanSamples` / `StraightLineCollisionFree` 先在 double 域判断，仅超 `INT_MAX` 才截断；`requested_steps` 保留 `ceil(span/step)` 供诊断 |
| 外部轴离散化多生成一层网格 | `k <= reserveCount` | 改 `k < reserveCount` |
| 轴数/步数乘积溢出成负数，网格退化 | 无溢出检查 | 每轴乘法前 `combinations > max / size` 检查，超限抛 `CONFIG_INVALID` |
| RL 回合之间 `rng_` 继续漂移，同 seed 不同结果 | 策略没有回合边界 | `PlannerPolicy::ResetEpisode()` 虚函数，`RlPolicy` 重播种；`Planner::plan` 开头调用 |
| `candidateGains[i]` 越界读 | 索引来自外部权重文件 | 越界安全读取（回落默认增益） |
| CUDA 模式下空 `primary` 导致 CPU(N) vs CUDA(0) 维度不一致 | 未补齐输入维度 | `CudaBackend::run` 调用前把 `primary` resize 到 `points.size()` |
| 传入非法位姿矩阵（非正交/含 NaN/底行错）时下游算出垃圾 | 绑定层不校验 | `RequireRigidTransform()`：有限性 + `gram ≈ I` + `det > 0` + 底行 `[0,0,0,1]` |
| 三角面索引越界读（求交/覆盖/拾取） | 三处循环直接下标 | `detail::TriangleInRange()` 守卫 `RayHitsMesh` / `RayHitSurface` / `RayHitDistance` |
| 传感器幅面/工作距离为 0 或负时评估器给出无意义覆盖 | `FromConfig` 只取不校验 | `frameWidthMm` / `frameHeightMm` / `workingDistanceMm` 校验为有限正数 |
| 目标数组长度不一致时按最短长度静默截断 | `FlattenTargets` 不校验 | 逐 target 校验四数组等长，否则抛 `CONFIG_INVALID`（带 JSON 上下文） |
| 高斯噪声参数含 NaN 时产生 NaN 相位 | 有限性检查漏掉 `c01/c02/c12` | 补齐三个相关系数 |
| `markerProbability` 初值 `0.0` 兼作哨兵，乘积被覆盖 | 用数值本身表达"未设置" | 初值 `1.0` + 独立 `probabilitySeen` 标志 |
| `setMarkerDropoutProbability(NaN)` 经 `Clamp` 变成"完全可见" | `std::min` 对 NaN 返回上界 | 非有限值取 `1.0`（保守失明而非乐观全可见） |
| 姿态误差里 `angle > π` 分支永远不成立 | Eigen `AngleAxisd::angle()` 值域 `[0, π]` | 删除死代码 |

**批次 3 — GUI 契约与失效功能**

| 现象 | 根因 | 处置 |
|------|------|------|
| IK「求解」按钮偶发无反应 | `_on_ik_solve` 在 DPG 事件回调里 `get_value`，违反硬约束 1 | 回调只 `_queue_command("ik_solve")`；`pump()` 内 `_pump_commands()` 读取并求解 |
| 重复规划失败后场景被清空 / 提示丢失原因 | 失败分支也走了 `_apply`，`failure` 变量未保留 | 失败路径只更新提示「重新规划被拒绝：{failure}（参数未应用，当前场景仍是上一次结果）」，保留 `dirty_parameters` |
| 标题栏 X 关掉预览窗后勾选框仍打勾，无法重开 | DPG 关闭窗口只隐藏，状态标志不同步 | `_pump_window_state()` 用 `dpg.is_item_visible` 回收，同步 `view_windows` / `state.views` / `chk_*` / `menu_view_*` 并置 `_layout_dirty` |
| 切换 URDF 站点后回放"在播放但机械臂不动" | 站点姿态只更新轨迹着色，没写回关节角 | `_sync_station_pose()` 把 `payload["station_joint_angles"][i]` 写入 `state.joint_angles` 并 `_sync_kinematics(sync_sliders=True)` |
| 激活页签状态永不同步到 `state.active_tab` | 页签切换靠 DPG tab bar，无人回写 | `_pump_active_tab()` 用 `_TAB_LABELS` 反查 |
| 预览模式下拉框显示 `pointcloud` / `gray` | 枚举直接暴露 | `_VIEW_MODE_LABELS` 中文化（彩色/灰度/深度/点云），wire 值不变，HUD 同步 |
| 参数行固定 418 px，窄面板下输入框被裁 | 宽度写死 | `_row_widths()` 按 `geo.panel_w` 计算 `(label_w, field_w)` |
| 预览窗拖动 1:1 跟手做不到（缩放后偏移） | pan 未乘渲染缩放 | `_preview_screen_scale()` |
| DOF 变化后残留上一台臂的示教点 | `teach_points` 只按数量校验 | DOF 变化时丢弃长度不匹配的示教点 |
| `_add_material` 带一个从未被使用的 `colour` 形参，调用点还要传一个颜色实参 | 颜色实际由 `paint_uniform_color` 统一设置，形参是历史遗留 | 删除形参并清理全部调用点（含 `urdf_visual` / `scene_props` 的 `_colour` 占位） |
| 传感器道具表面无明暗、stderr 每帧刷 "using a shader with lighting but geometry has no normals"（实测 20 秒 200 KB） | Open3D 的 `create_box`/`create_cylinder`/`create_sphere` **不生成法线**（实测 `has_vertex_normals()==False`），而 Filament 用 lit shader 渲染 | `scene_props._tint()` 作为唯一收口点补 `compute_vertex_normals()`（`LineSet` 由 `getattr` 守卫跳过）；新增回归测试断言 Tracker/Scanner 全部网格均有法线 |

**批次 4 — 布局与死代码**

| 现象 | 根因 | 处置 |
|------|------|------|
| 窗口矮于阈值时预览条与工作区重叠 | strip 分支只比较宽度，`compute_geometry` 会自行抬高高度 | `arrange_workspace` 统一 `min_app_h = MIN_BODY_H + STATUS_HEIGHT + MENU_ALLOWANCE` 前置判断；right/float 分支同样补 |
| 四个预览窗在窄屏上部分出屏 | float 分支逐窗钳制，但整组未先尝试平移 | 先试整组平移，失败再逐窗 `fit_preview_on_screen` |
| `_set_camera` / `_last_action_description` / `open_preview_names` 无人引用 | 演进遗留 | 删除 |

**验收方式说明**：本机桌面 framebuffer 无法被 `PrintWindow`/`BitBlt` 正确捕获（GPU 合成窗口抓成纯白），因此界面核对统一走 `INSPECT_STUDIO_SNAPSHOT` 的**离屏 3D 画布**产物 + 布局纯函数单测；该环境限制写在 README「已知限制」里，不作为缺陷记录。

## T19 可扫描区域高亮实施记录（2026-11-30）

需求：「进一步实现 3D scanner 可扫描区域在被测物体表面区域高亮显示效果，随着 scanner 切换位姿，高亮效果可实时预览。」
新增 `sim/scan_coverage.py`（纯函数、无 GUI 依赖、可无头单测）+ `tests/test_t19_scan_coverage.py` 18 条；测试基线 692 → **710 passed / 6 skipped**。

**设计取舍（三个决定性的选择）**

| 问题 | 备选 | 决定与理由 |
|------|------|-----------|
| 可测性判据从哪来 | ① Python 重写 FOV/DOF/入射角框 ② 调用内核 `SensorModel.is_measurable` | 选②。①的隐患是传感器参数一变两层就漂移，界面会"标绿"出规划器根本不采信的区域，而这类错误不会崩、只会安静地误导操作者。代价是 1.83 µs/点，故采样预算封顶 `MAX_SAMPLES=9000` |
| 自遮挡怎么判 | ① 只做背面剔除 ② 加 CPU 深度缓冲 ③ 用 GPU 深度 | 选①做基线 + ②做补算。③不可行：本机 Vulkan 下 Open3D `render_to_depth_image()` 返回全 1/inf（T08 已记录）。②实测 240×160 对 2748 面 **103 ms**（热点是每三角面一次 `np.meshgrid`），逐帧跑会明显卡顿，故拆**快档**（~10 ms）/ **精档**（+②，静止后补跑一次） |
| 采样点怎么取 | ① 直接用网格顶点 ② 面心均匀采样 ③ 顶点不足时中点细分 | 选①+③。演示用占位盒只有 8 个角点、12 个三角面，用①判定会把"整个面都在测量体积内"报成"无覆盖"，用③把顶点补到 ≥1500 后**连显示网格一起换成细分网格**——否则边界只能是几个孤立色点，看不出可扫区域的形状 |

**整改过程中发现并修掉的问题**

| 现象 | 根因 | 处置 |
|------|------|------|
| 高亮"完全没出现"，快照与改动前一模一样 | `INSPECT_STUDIO_SNAPSHOT` 在 `while` 渲染循环**之前**截图，抓到的是构建期那一帧，任何由 `pump()` 产生的内容都不在里面 | 截图移入循环内，新增 `INSPECT_STUDIO_SNAPSHOT_DELAY`（默认 0.8 s） |
| 闭合网格背面的面全部亮起 | 内核入射角判据用 `|cos|`，背面也满足；内核点是单点谓词、拿不到场景 | 模块内按顶点法线做背面剔除（`dot(normal, sensor-point) <= 0`），并与内核判定分开记账（诊断页显示 `occluded` 数） |
| 高亮边界呈"几个色点"而非一片区域 | 覆盖率按原网格顶点映射，12 面占位盒每面只有 4 个顶点 | `ProbeSet.refined_vertices` + `display_mesh()`：细分后用细分网格着色，且 `_subdivide_once` 共享边只加一次中点，闭合性不变 |
| HUD 百分比与视觉面积不符 | 先按采样点数算，细分密度跟着网格走，细网格的小面会吞掉粗网格的大面 | 改按三角面积加权（`face_areas` + 每面覆盖率点积），测试用"400×400 粗面 vs 20×20 细网格面"对拍 |
| 拖动关节滑块时帧率抖成 10 ms / 110 ms 交替 | 精档门只判"位姿没变"，位姿一停就立刻跑 110 ms 深度缓冲 | 新增 `_SCAN_SETTLE_S=0.25` 静止门：精档必须等位姿静下来 0.25 s；`test_the_overlay_is_evaluated_when_the_pose_moves_and_throttled_when_it_does_not` 覆盖 |
| 高亮色在实景里"糊"成暖灰，读不出是高亮 | 场景白光很强，环境项给每个通道 ~96 的**渲染下限**，配色单看数值无法判断 | 见下"颜色标定"；另加换色判别法确认掩膜本身正确 |

**颜色标定（对着渲染结果量，不对着代码里的数值）**

同一台机器、同一个工件位姿下取高亮区域的平均渲染像素，与未高亮底色 `(96,105,122)` 比较：

| 输入色 | 渲染均值 | 相对底色 | 结论 |
|--------|----------|----------|------|
| `(0.00, 0.90, 0.10)` 诊断用绿 | `(100,168,123)` | +68 G | 一眼可辨，作为可读性标尺 |
| `(0.55, 0.16, 0.00)` 初版琥珀 | `(140,112,102)` | +44 R | 太闷，像"打了暖光的灰" |
| `(1.00, 0.14, 0.00)` 终版琥珀 | `(163,111,104)` | +67 R / −18 B | 明确的橙色高亮 |

**判别方法（值得复用）**：把待验色临时改成高饱和绿重跑一次，如果那块区域变绿，说明掩膜正确、只是配色不够；如果不变，说明高亮根本没生效。本轮第一次看 `scan_overlay` 时暖色区域大得可疑，正是靠这一步才确认"掩膜覆盖正确、颜色需重标定"，而不是误判成打光的巧合。

**仍存在的取舍（记录，不视为缺陷）**

- 精档 `rasterise_depth` 约 103 ms（2748 面），只在位姿静止后跑一次。要压到可逐帧运行需把逐面 `np.meshgrid` 批量化（按包围盒尺寸分桶），收益不确定、改造面大，暂不做；网格超过 `DEPTH_TRIANGLE_LIMIT=6000` 时直接跳过精档，诊断页标注"遮挡：背面剔除近似"。
- 大面积 CAD 网格超过 `MAX_SAMPLES` 时走步长抽样（`strided`），未采样顶点继承相邻三角面的已采样角点均值；对极不均匀的网格仍是近似。

## T20 机械臂/道具视觉几何修复记录（2026-11-30）

用户反馈：「机械臂渲染还是有问题，很多关节没有连好，很多关节支棱着了。」测试基线 710 → **715 passed / 6 skipped**（新增 5 条几何约定测试）。

**结论先行**：运动链本身没有错。`RobotKinematics.link_frames` 用的是标准 URDF `parent @ origin @ R(axis,q)`，实测把 GUI 的关节角喂进无头计算，得到的 `tool0` 原点 `(103.7,-200.4,439.1)` 与 GUI 调试输出逐位一致；相邻 link 原点的间距也恰好等于对应连杆的公称长度（300 / 100 / 250 / 220 mm）。所以"关节没连好"是**渲染侧**的三处缺陷叠出来的观感。

| 现象 | 根因 | 处置 |
|------|------|------|
| 主臂两侧冒出两片悬空的长条板，肘部像散架 | Open3D `create_box(w,h,d)` 生成的是**角点锚定**盒（实测 `create_box(0.24,0.035,0.11)` 的包围盒是 `[0,0,0]..[0.24,0.035,0.11]`），而 `create_cylinder`/`create_sphere` 是居中的。URDF `<box>` 语义是**以视觉原点为中心**，代码却直接 `create_box(*size)` 再套视觉 origin → 每块板整体平移半个尺寸（240 mm 板偏 120 mm） | 新增 `_centred_box()`（居中后再 `transform`），与 `scene_props._box` 统一为同一约定；盒子只在 `link_1` 与 `tool0` 出现，正是"支棱"与"夹爪散架"这两处 |
| 夹爪两指挤成一块、偏离法兰 | 同上。两指 `0.022×0.034×0.095` 各自平移 (+11, +17.5, +47.5) mm，于是不再关于工具轴对称，而是同向偏移后互相重叠 | 同上；另加断言"两指必须关于工具轴镜像"（`±44 mm`），fault 复现时该断言必失败 |
| 机器人臂**旁边**悬着一个大灰盒，与球笼分开 | `scene_props._place` 同时接收 `transform` 和 `rotation` 两个旋转来源，而全部 6 个调用点都传 `rotation = frame[:3,:3]`，实际执行 `frame @ [R \| local]`：偏移量只转一次（正确），但图元自身顶点被 `R²` 旋转。扫描头本体（局部 `(0,0,100)`）因此被甩到法兰**侧方** 100 mm，而球笼用 `cage.transform(frame)`（一次）留在工具轴上，二者分离 200 mm | 删除 `_place` 的 `rotation` 形参：帧只有唯一权威，图元一律以帧局部坐标构建。修后 `scanner_body` 落在 `(300,-570,500)`，与球笼同心、经 72 mm 颈部连到法兰（T18 已有"删多余形参"的同类先例） |
| Tracker 机身相对自身镜头反向 | 同 `_place` 缺陷（机身盒的偏移被烘进顶点，因此受 `R²`；镜头偏移走 `local`，只转一次） | 同上。修后机身中心由 1480 回到 1520，与镜头面贴合 |

**主臂装饰侧板的处置**：`link_1` 原有两块 240×35×110 的侧板，在偏心 ±70 mm 处，外缘到 87.5 mm 而主臂半径只有 75 mm——即使位置完全正确，边缘仍凸出 12.5 mm，从工作台相机看会**落在主臂轮廓之前**，被读成一片飘落的板。这类纯装饰件收益低、误读成本高，直接移除，改用"圆臂 + 两端机加工壳体"造型（与多数协作臂一致）。

**排查方法（值得复用）**

1. **先证伪运动学**：把 GUI 的关节角拿到无头脚本里跑同一 FK，与 GUI stderr 的 `tool0` 位置逐位比对；同时检查相邻 link 原点间距是否等于公称连杆长。两者都成立就说明问题只在渲染侧，不必再怀疑关节角单位/双约定。
2. **按帧原点做几何自检**：在渲染图上叠加每个 link frame 原点的小红球，若实体件不落在红球连线上，就是几何放置问题而不是运动学问题。
3. **场景清单 dump**：新增 `INSPECT_STUDIO_SCENE_DEBUG=1`，把每个对象的**世界包围盒中心与尺寸**打印出来。T20 里"臂旁的大灰盒"就是靠它认出来的——它的中心在 `(400,-470,500)`、尺寸 `52×108×72`，与 `scanner_body` 的定义完全吻合，从而把怀疑从 URDF 网格转到道具层。
4. **孤立件审计**：两两比较世界包围盒，找出与任何其它部件都不相交的几何。修复前 `tool0:1`（夹爪本体）与 `tool0:3`（一指）被判为孤立；修复后零位/折叠位/伸展位三个姿态均为 0 件。该判据已固化为 `test_no_arm_part_floats_away_from_the_assembly`（三姿态 × 31 个 URDF 实体零孤立件，另断言相邻 link 原点间距恒为 400/300/100/250/0/220 mm）；把 `_centred_box` 退回裸 `create_box` 做故障注入，三条几何断言全部失败且孤立件恰好是 `tool0:1` / `tool0:3`，证明这道门确实咬得住缺陷。把扫描头与球笼一起纳入时（35 个实体）同样为零孤立件，球笼标志点因挂在线框（LineSet 非实体）上不计入。
5. **换色判别**沿用 T19 的做法：把待验色改成高饱和值重跑，确认"没生效"与"看不出"是两回事。

**遗留（不在本轮处理）**：Tracker 机身/镜头的朝向沿用既有四元数约定（`sensor_views.quaternion_to_matrix` 与 `visualizer._station_frame` 公式一致，props 与坐标轴图元不会互相打架），但按其结果相机光轴指向世界 +Z。要改必须连同内核可见性判据一起验证，且这两个机身在当前默认相机下位于视口之外，不作为本轮缺陷处理。

## T21 碳纤维球笼实体化记录（2026-11-30）

用户反馈：「球笼并不是完全镂空的结构，请根据中观的产品进行更细致的模拟仿真」，并给出产品实物照片。

**事实核对**（中观官网 HyperScan 页面，2026-11-30 复核）：产品描述为「新型碳纤维一体化球笼设计，结构更加紧凑稳固」与「优化靶球设计，使标志点 360° 全方位更易识别」。因此结论有两条硬约束：**骨架是实体结构**（不是线框），**标志点是靶球**（保持球体，不改成反光圆片）。

**原实现的问题**：`scene_props._cage_wireframe` 用 12 条经线 + 5 条纬线构成 `LineSet`，视觉上就是"完全镂空的细线球"；20 颗标志点按 Fibonacci 球面均匀撒在**理想球面**上，多数悬在两根线之间，与骨架没有任何关系。

**新实现**
| 设计项 | 选择 | 理由 |
|--------|------|------|
| 拓扑 | 截角二十面体（buckyball）：60 节点 / 90 筋条 / 32 个窗口 | 12 个五边形 + 20 个六边形正好对上照片里的大开口；每个节点天然是三向交汇（度数全 3），是"一体化"造型的基础；60 个节点也给了靶球足够的落点 |
| 筋条 | 扁平实体：切向宽 `0.105R`、径向厚 `0.032R`，两端各伸入节点盘 `0.45·pad_r` | 径向法线让它像铺层板而不是圆棒；端部埋进节点盘才能读成"胶接/共固化"，否则是"棍子拼的" |
| 节点盘 | 径向短圆柱（半径 `0.095R`、高 `0.045R`），**外表面盖过筋条外表面** | 首版让筋条外表面露在节点盘之外，节点处出现一圈小翼片；把盘外表面抬到 `R + 筋厚/2` 后过渡才连续 |
| 标志点 | 20 颗靶球，**吸附到节点上**（最远点采样从 60 个节点里挑） | 这是"更细致的仿真"的关键：球必须坐在结构上。数量上限 60，超出按节点数封顶并在 `build_scanner_prop` 文档里写明 |
| 安装 | 6 条放射支臂：从扫描头机身表面（按 108×72×52 盒求射线交点）伸到节点盘内部 | 首版球笼只是"套"在机身外面，与机身无任何连接；有支臂才是"装在末端" |
| 对象划分 | `scanner_cage_frame`（球笼本体）+ `scanner_cage_spokes`（支臂） | 合在一起时支臂会把"笼体"包围盒从 2R 拉到机身尺寸，`radius` 这个 config 就不再可预测；拆开后笼体包围盒恒为 `2R + 2·(筋厚/2 + 侧向余量)` |

**尺寸自洽性**：`radius` 语义仍是"节点所在球面的半径"。笼体实测包围盒 = `2R + 4.5`（R=95，即每侧 +2.25：半筋厚 1.5 + 节点盘边缘 0.75），R=45 时每侧 +1.07。测试据此用 `atol` 而不是等号，并在注释里写明这个偏移的来源。

**已知限制（非缺陷）**：球笼是视觉件，规划内核现在通过 `collision.tool_envelope_length_mm` 检查法兰到工具的保守胶囊，缺失该配置时结果明确降为 `partial`；完整 190 mm 壳体、支臂和节点盘仍未建模。要根治需要把完整球笼外形纳入 `CollisionModel`，这会改动冻结的碰撞契约与黄金轨迹 SHA256，仍不在本轮宣称完成。

**测试**：710 → **718 passed / 6 skipped**（新增 3 条：buckyball 拓扑 `V=60 / E=90 / 度数全 3 / V-E+F=2`；`marker_count` 被节点数封顶；支臂确实穿入机身与节点盘）。另改写了 5 条沿用 `LineSet` 假设的旧断言（`.points` → `.vertices`、`unlitLine` → `defaultLit`、首颗标志点不再固定在 `(0,R,100)` 而是"落在某个节点上且距球心恰为 R"）。

## T23 补强：关节拖动黑屏与卡顿根因记录（2026-11-30）

用户反馈：「调节关节轴角度的时候，会出现黑屏，渲染卡顿」，并附截图——画布只剩地面网格与工作区线框，机械臂与工件整体消失。

**先复现，再改代码**。无头脚本（1440×900，与画布同尺寸）按 `_populate_scene` 的真实做法跑 60 帧关节拖动：

| 阶段 | 中位耗时 |
|------|----------|
| 重新三角化 31 个 URDF 图元 + 球笼等 27 个道具 | 9.2 ms |
| `clear_geometry` + 重新 `add_geometry` 76 个对象 | 1.3 ms |
| `render_to_image` | 18.1 ms |
| **合计** | **28.7 ms（34.8 fps 上限）** |

黑帧：1440×900 下 60 帧出现 1 帧全黑；900×600 下 200 帧出现 **50 帧全黑（25%）**。全黑帧的像素均值为 0.00。
另有 200 帧变换路径（不清场景、不重铺）下仍有 9 帧全黑——说明 Filament 本身也会偶发返回空图像，与场景改动无关。

**两条根因**

1. **关节角在场景签名里**：`_scene_signature()` 含 `joint_angles`，拖动一次关节 → 签名变 → `_populate_scene` 清空整个场景、重铺 76 个对象、每个对象新建一个 `MaterialRecord`。这既是 28.7 ms/帧 的来源，也是 25% 全黑帧的来源（Filament 在逐帧 clear/add 的churn 下丢帧）。
2. **`_safe_render` 只做「上一帧回退」**：全黑帧被识别后返回 `_last_good_scene`，但若 churn 持续整段拖动，画面就在"卡住的旧帧"与"偶发黑帧"之间来回，观感即黑屏 + 卡顿。

**修法**

| 改动 | 说明 |
|------|------|
| 签名去姿态 | URDF 在位时 `joint_angles` 不再进签名（无 URDF 时机械臂是线骨架，仍随帧重建，保持原行为） |
| 姿态变换表 | `_populate_scene` 末尾记录 `_pose_bindings`（对象名 → link 索引）与 `_pose_ref_frames` / 其逆；`_update_pose_transforms()` 对每个对象下发 `frame_now @ inv(frame_built)`，实测 **0.16 ms / 57 个对象** |
| `arm_skeleton` 不再与 URDF 同画 | 它是无 URDF 时的兜底线骨架；姿态不再重铺后，留着会变成停在旧位姿的一条线（正是"关节没连好"的观感） |
| 链/约定变化即失效 | DOF 变了或帧来源从 `payload`（内核 `R(q)@T_origin` 约定）切到 `kinematics`（标准 URDF 约定）时，丢弃变换表并强制重建——两套约定混算会把机械臂撕开 |
| 预览恢复后补变换 | `_hide_props`/`_restore_props` 是"删除 + 重新添加"，重新添加的实体变换为单位阵，因此恢复后立刻重放变换表，否则扫描头会在一次预览渲染后跳回构建位姿 |
| 空帧重试 | `_safe_render` 先重渲一次再回退上一帧（实测 2/2 恢复）；`_render_retries` 计数留作诊断 |

**正确性验证**（不能只看截图）

- 把「变换后的顶点」与「按同一位姿重建的顶点」逐点比较：31 个 URDF 图元 + 27 个扫描头道具，最大偏差 **0.000000000 mm**。
- 真实 GUI 以 `INSPECT_STUDIO_DEMO=1` 连续拖动 8 s，`[scene] rebuild` 只出现 **1 次**（启动时那次），此前是每帧一次。
- 全量回归 **746 passed / 6 skipped**。

**遗留（非缺陷）**：工件转台滑块仍走重建路径——覆盖层的探针与显示网格在 `_scan_surface()` 里按当前转台角烘焙，换角度必须重算几何。黑帧由重试兜底，代价是拖动时仍有 ~29 ms/帧（约 34 fps）。

**排查入口**：`INSPECT_STUDIO_SCENE_DEBUG=1` 现在每重建一次打一行 `[scene] rebuild: N objects`。拖动关节时这行出现，就说明姿态变化又被变成了整场重建。

## T24 工具坐标系 Gizmo 与轨迹建模记录（2026-11-30）

需求：在 3D Scanner 测量坐标系处显示坐标系对象，用鼠标拖 Gizmo 调它的位姿，经运动学逆解反算机械臂位姿（机械臂跟随），
Gizmo 支持平移与旋转；并支持以当前位姿添加/插入轨迹点，形成「轨迹点 → 轨迹组」两级模型。

### 1. Gizmo 为什么是像素覆盖层，不是 3D 几何

画布是 `rendering.OffscreenRenderer(1440,900)` 渲一张图、塞进 DPG 纹理，**没有场景图编辑器**，DPG 画的东西也不能出现在
`INSPECT_STUDIO_SNAPSHOT` 导出的渲染帧里。而扫描头坐标系位于 108×72×52 mm 机身内部、外面还有 190 mm 球笼：
任何做成实体的三轴都只会有半截从壳体里扎出来，且随视角变化时隐时现。

因此手柄与三轴**烘焙进像素缓冲**（PIL 合成）：

| 决定 | 理由 |
|------|------|
| `GizmoCamera` 从 `_yaw/_pitch/_distance` 重建，不向 Open3D 反查矩阵 | 渲染器的矩阵是 GL clip 空间，不是毫米世界 |
| 垂直 FOV 50°，`sx = v·right/(z·tan25·aspect)` | 与 `setup_camera` 逐像素一致（实测红球像素质心差 0.6 px） |
| 拾取与绘制共用同一组折线 | 「看到哪根就能抓哪根」，不可能出现视觉/命中不一致 |
| 命中前先判眼后端点 | 眼后的点会镜像投影到画面里，制造幽灵命中区 |
| 合成在 `_safe_render` **之后**，且返回新数组 | `_last_good_scene` 是回退帧，画进去会留下手柄拖影 |
| 线宽两遍：暗描边 + 亮芯 | PIL 无抗锯齿线，3 px 裸线贴浅色工件上像贴纸 |

### 2. 演示臂其实只有 5 个有效自由度（本轮查出来的）

拖旋转手柄时 IK 不收敛，逐层排查：

1. 绕传感器原点旋转：X/Y 残差 7–45°、漂移 15–93 mm；只有绕世界 Z（底座 yaw）精确收敛。
2. 数值雅可比 SVD：**秩 4–5**，最小奇异值恒为 `0.0`；左零空间方向 `[~0,~0,~0,-0.89,-0.46,0]`
   —— roll/pitch 的某个组合不可达，yaw 永远可达。
3. 打印世界系关节轴：`q=0` 时 **J1/J2/J3 全部指向 (0,-1,0)**（三条平行轴 → 腕心只能在一个平面里动）。
4. 打印各 link 世界位置：`link_4` 与 `link_5` 原点重合，**J5 与 J6 都绕法兰轴 roll（完全同轴）**。

原本打算重写整个腕部拓扑，但那样会连带改动每一个 link 的 origin 与构件朝向，而这两者都被
`tests/test_t07_urdf_visual.py` 用来对拍冻结的规划器 DH 链（GUI 与内核必须指向同一台机器）。
最终只改**两个属性**：

| 改动 | 效果 | 为什么不动别的 |
|------|------|----------------|
| `joint_1` 的 origin rpy `(π/2,0,0)` → `0`（`(π/2,0,0)` 挪到 `joint_2` 的 origin） | J1 变成真正的底座 yaw，三条平行轴解除 | `link_1` 全是 X 向圆柱，绕 X 转不可见 → 零位几何与 `tool0` 位姿逐位不变 |
| 新增 `joint_axes = {5: (0,1,0)}`，只改 `joint_5` 的 `<axis>` | J5 不再与 J6 同轴 | 关节轴不进 origin、不进构件朝向，T07 的两条一致性断言全部保留 |

实测（随机位姿雅可比最小奇异值）：原模型 `0.00 / 5.8e-12`，改后 `1e-6` 量级（三档更好）。零位仍然奇异
（`2.9e-18`），这在 6R 臂上是正常现象（全伸展位）。

### 3. 平移与旋转用两个不同的验收口径（不假装都完美）

秩亏意味着「位置」与「姿态」不能同时精确。诚实的做法是让每种拖动只承诺自己那一半，另一半如实上报：

| 拖动 | 目标函数 | 收敛判据 | 实测 |
|------|----------|----------|------|
| 平移 | `position_weight=1.0`，受控点 = **传感器原点**（`tool_offset_mm=(0,0,120)`） | `convergence="position"`，0.5 mm | ≤0.3 mm，6–8 次迭代，3–4 ms |
| 旋转 | `position_weight=0.05`（把工具点按住、姿态优先） | `convergence="rotation"`，0.005 rad | 姿态残差 1.0–3.9°，工具点漂移 0.04–0.14 mm，13 ms |

三条都是用数据否掉一个"看起来更优雅"的方案：

- **`position_weight=0` 的纯姿态优先**：姿态精确（0.00°），但位置漂移 **229 mm** —— 求解器可以随便把整条臂平移去找
  解，画面上就是工具飞走。
- **`convergence="both"`**：平移时姿态残差永远到不了 0.01 rad（它本来就没在优化姿态），于是每次都跑满预算，
  **22 ms/帧**；改成只判位置后降到 3–4 ms。
- **受控点取法兰**：法兰位置 ≤2 mm，但 8° 的腕部漂移会把 120 mm 外的传感器原点推走 **16 mm**，
  即"鼠标下的那个点"跑掉了。加 `tool_offset_mm` 后误差直接定义在传感器原点上。

旋转步长上限也从 0.12 提到 0.25 rad：0.12 时沿近奇异流形爬得很慢，24 次迭代后仍差 5°，0.25 时同样预算下到 1.0°。

### 4. 轨迹模型与规划轨迹解耦

`sim/trajectory_model.py` 是**操作员手工示教**的点序列（关节点 + 工具帧），与规划器的 `Trajectory`（13 键冻结契约）
是两回事，绝不互相喂数据——否则会出现第二份"什么才是正确轨迹"的权威。

| 决定 | 理由 |
|------|------|
| `TrajectoryBook.revision` 单调递增，作为场景缓存键 | 只有增删改点才重建几何；选中点/切组**不动** revision，否则点一下列表就重铺整个工作单元 |
| `insert` 越界钳制而非抛错 | 列表框的选中比数据晚一帧，钳制到末尾更符合"插入到这里"的直觉 |
| 最后一组删除 = 清空该组 | 没有组的簿是非法状态，UI 会退化成一个空下拉框 |
| URDF 换 DOF 时 `drop_dof` 丢弃长度不符的点 | 6 维向量回放到 7 轴模型会喂垃圾给前六轴（与 `teach_points` 同样的教训） |
| 回放走关节空间、段时长夹在 0.25–1.6 s | 关节插值的中间位姿按构造必然合法，不会越界或翻分支；1° 的段不该一帧掠过，90° 的段也不该走十秒 |

### 5. 验收与遗留

- 新增 `tests/test_t24_tool_gizmo.py` **46 条**；全量回归 **792 passed / 6 skipped**。
- 实跑快照：`results/studio/t24_gizmo.png`（三轴 + 箭头 + 字母，位于球笼中心）、`t24_gizmo2.png`（去重字母 + 暗描边）、
  `t24_traj_prop.png`（轨迹点与折线，活动组亮/非活动组暗）。
- 遗留：腕部秩亏是**模型属性**而非缺陷；若要真正 6 自由度，需按真实 6R 拓扑重写腕部并同步更新 T07 的 DH 对拍断言与
  全部大视距验收图，收益/风险比不划算。轨迹点目前只在世界系画球 + 折线，不做速度/时间标注（那是规划器的职责）。

## T25 Console 日志窗口 / 半帧撕裂 / 工件盒绕向记录（2026-12-01）

现场报告三件事：调关节后**大面积黑屏**、需要能看**运行日志**的窗口、**探测区域高亮反了**
（"能测到的没高亮，测不到的反而是亮的"）。三件事的根因彼此无关，逐一记录。

### 1. 黑屏不是"整帧丢失"，而是"半帧撕裂"

T23 的守卫按 `mean < 1.5` 抓全黑帧。用户截图里黑的是**画布上部约 60%**，下部照常渲染，
平均亮度约 7.2，**根本不触发旧判据**，于是被当成正常帧贴上了画布。

隔离复现（1440×900、24 个盒子、只做 `set_geometry_transform` + `setup_camera` + `render_to_image`）：
60 帧全干净 → 说明"变换 + 重渲染"本身不会撕。换到真实工作台后：
`dark=0.682 / top=0.0 / bot=21.5 / first-lit-row=536`。

再往下追，用真实工作台的探针统计（不猜，直接数）：

| 变体 | 每次读回损坏率 |
|------|----------------|
| 静止场景（什么都不动） | 17/200 帧 |
| 只动相机 | 56/200 |
| 只动位姿 | 23/200 |
| 完整工作台（demo 运动） | **约 70%** |
| 关掉扫描图层 | 约 72% |
| 改离屏分辨率 1440×900 → 960×600 | 约 68%（只影响帧率，不影响损坏率） |
| 关掉全部四路预览窗 | 约 73% |

结论：损坏率与"改了什么"几乎无关，也与自己的代码路径无关——**Filament 的 Vulkan 读回没有和渲染做栅栏同步**，
`render_to_image()` 的文档写着 "blocking until the image is returned"，但等的只是拷贝完成，
不是渲染完成。读回的是一条**尚未写完的 swapchain 图像**：整幅全 0，或写了前几行之后的半帧。
`render_to_depth_image()` 去当同步点更糟（损坏率反升到 58%）。

### 2. 守卫策略：算力花在帧数上，不要在同一毫秒内连试

原来的实现是每次绘制连试 3 次，全坏才回退。实测这个策略**算错了账**：代价随尝试次数线性增长，
成功率却是次线性的（同一毫秒内的几次读回高度相关），于是——

| 策略 | 完整画面/秒 | 停留旧帧 |
|------|-------------|----------|
| 1 次 | ~7 | 70% |
| 2 次 | ~5.6 | 44% |
| 3 次 | ~3.5 | 51% |

改为 **每次绘制只试一次，损坏就把画布标脏、下一拍再试**（`_DAMAGE_RETRY_TICKS=6` 拍后停手），
实测完整画面 3.6 → 5.6 fps，且**永不把损坏帧交给画布**。
新判据：任一通道亮度 < 3 的像素占比 > 1% 即判损坏——本场景不可能产生纯黑
（背景 tone-map 后是 (10,14,23)，最暗材质约 (40,44,50)），所以 `< 3` 只可能来自没写过的缓冲区。
抽样按 4×4 网格（~60 µs/帧），比全量 1.4 ms 省两个数量级。

取舍记录：

- **首次绘制就损坏时给纯背景占位**，不给半帧黑块。占位帧不叠 Gizmo（手柄是按场景投影出来的，
  场景不在画面里时画出来只是误导）。
- **不重建 renderer**（T15 的禁忌仍然有效），也不 `clear_geometry`。
- **快照导出走 `_complete_paint`（最多 8 次）**：8 次全坏的概率约 1/7000，而快照是一次性交付物，值得多花几次渲染。
- **不追着修驱动**：这是 Open3D 0.20.0 + Filament Vulkan + 595.95 驱动的组合缺陷，Python 侧拿不到栅栏 API
  （`OffscreenRenderer` 只暴露 `render_to_image` / `render_to_depth_image` / `setup_camera` / `scene`）。
  能做的只有"验帧 + 重试 + 永不显示坏帧"，并把损坏率公开到「诊断」页与快照 payload（`render.damaged_reads`）。

### 3. 探测区域高亮反了：占位工件盒的绕向朝内

`scenario._box_mesh` 的 12 个三角形绕向是**朝实体内部**的（签名体积为负）。
`sim/scan_coverage` 的背剔除判据是 `n·(sensor − p) > 0`，于是**朝向传感器的那一面被剔掉、背面被点亮**——
正是"能测到的没高亮、测不到的反而高亮"。Open3D 也按同一绕向推法线，所以盒子看起来像"从内部被照亮"。

同时发现第二个问题：8 个顶点共享 + 法线全部写死 `[0,0,1]`。`Mesh.normals` 是**载重字段**（内核
`RayHitSurface` 在射线命中处插值它），所以只改绕向不改法线会让规划结果漂；而改成"按面积加权求 8 个顶点法线"
更糟——角点法线会变成体对角线，插值法线偏 45°，4 条 T05 断言直接失败（`stations=3 valid=False`）。

最终方案：**24 顶点，每个面独立 4 顶点 + 2 个三角形 + 该面精确外法线**。验收口径写进测试：

| 断言 | 值 |
|------|-----|
| 顶点 / 三角形数 | 24 / 12 |
| 签名体积 | +24 000 000（= 400×300×200） |
| 三角绕向 vs 储存法线夹角 | 0.0°（全部 12 面 × 3 顶点） |
| 顶面法线 | 恰为 `[0,0,1]`，4 个顶点 |
| 覆盖判定比例 | 由 0.0000/0.0113 → **0.0288**，拒绝原因从"几乎全部 `behind_sensor`"变为 `out_of_fov / projector_incidence / out_of_dof` |

`scan_coverage.vertex_normals` 另加**签名体积自检**：`volume = Σ v0·(v1×v2)/6 < 0` 时整体翻转法线。
这条是防御性的——内向绕向出现过两次（手写盒 + 导入网格），下次不该再靠肉眼发现。

### 4. Console 日志窗口

`sim/studio_log.py`（纯标准库，可无头单测）：`LogBuffer` 环形缓冲（800 条、`revision` 单调、`seq` 递增）
+ `StderrTee`（镜像 `sys.stderr`，委托 `fileno()`/`isatty()`/`encoding`，因此 Filament/Open3D 的 C 层日志也能进窗）。

两条踩过的坑：

- **不节流的诊断打印会自我进食**：`[console] visible rows=…` 打在 stderr 上，被 tee 收进缓冲，
  缓冲变化又触发下一行打印——一帧一行，永远涨。诊断行必须节流（现为 2 s）。
- **日志文件不能只在 `finally` 里写**：`timeout` / 任务管理器 / 崩溃都不走 `finally`。
  改为运行中每 0.5 s 覆写 `INSPECT_STUDIO_LOG_FILE`。

窗口本身按 `revision` 增量追加，`seq` 不连续才重铺尾部 200 行，超过 400 行收回，
0.2 s 节流——与 3D 画布无关，不会拖慢渲染。

### 5. 验收与遗留

- 新增 `tests/test_t25_console_and_frames.py` **26 条**；全量回归 **818 passed / 6 skipped**。
- 实跑快照：`results/studio/t25_final.png`（URDF + 演示臂，`unlit=0.0000`，无黑带）、
  `results/studio/t25_scan.png`（站点位姿，工件顶面朝扫描仪一侧的琥珀色高亮，`unlit=0.0000`）、
  `results/studio/t25_console.log`（Console 数据源，5 行可读）。
- 遗留 1：**`--urdf` 下覆盖率为 0% 是几何事实，不是 bug**。日志会把原因写清
  （`out_of_fov / out_of_dof / projector_incidence`）：演示臂是秩亏 5 自由度，
  随机搜索 6 万个姿态也找不到"视线垂直朝下 + 距离落在 350–650 mm"的位姿，
  斜看时入射角 63° > 45° 上限，故无点可测。真实 URDF 的安装角不同，结论会变。
- 遗留 2：**读回损坏本身未消除**（驱动层），只保证"永不显示"。代价是拖动时约 44% 的绘制停留在上一帧，
  观感是偶发顿感而非黑屏。若后续换上能暴露栅栏的渲染后端，应优先替换 `_grab_frame`。
- 遗留 3：`_MAX_UNLIT_FRACTION` 的 1% 阈值按本场景材质标定。若将来把背景改成真正的黑
  （或加一层纯黑遮罩/暗角），判据会误报，须同步改成"按背景色差判定"。

## T26 开源调研落地记录（2026-12-01）

用户要求「搜索当前项目相关的 GitHub 开源项目，补齐功能缺失、借鉴效果好的地方」。
检索与筛选见 `docs/research/weekly/2026-12-01-每周技术调研.md`；本轮只落地**不碰冻结内核、
不引入新依赖、不破坏黄金 SHA256** 的三项能力。

### 1. 手眼标定：从配置占位到可用变换

`configs/robot.json:flange_to_sensor` 与 `configs/cell.json` 的 Tracker 外参此前全是
`null` / `TODO_CONFIRM`，仿真值写在 `simulation_assumptions` 里——实机迁移时无法回填。
新增 `sim/hand_eye.py`（NumPy + 标准库）：

- eye-in-hand：以 `G_i X C_i` 恒定推导 `G_0⁻¹G_i X = X C_0 C_i⁻¹`。
  **四元数线性式 `L(q_A)q_X = R(q_B)q_X` 的系数矩阵是反对称的、零空间有两维**，
  取最小奇异向量得到的是错误旋转（实测偏 76°）。改用轴对齐 Wahba 解
  `R_X a_B = a_A` + 平移最小二乘，再以 SE(3) Gauss-Newton 精修。
- eye-to-hand：正交 Procrustes 直接解 `G_i = X C_i`。
- 借鉴 MIT 的 `realsense-hand-eye-calibration` 的四项设计：多方法对比选优、
  姿态多样性诊断（旋转范围 / 平移秩 / 条件数）、按靶标在基座系的一致性剔除外点、
  用**物理不变量**而非代数 `‖AX−XB‖` 验证。
- 拒绝退化输入：少于 3 对样本、非刚体矩阵、纯平移位姿（相对旋转为零时旋转不可观测）
  一律报错，不给「看起来成功」的假解。
- `calibrate` 子命令输出 `config_patch`，直接给出 `flange_to_sensor` 的 x/y/z/qx/qy/qz/qw。

验收：合成数据无噪声位置/旋转误差 < 1e-6；0.2 mm 噪声下 < 2 mm / 1°；
eye-to-hand 精确；异常样本可被识别并剔除。

### 2. 有效测量覆盖率（调研 P1）

内核 `SensorModel.is_measurable` 给出几何布尔/质量，但反光/深色面「扫得到却无深度」。
新增 `sim/measurement_quality.py`：距离 / 入射角 / 归一化强度 → 四参数逻辑回归
`P(usable depth)`，面积加权输出有效覆盖率；`quality` 子命令可拟合实测样本，
无数据时用保守先验。只做后处理，不修改内核判定——几何覆盖率仍是规划的唯一权威。

### 3. 候选视点生成与集合覆盖

新增 `sim/viewpoint_sampling.py`：Fibonacci 半球准均匀采样 + `look_at` 位姿枚举 +
贪心 set cover。借鉴 `ViewPathPlaning` 的两级结构与 `MicroSplat`/`active_mapping_3D`
的 Fibonacci 候选思想；只实现确定性的贪心部分，随机优化器因不可复现被排除。
与内核规划器解耦，可独立调用。

### 4. 取舍与遗留

- 三项都是**可插拔的纯函数层**，不改 C++、不改轨迹契约、不改 GUI 帧循环，
  因此黄金 SHA256 与既有 818 条断言不受影响；新增 21 条测试，全量 **839 passed / 6 skipped**。
- 未做：把这些能力接进 Ribbon 工作台的按钮/图层。GUI 改动历来是回归高发区
  （DPG 回调、read-back 撕裂、URDF 双约定），本轮先以 CLI + 库函数交付；
  若要在界面里显示候选视点或有效覆盖率热图，应另开一轮并走离屏快照验收。
- 「有效测量覆盖率」尚无真机数据验证，默认模型是显式标注的保守先验，
  不能当标定结果使用。

## UI/UX 取图链路整改（2026-12-01）

用户反馈：「各位姿/轨迹点获取仿真图像/点云的操作更清晰，结果更直观、方便交互」。
本轮先做证据审查，再改交互链路；不碰内核、不改冻结轨迹契约、不引入新依赖。

| 审查发现 | 根因 | 处置 |
|---|---|---|
| 想看某轨迹点的 Scanner 视图，要在运动学页选点、视图页开预览、预览窗切模式三处来回跳 | 「位姿来源」「相机」「结果」是三套彼此不知道的控件 | 新增独立「取图」页签（F6 / 菜单），把「选来源 → 定位 → 选相机与模式 → 捕获」做成一条线性流程 |
| 开几个预览窗会改变工作区宽度，预览位置随数量重排，刚找到的窗口换了地方 | 预览窗既是实时监视器又被当作取图结果 | 预览窗职责不变；取图结果冻结后直接占用 3D 主画布，画布顶部写明来源/模式，画布内提供「返回 3D 场景」 |
| 捕获后继续拖动关节，画面跟着变，无法确认刚才是哪个位姿的结果 | 旧链路没有「冻结结果」概念 | 捕获结果复制 RGB / 深度缓冲并打上来源标签；后续姿态变化不再改写它，只有显式返回才恢复实时场景 |
| 结果图没有上下文，不知道来自站点几 / 哪个轨迹点 / 什么模式 / 有效点多少 | 预览窗 HUD 只写模式与检测数 | 结果说明统一输出来源、相机、模式、分辨率、中心工作距或点云有效点数，并随 PNG 文件命名与快照 JSON 一起走 |
| 无站点 / 空轨迹组时按钮仍像能用，点了没反应 | 来源可用性没有集中校验 | `sim/capture_workflow.py` 统一校验并给出「载荷中没有规划测量站点」等明确原因；不可用控件置灰且动作侧守卫 |
| 选站点 / 轨迹点取图会悄悄移动机械臂，和实时预览互相污染 | 旧实现只能改当前位姿再拍 | 捕获支持 `tool_override` / `frames_override`：站点和轨迹点按记录的工具位姿直接渲染，不动当前臂；只有显式「定位到该位姿」才改仿真臂 |

验收：

- 新增 `sim/capture_workflow.py`（纯函数、可无头单测）+ `tests/test_t27_capture_workflow.py`（11 条），
  覆盖来源校验、轨迹组/点解析、点云模式强制、结果说明、冻结语义、导出与快照行为。
- 全量 **850 passed / 6 skipped**（6 skip 仍是 CPU-only 下 CUDA 对拍）。
- 真实离屏验收：`results/ui_t27/studio_t27.png`（常规 3D 画布）与
  `results/ui_t27/studio_t27_capture2.png`（取图结果画布，可见 Scanner 测量窗与条纹）。
  `INSPECT_STUDIO_CAPTURE=1` 会在启动后自动捕获一次，便于无头回归。
- 取舍：取图页不喂规划器；轨迹点仍是示教点，不冒充规划器的 13 键 `Trajectory`。

## 四路预览停靠整改（2026-12-01）

用户反馈：刚启动时四路预览可见，在 3D 视口里拖拽改视角后四个窗口一起「消失」。

| 现象 | 根因 | 处置 |
|---|---|---|
| 拖拽主画布后四路预览同时不见，勾选框却仍显示打开 | 1080p/720p 下 `arrange_workspace` 回落到 `float`，四个顶层预览窗浮在 `studio_main` 上；点击/拖拽画布使主窗获得焦点并置顶，把预览全部盖住。DPG 的 `is_item_visible` 对「被遮挡」仍返回 `True`，旧关闭检测看不到这件事 | 预览改为 `studio_main` 内部的固定停靠条（child window），子窗不可能被父窗盖住；移除 `set_item_pos` 浮动定位。纯函数 `arrange_workspace` 保留不动，供启动视口规划与既有测试使用 |
| 停靠 child window 首帧 `is_item_visible` 抛 `KeyError: 'visible'`，工作台启动即降级 | DPG 对尚未布局的 child window 没有 `visible` 状态键；旧关闭检测直接索引该键 | 改为以 `get_item_configuration(...)["show"]` 为准，`is_item_visible` 退化为兜底且异常不再冒泡 |
| 只开一个预览时停靠条被撑到上千像素高 | 格宽均分无上限，单路时铺满整个客户端宽度 | 新增 `DOCK_MAX_PREVIEW_W = 520`；零预览时 `docked_preview_geometry` 返回全零，停靠条不占高度 |
| 关闭一个预览后其余变宽、停靠条变高、3D 画布跟着跳动 | 格宽按当前打开数量重算 | 格宽固定按四路满员计算，开关只改变占用格数，画布高度不再跳动 |
| 停靠后四路预览没有标题，难以分辨 | child window 不绘制标题栏 | 每格增加显式来源标题行，并把 `DOCK_CHROME_H` 提到 98 给它留出空间 |

验收：

- 新增 `tests/test_t28_preview_dock.py`（8 条），覆盖格宽上限/下限、宽高比、零预览收缩、
  停靠条与 3D `scene_rect` 不相交、停靠 child 尺寸下发、开关不重排、缺 `visible` 键时不崩。
- 更新 `tests/test_t17_studio_layout.py` 的命中测试到停靠格宽；`test_t15_preview_zoom_pan.py`
  的 DPG 桩补 `child_window`。全量 **858 passed / 6 skipped**。
- 真实 GUI 验收：`results/ui_t28/dock6_before.png` 与 `dock6_after.png`。四路预览在 3D 画布下方横向停靠；
  在画布内拖拽改变相机角度后四路仍在原位，没有再被遮挡。
- 取舍：预览不再是可独立拖到屏幕任意位置的浮动窗，换来任何分辨率下都不会丢失。
  取图结果仍走主画布冻结显示，与实时预览互不干扰。

## GPU-first Scanner 实施（2026-12-02）：已完成边界与未验证项

本轮按 `.agents/tasks/gpu-scanner-feature-2026-12-01/GPU_FIRST_SCANNER_DESIGN.md` 实施阶段 1–3、阶段 4 的 stage kernel 框架，以及阶段 5 的无头与 GUI 部分。
测试基线 **1107 → 1284 passed / 6 skipped**（6 skip 仍是 CPU-only 下的 CUDA 对拍）。

已落地（均有测试背书）：

| 阶段 | 交付 | 证据 |
|---|---|---|
| 1 | `ScannerCapability`/`EffectiveFov`/`Sha256` 内核契约、schema 0.1→2.0 迁移、两套预设 digest、15 个 §10.5 错误码 + CLI 退出码集合 | `tests/test_scanner_capability.py`、`test_scanner_templates.py` |
| 2 | 统一可检测性判定链（64-bit reason mask、主因顺序、三级分类、ThresholdEvidence、SoA 批、`HeatmapDataset` 1.0） | `tests/test_measurability_chain.py`（23 条） |
| 3 | `PlanInputFingerprint` + `ExportGate` + report 新字段 + 重规划状态机与内核门禁桥接 + CLI `--require-exportable` | `tests/test_export_gate.py`、`test_replan_invalidation.py`、`test_t05_cli.py` |
| 4 | 分层 stage kernel（Transform/FOV-WD-DOF/Incidence/HeatmapReduce）、SoA 分块、固定顺序归约、预算/OOM/超时 fail-closed、CPU fallback、stage parity 比较 | `tests/test_stage_kernels.py`（58 条） |
| 5（无头） | `SimulationTimeline` 确定性采样 + `SimulationValidator` + `SimulationState` 播放状态 + report `simulation` 段 | `tests/test_simulation.py` |
| 5（GUI） | `StudioViewModel`（§10.6 十一字段 + banner/export_gate）、状态横幅、导出按钮门禁灰化、时间轴控制面板（播放/步进/站点跳转/倍速/循环/视角）、`station_index` 绝对跳站、`snapshot()["view_model"]` 离屏验收、CLI 传递 `motion_timing` 让时间轴用真实秒 | `tests/test_studio_view_model.py`（21 条）、`tests/test_studio_view_panel.py`（13 条，含真实 DearPyGui 无窗口用例） |

**未完成、且不得被当成已完成的部分：**

| 项目 | 当前状态 | 为什么不能宣称完成 |
|---|---|---|
| 严格 swept CCD（§8.4、阶段 6 独立里程碑） | 仍是采样/近似查询，`proof_status` 恒为 `approximate`/`partial` | 端点胶囊+中轨迹近似只能预筛；改名成 `complete` 会让所有导出证据失效 |
| CUDA 业务 parity（§9.5 第 3 级） | 本机 `USE_CUDA=OFF`，`stage_cuda_available()` 为 false，`--backend cuda` 走 `BACKEND_MISMATCH` | 没有真实 RTX job 的 stage/business parity，GPU 只能 benchmark，不允许生产 export |
| 阶段 6 文档/许可/CI 证据（design 02/03/06、hash log、implementation-plan、`docs/license-evidence.json` 新增条目） | 仅本文件记录 | 需要与发布门禁一起提交，避免出现"文档说已通过、证据缺失" |
| 生产导出路径接入 GUI 按钮 | 按钮按门禁灰化，点击只写审计与状态提示；产物仍由 CLI `--out` / `--require-exportable` 写出 | GUI 没有 report 构建上下文（fingerprint/标定/CUDA parity），在无证据时自行写盘会绕过 fail-closed |
| `coverage.json` 三段分类落地 | `classification_available=false`，GUI 的 `best_count/degraded_count` 保持 0 并显式声明不可用 | 内核尚未产出逐点三级分类；在 Python 侧按 quality 阈值推算就是复制判定链 |
| 机器人自碰撞实体化、完整碰撞实体范围 | 仍是 opt-in 且默认关闭，关闭期间写入 `unmodeled_entities`，证明保持 partial | 与严格 CCD 同属"完整连续证明"前提 |

### 2026-12-02 下午：内核 pyd 过期导致的「假绿」与当前回归状态

本日早些时候汇报的 **1284 passed / 6 skipped 是过期 pyd 上的假绿**：`cpp/bindings/` 与 `cpp/src/` 在 10:54 有改动，
而 `build/skbuild/Release/` 和 site-packages 的 `inspect_core.cp313-win_amd64.pyd` 停留在 07:58。
用户双击 `启动InspectStudio.bat` 直接触发 `AttributeError: all_pose_verdicts`，才暴露该问题。
重编并同步后，全量回归为 **1256 passed / 7 skipped / 31 failed**（`results/gpu_scanner/after_rebuild3.log`）。

| 待决项 | 当前状态 | 需要用户决策 |
|---|---|---|
| 默认场景在 target=1.0 下仍不可行 | 用户选择 B+C：规划器已补访报告中的零增益站点，覆盖率重新成为可证明下界（p02 的真实否决是 `below_min_scan_distance`）；GUI 以诊断模式打开、导出仍 fail-closed。A（调默认配置/目标）**未采纳**，golden SHA256 与规划语义未改 | 已决议：保持 target=1.0 的不可行判决；需要 100% 覆盖须换硬件/标定或显式降低目标 |
| 构建产物同步 | 沙箱拦截 `cl.exe`，必须用 `python -m cmake --build build/skbuild --config Release --target inspect_core` 后手动 `cp .pyd` 到 site-packages；原 `scripts/build_core.sh` 失败即退出且不同步 | 是否把绕过路径固化进 `scripts/build_core.sh`，或调整安全策略让原脚本可用 |
| `coverage.json` 三级分类 | 重编后内核已产出 `classification.class_counts` / `reason_counts`，CLI 报告显示 `available=true`；早前"仅 `classification_available=false`"的记录已过时 | 需要把分类数值纳入黄金基准与 GUI 展示契约（GUI 目前仍保守取 0） |

### 2026-12-02 晚：B + C 已实施（用户决策）

- **B（规划器覆盖证据）**：`Planner::SelectStations` 在策略因零边际增益停止后，按报告顺序补访
  `selected_pose_indices` 中尚未访问、且 `gain <= 0` 的站点，记入 `Selection::certificateStationsAppended`
  并输出 `coverage_certificate_stations_appended` 审计警告。`reportSetIsSubset` 恢复 →
  `global_coverage` 重新是**可证明下界**，`coverage_unverified: selection_not_superset` 消失。
  自定义策略主动拒绝**正增益**站点时不被"修复"，仍报 `selection_not_superset`（`test_t04_planner.py` 钉住）。
  默认场景现在是 `COVERAGE_SHORTFALL`（p02 `below_min_scan_distance`，8/9 < 1.0），这是真实硬件约束，不是规划器缺陷。
- **C（诊断模式）**：CLI 在启动 Studio **之前**构造 `plan_diagnostic`（code/message/规划器原始警告/覆盖率/目标），
  经 `_studio_payload` 进入 view model。`StudioViewModel` 1.1 增加 `diagnostic` 字段：
  横幅显示 `规划不可行（诊断模式：<code>）`，导出门禁无条件加入 `PLAN_INFEASIBLE`；
  脏编辑优先显示「规划已失效」，下一次可行重规划会清除诊断。退出码 3 与报告状态不变。
- **顺带修复**：`sim/studio_gui.py` 的「诊断」页签有一组重复 `diag_heatmap/diag_simulation/diag_frame_evidence`
  标签，真实 DearPyGui 直接以 "Alias already exists" 拒绝构建窗口（假 DPG 测不出）；已去重，并由真实 DPG 无窗口用例守住。
  `StudioViewModel.set_simulation_verdict` 缺 `PlanState` 导入（NameError 路径）已补。
  CLI `schema` 子命令的 parser 注册丢失（dispatch 仍在）已恢复。
- **测试**：B 两个新用例；C 四个 view-model 用例 + 两个 CLI 载荷用例；
  受新 capability 影响的 CLI 测试夹具显式声明其契约（能力测试显式 `--scanner-template`，
  其余用 `--sensors configs/sensors.json` 保持原有语义），并更新已过时的 `status/backend/gate code` 断言。
  全量 **1295 passed / 7 skipped**（`results/gpu_scanner/after_bc_final.log`）。

### 2026-12-02 夜：主视图 Tracker / 工件缺失、关节角不联动（用户现场反馈）

用户从 `启动InspectStudio.bat` 进入后报告：主视图看不到固定双目 Tracker、看不到被测件实体（只剩一个线框箱体），拖动关节角时机械臂位姿不更新。逐条定位后确认是**两条**根因链，与红色诊断横幅无关（横幅只写文本与导出门禁，不参与场景构建）。

| 现象 | 根因 | 处置 |
|---|---|---|
| Tracker 不见 + 工件只剩线框 | `_studio_payload()` 在 Scanner 证据整合时丢了 `scene_dataset`；主视图的相机列表与 `workpiece.triangles` 都只从这一个字段读取，拿到 `{}` 就静默跳过两类几何。底部 dock 用合成假相机兜底，所以"dock 里有、主视图没有" | `_studio_payload()` 恢复 `"scene_dataset": scenario.dataset`（与 `render_interactive`/`render` 同源）；反转原先"不序列化 scene_dataset"的过时断言 |
| 关节角变化但臂不动 | `_sync_simulation_pose()` 装入的 timeline 帧被 `_current_frames()` 无条件优先返回，且 `_timeline_frame` 全项目无清除点；手动示教只改 `state.joint_angles`，渲染仍拿旧帧算 `frame_now @ inv(frame_built) = I` | 手动示教动作（`joint`/`joint_vector`/`joint_home`/`ik`/`teach_recall`/`traj_recall` 等）显式清除 `_timeline_frame`，播放在下次光标变化时重新接管；`_pose_frame_source()` 改为返回**实际**帧源而非按 DOF 猜测，堵住内核 `R(q)@T_origin` 与 GUI 标准 URDF 跨约定组合 |

**验收**：离屏快照 `results/verify_tracker_workpiece.png` 中白色实体工件（带标志点）与两根紫色 Tracker 立柱均已出现；黄色线框是 Scanner 视场，属正常。全量 **1297 passed / 7 skipped**（较基线 +2 条回归：`test_manual_joint_takes_over_a_frozen_timeline_frame`、`test_infeasible_still_delivers_a_renderable_workcell`）。

**未改动**：`_scene_signature()` 的 URDF 分支仍不含关节向量，姿态变化继续走纯变换表（`~0.16 ms`），没有退回逐帧重建；`_safe_render()` 的读回验帧逻辑保持不变。

### 2026-12-02 深夜：Tracker / 球笼按参考图重做 + 启动不自动规划（用户现场反馈）

用户给出产品参考图（横杆式固定双目 Tracker 立于三脚架 + 碳纤维球笼带银色反光标志球），指出当前建模（两根独立紫色立柱 + 琥珀色标志点）与实物差距过大；并要求软件启动时不自动规划，待用户指定目标后点「开始规划」再执行。

**Tracker 建模**（`sim/scene_props.py::build_tracker_props` 重写）：两台固定相机现在是一根横杆的两端（而非两根独立立柱），中央有绿色状态面板，共用一个三脚架（中央立柱 + 三条 120° 支腿 + 脚垫）。镜头按内核 `TrackerVisibilityChecker` 的 local +Z 光轴约定放置在相机头正面——旧实现误按 viewer 的 -Z 注释把镜头放到头后面。场景 tag 保留 `tracker_body_<i>` / `tracker_lens_<i>_…` / `tracker_stand_0` / `tracker_base_<i>` 以维持可见性分组与快照兼容。

**球笼**（`sim/scene_props.py::build_scanner_prop`）：标志球由琥珀色改为银白反光色（贴合参考图的镀铬球），底部补一个带六个螺栓孔的法兰盘（`scanner_cage_flange`，纯视觉，不改标志点布局与可见性）。

**Tracker 位置**（`configs/cell.json::simulation_assumptions.tracker.cameras`）：横杆中点由 (0,0,1500) 移到 (600,0,1200)——离机械臂基座 600 mm、相机高度降 300 mm；左右镜头 x=780/420（基线 360 mm），光轴 look-at 球笼世界中心 (140,-205,577)。这是未标定仿真假设值，实机须用标定回填。

**取景**：`_CENTER` 由 (250,-150,350) 改为 (350,-60,520)，默认/预设距离 1650→2250 mm，否则 1200 mm 高的横杆会被裁出画面顶部。

**启动不规划**（`python/inspect_studio/cli.py`）：`--studio` 默认进入只读工作台（`NO_PLAN`），不执行 `_plan_core`；新增 `--plan-on-start` 作为脚本化显式入口。规划页文案改为「指定目标后点『开始规划并应用』（F5）」。未规划时导出继续 fail-closed。

**可见性实测**：以球笼中心为 look-at 目标扫描多组位置——负 Y 侧会被工件完全遮挡（`vis_occluded=28`），+X 侧 (600,0,1200) 为 28/28 可见、0 拒绝、覆盖 8/9 不变（优于原 22/28）。

**验收**：快照 `results/verify_tracker_final.png` 确认横杆双目（红色镜头环、中央绿色面板）、三脚架三腿、银色球笼均完整在画面内。全量 **1300 passed / 7 skipped**。更新 T10 几何断言、T05 拒绝数断言（新配置 0 拒绝为正确结果）、T18 四元数测试（改为直接验证 `_quaternion_component` 保留显式 0.0）。

### 2026-12-03：五项现场问题的根因修复（Tracker 黑屏 / 位姿冻结 / 布局 / Scanner 画面 / 标志点）

**Tracker 双目小窗全黑 —— 光轴约定冲突（确定性根因）**：`configs/cell.json` 的相机四元数是内核 `TrackerVisibilityChecker` 的 local **+Z** 前向约定（`pCamera.z()>0`），而 `sensor_views.project_points` / `camera_sim.depth_from_geometry` / 离屏渲染全部按 local **−Z** 前向。数值复算：原四元数双目检出 **0/0**，按 `q ⊗ Ry(π)` 变换后 **8/8**。修复放在数据边界：`scenario._tracker_cameras` 额外发布 `preview_quaternion_wxyz`，`studio_gui._preview_context` 优先取它；原 `quaternion_wxyz` 继续驱动 3D 机身与规划可见性，两套约定不混用。手构造 payload 的测试相机（无该字段、−Z 约定）行为不变。

**关节/Gizmo 位姿冻结**：`_update_pose_transforms()` 在帧源或 DOF 不匹配、以及 setter 失败的两条失效分支里只清 `_scene_signature_cache`，而 `pump()` 在调用 `render_scene()` **之前**已清 `_scene_dirty` —— 于是这一 tick 既不更新变换也不重建，下一 tick 直接跳过，机械臂永久停在上一个位姿。两处补 `self._scene_dirty = True`。另把四路预览队列由 `set` 改为按 `VIEW_NAMES` 排序的 `list`，Tracker 两窗先刷；预览空帧不再强制重建 1440×900 主画布（曾与黑屏叠加放大卡顿）；初始 texture 用场景背景色而非纯黑，区分「未渲染」与「坏帧」。

**Tracker 位置**：横杆中点 `(600,0,1200)` → **`(900,0,1000)`**（再远 300 mm、再矮 200 mm），镜头 x=1080/720（基线 360 mm），按内核 +Z 约定重算 look-at 四元数。十组候选实测均为 28/28 可见、0 拒绝、覆盖 8/9 不变；负 Y 侧仍被工件完全遮挡。

**Scanner 画面**：变换链核对无误（URDF 末端只组合一次 `flange_to_sensor`，`_sensor_camera_flip` 只翻一次）。默认关节角全零时 sensor 朝 −Y 而工件在 +Y/−Z，确实没有表面在视场里——渲染是诚实的，但一片灰白容易被误判为故障。现在 `scanner_camera` 在无有效深度时叠加 `NO SURFACE IN FOV`，与点云窗的 `NO POINTS IN FOV` 一致；**不**偷改被测试钉住的默认关节角。新增 `INSPECT_STUDIO_VIEW_SNAPSHOT_DIR` 诊断导出钩子，用真实 GUI 渲染路径落盘四个小窗图像，纳入离屏验收。

**球笼标志点簇状化**：`scene_props.cluster_marker_nodes()` 用 Fibonacci 簇中心 + 簇内黄金角小螺旋生成 6 簇 × 6 = 36 个座位，替代原来的「最远点采样 20 球」（均匀分散）。`build_scanner_prop` 与 `cage_marker_world_positions` 复用同一生成器，3D 场景与 Tracker 预览不漂移。60 节点 / 90 筋条的碳纤维骨架保持不变，避免无谓破坏拓扑契约。规划侧 8 点仍由 `simulation_assumptions.ball_cage` 控制（未标定假设），不随视觉造型改动。

**验收**：全量 **1303 passed / 7 skipped**（基线 1300，新增 3 条回归）；`results/verify_five_fixes.png` 确认主视图布局；`results/view_snapshots/` 四个视图导出确认 Tracker 双目有场景画面、Scanner 有明确诊断提示。新增 `tests/test_tracker_preview_convention.py` 锁定四元数边界，T09 新增失效分支复绘测试，T23 改为验证预览顺序。

### 2026-12-03 晚：撕裂帧/条纹/Tracker 顺拐/关节自碰撞/UI 精细化

用户现场反馈五点：Scanner 条纹在移动视角时撕裂并出现底部纯黑块；Tracker 双目偶发局部黑块且更新延迟；Tracker 横杆看起来"顺拐"；机械臂可拖进自碰撞姿态；界面控件粗糙。

**预览路径补读回必验帧（黑块同源）**：`_render_camera_frame()` 原先用 `_blank_frame()`（整图均值 < 1.5）判坏帧，而主画布用 `_frame_problem()` 的 `_unlit_fraction() > 1%` 检出"顶部半幅未写回"的撕裂帧（历史实测 torn 22%~77%）。局部黑带把均值抬高，预览于是把撕裂帧当作正常帧上传——Tracker 局部黑块与 Scanner 底部黑块是同一根因。现在预览复用 `_frame_problem()` 并用 `_RENDER_ATTEMPTS` 有界重试；仍失败则返回 `None` 保留上一帧，**不重建 renderer、不强制重建主画布**。

**条纹撕裂三因**：① 上述坏帧；② `depth > 0` 硬门控把条纹贴到 GPU 未绘制的像素、并在轮廓处硬切；③ 坏帧时若仍发布新位姿的 CPU depth，会与旧 RGB 错配。修复：条纹 mask 过 3×3 box 羽化（一像素软边，无新依赖），且 `_render_camera_frame` 失败时连 depth 一起不发布，保证 RGB/depth 同帧同姿态。

**预览延迟**：`refresh_previews()` 每个 pump tick 只 `pop(0)` 一个窗口，四窗需四 tick，且每次重算 `_preview_context()` —— 两眼显示不同时刻的位姿。现在 Tracker 左右眼在同一 tick、共用一份姿态快照成对刷新，其余两窗下一 tick；失败预览按名字有界重排（最多 2 次），成功清零。

**Tracker "顺拐"**：旧基线沿 X（镜头 x=1080/720），而光轴 look-at 球笼，导致光轴与横杆仅差 26.6°/39.0°，两个镜筒一个朝杆内、一个朝杆外。基线改为沿 **Y**（`(900,±180,1000)`），光轴与横杆点积 < 0.5、两光轴夹角 > 0.8；28/28 可见、0 拒绝、覆盖 8/9 不变。新增 `tests/test_tracker_preview_convention.py` 锁定横杆几何契约。

**关节限位贯通**：`robot.json::simulation_assumptions.joint_limits_rad`（J2/J3 ±2.5、J5 ±2.0）此前只约束 planner 候选，`StudioState` 用默认 ±π、滑块硬编码 ±180°，URDF 导入又把 ±π 写回 —— 用户能拖进规划永不采用的折叠自碰撞姿态。现在 CLI 两处 payload 发布 `joint_limits`，`StudioState` 构造接收，滑块 min/max 由 state 派生并在 `_sync_kinematics()` 用 `configure_item` 跟进；URDF 导入与已有限位**取交集而非放宽**；`teach_recall` 与 `INSPECT_STUDIO_Q` 改走 clamp；演示/随机姿态在有效限位内生成。`configs/demo_arm.urdf` 与 `sim/urdf_visual.py::demo_urdf_text()` 同步为同一组限位（T07 文本稳定性测试钉住二者一致）。

**UI 精细化**：`_bind_theme()` 补 Window/Child/Border/Text/Tab/Scrollbar 颜色与圆角（枚举缺失时逐项跳过，不整块失效）；`studio_layout.py` 的 pad/gap 10/8→12/10、树/面板宽度上限收紧、预览最小宽度 150→170；关节按钮宽度统一 120、转台 110、示教 combo 200+80+80；关节滑杆宽度随面板放大。DPG `add_text` 不接受 `width`，已改为不传该参数（真实 DPG 构造测试钉住）。

**验收**：全量 **1312 passed / 7 skipped**（基线 1303，新增 9 条回归）。`results/verify_five_issues.png` 确认 Tracker 横杆姿态自然、机械臂无穿插；`results/view_snapshots2/` 左右目无局部黑块与撕裂。Scanner 在默认位姿仍无表面（`NO SURFACE IN FOV`），属真实物理状态；条纹羽化由 T25 撕裂帧守卫测试与代码契约锁定，现场条纹画面的逐帧复现受内核/GUI 双运动学约定差异限制，未做成自动用例。
