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

### 2026-12-03 早：标志点排布按 SCANTECH 专利/参考图复刻

用户指出上一版 6×6 球面簇点仍不像实物。查到 SCANTECH 的美国申请 US2025/0315960（同族 US12518402B2）明确：marker modules 沿框架外周**均匀分布**（icosahedron / dodecahedron pattern），每个模块含多个高反光标志球，以保证任意视角可见数稳定。结合用户参考图（竖直碳纤维大圆环 + 横臂，环上四簇、横臂两簇），对视觉代理做结构性重做：

- `sim/scene_props.py` 新增 `_ring_marker_modules()` / `_ring_cage()` / `_ring_support()` / `_projector_dots()`。球笼由 60 节点截角二十面体球壳改为**平环（XY 面，法向 +Z）+ 横臂 + 四个环上标志pod + 两个横臂标志pod**；环上每簇 4 球、横臂每簇 3 球，共 **22** 颗，右端为带小发光孔的投射器端盖而非标志球。默认环半径 95→125 mm、标志球 7→8 mm，使主视图比例更接近参考图。
- `cluster_marker_nodes()` 改为输出上述环/横臂座位；`cage_marker_world_positions()` 与 `build_scanner_prop()` 共用同一座位集，Tracker 预览与 3D 场景不再有第二份漂移副本。
- `ball_cage_lattice()` 保留为兼容导出，但已不再参与当前扫描器几何；T15 的“截角二十面体拓扑”断言改为“四环簇 + 两横臂簇”布局契约。
- 更新 T15/T22 的旧等半径断言（新座位不再全部落在半径 R 上）与 bbox 中心断言（横臂端盖/支脚使包围盒中心略微偏心）；全量 **1312 passed / 7 skipped**（数量不变，契约更新）。
- 验收：`results/verify_ring_scanner2.png` 与 `results/ring_views2/view_tracker_left.png` 显示环上四簇、横臂簇清晰可见，Tracker 小窗无黑块/撕裂。仍未提交。

### 2026-12-03 晚：球笼六模块拓扑重建（参考图二次比对）

用户再次指出上一版“平环 + 横臂”与实物的标志点排布仍有明显差异。重新观察参考图后确认：实物是围绕中心扫描头的**六组独立标志模块**（10/2 点、9/3 点、7/5 点），每组有 2×2 白色/浅绿反光靶标加中心孔，中央为带环形发光孔的圆头，而不是横臂端盖。

- `sim/scene_props.py::_ring_marker_modules()` 改为六 pod × 5 靶标（共 30），pod 方位 `(30,150,180,0,210,330)°`，上/中/下三层轴向错位；靶标四角在 XY 环平面内分布，正面投影为 2×2 加中心，不再因轴向重叠退化成竖条。
- `_ring_cage()` 改为双层环 + 六片朝向 +Z 的梯形 pod 壳 + 中央圆形扫描头；`_ring_support()` 改为六根辐条与三只支脚；`_projector_dots()` 生成中央发光孔阵列。`scanner_body` 缩为同轴圆柱，避免旧方盒遮挡中央圆头。
- `cluster_marker_nodes()` / `cage_marker_world_positions()` 仍共用同一座位集，3D 可见标志点与 Tracker 预览检测点不会漂移。
- T15 契约由“四环簇 + 两横臂簇、22 点”改为“六模块、每模块 5 点、30 点、轴向三层、每模块正面投影点间距 > 2 倍标志球半径”，并更新 bbox 比例断言。
- 验收：全量 **1312 passed / 7 skipped**；`results/verify_cage_front_final.png` 与 `results/verify_cage_3q_final.png` 确认六组靶标与中央圆头结构。仍未提交。

### 2026-12-03 深夜：按 360° 靶球设计重建立体球笼

用户指出上一版仍是“类平面”靶标板。重新检索：中观 HyperScan 官方页明确写「新型碳纤维一体化球笼」「优化靶球设计，使标志点 360° 全方位更易识别」；SCANTECH 同族专利 US20250315960A1 / US12518402B2 说明 marker module 本体表面有多个高反光 markers，模块布置在外周且按 icosahedron / dodecahedron 分布，使不同视角可见数稳定，另有 projection module 与相机模块。参考图放大后可见六组 pod 各有正面大靶球、外侧斜面上的小靶球和隐藏背面靶球。

- `_ring_marker_modules()` 改为每 pod **6 颗**靶球：3 颗在朝 Tracker 的正面（三角排布）、2 颗在外向斜面、1 颗在背面；六个 pod 分处四个轴向深度层。总计 **36** 颗，且每个 pod 的座位在三维空间满秩，不再落在同一平面。
- `_ring_cage()` 重建为双层碳环 + 横向支臂 + 六组三面楔形 pod + 中央圆头 + 右端八面投射头；pod 通过真实空间支杆连回环面，斜视时能看到前后深度。`_projector_dots()` 同时生成中央与右端投射面的孔阵列。
- `cluster_marker_nodes()` / `cage_marker_world_positions()` / `build_scanner_prop()` 继续共用座位集，Tracker 预览与可见靶球保持同源。
- T15 契约改为「6 pod × 6 靶球、三面分布、四层轴向深度、三维满秩、面部球间距 > 2r」，bbox 断言同步为环+横臂+投射头的真实比例。
- 验收：全量 **1312 passed / 7 skipped**；`results/verify_cage_3d_front.png`、`results/verify_cage_3d_3q.png`、`results/verify_cage_3d_side.png` 显示正面与斜视/侧视均可见多面靶球和真实厚度。仍未提交。

### 2026-12-03 夜：靶球实体化与结构再加厚

用户补充三张产品参考图后指出：上一版标志点仍像平面白圆片，而不是有体积的靶球；球笼整体也要更立体。对照新图确认：真实 pod 是六边形/多面体壳体，靶球嵌在绿色凹座里，球面有高光和背光半影；碳环截面明显更厚，中心有竖向支柱，横臂和投射头均为实体。

- `build_scanner_prop()` 的靶球由 `defaultUnlit` 改为 `defaultLit`，球体分辨率 12→20；新增合并网格 `scanner_cage_marker_sockets`，为每颗靶球生成按 pod 面法向对齐的绿色凹座。球体高光/暗面 + 凹座共同消除“平面白圆”观感。
- `_ring_cage()` 把 pod 从矩形板改为六棱柱实体帽（正面/外向斜面/背面各一），环管半径 0.052R→0.075R，横臂加厚，并在环内增加竖向支柱；pod 仍由空间支杆连回环面。
- 新增 `_rotation_z_to()` / `_marker_face_normals()` / `_marker_sockets()`，凹座法向与靶球所在 pod 面一致，且只覆盖实际显示的靶球（尊重 `marker_count` 覆盖）。
- T15 契约同步：靶球材质改为 `defaultLit`，并锁定凹座网格存在、三角形数量和绿色材质。
- 验收：全量 **1312 passed / 7 skipped**；`results/verify_cage_balls_front.png`、`results/verify_cage_balls_3q.png`、`results/verify_cage_balls_side.png` 显示球面明暗、绿色球座与实体厚度。仍未提交。

### 2026-12-03 夜（续）：放弃「平面靶球」，按实物改成开口轮式球笼

用户给了三张 SCANTECH 实物图并两次指出「标志点是平面圆不是靶球」「球笼整体几何结构还是不对」。这次不看旧实现，直接按图重读结构，结论是**之前把中心做成了实心盘**——实物是**轮**：外圈碳环 + 内凹碳纤维托盘 + 中间完全通透的开口，中央只是仪器本体，横臂横跨在开口前。

- 结构重建（`sim/scene_props.py`）：外圈 `_annulus(0.940R→1.000R, 0.190R)` 作为 tread，前后各一圈 `0.860R→0.952R` 法兰，外缘加 `torus(0.985R)` 圆角；内层 `0.795R→0.872R` 台阶环 + `0.600R→0.800R` 托盘 + 12 条辐射筋 + 8 颗螺栓；`0.600R` 以内为**真开口**（可见机身与背景），不再有锥形后罩。
- 删除 `_cone_shell()`（上一版用它把环腔封死，是"看起来像实心圆盘"的根因）。
- 新增道具 `scanner_cage_tray`（`COLOR_CAGE_TRAY = (0.058,0.061,0.066)`，哑光）：参考图里托盘是**更亮的编织碳**，与高光黑环分色；合成一个网格时两者同色，整只环读成一块平板。
- 标志头改为**堆叠六棱板**：底座 0.300R、机身 0.262R、面板 0.225R + 唇环(0.206R) + 外侧斜凸台，**跨骑在环平面两侧**（-0.165R…+0.110R），不再悬在环前面。每个头 6 片平面圆：正面 2×2 四片 + 外侧斜面 1 片 + 背面 1 片。环上 4 头方位 43/137/223/317°，横臂两端各 1 头（±1.055R），共 **40 片**。
- 倾角 `0.55·radial + 0.84·z`（约 33°），与实物一致：正面能看清四片圆，斜视时又能看到 pod 的厚度。正面 2×2 间距 ±0.100R/±0.085R，圆盘半径默认 9.0→**8.5 mm**（≈0.068R），四片之间仍留暗缝。
- 横臂改为双层碳带（2.06R×0.235R×0.062R + 1.94R×0.190R×0.058R），加限位块、名牌板、六棱 hub 盘；hub 上 4 片标志圆 + **16 点编码环**（新道具 `scanner_cage_coded`，纯视觉，不进 `_marker_layout`，不影响位姿解算）。
- 机身：`_BODY_RADIUS_RATIO=0.245`、`_BODY_CENTRE_LOCAL = 100 - 0.355R`、长 0.780R，直径比上一版细 18%，开口因此更通透；前端贴到环平面前 4 mm，后端到法兰；加 4 道波纹环。法兰颈缩为 0.185R×0.075R 的短套环。两个孔径上移到 (±0.108R, +0.160R)、半径 0.050R，避开 hub 与横臂，颜色改为深宝石红/深蓝玻璃（原亮橙像发光灯）。
- 支架由「十字竖撑」改为两根沿 43°/223° 的辐射撑 + 抱箍环（`torus(0.304R)`），既把环真正拴在机身上，又不在开口里画出一条竖杠。
- `marker_radius_for(radius)`：默认标志盘半径随球笼半径等比缩放（datasets 显式给 `marker_diameter_mm` 时仍按实测尺寸），否则 45 mm 的球笼配 7.5 mm 圆片会互相重叠。
- GUI：`_add_material()` 的选中高亮自发光对 `satin` 家族衰减到 0.25（0.34 的恒定自发光会把 0.03 的碳件刷成白板）；`_populate_scene()` 跳过 URDF **末端 link 的占位夹爪**——演示臂 `tool0` 带两条 95 mm 夹指，会直接穿过开口球笼，而这一格里装在法兰上的道具才是工具。
- 测试：T15 契约改为「4 头 0.930R/2 头 ±1.055R、面序 front×4 + bevel + rear、2×2 间距 > 2r、包络 2.76R/2.00R/0.40–0.65R」；锚定 T15 的"与机身相连"改为用 `_BODY_RADIUS_RATIO`/`_BODY_LENGTH_RATIO` 判定抱箍穿透机身。全量 **1312 passed / 7 skipped**。
- 验收图：`results/cageK_front.png` / `results/cageK_3q.png`（正视与斜视）、`results/cage_compare2.png`（与实物并排）、`results/cage_new4.png`（Studio 场景，白色夹爪已消失）。仍未提交。

### 2026-12-03 深夜：球笼改为 HyperScan 式「封闭多面体」——不再是轮，也不是线框球

用户给了 HyperScan（海克斯康/中观 HyperScan）的产品说明截图，要求照此改造。此前两版（扁平碳环 / 开口轮式）都不对：说明书写得很清楚——**一体化碳纤维球笼，由多边形面片拼成类球状多面体，扫描仪完全内置在几何中心，镜头从前方大型开口伸出，靶标贴在各个面片外侧、朝向各不相同**。这一版是结构层面的重写，不是调参。

- **拓扑**：`_cage_shell(radius)` 从正二十面体按棱 1/3、2/3 截角，得到 60 节点 / 32 面（12 五边形 + 20 六边形）/ 90 棱。整球再旋转到「一个五边形正对工具 +Z」，并绕 Z 转到锚点落在 +X —— 否则开口会在两次构建之间漂移，截图 diff 全是噪声。`cage_faces()` 输出每面的有序角点、中心、外法向、面内 u/v 基。
- **面片**：`_cage_panels()` 每面做成「凸起唇框 + 内凹窗」两块网格（分两个道具、两档颜色，合成一块时凹陷在渲染里完全消失）。唇框 `outer=0.905 / field=0.630`，窗板 `0.24–0.44 × 厚度`，窗板放大 1.03 倍把侧壁藏进唇框，消除 coplanar z-fighting（上一版正是那些"白色短线"的来源）。
- **骨架**：`_cage_frame()` 沿 90 条棱铺 `_rib`（宽 0.052R、厚 0.040R），整体沿半径外抬 2.2%，所以筋条在面片之上成为受力路径；60 个节点各一个六棱 `_oriented_tube` 连接件（0.047R × 0.052R）。开口那个五边形加一圈凸起唇环（0.960→0.760，+0.02R…-0.07R），念作机加工开口而不是"漏装一块面片"。
- **靶标**：`_face_marker_seats()` 每面 3 片平面圆（120° 一组，符合说明书「V 形或三角形，避免排成直线」），相位按面序号 `(i*47)%120°` 逐面错开——这是实现「非对称与唯一性」的关键，正二十面体本身对称性太强，规整布点会让 PnP 出现镜像解。31 个面 ×3 = **93 片**，开口面不放（否则会透过镜头）。圆片贴在窗底上 2 mm，绿色细环（`COLOR_CAGE_MARKER_SOCKET`）做底衬。
- **仪器内置**：机身 0.260R×0.740R 全在球内；法兰颈从 z=0 拉到球心前 0.30R；前端一块 0.255R 的镜头盘把开口封住（不做这块会透过开口看到对面面片的背面，像模型破洞）；盘上一只**大物镜**（0.135R 镜筒 + 0.112R 宝石红镜片 + 0.150R 卡环）+ 上方一条**投影窗**（0.150R×0.062R）。先做成两只等大镜筒，渲染出来是"一双眼睛"，工业扫描头不是这个长相，改单主镜。
- **支脚**：`_cage_feet()` 三个可调支脚（-50° 仰角、方位 90/210/330°）：斜撑 → 球铰 → 短节 → 橡胶垫，对应说明书「底部三个支撑脚，带有可调节的关节」。
- **指示灯**：`_cage_glow()` 从"两只镜筒各套一圈绿环"（同样像眼睛）改成镜头盘上三颗绿色 LED 点，`COLOR_CAGE_GLOW` 降到 (0.10,0.42,0.26)，不再抢视觉。
- **合批**：93 片圆片、93 个绿环各合成**一张**网格（`scanner_cage_markers` / `..._sockets`），道具总数 17 个；上一版是 40 片各自一个道具。`_Soup` 专为面片手写三角汤，角点逐面复制以保住机加工棱边。
- **尺寸**：`DEFAULT_CAGE_RADIUS_MM = 125`（球半径，直径 250 mm；说明书的 400–500 mm 是实物，仿真里按演示臂比例取一半）。包络 2.12R（X/Y）、2.04R（Z）。球心仍在 `100 + 0.26R`，后极点离法兰 7 mm，不会把腕部包进去。
- **测试**：T15 整篇重写为封闭壳契约（32 面/12 五边形/60 节点在球面上/唯一开口正对 +Z；每面 3 片、法向覆盖全球、同面三点不共线、间距 > 2r；圆片沿法向厚度 = 1.8 mm；机身/镜头盘在球内、镜筒穿过开口但不超过 1.06R；三个支脚低于 -0.9R；帧变换与旋转；`marker_count=500` 被座位表截断）。T10 的镜头道具名 `scanner_lens_proj` → `scanner_lens_main`。全量 **1316 passed / 7 skipped**。
- 验收图：`results/hyperH_front.png`（正视）、`results/hyperH_hero.png`（斜视）、`results/hyperG_crop.png`（开口特写）、`results/hyper_scene2.png`（Studio 场景）。

### 2026-12-03 深夜（二）：球笼改为镂空框架 + 顶点凸包；Tracker 编号开关；UI 审查

用户指出封闭壳仍不对，给出关键结构描述：「球笼是框架结构中间镂空的，标志点是每个正多面体的顶点处再鼓起一个多面体的凸包，多面体凸包的每个面上有个圆形标志点」。

**球笼（第三版，`sim/scene_props.py`）**
- 删除封闭壳的一切：`_cage_panels/_poly_band/_poly_prism/_cage_frame/cage_faces/_opening_index/_panel_depth/_polygon_inradius/_face_marker_seats` 全部移除，不再有任何面片。
- `_shell_frame(radius)`：60 节点 + 90 棱 + 每节点 3 根单位辐条向量。
- `_vertex_pods(radius)`：60 个凸包 = 三棱台（基座三角在三条棱轴上距节点 0.150R，沿径向挤出 0.115R）。基座环序按绕径向极角排序后**用叉积校验并强制外向**（否则每隔一个凸包法向朝内，圆片被"焊进"实体——渲染看不出来但 PnP 法向全错，测试用 ConvexHull 逐个抓出）。
- `_cage_tubes`：90 根圆管（半径 0.026R），每根只跨两凸包之间的空隙，与凸包连成连续受力件；**0.600R 内外全部通透**。镂空量化验证：包围盒内背景像素占比 15%（封闭壳 0.5%）。
- `_pod_marker_seats`：每凸包 4 片圆（顶盖 1 + 侧面 3），侧面法向 = cross(rise·d, edge)（与 mesh 绕向同序）再对棱台质心校验外向。全 240 片法向两两不同、覆盖 ±z。座间距最小 12.63mm > 2×6.0mm。
- `DEFAULT_CAGE_MARKER_COUNT = 240`，`DEFAULT_CAGE_MARKER_RADIUS_MM = 6.0`（凸包侧面放得下）。
- 帧图/旋转锚定不变（五边形正对 +Z，物镜从五边形孔隙伸出，凸包在顶点、距孔隙中心 43mm 无碰撞）。

**Tracker 编号开关（camera_sim / studio_state / studio_gui）**
- `overlay_detections(..., show_ids=True)`：False 时只隐藏编号文本（圆环、十字标、HUD、匹配清单保留）。
- `StudioState.show_marker_ids`（默认 True）+ 状态机 `marker_ids` 分支 + `to_dict`。
- 视图页「Tracker 叠加」小节加「标志点编号标签」checkbox；`_apply` 分支重绘左右目 + 状态提示；帮助窗口补说明。像素级验证：有编号 134 亮像素 / 无编号 71。

**UI/UX 审查（代码走查 + 快照分析）**
- 视图页：12 个图层 checkbox 与叠加开关之间加小节标题「Tracker 叠加」「传感器预览窗口」，长列表不再一坨。
- 帮助窗口新增「Tracker 标志点叠加」段落（两个开关的语义 + 240 片新球笼说明）。
- 其余（表单行对齐、行宽自适应、禁用主题、A-13 空站点破折号等）已有机制，未发现回归。
- 全量 **1315 passed / 7 skipped**。验收图 `results/pod_final_front.png`、`pod_final_hero.png`、`pod_final_scene.png`。

### 2026-12-04 早：Tracker 视野框 / 编号开关位置 / gizmo 拖动卡顿

用户反馈三点：①Tracker 双目预览里不该出现相机视野范围框；②标志点编号开关要放到预览条工具栏（截图红箭头处）；③拖动工具坐标系顿挫且卡顿时 gizmo 消失。

**① Tracker 视野框**
- `_render_camera_frame()` 在 `hide_prefix == "tracker_"` 时，除了移除 `tracker_*` 道具，还额外移除 `scanner_fov`（Scanner 测量体黄色线框）。它是 3D 画布上的规划辅助，真实 Tracker 相机看不到。
- 复用 `_hide_props` 返回的 removed 列表交给 `_restore_props`，渲染结束原样放回，共享 renderer 不重建。
- 保持 `_hide_props(prefix)` 单参数签名不变：T25 用单参数 lambda 打桩，改签名会让测试崩；精确道具名在调用处内联处理。

**② 编号开关位置**
- 「标志点编号」checkbox 从「视图」选项卡移到主画布下方预览工具栏（等轴视角/顶视/正视/导入零件…那一排），tag `chk_marker_ids_toolbar`。
- 视图页留一行指引「编号标签开关：主画布下方预览工具栏」，帮助窗口同步改文案。
- `_refresh_labels()` 同步该 checkbox，热键/快照恢复改状态时控件不会失配。
- 状态机 `marker_ids` 分支与 `show_marker_ids` 字段不变，链路复用。

**③ gizmo 拖动**
- 消失根因：`_safe_render()` 约 70% 读回损坏 → `_frame_current=False` → `render_scene()` 整个跳过 gizmo 合成。改为缓存「最后一张完整帧」对应的 `frame/camera`（`_gizmo_last_frame` / `_gizmo_last_camera`），损坏帧复用该缓存绘制；可见性仍由当前 `_gizmo_frame()` 判定，隐藏 scanner 图层时缓存 gizmo 也不显示。`_compose_gizmo(rgb, frame=, camera=)` 支持显式传入，handles 用同一 frame 构建，避免与缓存姿态不一致。
- 卡顿根因：每次 gizmo drag step 经 `joint_vector` → `_queue_previews()` 排 4 路 640×400 相机渲染，与 IK + 1440×900 画布重绘抢同一 tick。改为：拖动中只排 Tracker 双目（Scanner 两路释放后补）；pump 中拖动时预览隔 tick 渲染一次，两眼仍同帧同快照。
- 新增 T29（8 例）：FOV 隐藏/Scanner 不受影响、开关位置源码契约、状态往返、损坏帧 gizmo 常显、完整帧刷新缓存、拖动只排双目。

全量 **1323 passed / 7 skipped**；Tracker 预览导出图 `results/verification/view_snaps/view_tracker_left.png`（原 `E:/tmp/view_snaps`，2026-12-17 迁回）已确认黄色线框消失。

### 2026-12-04 早（二）：Tracker / 工件位姿 Gizmo、右键菜单、W 坐标系切换

用户反馈：Tracker 也要能移动 / 调姿且旋转轴必须落在三脚架云台关节；被测物也要能移动 / 调姿；预览窗口已选中物体要能右键切换平移 / 旋转 / 隐藏 Gizmo；Gizmo 显示时按 W 切换世界 / 局部坐标系，渲染与交互同步变化。

**状态与语义（sim/studio_state.py）**
- 新增 `gizmo_target`（scanner / tracker / workpiece）、`gizmo_frame`（local / world）、`tracker_pose` / `workpiece_pose`（`position_mm` + `rpy_deg` 刚性增量，均为 GUI 侧夹具姿态，与转台同性质，不回写规划）。
- 新增 action：`gizmo_target`、`gizmo_frame`（省略 value 即翻转）、`object_pose`（允许只写一维，非法向量整体拒绝）、`object_pose_reset`；全部进入 `to_dict()`。
- `tool_gizmo.py` 增补纯数学层：`object_pose_matrix`（绕枢轴 `T(t)·Pivot(R)·T(-p)`）、`object_gizmo_frame`、`pose_from_gizmo_delta`。旋转矩阵/RPY 转换复用 `robot_kinematics.rotation_from_rpy` / `rpy_from_rotation`，杜绝第二套 ZYX 约定。

**枢轴与场景（sim/scene_props.py / studio_gui.py）**
- `tracker_pivot()` 取横臂中点下方 66 mm 的卡箍中心（即云台关节），`tracker_base_frame()` 给未调整机体帧；`build_tracker_props` 改用同一 helper，道具与旋转手柄不可能选到不同枢轴。
- 工件枢轴取自原始包围盒中心，turntable 旋转不改变它；`_workpiece_transform = object_pose @ turntable`，预览 CPU 光栅、覆盖率探针、3D 画布共用同一变换。
- 夹具通过 `set_geometry_transform` 改姿态（`_tracker_prop_names` / `_workpiece_prop_names`），拖拽只上传矩阵不重细分。覆盖率网格按新顶点就地更新，避免彩色面留在旧位置。
- Tracker 预览相机随之刚体移动：同时更新内核帧与 preview 帧的四元数（保留 `preview_quaternion_wxyz` 的 −Z 约定），两类预览与检测叠加看到同一个位姿。

**交互（sim/studio_gui.py）**
- `GIZMO_TARGET` / `GIZMO_FRAME` 下拉进运动学页；右键菜单在 viewport 作用域创建（必须位于 handler_registry 块之外），DPG 回调只置 `_context_menu_request`，`pump()` 做指针命中与 popup 打开；菜单项只入队命令。
- W 通过 `add_key_press_handler(mvKey_W)` 入队 `gizmo_frame_toggle`，仅在手柄显示时生效；切换时清掉 gizmo 缓存帧，损坏读回不会画出旧目标 / 旧轴向的手柄。
- Scanner 的世界坐标拖拽把 `drag_transform` 的世界轴增量重新复合到真实传感器帧再交给 IK；局部模式保持原路径。Tracker / 工件的拖拽直接写 `object_pose`（绝对起点，不累积漂移）。

**验证与边界**
- 新增 T30（13 例）：状态往返、绕枢轴旋转、世界/局部帧、拖拽写夹具姿态、Scanner 世界拖拽的 IK 目标、道具矩阵通道、预览相机刚体跟随、右键菜单（含无树选择时按预览推断目标）与 W 切换。
- 全量 **1336 passed / 7 skipped**。
- 本机 GUI 离屏快照仍复现 HEAD 已有的 Filament `AABB can't be empty` 启动错误（基线 worktree 同错，已在 `f7af47d` 验证），因此本轮交互以纯状态 / 数学 / 假 DPG 测试验收，不把该环境错误算作本次回归。

### 2026-12-06：全项目审计整改（P0 + P1 交互增强）

用户确认范围：**P0 全部 + P1 交互增强**（不含 P2 的设计系统/类拆分），窄屏（<1100 px）侧栏收纳采用**顶部按钮切换**。审计输入见 `.agents/tasks/full-project-audit-2026-12-06.md`。

**P0-1 布局硬上限（`sim/studio_layout.py`）**
- 新增 `COMPACT_MIN_W` / `NARROW_MIN_W` / `MIN_SIDE_W = 260` 与 `layout_mode_for()`；`compute_geometry()` 把客户区当**硬上限**，不再 `max(MIN_WINDOW_W, …)` 把窗口顶出屏幕；取消 `max(240/160)` 的图像下限（那是窄屏下 3D 画布被挤成 1 px 的直接原因）。
- `StudioGeometry` 增 `layout_mode` / `tree_visible` / `panel_visible`；`plan_viewport()` 的 `min_width` 降级为**期望值**。
- 窄屏互斥：`wide` 双列；`compact` 画布+控制栏（tree 通过按钮临时切换）；`narrow` 只留画布，侧栏按 `_side_pref` 单列展开。`_apply_geometry()` 对折叠列 **`show=False`**，零宽 child_window 仍会画边框、偷一行像素。
- `_arrange_previews()` 先给画布预留 `_MIN_SCENE_BODY_H=240` 再给停靠条；停靠条 <120 px 直接隐藏。实测 1024×576：`app=1002x486 scene=568 panel=400 body=350 image=548x198 dock=0`（此前 `image=548x1`）。

**P0-2 状态横幅与证据（`studio_view_model.py` / `studio_view.py` / `cli.py`）**
- `_build_studio_payload()` 输出 `readiness`：`simulation_only / proof_status / strict_ccd / calibration_status / unresolved_field_count(+前 32 项) / collision_mode / fidelity_level`。
- ViewModel `install_readiness()` + `_evidence()`，`banner()` 增 `next_action` / `evidence`，`to_dict()`/`hud()` 带 readiness。
- 横幅四区：图标（✔/…/▲/✖ 不靠颜色）+ 标题 + 主行动按钮 + 证据行；「仿真可行」与「生产可交付」是两个状态，导出被阻断时按钮灰显且给出原因。

**P0-3 pytest 插件隔离（`pyproject.toml` / `scripts/run_tests.py`）**
- `addopts = -p no:launch_pytest -p no:launch_testing -p no:launch_ros`；`scripts/run_tests.py` 额外设 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 并把 `<repo>/python` 前置到 PYTHONPATH。外部 ROS/launch 插件曾让收集阶段直接崩。

**P1-4 3D 点选与选择模型（UI-004，T32）**
- 渲染期记录每个道具的 AABB（`_prop_boxes`），点击做**屏幕空间盒投影**最近命中，不读 GPU ID buffer（≈70% 读回损坏率下不可靠）。
- 6 px `_CLICK_SLOP_PX` 区分点击/轨道拖拽；双击按命中对象 `_focus_at()` 取景；树选择、画布选择、Gizmo 目标、inspector 共用一个 selection model；`_LAYER_NODE` 把图层映射到树节点。

**P1-5 取图四步向导（UI-006，T33）**
- `capture_workflow` 新增 `SOURCE_FIELDS` / `CAPTURE_STEPS` / `visible_fields()` / `format_preview_evidence()` / `format_result_metadata()`。
- 面板改为 ①②③④ 四步：来源字段按来源 **隐藏**（不再灰显占位）；第②步显示目标位姿 + 当前六轴角 + 「已定位 HH:MM:SS」；第③步证据行 = 站点/来源 · `marker 可见/总数` · 工作距 · 有效点（缺失显示「—」「待捕获实测」，绝不编数字，且按 `(pose_key, view, mode, 关节角, id(payload))` 记忆化，避免每帧遍历工件顶点）。
- 第④步结果卡片（时间/来源/相机/模式/分辨率/证据状态，导出按钮只在卡片内→无结果即不可见）与失败卡片（原因/建议/编号/推荐动作 + 重试·重选来源·打开日志）互斥。

**P1-6 结构化错误与恢复动作（UI-008，T33/T34）**
- 新模块 `sim/studio_errors.py`（纯逻辑，无 DPG/numpy）：`UiError{code,title,detail,recovery,action,context,trace_id,expected}`、`classify_exception()`、`error_from_exception()`、`error_from_reason()`、`ACTION_LABELS`（retsy/reselect_source/reselect_file/rollback/diagnostics/open_log/export_report）。
- 预期失败（文件不存在/无权限/磁盘满/输入越界/载荷缺字段）标 `expected=True` → WARN + ▲，不占 trace id；其余 → ERROR + ✖ + 8 位 `trace_id`（同一失败在同构建下稳定），traceback 以 `traceback[<id>]` 写进 Console。
- 首屏持久错误 chip（保留错误码，只截断标题）→ 点击打开错误抽屉（最近 20 条：原因/建议/时间/「恢复：动作」按钮）；抽屉按钮只入队 `error_action:<i>`，由 pump 分发（重试调用记录下来的可重试闭包）。附「导出错误报告」JSON（含 traceback）到 `results/`。
- 已接入流程：取图（取图/定位/导出/无帧）、零件导入、URDF 解析、重规划被拒。状态栏仍保留**失败原因原文 + 错误码**（不让 chip 顶掉原因）。

**P1-7 预览聚焦与默认分组（UI-005，T35）**
- `_DEFAULT_PREVIEW_GROUP = (tracker_left, tracker_right)`：`--views` 未指定时默认打开 Tracker 双目（此前是「什么都不开，却仍占一条四路宽度空停靠条」）。
- 每张卡片加「聚焦」→ `focus_preview:<name>` 入队，由 pump 把该路帧缩放到画布尺寸冻结到主画布（`_canvas_freeze`），与其他预览同帧；`_complete_paint()` 优先返回冻结纹理（截图也一致）；「返回 3D 场景」统一解冻；捕获结果优先于聚焦（`_show_capture_result()` 清 freeze）。
- 视图页新增「Tracker 双目 / Scanner / 全部 / 收起全部」分组按钮；`_apply_preview_group()` 在 pump 内同步四个 checkbox + 窗口显隐 + `_layout_dirty`。
- 停靠条在**没有任何一路打开时高度归零**并隐藏（此前固定预留 4 路宽度 ~408 px，画布被压到 543 px）。
- HUD 改为任务相关：Tracker「同步帧/检测/匹配/可见 marker/站点 i/n」；Scanner 相机「工作距/覆盖率」；Scanner 点云「有效点/工作距」。

**验收**
- 全量 `PYTHONPATH= python -m pytest`：**1428 passed / 8 skipped**（P0 阶段 1358 → +T31 11 例、T32 15 例、T33 19 例、T34 21 例、T35 15 例）。
- 实跑 `INSPECT_STUDIO_CAPTURE=1` 深链取图成功，冻结帧落在主画布；`INSPECT_STUDIO_LAYOUT_TRACE=1` 在 1600×1000 与 1024×576 两种尺寸下 `scene/body/image` 均可用。
- 遗留（未在本轮做）：P2 design system/无障碍基线、`studio_gui.py` 拆 mixin；1024×576 下停靠条仍按「保留 ≥240 px 画布」策略隐藏（可用「聚焦」或视图页单独开一路）。


### 2026-12-06（补）：点选任意对象即 exit 2 —— 高亮材质字段与场景重建兜底

**现象**：点对象树里的工件（实测任意节点都一样）→ 程序立即以 **exit 2** 退出，只有 Filament 启动横幅，没有 Python traceback。

**定位**：`exit 2` 在本项目不是崩溃码，而是 `_command_run` 的 `return 0 if status != "degraded" else 2`。异常从 `pump()` → `run_studio` 的 `except Exception` 兜住 → 工作台报 `degraded` → 退出码 2。真实堆栈：

```
File "sim/studio_gui.py", line 5035, in _add_material
    material.base_emissive = [...]
AttributeError: 'open3d.pybind.visualization.rendering.MaterialRecord'
                object has no attribute 'base_emissive'
```

**根因**：`open3d.visualization.rendering.MaterialRecord` **没有** `base_emissive`（从未有过，T10 起就在这里，只是第一次点选才触发）。选中任意图层 → `_scene_signature()` 含 `selected` → 重建场景 → 高亮材质分支 → 抛错。

**字段事实（本机 open3d 0.20.0 / Filament / Vulkan 实测）**
- `base_emissive`：不存在，赋值即 `AttributeError`（pybind 类无 `__dict__`）。
- `emissive_color`：存在，需 **4 元素**（`ArrayLike float32 [4,1]`，3 元素会被拒）；但**对 `defaultLit` 渲染没有任何效果**——离屏逐像素对比 delta = 0.0。所以「加色高亮」在这条链路上不可用，不能靠它。
- `base_color`：生效，且是**乘性**（与顶点色相乘）。实测浅色机械臂 `(1.0, 0.55, 0.18)` 蓝通道 60.2→37.2、绿 58.9→50.2、红基本不变 = 暖色偏移且不过曝。
- 近黑碳壳（0.03）乘任何色仍是黑，故 `satin` 家族改为**提高光泽**：`base_metallic 0.85 / base_roughness 0.16`，镜面高光峰值 128→253，靠「亮斑」区分「选中」与「洞」。

**修复**
- `_add_material()` 高亮分支改为 `base_color` 暖色偏移 + `satin` 走光泽；全部字段在真实 `MaterialRecord` 上赋值（不再有猜的字段名）。
- 新增 `_render_scene_failed()` 兜底：`render_scene()` 的 `_populate_scene()` 抛异常时**不再让异常逃出 pump**——保留上一帧完整画面、`_frame_current=False`（不给旧画面叠新 Gizmo）、写一条 `SCENE-REBUILD-*` 结构化错误（同一失败只报一次，键为 `(类型, 消息)`，成功重建后清键）、无历史帧时给占位帧。
  理由：一个装饰性缺陷不该带走整个会话（含刚审过的规划）。

**验收**
- 新增 `tests/test_t36_selection_highlight.py`（17 例）：五种着色分支在真实 `MaterialRecord` 上带 `highlight=True` 均不抛；暖色通道顺序 `R>G>B` 且 R 不衰减；`satin` 走光泽；未选中保持中性；**遍历 `SCENE_TREE` 全部 20 个节点**点选 + 重建不抛；选中确实改材质且只染该图层；选中会改变场景签名；重建失败保留上一帧 + 只报一次 + 成功清键。
- 实跑 `cli.main(run --studio)`：逐一选中 20 个节点并重绘，`status=rendered`、`rc=0`；壳/臂/工件三种选中态截图确认暖色偏移与碳壳亮斑，均无过曝。
- 全量：**1445 passed / 8 skipped**。
- 教训（写入规则）：**UI 材质/渲染属性不得凭记忆写字段名**；离屏渲染验证在新 Open3D 版本上先做判别再下结论。

### 2026-12-06（补）：拖动视角卡顿 —— 每帧 63 ms 的三处浪费与交互档位

**现象**：「场景渲染特别卡，尤其是鼠标拖拽改视角时」。

**实测（本机 RTX 4070 Ti SUPER / Vulkan / 1440×900，全工作台场景）**

| 阶段 | 改前 | 改后 | 说明 |
|---|---|---|---|
| `render_to_image()` | 17.0 ms | 17.0 ms | Filament 同步回读，占空与管线延迟主导；降到 720×450 只省 4 ms（12.8 ms），所以「降渲染分辨率」本身不是杠杆 |
| 操纵器叠加（2 次 `draw_handles`） | 18.8 ms | 3.0–4.4 ms | 每次都在整幅 1440×900 上新建 RGBA 覆盖层 + `alpha_composite`，而手柄只占几百像素 |
| `_texture_data()` | 14.8 ms | 5.9 ms | 每帧分配 20 MB float32（`np.ones` + `astype` 临时量）；改为 u8 暂存 + 整块 `copyto` 转换 + 就地 `*= 1/255`，缓冲按尺寸复用 |
| DPG `set_value`（纹理上传） | 12.7 ms | 12.7 / 3.5 ms | DPG 2.3 的 `add_dynamic_texture` **只接受 `mvFormat_Float_rgba`**（`format=` 参数不存在；`add_raw_texture` 虽可建 `Float_rgb`，但 `set_value` 对它无效=空操作，实测 0.00 ms 不上传）。20.7 MB 每帧，恒定 ~1.6 GB/s |
| **合计** | **~63 ms（16 fps 上限）** | **39 ms 全质量 / 28 ms 交互档** | |

**决策：交互档位（不是全局降分辨率）**
- 离屏渲染器**始终** 1440×900（运行时销毁 `OffscreenRenderer` 会 abort Filament，`_SCENE_W/_SCENE_H` 不可变）。
- 另建一张 720×450 动态纹理 `studio_scene_tex_fast`；拖动/缩放期间把全质量帧**盒式滤波**到半尺寸上传，`scene_image` 用 `configure_item(texture_tag=...)` 在两张纹理间切换（图片控件把任一张拉伸到自己的矩形）。
- 关键性质：**像素坐标体系不变**。Gizmo 相机、拾取、`_canvas_pixel`、无头快照仍全部工作在 1440×900 全帧空间，降采样只发生在最后的显示上传之前，因此点击/拖拽命中不会因档位而偏移。
- 松手约 0.22 s 后强制补一张全质量帧（`_last_scene_paint=0` 立即执行），避免「一直是糊的」。按住按钮期间（`_drag_pos`/`_gizmo_drag` 非空）即使鼠标静止也算持续交互，否则慢速拖动会在两次事件之间反复过期 → 画面忽清忽糊。
- 取图结果与「聚焦预览」的冻结图**永远全质量**（`_show_capture_result` / `_focus_preview` 显式把档位复位）。
- 半尺寸用 PIL `Image.reduce(2)`（0.74 ms，真盒式），非整数倍才退回 `resize(BILINEAR)`（4–6 ms）。步进取样会让网格/轨迹细线断成虚线，读起来像渲染 bug，故不用。

**可观测性**
- 诊断页读回统计追加「每帧 X ms」（`_paint_ms`，指数平滑），超过 33 ms 就是操作手感变差的直接证据；快照 `render` 块追加 `paint_ms` / `canvas_scale` / `canvas_texture`。

**验收**
- 新增 `tests/test_t37_render_performance.py`（13 例）：`alpha_composite` 收到的覆盖层面积 < 15% 全帧、手柄外像素逐字节等于输入、帧原点在画外/相机后不退化；`_texture_data` 数值等于 `uint8/255` 且不同尺寸不共用缓冲；交互档写入半尺寸纹理并切换控件纹理标签、松手切回、构建不支持 `texture_tag` 时退回全质量且不丢帧；pump 档位状态机（进入 / 过期补帧一次 / 按住不放保持）。
- 全量：**1457 passed / 8 skipped**。
- 实跑：默认全质量快照与强制交互档快照逐字节一致（快照取自渲染帧，不取显示纹理），交互档运行探针确认 `canvas_scale=0.5 → texture=studio_scene_tex_fast`；独立视口验证纹理切换后同一矩形内红/绿占比不变（拉伸正确、无黑块）。

### 2026-12-07：界面整改（三栏 + 设计系统 + 信息降噪）

用户诉求：把「传统工控软件拼凑感」（空间利用率低、层级混乱、信息密度过高、控件样式老旧）改成专业工业软件，**不推翻底层逻辑**，通过布局重排、去边框、背景色分层、图标化与统一色彩实现。七个维度全部按建议落地。

**结构与设计令牌**
- 新增 `sim/studio_ui.py`（纯数据，无 DPG / Open3D 导入）：`PALETTE`（背景三层 + 文字三级 + 语义四色 + 画布网格色）、`FONT_TIERS`（display 1.15 / body 1.0 / caption 0.85 / mono 0.95，全部按 `INSPECT_STUDIO_FONT_SIZE / 26` 比例）、`STATUS_TONES`、`TOOL_RAIL`（10 个 `(id, glyph, tooltip, command)`）、`CUBE_*`、`region_of/clamp_region/cube_zones/cube_hit`、各类高度令牌。所有主题色与叠加层颜色改为读该模块，不再散落硬编码。
- 布局：左侧 48 px 固定工具轨（`TOOL_RAIL_W`），场景树下移到工具轨右侧，中央画布不再有黑色边框；右侧面板按 `① 场景对象 / ② 属性与参数 / ③ 路径规划` 三个 `collapsing_header` 分组，复选框换成 `● 开 / ○ 关` 开关，数值行带 `- / +` 步进，树状层级用 `tree_node` + 缩进 + 组内「整组可见」；「开始规划 F5」做成面板底部常驻的青色主按钮，上方带进度条。
- 底部多视图由「四张并排缩略图」改为**页签停靠**：`tabbed_dock_geometry()` 按 16:10 与可用高度算单画面尺寸，全部收起时 `dock_h=0` 把高度还给画布；每页签的工具条统一为 ↺ 重置 / ⊕ 聚焦 / × 收起三个图标（带 tooltip）。
- 状态行移到窗口最底部并固定：`status_bar` = 状态点 + 状态文本 + 错误 chip + 快捷键提示，单行不换行。
- 空状态：画布中央给「尚未导入工件」卡片（说明 + 选择文件主按钮），导入后自动消失。
- 顶部：图标工具栏（导入零件 / 规划 / 取图 / 等轴·顶视·正视 / 播放 / 标志点编号 / 日志 / 帮助，均带 tooltip）+ 四个下拉菜单；原「就绪 - F1 帮助 - F5…」那行不再占画布高度的按钮行。
- 画布视觉：背景深蓝灰（`scene_bg 16,18,25`）、网格线弱化为 `grid` 并做径向淡出、过原点两条轴线用 `grid_axis`；右上角导航立方体（5 格：顶 / 左 / 前 / 右 / 底，点击切视角）；选中对象画四角括号。
- 规划异步化：`ThreadPoolExecutor(max_workers=1)` + `_pump_replan()` 非阻塞收结果，未完成时进度条 0.3–0.8 正弦扫动（不谎报接近完成），完成后 1.6 s 自动收起；同步路径与异步路径共用 `_finish_replan`，指纹提交与 dirty 语义不变。

**本轮修复的 5 个真实缺陷（全部由整窗截图 + 运行时矩形探针发现）**
1. **底部状态栏完全不可见**。`STATUS_BAR_H=34` 装不下「26 px 文字 + 主题 WindowPadding 8×2」；且 `compute_geometry` 的垂直预算只有 `MENU_ALLOWANCE + TOP_CHROME_H + STATUS_BAR_H` 三项，漏掉了窗口内边距与条目间距，`TOP_CHROME_H=108` 又低于横幅实际占位（约 164）。差额全部由最后一行承担——DearPyGui 把状态栏裁成 0 高且不报错。
   修复：状态栏高 44；新增 `chrome_budget()` 与 `compute_geometry(chrome_h=...)`；工作台改为**测量** `body_row` 的真实 y 偏移（`_measure_top_chrome` / `_vertical_budget`）再算 body。教训写在注释里：**求和各行 rect 高度不等价于真实占位**（文字按行高排版，比 rect 高几个点），要测位置。
2. **状态提示被挤到第二行**。`studio_status` 带 wrap 时其宽度等于 wrap 值，无法与 hint 拼一行。
   修复：两段文本都不换行、改为**实测宽度** + `status_gap` 弹性 spacer 把 hint 顶到右缘；错误 chip 隐藏时用 `status_chip_gap` 占住它的槽位，hint 不会左右跳动。窄屏（<2200）自动切短版提示。
3. **空状态卡裁掉自己的按钮**。固定 `height=132` 小于「标题 + 两行说明 + 按钮」的实际内容，按钮被切一半；改 `height=0` 想自动撑高时发现 DPG 的 `0` 是**填充父容器**而不是自适应（卡片瞬间铺满半个视口）。
   修复：按子项 `get_item_rect_size` 实测内容高度（`_empty_card_height`），同一帧内用该高度居中，位置基准改为 `scene_image` 的真实 `get_item_pos`，不再用「标题 46 px」猜偏移。
4. **大量图标显示为「?」**。UI 字体 Microsoft YaHei 没有 Dingbats 区：`✔ ✓ ✖ ✗ ⚠ ▶ ◀ ⏸ ⇪ ↺ ✕` 全部缺字形，工具栏、播放、错误 chip、状态行、预览工具条都在默默显示问号。
   修复：全部换成字体确实覆盖的等价符号（√ × ▲ ▲ » « ‖ ↑ ←），并新增测试 `test_ui_font_can_draw_every_glyph_the_labels_use` 用 PIL 逐字形比对 `.notdef` 位图，把这类回归钉死。**规则：图标字形不得凭 Unicode 名称想当然，必须验证字体覆盖。**
5. **导航立方体只露出一格（“底”）**。画布是 cover-fit：`fit_uv` 只显示纹理的中间带（`v 0.11–0.89`），立方体却画在纹理 y=0 的右上角，整块落在被裁掉的上边缘里。
   修复：`cube_zones / cube_hit` 增 `top_edge` 参数，绘制与命中都按 `_visible_top()`（`uv[1] * _SCENE_H`）下移，两者仍共用同一张表。

**顺带修整**
- `action_bar` 由 child_window 改为 group：子窗口的 8 px 内边距让「进度条 + 主按钮 + 状态行」装不进 76 px，规划进行中状态行会被裁；面板底部预算改为`body_h - 2*WindowPadding - ItemSpacing - ACTION_BAR_H` 的精确算式（此前主按钮下方留 47 px 死区）。
- 次级读数（场景提示、证据行、状态提示、空状态说明）绑定 caption 字号，正文/辅助两级分明。

**未做 / 明示取舍**
- **规划时「轨迹动态生成动画」未实现**：规划器在 worker 线程里一次性返回整条轨迹，内核不产出中间几何。凭空画一条「逐渐长出来的轨迹」等于向操作者谎报进度——与项目「不编数字」的既定规则冲突。当前用不确定进度条（正弦扫动，不表示百分比）+ 规划完成后的整轨重绘表达进度；若将来内核能按站点流式回吐，再补动画。
- 停靠条内单画面在超宽客户区会靠左（DPG 无水平居中容器），因画面按高度定尺，宽度余量只能留白；未为此引入额外占位计算。
- 右侧七个页签在 450 px 面板里仍需横向滚动（`运动学` 被截断为 `运…`），未重命名以免破坏既有测试与用户肌肉记忆。

**验收**
- 新增 `tests/test_t38_ui_design_system.py`（25 例）：调色板/字号比例/语义色与字形一一对应、工具轨 id 与命令唯一、字形在真实字体中有覆盖、立方体十字与 `top_edge` 位移及命中、`chrome_budget` 算式与 `compute_geometry(chrome_h=)` 的差值守恒、状态栏最小高度、状态行 spacer 算式与 chip 占位、窄屏文本降级、空状态卡实测高度与居中、`_visible_top` 跟随 uv。
- 全量：**1484 passed / 8 skipped**。
- 实跑整窗截图（3587×1974）：工具栏 / 顶部横幅 / 工具轨 / 树 / 画布（含导航立方体与空状态卡）/ 右面板三组折叠 + 常驻主按钮 / 底部页签 / 状态栏全部就位；运行时矩形探针确认 `body_row y=172、body 1382、dock 320、status 1888..1932、client 1940`，垂直方向恰好填满且状态栏不再被裁。


### 2026-12-07（第二轮）：视觉降噪与细节打磨

用户诉求：从「好用」到「专业且精致」，在视觉降噪、组件规范、细节打磨上做深水区优化；**不改底层逻辑**。七个维度的要求逐条落地。

**收敛色彩（只保留一个强调色）**
- 折叠面板标题从实心青绿改成 `bg_panel_alt` 深灰 + 灰白文字（`studio_theme_section`）；青绿只留给「开始规划」主按钮、导航立方体当前面和选中态。
- 开关「● 开」从整块青绿改成中性底 + `ok` 绿字，`CheckMark` 改 `text_dim`；空状态卡按钮改 ghost 主题。
- 新增 `studio_theme_tree_selected`（蓝灰整行高亮）、`studio_theme_glass`（磨砂卡片）、`studio_theme_capsule`（胶囊播放条）、`studio_theme_status_dim`、`studio_theme_dock_tabs`（`TabSelectedOverline` 青绿高亮线）、`studio_theme_label`。
- 网格线从线性 30/255 降到 10/255 并加径向 fade。**关键修复**：Open3D `LineSet.colors` 是**逐线**颜色，此前按逐顶点给数组被静默丢弃，调暗调色板毫无效果；改为每条线一个平均采样后才真正生效。

**术语与字体**
- 全仓用户可见文本统一「工件」（原「导入零件 / 零件：未导入」等）；README 同步。
- 新增 `_resolve_mono_font()` + `_mono_font()`，三个数值控件绑定 Consolas；表单标签改为固定宽度 button（`studio_theme_label` + `ButtonTextAlign` 左对齐），实现严格 40/60 栅格 —— `add_text` 按字形宽度占位，做不到控件左边缘对齐。

**左侧**
- 工具轨从竖排汉字「选/移/转/…」改为纯符号 `◎ → ◌ ⊕ ◇ □ ◆ » ‹ ›`，完整名称进 tooltip；每个字形都用 PIL 比对 `.notdef` 位图验证字体覆盖。
- 场景树组头与子节点加线框徽标（`TREE_ICONS`），子节点前加 `│` 层级引导线；选中时整行蓝灰高亮，画布点选 → 树高亮 → 右侧检查器三者联动（`_sync_tree_selection`）。

**中央视口**
- 空状态卡改磨砂半透明圆角玻璃（可见背后网格与机械臂），标题/说明/按钮不重叠。
- ViewCube 从 118 px 五汉字缩到 84 px 纯几何面：顶/底菱形、左/右箭头、前青绿方块；命中表与绘制仍共用 `cube_zones`，加 `top_edge` 不受 cover-fit 裁剪影响。
- 播放条从散落在视口的文字按钮改成底部居中的半透明胶囊，按钮符号化，`btn_capture_back` 出现时胶囊自动加宽。

**右侧与底部**
- 同步状态从「√ 参数已同步」改成语义圆点 + 文字（未同步橙色），两处不同文案不再互相抢写；主按钮加 `[F5]` 键帽徽章。
- 无工件时「开始规划」与工具栏规划按钮**置灰不可点**（`_sync_primary_enabled`；`_set_plan_progress` 完成时也遵守同一条件）。
- 底部 Tabs 改深灰条 + 选中青绿高亮线；每路工具栏保持纯图标；未接入相机显示灰色相机线框 + 「等待接入」占位图，不再是纯黑。

**顶部 / 状态栏**
- 顶部黄色长横幅（headline + detail + evidence）整体移到底部状态栏最左侧：截断到 `BANNER_ECHO_MAX=30` 字，颜色随严重度变化；原控件保留在树里供视图模型与测试寻址，但 `show=False` 不占高度。**必须在 text 子项创建之后再隐藏**——先 configure 不存在的 tag 是静默 no-op。
- 状态栏其余文本绑定 caption 字号与 `text_dim`，快捷键提示更小更暗；顶部横坐标实际占位从 172 px 降到 51 px。

**验收与取舍**
- 新增 `tests/test_t39_ui_refinement.py`（16 例）：字形覆盖、术语统一、强调色收敛、40/60 栅格、等宽字段、防呆禁用、立方体无文字、玻璃/胶囊、横幅迁移、占位图、选中联动。
- 全量 **1500 passed / 8 skipped**；整窗截图 3587×1974 逐区确认。
- 未做项不变：规划轨迹动态生成动画（内核无中间几何，凭空画等于谎报进度）；超宽客户区下停靠条单画面靠左（DPG 无水平居中容器）；右侧七个页签在 450 px 面板仍需横向滚动。

### 2026-12-07（第三轮）：按《界面整改建议（第一至六节）》重构信息架构

审计输入：`界面整改建议_第一至六节.html`（操作层 / 状态层 / 诊断层三层分离 + 五步流程条 + 门禁 Checklist）。
本轮把「三栏平铺」改成「一屏只讲当前这一步」，并把审计里每一条可执行动作落成控件；四轮自查（源码 → 单元测试 → 实跑矩形探针 → 整窗截图）逐条回读。

**信息架构（§1）**
- 右侧改为：步骤条（① 导入 ② 校准 ③ 取图 ④ 规划 ⑤ 仿真导出）→ 任务卡滚动区 → 状态窄条 → 诊断抽屉 → **钉底主按钮**。六个平级页签全部撤销，"取图/规划"变流程步骤，"视图"并入工具栏视角组，"仿真"变 ⑤ 仿真导出。
- 诊断层（URDF/运动学/界面/帧统计）收进 `diagnostics_body`，默认折叠；**F10** 与「工具」菜单可开合，展开时 `control_scroll` 精确让出 280 px（探针实测 1187→907，`action_bar` 1398+83 < 面板 1503）。
- 新增 `STEPS / STEP_SHORT_LABELS / STATUS_STRIP / GATE_ITEMS / GATE_ACTIONS` 到 `sim/studio_ui.py`，数据驱动，builder 与测试共用一份。

**键盘契约（§1 / §4）**
- `F1` 帮助、`F2` Console、`F5` 规划、`F6` 取图、`F8` 复位、`F9` 播放、`F10` 诊断、`Ctrl+O` 导入（**F7 撤销**，文件菜单与帮助窗口同步改写）。快捷键只印在菜单项上，工具栏图标保持干净。

**状态项与空值（§2.2）**
- 「本次规划」卡每一行都带动词：覆盖率「尚未规划 + 去规划 →」、站点「站点未生成 + 重新取图 →」、轨迹「未规划 + 去规划 →」、可扫描区域「未分析 + 需先导入工件 → / 去取图 →」。空值不再是 `—`，且按钮按缺什么给什么（`_guide_row` / `_set_guide` / `_on_guide_click`）。

**门禁 Checklist（§2.3）**
- 失败行**自带修复**：工件→去导入、校准→去校准、覆盖率/碰撞→重新规划、遮挡→查看遮挡点（打开可扫描区域 + 热力图并停在 ④，`_show_occlusion`）。通过后链接立刻收起。
- 置灰的「导出结果…」tooltip 直接写 `缺：工件已导入、…`，不让用户去别处找原因。
- `GATE_ACTIONS` 的命令词表被测试钉住，新增动词若 `_pump_commands` 不认识会立刻失败（避免"点了没反应"）。

**控件归位（§2.4）**
- 「开始规划 [F5]」钉底（40 px 高、撑满）；「参数已同步」变徽标按钮，脏参数时点一下即重新规划；档位改低/中/高三段控件并搬进参数卡（状态栏不再出现「档位」）。

**步骤条取舍（§1，本轮新增结论）**
- 实测：控制面板 450 px（150 % 缩放下 = 300 CSS px），26 px 字号下「① 导入」= 86 px 字形，五枚带名字的胶囊需 ≈540 px，必然裁字。故**只有当前步骤**的那枚显示名字（「④ 规划」，104 px），其余四枚保持序号（73 px，等宽，切换时整条不抖动）；完整名称 + 提示始终在下方 `step_caption`。`_step_chip_widths` 在更窄时自动退回纯序号。

**左侧（§3）**
- 树头「◎」眼睛按钮 + 首行「↑ 导入工件…」CTA；未导入提示改为「（未导入 · 把 STL / OBJ / STEP 拖到此窗口即可）」并在导入后消失；底部「选中：…」与格式说明拆成两行、按有无选中互斥。
- 审计 §3 要求"移除工具栏导入入口"，§4 的工具栏示意图又保留 `📥导入` 并要求 `Ctrl+O`。**取 §4**（更晚且给了键位），两处入口保留但角色不同：工具栏=随时可用，树首行=当前步骤的上下文 CTA。此冲突在此登记。

**视口空状态与拖放（§6）**
- 卡片补图标（工件方框）+ 一句引导 + 主按钮，高度仍由子项实测（`empty_icon` 已纳入 `_empty_card_height`）。
- **拖放是自研的**：核查 `_dearpygui.pyd` 二进制，无 `DragAcceptFiles / WM_DROPFILES / glfwSetDropCallback` 任一字符串 —— DPG 2.3.1 只有应用内 payload 拖放，OS 文件拖放根本到不了 Python。故新增 `sim/studio_file_drop.py`：`DragAcceptFiles` 标记视口 HWND，仅对 `WM_DROPFILES` 子类化窗口过程（其余消息 `CallWindowProcW` 原样转发，GLFW 仍拥有输入/绘制），拿到路径后**只填 `_pending_part_path`**，由 pump 走与文件对话框完全相同的导入路径。
- 钩子 fail-open：任何失败返回 `False`，卡片文案随即退回"只用按钮"——**绝不承诺一个装不上的手势**。`INSPECT_STUDIO_NO_FILE_DROP=1` 可关闭。
- 未做到：拖拽**悬停**高亮（"释放以导入" + 2px 蓝描边）。`WM_DROPFILES` 只在松手时到达，悬停态需要注册 OLE `IDropTarget`（ctypes 手写 COM vtable），成本与稳定性不成正比；当前是"松手即导入 + 状态栏确认"，卡片文案按桥是否装上决定是否提拖放。

**视觉令牌（§6）**
- 只保留 4 个语义色（ok/warn/error/info），主按钮全屏唯一蓝底白字；卡片 6 px / 按钮 6 px / 输入 4 px 圆角，8 px 栅格，数值等宽 + `tabular`；新增 `studio_theme_link`（无底色灰字链接，hover 才抬升）。

**验收**
- 新增 `tests/test_t40_audit_no_dead_ends.py`（19 例）：门禁行必有修复且动词在 pump 词表内、红色行显示链接/绿色行收起、导出 tooltip 列出缺项、空值引导与跳转目标（无工件时是"需先导入工件"）、F10/`Ctrl+O` 契约、`HDROP` 解析（假 shell32）、错误扩展名拒绝、桥装不上时文案不得提拖放、Win32 符号所属 DLL（`DragAcceptFiles` 在 shell32，不在 user32 —— 写错只会在用户松手那一刻才炸）。
- 全量 **1523 passed / 8 skipped**。
- 实跑（3840×2160 / 150 %）矩形探针：`step_bar 428×26`、`control_scroll 426×1187`、`card_plan_params 382×247`、`card_plan_status 325×419`、`status_strip 262×79`、`action_bar 1398..1481`、`empty_state_card 440×171`；诊断展开时 `diagnostics_body 426×280`、`control_scroll 907`，无重叠、无越界。
- 截图回读：⑤ 仿真导出的五行门禁都带动作链接、导出按钮置灰；④ 规划的四条空值引导全部就位；① 导入卡片文案因桥启用而显示"拖到此处"；状态栏五段 + `v0.1.0` 未被裁。

**本轮未做/已知取舍**
- 诊断抽屉展开后 280 px 内仍是三个折叠条目（内容按需展开），空余背景是抽屉自身的体积，不是布局漏洞。
- §5 "播放控件随轨迹视图联动"：本工程没有"轨迹"这一路相机预览，播放胶囊固定在 3D 画布底部，随站点数禁用/启用（`_sync_action_states`），视为不适用并在此记录。

### 2026-12-07（第四轮）：真实工件规划实测 —— 三个"静默失效"缺陷

用 `configs/demo_part.stl`（320×240 底板 + 三处凸台，2748 三角面 / 4702 顶点）跑离线规划，新增 `configs/demo_part_targets.json`（板面 22 个从网格向下射线实测的点，z=36 mm，落在凸台顶上的 3 个格点已剔除）。共跑 5 轮：参考盒子 → 覆盖 override → 真实网格 + spec → 候选 96 → 多线传感器。

**缺陷 1：`--part` 在 headless 下被静默忽略**

`--part` 只接进了 Studio 的 3D 视图，`run --part housing.stl --headless` 接受参数、忽略它、然后报告替代盒（`workpiece_box`，12 三角面）的规划结果——操作者自己的工件从未进入流水线，输出里也没有一个字说明。修法：`_apply_part_as_workpiece()` 在非 Studio 会话把 `--part` 转成 `cell.scene.workpiece_mesh_path` + `workpiece_format` 两条 override，报告 `config.applied_overrides` 如实记录；文件不存在或扩展名不支持则 `FILE_MISSING` / `CONFIG_INVALID` 提前退出。

**缺陷 2：`scene.workpiece_mesh_path` 有访问器、零调用者**

`docs/design/02-接口契约与配置规范.md` 把该字段标为"运行前是"的输入，`LoadedConfig.workpiece_mesh_path()` 也写了，但 `build_scenario` 无条件构造 `_box_mesh`——`--set` 该字段会被记为已应用，随后被丢掉。修法：新增 `_workpiece_mesh()`，走与障碍物同一条 `SceneBuilder.load_mesh`（STL/PLY/OBJ 走 Open3D，STEP/IGES 走 OCP）；空值时仍走替代盒，黄金哈希不变。

- STL 不携带顶点法向，而 `Mesh.normals` 参与场景射线求交插值，空数组会让入射角/遮挡判定整体劣化：新增 `_face_normals()` 面积加权累加（STL 是三角面汤，逐顶点结果等于面法向；焊接网格为平滑近似，代价已注明）。
- 配置了网格却没给 `--target-spec` 时**拒绝执行**：参考 3×3 靶标固定在替代盒顶面 `z = PLATE_TOP_Z_MM = 100`，与外部网格无对应关系，照跑会把采样点放在空中或材料内部，得到的覆盖率不描述任何东西。

**缺陷 3：pybind11 列表属性的 `append` 写进副本**

`CoverageReport.per_target_coverage.append(...)` 无效 → 该字段在**每一份**报告里都是空数组，而 `summary.md` 一直在打印"单目标覆盖率"表；同一陷阱在 `object_axis_plan._merged_filter_report` 里让 `warnings` 与 `effective_thresholds.warnings` 的合并且失效（工件侧轴路径）。修法：本地累积后一次性赋值；新增测试钉住"就地 append 会丢"这一语义，避免以后改回去。

**实测结论 1：仿真覆盖率含段内插值位姿（未修，已登记）**

area 传感器：规划器可证下界 17/22 = 0.772727，仿真回放 18/22 = 0.818182。逐位姿用内核复算定位到差异点 `p0009`——它**只在站点之间的插值位姿上可测**，28 个站点位姿全都测不到。根因在 `Simulation.cpp`：按固定时间步采样 240 帧，`measurementActive` 继承源站点标志，于是"运动途中"的位姿也写进 `scannerCovered`。这与 `docs/design/03-轨迹规划层设计.md` 2026-12-02 变更条目「仿真游标一帧对应一个站点，不用插值伪造中间姿态」相冲突。

- **门禁不受影响**：`ExportGateInput.global_coverage` 取的是覆盖率报告（可证下界），已核对 `report._plan_gate_section`。风险仅在于同一份报告并列两个覆盖率而不解释。
- 本轮落地的是可落地的那半：报告新增 `simulation_coverage_uses_interpolated_poses: replay=… proven_at_stations=…` 告警，把差异、方向（上界）与验收口径写清楚。
- 未落地：`Simulation.cpp` 只让站点帧计覆盖（`stationFrame = source.isMeasurement && waypoint != previousWaypoint`，并把该帧 q 置为站点 q）。本机沙箱把 MSBuild 判为 LOLBin、`cmd`/`vcvars` 链路被 `wsl.exe` 黑名单拦截，`scripts/build_core.sh` 无法执行；**源码已还原**，避免仓库源码与已编译 `.pyd` 不一致。改这处会移动 `timeline_digest` 等黄金哈希，重编环境就绪后需一并更新。

**实测结论 2：候选位姿包络才是覆盖率的真实约束**

- 参考 3×3 靶标（替代盒）：8/9 = 0.8889。未覆盖的 `p02`（460,-280,100）在 28 个候选位姿里没有一个满足景深/视场/入射角；把 `candidate_pose_count` 提到 96 后仍未覆盖，且新增 4 段碰撞 → 正确以 `COLLISION_DETECTED` / exit 3 fail-closed。
- 真实网格 + 22 点：area 传感器 17/22，多线传感器 21/22 = 0.9545（同一候选集）。失败原因分布 `out_of_fov 5 / incidence_exceeded 3 / projector_shadowed 3 / occluded 1 / out_of_dof 1`，集中在 -Y 边缘与凸台遮挡处。28 个站点的传感器位置 x ≤ 320 mm，而工件延伸到 x = 480 mm —— 包络不足是几何事实，报告如实给出 `coverage_shortfall`，不做"补一条假覆盖"。

**验收**

- 新增 `tests/test_t41_workpiece_mesh_path.py`（10 例）：`--part` 路由与两种拒绝、STL 装载（2748 面 / 4702 点 / 法向 1:1）、无网格仍出替代盒、有网格无 spec 拒绝、pybind append 陷阱、端到端报告点名 `demo_part` 且 `per_target_coverage` 非空。
- 全量 **1533 passed / 8 skipped**（原 1523）。
- 确定性：同参两次运行的 `report.json` / `trajectory.json` / `coverage.json` / `uncovered_points.json` / `summary.md` 逐字节相同。


### 2026-12-08（第五轮）：关节编号与位姿联动 —— 六轴链其实是四自由度

操作者反馈"关节编号跟预期的不一致"，复查后确认这不是观感问题：**演示机械臂的运动学链秩只有 4**。

**实测（`configs/demo_arm.urdf`，q = 0, 30° 单轴）**

| 轴 | 世界轴 | 法兰位移 | 说明 |
|----|--------|----------|------|
| J1 | +Z | 288.6 mm | 基座回转，正确 |
| J2 | −Y | 51.8 mm | 肩部俯仰，正确 |
| J3 | −Y | **0 mm** | 轴与前臂共线 → 只绕自身滚转，滑块"动不了机器人" |
| J4 | +X | 113.9 mm | 手腕摆 |
| J5 | **−X** | 113.9 mm | 与 J4 完全同轴、反向 → 两个滑块做同一件事 |
| J6 | −Y | 0 mm | 工具自转，符合预期 |

6×6 雅可比奇异值 `[564, 311, 53, 1.4, 0, 0]` → rank 4，条件数 5.6e14；`root cause` 是
`demo_urdf_text()` 里"只改一个属性"的补丁：J5 的 `+Y` 经关节坐标系 rpy 复合后落在世界 −X，
正好是 J4 的轴。

**修法（只动 `<axis>`，不动任何连杆原点/几何）**

`JOINT_AXES = {3: (0,−1,0), 4: (1,0,0), 5: (0,−1,0)}` → 世界轴 J3 = +X（肘部俯仰）、
J4 = +Z（手腕水平摆）、J5 = +X（手腕俯仰）、J6 = −Y（沿腕管自转）。四者构成
"肘 + 两个正交腕摆 + 工具滚转"，J4/J5/J6 三轴交于腕心（球腕）。
奇异值 `[595, 519, 122, 1.38, 0.48, 0.30]`，零位/中位/常规位姿 rank 均为 6，
30 样本 IK 回路 23/30 收敛（改前同口径 20/30），q = 0 时法兰仍在 `(300,−470,500)` mm，
`configs/demo_arm.urdf` 按 `demo_urdf_text()` 重新生成（黄金文本测试同源）。

**编号语义**

`RobotKinematics` 原来按**树遍历顺序**给可动关节编号，而规划内核的 URDF 载入按**文件声明顺序**
编号。串行演示链两者一致，真实 URDF（按模块分组声明，很常见）就会错位：导入的 `q` 驱动到
另一根轴上，限位也按错的索引取交集。改为按声明顺序编号（`q[k]` = 文件里第 k 个可动 `<joint>`），
树遍历只用于组合 frame；新增测试用"先声明 elbow 再声明 shoulder"的 URDF 钉住该语义。
滑块行同时显示关节名（`joint_3` 这类与序号重复的名字自动省略，长名截断 + 悬浮给全名）。

**常驻关节面板**

关节滑块原本在"诊断抽屉（默认收起）→ URDF 与运动学（折叠）→ 运动学页签"三层里，
调一个关节要三次点击，换步骤就消失。现在移出到右栏底部常驻的 `joint_dock`
（标题 + 轴数 + 折叠/回零/随机，每轴一行：`J<n>` + 关节名 + 滑块 + 角度），
它是 `control_scroll` 的兄弟节点、不随步骤卡滚动；高度按实测行高（43 px/行，探针实测
`kin_joint_row_n` 间距）计入 `_task_scroll_height`，因此 `开始规划` 仍钉在面板底部。
面板高度超过面板 40% 时面板内部滚动而不是继续长高。

**验收**

- 新增 `tests/test_t09_robot_kinematics.py` 5 例（三种位姿满秩、单轴动作可辨识、
  声明顺序编号）与 `tests/test_t09_studio_kinematics_ui.py` 4 例（常驻区存在、折叠重算预算、
  关节名标注、标题轴数），全量 **1542 passed / 8 skipped**。
- 实跑探针（3840×2160 客户区）：`joint_dock` 426×302，六行 `kin_joint_row_0..5`
  全部落在 dock 内（row_5 底边 294 ≤ 302），`btn_joint_random` 右边 382 ≤ 426，
  `action_bar` 1398..1481 仍在 `control_panel`（51..1554）之内。
- 离屏画布快照：`q = 0` 与 `q = [0,0,35,0,0,0]`（J3）、`q = [0,0,0,30,0,0]`（J4）
  三张对比显示肘部/手腕各自独立动作且连杆始终相连。


### 2026-12-08（第六轮）：右侧面板统一为一种卡片 + 一份高度预算

用户反馈：五个页签风格不统一（④⑤ 较好），要突出重点、结构简约、控件不得遮挡、说明文字改 tooltip。

**诊断（实跑探针，`INSPECT_STUDIO_PROBE=1`，425×488 的窄客户端）**

`control_panel` 只有 488 px，而它要排的子节点加起来约 700 px：`control_scroll` 被
`max(160, 488 - 保留)` 钳成 160，关节示教带却是**未封顶**的 302 px —— 规划卡直接滚到
示教带**底下**，`开始规划` 落到面板外。这不是"看起来挤"，是两块控件真的拿到了重叠的高度。

风格上同时存在三套表头：①② 是裸灰标题，③ 是「①②③④ + 一整段说明」的向导标题，④⑤ 把结果
放在标题下面单独一行；正文里还躺着 7 段永不变化的说明句（支持的格式、拖放提示、取图四步
说明、参数生效时机……），在 425 px 宽、488 px 高的面板里占掉了近三分之一的可视行。

**改法一：一份预算（`studio_ui.panel_budget`）**

固定行（步骤条 34 + 状态条 30 + 诊断按钮 32 + 主按钮 86 + 内边距）先扣，剩下的空间按顺序分配：
示教带取 `min(需要, 0.4×剩余)`；任务区不得低于 `MIN_TASK_SCROLL_H=132`；不够就让示教带退让。
返回的 `(pendant, task)` **一定**加等于剩余空间，所以遮挡在算术上不可能出现。

配套：`control_scroll` 的高度按当前步骤卡**实测**内容收缩（`_fit_task_scroll`），省下的高度交给
`panel_fill` 填充块，主按钮因此始终贴在面板下沿；诊断抽屉的开合、示教带的折叠、窗口缩放
都走同一个 `_apply_panel_budget`，三个入口不会再各算一套。

**改法二：一种卡片（`_card_title` 的三个槽位）**

标题（12 px 灰）+ 状态（`· 未导入` / `· 0/5 通过` / `· 未规划`，可按 tag 刷新）+「?」（悬停给说明）。
五个步骤全部改成这个形状；说明性文字从正文移到「?」，正文只留会变的数值与证据行。配套简化：

- ① 取消「下一步」卡片，改为卡片底部的文字链接；未选中对象时检查器折叠成一行提示；
- ② 说明句改 tooltip，两个按钮成卡片底部动作；
- ③ 四段向导改成四张卡（① 来源 ② 定位 ③ 预览 ④ 捕获），每段说明进「?」；
- ④ 五行结果由「值一行 + 缩进引导一行」压成一行（`覆盖率 尚未规划 去规划 →`），卡片减半高；
- ⑤ 门禁摘要移进表头状态位，时间基准改为 label/value 行，回放说明改一行弱化提示；
- 省略步骤条下方的说明行（`step_caption` 删除），说明改到步骤芯片与卡片标题的 tooltip；
- 状态条由两行 79 px 压成一行 32 px，去掉字形列（四组 label+value 实测 479 px，窄面板放不下）。

**验收（实跑）**

| 视口 | 面板 | 任务区 | 示教带 | 状态条 | 主按钮 | 结果 |
|------|------|--------|--------|--------|--------|------|
| 3600×2000 | 450×1353 | 523 | 292（六轴全显） | 398×32 | y=1233..1316 | 全部在面板内，主按钮贴底 |
| 1804×1015 | 425×488 | 148 | 98（封顶，可滚动） | 398×32 | y=385..468 | 无重叠，无越界；示教带按预算滚动 |
| 3600×2000 + 诊断展开 | 450×1353 | 523 | 292 | 398×32 | y=1241..1324 | 抽屉 954..1234，未挤出主按钮 |

**测试**：新增 `tests/test_t42_right_panel_uniformity.py` 23 例（五步都带「?」与 tooltip、表头三槽、
正文不含常驻说明句、预算分区与下限、折叠归还像素）；更新 t09 的示教带预算断言（封顶后不再等于
未封顶高度）、t32 的检查器裸值、导出页「时间基准」裸值断言。全量 **1565 passed / 8 skipped**。

**遗留**：DPG 的滑块抓取高度固定（36 px），示教带无法更紧凑，只能按预算滚动；480–500 px 高的
面板上示教带一次只露 2 个轴，属该尺寸下的合理取舍（关掉底部预览条可多出 320 px）。

**收尾修正（填充块位置）**：`panel_fill` 原本建在状态条之后，于是「卡片 → 示教带 → 空白 →
诊断 + 主按钮」把底部工具栏和面板主体切开了（1353 px 高面板实测空出约 500 px）。改为建在
`control_scroll` 与示教带之间：卡片顶对齐、示教带 + 诊断 + 主按钮 + 状态条成一簇贴底，空白落在
卡片下方读作面板画布。`_fill_panel_gap` 的减法与位置无关，预算测试全部照旧通过。

**同一时间点的环境阻塞（重述，非本轮回归）**：本机再次无法启动 GUI —— 进程启动数秒后以
`0xC0000409` 终止，最后一行始终是 Filament `AABB can't be empty`（entity 7/8）。该错误在
2026-12-04 已记录为 HEAD 既有、基线同错，故本轮末尾的位置修正**没有实跑截图**，只有预算/分区
测试与上面第三节的实测表（改动前）作为依据；后续能起窗口时应对 1353 px 与 488 px 两档补拍。


### 2026-12-08（第七轮）：拖动关节滑块把预览拖死 —— 回调里干了一帧的活

**现象**（用户截图：右栏关节示教六条滑块 + 3D 画布停住）：手指一直拖某个关节滑块，3D 预览不再刷新。

**诊断**：DPG 的 `slider_float` 在鼠标每移动一次就回调一次，通常比渲染帧率更快。原回调直接把
`_apply({"kind": "joint"})` 跑在回调线程里，而一次 `_apply` 实测是 **238 次 DPG 调用**
（`_sync_kinematics` 写读数 + `_refresh_labels` 的 207 次：状态条、规划卡、门禁、检查器、
导出卡、诊断面板…），外加 `_queue_previews`。拖得越快，回调越密，一帧的时间全被回调吃掉，
`pump()` 里的 `render_scene()` 根本轮不到 → 画布停住，滑块却还在动（因为滑块是 DPG 自己画的）。

**改法（回调只设状态，应用只在 pump —— 与本项目既有约定一致）**

| 位置 | 改动 |
|------|------|
| 滑块回调 `_on_joint_slider` | 只写 `self._pending_joint = (index, deg)`，并把 `_interact_until` 推到 0.22 s 后（画布进半尺寸交互档）。不碰 state、不碰 widget、不碰 GPU |
| `pump()` 顶部 `_pump_joint_input()` | 每帧最多应用一次，**只保留最新值**（合并而非排队）；索引在 URDF 换轴数后失效则丢弃 |
| `_apply` 尾部 `_refresh_after_action(kind)` | `kind == "joint"` 走轻量路径：只重写 `studio_hint` / `studio_status` 两行；姿态读数本来就由 `_sync_kinematics` 写，画布由 `_scene_dirty` 驱动 |

**量化**（同一套 fake DPG 计数）：单次关节动作的调用数 **238 → 35（−85%）**；一次拖动秒的
调用量从约 1.4 万降到约 1 千（每帧一次应用）。拖动期间画布以 `_canvas_scale = 0.5` 渲染，
停手 0.22 s 后自动补一帧全分辨率，与拖动视角用的是同一套交互档位。

**测试**：`test_t15_dpg_callbacks.py` 的 P0 用例改成「回调先只记录 → drain 一帧 → 断言关节到位」，
并新增「同一帧两次事件只应用最新值」；`test_t09_studio_kinematics_ui.py` 新增 2 例（回调零副作用、
`joint` 动作只走轻量刷新）。全量 **1567 passed / 8 skipped**。

**未实跑验证（必须说明）**：本机 GUI 仍以 `0xC0000409` 中止，末行恒为 Filament
`AABB can't be empty`（HEAD 既有问题，见第六轮附注），因此本轮只有单元级证据，没有拖动截图。
待窗口能起时，验收动作：按住 J2 连续拖 5 s，画布应持续跟随（允许变糊），松手后 0.3 s 内清晰；
`INSPECT_STUDIO_SCENE_DEBUG=1` 下不应每帧打印 `[scene] rebuild`。

### 2026-12-08（第八轮）：关节拖动不够丝滑 —— 预览占帧、镜头效果与一次启动崩溃

**现象**（用户在第七轮之后继续反馈）：关节角移动时 3D 预览里机械臂推进不连贯，有可感的延迟与卡顿。

**诊断（三段，都用帧追踪量出来的）**

1. 回调已经不再抢帧（第七轮），剩下的浪费在**每帧两路传感器预览**：一路是整场景 GPU 渲染
   20 ms + 缩放 11 ms + 镜头效果 13 ms，示教拖动时它和画布抢同一帧。
2. `camera_sim.lens_effects` 每帧重建暗角与噪声（13.0 ms），而这两者只依赖于 `(尺寸, 种子)`。
3. GPU 读回会整帧全黑，`_RENDER_ATTEMPTS = 2` 的「同帧重试」把单次绘制从 21 ms 抬到约 50 ms。

**改法**

| 位置 | 改动 |
|------|------|
| `_pose_drag_until` / `_pose_drag_active()` | 示教拖动期独占帧预算：扫掠覆盖层与传感器预览让路，松手立刻补齐 |
| `_PREVIEW_MOTION_INTERVAL_S = 0.2` | 位姿在动时预览以 ~5 Hz 刷新（原来每帧两路），静止后立即回到实时 |
| `camera_sim._lens_field()` | 暗角/噪声按 `(height, width, seed)` 缓存，`lens_effects` 改原地运算：**13.0 → 4.9 ms**，像素与原实现 `array_equal` |
| `_render_camera_frame` | 预览缩放 LANCZOS → BILINEAR（1440×900→640×400 是缩小，双线性足够）：11 → 5.5 ms |
| `_geometry_is_empty()` | 见下「启动崩溃」 |
| `INSPECT_STUDIO_FRAME_TRACE=1` | 每秒一行：`fps / pump / dpg / paint / tier / paints damaged retries stale / last / previews` |

**量化**：`INSPECT_STUDIO_DEMO=1` 动画路径 **4–5 fps → 6.5–9.6 fps**（pump 200–250 → 100–150 ms）；
拖动档（半尺寸 + 预览让路）**14–22 fps**。

**顺带修掉「启动即崩」**：不带 `--urdf` 启动数秒后 `0xC0000409`，末行恒为 Filament
`AABB can't be empty`。`INSPECT_STUDIO_SCENE_DEBUG=1` 打到 `[add] arm_skeleton pts=12 …
min=[0,0,0] max=[0,0,0]` —— 12 个点全在原点，零体积几何把 Filament 断言打死。新增
`_geometry_is_empty()`（所有缓冲皆空，或 AABB 非有限 / 三轴全零 → 跳过；单轴为零的平面仍保留），
`_add_material` 入口拦截。实测无 URDF 启动 40 s 存活。

**测试**：t23 新增 6 例（拖动让路、每拍绘制、镜头缓存、运动节拍、静止即时、空几何判定），
t11 _point-cloud 用例改两点（单点零体积会被新守卫跳过）。全量 **1573 passed / 8 skipped**。

### 2026-12-08（第九轮）：画布其实一直是冻的 —— 读回被「长拍」打坏，改分拍呈现

**现象**：上一轮之后拖动仍是「不够丝滑」，且拖久一点画布像定住。

**诊断（把损坏计数做成常驻指标后才看见）**：拖动档一秒的实测是
`paints 15 damaged 30 stale 15` —— 15 次绘制做了 30 次渲染，**没有一帧被显示**，62 ms 全花在
两次注定失败的渲染上。也就是说前两轮优化的都是"帧率"，而画布根本没在更新。

四组对照（同一台机、同一场景）：

| 实验 | 结果 |
|------|------|
| 静止场景 + 强制每拍重绘（不动位姿） | 同样 100% 损坏 → 与位姿无关，只与"连续重绘"有关 |
| 完全不传纹理（`none`） | 0–1 损坏，paint 25–30 ms，**30–34 fps** |
| 脱离界面的纯渲染循环（60 次连续读回） | **0 损坏**，17.7 ms/次 → 读回本身可靠 |
| 探针按每拍耗时扫描 | 41–49 ms → 0/40；60 ms → 4/40；77 ms → 35/40；86 ms+ → **40/40 全黑** |

结论是一条曲线而不是一个开关：**每一拍越长，下一次读回越可能整帧全黑**（读回的缓冲在
"太久没来请求"之后被丢弃）。而旧管线恰好是曲线最差的一端：一拍里塞了渲染 21 + 打包 5 MB 浮点
纹理 4 + 上传 3 + gizmo 合成 4 ≈ 30–35 ms，读回一坏再加一次重试 → 63–68 ms，正好落在 100% 区间；
重试又必然同样坏，于是死循环。

顺便否掉两条直觉：把上传挪到 `render_dearpygui_frame()` 之后**无改善**；只做一次读回（不再同帧
重试）反而 100% 全黑、画布彻底不更新 —— 同帧重试是无用功，但也不能没有跨拍重试。

**改法**：`_present_canvas()` + `render_scene(defer_present=True)`。渲染拍只把合成好的画面
`np.array(..., copy=True)` 暂存，**不做打包也不上传**；下一拍开头先呈现（打包 + `set_value`），
并跳过这一拍的绘制 —— 两件事永不同拍。两条拍分别约 25 ms（渲染+合成+gizmo）与 10 ms（打包+上传），
都落在曲线的 0% 区间，于是读回完整、无需重试、拍摄继续短。另外把「一拍只做一次 GPU 读回」
落到预览上：画布绘制拍不再兼做传感器预览（`_PREVIEW_MOTION_INTERVAL_S` 的节流仍在，运动时约 5 Hz）。

**量化**（重要：必须同进程 A/B —— 本机 GPU 从 210/885 MHz 升到 2610 MHz 要约 10 s，冷启动前
10 s 所有耗时慢约 3 倍，同一份代码能测出 paint 26 ms 也能测出 125 ms，跨进程对比不可信）：

| 位姿 | 分拍呈现 | 同帧上传（旧） |
|------|----------|----------------|
| 轻（渲染 ~21 ms） | **46–47 fps**，paints 23–24，damaged 0–1，stale 0 | 21–30 fps，damaged 3–7 |
| 重（渲染 ~47 ms） | **24–33 fps**，stale 0（画布持续更新） | 15–17 fps，stale 8–15（画布冻住） |

定版后单跑：**47.8 fps / pump 17.2 ms / paint 26.5 ms / paints 24 · damaged 0 · stale 0**。

**测试**：t37 新增 5 例（交互帧只暂存不上传、默认路径仍即时上传给快照用、暂存是副本不是视图、
呈现与绘制不同拍、帧追踪必须报出损坏占比）；7 个 `render_scene` 测试桩接受 `defer_present`。
全量 **1578 passed / 8 skipped**。

**遗留（下一轮）**：`INSPECT_STUDIO_DEMO=1` 与轨迹回放路径仍是 ~9–10 fps —— 那一拍里含一路传感器
预览（渲染 20 ms + 缩放/镜头 ~26 ms），单拍超过曲线拐点。修法同源：把预览管线也按拍切片，
让任何一拍都不超过约 40 ms。验收钩子 `INSPECT_STUDIO_VERIFY_DRAG=1` 可把拖动状态按住，
用于重复上表（合成拖动无法从快照测试驱动）。

### 2026-12-12（第十轮）：J2 转动明显不符合 —— 肩关节的枢轴装在了大臂末端

**现象**：拖动 J2 滑块，机械臂几乎不"抬起来"，而是绕着自身长轴打转；改角度 40° 时末端只挪几十毫米。

**测量（先量后改）**：`q = 0` 时按 0.2 rad 扰动每个关节，看末端位移与雅可比列范数：

| 关节 | 改前 ΔTCP @0.2 rad | 改前列范数 | 改后列范数 | 改后 ΔTCP @20° |
|------|-------------------|-----------|-----------|----------------|
| J1 | 111.3 mm | 557.6 | 557.6 | 193.6 mm |
| **J2** | **20.0 mm** | **100.0** | **316.2** | **109.8 mm** |
| J3 | 93.8 mm | 470.0 | 470.0 | 163.2 mm |
| J4 | 43.9 mm | 220.0 | 220.0 | 76.4 mm |
| J5 | 43.9 mm | 220.0 | 220.0 | 76.4 mm |
| J6 | 0 mm（纯自转） | 1.0 | 1.0 | 0 mm |

**根因（不是滑块映射、不是轴向符号）**：`q = 0` 时前臂 470 mm 恰好**躺**在 J2 的旋转轴上（都在
`-Y`），所以 J2 只是把前臂"拧"了一圈。为什么躺在那儿——因为 300 mm 大臂是 **link_1**（J1 的子连杆）
的杆件，J2 的原点在它**末端** `(300,0,400)`，轴下方只剩 100 mm 的肘桥。也就是说肩关节的枢轴被装
到了大臂末端，力臂只剩 100 mm（每 10° 移动 10 mm），而"该带的连杆"反而在父级上不跟着转。

**参照系校验**：`configs/robot.json` 的冻结参考链（`set_from_dh`）在 `q = 0` 时 J2 列范数是
**316.2 mm/rad** —— 它的枢轴在立柱顶端 `(0,0,400)`。教学模型的 URDF 与规划链在这一点上本来就
不是同一台机器；这是"两套运动学约定"（内核 `R(q) @ T_origin` 枢轴在父帧原点，URDF `T @ R(q)`
枢轴在关节原点）在**构造 URDF 时被忽略**的必然后果。

**改法**（只动 URDF 结构，不碰冻结点）：`demo_urdf_text()` 里把大臂 300 mm（含根套环与肘球）
从 `link_1` 移到 `link_2`（J2 的子连杆），J2 的 origin 由 `(0.3,0,0)` 改为 `(0,0,0)`，肘关节
origin 由 `(0,0.1,0)` 顺延为 `(0.3,0.1,0)`。`q = 0` 的金属位置逐图元不变（31 个图元 AABB 逐个
比对 0 处不符），TCP 仍在 `(300,-470,500)`。J3–J6 的枢轴、轴、限位一个都没动。

**量化（同机实跑）**：J2 列范数 100.0 → **316.2 mm/rad**，与规划链的 J2 完全一致；20° 位移
34.7 → 109.8 mm；+40° 末端从 `z=500` 升到 `z=669`（改前只降 23 mm）。其余五个关节在 20° 下
位移逐位相同（193.6 / 163.2 / 76.4 / 76.4 / 0）。界面截图（`INSPECT_STUDIO_Q=0,40,...`）可见
整条臂绕立柱顶抬起，不再是原地自转。上一轮的读回分拍性能未受影响：拖动档 36.9–40.6 fps、
`stale 0`、`damaged 0–4`。

**测试**：t09 的满秩用例改为"秩 + 无死轴"（任何 6R 都有奇异位形，最后一个采样位姿最小奇异值
0.05 是几何而非缺陷，用条件数当判据会误报），新增 `test_the_shoulder_has_the_leverage_of_a_shoulder`
钉住"30° 至少挪 150 mm 且必须抬高"；t07 的成员连通性改为"端点连通"（link_2 现在是 L 形），
`test_demo_joint_origins_match_consecutive_dh_frames` 改为"教学臂在 q=0 必须覆盖参考链的每个
frame 端点 + 法兰在 (300,-470,500)"（原断言逐关节比对 origin，与 `R@T` 的枢轴语义本身就冲突）；
t24 的 IK 保分支用例改为按肘部符号判定（肩部拿到真实力臂后，阻尼解把 15 mm 摊到六个轴上，
自由的工具自转漂 0.4 rad 但没换分支）。全量 **1579 passed / 8 skipped**。

**遗留**：
- J2 低于约 **-55°** 时大臂会压进立柱/基座（-60° 与基座圆柱重叠 15 mm，-90° 与立柱同轴）。
  这是**限位**问题不是运动学问题：`configs/robot.json` 的 `joint_limits_rad` 是 `TODO_CONFIRM`
  占位值，实机回填时应收窄到约 `[-0.90, 2.5]`。本轮**没有**改：`test_t11_gui_audit_fixes.py`
  钉住"教学臂包络 == 规划臂包络"，而收紧规划侧限位会移动
  `test_t04_2b_detour_numbers_are_pinned` 的固定值。两处必须一起改，属于需要用户确认的冻结项。
- URDF 与规划链在 **J3/J4 的轴向上仍不一致**（URDF J3=+X、J4=+Z；参考链 J3/J4 都沿 -Y，且
  参考链的 J4 与 J6 同轴 → 其 6×6 雅可比在 q=0 最小奇异值为 0，实际只有 5 个有效自由度）。
  教学臂是有意改成"每个轴都看得见 + 球形腕"的，两边只能做到 `q = 0` 几何一致。要彻底统一需要
  重做 `dh_parameters`（`d3 = 250` 把前臂放到了关节轴线上，正常 DH 应走 `a`），那会作废
  `tests/data/golden_trajectory.json`，须用户决策。

## 第十一轮 · 其余五轴是否也有 J2 那类问题（2026-12-12 09:30）

**问题**：J2 枢轴装错位置修好之后，用户要求"检查其他轴有无类似问题，一并修改"。

**结论：其余五轴没有同类缺陷。** 三种彼此独立的测法都给了一致答案。

**1. 枢轴 / 轴向 / 力臂（q = 0，世界系，mm）**

| 轴 | 教学臂枢轴 | 教学臂轴 | 力臂 | 参考链枢轴 | 参考链轴 | 参考链力臂 |
|---|---|---|---|---|---|---|
| J1 | (0,0,400) | +Z | 557.6 | (0,0,0) | +Z | 557.6 |
| J2 | (0,0,400) | -Y | 316.2 | (0,0,400) | -Y | 316.2 |
| J3 | (300,0,500) | +X | 470.0 | (300,0,400) | -Y | 100.0 |
| J4 | (300,-250,500) | +Z | 220.0 | (300,0,500) | -Y | 0.0 |
| J5 | (300,-250,500) | +X | 220.0 | (300,-250,500) | +X | 220.0 |
| J6 | (300,-470,500) | -Y | 0.0 | (300,-250,500) | -Y | 0.0 |

J1 与 J6 的枢轴各自沿**自己的轴**挪了一段（400 / 220 mm），但都在同一条轴线上，运动完全相同
（力臂逐位相等），不是缺陷。真正不一致的只有 J3/J4 —— 即已登记的冻结项，见上节"遗留"。

**2. 部件归属（每个关节转 +30°，逐图元量位移）**

| 关节 | 应动 | 实测动 | 不该动而实测动 |
|---|---|---|---|
| J1 | link_1…tool0 | link_2…tool0 | 无（link_1 是单件套筒且与轴同轴，质心不动） |
| J2 | link_2…tool0 | link_2…tool0 | 无 |
| J3 | link_3…tool0 | link_3…tool0 | 无 |
| J4 | link_4…tool0 | link_4…tool0 | 无 |
| J5 | link_5, tool0 | link_5, tool0 | 无 |
| J6 | tool0 | tool0 | 无 |

J2 改前的症状（大臂留在父级、前臂被"拧"一圈）在其余五轴上不存在。

**3. 可见性验证**：按关节自身轴向取景（镜头压在转轴上，旋转在像平面内是纯二维转动），
并把运动子树染橙、其余染灰，逐轴出图（`results/_axis_sweep.png`、`_subtree_sweep.png`）。
六个关节的橙色部分都整体绕枢轴刚性转动，灰色部分在三帧里逐像素不动。

**顺带量出来一个真正的问题（不是缺陷，是占位限位）**：以 q = 0 为基线、只统计"q = 0 相距 ≥ 8 mm
而转动后压到 ≤ 2 mm"的配对（配合件不误报），逐轴外扫 10° 一档：

| 轴 | 现在允许 | 实际可行 | 先撞到谁 |
|---|---|---|---|
| J1 | ±180° | ±180° 无碰撞 | — |
| J2 | ±143° | 正向 +150° 无碰撞；**负向 ≈ -55°** | 大臂/前臂压进立柱与基座 |
| J3 | ±143° | **正向 +50°**；负向到 -150° 无碰撞 | 夹爪穿到地面以下 17 mm |
| J4 | ±180° | 正向 ≈ +140°；**负向 ≈ -130°** | tool0 撞 link_1（立柱）；正向 150° 只剩 3 mm |
| J5 | ±114.6° | ±130° | tool0 撞 link_2（大臂），限位内安全 |
| J6 | ±360° | 全周无碰撞（纯自转） | — |

也就是说滑块能把 J2 拖进立柱、把 J3 拖穿地面、把 J4 拖到撞立柱。三处都是
`configs/robot.json::simulation_assumptions.joint_limits_rad` 这一组 `TODO_CONFIRM` 占位值造成的，
不是运动学问题；收紧它会移动 `test_t04_2b_detour_numbers_are_pinned` 的 RRT 采样指纹
（RRT 在限位盒里均匀采样，盒一变，434 次迭代 / 3879 次查询 / 1177.067 mm 全变），
须与黄金轨迹一起重钉，属于需用户确认的冻结项。

**4. 两条链的法兰位姿一致性（同一组 q 各自正解）**

| q | 规划链法兰 | 教学臂法兰 | 位置差 | 姿态差 |
|---|---|---|---|---|
| 全零 | (300,-470,500) | (300,-470,500) | 0.00 | 0.00° |
| J2 +20° | (247.7,-470,596.6) | 同 | 0.00 | 0.00° |
| J5 +30° | (300,-440.5,390) | 同 | 0.00 | 0.00° |
| J6 +45° | (300,-470,500) | 同 | 0.00 | 0.00° |
| **J3 +30°** | (250,-470,486.6) | (300,-407,265) | **235.7** | **42.2°** |
| **J4 +30°** | (300,-470,500) | (410,-440.5,500) | **113.9** | **42.2°** |
| 混合位姿 | (319,-387.4,487.7) | (515.1,-278.1,320.5) | **279.8** | **71.1°** |

J1/J2/J5/J6 两条链逐位一致，分歧只来自已登记的 J3/J4 轴向差异。CLI 规划用内核链、Studio
显示与示教用 `sim/robot_kinematics.py`（demo URDF），两者不是同一台机器 —— 这是本轮实测到的
最大遗留，不是新发现，但它决定了"J3/J4 该往哪边对齐"必须由用户定：

- 对齐教学臂 → 6 个真正可动轴 + 球形腕，须重做 `dh_parameters` 并作废 `golden_trajectory.json`；
- 对齐参考链 → 会重新引入"J4 与 J6 同轴、q=0 只有 5 个有效自由度"的老问题。

**5. 全轴回归护栏**：新增 `tests/test_t43_demo_arm_axis_table.py`（14 例），把六轴的
枢轴/轴向/力臂、部件归属、以及"J1/J2/J5/J6 必须与规划链逐位一致"固化成表。用改前的 J2 拓扑
回放可复现报警（枢轴 `(300,0,400)` vs 期望 `(0,0,400)`、力臂 100 vs 316.23）。容差 2e-3 mm 是
URDF 本身 6 位小数（微米级）的舍入上限，不是模型误差。全量 **1593 passed / 8 skipped**。

### 两项冻结项：用户已批准，本轮演练通过但**未落地**

用户批准了"按实测收紧限位"和"规划链对齐教学臂"。两项都做成了可验证的原型，然后在最后一步
撤回，原因如下 —— 这是本轮最关键的结论，不是没做：

**限位收紧（J2 `[-50°,+150°]`、J3 `[-150°,+40°]`、J4 `±125°`）**：实测依据见上表（J2 负向
约 -50° 起大臂压立柱，J3 +50° 夹爪入地 -17 mm、+40° 仍有 53 mm 余量，J4 在 ±130 附近撞
link_1/link_2）。改完 `robot.json` + `demo_arm.urdf` 后全量 **36 failed**。根因不是"限制得太紧"，
而是 `RobotKinematics.home()` 取限位中点：J2 中点从 0 rad 变成 +0.87 rad，整套测试的默认位姿
跟着平移，覆盖率直接归零，进而串到 CLI 报告与黄金轨迹。也就是说限位不是独立数据，它是**标定
基准的一部分**。

**规划链对齐教学臂**：从教学臂的六条轴线反解出 DH 表（`z_i` = 关节 i+1 轴、`x_i` = 共法线），

| i | a_mm | d_mm | alpha_rad | theta_offset_rad |
|---|---|---|---|---|
| 1 | 0 | 400 | +90° | 0 |
| 2 | 100 | 0 | +90° | +90° |
| 3 | 250 | 300 | +90° | +90° |
| 4 | 0 | 0 | +90° | -180° |
| 5 | 0 | 0 | +90° | -90° |
| 6 | 0 | 220 | 0 | +180° |

用出厂路径 `KinematicChain.from_simulation_config` 与教学臂在同一 q 下逐位对比 400 个随机位姿：
**位置差 0.0003 mm、姿态差 0.00003°**（就是 URDF 6 位小数的精度）。顺带暴露并修掉一个既有
不一致：旧表 `d6=100` + `flange_to_sensor` 120 mm 让内核的传感器落在教学臂 **法兰** 的位置，
而 Studio 的 URDF 路径在 `tool0` 上再叠加 120 mm —— 两侧的测量坐标系原本差 120 mm。新表
`d6=220` 让内核的最后帧等于教学臂的 `tool0`，两侧传感器坐标第一次重合。但换机器使全量
**98 failed**：规划测试的候选位姿格点（`CANDIDATE_QS`）、覆盖率报告、RRT 采样指纹、CLI 黄金
JSON 全部是按旧机器的 `q → 位姿` 映射标定的，换机器等于把它们全部作废重标。

**因此两项都撤回了**（`git diff configs/robot.json` 为空、`demo_arm.urdf` 的差异仍是上一轮
J2 修复本身），基线保持绿。落地方式应当是**一次独立的"重新定标"专项**：换 DH + 收紧限位 →
重标候选位姿格点与覆盖率期望 → 重生成 `tests/data/golden_trajectory.json` → 重钉 t04_2b 的
RRT 指纹 → 重钉 CLI 黄金 JSON → 最后全量复核。上面这张 DH 表与三个限位区间已经是可直接落地
的定稿值，不需要再推导。

## 第十二轮 · 远端 merge 回退了界面层，逐项恢复（2026-12-13 23:5x）

**背景**：用户要求"拉取远端最新更改"。远端 `f401175..243c8bf` 三个提交（相机导航修复、
`sim/file_drop.py`、`sim/studio_layout.py`、面板宽度可拖拽、13 个新测试文件约 147 例）以
快进方式合入，本地 0 个未推送提交，**无冲突**。但那个 merge 提交（243c8bf「保留本地工作台
UI 与相机修复」）以自己的分支为准重写了 `studio_gui.py`（4600 行差），把 2026-12-08/09 以来
界面层的改动整体丢掉了。用户选择"全部恢复"。

**逐文件核实**（`git diff <版本> HEAD -- <file>` 三态判定）：

| 我们的改动 | 拉取后状态 |
|---|---|
| `sim/studio_view.py` | **整体回退**到基线 9f6a574 |
| `sim/studio_gui.py` / `studio_ui.py` | 混合：我们的函数被删（约 50 个，含 `_build_joint_dock`、`_present_canvas`、`_pose_drag_active`、`_geometry_is_empty`、步骤条/任务卡全套） |
| `tests/test_t23` / `t37` 性能护栏 | **回退到基线版本**（167 + 98 行） |
| `tests/test_t40_audit_no_dead_ends`、`t42_right_panel_uniformity` | **被删除**（25 例） |
| `sim/studio_file_drop.py` | 成孤儿（`studio_gui` 改用 `sim/file_drop.py`） |
| 运动学（J2 修复、`robot_kinematics` 声明序索引、`demo_arm.urdf`、t43） | 完好 |
| 规划（`--part` 进规划、pybind11 列表属性、t41）、`studio_state.py`、`camera_sim.py` | 完好 |

**恢复三项（用户选定）**

1. **预览：渲染拍 / 呈现拍分离**。`render_scene(defer_present=True)` 只 `_present_canvas(rgb)`
   存一份拷贝，pump 开头先呈现上一拍的帧并跳过本拍渲染——一 tick 只做一次 GPU 读回。同时恢复
   `_pose_drag_active()`（示教拖动占满帧预算、传感器预览等停手）、`_PREVIEW_MOTION_INTERVAL_S`
   （移动中预览 5 Hz）、以及"示教拖动时重绘不受节流"的预算规则（`interval = 0`）。与远端新增的
   `_ORBIT_MIN_REPAINT_S`（环视时降低读回频率）并存：原地拖动两者互斥。
   实测依据仍以 `_present_canvas` 的 docstring 为准（41-49 ms 0% 损坏 / 60 ms 10% / 77 ms 88% /
   86 ms+ 100%）。
2. **常驻关节示教带**。滑块从「运动学」页签移到 `joint_dock`，作为 `control_scroll` 与
   `action_bar` 的兄弟节点；高度与页签滚动区由**同一个** `studio_ui.panel_split()` 切分
   （新增，含 `MIN_TASK_SCROLL_H = 132` 与 40% 上限），短屏时先压关节带、再保页签下限，保证
   `pendant + tabs + chrome == body_h`。折叠按钮把高度整块还回页签区。
3. **入口不留死路（t40/t42 意图重写）**：原 t40 依赖的五步流程条/任务卡/`GATE_ACTIONS` 在新
   UI 里已整体不存在，无法按原样恢复，故改为与新 UI 等价的守卫（新 `tests/test_t53_...`，24 例）：
   预算不变式（8 种高度 / 1-9 轴）、折叠还像素、短屏先压关节带、滑块不在页签内、关节带头部
   三个按钮都有回调、折叠按钮改标签与显隐、主要页签各自建出控件、空层判定（单点/无载荷为
   空，平面层照画）、回零按钮真的把六轴归零。

**顺带修掉的真实缺陷（我们这批改动里也存在的根因）**：拉取后的 `--studio`（不带 `--urdf`）
启动一秒后进程被 Filament 的 `AABB can't be empty` 前置条件杀掉——`_add_material` 把空层
（无 URDF 时的臂骨架、无球笼时的标记层、未规划时的轨迹）直接交给 Filament。把
`_geometry_is_empty` 提到模块级并在 `_add_material` 入口跳过；已验证 `--studio` 裸启动能出
快照（`results/_dock_smoke.png`）。这条在基线上同样崩溃（stash 后复现），不是本次恢复引入的。

**清理**：`sim/studio_file_drop.py` 删除（由远端 `sim/file_drop.py` 取代，`studio_gui` 只引用
后者）。测试编号重号保留现状（`test_t41_dialog_path` ↔ `test_t41_workpiece_mesh_path`、
`test_t43_camera_navigation` ↔ `test_t43_demo_arm_axis_table`）：pytest 按路径收集，重号不影响
执行，改名会破坏文档里已有的引用，留待与远端作者统一。

**验证**：全量 **1705 passed / 8 skipped**（拉取后 1676 → 恢复 +24 例新守卫 + 5 例拍分离守卫，
另有 4 例打桩签名随 `render_scene(defer_present=...)` 更新）。


## 第十三轮 · 主界面「位姿得分」HUD（2026-12-14）

任务书要求把「当前位姿状态得分」做成常驻、实时、可追溯到具体几何的 HUD。四条评分维度全部
由 `sim/pose_probe.py` 从**画布同源的几何**实测，`sim/pose_score.py` 只做纯函数折算，UI 只订阅
快照渲染。本轮记录三条必须记住的判断。

### 1. 自碰撞按「几何相邻」判定，不按胶囊索引差（内核缺陷规避）

实测：演示臂在 q=0 时每个位姿都被内核判 `self_collision`，最小距离恒 `-125 mm = -(70+55)`，
命中对是胶囊 0 与胶囊 2。根因不是臂在碰自己，而是
`CollisionChecker::AddSelfCollision` 用 `|linkIndex 差| <= 1` 认定「相邻、跳过」，而 URDF 的
`link_2 / link_3` 原点都是 `[0,0,0]`（零长度连杆），于是共享关节端点的胶囊 0 与 2 索引差为 2、
不在豁免内，`segment-segment` 距离 0 再减两个半径就得到 `-(r_a + r_b)` 的深穿透。

处理（`sim/pose_probe.py::CollisionProbe._self_collision`）：

- 相邻性改判**几何**：两胶囊共享端点（距离 < 1e-6）= 关节连接，不计碰撞；其余按
  `segment_distance - r_a - r_b <= margin` 判；
- 胶囊集合仍由内核 `build_link_capsules()` 给出，包络与规划器一致，只替换相邻判定；
- 内核若仍报自碰撞而我们不采纳，**必须写进 `detail`**（「内核自碰撞判定未采纳：命中对在关节处
  共享端点（零长度连杆）」），并把 `mesh_index == -2` 的内核结论整体作废（`min_distance_mm`
  也不采纳），否则 `-125 mm` 会从后门回到 HUD。

不采纳范围严格限定在 `mesh_index == -2`（link-link）；涉及工件（-1）或障碍（>= 0）的内核
结论一律保留。300 个随机位姿扫掠验证没有矫枉过正：88/300 仍判碰撞，含工件命中与真实自碰撞
（如连杆 1 与连杆 4 折叠 -114.5 mm）。回归 `tests/test_t54_pose_score.py` 5 例。

### 2. HUD 垂直预算实测，不求和（第一版把第 3、4 行裁掉了）

第一版按 `46 + 4×20 + 10 = 136` 估高度，真机截图只剩「碰撞 / 标志点」两行。实测
（`_score_hud_metrics()` 导出 `get_item_pos / get_item_rect_size`）：头 36 px、每行 36 px、
**行距 43 px**、上下留白 8 px → 折叠态 **224 px**，展开正文 **422 px**（4 条证据 + 3 条告警 + 时间戳）。
现已改为：

- `studio_ui.SCORE_HUD_*` 常量 = 实测值（种子）；
- `_score_hud_height()` 以 `_measure_score_hud_content()` 的**上一帧真实矩形**为准，实测值粘住
  （下一帧测不到也不回退），没有实测时才用种子；
- 展开态高于画布时按 `image_h - 28` 封顶并允许卡片内滚动（`no_scrollbar=False`，内容装得下时
  DPG 不画滚动条）；画布高 < 224 px 时首屏给总分 + 前两条 + 滚动，这是「四分项常驻」在小画布上的
  唯一自洽解。
- 度量随报告导出（`report["hud"]`），t55 两例钉住「按实测增长」与「封顶 + 可滚动」。

### 3. 评分节拍落在 60 Hz 帧网格上：0.1 s 实测只有 9.1 Hz

评分只能发生在 `pump()` 的一帧，60 Hz 循环把节拍量化到 16.9 ms 整数倍：100 ms 请求被服务在
**第 6 帧**（101 ms）→ 实测 **9.1 Hz**；80 ms 落在**第 5 帧**（84 ms）→ 实测 **11.9 Hz**。
故 `_SCORE_MIN_INTERVAL_S = 0.08`。帧率与评分节拍不再靠算式推断，由
`run_studio()` 写进验收报告 `loop.frame_hz / loop.score_hz`（`frames` 计数）。

### 4. 卡片文字与按钮：字体与控件高度必须一致

「明细 / 定位」按钮初版 `height=20` 配 26 px 主体字：标签上下各被裁一半；`width=48` 再横向裁掉
两个 CJK 字。现改为绑定 caption 字体（22 px）+ `height=24` + 不设宽度（由标签定宽），并把四行
标签用表意空格补齐到同宽（`studio_ui.score_row_caption()`），否则「标志点」把进度条推右一格、
四条条看起来像四把不同的尺子；条宽 96 → 140（实测行内空档 82 px）。

### 验证

- 全量 **1761 passed / 8 skipped**（基线 1753 + 自碰撞 5 + 卡片实测 2 + 标签对齐 1）。
- 真机（`--studio --urdf configs/demo_arm.urdf`，默认桌面尺寸）：`位姿得分 70 C·警告`，
  碰撞 100（最小 50.0 mm、碰撞对 0）、标志点 100（240/240）、覆盖 0（1734 采样全超视场，
  与 3D 视口一致）、连贯 100（奇异值比 0.039）；告警仅 `coverage_low`，与画布相符。
- `loop` 实测：1280×720 / 1600×900 均 59 Hz 帧率、11.9–12.0 Hz 评分节拍。
- 证据截图 `results/pose_score_window.png`、`results/pose_score_hud.png`（卡片 1:1 裁剪）、
  报告 `results/pose_score_report.json`。

## 第十四轮（2026-12-15）：肘部视觉自碰撞不报 —— 评分碰撞项改用 URDF 视觉图元

### 现象与根因

- 截图位姿 `q = [0, 61.0, 70.1, 53.6, 0, 0]°`：画布上 `link_2` 肘部球/鼓与 `link_3` 前臂套筒
  明显互相穿透，HUD 碰撞项却显示 **100（碰撞 否，最小距离 50.0 mm）**。
- 根因 1：评分自碰撞走的是内核胶囊 + `configs/robot.json::link_radii_mm = [70,65,55,45,38,32,30]`
  （`TODO_CONFIRM` 占位值），与 URDF 视觉图元尺寸无关；该位姿胶囊间最小距离仍有 50 mm。
- 根因 2：胶囊按「共享端点即连接」跳过相邻连杆，肘部 `link_2 ↔ link_3` 本来就不会被检查。
- 根因 3：不能直接把视觉图元任意重叠都算碰撞——演示臂在关节处本就把球、套筒、轴套深埋在一起
  （q=0 时 44 对图元重叠，最深 105 mm）。

### 修复

- `sim/pose_probe.py` 新增 `VisualSelfCollisionModel`：对 URDF 视觉图元（sphere/cylinder/box）
  在连杆局部系按 10 mm 格距采样、随实时连杆帧变换，计算穿透深度（>0 在体内）。
- 规则：不共享关节枢轴的连杆不得互穿（>10 mm 容差即碰撞）；共享同一关节枢轴的连杆（按枢轴
  世界坐标分组，零长度连杆链自然并入）只允许在**关节嵌套球**内互穿——球的半径由该模型零位
  （q=0）时共享该枢轴各连杆已存在的最大互穿半径实测 + 10 mm 容差，不是写死的数字。
- `CollisionProbe.configure(..., urdf=...)` / `ScoreEngine.configure_scene(..., urdf=...)` 接入
  URDF；`studio_gui._configure_score_scene` 传 `self._urdf`，`_score_geometry_key` 纳入
  `id(self._urdf)` 以在加载/更换 URDF 后重建。有 URDF 视觉时以视觉判定为准（内核胶囊自碰撞
  结论未采纳并在 detail 说明）；无 URDF 或只有 mesh 视觉时退回原胶囊相邻判定，不静默清零。
- 命中以 `CollisionPair(self_collision=True, distance_mm=-深度)` 进入报告：最小距离变负、碰撞分 0、
  阻断并出 `collision_blocked` 告警（定位到「关节 3 ↔ 自碰撞」）。

### 验证（实测）

- 位姿 `[0, 61.0, 70.1, 53.6, 0, 0]°`（`INSPECT_STUDIO_Q` + `INSPECT_STUDIO_SCORE_JSON`）：
  碰撞分 **0**、`blocked=true`、最小距离 **-71.6 mm**、碰撞对 1（连杆 3 与连杆 4）、
  alert 含 `collision_blocked` + `total_blocked`；报告 `results/pose_score_collision_fix_report.json`。
- 零位 `[0]*6`：碰撞分 **100**、最小距离 50.0 mm、无碰撞告警、总分 70.0 与修复前一致。
- 模型直测点（`VisualSelfCollisionModel`）：q=0、J3=-45°、J2=61°、J4=53.6°、J5=60°、J1=90°、
  J6=90° 均 clean；J3≥约 20° 起 `link_2~link_3` 报穿透；J2=-90° 报 `base_link~link_2` 88 mm。
- 单次 measure ~10 ms（31 图元 / 55 717 采样点），仅挂在 12 Hz 评分节拍上；几何装配一次性建模型 ~10 ms。
  模型带“连杆帧未变”缓存（帧按 0.001 四舍五入），静止时 measure 0.0–0.1 ms，不拖累空闲帧率；
  实测静置 9 s：loop 58.0 Hz / score 11.8 Hz（基线 59.7 / 12.0），拖动时每个评分拍多 ~10 ms。
- `tests/test_t54_pose_score.py` 新增 5 例（截图位姿必报、关节嵌套不误报、大臂压基座、
  帧不匹配返回 None、探针优先视觉模型且阻断评分）→ t54 40 passed、t54+t55 61 passed；
  全量 **1766 passed / 8 skipped**（基线 1761 + 新增 5）。

## 第十五轮（2026-12-15）：碰撞部件红色高光增强，解除后自动取消

### 需求与设计

- 操作者要求：碰撞的部分在画布上用**红色高光**增强显示，碰撞解除后自动取消。
- 参考 MoveIt/RViz、RoboDk 等碰撞检查器的做法：发生实际穿透的连杆整体变红；本项目选择
  **覆盖壳体**而不是改材质 `base_color`——演示臂有用 `(0.03, ...)` 深色碳壳，乘法染色提不亮，
  而 Open3D `MaterialRecord` 也没有可用的自发光/透明开关。
- 触发只看实际穿透（`collided=True` 且存在 `distance_mm ≤ 0` 的碰撞对）；仅进入安全裕度
  警告区间（正距离）不染红，保证「红 = 穿透/阻断」。
- 自碰撞必须同时染红两根连杆：`CollisionPair` 新增 `other_link_index`（以及 `primitives`），
  `CollisionProbe.measure` 的视觉自碰撞与胶囊自碰撞分支一并写入，UI 不解析中文标签取索引。

### 实现

- `sim/urdf_visual.py::build_link_highlight_meshes`：复用 `build_link_meshes` 的同一套图元与连杆帧，
  取指定连杆的视觉图元，沿顶点法向膨胀 2 mm、涂 `(1.0, 0.16, 0.12)`，返回 `(urdf:name, geom, link_index)`。
- `sim/studio_gui.py`：
  - `_collision_highlight_links_from_report` 从碰撞报告收集连杆索引（无负距离对时退到最近一对）。
  - `_sync_collision_highlight` 挂在 `_apply_score_hud`（12 Hz 评分节拍）：目标集合变化才动场景；
    `_apply_collision_highlight` 以 `__collision_hl__:urdf:<link>:<part>` 加覆盖层，绑定进
    `_pose_bindings` 跟随连杆位姿增量（不每帧重建），并从 `_prop_boxes` 剔除（拾取/检查器不变）；
    跳过末端 `tool0` 夹爪（已被 Scanner 替代）。`_layer_group` / `_prop_label` 剥离前缀。
  - `_clear_collision_highlight` 删除场景几何、`_added_props`、`_prop_boxes` 与绑定；目标集合变空、
    换 URDF（`_load_urdf` 调 `_sync_collision_highlight(None)`）立即清理，并置 `_scene_dirty=True` 重绘。
  - `_populate_scene` 末尾重建高亮，场景重建（URDF/图层变化）不丢红壳；`report["collision_highlight"]`
    导出状态供验收。

### 验证（实测）

- 截图位姿 `q = [0, 61.0, 70.1, 53.6, 0, 0]°`（`INSPECT_STUDIO_Q`）：
  `collision_highlight = {active: true, link_indices: [2, 3], link_names: [link_2, link_3], meshes: 11}`，
  碰撞 0 / blocked；截图 `results/pose_score_hl.png` 中上臂与前臂整体呈红色高光，
  报告 `results/pose_score_hl_report.json`。
- 零位 `[0]*6`：`collision_highlight.active=false, meshes=0`，碰撞 100、总分 70.0 与修复前一致；
  截图 `results/pose_score_hl_q0.png` 中连杆为原色（黄/钢/深灰），报告 `results/pose_score_hl_q0_report.json`。
- 性能：截图位姿静置 12 s 实测 loop **58.5 Hz** / score **11.8 Hz**（高亮前基线 58.0 / 11.8），
  红色壳体跟随位姿，不触发逐帧几何重建。
- 测试：`tests/test_t54_pose_score.py` 新增 1 例（高亮壳体覆盖双连杆、红色、向外膨胀）；
  新文件 `tests/test_t56_collision_highlight.py` 7 例（双连杆染红与绑定、清除清干净并请求重绘、
  警告距离不染红、臂-工件只染臂侧且跳过 tool0、随位姿增量移动、换 URDF 立即清、图层/标签映射）。
  评分相关 69 passed（t54 41 + t55 21 + t56 7）；全量 **1774 passed / 8 skipped**（基线 1766 + 8）。

## 第十六轮（2026-12-15）：全库缺陷排查与修复

### 修掉的缺陷（均配回归测试 `tests/test_t57_codebase_bugfix.py` 15 例）

1. **`sim/studio_gui.py::_build_ui` 裸 `add_font`（NameError 被 `except Exception: pass` 吞掉）**：
   `studio_mono_font` 与 `studio_cjk_font_display` 永远注册失败 → 总分不用 display 字号、
   数值不用等宽字体。改为 `dpg.add_font(...)`；新增符号表扫描测试，任何 sim 模块出现未定义全局名即失败。
2. **`sim/robot_kinematics.py::rotation_error` 的 π 分支**：相对旋转恰为 180° 时返回
   `sqrt(diag+1)*π`（非单位轴，误差达 2.3 rad），改为 `(R+I)/2` 取最大对角轴并用非对角元定符号、
   归一化后乘 π；`R @ exp(e) ≈ T` 往返误差 ~1e-15。
3. **评分历史把「未测」画成 0 分红**：`ScoreHistory.put` 缺省维度填 `0.0`，`ScoreEngine.observe`
   也把 `available=False` 的维度（score=0）写进历史 → `sim/score_heatmap.py` 把未测维度画成
   error 红、`blocked` 判据（`collision<=0`）在 collision 不可用时误判阻断、`describe()` 对 None 报错。
   现在缺失/不可用维度存 `None`，热力条画 muted 灰（与文档「no data 不得像 bad score」一致），
   `blocked` 仅在显式数值 ≤0 时成立，`describe()` 只在有值维度里取最差。
4. **`sim/pose_probe.py::_series_metrics` 加速度索引错位**：`speeds` 与 `times` 索引差一位且用
   `times[i+1]-times[i-1]`（把相邻段中点间隔算成 2 倍）；改为按段记录 `(speed, midpoint)`，
   加速度 = 相邻段速度差 / 中点时间差；无时间戳时诚实返回 0。示例：不等间隔序列旧值 4.167，
   新值 8.333 °/s²。
5. **`sim/preview_transform.py::apply_zoom_pan` 源/目标尺寸不等**：放大分支用目标尺寸算 crop 框去裁
   源图、缩小分支按目标尺寸重采样源图 → 半尺寸预览缓冲时裁错区域/拉伸。改为先把源等比贴合到
   画布尺寸再做缩放平移（identity 分支行为不变）。
6. **`sim/viewpoint_sampling.py::look_at_poses` 光学轴反向**：`pose[:3,2] = forward` 使局部 -Z
   指向远离中心（与 docstring 及 `sensor_views` 的 local -Z 约定相反，目标点 depth<0）。
   改为 `z_axis = direction`、`right = cross(ref, z_axis)`、`true_up = cross(z_axis, right)`；
   同步修正 `tests/test_t26` 断言并加 depth=+radius 校验。
7. **`sim/pose_probe.py::CollisionProbe.measure` 的 `link_source` 判据**：原为
   `"urdf" if sensor_offset_mm else "link_frames"`（与胶囊来源无关，带传感器偏置就误报 urdf）；
   胶囊恒由传入连杆帧构建，统一报 `"link_frames"`。
8. **评分配置卫生**：`DEFAULT_CONFIG["collision"]["margin_scale"]` 是死键（从未被读取）→ 删除；
   `ScoreConfig.problems()` 补 `coverage.warn_ratio`、`max_overlap_ratio`、`overlap_penalty`、
   `limit_warn_fraction` 的范围校验；`score_coverage` 的 `dominant` 只从正计数桶里挑；
   `score_continuity` 的 tone 阈值 65 改为 `_tone_for` 默认 70，与 `studio_ui.score_tone` 一致。

### 核实后判定「非缺陷」未改

- `scan_coverage.py` 未知 reason 归 `"quality"`：内核 reason 已全量覆盖（`REASON_CODES`），
  `CoverageReport.buckets` 文档即五桶，属防御性默认，不改。
- `hand_eye._rotvec` 的 `sin_half < 1e-9` 分支是 θ≈0 的极限（θ=π 时 sin_half=1 走正常分支）。
- `studio_gui._collision_highlight_links_from_report` 在 `collided=True` 但无负距离对时退到最近一对：
  与 `collided` 语义一致（内核判撞必有负距离/阻断），保留。

### 验证

- 新文件 `tests/test_t57_codebase_bugfix.py` 15 例全过；受影响 6 个测试文件 117 passed；
  全量 **1789 passed / 8 skipped**（45.06 s，基线 1774 + 15）。

## 第十七轮（2026-12-15）：底部预览停靠条改为可勾选多路并排（界面升级）

### 需求
- 四类预览（Tracker 左目 / Tracker 右目 / Scanner 相机 / Scanner 视场点云）由标签页（一次只显示一路）
  改为可勾选（checkable）形式，任意组合 1–4 路同时打开；整体观感更贴近工业级仿真软件。

### 设计
- **停靠条头部 `preview_dock_bar`**：标题「传感器预览」+ 四个 `dpg.checkbox`（tag `view_toggle_<name>`，
  回调 `_on_dock_view_toggle` 走 `view` action）+ 摘要 `preview_dock_summary`（`N/4 路` / `未开启`）
  + 「全开 / 收起」两枚 52 px 按钮（`views:all` / `views:none`）。
- **并排面板**：`preview_row` 横向组内每路一个 `view_panel_<name>` 子窗（`show=False` 起步，由
  `_arrange_previews` 控制）；面板内保留原 `bar_<name>`（标题 + 模式 combo + 复位/聚焦/关闭三按钮）、
  `img_<name>`、`hud_<name>`。任选 1–4 路都以等宽列并排显示，取消勾选即隐藏该列。
- **纯布局函数 `studio_layout.multiview_dock_geometry(available_w, count, *, max_h=380,
  header_h=44, panel_chrome_h=130, gap=GAP) -> (panel_w, image_w, image_h, dock_h)`**：
  列宽均分可用宽度；高度预算与单路时代一致（`PREVIEW_ASPECT` 画面 + 头部 + 面板 chrome），
  因此开 1 路或 4 路都不会加高停靠条、不会挤压 3D 画布；列窄于高度预算时画面按比例缩小并居中。
- **`_arrange_previews` 重写**：可用宽度扣除窗口与停靠子窗的双内边距
  （`client_w - 2*WINDOW_PAD - 2*WINDOW_PAD_X`，修复 4 路时第 4 列右缘被裁）；预算上限
  `_MAX_PREVIEW_DOCK_H = 380`；同步 `view_toggle_<name>` / `chk_<name>` / `menu_view_<name>` 与摘要；
  每路 `_preview_origins`（回退原点按列中心计算）；`_preview_at` 对每个可见面板命中，全部测不到时回退
  `_preview_window_at`。
- **状态同步**：`_pump_window_state` 改读 `view_panel_<name>` 的 `show`（原 `tab_view_*`），关闭时同步
  置 False 三处入口；`_apply(kind="view")` 同步 `view_toggle_<name>`。
- **工业级观感**：停靠条表面主题 `studio_theme_dock`（`ChildBg / Border / WindowPadding` 规格，
  替代旧 `studio_theme_dock_tabs` 的 Tab 色）；面板工具栏用紧凑题名 `_PREVIEW_SHORT_TITLES`
  （左目 / 右目 / 相机 / 视场点云，完整名保留在头部 checkbox 与题名 tooltip 上，避免 4 列时把“×”
  挤出面板）、caption 字体、模式 combo 宽 84、三个按钮宽 30、HUD `wrap` 封顶 360（宽列也稳定两行）；
  `DOCK_HEADER_H = 44`、`DOCK_PANEL_CHROME_H = 130`（合计 `DOCK_TAB_CHROME_H = 174`），保证两行 HUD 完整；
  默认字体/配色沿用设计令牌。
- **清理**：删除不再使用的 `studio_layout.tabbed_dock_geometry` 与 `studio_gui._initial_preview_dock_height`；
  `docked_preview_geometry` 保留（仍有调用与测试）。

### 验证
- 测试更新：`test_t15_preview_zoom_pan.py`（录制 dpg 支持 `add_checkbox`）、`test_t17_studio_layout.py`
  （`view_toggle_*`/`view_panel_*` 同步、多面板命中）、`test_t28_preview_dock.py`
  （`test_multiview_geometry_splits_the_row_and_keeps_one_height_budget`、
  `test_arrange_materialises_every_checked_feed_in_one_row`、
  `test_any_checkbox_subset_is_shown_and_unchecked_panels_stay_hidden`、关闭一路保留其余）、
  `test_t39_ui_refinement.py`（dock 表面主题）。
- 全量 **1791 passed / 8 skipped**（44.16 s，基线 1789 + 2）。
- 真机截图（PrintWindow，`--views` 全开）：`results/ui_window_4.png` —— 头部
  「传感器预览 ☑ Tracker · 左目 ☑ Tracker · 右目 ☑ Scanner · 相机 ☑ Scanner · 视场点云 4/4 路 全开 收起」，
  下方四列并排，每列题名/模式 combo / ← ⊕ × 三按钮与两行 HUD 完整，第 4 列不再被窗口右缘裁切；
  两路组合 `results/ui_window_2.png`（Tracker 左目 + Scanner 视场点云，头部 2/4 路、两列加宽、HUD 两行完整）。

## 第十八轮（2026-12-16）：左侧对象树层级与工业级观感升级

### 需求
- 左侧对象树层次感差、不直观：组标题与子项样式相同，`整组可见` 与子项混排，长期只看到一两行。

### 设计
- **分组标题行**（`tree_group_row_<g>`）：`▼/▽` 折叠箭头（`tree_expand_<g>`，主题
  `studio_theme_tree_chevron`，悬浮才显底）+ 无标签复选框 `tree_group_<g>` + 子系统色徽标 +
  可选中标题 `tree_sel_<g>`（`机械臂 · 3`，根节点由此也能选中高亮）。
- **子项行**（`tree_row_<node>`）：10 px 缩进 + 盒绘引导线 `├─` / `└─`（末项，`text_muted` 色）+
  复选框 `tree_chk_<node>` + 按子系统着色徽标（`studio_ui.TREE_TONES`：臂=青绿、场景=蓝、
  工件=琥珀、标志点/站点=黄、路径=绿、网格=灰）+ `tree_sel_<node>` 名称选中带（caption 字号，
  弱于组标题 body 字号形成两层层级）。
- **紧凑题名 `_tree_primary_label`**：中文主标题上树（`基座 / base_link`→`基座`、`机械臂 (Robot Arm)`→`机械臂`），
  英文释义保留在 tooltip 与右侧属性检查器；`关节连杆 (6 轴)` 这类非译名的括号注记保留。
- **紧凑头部**：标题行加统计 `6 组 · 14 项`（`tree_summary`）；「＋ 导入工件」「全部显示」并排
  （caption 字号、带 tooltip）；工件读数改题注字号；原来头部占掉大半面板。
- **树体独立滚动**：`tree_panel` 改 `no_scrollbar=True` 固定头部，内嵌 `tree_body` 子窗按
  `_TREE_BODY_HEADER_H = 160` 显式计算高度（`_apply_geometry` 随窗口尺寸刷新）——
  负高度填充会让树体越过面板且无滚动条，低层分组完全不可达；现滚动条可见、wheel 可滚。
- 新增令牌（`studio_ui`）：`TREE_CHEVRON_OPEN/CLOSED`（msyh 无 U+25B6/U+25B8，闭合态用 `▽`）、
  `TREE_BRANCH/TREE_BRANCH_LAST`、`TREE_INDENT`、`TREE_GLYPHS`、`TREE_TONES`，全部过字体覆盖守卫。

### 验证
- 测试：`tests/test_t17_studio_layout.py` 新增 4 例（组标题可选中且带计数、折叠/展开不丢状态、
  引导线/色调/树体/箭头主题、`_tree_primary_label` 保留注记）；`tests/test_t39_ui_refinement.py`
  扩展字形守卫覆盖 `TREE_GLYPHS`，新增 1 例（每个图层都有徽标与合法色调）。
- 全量 **1796 passed / 8 skipped**（82.14 s，基线 1791 + 5）。
- 真机截图：`results/ui_window_4.png`、`results/ui_tree_panel.png` —— 头部「场景对象 6 组 · 14 项」
  与并排按钮，分组行（▼ ☑ ◆ 机械臂 · 3）与缩进子行（├─ ☑ ◆ 基座 / 关节连杆 (6 轴) / └─ 末端工具），
  树体右侧滚动条可见，层级一眼可辨。

## 第十九轮（2026-12-16）：对象树工业级层级重做（色带分组 / 右置眼列 / 筛选 / 全展开）

### 需求
- 第十八轮后用户仍反馈「左侧对象树层次感还是很差，不够直观清晰」。复盘真机截图发现根因不在
  引导线而在**行权重**：可见性复选框用 body 字号（26 px）画成 ~32 px 大方块横在每行中部，
  组标题与子项同底色同权重，行距被大复选框撑到 ~40 px，一屏只容一两行，层级被压平。

### 设计（对照 RoboDK / Process Simulate 的对象树惯例）
- **子系统色带分组头**：每组一条独立着色的横带（`tree_band_<g>` 子窗，主题
  `studio_theme_tree_band_<g>`，`studio_ui.tree_band_tint(tone)` = 0.84·panel_alt + 0.16·子系统色），
  带内 body 字号名称 + 成员数、`▼/▽` 折叠箭头（ resting 全透明、悬浮才显底）、子系统徽标、
  右端整组眼开关。色带是比字重更强的分组线索，六组六色一眼可分。
- **右置紧凑眼列**：可见性改为 caption 字号 + 1 px 框的小方框（主题 `studio_theme_tree_eye`，
  CheckMark=accent），统一钉在每行右缘（工业软件惯例），不再 squat 在行中部。
  名称选中带宽度由 `studio_ui.tree_name_width(inner)` 统一计算，组带与子行共用同一宽度，
  保证所有眼开关落在同一右列、所有名称在同一 x 结束。
- **子行降阶收紧**：caption 字号、`TREE_ROW_GAP=2` 的 28 px 行距（原 ~40 px）；缩进
  `TREE_INDENT=6` + 固定宽引导标签 `TREE_ELBOW_W=22`（`studio_theme_tree_elbow`，居中）使引导列
  恰好悬在折叠箭头列正下方（`TREE_INDENT + TREE_ELBOW_W == TREE_CHEVRON_W`）。
- **隐藏对象退隐**：`_tree_row_theme` 选中优先、整组/单行全隐藏时换 `studio_theme_tree_hidden`
  （muted 文字 + 中性 hover），徽标同步改 muted 色；`_sync_tree_checks` 按状态签名缓存避免每帧重绑。
- ** live 筛选 + 全展开/收起**：头部新增 `tree_filter` 输入（按名称/图层/节点 id 子串匹配，
  命中分组自动展开、计数改 `匹配 n / total`），`btn_tree_expand_all` / `btn_tree_collapse_all`
  一键触达全部分组；清空筛选恢复行集合与操作者原有折叠状态。
- 头部高度常量 `_TREE_BODY_HEADER_H` 160→192（多一行筛选行）；`_apply_geometry` 同步刷新
  色带宽、名称宽、筛选框宽，任意面板宽度下眼列不错位。

### 验证
- 测试：t17 新增 5 例（色带/眼列/名称宽一致、筛选隐藏非命中并自动展开、清空恢复折叠、
  全展开/收起触达每组、隐藏退隐但选中优先）+ 扩展结构断言；t39 新增 1 例（色带微染且子系统可分、
  名称宽纯函数）；t15 期望回调表加入筛选/全展开/收起。
- 全量 **1802 passed / 8 skipped**（41.21 s，基线 1796 + 6）。
- 真机截图：`results/ui_window_4.png`、`results/ui_tree_panel.png` —— 青绿色带「机械臂 · 3」
  带右端眼开关，缩进子行（├─ ◆ 基座 / 关节连杆 (6 轴) / └─ 末端工具）caption 收紧、眼列右对齐，
  下一组蓝色带露边，层级一眼可辨。

## 第二十轮（2026-12-16）：执行效率全面审查（GPU 现状核实 + 预览/遮挡算法加速）

### 需求
- 全面审查并改进软件执行效率，使用 GPU 加速，提高渲染、算法等性能。

### 现状核实（实测，不猜测）
- **3D 渲染已是 GPU**：Open3D 0.20.0 `rendering.OffscreenRenderer` 使用 Filament + **Vulkan**，
  日志确认物理设备 **NVIDIA GeForce RTX 4070 Ti SUPER**（驱动 610.88，feature level 3）；主视图
  与 Tracker/Scanner 预览的 RGB 渲染都走这块 GPU，无需额外改动。
- **Open3D 0.20.0 无 CUDA**：`o3d.core.cuda.device_count() == 0`；GPU 深度读回在该驱动上不可用
  （`render_to_depth_image(False)` 全 1.0，`True` 为负数/NaN 垃圾值），所以预览深度缓冲不能靠
  Filament 回读，仍由几何解析计算；解析路径改用 Open3D 内置多线程 **Embree 光线投射**
  （`o3d.t.geometry.RaycastingScene`，编译 C++，非 GPU 但比 Python/NumPy 快 1~2 个数量级）。
- **原生 CUDA 内核保持 fail-closed**：`inspect_core` 安装构建为 `cuda=OFF`（`CudaBackend.available()==False`、
  `stage_cuda_available()==False`），`--backend cuda` 按设计返回 `BACKEND_MISMATCH`；现有 t05/t13/
  stage_kernels 测试正是锁定该行为，且 CUDA 原语核未接入任何业务路径，因此不重编 `USE_CUDA=ON`，
  文档如实注明加速范围为「渲染 GPU + 深度/遮挡 CPU 多线程光线投射 + NumPy 向量化」。
- **规划主链路已足够快**：CLI 全流程 wall 1.13 s（cProfile 0.79 s 中 open3d import 0.42 s、
  `write_image` 0.28 s；规划器 `fk_capsule` 0.5 ms、碰撞 2.7 ms），无需改动。

### 实现（每项都用参考实现做了逐像素/逐位对拍）
| 热点 | 改前 | 改后 | 一致性 |
| --- | --- | --- | --- |
| `camera_sim.depth_from_geometry` 640×400 / 2748 三角 | 111.8–118 ms | 7.3 ms（30 marker 8.1 ms） | 有效像素 34551 完全相同，最大深度差 0.00043 mm |
| `scan_coverage.rasterise_depth` 240×160 / 2748 三角 | 100.2 ms | 1.6 ms | 有效像素 31680 完全相同，最大深度差 0.0085 mm |
| `sensor_views.scanner_pointcloud` 2748 三角 | 20.7–21.3 ms | 0.22 ms | 点/颜色逐位相同（批量化 RNG 保持 C-order 流） |
| `sensor_views.render_pointcloud_image` 3000 点 | 387–391 ms | 6.0 ms | 图像逐像素相同（含短颜色表回退灰） |
| `camera_sim.depth_colormap` 640×400 | 21.4–21.9 ms | 5.8 ms | 16 384 项 uint8 LUT，单通道误差 ≤1 码，无效像素完全相同 |
| 预览下采样 1440×900→640×400 | 10.7 ms（LANCZOS） | 4.3 ms（BOX） | 仅预览缩放；`_texture_data`/`lens_effects` 已测得融合反而更慢，保持原样 |
| `_rotate_surface_points` 4702 顶点 | 3.73 ms | 0.23 ms | 仍返回 `list[list[float]]` |

- `depth_from_geometry` / `rasterise_depth` 保留原 NumPy 边函数光栅器作为**精确回退**：
  缺少 raycasting、或几何触及近裁剪面（传感器局部 z ≤ 1 mm）时自动走旧实现；场景按几何哈希缓存，
  单次构建 ~1.7 ms，后续仅光线求交。
- `scanner_pointcloud` 同时修复 ndarray 顶点/三角直接传入会因 `or []` 抛
  「truth value ambiguous」的问题。
- 面板/视口缓存更新不动：`_texture_data` 仍用暂存缓冲 + `copyto` + 原地乘，`lens_effects` 仍用
  原地 float32 运算（两者此前已优化，本轮实测融合方案无收益）。
- 扫描覆盖快速层 `evaluate_coverage` 内核逐点判定循环仍是主要成本（~13 ms/帧，GUI 已按 40 ms 节流），
  refined 层现在只比 fast 多 ~2 ms（原 ~100 ms 遮挡栅格化）。

### 验证
- 新增 `tests/test_t40_perf_acceleration.py`（8 例）：LUT 色图对照逐 stop 参考（≤1 码 + 端点/无效像素）、
  raycast 深度 vs NumPy 光栅器 + 强制回退、点云采样逐位对照旧 RNG 逐三角循环（含越界三角跳过 + ndarray 输入）、
  点云预览逐像素对照旧循环 + 短颜色表回退、`rasterise_depth` raycast/回退对照、近裁剪面回退、
  `_rotate_surface_points` 类型与数值、预览下采样 FILTER 源码约束。
- 定向回归 t07/t08/t11/t19/t25/t29/t37/t39 + t40：**143 passed**。
- 全量 **1810 passed / 8 skipped**（42.62 s，基线 1802 + 8）。
- 真机截图：`results/ui_window_4.png` —— Studio 正常启动，Tracker 左右目预览、状态栏与 4 路预览坞渲染正常。
- 基准脚本（gitignored）：`results/_perf_check_round20.py`、`results/_perf_check_depth.py`、
  `results/_perf_micro.py`、`results/_perf_depth_gpu_probe.py`、`results/_perf_cli_timing.py`。

## 第二十一轮（2026-12-16）：启用 CUDA 构建并修复构建链问题

### 需求
- 构建请将 CUDA 启用，并修复构建遇到的问题。

### 构建链问题与修复（实测）
| 问题 | 根因 | 修复 |
| --- | --- | --- |
| CMake 检测 CUDA 失败 | 机器级环境变量 `CMAKE_CUDA_COMPILER` 指向未安装的 CUDA v12.5 `nvcc.exe`（实际仅装 v12.8） | `CMakeLists.txt` 配置前丢弃不存在的 env/cache 编译路径，再按 `CUDA_PATH/bin/nvcc.exe` 兜底；`scripts/build_core.sh` 同步清理失效 env |
| 既有 `build/skbuild` 无法复用 | 缓存由 VS 18 2026 + workbuddy Python 3.13.12 生成，与当前 MSVC 14.44 / VS2022 环境不一致 | 旧树改名 `build/skbuild_cpu_backup`，用 `.venv/Scripts/python.exe -m cmake -G "Visual Studio 17 2022" -A x64 -DUSE_CUDA=ON` 重建规范树；脚本按缓存 `CMAKE_GENERATOR_INSTANCE` 推导 `vcvars64.bat` |
| 构建脚本选错解释器 | 直接调用 PATH 中的 `python`（C:\Python314），与 `.venv` 不一致 | `build_core.sh` 优先 `<repo>/.venv/Scripts/python.exe`（可用 `INSPECT_STUDIO_PYTHON` 覆盖）执行 cmake 与 site-packages 同步 |
| `import inspect_core` 报 DLL load failed | CUDA 版 `.pyd` 动态依赖 `cudart64_12.dll`；Python 3.8+ 不再从 `PATH` 解析扩展依赖，且许可证台账禁止把 cudart 打进 wheel | `inspect_studio/__init__.py` 启动时将 `CUDA_PATH`、`CUDA_PATH_V*` 及默认 CUDA 根目录下的 `bin` 通过 `os.add_dll_directory` 注册（句柄保活、幂等）；`tests/conftest.py` 与内联子进程探针先 `import inspect_studio` |
| 工作台运行中覆盖 `.pyd` 失败（Device or resource busy） | Windows 允许重命名已映射的 DLL 但不允许覆盖写 | `build_core.sh` 同步失败时把旧 `.pyd` 改名移开再写入新文件，新进程立即使用新构建 |

### 启用方式
- `CMakeLists.txt`：`option(USE_CUDA ... ON)` 默认开启；无 nvcc 时打印 WARNING 并以 `INSPECT_USE_CUDA=0` 编译 CPU 回退（`-DUSE_CUDA=OFF` 可显式强制）。CUDA 路径保持动态 `CUDA::cudart` + `INSPECT_USE_CUDA=1` + `INSPECT_SEMANTIC_CUDA=0`（语义 StageKind 内核继续 fail-closed）。
- 重建结果：`.venv/Lib/site-packages/inspect_core.cp313-win_amd64.pyd` 报告
  `inspect_core 0.1.0 | cxxstd=17 | cuda=ON | stage=T04-2c`，`CudaBackend.available()==True`、
  `kernel_registered()==True`、`stage_cuda_available()==False`。
- 旧 CPU-only 树保留在 gitignored 的 `build/skbuild_cpu_backup/`。

### 测试适配与新增
- `tests/test_t05_cli.py`：`--backend cuda` 在两种构建下都因语义 stage 缺失返回 `BACKEND_MISMATCH`，断言改为按实际构建检查 `cuda=ON/OFF` 与 `semantic_stage_available is False`。
- `tests/test_t05_config_resolution.py`：3 个内联子进程探针在 `import inspect_core` 前 `import inspect_studio` 注册 DLL 目录。
- 新增 `tests/test_t58_cuda_build_enablement.py`（5 例）：CMake 默认 ON + CPU 回退 + 动态 cudart、失效 `CMAKE_CUDA_COMPILER` 清理、构建脚本 venv/cache-vcvars 约束、`CUDA_PATH` 候选与幂等注册、CUDA 构建原语内核可用而语义 stage 仍 fail-closed。
- `tests/test_t13_cuda_parity.py` 在真实 RTX 4070 Ti SUPER 上 9/9 通过（此前 6 例 skip：三 kernel parity、阈值等值、空数组、+inf 阈值、10 万点、verify 3/3）。
- 全量 **1821 passed / 2 skipped**（82.55 s，基线 1810 + 6 CUDA 实跑 + 5 新增）；剩余 2 skip 为语义 CUDA stage 占位与既有环境性跳过。
- 额外验证：带失效 `CMAKE_CUDA_COMPILER=v12.5` 环境重复 configure 成功且日志出现 `ignoring stale CMAKE_CUDA_COMPILER env`；工作台占用旧 `.pyd` 时 `build_core.sh` 走改名路径同步成功。

### 补充（启动脚本探针修复）
- `启动InspectStudio.bat` 的 `:probe` 子过程直接 `import inspect_core`，未注册 CUDA runtime 目录，导致 `.venv` 被误判为不可用（`No usable Python environment found`）。探针在导入前按 `CUDA_PATH`/`CUDA_PATH_V*` 调用 `os.add_dll_directory`（句柄保存在 `dll` 列表内），`启动InspectStudio.bat check` 恢复通过；`test_t58_cuda_build_enablement.py` 增加探针顺序回归断言。

## 第二十二轮（2026-12-16）：UI/UX 工业级设计整改

### 需求
- 按 8 节整改建议重构整体布局、工具栏、场景树、3D 浮层、右侧面板、预览坞、状态栏与视觉令牌。

### 实现
- **布局**：`studio_layout.py` 宽屏固定左树 260–280 / 右面板 300–320 / 预览坞 `_MIN_PREVIEW_DOCK_H=220`、`_MAX_PREVIEW_DOCK_H=260`，中间视口吸收余量；全局 `WindowRounding 0 / FrameRounding 2 / ChildRounding 2 / TabRounding 0` 与 1px 边框。
- **工具栏**：仅保留全局组并用 3 条竖线分隔——文件（导入工件）、视图（等轴/顶视/正视，零参闭包回调）、仿真控制（上一站/播放/下一站，与视口胶囊同步禁用态和 `‖ 暂停` 文案）、辅助（标志点编号/日志/帮助）；`btn_tb_replan`、`btn_tb_capture` 从工具栏移除。
- **左侧场景树**：分组行改 2px 主色竖条（`tree_band_bar_*` + `studio_theme_tree_bar`），不再整行高饱和填充；底部 `tree_footer` 固定 44px 显示“选中：未选择”与弱化格式标签；`tree_workpiece_hint` 导入脉冲提示随 `part_path` 显隐。
- **3D 浮层**：空状态卡缩为紧凑可拖拽卡片（`_empty_card_offset/_empty_drag/_empty_card_at`，限位在画面内，拖拽不触发相机旋转）；得分 HUD 值列使用等宽字体，玻璃卡 rgba(20,24,28,217)。
- **右侧面板**：规划页①仅保留“当前选中对象”信息卡+可见性开关（`chk_inspector_visible`，`_on_inspector_visibility_toggle`），删除 `obj_chk_*` 与重复导入按钮；表单标签列固定 110px（300 面板→110/120，320→110/140）；标签栏 `draw_selected_overline=True`；关节示教行 J1–J6 固定标签 + 滑块 + `kin_value_*` 可编辑数值框（±0.5 步进、`%.1f°`），隐藏旧 `kin_angle_*` 读超因兼容保留；底部固定“开始规划   [F5]”40px 主按钮，上方绿色 `plan_sync_dot`/`plan_bar_state` 状态灯。
- **预览坞**：顶部勾选改为短标题（左目/右目/相机/视场点云）；每路标题栏新增加载灯 `lamp_*`（● 同步 / ○ 离线）与工具图标；无帧时显示居中弱化 `empty_hint_*`；HUD 与汇总使用等宽字体。
- **状态栏**：六个独立胶囊（规划/覆盖率/档位/站点/参数/可扫面）各带语义色圆点与独立数值，窄屏隐藏档位/可扫面；旧 `status_dot`/`studio_status` 保留隐藏以兼容既有契约；右侧提示弱化。
- **令牌**：`studio_ui.PALETTE` 对齐 #0B0E11/#15191E/#1E242B/#2B323B/#2ECC71/#F5A623/#E74C3C/#2F81F7；`TREE_INDENT=16`、`TREE_ICON_W=22`。

### 测试
- 新增 `tests/test_t59_ui_redesign.py`（21 例）：令牌色值、三栏宽度区间与预览坞高度、工具栏分组与播放同步、场景树底栏/脉冲/竖条、去重后的规划页与可见性开关、110px 表单网格、关节数值框与同步、固定主按钮、六个状态胶囊数值/配色、预览加载灯与空提示、空状态卡拖拽与得分等宽。
- 全量 pytest：`1843 passed, 2 skipped`（含 Windows 临时文件 `os.replace` 一次偶发 PermissionError，单测复跑通过）。

## 第二十三轮（2026-12-16）：工业零件测试样本库（tests/data）

### 需求
- 下载几类典型结构光三维测量工件（电池壳、车门、结构件等，STEP/IGS/STL 等格式）放进 `tests/data`，
  供几何导入与后续扫描/规划测试使用。

### 结果：11 个零件 / 27 个文件，共约 7.8 MB，单位统一 mm
- **自建代表性扫描工件（Apache-2.0，原创）** — 由 `scripts/generate_sample_parts.py`（OCP 直接构造，
  约 3 秒可重建）生成 STEP(AP214) + IGES(MM) + 二进制 STL：
  - `battery_tray` 640×490×97：4 mm 薄壁开口托盘、法兰 16×Ø9 螺栓孔、2 纵 3 横加强筋、端壁走线口、4 凸台盲孔；
  - `car_door_inner_panel` 920×540×16：2.5 mm 冲压板、玻璃窗口+凸起窗框、扬声器凸台+4 螺钉孔、检修口围边、
    2 铰链板 + 1 锁扣板、4 条压筋、线束/排水孔；
  - `structural_bracket` 230×170×78：底板 4×Ø11 + 2 腰形减重槽、Ø96 塔柱+顶盖、Ø28 通孔/Ø46 沉孔、4×Ø8 端盖孔、3 加强筋；
  - `flange_housing` Ø184×100：法兰 6×Ø11 螺栓圆、阶梯孔系（Ø72/Ø60/Ø80）、径向油口 Ø10+Ø18；另导出 `.obj`/`.ply`。
- **开放许可下载件（保留出处/署名/许可证，逐文件 sha256 入 manifest）**：
  - `battery_case_tab5.step`（CC BY 4.0，Mozgi512/Clientre5）—— 128×80×21 注塑电池壳；
  - `shock_tower_front.stp`（MIT，NVIDIA-Omniverse/RC-Car-CAD）—— 拓扑优化前减振塔；
  - `servo_futaba_s3003.iges`（MIT，同上）—— 真实 IGES 多曲面装配体，覆盖 `.iges` 路径；
  - `gantry_plate.step/.stl`（CC BY-SA 4.0，FreeCAD/FreeCAD-library，含 OpenBuilds 设计）；
  - `t8_housing_bracket.step/.stl`、`bearing_608zz.step/.stl`（CC BY 3.0，FreeCAD-library）；
  - `fanuc_crx10ia_{base_link,link_1,link_2,link_3}_mm.stl`（BSD-3，ros-industrial/fanuc；上游米制已 ×1000 转 mm）。
- **清单与文档**：`tests/data/manifest.json`（schema 1；逐文件 sha256/bytes/顶点/三角面/包围盒 + 来源/许可证/署名/
  source URL）、`tests/data/README.md`（分类表 + 重建/校验命令）、`docs/许可证审查记录.md` §九（下载件登记）。
- **回归测试**：新增 `tests/test_t60_industrial_parts_dataset.py`（15 例，9.2 s）—— manifest 与磁盘文件一一对应
  且校验和一致、无重复内容；全部 27 个文件经 `SceneBuilder.load_mesh` 读回并复现记录的毫米级包围盒
  （防米/微米单位错位）；来源/许可证/署名字段齐全；自建件具备 STEP+IGES+STL 三件套；README 覆盖每个零件与文件。

### 验证
- 全量 pytest：**1858 passed / 2 skipped**（95.73 s；基线 1843 + 15）。
- 真机/离屏渲染预览：`results/industrial_parts_generated.png`（4 个自建件）、
  `results/industrial_parts_downloaded.png`（电池壳/减振塔/龙门板/舵机 IGES）外形正确。

## 第二十四轮（2026-12-16）：规划结果导出 / 重新导入复现 / 回放视频 / 自动导出

### 需求
- 软件能导出路径规划结果，并重新导入复现；可生成路径规划结果视频并播放；每次路径规划执行后自动导出结果。

### 实现
- **便携结果包 `plan_bundle.py`**：`plan_bundle.json` 自包含 `payload`（场景数据集、轨迹、覆盖率、站点帧、时间轴、闸门、参数）、可选 `report`、`digest`（SHA-256 规范化摘要）、`trajectory_digest`/`timeline_digest`。`export_plan_bundle`/`load_plan_bundle` 校验 kind/schema/digest/必填字段；`reproduce_plan_bundle` 校验时间轴 `frame_count`、站点帧/关节角/轨迹站数一致、内嵌报告轨迹摘要一致。写文件不加入时间戳/PID/路径，重复导出字节一致。
- **自动导出**：`default_export_root()` 默认 `<repo>/results/plans`，可用 `INSPECT_STUDIO_EXPORT_DIR` 覆盖；`auto_export_plan` 按 bundle 摘要前 16 位建目录 `plan_<digest16>`，写 `plan_bundle.json` + `trajectory.json` + `coverage.json` + `summary.md`。CLI `run` 每次规划完成（含不可行诊断）自动导出；`--out` 目录额外写入 `plan_bundle.json`；Studio 每次 F5 重规划应用（`_apply_committed_replan`）及导出按钮均写同一内容寻址目录；`_replan_payload` 也自动导出。
- **视频 `plan_video.py`**：基于 Pillow 离屏渲染确定性动画 GIF（默认 960×600/8fps/最多 200 帧）：静态背景（工件/障碍三角面画家算法 + 路径 + 站点标记）、逐帧机械臂骨架/传感器位姿/FOV/覆盖率/时间戳 HUD、进度条；CJK 字体自动探测（msyh/simhei 等）；有 ffmpeg 时支持 `.mp4`，无 ffmpeg 明确报错并建议 `.gif`；`play_plan_video` 调用平台默认播放器（Windows `os.startfile`）。
- **CLI**：新增 `replay --input plan_bundle.json [--out DIR] [--video PATH] [--play] [--fps/--width/--height] [--part-offset]`，校验并输出复现摘要/重建产物/视频/播放；`run` 新增 `--plan-video PATH`、`--video-fps`、`--part-offset X,Y,Z`。bundle 错误映射为 `CONFIG_INVALID`（exit 2），details 保留 `PLAN_BUNDLE_*` 子码。
- **工件摆放**：配置新增 `cell.scene.workpiece_translation_mm=[x,y,z]`（`LoadedConfig.workpiece_translation_mm()` 校验），`scenario._workpiece_mesh` 平移规划网格顶点并在 dataset 记录 `translation_mm`，源文件不改；CLI `--part-offset` 写入该 override，并传给 Studio `_load_part(path, translation)` 保持显示与规划一致。
- **Studio UI**：文件菜单新增「导入规划结果…」（`plan_dialog`/`_on_plan_selected`/`_apply_imported_plan`，校验后整体替换 payload、参数、清本地导入网格、重建 `StudioViewModel.seed_plan` 并同步首帧）、「生成规划视频」（`_on_generate_plan_video`）与「播放规划视频」（`_on_play_plan_video`）；导出按钮允许时调用 `_export_plan_bundle_now()` 写真实文件并在状态提示显示路径，同时保留既有的门禁/队列契约。

### 测试
- 新增 `tests/test_t61_plan_export_replay_video.py`（13 例）：bundle 确定性/往返/篡改与内部不一致拒绝、内容寻址自动导出、GIF 多帧尺寸/循环、字体与空 payload 拒绝、CLI replay 子进程往返与错误信封、工件平移应用到场景与无效配置拒绝、`--part-offset` 解析、Studio 真实导出/按钮钩子/导入替换视图模型/视频生成与播放钩子、菜单入口静态契约。
- 实机端到端：`flange_housing.stl --part-offset 320,-130,30` 规划 coverage=0.833333、28 站、valid=true、exit 0；`--out` 生成 `plan_bundle.json`；`replay` 复现 station_count=28/frame_count=240 并渲染 960×600/200 帧 GIF；抽帧检查动画画面与中文 HUD 正常。

## 第二十五轮（2026-12-16）：工业零件规划测试迭代一（flange_housing）

### 需求
- 从 `tests/data` 选择 1–3 个工业零件，对测量路径规划做详细测试并输出报告；记录功能/UIUX 问题并整改；共迭代三次。迭代一选用 `flange_housing.*`（STL/OBJ/PLY/STEP/IGS）。

### 实测
- 摆放 `--part-offset 320,-130,36`、向上表面 16 点目标（去重 15 点，tolerance=0.6）：STL/OBJ/PLY/STEP/IGS 五格式均 exit 0、valid、28 站、coverage 0.733333、仿真 `passed_approximate`；low/mid 一致；trapezoidal 20.513 s、scurve 31.062 s；rl 与 rule 同站同覆盖；两次运行确定性产物（含 `plan_bundle.json`）逐字节一致。
- `--target-coverage 0.8`（mid/high）正确 exit 3 `COVERAGE_SHORTFALL`（0.733333，缺 p0000/p0006/p0013/p0014）；无偏移原始 CAD 全部 27 段碰撞 + 0 覆盖 exit 3；无 `--target-spec` 与坏 `--part-offset` 正确 exit 2。
- 导出→`replay`→GIF：reproduced=true、28 站/240 帧、200 帧 480×300 GIF。

### 发现与整改
1. **`validate` 漏校验平移**：`cell.scene.workpiece_translation_mm=[1,2]` 原返回 ok。`_command_validate` 显式执行 `workpiece_translation_mm()` 校验并输出 `workpiece.mesh_path/translation_mm`；非法值 exit 2 `CONFIG_INVALID`。
2. **未平移 CAD 碰撞无操作提示**：新增 `_workpiece_placement_hint`，网格已配置、平移为零且存在碰撞段时在不可行错误 details 写 `placement_hint`（`WORKPIECE_AT_ORIGIN`、包围盒、示例 `--part-offset 320,-130,36` 与说明）。
3. **IGES 原生库污染 stdout**：OCCT 读取 IGES 向 fd1 打印 `Total number of loaded entities 340.`。`sim/scene_builder.py` 增 `_native_stdout_to_stderr()`：B-rep `ReadFile/TransferRoots` 期间在 fd 层把 fd1 指向 stderr 并恢复，CLI stdout 恒为单一 JSON。
4. **bundle 时间轴/版本不一致**：`_studio_payload` 重复构建空 `plan_version` 时间轴，导致 bundle `plan_version=""`、timeline_digest 与报告不同。改为复用已校验的 `simulation["timeline"]`，否则用 `plan_version_for(fingerprint)` 构建；`plan_bundle.build/reproduce` 增加 report `plan_version` 兜底兼容旧包。
5. **`--target-coverage` 文档/提示误导**：帮助明确其仅控制规划器停止目标，仿真/导出闸门用 `--target-spec` 的 `tolerance.coverage_threshold`；两者不一致时 CLI stderr 输出 note。

### 测试与文档
- 新增 `tests/test_t62_industrial_planning_iterations.py` 6 例（IGES stdout 纯净、validate 平移、摆放提示、payload 复用时间轴、bundle 报告版本兜底、帮助文案）；相关 56 passed。
- 全量 pytest：**1877 passed, 2 skipped**（54.14 s）。
- 新增跟踪文档：`docs/工业零件测量路径规划测试报告.md`（含迭代一工件/用例/问题/整改/验证详情）。

## 第二十六轮（2026-12-16）：工业零件规划测试迭代二（structural_bracket）

### 实测
- `tests/data/structural_bracket.stl/.step/.igs`，摆放 `--part-offset 320,-130,36`，向上表面 12 点目标，`tolerance.coverage_threshold=0.6`。
- STL low/mid/high、RL、STEP（5040 面）、IGS（5320 面）：全部 exit 0、valid、28 站、coverage 0.833333、仿真 `passed_approximate`；trapezoidal 20.513 s、scurve 31.062 s；`--target-coverage 0.8` 成功且 plan_version 与基线相同；0.9 正确 exit 3 `COVERAGE_SHORTFALL`（缺 p0006/p0007）；未摆放 CAD exit 3 `COLLISION_DETECTED`（27 段碰撞、12 点未覆盖）且 `placement_hint=WORKPIECE_AT_ORIGIN`（迭代一整改复验）。
- 导出→`replay --video` GIF 480×300 4 fps 200 帧 1,907,671 字节；`replay --part-offset 320,-130,36` 发现重复叠加缺陷。

### 发现与整改
1. **回放 `--part-offset` 累加而非覆盖（F2-1）**：bundle 已含放置后顶点，旧实现再加偏移使 320,-130,36 变 640,-260,72。新增 `_override_workpiece_translation` 以 `translation_mm` 为旧值仅施加差值、记录绝对新值，幂等；`_command_replay` JSON 输出 `workpiece_translation_mm`，`replay_summary.json`/`summary.md` 记录覆盖；帮助改为“绝对覆盖”。
2. **bundle 摘要一致性漏检（F2-2）**：`reproduce_plan_bundle` 补校验 top-level `timeline_digest` 与 payload 时间轴、`station_count` 与站点帧数量，不一致抛 `PlanBundleError(PLAN_BUNDLE_INVALID)`（field=`timeline_digest`/`station_count`）。

### 回归与验证
- `tests/test_t62_industrial_planning_iterations.py` 新增 3 例（偏移绝对值/幂等/归零还原、CLI 回放覆盖记录、bundle 摘要不一致拒绝），t61+t62 共 **22 passed**。
- 真实 bracket bundle 回放复跑：exit0、reproduced=true、translation 320,-130,36、28 站/240 帧。
- 全量 pytest：**1880 passed, 2 skipped**（54.79 s）。
- 报告文档 `docs/工业零件测量路径规划测试报告.md` 追加迭代二章节。

## 第二十七轮（2026-12-16）：工业零件规划测试迭代三（bearing_608zz）

### 实测
- `tests/data/bearing_608zz.stl/.step`，摆放 `--part-offset 320,-130,36`，向上表面 8 点目标，`position_tol_mm=0.5`、`coverage_threshold=0.6`。
- 整改前发现 `scene.targets.point_count=1`（8 点被压成 1 样本），覆盖率 1.0/0.0 只代表单点；`--out` 错误 details 的 artifacts 丢父路径。
- 整改后：STL low/mid/high、STEP、RL、`--target-coverage 0.8/1.0` 均 exit0/valid/28 站/coverage 1.0/8 个点；trapezoidal 20.513 s、scurve 31.062 s；两次运行确定性产物字节一致（仅 timing 不同）；replay+vide 28 站/240 帧、translation 320,-130,36、200 帧 480×300 GIF 1,879,769 字节；未摆放 CAD exit3 COLLISION 27 段、未覆盖 8 点、placement_hint 正常，artifact 路径为完整 `results\verification\iteration3b\b_raw_out\report.json`（原 `E:\tmp\it3b`，2026-12-17 迁回）。
- 回归迭代一：`flange_housing.stl` mid 目标点 15→16，coverage 0.75（12/16），valid 28 站。

### 发现与整改
1. **点云 ROI 被误抽稀（F3-1，内核）**：`cpp/src/DetectionTarget.cpp` `FromPointCloudRegion` 用 `NominalSpacing = clamp(200*position_tol,1,50)` 网格抽稀，position_tol=0.5 → 50 mm 步长，22 mm 轴承 8 点全进同一格 → 1 样本。改为 `Decimate(region.points, 0.1)` 只合并重合点（保留 256 上限与确定性）；重建并同步内核 `.pyd`。
2. **CLI 错误 artifact 路径丢父目录（F3-2）**：新增 `_artifact_refs(out_dir, written)` 返回 `str(out_dir / filename)`，`EXPORT_BLOCKED` 与不可行分支复用。
3. **Studio 零件摆放不可见（U3-1）**：`_StudioWorkspace._part_translation` 初始化/导入规划结果清零/`_load_part` 记录并在 `part_path_text`、状态提示显示“平移 (x, y, z) mm”。

### 回归与验证
- `tests/test_t62_industrial_planning_iterations.py` 新增 3 例（点云 ROI 保留点/重合点合并、artifact 路径、Studio 摆放反馈），该文件 **12 passed**。
- 全量 pytest：**1883 passed, 2 skipped**（54.31 s）。
- 报告文档追加迭代三章节与三轮总结。

## 第二十八轮（2026-12-16）：测试方法沉淀 + 自动化自检/排错/迭代跟踪能力

### 需求
- 总结测试方法与经验、常见易错点；形成自动测试、自动排错、迭代更新能力；作为后续持续迭代规划算法、渲染、可视化、UIUX 的基础。

### 实现
- 新增 `python/inspect_studio/self_audit.py`：
  - 6 个内置契约探针 `BUILTIN_CHECKS`：核心/CUDA 加载、点云 ROI 采样（8 点保留+重合合并）、bundle 往返/确定性/篡改拒绝、规划视频 GIF 渲染、CLI 子命令/帮助/回放偏移/artifact 路径、Studio 菜单与摆放反馈静态契约。
  - `diagnose_failure` + `DIAGNOSIS_RULES`：按签名归类为 TRANSIENT_FILE_LOCK / NATIVE_STDOUT_POLLUTION / CORE_BUILD_MISSING / BUNDLE_INTEGRITY / TARGET_SAMPLING / CONFIG_VALIDATION / VISUALIZATION_RENDER / STUDIO_UI / UNCLASSIFIED_FAILURE，附摘要与建议。
  - `run_pytest_stage`：对瞬时 Windows 文件锁失败仅重跑提取出的失败节点（`--retries`），永久失败立即返回并保留诊断；`run_audit` 聚合 quick/standard/full 档位。
  - `write_audit_report` 写 `audit.json` + 中文 `audit.md`；`append_audit_history` 追加 `results/self_audit/history.jsonl`（提交号/档位/状态/诊断码/重试次数）；CLI `python -m inspect_studio.self_audit --tier quick|standard|full [--targets ...] [--out DIR] [--history [PATH]]`，stdout 用 ASCII 转义 JSON 保证 Windows 重定向可解析。
- 新增 `docs/测试方法与自动化自检.md`：测试方法、常见故障清单（含症状/根因/回归保护）、自检命令、诊断码扩展方式、持续迭代流程。
- 新增 `tests/test_t63_self_audit.py`（16 例）：内置探针全通过、签名分诊参数化、未知失败兜底、pytest 统计/失败节点解析、瞬时锁失败仅重跑失败节点后通过、永久失败不重试、audit 聚合、报告/历史追加、CLI quick 输出。

### 验证
- 自检 `--tier quick` 通过；`--tier standard` 通过（内置探针 + t61/t62）；定向 t61+t62+t63 **41 passed**。
- 全量 pytest：**1899 passed, 2 skipped**（54.83 s）。
- 已有工业零件三轮整改提交：迭代一 `67aa1a4`、迭代二 `5572f56`、迭代三 `6415042`。远端推送因本机到 github.com:443 连接失败暂未完成，恢复网络后重试 `git push`。

## 第二十九轮（2026-12-16）：工业零件规划测试迭代四（battery_tray）

### 实测
- `tests/data/battery_tray.stl/.step/.igs`（640×490×97 mm）；旧锚点 `320,-130,36` 世界包围盒 x0…640/y-375…115 覆盖机器人基座（70+5=75 mm 净空），27 段全部碰撞；按整改后 hint 建议 `395,-320,36`（x75…715/y-565…-75/z36…133）无碰撞。
- `395,-320,36` + 向上表面 16 点目标：`spec_30`（阈值 0.3）STL low/mid/high 均 exit0/valid/28 站/覆盖率 0.3125（5/16），plan_version `plan-5ddbfa7d2c00`/`plan-c6649af301ef`/`plan-0a0790fbc5ea`；STL 4420 面/6448 点，STEP/IGS 均 6916 面（3424/5828 点），plan_version `plan-acb9fc972446`/`plan-57ea6657570c`；RL+transitions 与规则策略同 plan_version；`spec_60` 目标 0.6 → exit3 `COVERAGE_SHORTFALL`、覆盖率 0.3125、11 未覆盖点；`spec_60` + target-coverage 0.3 → 规划 valid 但报告 `simulation_failed` 且闸门 `coverage_shortfall`，stderr note 提示两者来源。
- 时间律：`trapezoidal` 不带 `--time-law-assume` 为 `skipped`（skip_reason 列出 6 关节缺速度/加速度/加加速度上限）；带 assume 时 trapezoidal `ok` 21.9965 s、scurve `ok` 32.5715 s，28 航点时间单调。
- 确定性：两次 mid 运行 report/trajectory/coverage/uncovered_points/summary/plan_bundle/scene.png 字节一致（仅 timing.json 不同）；自动导出 bundle `plan_b1178b685b5bb32f`；replay+video exit0/reproduced=true/28 站 240 帧/translation 395,-320,36/GIF 200 帧 480×300 2,067,133 B，抽帧均值 27.16/28.24/29.22 非空。
- 负向：raw CAD exit3 COLLISION 27 段 + hint WORKPIECE_AT_ORIGIN 建议 395,-320,36；旧锚点 exit3 + hint WORKPIECE_OVERLAPS_ROBOT_BASE；非法 offset `395,-320` exit2 CONFIG_INVALID。

### 发现与整改
1. **F4-1 Filament 首帧全黑仍声称 rendered（渲染/可视化）**：`sim/visualizer.py` 原样写入首次 `render_to_image()`，探针确认首帧唯一颜色 1/均值 0、重试同 renderer 第 2 次即正常（均值 204.97、颜色 1419）。新增 `_frame_problem`（全黑均值<1.5 / 未点亮像素>1% 判 torn）与 `OFFSCREEN_RENDER_ATTEMPTS=3`，`render()` 在同一 renderer 上最多重试 3 次，仍损坏则回退 PLY 返回 degraded 且不写 scene.png；不重建 renderer 避免 Filament 析构崩溃。整改后 scene.png 668,491 B、均值 219.62、4,574 色，三档与两次运行字节一致。
2. **F4-2 平移后大型工件覆盖机器人基座无摆放建议**：`_workpiece_placement_hint` 原来只处理 translation=0 且固定示例 320,-130,36。现按世界包围盒与 `link_radii_mm[0]+safety_margin_mm` 净空判断：平移非零且 AABB 到基座轴距离 < 75 mm → `WORKPIECE_OVERLAPS_ROBOT_BASE`；按锚点 (320,-130)/底高 36 计算建议偏移，仍侵入净空则沿 X/Y 推到净空象限（托盘得 `395,-320,36`），输出 `suggested_translation_mm`/`base_clearance_mm`/动态 `option`；未平移 CAD 也按包围盒给净空建议；已净空或远置件返回 None。
3. **F4-3 不可行 hint 仅存在于 JSON、stderr 无提示**：不可行分支补 `_log(f"{code}: {message}")` 与 `_log(f"placement hint [{code}]: ...")`。

### 回归与验证
- `tests/test_t62_industrial_planning_iterations.py` 更新/新增 6 例（hint 平移净空/远置、stderr hint 子进程、假 renderer 黑→撕裂→正常重试、恒黑降级 PLY、frame 分类）；`test_t62...` **17 passed**；定向 t62+t63+t10+t05 **73 passed**。
- 全量 pytest：**1904 passed, 2 skipped**（57.50 s）。
- 报告文档追加迭代四章节与总结行；结果文件保存在 `results/verification/iteration4`（2026-12-17 由 `E:/tmp/it4` 迁回，不入版本库）。

## 第三十轮（2026-12-16）：工业零件规划测试迭代五（battery_case_tab5）

### 实测
- `tests/data/battery_case_tab5.step`（128×80×21 mm，8,962 面/4,474 点，STEP AP214）；原始 CAD 坐标 x -1326.4…-1198.4、y 0…80、z 332.86…353.86；`--part-offset 1582.4,-170,-296.86` 后世界包围盒 x256…384、y-210…-50、z36…57。
- 16 点向上表面规格（阈值 0.6）：low/mid/high、`--target-coverage 0.8`、RL+transitions、trapezoidal/scurve assume 均 exit0/valid/28 站/coverage 0.875（14/16），`total_travel≈1134.75`；plan_version low `plan-d80f66f321a8`/mid `plan-abf13dc3e5c8`/high `plan-5d50ca6ec8de`；`--target-coverage 0.9` → exit3 COVERAGE_SHORTFALL（0.875，未覆盖 p0005/p0012）。时间律 21.9965 s / 32.5715 s。确定性 7 产物字节一致；scene.png 1280×800/650,115 B/均值 224.24/4,455 色。replay+video：reproduced=true、28 站/240 帧、0.875、GIF 200 帧 480×300 1,941,040 B 抽帧非空。缺 spec → exit2 CONFIG_INVALID（field=cell.scene.workpiece_mesh_path）。

### 发现与整改
1. **F5-1 目标规格与摆放网格不重叠仍静默 valid（功能/校验诊断）**：`scenario.py` 新增 `_validate_targets_overlap_workpiece`，`build_scenario` 在配置工件网格时调用；网格顶点 AABB 外扩 10 mm 内无任何目标点则抛 `ConfigError(CONFIG_INVALID, field="target_spec")`，消息与 violations 列出两套包围盒并提示核对 `--part-offset`/`cell.scene.workpiece_translation_mm`。空/缺 positions、空网格、未配置网格保持原行为。
- 整改前基线：`battery_case_tab5.step` + placed spec 无 offset → exit0/valid/0.875；整改后 → exit2 CONFIG_INVALID、field=target_spec、violation_count=2。

### 回归与验证
- `tests/test_t62_industrial_planning_iterations.py` 新增 2 例（disjoint 拒绝/边缘 10 mm 通过/空数据不误报；真实 CLI 子进程 exit2 错误信封与包围盒消息）；定向 t62+t41+t12 **41 passed**。
- 全量 pytest：**1906 passed, 2 skipped**（57.90 s）。
- 报告文档追加迭代五章节与总结行；结果文件保存在 `results/verification/iteration5`（2026-12-17 由 `E:/tmp/it5` 迁回，不入版本库）。

## 第三十一轮（2026-12-16）：工业零件规划测试迭代六（shock_tower_front）

### 实测
- `tests/data/shock_tower_front.stp`（69.42×58×37 mm，6,784 面/3,098 点，STEP `.stp` 别名）；`--part-offset 162.5,-130,6` 后世界包围盒 x285.29…354.71、y-159…-101、z36…73。
- 16 点向上表面规格阈值 0.6 → exit3 COVERAGE_SHORTFALL、覆盖率 0.375（6/16）、10 未覆盖点（p0001/2/3/4/5/7/8/11/14/15），plan `plan-9f0041ad48d8`；派生阈值 0.3：low/mid/high、RL+transitions、trapezoidal/scurve assume 均 exit0/valid/28 站/coverage 0.375（6/16），travel≈1134.75；plan_version low `plan-ecaeebac972e`/mid `plan-f1defd0f75cb`/high `plan-e4ab89ef3ca9`。时间律 20.5131 s / 31.0621 s。确定性 7 产物字节一致；scene.png 1280×800/648,659 B/均值 224.30/4,068 色。replay+video：reproduced=true、28 站/240 帧、0.375、digest `sha256:26adb2ea…`、GIF 200 帧 480×300 1,936,846 B 抽帧非空。raw+placed spec → exit2 CONFIG_INVALID field=target_spec；缺 spec → exit2 CONFIG_INVALID field=cell.scene.workpiece_mesh_path。
- 能力边界：窄高件固定 28 工位仅 6/16 可达，warnings 含 `policy_stopped_early`、`coverage_certificate_stations_appended: count=21`、`collision_proof_partial`。

### 发现与整改
1. **F6-1 覆盖不足 stderr 缺乏可操作诊断（诊断/可用性）**：`cli.py` 新增 `_coverage_shortfall_detail`，输出 `coverage shortfall: achieved x < target y; uncovered m/n: p…`（短标签、最多 12 个、超出 `(+N more)`）；不可行分支 `COVERAGE_SHORTFALL` 时 `_log` 该行，JSON 信封不变。

### 回归与验证
- `tests/test_t62_industrial_planning_iterations.py` 新增 2 例（短标签截断/空列表；真实 shock_tower_front CLI exit3 与 stderr 精确 10/16 标签）；t62 **21 passed**。
- 全量 pytest：**1908 passed, 2 skipped**（61.25 s）；结果文件保存在 `results/verification/iteration6`（2026-12-17 由 `E:/tmp/it6` 迁回，不入版本库）。

## 第三十二轮（2026-12-16）：工业零件规划测试迭代七（servo_futaba_s3003）

### 实测
- `tests/data/servo_futaba_s3003.iges`（22,102 面/11,019 点，仓库仅 `.iges`）；原始包围盒 x-27.3…28.8、y0…47.8、z-18.2…18.2；`--part-offset 319.2,-153.9,54.25` 后世界包围盒约 x291.9…348.0、y-153.9…-106.1、z36.05…72.45（验证消息 1 位小数）。
- 16 点向上表面规格阈值 0.6 → exit3 COVERAGE_SHORTFALL、覆盖率 0.4375（7/16）、9 未覆盖点（p0001/2/3/5/6/8/9/11/13），stderr 输出 F6-1 诊断行 `coverage shortfall: achieved 0.4375 < target 0.6000; uncovered 9/16: …`。派生阈值 0.3：low/mid/high、RL+transitions、trapezoidal/scurve assume 均 exit0/valid/28 站/0.4375，travel≈1134.75；plan_version low `plan-4b777dab290c`/mid `plan-85c92a2499d8`（rl/trap/scurve/det 同）/high `plan-e3b7f027051b`。时间律 20.5131 s / 31.0621 s。确定性 7 产物字节一致；scene.png 1280×800/648,022 B/均值 224.31/3,897 色。replay+video：reproduced=true、28 站/240 帧、0.4375、digest `sha256:29ac40de0674b402ef2db49bef60190bd61eb51686282d88f2105c76745957d4`、GIF 200 帧 480×300 1,930,927 B 抽帧非空。raw+placed spec → exit2 CONFIG_INVALID field=target_spec；缺 spec → exit2 CONFIG_INVALID field=cell.scene.workpiece_mesh_path；IGES banner 仅在 stderr。

### 发现与整改
1. **F7-1 目标/网格不匹配缺少数值摆放建议（诊断/可用性）**：`scenario.py` 新增 `suggested_workpiece_translation(bounds, clearance=0, translation=(0,0,0))` 与 `format_part_offset_option`（锚点 320,-130/底面 z36/基座净空推移/基于当前平移返回替换偏移）；`_validate_targets_overlap_workpiece` 增加可选 `clearance`/`translation` 参数，消息与 `cell.scene.workpiece_translation_mm` violation 附 `suggested workbench placement: --part-offset …`；`build_scenario` 传入 `link_radii_mm[0]+safety_margin_mm` 与 `workpiece_translation_mm()`；`cli._workpiece_placement_hint` 复用共享函数/格式化，消除重复实现且保持 F4 行为。舵机 raw 结果建议 `--part-offset 319.2321,-153.9,54.2499`（实际 319.2,-153.9,54.25）。

### 回归与验证
- `tests/test_t62_industrial_planning_iterations.py` 新增 2 例（共享建议函数锚点/净空/已平移；真实 servo `.iges` CLI 不匹配错误含数值建议）；t62 **23 passed**，t62+t41+t12 **45 passed**。
- 全量 pytest：**1910 passed, 2 skipped**（63.74 s）；结果文件保存在 `results/verification/iteration7`（2026-12-17 由 `E:/tmp/it7` 迁回，不入版本库）。

## 第三十三轮（2026-12-16）：工业零件规划测试迭代八（gantry_plate）

### 实测
- `tests/data/gantry_plate.step`（7,064 面/1,722 点）与 `gantry_plate.stl`（5,344 面/3,876 点）；`--part-offset 320,-130,36`，raw bounds x-32.8…32.8、y-32.8…32.8、z0…3；16 点向上规格（x287.7…351.5/y-162.2…-97.8/z39.02）阈值 0.6 → low/mid/high 均 exit0/valid/28 站/覆盖率 1.0/旅行≈1134.752；plan_version step low `plan-328af497a062`/mid `plan-f2688426247a`/high `plan-c7b544370779`，stl low `plan-bbb10db7e79e`/mid `plan-4044ed3e2ea4`/high `plan-5b906b563055`；RL+transitions（39,791 B）与 mid 同 plan；trap/scurve assume `motion_timing.status=ok` 20.5131 s/31.0621 s；复跑整改后 step/stl mid 仍 exit0/1.0/同 plan_version。确定性 step 与 stl 各 7 产物字节一致（仅 timing.json 异）；scene.png 1280×800 step 648,896 B/均值 224.29/4,111 色、stl 648,711 B/均值 224.29/4,036 色；图层 measurement_stations=28、heatmap_points=16、heatmap_uncovered_points=0。replay+video：reproduced=true、28 站/240 帧、1.0、plan `plan-f2688426247a`、digest `sha256:4290aebc64a34d7b27bc2a44438b46ecd36cd7d1b5b1de44a60ff55f67272fcd`、timeline `sha256:65c5b9ce…`、trajectory `sha256:2057e080…`、GIF 200 帧 480×300 1,926,644 B/50.0 s，抽帧均值 21.21/22.28/23.33、128/128/128 色。raw+placed spec → exit2 CONFIG_INVALID target_spec violation_count=2，建议 `--part-offset 320,-130,36`；缺 spec → exit2 CONFIG_INVALID field=cell.scene.workpiece_mesh_path。CLI 报告 coverage 权威为 `native_measurability`（`footprintBasis=kNominalPlane`、`standoffDeviationMm=0.0`、`backend=cpu-ref-v1`）。

### 发现与整改
1. **F8-1 显式点云法向被 sensor_hint 翻转致假覆盖（算法/正确性）**：17 点下表面/孔内规格（末点 `[320,-130,36]` 法向 `[0,0,-1]`，`sensor_hint=[0,0,1]`）整改前 exit0/valid/28 站/覆盖率 1.0(17/17)/`plan-fef11c614e35`；根因 `DetectionTarget.cpp::FromPointCloudRegion` 对显式法向也 `OrientToward(normal, region.sensorHint)`。整改：仅缺失或无效（非有限/零长度）法向走 `PcaNormal`+`sensor_hint` 定向；显式有效法向只单位化不翻转。重建内核后同一命令 exit3 COVERAGE_SHORTFALL、覆盖率 0.9412（16/17）、未覆盖 p0016、stderr `coverage shortfall: achieved 0.9412 < target 1.0000; uncovered 1/17: p0016`，报告热力图 p0016 `unmeasurable`（`incidence_exceeded`）。
2. **F8-2 P2 首中其他表面仍计目标覆盖（算法/正确性）**：`Imaging.h` 新增 `MeasurementFailure::kSurfaceMismatch`（`surface_mismatch`）并在 `bindings.cpp` 暴露 `SURFACE_MISMATCH`；`CoverageEvaluator.cpp` 逐采样 `surfaceMatched` 门控：首中点距目标采样点 > `positionTolMm+1e-9` 记录 `perPointWorstFailure=kSurfaceMismatch` 且不计覆盖，首中表面仍用于 standoff 偏差评估。

### 回归与验证
- `tests/test_t62_industrial_planning_iterations.py` 新增 2 例（显式法向保留/PCA 仍按 hint；真实 gantry_plate.step + 17 点下表面规格 CLI exit3、16/17、p0016、stderr 诊断与报告分类）；`tests/test_t06_p2_scene_surface.py` 新增 1 例（首中不同表面不覆盖目标、worst failure=SURFACE_MISMATCH）。
- 针对性测试：t06_p2+t02+t18+t12+t62 → **85 passed**（14.30 s）；全量 pytest **1913 passed, 2 skipped**（67.17 s）；内核重建成功（`cuda=ON`）。结果文件保存在 `results/verification/iteration8`（2026-12-17 由 `E:/tmp/it8` 迁回，不入版本库）。

## 第三十四轮（2026-12-16）：工业零件规划测试迭代九（t8_housing_bracket）

### 实测
- `tests/data/t8_housing_bracket.step`（1,972 面/982 点）与 `.stl`（1,412 面/2,710 点）；`--part-offset 320,-130,50`，raw bounds x-17.0…17.0、y-15.0…15.0、z-14.0…16.0；16 点规格（x305.0…335.0/y-143.1…-117.1/z40.33…66.02）。阈值 0.6 mid → exit3 COVERAGE_SHORTFALL、覆盖率 0.5625（9/16）、28 站、travel 1134.752、7 未覆盖 `p0000/p0005/p0006/p0007/p0008/p0009/p0010`，stderr `coverage shortfall: achieved 0.5625 < target 0.6000; uncovered 7/16: p0000, p0005, p0006, p0007, p0008, p0009, p0010`。阈值 0.3：step low `plan-6c1996bb2471`/mid `plan-570527e8653f`/high `plan-9d2c925f96ab`，stl low `plan-b34f43eb73ef`/mid `plan-a926202e2268`/high `plan-cfa3c2fd4942`；均 exit0/valid/28 站/0.5625/travel≈1134.752；class_counts best_measurable=9/unmeasurable=7，reason_counts out_of_fov=7、occluded=6、projector_shadowed=6、incidence_exceeded=2、ok=9；RL+transitions（39,828 B）同 mid plan；trap/scurve assume `motion_timing.status=ok` 20.5131 s/31.0621 s；step/stl det_a/b 7 产物字节一致仅 timing.json 异（整改后 t8_pv_det_a/b 复验亦一致）；scene.png step 648,402 B/均值 224.31/3,884 色，stl 648,578 B/均值 224.31/3,876 色；图层 stations=28、heatmap_points=16、heatmap_uncovered_points=7、workpiece_triangles=1972/1412。replay+video（整改后）：reproduced=true、28 站/240 帧、0.5625、plan-570527e8653f、digest `sha256:ce87a1941a741113fbfd234b3c81f42bf79a628e0d7a60b6c78001ddc34d8cd5`、timeline `sha256:2194c145…`、trajectory `sha256:968c05ac…`、GIF 200 帧 480×300 1,923,034 B/50.0 s，抽帧 0/10/99/199 均值 21.14/21.28/22.21/23.24、128/127/128/128 色，第 99 帧人工查看正常（120/240、37.5%、站 13）。raw+placed spec → exit2 CONFIG_INVALID target_spec violation_count=2，建议 `--part-offset 320,-130,50`；缺 spec → exit2 CONFIG_INVALID field=cell.scene.workpiece_mesh_path。

### 发现与整改
1. **F9-1 热力图证据 plan_version 恒为空（一致性/可追溯性）**：`_native_measurability_for_poses` 在运行指纹之前构建 HeatmapDataset，CLI 从未赋值 `plan_version`，导致 `coverage.heatmap.plan_version` 在 report/coverage.json/plan_bundle payload+report/replay 中均为 `""`，而报告顶层与 bundle 已有 `plan-570527e8653f`。整改：`python/inspect_studio/cli.py` `_enrich_plan_with_scanner` 在 `fingerprint_from_run` 后用 `plan_version_for(fingerprint)` 写入 `native["heatmap"]["plan_version"]`；报告/coverage.json/自动导出/bundle/replay 统一继承。`heatmap_digest`（按设计排除 plan_version，仍为 `sha256:a9efd27c1d329e1d6…`）与 timeline/trajectory 摘要不变；仅包含 coverage payload 的 bundle 整体摘要更新（旧 `sha256:3b455d34…` → 新 `sha256:ce87a194…`）。

### 回归与验证
- `tests/test_t62_industrial_planning_iterations.py` 新增 1 例（真实 t8_housing_bracket.step + 16 点内嵌规格 low 档，断言 report/coverage.json/plan_bundle payload+report 的 heatmap.plan_version 等于顶层 plan_version，heatmap_digest 为 sha256 摘要）；t62+t05_cli+measurability_chain **78 passed**（35.23 s）；全量 pytest **1914 passed, 2 skipped**（68.93 s）。结果文件保存在 `results/verification/iteration9`（2026-12-17 由 `E:/tmp/it9` 迁回，不入版本库）。

## 第三十五轮（2026-12-16）：工业零件规划测试迭代十（car_door_inner_panel）

### 实测
- `car_door_inner_panel.step`（10,378 面/5,151 点）、`.stl`（5,628 面/7,482 点）、`.igs`（10,378 面/7,498 点，IGES loaded entities 2087）；raw bounds x[-460,460] y[-270,270] z[0,16]；放置建议与采用值 `--part-offset 535,-345,36`（世界包围盒 x75…995/y-615…-75/z36…52）；16 点向上规格（x81.55…992.33 / y-604.02…-77.67 / z38.52…52.02）。阈值 0.6 三种格式 mid 均 exit3 COVERAGE_SHORTFALL、覆盖率 0.25（4/16）、28 站、12 未覆盖 `p0000,p0001,p0002,p0003,p0004,p0007,p0008,p0009,p0010,p0012,p0014,p0015`，stderr `coverage shortfall: achieved 0.2500 < target 0.6000; uncovered 12/16: ...`。阈值 0.2 基线：step low/mid/high `plan-3651e5dfac8f`/`plan-d46d5f9cecad`/`plan-6a69a0c97be3`，stl `plan-b303a76fe4bb`/`plan-3730a6ec9181`/`plan-2b5321de90f6`，igs `plan-7734da4eeb40`/`plan-d6a535200ae3`/`plan-83e76e46d7c4`；9 次均 exit0/top blocked(6 gate reasons)/valid/28 站/覆盖率 0.25/travel≈1134.752，class best_measurable=3/degraded_measurable=1/unmeasurable=12，reason_counts below_min_scan_distance=11/incidence_exceeded=5/ok=4/out_of_dof=11/out_of_fov=12；覆盖行 `p0005,p0006,p0011,p0013`；heatmap_digest 全为 `sha256:eabc633541b68ff42f09957f40fff86c7ac4c96a88eda1fd42bde7bcc4176213` 且各 run heatmap.plan_version=顶层 plan。RL+transitions（83,889 B）同 mid plan；trap/scurve assume `motion_timing.status=ok` 21.9965 s/32.5715 s；三格式 det_a/b 7 产物字节一致仅 timing.json 异；scene.png 1280×800 step 668,940 B/均值221.74/4748 色，stl 657,666 B/221.70/4613 色，igs 666,558 B/221.73/4783 色；图层 workpiece_triangles=10378/5628/10378、stations=28、path_segments=27、heatmap_points=16、uncovered=12、arm_links=6、tracker=2。replay+video：reproduced=true、28 站/240 帧、0.25、plan-d46d5f9cecad、digest `sha256:4963d4b97303a910797ce66046bddbbfc38e5a3a6fc189eeed47c5d1db9c83f5`、timeline `sha256:3c3b76d8…`、trajectory `sha256:c3175389…`、GIF 200 帧 480×300 2,177,825 B/50.0 s，抽帧 0/10/99/199 均值 25.52/25.62/26.57/27.61、127/128/126/127 色，第 99 帧人工查看正常（120/240、t=0.50s、覆盖率 18.8%、站点 13）；回放 report/coverage.json 的 heatmap.plan_version 一致、heatmap_digest 不变。raw+placed spec → exit2 CONFIG_INVALID target_spec violation_count=2、建议 `--part-offset 535,-345,36`；nospec → exit2 CONFIG_INVALID `cell.scene.workpiece_mesh_path`。对照单轴偏移 `535,-130,36` 与 `320,-345,36` 均 exit3 COLLISION_DETECTED（27 段全部 blocked），验证双轴建议必要。

### 发现与整改
- 未发现新的产品缺陷；大尺寸面板 0.25（4/16）覆盖率为当前固定 28 站与扫描仪几何下的真实可达边界。
- 补充回归测试 `test_cli_car_door_igs_alias_keeps_large_panel_reachability_baseline` 固定 `.igs` 别名、IGES 网格计数、0.25 分类/原因基线及热力图 `plan_version` 一致性。

### 回归与验证
- t62+t05_cli+measurability_chain **79 passed**（38.68 s）；全量 pytest **1915 passed, 2 skipped**（71.80 s）。结果文件保存在 `results/verification/iteration10`（2026-12-17 由 `E:/tmp/it10` 迁回，不入版本库）。

## 第三十六轮（2026-12-17）：Studio 导入规划回放修复（位姿/碰撞/站切换同步）与结果目录整理

### 用户报告
- 导入 `E:\tmp\it10\car_step_mid_out\plan_bundle.json`（即 `results/verification/iteration10/car_step_mid_out/plan_bundle.json`，迭代十 `car_door_inner_panel` STEP mid，28 站）后：① 规划轨迹点存在明显碰撞，且“关节臂的关节之间居然分离了”；② 导入后无法点击上一/下一轨迹点或快速跳到某轨迹点，“点了上一站/下一站，关节角度确实在变化，但是预览界面根本没有更新”；③ 输出结果目录太乱，不要再写到 `E:/tmp`，统一放到 `./results`。

### 根因（均在 Studio 层，冻结的 DH/URDF 约定不动）
- 帧来源混用：内核 `KinematicChain`（`R(q) @ T_origin`，末帧含 `flange_to_sensor`）与 URDF/KDL 教学模型 `RobotKinematics.link_frames`（标准 URDF 关节序，末帧为法兰）在 J3/J4 不同；`_current_frames` 优先返回冻结时间轴帧（内核约定）摆 URDF 网格 → 断臂；`_sensor_frame` 对两条来源的 `flange_to_sensor` 叠加不一致。
- 显示轨迹未重投影：waypoint `sensor_pose` 来自内核链，与 URDF 手臂站 0 偏差 279.7 mm；碰撞/位姿评分按错位站点评估 → HUD“阻断: 碰撞检测 总分封顶 28，碰撞 0”。
- 站切换不同步游标/预览：`_apply` station 分支只改 `state` 与关节角并置 `_scene_dirty`；播放游标仍在旧帧，下一 tick `_sync_simulation_pose` 用旧帧覆盖姿态；`motion_timing.waypoint_times_s` 缺省时仿真面板 waypoint 步进不可用；native 帧路径不回写 `state.station_index`。

### 整改
- `sim/studio_gui.py`：`_current_frames` 在 URDF 路径一律 `kin.link_frames(joint_angles)`，`_pose_frame_source` 同源；`_sensor_frame` 仅 URDF 路径叠加一次 `flange_to_sensor`；`_capture_pose_source` 站点来源按 `kin.link_frames(station_q)[-1] @ flange_to_sensor`；新增 `_display_trajectory_payload`（按 `q_rad` 或回退 `station_joint_angles[i]` 重投影 `sensor_pose.position_mm/orientation`，不改 payload）并接入 `_populate_scene`；新增 `_timeline_time_for_station`/`_sync_timeline_to_station`，`_sync_station_pose(align_cursor=True)` 末尾 `seek_time` 到站首帧（`_applying_cursor_station` 防回环）；`_apply_committed_replan` 清 `_timeline_frame`/`_vm_cursor_key` 并同步站 0；`_load_urdf` 采纳当前帧/站关节角并清 `_vm_cursor_key`、置 `_score_final_dirty`。
- `sim/studio_view.py`：`_sync_simulation_pose` native 分支调用新增 `_sync_station_from_frame` 回写 `station_index`/刷新标签/置 `_score_final_dirty`；兼容分支 `_vm_cursor_key` 早退、同站只采纳站姿态不反向 seek、跳站以 `_applying_cursor_station=True` 包裹 `_apply({"kind":"station_index"})`。
- `python/inspect_studio/studio_view_model.py`：新增 `_waypoint_times_from_frames`（缺 `motion_timing.waypoint_times_s` 时由帧 `waypoint_index` 戳派生 waypoint 时间，校验 0..n-1 完整严格递增、首帧 0、与轨迹站数一致）；`timeline_from_payload` native 分支 basis 缺省 `"normalized"` 并在 reported 无效时使用派生值。
- 目录整理：`results/` 顶层收敛为 `plans/`、`studio/`、`verification/`、`archive/legacy/`、`scripts/` + `results/README.md`（gitignored）；`E:/tmp` 的 it1..10/it3b/doc7..10.py/view_snaps 全部迁入 `results/verification/iterationN/`、`results/scripts/`；`scripts/build_core.sh` 临时目录改为仓库内 `build/tmp/`；`README.md` 新增“输出目录（全部在 `./results/` 下）”；报告与决策中的 `E:/tmp/...` 过时路径同步更新。

### 真实离屏 Studio 验证
- `results/verification/studio_import_fix/verify_studio_import_fix.py`（gitignored，真实 dpg+`pump`，1600×900，58 ticks）：`verification.json` `passed=True`（15/15 checks，errors=[]）。
- 导入站 0：`pose_frame_source=kinematics`、`frames_match_urdf=True`、`sensor_pos_mm=[417.5,-178.5,727.7]`、`q_diff=0.0`、`display_wp_vs_sensor_mm=0.0`（修复前 279.7 mm）；碰撞分项 `score=100.0 blocked=False reasons=[]`，总分 `63.07 D`，无“阻断/封顶”；余下 `continuity_low`/`coverage_low` 告警属冻结 DH/URDF 约定，范围外。
- 下一站 0→1：`station_index=1`、游标/帧 `waypoint_index=1`、`t=0.03766 s`、`q_diff=0.01409 rad`，`tracker_left` 预览 sha1 `e8dee0b818c1→e2401991ce76`；`score_station:16` → 站 16（`t=0.59414 s`）；`step_waypoint_forward` → 17（`t=0.6318 s`）/`backward` → 16；上一站 → 15（`t=0.55649 s`）；`seek_fraction 0.25` → idx=帧=waypoint=6（`t=0.25 s`）；`station_index:3` → 站 3（`t=0.11297 s`，预览 sha1 `4e0e3def49c9`）；`sim_waypoint_count=28`。
- 快照 `results/verification/studio_import_fix/0{1..5}_*.png`（1440×900）人工查看：各关节连接完整，轨迹点/测量站坐标轴簇位于机械臂左侧不再穿插。

### 回归与验证
- 新增 `tests/test_t64_studio_import_pose_sync.py`（21 例，见报告“后续修复”小节）；`tests/test_t09_studio_kinematics_ui.py` 更新 `test_manual_joint_takes_over_a_frozen_timeline_frame` 断言为新语义。
- 定向 9 模块 **230 passed**（1.65 s）；全量 pytest **1936 passed, 2 skipped**（72.66 s）。变基到远端 `4c26026`（合入远端 `8196c04`、`60dd395`）后：定向 8 模块 **140 passed**（1.07 s），全量 **1953 passed, 2 skipped**（71.81 s）。结果与日志在 `results/verification/studio_import_fix/`（`verification.json`、`pytest_full.txt`、5 张快照，均不入版本库）。

## 第三十七轮（2026-12-17）：底部预览统一中文 + 对象树轨迹点展开/右键增删改/双击跳转

### 用户报告
- 底部四路预览窗口（Tracker 左目/右目、Scanner 相机、Scanner 视场点云）出现大量“???”并夹带英文 `L CAM DET … MATCH …`，要求修复并统一显示中文。
- 希望对象树中“轨迹点”可展开，看到每个具体轨迹点位置，并能右键进行增删改；双击可立即更新（跳转）到该轨迹点。

### 根因与整改
1. **P1 DPG 中文 “???”（字体策略）**：`sim/studio_gui.py` 对含中文的 `status_cap_val_*`、`score_val_*`、`preview_dock_summary`、`hud_*` 绑定了 Consolas 等宽字体（无中文字形）；删除这 4 类控件的 `_mono_font` 绑定，走 CJK 字体 `_caption_font`（仅纯数值行与关节数值框保留等宽）。`sim/camera_sim.py::_font` 字体链改为 `msyh.ttc → msyhbd.ttc → simhei.ttf → consola.ttf` 并缓存 `_FONT_CACHE`。`sim/capture_workflow.py::format_preview_evidence` 的 `marker` 改为“标志点”。
2. **P2 位图叠加层英文/默认字体**：`camera_sim.overlay_detections` 改为 `左目/右目 检测 n/total 匹配 n` 与 `匹配: …/无`；`sim/sensor_views.py::_draw_text` 增加 `size` 并复用 `camera_sim._font`；`render_tracker_image` 标签“无标志点/标志点 drawn/total”，`visible_ids` 语义 `None`=全部可见、`[]`=全部不可见（红）；`render_scanner_image` 改为“无工件几何”“扫描相机 三角形 N 视场 F°”；`render_pointcloud_image` 改为“视场内无点云”“扫描点云 N”。
3. **T1 轨迹点树分支**：`sim/studio_gui.py` 在场景树 `root_path` 分组后追加 `tree_tp_branch`（`tree_tp_parent_row` 含 `tree_tp_expand` 箭头按钮、`tree_tp_icon`、`tree_tp_title`；`tree_tp_rows` 容器）；`_rebuild_trajectory_tree` 逐行生成 `P01 (x, y, z)`（传感器位置 mm，`_displayed_trajectory` 在 URDF 下按 q 重投影）、肘线、箭头、选中主题与多行中文悬停提示；`_toggle_trajectory_tree`/`_set_all_tree_groups` 控制展开折叠；`_apply_tree_filter` 支持 `p03`/“轨迹点”匹配；`_apply_geometry` 同步行宽；`_apply_committed_replan`、`_apply_imported_plan`、`_load_urdf` 调用重建钩子。
4. **T2 右键菜单/双击跳转/位置编辑**：每行绑定 handler registry（右键 `button=1` 打开 `tp_context_menu`，双击 `button=0` 入队 `tp_jump:<i>`）；菜单 6 项：跳转到此轨迹点 / 更新为当前位姿 / 编辑位置… / 在此点之前插入当前位姿 / 在此点之后插入当前位姿 / 删除此轨迹点；`pump()` 中 `_pump_commands` 分发 `tp_*` 命令，`_pump_trajectory_menu` 在指针处弹出。`tp_jump` 修正 `station_count`、写 `station_index`、URDF 同步关节角、`_sync_timeline_to_station` 定位游标、更新选中/预览与提示。`tp_update_current`/`tp_insert_*` 取 `_current_pose_snapshot()`（URDF 下按 FK+flange_to_sensor，回退当前帧/站关节角）；`tp_edit_position` 打开 `tp_edit_window`（X/Y/Z mm 输入，保持朝向），应用时以当前点 q 为种子求 IK、校验关节限位并复核 FK，失败保留窗口并显示中文原因；无 URDF 时拒绝位置编辑。
5. **T3 本地编辑纯函数层与未校验语义**：新增 `sim/plan_edit.py`（无 DPG/Open3D 依赖）`replace_waypoint`/`insert_waypoint`/`remove_waypoint`，deepcopy 载荷、重算 `travel_from_prev_mm`/`total_travel_mm`、同步 `station_joint_angles`/`station_link_frames`/`coverage_payload`/`marker_visibility`；重建 8 帧/段（单点 2 帧）归一化时间轴（到达帧精确等于 waypoint 数据，`timeline_digest=sha256:…`），同步 `simulation` 块（`status=not_evaluated`、`code=local_edit`、`proof_status=local_edit`、清 `failures`）并关闭导出闸门（`allowed=false`＋`local_edit_unverified`），使 `motion_timing.waypoint_times_s` 失效，写 `trajectory_payload.local_edit{edited, revision, verified:false, last_operation, note}`；不自动导出 bundle。`_refresh_labels` 在 `diag_trajectory` 追加“（本地编辑 第 N 版 · 未校验）”、`diag_simulation` 显示 `not_evaluated` 与“阻断”。规划任务进行中、空载荷/空轨迹、删最后一点、非法参数等均 fail-closed 并给出中文提示。

### 测试期间发现并修复的实现缺陷
- **B1**：真实 DPG 下 `_rebuild_trajectory_tree` 动态创建的行组未指定 `parent="tree_tp_rows"`，会被挂到根窗口导致 `delete_item(children_only=True)`/折叠失效 → 显式指定父级。
- **B2**：行默认选中 `int(station_index or -1)` 将合法站号 0 折叠为 -1 → 改为显式转换，`None`/非法才回退 -1。

### 回归与验证
- 新增 `tests/test_t65_trajectory_points.py`（35 例，含自包含记录型 fake DPG、`plan_edit` 纯函数与真实 bundle 往返、Studio 树/菜单/跳转/IK 编辑/筛选/几何/刷新标签/重建钩子，以及 Part A 中文叠加与字体策略守卫）；更新 `tests/test_t33_capture_wizard.py`、`tests/test_t35_preview_focus.py`、`tests/test_t40_perf_acceleration.py`、`tests/test_t59_ui_redesign.py` 断言。
- 定向测试（t09/t11/t17/t30/t33/t35/t38/t40/t59/t63/t64/tracker_preview_convention/t65）**331 passed**；全量 pytest **1988 passed, 2 skipped**（约 73 s）。

## 第三十八轮（2026-12-17）：工业零件规划测试迭代十一（flange_housing）

### 实测
- `flange_housing.stl`（2,498 面 / 3,983 点），`--part-offset 320,-130,36`（世界 x228…412/y-221.9…-38.1/z36…136）；`parametric_feature` 4 目标：PATCH 24×28→9 点、PATCH 30×10→6 点、CIRCLE r47.5→24 点、CYLINDER r55 长 12→96 点，合计 135 点。阈值 0.3 初始三档位均 exit3 COVERAGE_SHORTFALL（实测 0.288889=39/135）。整改后可达成基线 0.25：low/mid/high `plan-4bcad0964e26`/`plan-a93b42ece48d`/`plan-edd5463ab9b9`，均 exit0/top blocked(6 gate reasons)/valid/28 站/travel 1134.752，覆盖率 39/135、per_target [1,1,1,0]，class best_measurable=27/degraded_measurable=12/unmeasurable=96，reasons below_min_scan_distance=59/incidence_exceeded=96/ok=39/out_of_fov=96，heatmap_digest 三档均 `sha256:29505a7418f7331e2cdbb59eae279c5ff4aded9b223093e529559e430309f75c` 且=顶层 plan；0.3 阈值仍 exit3 COVERAGE_SHORTFALL（global 0.288889/target 0.3/uncovered 96）。det_a/b 除 timing.json 外 7 产物字节一致。raw 缺 offset → exit2 CONFIG_INVALID field target_spec、建议 `--part-offset 320,-130,36`。
- 整改前畸形规格：`tolerence` 静默回退默认容差使 point_count=144、plan-e0715137067c、simulation_failed、覆盖率 0.3333；`extentU_mm`/`extentV_mm` 静默回退 40×30 patch 9 点、plan-5386210241e1、blocked、覆盖率 1.0；`schema_version="2.0"` 与顶层 `seeed` 均被静默接受（exit3 COVERAGE_SHORTFALL）。

### 发现与整改
- F11-1 目标规格未知键静默忽略：`target_spec.py` 新增 `_reject_unknown_keys`（顶层/按 source_kind 逐目标/`tolerance` 三层；`difflib.get_close_matches` did-you-mean + allowed keys；`ConfigError.field` 指向首个未知键、`violations` 列全部；`_` 前缀注释键豁免）。
- F11-2 `schema_version` 未校验：新增 `_validate_document`（`load_target_spec` 与 `build_targets_from_spec` 均调用；仅接受字符串 `"1.0"`，缺省兼容；`targets` 必须为非空 list）。
- D11-1 `tolerance` 仅缺省/`None` 回退默认，非 Mapping（如 `[]`）报 `ConfigError field=target_spec.targets[i].tolerance`。
- 新增 t62 两例（未知键/schema 拒绝 + 参数化目标实件基线 39/135 等）。

### 回归与验证
- 定向 t41/t62/t12/t18 **69 passed**（22.79 s）；全量 pytest **1990 passed, 2 skipped**（78.48 s），日志 `results/verification/iteration11/full_pytest.log`；本轮产出在 `results/verification/iteration11/`（未跟踪）。

## 第三十九轮（2026-12-17）：工业零件规划测试迭代十二（structural_bracket）

### 实测
- `structural_bracket.stl`，`--part-offset 320,-130,36`（世界 x205…435/y-215…-45/z36…114），`cad_face` 4 目标：CAD_FACE 6 点 + CAD_FACE 4 点 + CAD_POINT 3 点 + CAD_HOLE（r14/l16，16 角×3 层）48 点 = 61 点。
- 整改前：总点数仅 26（CAD_POINT 被扩成 12 个 `cad:CAD_FACE:` 网格点、CAD_HOLE 仅 4 个平面点法向 [0,0,1]）；阈值 0.25 三档位 exit0 blocked `plan-195f3ef821c6`/`plan-3faa326a237b`/`plan-fee99ee0a342`，覆盖率 14/26=0.5385；零向量探测：normal_hint [0,0,0]→exit0 blocked plan-941a63e2abe0 法向回退 [0,0,1]，axis [0,0,0]→exit0 blocked plan-43355edcc7c2，sensor_hint [0,0,0]→exit3 COVERAGE_SHORTFALL 覆盖率 0 plan-8a9b3af13f4d。
- 整改后基线（规格+CLI 阈值 0.15）：low/mid/high `plan-acc4b713a0ef`/`plan-bc237a616978`/`plan-3a740e6fecc4`，均 exit0/top blocked(6 gate reasons)/valid/28 站/travel 1134.752；point_count=61；覆盖率 10/61=0.163934、per_target [0.5,1,1,0]；class best_measurable=9/degraded_measurable=1/unmeasurable=51；reasons incidence_exceeded=48/occluded=2/ok=10/out_of_fov=51/projector_out_of_fov=2/projector_shadowed=3；三档 heatmap_digest 均 `sha256:700c5f1863746751af7037b6579e3a768f14320cccd245d4b718bc222c635604` 且=顶层 plan；warnings policy_stopped_early / coverage_certificate_stations_appended count=19 / collision_proof_partial。0.25 规格 exit3 COVERAGE_SHORTFALL（global 0.163934/target 0.25/uncovered 51）。零向量三例均 exit2 CONFIG_INVALID，field `target_spec.targets[0].normal_hint`/`.axis`/`.sensor_hint`，violations message `zero vector cannot define a direction`。det_a/b 除 timing.json 外 7 产物字节一致；raw 缺 offset → exit2 CONFIG_INVALID field target_spec、消息列 61 目标、建议 `--part-offset 320,-130,36`。
- 样本几何：CAD_POINT 3 样本坐标=规格支撑点、法向 [0,0,1]、id `cad:CAD_POINT:`；CAD_HOLE 48 样本 z∈{{57,65,73}}、半径均 14.0、`dot(n,radial)=-14`、id `cad:CAD_HOLE:`。

### 发现与整改
- F12-1 `cad_face` 的 `kind` 覆盖只改标签不驱动采样：改为解析 `kind` 先校验（cad_face 仅允许 CAD_FACE/CAD_HOLE/CAD_POINT，否则 ConfigError field=target_spec.targets[i].kind 并列出允许值），在构造 `CadFeatureSelection` 时写入 `selection.kind`，C++ `FromCadFeature` 真正走 CAD_POINT/CAD_HOLE/CAD_FACE 分支；point_cloud/parametric 保留标签覆盖语义。
- F12-2 零方向向量静默回退 +Z/+X：新增 `_direction(value, field)`（`_vec3` 类型校验 + 模长≤1e-9 报 ConfigError），用于 cad_face `normal_hint`/`u_direction`、point_cloud `sensor_hint`、parametric `axis`/`u_direction`；缺省默认向量不变。
- D12-1 `--target-coverage` 仅引导规划器，仿真/导出闸门使用规格 `tolerance.coverage_threshold`（CLI 有提示）；本轮同步规格与 CLI 阈值（可达成 0.15，另留 0.25 规格验证真实 COVERAGE_SHORTFALL）。

### 回归与验证
- 新增 t62 三例：`test_target_spec_cad_face_kind_routes_sampling_and_rejects_bad_kind`、`test_target_spec_rejects_zero_direction_vectors`、`test_cli_structural_bracket_cad_face_targets_baseline`；定向 t62/t41/t12/t18/measurability_chain **95 passed**（26.26 s）；全量 pytest **1993 passed, 2 skipped in 82.87s**，日志 `results/verification/iteration12/full_pytest.log`；整改前读数留档 `results/verification/iteration12/before_fix_evidence.md`。

## 第四十轮（2026-12-17）：工业零件规划测试迭代十三（bearing_608zz）

### 实测
- `bearing_608zz.stl`，`--part-offset 320,-130,36`（世界 x309…331/y-141…-119/z36…43）；`point_cloud_region` 8 点朝上 ROI（0.5 mm/0.35 rad/阈值 0.6）。三档基线均 exit0/top blocked(6 gate)/valid/28 站/travel 1134.752218337393，覆盖率 1.0（8/8）、per-target [1.0]、class best_measurable=8、reasons ok=8，heatmap_digest 三档均 `sha256:71b7d08a490bd0fd327f3631599b60d83ced34b298fd52cd6e1ac2a7c3b322ae` 且=顶层 plan；plan low `plan-74bc556c689c`/mid `plan-6027f33716b7`/high `plan-ed7d424e2032`；scanner_capability id area_structured_light/source scanner_preset/status simulation_assumption/calibration simulation_ideal；det_a/b 除 timing.json 外 7 产物字节一致。
- scanner-template 生命周期：list 空库；new 空白草稿 bearing_draft 与 preset 副本 bearing_preset；copy→bearing_copy；edit 补丁 /model_name TODO_CONFIRM→608ZZ bench scan；import/export/save/list 均 exit0；冲突编辑 v2 后 save → exit2 TEMPLATE_CONFLICT（different semantics，diff /model_name）；仅 --overwrite → exit2 TEMPLATE_CONFLICT（changed on disk after this template was loaded from it，stale-source 守卫）；--overwrite --force → exit0，库文件 model 608ZZ bench scan v2、config_version 2、modified_by tester。
- 整改前 edit 补丁错误：缺失补丁 → exit5 INTERNAL `FileNotFoundError: … no_such_patch.json` details.stage=cli.main；截断 JSON → exit5 INTERNAL `JSONDecodeError: Expecting ',' delimiter: line 1 column 30`；数组补丁 → exit2 CONFIG_INVALID field patch。整改后缺失/截断 → exit2 CONFIG_INVALID（message `patch file not found: no_such_patch.json` / `edit_patch_broken.json: invalid JSON (...)`，details stage=scanner-template.edit、field=文件名、path）；BOM 补丁 utf-8-sig 可编辑成功。
- run --scanner-template：preset 克隆 bearing_preset 跑 mid → exit0 blocked plan-6027f33716b7（与默认预设相同）、1.0（8/8）、28 站、heat 摘要一致，scanner_capability id bearing_preset/source scanner_template；sensor_type 不匹配（multi_line）→ exit2 CONFIG_INVALID field scanner_template.sensor_type expected area_structured_light/actual multi_line_structured_light；空白草稿 → exit2 CONFIG_INCOMPLETE missing 10 项（fov.horizontal_deg/vertical_deg/working_distance.min/max/best/min_scan_distance/dof.near/far/incidence.max_deg/resolution.point_spacing_mm）scanner_id bearing_copy；缺失模板 → exit2 CONFIG_INVALID field no_such_template.json + path。

### 发现与整改
- F13-1 `cli.py` 新增 `_read_scanner_patch(path)`：utf-8-sig 读取，捕获 FileNotFoundError/UnicodeDecodeError/OSError/ValueError → CliError CONFIG_INVALID（details stage=scanner-template.edit、field=文件名、path），数组补丁仍由 edit_template 报 CONFIG_INVALID field=patch。
- D13-1 `scanner_templates.py` 新增公开 `rebase_source_digest(template, directory=None)`（仅将 audit.source_digest 重新基准化为库文件当前摘要，不改语义/校验/摘要）；CLI `scanner-template save` 新增 `--force`（配合 --overwrite 接受来自其他源文件的编辑结果；不跳过校验）；stale-source 守卫默认不变。

### 回归与验证
- 新增 t62 两例（`test_cli_scanner_template_edit_patch_errors_and_force_overwrite`、`test_cli_bearing_608zz_scanner_template_baseline`）；定向 t62+test_scanner_templates+t05_cli+t14_rl_policy **158 passed**（52.71 s）；全量 pytest **1995 passed, 2 skipped in 87.45s**，日志 `results/verification/iteration13/full_pytest.log`；整改前矩阵留档 `results/verification/iteration13/before_fix/`。

## 第四十一轮（2026-12-17）：工业零件规划测试迭代十四（battery_tray）

### 实测
- `battery_tray.stl`，`--part-offset 395,-320,36`（世界 x75…715/y-565…-75/z36…133）；`point_cloud_region` 16 点（复原自迭代四 bundle 采样坐标，0.5 mm/0.35 rad，阈值 0.3 与 0.6 两份规格）。三档基线均 exit0 blocked(6 gate)/valid/28 站/travel 1134.7522182183397，覆盖率 0.3125（5/16）、per-target [0.3125]、class best 3/degraded 2/unmeasurable 11、reasons below_min_scan_distance 11/incidence_exceeded 6/ok 5/out_of_dof 7/out_of_fov 11/projector_out_of_fov 1，三档 heatmap_digest `sha256:d0553f7da9111e11f89a003f5cb033121c5f98c4c4f70386fc0749c5ca8501bc`；plan low `plan-5ddbfa7d2c00`/mid `plan-c6649af301ef`/high `plan-0a0790fbc5ea`（与迭代四一致）；det_a/b 除 timing.json 外 7 产物（含 plan_bundle.json/scene.png）字节一致。0.6 阈值 → exit3 COVERAGE_SHORTFALL（global 0.3125/target 0.6/uncovered 11 点 p0000/p0001/p0002/p0003/p0004/p0006/p0008/p0009/p0012/p0014/p0015）。
- `--require-exportable`：exit3 EXPORT_BLOCKED，details.blocking_reasons 6 项、gate_code SIMULATION_FAILED、plan_version plan-c6649af301ef、warnings [simulation_passed_approximate, collision_proof_approximate]、artifacts 7 项引用存在；out 目录 8 文件（含 scene.png），report.json status=blocked/export_gate.allowed=false/覆盖率 0.3125。
- `--set` 探针（整改前）：`cell.scene.tolerence_mm=0.1` → exit0 applied（combined 61e07e930a48…）；`cell.scene.extra_note.hello=world` → exit0 applied（d37930773780…）；`cell.scene.link_radii_mm.0=70` → exit0 applied（0355b6cfad01…）；`cell. scene.candidate_pose_count=8` → exit0 applied（a326f6a4c944…）；`--set candidate_pose_count=8` 与 `=6` 重复 → exit0 两个都记入 applied、实际生效 6（e3eed687e8b5…）；`--part-offset 395,-320,36` + `--set translation=[320,-130,36]` → exit0 blocked plan-c6649af301ef（combined e549483946db… 与 tray_mid 相同，两个 override 并列记录）。值类型探针（bad int/NaN/Inf/bool/float/neg/empty/len2/max_planning_time_s NaN）均 exit2 CONFIG_INVALID 对应配置路径（整改前即如此）。
- `validate`：基线状态 ok combined 611a5fb5b4b9…；`--set` 工件三键后 applied 3 项、workpiece.translation_mm [395.0,-320.0,36.0]、combined 43f996092be2…、mesh_path 解析为 configs/tests/data/battery_tray.stl（相对配置目录）；`--set sensors.active_sensor=multi_line_structured_light` → sensor resolved multi_line/source config。
- `--set cell.scene.candidate_pose_count=8` 运行 → exit3 COVERAGE_SHORTFALL、candidate_count 8、global_coverage 0.25、target_coverage 0.3、infeasible true、warnings policy_stopped_early / coverage_certificate_stations_appended count=3 / coverage_shortfall / collision_proof_partial；纯 `--set cell.scene.workpiece_translation_mm=[395,-320,36]`（无 --part-offset）→ exit0 blocked plan-c6649af301ef（与 tray_mid 同），applied_overrides 3 项。输入指纹 12 键（backend cpu-ref-v1/planner inspect-studio-0.1.0/seed 42/cell_environment sha256:5942a559…/target_spec sha256:ea13dc59…/workpiece sha256:c4131a18… 等），low/high 与 mid 仅 fidelity_digest 不同；reproducibility 声明 5 确定性产物 + timing.json 非确定性；value_sources 逐项 origin/source/value。

### 发现与整改
- F14-1 `config.py` 新增 `_collect_override_targets`（从四份已加载文档收集合法数据路径，跳过 `_` 前缀与根 schema_version）+ `_OPTIONAL_OVERRIDE_PATHS`（cell.scene.workpiece_translation_mm）+ `_override_suggestions`（同父叶名优先、全路径 0.8 回退）；`apply_overrides` 未知键报 CONFIG_INVALID field=overrides[i]（violations[0] 含 path/suggestions），只读键报 targets read-only configuration key，容器替换非对象报 field=dotted，列表下降文案改为 cannot descend through the list … replace the whole list instead，保留标量下降 field=<scalar path>；`parse_override` 拒绝含空白字符段（field=overrides[i].path）。整改后 `tolerence_mm` → field overrides[0] path cell.scene.tolerence_mm suggestions []；`candidate_pose_cnt` → did you mean 'cell.scene.candidate_pose_count'?、suggestions 1 项；`cell. scene…` → field overrides[0].path；`_note`/`schema_version` → read-only；`cell.scene=oops` → field cell.scene；`robot.collision.link_radii_mm.0=70` → field robot.collision.link_radii_mm 列表文案。
- F14-2/D14-1 `apply_overrides` 增加规范 JSON 签名去重：同路径不同值报 CONFIG_INVALID field=overrides[i]（violations[0] path/first_override/second_override，消息 override #1 conflicts with override #0 on …）；相同值重复允许且只应用一次。整改后 set_dup/set_conflict_dup → exit2 CONFIG_INVALID field overrides[1]；tray_override_wrong → exit2 CONFIG_INVALID field overrides[1]（320,-130,36 vs [395.0,-320.0,36.0]）；set_identical_dup → exit0。
- D14-2（未改动）：config-relative mesh path 解析；整数/浮点 JSON 文本导致 combined_digest 不同而 input_fingerprint/plan_version 相同。

### 回归与验证
- 新增 t62 两例（`test_apply_overrides_rejects_unknown_readonly_and_conflicting_paths`、`test_cli_validate_set_errors_and_battery_tray_require_exportable`）；定向 t62+test_t05_config+test_t05_cli+test_t41_workpiece_mesh_path+test_t61_plan_export_replay_video+test_t07_studio_cli **133 passed**（56.45 s）；全量 pytest **1997 passed, 2 skipped in 92.44s**，日志 `results/verification/iteration14/full_pytest.log`；整改前探针留档 `results/verification/iteration14/before_fix/`。

## 第四十二轮（2026-12-17）：工业零件规划测试迭代十五（battery_case_tab5）

### 实测
- `battery_case_tab5.step`，`--part-offset 1582.4,-170,-296.86`；`point_cloud_region` 16 点（0.5 mm/0.35 rad，阈值 0.6 与 0.9 两份规格，`inputs/` 由 `gen_specs.py` 生成 18 个资产）。三档基线均 exit0 blocked(6 gate)/valid/28 站/travel 1134.7522182183397/point_count 16，覆盖率 0.875（14/16）、per-target [0.875]、class best 14/degraded 0/unmeasurable 2、reasons ok 14/out_of_fov 2/occluded 1/projector_shadowed 2，三档 heatmap_digest `sha256:37fb31c8ae590967d2dfbb79c483d40407cedac485ed632dae83c5b197d8b90f`；plan low `plan-a38ebd35a023`/mid `plan-736f5354644c`/high `plan-5741d706d3bb`（与迭代五一致）；det_a/b 除 timing.json 外 8 产物（含 plan_bundle.json/scene.png）字节一致；整改前后基线一致且不带 --plan-video 无 plan_video 键。0.9 阈值 → exit3 COVERAGE_SHORTFALL（global 0.875/target 0.9/uncovered p0005/p0012 `pcd:PCD_REGION:56ee401c9f415397:`、warnings 含 coverage_shortfall/infeasible true/artifacts 7 项）。
- `--plan-video`（整改前）：gif 成功仅日志 “plan video written: … (200 frames, 960x600)”，stdout/report/bundle 无视频字段；mp4（无 ffmpeg）日志 “plan video skipped: PlanVideoError…” 仍 exit0 blocked；mov 回退 gif；fps 0→8.0、nan→1.0（200 s）、inf→duration_s 0、-4→1.0 全 exit0；`blocker.txt/preview.gif`（父路径是文件）FileExistsError 被吞 exit0。replay（整改前）：gif 成功（width640/height400/fps4/duration 50.0，stdout 有 video，replay_summary.json/summary.md 无视频信息）；mp4 → exit2 CONFIG_INVALID stage replay.video；mov → gif；`--fps 0`→8.0、`--fps nan`→1.0/200s、`--width -5`→320 均 exit0；`--out blocker.txt` → **exit5 INTERNAL FileExistsError stage cli.main**；missing bundle → exit2 PLAN_BUNDLE_MISSING。calibrate（整改前）：ok tsai_lenz t(35.5234,-9.8341,120.5914) max 0.3658/median 0.1938；outlier tsai_lenz+outlier-filtered outliers[6] t(35.5500,-9.8319,120.5774)；nofilter median 4.1172 max 40.1647 warning 4.12mm；`--exclude -1` exit0 静默无效；eye_to_hand → procrustes t(0,0,0) median 290.0346 rotation_spread 174.14 warning 290.03mm；two/bad_item/bad_json/missing_file exit2 CONFIG_INVALID；**NaN/长度2/文本/标量位姿 → exit5 INTERNAL ValueError stage cli.main**；`--out` 父目录缺失（out_nested、nofilter 外）或指向目录 → **exit5 INTERNAL stage cli.write_result**。quality（整改前）：fit fitted effective 0.759639 observed 0.758553 weights {bias 1.1223,distance -0.5571,incidence 0.4101,intensity 1.5408}；nofit builtin_prior effective 0.775784；**裸列表 → CONFIG_INVALID “measurement samples must contain a JSON object”**；`--no-fit` + 字符串 valid → **exit0 observed 1.0**；fitted 字符串 → CONFIG_INVALID “needs both valid and invalid samples”；empty/three/all_valid/missing 各按既有文案 CONFIG_INVALID；`--out` 父目录缺失/目录 → exit5 INTERNAL cli.write_result。

### 发现与整改
- F15-1/D15-1（`python/inspect_studio/cli.py`、`plan_video.py`）：新增 `_render_run_plan_video(payload,path,fps)`（捕获 PlanVideoError/OSError → `{status:"failed", requested_path, path:null, format, error, error_type}`，日志 `plan video failed: …`；成功 `{status:"rendered", requested_path, **summary}`）；`_command_run` 在 export_payload 后渲染、build_report 后注入 `report["plan_video"]`（stdout/report.json/plan_bundle 三处一致），删除旧吞异常块；有效轨迹视频失败在 EXPORT_BLOCKED 之后抛 CONFIG_INVALID（stage run.plan_video、field video.path、path/error/error_type/plan_version/plan_video/artifacts）；EXPORT_BLOCKED 与不可行分支 details 附 plan_video。render_plan_video 返回加 `duration_s`（GIF 用实际 frame_count*duration_ms/1000）与 `frame_delay_ms`（MP4 None）；未知容器仍回退 .gif 且 path/format 为真实 GIF、requested_path 保留请求值。
- F15-2（`plan_video.py`、`cli.py`）：render_plan_video 合成前校验 fps（float、有限 >0，否则 PlanVideoError “fps must be a finite number greater than 0, got …”）、width/height（int >0 否则 “width and height must be positive integers, got …x…”）、.mp4/.webm/.avi 预检 `shutil.which("ffmpeg")` 否则提前抛 “ffmpeg is required for MP4/WebM output; use .gif or install ffmpeg”；写入段（mkdir/保存/ffmpeg）OSError 包装为 PlanVideoError “cannot write plan video to …”；保留正向尺寸下限 320×240（studio_gui 800×500、self_audit 160×120 依赖）。cli 新增 `_video_fps_option(value,flag)`（CONFIG_INVALID field video.fps、flag、value=str(value)）与 `_video_dimension_option(value,flag)`（field video.<flag 去-->、flag、value=str(value)）；`_command_run` 顶部校验 --plan-video 非空白、非目录（field video.path）与 --video-fps；`_command_replay` 渲染前校验 --fps/--width/--height；均 exit2 CONFIG_INVALID。
- F15-3（`cli.py`）：`_command_replay` 的 out_dir.mkdir 与产物写入 OSError → CONFIG_INVALID（stage replay.out、field out、path），视频异常仍 stage replay.video；`replay_summary.json` 增 `video`、`summary.md` 增规划视频行；新增 `_read_json_value(path,label)`（OSError/ValueError → CONFIG_INVALID stage=label path），`_read_json_document` 复用并要求 dict；`_write_result(path,payload,*,stage)` 自动 `target.parent.mkdir(parents=True, exist_ok=True)`，OSError → CONFIG_INVALID（stage calibrate/quality、field out、path）；calibrate/quality 嵌套 `--out` 现 exit0 创建文件，`--out <目录>` exit2 CONFIG_INVALID。
- F15-4/F15-5/F15-6/F15-7（`sim/hand_eye.py`、`sim/measurement_quality.py`、`cli.py`）：hand_eye 新增 `_pose_vector(value,size,label,name)`（非数值 → “contains non-numeric values”，长度不符 → “must have N numbers, got M”）；`_as_matrix` 转换异常 → “must be a numeric 4x4 matrix”；`matrix_from_pose` 非映射分支 → “cannot be interpreted as a pose”，映射形式要求 x/y/z/qw/qx/qy/qz 键完整；畸形位姿全部 CalibrationError → exit2 CONFIG_INVALID stage calibrate。`_command_calibrate` 拒绝负 `--exclude`（field exclude、values）。`MeasurementSample.from_payload` 仅接受 bool 或 int 0/1，其余（“false”/“true”/2/None）ValueError “sample i.valid must be a boolean (true/false), got …”。`_command_quality` 改用 `_read_json_value` 接受裸样本数组（拟合与 --no-fit 均 exit0，与对象形式结果一致）。

### 回归与验证
- 新增 t62 两例（`test_render_plan_video_validates_options_and_preflights_ffmpeg`、`test_cli_run_plan_video_records_status_and_calibrate_quality_errors`）；定向 t05_cli+t26+t61+t63_self_audit+完整 t62 **117 passed**（68.60 s）；全量 pytest **1999 passed, 2 skipped in 104.88s**，日志 `results/verification/iteration15/full_pytest.log`；整改前探针留档 `results/verification/iteration15/before_fix/`，整改前后对照 `results/verification/iteration15/run15_summary.txt`。

## 第四十三轮（2026-12-17）：工业零件规划测试迭代十六（shock_tower_front）

### 实测
- `shock_tower_front.stp`，`--part-offset 162.5,-130,6`；`point_cloud_region` 16 点（0.5 mm/0.35 rad，阈值 0.3 与 0.6 两份规格，`inputs/` 2 个资产由 `gen_specs.py` 生成）。三档基线 `plan-ecaeebac972e`/`plan-f1defd0f75cb`/`plan-e4ab89ef3ca9` 均 exit0 blocked（`SIMULATION_FAILED`，6 条 blocking_reasons：simulation_passed_approximate、collision_proof_approximate、collision_scope_incomplete、scanner_capability_unverified、calibration_unverified、backend_parity_not_proven）/valid/28 站/travel 1134.752218337393/coverage 0.375（6/16），与迭代六一致；det_a/b 除 timing.json 外 7 产物字节一致。0.6 → exit3 COVERAGE_SHORTFALL（target 0.6/achieved 0.375/uncovered 10 个 `pcd:PCD_REGION:bf069f02db8ec52f:p0001,p0002,p0003,p0004,p0005,p0007,p0008,p0011,p0014,p0015`，artifacts 7 项）。replay 正常：digest `sha256:15791164b9bc75acb5634bb16837fee386550bad8d370ff0e9341fbbdb6db8e0`、trajectory_digest `sha256:7b064aff052bdc963731701c8e007e7f557e295dc5a925fc187baa84ee6f1fab`、timeline_digest `sha256:bb25aa69b0a7f255a206bbda6bbef0de8865934dbea4a1fc67a673594106484d`、frame_count 240/station_count 28/summary 一致、6 产物齐全、目录输入与 `--part-offset` 覆盖 `[162.5,-130.0,6.0]`、嵌套 `--out` 自动建目录；offset `1,2`/`a,b,c`/`nan,0,0` → exit2 CONFIG_INVALID field `--part-offset`；`tampered/empty_dir` → PLAN_BUNDLE_MISSING。
- 篡改矩阵（51 样本 + 11 视频探针，均重封 digest 绕过摘要校验；tamper_lib.py 生成）：原始字节（empty/truncated/bad_json/binary/not_object/nan）→ exit2 `PLAN_BUNDLE_INVALID` field file/root/payload；`raw_bom` 前 exit2 “Unexpected UTF-8 BOM” 后 exit0 reproduced。信封/摘要（kind_bad、schema_bad → PLAN_BUNDLE_VERSION、digest_missing、digest_mismatch → PLAN_BUNDLE_DIGEST_MISMATCH、payload_list、missing_trajectory/coverage_payload、trajectory_payload_list、trajectory/timeline_digest_bad、report_trajectory_mismatch）前后均正确 exit2。计数类型（整改前）：station_count/frame_count/measurement_station_count 为文本 → **3 例 exit5 INTERNAL stage cli.main ValueError int() 'abc'**；`28.9`/`28.0`/`240.9`/`240.0`/`28.9` → **5 例 exit0 静默接受**（int() 截断相等，summary 报 28/28/240）；`True` → mismatch “True != 28/240”。容器/时间轴（整改前）：frames=5、station_link_frames=7、station_joint_angles=7 → **3 例 exit5 INTERNAL TypeError 'int' object is not iterable**；frames="abc"(frame_count=3)、frames={"a":{...}}(frame_count=1) → **2 例 exit0 静默接受**（summary.frame_count=3/1）；simulation_timeline=[]/"oops" → **2 例 exit0 静默接受**（frame_count=0、timeline_digest 回退 bundle）；frames[0]="oops"/None、station_link_frames[0]=None 无视频 → 3 例 exit0 静默接受。视频渲染（整改前）：帧 payload 畸形 9 样本带 `--video --width 320 --height 240 --fps 2`：frames_scalar_entry_video / frames_null_entry_video → **exit5 INTERNAL AttributeError 'str'/'NoneType' has no attribute 'get'**；frames_link_frames_int_video、waypoints_scalar_video、obstacles_scalar_video → **exit5 INTERNAL TypeError 'int' not iterable**；scene_dataset_str_video → **exit5 INTERNAL AttributeError 'str' has no attribute 'get'**；frame_sensor_pose_bad_video → **exit5 INTERNAL ValueError could not convert string to float: 'x'**；workpiece_mesh_bad_video → **exit5 INTERNAL ValueError 'oops'**；frame_sensor_pose_str/coverage_text/time_text_video 前 exit0（GIF 字节 1654940/1654614/1619473）。整改后 77 探针：exit0 29（其中 9 个畸形载荷 exit0 稳健渲染 GIF 320×240 200/240 帧 100.0s 500ms 1587401…1663070 字节、2 个帧条目标量在 reproduce 阶段 exit2）、exit2 CONFIG_INVALID 47、exit3 1、INTERNAL 0；frame_sensor_pose_str/coverage_text/time_text GIF 字节数前后一致。

### 发现与整改
- F16-1（`python/inspect_studio/plan_bundle.py`）：新增 `_require_strict_int(value, field, label)`——仅 `isinstance(int) and not bool`，否则 `PlanBundleError("PLAN_BUNDLE_INVALID", f"{label} must be an integer, got {value!r}", field)`；用于 `simulation_timeline.frame_count`（field `payload.simulation_timeline.frame_count`）、`bundle.station_count`（field `station_count`）、`trajectory.measurement_station_count`（field `payload.trajectory_payload.measurement_station_count`），文本/浮点/整数值浮点/bool 全部 INVALID，不再 INTERNAL 或静默截断。
- F16-2（`plan_bundle.py`）：新增 `_require_sequence(value, field, label)`（None→[]；str/bytes/Mapping/标量 → INVALID “must be a list, got <type>”）；`station_link_frames`/`station_joint_angles` 顶层 + 逐项 list；`simulation_timeline` 非 None 必须 Mapping（field `payload.simulation_timeline`）；`frames` list（field `payload.simulation_timeline.frames`）且逐项 Mapping（field `payload.simulation_timeline.frames[i]`，先做 frame_count 校验再查元素）；`station_link_frames[i]` 必须 list（field `payload.station_link_frames[i]`）；`station_joint_angles[i]` 必须 list（field `payload.station_joint_angles[i]`）。
- F16-3（`python/inspect_studio/plan_video.py`）：新增 `_scene_section(payload)`（收窄 workpiece/obstacles）、`_point3(value)`（有限三元组或 None）、`_append_points(collected, values)`（过滤非数值/非 (n,3)/非有限）；`_matrix_origin` 拒绝非有限原点；`_draw_mesh` 要求 vertices/triangles 为 list/tuple、捕获转换异常、逐个 list(t) 检查长度 3、捕获 (IndexError, ValueError, TypeError)；`_draw_overlay` 守卫 link_frames 可迭代、position_mm 走 `_point3`、场景均值 try/except + 有限检查；`_render_background` 复用 `_scene_section`；`_synthesize_frames` 仅保留 Mapping 帧、安全解析 station_link_frames/station_times_s/waypoints/cumulative_coverage；`_path_and_stations` 过滤非映射 waypoint、`_point3` 校验坐标、守卫 station_link_frames；`_collect_points` 全部走 `_scene_section`/`_append_points`/isinstance 守卫；`render_plan_video` 时间戳非有限回退 `index/fps`。
- D16-1（`plan_bundle.py`）：`load_plan_bundle` 改用 `read_text(encoding="utf-8-sig")` 接受 UTF-8 BOM（与 `_read_json_value`/`sim.hand_eye`/scanner 模板一致）。

### 回归与验证
- 新增 t62 三例（`test_reproduce_plan_bundle_rejects_malformed_counts_and_containers` 14 组篡改、`test_load_plan_bundle_accepts_utf8_bom_and_replay_cli_rejects_tampered_frames`、`test_plan_video_render_tolerates_malformed_payload_sections`）；定向 t62+t61+t05_cli+t63_self_audit **99 passed**（68.34 s）；全量 pytest **2002 passed, 2 skipped in 105.05s**，日志 `results/verification/iteration16/full_pytest.log`；整改前探针留档 `results/verification/iteration16/before_fix/`，对照 `results/verification/iteration16/run16_summary.txt`；正常路径整改前后非 timing 产物字节一致。

## 第四十四轮（2026-12-17）：工业零件规划测试迭代十七（servo_futaba_s3003）

### 实测
- `servo_futaba_s3003.iges`，`--part-offset 319.2,-153.9,54.25`；`point_cloud_region` 16 点（0.5 mm/0.35 rad，阈值 0.3 与 0.6，`gen_specs.py` 生成 2 个 spec + `inputs/weights/` 48 个权重文件）。三档 rule 基线 `plan-2210bd300061`/`plan-f7985b1b10ae`/`plan-7d38c0545b35` 均 exit0 blocked/valid/28 站/travel 1134.752218337393/coverage 0.4375（7/16）；plan_version 是输入指纹（零件/规格/档位），与策略/权重无关，策略等价须以产物逐字节比较为准；det_a/b 除 timing.json 外 7 产物字节一致。0.6 → exit3 COVERAGE_SHORTFALL（target 0.6/achieved 0.4375/uncovered 9 点，artifacts 7 项）。RL 正常路径 12 例全部 exit0：default/identity/custom(mid)/note(_note)/unicode(中文 _note)/bom(utf-8-sig+恒等)/seed_max(4294967295) 产物与 rule mid 逐字节一致，custom(high) 与 rule high 逐字节一致；`valid_eps`(epsilon 0.25 seed 7) 两次 + `valid_eps_seed8`(seed 8) 三份产物彼此逐字节一致，与 rule mid 仅差 4 文件且差异仅 warning `coverage_certificate_stations_appended: count=18` vs `21`；`valid_bounds`(gain 0/travel 0/…/epsilon 1/gamma 1e-6/seed 0) exit0、travel 1134.7522182183397、与 mid 差 6 文件；整改前后合规产物字节一致。转移记录：`case_rl_transitions`/`_b`、`case_rl_weights_rec_true`、`case_rl_weights_rec_false_flag` 四者 transitions.json 逐字节一致（7 条、39,757 字节、keys action/next_state/reward/state、state 11 键、reward 有限、首三条 step_index 0/1/2）；整改前 rec_true **缺 transitions.json**。replay `case_rl_weights_out/plan_bundle.json` → exit0 reproduced=true frame_count 240。
- 权重矩阵 39 探针（37 非法文件 + missing_path + dir_as_file）。整改前：语法/形状/路径 7 例已正确 exit2 field `--policy-weights`；5 例 NaN/Infinity/10^400 → exit2 field `policy.weights_json` “invalid RL policy configuration: policy.weights_json”（not valid JSON 误导）；17 例类型/范围/种子 → exit2 field `policy.<key>`、无 violations（multi_invalid 只报首条 policy.gain）；`seed_overflow`(4294967297) → **exit0 静默回绕为 seed 1**；7 例未知键/重复键（unknown_typo/camel/snake/plain/multi/nested_unknown/duplicate_key）→ **exit0 静默接受**；`non_utf8` → **exit5 INTERNAL stage=cli.main UnicodeDecodeError 0xff at byte 0**；`rec_str + --record-transitions` → **exit0 被旗标掩盖**；rule + record/weights/missing/typo 4 例 → **exit0 静默忽略**；`--policy meta` → exit2 stage=cli.parse_args invalid choice（前后一致）。整改后 69 探针：exit0 23、exit2 CONFIG_INVALID 45、exit3 1、exit5 INTERNAL 0；未知键给出 did-you-mean（gains→gain、recordTransitions→record_transitions、coverage_delta→coverageDelta、step_cost→stepCost、epsion→epsilon，momentum/weights 无建议）+ allowed keys；multi_invalid 5 条 violations 按字段排序；non_utf8 → exit2 “is not UTF-8 text: invalid start byte at byte 0”。

### 发现与整改
- F17-1（`python/inspect_studio/policies.py`）：已知键白名单 `_KNOWN_WEIGHT_KEYS`（gain/travel/coverageDelta/stepCost/bias/epsilon/gamma/record_transitions/shaping/seed），`_` 前缀注解键保留；`_reject_unknown_weight_keys` + `_weight_key_suggestion`（`_normalise_weight_key` 去 `_`/`-` 小写匹配 + `difflib.get_close_matches(cutoff=0.6)`）；`_object_without_duplicates` 经 `object_pairs_hook` 报 “has duplicate key 'gain'”；注解键送内核前剥离。
- F17-2（`policies.py`）：`json.loads(parse_constant=_NonFinite)` 标记 NaN/Infinity/-Infinity；`_weight_violation` 对 `_NonFinite`、`float()` OverflowError（10^400）、非有限值统一报 “<key> must be a finite number, got …”；`json.dumps(..., allow_nan=False)` 保底。
- F17-3（`policies.py`）：`_validate_weight_values` 按字段排序一次列出全部 violations（“--policy-weights has N invalid value(s): …”，最多展示 4 条）；数值键拒绝 bool/非数值/非有限，travel>=0、epsilon∈[0,1]、gamma>0；seed 仅 int 非 bool 且 [0, 4294967295]（uint32 上界，杜绝 4294967297 回绕）；bool 键仅 true/false；`core.RlPolicy` 的 `InspectRuntimeError` 兜底转 `ConfigError`。
- F17-4（`policies.py`）：先校验权重文件原始 `record_transitions` 再应用 `--record-transitions` 覆盖，非法文件值不再被旗标掩盖。
- F17-5（`python/inspect_studio/cli.py`）：`transitions.json` 导出改为始终 `collect_transitions(planned.get("policies", []))`，非 None 即写；权重文件 `record_transitions: true` 无旗标亦导出，rule 策略无 transitions_json 不产生文件。
- F17-6（`policies.py`）：`read_text(encoding="utf-8-sig")` 的 `UnicodeDecodeError` 先于 `OSError` 捕获 → `ConfigError("--policy-weights is not UTF-8 text: … at byte N", violations=[invalid UTF-8 at byte N])`。
- F17-7（`policies.py`）：`--policy rule` 搭配 `--policy-weights`/`--record-transitions` 收集 violations（“requires --policy rl (the rule policy has no weights / records no transitions)”）并 `ConfigError`，两者同时给则两条 violations。
- D17-1（`policies.py`）：权重错误统一收口配置层信封——field 固定 `--policy-weights`、violations 逐字段 `{field, message}`，与 `target_spec`/`config` 校验信封一致。

### 回归与验证
- t62 新增 3 例（`test_make_policy_validates_rl_weight_fields_strictly`、`test_make_policy_rule_rejects_rl_only_options`、`test_cli_rl_weight_errors_and_weights_driven_transition_export`，44 个测试/2841 行）；定向 t62+t14_rl_policy+t61+t05_cli+t63_self_audit **115 passed in 74.32s**；全量 pytest **2005 passed, 2 skipped in 114.38s**，日志 `results/verification/iteration17/full_pytest.log`；整改前探针留档 `results/verification/iteration17/before_fix/`，对照 `results/verification/iteration17/run17_summary.txt`；合规路径整改前后非 timing 产物字节一致（唯一新增为 `case_rl_weights_rec_true` 的 transitions.json）。

## 第四十五轮（2026-12-17）：工业零件规划测试迭代十八（gantry_plate）

### 实测
- `gantry_plate.step`，`--part-offset 320,-130,36`；`point_cloud_region` 16 点（0.5 mm/0.35 rad，阈值 0.6，`gen_specs.py` 生成 16 个合法/边界 spec + `inputs/specs/` 70 个非法规格）。三档基线 `plan-328af497a062`/`plan-f2688426247a`/`plan-c7b544370779`，STL 中档 `plan-4044ed3e2ea4`，均 exit0 blocked/valid/28 站/travel 1134.752218337393/coverage 1.0（16/16）；det_a/b 除 timing.json 外 7 产物字节一致。下表面 17 点：阈值 1.0 与 0.9412 → exit3 COVERAGE_SHORTFALL（achieved 0.9411764705882353 = 16/17，uncovered 1 点 p0016，artifacts 7 项）；阈值 0.94 → exit0 blocked `plan-1beea5406aa8`。元数据/容差变体：BOM/annotated/schema_ws/schema_missing 与 case_low 逐字节一致（`plan-328af497a062`）；tol_empty 与 tol_null 逐字节一致（默认容差 `{position_tol_mm: 0.05, angular_tol_rad: 0.35, coverage_threshold: 1.0}`，`plan-921a89384736`）；tol_max(1e308) `plan-273ccf80035f`、tol_tiny(5e-324/1e-12) `plan-22d31199ad95`、tol_int_one `plan-74bd1ad85cda`，全部 exit0 coverage 1.0 28 站；整改前后非 timing 产物字节一致。
- 规格顶层 seed：整改前 3 例 exit0 但 seed 被忽略（seed7 同 mid `plan-f2688426247a`、seed_max/2p32 同 low `plan-328af497a062`，盐均 `1a141d6126fb38df`）；整改后 seed7 `plan-e2b0c6240886` 盐 `1a14006126fb0798`、seed_max `plan-7590f20ea415` 盐 `e5ebf79ed904ead0`、seed_2p32 `plan-23cd7afa729a` 盐 `1a14091426fb137d`，positions/normals 与基线完全相同（首点 `[324.1704, -130.1476, 39.02]` / `[-0.0, 0.0, 1.0]`），仅 coverage.json/plan_bundle.json/report.json 3 文件变化，scene.png/summary.md/trajectory.json/uncovered_points.json 逐字节一致。
- `--target-coverage` 边界 6 例（0/-0.1/1.0001/nan/inf/abc）前后均 exit2 CONFIG_INVALID field planner.target_coverage（abc 为 argparse stage=cli.parse_args）。`cell.seed` 11 例：-1/abc/1.5/true 前后 exit2 field cell.seed；2147483647 前后 exit0 blocked `plan-f87e352a31a6` 盐 `e9d7e9185904ead0` 产物字节一致；整改前 2147483648/4294967295 → exit5 INTERNAL `PlanInputFingerprint.seed` setter TypeError，4294967296/2^64-1/2^64/10^40 → exit5 INTERNAL TargetNormalizer/PlannerSettings TypeError；整改后 6 例全部 exit2 CONFIG_INVALID field cell.seed “must be an integer in [0, 2147483647], got X”。
- 规格矩阵 72 探针（70 文件 + missing + dir）。整改前：**14 例静默接受 exit0**（重复键 dup_tol_key `plan-d4c3cacd0071` 实际按后者 5.0 生效、dup_tolerance_key、dup_top_seed；非字符串 id_number/list/bool/object 被 str() 强转为 `targets=['123']`/`["['a']"]`/`['True']`/`["{'a': 1}"]`；非法 seed_str/str_int/neg/float/bool/overflow/null 均与 low 同 `plan-328af497a062`）；**10 例巨整数 10^400 exit5 INTERNAL `OverflowError: int too large to convert to float`**（huge_tol_pos/ang/cov、neg_huge_tol、huge_point/normal/sensor_hint/radius/extent/support）；**46 例 exit2 正确**；s_spec_missing/s_spec_dir 前后 exit2 field target_spec.path（dir 整改前误报 does not exist）。整改后 72 例全部 exit2 CONFIG_INVALID。111 探针退码：整改前 {0:35, 2:58, 3:2, 5:16} → 整改后 {0:21, 2:88, 3:2}；退码变化 30 探针 = 14 静默接受 0→2 + 16 INTERNAL 5→2；after 无 exit5；19 个非种子 out 产物除 timing.json 外 7 文件 before/after 逐字节一致。

### 发现与整改
- F18-1（`python/inspect_studio/target_spec.py`）：`_vec3`/`_number` 捕获 `float()` 的 `OverflowError` → `ConfigError`（向量 “contains a component outside the double range” violations “component must fit in a double”；标量 “must be finite” violations “value must fit in a double”）；10 个 10^400 探针从 exit5 转 exit2。
- F18-2（`target_spec.py`）：`build_targets_from_spec` 的 id 严格化——`isinstance(raw_id, str)` 且 `raw_id.strip()` 非空，否则 `ConfigError("…id must be a non-empty string, got …", field="…id", violations=[{"field": "…id", "message": "non-empty string required"}])`；新增 `_short_repr`。
- F18-3（`python/inspect_studio/config.py`）：`CELL_SEED_MAX = 0x7FFFFFFF`（最紧域 `PlanInputFingerprint::seed` 有符号 int32，ExportGate.h；`PlannerSettings::seed` uint32、`KernelParams/Config::seed` uint64、`TargetNormalizer(uint64)` 均更宽）；`cell.seed` 校验 `int 非 bool ∈ [0, CELL_SEED_MAX]`，报文 “must be an integer in [0, 2147483647], got X”。
- D18-1（`target_spec.py`）：`_DuplicateKeyError(ValueError)` + `_object_without_duplicates` 作 `json.loads(object_pairs_hook=...)`，任意层级重复键 → `ConfigError("target spec has duplicate key '<key>'", field="target_spec.json", violations=[{"field": key, "message": "duplicate key"}])`（在通用 ValueError 分支前捕获）；3 个重复键探针从 exit0 转 exit2。
- D18-2（`target_spec.py`）：`_SPEC_SEED_MAX = 0xFFFFFFFFFFFFFFFF`；`_validate_document` 校验顶层 `seed` 为 int 非 bool 且 ∈ [0, _SPEC_SEED_MAX]（field `target_spec.seed`，类型错 “must be an integer in [0, …]”，越界 “must be in [0, …]”）；`build_targets_from_spec` 含 `seed` 时用 `core.TargetNormalizer(int(document["seed"]))` 否则调用方 seed；只改稳定点 ID 盐（point_ids/plan_version），positions/normals 与 coverage 不变；demo_part_targets.json seed 42 无回归。
- D18-3（`target_spec.py`）：`load_target_spec` 增加 `not spec_path.is_file()` 分支 → “target spec path is not a regular file: …” violations `not a regular file`。

### 回归与验证
- t62 新增 4 例（`test_target_spec_rejects_huge_integers_duplicate_keys_and_non_string_ids`、`test_target_spec_seed_is_validated_and_overrides_the_normalizer_seed`、`test_config_cell_seed_is_bounded_to_int32`、`test_cli_gantry_plate_spec_boundary_errors_and_seed_plan_version`，48 个测试/3164 行）；定向 t62+t12_capability_integration+t18_robustness+t41_workpiece_mesh_path+t05_config+t05_cli+t05_agent_contract+t63_self_audit+export_gate+measurability_chain+replan_invalidation+t13_object_axis_plan **326 passed in 82.14s**；全量 pytest **2009 passed, 2 skipped in 114.99s**，日志 `results/verification/iteration18/full_pytest.log`；整改前探针留档 `results/verification/iteration18/before_fix/`，对照 `results/verification/iteration18/run18_summary.txt`；19 个非种子 out 产物整改前后非 timing 文件字节一致，3 个种子用例仅 3 个含 point_ids/plan_version 的文件变化。

## 迭代十九：FANUC CRX-10iA 底座 `fanuc_crx10ia_base_link_mm.stl` + 工件侧外部轴原生可测性链

### 实测工件与配置
- 工件 `tests/data/fanuc_crx10ia_base_link_mm.stl`（STL，193.8×189.94×85 mm，本轮新零件）；摆放 `--part-offset 320,-130,36`。
- 检测规格：16 点上表面 `point_cloud_region`（`|nz|>0.6` 面积加权，z=121/119.69/119.20/118.61/118.55/111.61），法向 `[0,0,1]`，`tolerance={position_tol_mm:0.5, angular_tol_rad:0.35, coverage_threshold:0.6}`，`seed=42`；`shortfall_spec.json` 追加不可达点 `[3000,-130,121]`（17 点）。
- 工件侧轴：`robot.external_axes=[{id:table_rotary, kind:rotational, limit_min:0, limit_max:2π, enabled:true, carried_object:true, mount_pose:{position_mm:[0,0,0], orientation_wxyz:[1,0,0,0]}, grid_step:π, grid_max:4}]`；θ 网格 0/π/2π。
- 验证资产：`results/verification/iteration19/`：`gen_specs.py`、`run19.py`、`before_fix/`、`final/`、`README.md`、`run19_summary.txt`、`full_pytest.log`。

### 发现与整改
- **F19-1（Bug + 设计修改，原生覆盖报告把全部候选当证书，规划 28 站零增益补访）**：`_native_coverage_report` 原先 `selected_pose_indices = range(len(pose_objects))`，`per_pose_gain` 按 `all_pose_verdicts` 行列错位恒 0，Planner 把 28 个候选全部当"零增益证书站"补访，travel 1134.752 mm。整改（`cli.py`）：新增 `_native_greedy_stations(result, pose_count)`，对原生逐样本逐姿态判定矩阵做贪心集合覆盖；同增益时优先新增 `BEST_MEASURABLE` 更多者，再取最小姿态索引；`selected_poses`/`per_pose_gain` 与选中索引对齐。基线由 28 站收敛为：`car_door` 3 站（429.726 mm）、`flange_housing` 3 站（122.346 mm）、`structural_bracket` 2 站（111.358 mm）、`bearing_608zz` 1 站（0 mm）、`battery_tray` 4 站（323.917 mm）；轨迹级分类/原因统计随选中站变化（覆盖量不变），t62 既有断言同步更新。
- **F19-2（Bug，dispatch 契约混用导致外部轴合并 exit 5）**：`_native_coverage_report` 原把 `MeasurabilityBatchResult.dispatch`（StageDispatch 形状，含字符串 `"cpu-ref-v1"`、`null`）写入 `CoverageReport.dispatch_log_json`，`merge_coverage` 按 kernel 计数表 `int(value)` 求和崩溃。整改：写计数表 `{"measurability_sample": 样本数×姿态数}`，合并后 `axis_low.dispatch={"measurability_sample":1344}`。
- **F19-3（Bug，工件轴分片用 legacy evaluator 导致每片 0 覆盖/0 站/exit 3）**：`plan_object_axes` 在 capability 存在时仍调 legacy `CoverageEvaluator.evaluate` 评估被替换的 sensor，整改前 `axis_low` exit 3 `COVERAGE_SHORTFALL` achieved 0.0（16/16 uncovered，0 站），而顶层报告原生链显示 16 点 best_measurable 自相矛盾。整改（`object_axis_plan.py`/`cli.py`）：每片调用 `_native_coverage_report`，传入 `_transformed_target_rows` 与 `core.transform_scene_workpiece` 旋转后的场景/目标，`digest_rows` 锚定未旋转规格；legacy 仅作 `--sensors` 兼容回退。
- **F19-4（Bug，外部轴站点轴标志恒 -1 判证明不完整）**：`_native_measurability`/`_native_measurability_axis` 原写 `axis_flag = -1 if external_axis_values else 1`。整改：新增 `_axis_flag_for_waypoint(scene, waypoint)` 按 `scene.axes` 中 `carried_object` 轴校验轴值有限且在 `[limit_min,limit_max]`：有效 1、越界/非数 0、长度不匹配 -1。
- **F19-5（Bug，合并时选站索引按枚举局部序号改写）**：`merge_coverage` 原用 `visible[int(local)]` 映射选中姿态索引；整改为 `visible[int(pose_index)]`，`_as_payload` 无 `visible_indices` 时回退长度取最大选中索引 +1。
- **F19-6（Bug + 设计修改，空方向切片毒化合并 valid/警告）**：θ=π 旋转后目标几何上 0 可测样本，该分片轨迹 `valid=false`，原 `merge_trajectories` 以 `AND_k valid` 与拼接全部警告使整体 plan exit 3。整改（`object_axis_merge.py`）：新增 `_slice_is_empty`（测量站 0、无 `is_measurement` 点、分片覆盖全 False）；仅对非空分片取 `valid=AND`、warnings 与 collision proof，空分片跳过并追加 `axis_slice_skipped: orientations with no measurable target: [[3.141592653589793]]`。设计 07 A4.2 合并规则据此修订。
- **F19-7（Bug，单站静止轨迹碰撞标志 -1 → 原生链与仿真覆盖 0）**：贪心后 `bearing_608zz` 仅 1 站，轨迹 `segments=[]`，`collision_flag=-1` 使原生链覆盖 0、C++ 仿真 240 帧全不可测 → `simulation_failed / COVERAGE_SHORTFALL / 0.0`。整改：Python `_native_measurability`/`_native_measurability_axis` 与 C++ `Simulation.cpp` 对 `segments.empty()` 的静止单站轨迹将碰撞证明标志置 1（站点无碰由 Planner 的 `stationConfigurationFree` 折入 `trajectory.valid` 负责）。
- **F19-8（Bug，C++ 仿真帧对工件侧轴做错变换且轴标志恒 -1）**：`Simulation.cpp` 帧循环把轴值交给 `context.robot.applyExternalAxes(fkPose, ...)` 加在传感器侧（工件侧轴不在 `KinematicChain`，轴值丢失），且 `axisFlag = values.empty() ? 1 : -1` 使所有带轴值帧判不可测，仿真覆盖恒 0.0。整改（`cpp/src/Simulation.cpp`，已重建 `inspect_core`）：`hasWorkpieceAxes` 时逐帧校验轴值、`WorkpieceObjectTransform` 旋转 `scannerSamples` 位置/法向并 `TransformSceneWorkpiece` 场景后再 `EvaluateMeasurability`，`axisFlag=1/0`，`frame.sensorPose` 保持 FK 推导；`axis_low`/`axis_mid` 仿真均 `passed_approximate / ok / 1.0 / 240 帧`，帧轴值 0→2π 连续插值。
- **F19-9（Bug，指纹读取溯源块导致机器人/轴/工具不进 plan_version）**：`fingerprint_from_run` 从 `LoadedConfig.to_dict()`（溯源块，无 `robot`/`tracker`）读取 → `robot_tool_digest`/`tracker_digest` 恒为空摘要，外部轴/机器人/工具/跟踪器改动不改变 `plan_version`。整改（`fingerprint.py`）：优先使用 `config.documents`（四份已解析文档），`to_dict()` 仅作外部适配器兜底；`base_low=plan-75d5b7c23a76`、`axis_low=plan-af793df26473`，`cell_environment_digest` 随轴配置变化。
- **F19-10（设计完善，零站不可行轨迹丢失摆放提示）**：最小选站后原始摆放 `flange_housing` 原始网格在原点、目标不可测且 0 站 → 无碰撞段，`_workpiece_placement_hint` 不再触发，`test_infeasible_run_logs_placement_hint_to_stderr` 丢 `placement_hint`。整改（`cli.py`）：新增 `_workpiece_bounds`/`_workpiece_base_clearance`/`_workpiece_overlaps_base_keepout`；零站且摆放 AABB 侵入基座禁区（r=70+5 mm）时仍按原提示逻辑输出 `WORKPIECE_AT_ORIGIN` / `WORKPIECE_OVERLAPS_ROBOT_BASE`（纯函数 `blocked=[]` 契约保持不变）。

### 验证矩阵（`results/verification/iteration19/run19_summary.txt`）
- `base_low`（无轴 low 0.6）：exit0 blocked `plan-75d5b7c23a76`，2 站/travel 38.1616/覆盖 1.0/sim passed_approximate 1.0。
- `axis_low`（轴 low 0.6）：exit0 blocked `plan-af793df26473`，4 站/travel 114.4849/覆盖 1.0（16/16 best）/`authority=native_measurability`/`selected_pose_indices=[17,22]`/`per_pose_gain=[2,14]`/`dispatch={measurability_sample:1344}`/`hex` `sha256:ad5dec6d…`、`target_spec sha256:560b54f7…`、`sampling sha256:88d4ed6a…`；warnings `collision_proof_partial` + `axis_slice_skipped`；sim `passed_approximate/ok/1.0` 240 帧；轨迹轴值 `[[0],[0],[2π],[2π]]`。
- `axis_mid`（轴 mid）：exit0 blocked `plan-ad4183489fc4`，4 站/覆盖 1.0/sim passed_approximate 1.0。
- `axis_compat_low`（轴 + legacy `--sensors configs/sensors.json`）：exit0 blocked `plan-e7d035cbef56`，2 站/覆盖 1.0/`source=legacy_sensors`/`compatibility_mode=true`/分类不可用/`axis_slice_skipped`/sim passed_approximate 1.0。
- `axis_require_exportable`：exit3 `EXPORT_BLOCKED`，`gate_code=SIMULATION_FAILED`，6 条 gate reasons，`plan-af793df26473`。
- `shortfall_low`（17 点含不可达点，阈值 1.0）：exit3 `COVERAGE_SHORTFALL`，achieved 0.9411764705882353=16/17，uncovered `…:p0016`。

### 回归与验证
- `tests/test_t62_industrial_planning_iterations.py` 新增 6 例（48 → 54 测试）：`test_cli_fanuc_base_link_workpiece_axis_native_measurability`、`test_fanuc_axis_legacy_sensors_and_require_exportable_envelope`、`test_native_greedy_stations_prefers_best_quality_and_skips_zero_gain`、`test_axis_flag_and_single_station_native_collision_flags`、`test_merge_coverage_maps_slice_local_selection_and_skips_empty_slice`、`test_fingerprint_from_run_reads_resolved_documents_not_provenance`。
- 全量 pytest：**2015 passed, 2 skipped in 126.47s**，日志 `results/verification/iteration19/full_pytest.log`；中途 9 failed 记录留档 `before_fix/full_pytest_intermediate.log`；整改前 `axis_low` 矛盾证据留档 `before_fix/axis_low_out/`，legacy 对照留档 `before_fix/axis_compat_out/`。

## 扫描区域高亮异常修复（五轮迭代，2026-12-17）

### 现象与复现
- 用户截图反馈：末端 Scanner 在待测零件表面的扫描区域高亮异常，未观测区域也高亮。
- 复现：`inspect_studio run --config configs/cell.json --studio --urdf configs/demo_arm.urdf`，`INSPECT_STUDIO_Q="140,72.5,-86,-91.3,10.6,-124.1"`（Scanner 在默认工件上方约 390 mm 斜向下，FOV 仅覆盖顶面中央）；启动默认位姿整件 `behind_sensor`。
- 画面证据/量化：`results/verification/scan_highlight/`（`iter0_partial.png` 对比 `iter1/after.png`、`iter5/final.png`；`analyze.py`/`snapshot_stats.json`）：高饱和紫色/品红（旧原因色）5661 → 448 像素，琥珀色（有效高亮）1992 → 4436；`iter1/after.png` 与 `iter5/final.png` 逐像素一致（maxdiff=0）。

### 五轮迭代
1. **第 1 轮（默认高亮语义）**：根因 `_apply_scan_colors` 无条件用 `vertex_colors_by_reason`，把整件按拒绝原因着色（灰/紫/黄/红）；`COLOR_UNSCANNABLE` 为暗 slate。整改：`scan_coverage.COLOR_UNSCANNABLE` 与 `visualizer.COLOR_WORKPIECE` 对齐为 `(0.78,0.78,0.80)`，`vertex_colors` 仅对 coverage>0 渐层到琥珀；`studio_gui._apply_scan_colors` 默认改走 `vertex_colors(result.coverage)`。测试 `test_iter1_*`（3 例）。
2. **第 2 轮（原因诊断显式化）**：`studio_state` 新增 `scan_reason_colors: bool=False` 与 action/序列化；`studio_gui` 视图页新增 `chk_scan_reason_colors`「不可测原因着色（诊断）」及说明，`_apply` 切换即时重涂缓存结果；`_apply_scan_colors` 仅在开关开启且存在 `reason_codes` 时用原因色板，否则默认覆盖色；覆盖定位提示同步。测试 `test_iter2_*`（4 例）。
3. **第 3 轮（大网格精确自遮挡）**：根因 `ScanOverlay.refine_useful` 对 >`DEPTH_TRIANGLE_LIMIT(6000)` 三角面永久跳过精确遮挡（沿用 NumPy 光栅 35 µs/面预算），10k+ 面工业件（如 `car_door_inner_panel.igs` 10378 面）凹腔/背面在视场内保持高亮。整改：新增 `RAYCAST_TRIANGLE_LIMIT=200000` 与 `_exact_limit()`（Embree 可用时至 200k，否则回退 6000），`refine_useful`/`update` 统一；detail 仅在超限/无后端时标近似。测试 `test_iter3_*`（3 例：12,482 面地板+遮挡板精档遮挡生效且阴影内 coverage=0；无 Raycast 时回退快档带 detail；小网格阈值不变）。
4. **第 4 轮（strided 未采样顶点传播）**：根因 `_reason_map` 对 >`MAX_SAMPLES(9000)` 顶点网格的未采样顶点一律填 `UNSAMPLED_CODE`（近黑），与 `_coverage_maps` 插值覆盖矛盾并形成暗洞。整改：`_reason_map(probes, codes, vertex_count, triangles, coverage)` 沿三角邻接边迭代（≤64 轮）传播已采样原因桶，并把插值 coverage>0 的顶点强制 `COVERED_CODE`；孤立无邻才保留未采样。测试 `test_iter4_*`（3 例：100×100 网格无暗洞/半面可测逐顶点一致；默认色左侧中性右侧琥珀；孤立顶点仍保留未采样）。
5. **第 5 轮（位姿变化法线同步）**：根因 `_apply_scan_colors` 拓扑不变只改 `mesh.vertices`，未重算法线，转台/工件 Gizmo 旋转后光照仍按旧朝向。整改：更新顶点后调用 `mesh.compute_vertex_normals()`。测试 `test_iter5_moving_workpiece_recomputes_overlay_normals`（旋转 90° 后法线由 (0,0,1)/(0,-1,0) 正确跟随）。

### 回归与验证
- `tests/test_scan_highlight_iterations.py` 新增 14 例（内部分轮注释）。
- 定向：新文件 + t19+t23+t54+t22+t40+t17 **209 passed**；全量 pytest **2029 passed, 2 skipped in 164.71s**，日志 `results/verification/scan_highlight/full_pytest.log`。
- 各轮日志 `results/verification/scan_highlight/iterN/pytest.log`；总述 `README.md`、`snapshot_stats.*`；前 4 轮快照沿用同 pose 基线 `iter0_partial.png`/`iter1/after.png`，最终 `iter5/final.png`。

## UI/UX 三轮迭代升级（2026-12-17）

参考：用户提供的微信文章链接内容不可访问；方案按工业级三维测量软件
（Hexagon / Vi3D / Verisurf 类）通用惯例自拟，三轮均「实现 → 回归 → 归档」，
归档在 `results/verification/uiux_upgrade/`。

### 第 1 轮 — 操作效率
- 视图页「场景图层」12 个平铺复选框 → 3 组（测量对象 / 机器人系统 / 标注与辅助），
  组表固化在 `studio_ui.LAYER_GROUPS`（纯数据，测试钉住覆盖唯一性）；
  每组「开/关」批量按钮经 `layers:<组>:<0|1>` 队列由 pump 调
  `_apply_layer_group`，与单个复选框走同一 `layer` action。
- 新增 F3（聚焦选中，复用 `rail:focus_selection`）与 F4（切换右侧面板，
  复用 `_toggle_side("panel")`）；帮助窗口同步。

### 第 2 轮 — 反馈质量
- 诊断页 14 行平铺 → 三段折叠（规划与覆盖 / 扫描证据 / 界面状态），
  `diag_*` 标签全保留，t11/t65 钉住的整行值不变。
- Inspector 增加「类型」行（`_scene_subsystem` 按场景树根块解析子系统）
  与「⊕ 聚焦选中」按钮（同 F3 命令路径）。

### 第 3 轮 — 视觉统一 + 状态反馈
- 工具轨激活态：Gizmo 开启时对应按钮用 `studio_theme_rail_active`
  （accent_soft 底 + accent 字，不新增色相）；判定纯函数
  `studio_ui.rail_active_commands`，刷新走 `_sync_rail_modes`。
- 面板说明文字统一走 `_hint_line()`（caption 字体 + dim 主题）。
- 状态栏 6 个胶囊各配 tooltip（`_STATUS_CAPSULE_TIPS`）。

### 回归与验证
- `tests/test_uiux_iterations.py` 23 例；全量 `results/verification/uiux_upgrade/full_pytest.log`。
- 未决：参考文章不可访问，若用户后续给出原文再对齐其具体风格。

## UI/UX 三轮迭代升级 · 参考 ABB IRB 5400-22 交互式三维工程百科（2026-12-17）

参考：`D:/产品资料/【AWS Quick】ABB IRB 5400-22 喷涂机器人工业控制系统 ·
交互式三维工程百科.html`（文章内截图 shot1 为完整软件 UI）。深色工业 HMI：
编号流程条 + 状态灯排、TCP 等宽遥测、RAPID 黑底数据终端、带时间戳事件行。
归档 `results/verification/uiux_abb_upgrade/`（含 ref_shot1.png）。

**设计取舍**：参考用 ABB 红作唯一品牌色；本项目保留蓝色 accent——工业软件
红色必须保留给故障/门禁；激活态复用 accent_soft，不新增色相。

### 第 1 轮 — 工作流步骤条 + 就绪灯组
- toolbar 下新增编号流程条 `WORKFLOW_STEPS`（01 系统装配→05 诊断评审），
  点击经 `wf:<id>` 队列切页签；当前步由 `workflow_step_for_tab` 推导，
  激活填充复用 `studio_theme_rail_active`。
- 流程条右端 4 盏就绪灯（机械臂/工件/规划/轨迹），色调纯函数
  `workflow_lamp_states(state, payload)`：空系统全灰，无效轨迹红。
- `TOP_CHROME_H` 108→142（实测路径自动覆盖）。

### 第 2 轮 — 指标卡 + 数据终端卡
- 诊断页顶部三张大数字指标卡（覆盖率/测量站点/轨迹门禁），与 `diag_*`
  行同源同值（`_sync_diag_kpis`），门禁值配色。
- 扫描证据六行收进近黑终端卡 `diag_terminal`（`studio_theme_terminal`），
  `diag_*` 标签与刷新路径零改动。

### 第 3 轮 — 视口遥测条 + 时间戳事件
- 画布 hint 行下新增 ASCII 等宽遥测行 `TCP … | STN n/m | FID …`
  （纯函数 `studio_ui.telemetry_text`；mono 字体无汉字故全 ASCII；
  TCP 与示教器同源 `RobotKinematics.tcp_pose`）。`SCENE_CHROME_H` 72→96。
- 状态栏提示升级为事件行：提示变化时盖墙钟戳（`_note_hint_change`），
  输出 `[HH:MM:SS] 提示 · F1 帮助…`；同条提示不重盖。

### 契约变更
- `test_t38::test_hint_shrinks_before_it_wraps` 的 `startswith("无法回放")`
  放宽为 `contains`（时间戳前缀为有意变更，瞬态提示不丢弃的原意保留）。
- 新增 `tests/test_uiux_abb_iterations.py` 19 例；全量见
  `results/verification/uiux_abb_upgrade/full_pytest.log`。

## 启动裁剪修复 + 预览双击弹出主画布（2026-12-17）

用户报告：启动时中央空状态卡 / 底部视图条 / 右侧面板控件显示不全；底部视图条
「双击弹出主画布」不好用。无头实测（`INSPECT_STUDIO_LAYOUT_JSON`，归档
`results/verification/uiux_startup_fix/`）复现三处裁剪：

1. 空状态卡 needs=138 但按钮底边 141 —— 求和公式低估（文字按行高排版）。
   修复：`_empty_card_height` 取 max(求和, 实测按钮底边 + 底部留白)。
2. 停靠条 tracker HUD 两行底边 236 > 面板 226 —— `DOCK_PANEL_CHROME_H=92`
   只算一行 HUD。修复：新增 `_measure_dock_panel_chrome`（实测 bar+HUD，
   常量做下限），`_MAX_PREVIEW_DOCK_H` 260→300；实测后 226→266、dock→300。
3. 右面板 chrome 公式只计 1 个间距、action bar 取常数 86 —— CJK 字体下
   「开始规划」按钮底边溢出。修复：`_joint_dock_chrome` 计 2 个间距 +
   实测 action bar。

系统性兜底：`_pump_layout` 第 4 帧强制一次 re-flow（启动布局全是常数兜底）；
新增 `_pump_chrome_drift`（2 Hz，实测 vs 已应用，漂移才 re-flow）——第一路
传感器帧让 HUD 长出第二行时自动补齐，不再永久裁剪。

预览双击弹出：视口双击 handler 先 `_preview_at` 命中预览 → `_focus_preview`
（原 tooltip 承诺「双击画面同效」但从未接线）；新增 `mvKey_Escape` →
`escape_frozen_view`（仅冻结画布时返回 3D）。新增
`tests/test_uiux_startup_fix.py` 17 例。

## 右面板宽度自适应 + Tracker 双相机放大显示（2026-12-18）

用户报告：① 面板拉宽后控件仍紧靠左侧；② Tracker 双击放大只显示一半、
取消标志点突出/编号会退出放大。归档 `results/verification/uiux_panel_pair/`。

### ① 控件随面板宽度拉伸
- 根因：`_form_row`/`_toggle_row`/Inspector 控件宽度只在构建时算一次。
- 修复：`_panel_stretch` 登记表（field/switch 两类）+ `_sync_panel_widths()`
  在 `_apply_geometry` 的 panel 分支末尾重适配；失效 item 异常吞掉。
  开关宽度 = 可用宽 - 标签列，字段 = `_row_widths` field 列。

### ② Tracker 双相机同屏放大
- `_focus_preview` 对 tracker 提升为左右双图：`_tracker_pair_image()`（各自
  显示模式 + 标志点叠加，等高对齐、6 px 暗缝拼接）+ `_fit_image_to_canvas()`
  等比 letterbox 居中（取代单图的强制拉伸）。
- 传输胶囊新增 `btn_freeze_markers` / `btn_freeze_ids`（仅 Tracker 对冻结时
  显示）；`_sync_transport` 胶囊宽度按状态加宽。
- `_toggle_freeze_overlay` 走既有 `detections`/`marker_ids` action（与工具栏
  同源），就地重渲染不退出放大；退出仅限再次双击 / Esc / 返回按钮。
- 捕获结果与 Tracker 放大互斥：`_show_capture_result` 收起开关。

### 契约
- 新增 `tests/test_uiux_panel_and_pair.py` 22 例；受影响 13 套件 297 passed。
- 未决：面板说明文本的 wrap 宽度仍按构建时计算（可读性不受影响，未纳入）。

## 视图页去重复 + Tracker 冻结条 + 全页签拉伸 + 面板层次（2026-12-18）

用户截图反馈三项。归档 `results/verification/uiux_panel_round2/`。

### ① 场景树是图层显隐唯一入口
- 视图页「场景图层」区（12 复选框 + 组批量按钮）与左树逐行重复 → 删除；
  保留树没有的能力（显示诊断 / Tracker 叠加 / 传感器预览）。
- `_LAYER_LABELS` 死数据删除；`LAYER_GROUPS` + `layers:` 队列路径保留。
- 契约迁移：t17 改断言 layer_chk_* 不得出现且 SCENE_TREE 覆盖全部图层；
  t15 清单改 tree_chk_scene_*；t19 改断言视图页无 layer_chk_*。

### ② Tracker 冻结条浮层
- 覆盖开关移入 `freeze_bar` 浮层（画布顶部居中，`_sync_freeze_bar`），
  脱离底部传输胶囊；开关语义不变（就地重渲染不退出）。

### ③ 全页签拉伸 + 层次升级
- `_PANEL_STRETCH_TAGS`（field/full/half/third/quarter）+ `_sync_panel_widths`
  逐 re-flow 重适配：仿真/规划/视图/取图/运动学五页全部接入，
  构建点移除硬编码 width。
- `studio_theme_section`（抬升底色 + accent 文字）统一应用于 `_section`；
  仿真页改为「回放控制 / 位姿得分热图」两区块。

## 自定义工件导入对话框（2026-12-18）

用户截图反馈原生文件对话框样式与深色 HMI 脱节：亮蓝标题栏、灰色方按钮、
列表被 `.git` / `.venv` 等点目录占满。归档
`results/verification/import_dialog/`（含三版实机截图与测试记录）。

### 替换方案
- 删除 `_build_tree_panel` 内的 `dpg.file_dialog`；改由 `_build_ui` 在视口
  作用域创建 `part_dialog` 自绘 modal 窗口，所有原入口（F7 / 工具栏 /
  对象树 / 空状态卡）仍调 `_on_import_part()`，tag 与回调契约不变。
- 结构上分四区：标题说明 / 路径导航（转到、上一级、项目目录）/ 搜索与
  格式筛选（含隐藏项开关）/ 四列表格（名称、类型、大小、修改时间）+ 底部
  文件名与「导入工件」「取消」。
- `_import_dialog_rows` 默认排除点开头目录，只列 `_PART_EXTENSIONS`；
  `_import_dialog_filter` 支持名称与 STL/OBJ/PLY/STEP·IGES 分组筛选，
  筛选时保留文件夹以便继续导航。
- 主题：`studio_theme_import_dialog`（深色标题栏/边框/紧凑间距）与
  `studio_theme_import_row`（中性行底、accent 选中）；文件夹标签用中性色，
  蓝色只留给扩展名与主按钮。
- 交互：单击选中、450 ms 内二次点击激活（文件夹进入 / 文件导入）；Enter
  仅在窗口打开时确认，Esc 优先关闭窗口而不是退出冻结画布。
- 验收钩子 `INSPECT_STUDIO_IMPORT_DIALOG=1`：启动即打开对话框供截图核对。

### 契约与结果
- 新增 `tests/test_uiux_import_dialog.py` 12 例；全量 `2131 passed,
  2 skipped`。
- 列宽必须用 `init_width_or_weight` + `width_fixed`，`width` 对 table
  column 无效——首版截图出现列头挤在左侧、右侧大片空白。

## 机械臂对象树单部件显隐（2026-12-18）

### 需求
- 用户反馈：场景树「机械臂」下关掉任意一个子项，整条机械臂都不可见。

### 根因
- `arm_base` / `arm_links` / `arm_tool` 三行全部绑定同一个 `arm` 图层；
  `tree_visibility` 直接写 `state.layers["arm"]`，关任一子项即关闭整层
  （`_populate_scene` 的 URDF 分支同样只看 `layers["arm"]`）。
- 末端工具行原意是 tool0 夹爪网格，但主场景按设计用 Scanner 替换了 tip
  link 网格（避免夹爪穿过扫描头），该行实际没有可控几何。

### 修复
- **状态**：`SCENE_TREE` 的 `arm_tool` 改绑 `scanner` 图层（法兰上的 Scanner
  就是末端工具，与既有 `_TREE_GIZMO_TARGET["arm_tool"]="scanner"` 一致）；
  `arm_base` / `arm_links` 保留共享 `arm` 图层（master，仍可整层隐藏），
  并新增 `state.arm_parts`（`ARM_PART_NODES = ("arm_base", "arm_links")`）。
  `tree_visibility` 对这两行写独立开关（勾选时同时恢复 master）；
  `tree_group` 同步组内图层 + 所有 part 开关；新增 `tree_node_visible` /
  `tree_group_visible` / `tree_group_any_visible`，勾选/三态/退隐统一走它们。
- **场景**：`_populate_scene` 按 URDF link 序号过滤：首 link=base、末 link=tool0
  （网格仍由 Scanner 取代）、中间=links；无 URDF 骨架归 links；隐藏某部件
  只少一组 `urdf:<link>:*`，其余 link 的 pose 绑定照常。碰撞红壳跳过隐藏
  part；`_scene_signature` 纳入 `arm_parts`；inspector 对 base/links 只统计
  本部件成员、可见性按 part；选中某 arm 行只高亮对应部件；`arm_tool` 提示
  明确控制 Scanner；状态提示改为「对象可见性已更新」。
- **整组**：分组眼睛仍一键开/关全部（arm + scanner 图层 + 两个 part）；
  部分隐藏时组行不灰、眼睛未勾选，再点一次全部恢复；「全部显示」同步恢复
  `arm_parts`。

### 验证
- 新增 `tests/test_t66_arm_part_visibility.py`（场景级：关基座只少 base、
  关连杆只少 links、关工具只少 Scanner、整组仍全关）；t17 新增 4 例
  （单部件 / 整组 / 全部显示 / 部分组态）；t56 新增隐藏部件不画红壳；
  t07/t15/t59 更新为独立开关语义。
- 全量 pytest：**2128 passed, 4 skipped**；真实 GUI 冒烟（demo 关节运动 35 s + 四路预览）无异常。

### 顺手修复：plan_version 不再依赖检出路径（t62 4 例）
- 本机干净 HEAD 上 t62 有 4 例 `plan_version` 硬编码断言失败（状态、覆盖率、轨迹等断言均正确）：`fingerprint_from_run` 把工件镜像里的 `source_path`（零件绝对路径）计入了 `workpiece_digest`，同一计划在不同检出目录会得到不同 `plan_version`（文档里的旧黄金值来自另一工作区）。
- 整改（`python/inspect_studio/fingerprint.py`）：`_plan_dataset()` 递归剔除 provenance 键（`source_path` / `source_digest`）后再哈希 targets / workpiece / obstacles / markers；t62 新增回归 `test_fingerprint_ignores_the_checkout_path_of_the_workpiece`（不同路径同摘要、同版本；真正改顶点仍变），并更新 4 处黄金值（bearing `plan-4cc0da9ffbfa`、battery `plan-0a992ca985ca`、fanuc 轴 `plan-94dbb8c10d27`）。
- 另：`inspect_core` 是 12-16 构建的，缺少 12-17 `2d461a2` 的 `Simulation.cpp` 变更，会让 t62 的仿真状态类断言失败；已按当前源码重建（CUDA 12.8 / sm_86 / `USE_CUDA=ON`）。

## 预览停靠条全部收起后的重新打开入口（2026-12-18）

### 需求
- 用户反馈：底部传感器预览停靠条把四个复选框全部取消后整条消失（符合预期），但“好像没有打开的途径”。

### 现状核实
- 停靠条头部取消最后一个复选框 → `_arrange_previews` 把 `preview_dock` 收起（`_preview_dock_h=0`）。重新打开其实已有两条入口：菜单栏「视图 → 传感器预览」四个勾选项，以及右侧「视图」页的「传感器预览」按钮/复选框；但停靠条消失后它们不显眼，操作者没有找到。

### 修复
- 顶部图标工具栏“视图”组新增常驻 **「▽ 预览」** 下拉（`btn_tb_previews` + `preview_picker` 弹窗）：内含与停靠条头部相同的四个复选框（`pick_view_<name>`，与 `chk_` / `view_toggle_` / `menu_view_` 同步）以及「全部打开 / 收起全部」（复用 `views:all` / `views:none` 队列命令），并带一行“停靠条收起后，在此重新勾选即可打开”的提示；停靠条收起时依然可见。（按钮不挂 tooltip：同一 item 上 popup 与 tooltip 会争用 ImGui popup id。）
- `_arrange_previews` 在停靠条由开→合的瞬间把状态栏提示写为“传感器预览已全部收起 · 顶部「▽ 预览」可重新打开”；`_apply` / `_arrange_previews` / `_pump_window_state` / 启动 `--views` 同步 `pick_view_*`。
- 视图页“传感器预览”说明补充新入口；README 更新四路预览与重新打开说明。

### 验证
- t35 新增 4 例（`pick_view` 勾选 → 停靠条重开 1/4 路、全部收起后状态提示含「▽ 预览」、取消最后一个 dock 复选框即提示工具栏入口、分组命令重开）；新增 `tests/test_t67_preview_reopen.py` 4 例（工具栏常驻按钮/弹窗、四个开关与 dock 同源、全部/收起队列命令、按钮本身无副作用）。
- 真实 DPG 上下文构建工具栏验证：`btn_tb_previews` 与后续工具栏项仍挂在 `studio_toolbar`，弹窗子项挂在 `preview_picker`；启动冒烟（四路预览）无异常。
- 相关定向 166 passed / 2 skipped；全量 pytest：**2136 passed, 4 skipped**（316 s）。

## 视图页 / 停靠条传感器按钮无效（命令队列错投，2026-12-18）

### 现象与根因
- 用户反馈：「视图」页的传感器预览按钮（Tracker 双目 / Scanner / 全部 / 收起全部）点了没反应。同一根因还影响：工具栏「▽ 预览」弹窗的「全部打开 / 收起全部」、停靠条头部「全开 / 收起」、每路标题栏的「⊕」（聚焦）、工具栏「日志」与状态栏错误 chip。
- 根因：`_queue_command()` 把按钮命令投到 `_pending_commands`（由 `_pump_commands` 消费），但 `views:*`、`focus_preview:*`、`console`、`errors` 等的处理只写在 `_pump_keys()`（消费 `_pending_keys`）；`_pump_commands` 没有这些分支，命令被静默丢弃（9393a44 拆分两条命令队列时的接线遗漏）。`--views` 默认开窗、停靠条复选框、菜单勾选项走的是 `_apply` 直连，所以只有“按钮”失效，不容易定位。

### 修复
- `_pump_commands` 把未识别的命令收进 `leftover`，循环结束后并入 `_pending_keys` 并调用一次 `_pump_keys()`，统一由同一个派发器执行；已识别命令不重复执行，`_pump_keys` 行为不变。
- 按钮回调继续走 `_queue_command`（仍在 pump 线程执行，不破坏回调/pump 拆分契约）；`views:` / `focus_preview:` / `console` / `errors` 以及 `layers:`、`help`、`replan` 等键式动作从此两条队列都能到达。

### 验证
- t35 新增 1 例：从全收起状态 `views:tracker` → `_pump_commands` → 停靠条重开 2/4 路，再 `views:none` 收起；新增 `tests/test_t68_command_routing.py` 4 例（`views` 四命令、`focus_preview`/`console`/`errors`、键队列仍生效、每条命令恰好执行一次）。
- 相关定向 230 passed / 2 skipped；全量 pytest：**2141 passed, 4 skipped**（316.7 s）。

## 停靠条收起后无法重新打开（窗口状态对账清掉刚开启的预览，2026-12-18）

### 现象
- 用户：点停靠条「收起」或取消四个复选框后，再从「视图 → 传感器预览」（或「视图」页传感器预览按钮）勾选任一路，停靠条不回来。上一轮修完按钮命令队列后仍复现，说明还有第二处根因。

### 根因
- pump 顺序：`_pump_keys` → `_pump_commands` → … → `_pump_window_state` → … → `_pump_layout`。
- 菜单项 / 按钮 / 复选框开启预览时，`_apply({"kind": "view", ...})` 只把 `view_windows[name]` / `state.views[name]` 置 True 并设 `_layout_dirty=True`；停靠条收起时 `view_panel_<name>` 的 `show` 仍是上一拍由 `_arrange_previews` 写入的 False。
- 紧接着 `_pump_window_state` 把面板 `show=False` 当作“操作者点了标题栏 X 关闭”，把刚开启的 `view_windows` / `state.views` 清回 False；随后 `_pump_layout` 看到全 False，停靠条永远不展开。这也解释了为什么从菜单、视图页、工具栏预览都打不开，而默认 `--views` 启动正常（启动时面板 show=True）。
- 既有 t28 测试 `test_window_state_uses_show_flag_when_child_has_no_visible_state` 固化了“面板隐藏 = 用户关闭”的旧浮动窗口假设；停靠后面板由布局自己隐藏，该假设不成立。

### 修复
- `_pump_window_state` 在 `_layout_dirty` 为真（有尚未应用的预览/布局变更）时跳过预览面板对账，等 `_arrange_previews` 把面板 `show` 同步到新状态后再对账；帮助窗对账不受影响。停靠后的预览面板没有标题栏 X，关闭走面板内 × / 复选框（`_apply` 直连），不会漏掉真实关闭。
- 与上一轮的命令队列修复互补：队列让按钮命令能到达 `_apply`；本修复让 pump 顺序不再把刚开启的预览清掉。

### 验证
- t28 新增 2 例：从收起状态用菜单开启预览，先 `_pump_window_state()` 再 `_arrange_previews()`，view 保持 True 且停靠条出现；`_queue_command("views:tracker")` → `_pump_commands` → `_pump_window_state` → `_arrange_previews` 走完整按钮路径。
- 真机复验（4 路 → 点「收起」→「视图 → 传感器预览 → Tracker · 左目」）：停靠条以 1/4 路恢复；工具栏「▽ 预览」弹窗再勾右目 → 2/4 路并排。截图 `results/ui_check8_reopened.png`、`results/ui_check9_after_pick.png`。
- 全量 pytest：**2143 passed, 4 skipped**（见最终回归）。

## 工具轨「选择」不可选中、手柄不可用（空状态卡遮挡 + 箭头不可拾取，2026-12-18）

### 现象
- 用户反馈：工具栏（左侧工具轨）里的选择按钮不可被选中，平移手柄和旋转手柄均不可用。
- 实机探针（离屏窗口 + 真实 DPG 点击/按键消息；不传 `--part`，等同启动脚本）确认三处独立根因：
  1. **选择工具不是模式**：点 ◎ 只写状态栏提示并清空 `state.selected`；`gizmo_enabled` 仍为 True，`rail_active_commands` 只认 gizmo 模式 → → 继续高亮，◎ 永远点不亮。
  2. **空状态卡遮挡 + 命中偏移**：未导入工件时导入卡（360×151）居中盖在默认 Scanner 手柄上；`_pump_drag` 先判 `_empty_card_at` 再判手柄；而 `_empty_card_viewport` 用的是工作区原点而非场景面板内容原点，命中框整体偏移（实测 x 少 355 px）。结果：卡既抓不住（拖不走），又可能在其他位置抢点击；→ / ◌ 虽然切了模式，画布上的箭头/圆环被卡盖住、拖不动，看起来“手柄不可用”。
  3. **平移箭头头部不参与拾取**：`build_handles` 画了 102→120 mm 的箭头头部，但 `pick()` 只测 8→102 mm 的杆；拉近/聚焦后 18 mm 超过 10 px 容差，点箭头尖端会落空转成转视角。
- 另外：运动学页「显示 Gizmo」复选框从不回写；「选择」不再清空选中后没有取消选择的途径；点击 →/◌ 时若目标图层被场景树隐藏（如「末端工具 / Scanner」），手柄同样不会出现。

### 修复
- 工具组三选一：`rail_active_commands` 在手柄关闭时返回 `select_mode`；`_run_rail_command("select_mode")` 改为收起手柄（`gizmo_toggle False`），不再清空选中；→ / ◌ 恢复手柄并按模式点亮。`_apply` / `_refresh_labels` 同步 `kin_gizmo_enabled`；工具轨 ◎ tooltip 改为“选择：点模型选中（收起 Gizmo 手柄）”。
- 手柄可用性：`_run_rail_command` 与右键 `gizmo_translate` / `gizmo_rotate` 启用后调用 `_ensure_gizmo_target_visible()`：目标图层被场景树隐藏时自动恢复该层并提示（“已恢复被隐藏的 末端 Scanner 图层并启用 Gizmo 手柄”）。
- 空状态卡避让：`_gizmo_handles_are_visible()` 为真时卡锚到画布顶部（12 px），选择模式或导入工件后回到居中/隐藏；`_pump_drag` 中手柄命中优先于 `_empty_card_at`；`_empty_card_viewport` 改为“场景面板内容原点 + 卡位置”（由 scene_image 视口矩形减其父级相对位置得到），卡恢复可拖动。
- 箭头拾取：`pick()` 把 `handle.head` 三角形（边/内部）并入抓取距离，新增 `_point_in_triangle` / `_triangle_distance`。
- 取消选择：Esc 未冻结时清空选中（冻结时仍先退冻结）；点击画布空白处清空选中；帮助窗口补 Esc 说明。

### 验证
- 新增 `tests/test_t69_tool_rail_modes.py`（10 例）：按钮真实队列链路；选择→收手柄且保留选中；→/◌ 恢复并按模式点亮；主题只亮一个；`kin_gizmo_enabled` 跟随；右键/工具轨恢复被隐藏的目标图层；Esc 取消选择且冻结优先；`_pump_drag` 手柄优先于空状态卡。
- `tests/test_t24_tool_gizmo.py` 新增 1 例：近距相机下箭头尖端与头部内部均可拾取。
- `tests/test_t38_ui_design_system.py` 新增 2 例：手柄可见时卡跳顶部、选择态回居中；卡命中矩形跟随场景面板原点。
- `tests/test_t32_studio_pick.py` 新增 1 例：点击画布空白取消选择。
- 真机复验（真实 DPG 输入，离屏 1804×1015 客户区，不传 `--part`，4 路预览）：
  - 点击 ◎ → 仅 `rail_select` active、`gizmo_enabled=False`、`kin_gizmo_enabled=False`；→ → `rail_move` active、手柄恢复；◌ → `rail_rotate` active、模式 rotate；再点 ◎ → 回选择模式。
  - 空状态卡实际视口 `[697,221,360,151]`，手柄尖端 `(733,415)`：卡不压手柄；在箭头尖端按下 → `_gizmo_drag=0`、状态“Gizmo · 平移 X 轴”（不再被卡吃掉）；在卡中心按下 → `_empty_drag` 正常建立（卡可拖动）。
- 全量 pytest：**2158 passed, 4 skipped**（444.6 s）。

## Tracker 放大区覆盖层开关连点退出放大（2026-12-19）

### 现象
- 用户：Tracker 双相机放大后，点顶部浮层「标志点」「编号」开关，放大的双相机图立刻关闭、退回底部缩略图；两个按钮都如此。
- 放大退出契约原本只有三种：再次双击画面、Esc、「返回 3D 场景」；开关只应重绘叠加层，不应改退出状态。

### 根因
- DPG 的 `add_mouse_double_click_handler` 注册在 viewport 作用域（handler registry 不能挂在 window 内），无法区分「双击图片」与「连点图片上方的浮层按钮」。
- 浮层 `freeze_bar` 位于 `scene_image` 矩形内：连点同一开关时 DPG 仍投递 `reset_view_hit`；`_pump_keys` 只做预览缩略图/场景命中测试，把浮层点击当成「再次双击画布」，执行 `_return_to_3d_scene()`。
- 该路径绕过了 `_toggle_freeze_overlay()` 的「只重绘、不退出」约定，所以原有单测没覆盖到。

### 修复
- `sim/studio_gui.py`：
  - 新增 `_FREEZE_BAR_CLICK_GUARD_S = 0.45`；浮层按钮回调改走 `_queue_freeze_bar_command()`，回调内只打时间戳并入队（继续遵守「DPG 回调只设状态」）。
  - 新增 `_canvas_overlay_at(x, y)`：用按钮 `get_item_rect_min/size` 的精确 viewport 矩形，并按父链重建子窗口 `freeze_bar` 的 viewport 矩形（DPG 2.3.1 对 child_window 无 rect_min），命中浮层即视为非场景手势。
  - `_pump_keys` 的 `reset_view_hit` 分支在进入预览/场景判定之前，先用时间戳与浮层矩形两道守卫；真正的图片双击仍按原契约退出。
- `tests/test_uiux_panel_and_pair.py`：按钮接线断言迁移到新的 `_queue_freeze_bar_command()`。

### 验证
- 新增 `tests/test_uiux_freeze_bar_click_guard.py`（7 例）：浮层矩形命中、连点开关不退放大、无布局时时间戳守卫、真正图片双击仍退出、回调只设状态入队、接线与 pump 守卫静态断言；相关回归 69 passed。
- 真机进程内验收 `results/verification/freeze_bar_guard/verify_guard.py`：聚焦 Tracker 双相机 → 点「标志点」→ 注入伪 `reset_view_hit`；`report.json` 实测 `pair_still_frozen=true`、`detections=false`、`freeze_bar_visible=true`，截图 `verified_crop.png` 显示放大图与浮层仍在。
- 全量 pytest：**2168 passed, 2 skipped**。

## Tracker 放大退出契约收紧（2026-12-19 第二轮）

### 现象
- 上一轮"双击守卫"上线后用户复测：点「标志点 / 编号」放大图仍会闪回缩略图。
- 用真实鼠标事件（`results/verification/freeze_bar_guard/verify_real_click.py`，按 DPG 实测按钮矩形换算屏幕坐标）复现成功：单击两个开关后 `_return_to_3d_scene()` 被调用一次，放大图退出。

### 根因（上一轮判断不完整）
- 真正的退出路径不是双击，而是**按下阶段**的拖拽：`_on_mouse_down` → `_pump_drag` → `_in_scene` → `_ensure_3d_scene` → `_return_to_3d_scene`。
- 浮层按钮压在 `scene_image` 区域内，`_in_scene()` 原先只排除 console/help/error_drawer，没有排除 `freeze_bar`；而按钮回调在**释放**时才执行，把时间戳设在回调里对按下这一帧来说太晚。
- 同一根因还覆盖单击（pick）与滚轮：三者都调用 `_ensure_3d_scene()` 隐式退出放大，与用户契约「只有再次双击 / Esc 才缩小」冲突。

### 修复
- `sim/studio_gui.py`：
  - `_in_scene()` 增加 `_canvas_overlay_at(x, y)` 守卫：浮层命中一律不算场景输入，一处覆盖 click / drag / wheel / double-click。
  - `_pump_drag()`：预览缩略图判定之后、场景判定之内，冻结态直接 return，不再 `_ensure_3d_scene()`；缩略图平移照常。
  - `_pump_wheel()` / `_pump_pick()`：冻结态不再经 `_ensure_3d_scene()` 退出；缩略图滚轮/选择照常。
  - 显式退出路径保留且仅保留：再次双击画面、`escape_frozen_view`、`capture_back`（以及 F8 `reset_view`）。
- 契约变更：相机手势不再隐式退出冻结视图（原 t44 两个测试固化旧契约，已随新契约更新）。

### 验证
- `tests/test_uiux_freeze_bar_click_guard.py` 扩至 13 例：新增「`_in_scene` 拒绝浮层但保留画面」「单击浮层/画面均不退出」「click/drag/wheel 三入口守卫」。
- `tests/test_t44_camera_input_guard.py` 迁移 2 例到新契约：拖拽/滚轮保持冻结；显式退出后拖拽仍能旋转；缩略图拖拽/滚轮回归保留。
- 真实鼠标验收 `verify_real_click.py`：按钮矩形实测 `[395,270]`/`[583,270]`，点击后 `pair_still_frozen=true`、`return_calls=0`，截图 `final_crop.png` 显示放大图与浮层仍在。
- 进程内命令验收：`freeze_markers` / `freeze_ids` 令 `show_detections` / `show_marker_ids` 由 True→False 且放大态保持，证明显隐切换与缩放互不干扰。
- 全量 pytest：**2173 passed, 2 skipped**。

## Tracker 放大区：光标中心同步缩放 + 标志点重绘 + 单一匹配表（2026-12-19）

### 需求
- 放大后的 Tracker 双相机图支持滚轮缩放，必须**以鼠标所在位置为中心**，左右两路同步缩放。
- 放大后标志点圆环与编号重新绘制，不能把小位图直接放大成糊字；编号要能放大看清。
- 原左右图底部各一行「匹配: m0,m1,...」重复；改为**只保留一份**带配色的表格，序号与标志点编号颜色必须区分。

### 设计与实现
- `sim/pair_zoom.py`（新增，纯几何无 DPG）：
  - `zoom_at_point()` 用 `apply_zoom_pan` 的闭式逆变换求光标下源像素，缩放后仍固定在光标处；随后用 `preview_transform.clamp_preview_pan()` 收紧边界。
  - `point_to_canvas()` 提供同一变换的正向投影；`overlay_points()` 把左右目源检测坐标经「图像合成 → letterbox → zoom/pan」重投影，圆环半径乘以 zoom 跟随实际标志点尺寸。
  - `matched_rows()` 每个匹配 ID 只出一行（序号 / 标志点 / 左目检测# / 右目检测#）。
- `sim/studio_gui.py`：
  - 放大态使用单一 `_pair_zoom = {"zoom", "pan_x", "pan_y"}`；左右目共用一个合成栅格，同步由构造保证。
  - `_tracker_pair_image()` 以 `overlay=False` 取无烘焙标记的原始双图；`_render_pair_texture()` 缩放后再重绘标志点。
  - `_pump_wheel()` 在冻结 pair 时路由到 `_zoom_pair_at()`，不再退出放大；`_canvas_overlay_at()` 同时排除 `freeze_bar` 与 `matched_table`，表格上滚轮只滚表格。
  - 右面板/场景加 `matched_table` 浮层：标题「匹配标志点 · 双目共用一份」，四列表头，滚动行。序号用 `palette["info"]`（蓝）、标志点用 `palette["ok"]`（青绿）、左右目检测序号用 `palette["text_dim"]`（灰）。
  - `_refresh_freeze_overlay_buttons()` / `_return_to_3d_scene()` / `_focus_preview()` 统一管理表格显隐与缩放复位。
- `sim/camera_sim.py`：
  - 新增 `overlay_markers()`：先在最终画布上画全部圆环，再贪心排布编号标签（匹配点优先、同行碰撞跳过），避免 240 个标签堆成不可读的一团；字号恒定 18 不随 zoom 增长。
  - 新增 `overlay_pair_banner()`：只画左右目顶部信息条，不再重复底部匹配列表。
- 真机验收暴露并修复：
  - `add_table_row` 不是上下文管理器（返回行 id），改用 `dpg.table_row` 上下文。
  - 表格缓存键判定移到删除/清空之前，避免每次滚轮都清空 `_matched_row_tags` 并留下未跟踪的行。

### 验证
- 新增 `tests/test_uiux_pair_zoom_table.py`（13 例）：光标定点缩放闭式/边界、重投影、圆环随 zoom、单一匹配行、滚轮路由不退出、表格建行/缓存/配色/字号常量/标签避让。
- 真机进程内验收 `results/verification/pair_zoom_table/verify_zoom.py`：真实 GUI 聚焦 Tracker 双相机，逐帧注入 8 个滚轮 notch；`report.json` 实测 1.0→2.1435888x、`pair_still_frozen=true`、`anchor_error_px=[0,0]`、`matched_row_tags=240`；截图 `01_focus_1x.png` / `02_zoom_about_cursor.png` 显示左右同步放大、圆环重绘、编号可读、单一表格。
- 相关回归 `72 passed`；全量 pytest：**2186 passed, 2 skipped**（127.54 s）。
## 预览停靠条 ⊕ 改为弹出独立窗口（2×2 多路网格，2026-12-19）

### 需求
- 用户：停靠条四路小窗口上的「弹出到主画布」按钮改为弹出一个窗口显示；点一路就在弹出窗口显示这一路，点第二路改为左右两个，依次类推，采用合适方式在弹窗内排布。

### 方案
- 保留「双击画面 → 聚焦主画布」不变；仅把每路标题栏的 ⊕ 从 `focus_preview:<name>` 改为 `popout_preview:<name>`，由 `_pump_commands` 交给 `_toggle_popout_preview`：点击在 `_popout_views` 里加入/移除该路；集合非空即显示独立窗口，空则隐藏。
- 新顶层窗口 `preview_popout`（`_build_preview_popout`，主窗之上、帮助/日志窗之下）：窗口名「传感器预览 · 弹出」；头部显示「传感器预览 · 弹出（N/4 路）」+「关闭」按钮；主体 `preview_popout_body` 每次变化重建（`studio_ui.preview_popout_grid` / `preview_popout_rows`）：1 路单画面，2 路左右并排，3–4 路 2×2（第二行只有第三路时居中）。
- 弹窗锚在停靠条上方：`_preview_popout_bottom_limit()` 取停靠条 ⊕ 按钮行 y 减 24 px 作为下界，`_preview_popout_cell_size` 以该高度预算和视口宽度约束 16:10 格子；窗口 `autosize=True / no_resize=True / no_collapse=True`，内容变化后自动定尺寸，仅按估算宽度水平居中设 `pos`（y=24）。实测 1–4 路窗口 777×607 / 1558×607 / 712×615 / 712×632，底边 631/631/639/656 均高于焦点按钮行 y=665，停靠条 ⊕ 可连续点。
- 每格复用停靠条纹理 `tex_<name>`（同一帧，不额外渲染）；字幕 `preview_popout_caption_<name>` 为「标题 · HUD」，每次 `_paint_preview` 后同步，无帧时附「等待帧数据」；图像保持 16:10。
- 状态互通：`_sync_preview_popout` 给 `focus_<name>` 绑 `studio_theme_rail_active`（已弹出）/`studio_theme_ghost`；`_pump_preview_popout` 每拍清理已从停靠条收起/未打开的路由，并在窗口被标题栏 X 关闭（show=False）时清空集合、还原按钮与提示；`_close_preview_popout` 处理窗口内「关闭」。停靠条与 3D 画布状态不变（`_canvas_freeze` / `_preview_focus` 不受影响）。
- 提示更新：⊕ tooltip「弹出到独立窗口（再点一次收回 · 双击画面仍聚焦主画布）」；视图页预览说明与帮助窗口增补弹窗用法；`focus_preview:` 处理保留给双击聚焦与向后兼容；README 四路预览/预览分组两段同步。

### 验证
- 新增 `tests/test_t70_preview_popout.py`（11 例）：纯排布（1 路、2 路左右、3–4 路 2×2）；16:10 格子与宽度/上方高度上限、底边在 ⊕ 行上方；⊕ 入队 `popout_preview:` 且不含 `focus_preview:`；`_pump_commands` 路由；`_build_ui` 建窗；toggle 点击顺序/再次点击移除/未打开拒绝；`_sync_preview_popout` 显示 + 亮按钮 + 空集隐藏；pump 清理停靠条收起与 X 关闭；字幕复用 HUD / 等待帧。
- 更新 `tests/test_uiux_startup_fix.py`：focus 按钮 tooltip 合约改为「独立窗口 + 双击聚焦主画布」。
- 真实 DPG 离屏复验（1786×968，4 路预览，真实点击）：
  - 点 `focus_scanner_camera` → 弹窗显示、`_popout_views=["scanner_camera"]`、`_canvas_freeze=None`、窗口 777×607@(494,24)、图像 757×473；
  - 点 `focus_tracker_left` → 2 路图像 x=122/903、窗口 1558×607，左=相机、右=左目（点击顺序）；
  - 点第 3/4 路 → 2×2：每格 334×209（窗口 712×615 / 712×632），3 路时第三格 x=724 居中于第二行，4 路时第二行为点云/右目；期间停靠条 ⊕ 在 y=683 每次都能命中（窗口底 631/631/639/656 < 665）；
  - 移除第一路后重排为 3 路（左目 / 点云 / 右目，第三格居中）；点窗口内「关闭」→ 隐藏、`_popout_views=[]`、按钮回 ghost；再开一路后模拟标题栏 X → 下一拍清空集合、主题回 ghost；
  - `_canvas_freeze` / `_preview_focus` 全程保持空（双击聚焦主画布路径未被破坏）。
- 全量 pytest：见下一节最终回归。

## 弹出预览改 2×2；移动弹窗不再带动主画布旋转（2026-12-19）

### 需求
- 用户：弹出窗口改成 2×2 放置；移动这个弹出窗口以后，会触发主渲染窗口的鼠标旋转（3D 视角被带着转），修复。

### 修复
- 2×2 排布：`studio_ui.preview_popout_grid` 恢复为 1→1×1、2→1×2、3/4→2×2；`preview_popout_rows` 把 3 路拆成 `[[a,b],[c]]`；`_rebuild_preview_popout_body` 中原有的尾行居中 spacer 生效（第三路居中于第二行）。1 路仍单显、2 路仍左右并排。
- 2×2 高度预算：`_preview_popout_bottom_limit()` 取停靠条 ⊕ 按钮行 y−24；`_preview_popout_cell_size` 的 chrome 预算由 56 调到 60（2×2 下长 HUD 换行 + 窗口 chrome 实测）。实测窗口底 631/631/639/656，均 < 焦点按钮行 y=665，停靠条 ⊕ 保持可点。
- 移动弹窗带动旋转：`_FLOATING_VIEW_TAGS` 加入 `"preview_popout"`。`_floating_view_at` 用 `get_item_pos` + `get_item_rect_size` 覆盖弹窗整窗（含标题栏与内容）；`_in_scene` 先查该函数；`_pump_drag` 按下若落在浮动窗内即置 `_ui_gesture` 并保持到释放，后续指针移到裸露画布也不 orbit、不置 `_scene_dirty`；滚轮/右键等经 `_in_scene` 一并被挡。与 console/help/error 的既有 T49 守卫同源。
- 视图页提示、帮助窗口、README 的「3–4 路继续并排」改为「3–4 路 2×2（第三路居中）」；README 补一句「拖动弹窗标题栏不会带动 3D 主画布旋转」。

### 验证
- `tests/test_t70_preview_popout.py`：排布用例改为 3/4 路 2×2；尺寸用例改测 2×2 底边在 ⊕ 行上方、`_preview_popout_bottom_limit()==641`、3 路与 4 路共用 334×209 格（11 例总数不变）。
- `tests/test_t49_floating_window_input.py`：`_DpgStub` 增加 `preview_popout` 浮动矩形；新增 `test_drag_started_on_the_detached_preview_window_never_orbits`（按下标题栏 → `_ui_gesture=True`；继续拖到裸露画布 → yaw/pitch 不变、`scene_dirty=False`）。
- 真机离屏（1786×968，4 路预览，真实点击）：
  - 3-up：图格 `(545,111)/(903,111)/(724,383)`，均 334×209；窗口 712×615@(535,24)；
  - 4-up：2×2 `(545,111)/(903,111)/(545,383)/(903,383)`，窗口 712×632@(535,24)，底边 656 < 665；
  - 弹窗 bounds `[535,24,712,632]`：标题栏点 `(615,36)` → `_floating_view_at=True`、`_in_scene=False`；内容点同样；裸露画布点 `(455,300)` → `in_scene=True`、floating=False；
  - 以真实弹窗矩形模拟标题栏拖动：按下后 `_ui_gesture=True`，拖到 `(455,300)` 仍 True，yaw=-0.85 / pitch=0.42 不变、`_scene_dirty=False`；之后停靠条 ⊕ 移除与窗口「关闭」仍正常。
- 全量 pytest：**2170 passed, 4 skipped**（435.0 s）。

## 弹出窗口支持滚轮缩放 / 拖动平移 / 重置（2026-12-19）

### 需求
- 用户：弹出窗口里鼠标滚轮不能缩放，只能缩放下方停靠条的四个小窗口，不合理；弹出窗口也要能缩放。

### 方案
- 命中：新增 `_preview_popout_at(x, y)`，仅当 `_popout_open` 时按 `preview_popout_img_<name>` 的**图片实时矩形**（不含标题栏/字幕/间距）命中；`_popout_views` 的顺序即命中顺序。
- 滚轮：`_pump_wheel` 先查 `_preview_popout_at` 再查停靠条 `_preview_at`，命中即 `_zoom_preview(name, delta)`（1.1×/档，0.5–8.0×）。弹窗与停靠条同一路共享 `_preview_transform`（同一帧纹理），HUD/弹窗字幕同步显示「缩放 N.Nx」；弹窗盖在画布上时经 `_floating_view_at` 仍不会缩 3D 相机。
- 拖动平移：`_pump_drag` 在按下（或首帧）命中 `_preview_popout_at` 时进入 `_popout_pan`，优先于标题栏的 `_ui_gesture`（标题栏/头部仍只移动窗口，不 orbit）；移动时调用 `_pan_preview(name, dx, dy, scale=640/该图实际显示宽)` 使内容 1:1 跟手（1 路/2 路宽 757 px、2×2 宽 334 px 各自换算），拖出窗口仍持续；`_on_mouse_release` 与 `_reconcile_input_state` 清理 `_popout_pan`。
- 重置：双击弹窗图片走既有 `reset_view_hit`，先命中 popup → `_reset_preview(popout)` 只重置该路并提示（不会聚焦主画布）；标题栏新增「重置缩放」按钮 `btn_preview_popout_reset_zoom`（tooltip 说明滚轮/拖动/双击），队列命令 `popout_reset_zoom` → `_reset_popout_previews()` 重置所有已弹出路。
- `_pan_preview` 增加可选 `scale` 参数（停靠条原调用不变）；视图页提示、帮助窗口、状态提示、README 补弹窗内滚轮/拖动/双击重置说明。

### 验证
- `tests/test_t70_preview_popout.py` +5 例（共 16 例）：弹窗图片矩形命中（间距/字幕不算）、滚轮命中弹窗只缩该路且不缩相机（`_distance` 不变、`_scene_dirty=False`）、弹窗内拖动按图片显示宽度换算平移且不 orbit、按下→移动→释放清理 `_popout_pan`、双击只重置该路、`popout_reset_zoom` 重置全部。
- 真实 DPG 离屏（1786×968，2 路并排，真实滚轮与点击）：
  - scanner 图片 `[122,111,757,473]`；`WM_MOUSEMOVE` 到中心后 `WM_MOUSEWHEEL +1` → zoom 1.1、caption 出现「缩放 1.1x」、`_distance=2250` 不变、`_scene_dirty=False`；再 +1 → 1.21（tracker_left 仍 1.0）；
  - 真实按下弹窗图片中心 → `_popout_pan={"name":"scanner_camera"}`、`_ui_gesture=False`；移动 30.5/11.5 px → pan_x=25.786、pan_y=9.723（= 位移 × 640/757），yaw=-0.85/pitch=0.42 不变、`_scene_dirty=False`；释放后 `_popout_pan=None`；
  - 点标题栏「重置缩放」按钮 → 该路 zoom=1.0、pan=0，状态提示「已重置弹出窗口缩放…」；
  - 合成双击不会触发 DPG 全局 double-click 回调（同一脚本在停靠条图片上也不触发，属合成输入限制）；双击重置由 `_pump_keys` 单测覆盖。
  - 4 路 2×2 复核：图格 334×209（顶行相机/左目，底行点云/右目）；滚轮到 `tracker_right` 中心 `(1070,487.5)`，命中 `tracker_right`，仅它 zoom=1.1（其余 1.0），`_distance=2250` 不变、`_scene_dirty=False`，字幕显示「缩放 1.1x」。
- 全量 pytest：**2175 passed, 4 skipped**（440.0 s）。


## 全项目审计整改：规划链路 / 覆盖语义 / Studio 拆分与布局实测（2026-12-20）

### 已整改
- F1 规划页「启用遮挡判据」开关实际传入规划：`cli._studio_replan` 写 `fidelity.levels.<level>.occlusion.enabled=<bool>`，tracker 键回退路径保留该覆盖；实测 `occlusion=False` 时回传 payload 的 `parameters.occlusion=False`。
- F2 规划期间编辑参数：提交时记录规划输入子集 `_PLAN_INPUT_KEYS`，完成时与当前状态比对，不一致则丢弃结果、保持脏标记并提示重新 F5，不再把旧参数结果装修成「参数已同步」。
- F3–F8 UI：场景树底部「选中：…」状态条按 `_tree_body_height()` 实测偏移预算，不再被裁；「待导入工件」提示加 wrap；预览坞用 `_measure_dock_header()` 读 `preview_row` 实测头部、HUD wrap 改为从居中图像左缘到列右缘的可用宽度；`_score_hud_rect()` / `_empty_card_avoid_score()` 避免窄画布空状态卡压住得分卡；参数标签改为「碰撞余量」（单位进字段格式）与「最少标志点」，完整术语进 tooltip，预览模式下拉 96 px；Tracker 匹配表直接显示标志点 id，不再重复 `m` 前缀。
- D1（方案 A）Studio 导入件进入规划：`cli._route_studio_part` 按规划器自身的 B-rep 容差加载导入件并叠加导入平移；操作员用 Gizmo 改过的工件位姿烘焙进网格（写 `<out>/studio_part/<名>_posed.stl`）；未给 `--target-spec` 时由 `target_spec.auto_target_spec_from_mesh` 从同一网格生成默认目标（朝上表面 n_z ≥ 0.5，面积加权 48 点，闭合网格取外法向、开放网格朝 +Z，`coverage_threshold` 取界面目标覆盖率）并写到同目录。GUI `_replan_snapshot()` 携带 `part_plan`，导入/移动工件标脏，规划完成后状态栏写明规划对象与目标来源；Tracker 位姿、转台点动仍不进规划。
- D3（方案 A）`CoverageEvaluator` 按目标法向做背面剔除：每个位姿要求 `n_target·(sensor − p) > 0`，背面记 `kIncidence`（不新增枚举、序号不变，零法向不判）。闭合网格不受影响，开放薄板不再被背面误计为覆盖。
- D4 `SensorModel.cpp::CaptureFromRays` 改用命中三角形的插值法向（工件与障碍物取最近命中），删除 `RayHitDistance`；此前反向入射射线当法向导致帧模式入射角判据形同关闭。V7 测试改用平面真实法向，并新增倾斜 70° 平面帧模式全部判为入射角不合格的用例。
- D5（第一期）`_StudioWorkspace` 拆出 4 个 mixin（方法逐字搬迁）：`studio_layout_mixin`（37 个方法）、`studio_replan_mixin`（7）、`studio_tree_mixin`（42）、`studio_preview_mixin`（31）；共享私有常量/辅助函数移到 `studio_constants.py` 并在 `studio_gui` 回导入，`studio_gui.<名>` 仍可用；`studio_gui.py` 19 057 → 14 625 行；源码文本类测试改读 `tests/studio_source_helper.py`。
- D6（方案：HUD 移到图像右侧）列宽足够（HUD 可用宽 ≥ 260 px）时 HUD 与空提示移到 `hudcol_<feed>`，图像拿回一行高度；窄列（如 1700 px 四路）保持原堆叠。实测 3587×1974 两路缩略图 238×149 → 285×178，HUD 单行在右侧。
- 顺带修复：预览卡片状态灯只改 `label` 未改值导致永远「○ 离线」，改为同时 `set_value`；场景树「轨迹点 · N」行是 `add_selectable`，改 `configure_item(label=...)`（selectable 的 `value` 是选中状态），相关 6 处测试断言改为检查 label。

### 仍未处理
- D2（字号固定 26 px，小窗口 / 100% 缩放下不可用）按用户决定保持不动，仅列为最低支持规格事项。
- D5 第二期：渲染/相机/拾取（约 3 000 行）、取图工作台、运动学/示教、诊断与日志仍在 `studio_gui.py`。
- `simulateCapture` 的内参射线 `x` 分量按 `fy` 缩放（`fx ≠ fy` 时方向偏），属可改可不改，未动。
- 审查记录与截图见 `.agents/tasks/full-project-audit-2026-12-20.md`（截图在 `.workbuddy/audit_shots/`，已 gitignore）。

### 验证
- 新增 `tests/test_studio_part_planning.py`（9 例）；内核新增背面剔除与 CaptureFromRays 法向用例；`test_studio_replan_forwards_the_occlusion_switch`、`test_a_plan_finished_after_a_parameter_edit_is_discarded`、`test_empty_card_steps_beside_the_score_card_on_a_narrow_canvas` 等。
- 内核已重新编译并替换 `.venv` 中的 `inspect_core*.pyd`（原文件备份 `build/tmp/inspect_core.pre-2026-12-20.pyd`）；黄金 SHA 不变。
- 全量 pytest：**2204 passed, 2 skipped**（124.03 s，提交前复跑）；真实窗口导入 `flange_housing.stl` → F5：规划网格 = 导入文件，目标 `studio_part_upward_faces` 48 点，2 站；7 个页签 + Tracker 放大巡检无异常。


## 导入工件对话框打开时鼠标操作不得变换主视图（2026-12-22）

### 问题
- 用户反馈：导入工件对话框打开时，用鼠标操作对话框（平移/拖动、滚轮滚动），主窗口的 3D 视图（及预览缩放）会跟着变换。
- 根因：DearPyGui 的 drag / wheel / double-click / right-click 处理器注册在 viewport 级，模态窗口打开时仍会触发；`_in_scene()` 只排除了固定浮窗 `_FLOATING_VIEW_TAGS` 与画布浮层，没有排除模态 `part_dialog`，`_pump_wheel` / `_pump_drag` / `_pump_pick` / `_pump_context_menu` / `_pump_splitter` 因此继续驱动相机、预览缩放与选择。标题栏 X 关闭对话框时也从未把 `_import_dialog_open` 清回。

### 方案
- 新增 `_import_dialog_active()`（纯状态读，回调与 pump 均可安全调用）。模态导入窗口打开期间整个 viewport 归它所有：
  - `_in_scene()` 顶部直接返回 False；
  - `_pump_wheel` 先消费并丢弃 `_wheel_request`（含 WndProc 的 Shift+横滚路径），既不缩放相机也不缩放预览；
  - `_pump_drag` 在消费待处理标志后直接返回：不 orbit / 中键 pan、不平移预览/Gizmo/空状态卡；
  - `_pump_pick` / `_pump_context_menu` / `_pump_splitter`（`studio_layout_mixin.py`）同样忽略，分隔条热区也不点亮。
- 「按下时落在对话框」的手势归属：`_on_mouse_down` / `_on_middle_down`（以及 `_reconcile_input_state` 的物理按下沿）记录 `_press_in_import_dialog`；确认/取消按钮可能在 release 被 pump 前关闭对话框，`_on_mouse_release` 据此不置 `_pick_pending`，`_pump_drag` / `_pump_pick` 也认这个印章，拖出对话框不启动相机。印章由 release 清除，reconcile 在按键松开时兜底清除。
- 双击：`_on_scene_double_click` 回调时记 `_reset_view_hit_in_dialog`，`_pump_keys` 的 `reset_view_hit` 分支见到印章或对话框开着就跳过（含「双击确认文件后对话框已关闭」的迟到事件）。
- 窗口构造加 `on_close=self._on_import_dialog_closed`，只清 `_import_dialog_open`（不碰手势印章，避免清掉迟到的 press/release 保护）。

### 验证
- `tests/test_uiux_import_dialog.py` 新增 11 例（共 23 例）：模态所有权与命中、滚轮（含 Shift 横滚）、左键/中键拖动（含拖出对话框）、确认后不误选、双击、右键菜单、分隔条、关闭后恢复。
- 真机 GUI 实测（`results/verification/import_dialog_modal_input/`，Win32 真实鼠标事件，窗口置顶并置前，`WindowFromPoint` 确认坐标命中本进程；`report.json`）：
  - 修复模式：对话框打开时在文件表格上真实滚轮 4 次、左键拖动（21 个 drag 回调）、中键拖动、双击 1 次全部到达全局处理器；相机 yaw/pitch/distance/center 与四路预览缩放完全不变（`camera_unchanged=true`），对话框保持打开可见；关闭后真实滚轮 2 档使 distance 2250 → 2090，输入恢复。
  - 负对照（`VERIFY_LEGACY_CONTROL=1` 关闭新守卫，`report_legacy_control.json`）：同样操作下 yaw -0.85 → -1.51、pitch 0.42 → 0.66、distance 2250 → 2090，复现旧缺陷，证明该验证有区分力。
- 全量 pytest：**2287 passed, 2 skipped**（134.38 s）。


## 关节示教面板常驻画布右下角 + 三工件规划/导入复测留档（2026-12-22 晚）

### 关节示教面板
- `joint_dock` 不再属于右侧页签列：`scene_panel` 内新增视口浮层 `joint_dock`（磨砂卡 `studio_theme_glass`，默认展开）与右下角折叠条 `joint_dock_stub`；`_build_ui` 在 `_build_score_hud` 之后构建它们，`control_panel` 只保留 `_build_action_bar`。
- `_follow_pendant` 改为空操作（切页签不再折叠面板）；`_toggle_joint_dock` 只切 `_joint_dock_open`、同步两个子窗口 `show` 与按钮文案并重跑 `_apply_geometry`，不再改 `control_scroll` 高度；`_joint_scroll_height` 把页签区全高让回给 `control_scroll`。
- 新增 `_joint_dock_width` / `_joint_dock_placement` / `_joint_dock_height` / `_sync_joint_dock` / `_joint_dock_at`；`_apply_geometry` 末尾在 `_sync_score_hud` 后调用 `_sync_joint_dock`；`_rebuild_joint_sliders` 改高后同步位置。
- 命中守卫：`_joint_dock_at(x,y)` 以父链累加得到视口矩形，`_in_scene` 返回 False，`_pump_drag` gizmo 分支跳过，因此滚轮/拖动/拾取/右键/双击面板都不会驱动相机。
- 短画布（`image_h - 60 - natural < 14`）面板改贴画布右下角；`_sync_transport` 检测到面板与传输胶囊垂直重叠时把胶囊左移到 `dock_dx - 10 - capsule_w`；再放不下则限制卡片高并让 `kin_sliders_container` 内部滚动。
- 实测修正：`studio_ui.JOINT_DOCK_HEADER_H` 26 → 51（8 px 窗口内边距 + 实测 header 36 px + 7 px 行距）；否则 6 轴第 6 行被裁。按钮宽 64 → 56 以在 380 px 卡片内放下「回零/随机/收起」。
- 真机验收：`results/verification/uiux_joint_dock_three_parts/verify_layout.py` → `layout_report.json`（视口 1782×959：`joint_dock pos [551,110] 380×317`、`kin_sliders_container 360×258`、`kin_joint_row_5` 底边 251 ≤ 258、`transport_capsule pos [181,385]` 左移避让）与 `window_screenshot.png`；`verify_studio_import_live.py` 的真机全界面截图（1804×1015）确认右下角卡片三按钮与 J1–J6 完整可见。新增 `tests/test_uiux_joint_dock_corner.py` 10 例。

### 三工件规划与导入复测
- 工件与摆放：`flange_housing.stl`（回转体法兰 Ø184×100，offset `320,-130,36`，16 点向上表面规格）、`structural_bracket.stl`（结构支架 230×170×78，offset `320,-130,36`，12 点）、`bearing_608zz.stl`（608ZZ 轴承，网格 z 居中于 0 → offset `320,-130,39.5`，8 点）；规格由 `results/verification/uiux_joint_dock_three_parts/gen_specs.py` 生成（有向体积统一朝外绕向，只取外法向 `n_z ≥ 0.5` 的朝上表面，面积分层确定性采样；`position_tol_mm=0.5`、`angular_tol_rad=0.35`、`coverage_threshold=0.6`）。注意：STL 网格未被 `_is_closed` 判为闭合时 `auto_target_spec_from_mesh` 会把底面也翻成 +Z 选入，因此这里不用它。
- 规划（`fidelity=mid`、`backend=cpu`、`target-coverage=0.6`、`time-law=trapezoidal --time-law-assume`、`--headless`）：
  - `flange_housing`：exit 0，`plan-53e73d256663`，28 候选 → **2 站**（位姿 20/25），覆盖率 **0.6875**（11/16），路径 147.03 mm；
  - `structural_bracket`：exit 0，`plan-03af188c2102`，28 → **1 站**（位姿 20），覆盖率 **0.75**（9/12），单站；
  - `bearing_608zz`：exit 0，`plan-d30506876fb4`，28 → **1 站**（位姿 21），覆盖率 **1.0**（8/8），单站。
  - 当前原生可测性贪心集覆盖（`cli._native_greedy_stations`）只收录新增覆盖 > 0 的位姿，故不再是历史记录的 28 站；三件顶层 `status=blocked`、`export_gate.code=PLAN_REQUIRED` 属仿真/未标定阶段闸门预期拒绝，轨迹 `valid=true`、`collision_free=true`。
- 产物：`results/verification/uiux_joint_dock_three_parts/<part>_out/`（report/trajectory/coverage/uncovered_points/summary/motion_timing/timing/scene.png/plan_bundle.json）及 `exports/plan_8c539e796e0912a2`、`exports/plan_941bd7e24c60525f`、`exports/plan_0522798f12cb6be6`；重跑确定性一致（5 个确定性产物 SHA-256 不变）；`replay` 三件均 `reproduced=true`。
- Studio 导入复测：`verify_studio_import.py` 离屏依次导入三 bundle，`verification.json` 12/12 通过（状态提示、站点数、游标、URDF 帧、q 差 0、四路预览刷新、`joint_dock` 保持展开）；`verify_studio_import_live.py` 真实窗口截图 `live_*.png`，状态栏显示「已导入规划结果：N 站 · 覆盖率 … · digest12」。复测步骤与命令见 `results/verification/uiux_joint_dock_three_parts/README.md`。
- 相关测试与真机验收产物均在 `results/`（本地 gitignore），未提交。


## URDF 规划路径修复：站点看不到工件、覆盖得分 0（2026-12-22/23 凌晨）

### 问题
- 用户报告 `results/verification/uiux_joint_dock_three_parts/flange_housing_out` 的规划站点完全不可用：任一站点的 scanner 视场都看不到被测物，覆盖得分全为 0。要求检查规划算法并给出更合理结果、迭代修复。

### 根因（逐项定位）
1. **内核与界面不是同一条臂**：规划内核用 `robot.json::simulation_assumptions.dh_parameters` 拼出的假想 DH 臂评估覆盖与 IK，界面按 `configs/demo_arm.urdf` 画臂；同一组 `q` 的 TCP 不一致，界面上看到的站点位姿与规划器眼里的传感器视场无关。`--urdf` 只传给显示层，`build_kinematics` 不接受 URDF。
2. **内核 URDF 链两处约定/单位错**：`KinematicChain::from_parsed_urdf_json` 把 `<origin>` 放进 `fixedAfter`（正确应为 `T_parent * T_origin * R(axis,q)`，即 `fixedBefore`）；`SceneBuilder.load_urdf` 把 URDF `<origin xyz>`（米）原样当毫米返回，整臂缩小 1000 倍、所有关节落在基座原点。
3. **DH 晶格候选不适配 URDF 臂**：28 个固定关节晶格围绕 DH 臂调出，对 demo_arm 无一位姿朝向工件。
4. **可达站点被误判 `ik_unreachable`**：`Planner` 本地 IK 从默认种子未收敛到该分支，即便该位姿正是采样 `q` 的 FK。
5. **GUI 导入后覆盖读数恒 0**：`_update_scan_overlay` 在 `_timeline_frame` 非空时直接返回；兼容模式 bundle（`compat_mode=true`、`legacy_sensors`）的帧 `evidence.measurability.status="unknown"`，`_scan_result` 停留在导入前/None，位姿得分覆盖与预览 HUD「覆盖率 0.0%」、底栏「可扫面 —」。
6. **底栏状态胶囊永远为 `—`**：`_sync_status_capsules` 用 `configure_item(tag, value=...)` 改文本；实测 DearPyGui 对 text 项拒绝 `value`（`SystemError: returned a result with an exception set`）且异常被 `except` 吞掉，只能 `set_value`。另「覆盖率」胶囊 96 px 会把 `0.9375` 裁成 `0.9`。

### 方案
- **内核**：`ChainJoint` 新增 `fixedBefore`，累计 `transform * fixedBefore * motion * fixedAfter`；URDF 路径将 `<origin>` 放 `fixedBefore`、`fixedAfter` 取单位阵；`set_tool_transform` 改为接收 `Eigen::Matrix4d`；`Planner::set_candidate_joints(vector<vector<double>>)` 按 `poseIndex` 给候选站点 `seedQ`，IK 预遍历中先验 FK（位置 ≤ `kIkPositionToleranceMm`、姿态 ≤ `kIkOrientationToleranceRad`）通过即采用，否则回退局部 IK；`ChainJoint` 暴露 `fixed_before`。`sim/scene_builder.py` 的 `origin_xyz_mm` 乘 1000 换算毫米。
- **Python 规划链**：`scenario._flange_to_sensor_payload` / `_urdf_chain` / `build_kinematics(config, urdf_path)`；`build_scenario(..., urdf_path)` 在 URDF 路径下 `lattice=[]`（不再混入 DH 晶格）并在 `dataset["candidate_generation"]` 记录 `urdf_path/source/lattice_count`。`cli._plan_core` 在 URDF 路径调用 `target_pose_sampler.augment_scenario_with_target_candidates`，并把 `scenario.candidate_joint_angles[visible_indices]` 交给 `planner.set_candidate_joints`；`build_scenario` 与 `_studio_replan` 都透传 `urdf_path`；`report.candidates.source` 报 `urdf_chain_with_target_oriented_candidates`。`sim/scene_builder.load_urdf` 的 `origin_xyz_mm` 已换算毫米。
- **目标导向候选采样器** `python/inspect_studio/target_pose_sampler.py`：固定种子（`seed ^ 0x5A17C9`）在关节限位盒内前向采样 160 000 组（含零位、盒中心两锚点）→ 按与内核一致的几何光学包络（工作距、相机/投影 FOV、相机/投影入射角）批量预筛 → 每个可行位姿用内核 `AreaCoverageEvaluator`/`MultiLineCoverageEvaluator` 在真实场景（工件网格+遮挡）上逐点评估 → 加权贪心集合覆盖（每目标点最多 4 冗余、关节空间最小间隔 0.25 rad、上限 48 个、最多进入内核评估 600 个位姿），只追加、由内核再验。采样只提议，内核覆盖率与碰撞/可见性流程仍决定最终站点。
- **GUI**（`sim/studio_gui.py`）：新增 `_frame_scan_result`（仅 `evidence.measurability.status=="evaluated"` 才给 `ScanResult`，否则 `None`）、`_notify_scan_coverage`（按 `(percent, covered, total)` 去重，刷新相机 HUD 与底栏胶囊）、`_write_preview_hud`（仅更新 `hud_<name>` 文本，不重绘 GPU 帧）；`_update_scan_overlay` 对兼容帧回退到实时 `ScanOverlay` 评估当前传感器位姿。`_sync_status_capsules` 文本改用 `set_value`，覆盖率胶囊加宽 96→132 px。
- **测试**：新增 `tests/test_t66_urdf_target_sampler.py` 10 例（URDF 毫米换算、内核 URDF FK 与 Studio `RobotKinematics` 一致、URDF 场景不铺 DH 晶格、采样器候选可达/覆盖/确定性、`Planner.set_candidate_joints` 采用已验证种子且拒绝错种子、`_frame_scan_result` 仅接受 `evaluated`、`_update_scan_overlay` 兼容帧回退实时 overlay 与原生帧权威）；`tests/test_t59_ui_redesign.py` 的 `_TagDpg.configure_item` 对 `value` 抛错并断言胶囊走 `set_values`。真机 `verify_studio_import_live.py` 记录底栏胶囊 DPG 实读值 `status_caps`。

### 新结果（`plan_three_parts.py`，阈值 0.9）
- `flange_housing`：48 候选（全 URDF 目标采样）→ **4 站**（位姿 15、1、4、8），覆盖率 **0.9375**（15/16，仅 `pcd:…:p0014` 不可测：孔内倾面，法向 `[-0.001,-0.819,0.574]` 超入射角包络），路径 620.54 mm，`standoffDeviationMm=-0.25`，`plan-fbd449a08c7d`，bundle digest `35a96d90212e`。
- `structural_bracket`：8 → **2 站**（位姿 0、6），覆盖率 **1.0**（12/12），322.81 mm，`plan-af070b93b229`，digest `f8cfb566ecd2`。
- `bearing_608zz`：4 → **1 站**（位姿 1），覆盖率 **1.0**（8/8），单站，`plan-93ae0f157a1f`，digest `b0c907acf7fb`。
- 三件均 `exit 0`、`trajectory.valid=true`、`status=blocked`（`PLAN_REQUIRED` 闸门预期）、`replay reproduced=true`（240 帧）；产物在 `results/verification/uiux_joint_dock_three_parts/<part>_out/`、`exports/plan_<digest16>/`、`README.md` 已更新。
- GUI 导入：离屏 `verify_studio_import.py` 18/18 通过（新增每件 `scan_result` 实时可用且覆盖 >0、位姿得分 `coverage` 子分 >0；flange 切站 `q_diff=0.064 rad` ≤0.1 容差为 240 帧网格量化）；真机 `verify_studio_import_live.py`（`live_import_report.json` + `live_*.png`）底栏胶囊为 `4 站 / 0.9375 / 1/4 / √ 已同步`，相机 HUD 覆盖率 2.3%（站 1）→3.1%（站 2），structural 14.6%，bearing 20.0%。
- 口径说明：GUI 实时覆盖是**当前单站**对工件网格顶点（3983/3885/3381 点）的覆盖率；规划报告是**多站联合**对规格目标点（16/12/8 点）的覆盖率，两者不是同一指标。GUI 位姿得分卡的碰撞/标志点仍按 URDF 视觉自碰撞与固定 Tracker 可见性扣分（`letter=D`），规划内核 `collision_scope` 不含 `robot_self_collision`（冻结的未验证边界），规划可行性以 `trajectory.valid` 与覆盖率为准。
- 遗留：`flange_housing` 的 p0014（孔内倾面）不可测是该规格的几何上限；`--urdf` 的目标采样目前仅在 `has_object_axes` 之后/常规路径调用（两条分支都覆盖），默认 DH 参考路径保持原 28 晶格与黄金 SHA。
- 未提交：`cpp/include/inspect/KinematicChain.h`、`cpp/src/KinematicChain.cpp`、`cpp/include/inspect/Planner.h`、`cpp/src/Planner.cpp`、`cpp/bindings/bindings.cpp`（已重建 `inspect_core*.pyd`）、`sim/scene_builder.py`、`sim/studio_gui.py`、`python/inspect_studio/{scenario,target_pose_sampler,cli,report}.py`、`tests/{test_t59_ui_redesign,test_t66_urdf_target_sampler}.py`、`results/verification/uiux_joint_dock_three_parts/`。

## 导入对话框改为 Windows 原生 Explorer 样式 + 模态防鼠标穿透（2026-12-23）

### 问题
- 用户反馈「导入工件 / 导入 URDF / 导入规划结果」三个对话框都很丑，希望直接使用 Windows 资源管理器样式；
- 且这三个对话框弹出时，鼠标交互（滚轮、拖拽、拾取、双击、右键、分隔条）不能作用到主视图的相机变换。

### 方案
- **原生对话框封装** `sim/native_file_dialog.py`（无第三方依赖，仅 `ctypes` 调 `comdlg32.GetOpenFileNameW`）：
  - `available()`（非 Windows 或 comdlg32 不可用返回 False）、`build_filter(filters)`（生成双 NUL 结尾的 `"说明\0模式\0…\0"` 过滤器串）、`open_file(title=, filters=, initial_dir=, initial_name=, owner_hwnd=)`；
  - `OPENFILENAME` 用 `_OpenFileNameW(ctypes.Structure)` 手工对齐（x64 下 `sizeof == 152`，测试钉住）；
  - flags = `OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | OFN_HIDEREADONLY | OFN_ENABLESIZING`（资源管理器样式 + 可缩放）；
  - `lpstrFilter` / `lpstrFile` / `lpstrTitle` / `lpstrInitialDir` 以 `c_void_p` + `ctypes.addressof()` 传入，正确支持嵌入 NUL 的双 NUL 过滤器；文件缓冲 `c_wchar * 32768`；`initial_dir` 仅在目录存在时传；
  - 回调内不调用（否则 DearPyGui 重入 renderer）；用户取消或任意异常均返回 `None`。
- **调度改为「只排队，不在回调里模态」**（`sim/studio_gui.py`）：
  - `_on_import_part/_on_import_plan/_on_import_urdf` 只调 `_queue_file_dialog("part"|"plan"|"urdf")`，设置 `_pending_file_dialog`；
  - `pump()` 在 `_pump_commands()` 之后、`_pump_layout()` 之前调 `_pump_file_dialog()`；每个 `pump` 至多消费一个请求；
  - `_pump_file_dialog()`：取 `find_viewport_handle()` 作 owner（`_dialog_owner_hwnd()`），清空视口手势 → 置 `_native_dialog_open=True` → 调 `native_file_dialog.open_file(...)`（Windows 模态消息循环，天然屏蔽主窗口鼠标）→ `finally` 清标志 → 再次 `_discard_view_gesture_after_dialog()` → 取消静默返回；确认则更新 `_import_dialog_dir` 并写入既有槽位 `_pending_part_path` / `_pending_plan_import`，URDF 走 `_load_urdf`；
  - 非 Windows 回退：`_build_part_import_dialog` 保留为隐藏的 DearPyGui 原生 file_dialog（`.stl` 等），`_import_dialog_open=True` + 显示回退 picker，`_on_import_cancel` 仅隐藏回退 picker；
  - 标题/过滤器常量：`_FILE_DIALOG_TITLES` / `_FILE_DIALOG_FILTERS`（part：stl/obj/ply/step/stp/iges/igs + 全部文件；urdf：`*.urdf` + 全部；plan：`*.json` + 全部）；plan 初始目录优先 `_last_plan_export` 所在目录；
  - `_import_dialog_dir` 记住上次选择目录作为下次 `initial_dir`。
- **鼠标不穿透**：`_import_dialog_active()` = `_import_dialog_open or _native_dialog_open or _pending_file_dialog`。`_in_scene`、`_pump_wheel`、`_pump_drag`、`_pump_pick`、`_pump_context_menu`、`_pump_splitter`（`sim/studio_layout_mixin.py`）、`_on_mouse_down`/`_on_middle_down`/`_on_mouse_release`/`_on_scene_double_click`、`_reconcile_input_state` 全部改读这个统一谓词；对话框关闭后 `_discard_view_gesture_after_dialog()` 清空残留的 wheel/drag/pick/splitter/context 状态；Esc 冻结视口的 `escape_frozen_view` 也清理 `_pending_file_dialog`。
- **删除自绘对话框全部代码**：`_import_dialog_rows/_import_dialog_filter/_import_size_label/_import_time_label/_open_import_dialog/_refresh_import_dialog/_on_import_row_click/_on_import_row_activate/_on_import_confirm/_on_import_path_enter/_on_import_path_up/_on_import_path_home/_on_import_filter_change/_on_import_dialog_closed`、主题 `studio_theme_import_dialog` / `studio_theme_import_row`、键位 `mvKey_Return → import_dialog_enter` 及其 `_pump_keys` 分支、启动钩子 `INSPECT_STUDIO_IMPORT_DIALOG`。

### 验证
- 新 `tests/test_t68_native_file_dialog.py`：flags 位、结构体 152 字节（x64 Windows）、`build_filter` 双 NUL、`available=False → None`、fake `GetOpenFileNameW` 校验 title/filter/initial_dir/预填名/owner/nFilterIndex/nMaxFile/flags 并回写路径、取消返回 None、异常吞掉、目录不存在不传 `lpstrInitialDir`。
- 重写 `tests/test_uiux_import_dialog.py`（33 项）：三个入口只排队不碰 DPG；`_pump_file_dialog` 正确传参并分派；取消清手势不导入；native 不可用走 `part_dialog` 回退；`_pending_file_dialog`/`_native_dialog_open`/`_import_dialog_open` 任一打开即锁定视口；滚轮/Shift 滚轮/拖拽/拾取/双击/右键/分隔条在对话框期间全部不生效；Esc 取消排队；`pump` 中 `_pump_file_dialog` 先于 `_pump_layout`；源码契约（旧自绘符号不存在、`_queue_file_dialog("part"/"urdf"/"plan")` 存在、`native_file_dialog.open_file(` 存在）。
- 实机冒烟：线程 1.5 s 后 `FindWindowW("#32770", "测试对话框")` 命中真实 Explorer 样式对话框再 `PostMessageW(WM_CLOSE)`，`open_file` 返回 `None`（取消路径正常）。
- 相关 GUI/契约聚焦 12 个文件 292 passed；全量回归 `results/full_regression_native_dialog_2026-12-23.log`：**2328 passed / 2 skipped，EXIT=0**（基线 2318，新增 10 例）；stderr 的 `reg.exe` 沙箱提示为已知噪音。

## 资源库 + 外部轴/负载/碰撞/遮挡（2026-12-23）

### 需求
- 在 `resources/URDF` 放置常见 AUBO 机械臂 URDF，验证能正确导入替换默认演示臂；
- 在 `resources/models` 放置工业检测常用转台三维模型，支持在场景中导入转台并额外显示状态转轴；
- 进一步支持导入平移轴；平移轴 / 转台等对象支持把其他平移轴 / 旋转轴 / 待测零件 / 夹具作为负载；导轨、转台、夹具都要参与碰撞检测，并考虑对标志点、Scanner、Tracker 等的遮挡。

### 设计
- **URDF 资源**（`resources/URDF`，BSD，见许可证审查记录 §十）：AUBO i3/i5/i7/i10/i16 各含 URDF + `meshes/<型号>/{visual/*.DAE, collision/*.STL}`。`scripts/normalize_aubo_urdf.py` 将 URDF 中 `package://…/visual/linkN.DAE` 改写为本地 `collision/linkN.STL` 并加 `scale="1000 1000 1000"`（上游 STL 米制）。`sim/urdf_visual.py`：`_resolve_mesh_path` 增加 `package://` 父目录搜索、DAE→同名 collision STL 回退；空网格返回 `None`；`parse_urdf_visual` 剔除末尾无视觉几何的 `world` 锚点 link/joint；新增 `default_tip_link()` 取最后带视觉的连杆；`_load_urdf` 用 `default_tip_link` 作为 `tip_link`，6 轴限位与既有规划限位求交不扩宽。`_arm_part_of` / `_show_collision_highlight` 只对演示臂 `tool0` 隐藏/跳过末端网格；AUBO 保留法兰网格可见。`_cached_mesh` 均匀缩放补 `center` 参数，非均匀缩放直接缩放顶点。
- **外部轴数据模型** `sim/external_axes.py`（纯 numpy）：森林结构（`parent` 为空=世界）；`local = T(position_mm) @ Rz(yaw_deg) @ motion`；种类 `turntable`（绕局部 +Z，行程 ±180°，单位 °）、`linear`（沿 `axis` 默认 +X，行程默认 ±250 mm 或按模型长度收缩）、`fixture`（无运动）。`normalise_objects` 清洗字段、去重 id、断环、缺失父级落地、motion 夹紧；`add_object` 保留指向既有对象的父级并分配唯一 id；`remove_object` 将子对象保持世界位姿 re-root；`set_parent` 仅做绕 Z 刚体分解并保持世界位姿；`workpiece_world_matrix` 计算挂接工件（`StudioState.workpiece_load = {parent, local_matrix}`）的世界变换；`world_solid_obstacles` 输出世界坐标网格（`id="external:<id>"`，同 payload obstacle 契约）；`signature` 指纹含 motion 与负载；`axis_line_geometry` / `axis_cursor_geometry` 生成状态转轴与运动指针；`new_object_spec` 由网格包围盒推算 `size_mm` / `top_z_mm` / 行程。
- **状态** `sim/studio_state.py`：新增 `external_objects` / `workpiece_load` / `show_external_axes` 与动作 `external_add/remove/motion/position/parent/attach_workpiece/show_axes`；删除对象时清理挂在其（含后代）下的 `workpiece_load` 并 re-root 子对象；`to_dict()` 输出三字段供快照与重规划使用。
- **导入与面板**（`sim/studio_gui.py`）：新增对话框 kind `turntable` / `linear_axis` / `fixture`（沿用原生 Explorer 对话框与模态锁视口），`pump()` 消费 `_pending_external_import` → `_import_external_model()`。右栏「外部轴 · 工件转台」section 新增「导入转台 / 导入平移轴 / 导入夹具」三个入口，以及对象下拉、所属负载下拉、「设为负载 / 解除负载」、运动量滑块与读数、回零、移除、「显示状态转轴」复选框；控件增删在结构与对象变化时重建，motion 只同步数值。
- **场景与变换**：`_external_scene_props()` 为每个对象生成 `ext:<id>:body`（三角网格、按类型着色、`defaultLit`）以及 `extaxis_<id>_line`（`unlitLine`，转台径向指针随 body 旋转、平移轴导轨固定于 `mount`）、`extaxis_<id>_cursor`（平移轴滑台十字随 body 移动）；`_update_external_transforms` 在 `_update_pose_transforms()` 中按 `body`（完整世界矩阵）或 `mount`（父级世界矩阵 @ 静态安装矩阵）逐帧设变换。`_scene_signature()` 嵌入 `_external_signature_part()`（**不含 motion**）：增删 / 换模型 / 改父级 / 移安装位姿触发重建；拖运动轴只更新变换不重建。`_workpiece_transform()` 优先使用挂接负载的世界矩阵。
- **碰撞**：`_external_solid_obstacles()` 世界坐标网格加入 `_configure_score_scene()` 的 obstacles 与 `collision._names`；`_score_geometry_key()` 追加 `external_axes.signature(...)`；`pose_probe.CollisionProbe.configure` 的签名追加每个障碍的顶点数量 / 首尾坐标，使障碍数量不变而运动（导轨滑台 / 转台旋转）时也会重建 BVH。
- **遮挡**：
  - Scanner 覆盖：`_sync_scan_geometry()` 将外部实体网格追加到 `overlay.set_occluders`（与 payload obstacles 同列表）；`_apply` 的 `external_*` 动作置 `_turntable_geometry_stale` 并在 pump 中重建遮挡层。
  - Tracker / 标志点：`_scene_ray_occluder()` 自动包含 `ext:<id>:body`（`_OCCLUDER_SKIP_PREFIXES` 增 `extaxis_`，跳过轴线段）；`_score_inputs()` 新增把外部实体网格加入 `PoseInputs.occluders`，`ScoreEngine.observe` 将 `occluders` 传给 `measure_tracker`，作为无 RayOccluder 时的网格回退（`marker_visibility(..., occluders=...)`）。
  - 规划：`_replan_snapshot()` 写入 `external_obstacles` 与 `external_plan_signature`，`_PLAN_INPUT_KEYS` 加入签名；`cli._route_studio_external` 将 `external_obstacles` 写成 `<out>/studio_external/<safe_id>.stl` 并通过 `cell.scene.obstacle_mesh_paths` override 送入规划器（`_studio_replan` 覆盖旧的同名 override）。
- 修复：`_sync_scan_geometry` 对 payload/外部障碍网格使用 `_size_of()` 而非真值判断（numpy 数组 `or []` 会抛 truth-value ambiguous，导致导入时同步被 try/except 吞掉、下次 pump 可能崩溃）；`add_object` 保留指向既有对象的父级。

### 验证
- 新增 `tests/test_t69_external_axes_aubo.py`（45 项）：AUBO 资源清单/规范化/解析/7 网格非空且毫米尺度/`_resolve_mesh_path` 回退/`SceneBuilder.load_urdf`/Studio `_load_urdf` 切换 `wrist3_Link` 与限位求交/演示臂 `tool0` 规则；`external_axes` 归一化、环检测、世界矩阵、`set_parent` 保持位姿、负载世界矩阵、实体障碍、签名、状态转轴、`new_object_spec`；`studio_state` 全部外部动作与非法输入、`to_dict`；GUI 三类导入、文件对话框排队与分派、负载跟随转台/导轨运动、`_apply` 标志与提示；场景属性与 `_populate_scene`（body + 状态转轴 + motion 不重建 + 隐藏转轴重建删线）、`_scene_ray_occluder` 含 body 不含 `extaxis_`、网格回退遮挡、`_score_inputs` 传入 occluders、`_sync_scan_geometry` 遮挡随旋转更新、`_configure_score_scene` 障碍与 key 随运动变化、`CollisionProbe` 障碍顶点变化重建、重规划快照与 `cli._route_studio_external` 写出二进制 STL override。
- 聚焦回归 350 passed；全量回归（`results/pytest_full_t69.log`）：**2373 passed / 2 skipped，EXIT=0**（基线 2328，新增 45 例，142.84 s）。实机离屏快照 `results/verification/external_axes/aubo_i5_studio.png`（`--studio --urdf resources/URDF/aubo_i5/aubo_i5.urdf`）可见 AUBO 五色连杆与腕部 Scanner 球笼，无异常；stderr 的 urdf_parser_py「Unknown attribute start_stop / Unknown tag property」为上游 URDF 扩展标签警告（非致命）。

## Ribbon 菜单 + 关节示教滑块拖动不再旋转预览（2026-12-23）

### 需求
1. 拖动关节角滑块（浮动示教卡 `joint_dock` 内的 `kin_joint_i` 滑块或 `kin_value_i` 数值框）时，3D 预览相机被带着转（`_yaw/_pitch/_center` 变化），且滚轮/拾取也会穿透到卡后的视口。
2. 给软件界面加 Ribbon 风格菜单：合理的页签 + 每页签分组按钮与控件。

### 根因（已用真机 DearPyGui 2.3.1 探针实测）
- **DPG 2.3.1 几何语义**：`get_item_pos` 返回相对**所属窗口坐标空间**的坐标，普通 `group` 祖先的位置已经折叠进子项坐标（不能再累加）；`child_window` / `window` 的 pos 必须加到其后代上。例：`studio_main(0,78)` → `body_row group pos(8,40)` → `scene_panel child_window pos(8,40)`（相对 studio_main）→ `joint_dock child_window pos(50,300)`（相对 scene_panel）。非窗口项（按钮/文本/滑块）有 `get_item_state(tag)["rect_min"]`；`child_window/tab_bar/tab` 没有 `rect_min`（`get_item_rect_min` 抛 `KeyError('rect_min')`）。`is_item_hovered(tag)` 存在。
- 旧 `_joint_dock_at` 沿父链累加**所有**祖先（含 `body_row`/`studio_main` 等 group）的 `get_item_pos`，把示教卡矩形推偏了 `body_row` 的 pos；真实视口里按住卡内滑块时判定为“不在卡内”，`_pump_drag` 的 anchor 帧 `_camera_drag_active = _in_scene(x, y)` 置 True → 拖动滑块旋转相机。另外 `_pump_drag` 移动帧 `or self._in_scene(x, y)` 会在指针滑出卡外时触发旋转；`_pump_wheel/_pump_pick/_on_mouse_release` 也没有把示教卡手势与画布手势分开。

### 修复（`sim/studio_gui.py`）
- 新增通用 `_item_viewport_rect(tag)`：从 `tag` 自身上溯，只累加 `tag` 自身与 `get_item_type ∈ {mvWindowAppItem, mvChildWindow}` 祖先的 `get_item_pos`，跳过 group；若 dpg **没有** `get_item_type`（测试假体）则回退旧的全链累加，保持 `test_t17/_RichDpg` 语义。`_joint_dock_at` 改为用它（开头 `dpg = getattr(self, "dpg", None); if dpg is None: return False`，兼容 `object.__new__` 无 dpg 的 t24 假体）。`_scene_widget_rect` 第二回退在有 `get_item_parent` 时改用 `_item_viewport_rect("scene_image")`；`_canvas_overlay_at` 的 `freeze_bar/matched_table` 与 `_floating_view_at` 同样改用 `_item_viewport_rect`。
- **示教卡手势归属**：新增 `_JOINT_CONTROL_HOLD_S = 0.45`、`_joint_control_until`（`__init__` 初始化 0.0）、`_joint_control_active()`、`_pendant_owns_pointer(x,y) = _joint_dock_at(x,y) or _joint_control_active()`；`_on_joint_edit(index, value_deg)` 在滑块/数值框回调里打时间戳并 `_apply({"kind":"joint","index":idx,"value":radians(v)})`（`_add_joint_slider_rows` 两处回调改为它）。
- `_pump_drag`：① 取到指针后，若 `button_held and _joint_control_active() and not _ui_gesture`（滑块编辑没有经过 anchor 帧）→ 置 `_press_pos/_drag_pos`、`_ui_gesture=True`、`_camera_drag_active=False/_camera_pan_mode=False/_pick_pending=False/_gizmo_drag=None` 后 return；② anchor 帧 `if anchor and _pendant_owns_pointer(x, y)` 认领手势（同上清零）后 return；③ 移动帧条件改为 `elif _camera_drag_active is True or (_camera_drag_active is None and self._in_scene(x, y))`——有 `_camera_drag_active` 属性时只由 anchor 帧决定是否旋转，旧假体未设该属性（None）仍按 `_in_scene` 回退以兼容 t11 等。
- `_pump_wheel`：`_pendant_owns_pointer(x, y)` 时清 `_joint_control_until` 并 return（卡内滚轮或刚拖过滑块后的滚轮都不缩放）。
- `_pump_pick`：press 在 `_joint_dock_at(press)` 内直接 return（不取指针、不选中卡后几何）。
- `_on_mouse_release`：`was_ui_gesture = _ui_gesture or _joint_control_active()`，重置 `_joint_control_until = 0.0`；`_pick_pending` 仅在 `_gizmo_drag is None and not press_in_import and not was_ui_gesture` 时置 True。

### Ribbon 菜单
- **纯数据模型**（`sim/studio_ui.py`）：`RibbonItem(NamedTuple)`（`kind`=button/check、`tag`、`label`、`command`、`tip`、`width`、`theme`）、`RibbonGroup(caption, items)`、`RibbonPage(key, label, groups)`；`RIBBON_PAGES` 5 页 11 组，沿用既有控件 tag（`btn_tb_import`、`btn_tb_view_iso/top/front`、`btn_tb_replan/prev/play/next`、`chk_marker_ids_toolbar` …）避免状态镜像出现两套词汇；`RIBBON_KEYS`、`ribbon_page(key)`、`ribbon_commands()`（仅 `kind=="button"` 且 `command!="noop"` 的 token，排序去重）、`RIBBON_DIVIDER_H = 44`：
  - **文件**「文件与结果」：导入工件、导入规划…、导出结果…、规划视频、播放视频、错误报告…。
  - **装配**「机器人模型」：导入 URDF…、演示臂；「外部轴与夹具」：导入转台、导入平移轴、导入夹具、☑ 状态转轴。
  - **视图**「视角」：等轴/顶视/正视/复位；「显示与叠加」：▽ 预览（`_build_preview_picker`）、☑ 标志点编号、全部可见。
  - **规划与仿真**「规划与播放」：▶ 重新规划并应用（`studio_theme_primary`）、‹ 上一站、» 播放、› 下一站；「工作台」：取图工作台。
  - **工具**「关节示教」：回零、随机、收起/展开示教；「面板」：场景树、控制面板；「系统」：运行日志、错误抽屉、帮助。
- **构建**（`sim/studio_gui.py::_build_toolbar` 重写，保留方法名与 `studio_toolbar` tag 以兼容源码断言）：`ribbon_tab_row` 一行页签按钮 `ribbon_tab_<key>`（激活页 `studio_theme_ribbon_tab_on`，其余 `off`），`ribbon_body` 内 5 个 `ribbon_page_<key>`（仅激活页 show）；每页各组 `ribbon_group_<page>_<i>`（组间 1 px 竖分隔线 `_ribbon_group_divider`），组内水平行 `ribbon_group_row_*` 放控件，下方 `ribbon_caption_*` 组标题（`_caption_font` + `studio_theme_status_dim`）。check 项 `_ribbon_check_callback(command)` 两参回调按 `marker_ids`/`external_show_axes` 直接 `_apply`（布尔显示开关无副作用）；按钮/页签回调**零参闭包只入队**命令 `ribbon:<token>` / `ribbon_tab:<key>`（`preset:` 前缀直接在回调内调 `_preset`，`noop` 空函数），由 `_pump_commands` 在 pump 线程分派 `_run_ribbon_command` / `_set_ribbon_tab`。
- **状态同步**：`_bind_state_themes` 新增 `studio_theme_ribbon_tab_on`（accent_soft 三态 + text）/`studio_theme_ribbon_tab_off`（bg_panel/bg_hover/bg_active + text_dim）；`_refresh_labels` 同步 `chk_ribbon_external_axes ← state.show_external_axes`、`btn_ribbon_joint_dock` 文案（收起示教/展开示教）；`_toggle_joint_dock` 同步配置按钮 label。
- **深链**：`INSPECT_STUDIO_RIBBON_TAB=<file|assembly|view|plan|tools>` 选择启动页，缺省/无效为 `file`。`_measure_top_chrome` 读 `body_row` 实位自动吸收 Ribbon 高度（`studio_layout.TOP_CHROME_H = 142` 常量未改，仅作首帧估计）。

### 验证
- 新增 `tests/test_t70_ribbon_and_joint_drag.py`（14 项）：页签/分组/控件唯一性与关键 command/preset/theme；`ribbon_commands()` 排除 noop；5 页所有控件实际构建、按钮回调零参、preset 回调 `_preset("iso"/"top"/"front")`、页签/按钮回调只入队不执行；check 回调写状态；`ribbon_tab:view` 切页只显示一页并切主题、未知 key 忽略；`INSPECT_STUDIO_RIBBON_TAB=plan` 深链；每个 command token 在 `_pump_commands` 有真实分派；模拟真实 DPG 2.3.1 几何（group 折叠 pos、child_window 累加）断言 `_item_viewport_rect("joint_dock") == (608, 498, 300, 200)` 与 `_joint_dock_at` 边界；滑块拖动 anchor 在卡内、指针滑出卡外移动帧不转相机、release 后 `_pump_pick` 不选中；卡内滚轮不缩放、滑块编辑时间戳期间画布滚轮被消费、之后恢复；无 anchor 帧的滑块编辑也认领手势；普通画布拖动仍旋转；`_on_joint_edit` 打时间戳并按弧度写入。
- 更新 `tests/test_t29_ui_fixes.py`（标志点开关归属 Ribbon view 页）与 `tests/test_t59_ui_redesign.py`（全局工具栏 Ribbon 页签/分组断言）。t48/t43/t44/t45/t49/t11/t17/t24/t_uiux_* 未改全部通过（`_RichDpg`/`_DpgStub` 等无 `get_item_type` 假体回退旧语义）。
- 全量回归（忽略需 Native 对话框的 t68）：**2378 passed / 2 skipped，EXIT=0**（`results/pytest_full_t70.log`，148.14 s；基线 2373，新增 t70 14 例）。离屏 `--studio`（`INSPECT_STUDIO_RIBBON_TAB=view`）无异常，实测 `body_row pos y=176`、`scene_panel (348,176) 746x224`、`status_bar y=701`，布局未裁切；`results/verification/ribbon/layout.json`/`ribbon_view.png` 本地留档（快照仅捕获 3D 帧）。

## Ribbon 改用现成开源库（pyqtribbon + Qt 壳）并统一 dark 主题（2026-12-23）

### 需求
1. 自绘 DPG Ribbon 与期望的微软 PPT / 最新 PolyWorks Ribbon 样式差距大：若当前界面库不支持，则整体替换界面库。
2. 不要自己实现 Ribbon 框架，尽量使用现成的开源库。
3. 整体软件风格统一 dark 主题，Ribbon 也必须是暗色。

### 方案
- **开源 Ribbon 控件**（`sim/studio_ribbon_qt.py` 新增，约 970 行）：`PySide6-Essentials 6.12.1`（Qt for Python，LGPL-3.0 动态链接）+ `qtpy 2.4.3`（MIT，`QT_API=pyside6`）+ `pyqtribbon 0.7.8`（MIT，FreeCAD 同款 `RibbonBar`）。`StudioRibbonShell(QMainWindow)`：`RibbonBar("")` + `setRibbonHeight(126)` + `setMenuBar` + `addCategory/addPanel`，按 `studio_ui.RIBBON_PAGES` 纯数据生成大按钮 / 小按钮 / 大开关 / 预览下拉菜单（4 路视图勾选 + 全部打开/收起全部）；隐藏备用 app 按钮与快速访问栏、替换折叠与帮助图标。信号 `command(str)`、`checkToggled(str,bool)`、`viewToggled(str,bool)`、`tabChanged(str)`、`resized()`、`closing()`，壳本身不依赖 workspace。
- **图标与数据**：`studio_ui.RibbonItem` 增 `icon`（符号名）与 `size`（large/small），5 页 11 组标签去掉旧符号前缀；`studio_ribbon_qt.icon_for(name,size,color)` 用 Segoe Fluent Icons / MDL2 字形绘制，等轴/顶视/正视用自绘三面体矢量图标（暗底高对比），带禁用灰显与缓存。
- **统一 dark 主题**：`studio_ribbon_qt` 常量与 `studio_ui.PALETTE` 同值（`BG_APP=#0b0e11`、`BG_PANEL=#15191e`、`BG_PANEL_ALT=#1e242b`、`BORDER=#2b323b`、`TEXT=#e6ecf3`、`ACCENT=#2f81f7` …）；`ensure_app()` 设 Fusion + Microsoft YaHei UI 9 + 暗色 QPalette；`QSS` 覆盖 `RibbonBar/RibbonTabBar/RibbonPanel/RibbonToolButton/QMenu/QToolTip`（选中页签蓝下划线、hover/pressed/checked 填充、`[primary="true"]` 蓝底主按钮）；`apply_dark_titlebar(hwnd)` 用 DWM 20/19/35/36/34 设暗标题栏；`_normalise_tab_bar()` 在切页后清掉 pyqtribbon 写死的 `RibbonTabBar::tab:selected{color:black;}`。
- **DPG 视口嵌入**（`ViewportEmbedder`）：工作区保留在 DearPyGui，视口以唯一标题 `InspectStudio Studio Viewport` 无边框离屏创建（避免 `FindWindowW` 误中同名 Qt 顶层窗口），Win32 `SetParent` 嵌入 `shell.host`、去 `WS_POPUP|WS_CAPTION` 加 `WS_CHILD|WS_VISIBLE|WS_CLIPSIBLINGS` 并铺满 host 客户区；`detach()` 恢复原样式。两个关键顺序：attach 前先渲染一帧 DPG（否则下一帧把子窗口样式重置回顶层）；`show()` 前先按 DPR + Ribbon 高度预估 resize（否则首帧 host 客户区为 0 把窗口撑到超大）。
- **混合主循环**（`run_studio`）：`qt_app.processEvents()` → `workspace.pump()`（保留 try/except 恢复）→ `dpg.render_dearpygui_frame()`；循环条件增加 `not (ribbon_shell is not None and ribbon_shell.is_closed())`。退出顺序 `workspace.dispose()` → `ribbon_shell.close()` → `qt_app.processEvents()` → `dpg.destroy_context()` → `qt_module.shutdown_app()`；`shutdown_app()` 仅 `close()+hide()` 不再 `deleteLater()`（延迟删除在退出阶段导致 0xC0000409 / `ucrtbase!memcpy` 堆损坏）。`INSPECT_STUDIO_CLASSIC_UI=1`、Qt 不可用或 attach 失败时回退纯 DPG 窗口。
- **命令与状态**：Qt 信号 → `workspace._queue_command("ribbon:<token>" / "ribbon_check:<token>:<0|1>" / "view_toggle:<name>:<0|1>" / "ribbon_tab:<key>")` → `pump()` 分派 `_run_ribbon_command` / `_apply_ribbon_check` / `_apply({"kind":"view",...})` / `_set_ribbon_tab`（并更新状态提示 `Ribbon：<页名>`）；`_sync_ribbon_state()` 回写 `set_item_states`（`chk_ribbon_external_axes`/`chk_marker_ids_toolbar` 勾选、`btn_tb_prev/next/play/replan` enabled、播放/暂停文案与图标、`btn_ribbon_joint_dock` 收起/展开文案）与 `set_preview_state`。attach 成功后 `dpg.delete_item("studio_menu_bar")` 去掉旧 DPG 顶部菜单（`configure_item(show=False)` 对 viewport_menu_bar 无效）；`studio_layout_mixin._menu_bar_height()` 在 Qt 壳下返回 0，工作区从视口顶部排版。
- **依赖/许可证**：`pyproject.toml` 增加 `PySide6-Essentials==6.12.1`、`qtpy==2.4.3`、`pyqtribbon==0.7.8`；`requirements/constraints-py313-win-amd64.txt` 增至 15 条精确 pin + sha256（含 `shiboken6==6.12.1`），`tools/check_dependency_lock.py` REQUIRED 与 `tests/test_quality_gates.py` 计数同步；`docs/license-evidence.json`（pyqtribbon/qtpy green，PySide6-Essentials/shiboken6 yellow）、`docs/许可证审查记录.md` §一/§十一（LGPL-3.0：动态链接、未修改源码、独立 pip 包可替换、README §13 声明、可回退纯 DPG）、README §13 登记。

### 验证
- 实机 `inspect_studio run --studio --urdf configs/demo_arm.urdf --views …` 多轮：`PrintWindow` 截图为暗色标题栏 + 暗色 Ribbon（文件/装配/视图/规划与仿真/工具 5 页）+ 嵌入的 DPG 工作区（`E:/tmp/final_smoke.png`，attach=True，host 客户区 1504x940）；`PostMessage` 点击页签切到「装配」生效并显示状态提示；真实鼠标点击嵌入视口内「左目」复选框生效（4 路→3 路），证明嵌入后 DPG 输入路由正常；`INSPECT_STUDIO_RIBBON_TAB=view` 启动落在视图页；`WM_CLOSE` 正常退出 `exit_code 0`（多次复测）。
- 测试重写：`tests/test_t70_ribbon_and_joint_drag.py` Ribbon 部分改为 Qt 壳契约（图标/size/纯文字标签、pyqtribbon API 与暗色常量、`_emit_command` 零参只发 token、`ribbon_check` token 应用显示开关、`ribbon_tab` 切页同步 shell 与状态提示、深链合法/非法/已定优先）；`tests/test_t59_ui_redesign.py` Ribbon 源码断言改为 `_build_toolbar` 解析 `RIBBON_KEYS` + `studio_ribbon_qt` 使用 pyqtribbon 与暗色；`tests/test_t48_view_preset_buttons.py` 改为 `preset:*` 零参回调 + `_run_ribbon_command` 各自落到 iso/top/front；`tests/test_t46_session_resilience.py` 渲染循环锚点兼容 shell 关闭条件。
- 全量回归（忽略需 Native 对话框的 t68）：**2379 passed / 2 skipped，EXIT=0**（144.69 s；基线 2378，t70 Ribbon 部分 4→5 例）；`docs/license-evidence.json`、`tools/check_dependency_lock.py` 与 `tests/test_quality_gates.py` 全部通过。

## Ribbon 功能扩充 + 主窗口控件迁入（2026-12-23）

### 需求
1. Ribbon 菜单功能太少：把主窗口中散落的工作流条、交互工具轨、播放/站点按钮、预览停靠条复选框与全开/收起、场景树展开/收起/导入/全部可见等控件迁入 Ribbon。
2. 注意 UI/UX 合理性，让主窗口更清爽；仍用现成 pyqtribbon + 统一 dark 主题。

### 方案
- **数据模型**（`sim/studio_ui.py`）：`RibbonItem.kind` 增 `"check"` / `"status"`（只读就绪灯）；`RIBBON_PAGES` 扩为 6 页 18 组（文件 / 工作流 / 装配 / 视图 / 规划与仿真 / 工具）：工作流页「流程步骤」5 个 check（`wf:setup/part/simulate/capture/review`）+「就绪状态」4 盏 `status` 灯（`ribbon_lamp_*`，`command="noop"`）；视图页「交互工具」（选择/平移手柄/旋转手柄 check + 聚焦按钮）、「传感器预览」4 路 check（`view:<name>`）+ 全开/收起按钮（`views:all`/`views:none`）；规划与仿真页「规划与播放」增上一站/播放/下一站、「视频」规划视频/播放视频；工具页「场景树」展开全部/收起全部（`tree_expand_all/collapse_all`）；保留文件/装配/工具原有功能与 `chk_marker_ids_toolbar`/`chk_ribbon_external_axes`。删除旧 `TOOL_RAIL`/`RAIL_W`/`rail_commands()`，`rail_active_commands(state)` 继续用于交互工具互斥勾选。
- **Qt 壳**（`sim/studio_ribbon_qt.py`）：`_add_item` 按 kind 创建大/小 toggle button（`addLargeToggleButton`/`addSmallToggleButton`，`toggled` 发 `checkToggled`）或只读 `QLabel`；状态灯用 `TONE_COLORS`（与 `studio_ui.PALETTE` 同值）改字色；`set_item_states` 防御式处理 check（`blockSignals`+`setChecked`，回写不回发命令）、label 文本/tone、button 文案/图标；矢量图标新增 `select`（指针）、`focus`（准星）、`points`（点云）；删除废弃 `viewToggled` 信号与预览下拉菜单。
- **命令分派与状态回写**（`sim/studio_gui.py`）：`_pump_commands` 解析 `ribbon_check:` 时用 `rpartition(":")` 取末尾 0/1 标志，支持含冒号 token（`wf:part`、`view:tracker_left`）；`_apply_ribbon_check` 分派显示开关、工作流步骤（`_apply_workflow_step` 打开步骤所属页签并提示）、预览（`_apply kind=view`）、交互工具（仅 value=True 执行 `_run_rail_command`，取消勾选保持工具武装）；`_run_ribbon_command` 增 `focus_selection`、`tree_expand_all/collapse_all`、`views:all/none`；`_sync_ribbon_state` 单次 `apply_states` 回写步骤当前页、四灯（glyph+tone）、三交互工具互斥勾选、四路预览勾选、播放/暂停与禁用态；`_start_ribbon_shell` 删 `viewToggled` 连接；`_apply kind=view` 同步 `chk_/menu_view_/pick_view_`（删除不存在的 `view_toggle_`）。
- **主窗口瘦身**：删除 `_build_workflow_bar`/`_sync_workflow_bar`/`_build_tool_rail`/`_on_rail_click`/`_sync_rail_modes` 及 `tool_rail` child_window；场景树删除 `btn_tree_expand_all`/`btn_tree_collapse_all` 与 `tree_actions` 行（导入/全部可见仍在 Ribbon 文件/视图页）；预览停靠条只留标题、`4/4 路` 摘要与「Ribbon「视图」页可切换」提示（删除 4 个 checkbox 与全开/收起按钮，`preview_dock_summary` 仍实时更新）；返回/播放胶囊 `transport_capsule` 正常页隐藏（仅取图冻结时显示，`_show_capture_result` 调 `_sync_canvas_overlays` 刷新）。`studio_preview_mixin._on_dock_view_toggle` 保留为测试入口，提示统一指向 Ribbon「视图」页。
- **布局**（`sim/studio_layout.py` + mixins）：删除 `TOOL_RAIL_W`/`rail_w`；`TOP_CHROME_H` 142→108（给 Qt Ribbon 高度）；`MIN_WINDOW_W`/`COMPACT_MIN_W`/`NARROW_MIN_W` 与 `usable_w`/`scene_rect`/`apply_split_overrides` 去掉 rail 宽度与间隙（900×600 由 narrow 变 compact，极窄阈值 534）；`_apply_geometry` 不再 resize `tool_rail`；`tree_filter` 宽度 `inner-8`。

### 验证
- 更新测试：t70（6 页/status/check、新 token 分派、冒号 check 分派与已选工具取消不关闭、`StudioRibbonShell` 离屏渲染状态灯/图标/`set_item_states` 不回发信号，共 17 例）；t_uiux_abb_iterations（TOP_CHROME_H=108、工作流条不再在主窗口、`_sync_ribbon_state` 步骤+四灯+工具/预览勾选）；t_uiux_iterations（交互工具互斥由 Ribbon 勾选承载）；t17/t15/t28/t35/t38/t39/t42/t59（rail_w/view_toggle/ToolRail/旧按钮 tag 与提示文案）。
- 全量回归（忽略需 Native 对话框的 t68）：**2381 passed / 2 skipped，EXIT=0**（~150 s）。
- 实机 `PrintWindow` 截图（`INSPECT_STUDIO_RIBBON_TAB=workflow/view/plan`，1600×1000，窗口 1504×940）：工作流页 5 步+四灯（当前页步骤高亮、`ok` 绿），视图页交互工具/四路预览开关/全开收起、规划与仿真页播放组+视频组；主窗口无工作流条/工具轨/树操作行/停靠条复选框，`WM_CLOSE` 退出码 0（`E:/tmp/full_ui_workflow.png`、`full_ui_view.png`、`full_ui_plan.png`）。
- 文档：README §1.7 更新界面说明；本节与 `.workbuddy/memory/2026-12-23.md`、`MEMORY.md` 同步。


## 工件迭代二十遗留决策（2026-12-24）

1. **投影器基线符号不统一（D20-1）**：`cpp/src/SensorModel.cpp::AreaStructuredLightSensor::isMeasurable` 与 `EffectiveProjector` 将投影器放在传感器坐标系 `+projector_baseline_mm`（+333 mm），而 `cpp/src/Measurability.cpp::EvaluateMeasurability` 放在 `-projector_baseline_mm`（-333 mm）。已在 Python 侧规避：当 schema-2 capability 存在时，URDF 目标采样器用权威原生链评分并跳过几何预筛的投影器判据；`--sensors` legacy 路径仍用 `+333`。待决策：统一 C++ 两侧符号约定并重建 `inspect_core`，同时核对历史黄金覆盖/轨迹 SHA256。
2. **自动目标法向阈值（D20-2）**：`target_spec.auto_target_spec_from_mesh` 默认 `AUTO_TARGET_MIN_UP=0.5`（≈60° 侧壁），而 capability `max_incidence_deg=45°`（cos≈0.707）；link_1/link_3 自动目标含侧壁点，覆盖率 0.35~0.44（阈值 0.2 下规划有效，阈值 0.6 会不足）。待决策：是否把 Studio 自动目标的 `min_up` 由 capability 入射角推导，或保留完整上/侧面并靠多站覆盖。
3. **位姿得分卡与规划目标覆盖率解耦（D20-3）**：得分卡按 `configs/score.json` 固定基准评分，规划 `--target-coverage 0.2` 达 0.354/0.4375 时仍显示「D·不合格」。当前按设计区分「单站位姿质量」与「多站规划目标覆盖率」，待决策是否在 UI 标注评分基准或联动目标覆盖率。

## InfoField3D 任务加权可微信息场视点：算法解读、集成与可视化（2026-12-26）

### 来源与需求
- 用户：先详细了解 `D:\Desktop\InfoField3D` 的算法，再把它集成到当前 InspectStudio，并在当前项目里看到算法实现的可视化。
- 上游：Huan Lyu, Yawei Luo（ReLER Lab, 浙江大学），**InfoField3D: Differentiable Information Field for Embodied Task-Oriented View Planning**，arXiv:2611.29230；代码 <https://github.com/lhfbest/InfoField3D>，MIT（`third_party/InfoField3D-LICENSE.txt`）。
- 上游数据流：有向点云 + 任务相关性 → 局部信息单元 → 可微信息场 J(x) → 解析梯度 → 约束连续优化 → 推荐相机位置；上游 demo 用 VLM（MiniLM）文本相似度产生任务权重，并配 OpenGL 四阶段动画。

### 算法解读（源码级）
1. **表面与任务权重**：输入 N 个表面点 `p_i`、单位法向 `n_i`、面积 `a_i` 与几何分组 id；任务相关性 `w_i ≥ 0`（N 或 N×C 通道）。上游由文本「任务描述 → 每 patch 的语义描述向量 → 余弦相似度 → softmax 密度」生成；权重决定每个局部区域对 J(x) 的贡献。
2. **局部信息单元**（`build_scene` / `_partition`）：对每组点做面积加权 PCA，按主方向方差做中位分裂（直到 `max_units` 或组 <16 点）；每个单元：加权质心 `μ_u`、协方差 `Σ_u=(Σ a_i r_i r_i^T)/(Σ a_i)+σ²I`（默认 σ=4 mm）、高斯幅度 `A_u=opacity·Σa_i/√((2π)³|Σ_u|)`。法向射线与球面求交得到映射方向 `d_i`（信息单元的方向分布）；用 4 阶**实球谐**（96 点 Legendre–Gauss 积分 + Funk–Hecke 乘子 K(t)=2exp(2(t−1))）拟合方向响应，得到每个单元的 SH 系数 `B_u`。
3. **场构造**（`Scene.condition` → `prepare_field`）：把任务权重按面积归并成每个单元的 SH 系数与质量；每个有质量的单元既是高斯源 s_i 也是被积单元 u；预计算 `Q_u`、`Q_u(s_i−μ_u)`、二次型、自排除掩码 `keep`、笛卡尔单项式下的 SH 响应及其解析导数、正部平滑 `ε` 与通道归一化。
4. **遮挡与信息量**（`value_and_gradient` / `_evaluate`）：对相机 x 与源 s_i，沿射线方向 d_i 解析积分高斯占用（`segment_partials` 用 `erf/erfc` 给出 ∫A exp(−(at²+2bt+c)/2)dt 及对 a,b 的导数）；得到每个单元对源 i 的遮挡光学厚度 `τ_i = Σ_{u≠i} I_{iu}`；有限光学厚度的 Beer–Lambert 透射率 `T_i = exp(−τ_i·(1+(τ_i/τ0)^p)^(−1/p))`（τ0=3, p=4；τ0→∞ 退化为经典 exp(−τ)）；把 SH 方向响应转到射线方向取正部（`positive = ½(raw+√(raw²+ε²))`），乘透射率后按通道求加权和，得到 C 个任务通道值；`J(x) = exp(mean_c log(max(channel_c, ε_score)))`（通道几何平均）。
5. **解析梯度**：对 J 的相机位置 x 解析求导——包含 SH 响应方向导数、正部导数、透射率对 τ 的导数、τ 对射线方向的导数（`grad -= occlusion·g_d`）、切向投影与端点密度项；不需要有限差分。实测解析梯度与中心差分相对误差 ~6e-11。
6. **约束视点优化**（`recommend`）：在「相机工作空间盒 B（3×2 上下界）− 禁入球 Ball(c,R)」内最大化 J(x)；给定 start 用带解析 jac 的 SLSQP；不给 start 用 SHGO 全局搜索 + SLSQP。上游 demo 记录 SLSQP 回调迭代点，过滤被线搜索拒绝/不可行的试探点后画优化路径。

### 集成设计（InspectStudio 适配）
- **核心** `sim/infofield3d.py`：上游 `infofield3d.py` 的算法原样适配（`uild_scene / Scene.condition / prepare_field / value_and_gradient / recommend` 等数学不变），新增单通道快速评分 `field_scores`（源自上游 `semantics.preview_scores` 思路，用于 1k 相机位置的体积可视化；与 `value_and_gradient` 的分数逐点一致到 1e-16）。MIT 头注 + 许可全文随仓。
- **适配** `sim/infofield_planner.py`：
  - 工件网格（mm）→ 面积加权有向采样（900 点，固定 RNG seed=7；三角形按面积抽样 + 均匀重心坐标 + 面积加权顶点法向插值；每点面积=总面积/N）；同时计算几何摘要 `workpiece_digest` 供叠加层时效检查。
  - 任务权重（替代 VLM）：`curvature` 高曲率棱边（13 近邻法向夹角，95 分位归一 + 0.04 下限）；`all` 全表面均匀；`targets` 载荷 `scene_dataset.targets` 点位置的高斯权重（σ=max(25mm, 0.10·包围盒对角线)，共 9 点）；`up` 朝上表面 (normal·Z)²。无目标点时显式回退曲率并注明，绝不编造目标位置。
  - 相机可行域：工件 AABB + 现场 Scanner 工作距（`_planning_cone()`：standoff≈490 mm、FOV≈38.3°）；工作空间盒 x/y ±max(r+300,1.3·standoff)，z∈[最低点+20mm, 最高点+1.15·standoff]；禁入球半径 max(r+80mm,0.9·standoff)=441 mm；起始距离 max(R+120mm,1.05·standoff)，并按当前 3D 视角 yaw/pitch 方向（或左/右偏 60°、正上方）构造 start，再投影回可行域。
  - `run_infofield`：`build_scene(max_units=160, degree=4, σ=4mm)` → `condition(weights)` → 局部 SLSQP（解析梯度）→ 过滤可行/改善迭代点成路径 → 12×12×8 相机盒内 `field_scores` 体积 → `InfoFieldResult`（权重、点、法向、路径、起点/终点、梯度、J 网格、可行域、digest、耗时、iterations 等）。
  - 单次真机运行（900 点/64 单元/12×12×8 网格 + SLSQP）：**≈0.8–0.9 s**（CPU，无需 GPU；未移植上游可选 CUDA / OpenMP 后端）。
- **可视化** `sim/infofield_view.py`（NumPy+Pillow，无 matplotlib/OpenGL 新依赖）：
  - 1400×900 四阶段仪表盘：① 任务权重（表面采样点热色 + 权重色条）；② 信息场 J(x)（4 200 个盒内体积粒子 / 三线性插值 + InfoField3D 六色色带）；③ 可行域（仅合法粒子 + 紫线禁入球 + 工作空间盒）；④ 视点优化（J 梯度路径箭头、起点/最优标记、相机视锥、加权表面质心瞄准线、J–迭代曲线内嵌）。另有 `weights/field/feasible/optimize` 单阶段大图与未运行占位页（算法四步 + 公式 + 核心 API 说明）。
  - 图像经动态纹理 `infofield_tex` 显示；窗口头显示任务/采样/单元/J 指标；底栏汇总。
- **Studio 集成** `sim/studio_infofield_mixin.py` + `studio_gui.py`：
  - 入口：Ribbon「规划与仿真 → 信息场视点 → InfoField3D」；右侧「规划」页签「信息场视点 → InfoField3D 可视化…」；旧版 DPG 回退模式菜单「规划 → InfoField3D 信息场视点…」。
  - 浮动窗 `infofield_window`：「InfoField3D · 任务信息场视点规划」，任务权重/起始机位/视图下拉 + 「运行 InfoField3D」+「关闭」+「叠加到主画布」；命令 `infofield:run/stage/overlay/close/show` 走 `_pump_commands`，计算在 pump 线程（不在回调里）。
  - 主画布叠加：`infofield_weights`（任务权重着色点云，沿法向抬 1.5 mm 防 z-fight）、`infofield_path`（琥珀→青绿优化路径）、`infofield_camera` / `infofield_camera_start`（最优/起始相机视锥）、`infofield_markers`（起点/最优/瞄准点）；加入 `_populate_scene` 末尾，`_scene_signature` 增加 InfoField 令牌（版本/digest/材料/工件），可随「叠加到主画布」开关重建/移除。
  - 工件/规划更换：`_load_part` 与规划导入成功后调用 `_invalidate_infofield`，清除旧结果、重置占位与摘要、递增 overlay 版本；叠加层另有 digest 时效检查。
  - 窗口登记进 `_FLOATING_VIEW_TAGS`（与 console/help/error/preview_popout 同源），点击/拖动窗口不会选中/旋转主画布下对象（实测 yaw/pitch 不变、状态栏 InfoField 提示不被覆盖）。
- **依赖/许可**：`pyproject.toml` 增 `scipy==1.18.1`（BSD-3，解析 erf/erfc + SLSQP + KDTree）；约束文件 15→16 条精确 pin+sha256、`check_dependency_lock.py`、`test_quality_gates.py`、`docs/license-evidence.json`（scipy green + `third_party_algorithms` InfoField3D green）、`docs/许可证审查记录.md` §十二同步；MIT 全文 `third_party/InfoField3D-LICENSE.txt`。README §1.5/§1.7/§3/§4/§5/§13 更新。
- **未移植/边界**：上游 VLM 语义检索（onnxruntime/tokenizers 与 LIBERO 示例资产）未引入；上游 examples/assets、OpenGL viewer、CUDA/OpenMP 加速后端未引入；InspectStudio 版本是「任务先验 + 单任务通道 + 本地 SLSQP」，不改变既有扫描覆盖规划方法列表，也不把推荐机位直接写入内核轨迹（独立可视化/研究入口）。

### 验证
- 新增 `tests/test_t72_infofield3d.py` 12 例（4.98 s）：解析梯度 vs 有限差分、`field_scores` 与 `value_and_gradient` 一致、约束/改进的 `recommend`、面积加权有向采样/退化网格、4 种任务权重与目标回退、相机可行域与起始机位、demo_part 全流程（600 点/9×9×6 网格；J 0.13→0.19+，路径单调，边界/禁入球、确定性、digest、payload、summary）、四阶段图像/占位图非空且阶段各异、Ribbon token 与 `_pump_commands` 路由、`infofield_window` 浮动窗口登记、mixin 运行/纹理/摘要/失效、主画布叠加几何与 digest 时效检查、依赖/许可台账。
- 真实 DPG（`INSPECT_STUDIO_CLASSIC_UI=1`，1786×968；当前 venv 未安装 PySide6，应用自动回退纯 DPG）流程：
  - `_load_part(configs/demo_part.stl)` → `ribbon:infofield` 打开窗口：bounds `[363,19,1422,963]` 在 client 内，纹理存在，图片 1023×658；窗口控件改动为可读宽度；
  - 真实 `PostMessage` 点击窗口内「运行 InfoField3D」：`_floating_view_at=True` / `_in_scene=False`，yaw/pitch 保持 -0.85/0.42；结果：任务=检测目标附近，900 点→64 单元，J 0.1333→0.1849（+38.8%），19 次迭代，路径 1537 mm，0.81 s，最优机位 (351.6,-177.1,772.6) mm，R=441 mm，FOV 38.26°；状态栏保留 InfoField 提示（未被场景点击覆盖）；叠加层 names = infofield_camera/camera_start/markers/path/weights；
  - 「视图」切「④ 视点优化」重渲染单阶段；「叠加到主画布」关闭→overlay 名称清空、token (0,0)，再开→恢复；关闭窗口后 overlay 仍在；
  - 截图留档：`results/infofield_app_open2.png`（窗口+四阶段）、`results/infofield_app_optimize2.png`（单阶段优化）、`results/infofield_overlay_main.png`（关闭窗口后的主画布叠加）、`results/infofield_overview.png` / `infofield_weights/field/feasible/optimize.png` / `infofield_placeholder.png`。
- 相关 UI/规划回归：`test_t70_ribbon_and_joint_drag.py` 更新 `infofield` command 映射；t59/t29/t48/t26/t11/t19 等 101 例通过；t66 旧未跟踪测试的 scanner 部件计数按新外观 18→19 更新；清除了 6 天前 UI 改版前遗留且已失效的未跟踪测试 `test_t67_preview_reopen.py` / `test_t69_tool_rail_modes.py`（引用已删除的 `_on_rail_click` / 旧 toolbar preview picker）。
- 全量 pytest（清理失效旧测试并更新 t66 计数后）：**2444 passed, 15 skipped, 2 failed + 4 errors**（510.7 s；collect 2465）。全部 6 项失败/错误均位于既有 ``tests/test_t66_urdf_target_sampler.py``：① 4 errors + 1 failure 因本机缺少 ``results/verification/uiux_joint_dock_three_parts/flange_housing_spec.json`` 外部产物；② ``test_station_ordering_prefers_joint_continuity_over_tool_distance`` 断言 ``[2,1,0]`` 不符旧期望 ``[1,0,2]/[2,0,1]``（最近规划排序提交相关，与本次 UI/InfoField 改动无关）；该文件单独运行同样复现（16 passed / 2 failed / 4 errors）。除该文件外其余测试（含新增 t72 12 例）全部通过；同文件 16 例通过。
- 复核：t72 + t70_ribbon + t66 + quality_gates + t68_command_routing + t70_preview_popout 合并运行 **57 passed / 1 skipped**（7.9 s）。

## 启动控制台：AUBO 厂商扩展 URDF warning 静默（2026-12-26）

- **现象**：用户双击启动后控制台出现 14–15 行 `Unknown attribute "start_stop" in .../limit`、`Unknown tag "property" in .../joint`，以及 aubo_i10 的 `Unknown tag "dh_type"/"safety_para"/"friction_coeff" in /robot`，随后是 Open3D 的 `FEngine ... Feature level` 横幅；用户询问「怎么回事」。
- **根因**：`urdf_parser_py.xml_reflection.core.on_error`（默认写 stderr）对 AUBO 官方 URDF 的厂商扩展字段逐项报 Unknown；项目只消费标准 URDF 字段（origin/axis/limit lower-upper/visuals/meshes/关节树），这些扩展不参与运动学与规划，**警告非致命**。`FEngine`/`OpenGL` 行是 Open3D 渲染初始化的正常横幅。已用启动参数（`configs/studio/cell.json` + `aubo_i10.urdf` + `car_door_inner_panel.stl`）实测：warnings 之后 first pump 3.65 s、RC 0，应用正常打开。
- **修改** `sim/scene_builder.py`：新增 `_URDF_VENDOR_WARNING_PREFIXES`（仅 `start_stop` / `property` / `dh_type` / `safety_para` / `friction_coeff` 五个已知前缀）与 `_quiet_urdf_vendor_extensions` 上下文；`SceneBuilder.load_urdf` 在解析期间临时接管 `core.on_error`，仅丢弃上述前缀的消息，其他未知属性/标签仍透传给原 stderr handler；`finally` 恢复原 handler。**未修改 `resources/URDF` 上游文件**，也不改变解析结果（aubo_i10 仍 7 joint、6 转动关节 + world 固定锚点，limit 值不变）。
- **回归**：新增 `tests/test_t73_urdf_vendor_warning_filter.py`（4 例）：aubo_i10 加载不再出现 Unknown 警告且关节/限位正确；5 个内置 AUBO 变体均无警告且各 7 joint；非厂商未知标签（typo）仍透传；上下文结束后原 handler 已恢复。相关 URDF/AUBO 回归 `test_t07_urdf_visual / test_t09_robot_kinematics / test_t69_external_axes_aubo / t73` 共 **79 passed**（4.9 s）。启动复测：stderr 从 15 行 Unknown 降为 **空**，stdout 仅剩 Open3D FEngine 正常横幅；first pump 3.65 s、RC 0。`README` §4 增加启动控制台提示说明。
- 全量 pytest（t73 之后重跑）：**2448 passed, 15 skipped, 2 failed + 4 errors**（540.4 s；collect 2469；比 InfoField 那轮 +4 = 新增 t73）。6 项失败/错误仍全部来自既有 `tests/test_t66_urdf_target_sampler.py`（5 项缺 `results/verification/uiux_joint_dock_three_parts/flange_housing_spec.json` 外部产物、1 项既有排序期望 `[2,1,0]` vs `[1,0,2]/[2,0,1]`），与本次 URDF warning 过滤无关；该文件单独运行同样复现。除该文件外全部通过。

## 启动无界面：PySide6 缺失时未回退可见经典窗口（2026-12-26）

- **现象**：用户反馈「程序运行了，但是界面不出来」。现场检查：`.venv` 中运行着 `inspect_studio run --config configs/studio/cell.json --studio --urdf resources/URDF/aubo_i10/aubo_i10.urdf ...` 的两个 python 进程（18:08 启动）；枚举窗口只有 `InspectStudio Studio Viewport` 位于 `(-6400,-6400)`、大小 1117×628，没有可见的 `InspectStudio Studio` 窗口。
- **根因**：`sim/studio_gui.py::run_studio` 的 `use_ribbon_shell` 只看 `--studio` 且未设 `INSPECT_STUDIO_CLASSIC_UI`，于是**先**创建了离屏无边框视口（`x_pos=-8000, y_pos=-8000, decorated=False, title="InspectStudio Studio Viewport"`）。随后 `_start_ribbon_shell` 检查 `studio_ribbon_qt.available()`：当前 `.venv` 没有 PySide6 / pyqtribbon（`No module named 'PySide6'`），返回 `None`；代码仅把 `use_ribbon_shell=False`，并未重新创建或恢复可见窗口 → 进程正常跑，但唯一视口永远在屏幕外。此前所有手工验收都用 `INSPECT_STUDIO_CLASSIC_UI=1`，因此未覆盖此路径（与 InfoField3D / URDF warning 过滤无关）。
- **修复** `sim/studio_gui.py`：
  - 新增 `_ribbon_shell_ready()`（`studio_ribbon_qt.available()` 且 `ViewportEmbedder.supported()`）、`_ribbon_fallback_reason()`、`_use_ribbon_shell(workspace)`（请求条件 + 真实可用性）。
  - `run_studio` 在 `dpg.create_viewport(...)` **之前**用 `_use_ribbon_shell(workspace)` 决定模式；请求 Ribbon 但不可用时写 INFO 日志「Qt Ribbon 不可用（原因）；使用可见的经典 DearPyGui 窗口」，走可见经典分支（`title="InspectStudio Studio"`, `resizable=True`，由 DPG 居中）。
  - 兜底：若 Qt 可用但 `_start_ribbon_shell` 仍返回 `None`（嵌入/平台失败），对已创建的离屏视口调用 `set_viewport_title("InspectStudio Studio")` / `set_viewport_decorated(True)` / `set_viewport_resizable(True)` / 宽高与居中位置，并写 WARN 日志，避免再次出现无界面进程。
  - Qt 可用时行为不变，仍走原 Ribbon/pyqtribbon 壳。
- **验证**：
  - 复现（修复前，未设 env）：用户进程窗口 `InspectStudio Studio Viewport` @ `(-6400,-6400)`；无 `InspectStudio Studio` 可见窗。
  - 修复后同参数、未设 `INSPECT_STUDIO_CLASSIC_UI` 启动：`studio_ribbon_qt.available() == False`、`FIRST_PUMP 4.23 s`、窗口枚举出现可见 `InspectStudio Studio`，rect `(74,80,1517,892)`；`dpg.output_frame_buffer` 抓得完整 1786×968 经典界面（AUBO i10 + car_door 工件 + 四路预览 + 规划面板）存 `results/fallback_classic_check.png`；退出码 0、stderr 空。已结束修复前遗留的 2 个隐藏进程（26140/25092），并清理验证探针进程。
  - 新增 `tests/test_t74_ribbon_fallback.py`（5 例）：Qt/嵌入能力检查、`_use_ribbon_shell` 对无 queue/无 Qt/显式 classic 的组合、可读回退原因、`run_studio` 在 `create_viewport` 前决策且含兜底恢复、classic 分支标题/resizable。t74 + t72 + t70_ribbon + t70_preview_popout + t69_external_axes_aubo + t73 合并 **98 passed / 1 skipped**（7.7 s）。全量上一轮 2448 passed / 15 skipped（6 项既有 `test_t66_urdf_target_sampler.py` 环境/断言失败与本次无关）；本修复新增 5 例，未重跑全量。
- `README` §4 / §13 补充「未安装 Qt 启动前自动检测并回退可见经典窗口」说明。

## 补交 InfoField3D 未跟踪文件与遗漏回归测试（2026-12-27）

- 用户核对远端发现「没有新加的 InfoField3D 文件」。核查：本地 ``941bf2c 1.集成InfoField3D`` 只包含 **已跟踪文件** 的修改（README/docs/依赖锁/`studio_gui.py`/`studio_ui.py`/`scene_builder.py`/`test_t70_ribbon` 等 12 个文件）；新增的 ``sim/infofield3d.py``、``sim/infofield_planner.py``、``sim/infofield_view.py``、``sim/studio_infofield_mixin.py``、``third_party/InfoField3D-LICENSE.txt`` 与测试 ``tests/test_t72_infofield3d.py`` 等仍是 untracked，未被 ``git add``。远端该 commit 的 ``studio_gui.py`` 已 ``from sim.studio_infofield_mixin import StudioInfoFieldMixin``，缺文件会直接 ImportError。
- 同时本地 master 落后远端 1 个 commit（``06ff664 优化轨迹规划平顺性与表面覆盖率…``，新增自己的 t71–t74 测试）；已 ``git fetch`` + ``git pull --ff-only`` 快进整合，再按原文件名补交 untracked 文件。保留 ``test_t72_infofield3d.py`` / ``t73_urdf_vendor_warning_filter`` / ``t74_ribbon_fallback`` 命名（与远端 ``t72_tracker_min_matched`` 等并存；本仓历来同号多文件，如 t70_ribbon / t70_preview_popout）。
- 补交内容：
  1. InfoField3D：4 个 ``sim/infofield*.py`` + ``third_party/InfoField3D-LICENSE.txt`` + ``tests/test_t72_infofield3d.py``；
  2. 此前同样未跟踪的回归测试：``tests/test_t73_urdf_vendor_warning_filter.py``、``tests/test_t74_ribbon_fallback.py``（对应 941bf2c 中已提交的 URDF 警告静默与启动回退修复），以及更早的 ``tests/test_t66_arm_part_visibility.py``、``tests/test_t68_command_routing.py``、``tests/test_t70_preview_popout.py``。
- 远端代码上回归：t72_infofield3d + t73_urdf + t74_ribbon + t70_ribbon + quality_gates = **45 passed / 2 skipped**；旧 t66/t68/t70_preview = **23 passed**。补交后 ``git status`` 干净，远端 origin/master 与 local HEAD 一致，并用干净 clone 验证 ``import sim.studio_gui`` 成功（不再缺 InfoField 模块）。

## 接口文档 v1.0 与 MCP / Agent 调用适配（2026-12-30）

- **需求**：更新接口文档，并为后续接入 MCP 与 Agent（LLM function calling）调用做好适配。
- **决策**：不改 D12 冻结的 `agent.py`（4 工具 schema 与 AST 导入约束），以两个纯标准库新模块补上「描述层 + 执行层 + 协议层」：`python/inspect_studio/agent_runtime.py` 从 `TOOL_SCHEMAS` 派生 MCP/Anthropic/OpenAI 形状与 `capability_manifest()`，`AgentRuntime` 把 4 个工具映射到 target-spec v1.0 与子进程 CLI `run --headless --out <work_dir>/runs/run-NNNN`，并统一用 `{status, code, message, details}` 错误信封；`python/inspect_studio/mcp_server.py` 提供零 SDK 的 MCP stdio（换行分隔 JSON-RPC 2.0，`2025-06-18`/`2025-03-26`/`2024-11-05`），方法 `initialize` / `notifications/initialized` / `ping` / `tools/list` / `tools/call` / `resources/list` / `resources/read` / `logging/setLevel`，资源 `inspectstudio://contract/agent-tools`、`inspectstudio://contract/mcp-tools`、`inspectstudio://status`、`inspectstudio://docs/interface`。
- **CLI 扩展**：`schema --format {agent,openai,anthropic,mcp}`（`agent` 默认输出保持不变），新增 `mcp [--work-dir DIR]` 子命令；`pyproject.toml` 新增控制台脚本 `inspect-studio-mcp`。
- **明确拒绝而非静默错配**：`cad_face` 带 `feature_ids`（需 CAD 几何）、`parametric_feature`（缺 `shape/origin_mm/axis`）进 `rejected`；`export_report.formats=["csv"]` 返回 `CONFIG_INVALID`（预留格式）。
- **协议约定**：`tools/call` 的参数/业务错误以 `isError:true` + 结构化错误信封返回（LLM 可读并纠正），未知工具/缺 `name`/非对象 `arguments` 走 JSON-RPC `-32602`（未知工具带 `data:{name, known}`），未知资源 `-32002`，批量请求不支持返回 `-32600`；服务端不写 stdout 日志、不访问网络。
- **文档**：新建 `docs/接口文档.md`（v1.0，同时作为 MCP 文档资源内容），同步 `README.md` §1.8/§1.9、`docs/测试方法与自动化自检.md`（易错点 + t89 段）与本报告迭代二十九。
- **验证**：`tests/test_t89_mcp_agent_adapter.py` 23 例通过；`t89+t05_agent_contract+t05_cli+quality_gates` 89 passed；全量 `pytest tests --ignore=tests/test_t68_native_file_dialog.py` → 2756 passed / 3 skipped（219.33 s）；`self_audit --tier quick` passed；真实 `schema --format` 四格式、`mcp` 资源读取（含接口文档 39392 字符）、`tools/call` 错误返回、`mcp_server --version` 与 EOF 退出码 0 均已冒烟。

## 多零件 10 轮规划执行效率优化与问题整改（2026-12-31）

- **需求**：换不同样件迭代 10 次优化测量路径规划执行效率，并整改发现的问题；保持规划结果几何字段、C++ 冻结契约与默认配置不变，确定性要求为同一输入确定性产物逐字节一致（仅 `timing.json` 允许墙钟差异）。
- **10 轮主线**：① `VisualSelfCollisionModel.clear` 布尔判定 + 壳体采样点预过滤（augment 13.1 → 5.8 s）；② `clear` 分块包围球树 + 深度剪枝（→ 4.9 s）；③ C++ 质量矩阵按样本行并行（native evaluate_many 1.28 → 0.59 s）；④ 几何包围球/视锥整行预筛 + `forward_kinematics_batch`（→ 3.3 s）；⑤ 追踪探针/像素射线基底预建、无畸变复用、遮挡分块调优；⑥ 场景 BVH 单条目内容缓存 + `link_frames` 预计算 + smooth_route 增量/向量化（→ 约 2.7–3.1 s）；⑦ `stereo_detections` 标量检测 + 光线模型复用（无 URDF 7 件 tracker_match 215–280 ms，9 次检测 65 → 23 ms）；⑧ CLI 报告复用已建时间轴、bundle/auto-export 复用一次序列化、`plan_bundle.jsonable` 快路径与干净摘要辅助；⑨ C++ `BuildSceneOccluder` 复用场景 BVH 供 `BuildSimulationTimeline` 使用（`simulation.simulate` 458 → 87–97 ms）；⑩ C++ `PosedRayCaster.any_hit_before` 跨刚体跳过已遮挡目标（同夹具 1200 次查询 786.6 → 645.0 ms）。
- **确定性问题整改**：URDF smooth_route 的 `smooth_record["elapsed_s"]` 墙钟进入 `scene_dataset` → `plan_bundle.json` digest 与内容寻址导出目录每次不同；在场景数据集边界改为 `_public_smooth_record` 丢弃 `elapsed_s`，`smooth_route.summary()` 仍保留供诊断；修复后两次运行除 `timing.json` 外全部确定性产物与导出侧车逐字节一致（URDF flange 自动导出统一 `plan_acb514e52f095706`）。
- **兼容性缺陷整改**：迭代 8 的 `jsonable` 快路径 `type(value) is Path` 对 Windows 下 `WindowsPath` 子类失效（落到 `TypeError`）；改为 `isinstance(value, Path)` 快路径之后判断，并新增 t90 嵌套序列化对照测试。
- **语义核查**：无 URDF 5 件 `trajectory.valid=False` 为 `coverage < target_coverage(0.85)` 触发 `coverage_shortfall` 的设计行为（flange/bearing 0.875 → True），非缺陷。
- **回退记录**：迭代 6 存活块批量精确检查（无碰 0.561 vs 0.520 ms、碰撞 1.217 vs 0.875 ms）与 smooth 行级评分缓存（augment 无收益）经实测后完整回退，不进入版本库。
- **验证**：新增 `tests/test_t90_plan_efficiency_iterations.py` 7 例；定向 162 passed；全量 `pytest tests --ignore=tests/test_t68_native_file_dialog.py` → 2763 passed / 3 skipped（167.91 s）；`self_audit --tier quick` passed；7 件无 URDF 真实 CLI 冒烟覆盖/站点与基线一致；structural_bracket 与 URDF flange 确定性产物与新库基线逐字节 SAME；完整 CLI structural 热态 1028–1177 ms（原 1893.8 ms 迭代 8 后水平，初版 2541.7 ms）。

## MIF-ARM（切口 B/C）纯仿真结论、冻结参数与投稿待决事项（2027-01-01）

- **分支与定位**：本地分支 `research/infofield3d-measurement-nbv`；研究代码独立于 C++ 冻结规划契约（不改 `cpp/` 冻结 JSON 字段、不改 Studio 默认规划链）。
- **冻结参数**：`PlanParams` / `MeasFieldParams` / `MetrologyConfig` 默认值冻结（快照 `paper/infofield_mif_arm/data/frozen_params.json`）；主基准反馈源冻结为 `model`，反照率未知失配下建议改用 `obs`/`hybrid` 的结论作为分场景使用建议写入论文而未偷换主参数。
- **诚实统计边界**：对 Greedy NBV 的 eff/feat 优势经 Wilcoxon–Holm 后不显著（`p_holm` 0.1359/0.1357），行程降低 28.0% 仅边缘显著（`p_holm=0.0613`），路径粗糙度降低 81.8% 高度显著；6 工件均值聚合 n=6 检验均无 Holm 0.05 显著（伪重复敏感性已在 6.1 披露）；`posthoc_fill` 覆盖/RMSE 显著优于 MIF 但行程 2.57 倍、粗糙度 12.6 倍；i7 薄板件基线 0 站导致其 RMSE 无定义如实保留。
- **模型边界（非缺陷，待专项决策）**：`arm_feasible` 可行集不含非相邻连杆自碰撞与全实体扫掠 CCD；传感器视轴滚转在 IK 中放开（双目基线方向随滚转变化）；`P_surv` 与噪声参数为仿真假设未做实物标定。论文已列为局限性 L1–L4 并明确纯仿真定位。
- **待用户确认**：选刊与非 OA 模式、是否补实物结构光验证、分场景反馈源建议写法、posthoc_fill 诚实呈现、作者/单位/基金/CRediT/代码公开 DOI 与 AI 声明占位替换、是否 `git push`。详见 `paper/infofield_mif_arm/DECISIONS_FOR_USER.md`。

