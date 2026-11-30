# Open Decisions / Technical Debt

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
