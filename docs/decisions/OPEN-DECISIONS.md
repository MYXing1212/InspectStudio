# Open Decisions / Technical Debt

Deferred items deliberately **not** executed in the current remediation round.
They are recorded here rather than in code to avoid high-risk refactors that
could regress the frozen GUI/3D contracts.

| Date | Source | Open Item | Related Constraints | Current Leaning | Blocked By | Resolves When | Status |
|------|--------|-----------|---------------------|-----------------|------------|---------------|--------|
| 2026-11-29 | A-04 (architect/QA audit) | Split `sim/studio_gui.py` (~1544 lines) into mixins/modules | Must not break hard constraints 1-5 (DPG callback/pump split, `_safe_render` black-frame recovery, CPU depth rasterisation, matte props, dual kinematics convention); file coverage only ~34.5% | **Partially done in T17**: every size/placement decision moved to the pure-function module `sim/studio_layout.py` (53 unit tests, no GUI import). The remaining split (tabs / scene / previews) is still deferred | Dedicated refactor window + QA re-verification capacity | A future maintenance iteration with a full GUI regression suite in place | open: layout seam extracted, widget split pending |
| 2026-11-29 | QA-A8 (QA audit) | Add a CI assertion on the collected test-case count | No CI runner is configured on this host | Record as recommendation only; do not add a brittle count assertion | CI pipeline provisioning | When a CI job is introduced and the baseline test count is intentionally locked | design-decision-to-evaluate |
| 2026-11-29 | A-09 / A-07 / A-08 (QA audit) | Move IK callback into pump; extract helpers; unify scene-tree data source | Hard constraint 1 (callbacks only set dirty flags / state) must be preserved | **A-07/A-08 done in T17**: the scene tree, the view tab and the group toggles all read `studio_state.SCENE_TREE`/`TREE_GROUPS`; row/spacing/cursor helpers extracted (`_form_row`, `_wrap`, `_pointer`, `_has_item`, `_set_disabled_look`). **A-09 still open**: `_on_ik_solve` still queries DPG inside the callback | Next planning cycle | Scoped refactor with regression tests | partially resolved: A-09 open |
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
