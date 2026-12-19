# InspectStudio 架构 / 算法 / UI-UX 审计与整改（2026-12-20）

- 基线：`33721ce`（master），基线全量测试 2187 passed / 2 skipped
- 方法：C++ 内核关键算法静态审查（几何原语、运动学/IK、两类传感器谓词、覆盖评估、Tracker 可见性）；Studio 真实窗口帧缓冲截图（3587×1974 与 1280×720）+ `INSPECT_STUDIO_LAYOUT_JSON` 实测控件矩形；CLI ↔ Studio 规划回调链路核对
- 原则：必须修的已修；可改可不改的未改；需要产品/算法取舍的列为决策项
- 整改后全量测试：**2190 passed / 2 skipped**（新增 3 例），未提交、未推送

## 一、已整改

| # | 类别 | 问题（证据） | 整改 |
|---|---|---|---|
| F1 | 算法/链路 | 规划页「启用遮挡判据」开关会把规划标脏并提示“关闭后退化为仅视场/景深筛选”，但 `cli._studio_replan` 从不读取 `params["occlusion"]`，每次 F5 都用档位配置的遮挡设置 | `cli._studio_replan` 追加 `fidelity.levels.<level>.occlusion.enabled=<bool>`；tracker 键回退路径保留该覆盖。实测 `occlusion=False` 时回传 payload 的 `parameters.occlusion=False`。测试 `test_studio_replan_forwards_the_occlusion_switch` |
| F2 | 架构/状态一致性 | 规划在线程池中运行时表单仍可编辑；结果返回后无条件安装并清除脏标记，界面显示“参数已同步”，而规划实际用的是提交时的旧参数（控制器的 edit-seq 守卫拿不到这些编辑，因为 `plan_started` 在 worker 返回后才发出） | 提交时记录规划输入子集（`_PLAN_INPUT_KEYS`）；完成时与当前状态比对，不一致则丢弃结果、保持脏标记并提示重新 F5。测试 `test_a_plan_finished_after_a_parameter_edit_is_discarded` |
| F3 | UI | 场景树底部「选中：…」状态条被裁：树体高度只扣了表头常量 236 px，没扣 44 px 页脚（实测页脚 1444+44 > 面板 1464） | 新增 `_tree_body_height()`：按 `tree_body` 实测 y 偏移 + 页脚 + 间距计算；整改后页脚 1407+44 ≤ 1464 |
| F4 | UI | 「待导入工件」提示约 25 字、无 wrap，在 ~12 字宽的树栏被截断 | 加 `wrap=inner`；树体高度已改为实测偏移，多出的一行不会挤掉页脚 |
| F5 | UI | 预览坞面板超出坞底 17 px，HUD 第二行被裁：`DOCK_HEADER_H=34` 是工具条高度，面板实际从 y=51 开始；HUD wrap 固定封顶 360 px，在 1766 px 宽列里折成 2–3 行，占掉图像高度 | 新增 `_measure_dock_header()` 读 `preview_row` 实测 y；HUD wrap 改为从居中图像左缘到列右缘的可用宽度。整改后面板 51+241 ≤ 300−8，HUD 单行（22 px） |
| F6 | UI | 画布宽度 < ~1000 px 时，居中的「尚未导入工件」卡压在左上角位姿得分卡上，两张半透明卡互相透字（1280×720 截图） | 新增 `_score_hud_rect()` / `_empty_card_avoid_score()`：重叠时依次放到得分卡右侧、下方、画布右下角。测试 `test_empty_card_steps_beside_the_score_card_on_a_narrow_canvas` |
| F7 | UI | 参数标签被 110 px 标签列截断：「碰撞余量 (r」「Tracker N」；预览模式下拉 72 px 只剩一个字「彩…」 | 标签改为「碰撞余量」（单位进字段格式 `%.1f mm`）、「最少标志点」，完整术语进 tooltip；模式下拉 96 px |
| F8 | UI | Tracker 放大区匹配表每行显示「mm0」「mm1」：标志点 id 自带 `m` 前缀，GUI 又加一次；原测试把错误输出钉成期望值 | 直接显示 id；测试改为期望 `m0`，并断言不再重复加前缀 |

截图证据（本地，已 gitignore）：`.workbuddy/audit_shots/default`（整改前）、`.workbuddy/audit_shots/after`、`after1280`（整改后）；实测矩形 `layout_default.json` / `layout_after.json`。

## 二、需要你决策的事项

### D1（P0）Studio 里导入的工件不进入规划

- 证据：`cli._apply_part_as_workpiece`（cli.py 第 871 行）在 Studio 会话中直接 `return`，注释写明 Studio 的 `--part` 只用于显示；GUI 导入对话框只改 `state.part_path`，`_studio_replan` 不读它；`sim/` 内没有任何代码写 `workpiece_mesh_path`。
- 后果：界面流程是「02 工件导入 → 03 规划与仿真」，且没导入工件时「开始规划」被禁用，用户自然认为规划的是导入件。实际 F5 规划的是 `cell.json` 的工件与参考 3×3 靶标；而画布上的“可扫描区域高亮”是按导入件算的，两者对象不同。
- 难点：配置了工件网格就必须提供 `--target-spec`（参考靶标只定义在替代盒顶面），Studio 目前没有目标规格入口。
- 选项：
  - A. 导入件进入规划：导入时同时要求/生成目标规格（例如复用 CAD 特征采样生成默认 spec，或提供 spec 选择），F5 走 `workpiece_mesh_path`。改动面大，会影响导出证据。
  - B. 保持只显示：界面明确标注“规划对象：配置工件 + 参考靶标（导入件仅用于显示）”，不再用导入工件作为「开始规划」的前置条件。改动小。

### D2（P1）字号固定 26 px，小窗口 / 100% 缩放下不可用

- 证据：`INSPECT_STUDIO_FONT_SIZE` 默认 26，注释说明按 150% 桌面缩放设计；1280×720 截图中 3D 画布约 750×300、工具轨底部被裁、右面板只剩一个分区可见。
- 选项：A. 按显示器 DPI / 视口高度推导字号与布局常量（横切改动，需重新实测各处“实测预算”）；B. 声明最低支持规格（如 1920×1080 @150% 或 2560×1440 @100%），低于时启动提示。

### D3（P1）规划内核不做背面剔除，与界面高亮语义不一致

- 证据：`SensorModel.cpp` 入射角用 `|n·z|`；`CoverageEvaluator` 只靠“首中点是否等于目标点”过滤；界面 `scan_coverage` 另做 `n·(sensor−p) > 0` 背面剔除（OPEN-DECISIONS 已记录界面侧的这一处理）。
- 后果：闭合网格基本不受影响；单层开放曲面（如 `car_door_inner_panel.igs` 薄板）从背面看时，射线命中的仍是该采样点，内核会计为已覆盖，而界面显示为不可测。
- 选项：A. 内核按 `n·(sensor−p) > 0` 剔除（需要可信的法向朝向，CAD 网格法向不一致时会漏覆盖）；B. 维持 `|cos|`，在报告与界面上注明内核对开放曲面不区分正反面。

### D4（P2）`simulateCapture` 用入射射线反向当表面法向

- 证据：`SensorModel.cpp::CaptureFromRays` 中 `nWorld = -(rotation * localRay)`，命中三角形的真实法向未使用，所以帧模式下入射角 / 投影仪入射角判据形同关闭；`test_t06_p0b_radiometric::test_v7…` 注释承认这一约定。
- 影响：目前只有测试调用 `simulate_capture`，产品链路不受影响。修复需要改 V7 契约。是否现在修由你定。

### D5（P2）`sim/studio_gui.py` 体量

- 现状：19 057 行、单类 506 个方法、302 处 `except Exception`（27 处直接 `pass`）。上次审计时约 6 800 行，增长约 2.8 倍。
- 本轮的 F3/F5/F6 都属于“常量预算与实测布局脱节”，根源之一是布局逻辑散在巨型类中。拆分（布局 / 预览 / 规划编排 / 树）需要单独立项，是否启动由你定。

### D6（P2）预览缩略图过小

- 现状：底部坞高度上限 300 px（设计值 220–300），两路 Tracker 各占 1766 px 宽列，图像只有约 238×149，左右大量空白。
- 选项：HUD 移到图像右侧以释放高度；或放宽坞高上限；或保持现状（双击可放大到主画布）。

## 三、审查过未发现需整改的部分

- 几何原语（Ericson Voronoi 点-三角、Möller–Trumbore、段-段、胶囊-AABB）：退化与尺度处理正确。
- IK：阻尼最小二乘的符号、步长限制、回溯线搜索与 FK→IK→FK 验收正确。
- Tracker 可见性：双目计数、概率乘积的初始化哨兵、非共面（协方差最小特征值）、FIM/GDOP 实现与注释一致。
- 覆盖评估：首中点不匹配目标点时不计覆盖（F8-2 已修）、standoff 中位数语义与头文件契约一致。
- 规划回调已在线程池执行，UI 不会冻结；规划失败时不清脏标记、不伪装为已应用。

## 四、仍然有效的既有边界（本轮未动）

严格 swept CCD、完整球笼碰撞实体、实机标定、CUDA 业务 parity、OCCT 许可证材料仍按既有记录 fail-closed，未改变。

## 五、第二轮：决策项整改（用户确认：除 D2 外按建议修改）

| 项 | 采用方案 | 实现 | 验证 |
|---|---|---|---|
| D1 | A：导入件进入规划 | `cli._route_studio_part`：按规划器自己的 B-rep 容差加载导入件，叠加导入平移；操作员用 Gizmo 改过的工件位姿烘焙进网格（写 `<out>/studio_part/<名>_posed.stl`），无位姿时直接路由原文件 + 平移覆盖；未给 `--target-spec` 时用 `target_spec.auto_target_spec_from_mesh` 从同一网格生成默认目标（朝上表面 n_z ≥ 0.5，面积加权 48 点，闭合网格按外法向、开放网格朝 +Z，`coverage_threshold` = 界面目标覆盖率）并写到同目录。GUI：`_replan_snapshot()` 携带 `part_plan`，导入工件 / 移动工件会标脏，规划完成后状态栏写明规划对象与目标来源。Tracker 位姿、转台点动仍不进规划 | `tests/test_studio_part_planning.py`（9 例）；真实窗口导入 `flange_housing.stl` → F5：规划网格 = 导入文件，目标 `studio_part_upward_faces` 48 点，2 站 |
| D3 | A：内核按目标法向做背面剔除 | `CoverageEvaluator` 对每个位姿计算 `n_target·(sensor − p) > 0`，背面记 `kIncidence`（不新增枚举，序号不变）；零法向不判 | `test_a_sample_viewed_from_behind_is_not_covered`（空场景 / 有网格两种）；黄金 SHA 不变（全量通过） |
| D4 | 修复 | `CaptureFromRays` 用命中三角形的插值法向（工件 + 障碍物取最近命中），删除 `RayHitDistance`；V7 测试改用平面真实法向 | 新增倾斜 70° 平面帧模式全部判为入射角不合格的用例 |
| D5 | 启动拆分（第一期） | `_StudioWorkspace` 拆出 4 个 mixin（方法逐字搬迁）：`studio_layout_mixin`（37 个方法）、`studio_replan_mixin`（7）、`studio_tree_mixin`（42）、`studio_preview_mixin`（31）；共享私有常量/辅助函数移到 `studio_constants.py` 并在 `studio_gui` 回导入，`studio_gui.<名>` 仍可用。`studio_gui.py` 19 057 → 14 625 行。源码文本类测试改读 `tests/studio_source_helper.py` | 全量通过；真实窗口 7 个页签 + Tracker 放大巡检无异常 |
| D6 | HUD 移到图像右侧 | 列宽足够（HUD 可用宽 ≥ 260 px）时 HUD 与空提示移到 `hudcol_<feed>`，图像拿回一行高度；窄列（如 1700 px 四路）保持原堆叠 | 实测 3587×1974 两路：缩略图 238×149 → 285×178，HUD 单行在右侧；新增 2 例 |

### 整改过程中新发现并已修的问题

- 预览卡片状态灯永远显示「○ 离线」：灯是 `add_text`，只改了 `label` 没改值；现同时 `set_value`。
- 场景树「轨迹点 · N」永远显示 0：该行是 `add_selectable`，可见文字是 `label`，代码却 `set_value`（selectable 的值是选中状态）；改为 `configure_item(label=...)`，相关 6 处测试断言随之改为检查 label。

### 仍未处理

- D2（字号固定 26 px）按你的决定保持不动。
- D5 第二期：渲染/相机/拾取（约 3 000 行）、取图工作台、运动学/示教、诊断与日志仍在 `studio_gui.py`。
- `simulateCapture` 的内参射线 `x` 分量按 `fy` 缩放（`fx ≠ fy` 时方向偏），属可改可不改，未动。

整改后全量：**2204 passed / 2 skipped**。内核已重新编译并替换 `.venv` 中的 `inspect_core*.pyd`（原文件备份在 `build/tmp/inspect_core.pre-2026-12-20.pyd`）。
