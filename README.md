# InspectStudio — 结构光三维测量路径规划软件

以仿真先行的方式回答一个问题：对「机械臂（可带外部轴）搭载结构光扫描仪 + 球笼标志点 + 固定式双目 Tracker」的测量单元，**给定待测工件与检测目标，能否规划出一条无碰撞、每个检测位 Tracker 都能稳定定位、且测量覆盖达标的轨迹**。

输入是三类检测目标（CAD 面 / 点云区域 / 参数化特征）与 URDF / STEP / IGES / STL 工件，输出是逐站位的关节轨迹、覆盖报告与可行性判定。算法内核 C++17（pybind11 绑定），上层 Python 负责配置、CLI 与 Open3D / DearPyGui 可视化。

## 功能列表

### 场景与建模

- **机械臂 URDF 导入**：按标准 URDF 语义解算（`child = parent @ origin @ R(axis, q)`）；内置 6 轴演示模型 `configs/demo_arm.urdf`（仿真示意几何，非型号参数）。
- **外部轴**：工件侧转台 / 导轨，`robot.json.external_axes` 显式 opt-in；工件轴不进运动链，走 Python 分片编排（每轴角独立评估规划后合并），规划器零改动。
- **工件导入**：STL / OBJ / PLY 走三角网格；STEP / IGES 走 OCP / OCCT 精确 B-rep + 0.02 mm 弦高三角化。
- **检测目标归一**：`cad_face` / `point_cloud_region` / `parametric_feature` 三类输入由内核统一，一个 spec 内可混用多个目标。

### 评估

- **两套覆盖评估器**：面结构光与多线结构光各一套，FOV / 景深 / 工作距离 / 入射角判据同源。
- **Tracker 可见性**：固定式双目内外参 + 球笼标志点，按 N_min 4–6 非共面判据求可见位姿，作为规划前置剪枝。
- **成像正向模型**：辐射链、多频相位展开、真实表面求交、确定性噪声、Phong 半角叶瓣高光拒点；低 / 中 / 高三档，缺参即 fail-closed，不静默降级。
- **有效测量覆盖率**（可选后处理）：几何可测不等于能取到深度。以距离 / 入射角 / 归一化强度三特征拟合四参数 dropout 模型（确定性逻辑回归），把几何覆盖率折算为「有效覆盖率」；无实测数据时可用保守先验。不修改内核判定，几何覆盖率仍是规划的唯一权威。

### 运动学与碰撞

- 6 轴 FK、解析关节限位、阻尼最小二乘 IK；外部轴离散化与扩展空间插值。
- **自研 BVH 碰撞**（capsule-vs-triangle，零第三方碰撞依赖）：三档精度、扫掠检测（CCD）、连杆胶囊安全余量。

### 路径规划

- **三层结构**：L1 站点选择重放 → L2 站点排序 → L3 段内路径（关节空间直线插值 + 碰撞二分定位，不可行时回退双向 RRT-Connect + 捷径平滑）。
- **策略可注入**：规则策略（默认）与 RL 策略，identity baseline 与规则策略逐位等价。
- **时间律**：速度 / 加速度规划为独立产物，支持梯形、退化三角形与七段 S 曲线，不侵入轨迹契约。
- 轨迹契约固定 13 键，与 GUI 示教模型完全解耦。
- **候选视点生成**：Fibonacci 半球准均匀采样 + `look_at` 位姿枚举，贪心集合覆盖把候选压到最少视点后再交给运动学与碰撞规划；纯确定性函数，不与内核规划器耦合。

### 3D 工作台

- **Ribbon 工作台**（`--studio`）：3D 场景是画面主体，左侧是纯图标工具轨（悬停显示名称；`◎ 选择` / `→ 平移手柄` / `◌ 旋转手柄` 为三选一工具组：点「选择」收起 Gizmo 手柄并高亮 ◎，点 → / ◌ 按对应模式重新显示手柄，当前工具始终高亮；运动学页「显示 Gizmo」复选框与三处入口状态同步）加带线框徽标与层级引导线的场景树（机械臂分「基座 / 关节连杆 / 末端工具」三行：前两行各自独立显隐，关掉一行只隐藏该部件、不牵连整条机械臂；「末端工具」行控制法兰上安装的 Scanner，因此与传感器区的 Scanner 复选框同源；分组标题的眼睛一键整组开/关，部分隐藏时组行不灰、眼睛未勾选），右侧控制面板按页签分工并分三组折叠（① 场景对象 ② 属性与参数 ③ 路径规划），表单按 40/60 栅格对齐、数值用等宽字体，「开始规划 [F5]」常驻在面板底部；未导入工件时该按钮置灰不可点。高频动作在顶部图标工具栏（按「工件 / 仿真 / 视图 / 诊断」分组，悬停给提示），低频动作收进「文件 / 视图 / 规划 / 工具」下拉菜单，窗口最底部是一条全局状态栏（规划状态 · 参数状态 · 错误 chip · 快捷键提示）。三栏自适应：窗口变窄时列自动折叠——宽屏双列常驻，中等宽度保留画布与控件栏（场景树由工具栏按钮临时唤出），极窄时只留画布、侧栏单列切换；客户区尺寸是硬上限，布局不会把窗口顶出屏幕，也不会把底边状态栏挤出可视区。
- **分栏可拖拽调整**：场景树 / 3D 画布 / 控制面板之间的分隔条，以及预览停靠条上方的分隔条，均可用鼠标拖动改变尺寸；悬停时鼠标变为左右 / 上下双向箭头，并高亮分隔条，拖动手感与视觉位置一致。自定义尺寸在窗口缩放时按最小宽度 / 高度收敛，不会把控件挤出可视区。
- **3D 直接点选**：单击画布中的工件 / Tracker / 扫描头 / 球笼 / 轨迹点即选中（与场景树、Gizmo 目标共用同一选择模型），双击按命中对象取景，右侧检查器显示名称、图层、可见性、包围盒与姿态；拖拽超过 6 px 判为视角操作，不会误触选中。选中对象以四角括号标出，场景树对应整行高亮、右侧属性同步刷新，三处永远指向同一个对象。
- **3D 视角导航**：左键拖拽旋转、中键拖拽平移、滚轮缩放；`F8` 复位角度 / 距离 / 平移中心，右键仍用于 Gizmo 菜单。三种手势互不依赖修饰键：按住 `Shift`（打字、多选、误触或残留按键状态）不再把左键旋转切换成平移，滚轮缩放也不受影响；平移统一由中键负责。Windows 会把 `Shift`+滚轮投递成水平滚轮 `WM_MOUSEHWHEEL`，而 DPG 2.3.1 的 wheel handler 只报垂直轴，视口钩子因此把水平滚轮的格数入队给 `pump()` 走同一缩放路径。按下瞬间即建立拖拽锚点，鼠标移动帧与按住帧都会驱动相机，2–3 px 的细微拖动也连续跟随，不再被 DearPyGui 的 10 px 拖拽阈值吞掉（旧实现里一次短拖动只锚定、完全不转视角）。平移按垂直 FOV 与画布实测高度换算成 mm/px，1:1 跟手，轨道中心偏移限制在 3200 mm 内；聚焦对象 / 导入工件 / F8 都会把中心带回正确的基准。命中测试以 DPG 实测的 `scene_image` 矩形为准（不可用时用父窗口坐标链回退，替代偏差约 138 px 的几何估算），向外留 8 px 容差，手势开始于画布内时即使指针短暂移出边框也不中断。聚焦预览 / 取图结果把静态 2D 图钉在主画布时 `pump()` 会跳过 3D 重绘，此时旋转 / 平移 / 缩放会先自动返回 3D 场景再作用于同一手势，不会看起来毫无反应，也不会在返回时视角突然跳变；分隔条或 Gizmo 拖拽若结束在窗口外（ImGui 会丢掉全局 release），残留的手势状态由 `pump()` 按物理鼠标按键边沿对账自愈，避免后续旋转被吞或视角按旧锚点大幅乱转。对账只在「没有中键手势」时清理左键残留：中键平移合法持有 `_drag_pos / _camera_pan_mode`，旧逻辑每帧把它清回锚定帧，导致中键平移完全不动。回归见 `tests/test_t45_camera_modifier_independence.py`。
- **渲染循环韧性**：`run_studio()` 的主循环原先裸调 `workspace.pump()`，任意一帧渲染 / 纹理 / 预览异常都会冒泡出循环并 `destroy_context()`（真实 DPG 探针实测 `cli rc 2`、窗口从此不再刷新）——从操作者角度看恰好就是「一开始旋转 / 缩放 / 平移都好，用了几次突然全不动」。现在 `pump()` 被 `try/except` 隔离，异常帧交给 `_recover_from_pump_failure()`：限频（同类异常每 5 秒一条）写入 console 与 stderr 并附 traceback，只重置绘制状态（强制下一帧全分辨率重绘）而**不清任何手势标志**，正在按住的那次拖拽不会被截断；真正卡住的手势由 `_reconcile_input_state()` 的物理按键对账与 3 秒无输入的看门狗自愈。`_upload_canvas()` 的纹理上传也加了固定尺寸纹理不匹配时的回退，避免原生异常再逃逸出 `pump()`。回归见 `tests/test_t46_session_resilience.py`。
- **规划状态与导出门禁**：当前规划状态常驻在窗口最底部状态栏最左侧（图标 + 文案，未规划 / 参数失效 / 证据不完整 / 可导出各用不同字形与颜色），不再占用顶部画布高度。改过参数未重新规划时状态转为「参数未同步」并把「导出…」置灰；灰化由门禁决定，不靠按钮自觉——点击被阻止时状态栏给出具体原因。
- **位姿得分卡片**（画布左上角常驻）：每次运动后实时刷新（播放与示教 ≥ 10 Hz，单步 / 站点切换 / 拖动结束即时刷新），显示 0–100 总分、等级与四个分项——碰撞检测（是否碰撞 / 碰撞对 / 最小距离 / 安全裕度）、Tracker 标志点（期望 / 可见 / 识别 / 正确匹配 / 匹配率）、Scanner 有效覆盖（待测采样 / 有效覆盖 / 覆盖率 / 无效主因 / 重叠率）、姿态连贯性（最大跳变 / 角速度 / 角加速度 / 奇异值比 / 限位接近度）。颜色与字形同时表意（● 合格 / ▲ 警告 / × 不合格 / ◎ 不可用），不靠颜色单独承载信息；「明细」展开每项指标、阈值、原因与建议，并列出按严重度排序的告警，每条告警带「定位」按钮，直接跳到相关关节 / 标志点 / 目标特征 / 轨迹段或打开诊断页；碰撞阻断时总分封顶并标「不合格」。阈值与权重集中在 `configs/score.json`，公式与依据见 `docs/design/04-位姿评分配置与阈值.md`。发生实际穿透的连杆在 3D 画布中同步以红色高亮壳体整体标出（自碰撞两根连杆都染红），碰撞解除后自动恢复原色。仿真时间轴下方另有分站热力条，点击可跳到该站重新评分。
- **仿真证据行**：证据行显式区分「可仿真」与「可生产交付」：`仅仿真 / 碰撞证明状态 / 严格连续碰撞 / 标定状态 / 未解析字段数 / 碰撞模式` 直接读自报告，导出是否被阻断连同原因一起显示，不使用统一的绿色「就绪」。
- **仿真时间轴**：逐站点播放 / 暂停 / 单帧步进 / 跳站 / 倍速（0.25×–4×）/ 循环 / 视角模式，游标与 3D 姿态同源；有运动学时序时按真实秒显示，否则时间轴为归一化基准并在面板上标注。回放只用于观察，不会把规划标成「仿真通过」。
- **诊断模式**：即使当前场景规划不可行（例如目标覆盖率超过硬件可达范围），工作台仍会打开并在状态栏显示红色状态与具体原因，便于检查场景和参数；此时导出始终关闭，命令行仍返回不可行退出码。
- **几何呈现**：URDF `<visual>` 工业造型、末端扫描头与测量视锥、Tracker 双目机身 / 镜头 / 落地支架、碳纤维球笼（截角二十面体实体桁架：60 节点 / 90 筋条 / 12 五边形 + 20 六边形窗口 / 20 颗琥珀色靶球，360° 可视）。
- **四路相机预览（底部停靠条）**：Tracker 左目 / 右目 / Scanner 相机 / Scanner 视场点云，各自可切 RGB / 灰度 / 深度 / 点云；深度由 CPU 光栅化，四种模式逐像素确定。停靠条头部四个复选框可任意勾选 1–4 路并排显示（同一高度预算、按各家原生比例分列，画面在列内居中、3D 画布按实测提示行高度填满面板）；每路标题栏右侧统一放重置 / 弹出 / 收起三个图标，另有「全开 / 收起」。**⊕ 弹出**不再占据主画布，而是打开独立的「传感器预览 · 弹出」窗口：先点 1 路显示单画面，再点第 2 路自动左右并排，3–4 路改为 **2×2 网格**（第三路居中）；再点某一路的 ⊕ 把它收回，窗口标题栏 X 或窗口内「关闭」收起全部。弹窗下沿停在停靠条 ⊕ 按钮行上方，停靠条的 ⊕ 始终可点，窗口按内容自动定尺寸；**弹窗内每路可用鼠标滚轮缩放、左键拖动平移、双击画面重置该路**（与停靠条同一路共用缩放状态，HUD 会显示「缩放 N.Nx」），窗口标题栏的「重置缩放」一次重置全部；拖动弹窗标题栏移动窗口时不会带动 3D 主画布旋转。全部取消后停靠条自动收起、画布取回高度——**顶部工具栏「▽ 预览」下拉**（或「视图 → 传感器预览」菜单 /「视图」页的传感器预览按钮）随时可重新打开任意一路，收起瞬间状态栏也会提示这个入口；画面外的“彩色 / 重置 / 收起”文字按钮已取消。
- **预览分组与双击聚焦**：视图页一键切「Tracker 双目 / Scanner / 全部 / 收起全部」，默认只开 Tracker 双目（位姿判读的基准）；双击任一路画面可把它冻结到主画布大图查看（Tracker 显示左右双目同屏；弹出窗口内双击则重置该路缩放），旋转 / 平移 / 缩放 / 点「返回 3D 场景」都会立即回到三维视图；停靠条标题栏的 ⊕ 则用于弹出独立窗口（见上一条）。全部收起时停靠条整体消失、画布取回高度，顶部工具栏「▽ 预览」、视图菜单或视图页都可随时重新打开。每路 HUD 显示任务相关数字：Tracker 为同步帧 / 检测 / 匹配 / 可见 marker 数 / 站点，Scanner 为工作距 / 覆盖率 / 有效点数。
- **取图工作台**（`F6`）：四步向导——① 选来源（当前位姿 / 规划测量站点 / 示教轨迹点，只显示与该来源相关的字段）② 定位（目标位姿、当前六轴角与「已定位」时刻）③ 预览（相机与显示模式，并列出站点、可见 marker 数、工作距、有效点数；缺数据显示「—」而不是编一个数）④ 捕获。结果以卡片呈现时间 / 来源 / 相机 / 模式 / 分辨率 / 证据状态，导出 PNG 只对冻结结果有效；捕获失败则显示失败卡片：原因 + 建议动作 + 错误编号 + 重试 / 重选来源 / 打开日志。取图只复制仿真结果，不改动规划载荷。
- **可扫描区域高亮**：当前 Scanner 位姿下可测的工件表面实时染琥珀色、其余蓝灰。判定直接调用内核 `SensorModel.is_measurable`，Python 侧不复制 FOV / 景深 / 入射角判据；快档约 10 ms 随拖动跟随，精档额外加 CPU 深度缓冲自遮挡（约 110 ms，位姿静止后补跑一次）；百分比按三角面积加权，状态栏显示占比、诊断页分解被拒原因。
- **工具坐标系 Gizmo**：可操作末端 Scanner、Tracker 双目或被测工件；测量帧上常显 RGB 三轴，支持平移 / 旋转两种模式。Scanner 经 `follow_pose` 反算关节角实时跟随；Tracker 绕三脚架云台关节调姿、工件绕自身中心调姿，两者均为工作台内的夹具姿态，不改变规划结果。在 3D 画布或预览窗口右键可切换平移 / 旋转 / 隐藏手柄，按 `W` 切换世界 / 局部坐标系；手柄烘焙进渲染像素缓冲，无头快照导出同样能看到手柄。
- **轨迹建模**：轨迹点 / 轨迹组 / 多组簿，支持添加、插入、回点、删除、清空、新建/删除组与关节空间回放；世界中以青色小球 + 折线绘制并随图层开关隐藏。只用于示教，不喂规划器。
- **错误记录与恢复动作**：任何失败都以结构化记录留存——状态栏常驻错误 chip（保留稳定错误码），点击展开错误抽屉：最近 20 条记录的原因、建议动作、时间与一个「恢复」按钮（重试 / 重新选择文件 / 重选来源 / 回退上一帧 / 打开诊断 / 打开日志），并可将全部记录连同 traceback 导出为 JSON 报告。预期失败（文件移动、无写权限、输入越界）与程序异常分开标记，后者附带可回报的 8 位编号。
- **Console 运行日志窗**（`F2`）：环形缓冲 + `sys.stderr` 镜像，本进程全部日志（工作台事件与 Filament / Open3D 的 C 层输出）同窗可读；级别过滤、自动滚底、复制全文 / 清空，`INSPECT_STUDIO_LOG_FILE` 运行中每 0.5 s 落盘。Console 是技术日志，操作面的失败说明在错误 chip 与抽屉里。
- **画布交互流畅度**：拖拽轨道 / 滚轮缩放期间画布切到半分辨率档（离屏仍按 1440×900 渲染，上传的是盒式滤波后的 720×450，由控件拉伸显示），松手约 0.2 s 后自动补一张全分辨率帧；取图结果与「聚焦预览」的冻结图始终全分辨率。像素坐标（点选、Gizmo、快照）不随档位变化。诊断页的读回统计会给出「每帧 X ms」，超出 1/30 s 预算时可直接看到。
- **帧完整性守卫**：每次读回都验帧（任一通道亮度 < 3 的像素占比超阈值即判损），损坏帧永不上画布——保留上一完整帧并在下一拍重试，连一帧完整的都没有时给纯背景占位而不给半帧黑块。
- **3D 读回稳定性（默认 OpenGL 后端；线框只作最后兜底）**：Open3D 0.20 的 Windows wheel 默认使用 Filament/Vulkan 后端。本机实测该后端的离屏读回在数百次 `render_to_image()` 后开始持续返回全 0 缓冲，且同进程内不再恢复（独立探针：40 个盒体 + 运动相机，600 次读回自第 169 次起全黑）——这正是「用一会儿 3D 画面变成线框」的根因；线框只是读回彻底失效后的兜底。`sim/render_backend.py` 在创建渲染器之前通过 Open3D 导出的 `EngineInstance::SelectBackend` 切到 Filament 的 **OpenGL** 后端：同一探针 300 次读回 **0 损坏**（本机 RTX 3060 / 驱动 595.97；OpenGL 上下文落在 AMD 核显上，绕开了出问题的 NVIDIA Vulkan 读回）；`INSPECT_STUDIO_RENDER_BACKEND=default` 可关闭，符号不存在或非 Windows 时自动保持默认后端。无头 `scene.png` 同样受益（不再间歇全黑，同参输出逐字节相同）。Vulkan 路径仍保留逐帧读回预算（`_claim_gpu_read`）、上传/读回分帧（`_flush_pending_uploads`）、验帧重试，以及连续 60 帧 / 5 秒以上持续损坏后的 CPU 线框兜底（每 6 秒探测一次，读到完整帧自动切回 3D）；OpenGL 下这些节流自动旁路，画布与预览同帧更新。回归见 `tests/test_t23_render_performance.py`、`tests/test_t47_navigation_fallback.py`、`tests/test_t54_render_backend.py`。

### 命令行与输出

- 五个子命令：`run`（配置 → 场景 → 剪枝 → 覆盖 → 规划 → 碰撞 → 导出）、`validate`（只校验配置并打印溯源）、`schema`（打印 Agent 工具 schema）、`calibrate`（手眼标定）、`quality`（有效测量覆盖率）。`python -m inspect_studio` 与 `inspect-studio` 等价。
- **手眼标定**：eye-in-hand 解 `AX=XB`（轴对齐闭式解 + SE(3) Gauss-Newton 精修）、eye-to-hand 解 Procrustes；多方法对比自动选优、姿态多样性诊断、按靶标在基座系一致性剔除异常样本，输出可直接回填 `flange_to_sensor` / Tracker 外参。仅依赖 NumPy，不需要 OpenCV / ROS。
- **stdout 只输出一份 JSON**（成功为报告、失败为结构化错误），人读日志与规划摘要走 stderr，可直接 `| jq`。
- 产物：`report.json`、`trajectory.json`、`coverage.json`、`uncovered_points.json`、`timing.json`、`summary.md`、`scene.png`。除 `timing.json`（墙钟耗时，标注 `deterministic=false`）外，同一配置两次运行**逐字节相同**。
- **CUDA 可选构建**：自研元素级 kernel（sm_89）可在具备 CUDA 工具链/GPU 的环境中构建；`--verify-cuda` 只表示已覆盖的比较入口一致，不代表完整业务 parity。CPU 质量门是必需路径；当前文档不宣称严格 CCD、完整 CUDA parity、实机可信度或本机已完成构建验证。
- **Agent 工具契约**：仅 schema，供后续 function calling 接入，不改变算法行为。

## 环境要求

| 项目 | 要求 / 已验证环境 |
|---|---|
| Python | `>=3.10`（目标验证环境：3.13.x Windows x64；本工作区不宣称已完成该环境验证） |
| 编译器 | VS2022（Community 或 BuildTools），MSVC 14.44 |
| CMake / Ninja | 无需系统安装，由 pip wheel 提供 |
| 可视化 | `open3d==0.20.0`、`dearpygui==2.3.1` |
| 可选 GPU | CUDA 12.8 / sm_89；仅为可选构建路径，未证明完整业务 parity |

`cl.exe` 不在 PATH 时 CMake 一般能自动发现 MSVC；报找不到编译器先跑 `vcvars64.bat`。

## 安装

```bash
# 构建期依赖（或由 PEP 517 隔离环境自动拉取）
python -m pip install cmake ninja scikit-build-core pybind11

# 配置 + 编译 + 可编辑安装，一步完成
python -m pip install -e .

# 可视化与开发依赖
python -m pip install "open3d==0.20.0" "Pillow==11.3.0"
python -m pip install -e ".[dev]"
```

CUDA 分支默认开启（`USE_CUDA=ON`）；没有检测到 nvcc 时自动回退到 CPU 后端并给出警告。CPU-only 交付仍可用 `-DUSE_CUDA=OFF` 强制：

```bash
# 配置时如需指定工具链/架构（默认自动发现 CUDA_PATH / PATH 中的 nvcc，架构 89）
SKBUILD_CMAKE_DEFINE='USE_CUDA=ON;CMAKE_CUDA_ARCHITECTURES=89' \
CMAKE_GENERATOR='Visual Studio 17 2022' \
python -m pip install -e . --no-build-isolation
# 纯 CPU 构建：-DUSE_CUDA=OFF
```

若环境变量 `CMAKE_CUDA_COMPILER` 指向未安装的旧版本，CMake 会忽略该失效路径并重新探测；增量重编直接用 `bash scripts/build_core.sh`（优先 `.venv` 解释器、按 CMake 缓存匹配 VS 工具链、同步 `.pyd`）。CUDA 版 `.pyd` 动态链接 `cudart64_12.dll`，但不会把运行时 DLL 打进 wheel（许可证约束）；`import inspect_studio` 会自动把 `CUDA_PATH` / 默认安装目录下的 `bin` 通过 `os.add_dll_directory` 加入搜索路径，随后 `import inspect_core` 即可加载。

## 快速开始

```bash
# 一条命令跑完整链路：配置 → 场景 → 可见性剪枝 → 覆盖 → 规划 → 碰撞 → 导出
python -m inspect_studio run \
  --config   configs/cell.json \
  --robot    configs/robot.json \
  --sensors  configs/sensors.json \
  --fidelity mid \
  --backend  cpu \
  --out      results/
```

Windows 下可直接双击项目根目录的 `启动InspectStudio.bat` 打开工作台（脚本按 `INSPECT_STUDIO_PYTHON` → `.venv` → PATH 中的 `python` → `py -3.13` 顺序查找解释器并逐个做真实 import 自检）；`启动InspectStudio.bat check` 只做环境检查不开界面。

等价的命令行形式：

```bash
python -m inspect_studio run --config configs/cell.json \
  --studio --urdf configs/demo_arm.urdf \
  --views tracker_left tracker_right scanner_camera scanner_pointcloud \
  --out results/studio
```

## 输出目录（全部在 `./results/` 下）

所有运行输出统一落在仓库工作目录的 `results/`（已 gitignore），不再写 `E:\tmp` 等仓库外临时目录：

| 路径 | 说明 |
| --- | --- |
| `results/plans/plan_<digest16>/` | 每次规划完成后的自动导出（`plan_bundle.json`、`trajectory.json`、`coverage.json`、`summary.md`），可用 `INSPECT_STUDIO_EXPORT_DIR` 覆盖根目录；Studio F5 重规划与导出按钮、CLI `run` 均写这里 |
| `results/studio/` | `启动InspectStudio.bat`（`--out results/studio`）的当前运行产物（`report.json`、`trajectory.json`、`coverage.json`、`summary.md` 等） |
| `results/verification/<主题或iterationN>/` | 各轮验证/测试产物与脚本（第 1～10 轮迭代、gpu_scanner、性能、UI 专项等） |
| `results/archive/legacy/` | 历史零散截图、日志与扫描候选目录（按原文件名归档） |
| `results/scripts/` | 历史一次性排查脚本 |

目录约定与历史文档路径的对应关系见 `results/README.md`。内核构建脚本 `scripts/build_core.sh` 的临时文件也放在仓库内 `build/tmp/`（同在 E 盘，不占 C 盘）。

## 命令行参数

| 参数 | 说明 |
|---|---|
| `--fidelity low\|mid\|high` | 保真度档位 |
| `--backend cpu\|cuda` | 计算后端 |
| `--sensor area_structured_light\|multi_line_structured_light` | 传感器模型 |
| `--target-coverage 0.95` | 目标覆盖率 |
| `--target-spec PATH` | 检测目标 JSON（可混用多目标） |
| `--set ROOT.path=value` | 点路径覆盖，`ROOT` 取 `cell\|robot\|sensors\|fidelity` |
| `--policy rule\|rl` | 规划策略 |
| `--time-law off\|trapezoidal\|scurve` | 轨迹时间律 |
| `calibrate --samples PATH [--convention ...] [--exclude ...] [--out PATH]` | 手眼标定，输出变换、诊断与配置回填片段 |
| `quality --samples PATH [--no-fit] [--out PATH]` | 拟合 dropout 模型并报告有效覆盖率 |
| `--part PATH` | 本次运行的工件网格（STL/OBJ/PLY/STEP/IGES）。与 `--studio` 同时给出时先载入 3D 视图，按 F5 时连同在工作台里看到的摆放一起进入规划（给了 `--target-spec` 就用它，否则自动在工件朝上的表面生成默认检测目标，规划完成后状态栏会显示规划对象和目标来源）；在工作台里导入的工件同样如此；单独给出时写入 `cell.scene.workpiece_mesh_path`，headless 规划即按真实工件求解，此时必须再给 `--target-spec`（参考 3×3 靶标只定义在替代盒的顶面） |
| `--studio` / `--urdf PATH` | 打开工作台 / 载入机械臂模型 |
| `--views ...` | 启动时打开的预览窗口 |
| `--visualize` / `--headless` / `--screenshot PATH` | 交互窗口 / 不弹窗 / 离屏截图 |
| `--verify-cuda` | 校验 CUDA 后端一致性 |

**退出码**（"参数错误"与"不可行"严格区分）

| 码 | 含义 | 典型 `code` |
|---|---|---|
| 0 | 成功 | — |
| 2 | 参数 / 配置错误 | `CONFIG_INVALID` |
| 3 | 场景不可行 | `COVERAGE_SHORTFALL` / `COLLISION_DETECTED` / `VISIBILITY_FAIL` / `IK_UNREACHABLE` / `INFEASIBLE` |
| 4 | 后端不匹配（CUDA 构建缺失） | `BACKEND_MISMATCH` |
| 5 | 内部错误 | `INTERNAL` |

## 工作台快捷键

| 按键 | 功能 |
|---|---|
| `F1` | 帮助窗口 |
| `F2` | 打开 / 关闭 Console 运行日志 |
| `F5` | 重新规划并应用 |
| `F6` | 打开「取图」工作台 |
| `F7` | 导入工件（也可把 STL / OBJ / PLY / STEP / IGES 文件拖入窗口，等价于 F7） |
| `F8` | 复位视角（在 3D 区域双击等效） |
| `F9` | 播放 / 暂停回放 |
| `F10` | 展开 / 收起诊断面板 |
| `Ctrl+O` | 导入工件 |
| `W` | Gizmo 显示时切换世界 / 局部坐标系 |

`--visualize` 打开的 Open3D 窗口另有自己的按键：`1`–`8` 切图层、`0` 全显 / 全隐、`←`/`→` 上下站点、`Space` 回放、`F1`/`F2`/`F3` 请求 low / mid / high 档位、`R` 复位视角、`H` 打印说明。

## 环境变量

| 变量 | 用途 |
|---|---|
| `INSPECT_STUDIO_Q` | 启动关节角，如 `20,-30,25,10,-20,15`（度） |
| `INSPECT_STUDIO_TAB` | 启动后激活的页签 |
| `INSPECT_STUDIO_DEMO=1` | 启动即演示运动 |
| `INSPECT_STUDIO_CONSOLE=1` | 启动即打开 Console |
| `INSPECT_STUDIO_CAPTURE=1` | 启动即执行一次取图并在画布显示结果（便于无头验收） |
| `INSPECT_STUDIO_LOG_FILE` | 日志落盘路径（运行中每 0.5 s 覆写） |
| `INSPECT_STUDIO_SNAPSHOT` / `_DELAY` | 无头导出画布快照与延迟秒数 |
| `INSPECT_STUDIO_SCORE_JSON` / `INSPECT_STUDIO_SCORE_OPEN` | 无头导出位姿得分报告（含卡片实测矩形与帧率 / 评分节拍）、启动即展开明细 |
| `INSPECT_STUDIO_SCENE_DEBUG=1` | 打印每个场景对象的世界包围盒（定位"画面上多出来的东西"） |
| `INSPECT_STUDIO_FONT_SIZE` | 界面字号 |
| `INSPECT_STUDIO_PYTHON` | 启动脚本使用的解释器 |

## 配置

| 文件 | 内容 |
|---|---|
| `configs/robot.json` | 6 轴 DH / URDF 引用、关节限位、法兰→传感器变换、外部轴数组、碰撞段（连杆胶囊半径 / 安全余量 / 精度档） |
| `configs/sensors.json` | 面结构光与多线结构光两套 FOV / 景深 / 工作距离 / 精度 / 入射角 / 条纹与相位参数 |
| `configs/cell.json` | 球笼标志点排布与 N_min、固定式双目 Tracker 内外参、场景与采样密度、seed |
| `configs/fidelity.json` | 低 / 中 / 高三档噪声、遮挡、光学退化、标定误差开关与强度、N_min |
| `configs/score.json` | 位姿得分的四项权重与等级分界、碰撞最小距离、Tracker 匹配比、覆盖目标与重叠上限、连贯性跳变 / 角速度 / 奇异值比阈值 |

**占位约定**：未知数值用 `null`，未知枚举用 `"TODO_CONFIRM"`，可插拔列表默认 `[]`，可加 `_notes`。实机迁移前必须用标定结果回填，未回填字段会逐条列在报告 `config.unresolved_fields` 中，不做静默兜底。逐字段含义见 `docs/design/02-接口契约与配置规范.md`。

## 目录结构

```
InspectStudio/
├── cpp/                  # C++17 内核：Types / Scene / 传感器与覆盖 / Tracker 可见性 /
│                         #   运动学 / 自研 BVH 碰撞 / 三层规划 / 成像谓词 / CUDA kernel
├── python/inspect_studio/  # 配置加载与校验、确定性场景装配、CLI（run/validate/schema）、
│                          #   报告导出（JSON + Markdown）、Agent 工具契约
├── sim/                  # Open3D 可视化与 Ribbon 工作台：
│                         #   studio_gui / studio_state / studio_layout / studio_log
│                         #   robot_kinematics / urdf_visual / scene_builder / scene_props
│                         #   camera_sim / sensor_views / scan_coverage / tool_gizmo / trajectory_model
│                         #   hand_eye / measurement_quality / viewpoint_sampling
├── configs/              # robot.json / sensors.json / cell.json / fidelity.json / score.json / demo_arm.urdf
├── tests/                # pytest 全量回归
├── third_party/          # 离线构建所需绿灯头文件（Eigen / nlohmann-json）
├── docs/                 # requirements（需求基线）/ design（架构与接口契约）/ decisions
├── CMakeLists.txt        # C++17 + pybind11 + USE_CUDA + EIGEN_MPL2_ONLY
├── pyproject.toml        # PEP 517, scikit-build-core
└── 启动InspectStudio.bat  # Windows 双击启动
```

## 验证边界

Windows CPU 是 required 质量门；`.github/workflows/quality.yml` 负责干净安装、扩展构建、`pip check`、pytest、CLI smoke、确定性产物检查和许可证证据检查。当前工作区没有把本地缺失的 MSVC/CMake/Python 扩展依赖冒充为已验证。完整 swept CCD、完整 CUDA 业务 parity、真实硬件/标定可信度仍是未证明限制。

## 第三方许可声明

本产品使用了下列第三方组件；许可与合规义务记录于 `docs/许可证审查记录.md`。

**Open CASCADE Technology（OCCT）** — 经 `cadquery-ocp-novtk` / `cadquery-ocp-proxy` 绑定，提供 STEP / IGES 精确 B-rep 读取与曲面三角化。
- 许可：OCCT 为 **LGPL-2.1 + OCCT exception**，绑定代码为 Apache-2.0。
- 使用方式：以独立 Python 扩展模块动态加载，**未修改 OCCT 源码**。
- 合规义务（LGPL §6）：①本声明即在产品文档中显著标明使用了 OCCT；②随产品提供所用 OCCT 版本的源码或获取方式（上游 <https://dev.opencascade.org/release>，对应 OCP 7.9.3.1.1 内置版本）；③用户可用修改版 OCCT 重新运行 / 重链接（动态加载，不静态链接）；④若后续修改 OCCT 自身，将以 LGPL 公开该修改；⑤OCCT exception 仅放宽"头文件内容并入目标代码并显著署名"，**不豁免**上述 LGPL 常规义务。
- 完全豁免上述义务需向 Open CASCADE 购买商业许可。
- **未引入** `cadquery` 本体，因而未传递引入 casadi（LGPL）、VTK 等依赖；PyPI 上同名但无关的 `OCP==0.1.x` 是 Node.js IoT 平台，**不是** OCCT 绑定。

**绿灯组件**：Eigen 3.4.0（MPL-2.0，构建时定义 `EIGEN_MPL2_ONLY`，源码随 `third_party/` 提供）、nlohmann/json 3.11.3（MIT）、Open3D 0.20.0（MIT）、pybind11（BSD-3）、urdf_parser_py（BSD-3）、PyYAML（MIT）、lxml（BSD-3）、DearPyGui 2.3.1（MIT，仅作 UI 容器，算法内核不依赖）、Pillow 11.3.0（MIT，用于确定性预览/图像导出）。

**自有资产**：`cpp/src/GeometryPrimitives.cpp` 中的四个几何谓词（point-triangle 距离、Möller–Trumbore 线段-三角求交、线段-线段距离、capsule-AABB slab 剔除）复用自本单位内部仓库，已授权本项目以 Apache-2.0 复用，**不属于第三方组件**；接入时改用 `Eigen::Vector3d` 重写并补充退化输入数值保护，明细见 `docs/内部资产复用授权记录.md`。

**明确未引入**（自研 BVH + 自研几何谓词，零第三方碰撞依赖）：hpp-fcl、python-fcl、FCL、OMPL、Boost.Geometry、CGAL。
