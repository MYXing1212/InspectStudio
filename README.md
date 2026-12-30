# InspectStudio

结构光三维测量路径规划软件：以仿真先行的方式回答一个问题——对「机械臂（可带外部轴）+ 结构光扫描仪 + 球笼标志点 + 固定式双目 Tracker」的测量单元，给定待测工件与检测目标，**能否规划出一条无碰撞、每个站位 Tracker 都能稳定定位、且测量覆盖达标的轨迹**。

| 输入 | 输出 |
|---|---|
| CAD 面 / 点云区域 / 参数化特征三类检测目标；URDF、STEP、IGES、STL 工件 | 逐站位关节轨迹、覆盖报告、可行性判定（JSON + Markdown + 场景截图） |

算法内核为 C++17（pybind11 绑定），上层 Python 负责配置、CLI 与 Open3D / DearPyGui 可视化。

---

## 1. 核心能力

### 1.1 场景与建模

- **机械臂**：按标准 URDF 语义解算（`child = parent @ origin @ R(axis, q)`）；内置 6 轴演示模型 `configs/demo_arm.urdf`（示意几何，非型号参数）；`resources/URDF/` 附带 AUBO i3 / i5 / i7 / i10 / i16 六轴 URDF 及由真实 Collada 外观网格转换的彩色 PLY（自动去掉 `world` 锚点并以 `wrist3_Link` 为末端）。Studio 默认工位使用 AUBO i10 与立式车门检具夹具。
- **外部轴**：规划侧转台 / 导轨由 `robot.json.external_axes` 显式 opt-in（工件轴不进运动链，由 Python 分片编排，规划器零改动）；Studio 侧可导入转台 / 平移轴 / 夹具模型（`resources/models/` 附带常用模型），组成负载森林（工件与其他轴可挂接为负载），实时显示状态转轴，并按当前世界位姿参与碰撞检测、Scanner 覆盖遮挡、Tracker 标志点遮挡与重规划。
- **工件导入**：STL / OBJ / PLY 走三角网格；STEP / IGES 经 OCP / OCCT 精确 B-rep + 0.02 mm 弦高三角化。
- **检测目标归一**：`cad_face` / `point_cloud_region` / `parametric_feature` 三类输入由内核统一，同一 spec 内可混用多个目标。

### 1.2 测量与可见性评估

- **两套覆盖评估器**：面结构光与多线结构光各一套，FOV / 景深 / 工作距离 / 入射角判据同源。
- **Tracker 可见性**：固定式双目内外参 + 球笼标志点，按 N_min 4–6 非共面判据求可见位姿，作为规划前置剪枝。
- **标志点提取质量模型**：入射角、投影椭圆扁率（短轴/长轴 ≈ cos 入射角）、真实检测器像素尺寸、部分遮挡可见率与综合质量分数共同判定；不合格点不计入左/右目检测与匹配数，界面按真实投影椭圆绘制。
- **成像正向模型**：辐射链、多频相位展开、真实表面求交、确定性噪声、Phong 半角叶瓣高光拒点；低 / 中 / 高三档，缺参即 fail-closed，不静默降级。
- **有效测量覆盖率**（可选后处理）：以距离 / 入射角 / 归一化强度三特征拟合 dropout 模型，把几何覆盖率折算为有效覆盖率；不修改内核判定，几何覆盖率仍是规划的唯一权威。

### 1.3 运动学与碰撞

- 6 轴 FK、解析关节限位、阻尼最小二乘 IK；外部轴离散化与扩展空间插值。
- **自研 BVH 碰撞**（capsule-vs-triangle，零第三方碰撞依赖）：三档精度、扫掠检测（CCD）、连杆胶囊安全余量。

### 1.4 路径规划

- **三层结构**：L1 站点选择重放 → L2 站点排序 → L3 段内路径（关节空间直线插值 + 碰撞二分定位，不可行时回退双向 RRT-Connect + 捷径平滑）。
- **策略可注入**：规则策略（默认）与 RL 策略；identity baseline 与规则策略逐位等价。
- **时间律**：速度 / 加速度规划为独立产物，支持梯形、退化三角形与七段 S 曲线，不侵入轨迹契约。
- 轨迹契约固定 13 键，与 GUI 示教模型完全解耦。

### 1.5 视点规划方法（可切换）

`sim/planning_methods.py` 提供统一的 `PlanningScene → PlanResult` 契约，同一工件上可直接对比不同方法：

| 方法 | 名称 | 思路 |
|---|---|---|
| `normal_raster` | 法向光栅（基线） | 法向对齐等距栅格，最近邻 + 2-opt 排序 |
| `visibility_cone` | 可视性锥 + 覆盖贪心 | 入射角 / FOV / 景深 / GSD 四重锥过滤 + 贪心集合覆盖 |
| `nbv` | 贪心 NBV | 增益 × 测量质量 ÷（1 + 行程代价），逐步补盲 |
| `feature_density` | 特征自适应密度 | 邻域法向夹角作曲率权重，棱边加密并加切向补视 |
| `gs_nbv` | 3DGS 辐射场 NBV | 用泼溅渲染的 alpha 置信度替代射线判定 |
| `gain_frontier` | 覆盖增益前沿（weakest-first） | IntelX 式最弱探针优先 + 局部覆盖分量增益/行程打分；无候选视图可测的探针单独标为「无法判定」盲区 |
| `feature_fmq` | 特征测量质量（FMQ） | 针对特征轮廓：深度一致性（偏移点可测）+ 完整性 + KS 均匀性；特征簇分层候选视点 + `λ_f·新变可行特征数 + λ_p·新增可测点` 贪心 |
| `degeneracy_nbv` | 退化感知 NBV（可观性） | 点-面配准信息矩阵 6×6 + 退化模式标签；覆盖率达标后仅在位姿退化且候选能提升最小特征值时才补视点 |

- `feature_fmq`（`sim/feature_viewpoint.py`，思想来源 Zhang et al., *Optics and Laser Technology* 203 (2026) 116282）：特征可显式经 `PlanningScene.features` 传入（`FeatureRegion` 或 JSON 映射），否则自动提取高曲率区域（折板棱边/闭合环按 PCA 与单链接聚类），平面回退为整表面特征。候选视点按法向角分组 → 深度分层 → 传感器 footprint 平面格聚类，在 `max_tilt_deg` 半锥内环状采样 + 确定性抖动；`stats` 暴露 `feature_total/feature_feasible/feature_reports(auto_features,candidates,angular_groups,depth_groups,planar_cells,probes,selection_steps,fmq_all_feasible,events)`，`coverage_basis="feature_points"`（覆盖率按特征采样点而非整面）。Studio 视点规划摘要追加「· 特征可测 m/n」。
- `degeneracy_nbv`（`sim/degeneracy_view.py`，思想来源 Yang, Gai & Da, *IEEE TVCG* 32(12):10642–10656 (2026)）：每视点按入射余弦加权的 `H = Σ w JᵀJ`（`J=[n, ((p−c)×n)/L]`，固定旋转中心与长度尺度方可跨视角累加）；`stats` 暴露 `observability(rank/condition_number/eigenvalues/degenerate_modes/...)、final_rank、final_reliable、degeneracy_repair_events、stop_reason、coverage_basis="surface_probes"`。物理不可观场景（如单平面）覆盖率达标后停止而不烧完视点预算；Studio 摘要追加「· 位姿可观 / 位姿退化 k 向」。

- 统一的 `ScanCone`：宽 / 高 FOV、工作距、景深、最大入射角、检测器像素、GSD 上限，可由内核传感器参数构造。
- 遮挡判定用每相机一张低分辨率深度缓冲 + 3×3 邻域容差，避免逐点射线造成卡顿。
- `sim/scan_verdict.py` 把覆盖分成 covered / uncovered / undecidable 三态：uncovered 是候选视图能测但计划未选，undecidable 是任何候选视图都测不到的结构性盲区；`gain_frontier` 在 `stats["verdicts"]` 输出三态计数，Studio 视点规划摘要会追加「无法判定 N」。
- `audit_views()` 输出可见 / 被挡 / 朝向点数、平均入射角、GSD 与景深判定，解释「为什么这个站位测不到」。
- Studio 规划面板可切换方法并「生成视点规划」，摘要显示视点数量、覆盖率、行程与淘汰原因（仅预览，不改变内核已提交的轨迹）。

#### CAD 特征解析与特征浏览器（特征级 FMQ）

- **解析**（`sim/cad_features.py`）：导入 CAD 后自动解析全部可测特征，输出统一的特征字典（`id` / `kind` / `kind_label` / `center` / `normal` / `area` / `perimeter` / `size_mm` / `points` / `point_count` / `closed` / `source` / `diameter_mm`，圆孔含直径）。STEP / IGES 走 OCP B-rep 平面面 + 内环轮廓（圆 / 直线 / 样条采样、外环减去内环面积），STL / PLY / OBJ 走网格法向连通分量 + 边界环提取，两侧统一做环形均匀重采样、按面积去重（同轴贯穿特征保留大者）并分类为 `hole / slot / rect / aperture / contour`（最小外接矩形、圆度与转角数判定）。`extract_features(path, translation=…, max_points=…, max_features=…, min_area_mm2=…)` 确定性输出（编号按面积降序 `F001…`），`feature_regions(features, transform=…, max_points=…)` 把所选特征转为 `FeatureRegion`（4×4 / 3×4 刚体位姿随工件摆放变换），`feature_kind_counts` 给出分类计数。实测：门板 STEP 28（19 圆孔 / 3 腰形槽 / 2 矩形槽 / 4 开口）、门板 STL 23、`gantry_plate` STEP/STL 均 23、`flange_housing` STEP/STL/OBJ 均 11（全圆孔）、`t8_housing_bracket` STEP/STL 均 9；解析耗时门板 STL 0.45 s / STEP 0.64 s。
- **规划接入**（`sim/studio_replan_mixin.py`）：方法为 `feature_fmq` 且已勾选特征时，将所选特征经当前工件位姿转为 `PlanningScene.features`，只按所选特征生成视点；规划后把 `stats["feature_reports"]` 回写为每特征判定（可测 ✓ / 不可测 ✗、完整度、均匀性），摘要追加「· 已选特征 N」与不可测列表；未勾选任何特征时回退到原有自动提取并提示「· 未选特征：自动提取」；其它规划方法忽略已选特征。
- **工业级特征浏览器**（`sim/studio_feature_mixin.py` + 规划页「③ 特征列表（CAD 解析）」）：
  - 顶部工具条：`全选 / 清空 / 反选（仅可见项）`；类型筛选下拉（`全部 (N)`、`圆孔 (15)`… 实时计数）；编号 / 类型 / 直径 / 面积搜索；`3D 高亮选中 / 当前特征轮廓` 开关。
  - 列表：每行「复选框 + 可选中行」，行标签为 `编号 符号 类型 尺寸 · 面积` + 上次规划判据 `✓/✗`，悬停提示完整中心 / 法向 / 点数 / 面积 / 完整度 / 均匀性；当前行使用 accent 文本与选中态底色高亮（同步 Selectable 选中值，保证 Header 填充可见）。
  - 详情卡：当前特征的中心、法向、尺寸、面积、轮廓点数与上次规划判定（完整度 / 均匀性或「尚未规划」）；无当前特征时给出操作提示。
  - 动作：`仅选当前`（只保留当前特征并自动切换 `feature_fmq`）、`⊕ 聚焦`（按当前工件位姿换算世界坐标并按特征尺寸取景）、`⇅ 排序`（面积↓ / 编号↑ / 类型）、`重新解析`。
  - 3D 叠加：已选特征轮廓为青色、当前特征为琥珀色线段（法向抬升 0.25 mm 防 z-fight），随工件 / 转台位姿一起变换；工件图层隐藏时自动隐藏。状态摘要显示总数、分类计数、已选数、筛后显示数与可测 `f/p`。
  - 兼容：勾选特征时自动把规划方法切到 `feature_fmq` 并在状态栏提示；解析异常只记录错误文本不阻塞 CAD 导入；所有 DPG 调用对无界面 / 测试替身工作区安全降级。

#### InfoField3D：任务加权可微信息场视点（集成）

来自 `arXiv:2611.29230`（Lyu & Luo, *InfoField3D: Differentiable Information Field for Embodied Task-Oriented View Planning*，MIT 算法实现）的 **任务导向观察位置推荐** 已集成到 Studio（独立于上面的扫描覆盖方法，不改变既有规划链路）：

- **算法**（`sim/infofield3d.py`，上游核心适配）：把当前工件网格采样为面积加权的有向表面点；按检查任务给出非负权重；`build_scene` 做 PCA 局部单元 → 各向异性高斯占用 + 4 阶实球谐方向响应；`value_and_gradient(x, field)` 用高斯射线积分 / Beer–Lambert 透射率建模遮挡，返回连续信息场 `J(x)` 及其**解析三维梯度**；`recommend` 在「工作空间盒 − 禁入球」内用解析梯度 + SLSQP 连续优化相机位置。`sim/infofield_planner.py` 负责 InspectStudio 的网格采样、任务权重、可行域与完整运行；`sim/infofield_view.py` 用 Pillow 绘制四阶段面板。
- **任务条件**：`高曲率棱边`（邻域法向夹角）/ `全表面均匀` / `检测目标附近`（载荷 `scene_dataset.targets` 的位置）/ `朝上表面`（法向·Z）。InspectStudio 没有 VLM/CLIP 语义编码器，所以用这些确定性的检查任务先验替代论文中的文本相似度；**信息场构造、方向响应、遮挡积分、解析梯度与约束优化均为 InfoField3D 算法本身**。
- **四阶段可视化**（`规划与仿真 → InfoField3D`，或右侧「规划」页签 → 信息场视点 → `InfoField3D 可视化…`；旧版 DPG 回退模式在 `规划` 菜单）：
  1. **任务权重**：900 个表面采样点按任务相关性着色（热色 = 高相关）；
  2. **信息场 J(x)**：在工作空间盒内采样 J(x) 体积粒子（蓝→红），直观看到「相机站在哪里能看到更多任务信息」；
  3. **可行域**：工作空间盒 − 禁入球（紫线球）内仅保留合法粒子；
  4. **视点优化**：起点 → 最优机位的梯度引导路径、最优相机视锥、起点/最优 J 值与迭代曲线。
  也可用窗口内「视图」下拉放大任一阶段；底部/摘要显示 `J 起始 → 最优`、提升百分比、迭代次数、路径长度、最优机位坐标。
- **主画布叠加**：默认开启「叠加到主画布」：任务权重点云、优化路径、起点/最优标记、最优与起始相机视锥直接画在当前 3D 场景中；关闭 InfoField3D 窗口后仍保留，可在 Ribbon / 右侧按钮重新打开或关闭「叠加到主画布」。窗口本身与其它浮动窗一样登记为浮动视图，点击/拖动窗口不旋转主画布。
- **参数与约束**：相机工作空间由工件 AABB + 现场 scanner 的 `working_distance`（`_planning_cone()`）推导；禁入球半径 `max(包围球半径+80 mm, 0.9×工作距)`；起始机位来自当前 3D 视角方向（或左/右偏 60°、正上方），始终投影回可行域。导入/更换工件或规划数据后旧结果自动失效（覆盖层同步移除），需重新运行。
- **依赖/许可**：`scipy==1.18.1`（BSD-3-Clause，解析误差函数 `erf/erfc` 与 SLSQP）；InfoField3D 上游 MIT 许可原文见 `third_party/InfoField3D-LICENSE.txt`，`sim/infofield3d.py` 文件头保留出处/版权/修改说明；未引入上游示例数据、VLM/ONNX 模型与 OpenGL 查看器。详见 `docs/许可证审查记录.md` §十二。

#### 论文同款配图与画布外观（`sim.paper_figures` / `sim.figure_style`）

- **外观预设**（`sim/figure_style.py`）：`dark`（默认工作界面）/ `light`（浅灰）/ `white`（白底论文），每套统一给出背景 RGBA、地面网格与轴线、面板/边框/文字层级、工件网格与 8 色系列色板；Studio 实时视口、状态校验与配图渲染共用同一份纯数据。
- **实时画布**：Ribbon「配图」页可切换 3D 画布背景（`scene_bg` 动作）与显示/隐藏地面网格（`layer:grid`）；场景重建签名包含主题，切换后立即重绘背景与按主题着色的地面网格，导出的场景配图跟随当前背景与网格开关。
- **论文式配图**（`sim/paper_figures.py`，纯 **Pillow + NumPy** 软件渲染，无 matplotlib，确定性）：
  | 类别 | 文件 | 内容 / 对应论文图 |
  |---|---|---|
  | `scene` | `scene.png` | 干净场景图：工件实心网格、机械臂骨架、夹具/障碍淡色、轨迹/站点 `S1…`、图例、X/Y/Z 轴与题注 |
  | `feature` | `feature_sheet.png` | 2×2 特征配图（Fig.12 同款）：(a) 特征簇与采样点 (b) 候选视点 (c) 规划视点与路径 (d) 各特征完整性 C / 均匀性 K 柱状与 `c_thr`/`k_thr` 阈值 |
  | `compare` | `method_comparison.png` | 全部 8 种规划方法在同一工件、同一传感器锥下的覆盖率 / 视点数 / 路径长度对比柱状图 |
  | `observability` | `observability.png` | 退化感知 NBV：(a) 选中视点与路径 (b) 对数刻度位姿信息矩阵特征值谱与退化模式 (c) 秩/条件数/覆盖率/修复事件/停止原因摘要 |
  | `schematic` | `framework.png` / `clustering.png` / `candidate_viewpoints.png` / `measurability.png` | 方法原理示意图（Fig.4–7 同款）：算法框架、特征点四步聚类、局部坐标系与锥环候选视点、深度一致性可测判定（遮挡射线与辅助轮廓） |
- **命令行**：`python -m sim.paper_figures --figure all|scene|feature|compare|observability|schematic --part <mesh> --out results/figures --theme white|light|dark --grid --language en|zh [--width N --height N]`；成功输出单份 JSON（`status/kind/files/out_dir`），缺工件或未知类别返回码 2，渲染失败返回 1。
- **Studio 导出**：Ribbon「配图」页的「场景配图 / 特征配图 / 方法对比 / 可观性图 / 原理示意 / 全部导出」按当前工件（含转台姿态）、传感器锥、画布主题与「英文标注」开关导出到 `results/figures/<时间戳>-<类别>/`，状态栏与 Console 日志给出路径/文件数；未导入工件时提示先导入网格。紧邻的「打开导出目录」按钮一键在系统文件管理器中打开上次导出目录（尚未导出或目录已删除时打开 `results/figures`，不存在则自动创建）。
- **许可**：所有配图由本项目用 Pillow 自绘（几何与数据来自现有规划/特征/可观性模块），未复制论文中的任何图像或表格；详见 `docs/许可证审查记录.md` §十四。

### 1.6 3DGS 辐射场

- **标准格式**：读写 INRIA 3DGS `.ply`（`f_dc_0..2 / opacity / scale_0..2 / rot_0..3`），与 gsplat、LichtFeld、gaussian-splatting 产物互通。
- **双后端**：`gsplat`（Apache-2.0，GPU 光栅器）与内置 NumPy EWA 光栅器；`auto` 在无 CUDA 时自动回退，代码路径不变。
- **real2sim 桥接**：`splat_from_mesh()` 将 CAD 三角网采样为沿法向压扁的各向异性高斯，供 `gs_nbv` 与后续重建结果复用。
- **Windows 适配**：自动加载 VS2022 工具链、过滤 GCC 专用编译参数、按本机 GPU 固定 CUDA 架构以复用 JIT 缓存；首次构建约 2–3 分钟，之后毫秒级。

### 1.7 3D 工作台

Ribbon 工作台（`--studio`）：顶部 7 页 Ribbon（文件 / 工作流 / 装配 / 视图 / 配图 / 规划与仿真 / 工具，含工作流步骤与就绪灯、交互工具、四路预览开关、画布主题/网格与论文配图导出、场景树展开/收起、播放与视频命令）与嵌入的 3D 场景，左侧场景树，右侧分组折叠的控制面板，底部全局状态栏；主窗口不再另设工具轨/工作流条/播放条。

- **布局**：三栏自适应（宽屏双列 → 中宽保留画布与控件栏 → 极窄单列）；场景树 / 画布 / 面板之间的分隔条可拖动，尺寸按最小宽高收敛。
- **导航**：左键旋转、中键平移、滚轮缩放，`F8` 复位；`Shift` 不改变左键语义；Windows 水平滚轮并入同一缩放路径；拖拽结束在窗口外由物理按键对账自愈。
- **选择**：单击画布对象即选中（与场景树、Gizmo 共用同一选择模型），双击取景，拖拽超过 6 px 判为视角操作。
- **相机预览**：Tracker 左 / 右目、Scanner 相机、Scanner 视场点云四路，可切 RGB / 灰度 / 深度 / 点云；在 Ribbon「视图」页勾选 1–4 路预览（可并排停靠）或独立弹出窗口（1 路单画面 / 2 路并排 / 3–4 路 2×2），支持滚轮缩放、左键平移、双击重置。
- **可扫描区域高亮**：直接调用内核 `SensorModel.is_measurable`，当前位姿可测表面实时染琥珀色，百分比按三角面积加权。
- **零件表面法线与实时帧性能**：工件、外部轴体与扫描覆盖网格统一使用折痕感知法线（`sim.visualizer.crease_surface`，硬边阈值 35°，按「顶点 + 法线簇」拆分并面积加权），避免焊接 / 细化网格在孔口与翻边处把相邻面法线混入整片平面、产生随视角滑移的条纹；转台 / 位姿移动时原地刷新拆分顶点与法线，覆盖色按拆分映射投影到渲染顶点。实时链路另含判帧抽样（空白帧均值与未照亮比例）、位姿与对象变换 / 传感器帧缓存、Gizmo 字体缓存与第二遍原地合成（详见 `docs/工业零件测量路径规划测试报告.md` 迭代二十七）。
- **InfoField3D 信息场视点**：独立浮动窗「InfoField3D · 任务信息场视点规划」展示任务权重 → 信息场 J(x) → 可行域 → 解析梯度/SLSQP 视点优化四阶段，并可把权重点云、优化路径、起点/最优点与相机视锥叠加回主画布（见 §1.5 末）。
- **特征浏览器**：右侧「规划」页「③ 特征列表（CAD 解析）」支持按类型筛选（含计数）、编号/类型/直径/面积搜索、三种排序、全选/清空/反选、逐行「复选框 + 可选中行」与当前行详情卡（中心 / 法向 / 尺寸 / 面积 / 点数 / 上次规划判定），并提供「仅选当前」「⊕ 聚焦」「重新解析」；勾选特征自动切到 `feature_fmq` 并按所选特征规划，所选（青色）/ 当前（琥珀色）轮廓在 3D 视口高亮并随工件位姿移动（见 §1.5）。
- **位姿得分卡片**：0–100 总分与四个分项（碰撞、Tracker 标志点、Scanner 有效覆盖、姿态连贯性），阈值与权重见 `configs/score.json`。
- **仿真与回放**：逐站点播放 / 暂停 / 单帧 / 跳站 / 倍速 / 循环，回放只用于观察，不会把规划标成「仿真通过」。
- **取图工作台（F6）**：来源 → 定位 → 预览 → 捕获四步向导，导出 PNG 只对冻结结果有效。
- **可观测性**：Console 日志窗（F2）、结构化错误抽屉（稳定错误码 + 恢复动作）、每帧耗时与帧完整性守卫、读回损坏时自动切换线框兜底。
- **渲染后端**：默认用 OpenGL 后端规避 Open3D 0.20 Filament/Vulkan 在 Windows 上的读回失效；`INSPECT_STUDIO_RENDER_BACKEND=default` 可关闭。

### 1.8 命令行与产物

- 子命令：`run`（配置 → 场景 → 剪枝 → 覆盖 → 规划 → 碰撞 → 导出）、`validate`、`replay`、`schema`、`mcp`（MCP stdio 服务端）、`calibrate`（手眼标定）、`quality`（有效测量覆盖率）、`scanner-template`（Scanner 模板库）。
- `schema` 输出 Agent 工具契约（仅 schema，供 function calling 接入，不改变算法行为）：默认 `--format agent` 为 D12 冻结 schema（`implementation: "contract_only_decision_D12"`）；`--format openai|anthropic|mcp` 输出对应协议适配形状（含 `contract_version` / `runtime_version`）。
- **手眼标定**：eye-in-hand 解 `AX=XB`（轴对齐闭式解 + SE(3) Gauss-Newton 精修），eye-to-hand 解 Procrustes；仅依赖 NumPy。
- **stdout 只输出一份 JSON**（成功为报告、失败为结构化错误），人读日志走 stderr，可直接 `| jq`。
- **确定性**：除 `timing.json`（标注 `deterministic=false`）外，同一配置两次运行逐字节相同。
- **CUDA 可选构建**：自研元素级 kernel（sm_89）可在具备 CUDA 工具链的环境中构建；CPU 质量门是必需路径。

### 1.9 Agent / MCP 接入（接口文档）

对外接口的权威说明见 **[`docs/接口文档.md`](docs/接口文档.md)**（CLI / Python API / Agent function calling / MCP 全量契约，含字段表、错误码、示例会话；同时作为 MCP 资源 `inspectstudio://docs/interface` 提供）。

- **冻结边界不变**：`python/inspect_studio/agent.py`（D12）保持「仅 schema、`execute()` 恒抛」，4 个工具、`AGENT_CONTRACT_VERSION=1.0.0`、仅 stdlib 的 AST 约束均未改动。
- **适配层**（`python/inspect_studio/agent_runtime.py`）：`mcp_tool_descriptors()` / `anthropic_tool_definitions()` / `openai_tool_definitions()` / `capability_manifest()` 从冻结 schema 派生协议形状；`AgentRuntime.call_tool()` 把 4 个工具映射到真实工作——`set_detection_targets` 写 target-spec v1.0（经真实 `target_spec` 校验）、`set_coverage_threshold` 映射 `--target-coverage` 与 per-target 容差、`run_plan` 以子进程执行 `python -m inspect_studio.cli run ... --out <work_dir>/runs/run-NNNN --headless`、`export_report` 复制最近一次运行的产物（`json`/`markdown`，`csv` 保留未实现；可选 `scene.png`）。
- **MCP 服务端**（`python/inspect_studio/mcp_server.py`）：零第三方 SDK 的 stdio JSON-RPC 2.0——`initialize`/`ping`/`tools/list`/`tools/call`/`resources/list`/`resources/read`/`logging/setLevel`，协议版本 `2025-06-18` / `2025-03-26` / `2024-11-05`；资源 `inspectstudio://contract/agent-tools`、`inspectstudio://contract/mcp-tools`、`inspectstudio://status`、`inspectstudio://docs/interface`；工具业务错误以 `isError: true` + 结构化错误信封返回，未知工具/非法参数走 JSON-RPC `-32602`。
- **启动方式**：`inspect-studio-mcp [--work-dir DIR]`、`python -m inspect_studio.mcp_server [--work-dir DIR]`、`python -m inspect_studio mcp [--work-dir DIR]`；stdin EOF 退出码 0。
- **明确拒绝而非静默错配**：`cad_face` 带 `feature_ids`（需 CAD 几何）、`parametric_feature` 目标（缺 `shape/origin_mm/axis`）、`export_report.formats=["csv"]` 均返回/记入 `CONFIG_INVALID` 类拒绝信息。
- 约束：不引入新依赖、不访问网络、不 import `inspect_core` 于适配层；运行期通过子进程隔离 CLI 的 stdout 保护（Open3D 横幅）。

---

## 2. 架构

```
configs/*.json ──► python/inspect_studio（配置校验 / 场景装配 / CLI）
                              │
                              ▼
                     cpp/（C++17 内核，pybind11）
      Types · Scene · 传感器与覆盖 · Tracker 可见性 · 运动学
      自研 BVH 碰撞 · 三层规划 · 成像谓词 · CUDA kernel
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
      report / trajectory /          sim/（Open3D + DearPyGui）
      coverage / summary              工作台 · 四路预览 · 视点规划 · 3DGS
```

---

## 3. 目录结构

```
InspectStudio/
├── cpp/                    # C++17 内核与 CUDA kernel
├── python/inspect_studio/  # 配置加载、场景装配、CLI、报告导出、Agent 工具契约
├── sim/                    # 可视化与工作台
│   ├── studio_*.py         #   GUI / 状态 / 布局 / 日志 / 重规划
│   ├── camera_sim.py       #   Tracker 成像、检测与质量模型
│   ├── sensor_views.py     #   传感器视图投影
│   ├── scan_coverage.py    #   覆盖评估
│   ├── planning_methods.py #   可切换视点规划方法
│   ├── gsplat_scene.py     #   3DGS 场景、PLY 读写与光栅器
│   ├── infofield3d.py      #   InfoField3D 上游算法核心（MIT 适配）
│   ├── infofield_planner.py#   工件采样 / 任务权重 / 可行域 / 运行结果
│   ├── infofield_view.py   #   四阶段 InfoField3D 可视化（NumPy + Pillow）
│   ├── studio_infofield_mixin.py # 窗口 / 命令 / 纹理 / 主画布叠加
│   └── ...                 #   机器人学 / 场景构建 / Gizmo / 轨迹 / 标定
├── configs/                # robot / sensors / cell / fidelity / score / demo_arm.urdf / scanners
├── tests/                  # pytest 全量回归
├── third_party/            # Eigen / nlohmann-json 离线头文件
├── docs/                   # requirements / design / decisions / research
├── scripts/                # build_core.sh / run_tests.py / 部件生成
├── CMakeLists.txt          # C++17 + pybind11 + USE_CUDA + EIGEN_MPL2_ONLY
├── pyproject.toml          # PEP 517, scikit-build-core
└── 启动InspectStudio.bat    # Windows 双击启动
```

---

## 4. 环境要求

| 项目 | 要求 / 已验证环境 |
|---|---|
| 操作系统 | Windows x64（已验证 Windows 11） |
| Python | `>=3.10`（已验证 3.13） |
| 编译器 | VS2022（Community 或 BuildTools），MSVC 14.44 |
| CMake / Ninja | 无需系统安装，由 pip wheel 提供 |
| 可视化 | `open3d==0.20.0`、`dearpygui==2.3.1`、`Pillow==11.3.0` |
| 信息场视点 | `scipy==1.18.1`（BSD-3-Clause；InfoField3D 解析射线积分 / SLSQP） |
| 可选 GPU | CUDA 12.8 / sm_89（3DGS GPU 后端与 CUDA kernel 构建） |

`cl.exe` 不在 PATH 时 CMake 一般能自动发现 MSVC；报找不到编译器先执行 `vcvars64.bat`。

> **启动控制台提示说明**：stdout 中的 `FEngine ... / FEngine resolved backend: OpenGL / Feature level` 是 Open3D 渲染后端的正常初始化横幅，不是错误。AUBO 官方 URDF（`resources/URDF/aubo_i*`）带厂商扩展字段（`<limit start_stop>`、`<property>`、`<dh_type>`、`<safety_para>`、`<friction_coeff>`），`urdf_parser_py` 原本会为每个字段向 stderr 打一行 `Unknown attribute/tag`；这些字段不参与运动学/规划，现已在 `SceneBuilder.load_urdf` 内按已知集合静默（不修改 URDF 文件，其他未知标签警告仍原样透传）。
>
> **没装 Qt 时不会“后台运行但没界面”**：启动时 `run_studio` 先检查 PySide6 / pyqtribbon / 视口嵌入是否真的可用；不可用（当前 `.venv` 即如此）或设置了 `INSPECT_STUDIO_CLASSIC_UI=1` 时，直接创建**可见的经典 DearPyGui 窗口** `InspectStudio Studio`，不会先创建 −8000 离屏 Ribbon 视口。若 Qt 壳在嵌入阶段意外失败，也会把离屏视口恢复为可见经典窗口并写 WARN 日志。

---

## 5. 安装

```bash
# 构建期依赖
python -m pip install cmake ninja scikit-build-core pybind11

# 配置 + 编译 + 可编辑安装
python -m pip install -e .

# 可视化与开发依赖（scipy 用于 InfoField3D 信息场视点，已写入 pyproject 依赖）
python -m pip install "open3d==0.20.0" "Pillow==11.3.0" "scipy==1.18.1"
python -m pip install -e ".[dev]"
```

CUDA 分支默认开启（`USE_CUDA=ON`），未检测到 nvcc 时自动回退 CPU 后端并给出警告；纯 CPU 构建可强制关闭：

```bash
SKBUILD_CMAKE_DEFINE='USE_CUDA=ON;CMAKE_CUDA_ARCHITECTURES=89' \
CMAKE_GENERATOR='Visual Studio 17 2022' \
python -m pip install -e . --no-build-isolation
```

- 增量重编：`bash scripts/build_core.sh`（优先 `.venv` 解释器、按 CMake 缓存匹配 VS 工具链、同步 `.pyd`）。
- CUDA 版 `.pyd` 动态链接 `cudart64_12.dll`，运行时 DLL 不打进 wheel；`import inspect_studio` 会通过 `os.add_dll_directory` 加入 `CUDA_PATH` 下的 `bin`。
- **3DGS GPU 后端（可选）**：

```bash
python -m pip install -e ".[3dgs]"    # torch + gsplat
```

首次调用会自动 JIT 编译 CUDA 扩展（约 2–3 分钟），产物缓存在 `%LOCALAPPDATA%\torch_extensions`；无 CUDA 环境自动使用内置 NumPy 光栅器。

---

## 6. 快速开始

```bash
# 一条命令跑完整链路
python -m inspect_studio run \
  --config   configs/cell.json \
  --robot    configs/robot.json \
  --sensors  configs/sensors.json \
  --fidelity mid \
  --backend  cpu \
  --out      results/
```

Windows 可直接双击 `启动InspectStudio.bat` 打开工作台（按 `INSPECT_STUDIO_PYTHON` → `.venv` → PATH `python` → `py -3.13` 顺序查找解释器并做 import 自检）；`启动InspectStudio.bat check` 只做环境检查。

等价的命令行形式：

```bash
python -m inspect_studio run --config configs/studio/cell.json \
  --studio --urdf resources/URDF/aubo_i10/aubo_i10.urdf \
  --part configs/car_door_inner_panel.stl \
  --views tracker_left tracker_right scanner_camera scanner_pointcloud \
  --out results/studio
```

`configs/studio/cell.json` 是交互式工作台的默认演示工位：车门竖直夹持在落地检具夹具上，AUBO i10 位于夹具前侧，Tracker 三脚架位于机械臂侧前方；`configs/cell.json` 保持为离线规划/黄金用例的参考配置。

---

## 7. 命令行参数

| 参数 | 说明 |
|---|---|
| `--fidelity low\|mid\|high` | 保真度档位 |
| `--backend cpu\|cuda` | 计算后端 |
| `--sensor area_structured_light\|multi_line_structured_light` | 传感器模型 |
| `--target-coverage 0.95` | 目标覆盖率 |
| `--target-spec PATH` | 检测目标 JSON（可混用多目标） |
| `--set ROOT.path=value` | 点路径覆盖，`ROOT` 取 `cell\|robot\|sensors\|fidelity` |
| `--policy rule\|rl` | 内核规划策略 |
| `--time-law off\|trapezoidal\|scurve` | 轨迹时间律 |
| `--part PATH` | 工件网格（STL / OBJ / PLY / STEP / IGES）；与 `--studio` 同用时按工作台摆放进入规划 |
| `--studio` / `--urdf PATH` | 打开工作台 / 载入机械臂模型 |
| `--views ...` | 启动时打开的预览窗口 |
| `--visualize` / `--headless` / `--screenshot PATH` | 交互窗口 / 不弹窗 / 离屏截图 |
| `--verify-cuda` | 校验 CUDA 后端一致性 |
| `calibrate --samples PATH [--convention ...] [--exclude ...] [--out PATH]` | 手眼标定 |
| `quality --samples PATH [--no-fit] [--out PATH]` | 拟合 dropout 模型并报告有效覆盖率 |
| `schema [--format agent\|openai\|anthropic\|mcp]` | 输出 Agent 工具契约或协议适配形状（不执行工具） |
| `mcp --work-dir DIR` | 启动 MCP stdio 服务端（等价于 `inspect-studio-mcp` / `python -m inspect_studio.mcp_server`） |

**论文配图导出**：`python -m sim.paper_figures --figure all --part <mesh> --out results/figures --theme white --language zh`（类别与参数见 §1.5「论文同款配图与画布外观」）。

**退出码**

| 码 | 含义 | 典型 `code` |
|---|---|---|
| 0 | 成功 | — |
| 2 | 参数 / 配置错误 | `CONFIG_INVALID` |
| 3 | 场景不可行 | `COVERAGE_SHORTFALL` / `COLLISION_DETECTED` / `VISIBILITY_FAIL` / `IK_UNREACHABLE` / `INFEASIBLE` |
| 4 | 后端不匹配（CUDA 构建缺失） | `BACKEND_MISMATCH` |
| 5 | 内部错误 | `INTERNAL` |

---

## 8. 输出目录

所有运行产物落在仓库工作目录的 `results/`（已 gitignore）。

| 路径 | 说明 |
|---|---|
| `results/plans/plan_<digest16>/` | 每次规划完成后的自动导出（`plan_bundle.json`、`trajectory.json`、`coverage.json`、`summary.md`）；可用 `INSPECT_STUDIO_EXPORT_DIR` 覆盖根目录 |
| `results/figures/<时间戳>-<类别>/` | Ribbon「配图」页导出的论文式配图 PNG（`scene` / `feature` / `compare` / `observability` / `schematic` / `all`）
| `results/studio/` | 启动脚本（`--out results/studio`）的当前运行产物 |
| `results/verification/<主题>/` | 各轮验证 / 测试产物与脚本 |
| `results/archive/legacy/` | 历史截图、日志与扫描候选目录 |
| `results/scripts/` | 历史一次性排查脚本 |

目录约定见 `results/README.md`；内核构建脚本的临时文件放在仓库内 `build/tmp/`。

---

## 9. 配置

| 文件 | 内容 |
|---|---|
| `configs/robot.json` | 6 轴 DH / URDF 引用、关节限位、法兰→传感器变换、外部轴、碰撞段 |
| `configs/sensors.json` | 两套结构光的 FOV / 景深 / 工作距离 / 精度 / 入射角 / 条纹与相位参数 |
| `configs/cell.json` | 球笼标志点排布与 N_min、双目 Tracker 内外参、场景与采样密度、seed |
| `configs/fidelity.json` | 三档噪声、遮挡、光学退化、标定误差开关与强度、N_min |
| `configs/score.json` | 位姿得分权重与等级分界、碰撞最小距离、匹配比、覆盖目标、连贯性阈值 |
| `configs/scanners/` | 扫描仪预设 |

**占位约定**：未知数值用 `null`，未知枚举用 `"TODO_CONFIRM"`，可插拔列表默认 `[]`，可加 `_notes`。实机迁移前必须用标定结果回填，未回填字段会列入报告 `config.unresolved_fields`，不做静默兜底。字段含义见 `docs/design/02-接口契约与配置规范.md`。

---

## 10. 工作台快捷键

| 按键 | 功能 |
|---|---|
| `F1` | 帮助窗口 |
| `F2` | 打开 / 关闭 Console 运行日志 |
| `F5` | 重新规划并应用 |
| `F6` | 打开「取图」工作台 |
| `F7` | 导入工件（也可拖拽 STL / OBJ / PLY / STEP / IGES 文件） |
| `F8` | 复位视角（3D 区域双击等效） |
| `F9` | 播放 / 暂停回放 |
| `F10` | 展开 / 收起诊断面板 |
| `Ctrl+O` | 导入工件 |
| `W` | Gizmo 显示时切换世界 / 局部坐标系 |

`--visualize` 的 Open3D 窗口：`1`–`8` 切图层、`0` 全显 / 全隐、`←`/`→` 切站点、`Space` 回放、`F1`–`F3` 切档位、`R` 复位、`H` 帮助。

---

## 11. 环境变量

| 变量 | 用途 |
|---|---|
| `INSPECT_STUDIO_Q` | 启动关节角，如 `20,-30,25,10,-20,15`（度） |
| `INSPECT_STUDIO_TAB` | 启动后激活的页签 |
| `INSPECT_STUDIO_DEMO=1` | 启动即演示运动 |
| `INSPECT_STUDIO_CONSOLE=1` | 启动即打开 Console |
| `INSPECT_STUDIO_CAPTURE=1` | 启动即执行一次取图（便于无头验收） |
| `INSPECT_STUDIO_LOG_FILE` | 日志落盘路径（运行中每 0.5 s 覆写） |
| `INSPECT_STUDIO_SNAPSHOT` / `_DELAY` | 无头导出画布快照与延迟秒数 |
| `INSPECT_STUDIO_SCORE_JSON` / `INSPECT_STUDIO_SCORE_OPEN` | 无头导出位姿得分报告 / 启动即展开明细 |
| `INSPECT_STUDIO_SCENE_DEBUG=1` | 打印每个场景对象的世界包围盒 |
| `INSPECT_STUDIO_FONT_SIZE` | 界面字号 |
| `INSPECT_STUDIO_PYTHON` | 启动脚本使用的解释器 |
| `INSPECT_STUDIO_RENDER_BACKEND` | `default` 恢复 Open3D 默认（Vulkan）后端 |
| `INSPECT_STUDIO_EXPORT_DIR` | 规划导出根目录 |
| `TORCH_CUDA_ARCH_LIST` | 3DGS JIT 编译架构（默认按本机 GPU 自动设置） |

---

## 12. 测试与验证边界

```bash
python -m pytest tests -q          # 全量回归
python scripts/run_tests.py        # 带环境准备的回归入口
```

- Windows CPU 是 required 质量门；`.github/workflows/quality.yml` 覆盖干净安装、扩展构建、`pip check`、pytest、CLI smoke、确定性产物与许可证证据检查。
- 未证明的限制：完整 swept CCD、完整 CUDA 业务 parity、真实硬件 / 标定可信度；CUDA 与 3DGS GPU 后端为可选路径，无 GPU 时自动回退。
- 设计与需求基线见 `docs/design/`、`docs/requirements/`，测试方法见 `docs/测试方法与自动化自检.md`。

---

## 13. 许可证

第三方组件与合规义务记录于 `docs/许可证审查记录.md`。

- **Open CASCADE Technology（OCCT）**：经 `cadquery-ocp-novtk` 绑定提供 STEP / IGES 支持；OCCT 为 LGPL-2.1 + OCCT exception，绑定代码 Apache-2.0，动态加载、未修改源码。合规义务与源码获取方式见许可证审查记录。
- **Qt for Python / PySide6-Essentials 6.12.1 + shiboken6（LGPL-3.0）**：承载 pyqtribbon Ribbon 窗口壳，动态链接、未修改源码、独立 pip 包可替换；pyqtribbon 0.7.8（MIT）、qtpy 2.4.3（MIT）为绿灯依赖。合规义务见许可证审查记录；未安装 Qt 组件（启动前自动检测）或设置 `INSPECT_STUDIO_CLASSIC_UI=1` 时自动回退到可见的纯 DearPyGui 窗口。
- **绿灯组件**：Eigen 3.4.0（MPL-2.0，构建时定义 `EIGEN_MPL2_ONLY`）、nlohmann/json 3.11.3（MIT）、Open3D 0.20.0（MIT）、pybind11（BSD-3）、urdf_parser_py（BSD-3）、PyYAML（MIT）、lxml（BSD-3）、DearPyGui 2.3.1（MIT）、Pillow 11.3.0（MIT）、**SciPy 1.18.1（BSD-3-Clause）**。
- **InfoField3D 算法来源**：`sim/infofield3d.py` 适配自 Huan Lyu & Yawei Luo, *InfoField3D: Differentiable Information Field for Embodied Task-Oriented View Planning*（arXiv:2611.29230，<https://github.com/lhfbest/InfoField3D>），上游 MIT 许可全文见 `third_party/InfoField3D-LICENSE.txt`，文件头保留版权/出处/本地修改说明；未复制上游示例资产、VLM/ONNX 模型与 OpenGL 查看器。`sim/infofield_planner.py` / `infofield_view.py` / `studio_infofield_mixin.py` 为本项目适配与可视化实现。详见 `docs/许可证审查记录.md` §十二。
- **可选组件**：PyTorch（BSD-3）、gsplat（Apache-2.0），仅在启用 3DGS GPU 后端时安装。
- **自有资产**：`cpp/src/GeometryPrimitives.cpp` 中的四个几何谓词复用自本单位内部仓库，已授权以 Apache-2.0 复用，不属于第三方组件（见 `docs/内部资产复用授权记录.md`）。
- **明确未引入**：hpp-fcl、python-fcl、FCL、OMPL、Boost.Geometry、CGAL。
