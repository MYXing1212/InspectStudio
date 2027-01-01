# 第二轮 20 次正式迭代（R22–R41）达标复核与结论（切口 B + 切口 C / OLT 发表质量）

> 本文件是第二轮 20 次正式迭代的最终中文复核报告。所有结论均基于真实运行落盘的 `data/rounds_v2/round_22.json` … `round_41.json`、`data/frozen_params_v2.json`（`param_sha256 = 90e96b8303bb94a940e49e3448b6348995820484cc38be74c870638a2291f7b3`）与 `data/round2_stats.json`，**无任何 HOLDOUT 调参或挑种子行为**。第一轮 20 轮（R00–R21）稿件与文档已归档在 `round1_archive/`。

---

## 一、两个核心问题的直接回答

### 问题 1：是否达到了切口 B（连续信息场 × 机械臂运动可行性联合优化）+ 切口 C（结构光主动测量闭环与独立计量基准评估）的目标？

**结论：在方法闭环、物理-运动学耦合机制与独立计量验证协议层面，已达到切口 B+C 的既定研究目标；但“冻结后在留出主基准上覆盖全面优于最强满预算基线”这一更强实证预期未达成（覆盖落后满预算 Yang 打分，仅对原生早停 Yang 与传统 NBV 有差异，且相对 NBV 的覆盖优势不显著）。**

具体拆解：
- **切口 B 达成部分（方法机制真实实现并验证）**：
  - 精确切平面矩形视场（半角 19.13° × 10.97°，全角 38.26° × 21.94°）取代内切圆近似，场基向量 `flange_basis_field` 与相机旋转 `R_cam(q)` 随光学滚转共转，滚转搜索 `optimize_roll` 在流形上开启；
  - 多站位 `multi_shell` 候选池（380/440/500 mm）+ URDF 运动学 IK、关节限位、奇异值裕度、工件/台面净空、非相邻连杆胶囊自碰与 11 点插值段安全门；
  - D-最优视向 log-det 多样性 `w_div`、流形信任域内环梯度精化；
  - 跨臂迁移实验（R38，i10/i7/i5 不调参）证明方法在短臂 i7 上对全部受测基线取得留出覆盖领先（stress 0.3805 vs 次优 Yang 满预算 0.3643），且三臂上行程普遍只有满预算 Yang 的一半左右。
- **切口 C 达成部分（主动闭环与独立计量基准完整落地）**：
  - 32 网格 Bernoulli 反照率后验 `coverage_state="posterior"` + `measured_once` 残差状态驱动暗斑回访，已接入高斯点密度先验并区别于名义模型信念；
  - 独立留出参考探针（8000 面积加权探针 + 25% 法向离散特征掩码）与规划信念隔离；报告天花板归一化覆盖、共同掩码 RMSE（≥20 共同探针）与 GUM 逆方差融合标准不确定度 `u_c`；
  - R41 跨进程复算验证 `q_dmax = 0.0 rad`、指标最大差 `0.0`（逐位确定）。
- **未达成的实证预期（必须如实写进论文与结论）**：
  1. 严格留出主基准 R37（6 个从未调参的工件 × 3 光度区间 × 5 种子）上，MIF-ARM stress 有效覆盖 **0.3640** 低于满预算 `yang_obs_fill` 的 **0.3961**（差值 −0.03213，零件簇 95% CI [−0.05729, −0.00456] 不跨 0）；相对 `nbv`（0.3490）高 +0.01494 但 **95% CI 跨 0、6 工件 Wilcoxon p=1.0，不显著**，且行程比 NBV 长（9.93 vs 7.65 rad）。
  2. 消融 R39 在留出集上仅 **2/11** 模块的零件簇 bootstrap 95% CI 严格小于 0（高斯置信先验与测量调制信息场，后者 CI 上限贴边 −0.0001 且零件 Wilcoxon p=0.2188 不显著），关闭滚转优化反而微升 +0.0063（不显著）。
  3. 全部证据来自高保真结构光仿真（含暗斑反照率、散斑、丢弃与偏差模型），尚无真实结构光相机/机械臂实物验证。

### 问题 2：是否达到了目标期刊（*Optics & Laser Technology*, OLT）论文发表的质量要求？

**结论：**
- **实验与统计方法学规范度、可复现性与稿件完整度：已达到高水平投稿/审稿标准**（DEV/HOLDOUT 严格隔离、SHA-256 参数与 8 文件代码哈希冻结、Yang 早停与满预算双口径拆分、9 基线统一安全门、种子级 Wilcoxon+Holm 与零件 Wilcoxon 双检验、零件簇 bootstrap CI、共同掩码 RMSE、消融/跨臂/预算/敏感性/冷计时/确定性审计齐全，双端 Word/LaTeX/SI 稿件、21 张补充表与 9 张图版面零溢出、LaTeX 100% 纯 ASCII、全量 pytest 2801 passed / 3 skipped）。
- **支撑 OLT 直接录用（或免大修的稳健发表）的实证强度与外部效度：尚未稳达。** 主要原因有三：
  1. **核心性能叙事不再是“全面最优”**：最强对标基线从“Yang 原生早停”切换到“Yang 打分满预算填充”后，主覆盖指标在留出集上输给该满预算基线 3.2 个百分点（CI 不跨 0）。论文现在的真实卖点是**“显著降低关节行程（较满预算 Yang 缩短约 40%）+ 更短的单进程冷规划时间（13.8 s vs 29.2 s）+ 可解释的暗斑后验机制与跨臂短臂适应性”**，而不是“最高覆盖”。这是站得住的 Pareto 权衡故事，但需要审稿人认可“覆盖略降换大幅省行程与规划时间”对工业在线检测的价值，且摘要/结论不能暗示覆盖第一。
  2. **纯仿真外部效度风险高**：OLT 是应用光学与激光工程期刊，结构光三维测量类论文审稿人普遍期待真实相机/投影条纹实验。本轮我们核查 Elsevier 官方 Aims & Scope 还发现：**Optics and Lasers in Engineering (OLE) 明确写明 `Experimental validation of the attained results is expected` 并排除 `Purely theoretical and numerical studies`**，因此已把 OLE 从纯仿真备选刊撤下；同理 OLT 纯仿真稿也存在被要求补实验直接拒稿的风险。
  3. **留出消融证据偏弱**：多数模块单独移除在留出集上统计不显著，说明 v2 性能提升更多是多个几何/候选池/物理一致性因素耦合的结果，而非每个独立模块在 6 个留出工件上都带来显著增益；正文已诚实陈述，但审稿人可能追问模块必要性。

---

## 二、第一轮六大硬伤逐条整改对照（与正文 Section 1.3 完全一致）

| # | 第一轮自审硬伤 | 第二轮整改措施与代码实现 | 实证核验结果 |
|---|---|---|---|
| 1 | 圆内切 FOV（10.97°）与世界固定上向量，浪费约 2/3 矩形视场，忽略相机光学滚转 | `fov_profile="rect"` 切平面矩形门控（式 7–8），`flange_basis_field` 相机系基向量 + `R_cam(q)` 随动 + `optimize_roll` 滚转偏移搜索（`sim/meas_infofield.py`、`sim/mif_arm_planner.py`） | 梯度高精度有限差分误差 < 1e-5（正文 2.2 节单测）；R22 从 0.5167 提升到 0.5817 DEV 覆盖；但留出单模块消融 `circle_fov` Δ=−0.0153（CI 跨 0） |
| 2 | 单一 490 mm 法向球壳、固定滚转候选池，视角狭窄 | `multi_shell` 多站位池（380/440/500 mm，`pool_max_size=220`），`pool_mode` 区分旧 `normal_shell` | R37 候选全部通过统一运动学/碰撞门控；消融 `legacy normal-shell pool` stress Δ=−0.0053（CI 跨 0，效应弱于 DEV） |
| 3 | 贪心覆盖缺乏显式几何多样性目标，视角聚簇 | 视向二阶矩矩阵 `M_dir` 的 D-最优边际 log-det 增益 `_div_logdet_gain`（`div_mode="viewing_dir"`，单位 nats） | 留出消融 `w/o D-optimal diversity` Δ=−0.0150（CI [−0.0367, +0.0067] 跨 0），方向符合设计但 6 工件样本下不显著 |
| 4 | 覆盖信念按名义模型存活率更新，暗斑漏检被误判为已覆盖 | 32 网格截断高斯先验 Bernoulli 后验 `p(ρ\|y)` + 后验预测存活 `p^post` + `measured_once` 经验掩码（式 14–16） | R26/R34 DEV 上后验与残差闭环改善可见（图 6a）；留出消融 `w/o Bayesian belief` Δ=−0.0118、`observed instead of posterior` Δ=−0.0082（CI 均跨 0），机制合理但留出效应量中等 |
| 5 | 碰撞检查忽略非相邻连杆自碰与插值路径段，基线未共享同一安全门 | `sim/arm_feasible.py` 非相邻连杆胶囊自碰 + 工件/台面净空 + 每段 11 内部点检查，写入 `sim/fair_baselines.py` 供全部 10 方法共享 | R37 全 900 轨迹**站位碰撞/自碰/台面违规合计 0**；11 点后验密检共 **76,560 次检查、30 次失败**（3 区间各 10 次，全部来自基线 `gain_frontier`；**MIF-ARM 为 0**），正文已如实报告未夸大“全部方法零违规” |
| 6 | 开发与测试证据混用、幸存者偏差 RMSE、无工件级聚类与不确定度 | 6 DEV（`flange, bracket, plate, demo_part, link_1, link_3`）与 6 HOLDOUT（`fanuc_base, turntable_220, linear_rail, battery_tray, shock_tower, car_door`）硬隔离；R36 冻结哈希后才运行 R37–R41；独立参考探针 GUM `u_c`、≥20 点共同掩码 RMSE、种子 Wilcoxon+9 基线 Holm、6 工件 Wilcoxon 与零件簇 bootstrap（B=2000） | 冻结哈希与代码哈希终检 100% 一致；留出配对同时给出 CI、两种 p 值与 W/L，明确写出零件 Wilcoxon（n=6）最小双侧 p=0.03125 的分辨率局限 |

---

## 三、核心定量证据汇总（全部来自真实 JSON）

### 3.1 冻结前 DEV 确认与冻结参数

- 冻结前 `confirm_freeze_candidate_v2.py` 在 **6 个 DEV 件**上跑 5 候选 + `yang_obs_fill` × 3 区间 × 5 种子 = **540 行**（328.9 s，`dev_freeze_confirmation.json`）。
- 冻结选择 `cand_wcov4`：`w_cov=4.0`、`lambda_move=0.02`（其余同 `V2_REF`，共 32 个 `PlanParams` 字段，不含 `max_views`）。
- 三区间（nominal / spatial / stress）有效覆盖：**0.6034 / 0.5999 / 0.6068**（均值 **0.60337**，5 候选最高；`yang_obs_fill` 均值 **0.59866**），三区间 eff 差值 **+0.00283 / +0.00335 / +0.00793**（W/L 18/12、19/10、16/14），GUM `u_c` **0.0288 / 0.0335 / 0.0500 mm**（均低于 `yang_obs_fill` 的 0.0308 / 0.0361 / 0.0552），平均关节行程 **13.23 vs 19.76 rad**，平均冷规划 **28.2 vs 54.3 s**。
- R36 DEV 复核 900 行 0 错误，`mif_arm_frozen` 三区间均排名第一。`param_sha256` 一经写入，后续 **R37–R41 从未回调任何参数**。

### 3.2 R37 严格留出主基准（900 行，0 错误，AUBO i10，K=10，5 种子）

| 方法 | eff (nominal) | eff (spatial) | eff (stress) | GUM `u_c` (stress, mm) | 行程 spatial / stress (rad) | 平均执行站数 (stress) |
|---|---:|---:|---:|---:|---:|---:|
| **MIF-ARM (frozen)** | **0.3631** | **0.3604** | **0.3640** | **0.0499** | 11.85 / **9.93** | 10.00 |
| Yang score (full budget, `yang_obs_fill`) | 0.3947 | 0.3902 | 0.3961 | 0.0569 | 17.30 / 16.55 | 10.00 |
| Greedy NBV (`nbv`) | 0.3470 | 0.3435 | 0.3490 | 0.0525 | 7.63 / 7.65 | 10.00 |
| Visibility-cone (`visibility_cone`) | — | — | 0.3224 | — | — | 10.00 |
| Normal raster (`normal_raster`) | — | — | 0.3252 | — | — | 10.00 |
| Degeneracy NBV (`degeneracy_nbv`) | — | — | 0.2886 | — | — | 10.00 |
| Gain frontier (`gain_frontier`) | — | — | 0.2843 | — | — | ~9.35 |
| Feature FMQ (`feature_fmq`) | — | — | 0.2691 | — | — | 6.33 |
| **Yang orig. early-stop (`yang_degeneracy_nbv`)** | 0.2897 | 0.2848 | **0.2614** | — | — / 7.96 | **6.17** |
| 3DGS-splat NBV (`gs_nbv`) | — | — | 0.1779 | 0.0453（最低，仅测存活点子集） | — / 1.58 | 6.00 |

**关键配对结论（`mif_arm_frozen` vs 基线，stress 区间）**：
- **vs `yang_obs_fill` 覆盖**：diff **−0.03213**，零件簇 95% CI **[−0.05729, −0.00456]**，种子级 Holm p **= 1.118×10⁻⁴**，保守 6 零件 Wilcoxon **p=0.09375**，W/L=**5/25**。结论：**覆盖显著低于满预算 Yang 打分**（零件簇区间与种子检验支持，6 工件 Wilcoxon 未达 0.05）。
- **vs `yang_obs_fill` 行程**：MIF 比对方**短 6.62 rad（缩短 40.0%）**，95% CI **[−9.42, −3.91]**，零件 Wilcoxon **p=0.03125**，W/L=**30/0**（所有配对种子/工件组合全胜）——这是 MIF 最硬、最一致的留出优势。
- **vs `yang_obs_fill` GUM**：差 −0.00697 mm（MIF 更低），但 95% CI [−0.01646, +0.00091] 跨 0（不显著）。相比 Yang 原生早停，MIF GUM 0.0499 mm 显著优于其 0.0569 mm（正文给出配对区间）。
- **vs `nbv` 覆盖**：diff **+0.01494**，CI **[−0.01982, +0.05818]** 跨 0，零件 Wilcoxon p=1.0，W/L=10/20；同时行程比 NBV **多 +2.28 rad**（part p=0.2188）。**论文不能宣称 MIF 覆盖优于 Greedy NBV，只能宣称二者覆盖在统计上相当、MIF 行程更长但比满预算 Yang 省行程。**
- **Yang 早停与配准错配**：Yang 原生早停在 stress 上平均只执行 **6.17 站**，有效覆盖仅 **0.2614**，验证了“配准局部不退化 ≠ 计量全表面覆盖充分”的研究动机（图 1a）。

### 3.3 跨臂迁移（R38，1800 行、0 错误，每臂全部 12 件、5 种子、零调参）

| 机械臂 | 区间 | MIF-ARM | Yang fill | Greedy NBV | 结论与行程 |
|---|---|---:|---:|---:|---|
| AUBO i10 | spatial / stress | 0.4802 / 0.4854 | 0.4934 / 0.4975 | 0.4367 / 0.4426 | 略低于 Yang fill、明显领先 NBV；行程 11.6–12.5 vs Yang 18.2–18.4 rad |
| **AUBO i7（短臂）** | spatial / stress | **0.3855 / 0.3805** | 0.3711 / 0.3643 | 0.2998 / 0.2978 | **双双领先全部受测基线**；行程约 10.8 vs Yang 21.1 rad（缩短约一半） |
| AUBO i5 | spatial / stress | 0.4265 / **0.4334** | 0.4356 / 0.4316 | 0.3650 / — | spatial 略低、stress 反超 Yang fill，大幅领先 NBV；行程 11.9 vs Yang 23.4 rad |

> 跨臂结果表明：在 i10（R36 默认开发/规划对应臂型）之外，冻结参数在**运动学约束更紧的短臂 i7/i5 上反而更有相对竞争力**——候选池与多站位可执行门控的价值在受限工作空间更突出。这已在正文 `_crossarm_narrative` 按真实数据动态撰写。

### 3.4 留出消融（R39，720 行、0 错误，`Δ = ablation − full` stress 有效覆盖）

- 负 Δ 表示移除模块损害覆盖。**零件簇 95% CI 严格小于 0 的仅 2 项**：
  - `w/o Gaussian prior`（高斯置信先验）：**−0.0227**，CI **[−0.0379, −0.0075]**，零件 Wilcoxon p=**0.03125**；
  - `task-only field`（去掉测量质量调制）：**−0.0106**，CI **[−0.0222, −0.0001]**（上限几乎贴 0），但零件 Wilcoxon **p=0.2188** 不显著，正文按“区间证据贴边、秩检验不支持强结论”处理。
- 其余模块（`no_manifold_inner` −0.0220、`circle_fov` −0.0153、`no_div_diversity` −0.0150、`no_belief_nominal` −0.0118、`no_closed_loop` −0.0092 等）**CI 全部跨 0**。
- `w/o roll optimisation`（移除滚转搜索）反而 **+0.0063**（CI [−0.0025, +0.0142]，p=0.2188 不显著）。**这意味着在留出 6 件上，滚转搜索带来的计算开销未换来净覆盖增益**，正文与结论已如实写明模块贡献是几何/区间依赖的。

### 3.5 预算扩展（R40，1890 行、0 错误，K=4/6/8/10/12，stress eff）

| 方法 | K=4 | K=6 | K=8 | K=10 | K=12 |
|---|---:|---:|---:|---:|---:|
| MIF-ARM (frozen) | 0.2483 | 0.2967 | 0.3491 | 0.3640 | 0.3744 |
| Yang score (full budget) | 0.2486 | 0.3226 | 0.3654 | 0.3963 | 0.4165 |
| Greedy NBV | 0.2416 | 0.3008 | 0.3312 | 0.3488 | 0.3609 |
| Yang native early-stop | 0.2074 | 0.2383 | 0.2491 | 0.2615 | 0.2712 |

MIF-ARM 曲线单调上升但 **K≥8 边际收益递减**，K=6 起持续低于 `yang_obs_fill`。小预算 K=4 时 MIF 与 Yang fill 基本持平（0.2483 vs 0.2486）。

### 3.6 确定性与计算代价（R41，wall=1215.75 s）

- 6 个审计工件在全新单进程子进程中各做 2 次全新上下文 MIF 复算：**最大关节差 `0.0` rad、指标最大差 `0.0`**（跨进程逐位确定）。
- 无并行争抢的单进程冷规划平均时间（与 R37 多进程争抢冷时间分开报告，见主稿 Table 16）：
  - MIF-ARM **13.84 s**（R37 并行墙钟均值 27.17±0.94 s，说明并行冷时间含明显 CPU 争抢膨胀）；
  - `yang_obs_fill` **29.17 s**（并行 65.71±5.23 s）、原生早停 `yang_degeneracy_nbv` **25.03 s**；
  - `nbv` **19.15 s**、`normal_raster` 15.13 s、`visibility_cone` 19.12 s、`feature_fmq` 4.95 s、`degeneracy_nbv` 2.91 s、`gs_nbv` 24.66 s、`gain_frontier` 19.13 s。
  - 即 **MIF 冷规划比满预算 Yang 快约 53%（13.8 s vs 29.2 s）**，且快于 NBV（19.2 s）；但仍慢于轻量退化/FMQ 类方法，定位是离线检测前轨迹生成而非毫秒级在线重规划。

---

## 四、真实执行审计轨迹与完整性核验（诚实留痕）

1. **R22–R35 正式 DEV 迭代**：
   - R22–R29、R31–R35 一次通过且 `errors=0`（R35 918 行、wall=749.97 s；R31 702 行、R32 684 行、R33 324 行、R34 162 行）。
   - **R30 首次运行出现 36 个错误**：自定义消融标签 `base_nbv_seg_off` / `base_visc_seg_off` 未映射到底层基线方法名。修复 `scripts/infofield_v2_harness.py`（支持 `payload["_base_method"]`）及驱动 payload，并加测试守护后，执行 `--rounds 30 --workers 12 --force` 干净重跑：**108 行、`errors=0`、wall=85.1 s**。
   - 代码哈希影响：R22–R29 的 JSON 记录旧版驱动/harness 哈希，重跑后的 R30 与 R31–R41 记录修复后哈希；非 R30 自定义标签路径行为逐位一致。该差异已在表 S2/S20 与原始 JSON 中如实保留，**未篡改历史 JSON 中的哈希字段**。
   - 注：R35 等部分后台任务在 Python 打印完成后被沙箱外壳在清理阶段拦截 `reg.exe` 而标记外壳 failed；我们均以日志末尾 `All requested Round-2 iterations finished.` 与落盘 JSON 完整性核验为准，并验证全部 20 轮 `errors=0`。
2. **冻结落盘（R36）**：`frozen_params_v2.json` 记录 `param_sha256` 与 8 个锁定代码文件 SHA-256。终检确认：
   - 磁盘 `frozen_params_v2.json`、R36 JSON、`round_37.json` `meta.frozen_param_sha256` 三者参数哈希**完全一致**（`90e96b83…`）；
   - 8 个锁定代码文件当前磁盘字节 SHA-256 与 `frozen_params_v2.json` 中 `code_sha256` **8/8 全部一致**；
   - 本轮收尾只改动了不在 8 文件锁定清单内的非仿真文件：`sim/feature_viewpoint.py`（SVD 回退，R37 干净重跑前完成）、稿件/图件/LaTeX 转义脚本与 PDF 导出脚本，**不影响冻结参数与锁定仿真代码哈希**。
3. **首次 R37 的 30 个 `feature_fmq` 错误与干净重跑**：
   - 首次 R37 在 `battery_tray` 与 `car_door` 上仅基线 `feature_fmq` 报 `ValueError: zero or non-finite vector has no direction`（3 区间 × 2 件 × 5 种子 = 30 个错误，870 行成功）。根因是 `sim/feature_viewpoint.py` 的 `_order_cluster_points` 对对称簇法向取均值后近零向量归一化。
   - 修复：保持 `_unit` 抛错契约不变，仅在该退化分支加入确定性 SVD 最佳拟合平面法向回退（参考法向定向）。`feature_viewpoint.py` **不在** 8 个 `code_sha256` 锁定文件内。
   - 停止当时刚跑 R38 约 4 分钟的旧流水线，把首次失败 R37 文件备份到仓库外 `E:/tmp/round_37_first_attempt_errors30.*`，重启流水线干净重跑 R37–R41，最终 R37 **900 行、`errors=0`**。该事件完整记录在 `iterations_log_v2.md` 与 §3.4 节。

### 终检质量门禁汇总

| 门禁项 | 实测结果 |
|---|---|
| R22–R41 全部 20 轮完成度 | 全部 JSON 存在；R22–R40 顶层 `errors` 列表长度全为 **0**；R41 为特判复算/计时 schema 且正常完成 |
| 全仓库 pytest 全量回归 | **2801 passed, 3 skipped, 0 failed**（180.12 s；`E:/tmp/pytest_full_round2.log`） |
| 核心研究 6 测试文件 | **74 passed**；`feature_viewpoint` / `feature_fmq` 定向 29 passed |
| `paper.tex` / `SI.tex` 非 ASCII | **均为 `[]`**（100% 纯 ASCII） |
| 稿件规模 | 正文约 13,606 词（Markdown 近似统计）、16 表、9 图、18 编号公式、20 条被引文献；SI 21 表（S1–S21） |
| PDF 导出与版面 | 主稿 **30 页**、SI **13 页**；公式占位页 0、超边距块 0、无空白孤儿页；无残留 Word 进程 |
| 图件 | 9 张正式图 + `graphical_abstract_v2` 已按 `academic-plotting` / `scientific-visualization` 规范逐张审稿级评审并全部重绘（600 dpi PNG + 600 dpi 位图 PDF），详见 `PAGE_CHECK_REPORT.md` §5 |
| 正文数据一致性（2027-01-01 修复） | 预算 AUC 0.0000 误值→实测 0.3303/0.3205/0.3542/0.2470；消融叙述去重并按真实 CI 分层；Fig. 7 CI seed 与 Table 14 统一为 202701；消除 `Yang score (full budget)` 嵌套括号 |
| Git 分支与推送纪律 | 分支 `research/infofield3d-measurement-nbv`；**经用户许可仅推送该远端分支，绝不推 `main`/`master`**；Yang 作者仓库零克隆/零下载/零代码复制 |

---

## 五、选刊与后续路线建议（详见 `JOURNAL_SELECTION.md` 与 `DECISIONS_FOR_USER.md`）

1. **主投仍建议 OLT（订阅制 0 APC）**，但应把叙事定位为**“面向计量目标（而非配准目标）的流形信息场规划 + 在满预算强基线下以约 60% 的关节行程代价换取可接受覆盖与更低规划/不确定度开销”**，而非覆盖冠军。同时做好审稿人要求补实物实验或补更强覆盖权衡点（例如把覆盖权重往 `w_cov` 更高的方向重训一次新预算——但那属于第三轮新研究，不能在已冻结 HOLDOUT 上回调）的心理准备。
2. **备选刊顺位已调整**：
   - 第 1 备选：**Measurement**（Elsevier，测量领域契合度高，但对纯仿真也偏严格，最好附实物或半实物验证）；
   - 第 2 备选：**Robotics and Computer-Integrated Manufacturing (RCM)**（适合突出机械臂运动学可执行性、跨臂迁移与行程效率，补实物后竞争力更强）。
   - **撤下 OLE 作为纯仿真备选**：Elsevier 官方 Aims & Scope 最新文本明示期望实验验证并排除纯理论/纯数值研究，纯仿真投 OLE 有范围性初审拒稿风险。
3. **性价比最高的一步**：补 **3 个代表性工件**（建议 1 个高反光/暗斑、1 个薄壁大曲面、1 个腔体复杂件）的真实结构光扫描对比实验（MIF-ARM vs Greedy NBV vs Yang 满预算打分），验证“行程缩短 ~40% 下实测覆盖/GUM 不劣化”这一卖点。若决定补实物，当前英文包中的纯仿真限定句与局限段可直接保留，只需新增实验小节与对应数据。
4. **需要您拍板的 6 项决策**（完整说明与推荐选项见 `DECISIONS_FOR_USER.md`）：
   - D1：是否同意继续以 OLT（订阅制 0 APC）为主投；
   - D2：先纯仿真投稿（选项 A）还是先补 3 件实物验证再投（选项 B，我们推荐 B 以显著降低拒稿风险）；
   - D3：确认保持当前冻结参数与哈希不做任何回调；
   - D4：确认保留留出消融“仅部分模块区间显著”与关闭滚转微升等负向/不显著结果（我们已按此撰写）；
   - D5：提供作者姓名、单位、通讯邮箱、ORCID、基金号与 CRediT 分工，并确认代码公开方式（注意公司代码保密合规）及 Elsevier 要求的生成式 AI 使用声明措辞；
   - D6：是否允许后续执行 `git push` 到远程仓库（**已获用户许可**：允许推送 `research/infofield3d-measurement-nbv` 远端分支，严禁推 `main`/`master`）。

---

## 六、2027-01-01 图件审稿级整改与正文修复（用户：主投 OLT、纯仿真、冻结参数不动、审稿视角、只写正文、允许推分支）

### 6.1 逐张图件评审与重绘（`scripts/infofield_v2_figures.py` 重写，`Canvas.legend` 新增 `line_s`）

- **全局**：10 方法统一为色盲可辨固定色盘（teal/blue/orange/purple/sky/gold/grey/green/dark-red/pink），解决 `visibility_cone` 与 `yang_degeneracy_nbv` 橙色冲突及 `feature_fmq`/`nbv` 蓝色近似；图面标题与图注去除 “Cut B/C”“v2”“Rxx” 内部代号（正文保留轮次溯源）。
- **Fig. 1**（`fig_v2_1_motivation`）：(b) y 轴改 0–0.08 整洁刻度；图例移出柱区；去除 “v2”；补 ±1 SD（n=30）脚注。
- **Fig. 2**（`fig_v2_2_framework`）：三列改 “I/II/III”，字号/行距填满卡片。
- **Fig. 3**（`fig_v2_3_fov_physics`）：热图补 `u_y=tan θ_y` 刻度与轴题、统一 `u_x` 刻度；边界/内切圆合并共用图例；(c) 加 ±1 SD 误差棒与脚注。
- **Fig. 4**（`fig_v2_4_main_benchmark`）：放大刻度/轴题，`_axis_for` 保证 y 上限 ≥ mean+SD 不再裁误差棒；脚注补齐均值/误差棒/配色口径。
- **Fig. 5**（`fig_v2_5_qualitative_3d`）：双行图例明确“橙色折线+编号=执行顺序，半透明锥=视锥（配色按顺序循环）”；图注如实写入 car_door 上 Yang 早停未触发导致两列重合、MIF-ARM 在部分件不占优。
- **Fig. 6**（`fig_v2_6_closed_loop_pareto`）：(a) 柱图改均值±SD 点线图（y 0.38–0.78 并披露截断）；(b) 取消 10 项大图例，逐点直接标注（避让偏移）+ 面板内气泡尺寸标尺，两轴截断在 caption 披露。
- **Fig. 7**（`fig_v2_7_ablation`）：CI 改 `paired_stats(..., rng_seed=202701, B=2000)` 与 Table 14 逐位一致；按“CI<0 / CI 含 0 / Δ>0”三色并加图例。
- **Fig. 8**（`fig_v2_8_crossarm_budget`）：(a) 补 `Degeneracy NBV` 至 5 方法×3 臂与 Table 13 对齐，脚注下移不压刻度；(b) MIF 方形 marker 与图例 `line_s` 一致，图例下移不压 x 轴标题。
- **Graphical Abstract**：去 “J” 与长句，底部横幅两行分别给出 stress 覆盖（0.364 vs 0.349 NBV / 0.396 Yang 满预算）与行程（9.9 vs 16.5 rad，缩短 40%）。

### 6.2 审稿视角正文修复（`scripts/paper_manuscript_v2_content.py`）

1. **6.7 节预算 AUC 误值**：原 `rows(40, ..., budget=10)` 默认过滤只取单点致 AUC 全 0.0000；改全预算 + `budget_curve_table` 实测 AUC（0.3303/0.3205/0.3542/0.2470），并删除与实测曲线矛盾的“早停曲线平台化”断言。
2. **6.6 节消融叙述重复**：`abl_no_gs_prior`/`abl_no_roll_opt` 方法名未去重被重复 5/4 次；改集合去重并按真实 CI 分层（`abl_no_gs_prior` 强证据、`abl_task_only_field` 边缘显著、`abl_no_roll_opt` 正向但不显著）。
3. **嵌套括号**：新增 `NICE_SHORT`，修正摘要、6.3 节与结论中 `Yang score (full budget)` 嵌套括号及 `budget-filled Yang: 0.3961).` 残句。
4. **图注同步**：Fig. 1–8 与 GA 图注按新图面与披露要求全部改写。

### 6.3 重建与门禁

- 重建：`infofield_paper_build_manuscript_v2.py --skip-analysis` → DOCX 4,546,702 B + SI 41,343 B；`run_word_pdf_export.py` → 主稿 30 页（2,540,418 B）、SI 13 页（914,295 B）。
- 自动 QA：`paper.tex` / SI `.tex` 非 ASCII = 0；公式占位页 0；overflow 0；最少字符页 985/578。
- 核心研究 6 测试文件：**74 passed**（7.51 s）；全仓库回归 **2801 passed, 3 skipped**（168.94 s，`E:/tmp/pytest_full_20270101.log`）。


---

## 七、2027-01-01 第三方审稿视角 10 轮整改（不改数据与冻结参数）

按 `research-agent-skills` 的审稿/写作/统计一致性/作图规范，对最终投稿包做了 10 轮“审稿发现 → 整改 → 重建验证”，完整台账见 `REVIEW_ITERATIONS_10ROUNDS.md`。要点：

1. **去内部代号与结构修复**：主稿标题、摘要、正文、表格、图注中的 `Rxx`、`HOLDOUT/DEV`、`Cut B/C`、反引号代码键、JSON 文件名全部替换为可读术语；安全审计段落移到 Table 8 之后；6.8 节 30 个插值失败按 R37 JSON 归因为 Gain-frontier 在 battery_tray 的退化排序回退。
2. **方法与记号补齐**：Clarify FOV 角度记号、切线斜率定义域、`C_smooth` 显式定义、trust-region 与人手步骤的矛盾、九条基线可复现描述、Nomenclature 增补；摘要明确“calibrated simulation + simulated AUBO arms + hash-locked”；Data availability 与 GenAI 声明去占位。
3. **统计口径与数据审计**：独立重算 R22–R41 全部关键数值（R37 主基准、R38 跨臂、R39 消融、R40 预算、R29 阈值、R31–R35、R41 时间），发现并修 3 处口径问题：R22 不安全插值点改为 85–155（非 105 单值）、Table 16“Max joint step”明确为各轨迹最大关节步长均值、Table 10/11 补报 `Rank-biserial r` 并与 5.5 节一致（不再承诺未报告的 Cliff's δ）。
4. **图件**：目检 9 张图，重绘 Fig. 7 使 11 个消融标签与 Table 14 一一对应，数值不变。
5. **局限与声明**：6.9 新增“Discrete safety sampling”（11 点离散检查、无 swept CCD、胶囊自碰撞）并保留 n=6 与纯仿真局限；结论“three specific weaknesses”改为与 1.3 节六项一致；cover letter 增加仿真范围声明与覆盖权衡说明。
6. **重建与门禁**：主稿 PDF 32 页、SI 13 页；QA 无非 ASCII/未解析令牌/公式占位/越界；核心 4 测试文件 60 passed；全量回归 **2801 passed, 3 skipped, 0 failed**（175.84 s，`rank_biserial` 键容错修复后重跑）。
