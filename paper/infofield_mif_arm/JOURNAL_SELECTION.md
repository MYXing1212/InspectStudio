# 目标期刊选择与投稿策略（MIF-ARM 第二轮 R22–R41 稿件）

> 论文题目：*Coverage–travel trade-offs of measurement-aware viewpoint planning for robot-mounted structured-light inspection: a controlled simulation study*（第四轮标题；2027-01-01 更新，旧题 *Measurement-aware information fields on the robot kinematic manifold: viewpoint planning for structured-light 3D measurement*）
> 当前投稿包为双端同源版本（LaTeX `elsarticle` + Markdown → Pandoc Word OMML + Word COM PDF）。
> 本轮期刊指标于 2026-12-31 通过 Elsevier Journal Insights 官方页与公开检索复核（正式投稿前建议在 Editorial Manager 投稿系统内再确认一次 APC 与声明模板）。

## 一、主投推荐：**Optics & Laser Technology (OLT)**（Elsevier）

| 项目 | 核实数据（官方 Elsevier Journal Insights `journalinsights.elsevier.com/journals/0030-3992/`） |
|---|---|
| ISSN / eISSN | 0030-3992 / 1879-2545 |
| 出版商 / 主编 | Elsevier Ltd / Prof. M. Schmidt（FAU Erlangen-Nürnberg） |
| Impact Factor / CiteScore | **5.2** / **8.4**（CiteScore 在 Electrical & Electronic Engineering、Atomic/Molecular Physics & Optics 等类目均为 Q1） |
| JCR / 中科院分区 | Optics JCR **Q1**（JCI 排名约 24/129）；2026 年 3 月中科院升级版大类物理与天体物理 **2 区 Top**（小类 OPTICS 2 区、PHYSICS APPLIED 2 区） |
| 版面费（官方口径） | **Subscription 模式：作者出版费 USD 0**；Open Access（混合 OA）APC 为 **USD 3,470（不含税）**（部分机构有 Elsevier 协议可减免，可投稿时先选订阅、录用后或按单位要求再定） |
| 官方审稿周期 | 投稿至首次决定 **10 天**；评审后决定 **48 天**；投稿至录用约 **102 天**；录用至在线 **7 天** |
| 对口范围原文条目 | `techniques of optical metrology, including interferometry and optical fibre sensors`；`LIDAR and other non-contact optical measurement techniques`；`developments in imaging processing and systems` |

**为什么主投 OLT：**
1. **领域高度对口且有直接同题标杆**：参考范文 Zhang et al. *Feature-oriented automatic viewpoint planning for structured-light 3D measurement*（*Opt. Laser Technol.* 203 (2026) 116282）即为 OLT 论文；我们的基线中包含按其特征导向思想实现的 `feature_fmq` 与通用 NBV/可见视锥/退化/密度/前沿/GS 基线，审稿人匹配度高。
2. **切口 B+C 落在“非接触光学测量系统方法”而非纯机器人运动规划**：矩形视场结构光光度存活模型、反照率后验反馈、GUM 逆方差标准不确定度与独立参考探针评估，都服务于光学三维测量精度—完整度—行程权衡。
3. **第二轮实验协议的严谨性显著提升**：12 件工业工件严格 6 DEV / 6 HOLDOUT 划分、参数与代码 SHA-256 冻结、9 个共享同一可执行安全门与预算门控的基线（含按公式自研的 Yang et al. TVCG 2026 退化感知规划器，区分原生早停与满预算打分）、零件簇 bootstrap CI 与零件级 Wilcoxon、11 模块留出消融、跨 3 臂迁移、预算扩展与独立冷缓存确定性复算。这类协议规范度达到甚至超过 OLT 同类纯算法论文的常见水平。

## 二、备选期刊对比（结合最新官方 Aims & Scope 与纯仿真风险重新排序）

| 顺位 | 备选期刊 | 适配度与最新官方范围约束 | 对当前纯仿真稿的风险判断 |
|---|---|---|---|
| 第 1 备选 | **Measurement**（Elsevier，ISSN 0263-2241，JCR Q1 计量旗舰） | 高度重视 GUM 不确定度、计量基准、独立误差评估与测量完整性 | 与我们 `u_c` 融合 + 共同掩码 RMSE + 天花板归一化覆盖的语言高度契合；但审稿人会追问误差模型参数（`σ₀`、`b₀`、logistic 存活权重）是否来自实测标定，且可能要求与真实测量链对比 |
| 第 2 备选（若补实物实验则上调） | **Robotics and Computer-Integrated Manufacturing**（Elsevier，ISSN 0276-5840） | 机械臂 URDF 运动学、跨臂迁移、关节行程/碰撞可行性与制造测量自动化高度对口 | 跨臂 i7/i5 领先与行程减半证据适合机器人集成制造读者；但对实物工作站实验与工业节拍验证同样要求高 |
| **降级（纯仿真不建议直投）** | **Optics and Lasers in Engineering**（Elsevier，ISSN 0143-8166） | **最新 Elsevier 官方 Aims & Scope 明确写明**：`Experimental validation of the attained results is expected in the submissions`，且排除项包含 `Purely theoretical and numerical studies`（纯理论/纯数值研究不合适），要求算法发展与光学建模及实验系统关联（官方范围页检索于 2026-12-31） | **纯仿真直接投 OLE 极易因官方明示的“纯数值研究不合适/缺实验验证”被编辑初筛拒稿（desk reject）**。除非后续补充真实条纹/结构光扫描实验，否则从备选名单中撤下 |

## 三、第二轮真实实验结果带来的投稿风险（必须如实告知）

与第一轮“覆盖提升不显著、主要靠粗糙度下降辩护”不同，第二轮出现了**方向更明确但更有挑战性的结果**（详见 `ROUND2_ASSESSMENT.md` 与正文第 6 节）：

1. **HOLDOUT 覆盖上没有战胜最强满预算基线，但运动代价显著更低**：
   - R37（6 个从未参与调参的留出件，5 种子，K=10，stress 区间）：冻结 MIF-ARM 有效覆盖 **0.3640**，最强满预算基线 `yang_obs_fill` 为 **0.3961**，差值 **−0.0321**（零件簇 bootstrap 95% CI **[−0.0573, −0.0046]** 不含 0，种子级 Wilcoxon–Holm **p = 1.12×10⁻⁴**，但保守 6 零件 Wilcoxon **p = 0.0938**，胜/负 5/25）。spatial 区间同样落后（0.3604 vs 0.3902）。
   - 相对传统贪心 `nbv`（0.3490），MIF 覆盖高 +0.0149 但**统计上不显著**（CI [−0.0198, +0.0582]，part p=1.0），且 MIF 行程（9.93 rad）**高于 NBV（7.65 rad）**。
   - MIF 的真实优势点是：**比满预算 Yang 行程缩短 40.0%**（9.93 vs 16.55 rad，part p=0.03125、30/0 全胜、CI 严格为负），GUM 均值更低（0.0499 vs 0.0569 mm，但 CI 跨 0）。
   - 跨臂 R38（每臂全部 12 件，冻结参数不调参）：MIF 在**短臂 i7 上 spatial 与 stress 双区间领先所有受测基线**（0.3855 / 0.3805，行程约 Yang 一半），在 i5 stress 上略胜 Yang（0.4334 vs 0.4316），在 i10 全件集上略低于 Yang fill。
   - 留出消融 R39：11 项单模块移除中，**只有高斯几何置信先验**（移除掉 0.0227，part p=0.03125）与**测量调制信息场（task-only 对照）**（掉 0.0106，CI 上限 −0.0001 贴边）显示严格为正区间贡献；其余模块贡献不确定，关闭滚转优化甚至微升（不显著）。
2. **对 OLT 审稿的直接影响**：
   - 稿件本身写得**高度诚实透明**（摘要、正文 6.4 节与结论均直接给出 −0.0321 及 CI 与 Holm p，不隐藏落后事实，贡献点明确定位在“视向规划与配准早停目标错配的量化、贝叶斯光度闭环与计量评估协议、运动—覆盖 Pareto 权衡及跨短臂迁移”）。
   - **外部审稿现实风险仍然偏高**：OLT 常见算法论文通常期望“提出的方法在主指标上至少显著优于强基线”。本稿在主基准覆盖上落后于满预算 Yang 分数，且缺实物条纹实验，因此即便协议严谨，**被一审要求补实物实验或被建议大修/拒稿的概率不可低估**。若追求更稳的录用概率，**强烈建议优先考虑先补 2–3 件小型实物验证（见 `DECISIONS_FOR_USER.md` 决策 2 选项 B）再投**。
