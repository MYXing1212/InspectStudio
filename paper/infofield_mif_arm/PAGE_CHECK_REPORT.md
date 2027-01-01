# 第二轮投稿包 PDF 逐页版面与结构检查报告（真实数据版）

> 本文件覆盖第一轮旧 `PAGE_CHECK_REPORT.md`（原版已完整保存于 `round1_archive/PAGE_CHECK_REPORT.md`）。检查对象是由 **R22–R41 真实仿真与 `frozen_params_v2.json`（SHA-256 `90e96b83…`）** 生成的最终双端投稿包。
> **2027-01-01 更新**：按 `research-agent-skills` 的学术作图规范（`academic-plotting` / `scientific-visualization`）对 9 张图逐张审稿级评审并全部重绘，同时修复正文 4 处数据/表述缺陷后重建全部产物。本报告页面数据为本次重建后的实测值。

## 1. 检查对象与导出方式

| 产物 | 路径（相对 `paper/infofield_mif_arm/`） | 页数 | 页面尺寸 | 文件大小 | 导出耗时 |
|---|---|---|---|---|---|
| 主稿 PDF | `manuscript/MIF_ARM_Manuscript.pdf` | **30 页** | A4（595.3 × 841.9 pt） | 2,540,418 B | 5.1 s |
| 补充材料 PDF | `supplementary/Supplementary_Information.pdf` | **13 页** | A4（595.3 × 841.9 pt） | 914,295 B | 4.3 s |
| 主稿 LaTeX / MD / DOCX | `manuscript/paper.tex`、`manuscript.md`、`MIF_ARM_Manuscript.docx` | — | — | 104,794 B（`.tex`）/ 99,247 B（`.md`）/ 4,546,702 B（`.docx`） | Pandoc 0 warning |
| 补充 LaTeX / MD / DOCX | `supplementary/Supplementary_Information.{tex,md,docx}` | — | — | 42,040 B（`.md`）/ 41,343 B（`.docx`） | Pandoc 0 warning |

- **PDF 导出链路**：`scripts/run_word_pdf_export.py`（纯 Python `ctypes` 直接调用 OLE COM `IDispatch`，单共享 Word 实例、`Visible=False`、只读打开、最简 2 参数 `ExportAsFixedFormat(pdf, 17)`、`Close(0)`、`finally` 中 `Quit()`）。
- 导出后进程与锁文件核查：**无残留 `WINWORD.EXE` 进程、无 `~$` 临时锁文件**，DOCX 源文件未被改写。

## 2. 自动化版面与内容门禁结果（PyMuPDF + 正则全量扫描）

| 检查项 | 主稿 `paper.tex` / PDF | 补充材料 `.tex` / PDF |
|---|---|---|
| LaTeX 非 ASCII 字符集合 | **`[]`（100% 纯 ASCII）** | **`[]`（100% 纯 ASCII）** |
| 未解析 `{{...}}` 令牌 | 0 | 0 |
| `nan` / `NaN` 令牌 | 0 | 0 |
| `Table Table` / `Fig. Fig.` / `Figure Fig.` / `Eq. Eq.` 重复前缀 | 全部 0 | 全部 0 |
| PDF 公式转换失败占位页（`Could not convert TeX math` / `unexpected control sequence` / `??`） | **0 页**（OMML 原生公式正常） | **0 页** |
| 超出页面边界的文本块（`overflow`） | **0 个** | **0 个** |
| 单页最少字符数（排除空白/孤儿页） | **985 字符**（p23，整页 3D 定性图页） | **578 字符**（p13，结尾声明页） |
| 跨页表格表头重复 / 行不跨页断 | 已开启并目检确认 | 已开启并目检确认 |

结构性计数（重建后实测）：
- 主稿：9 张图（Figure 1–8 + Graphical Abstract，对应 `fig_v2_*` 与 `graphical_abstract_v2`）、16 张正文表、18 个编号公式（`Eq. (1)`–`Eq. (18)`）、20 条实际被引文献（含 Yang et al., TVCG 2026，`refs.bib` 共 20 条 `\bibliography{refs}` 正常）；Markdown 近似词数 14,003。
- 补充材料：**21 张表（Table S1–S21）**，编号连续、正文引用与表题一致。
- Highlights：5 条，长度 65 / 67 / 68 / 69 / 71 字符（全部 ≤ 85 字符上限）。

## 3. 主稿逐页版面核查（30 页）

以下字符数为文本层长度（不含图内文字），图页/表页均经 `E:/tmp/ms_p*.png` 渲染与抽页目视确认：

| 页码 | 文本字符 | 位图数 | 主要内容与版面结论 |
|---|---:|---:|---|
| p01 | 3432 | 0 | 标题、作者/单位占位、目标期刊 *Optics & Laser Technology*、完整 Abstract、Keywords、Highlights 起始；无溢出 |
| p02 | 1667 | 1 | Highlights 收尾 + Graphical Abstract（`graphical_abstract_v2` 新版双行诚实结论横幅）+ 图注 + Nomenclature 起始 |
| p03 | 4058 | 0 | 1. Introduction 起始与应用动机 |
| p04 | 4276 | 0 | 目标错配、Section 1.2/1.3 贡献列表（含 DoF/计量指标/泄漏防护贡献段） |
| p05 | 2489 | 1 | 第 2 节标题 + **Figure 1**（`fig_v2_2_framework`，已去除 Cut B/C 内部代号并放大字号）+ 2.1 节起始 |
| p06 | 3234 | 0 | 结构光返回模型、生存概率与噪声/偏置模型，公式 (1)–(6) |
| p07 | 2519 | 1 | 精确矩形 FOV 公式 (7)–(8) + **Figure 2**（`fig_v2_3_fov_physics`，含 y 轴刻度/误差棒/边界图例）+ 2.3 节式 (9) |
| p08 | 3675 | 0 | `R_cam(q)` 光学滚转、多站位池、DLS IK 与可行性约束公式 (10) |
| p09 | 3458 | 0 | 视向 D-最优 log-det 多样性与流形内环公式 (11)–(13) |
| p10 | 3226 | 0 | 信任域检查点与闭合回路机制 |
| p11 | 3385 | 0 | 第 4 节主动采集闭环、Bernoulli 反照率后验与 `measured_once` 残差，式 (14)–(16) |
| p12 | 3171 | 0 | 高斯点密度置信先验、速度/加速度轨迹评估与 GUM 逆方差模型 |
| p13 | 3524 | 0 | 数据集与 12 工件许可证归属说明（含 shock tower 3.2× 缩放与 MIT 许可） |
| p14 | 3807 | 0 | 实验协议、Yang 原生早停与满预算 Yang 打分区别、统计方法 |
| p15 | 2376 | 0 | 第 6 节 Results 起始 |
| p16 | 2525 | 1 | **Figure 3**（`fig_v2_1_motivation`，整洁 y 轴刻度与外部图例）+ Table 4（R25 开发集基线全景）+ R30 审计段 |
| p17 | 2944 | 0 | R30 后验审计与安全/插值失败计数解读 |
| p18 | 3319 | 0 | Moment mode 等开发期消融表 |
| p19 | 3700 | 0 | Planner/gate 变体与冻结前确认表、冻结理由与 `param_sha256` |
| p20 | 1542 | 1 | **Figure 4**（`fig_v2_4_main_benchmark` 六联主基准图，新配色/完整误差棒/单位标注）+ Table 9（留出主表） |
| p21 | 3394 | 0 | Table 10/11（spatial 与 stress 配对统计比较） |
| p22 | 2840 | 0 | 留出主结果叙述（已修复嵌套括号与早停对比句；覆盖不及 Yang 满预算、行程 −40.0% 如实呈现） |
| p23 | 985 | 1 | 整页全宽 **Figure 5**（`fig_v2_5_qualitative_3d` 3 行 × 4 列真实轨迹与视锥图，图例双行说明视锥配色与编号顺序） |
| p24 | 2654 | 1 | **Figure 6**（`fig_v2_6_closed_loop_pareto`：点线+SD 误差棒、直接标注 Pareto 气泡与尺寸图例）+ 6.5 节跨臂表 |
| p25 | 2391 | 1 | 6.6 节 **Figure 7**（`fig_v2_7_ablation` 森林图，CI 改用正文 seed 202701 并与 Table 14 逐位一致）+ Table 14 |
| p26 | 2644 | 1 | 消融叙述（已去重并按真实 CI 分别陈述显著/边缘/正向）+ 6.7 节 **Figure 8**（`fig_v2_8_crossarm_budget`，5 方法跨臂 + 预算曲线） |
| p27 | 3494 | 0 | Table 15（预算缩放，AUC 实测 0.3303 等）、预算叙述（已修正“平台”误述）、6.8 节 R41 确定性与冷计时 |
| p28 | 4062 | 0 | 6.9 Threats to validity and limitations（含模拟到实物差距、样本量、池局部最优、GUM 简化等 5 条） |
| p29 | 2574 | 0 | 7. Conclusions（含诚实覆盖与行程代价）+ CRediT/利益冲突/数据可用性/AI 声明占位 + References 起始 |
| p30 | 2933 | 0 | References 续（含 Yang TVCG 2026、Zhang OLT 2026 等），末尾自然结束 |

## 4. 补充材料逐页核查（13 页）

| 页码 | 文本字符 | 主要内容与版面结论 |
|---|---:|---|
| p01 | 2785 | 补充材料标题与说明 + Table S1（冻结 `PlanParams` 32 字段，跨页表头正确重复） |
| p02 | 2455 | Table S1 续表、S2（8 个锁定代码文件 `code_sha256` 与脚本/参数哈希） |
| p03 | 3561 | Table S3–S6 等主基准全量 mean ± SD 表起始 |
| p04 | 3218 | S4–S6 全量统计续表 |
| p05 | 3402 | S7–S9 逐件/共同掩码配对统计与 Table S10 起始（跨页表头正确重复） |
| p06 | 3122 | Table S10 续表（安全审计计数）+ 第 4 节开发期表 Table S11 |
| p07 | 2859 | 开发期消融/敏感性/早停对照表 |
| p08 | 2765 | 开发期参数敏感性与天花板归一化表 |
| p09 | 3022 | 跨臂（i10/i7/i5）分臂明细表（R34 DEV 与 R38 HOLDOUT） |
| p10 | 2736 | 消融完整明细与预算曲线（R39/R40）数据表 |
| p11 | 2668 | 第 5 节执行审计、摆放矩阵与参考天花板表（含 R41 冷计时与确定性记录） |
| p12 | 3221 | 逐件明细与协议审计表收尾、S20/S21 数据与许可证/哈希索引 |
| p13 | 578 | 补充材料生成式 AI 声明与结尾说明；无孤立标题、无空白尾页 |

## 5. 图件审稿级评审与整改（2027-01-01，逐张重绘）

评审依据：`academic-plotting` 与 `scientific-visualization`（`references/publication_guidelines.md`）——零基线柱图、非零轴须披露、误差棒须注明类型与 n、图例不得遮挡数据、色盲冗余编码、轴标签带单位、最终印幅可读性、审计一致性。全部 9 张图已在 600 dpi PNG 与 PDF 下逐张目视复检；评审发现与整改如下：

| 图件 | 评审发现 | 整改 |
|---|---|---|
| 全局 | `visibility_cone`(橙) 与 `yang_degeneracy_nbv`(深橙) 色系冲突；`feature_fmq` 与 `nbv` 蓝色接近；图内/图注含 “Cut B/C”“v2”“R25/R37…” 内部代号 | 换成 10 色色盲可辨固定色盘（teal/blue/orange/purple/sky/gold/grey/green/dark-red/pink），跨 8 图统一；图面标题与图注去除内部代号（正文仍保留轮次溯源） |
| Fig. 1 动机 | (b) y 轴刻度 0.000/0.018/0.035… 杂乱；图例贴柱顶；标签含 “v2” | y 轴改 0–0.08 整洁刻度；图例移到坐标区外上方；标签改 “MIF-ARM (proposed)”；补脚注（±1 SD, n=30） |
| Fig. 2 框架 | “Cut B/C”“v2” 内部用语；字号偏小、卡片下方留白 1/3 | 三列改 “I/II/III”，字号 29/31、行距 65 填满卡片，保留闭合反馈箭头 |
| Fig. 3 FOV | 热图缺 y 轴刻度与标签；图注未提误差棒；色条标签与底部文字零散 | 两热图补 `u_y=tan θ_y` 刻度/轴题、统一 `u_x` 刻度；边界/内切圆合并为共用图例；(c) 加 ±1 SD 误差棒、图例下移、脚注说明非单调步骤 |
| Fig. 4 主基准 | 字体在 5.83 in 印幅下偏小；误差棒可能被轴顶裁剪；无方法色键说明 | 放大刻度/轴题，确保 y 上限 ≥ mean+SD（通过 `_axis_for` 显式检查）；统一柱色与单元名；脚注说明均值/误差棒/配色 |
| Fig. 5 3D 定性 | 视锥多色与橙色轨迹易混淆；图例只写 “cones”；car_door 上 Yang orig.=Yang fill 未解释；未说明 MIF 非逐件最优 | 图例拆两行：橙色折线+编号=执行顺序，半透明锥=视锥（配色按顺序循环）；图注明确 car_door 早停未触发故两列重合、以及 MIF-ARM 在部分件上不占优 |
| Fig. 6 闭环/Pareto | (a) 柱图从 0.30 起（违反零基线规范）、数值标签与误差棒拥挤；(b) 10 项图例占 1/3 画面、气泡严重重叠不可区分、无气泡尺寸比例尺 | (a) 改均值±SD 点线图（y 0.38–0.78 并在图注披露截断），数值标注在误差帽外侧；(b) 改为逐点直接文字标注（含避让偏移）并加面板内气泡尺寸标尺，取消大图例；图注说明两轴按数据范围截断 |
| Fig. 7 消融 | CI 用 `rng(123)` 与正文/Table 14 的 seed 202701 不一致（如 `abl_no_gs_prior` CI 端点不同） | 改调 `paired_stats(..., rng_seed=202701, B=2000)`，与 Table 14 逐位一致；颜色区分“CI<0 有贡献 / CI 含 0 未决 / Δ>0”，并加图内小图例 |
| Fig. 8 跨臂/预算 | (a) 仅画 4 方法而 Table 13 有 5 行；柱顶数值字号过小；脚注与标签重叠；(b) 图例 marker 与曲线（MIF 方块）不一致、压到 x 轴标题 | (a) 补 `Degeneracy NBV` 共 5 方法×3 臂，脚注移到标签下方；(b) MIF 用方形 marker 且图例新增 `line_s` 方块样式，图例下移不压 x 轴标题，y 轴 0.15–0.45 并披露截断 |
| Graphical Abstract | 标题含 “J”、底部数据句对 Yang 覆盖更高的方向不够清楚 | 去 “J”，卡片改短行；底部改两行：分别给出 stress 覆盖（0.364 vs 0.349 NBV / 0.396 Yang 满预算）与行程（9.9 vs 16.5 rad，缩短 40%），并标 “K = 10 / 6 unseen parts” |

**正文同步修复（审稿视角发现）**：
1. 6.7 节预算 AUC 原先因 `rows(..., budget=10)` 默认过滤只取到单点，误渲为全部 0.0000 → 改为读取全预算 `[4,6,8,10,12]` 并用 `budget_curve_table` 的实测 AUC（MIF-ARM 0.3303、NBV 0.3205、Yang 满预算 0.3542、Yang 早停 0.2470）；同时删除与实测曲线矛盾的“早停方法在 K 上平台化”断言，改述为 Yang 早停执行视图数始终最少（K=4 时 3.50 升至 K=12 时 6.83）但覆盖率仍随预算上限增长。
2. 6.6 节消融叙述未对方法名去重（同一 `abl_no_gs_prior` 重复 5 次、`abl_no_roll_opt` 重复 4 次）→ 去重为 11 个唯一模块，并按真实 CI 分别陈述 `abl_no_gs_prior`（+0.0227，CI [+0.0075,+0.0379]，part p=0.0312）为强证据、`abl_task_only_field`（+0.0106，CI [+0.0001,+0.0222]，part p=0.2188）为仅在 bootstrap 下边缘显著、`abl_no_roll_opt`（−0.0063，CI [−0.0142,+0.0025]）不显著。
3. 6.3 节第一观察句与摘要的 `Yang score (full budget)` 嵌套括号已消除（新增 `NICE_SHORT` 括号自由展示名），并把 “budget-filled Yang: 0.3961).” 改为完整句。
4. 更新 Fig. 1–8 与 GA 图注以匹配新版图面、披露截断轴（Fig. 6/8）与误差棒口径，并如实写入 Fig. 5 的逐件非最优与两列重合说明。

## 6. 提交前提示

- 本机未安装 TeX Live / MiKTeX，因此交付 PDF 走 **Word OMML → PDF** 通道（已满足 OLT 对 Word 投稿源文件 + PDF 预览的要求）；`paper.tex` 与 `Supplementary_Information.tex` 已验证 100% 纯 ASCII、令牌闭合、`\bibliography{refs}` 正确，若后续在有 TeX 环境机器上用 `pdflatex` 编译，请运行 `pdflatex → bibtex → pdflatex → pdflatex` 两遍以上以解析交叉引用。
- 图件 PDF 为 600 dpi 位图 PDF（非矢量），PNG 原图在 `figures/`；Word/PDF 导出链路会把嵌入位图压到 ~200 ppi（当前每张图约 1166 px 宽），如需 600 dpi 印刷版请直接用 `figures/*.png`。
- 投稿前仍需作者填写正文中方括号占位项（作者、单位、通讯邮箱、CRediT、基金号、代码公开仓库 URL/DOI）并确认 AI 使用声明措辞，详见 `DECISIONS_FOR_USER.md`。


---

## 7. 2027-01-01 二次审稿（10 轮）更新

> 详见 `REVIEW_ITERATIONS_10ROUNDS.md`。10 轮整改只改正文/表格/图注/Fig. 7 标签与 cover letter，不改任何数据、冻结参数与锁定代码。

- 重建产物：主稿 PDF **32 页**（2,530,297 B，A4），SI PDF 13 页（914,413 B）；主稿英文词数 ≈14,734，9 图、16 正文表、18 公式、20 引用不变；SI 21 表。
- 自动 QA：主稿/SI `.tex` 非 ASCII = `[]`；未解析 `{{…}}` = 0；`nan/NaN` = 0；`Table Table / Fig. Fig. / Figure Fig. / Eq. Eq.` = 0；公式占位页 = 0；越界文本块 = 0；最少字符页 324（p32，仅余参考文献 [18]–[20]，为正常尾页）。
- 目检页面：p1（题名/摘要/Highlights）、p4（1.3–1.4）、p22（Table 10/11 新增 `Rank-biserial r` 列）、p25（重绘 Fig. 7 + Table 14 标签一致）、p28（6.9 六条局限，含新增“Discrete safety sampling”）、p29（结论/声明/Data availability）。
- 主要变化：正文/表/图注/摘要去除全部内部轮次与代码键（`Rxx`、`HOLDOUT/DEV`、反引号键），SI 保留并在前言加“可追溯、正文用描述名”说明；Table 10/11 增补 `Rank-biserial r` 并同步 5.5 节口径；Data availability 与 GenAI 声明去除分支名和作者占位指令；Fig. 7 标签与 Table 14 对齐。

---

## 8. 2027-01-01 第三轮（OLT 审稿意见落地）复核

> 详见 `ROUND3_REVIEW_RESPONSE.md`。本轮按 OLT 审稿意见修改了标题、摘要/Highlights 位置、术语（smooth rectangular FOV / model-based fused uncertainty）、章节与图注、统计披露、cover letter 与 SI 前言；不改任何冻结参数、锁定代码或 `data/` 结果。

- 构建产物（含第五轮补漏后最终版）：主稿 PDF **35 页**（A4，2,537,175 B，Word 导出 5.3 s），SI PDF **13 页**（919,629 B，4.3 s）；`paper.tex` 835 行 / 118,252 B，`manuscript.md` 117,068 B（≈16,569 词），主稿 DOCX 4,557,540 B（9 图、17 `\begin{table}`、18 编号公式、35 引用）；SI 21 表、MD 42,596 B、DOCX 41,976 B。DOCX 经 `_polish_docx_layout`：表行 `cantSplit`、表题/图题 `keepLines`、图块 `keepNext`。
- 自动 QA（`E:/tmp/qa_v2_pdf.py`）：非 ASCII = `[]`；`{{…}}` 未解析 = 0；`nan/NaN` = 0；`Table Table / Fig. Fig. / Eq. Eq.` = 0；公式占位页 = 0；越界文本块 = 0（主稿/SI 均 0）；单页最少字符 985（主稿）/ 637（SI）。
- 格式门禁：摘要 **217 词**（≤250）；Highlights **5 条，69/77/77/76/78 字符**（≤85），仅独立文件 `highlights.txt`，正文无 Highlights 与 Target journal；Graphical abstract 独立文件。
- 内容扫描（PDF 全文）：`R\d\d`=0、`HOLDOUT/DEV/Cut B/C/V2_REF/Round N`=0；`Exact rectangular`=0；GUM 仅保留 7 处合法用法（加权原则、非完整 GUM 预算、参考文献）；`closed-loop` 仅 1 处（文献描述）。
- 目检：p1（新标题、摘要、无 Highlights）、p8（Fig. 2 平滑门图注/图面）、p25（Fig. 6 新标签）、p26（Fig. 7）。
- 测试：目标 4 个测试文件 60 passed；全量 pytest 见提交记录。

---

## 9. 2027-01-01 第四轮（独立评审问题清单逐条落地）复核

> 详见 `ROUND4_REVIEW_RESPONSE.md`。本轮按用户要求跳过实物实验，其余评审意见（定位/贡献重写、开发—留出反转分析、基线来源与调参披露、高斯先验矛盾披露、安全门数据入表、J_task 与光学内涵、元数据与 SI 卫生、主次推断分层、摘要与图表注次要项）全部落地；不改冻结参数、锁定代码与 `data/` 结果，不重绘任何图件。

- 构建产物：`paper.tex` **855 行**（128,407 B）、`manuscript.md` ≈**18,045 词**（127,011 B）；主稿 DOCX 4,562,125 B（9 图、17 `\begin{table}`、18 编号公式、35 引用）；SI 22 表、MD 44,820 B、DOCX 42,914 B。
- 导出：主稿 PDF **37 页**（A4，2,580,200 B，5.5 s）；SI PDF **13 页**（926,644 B，4.3 s）。
- 自动 QA：非 ASCII `[]`；未解析 `{{…}}` 0；`nan/NaN` 0；`Table Table / Fig. Fig. / Figure Fig. / Eq. Eq.` 全 0；bib 35；公式占位页 0；越界文本块 0（主稿/SI 均 0）；单页最少字符 985（主稿，p23 全页图）/ 2372（SI）；SI 表 22。
- 格式门禁：摘要 **221 词**（≤250）；Highlights 5 条 **80/70/64/75/75 字符**（≤85），仅独立文件；正文无 Highlights/Target journal。
- 新增/扩展版面：p21 Table 8（多壳 6 行 + 单壳 7 行，14 行整表同页）；p22 6.2 高斯先验矛盾段与 6.3 `Development-to-held-out reversal` 段；p24 Table 9–11；p29 Fig. 7 + Table 14；p32 Table 16 与 6.9 三条新局限；SI p12 Table S22（9 个基线配置来源与设置）。
- 内容扫描：`to be completed` 0、`R36/R37` 0、`HOLDOUT` 0、`Cut B` 0、`{{` 0、`??` 0、`(R` 0；`closed-loop` 仅 1 处（文献描述）。
- 测试：目标 4 个测试文件 60 passed；全量 pytest 见提交记录。
