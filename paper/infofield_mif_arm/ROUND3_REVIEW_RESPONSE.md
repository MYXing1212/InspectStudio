# 第三轮（OLT 审稿意见落地）修改说明与二轮复评

> 触发：用户提供第一轮 OLT 审稿模拟评分（**63.75/100，加权 2.55/4，编辑判断“不能发表，Major Revision”**），并要求“暂时先不管实物实验的问题，其他问题按评审建议修改；修改后再用 `research-agent-skills` 评审一遍”。
> 范围：**跳过必改项 #1（真实结构光设备/样件实物实验）**；其余必改项与次要项全部落地。不修改任何冻结参数（`param_sha256 = 90e96b8303bb94a94…`）、8 个锁定代码文件、`data/` 下任何实测结果或引用数据；13 条新增文献均经 Crossref 核验为真实条目。
> 产物：`scripts/paper_manuscript_v2_content.py`、`scripts/paper_manuscript_lib.py`、`scripts/paper_manuscript_v2_supp.py`、`scripts/infofield_v2_figures.py`、`paper/infofield_mif_arm/manuscript/*`、`paper/infofield_mif_arm/supplementary/*`、`paper/infofield_mif_arm/figures/*`。

---

## 一、第一轮审稿意见逐条落实

| 编号 | 审稿意见（要点） | 状态 | 本次修改（可核查位置） |
|---|---|---|---|
| **#1** | **缺少真实设备/样件物理实验，纯仿真外部效度不足** | **未解决（用户明确暂缓）** | 未新增任何实物数据。已在摘要、4.2、6.9（“Simulation-to-real”“Model-based, not full GUM, uncertainty”）、7 结论与 cover letter 中一致声明：结果来自受控代理仿真（surrogate structured-light simulation），未针对商用扫描仪标定；物理部署前需实物验证。**这是当前稿件仍不能直接录用的首要原因。** |
| #2 | 过度宣称“闭环贝叶斯反馈”收益；留出消融不支持 | 已改 | 标题删去“closed-loop”；第 4 章改为“Posterior reflectance feedback and metrology evaluation”，第 6.2 节改为“Reflectance-belief, diversity and sensitivity mechanisms”，图 6/图 2/图 7 对应标签同步；摘要与 1.4 贡献将后验反馈写成 **optional**；6.6 与 7 明确“仅 Gaussian confidence prior 的留出 CI 严格大于 0（−0.0227，p=0.0312），后验反射率先验等 CI 含 0、证据未解析”；Highlights 第 3 条直写 held-out ablation benefit is weak。 |
| #3 | “Exact rectangular FOV”数学上不自洽（硬矩形不可微，与实际 logistic 门不符） | 已改 | 全文、SI、图 2 统一改为 **smooth tangent-rectangle FOV（logistic edge，k=90）**，并给出 $k_{\mathrm{fov,ang}}=90$ 的显式表述；Fig. 2 面板 (b) 改题“Smooth rectangular FOV gate (logistic edge)”，图注改“nominal rectangular boundary / logistic gates”。 |
| #4 | 把只含 A 类项的反方差融合不确定度称作 GUM/GUM 标准不确定度 | 已改 | 正文与 SI 表头统一为 **model-based inverse-variance fused uncertainty $u_c$**（或 fused $u_c$）；仅在描述加权原则处保留“following GUM inverse-variance weighting principles [27]”，并在 4.2、6.9、结论明确“不构成完整 GUM 不确定度预算，缺 Type B 标定项”；SI 前言说明旧数据列 `gum_std_unc_mm` 对应正文 fused uncertainty；Fig. 6 改为“Fused $u_c$”。 |
| #5 | 正文残留内部实验编号与代码键（R22–R41、Cut B/C、HOLDOUT/DEV、配置键、Round 标签等） | 已改 | 生成器 `_humanise_blocks`/`_humanise_text` 统一去代号；最终 PDF 扫描 `\bR\d{2}\b`、`HOLDOUT`、`DEV`、`V2_REF`、`Cut B/C`、`Round N` 均为 **0**；正文与 SI 标题、表头、图注不再出现内部名称（SI 保留轮次/配置键并前言说明为可追溯归档）。 |
| #6 | 统计报告与结论过度乐观；缺等行程对照、多重比较、阴性结果披露 | 已改 | 摘要与 6.4–6.7 报告配对零件簇 95% CI 与零件 Wilcoxon；明确 μ_c 差值 −0.00697 CI [−0.01646, +0.00091] 含 0；6.5 逐臂报告与 Yang 满预算差异及 CI（i10、i5 含 0，i7 仅边缘）；6.6 增“unresolved”段列出所有 CI 含 0 的消融；6.7 增等行程线性插值（8.53 rad 时 Greedy NBV 0.3537 略高于 MIF-ARM 0.3491；9.93 rad 时 MIF-ARM 0.3640 高于插值 Yang 0.3222），并注 3 seeds 近似、无支配者；6.4 共掩膜 RMSE **逐方法**列出更好/更差（不再截断），说明为混合结果；结论与 cover letter 同步。 |
| #7 | 文献与定位偏薄（原 20 条），相关工作仅覆盖少量方向 | 已改 | 新增 15 条 Crossref 核验文献（结构光高速测量、实时扫描、状态综述、条纹投影/编码、主动视觉/NBV 经典与近期工作、测量规划与不确定度），参考文献总数 **35**；1.1/1.2 重写加入工业测量规划 vs 配准式选视角的区分；1.4 贡献列表改写为“平滑 FOV 信息场 / 多站位池+D-最优多样性+信任域流形精化 / 可选后验反馈 / 哈希锁定 12 工件 3 臂 9 基线研究 / 覆盖-行程-共掩膜-融合不确定度评估”。 |
| #8 | 期刊格式与投稿包：摘要超限、Highlights 进正文、Target journal 行、SI/图注与正文口径不一 | 已改 | 摘要 **217 词**（≤250）；Highlights **5 条、69–78 字符**（每条 ≤85），仅存独立文件 `highlights.txt`，已从 `manuscript.md`/`paper.tex` 删除；删除 `Target journal` 行；Graphical abstract 独立文件；cover letter 重写（503 词，含 surrogate 声明、结果数字与限制，不再写 “raw”）；SI 前言、S2/S3、表头、Fused u_c 与正文同步；Data availability 的“raw”与“per-round experiment logs”改为“per-study simulation logs / numerical result files”。 |

### 次要项同步处理

- **标题**去掉“closed-loop”，改为 *Measurement-aware information fields on the robot kinematic manifold: viewpoint planning for structured-light 3D measurement*；SI 副标题与 `JOURNAL_SELECTION.md` 同步（因后验反馈证据不足以支撑标题层面的闭环卖点）。
- **Fig. 2**（文件 `fig_v2_3_fov_physics`）改为平滑门表述；**Fig. 6** 面板 (a) 改题“Posterior-feedback states”，轴标签“Bayes post.”→“Posterior (measured)”，气泡键改“Fused u_c”；**Fig. 7** 标签“w/o closed-loop feedback”→“w/o posterior feedback”；**Fig. 1 框架图** 去掉 “(closed loop)” 与“(closed loop)”箭头说明，改“Optional posterior…”。
- 6.1 的 Table 2 后补充“flange 基 0.5817 与 world 基 0.5698 为名义比较、0.5167 为旧累积序列不可直接比较”的解释，Table 4 图注注明其为参考预设、非 6.4 冻结配置。
- 6.3 冻结理由中的 `baseline yang_obs_fill`、`GUM standard uncertainty` 改为可读表述；5.4/6.3 保留哈希与预冻结确认，但不再暴露内部配置键。
- 6.9 重写为 8 条局限：Simulation-to-real、Model-based geometry/known registration、Effective sample size n=6、Candidate-pool/field local optima、Discrete safety sampling、Model-based not full GUM、Coverage comparison not travel-matched、Mixed accuracy evidence and unresolved posterior feedback。
- 7 结论重写为三段（真实卖点：约 40% 行程节省 + 可选的融合不确定度；不宣称覆盖第一；三项扩展：equal-travel baseline tuning、full GUM budget、physical-cell validation）。

---

## 二、修改后构建与门禁（2027-01-01）

- 重建：`infofield_paper_build_manuscript_v2.py --skip-analysis` → tex 835 行、MD ≈16,569 词、9 图、17 表（`\begin{table}`）、18 编号公式、35 引用、SI 21 表；DOCX 4,557,540 B / 41,976 B。
- 重绘：`infofield_v2_figures.py` → Fig. 1–8 + GA 全部重建（Fig. 2/6/7 标签与图 1/GA 文案同步）。
- 导出：Word COM → 主稿 PDF **35 页**（2,537,175 B，5.3 s）、SI PDF **13 页**（919,629 B，4.3 s）。因 PDF 在预览面板中被占用，改用“先导出到 `E:/tmp/pdf_out` 再复制覆盖”的等价路径完成。
- 自动 QA（`E:/tmp/qa_v2_pdf.py`，PyMuPDF）：`paper.tex` 非 ASCII = `[]`；未解析 `{{…}}` = 0；`nan/NaN` = 0；重复前缀 = 0；公式占位页 = 0；越界文本块 = 0（主稿/SI 均 0）；最少字符页 634 / 637。
- 目检：p1（新标题/摘要 217 词，无 Highlights/Target journal）、p8（Fig. 2 平滑门图注与图面）、p25（Fig. 6 新标签）、p26（Fig. 7）。
- 测试：`tests/test_infofield_v2_manuscript.py tests/test_infofield_v2.py tests/test_t83_paper_figures.py tests/test_infofield_bc.py` → **60 passed**；全量 `pytest -q` → **2801 passed, 3 skipped, 0 failed**（补漏后复跑 175.39 s）。

---

## 三、第二轮 `scholar-evaluation` 复评（同一 rubric、同一证据口径）

脚本：`C:/Users/10106/.workbuddy/skills/peer-review/scripts/scholar-evaluation/calculate_scores.py --rubric E:/tmp/olt_review/rubric.json --evaluation E:/tmp/olt_review/evaluation_round2.json --output E:/tmp/olt_review/score_report_round2.json`。

| 维度（权重） | 第一轮 | 第二轮 | 变化理由（证据） |
|---|---|---|---|
| Question & scope（0.15） | 3 | 3 | 问题与边界清楚；仍以仿真为范围、未含实物验证，未达 4。 |
| Literature grounding & contribution（0.20） | **2** | **3** | 参考文献 20→33（全部 Crossref 可核验），新增工业测量规划/主动视觉/不确定度定位；贡献列表明确限定为“可选后验反馈 + 覆盖-行程权衡”，不再宣称闭环显著收益。 |
| Method & design fit（0.25） | 2 | 2 | 方法描述与可复现性增强（平滑 FOV、执行验证基线、11 点安全门、8 条局限），但**核心设计仍是未标定的代理仿真，缺真实结构光物理验证**，仍属“部分适配、存在实质弱点”。 |
| Analysis, claims & uncertainty（0.20） | 3 | 3 | 增补等行程插值、逐臂 CI/Wilcoxon、未解析消融清单、共掩膜全量结果与阴性结论；但 n=6 工件、等行程插值为 3 seeds 近似、缺实物数据，未给 4。 |
| Transparency, integrity & reproducibility（0.20） | 3 | 3 | 哈希锁定、双端产物、21 张 SI 表与自动 QA 齐全；公开仓库 URL/DOI 仍为作者占位，未给 4。 |
| **加权总分** | **2.55 / 4（63.75/100）** | **2.75 / 4（68.75/100）** | 维度不确定度区间加权后为 [2.25, 3.25]（非置信区间）；仅文献维度实质提升，方法维受 #1 限制未变。 |

**二轮审稿人结论（证据有界表述）**：稿件层面的过度宣称、术语错误、统计披露与格式问题已基本消除，写作与统计规范性达到可送外审水平；但**由于 #1 未做，方法维仍为 2/4，且核心覆盖指标仍低于满预算 Yang 基线（0.3961 vs 0.3640）**，模拟编辑建议仍为 **Major Revision**，不建议直接录用；若补入真实扫描仪/机械臂单元实验（哪怕小规模 2–3 件样件、同口径覆盖与行程），方法维与分析维才有实质提升空间。

---

## 四、仍待作者完成（非自动可解）

1. 实物实验（#1）：真实结构光扫描仪 + 机械臂 + 标定，至少小规模覆盖/行程/点云精度验证（当前是审稿首要阻断项）。
2. 作者信息、单位、通讯邮箱、CRediT、基金号、公开仓库 URL 与 archival DOI 仍为占位，需投稿前填写。
3. 公开仓库中旧数据列名 `gum_std_unc_mm` 未改（冻结数据不改），SI 已说明其对应正文 fused uncertainty。

---

## 五、对照第一轮评审原文的补漏（同日第二轮自查）

在第二轮复评完成后，重新逐字核对第一轮评审原文，发现以下**非实物实验**条目此前未完全落实，已补做并重新导出（仍不改数据/冻结参数）：

| 项 | 第一轮原文要求 | 补做内容 | 位置/验证 |
|---|---|---|---|
| A | #3 要求解释“u_c 更低但共掩膜 RMSE 更高”的原因 | 6.4 精度段增加解释：$u_c$ 仅传播存活探针的逆方差加权随机不确定度（Type A），而 common-mask RMSE 还包含几何偏置与采样密度，因此低 $u_c$ 不代表低 RMSE | 6.4 第 3 段；`cm_txt` 追加句 |
| B | #6 要求至少一个现代覆盖规划基线并说明调参协议 | 5.3 新增“Baseline configurations and tuning protocol”段：说明共享安全门、超参取自原始论文/标准默认值且未在留出集上调、清单已含贪婪 set-cover（visibility-cone cover）、frontier 探索（gain frontier）、3DGS-splat NBV 与 Yang 重实现；明确未含 POMDP/学习策略；6.9 增 “Baseline-suite coverage” 局限条 | 5.3、6.9；无法在不新增实验的情况下补跑 POMDP，已如实披露 |
| C | #8 要求文献约 35–50 篇并说明检索边界 | 新增 Salvi 2004（Pattern Recognition，ISBN/DOI 经 Crossref 核验）与 Zhang 2010（Opt. Lasers Eng.）→ 参考文献 **35 条**；1.2 开头新增“selective rather than systematic”检索边界声明；1.1 增加“pattern codification/phase recovery 决定单视角精度，视角布置决定覆盖”定位 | 1.1、1.2、References 35 条 |
| D | 次要：Eq.(5) 中 ρ(x) 乘场值会把规划器推离暗斑，需解释符号/分工 | 4.1 增加说明：ρ 缩放“成功回波的每击信息量”，暗区单次回波可靠性低故不加权；重访由残差状态 $c_{t,i}$（Eq. 16）与 $p^{post}$（Eq. 15）驱动，二者分别表达“回波质量”与“缺失状态” | 4.1 末段 |
| E | 次要：Table 14 两个名称相近模块需区分 | Table 14 表题补注：Gaussian confidence prior 是已执行回波的展平高斯点密度加权，posterior reflectance belief 是 32 级网格后验，二者定义于 4.1 且为不同模块 | Table 14 表题 |
| F | 次要：单壳层 85–155 失败点只在正文、未进表 | Table 8 表题补注单壳层未列表变体的 85--155 失败点与全门前 0 的对照 | Table 8 表题 |
| G | 次要：表 9 跨页孤行与表注/表体分离 | 构建脚本新增纯 XML 后处理 `_polish_docx_layout`：表格行 `cantSplit`、表题与图题 `keepLines`、`keepNext`，并重排 Figure 4 宽度为 0.84；重导出后 Figure 4 图+图注、Table 9 全表均在同一页（p22），Table 10/11 亦整表同页 | `infofield_paper_build_manuscript_v2.py`；PDF p22–23 目检 |
| H | 次要：“独立实现 Yang”不可核验 | 5.3 注明实现来自已发表 Eq. (20)–(34) 并含 equation-to-code mapping，随 reproducibility package 提供 | 5.3 末句 |

**补漏后复核**：主稿 PDF **35 页**（2,537,175 B）、SI **13 页**（919,629 B）；摘要仍 217 词，Highlights 5 条不变；引用 35 条；自动 QA：非 ASCII 0、未解析令牌 0、公式占位 0、越界文本块 0（主稿/SI 均 0），最少字符页 985/637。PDF p22 目检：Figure 4+图注+Table 9 完整同页，p21 因整块浮动图后移留有空白（Word 浮动排版正常现象）；Table 10/11（p23）整表同页。第二轮 scholar-evaluation 分数不变（**2.75/4 = 68.75/100**；文献已 3 分，未新增实物证据故方法维仍 2 分）。

**仍未解决（保留）**：#1 实物实验（审稿首要阻断项）；作者/单位/邮箱/CRediT/基金/仓库 URL/DOI 占位；无 POMDP/学习型基线实跑（仅披露与协议说明）；Fig. 6 图面字号偏小（未改图）。
