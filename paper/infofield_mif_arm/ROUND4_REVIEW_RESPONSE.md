# 第四轮（独立评审问题清单逐条落地）修改说明

> 触发：用户要求“暂时先不管实物实验的问题，其他问题按评审建议修改；修改后再以 OLT 审稿专家视角、不参考此前记录重新评审一次”。
> 范围：**跳过实物实验（上一轮必改项 #2）**；上一轮独立评审（`scholar-evaluation`，2.55/4 = 63.75/100）列出的其余必改项与次要项全部落地。
> 不变量：不改任何冻结参数（`w_cov=4.0, w_info=0.4, w_div=0.6, lambda_move=0.02`，`param_sha256 = 90e96b83…`）、不改 8 个锁定代码文件、不改 `data/rounds_v2` 归档结果；不新增实验、不补造数据、不新增引用（引用数维持 35）。
> 改动文件：`scripts/paper_manuscript_v2_content.py`、`scripts/paper_manuscript_v2_supp.py`、`scripts/paper_manuscript_lib.py`、`scripts/infofield_paper_build_manuscript_v2.py`、`tests/test_infofield_v2_manuscript.py`。图件未重绘（数据未变）。

---

## 一、上一轮独立评审意见逐条对照

| 编号 | 评审意见（要点） | 状态 | 本轮改动（可核查位置） |
|---|---|---|---|
| **①** | 定位与 1.4 贡献列表仍按“测量感知带来更优覆盖”的正面研究写作，与主结果（留出覆盖低于满预算 Yang）不符；须重写定位或收缩贡献 | **已改** | 标题改为 *Coverage–travel trade-offs of measurement-aware viewpoint planning for robot-mounted structured-light inspection: a controlled simulation study*（去掉“information fields on the kinematic manifold”卖点式主标题）；1.4 改题 `Contributions and main findings`，增引导句“contributions are stated as a study design, an open method specification and a set of findings rather than as a claimed new best planner”；5 条贡献重写：①受控对比协议（9 个基线配置 = 2 复现 + 7 自研，含关闭 Yang 早停的满预算变体）；②开放方法规格；③“What measurement-aware scoring does and does not buy”（0.3640 < 0.3961 > 0.2614、行程 −40%、μ_c 区间含 0、共掩膜 RMSE 为 mixed、等行程排序依预算）；④模块归因（仅 Gaussian prior 有解析贡献）；⑤测量评估工具。第 7 章结论四段重写，明写“not as a claim of state-of-the-art coverage”；cover letter 同步。 |
| **②** | 无实物实验：要么补实物，要么诚实改投 | **未做物理实验（用户指示暂缓）；以文本方式承认期刊契合风险** | 未新增任何实物数据。Title/Abstract/2.1/6.9/7/cover letter 一致声明为 surrogate simulation study；cover letter 明写“if the editors judge the absence of physical validation to place the work outside the journal's scope we would understand a transfer recommendation”。**这是本轮之后仍不能直接录用的首要原因。** |
| **③** | 开发集上 MIF 三 regime 全胜、留出集却落后：符号反转未解释 | **已改** | 6.3 新增 `Development-to-held-out reversal.` 段：给出开发三 regime 差值（+0.0028 nominal / +0.0034 spatial / +0.0079 stress）与留出差值（0.3640 vs 0.3961，−0.0321；0.3604 vs 0.3902）；指出最强规划者在开发集 0.58–0.61、留出集仅 0.35–0.40，全方法留出覆盖 0.18–0.40，MIF 逐件 0.16（turntable_220）至 0.67（fanuc_base）；明写“hash-locking excludes leakage but not selection overfitting at this sample size … could not run a nested hold-out selection”；6.4 增句：MIF-ARM 仅在 6 件中的 1 件（fanuc_base）取得最高均值覆盖（spatial 与 stress 两 regime），其余 5 件为满预算 Yang 最优（Table 12）。 |
| **④** | 基线公平性：自研与文献复现混列、调参不对称、缺等行程对照 | **部分已改（无新实验），披露到位** | 5.3 改题 `Execution-verified baselines and provenance`，明写“each baseline is tagged … only two of the nine are reimplementations”；新增 **Table S22（SI 表 22 张）** 逐行列出 9 个基线配置的来源类别（in-house / published-planner reimplementation / mesh-derived surrogate / author-defined variant）、文献出处与关键设置；重写调参协议段并显式声明不对称“no travel-matched baseline re-tuning was performed … (Table S22)”；6.9 新增 `Baseline provenance limits the comparison` 局限条（3DGS-splat 为网格派生代理、满预算 Yang 为作者定义变体、无调参、无等行程匹配、未含 POMDP/学习策略）。**未补跑等行程调参基线，属作者后续工作。** |
| **⑤** | 高斯先验证据自相矛盾（开发集增益≈0 与留出集 0.0227 相差约 40 倍，却作为唯一“有效模块”宣传） | **已改** | 6.2 新增专段：开发参考预设下先验使 stress 覆盖仅由 0.6078（关闭）变为 0.6084（开启），差 +0.0006；留出消融移除先验使覆盖下降 0.0227（95% CI [+0.0075, +0.0379]，six-part Wilcoxon p = 0.0312，为 11 项中唯一解析结果）；说明两者来自不同配置（参考预设 vs 冻结参数集）、零件集与抽样，“differ by roughly an order of magnitude”，声明“we report both, treat the held-out estimate as the one relevant to the claims, and flag the discrepancy as unresolved pending independent replication (Section 6.9)”；6.9 新增 `Gaussian-prior evidence is inconsistent across stages` 局限条。 |
| **⑥** | 安全门证据不足：单壳层累计升级序列的失败点计数（85/105/105/155/105/0/0）只在正文，未进表 | **已改** | Table 8 扩为 **7 行单壳累计序列 + 6 行多壳门控消融**，两段各带小标题（`Single-shell cumulative: …` / `Multi-shell: …`）；单壳各行列出 `station collisions/self` 与 `Interp. unsafe checks / total`（legacy 85/2970、+rect FOV 105/2970、+flange basis 105/2970、+FK camera basis 155/2970、+roll search 105/2970、+self-collision & segment gates 0/2970、full reference preset 0/2970），多壳 4 个 MIF 门控变体均 0/1782、Greedy NBV 无段门 45/1485、Vis-cone 18/1485；表题注样本量（多壳 18 条、单壳 30 条轨迹，11 个插值点，self-collision forced ON）；表后文字同步改为“{min}–{max} failing interior points … dropped to 0 as soon as self-collision and segment checks were enabled”。 |
| **⑦** | J_task 定义不清、测量调制的光学含义未落实 | **已改** | 2.2 重写 $J_{\mathrm{task}}$：明确来自 InfoField3D 的上游任务场——对局域面元 $u$ 的 Beer–Lambert 透射 $T_u(x)$ 求和再乘球谐方向响应；说明与两个消融的对应（全质量因子置 1 / 矩形门控与法兰基替换）；2.1 新增 `Optical interpretation and limits of the surrogate.` 段：ρ/η/r 分别对应条纹调制深度、有效周期、照明与离焦（附 Gorthi 2010、Zhang 2018、Salvi 2004 引用），明写不模拟投影仪畸变/gamma/相移/散斑/互反射，结论不依赖常数绝对值。 |
| **⑧** | 元数据/仓库/SI 卫生：作者占位符、CRediT/数据/基金占位句式、SI 轮次代号与内部键、S 表编号 | **已改** | 作者块改为 “Author names withheld in this review draft (to be inserted at submission)” 等中性表述（正文与 LaTeX 两处）；CRediT 改为 “will be declared with the CRediT taxonomy in the final version”；Data availability 改为 “organised in the project repository … deposited in a public repository with an archival DOI upon acceptance … available to reviewers on request”；Funding 改为 “will be listed in the final version”。SI：删除 R36–R41 / R37 / R25 等轮次与 `HOLDOUT/DEV` 字样（改 held-out / development）、S13–S15 标签去内部变体名、S20 增注“Study identifiers … reproduced verbatim from the archived log for traceability; they are internal labels”、S21 行改 “development/held-out”、“Round-1 legacy”改“legacy defaults … earlier prototype behaviour”、“Cut B/C mechanisms”改“planning/metrology mechanisms”、`R41 determinism replay` 改 “Determinism replay”；`test_supplementary_v2_numbering_s1_to_s22` 断言 22 张表。 |
| **⑨** | 主/次推断与多重性未分层 | **已改** | 5.5 增 `Primary and secondary analyses.` 段：主比较 = 留出 stress 区间 MIF-ARM vs 最强覆盖基线（满预算 Yang 分数）；其余比较均为探索性、p 值为描述性；判定规则“call a claimed advantage resolved only when the 95% part-cluster interval excludes zero on the favourable side and the six-part Wilcoxon p ≤ 0.05”；并如实写主比较结局：“the interval excludes zero on the side of the competitor, while the six-part test does not reach 0.05 … reported as a deficit consistent in sign but limited in resolution”（Table 11：Δ = −0.0298，CI [−0.0554, −0.0106]，six-part p = 0.0625）。 |
| **⑩** | 摘要需点明“满预算 Yang 是关闭早停的变体”，避免读者误读为原方法 | **已改** | 摘要写明 “nine execution-verified baseline configurations: two reimplementations of published planners and seven in-house variants, including the full-budget Yang score obtained by disabling its early-stopping triggers … above native Yang early stopping (0.2614)”；并给出 “best method on one of six held-out parts”、“Of eleven held-out ablations, only the Gaussian confidence prior has a resolved coverage contribution”、“The demonstrated benefit … is therefore travel efficiency rather than higher coverage”。摘要 **221 词**（≤250）。Highlights 5 条 80/70/64/75/75 字符（≤85）。 |
| **⑪** | 6.4 与 6.7 重复描述等行程对照 | **已改** | 6.7 该段压缩为一句：“Matching view count is not matching joint travel … 67% more. The approximate matched-travel comparison … is reported once in Section 6.4 and not repeated here; … Table S19.” |
| **⑫** | Δ 符号/口径不统一（Table 10/11 为 MIF−base 正为优，Table 14 为 ablation−full 负为贡献） | **已改** | Table 10/11 表题明确 “Positive Δ and CI mean MIF-ARM achieves higher effective coverage”；Table 14 表题与 6.6 首段两处写明 “Δ is consistently reported as ablation minus full MIF-ARM (negative Δ = removing the module contributes positively to coverage)”；Fig. 7 图注同步。 |
| **⑬** | Fig. 4 误差条含义与配对统计去向未说明 | **已改** | Fig. 4 图注补“Error bars denote ±1 SD over the 30 paired (part, seed) runs”以及“Because between-part variation dominates the error bars, paired differences with part-cluster intervals are reported in Table 10 and Table 11”。 |
| **⑭** | Fig. 6 截断坐标未在图注披露 | **已核/保留** | 图注已含 “the vertical axis is truncated to 0.38–…” 与 “two axes are truncated to the data range”；本轮未改图件，未新增截断。 |
| **⑮** | 次要项：Table 4 preset 标注、笔误、表行合并、篇幅 | **已核/部分已改** | Table 4 表题明写 “The MIF-ARM row is the reference preset used for development comparisons, not the frozen configuration evaluated in Section 6.4”；Table 10/11 表头统一为 `Δ Eff. (MIF − base)`、`Part-cluster 95% CI`、`Holm p (seed)`、`Part Wilcoxon p`、`W/L (seeds)`、`Rank-biserial r`、`Common-mask RMSE`；全稿重复词/空引用/`{{}}` 令牌/`??` 扫描为 0；主稿 37 页（SI 13 页）。 |

---

## 二、构建与门禁（2027-01-01 第四轮重建）

- 构建：`infofield_paper_build_manuscript_v2.py --skip-analysis` → `paper.tex` **855 行**（128,407 B）、`manuscript.md` ≈**18,045 词**（127,011 B）、9 图、16 正文表（LaTeX `\begin{table}` 17 个含布局）、18 编号公式、35 条引用、SI **22 表**（`Supplementary_Information.md` 44,820 B）；主稿 DOCX 4,562,125 B、SI DOCX 42,914 B。
- 导出：Word COM → 主稿 PDF **37 页**（2,580,200 B，5.5 s）、SI PDF **13 页**（926,644 B，4.3 s）。
- 自动 QA（`E:/tmp/qa_v2_pdf.py`，PyMuPDF）：`paper.tex` 非 ASCII `[]`；重复前缀（Table Table / Fig. Fig. / Figure Fig. / Eq. Eq.）全 0；未解析 `{{…}}` 0；`nan/NaN` 0；bib 35；公式占位页 0；越界文本块 0（主稿/SI 均 0）；单页最少字符 985（主稿）/ 2372（SI）；SI 表数 22；Highlights 80/70/64/75/75；摘要 221 词。
- 残留扫描（md）：`to be completed` 0、`R36/R37` 0、`HOLDOUT` 0、`Cut B` 0、`{{` 0、`??` 0、`(R` 0；`closed-loop` 仅 1 处（文献描述）。
- 目检：p1（新题名/作者块/摘要）、p21（扩展后的 Table 8，14 行完整同页）、p22（6.2 末尾新段 + `Development-to-held-out reversal` 段）、p24（Table 9–11）、p29（Fig. 7 + Table 14）、p32（Table 16 与 6.9 新局限起始）、p12（SI Table S22）。
- 测试：`tests/test_infofield_v2_manuscript.py tests/test_infofield_v2.py tests/test_t83_paper_figures.py tests/test_infofield_bc.py` → **60 passed**；全量 pytest 见提交记录与 `E:/tmp/pytest_full4.log`。

---

## 三、仍待作者完成（非自动可解）

1. **实物实验（上一轮 #2）**：真实结构光扫描仪 + 机械臂 + 标定的小规模覆盖/行程/精度验证；这是当前第一阻断项。
2. **作者信息**：作者姓名、单位、通讯邮箱；CRediT、基金号；公开仓库 URL 与 archival DOI（正文已改为“录用后补充/审稿人可索取”的中性表述，但投稿系统字段仍需填写）。
3. **等行程/等调参基线**：需新增实验才能补，目前以披露 + 局限代替。
4. **POMDP/学习型基线**：未纳入，仅在 5.3 与 6.9 披露。
5. Fig. 6 图面字号偏小（图件未重绘）。
