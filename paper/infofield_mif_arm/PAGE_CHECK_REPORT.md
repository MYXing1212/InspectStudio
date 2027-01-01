# 第二轮投稿包 PDF 逐页版面与结构检查报告（真实数据版）

> 本文件覆盖第一轮旧 `PAGE_CHECK_REPORT.md`（原版已完整保存于 `round1_archive/PAGE_CHECK_REPORT.md`）。检查对象是由 **R22–R41 真实仿真与 `frozen_params_v2.json`（SHA-256 `90e96b83…`）** 生成的最终双端投稿包。

## 1. 检查对象与导出方式

| 产物 | 路径（相对 `paper/infofield_mif_arm/`） | 页数 | 页面尺寸 | 文件大小 | 导出耗时 |
|---|---|---|---|---|---|
| 主稿 PDF | `manuscript/MIF_ARM_Manuscript.pdf` | **30 页** | A4（595.3 × 841.9 pt） | 2,250,749 B | 4.8 s |
| 补充材料 PDF | `supplementary/Supplementary_Information.pdf` | **13 页** | A4（595.3 × 841.9 pt） | 914,295 B | 4.3 s |
| 主稿 LaTeX / MD / DOCX | `manuscript/paper.tex`、`manuscript.md`、`MIF_ARM_Manuscript.docx` | — | — | 101,584 B（`.tex`） | Pandoc 0 warning |
| 补充 LaTeX / MD / DOCX | `supplementary/Supplementary_Information.{tex,md,docx}` | — | — | — | Pandoc 0 warning |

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
| 单页最少字符数（排除空白/孤儿页） | **623 字符**（p23，全宽定性 3D 图页） | **578 字符**（p13，结尾声明页） |
| 跨页表格表头重复 / 行不跨页断 | 已开启并目检确认（如 SI p5→p6 Table S10） | 已开启并目检确认 |

结构性计数：
- 主稿：9 张图（Figure 1–9 对应 `fig_v2_*`，含 `graphical_abstract_v2` 另作 Graphical Abstract）、16 张正文表、18 个编号公式（`Eq. (1)`–`Eq. (18)`）、20 条实际被引文献（含 Yang et al., TVCG 2026，`refs.bib` 共 20 条 `\bibliography{refs}` 正常）。
  - 说明：简单字符串计数 `tex.count(r"\begin{table}")` 为 17，是因宏/模板定义行被计入；构建脚本按块实际统计正文表为 **16 张**。正文公式引用使用 `\ref{eq:...}`（共 5 处），不使用 `\eqref`，故 `\eqref` 计数为 0 属正常。
- 补充材料：**21 张表（Table S1–S21）**，编号连续、正文引用与表题一致。
- Highlights：5 条，长度 65 / 67 / 68 / 69 / 71 字符（全部 ≤ 85 字符上限）。
- 本轮目检后顺手修复并已重出验证的小项：
  1. 统一 `convert_manuscript_inline` 走 `_tex_escape_plain` + `_tex_math_ascii` + `_tex_escape_code`，把 `° ± Δ … ∈ −` 映射为 LaTeX 数学/排版命令，清除 SI 路径中的中文文件名引用，使两份 `.tex` 真正 100% 纯 ASCII；
  2. 图 7（消融森林图）负值标签偏移由 14 px 加大到 26 px，消除 `-0.0220`、`-0.0227` 与左侧 CI 端帽接触；
  3. 结论安全审计句明确“30 个插值失败为 3 个光度区间合计（每区间 10 个，全部来自 `gain_frontier` 基线，MIF-ARM 为 0；Table S10 为 stress 单区间逐方法计数）”，避免读者对 S10 单表求和产生歧义；
  4. 消除正文交叉引用连续 `and` 与 `Yang score (full budget)` 嵌套括号。

## 3. 主稿逐页版面核查（30 页）

以下字符数为文本层长度（不含图内文字），图页/表页均经 `E:/tmp/qa_v2_pages/ms_p*.png` 渲染与抽页目视确认：

| 页码 | 文本字符 | 位图数 | 主要内容与版面结论 |
|---|---:|---:|---|
| p01 | 3412 | 0 | 标题、作者/单位占位、目标期刊 *Optics & Laser Technology*、完整 Abstract、Keywords、Highlights 前 4 条；无溢出 |
| p02 | 1667 | 1 | Highlights 收尾 + Graphical Abstract（`graphical_abstract_v2`）横幅及图注 |
| p03 | 4058 | 0 | 1. Introduction 起始、应用动机与早期 21 轮自审引言 |
| p04 | 4276 | 0 | 注册导向 vs 计量导向目标错配、Section 1.2/1.3 贡献与六大缺陷列表 |
| p05 | 2495 | 1 | 贡献列表、Figure 1（`fig_v2_1_motivation`：早停 vs 满预算、RMSE vs GUM）及图注 |
| p06 | 3234 | 0 | 第 2 节物理传感模型、矩形 FOV 与内切圆门控对比，公式 (1)–(6) |
| p07 | 2490 | 1 | 精确切平面矩形 FOV 式 (7)–(8) + Figure 2（`fig_v2_3_fov_physics`）+ 2.3 节式 (9)；式 (8) 渲染正常 |
| p08 | 3719 | 0 | `R_cam(q)` 光学滚转、多站位池、DLS IK 与可行性约束公式 (10) |
| p09 | 3696 | 0 | 视向 D-最优 log-det 多样性与流形内环公式 (11)–(13)；OMML 正常 |
| p10 | 3317 | 0 | 第 4 节 Cut C：32 网格 Bernoulli 反照率后验与 `measured_once` 残差，式 (14)–(16)；渲染正常 |
| p11 | 3293 | 0 | 高斯点密度置信先验（45 mm 带宽）、闭合回路伪代码/算法步骤与实验参数 |
| p12 | 3299 | 0 | 关节速度/加速度轨迹评估（2 rad/s、4 rad/s²）、独立计量指标与 GUM 逆方差模型 |
| p13 | 3660 | 0 | 数据集、DEV/HOLDOUT 划分、12 工件与许可证归属说明 |
| p14 | 3744 | 0 | 工件表/协议参数、Yang 原生早停与满预算 `yang_obs_fill` 区分说明 |
| p15 | 2437 | 1 | 实验平台/时序协议与 Figure 3（`fig_v2_2_framework` 方法框架图） |
| p16 | 3307 | 0 | 第 6.1 节 DEV 结果、Table 4（R25 开发集基线全景） |
| p17 | 2720 | 0 | DEV 闭环变体表（跨页表头正确重复）、R23/R24 演进结果 |
| p18 | 3843 | 0 | R29 Yang 阈值敏感性解释、R35 ±20% 参数敏感性、冻结前确认 |
| p19 | 1838 | 0 | 冻结候选 5 种子确认表、冻结理由（斜体排入）、`param_sha256` 摘要 |
| p20 | 1487 | 1 | Figure 4（`fig_v2_4_main_benchmark` 六联主基准图）与图注 |
| p21 | 3659 | 0 | Table 10（spatial 配对检验）、Table 11（stress 配对检验）、留出主结果分析起始 |
| p22 | 2302 | 0 | 留出配对统计解读（−0.0321 CI、行程缩短 40.0%、相对 NBV 不显著且行程略高如实呈现） |
| p23 | 623 | 1 | 整页全宽 Figure 5（`fig_v2_5_qualitative_3d` 3 行 × 4 列真实轨迹与视锥图）与图注；无文字溢出 |
| p24 | 2366 | 1 | Figure 6（`fig_v2_6_closed_loop_pareto` 闭环状态与 Pareto 图）与闭环分析 |
| p25 | 2225 | 1 | 6.6 节 Figure 7（`fig_v2_7_ablation` 森林图，标签间距已修复）与 Table 14（留出消融） |
| p26 | 2532 | 1 | 消融统计解释、跨臂/预算 Figure 8（`fig_v2_8_crossarm_budget`） |
| p27 | 3494 | 0 | R41 跨进程确定性（q_dmax=0.0）与无争抢冷计时 Table 16、运动/安全审计（Table 16 指标） |
| p28 | 4050 | 0 | 局限性条目收尾 + **7. Conclusions**（含诚实的 Yang 满预算覆盖领先、行程代价与 30 次审计口径） |
| p29 | 2382 | 0 | CRediT 占位、利益冲突声明、数据代码可用性（分支与 DOI 待补占位）、生成式 AI 使用声明、基金占位、References [1]–[5] |
| p30 | 2209 | 0 | References [6]–[20]（含 Rückin、Yang TVCG 2026、Zhang OLT 2026、InfoField3D 等），末尾自然结束 |

## 4. 补充材料逐页核查（13 页）

| 页码 | 文本字符 | 主要内容与版面结论 |
|---|---:|---|
| p01 | 2785 | 补充材料标题与说明 + Table S1（冻结 `PlanParams` 32 字段及与旧版差异；跨页表头于 p02 正确重复） |
| p02 | 2455 | Table S1 续表、S2（8 个锁定代码文件 `code_sha256` 与脚本/参数哈希） |
| p03 | 3561 | 计量/天花板/置信定义表（R37 逐件几何与参考天花板） |
| p04 | 3218 | Table S7/S8（R37 逐件有效覆盖与特征覆盖分解） |
| p05 | 3402 | S8 续、Table S9（共同掩码 RMSE 配对统计）与 Table S10 起始（跨页表头于 p06 重复） |
| p06 | 3122 | Table S10 续表（安全审计逐方法计数）、第 4 节开发期研究表 Table S11（R25） |
| p07 | 2859 | 开发期消融/敏感性/早停对照表（R22–R35 汇总） |
| p08 | 2765 | 开发期参数敏感性与天花板归一化表 |
| p09 | 3022 | 跨臂（i10/i7/i5）分臂明细表（R34 DEV 与 R38 HOLDOUT） |
| p10 | 2736 | 消融完整明细与预算曲线（R39/R40）数据表 |
| p11 | 2668 | 第 5 节执行审计、摆放矩阵与参考天花板表（含 R41 冷计时与确定性记录） |
| p12 | 3221 | 逐件明细与协议审计表收尾、表 S20/S21 数据与许可证/哈希索引 |
| p13 | 578 | 补充材料生成式 AI 声明与结尾说明；无孤立标题、无空白尾页 |

## 5. 图件独立目视复检（10 张真实数据 PNG）

已对 `paper/infofield_mif_arm/figures/` 下全部第二轮图件原图逐张 `ViewImage` 检查：
- `graphical_abstract_v2.png`：三栏流程清晰，底部横幅数值（MIF 0.364 vs NBV 0.349 / Yang-fill 0.396，行程 9.9 vs 16.5 rad）与 R37 stress 实测一致；
- `fig_v2_1_motivation.png` 至 `fig_v2_8_crossarm_budget.png`：全部 600 dpi 输出，图例无遮挡、刻度标签清晰、误差棒与 CI 端帽完整、负值/正向符号与正文表 14 完全一致；所有图同时提供 `.pdf`（600 dpi 位图 PDF，非矢量 PDF，已在文档中如实注明）。

## 6. 提交前提示

- 本机未安装 TeX Live / MiKTeX，因此交付 PDF 走 **Word OMML → PDF** 通道（已满足 OLT 对 Word 投稿源文件 + PDF 预览的要求）；`paper.tex` 与 `Supplementary_Information.tex` 已验证 100% 纯 ASCII、令牌闭合、`\bibliography{refs}` 正确，若后续在有 TeX 环境机器上用 `pdflatex` 编译，请运行 `pdflatex → bibtex → pdflatex → pdflatex` 两遍以上以解析交叉引用。
- 投稿前仍需作者填写正文中方括号占位项（作者、单位、通讯邮箱、CRediT、基金号、代码公开仓库 URL/DOI）并确认 AI 使用声明措辞，详见 `DECISIONS_FOR_USER.md`。
