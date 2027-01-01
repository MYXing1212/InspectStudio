# 第三方审稿视角 10 轮审查与整改台账（OLT 投稿包）

> 触发：用户要求“不要看现有任务记录，从完全客观第三方审稿专家角度审核论文，看有什么问题，进行整改，迭代 10 次”，并使用 `research-agent-skills`（`peer-review`、`scientific-writing`、`statistical-consistency-check`、`unslop-academic-writing`、`scientific-visualization`、`academic-plotting`）。
> 范围：不改动 SHA-256 冻结参数（`param_sha256 = 90e96b8303bb94a94…`）与 8 个锁定代码文件，不改动任何实测数值；只处理表述、结构、可读性、口径一致性与审稿可核查性。
> 产物：`scripts/paper_manuscript_v2_content.py`（主稿生成器）、`scripts/paper_manuscript_lib.py`（后置声明区块）、`scripts/paper_manuscript_v2_supp.py`（SI 前言）、`scripts/infofield_v2_figures.py`（Fig. 7 标签）、`paper/infofield_mif_arm/manuscript/*`、`supplementary/*`、`figures/fig_v2_7_ablation.*`。

## 总体结论

10 轮均以“独立审稿人 + 统计一致性核查”推进：第 1–3 轮处理“内部代号/结构/记号定义”这类桌面审稿即可发现的硬伤；第 4–7 轮逐段通读修订机器替换残留、重复括号、语法与章节交叉引用；第 8 轮对 R22–R41 原始 JSON 做独立复算；第 9 轮目检图件并统一图/表标签、改写 cover letter；第 10 轮补报承诺的效应量（rank-biserial r）并完成重建、导出、自动 QA 与目检。

## 逐轮台账

| 轮次 | 审稿发现（Location → Observation → Evidence） | 整改 | 验证 |
|---|---|---|---|
| 1 | 标题/摘要/正文/图注/表格第一列大量内部代号（`Round Rxx`、`HOLDOUT/DEV`、`Cut B/C`、反引号标识符、JSON 文件名、`V2_REF` 等），审稿人无法把这些当作论文术语阅读；安全审计段落被错放到 6.1 首段前。 | 在 `build_manuscript_v2` 末尾新增 `_HUMAN_PAIRS/_HUMAN_RE/_humanise_text/_humanise_blocks` 统一去代号并修语病；把 `safety_para` 移到 Table 8 之后；6.8 节 30 个插值失败改为按原始 JSON 归因（Gain-frontier 基线在 battery_tray 上退化排序回退）。 | 重建后 `manuscript.md` 中 `R\d\d`=0、反引号=0、`HOLDOUT/DEV/Cut B/C`=0（Data availability 内在 R4 单独处理）；`pytest tests/test_infofield_v2_manuscript.py` 通过。 |
| 2 | Table 2（原 R23）含 2 行完全相同配置（圆形 FOV 对滚转不敏感等），读者会怀疑数据复用；Table 5（R27）行标签是内部 mode 名；Table 14 主指标列序把 stress 放在第 3 列，与摘要/结论口径不一致；Table 12 的并列最优无说明；Table 15 标题含轮次；跨臂段落写“of the 3 arms”且行程叙述缺数据。 | 删重复行并加 `note` 解释不变性并说明省略行；`Viewing direction / Surface normal` 可读标签；Table 14 列序改 stress 主指标在前；Table 12 增并列规则注释（car_door/linear_rail 上 Yang 早停未触发，早停/满预算相同）；Table 15 标题去轮次；`_crossarm_narrative` 重写并补 i7/i5/i10 行程实测。 | 表格与 `round_23.json`、`round_27.json`、`round_37.json` 数值逐项吻合。 |
| 3 | 方法节符号未定义或记法不一致：FOV 因子写作 `s_{\mathrm{fov}}(\alpha_x,\alpha_y)` 却未定义角度；切线斜率定义域缺失；半角单位不明；`C_{\mathrm{smooth}}` 未给公式；trust-region 段“不约束会跑远”与上句 4×0.03 rad 自相矛盾；基线清单描述含糊；Nomenclature 缺新引入符号；摘要未明说仿真与“覆盖落后但行程更短”的权衡。 | 修 Eq.(5)(7)(8) 记号与定义域，`C_smooth` 给显式公式与参考尺度；重写 trust-region 段给出量化对照（16×0.1 rad→1.6 rad 经 4×0.03 rad 受限）；基线九条全部重写为可复现描述（含 18 mm 光栅等）；Nomenclature 增 9 个符号；摘要改为“calibrated structured-light simulation / simulated AUBO arms / hash-locked”并先陈述权衡；Highlights 第 4 条同步仿真口径。 | 正文/表/图注无未定义符号；摘要与 6.4 节数值一致。 |
| 4 | 生成器残留原始方法键（`frozen MIF-ARM = 0.3744, nbv = 0.3609…`）；消融叙述输出反引号内部键；跨臂叙述大小写与重复；主基准段括号重复、语法错（"travel is higher than Greedy NBV"）；Data availability 仍写“R00–R21 and R22–R41”和分支名；GenAI 声明残留“[Authors: confirm…]”占位；FOV 基向量段因替换出现重复名词。 | `_budget_narrative`、`_ablation_narrative` 改用显示名（新增 `ABL_LABEL`）；`_crossarm_narrative` 去重复；`_holdout_narrative` 修语法与重复括号；`paper_manuscript_lib.py` 重写 Data availability、删除 GenAI 声明中的作者占位；重写基向量说明（默认世界 z / flange 模式 `y_cam(q_prev)`）。 | 重建后无 `nbv =`、`frozen MIF-ARM =` 等残留；`R\d\d` 仍为 0。 |
| 5 | 5.1–5.3 节机器替换造成冗余括注（"Development (development)"、"shared gate the execution gate"、"(Yang degeneracy NBV)" 等）；4.1 节出现 "binary empirical measurement mask the binary measured-once indicator"；Eq.(13) 仍用 `\texttt{coverage\_state}` 代码标识符；`div_reg` 代码名出现在正文；`\lambda` 保留字未定义；Table 1 标题误写 "touched only after"（应为“锁定后才触碰”）。 | 全部改为自然表达：DEV/HOLDOUT 括注删除、守门句重写、方法条目去重复括注；引入数学符号 `m_{t,i}` 重写 measured-once 定义与 Eq.(13)（两种状态：observed/posterior 与 model）；`\lambda_{\mathrm{div}} = 0.05`；Table 1 标题改 "touched only after parameter locking"。 | `\texttt`=0；`m_{t,i}` 在 Eq.(12)(13)与两处文本一致；重建通过。 |
| 6 | 6.2 节仍见替换残句：`(the full-budget Yang score)` 重复、`A threshold-sensitivity sweep` 句中大写、`(inner refinement off)`、`(the best trust-region setting)`、`(Gaussian prior on)/(off)`；Fig. 3 图注用词 "critiques"；冻结理由中 "the strongest full-budget baseline the full-budget Yang score" 缺括号。 | 修生成器源句并重建：阈值灵敏度改小写并自然衔接；删除重复括注；Fig. 3 图注改 “Two central evaluation questions”；`_HUMAN_PAIRS` 新增 `baseline yang_obs_fill → baseline (the Yang view score at full budget)` 并核验冻结理由整段可读。 | 6.2/6.3 段逐一目读，无重复词；Cited bibliography keys 保持 20（修 Eq. 引用时一度掉到 19，已恢复 Bishop 引用）。 |
| 7 | 6.4 首段 “30 method--regime combinations” 指代不明；6.5 跨臂段三次重复同一句式且 “on 3 of the 3 arms” 生硬；结论写“closed the three specific weaknesses”与 1.3 的六项弱点不一致；局限段缺“离散 11 点安全采样 / 无连续 swept CCD”与“胶囊自碰撞”的口径披露。 | 6.4 改 “all 10 methods and 3 photometric regimes (900 executed trajectories)”；`_crossarm_narrative` 改短句配 `_arm_count_txt()`；结论改“addressed the six weaknesses listed in Section 1.3”；6.9 新增 “Discrete safety sampling” 条目；6.9 原有 n=6 与仿真局限保留。 | 交叉引用 `Sections 6.1/6.4/6.5–6.6/6.7/6.8` 全部与重建后小节编号一致；手动核对无 `Section 6.x` 错指。 |
| 8 | 统计一致性独立复算（不复用生成器）：对 `round_22/24/25/26/27/29/30/31/32/33/34/35/37/38/39/40/41.json` 逐项重算均值、配对差、bootstrap CI、失败计数、计划时间与行程。发现：6.2 节“105 unsafe interior points”只对应 `phys_plus_roll` 单变体（R22 非安全门变体实为 85–155 不等）；Table 16 “Max joint step” 实为各轨迹最大关节步长的均值（MIF 2.014 rad，非 max 2.436）；Table 16 的 ±SD 为总体 SD（ddof=0）。 | 安全审计段改“variants without the full safety gate accumulated 85–155 failing interior points … dropped to 0 once the full safety-gated reference configuration …”。Table 16 列头改 “Mean max joint step (rad)” 并在表题说明口径。 | 独立脚本复算：R37 stress 0.3640 vs Yang fill 0.3961、Δ −0.0321、CI≈[−0.0564,−0.0048]、行程 9.93 vs 16.55 rad、GUM 0.0499 vs 0.0569 mm、30 个插值失败全来自 gain_frontier@battery_tray（nominal/spatial/stress 各 5 seeds×2 点）；R38 跨臂、R39 消融 11 项、R40 五档预算、R29 阈值扫描 12 组、R31/R32/R33/R35/R34/R41 数值全部与正文/表格一致（仅个别末位按 0.0001 舍入差）。 |
| 9 | 9 张图逐一目检（Fig. 1–8、GA）：数值、配色、截断轴与图注一致；但 Fig. 7 消融标签（如 “task-only field (no meas. quality)”、“w/o Gaussian prior”）与 Table 14 对应行名称不一致，审稿人需自行配对。Cover letter 仍称“raw round logs”、未给出仿真范围声明。 | `scripts/infofield_v2_figures.py` 的 Fig. 7 `lbl_map` 改为与 Table 14 完全一致的 11 个标签并仅重绘 Fig. 7（PNG/PDF）；cover letter 改为“raw experiment logs”，加入“Results are simulation-based…”句与覆盖权衡陈述。 | 重绘后目检 Fig. 7 无截断标签；重建同步 `manuscript/figures/fig_v2_7_ablation.*`。 |
| 10 | 5.5 节承诺报告 “rank-biserial correlation 与 Cliff's δ”，但正文表 10/11 只有 W/L 与 CI（Cliff's δ 无处可查）；SI 前言的 `R22–R41` / `mif_arm_frozen` 等内部符号与正文去代号后不一致却无说明。 | Table 10/11 新增 `Rank-biserial r` 列（取自 `V2Ctx.paired()` 的 `rank_biserial`，正=偏向 MIF-ARM），图注说明 W/L 与 r 的口径；5.5 第 (4) 条改述实际报告的效应量与 W/L（不再承诺未报告的 Cliff's δ）；SI 前言加“内部轮次/配置键保留以便追溯，正文用描述名”说明。 | Table 10/11 显示 r 列（如 stress vs Yang fill −0.83，vs Feature FMQ +1.00）；5.5 与表一致；重建、Word→PDF 导出、QA、目检完成。 |

## 第 10 轮后的构建与门禁（2027-01-01）

- 重建：`PYTHONPATH=".;scripts;python" ./.venv/Scripts/python.exe scripts/infofield_paper_build_manuscript_v2.py --skip-analysis` → tex 828 行、MD ≈14,734 词、9 图、16 表、18 公式、20 引用、21 SI 表。
- 导出：`scripts/run_word_pdf_export.py` → 主稿 PDF **32 页**（A4，约 2.53 MB）、SI PDF **13 页**（约 0.91 MB）。
- 自动 QA（`E:/tmp/qa_v2_pdf.py`）：`paper.tex` 非 ASCII = `[]`；未解析 `{{…}}` = 0；`nan/NaN` = 0；`Table Table/Fig. Fig./Eq. Eq.` = 0；公式占位页 = 0；越界文本块 = 0（主稿/SI 均 0）；Highlights 5 条 65–71 字符。
- 目检：p1（题名/摘要/Highlights）、p4（1.3/1.4）、p22（Table 10/11 含 r 列）、p25（Fig. 7 + Table 14）、p28（6.9 局限）、p29（结论/声明/Data availability）。
- 测试：`pytest tests/test_infofield_v2_manuscript.py tests/test_infofield_v2.py tests/test_t83_paper_figures.py tests/test_infofield_bc.py` → **60 passed**；全仓库全量回归 `./.venv/Scripts/python.exe -m pytest -q` → **2801 passed, 3 skipped, 0 failed**（175.84 s；`_StubV2Ctx` 无 `rank_biserial` 键的失败已通过生成器容错修复）。

## 仍需作者完成 / 未能自动消除的事项（非本轮引入）

1. 作者信息、单位、通讯邮箱、CRediT 分工、基金号、repository URL 与 archival DOI 仍为占位（`[Author 1]` 等），属投稿前必须由作者填写的内容。
2. 真实结构光设备与样件的物理实验验证仍是本稿最大外推限制（已在摘要、6.9、结论与 cover letter 中一致声明）。
3. 冻结参数、8 个锁定代码文件 SHA-256 与所有数据均未改动。
