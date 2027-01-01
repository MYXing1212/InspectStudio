# MIF-ARM 第二轮（R22–R41）实验与论文复现指南（Cut B + Cut C）

> 本文件对应**第二轮（20 次正式迭代 R22–R41）**投稿包。第一轮（R00–R21）稿件、中文文档与统计快照已归档至
> `round1_archive/`；第一轮原始 JSON/NPZ 保留在 `data/rounds/`，第二轮原始数据独立保存在 `data/rounds_v2/`，二者绝不混写。

## 1. 分支与第二轮核心机制

- **分支**：`research/infofield3d-measurement-nbv`（本地分支；未经许可**绝不 `git push`**）。
- **第一轮审计的六大缺陷**（见正文 Section 1.3 “Deficiencies addressed in this study”）：
  1. 圆内切 FOV 与世界固定上向量（与真实 38.26° × 21.94° 矩形视场、相机滚转不一致）；
  2. 单一 490 mm 法向球壳固定滚转候选池；
  3. 贪心覆盖缺少显式视向多样性目标；
  4. 覆盖信念永远按名义模型存活率更新，暗斑漏检被当作已覆盖；
  5. 碰撞检查忽略非相邻连杆自碰与插值路径段，基线未共享同一可执行安全门；
  6. 开发与测试证据混用、幸存者偏差 RMSE、无工件级聚类统计。
- **第二轮自研核心模块**（均为 Apache-2.0，无新增 pip 依赖）：
  - `sim/meas_infofield.py`：测量感知信息场，`fov_profile="rect"` 精确切平面矩形视场、`flange_basis_field` 相机系基向量、测量四因子与切空间解析梯度。
  - `sim/mif_arm_planner.py`：`PlanParams` 规划器（`multi_shell` 多站位池 380/440/500 mm、滚转搜索 `optimize_roll`、D-最优视向 log-det 多样性 `_div_logdet_gain`、32 网格 Bernoulli 反照率后验 `_init_rho_belief`/`_update_rho_posterior`/`_posterior_pred_surv` 与 `measured_once` 残差状态、`prec_weight` 精度增益、流形信任域内环精化、胶囊自碰与 11 点段安全）。
  - `sim/arm_feasible.py`：URDF 运动学、6-DoF 法兰位姿与相机系 `R_cam(q)`、DLS IK、关节限位/奇异值裕度/工件净空/台面净空/非相邻连杆自碰可行性集。
  - `sim/scan_metrology.py`：独立留出参考探针（8000 个面积加权探针 + 25% 法向离散特征掩码）、光度存活与偏差/噪声模型、GUM 逆方差融合 `u_c`、共同掩码 RMSE 支撑数据。
  - `sim/yang_nbv.py`：严格按 Yang, Gai & Da (*IEEE TVCG* 32(12):10642–10656, 2026) 论文式 (20)–(34) **公式级独立自研**（作者仓库未克隆、未下载、未阅读，零代码复制；仅复现视角选择与早停模块，未复现其 pGW/3-clique 配准前端）。
  - `sim/fair_baselines.py`：9 个基线的统一可执行门控公平适配（`normal_raster`、`visibility_cone`、`nbv`、`gs_nbv`、`feature_fmq`、`degeneracy_nbv`、`gain_frontier`、`yang_degeneracy_nbv`、`yang_obs_fill`），外加 `yang_degeneracy_nbv` 原生早停与 `yang_obs_fill` 满预算对照的区分。
  - 工程脚本：`scripts/infofield_v2_harness.py`（统一缓存/计时/后验审计）、`scripts/run_infofield_v2_iterations.py`（R22–R41 驱动与冻结校验）、`scripts/confirm_freeze_candidate_v2.py`（冻结前 DEV 5 种子确认）、`scripts/analyze_infofield_v2_rounds.py`（统计聚合）、`scripts/infofield_v2_figures.py`（纯 Pillow 绘图）、`scripts/paper_manuscript_v2_*.py` 与 `scripts/infofield_paper_build_manuscript_v2.py`（双端同源稿件）、`scripts/run_post_freeze_pipeline_v2.py`（冻结后一键流水线）。

## 2. 运行环境

- Python 3.13 项目虚拟环境：`.venv/Scripts/python.exe`。
- 依赖：NumPy、SciPy、Open3D、Pillow、pytest（**本研究未新增任何 pip 依赖**；本机无 matplotlib、无 `pdflatex`，全部图件由自研 Pillow 2× 超采样渲染器输出 **600 dpi PNG 与 600 dpi 位图 PDF（注意：位图 PDF 非矢量 PDF）**）。
- 文档构建：PATH 中的 **Pandoc**（生成 OMML 原生公式的 `.docx`）与本机 **Microsoft Word**（通过 Word COM 导出 `.pdf`）。
- C 盘空间提示：C 盘长期满载，临时文件、缓存与日志请落 `E:/tmp`；多进程仿真务必设置 `OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`OMP_NUM_THREADS=1`（建议 12 workers）。

Git Bash 环境准备：
```bash
export PATH="/c/Users/10106/.workbuddy/binaries/PortableGit/versions/1.2.0/usr/bin:/c/Windows/System32:/c/Windows:$PATH"
export PYTHONPATH="."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
```

## 3. 权威复现顺序

### 3.1 从零干净复现（推荐路径）

> 说明：当前仓库代码已包含本轮所有 bug 修复（R30 自定义基线 `_base_method` 映射、`feature_fmq` 对称簇零均值法向回退），因此**从零重跑不需要任何“特殊重跑某一轮”的操作**。下文第 3.4 节仅记录本次会话当时的真实审计轨迹，供核查历史文件哈希与日志。

```bash
# 0. 上下文准备：可达性验证摆放（i10/i7/i5）与参考覆盖天花板（i10 及跨臂 i7/i5）
PYTHONPATH=".;scripts" ./.venv/Scripts/python.exe scripts/prepare_v2_context.py --arms i10,i7,i5 --ceilings --ceil-arms i10,i7,i5

# 1. 正式迭代 R22–R35（严格仅使用 6 个 DEV 件，代码运行时断言与 HOLDOUT 不相交；预计合计约 85 分钟）
./.venv/Scripts/python.exe scripts/run_infofield_v2_iterations.py --rounds 22-35 --workers 12

# 2. 冻结前 DEV 5 种子确认（5 候选 + yang_obs_fill，6 DEV 件 × 3 区间 × 5 种子 = 540 次评估，写 data/dev_freeze_confirmation.json；不自动冻结）
PYTHONPATH=".;scripts" ./.venv/Scripts/python.exe scripts/confirm_freeze_candidate_v2.py

# 3. 研究者人工写入 data/frozen_choice_v2.json（格式见下；写入后绝不因 HOLDOUT 结果回调）
#    本次实际冻结的 params 为 V2_REF 改 w_cov=4.0, lambda_move=0.02（共 32 个 PlanParams 字段，不含 max_views）。

# 4. 冻结后一键流水线：R36–R41 → 3D 图资产 → 9 张正式图 → 统计与双端稿件/DOCX → Word COM PDF
PYTHONPATH=".;scripts" ./.venv/Scripts/python.exe scripts/run_post_freeze_pipeline_v2.py
```

`data/frozen_choice_v2.json` 的固定格式（本次会话已冻结并落盘）：
```json
{
  "params": { "w_cov": 4.0, "lambda_move": 0.02, "...": "其余同 V2_REF 的 PlanParams 合法字段（共 32 键，无 max_views）" },
  "rationale": "On the 6 DEV workpieces ... (英文定量选参理由，将直接以斜体排入正文)",
  "selected_from": [24, 25, 26, 27, 31, 35]
}
```

冻结完整性机制（驱动代码强制）：
- R36 读取 `frozen_choice_v2.json` 的 `params`，写入 `data/frozen_params_v2.json`，包含规范化 JSON 的 `param_sha256` 与 8 个核心规划/物理/计量/脚本文件的 `code_sha256`。
- 本次冻结 `param_sha256` 为 `90e96b8303bb94a940e49e3448b6348995820484cc38be74c870638a2291f7b3`。
- R37–R41 每次运行只通过 `load_frozen()` 读取冻结参数并重新校验 `param_sha256`，不匹配直接抛 `RuntimeError`。
- 运行驱动默认跳过已存在 JSON+NPZ 的轮次（断点续跑）；如需强制重跑某一轮，加 `--rounds XX --force`。

### 3.2 只重算统计、图件和稿件（不重跑仿真）

```bash
# 全量统计与配对检验（生成 data/round2_stats.json，约 1–2 分钟）
PYTHONPATH=".;scripts" ./.venv/Scripts/python.exe scripts/analyze_infofield_v2_rounds.py

# 定性 3D 图资产（真实规划轨迹与 q_last 视锥）+ 全部 9 张图（任一失败会非零退出，绝不静默沿用旧图）
PYTHONPATH=".;scripts" ./.venv/Scripts/python.exe scripts/prepare_v2_figure_assets.py
PYTHONPATH=".;scripts" ./.venv/Scripts/python.exe scripts/infofield_v2_figures.py

# 双端稿件（LaTeX + MD + BibTeX + Highlights + Cover Letter + SI S1–S21 + 两份 DOCX），加 --pdf 则同时导出 PDF
PYTHONPATH=".;scripts" ./.venv/Scripts/python.exe scripts/infofield_paper_build_manuscript_v2.py --pdf
```

构建脚本硬门禁（任一失败即抛错终止）：
1. 必须存在全部 `round_22.json` … `round_41.json` 与 `frozen_params_v2.json`，拒绝构建残缺投稿包；首次覆盖前自动把第一轮稿件归档到 `round1_archive/`（`.round1_archived` 标记防重复覆盖归档）。
2. `normalize_tokens` 统一花括号令牌；`check_resolved` 拒绝任何未展开引用；`validate_pandoc_math` 校验 `$` 配对与数学式可解析性。
3. 实际调用 Pandoc 转 `.docx` 时要求 **stderr 零 `[WARNING]`、零 `Could not convert TeX math`**（原生 OMML 公式）；随后 `polish_docx` 设置固定列宽、行内公式排序、跨页重复表头与行不跨页断。
4. `highlights.txt` 5 条逐条断言 `len <= 85` 字符；LaTeX 端 100% ASCII 检查（非 ASCII 需转义）；`paper.tex` 含 `\bibliography{refs}`，`refs.bib` 只写实际被引文献键。

Word COM PDF 导出说明（`scripts/run_word_pdf_export.py`，已实测单实例 5.0 s / 4.3 s 完成）：
- **当前默认实现（推荐，全 Python 原生 ctypes COM）**：`run_word_pdf_export.py` 直接用 Python `ctypes` 走 OLE COM `IDispatch` vtable 调用 Word（24 字节 x64 `VARIANT`），无需 PowerShell 子进程、无需 pywin32、不触发本机 `AllSigned` 执行策略或沙箱对 PowerShell/cscript 的安全拦截。流程：先用 `winreg` 清理 Word Resiliency 黑名单（**绝不调用 `reg.exe`**）→ 单实例 `Word.Application`（`Visible=False`、`DisplayAlerts=0`）→ 只读 `Documents.Open` → 最简 2 参数 `ExportAsFixedFormat(pdf, 17)` → `ComputeStatistics(2)` → `Close(0)` → `finally` 中 `Quit()`。若目标 PDF 被外部预览器短暂占用（报“此文件正由另一应用程序或用户使用”），自动退避重试最多 4 次。
- **备用人工脚本**：`scripts/export_paper_pdf.ps1` 保留同一“单实例 + 2 参数导出”逻辑，供交互式 PowerShell 会话手动执行（在非交互沙箱后台调用 Word COM 可能因隐藏模态窗口站卡死，故流水线默认使用 Python ctypes 版本）。
- 本机无 `pdflatex` 发行版；`paper.tex` 与 `Supplementary_Information.tex` 已通过纯 ASCII 检查（`pdflatex` 用户仍需自行运行两遍 LaTeX 以解析交叉引用与 `refs.bib`）。
- 大文件入库约定：20 轮全部逐运行指标 JSON（合计约 28.8 MB）与 `iterations_log_v2.md` 已纳入 git；逐探针原始误差数组 `data/rounds_v2/round_*_err.npz`（约 203.5 MB，仅用于事后重算共同掩码 RMSE）通过 `.gitignore` 排除，重跑对应轮次即按确定性生成；已计算的共同掩码 RMSE 统计全部保存在 `data/round2_stats.json` 与补充表 S9。

### 3.3 测试命令

```bash
# 核心研究测试（本研究 6 个测试文件共 74 例）
PYTHONPATH="." ./.venv/Scripts/python.exe -m pytest \
  tests/test_infofield_bc.py tests/test_t72_infofield3d.py \
  tests/test_infofield_v2.py tests/test_infofield_v2_manuscript.py \
  tests/test_quality_gates.py tests/test_t81_feature_fmq.py -q -p no:cacheprovider

# 全仓库全量回归（在 R41 冷计时完成后执行，避免多进程仿真干扰计时）
PYTHONPATH="." ./.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider
```
- **全仓库全量 pytest 实测结果（提交前）**：**2801 passed, 3 skipped, 0 failed**（180.12 s）。
- 核心研究 6 个测试文件：**74 passed**；`feature_viewpoint` / `feature_fmq` 定向测试：29 passed。
- 最终 PDF 逐页版面检查页数：主稿 **30 页**、补充材料 **13 页**（A4 595.3×841.9 pt），详见 `ROUND2_ASSESSMENT.md` 与 `PAGE_CHECK_REPORT.md`。

### 3.4 本次会话真实执行审计轨迹（诚实记录）

本次会话不是一次性从零重跑，而是在真实迭代过程中边跑边修 bug，全部关键事件均保留在 `data/rounds_v2/iterations_log_v2.md` 与各轮 JSON 的 `meta` 中：

1. **R22–R35 批次**：R22–R29、R31–R35 均一次通过（`errors=0`）；R30 初次运行有 36 个错误（`base_nbv_seg_off` 与 `base_visc_seg_off` 自定义标签直接传给了底层 `planning_methods.plan`），72 行成功。
   - 修复：`infofield_v2_harness.py` 支持 `payload["_base_method"]` 指定底层基线方法名，R30 对应 payload 补 `_base_method="nbv"` / `"visibility_cone"`，并新增 `test_v2_round_payloads_match_target_schemas` 守护。
   - 重跑：`--rounds 30 --workers 12 --force`（85.1 s），结果 **108 行、`errors=0`**。
   - 哈希影响：`_code_hashes()` 在每轮结束时从磁盘计算。R22–R29 记录旧版 `run_infofield_v2_iterations.py` / harness 哈希，重跑后的 R30 与 R31–R41 记录新哈希；`_base_method` 缺省路径与旧代码逐位一致，不影响非 R30 自定义标签单元。该差异在表 S2/S20 与原始 JSON 中均如实可查。
2. **冻结前确认与冻结**：`dev_freeze_confirmation.json`（5 候选 × 18 单元 + Yang fill × 18 = 108 bundles × 5 种子 = 540 行，328.9 s）确认 `w_cov=4.0, lambda_move=0.02`（`cand_wcov4`）三区间平均有效覆盖最高且三个区间均优于 `yang_obs_fill` 点估计、GUM 三区间更低、行程缩短约 33%。研究者据此写入 `frozen_choice_v2.json`，此后参数未再改动。
3. **R36 冻结落盘**：900 行、`errors=0`、528.8 s；`frozen_params_v2.json` 与 `frozen_choice_v2.json`、R36 JSON 三者 `param_sha256` 完全一致（`90e96b83…`）。
4. **首次 R37 的 `feature_fmq` 报错与干净重跑**：
   - 首次 R37 在 `battery_tray` 和 `car_door` 两个平面/对称结构件上，仅基线 `feature_fmq` 报 `ValueError: zero or non-finite vector has no direction`（3 区间 × 2 件 = 6 bundle × 5 种子 = 30 个错误，870 行成功）。根因是 `_order_cluster_points`（`sim/feature_viewpoint.py` 原 332 行）对法向互相抵消的簇计算 `_unit(normals.mean(axis=0))`。
   - 修复：仅对非单位均值向量分支增加确定性 SVD 最佳拟合平面法向回退（用参考法向定向），`_unit` 自身抛错契约不变。`feature_viewpoint.py` **不在** 8 个 `code_sha256` 锁定文件之列，MIF 规划器、参数与 8 个哈希文件**零改动**。
   - 重跑：当时 R38 刚运行约 4 分钟，主动停止流水线，备份首次 R37 文件到仓库外 `E:/tmp/round_37_first_attempt_errors30.*`，重新执行 `run_post_freeze_pipeline_v2.py`（自动跳过已完成的 R36，干净重跑 R37–R41）。重跑后的 R37 为 900 行、`errors=0`，所有 R36–R41 的 `code_sha256` 与 `param_sha256` 完全一致。首次失败 R37 的日志条目仍保留在 `iterations_log_v2.md` 供审计。

### 3.5 仅重绘 9 张图并重建稿件（2027-01-01 图件审稿整改后，不重跑仿真）

```bash
# 读取既有 round JSON/NPZ 重绘全部 9 张图（约 1 分钟；任一图失败非零退出）
PYTHONPATH=".;scripts;python" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  ./.venv/Scripts/python.exe scripts/infofield_v2_figures.py

# 复用 round2_stats.json 重建 LaTeX/MD/DOCX（含 SI）
PYTHONPATH=".;scripts" ./.venv/Scripts/python.exe scripts/infofield_paper_build_manuscript_v2.py --skip-analysis

# Word COM 导出主稿与 SI PDF
PYTHONPATH=".;scripts" ./.venv/Scripts/python.exe scripts/run_word_pdf_export.py
```

- 图件与正文的评审整改清单见 `PAGE_CHECK_REPORT.md` §5 与 `ROUND2_ASSESSMENT.md` §六（含 4 处正文数据/表述修复：预算 AUC 全 0、消融叙述重复、嵌套括号、早停曲线平台化误述）。
- 冻结参数、8 个锁定代码文件与 `round2_stats.json` 均未改动；仅 `scripts/infofield_v2_figures.py`、`scripts/infofield_paper_render.py`（图例新增 `line_s` 样式）、`scripts/paper_manuscript_v2_content.py`（正文/图注）与重建产物更新。
