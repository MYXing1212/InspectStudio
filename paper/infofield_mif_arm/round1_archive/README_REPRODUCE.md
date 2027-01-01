# MIF-ARM 实验与论文复现指南（Cut B + Cut C）

## 1. 代码与分支位置

- **分支**：`research/infofield3d-measurement-nbv`（本地分支；是否推送远端待用户确认）。
- **核心自研模块**（`sim/`）：
  - `sim/meas_infofield.py`：测量感知信息场（MIF），视点位姿 $(\mathbf{x},\mathbf{a})$ 上的连续可微响应 $J(\mathbf{x},\mathbf{a})$、测量质量四因子 $q_s$、广义 Beer–Lambert 透射率与切空间解析梯度；`task_only` 模式与上游 InfoField3D 严格等价（`rel_tol=1e-8`）。
  - `sim/mif_arm_planner.py`：内外环机械臂流形规划器（候选池 + Stage-1 IK 绑定 + 固定界外环评分 + 流形内环路径精化与检查点单调保证 + 模型/观测混合反馈信念 + 高斯几何密度先验）以及反事实 `plan_posthoc`。
  - `sim/arm_feasible.py`：URDF 机械臂运动学、5-DoF DLS IK（放开传感器视轴滚转）、关节限位与 $50$ 奇异值裕度、连杆-工件净空（≥45 mm）和台面净空（≥15 mm）可行性集。
  - `sim/scan_metrology.py`：独立结构光几何可见性、台面下表面不可观测约束、光度丢失（按局部反照率）与高斯误差/偏置模型、GUM 逆方差融合与独立留出探针指标。
- **测试**：`tests/test_infofield_bc.py` 及上游等价回归 `tests/test_t72_infofield3d.py`。

## 2. 运行环境

- Python 3.13 项目虚拟环境：`.venv\Scripts\python.exe`（仓库根目录下）。
- 依赖：项目既有依赖（NumPy、SciPy、Open3D、Pillow、matplotlib/Pillow 绘图栈等），**本研究未新增任何 pip 依赖**。
- 文档导出依赖：系统 PATH 中的 **Pandoc** 和本机 **Microsoft Word**（用于 Word COM 导出 DOCX/PDF）。
- C 盘空间提示：临时文件与缓存尽量放到 `E:` 盘（`E:/tmp`）。

环境变量约定（Git Bash）：
```bash
export PATH="/c/Users/10106/.workbuddy/binaries/PortableGit/versions/1.2.0/usr/bin:/c/Windows/System32:/c/Windows:$PATH"
# 纯 pytest / sim 测试用 PYTHONPATH="."
# 直接跑 scripts/ 下的研究脚本时，若脚本内部依赖 scripts/ 同级导入，用 PYTHONPATH=".;scripts"
export PYTHONPATH="."
```

## 3. 复现顺序

> 说明：20 轮正式迭代（R02–R21）与预实验审计（R00–R01）的完整原始结果已保存在
> `paper/infofield_mif_arm/data/rounds/round_00.json` … `round_21.json`，统计与补充实验结果已存盘。
> 若只重算统计表和论文，无需重跑全部仿真，直接执行第 3.4–3.6 步即可。

### 3.1 算法回归测试（约 3 秒）
```bash
PYTHONPATH="." ./.venv/Scripts/python.exe -m pytest tests/test_infofield_bc.py tests/test_t72_infofield3d.py -q
# 预期：24 passed
```

### 3.2 实验主驱动（如需从零重跑仿真，耗时较长，可后台分批跑）
| 脚本 | 内容 | 对应产出 |
|---|---|---|
| `scripts/run_infofield_bc_study.py` | 正式 20 轮（R02–R21）迭代主研究（每轮 6 件 × 5 种子，含 R20 主基准与 R21 消融） | `data/rounds/round_*.json` |
| `scripts/run_infofield_bc_extra.py` | 预算扫描（K∈{4,6,8,10}）、5 场景空间反照率失配、R14/R15 参数敏感性等补充实验 | `data/supp_*.json` |
| `scripts/run_infofield_bc_supplement.py` | 跨臂（i7、i5 与 i10 共同开发件）、后验反事实补齐等补充验证 | 写入 `data/` 补充 JSON |
| `scripts/run_infofield_nominal_fb.py` | 名义均匀反照率下的反馈源对照（排除反馈差异被反照率混淆） | `data/supp_nominal_fb.json` |

具体每轮迭代的设计变更与回退理由见 `data/iterations_log.md` 和论文第 6.7 节及表 13。

### 3.3 统计与事实汇总
```bash
PYTHONPATH=".;scripts" ./.venv/Scripts/python.exe scripts/infofield_paper_stats.py
PYTHONPATH=".;scripts" ./.venv/Scripts/python.exe scripts/infofield_paper_extra_facts.py
```
产出：`data/paper_stats.json`（所有均值/SD、配对 Wilcoxon–Holm、95% CI 等）、`data/paper_extra_facts.json`（精确 AABB、安全净空汇总、posthoc 拒绝计数、6 工件级聚合 n=6 稳健性检验、R08 精度权重、R20/R21 确定性最大差等）与 `data/table_*.csv`。

### 3.4 论文配图（600 dpi PNG + 矢量 PDF）
```bash
PYTHONPATH=".;scripts" ./.venv/Scripts/python.exe scripts/infofield_paper_figures.py
```
`infofield_paper_figures.py` 是唯一总入口（内部调用 `infofield_paper_figures_a.py`、`infofield_paper_figures_b.py` 以及自研 Pillow 绘图工具库 `infofield_paper_render.py`），一次性生成 Graphical Abstract 和 Fig. 1–Fig. 8。输出位于 `paper/infofield_mif_arm/figures/`（每张均有高清 `.png` 与矢量 `.pdf`）。

### 3.5 构建双端同源稿件（LaTeX + Markdown + DOCX + BibTeX + Highlights + Cover Letter + 补充材料）
```bash
PYTHONPATH=".;scripts" ./.venv/Scripts/python.exe scripts/infofield_paper_build_manuscript.py
```
该脚本做了以下工作并设有硬门禁（任一不过即抛错终止）：
1. 单一 Python 块模型（`H, P, ITEMS, EQ, FIG, TAB`）渲染两套输出：
   - `manuscript/paper.tex`（Elsevier `elsarticle` preprint 版，100% 纯 ASCII，宽表 `\resizebox`）+ `manuscript/refs.bib`（18 条被引文献）；
   - `manuscript/manuscript.md` → Pandoc（`markdown+tex_math_dollars`）→ `manuscript/MIF_ARM_Manuscript.docx`（公式为 Word 原生 OMML，嵌入 2400 px 高清位图）；
   - `supplementary/Supplementary_Information.{md,tex,docx}`（表 S1–S7，编号独立为 S 前缀）；
   - `manuscript/highlights.txt`（5 条，均 ≤85 字符）与 `manuscript/cover_letter.md`。
2. 门禁检查：`validate_pandoc_math`（模拟 Pandoc `tex_math_dollars` 规则查未配对 `$`）、`check_resolved`（查未展开引用令牌）、Pandoc stderr 零 `[WARNING]` 且零 `Could not convert TeX math`、`polish_docx` 固定列宽 + 单元格内联 8.5 pt OMML 数学 + 跨页重复表头 + 行不跨页断 + ECMA-376 属性子元素排序。

### 3.6 导出 PDF（Word COM）
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/export_paper_pdf.ps1
```
- 产物：`manuscript/MIF_ARM_Manuscript.pdf`（34 页）和 `supplementary/Supplementary_Information.pdf`（5 页）。
- 脚本按**每个文件独立新建 Word 实例、只读打开（不生成 `~$` 锁文件、不改写 DOCX）、正常 `Quit()`** 方式导出。
- 故障排查备忘（本机实测总结，供复现时避坑）：
  1. **绝不要在中途用 `taskkill /F` 强杀正在打开稿件的 Word 进程**：强杀会让 Word 把该路径的 `.docx` 写入注册表 `HKCU\Software\Microsoft\Office\16.0\Word\Resiliency\DisabledItems`（崩溃黑名单），下次打开时弹出“上次打开…出现严重错误。是否仍要打开它？”模态框导致后台 COM 无限挂起。若曾被强杀，先优雅关闭残留 `WINWORD`（`taskkill /IM WINWORD.EXE`），再用 `winreg` 仅删除指向本稿件路径的 `DisabledItems` 值并清理目录下 `~$*` 锁文件。
  2. PowerShell 5.1 中关闭 Word 用 `$word.Quit()`（不要传位置参数 `Quit(0)`，否则触发 ref 参数异常）。
  3. 不要对文档大范围插入 `keepNext`（连续多图/多表 + 标题链会导致 Word 分页引擎长时间死循环）；本文表格固定列宽已保证单行数值不换行，若个别表题跨页分离可在 Word COM 中对对应标题段设置一次 `ParagraphFormat.PageBreakBefore = $true` 后导出。

## 4. 数据可核查性（确定性）

- 冻结配置快照：`data/frozen_params.json`（`PlanParams` 56 项、`MeasFieldParams`、`MetrologyConfig` 全部默认值）。
- 确定性验证：R20/R21 同种子重复运行的全部受检指标最大绝对差已记录于 `paper_extra_facts.json`（`determinism_r20_r21_*`）。
