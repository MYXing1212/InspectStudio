# 投稿包版面与完整性检查报告（最终版）

检查对象（均位于 `paper/infofield_mif_arm/`）：
- `manuscript/MIF_ARM_Manuscript.pdf`（**34 页**）
- `manuscript/MIF_ARM_Manuscript.docx`（由 Pandoc 生成并经 `polish_docx` 排版优化）
- `manuscript/paper.tex` + `manuscript/refs.bib`（Elsevier `elsarticle` 模板源码）
- `supplementary/Supplementary_Information.pdf`（**5 页**）

## 1. 自动化门禁结果

| 检查项 | 结果 |
|---|---|
| Pandoc 转换警告（`[WARNING]` / `Could not convert TeX math`） | **0**（构建脚本硬门禁，非零即终止） |
| 正文未展开引用令牌（`{fig:...}` / `{eq:...}` / `{{...}}`） | **0**（允许 LaTeX 原生 `\ref{...}` / `\label{...}`） |
| 交叉引用异常字符串（`Eq. (Eq.` / `Fig. Fig.` / `Table Table` / `Table ?` / `Eq. (?)`） | **0** |
| LaTeX `paper.tex` 非 ASCII 字符 | **0**（全部转为原生 LaTeX 命令） |
| LaTeX 未定义 `\ref` 标签 | **0**（23 个编号公式、9 个图环境含 Graphical Abstract、13 个正文表格标签全部闭合） |
| 引用文献与 `refs.bib` 一致性 | 正文 `\cite` 键集合与 `refs.bib` 键集合**完全相等**（18 条真实文献，无多余、无缺失） |
| 正文图表引用完整性 | 图 **1–8**、表 **1–13** 均在正文中有显式引用，且编号由构建脚本统一分配（图注/表注与正文一致） |
| 主文档 OMML 公式节点 | 上一构建核对主文档 600+ OMML 数学节点，公式编号 `(1)`–`(23)` 齐全；补充材料表格内数值/符号亦为 OMML |
| Highlights 长度限制 | 5 条字符数分别为 **77 / 74 / 74 / 72 / 71**，全部满足 Elsevier ≤85 字符要求 |

## 2. 逐页视觉抽查与问题闭环

用 PyMuPDF 将全部 PDF 页面渲染为位图，对全部页面拼图（6 页/张 contact sheet）逐张检查，并对关键页做高 DPI 单页放大核对：

1. **Fig. 3 亮绿色竖带伪影（已解决）**：
   - 原因：Word 硬件图形加速对 4200 px 超大 PNG 光栅化的伪影（源图与嵌入 DOCX 的媒体文件 MD5 与原图一致，`document.xml` 无异常颜色）。
   - 措施：嵌入 DOCX 的位图统一缩至 **2400 px**（A4 页宽下约 300 dpi），LaTeX 源码仍引用原矢量 PDF；同时 `polish_docx` 将表格单元格内的 `oMathPara` 显示公式包裹解包为内联 `oMath`。
   - 复核：**第 12 页**（Figure 2 + Figure 3 同页）干净无绿带，曲线、图例、文字清晰。
2. **摘要与公式排版（已复核）**：第 1 页摘要中的 `p_Holm`、科学计数法 `7.1×10⁻⁵`、正体/斜体与上下标全部正常，无相邻 `$$` 引起的斜体乱码串；第 6–12 页公式（含 Beer–Lambert 透射、切空间梯度、外环评分、高斯置信度、存活概率与 GUM 融合）排版整齐。
3. **宽表挤压与 `mean ± SD` 断行（已解决）**：
   - 原因：Pandoc 管道表按源码字符比例给列宽，且将 `$0.5242 \pm 0.0704$` 生成为 `<m:oMathPara>` 显示公式段落；Word 对显示公式默认按二元运算符折行居中，且数学字号未随表内文字降为 8.5 pt。
   - 措施：`polish_docx` 改为固定表格布局（`tblLayout=fixed`），按各列内容估算宽度做带水填公平分配并同时写入 `tblGrid` 与 `tcW`；表内左右边距缩至 72 twips；所有单元格 `w:r` 与 `m:r` 及段落标记 `rPr` 均设为 8.5 pt（`w:sz=17`）。
   - 复核：**第 19 页 Table 4** 全部 8 行方法在同一页显示，`0.5242 ± 0.0704` 等双值与正文同为 8.5 pt 且单行完整不换行；`Views` 列不再折行（不出现 `10. / 00`）。
4. **跨页表头与孤儿标题检查（最终复核通过）**：
   - 所有表格开启 `tblHeader` 表头跨页重复与 `cantSplit` 行内不断开。
   - 最终落盘 PDF 用脚本逐页检测所有 `Table N.` / `Table SN.` 标题与同页表格首行绑定情况：主文档 13 张表、补充材料 `Table S1`–`Table S7` 均 **orphans = 0**（无“页底只有表题、表格翻到下一页”现象）。
5. **补充材料编号去重**：原构建中补充表题出现 `Table 1. Table S1.` 双重编号，已修正为 `Table S1.`–`Table S7.`，LaTeX 补充材料同步使用 `\thetable = S\arabic{table}`，正文对 `Supplementary Table S4` 的引用与实际表号一致。
6. **参考文献与声明段**：第 33–34 页 Conclusion、CRediT、Competing Interest、Data and code availability、生成式 AI 声明模板、Funding 占位和 18 条参考文献均完整可读（第 34 页收尾无截断）。其中作者、单位、基金与代码 DOI 为有意保留的方括号占位符，待用户确认后填入（见 `DECISIONS_FOR_USER.md` 决策 5）。

## 3. 静态 LaTeX 检查与限制说明

- `paper.tex` 已通过括号配对、非 ASCII、`\ref`/`\label` 闭合与 `.bib` 键匹配静态校验。
- 本机未确认安装完整 TeX Live + `elsarticle.cls` 环境，因此 **LaTeX 源码未在本机用 pdflatex 实际编译**；可执行 PDF 以 Word COM 导出的 34 页 `MIF_ARM_Manuscript.pdf` 为准（内容与 `paper.tex` 出自同一 Python 块模型，公式编号、图表编号和文献编号完全一致）。
