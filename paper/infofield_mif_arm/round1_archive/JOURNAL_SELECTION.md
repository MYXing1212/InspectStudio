# 目标期刊选择与投稿策略（MIF-ARM 论文）

> 论文题目：*Measurement-aware information fields on the robot kinematic manifold: closed-loop viewpoint planning for structured-light 3D measurement*
> 当前稿件格式已按 Elsevier `elsarticle` 模板与 A4 双端同源排版完成（LaTeX + Word/PDF 双版本齐全）。

## 一、主投推荐：**Optics & Laser Technology (OLT)**（Elsevier）

| 项目 | 核实数据（来源：Elsevier Journal Insights 官方页面 `journalinsights.elsevier.com/journals/0030-3992/`，投稿前建议再核对一次） |
|---|---|
| ISSN / eISSN | 0030-3992 / 1879-2545 |
| 出版商 / 主编 | Elsevier Ltd / Prof. M. Schmidt（FAU Erlangen-Nürnberg） |
| 影响因子 Impact Factor | **5.2**；CiteScore **8.4** |
| JCR / 中科院分区 | Optics 与 Applied Physics JCR Q1（Optics 排名约 24/129）；中科院升级版物理与天体物理大类 **2 区 Top** |
| 版面费（关键） | **订阅模式（非 OA）不收取作者任何出版费**；选择开放获取（OA）APC 为 **USD 3,470（不含税）**（混合 OA，可投稿时不选 OA，被录后再定） |
| 官方审稿周期参考 | 投稿至首次决定 **10 天**；评审后决定 **48 天**；投稿至录用约 **102 天**；录用至在线发表 **7 天** |
| 对口范围原文条目 | `techniques of optical metrology, including interferometry and optical fibre sensors`；`LIDAR and other non-contact optical measurement techniques`；`developments in imaging processing and systems` |

**为什么主投 OLT：**
1. **领域完全吻合且已有同题标杆**：用户提供的参考范文 Zhang et al. *Feature-oriented automatic viewpoint planning for structured-light 3D measurement*（Optics & Laser Technology 203 (2026) 116282）就是发表在 OLT 上的结构光测量视角规划论文。我们的基线中 `FMQ feature` 正是按该文思想实现的对比方法，审稿人群体高度匹配。
2. **切口 B + 切口 C 落在“非接触光学测量的系统级方法”上**：不是纯机器人运动规划（若投纯机器人刊会被问“结构光模型太简化”），而是以结构光可测性（入射角、景深、FOV、反照率光度损失）嵌入连续信息场，并直接挂钩 GUM 不确定度融合误差模型与独立留出探针验证，符合 OLT 的非接触测量 + 成像系统口径。
3. **经济性灵活**：初稿按订阅制投稿 **零 APC**；若单位要求 OA 或后续需要开放传播，再付 USD 3,470。

## 二、备选期刊对比（若 OLT 拒稿或审稿人强烈卡在纯仿真上）

| 备选期刊 | 适配度与侧重点 | 相对风险 / 特点 | 建议顺位 |
|---|---|---|---|
| **Measurement**（Elsevier，ISSN 0263-2241，测量领域旗舰之一，JCR Q1） | 极其强调计量学基准、测量不确定度（GUM）、精度与完整度权衡 | 我们已内置 GUM 逆方差融合、P95/MAE/RMSE 与独立探针留出，计量语言扎实；但对纯仿真测量误差模型的标定依据审查会更严格 | 第 2 顺位（首选备选） |
| **Optics and Lasers in Engineering**（Elsevier，ISSN 0143-8166，结构光/条纹投影传统强刊，与 Gorthi & Rastogi 2010 同源） | 结构光三维测量读者群最核心 | 更偏光学系统与条纹相位算法本身，机械臂关节流形优化比重偏高时可能被建议转投测量/制造类刊 | 第 3 顺位 |
| **Robotics and Computer-Integrated Manufacturing**（Elsevier，JCR Q1，机器人集成制造） | 机械臂 URDF 运动学、轨迹平顺度、可达性约束与制造测量闭环非常对口 | 对 3DGS/信息场新概念的 novelty 要求侧重机器人算法贡献；且同样高度看重实物工作站实验 | 第 4 顺位（若补充硬件实验则顺位上升） |

## 三、投稿前必须正视的最大风险：**纯仿真验证（Simulation-only）**

- 本文 6 个工件（`flange, bracket, plate, demo_part` + Link 1/Link 3 等 6 件）× 5 个随机种子（30 对配对）、240 次主基准执行均在受控结构光光度仿真与参数化误差模型下完成，**没有真实结构光相机与机械臂的物理实验数据**。
- 我们已经在摘要、引言末尾、5.1/5.2 节、6.8 节局限性（L1–L9）和结论中**明确声明纯仿真边界**，没有夸大外推到真实标定或严格扫掠碰撞保证。
- **审稿人极有可能提出的两类质疑**：
  1. *“缺少实物扫描实验，说明不了真实条纹相移误差与光度反射模型的符合度”* —— 应对预案：若被一审要求，补充 AUBO + 结构光相机在 2–3 个代表件（如 flange、plate）上的实测点位数据（详见 `DECISIONS_FOR_USER.md` 决策 2）。
  2. *“对 NBV 的有效覆盖与特征覆盖提升经 Wilcoxon–Holm 校正后不显著（p=0.1359 / 0.1357）”* —— 我们已在正文正面报告并解释，把核心贡献落在**同等覆盖量级下 81.8% 路径粗糙度下降（高度显著）、28.0% 行程下降（边缘显著 p=0.0613）、0 次台面/净空违规**，以及在未知空间反照率与 posthoc 反事实场景下的清晰机理发现。这是诚实且站得住的论点，**切勿在返修时把不显著写成显著**。
