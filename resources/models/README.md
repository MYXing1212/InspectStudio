# 场景三维模型资源

本目录附带工业检测场景常用的转台、直线导轨与夹具模型（单位 mm，STL 二进制），
可在 Studio 右侧「运动学 → 外部轴 · 工件转台」中用「导入转台 / 导入平移轴 / 导入夹具」
加载，导入后显示状态转轴并可挂接待测零件或其他轴作为负载。

| 文件 | 说明 | 许可 | 来源 |
|---|---|---|---|
| `inspection_turntable_320mm.stl` | Ø320 工业检测转台，顶面 z = 36 mm | Apache-2.0 | 本项目原创（`scripts/generate_resource_models.py`） |
| `inspection_turntable_220mm.stl` | Ø220 紧凑型检测转台，顶面 z = 30 mm | Apache-2.0 | 同上 |
| `linear_axis_rail_600mm.stl` | 600 mm 直线导轨平移轴，滑台居中 x = 0 | Apache-2.0 | 同上 |
| `motorized_turntable_100mm.stl` | Ø100 电动转台（M5Stack Roller485Lite 开源模型装配合并） | MIT | <https://github.com/misetteichan/motorized-turntable>（作者 misetteichan；原始 `bottom/top/upper.stl` 与 LICENSE 见 `motorized_turntable_100mm/`） |

逐文件 sha256、字节数、三角面数与包围盒见 `manifest.json`。

## 使用说明

- **转台**：绕局部 +Z 旋转，行程 ±180°；状态转轴为竖直轴线 + 刻度环 + 随转台旋转的径向指针。
- **平移轴**：沿模型局部 +X 平移，默认行程 ±250 mm（模型较短时自动收缩为 `0.5 × 长度 − 40 mm`）；
  状态转轴覆盖整个行程并带刻度，滑台指针随运动移动。
- **夹具**：无运动轴，作为固定刚体障碍物与负载挂接点。
- 所有对象都按当前世界位姿生成网格，参与碰撞检测、Scanner 覆盖遮挡、Tracker 标志点遮挡与规划障碍物。
