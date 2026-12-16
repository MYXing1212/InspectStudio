# tests/data — 工业零件测试样本

面向结构光三维测量场景的零件模型库：覆盖 **电池壳、车门内板、结构件/支架、法兰壳体、标准件、机器人连杆铸件** 等典型被测对象，单位统一为 **毫米（mm）**，可直接用于 `sim/scene_builder.py` 的 STEP/IGES B-rep 读取与 STL/OBJ/PLY 网格读取回归。

- 机器可读清单：[`manifest.json`](manifest.json)（逐文件 `sha256`、字节数、顶点/三角面数、包围盒、来源与许可证）。
- 自建件生成脚本：[`scripts/generate_sample_parts.py`](../../scripts/generate_sample_parts.py)。

## 零件一览（11 个零件 / 27 个文件）

### 一、自建代表性扫描工件（Apache-2.0，InspectStudio 原创）

| 零件 | 类别 | 包络 (mm) | 文件 | 主要特征 |
|---|---|---|---|---|
| `battery_tray` | 电池壳 / 电池托盘 | 640 × 490 × 97 | `battery_tray.step` `battery_tray.igs` `battery_tray.stl` | 4 mm 薄壁开口托盘；外周法兰 16×Ø9 螺栓孔；2 纵 + 3 横加强筋形成模组舱；端壁走线口；4 角凸台盲孔 |
| `car_door_inner_panel` | 汽车覆盖件 / 车门 | 920 × 540 × 16 | `car_door_inner_panel.step` `car_door_inner_panel.igs` `car_door_inner_panel.stl` | 2.5 mm 冲压薄板；玻璃窗口 + 凸起窗框；扬声器凸台 + 4 螺钉孔；检修口围边；2 铰链板 + 1 锁扣板；4 条压筋；线束孔/排水孔 |
| `structural_bracket` | 结构件 / 支架 | 230 × 170 × 78 | `structural_bracket.step` `structural_bracket.igs` `structural_bracket.stl` | 圆角底板 + 4×Ø11 安装孔 + 2 腰形减重槽；Ø96 塔柱与顶盖、Ø28 通孔/Ø46 沉孔、4×Ø8 端盖孔；3 条三角加强筋 |
| `flange_housing` | 壳体 / 回转体法兰 | 184 × 184 × 100 | `flange_housing.step` `flange_housing.igs` `flange_housing.stl` `flange_housing.obj` `flange_housing.ply` | Ø184 法兰 6×Ø11 螺栓圆；阶梯孔系（底 Ø72 沉孔 / Ø60 通孔 / 顶 Ø80 沉孔）；径向油口 Ø10 + Ø18 沉孔 |

### 二、开放许可下载件（保留出处与署名）

| 零件 | 类别 | 包络 (mm) | 文件 | 许可证 / 署名 |
|---|---|---|---|---|
| `battery_case_tab5` | 电池壳 | 128 × 80 × 21 | `battery_case_tab5.step` | **CC BY 4.0** — Clientre 5 CAD data by Mozgi512 ([repo](https://github.com/Mozgi512/Clientre5)) |
| `shock_tower_front` | 汽车结构件 | 69 × 58 × 37 | `shock_tower_front.stp` | **MIT** — NVIDIA Omniverse [RC-Car-CAD](https://github.com/NVIDIA-Omniverse/RC-Car-CAD)（拓扑优化前减振塔） |
| `gantry_plate` | 结构件 / 安装板 | 65.5 × 65.5 × 3 | `gantry_plate.step` `gantry_plate.stl` | **CC BY-SA 4.0** — FreeCAD Parts Library；含 OpenBuilds, LLC 设计（目录 `LICENSE`） |
| `t8_housing_bracket` | 结构件 / 支架 | 34 × 30 × 30 | `t8_housing_bracket.step` `t8_housing_bracket.stl` | **CC BY 3.0** — FreeCAD Parts Library contributors |
| `bearing_608zz` | 标准件 / 轴承 | 22 × 22 × 7 | `bearing_608zz.step` `bearing_608zz.stl` | **CC BY 3.0** — FreeCAD Parts Library contributors |
| `servo_futaba_s3003` | 执行器 / 伺服 | 56 × 48 × 36.5 | `servo_futaba_s3003.iges` | **MIT** — NVIDIA Omniverse RC-Car-CAD（真实 IGES 多曲面装配体） |
| `fanuc_crx10ia` | 工业机器人连杆铸件 | 最大 223 × 222 × 857 | `fanuc_crx10ia_base_link_mm.stl`、`fanuc_crx10ia_link_1_mm.stl`、`fanuc_crx10ia_link_2_mm.stl`、`fanuc_crx10ia_link_3_mm.stl` | **BSD-3-Clause** — [ROS-Industrial Fanuc](https://github.com/ros-industrial/fanuc)（TU Delft Robotics Institute）；上游为米制，已统一 ×1000 换算为毫米，文件名 `_mm` 标识 |

> 许可灯色说明见 `docs/许可证审查记录.md` §九。`gantry_plate` 为 CC BY-SA（黄灯，同类保留）；其余下载件为 MIT / BSD-3 / CC BY（绿灯）。

## 重新生成与校验

```bash
# 重新生成 4 个自建零件（STEP AP214 / IGES / 二进制 STL，约 3 秒）
.venv/Scripts/python.exe scripts/generate_sample_parts.py --out tests/data

# 运行数据清单与加载回归测试
PYTHONPATH="E:/Hexagon/InspectStudio;E:/Hexagon/InspectStudio/python" \
  .venv/Scripts/python.exe -m pytest -q tests/test_t60_industrial_parts_dataset.py
```

注意：`golden_trajectory.json` 为规划器黄金轨迹数据，与本目录零件库无关。
