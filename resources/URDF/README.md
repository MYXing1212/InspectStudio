# URDF 机械臂资源

本目录随仓库附带 5 个 AUBO 六轴协作机械臂 URDF 描述，可直接在 Studio 中通过
「导入 URDF」替换内置演示臂（`configs/demo_arm.urdf`）。

| 型号 | 文件 | 自由度 | 末端连杆 |
|---|---|---|---|
| AUBO i3 | `aubo_i3/aubo_i3.urdf` | 6 | `wrist3_Link` |
| AUBO i5 | `aubo_i5/aubo_i5.urdf` | 6 | `wrist3_Link` |
| AUBO i7 | `aubo_i7/aubo_i7.urdf` | 6 | `wrist3_Link` |
| AUBO i10 | `aubo_i10/aubo_i10.urdf` | 6 | `wrist3_Link` |
| AUBO i16 | `aubo_i16/aubo_i16.urdf` | 6 | `wrist3_Link` |

## 来源与许可

- 上游：<https://github.com/AuboRobot/aubo_description>（commit 见 `manifest.json`）
- 许可：BSD（上游 `package.xml` 声明），绿灯宽松许可，可免费商用与闭源分发
- 上游网格以米为单位，URDF 统一加 `scale="1000 1000 1000"` 转到场景毫米；逐文件校验值见 `manifest.json`

## 已做的规范化（`scripts/normalize_aubo_urdf.py`）

1. 原 URDF 的 mesh 引用为 `package://aubo_description/meshes/.../visual/linkN.DAE`。
   Open3D 无法读取 DAE，因此 `scripts/convert_aubo_visual.py` 将上游真实外观网格
   转换为带顶点法线与材质颜色的 `meshes/<型号>/visual/linkN.ply`（橙色关节罩 +
   深灰铸件，颜色按 sRGB→线性转换以匹配 Filament 渲染）。`<visual>` 指向 PLY，
   `<collision>` 仍指向碰撞 `collision/linkN.STL`。
2. 上游在真实连杆之后追加了一个无视觉几何的 `world` 锚点 link / fixed joint；
   Studio 解析器会自动剔除它，并把末端解析到最后一个带视觉几何的连杆
   （`wrist3_Link`），不再假设 `links[-1]` 是法兰。
3. 上游白色占位 `rgba="1 1 1 1"` 视为无颜色；AUBO 网格自身带材质颜色时渲染器保留
   其顶点颜色，不再用部件调色板覆盖。

重新生成视觉网格与规范化 URDF：

```bash
python scripts/convert_aubo_visual.py
python scripts/normalize_aubo_urdf.py
```
