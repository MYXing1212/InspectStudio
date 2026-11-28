# InspectStudio — 结构光三维测量路径规划软件

> 阶段状态：**T01（构建骨架）与 T02（核心数据模型 / 场景构建 / 确定性后端）已完成**；T03–T05 的业务逻辑尚未实现。
> 仓库策略：单仓 monorepo，需求/设计/代码/配置同仓（决策 D10）。
> 技术路线：C++17 算法内核 + pybind11 绑定（`inspect_core`），Python 只做配置、CLI、Agent 契约与 Open3D 可视化（决策 D8）。

## 1. 目标与范围

以仿真为先：对「机械臂（可带外部轴）搭载结构光传感器 + 球笼标志点 + 固定式双目 Tracker」的测量单元，输入待测特征/待扫区域后，规划出无碰撞、每个检测位 Tracker 均可稳定定位、且测量结果满足全部检测需求的机械臂轨迹，并为规则/RL 策略与 Agent 工具契约预留可插拔接口。

**T01 交付**：可构建、可安装、可导入的构建链，4 份字段齐全的配置骨架，以及接口契约文档。
**T02 交付**：公共类型/枚举/错误码、Scene 聚合体、三类检测目标归一化（确定性采样）、配置加载与两层校验、CPU 后端 + CUDA 调度/对拍框架、Python 侧 URDF/STEP/IGES/STL 场景构建器。
**不包含**：T03 传感器/覆盖/可见性算法、T04 碰撞/规划/完整绑定、T05 CLI/可视化/报告。

## 2. 环境准备

| 项目 | 要求 / 已验证环境 |
|---|---|
| Python | 3.13.14（要求 `>=3.10`） |
| 编译器 | VS2022 Community + BuildTools；MSVC 工具集 14.29.30133 / 14.44.35207 可用 |
| CMake / Ninja | **无需系统安装**，由 pip wheel 提供（架构 §1.3 首选方案） |
| Git | 任意现代版本（已验证 2.55.0） |
| 可选 GPU | RTX 4070 Ti SUPER / CUDA 12.8；T01 只保留 `USE_CUDA` 开关，无 kernel 实体 |

> `cl.exe` 不在 PATH：CMake 通常能自动发现 MSVC；若报找不到编译器，先运行 `vcvars64.bat` 再构建。

## 3. 安装

### 3.1 一次性环境设置（Windows / Git Bash）

```bash
# Bash 工具 PATH 残缺时补齐；同时清空宿主注入的 PYTHONPATH 安全垫片
export PATH="/c/Windows/System32:/c/Windows:/c/Users/10106/.workbuddy/binaries/PortableGit/versions/current/usr/bin:$PATH"
export PYTHONPATH=

# C: 空间紧张，所有下载/缓存/临时文件放到 E:
mkdir -p /e/tmp /e/pipcache
export TMPDIR="E:/tmp" TEMP="E:/tmp" TMP="E:/tmp"
export PIP_CACHE_DIR="E:/pipcache"
export PIP_INDEX_URL="https://mirrors.aliyun.com/pypi/simple/"
```

> **不要只用清华源**：清华源没有 open3d。open3d 固定 `0.20.0`，已验证有 `cp313-cp313-win_amd64` wheel。

### 3.2 构建与安装

```bash
# 构建期依赖（也可由 PEP 517 隔离环境自动拉取）
python -m pip install cmake ninja scikit-build-core pybind11

# 一步完成 CMake 配置 + 编译 + 安装（可编辑安装）
python -m pip install -e .
```

CUDA 分支（T01 只有条件分支、无 kernel 实体，默认 OFF）：

```bash
SKBUILD_CMAKE_ARGS="-DUSE_CUDA=ON" python -m pip install -e .
```

若需单独补装可视化依赖：

```bash
python -m pip install "open3d==0.20.0" -i https://mirrors.aliyun.com/pypi/simple/
python -m pip install -e ".[dev]"   # pytest 等开发依赖
```

## 4. 目录结构

```
InspectStudio/
├── docs/
│   ├── requirements/00-需求澄清与决策清单.md   # 需求基线 + D1–D12
│   └── design/
│       ├── 01-系统架构与任务分解.md             # 架构、类图、T01–T05
│       └── 02-接口契约与配置规范.md             # T01：接口/配置字段字典
├── cpp/include/inspect/                         # T02：Types / Scene / DetectionTarget / ComputeBackend / ConfigLoader
├── cpp/src/                                     # T02：DetectionTarget / ConfigLoader / ComputeBackend
├── cpp/bindings/bindings.cpp                    # T01 最小集 + T02 契约子集（完整绑定属 T04）
├── python/inspect_studio/__init__.py            # T01：包初始化与版本号
├── configs/                                     # T01 骨架 + T02 参考值回填
│   ├── robot.json
│   ├── sensors.json
│   ├── cell.json
│   └── fidelity.json
├── sim/scene_builder.py                         # T02：URDF / OCP B-rep / Open3D 场景构建
├── tests/test_t02_contract.py                   # T02：契约与确定性测试
├── third_party/                                 # 离线构建所需绿灯头文件（Eigen / nlohmann-json）
├── CMakeLists.txt                               # C++17 + pybind11 + USE_CUDA + EIGEN_MPL2_ONLY
├── pyproject.toml                               # PEP 517, scikit-build-core
└── README.md
```

后续任务将补齐 T03/T04 头文件、`python/inspect_studio/` 的 CLI/报告/Agent 契约，以及 `sim/visualizer.py`。

## 5. CLI 用法（规划中 — CLI 本体在 T05）

```bash
python -m inspect_studio.cli run \
  --config   configs/cell.json \
  --robot    configs/robot.json \
  --sensors  configs/sensors.json \
  --fidelity mid \
  --backend  cpu \
  --out      results/
```

可选：`--verify-cuda`（CPU/CUDA 双跑对拍）、`--fidelity low|mid|high`、`--backend cpu|cuda`。
入口点 `inspect-studio` 已在 `pyproject.toml` 中声明。当前执行会因 `cli.py` 尚未交付而失败，这是预期行为。

当前可用的 Python API：

```bash
python -c "import inspect_core; print(inspect_core.version()); print(inspect_core.build_info())"
python -c "import inspect_studio; print(inspect_studio.__version__)"
```

## 6. 配置说明

| 文件 | 内容 | 关键决策 |
|---|---|---|
| `configs/robot.json` | 6 轴臂 DH/URDF 引用、关节限位、法兰→传感器变换、外部轴数组（默认空） | D1 |
| `configs/sensors.json` | 面结构光与多线结构光两套 FOV/景深/工作距离/精度/入射角/条纹与相位参数 | D2 |
| `configs/cell.json` | 球笼标志点排布与 N_min、固定式双目 Tracker 内外参、场景与采样密度、seed | D3/D4 |
| `configs/fidelity.json` | 低/中/高三档噪声、遮挡、光学退化、标定误差开关/强度与 N_min | D7 |

**占位约定**：未知数值用 `null`；未知枚举/字符串用 `"TODO_CONFIRM"`；可插拔列表默认 `[]`；可加 `_notes` 说明。必须运行前回填，禁止在代码中写死具体型号。逐字段含义、类型、必填性与回填流程见 `docs/design/02-接口契约与配置规范.md`。

## 7. T01 验收步骤

在 `E:/Hexagon/InspectStudio` 下依次执行：

```bash
# 1) 构建安装一次成功
python -m pip install -e .

# 2) 非工作目录可导入 C++ 扩展（cd E:/ 后执行）
cd /e
python -c "import inspect_core; print(inspect_core.version()); print(inspect_core.build_info())"

# 3) 4 份配置可被 json.load 解析
cd /e/Hexagon/InspectStudio
python -c "import json,glob; [json.load(open(f,encoding='utf-8')) for f in glob.glob('configs/*.json')]; print('ok')"

# 4) 仓库已初始化且工作区干净
git status --short

# 5) Python 包可导入
python -c "import inspect_studio; print(inspect_studio.__version__)"
```

## 8. 已知限制

- `inspect_core` 暴露 T02 的数据模型/配置/后端契约子集；规划、覆盖、可见性的完整绑定属 T04。
- 无 CLI、无传感器/覆盖/可见性/规划算法、无可视化；配置中的待确认参数尚未回填，规划前 `ConfigLoader` 的运行就绪校验会抛 `CONFIG_INVALID`。
- `USE_CUDA=ON` 只切换调度框架编译宏，不含任何 CUDA kernel 实体（P1）；无 GPU 时 `--verify-cuda` 优雅跳过。
- 工件 STEP/IGES 三角化依赖 OCP/OCCT（黄灯），须遵守下方第三方许可声明。

## 9. 第三方许可声明

本产品使用了下列第三方组件；其许可与合规义务记录于 `docs/许可证审查记录.md`。

**Open CASCADE Technology（OCCT）** — 通过 `cadquery-ocp-novtk` / `cadquery-ocp-proxy` 绑定提供 STEP/IGES 精确 B-rep 读取与曲面三角化。
- 许可：OCCT 采用 **LGPL-2.1 + OCCT exception**；绑定代码为 Apache-2.0。
- 本产品使用方式：以独立 Python 扩展模块动态加载，**未修改 OCCT 源码**。
- 合规义务（LGPL section 6）：
  1. 本声明即在产品文档/About 中显著标明使用了 OCCT；
  2. 随产品提供所用 OCCT 版本的源码或获取方式（上游源码：<https://dev.opencascade.org/release>，对应 OCP 7.9.3.1.1 内置 OCCT 版本）；
  3. 用户可用修改版 OCCT 重新运行/重链接（动态加载，不静态链接）；
  4. 若后续对 OCCT 自身作出修改，将以 LGPL 公开该修改；
  5. OCCT exception 仅放宽“头文件内容并入目标代码并显著署名”，**不豁免**上述 LGPL 常规义务。
- 完全豁免上述义务需向 Open CASCADE 购买商业许可。

**未引入项（合规规避）**：未引入 `cadquery` 本体，因此未传递引入 casadi（LGPL）、VTK 等依赖；使用 `-novtk` 分发以保持依赖面最小。PyPI 上同名但无关的 `OCP==0.1.x` 是 Node.js IoT 平台，**不是** OCCT 绑定，禁止混用。

**绿灯组件**：Eigen 3.4.0（MPL-2.0，构建时定义 `EIGEN_MPL2_ONLY`，源码随 `third_party/` 提供）、nlohmann/json 3.11.3（MIT）、Open3D 0.20.0（MIT）、pybind11（BSD-3）、urdf_parser_py（BSD-3）、PyYAML（MIT）、lxml（BSD-3）。
