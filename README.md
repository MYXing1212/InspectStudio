# InspectStudio — 结构光三维测量路径规划软件

> 阶段状态：**T01（项目基础设施与构建骨架）已完成**；T02–T05 的业务逻辑尚未实现。
> 仓库策略：单仓 monorepo，需求/设计/代码/配置同仓（决策 D10）。
> 技术路线：C++17 算法内核 + pybind11 绑定（`inspect_core`），Python 只做配置、CLI、Agent 契约与 Open3D 可视化（决策 D8）。

## 1. 目标与范围

以仿真为先：对「机械臂（可带外部轴）搭载结构光传感器 + 球笼标志点 + 固定式双目 Tracker」的测量单元，输入待测特征/待扫区域后，规划出无碰撞、每个检测位 Tracker 均可稳定定位、且测量结果满足全部检测需求的机械臂轨迹，并为规则/RL 策略与 Agent 工具契约预留可插拔接口。

**本阶段（T01）只交付**：可构建、可安装、可导入的构建链，4 份字段齐全的配置骨架，以及接口契约文档。**不包含**任何规划算法、CLI 功能或可视化实现。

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
├── cpp/bindings/bindings.cpp                    # T01：inspect_core 最小绑定
├── python/inspect_studio/__init__.py            # T01：包初始化与版本号
├── configs/                                     # T01：4 份配置骨架
│   ├── robot.json
│   ├── sensors.json
│   ├── cell.json
│   └── fidelity.json
├── CMakeLists.txt                               # C++17 + pybind11 + USE_CUDA
├── pyproject.toml                               # PEP 517, scikit-build-core
└── README.md
```

后续任务将补齐 `cpp/include/inspect/`、`cpp/src/`、`sim/`、`tests/` 与 `python/inspect_studio/` 的其余模块。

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

- `inspect_core` 仅暴露 `version()` / `build_info()`；完整绑定属 T04。
- 无 CLI、无算法、无可视化；配置中的待确认参数尚未回填，直接运行规划会因 `CONFIG_INVALID` 失败（T02 的 `ConfigLoader` 实现后生效）。
- `USE_CUDA=ON` 当前只切换编译宏，不含任何 CUDA kernel 实体。
