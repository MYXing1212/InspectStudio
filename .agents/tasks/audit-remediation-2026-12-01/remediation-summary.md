# 审计整改最终交付摘要

## 1. 交付结论

整理范围为 `e:\Hexagon\InspectStudio`，依据审计基线 `9b3a7129c2eb983d4ba3953b41c17741d7497a3b`、四个 FEAT 记录、review、verdict、完整审计报告以及当前本地 Git 历史/差异。

- FEAT-001～FEAT-004 的实现性整改已落入当前本地 HEAD `bac215c`，审计基线到当前 HEAD 共 9 个本地整改提交。
- `review.md` 的结论为 `NEEDS_CHANGES`，`verdict.json` 为 `CHANGES_REQUESTED`。原因不是已确认的核心整改代码未落地，而是当前机器没有完成原生构建、pytest、CLI/headless、确定性产物对拍和真实 Studio GUI 门禁；许可证 release gate 仍被正式证据缺失阻断；另有 CI 确定性比较缺口。
- 本步只覆盖本摘要文件；没有修改源代码、配置、测试或既有 Studio 文件，没有创建 worktree、没有提交、没有推送，也没有执行 `reset`、`checkout`、`clean` 等破坏性 Git 操作。
- 本摘要不把静态检查、历史记录或 CI 设计误写成运行时通过。以下“已完成”表示实现/文档/门禁已落地；“已验证”只表示后文列出的实际命令有明确结果。

## 2. 已完成的整改项

### 2.1 核心判定、碰撞范围和证明语义（AUD-001、AUD-002）

- 统一 `FidelityProfile`/阈值解析：`ResolveFidelityProfile`、`ResolveThresholds`、`BuildKernelParams`、pybind profile 入口、Tracker 判定和报告使用同一有效配置路径。
- 缺失阈值采用 fail-closed 侧的有效默认值；显式禁用 FIM/GDOP/min-rank/概率门会留下结构化 warning，并在报告中记录 `effective_thresholds`，避免不同入口产生静默不同语义。
- 碰撞结果增加来源、检查范围、未建模实体、证明状态和 warning；统一记录工作件、障碍/夹具、工具/球笼保守包络、机器人胶囊和非相邻自碰范围。空工作件或缺少工具包络时降级为 `partial`，不能包装成完整无碰撞证明。
- 规划结果区分离散采样可行性与连续碰撞证明；`proof_status`、`proof_complete`、`strict_ccd`、`unmodeled_entities` 和 `collision_proof_partial` 表达证明边界。当前仍明确为 `strict_ccd=false`/近似 swept 预筛，而不是严格连续 CCD。
- 相关实现和回归覆盖主要位于 `cpp/include/inspect/*`、`cpp/src/*`、`cpp/bindings/bindings.cpp`、`python/inspect_studio/{scenario,report,cli,object_axis_plan}.py` 以及 T03/T04/T05 测试。

### 2.2 配置生效、超时和 provenance（AUD-003、AUD-005）

- `candidate_pose_count` 显式设置时通过 seed-stable joint-space sampling 生成指定数量候选；未配置时保留历史 7×2×2 reference lattice 兼容行为，并报告 effective count。
- 无显式 target spec 时，`sampling_density_per_mm2` 驱动参考目标采样；有显式 target spec 时不篡改用户点集。
- `max_planning_time_s` 贯穿 visibility、coverage、planner 和 external-axis slice；预算耗尽输出结构化 `PLANNING_TIMEOUT`/失败诊断，不以部分结果返回成功状态。
- 配置溯源区分按 config root 记录的 `source_file_digests`、override 后的 `effective_file_digests` 和 combined digest；同名文件不会互相覆盖，`applied_overrides` 保留。
- external-axis 合并保留首个实际 slice 的 effective thresholds，并稳定合并 warnings、碰撞证明和站点 marker payload。

### 2.3 打包、锁定、CI、许可证和文档（AUD-004、AUD-007、AUD-008、AUD-009、AUD-010）

- `Pillow` 已作为直接精确运行依赖声明，不再依赖 Open3D/DearPyGui 的传递安装。
- 新增 Python 3.13 Windows x64 constraints，11 个条目具有精确版本和 SHA-256；`tools/check_dependency_lock.py` 对 pin/hash 集合执行检查。
- 新增 `.github/workflows/quality.yml`，设计覆盖 clean install、`pip check`、`git diff --check`、pytest、CLI、CPU headless smoke、确定性 hash 和 license evidence；CUDA job 不把缺少 GPU/构建环境伪装成业务 parity。
- 新增 `docs/license-evidence.json` 和 `tools/check_license_evidence.py`，并更新许可证/内部资产记录。release 模式会在 OCCT 分发材料和内部资产正式书面授权为 pending 时失败；这属于正确的阻断，不是合规通过。
- CMake、pyproject、README、设计契约和决策记录已移除/修正过期 T01/T02 当前能力表述，并写明仿真、碰撞证明、CUDA 和当前验证限制。

### 2.4 Studio 站点级取图（AUD-006）

- CLI 和 external-axis path 保存每个实际测量站点的 marker verdict，同时保留 union 仅作全局摘要。
- `ResolvedCapture.station_index` 贯穿 `_preview_context`、`_preview_markers`、预览渲染及 lens/noise seed；取图站点与当前 UI station 不同时，仍使用同一 resolved station index，避免使用其他站点或 union verdict。
- 保留并接入既有 capture workflow、preview dock、布局/状态和相关 T09/T15/T17/T27/T28 测试；review 记录审计前 Studio 增量未被回退。

## 3. 未完成、延期和残余风险

### 3.1 当前仍不能宣称的能力边界

以下项目明确延期或仅有实现边界，不能在交付材料中写成已解决：

- **RISK-001 / 严格 swept CCD**：`querySwept` 仍是端点/中轨迹近似预筛；没有严格连续 CCD/GJK/EPA 证明，不能声称完整连续无碰撞。
- **RISK-002 / 仿真与实机可信度**：120 mm 工具/球笼包络等是 simulation assumption；未完成实机标定、真实硬件碰撞和生产验收可信度。
- **RISK-003 / C++ BOM**：Python 的 `utf-8-sig` 与 C++ 直接 JSON 读取差异尚未在目标构建环境专项核验。
- **RISK-004 / Studio 宽泛异常捕获**：部分 GUI/驱动生命周期路径仍使用宽泛 `except Exception`；尚未完成可预期依赖错误与程序错误的分层审计。
- **RISK-005 / external-axis property coverage**：多轴、空 slice、重复 pose、缺失 selected poses 等索引/数组不变量尚未完成独立 property 测试门禁。
- **RISK-006 / 完整 CUDA business parity**：当前最多是通用元素级 CUDA 方向的设计/已有能力；没有 CUDA 构建、GPU 或 SensorModel/Coverage/Tracker/Planner 完整业务链对拍，不能写成完整 CUDA parity。
- **RISK-007 / 真实 GUI 性能和取图**：没有 Open3D/DearPyGui 实机窗口、PNG 导出、帧预算或内存数据，不能写成真实 Studio capture/performance 已通过。
- 真实硬件、真实标定、严格 CCD、完整 CUDA 业务 parity 均不在本次交付的已证明范围内。

### 3.2 评审明确的剩余问题

1. **运行时环境门禁未完成**：editable install/native build、targeted/full pytest、CLI help/validate/headless CPU smoke、双目录确定性产物对拍和真实 GUI capture/PNG export 均未在当前环境取得可执行证据。
2. **release 许可证仍阻断**：OCCT LGPL 分发/源码获取材料和内部资产正式签署授权仍 pending。补齐材料后才可重新运行 release gate；当前不能标记 release-ready。
3. **CI 确定性 smoke 仍有集合比较缺口**：当前 workflow 从目录 A 枚举排除 `timing.json` 的文件，并读取目录 B 中同名文件，但没有反向检查目录 B 的额外文件。应比较两个目录排除 `timing.json` 后的完整相对路径集合，再逐文件比较 hash。
4. **全量 native/集成证据缺失**：当前静态检查不能替代 pybind 扩展导入、CMake/MSVC 构建、Windows ABI、目标规格实际导入和全量测试。

## 4. 精确验证命令与结果

### 4.1 已执行且有明确结果

以下结果来自本轮复核或交接材料记录的实际执行证据：

| 命令 | 结果 | 说明 |
|---|---|---|
| `python -m py_compile python/inspect_studio/config.py python/inspect_studio/cli.py python/inspect_studio/object_axis_plan.py tools/check_dependency_lock.py tools/check_license_evidence.py tests/test_quality_gates.py` | 通过 | 仅为 Python 语法编译检查，不代表运行时依赖或测试通过。 |
| `python -m py_compile python/inspect_studio/report.py python/inspect_studio/cli.py python/inspect_studio/agent.py tests/test_t04_planner.py tests/test_t04_verdict_contract.py tests/test_t05_cli.py` | 通过 | 同上；不代表 native extension 可导入。 |
| `python tools/check_dependency_lock.py` | 通过 | 输出：`dependency lock verified: 11 exact entries with sha256 hashes`。 |
| `python tools/check_license_evidence.py --release` | 按设计失败/阻断 | 输出：`RELEASE BLOCKED: occt: pending; internal_assets: pending`；这是当前预期 release blocker，不是通过。 |
| `git diff --check` | 通过 | 仅有 Git 的 LF→CRLF 转换提示，没有 whitespace error。 |
| `git status --short --branch` | 状态可追溯 | 当前为 `## master...origin/master [ahead 9]`，保留 5 个跟踪文件修改和未跟踪 Studio/审计材料，详见第 5 节。 |

### 4.2 已尝试但被当前环境阻断

| 命令 | 结果 | 不能得出的结论 |
|---|---|---|
| `$env:PIP_CONSTRAINT='requirements/constraints-py313-win-amd64.txt'; python -m pip install -e ".[dev]" --no-build-isolation` | 失败 | hash-bearing constraints 应用于 editable 本地根时被 pip 拒绝，不能据此证明项目安装失败于源码。 |
| 清除 `PIP_CONSTRAINT` 后 `python -m pip install -e ".[dev]" --no-build-isolation` | 失败 | editable metadata/build 启动时解释器缺少 `scikit_build_core.build`；没有完成安装。 |
| `python -m pip check` | 失败 | 现有环境报告 ROS/ament 相关包缺少 `PyYAML`；这是预存环境污染，不能作为项目测试通过。 |
| `python -m pytest -q` | 未运行测试/失败 | 当前解释器为 `No module named pytest`，没有收集或执行测试。 |
| `python -m pytest tests/test_t03_core.py tests/test_t04_collision.py tests/test_t04_planner.py tests/test_t05_config.py tests/test_t05_config_resolution.py tests/test_t05_cli.py -q` | 未运行测试/失败 | 同样因缺少 pytest；FEAT-001 targeted pytest 没有通过证据。 |
| `python -m pytest tests/test_t05_config.py tests/test_t05_config_resolution.py tests/test_t05_planner_step_config.py tests/test_t05_cli.py tests/test_t04_planner.py -q` | 未运行测试/失败 | 同样因缺少 pytest；FEAT-002 targeted pytest 没有通过证据。 |
| `python -m pytest tests/test_t27_capture_workflow.py tests/test_t28_preview_dock.py tests/test_t09_studio_kinematics_ui.py tests/test_t15_preview_zoom_pan.py tests/test_t17_studio_layout.py -q` | 未运行测试/失败 | 同样因缺少 pytest；FEAT-004 targeted Studio pytest 没有通过证据。 |
| `python -m inspect_studio --help` | 失败 | 当前解释器报告 `No module named inspect_studio`，editable 安装未完成。 |
| `python -m inspect_studio validate --config configs/cell.json` | 未执行成功 | 同一安装阻断；不能宣称 CLI validate 通过。 |
| `Get-Command cmake,ninja,cl,nvcc` | 部分可用 | 仅发现 CUDA `nvcc.exe`（CUDA 12.8 路径）；CMake、Ninja、MSVC `cl.exe` 不在当前 shell PATH，未执行 native build。 |
| `python -m inspect_studio run --config configs/cell.json --robot configs/robot.json --sensors configs/sensors.json --fidelity mid --backend cpu --headless --out <temporary-output>` | 未执行成功 | `inspect_studio` 未安装且 native extension 不可用；CPU headless smoke 无结果。 |
| 两次 CPU headless smoke 后比较排除 `timing.json` 的 report/trajectory/coverage/summary hash | 未执行 | 没有可比较的两次运行目录；确定性 artifact 未验证。 |
| `INSPECT_STUDIO_CAPTURE=1` 的真实站点取图/PNG 导出回归 | 未执行 | 当前无 Open3D/DearPyGui；真实 GUI、PNG、帧性能和站点取图未验证。 |

## 5. 审计前用户修改的状态与保护情况

### 5.1 审计前基线

`initial-state.md` 记录审计前 HEAD 为 `9b3a7129c2eb983d4ba3953b41c17741d7497a3b`，当时已有 8 个 modified tracked files：

- `README.md`
- `docs/decisions/OPEN-DECISIONS.md`
- `sim/studio_gui.py`
- `sim/studio_layout.py`
- `sim/studio_state.py`
- `tests/test_t09_studio_kinematics_ui.py`
- `tests/test_t15_preview_zoom_pan.py`
- `tests/test_t17_studio_layout.py`

以及未跟踪的审计/Studio 项：`.agents/tasks/full-project-audit-2026-12-01.md`、`sim/capture_workflow.py`、`tests/test_t27_capture_workflow.py`、`tests/test_t28_preview_dock.py`；当时 `.agents/` 在 `git status` 中以目录汇总显示。初始记录特别说明，实际读取为 8/4，不能改写成用户口述的 5/2。

### 5.2 当前状态

当前 `git status --short --branch` 为：

- 分支 `master`，相对 `origin/master` 为 `ahead 9`；当前 HEAD 为 `bac215c`。
- 仍未提交的跟踪文件：`sim/studio_layout.py`、`sim/studio_state.py`、`tests/test_t09_studio_kinematics_ui.py`、`tests/test_t15_preview_zoom_pan.py`、`tests/test_t17_studio_layout.py`。
- 仍未跟踪的 Studio 文件：`sim/capture_workflow.py`、`tests/test_t28_preview_dock.py`；`tests/test_t27_capture_workflow.py` 已进入当前整改历史，但其真实测试尚未执行。
- 任务审计材料仍以未跟踪文件存在，包括 context、implementation-plan、initial-state、review、task、verdict 和完整审计报告；当前还存在未跟踪的 `.agents/tasks/gpu-scanner-feature-2026-12-01/` 目录，本步未创建、未读取、未修改。
- `README.md`、`docs/decisions/OPEN-DECISIONS.md`、`sim/studio_gui.py` 当前相对 HEAD 不再显示为 working-tree modified，但它们在审计基线到当前 HEAD 的差异中仍有内容：这些增量已随整改历史被纳入当前本地提交范围，未被 reset/checkout/clean 回退。review 明确记录既有 Studio 取图、预览、布局、状态和测试增量仍被保留。

因此，审计前用户修改没有被本步覆盖或丢弃；但它们的 Git 生命周期已分成两部分：部分仍是当前未提交工作树增量，部分已被当前本地整改提交承载。后续集成时必须继续把上述 5 个 tracked 修改、`sim/capture_workflow.py` 和 `tests/test_t28_preview_dock.py` 视为用户/工作区输入，不得擅自回退或清理。

## 6. 基线到当前 HEAD 的历史与差异核对

已检查 `git log --reverse 9b3a7129c2eb983d4ba3953b41c17741d7497a3b..HEAD`、`git diff --stat`、文件级 name-status 和当前工作树 diff。9 个本地整改提交按时间顺序为：

1. `a00cbba` — `fix: unify fidelity and collision proof semantics`
2. `dc2c87f` — `feat: apply effective planning controls`
3. `ab0b7ac` — `chore: add CPU quality and license gates`
4. `792e7c3` — `fix: align Studio station marker captures`
5. `7989e0f` — `fix: preserve external-axis collision provenance`
6. `880687c` — `fix: close proof and dependency lock review findings`
7. `3ea2c19` — `fix: separate sampled planning from collision proof`
8. `3dc8e76` — `fix: close fidelity and collision proof gaps`
9. `bac215c` — `fix: close sparse fidelity threshold gate`

基线到 HEAD 的完整差异统计为 **49 个文件、2621 行新增、297 行删除**，覆盖 C++ 核心/绑定、Python 配置与 CLI、报告与外部轴、Studio、测试、依赖约束、CI、许可证证据和整改材料。当前工作树相对 HEAD 的已跟踪差异为 **5 个文件、90 行新增、8 行删除**，另有上述未跟踪文件；本步没有增加除本摘要内容之外的代码差异。

## 7. 后续整改计划

1. 在隔离的 Python 3.13 Windows CPU 环境按 constraints 完成 clean editable install，先解决构建依赖，再运行 `pip check`、native import、targeted pytest 和 full pytest。
2. 运行 CLI `--help`、`validate`、CPU headless smoke；重复两次并对排除 `timing.json` 后的完整相对路径集合及逐文件 SHA-256 做双向比较。
3. 在具备 Open3D/DearPyGui 的环境执行 T27/T28/既有 Studio targeted tests、真实站点取图和 PNG 导出；另行测量真实 GUI 性能。
4. 补齐 OCCT 分发/源码获取材料和内部资产正式签署授权，修正 CI 确定性 smoke 的双向文件集合比较，再运行 release license gate。
5. 以专项门禁验证 BOM、external-axis property、严格 swept CCD、仿真假设与实机标定、以及完整 CUDA 业务链 parity；在证据完成前继续保留 `partial`、`approximate`、`skipped` 和 release-blocked 状态。

## 8. 交付限制声明

本项目当前可以交付为“已实施一组审计整改、带显式证明边界和待补环境门禁的研发工作树”，不能交付为已经过完整工业验证的版本。严禁据本摘要宣称：严格 CCD 已完成、完整 CUDA 业务 parity 已完成、真实硬件/标定可信度已完成、当前全量 pytest 已通过、真实 GUI 取图已通过或 release license 已闭合。
