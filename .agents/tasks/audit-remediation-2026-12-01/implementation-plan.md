# Implementation Plan

> 工作区基线：`master` / `9b3a7129c2eb983d4ba3953b41c17741d7497a3b`。审计前已有 8 个 modified tracked files 和 4 个未跟踪项（详见 `initial-state.md`）；所有实现必须保留这些增量，尤其不得覆盖 `sim/studio_gui.py`、`sim/capture_workflow.py` 及其测试。不得创建 worktree、提交、推送或执行 `reset/checkout/clean` 等破坏性操作。
>
> 事实边界：AUD-001~010 是已确认问题；RISK-001~007 仍是专项验证风险。当前环境缺少 pytest、inspect_core、Open3D/DearPyGui、CMake/Ninja/MSVC PATH，不能把历史测试数字当作本轮证据。完整 swept CCD、完整 CUDA 业务链 parity、实机/标定可信度不在本轮宣称解决范围；只能增加明确状态、风险记录和可执行门禁。

## 实施顺序

- [ ] 1. 建立不覆盖用户改动的可执行基线。先复核 `git status --short`、`git diff --check` 和 `git diff -- <每个既有修改文件>`，将既有 Studio 取图/预览增量视为输入而不是重写目标；只在目标函数/字段周围做小范围编辑，禁止用整文件回写或恢复 HEAD 文件。
      文件：`initial-state.md`、`README.md`、`docs/decisions/OPEN-DECISIONS.md`、`sim/studio_gui.py`、`sim/studio_layout.py`、`sim/studio_state.py`、`tests/test_t09_studio_kinematics_ui.py`、`tests/test_t15_preview_zoom_pan.py`、`tests/test_t17_studio_layout.py`、`sim/capture_workflow.py`、`tests/test_t27_capture_workflow.py`、`tests/test_t28_preview_dock.py`。
      验证：`git diff --check` 通过；`git status --short` 仍保留上述用户修改/未跟踪文件，且没有生成 `build/`、`dist/`、`.pytest_cache/` 或结果目录。

- [ ] 2. 修复核心判定语义：统一 FidelityProfile 解析并把质量门改为 fail-closed。新增唯一的 `ResolveFidelityProfile`/阈值解析路径，让 `ConfigLoader::BuildKernelParams`、`make_fidelity_profile`、Tracker checker 和报告共同消费同一解析对象；默认 `fim_enabled`、非共面、GDOP、概率阈值取设计文档规定的否决侧，显式关闭质量门必须出 warning，并在过滤报告写出 `effective_thresholds`。同时给碰撞结果增加来源/范围/证明级别：把工作件、配置障碍/夹具、末端/球笼保守包络和机器人胶囊自碰检查纳入统一模型；无法提供完整实体或严格 swept CCD 时，结果标为 partial/approximate 并带未建模项，不能继续无条件解释为需求 §2 的完整“无碰撞”。
      文件：`cpp/include/inspect/Types.h`、`cpp/include/inspect/Scene.h`、`cpp/include/inspect/ConfigLoader.h`、`cpp/include/inspect/TrackerVisibilityChecker.h`、`cpp/include/inspect/CollisionChecker.h`、`cpp/include/inspect/Planner.h`、`cpp/src/ConfigLoader.cpp`、`cpp/src/TrackerVisibilityChecker.cpp`、`cpp/src/CollisionChecker.cpp`、`cpp/src/Planner.cpp`、`cpp/bindings/bindings.cpp`、`python/inspect_studio/scenario.py`、`python/inspect_studio/report.py`、`tests/test_t03_core.py`、`tests/test_t04_collision.py`、`tests/test_t05_config.py`、`tests/test_t05_config_resolution.py`、`tests/test_t05_cli.py`、`docs/design/02-接口契约与配置规范.md`、`docs/design/03-轨迹规划层设计.md`。
      验证：在可构建环境执行 `python -m pip install -e ".[dev]" --no-build-isolation`；执行 `python -m pytest tests/test_t03_core.py tests/test_t04_collision.py tests/test_t05_config.py tests/test_t05_config_resolution.py tests/test_t05_cli.py -q`。新增负向断言必须覆盖：缺阈值、零阈值、显式关闭、两入口 profile 对拍、碰撞来源/范围、部分模型不能生成完整证明；所有相关测试通过后才进入下一项。

- [ ] 3. 让配置真正控制运行并修复 override provenance。保持未配置时现有 7×2×2 参考 lattice 和 3×3 参考目标的兼容行为；一旦显式设置 `candidate_pose_count`，按 seed 生成稳定且可复现的指定数量候选并报告 effective count；无 target spec 时由 `sampling_density_per_mm2` 驱动参考目标采样，有显式 spec 时不篡改用户点集；把 `max_planning_time_s` 贯穿 visibility/coverage/planner/外部轴分片，超时以结构化失败/报告状态退出而不是继续放行。`load_config()` 在应用 `--set` 后分别记录 source-file digest、effective-file digest 和 combined digest，按 config root 区分同名文件，报告字段名/文档同步更新。
      文件：`python/inspect_studio/config.py`、`python/inspect_studio/scenario.py`、`python/inspect_studio/cli.py`、`python/inspect_studio/object_axis_plan.py`、`python/inspect_studio/report.py`、`cpp/include/inspect/Planner.h`、`cpp/src/Planner.cpp`、`cpp/bindings/bindings.cpp`、`tests/test_t05_config.py`、`tests/test_t05_config_resolution.py`、`tests/test_t05_planner_step_config.py`、`tests/test_t05_cli.py`、`tests/test_t04_planner.py`、`docs/design/02-接口契约与配置规范.md`。
      验证：`python -m pytest tests/test_t05_config.py tests/test_t05_config_resolution.py tests/test_t05_planner_step_config.py tests/test_t05_cli.py tests/test_t04_planner.py -q`；再运行 `python -m inspect_studio run --config configs/cell.json --robot configs/robot.json --sensors configs/sensors.json --fidelity mid --backend cpu --headless --out <临时目录>`，比较默认/候选数/采样密度/极短时限的报告、轨迹和错误 JSON；确认 `--set` 后每个 effective digest 与实际文档相符，source digest 保持原文件值，超时不返回 `status=ok`。

- [ ] 4. 补齐打包、可复现性、质量门和许可证证据链。将源码直接使用的 Pillow 作为显式精确运行依赖（统一 GUI/预览导入语义）；更新 CMake/pyproject 中过期的 T01/T02 阶段说明；建立 Python 3.13 Windows CPU constraints/lock（含 hash、构建依赖和直接运行依赖）、CI workflow 和本地 quality-gate 脚本，至少门禁 clean install、`pip check`、`git diff --check`、pytest、CLI help/validate/headless smoke、重复运行确定性 artifact hash 和许可证 evidence。更新第三方清单以覆盖 Pillow、OCCT LGPL 义务、CUDA 仅构建期限制和内部资产“正式书面授权待补”阻断项；没有签署授权或 OCCT 交付材料时只能标为 release-blocked，不能伪造合规完成。
      文件：`pyproject.toml`、`CMakeLists.txt`、`README.md`、`requirements/constraints-py313-win-amd64.txt`、`.github/workflows/quality.yml`、`tools/check_license_evidence.py`、`docs/license-evidence.json`、`docs/许可证审查记录.md`、`docs/内部资产复用授权记录.md`、`docs/decisions/OPEN-DECISIONS.md`、`tests/test_quality_gates.py`。
      验证：在干净 Python 3.13 Windows 环境设置 `PIP_CONSTRAINT=requirements/constraints-py313-win-amd64.txt` 后运行 `python -m pip install -e ".[dev]" --no-build-isolation`、`python -m pip check`、`python -m pytest -q`、`python -m inspect_studio --help`、`python -m inspect_studio validate --config configs/cell.json`、默认 CPU headless smoke；运行 `python tools/check_license_evidence.py --release`，预期在未补正式内部授权/OCCT 分发材料时明确失败并指向证据项，而非静默通过。CI 只把 CPU 可执行门作为 required；CUDA job 若无 CUDA 构建/GPU 只记录 skipped，不能把元素级 parity 写成完整业务 parity。

- [ ] 5. 在不覆盖 T27/T28 用户增量的前提下修复 Studio 站点级取图语义和 seed。CLI/外部轴合并 payload 保存每个实际测量站点的 visible marker ids，同时保留旧 union 仅供全局摘要；`_preview_markers`/`_preview_context` 在取图时按 `ResolvedCapture.station_index` 选择对应 verdict；所有 lens/noise seed 使用同一个 resolved station index，避免当前 UI station 与取图站点不一致导致结果漂移。新增双站点、不同可见集合和不同当前 UI station 的回归，保留既有 capture workflow、preview dock、布局和 GUI 状态测试。
      文件：`python/inspect_studio/cli.py`、`python/inspect_studio/object_axis_plan.py`、`sim/studio_gui.py`、`sim/capture_workflow.py`、`tests/test_t27_capture_workflow.py`、`tests/test_t28_preview_dock.py`、`tests/test_t09_studio_kinematics_ui.py`、`tests/test_t15_preview_zoom_pan.py`、`docs/decisions/OPEN-DECISIONS.md`。
      验证：`python -m pytest tests/test_t27_capture_workflow.py tests/test_t28_preview_dock.py tests/test_t09_studio_kinematics_ui.py tests/test_t15_preview_zoom_pan.py tests/test_t17_studio_layout.py -q`；在具备 Open3D/DearPyGui 的环境执行 `INSPECT_STUDIO_CAPTURE=1` 的真实站点取图/PNG 导出回归，确认站点 A 的不可见 marker 不会在站点 B 或当前 UI 站点状态下被标为可见，且无头 smoke/快照不写入仓库。

- [ ] 6. 完成文档一致性、风险登记和整改摘要。核对 README、设计契约、OPEN-DECISIONS、许可证文档和 agent schema 对新的 collision proof、timeout、digest、Pillow、CI/lock、Studio station verdict 命名一致；把 RISK-001（近似 CCD）、RISK-002（仿真假设/实机可信度）、RISK-006（完整 CUDA parity）和无法在当前机验证的 GUI/构建限制逐项写入 `e:\Hexagon\InspectStudio\.agents\tasks\audit-remediation-2026-12-01\remediation-summary.md`，明确 confirmed fixed、confirmed deferred、门禁结果和证据路径，不能用“测试通过”替代未执行的环境验证。
      文件：`README.md`、`docs/design/02-接口契约与配置规范.md`、`docs/design/03-轨迹规划层设计.md`、`docs/decisions/OPEN-DECISIONS.md`、`python/inspect_studio/agent.py`、`e:\Hexagon\InspectStudio\.agents\tasks\audit-remediation-2026-12-01\remediation-summary.md`。
      验证：`python -m pytest -q`（环境允许时）；`python -m inspect_studio --help` 与 `python -m inspect_studio validate --config configs/cell.json`；`git diff --check`；最后检查摘要逐项引用实际命令输出/失败限制、未出现“完整 CCD/完整 CUDA parity/实机可信度已解决”的表述。

## 已确认问题与专项风险边界

- 已确认并计划修复：AUD-001 碰撞模型/语义缺口、AUD-002 Fidelity 双解析和 fail-open、AUD-003 三项配置不生效、AUD-004 Pillow 未声明、AUD-005 override 后 file digest 语义错误、AUD-006 T27 站点 marker visibility/seed、AUD-007 无 CI/质量门、AUD-008 依赖未锁定、AUD-009 内部授权证据缺失、AUD-010 过期阶段文档。
- 只增加验证/门禁，不宣称已解决：RISK-001 严格 CCD、RISK-002 仿真假设与实机可信度、RISK-003 C++ BOM 行为差异、RISK-004 Studio 宽泛异常捕获、RISK-005 外部轴 property 覆盖、RISK-006 完整 CUDA 业务 parity、RISK-007 真实 GUI 性能。若本轮新增测试无法运行，摘要记录“未验证”和下一步命令。
- 保护用户改动：feature 5 以当前未提交的 `sim/studio_gui.py`、`sim/capture_workflow.py`、T27/T28 测试为基线；禁止把这些文件回退到 HEAD，禁止把 audit 文档或质量门生成物混入运行结果目录。

## 依赖与选择理由

选择四个顺序 feature 而非一个大补丁：核心 profile/collision 先定义“结果是否可证明”，配置/timeout/digest 才能稳定记录有效输入，打包/CI/许可证随后才能对最终入口建立门禁，Studio 最后消费站点级 verdict 而不重新实现可见性判定。保持顺序执行可避免共享 `cli.py`/报告模型和 git 索引发生竞态；任何未证明项使用显式 partial/approximate/skipped 状态，而不是添加无来源的成功规则。

## Digest

- `cpp/include/inspect/Types.h`：`VisibilityQuality`/`FidelityProfile` 默认值、序列化和 effective threshold 结构；覆盖：`tests/test_t03_core.py`、`tests/test_t05_config.py`；验证：`python -m pytest tests/test_t03_core.py tests/test_t05_config.py -q`，并在可用环境完成 editable build。
- `cpp/include/inspect/Scene.h`：场景碰撞模型来源/缺失项和可审计范围字段；覆盖：`tests/test_t04_collision.py`；验证：碰撞来源、部分模型状态和默认场景回归。
- `cpp/include/inspect/ConfigLoader.h`、`cpp/src/ConfigLoader.cpp`：唯一 profile resolver、kernel params effective thresholds；覆盖：`tests/test_t05_config_resolution.py`；验证：双入口对拍与 fail-closed 负向测试。
- `cpp/include/inspect/TrackerVisibilityChecker.h`、`cpp/src/TrackerVisibilityChecker.cpp`：质量门判决、warning、`effective_thresholds`；覆盖：`tests/test_t03_core.py`、`tests/test_t05_config_resolution.py`；验证：缺失/关闭/零阈值不静默放行。
- `cpp/include/inspect/CollisionChecker.h`、`cpp/src/CollisionChecker.cpp`：统一静态模型、自碰 capsule 对、来源分类、保守 swept 语义；覆盖：`tests/test_t04_collision.py`；验证：BVH/brute-force/自碰/来源和 partial proof。
- `cpp/include/inspect/Planner.h`、`cpp/src/Planner.cpp`：planning deadline、超时诊断和不完整碰撞证明的 valid 语义；覆盖：`tests/test_t04_planner.py`、`tests/test_t05_cli.py`；验证：短预算结构化失败、正常轨迹不回归。
- `cpp/bindings/bindings.cpp`：新字段/枚举/序列化桥接；覆盖：上述 C++/Python core tests；验证：editable build 后 import `inspect_core`。
- `python/inspect_studio/config.py`：候选数/密度/预算 accessor，source/effective digest；覆盖：`tests/test_t05_config.py`、`tests/test_t05_config_resolution.py`；验证：override 后 digest 对拍。
- `python/inspect_studio/scenario.py`：稳定候选生成、密度驱动参考目标、碰撞场景装配；覆盖：`tests/test_t05_config.py`；验证：默认兼容且显式配置改变有效 count/采样数。
- `python/inspect_studio/cli.py`、`python/inspect_studio/object_axis_plan.py`：共享 deadline、站点级 marker verdict 和外部轴合并；覆盖：`tests/test_t05_cli.py`、`tests/test_t05_planner_step_config.py`、`tests/test_t27_capture_workflow.py`；验证：CLI smoke、双站点 payload 对拍。
- `python/inspect_studio/report.py`：effective config provenance、collision proof、candidate/timeout 摘要；覆盖：`tests/test_t05_cli.py`；验证：报告 schema 和摘要与实际判定一致。
- `sim/studio_gui.py`、`sim/capture_workflow.py`：selected-station visibility/seed 传递，保留现有 capture/dock 结构；覆盖：T27/T28 和既有 GUI tests；验证：无依赖纯测试 + 真实 GUI 环境取图门禁。
- `tests/test_t03_core.py`、`tests/test_t04_collision.py`、`tests/test_t04_planner.py`、`tests/test_t05_config.py`、`tests/test_t05_config_resolution.py`、`tests/test_t05_cli.py`、`tests/test_t05_planner_step_config.py`：新增核心负向、配置生效、超时、provenance 和 collision scope 回归；验证：对应 targeted pytest 命令及最终全量 pytest。
- `tests/test_t27_capture_workflow.py`、`tests/test_t28_preview_dock.py`、`tests/test_t09_studio_kinematics_ui.py`、`tests/test_t15_preview_zoom_pan.py`、`tests/test_t17_studio_layout.py`：在已有未提交 Studio 增量上增加双站点/seed 回归；验证：targeted Studio pytest，DPG/Open3D 真实门禁单独记录。
- `pyproject.toml`、`CMakeLists.txt`、`README.md`：Pillow 直接依赖、阶段说明、安装/验证/局部碰撞和 parity 限制；覆盖：`tests/test_quality_gates.py`、CLI smoke；验证：clean editable install、`pip check`、help/validate。
- `requirements/constraints-py313-win-amd64.txt`、`.github/workflows/quality.yml`：锁定依赖和 Windows CPU required quality gate；覆盖：CI workflow 与 smoke；验证：CI clean install/pytest/license/determinism。
- `tools/check_license_evidence.py`、`docs/license-evidence.json`、`docs/许可证审查记录.md`、`docs/内部资产复用授权记录.md`：直接/传递依赖和授权材料证据链；覆盖：`tests/test_quality_gates.py`；验证：`python tools/check_license_evidence.py --release` 在缺正式授权时按预期阻断并给出可执行缺项。
- `docs/design/02-接口契约与配置规范.md`、`docs/design/03-轨迹规划层设计.md`、`docs/decisions/OPEN-DECISIONS.md`、`python/inspect_studio/agent.py`：契约、风险、错误码和历史状态一致性；覆盖：CLI/schema tests；验证：文档/schema 与实际 JSON 字段同名，摘要明确验证限制。
- `e:\Hexagon\InspectStudio\.agents\tasks\audit-remediation-2026-12-01\remediation-summary.md`：最终整改摘要；覆盖：所有 feature verification evidence；验证：逐项列出完成、未完成、风险、命令和环境限制，不伪装未执行内容。
