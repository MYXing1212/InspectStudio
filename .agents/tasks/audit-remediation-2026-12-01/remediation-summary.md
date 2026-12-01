# Audit remediation convergence summary

日期：2026-12-01 复审整改轮次。范围：FEAT-001 至 FEAT-004 之后的 review findings 1–6。此摘要不写入 `verdict.json`，也不把环境阻断误报为通过。

## 本轮已修复

- **离散碰撞证明**：`Planner::QueryConfiguration` 对未执行严格 swept CCD 的点查询强制写入 `strict_swept_ccd`，将结果提升为 `approximate`；规划器初始证明状态也不再默认为 `complete`。`Trajectory::valid` 会因未建模证明缺口而不能作为完整连续无碰撞成功语义。
- **工具/球笼范围**：`collision.tool_envelope_length_mm` 成为显式、正值校验的配置来源，CLI 与 workpiece-side external-axis planner 均传入该长度。缺少工具包络时 `CollisionChecker` 写入 `tool_ball_cage_conservative_envelope` 未建模项并降级 proof；当前 demo 配置的 120 mm 仍标为仿真假设，不代表实机标定。
- **外部轴质量门报告**：`_merged_filter_report` 保留首个实际 slice 的 `effective_thresholds`，并稳定合并 slice warnings 与 effective-threshold warnings。
- **FIM rank fail-closed**：`min_rank <= 0` 现在产生 `quality_gate_disabled:fim_min_rank` 警告。
- **依赖可复现证据**：11 个 Python 3.13 Windows x64 约束条目补充了 SHA-256；`tools/check_dependency_lock.py` 检查精确 pin/hash 集合。CI 先用 `--require-hashes --no-deps` 验证锁定 artifact，再用临时无 hash resolver constraints 完成 editable 安装，避免把本地源码根误当 wheel 要求 hash。
- **证据链**：创建本摘要，逐项记录 fixed/deferred/skipped；四个 FEAT findings 已同步更新。

## 实际验证证据

通过：

- `python -m py_compile python/inspect_studio/config.py python/inspect_studio/cli.py python/inspect_studio/object_axis_plan.py tools/check_dependency_lock.py tools/check_license_evidence.py tests/test_quality_gates.py`
- `python tools/check_dependency_lock.py` → `dependency lock verified: 11 exact entries with sha256 hashes`
- `git diff --check` → 通过（仅 Git 报告现有 LF/CRLF 转换提示）
- `python tools/check_license_evidence.py --release` 的门禁逻辑按预期阻断，明确报告 `occt: pending; internal_assets: pending`

当前环境阻断/未验证：

- `python -m pip install -e ".[dev]" --no-build-isolation`：当前 shell 预设 `PIP_CONSTRAINT=requirements/constraints-py313-win-amd64.txt`；哈希约束会让 pip 进入 hash-checking mode，而 editable 源目录没有单一 wheel hash，因此安装失败。CI 已采用“先验证 hashed artifacts，再生成临时 resolver constraints”的流程。
- `python -m pip check`：报告现有环境缺少 `PyYAML`（ament/launch ROS 包依赖），与本次源码整改无关。
- `python -m pytest -q` 及各 targeted pytest：当前解释器没有 `pytest` 模块。
- `python -m inspect_studio --help` / `validate`：editable 安装未完成，当前解释器没有 `inspect_studio`。
- 真实 Open3D/DearPyGui 站点取图、预览关闭和 PNG 导出：未执行；不能标记为 GUI 已验证。
- C++ editable build、Windows MSVC/Ninja build 和 CPU headless smoke：当前环境未具备完整可用扩展构建链，未宣称通过。

## 仍明确 deferred 的边界

- **RISK-001**：未实现、未宣称严格 swept CCD；`querySwept` 仍是近似预筛。
- **RISK-002**：仿真假设/实机标定可信度仍未证明；配置中的 120 mm 工具包络是 simulation assumption。
- **RISK-003**：C++ BOM 行为差异需在目标环境核验。
- **RISK-005**：external-axis property coverage 仍需隔离 Python 3.13 环境补跑。
- **RISK-006**：未宣称完整 CUDA business parity；CUDA job 仍是 skipped/disabled。
- **RISK-007**：真实 GUI 性能和真实 station capture 未验证。
- 许可证 release gate 仍因 OCCT 分发材料和内部正式书面授权 pending 而阻断。

本轮没有写入 convergence `verdict.json`，没有 reset/checkout/clean/推送，也没有覆盖审计前 Studio 工作区增量。
