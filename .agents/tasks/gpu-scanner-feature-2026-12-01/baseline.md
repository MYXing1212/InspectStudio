# GPU Scanner Feature Baseline

记录时间：2026-12-01
工作区：`e:\Hexagon\InspectStudio`

## 当前 HEAD

`bac215c9d5d41f44986b406bdfa7d2fac3d1c29a`

## `git status --short`

```text
 M sim/studio_layout.py
 M sim/studio_state.py
 M tests/test_t09_studio_kinematics_ui.py
 M tests/test_t15_preview_zoom_pan.py
 M tests/test_t17_studio_layout.py
?? .agents/tasks/audit-remediation-2026-12-01/context.json
?? .agents/tasks/audit-remediation-2026-12-01/implementation-plan.md
?? .agents/tasks/audit-remediation-2026-12-01/initial-state.md
?? .agents/tasks/audit-remediation-2026-12-01/review.md
?? .agents/tasks/audit-remediation-2026-12-01/task.json
?? .agents/tasks/audit-remediation-2026-12-01/verdict.json
?? .agents/tasks/full-project-audit-2026-12-01.md
?? sim/capture_workflow.py
?? tests/test_t28_preview_dock.py
```

## 当前未提交改动摘要

`git diff --stat`：

```text
 sim/studio_layout.py                   | 74 +++++++++++++++++++++++++++++++++-
 sim/studio_state.py                    |  2 +-
 tests/test_t09_studio_kinematics_ui.py |  3 +-
 tests/test_t15_preview_zoom_pan.py     |  4 ++
 tests/test_t17_studio_layout.py        | 15 +++++--
 5 files changed, 90 insertions(+), 8 deletions(-)
```

另有上述 `git status --short` 中列出的未跟踪审计整改工作流文件、项目审计报告、Studio 取图流程及其测试文件；它们未被修改、删除、覆盖或混淆。

## 保留事项

本基线明确保留：审计整改相关提交；审计前保留的 Studio 取图、布局与状态用户改动；旧整改工作流的 `CHANGES_REQUESTED`、环境验证限制、许可证 pending 和未验证边界。此准备步骤未执行 `reset`、`clean`、`checkout` 覆盖、删除、联网、推送或提交，也未修改项目源代码。
