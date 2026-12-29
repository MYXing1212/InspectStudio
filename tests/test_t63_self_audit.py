# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T63 -- automated self-audit probes, failure triage and iteration history."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inspect_studio import self_audit


def test_builtin_checks_all_pass_and_are_structured() -> None:
    checks = self_audit.run_builtin_checks()
    ids = [check["id"] for check in checks]
    assert ids == [
        "core_kernel_import",
        "point_cloud_sampling",
        "plan_bundle_roundtrip",
        "plan_video_render",
        "cli_contract",
        "studio_contract",
        "kinematic_consistency",
        "planning_methods_contract",
    ]
    for check in checks:
        assert check["passed"] is True, check
        assert check["detail"]
        assert check["error"] == ""
        assert check["duration_ms"] >= 0.0


@pytest.mark.parametrize(
    "text, expected, transient",
    [
        ("PermissionError: [WinError 5] Access is denied: results\\timing.json", "TRANSIENT_FILE_LOCK", True),
        ("Total number of loaded entities 340.\nJSONDecodeError: Expecting value: line 1 column 1", "NATIVE_STDOUT_POLLUTION", False),
        ("ImportError: DLL load failed while importing inspect_core", "CORE_BUILD_MISSING", False),
        ("FAILED tests/x.py::test_x - PLAN_BUNDLE_DIGEST_MISMATCH timeline_digest", "BUNDLE_INTEGRITY", False),
        ("FAILED tests/test_t62.py::test_point_cloud_roi_keeps_explicit_points point_count", "TARGET_SAMPLING", False),
        ("validate_rejects_malformed_workpiece_translation CONFIG_INVALID", "CONFIG_VALIDATION", False),
        ("plan_video render_plan_video GIF assertion", "VISUALIZATION_RENDER", False),
        ("_load_part part_path_text _part_translation", "STUDIO_UI", False),
    ],
)
def test_diagnose_failure_classifies_known_signatures(
    text: str, expected: str, transient: bool
) -> None:
    diagnoses = self_audit.diagnose_failure(text)
    match = next(item for item in diagnoses if item["code"] == expected)
    assert match["transient"] is transient
    assert match["summary"]
    assert match["suggestions"]


def test_diagnose_failure_falls_back_without_false_transient() -> None:
    diagnoses = self_audit.diagnose_failure("AssertionError: something completely new")
    assert [item["code"] for item in diagnoses] == ["UNCLASSIFIED_FAILURE"]
    assert diagnoses[0]["transient"] is False


def test_parse_pytest_summary_counts_all_outcomes() -> None:
    text = "....\n1 failed, 3 passed, 2 skipped, 1 error in 12.34s\n"
    assert self_audit.parse_pytest_summary(text) == {
        "passed": 3,
        "failed": 1,
        "skipped": 2,
        "errors": 1,
    }
    assert self_audit._failed_node_ids(
        "FAILED tests/a.py::test_a - boom\nFAILED tests/b.py::test_b - bang\n"
    ) == ["tests/a.py::test_a", "tests/b.py::test_b"]


def test_run_pytest_stage_retries_only_failed_nodes_after_transient_lock() -> None:
    calls: list[list[str]] = []

    def runner(targets):
        calls.append(list(targets))
        if len(calls) == 1:
            return 1, (
                "FAILED tests/a.py::test_a - PermissionError: [WinError 5] "
                "being used by another process\n"
                "FAILED tests/a.py::test_b - PermissionError: file lock\n"
                "2 failed in 1.0s\n"
            )
        return 0, "2 passed in 0.2s\n"

    stage = self_audit.run_pytest_stage(["tests/a.py"], runner=runner, retries=1)
    assert stage["status"] == "passed"
    assert len(stage["attempts"]) == 2
    assert stage["attempts"][0]["transient"] is True
    assert stage["attempts"][1]["targets"] == [
        "tests/a.py::test_a",
        "tests/a.py::test_b",
    ]
    assert stage["diagnoses"] == []
    assert stage["summary"]["passed"] == 2


def test_run_pytest_stage_does_not_retry_permanent_failures() -> None:
    calls = []

    def runner(targets):
        calls.append(list(targets))
        return 1, "FAILED tests/b.py::test_b - AssertionError: plan_bundle digest\n1 failed in 1.0s\n"

    stage = self_audit.run_pytest_stage(["tests/b.py"], runner=runner, retries=3)
    assert len(calls) == 1
    assert stage["status"] == "failed"
    assert stage["attempts"][0]["transient"] is False
    assert stage["diagnoses"][0]["code"] == "BUNDLE_INTEGRITY"


def test_run_audit_aggregates_probes_pytest_and_diagnoses() -> None:
    audit = self_audit.run_audit("quick")
    assert audit["kind"] == self_audit.AUDIT_KIND
    assert audit["status"] == "passed"
    assert audit["failed_checks"] == []
    assert audit["pytest"] is None

    def failing_runner(targets):
        return 1, "ImportError: DLL load failed while importing inspect_core\n"

    failed = self_audit.run_audit(
        "quick", targets=["tests/fake.py"], runner=failing_runner, retries=0
    )
    assert failed["status"] == "failed"
    assert failed["pytest"]["status"] == "failed"
    assert any(item["code"] == "CORE_BUILD_MISSING" for item in failed["diagnoses"])


def test_write_audit_report_and_history_append(tmp_path: Path) -> None:
    audit = self_audit.run_audit("quick")
    json_path, md_path = self_audit.write_audit_report(audit, tmp_path / "report")
    assert json_path.name == "audit.json" and md_path.name == "audit.md"
    stored = json.loads(json_path.read_text(encoding="utf-8"))
    assert stored["status"] == "passed"
    markdown = md_path.read_text(encoding="utf-8")
    assert "自动化自检报告" in markdown
    assert "point_cloud_sampling" in markdown
    assert "无失败诊断" in markdown

    history = tmp_path / "history.jsonl"
    self_audit.append_audit_history(audit, history)
    self_audit.append_audit_history(audit, history)
    lines = history.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    entry = json.loads(lines[0])
    assert entry["status"] == "passed"
    assert entry["tier"] == "quick"
    assert entry["retries"] == 0
    assert entry["diagnosis_codes"] == []


def test_main_quick_writes_reports_and_history(tmp_path: Path, capsys) -> None:
    code = self_audit.main(
        [
            "--tier",
            "quick",
            "--out",
            str(tmp_path / "out"),
            "--history",
            str(tmp_path / "history.jsonl"),
        ]
    )
    assert code == 0
    document = json.loads(capsys.readouterr().out)
    assert document["status"] == "passed"
    assert Path(document["report_paths"]["json"]).is_file()
    assert Path(document["report_paths"]["markdown"]).is_file()
    assert Path(document["report_paths"]["history"]).is_file()
