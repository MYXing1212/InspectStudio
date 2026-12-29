"""T78: JointProbe-style kinematic consistency gate (kernel chain vs Studio)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sim import kinematic_audit as ka

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "configs" / "demo_arm.urdf"
AUBO = ROOT / "resources" / "URDF" / "aubo_i10" / "aubo_i10.urdf"


def test_audit_passes_for_demo_arm_and_aubo() -> None:
    for path in (DEMO, AUBO):
        report = ka.audit_kinematic_consistency(str(path))
        assert report["passed"] is True, report["issues"]
        assert report["dof"] == 6
        assert len(report["witnesses"]) == 6
        assert all(item["active"] for item in report["witnesses"])
        assert report["witness_max_delta_mm"] == pytest.approx(0.0, abs=1e-6)
        assert report["witness_max_rotation_delta_rad"] == pytest.approx(0.0, abs=1e-7)
        assert report["zero"]["position_error_mm"] == pytest.approx(0.0, abs=1e-6)
        assert report["combined"]["max_position_error_mm"] <= 0.01
        assert report["combined"]["max_rotation_error_rad"] <= 1e-5
        assert report["issues"] == []
        assert "dof=6" in ka.format_audit_text(report)


def test_rotation_only_wrist_joint_still_gets_a_witness() -> None:
    """A coaxial wrist joint moves no TCP translation but rotates the tool.

    Treating `witness = displacement` alone would call joint_6 dead and would
    also hide a swap between two coaxial joints; the audit must use the
    rotation witness too.
    """
    report = ka.audit_kinematic_consistency(str(DEMO))
    wrist = next(item for item in report["witnesses"] if item["name"] == "joint_6")
    assert wrist["kernel_mm"] == pytest.approx(0.0, abs=1e-9)
    assert wrist["kernel_rotation_rad"] == pytest.approx(0.5, abs=0.05)
    assert wrist["active"] is True


def test_swap_detection_identifies_crossed_witnesses() -> None:
    kernel = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]
    studio = [[0.0, 2.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 3.0]]
    assert ka.detect_suspected_swaps(kernel, studio, 1e-6) == [[0, 1]]
    assert ka.detect_suspected_swaps(kernel, kernel, 1e-6) == []
    # Rotation-only witnesses: translations are all zero, rotations swapped.
    rotations_kernel = [[0.5, 0.0, 0.0], [0.0, 0.0, 0.5]]
    rotations_studio = [[0.0, 0.0, 0.5], [0.5, 0.0, 0.0]]
    zeros = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert ka.detect_suspected_swaps(
        zeros,
        zeros,
        1e-9,
        kernel_rotations=rotations_kernel,
        studio_rotations=rotations_studio,
        rotation_tolerance_rad=1e-6,
    ) == [[0, 1]]
    assert ka.detect_suspected_swaps(zeros, zeros, 1e-9) == []


class _WrappedChain:
    """Delegates FK to the real kernel chain but rewires the joint vector."""

    def __init__(self, chain, remap) -> None:
        self._chain = chain
        self._remap = remap

    def dof(self) -> int:
        return int(self._chain.dof())

    def forward_kinematics(self, q):
        values = np.asarray(q, dtype=float).copy()
        values = self._remap(values)
        return self._chain.forward_kinematics(values)


def _patch_chain(monkeypatch, remap) -> None:
    original = ka._load_chains

    def fake_load(urdf_path: str, tip_link: str = ""):
        chain, studio, parsed, core = original(urdf_path, tip_link)
        return _WrappedChain(chain, remap), studio, parsed, core

    monkeypatch.setattr(ka, "_load_chains", fake_load)


def test_swapped_joint_wiring_is_detected(monkeypatch) -> None:
    def swap_first_two(values: np.ndarray) -> np.ndarray:
        values[[0, 1]] = values[[1, 0]]
        return values

    _patch_chain(monkeypatch, swap_first_two)
    report = ka.audit_kinematic_consistency(str(DEMO))
    assert report["passed"] is False
    assert [0, 1] in report["suspected_swaps"]
    codes = {item["code"] for item in report["issues"]}
    assert "witness_mismatch" in codes
    assert "suspected_joint_swap" in codes


def test_dead_or_unwired_joint_is_detected(monkeypatch) -> None:
    def drop_last_joint(values: np.ndarray) -> np.ndarray:
        values[5] = 0.0
        return values

    _patch_chain(monkeypatch, drop_last_joint)
    report = ka.audit_kinematic_consistency(str(DEMO))
    assert report["passed"] is False
    codes = {item["code"] for item in report["issues"]}
    assert "witness_mismatch" in codes
    wrist = next(item for item in report["witnesses"] if item["name"] == "joint_6")
    assert wrist["delta_rotation_rad"] > 0.1


def test_missing_urdf_fails_closed_with_structured_report(tmp_path: Path) -> None:
    report = ka.audit_kinematic_consistency(str(tmp_path / "missing.urdf"))
    assert report["passed"] is False
    assert report["issues"][0]["code"] == "load_failed"
    assert "FAILED" in ka.format_audit_text(report)


def test_dof_mismatch_fails_closed_without_crashing(monkeypatch) -> None:
    class _FakeChain:
        def dof(self) -> int:
            return 2

    class _FakeStudio:
        dof = 1
        tip_link = "tip"
        joints = []

    monkeypatch.setattr(
        ka,
        "_load_chains",
        lambda urdf_path, tip_link="": (
            _FakeChain(),
            _FakeStudio(),
            {"joints": []},
            None,
        ),
    )
    report = ka.audit_kinematic_consistency("dummy.urdf")
    assert report["passed"] is False
    assert {item["code"] for item in report["issues"]} == {"dof_mismatch"}
    assert report["witness_max_delta_mm"] == 0.0
    assert "FAILED" in ka.format_audit_text(report)


class _OffsetSliderChain:
    """One prismatic joint whose legal range [1, 2] excludes the zero pose."""

    def dof(self) -> int:
        return 1

    def forward_kinematics(self, q):
        value = max(1.0, float(np.asarray(q, dtype=float).reshape(-1)[0]))

        class _Pose:
            def to_isometry(self) -> np.ndarray:
                matrix = np.eye(4)
                matrix[2, 3] = value * 10.0
                return matrix

        return _Pose()


class _OffsetSliderStudio:
    dof = 1
    tip_link = "tip"
    lower_limits = [1.0]
    upper_limits = [2.0]
    joints = [
        type(
            "_Joint",
            (),
            {
                "name": "slider",
                "axis": np.array([0.0, 0.0, 1.0]),
                "origin_mm": np.zeros(3),
                "origin_rpy_rad": np.zeros(3),
                "joint_type": "prismatic",
                "lower_rad": 1.0,
                "upper_rad": 2.0,
            },
        )()
    ]

    def forward_kinematics(self, q) -> np.ndarray:
        value = max(1.0, float(np.asarray(q, dtype=float).reshape(-1)[0]))
        matrix = np.eye(4)
        matrix[2, 3] = value * 10.0
        return matrix


def test_witness_starts_inside_joint_limits(monkeypatch) -> None:
    parsed = {
        "joints": [
            {
                "name": "slider",
                "type": "prismatic",
                "axis": [0.0, 0.0, 1.0],
                "origin_xyz_mm": [0.0, 0.0, 0.0],
                "origin_rpy_rad": [0.0, 0.0, 0.0],
                "limit_lower_rad": 1.0,
                "limit_upper_rad": 2.0,
                "child": "tip",
            }
        ]
    }
    monkeypatch.setattr(
        ka,
        "_load_chains",
        lambda urdf_path, tip_link="": (
            _OffsetSliderChain(),
            _OffsetSliderStudio(),
            parsed,
            None,
        ),
    )
    report = ka.audit_kinematic_consistency("slider.urdf")
    assert report["passed"] is True, report["issues"]
    witness = report["witnesses"][0]
    assert witness["base_rad"] == pytest.approx(1.0)
    assert witness["active"] is True
    assert witness["kernel_mm"] == pytest.approx(5.0)


def test_cli_exit_codes_and_json_output(capsys) -> None:
    code = ka.main(["--urdf", str(DEMO), "--json", "--combined-samples", "4"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["passed"] is True
    assert payload["combined"]["samples"] == 4
    code = ka.main(["--urdf", str(DEMO.with_name("missing.urdf"))])
    captured = capsys.readouterr()
    assert code == 1
    assert "FAILED" in captured.out
    assert "load_failed" in captured.err
