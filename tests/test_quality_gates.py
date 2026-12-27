from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pillow_is_direct_and_pinned():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"Pillow==11.3.0"' in text


def test_license_evidence_has_required_sections():
    data = json.loads((ROOT / "docs/license-evidence.json").read_text(encoding="utf-8"))
    assert {"direct_dependencies", "occt", "cuda", "internal_assets", "release_gate"} <= data.keys()
    assert data["release_gate"]["unknown_red_pending_fail"] is True


def test_release_gate_fails_for_pending_evidence():
    result = subprocess.run(
        [sys.executable, "tools/check_license_evidence.py", "--release"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "RELEASE BLOCKED" in result.stderr


def test_constraints_are_exact_and_hashed_without_generated_outputs():
    text = (ROOT / "requirements/constraints-py313-win-amd64.txt").read_text(encoding="utf-8")
    assert "Pillow==11.3.0" in text
    assert "open3d==0.20.0" in text
    # InfoField3D's analytic ray integrals / SLSQP optimizer (sim/infofield3d.py).
    assert "scipy==1.18.1" in text
    assert "pyqtribbon==0.7.8" in text
    assert "PySide6-Essentials==6.12.1" in text
    assert text.count("--hash=sha256:") == 16
    assert "build/" not in text and "results/" not in text


def test_dependency_lock_gate_passes():
    result = subprocess.run(
        [sys.executable, "tools/check_dependency_lock.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_ci_has_cpu_required_and_cli_gates():
    text = (ROOT / ".github/workflows/quality.yml").read_text(encoding="utf-8")
    assert "cpu-required:" in text
    assert "pip check" in text
    assert "git diff --check" in text
    assert "inspect_studio validate" in text
    assert "timing.json" in text
