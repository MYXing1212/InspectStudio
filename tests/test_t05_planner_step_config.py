"""The config path reaches `PlannerSettings::jointSampleStepRad`.

`joint_sample_step_rad` was the last planner knob with a kernel binding, a
kernel validator and a kernel diagnostic but **no Python caller**: `cli.py`
built a `PlannerSettings` and never assigned it, so a value written into
`configs/cell.json` had no effect and left no trace that it had none.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXIT_CONFIG = 2

TRUNCATION = re.compile(
    r"^joint_sampling_truncated: seg=(?P<seg>\d+)"
    r" requested_steps=(?P<requested>\d+)"
    r" cap=(?P<cap>\d+)"
    r" driver=(?P<driver>\S+)"
    r" span_rad=(?P<span>\S+)"
    r" configured_step_rad=(?P<configured>\S+)"
    r" effective_step_rad=(?P<effective>\S+)"
)


def run_cli(*args: str, timeout: float = 300.0) -> subprocess.CompletedProcess:
    """Runs ``python -m inspect_studio`` and captures both streams as text.

    Uses an explicit feasible target: the shipped capability cannot certify
    100% of the reference target, which is unrelated to step truncation.
    """
    if args and args[0] == "run" and "--target-coverage" not in args:
        if "--sensors" not in args and "--scanner-template" not in args:
            args = (*args, "--sensors", str(ROOT / "configs" / "sensors.json"))
        if "--target-coverage" not in args:
            args = (*args, "--target-coverage", "0.85")
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    environment["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, "-m", "inspect_studio", *args],
        cwd=str(ROOT),
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
    )


def truncations(out_dir: Path) -> list[re.Match[str]]:
    """Every parseable `joint_sampling_truncated` record in the trajectory."""
    document = json.loads((out_dir / "trajectory.json").read_text(encoding="utf-8"))
    found: list[re.Match[str]] = []
    for segment in document["segments"]:
        for diagnostic in segment["diagnostics"]:
            if not diagnostic.startswith("joint_sampling_truncated"):
                continue
            match = TRUNCATION.match(diagnostic)
            assert match is not None, f"unparseable truncation record: {diagnostic!r}"
            found.append(match)
    return found


@pytest.fixture(scope="module")
def fine_step_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("t05_step_fine")
    result = run_cli(
        "run",
        "--config", str(ROOT / "configs" / "cell.json"),
        "--fidelity", "mid",
        "--backend", "cpu",
        "--headless",
        "--out", str(out),
        "--set", "sensors.simulation_assumptions.area_structured_light.imaging.mode=geometric_proxy",
        "--set", "cell.planner.joint_sample_step_rad=1e-05",
    )
    return result, out


@pytest.fixture(scope="module")
def factory_step_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("t05_step_factory")
    result = run_cli(
        "run",
        "--config", str(ROOT / "configs" / "cell.json"),
        "--fidelity", "mid",
        "--backend", "cpu",
        "--headless",
        "--out", str(out),
        "--set", "sensors.simulation_assumptions.area_structured_light.imaging.mode=geometric_proxy",
    )
    return result, out


def test_a_fine_configured_step_is_reported_as_truncated(fine_step_run):
    result, out = fine_step_run
    assert result.returncode == 0, result.stderr
    records = truncations(out)
    assert records
    for record in records:
        assert int(record["cap"]) == 20000
        assert int(record["requested"]) > 20000
        assert float(record["configured"]) == 1e-05
        assert float(record["effective"]) > float(record["configured"])


def test_the_factory_step_truncates_nothing(factory_step_run):
    result, out = factory_step_run
    assert result.returncode == 0, result.stderr
    assert truncations(out) == []


def test_the_two_arms_disagree_on_the_same_configuration(fine_step_run, factory_step_run):
    fine_result, fine_out = fine_step_run
    factory_result, factory_out = factory_step_run
    assert fine_result.returncode == 0 and factory_result.returncode == 0
    assert len(truncations(factory_out)) == 0
    assert len(truncations(fine_out)) > 0


def test_the_accessor_reads_the_factory_value_and_follows_an_override():
    from inspect_studio.config import load_config

    shipped = load_config(ROOT / "configs")
    assert shipped.joint_sample_step_rad() == 0.05
    overridden = load_config(
        ROOT / "configs", overrides=("cell.planner.joint_sample_step_rad=0.02",)
    )
    assert overridden.joint_sample_step_rad() == 0.02


def test_a_non_positive_step_is_rejected_by_the_kernel(tmp_path):
    result = run_cli(
        "run",
        "--config", str(ROOT / "configs" / "cell.json"),
        "--fidelity", "mid",
        "--backend", "cpu",
        "--headless",
        "--out", str(tmp_path),
        "--set", "cell.planner.joint_sample_step_rad=-1",
    )
    assert result.returncode == EXIT_CONFIG, result.stderr
    payload = json.loads(result.stdout)
    assert payload["code"] == "CONFIG_INVALID"
    assert payload["details"]["field"] == "planner.joint_sample_step_rad"
    assert payload["message"] == (
        "PlannerSettings::jointSampleStepRad must be finite and positive"
    )


def test_max_planning_time_is_a_structured_timeout(tmp_path):
    result = run_cli(
        "run",
        "--config", str(ROOT / "configs" / "cell.json"),
        "--fidelity", "mid",
        "--backend", "cpu",
        "--headless",
        "--out", str(tmp_path),
        "--set", "cell.scene.max_planning_time_s=1e-12",
    )
    assert result.returncode == 3, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "error"
    assert payload["code"] == "PLANNING_TIMEOUT"
    assert payload["details"]["partial_result_discarded"] is True
    assert payload["details"]["max_planning_time_s"] == pytest.approx(1e-12)
