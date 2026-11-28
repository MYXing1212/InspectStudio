"""The config path reaches `PlannerSettings::jointSampleStepRad`.

`joint_sample_step_rad` was the last planner knob with a kernel binding, a
kernel validator and a kernel diagnostic but **no Python caller**: `cli.py`
built a `PlannerSettings` and never assigned it, so a value written into
`configs/cell.json` had no effect and left no trace that it had none.

These tests are written in two arms on purpose.

* Arm A sets a step fine enough that the per-segment sample cap bites, and
  checks that the kernel reports *that exact configured value* back in
  `joint_sampling_truncated`. This proves the value travelled from JSON to
  `setSettings`.
* Arm B leaves the key at its factory value and checks that no truncation is
  reported. This is the arm that can actually fail for the original defect: if
  the plumbing were removed again, arm A would still pass (the built-in default
  happens not to truncate at 0.05), but arm B pins the *default* behaviour and
  arm A pins the *override* behaviour, so only the pair distinguishes "the value
  arrives" from "the value is ignored and the default was quiet anyway".

The combination is what makes the pair meaningful; neither arm alone does.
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

#: Matches the kernel's truncation label. The number formatting is
#: `std::defaultfloat` with `setprecision(10)` (`cpp/src/Planner.cpp:1127`), so
#: values may arrive as `1e-05` or `1.050789622e-05`.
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
    """Runs ``python -m inspect_studio`` and captures both streams as text."""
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
    """Arm A: a step of 1e-5 rad, far below what the cap can honour."""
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
    """Arm B: the shipped configuration, unmodified."""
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
    """Arm A: the configured value reaches the kernel and comes back verbatim."""
    result, out = fine_step_run
    assert result.returncode == 0, result.stderr

    records = truncations(out)
    assert records, (
        "a 1e-05 rad step must exceed the 20000-sample cap on at least one "
        "segment; no joint_sampling_truncated means the configured value never "
        "reached PlannerSettings"
    )

    for record in records:
        assert int(record["cap"]) == 20000
        assert int(record["requested"]) > 20000, (
            "the label is only meaningful when the cap actually bit"
        )
        # float() rather than string comparison: the kernel prints the same
        # number in several legal spellings (`1e-05`, `1.00000e-05`).
        assert float(record["configured"]) == 1e-05, (
            f"the reported configured step is {record['configured']}, not the "
            "1e-05 the caller asked for"
        )
        assert float(record["effective"]) > float(record["configured"]), (
            "effective_step_rad must be coarser than the requested step, "
            "otherwise nothing was truncated"
        )


def test_the_factory_step_truncates_nothing(factory_step_run):
    """Arm B: at the shipped 0.05 rad no segment hits the cap.

    This is the arm that fails when the plumbing is removed *and* someone
    mistakes "no truncation" for "the value was honoured" -- it pins the
    default, so a silent regression to "the key is ignored" cannot hide behind
    the default being quiet.
    """
    result, out = factory_step_run
    assert result.returncode == 0, result.stderr
    assert truncations(out) == []


def test_the_two_arms_disagree_on_the_same_configuration(fine_step_run, factory_step_run):
    """The pair is only informative because the same scene gives two answers."""
    fine_result, fine_out = fine_step_run
    factory_result, factory_out = factory_step_run
    assert fine_result.returncode == 0 and factory_result.returncode == 0
    assert len(truncations(factory_out)) == 0
    assert len(truncations(fine_out)) > 0


def test_the_accessor_reads_the_factory_value_and_follows_an_override():
    """The accessor is the only place the JSON value becomes a float."""
    from inspect_studio.config import load_config

    shipped = load_config(ROOT / "configs")
    assert shipped.joint_sample_step_rad() == 0.05, (
        "configs/cell.json must state the same 0.05 as Planner.h; a mismatch "
        "would silently change the default resolution for every caller"
    )

    overridden = load_config(
        ROOT / "configs", overrides=("cell.planner.joint_sample_step_rad=0.02",)
    )
    assert overridden.joint_sample_step_rad() == 0.02


def test_a_non_positive_step_is_rejected_by_the_kernel(tmp_path):
    """Validation has one home: `setSettings`, not a copy in Python.

    The message asserted below is the kernel's own wording, so a Python-side
    range check that answered first would change it and fail here.
    """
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
