# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T14 B: MotionTiming side-channel artefact, limits and determinism (v1.1)."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import inspect_core as core

from inspect_studio import agent as agent_contract
from inspect_studio.config import ConfigError, load_config
from inspect_studio.report import ARTIFACT_MOTION_TIMING, DETERMINISTIC_ARTIFACTS

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
V = [2.0] * 6
A = [4.0] * 6
J = [12.0] * 6


def _trajectory(qs):
    traj = core.Trajectory()
    waypoints = []
    for values in qs:
        waypoint = core.Waypoint()
        waypoint.q = list(values)
        waypoints.append(waypoint)
    # def_readwrite copies std::vector across the boundary: assign as a whole.
    traj.waypoints = waypoints
    return traj


def _payload(qs, method=core.TimeLawMethod.trapezoidal, v=None, a=None, j=None):
    timing = core.compute_time_law(
        _trajectory(qs), method, v if v is not None else V,
        a if a is not None else A, j if j is not None else J,
    )
    return json.loads(timing.to_json())


def _q(delta=0.0, joint=0):
    values = [0.0] * 6
    values[joint] = delta
    return values


def _scurve_profile_area(motion, steps=20000):
    """Numerically integrate the full symmetric 7-segment speed curve.

    Published field semantics (design/08 v1.1 §B.4): t_accel_s = 2*tJ + tA is
    the COMPLETE accel ramp (jerk-up + constant-accel + jerk-down); the decel
    ramp mirrors it; t_total_s = 2*t_accel_s + t_cruise_s.
    """
    vpk, apk, jpk = (motion["v_peak_rad_s"], motion["a_peak_rad_s2"],
                     motion["jerk_peak_rad_s3"])
    t_acc, t_cru = motion["t_accel_s"], motion["t_cruise_s"]
    if vpk <= 0.0 or apk <= 0.0 or jpk <= 0.0:
        return 0.0
    tj = apk / jpk  # a_peak == j_peak * tJ holds in SCurveAccel
    ta = max(0.0, t_acc - 2.0 * tj)
    t_total = 2.0 * t_acc + t_cru

    def v_of(t):
        if t > t_acc + t_cru:  # mirrored deceleration ramp
            t = t_total - t
        if t <= 0.0:
            return 0.0
        if t >= t_acc:
            return vpk
        if t < tj:
            return 0.5 * jpk * t * t
        if t < tj + ta:
            return 0.5 * jpk * tj * tj + apk * (t - tj)
        s = t - tj - ta
        return 0.5 * jpk * tj * tj + apk * ta + apk * s - 0.5 * jpk * s * s

    dt = t_total / steps
    return sum(0.5 * (v_of(i * dt) + v_of((i + 1) * dt)) * dt for i in range(steps))


def run_cli(*args, cwd=ROOT, timeout=300.0):
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    environment["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, "-m", "inspect_studio", *args], cwd=str(cwd),
        env=environment, capture_output=True, text=True, encoding="utf-8", timeout=timeout,
    )


def _test_config(tmp_path, mutate=None):
    directory = tmp_path / "configs"
    shutil.copytree(CONFIGS, directory)
    if mutate:
        path = directory / "robot.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        mutate(document)
        path.write_text(json.dumps(document), encoding="utf-8")
    return load_config(str(directory))


def test_golden_four_piece_untouched():
    stored = json.loads((ROOT / "tests" / "data" / "golden_trajectory.json").read_text(encoding="utf-8"))
    payload = _payload([_q(0.0), _q(1.5)])
    assert len(stored) == 13
    assert len(stored["waypoints"][0]) == 8
    assert all(len(segment) == 7 for segment in stored["segments"])
    assert "motion_timing" not in payload
    assert payload["method"] == "trapezoidal"


def test_trapezoidal_full_profile():
    payload = _payload([_q(0.0), _q(2.0)])
    segment, joint = payload["segments"][0], payload["segments"][0]["joints"][0]
    assert segment["profile"] == "trapezoid"
    assert joint["v_peak_rad_s"] == pytest.approx(2.0)
    assert joint["a_peak_rad_s2"] == pytest.approx(4.0)
    assert joint["t_cruise_s"] > 0.0
    assert joint["t_accel_s"] == pytest.approx(0.5)
    assert joint["jerk_peak_rad_s3"] == 0.0


def test_triangular_degenerate_short_travel():
    payload = _payload([_q(0.0), _q(0.5)])
    segment, joint = payload["segments"][0], payload["segments"][0]["joints"][0]
    assert segment["profile"] == "triangle"
    assert 0.0 < joint["v_peak_rad_s"] < 2.0
    assert joint["t_cruise_s"] == 0.0
    assert all(math.isfinite(value) for value in joint.values() if isinstance(value, (int, float)))


def test_zero_delta_is_degenerate_no_divzero():
    payload = _payload([_q(0.0), _q(0.0)])
    segment, joint = payload["segments"][0], payload["segments"][0]["joints"][0]
    assert segment["profile"] == "degenerate"
    assert payload["total_duration_s"] == 0.0
    assert joint["v_peak_rad_s"] == 0.0
    assert all(math.isfinite(value) for value in joint.values() if isinstance(value, (int, float)))


def test_multi_joint_sync_uses_dominant_time():
    end = _q(0.5, 0)
    end[1] = 2.0
    payload = _payload([_q(0.0), end])
    segment = payload["segments"][0]
    assert segment["duration_s"] == pytest.approx(
        max(joint["t_total_s"] for joint in segment["joints"])
    )
    assert segment["dominant_joint"] == 1
    assert segment["profile"] == "trapezoid"
    for joint in segment["joints"]:
        assert joint["v_peak_rad_s"] <= 2.0 + 1e-12
        assert joint["a_peak_rad_s2"] <= 4.0 + 1e-12


def test_multi_joint_stretch_preserves_travel():
    """Slow joints are stretched to the dominant time with speed scaled down,
    so integral(v dt) still equals delta_rad (design/08 v1.1 §B.4)."""
    end = _q(0.5, 0)
    end[1] = 2.0  # dominant joint: trapezoid, T_seg = 1.5 s
    payload = _payload([_q(0.0), end])
    segment = payload["segments"][0]
    assert segment["dominant_joint"] == 1
    assert segment["duration_s"] == pytest.approx(1.5)
    for joint in segment["joints"]:
        if joint["delta_rad"] <= 1e-12:  # zero-span joints have no tTotal
            continue
        area = joint["v_peak_rad_s"] * (
            joint["t_accel_s"] + joint["t_cruise_s"]
        )
        assert area == pytest.approx(joint["delta_rad"], rel=1e-9)
        assert joint["t_total_s"] == pytest.approx(segment["duration_s"])
        assert joint["v_peak_rad_s"] <= 2.0 + 1e-12
        assert joint["a_peak_rad_s2"] <= 4.0 + 1e-12
        assert joint["jerk_peak_rad_s3"] <= 12.0 + 1e-12


def test_scurve_seven_segment_and_degenerate():
    long_run = _payload([_q(0.0), _q(2.0)], core.TimeLawMethod.scurve)
    short_run = _payload([_q(0.0), _q(0.01)], core.TimeLawMethod.scurve)
    for payload in (long_run, short_run):
        assert payload["segments"][0]["profile"] == "scurve"
        for joint in payload["segments"][0]["joints"]:
            assert joint["jerk_peak_rad_s3"] <= 12.0 + 1e-12
            assert joint["v_peak_rad_s"] <= 2.0 + 1e-12
            assert math.isfinite(joint["t_total_s"])
    assert short_run["total_duration_s"] < long_run["total_duration_s"]


def test_scurve_travel_conservation():
    """S-curve v(t) area must equal each joint's delta (design/08 §B.2)."""
    for delta in (0.01, 0.5, 2.0, 100.0):
        payload = _payload([_q(0.0), _q(delta)], core.TimeLawMethod.scurve,
                           v=[2.0] * 6, a=[4.0] * 6, j=[12.0] * 6)
        joint = payload["segments"][0]["joints"][0]
        vPeak, aPeak, jPeak = (joint["v_peak_rad_s"], joint["a_peak_rad_s2"],
                               joint["jerk_peak_rad_s3"])
        # a_peak == j_peak * tJ in SCurveAccel, so tJ=aPeak/jPeak and
        # tA=vPeak/aPeak-tJ (independent of published t_accel_s).
        tJ = aPeak / jPeak
        tA = vPeak / aPeak - tJ
        dAcc = aPeak * tJ * tJ + 1.5 * aPeak * tJ * tA + 0.5 * aPeak * tA * tA
        area = 2.0 * dAcc + vPeak * joint["t_cruise_s"]
        assert area == pytest.approx(delta, rel=1e-6), (delta, area)
        assert joint["t_accel_s"] == pytest.approx(2.0 * tJ + tA, rel=1e-9)
        assert joint["t_total_s"] == pytest.approx(
            2.0 * joint["t_accel_s"] + joint["t_cruise_s"], rel=1e-9)
        assert joint["v_peak_rad_s"] <= 2.0 + 1e-12
        assert joint["a_peak_rad_s2"] <= 4.0 + 1e-12
        assert joint["jerk_peak_rad_s3"] <= 12.0 + 1e-12
        # extra: numeric integral of the full accel+cruise+decel rebuild
        assert _scurve_profile_area(joint) == pytest.approx(delta, rel=1e-3), delta


def test_waypoint_times_monotonic_and_identity():
    payload = _payload([_q(0.0), _q(1.5), _q(2.5)])
    times = payload["waypoint_times_s"]
    assert payload["waypoint_indices"] == [0, 1, 2]
    assert len(times) == 3
    assert times[0] == 0.0
    assert all(later >= earlier for earlier, later in zip(times, times[1:]))
    assert payload["total_duration_s"] == pytest.approx(times[-1])
    assert len(payload["segments"]) == len(times) - 1


def test_both_profiles_respect_limits():
    trajectory = _trajectory([_q(0.0), _q(1.8)])
    for method, jerk in ((core.TimeLawMethod.trapezoidal, []), (core.TimeLawMethod.scurve, J)):
        payload = json.loads(core.compute_time_law(
            trajectory, method, V, A, jerk
        ).to_json())
        for joint in payload["segments"][0]["joints"]:
            assert joint["v_peak_rad_s"] <= 2.0 + 1e-12
            assert joint["a_peak_rad_s2"] <= 4.0 + 1e-12
            assert joint["jerk_peak_rad_s3"] <= (12.0 if jerk else 0.0) + 1e-12


def test_null_limits_skip_with_warning(tmp_path):
    config = _test_config(tmp_path)
    assert config.motion_limits() == (None, None, None)
    source, reason = config.motion_limits_status()
    assert source == "none" and "velocity_max_rad_s" in reason
    out = tmp_path / "skip"
    result = run_cli("run", "--headless", "--time-law", "trapezoidal", "--out", str(out))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    timing = report["motion_timing"]
    assert timing["status"] == "skipped"
    assert "velocity_max_rad_s" in timing["skip_reason"]
    assert "0" in timing["skip_reason"]
    assert any("motion_timing_skipped" in warning for warning in report["warnings"])
    if (out / ARTIFACT_MOTION_TIMING).exists():
        assert json.loads((out / ARTIFACT_MOTION_TIMING).read_text(encoding="utf-8")) == timing


def test_assume_uses_simulation_limits_and_marks_source(tmp_path):
    out = tmp_path / "assume"
    result = run_cli(
        "run", "--headless", "--time-law", "trapezoidal",
        "--time-law-assume", "--out", str(out),
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["motion_timing"]["source"] == "simulation_assumption"
    assert any("simulation_assumptions" in warning for warning in report["warnings"])
    assert (out / ARTIFACT_MOTION_TIMING).is_file()
    assert json.loads((out / ARTIFACT_MOTION_TIMING).read_text(encoding="utf-8")) == report["motion_timing"]


def test_illegal_limits_fail_loud(tmp_path):
    config = _test_config(tmp_path, lambda doc: doc["joints"][2].update(
        {"velocity_max_rad_s": 0.0}
    ))
    with pytest.raises(ConfigError) as excinfo:
        config.motion_limits(assume=True)
    assert excinfo.value.to_payload()["details"]["violations"][0]["joint_index"] == 2
    with pytest.raises(core.InspectRuntimeError) as core_exc:
        core.compute_time_law(
            _trajectory([_q(0.0), _q(1.0)]), core.TimeLawMethod.trapezoidal,
            [2.0, 2.0, 0.0, 2.0, 2.0, 2.0], A, [],
        )
    assert core_exc.value.args[0]["code"] == "CONFIG_INVALID"
    assert json.loads(core_exc.value.args[0]["details"])["joint"] == 2


def test_motion_timing_json_deterministic(tmp_path):
    assert ARTIFACT_MOTION_TIMING in DETERMINISTIC_ARTIFACTS
    first, second = tmp_path / "first", tmp_path / "second"
    for out in (first, second):
        result = run_cli(
            "run", "--headless", "--time-law", "trapezoidal",
            "--time-law-assume", "--out", str(out),
        )
        assert result.returncode == 0, result.stderr
    assert (first / ARTIFACT_MOTION_TIMING).read_bytes() == \
           (second / ARTIFACT_MOTION_TIMING).read_bytes()
    assert (first / "report.json").read_bytes() == (second / "report.json").read_bytes()


def test_default_off_keeps_report_bytes(tmp_path):
    default, explicit = tmp_path / "default", tmp_path / "off"
    a = run_cli("run", "--headless", "--out", str(default))
    b = run_cli("run", "--headless", "--time-law", "off", "--out", str(explicit))
    assert a.returncode == b.returncode == 0
    assert a.stdout == b.stdout
    assert (default / "report.json").read_bytes() == (explicit / "report.json").read_bytes()
    report = json.loads(a.stdout)
    assert "motion_timing" not in report
    assert not (default / ARTIFACT_MOTION_TIMING).exists()
    assert report["reproducibility"]["deterministic_artifacts"] == [
        "report.json", "trajectory.json", "coverage.json", "uncovered_points.json", "summary.md"
    ]


def test_agent_schema_unchanged():
    schemas = json.loads(agent_contract.dumps_schemas())
    run_plan = next(item for item in schemas["tools"] if item["name"] == "run_plan")
    assert run_plan["parameters"]["additionalProperties"] is False
    assert len(run_plan["parameters"]["properties"]) == 7
    assert "time_law" not in json.dumps(schemas)
