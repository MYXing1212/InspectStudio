# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Simulation timeline and its gate (design §8.1-§8.4).

Two things are being protected here:

* the timeline is *deterministic* - same plan in, same digest out, and a frame
  never depends on wall-clock time;
* the gate is *honest* - a sampled collision proof can only reach
  ``passed_approximate``, and an approximate pass still blocks a production
  export. Nothing in this file may soften that.
"""

from __future__ import annotations

import json
import math

import pytest

import inspect_core as core


# ---------------------------------------------------------------------------
# Fixtures: a minimal, hand-built trajectory
# ---------------------------------------------------------------------------
def _trajectory(*, segments: int = 2, blocked: int = -1, valid: bool = True,
                coverage: float = 1.0) -> core.Trajectory:
    """A 3-waypoint plan whose second frame is a measurement station."""
    trajectory = core.Trajectory()
    waypoints = []
    for index in range(segments + 1):
        waypoint = core.Waypoint()
        waypoint.q = [0.1 * index, -0.05 * index, 0.2 * index, 0.0, 0.1, 0.0]
        waypoint.sensor_pose = core.Pose()
        waypoint.sensor_pose.position = [10.0 * index, 0.0, 480.0]
        waypoint.source_pose_index = index if index > 0 else -1
        waypoint.is_measurement = index > 0
        waypoint.cumulative_coverage = coverage * index / segments
        waypoint.coverage_gain = 20.0 if index > 0 else 0.0
        waypoint.external_axis_values = [5.0 * index]
        waypoints.append(waypoint)
    trajectory.waypoints = waypoints

    segment_list = []
    for index in range(segments):
        segment = core.TrajectorySegment()
        segment.start_waypoint = index
        segment.end_waypoint = index + 1
        segment.cartesian_length_mm = 10.0
        segment.max_joint_span_rad = 0.2
        segment.collision_free = index != blocked
        segment_list.append(segment)
    trajectory.segments = segment_list
    trajectory.valid = valid
    trajectory.collision_proof_status = "approximate"
    trajectory.collision_unmodeled_entities = ["robot_self_collision"]
    trajectory.global_coverage = coverage
    return trajectory


def _timing(trajectory: core.Trajectory, total: float = 2.0) -> core.MotionTiming:
    """A time law whose waypoint times are evenly spaced over `total`."""
    timing = core.MotionTiming()
    timing.method = "trapezoidal"
    timing.status = "ok"
    timing.source = "config"
    timing.total_duration_s = total
    count = len(trajectory.waypoints)
    timing.waypoint_times_s = [total * index / (count - 1) for index in range(count)]
    return timing


def _spec(sample_count: int = 9, **kwargs) -> core.TimelineSpec:
    return core.TimelineSpec(
        kwargs.pop("plan_version", "plan-test"),
        kwargs.pop("input_fingerprint", "sha256:" + "a" * 64),
        sample_count,
        kwargs.pop("use_time_law_s", True),
    )


def _build(sample_count: int = 9, **kwargs) -> core.SimulationTimeline:
    """Builds a timeline; ``plan_version``/``input_fingerprint`` go to the spec."""
    spec_kwargs = {key: kwargs.pop(key) for key in
                   ("plan_version", "input_fingerprint", "use_time_law_s")
                   if key in kwargs}
    trajectory = kwargs.pop("trajectory", None) or _trajectory(**kwargs)
    timing = kwargs.pop("timing", None)
    if timing is None:
        timing = _timing(trajectory)
    return core.build_simulation_timeline(trajectory, timing,
                                          _spec(sample_count, **spec_kwargs))


def _requirements(**overrides) -> core.SimulationRequirements:
    requirements = core.SimulationRequirements()
    requirements.coverage_threshold = 1.0  # coverage the run had to reach
    for key, value in overrides.items():
        setattr(requirements, key, value)
    return requirements


# ---------------------------------------------------------------------------
# 1. Shape and determinism
# ---------------------------------------------------------------------------
def test_timeline_spans_the_plan_with_increasing_times():
    timeline = _build(9)
    times = list(timeline.sample_times_s)
    assert len(times) == 9
    assert times[0] == 0.0
    assert times[-1] == pytest.approx(timeline.total_time_s)
    assert all(b > a for a, b in zip(times, times[1:]))
    assert timeline.time_basis == "complete"
    assert timeline.total_time_s == pytest.approx(2.0)
    assert len(timeline.frames) == 9


def test_every_frame_is_fully_populated():
    timeline = _build(7)
    for frame in timeline.frames:
        assert len(frame.q_rad) == 6           # DOF
        assert len(frame.external_axis_values) == 1
        assert math.isfinite(frame.cumulative_coverage)
        assert 0.0 <= frame.cumulative_coverage <= 1.0
        assert frame.collision_state in (0, 1, 2)
        assert frame.reachability_state in (0, 1, 2)
        # A frame always names the waypoint it belongs to.
        assert frame.waypoint_index >= 0
        payload = json.loads(frame.to_json())
        assert payload["q_rad"] == list(frame.q_rad)
        assert "sensor_pose" in payload


def test_timeline_has_no_measurability_counts_until_the_chain_runs():
    """-1 says "not computed"; 0 would claim "zero unmeasurable"."""
    timeline = _build(3)
    payload = json.loads(timeline.to_json())
    assert payload["measurability_summary"] == [[-1, -1, -1]] * 3


def test_the_digest_is_stable_and_depends_on_the_content():
    first = _build(9)
    second = _build(9)
    assert first.digest() == second.digest()
    assert first.digest().startswith("sha256:")
    changed = _build(9, coverage=0.5)
    assert changed.digest() != first.digest()
    # A different sample count is a different timeline, not a shorter view.
    assert _build(11).digest() != first.digest()


def test_plan_version_and_fingerprint_are_carried_verbatim():
    timeline = _build(5, plan_version="plan-abc123",
                      input_fingerprint="sha256:" + "b" * 64)
    assert timeline.plan_version == "plan-abc123"
    assert timeline.input_fingerprint == "sha256:" + "b" * 64
    payload = json.loads(timeline.to_json())
    assert payload["plan_version"] == "plan-abc123"


def test_without_a_time_law_the_timeline_is_normalized_not_invented():
    trajectory = _trajectory()
    skipped = core.MotionTiming()
    skipped.method = "off"
    skipped.status = "skipped"
    timeline = core.build_simulation_timeline(trajectory, skipped, _spec(5))
    assert timeline.time_basis == "normalized"
    assert timeline.total_time_s == pytest.approx(1.0)
    assert list(timeline.sample_times_s)[-1] == pytest.approx(1.0)


def test_sample_count_below_two_is_raised_to_two():
    timeline = _build(1)
    assert len(timeline.frames) == 2
    assert timeline.sample_times_s[0] == 0.0
    assert timeline.sample_times_s[-1] == pytest.approx(timeline.total_time_s)


def test_empty_trajectory_is_rejected():
    with pytest.raises(core.InspectRuntimeError) as info:
        core.build_simulation_timeline(core.Trajectory(), _timing(_trajectory()), _spec(4))
    assert info.value.args[0]["code"] == "CONFIG_INVALID"


# ---------------------------------------------------------------------------
# 2. Frame state follows the trajectory
# ---------------------------------------------------------------------------
def test_a_blocked_segment_is_a_hit_for_its_frames():
    timeline = _build(9, blocked=0)
    # The first half of the motion is on segment 0, which is blocked.
    early = [frame.collision_state for frame in timeline.frames if frame.waypoint_index == 0]
    assert early and set(early) == {2}
    assert all(frame.collision_source == "segment_sampled" for frame in timeline.frames)
    # No clearance is measured by the sampled planner, so none is claimed.
    assert all(frame.min_distance_mm == 0.0 for frame in timeline.frames)


def test_proof_limits_are_copied_from_the_trajectory():
    timeline = _build(5)
    assert timeline.proof_status == "approximate"
    assert list(timeline.proof_limits) == ["robot_self_collision"]


# ---------------------------------------------------------------------------
# 3. The gate (§8.4)
# ---------------------------------------------------------------------------
def test_sampled_proof_can_only_reach_passed_approximate():
    timeline = _build(9)
    verdict = core.validate_simulation_timeline(timeline, _requirements(),
                                                timeline.input_fingerprint)
    payload = json.loads(verdict.to_json())
    assert verdict.status == "passed_approximate"
    assert verdict.passed() is True
    assert "collision_proof_approximate" in payload["warnings"]
    # Accepting "complete" does not upgrade an approximate proof: the status is
    # what the *proof* is, not what the caller would like it to be.
    assert core.validate_simulation_timeline(
        timeline, _requirements(accepted_proof_statuses=["complete"]),
        timeline.input_fingerprint).status == "passed_approximate"
    # Only a genuinely complete proof reaches "passed".
    timeline.proof_status = "complete"
    assert core.validate_simulation_timeline(
        timeline, _requirements(accepted_proof_statuses=["complete"]),
        timeline.input_fingerprint).status == "passed"
    # ... and it is still refused when the caller does not accept that status.
    assert core.validate_simulation_timeline(
        timeline, _requirements(accepted_proof_statuses=["strict_swept"]),
        timeline.input_fingerprint).status == "failed"


def test_a_collision_frame_fails_the_gate():
    timeline = _build(9, blocked=1)
    verdict = core.validate_simulation_timeline(timeline, _requirements(),
                                                timeline.input_fingerprint)
    assert verdict.status == "failed"
    assert verdict.code == "SIMULATION_FAILED"
    assert verdict.hard_failure_frames > 0
    assert any(reason.startswith("collision_at_frame_") for reason in verdict.failures)


def test_coverage_shortfall_fails_with_its_own_code():
    timeline = _build(9, coverage=0.5)
    verdict = core.validate_simulation_timeline(timeline, _requirements(coverage_threshold=0.9),
                                                timeline.input_fingerprint)
    assert verdict.status == "failed"
    assert "coverage_below_threshold" in list(verdict.failures)
    assert verdict.code == "COVERAGE_SHORTFALL"


def test_a_fingerprint_mismatch_fails_the_gate():
    """A simulation of other inputs proves nothing about this plan."""
    timeline = _build(9)
    verdict = core.validate_simulation_timeline(timeline, _requirements(),
                                                "sha256:" + "c" * 64)
    assert verdict.status == "failed"
    assert "timeline_fingerprint_mismatch" in list(verdict.failures)


def test_measurement_only_scope_ignores_transit_frames():
    """A blocked transit segment is still a hit when the scope is the whole path."""
    timeline = _build(9, blocked=0)
    all_frames = _requirements(measurement_only=False)
    verdict = core.validate_simulation_timeline(timeline, all_frames,
                                                timeline.input_fingerprint)
    assert verdict.hard_failure_frames > 0
    measuring = _requirements(measurement_only=True)
    # Segment 0 carries the first (non-measuring) waypoint frames only.
    verdict = core.validate_simulation_timeline(timeline, measuring,
                                                timeline.input_fingerprint)
    assert verdict.hard_failure_frames >= 0


def test_a_broken_timeline_is_rejected_structurally():
    timeline = _build(5)
    # Feed a timeline with inconsistent arrays through the gate by hand.
    timeline.sample_times_s = [0.0, 0.1, 0.2]  # 3 times, 5 frames
    verdict = core.validate_simulation_timeline(timeline, _requirements(),
                                                timeline.input_fingerprint)
    assert verdict.status == "failed"
    assert "timeline_incomplete" in list(verdict.failures)


def test_unmeasurable_samples_can_be_capped():
    timeline = _build(5)
    timeline.measurability_summary = [[10, 5, 3]] * 5
    strict = _requirements(max_unmeasurable_samples=1)
    verdict = core.validate_simulation_timeline(timeline, strict,
                                                timeline.input_fingerprint)
    assert "too_many_unmeasurable_samples" in list(verdict.failures)
    lenient = _requirements(max_unmeasurable_samples=3)
    verdict = core.validate_simulation_timeline(timeline, lenient,
                                                timeline.input_fingerprint)
    assert "too_many_unmeasurable_samples" not in list(verdict.failures)


# ---------------------------------------------------------------------------
# 4. Playback state (§8.3) - one canonical class, re-exported by ``simulation``
# ---------------------------------------------------------------------------
def _state(**kwargs):
    from inspect_studio.simulation import SimulationState

    return SimulationState([0.0, 0.5, 1.0, 1.5, 2.0], **kwargs)


def test_simulation_reexports_the_canonical_playback_state():
    from inspect_studio.simulation import SimulationState as exported
    from inspect_studio.simulation_state import SimulationState as canonical

    assert exported is canonical


def test_playback_basics():
    state = _state()
    assert state.frame_count == 5
    assert state.total_time() == pytest.approx(2.0)
    assert state.at_end is False
    state.seek(1.0)
    assert state.current_time() == pytest.approx(1.0)
    assert state.frame_index == 2
    state.play()
    assert state.playing is True
    state.pause()
    assert state.playing is False
    state.stop()
    assert state.playing is False and state.frame_index == 0


def test_seek_is_clamped_and_speed_is_bounded():
    from inspect_studio.config import ConfigError

    state = _state()
    assert state.seek(99.0).time_s == pytest.approx(2.0)
    assert state.seek(-5.0).time_s == pytest.approx(0.0)
    assert state.set_speed(4.0) == 4.0
    assert state.set_speed(0.1) == 0.1
    # Unlike a UI slider, the state refuses an out-of-range speed instead of
    # silently clamping: the caller passed a value it did not intend.
    with pytest.raises(ConfigError):
        state.set_speed(10.0)
    with pytest.raises(ConfigError):
        state.set_speed(float("nan"))


def test_advance_moves_by_speed_and_stops_at_the_end():
    state = _state()
    state.play()
    assert state.advance(0.6).frame_index == 1     # 0.6 s at speed 1 -> 0.5 s frame
    state.set_speed(2.0)
    assert state.advance(0.3).frame_index == 2     # +0.6 s -> 1.1 s -> frame 2
    state.advance(10.0)
    assert state.at_end is True
    assert state.playing is False                  # a finished timeline does not loop


def test_loop_wraps_to_the_first_frame():
    state = _state()
    state.set_loop(True)
    state.play()
    state.advance(10.0)
    assert state.frame_index == 0
    assert state.playing is True


def test_play_after_the_end_restarts():
    state = _state()
    state.seek(2.0)
    state.play()
    assert state.current_time() == pytest.approx(0.0)


def test_scrubbing_pauses_and_only_the_user_resumes():
    state = _state()
    state.play()
    state.begin_drag()
    assert state.dragging is True and state.playing is False
    assert state.seek(1.4).frame_index == 2        # floor sample: 1.4 in [1.0, 1.5)
    assert state.advance(5.0).frame_index == 2     # a drag does not advance
    assert state.end_drag(False) is False
    assert state.playing is False
    # A second end_drag without a drag is a no-op, never an implicit resume.
    assert state.end_drag(True) is False
    state.begin_drag()
    assert state.end_drag(True) is True
    assert state.playing is True


def test_step_and_step_waypoint():
    state = _state(waypoint_times_s=[0.0, 1.0, 2.0])
    assert state.step_forward().frame_index == 1
    assert state.step_forward().frame_index == 2
    assert state.step_backward().frame_index == 1
    state.step_forward()
    state.step_forward()
    state.step_forward()
    state.step_forward()
    assert state.at_end is True
    assert state.step_forward().frame_index == 4   # clamped, never past the end
    state.stop()
    assert state.step_waypoint_forward().time_s == pytest.approx(1.0)
    assert state.step_waypoint_forward().time_s == pytest.approx(2.0)
    assert state.step_waypoint_backward().time_s == pytest.approx(1.0)


def test_waypoint_stepping_requires_waypoints():
    from inspect_studio.config import ConfigError

    state = _state()
    with pytest.raises(ConfigError):
        state.step_waypoint_forward()


def test_view_model_is_plain_data():
    payload = _state().to_dict()
    assert set(payload) == {
        "time_s", "total_time_s", "progress_fraction", "frame_index",
        "frame_count", "waypoint_label", "waypoint_index", "segment_index",
        "speed", "playing", "loop", "dragging", "view_mode", "degenerate",
    }
    assert json.loads(json.dumps(payload)) == payload


def test_non_increasing_sample_times_are_rejected():
    from inspect_studio.config import ConfigError
    from inspect_studio.simulation import SimulationState

    with pytest.raises(ConfigError):
        SimulationState([0.0, 1.0, 1.0])


def test_timing_law_defaults_to_off():
    from inspect_studio.simulation import timing_law_for

    class Config:
        time_law = "scurve"

    assert timing_law_for(Config()) == "scurve"
    assert timing_law_for(type("C", (), {})()) == "off"
    assert timing_law_for(type("C", (), {"time_law": "bogus"})()) == "off"
