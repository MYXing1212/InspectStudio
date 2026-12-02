"""§11.7: pure playback controls of the simulation timeline (no GUI, no Open3D)."""

from __future__ import annotations

import math
import random

import pytest

from inspect_studio.config import ConfigError
from inspect_studio.simulation_state import (
    SPEED_MAX,
    SPEED_MIN,
    SPEED_PRESETS,
    SimulationState,
    TimelineCursor,
    ViewMode,
)

UNIFORM = [index / 10.0 for index in range(11)]  # 0.0 ... 1.0
WAYPOINTS = [0.0, 0.3, 0.7, 1.0]


def assert_cursor_consistent(state: SimulationState, cursor: TimelineCursor) -> None:
    times = state.sample_times
    assert 0.0 <= cursor.time_s <= state.total_time()
    assert 0 <= cursor.frame_index < len(times)
    assert cursor.time_s >= times[cursor.frame_index]
    assert cursor.time_s == pytest.approx(state.current_time())
    if cursor.frame_index < len(times) - 1:
        assert cursor.time_s < times[cursor.frame_index + 1]
    else:
        assert cursor.time_s == pytest.approx(state.total_time())


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------
def test_uniform_timeline_starts_at_first_frame() -> None:
    state = SimulationState(UNIFORM, WAYPOINTS)
    assert state.frame_count == 11
    assert state.total_time() == pytest.approx(1.0)
    assert state.current_time() == 0.0
    assert state.frame_index == 0
    assert not state.playing and not state.loop and not state.dragging
    assert state.speed == 1.0
    assert state.view_mode == ViewMode.FREE
    assert state.waypoint_label() == "1/4"
    assert state.progress_fraction() == 0.0
    assert not state.degenerate


@pytest.mark.parametrize(
    "times",
    [
        [1.0, 2.0, 3.0],  # must start at 0
        [0.0, 0.1, 0.1, 0.2],  # not strictly increasing
        [0.0, 0.2, 0.1],  # decreasing
        [0.0, float("nan")],
        [0.0, float("inf")],
        [0.0, "a"],
        [5.0],  # single frame still has to sit at t=0
    ],
)
def test_invalid_sample_times_are_rejected(times: list) -> None:
    with pytest.raises(ConfigError) as info:
        SimulationState(times)
    assert info.value.code == "CONFIG_INVALID"


@pytest.mark.parametrize(
    "waypoints",
    [[0.3, 0.1], [0.0, 0.0], [-0.1], [1.5], [0.0, float("nan")]],
)
def test_invalid_waypoints_are_rejected(waypoints: list) -> None:
    with pytest.raises(ConfigError):
        SimulationState(UNIFORM, waypoints)


# ---------------------------------------------------------------------------
# play / pause / resume / stop
# ---------------------------------------------------------------------------
def test_play_pause_resume_stop() -> None:
    state = SimulationState(UNIFORM)
    assert state.play() is True and state.playing
    assert state.advance(0.25).time_s == pytest.approx(0.25)
    assert state.pause() is True and not state.playing
    state.advance(1.0)
    assert state.current_time() == pytest.approx(0.25)  # paused: clock frozen
    assert state.resume() is True and state.playing
    assert state.resume() is False  # nothing to resume
    assert state.speed == 1.0  # resume never touches the speed
    state.set_speed(2.0)
    state.pause()
    assert state.resume() is True and state.speed == 2.0
    first = state.stop()
    assert isinstance(first, TimelineCursor)
    assert first.time_s == 0.0 and first.frame_index == 0
    assert not state.playing
    assert state.current_time() == 0.0 and state.progress_fraction() == 0.0
    assert state.advance(0.5).time_s == 0.0  # stopped: no motion
    # stop/reset also releases a pending drag.
    state.play()
    state.begin_drag()
    state.seek(0.8)
    state.reset()
    assert not state.dragging and not state.playing and state.current_time() == 0.0


def test_play_restarts_from_first_frame_when_parked_at_end() -> None:
    state = SimulationState(UNIFORM)
    state.seek(1.0)
    assert state.play()
    assert state.current_time() == 0.0
    assert state.advance(0.1).frame_index == 1


# ---------------------------------------------------------------------------
# speed
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("preset", SPEED_PRESETS)
def test_speed_presets_are_accepted(preset: float) -> None:
    state = SimulationState(UNIFORM)
    assert state.set_speed(preset) == preset
    assert state.speed == preset


@pytest.mark.parametrize("value", [0.1, 0.33, 1.7, 4.0])
def test_continuous_speed_is_accepted(value: float) -> None:
    state = SimulationState(UNIFORM)
    assert state.set_speed(value) == value


@pytest.mark.parametrize("value", [0.0, 0.05, 0.099, 4.01, 10.0, -1.0, float("nan"), float("inf"), "x"])
def test_speed_out_of_range_is_rejected(value: object) -> None:
    state = SimulationState(UNIFORM)
    with pytest.raises(ConfigError):
        state.set_speed(value)
    assert state.speed == 1.0


def test_cycle_speed_walks_presets_and_wraps() -> None:
    state = SimulationState(UNIFORM)
    assert [state.cycle_speed() for _ in range(6)] == [2.0, 4.0, 0.25, 0.5, 1.0, 2.0]
    state.set_speed(0.33)
    assert state.cycle_speed() == 0.5  # next preset above a continuous value
    state.set_speed(0.1)
    assert state.cycle_speed() == 0.25
    assert SPEED_MIN == 0.1 and SPEED_MAX == 4.0


# ---------------------------------------------------------------------------
# seeking and stepping
# ---------------------------------------------------------------------------
def test_seek_locates_frame_by_binary_search() -> None:
    state = SimulationState(UNIFORM)
    assert state.seek(0.25).frame_index == 2  # 0.2 <= 0.25 < 0.3
    assert state.seek(0.3).frame_index == 3  # exact sample
    assert state.seek(0.3000001).frame_index == 3
    assert state.seek(0.99).frame_index == 9
    assert state.seek(5.0).time_s == pytest.approx(1.0)  # clamped to the end
    assert state.frame_index == 10
    assert state.seek(-1.0).time_s == 0.0 and state.frame_index == 0
    assert state.seek(1.0).time_s == pytest.approx(1.0)
    with pytest.raises(ConfigError):
        state.seek(float("nan"))


def test_seek_fraction() -> None:
    state = SimulationState(UNIFORM)
    assert state.seek_fraction(0.5) == pytest.approx(0.5)
    assert state.frame_index == 5
    assert state.seek_fraction(0.25) == pytest.approx(0.25) and state.frame_index == 2
    assert state.progress_fraction() == pytest.approx(0.25)
    assert state.seek_fraction(0.0) == 0.0 and state.frame_index == 0
    assert state.seek_fraction(1.0) == pytest.approx(1.0) and state.frame_index == 10
    assert state.seek_fraction(3.0) == pytest.approx(1.0)  # clamped
    assert state.seek_fraction(-2.0) == 0.0
    with pytest.raises(ConfigError):
        state.seek_fraction(float("inf"))


def test_step_forward_and_backward_by_time_sample() -> None:
    state = SimulationState(UNIFORM)
    assert state.step_backward().time_s == 0.0  # no-op at the start
    assert state.step_forward().time_s == pytest.approx(0.1)
    assert state.step_forward().time_s == pytest.approx(0.2)
    assert state.cursor.frame_index == 2
    assert state.step_backward().time_s == pytest.approx(0.1)
    # Between two samples: forward goes to the next sample, backward to the
    # sample at/before the playhead.
    state.seek(0.25)
    assert state.step_forward().time_s == pytest.approx(0.3)
    state.seek(0.25)
    assert state.step_backward().time_s == pytest.approx(0.2)
    state.seek(1.0)
    assert state.step_forward().time_s == pytest.approx(1.0)  # clamped at the end
    assert state.step_backward().time_s == pytest.approx(0.9)


def test_waypoint_stepping_and_label() -> None:
    state = SimulationState(UNIFORM, WAYPOINTS)
    assert state.waypoint_label() == "1/4"
    assert state.step_waypoint_forward().time_s == pytest.approx(0.3)
    assert state.waypoint_label() == "2/4"
    assert state.cursor.waypoint_index == 1 and state.cursor.segment_index == 1
    assert state.step_waypoint_forward().time_s == pytest.approx(0.7)
    assert state.step_waypoint_forward().time_s == pytest.approx(1.0)
    assert state.waypoint_label() == "4/4"
    assert state.cursor.segment_index is None  # no segment after the last waypoint
    assert state.step_waypoint_forward().time_s == pytest.approx(1.0)  # no-op at the end
    assert state.step_waypoint_backward().time_s == pytest.approx(0.7)
    state.seek(0.5)
    assert state.waypoint_label() == "2/4"
    assert state.step_waypoint_backward().time_s == pytest.approx(0.3)
    assert state.step_waypoint_backward().time_s == pytest.approx(0.0)
    assert state.step_waypoint_backward().time_s == 0.0  # no-op before the first
    assert state.cursor.waypoint_index == 0
    assert state.cursor.segment_index == 0


def test_waypoint_stepping_requires_waypoints() -> None:
    state = SimulationState(UNIFORM)
    assert not state.waypoints_available
    assert state.waypoint_label() == ""
    with pytest.raises(ConfigError) as info:
        state.step_waypoint_forward()
    assert str(info.value) == "WAYPOINTS_UNAVAILABLE"
    with pytest.raises(ConfigError):
        state.step_waypoint_backward()
    assert state.current_time() == 0.0


# ---------------------------------------------------------------------------
# advance, loop, drag
# ---------------------------------------------------------------------------
def test_advance_uses_speed_and_stops_at_end_without_loop() -> None:
    state = SimulationState(UNIFORM)
    state.set_speed(2.0)
    state.play()
    assert state.advance(0.1).time_s == pytest.approx(0.2)  # dt * speed
    assert state.advance(10.0).time_s == pytest.approx(1.0)
    assert not state.playing
    assert state.frame_index == 10
    assert state.progress_fraction() == pytest.approx(1.0)
    with pytest.raises(ConfigError):
        state.advance(-0.1)
    with pytest.raises(ConfigError):
        state.advance(float("nan"))


def test_loop_wraps_to_start() -> None:
    state = SimulationState(UNIFORM)
    state.set_loop(True)
    state.play()
    assert state.advance(0.95).time_s == pytest.approx(0.95)
    assert state.advance(0.2).time_s == pytest.approx(0.15)
    assert state.playing
    assert state.frame_index == 1
    assert state.advance(1.0).time_s == pytest.approx(0.15)  # exactly one full period
    assert state.advance(7.3).time_s == pytest.approx(0.45)
    assert state.playing


def test_drag_pauses_and_resumes_only_by_user_choice() -> None:
    state = SimulationState(UNIFORM)
    state.play()
    assert state.begin_drag() is True
    assert state.dragging and not state.playing
    assert state.playing_before_drag
    assert state.play() is False  # ignored while dragging
    assert state.resume() is False
    assert state.seek(0.6).time_s == pytest.approx(0.6)
    assert state.advance(1.0).time_s == pytest.approx(0.6)  # no automatic playback
    assert state.begin_drag() is False  # already dragging
    assert state.end_drag(False) is False
    assert not state.dragging and not state.playing  # user chose to stay paused
    assert state.end_drag(True) is False  # not dragging any more
    state.play()
    state.advance(0.1)
    state.begin_drag()
    state.seek_fraction(0.1)
    assert state.end_drag(True) is True and state.playing
    assert state.current_time() == pytest.approx(0.1)
    # Paused before the drag, user asks to continue -> plays (user choice wins).
    state.pause()
    state.begin_drag()
    assert state.end_drag(True) is True and state.playing


# ---------------------------------------------------------------------------
# degenerate timelines and DOF independence
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("times", [[], [0.0]])
def test_degenerate_single_frame_timeline(times: list) -> None:
    state = SimulationState(times)
    assert state.degenerate and state.frame_count == 1
    assert state.sample_times == (0.0,)
    assert state.total_time() == 0.0 and state.current_time() == 0.0
    assert state.progress_fraction() == 0.0 and state.frame_index == 0
    state.play()
    assert state.advance(0.5).time_s == 0.0 and not state.playing
    state.play()
    assert state.advance(0.5).time_s == 0.0  # looping a zero-length timeline stays at 0
    assert state.step_forward().time_s == 0.0
    assert state.step_backward().time_s == 0.0
    assert state.seek(3.0).time_s == 0.0 and state.seek_fraction(1.0) == 0.0
    assert state.to_dict()["degenerate"] is True


def test_controls_depend_only_on_time_not_on_dof() -> None:
    # Same time array, "different robots" -> identical behaviour.
    six_axis = SimulationState(UNIFORM, WAYPOINTS)
    seven_axis = SimulationState(UNIFORM, WAYPOINTS)
    for state in (six_axis, seven_axis):
        state.seek(0.65)
        assert state.step_waypoint_forward().time_s == pytest.approx(0.7)
    # A differently sampled timeline is only a different time array.
    coarse = SimulationState([0.0, 0.5, 1.0])
    assert coarse.seek(0.25).frame_index == 0
    assert coarse.step_forward().time_s == pytest.approx(0.5)
    assert coarse.step_forward().time_s == pytest.approx(1.0)


def test_view_modes() -> None:
    state = SimulationState(UNIFORM)
    for mode in ViewMode:
        assert state.set_view_mode(mode) == mode
        assert state.view_mode == mode
    assert state.set_view_mode("top") == ViewMode.TOP
    with pytest.raises(ConfigError):
        state.set_view_mode("left")


def test_to_dict_is_hud_ready() -> None:
    state = SimulationState(UNIFORM, WAYPOINTS)
    state.set_speed(0.5)
    state.play()
    state.seek(0.7)
    view = state.to_dict()
    assert view["time_s"] == pytest.approx(0.7)
    assert view["total_time_s"] == pytest.approx(1.0)
    assert view["frame_index"] == 7 and view["frame_count"] == 11
    assert view["waypoint_label"] == "3/4"
    assert view["speed"] == 0.5 and view["playing"] and not view["loop"]
    assert view["view_mode"] == "free"


def test_native_frames_are_frozen_and_independent_from_waypoints() -> None:
    frames = [{"q_rad": [0.0], "evidence": {"status": "unknown"}} for _ in range(9)]
    state = SimulationState(
        [index / 8.0 for index in range(9)],
        waypoint_times_s=[0.0, 0.5, 1.0],
        frames=frames,
    )
    state.seek(0.4)
    assert state.frame_index == 3
    assert state.cursor.waypoint_index == 0
    assert state.current_frame["q_rad"] == (0.0,)
    with pytest.raises(TypeError):
        state.current_frame["evidence"] = {}



def test_frame_index_matches_time_under_random_playback() -> None:
    rng = random.Random(20261201)
    times = [0.0]
    while times[-1] < 4.0:
        times.append(round(times[-1] + rng.uniform(0.01, 0.2), 6))
    waypoints = sorted(rng.sample(times[1:-1], 5))
    for loop in (False, True):
        state = SimulationState(times, waypoints)
        state.set_loop(loop)
        assert_cursor_consistent(state, state.cursor)
        for _ in range(400):
            action = rng.random()
            if action < 0.05:
                state.set_speed(rng.choice(SPEED_PRESETS + (rng.uniform(SPEED_MIN, SPEED_MAX),)))
            elif action < 0.1:
                state.play() if not state.playing else state.pause()
            elif action < 0.2:
                assert_cursor_consistent(state, state.seek(rng.uniform(-0.5, times[-1] + 0.5)))
            elif action < 0.25:
                state.seek_fraction(rng.random())
            elif action < 0.35:
                assert_cursor_consistent(state, state.step_forward())
            elif action < 0.45:
                assert_cursor_consistent(state, state.step_backward())
            elif action < 0.5:
                assert_cursor_consistent(state, state.step_waypoint_forward())
            else:
                dt = rng.choice([0.0, rng.uniform(0.0, 0.05), rng.uniform(0.0, 0.5), 3.0])
                before = state.current_time()
                cursor = state.advance(dt)
                assert_cursor_consistent(state, cursor)
                if not state.loop and dt > 0.0 and cursor.time_s < times[-1]:
                    assert cursor.time_s >= before  # time is monotonic without looping
            assert 0.0 <= state.progress_fraction() <= 1.0
            assert state.waypoint_label() == "" or 0 <= int(state.waypoint_label().split("/")[0]) <= 5
            assert math.isfinite(state.current_time())
