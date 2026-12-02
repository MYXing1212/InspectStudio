"""Pure playback state for the simulation timeline (design doc §8.3).

:class:`SimulationState` owns play/pause/stop, speed, seeking, stepping,
looping and the view mode of the full-path simulation.  It knows nothing
about DearPyGui or Open3D and holds no robot data: only the sample and
waypoint *times* of a timeline, so it is independent of the DOF, the planner
and the C++ kernel.  The renderer reads :attr:`SimulationState.cursor` and
asks for the frame at ``cursor.frame_index``.

The renderer reads :attr:`SimulationState.current_frame` at
``cursor.frame_index`` when a native timeline is installed; waypoint stepping
uses a separate optional time series and never aliases frame indices.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from inspect_studio.config import ConfigError

__all__ = [
    "SPEED_MAX",
    "SPEED_MIN",
    "SPEED_PRESETS",
    "SimulationState",
    "TimelineCursor",
    "ViewMode",
]

SPEED_PRESETS: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)
SPEED_MIN = 0.1
SPEED_MAX = 4.0

_DEFAULT_SPEED = 1.0
_EPS = 1e-9


class ViewMode(str, Enum):
    """Camera mode of the 3D view while simulating."""

    FREE = "free"
    FOLLOW_SCANNER = "follow_scanner"
    TOP = "top"
    FRONT = "front"


@dataclass(frozen=True)
class TimelineCursor:
    """Immutable playhead position and the indices derived from it."""

    time_s: float
    frame_index: int
    waypoint_index: Optional[int] = None
    segment_index: Optional[int] = None


def _finite(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{name} must be a finite number", field=name) from None
    if not math.isfinite(number):
        raise ConfigError(f"{name} must be a finite number", field=name)
    return number


def _time_series(values: Sequence[Any], name: str) -> Tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise ConfigError(f"{name} must be a sequence of numbers", field=name)
    items = tuple(_finite(item, name) for item in values)
    for previous, current in zip(items, items[1:]):
        if not current > previous:
            raise ConfigError(f"{name} must be strictly increasing", field=name)
    return items


def _freeze(value: Any) -> Any:
    """Recursively freeze a JSON frame so render code cannot mutate evidence."""
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in value)
    return value


class SimulationState:
    """Playback state over a fixed, deterministic time sampling.

    ``sample_times_s`` must be strictly increasing and start at 0 (otherwise
    ``ConfigError("CONFIG_INVALID")``).  An empty array or a single frame is
    accepted and enters the degenerate one-frame mode (``frame_count == 1``,
    ``total_time() == 0``).
    """

    def __init__(
        self,
        sample_times_s: Sequence[float],
        waypoint_times_s: Optional[Sequence[float]] = None,
        frames: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> None:
        times = _time_series(sample_times_s, "sample_times_s")
        self._degenerate = len(times) <= 1
        if times and times[0] != 0.0:
            raise ConfigError("sample_times_s must start at 0", field="sample_times_s")
        if self._degenerate:
            times = (0.0,)
        self._times: Tuple[float, ...] = times
        self._total: float = times[-1]
        if frames is None:
            self._frames: Optional[Tuple[Any, ...]] = None
        else:
            if len(frames) != len(times):
                raise ConfigError(
                    "frames must be length-aligned with sample_times_s", field="frames"
                )
            if any(not isinstance(frame, Mapping) for frame in frames):
                raise ConfigError("frames must contain mappings", field="frames")
            self._frames = tuple(_freeze(frame) for frame in frames)

        waypoints: Optional[Tuple[float, ...]] = None
        if waypoint_times_s is not None:
            waypoints = _time_series(waypoint_times_s, "waypoint_times_s")
            for item in waypoints:
                if item < 0.0 or item > self._total:
                    raise ConfigError(
                        "waypoint_times_s must lie within [0, total_time]",
                        field="waypoint_times_s",
                    )
        self._waypoints = waypoints

        self._speed: float = _DEFAULT_SPEED
        self._loop: bool = False
        self._view_mode: ViewMode = ViewMode.FREE
        self._playing: bool = False
        self._dragging: bool = False
        self._playing_before_drag: bool = False
        self._time: float = 0.0

    # -- timeline shape -------------------------------------------------------
    @property
    def sample_times(self) -> Tuple[float, ...]:
        """Sample times actually used (``(0.0,)`` in degenerate mode)."""
        return self._times

    @property
    def frames(self) -> Optional[Tuple[Any, ...]]:
        """Frozen native frame view, or ``None`` for legacy time-only input."""
        return self._frames

    @property
    def current_frame(self) -> Optional[Any]:
        if self._frames is None:
            return None
        return self._frames[self.frame_index]

    def frame_at(self, index: int) -> Optional[Any]:
        if self._frames is None:
            return None
        if not 0 <= int(index) < len(self._frames):
            raise ConfigError("frame index out of range", field="frame_index")
        return self._frames[int(index)]

    @property
    def frames_available(self) -> bool:
        return self._frames is not None

    @property
    def waypoint_times(self) -> Optional[Tuple[float, ...]]:
        return self._waypoints

    @property
    def waypoints_available(self) -> bool:
        return bool(self._waypoints)

    @property
    def degenerate(self) -> bool:
        """True when the timeline has at most one frame."""
        return self._degenerate

    @property
    def frame_count(self) -> int:
        return len(self._times)

    # -- playback flags -------------------------------------------------------
    @property
    def playing(self) -> bool:
        return self._playing

    @property
    def loop(self) -> bool:
        return self._loop

    @property
    def speed(self) -> float:
        return self._speed

    @property
    def view_mode(self) -> ViewMode:
        return self._view_mode

    @property
    def dragging(self) -> bool:
        return self._dragging

    @property
    def playing_before_drag(self) -> bool:
        """Whether playback was running when the current drag began."""
        return self._playing_before_drag

    @property
    def cursor(self) -> TimelineCursor:
        return self._cursor_at(self._time)

    @property
    def frame_index(self) -> int:
        return self.cursor.frame_index

    def current_time(self) -> float:
        return self._time

    def total_time(self) -> float:
        return self._total

    def progress_fraction(self) -> float:
        """``time / total``; ``0.0`` for a degenerate (zero-length) timeline."""
        if self._total <= 0.0:
            return 0.0
        return min(1.0, max(0.0, self._time / self._total))

    @property
    def at_end(self) -> bool:
        """True on the last sample (a zero-length timeline is always at its end)."""
        return self._total <= 0.0 or self._time >= self._total - _EPS

    def waypoint_label(self) -> str:
        """``"<reached>/<total>"`` (e.g. ``3/7``); ``""`` without waypoints."""
        if not self._waypoints:
            return ""
        return f"{bisect_right(self._waypoints, self._time)}/{len(self._waypoints)}"

    # -- play / pause / stop ---------------------------------------------------
    def play(self) -> bool:
        """Starts playing; restarts from frame 0 when parked at the end (no loop)."""
        if self._dragging:
            return False
        if not self._loop and self._total > 0.0 and self._time >= self._total:
            self._time = 0.0
        self._playing = True
        return True

    def pause(self) -> bool:
        self._playing = False
        return True

    def resume(self) -> bool:
        """Resumes after a pause (user or drag); never changes the speed."""
        if self._dragging or self._playing:
            return False
        self._playing = True
        return True

    def stop(self) -> TimelineCursor:
        """Resets to the first frame and stops.

        Returns the first-frame cursor.  The caller must re-render that frame:
        a stop never presents a previously rendered frame as a new result.
        """
        self._playing = False
        self._dragging = False
        self._playing_before_drag = False
        self._time = 0.0
        return self.cursor

    #: Alias of :meth:`stop` (design doc: "停止/复位").
    reset = stop

    # -- speed -------------------------------------------------------------------
    def set_speed(self, value: Any) -> float:
        """Sets a preset or continuous speed within ``[SPEED_MIN, SPEED_MAX]``."""
        speed = _finite(value, "speed")
        if speed < SPEED_MIN or speed > SPEED_MAX:
            raise ConfigError(f"speed must be within [{SPEED_MIN}, {SPEED_MAX}]", field="speed")
        self._speed = speed
        return speed

    def cycle_speed(self) -> float:
        """Moves to the next preset above the current speed (wraps to the first)."""
        for preset in SPEED_PRESETS:
            if preset > self._speed + _EPS:
                self._speed = preset
                return preset
        self._speed = SPEED_PRESETS[0]
        return self._speed

    def set_loop(self, enabled: bool) -> bool:
        self._loop = bool(enabled)
        return self._loop

    def set_view_mode(self, mode: Any) -> ViewMode:
        try:
            resolved = ViewMode(mode)
        except ValueError:
            raise ConfigError(f"unknown view mode {mode!r}", field="view_mode") from None
        self._view_mode = resolved
        return resolved

    # -- seeking -------------------------------------------------------------------
    def _cursor_at(self, time_s: float) -> TimelineCursor:
        index = bisect_right(self._times, time_s) - 1
        index = max(0, min(index, len(self._times) - 1))
        waypoint_index: Optional[int] = None
        segment_index: Optional[int] = None
        if self._waypoints:
            reached = bisect_right(self._waypoints, time_s)
            if reached > 0:
                waypoint_index = reached - 1
                if waypoint_index + 1 < len(self._waypoints):
                    segment_index = waypoint_index
        return TimelineCursor(
            time_s=time_s,
            frame_index=index,
            waypoint_index=waypoint_index,
            segment_index=segment_index,
        )

    def _clamp(self, time_s: float) -> float:
        return min(self._total, max(0.0, time_s))

    def seek(self, time_s: Any) -> TimelineCursor:
        """Moves the playhead; out-of-range values clamp to ``[0, total]``."""
        self._time = self._clamp(_finite(time_s, "time_s"))
        return self.cursor

    def seek_fraction(self, fraction: Any) -> float:
        """Moves the playhead to ``fraction * total`` (clamped); returns the new time."""
        value = min(1.0, max(0.0, _finite(fraction, "fraction")))
        self._time = self._clamp(value * self._total)
        return self._time

    def begin_drag(self) -> bool:
        """Pauses automatic playback while the timeline is dragged."""
        if self._dragging:
            return False
        self._playing_before_drag = self._playing
        self._playing = False
        self._dragging = True
        return True

    def end_drag(self, continue_playing: bool) -> bool:
        """Ends a drag; playback continues only if the user asked for it."""
        if not self._dragging:
            return False
        self._dragging = False
        self._playing = bool(continue_playing)
        return self._playing

    # -- stepping -------------------------------------------------------------------
    def step_forward(self) -> TimelineCursor:
        """Advances to the next time sample (clamped to the last frame)."""
        if self._time >= self._times[-1]:
            return self.cursor
        target = min(self.cursor.frame_index + 1, len(self._times) - 1)
        self._time = self._times[target]
        return self.cursor

    def step_backward(self) -> TimelineCursor:
        """Goes back to the previous time sample (``0.0`` at the start)."""
        if self._time <= 0.0:
            return self.cursor
        index = self.cursor.frame_index
        target = index - 1 if self._time == self._times[index] else index
        self._time = self._times[max(0, target)]
        return self.cursor

    def step_waypoint_forward(self) -> TimelineCursor:
        """Jumps to the next waypoint time; no-op at the last waypoint."""
        if not self._waypoints:
            raise ConfigError("WAYPOINTS_UNAVAILABLE", field="waypoint_times_s")
        upcoming = bisect_right(self._waypoints, self._time)
        if upcoming < len(self._waypoints):
            self._time = self._waypoints[upcoming]
        return self.cursor

    def step_waypoint_backward(self) -> TimelineCursor:
        """Jumps to the previous waypoint time; no-op before the first one."""
        if not self._waypoints:
            raise ConfigError("WAYPOINTS_UNAVAILABLE", field="waypoint_times_s")
        reached = bisect_right(self._waypoints, self._time) - 1
        target = reached - 1 if reached >= 0 and self._time == self._waypoints[reached] else reached
        if target >= 0:
            self._time = self._waypoints[target]
        return self.cursor

    # -- clock ----------------------------------------------------------------------
    def advance(self, dt_s: Any) -> TimelineCursor:
        """Advances the clock by ``dt * speed`` while playing.

        Crossing the end wraps to 0 when looping, otherwise parks on the last
        frame and stops.  Returns the cursor after the step.
        """
        dt = _finite(dt_s, "dt_s")
        if dt < 0.0:
            raise ConfigError("dt_s must be >= 0", field="dt_s")
        if not self._playing:
            return self.cursor
        total = self._total
        moved = self._time + dt * self._speed
        if moved >= total:
            if self._loop:
                moved = moved % total if total > 0.0 else 0.0
            else:
                moved = total
                self._playing = False
        self._time = self._clamp(moved)
        return self.cursor

    # -- view-model ---------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        """HUD dictionary: time, frame, waypoint, speed, flags and view mode."""
        cursor = self.cursor
        return {
            "time_s": self._time,
            "total_time_s": self._total,
            "progress_fraction": self.progress_fraction(),
            "frame_index": cursor.frame_index,
            "frame_count": self.frame_count,
            "waypoint_label": self.waypoint_label(),
            "waypoint_index": cursor.waypoint_index,
            "segment_index": cursor.segment_index,
            "speed": self._speed,
            "playing": self._playing,
            "loop": self._loop,
            "dragging": self._dragging,
            "view_mode": self._view_mode.value,
            "degenerate": self._degenerate,
        }
