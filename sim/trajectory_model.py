"""Trajectory points and groups for the Studio's teaching workflow.

The planner already owns the *executable* trajectory contract (``Trajectory``
with its 13 frozen keys).  This module deliberately models something else: the
operator's hand-built sequence of poses -- "go here, then there" -- captured
from the live tool frame while dragging the gizmo.

A :class:`TrajectoryGroup` is an ordered list of points; a :class:`TrajectoryPoint`
is one captured pose (joint vector plus the tool frame it produced).  Points do
not carry timing, blending or visibility data: nothing here is fed to the
planner, and pretending otherwise would create a second, conflicting trajectory
authority.

Everything is plain data plus deterministic arithmetic, so ordering, insertion
and playback can be tested without a display.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

__all__ = [
    "TrajectoryPoint",
    "TrajectoryGroup",
    "TrajectoryBook",
    "TrajectoryPlayer",
    "DEFAULT_GROUP_NAME",
]

DEFAULT_GROUP_NAME = "轨迹组 1"
#: A joint vector is stored in radians; the tool frame as 16 row-major floats so
#: a report can round-trip the exact pose without a matrix type.
POSE_FLOATS = 16


def _pose_list(matrix: Sequence[Sequence[float]]) -> List[float]:
    array = np.asarray(matrix, dtype=float).reshape(4, 4)
    return [float(value) for value in array.reshape(-1)]


@dataclass
class TrajectoryPoint:
    """One captured pose: joints (rad) and the tool frame they produced (mm)."""

    q: List[float]
    tool_pose: List[float]

    @classmethod
    def capture(cls, q: Sequence[float], tool_pose: Sequence[Sequence[float]]) -> "TrajectoryPoint":
        return cls([float(value) for value in q], _pose_list(tool_pose))

    def matrix(self) -> np.ndarray:
        return np.asarray(self.tool_pose, dtype=float).reshape(4, 4)

    def position_mm(self) -> np.ndarray:
        return self.matrix()[:3, 3].copy()

    def to_dict(self) -> Dict[str, Any]:
        return {"q": list(self.q), "tool_pose": list(self.tool_pose)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrajectoryPoint":
        q = [float(value) for value in (data.get("q") or [])]
        pose = [float(value) for value in (data.get("tool_pose") or [])]
        if len(pose) != POSE_FLOATS:
            raise ValueError("tool_pose must have 16 values")
        return cls(q, pose)


@dataclass
class TrajectoryGroup:
    """An ordered point sequence. Order *is* the meaning; there is no timing."""

    name: str = DEFAULT_GROUP_NAME
    points: List[TrajectoryPoint] = field(default_factory=list)

    def add(self, point: TrajectoryPoint) -> int:
        self.points.append(point)
        return len(self.points) - 1

    def insert(self, index: int, point: TrajectoryPoint) -> int:
        """Inserts *before* ``index``; ``index == len`` appends.

        Clamping rather than raising keeps the UI honest: the listbox's
        selection is one frame behind after an add/delete, and a clamp inserts
        at the end where the operator expects it instead of dropping the click.
        """
        position = max(0, min(int(index), len(self.points)))
        self.points.insert(position, point)
        return position

    def remove(self, index: int) -> Optional[TrajectoryPoint]:
        if not (0 <= index < len(self.points)):
            return None
        return self.points.pop(index)

    def clear(self) -> int:
        count = len(self.points)
        self.points.clear()
        return count

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "points": [point.to_dict() for point in self.points]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrajectoryGroup":
        return cls(
            str(data.get("name") or DEFAULT_GROUP_NAME),
            [TrajectoryPoint.from_dict(item) for item in (data.get("points") or [])],
        )


class TrajectoryBook:
    """All groups plus the current selection, with a monotonic revision.

    ``revision`` exists for the scene cache: the 3D canvas rebuilds geometry
    only when this number changes, so dragging a point around does not
    re-tessellate the workcell (the T23 rule).
    """

    def __init__(self) -> None:
        self.groups: List[TrajectoryGroup] = [TrajectoryGroup()]
        self.active_group: int = 0
        self.active_point: int = -1
        self.revision: int = 0

    # -- groups ---------------------------------------------------------
    def group(self, index: Optional[int] = None) -> TrajectoryGroup:
        if not self.groups:
            self.groups.append(TrajectoryGroup(DEFAULT_GROUP_NAME))
            self.active_group = 0
        position = self.active_group if index is None else int(index)
        position = max(0, min(position, len(self.groups) - 1))
        self.active_group = position
        return self.groups[position]

    def new_group(self, name: str = "") -> int:
        label = str(name).strip() or f"轨迹组 {len(self.groups) + 1}"
        existing = {group.name for group in self.groups}
        if label in existing:
            suffix = 2
            base = label
            while f"{base} ({suffix})" in existing:
                suffix += 1
            label = f"{base} ({suffix})"
        self.groups.append(TrajectoryGroup(label))
        self.active_group = len(self.groups) - 1
        self.active_point = -1
        self.revision += 1
        return self.active_group

    def select_group(self, index: int) -> bool:
        if not (0 <= int(index) < len(self.groups)):
            return False
        self.active_group = int(index)
        self.active_point = min(self.active_point, len(self.groups[int(index)].points) - 1)
        return True

    def remove_group(self, index: int) -> bool:
        """Deletes a group; the last one is cleared instead of removed."""
        if not (0 <= int(index) < len(self.groups)):
            return False
        if len(self.groups) == 1:
            self.groups[0].clear()
            self.active_point = -1
            self.revision += 1
            return True
        self.groups.pop(int(index))
        self.active_group = max(0, min(self.active_group, len(self.groups) - 1))
        self.active_point = -1
        self.revision += 1
        return True

    # -- points ---------------------------------------------------------
    def add_point(self, q: Sequence[float], tool_pose: Sequence[Sequence[float]]) -> int:
        group = self.group()
        index = group.add(TrajectoryPoint.capture(q, tool_pose))
        self.active_point = index
        self.revision += 1
        return index

    def insert_point(
        self, index: int, q: Sequence[float], tool_pose: Sequence[Sequence[float]]
    ) -> int:
        group = self.group()
        position = group.insert(index, TrajectoryPoint.capture(q, tool_pose))
        self.active_point = position
        self.revision += 1
        return position

    def remove_point(self, index: int) -> bool:
        group = self.group()
        if group.remove(index) is None:
            return False
        self.active_point = min(index, len(group.points) - 1)
        if self.active_point < 0 and group.points:
            self.active_point = 0
        self.revision += 1
        return True

    def clear_group(self) -> int:
        count = self.group().clear()
        self.active_point = -1
        self.revision += 1
        return count

    def point(self, index: Optional[int] = None) -> Optional[TrajectoryPoint]:
        group = self.group()
        position = self.active_point if index is None else int(index)
        if not (0 <= position < len(group.points)):
            return None
        return group.points[position]

    @property
    def total_points(self) -> int:
        return sum(len(group.points) for group in self.groups)

    def drop_dof(self, dof: int) -> int:
        """Drops points that cannot be replayed on a ``dof``-axis model.

        A URDF swap changes the joint count; keeping a 6-vector in a 7-axis
        book would replay garbage into the first six axes.
        """
        dropped = 0
        for group in self.groups:
            kept = [point for point in group.points if len(point.q) == int(dof)]
            dropped += len(group.points) - len(kept)
            group.points = kept
        if dropped:
            self.active_point = min(self.active_point, len(self.group().points) - 1)
            self.revision += 1
        return dropped

    def summary(self) -> str:
        group = self.group()
        return f"{len(self.groups)} 组 / 本组 {len(group.points)} 点 / 共 {self.total_points} 点"

    # -- serialisation ---------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "active_group": self.active_group,
            "active_point": self.active_point,
            "groups": [group.to_dict() for group in self.groups],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrajectoryBook":
        book = cls()
        groups = [TrajectoryGroup.from_dict(item) for item in (data.get("groups") or [])]
        if groups:
            book.groups = groups
        book.active_group = max(0, min(int(data.get("active_group", 0)), len(book.groups) - 1))
        book.active_point = int(data.get("active_point", -1))
        return book


class TrajectoryPlayer:
    """Joint-space playback of one group, driven from the GUI's pump loop.

    Constant joint speed with a per-segment duration clamp: a 90 degree move
    should not take ten seconds just because the previous segment was long,
    and a 1 degree move should not flash past in one frame.  Joint-space (not
    Cartesian) interpolation is deliberate -- every intermediate pose is a
    valid joint vector by construction, so playback can never leave the
    workspace or flip branches.
    """

    #: Joint speed used to derive a segment duration (rad/s at speed 1.0).
    RATE_RAD_S = 1.2
    MIN_SEGMENT_S = 0.25
    MAX_SEGMENT_S = 1.6

    def __init__(self, points: Sequence[TrajectoryPoint], speed: float = 1.0) -> None:
        self.points = list(points)
        self.speed = max(0.1, float(speed))
        self.index = 0
        self.elapsed = 0.0
        self.duration = self._segment_duration(0)
        self.finished = len(self.points) < 2

    def _segment_duration(self, index: int) -> float:
        if index + 1 >= len(self.points):
            return 0.0
        first = np.asarray(self.points[index].q, dtype=float)
        second = np.asarray(self.points[index + 1].q, dtype=float)
        if first.shape != second.shape:
            return self.MAX_SEGMENT_S
        span = float(np.max(np.abs(second - first)))
        return float(
            min(
                self.MAX_SEGMENT_S,
                max(self.MIN_SEGMENT_S, span / self.RATE_RAD_S / self.speed),
            )
        )

    def tick(self, dt: float) -> Optional[np.ndarray]:
        """Advances the playhead; returns the pose to apply, or ``None``."""
        if self.finished or not self.points:
            self.finished = True
            return None
        self.elapsed += max(0.0, float(dt))
        while self.duration > 0.0 and self.elapsed >= self.duration:
            self.elapsed -= self.duration
            self.index += 1
            if self.index + 1 >= len(self.points):
                self.index = len(self.points) - 2
                self.finished = True
                last = np.asarray(self.points[-1].q, dtype=float)
                return last
            self.duration = self._segment_duration(self.index)
        first = np.asarray(self.points[self.index].q, dtype=float)
        second = np.asarray(self.points[self.index + 1].q, dtype=float)
        if first.shape != second.shape:  # pragma: no cover - guarded above
            self.finished = True
            return second
        ratio = 0.0 if self.duration <= 0.0 else max(0.0, min(1.0, self.elapsed / self.duration))
        return first + (second - first) * ratio

    @property
    def progress(self) -> str:
        if not self.points:
            return "—"
        if self.finished:
            return f"完成 · {len(self.points)} 点"
        return f"{self.index + 1}/{len(self.points)} → {self.index + 2}"
