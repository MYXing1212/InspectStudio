# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure helpers for the Studio's pose/trajectory capture workflow.

The GUI used to make the operator assemble a picture from four unrelated
places: a station selector on the 3D canvas, a point list on the kinematics
tab, a view toggle on the view tab and four floating preview windows. This
module holds the *decision* part of that workflow -- which source is
addressable, what a selection means, and what a captured result is called --
without importing DearPyGui, Open3D or numpy. The GUI only mirrors the values
and performs the actual render on its render thread.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Tuple

__all__ = [
    "SOURCE_CURRENT",
    "SOURCE_STATION",
    "SOURCE_TRAJECTORY",
    "SOURCES",
    "SOURCE_LABELS",
    "SOURCE_FIELDS",
    "CAPTURE_STEPS",
    "VIEW_ORDER",
    "VIEW_LABELS",
    "MODE_ORDER",
    "MODE_LABELS",
    "CaptureSelection",
    "ResolvedCapture",
    "as_index",
    "resolve_selection",
    "visible_fields",
    "format_caption",
    "format_preview_evidence",
    "format_result_metadata",
    "safe_filename",
]

SOURCE_CURRENT = "current"
SOURCE_STATION = "station"
SOURCE_TRAJECTORY = "trajectory"
SOURCES: Tuple[str, ...] = (SOURCE_CURRENT, SOURCE_STATION, SOURCE_TRAJECTORY)
SOURCE_LABELS: Mapping[str, str] = {
    SOURCE_CURRENT: "当前位姿",
    SOURCE_STATION: "规划测量站点",
    SOURCE_TRAJECTORY: "示教轨迹点",
}

#: Which source-specific selectors belong on screen for each source.
#:
#: The old panel showed station and trajectory selectors side by side and
#: merely disabled the irrelevant ones.  A greyed combo still occupies a row,
#: and on a 1024-px-wide window it pushed the two buttons that actually matter
#: below the fold, so the wizard hides them instead.
SOURCE_FIELDS: Mapping[str, Tuple[str, ...]] = {
    SOURCE_CURRENT: (),
    SOURCE_STATION: ("station",),
    SOURCE_TRAJECTORY: ("group", "point"),
}

#: Caption of the four wizard steps, in order.
CAPTURE_STEPS: Tuple[Tuple[str, str], ...] = (
    ("①", "选择来源"),
    ("②", "定位"),
    ("③", "预览"),
    ("④", "捕获"),
)

VIEW_ORDER: Tuple[str, ...] = (
    "tracker_left",
    "tracker_right",
    "scanner_camera",
    "scanner_pointcloud",
)
VIEW_LABELS: Mapping[str, str] = {
    "tracker_left": "Tracker · 左目",
    "tracker_right": "Tracker · 右目",
    "scanner_camera": "Scanner · 相机",
    "scanner_pointcloud": "Scanner · 视场点云",
}

MODE_ORDER: Tuple[str, ...] = ("rgb", "gray", "depth", "pointcloud")
MODE_LABELS: Mapping[str, str] = {
    "rgb": "彩色",
    "gray": "灰度",
    "depth": "深度",
    "pointcloud": "点云",
}

_UNSAFE = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff._-]+")


@dataclass(frozen=True)
class CaptureSelection:
    """What the operator picked in the capture tab."""

    source: str = SOURCE_CURRENT
    station_index: int = 0
    group_index: int = 0
    point_index: int = 0
    view: str = "scanner_camera"
    mode: str = "rgb"


@dataclass(frozen=True)
class ResolvedCapture:
    """A validated selection plus the label shown beside the result."""

    source: str
    source_label: str
    station_index: int
    group_index: int
    point_index: int
    view: str
    mode: str

    def pose_key(self) -> Tuple[str, int, int, int]:
        """Small hashable key used to memoise a captured frame."""
        return (self.source, self.station_index, self.group_index, self.point_index)


def as_index(value: Any, default: int = 0) -> int:
    """DPG combo values arrive as ints or display strings; never raise."""
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            text = str(value).strip()
            if text.startswith("P"):
                text = text[1:].split(" ", 1)[0]
            elif text.startswith("站点"):
                text = text[2:].split("/", 1)[0]
            return int(text) - 1
        except (TypeError, ValueError):
            return int(default)


def _point_count(groups: Sequence[Any], group_index: int) -> int:
    if not (0 <= group_index < len(groups)):
        return 0
    group = groups[group_index]
    return len(getattr(group, "points", ()) or ())


def resolve_selection(
    selection: CaptureSelection,
    station_count: int,
    groups: Sequence[Any],
) -> Tuple[ResolvedCapture | None, str]:
    """Validates a capture selection; returns ``(None, reason)`` when unusable.

    An unavailable source must produce a short operator-facing reason rather
    than silently capturing the current pose: that is how the old workflow
    misled users into thinking they had captured a station or trajectory point.
    """
    source = str(selection.source)
    if source not in SOURCES:
        return None, "未选择有效的位姿来源"
    station = max(0, as_index(selection.station_index))
    group = max(0, as_index(selection.group_index))
    point = max(0, as_index(selection.point_index))
    label = SOURCE_LABELS[source]

    if source == SOURCE_STATION:
        if station_count <= 0:
            return None, "载荷中没有规划测量站点"
        station = min(station, int(station_count) - 1)
        label = f"站点 {station + 1}/{int(station_count)}"
    elif source == SOURCE_TRAJECTORY:
        count = _point_count(groups, group)
        if count <= 0:
            return None, "当前轨迹组尚无轨迹点"
        point = min(point, count - 1)
        group_name = str(getattr(groups[group], "name", f"轨迹组 {group + 1}"))
        label = f"{group_name} · P{point + 1}"

    view = str(selection.view)
    if view not in VIEW_LABELS:
        view = "scanner_camera"
    mode = str(selection.mode)
    if mode not in MODE_LABELS:
        mode = "rgb"
    if view == "scanner_pointcloud":
        # A dedicated point-cloud view has no meaningful RGB/depth conversion.
        mode = "pointcloud"

    return (
        ResolvedCapture(
            source=source,
            source_label=label,
            station_index=station,
            group_index=group,
            point_index=point,
            view=view,
            mode=mode,
        ),
        "",
    )


def format_caption(
    resolved: ResolvedCapture,
    shape: Tuple[int, int],
    detail: str = "",
) -> str:
    """One readable line under a captured result."""
    view = VIEW_LABELS.get(resolved.view, resolved.view)
    mode = MODE_LABELS.get(resolved.mode, resolved.mode)
    width, height = int(shape[0]), int(shape[1])
    base = f"取图结果：{resolved.source_label} · {view} · {mode} · {width}×{height}"
    return base + (f" · {detail}" if detail else "")


def visible_fields(source: str) -> Tuple[str, ...]:
    """Source-specific selectors that must be *visible* for ``source``."""
    return SOURCE_FIELDS.get(str(source), ())


def _count_text(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{int(value)}"
    except (TypeError, ValueError):
        return "—"


def format_preview_evidence(
    *,
    pose_label: str,
    visible_markers: Optional[int] = None,
    total_markers: Optional[int] = None,
    work_distance_mm: Optional[float] = None,
    valid_points: Optional[int] = None,
) -> str:
    """The evidence line of step ③: what the operator is about to capture.

    Everything is optional because the Tracker has no stand-off and a colour
    capture has no point count; a missing number renders as ``—`` instead of
    inventing a plausible value, which is the whole point of the fail-closed
    UI doctrine.
    """
    marker_text = (
        f"marker {_count_text(visible_markers)}/{_count_text(total_markers)}"
        if total_markers is not None
        else (f"marker {_count_text(visible_markers)}" if visible_markers is not None else "marker —")
    )
    distance_text = (
        f"工作距 {float(work_distance_mm):.0f} mm"
        if work_distance_mm is not None
        else "工作距 —"
    )
    points_text = (
        f"有效点 {int(valid_points)}"
        if valid_points is not None
        else "有效点 待捕获实测"
    )
    return " · ".join(
        [str(pose_label), marker_text, distance_text, points_text]
    )


def format_result_metadata(
    *,
    at: str,
    source_label: str,
    view: str,
    mode: str,
    resolution: Tuple[int, int],
    evidence: str = "已冻结（仿真）",
) -> str:
    """The metadata grid of the step-④ result card, on one line."""
    view_label = VIEW_LABELS.get(view, view)
    mode_label = MODE_LABELS.get(mode, mode)
    width, height = int(resolution[0]), int(resolution[1])
    return " · ".join(
        [
            str(at),
            str(source_label),
            view_label,
            mode_label,
            f"{width}×{height}",
            str(evidence),
        ]
    )


def safe_filename(resolved: ResolvedCapture, suffix: str = ".png") -> str:
    """Deterministic default name for the capture-export dialog."""
    stem = f"{resolved.source_label}_{VIEW_LABELS.get(resolved.view, resolved.view)}"
    stem = _UNSAFE.sub("_", stem).strip("._")
    return f"InspectStudio_{stem}{suffix}"
