# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Renders a planning result into a playable animation.

The timeline already stores, for every sample, the robot link frames, the
sensor pose and the cumulative coverage.  This module projects those samples
with a deterministic orthographic isometric camera onto a static scene image
(workpiece triangles, obstacles, station markers and the travel path) and
writes an animated GIF using Pillow -- no GPU, browser or ffmpeg required.
When ffmpeg is available an ``.mp4`` target is also honoured.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import webbrowser
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

__all__ = [
    "PlanVideoError",
    "default_video_path",
    "play_plan_video",
    "render_plan_video",
]

_BG = (11, 14, 17)
_PANEL = (21, 25, 30)
_BORDER = (43, 50, 59)
_TEXT = (220, 228, 236)
_MUTED = (139, 148, 158)
_ACCENT = (47, 129, 247)
_OK = (46, 204, 113)
_WARN = (245, 166, 35)
_PART = (118, 132, 150)
_OBSTACLE = (96, 72, 78)
_ARM = (226, 233, 240)
_JOINT = (47, 129, 247)


class PlanVideoError(RuntimeError):
    """Raised when a plan animation cannot be rendered."""


def default_video_path(
    payload: Mapping[str, Any], directory: Optional[str | Path] = None
) -> Path:
    """Deterministic default output path (``<directory>/plan_preview.gif``)."""
    base = Path(directory) if directory is not None else Path.cwd()
    return base / "plan_preview.gif"


@lru_cache(maxsize=8)
def _load_font(size: int) -> Any:
    """CJK-capable TrueType font when available, else Pillow's default."""
    candidates = []
    windir = os.environ.get("WINDIR", r"C:\Windows")
    for name in ("msyh.ttc", "simhei.ttf", "msjh.ttc", "simsun.ttc", "arial.ttf"):
        candidates.append(os.path.join(windir, "Fonts", name))
    candidates.extend(
        [
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/System/Library/Fonts/PingFang.ttc",
        ]
    )
    for candidate in candidates:
        if os.path.isfile(candidate):
            try:
                return ImageFont.truetype(candidate, int(size))
            except Exception:  # pragma: no cover - broken font file
                continue
    try:
        return ImageFont.load_default(size=int(size))
    except TypeError:  # pragma: no cover - old Pillow
        return ImageFont.load_default()


def _matrix_origin(matrix: Any) -> Optional[np.ndarray]:
    try:
        arr = np.asarray(matrix, dtype=float)
        if arr.shape == (4, 4):
            origin = arr[:3, 3]
        elif arr.size == 16:
            origin = arr.reshape(4, 4)[:3, 3]
        else:
            return None
        if not np.all(np.isfinite(origin)):
            return None
        return origin
    except Exception:  # pragma: no cover - malformed frame
        return None


def _append_points(collected: List[np.ndarray], values: Any) -> None:
    """Adds finite ``(n, 3)`` points; malformed coordinates are skipped.

    Tampered or partially synthesised payloads may carry strings, ragged
    lists or NaN; rendering must stay total and never escape as exit 5.
    """
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return
    if arr.ndim == 1 and arr.size and arr.size % 3 == 0:
        arr = arr.reshape(-1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.size == 0:
        return
    if not np.all(np.isfinite(arr)):
        return
    collected.append(arr)


def _scene_section(payload: Mapping[str, Any]) -> Tuple[Mapping[str, Any], List[Mapping[str, Any]]]:
    dataset = payload.get("scene_dataset")
    if not isinstance(dataset, Mapping):
        return {}, []
    workpiece = dataset.get("workpiece")
    obstacles = dataset.get("obstacles")
    obstacle_list = [
        item for item in (obstacles if isinstance(obstacles, (list, tuple)) else [])
        if isinstance(item, Mapping)
    ]
    return (workpiece if isinstance(workpiece, Mapping) else {}), obstacle_list


def _point3(value: Any) -> Optional[List[float]]:
    """Coerces ``[x, y, z]`` to finite floats, or ``None`` when malformed."""
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        return None
    try:
        coords = [float(v) for v in value]
    except (TypeError, ValueError):
        return None
    if len(coords) != 3 or not all(math.isfinite(v) for v in coords):
        return None
    return coords


class _Projector:
    """Orthographic isometric projection with auto-fit bounds."""

    def __init__(self, points: np.ndarray, width: int, height: int, margin: int = 24):
        self.width = int(width)
        self.height = int(height)
        az = math.radians(38.0)
        el = math.radians(27.0)
        # Camera looks from front-right-above towards the scene.
        forward = np.array(
            [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), -math.sin(el)]
        )
        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(world_up, forward)
        norm = np.linalg.norm(right)
        if norm < 1e-9:
            right = np.array([1.0, 0.0, 0.0])
        else:
            right = right / norm
        up = np.cross(forward, right)
        self.forward = forward
        self.right = right
        self.up = up
        if points.size == 0:
            points = np.zeros((1, 3))
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        self.center = (pts.min(axis=0) + pts.max(axis=0)) * 0.5
        rel = pts - self.center
        u = rel @ right
        v = rel @ up
        span_u = max(float(u.max() - u.min()), 1.0)
        span_v = max(float(v.max() - v.min()), 1.0)
        usable_w = max(1.0, self.width - 2 * margin)
        usable_h = max(1.0, self.height - 2 * margin - 46)
        scale = min(usable_w / span_u, usable_h / span_v)
        self.scale = max(0.05, scale)
        self.mid_u = float(u.min() + u.max()) * 0.5
        self.mid_v = float(v.min() + v.max()) * 0.5

    def project(self, point: Sequence[float]) -> Tuple[float, float]:
        p = np.asarray(point, dtype=float) - self.center
        u = float(p @ self.right) - self.mid_u
        v = float(p @ self.up) - self.mid_v
        x = self.width * 0.5 + u * self.scale
        y = (self.height - 46) * 0.5 + 23.0 - v * self.scale
        return (x, y)

    def depth(self, point: Sequence[float]) -> float:
        return float((np.asarray(point, dtype=float) - self.center) @ self.forward)


def _collect_points(payload: Mapping[str, Any]) -> np.ndarray:
    collected: List[np.ndarray] = []
    workpiece, obstacles = _scene_section(payload)
    if workpiece.get("vertices"):
        _append_points(collected, workpiece["vertices"])
    for obstacle in obstacles:
        if obstacle.get("vertices"):
            _append_points(collected, obstacle["vertices"])
    trajectory = payload.get("trajectory_payload")
    trajectory = trajectory if isinstance(trajectory, Mapping) else {}
    waypoints = trajectory.get("waypoints")
    for waypoint in waypoints if isinstance(waypoints, (list, tuple)) else []:
        if not isinstance(waypoint, Mapping):
            continue
        pose = waypoint.get("sensor_pose") or {}
        pos = pose.get("position_mm") if isinstance(pose, Mapping) else None
        if pos:
            _append_points(collected, [pos])
    timeline = payload.get("simulation_timeline")
    frames = timeline.get("frames") if isinstance(timeline, Mapping) else None
    for frame in frames if isinstance(frames, (list, tuple)) else []:
        if not isinstance(frame, Mapping):
            continue
        link_frames = frame.get("link_frames")
        for matrix in link_frames if isinstance(link_frames, (list, tuple)) else []:
            origin = _matrix_origin(matrix)
            if origin is not None:
                collected.append(origin.reshape(1, 3))
        pose = frame.get("sensor_pose") or {}
        pos = pose.get("position_mm") if isinstance(pose, Mapping) else None
        if pos:
            _append_points(collected, [pos])
    stations = payload.get("station_link_frames")
    for station in stations if isinstance(stations, (list, tuple)) else []:
        if not isinstance(station, (list, tuple)) or not station:
            continue
        origin = _matrix_origin(station[-1])
        if origin is not None:
            collected.append(origin.reshape(1, 3))
    if not collected:
        return np.array([[0.0, 0.0, 0.0], [400.0, -300.0, 120.0]])
    return np.vstack(collected)


def _draw_mesh(
    draw: ImageDraw.ImageDraw,
    projector: _Projector,
    vertices: Sequence[Sequence[float]],
    triangles: Sequence[Sequence[int]],
    fill: Tuple[int, int, int],
    max_triangles: int = 4000,
) -> None:
    if not isinstance(vertices, (list, tuple)) or not isinstance(triangles, (list, tuple)):
        return
    if not vertices or not triangles:
        return
    try:
        verts = np.asarray(vertices, dtype=float).reshape(-1, 3)
    except (TypeError, ValueError):
        return
    if not np.all(np.isfinite(verts)):
        return
    tris = []
    for candidate in triangles:
        try:
            item = list(candidate)
        except TypeError:
            continue
        if len(item) == 3:
            tris.append(item)
    if not tris:
        return
    if len(tris) > max_triangles:
        step = max(1, len(tris) // max_triangles)
        tris = tris[::step]
    light = np.array([0.35, -0.45, 0.82])
    light = light / np.linalg.norm(light)
    faces = []
    for tri in tris:
        try:
            a, b, c = verts[tri[0]], verts[tri[1]], verts[tri[2]]
        except (IndexError, ValueError, TypeError):
            continue
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal = normal / norm
        if normal @ projector.forward > 0:
            continue  # back-face culling
        center = (a + b + c) / 3.0
        shade = 0.62 + 0.38 * max(0.0, float(normal @ light))
        color = tuple(min(255, int(channel * shade)) for channel in fill)
        pts = [projector.project(a), projector.project(b), projector.project(c)]
        faces.append((projector.depth(center), pts, color))
    faces.sort(key=lambda item: item[0], reverse=True)
    for _depth, pts, color in faces:
        draw.polygon(pts, fill=color)


def _path_and_stations(payload: Mapping[str, Any]) -> Tuple[List[List[float]], List[List[float]]]:
    path: List[List[float]] = []
    stations: List[List[float]] = []
    trajectory = payload.get("trajectory_payload")
    trajectory = trajectory if isinstance(trajectory, Mapping) else {}
    waypoints = trajectory.get("waypoints")
    for waypoint in waypoints if isinstance(waypoints, (list, tuple)) else []:
        if not isinstance(waypoint, Mapping):
            continue
        pose = waypoint.get("sensor_pose") or {}
        pos = pose.get("position_mm") if isinstance(pose, Mapping) else None
        point = _point3(pos) if pos else None
        if point is None:
            continue
        path.append(point)
        if waypoint.get("is_measurement"):
            stations.append(point)
    if not path:
        raw_stations = payload.get("station_link_frames")
        for station in raw_stations if isinstance(raw_stations, (list, tuple)) else []:
            if isinstance(station, (list, tuple)) and station:
                origin = _matrix_origin(station[-1])
                if origin is not None:
                    point = [float(v) for v in origin]
                    path.append(point)
                    stations.append(point)
    return path, stations


def _render_background(
    payload: Mapping[str, Any], projector: _Projector, width: int, height: int
) -> Image.Image:
    image = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(image)
    # Subtle grid in world XY at z=0 gives depth without hiding the part.
    grid_color = (24, 29, 35)
    for i in range(-4, 9):
        for a, b in (
            ((i * 100.0, -600.0, 0.0), (i * 100.0, 400.0, 0.0)),
            ((-400.0, i * 100.0 - 200.0, 0.0), (800.0, i * 100.0 - 200.0, 0.0)),
        ):
            draw.line([projector.project(a), projector.project(b)], fill=grid_color, width=1)
    workpiece, obstacles = _scene_section(payload)
    for obstacle in obstacles:
        _draw_mesh(
            draw,
            projector,
            obstacle.get("vertices") or [],
            obstacle.get("triangles") or [],
            _OBSTACLE,
        )
    _draw_mesh(
        draw,
        projector,
        workpiece.get("vertices") or [],
        workpiece.get("triangles") or [],
        _PART,
    )
    path, stations = _path_and_stations(payload)
    projected = [projector.project(point) for point in path]
    if len(projected) >= 2:
        draw.line(projected, fill=(44, 78, 128), width=2)
    for index, point in enumerate(projected):
        radius = 3 if index % 3 == 0 or index == len(projected) - 1 else 0
        if radius:
            x, y = point
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=(52, 96, 160))
    for point in stations:
        x, y = projector.project(point)
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], outline=_OK, width=2)
        draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=_OK)
    return image


def _synthesize_frames(payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    timeline = payload.get("simulation_timeline")
    if isinstance(timeline, Mapping):
        raw_frames = timeline.get("frames")
        if isinstance(raw_frames, (list, tuple)):
            frames = [frame for frame in raw_frames if isinstance(frame, Mapping)]
            if frames:
                return frames
    # Older payloads may only carry station frames; interpolate linearly between
    # consecutive link-frame matrices so playback still shows arm motion.
    station_items = payload.get("station_link_frames")
    stations = [
        list(item)
        for item in (station_items if isinstance(station_items, (list, tuple)) else [])
        if isinstance(item, (list, tuple)) and item
    ]
    raw_times = payload.get("station_times_s")
    times = list(raw_times) if isinstance(raw_times, (list, tuple)) else []
    trajectory = payload.get("trajectory_payload")
    trajectory = trajectory if isinstance(trajectory, Mapping) else {}
    raw_waypoints = trajectory.get("waypoints")
    waypoints = [
        wp for wp in (raw_waypoints if isinstance(raw_waypoints, (list, tuple)) else [])
        if isinstance(wp, Mapping)
    ]
    coverage_values: List[float] = []
    for wp in waypoints:
        try:
            coverage_values.append(float(wp.get("cumulative_coverage") or 0.0))
        except (TypeError, ValueError):
            coverage_values.append(0.0)
    frames: List[Dict[str, Any]] = []
    for index, station in enumerate(stations):
        if index < len(times):
            try:
                time_s = float(times[index])
            except (TypeError, ValueError):
                time_s = float(index)
            if not math.isfinite(time_s):
                time_s = float(index)
        else:
            time_s = float(index)
        frames.append(
            {
                "time_s": time_s,
                "link_frames": station,
                "sensor_pose": {
                    "position_mm": _matrix_origin(station[-1]).tolist()
                    if station and _matrix_origin(station[-1]) is not None
                    else [0.0, 0.0, 0.0]
                },
                "cumulative_coverage": (
                    coverage_values[min(index, len(coverage_values) - 1)]
                    if coverage_values
                    else 0.0
                ),
                "waypoint_index": index,
                "measurement_active": True,
            }
        )
    return frames


def _draw_overlay(
    image: Image.Image,
    projector: _Projector,
    frame: Mapping[str, Any],
    payload: Mapping[str, Any],
    output: Path,
    frame_index: int,
    frame_total: int,
    timestamp: float,
    progress: float,
) -> None:
    draw = ImageDraw.Draw(image)
    frames = frame.get("link_frames")
    points = []
    for matrix in frames if isinstance(frames, (list, tuple)) else []:
        origin = _matrix_origin(matrix)
        if origin is not None:
            points.append(projector.project(origin))
    if len(points) >= 2:
        draw.line(points, fill=_ARM, width=4)
    for point in points[:-1]:
        x, y = point
        draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=_JOINT)
    if points:
        # Flange/tip highlighted.
        x, y = points[-1]
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=_ACCENT, outline=_TEXT)
    pose = frame.get("sensor_pose") or {}
    pos = pose.get("position_mm") if isinstance(pose, Mapping) else None
    mark = _point3(pos) if pos else None
    if mark is not None:
        x, y = projector.project(mark)
        active = bool(frame.get("measurement_active"))
        color = _OK if active else _WARN
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=color)
        if active:
            # Simple measurement FOV cone pointing towards the workpiece centre.
            workpiece, _obstacles = _scene_section(payload)
            vertices = workpiece.get("vertices")
            target = None
            if vertices:
                try:
                    mean = np.mean(np.asarray(vertices, dtype=float).reshape(-1, 3), axis=0)
                except (TypeError, ValueError):
                    mean = None
                if mean is not None and np.all(np.isfinite(mean)):
                    target = mean
            if target is not None:
                tx, ty = projector.project(target)
                dx, dy = tx - x, ty - y
                length = max(1.0, math.hypot(dx, dy))
                ux, uy = dx / length, dy / length
                nx, ny = -uy, ux
                spread = min(34.0, length * 0.22)
                draw.polygon(
                    [
                        (x, y),
                        (x + ux * length * 0.9 + nx * spread, y + uy * length * 0.9 + ny * spread),
                        (x + ux * length * 0.9 - nx * spread, y + uy * length * 0.9 - ny * spread),
                    ],
                    outline=(46, 130, 90),
                )
    # Bottom progress bar.
    bar_y = image.height - 12
    draw.rectangle([16, bar_y, image.width - 16, bar_y + 5], fill=_PANEL, outline=_BORDER)
    filled = int((image.width - 32) * max(0.0, min(1.0, progress)))
    if filled > 0:
        draw.rectangle([16, bar_y, 16 + filled, bar_y + 5], fill=_ACCENT)
    # Header HUD.
    draw.rectangle([14, 12, min(image.width - 14, 14 + 430), 52], fill=_PANEL, outline=_BORDER)
    draw.text(
        (24, 19), "InspectStudio | 测量路径规划回放", fill=_TEXT, font=_load_font(14)
    )
    coverage = frame.get("cumulative_coverage")
    if coverage is None:
        coverage = (payload.get("coverage_payload") or {}).get("global_coverage")
    try:
        coverage_text = f"{float(coverage) * 100.0:.1f}%"
    except (TypeError, ValueError):
        coverage_text = str(coverage if coverage is not None else "—")
    waypoint = frame.get("waypoint_index")
    state = "测量" if frame.get("measurement_active") else "移动"
    line = (
        f"帧 {frame_index + 1}/{frame_total}  t={timestamp:.2f}s  "
        f"覆盖率 {coverage_text}  站点 {waypoint if waypoint is not None else '—'}  {state}"
    )
    draw.text((24, 37), line, fill=_MUTED, font=_load_font(11))
    draw.text((16, image.height - 38), output.name, fill=_MUTED, font=_load_font(11))


def _fit_frames(frames: List[Dict[str, Any]], max_frames: int) -> List[int]:
    count = len(frames)
    if count <= 0:
        return []
    if max_frames <= 0 or count <= max_frames:
        return list(range(count))
    step = count / float(max_frames)
    indices = sorted({min(count - 1, int(round(i * step))) for i in range(max_frames)})
    return indices


def render_plan_video(
    payload: Mapping[str, Any],
    output_path: str | Path,
    *,
    width: int = 960,
    height: int = 600,
    fps: float = 8.0,
    max_frames: int = 200,
) -> Dict[str, Any]:
    """Renders ``payload`` into an animated GIF (or MP4 when ffmpeg exists).

    Options and the encoder are validated *before* any frame is composed:
    ``nan``/``inf``/non-positive fps used to be clamped or defaulted silently,
    and an ``.mp4`` target without ffmpeg drew every frame before failing.
    """
    output = Path(output_path)
    try:
        fps = float(fps)
    except (TypeError, ValueError) as exc:
        raise PlanVideoError(
            f"fps must be a finite number greater than 0, got {fps!r}"
        ) from exc
    if not math.isfinite(fps) or fps <= 0.0:
        raise PlanVideoError(f"fps must be a finite number greater than 0, got {fps!r}")
    try:
        requested_width, requested_height = int(width), int(height)
    except (TypeError, ValueError) as exc:
        raise PlanVideoError(
            f"width and height must be positive integers, got {width!r}x{height!r}"
        ) from exc
    if requested_width <= 0 or requested_height <= 0:
        raise PlanVideoError(
            f"width and height must be positive integers, got {width!r}x{height!r}"
        )
    width = max(320, requested_width)
    height = max(240, requested_height)
    suffix = output.suffix.lower()
    video_suffix = suffix in {".mp4", ".webm", ".avi"}
    ffmpeg = shutil.which("ffmpeg") if video_suffix else None
    if video_suffix and not ffmpeg:
        raise PlanVideoError(
            "ffmpeg is required for MP4/WebM output; use .gif or install ffmpeg"
        )
    frames = _synthesize_frames(payload)
    if not frames:
        raise PlanVideoError("plan payload has no timeline frames to render")
    indices = _fit_frames(frames, int(max_frames))
    if not indices:
        raise PlanVideoError("plan payload has no timeline frames to render")
    points = _collect_points(payload)
    if points.size == 0:
        points = np.array([[0.0, 0.0, 0.0], [400.0, -300.0, 120.0]])
    projector = _Projector(points, width, height)
    background = _render_background(payload, projector, width, height)
    images: List[Image.Image] = []
    times: List[float] = []
    for order, index in enumerate(indices):
        frame = frames[index]
        image = background.copy()
        try:
            timestamp = float(frame.get("time_s", index / fps))
        except (TypeError, ValueError):
            timestamp = index / fps
        if not math.isfinite(timestamp):
            timestamp = index / fps
        times.append(timestamp)
        _draw_overlay(
            image,
            projector,
            frame,
            payload,
            output,
            index,
            len(frames),
            timestamp,
            order / max(1, len(indices) - 1) if len(indices) > 1 else 1.0,
        )
        images.append(image)
    duration_ms = max(40, int(round(1000.0 / fps)))
    frame_delay_ms: Optional[int] = None
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        if ffmpeg is not None:
            command = [
                ffmpeg,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(output),
            ]
            process = subprocess.Popen(command, stdin=subprocess.PIPE)
            assert process.stdin is not None
            for image in images:
                process.stdin.write(image.tobytes())
            process.stdin.close()
            code = process.wait()
            if code != 0:
                raise PlanVideoError(f"ffmpeg failed with exit code {code}")
            duration_s = round(len(images) / fps, 3)
        else:
            if suffix != ".gif":
                output = output.with_suffix(".gif")
            palette_frames = [image.convert("P", palette=Image.ADAPTIVE, colors=128) for image in images]
            palette_frames[0].save(
                output,
                save_all=True,
                append_images=palette_frames[1:],
                duration=duration_ms,
                loop=0,
                optimize=False,
                disposal=2,
            )
            frame_delay_ms = duration_ms
            # GIF stores per-frame centisecond delays; report the real playback
            # length so a high requested fps does not claim a shorter video.
            duration_s = round(len(images) * duration_ms / 1000.0, 3)
    except OSError as exc:
        raise PlanVideoError(f"cannot write plan video to {output}: {exc}") from exc
    return {
        "path": str(output),
        "format": output.suffix.lstrip(".").lower(),
        "frame_count": len(images),
        "source_frame_count": len(frames),
        "width": width,
        "height": height,
        "fps": fps,
        "duration_s": duration_s,
        "frame_delay_ms": frame_delay_ms,
        "bytes": output.stat().st_size if output.is_file() else 0,
    }


def play_plan_video(path: str | Path) -> bool:
    """Opens the rendered animation with the platform's default player."""
    target = Path(path)
    if not target.is_file():
        return False
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(target))  # type: ignore[attr-defined]
            return True
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
            return True
        if shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", str(target)])
            return True
        return bool(webbrowser.open(target.resolve().as_uri()))
    except Exception:  # pragma: no cover - depends on desktop integration
        try:
            return bool(webbrowser.open(target.resolve().as_uri()))
        except Exception:
            return False
