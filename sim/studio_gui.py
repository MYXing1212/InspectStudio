"""Ribbon-style InspectStudio workspace.

The UI is built with DearPyGui (MIT) and the 3D canvas is an Open3D offscreen
render of the exact geometry the planner used.  This split is deliberate:
Open3D's own ``gui`` module cannot create a visible window in every desktop
session, while its offscreen renderer is reliable; DearPyGui gives us real
tabs, sliders, controls and closable child windows.

This is a viewer, not a second planner.  Planning parameters only become
visible after ``on_replan`` returns a fresh payload; a rejected replan keeps
the currently displayed scene.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from sim import (  # noqa: E402
    camera_sim,
    pair_zoom,
    capture_workflow,
    file_drop,
    plan_edit,
    pose_probe,
    pose_score,
    score_heatmap,
    studio_errors,
    studio_log,
    interactive,
    preview_transform,
    render_backend,
    robot_kinematics,
    scan_coverage,
    scene_builder,
    scene_props,
    sensor_views,
    studio_layout,
    studio_state,
    studio_ui,
    studio_view,
    tool_gizmo,
    trajectory_model,
    urdf_visual,
    visualizer,
)

__all__ = ["run_studio", "studio_available"]

#: Offscreen 3D render size. Kept at the same 1.6 aspect as the image widget.
#: 1440x900 rather than 960x600: the canvas now grows with the window (a wide
#: screen gives it >2000 client px), and up-scaling a 960-wide render that far
#: reads as a blurry viewport. The texture upload cost stays manageable
#: (5.2 M floats per repaint) because the scene only repaints on user actions.
_SCENE_W, _SCENE_H = 1440, 900


def _resize_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """PIL resize for numpy frames; LANCZOS keeps fine marker numbers legible."""
    from PIL import Image

    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", 3)
    return np.asarray(
        Image.fromarray(image).resize((int(width), int(height)), resample)
    ).astype(np.uint8)
#: Vertical field of view handed to ``Renderer.setup_camera``. The gizmo's
#: pinhole model reads the same constant, so a handle can never be drawn at a
#: different scale than the geometry behind it.
_SCENE_FOV_DEG = 50.0
_PREVIEW_W, _PREVIEW_H = 640, 400
#: Detached-preview window spacing.  Kept beside the feed size because every
#: popout cell derives from the same 16:10 aspect as the dock thumbnails.
_PREVIEW_POPOUT_GAP = 8
_PREVIEW_POPOUT_CAPTION_H = 38
_PREVIEW_POPOUT_HEADER_H = 26
#: Minimum wall-clock spacing between two coverage evaluations while the arm
#: moves. One evaluation is ~10 ms for a 5 k-vertex part; with the in-place
#: colour swap (no full scene rebuild per evaluation) 40 ms keeps a joint drag
#: interactive while the highlight follows the pose almost instantly.
_SCAN_MIN_INTERVAL_S = 0.04
#: Pose-score cadence.  The requirement is ">= 10 Hz while the arm moves"; the
#: probes cost ~0.5 ms together on the reference cell, so the interval -- not
#: the arithmetic -- is what keeps the HUD from owning the frame budget.
#:
#: 80 ms, not 100 ms: the cadence lands on whole frames of the 60 Hz loop, and
#: a 100 ms request is served on the *sixth* frame (101 ms -> 9.1 Hz measured,
#: `report["loop"]["score_hz"]`).  80 ms is served on the fifth (84 ms ->
#: 11.8 Hz), which is the only grid step that actually clears 10 Hz.
_SCORE_MIN_INTERVAL_S = 0.08
#: How close the current joint vector must be to a planned station before the
#: continuity score describes the *plan* instead of the operator's last jogs
#: (0.5 deg).  Comparing numerically rather than trusting the station index is
#: what stops a jogged arm from being graded on somebody else's trajectory.
_SCORE_SERIES_TOL_RAD = 0.0087
#: Prefix for the red collision-highlight shell objects added on top of the
#: arm.  Kept distinct from ``urdf:*`` so adding/removing a highlight never
#: looks like the arm geometry itself changing.
_COLLISION_HL_PREFIX = "__collision_hl__:"
#: Visual treatment of a colliding link, modelled on collision checkers like
#: MoveIt/RViz and RoboDK: the colliding bodies turn saturated red while they
#: are in penetration and return to their authored colours the moment the
#: clearance is restored.  The shell is inflated 2 mm along normals so it
#: wins the depth test cleanly instead of z-fighting the original surface;
#: no transparency trick is needed (and Filament's defaultLit cannot be
#: relied on for alpha blending here).
_COLLISION_HL_GROW_MM = 2.0
_COLLISION_HL_RGB = (1.0, 0.16, 0.12)
#: The one metric row each dimension's evidence line quotes: label, value,
#: threshold.  Chosen by meaning (not by index) so reordering the rows in
#: ``pose_score`` cannot make the HUD quote "误匹配 0" as the headline.
_SCORE_HEADLINE_METRIC: Dict[str, str] = {
    "collision": "最小距离",
    "tracker": "正确匹配",
    "coverage": "有效覆盖率",
    "continuity": "最大跳变",
}
#: Actions that change the *pose* the score describes.  Layer toggles are not
#: here on purpose: hiding the cage does not move a single ball, and a score
#: that changes when a checkbox does would be lying about the geometry.
_SCORE_POSE_KINDS = frozenset(
    {
        "joint",
        "joint_vector",
        "joint_home",
        "joint_limits",
        "station",
        "station_index",
        "turntable",
        "turntable_toggle",
        "object_pose",
        "object_pose_reset",
        "ik",
        "teach_recall",
        "traj_recall",
        "traj_add",
        "traj_insert",
        "traj_remove",
        "traj_clear",
        "fidelity",
        "sensor",
    }
)
#: Minimum spacing between two 3D canvas repaints during an interaction.
#: A repaint re-renders the 1440x900 scene and uploads a 5.2 M-float texture;
#: capping it at ~30 Hz leaves the rest of the frame budget to the camera
#: previews and the coverage evaluation, which is what removes the drag
#: stutter instead of dropping frames.
_SCENE_MIN_REPAINT_S = 0.033
#: Interactive canvas tier. While the camera is being dragged the scene is
#: still rendered at 1440x900 (the renderer's size is fixed for the session),
#: but the upload that reaches the screen is box-filtered to half size and
#: stretched by the image widget.  Measured per paint on the reference cell:
#:
#: * full   -- render 17 ms + gizmo 3 ms + convert 6 ms + upload 13 ms = 39 ms
#: * tier   -- render 17 ms + gizmo 3 ms + filter 3 ms + convert 1.5 ms
#:             + upload 3.5 ms = 28 ms
#:
#: 30 fps needs <= 33 ms, so the tier is what keeps an orbit from saturating
#: the loop. The full-size repaint follows ~0.2 s after the last camera event.
_INTERACT_SCALE = 0.5
_INTERACT_W, _INTERACT_H = int(_SCENE_W * _INTERACT_SCALE), int(_SCENE_H * _INTERACT_SCALE)
#: How long after the last camera event the fast tier stays on. Long enough to
#: bridge the gap between two drag events (a slow mouse reports at ~60 Hz) and
#: short enough that stopping the drag settles into full quality immediately.
_INTERACT_HOLD_S = 0.22
#: How far apart sensor-feed repaints are while a pose is moving.  One feed
#: costs a full-scene read-back (20 ms) plus a resize and the lens pass
#: (~17 ms); painting it on the same tick as the canvas is what pushes a tick
#: past the length where Filament's read-back starts coming back black (see
#: :meth:`_present_canvas`).  5 Hz still reads as live evidence while the arm
#: moves, and the feeds catch up the moment it stops.
_PREVIEW_MOTION_INTERVAL_S = 0.2
#: A pump() exception is reported at most once per interval when the failure
#: repeats.  It must be a diagnostic, never a per-frame flood that hides the
#: operator's own console output.
_PUMP_FAILURE_LOG_S = 5.0
#: No input event for this long while a gesture flag still claims a button is
#: held means DPG lost the release (or the viewport lost focus mid-drag).
#: Reconciliation then drops the stale gesture so the next press re-anchors.
_GESTURE_STALE_S = 3.0
#: Texture tag of the interactive tier (the full-size one is
#: ``studio_scene_tex``, created first so ``scene_image`` starts on it).
_CANVAS_FAST_TEX = "studio_scene_tex_fast"
_SCENE_TEXTURE = "studio_scene_tex"
#: Share of pure-black pixels above which a frame is a damaged read-back rather
#: than a dark scene.  The background renders (10, 14, 23) and the darkest
#: material near (40, 44, 50), so a pixel with no channel above 2 can only come
#: from a buffer that was never written.  1% leaves room for a stray pixel while
#: catching the measured 40-70% bands.
_MAX_UNLIT_FRACTION = 0.01
#: Displayed background colour -- ``set_background([0.055, 0.062, 0.082])``
#: after Filament's tone map, measured off the reference render.  A near-black
#: blue-grey instead of pure black: it separates the viewport from the panels
#: around it, and it is still far above the "never written" threshold the
#: damaged-frame check uses (no channel <= 2).
_SCENE_BG_RGB = (16, 18, 25)
#: Renders attempted per paint before the last complete frame is kept.
#:
#: Measured on the reference cell (1440x900, full workcell, demo motion): each
#: ``render_to_image`` returns a damaged buffer about 70% of the time, and the
#: two attempts are close to independent -- three attempts in the same
#: millisecond still failed one paint in two.  Correct frames per second peak
#: at *low* attempt counts, because cost is linear in attempts while success is
#: not: 1 attempt gives ~7 complete pictures/s, 2 give ~5.6, 3 give ~3.5.  So
#: the retry budget belongs to time, not to the millisecond -- one immediate
#: retry here, the rest via :data:`_DAMAGE_RETRY_TICKS` re-arming the canvas.
#:
#: Long-drag note: a plain sequence of read-backs starts returning damaged
#: buffers after ~400 calls and never recovers (measured on the reference
#: host).  Orbiting at ~30 fps with two same-millisecond attempts reaches that
#: point in ~15 s -- the "long orbit turns into wireframe" report.  An active
#: camera gesture therefore uses one attempt per paint (the second is strongly
#: correlated and rarely rescues a frame); the next pump tick re-arms an
#: uncorrelated retry.  Idle/structural paints keep the full budget.
#:
#: NOTE: the numbers above are for Filament's **Vulkan** read-back.  The
#: reference host now defaults to the OpenGL backend (see
#: ``sim/render_backend.py``), whose read-back is synchronous; the retry and
#: damage accounting still apply to any residual torn frame.
_RENDER_ATTEMPTS = 2
#: Consecutive damaged paints after which the canvas stops re-arming itself.
#: Each re-arm costs one render (45 ms), so an unbounded streak would pin the
#: GPU forever on a machine whose read-back never succeeds; six ticks is long
#: enough to ride out a burst (measured streaks ran 2-4) and short enough that
#: an idle window settles instead of spinning.
_DAMAGE_RETRY_TICKS = 6
#: How long the tool must hold still before the exact (depth-buffer) occlusion
#: pass is allowed to run. That pass costs ~100 ms, so running it on the frame
#: right after a pose change would make a slow drag alternate 10 ms and 110 ms
#: frames -- visible stutter. A quiet period means it only ever runs once the
#: operator has stopped, which is exactly when the extra accuracy matters.
_SCAN_SETTLE_S = 0.25
_TAB_TAGS = {
    "规划": "tab_planning",
    "仿真": "tab_simulation",
    "视图": "tab_view",
    "取图": "tab_capture",
    "URDF": "tab_urdf",
    "运动学": "tab_kinematics",
    "诊断": "tab_diagnostic",
}
#: Reverse map used by the once-per-frame tab poll in pump().
_TAB_LABELS = {tag: label for label, tag in _TAB_TAGS.items()}
#: Default orbit target. Frames the whole workcell: the arm and workpiece at
#: x ~ 0..520 and the crossbar Tracker at (600, 0, 1200). The previous
#: (250, -150, 350) at 1650 mm pushed the Tracker head above the viewport.
_CENTER = np.array([350.0, -60.0, 520.0])
#: Extensions accepted by the workpiece import dialog.
_PART_EXTENSIONS = (".stl", ".obj", ".ply", ".step", ".stp", ".iges", ".igs")
_NEAR_MM, _FAR_MM = 10.0, 20000.0
#: Pitch limits shared by drag, presets and programmatic set_view(). The range
#: stays strictly inside +-pi/2 so the world-Z projection used for ``up``
#: never degenerates (see :func:`_scene_camera_up`).
_PITCH_LIMIT = 1.4
#: Camera envelope that keeps Filament's read-back reliable.
#:
#: Measured with a live DPG window: a normal view repaints in ~70 ms and its
#: read-back is a complete frame; dragging pitch to the 1.4 rad pole AND
#: zooming inside ~1100 mm slows one paint to 160-250 ms, after which
#: ``render_to_image`` returns an unwritten all-zero buffer on *every* tick.
#: The damaged-frame guard then keeps the previous picture, the retry streak
#: exceeds its budget and the canvas stops repainting forever -- even after
#: F8 restores the exact initial camera.  Keeping user input inside this
#: envelope prevents the renderer from ever entering that sticky state.
_PITCH_DRAG_LIMIT = 1.15
_MIN_ORBIT_DISTANCE_MM = 1600.0
_MAX_ORBIT_DISTANCE_MM = 3200.0
#: A single frame of pointer/wheel input cannot jump the whole envelope.
#: Live probes: a middle-drag that moved the orbit target >250 mm in one frame
#: made Filament's read-back return an all-zero buffer on every later tick
#: (irreversible), while the same total travel spread over smaller steps was
#: fine.  This is the real "large pan freezes the canvas" mechanism.
_MAX_GESTURE_DELTA_PX = 160.0
_MAX_WHEEL_NOTCHES = 3.0
_MAX_PAN_STEP_MM = 80.0
#: Absolute orbit-target bound shared by every entry point (drag, focus,
#: part fit, presets).  Keeps the workcell inside the view frustum.
_PAN_HARD_LIMIT_MM = 900.0
#: A stuck read-back is retried at a low rate instead of never again.
_RENDER_HEALTH_RETRY_S = 0.4
_RENDER_HEALTH_DECAY_S = 1.5
_DAMAGE_HEALTH_THRESHOLD = 12
#: Once the read-back has been damaged this long without a single complete
#: frame, the GPU channel is declared dead.  Probes on the reference machine
#: (DPG 2.3.1 / D3D11 + Open3D 0.20 / Filament **Vulkan**) showed the failure
#: is process-wide: after ~100-400 read-backs every later ``render_to_image``
#: returns an all-zero buffer.  The root cause is the Vulkan read-back itself:
#: ``run_studio`` now selects Filament's **OpenGL** backend before the engine
#: is created (``sim/render_backend.py``; 300/300 reads clean on the same
#: host), so this fallback is reserved for machines where OpenGL cannot be
#: selected or the channel still dies.  The canvas then drops to a CPU
#: wireframe rebuilt from the live camera on every gesture -- orbit, zoom and
#: pan stay visibly responsive instead of freezing on a stale frame.  The
#: wireframe is the *last* resort: a dead channel has to survive a long,
#: uninterrupted black run before the canvas gives up on 3D (the Vulkan path
#: also budgets one read per tick and isolates uploads; OpenGL bypasses both).
_NAV_FALLBACK_STREAK = 60
_NAV_FALLBACK_AFTER_S = 5.0
#: While in wireframe mode, spend one GPU read every few seconds: a driver
#: that recovers on its own restores the full 3D view without a restart.
_NAV_RECOVERY_PROBE_S = 6.0
#: Left-hand label column and control width used by every parameter row. The
#: two numbers are fixed so labels line up down the panel; they are sized for
#: the 26 px CJK font (7 glyphs) and must not be derived from the panel width,
#: or the rows would re-flow whenever the window is resized.
_LABEL_W = 176
_FIELD_W = 220
_CHILD_INDENT = 22

#: Enum values -> operator-facing labels. The state keeps the wire values the
#: planner contract uses (``mid``, ``area_structured_light``); only what the
#: operator reads is Chinese. Without this the sensor combo clipped to
#: "area_structur" inside a 200 px field, which told the user nothing.
_FIDELITY_LABELS: Dict[str, str] = {"low": "低", "mid": "中", "high": "高"}
_SENSOR_LABELS: Dict[str, str] = {
    "area_structured_light": "面结构光",
    "multi_line_structured_light": "多线结构光",
}
#: Preview render modes. Shown in Chinese beside the fidelity/sensor combos; the
#: state still stores the wire value so the payload and tests stay unchanged.
_VIEW_MODE_LABELS: Dict[str, str] = {
    "rgb": "彩色",
    "gray": "灰度",
    "depth": "深度",
    "pointcloud": "点云",
}
#: Shown in the teach-point dropdown while the list is empty.
_NO_TEACH_POINTS = "（尚无示教点）"
#: Same idea for the trajectory-point list, and the labels of the gizmo modes.
_NO_TRAJ_POINTS = "（尚无轨迹点）"
_GIZMO_MODE_LABELS: Dict[str, str] = {"平移": "translate", "旋转": "rotate"}
#: What the handles drive and which axes they show. Local follows the object;
#: world stays aligned with the cell. W toggles the latter from the canvas.
_GIZMO_TARGET_LABELS: Dict[str, str] = {
    "末端 Scanner": "scanner",
    "Tracker 双目": "tracker",
    "被测工件": "workpiece",
}
_GIZMO_FRAME_LABELS: Dict[str, str] = {"局部": "local", "世界": "world"}
#: Scene-tree node -> gizmo target, used by the preview right-click menu.
_TREE_GIZMO_TARGET: Dict[str, str] = {
    "sensor_scanner": "scanner",
    "arm_tool": "scanner",
    "sensor_tracker": "tracker",
    "scene_workpiece": "workpiece",
    "external_turntable": "workpiece",
    "scene_markers": "scanner",
}
#: Kernel rejection codes -> what the operator reads in the diagnostics tab.
#: The codes come from ``SensorModel::isMeasurable``; unknown ones fall back to
#: the raw string so a new kernel reason never disappears from the panel.
_SCAN_REASON_LABELS: Dict[str, str] = {
    "behind_sensor": "背向传感器",
    "out_of_dof": "超出景深",
    "out_of_fov": "超出视场",
    "incidence": "入射角超限",
    "projector_outside_fov": "投影器出视场",
    "projector_incidence": "投影入射角超限",
    "occluded": "被遮挡",
    "low_modulation": "调制不足",
    "low_contrast": "对比度不足",
    "specular_glare": "镜面高光",
    "saturated": "过曝",
}
#: Theme tag bound to a control that cannot act (see _set_disabled_look).
_DISABLED_THEME = "studio_theme_disabled"
#: Actions that change the *plan*, not the view.  Mirrors
#: :data:`sim.studio_view.DIRTY_KIND_DOMAINS`; a change here makes the status bar
#: report "参数未同步" until a plan built from the new values is applied.
_PARAM_KINDS = frozenset(
    {"fidelity", "sensor", "target_coverage", "safety_margin", "tracker_n_min", "occlusion"}
)


def _display_label(table: Dict[str, str], value: Any) -> str:
    """Chinese label for a wire value (falls back to the value itself)."""
    text = str(value)
    return table.get(text, text)


def _wire_value(table: Dict[str, str], label: Any) -> str:
    """Inverse of :func:`_display_label`, for combo callbacks."""
    text = str(label)
    for value, shown in table.items():
        if shown == text:
            return value
    return text


def _scan_reason_text(result: Any) -> str:
    """One line: which occlusion model ran and what rejects the most surface."""
    detail = getattr(result, "detail", "") or "精确遮挡（深度缓冲）"
    reasons = getattr(result, "reasons", None) or {}
    top = "、".join(
        f"{_SCAN_REASON_LABELS.get(str(code), str(code))} {count}"
        for code, count in list(reasons.items())[:3]
    )
    return f"遮挡判定：{detail}" + (f" · 主因 {top}" if top else "")


def _yes_no(value: Any) -> str:
    """Chinese boolean for the diagnostic readout (a raw ``True`` reads foreign)."""
    if isinstance(value, bool):
        return "是" if value else "否"
    return "—" if value is None else str(value)


def _dialog_path(app_data: Any) -> str:
    """Extract the chosen path from a DPG file-dialog callback.

    DearPyGui 2.3.1 passes ``{'file_path_name': <full path>, 'file_name': ...,
    'current_path': ..., 'selections': ...}`` -- **there is no ``file_path``
    key**.  Older DPG builds (and the unit-test doubles) used ``file_path``
    as the directory plus ``file_name`` as the leaf.  Reading only
    ``file_path`` silently produced an empty path in the real GUI: the
    importer never ran and the "尚未导入工件" card stayed on screen with no
    error.  Accept every shape so the dialog and the tests agree.
    """
    if not isinstance(app_data, dict):
        return str(app_data) if app_data else ""
    full = app_data.get("file_path_name") or app_data.get("file_path") or ""
    name = app_data.get("file_name") or ""
    if full:
        # ``file_path_name`` is the complete path; ``file_path`` may be a
        # directory in older builds.  Only join when it is clearly a folder
        # (no suffix) and a separate leaf was supplied.
        if name and not os.path.splitext(str(full))[1]:
            return os.path.join(str(full), str(name))
        return str(full)
    directory = app_data.get("current_path") or ""
    if directory and name:
        return os.path.join(str(directory), str(name))
    return str(name) if name else ""


def _import_size_label(size: int) -> str:
    """Compact, right-aligned file size for the import browser."""
    value = int(size or 0)
    if value < 1024:
        return f"{value} B"
    if value < 1024 * 1024:
        return f"{value / 1024:.1f} KB"
    return f"{value / (1024 * 1024):.1f} MB"


def _import_time_label(timestamp: float) -> str:
    """Stable ``YYYY/MM/DD HH:MM`` label; never locale-dependent."""
    try:
        return time.strftime("%Y/%m/%d %H:%M", time.localtime(float(timestamp)))
    except (TypeError, ValueError, OSError):
        return "—"


def _import_dialog_rows(
    directory: str,
    extensions: Sequence[str] = _PART_EXTENSIONS,
    include_hidden: bool = False,
) -> List[Dict[str, Any]]:
    """Lists one directory as display rows for the custom import browser.

    Directories come first, files follow; both are sorted case-insensitively.
    Hidden entries (dot-prefixed) are excluded by default because the native
    dialog in the screenshot wasted six rows on ``.venv``/``.git`` instead of
    showing the model files.  Only *supported* file extensions appear -- the
    old dialog offered every file in ``E:\\Hexagon\\InspectStudio`` and made the
    operator hunt for ``.stl``.
    """
    rows: List[Dict[str, Any]] = []
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                name = entry.name
                if not include_hidden and name.startswith("."):
                    continue
                try:
                    is_dir = entry.is_dir()
                except OSError:  # pragma: no cover - broken symlink
                    continue
                suffix = "" if is_dir else os.path.splitext(name)[1].lower()
                if not is_dir and suffix not in tuple(e.lower() for e in extensions):
                    continue
                try:
                    stat = entry.stat()
                    size, mtime = int(stat.st_size), float(stat.st_mtime)
                except OSError:  # pragma: no cover - race with deletion
                    size, mtime = 0, 0.0
                rows.append(
                    {
                        "name": name,
                        "path": entry.path,
                        "is_dir": is_dir,
                        "ext": suffix,
                        "size": size,
                        "mtime": mtime,
                    }
                )
    except OSError:
        return rows
    rows.sort(key=lambda r: (not r["is_dir"], str(r["name"]).lower()))
    return rows


def _import_dialog_filter(
    rows: Sequence[Mapping[str, Any]],
    query: str = "",
    extension: str = "",
) -> List[Dict[str, Any]]:
    """Filters browser rows by name and by the format dropdown."""
    text = str(query or "").strip().lower()
    # The combo label reads "STEP / IGES"; normalise its spacing before
    # comparing so the grouped filter actually matches .step/.igs files.
    ext = str(extension or "").strip().lower().replace(" ", "")
    result: List[Dict[str, Any]] = []
    for row in rows:
        name = str(row.get("name", "")).lower()
        if text and text not in name:
            continue
        if ext and ext != "全部" and not row.get("is_dir"):
            row_ext = str(row.get("ext", "")).lower()
            if ext.startswith("."):
                if row_ext != ext:
                    continue
            elif ext == "step/iges":
                if row_ext not in (".step", ".stp", ".iges", ".igs"):
                    continue
            elif row_ext != f".{ext}":
                continue
        result.append(dict(row))
    return result


#: Console filter: label -> minimum level.  A combo of level names alone reads
#: like a developer switch; the operator thinks "show me the problems".
_CONSOLE_LEVELS: Dict[str, str] = {
    "全部": "DEBUG",
    "信息以上": "INFO",
    "警告以上": "WARN",
    "仅错误": "ERROR",
}
#: Console rows kept in the child window before it is rebuilt from the buffer.
_CONSOLE_MAX_ROWS = 400
#: Rows painted when the window opens or the buffer is cleared.
_CONSOLE_TAIL_ROWS = 200

#: Fallback preview origins (viewport coordinates) used when no layout has been
#: applied yet -- e.g. a head-less workspace that only builds callback tables.
#: A live workspace replaces them with :meth:`_StudioWorkspace._arrange_previews`.
_PREVIEW_POSITIONS: Dict[str, List[float]] = {
    "tracker_left": [1740.0, 40.0],
    "tracker_right": [2460.0, 40.0],
    "scanner_camera": [1740.0, 600.0],
    "scanner_pointcloud": [2460.0, 600.0],
}
_PREVIEW_WINDOW_SIZE = studio_layout.PREVIEW_WINDOW
#: Human labels for the four sensor previews, shared by the menu, the view tab
#: and the window titles so they can never drift apart.
_PREVIEW_TITLES: Dict[str, str] = {
    "tracker_left": "Tracker · 左目",
    "tracker_right": "Tracker · 右目",
    "scanner_camera": "Scanner · 相机",
    "scanner_pointcloud": "Scanner · 视场点云",
}
#: Compact captions for a panel's own toolbar.  Four feeds side by side leave
#: ~330 px per column: the full "Scanner · 视场点云" label plus the mode combo
#: and three verbs overflowed that and pushed the close button off the panel.
#: The dock header checkboxes keep the full names, and the caption carries the
#: full name as a tooltip, so nothing is lost.
_PREVIEW_SHORT_TITLES: Dict[str, str] = {
    "tracker_left": "左目",
    "tracker_right": "右目",
    "scanner_camera": "相机",
    "scanner_pointcloud": "视场点云",
}
#: Fallback 3D interaction area. A live workspace derives the real rectangle
#: from its computed geometry instead of a constant tuned for one monitor.
_SCENE_REGION = (0.0, 0.0, 850.0, 730.0)
#: Minimum body height the preview dock must leave for the 3D canvas. Below
#: this the canvas is no longer an interactive view, so the dock yields.
_MIN_SCENE_BODY_H = 240
#: A dock shorter than this cannot show a readable thumbnail; hide the strip
#: instead of painting a squashed sliver (the view tab can reopen a feed).
_MIN_PREVIEW_DOCK_H = 220
#: Tallest the feed dock may grow on its own (industrial 220-300 px drawer):
#: compact header band, unified panel title row, mono HUD strip and picture.
#: 260 clipped the two-line HUD of a live tracker feed by ~18 px -- the
#: measured panel chrome (see :meth:`_measure_dock_panel_chrome`) needs the
#: extra headroom, and the canvas still wins via ``max_dock_h``.
_MAX_PREVIEW_DOCK_H = 300
#: Height of the scene-tree panel's pinned header (title row, filter row,
#: import / reveal buttons, workpiece readout, separator), measured on the live
#: theme.  The scrolling tree body gets whatever the panel height leaves above
#: this; a negative fill height let the body grow past the panel and hid the
#: lower groups with no scrollbar at all.
_TREE_BODY_HEADER_H = 236
#: Draggable separators. They live in the item-spacing gaps, so the pure layout
#: function subtracts ``width + GAP`` for each visible separator.
_SPLITTER_W = studio_layout.SPLITTER_W
_SPLITTER_H = studio_layout.SPLITTER_H
#: Pointer travel (viewport px) below which a press+release is a click, not an
#: orbit. Small enough to feel like a click, large enough to survive a shaky
#: hand on a trackpad.
_CLICK_SLOP_PX = 6.0
#: Orbit distance limits when a double-click frames one object.
_MIN_FOCUS_DISTANCE_MM = 600.0
_MAX_FOCUS_DISTANCE_MM = 3200.0
#: Hit-test tolerance around the 3D image. The image widget is a few pixels
#: narrower than the panel the operator sees as "the viewport"; without this
#: margin a press right on the frame is silently ignored, which reads as a dead
#: canvas.
_SCENE_HIT_MARGIN = 8.0
#: Repaint floor while the camera is actively orbiting. Lower than the 30 fps
#: idle budget on purpose: a long drag issues a read-back on every paint, and
#: the measured failure mode is cumulative in the number of read-backs, not in
#: elapsed time. ~20 fps keeps the orbit smooth while stretching the time
#: before the driver's read-back starts returning damaged frames.
_ORBIT_MIN_REPAINT_S = 0.05
#: Floating windows drawn above the canvas. Their own title bar / controls own
#: the pointer while visible; the global scene handlers must not treat a drag
#: of one of these windows as an orbit just because the pointer stays inside
#: the canvas rectangle (the console is deliberately anchored over it; the
#: detached preview window is moved across it by its title bar).
_FLOATING_VIEW_TAGS = (
    "console_window", "help_window", "error_drawer", "preview_popout",
)
#: How far the orbit centre may wander from its home when panning. Bounded so
#: a long middle-drag cannot lose the workcell entirely; F8 brings it home.
#: The old 3200 mm limit was several times the workcell radius: a large pan
#: put every object behind the camera, which is one more way to get an empty
#: (and therefore "damaged"-looking) read-back.
_PAN_LIMIT_MM = 900.0
#: When the render-health watchdog has to recover a stuck camera, it pulls
#: the orbit target much closer to home than a normal pan allows.
_PAN_RECOVERY_RADIUS_MM = 300.0
#: Safety net for the vertical FOV -> world-units-per-pixel conversion used by
#: the pan. Only consulted when DPG cannot report the image widget's height.
_PAN_FALLBACK_HEIGHT = 900.0
#: Layer id -> scene-tree node that represents it. The tree is the single
#: selection model; a 3D pick resolves to one of these nodes.
_LAYER_NODE: Dict[str, str] = {
    layer: node_id
    for node_id, _label, layer in studio_state.SCENE_TREE
    if layer
}

#: Tagged widgets that must stretch with the control column.  The build sites
#: no longer hard-code their widths: ``_sync_panel_widths`` re-fits each one
#: from the live panel width on every re-flow, so widening the panel widens
#: the controls instead of leaving them hugging the left edge.
#:   field   = the form control column (label stays beside the widget)
#:   full    = the whole usable row (action buttons)
#:   half/third/quarter = equal split of one horizontal button row
_PANEL_STRETCH_TAGS: Dict[str, str] = {
    # 仿真 tab: transport row + timeline + speed/view
    "btn_sim_play": "third",
    "btn_sim_next": "third",
    "btn_sim_step": "third",
    "btn_sim_prev": "third",
    "btn_sim_step_back": "third",
    "btn_sim_stop": "third",
    "sim_timeline": "field",
    "combo_sim_speed": "half",
    "combo_sim_view": "half",
    # 规划 tab: plan transport row
    "btn_plan_play": "third",
    "btn_plan_prev": "third",
    "btn_plan_next": "third",
    # 视图 tab: feed-group row + full-row helpers
    "btn_views_tracker": "quarter",
    "btn_views_scanner": "quarter",
    "btn_views_all": "quarter",
    "btn_views_none": "quarter",
    "btn_arrange_previews": "full",
    # 取图 tab: result / error action rows
    "btn_capture_show": "quarter",
    "btn_capture_save": "quarter",
    "btn_capture_retry": "quarter",
    "btn_capture_reselect": "quarter",
    "btn_capture_log": "quarter",
    # 运动学 tab: solve action
    "btn_ik_solve": "full",
    "btn_capture_locate": "half",
    "btn_capture": "full",
    "joint_dock_stub": "full",
    # Capture result / failure cards span the column.
    "cap_result_card": "card",
    "cap_error_card": "card",
    # Always-visible pendant header: the three actions share what the title
    # and the axis count leave over, so 「收起」 can never be pushed off the edge.
    "btn_joint_home": "jbtn",
    "btn_joint_random": "jbtn",
    "btn_joint_dock_toggle": "jbtn",
}
#: Floating Tracker overlay bar over an enlarged stereo pair.  Wide enough for
#: a caption plus two switches at the 26 px font, tall enough to be a target.
_FREEZE_BAR_W = 520
_FREEZE_BAR_H = 56
#: Single shared matched-ID table for the enlarged Tracker pair.  Sits at the
#: bottom-left of the canvas, clear of the centred transport capsule. One copy
#: only: the two feeds report the same IDs, so repeating the row under each
#: half was noise (and the old text row was truncated at 100 chars).
_MATCHED_TABLE_W = 430
_MATCHED_TABLE_H = 196
_MATCHED_TABLE_MARGIN = 12
#: DPG's mouse-double-click handler is viewport-wide: two clicks on the same
#: overlay switch also count as a double-click.  A switch click marks this
#: window so the scene handler cannot mistake it for "leave enlarged view".
_FREEZE_BAR_CLICK_GUARD_S = 0.45
#: Page selector rows: tag -> (row index, weights of that row).  Every page
#: button stretches to an equal share of the row, so the selector always spans
#: the panel instead of hugging the left edge.
_TAB_SELECTOR_ROW_H = 34
#: Height the selector claims in the panel's vertical budget: two button rows
#: plus the item spacing between and around them.
_TAB_SELECTOR_H = 2 * _TAB_SELECTOR_ROW_H + 3 * 7
#: Scene-tree root id -> subsystem name the inspector reports as the node's
#: *type*.  One walk of ``SCENE_TREE`` resolves a node to the root block it
#: belongs to, so the panel answers "机械臂 / 检测场景 / 外部轴 / …" without a
#: second lookup table to keep in sync.
_SCENE_SUBSYSTEMS: Dict[str, str] = {
    "root_arm": "机械臂",
    "root_scene": "检测场景",
    "root_external": "外部轴",
    "root_sensors": "传感器",
    "root_path": "轨迹",
    "root_ref": "参考系",
}


def _scene_subsystem(node: str) -> str:
    """Subsystem name for a scene-tree node, or ``"—"`` when unselected."""
    current = "—"
    if not node:
        return current
    for item_id, _label, _layer in studio_state.SCENE_TREE:
        if item_id in _SCENE_SUBSYSTEMS:
            current = _SCENE_SUBSYSTEMS[item_id]
        elif item_id == str(node):
            return current
    return "—"
#: Width the persistent error chip reserves on the hint row. It has to fit a
#: headline plus a code ("未预期的内部错误 · CAPTURE-RENDER-UNKNOWN").
_ERROR_CHIP_W = 300
#: Horizontal item spacing of the live theme (mvStyleVar_ItemSpacing.x). The
#: status row is a single line, so its budget is arithmetic, not layout flow.
_ITEM_SPACING_X = 8
#: Bottom status bar capsules: (key, short label, reserved width).  Each one
#: owns a dot and a monospaced value so a state change repaints one capsule
#: instead of rewriting one long merged sentence.
_STATUS_CAPSULES = (
    ("plan", "规划", 112),
    ("coverage", "覆盖率", 96),
    ("fidelity", "档位", 72),
    ("station", "站点", 78),
    ("sync", "参数", 118),
    ("scan", "可扫面", 92),
)
#: Status capsule -> what the value means.  A three-character caption cannot
#: carry the semantics; the tooltip is where an operator who is new to the
#: shell learns which capsule answers which question.
_STATUS_CAPSULE_TIPS: Dict[str, str] = {
    "plan": "当前规划状态：未规划 / 规划中 / 已应用 / 被拒绝",
    "coverage": "最近一次已应用规划的全局覆盖率",
    "fidelity": "当前仿真保真度档位（低 / 中 / 高）",
    "station": "回放位置：当前测量站点 / 站点总数",
    "sync": "面板参数与已应用规划是否一致；不一致表示下一次规划才会生效",
    "scan": "工件表面可扫描面积占比（当前传感器与遮挡判据下）",
}
#: Below this client width the status row drops the long-form hint: the state
#: readout matters more than the hotkey crib, which the tooltips already carry.
_STATUS_ROW_COMPACT_W = 2200
#: First-frame height of the empty-state card.  A child window with ``height=0``
#: *fills* its parent in DearPyGui (it does not auto-fit), so the card carries a
#: real number and :meth:`_StudioWorkspace._sync_empty_state` replaces it with
#: the measured content height.
_EMPTY_CARD_H = 168
#: Characters that fit in that width at the default UI font. The *code* is
#: never truncated; the headline shortens instead.
_ERROR_CHIP_CHARS = 22
#: Feeds opened when the caller asks for none. The Tracker stereo pair is the
#: pose reference every other judgement depends on, and it is the pair an
#: operator checks first; the Scanner feeds are one click away in the view tab.
_DEFAULT_PREVIEW_GROUP: Tuple[str, ...] = ("tracker_left", "tracker_right")
#: How many structured failures the drawer keeps. Older ones are still in the
#: console log; the drawer is for "what just went wrong", not an archive.
_ERROR_RECORDS_MAX = 20


def _preview_window_at(x: float, y: float) -> Optional[str]:
    """Fallback hit test against the module-level preview origins."""
    width, height = _PREVIEW_WINDOW_SIZE
    for name, (left, top) in _PREVIEW_POSITIONS.items():
        if left <= x <= left + width and top <= y <= top + height:
            return name
    return None


def _scene_region_contains(x: float, y: float) -> bool:
    """Fallback test for the 3D interaction area."""
    left, top, right, bottom = _SCENE_REGION
    return left <= x <= right and top <= y <= bottom


def _pixel_from_rect(
    point: Tuple[float, float],
    origin: Tuple[float, float],
    size: Tuple[float, float],
    uv: Sequence[float],
    texture: Tuple[int, int],
) -> Optional[Tuple[float, float]]:
    """Viewport point -> render-buffer pixel, or ``None`` outside the image.

    The 3D canvas is a DPG image of the 1440x900 render, drawn *cover-fit*: the
    layout picks a uv sub-rectangle that crops the surplus axis instead of
    stretching (see :func:`sim.studio_layout.fit_uv`).  So the mapping is the
    widget-relative fraction pushed through that same uv window -- using the
    widget size alone would put the gizmo's hit zones off by the crop margin
    whenever the panel is not exactly 16:10.

    Pure maths, no DPG: the caller supplies the widget rectangle from
    ``get_item_rect_min`` / ``get_item_rect_size``, which is also why this can
    be tested headlessly.
    """
    width, height = float(size[0]), float(size[1])
    if width <= 1.0 or height <= 1.0:
        return None
    u = (float(point[0]) - float(origin[0])) / width
    v = (float(point[1]) - float(origin[1])) / height
    if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
        return None
    left, top, right, bottom = (float(value) for value in uv)
    return (
        (left + u * (right - left)) * float(texture[0]),
        (top + v * (bottom - top)) * float(texture[1]),
    )


#: Ordered CJK font fallback chain.  DearPyGui's default font has no Chinese
#: glyphs; without an explicit font the whole ribbon renders as tofu boxes.
_CJK_FONT_CANDIDATES = (
    "msyh.ttc",     # Microsoft YaHei (Windows 10/11)
    "msyhbd.ttc",   # Microsoft YaHei bold
    "simhei.ttf",   # SimHei
    "simsun.ttc",   # SimSun
    "Deng.ttf",     # DengXian
)


def _resolve_cjk_font() -> Optional[str]:
    """First existing CJK font from the fallback chain, or None if absent."""
    fonts_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for name in _CJK_FONT_CANDIDATES:
        candidate = fonts_dir / name
        if candidate.is_file():
            return str(candidate)
    return None


def _resolve_mono_font() -> Optional[str]:
    """A real monospace face for numeric fields, or ``None`` if absent.

    Numeric readouts are the one place where proportional digits make a form
    look ragged: "1.00" and "5.0" start at different x even when right-aligned.
    Consolas ships with Windows; a missing face degrades to the UI font rather
    than failing the workspace.
    """
    fonts_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for name in studio_ui.FONT_MONO:
        for candidate in (fonts_dir / f"{name}.ttf", fonts_dir / f"{name.replace(' ', '')}.ttf"):
            if candidate.is_file():
                return str(candidate)
    return None


def _preview_placeholder() -> np.ndarray:
    """A wordless camera outline + "等待接入" instead of a black rectangle.

    An unconnected feed is a normal state, not an error: a dark frame with a
    grey wireframe camera and a caption says so without implying a dead
    renderer.  Pure PIL, generated once at construction.
    """
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (_PREVIEW_W, _PREVIEW_H), tuple(_SCENE_BG_RGB))
    draw = ImageDraw.Draw(image, "RGBA")
    cx, cy = _PREVIEW_W // 2, _PREVIEW_H // 2 - 12
    muted = studio_ui.PALETTE["text_muted"]
    dim = studio_ui.PALETTE["text_dim"]
    draw.rounded_rectangle(
        [cx - 66, cy - 38, cx + 66, cy + 38], radius=8,
        outline=(*muted, 255), width=2,
    )
    draw.ellipse([cx - 26, cy - 26, cx + 26, cy + 26], outline=(*dim, 255), width=2)
    draw.polygon(
        [(cx + 24, cy - 12), (cx + 58, cy - 30), (cx + 58, cy + 30), (cx + 24, cy + 12)],
        outline=(*muted, 255),
    )
    path = _resolve_cjk_font()
    font = None
    if path:
        try:
            font = ImageFont.truetype(path, 18)
        except Exception:  # pragma: no cover - depends on host fonts
            font = None
    draw.text((cx - 36, cy + 66), "等待接入", fill=(*dim, 255), font=font)
    return np.asarray(image)


def studio_available() -> Tuple[bool, Optional[str]]:
    try:
        import dearpygui.dearpygui  # noqa: F401
        import open3d  # noqa: F401
    except Exception as exc:  # pragma: no cover - install dependent
        return False, f"Studio UI dependency unavailable: {exc}"
    return True, None


#: Scratch buffers for :func:`_texture_data`, keyed by ``(height, width)``.
#: Each entry is ``(uint8 RGBA staging, float32 RGBA texture)``.
_TEXTURE_SCRATCH: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}


def _texture_data(rgb: np.ndarray) -> np.ndarray:
    """Converts an RGB uint8 image into a flattened RGBA float texture.

    DearPyGui 2.3's dynamic textures only accept ``mvFormat_Float_rgba``, so
    every canvas paint really does need a 20 MB float RGBA buffer at
    1440x900 -- the conversion cannot be skipped. What *can* be skipped is
    allocating it: the old version built two fresh arrays per frame
    (``np.ones`` plus the ``astype`` temporary) and paid 14 ms; staging into
    a reused uint8 buffer and letting numpy cast the whole block in one pass
    costs 6 ms, which is most of the difference between a 19 fps and a 30 fps
    orbit on the reference machine. DPG copies the data into the texture on
    ``set_value``, so the returned buffer is deliberately shared: it is valid
    until the next call, and callers never hold on to it.
    """
    array = np.asarray(rgb, dtype=np.uint8)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    height, width = array.shape[:2]
    scratch = _TEXTURE_SCRATCH.get((height, width))
    if scratch is None:
        if len(_TEXTURE_SCRATCH) >= 4:
            # Several resolutions are in play (canvas, four previews). Keep the
            # table bounded so a resize storm cannot hold buffers forever.
            _TEXTURE_SCRATCH.clear()
        staging = np.empty((height, width, 4), dtype=np.uint8)
        staging[:, :, 3] = 255
        texture = np.empty((height, width, 4), dtype=np.float32)
        texture[:, :, 3] = 1.0
        scratch = (staging, texture)
        _TEXTURE_SCRATCH[(height, width)] = scratch
    staging, texture = scratch
    staging[:, :, :3] = array[:, :, :3]
    np.copyto(texture, staging, casting="unsafe")
    # 255 * (1/255) is exact in float32 for every byte except that alpha can
    # land one ulp low; it is re-pinned so the next frame starts from opaque.
    np.multiply(texture, np.float32(1.0 / 255.0), out=texture)
    texture[:, :, 3] = 1.0
    return texture.reshape(-1)


def _size_of(value: Any) -> int:
    """``len`` that treats ``None`` and bare scalars as "absent".

    The payload mixes lists with numpy arrays (a CAD import replaces the
    frozen box), and ``x or []`` on an array raises "truth value is ambiguous",
    which would take the whole score pass down instead of reporting one row.
    """
    if value is None:
        return 0
    try:
        return int(len(value))
    except TypeError:
        return 1


def _small_texture(rgb: np.ndarray) -> np.ndarray:
    """Same float-RGBA contract as :func:`_texture_data`, for tiny images.
    A 224x70 strip is 250 kB, so it is cheaper to allocate than to grow the
    scratch table by a fifth resolution -- ``_texture_data`` clears its cache
    when it fills up, and evicting the 20 MB canvas staging buffer to upload a
    thumbnail would show up as a stutter on the very next paint.
    """
    array = np.asarray(rgb, dtype=np.uint8)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    height, width = array.shape[:2]
    texture = np.empty((height, width, 4), dtype=np.float32)
    np.divide(array[:, :, :3].astype(np.float32), 255.0, out=texture[:, :, :3])
    texture[:, :, 3] = 1.0
    return texture.reshape(-1)


def _grid_lineset(o3d: Any, half: float = 1600.0, step: float = 200.0) -> Any:
    """Builds a receding, low-contrast XY grid.

    Open3D's built-in ``show_ground_plane`` draws a dense high-frequency grid
    that aliases into strong moiré bands at oblique camera angles.  A coarse
    fixed-spacing line set keeps the spatial reference without the shimmer.

    Two refinements over a uniform grey lattice, both aimed at the "grid is the
    loudest thing on screen" problem: the lines fade towards the edge of the
    plane (so the eye follows the workcell, not the fence), and the two through
    the origin are a single step lighter than the rest.  Both are per-vertex
    colours on the same line set -- no extra draw call.
    """
    coords = np.arange(-half, half + step, step, dtype=float)
    points: List[List[float]] = []
    lines: List[List[int]] = []
    axis: List[bool] = []
    for value in coords:
        points.append([value, -half, 0.0]); points.append([value, half, 0.0])
        lines.append([len(points) - 2, len(points) - 1])
        axis.append(abs(float(value)) < 1e-6)
        points.append([-half, value, 0.0]); points.append([half, value, 0.0])
        lines.append([len(points) - 2, len(points) - 1])
        axis.append(abs(float(value)) < 1e-6)
    grid = o3d.geometry.LineSet()
    positions = np.asarray(points, dtype=float)
    grid.points = o3d.utility.Vector3dVector(positions)
    grid.lines = o3d.utility.Vector2iVector(np.asarray(lines, dtype=int))
    # Distance from the plane centre, normalised: 0 at the origin, 1 at the rim.
    radial = np.linalg.norm(positions[:, :2], axis=1) / float(max(1.0, half))
    # Keep the far rim clearly above the background.  The old 0.22 floor
    # multiplied an already-too-dark base colour down to ~(2,2,3), which read
    # as pure black -- the "ground disappeared" symptom.  A 0.55 floor still
    # fades towards the edge but stays visible.
    fade = np.clip(1.10 - 0.75 * radial, 0.55, 1.0)
    base = np.asarray(studio_ui.PALETTE["grid"], dtype=float) / 255.0
    axis_rgb = np.asarray(studio_ui.PALETTE["grid_axis"], dtype=float) / 255.0
    # LineSet.colors is **per line**, not per vertex.  The earlier code gave
    # it one colour per endpoint; Open3D then discarded the array and drew the
    # default light grey, which is why darkening PALETTE["grid"] changed
    # nothing on screen.  One averaged sample per line makes both the colour
    # and the radial fade actually reach the shader.
    colours = np.empty((len(lines), 3), dtype=float)
    for line_index, (start, end) in enumerate(lines):
        tint = axis_rgb if axis[line_index] else base
        colours[line_index] = tint * (0.5 * (fade[start] + fade[end]))
    grid.colors = o3d.utility.Vector3dVector(colours)
    return grid


def _wrap_angle(angle: float) -> float:
    """Fold an accumulated orbit angle back into ``(-pi, pi]``.

    A long left-drag used to add to ``_yaw`` forever.  Besides losing float
    precision after a few thousand radians, an unbounded angle made the same
    view produce different camera matrices on different runs.  Wrapping keeps
    the representation canonical without changing the picture.
    """
    try:
        value = float(angle)
    except Exception:  # pragma: no cover - defensive
        return -0.85
    if not math.isfinite(value):
        return -0.85
    return float(math.remainder(value, 2.0 * math.pi))


#: Edges of an axis-aligned box, indexed by ``(x, y, z)`` corner order
#: ``(low/high)`` loops -- see :meth:`_StudioWorkspace._navigation_frame`.
_BOX_EDGES = (
    (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
    (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
)


def _navigation_colour(name: Any) -> Tuple[int, int, int]:
    """Wireframe tint for one scene prop, by name (no GPU state involved)."""
    text = str(name).lower()
    if "workpiece" in text or "part" in text:
        return (96, 214, 236)
    if "tracker" in text:
        return (126, 196, 255)
    if "scanner" in text or "fov" in text:
        return (240, 188, 92)
    if any(key in text for key in ("arm", "link", "urdf", "skeleton")):
        return (238, 150, 92)
    if any(key in text for key in ("grid", "traj", "path")):
        return (104, 190, 140)
    return (130, 150, 176)


def _scene_view_direction(yaw: float, pitch: float) -> np.ndarray:
    """Unit vector from the orbit centre towards the eye (world Z-up)."""
    return np.array(
        [
            math.cos(float(yaw)) * math.cos(float(pitch)),
            math.sin(float(yaw)) * math.cos(float(pitch)),
            math.sin(float(pitch)),
        ],
        dtype=float,
    )


def _scene_camera_up(yaw: float, pitch: float) -> np.ndarray:
    """Continuous, non-collinear ``up`` for the offscreen orbit camera.

    The old implementation switched ``up`` between world-Z and world-Y at a
    pitch threshold. The threshold is a hard binary decision, so dragging the
    mouse across it changed the camera roll in a single frame -- a visible
    jump. A linear Z->Y blend is no better: for some yaw/pitch the blended
    vector points *towards* the view axis and makes the lookAt basis worse.

    Here ``up`` is the Gram-Schmidt projection of world-Z onto the plane
    perpendicular to the view axis, i.e. ``normalize(Z - (Z·d) d)``. Within
    the reachable pitch range (``|pitch| <= 1.4 < pi/2``) this is a smooth
    function of yaw and pitch: the projection length is ``cos(pitch) >= 0.17``,
    so it never approaches zero and ``dot(view, up)`` is exactly 0 by
    construction. No threshold, no blend, no discontinuity, no renderer
    rebuild -- the renderer and its scene are untouched by camera motion.

    A world-Y fallback remains for defensive use if a caller ever supplies a
    view axis aligned with world-Z (outside the reachable pitch range).
    """
    direction = _scene_view_direction(yaw, pitch)
    ref = np.array([0.0, 0.0, 1.0])
    up = ref - float(ref @ direction) * direction
    length = float(np.linalg.norm(up))
    if length < 1e-6:
        ref = np.array([0.0, 1.0, 0.0])
        up = ref - float(ref @ direction) * direction
        length = float(np.linalg.norm(up))
    if length < 1e-6:  # pragma: no cover - unreachable within the pitch clamp
        return np.array([0.0, 1.0, 0.0])
    return up / length


def _geometry_is_empty(geometry: Any) -> bool:
    """True when the geometry has nothing Filament can put in an AABB.

    A layer with no payload is a normal state, not an error: the no-URDF arm
    skeleton exists before any link frame does (its points all sit at the
    origin), the marker layer is empty on a cell without cage data, and a
    trajectory is empty before the first plan.  Handing one to Filament trips a
    build-time precondition -- ``AABB can't be empty`` aborts the process, which
    is how ``--studio`` without ``--urdf`` died a second after the window
    appeared.  Skipping it is also what the picker wants: an empty box would
    swallow clicks on nothing.

    Module-level rather than a method: ``_add_material`` also runs on the bare
    workspaces the tests build with ``object.__new__``, where an attribute lookup
    would miss it.
    """
    counts = []
    for attribute in ("points", "vertices", "lines", "triangles"):
        values = getattr(geometry, attribute, None)
        if values is None:
            continue
        try:
            counts.append(len(values))
        except TypeError:  # pragma: no cover - exotic buffer types
            return False
    if counts and all(count == 0 for count in counts):
        return True
    bounds = getattr(geometry, "get_axis_aligned_bounding_box", None)
    if not callable(bounds):
        return False
    try:
        box = bounds()
        low = np.asarray(box.get_min_bound(), dtype=float).reshape(-1)
        high = np.asarray(box.get_max_bound(), dtype=float).reshape(-1)
    except Exception:  # pragma: no cover - geometry without a bound
        return False
    if not (np.isfinite(low).all() and np.isfinite(high).all()):
        return True
    return bool(np.all(np.abs(high - low) <= 1e-9))


#: Provisional height of a section card before its content has been measured.
_SECTION_CARD_FIRST_H = 96
#: Vertical padding a card adds around its measured body (2 x window padding,
#: plus the 1 px border on each side).
_SECTION_CARD_PAD_H = 2 * 8 + 4


class _PageContext:
    """Context manager for one right-panel page (a plain group, not a tab).

    The native DearPyGui tab bar cannot hold seven labels in a 440 px column:
    it falls back to scroll arrows and truncates the labels.  Pages are plain
    groups switched by the two-row coloured selector, so every page label is
    always visible.  Entering a page also publishes its identity so the
    sections built inside pick up the page hue.
    """

    def __init__(self, workspace: Any, label: str, inner: Any) -> None:
        self._workspace = workspace
        self._label = label
        self._inner = inner

    def __enter__(self) -> Any:
        self._workspace._current_tab = self._label
        enter = getattr(self._inner, "__enter__", None)
        return enter() if enter is not None else self._inner

    def __exit__(self, *exc: Any) -> Any:
        leave = getattr(self._inner, "__exit__", None)
        result = leave(*exc) if leave is not None else False
        self._workspace._current_tab = ""
        return result


class _SectionCard:
    """A collapsing header whose body is a tinted, bordered card.

    The header carries the page hue; the body sits on a slightly lighter,
    hue-tinted surface with a hairline border, so a panel of several sections
    reads as separate modules instead of one wall of rows.  When the host DPG
    (or a test double) has no ``child_window`` the body is simply the header's
    own content area, exactly as before.
    """

    def __init__(self, workspace: Any, header: Any, tag: str, key: str) -> None:
        self._workspace = workspace
        self._header = header
        self._tag = tag
        self._key = key
        self._card: Any = None
        self._body: Any = None

    def __enter__(self) -> Any:
        enter = getattr(self._header, "__enter__", None)
        value = enter() if enter is not None else self._header
        dpg = self._workspace.dpg
        maker = getattr(dpg, "child_window", None)
        group = getattr(dpg, "group", None)
        if maker is not None and group is not None:
            try:
                # DearPyGui's ``autosize_y`` makes a child *fill* its parent
                # instead of fitting its content, so the card gets a provisional
                # height and ``_fit_section_cards`` resizes it to the measured
                # height of ``<tag>_body`` every frame.
                self._card = maker(
                    tag=f"{self._tag}_card",
                    width=0,
                    height=_SECTION_CARD_FIRST_H,
                    border=True,
                    no_scrollbar=True,
                )
                self._card.__enter__()
                self._workspace._apply_item_theme(
                    f"{self._tag}_card", f"studio_theme_card_{self._key}"
                )
                self._body = group(tag=f"{self._tag}_body")
                self._body.__enter__()
                cards = self._workspace.__dict__.setdefault("_section_cards", [])
                cards.append((f"{self._tag}_card", f"{self._tag}_body"))
            except Exception:  # pragma: no cover - depends on DPG build
                self._card = None
                self._body = None
        return value

    def __exit__(self, *exc: Any) -> Any:
        for part in (self._body, self._card):
            if part is None:
                continue
            try:
                part.__exit__(*exc)
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        leave = getattr(self._header, "__exit__", None)
        return leave(*exc) if leave is not None else False


class _StudioWorkspace(studio_view.StudioViewMixin):
    #: Pages are plain groups (not tab items) once ``_init_paged_tabs`` ran.
    _paged_tabs = False
    #: Label of the page being built (read by ``_section`` for its hue).
    _current_tab = ""
    #: Page tag currently shown (paged mode only).
    _active_page_tag = "tab_planning"
    #: Last wrap width pushed to the panel's text rows.
    _wrap_synced = 0
    def __init__(
        self,
        payload: Mapping[str, Any],
        on_replan: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]],
        urdf_path: str,
        initial_views: Sequence[str] = (),
        view_model: Optional[Any] = None,
    ) -> None:
        import dearpygui.dearpygui as dpg
        import open3d as o3d
        import open3d.visualization.rendering as rendering

        self.dpg = dpg
        self.o3d = o3d
        self.rendering = rendering
        # ``--views`` with no value used to mean "no preview at all", leaving a
        # four-feed-width band of empty dock below the canvas. The task default
        # is the Tracker stereo pair; 收起全部 still gives a clean canvas.
        initial_views = tuple(initial_views) or _DEFAULT_PREVIEW_GROUP
        self.payload = dict(payload)
        self.on_replan = on_replan
        self._replans = 0
        # The view model owns plan/gate/playback state; the workspace only
        # renders it. Seeded from the payload below so the banner tells the
        # truth about the plan already on screen.
        self._init_view_model(view_model)
        self._urdf: Optional[urdf_visual.UrdfRobotVisual] = None
        self._robot_kin: Optional[robot_kinematics.RobotKinematics] = None
        self._yaw = -0.85
        self._pitch = 0.42
        self._distance = 2250.0
        self._playing = False
        self._last_playback_tick = 0.0
        self._kin_demo = False
        self._last_kin_demo_tick = 0.0
        self._scene_dirty = False          # 3D GPU re-render deferred to pump()
        self._previews_dirty = False       # camera previews also run in pump()
        # Canvas quality tier. The offscreen renderer keeps its 1440x900 target
        # for the whole session (destroying it aborts Filament), but the *paint*
        # that reaches the screen does not have to be uploaded at that size:
        # DPG 2.3 only accepts float RGBA textures, and pushing 20.7 MB through
        # ``set_value`` measures 12.7 ms per frame -- as expensive as the GPU
        # read-back itself. While the camera is moving, a box-filtered half-size
        # copy is uploaded instead (3.5 ms) and stretched by the image widget;
        # the last frame after the drag is repainted at full size.
        self._canvas_scale = 1.0
        self._canvas_texture = "studio_scene_tex"
        self._canvas_fast = False
        self._interact_until = 0.0          # wall clock the fast tier expires at
        #: Wall clock until which a teach drag owns the frame budget. The
        #: canvas must paint every frame; the sensor previews (one full-scene
        #: GPU render + resize + lens effects each) wait for the release.
        self._pose_drag_until = 0.0
        #: Last time a sensor feed was repainted, for the motion cadence.
        self._last_preview_paint = 0.0
        #: Finished canvas picture waiting for a tick that does no read-back
        #: (see :meth:`_present_canvas`). ``None`` when nothing is queued.
        self._pending_upload: Optional[np.ndarray] = None
        #: Preview names whose pixels are ready but whose DPG texture upload
        #: must wait for a tick that performs no GPU read-back. A sensor feed
        #: calls ``render_to_image`` *and* ``set_value(tex_*)`` in the same
        #: method; performing both in one DPG frame is what damages Filament's
        #: read-back (measured: 65/140 torn frames; 0/140 when the two are
        #: split across frames). See :meth:`_flush_pending_uploads`.
        self._pending_preview_paints: List[str] = []
        #: Number of ``render_to_image`` calls already made on the current
        #: pump tick. Filament's read-back tolerates exactly ONE per DPG frame;
        #: a second one in the same frame tears 32% of reads, a third 55%
        #: (measured on this machine, 100 frames per level). Every GPU read
        #: entry point claims a slot from this budget; exhausted callers leave
        #: their work queued for the next tick instead of reading anyway.
        self._gpu_reads_this_tick: Optional[int] = None
        self._paint_ms = 0.0                # smoothed cost of one canvas paint
        self._turntable_geometry_stale = False  # overlay probes need the new angle
        # --- replan: worker thread + busy/progress state ----------------------
        #: A plan takes seconds; running it in the button callback froze the
        #: whole window with no evidence that anything was happening. The call
        #: goes to a one-worker pool and the pump collects the result.
        self._replan_future: Optional[Any] = None
        self._replan_executor: Optional[Any] = None
        self._plan_busy_since = 0.0
        self._plan_done_until = 0.0
        #: True when a planning parameter changed after the last applied plan.
        #: The status bar turns amber until the next successful plan.
        self._params_dirty = False
        self._pending_part_path: Optional[str] = None
        #: Pending import of a portable plan bundle (dialog callback -> pump).
        self._pending_plan_import: Optional[str] = None
        #: Last exported bundle and rendered video, surfaced in the status hint.
        self._last_plan_export: Optional[str] = None
        self._last_plan_video: Optional[str] = None
        self._imported_plan_digest: str = ""
        # OS file drops are recorded by the Win32 WndProc and drained in pump(),
        # never handled inline: the B-rep triangulation / GPU upload belongs to
        # the render thread, exactly like the file dialog callback.
        self._pending_drops: List[str] = []
        self._file_drop: Optional[file_drop.WinFileDrop] = None
        self._imported_mesh: Optional[Any] = None
        self._imported_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._imported_geometry: Optional[Dict[str, Any]] = None  # vertices/triangles for previews
        #: Absolute workpiece translation (mm) applied when the part was loaded.
        self._part_translation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._scene_signature_cache: Optional[Tuple[Any, ...]] = None
        self._joint_slider_rows = 0   # requested teach-pendant slider count
        self._joint_slider_rows_built = -1  # rows currently built in DPG
        #: True while the always-visible teach pendant band is expanded.  The
        #: band sits outside the tab bar and its scroll area (see
        #: :meth:`_build_joint_dock`), so this flag only changes how much of the
        #: panel it claims -- the tab content gets the difference back.
        self._joint_dock_open = True
        self._last_good_scene: Optional[np.ndarray] = None
        #: True while the canvas is showing :meth:`_placeholder_frame` because
        #: no complete read-back exists yet.  The gizmo is skipped then: its
        #: handles are projected for a scene that is not in the picture.
        self._frame_placeholder = False
        #: True only when the image returned by :meth:`_safe_render` was
        #: rendered from the current scene/camera state.  A damaged read-back
        #: deliberately falls back to ``_last_good_scene``; that image belongs
        #: to the previous camera/pose, so compositing the current gizmo onto it
        #: would make the coordinate frame move before the arm and scene.
        self._frame_current = False
        self._renderer_rebuilds = 0
        # --- pose-only updates -------------------------------------------------
        # The arm links and the scanner props are uploaded once and then moved
        # with ``set_geometry_transform`` instead of being rebuilt. ``_pose_*``
        # holds the transform table captured when the scene was populated; a
        # pose change is a matrix per object, not a new tessellation.
        self._pose_bindings: List[Tuple[str, int]] = []
        self._pose_ref_frames: Optional[List[np.ndarray]] = None
        self._pose_ref_inverse: Optional[List[np.ndarray]] = None
        self._pose_moved = 0
        self._render_retries = 0
        #: Paints, damaged reads, and paints that had to keep the previous
        #: frame.  Surfaced in the diagnostic tab and the snapshot payload:
        #: the damage rate is a property of the driver, so the operator needs
        #: to be able to see it rather than guess.
        self._render_paints = 0
        self._render_damaged = 0
        self._render_stale = 0
        self._damage_streak = 0
        self._center = _CENTER.copy()
        #: Orbit target the F8 reset returns to. Re-seeded whenever a focus or
        #: an imported part deliberately re-centres the view, so reset never
        #: yanks the camera back to an unrelated default.
        self._center_home = _CENTER.copy()
        self._drag_mouse: Optional[Tuple[float, float]] = None
        # --- deferred camera navigation -------------------------------------
        # DPG 2.3.1 fires mouse_down on *every* frame a button is held, while
        # mouse_drag only starts after ImGui's 10 px threshold. A short probe
        # drag used to produce exactly one drag callback, and that callback
        # only anchored the pointer -- the camera never moved, which reads as
        # "rotation/pan/zoom is dead". The press edge now anchors immediately
        # and each move/held frame feeds pump(), so any pointer delta is used.
        self._mouse_left_down = False
        self._mouse_middle_down = False
        self._mouse_move_pending = False
        self._mouse_held_pending = False
        self._drag_anchor_pending = False
        #: A gesture that began inside the 3D canvas keeps owning the pointer
        # until release, even if it strays a few pixels past the frame.
        self._camera_drag_active = False
        self._camera_pan_mode = False
        #: A press on a floating window's title bar belongs to that window for
        #: the whole gesture, even if the pointer later leaves its rectangle.
        self._ui_gesture = False
        #: Physical button state sampled in pump(). ImGui dispatches the global
        # release handler only while the pointer stays inside the viewport, so
        # a separator/gizmo grab that ends outside can leave the gesture flags
        # set forever. The real button edges are the authority used to heal
        # them (and to anchor a new gesture) instead of trusting callbacks.
        self._physical_left_down = False
        self._physical_middle_down = False
        # User-resized panel splits. They are desired widths, not raw DPG item
        # sizes: the pure layout function clamps them against the live client
        # on every re-flow, so shrinking the window never hides a control.
        self._split_overrides: Dict[str, int] = {}
        self._dock_height_override: Optional[int] = None
        self._splitter_press_pending = False
        self._splitter_drag: Optional[Dict[str, Any]] = None
        self._splitter_hot: Optional[str] = None
        self.view_windows: Dict[str, bool] = {}
        #: Which feed panels are currently materialised in the dock.  Kept
        #: apart from ``view_windows`` (the intent) so a re-flow never re-shows
        #: a panel the operator unchecked.
        self.view_tabs_shown: Dict[str, bool] = {}
        #: Primary (most recently opened) feed.  The dock can show any
        #: combination side by side; this is the anchor used by focus and the
        #: diagnostics readout, not an "only visible" selector.
        self._preview_tab: Optional[str] = None
        #: Scene-tree groups the operator has collapsed (chevron toggles).
        self._tree_collapsed_groups: set = set()
        #: Selected row of the expandable "轨迹点" branch in the object tree.
        self._tp_selected: Optional[int] = None
        self._tp_expanded = True
        #: Right-click menu state for trajectory points: the callback only
        #: records the target index; ``_pump_trajectory_menu`` moves the popup
        #: to the pointer and shows it (DPG has no open_popup helper).
        self._tp_menu_index: Optional[int] = None
        self._tp_menu_request = False
        #: Index currently loaded into the "编辑位置" window (None = closed).
        self._tp_edit_index: Optional[int] = None
        #: Per-row item handler registries (deleted and rebuilt with the rows).
        self._tp_registries: List[Any] = []
        self._tp_rows = 0
        self._tp_row_labels: List[str] = []
        #: Width available to tree row names; kept so the point rows built
        #: after a replan line up with the static rows.
        self._tree_name_width = studio_ui.tree_name_width(
            340 - 2 * studio_layout.WINDOW_PAD
        )
        self.texture_tags: Dict[str, str] = {}
        self.frames: Dict[str, camera_sim.ViewFrame] = {}
        self.detections: Dict[str, Any] = {}
        self._drag_pos: Optional[Tuple[float, float]] = None
        #: World-space AABB of every prop added to the Open3D scene. The 3D
        #: picker projects these boxes; it deliberately does *not* re-render an
        #: ID buffer, so a click costs no GPU read-back.
        self._prop_boxes: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        #: Viewport point where the current button press started. A release
        #: within a few pixels of it is a click (selection); anything further
        #: is an orbit/pan drag.
        self._press_pos: Optional[Tuple[float, float]] = None
        self._pick_pending = False
        #: Console window state: visible flag plus the paint cursor into
        #: ``studio_log.LOG`` (seq of the last rendered entry, and the buffer
        #: revision that produced it).
        self._console_visible = False
        self._console_seq = -1
        self._console_revision = -1
        self._console_rows = 0
        self._console_tick = 0.0
        # --- tool-frame gizmo --------------------------------------------------
        # One drag owns the manipulator for its whole lifetime: the grab frame,
        # the axis and the pixel where the grab started. Storing the *start*
        # pixel (not the previous one) is what makes the drag absolute -- a
        # dropped frame can never accumulate into a drift.
        self._gizmo_drag: Optional[Dict[str, Any]] = None
        #: Gizmo geometry from the last *complete* read-back. A damaged read
        #: keeps the previous picture on the canvas; the manipulator must be
        #: drawn for that picture's pose, or it detaches from the arm (and the
        #: old code simply skipped it, so it disappeared every other frame).
        self._gizmo_last_frame: Optional[np.ndarray] = None
        self._gizmo_last_camera: Optional[Any] = None
        #: Fixture props whose transform is driven by a pose delta instead of
        #: by re-tessellating them. Tracker props (including the frusta) and
        #: the workpiece/imported part; the coverage mesh is already baked.
        self._tracker_prop_names: List[str] = []
        self._workpiece_prop_names: List[str] = []
        #: Right-click is a DPG callback: it only records "a menu was asked
        #: for"; pump() owns the pointer query and the popup widget.
        self._context_menu_request = False
        self._context_target: str = ""
        self._traj_player: Optional[trajectory_model.TrajectoryPlayer] = None
        self._traj_last_tick = 0.0
        # --- pose/trajectory capture workflow ---------------------------------
        # A captured result is a frozen artefact: moving the arm afterwards
        # must not silently change what the operator is about to export. The
        # selection is mirrored in the tab; the render itself is pumped.
        self._capture_selection = capture_workflow.CaptureSelection()
        self._capture_result: Optional[Dict[str, Any]] = None
        self._capture_view_active = False
        #: One frozen image on the main canvas, from a focused preview feed.
        self._canvas_freeze: Optional[Dict[str, Any]] = None
        self._preview_focus: Optional[str] = None
        #: Feeds currently shown in the detached preview window, in click
        #: order.  The window has its own lifetime; the dock feeds stay open
        #: so they keep producing frames and can be toggled back out.
        self._popout_views: List[str] = []
        self._popout_open: bool = False
        self._popout_sig: Optional[Tuple[str, ...]] = None
        #: Active left-drag pan inside a popped cell (separate from window move).
        self._popout_pan: Optional[Dict[str, Any]] = None
        self._popout_cell_w: int = 0
        self._capture_tool_override: Optional[np.ndarray] = None
        self._capture_frames_override: Optional[List[Any]] = None
        self._capture_group_items: Tuple[str, ...] = ()
        self._capture_point_items: Tuple[str, ...] = ()
        self._capture_station_items: Tuple[str, ...] = ()
        # Last structured failure of the capture wizard, rendered as a card
        # inside the tab instead of a one-line hint that the next action
        # overwrites (audit UI-006/UI-008).
        self._capture_error: Optional[studio_errors.UiError] = None
        self._capture_located_at: str = ""
        #: Recent structured errors, newest last: ``(UiError, traceback, retry)``.
        self._error_records: List[Tuple[studio_errors.UiError, str, Any]] = []
        self._last_error: Optional[studio_errors.UiError] = None
        self._error_revision = 0
        self._error_drawer_visible = False
        self._error_drawer_revision = -1
        self._error_drawer_tick = 0.0
        # Per-preview view transform lives in the workspace, never in
        # StudioState, so the CLI/JSON payload stays byte-for-byte unchanged.
        self._preview_transform: Dict[str, Dict[str, float]] = {
            name: {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
            for name in studio_state.VIEW_NAMES
        }
        self._wheel_request = 0.0  # deferred wheel delta, resolved in pump()
        # Enlarged Tracker pair zoom.  The two feeds share *one* zoom/pan
        # because they are one composited raster, so left/right can never
        # drift apart.  Reset on every focus; never enters StudioState.
        self._pair_zoom = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
        self._pair_layout: Dict[str, Any] = {}
        self._pair_fit: Dict[str, float] = {}
        # --- adaptive layout ------------------------------------------------
        # ``_geo`` is the column split of the current client area; ``_plan`` is
        # the viewport/preview-wall decision taken at start-up. Both are
        # recomputed in pump() after a window resize, never inside a DPG
        # callback. ``_preview_origins`` is authoritative for mouse routing and
        # is refreshed whenever the windows are (re)arranged.
        self._geo: Optional[studio_layout.StudioGeometry] = None
        self._plan: Optional[studio_layout.ViewportPlan] = None
        self._preview_origins: Dict[str, Tuple[float, float]] = {
            name: (float(pos[0]), float(pos[1]))
            for name, pos in _PREVIEW_POSITIONS.items()
        }
        # Docked preview geometry (refined by ``_arrange_previews`` from the
        # live client width). Zero means "not laid out yet", so callers fall
        # back to the source-texture size.
        self._preview_dock_h = 0
        self._preview_cell_w = 0
        self._preview_image_w = 0
        self._preview_image_h = 0
        self._preview_panel_w = 0
        self._layout_dirty = False   # a resize landed; re-flow on the next pump
        self._last_layout_tick = 0.0
        self._layout_settle_frames = 0
        self._last_chrome_check = 0.0
        #: What the last applied layout charged for the dock chrome / action
        #: bar; ``_pump_chrome_drift`` re-flows when live measurement drifts.
        self._dock_panel_chrome_used = None
        self._action_bar_chrome_used = None
        #: Control widgets that must stretch with the panel column.  Every
        #: form field / switch was sized once at build time from
        #: ``_row_widths()``, so widening the panel left them hugging the
        #: left edge.  ``_sync_panel_widths`` re-fits them on every re-flow.
        self._panel_stretch: List[Tuple[Any, str]] = []
        #: Narrow layouts collapse the scene tree / control panel. ``"auto"``
        #: keeps the default set for the width; ``"tree"`` / ``"panel"`` pins
        #: one side column open via the toolbar toggle.
        self._side_pref = "auto"
        self._docked = True          # previews are a dock inside the workspace
        # Keyboard shortcuts are queued here and dispatched from pump(): a key
        # handler must not open dialogs or re-plan on DPG's callback thread.
        self._pending_keys: List[str] = []
        # Deferred widget-reading commands. A DPG callback must not query other
        # widgets: the queue is drained inside pump() on the render thread.
        self._pending_commands: List[str] = []
        self._help_open = False
        self._status_hint = "就绪"
        # --- live scan-coverage overlay (T19) -------------------------------
        # The mask is recomputed on the render thread from the *current* tool
        # frame; ``_scan_last_pose`` memoises it so a joint drag does not pay
        # the evaluation cost on every frame, and ``_scan_refined_pose``
        # remembers which pose already got the (slow) exact-occlusion pass.
        self._scan = scan_coverage.ScanOverlay(
            str(self.payload.get("sensors_json") or ""),
            str(self.payload.get("fidelity_json") or ""),
            str(self.payload.get("fidelity_level") or "mid"),
        )
        self._scan_mesh: Any = None
        self._scan_mesh_key: Tuple[int, int] = (0, 0)
        self._scan_result: Optional[scan_coverage.ScanResult] = None
        self._scan_last_tick = 0.0
        self._scan_last_pose: Optional[Tuple[float, ...]] = None
        self._scan_refined_pose: Optional[Tuple[float, ...]] = None
        #: Last reason the overlay could not run; logged once so a headless run
        #: says *why* the highlight never appeared instead of silently skipping.
        self._scan_last_detail = ""
        #: Dedupe key of the last scene-rebuild failure, so a broken builder
        #: reports once instead of once per rendered frame.
        self._scene_error_key: Optional[Tuple[str, str]] = None

        stations = len(self.payload.get("station_link_frames") or [])
        # Seed the editable parameters from what the first plan actually ran with.
        # Hard-coded defaults here (1.0 / 5.0 / 4) made the panel disagree with
        # the payload: the operator saw "目标覆盖率 1.00 ... 已同步" after running
        # with `--target-coverage 0.85`, and the first F5 sent 1.0 back to the
        # planner, silently replacing the real threshold.
        initial = dict(self.payload.get("parameters") or {})
        self.state = studio_state.StudioState(
            fidelity=str(self.payload.get("fidelity_level") or "mid"),
            sensor=str(
                initial.get("sensor")
                or self.payload.get("sensor")
                or studio_state.SENSOR_TYPES[0]
            ),
            target_coverage=float(initial.get("target_coverage", 1.0)),
            safety_margin_mm=float(initial.get("safety_margin_mm", 5.0)),
            tracker_n_min=int(initial.get("tracker_n_min", 4)),
            occlusion=bool(initial.get("occlusion", True)),
            station_count=stations,
            station_index=0 if stations else -1,
            urdf_path=urdf_path,
            joint_limits=[
                (float(pair[0]), float(pair[1]))
                for pair in (initial.get("joint_limits") or [])
                if isinstance(pair, (list, tuple)) and len(pair) == 2
            ] or [(-math.pi, math.pi)] * 6,
        )
        # Optional initial joint vector (degrees) for kiosk/automated runs.
        # Go through the same clamped action as a slider drag: an out-of-range
        # kiosk pose must not bypass the limits and self-collide.
        joint_env = os.environ.get("INSPECT_STUDIO_Q", "").strip()
        if joint_env:
            try:
                values = [math.radians(float(part)) for part in joint_env.split(",")]
                if len(values) == len(self.state.joint_angles):
                    # The UI does not exist yet in __init__: clamp through the
                    # state action directly, without the pump-side repaint.
                    studio_state.apply_action(
                        self.state, {"kind": "joint_vector", "value": values}
                    )
            except (TypeError, ValueError):
                pass
        if os.environ.get("INSPECT_STUDIO_DEMO", "").strip().lower() in ("1", "true", "yes"):
            self._kin_demo = True
        # Filament's Vulkan offscreen read-back dies after a few hundred frames
        # on the reference host; the CPU wireframe is only the last-resort
        # fallback for that.  Select the OpenGL backend *before* the engine is
        # created -- see sim/render_backend.py for the measurements.  The
        # helper is best-effort and leaves the default backend alone if the
        # Open3D build does not expose SelectBackend.
        self._render_backend = render_backend.select_opengl_backend()
        self.renderer = rendering.OffscreenRenderer(_SCENE_W, _SCENE_H)
        self.scene = self.renderer.scene
        # --- pose score (the always-on HUD) ---------------------------------
        # One engine per workspace owns the probes, the thresholds and the
        # history ring; the panel below only ever renders the snapshot it
        # returns.  Created before ``_build_ui`` because the layout pass sizes
        # the card from ``_score_open`` on the very first frame.
        self._score_engine = pose_probe.ScoreEngine(
            forward_kinematics=self._score_forward_kinematics
        )
        self._score_snapshot: Optional[pose_score.PoseStateSnapshot] = None
        self._score_last_tick = 0.0
        self._score_final_dirty = True     # score once as soon as the UI exists
        self._score_last_error = ""
        self._score_geom_key: Optional[Tuple[Any, ...]] = None
        self._score_masks: Dict[int, np.ndarray] = {}
        self._score_alerts: List[Any] = []
        #: Link indices currently painted as colliding, and the scene names of
        #: the red shells drawn for them.  Both are derived from the collision
        #: report on every score tick, so clearing the collision clears both.
        self._collision_highlight_links: frozenset = frozenset()
        self._collision_highlight_names: List[str] = []
        self._score_open = os.environ.get(
            "INSPECT_STUDIO_SCORE_OPEN", ""
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._hud_extra_h = 0
        #: Measured card height from the previous frame (0 = not measured yet).
        self._score_hud_measured = 0
        self._status_score = ""
        #: prop name -> (geometry, material) for everything currently in the
        #: scene; lets a preview render hide its own sensor housing for a frame.
        self._added_props: Dict[str, Tuple[Any, Any]] = {}
        self._build_ui()
        for name in initial_views:
            if name in studio_state.VIEW_NAMES:
                studio_state.apply_action(
                    self.state, {"kind": "view", "name": name, "value": True}
                )
                self.view_windows[name] = True
                self._preview_tab = name
                self.dpg.configure_item(f"view_panel_{name}", show=True)
                self.dpg.set_value(f"chk_{name}", True)
                self.dpg.set_value(f"view_toggle_{name}", True)
                # The menu checkbox is a second entry point to the same state.
                # Leaving it unchecked made the first click look like a no-op
                # (it only re-enabled what `--views` had already enabled).
                if self._has_item(f"menu_view_{name}"):
                    self.dpg.set_value(f"menu_view_{name}", True)
                if self._has_item(f"pick_view_{name}"):
                    self.dpg.set_value(f"pick_view_{name}", True)
        if urdf_path:
            self._load_urdf(urdf_path)
        # Probe set for the stand-in workpiece; an import replaces it later.
        self._sync_scan_geometry()
        self._log_event(
            "INFO",
            f"工作台就绪 · {len(self.state.joint_angles)} 轴 · "
            f"站点 {self._station_count()} 个 · "
            f"URDF {'已加载' if urdf_path else '未加载（线框骨架）'}",
            source="studio",
        )
        if self.view_model is None:
            from inspect_studio.studio_view_model import StudioViewModel

            self.view_model = StudioViewModel()
        if self.view_model.to_dict().get("state") == "no_plan":
            # The scene on screen *is* a plan; starting in NO_PLAN would show a
            # banner that contradicts the 3D view on the very first frame.
            self.view_model.seed_plan(self.payload)

    # ------------------------------------------------------------------
    # Console log
    # ------------------------------------------------------------------
    def _log_event(self, level: str, message: str, source: str = "") -> None:
        """Records one console line.

        Wraps :data:`sim.studio_log.LOG` so a workspace whose tests build it
        without a DPG context can still log, and so every call site has one
        place to add throttling later.  Diagnostics must never raise.
        """
        try:
            studio_log.LOG.append(level, message, source=source)
        except Exception:  # pragma: no cover - diagnostics never fail
            pass

    def _station_count(self) -> int:
        """How many measurement stations the payload carries."""
        return len(self.payload.get("station_link_frames") or [])

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _bind_theme(self) -> None:
        """Design-system theme: one background ramp, one accent, hairlines.

        The previous theme spent its contrast budget on decoration -- orange
        tabs next to blue buttons next to a 1 px light border on every child
        window -- so nothing on screen said "this is the primary action".  The
        theme now comes from :data:`studio_ui.PALETTE`:

        * a single teal accent, used by *primary* buttons only (``theme_primary``
          is bound per item, so ordinary buttons stay neutral);
        * three background steps (app / panel / input) instead of borders for
          structure, with one hairline left for the panel edge;
        * tabs are neutral surfaces; the selected one is a lighter surface, not
          a saturated block.

        Enum names differ slightly between DearPyGui builds, so a missing
        constant must not prevent the workspace from opening.
        """
        dpg = self.dpg
        palette = studio_ui.PALETTE
        try:
            with dpg.theme(tag="studio_theme") as theme:
                with dpg.theme_component(dpg.mvAll):
                    dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 10, 8)
                    dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 8, 5)
                    dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 8, 7)
                    dpg.add_theme_style(dpg.mvStyleVar_ItemInnerSpacing, 6, 4)
                    dpg.add_theme_style(dpg.mvStyleVar_GrabMinSize, 14)
                    # FramePadding above is the *density* lever: 8x5 gives a
                    # 30 px row at the default font, which is the smallest hit
                    # target that still reads as a control on a touch panel.
                    for style_name, style_value in (
                        # Rigid industrial grid: near-square panel corners,
                        # 1 px hairlines on every container and control.
                        ("mvStyleVar_WindowRounding", 0),
                        ("mvStyleVar_FrameRounding", 2),
                        ("mvStyleVar_ChildRounding", 2),
                        ("mvStyleVar_GrabRounding", 2),
                        ("mvStyleVar_ScrollbarRounding", 2),
                        ("mvStyleVar_TabRounding", 0),
                        ("mvStyleVar_WindowBorderSize", 1),
                        ("mvStyleVar_ChildBorderSize", 1),
                        ("mvStyleVar_FrameBorderSize", 1),
                        ("mvStyleVar_TabBarBorderSize", 1),
                        ("mvStyleVar_TabBarOverlineSize", 2),
                    ):
                        enum = getattr(dpg, style_name, None)
                        if enum is not None:
                            dpg.add_theme_style(enum, style_value)
                    for colour_name, colour_value in (
                        ("mvThemeCol_WindowBg", palette["bg_app"]),
                        ("mvThemeCol_ChildBg", palette["bg_panel"]),
                        ("mvThemeCol_PopupBg", palette["bg_panel_alt"]),
                        ("mvThemeCol_Border", palette["border"]),
                        ("mvThemeCol_Separator", palette["border"]),
                        ("mvThemeCol_Text", palette["text"]),
                        ("mvThemeCol_TextDisabled", palette["text_muted"]),
                        ("mvThemeCol_MenuBarBg", palette["bg_panel_alt"]),
                        ("mvThemeCol_FrameBg", palette["bg_input"]),
                        ("mvThemeCol_FrameBgHovered", palette["bg_hover"]),
                        ("mvThemeCol_FrameBgActive", palette["bg_active"]),
                        ("mvThemeCol_Button", palette["bg_panel_alt"]),
                        ("mvThemeCol_ButtonHovered", palette["bg_hover"]),
                        ("mvThemeCol_ButtonActive", palette["bg_active"]),
                        ("mvThemeCol_Header", palette["bg_panel_alt"]),
                        ("mvThemeCol_HeaderHovered", palette["bg_hover"]),
                        ("mvThemeCol_HeaderActive", palette["bg_active"]),
                        ("mvThemeCol_Tab", palette["bg_panel"]),
                        ("mvThemeCol_TabHovered", palette["bg_hover"]),
                        ("mvThemeCol_TabActive", palette["bg_panel_alt"]),
                        ("mvThemeCol_TabSelected", palette["bg_panel_alt"]),
                        ("mvThemeCol_TabSelectedOverline", palette["accent"]),
                        ("mvThemeCol_CheckMark", palette["text_dim"]),
                        ("mvThemeCol_SliderGrab", palette["accent"]),
                        ("mvThemeCol_SliderGrabActive", palette["accent_active"]),
                        ("mvThemeCol_ScrollbarBg", palette["bg_app"]),
                        ("mvThemeCol_ScrollbarGrab", palette["border_strong"]),
                        ("mvThemeCol_ScrollbarGrabHovered", palette["text_muted"]),
                    ):
                        enum = getattr(dpg, colour_name, None)
                        if enum is not None:
                            dpg.add_theme_color(enum, colour_value)
            dpg.bind_theme(theme)
        except Exception:  # pragma: no cover - depends on DPG build
            pass
        self._bind_state_themes()

    def _bind_page_themes(self) -> None:
        """Hue themes for the right panel: one set per page.

        Per page (``studio_ui.TAB_TONES``):

        * ``studio_theme_section_<key>``: collapsing-header band tinted with the
          hue, hue-lifted label text;
        * ``studio_theme_card_<key>``: the section body -- a surface one step
          lighter than the panel with a hue-tinted hairline, so modules stand
          off the column instead of melting into it;
        * ``studio_theme_tabsel_<key>_on`` / ``_off``: the page selector button,
          filled with the hue when its page is open, a quiet tint otherwise;
        * ``studio_theme_band_<key>``: the flat sub-title band of a step/group.

        Components target one widget type each (header / child window /
        button), so a theme bound to a section never recolours the controls
        inside it.
        """
        dpg = self.dpg
        if getattr(dpg, "theme", None) is None:
            return
        palette = studio_ui.PALETTE
        alt = palette["bg_panel_alt"]
        panel_bg = (24, 29, 36)

        def colour(role: str, value: Any) -> None:
            enum = getattr(dpg, role, None)
            if enum is not None:
                dpg.add_theme_color(enum, value)

        def style(role: str, *values: Any) -> None:
            enum = getattr(dpg, role, None)
            if enum is not None:
                dpg.add_theme_style(enum, *values)

        header_type = getattr(dpg, "mvCollapsingHeader", dpg.mvAll)
        for label, tone in studio_ui.TAB_TONES.items():
            key = studio_ui.TAB_KEYS[label]
            lifted = studio_ui.tone_text(tone)
            try:
                with dpg.theme(tag=f"studio_theme_section_{key}"):
                    with dpg.theme_component(header_type):
                        colour("mvThemeCol_Header", studio_ui.tone_blend(tone, alt, 0.26))
                        colour("mvThemeCol_HeaderHovered", studio_ui.tone_blend(tone, alt, 0.38))
                        colour("mvThemeCol_HeaderActive", studio_ui.tone_blend(tone, alt, 0.48))
                        colour("mvThemeCol_Text", lifted)
                        colour("mvThemeCol_Border", studio_ui.tone_blend(tone, palette["border"], 0.45))
                with dpg.theme(tag=f"studio_theme_card_{key}"):
                    with dpg.theme_component(dpg.mvChildWindow):
                        colour("mvThemeCol_ChildBg", studio_ui.tone_blend(tone, panel_bg, 0.05))
                        colour("mvThemeCol_Border", studio_ui.tone_blend(tone, palette["border"], 0.34))
                        style("mvStyleVar_ChildBorderSize", 1)
                        style("mvStyleVar_ChildRounding", 4)
                        style("mvStyleVar_WindowPadding", 10, 8)
                with dpg.theme(tag=f"studio_theme_tabsel_{key}_on"):
                    with dpg.theme_component(dpg.mvButton):
                        colour("mvThemeCol_Button", studio_ui.tone_blend(tone, (14, 18, 24), 0.66))
                        colour("mvThemeCol_ButtonHovered", studio_ui.tone_blend(tone, (14, 18, 24), 0.78))
                        colour("mvThemeCol_ButtonActive", studio_ui.tone_blend(tone, (14, 18, 24), 0.9))
                        colour("mvThemeCol_Text", (246, 249, 252))
                        colour("mvThemeCol_Border", tone)
                        style("mvStyleVar_FrameBorderSize", 2)
                with dpg.theme(tag=f"studio_theme_tabsel_{key}_off"):
                    with dpg.theme_component(dpg.mvButton):
                        colour("mvThemeCol_Button", studio_ui.tone_blend(tone, alt, 0.10))
                        colour("mvThemeCol_ButtonHovered", studio_ui.tone_blend(tone, alt, 0.26))
                        colour("mvThemeCol_ButtonActive", studio_ui.tone_blend(tone, alt, 0.38))
                        colour("mvThemeCol_Text", lifted)
                        colour("mvThemeCol_Border", studio_ui.tone_blend(tone, palette["border"], 0.30))
                with dpg.theme(tag=f"studio_theme_band_{key}"):
                    with dpg.theme_component(dpg.mvButton):
                        colour("mvThemeCol_Button", studio_ui.tone_blend(tone, alt, 0.16))
                        colour("mvThemeCol_ButtonHovered", studio_ui.tone_blend(tone, alt, 0.16))
                        colour("mvThemeCol_ButtonActive", studio_ui.tone_blend(tone, alt, 0.16))
                        colour("mvThemeCol_Text", lifted)
                        colour("mvThemeCol_Border", studio_ui.tone_blend(tone, palette["border"], 0.22))
                        style("mvStyleVar_ButtonTextAlign", 0.0, 0.5)
            except Exception:  # pragma: no cover - depends on DPG build
                continue

    def _bind_freeze_bar_theme(self) -> None:
        """The Tracker overlay bar: opaque dark card with a 2 px hue frame.

        It floats over a bright, busy picture (240 green marker rings), so the
        translucent capsule the transport row uses is not enough: the bar is
        near-opaque and framed in the 视图 hue to read as a control, not as part
        of the image.
        """
        dpg = self.dpg
        if getattr(dpg, "theme", None) is None:
            return
        tone = studio_ui.TAB_TONES["视图"]
        try:
            with dpg.theme(tag="studio_theme_freeze_bar"):
                with dpg.theme_component(dpg.mvChildWindow):
                    for role, value in (
                        ("mvThemeCol_ChildBg", (16, 19, 26, 244)),
                        ("mvThemeCol_Border", tone),
                    ):
                        enum = getattr(dpg, role, None)
                        if enum is not None:
                            dpg.add_theme_color(enum, value)
                    for role, values in (
                        ("mvStyleVar_ChildBorderSize", (2,)),
                        ("mvStyleVar_ChildRounding", (12,)),
                        ("mvStyleVar_WindowPadding", (14, 8)),
                        ("mvStyleVar_ItemSpacing", (12, 4)),
                    ):
                        enum = getattr(dpg, role, None)
                        if enum is not None:
                            dpg.add_theme_style(enum, *values)
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _bind_state_themes(self) -> None:
        """Per-item themes: primary action, switch on/off, disabled look.

        ``bind_item_theme`` overrides the bound global theme for one item, which
        is how the design system keeps *one* saturated colour on screen: the
        primary action is the only widget allowed to use the full accent fill.
        """
        dpg = self.dpg
        palette = studio_ui.PALETTE
        specs = (
            (
                # Accordion headers: raised neutral surface, pale text, no
                # saturated block.  Teal is reserved for the primary action
                # and for selection, per the second-pass design review.
                "studio_theme_section",
                dpg.mvAll,
                (palette["bg_panel_alt"], palette["bg_hover"], palette["bg_active"]),
                palette["text"],
            ),
            (
                # A selected tree row reads as a light blue-grey band with a
                # border highlight, distinct from the blue primary action.
                "studio_theme_tree_selected",
                dpg.mvAll,
                ((40, 58, 78), (48, 70, 94), (56, 82, 110)),
                palette["text"],
            ),
            (
                # Frosted instrument card over the 3D canvas:
                # rgba(20,24,28,0.85), 1 px hairline, compact rounding.
                "studio_theme_glass",
                dpg.mvAll,
                ((20, 24, 28, 217), (26, 31, 37, 228), (34, 41, 49, 238)),
                palette["text"],
            ),
            (
                # Translucent playback capsule: fully rounded pill.
                "studio_theme_capsule",
                dpg.mvAll,
                ((20, 24, 28, 200), (*palette["bg_panel_alt"], 228), (*palette["bg_active"], 238)),
                palette["text"],
            ),
            (
                "studio_theme_status_dim",
                dpg.mvAll,
                (palette["bg_panel"], palette["bg_panel"], palette["bg_panel"]),
                palette["text_dim"],
            ),
            (
                # The scan-evidence terminal card: a recessed near-black
                # surface that reads as a data terminal (reference HMI's
                # RAPID lab block), not as form fields.
                "studio_theme_terminal",
                dpg.mvChildWindow,
                (palette["bg_input"], palette["bg_input"], palette["bg_panel_alt"]),
                palette["text_dim"],
            ),
            (
                # Independent status capsule in the bottom bar: quiet raised
                # pill, 10 px corners, hairline border, caption text.
                "studio_theme_status_capsule",
                dpg.mvChildWindow,
                (palette["bg_panel_alt"], palette["bg_hover"], palette["bg_panel_alt"]),
                palette["text_dim"],
            ),
            (
                # The bottom feed dock: a slightly recessed surface so it reads
                # as a separate instrument rack under the 3D viewport, with the
                # feed toggle band inside it.
                "studio_theme_dock",
                getattr(dpg, "mvChildWindow", dpg.mvAll),
                (palette["bg_panel"], palette["bg_hover"], palette["bg_panel_alt"]),
                palette["text_dim"],
            ),
            (
                # Column separators are thin but must be *found* by the mouse:
                # a neutral hairline at rest, the brand accent under the cursor.
                "studio_theme_splitter",
                dpg.mvChildWindow,
                (palette["border_strong"], palette["border_strong"], palette["border_strong"]),
                palette["text_muted"],
            ),
            (
                "studio_theme_splitter_hot",
                dpg.mvChildWindow,
                (palette["accent"], palette["accent_hover"], palette["accent_active"]),
                palette["text"],
            ),
            (
                # Fixed-width label masquerading as text.  A real add_text
                # only occupies its glyph width, which made every field start
                # at a different x; a button has an exact width.
                "studio_theme_label",
                dpg.mvButton,
                (palette["bg_panel"], palette["bg_panel"], palette["bg_panel"]),
                palette["text_dim"],
            ),
            (
                "studio_theme_divider",
                dpg.mvButton,
                (palette["border"], palette["border"], palette["border"]),
                palette["border"],
            ),
            (
                "studio_theme_primary",
                dpg.mvButton,
                (palette["accent"], palette["accent_hover"], palette["accent_active"]),
                (10, 14, 20),
            ),
            (
                "studio_theme_ghost",
                dpg.mvButton,
                (palette["bg_panel_alt"], palette["bg_hover"], palette["bg_active"]),
                palette["text"],
            ),
            (
                # A switch is not the primary action: neutral surface, the
                # semantic colour carried by the "●" glyph and the word.
                "studio_theme_switch_on",
                dpg.mvButton,
                (palette["bg_panel_alt"], palette["bg_hover"], palette["bg_active"]),
                palette["ok"],
            ),
            (
                "studio_theme_switch_off",
                dpg.mvButton,
                (palette["bg_input"], palette["bg_hover"], palette["bg_active"]),
                palette["text_dim"],
            ),
            (
                "studio_theme_rail",
                dpg.mvButton,
                (palette["bg_panel_alt"], palette["bg_hover"], palette["accent_soft"]),
                palette["text"],
            ),
            (
                # The active tool on the rail: the same accent-tinted fill the
                # pressed state uses, held while the mode is on, with the
                # accent itself on the glyph.  One tool is active at a time
                # (see studio_ui.rail_active_commands).
                "studio_theme_rail_active",
                dpg.mvButton,
                (palette["accent_soft"], palette["accent_soft"], palette["accent_soft"]),
                palette["accent"],
            ),
            (
                # Collapsible section header: a full-width band in the raised
                # panel tone with accent text, so every module boundary in the
                # control panel reads at arm's length instead of melting into
                # the row list below it.
                "studio_theme_section",
                dpg.mvAll,
                (palette["bg_panel_alt"], palette["bg_hover"], palette["bg_active"]),
                palette["accent"],
            ),
            (
                # Tree disclosure chevron: transparent at rest so it sits on
                # the group band's own tint, raised only under the cursor.
                "studio_theme_tree_chevron",
                dpg.mvButton,
                ((*palette["bg_panel"], 0), palette["bg_hover"], palette["bg_active"]),
                palette["text_dim"],
            ),
            (
                # The industrial "eye" column: a caption-sized box with a 1 px
                # frame, teal tick.  A body-font checkbox drew a 32 px square
                # that dominated every row and flattened the hierarchy.
                "studio_theme_tree_eye",
                getattr(dpg, "mvCheckbox", dpg.mvAll),
                (palette["bg_input"], palette["bg_hover"], palette["bg_active"]),
                palette["text_dim"],
            ),
            (
                # Hidden objects stay in the tree but recede: muted name and
                # guide, neutral hover.  Selection still wins over dimming.
                "studio_theme_tree_hidden",
                dpg.mvAll,
                (palette["bg_panel"], palette["bg_hover"], palette["bg_active"]),
                palette["text_muted"],
            ),
            (
                # One elbow in a fixed-width flat label: the guide column must
                # land on the same x in every row, which natural text metrics
                # cannot promise for box-drawing glyphs.
                "studio_theme_tree_elbow",
                dpg.mvButton,
                (palette["bg_panel"], palette["bg_panel"], palette["bg_panel"]),
                palette["text_muted"],
            ),
            (
                # The scrolling tree body: tight row pitch and the shared left
                # padding so band rows and leaf rows start on one edge.
                "studio_theme_tree_body",
                dpg.mvChildWindow,
                (palette["bg_panel"], palette["bg_panel"], palette["bg_panel"]),
                palette["text"],
            ),
            (
                # 2 px accent bar at the left edge of a group band: active
                # grouping without a saturated full-row fill.
                "studio_theme_tree_bar",
                getattr(dpg, "mvChildWindow", dpg.mvAll),
                (palette["accent"], palette["accent"], palette["accent"]),
                palette["text"],
            ),
            (
                # Custom workpiece import window: same background ramp as the
                # workbench, with a dark title bar instead of DPG's default
                # bright blue strip.  The browser reads as an instrument panel,
                # not as an untouched native file picker.
                "studio_theme_import_dialog",
                dpg.mvAll,
                (palette["bg_panel"], palette["bg_panel_alt"], palette["bg_panel_alt"]),
                palette["text"],
            ),
            (
                # Tight file-list rows: neutral band, accent-selected state.
                "studio_theme_import_row",
                dpg.mvAll,
                (palette["bg_panel"], palette["bg_hover"], palette["accent_soft"]),
                palette["text"],
            ),
            (
                _DISABLED_THEME,
                dpg.mvButton,
                (palette["bg_panel"], palette["bg_panel"], palette["bg_panel"]),
                palette["text_muted"],
            ),
        )
        for tag, component, (base, hover, active), text in specs:
            if getattr(dpg, "theme", None) is None:
                return
            try:
                with dpg.theme(tag=tag) as theme:
                    with dpg.theme_component(component):
                        dpg.add_theme_color(dpg.mvThemeCol_Button, base)
                        dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, hover)
                        dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, active)
                        dpg.add_theme_color(dpg.mvThemeCol_Text, text)
                        # Only the roles each role needs; a Button theme that
                        # also repaints every child would undo the ramp.
                        if tag == "studio_theme_glass" or tag == "studio_theme_capsule":
                            dpg.add_theme_color(dpg.mvThemeCol_ChildBg, base)
                            b = getattr(dpg, "mvThemeCol_Border", None)
                            if b is not None:
                                dpg.add_theme_color(b, (*palette["border_strong"], 255))
                        elif tag == "studio_theme_tree_selected":
                            for role in ("mvThemeCol_Header", "mvThemeCol_HeaderHovered", "mvThemeCol_HeaderActive"):
                                enum = getattr(dpg, role, None)
                                if enum is not None:
                                    dpg.add_theme_color(enum, base)
                            border = getattr(dpg, "mvThemeCol_Border", None)
                            if border is not None:
                                dpg.add_theme_color(border, palette["accent"])
                            rounding = getattr(dpg, "mvStyleVar_FrameRounding", None)
                            if rounding is not None:
                                dpg.add_theme_style(rounding, 2)
                        elif tag == "studio_theme_section":
                            for role in ("mvThemeCol_Header", "mvThemeCol_HeaderHovered", "mvThemeCol_HeaderActive"):
                                enum = getattr(dpg, role, None)
                                if enum is not None:
                                    dpg.add_theme_color(enum, base)
                        elif tag in ("studio_theme_splitter", "studio_theme_splitter_hot"):
                            child_bg = getattr(dpg, "mvThemeCol_ChildBg", None)
                            if child_bg is not None:
                                dpg.add_theme_color(child_bg, base)
                            border = getattr(dpg, "mvThemeCol_Border", None)
                            if border is not None:
                                dpg.add_theme_color(border, base)
                            padding = getattr(dpg, "mvStyleVar_WindowPadding", None)
                            if padding is not None:
                                dpg.add_theme_style(padding, 0, 0)
                        elif tag == "studio_theme_dock":
                            for role, colour in (
                                ("mvThemeCol_ChildBg", palette["bg_panel"]),
                                ("mvThemeCol_Border", palette["border"]),
                            ):
                                enum = getattr(dpg, role, None)
                                if enum is not None:
                                    dpg.add_theme_color(enum, colour)
                            padding = getattr(dpg, "mvStyleVar_WindowPadding", None)
                            if padding is not None:
                                dpg.add_theme_style(
                                    padding,
                                    studio_layout.WINDOW_PAD_X,
                                    studio_layout.WINDOW_PAD_Y,
                                )
                        elif tag == "studio_theme_tree_eye":
                            for role, colour in (
                                ("mvThemeCol_FrameBg", base),
                                ("mvThemeCol_FrameBgHovered", hover),
                                ("mvThemeCol_FrameBgActive", active),
                                ("mvThemeCol_CheckMark", palette["accent"]),
                            ):
                                enum = getattr(dpg, role, None)
                                if enum is not None:
                                    dpg.add_theme_color(enum, colour)
                            pad = getattr(dpg, "mvStyleVar_FramePadding", None)
                            if pad is not None:
                                dpg.add_theme_style(pad, 1, 1)
                        elif tag in ("studio_theme_tree_hidden",):
                            for role in ("mvThemeCol_Header", "mvThemeCol_HeaderHovered", "mvThemeCol_HeaderActive"):
                                enum = getattr(dpg, role, None)
                                if enum is not None:
                                    dpg.add_theme_color(enum, base)
                        elif tag == "studio_theme_tree_elbow":
                            pad = getattr(dpg, "mvStyleVar_FramePadding", None)
                            if pad is not None:
                                dpg.add_theme_style(pad, 0, 0)
                            align = getattr(dpg, "mvStyleVar_ButtonTextAlign", None)
                            if align is not None:
                                dpg.add_theme_style(align, 0.5, 0.5)
                        elif tag == "studio_theme_tree_body":
                            child_bg = getattr(dpg, "mvThemeCol_ChildBg", None)
                            if child_bg is not None:
                                dpg.add_theme_color(child_bg, base)
                            padding = getattr(dpg, "mvStyleVar_WindowPadding", None)
                            if padding is not None:
                                dpg.add_theme_style(
                                    padding,
                                    studio_ui.TREE_BAND_PAD,
                                    studio_ui.TREE_BAND_PAD,
                                )
                            spacing = getattr(dpg, "mvStyleVar_ItemSpacing", None)
                            if spacing is not None:
                                dpg.add_theme_style(
                                    spacing,
                                    studio_ui.TREE_COL_GAP,
                                    studio_ui.TREE_ROW_GAP,
                                )
                        elif tag == "studio_theme_tree_bar":
                            if hasattr(dpg, "mvThemeCol_ChildBg"):
                                dpg.add_theme_color(dpg.mvThemeCol_ChildBg, palette["accent"])
                            border = getattr(dpg, "mvThemeCol_Border", None)
                            if border is not None:
                                dpg.add_theme_color(border, palette["accent"])
                            padding = getattr(dpg, "mvStyleVar_WindowPadding", None)
                            if padding is not None:
                                dpg.add_theme_style(padding, 0, 0)
                            cb = getattr(dpg, "mvStyleVar_ChildBorderSize", None)
                            if cb is not None:
                                dpg.add_theme_style(cb, 0)
                            cr = getattr(dpg, "mvStyleVar_ChildRounding", None)
                            if cr is not None:
                                dpg.add_theme_style(cr, 0)
                        elif tag == "studio_theme_status_capsule":
                            if hasattr(dpg, "mvThemeCol_ChildBg"):
                                dpg.add_theme_color(dpg.mvThemeCol_ChildBg, base)
                            border = getattr(dpg, "mvThemeCol_Border", None)
                            if border is not None:
                                dpg.add_theme_color(border, palette["border"])
                            cr = getattr(dpg, "mvStyleVar_ChildRounding", None)
                            if cr is not None:
                                dpg.add_theme_style(cr, 10)
                            cb = getattr(dpg, "mvStyleVar_ChildBorderSize", None)
                            if cb is not None:
                                dpg.add_theme_style(cb, 1)
                            padding = getattr(dpg, "mvStyleVar_WindowPadding", None)
                            if padding is not None:
                                dpg.add_theme_style(padding, 8, 3)
                            spacing = getattr(dpg, "mvStyleVar_ItemSpacing", None)
                            if spacing is not None:
                                dpg.add_theme_style(spacing, 4, 2)
                        elif tag == "studio_theme_import_dialog":
                            for role, colour in (
                                ("mvThemeCol_WindowBg", palette["bg_app"]),
                                ("mvThemeCol_ChildBg", palette["bg_panel"]),
                                ("mvThemeCol_Border", palette["border_strong"]),
                                ("mvThemeCol_TitleBg", palette["bg_panel_alt"]),
                                ("mvThemeCol_TitleBgActive", palette["bg_panel_alt"]),
                                ("mvThemeCol_TitleBgCollapsed", palette["bg_panel_alt"]),
                                ("mvThemeCol_FrameBg", palette["bg_input"]),
                                ("mvThemeCol_Header", palette["bg_panel_alt"]),
                                ("mvThemeCol_HeaderHovered", palette["bg_hover"]),
                                ("mvThemeCol_HeaderActive", palette["accent_soft"]),
                            ):
                                enum = getattr(dpg, role, None)
                                if enum is not None:
                                    dpg.add_theme_color(enum, colour)
                            for style_name, style_value in (
                                ("mvStyleVar_WindowPadding", (14, 10)),
                                ("mvStyleVar_ItemSpacing", (8, 4)),
                                ("mvStyleVar_FramePadding", (7, 4)),
                                ("mvStyleVar_WindowRounding", 6),
                                ("mvStyleVar_ChildRounding", 3),
                                ("mvStyleVar_FrameRounding", 3),
                            ):
                                enum = getattr(dpg, style_name, None)
                                if enum is not None:
                                    if isinstance(style_value, tuple):
                                        dpg.add_theme_style(enum, *style_value)
                                    else:
                                        dpg.add_theme_style(enum, style_value)
                        elif tag == "studio_theme_import_row":
                            for role, colour in (
                                ("mvThemeCol_Header", palette["bg_panel"]),
                                ("mvThemeCol_HeaderHovered", palette["bg_hover"]),
                                ("mvThemeCol_HeaderActive", palette["accent_soft"]),
                                ("mvThemeCol_Text", palette["text"]),
                            ):
                                enum = getattr(dpg, role, None)
                                if enum is not None:
                                    dpg.add_theme_color(enum, colour)
                            pad = getattr(dpg, "mvStyleVar_FramePadding", None)
                            if pad is not None:
                                dpg.add_theme_style(pad, 3, 2)
                        rounding = getattr(dpg, "mvStyleVar_FrameRounding", None)
                        if rounding is not None:
                            dpg.add_theme_style(rounding, 2)
                        if tag == "studio_theme_tree_elbow" and rounding is not None:
                            dpg.add_theme_style(rounding, 0)
                        if tag == "studio_theme_tree_eye" and rounding is not None:
                            dpg.add_theme_style(rounding, 3)
                        if tag == "studio_theme_label":
                            align = getattr(dpg, "mvStyleVar_ButtonTextAlign", None)
                            if align is not None:
                                dpg.add_theme_style(align, 0.0, 0.5)
                        if tag == "studio_theme_glass":
                            cr = getattr(dpg, "mvStyleVar_ChildRounding", None)
                            if cr is not None:
                                dpg.add_theme_style(cr, 8)
                        if tag == "studio_theme_capsule":
                            cr = getattr(dpg, "mvStyleVar_ChildRounding", None)
                            if cr is not None:
                                dpg.add_theme_style(cr, 18)
                            tr = getattr(dpg, "mvStyleVar_TabRounding", None)
                            if tr is not None:
                                dpg.add_theme_style(tr, 0)
            except Exception:  # pragma: no cover - depends on DPG build
                continue
        self._bind_page_themes()
        self._bind_freeze_bar_theme()
        # One tinted band per subsystem group: the header row of a group is a
        # block of its own hue, which is the strongest hierarchy cue the tree
        # has -- stronger than font weight, and readable at a glance.
        if getattr(dpg, "theme", None) is not None:
            for group_id in studio_state.TREE_GROUPS:
                tone = studio_ui.TREE_TONES.get(group_id, "text_dim")
                try:
                    with dpg.theme(tag=f"studio_theme_tree_band_{group_id}"):
                        with dpg.theme_component(dpg.mvChildWindow):
                            dpg.add_theme_color(
                                dpg.mvThemeCol_ChildBg,
                                studio_ui.tree_band_tint(tone),
                            )
                            border = getattr(dpg, "mvThemeCol_Border", None)
                            if border is not None:
                                dpg.add_theme_color(border, palette["bg_panel"])
                            for role, value in (
                                ("mvStyleVar_ChildBorderSize", 0),
                                ("mvStyleVar_ChildRounding", 0),
                            ):
                                enum = getattr(dpg, role, None)
                                if enum is not None:
                                    dpg.add_theme_style(enum, value)
                            padding = getattr(dpg, "mvStyleVar_WindowPadding", None)
                            if padding is not None:
                                dpg.add_theme_style(
                                    padding, studio_ui.TREE_BAND_PAD, 2
                                )
                            spacing = getattr(dpg, "mvStyleVar_ItemSpacing", None)
                            if spacing is not None:
                                dpg.add_theme_style(
                                    spacing, studio_ui.TREE_COL_GAP, 0
                                )
                except Exception:  # pragma: no cover - depends on DPG build
                    continue
        self._bind_score_themes()

    def _bind_score_themes(self) -> None:
        """Four bar fills and four text tones for the pose-score HUD.

        These are separate from the ``specs`` loop above because a score widget
        needs exactly *one* role repainted: a progress bar's fill is
        ``PlotHistogram`` and a label's colour is ``Text``.  Reusing the button
        ramp would have given four orange bars (DearPyGui's default fill) and
        would have repainted the surrounding surface as well.
        """
        dpg = self.dpg
        if getattr(dpg, "theme", None) is None:
            return
        for tone in ("ok", "warn", "error", "idle"):
            colour = studio_ui.SCORE_TONES.get(tone, studio_ui.PALETTE["text_muted"])
            for theme_tag, role in (
                (studio_ui.SCORE_BAR_THEMES.get(tone, ""), "mvThemeCol_PlotHistogram"),
                (studio_ui.SCORE_TEXT_THEMES.get(tone, ""), "mvThemeCol_Text"),
            ):
                if not theme_tag:
                    continue
                enum = getattr(dpg, role, None)
                if enum is None:
                    continue
                try:
                    component = (
                        dpg.mvProgressBar
                        if role == "mvThemeCol_PlotHistogram"
                        else dpg.mvAll
                    )
                    with dpg.theme(tag=theme_tag) as theme:
                        with dpg.theme_component(component):
                            dpg.add_theme_color(enum, colour)
                            if role == "mvThemeCol_PlotHistogram" and hasattr(
                                dpg, "mvThemeCol_FrameBg"
                            ):
                                # The empty half of the bar is a *track*, not a
                                # surface: reading it as a filled bar would make
                                # every score look inverted.
                                dpg.add_theme_color(
                                    dpg.mvThemeCol_FrameBg,
                                    studio_ui.PALETTE["bg_input"],
                                )
                except Exception:  # pragma: no cover - depends on DPG build
                    continue

    def _build_ui(self) -> None:
        dpg = self.dpg
        # Chinese labels need an explicit CJK font: DearPyGui's default font
        # has no glyphs for them and silently renders '?' / tofu boxes.  Walk
        # a fallback chain and warn loudly if none is available so a missing
        # font is never a silent degradation.  The size is deliberately
        # generous -- at 18 px the ribbon and slider readouts are unreadable
        # on a scaled desktop.  Override with INSPECT_STUDIO_FONT_SIZE.
        font_path = _resolve_cjk_font()
        font_size = int(os.environ.get("INSPECT_STUDIO_FONT_SIZE", "26"))
        if font_path:
            with dpg.font_registry():
                dpg.add_font(font_path, font_size, tag="studio_cjk_font")
                # Caption tier: hints, evidence lines, the status hint.  The
                # type scale in studio_ui.FONT_TIERS is a ratio, not a second
                # hard-coded size, so one env var still scales the whole UI.
                aux_size = max(12, int(round(font_size * studio_ui.FONT_TIERS["caption"])))
                add_aux = getattr(dpg, "add_font", None)
                if add_aux is not None:
                    try:
                        add_aux(font_path, aux_size, tag="studio_cjk_font_aux")
                    except Exception:  # pragma: no cover - depends on DPG build
                        pass
                mono_path = _resolve_mono_font()
                if mono_path:
                    mono_size = max(
                        12, int(round(font_size * studio_ui.FONT_TIERS["mono"]))
                    )
                    try:
                        dpg.add_font(mono_path, mono_size, tag="studio_mono_font")
                    except Exception:  # pragma: no cover - depends on DPG build
                        pass
                # Display tier: one item only -- the pose score.  A score the
                # same size as its own evidence is not a headline, and the
                # ratio (not a second pixel size) keeps it scaling with the UI.
                display_size = max(20, int(round(font_size * studio_ui.FONT_TIERS["display"])))
                try:
                    dpg.add_font(font_path, display_size, tag="studio_cjk_font_display")
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
            dpg.bind_font("studio_cjk_font")
        else:  # pragma: no cover - depends on host fonts
            print(
                "[InspectStudio] WARNING: no CJK font found (tried "
                + ", ".join(_CJK_FONT_CANDIDATES)
                + "); Chinese labels may render as boxes. Install a CJK font "
                + "or set WINDIR to a Fonts directory containing one.",
                file=sys.stderr,
            )
        self._bind_theme()
        with dpg.texture_registry(show=False):
            blank = _texture_data(
                np.zeros((_SCENE_H, _SCENE_W, 3), dtype=np.uint8)
            )
            dpg.add_dynamic_texture(
                _SCENE_W, _SCENE_H, default_value=blank, tag="studio_scene_tex"
            )
            # Same picture at the interactive tier's size. Two textures rather
            # than one resized one: DPG's dynamic textures are fixed-size for
            # their whole life, so the pair is created once here and the image
            # widget swaps between them (it stretches either to its own rect).
            dpg.add_dynamic_texture(
                _INTERACT_W,
                _INTERACT_H,
                default_value=_texture_data(
                    np.zeros((_INTERACT_H, _INTERACT_W, 3), dtype=np.uint8)
                ),
                tag=_CANVAS_FAST_TEX,
            )
            for name in studio_state.VIEW_NAMES:
                # Seed with the scene background, not pure black: a never-rendered
                # texture and a failed black frame must not look identical.
                preview = _texture_data(_preview_placeholder())
                dpg.add_dynamic_texture(
                    _PREVIEW_W, _PREVIEW_H, default_value=preview, tag=f"tex_{name}"
                )
            # Timeline heat map strip (simulation tab).  One fixed size, seeded
            # with the empty-slot surface so "no plan scored yet" reads as
            # absence instead of a black bar, exactly like the canvas.
            strip_w, strip_h = score_heatmap.strip_size(studio_ui.SCORE_STRIP_SLOTS)
            dpg.add_dynamic_texture(
                strip_w,
                strip_h,
                default_value=_small_texture(
                    score_heatmap.strip_image(None, count=studio_ui.SCORE_STRIP_SLOTS)
                ),
                tag="score_strip_tex",
            )

        # Seed the layout from the display so the very first frame is already
        # sized for this monitor; run_studio refines it from the real client
        # size once the viewport exists.
        plan = studio_layout.plan_viewport(
            studio_layout.desktop_size(), 0, reserve_top=studio_layout.MENU_BAR_HEIGHT
        )
        self._plan = plan
        self._geo = studio_layout.compute_geometry(
            plan.arrangement.app_w,
            plan.arrangement.app_h,
            side=getattr(self, "_side_pref", "auto"),
        )
        self._build_menu_bar()
        self._build_plan_result_dialogs()

        # Handler registries must be created at viewport scope, not inside a
        # window/child-window context, or DPG rejects their children.
        with dpg.handler_registry(tag="studio_scene_handlers"):
            # threshold=0: ImGui's default 10 px gate meant a small probe drag
            # delivered one callback (anchor only) and the camera never moved.
            dpg.add_mouse_drag_handler(
                button=dpg.mvMouseButton_Left, threshold=0.0,
                callback=self._on_scene_drag,
            )
            dpg.add_mouse_release_handler(
                button=dpg.mvMouseButton_Left,
                callback=lambda _s, _d, _u: self._on_mouse_release(),
            )
            # A press on a column separator is decided in pump() from the live
            # pointer position; the callback itself must not query DPG.
            mouse_down = getattr(dpg, "add_mouse_down_handler", None)
            if mouse_down is not None:
                mouse_down(
                    button=dpg.mvMouseButton_Left,
                    callback=lambda _s, _d, _u: self._on_mouse_down(),
                )
            # Move events keep the gesture alive between drag callbacks: DPG
            # may coalesce a fast drag into one frame, and a button held still
            # still needs the quality tier to settle. The callback only queues.
            mouse_move = getattr(dpg, "add_mouse_move_handler", None)
            if mouse_move is not None:
                mouse_move(callback=lambda *_a: self._on_mouse_move())
            # Middle drag = camera pan (right click stays the gizmo menu).
            middle = getattr(dpg, "mvMouseButton_Middle", None)
            if middle is not None and mouse_down is not None:
                mouse_down(
                    button=middle,
                    callback=lambda _s, _d, _u: self._on_middle_down(),
                )
                dpg.add_mouse_release_handler(
                    button=middle,
                    callback=lambda _s, _d, _u: self._on_middle_release(),
                )
            dpg.add_mouse_wheel_handler(callback=self._on_scene_wheel)
            # Right-click asks for the gizmo menu. The callback must not query
            # the pointer or open a popup: both are deferred to pump().
            right_click = getattr(dpg, "add_mouse_click_handler", None)
            if right_click is not None:
                right_click(
                    button=dpg.mvMouseButton_Right,
                    callback=self._on_context_menu_request,
                )
            # Double-click resets the camera, but only inside the 3D area: the
            # handler is viewport-wide, so the hit test happens in pump().
            double_click = getattr(dpg, "add_mouse_double_click_handler", None)
            if double_click is not None:
                double_click(
                    button=dpg.mvMouseButton_Left, callback=self._on_scene_double_click
                )
            # Function keys only: they never collide with text entry, and the
            # callback just queues an action for pump().
            for constant, action in (
                ("mvKey_F1", "help"),
                ("mvKey_F2", "console"),
                ("mvKey_F3", "focus_selection"),
                ("mvKey_F4", "toggle_side_panel"),
                ("mvKey_F5", "replan"),
                ("mvKey_F6", "capture_tab"),
                ("mvKey_F7", "import_part"),
                ("mvKey_F8", "reset_view"),
                ("mvKey_F9", "play"),
                ("mvKey_W", "gizmo_frame_toggle"),
                # Enter is inert everywhere except the custom import window:
                # pump() checks whether that window is open before acting.
                ("mvKey_Return", "import_dialog_enter"),
                # Esc leaves a frozen canvas (capture result / focused feed):
                # the same "one way back" the 返回 3D 场景 button takes.
                ("mvKey_Escape", "escape_frozen_view"),
            ):
                key = getattr(dpg, constant, None)
                if key is None:
                    continue
                dpg.add_key_press_handler(
                    key=key, callback=self._on_hotkey, user_data=action
                )

        # Popup at viewport scope, *after* the registry block: a window added
        # while a handler_registry is the current DPG parent is rejected.
        # Menu items only queue commands, never touch the renderer.
        self._build_gizmo_popup()
        # Workpiece picker: viewport-scope window so it can use the workbench
        # theme instead of DearPyGui's unstyled native file dialog.
        self._build_part_import_dialog()
        # Root-scope value registry for the active right-panel page; must exist
        # before any page is built (a window child cannot own a registry).
        self._init_paged_tabs()

        geo = self._geometry()
        with dpg.window(**self._main_window_kwargs()):
            # ---- top chrome: one icon toolbar, then the plan banner --------
            # High-frequency verbs live on the toolbar with a tooltip; the
            # menu bar keeps only the low-frequency ones.  The old build put
            # every command in the menu bar, so the two things an operator does
            # all day (import a part, replan) were both a dropdown away.
            self._build_toolbar()
            # Numbered workflow band (reference-HMI process rail): the second
            # fixed row of the top chrome; the live chrome measurement reads
            # body_row's offset, so the extra 34 px are absorbed automatically.
            self._build_workflow_bar()
            self._build_status_banner()
            self._build_side_toggle()
            with dpg.group(horizontal=True, tag="body_row"):
                # ---- left: fixed tool rail, then the scene tree -----------
                with dpg.child_window(
                    tag="tool_rail",
                    width=geo.rail_w,
                    height=geo.body_h,
                    border=False,
                    no_scrollbar=True,
                ):
                    self._build_tool_rail(geo.body_h)
                self._build_tree_panel(width=geo.tree_w, height=geo.body_h)
                # Draggable separator: tree | scene. It replaces the bare
                # item-spacing gap, so the pure layout bills one ``GAP`` plus
                # this width for each visible side column.
                dpg.add_child_window(
                    tag="tree_splitter",
                    width=_SPLITTER_W,
                    height=geo.body_h,
                    border=True,
                    no_scrollbar=True,
                )
                self._apply_item_theme("tree_splitter", "studio_theme_splitter")
                # ---- centre: the 3D canvas --------------------------------
                with dpg.child_window(
                    label="3D 场景",
                    tag="scene_panel",
                    width=geo.scene_w,
                    height=geo.body_h,
                    border=False,
                ):
                    self._caption_font(
                        dpg.add_text(
                            "工件 / 标志点 / Tracker / 末端 Scanner / 轨迹 / URDF 机械臂"
                            "（左键旋转 · 中键拖拽平移 · 滚轮缩放 · F8 复位）",
                            tag="scene_hint",
                            wrap=geo.scene_w - 28,
                        )
                    )
                    # Viewport telemetry (reference HMI's lower-left TCP
                    # readout): ASCII-only so the whole line sits on the
                    # mono face.  Updated by _sync_scene_telemetry; adds one
                    # caption row to the measured scene chrome above the
                    # render.
                    telemetry = dpg.add_text(
                        "TCP X:-- Y:-- Z:-- mm | STN -/- | FID --",
                        tag="scene_telemetry",
                    )
                    self._mono_font(telemetry)
                    self._apply_item_theme(telemetry, "studio_theme_status_dim")
                    # size= is the renderer's 1440x900 aspect; the width limit
                    # is recomputed whenever the client area changes.
                    dpg.add_image(
                        "studio_scene_tex",
                        tag="scene_image",
                        width=geo.image_w,
                        height=geo.image_h,
                    )
                    # Empty state: a real affordance in the middle of the
                    # viewport instead of the sentence "工件：未导入" buried in
                    # a side panel.  A child window is the only DPG container
                    # that can be positioned absolutely inside another one.
                    self._build_empty_state(geo)
                    # Transport floats over the bottom centre of the render:
                    # a capsule, not four loose buttons glued to the grid.  It
                    # is absolutely positioned by _sync_transport so the canvas
                    # keeps every pixel the old in-flow footer consumed.
                    with dpg.child_window(
                        tag="transport_capsule",
                        width=360,
                        height=44,
                        border=False,
                        no_scrollbar=True,
                    ):
                        self._apply_item_theme(
                            "transport_capsule", "studio_theme_capsule"
                        )
                        with dpg.group(horizontal=True, tag="scene_footer"):
                            dpg.add_button(
                                label="‹", tag="btn_prev_station",
                                callback=lambda: self._apply(
                                    {"kind": "station", "value": -1}
                                ), width=44,
                            )
                            dpg.add_button(
                                label="» 播放", tag="btn_play",
                                callback=self._toggle_playback, width=92,
                            )
                            dpg.add_button(
                                label="›", tag="btn_next_station",
                                callback=lambda: self._apply(
                                    {"kind": "station", "value": 1}
                                ), width=44,
                            )
                            self._caption_font(
                                dpg.add_text("站点 —", tag="scene_station_text")
                            )
                            dpg.add_spacer(width=8)
                            back = dpg.add_button(
                                label="← 返回 3D 场景", tag="btn_capture_back",
                                callback=lambda: self._queue_command("capture_back"),
                                width=170,
                            )
                            if dpg.configure_item is not None:
                                dpg.configure_item(back, show=False)
                    # Frozen tracker-pair chrome floats at the *top centre* of
                    # the canvas -- the first place the eye lands after a
                    # double-click promotes the stereo pair.  Toggles re-render
                    # the pair in place, so they can never exit the view.
                    with dpg.child_window(
                        tag="freeze_bar",
                        width=_FREEZE_BAR_W,
                        height=_FREEZE_BAR_H,
                        border=True,
                        no_scrollbar=True,
                    ):
                        self._apply_item_theme("freeze_bar", "studio_theme_freeze_bar")
                        with dpg.group(horizontal=True, tag="freeze_bar_row"):
                            freeze_title = dpg.add_text(
                                "Tracker 叠加", tag="freeze_bar_title",
                                color=studio_ui.tone_text(studio_ui.TAB_TONES["视图"]),
                            )
                            dpg.add_button(
                                label="标志点 ● 开", tag="btn_freeze_markers",
                                callback=lambda: self._queue_freeze_bar_command("freeze_markers"),
                                width=176, height=_FREEZE_BAR_H - 20,
                            )
                            dpg.add_button(
                                label="编号 ● 开", tag="btn_freeze_ids",
                                callback=lambda: self._queue_freeze_bar_command("freeze_ids"),
                                width=150, height=_FREEZE_BAR_H - 20,
                            )
                        if dpg.configure_item is not None:
                            dpg.configure_item("freeze_bar", show=False)
                    # Single shared matched-ID table.  Only visible while a
                    # Tracker pair is enlarged; the row number and the marker
                    # ID use distinct palette colours so the table's序号 can
                    # never be mistaken for a marker's own detection number.
                    with dpg.child_window(
                        tag="matched_table",
                        width=_MATCHED_TABLE_W,
                        height=_MATCHED_TABLE_H,
                        border=True,
                        no_scrollbar=False,
                    ):
                        self._apply_item_theme("matched_table", "studio_theme_terminal")
                        title = dpg.add_text(
                            "匹配标志点 · 双目共用一份", tag="matched_table_title"
                        )
                        self._apply_item_theme(title, "studio_theme_status_dim")
                        with dpg.table(
                            tag="matched_table_rows",
                            header_row=True,
                            borders_innerH=False,
                            borders_innerV=False,
                            borders_outerH=False,
                            borders_outerV=False,
                            scrollY=True,
                            height=_MATCHED_TABLE_H - 38,
                        ):
                            dpg.add_table_column(label="序号", width_fixed=True, init_width_or_weight=58)
                            dpg.add_table_column(label="标志点", width_fixed=True, init_width_or_weight=96)
                            dpg.add_table_column(label="左目#", width_fixed=True, init_width_or_weight=84)
                            dpg.add_table_column(label="右目#", width_fixed=True, init_width_or_weight=84)
                        if dpg.configure_item is not None:
                            dpg.configure_item("matched_table", show=False)
                    # Pose-score HUD: floats over the canvas' top-left corner,
                    # opposite the navigation cube, and is the *first* widget in
                    # the viewport that answers "is this pose any good".  Always
                    # present: the headline and the four dimensions are visible
                    # without a click; the evidence lines and the alert list are
                    # one toggle away.
                    self._build_score_hud(geo)
                # Draggable separator: scene | controls.
                dpg.add_child_window(
                    tag="panel_splitter",
                    width=_SPLITTER_W,
                    height=geo.body_h,
                    border=True,
                    no_scrollbar=True,
                )
                self._apply_item_theme("panel_splitter", "studio_theme_splitter")
                # ---- right: grouped property panel + pinned primary action --
                with dpg.child_window(
                    label="控制面板",
                    tag="control_panel",
                    width=geo.panel_w,
                    height=geo.body_h,
                    border=True,
                ):
                    # The tab content is taller than the panel on small screens;
                    # a scrollable wrapper keeps every row reachable instead of
                    # clipping the last widgets (the old fixed 540x700 panel did).
                    paged = bool(getattr(self, "_paged_tabs", False))
                    if paged:
                        # Fixed above the scroll area: the page switch never
                        # scrolls away with the content it switches.
                        self._build_tab_selector()
                    with dpg.child_window(
                        tag="control_scroll",
                        width=geo.panel_w - 24,
                        height=self._joint_scroll_height(geo),
                        border=False,
                    ):
                        with (
                            contextlib.nullcontext()
                            if paged
                            else dpg.tab_bar(
                                tag="studio_tabs", draw_selected_overline=True
                            )
                        ):
                            self._build_planning_tab()
                            self._build_simulation_tab()
                            self._build_view_tab()
                            self._build_capture_tab()
                            self._build_urdf_tab()
                            self._build_kinematics_tab()
                            self._build_diagnostic_tab()
                    # Always-visible teach pendant: outside the tab bar and
                    # outside its scroll area, so a joint is one drag away no
                    # matter which tab is open.
                    self._build_joint_dock(geo)
                    self._build_joint_dock_stub()
                    # Pinned below the scroll area: "the action" never scrolls
                    # out of reach no matter which tab is open.
                    self._build_action_bar(geo)
            # ---- bottom: draggable separator above the feed dock ----------
            dpg.add_child_window(
                tag="dock_splitter",
                width=max(320, geo.window_w - 2 * studio_layout.WINDOW_PAD),
                height=_SPLITTER_H,
                border=True,
                no_scrollbar=True,
                show=False,
            )
            self._apply_item_theme("dock_splitter", "studio_theme_splitter")
            # ---- bottom: checkable multi-view feed dock, collapsed by default
            # Any 1-4 feeds can be checked in the dock header and are shown
            # side by side; "no feed checked" collapses the dock completely.
            with dpg.child_window(
                tag="preview_dock",
                height=0,
                border=True,
                no_scrollbar=True,
                show=False,
            ):
                self._apply_item_theme("preview_dock", "studio_theme_dock")
                # No tab bar: the four feeds are checkable in the dock header
                # so any combination can be on screen at once (see
                # _build_preview_windows / _arrange_previews).
                self._build_preview_windows()
            # ---- bottom chrome: one fixed status bar -----------------------
            self._build_status_bar(geo)

        # Detached preview window: created after the workspace so it floats
        # above it, before the help/console windows so those still open on top.
        self._build_preview_popout()
        self._build_help_window()
        self._build_console_window()
        self._build_error_drawer()
        self._build_trajectory_popups()
        # Apply the initial geometry so a narrow first frame already hides the
        # columns it collapsed instead of drawing a zero-width border.
        self._apply_geometry(geo)
        sync_tree = getattr(self, "_sync_tree_selection", None)
        if sync_tree is not None:  # bare test workspaces may not build the tree
            sync_tree()
        rebuild_tp = getattr(self, "_rebuild_trajectory_tree", None)
        if rebuild_tp is not None:  # populate 轨迹点 rows for the startup payload
            rebuild_tp()
        # Deep link for automated runs: open with the log already visible, the
        # same way INSPECT_STUDIO_TAB opens a ribbon page.
        if os.environ.get("INSPECT_STUDIO_CONSOLE", "").strip().lower() in (
            "1", "true", "yes", "on",
        ):
            self._console_visible = True
            dpg.configure_item("console_window", show=True)
        # Optional deep link used by automation and kiosk setups, e.g.
        # INSPECT_STUDIO_TAB=运动学 opens straight into the teach pendant.
        startup_tab = os.environ.get("INSPECT_STUDIO_TAB", "").strip()
        if startup_tab in _TAB_TAGS:
            dpg.set_value("studio_tabs", _TAB_TAGS[startup_tab])
        if getattr(self, "_paged_tabs", False):
            # Light the selector for the page that is open at start-up (the
            # per-frame poll only reacts to a *change* of the active page).
            self._apply_tab_page(str(dpg.get_value("studio_tabs") or "tab_planning"))

    # ------------------------------------------------------------------
    # Shell pieces: toolbar, tool rail, action bar, status bar, empty state
    # ------------------------------------------------------------------
    def _add_tip(self, item: Any, text: str) -> None:
        """Attaches a one-line tooltip.  Floating hints beat caption rows."""
        dpg = self.dpg
        if not text:
            return
        maker = getattr(dpg, "tooltip", None) or getattr(dpg, "add_tooltip", None)
        if maker is None:  # pragma: no cover - very old DPG build
            return
        try:
            with maker(item):
                dpg.add_text(text)
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _apply_item_theme(self, item: Any, theme_tag: str) -> None:
        """Binds a per-item theme (primary / switch / rail / disabled)."""
        binder = getattr(self.dpg, "bind_item_theme", None)
        if binder is None or item is None:  # pragma: no cover - old DPG build
            return
        try:
            binder(item, theme_tag)
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _caption_font(self, item: Any) -> None:
        """Binds the caption tier to a secondary readout (hints, evidence).

        The type scale is what separates "what I must read" from "what I can
        consult": a hint at body size competes with the values it explains.
        Silently skipped when the aux font could not be created.
        """
        binder = getattr(self.dpg, "bind_item_font", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if binder is None or item is None:  # pragma: no cover - old DPG build
            return
        if exists is not None and not exists("studio_cjk_font_aux"):
            return
        try:
            binder(item, "studio_cjk_font_aux")
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _mono_font(self, item: Any) -> None:
        """Binds the numeric face to one value widget (silently optional)."""
        binder = getattr(self.dpg, "bind_item_font", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if binder is None or item is None:
            return
        if exists is not None and not exists("studio_mono_font"):
            return
        try:
            binder(item, "studio_mono_font")
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _toolbar_divider(self) -> None:
        """1 px hairline between toolbar groups, not another 14 px gap."""
        dpg = self.dpg
        spacer = getattr(dpg, "add_spacer", None)
        if spacer is not None:
            spacer(width=8)
        line = dpg.add_button(label="", width=1, height=20)
        self._apply_item_theme(line, "studio_theme_divider")
        if spacer is not None:
            spacer(width=8)

    def _toolbar_button(
        self,
        label: str,
        tag: str,
        callback: Callable[[], Any],
        tip: str = "",
        width: int = 0,
        theme: Optional[str] = None,
    ) -> Any:
        """One toolbar verb: glyph+word label, tooltip, optional accent fill."""
        kwargs: Dict[str, Any] = {"label": label, "tag": tag, "callback": callback}
        if width:
            kwargs["width"] = int(width)
        item = self.dpg.add_button(**kwargs)
        if theme:
            self._apply_item_theme(item, theme)
        self._add_tip(item, tip)
        return item

    def _build_toolbar(self) -> None:
        """Global commands only, grouped with hairline dividers.

        The toolbar carries what applies to the whole session -- file, view,
        playback and auxiliary overlays.  Workflow verbs (replan, capture)
        live in the right panel so the top row never duplicates the panel.
        """
        dpg = self.dpg
        with dpg.group(horizontal=True, tag="studio_toolbar"):
            # -- file group ------------------------------------------------
            self._toolbar_button(
                "↑ 导入工件", "btn_tb_import", self._on_import_part,
                "导入 STL / OBJ / PLY / STEP / IGES 工件（F7）",
            )
            self._toolbar_divider()  # file | view

            def preset_callback(name: str) -> Callable[[], Any]:
                """Zero-argument callback bound to one preset.

                DearPyGui inspects a callback's signature and passes ``sender``
                to any callable that declares a positional parameter -- even
                one with a default.  A ``lambda p=preset: ...`` therefore got
                the button tag as ``p``, silently falling back to iso: 顶视 /
                正视 looked dead.  A closure with no parameters receives no
                sender and keeps the bound name.
                """
                def callback() -> None:
                    self._preset(name)
                return callback

            # -- view group: cube presets with glyph + label ---------------
            for glyph, label, preset in (
                ("◇", "等轴", "iso"), ("□", "顶视", "top"), ("◆", "正视", "front")
            ):
                self._toolbar_button(
                    f"{glyph} {label}", f"btn_tb_view_{preset}",
                    preset_callback(preset),
                    f"{label}视角（标准 ViewCube 方向，F8 复位为等轴）", width=78,
                )
            # The dock hides itself when the last feed is unchecked; this
            # always-visible dropdown is the way back to it.  No tooltip here:
            # the button owns a popup, and two popup kinds on one item fight
            # for the same ImGui popup id.
            self._toolbar_button(
                "▽ 预览", "btn_tb_previews", lambda: None, "", width=78,
            )
            self._build_preview_picker("btn_tb_previews")
            self._toolbar_divider()  # view | playback

            # -- simulation playback group (mirrors the canvas capsule) ----
            self._toolbar_button(
                "‹", "btn_tb_prev",
                lambda: self._apply({"kind": "station", "value": -1}),
                "上一测量站（同步 3D 视口播放条）", width=38,
            )
            self._toolbar_button(
                "» 播放", "btn_tb_play", self._toggle_playback,
                "播放 / 暂停站点轨迹（F9）", width=76,
            )
            self._toolbar_button(
                "›", "btn_tb_next",
                lambda: self._apply({"kind": "station", "value": 1}),
                "下一测量站（同步 3D 视口播放条）", width=38,
            )
            self._toolbar_divider()  # playback | auxiliary

            # -- auxiliary group ------------------------------------------
            # Marker-ID overlay switch. It stays in this row: the view tab
            # documents it, and T29 pins the placement.
            dpg.add_checkbox(
                label="标志点编号",
                tag="chk_marker_ids_toolbar",
                default_value=self.state.show_marker_ids,
                callback=lambda _s, v: self._apply(
                    {"kind": "marker_ids", "value": bool(v)}
                ),
            )
            self._toolbar_button(
                "日志", "btn_tb_console", lambda: self._toggle_console(),
                "Console 运行日志（F2）", width=64,
            )
            self._toolbar_button(
                "帮助", "btn_tb_help", self._show_help, "帮助与快捷键（F1）", width=64,
            )

    def _build_preview_picker(self, parent: Any) -> None:
        """Popup attached to the toolbar 预览 button.

        The bottom dock collapses when the last of its four feed checkboxes is
        unchecked (the canvas takes the height back).  The 视图 menu and the
        视图 tab can reopen a feed, but they are easy to miss once the dock is
        gone; this dropdown stays visible in the toolbar the whole time and
        carries the same four switches plus 全部打开 / 收起全部.
        """
        dpg = self.dpg
        popup = getattr(dpg, "popup", None)
        if popup is None:  # pragma: no cover - fake/legacy DPG
            return
        try:
            with popup(
                parent,
                mousebutton=getattr(dpg, "mvMouseButton_Left", 1),
                tag="preview_picker",
            ):
                dpg.add_text("传感器预览", tag="preview_picker_title")
                for name, text in _PREVIEW_TITLES.items():
                    dpg.add_checkbox(
                        label=text,
                        tag=f"pick_view_{name}",
                        default_value=bool(self.state.views.get(name, False)),
                        callback=self._on_dock_view_toggle,
                        user_data=name,
                    )
                with dpg.group(horizontal=True, tag="preview_picker_actions"):
                    dpg.add_button(
                        label="全部打开",
                        tag="btn_pick_views_all",
                        callback=lambda: self._queue_command("views:all"),
                    )
                    dpg.add_button(
                        label="收起全部",
                        tag="btn_pick_views_none",
                        callback=lambda: self._queue_command("views:none"),
                    )
                dpg.add_text(
                    "停靠条收起后，在此重新勾选即可打开",
                    tag="preview_picker_hint",
                )
        except Exception:  # pragma: no cover - DPG build without popup support
            pass

    def _build_workflow_bar(self) -> None:
        """Numbered process rail under the toolbar, plus readiness lamps.

        Modeled on the reference industrial HMI shell (``01 加电启动 → 10
        任务交付`` across the top): the operator always sees where he is in
        the process, and one click jumps to the tab that owns the step.  The
        four lamps at the right end answer "is the system ready to plan"
        without opening the diagnostics tab.  Buttons only queue (``wf:``);
        pump() owns the tab switch, and :meth:`_sync_workflow_bar` repaints
        the active step + lamp tones once per frame.
        """
        dpg = self.dpg
        with dpg.group(horizontal=True, tag="workflow_bar"):
            for step_id, number, label, tab in studio_ui.WORKFLOW_STEPS:
                btn = dpg.add_button(
                    label=f"{number} {label}",
                    tag=f"btn_wf_{step_id}",
                    callback=lambda _s, _v, s=step_id: self._queue_command(
                        f"wf:{s}"
                    ),
                )
                self._apply_item_theme(btn, "studio_theme_ghost")
                self._add_tip(btn, f"打开「{tab}」页：{label}")
            add_spacer = getattr(dpg, "add_spacer", None)
            if add_spacer is not None:
                add_spacer(tag="workflow_lamp_gap", width=0)
            lamp_tips = {
                "arm": "机械臂就绪：URDF 已载入（有连杆）",
                "part": "工件就绪：已导入工件网格",
                "plan": "规划就绪：最近一次规划已给出覆盖率",
                "gate": "轨迹门禁：仿真轨迹有效性（红=无效）",
            }
            for lamp_key, lamp_label in studio_ui.WORKFLOW_LAMPS:
                lamp = dpg.add_text(
                    f"● {lamp_label}",
                    tag=f"wf_lamp_{lamp_key}",
                    color=studio_ui.PALETTE["text_muted"],
                )
                self._caption_font(lamp)
                self._add_tip(lamp, lamp_tips.get(lamp_key, lamp_label))

    def _open_tab(self, label: str, hint: str = "") -> None:
        """Switches the visible tab and records it (pump thread only)."""
        tag = _TAB_TAGS.get(str(label))
        if tag and self.dpg.set_value is not None:
            self.dpg.set_value("studio_tabs", tag)
        self.state.active_tab = str(label)
        if hint:
            self._status_hint = hint

    def _sync_workflow_bar(self) -> None:
        """Marks the active workflow step and repaints the readiness lamps.

        The active step uses the same accent-tinted fill as the active rail
        tool (no new hue); the step numbers carry the process, the fill only
        confirms it.  Lamp tones come from
        :func:`studio_ui.workflow_lamp_states` (pure state -> data).
        """
        binder = getattr(self.dpg, "bind_item_theme", None)
        configure = getattr(self.dpg, "configure_item", None)
        if binder is None:
            return
        active = studio_ui.workflow_step_for_tab(
            str(getattr(self.state, "active_tab", "") or "")
        )
        for step_id, _number, _label, _tab in studio_ui.WORKFLOW_STEPS:
            theme = (
                "studio_theme_rail_active"
                if step_id == active
                else "studio_theme_ghost"
            )
            try:
                binder(f"btn_wf_{step_id}", theme)
            except Exception:  # pragma: no cover - band not built
                pass
        tone_colors = {
            "ok": "ok",
            "warn": "warn",
            "error": "error",
            "idle": "text_muted",
        }
        tones = dict(
            studio_ui.workflow_lamp_states(self.state, getattr(self, "payload", {}))
        )
        for lamp_key, _label in studio_ui.WORKFLOW_LAMPS:
            tone = tones.get(lamp_key, "idle")
            if configure is None:
                continue
            try:
                configure(
                    f"wf_lamp_{lamp_key}",
                    color=studio_ui.PALETTE[tone_colors.get(tone, "text_muted")],
                )
            except Exception:  # pragma: no cover - band not built
                pass

    def _build_tool_rail(self, height: int) -> None:
        """Vertical tool strip: the primary interaction surface.

        Selection, the two gizmo modes and the view presets used to be scattered
        between the canvas footer and the control panel's tabs; on the rail they
        are one glance and one click away, and they never scroll out of view.
        Labels are single glyphs with tooltips -- two CJK glyphs clip at this
        width.
        """
        dpg = self.dpg
        dpg.add_text("工具", tag="rail_title")
        for ident, glyph, tip, command in studio_ui.TOOL_RAIL:
            item = dpg.add_button(
                label=glyph,
                tag=f"rail_{ident}",
                width=studio_ui.RAIL_W - 16,
                height=34,
                callback=self._on_rail_click,
                user_data=command,
            )
            self._apply_item_theme(item, "studio_theme_rail")
            self._add_tip(item, tip)

    def _on_rail_click(self, _sender: Any = None, _app_data: Any = None, command: Any = None) -> None:
        """Rail buttons only queue; the pump runs the command."""
        if not command:
            return
        self._queue_command(f"rail:{command}")

    def _ensure_gizmo_target_visible(self) -> None:
        """Restores the layer of the current gizmo target when it is hidden.

        Clicking 平移手柄 / 旋转手柄 (or the right-click Gizmo entries) promises a
        visible, grabbable handle.  The default target is the Scanner; when the
        operator hid "末端工具 / Scanner" (or Tracker / 工件) in the scene tree,
        ``_gizmo_frame()`` returns None and the canvas shows no handles at all,
        which reads as "the handle tools are unusable".  They just asked to
        manipulate the object, so bring that single layer back and say so.
        """
        target = str(getattr(self.state, "gizmo_target", "scanner") or "scanner")
        layers = getattr(self.state, "layers", None) or {}
        layer = target if target in ("scanner", "tracker", "workpiece") else ""
        if not layer or bool(layers.get(layer, True)):
            return
        self._apply({"kind": "layer", "name": layer, "value": True})
        label = {
            "scanner": "末端 Scanner",
            "tracker": "Tracker 双目",
            "workpiece": "工件",
        }.get(target, target)
        self._status_hint = f"已恢复被隐藏的 {label} 图层并启用 Gizmo 手柄"

    def _run_rail_command(self, command: str) -> None:
        """Executes one rail command (called from pump only)."""
        if command == "select_mode":
            # The rail's three interaction tools are exclusive: 选择 puts the
            # manipulator handles away and lights the select button, → / ◌
            # bring the handles back in the wanted mode.  (Previously this
            # only cleared the selection while the gizmo stayed armed, so the
            # select button could never be "selected" and → looked stuck.)
            self._apply({"kind": "gizmo_toggle", "value": False})
            self._status_hint = "选择模式：点击模型选中（Gizmo 手柄已收起）"
        elif command == "gizmo_translate":
            self._apply({"kind": "gizmo_mode", "value": "translate"})
            self._apply({"kind": "gizmo_toggle", "value": True})
            self._ensure_gizmo_target_visible()
        elif command == "gizmo_rotate":
            self._apply({"kind": "gizmo_mode", "value": "rotate"})
            self._apply({"kind": "gizmo_toggle", "value": True})
            self._ensure_gizmo_target_visible()
        elif command == "focus_selection":
            node = str(getattr(self.state, "selected", "") or "")
            layer = next(
                (item[2] for item in studio_state.SCENE_TREE if item[0] == node), ""
            )
            names = [
                name
                for name in (getattr(self, "_prop_boxes", None) or {})
                if layer and _layer_group(name) == layer
            ]
            if not names:
                self._status_hint = "聚焦：请先在场景树或画布中选中一个对象"
            else:
                lows = np.array([self._prop_boxes[n][0] for n in names], dtype=float)
                highs = np.array([self._prop_boxes[n][1] for n in names], dtype=float)
                self._center = 0.5 * (lows.min(axis=0) + highs.max(axis=0))
                self._center_home = np.asarray(self._center, dtype=float).copy()
                diagonal = float(np.linalg.norm(highs.max(axis=0) - lows.min(axis=0)))
                self._distance = max(
                    _MIN_FOCUS_DISTANCE_MM,
                    min(_MAX_FOCUS_DISTANCE_MM, diagonal * 2.2),
                )
                self._scene_dirty = True
                self._status_hint = f"已聚焦：{layer}"
        elif command.startswith("preset_"):
            self._preset(command[len("preset_"):])
        elif command == "play":
            self._toggle_playback()
        elif command in ("prev_station", "next_station"):
            self._apply(
                {"kind": "station", "value": -1 if command == "prev_station" else 1}
            )
        self._refresh_labels()

    def _sync_rail_modes(self) -> None:
        """Lights up the rail button of the active tool.

        The rail is an exclusive tool group: 选择 while the gizmo is off,
        otherwise 平移手柄 / 旋转手柄 for the armed mode.  A tool button that
        never changes when its mode changes forces the operator to watch the
        canvas to know which tool is armed.  The active fill is decided by
        :func:`studio_ui.rail_active_commands` (pure data), so builder and
        refresh path cannot drift apart.
        """
        binder = getattr(self.dpg, "bind_item_theme", None)
        if binder is None:
            return
        try:
            active = set(studio_ui.rail_active_commands(self.state))
        except Exception:  # pragma: no cover - state not ready yet
            return
        for ident, _glyph, _tip, command in studio_ui.TOOL_RAIL:
            theme = (
                "studio_theme_rail_active"
                if command in active
                else "studio_theme_rail"
            )
            try:
                binder(f"rail_{ident}", theme)
            except Exception:  # pragma: no cover - rail not built
                pass

    def _build_action_bar(self, geo: Any) -> None:
        """Pinned primary action: progress strip + the one accent button.

        "开始规划" is the only command that changes the plan, and it used to sit
        in the middle of a scrolling form where a wheel or a tab switch could
        hide it.  It is now a fixed row under the panel, with the progress
        strip directly above it so a long plan has somewhere to report.
        """
        dpg = self.dpg
        width = max(180, int(getattr(geo, "panel_w", 400)) - 44)
        # A plain group, not a child window: a child window insets its content
        # by the theme's 8 px window padding, and the three rows (progress,
        # button, state line) plus that padding did not fit the pinned band --
        # the state line was clipped exactly when a plan was running.
        with dpg.group(tag="action_bar"):
            dpg.add_progress_bar(
                tag="plan_progress",
                default_value=0.0,
                width=width,
                height=6,
                show=False,
            )
            with dpg.group(horizontal=True, tag="plan_sync_row"):
                dpg.add_text(
                    "●", tag="plan_sync_dot", color=studio_ui.PALETTE["ok"]
                )
                caption = dpg.add_text(
                    "等待指定工件并规划", tag="plan_bar_state", wrap=max(120, width - 28)
                )
                self._caption_font(caption)
                self._apply_item_theme(caption, "studio_theme_status_dim")
            btn = dpg.add_button(
                label="开始规划   [F5]",
                tag="btn_replan_primary",
                width=width,
                height=40,
                callback=self._request_replan,
            )
            self._apply_item_theme(btn, "studio_theme_primary")

    def _build_status_bar(self, geo: Any) -> None:
        """The one fixed status line, at the very bottom of the window.

        Severity is carried by a coloured dot *and* the wording, so the state
        survives a colour-blind operator.  Order is deliberate: state on the
        left, then the error chip and the hint pushed to the right edge by a
        measured spacer (:meth:`_sync_status_row`).  Nothing here wraps -- a
        wrapped hint silently doubles the row and eats canvas height.
        """
        dpg = self.dpg
        palette = studio_ui.PALETTE
        with dpg.child_window(
            tag="status_bar", height=studio_ui.STATUS_BAR_H, border=False, no_scrollbar=True
        ):
            with dpg.group(horizontal=True, tag="status_row"):
                echo = dpg.add_text("", tag="status_banner_echo")
                self._caption_font(echo)
                # Legacy merged readout: still written for tests / contracts,
                # never painted (the capsules below carry the operator view).
                dpg.add_text("●", tag="status_dot", color=palette["ok"], show=False)
                state_text = dpg.add_text(
                    "状态：初始化", tag="studio_status", show=False
                )
                self._apply_item_theme(state_text, "studio_theme_status_dim")
                # -- independent status capsules ---------------------------
                for key, label, cap_w in _STATUS_CAPSULES:
                    with dpg.child_window(
                        tag=f"status_cap_{key}",
                        width=cap_w,
                        height=28,
                        border=False,
                        no_scrollbar=True,
                    ):
                        self._apply_item_theme(
                            f"status_cap_{key}", "studio_theme_status_capsule"
                        )
                        with dpg.group(
                            horizontal=True, tag=f"status_cap_row_{key}"
                        ):
                            dot = dpg.add_text(
                                "●",
                                tag=f"status_cap_dot_{key}",
                                color=palette["text_muted"],
                            )
                            self._caption_font(dot)
                            capt = dpg.add_text(label)
                            self._caption_font(capt)
                            val = dpg.add_text(
                                "—", tag=f"status_cap_val_{key}"
                            )
                            # Values include Chinese words (未规划/已同步/…);
                            # Consolas has no CJK glyphs and DPG would paint
                            # them as "?", so this label stays on the CJK
                            # caption font.
                            self._caption_font(val)
                        self._add_tip(
                            f"status_cap_{key}",
                            _STATUS_CAPSULE_TIPS.get(key, label),
                        )
                add_spacer = getattr(dpg, "add_spacer", None)
                if add_spacer is not None:
                    add_spacer(tag="status_gap", width=0)
                dpg.add_button(
                    label="● 无错误",
                    tag="btn_error_chip",
                    width=_ERROR_CHIP_W,
                    show=False,
                    callback=lambda: self._queue_command("errors"),
                )
                # Keeps the hint pinned when the chip is hidden: the slot is
                # reserved either way, so the hint never jumps sideways.
                if add_spacer is not None:
                    add_spacer(tag="status_chip_gap", width=0)
                hint_item = dpg.add_text("", tag="studio_hint")
                self._caption_font(hint_item)
                self._apply_item_theme(hint_item, "studio_theme_status_dim")

    def _sync_status_tone(self, pending: bool) -> None:
        """Colours the status dot: amber while parameters are out of sync.

        The wording already says "▲ 参数未同步"; the dot adds the second
        channel so the state is visible without reading the whole line.
        """
        configure = getattr(self.dpg, "configure_item", None)
        if configure is None or not self._has_item("status_dot"):
            return
        palette = studio_ui.PALETTE
        tone = palette["warn" if pending else "ok"]
        for tag in ("status_dot", "plan_sync_dot"):
            if not self._has_item(tag):
                continue
            try:
                configure(tag, color=tone)
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        if self._has_item("plan_bar_state") and not getattr(self, "_replan_future", None):
            try:
                configure("plan_bar_state", color=tone)
            except Exception:  # pragma: no cover - depends on DPG build
                pass

    def _sync_status_capsules(self, pending: bool) -> None:
        """Writes the six independent bottom-bar capsules.

        Each capsule pairs a semantic dot colour with its own short value, so
        "coverage" and "sync" can disagree (coverage green, sync amber) without
        forcing a single sentence tone.  Missing widgets are skipped, which
        keeps the lightweight test doubles working.
        """
        configure = getattr(self.dpg, "configure_item", None)
        if configure is None:
            return
        exists = getattr(self.dpg, "does_item_exist", None)
        if exists is None:
            return
        palette = studio_ui.PALETTE

        def update(tag: str, **kwargs: Any) -> None:
            try:
                if not exists(tag):
                    return
                configure(tag, **kwargs)
            except Exception:  # pragma: no cover - depends on DPG build
                pass

        coverage = (self.payload.get("coverage_payload") or {}).get(
            "global_coverage", "—"
        )
        station = (
            f"{self.state.station_index + 1}/{self.state.station_count}"
            if self.state.station_count > 0 and self.state.station_index >= 0
            else "—"
        )
        scan = self._scan_percent_text()
        fidelity = _display_label(_FIDELITY_LABELS, self.state.fidelity)
        plan_val = (
            f"{int(self.state.station_count)} 站"
            if self.state.station_count > 0
            else "未规划"
        )
        plan_tone = "ok" if self.state.station_count > 0 else "idle"
        coverage_tone = "idle" if str(coverage) in ("", "—") else "ok"
        station_tone = (
            "ok"
            if self.state.station_count > 0 and self.state.station_index >= 0
            else "idle"
        )
        sync_tone = "warn" if pending else "ok"
        sync_val = "▲ 未同步" if pending else "√ 已同步"
        if scan == "关":
            scan_tone = "idle"
        elif scan in ("—", "不可用"):
            scan_tone = "warn" if scan == "不可用" else "idle"
        else:
            scan_tone = "ok"
        rows = (
            ("plan", plan_val, plan_tone),
            ("coverage", str(coverage), coverage_tone),
            ("fidelity", fidelity, "info"),
            ("station", station, station_tone),
            ("sync", sync_val, sync_tone),
            ("scan", scan, scan_tone),
        )
        compact = self._status_row_compact()
        for key, value, tone in rows:
            update(f"status_cap_val_{key}", value=value)
            update(
                f"status_cap_val_{key}",
                color=palette["warn"] if tone == "warn" else palette["text_dim"],
            )
            update(
                f"status_cap_dot_{key}",
                color=palette.get(tone, palette["text_muted"]),
            )
            if key in ("fidelity", "scan"):
                update(f"status_cap_{key}", show=not compact)
        update("status_banner_echo", show=not compact)

    def _sync_status_row(self) -> None:
        """Pins the hint to the right edge of the status row by measurement.

        DearPyGui has no right-aligned layout, and a fixed wrap width either
        leaves a hole in the middle or pushes the hint off the row.  Both texts
        are therefore unwrapped and *measured*, and one spacer absorbs the
        remainder.  Called from every place that changes either text or the
        client width, so the row re-settles within a frame of any change.
        """
        configure = getattr(self.dpg, "configure_item", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if configure is None:
            return
        for tag in ("status_gap", "status_chip_gap"):
            if exists is not None and not exists(tag):
                return
        inner = max(
            240, int(self._geometry().window_w) - 4 * studio_layout.WINDOW_PAD_X
        )
        getter = getattr(self.dpg, "get_item_rect_size", None)

        def measured(tag: str, fallback: int) -> int:
            if getter is None:
                return fallback
            try:
                return max(0, int(list(getter(tag))[0]))
            except Exception:  # pragma: no cover - depends on DPG build
                return fallback

        echo_w = measured("status_banner_echo", 180)
        # Capsules replace the legacy merged readout in the live build.  The
        # test double reports 0 for capsule widths, so the legacy measurement
        # path stays intact and the arithmetic contract is unchanged.
        cap_w = 0
        for key, _label, _w in _STATUS_CAPSULES:
            cap_w += measured(f"status_cap_{key}", 0)
        if cap_w > 0:
            dot_w = 0
            status_w = cap_w
        else:
            dot_w = measured("status_dot", 26)
            status_w = measured("studio_status", int(inner * 0.5))
        hint_w = measured("studio_hint", 320)
        # The chip keeps its slot even while hidden, so the hint does not jump
        # sideways the moment an error appears or is cleared.
        chip_shown = getattr(self, "_last_error", None) is not None
        chip_slot = _ERROR_CHIP_W + _ITEM_SPACING_X
        gap = (
            inner - echo_w - dot_w - status_w - chip_slot - hint_w
            - 5 * _ITEM_SPACING_X
        )
        try:
            configure("status_gap", width=int(max(_ITEM_SPACING_X, gap)))
            configure("status_chip_gap", width=0 if chip_shown else chip_slot)
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _status_row_compact(self) -> bool:
        """Whether the client is too narrow for the long-form status row."""
        return int(self._geometry().window_w) < _STATUS_ROW_COMPACT_W

    def _status_text(self, pending: bool) -> str:
        """One-line state summary: coverage, fidelity, station, sync, reach.

        URDF link count and the part name used to sit here too; both are
        visible in the tree and the inspector, and carrying them pushed the
        line long enough to wrap on a 1080p client.
        """
        coverage = (self.payload.get("coverage_payload") or {}).get(
            "global_coverage", "—"
        )
        # A-13: no measurement stations yet -> show an em dash, not "0/0".
        station = (
            f"{self.state.station_index + 1}/{self.state.station_count}"
            if self.state.station_count > 0 and self.state.station_index >= 0
            else "—"
        )
        turntable = (
            f" | 转台 {float(getattr(self.state, 'turntable_angle_deg', 0.0)):.0f}°"
            if getattr(self.state, "turntable_enabled", False)
            else ""
        )
        head = (
            f"覆盖率 {coverage} | 档位 "
            f"{_display_label(_FIDELITY_LABELS, self.state.fidelity)} | 站点 {station}"
            f"{turntable} | {'▲ 参数未同步' if pending else '√ 参数已同步'}"
        )
        if self._status_row_compact():
            return head
        return f"{head} | 可扫面 {self._scan_percent_text()}"

    def _note_hint_change(self, now_text: str = "") -> None:
        """Stamps the wall-clock time the current hint appeared.

        The status bar's hint doubles as the event line (reference HMI's
        ``[04:47:12][自动模式运行]``): a hint without a timestamp cannot tell
        *when* the state it describes happened.  Called from the refresh path
        -- the stamp freezes at the moment the hint changed, it does not tick
        with every frame.
        """
        hint = getattr(self, "_status_hint", "")
        if hint != getattr(self, "_hint_seen", object()):
            self._hint_seen = hint
            self._hint_stamp = now_text or time.strftime("%H:%M:%S")

    def _hint_text(self) -> str:
        """Hotkey crib on the right; shortened when the row cannot hold it."""
        hint = getattr(self, "_status_hint", "")
        stamp = getattr(self, "_hint_stamp", "")
        lead = f"[{stamp}] {hint} · " if hint else "就绪 · "
        if self._status_row_compact():
            return f"{lead}F1 帮助 · F5 规划 · F9 回放"
        return (
            f"{lead}F1 帮助 · F5 重新规划 · F6 取图 · F7 导入 · F8 复位 · F9 回放"
        )

    def _build_empty_state(self, geo: Any) -> None:
        """Centred "drop a model here" card over an empty canvas.

        A line of grey text in the scene tree ("工件：未导入") tells the operator
        what is missing but not what to do.  The card sits in the middle of the
        viewport where the eye already is, and its button opens the same importer
        the toolbar does.  The height is *content driven* (0): a fixed 132 px
        clipped the button on a CJK font, so the card is measured instead of
        guessed and :meth:`_sync_empty_state` centres it afterwards.
        """
        dpg = self.dpg
        card_w = min(360, max(240, int(getattr(geo, "scene_w", 800)) - 180))
        with dpg.child_window(
            tag="empty_state_card",
            width=card_w,
            height=_EMPTY_CARD_H,
            border=True,
            no_scrollbar=True,
            show=not bool(getattr(self.state, "part_path", "")),
        ):
            # Frosted card: translucent fill and a hairline edge instead of
            # the opaque black rectangle that read as a patch on the render.
            self._apply_item_theme("empty_state_card", "studio_theme_glass")
            dpg.add_text("尚未导入工件", tag="empty_title")
            self._caption_font(
                dpg.add_text(
                    "拖拽 STL / OBJ / PLY / STEP / IGES 到此处，或点下面的按钮选择文件。",
                    tag="empty_body",
                    wrap=card_w - 28,
                )
            )
            btn = dpg.add_button(
                label="选择工件文件…",
                tag="btn_empty_import",
                width=card_w - 40,
                height=34,
                callback=self._on_import_part,
            )
            # Importing is not the primary planning action.  Keep the one
            # accent fill for "开始规划"; the card button stays neutral.
            self._apply_item_theme(btn, "studio_theme_ghost")


    def _empty_card_height(self) -> int:
        """Height the empty-state card needs for its three measured children.

        Two measurements, the larger wins.  Summing the reported rect sizes
        under-measures by ~11 px on a CJK font -- DearPyGui lays text out at
        its *line height*, which is taller than the reported rect (the same
        lesson ``_measure_top_chrome`` learned the hard way), and the button
        ended up clipped at its bottom edge on every cold start.  Reading the
        button's own bottom edge is exact once the card has been laid out, so
        it is preferred whenever it is available.
        """
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        if get_size is None:
            return 0
        total = 0
        for tag in ("empty_title", "empty_body", "btn_empty_import"):
            try:
                height = int(list(get_size(tag))[1])
            except Exception:  # pragma: no cover - depends on DPG build
                return 0
            if height <= 0:
                return 0
            total += height
        rows = 3
        summed = (
            total
            + (rows - 1) * studio_layout.ITEM_SPACING_Y
            + 2 * studio_layout.WINDOW_PAD_Y
            + 4
        )
        # Exact alternative: where the last child actually ends, plus the
        # bottom padding.  A not-yet-laid-out child reports pos (0, 0), which
        # yields a value far *below* the sum -- hence max(), never replace.
        get_pos = getattr(self.dpg, "get_item_pos", None)
        if get_pos is not None:
            try:
                bottom = int(list(get_pos("btn_empty_import"))[1]) + int(
                    list(get_size("btn_empty_import"))[1]
                )
                summed = max(summed, bottom + studio_layout.WINDOW_PAD_Y + 2)
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        return summed

    def _gizmo_handles_are_visible(self) -> bool:
        """True when the armed gizmo will actually draw handles.

        The empty-state card checks this to step out of the way on a clean
        launch; a bare test workspace without kinematics raises here and is
        treated as "no handles", keeping the card centred.
        """
        if not getattr(self.state, "gizmo_enabled", True):
            return False
        try:
            return self._gizmo_frame() is not None
        except Exception:  # pragma: no cover - partially built workspace
            return False

    def _sync_empty_state(self, geo: Any) -> None:
        """Shows/hides the card and centres it on the *image*, not the panel.

        The card is positioned absolutely, so its origin is the panel's content
        origin -- which also holds the hint row.  Offsetting by a guessed 46 px
        put the card over that row on a large client.  Both the image offset and
        the card size are measured instead, so the card centres on the canvas on
        any font size and any client.
        """
        configure = getattr(self.dpg, "configure_item", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if configure is None or (exists is not None and not exists("empty_state_card")):
            return
        # An enlarged feed / capture result replaces the 3D picture, so the
        # "no workpiece yet" prompt about that picture steps aside with it.
        has_part = bool(getattr(self.state, "part_path", "")) or self._canvas_is_frozen()
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        get_pos = getattr(self.dpg, "get_item_pos", None)

        def size_of(tag: str) -> Tuple[int, int]:
            if get_size is None:
                return (0, 0)
            try:
                size = list(get_size(tag))
                return (int(size[0]), int(size[1]))
            except Exception:  # pragma: no cover - depends on DPG build
                return (0, 0)

        # Content-driven height first: the body line wraps differently with the
        # font size and the card width, so the children are measured and the
        # window is resized to hold them.  Centring then uses that same number
        # in this very pass, so the card does not drift a frame behind.
        needs = self._empty_card_height()
        card_w, measured_h = size_of("empty_state_card")
        card_h = needs or measured_h
        if card_w <= 0 or card_h <= 0:  # not laid out yet: estimate for frame 1
            card_w = min(360, max(240, int(getattr(geo, "scene_w", 800)) - 180))
            card_h = _EMPTY_CARD_H
        if needs and abs(needs - measured_h) > 1:
            try:
                configure("empty_state_card", height=int(needs))
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        # ``get_item_pos`` is parent-content relative and matches the space
        # ``pos=`` is applied in, which is why the image offset is read from the
        # image rather than assumed from the hint-row height.
        image_origin = (0, 43)
        if get_pos is not None:
            try:
                origin = list(get_pos("scene_image"))
                image_origin = (int(origin[0]), int(origin[1]))
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        image_w, image_h = size_of("scene_image")
        if image_w <= 0 or image_h <= 0:
            image_w = int(getattr(geo, "image_w", 800))
            image_h = int(getattr(geo, "image_h", 400))
        base_x = image_origin[0] + max(0, (image_w - card_w) // 2)
        base_y = image_origin[1] + max(0, (image_h - card_h) // 2)
        # On a clean launch (no part imported) the centred import prompt sits
        # right on top of the default Scanner gizmo, making its arrows/rings
        # look unusable.  The Scanner is mid-canvas, so keep the card at the
        # top edge while handles are armed; it returns to the centre when the
        # gizmo is put away (选择) or once a part is imported and it hides.
        # (A bottom anchor was tried first: on a short canvas the 151 px card
        # still reached the gizmo at ~56% height.)
        if not has_part and self._gizmo_handles_are_visible():
            base_y = image_origin[1] + 12
        # Compact centred card is draggable so it never permanently hides the
        # arm or tracker; its offset is clamped inside the picture.
        off_x, off_y = getattr(self, "_empty_card_offset", (0, 0)) or (0, 0)
        min_dx = image_origin[0] - base_x
        max_dx = image_origin[0] + max(0, image_w - card_w) - base_x
        min_dy = image_origin[1] - base_y
        max_dy = image_origin[1] + max(0, image_h - card_h) - base_y
        off_x = max(min_dx, min(max_dx, int(off_x)))
        off_y = max(min_dy, min(max_dy, int(off_y)))
        self._empty_card_offset = (off_x, off_y)
        pos = (base_x + off_x, base_y + off_y)
        self._empty_card_pos = (int(pos[0]), int(pos[1]), int(card_w), int(card_h))
        # Viewport-space rect for drag hit-testing.  ``pos`` is relative to the
        # scene panel's content origin, so derive that origin from the live
        # image: its viewport rect minus its parent-relative position.  The old
        # code used the workspace origin instead, which shifted the hit rect by
        # the whole scene-panel offset -- the visible card could not be grabbed
        # and the shifted rect stole clicks elsewhere on the canvas.
        vp_origin = None
        rect = self._scene_widget_rect() if hasattr(self, "_scene_widget_rect") else None
        if rect is not None and get_pos is not None:
            try:
                local = list(get_pos("scene_image"))
                vp_origin = (
                    float(rect[0]) - float(local[0]),
                    float(rect[1]) - float(local[1]),
                )
            except Exception:  # pragma: no cover - depends on DPG build
                vp_origin = None
        if vp_origin is None and get_pos is not None:
            try:
                panel_pos = list(get_pos("scene_panel"))
                wx, wy = self._workspace_origin()
                vp_origin = (
                    wx + float(panel_pos[0]) + studio_layout.WINDOW_PAD_X,
                    wy + float(panel_pos[1]) + studio_layout.WINDOW_PAD_Y,
                )
            except Exception:  # pragma: no cover - depends on DPG build
                vp_origin = None
        if vp_origin is not None:
            self._empty_card_viewport = (
                vp_origin[0] + pos[0],
                vp_origin[1] + pos[1],
                int(card_w),
                int(card_h),
            )
        try:
            configure("empty_state_card", show=not has_part, pos=[int(pos[0]), int(pos[1])])
        except Exception:  # pragma: no cover - depends on DPG build
            try:
                configure("empty_state_card", show=not has_part)
            except Exception:
                pass

    def _empty_card_at(self, x: float, y: float) -> bool:
        """True when the pointer is over the draggable empty-state card."""
        if bool(getattr(self.state, "part_path", "")):
            return False
        rect = getattr(self, "_empty_card_viewport", None)
        if not rect:
            return False
        left, top, width, height = rect
        return left <= x <= left + width and top <= y <= top + height



    def _sync_primary_enabled(self) -> None:
        """No workpiece, no plan.  A live primary action is a trap.

        The scene can render its reference target before an import, so the old
        build happily accepted F5 and produced a "plan" for geometry nobody
        supplied.  The button is disabled until a workpiece exists; the same
        check is applied by the progress helper when a plan finishes, so the
        two writers cannot disagree.
        """
        configure = getattr(self.dpg, "configure_item", None)
        if configure is None:
            return
        has_part = bool(getattr(self.state, "part_path", ""))
        busy = getattr(self, "_replan_future", None) is not None
        for tag in ("btn_replan_primary", "btn_tb_replan"):
            if not self._has_item(tag):
                continue
            try:
                configure(tag, enabled=bool(has_part and not busy))
            except Exception:  # pragma: no cover - depends on DPG build
                pass

    def _sync_transport(self, geo: Any) -> None:
        """Centres the capsule on the *image*, 12 px above its bottom edge.

        DPG has no centre alignment for a floating child window, so both the
        image origin and the capsule width are measured each layout pass.  The
        return-to-3D button appears in capture mode; the capsule widens then
        instead of letting the button clip.
        """
        configure = getattr(self.dpg, "configure_item", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if configure is None or (exists is not None and not exists("transport_capsule")):
            return
        get_pos = getattr(self.dpg, "get_item_pos", None)
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        img_origin = (0, 43)
        if get_pos is not None:
            try:
                point = list(get_pos("scene_image"))
                img_origin = (int(point[0]), int(point[1]))
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        image_w, image_h = int(getattr(geo, "image_w", 800)), int(getattr(geo, "image_h", 400))
        if get_size is not None:
            try:
                size = list(get_size("scene_image"))
                if int(size[0]) > 0 and int(size[1]) > 0:
                    image_w, image_h = int(size[0]), int(size[1])
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        self._scene_image_h = image_h
        back_shown = False
        if exists is None or exists("btn_capture_back"):
            try:
                config = self.dpg.get_item_configuration("btn_capture_back")
                back_shown = bool(config.get("show"))
            except Exception:  # pragma: no cover - depends on DPG build
                back_shown = False
        capsule_w = 540 if back_shown else 360
        capsule_h = 44
        pos = (
            img_origin[0] + max(0, (image_w - capsule_w) // 2),
            img_origin[1] + max(0, image_h - capsule_h - 12),
        )
        try:
            configure(
                "transport_capsule",
                width=capsule_w,
                height=capsule_h,
                pos=[int(pos[0]), int(pos[1])],
            )
        except Exception:  # pragma: no cover - depends on DPG build
            pass
        self._sync_freeze_bar(geo, img_origin, image_w)

    def _sync_freeze_bar(
        self, geo: Any, img_origin: Tuple[int, int], image_w: int
    ) -> None:
        """Pins the frozen tracker-pair bar to the top centre of the image.

        The bottom capsule already holds the transport controls and the
        return button; the marker toggles read as *properties of the picture
        itself*, so they float where the eye lands first -- opposite corner
        from the pose HUD, clear of the transport row.
        """
        configure = getattr(self.dpg, "configure_item", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if configure is None or (exists is not None and not exists("freeze_bar")):
            return
        # The bar belongs to an enlarged tracker *pair*: the freeze state, not a
        # widget query, says whether it is on screen -- the query lags the
        # ``show=True`` that was configured earlier in the same frame.
        shown = bool((getattr(self, "_canvas_freeze", None) or {}).get("pair"))
        if not shown:
            return
        bar_w = min(_FREEZE_BAR_W, max(300, int(image_w) - 24))
        bar_h = _FREEZE_BAR_H
        pos = (
            img_origin[0] + max(0, (int(image_w) - bar_w) // 2),
            img_origin[1] + 10,
        )
        try:
            configure(
                "freeze_bar",
                width=int(bar_w),
                height=int(bar_h),
                pos=[int(pos[0]), int(pos[1])],
            )
        except Exception:  # pragma: no cover - depends on DPG build
            pass
        self._sync_matched_table(img_origin, image_w)

    def _sync_matched_table(
        self, img_origin: Tuple[int, int], image_w: int
    ) -> None:
        """Pins the single matched-ID table to the canvas' bottom-left."""
        configure = getattr(self.dpg, "configure_item", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if configure is None or (exists is not None and not exists("matched_table")):
            return
        freeze = getattr(self, "_canvas_freeze", None) or {}
        if not bool(freeze.get("pair")):
            return
        pos = (
            img_origin[0] + _MATCHED_TABLE_MARGIN,
            img_origin[1] + max(0, int(getattr(self, "_scene_image_h", 0))
                               - _MATCHED_TABLE_H - _MATCHED_TABLE_MARGIN),
        )
        try:
            configure("matched_table", pos=[int(pos[0]), int(pos[1])])
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _populate_matched_table(self) -> None:
        """Rebuilds the shared matched-ID table from the frozen detections.

        ``seq`` (row number) is deliberately coloured differently from the
        marker's own detection number: teal for the row, amber for the marker
        ID, dim for the per-camera indices.  That separation is the whole
        point of the table -- a row count must not read like marker ``m12``.
        """
        dpg = self.dpg
        exists = getattr(dpg, "does_item_exist", None)
        if exists is not None and not exists("matched_table_rows"):
            return
        delete = getattr(dpg, "delete_item", None)
        # ``add_table_row`` is the immediate API and returns the row UUID, not
        # a context manager; the row's cells must be added while it is on the
        # container stack, so use DearPyGui's ``table_row`` context helper.
        table_row = getattr(dpg, "table_row", None)
        add_text = getattr(dpg, "add_text", None)
        if delete is None or table_row is None or add_text is None:
            return
        freeze = getattr(self, "_canvas_freeze", None) or {}
        if not bool(freeze.get("pair")):
            return
        detections = getattr(self, "detections", {}) or {}
        matched = detections.get("matched") or []
        # Rebuilding 240 rows on every wheel notch is wasteful.  The table
        # only depends on the matched set and the two feeds' detection lists,
        # so a cheap key of those ids suppresses identical repopulations.
        key = (
            tuple(str(value) for value in matched),
            tuple(
                str(item.get("id", "")) for item in detections.get("left") or []
            ),
            tuple(
                str(item.get("id", "")) for item in detections.get("right") or []
            ),
        )
        if key == getattr(self, "_matched_table_key", None):
            return
        # Only tear down the old rows once we know a rebuild is needed; doing
        # it before the key check emptied ``_matched_row_tags`` on every wheel
        # notch and left the visible rows untracked (so they could pile up).
        for tag in list(getattr(self, "_matched_row_tags", [])):
            try:
                if exists is None or exists(tag):
                    delete(tag)
            except Exception:  # pragma: no cover - stale DPG id
                pass
        self._matched_row_tags = []
        self._matched_table_key = key
        rows = pair_zoom.matched_rows(matched, detections)
        palette = studio_ui.PALETTE
        for row in rows:
            tag = f"matched_row_{int(row['seq'])}"
            with table_row(parent="matched_table_rows", tag=tag, height=22):
                add_text(str(row["seq"]), color=palette["info"])
                add_text(f"m{row['marker']}", color=palette["ok"])
                add_text(
                    "-" if row["left"] is None else f"#{row['left']}",
                    color=palette["text_dim"],
                )
                add_text(
                    "-" if row["right"] is None else f"#{row['right']}",
                    color=palette["text_dim"],
                )
            self._matched_row_tags.append(tag)

    # ------------------------------------------------------------------
    # Pose-score HUD
    # ------------------------------------------------------------------
    def _build_score_hud(self, geo: Any) -> None:
        """The always-on "how good is this pose" card, top-left of the canvas.

        Visibility comes in two tiers, and the *smaller* one is the default:

        * headline (0-100, letter, one-word grade, blocking banner) plus the
          four dimension rows -- visible with no interaction at all, because a
          total whose parts are hidden cannot be acted on;
        * evidence lines (the metric, its threshold and the dominant cause per
          dimension) and the sorted alert list, behind the toggle.

        Nothing here computes a score: every value is written by
        :meth:`_apply_score_hud` from a :class:`pose_score.PoseStateSnapshot`,
        so the panel cannot invent a number the probes did not measure.
        """
        dpg = self.dpg
        width = studio_ui.SCORE_HUD_W
        with dpg.child_window(
            tag="score_hud",
            width=width,
            height=studio_ui.SCORE_HUD_COLLAPSED_H,
            border=True,
            # Not ``no_scrollbar``: the expanded tier is taller than a 1080p
            # canvas, so it is capped at the picture height and the overflow
            # scrolls.  DPG only paints the bar when the content really does
            # not fit, so the collapsed card still looks like a plain card.
            no_scrollbar=False,
        ):
            # Frosted, not opaque: the card is an overlay on a 3D picture, and
            # an opaque box reads as a hole cut in the render.
            self._apply_item_theme("score_hud", "studio_theme_glass")
            with dpg.group(horizontal=True, tag="score_head"):
                self._caption_font(dpg.add_text("位姿得分", tag="score_title"))
                total = dpg.add_text("—", tag="score_total_text")
                self._display_font(total)
                dpg.add_spacer(width=4)
                grade = dpg.add_text("待评估", tag="score_grade_text")
                self._apply_item_theme(grade, studio_ui.SCORE_TEXT_THEMES["idle"])
                dpg.add_spacer(width=6)
                # Height and font must agree: a 20 px button under the 26 px
                # body font draws a label whose top and bottom are clipped, and
                # a fixed 48 px width clips two CJK glyphs sideways.
                toggle = dpg.add_button(
                    label="明细",
                    tag="btn_score_toggle",
                    height=24,
                    callback=self._on_score_toggle,
                )
                self._caption_font(toggle)
            # Blocking banner: a separate line because it must survive the
            # collapsed tier -- "40 / D" without "碰撞阻断" is a mystery.
            self._caption_font(
                dpg.add_text("", tag="score_blocker", wrap=width - 26)
            )
            for index, key in enumerate(pose_score.DIMENSIONS):
                label = studio_ui.score_row_caption(key)
                with dpg.group(horizontal=True, tag=f"score_row_{key}"):
                    dot = dpg.add_text(
                        studio_ui.SCORE_GLYPHS["idle"], tag=f"score_dot_{key}"
                    )
                    self._apply_item_theme(dot, studio_ui.SCORE_TEXT_THEMES["idle"])
                    self._caption_font(
                        dpg.add_text(label, tag=f"score_name_{key}", wrap=56)
                    )
                    bar = dpg.add_progress_bar(
                        tag=f"score_bar_{key}",
                        default_value=0.0,
                        width=studio_ui.SCORE_HUD_BAR_W,
                        height=10,
                    )
                    self._apply_item_theme(bar, studio_ui.SCORE_BAR_THEMES["idle"])
                    # Values can be "不可用" (CJK), so no mono font here.
                    val_text = dpg.add_text("—", tag=f"score_val_{key}")
                    self._caption_font(val_text)
                    self._add_tip(
                        dot,
                        "碰撞 / Tracker 匹配 / 覆盖 / 连贯 —— 悬停看阈值，"
                        "点「明细」看指标、原因与建议",
                    )
            # Expanded tier.  ``score_body`` is the one group toggled, so the
            # head and the four rows never move when it opens.
            with dpg.group(tag="score_body", show=bool(getattr(self, "_score_open", False))):
                for key in pose_score.DIMENSIONS:
                    self._caption_font(
                        dpg.add_text("", tag=f"score_ev_{key}", wrap=width - 26)
                    )
                for slot in range(studio_ui.SCORE_HUD_ALERT_ROWS):
                    with dpg.group(
                        horizontal=True,
                        tag=f"score_alert_row_{slot}",
                        show=False,
                    ):
                        self._caption_font(
                            dpg.add_text("", tag=f"score_alert_glyph_{slot}", wrap=24)
                        )
                        self._caption_font(
                            dpg.add_text(
                                "",
                                tag=f"score_alert_text_{slot}",
                                # The 48 px 「定位」 button shares this row: the
                                # wrap must leave it inside the card, or the
                                # button hangs off the frosted edge.
                                wrap=width - 120,
                            )
                        )
                        locate = dpg.add_button(
                            label="定位",
                            tag=f"btn_score_alert_{slot}",
                            height=24,
                            callback=self._on_score_locate,
                            user_data=slot,
                        )
                        self._caption_font(locate)
                self._caption_font(dpg.add_text("", tag="score_stamp"))
        self._hud_extra_h = 0

    def _display_font(self, item: Any) -> None:
        """Binds the headline tier (the score, and nothing else) to ``item``."""
        binder = getattr(self.dpg, "bind_item_font", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if binder is None or item is None:  # pragma: no cover - old DPG build
            return
        if exists is not None and not exists("studio_cjk_font_display"):
            return
        try:
            binder(item, "studio_cjk_font_display")
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _score_hud_height(self) -> int:
        """Height the card needs for its current tier -- measured, not summed.

        The constants are only the seed for the very first frame; afterwards
        the widgets that were actually laid out decide, because a text lays out
        by its line height and not by the height handed to ``add_text``.  On the
        live card the seed was 136 px while the four rows ended at 216 px, which
        is why rows three and four were cut off.
        """
        if getattr(self, "_score_open", False):
            seed = studio_ui.SCORE_HUD_EXPANDED_H + int(
                getattr(self, "_hud_extra_h", 0) or 0
            )
        else:
            seed = studio_ui.SCORE_HUD_COLLAPSED_H
        measured = self._measure_score_hud_content()
        if measured > 0:
            self._score_hud_measured = measured
            return measured
        return int(getattr(self, "_score_hud_measured", 0) or seed)

    def _measure_score_hud_content(self) -> int:
        """Bottom of the last laid-out item plus the bottom pad, in client px.

        Returns 0 when nothing has been laid out yet (or in a bare test
        workspace), so the caller keeps its seed instead of collapsing the card
        to nothing.
        """
        dpg = self.dpg
        get_pos = getattr(dpg, "get_item_pos", None)
        get_size = getattr(dpg, "get_item_rect_size", None)
        exists = getattr(dpg, "does_item_exist", None)
        if get_pos is None or get_size is None:
            return 0
        last = (
            "score_body"
            if getattr(self, "_score_open", False)
            else f"score_row_{pose_score.DIMENSIONS[-1]}"
        )
        if exists is not None:
            try:
                if not exists(last):
                    return 0
            except Exception:  # pragma: no cover - depends on DPG build
                return 0
        try:
            point = list(get_pos(last))
            size = list(get_size(last))
        except Exception:  # pragma: no cover - depends on DPG build
            return 0
        if len(point) < 2 or len(size) < 2:
            return 0
        if float(size[1]) <= 0.0:
            # Never laid out (or a hidden group): a zero-height rect would
            # otherwise report the card as shorter than the rows above it.
            return 0
        top = float(point[1])
        bottom = top + float(size[1])
        if top <= 0.0:
            # A body that is toggled off reports a zero rect: it must not
            # shrink the card around the rows that are still visible.
            return 0
        return int(round(bottom + studio_ui.SCORE_HUD_PAD))

    def _sync_score_hud(self, geo: Any) -> None:
        """Pins the card to the canvas' top-left, one margin inside it.

        The navigation cube owns the top-*right* corner (``cube_zones``), so the
        HUD takes the opposite corner.  Anchoring to the *image* origin rather
        than the panel origin is what keeps it off the hint row above the
        canvas.  On a narrow canvas the card shrinks instead of running off the
        picture.
        """
        configure = getattr(self.dpg, "configure_item", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if configure is None or (exists is not None and not exists("score_hud")):
            return
        get_pos = getattr(self.dpg, "get_item_pos", None)
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        origin = (0, 43)
        if get_pos is not None:
            try:
                point = list(get_pos("scene_image"))
                origin = (int(point[0]), int(point[1]))
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        image_w, image_h = int(getattr(geo, "image_w", 800)), int(getattr(geo, "image_h", 400))
        if get_size is not None:
            try:
                size = list(get_size("scene_image"))
                if int(size[0]) > 0 and int(size[1]) > 0:
                    image_w, image_h = int(size[0]), int(size[1])
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        margin = 14
        width = min(studio_ui.SCORE_HUD_W, max(220, image_w - 2 * margin))
        height = min(self._score_hud_height(), max(60, image_h - 2 * margin))
        try:
            configure(
                "score_hud",
                width=int(width),
                height=int(height),
                pos=[origin[0] + margin, origin[1] + margin],
                # The score describes the 3D pose; over an enlarged feed it
                # would sit on top of the very picture being inspected.
                show=not self._canvas_is_frozen(),
            )
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _on_score_toggle(self, *_args: Any) -> None:
        """Flips the expanded tier.  A callback only sets state."""
        self._score_open = not bool(getattr(self, "_score_open", False))
        self._layout_dirty = True
        if not self._score_open:
            self._score_final_dirty = True

    def _on_score_locate(self, _sender: Any = None, app_data: Any = None, user_data: Any = None) -> None:
        """The alert row's 「定位」 button: queue the jump, never act here."""
        slot = user_data if user_data is not None else app_data
        try:
            index = int(slot)
        except (TypeError, ValueError):
            return
        self._queue_command(f"score_locate:{index}")

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _geometry(self) -> studio_layout.StudioGeometry:
        """Current column split, falling back to a default for bare workspaces."""
        geo = getattr(self, "_geo", None)
        if geo is not None:
            return geo
        return studio_layout.compute_geometry(1600, 1000)

    def _build_side_toggle(self) -> None:
        """Toolbar entry points for the two collapsible side columns.

        On a wide layout the row is hidden: both columns are already visible
        and a toggle would only add noise.  On compact/narrow layouts the
        operator gets one button per column and at most one column is open at a
        time, so the 3D canvas keeps a usable width instead of being squeezed
        to a few hundred pixels.
        """
        dpg = self.dpg
        with dpg.group(horizontal=True, tag="side_toggle_row"):
            dpg.add_button(
                label="场景树",
                tag="btn_side_tree",
                callback=lambda: self._toggle_side("tree"),
            )
            dpg.add_button(
                label="控制面板",
                tag="btn_side_panel",
                callback=lambda: self._toggle_side("panel"),
            )
            dpg.add_text("", tag="side_toggle_hint")
        self._sync_side_toggle(self._geometry())

    def _toggle_side(self, side: str) -> None:
        """Flips the pinned side column; the re-flow happens inside pump().

        A DPG callback must not reconfigure the widget tree, so this only sets
        state and raises the layout flag.
        """
        current = str(getattr(self, "_side_pref", "auto") or "auto")
        wanted = "auto" if current == str(side) else str(side)
        self._side_pref = wanted
        self._layout_dirty = True

    def _sync_side_toggle(self, geo: Any) -> None:
        """Shows the toggle row and marks the pinned column, when applicable."""
        configure = getattr(self.dpg, "configure_item", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if configure is None:
            return
        wide = str(getattr(geo, "layout_mode", "wide")) == "wide"
        try:
            configure("side_toggle_row", show=not wide)
        except Exception:  # pragma: no cover - depends on DPG build
            return
        if wide:
            return
        for tag, side, label in (
            ("btn_side_tree", "tree", "场景树"),
            ("btn_side_panel", "panel", "控制面板"),
        ):
            if exists is not None and not exists(tag):
                continue
            mark = " √" if str(getattr(self, "_side_pref", "auto")) == side else ""
            try:
                configure(tag, label=label + mark)
            except Exception:  # pragma: no cover - depends on DPG build
                pass

    def _wrap(self) -> int:
        """Text wrap width for a control-panel row.

        Derived from the column width instead of a hard-coded 320 px so the
        explanation lines fill the panel they live in.
        """
        return max(240, int(self._geometry().panel_w) - 96)

    def _hint_line(self, text: str, tag: Any = None) -> Any:
        """One muted caption explanation line -- the standard panel hint.

        Explanation lines used to be plain ``add_text`` rows: body font, full
        brightness, competing with the values they explain.  The type scale
        says hints are caption tier and dim; this helper is the one way to
        print one, so the panels cannot drift back to competing fonts.
        (Named ``_hint_line`` because the no-argument :meth:`_hint_text`
        already builds the status bar's hotkey crib string.)
        """
        maker = getattr(self.dpg, "add_text", None)
        if maker is None:  # pragma: no cover - fake DPG without add_text
            return None
        item = maker(text, tag=tag, wrap=self._wrap()) if tag else maker(
            text, wrap=self._wrap()
        )
        self._caption_font(item)
        self._apply_item_theme(item, "studio_theme_status_dim")
        return item

    def _kpi_card(self, label: str, value_tag: str, *, mono: bool = True) -> None:
        """One headline KPI card: caption label over a large value.

        Modeled on the reference shell's "总装配 95% 覆盖 31.6 µm" readout --
        the three numbers that answer "is the plan good" lead the diagnostics
        tab instead of hiding in a flat list.  ``mono`` values are pure
        digits (Consolas); values that can carry CJK words stay on the CJK
        font because the mono face has no han glyphs.
        """
        dpg = self.dpg
        maker = getattr(dpg, "child_window", None)
        width = max(88, (int(self._geometry().panel_w) - 84) // 3 - 8)
        if maker is None:  # pragma: no cover - fake DPG without child_window
            ctx = dpg.group(tag=f"card_{value_tag}")
        else:
            ctx = maker(
                tag=f"card_{value_tag}",
                width=width,
                height=0,
                autosize_y=True,
                border=False,
                no_scrollbar=True,
            )
        # Three equal cards that span the column and re-fit on every re-flow
        # (the build-time ``width`` above is only the first-frame estimate).
        self._stretch(f"card_{value_tag}", "kpi")
        with ctx:
            self._apply_item_theme(f"card_{value_tag}", "studio_theme_glass")
            cap = dpg.add_text(label)
            self._caption_font(cap)
            value = dpg.add_text("—", tag=value_tag)
            if mono:
                self._mono_font(value)
            else:
                self._caption_font(value)

    def _sync_diag_kpis(self) -> None:
        """Writes the three headline KPIs; the gate value also gets a tone.

        Values mirror the ``diag_*`` lines exactly (one source of truth, two
        presentations); the gate value is additionally colour-coded -- a
        failing gate must be red at a glance, which a text-only line hides.
        """
        set_value = getattr(self.dpg, "set_value", None)
        configure = getattr(self.dpg, "configure_item", None)
        if set_value is None:
            return
        payload = getattr(self, "payload", {}) or {}
        coverage = (payload.get("coverage_payload") or {}).get("global_coverage", "—")
        try:
            percent = f"{float(coverage) * 100:.0f}%"
        except (TypeError, ValueError):
            percent = "—"
        trajectory = payload.get("trajectory_payload") or {}
        stations = trajectory.get("measurement_station_count", "—")
        valid = trajectory.get("valid", None)
        gate = {True: "通过", False: "未通过"}.get(valid, "—")
        for tag, text in (
            ("kpi_coverage_value", percent),
            ("kpi_stations_value", str(stations)),
            ("kpi_gate_value", gate),
        ):
            try:
                set_value(tag, text)
            except Exception:  # pragma: no cover - tab not built
                pass
        if configure is not None:
            tone = {True: "ok", False: "error"}.get(valid, "text_muted")
            try:
                configure("kpi_gate_value", color=studio_ui.PALETTE[tone])
            except Exception:  # pragma: no cover - tab not built
                pass

    def _preview_size(self) -> Tuple[int, int]:
        geo = getattr(self, "_geo", None)
        return geo.preview_size if geo is not None else _PREVIEW_WINDOW_SIZE

    def _viewport_client(self) -> Tuple[int, int]:
        """Client size in DPG points, or the planned size when unavailable."""
        dpg = self.dpg
        get_w = getattr(dpg, "get_viewport_client_width", None)
        get_h = getattr(dpg, "get_viewport_client_height", None)
        plan = getattr(self, "_plan", None)
        fallback = (plan.width, plan.height) if plan is not None else (1600, 1000)
        if get_w is None or get_h is None:
            return fallback
        try:
            width, height = int(get_w()), int(get_h())
        except Exception:  # pragma: no cover - viewport not created yet
            return fallback
        if width < 320 or height < 240:
            return fallback
        return width, height

    def _apply_geometry(self, geo: studio_layout.StudioGeometry) -> None:
        """Pushes one geometry into the live widget tree."""
        dpg = self.dpg
        configure = getattr(dpg, "configure_item", None)
        exists = getattr(dpg, "does_item_exist", None)
        if configure is None:
            self._geo = geo
            return

        def resize(tag: str, width: float, height: Optional[float] = None) -> None:
            if exists is not None and not exists(tag):
                return
            kwargs: Dict[str, Any] = {"width": int(width)}
            if height is not None:
                kwargs["height"] = int(height)
            configure(tag, **kwargs)

        resize("tool_rail", geo.rail_w, geo.body_h)
        resize("scene_panel", geo.scene_w, geo.body_h)
        if geo.tree_visible:
            resize("tree_panel", geo.tree_w, geo.body_h)
            inner = max(120, geo.tree_w - 2 * studio_layout.WINDOW_PAD)
            resize(
                "tree_body",
                inner,
                max(80, geo.body_h - _TREE_BODY_HEADER_H),
            )
            # One name width for band rows and leaf rows keeps every eye on
            # the same right-hand column at any panel width.
            name_w = studio_ui.tree_name_width(inner)
            for node_id, _label, _layer in studio_state.SCENE_TREE:
                resize(f"tree_sel_{node_id}", name_w)
            for group_id in studio_state.TREE_GROUPS:
                resize(f"tree_sel_{group_id}", name_w)
                resize(f"tree_band_{group_id}", inner)
            resize("tree_filter", max(80, inner - 116))
            # Trajectory-point rows are rebuilt after every plan edit; keep the
            # name width so new rows line up with the static tree rows.
            self._tree_name_width = name_w
            resize("tree_tp_title", max(80, name_w - studio_ui.TREE_INDENT))
            for row_index in range(int(getattr(self, "_tp_rows", 0) or 0)):
                resize(
                    f"tree_tp_sel_{row_index}",
                    max(80, name_w - studio_ui.TREE_INDENT),
                )
        # A collapsed column must be *hidden*, not merely narrowed: a zero-width
        # child window still draws its border and steals a row of pixels from
        # the canvas.  ``show=False`` removes it from the layout entirely.
        # Separators shrink with their columns and disappear with a collapsed
        # side, so a narrow layout never pays for a handle it cannot use.
        resize("tree_splitter", _SPLITTER_W, geo.body_h)
        resize("panel_splitter", _SPLITTER_W, geo.body_h)
        dock_open = int(getattr(self, "_preview_dock_h", 0) or 0) > 0
        resize(
            "dock_splitter",
            max(320, geo.window_w - 2 * studio_layout.WINDOW_PAD),
            _SPLITTER_H,
        )
        for tag, visible in (
            ("tree_panel", geo.tree_visible),
            ("control_panel", geo.panel_visible),
            ("tree_splitter", geo.tree_visible),
            ("panel_splitter", geo.panel_visible),
            ("dock_splitter", dock_open),
        ):
            if exists is not None and not exists(tag):
                continue
            try:
                configure(tag, show=bool(visible))
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        if geo.panel_visible:
            resize("control_panel", geo.panel_w, geo.body_h)
            # Exact split: the panel's own padding, the gap, then the pinned
            # action band.  The old -46 left the primary button floating with
            # a strip of dead panel underneath it.
            resize(
                "control_scroll",
                geo.panel_w - 24,
                self._joint_scroll_height(geo),
            )
            if exists is None or exists("joint_dock"):
                # The band is capped by the same share the budget used, so its
                # height is re-read instead of assumed: a collapsed band slides
                # the tab content down into the space it gives back.
                try:
                    configure(
                        "joint_dock",
                        height=self._joint_dock_height(geo),
                        show=bool(getattr(self, "_joint_dock_open", True)),
                    )
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
                rows_h = max(
                    studio_ui.JOINT_DOCK_ROW_H,
                    self._joint_dock_height(geo)
                    - studio_ui.JOINT_DOCK_HEADER_H
                    - studio_ui.JOINT_DOCK_PAD_H,
                )
                if exists is None or exists("kin_sliders_container"):
                    try:
                        configure("kin_sliders_container", height=rows_h)
                    except Exception:  # pragma: no cover - depends on DPG build
                        pass
            bar_w = max(160, int(geo.panel_w) - 44)
            for tag in ("plan_progress", "btn_replan_primary"):
                if exists is None or exists(tag):
                    try:
                        configure(tag, width=bar_w)
                    except Exception:  # pragma: no cover - depends on DPG build
                        pass
            # Form fields and switches keep hugging their build-time widths
            # unless re-fitted here: widening the panel must widen them too.
            self._sync_panel_widths()
        if exists is None or exists("scene_image"):
            # uv crops the render to the canvas aspect instead of stretching the
            # scene; a failure here is cosmetic only, so never abort the layout.
            try:
                configure(
                    "scene_image",
                    width=int(geo.image_w),
                    height=int(geo.image_h),
                    uv_min=[float(geo.uv[0]), float(geo.uv[1])],
                    uv_max=[float(geo.uv[2]), float(geo.uv[3])],
                )
            except Exception:  # pragma: no cover - depends on DPG build
                resize("scene_image", geo.image_w, geo.image_h)
        for tag, wrap in (("scene_hint", geo.scene_w - 28),):
            if exists is None or exists(tag):
                configure(tag, wrap=int(wrap))
        # The status row re-pins itself instead of wrapping: see
        # _sync_status_row for why a wrap width cannot right-align the hint.
        self._sync_status_row()
        self._sync_empty_state(geo)
        self._sync_transport(geo)
        self._sync_score_hud(geo)
        self._sync_side_toggle(geo)
        self._geo = geo

    def _measure_top_chrome(self) -> Optional[int]:
        """Offset of the body row from the window origin, or ``None``.

        This is the whole fixed band above the body: window padding, the icon
        toolbar, the plan banner (whose height depends on the font and on how
        many lines the message wraps to) and the item spacing between them.

        Measuring the *sum of the row heights* is not enough -- DearPyGui lays
        text out at its line height, which is a few points taller than the
        reported rect size, so the sum came out ~27 px short and the deficit was
        taken from the last row of the window: the status bar, silently clipped.
        Reading one real position is exact.
        """
        get_pos = getattr(self.dpg, "get_item_pos", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if get_pos is None or (exists is not None and not exists("body_row")):
            return None
        try:
            y = int(list(get_pos("body_row"))[1])
        except Exception:  # pragma: no cover - depends on DPG build
            return None
        # A row that has not been laid out yet reports 0; falling back to the
        # constant is better than a body that swallows the status bar.
        return y if y >= 40 else None

    def _measure_scene_chrome(self) -> Optional[int]:
        """In-panel chrome above the 3D image, measured from the live widgets.

        The scene panel stacks a caption hint row and then the image; the
        transport capsule floats and the capture-back button is hidden, so no
        button row is in flow.  Reading the image's own offset (plus the bottom
        window padding) is exact and independent of the font, of how many lines
        the hint wraps to and of the panel width.  ``None`` on the first frame,
        when the child windows are not laid out yet.
        """
        get_pos = getattr(self.dpg, "get_item_pos", None)
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if get_pos is None or get_size is None:
            return None
        if exists is not None and not exists("scene_image"):
            return None
        try:
            top = int(list(get_pos("scene_image"))[1])
            hint = int(list(get_size("scene_hint"))[1])
        except Exception:  # pragma: no cover - depends on DPG build
            return None
        # A not-yet-laid-out image reports 0; the hint may legitimately be one
        # or two lines, so only reject values that cannot be real.
        if top < 24 or hint <= 0:
            return None
        return top + studio_layout.WINDOW_PAD_Y

    def _vertical_budget(self) -> int:
        """Everything above, beside and below the body, in client units.

        ``_measure_top_chrome`` reports the real offset of the body row (so the
        banner may be one line or three); the two band gaps and the status bar
        are constants because nothing above changes their height.
        """
        top = self._measure_top_chrome()
        if top is None:  # first frame: nothing is laid out yet
            return studio_layout.chrome_budget(include_menu=False)
        return (
            top
            + 2 * studio_layout.ITEM_SPACING_Y
            + studio_ui.STATUS_BAR_H
            + studio_layout.WINDOW_PAD_Y
        )

    def _menu_bar_height(self) -> int:
        """Height of the viewport menu bar in DPG points.

        The menu bar is painted over the client area, so the workspace has to
        start below it. The live height depends on the font size, hence the
        query; :data:`studio_layout.MENU_BAR_HEIGHT` is only a first-frame
        estimate (a wrong value for one frame costs no more than a clipped row).
        """
        dpg = self.dpg
        getter = getattr(dpg, "get_item_rect_size", None)
        if getter is not None:
            try:
                size = getter("studio_menu_bar")
                height = int(list(size)[1])
            except Exception:  # pragma: no cover - item not laid out yet
                height = 0
            if 8 <= height <= 200:
                return height
        return studio_layout.MENU_BAR_HEIGHT

    def _layout_now(self) -> None:
        """Recomputes the layout from the live client size (called from pump).

        The workspace is a normal (title-bar-less) window placed below the
        viewport menu bar. The preview strip is a child of that window, so the
        workspace now uses the *full* client width; only its body loses the
        dock height. No preview can be hidden behind the canvas any more.
        """
        self._arrange_previews()
        arrangement = getattr(self, "_arrangement", None)
        if arrangement is None:  # pragma: no cover - defensive
            return
        client_w, client_h = self._viewport_client()
        band = int(arrangement.app_top)
        dock_h = int(getattr(self, "_preview_dock_h", 0))
        # The horizontal separator sits between the body and the dock, and DPG
        # puts an item-spacing gap on both sides of it. Charge the same budget
        # the body would have lost if the dock itself were taller.
        dock_budget = dock_h + (_SPLITTER_H + studio_layout.GAP if dock_h else 0)
        # ``client_h - band`` is already the workspace window height, so the
        # menu band is not part of the budget any more -- it used to be
        # subtracted twice, which is why the old numbers only *looked* right.
        self._chrome_h = self._vertical_budget()
        geo = studio_layout.compute_geometry(
            client_w,
            client_h - band,
            self._preview_size(),
            preview_dock_h=dock_budget,
            side=str(getattr(self, "_side_pref", "auto") or "auto"),
            chrome_h=self._chrome_h,
            splitter_w=_SPLITTER_W,
            scene_chrome_h=self._measure_scene_chrome(),
        )
        geo = studio_layout.apply_split_overrides(
            geo, getattr(self, "_split_overrides", None)
        )
        self._apply_geometry(geo)
        configure = getattr(self.dpg, "configure_item", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if configure is not None and (exists is None or exists("studio_main")):
            configure(
                "studio_main",
                width=geo.window_w,
                height=geo.window_h,
                pos=[0, band],
            )
        self._docked = arrangement.docked
        if getattr(self, "_console_visible", False):
            # The console is anchored to the canvas, so a resize must move it
            # with the canvas instead of leaving it over the scene tree.
            self._place_console()
        if os.environ.get("INSPECT_STUDIO_SCENE_DEBUG", "").strip():
            # Where DearPyGui thinks the 3D image lives, in the same coordinate
            # space the mouse reports. The gizmo hit test depends on it: if this
            # is parent-relative instead of viewport-absolute, every grab lands
            # offset by the panel origin and the manipulator looks dead.
            rect = ""
            get_min = getattr(self.dpg, "get_item_rect_min", None)
            get_size = getattr(self.dpg, "get_item_rect_size", None)
            if get_min is not None and get_size is not None:
                try:
                    origin = get_min("scene_image")
                    size = get_size("scene_image")
                    rect = (
                        f" rect=({origin[0]:.0f},{origin[1]:.0f})"
                        f"+{size[0]:.0f}x{size[1]:.0f}"
                        f" centre=({origin[0] + size[0] / 2:.0f},"
                        f"{origin[1] + size[1] / 2:.0f})"
                    )
                except Exception as exc:  # pragma: no cover - DPG build dependent
                    rect = f" rect=unavailable:{type(exc).__name__}"
            print(f"[layout] canvas{rect}", file=sys.stderr)
        if os.environ.get("INSPECT_STUDIO_LAYOUT_TRACE", "").strip():
            print(
                f"[layout] client={self._viewport_client()} mode=dock "
                f"top={band} app={geo.window_w}x{geo.window_h} "
                f"scene={geo.scene_w} tree={geo.tree_w} panel={geo.panel_w} "
                f"body={geo.body_h} image={geo.image_w}x{geo.image_h} uv={geo.uv} "
                f"dock={dock_h} origins={getattr(self, '_preview_origins', {})}",
                file=sys.stderr,
            )

    def _on_viewport_resize(self, _sender: Any = None, _app_data: Any = None) -> None:
        """DPG resize callback: only flags the re-flow for pump()."""
        self._layout_dirty = True

    def _pump_layout(self) -> None:
        if not getattr(self, "_layout_dirty", False):
            # Cold-start settle: the startup layout ran before any widget had
            # been laid out, so every "measured" value was still a constant.
            # One re-flow once DearPyGui has really laid the rows out (a few
            # frames in) replaces those constants with live numbers -- the
            # cold-start clip fix; afterwards only drift triggers a re-flow.
            frames = int(getattr(self, "_layout_settle_frames", 0) or 0) + 1
            self._layout_settle_frames = frames
            if frames == 4:
                self._layout_dirty = True
            elif frames > 4:
                self._pump_chrome_drift()
            return
        now = time.monotonic()
        if now - float(getattr(self, "_last_layout_tick", 0.0)) < 0.15:
            return
        self._layout_dirty = False
        self._last_layout_tick = now
        self._layout_now()

    def _pump_chrome_drift(self) -> None:
        """A 2 Hz check that the measured chrome still matches the layout.

        The feed dock's per-feed chrome and the pinned action bar depend on
        live text (a HUD gains its second line when the first sensor frame
        arrives; the action bar grows with the font).  The startup layout can
        only guess at both, so the first live frame clipped its bottom row.
        When the measurement drifts from what the layout applied, re-flow
        through the same throttled path a resize takes.
        """
        now = time.monotonic()
        if now - float(getattr(self, "_last_chrome_check", 0.0)) < 0.5:
            return
        self._last_chrome_check = now
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        if get_size is None:
            return
        try:
            dock_chrome = self._measure_dock_panel_chrome()
            exists = getattr(self.dpg, "does_item_exist", None)
            action_h = 0
            if exists is None or exists("action_bar"):
                action_h = int(list(get_size("action_bar"))[1])
        except Exception:  # pragma: no cover - fake/legacy DPG
            return
        applied_dock = getattr(self, "_dock_panel_chrome_used", None)
        if applied_dock is not None and dock_chrome != int(applied_dock):
            self._layout_dirty = True
            return
        applied_action = getattr(self, "_action_bar_chrome_used", None)
        if (
            action_h > studio_ui.ACTION_BAR_H
            and applied_action is not None
            and action_h != int(applied_action)
        ):
            self._layout_dirty = True

    # ------------------------------------------------------------------
    # Draggable separators
    # ------------------------------------------------------------------
    def _on_mouse_down(self) -> None:
        """Queue a press; the hit test needs pointer/rect DPG reads.

        DPG fires this handler on *every* frame the button stays down. Only the
        first edge is a press: repeating it would restart a separator grab and
        re-anchor the camera mid-gesture. Held frames still queue a pump
        request, so a short drag no longer depends on ImGui's 10 px threshold.
        """
        self._mouse_held_pending = True
        if getattr(self, "_mouse_left_down", False):
            return
        self._mouse_left_down = True
        self._splitter_press_pending = True
        self._drag_anchor_pending = True

    def _on_mouse_move(self) -> None:
        """Queue a pointer move; pump() turns it into a camera delta."""
        self._mouse_move_pending = True

    def _on_middle_down(self) -> None:
        """Middle press starts a pan gesture (never a pick or a separator)."""
        if getattr(self, "_mouse_middle_down", False):
            return
        self._mouse_middle_down = True
        self._drag_anchor_pending = True
        self._camera_pan_mode = True
        self._splitter_press_pending = False

    def _on_middle_release(self) -> None:
        """End a pan without turning it into a selection click."""
        self._mouse_middle_down = False
        self._camera_pan_mode = False
        self._camera_drag_active = False
        self._drag_anchor_pending = False
        self._drag_pos = None
        self._mouse_move_pending = False
        self._mouse_held_pending = False

    def _workspace_origin(self) -> Tuple[float, float]:
        """Viewport origin of the workspace window (below the menu band)."""
        get_pos = getattr(self.dpg, "get_item_pos", None)
        if get_pos is not None:
            try:
                pos = get_pos("studio_main")
                if pos:
                    return float(pos[0]), float(pos[1])
            except Exception:  # pragma: no cover - window not laid out yet
                pass
        return 0.0, float(self._menu_bar_height())

    def _splitter_rects(self) -> Dict[str, Tuple[float, float, float, float]]:
        """Viewport rectangles of the visible separators.

        DPG 2.3.1's ``get_item_rect_min`` raises ``KeyError('rect_min')`` for
        child windows, so it cannot be used here.  ``get_item_pos`` is reliable:
        for a child it is relative to the parent window's content origin, and
        the workspace is a direct child of the viewport, so adding the parent
        window's viewport position gives the same space as ``get_mouse_pos``.
        Comparing those two spaces used to be off by the whole toolbar/banner
        stack (~39 px), which made the grab zone miss the painted divider.
        """
        geo = self._geometry()
        origin_x, origin_y = self._workspace_origin()
        scene_left, _, _, _ = geo.scene_rect()
        fallbacks: Dict[str, Tuple[float, float, float, float]] = {}
        if geo.tree_visible and geo.tree_w > 0:
            fallbacks["tree_splitter"] = (
                origin_x + scene_left - studio_layout.GAP - _SPLITTER_W,
                origin_y + studio_layout.WINDOW_PAD,
                float(_SPLITTER_W),
                float(geo.body_h),
            )
        if geo.panel_visible and geo.panel_w > 0:
            fallbacks["panel_splitter"] = (
                origin_x + scene_left + geo.scene_w + studio_layout.GAP,
                origin_y + studio_layout.WINDOW_PAD,
                float(_SPLITTER_W),
                float(geo.body_h),
            )
        if int(getattr(self, "_preview_dock_h", 0) or 0) > 0:
            fallbacks["dock_splitter"] = (
                origin_x + studio_layout.WINDOW_PAD,
                origin_y + studio_layout.WINDOW_PAD + geo.body_h + studio_layout.GAP,
                float(max(320, geo.window_w - 2 * studio_layout.WINDOW_PAD)),
                float(_SPLITTER_H),
            )

        rects: Dict[str, Tuple[float, float, float, float]] = {}
        get_pos = getattr(self.dpg, "get_item_pos", None)
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        configure = getattr(self.dpg, "get_item_configuration", None)
        for tag, fallback in fallbacks.items():
            if exists is not None and not exists(tag):
                continue
            if configure is not None:
                try:
                    if not bool(configure(tag).get("show", True)):
                        continue
                except Exception:  # pragma: no cover - fake DPG/legacy build
                    pass
            if get_pos is not None and get_size is not None:
                try:
                    pos = list(get_pos(tag))
                    size = list(get_size(tag))
                    if size and size[0] > 0 and size[1] > 0:
                        rects[tag] = (
                            origin_x + float(pos[0]), origin_y + float(pos[1]),
                            float(size[0]), float(size[1]),
                        )
                        continue
                except Exception:  # pragma: no cover - not laid out yet
                    pass
            rects[tag] = fallback
        return rects

    def _splitter_at(self, x: float, y: float) -> Optional[str]:
        """Separator under a viewport point, with a small grab margin."""
        for tag, (left, top, width, height) in self._splitter_rects().items():
            if (left - 4 <= x <= left + width + 4
                    and top - 4 <= y <= top + height + 4):
                return tag
        return None

    def _splitter_cursor(self) -> Optional[str]:
        """Resize cursor direction for the current separator gesture (Win32).

        Called on every ``WM_SETCURSOR`` message, so it must stay allocation
        free and never touch DPG.  An active drag keeps its cursor even when
        the pointer slips a few pixels off the thin divider.
        """
        drag = getattr(self, "_splitter_drag", None)
        name = drag.get("name") if drag else getattr(self, "_splitter_hot", None)
        if name == "dock_splitter":
            return "ns"
        if name in ("tree_splitter", "panel_splitter"):
            return "ew"
        return None

    def _set_splitter_hot(self, name: Optional[str]) -> None:
        if name == getattr(self, "_splitter_hot", None):
            return
        previous = getattr(self, "_splitter_hot", None)
        if previous:
            self._apply_item_theme(previous, "studio_theme_splitter")
        if name:
            self._apply_item_theme(name, "studio_theme_splitter_hot")
        self._splitter_hot = name
        hook = getattr(self, "_file_drop", None)
        refresher = getattr(hook, "refresh_cursor", None)
        if refresher is not None:
            refresher()  # WM_SETCURSOR is not sent again until the mouse moves

    def _pump_splitter(self) -> None:
        """Turns a press/drag on a separator into a clamped layout override."""
        pos = self._pointer()
        self._set_splitter_hot(self._splitter_at(*pos) if pos else None)

        if getattr(self, "_splitter_press_pending", False):
            self._splitter_press_pending = False
            # A press on a floating window above the canvas belongs to that
            # window, even when it lands on a separator underneath it.
            name = (
                None
                if pos and self._floating_view_at(*pos)
                else (self._splitter_at(*pos) if pos else None)
            )
            if name is not None:
                geo = self._geometry()
                self._splitter_drag = {
                    "name": name,
                    "x": pos[0],
                    "y": pos[1],
                    "start_tree": int(geo.tree_w),
                    "start_panel": int(geo.panel_w),
                    "start_dock": int(getattr(self, "_preview_dock_h", 0) or 0),
                    "dx": 0.0,
                    "dy": 0.0,
                }
                # A separator grab must never also orbit the camera or select
                # an object when the button is released.
                self._drag_pos = None
                self._press_pos = None
                self._pick_pending = False

        drag = getattr(self, "_splitter_drag", None)
        if drag is None or pos is None:
            return
        dx, dy = pos[0] - drag["x"], pos[1] - drag["y"]
        if abs(dx - drag["dx"]) < 1.0 and abs(dy - drag["dy"]) < 1.0:
            return
        drag["dx"], drag["dy"] = dx, dy
        name = drag["name"]
        if name == "tree_splitter":
            self._split_overrides["tree"] = int(drag["start_tree"] + dx)
        elif name == "panel_splitter":
            # The panel sits to the right of the handle: dragging right makes
            # the canvas wider and the panel correspondingly narrower.
            self._split_overrides["panel"] = int(drag["start_panel"] - dx)
        elif name == "dock_splitter":
            # The dock sits below the handle: dragging up makes it taller.
            self._dock_height_override = int(drag["start_dock"] - dy)
        self._last_layout_tick = 0.0  # no 0.15 s throttle while dragging
        self._layout_dirty = True

    # ------------------------------------------------------------------
    # Window coexistence
    # ------------------------------------------------------------------
    @staticmethod
    def _main_window_kwargs() -> Dict[str, Any]:
        """Flags for the full-viewport workspace window.

        DearPyGui raises a window to the top of ImGui's stack whenever it takes
        focus.  The workspace covers the whole viewport, so one click on its
        ribbon (for example the 导入工件 button) pushed the separately created
        help / console / error windows *behind* it.  They were never closed --
        they were simply hidden under the workspace and looked as if they had
        vanished, which made the UI feel like only one window could exist.

        ``no_bring_to_front_on_focus`` is DPG's wrapper for
        ``ImGuiWindowFlags_NoBringToFrontOnFocus``: the workspace still gets
        keyboard focus, but keeps its creation z-order.  The floating windows
        are created after it, so they stay visible while the operator keeps
        working in the main window.  Clicking a floating window still raises
        that window normally, which is the expected behaviour.
        """
        return {
            "label": "InspectStudio · Studio",
            "tag": "studio_main",
            "no_title_bar": True,
            "no_resize": True,
            "no_move": True,
            "no_scrollbar": True,
            "no_bring_to_front_on_focus": True,
        }

    # ------------------------------------------------------------------
    # Menu + hotkeys
    # ------------------------------------------------------------------
    def _build_menu_bar(self) -> None:
        """Classic menu bar: four grouped menus, low-frequency verbs only.

        The old bar was a flat row of nine Chinese labels with hotkey suffixes
        glued on ("导入工件…  F7"), which read as a toolbar with no icons.  It
        now holds 文件 / 视图 / 规划 / 工具 only; the daily verbs live on the
        icon toolbar with tooltips, and the hotkey moved into the menu item's
        own shortcut column.
        """
        dpg = self.dpg
        with dpg.viewport_menu_bar(tag="studio_menu_bar"):
            with dpg.menu(label="文件"):
                dpg.add_menu_item(
                    label="导入工件…", callback=self._on_import_part, shortcut="F7"
                )
                dpg.add_menu_item(
                    label="导入 URDF…", callback=self._on_import_urdf, shortcut=""
                )
                dpg.add_menu_item(
                    label="导入规划结果…",
                    tag="menu_import_plan",
                    callback=self._on_import_plan,
                )
                dpg.add_separator()
                dpg.add_menu_item(
                    label="导出结果…", callback=self._on_export_clicked
                )
                dpg.add_menu_item(
                    label="生成规划视频",
                    tag="menu_plan_video",
                    callback=self._on_generate_plan_video,
                )
                dpg.add_menu_item(
                    label="播放规划视频",
                    tag="menu_play_video",
                    callback=self._on_play_plan_video,
                )
                dpg.add_menu_item(
                    label="错误报告…", callback=self._on_export_error_report
                )
            with dpg.menu(label="视图"):
                with dpg.menu(label="视角预设"):
                    dpg.add_menu_item(
                        label="等轴", callback=lambda: self._preset("iso"), shortcut="F8"
                    )
                    dpg.add_menu_item(label="顶视", callback=lambda: self._preset("top"))
                    dpg.add_menu_item(label="正视", callback=lambda: self._preset("front"))
                with dpg.menu(label="传感器预览"):
                    for name, text in _PREVIEW_TITLES.items():
                        dpg.add_menu_item(
                            label=text,
                            tag=f"menu_view_{name}",
                            check=True,
                            callback=self._on_menu_view,
                            user_data=name,
                        )
                    dpg.add_separator()
                    dpg.add_menu_item(
                        label="重排预览停靠条", callback=self._on_arrange_previews
                    )
                dpg.add_separator()
                dpg.add_menu_item(
                    label="全部图层可见", callback=self._on_show_all_layers
                )
                dpg.add_menu_item(
                    label="切换场景树 / 控制面板", callback=self._on_toggle_side_menu
                )
            with dpg.menu(label="规划"):
                dpg.add_menu_item(
                    label="重新规划并应用", callback=self._request_replan, shortcut="F5"
                )
                dpg.add_menu_item(
                    label="播放 / 暂停", callback=self._toggle_playback, shortcut="F9"
                )
                dpg.add_separator()
                dpg.add_menu_item(
                    label="上一测量站点",
                    callback=lambda: self._apply({"kind": "station", "value": -1}),
                )
                dpg.add_menu_item(
                    label="下一测量站点",
                    callback=lambda: self._apply({"kind": "station", "value": 1}),
                )
            with dpg.menu(label="工具"):
                dpg.add_menu_item(
                    label="取图工作台", callback=lambda: self._queue_command("capture_tab"),
                    shortcut="F6",
                )
                dpg.add_menu_item(
                    label="运行日志", callback=lambda: self._toggle_console(), shortcut="F2"
                )
                dpg.add_menu_item(
                    label="错误抽屉", callback=lambda: self._toggle_error_drawer(),
                    tag="menu_errors",
                )
                dpg.add_separator()
                dpg.add_menu_item(label="帮助", callback=self._show_help, shortcut="F1")

    def _on_toggle_side_menu(self) -> None:
        """Menu entry for the compact-layout side columns."""
        geo = self._geometry()
        side = "tree" if not getattr(geo, "tree_visible", True) else "panel"
        self._toggle_side(side)

    def _on_menu_view(self, _sender: Any, value: Any, name: Any) -> None:
        """Menu checkboxes drive the same action as the view-tab checkboxes."""
        self._apply({"kind": "view", "name": str(name), "value": bool(value)})

    def _on_arrange_previews(self) -> None:
        self._layout_dirty = True
        self._status_hint = "预览停靠条已重新排列"
        self._refresh_labels()

    def _on_hotkey(self, _sender: Any, _key: Any, action: Any) -> None:
        """Keyboard handler: queue the action, never execute it here."""
        self._pending_keys.append(str(action))

    def _build_gizmo_popup(self) -> None:
        """Creates the selected-object gizmo menu once at viewport scope.

        Fake-DPG harnesses in the tests intentionally implement only the
        widgets they exercise, so every popup-specific entry point is probed.
        Without a popup implementation the rest of the UI still builds; the
        keyboard switch and the panel combos remain available.
        """
        dpg = self.dpg
        # ``window`` is DearPyGui's context-manager factory (``add_window`` is
        # the raw call and cannot be used in a ``with`` block, so the old code
        # silently skipped popup creation on the real build).
        window = getattr(dpg, "window", None)
        add_item = getattr(dpg, "add_menu_item", None)
        if window is None or add_item is None:
            return
        try:
            with window(
                label="Gizmo", tag="gizmo_context_menu", popup=True,
                show=False, autosize=True, no_move=True, no_resize=True,
                no_title_bar=True, no_scrollbar=True,
            ):
                add_item(
                    label="平移 Gizmo",
                    callback=lambda: self._queue_command("gizmo_translate"),
                )
                add_item(
                    label="旋转 Gizmo",
                    callback=lambda: self._queue_command("gizmo_rotate"),
                )
                add_item(
                    label="隐藏 Gizmo",
                    callback=lambda: self._queue_command("gizmo_hide"),
                )
        except Exception:  # pragma: no cover - depends on DPG build
            return

    def _on_context_menu_request(
        self, _sender: Any = None, _app_data: Any = None, _user: Any = None
    ) -> None:
        """Right-click handler: record the request; pump owns DPG queries."""
        self._context_menu_request = True

    def _gizmo_target_for_selection(self, preview: Optional[str] = None) -> str:
        """Which object a right-click on this selection should manipulate.

        Tree selection wins (that is what "selected object" means); an
        unassigned selection falls back to the preview being right-clicked, so
        a Tracker feed still opens a menu for the Tracker.
        """
        configured = getattr(self.state, "gizmo_target", "scanner")
        node = str(getattr(self.state, "selected", "") or "")
        target = _TREE_GIZMO_TARGET.get(node)
        if target:
            return target
        if preview and preview.startswith("tracker_"):
            return "tracker"
        if preview and preview.startswith("scanner_"):
            return "scanner"
        return configured

    def _pump_context_menu(self) -> None:
        """Opens the deferred popup for a right-click on a canvas/preview."""
        if not getattr(self, "_context_menu_request", False):
            return
        self._context_menu_request = False
        pos = self._pointer()
        if pos is None:
            return
        x, y = pos
        preview = self._preview_at(x, y)
        if preview is None and not self._in_scene(x, y):
            return  # a right-click on a slider must not steal the keyboard
        target = self._gizmo_target_for_selection(preview)
        self._context_target = target
        configure = getattr(self.dpg, "configure_item", None)
        open_popup = getattr(self.dpg, "open_popup", None)
        has_item = getattr(self.dpg, "does_item_exist", None)
        if configure is None:
            return
        if has_item is not None and not has_item("gizmo_context_menu"):
            return
        try:
            configure("gizmo_context_menu", pos=(int(x), int(y)))
            if open_popup is not None:
                open_popup("gizmo_context_menu")
            else:
                # DPG 2.3.1 ships no ``open_popup``: a ``popup=True`` window
                # created with show=False is opened by configuring show=True.
                configure("gizmo_context_menu", show=True)
        except Exception:  # pragma: no cover - popup support varies
            pass

    def _on_scene_double_click(
        self, _sender: Any = None, _app_data: Any = None, _user: Any = None
    ) -> None:
        """Double-click handler: queue a *hit-tested* reset for pump()."""
        self._pending_keys.append("reset_view_hit")

    def _pump_keys(self) -> None:
        pending = getattr(self, "_pending_keys", None)
        if not pending:
            return
        actions = list(pending)
        del pending[:]
        for action in actions:
            if action == "help":
                self._show_help()
            elif action == "replan":
                self._request_replan()
            elif str(action).startswith("error_action:"):
                try:
                    index = int(str(action).split(":", 1)[1])
                except (IndexError, ValueError):
                    continue
                self._run_error_action(index)
            elif str(action).startswith("focus_preview:"):
                self._focus_preview(str(action).split(":", 1)[1])
            elif str(action).startswith("views:"):
                self._apply_preview_group(str(action).split(":", 1)[1])
            elif str(action).startswith("layers:"):
                # View-tab batch show/hide of one whole layer group.
                try:
                    index_text, value_text = str(action).split(":", 1)[1].split(":", 1)
                    index, value = int(index_text), bool(int(value_text))
                except (IndexError, ValueError):
                    continue
                self._apply_layer_group(index, value)
            elif action == "focus_selection":
                # F3: same path as the tool rail's focus button.
                self._run_rail_command("focus_selection")
            elif action == "toggle_side_panel":
                # F4: same path as the toolbar's pinned-column button.
                self._toggle_side("panel")
            elif action == "import_part":
                self._on_import_part()
            elif action == "import_dialog_enter":
                if getattr(self, "_import_dialog_open", False):
                    self._on_import_confirm()
            elif action == "reset_view":
                self._ensure_3d_scene()
                self._on_reset_view()
            elif action == "reset_view_hit":
                # A double-click on a slider or the tree must not move the
                # camera; the handler is viewport-wide, so test the pointer.
                pos = self._pointer()
                if pos is None:
                    continue
                popout = self._preview_popout_at(pos[0], pos[1])
                if popout is not None:
                    # Double-click in a popped-out cell resets that feed's
                    # zoom/pan (the dock's per-feed ← button also works; the
                    # popup header has a reset-all button).
                    self._reset_preview(popout)
                    self._status_hint = (
                        f"已重置 {_PREVIEW_TITLES.get(popout, popout)} 缩放"
                    )
                    self._refresh_labels()
                    continue
                # The tracker toggle bar sits on top of the picture.  A
                # double-click on a switch (or two quick clicks on two of
                # them) must retoggle the overlay, not dismiss the pair.
                last_toggle = float(
                    getattr(self, "_freeze_bar_click_t", float("-inf"))
                )
                if (
                    getattr(self, "_canvas_freeze", None) is not None
                    and time.monotonic() - last_toggle
                    < _FREEZE_BAR_CLICK_GUARD_S
                ):
                    continue
                if self._canvas_overlay_at(pos[0], pos[1]):
                    continue
                preview = self._preview_at(pos[0], pos[1])
                if preview is not None:
                    # Double-click on a feed promotes it to the main canvas --
                    # the contract the ⊕ button's tooltip has always promised
                    # but nothing actually wired up.
                    self._focus_preview(preview)
                elif self._in_scene(pos[0], pos[1]):
                    frozen = (
                        getattr(self, "_capture_view_active", False)
                        or getattr(self, "_canvas_freeze", None) is not None
                    )
                    if frozen:
                        # A second double-click dismisses the enlarged view --
                        # the only gesture that exits it besides Esc and the
                        # return button (overlay toggles never exit).
                        self._return_to_3d_scene()
                    else:
                        self._ensure_3d_scene()
                        # Double-click on an object frames it; empty space
                        # resets the whole cell -- the industrial-viewer
                        # convention.
                        if not self._focus_at(pos[0], pos[1]):
                            self._on_reset_view()
            elif action == "play":
                self._toggle_playback()
            elif action == "escape_frozen_view":
                # The custom import window owns Esc while it is open: closing
                # the picker takes priority over leaving a frozen canvas or
                # clearing a selection.  Both behaviours below are retained:
                # dismiss the frozen canvas first, otherwise clear selection.
                # The select tool no longer doubles as a deselect action, so
                # Esc and a click on empty canvas are the two ways back to
                # "nothing selected".
                if getattr(self, "_import_dialog_open", False):
                    self._on_import_cancel()
                    continue
                frozen = (
                    getattr(self, "_capture_view_active", False)
                    or getattr(self, "_canvas_freeze", None) is not None
                )
                if frozen:
                    self._return_to_3d_scene()
                elif str(getattr(self.state, "selected", "") or ""):
                    self._apply({"kind": "select", "name": ""})
                    sync = getattr(self, "_sync_tree_selection", None)
                    if sync is not None:
                        sync()
                    refresh = getattr(self, "_refresh_inspector", None)
                    if refresh is not None:
                        refresh()
                    self._status_hint = "已取消选择"
            elif action == "console":
                self._toggle_console()
            elif action == "errors":
                self._toggle_error_drawer()
            elif action == "capture_tab":
                if self.dpg.set_value is not None:
                    self.dpg.set_value("studio_tabs", _TAB_TAGS["取图"])
                self.state.active_tab = "取图"
                self._status_hint = "取图工作台：选来源 → 定位 → 选视图 → 捕获"
            elif action in ("diagnostics", "simulation"):
                label = "诊断" if action == "diagnostics" else "仿真"
                tag = _TAB_TAGS.get(label)
                if tag and self.dpg.set_value is not None:
                    self.dpg.set_value("studio_tabs", tag)
                self.state.active_tab = label
                self._status_hint = f"已切到「{label}」页：查看阻断原因与证据"
            elif action == "gizmo_frame_toggle":
                # W only matters while the manipulator is on screen. Ignored
                # otherwise, exactly like the other canvas shortcuts.
                if getattr(self.state, "gizmo_enabled", True):
                    self._apply({"kind": "gizmo_frame"})
                else:
                    self._status_hint = "Gizmo 已隐藏：先显示手柄才能切换坐标系"

    def _pump_active_tab(self) -> None:
        """Keeps ``state.active_tab`` in step with the visible tab.

        Tab items are created without a callback (the fake-DPG harness builds
        them positionally), so the ribbon polls the tab bar once per frame in
        pump(). Without this, ``to_dict()`` and the diagnostics panel reported
        "规划" no matter which tab the operator was looking at.
        """
        get_value = getattr(self.dpg, "get_value", None)
        if get_value is None:
            return
        try:
            tag = get_value("studio_tabs")
        except (TypeError, ValueError):
            return
        if getattr(self, "_paged_tabs", False) and tag != self._active_page_tag:
            # Paged mode: the value is the single source of truth (a selector
            # click and every ``_open_tab`` / deep link write it); the page
            # visibility and the selector highlight follow it here.
            self._apply_tab_page(str(tag))
        label = _TAB_LABELS.get(str(tag))
        if label is not None and self.state.active_tab != label:
            self.state.active_tab = label

    def _pump_window_state(self) -> None:
        """Reconciles state with windows closed via the title bar X.

        The previews and the help window can be closed by the operator without
        going through the ribbon. Nothing told the workspace, so it kept
        reserving screen space for a hidden preview, ``_preview_at`` kept
        swallowing scene drags in that rectangle, and F1 needed two presses
        (the first one just cleared the stale "open" flag).

        Only a real close counts.  Being covered by another window is not a
        close: the file dialog opened by 导入工件 sits above the help window
        for a moment, but both windows are still open afterwards.
        """
        is_visible = getattr(self.dpg, "is_item_visible", None)
        if is_visible is None:
            return
        if getattr(self, "_help_open", False):
            # The title-bar X clears the window's ``show`` configuration.  Ask
            # for that authoritative flag first: ``is_item_visible`` can also
            # read false while a file dialog or another window is in front,
            # and treating that as a close would silently clear _help_open.
            # The next F1 would then only re-show an already open window.
            closed = None
            getter = getattr(self.dpg, "get_item_configuration", None)
            if getter is not None:
                try:
                    closed = not bool(getter("help_window").get("show"))
                except Exception:  # pragma: no cover - fake/legacy DPG
                    closed = None
            if closed is None:
                try:
                    closed = not bool(is_visible("help_window"))
                except Exception:  # pragma: no cover - DPG build dependent
                    closed = False
            if closed:
                self._help_open = False
        # Feed panels are docked child windows whose ``show`` is owned by
        # :meth:`_arrange_previews`.  A feed that was just checked on (from the
        # 视图 menu, the 视图 page buttons or the toolbar 预览 dropdown) still
        # has show=False here while the dock is collapsed; treating that as an
        # operator close cleared the state before _pump_layout could reopen the
        # dock -- which is why "after unchecking all four nothing opens it
        # again".  Only reconcile once the pending layout has been applied.
        if getattr(self, "_layout_dirty", False):
            return
        for name in list(getattr(self, "view_windows", {})):
            if not self.view_windows.get(name):
                continue
            # Docked previews are child windows: before their first layout DPG
            # has no ``visible`` state key at all, and ``is_item_visible``
            # raises KeyError. The authoritative "should this feed be open"
            # flag is the widget's ``show`` configuration, so prefer that and
            # only fall back to the old visibility query.
            # Docked feed panels: the panel's ``show`` is the authoritative
            # "is this feed open" flag. A hidden panel has no ``visible`` state
            # key before its first layout, and ``is_item_visible`` raises
            # KeyError there.
            shown = None
            getter = getattr(self.dpg, "get_item_configuration", None)
            if getter is not None:
                try:
                    shown = bool(getter(f"view_panel_{name}").get("show"))
                except Exception:  # pragma: no cover - fake/legacy DPG
                    shown = None
            if shown is None:
                try:
                    shown = bool(is_visible(f"view_panel_{name}"))
                except Exception:  # pragma: no cover - not laid out yet
                    continue
            if shown:
                continue
            self.view_windows[name] = False
            self.state.views[name] = False
            self._layout_dirty = True
            for tag in (
                f"chk_{name}",
                f"menu_view_{name}",
                f"view_toggle_{name}",
                f"pick_view_{name}",
            ):
                if self._has_item(tag):
                    self.dpg.set_value(tag, False)

    def _pump_commands(self) -> None:
        """Drains commands that need a DPG read into the render thread.

        The IK target fields and the teach-point combo can only be read through
        DPG. Doing that inside the button callback breaks the callback/pump
        split: DPG may flush a queued callback during viewport teardown on a
        thread we never adopted, and the native query then aborts the process.
        """
        pending = getattr(self, "_pending_commands", None)
        if not pending:
            return
        commands = list(pending)
        del pending[:]
        leftover: List[str] = []
        for command in commands:
            if command == "ik":
                self._run_ik_solve()
            elif command == "teach_recall":
                self._run_teach_recall()
            elif command == "capture_locate":
                self._run_capture_locate()
            elif command == "capture":
                self._run_capture()
            elif command == "capture_show":
                self._show_capture_result()
            elif command == "capture_back":
                self._return_to_3d_scene()
            elif command == "freeze_markers":
                # Frozen tracker-pair overlay toggles: re-render in place,
                # never dismiss the enlarged view.
                self._toggle_freeze_overlay("detections")
            elif command == "freeze_ids":
                self._toggle_freeze_overlay("marker_ids")
            elif command in ("gizmo_translate", "gizmo_rotate", "gizmo_hide"):
                target = getattr(self, "_context_target", "") or self.state.gizmo_target
                if target in studio_state.GIZMO_TARGETS:
                    self._apply({"kind": "gizmo_target", "value": target})
                if command == "gizmo_translate":
                    self._apply({"kind": "gizmo_mode", "value": "translate"})
                    self._apply({"kind": "gizmo_toggle", "value": True})
                    self._ensure_gizmo_target_visible()
                elif command == "gizmo_rotate":
                    self._apply({"kind": "gizmo_mode", "value": "rotate"})
                    self._apply({"kind": "gizmo_toggle", "value": True})
                    self._ensure_gizmo_target_visible()
                else:
                    self._apply({"kind": "gizmo_toggle", "value": False})
            elif command == "capture_tab":
                if self.dpg.set_value is not None:
                    self.dpg.set_value("studio_tabs", _TAB_TAGS["取图"])
                self.state.active_tab = "取图"
            elif str(command).startswith("score_station:"):
                try:
                    value = int(str(command).split(":", 1)[1])
                except (TypeError, ValueError):
                    value = -1
                if 0 <= value < self._station_count():
                    self._apply({"kind": "station_index", "value": value})
            elif str(command).startswith("score_locate:"):
                try:
                    self._locate_score_alert(int(str(command).split(":", 1)[1]))
                except (TypeError, ValueError):
                    pass
            elif str(command).startswith("popout_preview:"):
                self._toggle_popout_preview(str(command).split(":", 1)[1])
            elif command == "popout_close":
                self._close_preview_popout()
            elif command == "popout_reset_zoom":
                self._reset_popout_previews()
            elif str(command).startswith("rail:"):
                self._run_rail_command(str(command).split(":", 1)[1])
            elif str(command).startswith("wf:"):
                step_id = str(command).split(":", 1)[1]
                step = next(
                    (s for s in studio_ui.WORKFLOW_STEPS if s[0] == step_id), None
                )
                if step is not None:
                    self._open_tab(
                        step[3], f"工作流 {step[1]} {step[2]}：已切到「{step[3]}」页"
                    )
            elif str(command).startswith("tp_"):
                handler = getattr(self, "_handle_trajectory_command", None)
                if handler is not None:
                    handler(str(command))
            else:
                # Key-style UI actions (``views:*``, ``focus_preview:*``,
                # ``console``, ``errors``, …) are dispatched by ``_pump_keys``.
                # Buttons in the 视图 page, the dock header and the toolbar
                # popup enqueue them through ``_queue_command``, which lands
                # here; silently ignoring them is why those buttons did
                # nothing.  Forward the leftovers to the same dispatcher.
                leftover.append(str(command))
        if leftover:
            pending_keys = getattr(self, "_pending_keys", None)
            if pending_keys is None:
                pending_keys = self._pending_keys = []
            pending_keys.extend(leftover)
            pump_keys = getattr(self, "_pump_keys", None)
            if pump_keys is not None:
                pump_keys()

    # ------------------------------------------------------------------
    # Form helpers
    # ------------------------------------------------------------------
    def _row_widths(self) -> Tuple[int, int]:
        """Label/field widths that fit the control column.

        The panel is ~354 px of usable width on a 1440 screen while the fixed
        row was 176 + 6 + 220 = 418 px: the right end of every slider and the
        spin buttons of every numeric input were clipped, on every resolution
        below 2560 at 150% scaling. Descend from the design widths instead of
        overflowing, and never go below a readable minimum.
        """
        geo = self._geometry()
        available = max(240, int(geo.panel_w) - 56)  # scroll padding + spacing
        # Fixed 110 px label column (the redesign grid); the control column
        # takes the remainder.  Only on a panel too narrow to hold both
        # minimums does the label shrink so the field never clips.
        label = max(96, min(_LABEL_W, 110))
        if label + 120 + 14 > available:
            label = max(96, available - 120 - 14)
        field = max(120, available - label - 14)
        return label, field

    def _switch_widths(self) -> Tuple[int, int]:
        """(label, switch) widths of a switch row.

        The label gets the larger share: Chinese captions such as
        "标志点识别 / 双目匹配" are ~10 glyphs wide and were clipped when the
        pill took everything the old fixed 120 px label left over.
        """
        available = max(240, int(self._geometry().panel_w) - 56)
        switch = max(88, min(112, int(available * 0.30)))
        label = max(120, available - switch - 7)
        return label, switch

    def _sync_panel_widths(self) -> None:
        """Re-fits every registered panel control to the current column.

        ``_form_row`` / ``_toggle_row`` size their widgets once at build time;
        widening the panel afterwards used to leave them hugging the left
        edge with dead space on the right.  Each re-flow re-runs this, so the
        control column always ends at the same x as the panel's right edge.
        """
        configure = getattr(self.dpg, "configure_item", None)
        if configure is None:
            return
        label_w, field_w = self._row_widths()
        available = max(240, int(self._geometry().panel_w) - 56)
        _switch_label, switch_w = self._switch_widths()
        # Equal-split rows: the gaps between DPG group items cost ~7 px each.
        half_w = max(88, (available - 7) // 2)
        third_w = max(88, (available - 14) // 3)
        quarter_w = max(72, (available - 21) // 4)
        widths = {
            "field": field_w,
            "switch": switch_w,
            "half": half_w,
            "third": third_w,
            "quarter": quarter_w,
            "full": available,
            # Pendant header buttons: what the title and the axis count leave.
            "jbtn": max(56, (available - 204) // 3),
            # A bordered card inside a section card: one border + padding each.
            "card": max(200, available - 24),
            "kpi": max(88, (available - 18) // 3),
        }
        targets = list(getattr(self, "_panel_stretch", []) or [])
        exists = getattr(self.dpg, "does_item_exist", None)
        for tag, kind in _PANEL_STRETCH_TAGS.items():
            if exists is not None and not exists(tag):
                continue
            targets.append((tag, kind))
        for item, kind in targets:
            width = widths.get(kind)
            if width is None:
                width = self._weighted_width(kind, available, field_w)
            try:
                configure(item, width=width)
            except Exception:  # pragma: no cover - stale/deleted item
                pass
        self._sync_text_wraps()

    @staticmethod
    def _weighted_width(kind: str, available: int, default: int) -> int:
        """Width of one cell of a weighted row (``"row:<index>/<w0>,<w1>,..."``).

        A row of mixed controls (a combo plus two buttons) cannot use the equal
        ``half`` / ``third`` kinds; the weights say how the usable width is
        split.  The ~7 px gap DearPyGui leaves between group items is charged
        before the split, so the last cell ends at the panel's right edge.
        """
        try:
            head, _, tail = str(kind).partition("/")
            if not head.startswith("row:"):
                return default
            index = int(head[4:])
            weights = [max(0.01, float(part)) for part in tail.split(",")]
            usable = max(1, int(available) - 7 * (len(weights) - 1))
            return max(48, int(usable * weights[index] / sum(weights)))
        except (ValueError, IndexError):
            return default

    def _sync_text_wraps(self) -> None:
        """Re-wraps the panel's full-row text to the live column width.

        Hint and readout lines are built with ``wrap=self._wrap()`` -- the
        width of the panel *at build time*.  After the column widened they kept
        breaking at the old, narrow measure, so every explanation stayed a thin
        ragged column on the left of a wide panel.  Only full-row wraps (>=
        200 px) are touched; the small label wraps beside a field are left as
        they are.
        """
        dpg = self.dpg
        children = getattr(dpg, "get_item_children", None)
        item_type = getattr(dpg, "get_item_type", None)
        get_config = getattr(dpg, "get_item_configuration", None)
        configure = getattr(dpg, "configure_item", None)
        exists = getattr(dpg, "does_item_exist", None)
        if None in (children, item_type, get_config, configure):
            return
        if exists is not None and not exists("control_scroll"):
            return
        wrap = int(self._wrap())
        if wrap == int(getattr(self, "_wrap_synced", 0)):
            return
        stack: List[Any] = ["control_scroll"]
        seen = 0
        while stack and seen < 4000:
            node = stack.pop()
            try:
                slots = children(node) or {}
            except Exception:  # pragma: no cover - stale item
                continue
            for kids in (slots.values() if isinstance(slots, dict) else ()):
                for kid in kids or ():
                    seen += 1
                    stack.append(kid)
                    try:
                        if not str(item_type(kid)).endswith("mvText"):
                            continue
                        current = int(get_config(kid).get("wrap", 0) or 0)
                        if current >= 200 and current != wrap:
                            configure(kid, wrap=wrap)
                    except Exception:  # pragma: no cover - stale item
                        continue
        self._wrap_synced = wrap

    def _form_row(
        self, label: str, adder: Callable[[int], Any], *, mono: bool = False
    ) -> Any:
        """One labelled control row on a strict 40/60 grid.

        DearPyGui puts a widget's ``label`` to its *right*, which reads as
        "1.000 目标覆盖率" and leaves the left edge ragged.  A fixed label
        column plus one fixed field column makes every control in the form
        start at the same x; ``mono=True`` also gives numeric fields digits
        that line up with each other instead of drifting with the glyph.
        """
        dpg = self.dpg
        label_w, field_w = self._row_widths()
        with dpg.group(horizontal=True):
            label_item = dpg.add_button(label=label, width=label_w)
            self._apply_item_theme(label_item, "studio_theme_label")
            spacer = getattr(dpg, "add_spacer", None)
            if spacer is not None:
                spacer(width=6)
            item = adder(field_w)
        if mono:
            self._mono_font(item)
        # The field was fitted to the panel width *at build time*; register it
        # so _sync_panel_widths can re-fit it whenever the column re-flows.
        stretch = getattr(self, "_panel_stretch", None)
        if stretch is not None:
            stretch.append((item, "field"))
        return item

    # -- switch rows ------------------------------------------------------
    def _toggle_row(
        self,
        label: str,
        tag: str,
        on: bool,
        kind: str,
        getter: Callable[[Any], bool],
        tip: str = "",
    ) -> Any:
        """A pill switch instead of a bare checkbox.

        DearPyGui has no switch widget, so the switch is a two-state button:
        filled accent with "● 开" when on, dark surface with "○ 关" when off.
        The row keeps a text label on the left (the checkbox put its label on
        the right, which is why every list in the old panel was ragged) and the
        state is a word, not only a tick mark.
        """
        dpg = self.dpg
        switch_label_w, _switch_w = self._switch_widths()
        with dpg.group(horizontal=True):
            label_item = dpg.add_button(label=label, width=switch_label_w)
            self._apply_item_theme(label_item, "studio_theme_label")
            item = dpg.add_button(
                label=self._switch_text(on),
                tag=tag,
                width=96,
                callback=self._on_toggle_row,
                user_data=(str(kind), tag, getter),
            )
            self._apply_item_theme(
                item, "studio_theme_switch_on" if on else "studio_theme_switch_off"
            )
        self._add_tip(item, tip)
        stretch = getattr(self, "_panel_stretch", None)
        if stretch is not None:
            stretch.append((item, "switch"))
        return item

    @staticmethod
    def _switch_text(on: bool) -> str:
        return "● 开" if on else "○ 关"

    def _on_toggle_row(
        self, _sender: Any = None, _app_data: Any = None, user: Any = None
    ) -> None:
        """Flips one switch.  Only state is written here; the look follows."""
        if not user:
            return
        kind, tag, getter = user
        try:
            value = not bool(getter(self.state))
        except Exception:  # pragma: no cover - defensive
            return
        self._apply({"kind": kind, "value": value})
        self._sync_switch(tag, value)

    def _sync_switch(self, tag: str, on: bool) -> None:
        """Rewrites a switch's label and theme after the state changed."""
        configure = getattr(self.dpg, "configure_item", None)
        if configure is None or not self._has_item(tag):
            return
        try:
            configure(tag, label=self._switch_text(bool(on)))
        except Exception:  # pragma: no cover - depends on DPG build
            return
        self._apply_item_theme(
            tag, "studio_theme_switch_on" if on else "studio_theme_switch_off"
        )

    def _section(self, label: str, tag: str, *, open_it: bool = True) -> Any:
        """One accordion section: a themed header holding its own rows.

        The header carries the raised panel tone with accent text -- the same
        band-then-body rhythm industrial HMIs use -- so a panel of twelve
        sections still reads as modules, not as one wall of rows.
        """
        # DPG exposes containers twice: ``add_collapsing_header`` returns an ID,
        # ``collapsing_header`` is the context manager.  With a ``with`` block
        # only the latter is usable -- the former raises "'str' object does not
        # support the context manager protocol".
        maker = getattr(self.dpg, "collapsing_header", None)
        if maker is None:  # pragma: no cover - very old DPG build / test double
            return self.dpg.group()
        key = self._page_key(tag)
        item = maker(label=label, tag=tag, default_open=bool(open_it))
        # The header takes its page's hue (``studio_theme_section_<page>``);
        # the neutral ``studio_theme_section`` stays registered for the tree
        # rows that share it, and is the fallback if a hue theme is missing.
        self._apply_item_theme(tag, f"studio_theme_section_{key}")
        return _SectionCard(self, item, tag, key)

    def _fit_section_cards(self) -> None:
        """Sizes every visible section card to its measured content.

        Runs from ``pump()``.  A card is only measured while its body is on
        screen (the page is open and the header expanded); a hidden or collapsed
        card keeps its last height.  Text that re-wraps after a column resize
        changes the body height, and the next frame's measurement follows it.
        """
        cards = getattr(self, "_section_cards", None)
        if not cards:
            return
        dpg = self.dpg
        get_size = getattr(dpg, "get_item_rect_size", None)
        visible = getattr(dpg, "is_item_visible", None)
        configure = getattr(dpg, "configure_item", None)
        if get_size is None or visible is None or configure is None:
            return
        heights = self.__dict__.setdefault("_section_card_h", {})
        for card, body in cards:
            try:
                if not visible(body):
                    continue
                body_h = int(list(get_size(body))[1])
            except Exception:  # pragma: no cover - not laid out yet
                continue
            if body_h <= 0:
                continue
            want = body_h + _SECTION_CARD_PAD_H
            if abs(int(heights.get(card, 0)) - want) <= 1:
                continue
            try:
                configure(card, height=int(want))
                heights[card] = want
            except Exception:  # pragma: no cover - stale item
                continue

    def _page_key(self, tag: str = "") -> str:
        """ASCII theme key of the page a widget is being built for."""
        label = str(getattr(self, "_current_tab", "") or "") or studio_ui.SECTION_TABS.get(
            str(tag), "规划"
        )
        return studio_ui.TAB_KEYS.get(label, "plan")

    def _band(self, text: str, tag: Any = None, *, mono: bool = False) -> Any:
        """A full-width, hue-tinted sub-title band (step / group heading).

        Replaces the bare ``separator + text`` pair that every plain page used
        for its sub-headings: a band in the page hue is visible from across the
        room, a hairline and a line of the same-coloured text are not.  It is a
        flat button (an exact-width, left-aligned label) registered for stretch,
        so it always spans the panel.
        """
        kwargs: Dict[str, Any] = {"label": text, "width": 200, "height": 28}
        if tag is not None:
            kwargs["tag"] = tag
        item = self.dpg.add_button(**kwargs)
        self._apply_item_theme(item, f"studio_theme_band_{self._page_key()}")
        stretch = getattr(self, "_panel_stretch", None)
        if stretch is not None:
            stretch.append((item, "full"))
        return item

    def _stretch(self, item: Any, kind: str) -> Any:
        """Registers ``item`` so every re-flow re-fits it to the live column."""
        stretch = getattr(self, "_panel_stretch", None)
        if stretch is not None and item is not None:
            stretch.append((item, kind))
        return item

    # -- right-panel pages ------------------------------------------------
    def _init_paged_tabs(self) -> bool:
        """Switches the right panel from native tabs to hue-coloured pages.

        Needs a value registry to hold the active page tag under the legacy
        ``studio_tabs`` name (every ``set_value("studio_tabs", ...)`` caller and
        the per-frame poll keep working unchanged).  A DPG double without the
        registry keeps the native tab bar.
        """
        dpg = self.dpg
        registry = getattr(dpg, "value_registry", None)
        maker = getattr(dpg, "add_string_value", None)
        if registry is None or maker is None or getattr(dpg, "group", None) is None:
            return False
        try:
            with registry():
                maker(default_value="tab_planning", tag="studio_tabs")
        except Exception:  # pragma: no cover - depends on DPG build
            return False
        self._paged_tabs = True
        self._tab_pages: List[Tuple[str, str]] = []
        self._active_page_tag = "tab_planning"
        return True

    def _tab_page(self, label: str, tag: str) -> Any:
        """One right-panel page: a native tab, or a switchable group (paged)."""
        dpg = self.dpg
        if not getattr(self, "_paged_tabs", False):
            return dpg.tab(label=label, tag=tag)
        pages = getattr(self, "_tab_pages", None)
        if pages is None:
            pages = self._tab_pages = []
        first = not pages
        pages.append((label, tag))
        return _PageContext(self, label, dpg.group(tag=tag, show=first))

    def _build_tab_selector(self) -> None:
        """Two rows of page buttons, each in its page hue, spanning the panel."""
        dpg = self.dpg
        with dpg.group(tag="tab_selector"):
            for row_index, row in enumerate(studio_ui.TAB_ROWS):
                weights = ",".join("1" for _ in row)
                with dpg.group(horizontal=True, tag=f"tab_selector_row_{row_index}"):
                    for column, label in enumerate(row):
                        key = studio_ui.TAB_KEYS[label]
                        button = dpg.add_button(
                            label=label,
                            tag=f"tabsel_{key}",
                            width=96,
                            height=_TAB_SELECTOR_ROW_H,
                            callback=self._on_tab_select,
                            user_data=_TAB_TAGS[label],
                        )
                        self._apply_item_theme(button, f"studio_theme_tabsel_{key}_off")
                        self._stretch(button, f"row:{column}/{weights}")

    def _on_tab_select(
        self, _sender: Any = None, _app_data: Any = None, user_data: Any = None
    ) -> None:
        """Selector click: only the active-page value is written here."""
        if not user_data:
            return
        setter = getattr(self.dpg, "set_value", None)
        if setter is not None:
            setter("studio_tabs", str(user_data))

    def _apply_tab_page(self, tag: str) -> None:
        """Shows exactly one page and lights the matching selector button."""
        configure = getattr(self.dpg, "configure_item", None)
        if configure is None:
            return
        for label, page in list(getattr(self, "_tab_pages", []) or []):
            try:
                configure(page, show=(page == tag))
            except Exception:  # pragma: no cover - stale item
                pass
            key = studio_ui.TAB_KEYS.get(label, "plan")
            self._apply_item_theme(
                f"tabsel_{key}",
                f"studio_theme_tabsel_{key}_{'on' if page == tag else 'off'}",
            )
        scroller = getattr(self.dpg, "set_y_scroll", None)
        if scroller is not None:
            try:
                scroller("control_scroll", 0.0)
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        self._active_page_tag = str(tag)
        self._follow_pendant(str(tag))

    def _follow_pendant(self, tag: str) -> None:
        """Opens the pendant on the 运动学 page and folds it away elsewhere.

        The pendant used to be pinned open on every page; with the page
        selector above it, the tab area was left ~320 px tall and every page
        but the first section fell below the fold.  The sliders now follow the
        page that needs them, and a one-line stub keeps them one click away on
        every other page.  Once the operator toggles the pendant by hand that
        choice wins for the rest of the session.
        """
        if getattr(self, "_joint_dock_pinned", False):
            return
        wanted = tag == "tab_kinematics"
        if wanted != bool(getattr(self, "_joint_dock_open", True)):
            self._toggle_joint_dock(auto=True)

    def _build_planning_tab(self) -> None:
        """Three folding modules: objects, parameters, plan.

        The panel used to be one long column of labels and checkboxes with no
        hierarchy: the operator had to read every line to find the two fields
        that mattered, and the primary action sat in the middle of the scroll
        area.  Three sections give the form a shape; the action itself is pinned
        under the panel (see :meth:`_build_action_bar`).
        """
        dpg = self.dpg
        state = self.state
        with self._tab_page("规划", "tab_planning"):
            # -- ① selected object ----------------------------------------
            # The left scene tree is the single global object list; the right
            # panel no longer repeats a layer checkbox tree or import button.
            # It shows only the currently selected object's information card.
            with self._section("① 当前选中对象", "sect_objects", open_it=True):
                dpg.add_text(
                    "左侧「场景对象」树是唯一对象列表；在树或 3D 视口中点选后在此查看。",
                    wrap=self._wrap(),
                )
                dpg.add_text("当前选中", tag="inspector_title")
                dpg.add_text("名称：—", tag="inspector_name", wrap=self._wrap())
                dpg.add_text("类型：—", tag="inspector_type", wrap=self._wrap())
                dpg.add_text("图层：—", tag="inspector_layer", wrap=self._wrap())
                dpg.add_text("可见：—", tag="inspector_visible", wrap=self._wrap())
                dpg.add_text("包围盒：—", tag="inspector_box", wrap=self._wrap())
                dpg.add_text("位姿中心：—", tag="inspector_pose", wrap=self._wrap())
                label_w, _field_w = self._row_widths()
                with dpg.group(horizontal=True, tag="inspector_vis_row"):
                    label_item = dpg.add_button(
                        label="可见性", width=self._switch_widths()[0]
                    )
                    self._apply_item_theme(label_item, "studio_theme_label")
                    switch = dpg.add_button(
                        label=self._switch_text(True),
                        tag="chk_inspector_visible",
                        width=96,
                        callback=lambda: self._on_inspector_visibility_toggle(),
                    )
                    self._apply_item_theme(switch, "studio_theme_switch_on")
                    stretch = getattr(self, "_panel_stretch", None)
                    if stretch is not None:
                        stretch.append((switch, "switch"))
                self._add_tip(
                    switch, "切换当前选中对象所在图层的可见性（与场景树复选框同步）"
                )
                # Own row: the visibility row already uses the full panel
                # width (fixed label + 96 px switch), a third button would
                # clip on a 354 px column.
                focus_btn = dpg.add_button(
                    label="⊕ 聚焦选中",
                    tag="btn_inspector_focus",
                    width=140,
                    callback=lambda: self._queue_command("rail:focus_selection"),
                )
                stretch = getattr(self, "_panel_stretch", None)
                if stretch is not None:
                    stretch.append((focus_btn, "full"))
                self._add_tip(
                    focus_btn, "把 3D 视口对准当前选中的对象（F3 同效）"
                )

            # -- ② parameters ----------------------------------------------
            with self._section("② 属性与参数", "sect_params", open_it=True):
                self._form_row(
                    "保真度",
                    lambda width: dpg.add_combo(
                        items=[_display_label(_FIDELITY_LABELS, v) for v in studio_state.FIDELITY_LEVELS],
                        default_value=_display_label(_FIDELITY_LABELS, state.fidelity),
                        width=width,
                        tag="combo_fidelity",
                        callback=lambda _s, v: self._apply(
                            {"kind": "fidelity", "value": _wire_value(_FIDELITY_LABELS, v)}
                        ),
                    ),
                )
                self._form_row(
                    "传感器",
                    lambda width: dpg.add_combo(
                        items=[_display_label(_SENSOR_LABELS, v) for v in studio_state.SENSOR_TYPES],
                        default_value=_display_label(_SENSOR_LABELS, state.sensor),
                        width=width,
                        tag="combo_sensor",
                        callback=lambda _s, v: self._apply(
                            {"kind": "sensor", "value": _wire_value(_SENSOR_LABELS, v)}
                        ),
                    ),
                )
                self._form_row(
                    "目标覆盖率",
                    lambda width: dpg.add_slider_float(
                        min_value=0.5,
                        max_value=1.0,
                        default_value=state.target_coverage,
                        width=width,
                        format="%.2f",
                        clamped=True,
                        callback=lambda _s, v: self._apply(
                            {"kind": "target_coverage", "value": v}
                        ),
                    ),
                    mono=True,
                )
                self._form_row(
                    "碰撞余量 (mm)",
                    lambda width: dpg.add_input_float(
                        min_value=0.0,
                        max_value=50.0,
                        default_value=state.safety_margin_mm,
                        width=width,
                        format="%.1f",
                        step=0.5,
                        callback=lambda _s, v: self._apply(
                            {"kind": "safety_margin", "value": v}
                        ),
                    ),
                    mono=True,
                )
                self._form_row(
                    "Tracker N_min",
                    lambda width: dpg.add_input_int(
                        min_value=3,
                        max_value=12,
                        default_value=state.tracker_n_min,
                        width=width,
                        step=1,
                        callback=lambda _s, v: self._apply(
                            {"kind": "tracker_n_min", "value": v}
                        ),
                    ),
                    mono=True,
                )
                self._toggle_row(
                    "启用遮挡判据", "chk_occlusion", bool(state.occlusion),
                    "occlusion", lambda st: bool(st.occlusion),
                    "显式遮挡判据：关闭后退化为仅视场/景深筛选",
                )
                dpg.add_text(
                    "参数只改变下一次规划，当前场景在规划成功前保持不变。",
                    wrap=self._wrap(),
                )

            # -- ③ plan ----------------------------------------------------
            with self._section("③ 路径规划", "sect_plan", open_it=True):
                dpg.add_text("规划状态：—", tag="param_state", wrap=self._wrap())
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label="» 播放 / ‖",
                        tag="btn_plan_play",
                        callback=self._toggle_playback,
                    )
                    dpg.add_button(
                        label="« 上一站",
                        tag="btn_plan_prev",
                        callback=lambda: self._apply({"kind": "station", "value": -1}),
                    )
                    dpg.add_button(
                        label="下一站 »",
                        tag="btn_plan_next",
                        callback=lambda: self._apply({"kind": "station", "value": 1}),
                    )


    def _tree_summary(self) -> str:
        """Header count for the scene tree: groups and leaf rows below them."""
        groups = studio_state.TREE_GROUPS
        leaves = sum(len(members) for members in groups.values())
        return f"{len(groups)} 组 · {leaves} 项"

    def _build_tree_panel(self, width: int = 340, height: int = 700) -> None:
        """Left scene tree, built the way industrial simulation shells do it.

        Three hierarchy cues stack before any label is read:

        * each subsystem group owns a **tinted header band** (its own hue over
          the raised panel surface) carrying the disclosure chevron, the
          subsystem badge, a body-font name with its member count, and the
          whole-group eye at the right edge;
        * leaf rows drop to the caption tier on a tight pitch, indented so the
          box-drawing guide column hangs exactly under the chevron, with the
          subsystem badge repeating the group hue;
        * visibility lives in one compact **eye column pinned to the right**,
          the convention operators know from RoboDK / Process Simulate, instead
          of a body-font checkbox squatting in the middle of every row.

        A filter box narrows the tree live (matching groups auto-expand), and
        expand / collapse-all reach every group in one click.  Hidden objects
        stay listed but recede to the muted tier.  The header stays pinned and
        the tree body scrolls on its own.

        Groups and members still come from :data:`studio_state.SCENE_TREE` /
        :data:`studio_state.TREE_GROUPS` instead of a second hand-written copy,
        so a new layer can never appear in one place and be missing in the
        other.  The object inspector stays in the right panel.
        """
        dpg = self.dpg
        palette = studio_ui.PALETTE
        spacer = getattr(dpg, "add_spacer", None)
        inner = max(120, int(width) - 2 * studio_layout.WINDOW_PAD)
        name_w = studio_ui.tree_name_width(inner)
        with dpg.child_window(
            label="场景树",
            tag="tree_panel",
            width=width,
            height=height,
            border=True,
            no_scrollbar=True,
        ):
            with dpg.group(horizontal=True, tag="tree_header"):
                dpg.add_text("场景对象", tag="tree_panel_title")
                summary = dpg.add_text(
                    self._tree_summary(),
                    tag="tree_summary",
                    color=palette["text_muted"],
                )
                self._caption_font(summary)
            with dpg.group(horizontal=True, tag="tree_filter_row"):
                filter_box = dpg.add_input_text(
                    tag="tree_filter",
                    hint="筛选对象 / 图层…",
                    width=max(80, inner - 116),
                    callback=lambda _s, text, _u: self._apply_tree_filter(
                        str(text or "")
                    ),
                    user_data="tree_filter",
                )
                self._caption_font(filter_box)
                self._add_tip(
                    filter_box, "按名称 / 图层 / 节点 id 筛选，命中分组自动展开"
                )
                expand_all = dpg.add_button(
                    label="展开",
                    tag="btn_tree_expand_all",
                    width=52,
                    callback=lambda _s, _v, u: self._set_all_tree_groups(True),
                    user_data="expand_all",
                )
                self._caption_font(expand_all)
                self._add_tip(expand_all, "展开全部子分组")
                collapse_all = dpg.add_button(
                    label="收起",
                    tag="btn_tree_collapse_all",
                    width=52,
                    callback=lambda _s, _v, u: self._set_all_tree_groups(False),
                    user_data="collapse_all",
                )
                self._caption_font(collapse_all)
                self._add_tip(collapse_all, "收起全部子分组")
            with dpg.group(horizontal=True, tag="tree_actions"):
                import_btn = dpg.add_button(
                    label="＋ 导入工件",
                    tag="btn_tree_import",
                    callback=self._on_import_part,
                    width=126,
                )
                self._caption_font(import_btn)
                self._add_tip(import_btn, "导入工件（STL / OBJ / PLY / STEP / IGES）")
                show_all = dpg.add_button(
                    label="全部显示",
                    tag="btn_tree_show_all",
                    callback=self._on_show_all_layers,
                    width=104,
                )
                self._caption_font(show_all)
                self._add_tip(show_all, "恢复显示全部场景图层")
            part = dpg.add_text("工件：未导入", tag="part_path_text", wrap=inner)
            self._caption_font(part)
            # Lightweight guide pulse beside the workpiece node while the
            # scene has no imported part; cleared after a successful import.
            pulse = dpg.add_text(
                "● 待导入工件 — 点击「＋ 导入工件」或拖拽模型文件",
                tag="tree_workpiece_hint",
                color=palette["accent"],
                show=not bool(getattr(self.state, "part_path", "")),
            )
            self._caption_font(pulse)
            dpg.add_separator()
            # The body is its own scroll region: the header (title, filter,
            # import, reveal-all) never scrolls away while the hierarchy is long.
            with dpg.child_window(
                tag="tree_body",
                width=inner,
                height=max(80, int(height) - _TREE_BODY_HEADER_H),
                border=False,
            ):
                self._apply_item_theme("tree_body", "studio_theme_tree_body")
                label_by_id = {item[0]: item[1] for item in studio_state.SCENE_TREE}
                layer_by_id = {item[0]: item[2] for item in studio_state.SCENE_TREE}
                for group_id, members in studio_state.TREE_GROUPS.items():
                    layers = studio_state.tree_group_layers(group_id)
                    group_label = label_by_id.get(group_id, group_id)
                    group_glyph = studio_ui.TREE_ICONS.get(group_id, "□")
                    group_tone = studio_ui.TREE_TONES.get(group_id, "text_dim")
                    with dpg.group(tag=f"tree_branch_{group_id}"):
                        # ---- tinted group band --------------------------
                        with dpg.child_window(
                            tag=f"tree_band_{group_id}",
                            width=inner,
                            height=studio_ui.TREE_BAND_H,
                            border=False,
                            no_scrollbar=True,
                        ):
                            self._apply_item_theme(
                                f"tree_band_{group_id}",
                                f"studio_theme_tree_band_{group_id}",
                            )
                            with dpg.group(
                                horizontal=True, tag=f"tree_group_row_{group_id}"
                            ):
                                # 2 px main-colour vertical bar on the left.
                                with dpg.child_window(
                                    tag=f"tree_band_bar_{group_id}",
                                    width=2,
                                    height=studio_ui.TREE_BAND_H - 4,
                                    border=False,
                                    no_scrollbar=True,
                                ):
                                    pass
                                self._apply_item_theme(
                                    f"tree_band_bar_{group_id}",
                                    "studio_theme_tree_bar",
                                )
                                chevron = dpg.add_button(
                                    label=studio_ui.TREE_CHEVRON_OPEN,
                                    tag=f"tree_expand_{group_id}",
                                    width=studio_ui.TREE_CHEVRON_W,
                                    callback=lambda _s, _v, g: self._toggle_tree_group(g),
                                    user_data=group_id,
                                )
                                self._apply_item_theme(
                                    chevron, "studio_theme_tree_chevron"
                                )
                                self._caption_font(chevron)
                                self._add_tip(chevron, f"展开 / 收起「{group_label}」")
                                g_icon = dpg.add_text(
                                    group_glyph,
                                    color=palette[group_tone],
                                    tag=f"tree_gicon_{group_id}",
                                )
                                self._caption_font(g_icon)
                                self._add_tip(g_icon, group_label)
                                group_headline = _tree_primary_label(group_label)
                                group_sel = dpg.add_selectable(
                                    label=f"{group_headline} · {len(members)}",
                                    width=name_w,
                                    tag=f"tree_sel_{group_id}",
                                    callback=lambda _s, _v, n: self._on_tree_select(n),
                                    user_data=group_id,
                                )
                                self._add_tip(
                                    group_sel,
                                    f"{group_label}：{len(members)} 个子项，点击选中该组",
                                )
                                box = dpg.add_checkbox(
                                    tag=f"tree_group_{group_id}",
                                    # A group eye is "on" only when every member
                                    # is drawn: arm parts have their own switches
                                    # on top of the shared layer.
                                    default_value=studio_state.tree_group_visible(
                                        self.state, group_id
                                    ),
                                    callback=lambda _s, v, g: self._apply(
                                        {"kind": "tree_group", "name": g, "value": v}
                                    ),
                                    user_data=group_id,
                                )
                                self._caption_font(box)
                                self._apply_item_theme(box, "studio_theme_tree_eye")
                                self._add_tip(
                                    box, f"{group_label}：整组显示 / 隐藏（{len(members)} 项）"
                                )
                        # ---- indented leaves ----------------------------
                        with dpg.group(tag=f"tree_children_{group_id}"):
                            last_index = len(members) - 1
                            for index, node_id in enumerate(members):
                                layer = layer_by_id.get(node_id, "")
                                label = label_by_id.get(node_id, node_id)
                                headline = _tree_primary_label(label)
                                tone = studio_ui.TREE_TONES.get(layer, "text_dim")
                                glyph = studio_ui.TREE_ICONS.get(layer, "□")
                                elbow = (
                                    studio_ui.TREE_BRANCH_LAST
                                    if index == last_index
                                    else studio_ui.TREE_BRANCH
                                )
                                with dpg.group(
                                    horizontal=True, tag=f"tree_row_{node_id}"
                                ):
                                    if spacer is not None:
                                        spacer(width=studio_ui.TREE_INDENT)
                                    guide = dpg.add_button(
                                        label=elbow,
                                        tag=f"tree_elbow_{node_id}",
                                        width=studio_ui.TREE_ELBOW_W,
                                    )
                                    self._apply_item_theme(
                                        guide, "studio_theme_tree_elbow"
                                    )
                                    self._caption_font(guide)
                                    icon = dpg.add_text(
                                        glyph,
                                        color=palette[tone],
                                        tag=f"tree_icon_{node_id}",
                                    )
                                    self._caption_font(icon)
                                    row_sel = dpg.add_selectable(
                                        label=headline,
                                        width=name_w,
                                        tag=f"tree_sel_{node_id}",
                                        callback=lambda _s, _v, n: self._on_tree_select(n),
                                        user_data=node_id,
                                    )
                                    self._caption_font(row_sel)
                                    self._add_tip(row_sel, f"{label} · 图层 {layer}")
                                    box = dpg.add_checkbox(
                                        tag=f"tree_chk_{node_id}",
                                        # Arm base / link rows have their own
                                        # switch; all other rows follow the
                                        # layer.  tree_node_visible resolves
                                        # both so the initial tick and the
                                        # _sync_tree_checks refresh agree.
                                        default_value=studio_state.tree_node_visible(
                                            self.state, node_id
                                        ),
                                        # DPG's run_callbacks passes (sender,
                                        # app_data, user_data) for a 3-parameter
                                        # callback; user_data is the node id.
                                        callback=lambda _s, v, n: self._apply(
                                            {
                                                "kind": "tree_visibility",
                                                "name": n,
                                                "value": v,
                                            }
                                        ),
                                        user_data=node_id,
                                    )
                                    self._caption_font(box)
                                    self._apply_item_theme(
                                        box, "studio_theme_tree_eye"
                                    )
                                    if node_id in studio_state.ARM_PART_NODES:
                                        box_tip = (
                                            f"{label}：仅显示 / 隐藏此部件"
                                            "（整组开关在分组行）"
                                        )
                                    elif node_id == "arm_tool":
                                        box_tip = (
                                            f"{label}：显示 / 隐藏法兰上的 Scanner"
                                        )
                                    else:
                                        box_tip = f"{label}：显示 / 隐藏"
                                    self._add_tip(box, box_tip)
                            if group_id == "root_path":
                                # The planned waypoints live under the 轨迹 group
                                # as an expandable branch; row children are
                                # rebuilt from the payload whenever it changes.
                                self._build_trajectory_tree_branch(inner, name_w)
            # Fixed bottom status strip outside the scrolling tree body so
            # it never consumes hierarchy height or scrolls away.
            with dpg.child_window(
                tag="tree_footer",
                width=inner,
                height=44,
                border=False,
                no_scrollbar=True,
            ):
                self._apply_item_theme("tree_footer", "studio_theme_status_dim")
                selected = dpg.add_text(
                    "选中：未选择", tag="tree_selected_text", wrap=inner
                )
                self._caption_font(selected)
                hint = dpg.add_text(
                    "STL / OBJ / PLY / STEP / IGES",
                    color=palette["text_muted"],
                    wrap=inner,
                )
                self._caption_font(hint)

        # The workpiece picker is a custom, themed window created at viewport
        # scope in _build_ui() (see _build_part_import_dialog).  Keeping it out
        # of the scene tree avoids DPG's stock blue file-picker chrome.

    # ------------------------------------------------------------------
    # Expandable 轨迹点 branch: rows, right-click edits, double-click jump
    # ------------------------------------------------------------------
    def _build_trajectory_tree_branch(self, inner: int, name_w: int) -> None:
        """Builds the expandable 「轨迹点」 branch under the 轨迹 group.

        The parent row shows a disclosure chevron, a badge and the live point
        count; its child rows (one per planned waypoint, built on demand by
        :meth:`_rebuild_trajectory_tree`) show ``P01 (x, y, z)`` in the same
        sensor frame the 3D canvas draws.
        """
        dpg = self.dpg
        palette = studio_ui.PALETTE
        spacer = getattr(dpg, "add_spacer", None)
        self._tree_name_width = int(name_w)
        self._tp_rows = 0
        self._tp_registries = []
        self._tp_row_labels = []
        tone = studio_ui.TREE_TONES.get("path", "ok")
        row_w = max(80, int(name_w) - studio_ui.TREE_INDENT)
        try:
            with dpg.group(tag="tree_tp_branch"):
                with dpg.group(horizontal=True, tag="tree_tp_parent_row"):
                    if spacer is not None:
                        spacer(width=studio_ui.TREE_INDENT)
                    chevron = dpg.add_button(
                        label=(
                            studio_ui.TREE_CHEVRON_OPEN
                            if getattr(self, "_tp_expanded", True)
                            else studio_ui.TREE_CHEVRON_CLOSED
                        ),
                        tag="tree_tp_expand",
                        width=studio_ui.TREE_CHEVRON_W,
                        callback=self._toggle_trajectory_tree,
                    )
                    self._apply_item_theme(chevron, "studio_theme_tree_chevron")
                    self._caption_font(chevron)
                    self._add_tip(chevron, "展开 / 收起轨迹点列表")
                    icon = dpg.add_text(
                        "◇",
                        color=palette[tone],
                        tag="tree_tp_icon",
                    )
                    self._caption_font(icon)
                    title = dpg.add_selectable(
                        label="轨迹点 · 0",
                        width=row_w,
                        tag="tree_tp_title",
                        callback=self._toggle_trajectory_tree,
                    )
                    self._caption_font(title)
                    self._add_tip(
                        title,
                        "规划轨迹的测量点：展开查看每个点的传感器位置 (mm)；"
                        "单击选中，双击跳转到该点，右键可编辑 / 插入 / 删除",
                    )
                with dpg.group(
                    tag="tree_tp_rows",
                    show=bool(getattr(self, "_tp_expanded", True)),
                ):
                    pass
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _displayed_trajectory(self) -> Mapping[str, Any]:
        """Trajectory block with waypoint poses re-projected onto the model."""
        payload = getattr(self, "payload", None)
        if not isinstance(payload, Mapping):
            return {}
        trajectory = payload.get("trajectory_payload")
        if not isinstance(trajectory, Mapping):
            return {}
        display = getattr(self, "_display_trajectory_payload", None)
        if display is None:
            return trajectory
        try:
            projected = display(trajectory)
        except Exception:  # pragma: no cover - malformed payload block
            return trajectory
        return projected if isinstance(projected, Mapping) else trajectory

    @staticmethod
    def _trajectory_positions_from(
        trajectory: Mapping[str, Any],
    ) -> List[Tuple[float, float, float]]:
        """Sensor-frame (x, y, z) in mm for every waypoint of ``trajectory``."""
        waypoints = (
            trajectory.get("waypoints") if isinstance(trajectory, Mapping) else None
        )
        positions: List[Tuple[float, float, float]] = []
        if not isinstance(waypoints, Sequence) or isinstance(
            waypoints, (str, bytes)
        ):
            return positions
        for waypoint in waypoints:
            position = (0.0, 0.0, 0.0)
            if isinstance(waypoint, Mapping):
                pose = waypoint.get("sensor_pose")
                if isinstance(pose, Mapping):
                    raw = pose.get("position_mm")
                    if (
                        isinstance(raw, Sequence)
                        and not isinstance(raw, (str, bytes))
                        and len(raw) >= 3
                    ):
                        try:
                            position = (
                                float(raw[0]),
                                float(raw[1]),
                                float(raw[2]),
                            )
                        except (TypeError, ValueError):
                            pass
            positions.append(position)
        return positions

    def _trajectory_point_positions(self) -> List[Tuple[float, float, float]]:
        """Positions of every planned waypoint as the 3D canvas displays them."""
        return self._trajectory_positions_from(self._displayed_trajectory())

    def _tp_row_label(self, index: int, position: Sequence[float]) -> str:
        """One tree row: ``P01 (x, y, z)`` with whole millimetres."""
        return (
            f"P{index + 1:02d} ({position[0]:.0f}, "
            f"{position[1]:.0f}, {position[2]:.0f})"
        )

    def _tp_row_tooltip(
        self,
        index: int,
        position: Sequence[float],
        trajectory: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Multi-line tooltip: full coordinates, joints, provenance, hints."""
        source = trajectory if isinstance(trajectory, Mapping) else self._displayed_trajectory()
        waypoints = source.get("waypoints") if isinstance(source, Mapping) else None
        total = int(getattr(self, "_tp_rows", 0) or 0)
        if total <= 0 and isinstance(waypoints, Sequence):
            total = len(waypoints)
        lines = [f"轨迹点 P{index + 1:02d} / {max(total, index + 1)}"]
        lines.append(
            "传感器位置 (mm)："
            f"({float(position[0]):.2f}, {float(position[1]):.2f}, {float(position[2]):.2f})"
        )
        if (
            isinstance(waypoints, Sequence)
            and not isinstance(waypoints, (str, bytes))
            and 0 <= index < len(waypoints)
        ):
            waypoint = waypoints[index]
            if isinstance(waypoint, Mapping):
                q_values = waypoint.get("q_rad")
                if (
                    isinstance(q_values, Sequence)
                    and q_values
                    and not isinstance(q_values, (str, bytes))
                ):
                    try:
                        degrees = " / ".join(
                            f"{math.degrees(float(value)):.1f}°"
                            for value in q_values
                        )
                        lines.append(f"关节角：{degrees}")
                    except (TypeError, ValueError):
                        pass
                source_index = waypoint.get("source_pose_index")
                if source_index is not None:
                    lines.append(f"来源位姿 #{source_index}")
        edit = source.get("local_edit") if isinstance(source, Mapping) else None
        if isinstance(edit, Mapping) and edit.get("edited"):
            lines.append(
                f"本地编辑 第 {int(edit.get('revision', 0) or 0)} 版："
                "未经规划器碰撞 / 覆盖校验"
            )
        lines.append("双击：跳转到此轨迹点；右键：编辑 / 插入 / 删除")
        return "\n".join(lines)

    def _rebuild_trajectory_tree(self) -> None:
        """Rebuilds the trajectory-point rows from the current payload."""
        dpg = getattr(self, "dpg", None)
        delete_item = getattr(dpg, "delete_item", None)
        set_value = getattr(dpg, "set_value", None)
        trajectory = self._displayed_trajectory()
        positions = self._trajectory_positions_from(trajectory)
        count = len(positions)
        self._tp_rows = count
        self._tp_row_labels = [
            self._tp_row_label(index, position)
            for index, position in enumerate(positions)
        ]
        if delete_item is None or not self._has_item("tree_tp_rows"):
            # Static / minimal fake DPG: keep the header count truthful and
            # skip row creation (the real build always has delete_item).
            if set_value is not None:
                try:
                    set_value("tree_tp_title", f"轨迹点 · {count}")
                except Exception:
                    pass
            return
        for registry in list(getattr(self, "_tp_registries", ()) or ()):
            try:
                delete_item(registry)
            except Exception:
                pass
        self._tp_registries = []
        try:
            delete_item("tree_tp_rows", children_only=True)
        except Exception:
            return
        selected = getattr(self, "_tp_selected", None)
        if selected is not None:
            try:
                selected = int(selected)
            except (TypeError, ValueError):
                selected = None
        if selected is None or not (0 <= selected < count):
            state = getattr(self, "state", None)
            # ``station_index`` 0 is a valid station: never fold it into the
            # ``-1`` sentinel with ``or``.
            raw_station = getattr(state, "station_index", -1)
            try:
                station_index = int(raw_station) if raw_station is not None else -1
            except (TypeError, ValueError):
                station_index = -1
            selected = station_index if 0 <= station_index < count else None
        self._tp_selected = selected
        group = getattr(dpg, "group", None)
        add_button = getattr(dpg, "add_button", None)
        add_text = getattr(dpg, "add_text", None)
        add_selectable = getattr(dpg, "add_selectable", None)
        add_registry = getattr(dpg, "add_item_handler_registry", None)
        add_click = getattr(dpg, "add_item_clicked_handler", None)
        add_double = getattr(dpg, "add_item_double_clicked_handler", None)
        bind_handler = getattr(dpg, "bind_item_handler_registry", None)
        spacer = getattr(dpg, "add_spacer", None)
        right_button = getattr(dpg, "mvMouseButton_Right", 1)
        left_button = getattr(dpg, "mvMouseButton_Left", 0)
        palette = studio_ui.PALETTE
        tone = studio_ui.TREE_TONES.get("path", "ok")
        name_w = max(
            80,
            int(getattr(self, "_tree_name_width", 200)) - studio_ui.TREE_INDENT,
        )
        if None in (group, add_button, add_text, add_selectable):
            if set_value is not None:
                try:
                    set_value("tree_tp_title", f"轨迹点 · {count}")
                except Exception:
                    pass
            return
        try:
            for index, position in enumerate(positions):
                elbow_tag = f"tree_tp_elbow_{index}"
                icon_tag = f"tree_tp_icon_{index}"
                select_tag = f"tree_tp_sel_{index}"
                registry_tag = f"tree_tp_registry_{index}"
                registry_ready = False
                if (
                    add_registry is not None
                    and add_click is not None
                    and add_double is not None
                    and bind_handler is not None
                ):
                    try:
                        add_registry(tag=registry_tag)
                        add_click(
                            button=right_button,
                            parent=registry_tag,
                            callback=self._on_trajectory_point_right_click,
                            user_data=index,
                        )
                        add_double(
                            button=left_button,
                            parent=registry_tag,
                            callback=self._on_trajectory_point_double_click,
                            user_data=index,
                        )
                        registry_ready = True
                        self._tp_registries.append(registry_tag)
                    except Exception:
                        registry_ready = False
                        try:
                            delete_item(registry_tag)
                        except Exception:
                            pass
                elbow = (
                    studio_ui.TREE_BRANCH_LAST
                    if index == count - 1
                    else studio_ui.TREE_BRANCH
                )
                # Parent the row under the persistent container: rows are
                # created after _build_tree_panel, so without an explicit
                # parent DearPyGui would attach them to the root window and
                # delete_item("tree_tp_rows", children_only=True) / show=False
                # on the container would not reach them.
                with group(
                    horizontal=True,
                    tag=f"tree_tp_row_{index}",
                    parent="tree_tp_rows",
                ):
                    if spacer is not None:
                        spacer(width=studio_ui.TREE_INDENT * 2)
                    guide = add_button(
                        label=elbow,
                        tag=elbow_tag,
                        width=studio_ui.TREE_ELBOW_W,
                    )
                    self._apply_item_theme(guide, "studio_theme_tree_elbow")
                    self._caption_font(guide)
                    icon = add_text(
                        "→",
                        color=palette[tone],
                        tag=icon_tag,
                    )
                    self._caption_font(icon)
                    active = selected is not None and int(selected) == index
                    row = add_selectable(
                        label=self._tp_row_labels[index],
                        width=name_w,
                        tag=select_tag,
                        default_value=active,
                        callback=lambda _s, _v, idx=index: self._on_trajectory_point_click(
                            int(idx)
                        ),
                        user_data=index,
                    )
                    self._caption_font(row)
                    self._add_tip(
                        row, self._tp_row_tooltip(index, position, trajectory)
                    )
                    self._apply_item_theme(
                        select_tag,
                        "studio_theme_tree_selected"
                        if active
                        else "studio_theme_section",
                    )
                if registry_ready:
                    try:
                        bind_handler(select_tag, registry_tag)
                    except Exception:  # pragma: no cover - depends on DPG build
                        pass
        except Exception:  # pragma: no cover - depends on DPG build
            pass
        if set_value is not None:
            try:
                set_value("tree_tp_title", f"轨迹点 · {count}")
            except Exception:
                pass
        self._apply_trajectory_tree_open()
        filter_text = getattr(self, "_tree_filter_text", "") or ""
        if filter_text:
            self._apply_tree_filter(filter_text)

    def _toggle_trajectory_tree(self, *_args: Any) -> None:
        """Expands or collapses the trajectory-point rows in the scene tree."""
        self._tp_expanded = not bool(getattr(self, "_tp_expanded", True))
        self._apply_trajectory_tree_open()

    def _apply_trajectory_tree_open(self) -> None:
        configure = getattr(getattr(self, "dpg", None), "configure_item", None)
        if configure is None:
            return
        expanded = bool(getattr(self, "_tp_expanded", True))
        updates = (
            ("tree_tp_rows", {"show": expanded}),
            (
                "tree_tp_expand",
                {
                    "label": (
                        studio_ui.TREE_CHEVRON_OPEN
                        if expanded
                        else studio_ui.TREE_CHEVRON_CLOSED
                    )
                },
            ),
        )
        for tag, kwargs in updates:
            try:
                configure(tag, **kwargs)
            except Exception:  # pragma: no cover - depends on DPG build
                pass

    def _sync_trajectory_point_selection(self) -> None:
        """Highlights the selected trajectory-point row (and only it)."""
        dpg = getattr(self, "dpg", None)
        set_value = getattr(dpg, "set_value", None)
        exists = getattr(dpg, "does_item_exist", None)
        selected = getattr(self, "_tp_selected", None)
        for index in range(int(getattr(self, "_tp_rows", 0) or 0)):
            tag = f"tree_tp_sel_{index}"
            if exists is not None:
                try:
                    if not exists(tag):
                        continue
                except Exception:
                    continue
            active = selected is not None and int(selected) == index
            if set_value is not None:
                try:
                    set_value(tag, active)
                except Exception:
                    pass
            self._apply_item_theme(
                tag,
                "studio_theme_tree_selected" if active else "studio_theme_section",
            )

    def _tp_index_from_sender(self, sender: Any) -> Optional[int]:
        """Extracts the row index from a ``tree_tp_*_<n>`` tag."""
        digits = ""
        for char in reversed(str(sender or "")):
            if char.isdigit():
                digits = char + digits
            else:
                break
        if not digits:
            return None
        try:
            return int(digits)
        except ValueError:
            return None

    def _on_trajectory_point_click(self, index: Any) -> None:
        """Single click: selects the row without moving the scene."""
        try:
            position = int(index)
        except (TypeError, ValueError):
            return
        positions = self._trajectory_point_positions()
        if not (0 <= position < len(positions)):
            return
        self._tp_selected = position
        self._sync_trajectory_point_selection()
        point = positions[position]
        set_value = getattr(getattr(self, "dpg", None), "set_value", None)
        if set_value is not None:
            try:
                set_value(
                    "tree_selected_text",
                    f"选中：轨迹点 P{position + 1:02d} "
                    f"({point[0]:.1f}, {point[1]:.1f}, {point[2]:.1f}) mm",
                )
            except Exception:
                pass
        self._status_hint = (
            f"已选中轨迹点 P{position + 1:02d}：双击跳转到该点，右键可编辑 / 插入 / 删除"
        )
        refresh = getattr(self, "_refresh_labels", None)
        if refresh is not None:
            try:
                refresh()
            except Exception:  # pragma: no cover - bare test workspace
                pass

    def _on_trajectory_point_double_click(
        self, _sender: Any = None, _app_data: Any = None, user_data: Any = None
    ) -> None:
        """Double click: queues a jump; pump() moves the arm and previews."""
        try:
            position = int(user_data)
        except (TypeError, ValueError):
            position = self._tp_index_from_sender(_sender)
        if position is None or position < 0:
            return
        self._queue_command(f"tp_jump:{position}")

    def _on_trajectory_point_right_click(
        self, _sender: Any = None, _app_data: Any = None, user_data: Any = None
    ) -> None:
        """Right click: records the row; pump() positions and shows the menu."""
        try:
            position = int(user_data)
        except (TypeError, ValueError):
            position = self._tp_index_from_sender(_sender)
        if position is None or position < 0:
            return
        self._tp_selected = position
        self._tp_menu_index = position
        self._tp_menu_request = True
        self._sync_trajectory_point_selection()
        self._status_hint = f"轨迹点 P{position + 1:02d}：请选择右键菜单中的操作"
        refresh = getattr(self, "_refresh_labels", None)
        if refresh is not None:
            try:
                refresh()
            except Exception:  # pragma: no cover - bare test workspace
                pass

    def _build_trajectory_popups(self) -> None:
        """Creates the trajectory-point context menu and position editor once."""
        dpg = self.dpg
        window = getattr(dpg, "window", None)
        if window is None:
            return
        add_item = getattr(dpg, "add_menu_item", None)
        if add_item is not None:
            try:
                with window(
                    label="轨迹点",
                    tag="tp_context_menu",
                    popup=True,
                    show=False,
                    autosize=True,
                    no_title_bar=True,
                    no_move=True,
                    no_resize=True,
                    no_collapse=True,
                    no_scrollbar=True,
                ):
                    for label, action in (
                        ("跳转到此轨迹点", "tp_jump"),
                        ("更新为当前位姿", "tp_update_current"),
                        ("编辑位置…", "tp_edit_position"),
                        ("", ""),
                        ("在此点之前插入当前位姿", "tp_insert_before"),
                        ("在此点之后插入当前位姿", "tp_insert_after"),
                        ("", ""),
                        ("删除此轨迹点", "tp_delete"),
                    ):
                        if not action:
                            separator = getattr(dpg, "add_separator", None)
                            if separator is not None:
                                separator()
                            continue
                        add_item(
                            label=label,
                            callback=lambda *_a, act=action: self._on_tp_menu(act),
                        )
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        try:
            with window(
                label="编辑轨迹点位置",
                tag="tp_edit_window",
                show=False,
                width=360,
                height=250,
                pos=(300, 200),
                no_collapse=True,
            ):
                dpg.add_text(
                    "输入传感器目标位置 (mm)，保持当前朝向；应用后重新求解 IK 并更新轨迹。",
                    wrap=330,
                )
                add_input = getattr(dpg, "add_input_float", None)
                if add_input is not None:
                    for axis, text in (("x", "X (mm)"), ("y", "Y (mm)"), ("z", "Z (mm)")):
                        with dpg.group(horizontal=True):
                            dpg.add_text(text)
                            add_input(
                                tag=f"tp_edit_{axis}",
                                default_value=0.0,
                                format="%.2f",
                                step=1.0,
                                width=200,
                            )
                dpg.add_text("", tag="tp_edit_status", wrap=330)
                add_button = getattr(dpg, "add_button", None)
                if add_button is not None:
                    with dpg.group(horizontal=True):
                        add_button(
                            label="应用",
                            tag="tp_edit_apply_btn",
                            width=100,
                            callback=lambda: self._queue_command("tp_edit_apply"),
                        )
                        add_button(
                            label="取消",
                            tag="tp_edit_cancel_btn",
                            width=100,
                            callback=lambda: self._queue_command("tp_edit_cancel"),
                        )
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _on_tp_menu(self, action: Any) -> None:
        """Context-menu click: hide the menu and queue the chosen operation."""
        index = getattr(self, "_tp_menu_index", None)
        self._hide_trajectory_popup()
        if index is None:
            return
        try:
            value = int(index)
        except (TypeError, ValueError):
            return
        self._queue_command(f"{str(action)}:{value}")

    def _hide_trajectory_popup(self) -> None:
        configure = getattr(getattr(self, "dpg", None), "configure_item", None)
        if configure is None:
            return
        try:
            configure("tp_context_menu", show=False)
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _pump_trajectory_menu(self) -> None:
        """Shows the right-click menu at the pointer (DPG has no open_popup)."""
        if not getattr(self, "_tp_menu_request", False):
            return
        self._tp_menu_request = False
        dpg = getattr(self, "dpg", None)
        configure = getattr(dpg, "configure_item", None)
        if configure is None:
            return
        if not self._has_item("tp_context_menu"):
            return
        pos = self._pointer()
        if pos is None:
            return
        x, y = pos
        try:
            configure("tp_context_menu", pos=(int(x), int(y)), show=True)
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _set_trajectory_hint(self, text: str, *, level: Optional[str] = None) -> None:
        """Operator-facing outcome line for a trajectory edit (never raises)."""
        self._status_hint = str(text)
        if level:
            log = getattr(self, "_log_event", None)
            if log is not None:
                try:
                    log(level, self._status_hint, source="trajectory")
                except Exception:
                    pass
        refresh = getattr(self, "_refresh_labels", None)
        if refresh is not None:
            try:
                refresh()
            except Exception:  # pragma: no cover - bare test workspace
                pass

    def _handle_trajectory_command(self, command: str) -> None:
        """Runs one queued trajectory-point command on the render thread."""
        name, _sep, raw_index = str(command).partition(":")
        try:
            index = int(raw_index) if raw_index != "" else -1
        except (TypeError, ValueError):
            index = -1
        if name == "tp_jump":
            self._jump_to_trajectory_point(index)
        elif name in ("tp_update_current", "tp_insert_before", "tp_insert_after"):
            snapshot = self._current_pose_snapshot()
            if snapshot is None:
                self._set_trajectory_hint(
                    "当前没有可用位姿：无法写入轨迹点", level="WARN"
                )
                return
            if name == "tp_update_current":
                self._apply_local_trajectory_edit(
                    "replace",
                    index,
                    snapshot["q_rad"],
                    sensor_pose=snapshot["sensor_pose"],
                    link_frames=snapshot["link_frames"],
                    description=f"已用当前位姿更新轨迹点 P{index + 1:02d}",
                )
                return
            target = index + 1 if name == "tp_insert_after" else index
            where = "之后" if name == "tp_insert_after" else "之前"
            self._apply_local_trajectory_edit(
                "insert",
                target,
                snapshot["q_rad"],
                sensor_pose=snapshot["sensor_pose"],
                link_frames=snapshot["link_frames"],
                description=f"已在轨迹点 P{index + 1:02d} {where}插入当前位姿",
            )
        elif name == "tp_delete":
            self._apply_local_trajectory_edit(
                "remove",
                index,
                description=f"已删除轨迹点 P{index + 1:02d}",
            )
        elif name == "tp_edit_position":
            self._open_tp_edit_window(index)
        elif name == "tp_edit_apply":
            self._apply_tp_edit_window()
        elif name == "tp_edit_cancel":
            self._close_tp_edit_window()
            self._set_trajectory_hint("已取消轨迹点位置编辑")
        else:
            self._set_trajectory_hint(f"未知的轨迹点命令：{command}")

    def _jump_to_trajectory_point(self, index: Any) -> None:
        """Moves the arm, timeline cursor and previews to one trajectory point."""
        try:
            position = int(index)
        except (TypeError, ValueError):
            return
        positions = self._trajectory_point_positions()
        if not (0 <= position < len(positions)):
            self._set_trajectory_hint("轨迹点不存在：无法跳转", level="WARN")
            return
        state = getattr(self, "state", None)
        if state is not None and int(getattr(state, "station_count", 0) or 0) != len(positions):
            state.station_count = len(positions)
        self._apply({"kind": "station_index", "value": position})
        # With a URDF the station pose writer already seeks the timeline; the
        # no-URDF path relies on the timeline frame alone, so seek explicitly.
        try:
            self._sync_timeline_to_station(position)
        except Exception:  # pragma: no cover - bare test workspace
            pass
        self._tp_selected = position
        self._sync_trajectory_point_selection()
        point = positions[position]
        set_value = getattr(getattr(self, "dpg", None), "set_value", None)
        if set_value is not None:
            try:
                set_value(
                    "tree_selected_text",
                    f"选中：轨迹点 P{position + 1:02d} "
                    f"({point[0]:.1f}, {point[1]:.1f}, {point[2]:.1f}) mm",
                )
            except Exception:
                pass
        self._scene_dirty = True
        queue = getattr(self, "_queue_previews", None)
        if queue is not None:
            queue()
        self._status_hint = f"已定位到轨迹点 P{position + 1:02d}"
        refresh = getattr(self, "_refresh_labels", None)
        if refresh is not None:
            try:
                refresh()
            except Exception:  # pragma: no cover - bare test workspace
                pass

    def _current_pose_snapshot(self) -> Optional[Dict[str, Any]]:
        """The pose currently shown on the canvas, in payload conventions.

        With a URDF the chain is the teaching model's forward kinematics and
        the last frame is composed with ``flange_to_sensor`` so it is the
        sensor frame the planner stores; without one the displayed chain is
        already the payload convention (its last frame *is* the sensor).
        """
        kin = getattr(self, "_robot_kin", None)
        state = getattr(self, "state", None)
        if (
            kin is not None
            and state is not None
            and len(getattr(state, "joint_angles", ()) or ()) == kin.dof
        ):
            q = [float(value) for value in state.joint_angles]
            try:
                raw = [
                    np.asarray(frame, dtype=float)
                    for frame in kin.link_frames(np.asarray(q, dtype=float))
                ]
                if not raw:
                    return None
                sensor = raw[-1] @ self._flange_to_sensor_matrix()
            except Exception:  # pragma: no cover - malformed kinematics
                return None
            frames = [frame.tolist() for frame in raw]
            frames[-1] = sensor.tolist()
            quaternion = sensor_views._matrix_to_quaternion(sensor[:3, :3])
            return {
                "q_rad": q,
                "link_frames": frames,
                "sensor_pose": {
                    "position_mm": [float(value) for value in sensor[:3, 3]],
                    "orientation": {
                        "qw": float(quaternion[0]),
                        "qx": float(quaternion[1]),
                        "qy": float(quaternion[2]),
                        "qz": float(quaternion[3]),
                    },
                },
            }
        try:
            raw_frames = self._current_frames()
        except Exception:  # pragma: no cover - partially built workspace
            raw_frames = []
        if not raw_frames:
            return None
        try:
            chain = [np.asarray(frame, dtype=float) for frame in raw_frames]
            sensor = chain[-1]
            if sensor.shape != (4, 4) or not np.all(np.isfinite(sensor)):
                return None
            frames = [frame.tolist() for frame in chain]
        except Exception:  # pragma: no cover - malformed frames
            return None
        q_values: List[float] = []
        frame = getattr(self, "_timeline_frame", None)
        if isinstance(frame, Mapping):
            candidate = frame.get("q_rad")
            if isinstance(candidate, Sequence) and not isinstance(
                candidate, (str, bytes)
            ):
                try:
                    q_values = [float(value) for value in candidate]
                except (TypeError, ValueError):
                    q_values = []
        if not q_values:
            payload = getattr(self, "payload", None)
            stations = (
                payload.get("station_joint_angles") if isinstance(payload, Mapping) else None
            ) or []
            station_index = int(getattr(state, "station_index", 0) or 0)
            if isinstance(stations, Sequence) and 0 <= station_index < len(stations):
                candidate = stations[station_index]
                if isinstance(candidate, Sequence) and not isinstance(
                    candidate, (str, bytes)
                ):
                    try:
                        q_values = [float(value) for value in candidate]
                    except (TypeError, ValueError):
                        q_values = []
        if not q_values and state is not None:
            q_values = [float(value) for value in (state.joint_angles or ())]
        quaternion = sensor_views._matrix_to_quaternion(sensor[:3, :3])
        return {
            "q_rad": q_values,
            "link_frames": frames,
            "sensor_pose": {
                "position_mm": [float(value) for value in sensor[:3, 3]],
                "orientation": {
                    "qw": float(quaternion[0]),
                    "qx": float(quaternion[1]),
                    "qy": float(quaternion[2]),
                    "qz": float(quaternion[3]),
                },
            },
        }

    def _displayed_waypoint_joints(self, index: int) -> Optional[List[float]]:
        """Joint vector of waypoint ``index`` (displayed block, station fallback)."""
        trajectory = self._displayed_trajectory()
        waypoints = trajectory.get("waypoints") if isinstance(trajectory, Mapping) else None
        if (
            isinstance(waypoints, Sequence)
            and not isinstance(waypoints, (str, bytes))
            and 0 <= index < len(waypoints)
        ):
            waypoint = waypoints[index]
            if isinstance(waypoint, Mapping):
                candidate = waypoint.get("q_rad")
                if (
                    isinstance(candidate, Sequence)
                    and candidate
                    and not isinstance(candidate, (str, bytes))
                ):
                    try:
                        return [float(value) for value in candidate]
                    except (TypeError, ValueError):
                        return None
        payload = getattr(self, "payload", None)
        stations = (
            payload.get("station_joint_angles") if isinstance(payload, Mapping) else None
        ) or []
        if isinstance(stations, Sequence) and 0 <= index < len(stations):
            candidate = stations[index]
            if isinstance(candidate, Sequence) and candidate:
                try:
                    return [float(value) for value in candidate]
                except (TypeError, ValueError):
                    return None
        return None

    def _open_tp_edit_window(self, index: Any) -> None:
        """Opens the sensor-position editor for one trajectory point."""
        kin = getattr(self, "_robot_kin", None)
        if kin is None:
            self._set_trajectory_hint(
                "需要先加载 URDF 才能按位置编辑轨迹点", level="WARN"
            )
            return
        try:
            position = int(index)
        except (TypeError, ValueError):
            return
        positions = self._trajectory_point_positions()
        if not (0 <= position < len(positions)):
            self._set_trajectory_hint("轨迹点不存在：无法编辑", level="WARN")
            return
        point = positions[position]
        dpg = getattr(self, "dpg", None)
        set_value = getattr(dpg, "set_value", None)
        if set_value is not None:
            for axis, value in zip("xyz", point):
                try:
                    set_value(f"tp_edit_{axis}", float(value))
                except Exception:
                    pass
            try:
                set_value(
                    "tp_edit_status",
                    f"轨迹点 P{position + 1:02d}：输入传感器目标位置 (mm)，"
                    "保持当前朝向；应用后重新求解 IK 并更新轨迹。",
                )
            except Exception:
                pass
        self._tp_edit_index = position
        configure = getattr(dpg, "configure_item", None)
        if configure is not None:
            try:
                configure("tp_edit_window", show=True)
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        self._set_trajectory_hint(f"正在编辑轨迹点 P{position + 1:02d} 的位置")

    def _set_tp_edit_status(self, text: str) -> None:
        set_value = getattr(getattr(self, "dpg", None), "set_value", None)
        if set_value is not None:
            try:
                set_value("tp_edit_status", str(text))
            except Exception:
                pass

    def _close_tp_edit_window(self, reset_index: bool = True) -> None:
        configure = getattr(getattr(self, "dpg", None), "configure_item", None)
        if configure is not None:
            try:
                configure("tp_edit_window", show=False)
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        if reset_index:
            self._tp_edit_index = None

    def _apply_tp_edit_window(self) -> None:
        """Reads the three position fields and applies the IK-moved waypoint."""
        index = getattr(self, "_tp_edit_index", None)
        if index is None:
            self._set_trajectory_hint("未打开轨迹点位置编辑窗口", level="WARN")
            return
        dpg = getattr(self, "dpg", None)
        get_value = getattr(dpg, "get_value", None)
        coordinates: List[float] = []
        error = ""
        for axis in "xyz":
            value = None
            if get_value is not None:
                try:
                    value = get_value(f"tp_edit_{axis}")
                except Exception:
                    value = None
            try:
                number = float(value)
            except (TypeError, ValueError):
                error = f"{axis.upper()} 坐标无效：请输入数值 (mm)"
                break
            if not math.isfinite(number):
                error = f"{axis.upper()} 坐标无效：请输入有限数值 (mm)"
                break
            coordinates.append(number)
        if not error:
            ok, detail = self._edit_trajectory_point_position(index, coordinates)
            if ok:
                self._set_tp_edit_status(f"已应用：{detail}")
                self._close_tp_edit_window(reset_index=True)
                return
            error = detail or "编辑失败"
        self._set_tp_edit_status(error)
        self._set_trajectory_hint(error, level="WARN")

    def _edit_trajectory_point_position(
        self, index: Optional[int], xyz: Sequence[float]
    ) -> Tuple[bool, str]:
        """Moves one waypoint to sensor position ``xyz`` (mm), holding its orientation.

        Returns ``(True, detail)`` on success (the payload is already updated)
        or ``(False, reason)`` with an operator-facing Chinese message.
        """
        kin = getattr(self, "_robot_kin", None)
        if kin is None:
            return False, "需要先加载 URDF 才能按位置编辑轨迹点"
        if index is None:
            return False, "未选择要编辑的轨迹点"
        try:
            position = int(index)
        except (TypeError, ValueError):
            return False, "未选择要编辑的轨迹点"
        positions = self._trajectory_point_positions()
        if not (0 <= position < len(positions)):
            return False, "轨迹点不存在：无法编辑"
        try:
            target = [float(value) for value in xyz]
        except (TypeError, ValueError):
            return False, "请输入有效的数值坐标 (mm)"
        if len(target) != 3 or not all(math.isfinite(value) for value in target):
            return False, "请输入有效的数值坐标 (mm)"
        q_seed = self._displayed_waypoint_joints(position)
        if q_seed is None or len(q_seed) != kin.dof:
            return False, "轨迹点缺少关节角，无法求解 IK"
        try:
            flange_to_sensor = self._flange_to_sensor_matrix()
            seed_frames = kin.link_frames(np.asarray(q_seed, dtype=float))
            sensor_now = np.asarray(seed_frames[-1], dtype=float) @ flange_to_sensor
            target_sensor = np.eye(4, dtype=float)
            target_sensor[:3, :3] = sensor_now[:3, :3]
            target_sensor[:3, 3] = target
            target_flange = target_sensor @ np.linalg.inv(flange_to_sensor)
            target_rpy = robot_kinematics.rpy_from_rotation(target_flange[:3, :3])
            result = kin.inverse_kinematics(
                target_flange[:3, 3].tolist(), list(target_rpy), seed=q_seed
            )
        except Exception as exc:  # pragma: no cover - defensive
            return False, f"IK 求解失败：{type(exc).__name__}: {exc}"
        if not result.success:
            return (
                False,
                f"IK 未收敛：位置误差 {float(result.position_error_mm):.1f} mm"
                "（目标可能超出工作空间）",
            )
        q_new = [float(value) for value in result.q]
        limits = getattr(getattr(self, "state", None), "joint_limits", None) or []
        for joint_index, value in enumerate(q_new):
            if joint_index < len(limits):
                low = float(limits[joint_index][0])
                high = float(limits[joint_index][1])
                if value < low - 1e-6 or value > high + 1e-6:
                    return False, f"IK 解超出关节 {joint_index + 1} 限位，未应用"
        try:
            raw = [
                np.asarray(frame, dtype=float)
                for frame in kin.link_frames(np.asarray(q_new, dtype=float))
            ]
            sensor_new = raw[-1] @ flange_to_sensor
            frames = [frame.tolist() for frame in raw]
            frames[-1] = sensor_new.tolist()
            quaternion = sensor_views._matrix_to_quaternion(sensor_new[:3, :3])
        except Exception as exc:  # pragma: no cover - defensive
            return False, f"正运动学复核失败：{type(exc).__name__}: {exc}"
        sensor_pose = {
            "position_mm": [float(value) for value in sensor_new[:3, 3]],
            "orientation": {
                "qw": float(quaternion[0]),
                "qx": float(quaternion[1]),
                "qy": float(quaternion[2]),
                "qz": float(quaternion[3]),
            },
        }
        applied = self._apply_local_trajectory_edit(
            "replace",
            position,
            q_new,
            sensor_pose=sensor_pose,
            link_frames=frames,
            description=f"已按位置编辑轨迹点 P{position + 1:02d}",
        )
        if not applied:
            hint = str(getattr(self, "_status_hint", "") or "编辑失败")
            return False, hint
        return True, (
            f"P{position + 1:02d} → "
            f"({target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f}) mm"
        )

    def _apply_local_trajectory_edit(
        self,
        op: str,
        index: Any,
        q_rad: Optional[Sequence[float]] = None,
        *,
        sensor_pose: Optional[Mapping[str, Any]] = None,
        link_frames: Optional[Sequence[Any]] = None,
        description: str = "",
    ) -> bool:
        """Applies one local waypoint edit (replace / insert / remove).

        The edit is explicitly *unverified*: :mod:`sim.plan_edit` marks the
        payload, closes the export gate and re-seeds the view model; no plan
        bundle is auto-exported and no collision / coverage claim survives.
        """
        payload = getattr(self, "payload", None)
        if not isinstance(payload, Mapping) or not isinstance(payload, dict):
            self._set_trajectory_hint("当前没有可编辑的规划轨迹", level="WARN")
            return False
        trajectory = payload.get("trajectory_payload")
        waypoints = (
            trajectory.get("waypoints") if isinstance(trajectory, Mapping) else None
        )
        if not isinstance(waypoints, (list, tuple)) or not waypoints:
            self._set_trajectory_hint("当前没有可编辑的规划轨迹", level="WARN")
            return False
        controller = getattr(getattr(self, "view_model", None), "controller", None)
        if getattr(controller, "planning", False):
            self._set_trajectory_hint(
                "规划任务进行中：请等待完成或取消后再编辑轨迹点", level="WARN"
            )
            return False
        try:
            edit_index = int(index)
        except (TypeError, ValueError):
            self._set_trajectory_hint("编辑失败：轨迹点索引无效", level="WARN")
            return False
        try:
            if op == "replace":
                new_payload = plan_edit.replace_waypoint(
                    payload,
                    edit_index,
                    q_rad,
                    sensor_pose=sensor_pose,
                    link_frames=link_frames,
                )
            elif op == "insert":
                new_payload = plan_edit.insert_waypoint(
                    payload,
                    edit_index,
                    q_rad,
                    sensor_pose=sensor_pose,
                    link_frames=link_frames,
                )
            elif op == "remove":
                new_payload = plan_edit.remove_waypoint(payload, edit_index)
            else:
                self._set_trajectory_hint(f"编辑失败：未知操作 {op}", level="WARN")
                return False
        except ValueError as exc:
            self._set_trajectory_hint(f"编辑失败：{exc}", level="WARN")
            return False
        except Exception as exc:  # pragma: no cover - defensive
            self._set_trajectory_hint(
                f"编辑失败：{type(exc).__name__}: {exc}", level="ERROR"
            )
            return False
        new_trajectory = new_payload.get("trajectory_payload") or {}
        new_count = len(new_trajectory.get("waypoints") or [])
        if new_count <= 0:
            self._set_trajectory_hint("编辑失败：编辑后轨迹为空", level="WARN")
            return False
        payload.update(dict(new_payload))
        self._scene_signature_cache = None
        self._timeline_frame = None
        self._vm_cursor_key = None
        self._vm_last_hud = None
        self._vm_pending = None
        self._vm_last_tick = 0.0
        self._vm_scrub_until = 0.0
        if op == "remove":
            target = min(max(0, edit_index), new_count - 1)
        else:
            target = min(max(0, edit_index), new_count - 1)
        state = getattr(self, "state", None)
        if state is not None:
            state.station_count = new_count
            state.station_index = target
            state.last_action = f"trajectory_edit:{op}:{edit_index}"
        self._tp_selected = target
        try:
            from inspect_studio.studio_view_model import StudioViewModel

            vm = StudioViewModel()
            vm.seed_plan(payload)
            self.view_model = vm
        except Exception as exc:  # pragma: no cover - defensive
            log = getattr(self, "_log_event", None)
            if log is not None:
                try:
                    log("WARN", f"轨迹编辑后的结果模型未更新：{exc}", source="trajectory")
                except Exception:
                    pass
        self._vm_cursor_key = None
        self._vm_last_hud = None
        self._timeline_frame = None
        self._vm_pending = None
        try:
            if getattr(self, "_robot_kin", None) is not None:
                self._sync_station_pose(align_cursor=True)
            else:
                self._sync_timeline_to_station(target)
        except Exception:  # pragma: no cover - bare test workspace
            pass
        self._scene_dirty = True
        self._score_final_dirty = True
        reset_scan = getattr(self, "_reset_scan_overlay", None)
        if reset_scan is not None:
            try:
                reset_scan()
            except Exception:
                pass
        queue = getattr(self, "_queue_previews", None)
        if queue is not None:
            queue()
        rebuild = getattr(self, "_rebuild_trajectory_tree", None)
        if rebuild is not None:
            rebuild()
        self._status_hint = (
            f"{description or '本地编辑'}"
            "（本地编辑：未经规划器碰撞 / 覆盖 / 仿真校验）"
        )
        log = getattr(self, "_log_event", None)
        if log is not None:
            try:
                log("INFO", self._status_hint, source="trajectory")
            except Exception:
                pass
        refresh = getattr(self, "_refresh_labels", None)
        if refresh is not None:
            try:
                refresh()
            except Exception:  # pragma: no cover - bare test workspace
                pass
        return True

    def _toggle_tree_group(self, group_id: Any) -> None:
        """Collapses or expands one subsystem group in the scene tree."""
        group_id = str(group_id)
        collapsed = set(getattr(self, "_tree_collapsed_groups", ()) or ())
        if group_id in collapsed:
            collapsed.discard(group_id)
        else:
            collapsed.add(group_id)
        self._tree_collapsed_groups = collapsed
        self._apply_tree_group_open(group_id)

    def _apply_tree_group_open(self, group_id: str) -> None:
        """Mirrors the collapsed set onto the chevron label and child rows."""
        group_id = str(group_id)
        collapsed = group_id in (getattr(self, "_tree_collapsed_groups", ()) or ())
        configure = getattr(self.dpg, "configure_item", None)
        if configure is None:  # pragma: no cover - very old DPG / test double
            return
        updates = (
            (
                f"tree_children_{group_id}",
                {"show": not collapsed},
            ),
            (
                f"tree_expand_{group_id}",
                {
                    "label": (
                        studio_ui.TREE_CHEVRON_CLOSED
                        if collapsed
                        else studio_ui.TREE_CHEVRON_OPEN
                    )
                },
            ),
        )
        for tag, kwargs in updates:
            try:
                configure(tag, **kwargs)
            except Exception:  # pragma: no cover - depends on DPG build
                pass

    def _set_all_tree_groups(self, open_it: bool) -> None:
        """Expand / collapse every subsystem group in one click."""
        groups = set(studio_state.TREE_GROUPS)
        self._tree_collapsed_groups = set() if open_it else groups
        for group_id in studio_state.TREE_GROUPS:
            self._apply_tree_group_open(group_id)
        self._tp_expanded = bool(open_it)
        self._apply_trajectory_tree_open()
        # A live filter owns the open state of matching groups; re-apply it so
        # the two controls never disagree about what is on screen.
        self._apply_tree_filter(getattr(self, "_tree_filter_text", "") or "")

    def _apply_tree_filter(self, text: str) -> None:
        """Narrows the tree to rows whose name / layer / id contains ``text``.

        Matching groups auto-expand while the filter is live; clearing it
        restores both the full row set and the operator's collapsed groups.
        The header count switches to ``匹配 n / total`` so the filter never
        silently hides half the scene.
        """
        text = str(text or "").strip().lower()
        self._tree_filter_text = text
        dpg = self.dpg
        configure = getattr(dpg, "configure_item", None)
        if configure is None:  # pragma: no cover - very old DPG / test double
            return
        label_by_id = {item[0]: item[1] for item in studio_state.SCENE_TREE}
        layer_by_id = {item[0]: item[2] for item in studio_state.SCENE_TREE}
        tp_labels = list(getattr(self, "_tp_row_labels", []) or [])
        tp_total = len(tp_labels)
        tp_hits: List[int] = []
        for row_index, row_label in enumerate(tp_labels):
            haystack = " ".join(
                (
                    "轨迹点 轨迹 point waypoint tp",
                    f"p{row_index + 1:02d}",
                    f"p{row_index + 1}",
                    str(row_label),
                )
            ).lower()
            if not text or text in haystack:
                tp_hits.append(row_index)
        has_tp_rows = self._has_item("tree_tp_rows")
        matched = 0
        for group_id, members in studio_state.TREE_GROUPS.items():
            hits = []
            for node_id in members:
                label = label_by_id.get(node_id, node_id)
                haystack = " ".join(
                    (
                        node_id,
                        label,
                        _tree_primary_label(label),
                        layer_by_id.get(node_id, ""),
                    )
                ).lower()
                if not text or text in haystack:
                    hits.append(node_id)
            matched += len(hits)
            group_tp_hits = tp_hits if group_id == "root_path" else []
            try:
                configure(
                    f"tree_branch_{group_id}",
                    show=bool(hits) or bool(group_tp_hits) or not text,
                )
                for node_id in members:
                    configure(
                        f"tree_row_{node_id}", show=not text or node_id in hits
                    )
                if text:
                    configure(
                        f"tree_children_{group_id}",
                        show=bool(hits) or bool(group_tp_hits),
                    )
                    configure(
                        f"tree_expand_{group_id}",
                        label=studio_ui.TREE_CHEVRON_OPEN,
                    )
            except Exception:  # pragma: no cover - depends on DPG build
                pass
            if group_id == "root_path" and has_tp_rows:
                try:
                    configure("tree_tp_branch", show=bool(group_tp_hits) or not text)
                    for row_index in range(tp_total):
                        configure(
                            f"tree_tp_row_{row_index}",
                            show=not text or row_index in group_tp_hits,
                        )
                    if text:
                        configure("tree_tp_rows", show=bool(group_tp_hits))
                        configure(
                            "tree_tp_expand",
                            label=studio_ui.TREE_CHEVRON_OPEN,
                        )
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
            if not text:
                self._apply_tree_group_open(group_id)
        if not text:
            self._apply_trajectory_tree_open()
        elif has_tp_rows:
            matched += len(tp_hits)
        leaves = sum(len(members) for members in studio_state.TREE_GROUPS.values())
        if has_tp_rows:
            leaves += tp_total
        set_value = getattr(dpg, "set_value", None)
        if set_value is not None:
            try:
                set_value(
                    "tree_summary",
                    f"匹配 {matched} / {leaves}" if text else self._tree_summary(),
                )
            except Exception:  # pragma: no cover - depends on DPG build
                pass

    def _tree_row_theme(self, node_id: str) -> str:
        """Selection wins over dimming; a fully hidden group/leaf recedes."""
        if str(getattr(self.state, "selected", "") or "") == str(node_id):
            return "studio_theme_tree_selected"
        if node_id in studio_state.TREE_GROUPS:
            # A group dims only when nothing below it is drawn; a partially
            # hidden group (e.g. one arm part off) stays readable.
            visible = studio_state.tree_group_any_visible(self.state, node_id)
        else:
            visible = studio_state.tree_node_visible(self.state, node_id)
        if not visible:
            return "studio_theme_tree_hidden"
        return "studio_theme_section"

    def _sync_tree_selection(self) -> None:
        """Highlights the whole tree row that owns the current selection.

        A checkbox tick is a *visibility* state; it must not double as "this
        is the object I am inspecting".  DearPyGui draws a selectable's
        selected state with the Header colour, so the per-item theme swaps a
        blue-grey row in and the neutral section theme back out.
        """
        set_value = getattr(self.dpg, "set_value", None)
        if set_value is None:
            return
        selected = str(getattr(self.state, "selected", "") or "")
        exists = getattr(self.dpg, "does_item_exist", None)
        for node_id, _label, _layer in studio_state.SCENE_TREE:
            tag = f"tree_sel_{node_id}"
            if exists is not None and not exists(tag):
                continue
            active = node_id == selected
            try:
                set_value(tag, active)
            except Exception:  # pragma: no cover - depends on DPG build
                pass
            self._apply_item_theme(tag, self._tree_row_theme(node_id))

    def _on_tree_select(self, node_id: str) -> None:
        self._apply({"kind": "select", "name": node_id})
        self._sync_tree_selection()
        label = next(
            (item[1] for item in studio_state.SCENE_TREE if item[0] == node_id),
            node_id,
        )
        self.dpg.set_value("tree_selected_text", f"选中：{label}")
        self._refresh_inspector()
        self._scene_dirty = True  # re-render on the next pump, not in a DPG callback

    def _on_inspector_visibility_toggle(self) -> None:
        """Visibility switch on the selected-object card."""
        node = str(getattr(self.state, "selected", "") or "")
        if not node:
            self._status_hint = "先在场景树或 3D 视口选中一个对象"
            self._refresh_labels()
            return
        if node in studio_state.TREE_GROUPS:
            # Flip the whole group: a partially hidden group comes back fully
            # on, a fully shown one goes fully off (same tri-state rule as the
            # tree header checkbox).
            self._apply(
                {
                    "kind": "tree_group",
                    "name": node,
                    "value": not studio_state.tree_group_visible(self.state, node),
                }
            )
        else:
            layer = next(
                (item[2] for item in studio_state.SCENE_TREE if item[0] == node),
                "",
            )
            if not layer and node not in studio_state.ARM_PART_NODES:
                return
            self._apply(
                {
                    "kind": "tree_visibility",
                    "name": node,
                    "value": not studio_state.tree_node_visible(self.state, node),
                }
            )
        self._refresh_inspector()

    def _refresh_inspector(self) -> None:
        """Writes the selected node's layer, visibility and world bounds.

        The same selection model drives the tree and the 3D picker: this panel
        is the read side of it, so an operator who clicked an object in the
        canvas sees exactly what the tree would have told them.
        """
        set_value = getattr(self.dpg, "set_value", None)
        if set_value is None:
            return
        node = str(getattr(self.state, "selected", "") or "")
        entry = next((item for item in studio_state.SCENE_TREE if item[0] == node), None)
        label = entry[1] if entry is not None else ""
        layer = entry[2] if entry is not None else ""
        boxes = getattr(self, "_prop_boxes", None) or {}
        if node in studio_state.ARM_PART_NODES:
            # The base / link rows share the "arm" layer but own a part
            # switch; inspect only the members that row controls.
            members = [
                name for name in boxes if self._arm_part_of(name) == node
            ]
        else:
            members = [name for name in boxes if layer and _layer_group(name) == layer]
        if node in studio_state.TREE_GROUPS:
            visible = studio_state.tree_group_visible(self.state, node)
        elif layer or node in studio_state.ARM_PART_NODES:
            visible = studio_state.tree_node_visible(self.state, node)
        else:
            visible = False
        type_text = _scene_subsystem(node)
        box_text = "—"
        centre_text = "—"
        if members:
            lows = np.array([boxes[name][0] for name in members], dtype=float)
            highs = np.array([boxes[name][1] for name in members], dtype=float)
            size = highs.max(axis=0) - lows.min(axis=0)
            centre = 0.5 * (lows.min(axis=0) + highs.max(axis=0))
            box_text = f"{size[0]:.1f} × {size[1]:.1f} × {size[2]:.1f} mm"
            centre_text = f"({centre[0]:.1f}, {centre[1]:.1f}, {centre[2]:.1f}) mm"
        for tag, text in (
            ("inspector_name", f"名称：{label or '未选择'}"),
            ("inspector_type", f"类型：{type_text}"),
            ("inspector_layer", f"图层：{layer or '—'}（{len(members)} 个对象）"),
            ("inspector_visible", f"可见：{'是' if visible else '否'}"),
            ("inspector_box", f"包围盒：{box_text}"),
            ("inspector_pose", f"位姿中心：{centre_text}"),
        ):
            try:
                set_value(tag, text)
            except Exception:  # pragma: no cover - widget not built yet
                pass
        if self._has_item("chk_inspector_visible"):
            self._sync_switch("chk_inspector_visible", bool(visible))

    def _on_show_all_layers(self) -> None:
        """Recovery affordance: an operator who hid everything gets it back."""
        for layer in list(self.state.layers):
            studio_state.apply_action(
                self.state, {"kind": "layer", "name": layer, "value": True}
            )
        for node in studio_state.ARM_PART_NODES:
            studio_state.apply_action(
                self.state, {"kind": "tree_visibility", "name": node, "value": True}
            )
        self._sync_tree_checks()
        self._scene_dirty = True
        self._queue_previews()
        self._status_hint = "已显示全部图层"
        self._refresh_labels()

    def _build_view_tab(self) -> None:
        """What is *on screen*: tracker overlay, diagnostics, feed layout.

        The scene-layer checkboxes used to duplicate the left scene tree
        row-for-row -- two lists of the same twelve toggles two columns apart
        is not redundancy a operator can trust, it is two states waiting to
        disagree.  The tree is now the single place layer visibility is set
        (it has per-node checkboxes bound to the same ``layer`` action); this
        tab keeps only what the tree does not offer.
        """
        dpg = self.dpg
        with self._tab_page("视图", "tab_view"):
            with self._section("显示诊断", "sect_view_diag", open_it=True):
                dpg.add_checkbox(
                    label="不可测原因着色（诊断）",
                    tag="chk_scan_reason_colors",
                    default_value=bool(self.state.scan_reason_colors),
                    callback=lambda _s, v: self._apply(
                        {"kind": "scan_reason_colors", "value": bool(v)}
                    ),
                )
                self._hint_line(
                    "默认只高亮当前位姿可测区域；开启诊断后按拒绝原因给整件着色"
                    "（灰=出视场，紫=出景深，黄=入射角，红=遮挡）。"
                )
                self._hint_line("场景图层显隐在左侧「场景对象」树；Tracker 标志点开关见下方「Tracker 叠加」。")
            with self._section("Tracker 叠加", "sect_tracker", open_it=True):
                # These are switches: they are modes, not layers.  The same two
                # also float over the canvas while the stereo pair is enlarged
                # (see ``freeze_bar``) -- one state, two entry points.
                self._toggle_row(
                    "标志点识别 / 双目匹配", "chk_detections",
                    bool(self.state.show_detections),
                    "detections", lambda st: bool(st.show_detections),
                    "在 Tracker 双目图上叠加检测框与匹配连线",
                )
                self._toggle_row(
                    "标志点编号标签", "chk_marker_ids",
                    bool(self.state.show_marker_ids),
                    "marker_ids", lambda st: bool(st.show_marker_ids),
                    "在每个标志点圆环旁标注编号（240 个全标会很密，可只看圆环）",
                )
                self._hint_line(
                    "双击 Tracker 缩略图放大为左右双相机时，画面顶部居中会出现同样的开关，"
                    "可直接显隐标志点与编号，无需回到这里。"
                )
            with self._section("传感器预览", "sect_feeds", open_it=True):
                self._hint_line(
                    "顶部停靠条可勾选任意组合（1–4 路并排）· 每路 ⊕ 弹出独立窗口（1 路单显 / 2 路左右并排 / 3–4 路 2×2，第三路居中，再点收回）· 弹窗内滚轮缩放 / 左键拖动平移 / 双击画面重置该路（与停靠条同一路缩放同步）· 顶部工具栏「▽ 预览」或 视图 菜单随时重新打开 · 停靠条内滚轮缩放 · 双击聚焦到主画布"
                )
                # One click per task group: four equal-weight feeds made the main
                # canvas small and forced the operator to hunt for the pair that
                # matters for the current task (audit UI-005).
                with dpg.group(horizontal=True, tag="preview_group_row"):
                    dpg.add_button(
                        label="Tracker 双目", tag="btn_views_tracker",
                        callback=lambda: self._queue_command("views:tracker"),
                    )
                    dpg.add_button(
                        label="Scanner", tag="btn_views_scanner",
                        callback=lambda: self._queue_command("views:scanner"),
                    )
                    dpg.add_button(
                        label="全部", tag="btn_views_all",
                        callback=lambda: self._queue_command("views:all"),
                    )
                    dpg.add_button(
                        label="收起全部", tag="btn_views_none",
                        callback=lambda: self._queue_command("views:none"),
                    )
                for name, text in (
                    ("tracker_left", "Tracker 左目"),
                    ("tracker_right", "Tracker 右目"),
                    ("scanner_camera", "Scanner 相机"),
                    ("scanner_pointcloud", "Scanner 视场点云"),
                ):
                    dpg.add_checkbox(
                        label=text,
                        default_value=False,
                        tag=f"chk_{name}",
                        callback=lambda _s, v, view: self._apply(
                            {"kind": "view", "name": view, "value": v}
                        ),
                        user_data=name,
                    )
                dpg.add_button(
                    label="重排预览停靠条", tag="btn_arrange_previews",
                    callback=self._on_arrange_previews,
                )
                self._hint_line("关闭全部后停靠条自动收起，画布取回高度。")

    def _card_container(self, tag: str, *, show: bool = False) -> Any:
        """A bordered card that collapses completely when hidden.

        A real ``child_window`` gives the result card the frame that makes it
        read as one artefact rather than four loose lines. Test harnesses and
        older DPG builds may not expose it, so the fallback is a plain group:
        the layout still works, only the border is missing.
        """
        dpg = self.dpg
        # DearPyGui's container context managers are the ``*_window``/``group``
        # entry points, *not* ``add_child_window`` (that one returns a tag
        # string and cannot be used in a ``with`` statement).
        maker = getattr(dpg, "child_window", None)
        width = max(220, int(self._geometry().panel_w) - 60)
        if maker is None:
            return dpg.group(tag=tag, show=show)
        return maker(
            tag=tag,
            show=show,
            width=width,
            height=0,
            autosize_y=True,
            border=True,
            no_scrollbar=True,
        )

    def _step_header(self, glyph: str, title: str, hint: str = "") -> None:
        """One numbered wizard step: a hue band, then optional guidance.

        The step used to be a hairline plus a line of body text -- four steps
        read as one undifferentiated list.  The band spans the panel in the
        page hue, so "where am I in the workflow" is visible at a glance.
        """
        self._band(f"{glyph} {title}")
        if hint:
            self._hint_line(hint)

    def _build_capture_tab(self) -> None:
        """Four explicit steps: source, locate, preview, capture.

        The previous panel showed every selector at once and merely greyed out
        the irrelevant ones, so on a narrow window the two buttons that do the
        work sat below the fold. Each step now owns only the fields it needs,
        carries its own evidence line, and ends in a result or a failure card.
        """
        dpg = self.dpg
        selection = self._capture_selection
        shown = capture_workflow.visible_fields(selection.source)
        with self._tab_page("取图", "tab_capture"):
            self._hint_line(
                "选来源 → 定位 → 预览 → 捕获。取图只复制仿真结果，不会改动规划载荷。"
            )

            # -- ① source ------------------------------------------------
            self._step_header(
                "①", "选择来源", "只显示与该来源相关的字段，其余字段不占位置。"
            )
            self._form_row(
                "来源",
                lambda width: dpg.add_combo(
                    items=[
                        capture_workflow.SOURCE_LABELS[value]
                        for value in capture_workflow.SOURCES
                    ],
                    default_value=capture_workflow.SOURCE_LABELS[selection.source],
                    width=width,
                    tag="cap_source",
                    callback=self._on_capture_source,
                ),
            )
            with dpg.group(tag="cap_row_station", show="station" in shown):
                self._form_row(
                    "站点",
                    lambda width: dpg.add_combo(
                        items=["（无测量站点）"],
                        default_value="（无测量站点）",
                        width=width,
                        tag="cap_station",
                        callback=self._on_capture_station,
                    ),
                )
            with dpg.group(tag="cap_row_group", show="group" in shown):
                self._form_row(
                    "轨迹组",
                    lambda width: dpg.add_combo(
                        items=[self.state.trajectory.group().name],
                        default_value=self.state.trajectory.group().name,
                        width=width,
                        tag="cap_group",
                        callback=self._on_capture_group,
                    ),
                )
            with dpg.group(tag="cap_row_point", show="point" in shown):
                self._form_row(
                    "轨迹点",
                    lambda width: dpg.add_combo(
                        items=[_NO_TRAJ_POINTS],
                        default_value=_NO_TRAJ_POINTS,
                        width=width,
                        tag="cap_point",
                        callback=self._on_capture_point,
                    ),
                )
            dpg.add_text("来源不可用：—", tag="cap_source_status", wrap=self._wrap())

            # -- ② locate -------------------------------------------------
            self._step_header(
                "②", "定位", "把该位姿应用到实时机械臂，预览才会跟着动。"
            )
            dpg.add_text("姿态：—", tag="cap_locate_summary", wrap=self._wrap())
            with dpg.group(horizontal=True):
                locate = dpg.add_button(
                    label="定位到该位姿", tag="btn_capture_locate",
                    callback=lambda: self._queue_command("capture_locate"),
                    width=200,
                )
                self._stretch(locate, "half")
                dpg.add_text("未定位", tag="cap_locate_state")

            # -- ③ preview ------------------------------------------------
            self._step_header(
                "③", "预览", "证据行来自当前来源与已解析姿态，缺数据时显示「—」。"
            )
            self._form_row(
                "相机",
                lambda width: dpg.add_combo(
                    items=list(capture_workflow.VIEW_LABELS.values()),
                    default_value=capture_workflow.VIEW_LABELS[selection.view],
                    width=width,
                    tag="cap_view",
                    callback=self._on_capture_view,
                ),
            )
            self._form_row(
                "模式",
                lambda width: dpg.add_combo(
                    items=list(capture_workflow.MODE_LABELS.values()),
                    default_value=capture_workflow.MODE_LABELS[selection.mode],
                    width=width,
                    tag="cap_mode",
                    callback=self._on_capture_mode,
                ),
            )
            dpg.add_text(
                "— · 标志点 — · 工作距 — · 有效点 待捕获实测",
                tag="cap_preview_evidence",
                wrap=self._wrap(),
            )
            dpg.add_text(
                "Scanner 视场点云固定使用点云模式；其余相机可切彩色/灰度/深度/点云。",
                wrap=self._wrap(),
            )

            # -- ④ capture ------------------------------------------------
            self._step_header("④", "捕获", "捕获会冻结当前帧；导出只对冻结结果有效。")
            capture_btn = dpg.add_button(
                label="捕获并在画布查看", tag="btn_capture",
                callback=lambda: self._queue_command("capture"),
                width=220, height=40,
            )
            self._apply_item_theme(capture_btn, "studio_theme_primary")
            self._stretch(capture_btn, "full")
            dpg.add_text("结果：尚未捕获", tag="cap_result", wrap=self._wrap())
            with self._card_container("cap_result_card"):
                dpg.add_text("已捕获", tag="cap_result_title")
                dpg.add_text("", tag="cap_result_meta", wrap=self._wrap())
                dpg.add_text("", tag="cap_result_detail", wrap=self._wrap())
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label="查看结果", tag="btn_capture_show",
                        callback=lambda: self._queue_command("capture_show"),
                    )
                    dpg.add_button(
                        label="导出 PNG…", tag="btn_capture_save",
                        callback=lambda: self._show_dialog("capture_save_dialog"),
                    )
            with self._card_container("cap_error_card"):
                dpg.add_text("× 取图失败", tag="cap_error_title")
                # (the glyph becomes ▲ for an expected, operator-fixable cause)
                dpg.add_text("", tag="cap_error_detail", wrap=self._wrap())
                dpg.add_text("", tag="cap_error_recovery", wrap=self._wrap())
                dpg.add_text("", tag="cap_error_code", wrap=self._wrap())
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label="重试", tag="btn_capture_retry",
                        callback=lambda: self._queue_command("capture"),
                    )
                    dpg.add_button(
                        label="重选来源", tag="btn_capture_reselect",
                        callback=self._on_capture_retry_source,
                    )
                    dpg.add_button(
                        label="打开日志", tag="btn_capture_log",
                        callback=lambda: self._queue_command("console"),
                    )
            self._hint_line(
                "捕获后主画布显示冻结的结果；点画布中的「返回 3D 场景」继续调姿态。"
            )
        with dpg.file_dialog(
            directory_selector=False,
            show=False,
            callback=self._on_capture_saved,
            tag="capture_save_dialog",
            width=720,
            height=480,
            default_path="results",
        ):
            if hasattr(dpg, "add_file_extension"):
                dpg.add_file_extension(".png", color=(120, 200, 255, 255))

    # -- capture workflow callbacks -------------------------------------
    def _capture_resolved(self) -> Tuple[Optional[capture_workflow.ResolvedCapture], str]:
        """Resolves the current tab selection against live station/point data."""
        selection = getattr(self, "_capture_selection", None)
        if selection is None:
            selection = self._capture_selection = capture_workflow.CaptureSelection()
        stations = self.payload.get("station_link_frames") or []
        groups = list(getattr(self.state, "trajectory", None).groups)
        return capture_workflow.resolve_selection(selection, len(stations), groups)

    def _on_capture_source(self, _sender: Any, value: Any) -> None:
        source = _wire_value(capture_workflow.SOURCE_LABELS, value)
        if source in capture_workflow.SOURCES:
            self._capture_selection = replace(self._capture_selection, source=source)
        self._sync_capture_panel()

    def _on_capture_station(self, _sender: Any, value: Any) -> None:
        self._capture_selection = replace(
            self._capture_selection,
            station_index=capture_workflow.as_index(value),
        )
        self._sync_capture_panel()

    def _on_capture_group(self, _sender: Any, value: Any) -> None:
        groups = list(self.state.trajectory.groups)
        index = next(
            (i for i, group in enumerate(groups) if group.name == str(value)), 0
        )
        self._capture_selection = replace(
            self._capture_selection, group_index=index, point_index=0
        )
        self._sync_capture_panel()

    def _on_capture_point(self, _sender: Any, value: Any) -> None:
        self._capture_selection = replace(
            self._capture_selection,
            point_index=capture_workflow.as_index(value),
        )
        self._sync_capture_panel()

    def _on_capture_view(self, _sender: Any, value: Any) -> None:
        view = _wire_value(capture_workflow.VIEW_LABELS, value)
        if view in capture_workflow.VIEW_LABELS:
            self._capture_selection = replace(self._capture_selection, view=view)
        self._sync_capture_panel()

    def _on_capture_mode(self, _sender: Any, value: Any) -> None:
        mode = _wire_value(capture_workflow.MODE_LABELS, value)
        if mode in capture_workflow.MODE_LABELS:
            self._capture_selection = replace(self._capture_selection, mode=mode)
        self._sync_capture_panel()

    def _sync_capture_panel(self) -> None:
        """Mirrors the selection into the tab and says whether it is actionable."""
        # Many existing tests build a bare workspace with only the widgets they
        # exercise; a diagnostics mirror must never be the reason an unrelated
        # joint action raises.
        if getattr(self, "_capture_selection", None) is None:
            self._capture_selection = capture_workflow.CaptureSelection()
        for field, default in (
            ("_capture_station_items", ()),
            ("_capture_group_items", ()),
            ("_capture_point_items", ()),
        ):
            if getattr(self, field, None) is None:
                setattr(self, field, default)
        dpg = self.dpg
        exists = getattr(dpg, "does_item_exist", None)

        def present(tag: str) -> bool:
            return exists is None or bool(exists(tag))

        def set_value(tag: str, value: Any) -> None:
            if present(tag) and getattr(dpg, "set_value", None) is not None:
                dpg.set_value(tag, value)

        selection = self._capture_selection
        stations = self.payload.get("station_link_frames") or []
        station_items = (
            [f"站点 {index + 1}/{len(stations)}" for index in range(len(stations))]
            if stations
            else ["（无测量站点）"]
        )
        groups = list(self.state.trajectory.groups)
        group_items = tuple(group.name for group in groups)
        group_index = max(0, min(selection.group_index, len(groups) - 1))
        points = list(groups[group_index].points) if groups else []
        point_items = tuple(
            f"P{index + 1} · " + ", ".join(f"{v:.0f}" for v in point.position_mm()[:3])
            for index, point in enumerate(points)
        ) or (_NO_TRAJ_POINTS,)
        configure = getattr(dpg, "configure_item", None)
        if configure is not None:
            if tuple(station_items) != self._capture_station_items:
                self._capture_station_items = tuple(station_items)
                configure("cap_station", items=station_items)
            if group_items != self._capture_group_items:
                self._capture_group_items = group_items
                configure("cap_group", items=list(group_items))
            if point_items != self._capture_point_items:
                self._capture_point_items = point_items
                configure("cap_point", items=list(point_items))

        set_value("cap_source", capture_workflow.SOURCE_LABELS[selection.source])
        set_value(
            "cap_station",
            station_items[
                min(max(0, selection.station_index), len(station_items) - 1)
            ],
        )
        set_value("cap_group", group_items[group_index])
        set_value(
            "cap_point",
            point_items[
                min(max(0, selection.point_index), len(point_items) - 1)
            ],
        )
        set_value(
            "cap_view", capture_workflow.VIEW_LABELS.get(selection.view, "Scanner · 相机")
        )
        set_value(
            "cap_mode", capture_workflow.MODE_LABELS.get(selection.mode, "彩色")
        )
        # Source-specific fields are *hidden*, not greyed out: a disabled combo
        # still consumes a row and pushed the action buttons off a 1024-px
        # panel (audit UI-006).
        fields = capture_workflow.visible_fields(selection.source)
        if configure is not None:
            for field, tag in (
                ("station", "cap_row_station"),
                ("group", "cap_row_group"),
                ("point", "cap_row_point"),
            ):
                try:
                    configure(tag, show=field in fields)
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
        resolved, reason = self._capture_resolved()
        if resolved is not None:
            status = (
                f"来源可用：{resolved.source_label} · "
                f"{capture_workflow.VIEW_LABELS[resolved.view]} · "
                f"{capture_workflow.MODE_LABELS[resolved.mode]}"
            )
        else:
            status = f"来源不可用：{reason}"
        set_value("cap_source_status", status)
        set_value("cap_locate_summary", self._capture_locate_summary(resolved))
        set_value(
            "cap_locate_state",
            f"已定位 {self._capture_located_at}"
            if str(getattr(self, "_capture_located_at", "") or "")
            else "未定位",
        )
        set_value(
            "cap_preview_evidence",
            self._capture_preview_evidence(resolved)
            if resolved is not None
            else "— · 标志点 — · 工作距 — · 有效点 待捕获实测",
        )
        result = getattr(self, "_capture_result", None)
        error = getattr(self, "_capture_error", None)
        if error is not None:
            set_value("cap_result", f"取图失败：{error.chip_text()}")
        else:
            set_value("cap_result", result["caption"] if result else "结果：尚未捕获")
        self._sync_capture_cards(result, error)

    # -- capture wizard helpers -----------------------------------------
    def _capture_locate_summary(
        self, resolved: Optional[capture_workflow.ResolvedCapture]
    ) -> str:
        """Step ②: which pose is targeted and where the live arm actually is."""
        if resolved is None:
            return "姿态：—"
        angles = list(getattr(getattr(self, "state", None), "joint_angles", ()) or ())
        try:
            degrees = " · ".join(
                f"{math.degrees(float(angle)):.0f}°" for angle in angles[:6]
            )
        except (TypeError, ValueError):  # pragma: no cover - malformed state
            degrees = ""
        return f"目标：{resolved.source_label}｜当前臂：{degrees or '—'}"

    def _capture_marker_counts(
        self, resolved: capture_workflow.ResolvedCapture
    ) -> Tuple[Optional[int], Optional[int]]:
        """``(visible, total)`` cage markers for the resolved station.

        A Tracker capture is only worth anything if enough markers are in the
        cone, so the evidence line has to come from the planner's own verdict
        for *that* station -- never the union over all stations.
        """
        dataset = self.payload.get("scene_dataset") or {}
        stored = dataset.get("markers") or dataset.get("ball_cage") or {}
        ids = list(stored.get("ids") or [])
        total = len(ids) or None
        visibility = self.payload.get("marker_visibility") or {}
        by_station = visibility.get("by_station") or []
        if (
            resolved.source == capture_workflow.SOURCE_STATION
            and 0 <= resolved.station_index < len(by_station)
        ):
            visible = list(by_station[resolved.station_index].get("visible_ids") or [])
        else:
            visible = list(visibility.get("visible_ids") or [])
        visible_count = len(visible) if (visible or total is not None) else None
        return visible_count, total

    def _capture_work_distance(
        self, resolved: capture_workflow.ResolvedCapture
    ) -> Optional[float]:
        """Nominal stand-off from the sensor origin to the workpiece centre."""
        if not str(resolved.view).startswith("scanner"):
            return None
        try:
            tool, _frames = self._capture_pose_source(resolved)
            if tool is None:
                current = getattr(self, "_current_frames", None)
                frames = list(current() or []) if callable(current) else []
                tool = frames[-1] if frames else None
            if tool is None:
                return None
            origin = np.asarray(tool, dtype=float).reshape(4, 4)[:3, 3]
            focus = np.asarray(self._scene_focus(), dtype=float).reshape(3)
            return float(np.linalg.norm(origin - focus))
        except Exception:  # pragma: no cover - evidence must never raise
            return None

    def _capture_preview_evidence(
        self, resolved: capture_workflow.ResolvedCapture
    ) -> str:
        """Step ③ evidence line: pose label, markers, stand-off, valid points.

        Memoised on a cheap signature: ``_refresh_labels`` runs on every pump
        tick, and the stand-off needs the workpiece centre, whose computation
        walks every imported vertex. The signature includes the joint angles
        and the payload identity, so a moved arm or a fresh plan recomputes and
        an idle frame does not.
        """
        angles = tuple(
            round(float(angle), 3)
            for angle in (getattr(getattr(self, "state", None), "joint_angles", ()) or ())
        )
        signature = (
            resolved.pose_key(),
            resolved.view,
            resolved.mode,
            angles,
            id(self.payload),
        )
        memo = getattr(self, "_capture_evidence_memo", None)
        if memo is None:
            memo = self._capture_evidence_memo = {"signature": None, "text": ""}
        if memo.get("signature") == signature:
            return str(memo.get("text") or "")
        visible, total = self._capture_marker_counts(resolved)
        valid_points: Optional[int] = None
        result = getattr(self, "_capture_result", None)
        if (
            result is not None
            and result.get("pose_key") == resolved.pose_key()
            and str(result.get("mode")) == "pointcloud"
        ):
            valid_points = result.get("points")
        text = capture_workflow.format_preview_evidence(
            pose_label=resolved.source_label,
            visible_markers=visible,
            total_markers=total,
            work_distance_mm=self._capture_work_distance(resolved),
            valid_points=valid_points,
        )
        memo["signature"] = signature
        memo["text"] = text
        return text

    def _sync_capture_cards(
        self,
        result: Optional[Mapping[str, Any]],
        error: Optional[studio_errors.UiError],
    ) -> None:
        """Step ④: exactly one of the result card and the failure card.

        Both are *collapsed* rather than greyed out.  A failure hides the
        result card because the previous frozen artefact is no longer what the
        operator just asked for; the artefact itself is kept in
        ``_capture_result`` so a successful retry brings it straight back.
        """
        dpg = self.dpg
        configure = getattr(dpg, "configure_item", None)
        exists = getattr(dpg, "does_item_exist", None)

        def present(tag: str) -> bool:
            return exists is None or bool(exists(tag))

        def show(tag: str, visible: bool) -> None:
            if configure is None or not present(tag):
                return
            try:
                configure(tag, show=bool(visible))
            except Exception:  # pragma: no cover - depends on DPG build
                pass

        def text(tag: str, value: Any) -> None:
            if present(tag) and getattr(dpg, "set_value", None) is not None:
                dpg.set_value(tag, value)

        show("cap_result_card", result is not None and error is None)
        show("cap_error_card", error is not None)
        if result is not None:
            text("cap_result_title", f"已捕获 · {result.get('source', '—')}")
            text(
                "cap_result_meta",
                result.get("meta")
                or capture_workflow.format_result_metadata(
                    at=str(result.get("at", "—")),
                    source_label=str(result.get("source", "—")),
                    view=str(result.get("view", "")),
                    mode=str(result.get("mode", "")),
                    resolution=tuple(result.get("resolution") or (0, 0)),
                ),
            )
            text("cap_result_detail", str(result.get("detail") or ""))
        if error is not None:
            text("cap_error_title", f"{error.glyph} {error.title}")
            text("cap_error_detail", f"原因：{error.detail}")
            text("cap_error_recovery", f"建议：{error.recovery}")
            code_line = f"{error.code}"
            if error.trace_id:
                code_line += f" · 编号 {error.trace_id}"
            if error.action_label:
                code_line += f" · 推荐动作：{error.action_label}"
            text("cap_error_code", code_line)

    def _on_capture_retry_source(self) -> None:
        """Failure-card action: drop the error and re-pick a usable source.

        The callback only clears state; the combo the operator needs is right
        above the card, and ``_sync_capture_panel`` re-shows the source rows.
        """
        self._capture_error = None
        self._capture_selection = replace(
            self._capture_selection,
            source=capture_workflow.SOURCE_CURRENT,
            station_index=0,
            point_index=0,
        )
        self._status_hint = "已切回当前位姿，重新选择来源后再次取图"
        self._sync_capture_panel()
        self._refresh_labels()

    def _report_error(
        self,
        error: studio_errors.UiError,
        *,
        traceback_text: str = "",
        source: str = "studio",
        capture: bool = False,
        retry: Optional[Callable[[], Any]] = None,
    ) -> studio_errors.UiError:
        """Records a structured failure: chip text, console line, ring buffer.

        One entry point so every failing flow leaves the same trail: the chip
        carries ``code`` and ``trace_id``, the console carries the traceback,
        and ``_error_records`` keeps the last 20 for the error drawer, each with
        the recovery verb and (optionally) the callable that retries it.

        An *expected* failure (moved file, denied write, bad input) logs at
        WARN and needs no trace id; anything else logs at ERROR with its
        traceback, which is the split the audit asked for.
        """
        self._last_error = error
        records = getattr(self, "_error_records", None)
        if records is None:
            records = self._error_records = []
        records.append((error, traceback_text, retry))
        del records[:-_ERROR_RECORDS_MAX]
        self._error_revision = getattr(self, "_error_revision", 0) + 1
        if capture:
            self._capture_error = error
        self._status_hint = error.chip_text()
        self._log_event(
            "WARN" if error.expected else "ERROR",
            f"{error.chip_text()} · {error.detail}",
            source=source,
        )
        if traceback_text:
            self._log_event(
                "DEBUG", f"traceback[{error.trace_id}]\n{traceback_text.rstrip()}",
                source=source,
            )
        return error

    def _clear_capture_error(self) -> None:
        """Forgets the capture failure once a capture succeeds again.

        The global chip (``_last_error``) deliberately stays: a failure that
        happened is evidence, and clearing it on an unrelated success is how
        the old transient status line lost track of faults.
        """
        self._capture_error = None

    def _run_capture_locate(self) -> None:
        """Applies the selected station or trajectory point to the live arm."""
        resolved, reason = self._capture_resolved()
        if resolved is None:
            self._report_error(
                studio_errors.error_from_reason(
                    code="CAPTURE-LOCATE",
                    title="无法定位：来源不可用",
                    detail=reason,
                    recovery="切换到可用来源，或先完成一次规划/示教后重新定位。",
                    action="reselect_source",
                    context={"source": self._capture_selection.source},
                ),
                source="capture",
                capture=True,
            )
            self._sync_capture_panel()
            self._refresh_labels()
            return
        self._capture_selection = replace(
            self._capture_selection,
            station_index=resolved.station_index,
            group_index=resolved.group_index,
            point_index=resolved.point_index,
        )
        if resolved.source == capture_workflow.SOURCE_STATION:
            self.state.station_index = resolved.station_index
            self._sync_station_pose()
            self._scene_dirty = True
            self._queue_previews()
        elif resolved.source == capture_workflow.SOURCE_TRAJECTORY:
            book = self.state.trajectory
            book.select_group(resolved.group_index)
            book.active_point = resolved.point_index
            point = book.point(resolved.point_index)
            if point is not None:
                self._apply(
                    {"kind": "joint_vector", "value": list(point.q), "mode": "traj"}
                )
        self._clear_capture_error()
        self._capture_located_at = time.strftime("%H:%M:%S")
        if (
            resolved.source == capture_workflow.SOURCE_TRAJECTORY
            and getattr(self, "_robot_kin", None) is None
        ):
            self._status_hint = (
                f"已选中 {resolved.source_label}；无 URDF 时取图仍按记录的工具位姿渲染"
            )
        else:
            self._status_hint = f"已定位到 {resolved.source_label}"
        self._log_event("INFO", self._status_hint, source="capture")
        self._sync_capture_panel()
        self._refresh_labels()

    def _capture_pose_source(
        self, resolved: capture_workflow.ResolvedCapture
    ) -> Tuple[Optional[np.ndarray], Optional[List[Any]]]:
        """Sensor frame + arm frames for a non-current capture source."""
        if resolved.source == capture_workflow.SOURCE_STATION:
            stations = self.payload.get("station_link_frames") or []
            if not (0 <= resolved.station_index < len(stations)):
                return None, None
            kin = getattr(self, "_robot_kin", None)
            joints = self.payload.get("station_joint_angles") or []
            station_q = (
                joints[resolved.station_index]
                if resolved.station_index < len(joints)
                else None
            )
            if (
                kin is not None
                and isinstance(station_q, Sequence)
                and len(station_q) == kin.dof
            ):
                # Capture the station on the teaching model, the same arm the
                # canvas draws: the kernel link frames belong to the other
                # joint convention (see _current_frames).  The scanner camera
                # still needs flange_to_sensor composed onto the flange frame.
                try:
                    frames = [
                        np.asarray(frame, dtype=float)
                        for frame in kin.link_frames(
                            np.asarray([float(value) for value in station_q], dtype=float)
                        )
                    ]
                except Exception:  # pragma: no cover - malformed station pose
                    frames = []
                if frames:
                    return frames[-1] @ self._flange_to_sensor_matrix(), frames
            frames = [np.asarray(frame, dtype=float) for frame in stations[resolved.station_index]]
            return (frames[-1] if frames else None), frames
        if resolved.source == capture_workflow.SOURCE_TRAJECTORY:
            point = self.state.trajectory.group(resolved.group_index).point(
                resolved.point_index
            )
            if point is None:
                return None, None
            frame = point.matrix()
            return frame, [frame]
        return None, None

    def _run_capture(self) -> None:
        """Renders the selected view for the selected source and freezes it."""
        resolved, reason = self._capture_resolved()
        if resolved is None:
            self._report_error(
                studio_errors.error_from_reason(
                    code="CAPTURE-UNRESOLVED",
                    title="无法取图：来源不可用",
                    detail=reason,
                    recovery="切回「当前位姿」并重试，或先完成规划/示教再选站点或轨迹点。",
                    action="reselect_source",
                    context={"source": self._capture_selection.source},
                ),
                source="capture",
                capture=True,
            )
            self._sync_capture_panel()
            self._refresh_labels()
            return
        tool, frames = self._capture_pose_source(resolved)
        try:
            context = self._preview_context(
                tool_override=tool,
                frames_override=frames,
                station_index=(
                    resolved.station_index
                    if resolved.source == capture_workflow.SOURCE_STATION
                    else None
                ),
            )
            self._render_preview_view(resolved.view, context)
        except Exception as exc:  # pragma: no cover - renderer/driver failure
            self._report_error(
                studio_errors.error_from_exception(
                    exc,
                    code="CAPTURE-RENDER",
                    context={
                        "source": resolved.source,
                        "view": resolved.view,
                        "mode": resolved.mode,
                    },
                    traceback_text=traceback.format_exc(),
                ),
                traceback_text=traceback.format_exc(),
                source="capture",
                capture=True,
            )
            self._sync_capture_panel()
            self._refresh_labels()
            return
        frame = self.frames.get(resolved.view)
        if frame is None:
            self._report_error(
                studio_errors.error_from_reason(
                    code="CAPTURE-NO_FRAME",
                    title="没有拿到完整仿真帧",
                    detail="渲染调用返回了，但这个相机的帧没有写回（可能上一帧被丢弃）。",
                    recovery="重试一次；仍失败时打开日志确认渲染是否报错，或先切到「当前位姿」。",
                    action="retry",
                    context={"view": resolved.view},
                ),
                source="capture",
                capture=True,
            )
            self._sync_capture_panel()
            self._refresh_labels()
            return
        frozen = camera_sim.ViewFrame(
            rgb=np.asarray(frame.rgb).copy(),
            pose=dict(frame.pose),
            fov_deg=float(frame.fov_deg),
            depth_mm=(
                np.asarray(frame.depth_mm).copy()
                if frame.depth_mm is not None
                else None
            ),
            label=f"{resolved.source_label}:{resolved.view}",
        )
        image = self._image_for_frame(resolved.view, frozen, resolved.mode, transform=False)
        detail = ""
        valid_points: Optional[int] = None
        if resolved.mode == "pointcloud":
            points, _colours = camera_sim.depth_to_points(frozen)
            valid_points = int(len(points))
            detail = f"有效点 {valid_points}"
        else:
            distance = self._median_work_distance(frozen.depth_mm)
            if distance is not None:
                detail = f"中心距 {distance:.0f} mm"
        resolution = (int(image.shape[1]), int(image.shape[0]))
        caption = capture_workflow.format_caption(resolved, resolution, detail)
        from PIL import Image

        resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", 3)
        texture = np.asarray(
            Image.fromarray(image).resize((_SCENE_W, _SCENE_H), resample)
        ).astype(np.uint8)
        grabbed_at = time.strftime("%H:%M:%S")
        self._capture_result = {
            "source": resolved.source_label,
            "view": resolved.view,
            "mode": resolved.mode,
            "image": image,
            "texture": texture,
            "caption": caption,
            "detail": detail,
            "pose": dict(frozen.pose),
            # Card metadata: the operator has to be able to tell *when* and
            # *with which sensor settings* an exported PNG was taken.
            "at": grabbed_at,
            "resolution": resolution,
            "points": valid_points,
            "pose_key": resolved.pose_key(),
            "meta": capture_workflow.format_result_metadata(
                at=grabbed_at,
                source_label=resolved.source_label,
                view=resolved.view,
                mode=resolved.mode,
                resolution=resolution,
            ),
        }
        self._clear_capture_error()
        self._show_capture_result()
        self._status_hint = "已捕获结果并显示在画布"
        self._log_event("INFO", f"{caption}（已冻结，可导出）", source="capture")
        self._sync_capture_panel()
        self._refresh_labels()

    def _show_capture_result(self) -> None:
        result = getattr(self, "_capture_result", None)
        # A capture is the newer artefact: drop any focused-feed freeze so the
        # canvas cannot show a stale feed while the result card says otherwise.
        self._canvas_freeze = None
        self._preview_focus = None
        if result is None:
            self._status_hint = "尚无取图结果"
            self._refresh_labels()
            return
        self._capture_view_active = True
        # A frozen capture is a still image the operator judges at full size:
        # never show it through the interactive tier, and make sure the image
        # widget is pointing at the full texture it is uploaded to.
        self._canvas_scale = 1.0
        self._canvas_fast = False
        self._interact_until = 0.0
        self._upload_canvas(result["texture"])
        configure = getattr(self.dpg, "configure_item", None)
        if configure is not None and self._has_item("btn_capture_back"):
            configure("btn_capture_back", show=True)
        self._refresh_freeze_overlay_buttons()
        self.dpg.set_value(
            "scene_hint",
            result["caption"] + " · 旋转 / 平移 / 缩放 / 点「返回 3D 场景」继续调姿态"
        )
        self.dpg.set_value(
            "scene_station_text", f"取图结果：{result['source']}"
        )

    def _return_to_3d_scene(self) -> None:
        self._capture_view_active = False
        self._canvas_freeze = None
        self._preview_focus = None
        configure = getattr(self.dpg, "configure_item", None)
        if configure is not None and self._has_item("btn_capture_back"):
            configure("btn_capture_back", show=False)
        for tag in ("freeze_bar", "matched_table"):
            if self._has_item(tag):
                try:
                    configure(tag, show=False)
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
        self._pair_zoom = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
        self._matched_table_key = None
        self.dpg.set_value(
            "scene_hint",
            "工件 / 标志点 / Tracker / 末端 Scanner / 轨迹 / URDF 机械臂"
            "（左键旋转 · 中键拖拽平移 · 滚轮缩放 · F8 复位）",
        )
        self._scene_dirty = True
        # The pose score and the empty-state prompt were hidden while the feed
        # owned the canvas; bring them (and the transport capsule) back.
        self._sync_canvas_overlays()
        self.render_scene()
        self._refresh_labels()

    def _on_capture_saved(self, _sender: Any, app_data: Any) -> None:
        result = getattr(self, "_capture_result", None)
        if result is None:
            self._report_error(
                studio_errors.error_from_reason(
                    code="CAPTURE-EXPORT-EMPTY",
                    title="没有可导出的冻结结果",
                    detail="导出只对已捕获的冻结帧有效，当前还没有结果。",
                    recovery="先点「捕获并在画布查看」，确认结果卡片出现后再导出。",
                    action="retry",
                ),
                source="capture",
                capture=True,
            )
            self._sync_capture_panel()
            self._refresh_labels()
            return
        path = _dialog_path(app_data)
        if isinstance(path, (list, tuple)):
            path = path[0] if path else ""
        if not path:
            return
        path = Path(str(path))
        if path.suffix.lower() != ".png":
            path = path.with_suffix(".png")
        try:
            from PIL import Image

            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(result["image"]).save(path)
            self._status_hint = f"取图结果已导出：{path}"
            self._log_event("INFO", self._status_hint, source="capture")
        except (OSError, ValueError) as exc:  # pragma: no cover - host filesystem
            self._report_error(
                studio_errors.error_from_exception(
                    exc,
                    code="CAPTURE-EXPORT",
                    context={"path": str(path)},
                    traceback_text=traceback.format_exc(),
                ),
                traceback_text=traceback.format_exc(),
                source="capture",
                capture=True,
            )
        self._sync_capture_panel()
        self._refresh_labels()

    def _build_urdf_tab(self) -> None:
        dpg = self.dpg
        with self._tab_page("URDF", "tab_urdf"):
            with self._section("机械臂模型", "sect_urdf_model", open_it=True):
                self._hint_line("正式模型请导入 URDF；演示 URDF 仅为仿真示意几何")
                imp = dpg.add_button(
                    label="导入 URDF 文件…", callback=self._on_import_urdf, width=200
                )
                self._apply_item_theme(imp, "studio_theme_primary")
                self._stretch(imp, "full")
                demo = dpg.add_button(
                    label="加载演示 URDF", callback=self._on_load_demo_urdf, width=200
                )
                self._stretch(demo, "full")
            with self._section("当前模型", "sect_urdf_state", open_it=True):
                dpg.add_text("未加载", tag="urdf_path_text", wrap=self._wrap())
                dpg.add_text("link 数：0", tag="urdf_link_text")

        with dpg.file_dialog(
            directory_selector=False,
            show=False,
            callback=self._on_urdf_selected,
            tag="urdf_dialog",
            width=720,
            height=460,
        ):
            if hasattr(dpg, "add_file_extension"):
                dpg.add_file_extension(".urdf", color=(120, 190, 255, 255))

    def _joint_dof(self) -> int:
        """Number of teachable axes for the currently loaded robot."""
        kin = getattr(self, "_robot_kin", None)
        if kin is not None:
            return int(kin.dof)
        return len(self.state.joint_angles) or 6

    def _add_joint_slider_rows(self, parent: Optional[str] = None) -> None:
        """Renders one slider/readout row per movable axis."""
        dpg = self.dpg
        group = dpg.group
        # Fixed J1-J6 label column + track + editable numeric box with spin
        # arrows; the track absorbs whatever the panel can spare.
        panel_w = int(getattr(self._geometry(), "panel_w", 380))
        slider_w = max(110, min(420, panel_w - 196))
        for index in range(self._joint_dof()):
            kwargs: Dict[str, Any] = {
                "horizontal": True,
                "tag": f"kin_joint_row_{index}",
            }
            if parent is not None:
                kwargs["parent"] = parent
            limits = getattr(self.state, "joint_limits", None) or []
            pair = limits[index] if index < len(limits) else (-math.pi, math.pi)
            start_deg = (
                math.degrees(float(self.state.joint_angles[index]))
                if index < len(self.state.joint_angles)
                else 0.0
            )
            with group(**kwargs):
                if hasattr(dpg, "add_button"):
                    jlabel = dpg.add_button(
                        label=f"J{index + 1}", width=26
                    )
                    self._apply_item_theme(jlabel, "studio_theme_label")
                else:  # pragma: no cover - minimal test double
                    jlabel = dpg.add_text(f"J{index + 1}")
                self._caption_font(jlabel)
                dpg.add_slider_float(
                    tag=f"kin_joint_{index}",
                    min_value=math.degrees(float(pair[0])),
                    max_value=math.degrees(float(pair[1])),
                    default_value=start_deg,
                    width=slider_w,
                    # No inline text: the value is centred in the track, which
                    # is exactly where the grab sits at 0 deg -- the two drew on
                    # top of each other and read as "0(". The numeric box at
                    # the end of the row is the single, always-legible source.
                    format="",
                    callback=lambda _s, value, idx: self._apply(
                        {
                            "kind": "joint",
                            "index": idx,
                            "value": math.radians(float(value)),
                        }
                    ),
                    # P0: without explicit user_data DPG overwrites idx with
                    # None, int(None) raises and the joint action is silently
                    # swallowed -- the arm never moves.
                    user_data=index,
                )
                if hasattr(dpg, "add_input_float"):
                    box = dpg.add_input_float(
                        tag=f"kin_value_{index}",
                        min_value=math.degrees(float(pair[0])),
                        max_value=math.degrees(float(pair[1])),
                        default_value=start_deg,
                        width=78,
                        format="%.1f°",
                        step=0.5,
                        callback=lambda _s, value, idx: self._apply(
                            {
                                "kind": "joint",
                                "index": idx,
                                "value": math.radians(float(value)),
                            }
                        ),
                        user_data=index,
                    )
                else:  # pragma: no cover - minimal test double
                    box = dpg.add_text(
                        f"{start_deg:.1f}°", tag=f"kin_value_{index}"
                    )
                self._mono_font(box)
                # Legacy readout kept for the existing state contracts; the
                # editable numeric box above is what the operator sees.
                dpg.add_text(
                    "0.0°", tag=f"kin_angle_{index}", show=False
                )
        self._joint_slider_rows = self._joint_dof()
        self._joint_slider_rows_built = self._joint_dof()

    def _rebuild_joint_sliders(self) -> None:
        """Rebuilds the teach sliders after a URDF changes the robot's DOF.

        Deletes the previous tagged rows and re-creates exactly one row per
        movable axis.  No DPG query or GPU work happens here beyond item
        construction, so it is safe to call from the deferred UI path.
        """
        dpg = self.dpg
        delete = getattr(dpg, "delete_item", None)
        exists = getattr(dpg, "does_item_exist", None)
        for index in range(int(getattr(self, "_joint_slider_rows_built", 0))):
            tag = f"kin_joint_row_{index}"
            if delete is not None and (exists is None or exists(tag)):
                delete(tag)
        if hasattr(dpg, "add_slider_float"):
            self._add_joint_slider_rows(parent="kin_sliders_container")
            # A URDF can change the axis count, and the band's height is a
            # function of it: relabel and re-budget in the same deferred pass
            # so a 7-axis import does not leave rows clipped below the band.
            set_value = getattr(dpg, "set_value", None)
            configure = getattr(dpg, "configure_item", None)
            if set_value is not None:
                try:
                    set_value("joint_dock_dof", f"{self._joint_dof()} 轴")
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
            if configure is not None:
                try:
                    configure("joint_dock", height=self._joint_dock_height())
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
        else:  # pragma: no cover - minimal fake without a widget tree
            self._joint_slider_rows = self._joint_dof()
            self._joint_slider_rows_built = self._joint_dof()

    def _joint_dock_chrome(self) -> int:
        """Everything the panel pins besides the pendant and the tab area.

        The flow is pad + tab-scroll + spacing + pendant + spacing + action
        bar + pad: *two* item spacings, not one -- charging one left a ~7 px
        deficit that clipped the pinned「开始规划」button's bottom edge on a
        CJK font.  The action bar's height is measured when it has been laid
        out (its rows are font-dependent); the constant stays the floor.
        """
        action_h = studio_ui.ACTION_BAR_H
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if get_size is not None and (exists is None or exists("action_bar")):
            try:
                measured = int(list(get_size("action_bar"))[1])
            except Exception:  # pragma: no cover - not laid out yet
                measured = 0
            if measured > 0:
                action_h = max(action_h, measured)
        # Publish what the layout will actually charge, so the pump's drift
        # check compares against the applied value, not a guess.
        self._action_bar_chrome_used = action_h
        selector_h = _TAB_SELECTOR_H if getattr(self, "_paged_tabs", False) else 0
        if not getattr(self, "_joint_dock_open", True):
            # The folded pendant leaves a 30 px stub plus its item spacing.
            selector_h += 30 + studio_layout.ITEM_SPACING_Y
        return (
            2 * studio_layout.WINDOW_PAD_Y
            + 2 * studio_layout.ITEM_SPACING_Y
            + action_h
            + selector_h
        )

    def _joint_scroll_height(self, geometry: Any = None) -> int:
        """Height the tab scroll area gets once the pendant has its share."""
        geo = geometry if geometry is not None else self._geometry()
        return studio_ui.panel_split(
            getattr(geo, "body_h", 0),
            self._joint_dof(),
            joint_open=getattr(self, "_joint_dock_open", True),
            chrome_h=self._joint_dock_chrome(),
        )[1]

    def _joint_dock_height(self, geometry: Any = None) -> int:
        """Height the always-visible pendant claims (0 while collapsed).

        It comes out of :func:`studio_ui.panel_split`, the same function the
        tab area's height comes out of: two separate subtractions is exactly
        how a short panel ends up laying out more children than it has pixels.
        """
        geo = geometry if geometry is not None else self._geometry()
        return studio_ui.panel_split(
            getattr(geo, "body_h", 0),
            self._joint_dof(),
            joint_open=getattr(self, "_joint_dock_open", True),
            chrome_h=self._joint_dock_chrome(),
        )[0]

    def _build_joint_dock(self, geometry: Any) -> None:
        """Creates the teach-pendant band that is always on screen.

        It is a sibling of the tab scroll area, not part of a tab: the operator
        touches joints more than anything else while positioning the arm, and
        reaching them used to take "switch to the 运动学 tab" first.  The band
        is subtracted from the scroll area's height, so it can never push the
        pinned primary action out of the panel.
        """
        dpg = self.dpg
        height = self._joint_dock_height(geometry)
        with dpg.child_window(
            tag="joint_dock",
            height=height,
            border=True,
            no_scrollbar=True,
            show=bool(getattr(self, "_joint_dock_open", True)),
        ):
            with dpg.group(horizontal=True, tag="joint_dock_header"):
                dpg.add_text("关节示教", tag="joint_dock_title")
                self._caption_font(
                    dpg.add_text(f"{self._joint_dof()} 轴", tag="joint_dock_dof")
                )
                # Caption-size labels and a stretch kind ("jbtn"): the three
                # actions share whatever the title and the axis count leave, so
                # 「收起」 is never pushed past the panel's right edge.
                for label, tag, callback in (
                    ("回零", "btn_joint_home", self._on_joint_home),
                    ("随机", "btn_joint_random", self._on_joint_random),
                    ("收起", "btn_joint_dock_toggle", self._toggle_joint_dock),
                ):
                    button = dpg.add_button(
                        label=label, tag=tag, callback=callback, width=64
                    )
                    self._caption_font(button)
            # The rows scroll *inside* the band: a 7-axis import on a short
            # client must not grow the band past its capped share.
            rows_h = max(
                studio_ui.JOINT_DOCK_ROW_H,
                height
                - studio_ui.JOINT_DOCK_HEADER_H
                - studio_ui.JOINT_DOCK_PAD_H,
            )
            with dpg.child_window(
                tag="kin_sliders_container", height=rows_h, border=False
            ):
                self._add_joint_slider_rows()

    def _build_joint_dock_stub(self) -> None:
        """One-line re-open strip shown while the pendant is folded away."""
        dpg = self.dpg
        stub = dpg.add_button(
            label="» 关节示教（点击展开）",
            tag="joint_dock_stub",
            width=200,
            height=30,
            callback=self._toggle_joint_dock,
            show=not bool(getattr(self, "_joint_dock_open", True)),
        )
        self._apply_item_theme(stub, "studio_theme_band_kin")
        self._stretch(stub, "full")

    def _toggle_joint_dock(self, *_args: Any, auto: bool = False) -> None:
        """Collapses / expands the pendant, handing the height to the tabs.

        ``auto`` marks the page-driven toggle (see :meth:`_follow_pendant`); a
        click by the operator pins the choice so the page no longer overrides
        it.  DearPyGui passes ``(sender, app_data)`` to a button callback,
        which ``*_args`` swallows.
        """
        if not auto:
            self._joint_dock_pinned = True
        self._joint_dock_open = not self._joint_dock_open
        configure = getattr(self.dpg, "configure_item", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if configure is not None and (exists is None or exists("joint_dock_stub")):
            try:
                configure("joint_dock_stub", show=not self._joint_dock_open)
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        if configure is not None and (exists is None or exists("joint_dock")):
            try:
                configure(
                    "joint_dock",
                    show=bool(self._joint_dock_open),
                    height=self._joint_dock_height(),
                )
                configure(
                    "btn_joint_dock_toggle",
                    label="收起" if self._joint_dock_open else "展开",
                )
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        # Re-run the layout so the tab scroll area gets the difference back.
        apply_geometry = getattr(self, "_apply_geometry", None)
        if apply_geometry is not None:
            apply_geometry(self._geometry())

    def _build_kinematics_tab(self) -> None:
        """Teach-pendant page: five hue-carded modules instead of one long list.

        The page used to be a column of bare lines and fixed-width buttons that
        all hugged the left edge.  It is now five sections (state / teach /
        gizmo + trajectory / turntable / IK), every row label-left with the
        control column stretched to the panel's right edge.
        """
        dpg = self.dpg
        with self._tab_page("运动学", "tab_kinematics"):
            with self._section("TCP 与状态", "sect_kin_tcp", open_it=True):
                self._hint_line("实时关节控制 · 关节角以度显示 · 限位内有效")
                dpg.add_text("TCP 位置：—", tag="kin_tcp_pos", wrap=self._wrap())
                dpg.add_text("TCP 姿态 RPY：—", tag="kin_tcp_rpy", wrap=self._wrap())
                dpg.add_text("状态：手动示教", tag="kin_mode", wrap=self._wrap())
                dpg.add_text("IK：—", tag="kin_ik_status", wrap=self._wrap())
            with self._section("示教与演示", "sect_kin_teach", open_it=True):
                # The six sliders live in the always-visible band below this
                # page (see _build_joint_dock): the pendant must not be one
                # page-switch away from the thing an operator touches most.
                self._hint_line("关节角在下方常驻面板中调节", tag="kin_dock_hint")
                save = dpg.add_button(
                    label="记录示教点", callback=self._on_teach_save, width=200
                )
                self._stretch(save, "full")
                # Empty combo boxes are indistinguishable from a broken widget,
                # so an empty list shows a placeholder and the buttons are
                # disabled (see _sync_kinematics).
                self._form_row(
                    "示教点",
                    lambda width: dpg.add_combo(
                        tag="kin_teach_combo", items=[_NO_TEACH_POINTS], width=width
                    ),
                )
                with dpg.group(horizontal=True):
                    recall = dpg.add_button(
                        label="调用", tag="btn_teach_recall",
                        callback=self._on_teach_recall, width=120,
                    )
                    self._stretch(recall, "half")
                    clear = dpg.add_button(
                        label="清空", tag="btn_teach_clear",
                        callback=self._on_teach_clear, width=120,
                    )
                    self._stretch(clear, "half")
                with dpg.group(horizontal=True):
                    demo = dpg.add_button(
                        label="演示运动", tag="btn_kin_demo",
                        callback=self._toggle_kin_demo, width=150,
                    )
                    self._stretch(demo, "half")
                    self._hint_line("关节按正弦轨迹循环", tag="kin_demo_hint")
            self._build_gizmo_rows()
            with self._section("外部轴 · 工件转台", "sect_kin_turntable", open_it=True):
                with dpg.group(horizontal=True):
                    dpg.add_checkbox(
                        label="启用转台",
                        tag="kin_turntable_enabled",
                        default_value=bool(getattr(self.state, "turntable_enabled", False)),
                        callback=lambda _s, v: self._apply(
                            {"kind": "turntable_toggle", "value": v}
                        ),
                    )
                    dpg.add_text("0.0°", tag="kin_turntable_angle")
                self._form_row(
                    "转台角度",
                    lambda width: dpg.add_slider_float(
                        tag="kin_turntable",
                        min_value=-studio_state.TURNTABLE_LIMIT_DEG,
                        max_value=studio_state.TURNTABLE_LIMIT_DEG,
                        default_value=float(
                            getattr(self.state, "turntable_angle_deg", 0.0)
                        ),
                        width=width,
                        format="%.0f°",
                        callback=lambda _s, v: self._apply(
                            {"kind": "turntable", "value": float(v)}
                        ),
                    ),
                    mono=True,
                )
                with dpg.group(horizontal=True):
                    for label, delta in (("-90°", -90.0), ("+90°", 90.0)):
                        step = dpg.add_button(
                            label=label,
                            width=100,
                            callback=lambda _s=None, _a=None, u=delta: self._apply(
                                {
                                    "kind": "turntable",
                                    "value": float(
                                        getattr(self.state, "turntable_angle_deg", 0.0)
                                        + u
                                    ),
                                }
                            ),
                        )
                        self._stretch(step, "third")
                    zero = dpg.add_button(
                        label="转台回零",
                        width=100,
                        callback=lambda: self._apply({"kind": "turntable", "value": 0.0}),
                    )
                    self._stretch(zero, "third")
            with self._section("笛卡尔 IK 目标", "sect_kin_ik", open_it=True):
                self._hint_line("目标位姿（mm / deg）；先加载 URDF，再观察 3D 实时联动。")
                # Six stacked rows rather than two rows of three: three
                # label+field+step-button triples never fit the panel, so the
                # fields were squeezed to ~30 px and showed "0.(" for "0.0".
                for tag, label, value, step in (
                    ("kin_ik_x", "X (mm)", 300.0, 5.0),
                    ("kin_ik_y", "Y (mm)", -200.0, 5.0),
                    ("kin_ik_z", "Z (mm)", 600.0, 5.0),
                    ("kin_ik_roll", "R (°)", 0.0, 1.0),
                    ("kin_ik_pitch", "P (°)", 0.0, 1.0),
                    ("kin_ik_yaw", "W (°)", 0.0, 1.0),
                ):
                    self._form_row(
                        label,
                        lambda width, tag=tag, value=value, step=step: dpg.add_input_float(
                            tag=tag,
                            default_value=value,
                            width=width,
                            format="%.1f",
                            step=step,
                            step_fast=step * 10.0,
                        ),
                        mono=True,
                    )
                solve = dpg.add_button(
                    label="IK 求解并应用", tag="btn_ik_solve", callback=self._on_ik_solve
                )
                self._apply_item_theme(solve, "studio_theme_primary")

    def _build_gizmo_rows(self) -> None:
        """Tool-frame gizmo plus the hand-built trajectory editor.

        Lives on the kinematics page because that is where the operator already
        thinks about "how the wrist is posed": the gizmo is the Cartesian way
        to say the same thing, and a trajectory point is a captured pose.  The
        point list is a dropdown (not a table) so it fits the panel; it is also
        the insertion anchor, which is why selecting a row does *not* move the
        arm by itself.
        """
        dpg = self.dpg
        with self._section("工具 Gizmo", "sect_kin_gizmo", open_it=True):
            self._hint_line("拖动 3D Scanner 测量坐标系；Tracker / 工件直接改位姿")
            dpg.add_checkbox(
                label="显示 Gizmo",
                tag="kin_gizmo_enabled",
                default_value=bool(getattr(self.state, "gizmo_enabled", True)),
                callback=lambda _s, v: self._apply(
                    {"kind": "gizmo_toggle", "value": bool(v)}
                ),
            )
            self._form_row(
                "手柄模式",
                lambda width: dpg.add_combo(
                    tag="kin_gizmo_mode",
                    items=list(_GIZMO_MODE_LABELS),
                    width=width,
                    callback=self._on_gizmo_mode,
                ),
            )
            self._form_row(
                "操作对象",
                lambda width: dpg.add_combo(
                    tag="kin_gizmo_target",
                    items=list(_GIZMO_TARGET_LABELS),
                    width=width,
                    callback=self._on_gizmo_target,
                ),
            )
            self._form_row(
                "坐标系",
                lambda width: dpg.add_combo(
                    tag="kin_gizmo_frame",
                    items=list(_GIZMO_FRAME_LABELS),
                    width=width,
                    callback=self._on_gizmo_frame,
                ),
            )
            with dpg.group(horizontal=True):
                reset_tracker = dpg.add_button(
                    label="复位 Tracker", width=140,
                    callback=lambda: self._apply(
                        {"kind": "object_pose_reset", "name": "tracker"}
                    ),
                )
                self._stretch(reset_tracker, "half")
                reset_part = dpg.add_button(
                    label="复位工件", width=140,
                    callback=lambda: self._apply(
                        {"kind": "object_pose_reset", "name": "workpiece"}
                    ),
                )
                self._stretch(reset_part, "half")
            self._hint_line(
                "拖动箭头平移 / 拖动圆环旋转 · Scanner 由 IK 反算，"
                "Tracker/工件直接改位姿 · 右键菜单切换手柄 · W 切换世界/局部坐标系",
                tag="kin_gizmo_hint",
            )
        with self._section("轨迹建模", "sect_kin_traj", open_it=True):
            dpg.add_text("轨迹：—", tag="kin_traj_status", wrap=self._wrap())
            self._form_row(
                "轨迹组",
                lambda width: dpg.add_combo(
                    tag="kin_traj_group", items=["轨迹组 1"], width=width,
                    callback=self._on_traj_group_select,
                ),
            )
            with dpg.group(horizontal=True):
                new_group = dpg.add_button(
                    label="新建组", width=120, callback=self._on_traj_group_new
                )
                self._stretch(new_group, "half")
                drop_group = dpg.add_button(
                    label="删除组", width=120, callback=self._on_traj_group_remove
                )
                self._stretch(drop_group, "half")
            with dpg.group(horizontal=True):
                add_point = dpg.add_button(
                    label="添加轨迹点", tag="btn_traj_add",
                    width=140, callback=self._on_traj_add,
                )
                self._stretch(add_point, "half")
                insert_point = dpg.add_button(
                    label="插入轨迹点", tag="btn_traj_insert",
                    width=140, callback=self._on_traj_insert,
                )
                self._stretch(insert_point, "half")
            self._form_row(
                "轨迹点",
                lambda width: dpg.add_combo(
                    tag="kin_traj_points", items=[_NO_TRAJ_POINTS], width=width,
                    callback=self._on_traj_point_select,
                ),
            )
            with dpg.group(horizontal=True):
                for label, callback in (
                    ("回该点", self._on_traj_recall),
                    ("删除点", self._on_traj_remove),
                    ("清空本组", self._on_traj_clear),
                ):
                    cell = dpg.add_button(label=label, width=96, callback=callback)
                    self._stretch(cell, "third")
            with dpg.group(horizontal=True):
                play = dpg.add_button(
                    label="回放轨迹", tag="btn_traj_play",
                    width=140, callback=self._on_traj_play,
                )
                self._stretch(play, "half")
                self._hint_line("—", tag="kin_traj_play_hint")

    # -- gizmo / trajectory callbacks -----------------------------------
    def _on_gizmo_mode(self, _sender: Any, value: Any) -> None:
        mode = _GIZMO_MODE_LABELS.get(str(value), "")
        if mode:
            self._apply({"kind": "gizmo_mode", "value": mode})

    def _on_gizmo_target(self, _sender: Any, value: Any) -> None:
        target = _GIZMO_TARGET_LABELS.get(str(value), "")
        if target:
            self._apply({"kind": "gizmo_target", "value": target})

    def _on_gizmo_frame(self, _sender: Any, value: Any) -> None:
        frame = _GIZMO_FRAME_LABELS.get(str(value), "")
        if frame:
            self._apply({"kind": "gizmo_frame", "value": frame})

    def _traj_tool_pose(self) -> List[float]:
        """Tool (sensor) frame as 16 row-major floats for a trajectory point."""
        frame = self._sensor_frame()
        if frame is None:
            frame = np.eye(4, dtype=float)
        return [float(value) for value in np.asarray(frame, dtype=float).reshape(-1)]

    def _on_traj_add(self) -> None:
        self._apply(
            {
                "kind": "traj_add",
                "q": list(self.state.joint_angles),
                "tool_pose": self._traj_tool_pose(),
            }
        )

    def _on_traj_insert(self) -> None:
        self._apply(
            {
                "kind": "traj_insert",
                "q": list(self.state.joint_angles),
                "tool_pose": self._traj_tool_pose(),
            }
        )

    def _on_traj_point_select(self, _sender: Any, value: Any) -> None:
        try:
            index = int(str(value).split(" ", 1)[0].lstrip("P")) - 1
        except (TypeError, ValueError):
            return
        self._apply({"kind": "traj_point", "index": index})

    def _on_traj_recall(self) -> None:
        self._apply({"kind": "traj_recall"})

    def _on_traj_remove(self) -> None:
        self._apply({"kind": "traj_remove"})

    def _on_traj_clear(self) -> None:
        self._apply({"kind": "traj_clear"})

    def _on_traj_group_new(self) -> None:
        self._apply({"kind": "traj_group_new"})

    def _on_traj_group_select(self, _sender: Any, value: Any) -> None:
        book = getattr(self.state, "trajectory", None)
        if book is None:
            return
        for index, group in enumerate(book.groups):
            if group.name == str(value):
                self._apply({"kind": "traj_group_select", "index": index})
                return

    def _on_traj_group_remove(self) -> None:
        self._apply({"kind": "traj_group_remove"})

    def _on_traj_play(self) -> None:
        """Starts (or stops) joint-space playback of the active group."""
        if getattr(self, "_traj_player", None) is not None:
            self._traj_player = None
            self._status_hint = "轨迹回放已停止"
            self._refresh_labels()
            return
        points = list(self.state.trajectory.group().points)
        if len(points) < 2:
            self._status_hint = "至少两个轨迹点才能回放"
            self._refresh_labels()
            return
        self._traj_player = trajectory_model.TrajectoryPlayer(
            points, float(self.state.playback_speed)
        )
        self._traj_last_tick = 0.0  # advance on the very next pump
        self._status_hint = "轨迹回放中"
        self._refresh_labels()

    def _pump_trajectory(self) -> None:
        """Advances trajectory playback from the main render loop.

        Joint space, like the station playback: one joint vector per frame is
        always a legal configuration, so a replayed point sequence can never
        leave the workspace or flip the wrist branch.
        """
        player = getattr(self, "_traj_player", None)
        if player is None:
            return
        now = time.monotonic()
        last = getattr(self, "_traj_last_tick", 0.0)
        if last and (now - last) < 0.016:
            return
        dt = 0.016 if not last else min(0.1, now - last)
        self._traj_last_tick = now
        pose = player.tick(dt)
        if pose is None:
            self._traj_player = None
            self._status_hint = "轨迹回放完成"
            self._refresh_labels()
            return
        self._apply({"kind": "joint_vector", "value": list(pose), "mode": "traj"})
        if player.finished:
            self._traj_player = None
            self._status_hint = "轨迹回放完成"

    def _sync_trajectory_panel(self) -> None:
        """Mirrors the trajectory model into the panel (lists, counts, greying)."""
        dpg = self.dpg
        exists = getattr(dpg, "does_item_exist", None)
        configure = getattr(dpg, "configure_item", None)
        book = getattr(self.state, "trajectory", None)
        if book is None:
            return

        def present(tag: str) -> bool:
            return exists is None or bool(exists(tag))

        if configure is not None and present("kin_traj_group"):
            names = [group.name for group in book.groups]
            # Rebuilding the item list on every frame of a drag is pure churn
            # (this method runs from _refresh_labels, which a gizmo drag calls
            # continuously); only reconfigure when the names really changed.
            if tuple(names) != getattr(self, "_traj_group_items", None):
                self._traj_group_items = tuple(names)
                configure("kin_traj_group", items=names)
            if names:
                dpg.set_value(
                    "kin_traj_group", names[min(book.active_group, len(names) - 1)]
                )
        group = book.group()
        points = list(group.points)
        if configure is not None and present("kin_traj_points"):
            labels = [
                f"P{index + 1} · " + ", ".join(f"{value:.1f}" for value in point.position_mm())
                for index, point in enumerate(points)
            ]
            if tuple(labels) != getattr(self, "_traj_point_items", None):
                self._traj_point_items = tuple(labels)
                configure("kin_traj_points", items=labels or [_NO_TRAJ_POINTS])
            if not labels:
                dpg.set_value("kin_traj_points", _NO_TRAJ_POINTS)
            elif 0 <= book.active_point < len(labels):
                dpg.set_value("kin_traj_points", labels[book.active_point])
        if present("kin_traj_status"):
            dpg.set_value("kin_traj_status", f"轨迹：{book.summary()}")
        player = getattr(self, "_traj_player", None)
        if present("kin_traj_play_hint"):
            dpg.set_value(
                "kin_traj_play_hint",
                player.progress if player is not None else "—",
            )
        for tag, enabled in (
            ("btn_traj_add", True),
            ("btn_traj_insert", True),
            ("btn_traj_play", len(points) >= 2),
        ):
            if present(tag):
                self._set_disabled_look(tag, not enabled)

    def _build_diagnostic_tab(self) -> None:
        """Three folding evidence blocks, in the order an operator triages.

        The tab used to be one flat column of fourteen readouts with no
        hierarchy, so the three numbers that answer "is the plan good" sat at
        the same visual weight as the window-size telemetry.  Every ``diag_*``
        tag is unchanged -- the refresh path writes the same whole-line values;
        only the arrangement changed.
        """
        dpg = self.dpg
        coverage = (self.payload.get("coverage_payload") or {}).get("global_coverage", "—")
        trajectory = self.payload.get("trajectory_payload") or {}
        with self._tab_page("诊断", "tab_diagnostic"):
            # Three headline KPIs lead the tab (reference HMI: the coverage
            # readout sits above every evidence line).  The diag_* lines
            # below keep their tags and values -- same truth, two views.
            with dpg.group(horizontal=True, tag="diag_kpi_row"):
                self._kpi_card("覆盖率", "kpi_coverage_value", mono=True)
                self._kpi_card("测量站点", "kpi_stations_value", mono=True)
                self._kpi_card("轨迹门禁", "kpi_gate_value", mono=False)
            with self._section("规划与覆盖", "sect_diag_plan", open_it=True):
                self._hint_line(
                    "覆盖率、站点与轨迹有效性：判断这一次规划能不能用。"
                )
                dpg.add_text(f"覆盖率：{coverage}", tag="diag_coverage", wrap=self._wrap())
                dpg.add_text(
                    f"测量站点：{trajectory.get('measurement_station_count', '—')}",
                    tag="diag_stations",
                )
                dpg.add_text(
                    f"轨迹有效：{trajectory.get('valid', '—')}", tag="diag_trajectory"
                )
                dpg.add_text("重规划次数：0", tag="diag_replans")
                dpg.add_text("最近操作：—", tag="diag_action")
            with self._section("扫描证据", "sect_diag_scan", open_it=True):
                self._hint_line(
                    "可扫描区域、遮挡判定与仿真门禁：定位为什么表面没有被测到。"
                )
                # Recessed near-black terminal card (reference: the RAPID
                # lab block) -- six evidence lines read as one instrument
                # instead of six loose rows.
                terminal = getattr(dpg, "child_window", None)
                if terminal is not None:
                    terminal_ctx = terminal(
                        tag="diag_terminal",
                        width=0,
                        height=0,
                        autosize_y=True,
                        border=False,
                        no_scrollbar=True,
                    )
                else:  # pragma: no cover - fake DPG without child_window
                    terminal_ctx = dpg.group(tag="diag_terminal")
                with terminal_ctx:
                    self._apply_item_theme("diag_terminal", "studio_theme_terminal")
                    dpg.add_text("可扫描区域：—", tag="diag_scan", wrap=self._wrap())
                    dpg.add_text("遮挡判定：—", tag="diag_scan_reason", wrap=self._wrap())
                    dpg.add_text("Scanner：—", tag="diag_scanner", wrap=self._wrap())
                    dpg.add_text("热图证据：—", tag="diag_heatmap", wrap=self._wrap())
                    dpg.add_text("仿真门禁：—", tag="diag_simulation", wrap=self._wrap())
                    dpg.add_text("当前帧证据：—", tag="diag_frame_evidence", wrap=self._wrap())
            with self._section("界面状态", "sect_diag_ui", open_it=False):
                dpg.add_text("界面", tag="diag_ui_header")
                dpg.add_text("窗口：—", tag="diag_window")
                dpg.add_text("3D 画布：—", tag="diag_canvas")
                dpg.add_text("读回：—", tag="diag_render", wrap=self._wrap())
                dpg.add_text("预置位：—", tag="diag_views")

    def _build_preview_windows(self) -> None:
        """Builds the bottom feed dock: a checkable header plus four panels.

        The dock used to be a tab bar (one feed on screen at a time).  An
        operator comparing a Tracker pair against the scanner camera needs two
        pictures in the same glance, so the header now carries one checkbox per
        feed (``view_toggle_<name>``) and every checked feed is laid out side
        by side in one horizontal row by :meth:`_arrange_previews`.  Closing a
        feed is still one click (its panel close button or the checkbox), and
        with no feed checked the dock collapses and the 3D canvas takes the
        height back.
        """
        dpg = self.dpg
        palette = studio_ui.PALETTE
        width, height = self._preview_size()
        inner_w = max(200, width - 2 * studio_layout.WINDOW_PAD)
        # ---- header band: title + four checkable feeds + live count ------
        with dpg.group(horizontal=True, tag="preview_dock_bar"):
            dpg.add_text("传感器预览", tag="preview_dock_title")
            # Compact filter controls only; the long per-feed titles live in
            # the unified title bar of each subview, not duplicated up here.
            for name in studio_state.VIEW_NAMES:
                box = dpg.add_checkbox(
                    label=_PREVIEW_SHORT_TITLES[name],
                    tag=f"view_toggle_{name}",
                    default_value=bool(self.state.views.get(name, False)),
                    callback=self._on_dock_view_toggle,
                    user_data=name,
                )
                self._caption_font(box)
                self._add_tip(box, f"勾选后在底部停靠条并排显示「{_PREVIEW_TITLES[name]}」")
            summary = dpg.add_text("0/4 路", tag="preview_dock_summary")
            self._caption_font(summary)
            for label, tag, group, tip in (
                ("全开", "btn_dock_all", "all", "勾选全部四路预览（并排显示）"),
                ("收起", "btn_dock_none", "none", "取消全部勾选，停靠条收起并把高度还给画布"),
            ):
                item = dpg.add_button(
                    label=label,
                    tag=tag,
                    width=52,
                    callback=lambda _s, _v, target: self._queue_command(f"views:{target}"),
                    user_data=group,
                )
                self._add_tip(item, tip)
        # ---- feed panels: one child window per feed, shown on demand -----
        with dpg.group(horizontal=True, tag="preview_row"):
            for name in studio_state.VIEW_NAMES:
                panel_maker = getattr(dpg, "child_window", None)
                if panel_maker is not None:
                    ctx = panel_maker(
                        tag=f"view_panel_{name}",
                        width=0,
                        height=0,
                        border=True,
                        no_scrollbar=True,
                        show=False,
                    )
                else:  # pragma: no cover - test double / old build
                    ctx = dpg.group(tag=f"view_panel_{name}", show=False)
                with ctx:
                    with dpg.group(tag=f"win_{name}"):
                        # Per-feed toolbar: title, display mode, view verbs.
                        with dpg.group(horizontal=True, tag=f"bar_{name}"):
                            title = dpg.add_text(
                                _PREVIEW_SHORT_TITLES[name], tag=f"title_{name}"
                            )
                            self._caption_font(title)
                            self._add_tip(
                                title, f"{_PREVIEW_TITLES[name]} 预览"
                            )
                            # Status lamp: green dot + 同步 when this feed has
                            # a frame, grey + 离线 before the first capture.
                            lamp = dpg.add_text(
                                "○ 离线",
                                tag=f"lamp_{name}",
                                color=palette["text_muted"],
                            )
                            self._caption_font(lamp)
                            self._add_tip(lamp, f"{_PREVIEW_TITLES[name]}：同步 / 离线状态")
                            dpg.add_combo(
                                items=[
                                    _display_label(_VIEW_MODE_LABELS, mode)
                                    for mode in camera_sim.VIEW_MODES
                                ],
                                default_value=_display_label(
                                    _VIEW_MODE_LABELS, self.state.view_modes[name]
                                ),
                                width=72,
                                tag=f"mode_{name}",
                                callback=lambda _s, v, view: self._on_view_mode(view, v),
                                user_data=name,
                            )
                            for label, tag_prefix, tip, action in (
                                ("←", "reset", "适应 / 重置缩放与平移",
                                 lambda _s, _v, view=name: self._reset_preview(view)),
                                ("⊕", "focus",
                                 "弹出到独立窗口（再点一次收回 · 双击画面仍聚焦主画布）",
                                 lambda _s, _v, view=name: self._queue_command(
                                     f"popout_preview:{view}")),
                                ("×", "close", "收起这一路预览",
                                 lambda _s, _v, view=name: self._apply(
                                     {"kind": "view", "name": view, "value": False})),
                            ):
                                item = dpg.add_button(
                                    label=label,
                                    tag=f"{tag_prefix}_{name}",
                                    callback=action,
                                    user_data=name,
                                    width=26,
                                )
                                self._add_tip(item, tip)
                                if tag_prefix == "focus":
                                    # The active theme marks the feeds that
                                    # are currently shown in the detached
                                    # window; _sync_preview_popout rebinds it.
                                    self._apply_item_theme(item, "studio_theme_ghost")
                        spacer = getattr(dpg, "add_spacer", None)
                        with dpg.group(horizontal=True, tag=f"imgrow_{name}"):
                            if spacer is not None:
                                spacer(tag=f"imgpad_{name}", width=0)
                            with dpg.group(tag=f"imgcol_{name}"):
                                dpg.add_image(
                                    f"tex_{name}", tag=f"img_{name}",
                                    width=min(inner_w, _PREVIEW_W), height=_PREVIEW_H,
                                )
                                # Centred weak empty hint, shown until this
                                # feed receives its first frame.
                                empty_text = (
                                    "等待取图 / 覆盖率 0.0%"
                                    if name in ("scanner_camera", "scanner_pointcloud")
                                    else "等待取图 / 双目同步 0 帧"
                                )
                                hint = dpg.add_text(
                                    empty_text,
                                    tag=f"empty_hint_{name}",
                                    color=palette["text_muted"],
                                )
                                self._caption_font(hint)
                                # Fixed bottom data strip: mode, sync frame,
                                # detections, markers / distance / coverage.
                                # The text is Chinese, so it must stay on the
                                # CJK caption font -- Consolas renders every
                                # CJK glyph as "?".
                                hud = dpg.add_text(
                                    "模式：彩色", tag=f"hud_{name}", wrap=inner_w
                                )
                                self._caption_font(hud)
                                self._add_tip(
                                    hud,
                                    "预览统计 HUD：模式 / 同步帧 / 检测 / 匹配 / 可见标志点 / 工作距 / 覆盖率",
                                )
                self.view_windows[name] = False
                if getattr(self, "view_tabs_shown", None) is None:
                    self.view_tabs_shown = {}
                self.view_tabs_shown[name] = False

    def _on_dock_view_toggle(self, _sender: Any, value: Any, name: Any) -> None:
        """Dock header checkbox: show or hide one feed (any combination)."""
        self._apply({"kind": "view", "name": str(name), "value": bool(value)})

    # ------------------------------------------------------------------
    # Detached preview window (dock ⊕)
    # ------------------------------------------------------------------
    def _build_preview_popout(self) -> None:
        """Creates the separate floating window fed by the dock's ⊕ buttons.

        One clicked feed fills it; a second adds the left/right pair; three or
        four use a 2x2 grid (the third is centred in the second row).  The
        window auto-sizes to the rebuilt grid, sits above the dock's per-feed
        ⊕ row so feeds can still be added/removed while it is open, can be
        moved, and is closed by its title-bar X or the header 关闭 button.  It
        never touches the dock checkboxes, unlike the old ⊕ behaviour which
        froze one feed onto the main 3D canvas.
        """
        dpg = self.dpg
        exists = getattr(dpg, "does_item_exist", None)
        if exists is not None and exists("preview_popout"):
            return
        window = getattr(dpg, "window", None)
        add_text = getattr(dpg, "add_text", None)
        add_button = getattr(dpg, "add_button", None)
        add_group = getattr(dpg, "add_group", None)
        if window is None or add_text is None or add_button is None:
            return
        try:
            with window(
                label="传感器预览 · 弹出",
                tag="preview_popout",
                show=False,
                autosize=True,
                no_resize=True,
                no_collapse=True,
                no_scrollbar=True,
            ):
                with dpg.group(horizontal=True, tag="preview_popout_header"):
                    title = add_text("传感器预览 · 弹出", tag="preview_popout_title")
                    self._caption_font(title)
                    reset = add_button(
                        label="重置缩放",
                        tag="btn_preview_popout_reset_zoom",
                        width=84,
                        callback=lambda: self._queue_command("popout_reset_zoom"),
                    )
                    self._add_tip(
                        reset,
                        "重置弹出窗口内各路的缩放与平移；也可双击某一路画面重置该路",
                    )
                    add_button(
                        label="关闭",
                        tag="btn_preview_popout_close",
                        width=64,
                        callback=lambda: self._queue_command("popout_close"),
                    )
                if add_group is not None:
                    add_group(tag="preview_popout_body")
                else:  # pragma: no cover - old DPG
                    with dpg.group(tag="preview_popout_body"):
                        pass
        except Exception:  # pragma: no cover - DPG without autosize support
            return

    def _preview_popout_viewport(self) -> Tuple[int, int]:
        """Client size used to keep the detached grid on screen."""
        dpg = self.dpg
        try:
            width = int(dpg.get_viewport_client_width())
            height = int(dpg.get_viewport_client_height())
        except Exception:  # pragma: no cover - bare test double
            width = height = 0
        if width <= 0 or height <= 0:
            return 1536, 864
        return width, height

    def _preview_popout_dock_top(self) -> Optional[float]:
        """Viewport y of the dock's top edge, or ``None`` when unavailable.

        The detached window sits above the dock so the dock's per-feed ⊕
        buttons stay visible and clickable while it is open.
        """
        getter = getattr(self.dpg, "get_item_pos", None)
        if getter is None:
            return None
        try:
            pos = getter("preview_dock")
            if not pos:
                return None
            wx, wy = self._workspace_origin()
            return float(wy) + float(pos[1])
        except Exception:  # pragma: no cover - bare test double / first frame
            return None

    def _preview_popout_bottom_limit(self) -> Optional[float]:
        """Lowest viewport y the detached window may reach.

        The 2x2 grid needs vertical room; anchoring to the dock's *top* would
        leave small cells.  What must stay reachable while the popup is open
        is the dock's per-feed ⊕ row (adding/removing feeds), so the budget
        runs to just above those buttons.  The dock header may sit behind the
        popup; the ⊕ row stays visible.
        """
        getter = getattr(self.dpg, "get_item_rect_min", None)
        if getter is not None:
            try:
                ys = []
                for name in studio_state.VIEW_NAMES:
                    tag = f"focus_{name}"
                    if not self._has_item(tag):
                        continue
                    y = float(getter(tag)[1])
                    if y > 100.0:
                        ys.append(y)
                if ys:
                    # 24 px of headroom: a 2x2 row of long HUD captions wraps
                    # to two lines and autosize grows a few px past the estimate.
                    return min(ys) - 24.0
            except Exception:  # pragma: no cover - fake/legacy DPG
                pass
        dock_top = self._preview_popout_dock_top()
        if dock_top is not None and dock_top > 240:
            return dock_top - 24.0
        return None

    def _preview_popout_cell_size(
        self, count: int, rows: int, cols: int
    ) -> Tuple[int, int]:
        """Image size for each popout cell, capped by width and dock-⊕ space.

        Cells keep the feed's 16:10 aspect.  The 2x2 grid for three/four
        feeds is height-driven: the height budget runs from the top of the
        screen to just above the dock's ⊕ row, then the width follows the
        aspect; when the width would not fit, the width budget wins and the
        height shrinks proportionally.
        """
        vw, vh = self._preview_popout_viewport()
        max_w = max(480, min(1706, vw - 90))
        top = 24
        bottom = self._preview_popout_bottom_limit()
        if bottom is not None and bottom - top > 240:
            budget_h = int(bottom - top)
        else:
            budget_h = max(280, min(800, vh - 200))
        # Title bar + window padding + header are not part of the image cells.
        # 60 px covers the measured title/header chrome plus the two-line
        # captions the 2x2 cells get at 340 px width.
        content_budget = max(220, budget_h - 60)
        if count <= 1:
            cell_w = min(960, max_w)
        else:
            cell_w = (max_w - _PREVIEW_POPOUT_GAP * (cols - 1)) // max(1, cols)
        row_chrome = _PREVIEW_POPOUT_CAPTION_H + 8
        avail_h = (
            content_budget
            - _PREVIEW_POPOUT_HEADER_H
            - 12
            - rows * row_chrome
            - max(0, rows - 1) * _PREVIEW_POPOUT_GAP
        )
        cell_h = int(round(cell_w * _PREVIEW_H / _PREVIEW_W))
        max_cell_h = max(110, avail_h // max(1, rows))
        if cell_h > max_cell_h:
            cell_h = max_cell_h
            cell_w = int(round(cell_h * _PREVIEW_W / _PREVIEW_H))
        return max(140, cell_w), max(90, cell_h)

    def _preview_popout_caption(self, name: str) -> str:
        """Caption under a popped feed: short title + the dock's live HUD."""
        short = _PREVIEW_SHORT_TITLES.get(name, name)
        getter = getattr(self.dpg, "get_value", None)
        hud = ""
        if getter is not None:
            try:
                hud = str(getter(f"hud_{name}") or "")
            except Exception:  # pragma: no cover - fake/legacy DPG
                hud = ""
        if not hud:
            mode = self.state.view_modes.get(name, "rgb")
            hud = f"模式 {_display_label(_VIEW_MODE_LABELS, mode)}"
        if self.frames.get(name) is None:
            hud += " · 等待帧数据"
        return f"{short} · {hud}"

    def _preview_popout_at(self, x: float, y: float) -> Optional[str]:
        """Popped-out feed image under a viewport point, or ``None``.

        Uses the live rectangles of ``preview_popout_img_<name>`` (the image
        widget, not the cell incl. caption/header) so wheel zoom and drag pan
        apply exactly on the visible picture.  The window itself is a floating
        view: title bar / header / captions are not "over a feed".
        """
        if not getattr(self, "_popout_open", False):
            return None
        get_min = getattr(self.dpg, "get_item_rect_min", None)
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        if get_min is None or get_size is None:
            return None
        for name in list(getattr(self, "_popout_views", []) or []):
            tag = f"preview_popout_img_{name}"
            if not self._has_item(tag):
                continue
            try:
                left, top = get_min(tag)
                width, height = get_size(tag)
            except Exception:  # pragma: no cover - fake/legacy DPG
                continue
            if float(width) <= 0.0 or float(height) <= 0.0:
                continue
            if (
                float(left) <= x <= float(left) + float(width)
                and float(top) <= y <= float(top) + float(height)
            ):
                return str(name)
        return None

    def _preview_popout_pan_scale(self, name: str) -> float:
        """Screen px -> preview px for panning a popped cell at its own width.

        The dock's pan scale assumes its own thumbnail width; a popped cell
        can be much wider (1-up / 2-up) or narrower (2x2), so panning must use
        the actual image widget width for a 1:1 follow-the-cursor feel.
        """
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        width = 0.0
        if get_size is not None:
            try:
                width = float(get_size(f"preview_popout_img_{name}")[0])
            except Exception:  # pragma: no cover - fake/legacy DPG
                width = 0.0
        if width <= 1.0:
            width = float(getattr(self, "_popout_cell_w", 0) or _PREVIEW_W)
        return float(_PREVIEW_W) / max(1.0, width)

    def _rebuild_preview_popout_body(
        self, names: Sequence[str], cell_w: int, cell_h: int
    ) -> None:
        """Rebuilds the auto-sized grid for the current popped-feed list.

        DPG 2.3.1 has no reorder/reparent call, so changing the N-up layout
        (1 → 2 → 3 → 4) deletes the body children and recreates the rows.
        The image widgets keep the *texture* tags ``tex_<name>``, so they stay
        live with the dock; captions read the same HUD state.
        """
        dpg = self.dpg
        body = "preview_popout_body"
        if not self._has_item(body):
            return
        delete = getattr(dpg, "delete_item", None)
        add_text = getattr(dpg, "add_text", None)
        add_image = getattr(dpg, "add_image", None)
        group = getattr(dpg, "group", None)
        spacer = getattr(dpg, "add_spacer", None)
        if delete is None or add_text is None or add_image is None or group is None:
            return
        try:
            delete(body, children_only=True)
        except Exception:  # pragma: no cover - depends on DPG build
            return
        palette = studio_ui.PALETTE
        rows = studio_ui.preview_popout_rows(list(names))
        _rows, cols = studio_ui.preview_popout_grid(len(names))
        try:
            for row_index, row_names in enumerate(rows):
                with group(
                    horizontal=True,
                    tag=f"preview_popout_row_{row_index}",
                    parent=body,
                ):
                    if len(row_names) == 1 and cols > 1:
                        # 3-up: centre the lone trailing image under the pair
                        # instead of gluing it to the left edge.
                        if spacer is not None:
                            spacer(width=(cell_w + _PREVIEW_POPOUT_GAP) // 2)
                    for index, name in enumerate(row_names):
                        if index and spacer is not None:
                            spacer(width=_PREVIEW_POPOUT_GAP)
                        with group(
                            tag=f"preview_popout_cell_{name}",
                            parent=f"preview_popout_row_{row_index}",
                        ):
                            add_image(
                                f"tex_{name}",
                                tag=f"preview_popout_img_{name}",
                                width=cell_w,
                                height=cell_h,
                            )
                            caption = add_text(
                                self._preview_popout_caption(name),
                                tag=f"preview_popout_caption_{name}",
                                color=palette["text_dim"],
                                wrap=cell_w,
                            )
                            self._caption_font(caption)
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _style_preview_popout_buttons(self, names: Sequence[str]) -> None:
        """Lights the dock ⊕ buttons of the feeds currently popped out."""
        binder = getattr(self.dpg, "bind_item_theme", None)
        if binder is None:
            return
        active = set(names)
        for name in studio_state.VIEW_NAMES:
            tag = f"focus_{name}"
            if not self._has_item(tag):
                continue
            try:
                binder(
                    tag,
                    "studio_theme_rail_active"
                    if name in active
                    else "studio_theme_ghost",
                )
            except Exception:  # pragma: no cover - depends on DPG build
                pass

    def _sync_preview_popout(self) -> None:
        """Shows, reflows or hides the detached window for ``_popout_views``."""
        views = getattr(self, "_popout_views", None)
        if not isinstance(views, list):
            self._popout_views = views = []
        names = [str(name) for name in views if str(name) in studio_state.VIEW_NAMES]
        self._popout_views = names
        self._popout_sig = tuple(names)
        self._style_preview_popout_buttons(names)
        if not self._has_item("preview_popout"):
            self._popout_open = bool(names)
            return
        configure = getattr(self.dpg, "configure_item", None)
        if not names:
            if configure is not None:
                try:
                    configure("preview_popout", show=False)
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
            self._popout_open = False
            return
        rows, cols = studio_ui.preview_popout_grid(len(names))
        cell_w, cell_h = self._preview_popout_cell_size(len(names), rows, cols)
        self._popout_cell_w = int(cell_w)
        if self._has_item("preview_popout_title"):
            try:
                self.dpg.set_value(
                    "preview_popout_title",
                    f"传感器预览 · 弹出（{len(names)}/4 路）",
                )
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        self._rebuild_preview_popout_body(names, cell_w, cell_h)
        # The window auto-sizes to the rebuilt grid; estimate its footprint
        # only to centre it over the workspace when it opens/changes count.
        content_w = cols * cell_w + max(0, cols - 1) * _PREVIEW_POPOUT_GAP
        content_h = (
            _PREVIEW_POPOUT_HEADER_H
            + 12
            + rows * (cell_h + _PREVIEW_POPOUT_CAPTION_H + 8)
            + max(0, rows - 1) * _PREVIEW_POPOUT_GAP
        )
        est_w = content_w + 40
        vw, _vh = self._preview_popout_viewport()
        # Anchored at the top, centred horizontally: the space between it and
        # the dock keeps every dock ⊕ button reachable for adding/removing
        # feeds while the popup is open.
        pos = [max(12, (vw - est_w) // 2), 24]
        if configure is not None:
            try:
                configure("preview_popout", show=True, pos=pos)
            except Exception:
                try:
                    configure("preview_popout", show=True)
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
        self._popout_open = True

    def _pump_preview_popout(self) -> None:
        """Keeps the detached window in step with dock/feed closes and its X."""
        views = getattr(self, "_popout_views", None)
        if not isinstance(views, list):
            return
        changed = False
        open_feeds = getattr(self, "view_windows", None) or {}
        for name in list(views):
            if name not in studio_state.VIEW_NAMES or not open_feeds.get(name):
                views.remove(name)
                changed = True
        if getattr(self, "_popout_open", False):
            show = None
            getter = getattr(self.dpg, "get_item_configuration", None)
            if getter is not None:
                try:
                    show = bool(getter("preview_popout").get("show"))
                except Exception:  # pragma: no cover - fake/legacy DPG
                    show = None
            if show is None:
                visible = getattr(self.dpg, "is_item_visible", None)
                if visible is not None:
                    try:
                        show = bool(visible("preview_popout"))
                    except Exception:  # pragma: no cover - not laid out yet
                        show = None
            if show is False:
                views.clear()
                self._popout_open = False
                changed = True
        if changed:
            if views:
                self._status_hint = f"独立预览窗口：{len(views)} 路（已同步停靠条）"
            else:
                self._status_hint = "独立预览窗口已收起（停靠条 ⊕ 可再次弹出）"
        if changed or tuple(views) != getattr(self, "_popout_sig", None):
            self._sync_preview_popout()

    def _toggle_popout_preview(self, name: str) -> None:
        """Dock ⊕ payload: add/remove one feed from the detached window."""
        name = str(name)
        if name not in studio_state.VIEW_NAMES:
            return
        views = getattr(self, "_popout_views", None)
        if not isinstance(views, list):
            self._popout_views = views = []
        if name in views:
            views.remove(name)
        else:
            if not (getattr(self, "view_windows", {}) or {}).get(name, False):
                self._status_hint = (
                    f"「{_PREVIEW_TITLES[name]}」未打开，先在停靠条勾选这一路"
                )
                self._refresh_labels()
                return
            views.append(name)
        self._sync_preview_popout()
        if views:
            self._status_hint = (
                f"独立预览窗口：{len(views)} 路"
                "（滚轮缩放 · 拖动平移 · 双击画面重置该路；"
                "停靠条 ⊕ 增减，X /「关闭」收起）"
            )
        else:
            self._status_hint = "独立预览窗口已收起（停靠条 ⊕ 可再次弹出）"
        self._refresh_labels()

    def _close_preview_popout(self) -> None:
        """Header 关闭 button: hides the window and forgets its feed list."""
        views = getattr(self, "_popout_views", None)
        if isinstance(views, list):
            views.clear()
        self._sync_preview_popout()
        self._status_hint = "独立预览窗口已收起（停靠条 ⊕ 可再次弹出）"
        self._refresh_labels()

    def _reset_popout_previews(self) -> None:
        """Popup header 重置缩放: identity transform for every popped feed."""
        names = [
            str(name)
            for name in (getattr(self, "_popout_views", None) or [])
            if str(name) in studio_state.VIEW_NAMES
        ]
        for name in names:
            self._reset_preview(name)
        self._status_hint = (
            "已重置弹出窗口缩放（滚轮缩放 · 拖动平移 · 双击画面重置该路）"
        )
        self._refresh_labels()

    # ------------------------------------------------------------------
    # Console
    # ------------------------------------------------------------------
    def _pump_log_file(self) -> None:
        """Mirrors the buffer to ``INSPECT_STUDIO_LOG_FILE`` while running.

        Written continuously rather than at teardown: a hard crash (or the
        task manager) is exactly when the log matters, and a ``finally`` block
        never runs then.  Throttled to twice a second because the file is a
        diagnostic, not a journal.
        """
        path = os.environ.get("INSPECT_STUDIO_LOG_FILE", "").strip()
        if not path:
            return
        now = time.monotonic()
        if now - getattr(self, "_log_file_tick", 0.0) < 0.5:
            return
        self._log_file_tick = now
        revision = studio_log.LOG.revision
        if revision == getattr(self, "_log_file_revision", -1):
            return
        self._log_file_revision = revision
        try:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(studio_log.LOG.text("DEBUG") + "\n")
        except OSError:
            # A bad path must not spam the buffer it is supposed to record.
            self._log_file_tick = now + 30.0

    def _build_error_drawer(self) -> None:
        """The error drawer: recent structured failures plus recovery verbs.

        The console is the *technical* log; this window is the operator-facing
        record.  It is a floating window like the console and the help window —
        docking it inside the workspace would eat canvas height that the
        hard-bounded layout has already allocated.
        """
        dpg = self.dpg
        exists = getattr(dpg, "does_item_exist", None)
        if exists is not None and exists("error_drawer"):
            return
        with dpg.window(
            label="错误抽屉 · 最近失败与恢复动作",
            tag="error_drawer",
            show=False,
            width=760,
            height=360,
            pos=[96, 200],
        ):
            dpg.add_text("最近错误：无", tag="error_drawer_summary")
            dpg.add_text(
                "每条记录都带稳定编号；技术细节（traceback）在 Console 日志里。",
                wrap=700,
            )
            with dpg.group(tag="error_drawer_list"):
                pass
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="导出错误报告…", tag="btn_error_export", width=150,
                    callback=self._on_export_error_report,
                )
                dpg.add_button(
                    label="打开 Console", tag="btn_error_console", width=130,
                    callback=lambda: self._toggle_console(True),
                )
                dpg.add_button(
                    label="清空", tag="btn_error_clear", width=80,
                    callback=self._on_clear_errors,
                )
                dpg.add_button(
                    label="关闭", tag="btn_error_close", width=80,
                    callback=lambda: self._toggle_error_drawer(False),
                )

    def _toggle_error_drawer(self, show: Optional[bool] = None) -> None:
        """Opens/closes the drawer; the paint happens on the next pump tick."""
        dpg = self.dpg
        if show is None:
            show = not getattr(self, "_error_drawer_visible", False)
        self._error_drawer_visible = bool(show)
        configure = getattr(dpg, "configure_item", None)
        if configure is None:
            return
        try:
            configure("error_drawer", show=self._error_drawer_visible)
        except Exception:  # pragma: no cover - drawer not built
            return
        if self._error_drawer_visible:
            self._error_drawer_revision = -1  # full repaint on open
            self._sync_error_chip()

    def _sync_error_chip(self) -> None:
        """Writes the persistent chip: one line, clickable, never transient.

        The status hint is overwritten by the next action, so a failure that
        only lived there was gone within a second (audit UI-008). The chip
        stays until the operator clears it or a later record replaces it.
        """
        dpg = self.dpg
        configure = getattr(dpg, "configure_item", None)
        exists = getattr(dpg, "does_item_exist", None)
        if configure is None or (exists is not None and not exists("btn_error_chip")):
            return
        error = getattr(self, "_last_error", None)
        if error is None:
            label, show = "● 无错误", False
        else:
            # Never truncate the code: it is the part the operator quotes.
            room = max(6, _ERROR_CHIP_CHARS - len(error.code) - 5)
            title = error.title
            if len(title) > room:
                title = title[: max(1, room - 1)] + "…"
            label = f"{error.glyph} {title} · {error.code}"
            show = True
        try:
            configure("btn_error_chip", label=label, show=show)
        except Exception:  # pragma: no cover - depends on DPG build
            pass
        # The chip keeps a reserved slot in the status row either way, so the
        # hint stays put; re-running the row only refreshes the spacer width.
        self._sync_status_row()

    def _pump_errors(self) -> None:
        """Repaints the chip, and the drawer body only when it changed."""
        self._sync_error_chip()
        if not getattr(self, "_error_drawer_visible", False):
            return
        dpg = self.dpg
        exists = getattr(dpg, "does_item_exist", None)
        if exists is not None and not exists("error_drawer_list"):
            return
        now = time.monotonic()
        if now - getattr(self, "_error_drawer_tick", 0.0) < 0.2:
            return
        self._error_drawer_tick = now
        revision = getattr(self, "_error_revision", 0)
        if revision == getattr(self, "_error_drawer_revision", -1):
            return
        self._error_drawer_revision = revision
        self._rebuild_error_drawer()

    def _rebuild_error_drawer(self) -> None:
        """Recreates the drawer rows.  Main loop only — never in a callback."""
        dpg = self.dpg
        delete = getattr(dpg, "delete_item", None)
        if delete is not None:
            try:
                delete("error_drawer_list", children_only=True)
            except Exception:  # pragma: no cover - drawer not built
                return
        records = list(getattr(self, "_error_records", []) or [])
        if not records:
            if getattr(dpg, "set_value", None) is not None:
                dpg.set_value("error_drawer_summary", "最近错误：无")
            return
        dpg.set_value(
            "error_drawer_summary",
            f"最近错误 {len(records)} 条（最新在上）· 编号用于回报缺陷",
        )
        for index in range(len(records) - 1, -1, -1):
            error, _traceback_text, _retry = records[index]
            # ``parent`` is explicit: this method runs from pump(), where no
            # container is on DearPyGui's implicit stack, and an unparented
            # ``group()`` is rejected outright ("Parent could not be deduced").
            with dpg.group(parent="error_drawer_list"):
                head = f"{index + 1}. {error.glyph} {error.title} · {error.code}"
                if error.trace_id:
                    head += f" · #{error.trace_id}"
                dpg.add_text(head, wrap=700)
                dpg.add_text(f"原因：{error.detail}", wrap=700)
                dpg.add_text(f"建议：{error.recovery}", wrap=700)
                with dpg.group(horizontal=True):
                    dpg.add_text(
                        time.strftime("%H:%M:%S", time.localtime(error.at or time.time()))
                    )
                    if error.action_label:
                        dpg.add_button(
                            label=f"恢复：{error.action_label}",
                            width=150,
                            user_data=int(index),
                            callback=self._on_error_action_item,
                        )
                dpg.add_separator()

    def _on_error_action_item(self, _sender: Any, _app_data: Any, user_data: Any) -> None:
        """Drawer button: queue the recovery, never execute it in a callback."""
        try:
            index = int(user_data)
        except (TypeError, ValueError):
            return
        self._pending_keys.append(f"error_action:{index}")

    def _run_error_action(self, index: int) -> None:
        """Dispatches one recovery verb for the failure at ``index``."""
        records = list(getattr(self, "_error_records", []) or [])
        if not (0 <= index < len(records)):
            return
        error, _traceback_text, retry = records[index]
        action = str(error.action or "")
        if action == "retry":
            if callable(retry):
                self._toggle_error_drawer(False)
                retry()
                return
            self._status_hint = (
                f"{error.code} 没有可自动重试的动作；按建议修正后重做该操作"
            )
        elif action == "reselect_file":
            self._toggle_error_drawer(False)
            dialog = str(error.context.get("dialog") or "")
            if dialog == "urdf":
                self._on_import_urdf()
            elif dialog == "part":
                self._on_import_part()
            else:
                self._status_hint = "请从「文件」菜单重新选择文件"
        elif action == "reselect_source":
            self._toggle_error_drawer(False)
            self._on_capture_retry_source()
            self._pending_keys.append("capture_tab")
        elif action == "rollback":
            self._toggle_error_drawer(False)
            self._return_to_3d_scene()
        elif action == "diagnostics":
            self._toggle_error_drawer(False)
            self._pending_keys.append("diagnostics")
        elif action == "export_report":
            self._on_export_error_report()
            return
        else:  # open_log and anything unknown lands in the technical log
            self._toggle_console(True)
            return
        self._refresh_labels()

    def _on_clear_errors(self) -> None:
        """Clears the chip and the drawer.  The console log is untouched."""
        self._error_records = []
        self._last_error = None
        self._capture_error = None
        self._error_revision = getattr(self, "_error_revision", 0) + 1
        self._status_hint = "错误记录已清空（Console 日志仍保留技术细节）"
        self._sync_error_chip()
        self._sync_capture_panel()
        self._refresh_labels()

    def _on_export_error_report(self) -> None:
        """Writes the recent failures, with tracebacks, to ``results/``."""
        import json

        records = list(getattr(self, "_error_records", []) or [])
        payload = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "count": len(records),
            "errors": [
                dict(error.to_dict(), traceback=traceback_text)
                for error, traceback_text, _retry in records
            ],
        }
        root = Path(_ROOT) / "results"
        path = root / f"error-report-{time.strftime('%Y%m%d-%H%M%S')}.json"
        try:
            root.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except (OSError, TypeError, ValueError) as exc:
            self._report_error(
                studio_errors.error_from_exception(
                    exc,
                    code="ERROR-REPORT",
                    context={"path": str(path)},
                    traceback_text=traceback.format_exc(),
                ),
                traceback_text=traceback.format_exc(),
                source="errors",
            )
            self._refresh_labels()
            return
        self._status_hint = f"错误报告已导出：{path}"
        self._log_event("INFO", self._status_hint, source="errors")
        self._refresh_labels()

    def _build_console_window(self) -> None:
        """Floating console that mirrors the runtime log and stderr.

        A packaged GUI has no console attached, so every diagnostic the process
        produced -- render retries, IK residuals, why the coverage overlay went
        idle -- was invisible exactly when it was needed.  The window is a
        view over :data:`sim.studio_log.LOG`; it never owns the messages, so
        closing it loses nothing.
        """
        dpg = self.dpg
        exists = getattr(dpg, "does_item_exist", None)
        if exists is not None and exists("console_window"):
            return
        with dpg.window(
            label="Console · 运行日志",
            tag="console_window",
            show=False,
            width=860,
            height=300,
            pos=[48, 480],
        ):
            with dpg.group(horizontal=True):
                dpg.add_text("级别")
                dpg.add_combo(
                    list(_CONSOLE_LEVELS),
                    tag="console_level",
                    default_value="全部",
                    width=120,
                    callback=self._on_console_level,
                )
                dpg.add_checkbox(
                    label="自动滚动", tag="console_autoscroll", default_value=True
                )
                dpg.add_button(
                    label="复制", width=64, callback=self._on_console_copy
                )
                dpg.add_button(
                    label="清空", width=64, callback=self._on_console_clear
                )
                dpg.add_button(
                    label="关闭", width=64, callback=lambda: self._toggle_console(False)
                )
                dpg.add_text("", tag="console_summary")
            with dpg.child_window(
                tag="console_scroll", height=-1, border=False, horizontal_scrollbar=False
            ):
                pass

    def _console_min_level(self) -> str:
        dpg = self.dpg
        try:
            label = str(dpg.get_value("console_level"))
        except Exception:  # pragma: no cover - window not built
            label = "全部"
        return _CONSOLE_LEVELS.get(label, "DEBUG")

    def _on_console_level(self) -> None:
        """Filter change: rebuild on the next pump rather than in the callback."""
        self._console_seq = -1
        self._console_revision = -1

    def _on_console_clear(self) -> None:
        studio_log.LOG.clear()
        self._console_seq = -1
        self._console_revision = -1

    def _on_console_copy(self) -> None:
        dpg = self.dpg
        text = studio_log.LOG.text(self._console_min_level(), limit=_CONSOLE_MAX_ROWS)
        setter = getattr(dpg, "set_clipboard_text", None)
        if setter is not None:
            try:
                setter(text or "（日志为空）")
            except Exception:  # pragma: no cover - clipboard unavailable
                pass

    def _toggle_console(self, show: Optional[bool] = None) -> None:
        dpg = self.dpg
        if show is None:
            show = not getattr(self, "_console_visible", False)
        self._console_visible = bool(show)
        try:
            dpg.configure_item("console_window", show=self._console_visible)
        except Exception:  # pragma: no cover - window not built
            return
        if self._console_visible:
            self._console_seq = -1  # full repaint on open
            self._console_revision = -1
            self._place_console()
        self._status_hint = "Console 已打开" if self._console_visible else "Console 已关闭"
        self._refresh_labels()

    def _place_console(self) -> None:
        """Anchors the console over the lower-left of the 3D canvas."""
        try:
            client_w, client_h = self._viewport_client()
        except Exception:  # pragma: no cover - viewport not created
            return
        width = min(960, max(560, int(client_w * 0.52)))
        height = min(340, max(220, int(client_h * 0.34)))
        pos = [max(24, int(client_w * 0.02)), max(80, client_h - height - 96)]
        try:
            self.dpg.configure_item(
                "console_window", width=width, height=height, pos=pos
            )
        except Exception:  # pragma: no cover - window not built
            pass

    def _pump_console(self) -> None:
        """Repaints the console from the log buffer.  Main loop only.

        Text items are appended, never rebuilt per line: a rebuild costs one
        DPG item deletion plus N creations, which at 20 log lines a second is
        the difference between a smooth viewport and a stuttering one.
        """
        if not getattr(self, "_console_visible", False):
            return
        dpg = self.dpg
        exists = getattr(dpg, "does_item_exist", None)
        if exists is not None and not exists("console_scroll"):
            return
        now = time.monotonic()
        if now - getattr(self, "_console_tick", 0.0) < 0.2:
            return
        self._console_tick = now
        revision = studio_log.LOG.revision
        if revision == getattr(self, "_console_revision", -1):
            return
        self._console_revision = revision
        level = self._console_min_level()
        since = getattr(self, "_console_seq", -1)
        entries = studio_log.LOG.entries(level, since=max(0, since))
        contiguous = bool(entries) and entries[0].seq == since + 1
        if since < 0 or not contiguous:
            # Buffer rotated, was cleared, or the filter changed: repaint the
            # tail.  Anything else would leave holes or duplicate rows.
            try:
                dpg.delete_item("console_scroll", children_only=True)
            except Exception:  # pragma: no cover - window not built
                return
            self._console_rows = 0
            entries = studio_log.LOG.entries(level, limit=_CONSOLE_TAIL_ROWS)
        if not entries:
            return
        for entry in entries:
            try:
                dpg.add_text(entry.line(), parent="console_scroll", wrap=0)
            except Exception:  # pragma: no cover - DPG lifetime race
                return
            self._console_rows = getattr(self, "_console_rows", 0) + 1
        self._console_seq = entries[-1].seq
        if getattr(self, "_console_rows", 0) > _CONSOLE_MAX_ROWS:
            self._console_seq = -1  # next tick repaints the tail
        autoscroll = True
        try:
            autoscroll = bool(dpg.get_value("console_autoscroll"))
        except Exception:  # pragma: no cover - window not built
            pass
        if autoscroll:
            scroller = getattr(dpg, "set_y_scroll", None)
            if scroller is not None:
                try:
                    scroller("console_scroll", -1.0)
                except Exception:  # pragma: no cover - DPG version drift
                    pass
        if os.environ.get("INSPECT_STUDIO_SCENE_DEBUG", "").strip():
            # Throttled, and it has to be: this line goes through the stderr
            # tee, so it lands in the buffer it is measuring -- printing it
            # every tick fed the console from inside the console and grew one
            # row per frame forever.
            stamp = time.monotonic()
            if stamp - getattr(self, "_console_debug_tick", 0.0) >= 2.0:
                self._console_debug_tick = stamp
                getter = getattr(dpg, "get_item_children", None)
                rows = -1
                if getter is not None:
                    try:
                        children = getter("console_scroll") or {}
                        if isinstance(children, dict):
                            rows = sum(len(items) for items in children.values())
                        else:
                            rows = len(children)
                    except Exception:  # pragma: no cover - DPG lifetime race
                        rows = -2
                print(
                    f"[console] visible rows={rows} seq={self._console_seq} "
                    f"buffered={len(studio_log.LOG)}",
                    file=sys.stderr,
                )
        try:
            counts = studio_log.LOG.counts()
            dpg.set_value(
                "console_summary",
                f"共 {len(studio_log.LOG)} 条 · 警告 {counts.get('WARN', 0)} · "
                f"错误 {counts.get('ERROR', 0)}",
            )
        except Exception:  # pragma: no cover - window not built
            pass

    def _build_help_window(self) -> None:
        """Real help dialog: the menu item used to only write a status line."""
        dpg = self.dpg
        exists = getattr(dpg, "does_item_exist", None)
        if exists is not None and exists("help_window"):
            return
        with dpg.window(
            label="帮助 · 操作说明", tag="help_window", show=False,
            width=760, height=560, pos=[160, 120],
        ):
            dpg.add_text("鼠标")
            for line in (
                "3D 场景：左键旋转 · 中键拖拽平移 · 滚轮缩放 · F8 复位",
                "传感器预览：滚轮缩放 · 左键拖拽平移 · 「重置」还原",
                "传感器预览 ⊕：把该路弹出到独立窗口（点第二路自动左右并排，3–4 路改为 2×2，第三路居中）；再点收回；窗口 X / 「关闭」收起；双击画面仍聚焦主画布",
                "弹出窗口内：滚轮缩放该路 · 左键拖动平移 · 双击画面重置该路缩放 · 标题栏「重置缩放」重置全部（与停靠条同一路共用缩放）",
                "场景树：勾选框切换图层 · 组名整组开关 · 名称选中高亮",
            ):
                dpg.add_text("· " + line, wrap=700)
            dpg.add_separator()
            dpg.add_text("键盘")
            for line in (
                "F1  打开 / 关闭本帮助",
                "F2  打开 / 关闭 Console 运行日志",
                "F3  聚焦当前选中的对象（场景树或画布点选后生效）",
                "F4  切换右侧控制面板（紧凑/窄布局下与工具栏「控制面板」同效）",
                "F5  按当前参数重新规划并应用",
                "F6  打开「取图」工作台（位姿 / 站点 / 轨迹点 → 图像 / 点云）",
                "F7  导入工件（STL / OBJ / PLY / STEP / IGES）",
                "F8  复位视角（等轴）",
                "F9  播放 / 暂停测量站点回放",
                "Esc 退出冻结画面；画布未冻结时取消当前选择",
            ):
                dpg.add_text("· " + line, wrap=700)
            dpg.add_separator()
            dpg.add_text("Tracker 标志点叠加")
            for line in (
                "「视图 → 叠加标志点识别 / 双目匹配」开关 Tracker 画面上的识别叠加："
                "绿圈 = 已匹配，橙圈 = 未匹配，底部条 = 双目匹配清单。",
                "「主画布下方预览工具栏 → 标志点编号」单独隐藏编号文本：240 个标志点"
                "全部标注时画面过密，可只看圆环与 HUD。",
                "末端球笼为镂空碳纤维框架：60 个顶点各鼓起一个多面体凸包，每个凸包面"
                "各嵌一片圆形靶标，共 240 片，朝向覆盖全球，任意滚转角都有可测子集。",
            ):
                dpg.add_text("· " + line, wrap=700)
            dpg.add_separator()
            dpg.add_text("可扫描区域高亮")
            for line in (
                "工件表面琥珀色 = 当前末端位姿下该处可被结构光测得；深灰 = 不可测。",
                "拖动关节滑块 / 回放站点 / IK 时高亮实时跟随，颜色由内核的同一套"
                "视场·景深·入射角·投影器判据给出。",
                "位姿停下后会再跑一次精确遮挡（深度缓冲）；网格过大时退化为背面剔除近似，"
                "「诊断」页会标明当前用的是哪一种。",
                "「视图 → 可扫描区域高亮」可关闭叠加，恢复工件原色。",
            ):
                dpg.add_text("· " + line, wrap=700)
            dpg.add_separator()
            dpg.add_text("取图（位姿 / 站点 / 轨迹点 → 仿真图像 / 点云）")
            for line in (
                "F6 进入「取图」页：选来源 → 定位 → 选相机与模式 → 捕获并在主画布查看。",
                "「定位到该位姿」只改变仿真臂的姿态；捕获结果会冻结，后续移动不会偷偷改图。",
                "结果说明给出来源、相机、模式、分辨率、中心工作距 / 有效点数；「导出 PNG…」保存当前结果。",
            ):
                dpg.add_text("· " + line, wrap=700)
            dpg.add_separator()
            dpg.add_text(
                "规划参数只影响下一次规划；重新规划被拒绝时当前场景保持不变。",
                wrap=700,
            )
            dpg.add_button(label="关闭", callback=self._show_help, width=120)

    def _measure_dock_panel_chrome(self) -> int:
        """Per-feed chrome (everything but the picture), measured live.

        ``studio_ui.DOCK_PANEL_CHROME_H`` assumed a one-line HUD; a live
        tracker feed's HUD wraps to two lines and its bottom row was clipped
        by ~18 px on every cold start (measured: hud ends at 236 inside a 226
        panel).  The real chrome is pad + title bar + two spacings + the
        tallest HUD on screen; the constant stays as the floor so the first
        frame -- before any feed has been laid out -- keeps today's budget.
        """
        base = studio_ui.DOCK_PANEL_CHROME_H
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if get_size is None:
            return base
        bar_h = hud_h = 0
        for name in studio_state.VIEW_NAMES:
            if not getattr(self, "view_windows", {}).get(name):
                continue
            for prefix, store in ((f"bar_{name}", "bar"), (f"hud_{name}", "hud")):
                if exists is not None and not exists(prefix):
                    continue
                try:
                    height = int(list(get_size(prefix))[1])
                except Exception:  # pragma: no cover - not laid out yet
                    continue
                if height <= 0:
                    continue
                if store == "bar":
                    bar_h = max(bar_h, height)
                else:
                    hud_h = max(hud_h, height)
        if bar_h <= 0:
            return base
        chrome = (
            2 * studio_layout.WINDOW_PAD_Y
            + bar_h
            + 2 * studio_layout.ITEM_SPACING_Y
            + max(hud_h, studio_ui.DOCK_HUD_MIN_H)
        )
        return max(base, chrome)

    def _arrange_previews(self) -> None:
        """Lays out the checkable feed combination inside the bottom dock.

        Every checked feed gets an equal column in one horizontal row
        (:func:`studio_layout.multiview_dock_geometry`), so 1-4 pictures keep
        the native 640x400 aspect and the dock keeps one fixed height budget
        instead of growing with the number of feeds.  With no feed checked the
        whole dock collapses and the 3D canvas takes the height back.

        ``_preview_origins`` still publishes a fallback origin for every open
        feed so the wheel/drag hit test works without a DPG query on the
        callback thread; :meth:`_preview_at` prefers the live widget rects.
        """
        client_w, client_h = self._viewport_client()
        band = self._menu_bar_height()
        views = getattr(self, "view_windows", {}) or {}
        names = [name for name in studio_layout.PREVIEW_ORDER if views.get(name)]

        # Horizontal budget: the workspace window and the dock child window
        # each inset their content by WINDOW_PAD, and the former by
        # WINDOW_PAD_X more; leaving that out clipped the fourth panel's right
        # edge when all four feeds were checked.
        available_w = max(
            320,
            client_w
            - 2 * studio_layout.WINDOW_PAD
            - 2 * studio_layout.WINDOW_PAD_X,
        )
        available_h = max(1, client_h - band)
        # The dock must never eat the 3D canvas: reserve a usable body first,
        # then hand the remainder to the dock.  Below a readable minimum the
        # strip is hidden rather than squashed into an unusable sliver.
        reserve = self._vertical_budget() + _MIN_SCENE_BODY_H
        max_dock_h = max(0, available_h - reserve)
        header_h = studio_ui.DOCK_HEADER_H
        # Measured, not assumed: the HUD's line count is a property of the
        # live text, and a stale constant clipped its bottom row.
        panel_chrome = self._measure_dock_panel_chrome()
        self._dock_panel_chrome_used = panel_chrome
        panel_w = image_w = image_h = dock_h = 0
        if names:
            budget = min(_MAX_PREVIEW_DOCK_H, max_dock_h)
            override = getattr(self, "_dock_height_override", None)
            if override is not None and max_dock_h >= _MIN_PREVIEW_DOCK_H:
                # A dragged separator is a *desired* total dock height: clamp
                # it to what this client can spare, then fit the columns into
                # the resulting picture budget.
                budget = studio_layout.clamp_dock_height(
                    override, max_dock_h, _MIN_PREVIEW_DOCK_H
                )
            panel_w, image_w, image_h, dock_h = studio_layout.multiview_dock_geometry(
                available_w,
                len(names),
                max_h=budget,
                header_h=header_h,
                panel_chrome_h=panel_chrome,
            )
            if dock_h < _MIN_PREVIEW_DOCK_H:
                panel_w = image_w = image_h = dock_h = 0

        # The primary feed is the most recently opened one while it is still
        # open: focus/diagnostics read it, and it falls back to the first open
        # feed so a closed favourite never leaves the dock without an anchor.
        current = getattr(self, "_preview_tab", None)
        active = current if current in names else (names[0] if names else None)
        self._preview_tab = active

        was_open = int(getattr(self, "_preview_dock_h", 0) or 0) > 0
        self._preview_dock_h = dock_h
        self._preview_cell_w = image_w
        self._preview_image_w = image_w
        self._preview_image_h = image_h
        self._preview_panel_w = panel_w
        if was_open and not names:
            # The last feed was just unchecked and the dock collapsed.  Point
            # at the permanent toolbar entry so the operator does not have to
            # hunt through the 视图 menu / tab to get the strip back.
            self._status_hint = "传感器预览已全部收起 · 顶部「▽ 预览」可重新打开"
        tabs_shown = getattr(self, "view_tabs_shown", None)
        if tabs_shown is None:  # bare test doubles skip __init__
            tabs_shown = self.view_tabs_shown = {}
        self._arrangement = studio_layout.Arrangement(
            "dock", client_w, client_h - band, {}, band
        )

        configure = getattr(self.dpg, "configure_item", None)
        set_value = getattr(self.dpg, "set_value", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if configure is not None:
            try:
                configure("preview_dock", height=dock_h, show=bool(dock_h))
            except Exception:  # pragma: no cover - depends on DPG build
                try:
                    configure("preview_dock", height=dock_h)
                except Exception:
                    pass
        if set_value is not None:
            for name in studio_state.VIEW_NAMES:
                shown = name in names
                for tag in (
                    f"view_toggle_{name}",
                    f"chk_{name}",
                    f"menu_view_{name}",
                    f"pick_view_{name}",
                ):
                    if exists is not None and not exists(tag):
                        continue
                    try:
                        set_value(tag, bool(shown))
                    except Exception:  # pragma: no cover - depends on DPG build
                        pass
            if exists is None or exists("preview_dock_summary"):
                try:
                    set_value(
                        "preview_dock_summary",
                        f"{len(names)}/4 路" if names else "未开启",
                    )
                except Exception:  # pragma: no cover
                    pass
        if configure is not None:
            panel_h = max(60, image_h + panel_chrome)
            for name in studio_state.VIEW_NAMES:
                shown = name in names
                if tabs_shown.get(name) != shown:
                    tabs_shown[name] = shown
                    try:
                        configure(f"view_panel_{name}", show=bool(shown))
                    except Exception:  # pragma: no cover - depends on DPG build
                        pass
                if not shown:
                    continue
                try:
                    configure(
                        f"view_panel_{name}",
                        width=max(120, panel_w),
                        height=panel_h,
                    )
                    configure(f"img_{name}", width=image_w, height=image_h)
                    # Cap the wrap: the HUD is one long caption, and on a
                    # wide (1-2 feed) column an uncapped wrap packed it past
                    # the panel's two-line height budget.
                    configure(
                        f"hud_{name}",
                        wrap=min(360, max(120, panel_w - 24)),
                    )
                    # Centre the picture inside its own column instead of
                    # leaving all the slack on its right.
                    configure(
                        f"imgpad_{name}",
                        width=max(0, (panel_w - image_w) // 2),
                    )
                    self._sync_preview_lamp(name)
                except Exception:  # pragma: no cover - depends on DPG build
                    pass

        # Fallback rect for every open feed: dock top + header band + that
        # feed's own toolbar row.  Only used when DPG cannot report the live
        # widget rect.
        geo = getattr(self, "_geo", None)
        body_h = int(geo.body_h) if geo is not None else 0
        dock_top = band + studio_layout.WINDOW_PAD + body_h + 10
        origins: Dict[str, Tuple[float, float]] = {}
        if dock_h and names:
            toolbar_h = 34
            for index, name in enumerate(names):
                panel_left = (
                    studio_layout.WINDOW_PAD
                    + index * (panel_w + studio_layout.GAP)
                )
                centre = panel_left + max(0.0, (panel_w - image_w) / 2.0)
                origins[name] = (
                    float(centre),
                    float(dock_top + header_h + toolbar_h),
                )
        self._preview_origins = origins

    # ------------------------------------------------------------------
    # 2D viewport overlays: selection brackets + navigation cube
    # ------------------------------------------------------------------
    def _paint_region(self, rgb: np.ndarray, box: Tuple[float, float, float, float], painter: Callable[..., None]) -> np.ndarray:
        """Composites a painter onto one rectangle of the frame.

        Same trick as the gizmo overlay: building a full-size RGBA layer costs
        ~9 ms on a 1440x900 canvas, while the decorations touch a few thousand
        pixels.  ``painter`` receives ``(draw, origin_x, origin_y)`` and must
        convert absolute coordinates with the origin it is given.
        """
        height, width = rgb.shape[:2]
        x0, y0, w, h = studio_ui.clamp_region(box[0], box[1], box[2], box[3], width, height)
        if w <= 0 or h <= 0:
            return rgb
        try:
            from PIL import Image, ImageDraw
        except Exception:  # pragma: no cover - PIL ships with the GUI stack
            return rgb
        crop = np.ascontiguousarray(rgb[y0 : y0 + h, x0 : x0 + w])
        base = Image.fromarray(crop).convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        try:
            painter(draw, x0, y0)
        except Exception:  # pragma: no cover - a decoration must never abort
            return rgb
        blended = Image.alpha_composite(base, overlay).convert("RGB")
        rgb[y0 : y0 + h, x0 : x0 + w] = np.asarray(blended, dtype=np.uint8)
        return rgb

    def _compose_overlays(self, rgb: np.ndarray) -> np.ndarray:
        """Selection brackets (only when settled) and the navigation cube."""
        if not rgb.flags.writeable:
            # The overlay painters blend into the canvas in place.  Both frame
            # producers (GPU read-back, CPU wireframe) hand over writable
            # buffers; this guard keeps a read-only frame from aborting the
            # paint loop -- it used to raise ValueError from ``_paint_region``
            # on every tick of the wireframe fallback (PIL's ``np.asarray`` is
            # read-only).
            rgb = np.array(rgb, copy=True)
        if float(getattr(self, "_canvas_scale", 1.0)) >= 0.999:
            # During the interactive tier the picture is transient and the
            # brackets would cost a few ms on every orbit frame for no benefit.
            rgb = self._compose_selection(rgb)
        return self._compose_cube(rgb)

    def _selected_layer(self) -> Tuple[str, List[str]]:
        """``(layer, prop names)`` for the current tree selection."""
        state = getattr(self, "state", None)
        if state is None:  # bare test double: no selection model at all
            return "", []
        node = str(getattr(state, "selected", "") or "")
        layer = next(
            (item[2] for item in studio_state.SCENE_TREE if item[0] == node), ""
        )
        boxes = getattr(self, "_prop_boxes", None) or {}
        names = [name for name in boxes if layer and _layer_group(name) == layer]
        return layer, names

    def _compose_selection(self, rgb: np.ndarray) -> np.ndarray:
        """Draws corner brackets around the selected object's screen bounds.

        Open3D's ``MaterialRecord`` has no outline pass, and faking one with a
        second, scaled mesh means a second shader and a second read-back.  A
        corner-bracket box is the CAD convention for "this is selected": it is
        unambiguous, costs one small composite, and cannot touch the picture
        underneath.
        """
        layer, names = self._selected_layer()
        if not names:
            return rgb
        boxes = getattr(self, "_prop_boxes", None) or {}
        camera = self._gizmo_camera()
        lows = np.array([boxes[name][0] for name in names], dtype=float)
        highs = np.array([boxes[name][1] for name in names], dtype=float)
        low = lows.min(axis=0)
        high = highs.max(axis=0)
        # Eight corners of the AABB; the projected hull is what the box is.
        corners = np.array(
            [
                [x, y, z]
                for x in (low[0], high[0])
                for y in (low[1], high[1])
                for z in (low[2], high[2])
            ],
            dtype=float,
        )
        pixels, visible = camera.project(corners)
        if not bool(np.all(visible)):
            return rgb
        xs = pixels[:, 0]
        ys = pixels[:, 1]
        left, right = float(xs.min()), float(xs.max())
        top, bottom = float(ys.min()), float(ys.max())
        if right - left < 6.0 or bottom - top < 6.0:
            return rgb
        colour = studio_ui.PALETTE["select"]
        arm = float(min(26.0, 0.22 * min(right - left, bottom - top)))
        label = ""

        def paint(draw: Any, ox: int, oy: int) -> None:
            for cx, cy, dx, dy in (
                (left, top, 1, 1),
                (right, top, -1, 1),
                (left, bottom, 1, -1),
                (right, bottom, -1, -1),
            ):
                x = cx - ox
                y = cy - oy
                draw.line([(x, y), (x + dx * arm, y)], fill=(*colour, 235), width=2)
                draw.line([(x, y), (x, y + dy * arm)], fill=(*colour, 235), width=2)
            if label:
                draw.text((left - ox + 4, top - oy - 18), label, fill=(*colour, 255))

        pad = int(arm + 6)
        return self._paint_region(
            rgb,
            (left - pad, top - pad, (right - left) + 2 * pad, (bottom - top) + 2 * pad),
            paint,
        )

    def _visible_top(self) -> int:
        """First visible render row: the uv window crops the top of the texture.

        The 3D widget is drawn cover-fit, so on a canvas that is not exactly
        16:10 the top and bottom of the 1440x900 render never reach the screen.
        Anything painted in 2D (cube, selection brackets) must live *inside*
        that band or it is painted into the hidden margin.
        """
        geo = getattr(self, "_geo", None)
        uv = geo.uv if geo is not None else (0.0, 0.0, 1.0, 1.0)
        return int(round(float(uv[1]) * _SCENE_H))

    def _compose_cube(self, rgb: np.ndarray) -> np.ndarray:
        """Small, wordless navigation cube in the canvas' top-right corner.

        A cross of five flat faces is still the hit target (see
        :func:`studio_ui.cube_zones`), but the label is now geometry: a rhombus
        for 顶/底, a wedge for 左/右 and a square for 前.  The old five CJK
        glyphs at 118 px were the loudest thing in the corner of the render and
        their sizes did not match; at 84 px the faces read as a control, not as
        a paragraph.  The active face carries the only teal fill.
        """
        height, width = rgb.shape[:2]
        zones = studio_ui.cube_zones(
            width, height - self._visible_top(), top_edge=self._visible_top()
        )
        if not zones:
            return rgb
        xs = [box[0] for box in zones.values()] + [box[0] + box[2] for box in zones.values()]
        ys = [box[1] for box in zones.values()] + [box[1] + box[3] for box in zones.values()]
        left, top = min(xs) - 5, min(ys) - 5
        region = (left, top, (max(xs) - left) + 5, (max(ys) - top) + 5)
        palette = studio_ui.PALETTE

        def paint(draw: Any, ox: int, oy: int) -> None:
            draw.rounded_rectangle(
                [left - ox, top - oy, left - ox + region[2], top - oy + region[3]],
                radius=9,
                fill=(*palette["bg_panel"], 190),
                outline=(*palette["border"], 235),
                width=1,
            )
            for face, _glyph, _preset in studio_ui.CUBE_FACES:
                zx, zy, zw, zh = zones[face]
                x0, y0 = zx - ox + 2, zy - oy + 2
                x1, y1 = zx - ox + zw - 3, zy - oy + zh - 3
                centre = face == "front"
                draw.rectangle(
                    [x0, y0, x1, y1],
                    fill=(*palette["accent_soft"], 235) if centre else (*palette["bg_panel_alt"], 215),
                    outline=(*palette["border_strong"], 255),
                    width=1,
                )
                cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                r = min(x1 - x0, y1 - y0) * 0.22
                ink = (*palette["text"], 255)
                stroke = palette["accent"] if centre else palette["text_dim"]
                if face in ("top", "bottom"):
                    sign = 1.0 if face == "top" else -1.0
                    draw.polygon(
                        [(cx, cy - r * sign), (cx + r, cy), (cx, cy + r * sign), (cx - r, cy)],
                        outline=(*stroke, 255),
                    )
                elif face in ("left", "right"):
                    direction = -1.0 if face == "left" else 1.0
                    draw.line(
                        [(cx - direction * r, cy - r), (cx + direction * r, cy),
                         (cx - direction * r, cy + r)],
                        fill=ink,
                        width=2,
                    )
                else:
                    draw.rectangle(
                        [cx - r, cy - r, cx + r, cy + r],
                        outline=(*stroke, 255),
                        width=2,
                    )

        return self._paint_region(rgb, region, paint)

    def _overlay_font(self, size: int) -> Any:
        """A CJK-capable PIL font for the 2D overlays (``None`` if unavailable)."""
        cache = getattr(self, "_overlay_font_cache", None)
        if cache is None:
            cache = self._overlay_font_cache = {}
        key = int(size)
        if key in cache:
            return cache[key]
        font = None
        path = _resolve_cjk_font()
        if path:
            try:
                from PIL import ImageFont

                font = ImageFont.truetype(path, key)
            except Exception:  # pragma: no cover - depends on host fonts
                font = None
        cache[key] = font
        return font

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _current_frames(self, payload: Optional[Mapping[str, Any]] = None) -> List[Any]:
        """Frames of the pose currently shown on the canvas.

        With a URDF loaded the teaching model always owns the displayed arm:
        its link meshes are tessellated in the standard URDF joint order
        (``RobotKinematics.link_frames``), so returning a frozen timeline
        frame here (the kernel's ``R(q) @ T_origin`` chain) posed one set of
        meshes with the other convention -- the joints visibly came apart and
        the scanner, previews and pose score all evaluated a different arm
        than the one on screen.  The timeline frame only supplies the pose
        when no URDF kinematics is available.
        """
        kin = getattr(self, "_robot_kin", None)
        if kin is not None and len(self.state.joint_angles) == kin.dof:
            return [frame.tolist() for frame in kin.link_frames(self.state.joint_angles)]
        frame = getattr(self, "_timeline_frame", None)
        if isinstance(frame, Mapping):
            frames = frame.get("link_frames") or []
            if isinstance(frames, Sequence) and frames:
                return [list(item) for item in frames]
        source = payload or self.payload
        frames = source.get("station_link_frames") or []
        index = self.state.station_index
        if 0 <= index < len(frames):
            return list(frames[index])
        return list(source.get("link_frames") or [])

    def _display_trajectory_payload(
        self, trajectory_payload: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        """Trajectory poses re-projected into the frame the canvas displays.

        Waypoint ``sensor_pose`` blocks in the payload were serialised by the
        kernel chain (``R(q) @ T_origin``), while a loaded URDF is drawn from
        ``RobotKinematics.link_frames`` (standard URDF joint order).  The two
        chains disagree on J3/J4, so drawing the kernel poses next to the URDF
        arm put the station axes and the path hundreds of millimetres away
        from the scanner -- right through the links, which reads as a planned
        collision the planner never reported.  Re-run forward kinematics for
        each waypoint's ``q_rad`` on the displayed model and compose
        ``flange_to_sensor`` so path, station axes, scanner prop and previews
        all share one sensor frame.  The payload itself is never modified.
        """
        kin = getattr(self, "_robot_kin", None)
        if kin is None or len(self.state.joint_angles) != kin.dof:
            return trajectory_payload
        waypoints = trajectory_payload.get("waypoints") or []
        if not isinstance(waypoints, Sequence) or not waypoints:
            return trajectory_payload
        stations = self.payload.get("station_joint_angles") or []
        flange_to_sensor = self._flange_to_sensor_matrix()
        remapped: List[Any] = []
        changed = False
        for index, waypoint in enumerate(waypoints):
            if not isinstance(waypoint, Mapping):
                remapped.append(waypoint)
                continue
            q_values = waypoint.get("q_rad")
            if not isinstance(q_values, Sequence) or len(q_values) != kin.dof:
                q_values = (
                    stations[index]
                    if index < len(stations)
                    and isinstance(stations[index], Sequence)
                    and len(stations[index]) == kin.dof
                    else None
                )
            if q_values is None:
                remapped.append(waypoint)
                continue
            try:
                joints = np.asarray([float(value) for value in q_values], dtype=float)
                sensor = (
                    np.asarray(kin.link_frames(joints)[-1], dtype=float)
                    @ flange_to_sensor
                )
                quaternion = sensor_views._matrix_to_quaternion(sensor[:3, :3])
            except Exception:  # pragma: no cover - malformed waypoint pose
                remapped.append(waypoint)
                continue
            pose = dict(waypoint.get("sensor_pose") or {})
            pose["position_mm"] = [float(value) for value in sensor[:3, 3]]
            orientation = dict(pose.get("orientation") or {})
            orientation.update(
                {
                    "qw": float(quaternion[0]),
                    "qx": float(quaternion[1]),
                    "qy": float(quaternion[2]),
                    "qz": float(quaternion[3]),
                }
            )
            pose["orientation"] = orientation
            copy = dict(waypoint)
            copy["sensor_pose"] = pose
            remapped.append(copy)
            changed = True
        if not changed:
            return trajectory_payload
        result = dict(trajectory_payload)
        result["waypoints"] = remapped
        return result

    def _using_urdf_kinematics(self) -> bool:
        """True when ``_current_frames`` derives from the URDF teaching model.

        The two frame sources disagree about the last frame: the URDF FK ends
        at the flange (``tool0``) while the frozen payload's ``link_frames``
        come from the kernel chain and already carry the ``flange_to_sensor``
        tool transform.  The sensor-frame helper below needs to know which
        convention it is composing.
        """
        kin = getattr(self, "_robot_kin", None)
        return kin is not None and len(self.state.joint_angles) == kin.dof

    def _flange_to_sensor_matrix(self) -> np.ndarray:
        """4x4 flange→sensor transform from the payload (identity fallback)."""
        data = self.payload.get("flange_to_sensor") or {}
        matrix = np.eye(4, dtype=float)
        translation = data.get("translation_mm") or [0.0, 0.0, 0.0]
        quaternion = data.get("quaternion_wxyz") or [1.0, 0.0, 0.0, 0.0]
        try:
            matrix[:3, :3] = sensor_views.quaternion_to_matrix(quaternion)
            matrix[:3, 3] = [float(value) for value in translation[:3]]
        except (TypeError, ValueError, IndexError):  # malformed payload block
            return np.eye(4, dtype=float)
        return matrix

    def _sensor_frame(self) -> Optional[np.ndarray]:
        """World frame of the sensor the planner measures in, or ``None``.

        This is the frame the kernel's ``is_measurable`` evaluates against and
        the one the measurement-volume lines, the scanner previews and the
        coverage overlay must all share.  The URDF path ends at the flange, so
        ``flange_to_sensor`` is composed here; the payload path already carries
        it on the last link frame.
        """
        try:
            frames = self._current_frames()
        except Exception:  # pragma: no cover - partially built workspace
            return None
        if not frames:
            return None
        matrix = np.asarray(frames[-1], dtype=float)
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            return None
        if self._using_urdf_kinematics():
            matrix = matrix @ self._flange_to_sensor_matrix()
        return matrix

    # ------------------------------------------------------------------
    # Tool-frame gizmo: grab the scanner frame, follow it with IK
    # ------------------------------------------------------------------
    def _gizmo_camera(self) -> tool_gizmo.GizmoCamera:
        """The pinhole camera the offscreen renderer was actually given.

        Rebuilt from ``_yaw``/``_pitch``/``_distance`` exactly like
        :meth:`_set_scene_camera` rather than read back from Open3D: the
        renderer's own matrices are in the OpenGL clip convention, which is not
        the millimetre space the tool frame lives in.
        """
        direction = _scene_view_direction(self._yaw, self._pitch)
        eye = self._center + self._distance * direction
        up = _scene_camera_up(self._yaw, self._pitch)
        return tool_gizmo.GizmoCamera.from_eye(
            eye, self._center, up, _SCENE_FOV_DEG, _SCENE_W, _SCENE_H
        )

    def _canvas_pixel(self, x: float, y: float) -> Optional[Tuple[float, float]]:
        """Viewport point -> render pixel, or ``None`` when outside the canvas.

        The widget rectangle comes from DearPyGui (the hint text above the image
        changes height with the font size, so it cannot be assumed); the uv
        window comes from the live layout, which is what the image is actually
        drawn with.
        """
        rect = self._scene_widget_rect()
        if rect is None:
            return None
        origin = (rect[0], rect[1])
        size = (rect[2], rect[3])
        geo = getattr(self, "_geo", None)
        uv = geo.uv if geo is not None else (0.0, 0.0, 1.0, 1.0)
        pixel = _pixel_from_rect(
            (x, y), (origin[0], origin[1]), (size[0], size[1]), uv,
            (_SCENE_W, _SCENE_H),
        )
        if os.environ.get("INSPECT_STUDIO_SCENE_DEBUG", "").strip():
            # The one thing that cannot be derived from geometry is whether
            # DearPyGui reports the image rect in viewport or parent
            # coordinates; printing it next to the hit pixel makes a wrong
            # canvas mapping visible in one run instead of "the gizmo does not
            # grab". Capped at five lines: a drag would otherwise flood the log.
            count = getattr(self, "_canvas_probe_count", 0)
            if count < 5:
                self._canvas_probe_count = count + 1
                print(
                    f"[gizmo] cursor=({x:.0f},{y:.0f}) rect=({origin[0]:.0f},"
                    f"{origin[1]:.0f})+{size[0]:.0f}x{size[1]:.0f} uv={uv} "
                    f"pixel={'outside' if pixel is None else f'({pixel[0]:.0f},{pixel[1]:.0f})'}",
                    file=sys.stderr,
                )
        return pixel

    def _gizmo_frame(self) -> Optional[np.ndarray]:
        """Frame the gizmo is rooted on, or ``None`` when it must not show.

        Scanner keeps the IK-backed tool frame. Tracker and workpiece are
        rooted on their pivot (the tripod head joint for the Tracker), because
        rotating a pan/tilt head about the camera midpoint would drive the
        legs through the floor. In ``world`` mode only the origin is kept; the
        handle axes stay aligned with the cell.
        """
        target = getattr(self.state, "gizmo_target", "scanner")
        frame_mode = getattr(self.state, "gizmo_frame", "local")
        if target == "scanner":
            if not self.state.layers.get("scanner", True):
                return None
            frame = self._sensor_frame()
            if frame is None or not np.all(np.isfinite(frame)):
                return None
            if frame_mode == "world":
                return tool_gizmo.compose(frame[:3, 3], np.eye(3, dtype=float))
            return frame
        layer = "tracker" if target == "tracker" else "workpiece"
        if not self.state.layers.get(layer, True):
            return None
        if target == "tracker" and not self._tracker_cameras():
            return None
        frame = tool_gizmo.object_gizmo_frame(
            self._object_pose(target),
            self._object_pivot(target),
            self._object_base_rotation(target),
            frame_mode,
        )
        return frame if np.all(np.isfinite(frame)) else None

    def _gizmo_handles(self) -> List[tool_gizmo.Handle]:
        frame = self._gizmo_frame()
        if frame is None:
            return []
        return tool_gizmo.build_handles(frame, self.state.gizmo_mode)

    def _compose_gizmo(
        self,
        rgb: np.ndarray,
        frame: Optional[np.ndarray] = None,
        camera: Optional[Any] = None,
    ) -> np.ndarray:
        """Draws the frame axes and the manipulator onto the rendered frame.

        Composited *after* ``_safe_render`` so the last-good fallback frame
        never accumulates handles; :func:`draw_handles` returns a new array for
        exactly this reason.  ``frame`` / ``camera`` may be the ones cached
        from the last complete read-back: on a damaged paint the canvas shows
        an older picture, and projecting a *newer* pose onto it would make the
        gizmo run ahead of the arm.  The current visibility rules still apply
        first, so hiding the scanner layer hides a cached gizmo too.
        """
        if self._gizmo_frame() is None:
            return rgb
        if frame is None:
            frame = self._gizmo_frame()
        if camera is None:
            camera = self._gizmo_camera()
        origin = frame[:3, 3]
        active = None
        drag = getattr(self, "_gizmo_drag", None)
        if drag is not None:
            active = int(drag.get("axis", 0))
        if not getattr(self.state, "gizmo_enabled", True):
            # Handles off: the bare triad carries the labels, since it is the
            # only thing on screen.
            return tool_gizmo.draw_handles(
                rgb, camera, tool_gizmo.build_axes(frame), origin, labels=True
            )
        # Handles on: label the arrows, not the triad. Two triads of letters on
        # the same axes read as a rendering bug ("X X"), and the arrows are what
        # the operator grabs.
        rgb = tool_gizmo.draw_handles(
            rgb, camera, tool_gizmo.build_axes(frame), origin, labels=False
        )
        return tool_gizmo.draw_handles(
            rgb, camera, tool_gizmo.build_handles(frame, self.state.gizmo_mode),
            origin, active_axis=active, labels=True,
        )

    def _gizmo_drag_begin(self, pixel: Sequence[float]) -> bool:
        """Starts a gizmo drag if a handle is under the cursor.

        Returns ``False`` when the click missed every handle, which lets the
        caller fall through to the ordinary orbit drag.  The grabbed axis, the
        frozen start frame and the start pixel are all captured here: every
        later step solves against *these*, so a dropped frame cannot
        accumulate into a drift.
        """
        if not getattr(self.state, "gizmo_enabled", True):
            return False
        frame = self._gizmo_frame()
        if frame is None:
            return False
        camera = self._gizmo_camera()
        hit = tool_gizmo.pick(self._gizmo_handles(), camera, pixel)
        if hit is None:
            return False
        target = getattr(self.state, "gizmo_target", "scanner")
        drag = {
            "mode": hit.mode,
            "axis": int(hit.axis),
            "target": target,
            "frame": np.asarray(frame, dtype=float).copy(),
            "pixel": (float(pixel[0]), float(pixel[1])),
        }
        if target == "scanner":
            # In world mode the displayed frame is axis-aligned; keep the real
            # sensor frame so the step can be folded back before the IK solve.
            drag["sensor_frame"] = np.asarray(self._sensor_frame(), dtype=float).copy()
        else:
            pose = self._object_pose(target)
            drag["pose"] = {key: list(values) for key, values in pose.items()}
        self._gizmo_drag = drag
        self._status_hint = (
            f"Gizmo · {'平移' if hit.mode == 'translate' else '旋转'} "
            f"{tool_gizmo.AXIS_LABELS[hit.axis]} 轴"
        )
        return True

    def _gizmo_drag_step(self, pixel: Sequence[float]) -> None:
        """Applies one drag step: solve the new frame, then follow it with IK."""
        drag = getattr(self, "_gizmo_drag", None)
        if not drag:
            return
        last = drag.get("pixel_last")
        if last is not None and abs(pixel[0] - last[0]) < 1.0 and abs(pixel[1] - last[1]) < 1.0:
            # DPG delivers drags faster than the eye; a sub-pixel move costs a
            # 3-13 ms IK solve and changes nothing on screen.
            return
        drag["pixel_last"] = (float(pixel[0]), float(pixel[1]))
        target = tool_gizmo.drag_transform(
            str(drag["mode"]),
            int(drag["axis"]),
            drag["frame"],
            self._gizmo_camera(),
            drag["pixel"],
            pixel,
        )
        if target is None:
            # Axis nearly parallel to the view ray (or the ring plane behind
            # the camera): keep the pose instead of applying a garbage step.
            self._status_hint = "Gizmo · 该视角下此轴不可解（视角与轴接近平行）"
            return
        mode = str(drag["mode"])
        if drag.get("target", "scanner") == "scanner":
            if getattr(self.state, "gizmo_frame", "local") == "world":
                # The solve used world axes; re-compose the sensor orientation
                # before handing the target to IK.
                sensor = np.asarray(drag.get("sensor_frame"), dtype=float).reshape(4, 4)
                target = tool_gizmo.compose(
                    target[:3, 3], target[:3, :3] @ sensor[:3, :3]
                )
            self._follow_tool_frame(target, mode)
            return
        pose = tool_gizmo.pose_from_gizmo_delta(
            drag.get("pose") or self._object_pose(str(drag.get("target"))),
            drag["frame"], target, mode,
        )
        name = str(drag.get("target"))
        self._apply({"kind": "object_pose", "name": name, "value": pose})
        self._status_hint = (
            f"{'Tracker' if name == 'tracker' else '被测物'} · "
            f"{[round(value, 1) for value in pose['position_mm']]} mm · "
            f"{[round(value, 1) for value in pose['rpy_deg']]}°"
        )

    def _follow_tool_frame(self, target_sensor: np.ndarray, mode: str) -> None:
        """IK 反算: makes the arm reach ``target_sensor`` at the wrist.

        The gizmo works in the *sensor* frame because that is the frame the
        operator is looking at; the URDF chain ends at the flange, so the
        frozen ``flange_to_sensor`` offset is removed before the solve and the
        target is expressed as a flange pose.

        Translation and rotation deliberately use different objectives.  This
        demo arm has a rank-deficient wrist (see the T24 notes): when the
        orientation is held exactly, the wrist centre can no longer travel
        freely, and vice versa.  A translate drag therefore optimises position
        and lets the orientation stay where the wrist naturally puts it, while
        a rotate drag optimises orientation and reports the position drift
        instead of hiding it.
        """
        kin = getattr(self, "_robot_kin", None)
        if kin is None or len(self.state.joint_angles) != kin.dof:
            self._status_hint = "Gizmo · 需先加载 URDF 才能反算机械臂位姿"
            return
        target_flange = np.asarray(target_sensor, dtype=float) @ np.linalg.inv(
            self._flange_to_sensor_matrix()
        )
        # The controlled point is the sensor origin, not the flange: it sits
        # 120 mm out, so holding the flange still lets an 8 degree wrist drift
        # move the point under the cursor by 16 mm. ``target_sensor`` already
        # *is* that point, and the offset (in flange coordinates) is what makes
        # ``follow_pose`` measure its error there.
        offset = np.asarray(
            (self.payload.get("flange_to_sensor") or {}).get("translation_mm")
            or (0.0, 0.0, 0.0),
            dtype=float,
        ).reshape(3)
        position = np.asarray(target_sensor, dtype=float)[:3, 3]
        rpy = robot_kinematics.rpy_from_rotation(target_flange[:3, :3])
        if mode == "rotate":
            options: Dict[str, Any] = {
                # Small but non-zero: hold the tool point within a fraction of a
                # millimetre while the wrist tilts as far as it can. Measured on
                # the demo arm, 0.0 drifts up to 230 mm (the solver is free to
                # translate), 0.05 holds 0.04-0.2 mm with the same orientation
                # result.
                "position_weight": 0.05,
                "rotation_tolerance_rad": 0.005,
                "convergence": "rotation",
                # A 0.12 rad step cap crawled along the near-singular manifold
                # and still sat at 5 degrees after 24 iterations. 0.25 rad
                # reaches the same pose in the same budget and lands at 1.0
                # degree (3.8 on the worst axis), 13 ms per solve.
                "max_step_rad": 0.25,
                "damping": 0.01,
                "max_iterations": 24,
                "tool_offset_mm": offset,
            }
        else:
            options = {
                "position_weight": 1.0,
                "position_tolerance_mm": 0.5,
                # Stop on the term this drag promises. Asking for both made
                # every translate step run the full budget because the ignored
                # orientation error never came under tolerance (22 ms/frame).
                "convergence": "position",
                "max_iterations": 24,
                "tool_offset_mm": offset,
            }
        result = kin.follow_pose(position, rpy, self.state.joint_angles, **options)
        # The acceptance test follows the objective this drag optimises, not a
        # single flag: a translate drag promises millimetres of position and
        # tolerates the wrist settling a degree or two, and a rotate drag is the
        # other way round. Gating both halves on one composite flag would make
        # the gizmo stick on this rank-deficient wrist even when the half the
        # operator is dragging came out exact.
        if mode == "rotate":
            accepted = math.degrees(result.rotation_error_rad) <= 5.0
        else:
            accepted = result.position_error_mm <= 2.0
        if not accepted:
            # Keeping the previous pose is the honest outcome: the alternative
            # is a half-solved arm that visually snaps somewhere the operator
            # did not ask for.
            self.state.ik_status = (
                f"Gizmo {mode} · 不可达 "
                f"(残差 {math.degrees(result.rotation_error_rad):.1f}° / "
                f"{result.position_error_mm:.1f} mm)"
            )
            self._refresh_labels()
            return
        label = "平移" if mode == "translate" else "旋转"
        # Written before the action so the single ``_refresh_labels`` inside
        # ``_apply`` already shows the solve report.
        self.state.ik_status = (
            f"Gizmo {label} · {result.iterations} 次迭代 · "
            f"姿态残差 {math.degrees(result.rotation_error_rad):.2f}° · "
            f"位置偏差 {result.position_error_mm:.1f} mm"
        )
        self._apply(
            {"kind": "joint_vector", "value": list(result.q), "mode": "gizmo"}
        )

    def _raw_surface(self) -> Tuple[List[Any], List[Any]]:
        """The workpiece source geometry, *before* the turntable rotation.

        Kept separate from :meth:`_scan_surface` because the pivot itself is
        computed from the un-rotated part -- rotating around a pivot derived
        from the rotated part would feed back on itself.
        """
        geometry = getattr(self, "_imported_geometry", None)
        if geometry is not None:
            return geometry["vertices"], geometry["triangles"]
        workpiece = (self.payload.get("scene_dataset") or {}).get("workpiece") or {}
        return (
            list(workpiece.get("vertices") or []),
            list(workpiece.get("triangles") or []),
        )

    def _turntable_pivot(self) -> Tuple[float, float]:
        """``(x, y)`` the workpiece turntable rotates about (on the floor)."""
        vertices, _triangles = self._raw_surface()
        points = np.asarray(vertices, dtype=float).reshape(-1, 3)
        if len(points):
            return float(np.mean(points[:, 0])), float(np.mean(points[:, 1]))
        return float(_CENTER[0]), float(_CENTER[1])

    def _turntable_transform(self) -> np.ndarray:
        """4x4 world rotation of the workpiece around the turntable axis."""
        state = getattr(self, "state", None)
        if state is None or not getattr(state, "turntable_enabled", False):
            return np.eye(4, dtype=float)
        angle = math.radians(float(getattr(state, "turntable_angle_deg", 0.0)))
        if abs(angle) < 1e-9:
            return np.eye(4, dtype=float)
        px, py = self._turntable_pivot()
        cosine, sine = math.cos(angle), math.sin(angle)
        matrix = np.eye(4, dtype=float)
        matrix[:3, :3] = np.array(
            [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
            dtype=float,
        )
        matrix[:3, 3] = np.array(
            [px - cosine * px + sine * py, py - sine * px - cosine * py, 0.0],
            dtype=float,
        )
        return matrix

    def _object_pose(self, name: str) -> Dict[str, List[float]]:
        """Fixture pose delta for ``name`` (GUI-side, never planned)."""
        state = getattr(self, "state", None)
        if name == "tracker":
            return getattr(state, "tracker_pose", {"position_mm": [0.0] * 3, "rpy_deg": [0.0] * 3})
        return getattr(state, "workpiece_pose", {"position_mm": [0.0] * 3, "rpy_deg": [0.0] * 3})

    def _tracker_cameras(self) -> List[Dict[str, Any]]:
        """Configured stereo cameras; pose deltas are applied separately."""
        payload = getattr(self, "payload", None) or {}
        dataset = (payload.get("scene_dataset") or {})
        return [dict(camera) for camera in (dataset.get("cameras") or [])]

    def _object_pivot(self, name: str) -> np.ndarray:
        """World pivot a fixture rotates about.

        Tracker: the tripod head joint (see ``scene_props.tracker_pivot``).
        Workpiece: the centre of its *raw* bounds, so changing the part pose
        cannot move the pivot it rotates around.
        """
        if name == "tracker":
            return scene_props.tracker_pivot(self._tracker_cameras())
        vertices, _triangles = self._raw_surface()
        points = np.asarray(vertices, dtype=float).reshape(-1, 3)
        if len(points):
            low, high = points.min(axis=0), points.max(axis=0)
            return (low + high) * 0.5
        return np.asarray(_CENTER, dtype=float).reshape(3)

    def _object_base_rotation(self, name: str) -> np.ndarray:
        """Body rotation of the unadjusted fixture (identity for the part)."""
        if name == "tracker":
            return np.asarray(scene_props.tracker_base_frame(self._tracker_cameras())[:3, :3], dtype=float)
        # The turntable is part of the part's current orientation, so a local
        # handle follows it as well as the operator's delta.
        return np.asarray(self._turntable_transform()[:3, :3], dtype=float)

    def _object_transform(self, name: str) -> np.ndarray:
        """World rigid delta of a fixture's current pose."""
        return tool_gizmo.object_pose_matrix(
            self._object_pose(name), self._object_pivot(name)
        )

    def _workpiece_transform(self) -> np.ndarray:
        """Turntable rotation followed by the operator's part pose delta."""
        return self._object_transform("workpiece") @ self._turntable_transform()

    def _rotate_surface_points(self, vertices: Any) -> List[List[float]]:
        """Applies the turntable + workpiece pose to raw world-space vertices."""
        transform = self._workpiece_transform()
        if np.allclose(transform, np.eye(4), atol=1e-12):
            return np.asarray(vertices, dtype=float).reshape(-1, 3).tolist()
        points = np.asarray(vertices, dtype=float).reshape(-1, 3)
        rotated = points @ transform[:3, :3].T + transform[:3, 3]
        return rotated.tolist()

    def _on_reset_view(self) -> None:
        # A pan moves the orbit target, not just the angles; F8 must bring the
        # whole view home (the last deliberate focus/part fit is "home").
        self._center = np.asarray(
            getattr(self, "_center_home", _CENTER), dtype=float
        ).copy()
        self._preset("iso")

    def _preset(self, name: str) -> None:
        """Camera preset by name; also the navigation cube's target.

        Six orthogonal views plus the isometric default.  ``yaw`` rotates about
        world Z (``-pi/2`` looks at the cell from -Y), ``pitch`` is the
        elevation, and the distance frames the whole cell -- the same numbers
        the old three-preset table used, extended so the cube has a face for
        every direction an operator asks for.

        Top/bottom deliberately stop at ``_PITCH_DRAG_LIMIT`` (1.15 rad) rather
        than the old 1.35 rad. The near-pole region is where Filament's
        ``render_to_image`` starts returning unwritten buffers; once the damage
        streak crosses its budget the canvas switches to the CPU wireframe.
        A preset must not jump into that region when a manual drag cannot.
        """
        presets = {
            "iso": (-0.85, 0.42, 2250.0),
            "top": (-0.90, _PITCH_DRAG_LIMIT, 2300.0),
            "bottom": (-0.90, -_PITCH_DRAG_LIMIT, 2300.0),
            "front": (-math.pi / 2.0, 0.05, 2250.0),
            "back": (math.pi / 2.0, 0.05, 2250.0),
            "left": (math.pi, 0.05, 2250.0),
            "right": (0.0, 0.05, 2250.0),
        }
        # Record the preset actually applied, not an unknown id that happened
        # to fall back to iso -- the status/inspector must describe the camera.
        name = name if name in presets else "iso"
        self._yaw, self._pitch, self._distance = presets[name]
        self.state.last_action = f"view:{name}"
        self._scene_dirty = True
        # A deliberate view change starts a new rendering chapter. A camera
        # drag that just happened can leave a partial damage streak behind
        # (read-back is flaky on some drivers). If that streak survives into
        # the repaint this preset triggers, the health watchdog reads it as a
        # permanently dead GPU and drops straight into the CPU wireframe --
        # which looks exactly like "pressing 顶视 turned the solids into
        # wireframe". Reset the streak so the new camera gets a clean set of
        # read-back attempts (full retry budget), and let the watchdog decide
        # afresh from this view's own frames.
        if int(getattr(self, "_damage_streak", 0)):
            self._damage_streak = 0
            self._damage_since = 0.0
            self._last_damage_at = 0.0
            self._render_health_warned = False
        # If the wireframe fallback is already active, a fresh view is the
        # natural moment to check whether the GPU read-back has recovered.
        # Zeroing the probe stamp makes the next paint probe immediately.
        if getattr(self, "_nav_fallback", False):
            self._nav_probe_at = 0.0

    def _on_scene_drag(self, _sender: Any, _app_data: Any, _user: Any) -> None:
        # Defer both the DPG mouse query and the GPU re-render to pump().
        # A drag callback that runs during viewport teardown must not touch
        # DPG or Open3D -- otherwise it raises the native "thread not adopted"
        # assertion and aborts the process. Here we only stash a request.
        self._drag_mouse = ("drag",)

    def _on_scene_wheel(self, _sender: Any, app_data: Any, _user: Any) -> None:
        """Stash the wheel delta; routing happens in pump() where we may query."""
        try:
            delta = float(app_data)
        except (TypeError, ValueError):
            return
        self._wheel_request = getattr(self, "_wheel_request", 0.0) + delta

    def _pointer(self) -> Optional[Tuple[float, float]]:
        """Cursor position in viewport coordinates, or None when unavailable."""
        getter = getattr(self.dpg, "get_mouse_pos", None)
        if getter is None:
            return None
        try:
            x, y = getter(local=False)
            return float(x), float(y)
        except Exception:  # pragma: no cover - viewport not created yet
            return None

    def _visible_previews(self) -> List[str]:
        """Every feed currently shown in the dock, in reading order."""
        views = getattr(self, "view_windows", {}) or {}
        return [name for name in studio_layout.PREVIEW_ORDER if views.get(name)]

    def _active_preview(self) -> Optional[str]:
        """The primary feed (most recently opened while still shown)."""
        views = getattr(self, "view_windows", {}) or {}
        name = getattr(self, "_preview_tab", None)
        if name and views.get(name):
            return str(name)
        names = self._visible_previews()
        return names[0] if names else None

    def _preview_image_rect(
        self, name: str
    ) -> Optional[Tuple[float, float, float, float]]:
        """Viewport rectangle of one feed picture.

        Every feed panel is laid out by DPG next to its siblings, so the
        picture's origin is whatever DPG reports -- a computed strip position
        would be wrong the moment a column resizes.  The stored fallback only
        exists for a widget DPG cannot report yet (first frame / bare test
        double).
        """
        get_min = getattr(self.dpg, "get_item_rect_min", None)
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        if get_min is not None and get_size is not None:
            try:
                origin = get_min(f"img_{name}")
                size = get_size(f"img_{name}")
                width, height = float(size[0]), float(size[1])
                if width > 8.0 and height > 8.0:
                    return (float(origin[0]), float(origin[1]), width, height)
            except Exception:  # pragma: no cover - item not laid out yet
                pass
        origins = getattr(self, "_preview_origins", None) or {}
        origin = origins.get(name)
        if origin is None:
            return None
        return (
            float(origin[0]),
            float(origin[1]),
            float(getattr(self, "_preview_cell_w", 0) or 0),
            float(getattr(self, "_preview_image_h", 0) or 0),
        )

    def _preview_at(self, x: float, y: float) -> Optional[str]:
        """Open preview image under a viewport point, or ``None``.

        Any checked feed can be on screen at once, so every visible panel's
        picture rectangle is tested (in reading order); an unchecked feed can
        never intercept input.
        """
        # A collapsed dock has no picture on screen. The module-level static
        # strip map describes the old floating-window layout and must not
        # swallow input over the (now larger) 3D canvas. Bare workspaces have
        # no _preview_dock_h at all and keep their test-double fallback.
        if getattr(self, "_preview_dock_h", None) == 0:
            return None
        names = self._visible_previews()
        if not names:
            # No live panel selection (bare workspace / first frame): fall
            # back to the static strip map so input routing still works.
            return _preview_window_at(x, y)
        measured = 0
        for name in names:
            rect = self._preview_image_rect(name)
            if rect is None:
                continue
            measured += 1
            left, top, width, height = rect
            if left <= x <= left + width and top <= y <= top + height:
                return name
        if measured == 0:
            return _preview_window_at(x, y)
        return None

    def _scene_widget_rect(self) -> Optional[Tuple[float, float, float, float]]:
        """Viewport rectangle of the 3D image widget, in DPG mouse space.

        ``get_item_rect_min`` is exact for an image but raises ``KeyError`` for
        child windows on DPG 2.3.1.  When it is unavailable, adding the parent
        windows' ``get_item_pos`` chain reproduces the same viewport space; the
        old ``geo.scene_rect()`` fallback was off by the whole hint/padding
        stack (~138 px), so a press on the visible picture was rejected and the
        camera looked dead.  Only DPG queries are used here -- the caller keeps
        the geometry fallback for bare test doubles.
        """
        get_min = getattr(self.dpg, "get_item_rect_min", None)
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        if get_min is not None and get_size is not None:
            try:
                origin = get_min("scene_image")
                size = get_size("scene_image")
                if float(size[0]) > 16.0 and float(size[1]) > 16.0:
                    return (
                        float(origin[0]), float(origin[1]),
                        float(size[0]), float(size[1]),
                    )
            except Exception:  # pragma: no cover - item not laid out yet
                pass
        get_pos = getattr(self.dpg, "get_item_pos", None)
        if get_pos is not None and get_size is not None:
            try:
                x = y = 0.0
                for tag in ("studio_main", "scene_panel", "scene_image"):
                    pos = get_pos(tag)
                    if pos:
                        x += float(pos[0])
                        y += float(pos[1])
                size = get_size("scene_image")
                if float(size[0]) > 16.0 and float(size[1]) > 16.0:
                    return (x, y, float(size[0]), float(size[1]))
            except Exception:  # pragma: no cover - fake DPG / first frame
                pass
        return None

    def _canvas_overlay_at(self, x: float, y: float) -> bool:
        """True when a viewport point lands on the floating Tracker toggle bar.

        The scene's double-click handler is registered at viewport scope, so a
        double-click on a switch over the enlarged picture reaches it too.
        Without this hit test, clicking "标志点" or "编号" twice dismisses the
        very view the operator is trying to inspect.  The bar is a child
        window (DPG 2.3.1 has no rect_min for those), so its viewport rect is
        reconstructed from its parent chain; the two buttons also report exact
        viewport rects and cover the common hit area.
        """
        freeze = getattr(self, "_canvas_freeze", None) or {}
        if not bool(freeze.get("pair")):
            return False
        # A toggle click is never a camera gesture.  The precise rects below
        # are authoritative, but between ``configure_item(show=True)`` and the
        # next render DPG can still report build-time (off-canvas) rects; the
        # click stamp is the fallback that covers that first-frame window.
        last_toggle = float(getattr(self, "_freeze_bar_click_t", float("-inf")))
        if time.monotonic() - last_toggle < _FREEZE_BAR_CLICK_GUARD_S:
            return True
        dpg = self.dpg
        get_size = getattr(dpg, "get_item_rect_size", None)
        if get_size is None:
            return False
        get_pos = getattr(dpg, "get_item_pos", None)
        get_parent = getattr(dpg, "get_item_parent", None)
        get_min = getattr(dpg, "get_item_rect_min", None)
        exists = getattr(dpg, "does_item_exist", None)
        visible = getattr(dpg, "is_item_visible", None)
        rects: List[Tuple[float, float, float, float]] = []

        def _usable(tag: str) -> bool:
            try:
                if exists is not None and not exists(tag):
                    return False
                if visible is not None and not visible(tag):
                    return False
            except Exception:  # pragma: no cover - partially built workspace
                return False
            return True

        # Floating child windows report positions local to their parent;
        # summing the chain reproduces viewport space (same as _in_scene).
        # Both the toggle bar and the matched-ID table own their pointer: a
        # wheel over the table scrolls the rows, it must not zoom the picture.
        for tag in ("freeze_bar", "matched_table"):
            if get_pos is None or not _usable(tag):
                continue
            try:
                px = py = 0.0
                node: Any = tag
                seen: set = set()
                while node is not None and node not in seen:
                    seen.add(node)
                    point = get_pos(node)
                    if point:
                        px += float(point[0])
                        py += float(point[1])
                    node = get_parent(node) if get_parent is not None else None
                size = get_size(tag)
                if size and float(size[0]) > 0 and float(size[1]) > 0:
                    rects.append((px, py, float(size[0]), float(size[1])))
            except Exception:  # pragma: no cover - DPG build dependent
                pass
        # Buttons are ordinary items: rect_min is exact viewport coordinates.
        if get_min is not None:
            for tag in ("btn_freeze_markers", "btn_freeze_ids"):
                if not _usable(tag):
                    continue
                try:
                    origin, size = get_min(tag), get_size(tag)
                    if not origin or not size:
                        continue
                    width, height = float(size[0]), float(size[1])
                    if width > 0 and height > 0:
                        rects.append(
                            (float(origin[0]), float(origin[1]), width, height)
                        )
                except Exception:  # pragma: no cover - DPG build dependent
                    continue
        for left, top, width, height in rects:
            if (
                left - 2 <= x <= left + width + 2
                and top - 2 <= y <= top + height + 2
            ):
                return True
        return False

    def _floating_view_at(self, x: float, y: float) -> bool:
        """True when a visible floating window covers a viewport point.

        The console, help, error drawer and detached preview window are drawn
        on top of the canvas, so a coordinate-only scene test cannot tell
        "pointer over the 3D picture" from "pointer over the window sitting on
        it".  DPG reports rectangles in the same viewport space as
        ``get_mouse_pos(local=False)``.  Dragging any of these title bars must
        not orbit the camera underneath for the rest of the gesture.
        """
        dpg = self.dpg
        exists = getattr(dpg, "does_item_exist", None)
        # DPG 2.3.1 has no rect_min/rect_max for windows (KeyError); get_item_pos
        # plus get_item_rect_size are the supported pair and both are in the
        # same viewport space as get_mouse_pos(local=False).
        get_pos = getattr(dpg, "get_item_pos", None)
        get_size = getattr(dpg, "get_item_rect_size", None)
        visible = getattr(dpg, "is_item_visible", None)
        if exists is None or get_pos is None or get_size is None:
            return False
        for tag in _FLOATING_VIEW_TAGS:
            try:
                if not exists(tag):
                    continue
                if visible is not None and not visible(tag):
                    continue
                pos, size = get_pos(tag), get_size(tag)
                if not pos or not size:
                    continue
                left, top = float(pos[0]), float(pos[1])
                width, height = float(size[0]), float(size[1])
                if width <= 0.0 or height <= 0.0:
                    continue
                if (left <= x <= left + width
                        and top <= y <= top + height):
                    return True
            except Exception:  # pragma: no cover - DPG build dependent
                continue
        return False

    def _in_scene(self, x: float, y: float) -> bool:
        """True when a viewport point belongs to the interactive 3D area.

        Prefers DearPyGui's own rectangle for the image widget: the toolbar and
        the banner above it change height with the font, so a computed origin
        drifts by tens of pixels.  A few pixels of tolerance keep the visible
        frame clickable.  The geometry fallback stays for the first frame and
        for bare test doubles.
        """
        # A floating window over the canvas owns the pointer even though its
        # coordinates are still inside the picture. Without this guard, moving
        # the console/help window rotated the camera underneath it.
        if self._floating_view_at(x, y):
            return False
        # The Tracker overlay switches sit above the picture.  Press / click /
        # drag / wheel / double-click all funnel through _in_scene() before
        # calling _ensure_3d_scene(), which dismisses a frozen pair.  Without
        # this guard a *single* click on「标志点」or「编号」left the enlarged
        # view; now every camera path treats the bar as non-scene chrome and
        # only an explicit double-click on the picture, Esc or the return
        # button can dismiss the pair.
        if self._canvas_overlay_at(x, y):
            return False
        margin = _SCENE_HIT_MARGIN
        rect = self._scene_widget_rect()
        if rect is not None:
            left, top, width, height = rect
            return (
                left - margin <= x <= left + width + margin
                and top - margin <= y <= top + height + margin
            )
        geo = getattr(self, "_geo", None)
        if geo is None:
            return _scene_region_contains(x, y)
        left, top, width, height = geo.scene_rect()
        # The 3D area is measured from the workspace window's own origin, which
        # sits below the viewport menu bar; ask DPG where the window really is
        # instead of assuming (0, 0).
        origin_x, origin_y = self._workspace_origin()
        return (
            origin_x + left - margin <= x <= origin_x + left + width + margin
            and origin_y + top - margin <= y <= origin_y + top + height + margin
        )

    def _physical_button(self, constant: str) -> Optional[bool]:
        """Live button state, queried in pump() (never in a DPG callback)."""
        check = getattr(self.dpg, "is_mouse_button_down", None)
        key = getattr(self.dpg, constant, None)
        if check is None or key is None:
            return None
        try:
            return bool(check(key))
        except Exception:  # pragma: no cover - DPG build dependent
            return None

    def _reconcile_input_state(self) -> None:
        """Heal gesture flags against the physical mouse buttons.

        ImGui only dispatches the global release handler while the pointer is
        inside the viewport. A separator or gizmo grab that ends outside can
        therefore leave ``_splitter_drag`` / ``_gizmo_drag`` /
        ``_mouse_left_down`` set forever: the first two swallow every later
        orbit, and the last stops the next press from re-anchoring, so the
        camera spins by the whole distance back to a stale pointer position
        (hundreds of pixels in one frame). The physical press edge is also an
        authoritative anchor, independent of DPG's coalesced callbacks.

        Bare test doubles have no ``is_mouse_button_down``; they keep using the
        callback-driven path unchanged.

        A *middle* drag owns ``_drag_pos`` / ``_camera_pan_mode`` /
        ``_drag_anchor_pending`` while the LEFT button is up.  Treating "left
        is up" as a dropped left-release used to clear those flags every frame,
        so the pan never advanced past its anchor frame and looked completely
        dead.  Reconciliation therefore only heals left-button leftovers when
        no middle gesture is in progress.
        """
        # Input watchdog.  reconcile() runs at the top of pump(), before the
        # deferred requests are consumed, so the pending flags are a reliable
        # "an input event just arrived" signal without touching any callback.
        # If a gesture flag still claims a button is held but nothing has been
        # queued for _GESTURE_STALE_S, DPG lost the release (window lost focus
        # mid-drag, or its physical button state stuck).  Clear the stale
        # gesture: otherwise every later move/held frame is ignored, the press
        # edge never re-anchors, and all three camera verbs look dead until the
        # application is restarted.
        inputs_pending = (
            getattr(self, "_drag_mouse", None) is not None
            or getattr(self, "_wheel_request", 0.0) != 0.0
            or getattr(self, "_mouse_move_pending", False)
            or getattr(self, "_mouse_held_pending", False)
            or getattr(self, "_drag_anchor_pending", False)
        )
        if inputs_pending:
            self._last_input_at = time.perf_counter()
        stale_gesture = (
            getattr(self, "_mouse_left_down", False)
            or getattr(self, "_mouse_middle_down", False)
            or getattr(self, "_splitter_drag", None) is not None
            or getattr(self, "_gizmo_drag", None) is not None
        )
        last_input = float(getattr(self, "_last_input_at", 0.0))
        if stale_gesture and last_input > 0.0 and (
            time.perf_counter() - last_input > _GESTURE_STALE_S
        ):
            self._mouse_left_down = False
            self._mouse_middle_down = False
            self._splitter_drag = None
            self._gizmo_drag = None
            self._popout_pan = None
            self._drag_pos = None
            self._drag_anchor_pending = False
            self._camera_drag_active = False
            self._camera_pan_mode = False
            self._mouse_held_pending = False
            self._splitter_press_pending = False
            self._physical_left_down = False
            self._physical_middle_down = False
            self._last_input_at = 0.0

        left = self._physical_button("mvMouseButton_Left")
        middle = self._physical_button("mvMouseButton_Middle")
        if left is None:
            return
        middle_held = (
            bool(middle) if middle is not None
            else bool(getattr(self, "_mouse_middle_down", False))
        )
        prev_left = getattr(self, "_physical_left_down", left)
        if not left and not middle_held:
            # A release DPG never delivered. Drop every gesture flag, but leave
            # _press_pos/_pick_pending alone so a plain click still selects.
            if (
                getattr(self, "_mouse_left_down", False)
                or getattr(self, "_splitter_drag", None) is not None
                or getattr(self, "_gizmo_drag", None) is not None
                or getattr(self, "_popout_pan", None) is not None
                or getattr(self, "_drag_pos", None) is not None
            ):
                self._mouse_left_down = False
                self._splitter_drag = None
                self._gizmo_drag = None
                self._popout_pan = None
                self._drag_pos = None
                self._drag_anchor_pending = False
                self._camera_drag_active = False
                self._camera_pan_mode = False
                self._mouse_held_pending = False
        elif not prev_left and left and not middle_held:
            # Authoritative press edge: always start from a fresh anchor even
            # if a stale flag claimed the button was already held.
            self._drag_pos = None
            self._drag_anchor_pending = True
            self._splitter_press_pending = True
            self._camera_drag_active = False
            self._camera_pan_mode = False
            self._gizmo_drag = None
            self._popout_pan = None
            self._mouse_left_down = True
        self._physical_left_down = left
        if middle is not None:
            prev_middle = getattr(self, "_physical_middle_down", middle)
            if not middle and getattr(self, "_mouse_middle_down", False):
                self._mouse_middle_down = False
                self._camera_pan_mode = False
                self._camera_drag_active = False
                self._drag_anchor_pending = False
                self._drag_pos = None
            self._physical_middle_down = middle

    def _ensure_3d_scene(self) -> bool:
        """Camera input in a frozen 2D view first returns to the live 3D scene.

        A focused preview or a capture result pins a still image to the
        canvas, and pump() deliberately skips ``render_scene()`` while it is
        showing. Orbit/pan/zoom used to keep mutating the camera underneath
        that still picture: the operator saw *no* response to any of the three
        gestures, and the view jumped the moment they pressed「返回 3D 场景」.
        Dismissing the still image here keeps gesture and picture in sync --
        the same drag that closes it now rotates the 3D view immediately.
        """
        frozen = (
            getattr(self, "_capture_view_active", False)
            or getattr(self, "_canvas_freeze", None) is not None
        )
        if not frozen:
            return False
        self._return_to_3d_scene()
        return True

    def _sanitize_camera(self) -> bool:
        """Keep the orbit angles finite without disturbing the framing.

        Called before every ``setup_camera`` so a NaN from any input path can
        never reach Filament: a poisoned lookAt basis returns an all-zero
        read-back on every subsequent frame.  ``_distance`` and ``_center``
        are deliberately left alone here -- double-click focus and part
        fitting legitimately choose their own framing.
        """
        changed = False
        old_yaw = getattr(self, "_yaw", -0.85)
        yaw = _wrap_angle(old_yaw)
        if yaw != old_yaw:
            self._yaw = yaw
            changed = True
        old_pitch = getattr(self, "_pitch", 0.42)
        try:
            pitch = float(old_pitch) if math.isfinite(float(old_pitch)) else 0.42
        except Exception:  # pragma: no cover - defensive
            pitch = 0.42
        pitch = max(-_PITCH_LIMIT, min(_PITCH_LIMIT, pitch))
        if pitch != old_pitch:
            self._pitch = pitch
            changed = True
        old_distance = getattr(self, "_distance", 2250.0)
        try:
            distance = (
                float(old_distance)
                if math.isfinite(float(old_distance))
                else 2250.0
            )
        except Exception:  # pragma: no cover - defensive
            distance = 2250.0
        if distance != old_distance:
            self._distance = distance
            changed = True
        center = np.asarray(getattr(self, "_center", _CENTER), dtype=float)
        home = np.asarray(getattr(self, "_center_home", _CENTER), dtype=float)
        if center.shape != (3,) or not np.all(np.isfinite(center)):
            self._center = home.copy()
            changed = True
        else:
            # Every entry point -- double-click focus and part fitting included
            # -- must keep the orbit target near the workcell.  A far-away
            # target leaves the frustum empty and the read-back comes back
            # unwritten, which is the sticky black-canvas failure.
            span = float(np.linalg.norm(center - home))
            if math.isfinite(span) and span > _PAN_HARD_LIMIT_MM:
                self._center = home + (center - home) * (
                    _PAN_HARD_LIMIT_MM / span
                )
                changed = True
        return changed

    def _safe_camera_frame(self) -> bool:
        """Pull a stuck camera back into the envelope that paints cleanly.

        Used only by the render-health watchdog, never by ordinary input: it
        overrides a framing the operator chose, but only after the canvas has
        already stopped updating (which is strictly worse).
        """
        changed = self._sanitize_camera()
        distance = max(
            _MIN_ORBIT_DISTANCE_MM,
            min(_MAX_ORBIT_DISTANCE_MM, float(self._distance)),
        )
        if distance != self._distance:
            self._distance = distance
            changed = True
        pitch = max(
            -_PITCH_DRAG_LIMIT, min(_PITCH_DRAG_LIMIT, float(self._pitch))
        )
        if pitch != self._pitch:
            self._pitch = pitch
            changed = True
        home = np.asarray(getattr(self, "_center_home", _CENTER), dtype=float)
        center = np.asarray(self._center, dtype=float)
        offset = center - home
        span = float(np.linalg.norm(offset))
        if math.isfinite(span) and span > _PAN_RECOVERY_RADIUS_MM:
            self._center = home + offset * (_PAN_RECOVERY_RADIUS_MM / span)
            changed = True
        elif not math.isfinite(span):
            self._center = home.copy()
            changed = True
        return changed

    def _log_render_health(self, level: str, message: str) -> None:
        log_event = getattr(self, "_log_event", None)
        if log_event is None:
            return
        try:
            log_event(level, message, source="render")
        except Exception:  # pragma: no cover - diagnostics never fail
            pass

    def _pump_render_health(self) -> None:
        """Break the sticky damaged-frame deadlock without spinning the GPU.

        ``_safe_render`` deliberately stops re-arming the paint after a short
        streak of damaged read-backs (an idle window must settle).  But the
        streak only resets on a *complete* frame.  If the camera sits in a
        region where every read-back is unwritten, no complete frame is ever
        attempted again: the canvas freezes forever, and even F8 restoring the
        exact initial camera cannot revive it.  Live probes measured streaks
        of 90+ and zero repaints over 40 idle frames after a large gesture.

        Retry at a low rate (one paint per window), decay a quiet streak, and
        pull the camera into the safe envelope on the first long streak.  Once
        the damage is clearly permanent, hand the canvas to the CPU wireframe
        (see :data:`_NAV_FALLBACK_STREAK`); a frozen last-good picture is the
        exact symptom this stage exists to prevent.
        """
        if getattr(self, "_nav_fallback", False):
            # _safe_navigation_render owns the GPU probe cadence from here on;
            # re-arming a paint every window would only add redundant uploads.
            return
        streak = int(getattr(self, "_damage_streak", 0))
        if streak <= _DAMAGE_RETRY_TICKS:
            return
        now = time.perf_counter()
        if now - getattr(self, "_render_health_at", 0.0) < _RENDER_HEALTH_RETRY_S:
            return
        self._render_health_at = now
        last_damage = getattr(self, "_last_damage_at", 0.0)
        still_damaged = bool(last_damage) and (
            now - last_damage <= _RENDER_HEALTH_DECAY_S
        )
        damage_since = float(getattr(self, "_damage_since", 0.0))
        if (
            streak >= _NAV_FALLBACK_STREAK
            and damage_since
            and now - damage_since >= _NAV_FALLBACK_AFTER_S
        ):
            # The OpenGL backend normally prevents this point from being
            # reached; on the Vulkan backend the read-back can die for good.
            # Switch to a picture recomputed from the live camera, so the
            # operator keeps seeing rotation / zoom / pan respond.
            self._nav_fallback = True
            self._nav_probe_at = now
            self._status_hint = (
                "3D 渲染读回不可用，已切换线框导航（旋转/缩放/平移仍可用，F8 可重试 3D）"
            )
            self._log_render_health("WARN", self._status_hint)
            self._scene_dirty = True
            self._last_scene_paint = 0.0
            return
        if last_damage and not still_damaged:
            self._damage_streak = max(_DAMAGE_RETRY_TICKS, streak // 2)
        if still_damaged and streak >= _DAMAGE_HEALTH_THRESHOLD:
            # A long black run is aggravated by the low-resolution texture tier
            # swapping DPG textures on every repaint.  Pin the canvas to the
            # single full-size texture until a complete frame comes back.
            if getattr(self, "_canvas_fast", False):
                self._canvas_fast = False
                self._canvas_scale = 1.0
                self._log_render_health(
                    "WARN", "渲染读回持续损坏，已固定全分辨率纹理并低速重试"
                )
        if not getattr(self, "_render_health_warned", False):
            self._render_health_warned = True
            if self._safe_camera_frame():
                self._status_hint = "渲染读回持续损坏，视角已自动回稳"
                self._log_render_health(
                    "WARN", "连续渲染帧损坏，已把视角拉回安全范围并低速重试"
                )
        # One attempt per window, not one per frame: the GPU stays free and
        # the rest of the UI keeps responding while the read-back recovers.
        self._scene_dirty = True
        self._last_scene_paint = 0.0

    def _pump_wheel(self) -> None:
        """Route a deferred wheel event to the preview under the cursor."""
        delta = getattr(self, "_wheel_request", 0.0)
        self._wheel_request = 0.0
        if not delta:
            return
        # A burst of wheel events queued in one frame must not teleport the
        # camera straight through the safe distance envelope.
        delta = max(-_MAX_WHEEL_NOTCHES, min(_MAX_WHEEL_NOTCHES, float(delta)))
        pos = self._pointer()
        if pos is None:
            return
        x, y = pos
        # The detached preview window is above the dock, so test its cells
        # first: wheel over a popped image zooms that feed (sharing the same
        # per-feed zoom/pan transform as its dock thumbnail), never the camera.
        name = self._preview_popout_at(x, y)
        if name is None:
            name = self._preview_at(x, y)
        if name is not None:
            self._zoom_preview(name, delta)
            return
        if not self._in_scene(x, y):
            return  # a wheel over the sliders/tree must not change the camera
        if self._canvas_is_frozen():
            # An enlarged still / capture may only leave via double-click,
            # Esc or the return button -- never via a camera gesture.  A
            # Tracker pair, however, *is* zoomable: one wheel state drives
            # both halves, centred on the cursor.
            freeze = getattr(self, "_canvas_freeze", None) or {}
            if freeze.get("pair"):
                self._zoom_pair_at(delta, x, y)
            return
        self._distance = max(
            _MIN_ORBIT_DISTANCE_MM,
            min(_MAX_ORBIT_DISTANCE_MM, self._distance - delta * 80.0),
        )
        self._scene_dirty = True
        self._mark_interacting()

    def _mark_interacting(self) -> None:
        """Extends the interactive canvas tier's lease by one hold window.

        Called from the deferred input stages only, never from a DPG callback:
        it is a wall-clock deadline the pump reads, not a render request.
        """
        self._interact_until = time.perf_counter() + _INTERACT_HOLD_S

    def _pose_drag_active(self) -> bool:
        """True while a teach drag owns the frame budget (see :meth:`pump`).

        ``INSPECT_STUDIO_VERIFY_DRAG=1`` holds the state on, for acceptance
        runs only: a slider drag cannot be synthesised from a snapshot test,
        and the two things worth measuring about it -- the deferred sensor
        feeds and the interactive canvas tier -- are exactly what that state
        selects.  See :meth:`_present_canvas` for the numbers it is used to
        check.
        """
        if os.environ.get("INSPECT_STUDIO_VERIFY_DRAG"):
            self._interact_until = time.perf_counter() + 1.0
            return True
        return time.perf_counter() < getattr(self, "_pose_drag_until", 0.0)

    def _shift_down(self) -> bool:
        """Whether Shift is held, queried in pump() (never in a callback).

        Kept as a diagnostic/utility query only.  It deliberately does NOT
        route camera gestures any more: a modifier that can be held while
        typing or selecting must never decide whether a left drag rotates or
        pans (see :meth:`_pump_drag`).
        """
        checker = getattr(self.dpg, "is_key_down", None)
        if checker is None:
            return False
        for name in ("mvKey_ModShift", "mvKey_LShift", "mvKey_RShift"):
            key = getattr(self.dpg, name, None)
            if key is None:
                continue
            try:
                if bool(checker(key)):
                    return True
            except Exception:  # pragma: no cover - DPG build dependent
                continue
        return False

    def _pan_camera(self, dx: float, dy: float) -> None:
        """Screen drag -> orbit-target translation, 1:1 with the pointer.

        ``up`` and the eye direction come from the same helpers that aim the
        offscreen camera, so the pan basis never disagrees with the picture.
        A bounded offset keeps a long drag from losing the workcell; F8 resets
        it.  The world-units-per-pixel term uses the vertical FOV and the live
        widget height, which is what makes the move feel attached to the cursor.
        """
        direction = _scene_view_direction(self._yaw, self._pitch)
        up = _scene_camera_up(self._yaw, self._pitch)
        right = np.cross(up, direction)
        length = float(np.linalg.norm(right))
        if length < 1e-9:
            return
        right = right / length
        rect = self._scene_widget_rect()
        height = float(rect[3]) if rect is not None else _PAN_FALLBACK_HEIGHT
        world_per_px = (
            2.0 * self._distance
            * math.tan(math.radians(_SCENE_FOV_DEG) / 2.0)
            / max(1.0, height)
        )
        delta = (-float(dx) * right + float(dy) * up) * world_per_px
        # One frame may not move the orbit target more than a small step.  A
        # coalesced / very fast middle-drag used to jump >250 mm per frame;
        # Filament then returned unwritten read-backs forever.  Spreading the
        # same total travel over frames keeps the camera matrix continuous.
        step = float(np.linalg.norm(delta))
        if math.isfinite(step) and step > _MAX_PAN_STEP_MM:
            delta = delta * (_MAX_PAN_STEP_MM / step)
        elif not math.isfinite(step):
            delta = np.zeros(3, dtype=float)
        home = np.asarray(getattr(self, "_center_home", _CENTER), dtype=float)
        center = np.asarray(self._center, dtype=float) + delta
        if not np.all(np.isfinite(center)):
            # A NaN orbit target poisons the lookAt basis and never recovers:
            # Filament then returns an all-zero read-back on every frame.
            center = home.copy()
        offset = center - home
        span = float(np.linalg.norm(offset))
        if math.isfinite(span) and span > _PAN_LIMIT_MM:
            center = home + offset * (_PAN_LIMIT_MM / span)
        elif not math.isfinite(span):
            center = home.copy()
        self._center = center
        self._scene_dirty = True
        self._mark_interacting()

    def _pump_drag(self) -> None:
        """Resolve a deferred drag request from the main render loop.

        Hit-testing happens here (never in the DPG callback): a drag over a
        sensor preview pans that preview, a drag that started on a gizmo
        handle moves the tool frame, and a drag anywhere else -- notably the
        teach sliders -- does neither.

        The press edge anchors immediately and every move/held frame feeds
        this stage, so a 3 px probe drag rotates the camera instead of being
        swallowed by DPG's 10 px drag threshold (which used to deliver a single
        callback that only anchored the pointer).
        """
        request = getattr(self, "_drag_mouse", None)
        self._drag_mouse = None
        move = getattr(self, "_mouse_move_pending", False)
        held = getattr(self, "_mouse_held_pending", False)
        anchor = getattr(self, "_drag_anchor_pending", False)
        self._mouse_move_pending = False
        self._mouse_held_pending = False
        self._drag_anchor_pending = False
        button_held = bool(
            getattr(self, "_mouse_left_down", False)
            or getattr(self, "_mouse_middle_down", False)
        )
        active = bool(request) or anchor or ((move or held) and button_held)
        if getattr(self, "_splitter_drag", None) is not None:
            # A separator owns the gesture; consuming the request here stops
            # the same movement from orbiting the 3D camera.
            return
        if not active:
            return
        pos = self._pointer()
        if pos is None:
            return
        x, y = pos
        # A drag started on a popped-out preview image pans that feed; the
        # title bar / header / caption still belong to the floating window
        # (window move via _ui_gesture).  Keep the grab even if the pointer
        # leaves the cell / window while the button is held.
        pan = getattr(self, "_popout_pan", None)
        if pan is not None:
            name = str(pan.get("name", ""))
            dx = x - float(pan.get("last_x", x))
            dy = y - float(pan.get("last_y", y))
            if dx or dy:
                self._pan_preview(
                    name, dx, dy, scale=self._preview_popout_pan_scale(name)
                )
                pan["last_x"], pan["last_y"] = x, y
                self._drag_pos = (x, y)
            return
        if (anchor or getattr(self, "_drag_pos", None) is None) and not getattr(
            self, "_mouse_middle_down", False
        ):
            popout_name = self._preview_popout_at(x, y)
            if popout_name is not None:
                self._popout_pan = {
                    "name": popout_name,
                    "last_x": x,
                    "last_y": y,
                }
                self._press_pos = (x, y)
                self._drag_pos = (x, y)
                self._ui_gesture = False
                self._camera_drag_active = False
                self._pick_pending = False
                return
        # A press on a floating window's title bar is owned by that window for
        # the whole gesture. The pointer can leave the window while it is being
        # moved and enter the canvas; without a gesture-wide guard the camera
        # would start orbiting under the moving window.
        ui_gesture = bool(getattr(self, "_ui_gesture", False))
        if anchor and self._floating_view_at(x, y):
            ui_gesture = True
        if ui_gesture:
            if button_held:
                self._ui_gesture = True
                self._drag_pos = (x, y)
                self._camera_drag_active = False
                return
            ui_gesture = False
        self._ui_gesture = False
        if getattr(self, "_empty_drag", None) is not None:
            # Dragging the compact empty-state card moves it inside the canvas
            # instead of orbiting the camera underneath it.
            if button_held:
                start_x, start_y, base_x, base_y = self._empty_drag
                self._empty_card_offset = (
                    base_x + int(round(x - start_x)),
                    base_y + int(round(y - start_y)),
                )
                self._sync_empty_state(self._geometry())
                self._drag_pos = (x, y)
                return
            self._empty_drag = None
        if getattr(self, "_gizmo_drag", None) is not None:
            # A grab owns the drag until the button is released, even when the
            # cursor leaves the canvas: the handle keeps tracking the ray, and
            # orbiting the camera mid-grab would move the world under the
            # operator's hand.
            pixel = self._canvas_pixel(x, y)
            if pixel is not None:
                self._gizmo_drag_step(pixel)
                self._mark_interacting()
            self._drag_pos = (x, y)
            return
        name = self._preview_at(x, y)
        if name is None and self._in_scene(x, y):
            if self._canvas_is_frozen():
                # An enlarged still owns the canvas.  A press/drag on its
                # chrome (the Tracker switches) or on the picture itself must
                # not dismiss it: the switch callback runs on *release*, after
                # this press edge, so a stamp set there is too late.  Only an
                # explicit double-click, Esc or「返回 3D 场景」leaves the view.
                # Stamp the press so the viewport-wide double-click handler
                # (which also fires for two clicks on the switches) can be
                # told apart from a genuine double-click on the picture.
                self._freeze_bar_click_t = time.monotonic()
                return
            # A frozen feed/capture still image must not swallow the gesture.
            self._ensure_3d_scene()
        if anchor or self._drag_pos is None:
            # First frame of a gesture: a hit on a manipulator handle must not
            # also start an orbit, and a gesture begun over a preview/slider
            # must never borrow the camera later in the same drag.
            self._press_pos = (x, y)
            self._drag_pos = (x, y)
            self._camera_drag_active = self._in_scene(x, y)
            # A middle press is always a pan: it must not be captured by a
            # manipulator handle sitting under the cursor.  A handle hit also
            # wins over the empty-state import card: on a clean launch that
            # card is centred on the canvas, right over the default Scanner
            # gizmo, and letting the card swallow the press made both handle
            # tools look dead until a part was imported.
            if name is None and not getattr(self, "_mouse_middle_down", False):
                pixel = self._canvas_pixel(x, y)
                if pixel is not None and self._gizmo_drag_begin(pixel):
                    return
            if self._empty_card_at(x, y):
                off = getattr(self, "_empty_card_offset", (0, 0)) or (0, 0)
                self._empty_drag = (x, y, int(off[0]), int(off[1]))
                self._camera_drag_active = False
                self._ui_gesture = True
                return
            # Pan belongs to the middle button ONLY.  A held modifier must
            # never change what the left button does: when Shift used to flip
            # orbit into pan, simply holding Shift (typing, multi-select, a
            # stuck key state) made rotation look dead and took zoom/pan down
            # with it.  Orbit and wheel zoom stay modifier-independent.
            self._camera_pan_mode = bool(getattr(self, "_mouse_middle_down", False))
            return
        dx, dy = x - self._drag_pos[0], y - self._drag_pos[1]
        if dx == 0.0 and dy == 0.0:
            # Held frames queue a request even when the pointer is still; do
            # not repaint (or re-arm the fast tier) for a zero delta.
            return
        # One frame of pointer travel cannot move the orbit state across the
        # whole safe envelope (a coalesced burst or an OS-level jump used to
        # land the camera straight in the near/pole region that makes Filament
        # return unwritten read-backs).
        step_x = max(-_MAX_GESTURE_DELTA_PX, min(_MAX_GESTURE_DELTA_PX, dx))
        step_y = max(-_MAX_GESTURE_DELTA_PX, min(_MAX_GESTURE_DELTA_PX, dy))
        if name is not None:
            self._pan_preview(name, dx, dy)
        elif getattr(self, "_camera_drag_active", False) or self._in_scene(x, y):
            if getattr(self, "_camera_pan_mode", False):
                self._pan_camera(step_x, step_y)
            else:
                self._yaw = _wrap_angle(self._yaw - step_x * 0.006)
                self._pitch = max(
                    -_PITCH_DRAG_LIMIT,
                    min(_PITCH_DRAG_LIMIT, self._pitch + step_y * 0.006),
                )
                self._scene_dirty = True
                self._mark_interacting()
        self._drag_pos = (x, y)

    def _on_mouse_release(self) -> None:
        """Ends any interaction that a button release must terminate."""
        self._mouse_left_down = False
        self._ui_gesture = False
        self._mouse_held_pending = False
        self._mouse_move_pending = False
        self._drag_anchor_pending = False
        self._camera_drag_active = False
        self._camera_pan_mode = False
        self._empty_drag = None
        self._popout_pan = None
        # A press+release delivered before the next pump never becomes a drag.
        self._splitter_press_pending = False
        # A release over a separator is a resize, never a pick. The drag state
        # is already consumed by _pump_splitter; only the gesture flag remains.
        if getattr(self, "_splitter_drag", None) is not None:
            self._splitter_drag = None
            self._drag_pos = None
            self._press_pos = None
            self._pick_pending = False
            return
        # A release that ends a gizmo grab is not a click; every other release
        # asks pump() to decide between "orbit drag" and "select object".
        if getattr(self, "_gizmo_drag", None) is None:
            self._pick_pending = True
        self._drag_pos = None
        self._gizmo_drag = None

    def _pump_pick(self) -> None:
        """Turns a press/release without movement into an object selection.

        Runs in pump() because it needs the pointer and the canvas rect, both
        of which are DPG queries that must not happen on the callback thread.
        A drag that moved further than the click slop is an orbit, not a pick.
        """
        if not getattr(self, "_pick_pending", False):
            return
        self._pick_pending = False
        press = getattr(self, "_press_pos", None)
        self._press_pos = None
        if press is None:
            return
        pos = self._pointer()
        if pos is None:
            return
        if math.hypot(pos[0] - press[0], pos[1] - press[1]) > _CLICK_SLOP_PX:
            return
        if not self._in_scene(pos[0], pos[1]):
            return
        if self._canvas_is_frozen():
            # Keep the enlarged still up: selection / cube clicks on the
            # picture must not be a back door out of the zoomed view.
            return
        # The navigation cube is painted into the picture, so its cells are hit
        # tested in canvas pixels before any geometry: a click on 顶 must snap
        # the camera, never select whatever box sits behind the corner.
        pixel = self._canvas_pixel(pos[0], pos[1])
        if pixel is not None:
            preset = studio_ui.cube_hit(
                pixel[0],
                pixel[1],
                _SCENE_W,
                _SCENE_H - self._visible_top(),
                top_edge=self._visible_top(),
            )
            if preset is not None:
                self._preset(preset)
                self._status_hint = f"视角：{preset}"
                return
        name = self._pick_object_at(pos[0], pos[1])
        if name is None:
            # Clicking empty canvas clears the selection.  The select tool is
            # a real mode now instead of a deselect action, so this (and Esc)
            # is how the operator gets back to "nothing selected".  The nav
            # cube branch above already returned, so a view snap never
            # deselects.
            if str(getattr(self.state, "selected", "") or ""):
                self._apply({"kind": "select", "name": ""})
                self._sync_tree_selection()
                self._refresh_inspector()
                self._status_hint = "已取消选择"
            return
        layer = _layer_group(name)
        node = _LAYER_NODE.get(layer, "")
        if not node:
            return
        self._apply({"kind": "select", "name": node})
        # Three-way linkage: canvas -> tree row -> inspector.  The inspector is
        # the read side of the same state model, so refreshing it here keeps a
        # pick on the robot and a click on its tree row indistinguishable.
        self._sync_tree_selection()
        self._refresh_inspector()
        self._status_hint = f"已选中：{_prop_label(name)}（{layer}）"

    def _pick_object_at(self, x: float, y: float) -> Optional[str]:
        """Viewport point -> concrete prop name, or ``None``."""
        pixel = self._canvas_pixel(x, y)
        if pixel is None:
            return None
        return self._scene_pick(pixel)

    def _focus_at(self, x: float, y: float) -> bool:
        """Frames the prop under the pointer. Returns False when nothing hit.

        A double-click on empty space keeps the old reset-the-cell behaviour;
        on an object it centres the orbit target and sizes the distance from
        the object's own diagonal, so a small marker cluster and a whole arm
        both end up filling a sensible part of the view.
        """
        name = self._pick_object_at(x, y)
        if name is None:
            return False
        box = (getattr(self, "_prop_boxes", None) or {}).get(name)
        if box is None:
            return False
        low, high = box
        low = np.asarray(low, dtype=float)
        high = np.asarray(high, dtype=float)
        diagonal = float(np.linalg.norm(high - low))
        if diagonal <= 1e-9:
            return False
        self._center = 0.5 * (low + high)
        self._center_home = np.asarray(self._center, dtype=float).copy()
        self._distance = max(
            _MIN_FOCUS_DISTANCE_MM,
            min(_MAX_FOCUS_DISTANCE_MM, diagonal * 2.2),
        )
        self._scene_dirty = True
        self._status_hint = f"聚焦：{_prop_label(name)}"
        return True

    def _scene_pick(self, pixel: Tuple[float, float]) -> Optional[str]:
        """Box-projected pick: nearest prop whose screen AABB contains a pixel.

        Cheap and deterministic, and it never needs a GPU read-back. A future
        ID-buffer picker can replace this behind the same signature.
        """
        boxes = getattr(self, "_prop_boxes", None) or {}
        if not boxes:
            return None
        camera = self._gizmo_camera()
        px, py = float(pixel[0]), float(pixel[1])
        best_name: Optional[str] = None
        best_depth = float("inf")
        for name, (low, high) in boxes.items():
            if float(np.linalg.norm(high - low)) <= 1e-9:
                continue
            corners = np.array(
                [
                    [corner_x, corner_y, corner_z]
                    for corner_x in (low[0], high[0])
                    for corner_y in (low[1], high[1])
                    for corner_z in (low[2], high[2])
                ],
                dtype=float,
            )
            projected, visible = camera.project(corners)
            mask = np.asarray(visible, dtype=bool)
            if not bool(mask.any()):
                continue
            points = np.asarray(projected, dtype=float)[mask]
            if points.size == 0:
                continue
            if not (points[:, 0].min() <= px <= points[:, 0].max()):
                continue
            if not (points[:, 1].min() <= py <= points[:, 1].max()):
                continue
            centre = 0.5 * (np.asarray(low) + np.asarray(high))
            depth = float(np.linalg.norm(centre - camera.eye))
            if depth < best_depth:
                best_depth = depth
                best_name = str(name)
        return best_name

    def _preview_state(self, name: str) -> Dict[str, float]:
        transforms = getattr(self, "_preview_transform", None)
        if transforms is None:
            transforms = {
                view: {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
                for view in studio_state.VIEW_NAMES
            }
            self._preview_transform = transforms
        return transforms.setdefault(name, {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0})

    def _preview_screen_scale(self) -> float:
        """Preview-image pixels per screen pixel.

        ``_render_camera_frame`` always produces a ``_PREVIEW_W``-wide image and
        the window shows it inside ``window_w - 28`` px, so pan deltas measured
        in screen space need this factor to translate 1:1.
        """
        window_w, _window_h = self._preview_size()
        inner = max(1.0, float(window_w) - 28.0)
        return float(_PREVIEW_W) / inner

    def _zoom_preview(self, name: str, delta: float) -> None:
        state = self._preview_state(name)
        factor = 1.1 if delta > 0 else 1.0 / 1.1
        state["zoom"] = max(
            preview_transform.ZOOM_MIN,
            min(preview_transform.ZOOM_MAX, float(state["zoom"]) * factor),
        )
        state["pan_x"], state["pan_y"] = preview_transform.clamp_preview_pan(
            state["zoom"], state["pan_x"], state["pan_y"], _PREVIEW_W, _PREVIEW_H
        )
        self._previews_dirty = True

    def _pan_preview(
        self, name: str, dx: float, dy: float, scale: Optional[float] = None
    ) -> None:
        state = self._preview_state(name)
        # The image is rendered at _PREVIEW_W and shown inside a narrower
        # window, so a raw screen delta moved the content by only ~0.74x of the
        # cursor travel (the drag felt like it lagged the mouse).  A popped-out
        # cell passes its own screen scale instead of the dock's.
        if scale is None:
            scale = self._preview_screen_scale()
        pan_x, pan_y = preview_transform.clamp_preview_pan(
            state["zoom"],
            float(state["pan_x"]) + dx * scale,
            float(state["pan_y"]) + dy * scale,
            _PREVIEW_W,
            _PREVIEW_H,
        )
        state["pan_x"], state["pan_y"] = pan_x, pan_y
        self._previews_dirty = True

    def _reset_preview(self, name: str) -> None:
        """Reset one view to identity; called from a DPG button callback."""
        self._preview_transform[name] = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
        self._previews_dirty = True

    #: Kept as a method alias for callers that already reference it.
    _geometry_is_empty = staticmethod(_geometry_is_empty)

    def _add_material(
        self,
        name: str,
        geometry: Any,
        shader: str = "defaultLit",
        *,
        highlight: bool = False,
        line_width: float = 3.0,
        matte: bool = False,
        satin: bool = False,
    ) -> None:
        """Adds one geometry with the shading rules this scene relies on.

        There is deliberately no colour argument: every solid mesh here is
        painted with vertex colours by its builder (the planner's own renderer
        relies on them), and a material base colour on top would double-multiply
        and wash dark props out to white. Callers used to pass one anyway, which
        suggested a control that did not exist.
        """
        if _geometry_is_empty(geometry):
            # An empty layer is a normal state, not an error: the no-URDF arm
            # skeleton exists before any link frame does, the marker layer is
            # empty on a cell without cage data, and a trajectory is empty
            # before the first plan.  Handing one to Filament trips a build-time
            # precondition -- "AABB can't be empty" aborts the process, which is
            # how ``--studio`` without ``--urdf`` died a second after the window
            # appeared.  Skipping it is also what the picker wants: an empty box
            # would swallow clicks on nothing.
            return
        material = self.rendering.MaterialRecord()
        material.shader = shader
        # Every solid mesh in this scene is painted with vertex colours (the
        # planner's own renderer relies on them). Adding a material base colour
        # on top double-multiplies and can wash dark props out to white.
        if shader == "unlitLine":
            material.line_width = line_width
        elif shader == "defaultUnlit":
            # Point clouds (marker layer, coverage heat map) arrive with the
            # "defaultUnlit" shader. This branch used to test for a bare
            # "unlit" that no caller ever passes, so point_size was silently
            # dropped and every point fell through to the lit branch below.
            material.point_size = float(visualizer.POINT_SIZE_PX)
        elif satin:
            # Machined-but-not-polished: a tight highlight along the edges is
            # what tells a black carbon hoop from a black hole in the canvas,
            # while a full gloss preset blows those edges out to chrome.
            material.base_metallic = 0.0
            material.base_roughness = 0.52
            material.base_clearcoat = 0.0
        elif not matte:
            material.base_metallic = 0.35
            material.base_roughness = 0.32
            material.base_clearcoat = 0.25
            material.base_clearcoat_roughness = 0.2
        else:
            material.base_metallic = 0.0
            material.base_roughness = 0.95
            material.base_clearcoat = 0.0
        if highlight:
            # Selection feedback. ``MaterialRecord`` has no ``base_emissive``:
            # assigning it raised AttributeError, and the failure surfaced one
            # frame later inside the paint, so *any* tree selection ended the
            # session with exit code 2 (the workspace reported itself
            # "degraded"). The record does expose ``emissive_color``, but on the
            # Filament defaultLit material this build ships, that value changes
            # nothing -- measured offscreen, the frame is pixel-identical. What
            # does work is the multiplicative ``base_color``: a warm tint that
            # shifts the hue without washing the surface out.
            #
            # A near-black carbon housing cannot be tinted (0.03 times anything
            # is still black), so the dark family also gets a glossier response;
            # its specular glint is what separates "selected" from "hole in the
            # canvas" there.
            if satin:
                material.base_color = [1.0, 0.82, 0.58, 1.0]
                material.base_metallic = 0.85
                material.base_roughness = 0.16
            else:
                material.base_color = [1.0, 0.62, 0.28, 1.0]
                material.base_metallic = 0.55
                material.base_roughness = 0.20
        self.scene.add_geometry(name, geometry, material)
        # Cache the world-space box for the click picker. Geometry is already
        # baked into world coordinates by the builders, so no extra transform
        # is applied here; a rebuild clears the cache with the scene.
        get_box = getattr(geometry, "get_axis_aligned_bounding_box", None)
        if get_box is not None:
            try:
                box = get_box()
                boxes = getattr(self, "_prop_boxes", None)
                if boxes is None:
                    boxes = self._prop_boxes = {}
                boxes[str(name)] = (
                    np.asarray(box.min_bound, dtype=float),
                    np.asarray(box.max_bound, dtype=float),
                )
            except Exception:  # pragma: no cover - geometry without a bound
                pass
        # Kept so a sensor preview can hide its own housing for one frame and
        # put it straight back (see _hide_props / _restore_props).
        props = getattr(self, "_added_props", None)
        if props is None:
            props = self._added_props = {}
        props[name] = (geometry, material)
        self._trace_scene_item(name, geometry)

    @staticmethod
    def _trace_scene_item(name: str, geometry: Any) -> None:
        """Prints one line per scene object when ``INSPECT_STUDIO_SCENE_DEBUG``.

        Identifying "which object is that floating box?" from a screenshot alone
        is guesswork -- several props are boxes of similar size. This dumps the
        world-space centre and size of everything the scene actually contains,
        so a visual oddity can be matched to a name in one run.
        """
        if not os.environ.get("INSPECT_STUDIO_SCENE_DEBUG", "").strip():
            return
        bounds = getattr(geometry, "get_axis_aligned_bounding_box", None)
        if not callable(bounds):
            return
        box = bounds()
        low = np.asarray(box.get_min_bound(), dtype=float)
        high = np.asarray(box.get_max_bound(), dtype=float)
        print(
            f"[scene] {name:26s} centre={np.round((low + high) / 2.0, 0).tolist()} "
            f"size={np.round(high - low, 0).tolist()}",
            file=sys.stderr,
        )

    def _arm_part_visible(self, node_id: str) -> bool:
        """Whether one arm tree row is drawn (master layer AND part switch)."""
        if node_id in studio_state.ARM_PART_NODES:
            layers = getattr(self.state, "layers", None) or {}
            parts = getattr(self.state, "arm_parts", None) or {}
            return bool(layers.get("arm", True)) and bool(
                parts.get(node_id, True)
            )
        return studio_state.tree_node_visible(self.state, node_id)

    def _arm_part_of(self, name: str) -> str:
        """Maps a scene prop to the arm tree row that controls it.

        The first URDF link is the base, the last is the tool flange (its
        gripper meshes are replaced by the mounted Scanner), everything in
        between moves with the joint chain.  The no-URDF line skeleton stands
        in for the links.  Non-arm props return ``""``.
        """
        raw = (
            name[len(_COLLISION_HL_PREFIX):]
            if name.startswith(_COLLISION_HL_PREFIX)
            else name
        )
        if raw == "arm_skeleton":
            return "arm_links"
        if not raw.startswith("urdf:"):
            return ""
        pieces = raw.split(":", 2)
        if len(pieces) < 2:
            return ""
        link = pieces[1]
        urdf = getattr(self, "_urdf", None)
        links = list(getattr(urdf, "links", None) or [])
        names = [str(getattr(item, "name", "")) for item in links]
        if len(names) < 2 or link not in names:
            return ""
        index = names.index(link)
        if index == 0:
            return "arm_base"
        if index >= len(names) - 1:
            return "arm_tool"
        return "arm_links"

    def _scene_signature(self) -> Tuple[Any, ...]:
        """Identity of everything ``_populate_scene`` has to *rebuild*.

        A stable signature lets ``render_scene`` skip the expensive
        ``_build_layers`` / ``build_link_meshes`` work on frames where nothing
        changed (e.g. a pure camera drag). The renderer and its scene live for
        the whole GUI session; a black frame never touches the cache.

        The joint vector is deliberately absent when a URDF is loaded: the arm
        then moves by transform (see :meth:`_update_pose_transforms`), so a
        pose change must *not* invalidate any geometry. Without a URDF the arm
        is a line skeleton built from those frames, and that does have to be
        rebuilt when they move.
        """
        layers = frozenset(
            name for name, enabled in self.state.layers.items() if enabled
        )
        arm_parts = frozenset(
            name
            for name, enabled in (getattr(self.state, "arm_parts", None) or {}).items()
            if enabled
        )
        imported = getattr(self, "_imported_mesh", None)
        imported_id = id(imported) if imported is not None else 0
        imported_bounds = getattr(self, "_imported_bounds", None)
        if imported_bounds is not None:
            low, high = imported_bounds
            bounds_key: Tuple[Any, ...] = (
                tuple(float(v) for v in np.asarray(low).reshape(-1)),
                tuple(float(v) for v in np.asarray(high).reshape(-1)),
            )
        else:
            bounds_key = ()
        urdf_source = (
            getattr(self._urdf, "source", "")
            if getattr(self, "_urdf", None) is not None else ""
        )
        pose_key: Tuple[Any, ...] = ()
        if getattr(self, "_urdf", None) is None:
            pose_key = tuple(float(v) for v in self.state.joint_angles)
        return (
            id(self.payload),
            pose_key,
            layers,
            arm_parts,
            self.state.station_index,
            getattr(self.state, "selected", ""),
            imported_id,
            bounds_key,
            urdf_source,
            bool(getattr(self.state, "turntable_enabled", False)),
            float(getattr(self.state, "turntable_angle_deg", 0.0)),
            # The hand-built trajectory is real geometry, so adding/removing a
            # point has to rebuild. Its ``revision`` bumps on exactly those
            # edits -- selecting a point or switching groups does not, which is
            # what keeps a click in the list from re-tessellating the workcell.
            int(getattr(getattr(self.state, "trajectory", None), "revision", 0)),
        )

    def _populate_scene(self) -> None:
        """Fills the current Open3D scene with every visible 3D object.

        Geometry is rebuilt only when the scene signature changes, so a
        100-frame camera drag does not re-tessellate the whole workcell every
        frame.  Clearing ``_scene_signature_cache`` (e.g. after a replan)
        forces a fresh rebuild since a tuple != None.
        """
        signature = self._scene_signature()
        if signature == getattr(self, "_scene_signature_cache", None):
            return
        self.scene.clear_geometry()
        # The prop cache mirrors the live scene, so it must be dropped with it.
        if getattr(self, "_added_props", None) is not None:
            self._added_props.clear()
        if getattr(self, "_prop_boxes", None) is not None:
            self._prop_boxes.clear()
        # The teaching model owns the displayed arm pose: it uses the standard
        # URDF frame order so every visual link stays attached when a joint
        # moves.  The planner's own frames are only a fallback before a URDF
        # kinematics model is available.
        frames = self._current_frames()
        source = self.payload
        layers, _counts = visualizer._build_layers(
            self.o3d,
            scene_dataset=source.get("scene_dataset") or {},
            coverage_payload=source.get("coverage_payload") or {},
            trajectory_payload=self._display_trajectory_payload(
                source.get("trajectory_payload") or {}
            ),
            marker_visibility=source.get("marker_visibility"),
            link_frames=frames,
        )
        highlight = studio_state.selected_layer(self.state)
        scan_mesh = getattr(self, "_scan_mesh", None) if self._scan_active() else None
        # Fixtures are moved by ``set_geometry_transform`` from the current
        # pose delta, so geometry here is always the pristine/configured one.
        # Baking a rotation in would accumulate on every rebuild.
        tracker_names: List[str] = []
        workpiece_names: List[str] = []
        bindings: List[Tuple[str, int]] = []
        for name, geometry, shader in layers:
            # An imported CAD part replaces the stand-in box from the frozen
            # planning payload; showing both would be a duplicate workpiece.
            if name == "workpiece" and self._imported_mesh is not None:
                continue
            if name == "arm_skeleton" and self._urdf is not None:
                # The URDF meshes *are* the arm. This line skeleton is the
                # no-URDF fallback, and keeping it would be worse than
                # redundant: a pose change no longer rebuilds the layers, so
                # the line would stay behind at the old pose while the meshes
                # moved -- exactly the "joints not connected" look this scene
                # is supposed to have fixed.
                continue
            group = _layer_group(name)
            if group and not self.state.layers.get(group, True):
                continue
            if name == "arm_skeleton" and not self._arm_part_visible("arm_links"):
                # The no-URDF skeleton stands in for the joint links; the base
                # and tool rows have no separate geometry in that fallback.
                continue
            if name == "workpiece" and scan_mesh is not None:
                # Same shape, per-vertex coverage colours instead of the flat
                # light grey. The scan layer is an either/or replacement: two
                # co-planar copies would z-fight.  The scan mesh is built from
                # the overlay's display mesh, which already carries the
                # turntable/fixture transform -- do not transform it twice.
                geometry = scan_mesh
            self._add_material(
                name,
                geometry,
                shader or "defaultLit",
                highlight=bool(highlight and group == highlight and shader == "defaultLit"),
                # Matte: a glossy 0.8 grey box blows out to white under the key
                # light and the coverage heat map / marker beads stop reading
                # against it. Lit planner meshes are matte surfaces only.
                matte=(shader or "defaultLit") == "defaultLit",
            )
            if name == "tracker_cameras":
                tracker_names.append(name)
            if name == "workpiece" and scan_mesh is None:
                workpiece_names.append(name)
        if self._urdf is not None:
            # Name -> link index, so a pose change can move each primitive with
            # its own link frame. Built from the URDF rather than parsed out of
            # the ``urdf:<link>:<part>`` string: link names are user data.
            owner_of = {
                f"urdf:{link.name}:{part}": index
                for index, link in enumerate(self._urdf.links)
                for part in range(len(link.visuals))
            }
            tip_tag = (
                f"urdf:{self._urdf.links[-1].name}:"
                if self._urdf.links
                else ""
            )
            selected = str(getattr(self.state, "selected", "") or "")
            for name, geometry, _colour in urdf_visual.build_link_meshes(self.o3d, self._urdf, frames):
                # The tip link of the demo arm carries a parallel gripper: two
                # 95 mm jaws standing 112 mm proud of the flange.  A scanner is
                # bolted to that flange in this cell, so the jaws would run
                # straight through the open tool ring and read as a modelling
                # error -- the mounted prop *is* the tool here (the "末端工具"
                # row drives that Scanner, not these hidden jaws).
                if tip_tag and name.startswith(tip_tag):
                    continue
                owner = owner_of.get(name)
                if owner is not None and owner >= len(self._urdf.links) - 1:
                    continue
                # Base and joint-link rows have independent switches on top of
                # the shared "arm" layer.  Hiding one row must not hide the
                # rest of the arm: filter each link primitive by its own part.
                part = "arm_base" if owner == 0 else "arm_links"
                if not self._arm_part_visible(part):
                    continue
                self._add_material(
                    name,
                    geometry,
                    highlight=(
                        highlight == "arm"
                        and (
                            selected not in studio_state.ARM_PART_NODES
                            or selected == part
                        )
                    ),
                )
                if owner is not None:
                    bindings.append((name, owner))
        if self._imported_mesh is not None and self.state.layers.get("workpiece", True):
            # The cached import stays pristine: the fixture transform is
            # applied by ``_update_object_transforms`` on every paint.
            self._add_material(
                "__imported_part__",
                scan_mesh if scan_mesh is not None else self._imported_mesh,
                highlight=(highlight == "workpiece"),
                matte=True,
            )
            if scan_mesh is None:
                workpiece_names.append("__imported_part__")
        # Tracker bodies at the configured camera poses; the live pose delta is
        # applied as a transform, so a pan/tilt drag never re-tessellates them.
        cameras = self._tracker_cameras()
        if cameras and self.state.layers.get("tracker", True):
            for name, geometry, _colour in scene_props.build_tracker_props(self.o3d, cameras):
                self._add_material(
                    name,
                    geometry,
                    highlight=(highlight == "tracker"),
                    # The stand columns are glossy tubes: lit specularly they
                    # read as two white bars running off the top of the view.
                    matte=True,
                )
                tracker_names.append(name)
        # Scanner rides on the last URDF link frame, so it follows the joints.
        # The measurement volume is drawn on the *sensor* frame (flange
        # composed with flange_to_sensor) with the sensor's real rectangular
        # FOV and depth of field -- it rotates rigidly with the wrist instead
        # of being re-aimed at the workpiece centre on every pose change.
        if frames and self.state.layers.get("scanner", True):
            dataset = source.get("scene_dataset") or {}
            cage_kwargs = scene_props.cage_kwargs_from_dataset(dataset)
            overlay = getattr(self, "_scan", None)
            view_geometry = None
            if overlay is not None:
                view_geometry = overlay.sensor_view_geometry()
            scanner_kwargs: Dict[str, Any] = {
                "sensor_frame": self._sensor_frame(),
                "focus": None,
            }
            if view_geometry is not None:
                scanner_kwargs.update(
                    fov_width_deg=view_geometry.fov_width_deg,
                    fov_height_deg=view_geometry.fov_height_deg,
                    near_mm=view_geometry.dof_min_mm,
                    far_mm=view_geometry.dof_max_mm,
                )
            for name, geometry, _colour, shader in scene_props.build_scanner_prop(
                self.o3d, frames[-1], **scanner_kwargs, **cage_kwargs
            ):
                # Two material families on this assembly. The housings are
                # near-black carbon and anodised alloy, so a fully matte shader
                # collapsed them into one flat silhouette -- a little specular
                # is what separates the hoop, the crossarm plate and the body.
                # The targets stay matte: a highlight on a printed disc reads
                # as a dent.
                shell = name in scene_props.GLOSSY_SCANNER_PROPS
                self._add_material(
                    name,
                    geometry,
                    shader,
                    highlight=(highlight == "scanner" and shader == "defaultLit"),
                    line_width=2.0,
                    matte=(shader == "defaultLit") and not shell,
                    satin=shell,
                )
                # The whole assembly rides on the tool frame: body, lenses, the
                # field-of-view cone, the carbon cage and its marker beads.
                bindings.append((name, len(frames) - 1))
        # Workpiece turntable: drawn when the operator switches the external
        # axis on, so the rotation the part performs is visible as machinery
        # rather than a part that teleports around the floor.
        if (
            self.state.layers.get("turntable", True)
            and getattr(self.state, "turntable_enabled", False)
            and frames
        ):
            pivot = self._turntable_pivot()
            for name, geometry, _colour, shader in scene_props.build_turntable_prop(
                self.o3d, pivot
            ):
                self._add_material(
                    name,
                    geometry,
                    shader,
                    line_width=1.5,
                    matte=(shader == "defaultLit"),
                )
        # Hand-built trajectory (points + polylines). Real geometry rather than
        # an overlay: these live in the world, must be occluded by the machine
        # and must stay put while the camera orbits. Drawn after the machine so
        # the two cyan tones read against the dark grid.
        if self.state.layers.get("path", True):
            for name, geometry, shader in scene_props.build_trajectory_prop(
                self.o3d, getattr(self.state, "trajectory", None)
            ):
                self._add_material(
                    name,
                    geometry,
                    shader,
                    highlight=(highlight == "path" and shader == "defaultUnlit"),
                )
        self.scene.set_background([0.055, 0.062, 0.082, 1.0])
        self.scene.set_lighting(
            self.rendering.Open3DScene.LightingProfile.SOFT_SHADOWS,
            np.array([0.45, -0.65, -0.61], dtype=np.float32),
        )
        # Sparse custom grid replaces Open3D's dense ground plane (heavy moiré).
        self.scene.show_ground_plane(False, self.rendering.Scene.GroundPlane.XY)
        if self.state.layers.get("grid", True):
            self._add_material(
                "__grid__", _grid_lineset(self.o3d),
                "unlitLine", line_width=1.0,
            )
        # Capture the transform table the geometry was built with. From here on
        # a pose change is ``frame_now @ inv(frame_built)`` per object -- no
        # tessellation, no material creation, no scene clearing.
        self._pose_bindings = bindings
        self._tracker_prop_names = tracker_names
        self._workpiece_prop_names = workpiece_names
        try:
            self._pose_ref_frames = [np.asarray(f, dtype=float).copy() for f in frames] or None
            self._pose_ref_inverse = (
                [np.linalg.inv(f) for f in self._pose_ref_frames]
                if self._pose_ref_frames else None
            )
            self._pose_ref_source = self._pose_frame_source()
        except np.linalg.LinAlgError:  # pragma: no cover - degenerate chain
            # Without a usable inverse the next pose change rebuilds instead of
            # moving the links (correct, just slower).
            self._pose_ref_frames = None
            self._pose_ref_inverse = None
            self._pose_ref_source = ""
        if os.environ.get("INSPECT_STUDIO_SCENE_DEBUG", "").strip():
            # A rebuild during a joint drag is the stutter this path exists to
            # avoid: one line per rebuild makes that visible in a log.
            print(
                f"[scene] rebuild: {len(getattr(self, '_added_props', {}) or {})} objects",
                file=sys.stderr,
            )
        self._scene_signature_cache = signature
        # Re-apply the red collision shells if the scene was just rebuilt
        # (URDF reload, layer toggle, ...): establish the transform table
        # first, because the shell geometry is built at the reference pose and
        # then moved by the same per-link delta as the arm.
        self._apply_collision_highlight()

    def _pose_frame_source(self) -> str:
        """Which frame provider :meth:`_current_frames` is using right now.

        The teaching model (standard URDF order) and the planner payload (the
        frozen ``R(q) @ T_origin`` contract) are different conventions, so
        mixing them in one delta would tear the arm apart. The name is stored
        with the transform table and checked before it is reused.

        This must follow the *same* priority as ``_current_frames``: whenever
        URDF kinematics is active the displayed arm is the teaching model, no
        matter whether a frozen timeline frame is installed for its metadata
        and evidence.  Labelling that picture ``payload`` made the transform
        table believe the old convention still owned the arm.
        """
        return "kinematics" if self._using_urdf_kinematics() else "payload"

    def _update_object_transforms(self, setter: Callable[[str, Any], Any]) -> int:
        """Applies the Tracker and workpiece pose deltas to live props.

        Separate from the arm table: fixtures have no link index, and a move
        can happen before any URDF frames exist. A missing prop simply means
        the layer is hidden; the next rebuild records the live name set again.
        """
        moved = 0
        for target, names in (
            ("tracker", getattr(self, "_tracker_prop_names", None) or ()),
            ("workpiece", getattr(self, "_workpiece_prop_names", None) or ()),
        ):
            matrix = self._object_transform(target)
            if np.allclose(matrix, np.eye(4), atol=1e-12) and not names:
                continue
            for name in names:
                try:
                    setter(name, matrix)
                except Exception:  # pragma: no cover - name gone from scene
                    continue
                moved += 1
        return moved

    def _update_pose_transforms(self) -> int:
        """Moves the arm and the scanner to the current joint pose. Returns the
        number of objects moved.

        A pose change used to run all of :meth:`_populate_scene`: clear the
        scene, re-tessellate ~30 URDF primitives plus the ball cage, and create
        a fresh material for every object -- measured at ~29 ms per frame on
        this machine. Worse than the cost, the churn made Filament drop frames:
        a 200-frame drag rendered 50 all-black frames at 900x600 and one in
        sixty at 1440x900, which is what the operator sees as "the screen goes
        black while I drag a joint".

        Nothing is rebuilt here. The geometry was uploaded at a known pose
        (``_pose_ref_frames``), so each object only needs the rigid delta
        ``frame_now @ inv(frame_built)``. Measured cost: 0.16 ms for all 57
        objects, and no black frames in a 60-frame drag.
        """
        scene = getattr(self, "scene", None)
        setter = getattr(scene, "set_geometry_transform", None)
        if setter is None:
            return 0
        # Fixture transforms are independent of the arm chain: they must run
        # even before any frames/bindings exist (and after a preview restores
        # geometry that had been temporarily hidden).
        moved = self._update_object_transforms(setter)
        reference = getattr(self, "_pose_ref_frames", None)
        inverse = getattr(self, "_pose_ref_inverse", None)
        bindings = getattr(self, "_pose_bindings", None) or []
        if reference is None or inverse is None or not bindings:
            return moved
        frames = self._current_frames()
        if not frames:
            return moved
        if len(frames) != len(reference) or self._pose_frame_source() != getattr(
            self, "_pose_ref_source", ""
        ):
            # A different chain (new URDF, a station with another DOF) or a
            # different frame convention invalidates the transform table:
            # rebuild once instead of moving links with a table that no longer
            # describes them.  pump() clears _scene_dirty *before* calling
            # render_scene(), so clearing the cache alone freezes the arm on
            # the old pose for this tick and every tick after it -- the flag
            # has to be re-armed or the rebuild never happens.
            self._scene_signature_cache = None
            self._scene_dirty = True
            return moved
        for name, index in bindings:
            delta = np.asarray(frames[index], dtype=float) @ inverse[index]
            try:
                setter(name, delta)
            except Exception:
                # A bound name that is gone from the scene means the cache no
                # longer describes the scene; drop it and re-arm the repaint
                # (pump() already cleared the flag for this tick).
                self._scene_signature_cache = None
                self._scene_dirty = True
                return moved
            moved += 1
        self._pose_moved = moved
        return moved

    def _scene_focus(self) -> np.ndarray:
        """Workpiece centre used to aim the tool-mounted scanner."""
        # getattr: bare workspaces built by tests skip __init__, and every
        # lazy attribute read on that path has to tolerate its absence.
        bounds = getattr(self, "_imported_bounds", None)
        if bounds is not None:
            low, high = bounds
            return (np.asarray(low) + np.asarray(high)) / 2.0
        workpiece = (self.payload.get("scene_dataset") or {}).get("workpiece") or {}
        vertices = np.asarray(workpiece.get("vertices") or [], dtype=float).reshape(-1, 3)
        if len(vertices):
            return np.mean(vertices, axis=0)
        return np.array([280.0, -180.0, 100.0])

    # ------------------------------------------------------------------
    # Live scan-coverage overlay (T19)
    # ------------------------------------------------------------------
    def _scan_surface(self) -> Tuple[List[Any], List[Any]]:
        """The workpiece currently on screen, as ``(vertices, triangles)``.

        The turntable rotation is applied here, at the source, so every
        consumer -- the coverage overlay, the preview rasterisers and the
        pivot computation -- sees the part exactly where the 3D scene draws it.
        """
        vertices, triangles = self._raw_surface()
        return self._rotate_surface_points(vertices), triangles

    def _sync_scan_geometry(self) -> None:
        """Rebuilds the probe set after an import / replan / layer reset."""
        overlay = getattr(self, "_scan", None)
        if overlay is None:
            return
        vertices, triangles = self._scan_surface()
        overlay.set_geometry(vertices, triangles)
        points = np.asarray(vertices, dtype=float).reshape(-1, 3)
        if len(points):
            low, high = points.min(axis=0), points.max(axis=0)
            self._log_event(
                "INFO",
                f"扫描高亮几何：{len(points)} 顶点 / {len(triangles)} 三角面 · "
                f"包围盒 [{low[0]:.0f},{low[1]:.0f},{low[2]:.0f}] → "
                f"[{high[0]:.0f},{high[1]:.0f},{high[2]:.0f}] · "
                f"采样 {getattr(overlay.probes, 'size', 0)} 点",
                source="scan",
            )
        obstacles = (self.payload.get("scene_dataset") or {}).get("obstacles") or []
        overlay.set_occluders(
            [
                (obstacle.get("vertices") or [], obstacle.get("triangles") or [])
                for obstacle in obstacles
                if obstacle.get("triangles")
            ]
        )
        self._scan_mesh = None
        self._scan_mesh_key = (0, 0)
        self._scan_last_pose = None
        self._scan_refined_pose = None

    def _scan_active(self) -> bool:
        overlay = getattr(self, "_scan", None)
        return bool(
            overlay is not None
            and overlay.available
            and self.state.layers.get("scan_coverage", True)
        )

    def _scan_percent_text(self) -> str:
        """Compact status-bar form of the coverage readout."""
        if not getattr(self, "state", None) or not self.state.layers.get(
            "scan_coverage", True
        ):
            return "关"
        result = getattr(self, "_scan_result", None)
        if result is None:
            return "—"
        if not result.available:
            return "不可用"
        return f"{result.percent:.1f}%"

    def _note_scan_result(self, result: Any) -> None:
        """Logs coverage *transitions*, not every evaluation.

        The fast tier re-evaluates ~20 times a second during a drag; one line
        per evaluation would push every other message out of an 800-entry
        buffer in under a minute.  A change of half a percent, or of the
        dominant rejection reason, is what the operator can actually act on.
        """
        reasons = getattr(result, "reasons", None) or {}
        top = next(iter(reasons), "")
        bucket = (round(float(result.percent), 1), str(top))
        if bucket == getattr(self, "_scan_log_bucket", None):
            return
        self._scan_log_bucket = bucket
        summary = _scan_reason_text(result).replace("遮挡判定：", "")
        self._log_event(
            "WARN" if result.percent <= 0.0 and reasons else "DEBUG",
            f"覆盖率 {result.percent:.1f}%"
            f"（采样 {result.covered}/{result.total}）· {summary}",
            source="scan",
        )

    def _scan_tool_frame(self) -> Optional[np.ndarray]:
        """World frame the scanner measures in (sensor frame), or ``None``.

        Kept under the historical name for the tests and callers; the value
        is the exact sensor frame the planner evaluates -- the URDF flange
        frame composed with ``flange_to_sensor``, or the payload's last link
        frame which already carries that transform.
        """
        return self._sensor_frame()

    def _scan_trace(self, reason: str, overlay: Any) -> None:
        """One-shot stderr note for why the overlay is idle.

        A highlight that silently never appears is the worst failure mode for
        this feature, so the *first* reason per process is printed when
        ``INSPECT_STUDIO_SCAN_DEBUG`` is set. Nothing is printed by default:
        this runs once per frame.
        """
        if not os.environ.get("INSPECT_STUDIO_SCAN_DEBUG", "").strip():
            return
        seen = getattr(self, "_scan_traced", None)
        if seen is None:
            seen = self._scan_traced = set()
        if reason in seen:
            return
        seen.add(reason)
        available = getattr(overlay, "available", None)
        probes = getattr(getattr(overlay, "probes", None), "size", None)
        print(
            f"[scan] idle: {reason} available={available} probes={probes} "
            f"layer={self.state.layers.get('scan_coverage')} "
            f"error={getattr(overlay, 'error', '')!r}",
            file=sys.stderr,
        )

    def _update_scan_overlay(self, now: Optional[float] = None) -> bool:
        """Re-evaluates the mask when the tool moved. Returns True on a change.

        Called once per frame from :meth:`pump` (never from a DPG callback) so
        the kernel call and the numpy work stay on the render thread. The pose
        is quantised to 0.1 mm, which keeps a drag to ~20 evaluations/s while
        the colours still track the arm.
        """
        if getattr(self, "_timeline_frame", None) is not None:
            # Native timeline evidence is immutable and authoritative. The
            # legacy overlay remains compatibility-only and must not diverge.
            self._scan_trace("native-timeline-authoritative", getattr(self, "_scan", None))
            return False
        overlay = getattr(self, "_scan", None)
        if overlay is None or not self._scan_active():
            self._scan_trace("inactive", overlay)
            return False
        if not overlay.geometry_ready:
            self._scan_trace("no-geometry", overlay)
            return False
        frame = self._scan_tool_frame()
        if frame is None:
            self._scan_trace("no-tool-frame", overlay)
            return False
        stamp = time.perf_counter() if now is None else float(now)
        key = scan_coverage.ScanOverlay.pose_key(frame)
        moved = key != self._scan_last_pose
        if moved:
            if (stamp - self._scan_last_tick) < _SCAN_MIN_INTERVAL_S:
                return False  # throttle: this frame keeps the previous colours
            result = overlay.update(frame, depth_occlusion=False)
            self._scan_last_pose = key
        else:
            if self._scan_refined_pose == key or not overlay.refine_useful:
                return False
            if (stamp - self._scan_last_tick) < _SCAN_SETTLE_S:
                return False  # still moving (or just stopped): keep the fast tier
            result = overlay.update(frame, depth_occlusion=True)
            self._scan_refined_pose = key
        self._scan_last_tick = stamp
        if os.environ.get("INSPECT_STUDIO_SCAN_DEBUG", "").strip():
            self._scan_debug_count = getattr(self, "_scan_debug_count", 0) + 1
            if self._scan_debug_count <= 3:
                print(
                    f"[scan] pose={np.round(frame[:3, 3], 1).tolist()} "
                    f"zaxis={np.round(frame[:3, 2], 2).tolist()} "
                    f"ratio={result.ratio:.4f} probes={result.total} "
                    f"reasons={list(result.reasons.items())[:3]}",
                    file=sys.stderr,
                )
        if not result.available:
            self._scan_result = result
            if result.detail != self._scan_last_detail:
                self._scan_last_detail = result.detail
                print(
                    f"[studio] scan overlay unavailable: {result.detail}",
                    file=sys.stderr,
                )
            return False
        self._scan_last_detail = ""
        self._scan_result = result
        self._note_scan_result(result)
        self._apply_scan_colors(result)
        return True

    def _apply_scan_colors(self, result: scan_coverage.ScanResult) -> None:
        """Writes the coverage colours onto the mesh the viewport will draw."""
        overlay = getattr(self, "_scan", None)
        if overlay is None:
            return
        vertices, triangles = overlay.display_mesh()
        if vertices is None or triangles is None or len(triangles) == 0:
            return
        key = (int(len(vertices)), int(len(triangles)))
        mesh = self._scan_mesh
        if mesh is None or key != self._scan_mesh_key or len(mesh.vertices) != key[0]:
            # Topology changed (first evaluation, or the mesh was subdivided
            # because it was too coarse to resolve the boundary): rebuild once.
            mesh = visualizer._make_mesh(
                self.o3d, vertices, triangles, scan_coverage.COLOR_UNSCANNABLE
            )
            self._scan_mesh = mesh
            self._scan_mesh_key = key
        else:
            # Same topology but a moved part (turntable / fixture pose): the
            # cached mesh must follow the new vertices or the coloured surface
            # stays behind while the plain workpiece moves.  Recompute the
            # normals too: Open3D caches them at construction, so a rotated
            # part kept the old lighting while the highlight moved to the new
            # pose (iteration 5).
            try:
                mesh.vertices = self.o3d.utility.Vector3dVector(
                    np.asarray(vertices, dtype=float).reshape(-1, 3)
                )
                compute_normals = getattr(mesh, "compute_vertex_normals", None)
                if compute_normals is not None:
                    compute_normals()
            except Exception:  # pragma: no cover - immutable fallback mesh
                pass
        codes = getattr(result, "reason_codes", None)
        colors = None
        if bool(getattr(self.state, "scan_reason_colors", False)) and codes is not None:
            # Explicit diagnostic mode: colour every display vertex by its
            # rejection reason.  Never the default (iteration 2) -- the scan
            # highlight must only mark the measurable surface unless an
            # operator asks for the "why not" map.
            colors = scan_coverage.vertex_colors_by_reason(result.coverage, codes)
        if colors is None:
            colors = scan_coverage.vertex_colors(result.coverage)
        if len(colors) != key[0]:
            # Defence in depth: a mismatched colour array would raise inside
            # Open3D and take the whole viewport down.
            return
        mesh.vertex_colors = self.o3d.utility.Vector3dVector(colors)
        self._scene_dirty = True
        # When nothing else changed, swap the recoloured mesh into the live
        # scene *in place*. Forcing ``_populate_scene`` here re-tessellated the
        # arm, cage and part on every coverage evaluation (~25/s during a
        # drag) -- that full rebuild was the dominant stutter source.
        try:
            signature_stale = (
                getattr(self, "_scene_signature_cache", None)
                != self._scene_signature()
            )
        except Exception:  # partially built workspace (tests)
            signature_stale = True
        if not signature_stale and self._scan_active():
            slot = (
                "__imported_part__" if self._imported_mesh is not None else "workpiece"
            )
            if slot == "__imported_part__":
                visible = self.state.layers.get("workpiece", True)
            else:
                group = _layer_group(slot)
                visible = bool(group) and self.state.layers.get(group, True)
            if visible:
                scene = getattr(self, "scene", None)
                if scene is not None:
                    try:
                        scene.remove_geometry(slot)
                    except Exception:  # pragma: no cover - first paint
                        pass
                self._add_material(
                    slot,
                    mesh,
                    highlight=(
                        studio_state.selected_layer(self.state) == "workpiece"
                    ),
                    matte=True,
                )

    def _reset_scan_overlay(self) -> None:
        """Rebuilds the kernel objects after a fidelity/sensor change."""
        self._scan = scan_coverage.ScanOverlay(
            str(self.payload.get("sensors_json") or ""),
            str(self.payload.get("fidelity_json") or ""),
            str(self.payload.get("fidelity_level") or "mid"),
        )
        self._sync_scan_geometry()

    def _set_scene_camera(self) -> None:
        """Aim the offscreen camera with a continuous, non-collinear up axis.

        ``up`` is the world-Z projection onto the plane perpendicular to the
        eye-to-centre axis (see :func:`_scene_camera_up`). Unlike the old
        threshold switch it is a smooth function of yaw and pitch, so dragging
        across a pole never changes roll in a single frame. ``dot(view, up)``
        is zero at every reachable angle, so the lookAt basis stays well
        conditioned and Filament never emits an all-black frame.

        This method only calls ``setup_camera`` on the renderer created in
        ``__init__``. It never replaces or rebuilds the renderer, including on
        black frames or render exceptions (see :meth:`_safe_render`).
        """
        # Every entry point (drag, wheel, focus, part fit, preset, watchdog)
        # passes through here.  Sanitising right before the native call is the
        # last line of defence against a NaN / unbounded yaw reaching Filament.
        self._sanitize_camera()
        direction = _scene_view_direction(self._yaw, self._pitch)
        eye = self._center + self._distance * direction
        up = _scene_camera_up(self._yaw, self._pitch)
        self.renderer.setup_camera(
            _SCENE_FOV_DEG, self._center, eye, up, 1.0, 20000.0
        )

    @staticmethod
    def _blank_frame(rgb: Any) -> bool:
        """Detects the Vulkan/Filament all-black frame that used to stick."""
        array = np.asarray(rgb)
        if array.ndim < 3 or array.size == 0:
            return True
        return float(np.mean(array[:, :, :3])) < 1.5

    @staticmethod
    def _placeholder_frame() -> np.ndarray:
        """Plain background, used until the first complete frame arrives.

        Showing the damaged buffer instead is what the operator sees as a
        black hole cut into the workcell: the top of the picture is missing
        while the bottom looks normal.  An empty viewport is unambiguous --
        "nothing has been painted yet" -- and it lasts a single tick in
        practice, because the paint is re-armed for the next one.
        """
        frame = np.empty((_SCENE_H, _SCENE_W, 3), dtype=np.uint8)
        frame[:, :] = np.asarray(_SCENE_BG_RGB, dtype=np.uint8)
        return frame

    def _claim_gpu_read(self) -> bool:
        """Reserves the single ``render_to_image`` slot allowed per pump tick.

        The budget exists for Filament's Vulkan read-back, which tears more the
        more reads share a DPG frame (measured on the reference host: 1% / 32%
        / 55% / 66% damaged at 1/2/3/4 reads per frame).  The OpenGL backend
        selected by ``run_studio`` has a synchronous read-back
        (``sim/render_backend.py``), so the budget is bypassed there: a tick
        may read the canvas *and* the previews, and uploads share the tick.
        On Vulkan, callers that cannot get a slot must defer, never read
        anyway.  The counter is reset at the top of pump().  Bare test
        workspaces carry no ``_render_backend`` attribute and keep the budget.
        """
        if bool(getattr(self, "_render_backend", False)):
            return True
        # The budget is a *pump-tick* constraint. Direct calls outside pump
        # (headless snapshots, unit tests) have no tick boundary and are not
        # competing with another read in the same DPG frame, so they are
        # unmetered. ``None`` means "no tick in progress".
        if getattr(self, "_gpu_reads_this_tick", None) is None:
            return True
        used = int(self._gpu_reads_this_tick)
        if used >= 1:
            return False
        self._gpu_reads_this_tick = used + 1
        return True

    def _grab_frame(self, *, claim: bool = True) -> Optional[np.ndarray]:
        """Returns the current frame as ``H x W x 3``, or ``None`` on failure."""
        if claim and not self._claim_gpu_read():
            return None
        try:
            raw = self.renderer.render_to_image()
        except Exception:  # pragma: no cover - environmental renderer failure
            return None
        if raw is None:
            return None
        try:
            array = np.asarray(raw)
        except Exception:  # pragma: no cover - malformed renderer output
            return None
        if array.ndim < 3 or array.size == 0:
            return None
        # ``np.asarray`` already produces a fresh array that owns its copy of
        # the renderer's buffer (and keeps that buffer alive through ``.base``),
        # so an RGB read-back can be returned as-is. Only a wider buffer needs
        # the extra copy to drop its alpha/other channels.
        frame = array[:, :, :3]
        return frame if frame.flags.c_contiguous else np.ascontiguousarray(frame)

    @staticmethod
    def _unlit_fraction(rgb: Any) -> float:
        """Share of pixels with no light at all in *any* channel.

        Sampled every fourth row and column: a damaged read-back loses whole
        bands of rows, so a coarse grid gives the same answer for ~60 us
        instead of ~1.4 ms per paint at 1440x900.
        """
        array = np.asarray(rgb)
        if array.ndim < 3 or array.size == 0:
            return 1.0
        sample = array[::4, ::4, :3]
        return float(np.mean(np.max(sample, axis=2) < 3))

    def _frame_problem(self, rgb: Any) -> str:
        """``""`` when the frame is complete, otherwise what is wrong with it.

        Two failure modes, and they need different tests:

        ``black``
            The whole buffer is empty -- the lost frame T23 already handled.
        ``torn``
            Only *part* of the buffer was written. Filament's read-back can
            come back with a band of zeros at the top while the rest of the
            image is correct (measured on the reference cell: rows 0-535 zero,
            rows 536-899 the real scene). That is exactly the operator report
            "after moving the joints the canvas is mostly black", and the mean
            test passes it because the visible band lifts the average well
            above 1.5 -- so it used to be uploaded as if it were a real frame.

        Pure black is not a colour this scene can produce: the background is
        (10, 14, 23) after tone mapping and the darkest material renders near
        (40, 44, 50). A pixel whose brightest channel is below 3 therefore
        means "nothing was written here", never "this surface is black".
        """
        if self._blank_frame(rgb):
            return "black"
        unlit = self._unlit_fraction(rgb)
        if unlit > _MAX_UNLIT_FRACTION:
            return f"torn {unlit:.0%}"
        return ""

    def _navigation_frame(self) -> np.ndarray:
        """A CPU wireframe of the workcell drawn from the *live* camera.

        This is the canvas' last line of defence.  The GPU read-back failure
        measured on the reference machine is process-wide and irreversible,
        and keeping the last complete frame on screen is exactly what the
        operator reported as "旋转 / 缩放 / 平移用了几次就不动了".  Drawing
        the cached world-space bounding boxes through the same pinhole model
        the gizmo uses produces a picture that changes on *every* gesture, so
        navigation can never look frozen again.

        The frame keeps the full render size, so the gizmo, the 2D overlays,
        picking and the existing texture upload all stay in their normal
        coordinate system. PIL is already a project dependency; the whole
        draw is a couple of milliseconds and touches no GPU state.
        """
        try:
            from PIL import Image, ImageDraw, ImageFont

            image = Image.new("RGB", (_SCENE_W, _SCENE_H), _SCENE_BG_RGB)
            draw = ImageDraw.Draw(image)
            yaw = float(getattr(self, "_yaw", -0.85))
            pitch = float(getattr(self, "_pitch", 0.42))
            distance = float(getattr(self, "_distance", 2250.0))
            center = np.asarray(getattr(self, "_center", _CENTER), dtype=float)
            direction = _scene_view_direction(yaw, pitch)
            eye = center + distance * direction
            camera = tool_gizmo.GizmoCamera.from_eye(
                eye,
                center,
                _scene_camera_up(yaw, pitch),
                _SCENE_FOV_DEG,
                _SCENE_W,
                _SCENE_H,
            )
            limit = 8.0 * max(_SCENE_W, _SCENE_H)

            def segment(a: Sequence[float], b: Sequence[float],
                        colour: Tuple[int, int, int], width: int = 1) -> None:
                pixels, visible = camera.project([a, b])
                if not bool(np.all(visible)):
                    return
                x0, y0 = float(pixels[0][0]), float(pixels[0][1])
                x1, y1 = float(pixels[1][0]), float(pixels[1][1])
                if not all(
                    math.isfinite(v) and abs(v) < limit
                    for v in (x0, y0, x1, y1)
                ):
                    return
                draw.line((x0, y0, x1, y1), fill=colour, width=width)

            grid_colour = (44, 58, 74)
            span, step = 1600.0, 200.0
            for index in range(-int(span / step), int(span / step) + 1):
                value = float(index * step)
                segment((value, -span, 0.0), (value, span, 0.0), grid_colour)
                segment((-span, value, 0.0), (span, value, 0.0), grid_colour)

            boxes = getattr(self, "_prop_boxes", None) or {}
            for name, box in boxes.items():
                try:
                    low = np.asarray(box[0], dtype=float).reshape(3)
                    high = np.asarray(box[1], dtype=float).reshape(3)
                except Exception:  # pragma: no cover - malformed cache entry
                    continue
                if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
                    continue
                colour = _navigation_colour(name)
                xs = (float(low[0]), float(high[0]))
                ys = (float(low[1]), float(high[1]))
                zs = (float(low[2]), float(high[2]))
                corners = [(x, y, z) for x in xs for y in ys for z in zs]
                for i, j in _BOX_EDGES:
                    segment(corners[i], corners[j], colour)

            # PIL's built-in font is ASCII-only; the Chinese explanation lives
            # in the status hint and the console, both of which use the CJK
            # font the rest of the UI already loads.
            label = "WIREFRAME NAVIGATION - 3D READ-BACK OFFLINE"
            font = ImageFont.load_default()
            try:
                bounds = draw.textbbox((0, 0), label, font=font)
                tw, th = bounds[2] - bounds[0], bounds[3] - bounds[1]
            except Exception:  # pragma: no cover - older Pillow
                tw, th = 8 * len(label), 12
            pad = 10
            draw.rectangle(
                (pad, pad, pad * 3 + tw, pad * 3 + th),
                fill=(22, 27, 36),
                outline=(224, 168, 78),
            )
            draw.text((pad * 2, pad * 2), label, fill=(240, 196, 120), font=font)
            # ``np.asarray(PIL.Image)`` is read-only, and the 2D overlays blend
            # into the canvas in place (``_paint_region``).  Hand them a
            # writable copy, exactly like a GPU read-back.  Before this, every
            # wireframe tick raised "assignment destination is read-only" in
            # the pump and the fallback path never produced a frame.
            return np.array(image, dtype=np.uint8)
        except Exception:  # pragma: no cover - always keep a paintable frame
            return self._placeholder_frame()

    def _safe_navigation_render(self) -> np.ndarray:
        """Paint the CPU wireframe; probe the GPU once per recovery window.

        While the wireframe owns the canvas, no ``render_to_image`` call is
        made except the periodic probe. That both keeps the UI cheap and gives
        the driver an idle window in which it may recover; a complete read-back
        switches straight back to the real 3D view.
        """
        now = time.perf_counter()
        if now - getattr(self, "_nav_probe_at", 0.0) >= _NAV_RECOVERY_PROBE_S:
            self._nav_probe_at = now
            probe = self._grab_frame()
            if probe is not None and not self._frame_problem(probe):
                self._nav_fallback = False
                self._damage_streak = 0
                self._damage_since = 0.0
                self._last_good_scene = probe
                self._last_good_scene_at = now
                self._last_frame_problem = ""
                self._frame_current = True
                self._frame_placeholder = False
                self._status_hint = "3D 渲染读回已恢复，已切回实时画面"
                self._log_render_health("INFO", self._status_hint)
                return probe
        frame = self._navigation_frame()
        self._frame_current = True
        self._frame_placeholder = False
        self._last_frame_problem = ""
        return frame

    def _safe_render(self) -> np.ndarray:
        """Render the current scene. The renderer is never replaced at runtime.

        The offscreen renderer is created once in :meth:`__init__` and lives
        for the whole GUI session. Machine-level reproduction showed that
        *any* runtime destruction of an Open3D 0.20.0 OffscreenRenderer aborts
        this process with a Filament ``destroy`` precondition failure --
        even when the old scene is cleared first (the material merely changes
        from unlitBackground to defaultLit). So there is deliberately no
        rebuild path at all, not even on an exception.

        Every attempt is validated by :meth:`_frame_problem`; a damaged one is
        never handed to the canvas.  The failure is a read-back artefact, not a
        scene state, so the scene is left untouched and the paint is simply
        retried on the next tick (:data:`_DAMAGE_RETRY_TICKS`) once the
        immediate retry budget is spent.  Spending the budget across time
        rather than inside one millisecond is what keeps the canvas moving:
        consecutive attempts in one paint are correlated, consecutive ticks
        are not (see :data:`_RENDER_ATTEMPTS` for the measured rates).

        Until a complete frame exists the canvas shows the plain background
        instead of the damaged buffer -- a half-written picture is what the
        operator reported as "the canvas is mostly black", and an empty
        background at least reads as "not painted yet".

        ``_renderer_rebuilds`` stays at 0 for diagnostic visibility;
        ``_render_retries`` / ``_render_damaged`` / ``_render_stale`` count
        paints that needed a retry, reads that came back damaged, and paints
        that had to keep the previous frame.
        """
        self._render_paints = getattr(self, "_render_paints", 0) + 1
        self._frame_placeholder = False
        # Do not let a stale fallback frame inherit the current gizmo.  This is
        # set back to True only after a complete read-back succeeds below.
        self._frame_current = False
        if getattr(self, "_nav_fallback", False):
            # The GPU read-back is dead for this process.  Hand the canvas a
            # CPU wireframe instead of the stale last-good picture: it is
            # rebuilt from the live camera, so a gesture always changes it.
            return self._safe_navigation_render()
        fallback: Optional[np.ndarray] = None
        problem = "no-frame"
        previous = ""
        # A long damaged streak means the read-back is stuck, not merely flaky:
        # two attempts per paint doubled the cost of a frame that produced
        # nothing (measured 160-250 ms), which is what made the whole UI feel
        # frozen.  Drop to one attempt until the watchdog recovers a frame.
        orbiting = bool(getattr(self, "_canvas_fast", False))
        attempts = (
            1
            if (
                orbiting
                or int(getattr(self, "_damage_streak", 0)) > _DAMAGE_HEALTH_THRESHOLD
            )
            else _RENDER_ATTEMPTS
        )
        for attempt in range(1, attempts + 1):
            rgb = self._grab_frame()
            if rgb is None:
                continue
            fallback = rgb
            problem = self._frame_problem(rgb)
            if not problem:
                if attempt > 1:
                    self._render_retries = getattr(self, "_render_retries", 0) + 1
                    self._log_event(
                        "WARN",
                        f"第 {attempt} 次渲染才拿到完整帧（前一次：{previous}），"
                        f"累计重试 {self._render_retries} 次",
                        source="render",
                    )
                    self._last_frame_problem = ""
                self._damage_streak = 0
                self._damage_since = 0.0
                self._render_health_warned = False
                self._last_good_scene = rgb
                self._last_good_scene_at = time.perf_counter()
                self._frame_current = True
                return rgb
            previous = problem
            self._render_damaged = getattr(self, "_render_damaged", 0) + 1
            self._last_damage_at = time.perf_counter()
        # Every attempt was damaged.  Keep the last complete frame: a stale
        # picture of the real scene beats a half-written one, and the operator
        # can still act on it.
        streak = int(getattr(self, "_damage_streak", 0))
        if streak == 0:
            self._damage_since = time.perf_counter()
        self._damage_streak = streak + 1
        self._last_damage_at = time.perf_counter()
        if problem != getattr(self, "_last_frame_problem", ""):
            self._last_frame_problem = problem
            self._log_event(
                "WARN",
                f"渲染帧损坏（{problem}），已保留上一帧完整画面",
                source="render",
            )
        if self._damage_streak <= _DAMAGE_RETRY_TICKS:
            # Ask the pump for another paint: the read-back is worth retrying a
            # few milliseconds later, not in the same millisecond.
            self._scene_dirty = True
        else:
            self._render_stale = getattr(self, "_render_stale", 0) + 1
        if self._last_good_scene is not None:
            # The cached image is a coherent picture of the previous scene and
            # camera.  Keep it intact, but mark it stale so render_scene does
            # not draw a gizmo projected with the newer camera/pose.
            self._frame_current = False
            return self._last_good_scene
        # Nothing complete exists yet (first paint of a struggling session).
        self._frame_placeholder = True
        self._frame_current = False
        return self._placeholder_frame()

    def _render_scene_failed(self, exc: BaseException) -> np.ndarray:
        """Keeps the session alive when the scene graph cannot be rebuilt.

        A scene builder must not be able to end the session. Before this guard
        one bad material attribute propagated out of ``pump()``, the workspace
        declared itself "degraded", and the launcher exited with code 2: a
        cosmetic defect took the operator's whole session with it, including
        the plan they had just reviewed.

        The last coherent frame stays on the canvas, a structured error with a
        stable code is recorded once per distinct failure, and the next
        structural change retries the rebuild. The stale flag matters: the
        picture on screen no longer belongs to the current state, so the gizmo
        is not composited on top of it.
        """
        key = (type(exc).__name__, str(exc))
        if key != getattr(self, "_scene_error_key", None):
            self._scene_error_key = key
            report = getattr(self, "_report_error", None)
            if report is not None:
                report(
                    studio_errors.error_from_exception(
                        exc,
                        code="SCENE-REBUILD",
                        traceback_text=traceback.format_exc(),
                    ),
                    source="render",
                )
            refresh = getattr(self, "_refresh_labels", None)
            if refresh is not None:
                refresh()
        self._frame_current = False
        previous = getattr(self, "_last_good_scene", None)
        if previous is not None:
            return previous
        self._frame_placeholder = True
        return self._placeholder_frame()

    @staticmethod
    def _downscale_canvas(rgb: np.ndarray, scale: float) -> np.ndarray:
        """Box-filters the rendered canvas for the interactive texture.

        For an integer factor PIL's ``reduce`` *is* a box filter and runs in
        0.7 ms at 2x, where ``resize(BILINEAR)`` costs 4-6 ms for the same
        pixels. Any other scale falls back to a bilinear resize. A box filter
        matters: stride decimation makes the thin grid and trajectory lines
        break into dashes as the camera moves, which reads as a rendering bug
        rather than as a temporary quality tier.
        """
        height, width = rgb.shape[:2]
        factor = max(1, int(round(1.0 / float(scale)))) if scale > 0 else 1
        target = (
            max(1, int(round(width * float(scale)))),
            max(1, int(round(height * float(scale)))),
        )
        from PIL import Image

        image = Image.fromarray(np.ascontiguousarray(rgb))
        if factor >= 2 and (width, height) == (target[0] * factor, target[1] * factor):
            return np.asarray(image.reduce(factor), dtype=np.uint8)
        resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR", 2)
        return np.asarray(image.resize(target, resample), dtype=np.uint8)

    def _upload_canvas(self, rgb: np.ndarray) -> None:
        """Pushes one painted frame into whichever canvas texture is active.

        The image widget stretches each texture to its own rectangle, so
        swapping between the full-size and the half-size texture changes only
        sharpness -- never the picture's composition, and never any pixel
        coordinate: picking, the gizmo camera and the canvas mapping all keep
        working in full-render space regardless of what was uploaded.
        """
        scale = float(getattr(self, "_canvas_scale", 1.0))
        payload: Optional[np.ndarray] = None
        tag = _SCENE_TEXTURE
        if 0.0 < scale < 0.999:
            try:
                payload = _texture_data(self._downscale_canvas(rgb, scale))
                tag = _CANVAS_FAST_TEX
            except Exception:  # pragma: no cover - depends on PIL availability
                # The tier is an optimisation; never let it cost a frame. Drop
                # to full quality for the rest of the interaction instead.
                self._canvas_scale = 1.0
                self._canvas_fast = False
                payload = None
        if payload is None:
            tag = _SCENE_TEXTURE
            payload = _texture_data(rgb)
        if tag == _CANVAS_FAST_TEX and len(payload) != _INTERACT_W * _INTERACT_H * 4:
            # DPG textures are fixed-size: a payload that does not match would
            # raise out of pump(), and an exception there ends the session with
            # exit 2. The tier is optional, so drop it instead.
            tag = _SCENE_TEXTURE
            payload = _texture_data(rgb)
            self._canvas_scale = 1.0
            self._canvas_fast = False
        try:
            self.dpg.set_value(tag, payload)
        except Exception:
            # DPG textures are fixed-size: a payload/tag mismatch raises a
            # native exception.  That used to escape pump() and end the whole
            # session with exit 2 (see the loop guard in run_studio).  Fall
            # back to the full-size texture, and if even that fails simply
            # skip this frame -- a missing frame is recoverable, a dead render
            # loop is not.
            self._canvas_scale = 1.0
            self._canvas_fast = False
            self._canvas_texture = _SCENE_TEXTURE
            tag = _SCENE_TEXTURE
            try:
                payload = _texture_data(rgb)
                self.dpg.set_value(tag, payload)
            except Exception:  # pragma: no cover - driver dependent
                return
        if getattr(self, "_canvas_texture", _SCENE_TEXTURE) == tag:
            return
        configure = getattr(self.dpg, "configure_item", None)
        try:
            if configure is None:
                raise RuntimeError("configure_item unavailable")
            configure("scene_image", texture_tag=tag)
        except Exception:  # pragma: no cover - depends on DPG build
            # No runtime swap on this build: stay on the full texture and stop
            # asking for the tier, so the canvas keeps updating correctly.
            self._canvas_scale = 1.0
            self._canvas_fast = False
            self._canvas_texture = _SCENE_TEXTURE
            if tag != _SCENE_TEXTURE:
                self.dpg.set_value(_SCENE_TEXTURE, _texture_data(rgb))
            return
        self._canvas_texture = tag

    def render_scene(self, defer_present: bool = False) -> np.ndarray:
        try:
            self._populate_scene()
        except Exception as exc:  # pragma: no cover - depends on scene state
            return self._render_scene_failed(exc)
        # A successful rebuild clears the dedupe key: the same failure later,
        # after the operator changed something else, is news again.
        self._scene_error_key = None
        # Rebuilds happen only on a structural change; a joint move lands here
        # as a handful of matrix updates on geometry that is already uploaded.
        self._update_pose_transforms()
        self._set_scene_camera()
        # The manipulator is composited into the pixels, not added as geometry:
        # it must stay visible while buried inside the scanner housing, and an
        # overlay here also reaches the headless snapshot export.  It is only
        # composited when the read-back belongs to this scene/camera state;
        # stale fallback frames must remain a coherent scene without a current
        # gizmo drawn on top.
        rgb = self._safe_render()
        if not getattr(self, "_frame_placeholder", False):
            if getattr(self, "_frame_current", False):
                frame = self._gizmo_frame()
                if frame is not None:
                    camera = self._gizmo_camera()
                    rgb = self._compose_gizmo(rgb, frame, camera)
                    self._gizmo_last_frame = np.asarray(frame).copy()
                    self._gizmo_last_camera = camera
            elif getattr(self, "_gizmo_last_frame", None) is not None:
                # Damaged read-back: the canvas still shows the last complete
                # picture. Draw the gizmo at the pose that picture belongs to,
                # so the manipulator stays on screen *and* stays attached to
                # the arm instead of blinking out on every bad read.
                frame = self._gizmo_last_frame
                camera = self._gizmo_last_camera
                if getattr(self, "_gizmo_drag", None) is not None:
                    # During a grab the handle must follow the cursor. A
                    # cached-pose handle would freeze on a damaged frame and
                    # read as "the gizmo stopped responding" -- worse than the
                    # slight offset from the older arm picture behind it.
                    live = self._gizmo_frame()
                    if live is not None:
                        frame = live
                        camera = self._gizmo_camera()
                rgb = self._compose_gizmo(rgb, frame, camera)
        # Layered on top of the manipulator: the selection brackets and the
        # navigation cube are 2D decorations in canvas pixel space, exactly like
        # the gizmo, so they survive into headless snapshots and never move with
        # the renderer's own camera state.
        rgb = self._compose_overlays(rgb)
        if defer_present:
            # Interactive frame: hand the picture to the next tick so this one
            # stays short enough for the read-back to survive it.
            self._present_canvas(rgb)
        else:
            self._upload_canvas(rgb)
        return rgb

    def _present_canvas(self, rgb: np.ndarray) -> None:
        """Holds a painted frame until a tick that does no read-back shows it.

        This staging is for the Vulkan backend only: ``run_studio`` selects
        Filament's OpenGL backend (``sim/render_backend.py``) and then uploads
        in the same tick (`_render_backend`).  It remains as the mitigation
        for builds where OpenGL cannot be selected.

        This is the fix for the whole "the canvas freezes while I drag a joint"
        family of reports, and it is a timing fix, not a rendering one.

        Measured on the reference cell (1440x900, full workcell), forcing one
        repaint per tick with nothing moving -- so only the tick length varies:

        ============  =========
        tick          read-back
        ============  =========
        41-49 ms      0 damaged in 40
        60 ms         4 in 40
        77 ms         35 in 40
        86 ms+        40 in 40 (all black)
        ============  =========

        A black read is not a rendering failure: the scene is fine on the next
        shorter tick. It is Filament's read-back losing its buffer when the next
        request arrives too late after the previous one, and the share of lost
        frames grows monotonically with that gap.

        The pre-split pipeline had exactly the wrong shape for that curve: one
        tick did the render (21 ms), the 5 MB float texture pack (4 ms), the
        upload (3 ms) and the gizmo composite (4 ms), i.e. 30-35 ms of work
        *plus* a retry render whenever the read came back damaged -- which made
        the tick 63-68 ms, which is the 100% band. The retry then always failed
        too, so the canvas kept the old picture: 15 paints/s, 30 renders/s,
        0 new frames. That is what the operator sees as a frozen viewport.

        Splitting the work is what escapes the feedback loop: the paint tick
        renders and reads back (25 ms, the 0% band) and only *stashes* the
        finished picture, and the next tick spends its 10 ms on the pack and
        the upload without touching the renderer. Both ticks stay under the
        cliff, so the reads are complete, so there is no retry, so the ticks
        stay short.

        The cost is one tick of latency (25 ms) on the canvas -- imperceptible
        next to the 60 ms+ of a single retried paint -- and a 3.9 MB copy, which
        is the price of not aliasing the renderer's buffer.
        """
        if bool(getattr(self, "_render_backend", False)):
            # OpenGL read-back is synchronous: present in the same tick.  The
            # staged upload exists only to survive the Vulkan read-back
            # failure, and would just add a frame of latency here.
            self._upload_canvas(rgb)
            return
        self._pending_upload = np.array(rgb, dtype=np.uint8, copy=True)

    def _queue_previews(self) -> None:
        """Requests a camera-preview refresh from the main render loop.

        DPG callbacks must never touch the GPU renderer: teardown flushes
        queued callbacks on an unadopted thread.  Deferring here keeps every
        ``render_to_image`` call inside :meth:`pump`.  The queue is an ordered
        list so a burst of pose events coalesces into one slice per open
        window, and the two Tracker feeds are always painted first -- the
        operator needs those to judge a pose change, not the point cloud.
        """
        self._previews_dirty = True
        pending = getattr(self, "_previews_pending", None)
        if pending is None:
            pending = self._previews_pending = []
        view_windows = getattr(self, "view_windows", {}) or {}
        names = studio_state.VIEW_NAMES
        if getattr(self, "_gizmo_drag", None) is not None:
            # A gizmo drag already pays for an IK solve and a 1440x900 canvas
            # repaint on the same tick. Four extra 640x400 camera reads are
            # what made the manipulator stutter; the stereo pair is all the
            # operator needs to judge the move, Scanner feeds catch up after
            # the button is released.
            names = ("tracker_left", "tracker_right")
        for name in names:
            if view_windows.get(name) and name not in pending:
                pending.append(name)

    def _render_camera_frame(
        self,
        pose: Mapping[str, Any],
        fov_deg: float,
        geometry: Optional[Mapping[str, Any]] = None,
        fringe: bool = False,
        hide_prefix: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Renders the actual planner scene through one camera pose.

        ``hide_prefix`` temporarily removes the props whose name starts with it
        (``tracker_`` / ``scanner_``). A sensor preview is rendered with the
        camera sitting *inside* its own housing, so without this the Tracker
        feeds showed a purple gradient -- the inside of the head -- instead of
        the workcell, and the scanner feed showed its own field-of-view cone.
        For the Tracker pair the Scanner's measurement volume is hidden too:
        it is a planning aid for the 3D canvas, not something a real camera
        would see, and it painted a large yellow wire box over the part.
        The geometry is put straight back, so the shared renderer never sees a
        permanently different scene (and never gets rebuilt for this).
        """
        rotation = sensor_views.quaternion_to_matrix(
            pose.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
        )
        eye = np.asarray(pose.get("position_mm", [0.0, 0.0, 0.0]), dtype=float).reshape(3)
        forward = -rotation[:, 2]
        up = rotation[:, 1]
        hidden = self._hide_props(hide_prefix)
        if hide_prefix == "tracker_":
            # Inline rather than extending _hide_props' signature: the render
            # tests stub that method with a one-argument lambda, and changing
            # its contract would break them for no functional gain. The FOV
            # prop belongs to the Scanner, so the prefix path cannot remove it.
            cache = getattr(self, "_added_props", None) or {}
            scene = getattr(self.renderer, "scene", None)
            if scene is not None and hasattr(scene, "remove_geometry"):
                name = "scanner_fov"
                if name in cache and name not in hidden:
                    try:
                        if not hasattr(scene, "has_geometry") or scene.has_geometry(name):
                            scene.remove_geometry(name)
                            hidden.append(name)
                    except Exception:  # pragma: no cover - depends on build
                        pass
        rendered: Optional[np.ndarray] = None
        try:
            self.renderer.setup_camera(
                float(fov_deg), eye + forward * 1000.0, eye, up, _NEAR_MM, _FAR_MM
            )
            # The same Filament read-back defect that damages the main canvas
            # also damages preview reads.  The old check only caught a fully
            # black buffer: a half-written band lifted the mean above its
            # threshold, and the torn frame was uploaded as if it were real --
            # the "part of the Tracker image is black" report.  Reuse the
            # canvas' torn-frame guard, with the same bounded retry budget.
            # Never rebuild the renderer here; a damaged read is a driver
            # artefact, not a scene-state change.
            for attempt in range(1, _RENDER_ATTEMPTS + 1):
                try:
                    raw_image = self.renderer.render_to_image()
                except Exception:
                    raw_image = None
                if raw_image is None:
                    continue
                candidate = np.asarray(raw_image)[:, :, :3].copy()
                problem = self._frame_problem(candidate)
                if not problem:
                    rendered = candidate
                    if attempt > 1:
                        self._preview_retries = (
                            getattr(self, "_preview_retries", 0) + 1
                        )
                    break
                self._preview_damaged = getattr(self, "_preview_damaged", 0) + 1
                self._last_preview_problem = problem
        except Exception:  # pragma: no cover - environmental renderer failure
            # Returning None keeps the *previous* frame on screen.  A black
            # fallback here is what produced the intermittent black previews:
            # any GPU hiccup painted pure black until the next pose change.
            return None
        finally:
            self._restore_props(hidden)
        if rendered is None:
            # A failed read must not publish a fresh CPU depth taken at the
            # *new* pose against a stale GPU image -- that mismatch is what
            # tears the fringe pattern apart while the camera moves.
            return None
        rgb = rendered
        from PIL import Image

        resample = getattr(getattr(Image, "Resampling", Image), "BOX", 4)
        rgb = np.asarray(
            Image.fromarray(rgb).resize((_PREVIEW_W, _PREVIEW_H), resample)
        ).astype(np.uint8)
        geometry = geometry or {}
        depth = camera_sim.depth_from_geometry(
            geometry.get("workpiece") or {},
            geometry.get("markers") or {},
            pose,
            fov_deg,
            _PREVIEW_W,
            _PREVIEW_H,
        )
        if fringe:
            pattern = 0.78 + 0.22 * np.cos(
                2.0 * math.pi * np.arange(_PREVIEW_W) / 18.0
            )
            # Hard `depth > 0` gating paints stripes over pixels the GPU never
            # drew and stops them abruptly one pixel inside the silhouette --
            # the jagged fringe edges seen while moving the scanner.  Feather
            # the CPU mask with a 3x3 box filter: one-pixel softness, no new
            # dependency, and the pattern follows the rendered surface.
            mask = (depth > 0.0).astype(np.float32)
            if mask.any():
                padded = np.pad(mask, 1, mode="edge")
                soft = (
                    padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
                    + padded[1:-1, :-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:]
                    + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
                ) / 9.0
            else:
                soft = mask
            factor = 1.0 - soft * (1.0 - pattern[None, :])
            rgb = np.clip(
                rgb.astype(np.float32) * factor[:, :, None], 0.0, 255.0
            ).astype(np.uint8)
        return rgb, depth

    def _hide_props(self, prefix: Optional[str]) -> List[str]:
        """Removes the props starting with ``prefix``; returns what it removed.

        Used only around a sensor preview render (see
        :meth:`_render_camera_frame`). Any failure leaves the scene untouched --
        a slightly confusing preview beats a broken canvas.
        """
        if not prefix:
            return []
        cache = getattr(self, "_added_props", None) or {}
        scene = getattr(self.renderer, "scene", None)
        if scene is None or not hasattr(scene, "remove_geometry"):
            return []
        removed: List[str] = []
        for name in [key for key in cache if key.startswith(prefix)]:
            try:
                if hasattr(scene, "has_geometry") and not scene.has_geometry(name):
                    continue
                scene.remove_geometry(name)
            except Exception:  # pragma: no cover - depends on Open3D build
                continue
            removed.append(name)
        return removed

    def _restore_props(self, names: Sequence[str]) -> None:
        """Puts back exactly what :meth:`_hide_props` removed."""
        if not names:
            return
        cache = getattr(self, "_added_props", None) or {}
        scene = getattr(self.renderer, "scene", None)
        for name in names:
            entry = cache.get(name)
            if entry is None or scene is None:
                continue
            try:
                scene.add_geometry(name, entry[0], entry[1])
            except Exception:  # pragma: no cover - depends on Open3D build
                continue
        # A re-added entity starts with an identity transform, so anything that
        # had been moved to the current pose is now back at the pose it was
        # built in. Re-apply the table before the next render sees it, or a
        # hidden-then-restored scanner would snap back to the build pose.
        self._update_pose_transforms()

    def _image_for_frame(
        self,
        name: str,
        frame: Any,
        mode: str,
        transform: bool = True,
        overlay: bool = True,
    ) -> np.ndarray:
        """Frame + display mode -> the exact image the operator sees.

        Captured results call this with ``transform=False``: the preview pane's
        zoom/pan is a *viewing* aid, never part of the exported image.  The
        enlarged Tracker pair calls it with ``overlay=False`` so it can draw
        the marker rings *after* zooming, at constant screen size.
        """
        image = camera_sim.apply_view_mode(frame, mode)
        if (
            overlay
            and name.startswith("tracker")
            and self.state.show_detections
            and self.detections
        ):
            side = "left" if name == "tracker_left" else "right"
            image = camera_sim.overlay_detections(
                image,
                self.detections.get(side) or [],
                self.detections.get("matched") or [],
                side,
                len(self.detections.get("visible_ids") or []),
                show=True,
                show_ids=bool(getattr(self.state, "show_marker_ids", True)),
            )
        if not transform:
            return image
        state = (getattr(self, "_preview_transform", {}) or {}).get(name) or {}
        zoom = float(state.get("zoom", 1.0))
        pan_x = float(state.get("pan_x", 0.0))
        pan_y = float(state.get("pan_y", 0.0))
        if not preview_transform.is_default_transform(zoom, pan_x, pan_y):
            image = preview_transform.apply_zoom_pan(
                image, zoom, pan_x, pan_y,
                out_w=int(image.shape[1]), out_h=int(image.shape[0]),
            )
        return image

    def _queue_preview_paint(self, name: str) -> None:
        """Defers one preview's texture upload to the next presentation tick.

        The frame itself is already computed and cached in ``self.frames``;
        only the GPU upload is deferred. Queuing a name twice is harmless --
        the flush paints the latest cached frame once.
        """
        pending = getattr(self, "_pending_preview_paints", None)
        if pending is None:
            pending = self._pending_preview_paints = []
        if name not in pending:
            pending.append(name)

    def _flush_pending_uploads(self) -> bool:
        """Uploads every finished texture on a tick that does no read-back.

        Returns True when anything was uploaded; the caller must then skip all
        ``render_to_image`` work for this tick. Keeping the two phases apart is
        the fix for the torn/black canvas: a DPG (D3D11) texture upload and an
        Open3D (Filament/Vulkan) offscreen read in the same frame corrupt the
        read-back buffer. A controlled probe measured 65/140 damaged frames
        when both happened in one frame and 0/140 when they were split.
        """
        uploaded = False
        canvas = getattr(self, "_pending_upload", None)
        if canvas is not None:
            self._pending_upload = None
            self._upload_canvas(canvas)
            uploaded = True
        paints = getattr(self, "_pending_preview_paints", None)
        if paints:
            self._pending_preview_paints = []
            for name in paints:
                self._paint_preview(name)
            uploaded = True
        return uploaded

    def _sync_preview_lamp(self, name: str) -> None:
        """Flips one subview's status lamp and empty hint from its frame state."""
        configure = getattr(self.dpg, "configure_item", None)
        if configure is None:
            return
        exists = getattr(self.dpg, "does_item_exist", None)
        palette = studio_ui.PALETTE
        online = self.frames.get(name) is not None
        for tag, kwargs in (
            (
                f"lamp_{name}",
                {
                    "label": "● 同步" if online else "○ 离线",
                    "color": palette["ok"] if online else palette["text_muted"],
                },
            ),
            (f"empty_hint_{name}", {"show": not online}),
        ):
            try:
                if exists is not None and not exists(tag):
                    continue
                configure(tag, **kwargs)
            except Exception:  # pragma: no cover - depends on DPG build
                pass

    def _paint_preview(self, name: str) -> None:
        frame = self.frames.get(name)
        if frame is None:
            return
        self._sync_preview_lamp(name)
        mode = self.state.view_modes.get(name, "rgb")
        image = self._image_for_frame(name, frame, mode)
        self.dpg.set_value(f"tex_{name}", _texture_data(image))
        detail = self._preview_hud_detail(name, frame)
        transform = (getattr(self, "_preview_transform", {}) or {}).get(name) or {}
        zoom = float(transform.get("zoom", 1.0))
        zoomed = not preview_transform.is_default_transform(
            zoom,
            float(transform.get("pan_x", 0.0)),
            float(transform.get("pan_y", 0.0)),
        )
        zoom_text = f" | 缩放 {zoom:.1f}x" if zoomed else ""
        self.dpg.set_value(
            f"hud_{name}",
            f"模式 {_display_label(_VIEW_MODE_LABELS, mode)}{detail}{zoom_text}",
        )
        # The detached window shares the texture; only its caption needs the
        # same HUD string pushed after every paint.
        caption_tag = f"preview_popout_caption_{name}"
        if self._has_item(caption_tag):
            try:
                self.dpg.set_value(caption_tag, self._preview_popout_caption(name))
            except Exception:  # pragma: no cover - depends on DPG build
                pass

    def _preview_hud_detail(self, name: str, frame: Any) -> str:
        """Feed-specific numbers: what this camera actually tells the operator.

        A generic "模式 彩色" HUD made the four feeds interchangeable. The
        Tracker pair answers "do I still see the cage", the Scanner answers
        "how far away and how much is covered, how many points did I get" --
        those are the questions the operator judges a pose by (audit UI-005).
        """
        if name.startswith("tracker"):
            side = "left" if name == "tracker_left" else "right"
            detected = len(self.detections.get(side) or [])
            matched = len(self.detections.get("matched") or [])
            visible = self.detections.get("visible_ids") or []
            station = (
                f" | 站点 {self.state.station_index + 1}/{self.state.station_count}"
                if getattr(self.state, "station_count", 0) > 0
                and getattr(self.state, "station_index", -1) >= 0
                else " | 站点 —"
            )
            return (
                f" | 同步帧 1 | 检测 {detected} | 匹配 {matched}"
                f" | 可见标志点 {len(visible)}{station}"
            )
        if name == "scanner_camera":
            detail = ""
            distance = self._median_work_distance(frame.depth_mm)
            if distance is not None:
                detail = f" | 工作距 {distance:.0f} mm"
            result = getattr(self, "_scan_result", None)
            if result is not None and result.available:
                detail += f" | 覆盖率 {result.percent:.1f}%"
            return detail
        if name == "scanner_pointcloud":
            detail = ""
            if frame.depth_mm is not None:
                valid = int(np.count_nonzero(np.isfinite(np.asarray(frame.depth_mm))))
                detail = f" | 有效点 {valid}"
            distance = self._median_work_distance(frame.depth_mm)
            if distance is not None:
                detail += f" | 工作距 {distance:.0f} mm"
            return detail
        return ""

    def _tracker_pair_image(self) -> Optional[np.ndarray]:
        """The tracker's left and right feeds side by side on one image.

        The tracker is one physical sensor with two cameras: promoting only
        the clicked half hid the other half the operator needs for stereo
        judgement.  Both halves are rendered with their own display mode and
        the current marker overlay, joined by a 6 px dark seam.
        """
        parts: List[Tuple[str, str, np.ndarray]] = []
        for name in ("tracker_left", "tracker_right"):
            frame = self.frames.get(name)
            if frame is None:
                continue
            mode = self.state.view_modes.get(name, "rgb")
            # No markers here: the enlarged view draws them *after* zoom at
            # constant screen size.  Thumbnails still use _image_for_frame's
            # baked overlay, so they keep their familiar look.
            image = np.asarray(
                self._image_for_frame(name, frame, mode, transform=False, overlay=False)
            )
            parts.append((name, mode, image))
        if not parts:
            self._pair_layout = {}
            return None
        target_h = max(int(img.shape[0]) for _, _, img in parts)
        aligned: List[np.ndarray] = []
        for _name, _mode, img in parts:
            if int(img.shape[0]) != target_h:
                scale = target_h / max(1, int(img.shape[0]))
                aligned.append(
                    _resize_image(img, max(1, int(img.shape[1] * scale)), target_h)
                )
            else:
                aligned.append(img)
        self._pair_layout = pair_zoom.pair_layout(aligned)
        gap = pair_zoom.DEFAULT_GAP
        width = sum(int(img.shape[1]) for img in aligned) + gap * (len(aligned) - 1)
        canvas = np.zeros((target_h, width, 3), dtype=np.uint8)
        x = 0
        for img in aligned:
            canvas[:, x : x + int(img.shape[1])] = img
            x += int(img.shape[1]) + gap
        return canvas

    def _render_pair_texture(self) -> Optional[np.ndarray]:
        """Composes the enlarged pair with crisp markers at the current zoom.

        One zoom state drives both feeds: the raw pair is zoomed as a single
        raster, then detections are re-projected from source coordinates and
        drawn at a constant glyph size.  Magnifying baked-in pixels would make
        the marker IDs illegible; redrawing keeps them sharp at any zoom.
        """
        image = self._tracker_pair_image()
        if image is None:
            return None
        fitted = self._fit_image_to_canvas(image)
        layout = getattr(self, "_pair_layout", None) or {}
        fit = pair_zoom.fit_layout(
            int(image.shape[1]), int(image.shape[0]), _SCENE_W, _SCENE_H
        )
        self._pair_fit = fit
        state = getattr(self, "_pair_zoom", None) or {
            "zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0,
        }
        zoom = float(state.get("zoom", 1.0))
        pan_x = float(state.get("pan_x", 0.0))
        pan_y = float(state.get("pan_y", 0.0))
        texture = np.asarray(
            preview_transform.apply_zoom_pan(
                fitted, zoom, pan_x, pan_y, out_w=_SCENE_W, out_h=_SCENE_H
            ),
            dtype=np.uint8,
        )
        detections = getattr(self, "detections", {}) or {}
        matched = detections.get("matched") or []
        points: List[Dict[str, Any]] = []
        # IDs stay at a fixed screen size while the picture scales.  Letting
        # the font grow with zoom would re-create the overlap the zoom is
        # meant to undo; collision avoidance in overlay_markers then keeps
        # the labels that do fit readable.
        font_size = 18
        for side in ("left", "right"):
            points.extend(
                pair_zoom.overlay_points(
                    detections.get(side) or [], matched,
                    layout, fit, side, zoom, pan_x, pan_y,
                )
            )
        if bool(getattr(self.state, "show_detections", True)):
            texture = camera_sim.overlay_markers(
                texture, points,
                show_ids=bool(getattr(self.state, "show_marker_ids", True)),
                show_markers=True, font_size=font_size,
            )
        # Per-feed HUD stays readable: one caption per half, no repeated
        # matched-ID list (that now lives in the single shared table).
        captions: List[Tuple[int, str]] = []
        for index, name in enumerate(("tracker_left", "tracker_right")):
            frame = self.frames.get(name)
            if frame is None:
                continue
            side = "left" if index == 0 else "right"
            detected = len(detections.get(side) or [])
            captions.append((
                int(_SCENE_W * index / 2) + 8,
                f"{_display_label(_VIEW_MODE_LABELS, self.state.view_modes.get(name, 'rgb'))}"
                f" · {side} · 检测 {detected}/{len(matched)}",
            ))
        texture = camera_sim.overlay_pair_banner(
            texture, captions, font_size=max(18, min(26, 18 + int(zoom)))
        )
        return texture

    def _zoom_pair_at(self, delta: float, x: float, y: float) -> None:
        """Wheel-zooms the enlarged pair about the cursor, both halves at once.

        Called from pump() only, so the DPG callback stays a state write.  The
        pointer is converted from viewport to the 1440x900 canvas the texture
        occupies; ``zoom_at_point`` keeps the pixel under the cursor fixed.
        """
        freeze = getattr(self, "_canvas_freeze", None)
        if freeze is None or not freeze.get("pair"):
            return
        state = getattr(self, "_pair_zoom", None)
        if state is None:
            state = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
            self._pair_zoom = state
        factor = 1.1 if delta > 0 else 1.0 / 1.1
        u, v = _SCENE_W / 2.0, _SCENE_H / 2.0
        rect = self._scene_widget_rect()
        if rect is not None:
            left, top, width, height = rect
            u = (float(x) - float(left)) / max(1.0, float(width)) * _SCENE_W
            v = (float(y) - float(top)) / max(1.0, float(height)) * _SCENE_H
        zoom, pan_x, pan_y = pair_zoom.zoom_at_point(
            state["zoom"], state["pan_x"], state["pan_y"],
            factor, u, v, _SCENE_W, _SCENE_H,
        )
        if (
            abs(zoom - state["zoom"]) < 1e-9
            and abs(pan_x - state["pan_x"]) < 1e-9
            and abs(pan_y - state["pan_y"]) < 1e-9
        ):
            return
        state.update(zoom=zoom, pan_x=pan_x, pan_y=pan_y)
        texture = self._render_pair_texture()
        if texture is None:
            return
        freeze["texture"] = texture
        self._upload_canvas(texture)
        self._refresh_freeze_overlay_buttons()
        self._refresh_labels()
        if hasattr(self, "dpg") and getattr(self.dpg, "set_value", None):
            self.dpg.set_value(
                "scene_hint",
                f"Tracker 双相机 · 缩放 {zoom:.1f}x（滚轮以光标为中心） · "
                "标志点 / 编号开关重绘 · 再次双击画面、Esc 或"
                "「返回 3D 场景」退出放大",
            )

    def _fit_image_to_canvas(self, image: np.ndarray) -> np.ndarray:
        """Letterboxes an image onto the canvas texture, aspect preserved.

        A stereo pair is roughly twice as wide as one feed; stretching it to
        the canvas would flatten both halves.  Fitting with a centred, black
        letterbox keeps every pixel square at any canvas size.
        """
        from PIL import Image

        resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", 3)
        height, width = int(image.shape[0]), int(image.shape[1])
        scale = min(_SCENE_W / max(1, width), _SCENE_H / max(1, height))
        new_w = max(1, int(width * scale))
        new_h = max(1, int(height * scale))
        fitted = np.asarray(
            Image.fromarray(image).resize((new_w, new_h), resample)
        ).astype(np.uint8)
        canvas = np.zeros((_SCENE_H, _SCENE_W, 3), dtype=np.uint8)
        ox = max(0, (_SCENE_W - new_w) // 2)
        oy = max(0, (_SCENE_H - new_h) // 2)
        canvas[oy : oy + new_h, ox : ox + new_w] = fitted
        return canvas

    def _focus_preview(self, name: str) -> None:
        """Promotes one feed to the main canvas; the rest stay in the strip.

        The capture result and a focused feed are mutually exclusive: the
        canvas holds exactly one frozen image, and whichever the operator
        asked for last wins. Both are dismissed by the same「返回 3D 场景」
        button, so there is one way back instead of two.

        A tracker feed is promoted as the stereo *pair*: left and right are
        shown side by side regardless of which half was double-clicked, with
        the marker-overlay toggles on the transport capsule. The pair is only
        dismissed by a second double-click, Esc, or the return button.
        """
        if name not in studio_state.VIEW_NAMES:
            return
        frame = self.frames.get(name)
        if frame is None:
            self._report_error(
                studio_errors.error_from_reason(
                    code="PREVIEW-NO_FRAME",
                    title=f"「{_PREVIEW_TITLES[name]}」还没有可用帧",
                    detail="该路预览尚未渲染成功，没有可聚焦的画面。",
                    recovery="先在视图页打开这一路，等缩略图出现后再次聚焦。",
                    action="retry",
                    context={"view": name},
                ),
                source="preview",
                retry=lambda: self._focus_preview(name),
            )
            self._refresh_labels()
            return
        mode = self.state.view_modes.get(name, "rgb")
        pair = name.startswith("tracker")
        from PIL import Image

        resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", 3)
        if pair:
            # Each focus starts at 1:1 -- an old zoom must never carry over
            # into a different station's picture.
            self._pair_zoom = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
            image = self._tracker_pair_image()
            texture = self._render_pair_texture()
            if texture is None:
                # The clicked half exists but the pair composer found nothing
                # (defensive): fall back to the single feed, never to a crash.
                image = self._image_for_frame(name, frame, mode)
                texture = self._fit_image_to_canvas(image)
        else:
            image = self._image_for_frame(name, frame, mode)
            texture = np.asarray(
                Image.fromarray(image).resize((_SCENE_W, _SCENE_H), resample)
            ).astype(np.uint8)
        self._canvas_freeze = {
            "texture": texture,
            "image": image,
            "source": name,
            "mode": mode,
            "pair": pair,
        }
        self._preview_focus = name
        self._capture_view_active = False
        self._scene_dirty = False
        # Full quality for a frozen feed for the same reason as a capture.
        self._canvas_scale = 1.0
        self._canvas_fast = False
        self._interact_until = 0.0
        self._upload_canvas(texture)
        configure = getattr(self.dpg, "configure_item", None)
        if configure is not None and self._has_item("btn_capture_back"):
            configure("btn_capture_back", show=True)
        self._refresh_freeze_overlay_buttons()
        if pair:
            self.dpg.set_value(
                "scene_hint",
                f"聚焦 Tracker 双相机（{_display_label(_VIEW_MODE_LABELS, mode)}）"
                " · 胶囊按钮切换标志点高亮 / 编号 · 再次双击画面、Esc 或"
                "「返回 3D 场景」退出放大",
            )
        else:
            self.dpg.set_value(
                "scene_hint",
                f"聚焦预览：{_PREVIEW_TITLES[name]}（{_display_label(_VIEW_MODE_LABELS, mode)}）"
                " · 拖动 / 滚轮 / Esc 或点「返回 3D 场景」回到三维视图",
            )
        self._status_hint = (
            "已聚焦 Tracker 双相机" if pair else f"已聚焦 {_PREVIEW_TITLES[name]}"
        )
        self._log_event("INFO", self._status_hint, source="preview")
        self._refresh_labels()

    def _refresh_freeze_overlay_buttons(self) -> None:
        """Shows the floating pair bar only while a tracker pair is frozen."""
        configure = getattr(self.dpg, "configure_item", None)
        if configure is None:
            return
        freeze = getattr(self, "_canvas_freeze", None) or {}
        if not bool(freeze.get("pair")):
            for tag in ("freeze_bar", "matched_table"):
                if self._has_item(tag):
                    try:
                        configure(tag, show=False)
                    except Exception:  # pragma: no cover - depends on build
                        pass
            return
        if self._has_item("freeze_bar"):
            try:
                configure("freeze_bar", show=True)
            except Exception:  # pragma: no cover - depends on build
                pass
        if self._has_item("matched_table"):
            try:
                configure("matched_table", show=True)
            except Exception:  # pragma: no cover - depends on build
                pass
            self._populate_matched_table()
        # Each button is a real switch: green "● 开" / grey "○ 关" (the same
        # two themes the panel's switches use), not a bare label change.
        for tag, caption, on in (
            ("btn_freeze_markers", "标志点", bool(self.state.show_detections)),
            ("btn_freeze_ids", "编号", bool(self.state.show_marker_ids)),
        ):
            if not self._has_item(tag):
                continue
            try:
                configure(tag, label=f"{caption} {self._switch_text(on)}")
            except Exception:  # pragma: no cover - depends on DPG build
                continue
            self._apply_item_theme(
                tag, "studio_theme_switch_on" if on else "studio_theme_switch_off"
            )
        # The bar is positioned absolutely, and only the layout pass used to do
        # it -- a bar shown *between* layout passes sat at its build-time
        # origin, i.e. below the canvas, where the viewport clips it away.
        self._sync_canvas_overlays()

    def _sync_canvas_overlays(self) -> None:
        """Re-places every floating widget over the canvas for the current mode.

        An enlarged feed or a capture result replaces the 3D picture, so the
        cards that describe the *3D scene* (the empty-state prompt and the pose
        score) must step aside, and the transport capsule / freeze bar must be
        re-measured: they are absolutely positioned and the layout pass is not
        the only moment their state changes.
        """
        geo = self._geometry()
        for step in (self._sync_empty_state, self._sync_score_hud, self._sync_transport):
            try:
                step(geo)
            except Exception:  # pragma: no cover - partially built workspace
                continue

    def _canvas_is_frozen(self) -> bool:
        """True while a focused feed or a capture result owns the canvas."""
        return bool(getattr(self, "_canvas_freeze", None)) or bool(
            getattr(self, "_capture_view_active", False)
        )

    def _queue_freeze_bar_command(self, command: str) -> None:
        """Queue a Tracker toggle and mark it as a button, not a scene gesture.

        DPG's mouse-double-click handler is viewport-wide and cannot tell a
        picture from a switch floating above it.  Two clicks on the same switch
        therefore also queue ``reset_view_hit``; the timestamp lets pump()
        discard that stray event instead of leaving the enlarged pair.
        """
        self._freeze_bar_click_t = time.monotonic()
        self._queue_command(command)

    def _toggle_freeze_overlay(self, kind: str) -> None:
        """Marker highlight / id toggle for the frozen tracker pair.

        Toggling re-renders the pair *in place*: the enlarged view stays up --
        exiting is deliberately reserved for a second double-click, Esc or
        the return button, so a mis-click on a toggle cannot throw the
        operator out of the view they are inspecting.
        """
        freeze = getattr(self, "_canvas_freeze", None)
        if freeze is None or not freeze.get("pair"):
            return
        attr = {"detections": "show_detections", "marker_ids": "show_marker_ids"}.get(
            kind
        )
        if attr is None:
            return
        self._apply({"kind": kind, "value": not bool(getattr(self.state, attr))})
        image = self._tracker_pair_image()
        texture = self._render_pair_texture()
        if image is None or texture is None:
            return
        freeze["image"] = image
        freeze["texture"] = texture
        self._canvas_scale = 1.0
        self._canvas_fast = False
        self._upload_canvas(freeze["texture"])
        self._refresh_freeze_overlay_buttons()
        self._refresh_labels()

    def _apply_preview_group(self, group: str) -> None:
        """Checks one task-relevant group of feeds, or all/none of them.

        Driven from pump(), not from the button callback: this writes four
        checkboxes and four panel visibilities through the same view action
        the dock header's checkboxes use.
        """
        groups = {
            "tracker": ("tracker_left", "tracker_right"),
            "scanner": ("scanner_camera", "scanner_pointcloud"),
            "all": tuple(studio_state.VIEW_NAMES),
            "none": (),
            "default": _DEFAULT_PREVIEW_GROUP,
        }
        wanted = groups.get(str(group))
        if wanted is None:
            return
        for name in studio_state.VIEW_NAMES:
            self._apply({"kind": "view", "name": name, "value": name in wanted})
        self._status_hint = {
            "tracker": "已切到 Tracker 双目预览",
            "scanner": "已切到 Scanner 预览",
            "all": "已打开全部四路预览",
            "none": "预览已全部收起（停靠条收起，画布取回高度）· 顶部「▽ 预览」可重新打开",
            "default": "预览已恢复默认分组",
        }.get(str(group), "预览分组已切换")
        self._refresh_labels()

    def _apply_layer_group(self, group_index: int, value: bool) -> None:
        """Shows or hides one whole layer group (view-tab batch buttons).

        Driven from pump() through the ``layers:`` queue, exactly like the
        preview-group verbs: every member goes through the same layer action
        the individual checkbox uses, so state, the scene tree's eye boxes and
        the 3D scene all stay in sync.
        """
        try:
            index = int(group_index)
        except (TypeError, ValueError):
            return
        # Explicit range guard: a plain ``LAYER_GROUPS[-1]`` would silently
        # wrap around to the last group instead of being rejected.
        if not 0 <= index < len(studio_ui.LAYER_GROUPS):
            return
        label, names = studio_ui.LAYER_GROUPS[index]
        for name in names:
            self._apply({"kind": "layer", "name": name, "value": bool(value)})
        self._status_hint = f"{'显示' if value else '隐藏'}整组图层：{label}"
        self._refresh_labels()

    def _on_view_mode(self, name: str, mode: str) -> None:
        # The combo holds the Chinese label; the state stores the wire value.
        mode = _wire_value(_VIEW_MODE_LABELS, mode)
        description = studio_state.apply_action(
            self.state, {"kind": "view_mode", "name": name, "value": mode}
        )
        if not description.startswith("ignored"):
            self._paint_preview(name)
        self._refresh_labels()

    @staticmethod
    def _seed_for(name: str, station_index: int) -> int:
        return sum((index + 1) * ord(char) for index, char in enumerate(name)) + (
            station_index + 1
        ) * 7919

    def _preview_workpiece(self) -> Dict[str, Any]:
        """Workpiece geometry consumed by the CPU depth/pointcloud rasteriser.

        R1: once a CAD part is imported it replaces the frozen stand-in box in
        the 3D scene, so the tracker/scanner previews must rasterise the same
        imported triangles instead of the placeholder's.  The dict keeps the
        ``{vertices, triangles, ...}`` contract of ``depth_from_geometry`` and
        ``scanner_pointcloud``.
        """
        dataset = self.payload.get("scene_dataset") or {}
        workpiece = dict(dataset.get("workpiece") or {})
        imported = getattr(self, "_imported_geometry", None)
        if imported is not None:
            # Consumers (depth_from_geometry / scanner_pointcloud) use the
            # ``workpiece.get("vertices") or []`` idiom, which raises on a
            # numpy array's ambiguous truth value. Keep the JSON-like list
            # contract of the frozen payload's workpiece.
            workpiece["vertices"] = np.asarray(imported["vertices"]).tolist()
            workpiece["triangles"] = np.asarray(imported["triangles"]).tolist()
        # The turntable moves the part; the previews must rasterise the moved
        # copy, exactly like the 3D scene and the coverage overlay.
        workpiece["vertices"] = self._rotate_surface_points(
            workpiece.get("vertices") or []
        )
        return workpiece

    @staticmethod
    def _sensor_camera_flip(matrix: np.ndarray) -> np.ndarray:
        """Turns a sensor frame (+Z measures) into a camera pose (-Z looks)."""
        flipped = np.array(matrix, dtype=float, copy=True)
        flipped[:3, :3] = flipped[:3, :3] @ np.array(
            [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]
        )
        return flipped

    @staticmethod
    def _draw_measurement_window(
        rgb: np.ndarray,
        fov_width_deg: float,
        fov_height_deg: float,
        render_fov_deg: float,
    ) -> np.ndarray:
        """Draws the true rectangular measurement window onto the scanner feed.

        The Open3D render covers a *vertical* field of view at least as large
        as the sensor's rectangle, so the feed shows everything the sensor
        could see -- the frame marks exactly which pixels are inside its
        measurement window (the kernel's ``|u-cx| <= cx`` rectangle).
        """
        image = np.asarray(rgb).copy()
        height, width = image.shape[:2]
        fy = 0.5 * float(height) / math.tan(math.radians(float(render_fov_deg)) * 0.5)
        u0 = 0.5 * width - fy * math.tan(math.radians(float(fov_width_deg)) * 0.5)
        u1 = 0.5 * width + fy * math.tan(math.radians(float(fov_width_deg)) * 0.5)
        v0 = 0.5 * height - fy * math.tan(math.radians(float(fov_height_deg)) * 0.5)
        v1 = 0.5 * height + fy * math.tan(math.radians(float(fov_height_deg)) * 0.5)
        x0, x1 = max(0.0, u0), min(width - 1.0, u1)
        y0, y1 = max(0.0, v0), min(height - 1.0, v1)
        if x1 <= x0 or y1 <= y0:
            return image
        try:
            from PIL import Image, ImageDraw

            pil = Image.fromarray(image)
            draw = ImageDraw.Draw(pil)
            draw.rectangle([x0, y0, x1, y1], outline=(255, 176, 64), width=1)
            draw.line([(0.5 * width, y0), (0.5 * width, y1)], fill=(255, 176, 64))
            draw.line([(x0, 0.5 * height), (x1, 0.5 * height)], fill=(255, 176, 64))
            image = np.asarray(pil)
        except ImportError:  # pragma: no cover - PIL is a declared dependency
            pass
        return image

    @staticmethod
    def _median_work_distance(depth_mm: Optional[np.ndarray]) -> Optional[float]:
        """Median depth of the centre region: the sensor's current stand-off."""
        if depth_mm is None:
            return None
        depth = np.asarray(depth_mm, dtype=np.float32)
        height, width = depth.shape[:2]
        cy0, cy1 = int(0.4 * height), int(0.6 * height)
        cx0, cx1 = int(0.4 * width), int(0.6 * width)
        region = depth[cy0:cy1, cx0:cx1]
        values = region[np.isfinite(region) & (region > 1.0)]
        if len(values) == 0:
            return None
        return float(np.median(values))

    def _scanner_view_geometry(self) -> Optional[scan_coverage.SensorGeometry]:
        overlay = getattr(self, "_scan", None)
        if overlay is None:
            return None
        return overlay.sensor_view_geometry()

    def _preview_markers(
        self, frames: Sequence[Any], station_index: Optional[int] = None
    ) -> Tuple[Dict[str, Any], Optional[List[str]]]:
        """Ball-cage markers for the Tracker previews, following the joints.

        In manual teaching mode (URDF kinematics active) the markers are the
        visual cage beads -- the same lattice the 3D scene draws on the arm --
        so the Tracker feeds show the exact balls the operator sees move; the
        geometric detection decides visibility.  In station mode the markers
        are the planner's own cage markers placed on the recorded station
        sensor frame, coloured by the plan's visibility verdict.
        """
        dataset = self.payload.get("scene_dataset") or {}
        if self._using_urdf_kinematics():
            cage_kwargs = scene_props.cage_kwargs_from_dataset(dataset)
            positions = scene_props.cage_marker_world_positions(frames[-1], **cage_kwargs)
            radius = float(
                cage_kwargs.get("marker_radius_mm")
                or scene_props.DEFAULT_CAGE_MARKER_RADIUS_MM
            )
            return (
                {
                    "ids": [f"m{index}" for index in range(len(positions))],
                    "positions": positions,
                    "diameter_mm": 2.0 * radius,
                },
                None,
            )
        stored = dict(dataset.get("markers") or dataset.get("ball_cage") or {})
        ids = list(stored.get("ids") or [])
        local = np.asarray(stored.get("positions") or [], dtype=float).reshape(-1, 3)
        if frames and len(local):
            frame = np.asarray(frames[-1], dtype=float).reshape(4, 4)
            world = (local @ frame[:3, :3].T + frame[:3, 3]).tolist()
        else:
            world = local.tolist()
        visibility = self.payload.get("marker_visibility") or {}
        by_station = visibility.get("by_station") or []
        index = self.state.station_index if station_index is None else int(station_index)
        if 0 <= index < len(by_station):
            visible_ids = by_station[index].get("visible_ids") or []
        else:
            visible_ids = visibility.get("visible_ids") or []
        return (
            {
                "ids": ids,
                "positions": world,
                "diameter_mm": float(stored.get("diameter_mm") or 8.0),
            },
            list(visible_ids),
        )

    def _preview_context(
        self,
        tool_override: Optional[np.ndarray] = None,
        frames_override: Optional[Sequence[Any]] = None,
        station_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Everything the four previews need for one pose snapshot.

        ``tool_override`` is used only by the capture tab: it renders a
        station or trajectory point without moving the live arm. Standard
        previews keep following the current pose, unchanged.
        """
        dataset = self.payload.get("scene_dataset") or {}
        cameras = list(dataset.get("cameras") or [])
        workpiece = self._preview_workpiece()
        frames = (
            list(frames_override)
            if frames_override is not None
            else self._current_frames()
        )
        markers, planner_visible = self._preview_markers(frames, station_index)
        resolved_station_index = (
            self.state.station_index if station_index is None else int(station_index)
        )
        # The Tracker heads are *fixed*: use the recorded camera pose verbatim
        # so the preview matches the visibility the planner evaluated.  The
        # kernel checks visibility along local +Z but every offscreen camera
        # here looks along -Z, so scenario.py publishes a dedicated
        # ``preview_quaternion_wxyz`` (q * Ry(pi)) at the data boundary.  Never
        # flip ``quaternion_wxyz`` itself: the 3D body still has to match the
        # kernel frame.  The look_at fallback only serves hand-built payloads
        # that carry no orientation (unit tests), never a real station.
        focus = self._scene_focus()
        tracker_delta = self._object_transform("tracker")
        tracker_moved = not np.allclose(tracker_delta, np.eye(4), atol=1e-12)
        cameras_2d: List[Dict[str, Any]] = []
        for index in range(2):
            source = cameras[index] if index < len(cameras) else {
                "id": f"CAM{index}",
                "position_mm": [250.0 + index * 600.0, 0.0, 1200.0],
                "fov_deg": 60.0,
            }
            camera = dict(source)
            has_preview_quat = bool(camera.get("preview_quaternion_wxyz"))
            quaternion = camera.get("preview_quaternion_wxyz") or camera.get(
                "quaternion_wxyz"
            )
            finite_quat = (
                quaternion is not None
                and len(quaternion) == 4
                and all(math.isfinite(float(value)) for value in quaternion)
            )
            if not finite_quat:
                aimed = sensor_views.look_at_camera_pose(
                    camera.get("position_mm", [0.0, 0.0, 1200.0]), focus
                )
                quaternion = aimed["quaternion_wxyz"]
            if tracker_moved:
                # Move the *camera*, not the world: the planner's visibility
                # verdict stays the frozen one, while the live preview shows
                # where the operator has actually aimed the Tracker.
                origin = np.asarray(camera.get("position_mm") or (0.0, 0.0, 0.0), dtype=float).reshape(3)
                kernel_quat = camera.get("quaternion_wxyz")
                if kernel_quat is not None and len(kernel_quat) == 4 and all(
                    math.isfinite(float(value)) for value in kernel_quat
                ):
                    kernel_frame = tool_gizmo.compose(
                        origin, sensor_views.quaternion_to_matrix(kernel_quat)
                    )
                    moved_kernel = tracker_delta @ kernel_frame
                    camera["position_mm"] = sensor_views.station_camera_pose(moved_kernel)["position_mm"]
                    camera["quaternion_wxyz"] = sensor_views.station_camera_pose(moved_kernel)["quaternion_wxyz"]
                if has_preview_quat and finite_quat:
                    preview_frame = tool_gizmo.compose(
                        origin, sensor_views.quaternion_to_matrix(quaternion)
                    )
                    camera["preview_quaternion_wxyz"] = sensor_views.station_camera_pose(
                        tracker_delta @ preview_frame
                    )["quaternion_wxyz"]
            camera["quaternion_wxyz"] = camera.get("preview_quaternion_wxyz") or quaternion
            camera["fov_deg"] = float(camera.get("fov_deg") or 60.0)
            cameras_2d.append(camera)
        self.detections = camera_sim.stereo_detections(
            cameras_2d, markers, planner_visible, _PREVIEW_W, _PREVIEW_H
        )
        # The scanner measures along the sensor frame's +Z.  The camera
        # convention looks along -Z, so the pose for the renderer is the
        # sensor frame flipped -- it therefore follows every joint of the
        # wrist exactly, instead of being re-aimed at the workpiece centre.
        sensor_frame = (
            np.asarray(tool_override, dtype=float)
            if tool_override is not None
            else self._sensor_frame()
        )
        if sensor_frame is not None and np.asarray(sensor_frame).shape != (4, 4):
            sensor_frame = None
        view_geometry = self._scanner_view_geometry()
        if view_geometry is not None:
            fov_w, fov_h = view_geometry.fov_width_deg, view_geometry.fov_height_deg
            dof_min, dof_max = view_geometry.dof_min_mm, view_geometry.dof_max_mm
            aspect = float(_PREVIEW_W) / float(_PREVIEW_H)
            render_fov = max(
                fov_h,
                2.0 * math.degrees(math.atan(math.tan(math.radians(fov_w) * 0.5) / aspect)),
            )
        else:
            fov_w = fov_h = None
            dof_min, dof_max = 350.0, 650.0
            render_fov = 55.0
        if sensor_frame is not None:
            scanner_pose = sensor_views.station_camera_pose(
                self._sensor_camera_flip(sensor_frame)
            )
        elif frames:
            tool = sensor_views.station_camera_pose(frames[-1])
            scanner_pose = sensor_views.look_at_camera_pose(tool["position_mm"], focus)
        else:
            scanner_pose = {
                "position_mm": [280.0, -180.0, 900.0],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            }
        return {
            "cameras_2d": cameras_2d,
            "markers": markers,
            "workpiece": workpiece,
            "scanner_pose": scanner_pose,
            "render_fov": render_fov,
            "fov_w": fov_w,
            "fov_h": fov_h,
            "dof_min": dof_min,
            "dof_max": dof_max,
            "station_index": resolved_station_index,
        }

    def _defer_preview(self, name: str) -> None:
        """Re-arms a preview whose GPU read was deferred by the per-tick budget.

        Distinct from :meth:`_requeue_failed_preview`: a budget defer is not a
        damaged frame and must not consume the limited damage-retry streak.
        """
        pending = getattr(self, "_previews_pending", None)
        if pending is None:
            pending = self._previews_pending = []
        if name not in pending:
            pending.append(name)
        self._previews_dirty = True

    def _requeue_failed_preview(self, name: str) -> None:
        """Re-arm one preview after a damaged GPU read, with a hard cap.

        Previously a failed read just returned: the stale frame stayed on
        screen and no further attempt happened until the next pose event.  A
        bounded requeue lets a transient Filament hiccup recover on the next
        tick without turning a persistent renderer failure into a loop.
        """
        pending = getattr(self, "_previews_pending", None)
        if pending is None:
            return
        streaks = getattr(self, "_preview_retry_streak", None)
        if streaks is None:
            streaks = self._preview_retry_streak = {}
        count = min(3, int(streaks.get(name, 0)) + 1)
        streaks[name] = count
        if count > 2:
            return
        if name not in pending:
            pending.append(name)
        self._previews_dirty = True

    def _render_preview_view(self, name: str, context: Dict[str, Any]) -> None:
        """Renders exactly one preview window from a pose snapshot."""
        # One GPU read per DPG frame, shared with the 3D canvas. If this tick's
        # slot is already spent, leave the frame on screen and re-arm the
        # request; two reads in one frame tear 32% of buffers on this stack.
        claim = getattr(self, "_claim_gpu_read", None)
        defer = getattr(self, "_defer_preview", None)
        if claim is not None and not claim():
            if defer is not None:
                defer(name)
            return
        cameras_2d = context["cameras_2d"]
        markers = context["markers"]
        workpiece = context["workpiece"]
        scanner_pose = context["scanner_pose"]
        render_fov = context["render_fov"]
        fov_w, fov_h = context["fov_w"], context["fov_h"]
        station_index = int(context.get("station_index", self.state.station_index))
        if name in ("tracker_left", "tracker_right"):
            camera = cameras_2d[0 if name == "tracker_left" else 1]
            rendered = self._render_camera_frame(
                camera, camera["fov_deg"],
                geometry={"workpiece": workpiece, "markers": markers},
                hide_prefix="tracker_",
            )
            if rendered is None:
                self._requeue_failed_preview(name)
                return  # keep the previous frame; never paint black
            rgb, depth = rendered
            rgb = camera_sim.lens_effects(
                rgb, self._seed_for(str(camera.get("id", name)), station_index)
            )
            self.frames[name] = camera_sim.ViewFrame(
                rgb, pose=camera, fov_deg=camera["fov_deg"], depth_mm=depth, label=name
            )
        elif name == "scanner_camera":
            rendered = self._render_camera_frame(
                scanner_pose, render_fov,
                geometry={"workpiece": workpiece, "markers": markers}, fringe=True,
                hide_prefix="scanner_",
            )
            if rendered is None:
                self._requeue_failed_preview(name)
                return
            rgb, depth = rendered
            if fov_w is not None and fov_h is not None:
                rgb = self._draw_measurement_window(rgb, fov_w, fov_h, render_fov)
            rgb = camera_sim.lens_effects(
                rgb, self._seed_for(name, station_index)
            )
            if not np.any(np.asarray(depth) > 0.0):
                # The render is honest but unhelpful on its own: when the tool
                # points away from the part (the default teaching pose does),
                # the feed is a featureless surface. Say so instead of leaving
                # the operator to guess whether the camera broke.
                sensor_views._draw_text(
                    rgb, "视场内无表面", 12, 12, (255, 128, 128)
                )
            self.frames[name] = camera_sim.ViewFrame(
                rgb, pose=scanner_pose, fov_deg=render_fov, depth_mm=depth, label=name
            )
        else:
            points, colours = sensor_views.scanner_pointcloud(
                scanner_pose,
                workpiece,
                fov_deg=render_fov,
                depth_min_mm=context["dof_min"],
                depth_max_mm=context["dof_max"],
                fov_width_deg=fov_w,
                fov_height_deg=fov_h,
            )
            rgb = sensor_views.render_pointcloud_image(
                points, colours, _PREVIEW_W, _PREVIEW_H, pose=scanner_pose,
                fov_deg=render_fov, fov_width_deg=fov_w, fov_height_deg=fov_h,
            )
            depth = camera_sim.depth_image_from_points(
                points, scanner_pose, render_fov, _PREVIEW_W, _PREVIEW_H,
                fov_width_deg=fov_w, fov_height_deg=fov_h,
            )
            self.frames[name] = camera_sim.ViewFrame(
                rgb, pose=scanner_pose, fov_deg=render_fov, depth_mm=depth, label=name
            )
        # Vulkan: defer the matching DPG texture upload to a tick with no
        # read-back (see :meth:`_flush_pending_uploads`).  OpenGL: upload now.
        if bool(getattr(self, "_render_backend", False)):
            self._paint_preview(name)
        else:
            self._queue_preview_paint(name)
        streak = getattr(self, "_preview_retry_streak", None)
        if streak is not None:
            streak.pop(name, None)
        # Same offscreen-acceptance convention as INSPECT_STUDIO_SNAPSHOT:
        # export the *rendered* preview so a black feed can be diagnosed from
        # the frame itself instead of a screenshot of the whole window.
        snapshot_dir = os.environ.get("INSPECT_STUDIO_VIEW_SNAPSHOT_DIR", "").strip()
        if snapshot_dir:
            try:
                from PIL import Image
                from pathlib import Path

                target = Path(snapshot_dir) / f"view_{name}.png"
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(
                    np.asarray(self.frames[name].rgb, dtype=np.uint8)
                ).save(str(target))
            except Exception:
                pass  # a diagnostic export must never break the live preview

    def refresh_previews(self) -> None:
        """Repaints the open preview windows for one pose snapshot.

        While a pose is changing the two Tracker eyes are painted together,
        in the *same* tick and from the *same* snapshot.  One-window-per-tick
        round-robin made the left eye lag a full frame behind the right and
        took four ticks to show a pose change -- the reported "obvious delay".
        A pair costs one extra camera read per tick but keeps stereo frames
        consistent, which matters more for judging a scan pose.

        All windows in a batch share one ``_preview_context()`` snapshot; four
        separate snapshots used to show four different arm poses mid-drag.
        """
        view_windows = getattr(self, "view_windows", {}) or {}
        pending = getattr(self, "_previews_pending", None)
        if pending:
            context = self._preview_context()
            batch: List[str] = []
            # The stereo pair is always first and always together.
            for name in ("tracker_left", "tracker_right"):
                if name in pending and view_windows.get(name):
                    pending.remove(name)
                    batch.append(name)
            while len(batch) < 2 and pending:
                name = pending.pop(0)
                if view_windows.get(name):
                    batch.append(name)
            for name in batch:
                self._render_preview_view(name, context)
            return
        context = self._preview_context()
        for name in studio_state.VIEW_NAMES:
            if not view_windows.get(name):
                continue
            self._render_preview_view(name, context)

    def refresh(self) -> None:
        self.state.last_action = "init"
        self.render_scene()
        self.refresh_previews()
        self._refresh_labels()
        self._sync_kinematics()

    # ------------------------------------------------------------------
    # State + callbacks
    # ------------------------------------------------------------------
    def _has_item(self, tag: str) -> bool:
        """True when the widget exists; False for bare/fake DPG objects."""
        exists = getattr(self.dpg, "does_item_exist", None)
        if exists is None:
            return False
        try:
            return bool(exists(tag))
        except Exception:  # pragma: no cover - defensive
            return False

    def _refresh_labels(self) -> None:
        dpg = self.dpg
        self._sync_rail_modes()
        self._sync_workflow_bar()
        self._sync_diag_kpis()
        self._sync_scene_telemetry()
        self._note_hint_change()
        coverage = (self.payload.get("coverage_payload") or {}).get("global_coverage", "—")
        trajectory = self.payload.get("trajectory_payload") or {}
        # A-13: no measurement stations yet -> show an em dash, not "0/0".
        station = (
            f"{self.state.station_index + 1}/{self.state.station_count}"
            if self.state.station_count > 0 and self.state.station_index >= 0
            else "—"
        )
        pending = bool(getattr(self.state, "dirty_parameters", False)) or bool(
            getattr(self, "_params_dirty", False)
        )
        dpg.set_value("studio_status", self._status_text(pending))
        self._sync_status_tone(pending)
        self._sync_status_capsules(pending)
        # The enum combos hold display labels, so they have to be re-synced from
        # the state after every action (a hotkey or a re-plan can change them).
        for tag, table, value in (
            ("combo_fidelity", _FIDELITY_LABELS, self.state.fidelity),
            ("combo_sensor", _SENSOR_LABELS, self.state.sensor),
        ):
            if self._has_item(tag):
                dpg.set_value(tag, _display_label(table, value))
        # The marker-ID switch lives in the preview toolbar, but a hotkey or a
        # restored snapshot can change the state without touching that widget.
        if self._has_item("chk_marker_ids_toolbar"):
            dpg.set_value(
                "chk_marker_ids_toolbar",
                bool(getattr(self.state, "show_marker_ids", True)),
            )
        # The 视图 page's Tracker switches and the canvas bar over an enlarged
        # stereo pair edit the same two flags; whichever one was clicked, the
        # others repaint from the state so they can never disagree.
        for tag, attr in (
            ("chk_detections", "show_detections"),
            ("chk_marker_ids", "show_marker_ids"),
        ):
            if self._has_item(tag):
                self._sync_switch(tag, bool(getattr(self.state, attr, True)))
        dpg.set_value("studio_hint", self._hint_text())
        if self._has_item("tree_workpiece_hint"):
            try:
                self.dpg.configure_item(
                    "tree_workpiece_hint",
                    show=not bool(getattr(self.state, "part_path", "")),
                )
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        self._sync_status_row()
        self._sync_primary_enabled()
        self._refresh_inspector()
        # A successful import flips the empty-state card off without waiting for
        # the next layout pass.
        self._sync_empty_state(self._geometry())
        # A-05: recompute coverage/trajectory validity from the (possibly
        # re-planned) payload instead of leaving static construction-time
        # text behind.
        dpg.set_value("diag_coverage", f"覆盖率：{coverage}")
        dpg.set_value("diag_stations", f"测量站点：{station}")
        trajectory_text = f"轨迹有效：{_yes_no(trajectory.get('valid'))}"
        local_edit = (
            trajectory.get("local_edit") if isinstance(trajectory, Mapping) else None
        )
        if isinstance(local_edit, Mapping) and local_edit.get("edited"):
            trajectory_text += (
                f"（本地编辑 第 {local_edit.get('revision', 0)} 版 · 未校验）"
            )
        dpg.set_value("diag_trajectory", trajectory_text)
        dpg.set_value("diag_replans", f"重规划次数：{self._replans}")
        dpg.set_value("diag_action", f"最近操作：{self.state.last_action}")
        scan = getattr(self, "_scan_result", None)
        if scan is None:
            scan_text = "可扫描区域：—"
            reason_text = "遮挡判定：—"
        else:
            scan_text = scan.summary()
            reason_text = (
                _scan_reason_text(scan)
                if scan.available
                else f"遮挡判定：{scan.detail or '不可用'}"
            )
        dpg.set_value("diag_scan", scan_text)
        dpg.set_value("diag_scan_reason", reason_text)
        contract = self.payload.get("scanner_contract") or {}
        dpg.set_value(
            "diag_scanner",
            "Scanner：{} · 状态 {} · 校准 {}".format(
                contract.get("id") or self.payload.get("sensor") or "—",
                contract.get("status") or "—",
                contract.get("calibration_status") or "unverified",
            ),
        )
        native = self.payload.get("native_measurability") or {}
        heatmap = self.payload.get("heatmap") or native.get("heatmap") or {}
        counts = native.get("classification_counts") or {}
        dpg.set_value(
            "diag_heatmap",
            "热图证据：{} samples · coverage_count={} · class={} · backend={}/{}".format(
                len(heatmap.get("sample_ids") or []),
                max(heatmap.get("coverage_count") or [0], default=0),
                counts or "—",
                (native.get("backend") or {}).get("requested", "—"),
                (native.get("backend") or {}).get("effective", "—"),
            ),
        )
        simulation = self.payload.get("simulation") or {}
        gate = self.payload.get("export_gate") or {}
        dpg.set_value(
            "diag_simulation",
            f"仿真门禁：{simulation.get('status', 'not_run')} · 导出 {'允许' if gate.get('allowed') else '阻断'}",
        )
        frame = getattr(self, "_timeline_frame", None) or {}
        evidence = frame.get("evidence") if isinstance(frame, Mapping) else None
        dpg.set_value("diag_frame_evidence", f"当前帧证据：{evidence or '—'}")
        dpg.set_value("urdf_path_text", self.state.urdf_path or "未加载")
        dpg.set_value("urdf_link_text", f"link 数：{self.state.urdf_link_count}")
        pending_note = (
            "参数未同步：按「开始规划」应用（F5）"
            if (self.state.dirty_parameters or getattr(self, "_params_dirty", False))
            else "参数已同步"
        )
        # Two different questions, two different lines: ③ 路径规划 answers
        # "is there a plan", the pinned band answers "are the parameters in
        # sync". Printing the same sentence twice was pure noise.
        plan_note = (
            f"规划状态：{self.state.station_count} 个测量站"
            if self.state.station_count > 0
            else "规划状态：未规划"
        )
        dpg.set_value("param_state", plan_note)
        if self._has_item("plan_bar_state") and not getattr(self, "_replan_future", None):
            # While a plan runs the action bar owns this caption (progress
            # text); writing it here would make the two fight each frame.
            if time.perf_counter() >= float(getattr(self, "_plan_done_until", 0.0)):
                dpg.set_value("plan_bar_state", pending_note)
        dpg.set_value("scene_station_text", f"站点 {station}")
        geo = getattr(self, "_geo", None)
        if geo is not None:
            dpg.set_value("diag_window", f"窗口：{geo.window_w}x{geo.window_h}")
            dpg.set_value("diag_canvas", f"3D 画布：{geo.image_w}x{geo.image_h}")
        views = getattr(self, "view_windows", {}) or {}
        open_views = [name for name in studio_layout.PREVIEW_ORDER if views.get(name)]
        arrangement = getattr(self, "_arrangement", None)
        mode = {
            "dock": "主窗口停靠",
            "bottom": "底部条",
            "right": "右侧栏",
            "float": "浮动",
            "none": "关闭",
        }.get(getattr(arrangement, "mode", "none"), "—")
        dpg.set_value(
            "diag_views",
            f"预览停靠：{len(open_views)}/4 · {mode}",
        )
        # Read-back health, right next to the canvas size: when the picture
        # hesitates, this line says whether the driver handed back a damaged
        # buffer, which no amount of scene work can fix.
        paints = getattr(self, "_render_paints", 0)
        damaged = getattr(self, "_render_damaged", 0)
        stale = getattr(self, "_render_stale", 0)
        rate = (100.0 * damaged / max(1, paints))
        paint_ms = getattr(self, "_paint_ms", 0.0)
        dpg.set_value(
            "diag_render",
            f"读回：{paints} 帧 · 损坏 {damaged}（{rate:.0f}%）· 停留旧帧 {stale}"
            f" · 每帧 {paint_ms:.1f} ms",
        )
        # Gizmo mode and the trajectory editor mirror the same state the drag
        # path writes, so a hotkey or a failed solve cannot leave the panel
        # showing a pose that no longer exists.  The "显示 Gizmo" checkbox is
        # part of that mirror: the rail's 选择 / 手柄 buttons and the context
        # menu can toggle the handles without touching the panel.
        if self._has_item("kin_gizmo_enabled"):
            dpg.set_value(
                "kin_gizmo_enabled", bool(getattr(self.state, "gizmo_enabled", True))
            )
        if self._has_item("kin_gizmo_mode"):
            label = next(
                (
                    name
                    for name, mode_name in _GIZMO_MODE_LABELS.items()
                    if mode_name == getattr(self.state, "gizmo_mode", "translate")
                ),
                "平移",
            )
            dpg.set_value("kin_gizmo_mode", label)
        if self._has_item("kin_gizmo_target"):
            target = getattr(self.state, "gizmo_target", "scanner")
            label = next(
                (name for name, value in _GIZMO_TARGET_LABELS.items() if value == target),
                "末端 Scanner",
            )
            dpg.set_value("kin_gizmo_target", label)
        if self._has_item("kin_gizmo_frame"):
            frame = getattr(self.state, "gizmo_frame", "local")
            label = next(
                (name for name, value in _GIZMO_FRAME_LABELS.items() if value == frame),
                "局部",
            )
            dpg.set_value("kin_gizmo_frame", label)
        self._sync_trajectory_panel()
        sync_capture = getattr(self, "_sync_capture_panel", None)
        if sync_capture is not None:
            sync_capture()
        self._sync_action_states()

    def _sync_action_states(self) -> None:
        """Disables controls that cannot act, and mirrors the play state.

        Before this, "上一站 / 下一站 / 播放" stayed clickable with zero
        measurement stations -- the click did nothing and the button still
        looked live, which reads as a broken command in a control room.
        """
        dpg = self.dpg
        configure = getattr(dpg, "configure_item", None)
        if configure is None:
            return
        exists = getattr(dpg, "does_item_exist", None)
        has_stations = self.state.station_count > 0

        def update(tag: str, **kwargs: Any) -> None:
            if exists is not None and not exists(tag):
                return
            configure(tag, **kwargs)

        for tag in ("btn_prev_station", "btn_next_station", "btn_tb_prev", "btn_tb_next"):
            update(tag)
            self._set_disabled_look(tag, not has_stations)
        playing = bool(getattr(self, "_playing", False))
        play_label = "‖ 暂停" if playing else "» 播放"
        # The toolbar playback group mirrors the canvas transport capsule:
        # same live state, same disabled look when there are no stations.
        for tag in ("btn_play", "btn_tb_play"):
            update(tag, label=play_label)
            self._set_disabled_look(tag, not has_stations)

    def _set_disabled_look(self, tag: str, disabled: bool) -> None:
        """Greys a control out so "cannot act" is *visible*.

        ``configure_item(tag, enabled=False)`` looks like the obvious API, but
        DearPyGui drops the item theme of a disabled widget and keeps painting
        it in the global accent blue -- measured on 2.3.1: a bound grey theme
        renders blue the moment ``enabled`` goes false. A dead button that
        still looks live is worse than a grey one that is merely guarded, so
        the look comes from the theme and every action behind these tags
        refuses to run when there is nothing to act on.
        """
        bind = getattr(self.dpg, "bind_item_theme", None)
        if bind is None or not self._has_item(tag):
            return
        try:
            bind(tag, _DISABLED_THEME if disabled else 0)
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _sync_tree_checks(self) -> None:
        """Keeps the view-tab layer boxes, tree boxes and group rows in step."""
        dpg = self.dpg
        has_item = getattr(dpg, "does_item_exist", None)
        if has_item is None or has_item("chk_scan_reason_colors"):
            dpg.set_value(
                "chk_scan_reason_colors", bool(self.state.scan_reason_colors)
            )
        for layer_name, enabled in self.state.layers.items():
            for tag in (f"layer_chk_{layer_name}", f"obj_chk_{layer_name}"):
                if has_item is None or has_item(tag):
                    dpg.set_value(tag, enabled)
        for node_id, _label, layer in studio_state.SCENE_TREE:
            if not layer:
                continue
            tag = f"tree_chk_{node_id}"
            if has_item is None or has_item(tag):
                # Arm base / link rows have their own switch; all other rows
                # follow the layer.  Resolving both here keeps one source of
                # truth with the initial checkbox values.
                dpg.set_value(
                    tag, studio_state.tree_node_visible(self.state, node_id)
                )
        # A group row is "on" only when every member (layer and arm part) is
        # shown, which is what makes the click-to-toggle-all behaviour
        # predictable.
        for group_id in studio_state.TREE_GROUPS:
            tag = f"tree_group_{group_id}"
            if has_item is None or has_item(tag):
                dpg.set_value(
                    tag, studio_state.tree_group_visible(self.state, group_id)
                )
        # Hidden objects recede to the muted tier (name + badge), the way an
        # industrial tree greys out what the viewport is not drawing.  Cached
        # by state signature so a steady scene does not rebind 20 items/frame.
        signature = (
            str(getattr(self.state, "selected", "") or ""),
            tuple(sorted((k, bool(v)) for k, v in self.state.layers.items())),
            tuple(
                sorted(
                    (k, bool(v))
                    for k, v in (getattr(self.state, "arm_parts", None) or {}).items()
                )
            ),
        )
        if signature == getattr(self, "_tree_dim_sig", None):
            return
        self._tree_dim_sig = signature
        palette = studio_ui.PALETTE
        configure = getattr(dpg, "configure_item", None)
        for node_id, _label, layer in studio_state.SCENE_TREE:
            if not layer:
                continue
            hidden = not studio_state.tree_node_visible(self.state, node_id)
            self._apply_item_theme(f"tree_sel_{node_id}", self._tree_row_theme(node_id))
            if configure is not None and (has_item is None or has_item(f"tree_icon_{node_id}")):
                try:
                    configure(
                        f"tree_icon_{node_id}",
                        color=palette["text_muted"]
                        if hidden
                        else palette[studio_ui.TREE_TONES.get(layer, "text_dim")],
                    )
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
        for group_id in studio_state.TREE_GROUPS:
            hidden = not studio_state.tree_group_any_visible(self.state, group_id)
            self._apply_item_theme(f"tree_sel_{group_id}", self._tree_row_theme(group_id))
            if configure is not None and (has_item is None or has_item(f"tree_gicon_{group_id}")):
                try:
                    configure(
                        f"tree_gicon_{group_id}",
                        color=palette["text_muted"]
                        if hidden
                        else palette[studio_ui.TREE_TONES.get(group_id, "text_dim")],
                    )
                except Exception:  # pragma: no cover - depends on DPG build
                    pass

    def _apply(self, action: Mapping[str, Any]) -> None:
        studio_state.apply_action(self.state, action)
        kind = action.get("kind")
        if str(kind) in _PARAM_KINDS:
            # A semantic planning parameter changed. Until a plan built from the
            # new values is applied, the status bar must say so instead of
            # claiming "已同步" over a plan that no longer matches the form.
            self._params_dirty = True
        if getattr(self, "view_model", None) is not None and kind is not None:
            # Display-only kinds (station, joint, layer, view) are not edits and
            # must not invalidate the plan; DIRTY_KIND_DOMAINS holds the six
            # semantic ribbon controls.
            self._vm_queue_change(str(kind))
        if kind in ("station", "station_index"):
            # With a URDF loaded the arm is posed from joint_angles, not from the
            # station link frames, so a station change has to write the station's
            # joints back or the 3D arm simply does not move.  A station jump
            # issued by the playback cursor itself must not seek the cursor
            # back to the same station (that would fight a slider drag).
            if getattr(self, "_applying_cursor_station", False):
                self._sync_station_pose(align_cursor=False)
            else:
                self._sync_station_pose()
        kinematics_kinds = (
            "joint_limits", "joint", "joint_vector", "joint_home",
            "teach_save", "teach_recall", "teach_clear", "ik", "traj_recall",
        )
        if kind in (
            "layer", "station", "station_index", "fidelity", "sensor", "tree_visibility",
            "tree_group", "joint_limits", "joint", "joint_vector", "joint_home",
            "teach_recall", "ik", "traj_recall", "traj_add", "traj_insert",
            "traj_remove", "traj_clear", "traj_group_new", "traj_group_select",
            "traj_group_remove", "gizmo_mode", "gizmo_toggle",
            "gizmo_target", "gizmo_frame", "object_pose", "object_pose_reset",
        ):
            self._scene_dirty = True
            if kind in ("station", "station_index", "tree_visibility", "tree_group"):
                self._queue_previews()
        if kind == "scan_reason_colors":
            # Repaint the already evaluated result immediately: the next pump
            # sees an unchanged pose key and would otherwise keep the old
            # colours until the arm moves.
            self._scene_dirty = True
            cached = getattr(self, "_scan_result", None)
            if cached is not None and getattr(self, "_scan", None) is not None:
                try:
                    self._apply_scan_colors(cached)
                except Exception:  # pragma: no cover - bare test workspaces
                    pass
        if kind in kinematics_kinds:
            # A manual teach action owns the pose from now on. The frozen
            # timeline frame was selected by playback/seek, not by this edit:
            # leaving it installed made _current_frames() ignore joint_angles,
            # so the readouts moved while the arm stayed frozen. Playback
            # installs a new frame on the next cursor change and takes over
            # again, which is the intended authority order.
            self._timeline_frame = None
            # A slider drag already shows the new value; do not fight the user
            # by writing the slider back while it is being dragged.
            self._sync_kinematics(sync_sliders=(kind != "joint"))
            # The tool-mounted scanner and its preview follows every joint.
            self._queue_previews()
            if kind in ("joint", "joint_vector"):
                # A moving pose owns the frame budget.  The canvas paints the
                # new pose every tick; the sensor previews (one full-scene
                # read-back plus resize and lens pass each) wait for the
                # release, otherwise the arm advances in visible steps.  See
                # :meth:`_pose_drag_active`.
                self._mark_interacting()
                self._pose_drag_until = self._interact_until
        if kind in ("turntable", "turntable_toggle"):
            self._sync_kinematics(sync_sliders=False)
        if kind in (
            "turntable", "turntable_toggle", "object_pose", "object_pose_reset",
        ):
            # A fixture pose changes the probe geometry, the scan mesh and the
            # camera previews in one move. Deferred to pump() so a drag never
            # re-tessellates on the DPG callback thread.
            if str(action.get("name", "")) != "tracker":
                self._turntable_geometry_stale = True
            self._queue_previews()
        if kind in ("gizmo_target", "gizmo_frame", "gizmo_mode"):
            # The cached handle pose belongs to the previous target/axes;
            # reusing it on a damaged read would show a stale manipulator.
            self._gizmo_last_frame = None
            self._gizmo_last_camera = None
        if kind in ("layer", "tree_visibility", "tree_group"):
            self._sync_tree_checks()
        if kind == "gizmo_toggle":
            # The 运动学 tab's "显示 Gizmo" switch mirrors the same state; the
            # rail's 选择 / 手柄 buttons and the right-click menu change the
            # handles without touching that widget, which used to leave the
            # checkbox showing the opposite of the canvas.
            setter = getattr(self.dpg, "set_value", None)
            exists = getattr(self.dpg, "does_item_exist", None)
            try:
                has_switch = exists is None or exists("kin_gizmo_enabled")
            except Exception:  # pragma: no cover - fake/legacy DPG
                has_switch = False
            if setter is not None and has_switch:
                try:
                    setter(
                        "kin_gizmo_enabled",
                        bool(getattr(self.state, "gizmo_enabled", True)),
                    )
                except Exception:  # pragma: no cover - item gone
                    pass
        if kind == "view":
            name = str(action.get("name", ""))
            enabled = bool(self.state.views.get(name))
            self.view_windows[name] = enabled
            # Panel visibility is applied by _arrange_previews, which keeps
            # every checked feed on screen and moves the primary anchor on
            # when it is closed.  Opening a feed makes it the primary one.
            if enabled:
                self._preview_tab = name
            for tag in (
                f"chk_{name}",
                f"menu_view_{name}",
                f"view_toggle_{name}",
                f"pick_view_{name}",
            ):
                exists = getattr(self.dpg, "does_item_exist", None)
                if exists is None or exists(tag):
                    self.dpg.set_value(tag, enabled)
            if enabled:
                self._queue_previews()
            # Opening or closing a preview changes how much width the workspace
            # may take, so the re-flow (and the wall placement) is deferred to
            # pump() like every other DPG/GUI-state transition.
            self._layout_dirty = True
        if kind == "detections":
            for name in ("tracker_left", "tracker_right"):
                self._paint_preview(name)
        if kind == "marker_ids":
            for name in ("tracker_left", "tracker_right"):
                self._paint_preview(name)
        if kind in _SCORE_POSE_KINDS:
            # A pose-bearing edit invalidates the plate.  The flag -- not the
            # throttle -- is what guarantees the *last* state of a drag is
            # scored: see :meth:`_pump_pose_score`.
            self._score_final_dirty = True
        # One short Chinese line per interaction; the raw action id
        # ("layer:markers:off") belongs in the diagnostic tab, not in the hint.
        hint = {
            "layer": "图层已更新",
            "tree_visibility": "对象可见性已更新",
            "tree_group": "整组可见性已更新",
            "view": "预览停靠条已更新",
            "turntable": (
                f"转台 {self.state.turntable_angle_deg:.0f}° · 工件已旋转"
                if getattr(self.state, "turntable_enabled", False)
                else "转台未启用"
            ),
            "turntable_toggle": (
                "转台已启用" if getattr(self.state, "turntable_enabled", False)
                else "转台已关闭"
            ),
            "station": f"站点 {self.state.station_index + 1}/{self.state.station_count}"
            if self.state.station_count > 0 else "无测量站点",
            "fidelity": "保真度已修改（待应用）",
            "sensor": "传感器已修改（待应用）",
            "target_coverage": "目标覆盖率已修改（待应用）",
            "safety_margin": "碰撞余量已修改（待应用）",
            "tracker_n_min": "Tracker N_min 已修改（待应用）",
            "occlusion": "遮挡判据已切换（待应用）",
            "urdf": "URDF 已加载" if self.state.urdf_path else "",
            "view_mode": "预览模式已切换",
            "ik": "IK 已求解",
            "teach_save": f"已记录示教点 {len(self.state.teach_points)}",
            "teach_recall": "已调用示教点",
            "teach_clear": "示教点已清空",
            "gizmo_mode": (
                "Gizmo 平移模式：拖动箭头移动工具坐标系"
                if getattr(self.state, "gizmo_mode", "") == "translate"
                else "Gizmo 旋转模式：拖动圆环旋转工具坐标系"
            ),
            "gizmo_toggle": (
                "Gizmo 已显示" if getattr(self.state, "gizmo_enabled", True)
                else "Gizmo 已隐藏（坐标系仍显示）"
            ),
            "gizmo_target": (
                f"Gizmo 操作对象：{next((name for name, value in _GIZMO_TARGET_LABELS.items() if value == self.state.gizmo_target), self.state.gizmo_target)}"
            ),
            "gizmo_frame": (
                "Gizmo 世界坐标系（W 切回局部）"
                if getattr(self.state, "gizmo_frame", "local") == "world"
                else "Gizmo 局部坐标系（W 切到世界）"
            ),
            "object_pose": (
                "Tracker 位姿已更新（绕三脚架云台关节旋转）"
                if str(action.get("name", "")) == "tracker"
                else "被测物位姿已更新"
            ),
            "object_pose_reset": "位姿已复位到配置姿态",
            "traj_add": f"已添加轨迹点（本组 {len(self.state.trajectory.group().points)} 点）",
            "traj_insert": f"已插入轨迹点（本组 {len(self.state.trajectory.group().points)} 点）",
            "traj_recall": "已回到所选轨迹点",
            "traj_remove": f"已删除轨迹点（本组 {len(self.state.trajectory.group().points)} 点）",
            "traj_clear": "本组轨迹点已清空",
            "traj_group_new": f"已新建 {self.state.trajectory.group().name}",
            "traj_group_select": f"当前 {self.state.trajectory.group().name}",
            "traj_group_remove": "轨迹组已删除",
            "detections": (
                "Tracker 识别叠加已开启" if self.state.show_detections
                else "Tracker 识别叠加已关闭"
            ),
            "marker_ids": (
                "Tracker 编号标签已显示" if self.state.show_marker_ids
                else "Tracker 编号标签已隐藏"
            ),
        }.get(str(kind))
        if hint:
            if kind == "view" and not any(
                bool(enabled)
                for enabled in (getattr(self.state, "views", None) or {}).values()
            ):
                # The last feed was closed and the dock is about to collapse;
                # name the always-visible toolbar entry instead of a generic
                # "preview bar updated".
                hint = "传感器预览已全部收起 · 顶部「▽ 预览」可重新打开"
            self._status_hint = hint
        self._refresh_labels()

    def _toggle_playback(self) -> None:
        if self.state.station_count <= 0:
            # The button is greyed out; this guard is what makes the greying
            # honest instead of relying on DearPyGui's invisible enabled flag.
            self._status_hint = "无测量站点，无法回放"
            self._refresh_labels()
            return
        self._playing = not self._playing
        self._last_playback_tick = 0.0  # advance on the very next pump
        self.state.last_action = f"playback:{'on' if self._playing else 'off'}"
        self._status_hint = "回放中" if self._playing else "回放已暂停"
        self._refresh_labels()

    def _timeline_time_for_station(self, simulation: Any, index: int) -> Optional[float]:
        """Time sample at which the view-model timeline reaches station ``index``."""
        try:
            times = tuple(float(value) for value in (simulation.sample_times or ()))
        except (TypeError, ValueError):  # pragma: no cover - defensive
            times = ()
        frames = simulation.frames or ()
        if frames and len(frames) == len(times):
            # Native timeline: every interpolated frame is stamped with the
            # waypoint it has reached, so the first frame carrying this index
            # is the moment the arm sits on the station.
            for position, frame in enumerate(frames):
                if isinstance(frame, Mapping) and frame.get("waypoint_index") == index:
                    return float(times[position])
        waypoints = simulation.waypoint_times or ()
        if 0 <= index < len(waypoints):
            return float(waypoints[index])
        # Legacy station timeline: one sample per station.
        if (
            len(times) == int(getattr(self.state, "station_count", 0) or 0)
            and 0 <= index < len(times)
        ):
            return float(times[index])
        return None

    def _sync_timeline_to_station(self, index: int) -> None:
        """Moves the simulation cursor to the frame that shows station ``index``.

        The station buttons and score-alert locators change ``station_index``
        directly and bypass the playback cursor.  Without this hand-over the
        panel kept reporting the old frame, the next playback tick stomped the
        station pose with the old timeline frame, and the evidence shown next
        to the 3D preview described a different pose than the one rendered.
        """
        view_model = getattr(self, "view_model", None)
        simulation = getattr(view_model, "simulation", None)
        dispatch = getattr(view_model, "dispatch", None)
        if simulation is None or dispatch is None:
            return
        target = self._timeline_time_for_station(simulation, index)
        if target is None:
            return
        try:
            current = float(simulation.cursor.time_s)
        except Exception:  # pragma: no cover - defensive
            current = None
        if current is not None and abs(current - target) <= 1e-9:
            return
        try:
            dispatch("simulation", command="seek_time", value=target)
        except Exception as exc:  # pragma: no cover - a rejected seek must not break the click
            self._status_hint = f"时间轴定位被拒绝：{type(exc).__name__}: {exc}"

    def _sync_station_pose(self, align_cursor: bool = True) -> None:
        """Writes the current station's joint vector into the teaching model.

        No-op without a URDF: the arm skeleton then follows
        ``station_link_frames`` directly. With a URDF the two representations
        must agree, otherwise the sliders, the 3D arm and the tool previews all
        keep showing the manual pose while the status bar claims station N.

        ``align_cursor`` keeps the playback cursor on the same station so the
        timeline slider/readout and the frame evidence follow the click.  The
        playback cursor's own station jumps pass ``False`` to avoid a seek
        loop.
        """
        kin = getattr(self, "_robot_kin", None)
        if kin is None:
            return
        stations = self.payload.get("station_joint_angles") or []
        index = self.state.station_index
        if not (0 <= index < len(stations)):
            return
        joints = [float(value) for value in stations[index]]
        if len(joints) != kin.dof:
            return
        self.state.joint_angles = joints
        self._sync_kinematics(sync_sliders=True)
        self._scene_dirty = True
        if align_cursor:
            self._sync_timeline_to_station(index)

    def _playback_step(self) -> None:
        """Advance one station during playback without touching the 3D GPU scene.

        Playback is driven from :meth:`pump` inside the manual render loop, so
        no DearPyGui ``set_frame_callback`` is ever queued. DPG 2.x cannot
        cancel a queued frame callback and flushes it during viewport teardown;
        a tick running there would touch an unadopted thread and abort the
        process. Driving playback from our own loop removes that queue entirely.

        The 3D scene is refreshed only on explicit user actions (parameter
        change, replan, camera drag); playback repaints the CPU previews only.
        """
        self._apply({"kind": "station", "value": 1})
        if getattr(self, "_robot_kin", None) is None:
            # A-06: without a URDF teaching model, the 3D arm skeleton is the
            # fallback and follows the station frame. Mark it dirty so the
            # next pump repaints it (with a URDF, joints own the pose already).
            self._scene_dirty = True
        self._queue_previews()
        self._refresh_labels()

    def _recover_from_pump_failure(self, exc: BaseException) -> None:
        """Keep the session alive after one bad ``pump()`` frame.

        The manual render loop used to call ``pump()`` bare.  Any exception --
        a texture payload that does not match its tag, a widget closed
        mid-frame, a preview renderer hiccup -- bubbled out of ``run_studio()``,
        destroyed the DPG context and ended the session with exit 2.  To the
        operator that looks exactly like "orbit / zoom / pan worked at first,
        then the whole window stopped responding": the camera is fine, the loop
        that reads its input is gone.  A transient failure must cost one frame,
        not the whole session.

        This runs on the render thread after the exception.  It only resets
        state and writes diagnostics, and must never raise itself.  Repeated
        identical failures are throttled so a persistent problem produces one
        readable line every few seconds instead of flooding the console.
        """
        import traceback

        key = f"{type(exc).__name__}:{str(exc)[:120]}"
        now = time.perf_counter()
        count = int(getattr(self, "_pump_failure_count", 0)) + 1
        self._pump_failure_count = count
        previous = getattr(self, "_pump_failure_key", None)
        reported_at = float(getattr(self, "_pump_failure_at", 0.0))
        self._pump_failure_key = key
        if key != previous or now - reported_at >= _PUMP_FAILURE_LOG_S:
            self._pump_failure_at = now
            try:
                detail = "".join(
                    traceback.format_exception(
                        type(exc), exc, exc.__traceback__, limit=6
                    )
                ).strip()
                print(
                    f"[studio] pump() frame failed ({key}); recovering:\n{detail}",
                    file=sys.stderr,
                    flush=True,
                )
                self._log_event(
                    "ERROR",
                    f"渲染帧异常已自动恢复（第 {count} 次）：{key}",
                    source="pump",
                )
                self._status_hint = f"渲染帧已自动恢复：{type(exc).__name__}"
            except Exception:  # pragma: no cover - diagnostics never fail
                pass
        # Minimal, side-effect-free reset.  Deliberately do NOT touch any
        # gesture flag: a failure during a drag must not amputate the gesture
        # the operator is still holding (a live-DPG probe showed that clearing
        # _drag_pos mid-drag silently dropped that orbit).  Stale gestures are
        # already healed by _reconcile_input_state() + the input watchdog on
        # the next frame.  Only the paint state is forced: one full-resolution
        # repaint on the next tick, with the half-written preview queue dropped.
        # Leaving _canvas_texture alone lets _upload_canvas() realign the widget
        # with the full texture through its normal configure_item path.
        for name, value in (
            ("_canvas_scale", 1.0),
            ("_last_scene_paint", 0.0),
            ("_scene_dirty", True),
            ("_previews_dirty", False),
            ("_previews_pending", None),
        ):
            try:
                setattr(self, name, value)
            except Exception:  # pragma: no cover - defensive
                pass

    # ------------------------------------------------------------------
    # Pose score: geometry binding, inputs, cadence, plate
    # ------------------------------------------------------------------
    def _score_forward_kinematics(self, q: Any) -> Any:
        """FK for the *drawn* arm, or ``None`` when no URDF is loaded.

        The singular-value metric is a property of the arm on screen.  With a
        wireframe stand-in there is no chain to differentiate, and returning
        ``None`` makes the metric honestly absent instead of inventing 1.0.
        """
        kin = getattr(self, "_robot_kin", None)
        if kin is None:
            return None
        try:
            return kin.forward_kinematics(q)
        except Exception:  # pragma: no cover - kernel dependent
            return None

    def _score_geometry_key(self) -> Tuple[Any, ...]:
        """Cheap fingerprint of everything the collision BVH is built from.

        Converting a 200 k-vertex part to numpy on every scored tick would cost
        more than all four probes together, so the build is only re-run when
        this key changes: a different part, a different turntable angle, a
        different capsule radius set, or a different fidelity tier.
        """
        state = getattr(self, "state", None)
        dataset = (getattr(self, "payload", {}) or {}).get("scene_dataset") or {}
        workpiece = dataset.get("workpiece") or {}
        turning = bool(getattr(state, "turntable_enabled", False))
        angle = (
            round(float(getattr(state, "turntable_angle_deg", 0.0)), 1) if turning else 0.0
        )
        return (
            id(getattr(self, "_imported_geometry", None)),
            _size_of(workpiece.get("vertices")),
            _size_of(workpiece.get("triangles")),
            angle,
            _size_of(dataset.get("obstacles")),
            _size_of(dataset.get("link_radii_mm")),
            str(getattr(state, "fidelity", "mid")),
            id(getattr(self, "_urdf", None)),
        )

    def _configure_score_scene(self, engine: Any) -> None:
        """Rebuilds the collision probe's BVH for the geometry now on screen."""
        key = self._score_geometry_key()
        if key == getattr(self, "_score_geom_key", None):
            return
        self._score_geom_key = key
        state = getattr(self, "state", None)
        dataset = (getattr(self, "payload", {}) or {}).get("scene_dataset") or {}
        build = getattr(self, "_preview_workpiece", None)
        workpiece: Dict[str, Any]
        try:
            workpiece = build() if build is not None else dict(dataset.get("workpiece") or {})
        except Exception:  # a partially built workspace: fall back to the payload
            workpiece = dict(dataset.get("workpiece") or {})
        obstacles = [dict(item) for item in (dataset.get("obstacles") or [])]
        radii = [
            float(value)
            for value in (dataset.get("link_radii_mm") or [])
            if float(value) > 0.0
        ]
        names = [str(item.get("id") or f"障碍 {index + 1}") for index, item in enumerate(obstacles)]
        try:
            engine.configure_scene(
                workpiece,
                obstacles,
                radii,
                fidelity=str(getattr(state, "fidelity", "mid")),
                obstacle_names=names,
                urdf=getattr(self, "_urdf", None),
            )
        except Exception as exc:  # pragma: no cover - kernel dependent
            self._score_last_error = f"碰撞几何装配失败：{type(exc).__name__}"
        self._score_masks.clear()

    def _score_inputs(self, now: float) -> Optional[pose_probe.PoseInputs]:
        """Assembles one :class:`pose_probe.PoseInputs` from the live workspace.

        Everything comes from the widgets' own sources -- the drawn link frames,
        the drawn sensor frame, the previews' camera rig and markers, the
        coverage result the canvas is coloured by -- so the score can disagree
        with the picture only if the picture is wrong.
        """
        state = getattr(self, "state", None)
        engine = getattr(self, "_score_engine", None)
        if state is None or engine is None:
            return None
        try:
            frames = self._current_frames()
        except Exception:  # pragma: no cover - partially built workspace
            return None
        if not frames:
            # Nothing drawn, nothing to score.  A 0 here would read as "this
            # pose is bad" instead of "there is no pose".
            return None
        q = [float(value) for value in (getattr(state, "joint_angles", None) or [])]
        # The jog history is what the continuity score measures when the arm is
        # not sitting on a planned station; pushing before observe() keeps the
        # just-landed pose inside the window being scored.
        engine.continuity.push(now, q)
        self._configure_score_scene(engine)
        context: Dict[str, Any] = {}
        build = getattr(self, "_preview_context", None)
        if build is not None:
            try:
                context = build()
            except Exception:  # pragma: no cover - preview chain unavailable
                context = {}
        markers = dict(context.get("markers") or {})
        cameras = list(context.get("cameras_2d") or [])
        occluders: List[Tuple[Any, Any]] = []
        workpiece = context.get("workpiece") or {}
        if _size_of(workpiece.get("vertices")) and _size_of(workpiece.get("triangles")):
            occluders.append((workpiece.get("vertices"), workpiece.get("triangles")))
        index = int(getattr(state, "station_index", -1))
        result = getattr(self, "_scan_result", None)
        if result is not None and bool(getattr(result, "available", False)):
            mask = getattr(result, "coverage", None)
            if mask is not None and index >= 0:
                # Remembered per station: cross-station redundancy is only
                # knowable from the masks of stations already visited.
                try:
                    self._score_masks[index] = np.asarray(mask, dtype=bool)
                except Exception:  # pragma: no cover - defensive
                    pass
        overlap = engine.overlap_for(self._score_masks, index) if index >= 0 else 0.0
        series = None
        series_index = -1
        planned = engine.series_of(getattr(self, "payload", {}) or {})
        if planned and 0 <= index < len(planned):
            station_q = list(planned[index][0])
            if len(station_q) == len(q) and q:
                gap = max(abs(float(a) - float(b)) for a, b in zip(station_q, q))
                if gap <= _SCORE_SERIES_TOL_RAD:
                    series, series_index = planned, index
        sensor = self._sensor_frame()
        tool = float(np.linalg.norm(self._flange_to_sensor_matrix()[:3, 3]))
        return pose_probe.PoseInputs(
            joint_angles=q,
            external_axis_deg=float(getattr(state, "turntable_angle_deg", 0.0))
            if getattr(state, "turntable_enabled", False)
            else 0.0,
            link_frames=frames,
            sensor_matrix=sensor,
            markers=markers,
            cameras=cameras,
            coverage=result,
            coverage_target=float(getattr(state, "target_coverage", 0.95) or 0.95),
            overlap_ratio=overlap,
            safety_margin_mm=float(getattr(state, "safety_margin_mm", 5.0) or 5.0),
            sensor_offset_mm=tool,
            limits=list(getattr(state, "joint_limits", ()) or ()),
            station_index=index,
            timestamp=now,
            series=series,
            series_index=series_index,
        )

    def _pump_pose_score(self, now: Optional[float] = None) -> bool:
        """Scores the current pose at >= 10 Hz.  Returns True when it wrote.

        The throttle is a *cadence*, not a lossy filter: ``_score_final_dirty``
        is set by every pose-bearing action in :meth:`_apply`, so a gesture's
        last state is always scored even if the throttle swallowed the ticks
        that happened while the pointer was still down.  A score that stops one
        frame before the arm does is worse than no score at all.
        """
        engine = getattr(self, "_score_engine", None)
        if engine is None:
            return False
        stamp = time.perf_counter() if now is None else float(now)
        forced = bool(getattr(self, "_score_final_dirty", False))
        if not forced and (stamp - float(getattr(self, "_score_last_tick", 0.0) or 0.0)) < _SCORE_MIN_INTERVAL_S:
            return False
        inputs = self._score_inputs(stamp)
        if inputs is None:
            return False
        try:
            snapshot = engine.observe(inputs)
        except Exception as exc:  # a score must never take the window down
            key = f"{type(exc).__name__}: {exc}"
            if key != getattr(self, "_score_last_error", ""):
                self._score_last_error = key
                print(f"[studio] pose score failed: {key}", file=sys.stderr)
            return False
        self._score_last_error = ""
        self._score_last_tick = stamp
        self._score_final_dirty = False
        self._score_snapshot = snapshot
        self._apply_score_hud(snapshot)
        self._refresh_score_strip(snapshot)
        self._note_score_result(snapshot)
        return True

    def _note_score_result(self, snapshot: pose_score.PoseStateSnapshot) -> None:
        """Logs score *transitions*, not every tick.

        Ten scored poses a second would push everything else out of the console
        buffer; what an operator (or a bug report) needs is the moment the pose
        stops being acceptable, which is exactly a change of grade or of the
        blocking verdict.
        """
        bucket = (snapshot.letter, bool(snapshot.blocked))
        if bucket == getattr(self, "_score_log_bucket", None):
            return
        self._score_log_bucket = bucket
        worst = min(snapshot.sub_scores(), key=lambda sub: sub.score, default=None)
        detail = f"最弱 {worst.label} {worst.score:.0f}" if worst is not None else "无可用分项"
        self._log_event(
            "WARN" if bucket[1] or snapshot.total < 70.0 else "INFO",
            f"位姿得分 {snapshot.total:.0f} · {snapshot.letter} {snapshot.word}"
            f"（{detail} · {len(snapshot.alerts)} 条告警）",
            source="score",
        )

    @staticmethod
    def _score_evidence(sub: Any) -> str:
        """One line of evidence: metric, threshold, then the dominant cause.

        Deliberately one row: the expanded card is 308 px wide, and the *full*
        metric table (every collision pair, every rejected bucket, every jump)
        lives one click away in the diagnostic tab, where it can be read.
        """
        if sub is None:
            return ""
        if not getattr(sub, "available", True):
            return f"不可用：{getattr(sub, 'detail', '') or '本帧未评估'}"
        label = _SCORE_HEADLINE_METRIC.get(str(getattr(sub, "key", "")), "")
        row = None
        for candidate in getattr(sub, "metrics", ()) or ():
            if candidate.label == label:
                row = candidate
                break
        if row is None and getattr(sub, "metrics", None):
            row = sub.metrics[0]
        parts: List[str] = []
        if row is not None:
            text = f"{row.label} {row.value}"
            if row.threshold:
                text += f"（{row.threshold}）"
            parts.append(text)
        for reason in getattr(sub, "reasons", ()) or ():
            parts.append(str(reason))
            break
        detail = str(getattr(sub, "detail", "") or "")
        if detail and len(parts) < 2:
            parts.append(detail)
        return " · ".join(parts)

    def _apply_score_hud(self, snapshot: pose_score.PoseStateSnapshot) -> None:
        """Writes one snapshot onto the card.  Pure rendering, no measuring."""
        dpg = self.dpg
        set_value = getattr(dpg, "set_value", None)
        configure = getattr(dpg, "configure_item", None)
        bind = getattr(dpg, "bind_item_theme", None)

        def write(tag: str, value: Optional[str], **kwargs: Any) -> None:
            if not self._has_item(tag):
                return
            try:
                if value is not None and set_value is not None:
                    set_value(tag, value)
                if kwargs and configure is not None:
                    configure(tag, **kwargs)
            except Exception:  # pragma: no cover - depends on DPG build
                pass

        def tint(tag: str, tone: str) -> None:
            if bind is None or not self._has_item(tag):
                return
            try:
                bind(
                    tag,
                    studio_ui.SCORE_TEXT_THEMES.get(
                        tone, studio_ui.SCORE_TEXT_THEMES["idle"]
                    ),
                )
            except Exception:  # pragma: no cover - depends on DPG build
                pass

        tone = str(getattr(snapshot, "tone", "idle"))
        write("score_total_text", f"{float(snapshot.total):.0f}")
        tint("score_total_text", tone)
        write("score_grade_text", f"{snapshot.letter} · {snapshot.word}")
        tint("score_grade_text", tone)
        blocked = [
            sub.label for sub in snapshot.sub_scores() if bool(getattr(sub, "blocked", False))
        ]
        if blocked:
            write(
                "score_blocker",
                "× 阻断：" + " / ".join(blocked) + f"　总分封顶 {snapshot.total:.0f}",
                show=True,
            )
            tint("score_blocker", "error")
        else:
            write("score_blocker", "", show=False)
        for key in pose_score.DIMENSIONS:
            sub = snapshot.sub(key)
            if sub is None:
                row_tone, glyph, value, fill = "idle", studio_ui.SCORE_GLYPHS["idle"], "—", 0.0
            elif not bool(getattr(sub, "available", True)):
                row_tone, glyph, value, fill = "idle", studio_ui.SCORE_GLYPHS["idle"], "不可用", 0.0
            else:
                row_tone = studio_ui.score_tone(sub.score, bool(getattr(sub, "blocked", False)))
                glyph = studio_ui.SCORE_GLYPHS.get(row_tone, studio_ui.SCORE_GLYPHS["idle"])
                value = f"{float(sub.score):.0f}"
                fill = max(0.0, min(1.0, float(sub.score) / 100.0))
            write(f"score_dot_{key}", glyph)
            tint(f"score_dot_{key}", row_tone)
            if self._has_item(f"score_bar_{key}") and set_value is not None:
                try:
                    set_value(f"score_bar_{key}", float(fill))
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
            if bind is not None and self._has_item(f"score_bar_{key}"):
                try:
                    bind(
                        f"score_bar_{key}",
                        studio_ui.SCORE_BAR_THEMES.get(
                            row_tone, studio_ui.SCORE_BAR_THEMES["idle"]
                        ),
                    )
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
            write(f"score_val_{key}", value)
            tint(f"score_val_{key}", row_tone)
            write(f"score_ev_{key}", self._score_evidence(sub))
        self._apply_score_alerts(snapshot)
        reports = getattr(getattr(self, "_score_engine", None), "last_reports", None) or {}
        self._sync_collision_highlight(reports.get("collision"))
        stamp = time.strftime("%H:%M:%S", time.localtime(float(snapshot.timestamp) or time.time()))
        write(
            "score_stamp",
            f"第 {int(getattr(snapshot, 'sequence', 0))} 次评分 · {stamp} · "
            f"站点 {int(getattr(snapshot, 'station_index', -1)) + 1 if int(getattr(snapshot, 'station_index', -1)) >= 0 else '—'}",
        )
        self._status_score = f"{snapshot.total:.0f} {snapshot.letter}"

    # -- collision highlight ---------------------------------------------
    @staticmethod
    def _collision_highlight_links_from_report(report: Any) -> frozenset:
        """Link indices that must be painted red for this collision report.

        Only an actual collision (``collided`` / negative clearance) highlights
        the arm -- a pose merely eating into the clearance margin keeps the
        authored colours so red always means "penetrating", matching the HUD's
        blocking tier.  For a self-collision both bodies are collected; for an
        arm-vs-workpiece pair the arm link is the one that turns red.
        """
        if report is None or not bool(getattr(report, "available", False)):
            return frozenset()
        if not bool(getattr(report, "collided", False)):
            return frozenset()
        pairs = list(getattr(report, "pairs", ()) or ())
        if not pairs:
            return frozenset()
        severe = [
            pair for pair in pairs if float(getattr(pair, "distance_mm", 0.0)) <= 0.0
        ]
        if not severe:
            severe = [
                min(pairs, key=lambda item: float(getattr(item, "distance_mm", 0.0)))
            ]
        links = set()
        for pair in severe:
            try:
                first = int(getattr(pair, "link_index", -1))
            except (TypeError, ValueError):
                first = -1
            if first >= 0:
                links.add(first)
            other = getattr(pair, "other_link_index", None)
            if other is not None:
                try:
                    second = int(other)
                except (TypeError, ValueError):
                    second = -1
                if second >= 0:
                    links.add(second)
        return frozenset(links)

    def _clear_collision_highlight(self) -> None:
        """Removes every red shell from the scene and the transform table."""
        names = list(getattr(self, "_collision_highlight_names", []) or [])
        scene = getattr(self, "scene", None)
        if names and scene is not None and hasattr(scene, "remove_geometry"):
            for name in names:
                try:
                    if hasattr(scene, "has_geometry") and not scene.has_geometry(name):
                        continue
                    scene.remove_geometry(name)
                except Exception:  # pragma: no cover - depends on Open3D build
                    pass
        props = getattr(self, "_added_props", None)
        boxes = getattr(self, "_prop_boxes", None)
        for name in names:
            if props is not None:
                props.pop(name, None)
            if boxes is not None:
                boxes.pop(name, None)
        if names:
            bindings = getattr(self, "_pose_bindings", None)
            if bindings:
                dead = set(names)
                self._pose_bindings = [
                    entry for entry in bindings if entry[0] not in dead
                ]
        self._collision_highlight_names = []

    def _apply_collision_highlight(self) -> bool:
        """Rebuilds the red shells for :attr:`_collision_highlight_links`.

        Geometry is built at the scene's reference frames (the same table the
        arm itself was uploaded with) and then bound into ``_pose_bindings`` so
        the existing per-link delta moves the highlight rigidly with its link.
        Nothing here is rebuilt on a normal frame: only a collision appearing,
        clearing, or a full scene rebuild runs this.
        """
        self._clear_collision_highlight()
        links = {
            int(index)
            for index in (getattr(self, "_collision_highlight_links", frozenset()) or ())
        }
        urdf = getattr(self, "_urdf", None)
        if not links or urdf is None:
            return False
        state = getattr(self, "state", None)
        layers = getattr(state, "layers", None) or {}
        if not bool(layers.get("arm", True)):
            return False
        scene = getattr(self, "scene", None)
        o3d = getattr(self, "o3d", None)
        if scene is None or o3d is None or not hasattr(scene, "add_geometry"):
            return False
        reference = getattr(self, "_pose_ref_frames", None)
        if not reference:
            # The scene has not been populated yet; ``_populate_scene`` calls
            # this again once its transform table exists.
            return False
        links = {index for index in links if 0 <= index < len(urdf.links)}
        # Only paint shells for links the operator still shows: hiding the
        # joint-link row must not re-add red copies of the hidden links.  The
        # tip link is replaced by the mounted Scanner, so it never has a shell.
        links = {
            index
            for index in links
            if index < len(urdf.links) - 1
            and self._arm_part_visible(
                "arm_base" if index == 0 else "arm_links"
            )
        }
        if not links:
            return False
        try:
            shells = urdf_visual.build_link_highlight_meshes(
                o3d,
                urdf,
                reference,
                sorted(links),
                grow_mm=_COLLISION_HL_GROW_MM,
                color_rgb=_COLLISION_HL_RGB,
            )
        except Exception:  # pragma: no cover - malformed URDF visuals
            return False
        tip_tag = f"urdf:{urdf.links[-1].name}:" if urdf.links else ""
        added: List[str] = []
        for name, geometry, owner in shells:
            # Mirrors _populate_scene: the tip link's gripper is replaced by
            # the mounted scanner, so there is no gripper metal to paint.
            if tip_tag and name.startswith(tip_tag):
                continue
            highlight_name = f"{_COLLISION_HL_PREFIX}{name}"
            try:
                self._add_material(highlight_name, geometry, "defaultLit")
            except Exception:  # pragma: no cover - scene add failure
                continue
            # The shell is a visual overlay, not an extra object: keep it out
            # of the picker/inspector bounds so selection still refers to the
            # arm link underneath.
            boxes = getattr(self, "_prop_boxes", None)
            if boxes is not None:
                boxes.pop(highlight_name, None)
            bindings = getattr(self, "_pose_bindings", None)
            if bindings is None:
                bindings = self._pose_bindings = []
            bindings.append((highlight_name, int(owner)))
            added.append(highlight_name)
        self._collision_highlight_names = added
        if added:
            self._update_pose_transforms()
        return bool(added)

    def _sync_collision_highlight(self, report: Any) -> bool:
        """Matches the red shells to one collision report; True if changed."""
        desired = self._collision_highlight_links_from_report(report)
        if desired == getattr(self, "_collision_highlight_links", frozenset()):
            return False
        self._collision_highlight_links = desired
        self._apply_collision_highlight()
        # A score tick can land while the canvas is idle; the next paint must
        # show (or clear) the red shells.
        try:
            self._scene_dirty = True
        except Exception:  # pragma: no cover - bare test double
            pass
        return True

    def _collision_highlight_state(self) -> Dict[str, Any]:
        """Plain-data snapshot of the highlight for the exported score report."""
        links = sorted(
            int(index)
            for index in (getattr(self, "_collision_highlight_links", frozenset()) or ())
        )
        urdf = getattr(self, "_urdf", None)
        names: List[str] = []
        if urdf is not None:
            for index in links:
                if 0 <= index < len(urdf.links):
                    names.append(
                        str(getattr(urdf.links[index], "name", f"link_{index}"))
                    )
        return {
            "active": bool(links),
            "link_indices": links,
            "link_names": names,
            "meshes": len(getattr(self, "_collision_highlight_names", ()) or ()),
            "color_rgb": list(_COLLISION_HL_RGB),
        }

    def _apply_score_alerts(self, snapshot: pose_score.PoseStateSnapshot) -> None:
        """Fills the three alert rows, worst first, and hides the leftovers.

        The order comes from ``Alert.sort_key`` (severity, then code), so the
        row the eye lands on first is the one that blocks the pose.
        """
        dpg = self.dpg
        configure = getattr(self.dpg, "configure_item", None)
        set_value = getattr(dpg, "set_value", None)
        bind = getattr(dpg, "bind_item_theme", None)
        self._score_alerts = list(snapshot.alerts or ())
        rows = int(studio_ui.SCORE_HUD_ALERT_ROWS)
        for slot in range(rows):
            tag = f"score_alert_row_{slot}"
            if not self._has_item(tag):
                continue
            alert = self._score_alerts[slot] if slot < len(self._score_alerts) else None
            if alert is None:
                if configure is not None:
                    try:
                        configure(tag, show=False)
                    except Exception:  # pragma: no cover - depends on DPG build
                        pass
                continue
            tone = {"error": "error", "warn": "warn"}.get(str(alert.severity), "idle")
            text = f"{alert.title}"
            if alert.detail:
                text += f" —— {alert.detail}"
            if set_value is not None:
                try:
                    set_value(f"score_alert_glyph_{slot}", alert.glyph)
                    set_value(f"score_alert_text_{slot}", text)
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
            if bind is not None:
                try:
                    bind(
                        f"score_alert_glyph_{slot}",
                        studio_ui.SCORE_TEXT_THEMES.get(
                            tone, studio_ui.SCORE_TEXT_THEMES["idle"]
                        ),
                    )
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
            if configure is not None:
                try:
                    configure(tag, show=True)
                except Exception:  # pragma: no cover - depends on DPG build
                    pass

    def _locate_score_alert(self, index: int) -> bool:
        """Jumps to what an alert is about: the joint, the cage, the plan.

        The target comes from the *report* behind the alert (``last_reports``),
        never from parsing the alert's own text: a label is for reading, an
        index is for locating.
        """
        alerts = list(getattr(self, "_score_alerts", ()) or ())
        if index < 0 or index >= len(alerts):
            return False
        alert = alerts[index]
        locate = dict(getattr(alert, "locate", {}) or {})
        kind = str(locate.get("kind", "tab"))
        engine = getattr(self, "_score_engine", None)
        reports = dict(getattr(engine, "last_reports", {}) or {})
        if kind == "collision":
            pairs = list(getattr(reports.get("collision"), "pairs", ()) or ())
            if not pairs:
                return self._open_score_tab()
            nearest = min(pairs, key=lambda pair: pair.distance_mm)
            frames = self._current_frames()
            if 0 <= int(nearest.link_index) < len(frames):
                origin = np.asarray(frames[int(nearest.link_index)], dtype=float)[:3, 3]
                self._focus_world_point(
                    origin,
                    f"碰撞定位：关节 {int(nearest.link_index) + 1} ↔ {nearest.target}"
                    f"（{float(nearest.distance_mm):.1f} mm）",
                )
                return True
            return self._open_score_tab()
        if kind == "marker":
            frame = self._sensor_frame()
            if frame is None:
                return self._open_score_tab()
            report = reports.get("tracker")
            missing = list(getattr(report, "missing", ()) or ())
            note = f"（{len(missing)} 个未配对：{', '.join(missing[:4])}）" if missing else ""
            self._focus_world_point(
                np.asarray(frame, dtype=float)[:3, 3], f"标志点定位：球笼中心{note}"
            )
            return True
        if kind == "feature":
            frame = self._sensor_frame()
            if frame is None:
                return self._open_score_tab()
            self._focus_world_point(
                np.asarray(frame, dtype=float)[:3, 3],
                "覆盖定位：可在「视图」页开启“不可测原因着色（诊断）”按原因着色"
            )
            return True
        if kind == "segment":
            report = reports.get("continuity")
            target = int(getattr(report, "max_jump_index", -1))
            if target >= 0:
                # A jump index is a *segment* of the planned series only when
                # the series is what was scored; otherwise it is a jog sample.
                if getattr(report, "detail", "").startswith("站点序列") and target < self._station_count():
                    self._apply({"kind": "station_index", "value": target})
                    return True
                self._status_hint = (
                    f"跳变定位：第 {target + 1} 段 · 关节 "
                    f"{int(getattr(report, 'max_jump_joint', -1)) + 1}"
                )
                return True
        return self._open_score_tab()

    def _focus_world_point(self, point: Any, hint: str) -> bool:
        """Centres the orbit target on a world point and says what it is."""
        try:
            self._center = np.asarray(point, dtype=float).reshape(3).copy()
        except Exception:  # pragma: no cover - defensive
            return False
        self._center_home = np.asarray(self._center, dtype=float).copy()
        self._distance = max(
            _MIN_FOCUS_DISTANCE_MM, min(_MAX_FOCUS_DISTANCE_MM, self._distance)
        )
        self._scene_dirty = True
        self._status_hint = hint
        return True

    def _open_score_tab(self) -> bool:
        """Fallback locate: the diagnostic tab, where the full table lives."""
        set_value = getattr(self.dpg, "set_value", None)
        if set_value is not None and self._has_item("studio_tabs"):
            try:
                set_value("studio_tabs", _TAB_TAGS["诊断"])
                self.state.active_tab = "诊断"
                return True
            except Exception:  # pragma: no cover - depends on DPG build
                return False
        return False

    def _refresh_score_strip(self, snapshot: Optional[pose_score.PoseStateSnapshot] = None) -> bool:
        """Uploads the timeline heat map and its one-line readout."""
        engine = getattr(self, "_score_engine", None)
        if engine is None:
            return False
        history = getattr(engine, "history", None)
        slots = int(studio_ui.SCORE_STRIP_SLOTS)
        current = int(getattr(snapshot, "station_index", -1)) if snapshot is not None else -1
        try:
            image = score_heatmap.strip_image(
                history,
                count=slots,
                current_key=current if current >= 0 else None,
                baseline=list(getattr(history, "totals", ()) or ()),
            )
        except Exception:  # pragma: no cover - defensive
            return False
        set_value = getattr(self.dpg, "set_value", None)
        if set_value is not None and self._has_item("score_strip_tex"):
            try:
                set_value("score_strip_tex", _small_texture(image))
            except Exception:  # pragma: no cover - depends on DPG build
                return False
        if self._has_item("score_strip_readout") and set_value is not None:
            keys = list(getattr(history, "keys", ()) or ())
            totals = list(getattr(history, "totals", ()) or ())
            worst = getattr(history, "worst_key", None)
            if totals:
                text = (
                    f"已评分 {len(totals)} 格 · 最差 {min(totals):.0f}"
                    + (f"（站点 {int(worst) + 1}）" if worst is not None and int(worst) >= 0 else "")
                    + " · 点色块跳转"
                )
            else:
                text = "尚无评分：播放或手动示教后逐站生成"
            try:
                set_value("score_strip_readout", text)
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        return True

    def _on_score_strip_click(self, _sender: Any = None, app_data: Any = None) -> None:
        """A click on a heat-map cell queues a jump to that station."""
        engine = getattr(self, "_score_engine", None)
        if engine is None:
            return
        try:
            point = list(app_data)
            x = float(point[0])
        except (TypeError, ValueError):
            return
        slot = score_heatmap.cell_at(x, int(studio_ui.SCORE_STRIP_SLOTS))
        keys = list(getattr(engine.history, "keys", ()) or ())
        if slot is None or slot >= len(keys):
            return
        self._queue_command(f"score_station:{int(keys[slot])}")

    def pump(self) -> None:
        """Called once per frame by the manual render loop.

        Uses a wall-clock interval instead of queued DPG frame callbacks, so
        teardown has no pending callback to flush. The first tick fires
        immediately after playback is enabled; subsequent ticks are spaced by
        ``1 / playback_speed`` seconds (min 4 fps to avoid flooding the CPU
        preview renderer).
        """
        # One GPU read per DPG frame, shared by the canvas and every preview.
        # Reset the budget before any stage can render this tick.
        self._gpu_reads_this_tick = 0
        # Resolve deferred camera interaction first. All DPG queries and GPU
        # renders happen here in the main loop, never in a DPG event callback
        # that might be flushed during teardown.
        self._pump_keys()
        self._pump_commands()
        # Collecting a finished plan is a cheap non-blocking check; it must run
        # before the widgets are refreshed so the bar and the status line agree
        # within one frame.
        pump_replan = getattr(self, "_pump_replan", None)
        if pump_replan is not None:
            pump_replan()
        # Guarded like the other optional pump stages: bare test workspaces
        # stub only the steps they exercise.
        pump_menu = getattr(self, "_pump_context_menu", None)
        if pump_menu is not None:
            pump_menu()
        pump_tp_menu = getattr(self, "_pump_trajectory_menu", None)
        if pump_tp_menu is not None:
            pump_tp_menu()
        self._pump_active_tab()
        # Plan banner, export gate and playback live in the view model; the
        # pump is the only place their widgets are written.  Guarded like every
        # other step: the pump tests drive a bare object.
        pump_view = getattr(self, "_pump_view_model", None)
        if pump_view is not None:
            pump_view()
        self._pump_window_state()
        # Detached preview window: drop feeds closed in the dock, and forget
        # the set when the operator closes the popup with its title-bar X.
        pump_popout = getattr(self, "_pump_preview_popout", None)
        if pump_popout is not None:
            pump_popout()
        # Physical button edges are the authority for gesture state: DPG can
        # drop a release that ends outside the viewport, which would otherwise
        # leave a separator/gizmo grab swallowing every later camera drag.
        reconcile = getattr(self, "_reconcile_input_state", None)
        if reconcile is not None:
            reconcile()
        splitter = getattr(self, "_pump_splitter", None)
        if splitter is not None:
            splitter()
        self._pump_layout()
        fit_cards = getattr(self, "_fit_section_cards", None)
        if fit_cards is not None:
            fit_cards()
        self._pump_drag()
        pump_pick = getattr(self, "_pump_pick", None)
        if pump_pick is not None:
            pump_pick()
        self._pump_wheel()
        # A long run of damaged read-backs is retried at a low rate instead of
        # staying frozen forever.  It must run before the repaint gate below
        # so the frame it re-arms is consumed in this very tick.
        render_health = getattr(self, "_pump_render_health", None)
        if render_health is not None:
            render_health()
        # Same guard as the trajectory tick below: the pump tests build a bare
        # object with only the steps they exercise.
        pump_console = getattr(self, "_pump_console", None)
        if pump_console is not None:
            pump_console()
        pump_errors = getattr(self, "_pump_errors", None)
        if pump_errors is not None:
            pump_errors()
        pump_log_file = getattr(self, "_pump_log_file", None)
        if pump_log_file is not None:
            pump_log_file()
        # Explorer drops are drained before the dialog slot: both feed the same
        # _load_part path, so the triangulation still runs on this thread.
        pump_drops = getattr(self, "_pump_drops", None)
        if pump_drops is not None:
            pump_drops()
        pending = getattr(self, "_pending_part_path", None)
        if pending:
            self._pending_part_path = None
            self._load_part(pending)
        pending_plan = getattr(self, "_pending_plan_import", None)
        if pending_plan:
            self._pending_plan_import = None
            self._apply_imported_plan(pending_plan)
        if getattr(self, "_kin_demo", False):
            self._kin_demo_step()
        # Guarded: the pump tests drive a bare object with the steps they need
        # stubbed out, and trajectory playback is not one of them.
        advance_trajectory = getattr(self, "_pump_trajectory", None)
        if advance_trajectory is not None:
            advance_trajectory()
        if getattr(self, "_turntable_geometry_stale", False):
            # Turntable moved: hand the overlay the rotated workpiece before
            # the coverage evaluation below samples it.
            self._turntable_geometry_stale = False
            self._sync_scan_geometry()
        # Scan coverage before the paint: the painter only uploads the colours
        # this call writes, and it must not do the kernel evaluation itself.
        # Deferred during a teach drag: the pose key changes on every frame, so
        # the throttle alone still spends a kernel call every 40 ms on colours
        # nobody reads while the arm is being positioned.
        pose_drag = self._pose_drag_active()
        if not pose_drag:
            self._update_scan_overlay()
        # Score the pose the canvas is about to paint, on its own >= 10 Hz
        # cadence.  Guarded like every other pump stage: tests drive a bare
        # workspace that stubs only the steps they exercise.
        pump_score = getattr(self, "_pump_pose_score", None)
        if pump_score is not None:
            pump_score()
        # Canvas quality tier. Entering it is cheap and quiet; leaving it owes
        # the operator one full-resolution frame, so the picture settles sharp
        # instead of staying soft after the mouse stops. A held button counts
        # as "still interacting" even while the mouse is stationary: without
        # that, a slow drag would expire the lease between two events and the
        # canvas would breathe between soft and sharp.
        interacting = (
            time.perf_counter() < getattr(self, "_interact_until", 0.0)
            or getattr(self, "_drag_pos", None) is not None
            or getattr(self, "_gizmo_drag", None) is not None
        )
        # While the read-back is stuck, stay on the single full-size texture:
        # swapping between two DPG textures on every repaint was one of the
        # aggravating factors measured during large combined gestures.
        health_lock = (
            int(getattr(self, "_damage_streak", 0)) > _DAMAGE_HEALTH_THRESHOLD
        )
        if getattr(self, "_nav_fallback", False):
            # The wireframe is cheap to draw but still has to reach the screen.
            # Keep it on the small texture: one 5 MB upload instead of 20 MB
            # per gesture, and no texture churn while the GPU is untrusted.
            if not getattr(self, "_canvas_fast", False):
                self._canvas_fast = True
                self._canvas_scale = _INTERACT_SCALE
        elif (
            interacting
            and not health_lock
            and not getattr(self, "_canvas_fast", False)
        ):
            self._canvas_fast = True
            self._canvas_scale = _INTERACT_SCALE
        elif (not interacting or health_lock) and getattr(
            self, "_canvas_fast", False
        ):
            self._canvas_fast = False
            self._canvas_scale = 1.0
            self._scene_dirty = True
            self._last_scene_paint = 0.0  # the settle frame must not wait a tick
        # Present first, and on a tick of its own: every texture finished last
        # tick (the 3D canvas *and* the sensor previews) goes up now, and this
        # tick performs NO render_to_image at all. DPG's D3D11 upload and
        # Filament's Vulkan read-back must never share a frame -- that was the
        # real source of the torn/black frames and the early wireframe fallback.
        flush = getattr(self, "_flush_pending_uploads", None)
        if flush is not None:
            present_only = bool(flush())
        else:  # bare test workspaces stub only the canvas half
            pending_upload = getattr(self, "_pending_upload", None)
            if pending_upload is not None:
                self._pending_upload = None
                self._upload_canvas(pending_upload)
                present_only = True
            else:
                present_only = False
        # The 3D canvas repaints at most ~30 fps while a pose changes; the
        # flag stays set and the freshest pose is painted on the next tick.
        painted_pose = False
        if (
            not present_only
            and getattr(self, "_scene_dirty", False)
            and not getattr(self, "_capture_view_active", False)
            and getattr(self, "_canvas_freeze", None) is None
        ):
            stamp = time.perf_counter()
            # A slow paint (near/pole camera, heavy overdraw) must not be
            # followed immediately by another one: back-to-back 160-250 ms
            # frames starve DPG's own event loop and read as a frozen UI.
            interval = _SCENE_MIN_REPAINT_S
            spent = float(getattr(self, "_paint_ms", 0.0))
            if spent > 0.09:
                interval = max(interval, min(0.2, spent * 1.2))
            if pose_drag:
                # A teach drag is a real-time loop and the dirty flag *is* the
                # frame: the operator is asking to see the newest pose now, and
                # each paint already costs a frame of its own, so a gate would
                # only add latency (a 20 ms paint behind a 33 ms gate paints
                # every second tick).  The read-back stays healthy because the
                # upload moved to its own tick (see ``_present_canvas``).
                interval = 0.0
            elif interacting:
                # Fewer read-backs per second while orbiting is the other half
                # of keeping the driver healthy.  ~20 fps still reads as a
                # smooth orbit (the half-res tier carries the detail), but
                # cuts the render_to_image rate by a third over a long drag.
                interval = max(interval, _ORBIT_MIN_REPAINT_S)
            if (stamp - getattr(self, "_last_scene_paint", 0.0)) >= interval:
                self._scene_dirty = False
                self._last_scene_paint = stamp
                # The upload moves to the next tick: one tick renders, the next
                # presents.  Keeping them apart is what keeps the read-back
                # complete -- see ``_present_canvas`` for the measurements.
                self.render_scene(defer_present=True)
                painted_pose = True
                spent = time.perf_counter() - stamp
                # Smoothed cost of one canvas paint, reported next to the
                # read-back counters: a number above the 1/30 s budget is the
                # difference the operator feels as "orbiting is laggy".
                previous = getattr(self, "_paint_ms", 0.0)
                self._paint_ms = spent if previous <= 0.0 else previous * 0.85 + spent * 0.15
        if (
            getattr(self, "_previews_dirty", False)
            and not pose_drag
            and not present_only
        ):
            skip = False
            if painted_pose:
                # One GPU read-back per tick. A sensor feed is a full scene
                # read-back of its own (20 ms render + resize + lens pass), and
                # pairing it with the canvas paint is what pushes a tick past
                # the length where Filament's read-back starts coming back
                # black (see ``_present_canvas``). The canvas keeps the tick it
                # already paid for; the feeds get the next one -- at least
                # ``_PREVIEW_MOTION_INTERVAL_S`` apart while the pose is moving,
                # so a moving arm still gets live evidence at ~5 Hz instead of
                # none, and the feeds catch up the moment it stops.
                if (stamp - getattr(self, "_last_preview_paint", 0.0)) < (
                    _PREVIEW_MOTION_INTERVAL_S
                ):
                    skip = True
            if getattr(self, "_gizmo_drag", None) is not None:
                # Every other tick during a grab: the pending list keeps the
                # request alive and both eyes are still painted together from
                # one snapshot, so they never disagree with each other.
                skip = not getattr(self, "_drag_preview_tick", False)
                self._drag_preview_tick = not skip
            if not skip:
                self.refresh_previews()
                self._last_preview_paint = time.perf_counter()
                # One camera render per tick: more pending slices keep the
                # flag armed for the next frame, an empty queue settles it.
                self._previews_dirty = bool(getattr(self, "_previews_pending", None))

        if not getattr(self, "_playing", False):
            return
        now = time.monotonic()
        interval = 1.0 / max(0.5, min(8.0, float(self.state.playback_speed)))
        if self._last_playback_tick and (now - self._last_playback_tick) < interval:
            return
        self._last_playback_tick = now
        self._playback_step()

    def dispose(self) -> None:
        """Stop playback and joint demo before dropping the DPG context."""
        self._playing = False
        self._kin_demo = False
        self._traj_player = None
        self._gizmo_drag = None
        # Restore the original WndProc while the HWND is still alive; leaving
        # the subclass installed would call into Python after DPG tears down.
        hook = getattr(self, "_file_drop", None)
        if hook is not None:
            hook.uninstall()
            self._file_drop = None
        # A worker that is still planning would keep a reference to the
        # workspace after the context is gone; wait for it (bounded) and drop
        # the pool. ``shutdown(wait=False)`` alone leaves the thread running.
        future = getattr(self, "_replan_future", None)
        if future is not None:
            try:
                future.cancel()
            except Exception:  # pragma: no cover - already running
                pass
            self._replan_future = None
        executor = getattr(self, "_replan_executor", None)
        if executor is not None:
            self._replan_executor = None
            try:
                executor.shutdown(wait=True, cancel_futures=True)
            except Exception:  # pragma: no cover - older Python
                try:
                    executor.shutdown(wait=False)
                except Exception:
                    pass

    def _on_replan_clicked(self) -> None:
        if self.on_replan is None:
            self.state.last_action = "replan:no-callback"
            self._status_hint = "无规划回调（只读视图）"
            self._refresh_labels()
            return
        failure = ""
        # The worker result supplies the replacement fingerprint, so the
        # queued plan-start action is emitted only after that result exists.
        # This keeps controller and payload snapshots identical.
        try:
            replacement = self.on_replan(self.state.to_dict())
        except Exception as exc:  # replan failures must not close the viewer
            replacement = None
            failure = f"{type(exc).__name__}: {exc}"
            self.state.last_action = f"replan:rejected:{failure}"
        self._finish_replan(replacement, failure)

    def _request_replan(self) -> None:
        """Starts a plan off the UI thread and paints the busy state.

        The planner is synchronous and takes seconds.  Called from the button
        callback it froze the frame: the canvas kept the old picture, the
        button stayed lit, and nothing on screen said "working".  The call now
        runs in a single-worker pool; the pump collects the result and the
        progress strip animates while it runs.  Every path that cannot use the
        pool (no callback, pool setup failed) falls back to the synchronous
        call, so the command never silently does nothing.
        """
        if getattr(self, "on_replan", None) is None:
            self._on_replan_clicked()
            return
        if getattr(self, "_replan_future", None) is not None:
            self._status_hint = "规划已在进行中，请稍候"
            return
        self._plan_busy_since = time.perf_counter()
        self._plan_done_until = 0.0
        self._set_plan_progress(0.08, "规划中…正在评估可达性与可见性")
        try:
            if self._replan_executor is None:
                self._replan_executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="inspect-replan"
                )
            snapshot = self.state.to_dict()
            self._replan_future = self._replan_executor.submit(self.on_replan, snapshot)
        except Exception:  # pragma: no cover - thread pool unavailable
            self._replan_future = None
            self._on_replan_clicked()

    def _pump_replan(self) -> None:
        """Collects a worker result and animates the progress strip."""
        future = getattr(self, "_replan_future", None)
        if future is None:
            # Settle the bar once the "done" window expires.
            done_until = float(getattr(self, "_plan_done_until", 0.0))
            if done_until and time.perf_counter() >= done_until:
                self._plan_done_until = 0.0
                self._set_plan_progress(0.0, None, hide=True)
            return
        elapsed = time.perf_counter() - float(getattr(self, "_plan_busy_since", 0.0))
        if not future.done():
            # Indeterminate sweep: the planner reports no progress, so a fixed
            # 30-80 % band is the honest encoding -- it never claims to be
            # nearly finished.
            self._set_plan_progress(
                0.3 + 0.5 * (0.5 + 0.5 * math.sin(elapsed * 3.2)),
                "规划中…正在评估可达性与可见性",
            )
            return
        self._replan_future = None
        failure = ""
        try:
            replacement = future.result()
        except Exception as exc:
            replacement = None
            failure = f"{type(exc).__name__}: {exc}"
            self.state.last_action = f"replan:rejected:{failure}"
        self._finish_replan(replacement, failure)

    def _set_plan_progress(
        self, value: float, text: Optional[str], hide: bool = False
    ) -> None:
        """Writes the progress strip and the action-bar caption."""
        dpg = self.dpg
        set_value = getattr(dpg, "set_value", None)
        if set_value is not None:
            try:
                set_value("plan_progress", max(0.0, min(1.0, float(value))))
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        configure = getattr(dpg, "configure_item", None)
        if configure is not None:
            try:
                configure("plan_progress", show=not hide)
                idle = bool(hide or getattr(self, "_replan_future", None) is None)
                has_part = bool(getattr(self.state, "part_path", ""))
                configure("btn_replan_primary", enabled=bool(idle and has_part))
                configure("btn_tb_replan", enabled=bool(idle and has_part))
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        if text is not None and self._has_item("plan_bar_state"):
            try:
                set_value("plan_bar_state", text)
            except Exception:  # pragma: no cover - depends on DPG build
                pass

    def _finish_replan(self, replacement: Any, failure: str) -> None:
        """Shared tail: apply a replacement or report a rejection.

        Extracted from ``_on_replan_clicked`` so the synchronous path (tests,
        no-pool hosts) and the worker path end in exactly the same state.
        """
        if replacement is None:
            if not failure:
                failure = "回调返回空结果"
                self.state.last_action = "replan:rejected:empty"
            self._plan_done_until = 0.0
            self._set_plan_progress(1.0, f"规划失败：{failure}", hide=True)
            if getattr(self, "view_model", None) is not None:
                self._vm_queue(("plan_failed", {"message": failure}))
            # Do NOT confirm. Confirming clears ``dirty_parameters`` and makes the
            # status bar say "已同步", but nothing was applied -- the scene is
            # still the previous plan. Keeping the dirty flag is the honest state
            # and keeps the replan button meaningful.
            error = self._report_error(
                studio_errors.error_from_reason(
                    code="PLAN-REJECTED",
                    title="重新规划被拒绝",
                    detail=failure,
                    recovery=(
                        "按诊断页的阻断原因修改参数后再次规划；当前场景仍是"
                        "上一次结果，未做任何改动。"
                    ),
                    action="retry",
                    context={"last_action": self.state.last_action},
                    expected=False,
                ),
                source="plan",
                retry=self._request_replan,
            )
            # The chip carries the code, but the status line must still say
            # *why*: losing the reason was the original defect this path fixed.
            self._status_hint = (
                f"重新规划被拒绝：{failure}"
                f"（参数未应用，当前场景仍是上一次结果）· {error.code}"
            )
            self._refresh_labels()
            return
        fingerprint = replacement.get("input_fingerprint") or {}
        snapshot_digest = str(fingerprint.get("digest") or "") or None
        self._plan_done_until = time.perf_counter() + 1.6
        self._set_plan_progress(1.0, "规划完成 · 参数已同步", hide=False)
        # The parameters on screen are now the ones the plan was built from.
        self._params_dirty = False
        if getattr(self, "view_model", None) is not None:
            # Commit the immutable replacement before changing the rendered
            # scene or clearing the dirty marker.
            self._vm_queue(
                ("plan_started", {"snapshot_digest": snapshot_digest}),
                ("plan_applied", {"payload": dict(replacement)}),
            )
            self._status_hint = "重新规划完成，正在提交证据…"
            self._refresh_labels()
            return
        self._apply_committed_replan(replacement)

    def _apply_committed_replan(self, replacement: Mapping[str, Any]) -> None:
        """Installs a replacement only after the controller accepted it."""
        new_level = replacement.get("fidelity_level")
        if new_level in studio_state.FIDELITY_LEVELS:
            self.state.fidelity = str(new_level)
        self.payload.update(dict(replacement))
        # A replan mutates the payload in place, so its ``id`` (part of the
        # scene signature) is unchanged. Invalidate explicitly to avoid
        # serving stale geometry from the cache.
        self._scene_signature_cache = None
        stations = len(replacement.get("station_link_frames") or [])
        self.state.station_count = stations
        self.state.station_index = 0 if stations else -1
        self._replans += 1
        studio_state.apply_action(self.state, {"kind": "confirm"})
        self.state.last_action = "replan:applied"
        self._status_hint = f"重新规划已应用（第 {self._replans} 次）"
        self._scene_dirty = True
        # A new plan starts at its first station: the old frozen timeline frame
        # belongs to the superseded plan and the old cursor key would make
        # _sync_simulation_pose skip the new frame 0 when counts/digests match.
        self._timeline_frame = None
        self._vm_cursor_key = None
        self._sync_station_pose(align_cursor=False)
        self._score_final_dirty = True
        # Fidelity / sensor may have changed: the measurability predicate is
        # built from those, so the overlay has to be rebuilt, not just refreshed.
        self._reset_scan_overlay()
        self._queue_previews()
        # The first successful planning run turns "开始规划" into a replan
        # command; the pinned bar and the toolbar share the wording.
        configure = getattr(self.dpg, "configure_item", None)
        if configure is not None:
            label = "重新规划  F5" if self._replans else "开始规划  F5"
            for tag in ("btn_replan_primary", "btn_tb_replan"):
                if not self._has_item(tag):
                    continue
                try:
                    configure(tag, label=label)
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
        # Every applied planning replacement leaves a portable bundle behind;
        # the CLI replan path writes the same content-addressed directory.
        try:
            self._export_plan_bundle_now()
        except Exception:  # pragma: no cover - export must never break apply
            pass
        rebuild_tp = getattr(self, "_rebuild_trajectory_tree", None)
        if rebuild_tp is not None:
            rebuild_tp()
        self._refresh_labels()

    def _show_dialog(self, tag: str) -> None:
        """Open a file dialog above the persistent floating windows.

        Dialogs and the help / console / error windows are siblings; DPG draws
        them in focus order.  Focusing the dialog for this one frame brings it
        in front without touching the state of any other window, so the help
        window is still there when the dialog closes.  Guarded like the other
        optional DPG entry points for fake harnesses and older builds.
        """
        self.dpg.show_item(tag)
        focus = getattr(self.dpg, "focus_item", None)
        if focus is None:
            return
        try:
            focus(tag)
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    # ------------------------------------------------------------------
    # Custom workpiece import browser
    # ------------------------------------------------------------------
    def _build_part_import_dialog(self) -> None:
        """Creates a themed, viewport-scope replacement for DPG's file dialog.

        The stock dialog ignored the workbench theme: bright blue title bar,
        grey square buttons, one row per dot-directory.  This browser uses the
        same palette, filters to supported model formats, hides dotfiles and
        gives the operator a real column layout.  It is built once, hidden,
        and opened through the same ``part_dialog`` tag every caller uses.
        """
        dpg = self.dpg
        window = getattr(dpg, "window", None)
        exists = getattr(dpg, "does_item_exist", None)
        if exists is not None and exists("part_dialog"):
            return
        if window is None:  # pragma: no cover - synthetic DPG in unit tests
            return
        palette = studio_ui.PALETTE
        self._import_dialog_open = False
        self._import_dialog_dir = _ROOT
        self._import_dialog_selection = None
        self._import_row_tags: List[str] = []
        self._import_dialog_rows_cache: List[Dict[str, Any]] = []
        self._import_last_click_tag: Optional[str] = None
        self._import_last_click_t = 0.0
        items = ("全部", "STL", "OBJ", "PLY", "STEP / IGES")
        try:
            with window(
                label="导入工件 · 选择模型文件",
                tag="part_dialog",
                show=False,
                modal=True,
                width=1040,
                height=620,
                pos=[70, 60],
                min_size=[860, 500],
                no_collapse=True,
                no_saved_settings=True,
            ):
                self._apply_item_theme("part_dialog", "studio_theme_import_dialog")
                caption = dpg.add_text(
                    "选择测量工件模型 · 支持 STL / OBJ / PLY / STEP / IGES",
                    color=palette["accent"],
                )
                self._caption_font(caption)
                self._caption_font(
                    dpg.add_text(
                        "单击选中，双击文件夹进入或双击模型直接导入；也可在下方输入完整路径。",
                        color=palette["text_dim"],
                    )
                )
                dpg.add_separator()
                with dpg.group(horizontal=True):
                    self._caption_font(dpg.add_text("路径", color=palette["text_dim"]))
                    dpg.add_input_text(
                        tag="import_path_input",
                        default_value=_ROOT,
                        width=700,
                        callback=self._on_import_path_enter,
                        on_enter=True,
                        elide_left=True,
                    )
                    go = dpg.add_button(
                        label="转到", width=64, callback=self._on_import_path_enter
                    )
                    up = dpg.add_button(
                        label="上一级", width=78, callback=self._on_import_up
                    )
                    home = dpg.add_button(
                        label="项目目录", width=90, callback=self._on_import_home
                    )
                    for button in (go, up, home):
                        self._apply_item_theme(button, "studio_theme_ghost")
                        self._caption_font(button)
                with dpg.group(horizontal=True):
                    self._caption_font(dpg.add_text("筛选", color=palette["text_dim"]))
                    dpg.add_input_text(
                        tag="import_search_input",
                        hint="搜索文件名…",
                        width=280,
                        callback=self._on_import_filter_change,
                    )
                    dpg.add_combo(
                        tag="import_format_combo",
                        items=items,
                        default_value="全部",
                        width=160,
                        callback=self._on_import_filter_change,
                    )
                    dpg.add_checkbox(
                        label="显示隐藏项",
                        tag="import_hidden_chk",
                        default_value=False,
                        callback=self._on_import_filter_change,
                    )
                table = getattr(dpg, "table", None)
                if table is not None:
                    table_kwargs: Dict[str, Any] = dict(
                        tag="import_table",
                        header_row=True,
                        row_background=True,
                        borders_innerH=True,
                        borders_outerH=True,
                        borders_innerV=False,
                        scrollY=True,
                        width=1000,
                        height=330,
                        no_saved_settings=True,
                    )
                    policy = getattr(dpg, "mvTable_SizingFixedFit", None)
                    if policy is not None:
                        table_kwargs["policy"] = policy
                    with dpg.table(**table_kwargs):
                        # ``width`` is the *item* width and does not set the
                        # table column: DPG uses init_width_or_weight plus an
                        # explicit FixedFit policy (otherwise the columns
                        # collapse to their text width and leave a dead gap).
                        dpg.add_table_column(
                            label="名称", init_width_or_weight=430, width_fixed=True
                        )
                        dpg.add_table_column(
                            label="类型", init_width_or_weight=100, width_fixed=True
                        )
                        dpg.add_table_column(
                            label="大小", init_width_or_weight=110, width_fixed=True
                        )
                        dpg.add_table_column(
                            label="修改时间", init_width_or_weight=200, width_fixed=True
                        )
                else:  # pragma: no cover - older DPG build
                    dpg.add_child_window(
                        tag="import_rows", width=840, height=320, border=True
                    )
                dpg.add_separator()
                with dpg.group(horizontal=True):
                    self._caption_font(dpg.add_text("文件", color=palette["text_dim"]))
                    dpg.add_input_text(
                        tag="import_filename_input",
                        default_value="",
                        hint="选择文件，或直接输入完整路径",
                        width=620,
                        elide_left=True,
                    )
                    confirm = dpg.add_button(
                        label="导入工件",
                        tag="btn_import_confirm",
                        width=112,
                        callback=self._on_import_confirm,
                    )
                    cancel = dpg.add_button(
                        label="取消",
                        tag="btn_import_cancel",
                        width=84,
                        callback=self._on_import_cancel,
                    )
                    self._apply_item_theme(confirm, "studio_theme_primary")
                    self._apply_item_theme(cancel, "studio_theme_ghost")
                hint = dpg.add_text(
                    "准备就绪", tag="import_selection_hint", color=palette["text_dim"]
                )
                self._caption_font(hint)
        except Exception:  # pragma: no cover - depends on DPG build
            return

    def _open_import_dialog(self) -> None:
        """Shows the custom picker and rebuilds its file list from the last path."""
        exists = getattr(self.dpg, "does_item_exist", None)
        if exists is not None and not exists("part_dialog"):
            # A synthetic DPG without window support still gets the old path:
            # the caller only needs the deferred selection callback.
            self._show_dialog("part_dialog")
            return
        self._import_dialog_open = True
        self._show_dialog("part_dialog")
        self._refresh_import_dialog()

    def _refresh_import_dialog(self) -> None:
        """Rebuilds the browser rows from the path/filter fields."""
        dpg = self.dpg
        exists = getattr(dpg, "does_item_exist", None)
        if exists is not None and not exists("part_dialog"):
            return
        get_value = getattr(dpg, "get_value", None)
        set_value = getattr(dpg, "set_value", None)
        path = (
            str(get_value("import_path_input") or "").strip()
            if get_value is not None
            else str(getattr(self, "_import_dialog_dir", _ROOT))
        )
        if path and os.path.isfile(path):
            path = os.path.dirname(path)
        if not path or not os.path.isdir(path):
            path = str(getattr(self, "_import_dialog_dir", _ROOT) or _ROOT)
        if not os.path.isdir(path):
            path = _ROOT
        self._import_dialog_dir = path
        if set_value is not None:
            set_value("import_path_input", path)
        query = (
            str(get_value("import_search_input") or "")
            if get_value is not None
            else ""
        )
        fmt = (
            str(get_value("import_format_combo") or "全部")
            if get_value is not None
            else "全部"
        )
        hidden = (
            bool(get_value("import_hidden_chk"))
            if get_value is not None
            else False
        )
        all_rows = _import_dialog_rows(path, include_hidden=hidden)
        visible = _import_dialog_filter(all_rows, query, fmt)
        self._import_dialog_rows_cache = visible
        delete = getattr(dpg, "delete_item", None)
        for tag in list(getattr(self, "_import_row_tags", [])):
            if delete is not None and (exists is None or exists(tag)):
                try:
                    delete(tag)
                except Exception:  # pragma: no cover - stale DPG id
                    pass
        self._import_row_tags = []
        palette = studio_ui.PALETTE
        use_table = (
            getattr(dpg, "add_table_row", None) is not None
            and (exists is None or exists("import_table"))
        )
        for index, row in enumerate(visible):
            tag = f"import_row_{index}"
            try:
                if use_table:
                    with dpg.table_row(parent="import_table", tag=tag, height=26):
                        selectable = dpg.add_selectable(
                            label=str(row["name"]),
                            callback=self._on_import_row_click,
                            user_data=row,
                            height=22,
                        )
                        kind = (
                            "文件夹"
                            if row["is_dir"]
                            else str(row.get("ext", "")).lstrip(".").upper() or "模型"
                        )
                        dpg.add_text(
                            kind,
                            color=palette["text_dim"] if row["is_dir"] else palette["accent"],
                        )
                        dpg.add_text(
                            "—" if row["is_dir"] else _import_size_label(row["size"]),
                            color=palette["text_dim"],
                        )
                        dpg.add_text(
                            "—" if row["is_dir"] else _import_time_label(row["mtime"]),
                            color=palette["text_dim"],
                        )
                else:
                    prefix = "[目录] " if row["is_dir"] else ""
                    selectable = dpg.add_selectable(
                        label=prefix + str(row["name"]),
                        tag=tag,
                        parent="import_rows",
                        callback=self._on_import_row_click,
                        user_data=row,
                    )
                self._apply_item_theme(selectable, "studio_theme_import_row")
                self._import_row_tags.append(tag)
            except Exception:  # pragma: no cover - row vanished mid-refresh
                continue
        if set_value is not None and (exists is None or exists("import_selection_hint")):
            total = len(visible)
            set_value(
                "import_selection_hint",
                f"共 {total} 项 · 已筛选 STL / OBJ / PLY / STEP / IGES · 双击文件夹进入",
            )

    def _on_import_path_enter(self, *_args: Any) -> None:
        get_value = getattr(self.dpg, "get_value", None)
        raw = str(get_value("import_path_input") or "").strip() if get_value else ""
        if raw and os.path.isfile(raw):
            raw = os.path.dirname(raw)
        if raw and os.path.isdir(raw):
            self._import_dialog_dir = raw
        self._refresh_import_dialog()

    def _on_import_up(self, *_args: Any) -> None:
        parent = os.path.dirname(str(getattr(self, "_import_dialog_dir", _ROOT) or _ROOT))
        if parent and os.path.isdir(parent):
            self._import_dialog_dir = parent
        set_value = getattr(self.dpg, "set_value", None)
        if set_value is not None:
            set_value("import_path_input", self._import_dialog_dir)
        self._refresh_import_dialog()

    def _on_import_home(self, *_args: Any) -> None:
        self._import_dialog_dir = _ROOT
        set_value = getattr(self.dpg, "set_value", None)
        if set_value is not None:
            set_value("import_path_input", _ROOT)
        self._refresh_import_dialog()

    def _on_import_filter_change(self, *_args: Any) -> None:
        self._refresh_import_dialog()

    def _on_import_row_click(self, sender: Any, _selected: Any, row: Any) -> None:
        """Single click selects; two clicks within 450 ms activate the row."""
        if not isinstance(row, dict):
            return
        now = time.monotonic()
        tag = str(sender or "")
        if (
            tag == getattr(self, "_import_last_click_tag", None)
            and now - getattr(self, "_import_last_click_t", 0.0) < 0.45
        ):
            self._import_last_click_tag = None
            self._on_import_row_activate(row)
            return
        self._import_last_click_tag = tag
        self._import_last_click_t = now
        self._import_dialog_selection = row
        set_value = getattr(self.dpg, "set_value", None)
        if set_value is not None:
            set_value("import_filename_input", str(row.get("name", "")))

    def _on_import_row_activate(self, row: Mapping[str, Any]) -> None:
        if row.get("is_dir"):
            path = str(row.get("path", "") or "")
            if path and os.path.isdir(path):
                self._import_dialog_dir = path
                set_value = getattr(self.dpg, "set_value", None)
                if set_value is not None:
                    set_value("import_path_input", path)
                    set_value("import_filename_input", "")
                self._import_dialog_selection = None
                self._refresh_import_dialog()
            return
        self._on_import_confirm()

    def _on_import_confirm(self, *_args: Any) -> None:
        """Validates the chosen model and defers the heavy load to pump()."""
        dpg = self.dpg
        get_value = getattr(dpg, "get_value", None)
        typed = (
            str(get_value("import_filename_input") or "").strip()
            if get_value is not None
            else ""
        )
        selection = getattr(self, "_import_dialog_selection", None)
        directory = str(getattr(self, "_import_dialog_dir", _ROOT) or _ROOT)
        path = ""
        if typed:
            if os.path.isabs(typed):
                path = typed
            else:
                candidate = os.path.join(directory, typed)
                path = candidate if os.path.exists(candidate) else typed
        elif isinstance(selection, dict):
            path = str(selection.get("path", "") or "")
        if not path or not os.path.isfile(path):
            self._status_hint = "请选择有效的工件模型文件（STL / OBJ / PLY / STEP / IGES）"
            self._refresh_import_dialog_hint(self._status_hint)
            return
        if os.path.splitext(path)[1].lower() not in _PART_EXTENSIONS:
            self._status_hint = "该文件格式不受支持：仅 STL / OBJ / PLY / STEP / IGES"
            self._refresh_import_dialog_hint(self._status_hint)
            return
        self._on_import_cancel()
        self._on_part_selected(
            None,
            {
                "file_path": os.path.dirname(path),
                "file_name": os.path.basename(path),
                "file_path_name": path,
            },
        )

    def _refresh_import_dialog_hint(self, message: str) -> None:
        set_value = getattr(self.dpg, "set_value", None)
        if set_value is None:
            return
        try:
            set_value("import_selection_hint", message)
        except Exception:  # pragma: no cover - synthetic DPG
            pass
        refresh = getattr(self, "_refresh_labels", None)
        if refresh is not None:
            refresh()

    def _on_import_cancel(self, *_args: Any) -> None:
        self._import_dialog_open = False
        hide = getattr(self.dpg, "hide_item", None)
        if hide is not None:
            try:
                hide("part_dialog")
            except Exception:  # pragma: no cover - synthetic DPG
                pass

    def _on_import_part(self) -> None:
        # The dialog is a widget command, not a query, so opening it from the
        # menu / hotkey callback is safe; the file itself is loaded in pump().
        self._status_hint = "选择工件文件（STL / OBJ / PLY / STEP / IGES）"
        self._refresh_labels()
        self._open_import_dialog()

    def _on_part_selected(self, _sender: Any, app_data: Any) -> None:
        # File dialogs run on DPG's callbacks: only stash the path, the actual
        # B-rep triangulation and GPU work happen in pump().
        path = _dialog_path(app_data)
        if path:
            self._pending_part_path = path

    def _install_file_drop(self) -> None:
        """Arm Explorer -> viewport drops once the OS window exists.

        Called from :func:`run_studio` immediately after ``show_viewport``.
        A failure is non-fatal: the toolbar / menu / F7 import still works.
        """
        if not file_drop.available():
            return
        handle = file_drop.find_viewport_handle()
        if handle is None:
            return
        hook = file_drop.WinViewportHooks(
            handle, self._on_files_dropped,
            cursor_provider=self._splitter_cursor,
            wheel_callback=self._on_horizontal_wheel,
        )
        if hook.install():
            self._file_drop = hook

    def _on_horizontal_wheel(self, delta: float) -> None:
        """WndProc callback: queue a Shift+wheel step; pump() applies it.

        Windows delivers Shift+wheel as ``WM_MOUSEHWHEEL``, which DPG's wheel
        handler ignores.  Recording it here (and nothing else) keeps zoom
        alive while a modifier is held, with the same routing as a normal
        wheel event.
        """
        try:
            step = float(delta)
        except (TypeError, ValueError):
            return
        if step:
            self._wheel_request = getattr(self, "_wheel_request", 0.0) + step

    def _on_files_dropped(self, paths: Sequence[str]) -> None:
        """WndProc callback: only queue paths, never touch meshes or DPG here."""
        if not paths:
            return
        pending = getattr(self, "_pending_drops", None)
        if pending is None:
            pending = []
            self._pending_drops = pending
        for path in paths:
            pending.append(str(path))

    def _pump_drops(self) -> None:
        """Turn queued drop paths into the same deferred import the dialog uses."""
        pending = getattr(self, "_pending_drops", None)
        if not pending:
            return
        dropped = list(pending)
        pending.clear()
        part = file_drop.pick_part(dropped, _PART_EXTENSIONS)
        if part is None:
            self._status_hint = (
                "拖入的文件不是工件格式（仅 STL / OBJ / PLY / STEP / IGES）"
            )
            refresh = getattr(self, "_refresh_labels", None)
            if refresh is not None:
                refresh()
            studio_log.LOG.warn(f"拖入文件被拒绝：{dropped}", source="studio")
            return
        # Reuse the dialog's deferred slot: pump() below loads it this frame.
        self._pending_part_path = part

    def _build_plan_result_dialogs(self) -> None:
        """File dialog for re-importing an exported plan bundle."""
        dpg = self.dpg
        with dpg.file_dialog(
            directory_selector=False,
            show=False,
            callback=self._on_plan_selected,
            tag="plan_dialog",
            width=760,
            height=480,
        ):
            if hasattr(dpg, "add_file_extension"):
                dpg.add_file_extension(".json", color=(120, 200, 255, 255))

    def _on_import_plan(self) -> None:
        self._status_hint = "选择规划结果文件（plan_bundle.json）"
        self._refresh_labels()
        self.dpg.show_item("plan_dialog")

    def _on_plan_selected(self, _sender: Any, app_data: Any) -> None:
        path = _dialog_path(app_data)
        if path:
            self._pending_plan_import = path

    def _apply_imported_plan(self, path: str) -> bool:
        """Loads a digest-sealed bundle and replaces the displayed plan."""
        try:
            from inspect_studio.plan_bundle import (
                load_plan_bundle,
                reproduce_plan_bundle,
            )

            bundle = load_plan_bundle(path)
            payload, summary = reproduce_plan_bundle(bundle)
        except Exception as exc:
            message = getattr(exc, "message", "") or f"{type(exc).__name__}: {exc}"
            self._status_hint = f"导入规划结果失败：{message}"
            self._log_event("ERROR", self._status_hint, source="import")
            self._refresh_labels()
            return False
        payload = dict(payload)
        # Drop any locally imported mesh: the imported bundle's scene dataset is
        # authoritative for what was planned.
        self._imported_mesh = None
        self._imported_bounds = None
        self._imported_geometry = None
        self._part_translation = (0.0, 0.0, 0.0)
        self._scene_signature_cache = None
        params = payload.get("parameters") or {}
        if isinstance(params, Mapping):
            for kind, key in (
                ("fidelity", "fidelity"),
                ("sensor", "sensor"),
                ("target_coverage", "target_coverage"),
                ("safety_margin", "safety_margin_mm"),
                ("tracker_n_min", "tracker_n_min"),
                ("occlusion", "occlusion"),
            ):
                if key in params and params[key] is not None:
                    studio_state.apply_action(
                        self.state, {"kind": kind, "value": params[key]}
                    )
        level = payload.get("fidelity_level")
        if level in studio_state.FIDELITY_LEVELS:
            self.state.fidelity = str(level)
        self._apply_committed_replan(payload)
        studio_state.apply_action(self.state, {"kind": "confirm"})
        try:
            from inspect_studio.studio_view_model import StudioViewModel

            vm = StudioViewModel()
            vm.seed_plan(payload)
            self.view_model = vm
        except Exception as exc:  # pragma: no cover - defensive
            self._log_event(
                "WARN", f"导入规划的结果模型未更新：{exc}", source="import"
            )
        self._vm_pending = None
        self._vm_last_tick = 0.0
        self._vm_scrub_until = 0.0
        self._vm_cursor_key = None
        self._timeline_frame = None
        self._vm_last_hud = None
        workpiece = (payload.get("scene_dataset") or {}).get("workpiece") or {}
        source_path = str(workpiece.get("source_path") or "")
        if source_path:
            self.state.part_path = os.path.basename(source_path)
            try:
                self.dpg.set_value(
                    "part_path_text", f"{os.path.basename(source_path)} · 规划结果导入"
                )
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        elif workpiece and workpiece.get("id") != "workpiece_box":
            self.state.part_path = "已导入规划工件"
        self._imported_plan_digest = str(summary.get("digest") or "")
        self._last_plan_export = os.path.abspath(path)
        self._last_plan_video = None
        digest_short = self._imported_plan_digest.split(":", 1)[-1][:12]
        self._status_hint = (
            f"已导入规划结果：{summary.get('station_count', 0)} 站 · "
            f"覆盖率 {summary.get('coverage')} · {digest_short or os.path.basename(path)}"
        )
        self._log_event("INFO", self._status_hint, source="import")
        rebuild_tp = getattr(self, "_rebuild_trajectory_tree", None)
        if rebuild_tp is not None:
            rebuild_tp()
        self._refresh_labels()
        return True

    def _export_plan_bundle_now(self) -> Optional[str]:
        """Writes the current payload as a portable bundle and returns its path."""
        try:
            from inspect_studio.plan_bundle import auto_export_plan

            path = auto_export_plan(self.payload)
            self._last_plan_export = str(path)
            self._log_event("INFO", f"规划结果已导出：{path}", source="export")
            return str(path)
        except Exception as exc:
            self._status_hint = f"导出失败：{type(exc).__name__}: {exc}"
            self._log_event("ERROR", self._status_hint, source="export")
            return None

    def _default_plan_video_path(self) -> Path:
        from inspect_studio.plan_bundle import build_plan_bundle, default_export_root

        bundle = build_plan_bundle(self.payload)
        digest = str(bundle["digest"]).split(":", 1)[-1][:16]
        return default_export_root() / f"plan_{digest}" / "plan_preview.gif"

    def _on_generate_plan_video(self) -> Optional[str]:
        try:
            from inspect_studio.plan_video import render_plan_video

            target = self._default_plan_video_path()
            info = render_plan_video(
                self.payload, target, width=800, height=500, fps=8.0, max_frames=120
            )
            self._last_plan_video = str(info["path"])
            self._status_hint = f"规划视频已生成：{info['path']}"
            self._log_event(
                "INFO",
                f"规划视频已生成：{info['path']}（{info['frame_count']} 帧）",
                source="video",
            )
            self._refresh_labels()
            return str(info["path"])
        except Exception as exc:
            self._status_hint = f"生成规划视频失败：{type(exc).__name__}: {exc}"
            self._log_event("ERROR", self._status_hint, source="video")
            self._refresh_labels()
            return None

    def _on_play_plan_video(self) -> bool:
        from inspect_studio import plan_video

        path = self._last_plan_video
        if not path or not os.path.isfile(path):
            path = self._on_generate_plan_video()
        if not path:
            return False
        if plan_video.play_plan_video(path):
            self._status_hint = f"已打开规划视频：{path}"
            self._refresh_labels()
            return True
        self._status_hint = f"无法调用视频播放器：{path}"
        self._refresh_labels()
        return False

    def _load_part(self, path: str, translation: Optional[Sequence[float]] = None) -> None:
        """Imports a workpiece using the project's exact B-rep/mesh loader."""
        try:
            data = scene_builder.SceneBuilder().load_mesh(path)
            loaded_vertices = np.asarray(data.vertices, dtype=float).reshape(-1, 3)
            applied_translation = (0.0, 0.0, 0.0)
            if translation is not None:
                offset = np.asarray(translation, dtype=float).reshape(3)
                applied_translation = tuple(float(value) for value in offset)
                if np.any(np.abs(offset) > 1e-12):
                    loaded_vertices = loaded_vertices + offset
            mesh = visualizer._make_mesh(
                self.o3d, loaded_vertices, data.triangles, (0.82, 0.84, 0.88)
            )
        except Exception as exc:
            self.state.last_action = f"part:failed:{type(exc).__name__}"
            error = self._report_error(
                studio_errors.error_from_exception(
                    exc,
                    code="PART-IMPORT",
                    context={"path": path, "dialog": "part"},
                    traceback_text=traceback.format_exc(),
                    action="reselect_file"
                    if isinstance(exc, (OSError, ValueError))
                    else None,
                ),
                traceback_text=traceback.format_exc(),
                source="part",
                retry=lambda: self._load_part(path, translation),
            )
            self.dpg.set_value("part_path_text", f"导入失败：{type(exc).__name__}")
            self._status_hint = f"工件导入失败：{error.detail} · {error.code}"
            self._refresh_labels()
            return
        vertices = loaded_vertices
        triangles = np.asarray(data.triangles, dtype=int).reshape(-1, 3)
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        self._imported_mesh = mesh
        self._imported_bounds = (low, high)
        self._part_translation = applied_translation
        # R1: keep the rasterisable geometry so all four previews (tracker L/R,
        # scanner camera, scanner pointcloud) align on the imported part too.
        self._imported_geometry = {"vertices": vertices, "triangles": triangles}
        # The imported part replaces the stand-in workpiece in every preview.
        self._scene_signature_cache = None
        # ... and in the scan-coverage overlay: the probe set must describe the
        # part that is actually on screen, not the payload's stand-in box.
        self._sync_scan_geometry()
        # The frozen heatmap samples the stand-in box, not the imported CAD
        # part; leaving it on would paint a false rectangle over the part.
        self.state.layers["heatmap"] = False
        # Frame the whole workcell, not just the part: the arm, the fixed
        # Tracker heads and the imported workpiece must all stay in view.
        points = [low, high]
        for frame in self._current_frames():
            points.append(np.asarray(frame, dtype=float)[:3, 3])
        # Tracker heads sit 2 m up; including them would push the camera back
        # so far that the workpiece and the arm become unreadable. Their
        # stands are still in frame at this working distance.
        bounds = np.vstack(points)
        self._center, self._distance = scene_props.fit_camera_to_bounds(
            bounds.min(axis=0), bounds.max(axis=0),
            minimum_mm=1200.0, maximum_mm=2400.0,
        )
        self._center_home = np.asarray(self._center, dtype=float).copy()
        studio_state.apply_action(
            self.state,
            {"kind": "part", "value": path, "triangles": len(data.triangles)},
        )
        placement_suffix = ""
        if any(abs(value) > 1e-12 for value in applied_translation):
            placement_suffix = " · 平移 (" + ", ".join(
                f"{value:g}" for value in applied_translation
            ) + ") mm"
        self.dpg.set_value(
            "part_path_text",
            f"{os.path.basename(path)} · {len(data.triangles)} 三角面{placement_suffix}",
        )
        self._status_hint = f"已导入 {os.path.basename(path)}"
        if placement_suffix:
            self._status_hint += placement_suffix.replace(" · ", "（", 1) + "）"
        self._scene_dirty = True
        self._queue_previews()
        self._sync_tree_checks()
        self._refresh_labels()

    def _on_import_urdf(self) -> None:
        self._show_dialog("urdf_dialog")

    def _on_urdf_selected(self, _sender: Any, app_data: Any) -> None:
        path = _dialog_path(app_data)
        if path:
            self._load_urdf(path)

    def _on_load_demo_urdf(self) -> None:
        self._load_urdf(str(Path(_ROOT) / "configs" / "demo_arm.urdf"))

    def _load_urdf(self, path: str) -> None:
        try:
            robot = urdf_visual.parse_urdf_visual(path)
        except (ValueError, OSError) as exc:
            self.state.last_action = f"urdf:failed:{type(exc).__name__}"
            error = self._report_error(
                studio_errors.error_from_exception(
                    exc,
                    code="URDF",
                    context={"path": path, "dialog": "urdf"},
                    traceback_text=traceback.format_exc(),
                    action="reselect_file",
                    title=(
                        "URDF 文件不存在或不可读"
                        if isinstance(exc, OSError)
                        else "URDF 解析失败：格式不满足"
                    ),
                ),
                traceback_text=traceback.format_exc(),
                source="urdf",
                retry=lambda: self._load_urdf(path),
            )
            self._status_hint = f"{error.title}：{error.detail} · {error.code}"
            self._refresh_labels()
            return
        self._urdf = robot
        # A new arm invalidates any collision highlight from the old one until
        # the next score tick says otherwise; indices would point at another
        # link otherwise.
        self._sync_collision_highlight(None)
        try:
            self._robot_kin = robot_kinematics.RobotKinematics(robot)
            urdf_limits = [
                [float(joint.lower_rad), float(joint.upper_rad)]
                for joint in self._robot_kin.joints
            ]
            current = list(getattr(self.state, "joint_limits", None) or [])
            if len(current) == len(urdf_limits):
                # Intersect, never widen: an uncalibrated demo URDF declaring
                # +/-180 deg must not undo the tighter planning assumptions.
                limits = [
                    [
                        max(float(urdf[0]), float(current[index][0])),
                        min(float(urdf[1]), float(current[index][1])),
                    ]
                    for index, urdf in enumerate(urdf_limits)
                ]
                limits = [
                    pair if pair[0] < pair[1] else [float(current[index][0]), float(current[index][1])]
                    for index, pair in enumerate(limits)
                ]
            else:
                limits = urdf_limits
            studio_state.apply_action(
                self.state, {"kind": "joint_limits", "value": limits}
            )
        except ValueError:
            # A non-chain URDF can still be rendered; the teach panel stays
            # inactive rather than breaking the workspace.
            self._robot_kin = None
        # The teaching model owns the displayed arm from this tick on, so adopt
        # the pose the canvas is already showing instead of jumping to the
        # initial zero vector: the live timeline frame's joints when one is
        # installed, otherwise the selected station's.  Clearing the cursor key
        # makes the next pump re-install that frame against the new model.
        frame = getattr(self, "_timeline_frame", None)
        q_values = frame.get("q_rad") if isinstance(frame, Mapping) else None
        kin = getattr(self, "_robot_kin", None)
        if kin is not None and isinstance(q_values, Sequence) and len(q_values) == kin.dof:
            self.state.joint_angles = [float(value) for value in q_values]
        elif kin is not None:
            self._sync_station_pose(align_cursor=False)
        self._vm_cursor_key = None
        studio_state.apply_action(
            self.state,
            {"kind": "urdf", "value": path, "link_count": len(robot.links)},
        )
        # R2: a URDF may have a different DOF than the initial six axes, so
        # rebuild the teach sliders to match the new joint vector length.
        self._rebuild_joint_sliders()
        # A new kinematic topology invalidates cached scene geometry.
        self._scene_signature_cache = None
        self._scene_dirty = True
        self._score_final_dirty = True
        self._queue_previews()
        self._refresh_labels()
        rebuild_tp = getattr(self, "_rebuild_trajectory_tree", None)
        if rebuild_tp is not None:
            rebuild_tp()
        self._sync_kinematics()

    # ------------------------------------------------------------------
    # Kinematics teaching callbacks
    # ------------------------------------------------------------------
    def _sync_scene_telemetry(self) -> None:
        """Writes the viewport telemetry line (TCP / station / fidelity).

        Same source of truth as the teach pendant's TCP readout
        (:meth:`RobotKinematics.tcp_pose` over the current joint state); the
        formatting lives in :func:`studio_ui.telemetry_text` so tests and the
        builder share one definition.
        """
        set_value = getattr(self.dpg, "set_value", None)
        if set_value is None or not self._has_item("scene_telemetry"):
            return
        tcp_xyz = None
        kin = getattr(self, "_robot_kin", None)
        q = list(getattr(self.state, "joint_angles", []))
        if kin is not None and len(q) == int(kin.dof):
            try:
                tcp_xyz = kin.tcp_pose(q)["position_mm"]
            except Exception:  # pragma: no cover - pose not ready
                tcp_xyz = None
        state = self.state
        set_value(
            "scene_telemetry",
            studio_ui.telemetry_text(
                tcp_xyz,
                int(getattr(state, "station_index", -1)),
                int(getattr(state, "station_count", 0)),
                str(getattr(state, "fidelity", "") or ""),
            ),
        )

    def _sync_kinematics(self, sync_sliders: bool = True) -> None:
        """Mirrors the joint state into the teach-pendant readouts."""
        dpg = self.dpg
        has_item = getattr(dpg, "does_item_exist", None)
        kin = getattr(self, "_robot_kin", None)
        q = list(getattr(self.state, "joint_angles", []))

        def present(tag: str) -> bool:
            return has_item is None or bool(has_item(tag))

        # R2: mirror every axis, not just the first six (non-6-DOF URDFs).
        configure = getattr(dpg, "configure_item", None)
        for index, value in enumerate(q):
            if present(f"kin_angle_{index}"):
                dpg.set_value(f"kin_angle_{index}", f"{math.degrees(float(value)):.1f}°")
            if present(f"kin_value_{index}"):
                limits = getattr(self.state, "joint_limits", None) or []
                pair = limits[index] if index < len(limits) else (-math.pi, math.pi)
                if configure is not None:
                    configure(
                        f"kin_value_{index}",
                        min_value=math.degrees(float(pair[0])),
                        max_value=math.degrees(float(pair[1])),
                    )
                dpg.set_value(f"kin_value_{index}", math.degrees(float(value)))
            if sync_sliders and present(f"kin_joint_{index}"):
                limits = getattr(self.state, "joint_limits", None) or []
                pair = limits[index] if index < len(limits) else (-math.pi, math.pi)
                if configure is not None:
                    # Limits can change on URDF import; the track must follow
                    # them or the operator can drag into a self-collision.
                    configure(
                        f"kin_joint_{index}",
                        min_value=math.degrees(float(pair[0])),
                        max_value=math.degrees(float(pair[1])),
                    )
                dpg.set_value(f"kin_joint_{index}", math.degrees(float(value)))
        mode = getattr(self.state, "kinematics_mode", "manual")
        if present("kin_mode"):
            dpg.set_value("kin_mode", f"状态：{'手动示教' if mode == 'manual' else mode}")
        if present("kin_ik_status"):
            dpg.set_value(
                "kin_ik_status", f"IK：{getattr(self.state, 'ik_status', '') or '—'}"
            )
        if present("kin_turntable_angle"):
            dpg.set_value(
                "kin_turntable_angle",
                f"{float(getattr(self.state, 'turntable_angle_deg', 0.0)):.1f}°",
            )
        if present("kin_turntable_enabled"):
            dpg.set_value(
                "kin_turntable_enabled",
                bool(getattr(self.state, "turntable_enabled", False)),
            )
        if present("kin_turntable"):
            dpg.set_value(
                "kin_turntable",
                float(getattr(self.state, "turntable_angle_deg", 0.0)),
            )
        if kin is not None and len(q) == kin.dof:
            pose = kin.tcp_pose(q)
            if present("kin_tcp_pos"):
                xyz = pose["position_mm"]
                dpg.set_value(
                    "kin_tcp_pos",
                    f"TCP 位置：{xyz[0]:.1f}, {xyz[1]:.1f}, {xyz[2]:.1f} mm",
                )
            if present("kin_tcp_rpy"):
                rpy = pose["rpy_deg"]
                dpg.set_value(
                    "kin_tcp_rpy",
                    f"TCP 姿态 RPY：{rpy[0]:.1f}°, {rpy[1]:.1f}°, {rpy[2]:.1f}°",
                )
        configure = getattr(dpg, "configure_item", None)
        if configure is not None and present("kin_teach_combo"):
            points = list(getattr(self.state, "teach_points", []))
            labels = [
                f"P{index + 1} · "
                + ", ".join(f"{math.degrees(value):.0f}" for value in point[:3])
                + "°"
                for index, point in enumerate(points)
            ]
            configure("kin_teach_combo", items=labels or [_NO_TEACH_POINTS])
            if not points and getattr(dpg, "set_value", None) is not None:
                dpg.set_value("kin_teach_combo", _NO_TEACH_POINTS)
            for tag in ("btn_teach_recall", "btn_teach_clear"):
                if present(tag):
                    self._set_disabled_look(tag, not points)
        # Viewport telemetry follows every joint update: TCP pose, station
        # position and fidelity share one mono line above the render.
        self._sync_scene_telemetry()

    def _toggle_kin_demo(self) -> None:
        self._kin_demo = not getattr(self, "_kin_demo", False)
        hint = "演示运动中 · 再次点击停止" if self._kin_demo else "关节按正弦轨迹循环"
        if getattr(self.dpg, "set_value", None):
            self.dpg.set_value("kin_demo_hint", hint)
        self.state.last_action = f"kin_demo:{'on' if self._kin_demo else 'off'}"
        self._refresh_labels()

    def _kin_demo_step(self) -> None:
        """Advance one smooth joint-space demo frame from the main loop."""
        kin = getattr(self, "_robot_kin", None)
        if kin is None:
            self._kin_demo = False
            return
        now = time.monotonic()
        last = getattr(self, "_last_kin_demo_tick", 0.0)
        if last and (now - last) < 0.04:
            return
        self._last_kin_demo_tick = now
        # Drive the demo inside the *effective* teach limits. Using the raw
        # URDF limits here made the arm swing into a pose the sliders could
        # never command, i.e. straight through the self-collision envelope.
        limits = [
            list(pair)
            for pair in (getattr(self.state, "joint_limits", None) or [])[: kin.dof]
        ]
        while len(limits) < kin.dof:
            index = len(limits)
            limits.append([kin.lower_limits[index], kin.upper_limits[index]])
        low = np.asarray([pair[0] for pair in limits], dtype=float)
        high = np.asarray([pair[1] for pair in limits], dtype=float)
        amplitude = np.minimum(1.2, (high - low) * 0.35)
        centre = (low + high) * 0.5
        q = centre + amplitude * np.sin(
            now * 0.9 + np.arange(kin.dof, dtype=float) * 0.85
        )
        self._apply(
            {"kind": "joint_vector", "value": list(q), "mode": "demo"}
        )

    def _on_joint_home(self) -> None:
        self._apply({"kind": "joint_home"})

    def _on_joint_random(self) -> None:
        kin = getattr(self, "_robot_kin", None)
        if kin is None:
            self.state.last_action = "joint_random:no-urdf"
            self._refresh_labels()
            return
        self._apply(
            {"kind": "joint_vector", "value": list(kin.random_configuration())}
        )

    def _on_teach_save(self) -> None:
        self._apply({"kind": "teach_save"})

    def _on_teach_recall(self) -> None:
        """Queues the recall. Reading the combo needs DPG, which belongs in pump."""
        if not list(getattr(self.state, "teach_points", [])):
            return  # nothing recorded: the button is greyed out for this reason
        self._queue_command("teach_recall")

    def _run_teach_recall(self) -> None:
        """Applies the combo's teach point. Only called from pump()."""
        index = 0
        get_value = getattr(self.dpg, "get_value", None)
        if get_value is not None:
            try:
                label = get_value("kin_teach_combo")
                if isinstance(label, str) and label.startswith("P"):
                    index = int(label[1:].split(" ", 1)[0]) - 1
            except (TypeError, ValueError):
                index = 0
        self._apply({"kind": "teach_recall", "index": index})

    def _on_teach_clear(self) -> None:
        self._apply({"kind": "teach_clear"})

    def _on_ik_solve(self) -> None:
        """Queues the solve; the six target fields are read from pump()."""
        self._queue_command("ik")

    def _queue_command(self, command: str) -> None:
        """Appends to the deferred-command queue, creating it when absent.

        ``getattr`` keeps partially initialised workspaces (unit tests build one
        without running ``__init__``) working instead of raising AttributeError.
        """
        pending = getattr(self, "_pending_commands", None)
        if pending is None:
            pending = self._pending_commands = []
        pending.append(command)

    def _run_ik_solve(self) -> None:
        dpg = self.dpg
        kin = getattr(self, "_robot_kin", None)
        if kin is None:
            self.state.ik_status = "未加载 URDF，无法求解 IK"
            self._sync_kinematics(sync_sliders=False)
            self._refresh_labels()
            return
        get_value = getattr(dpg, "get_value", None)
        if get_value is None:  # pragma: no cover - real DPG always provides it
            return

        def read(tag: str, default: float) -> float:
            try:
                return float(get_value(tag))
            except (TypeError, ValueError):
                return default

        xyz = [
            read(f"kin_ik_{axis}", default)
            for axis, default in zip("xyz", (300.0, -200.0, 600.0))
        ]
        rpy_deg = [read(f"kin_ik_{axis}", 0.0) for axis in ("roll", "pitch", "yaw")]
        result = kin.inverse_kinematics(
            xyz,
            [math.radians(value) for value in rpy_deg],
            seed=self.state.joint_angles,
        )
        if result.success:
            status = (
                f"收敛 · 误差 {result.position_error_mm:.2f} mm / "
                f"{math.degrees(result.rotation_error_rad):.2f}°"
            )
        else:
            status = (
                f"未收敛 · 误差 {result.position_error_mm:.1f} mm"
                "（目标可能超出工作空间）"
            )
        self._apply({"kind": "ik", "q": list(result.q), "status": status})

    def _show_help(self) -> None:
        """Toggles the help dialog.

        The menu entry used to write one status line and leave the operator
        with nothing to read. It now opens a real window with the mouse and
        keyboard reference, which is also what F1 does.
        """
        self._help_open = not getattr(self, "_help_open", False)
        dpg = self.dpg
        exists = getattr(dpg, "does_item_exist", None)
        if exists is not None and not exists("help_window"):
            self._help_open = False
            return
        dpg.configure_item("help_window", show=self._help_open)
        self.state.last_action = f"help:{'open' if self._help_open else 'closed'}"
        self._status_hint = "帮助已打开" if self._help_open else "帮助已关闭"
        self._refresh_labels()

    def snapshot(self) -> Dict[str, Any]:
        view_model = self.view_model_snapshot()
        return {
            "status": "rendered",
            "interaction": self.state.to_dict(),
            # §10.6 view model: a headless snapshot must be able to prove what
            # the banner said and why the export was closed.
            "view_model": view_model,
            "views_open": sorted(name for name, shown in self.view_windows.items() if shown),
            "urdf_links": self.state.urdf_link_count,
            "replans": self._replans,
            # Diagnostics travel with the state: a headless run has no window
            # to open, and "why did the canvas go black" is exactly what a
            # failure report needs.
            "log": studio_log.LOG.lines("INFO", limit=200),
            # Read-back health.  The damage rate is a property of the driver,
            # not of the scene, so it has to be visible in the report: a high
            # `damaged / paints` ratio explains stutter that no profile of the
            # Python side can account for.
            "render": {
                "paints": getattr(self, "_render_paints", 0),
                "damaged_reads": getattr(self, "_render_damaged", 0),
                "retries": getattr(self, "_render_retries", 0),
                "stale_paints": getattr(self, "_render_stale", 0),
                "rebuilds": getattr(self, "_renderer_rebuilds", 0),
                "paint_ms": round(float(getattr(self, "_paint_ms", 0.0)), 2),
                # Which canvas tier produced the picture: a "soft while
                # dragging" report is answered here, not by guessing.
                "canvas_scale": round(float(getattr(self, "_canvas_scale", 1.0)), 2),
                "canvas_texture": getattr(self, "_canvas_texture", _SCENE_TEXTURE),
            },
            "capture": (
                {
                    "source": result["source"],
                    "view": result["view"],
                    "mode": result["mode"],
                    "caption": result["caption"],
                    "shape": list(result["image"].shape[:2]),
                }
                if (result := getattr(self, "_capture_result", None)) is not None
                else None
            ),
            # The plate itself, as data: a headless run has no window, and
            # "what did the HUD claim about this pose" is exactly the question
            # a report has to answer.  ``None`` until the first scored tick.
            "pose_score": self._score_report(),
        }

    def _score_report(self) -> Optional[Dict[str, Any]]:
        """The last snapshot plus the config that produced it, as plain data."""
        snapshot = getattr(self, "_score_snapshot", None)
        engine = getattr(self, "_score_engine", None)
        if snapshot is None or engine is None:
            return None
        report = snapshot.to_dict()
        report["config"] = engine.config.to_dict()
        report["history"] = {
            "keys": list(engine.history.keys),
            "totals": [round(float(value), 2) for value in engine.history.totals],
        }
        report["alert_count"] = len(snapshot.alerts)
        report["geometry_configured"] = bool(getattr(engine.collision, "built", False))
        report["hud"] = self._score_hud_metrics()
        report["collision_highlight"] = self._collision_highlight_state()
        return report

    def _layout_report(self) -> Dict[str, Any]:
        """Measured rects of every widget involved in vertical budgeting.

        Startup clipping ("the card lost its button at first paint") can only
        be diagnosed with real numbers: the constants are fallbacks, the
        measured rects are what the operator actually sees.  Dumped through
        ``INSPECT_STUDIO_LAYOUT_JSON`` next to the acceptance snapshot.
        """
        dpg = self.dpg
        get_pos = getattr(dpg, "get_item_pos", None)
        get_size = getattr(dpg, "get_item_rect_size", None)
        exists = getattr(dpg, "does_item_exist", None)
        out: Dict[str, Any] = {
            "viewport_client": list(self._viewport_client()),
            "preview_dock_h": int(getattr(self, "_preview_dock_h", 0) or 0),
            "empty_card_needs_h": int(self._empty_card_height()),
        }
        if get_pos is None or get_size is None:
            out["status"] = "no-dpg-queries"
            return out
        tags = [
            "body_row", "status_bar", "status_row",
            "scene_panel", "scene_image", "scene_hint", "scene_telemetry",
            "empty_state_card", "empty_title", "empty_body", "btn_empty_import",
            "preview_dock", "preview_dock_bar", "preview_row",
            "control_panel", "control_scroll", "joint_dock",
            "kin_sliders_container",
        ]
        for name in studio_state.VIEW_NAMES:
            tags += [f"view_panel_{name}", f"bar_{name}", f"img_{name}",
                     f"hud_{name}"]
        for tag in tags:
            if exists is not None and not exists(tag):
                continue
            try:
                out[tag] = {
                    "pos": [int(v) for v in get_pos(tag)],
                    "size": [int(v) for v in get_size(tag)],
                }
            except Exception:  # pragma: no cover - depends on DPG build
                continue
        return out

    def _score_hud_metrics(self) -> Dict[str, Any]:
        """Measured rects of the card: the only trustworthy vertical budget.

        Summing the constants is exactly how the joint panel once lost a row
        (text lays out by line height, not by the height passed to the widget),
        so the card's own geometry is exported next to the numbers it shows and
        an acceptance run can assert the four rows are *inside* the card.
        """
        dpg = self.dpg
        get_pos = getattr(dpg, "get_item_pos", None)
        get_size = getattr(dpg, "get_item_rect_size", None)
        exists = getattr(dpg, "does_item_exist", None)
        out: Dict[str, Any] = {
            "open": bool(getattr(self, "_score_open", False)),
            "configured_h": int(self._score_hud_height()),
        }
        if get_pos is None or get_size is None:
            return out
        tags = ["score_hud", "score_head", "score_blocker"]
        tags += [f"score_row_{key}" for key in pose_score.DIMENSIONS]
        tags += ["score_body"]
        for tag in tags:
            if exists is not None:
                try:
                    if not exists(tag):
                        continue
                except Exception:  # pragma: no cover - depends on DPG build
                    continue
            try:
                out[tag] = {
                    "pos": [int(value) for value in get_pos(tag)],
                    "size": [int(value) for value in get_size(tag)],
                }
            except Exception:  # pragma: no cover - depends on DPG build
                continue
        return out


def _prop_label(name: str) -> str:
    """Human label for a picked prop, used in the status hint and inspector."""
    if name.startswith(_COLLISION_HL_PREFIX):
        name = name[len(_COLLISION_HL_PREFIX) :]
    if name.startswith("urdf:"):
        parts = str(name).split(":")
        return f"机械臂 {parts[1]}" if len(parts) > 1 else str(name)
    overrides = {
        "workpiece": "工件",
        "__imported_part__": "导入工件",
        "__grid__": "地面网格",
        "tracker_cameras": "Tracker 双目",
    }
    if name in overrides:
        return overrides[str(name)]
    if name.startswith("scanner"):
        return "末端 Scanner"
    if name.startswith("cage"):
        return "Scanner 球笼"
    if name.startswith("tracker"):
        return "Tracker 支架"
    if name.startswith("marker"):
        return "球笼标志点"
    if name.startswith("turntable"):
        return "工件转台"
    if name.startswith("path") or name.startswith("collision"):
        return "轨迹"
    return str(name)


def _layer_group(name: str) -> str:
    """Maps a concrete geometry layer onto its visibility group.

    Delegates to :func:`sim.interactive.layer_group` -- the canonical mapping
    already used by the Open3D viewer -- so the two front ends can never
    disagree about which switch hides which geometry. Only the abbreviations
    that exist solely in the ribbon (``urdf:*`` links, collision paths) are
    handled here.
    """
    if name.startswith(_COLLISION_HL_PREFIX):
        name = name[len(_COLLISION_HL_PREFIX) :]
    if name.startswith("urdf:") or name.startswith("arm_"):
        return "arm"
    if name.startswith("path") or name.startswith("collision"):
        return "path"
    return interactive.layer_group(name)


def _tree_primary_label(label: str) -> str:
    """Short headline shown on a tree row; the full bilingual label is tooltip.

    ``"基座 / base_link"`` -> ``"基座"``; ``"机械臂 (Robot Arm)"`` ->
    ``"机械臂"``.  A parenthetical note that carries no English gloss (the
    ``"(6 轴)"`` in ``"关节连杆 (6 轴)"``) is kept: it is information, not a
    translation.  Four columns of scene objects at 300 px cannot show both
    languages on every row, so the inspector and the tooltip keep the full
    name and the row stays readable.
    """
    text = str(label).strip()
    if " / " in text:
        head = text.split(" / ", 1)[0].strip()
        if head:
            return head
    if text.endswith((")", "）")):
        cut = max(text.rfind("("), text.rfind("（"))
        if cut > 0:
            head = text[:cut].strip()
            inner = text[cut + 1 : -1].strip()
            has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in inner)
            has_latin = any(
                ("A" <= ch <= "Z") or ("a" <= ch <= "z") for ch in inner
            )
            if head and inner and has_latin and not has_cjk:
                return head
    return text


def _complete_paint(workspace: Any, attempts: int = 8) -> np.ndarray:
    """Paints until an undamaged read-back is in hand, then returns that frame.

    A snapshot is a single artefact for a human review or a CI diff, so it is
    worth more renders than a live canvas: at the measured ~70% damage rate on
    the reference cell, eight attempts miss about once in 7000 dumps, and each
    attempt only costs a render.  A damaged paint already returns the previous
    complete frame, so the worst case is that this returns the last good one.
    """
    # A capture result is deliberately frozen on the canvas; re-rendering the
    # 3D scene for a snapshot would export something the operator is not
    # looking at. Only the normal 3D view needs the damaged-read-back loop.
    if getattr(workspace, "_capture_view_active", False):
        result = getattr(workspace, "_capture_result", None)
        if result is not None:
            return result["texture"]
    freeze = getattr(workspace, "_canvas_freeze", None)
    if freeze is not None:
        return freeze["texture"]
    frame = workspace.render_scene()
    for _ in range(max(0, attempts - 1)):
        if not getattr(workspace, "_damage_streak", 0):
            break
        frame = workspace.render_scene()
    return frame


def _parse_viewport_override(value: str) -> Optional[Tuple[int, int]]:
    """Parses ``"1024x576"`` (or ``"1024,576"``) into a viewport size.

    Used only by ``INSPECT_STUDIO_VIEWPORT`` so an acceptance run can force the
    audit's exact client size instead of inheriting the developer's monitor.
    Malformed values are ignored rather than aborting the launch.
    """
    text = str(value or "").strip().lower()
    if not text:
        return None
    for separator in ("x", ",", " ", "×"):
        if separator in text:
            left, _, right = text.partition(separator)
            try:
                width, height = int(left.strip()), int(right.strip())
            except ValueError:
                return None
            if width >= 480 and height >= 360:
                return width, height
            return None
    return None


def run_studio(
    payload: Mapping[str, Any],
    on_replan: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
    urdf_path: str = "",
    initial_views: Sequence[str] = (),
    part_path: str = "",
    view_model: Optional[Any] = None,
    part_offset: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Opens the ribbon workspace and blocks until the viewport is closed."""
    available, reason = studio_available()
    if not available:
        return {"status": "unavailable", "reason": reason}
    import dearpygui.dearpygui as dpg

    # Mirror stderr into the console buffer before anything else can write to
    # it: the first lines (font fallback, Open3D/Filament banner, URDF errors)
    # are exactly the ones a bug report needs, and they happen during startup.
    studio_log.install_stderr_tee()
    studio_log.LOG.info("Console 已接管 stderr；F2 打开日志窗口", source="studio")
    dpg.create_context()
    workspace: Optional[_StudioWorkspace] = None
    try:
        workspace = _StudioWorkspace(
            payload, on_replan, urdf_path, initial_views, view_model=view_model
        )
        if part_path:
            # Called from the main flow (not a DPG event callback), so the
            # B-rep triangulation and GPU upload happen on the render thread.
            workspace._load_part(str(part_path), part_offset)
        # Size the window from the actual display. The sensor feeds are now a
        # dock inside the workspace, so no screen space is reserved for
        # floating windows: --views only decides which thumbnails are shown.
        # ``INSPECT_STUDIO_VIEWPORT=1024x576`` forces a size for acceptance
        # snapshots and small-screen reproductions; without it the display wins.
        desktop = studio_layout.desktop_size()
        override = _parse_viewport_override(os.environ.get("INSPECT_STUDIO_VIEWPORT", ""))
        if override is not None:
            desktop = override
        plan = studio_layout.plan_viewport(desktop, 0)
        workspace._plan = plan
        dpg.create_viewport(
            title="InspectStudio Studio",
            width=plan.width,
            height=plan.height,
            resizable=True,
        )
        dpg.setup_dearpygui()
        # The workspace is a plain window, not the primary window: DPG draws all
        # windows inside one OS window, so a primary workspace would leave no
        # room for the sensor previews and they would be clipped away.
        set_resize = getattr(dpg, "set_viewport_resize_callback", None)
        on_resize = getattr(workspace, "_on_viewport_resize", None)
        if set_resize is not None and on_resize is not None:
            set_resize(on_resize)
        dpg.show_viewport()
        # The native HWND exists only now: subclass it for Explorer drops.
        install_drop = getattr(workspace, "_install_file_drop", None)
        if install_drop is not None:
            install_drop()
        # The client size is only known once the viewport exists: re-flow the
        # columns from it, position the workspace, then paint the scene into the
        # final texture size.
        layout_now = getattr(workspace, "_layout_now", None)
        if layout_now is not None:
            layout_now()
        workspace.refresh()
        # Kiosk/CI deep link: captures the current pose once after startup so a
        # headless snapshot can verify the capture pipeline end to end without
        # synthesising DPG mouse input.
        if os.environ.get("INSPECT_STUDIO_CAPTURE", "").strip().lower() in (
            "1", "true", "yes", "on",
        ):
            workspace._queue_command("capture")
        # Acceptance hook: open the themed workpiece picker on startup so a
        # screenshot can verify the dialog chrome without synthesising input.
        if os.environ.get("INSPECT_STUDIO_IMPORT_DIALOG", "").strip().lower() in (
            "1", "true", "yes", "on",
        ):
            open_import = getattr(workspace, "_on_import_part", None)
            if open_import is not None:
                open_import()
        # Optional PNG dump of the actual 3D canvas, useful for headless CI
        # verification when the desktop framebuffer cannot be captured.
        #
        # Written *inside* the loop, not before it: the pre-loop frame is the
        # construction-time paint, so anything that a pump() tick produces --
        # the live scan-coverage colours, a refine pass, playback -- was simply
        # missing from every CI snapshot. INSPECT_STUDIO_SNAPSHOT_DELAY (s)
        # controls how long the loop runs first.
        snapshot = os.environ.get("INSPECT_STUDIO_SNAPSHOT", "").strip()
        try:
            snapshot_delay = max(0.0, float(
                os.environ.get("INSPECT_STUDIO_SNAPSHOT_DELAY", "0.8") or 0.8
            ))
        except (TypeError, ValueError):
            snapshot_delay = 0.8
        snapshot_due = time.perf_counter() + snapshot_delay
        snapshot_pending = bool(snapshot)
        # Headless evidence for the *panel*, not just the canvas: the HUD is a
        # widget tree, so a PNG of the render cannot show what it claimed.  This
        # writes the same report :meth:`_StudioWorkspace.snapshot` returns, so
        # an acceptance run can assert on the numbers the operator saw.
        score_json = os.environ.get("INSPECT_STUDIO_SCORE_JSON", "").strip()
        score_pending = bool(score_json)
        score_due = time.perf_counter() + snapshot_delay
        # Measured widget rects for the vertical-budget audit: proves (or
        # refutes) "controls are clipped at startup" with real numbers.
        layout_json = os.environ.get("INSPECT_STUDIO_LAYOUT_JSON", "").strip()
        layout_pending = bool(layout_json)
        layout_due = time.perf_counter() + snapshot_delay
        # Frame counter for the acceptance report: the HUD can only refresh on a
        # frame, so "10 Hz" is a property of the loop rate and has to be
        # measured next to the snapshot instead of assumed.
        loop_start = time.perf_counter()
        loop_frames = 0
        # Drive the GUI with our own render loop instead of start_dearpygui().
        # Playback advances in workspace.pump() using a wall-clock interval, so
        # no set_frame_callback is ever queued. DPG 2.x flushes queued frame
        # callbacks during viewport teardown and a tick firing there touches an
        # unadopted thread -> native abort (getState "thread not adopted").
        while dpg.is_dearpygui_running():
            # One transient frame failure used to bubble out of this loop and
            # destroy the context (cli exit 2): orbit / zoom / pan then looked
            # permanently dead even though the camera state was fine.  Keep the
            # session alive; the workspace resets its half-written state and
            # repaints on the next tick.
            try:
                workspace.pump()
            except Exception as exc:
                recover = getattr(workspace, "_recover_from_pump_failure", None)
                if recover is not None:
                    try:
                        recover(exc)
                    except Exception:  # pragma: no cover - recovery never raises
                        pass
            dpg.render_dearpygui_frame()
            loop_frames += 1
            if score_pending and time.perf_counter() >= score_due:
                score_pending = False
                try:
                    report = workspace._score_report()
                    if report is not None:
                        elapsed = max(1e-6, time.perf_counter() - loop_start)
                        report["loop"] = {
                            "frames": int(loop_frames),
                            "elapsed_s": round(elapsed, 2),
                            "frame_hz": round(loop_frames / elapsed, 1),
                            "score_hz": round(float(report.get("sequence") or 0) / elapsed, 1),
                        }
                    with open(score_json, "w", encoding="utf-8") as handle:
                        json.dump(
                            report if report is not None else {"status": "not_scored"},
                            handle,
                            ensure_ascii=False,
                            indent=2,
                        )
                    print(f"[studio] score report written: {score_json}", file=sys.stderr)
                except Exception as exc:  # pragma: no cover - path problems
                    print(
                        f"[studio] score report failed: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
            if layout_pending and time.perf_counter() >= layout_due:
                layout_pending = False
                try:
                    with open(layout_json, "w", encoding="utf-8") as handle:
                        json.dump(
                            workspace._layout_report(),
                            handle,
                            ensure_ascii=False,
                            indent=2,
                        )
                    print(f"[studio] layout report written: {layout_json}", file=sys.stderr)
                except Exception as exc:  # pragma: no cover - path problems
                    print(
                        f"[studio] layout report failed: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
            if snapshot_pending and time.perf_counter() >= snapshot_due:
                snapshot_pending = False
                try:
                    from PIL import Image

                    frame = _complete_paint(workspace)
                    Image.fromarray(frame).save(snapshot)
                    print(f"[studio] snapshot written: {snapshot}", file=sys.stderr)
                except Exception as exc:  # pragma: no cover - depends on driver
                    print(
                        f"[studio] snapshot failed: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
        return workspace.snapshot()
    except Exception as exc:  # pragma: no cover - depends on display driver
        import traceback

        return {
            "status": "degraded",
            "reason": f"studio workspace unavailable ({type(exc).__name__}: {exc})\n"
            + traceback.format_exc(limit=6),
        }
    finally:
        # Stop the playback tick chain before destroying the context; a queued
        # tick firing during teardown raises DPG's "thread not adopted" assert.
        if workspace is not None:
            workspace.dispose()
        dpg.destroy_context()
        # A packaged run has no terminal; an explicit dump path is how a user
        # hands over what happened.  Written before the tee is removed so the
        # final teardown messages are included.
        log_path = os.environ.get("INSPECT_STUDIO_LOG_FILE", "").strip()
        if log_path:
            try:
                with open(log_path, "w", encoding="utf-8") as handle:
                    handle.write(studio_log.LOG.text("DEBUG") + "\n")
            except OSError as exc:  # pragma: no cover - path problems
                print(f"[studio] log dump failed: {exc}", file=sys.stderr)
        studio_log.remove_stderr_tee()
