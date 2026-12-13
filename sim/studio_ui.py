# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Design tokens and pure helpers for the studio shell (no GUI imports).

The workspace grew its colours, spacing and navigation affordances inline,
which is why the same semantic state could be teal here and orange there.
Everything visual that can be expressed as data lives here instead:

* :data:`PALETTE` -- one background ramp, one text ramp, one semantic set.
  A widget never invents a colour; it asks for a role.
* :data:`STATUS_TONES` -- severity -> (colour, glyph).  Colour is never the
  only carrier: the glyph changes with it.
* :data:`TOOL_RAIL` -- the left vertical tool strip, as data, so the builder
  and the tests agree on what each rail button does.
* :func:`cube_zones` / :func:`cube_hit` -- the viewport navigation cube.  Pure
  geometry, so a click zone can be unit-tested without a GPU or a window.

Nothing here imports DearPyGui or Open3D: the module is importable (and
testable) on a headless box.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

__all__ = [
    "PALETTE",
    "STATUS_TONES",
    "FONT_UI",
    "FONT_MONO",
    "TOOL_RAIL",
    "TREE_ICONS",
    "TREE_GUIDE",
    "BANNER_ECHO_MAX",
    "CUBE_SIZE",
    "CUBE_MARGIN",
    "CUBE_FACES",
    "Rect",
    "cube_zones",
    "cube_hit",
    "RAIL_W",
    "STATUS_BAR_H",
    "ACTION_BAR_H",
    "JOINT_DOCK_HEADER_H",
    "JOINT_DOCK_ROW_H",
    "JOINT_DOCK_PAD_H",
    "JOINT_DOCK_MAX_SHARE",
    "joint_dock_height",
    "panel_split",
    "MIN_TASK_SCROLL_H",
    "DOCK_TAB_CHROME_H",
    "region_of",
    "clamp_region",
]

# ---------------------------------------------------------------------------
# Colour: two background ramps, three text tiers, five semantic roles
# ---------------------------------------------------------------------------
#: Background ramp.  The app shell is the darkest surface, panels sit one step
#: above it, and inputs are darker than the panel they live on -- that inverted
#: third step is what makes a field read as "type here" without a heavy border.
PALETTE: Dict[str, Tuple[int, int, int]] = {
    "bg_app": (13, 15, 20),          # #0D0F14  window / viewport surround
    "bg_panel": (21, 24, 32),        # #151820  side panels, dock
    "bg_panel_alt": (26, 30, 40),    # #1A1E28  banners, headers, toolbars
    "bg_input": (15, 18, 25),        # #0F1219  combo / input / slider track
    "bg_hover": (35, 41, 54),        # #232936
    "bg_active": (44, 52, 68),       # #2C3444
    "border": (37, 42, 55),          # #252A37  1 px hairlines only
    "border_strong": (52, 60, 76),   # #343C4C  focus / selected frame
    "text": (232, 237, 245),         # #E8EDF5  titles, values
    "text_dim": (158, 168, 184),     # #9EA8B8  secondary labels
    "text_muted": (104, 114, 132),   # #687284  hints, disabled
    "accent": (0, 176, 165),         # #00B0A5  brand / primary action
    "accent_hover": (0, 205, 192),
    "accent_active": (0, 230, 215),
    "accent_soft": (0, 116, 110),    # filled row behind a selected tab
    "ok": (78, 201, 137),
    "warn": (242, 169, 59),
    "error": (232, 92, 92),
    "info": (86, 156, 232),
    "select": (255, 204, 92),        # #FFCC5C  selection brackets
    "scene_bg": (16, 18, 25),        # rendered viewport background
    # LineSet vertex colours are linear and Filament tone-maps them down hard:
    # the old (10,11,14) / (22,25,31) pair rendered *darker than the 16,18,25
    # background*, so the ground plane was effectively invisible.  These land
    # a few steps above the background without competing with the robot.
    "grid": (44, 52, 68),
    "grid_axis": (82, 96, 120),
}

#: Severity -> (colour, glyph).  Red is reserved for a hard failure; a stale
#: plan is a warning the operator must act on, not an error.
STATUS_TONES: Dict[str, Tuple[Tuple[int, int, int], str]] = {
    "ok": (PALETTE["ok"], "√"),
    "info": (PALETTE["info"], "•"),
    "warn": (PALETTE["warn"], "▲"),
    "error": (PALETTE["error"], "×"),
    "idle": (PALETTE["text_muted"], "○"),
}

#: Font family hints, tried in order.  ``_resolve_cjk_font`` owns the search;
#: these names only document the intent and are used for the monospace face.
FONT_UI = ("Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", "Segoe UI")
FONT_MONO = ("Consolas", "Cascadia Mono", "DejaVu Sans Mono", "Courier New")

#: Type scale in pixels at the default 26 px UI font (the app runs at 150 %
#: desktop scaling, so 26 client px ~= 17 pt).  Ratios, not absolutes: the
#: builder multiplies by ``INSPECT_STUDIO_FONT_SIZE / 26``.
FONT_TIERS: Dict[str, float] = {
    "display": 1.15,   # panel titles
    "body": 1.0,       # labels, values
    "caption": 0.85,   # hints, evidence lines
    "mono": 0.95,      # numeric readouts
}

# ---------------------------------------------------------------------------
# Left tool rail (data, so builder + tests share one description)
# ---------------------------------------------------------------------------
#: Rail button width.  One CJK glyph plus padding stays legible at 26 px; a
#: two-glyph label gets clipped, so labels are single characters with tooltips.
RAIL_W = 48

#: ``(id, glyph, tooltip, command)``.  ``command`` is drained by
#: :meth:`_StudioWorkspace._run_rail_command`, never executed in a callback.
TOOL_RAIL: Tuple[Tuple[str, str, str, str], ...] = (
    # Symbols, not CJK words: a vertical stack of "选/移/转" reads as a line
    # of prose turned sideways.  Every glyph here is verified against the
    # actual UI font by tests/test_t38_ui_design_system.py -- notdef glyphs
    # silently render as "?".  The full name lives in the tooltip.
    ("select", "◎", "选择：点模型选中，Esc 取消（左键点选）", "select_mode"),
    ("move", "→", "平移手柄：拖动末端工具坐标系", "gizmo_translate"),
    ("rotate", "◌", "旋转手柄：绕轴旋转当前目标", "gizmo_rotate"),
    ("focus", "⊕", "聚焦选中对象（双击模型同效）", "focus_selection"),
    ("iso", "◇", "等轴视角（F8 复位）", "preset_iso"),
    ("top", "□", "顶视", "preset_top"),
    ("front", "◆", "正视", "preset_front"),
    ("play", "»", "播放 / 暂停轨迹（F9）", "play"),
    ("prev", "‹", "上一测量站点", "prev_station"),
    ("next", "›", "下一测量站点", "next_station"),
)

#: Minimal line-art badges for the scene tree.  A tree made only of words asks
#: the operator to read every row before he knows which subsystem it is.
TREE_ICONS: Dict[str, str] = {
    "root_arm": "◆", "root_scene": "□", "root_external": "→",
    "root_sensors": "◎", "root_path": "◇", "root_ref": "⊕",
    "arm": "◆", "workpiece": "□", "scan_coverage": "◇", "markers": "◎",
    "heatmap": "■", "obstacles": "■", "turntable": "◌", "stations": "□",
    "tracker": "◎", "scanner": "⊕", "path": "→", "grid": "⊕",
}
#: Vertical guide printed before a child row; the font covers box drawing.
TREE_GUIDE = "│"
#: Longest headline echoed from the plan banner into the status bar.  The
#: banner itself is a paragraph; the status line is a *status*, not a second
#: place to read the same paragraph.
BANNER_ECHO_MAX = 30

# ---------------------------------------------------------------------------
# Viewport navigation cube
# ---------------------------------------------------------------------------
CUBE_SIZE = 84        # outer square, viewport pixels (was 118: too loud)
CUBE_MARGIN = 14      # inset from the canvas' top-right corner

#: Face id -> (glyph, preset).  The cube is a cross: the four sides surround a
#: centre cell, with 顶/底 above and below.  ``preset`` values are the camera
#: presets ``_StudioWorkspace._preset`` understands.
CUBE_FACES: Tuple[Tuple[str, str, str], ...] = (
    ("top", "顶", "top"),
    ("left", "左", "left"),
    ("front", "前", "front"),
    ("right", "右", "right"),
    ("bottom", "底", "bottom"),
)

Rect = Tuple[int, int, int, int]   # (x, y, w, h)


def region_of(box: Rect, width: int, height: int) -> Rect:
    """Clips ``box`` to an image, returning a possibly empty region."""
    x, y, w, h = (int(value) for value in box)
    x0 = max(0, min(int(width), x))
    y0 = max(0, min(int(height), y))
    x1 = max(0, min(int(width), x + w))
    y1 = max(0, min(int(height), y + h))
    return (x0, y0, max(0, x1 - x0), max(0, y1 - y0))


def clamp_region(x: float, y: float, w: float, h: float, width: int, height: int) -> Rect:
    """Integer box for a float rectangle, clipped to the frame."""
    return region_of(
        (
            int(round(float(x))),
            int(round(float(y))),
            int(round(float(w))),
            int(round(float(h))),
        ),
        width,
        height,
    )


def cube_zones(
    width: int,
    height: int,
    size: int = CUBE_SIZE,
    margin: int = CUBE_MARGIN,
    top_edge: int = 0,
) -> Dict[str, Rect]:
    """Hit boxes of the navigation cube, in canvas pixel coordinates.

    A 3x3 cross: the centre cell is 前, the left/right cells are 左/右, and the
    top/bottom cells are 顶/底.  The four corner cells stay empty so a stray
    click near the cube does not snap the camera.

    ``top_edge`` is the first *visible* row of the canvas.  The 3D widget draws
    the render cover-fit through a uv window, so the top of the texture is
    cropped away; anchoring the cube at the texture's y=0 painted it into that
    hidden band and only its lowest cell ever reached the screen.
    """
    width, height = max(1, int(width)), max(1, int(height))
    side = max(24, min(int(size), width, height))
    cell = side // 3
    left = max(0, width - side - int(margin))
    top = max(0, int(top_edge) + int(margin))
    zones: Dict[str, Rect] = {}
    for face, _glyph, _preset in CUBE_FACES:
        if face == "top":
            column, row = 1, 0
        elif face == "bottom":
            column, row = 1, 2
        elif face == "left":
            column, row = 0, 1
        elif face == "right":
            column, row = 2, 1
        else:                       # front -> centre
            column, row = 1, 1
        zones[face] = (left + column * cell, top + row * cell, cell, cell)
    return zones


def cube_hit(
    x: float,
    y: float,
    width: int,
    height: int,
    size: int = CUBE_SIZE,
    margin: int = CUBE_MARGIN,
    top_edge: int = 0,
) -> Optional[str]:
    """Camera preset under a canvas pixel, or ``None``.

    Returns the *preset* name (``top``/``left``/``front``/``right``/``bottom``)
    rather than the face id, so the caller can hand it straight to ``_preset``.
    """
    point_x, point_y = float(x), float(y)
    zones = cube_zones(width, height, size, margin, top_edge)
    for face, _glyph, preset in CUBE_FACES:
        zx, zy, zw, zh = zones[face]
        if zx <= point_x < zx + zw and zy <= point_y < zy + zh:
            return preset
    return None


# ---------------------------------------------------------------------------
# Shell metrics (client px at the default font size)
# ---------------------------------------------------------------------------
#: Fixed rows: top toolbar and the bottom status bar.  Both are outside the
#: scrolling body, so they are subtracted before the columns are split.
TOOLBAR_H = 46
STATUS_BAR_H = 44
#: Primary-action bar pinned under the right panel's scroll area.
ACTION_BAR_H = 86
#: Always-visible teach pendant (joint sliders).  It sits above the pinned
#: action bar and *outside* both the tab content and its scroll area: reaching
#: a joint used to take "switch to the 运动学 tab", and the operator touches it
#: most while positioning the arm.  Its height is subtracted from the tab
#: scroll area, so the action bar never leaves the panel.
#: Row height is *measured*, not guessed: consecutive ``kin_joint_row_*`` tops
#: sat 43 px apart while the row was a full-height slider, and budgeting 24/26
#: clipped the last three axes of a six-axis arm.
JOINT_DOCK_HEADER_H = 26
#: 36 px slider + the 7 px item gap.  DearPyGui fixes a slider's grab height,
#: so a row cannot be made thinner by asking for ``height``; the budget has to
#: state what the widget tree actually measures.
JOINT_DOCK_ROW_H = 43
JOINT_DOCK_PAD_H = 8
#: Below this the tab area is one visible row; the pendant gives up its share
#: first so the pinned action never leaves the panel.
MIN_TASK_SCROLL_H = 132
#: Share of the *free* panel height the pendant may claim before it scrolls
#: instead of growing.  On a 1366x768 client six rows plus the rest of the
#: chrome would otherwise push the pinned action bar past the panel edge.
JOINT_DOCK_MAX_SHARE = 0.40


def panel_split(
    body_h: int,
    dof: int,
    *,
    joint_open: bool = True,
    chrome_h: int = 0,
) -> Tuple[int, int]:
    """Splits the right panel's body height into ``(pendant, tab_scroll)``.

    One function, two consumers: the build path and :meth:`_apply_geometry`
    both have to arrive at the same numbers, and the invariant the audit cares
    about -- pendant + scroll + chrome never exceed the panel -- is easiest to
    hold when a single place does the arithmetic.  ``chrome_h`` is everything
    else that is pinned (``ACTION_BAR_H`` plus the panel's own padding).

    The two returned heights are guaranteed to sum to the space left after
    every fixed row, so nothing can overlap by construction.  Order of
    sacrifice when the client is short:

    1. the pendant shrinks to its share of the free height,
    2. the tab area is never allowed under :data:`MIN_TASK_SCROLL_H`,
    3. the pendant gives back whatever that floor still needs.
    """
    space = max(0, int(body_h) - int(chrome_h))
    if space <= MIN_TASK_SCROLL_H:
        return 0, space
    pendant = joint_dock_height(dof, joint_open, available_h=space)
    task = space - pendant
    if task < MIN_TASK_SCROLL_H:
        pendant = max(0, space - MIN_TASK_SCROLL_H)
        task = space - pendant
    return pendant, task


def joint_dock_height(
    dof: int, open_it: bool = True, available_h: Optional[int] = None
) -> int:
    """Height the always-visible teach pendant claims in the right panel.

    The caller subtracts exactly this from the tab scroll area, so opening or
    collapsing the pendant never pushes the pinned primary action out of the
    panel.  ``available_h`` (the panel's body height) caps the pendant at
    :data:`JOINT_DOCK_MAX_SHARE` so a 7-axis import on a short client scrolls
    inside the pendant rather than eating the whole panel.  ``None`` keeps the
    uncapped value, which is what a pure budget calculation wants.
    """
    if not open_it:
        return 0
    rows = max(1, int(dof))
    needed = JOINT_DOCK_HEADER_H + rows * JOINT_DOCK_ROW_H + JOINT_DOCK_PAD_H
    if available_h is None:
        return needed
    floor = JOINT_DOCK_HEADER_H + JOINT_DOCK_ROW_H + JOINT_DOCK_PAD_H
    cap = max(floor, int(float(available_h) * JOINT_DOCK_MAX_SHARE))
    return min(needed, cap)
#: Tab strip + per-feed control row + HUD line inside the bottom dock.
DOCK_TAB_CHROME_H = 104


def rail_commands() -> List[str]:
    """Command ids of the tool rail, in display order."""
    return [entry[3] for entry in TOOL_RAIL]


def face_glyphs() -> Sequence[Tuple[str, str]]:
    """``(face, glyph)`` pairs, for drawing the cube without the presets."""
    return [(face, glyph) for face, glyph, _preset in CUBE_FACES]
