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
    "PRIMARY_TEXT",
    "SPACING",
    "RADIUS",
    "TYPE_ROLE_TO_TIER",
    "STEPS",
    "STEP_SHORT_LABELS",
    "STATUS_STRIP",
    "GATE_ITEMS",
    "GATE_ACTIONS",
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
    "app_version",
    "cube_zones",
    "cube_hit",
    "RAIL_W",
    "STATUS_BAR_H",
    "STEP_BAR_H",
    "STATUS_STRIP_H",
    "DIAG_TOGGLE_H",
    "DIAG_BODY_H",
    "JOINT_DOCK_HEADER_H",
    "JOINT_DOCK_ROW_H",
    "JOINT_DOCK_PAD_H",
    "JOINT_DOCK_MAX_SHARE",
    "joint_dock_height",
    "panel_budget",
    "CARD_HEAD_H",
    "MIN_TASK_SCROLL_H",
    "ACTION_BAR_H",
    "DOCK_TAB_CHROME_H",
    "region_of",
    "clamp_region",
]

# ---------------------------------------------------------------------------
# Colour: two background ramps, three text tiers, five semantic roles
# ---------------------------------------------------------------------------
#: Background ramp, taken verbatim from the 2026-12-07 audit's token table.
#: The app shell is the darkest surface, panels sit one step above it, and the
#: raised surface (cards, headers, toolbars) is lighter again -- elevation is
#: carried by lightness, not by a border on every child window.
PALETTE: Dict[str, Tuple[int, int, int]] = {
    "bg_app": (13, 17, 23),          # #0d1117  window / viewport surround
    "bg_panel": (22, 27, 34),        # #161b22  side panels, diagnostics
    "bg_panel_alt": (28, 33, 40),    # #1c2128  cards, headers, toolbars
    "bg_input": (13, 17, 23),        # #0d1117  combo / input / slider track
    "bg_hover": (33, 38, 45),        # #21262d
    "bg_active": (48, 54, 61),       # #30363d
    "border": (48, 54, 61),          # #30363d  1 px hairlines only
    "border_strong": (61, 68, 77),   # #3d444d  focus / selected frame
    "text": (230, 237, 243),         # #e6edf3  titles, values
    "text_dim": (139, 148, 158),     # #8b949e  secondary labels, keys
    "text_muted": (110, 118, 129),   # #6e7681  hints, disabled
    # The audit allows exactly four semantic colours.  ``accent`` is the info
    # blue: the primary action is blue-on-white, never a second status hue.
    "accent": (88, 166, 255),        # #58a6ff  primary action / selection
    "accent_hover": (121, 192, 255),  # #79c0ff
    "accent_active": (165, 214, 255),  # #a5d6ff
    "accent_soft": (31, 111, 235),   # #1f6feb  filled row behind a selected tab
    "ok": (63, 185, 80),             # #3fb950  passed
    "warn": (210, 153, 34),          # #d29922  warning
    "error": (248, 81, 73),          # #f85149  blocked
    "info": (88, 166, 255),          # #58a6ff  information
    "select": (88, 166, 255),        # selection brackets share the info blue
    "scene_bg": (13, 17, 23),        # rendered viewport background
    # LineSet colours are linear: 30/255 still tone-mapped to a light grey on
    # screen.  These values land near #222222 / #303642 after the renderer's
    # gamma, so the grid stops competing with the robot.
    "grid": (10, 11, 14),
    "grid_axis": (22, 25, 31),
}

#: White on the primary fill.  Kept out of ``PALETTE`` because it is a text
#: colour, not a surface, and the palette contract is about roles.
PRIMARY_TEXT = (255, 255, 255)

#: The audit's spacing grid.  Every gap in the shell is a multiple of 8, so a
#: card never floats a pixel off its neighbours: 8 between cards, 12 inside
#: one, 16 between panel regions.
SPACING: Dict[str, int] = {
    "unit": 8,
    "card_pad": 12,
    "card_gap": 8,
    "panel_pad": 16,
}

#: Corner radii.  Cards and buttons share 6; only text inputs stay tighter so
#: a field still reads as "type here" rather than as a pill.
RADIUS: Dict[str, int] = {
    "card": 6,
    "button": 6,
    "input": 4,
}

#: The audit states px at a 13 px base; this app runs a 26 px UI font, so the
#: sizes live in :data:`FONT_TIERS` as ratios instead.  This table documents
#: the mapping so nobody adds a second hard-coded size later.
TYPE_ROLE_TO_TIER: Dict[str, str] = {
    "panel_title": "display",   # 14 px / 600
    "group_title": "caption",   # 12 px / 600, grey
    "body": "body",             # 13 px
    "value": "mono",            # 14 px / 600, tabular
}

#: Five-step workflow, shown as a step bar above the right panel.  The panel
#: below it switches content with the step, so the operator only ever sees
#: "what I am doing now" and "what came out of it".
STEPS: Tuple[Tuple[str, str, str], ...] = (
    ("import", "① 导入", "导入 STL / STEP / IGES 工件（Ctrl+O）"),
    ("calibrate", "② 校准", "扫描仪校准与摆放"),
    ("capture", "③ 取图", "取图工作台：来源 → 定位 → 预览 → 捕获（F6）"),
    ("plan", "④ 规划", "按当前参数规划（F5）"),
    ("export", "⑤ 仿真导出", "仿真校验与结果导出"),
)

#: Two-character name per step, for the chip that is *active*.  Measured at the
#: 26 px UI font: "① 导入" is 86 px of glyphs, so five named chips need ~540 px
#: while the control panel is 450 px wide (300 CSS px at 150 % scaling).  The
#: bar therefore prints numerals for the four steps you are not on and the name
#: only for the one you are -- full name plus hint stays in ``step_caption``.
STEP_SHORT_LABELS: Dict[str, str] = {
    "import": "① 导入",
    "calibrate": "② 校准",
    "capture": "③ 取图",
    "plan": "④ 规划",
    "export": "⑤ 仿真",
}

#: Compact status strip under the task panel: ``(id, glyph, label)``.  The
#: number lives in a neighbouring widget and is written every frame.  ``glyph``
#: is kept for a future icon column; the strip prints label + value only, since
#: four glyph/label/value triples measured 479 px against a 401 px panel.
STATUS_STRIP: Tuple[Tuple[str, str, str], ...] = (
    ("calib", "◎", "校准"),
    ("coverage", "■", "覆盖率"),
    ("occlusion", "×", "遮挡"),
    ("stations", "◆", "站点"),
)

#: Export gate as a checklist, in the order an operator fixes it.  ``target``
#: is the step id a failed row jumps to.
GATE_ITEMS: Tuple[Tuple[str, str, str], ...] = (
    ("part", "工件已导入", "import"),
    ("calib", "扫描仪已校准", "calibrate"),
    ("coverage", "覆盖率达标", "plan"),
    ("occlusion", "遮挡判定通过", "plan"),
    ("collision", "轨迹无碰撞", "plan"),
)

#: The fix a failed gate row offers inline: ``(label, command)``.  The audit's
#: rule is that a red row without a next move is just blame -- every failure
#: carries the shortest path to clearing it.  ``command`` is queued, like every
#: other button, so no callback ever reads DPG state.
GATE_ACTIONS: Dict[str, Tuple[str, str]] = {
    "part": ("去导入 →", "step:import"),
    "calib": ("去校准 →", "step:calibrate"),
    "coverage": ("重新规划", "replan"),
    "occlusion": ("查看遮挡点", "occlusion_view"),
    "collision": ("重新规划", "replan"),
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


def app_version() -> str:
    """Package version for the status bar, without importing the CLI package.

    ``inspect_studio`` imports ``sim`` when it runs, so a module-level import
    here would be circular.  The fallback keeps the label honest on a bare
    checkout that never installed the wheel.
    """
    try:  # pragma: no cover - depends on install state
        from inspect_studio import __version__ as version

        return f"v{version}"
    except Exception:
        return "v0.1.0"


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

#: Right-panel chrome introduced by the 2026-12-07 audit: the five-step bar,
#: the compact status strip and the collapsed diagnostics drawer.  These are
#: subtracted from the panel height before the task area gets its share, so a
#: long form scrolls instead of pushing the pinned action out of reach.
#: Measured on a live 3840x2160 client (INSPECT_STUDIO_PROBE=1): the step bar
#: is buttons (24) *plus* the caption row, the strip is two rows of 26 plus
#: spacing.  Guessing 34/60 pushed the pinned action 40 px out of the panel.
#: The step bar is one row of chips; the step's own sentence is a tooltip on
#: the chip and on the card header below it.  The caption row that used to sit
#: under the chips repeated what the active chip already said and cost 36 px of
#: a panel that is only ~490 px tall on a 1080p client with a preview dock.
STEP_BAR_H = 34
#: One row of four ``glyph + label + value`` pairs at the caption tier.
STATUS_STRIP_H = 30
DIAG_TOGGLE_H = 32
DIAG_BODY_H = 280
#: Always-visible teach pendant (joint sliders).  One header row plus one row
#: per movable axis.  It sits above the status strip *outside* the scrolling
#: task area: reaching a joint used to take "open the drawer, expand the URDF
#: section", which is three clicks away from the thing an operator touches most
#: while positioning the arm.
#: Row height is *measured*, not guessed: consecutive ``kin_joint_row_*`` tops
#: sat 43 px apart while the row was a full-height slider, and budgeting 24/26
#: clipped the last three axes of a six-axis arm.  The rows are now 22 px tall
#: (a slider, not a bar) so the six-axis pendant claims 190 px instead of 302.
JOINT_DOCK_HEADER_H = 26
#: 36 px slider + the 7 px item gap.  DearPyGui fixes a slider's grab height,
#: so a row cannot be made thinner by asking for ``height``; the budget has to
#: state what the widget tree actually measures.
JOINT_DOCK_ROW_H = 43
JOINT_DOCK_PAD_H = 8
#: Share of the *free* panel height the pendant may claim before it scrolls
#: instead of growing.  On a 1366x768 client six rows plus the rest of the
#: chrome would otherwise push the pinned action bar past the panel edge.
JOINT_DOCK_MAX_SHARE = 0.40
#: Primary-action bar pinned under the right panel's scroll area.
ACTION_BAR_H = 86
#: A single card header: caption (left), help glyph, state chip (right).
CARD_HEAD_H = 26
#: Below this the task area is one visible row; the pendant gives up its share
#: first so the pinned action never leaves the panel.
MIN_TASK_SCROLL_H = 132
#: Tab strip + per-feed control row + HUD line inside the bottom dock.
DOCK_TAB_CHROME_H = 104


def joint_dock_height(
    dof: int, open_it: bool = True, available_h: Optional[int] = None
) -> int:
    """Height the always-visible teach pendant claims in the right panel.

    The caller subtracts exactly this from the scrolling task area, so opening
    or collapsing the pendant never pushes the pinned primary action out of the
    panel -- the failure mode the 2026-12-07 audit called out for the
    diagnostics drawer, and the reason this is a function of the axis count
    instead of a constant.

    ``available_h`` (the panel's body height) caps the pendant at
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


def panel_budget(
    body_h: int,
    dof: int,
    *,
    joint_open: bool = True,
    diag_open: bool = False,
    chrome: int = 0,
) -> Tuple[int, int]:
    """Splits the right panel's height into ``(pendant, task_area)``.

    One function owns the arithmetic because three call sites used to compute
    it separately -- the initial build, the geometry re-flow and the two
    toggles -- and any disagreement is what lets a 490 px panel lay out 700 px
    of children: the card's scroll area lands *under* the pendant and the
    operation "drag a joint" also drags the planning form.

    The two returned heights are guaranteed to sum to the space left after
    every fixed row, so nothing can overlap by construction.  Order of
    sacrifice when the client is short:

    1. the pendant shrinks to its share of the free height,
    2. the task area is never allowed under :data:`MIN_TASK_SCROLL_H`,
    3. the pendant gives back whatever that floor still needs.

    ``chrome`` is the caller's own padding budget (window + item spacing),
    which this module cannot know.
    """
    fixed = (
        STEP_BAR_H
        + STATUS_STRIP_H
        + DIAG_TOGGLE_H
        + ACTION_BAR_H
        + max(0, int(chrome))
        + (DIAG_BODY_H if diag_open else 0)
    )
    space = max(0, int(body_h) - fixed)
    if space <= MIN_TASK_SCROLL_H:
        return 0, space
    pendant = joint_dock_height(dof, joint_open, available_h=space)
    task = space - pendant
    if task < MIN_TASK_SCROLL_H:
        pendant = max(0, space - MIN_TASK_SCROLL_H)
        task = space - pendant
    return pendant, task


def rail_commands() -> List[str]:
    """Command ids of the tool rail, in display order."""
    return [entry[3] for entry in TOOL_RAIL]

def face_glyphs() -> Sequence[Tuple[str, str]]:
    """``(face, glyph)`` pairs, for drawing the cube without the presets."""
    return [(face, glyph) for face, glyph, _preset in CUBE_FACES]
