# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure layout geometry for the InspectStudio workspace (no GUI imports).

The workspace used to hard-code a 3200x1200 viewport with 830/330/540 child
windows and absolute preview origins. On a 2560x1440 desktop at 150% scaling
that put the control panel and the status bar outside the visible client area,
and the four sensor preview windows were parked at fixed coordinates that only
made sense for the original author's monitor -- DearPyGui draws every window
inside the single OS window, so anything past the viewport edge is simply
invisible.

Everything here is a pure function of the live client size, the display size
and the number of open previews. Three placements are supported, chosen from
what actually fits:

``bottom``
    The previews form a strip under the workspace. Preferred on wide displays:
    it keeps the 3D canvas wide (a robot cell reads badly in a portrait view)
    and every feed stays visible without covering the controls.
``right``
    A 2x2 wall to the right of the workspace. Used when the display is not wide
    enough for a strip but can still spare a column.
``float``
    The previews overlay the workspace's right edge, clamped on screen. Last
    resort for narrow displays; the operator can close them.

Sizes are in DearPyGui client units, i.e. the same space as
``dpg.get_viewport_client_width()`` and ``dpg.get_mouse_pos()``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "PREVIEW_WINDOW",
    "PREVIEW_ORDER",
    "STATUS_HEIGHT",
    "MIN_SCENE_W",
    "MIN_TREE_W",
    "MIN_PANEL_W",
    "MIN_SIDE_W",
    "COMPACT_MIN_W",
    "NARROW_MIN_W",
    "MENU_BAR_HEIGHT",
    "StudioGeometry",
    "Arrangement",
    "ViewportPlan",
    "arrange_workspace",
    "compute_geometry",
    "layout_mode_for",
    "desktop_size",
    "fit_uv",
    "preview_grid",
    "wall_size",
    "strip_size",
    "plan_viewport",
    "DOCK_MIN_PREVIEW_W",
    "DOCK_MAX_PREVIEW_W",
    "DOCK_CHROME_H",
    "PREVIEW_ASPECT",
    "multiview_dock_geometry",
    "TOOL_RAIL_W",
    "TOP_CHROME_H",
    "STATUS_BAR_H",
    "chrome_budget",
    "WINDOW_PAD_X",
    "WINDOW_PAD_Y",
    "ITEM_SPACING_Y",
    "docked_preview_width",
    "docked_preview_geometry",
    "SPLITTER_W",
    "SPLITTER_H",
    "apply_split_overrides",
    "clamp_dock_height",
]

#: Sensor preview window size (a 640x400 image plus title/controls chrome).
PREVIEW_WINDOW: Tuple[int, int] = (500, 404)
#: Wall/strip order. Mirrors ``studio_state.VIEW_NAMES``; kept as a literal so
#: this module stays importable without the GUI package.
PREVIEW_ORDER: Tuple[str, ...] = (
    "tracker_left",
    "tracker_right",
    "scanner_camera",
    "scanner_pointcloud",
)

WINDOW_PAD = 12          # legacy horizontal pad estimate (see WINDOW_PAD_X)
GAP = 10                 # dpg.mvStyleVar_ItemSpacing.x
#: Width/height of the draggable separators between the columns and above the
#: preview dock. Each horizontal separator consumes its own width *plus the two
#: item-spacing gaps DPG inserts around it* (see ``compute_geometry``).
SPLITTER_W = 6
SPLITTER_H = 6
#: Live theme paddings, in DPG client units.  They are part of the vertical
#: budget: a child window insets its content by ``2 * WINDOW_PAD_Y`` and two
#: stacked items are separated by ``ITEM_SPACING_Y``.  Ignoring them is what
#: pushed the status bar off the bottom edge on a large client.
WINDOW_PAD_X = 10
WINDOW_PAD_Y = 8
ITEM_SPACING_Y = 7
#: Gaps between the three vertical bands (chrome | body | dock | status bar).
STACK_GAPS = 3
MENU_ALLOWANCE = 40      # viewport menu bar + slack above the workspace
#: Fallback height of the viewport menu bar when the live height is unknown.
#: DearPyGui draws every window inside one OS window, so a workspace placed at
#: y=0 has its first row *covered* by the menu bar -- the caller must offset the
#: workspace down by this band (see :func:`arrange_workspace`'s ``reserve_top``).
MENU_BAR_HEIGHT = 34
#: Fixed rows inside the workspace window, above the scrolling body: the icon
#: toolbar, the numbered workflow band (01–05 process rail + readiness lamps,
#: ~34 px) and the two-line plan banner.  They are chrome, not content, so the
#: body height is reduced by them before any column is sized.  The live
#: workspace measures the real offset instead of trusting this constant --
#: it is only the fallback before the first layout.
TOP_CHROME_H = 142
#: The single status bar at the very bottom (was a two-line block).  Tall
#: enough for one 26 px line plus the theme's vertical window padding; at 34 px
#: the row did not fit and DearPyGui clipped it to zero height.
STATUS_BAR_H = 44
#: Legacy alias kept because callers outside this module still subtract it.
STATUS_HEIGHT = 96       # two status lines at the 26 px UI font
#: Renderer aspect (1440x900). The canvas keeps it by cropping, never by
#: stretching -- a square workpiece must look square in a metrology tool.
SCENE_ASPECT = 1440.0 / 900.0
#: Fallback in-panel chrome above the 3D image.  The caption hint row, the
#: ASCII telemetry row (TCP / station / fidelity) and the window paddings are
#: the only things that still take flow space: the transport capsule floats
#: (absolute ``pos``) and the capture-back button is hidden on the normal
#: page.  The live workspace measures this instead of trusting the constant --
#: the old 152 reserved two button rows that no longer exist and left a ~90 px
#: dead band under the render.  Pure-math callers keep the constant, which is
#: close to the measured value on a stock font.
SCENE_CHROME_H = 96

#: Left tool rail.  A fixed narrow strip of glyph buttons that never grows with
#: the window: it is the primary interaction surface (select / gizmo / views),
#: and a rail that scales with the client would read as a second side panel.
TOOL_RAIL_W = 48

MIN_SCENE_W = 500
MIN_TREE_W = 260
MIN_PANEL_W = 300
MIN_BODY_H = 460
MIN_WINDOW_W = (
    TOOL_RAIL_W + MIN_SCENE_W + MIN_TREE_W + MIN_PANEL_W + 2 * WINDOW_PAD + 3 * GAP
)
#: Client-inner width at which the third column appears.  Kept at the historical
#: breakpoint (1302 + padding) so shrinking the side columns does not silently
#: promote a 1280 laptop to the three-column layout.
WIDE_MIN_INNER = 1302 + WINDOW_PAD

#: Width at which the scene tree stops fitting next to the canvas + controls.
#: Below this the tree collapses and the operator gets canvas + controls.
COMPACT_MIN_W = (
    TOOL_RAIL_W + MIN_SCENE_W + MIN_PANEL_W + 2 * WINDOW_PAD + 2 * GAP
)
#: Below this even the control panel does not fit; rail + 3D canvas stay.
NARROW_MIN_W = TOOL_RAIL_W + MIN_SCENE_W + 2 * WINDOW_PAD + GAP
#: A side panel forced open by the narrow-screen toggle never shrinks past
#: this, otherwise its rows become unreadable.
MIN_SIDE_W = 260

TREE_RATIO = 0.16
PANEL_RATIO = 0.25
MAX_TREE_W = 280
#: Widest the property panel grows.  It used to stop at 320 px "because the
#: rows were a fixed width"; that is no longer true -- every row re-fits to the
#: live column (see ``_sync_panel_widths``) -- and 320 px was too narrow to hold
#: a two-row page selector, a label + field pair and the pinned pendant header
#: without clipping.  440 px gives forms room to breathe while the 3D canvas
#: still absorbs everything else.
MAX_PANEL_W = 440
#: Smallest workspace that still shows a usable 3D view next to a side wall.
MIN_DOCKED_APP_W = 1180
#: Gap kept between a floating preview and the viewport edge.
SCREEN_MARGIN = 8

# ---------------------------------------------------------------------------
# Docked preview strip (inside the main workspace window)
# ---------------------------------------------------------------------------
# Floating preview windows used to be re-z-ordered behind ``studio_main`` the
# moment the operator clicked the 3D canvas: the previews vanished even though
# DPG still reported them visible. Docking them as child windows of the main
# workspace removes the z-order dependency entirely -- a child can never be
# hidden behind its own parent.
#: Smallest preview that still shows a readable image and controls.
DOCK_MIN_PREVIEW_W = 170
#: A single preview must not grow to a 2000 px wall when the other three are
#: closed: the dock keeps its normal thumb size and leaves the rest empty.
DOCK_MAX_PREVIEW_W = 520
#: Source title row + mode row + HUD text + padding around the image.
#: A docked child window has no title bar, so the source name is drawn as a
#: text row inside the cell and needs its own vertical allowance.
DOCK_CHROME_H = 98
#: Native preview texture aspect (``camera_sim`` renders 640x400).
PREVIEW_ASPECT = 640.0 / 400.0


def _clamp(value: float, low: float, high: float) -> int:
    return int(max(low, min(high, value)))


# ---------------------------------------------------------------------------
# Geometry of one workspace client area
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StudioGeometry:
    """Column split and 3D canvas size for one client area."""

    window_w: int
    window_h: int
    body_h: int
    scene_w: int
    tree_w: int
    panel_w: int
    image_w: int
    image_h: int
    #: Fixed width of the left tool rail (0 when the layout has no rail).
    rail_w: int = TOOL_RAIL_W
    preview_size: Tuple[int, int] = PREVIEW_WINDOW
    #: Texture sub-rectangle ``(u0, v0, u1, v1)`` for the 3D image.
    uv: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    #: ``wide`` keeps all three columns, ``compact`` drops the scene tree,
    #: ``narrow`` keeps the 3D canvas alone.  The caller hides the columns whose
    #: width is zero instead of squeezing them past the client edge.
    layout_mode: str = "wide"
    #: Whether each side column is part of this layout.  A zero width already
    #: says so; these flags let the widget layer call ``show=False`` explicitly.
    tree_visible: bool = True
    panel_visible: bool = True
    #: How much a draggable separator consumed in this geometry (0 when the
    #: caller is a pure-math test that does not build the splitters).
    splitter_w: int = 0
    #: In-panel chrome above the image (hint row + paddings).  Kept so
    #: :func:`apply_split_overrides` can recompute ``image_h`` with the same
    #: number the live workspace measured.
    scene_chrome_h: int = SCENE_CHROME_H

    def scene_rect(self) -> Tuple[float, float, float, float]:
        """Interactive 3D area ``(left, top, width, height)``.

        The rail (and, when shown, the tree) sits to the left of the canvas, so
        the horizontal origin walks past both columns.  The button rows live at
        the bottom of the panel and are excluded so a drag that starts on a
        button never orbits the camera.
        """
        left = WINDOW_PAD + self.rail_w + GAP
        if self.tree_visible and self.tree_w > 0:
            # tree -> splitter -> scene: with a real separator, DPG also puts
            # an item-spacing gap on either side of it. Geometry-only callers
            # pass ``splitter_w=0`` and keep the historical two-column gap.
            left += self.tree_w + GAP
            if self.splitter_w > 0:
                left += self.splitter_w + GAP
        return (
            float(left),
            float(WINDOW_PAD),
            float(self.scene_w),
            # Match the visible image: the old fixed -96 reserved two button
            # rows that are no longer in flow, so the pickable band stopped
            # short of the rendered pixels.
            float(max(120, self.image_h)),
        )


def layout_mode_for(window_w: int) -> str:
    """Chooses the column set for a client width.

    The breakpoints exist because the old code *grew* a narrow client to
    ``MIN_WINDOW_W`` and painted the overflow off-screen.  A layout function
    must never return a window wider than the client it was handed: on a
    1024-wide display the operator would lose the control panel and the status
    bar with no way to scroll them back.
    """
    width = max(1, int(window_w))
    if width >= max(MIN_WINDOW_W + WINDOW_PAD, WIDE_MIN_INNER):
        return "wide"
    if width >= COMPACT_MIN_W:
        return "compact"
    return "narrow"


def chrome_budget(
    top_h: int = TOP_CHROME_H,
    status_h: int = STATUS_BAR_H,
    include_menu: bool = True,
    gaps: int = STACK_GAPS,
) -> int:
    """Vertical space the body may *not* use, in DPG client units.

    Sums the rows that are always painted around the body: the viewport menu
    band (only when ``window_h`` is a viewport height rather than the workspace
    window height), the top chrome (toolbar + plan banner), the status bar, the
    theme's window padding and the inter-band gaps.

    The caller that owns the live widget tree should pass a *measured* ``top_h``
    (see ``_StudioWorkspace._measure_top_chrome``) because the banner grows and
    shrinks with the font size and with how many lines the message wraps to.  A
    fixed guess is what silently pushed the status bar past the bottom edge.
    """
    return (
        (MENU_ALLOWANCE if include_menu else 0)
        + max(1, int(top_h))
        + max(1, int(status_h))
        + 2 * WINDOW_PAD_Y
        + max(0, int(gaps)) * ITEM_SPACING_Y
    )


def compute_geometry(
    window_w: int,
    window_h: int,
    preview_size: Tuple[int, int] = PREVIEW_WINDOW,
    preview_dock_h: int = 0,
    side: str = "auto",
    chrome_h: Optional[int] = None,
    splitter_w: int = 0,
    scene_chrome_h: Optional[int] = None,
) -> StudioGeometry:
    """Column split and 3D canvas size for one client area.

    ``window_w``/``window_h`` are hard upper bounds: the returned window never
    exceeds them.  Narrow clients collapse side columns instead of being grown
    past the screen; the caller hides whatever comes back with zero width.

    ``preview_dock_h`` is the height of the preview strip docked *inside* the
    workspace. It is subtracted from the body so the 3D canvas never grows
    over the strip; the default zero keeps every existing caller unchanged.

    ``side`` forces one side column on narrow layouts (``"tree"``,
    ``"panel"``, ``"scene"``).  ``"auto"`` keeps the default set for the width.
    It is ignored on wide layouts, which always show both columns.

    ``chrome_h`` is the total non-body vertical budget (see
    :func:`chrome_budget`).  ``None`` keeps the historical fixed estimate so
    pure-math callers stay stable; the live workspace passes the measured
    value, which is the only way the status bar can be guaranteed to fit.

    ``splitter_w`` is the width of each draggable column separator.  DPG puts
    an item-spacing gap on both sides of a separator, so every visible side
    column costs ``splitter_w + GAP`` extra client units.  The default zero
    keeps every existing geometry caller unchanged.
    """
    preview_dock_h = max(0, int(preview_dock_h))
    window_w = max(1, int(window_w))
    window_h = max(1, int(window_h))
    if chrome_h is None:
        # Historical estimate: menu band + top chrome + status bar, without the
        # theme paddings.  Kept as the default so tests and geometry-only
        # callers do not shift with a theme tweak.
        chrome = MENU_ALLOWANCE + TOP_CHROME_H + STATUS_BAR_H
    else:
        chrome = max(1, int(chrome_h))
    inner_w = max(1, window_w - 2 * WINDOW_PAD)
    body_h = max(1, window_h - chrome - preview_dock_h)

    # The rail is the leftmost column and is always present; one gap separates
    # it from whatever comes next.
    rail_w = min(TOOL_RAIL_W, inner_w)

    mode = layout_mode_for(inner_w)
    requested = str(side or "auto")
    if mode == "wide":
        show_tree = True
        show_panel = True
    elif mode == "compact":
        # Canvas + controls by default; the tree is reachable through the
        # narrow-screen toggle instead of stealing width from the 3D view.
        show_tree = requested == "tree"
        show_panel = requested not in ("tree", "scene")
    else:
        show_tree = requested == "tree"
        show_panel = requested == "panel"

    # Each visible side column owns one separator.  The separator's own width
    # is not enough: DPG inserts an item-spacing gap on both of its sides, so
    # the column budget loses ``splitter_w + GAP`` per separator.
    n_splitters = int(show_tree) + int(show_panel)
    separator_cost = n_splitters * (max(0, int(splitter_w)) + GAP)
    usable_w = max(1, inner_w - rail_w - GAP - separator_cost)

    tree_w = 0
    panel_w = 0
    if show_tree and show_panel:
        tree_w = max(1, min(_clamp(usable_w * TREE_RATIO, MIN_TREE_W, MAX_TREE_W),
                            max(1, usable_w - MIN_SCENE_W - MIN_PANEL_W - 2 * GAP)))
        panel_w = max(1, min(_clamp(usable_w * PANEL_RATIO, MIN_PANEL_W, MAX_PANEL_W),
                             max(1, usable_w - tree_w - MIN_SCENE_W - 2 * GAP)))
        scene_w = usable_w - tree_w - panel_w - 2 * GAP
        if scene_w < MIN_SCENE_W:
            # Last resort on a wide-but-not-wide-enough client: take the
            # deficit from the tree first, then from the panel, never by
            # growing the window.
            deficit = MIN_SCENE_W - scene_w
            trim = min(deficit, max(0, tree_w - MIN_SIDE_W))
            tree_w -= trim
            deficit -= trim
            if deficit > 0:
                panel_w -= min(deficit, max(0, panel_w - MIN_SIDE_W))
            scene_w = usable_w - tree_w - panel_w - 2 * GAP
    elif show_tree:
        tree_w = _clamp(usable_w * TREE_RATIO, MIN_SIDE_W, MAX_TREE_W)
        tree_w = max(1, min(tree_w, usable_w - GAP))
        scene_w = usable_w - tree_w - GAP
    elif show_panel:
        panel_w = _clamp(usable_w * PANEL_RATIO, MIN_PANEL_W, MAX_PANEL_W)
        panel_w = max(1, min(panel_w, usable_w - GAP))
        scene_w = usable_w - panel_w - GAP
    else:
        scene_w = usable_w
    scene_w = max(1, scene_w)

    # The 3D canvas fills its panel; the render keeps its own aspect and the
    # surplus axis is cropped (see :func:`fit_uv`), so there is no dead band
    # under the image and no stretched geometry.  No fixed floor here: a floor
    # larger than the client is exactly the overflow this function must not
    # create.
    image_w = max(1, scene_w - 20)
    scene_chrome = (
        SCENE_CHROME_H if scene_chrome_h is None else max(0, int(scene_chrome_h))
    )
    image_h = max(1, body_h - scene_chrome)

    return StudioGeometry(
        window_w=window_w,
        window_h=window_h,
        body_h=body_h,
        scene_w=scene_w,
        tree_w=tree_w,
        panel_w=panel_w,
        image_w=image_w,
        image_h=image_h,
        rail_w=rail_w,
        preview_size=preview_size,
        scene_chrome_h=scene_chrome,
        uv=fit_uv(image_w, image_h),
        layout_mode=mode,
        tree_visible=bool(show_tree),
        panel_visible=bool(show_panel),
        splitter_w=max(0, int(splitter_w)),
    )


def apply_split_overrides(
    geo: StudioGeometry,
    overrides: Optional[Mapping[str, int]] = None,
) -> StudioGeometry:
    """Rebalances visible columns after a user drags a separator.

    The overrides are *desired* pixel widths; they are clamped against the
    live client, so a width dragged on a large monitor simply shrinks when the
    window gets smaller instead of pushing the control panel off-screen.
    The 3D canvas always absorbs the remainder and is never squeezed below its
    minimum while the client can still afford one.
    """
    if not overrides:
        return geo
    sides = [name for name in ("tree", "panel")
             if (name == "tree" and geo.tree_visible and geo.tree_w > 0)
             or (name == "panel" and geo.panel_visible and geo.panel_w > 0)]
    if not sides:
        return geo

    inner_w = max(1, geo.window_w - 2 * WINDOW_PAD)
    n_splitters = len(sides)
    usable_w = max(
        1,
        inner_w - geo.rail_w - GAP
        - n_splitters * (max(0, int(geo.splitter_w)) + GAP),
    )
    available = max(1, usable_w - GAP * n_splitters)
    min_scene = min(MIN_SCENE_W, max(1, available))
    side_budget = max(0, available - min_scene)
    if side_budget <= 0:
        return geo

    minimums = {
        "tree": MIN_SIDE_W,
        "panel": MIN_TREE_W if "tree" in sides else MIN_SIDE_W,
    }
    if "panel" in sides and "tree" in sides:
        minimums["panel"] = MIN_PANEL_W
    mins = {name: min(minimums[name], side_budget) for name in sides}
    if sum(mins.values()) > side_budget:
        # A client too small for both minimums: scale them down proportionally
        # rather than exceeding the hard upper bound.
        factor = side_budget / float(sum(mins.values()))
        mins = {name: max(1, int(value * factor)) for name, value in mins.items()}

    current = {"tree": geo.tree_w, "panel": geo.panel_w}
    widths: Dict[str, int] = {}
    for name in sides:
        desired = current[name]
        if name in overrides:
            try:
                desired = int(overrides[name])
            except (TypeError, ValueError):
                desired = current[name]
        others = sum(mins[other] for other in sides if other != name)
        high = max(mins[name], side_budget - others)
        widths[name] = int(max(mins[name], min(high, desired)))

    scene = available - sum(widths.values())
    if scene < min_scene:
        deficit = min_scene - scene
        for name in reversed(sides):
            take = min(deficit, max(0, widths[name] - mins[name]))
            widths[name] -= take
            deficit -= take
            if deficit <= 0:
                break
        scene = available - sum(widths.values())

    image_w = max(1, scene - 20)
    image_h = max(1, geo.body_h - int(getattr(geo, "scene_chrome_h", SCENE_CHROME_H)))
    return replace(
        geo,
        tree_w=widths.get("tree", 0),
        panel_w=widths.get("panel", 0),
        scene_w=max(1, scene),
        image_w=image_w,
        image_h=image_h,
        uv=fit_uv(image_w, image_h),
    )


def clamp_dock_height(value: int, max_h: int, min_h: int = 120) -> int:
    """Keeps a user-dragged preview dock inside the client's vertical budget."""
    low = max(0, int(min_h))
    high = int(max_h)
    if high < low:
        return 0  # the client cannot afford a readable dock at all
    return int(max(low, min(high, int(value))))


def fit_uv(
    box_w: int, box_h: int, source_aspect: float = SCENE_ASPECT
) -> Tuple[float, float, float, float]:
    """Centred texture sub-rectangle that covers a box without distortion."""
    if box_w <= 0 or box_h <= 0:
        return (0.0, 0.0, 1.0, 1.0)
    box_aspect = float(box_w) / float(box_h)
    if box_aspect > source_aspect:      # box wider -> crop top/bottom
        margin = (1.0 - source_aspect / box_aspect) / 2.0
        return (0.0, margin, 1.0, 1.0 - margin)
    if box_aspect < source_aspect:      # box taller -> crop left/right
        margin = (1.0 - box_aspect / source_aspect) / 2.0
        return (margin, 0.0, 1.0 - margin, 1.0)
    return (0.0, 0.0, 1.0, 1.0)


# ---------------------------------------------------------------------------
# Display + preview placement
# ---------------------------------------------------------------------------
def desktop_size(fallback: Tuple[int, int] = (1920, 1080)) -> Tuple[int, int]:
    """Display size used to size the viewport request.

    ``create_viewport`` takes OS logical units, which is exactly what
    ``GetSystemMetrics`` returns for this process. Any failure falls back to a
    conservative 1920x1080 instead of raising.
    """
    try:
        import ctypes

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        width = int(user32.GetSystemMetrics(0))
        height = int(user32.GetSystemMetrics(1))
        if width >= 800 and height >= 600:
            return width, height
    except Exception:  # pragma: no cover - non-Windows / locked-down host
        pass
    return fallback


def strip_size(count: int, preview_size: Tuple[int, int] = PREVIEW_WINDOW) -> Tuple[int, int]:
    """Footprint of a single-row preview strip."""
    if count <= 0:
        return (0, 0)
    width = count * preview_size[0] + (count + 1) * GAP
    height = preview_size[1] + 2 * GAP
    return (width, height)


def wall_size(
    count: int,
    preview_size: Tuple[int, int] = PREVIEW_WINDOW,
    columns: int = 2,
) -> Tuple[int, int]:
    """Footprint of the 2-column preview wall."""
    if count <= 0:
        return (0, 0)
    rows = (int(count) + columns - 1) // columns
    width = columns * preview_size[0] + (columns + 1) * GAP
    height = rows * preview_size[1] + (rows + 1) * GAP
    return (width, height)


def preview_grid(
    names: Sequence[str],
    origin: Tuple[float, float],
    preview_size: Tuple[int, int] = PREVIEW_WINDOW,
    columns: int = 2,
) -> Dict[str, Tuple[float, float]]:
    """Positions for ``names`` in reading order, starting at ``origin``."""
    positions: Dict[str, Tuple[float, float]] = {}
    for index, name in enumerate(names):
        row, column = divmod(index, columns)
        positions[name] = (
            float(origin[0]) + column * (preview_size[0] + GAP),
            float(origin[1]) + row * (preview_size[1] + GAP),
        )
    return positions


def preview_row(
    names: Sequence[str],
    origin: Tuple[float, float],
    preview_size: Tuple[int, int] = PREVIEW_WINDOW,
) -> Dict[str, Tuple[float, float]]:
    """Positions for ``names`` in one horizontal row."""
    return {
        name: (
            float(origin[0]) + index * (preview_size[0] + GAP),
            float(origin[1]),
        )
        for index, name in enumerate(names)
    }


def docked_preview_width(
    available_w: int,
    count: int,
    gap: int = GAP,
) -> int:
    """Width of one preview in the in-workspace dock.

    All open previews share one row and split the available width evenly. The
    floor keeps the mode combo and buttons usable on a small laptop; the dock
    then scrolls horizontally instead of collapsing the thumbnails to nothing.
    """
    count = max(1, int(count))
    usable = int(available_w) - gap * (count + 1)
    even = max(DOCK_MIN_PREVIEW_W, usable // count)
    return min(DOCK_MAX_PREVIEW_W, even)


def multiview_dock_geometry(
    available_w: int,
    count: int,
    *,
    max_h: int = 380,
    header_h: int = 44,
    panel_chrome_h: int = 130,
    gap: int = GAP,
) -> Tuple[int, int, int, int]:
    """``(panel_w, image_w, image_h, dock_h)`` for ``count`` feeds side by side.

    The dock keeps the one-feed-at-a-time height budget (:data:`PREVIEW_ASPECT`
    picture + chrome) while every selected feed gets an equal column, so a
    checkable combination of one to four feeds never makes the strip taller and
    never squeezes the 3D canvas.  Each column keeps the native 640x400 aspect;
    when the column is narrower than the height budget allows, the picture
    simply shrinks (and is centred by the caller).
    """
    count = int(count)
    if count <= 0:
        return 0, 0, 0, 0
    available_w = max(120, int(available_w))
    panel_w = max(120, (available_w - int(gap) * (count - 1)) // count)
    budget_h = max(60, int(max_h) - int(header_h) - int(panel_chrome_h))
    inner_w = max(80, panel_w - 2 * WINDOW_PAD)
    image_w = max(80, min(inner_w, int(round(budget_h * PREVIEW_ASPECT))))
    image_h = max(60, int(round(image_w / PREVIEW_ASPECT)))
    dock_h = image_h + int(header_h) + int(panel_chrome_h)
    return panel_w, image_w, image_h, dock_h


def docked_preview_geometry(
    available_w: int,
    count: int,
    gap: int = GAP,
) -> Tuple[int, int, int]:
    """``(cell_width, image_height, dock_height)`` for the preview dock.

    The image keeps the native 640x400 aspect so a square workpiece stays
    square; ``dock_height`` is what :func:`compute_geometry` must reserve.
    """
    if int(count) <= 0:
        return 0, 0, 0
    width = docked_preview_width(available_w, count, gap)
    image_w = max(80, width - 2 * WINDOW_PAD)
    image_h = max(60, int(round(image_w / PREVIEW_ASPECT)))
    return width, image_h, image_h + DOCK_CHROME_H


def fit_preview_on_screen(
    position: Tuple[float, float],
    preview_size: Tuple[int, int],
    screen: Tuple[int, int],
) -> Tuple[float, float]:
    """Clamps a preview origin so the window stays fully on screen."""
    max_x = max(0.0, float(screen[0] - preview_size[0]))
    max_y = max(0.0, float(screen[1] - preview_size[1]))
    return (
        float(min(max(0.0, position[0]), max_x)),
        float(min(max(0.0, position[1]), max_y)),
    )


@dataclass(frozen=True)
class Arrangement:
    """Workspace size and preview origins for one client area."""

    mode: str          # "none" | "bottom" | "right" | "float"
    app_w: int
    app_h: int
    previews: Dict[str, Tuple[float, float]]
    #: Y offset of the workspace inside the client area (menu bar band).
    app_top: int = 0

    @property
    def docked(self) -> bool:
        return self.mode in ("bottom", "right")


def arrange_workspace(
    client_w: int,
    client_h: int,
    names: Sequence[str],
    preview_size: Tuple[int, int] = PREVIEW_WINDOW,
    reserve_top: int = 0,
) -> Arrangement:
    """Decides where the workspace and the open previews go.

    ``names`` may arrive in any order; the wall keeps :data:`PREVIEW_ORDER` so
    opening a third preview never reshuffles the ones already on screen.

    ``reserve_top`` is a band that belongs to someone else at the top of the
    client area (in practice the viewport menu bar, which DearPyGui paints over
    the workspace). Every returned y coordinate is offset by it, and the
    workspace loses that much height, so no row is ever drawn underneath it.
    """
    client_w = max(640, int(client_w))
    client_h = max(400, int(client_h))
    top = max(0, min(int(reserve_top), max(0, client_h - 400)))
    available_h = client_h - top
    wanted = [name for name in PREVIEW_ORDER if name in set(names)]
    if not wanted:
        return Arrangement("none", client_w, available_h, {}, top)

    width, height = preview_size
    # Smallest workspace that still renders usably. A strip that leaves less
    # than this makes compute_geometry() silently grow its own window past the
    # height it was handed, and the main window then overlaps the strip (the
    # status bar and hint line were covered at 2560x1080).
    min_app_h = MIN_BODY_H + STATUS_HEIGHT + MENU_ALLOWANCE

    # 1. A single strip under the workspace: best on a wide display.
    strip_w, strip_h = strip_size(len(wanted), preview_size)
    if (
        strip_w <= client_w - 2 * SCREEN_MARGIN
        and available_h - strip_h >= min_app_h
    ):
        app_h = available_h - strip_h
        left = max(SCREEN_MARGIN, (client_w - strip_w) // 2 + GAP)
        origin = (float(left), float(top + app_h + GAP))
        return Arrangement(
            "bottom", client_w, app_h, preview_row(wanted, origin, preview_size), top
        )

    # 2. A 2x2 wall to the right of the workspace.
    wall_w, wall_h = wall_size(len(wanted), preview_size)
    app_w = client_w - wall_w - 2 * GAP
    if (
        app_w >= MIN_DOCKED_APP_W
        and wall_h <= available_h - 2 * GAP
        and available_h >= min_app_h
    ):
        origin = (
            float(app_w + 2 * GAP),
            float(top + max(GAP, (available_h - wall_h) // 2)),
        )
        return Arrangement(
            "right", app_w, available_h, preview_grid(wanted, origin, preview_size), top
        )

    # 3. Overlay on the right edge; the workspace keeps its full size. Move the
    #    whole wall into view first so the 2x2 layout survives (clamping each
    #    window independently collapsed the two rows onto each other), and fall
    #    back to per-window clamping only when the wall is larger than the screen.
    origin_x = max(SCREEN_MARGIN, client_w - wall_w - SCREEN_MARGIN)
    origin_y = top + max(SCREEN_MARGIN, (available_h - wall_h) // 2)
    grid = preview_grid(wanted, (origin_x, origin_y), preview_size)
    if wall_w <= client_w - 2 * SCREEN_MARGIN and wall_h <= client_h - 2 * SCREEN_MARGIN:
        clamped = {
            name: (
                float(min(max(0.0, position[0]), client_w - width)),
                float(min(max(0.0, position[1]), client_h - height)),
            )
            for name, position in grid.items()
        }
    else:
        clamped = {
            name: fit_preview_on_screen(position, preview_size, (client_w, client_h))
            for name, position in grid.items()
        }
    return Arrangement("float", client_w, available_h, clamped, top)


@dataclass(frozen=True)
class ViewportPlan:
    """Viewport size plus the arrangement for that size."""

    width: int
    height: int
    arrangement: Arrangement

    @property
    def docked(self) -> bool:
        return self.arrangement.docked

    @property
    def app_width(self) -> int:
        return self.arrangement.app_w

    @property
    def app_height(self) -> int:
        return self.arrangement.app_h

    @property
    def previews(self) -> Dict[str, Tuple[float, float]]:
        return self.arrangement.previews


def plan_viewport(
    desktop: Tuple[int, int],
    open_previews: int,
    preview_size: Tuple[int, int] = PREVIEW_WINDOW,
    *,
    max_fraction: float = 0.94,
    min_width: int = 1180,
    reserve_top: int = 0,
) -> ViewportPlan:
    """Sizes the viewport for a display and arranges ``open_previews`` feeds.

    ``min_width`` is a *preference*, not a floor: on a display narrower than it
    the viewport takes the whole desktop instead of spilling past the screen
    edge.  The old unconditional ``max(1180, ...)`` produced a 1180-wide window
    on a 1024-wide desktop, which is exactly the clipped UI this module exists
    to prevent.
    """
    desk_w, desk_h = max(1, int(desktop[0])), max(1, int(desktop[1]))
    wanted_w = int(desk_w * max_fraction)
    width = _clamp(wanted_w, min(max(1, int(min_width)), desk_w), desk_w)
    wanted_h = int(desk_h * max_fraction)
    height = _clamp(wanted_h, min(720, desk_h), desk_h)
    names = list(PREVIEW_ORDER)[: max(0, int(open_previews))]
    return ViewportPlan(
        width,
        height,
        arrange_workspace(width, height, names, preview_size, reserve_top),
    )
