"""Office/PolyWorks-style Ribbon shell for InspectStudio.

The workspace itself stays on DearPyGui, which has no native Ribbon widget.
This module provides the window chrome with a *ready-made* open-source Ribbon
implementation instead of painting one by hand:

* `pyqtribbon <https://github.com/haiiliin/pyqtribbon>`_ (MIT) renders the
  Ribbon bar: tabs, panels, large/small buttons, large toggles, menus,
  collapse/expand and right-side tools.  It is the same widget FreeCAD uses.
* Qt for Python (PySide6-Essentials, LGPL-3.0, dynamically linked) provides
  the widget toolkit.
* The DPG viewport is created borderless and re-parented into the shell's host
  widget, so the existing DPG workspace fills the space under the Ribbon.  One
  Qt event loop drives both: ``processEvents`` feeds the embedded DPG window
  (mouse, wheel, keyboard) and DPG renders the workspace frame.

Ribbon content is pure data in :mod:`sim.studio_ui` (``RIBBON_PAGES``); this
module only turns that data into pyqtribbon widgets, draws the icons and
routes interactions to callbacks.  :class:`StudioRibbonShell` is deliberately
free of workspace knowledge: it emits Qt signals and the runner translates
them into the workspace's deferred command queue.
"""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# qtpy (used by pyqtribbon) picks a Qt binding on import.  The project ships
# PySide6-Essentials; pin the binding before pyqtribbon is imported so a
# machine that also has PyQt/PySide2 installed does not load a different one.
os.environ.setdefault("QT_API", "pyside6")

_IMPORT_ERROR = ""
try:  # pragma: no cover - exercised only when the GUI extra is missing
    from PySide6 import QtCore, QtGui, QtWidgets

    from pyqtribbon import RibbonBar

    _QT_READY = True
except Exception as exc:  # pragma: no cover - optional GUI dependency
    QtCore = QtGui = QtWidgets = None  # type: ignore[assignment]
    RibbonBar = None  # type: ignore[assignment]
    _QT_READY = False
    _IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

from sim import studio_ui

__all__ = [
    "QSS",
    "ACCENT",
    "RIBBON_HEIGHT",
    "ICON_LARGE",
    "TONE_COLORS",
    "available",
    "unavailable_reason",
    "ensure_app",
    "icon_for",
    "StudioRibbonShell",
    "ViewportEmbedder",
    "shutdown_app",
]

# ---------------------------------------------------------------------------
# Dark theme: the same palette as the DPG workspace (studio_ui.PALETTE)
# ---------------------------------------------------------------------------
BG_APP = "#0b0e11"
BG_PANEL = "#15191e"
BG_PANEL_ALT = "#1e242b"
BG_INPUT = "#11151a"
BG_HOVER = "#262e38"
BG_ACTIVE = "#303a46"
BORDER = "#2b323b"
BORDER_STRONG = "#3f4955"
TEXT = "#e6ecf3"
TEXT_DIM = "#9aa5b2"
TEXT_MUTED = "#626d7b"
ACCENT = "#2f81f7"
ACCENT_HOVER = "#5498fa"
ACCENT_ACTIVE = "#206cde"
ACCENT_SOFT = "#1e406e"
ICON_COLOR = "#dce5ef"
ICON_DISABLED = "#5a6572"

#: Semantic tone -> hex, mirrored from ``studio_ui.PALETTE``.  Read-only
#: status labels (readiness lamps) carry colour *and* a glyph so the state
#: never depends on hue alone.
TONE_COLORS: Dict[str, str] = {
    "ok": "#2ecc71",
    "warn": "#f5a623",
    "error": "#e74c3c",
    "idle": TEXT_MUTED,
    "info": "#5ba4e8",
}

#: Ribbon metrics (logical pixels).
RIBBON_HEIGHT = 126
ICON_LARGE = 38
ICON_SMALL = 20

#: Application-wide style for the Ribbon shell.  pyqtribbon paints panel
#: geometry itself (Qt stylesheets cannot reach its layout grid) but every
#: visible control is a stock Qt widget or a RibbonToolButton, so QSS is the
#: supported way to give it the PPT/PolyWorks look on the Studio's dark
#: palette: near-black tab strip, panel-dark content area, accent underline
#: on the selected tab, hover/pressed/checked fills and a blue primary verb.
QSS = f"""
QMainWindow#studioRibbonShell {{
    background: {BG_APP};
}}
RibbonBar {{
    background: {BG_APP};
    border: none;
}}
RibbonTitleWidget {{
    background: {BG_APP};
    border: none;
}}
RibbonTitleLabel {{
    color: {TEXT_DIM};
    font-family: "Microsoft YaHei UI";
    font-size: 11px;
}}
RibbonTabBar {{
    background: transparent;
    font-family: "Microsoft YaHei UI";
}}
RibbonTabBar::tab {{
    background: transparent;
    color: {TEXT_DIM};
    padding: 6px 14px;
    margin: 4px 1px 0 1px;
    border: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    font-family: "Microsoft YaHei UI";
    font-size: 13px;
}}
RibbonTabBar::tab:selected {{
    background: {BG_PANEL};
    color: {TEXT};
    border-bottom: 2px solid {ACCENT};
    font-weight: 600;
}}
RibbonTabBar::tab:hover:!selected {{
    background: {BG_PANEL_ALT};
    color: {TEXT};
}}
RibbonStackedWidget {{
    background: {BG_PANEL};
    border: none;
    border-top: 1px solid {BORDER};
    border-bottom: 1px solid {BORDER};
}}
RibbonCategory, RibbonCategoryScrollArea, RibbonCategoryScrollAreaContents,
RibbonCategoryLayoutWidget {{
    background: transparent;
    border: none;
}}
RibbonPanel {{
    background: transparent;
    border: none;
}}
RibbonPanelTitle {{
    color: {TEXT_DIM};
    font-family: "Microsoft YaHei UI";
    font-size: 11px;
    padding: 1px 4px 2px 4px;
}}
RibbonPanel QLabel {{
    color: {TEXT_DIM};
    background: transparent;
    font-family: "Microsoft YaHei UI";
    font-size: 12px;
    padding: 3px 8px;
}}
RibbonPanel QSlider::groove:horizontal {{
    height: 4px;
    background: {BORDER};
    border-radius: 2px;
}}
RibbonPanel QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 2px;
}}
RibbonPanel QSlider::handle:horizontal {{
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 6px;
    background: {ICON_COLOR};
    border: 1px solid {ACCENT_HOVER};
}}
RibbonPanel QSlider::handle:horizontal:hover {{
    background: #ffffff;
    border-color: {ACCENT};
}}
RibbonPanel QSlider::handle:horizontal:disabled {{
    background: {ICON_DISABLED};
    border-color: {BORDER_STRONG};
}}
RibbonSeparator {{
    background: transparent;
}}
RibbonToolButton {{
    background: transparent;
    color: {TEXT};
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 3px 7px;
    font-family: "Microsoft YaHei UI";
    font-size: 12px;
}}
RibbonToolButton:hover {{
    background: {BG_HOVER};
    border-color: {BORDER_STRONG};
}}
RibbonToolButton:pressed {{
    background: {BG_ACTIVE};
    border-color: {BORDER_STRONG};
}}
RibbonToolButton:checked {{
    background: {ACCENT_SOFT};
    border-color: {ACCENT};
}}
RibbonToolButton:checked:hover {{
    background: #254c82;
    border-color: {ACCENT_HOVER};
}}
RibbonToolButton:disabled {{
    color: {TEXT_MUTED};
}}
RibbonToolButton[primary="true"] {{
    background: {ACCENT};
    color: #ffffff;
    border: 1px solid {ACCENT};
    border-radius: 4px;
    padding: 3px 10px;
    font-weight: 600;
}}
RibbonToolButton[primary="true"]:hover {{
    background: {ACCENT_HOVER};
    border-color: {ACCENT_HOVER};
}}
RibbonToolButton[primary="true"]:pressed {{
    background: {ACCENT_ACTIVE};
    border-color: {ACCENT_ACTIVE};
}}
RibbonToolButton[primary="true"]:disabled {{
    background: #24384f;
    border-color: #24384f;
    color: #7f93a9;
}}
RibbonApplicationButton {{
    background: transparent;
    border: none;
}}
RibbonPanelOptionButton {{
    border: none;
    background: transparent;
}}
RibbonCategoryScrollArea {{
    border: none;
}}
RibbonCategoryLayoutButton {{
    background: transparent;
    border: none;
    color: {TEXT_DIM};
}}
QMenu {{
    background: {BG_PANEL_ALT};
    border: 1px solid {BORDER_STRONG};
    border-radius: 6px;
    padding: 4px;
    font-family: "Microsoft YaHei UI";
    font-size: 12px;
}}
QMenu::item {{
    color: {TEXT};
    padding: 6px 26px 6px 26px;
    border-radius: 4px;
}}
QMenu::item:selected {{
    background: {BG_HOVER};
    color: {TEXT};
}}
QMenu::item:disabled {{
    color: {TEXT_MUTED};
}}
QMenu::indicator {{
    width: 14px;
    height: 14px;
    left: 6px;
}}
QMenu::separator {{
    height: 1px;
    background: {BORDER};
    margin: 4px 8px;
}}
QToolTip {{
    background: {BG_PANEL_ALT};
    color: {TEXT};
    border: 1px solid {BORDER_STRONG};
    padding: 5px 8px;
    font-family: "Microsoft YaHei UI";
    font-size: 12px;
}}
"""

#: Symbolic icon name -> Segoe Fluent Icons / MDL2 Assets code point.  The
#: font is part of Windows 11 (Fluent) and Windows 10 (MDL2); the first one
#: installed wins.  View presets are drawn as small vector cubes instead (see
#: ``_draw_vector_icon``) because no font glyph matches the ViewCube metaphor.
_GLYPHS: Dict[str, str] = {
    "import_part": "\uE8E5",
    "import_plan": "\uE7B5",
    "export": "\uE898",
    "folder": "\uE838",
    "video": "\uE714",
    "play": "\uE768",
    "pause": "\uE769",
    "report": "\uE7BA",
    "robot": "\uE99A",
    "demo": "\uE7B8",
    "rotate": "\uE7AD",
    "move": "\uE7C2",
    "fixture": "\uE90F",
    "eye": "\uE890",
    "reset": "\uE72C",
    "layers": "\uE7C4",
    "marker": "\uE8B3",
    "replan": "\uE72C",
    "prev": "\uE892",
    "next": "\uE893",
    "camera": "\uE8A2",
    "home": "\uE80F",
    "shuffle": "\uE8B1",
    "dock": "\uE7F4",
    "tree": "\uE8A4",
    "panel": "\uE8A1",
    "console": "\uE9D9",
    "error": "\uE783",
    "help": "\uE897",
    "chevron_up": "\uE70E",
    "chevron_down": "\uE70D",
}

#: Icon names drawn with QPainter instead of a font glyph.  The three view
#: presets are cubes; the three tool/lamp glyphs (pointer, crosshair, point
#: cloud) have no unambiguous stock Fluent glyph, so they are drawn from the
#: same dark-theme palette instead of borrowing a look-alike code point.
_VECTOR_ICONS = {
    "view_iso",
    "view_top",
    "view_front",
    "select",
    "focus",
    "points",
    "speed",
}

_ICON_CACHE: Dict[Tuple[str, int, str], Any] = {}
_ICON_FONT_FAMILY: Optional[str] = None


def available() -> bool:
    """True when PySide6 + pyqtribbon can be imported."""
    return bool(_QT_READY)


def unavailable_reason() -> str:
    """Why :func:`available` is False (empty string when available)."""
    return _IMPORT_ERROR


def ensure_app() -> Any:
    """Returns the single QApplication, creating/themeing it on first use."""
    if not _QT_READY:
        raise RuntimeError(f"Qt Ribbon unavailable: {_IMPORT_ERROR}")
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([sys.argv[0] if sys.argv else "InspectStudio"])
        app.setStyle("Fusion")
        font = QtGui.QFont("Microsoft YaHei UI", 9)
        font.setStyleHint(QtGui.QFont.StyleHint.SansSerif)
        app.setFont(font)
        palette = QtGui.QPalette()
        # Dark palette mirrored from studio_ui.PALETTE so every native widget
        # (menus, tooltips, scroll areas) matches the DPG workspace.
        palette.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor(BG_APP))
        palette.setColor(QtGui.QPalette.ColorRole.WindowText, QtGui.QColor(TEXT))
        palette.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor(BG_PANEL_ALT))
        palette.setColor(QtGui.QPalette.ColorRole.AlternateBase, QtGui.QColor(BG_PANEL))
        palette.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor(TEXT))
        palette.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor(BG_PANEL_ALT))
        palette.setColor(QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor(TEXT))
        palette.setColor(QtGui.QPalette.ColorRole.Highlight, QtGui.QColor(ACCENT))
        palette.setColor(QtGui.QPalette.ColorRole.HighlightedText, QtGui.QColor("#ffffff"))
        palette.setColor(QtGui.QPalette.ColorRole.PlaceholderText, QtGui.QColor(TEXT_MUTED))
        palette.setColor(QtGui.QPalette.ColorRole.ToolTipBase, QtGui.QColor(BG_PANEL_ALT))
        palette.setColor(QtGui.QPalette.ColorRole.ToolTipText, QtGui.QColor(TEXT))
        app.setPalette(palette)
    return app


def shutdown_app() -> None:
    """Releases top-level widgets; keeps the QApplication for a later run."""
    if not _QT_READY:
        return
    app = QtWidgets.QApplication.instance()
    if app is None:
        return
    # Close/hide only: ``deleteLater()`` here destroys the widgets while the
    # caller still holds Python wrappers, and the deferred delete processed
    # during a later event pump aborts the process at exit (0xC0000409
    # measured on PySide6 6.12 + a native DPG child window).  Closing releases
    # the native windows; the process exit reclaims the rest.
    for widget in list(QtWidgets.QApplication.topLevelWidgets()):
        try:
            widget.close()
            widget.hide()
        except Exception:  # pragma: no cover - teardown best effort
            pass
    app.processEvents()


def _icon_font_family() -> str:
    """First installed Fluent/MDL2 icon font family (empty when missing)."""
    global _ICON_FONT_FAMILY
    if _ICON_FONT_FAMILY is not None:
        return _ICON_FONT_FAMILY
    families = set(QtGui.QFontDatabase.families())
    family = ""
    for candidate in ("Segoe Fluent Icons", "Segoe MDL2 Assets"):
        if candidate in families:
            family = candidate
            break
    if not family:
        # Not fatal: fall back to a symbol that is at least visible.
        family = "Segoe UI Symbol"
    _ICON_FONT_FAMILY = family
    return family


def _pixmap_canvas(size: int) -> Tuple[Any, Any, float]:
    """Transparent pixmap at 2x DPR plus its painter (caller ends it)."""
    scale = 2.0
    pixmap = QtGui.QPixmap(int(round(size * scale)), int(round(size * scale)))
    pixmap.setDevicePixelRatio(scale)
    pixmap.fill(QtGui.QColor(0, 0, 0, 0))
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing, True)
    return pixmap, painter, scale


def _draw_vector_icon(painter: Any, name: str, size: float, color: str) -> None:
    """ViewCube-style pictograms for the three view presets (dark theme)."""
    pen = QtGui.QPen(QtGui.QColor(color))
    pen.setWidthF(max(1.4, size * 0.055))
    pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
    pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)

    def pt(x: float, y: float) -> Any:
        return QtCore.QPointF(x * size, y * size)

    def face(points: Sequence[Tuple[float, float]], fill: str) -> None:
        polygon = QtGui.QPolygonF([pt(x, y) for x, y in points])
        painter.setBrush(QtGui.QBrush(QtGui.QColor(fill)))
        painter.drawPolygon(polygon)

    if name == "view_iso":
        face([(0.50, 0.07), (0.90, 0.29), (0.50, 0.51), (0.10, 0.29)], "#2c5a8a")
        face([(0.10, 0.29), (0.50, 0.51), (0.50, 0.95), (0.10, 0.73)], "#1d3d60")
        face([(0.90, 0.29), (0.90, 0.73), (0.50, 0.95), (0.50, 0.51)], "#3d70a6")
    elif name == "view_top":
        # Top face (big light rhombus) over a thin darker front edge.
        face([(0.14, 0.16), (0.86, 0.16), (0.86, 0.68), (0.14, 0.68)], "#2c5a8a")
        face([(0.14, 0.68), (0.86, 0.68), (0.86, 0.86), (0.14, 0.86)], "#1d3d60")
        painter.setBrush(QtGui.QBrush(QtGui.QColor("#cfe3f7")))
        painter.drawRect(QtCore.QRectF(0.32 * size, 0.26 * size, 0.36 * size, 0.32 * size))
    elif name == "view_front":
        # Front face (big light rectangle) with top and right depth slabs.
        face([(0.18, 0.30), (0.82, 0.30), (0.82, 0.86), (0.18, 0.86)], "#2c5a8a")
        face([(0.18, 0.30), (0.34, 0.14), (0.94, 0.14), (0.82, 0.30)], "#1d3d60")
        face([(0.82, 0.30), (0.94, 0.14), (0.94, 0.70), (0.82, 0.86)], "#3d70a6")
        painter.setBrush(QtGui.QBrush(QtGui.QColor("#cfe3f7")))
        painter.drawRect(QtCore.QRectF(0.34 * size, 0.42 * size, 0.32 * size, 0.30 * size))
    elif name == "select":
        # Pointer arrow: light fill so it reads as "pick" on the dark fill.
        painter.setBrush(QtGui.QBrush(QtGui.QColor("#dce5ef")))
        arrow = [
            (0.20, 0.08),
            (0.78, 0.52),
            (0.54, 0.56),
            (0.68, 0.86),
            (0.55, 0.93),
            (0.42, 0.62),
            (0.20, 0.78),
        ]
        painter.drawPolygon(QtGui.QPolygonF([pt(x, y) for x, y in arrow]))
    elif name == "focus":
        # Crosshair: ring + four ticks + centre dot (same metaphor as the
        # camera focus reticle, never a letter).
        painter.setBrush(QtGui.QBrush(QtGui.QColor(color)))
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.drawEllipse(QtCore.QRectF(0.38 * size, 0.38 * size, 0.24 * size, 0.24 * size))
        ring = QtGui.QPen(QtGui.QColor(color))
        ring.setWidthF(max(1.4, size * 0.07))
        painter.setPen(ring)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QtCore.QRectF(0.18 * size, 0.18 * size, 0.64 * size, 0.64 * size))
        for x1, y1, x2, y2 in (
            (0.50, 0.03, 0.50, 0.16),
            (0.50, 0.84, 0.50, 0.97),
            (0.03, 0.50, 0.16, 0.50),
            (0.84, 0.50, 0.97, 0.50),
        ):
            painter.drawLine(pt(x1, y1), pt(x2, y2))
    elif name == "points":
        # Scattered field points (scanner point cloud preview).
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QBrush(QtGui.QColor(color)))
        for cx, cy, radius in (
            (0.24, 0.30, 0.070),
            (0.52, 0.16, 0.055),
            (0.74, 0.36, 0.075),
            (0.38, 0.54, 0.050),
            (0.62, 0.64, 0.065),
            (0.28, 0.78, 0.060),
            (0.78, 0.82, 0.050),
        ):
            painter.drawEllipse(
                QtCore.QRectF(
                    (cx - radius) * size,
                    (cy - radius) * size,
                    2.0 * radius * size,
                    2.0 * radius * size,
                )
            )
    elif name == "speed":
        # Speedometer dial: open arc + needle, the universal playback-rate
        # metaphor (never a text "×" baked into the pictogram).
        ring = QtGui.QPen(QtGui.QColor(color))
        ring.setWidthF(max(1.4, size * 0.07))
        ring.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
        painter.setPen(ring)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawArc(
            QtCore.QRectF(0.12 * size, 0.20 * size, 0.76 * size, 0.76 * size),
            int(35 * 16),
            int(110 * 16),
        )
        painter.drawLine(
            QtCore.QPointF(0.50 * size, 0.60 * size),
            QtCore.QPointF(0.72 * size, 0.34 * size),
        )
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QBrush(QtGui.QColor(color)))
        painter.drawEllipse(
            QtCore.QRectF(0.44 * size, 0.54 * size, 0.12 * size, 0.12 * size)
        )


def _render_icon_pixmap(name: str, size: int, color: str) -> Any:
    """One icon at ``size`` logical px in a single colour (2x DPR)."""
    pixmap, painter, _ = _pixmap_canvas(size)
    if name in _VECTOR_ICONS:
        _draw_vector_icon(painter, name, float(size), color)
    elif name in _GLYPHS:
        font = QtGui.QFont(_icon_font_family())
        font.setPixelSize(max(8, int(round(size * 0.86))))
        painter.setFont(font)
        painter.setPen(QtGui.QColor(color))
        painter.drawText(
            QtCore.QRectF(0, 0, size, size),
            int(QtCore.Qt.AlignmentFlag.AlignCenter),
            _GLYPHS[name],
        )
    painter.end()
    return pixmap


def icon_for(name: str, size: int = ICON_LARGE, color: str = ICON_COLOR) -> Any:
    """Returns a cached ``QIcon`` for a symbolic name from the Ribbon data."""
    if not _QT_READY:
        return None
    key = (str(name), int(size), str(color))
    cached = _ICON_CACHE.get(key)
    if cached is not None:
        return cached
    icon = QtGui.QIcon(_render_icon_pixmap(str(name), int(size), str(color)))
    disabled = "#8fa3b8" if str(color).lower() == "#ffffff" else ICON_DISABLED
    icon.addPixmap(
        _render_icon_pixmap(str(name), int(size), disabled),
        QtGui.QIcon.Mode.Disabled,
    )
    _ICON_CACHE[key] = icon
    return icon


def apply_dark_titlebar(hwnd: int) -> bool:
    """Dark OS title bar + caption colour matching the Ribbon (Windows 10/11)."""
    if os.name != "nt" or not hwnd:
        return False
    try:
        from ctypes import wintypes

        dwm = ctypes.WinDLL("dwmapi")
        handle = wintypes.HWND(int(hwnd))
        dark = ctypes.c_int(1)
        applied = False
        for attribute in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE (new/old)
            try:
                result = dwm.DwmSetWindowAttribute(
                    handle,
                    ctypes.c_uint(attribute),
                    ctypes.byref(dark),
                    ctypes.sizeof(dark),
                )
            except Exception:
                result = -1
            if result == 0:
                applied = True
                break
        # Colours need Windows 11 build 22000+; failures are harmless.
        for attribute, rgb in (
            (35, 0x00110E0B),  # DWMWA_CAPTION_COLOR  -> BG_APP  #0b0e11
            (36, 0x00F3ECE6),  # DWMWA_TEXT_COLOR     -> TEXT    #e6ecf3
            (34, 0x003B322B),  # DWMWA_BORDER_COLOR   -> BORDER  #2b323b
        ):
            try:
                value = ctypes.c_int(rgb)
                dwm.DwmSetWindowAttribute(
                    handle,
                    ctypes.c_uint(attribute),
                    ctypes.byref(value),
                    ctypes.sizeof(value),
                )
            except Exception:
                pass
        return bool(applied)
    except Exception:  # pragma: no cover - older Windows
        return False


class StudioRibbonShell(QtWidgets.QMainWindow if _QT_READY else object):
    """Main window chrome: pyqtribbon RibbonBar above an embeddable host."""

    if _QT_READY:
        #: Ribbon button clicked: token from studio_ui.RIBBON_PAGES.
        command = QtCore.Signal(str)
        #: Ribbon check toggled: (command token, checked).
        checkToggled = QtCore.Signal(str, bool)
        #: Ribbon slider dragged: (command token, numeric value).
        sliderChanged = QtCore.Signal(str, float)
        #: User selected a Ribbon tab by clicking it.
        tabChanged = QtCore.Signal(str)
        #: The window (or the ribbon collapse button) changed the host size.
        resized = QtCore.Signal()
        #: The window is closing.
        closing = QtCore.Signal()

    def __init__(self, initial_tab: str = "file", parent: Any = None) -> None:
        if not _QT_READY:  # pragma: no cover - guard misuse
            raise RuntimeError(f"Qt Ribbon unavailable: {_IMPORT_ERROR}")
        super().__init__(parent)
        self.setObjectName("studioRibbonShell")
        self.setWindowTitle("InspectStudio Studio")
        self.setStyleSheet(f"QMainWindow#studioRibbonShell {{ background: {BG_APP}; }}")
        self._widgets: Dict[str, Any] = {}
        self._checks: Dict[str, Any] = {}
        self._labels: Dict[str, Any] = {}
        self._sliders: Dict[str, Any] = {}
        self._slider_captions: Dict[str, Tuple[Any, str]] = {}
        self._slider_specs: Dict[str, Tuple[float, float, float]] = {}
        self._pages: Dict[str, Any] = {}
        self._tab_labels: Dict[str, str] = {}
        self._syncing_tab = False
        self._closed = False

        self.ribbon = RibbonBar("")
        self.ribbon.setRibbonHeight(RIBBON_HEIGHT)
        self.setMenuBar(self.ribbon)
        self._build_ribbon()
        self.ribbon.setStyleSheet(QSS)
        # The library ships a decorative application button with its own logo;
        # Office 2013+ has plain tabs, so hide the whole quick-access strip.
        # Collapse/help stay on the right edge as in Office.
        self.ribbon.applicationOptionButton().hide()
        try:
            self.ribbon.quickAccessToolBar().parentWidget().hide()
        except Exception:  # pragma: no cover - cosmetic
            pass
        try:
            self.ribbon.setCollapseButtonIcon(icon_for("chevron_up", 14))
        except Exception:  # pragma: no cover - icon is cosmetic
            pass
        try:
            # The bundled help glyph is a dark PNG; swap in a themed glyph.
            self.ribbon.helpRibbonButton().setIcon(icon_for("help", 14))
        except Exception:  # pragma: no cover - icon is cosmetic
            pass

        self.host = QtWidgets.QWidget(self)
        self.host.setObjectName("viewportHost")
        self.host.setAttribute(QtCore.Qt.WidgetAttribute.WA_NativeWindow, True)
        self.host.setAttribute(QtCore.Qt.WidgetAttribute.WA_DontCreateNativeAncestors, True)
        self.host.setStyleSheet(f"QWidget#viewportHost {{ background: {BG_APP}; }}")
        self.setCentralWidget(self.host)
        self.host.installEventFilter(self)

        tab_bar = self.ribbon.tabBar()
        tab_bar.currentChanged.connect(self._on_tab_index_changed)
        self.select_tab(initial_tab, emit=False)
        self._normalise_tab_bar()

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------
    def _build_ribbon(self) -> None:
        for page in studio_ui.RIBBON_PAGES:
            category = self.ribbon.addCategory(page.label)
            self._pages[page.key] = category
            self._tab_labels[page.label] = page.key
            for group in page.groups:
                panel = category.addPanel(group.caption, showPanelOptionButton=False)
                try:
                    panel.setTitleHeight(18)
                except Exception:  # pragma: no cover - cosmetic
                    pass
                for item in group.items:
                    self._add_item(panel, item)

    def _add_item(self, panel: Any, item: studio_ui.RibbonItem) -> None:
        large = item.size != "small"
        if item.kind == "status":
            # Read-only readiness label: the text carries a glyph, the tone
            # colour is applied by ``set_item_states`` from live state.
            label = panel.addLabel(f"\u25cb {item.label}")
            try:
                label.setToolTip(str(item.tip or item.label))
            except Exception:  # pragma: no cover - cosmetic tooltip
                pass
            self._widgets[item.tag] = label
            self._labels[item.tag] = label
            return
        if item.kind == "check":
            token = str(item.command)
            if large:
                button = panel.addLargeToggleButton(
                    item.label,
                    icon=icon_for(item.icon, ICON_LARGE),
                    tooltip=item.tip or None,
                )
                button.setMaximumIconSize(ICON_LARGE)
            else:
                button = panel.addSmallToggleButton(
                    item.label,
                    icon=icon_for(item.icon, ICON_SMALL),
                    tooltip=item.tip or None,
                )
                button.setMaximumIconSize(ICON_SMALL)
            button.toggled.connect(
                lambda checked, _t=token: self.checkToggled.emit(_t, bool(checked))
            )
            self._widgets[item.tag] = button
            self._checks[item.tag] = button
            return
        if item.kind == "slider":
            self._add_slider(panel, item)
            return
        if large:
            button = panel.addLargeButton(
                item.label,
                icon=icon_for(item.icon, ICON_LARGE),
                slot=self._emit_command(item.command),
                tooltip=item.tip or None,
            )
            button.setMaximumIconSize(ICON_LARGE)
            button.setMinimumWidth(max(64, int(button.sizeHint().width()) + 6))
        else:
            button = panel.addSmallButton(
                item.label,
                icon=icon_for(item.icon, ICON_SMALL),
                slot=self._emit_command(item.command),
                tooltip=item.tip or None,
            )
            button.setMaximumIconSize(ICON_SMALL)
        if item.theme == "studio_theme_primary":
            # The QSS accent fill keys off a dynamic property on the button.
            button.setProperty("primary", True)
            button.setIcon(icon_for(item.icon, ICON_LARGE, "#ffffff"))
        self._widgets[item.tag] = button

    def _emit_command(self, command: str) -> Callable[[], None]:
        token = str(command)

        def callback() -> None:
            if token and token != "noop":
                self.command.emit(token)

        return callback

    def _add_slider(self, panel: Any, item: studio_ui.RibbonItem) -> None:
        """Adds a captioned discrete slider (e.g. playback-speed gears).

        QSlider is integer-only, so the track is laid out in detents of
        ``item.step`` between ``minimum`` and ``maximum``; every drag lands on
        a real gear (0.25x steps for playback speed).  The caption is updated
        by :meth:`set_item_states` from live workspace state.
        """
        minimum = float(item.minimum)
        maximum = float(item.maximum)
        if maximum <= minimum:
            maximum = minimum + 1.0
        step = float(item.step)
        if step <= 0.0:
            step = (maximum - minimum) / 20.0
        steps = max(1, int(round((maximum - minimum) / step)))
        top_value = minimum + steps * step
        # Start on the neutral 1.0x gear when the range covers it.
        initial = 1.0 if minimum <= 1.0 <= top_value else minimum
        initial_index = max(0, min(steps, int(round((initial - minimum) / step))))

        container = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(1)
        caption = QtWidgets.QLabel(f"{item.label} {initial:.2f}×")
        caption.setAlignment(
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter
        )
        slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        slider.setObjectName(f"ribbon_{item.tag}")
        slider.setRange(0, steps)
        slider.setSingleStep(1)
        slider.setPageStep(max(1, steps // 4))
        slider.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        slider.setValue(initial_index)
        layout.addWidget(caption)
        layout.addWidget(slider)
        width = max(176, int(item.width or 0))
        container.setMinimumWidth(width)
        container.setToolTip(str(item.tip or item.label))
        slider.setToolTip(str(item.tip or item.label))
        panel.addWidget(
            container,
            rowSpan=panel.largeRows(),
            colSpan=4,
            alignment=QtCore.Qt.AlignmentFlag.AlignCenter,
        )
        command = str(item.command)
        slider.valueChanged.connect(
            lambda index, _c=command, _lo=minimum, _st=step: self._emit_slider(
                _c, index, _lo, _st
            )
        )
        self._widgets[item.tag] = slider
        self._sliders[item.tag] = slider
        self._slider_captions[item.tag] = (caption, str(item.label))
        self._slider_specs[item.tag] = (minimum, step, top_value)

    def _emit_slider(
        self, command: str, index: int, minimum: float, step: float
    ) -> None:
        if command and command != "noop":
            self.sliderChanged.emit(
                command, round(float(minimum) + int(index) * float(step), 4)
            )

    # ------------------------------------------------------------------
    # State sync (called from the workspace pump, same GUI thread)
    # ------------------------------------------------------------------
    def widget(self, tag: str) -> Any:
        """The Ribbon widget for a ``RibbonItem.tag`` (``None`` when absent)."""
        return self._widgets.get(tag)

    def set_item_states(self, states: Mapping[str, Mapping[str, Any]]) -> None:
        """Applies ``{tag: {enabled/checked/text/icon/tone/value}}`` patches atomically."""
        for tag, patch in states.items():
            widget = self._widgets.get(tag)
            if widget is None:
                continue
            is_slider = isinstance(widget, QtWidgets.QSlider)
            if "enabled" in patch:
                widget.setEnabled(bool(patch["enabled"]))
            is_checkable = getattr(widget, "isCheckable", None)
            if (
                "checked" in patch
                and is_checkable is not None
                and is_checkable()
            ):
                previous = widget.blockSignals(True)
                widget.setChecked(bool(patch["checked"]))
                widget.blockSignals(previous)
            if "value" in patch and is_slider:
                spec = self._slider_specs.get(tag)
                try:
                    numeric = float(patch["value"])
                except (TypeError, ValueError):
                    numeric = None
                if spec is not None and numeric is not None:
                    minimum, step, _top = spec
                    index = int(round((numeric - minimum) / step)) if step else 0
                    index = max(widget.minimum(), min(widget.maximum(), index))
                    previous = widget.blockSignals(True)
                    widget.setValue(index)
                    widget.blockSignals(previous)
                    caption_pair = self._slider_captions.get(tag)
                    if caption_pair is not None and "text" not in patch:
                        caption, label = caption_pair
                        caption.setText(f"{label} {numeric:.2f}×")
            if "text" in patch:
                if is_slider:
                    caption_pair = self._slider_captions.get(tag)
                    if caption_pair is not None:
                        caption_pair[0].setText(str(patch["text"]))
                else:
                    widget.setText(str(patch["text"]))
                    update_geometry = getattr(widget, "updateGeometry", None)
                    if update_geometry is not None:
                        update_geometry()
            if "icon" in patch and hasattr(widget, "setIcon"):
                icon_name = str(patch["icon"])
                color = "#ffffff" if widget.property("primary") else ICON_COLOR
                widget.setIcon(icon_for(icon_name, ICON_LARGE, color))
            if "tone" in patch and isinstance(widget, QtWidgets.QLabel):
                color = TONE_COLORS.get(str(patch["tone"]), TEXT_MUTED)
                widget.setStyleSheet(f"color: {color};")

    def select_tab(self, key: str, emit: bool = False) -> bool:
        """Shows the Ribbon page with ``key`` (``file``/``assembly``/...)."""
        category = self._pages.get(str(key))
        if category is None:
            return False
        self._syncing_tab = not emit
        try:
            self.ribbon.setCurrentCategory(category)
            self._normalise_tab_bar()
        finally:
            self._syncing_tab = False
        return True

    def current_tab(self) -> str:
        """Key of the currently selected Ribbon page."""
        title = self.ribbon.tabBar().tabText(self.ribbon.tabBar().currentIndex())
        return self._tab_labels.get(title, "")

    def _normalise_tab_bar(self) -> None:
        # pyqtribbon writes ``RibbonTabBar::tab:selected {color: black;}`` on
        # every tab change, which shadows the accent colour in QSS.  Clearing
        # the child stylesheet lets the shell QSS win.
        try:
            self.ribbon.tabBar().setStyleSheet("")
        except Exception:  # pragma: no cover - defensive
            pass

    def _on_tab_index_changed(self, index: int) -> None:
        self._normalise_tab_bar()
        if self._syncing_tab:
            return
        title = self.ribbon.tabBar().tabText(int(index))
        key = self._tab_labels.get(title, "")
        if key:
            self.tabChanged.emit(key)

    def ribbon_visual_height(self) -> int:
        """Current Ribbon height in logical pixels (smaller when collapsed)."""
        try:
            return int(self.ribbon.height())
        except Exception:  # pragma: no cover - defensive
            return RIBBON_HEIGHT

    # ------------------------------------------------------------------
    # Qt events -> signals
    # ------------------------------------------------------------------
    def eventFilter(self, watched: Any, event: Any) -> bool:  # noqa: N802 (Qt API)
        if watched is self.host and event.type() in (
            QtCore.QEvent.Type.Resize,
            QtCore.QEvent.Type.Show,
        ):
            self.resized.emit()
        return super().eventFilter(watched, event)

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self.resized.emit()

    def closeEvent(self, event: Any) -> None:  # noqa: N802 (Qt API)
        self._closed = True
        try:
            self.closing.emit()
        finally:
            event.accept()

    def showEvent(self, event: Any) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        try:
            if os.name == "nt":
                apply_dark_titlebar(int(self.winId()))
        except Exception:  # pragma: no cover - title bar is cosmetic
            pass

    def is_closed(self) -> bool:
        return bool(self._closed)


class ViewportEmbedder:
    """Re-parents the borderless DPG viewport into the Qt host (Windows)."""

    _GWL_STYLE = -16
    _WS_CHILD = 0x40000000
    _WS_VISIBLE = 0x10000000
    _WS_CLIPSIBLINGS = 0x04000000
    _WS_POPUP = 0x80000000
    _WS_CAPTION = 0x00C00000

    def __init__(self, shell: "StudioRibbonShell", title: str = "InspectStudio Studio") -> None:
        self.shell = shell
        self.title = title
        self.hwnd: Optional[int] = None
        self._user32: Any = None
        self._syncing = False
        self._last_size: Tuple[int, int] = (0, 0)
        self._original_style: Optional[int] = None

    @staticmethod
    def supported() -> bool:
        return os.name == "nt" and hasattr(ctypes, "WinDLL")

    def _win32(self) -> Any:
        if self._user32 is not None:
            return self._user32
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        user32.FindWindowW.restype = wintypes.HWND
        user32.SetParent.argtypes = [wintypes.HWND, wintypes.HWND]
        user32.SetParent.restype = wintypes.HWND
        user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
        user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
        user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
        user32.MoveWindow.argtypes = [
            wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.BOOL
        ]
        user32.MoveWindow.restype = wintypes.BOOL
        user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.GetClientRect.restype = wintypes.BOOL
        user32.SetFocus.argtypes = [wintypes.HWND]
        user32.SetFocus.restype = wintypes.HWND
        user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.ShowWindow.restype = wintypes.BOOL
        self._user32 = user32
        return user32

    def host_size(self) -> Tuple[int, int]:
        """Host client area in physical pixels (what DPG lays its UI out in)."""
        if not self.supported():
            return (0, 0)
        from ctypes import wintypes

        user32 = self._win32()
        rect = wintypes.RECT()
        host = int(self.shell.host.winId())
        if not user32.GetClientRect(host, ctypes.byref(rect)):
            return (0, 0)
        return (int(rect.right - rect.left), int(rect.bottom - rect.top))

    def attach(self, hwnd: Optional[int] = None) -> bool:
        """Embeds the DPG window (found by title when ``hwnd`` is None)."""
        if not self.supported():
            return False
        user32 = self._win32()
        if hwnd is None:
            hwnd = user32.FindWindowW(None, self.title)
        if not hwnd:
            return False
        host = int(self.shell.host.winId())
        self.hwnd = int(hwnd)
        style = int(user32.GetWindowLongPtrW(self.hwnd, self._GWL_STYLE))
        self._original_style = style
        user32.SetParent(self.hwnd, host)
        style = (
            (style & ~(self._WS_POPUP | self._WS_CAPTION))
            | self._WS_CHILD
            | self._WS_VISIBLE
            | self._WS_CLIPSIBLINGS
        )
        user32.SetWindowLongPtrW(self.hwnd, self._GWL_STYLE, style)
        user32.ShowWindow(self.hwnd, 5)  # SW_SHOW
        self.sync(force=True)
        try:
            self.shell.resized.connect(self.sync)
        except Exception:  # pragma: no cover - defensive
            pass
        return True

    def sync(self, force: bool = False) -> None:
        """Resizes the embedded viewport to fill the host (physical px)."""
        if not self.supported() or not self.hwnd or self._syncing:
            return
        width, height = self.host_size()
        if width < 8 or height < 8:
            return
        if not force and (width, height) == self._last_size:
            return
        self._syncing = True
        try:
            self._win32().MoveWindow(self.hwnd, 0, 0, int(width), int(height), True)
            self._last_size = (int(width), int(height))
        finally:
            self._syncing = False

    def detach(self) -> None:
        """Puts the viewport back on the desktop as a standalone window."""
        if not self.supported() or not self.hwnd:
            return
        user32 = self._win32()
        try:
            user32.SetParent(self.hwnd, None)
            if self._original_style is not None:
                user32.SetWindowLongPtrW(self.hwnd, self._GWL_STYLE, self._original_style)
            user32.MoveWindow(self.hwnd, 120, 120, 1200, 800, True)
            user32.ShowWindow(self.hwnd, 5)
        except Exception:  # pragma: no cover - best effort fallback
            pass
        finally:
            self.hwnd = None

    def focus(self) -> None:
        """Gives keyboard focus back to the DPG viewport after Ribbon input."""
        if not self.supported() or not self.hwnd:
            return
        try:
            self._win32().SetFocus(self.hwnd)
        except Exception:  # pragma: no cover - focus is best effort
            pass

    def target_window_size(self, physical_width: int, physical_height: int) -> Tuple[int, int]:
        """Logical QMainWindow size whose host is ``physical_width x physical_height``.

        The host client (what DPG sees) is the window client minus the Ribbon
        (and minus Qt's non-client frame, which the caller measures out by
        resizing once against :meth:`host_size`).  This first guess gets the
        Ribbon height right; :func:`fit_window` finishes the measurement.
        """
        scale = float(self.shell.devicePixelRatioF() or 1.0)
        host_w = max(320, int(round(physical_width / scale)))
        host_h = max(240, int(round(physical_height / scale)))
        return (host_w, host_h + int(self.shell.ribbon_visual_height()))

    def fit_window(self, physical_width: int, physical_height: int) -> Tuple[int, int]:
        """Resizes the shell until the host's physical client matches the ask."""
        app = QtWidgets.QApplication.instance()
        logical = self.target_window_size(physical_width, physical_height)
        self.shell.resize(int(logical[0]), int(logical[1]))
        if app is not None:
            app.processEvents()
        for _ in range(3):
            width, height = self.host_size()
            if (width, height) == (int(physical_width), int(physical_height)):
                break
            scale = float(self.shell.devicePixelRatioF() or 1.0)
            dx = int(round((physical_width - width) / scale))
            dy = int(round((physical_height - height) / scale))
            if dx == 0 and dy == 0:
                break
            self.shell.resize(self.shell.width() + dx, self.shell.height() + dy)
            if app is not None:
                app.processEvents()
        return self.host_size()
