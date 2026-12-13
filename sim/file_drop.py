"""Win32 viewport hooks for the Studio: file drops and resize cursors.

DearPyGui 2.3.1 has no public API for native file drops or for changing the OS
mouse cursor -- ``set_item_drop_callback`` only handles DPG-internal drag
payloads, and there is no ``set_cursor`` binding.  The project also pins its
dependency lock, so a third-party wheel is out.

This module installs one Win32 WndProc subclass on the DPG viewport using
:mod:`ctypes` alone.  It handles three messages:

* ``WM_DROPFILES`` -- Explorer -> window drops.  The callback only *records*
  paths; triangulation and GPU work stay in the workspace ``pump()``.
* ``WM_SETCURSOR`` -- lets the caller switch to ``IDC_SIZEWE`` / ``IDC_SIZENS``
  while a draggable separator is under the pointer.  The override is asked for
  through a cheap ``cursor_provider`` callback; when it returns ``None`` the
  message is forwarded so DPG keeps control of its own cursors.
* ``WM_MOUSEHWHEEL`` -- Windows (and many mouse drivers) deliver Shift+wheel
  as a *horizontal* wheel, while DearPyGui 2.3.1's wheel handler only reports
  the vertical axis.  Without this hook, holding Shift silently kills camera
  zoom.  The delta is normalised to wheel notches and queued for ``pump()``;
  the message is still forwarded so DPG keeps its own horizontal scrolling.

It is deliberately defensive: on non-Windows platforms :func:`available` is
``False`` and :meth:`WinViewportHooks.install` is a no-op, and a failed Win32
call degrades to "feature off" instead of taking the GUI down.
"""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_ROOT = str(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from sim import studio_log  # noqa: E402

__all__ = [
    "available",
    "find_viewport_handle",
    "is_supported_part",
    "pick_part",
    "horizontal_wheel_notches",
    "WinViewportHooks",
    "WinFileDrop",
]

WM_SETCURSOR = 0x0020
WM_DROPFILES = 0x0233
WM_MOUSEHWHEEL = 0x020E
GWLP_WNDPROC = -4
WHEEL_DELTA = 120

#: Standard Win32 resize cursors (MAKEINTRESOURCE values).
IDC_SIZEWE = 32644
IDC_SIZENS = 32645
_CURSORS = {"ew": IDC_SIZEWE, "ns": IDC_SIZENS}
_GWLP_WNDPROC_32 = -4  # GWL_WNDPROC on 32-bit builds

#: Win32 error sentinel returned by DragQueryFileW for "tell me the count".
_DROP_FILE_COUNT = 0xFFFFFFFF


def available() -> bool:
    """True only when the Win32 ctypes surface this module needs is present."""
    return os.name == "nt" and hasattr(ctypes, "WinDLL")


def is_supported_part(path: str, extensions: Sequence[str]) -> bool:
    """Extension gate shared by the drop path and the dialog path."""
    lowered = str(path).lower()
    return any(lowered.endswith(str(ext).lower()) for ext in extensions)


def pick_part(paths: Sequence[str], extensions: Sequence[str]) -> Optional[str]:
    """First dropped file with a supported workpiece extension (deterministic)."""
    for path in paths:
        if is_supported_part(path, extensions):
            return str(path)
    return None


def horizontal_wheel_notches(wparam: int) -> float:
    """Signed wheel-notch delta carried in a ``WM_MOUSEHWHEEL`` ``wParam``.

    ``HIWORD(wParam)`` is a signed multiple of ``WHEEL_DELTA`` (120).  DPG's
    vertical wheel handler reports the same normalised ``+/-1`` per notch, so
    both axes can feed one ``_wheel_request`` without scaling surprises.
    """
    raw = int(wparam) if wparam else 0
    return float(ctypes.c_short((raw >> 16) & 0xFFFF).value) / float(WHEEL_DELTA)


class _Win32:
    """Lazily resolved, typed Win32 bindings.  Never constructed off Windows."""

    def __init__(self) -> None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        shell32 = ctypes.WinDLL("shell32", use_last_error=True)
        self.user32 = user32
        self.shell32 = shell32

        # LONG_PTR-returning accessors; 32-bit Python has only the W variants.
        ptr_size = ctypes.sizeof(ctypes.c_void_p)
        set_long_ptr = getattr(user32, "SetWindowLongPtrW", None)
        get_long_ptr = getattr(user32, "GetWindowLongPtrW", None)
        if set_long_ptr is None or get_long_ptr is None:
            set_long_ptr = user32.SetWindowLongW
            get_long_ptr = user32.GetWindowLongW
            long_type = ctypes.c_long
        else:
            long_type = ctypes.c_ssize_t
        self._long_type = long_type
        set_long_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int, long_type]
        set_long_ptr.restype = long_type
        get_long_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int]
        get_long_ptr.restype = long_type
        self.set_long_ptr = set_long_ptr
        self.get_long_ptr = get_long_ptr

        call_proc = user32.CallWindowProcW
        call_proc.argtypes = [
            long_type, ctypes.c_void_p, ctypes.c_uint,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        call_proc.restype = long_type
        self.call_window_proc = call_proc

        self.wndproc_type = ctypes.WINFUNCTYPE(
            long_type, ctypes.c_void_p, ctypes.c_uint,
            ctypes.c_void_p, ctypes.c_void_p,
        )

        query = shell32.DragQueryFileW
        query.argtypes = [
            ctypes.c_void_p, ctypes.c_uint,
            ctypes.c_wchar_p, ctypes.c_uint,
        ]
        query.restype = ctypes.c_uint
        self.query_file = query

        point = shell32.DragQueryPoint
        point.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long * 2)]
        point.restype = ctypes.c_int
        self.query_point = point

        finish = shell32.DragFinish
        finish.argtypes = [ctypes.c_void_p]
        finish.restype = None
        self.finish = finish

        accept = shell32.DragAcceptFiles
        accept.argtypes = [ctypes.c_void_p, ctypes.c_int]
        accept.restype = None
        self.accept_files = accept

        find_window = user32.FindWindowW
        find_window.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
        find_window.restype = ctypes.c_void_p
        self.find_window = find_window

        active = user32.GetActiveWindow
        active.argtypes = []
        active.restype = ctypes.c_void_p
        self.active_window = active

        is_window = user32.IsWindow
        is_window.argtypes = [ctypes.c_void_p]
        is_window.restype = ctypes.c_int
        self.is_window = is_window

        load_cursor = user32.LoadCursorW
        load_cursor.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        load_cursor.restype = ctypes.c_void_p
        self.load_cursor = load_cursor

        set_cursor = user32.SetCursor
        set_cursor.argtypes = [ctypes.c_void_p]
        set_cursor.restype = ctypes.c_void_p
        self.set_cursor = set_cursor

        post_message = user32.PostMessageW
        post_message.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_ssize_t]
        post_message.restype = ctypes.c_int
        self.post_message = post_message

        self._cursor_handles: Dict[str, int] = {}
        self.ptr_size = ptr_size


_win: Optional[_Win32] = None


def _bindings() -> Optional[_Win32]:
    global _win
    if not available():
        return None
    if _win is None:
        try:
            _win = _Win32()
        except Exception as exc:  # pragma: no cover - platform dependent
            studio_log.LOG.warn(
                f"drag-drop bindings unavailable: {type(exc).__name__}: {exc}",
                source="studio",
            )
            return None
    return _win


def find_viewport_handle(title: str = "InspectStudio Studio") -> Optional[int]:
    """Locate the DPG viewport HWND by exact title, then by active window."""
    win = _bindings()
    if win is None:
        return None
    try:
        handle = win.find_window(None, title)
        if not handle or not win.is_window(handle):
            handle = win.active_window()
        return int(handle) if handle and win.is_window(handle) else None
    except Exception:  # pragma: no cover - platform dependent
        return None


class WinViewportHooks:
    """Owns the viewport WndProc subclass for the lifetime of the Studio."""

    def __init__(
        self,
        handle: int,
        callback: Callable[[Sequence[str]], None],
        cursor_provider: Optional[Callable[[], Optional[str]]] = None,
        wheel_callback: Optional[Callable[[float], None]] = None,
    ) -> None:
        self._handle = handle
        self._callback = callback
        self._cursor_provider = cursor_provider
        self._wheel_callback = wheel_callback
        self._previous: Optional[int] = None
        self._wndproc: Any = None
        self._installed = False

    @property
    def installed(self) -> bool:
        return self._installed

    def refresh_cursor(self) -> None:
        """Re-ask Windows for the cursor after the hover target changes.

        ``WM_SETCURSOR`` is only sent on pointer motion.  The workspace updates
        its hot separator from ``pump()`` (which also runs on layout changes),
        so without this nudge the arrow would linger until the next mouse move.
        """
        if not self._installed:
            return
        win = _bindings()
        if win is None:
            return
        try:
            # HTCLIENT=1 in lParam's low word; wParam carries the HWND.
            win.post_message(ctypes.c_void_p(self._handle), WM_SETCURSOR,
                             ctypes.c_void_p(self._handle), 1)
        except Exception:  # pragma: no cover - platform dependent
            pass

    def install(self) -> bool:
        win = _bindings()
        if win is None or not self._handle:
            return False
        try:
            handle = ctypes.c_void_p(self._handle)

            def _wndproc(hwnd: Any, msg: int, wparam: Any, lparam: Any) -> int:
                """Runs on the GUI thread; only records drop payloads."""
                if msg == WM_SETCURSOR and self._cursor_provider is not None:
                    try:
                        direction = self._cursor_provider()
                    except Exception:  # pragma: no cover - provider guard
                        direction = None
                    resource = _CURSORS.get(str(direction or ""))
                    if resource is not None:
                        try:
                            cursor = win._cursor_handles.get(direction)
                            if cursor is None:
                                cursor = int(win.load_cursor(
                                    None,
                                    ctypes.cast(ctypes.c_void_p(resource), ctypes.c_wchar_p),
                                ) or 0)
                                win._cursor_handles[direction] = cursor
                            if cursor:
                                win.set_cursor(ctypes.c_void_p(cursor))
                                return 0  # handled: do not let DPG reset it
                        except Exception:  # pragma: no cover - platform dependent
                            pass
                    # No override: forward so DPG keeps its own cursors.
                if msg == WM_MOUSEHWHEEL and self._wheel_callback is not None:
                    # Shift+wheel arrives on the horizontal axis.  DPG's wheel
                    # handler only reports the vertical one, so without this
                    # queue the camera zoom would die while Shift is held.
                    try:
                        notch = horizontal_wheel_notches(wparam)
                        if notch:
                            self._wheel_callback(notch)
                    except Exception:  # pragma: no cover - defensive
                        pass
                    # Forward so DPG keeps its own horizontal scrolling; its
                    # wheel handler never sees this axis, so no double zoom.
                if msg == WM_DROPFILES:
                    paths: List[str] = []
                    try:
                        drop = ctypes.c_void_p(int(wparam) if wparam else 0)
                        count = int(win.query_file(drop, _DROP_FILE_COUNT, None, 0))
                        # Bound the count: a corrupt HDROP must not hang the UI.
                        for index in range(min(max(count, 0), 256)):
                            needed = int(win.query_file(drop, index, None, 0))
                            if needed <= 0:
                                continue
                            buffer = ctypes.create_unicode_buffer(needed + 1)
                            win.query_file(drop, index, buffer, needed + 1)
                            paths.append(buffer.value)
                    except Exception as exc:  # pragma: no cover - platform dependent
                        studio_log.LOG.warn(
                            f"drag-drop read failed: {type(exc).__name__}: {exc}",
                            source="studio",
                        )
                    finally:
                        try:
                            win.finish(drop)
                        except Exception:  # pragma: no cover
                            pass
                    try:
                        self._callback(paths)
                    except Exception as exc:  # pragma: no cover - callback guard
                        studio_log.LOG.warn(
                            f"drag-drop callback failed: {type(exc).__name__}: {exc}",
                            source="studio",
                        )
                    return 0
                previous = self._previous or 0
                if previous:
                    return int(win.call_window_proc(
                        previous, hwnd, msg, wparam, lparam,
                    ))
                return 0

            self._wndproc = win.wndproc_type(_wndproc)
            self._previous = int(win.get_long_ptr(handle, GWLP_WNDPROC))
            if not self._previous:
                self._wndproc = None
                return False
            pointer = ctypes.cast(self._wndproc, ctypes.c_void_p).value
            if not win.set_long_ptr(handle, GWLP_WNDPROC, pointer):
                self._wndproc = None
                return False
            win.accept_files(handle, 1)
            self._installed = True
            studio_log.LOG.info(
                "窗口钩子已启用（拖入 STL/OBJ/PLY/STEP/IGES 导入；分隔条显示缩放光标）",
                source="studio",
            )
            return True
        except Exception as exc:  # pragma: no cover - platform dependent
            studio_log.LOG.warn(
                f"drag-drop install failed: {type(exc).__name__}: {exc}",
                source="studio",
            )
            self._wndproc = None
            return False

    def uninstall(self) -> None:
        win = _bindings()
        if not self._installed or win is None:
            return
        self._installed = False
        try:
            handle = ctypes.c_void_p(self._handle)
            win.accept_files(handle, 0)
            if self._previous:
                win.set_long_ptr(handle, GWLP_WNDPROC, self._previous)
        except Exception:  # pragma: no cover - teardown guard
            pass
        finally:
            self._wndproc = None
            self._previous = None


#: Backward-compatible name: the first release only installed the drop hook.
WinFileDrop = WinViewportHooks
