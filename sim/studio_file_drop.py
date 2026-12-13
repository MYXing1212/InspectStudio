"""Windows file-drop bridge for the workspace viewport.

Why this exists
---------------
The audit (§6) asks the empty-state card to accept a workpiece dropped from
Explorer and to answer with a highlight.  DearPyGui 2.3.1 cannot deliver that
on its own: the shipped ``_dearpygui.pyd`` contains **no** ``DragAcceptFiles``,
``WM_DROPFILES`` or ``glfwSetDropCallback`` string, i.e. the backend neither
registers the window as a drop target nor forwards GLFW's drop event, and its
Python API only models *intra-app* drag payloads (``payload_type`` /
``drag_callback`` / ``drop_callback`` on items).  An OS drag therefore never
reaches Python.

The only path that does not fork or patch the vendor binary is the Win32 one:
mark the viewport HWND with ``DragAcceptFiles`` and subclass its window
procedure for exactly one message (``WM_DROPFILES``).  Every other message is
forwarded untouched through ``CallWindowProcW``, so GLFW keeps owning input,
sizing and painting.

Design notes
------------
* The hook is **fail-open**: :func:`install` returns ``False`` on any failure
  and the application simply keeps its button-only import path.  Nothing about
  the GUI depends on this module succeeding.
* The drop callback runs *on the render thread*, inside the message pump, so it
  must not touch DearPyGui.  Callers queue a command and act in ``pump()``,
  exactly like every other callback in this app.
* ``INSPECT_STUDIO_NO_FILE_DROP=1`` disables the bridge, for diagnosing a
  suspected interaction with a third-party shell extension.
"""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Any, Callable, List, Optional, Sequence

__all__ = ["install", "uninstall", "paths_from_hdrop", "supported", "WM_DROPFILES"]

#: ``WM_DROPFILES`` -- the only message this bridge consumes.
WM_DROPFILES = 0x0233
_GWLP_WNDPROC = -4
_DRAG_QUERY_FILES = 0xFFFFFFFF

_install_state: dict = {"hwnd": 0, "prev": 0, "proc": None, "api": None}


def supported() -> bool:
    """Whether the OS-level bridge can even be attempted here."""
    if not sys.platform.startswith("win"):
        return False
    flag = os.environ.get("INSPECT_STUDIO_NO_FILE_DROP", "").strip().lower()
    return flag not in ("1", "true", "yes", "on")


def _load_api() -> Any:
    """Binds the three Win32 entry points, or raises ``OSError``."""
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)

    user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowW.restype = wintypes.HWND
    user32.CallWindowProcW.argtypes = [
        ctypes.c_void_p,
        wintypes.HWND,
        ctypes.c_uint,
        ctypes.c_size_t,
        ctypes.c_ssize_t,
    ]
    user32.CallWindowProcW.restype = ctypes.c_ssize_t
    # DragAcceptFiles / DragQueryFileW / DragFinish all live in shell32, not
    # user32 -- asking user32 for them raises "function not found".
    shell32.DragAcceptFiles.argtypes = [wintypes.HWND, wintypes.BOOL]
    shell32.DragAcceptFiles.restype = None
    shell32.DragQueryFileW.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        wintypes.LPWSTR,
        ctypes.c_uint,
    ]
    shell32.DragQueryFileW.restype = ctypes.c_uint
    shell32.DragFinish.argtypes = [ctypes.c_void_p]
    shell32.DragFinish.restype = None

    # SetWindowLongPtrW only exists in the 64-bit user32; the 32-bit build
    # exports the unsuffixed name.
    setter = getattr(user32, "SetWindowLongPtrW", None) or getattr(
        user32, "SetWindowLongW"
    )
    setter.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
    setter.restype = ctypes.c_void_p
    return {"user32": user32, "shell32": shell32, "set_window_long": setter}


def paths_from_hdrop(hdrop: Any, shell32: Any = None) -> List[str]:
    """Reads the file list out of one ``HDROP`` handle.

    Pure enough to unit-test with a fake ``shell32``: no window, no message,
    no ``DragFinish`` (the caller owns the handle's lifetime).
    """
    api = shell32
    if api is None:
        api = _install_state.get("api", {}).get("shell32")
    if api is None:
        api = _load_api()["shell32"]
    try:
        count = int(api.DragQueryFileW(hdrop, _DRAG_QUERY_FILES, None, 0))
    except Exception:  # pragma: no cover - depends on the OS call
        return []
    paths: List[str] = []
    for index in range(max(0, count)):
        try:
            needed = int(api.DragQueryFileW(hdrop, index, None, 0))
        except Exception:  # pragma: no cover - depends on the OS call
            continue
        if needed <= 0:
            continue
        buffer = ctypes.create_unicode_buffer(needed + 1)
        try:
            written = int(api.DragQueryFileW(hdrop, index, buffer, needed + 1))
        except Exception:  # pragma: no cover - depends on the OS call
            continue
        if written > 0 and buffer.value:
            paths.append(str(buffer.value))
    return paths


def install(title: str, on_files: Callable[[Sequence[str]], None]) -> bool:
    """Registers ``title``'s window as a drop target.

    Returns ``True`` when the window procedure is now ours.  Any failure --
    non-Windows, missing window, refused subclass -- returns ``False`` and
    leaves the process exactly as it was.
    """
    if not supported():
        return False
    if _install_state.get("proc") is not None:
        uninstall()
    try:
        api = _load_api()
    except OSError:  # pragma: no cover - only on a broken Win32
        return False
    try:
        hwnd = api["user32"].FindWindowW(None, title)
    except Exception:  # pragma: no cover - depends on the OS call
        return False
    if not hwnd:
        return False

    from ctypes import wintypes

    proc_type = ctypes.WINFUNCTYPE(
        ctypes.c_ssize_t, wintypes.HWND, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t
    )
    user32 = api["user32"]
    shell32 = api["shell32"]
    previous: List[int] = [0]

    def _window_proc(hwnd_arg, msg, wparam, lparam):
        if msg == WM_DROPFILES:
            try:
                paths = paths_from_hdrop(wparam, shell32)
            except Exception:  # pragma: no cover - defensive
                paths = []
            finally:
                # The message owns the HDROP: freeing it here is mandatory and
                # must not be repeated by GLFW's own handler -- which is why
                # this branch returns without forwarding.
                try:
                    shell32.DragFinish(wparam)
                except Exception:  # pragma: no cover - defensive
                    pass
            if paths:
                try:
                    on_files(paths)
                except Exception:  # pragma: no cover - defensive
                    pass
            return 0
        try:
            return int(user32.CallWindowProcW(previous[0], hwnd_arg, msg, wparam, lparam))
        except Exception:  # pragma: no cover - defensive
            return 0

    proc = proc_type(_window_proc)
    try:
        shell32.DragAcceptFiles(hwnd, True)
        previous[0] = int(
            api["set_window_long"](hwnd, _GWLP_WNDPROC, ctypes.cast(proc, ctypes.c_void_p))
            or 0
        )
    except Exception:  # pragma: no cover - depends on the OS call
        try:
            shell32.DragAcceptFiles(hwnd, False)
        except Exception:
            pass
        return False
    if not previous[0]:
        try:
            shell32.DragAcceptFiles(hwnd, False)
        except Exception:
            pass
        return False
    _install_state.update(
        {"hwnd": int(hwnd), "prev": previous[0], "proc": proc, "api": api}
    )
    return True


def uninstall() -> None:
    """Restores the previous window procedure; safe to call twice."""
    state = _install_state
    api: Optional[dict] = state.get("api")
    proc = state.get("proc")
    if api is None or proc is None:
        return
    try:
        api["set_window_long"](
            state["hwnd"], _GWLP_WNDPROC, ctypes.c_void_p(int(state["prev"]))
        )
        api["shell32"].DragAcceptFiles(state["hwnd"], False)
    except Exception:  # pragma: no cover - depends on the OS call
        pass
    finally:
        state.update({"hwnd": 0, "prev": 0, "proc": None})
