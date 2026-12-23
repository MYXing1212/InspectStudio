"""Native Windows Explorer-style file-open dialog for the Studio import commands.

The DearPyGui stock dialog (bright blue title bar, grey buttons, no Quick
Access / address bar / search) and the earlier self-drawn browser both looked
foreign next to the workbench.  The three import commands -- workpiece, URDF
and plan result -- now call ``comdlg32.GetOpenFileNameW`` through :mod:`ctypes`
so the operator gets the standard Windows Explorer file picker: localized,
owner-modal, with the shell navigation pane, breadcrumb address bar and search
box, and without adding a third-party dependency.

The dialog is **never** opened from a DearPyGui callback.  ``GetOpenFileNameW``
runs its own modal message loop; invoking it while ``render_dearpygui_frame``
is on the stack would re-enter the renderer.  The workspace queues the request
in ``_pending_file_dialog`` and services it from ``pump()`` -- the main loop is
simply paused while the OS dialog owns input, which is also why mouse
interaction while the dialog is open cannot reach the main view.

On non-Windows platforms (or when ``comdlg32`` cannot be loaded) :func:`available`
is ``False`` and :func:`open_file` returns ``None``; the caller keeps its
DearPyGui fallback dialog in that case.
"""

from __future__ import annotations

import ctypes
import functools
import os
from typing import Iterable, Optional, Sequence, Tuple

__all__ = [
    "available",
    "build_filter",
    "open_file",
    "OPEN_FILENAME_FLAGS",
]

#: GetOpenFileName flags: Explorer-style, must exist, keep the process cwd
#: (relative asset paths in the app resolve against the repo root), hide the
#: read-only checkbox, allow resizing.
OFN_NOCHANGEDIR = 0x00000008
OFN_HIDEREADONLY = 0x00000004
OFN_PATHMUSTEXIST = 0x00000800
OFN_FILEMUSTEXIST = 0x00001000
OFN_EXPLORER = 0x00080000
OFN_ENABLESIZING = 0x00800000
OPEN_FILENAME_FLAGS = (
    OFN_EXPLORER
    | OFN_FILEMUSTEXIST
    | OFN_PATHMUSTEXIST
    | OFN_NOCHANGEDIR
    | OFN_HIDEREADONLY
    | OFN_ENABLESIZING
)

#: Maximum characters in the path buffer (unicode UTF-16 units).  Windows
#: extended-length paths fit comfortably; the plain MAX_PATH of 260 did not.
_FILE_BUFFER_CHARS = 32768


class _OpenFileNameW(ctypes.Structure):
    """Win32 ``OPENFILENAMEW`` (see commdlg.h).

    Pointer fields use :class:`ctypes.c_void_p` rather than ``c_wchar_p`` so
    the double-NUL-terminated filter string can be passed by address without
    relying on Python string -> ``c_wchar_p`` conversion semantics for
    embedded NULs.
    """

    _fields_ = [
        ("lStructSize", ctypes.c_uint32),
        ("hwndOwner", ctypes.c_void_p),
        ("hInstance", ctypes.c_void_p),
        ("lpstrFilter", ctypes.c_void_p),
        ("lpstrCustomFilter", ctypes.c_void_p),
        ("nMaxCustFilter", ctypes.c_uint32),
        ("nFilterIndex", ctypes.c_uint32),
        ("lpstrFile", ctypes.c_void_p),
        ("nMaxFile", ctypes.c_uint32),
        ("lpstrFileTitle", ctypes.c_void_p),
        ("nMaxFileTitle", ctypes.c_uint32),
        ("lpstrInitialDir", ctypes.c_void_p),
        ("lpstrTitle", ctypes.c_void_p),
        ("Flags", ctypes.c_uint32),
        ("nFileOffset", ctypes.c_uint16),
        ("nFileExtension", ctypes.c_uint16),
        ("lpstrDefExt", ctypes.c_void_p),
        ("lCustData", ctypes.c_ssize_t),
        ("lpfnHook", ctypes.c_void_p),
        ("lpTemplateName", ctypes.c_void_p),
        ("pvReserved", ctypes.c_void_p),
        ("dwReserved", ctypes.c_uint32),
        ("FlagsEx", ctypes.c_uint32),
    ]


@functools.lru_cache(maxsize=1)
def _get_open_file_name():
    """Bound ``GetOpenFileNameW`` or ``None`` when unavailable."""
    if os.name != "nt" or not hasattr(ctypes, "WinDLL"):
        return None
    try:
        lib = ctypes.WinDLL("comdlg32", use_last_error=True)
        func = lib.GetOpenFileNameW
        func.argtypes = [ctypes.c_void_p]
        func.restype = ctypes.c_int
        return func
    except (OSError, AttributeError):
        return None


def available() -> bool:
    """True when the native Explorer open dialog can be called."""
    return _get_open_file_name() is not None


def build_filter(filters: Iterable[Tuple[str, object]] = ()) -> str:
    """Builds the Win32 double-NUL-terminated filter string.

    ``filters`` is a sequence of ``(label, patterns)`` where ``patterns`` is
    either a semicolon separated string (``"*.stl;*.obj"``) or an iterable of
    patterns.  Returns ``"label\\0pattern\\0...\\0"``; ``open_file`` appends the
    final closing NUL via the wide buffer.
    """
    parts = []
    for entry in filters or ():
        label, patterns = entry
        if isinstance(patterns, str):
            pattern = patterns
        else:
            pattern = ";".join(str(item) for item in patterns)
        if not label and not pattern:
            continue
        parts.append(f"{label}\0{pattern}\0")
    return "".join(parts)


def _wide_buffer(text: str, capacity: Optional[int] = None):
    """Allocates a NUL-terminated UTF-16 ctypes buffer without truncation."""
    data = str(text or "")
    size = max(len(data) + 1, int(capacity or 0))
    buffer = (ctypes.c_wchar * size)()
    for index, char in enumerate(data):
        buffer[index] = char
    return buffer


def open_file(
    *,
    title: str = "打开文件",
    filters: Sequence[Tuple[str, object]] = (),
    initial_dir: Optional[str] = None,
    initial_name: str = "",
    owner_hwnd: Optional[int] = None,
) -> Optional[str]:
    """Shows the native Windows Explorer open dialog (modal to ``owner_hwnd``).

    Blocks until the operator confirms or cancels.  Returns the selected path
    (normalised), or ``None`` on cancel / when the native dialog is unavailable.
    """
    func = _get_open_file_name()
    if func is None:
        return None

    keep_alive = []
    filter_text = build_filter(filters)
    filter_buffer = _wide_buffer(filter_text) if filter_text else None
    if filter_buffer is not None:
        keep_alive.append(filter_buffer)
    file_buffer = _wide_buffer(initial_name, _FILE_BUFFER_CHARS)
    keep_alive.append(file_buffer)
    title_buffer = _wide_buffer(title)
    keep_alive.append(title_buffer)
    dir_buffer = None
    if initial_dir and os.path.isdir(initial_dir):
        dir_buffer = _wide_buffer(os.path.abspath(initial_dir))
        keep_alive.append(dir_buffer)

    ofn = _OpenFileNameW()
    ofn.lStructSize = ctypes.sizeof(_OpenFileNameW)
    ofn.hwndOwner = int(owner_hwnd) if owner_hwnd else None
    if filter_buffer is not None:
        ofn.lpstrFilter = ctypes.addressof(filter_buffer)
    ofn.nFilterIndex = 1
    ofn.lpstrFile = ctypes.addressof(file_buffer)
    ofn.nMaxFile = len(file_buffer)
    ofn.lpstrTitle = ctypes.addressof(title_buffer)
    if dir_buffer is not None:
        ofn.lpstrInitialDir = ctypes.addressof(dir_buffer)
    ofn.Flags = OPEN_FILENAME_FLAGS

    try:
        confirmed = int(func(ctypes.byref(ofn)))
    except Exception:  # pragma: no cover - defensive: never take the GUI down
        return None
    if not confirmed:
        return None
    chosen = ctypes.wstring_at(ctypes.addressof(file_buffer))
    chosen = str(chosen or "").strip()
    return os.path.normpath(chosen) if chosen else None
