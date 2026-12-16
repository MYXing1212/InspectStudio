# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pick a reliable Filament backend for Open3D's offscreen renderer.

Why this exists
---------------
Open3D 0.20's Windows wheels build Filament with Vulkan as the default
backend.  On the reference machine (RTX 3060 Laptop, driver 595.97) the
Vulkan offscreen read-back is not reliable: a standalone probe that renders
40 boxes with a moving camera returned all-black buffers from read 169 of
600 on, and once the damage starts it never recovers inside that process.
That is the real cause of the "3D view turns into wireframe after a few
seconds" report -- the wireframe is only the last-resort fallback for a dead
read-back.

Filament's OpenGL backend does not have that defect: the same probe rendered
300 reads with 0 damaged frames.  Open3D's Python API does not bind
``EngineInstance::SelectBackend``, so this module calls the exported C++
symbol through ``ctypes`` *before* the first ``OffscreenRenderer`` is created.
It is best-effort: on another Open3D build (symbol missing) or another
platform it simply leaves the default backend alone.

Opt out with ``INSPECT_STUDIO_RENDER_BACKEND=default`` (or ``vulkan``).
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

__all__ = ["BACKEND_ENV", "backend", "select_opengl_backend"]

BACKEND_ENV = "INSPECT_STUDIO_RENDER_BACKEND"
#: MSVC mangled name of ``EngineInstance::SelectBackend(RenderingType)``
#: (static, returns void).  ``RenderingType`` is
#: ``{kDefault=0, kOpenGL=1, kVulkan=2, kMetal=3}`` (Renderer.h).
_SELECT_BACKEND = (
    "?SelectBackend@EngineInstance@rendering@visualization@open3d@@"
    "SAXW4RenderingType@234@@Z"
)
_OPENGL = 1
_choice: str | None = None


def _requested() -> str:
    return os.environ.get(BACKEND_ENV, "").strip().lower()


def backend() -> str:
    """Backend chosen by the last call: ``"opengl"``, ``"vulkan"`` or ``"default"``."""
    return _choice or "default"


def select_opengl_backend() -> bool:
    """Select Filament's OpenGL backend once, before any renderer exists.

    Returns True when OpenGL was selected.  Safe to call repeatedly and from
    any entry point; the engine is only touched by the first call.  Must run
    before the first ``OffscreenRenderer`` (or any other Filament user): the
    backend is read when the process-wide engine instance is created.
    """
    global _choice
    if _choice is not None:
        return _choice == "opengl"
    requested = _requested()
    if requested in ("default", "vulkan", "0", "off", "false"):
        _choice = "default"
        return False
    if sys.platform != "win32":
        _choice = "default"
        return False
    try:
        import open3d

        dll_path = Path(open3d.__file__).resolve().parent / "Open3D.dll"
        if not dll_path.is_file():
            _choice = "default"
            return False
        library = ctypes.CDLL(str(dll_path))
        function = getattr(library, _SELECT_BACKEND)
        function.argtypes = [ctypes.c_int]
        function.restype = None
        function(_OPENGL)
        _choice = "opengl"
        return True
    except Exception:  # pragma: no cover - another Open3D build / platform
        _choice = "default"
        return False
