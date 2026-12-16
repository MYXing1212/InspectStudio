"""InspectStudio Python package.

T01 supplies the package skeleton and version metadata only. Configuration
loading, the offline CLI, Agent tool contracts, reporting and Open3D
visualization are delivered in T05; no planning logic lives in this package.

Importing this package also registers the CUDA runtime directory (when the
extension was built with ``USE_CUDA=ON``) so that ``import inspect_core`` can
resolve its dynamic ``cudart64_12.dll`` dependency. Python 3.8+ no longer
searches ``PATH`` for extension-module dependencies on Windows, and the wheel
must not bundle the proprietary runtime DLL (licence ledger), so the toolkit's
``bin`` directory is added via ``os.add_dll_directory`` instead.
"""

from __future__ import annotations

import os
import sys

__version__ = "0.1.0"
__all__ = ["__version__"]

# ``os.add_dll_directory`` removes the directory when the returned handle is
# closed, so keep every handle alive for the lifetime of the interpreter.
_CUDA_DLL_HANDLES: list[object] = []
_CUDA_DLL_DIRECTORIES: list[str] = []


def _cuda_bin_candidates() -> list[str]:
    """Returns candidate CUDA ``bin`` directories, most specific first."""
    candidates: list[str] = []
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        candidates.append(os.path.join(cuda_path, "bin"))
    # Some shells define CUDA_PATH to a versioned folder while the launcher
    # only sets CUDA_PATH_V12_8; inspect those as a fallback.
    for key in sorted(os.environ):
        if key.startswith("CUDA_PATH_V") and os.environ[key]:
            candidates.append(os.path.join(os.environ[key], "bin"))
    if os.name == "nt":
        # No hardcoded versions: scan the default toolkit root for any install.
        root = os.path.join(
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            "NVIDIA GPU Computing Toolkit",
            "CUDA",
        )
        if os.path.isdir(root):
            try:
                versions = sorted(os.listdir(root), reverse=True)
            except OSError:
                versions = []
            for version in versions:
                candidates.append(os.path.join(root, version, "bin"))
    seen: set[str] = set()
    ordered: list[str] = []
    for path in candidates:
        norm = os.path.normcase(os.path.normpath(path))
        if norm not in seen:
            seen.add(norm)
            ordered.append(path)
    return ordered


def register_cuda_dll_directories() -> list[str]:
    """Adds existing CUDA ``bin`` directories to the Windows DLL search path.

    Safe to call repeatedly and on non-Windows platforms. Returns the
    directories that were successfully registered by this call.
    """
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return []
    registered: list[str] = []
    for path in _cuda_bin_candidates():
        if not os.path.isdir(path):
            continue
        if path in _CUDA_DLL_DIRECTORIES:
            continue
        try:
            handle = os.add_dll_directory(path)
        except OSError:
            continue
        _CUDA_DLL_HANDLES.append(handle)
        _CUDA_DLL_DIRECTORIES.append(path)
        registered.append(path)
    return registered


register_cuda_dll_directories()
