"""Pytest bootstrap: make the CUDA runtime DLL discoverable before test imports.

``tests`` import ``inspect_core`` at module import time. When the extension is
built with ``USE_CUDA=ON`` it depends on ``cudart64_12.dll``, which Python 3.8+
does not resolve from ``PATH``. Importing the package registers the toolkit
``bin`` directory (kept out of the wheel for licence reasons).
"""

import inspect_studio  # noqa: F401  (registers CUDA DLL directories on Windows)
