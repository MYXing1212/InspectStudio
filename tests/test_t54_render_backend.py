# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T54: Filament backend selection for Open3D's offscreen renderer.

Open3D 0.20's Windows wheels default to Filament's Vulkan backend, whose
offscreen read-back returns black buffers after a few hundred frames on the
reference host.  ``sim/render_backend.py`` selects the OpenGL backend through
the exported ``EngineInstance::SelectBackend`` symbol before the engine is
created.  These tests pin the best-effort contract: opt-out env, non-Windows,
missing symbol, and a successful selection.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import render_backend  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_choice(monkeypatch):
    monkeypatch.setattr(render_backend, "_choice", None)
    monkeypatch.delenv(render_backend.BACKEND_ENV, raising=False)


def test_env_opt_out_keeps_the_default_backend(monkeypatch):
    monkeypatch.setenv(render_backend.BACKEND_ENV, "default")
    assert render_backend.select_opengl_backend() is False
    assert render_backend.backend() == "default"


def test_non_windows_keeps_the_default_backend(monkeypatch):
    monkeypatch.setattr(render_backend.sys, "platform", "linux")
    assert render_backend.select_opengl_backend() is False
    assert render_backend.backend() == "default"


def test_selection_is_cached(monkeypatch):
    monkeypatch.setattr(render_backend, "_choice", "opengl")
    assert render_backend.select_opengl_backend() is True
    assert render_backend.backend() == "opengl"


def test_missing_symbol_is_best_effort(monkeypatch):
    """Another Open3D build must never break startup."""
    monkeypatch.setattr(render_backend.sys, "platform", "win32")
    monkeypatch.setattr(render_backend.Path, "is_file", lambda self: True)
    monkeypatch.setattr(render_backend.ctypes, "CDLL", lambda _path: object())
    assert render_backend.select_opengl_backend() is False
    assert render_backend.backend() == "default"


def test_successful_selection_passes_k_opengl(monkeypatch):
    monkeypatch.setattr(render_backend.sys, "platform", "win32")
    monkeypatch.setattr(render_backend.Path, "is_file", lambda self: True)
    calls = []

    def _select(value):
        calls.append(value)

    _select.argtypes = None
    _select.restype = None

    class _Library:
        def __getattr__(self, name):
            assert name == render_backend._SELECT_BACKEND
            return _select

    monkeypatch.setattr(render_backend.ctypes, "CDLL", lambda _path: _Library())
    assert render_backend.select_opengl_backend() is True
    assert calls == [1], "RenderingType::kOpenGL == 1"
    assert render_backend.backend() == "opengl"
