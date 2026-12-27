# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T74 -- missing PySide6/pyqtribbon must fall back to a *visible* classic window.

``run_studio`` used to create the borderless off-screen viewport (-8000,-8000)
whenever ``--studio`` was used without ``INSPECT_STUDIO_CLASSIC_UI=1``.  If
PySide6/pyqtribbon was not installed, ``_start_ribbon_shell`` returned None
and no replacement window was created: the process ran forever with its only
window at (-6400,-6400), so the launcher printed "Launching Ribbon workbench"
but no UI appeared.  The viewport mode must be chosen from the *real*
availability of the Qt shell, not from the environment variable alone.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim import studio_gui, studio_ribbon_qt  # noqa: E402


class _WorkspaceWithQueue:
    def _queue_command(self, command: str) -> None:  # pragma: no cover - marker
        pass


def test_ribbon_shell_ready_requires_qt_and_viewport_embedding(monkeypatch):
    monkeypatch.setattr(studio_ribbon_qt, "available", lambda: False)
    assert studio_gui._ribbon_shell_ready() is False

    monkeypatch.setattr(studio_ribbon_qt, "available", lambda: True)
    monkeypatch.setattr(
        studio_ribbon_qt.ViewportEmbedder, "supported", staticmethod(lambda: False)
    )
    assert studio_gui._ribbon_shell_ready() is False

    monkeypatch.setattr(
        studio_ribbon_qt.ViewportEmbedder, "supported", staticmethod(lambda: True)
    )
    assert studio_gui._ribbon_shell_ready() is True


def test_use_ribbon_shell_never_requests_an_unavailable_shell(monkeypatch):
    monkeypatch.delenv("INSPECT_STUDIO_CLASSIC_UI", raising=False)
    ws = _WorkspaceWithQueue()
    monkeypatch.setattr(studio_gui, "_ribbon_shell_ready", lambda: False)
    assert studio_gui._use_ribbon_shell(ws) is False
    monkeypatch.setattr(studio_gui, "_ribbon_shell_ready", lambda: True)
    assert studio_gui._use_ribbon_shell(ws) is True
    # No queue-command capability -> always classic.
    assert studio_gui._use_ribbon_shell(object()) is False
    # Explicit classic override wins even when Qt would be available.
    monkeypatch.setenv("INSPECT_STUDIO_CLASSIC_UI", "1")
    assert studio_gui._use_ribbon_shell(ws) is False


def test_fallback_reason_is_human_readable(monkeypatch):
    monkeypatch.setattr(studio_ribbon_qt, "available", lambda: False)
    monkeypatch.setattr(
        studio_ribbon_qt, "unavailable_reason", lambda: "ModuleNotFoundError: No module named 'PySide6'"
    )
    reason = studio_gui._ribbon_fallback_reason()
    assert "PySide6" in reason
    monkeypatch.setattr(studio_ribbon_qt, "available", lambda: True)
    monkeypatch.setattr(
        studio_ribbon_qt.ViewportEmbedder, "supported", staticmethod(lambda: False)
    )
    assert "embedding" in studio_gui._ribbon_fallback_reason()


def test_run_studio_chooses_the_viewport_mode_before_creating_it():
    """The off-screen viewport may only be created once Qt is known usable."""
    source = inspect.getsource(studio_gui.run_studio)
    use_at = source.index("use_ribbon_shell = _use_ribbon_shell(workspace)")
    create_at = source.index("dpg.create_viewport(")
    assert use_at < create_at, "viewport mode must be decided before create_viewport"
    assert "if requested_ribbon_shell and not use_ribbon_shell:" in source
    assert "使用可见的经典 DearPyGui 窗口" in source
    # Last-resort guard: if embedding still fails, make the off-screen
    # viewport visible instead of leaving an invisible process.
    assert "set_viewport_decorated(True)" in source
    assert "已将离屏视口恢复为可见经典窗口" in source
    # Classic branch still uses the normal visible title.
    classic_at = source.index('title="InspectStudio Studio"')
    assert classic_at > use_at


def test_classic_override_path_still_uses_classic_title():
    """When Qt is unavailable, the code path must hit the visible classic branch."""
    source = inspect.getsource(studio_gui.run_studio)
    classic_block = source[source.index("else:\n            dpg.create_viewport("):]
    classic_block = classic_block[: classic_block.index("dpg.setup_dearpygui()")]
    assert 'title="InspectStudio Studio"' in classic_block
    assert "resizable=True" in classic_block
    assert "_EMBEDDED_VIEWPORT_TITLE" not in classic_block
