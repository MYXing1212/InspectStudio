# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T68 -- commands queued by buttons must actually run.

The 视图 page's 传感器预览 buttons ("Tracker 双目 / Scanner / 全部 / 收起全部"),
the dock header's 全开 / 收起 and the toolbar 预览 popup enqueue ``views:*``
through ``_queue_command`` (the deferred-command queue drained by
``_pump_commands``).  Only ``_pump_keys`` knew how to dispatch those actions,
so every one of those buttons silently did nothing.  ``_pump_commands`` now
forwards unhandled actions to the key dispatcher; these tests pin the routing
for all three families that were dropped (views, focus_preview, console/errors).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui  # noqa: E402


def _workspace() -> studio_gui._StudioWorkspace:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._pending_commands = []
    ws._pending_keys = []
    return ws


def test_views_commands_from_buttons_reach_the_preview_group_handler():
    ws = _workspace()
    seen: list = []
    ws._apply_preview_group = seen.append  # type: ignore[method-assign]
    for command in ("views:tracker", "views:scanner", "views:all", "views:none"):
        ws._queue_command(command)
    ws._pump_commands()
    assert seen == ["tracker", "scanner", "all", "none"]
    assert ws._pending_commands == []
    assert ws._pending_keys == []


def test_focus_preview_console_and_errors_commands_reach_their_handlers():
    ws = _workspace()
    seen: list = []
    ws._focus_preview = lambda name: seen.append(f"focus:{name}")  # type: ignore[method-assign]
    ws._toggle_console = lambda: seen.append("console")  # type: ignore[method-assign]
    ws._toggle_error_drawer = lambda: seen.append("errors")  # type: ignore[method-assign]
    for command in ("focus_preview:scanner_camera", "console", "errors"):
        ws._queue_command(command)
    ws._pump_commands()
    assert seen == ["focus:scanner_camera", "console", "errors"]


def test_key_queue_still_dispatches_the_views_commands():
    ws = _workspace()
    seen: list = []
    ws._apply_preview_group = seen.append  # type: ignore[method-assign]
    ws._pending_keys.extend(["views:all", "views:none"])
    ws._pump_keys()
    assert seen == ["all", "none"]


def test_forwarded_actions_run_exactly_once_per_command():
    ws = _workspace()
    seen: list = []
    ws._apply_preview_group = seen.append  # type: ignore[method-assign]
    ws._queue_command("views:tracker")
    ws._pump_keys()
    ws._pump_commands()
    assert seen == ["tracker"]
