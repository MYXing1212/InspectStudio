"""T48: Ribbon view-preset commands must keep their own preset.

Regression for "顶视 / 正视按钮没用": the old DPG toolbar built its callbacks
as ``lambda p=preset: self._preset(p)``.  DearPyGui counts parameters *with
defaults* when deciding how many arguments to pass, so the button's sender
(the tag) replaced ``preset`` and every view button fell back to iso.

The top chrome is now a Ribbon in the Qt shell (pyqtribbon).  Each command
button gets a zero-argument callback from ``StudioRibbonShell._emit_command``
that emits its Ribbon token (``preset:iso`` / ``preset:top`` /
``preset:front``); ``_run_ribbon_command`` dispatches the token to
``_preset(preset)``.  These tests pin both halves -- the callback takes no
argument a sender could replace, and each token reaches its own preset.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui, studio_ribbon_qt, studio_ui  # noqa: E402


class _FakeSignal:
    def __init__(self):
        self.emitted = []

    def emit(self, *args):
        self.emitted.append(args)


class _EmitHost:
    def __init__(self):
        self.command = _FakeSignal()


def _preset_callback(preset):
    host = _EmitHost()
    callback = studio_ribbon_qt.StudioRibbonShell._emit_command(
        host, f"preset:{preset}"
    )
    return host, callback


def _workspace_with_preset_recorder():
    ws = object.__new__(studio_gui._StudioWorkspace)
    seen = []
    ws._preset = seen.append
    return ws, seen


@pytest.mark.parametrize(
    ("label", "preset"),
    [("等轴", "iso"), ("顶视", "top"), ("正视", "front")],
)
def test_view_command_keeps_its_own_preset(label, preset):
    host, callback = _preset_callback(preset)
    assert callback is not None, f"{label} 按钮没有注册回调"

    # Zero-argument invocation, exactly how the Qt tool button calls it.
    callback()
    assert host.command.emitted == [(f"preset:{preset}",)], label

    ws, seen = _workspace_with_preset_recorder()
    ws._run_ribbon_command(host.command.emitted[0][0])
    assert seen == [preset], f"{label} 按钮被点后视角应为 {preset}，实际为 {seen}"


def test_view_button_callbacks_take_no_sender():
    """A positional parameter would let an injected sender replace the preset."""
    for preset in ("iso", "top", "front"):
        _host, callback = _preset_callback(preset)
        signature = inspect.signature(callback)
        assert not any(
            p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            for p in signature.parameters.values()
        ), f"{preset} 按钮回调声明了位置参数，sender 会覆盖预设视角"

    # The Ribbon data still points each view button at its own preset token.
    catalog = {
        item.tag: item.command
        for page in studio_ui.RIBBON_PAGES
        for group in page.groups
        for item in group.items
    }
    assert catalog["btn_tb_view_iso"] == "preset:iso"
    assert catalog["btn_tb_view_top"] == "preset:top"
    assert catalog["btn_tb_view_front"] == "preset:front"
