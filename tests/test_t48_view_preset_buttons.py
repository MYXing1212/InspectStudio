"""T48: view preset buttons must keep their own preset when DPG calls them.

Regression for "顶视 / 正视按钮没用": the toolbar built its callbacks as
``lambda p=preset: self._preset(p)``. DearPyGui counts parameters *with
defaults* when deciding how many arguments to pass, so the button's sender
(the tag) replaced ``preset`` and every view button fell back to iso.

The test drives the real DearPyGui callback dispatcher: it captures the
callbacks registered by ``_build_toolbar`` and submits them through
``dpg.run_callbacks`` with a sender, exactly as a button click does.
"""

from __future__ import annotations

import contextlib
import sys
import types
from pathlib import Path

import dearpygui.dearpygui as dpg
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui  # noqa: E402


class _DpgStub:
    """Just enough DPG surface for _build_toolbar to register its widgets."""

    def __init__(self):
        self.buttons: dict[str, object] = {}

    def add_spacer(self, **_kwargs):
        return None

    def group(self, **_kwargs):
        return contextlib.nullcontext()

    def add_button(self, **kwargs):
        tag = kwargs.get("tag") or f"divider_{len(self.buttons)}"
        self.buttons[tag] = kwargs.get("callback")
        return tag

    def add_checkbox(self, **kwargs):
        return kwargs.get("tag")


def _toolbar_workspace():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _DpgStub()
    ws.state = types.SimpleNamespace(show_marker_ids=False)
    ws._apply_item_theme = lambda *_a, **_k: None
    ws._add_tip = lambda *_a, **_k: None
    seen: list[str] = []
    ws._preset = seen.append
    ws._build_toolbar()
    return ws, seen


@pytest.fixture(scope="module", autouse=True)
def _dpg_context():
    dpg.create_context()
    yield
    dpg.destroy_context()


@pytest.mark.parametrize(
    ("label", "preset"),
    [("等轴", "iso"), ("顶视", "top"), ("正视", "front")],
)
def test_view_button_click_keeps_its_own_preset(label, preset):
    ws, seen = _toolbar_workspace()
    callback = ws.dpg.buttons[f"btn_tb_view_{preset}"]
    assert callback is not None, f"{label} 按钮没有注册回调"

    # DPG passes sender/app_data/user_data to callbacks that declare
    # positional parameters. run_callbacks reproduces that dispatch path.
    dpg.run_callbacks([[callback, f"btn_tb_view_{preset}", None, None]])

    assert seen == [preset], f"{label} 按钮被点后视角应为 {preset}，实际为 {seen}"


def test_view_button_callbacks_take_no_sender():
    """A future ``lambda p=preset`` would silently reintroduce the bug."""
    import inspect

    ws, _seen = _toolbar_workspace()
    for preset in ("iso", "top", "front"):
        callback = ws.dpg.buttons[f"btn_tb_view_{preset}"]
        signature = inspect.signature(callback)
        assert not any(
            p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            for p in signature.parameters.values()
        ), f"{preset} 按钮回调声明了位置参数，DPG 会用 sender 覆盖它"
