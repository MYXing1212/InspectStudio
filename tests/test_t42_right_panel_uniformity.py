# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T42 -- one card language across the five right-panel steps.

The 2026-12-08 review compared the five tabs and found three different header
styles, four kinds of explanatory paragraph inside the body, and a pendant
whose uncapped height let the planning card scroll *under* it on a 1080p
client.  The rules this file pins:

* every card header is the same primitive (caption + ``?`` tooltip + state
  chip), so the tabs cannot drift apart again;
* prose that never changes lives in a tooltip -- only values that change with
  the scene stay on screen;
* the pendant and the task area are one budget that always sums to the panel,
  so no two blocks can be given overlapping space.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, List, Optional

import pytest

from sim import capture_workflow, studio_gui, studio_layout, studio_state, studio_ui


class _PanelDpg:
    """Records the widget tree closely enough to tell a body from a tooltip."""

    def __init__(self) -> None:
        self.values: Dict[str, Any] = {}
        self.config: Dict[str, Dict[str, Any]] = {}
        self.kwargs: Dict[str, Dict[str, Any]] = {}
        self.themes: Dict[str, str] = {}
        #: Every ``add_text`` call: ``(text, tag, inside_tooltip)``.
        self.texts: List[tuple] = []
        #: Every ``add_text`` that landed inside a tooltip context.
        self.tips: List[str] = []
        self._in_tip = False

    # -- lifecycle --------------------------------------------------------
    def does_item_exist(self, _tag: str) -> bool:
        return True

    def set_value(self, tag: str, value: Any) -> None:
        self.values[tag] = value

    def get_value(self, tag: str) -> Any:
        return self.values.get(tag)

    def configure_item(self, tag: str, **kwargs: Any) -> None:
        self.config.setdefault(tag, {}).update(kwargs)

    def bind_item_theme(self, tag: str, theme: str) -> None:
        self.themes[tag] = theme

    def show_item(self, _tag: str) -> None:
        pass

    def delete_item(self, _tag: str) -> None:
        pass

    # -- containers -------------------------------------------------------
    @contextmanager
    def _ctx(self, **_kwargs: Any):
        yield

    window = child_window = group = tab = file_dialog = collapsing_header = _ctx
    menu_bar = menu = tree_node = _ctx

    @contextmanager
    def tooltip(self, _item: Any = None):
        self._in_tip = True
        try:
            yield
        finally:
            self._in_tip = False

    # -- leaf widgets -----------------------------------------------------
    def add_text(self, text: str = "", **kwargs: Any) -> Any:
        self.texts.append((text, kwargs.get("tag"), self._in_tip))
        if self._in_tip:
            self.tips.append(text)
            return text
        tag = kwargs.get("tag")
        if tag:
            self.values[tag] = text
            self.kwargs[tag] = dict(kwargs)
        return text

    def _record(self, **kwargs: Any) -> Any:
        tag = kwargs.get("tag")
        if tag:
            self.kwargs[tag] = dict(kwargs)
        return tag or "item"

    def add_button(self, label: str = "", **kwargs: Any) -> Any:
        kwargs.setdefault("label", label)
        return self._record(**kwargs)

    def add_slider_float(self, **kwargs: Any) -> Any:
        return self._record(**kwargs)

    def add_input_float(self, **kwargs: Any) -> Any:
        return self._record(**kwargs)

    def add_input_int(self, **kwargs: Any) -> Any:
        return self._record(**kwargs)

    def add_combo(self, **kwargs: Any) -> Any:
        return self._record(**kwargs)

    def add_checkbox(self, label: str = "", **kwargs: Any) -> Any:
        kwargs.setdefault("label", label)
        return self._record(**kwargs)

    def add_spacer(self, **_kwargs: Any) -> None:
        pass

    def add_separator(self, **_kwargs: Any) -> None:
        pass

    def add_file_extension(self, *_args: Any, **_kwargs: Any) -> None:
        pass


def _workspace() -> Any:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _PanelDpg()
    ws.state = studio_state.StudioState()
    ws.payload = {}
    ws._replans = 0
    ws._current_step = "import"
    ws._joint_dock_open = True
    ws._diag_open = False
    ws._capture_selection = capture_workflow.CaptureSelection()
    ws._geo = studio_layout.compute_geometry(2400, 1300, chrome_h=180)
    return ws


# ---------------------------------------------------------------------------
# One header primitive
# ---------------------------------------------------------------------------
def test_every_step_card_header_offers_the_same_three_slots():
    ws = _workspace()
    for builder in (
        ws._build_import_step,
        ws._build_calibrate_step,
        ws._build_capture_tab,
        ws._build_planning_tab,
    ):
        ws.dpg.texts.clear()
        ws.dpg.tips.clear()
        builder()
        # A help glyph is the contract: every card either explains itself on
        # hover here, or it has no explanation to give.
        assert any(text == "?" for text, _tag, tip in ws.dpg.texts if not tip), (
            f"{builder.__name__} has a card without a help glyph"
        )
        assert ws.dpg.tips, f"{builder.__name__} dropped a tooltip on the floor"


def test_card_header_renders_title_help_and_state_in_one_row():
    ws = _workspace()
    ws._card_container("card_probe", show=True)
    ws._card_title(
        "探针", tip="解释", state="值", state_tag="probe_state", tone="ok"
    )
    assert ws.dpg.values["probe_state"] == "值"
    # The caption, the glyph and the state are three texts in the same header,
    # not three stacked paragraphs.
    captions = [text for text, _tag, tip in ws.dpg.texts if not tip]
    assert "探针" in captions and "?" in captions and "值" in captions
    assert "解释" in ws.dpg.tips


def test_step_cards_keep_only_values_not_standing_prose():
    """Sentences that never change are tooltips; measurements stay visible."""
    ws = _workspace()
    ws.dpg.texts.clear()
    ws._build_capture_tab()
    body = [text for text, _tag, tip in ws.dpg.texts if not tip]
    for sentence in (
        "选来源 → 定位 → 预览 → 捕获。取图只复制仿真结果，不会改动规划载荷。",
        "只显示与该来源相关的字段，其余字段不占位置。",
        "把该位姿应用到实时机械臂，预览才会跟着动。",
    ):
        assert sentence not in body, "prose still occupies a body row"
    # ... and the evidence line, which does change, is still a body row.
    assert any("有效点" in text for text in body)


# ---------------------------------------------------------------------------
# One budget
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("body_h", [320, 420, 488, 700, 1200, 1900])
@pytest.mark.parametrize("dof", [0, 6, 7])
def test_pendant_and_task_area_never_overlap(body_h, dof):
    pendant, task = studio_ui.panel_budget(body_h, dof, chrome=60)
    fixed = (
        studio_ui.STEP_BAR_H
        + studio_ui.STATUS_STRIP_H
        + studio_ui.DIAG_TOGGLE_H
        + studio_ui.ACTION_BAR_H
        + 60
    )
    space = max(0, body_h - fixed)
    assert pendant >= 0 and task >= 0
    # The two blocks are a partition of what is left, never more than that.
    assert pendant + task == space or space <= studio_ui.MIN_TASK_SCROLL_H
    if space > studio_ui.MIN_TASK_SCROLL_H:
        assert task >= studio_ui.MIN_TASK_SCROLL_H


def test_a_short_panel_collapses_the_pendant_instead_of_overlapping_the_card():
    """The 1080p + preview-dock case: 488 px of panel for ~700 px of children."""
    pendant, task = studio_ui.panel_budget(488, 6, chrome=60)
    assert pendant == 0 or pendant <= int(studio_ui.JOINT_DOCK_MAX_SHARE * 400)
    assert task > 0
    assert pendant + task <= 488


def test_collapsing_the_pendant_gives_every_pixel_back_to_the_cards():
    ws = _workspace()
    ws._geo = studio_layout.StudioGeometry(
        window_w=2400, window_h=1300, body_h=1200, scene_w=1500, tree_w=320,
        panel_w=450, image_w=1480, image_h=748,
    )
    ws._joint_dock_open = True
    ws._diag_open = False
    ws._joint_dof = lambda: 6  # type: ignore[assignment]
    open_h = ws._task_scroll_height(ws._geo, diag_open=False, joint_open=True)
    closed_h = ws._task_scroll_height(ws._geo, diag_open=False, joint_open=False)
    assert closed_h > open_h
    assert closed_h - open_h == ws._joint_dock_height(ws._geo, joint_open=True)
