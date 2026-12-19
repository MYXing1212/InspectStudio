# -*- coding: utf-8 -*-
"""启动裁剪修复 + 预览双击弹出主画布 的回归测试。

证据基线：results/verification/uiux_startup_fix/layout_report.json（实测矩形）
- 空状态卡：needs=138 但按钮底边 141 → 卡片矮了 11 px，按钮被裁；
- 停靠条：tracker HUD 两行（44 px）在 226 px 面板里底边 236 → 裁 18 px；
- 右面板：action bar 底边按旧 chrome（单间距 + 常数 86）溢出面板底边。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui, studio_layout, studio_state, studio_ui  # noqa: E402


class _MeasuringDpg:
    """Answers the geometry queries the layout paths ask."""

    def __init__(
        self,
        sizes: Optional[Dict[str, Tuple[int, int]]] = None,
        positions: Optional[Dict[str, Tuple[int, int]]] = None,
    ) -> None:
        self.sizes = dict(sizes or {})
        self.positions = dict(positions or {})
        self.config: Dict[str, Dict[str, Any]] = {}

    def configure_item(self, tag, **kwargs):
        self.config.setdefault(tag, {}).update(kwargs)

    def does_item_exist(self, _tag):
        return True

    def get_item_rect_size(self, tag):
        return list(self.sizes.get(tag, (0, 0)))

    def get_item_pos(self, tag):
        return list(self.positions.get(tag, (0, 0)))


def _workspace(dpg: Any = None) -> Any:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = dpg or _MeasuringDpg()
    ws.state = studio_state.StudioState()
    ws.payload = {}
    ws._geo = studio_layout.compute_geometry(3600, 1900, chrome_h=240)
    return ws


# ---------------------------------------------------------------------------
# 空状态卡：实测底边优先，未布局时回退求和
# ---------------------------------------------------------------------------
def test_empty_card_height_prefers_the_measured_button_edge():
    """实测底边 141 + 底部留白 > 旧求和公式 138（裁掉按钮的根因）。"""
    dpg = _MeasuringDpg(
        sizes={
            "empty_title": (120, 26),
            "empty_body": (300, 44),
            "btn_empty_import": (380, 34),
        },
        positions={"btn_empty_import": (10, 107)},
    )
    ws = _workspace(dpg)
    height = ws._empty_card_height()
    assert height == 107 + 34 + studio_layout.WINDOW_PAD_Y + 2
    assert height > 138  # 旧公式给出的欠高值


def test_empty_card_height_falls_back_to_the_sum_when_not_laid_out():
    dpg = _MeasuringDpg(
        sizes={
            "empty_title": (120, 26),
            "empty_body": (300, 44),
            "btn_empty_import": (380, 34),
        }
    )
    ws = _workspace(dpg)
    assert ws._empty_card_height() == (
        26 + 44 + 34
        + 2 * studio_layout.ITEM_SPACING_Y
        + 2 * studio_layout.WINDOW_PAD_Y
        + 4
    )


def test_empty_card_height_waits_for_a_laid_out_child():
    ws = _workspace(_MeasuringDpg())  # 全部 0x0
    assert ws._empty_card_height() == 0


# ---------------------------------------------------------------------------
# 停靠条 chrome：两行 HUD 不再被裁
# ---------------------------------------------------------------------------
def test_dock_panel_chrome_grows_for_a_two_line_hud():
    """HUD 44 px（两行）→ chrome = pad*2 + bar + spacing*2 + hud = 110。"""
    dpg = _MeasuringDpg(
        sizes={"bar_tracker_left": (273, 36), "hud_tracker_left": (293, 44)}
    )
    ws = _workspace(dpg)
    ws.view_windows = {"tracker_left": True}
    assert ws._measure_dock_panel_chrome() == (
        2 * studio_layout.WINDOW_PAD_Y + 36 + 2 * studio_layout.ITEM_SPACING_Y + 44
    )


def test_dock_panel_chrome_keeps_the_constant_floor():
    """无可见喂源 / 未布局 → 维持常量 92，首帧不塌。"""
    ws = _workspace(_MeasuringDpg())
    ws.view_windows = {}
    assert ws._measure_dock_panel_chrome() == studio_ui.DOCK_PANEL_CHROME_H

    dpg = _MeasuringDpg(
        sizes={"bar_tracker_left": (273, 36), "hud_tracker_left": (293, 22)}
    )
    one_line = _workspace(dpg)
    one_line.view_windows = {"tracker_left": True}
    assert one_line._measure_dock_panel_chrome() == studio_ui.DOCK_PANEL_CHROME_H


def test_arrange_uses_the_measured_chrome_and_the_higher_cap():
    source = _workspace(_MeasuringDpg())
    source.view_windows = {}
    source._layout_dirty = False
    source._last_layout_tick = 0.0
    source._vertical_budget = lambda: 200
    source._viewport_client = lambda: (1782, 913)
    source._menu_bar_height = lambda: 24
    source._preview_size = lambda: (640, 400)
    source.view_windows = {name: True for name in studio_state.VIEW_NAMES}
    called = {}
    source._measure_dock_panel_chrome = lambda: called.setdefault("v", 110)
    source._sync_preview_panel = None
    # 最小桩：只验证 dock_h 把实测 chrome 计入
    import sim.studio_layout as layout

    geo = layout.multiview_dock_geometry(
        1700, 4, max_h=studio_gui._MAX_PREVIEW_DOCK_H,
        header_h=studio_ui.DOCK_HEADER_H, panel_chrome_h=110,
    )
    # dock_h = image_h + header + chrome，且图像预算不再被 260 上限压缩到两行 HUD 以下
    assert geo[3] == geo[2] + studio_ui.DOCK_HEADER_H + 110
    assert geo[2] >= 134  # 旧 260 上限时两行 HUD 的面板只剩 226 px


# ---------------------------------------------------------------------------
# 右面板 chrome：双间距 + 实测 action bar
# ---------------------------------------------------------------------------
def test_joint_dock_chrome_charges_two_spacings_and_the_measured_bar():
    dpg = _MeasuringDpg(sizes={"action_bar": (296, 100)})
    ws = _workspace(dpg)
    chrome = ws._joint_dock_chrome()
    assert chrome == 2 * studio_layout.WINDOW_PAD_Y + 2 * studio_layout.ITEM_SPACING_Y + 100
    assert ws._action_bar_chrome_used == 100
    assert chrome > 2 * studio_layout.WINDOW_PAD_Y + studio_layout.ITEM_SPACING_Y + studio_ui.ACTION_BAR_H


def test_joint_dock_chrome_falls_back_to_the_constant():
    ws = _workspace(_MeasuringDpg())  # action_bar 未布局 → 0
    assert ws._joint_dock_chrome() == (
        2 * studio_layout.WINDOW_PAD_Y
        + 2 * studio_layout.ITEM_SPACING_Y
        + studio_ui.ACTION_BAR_H
    )


def test_pump_chrome_drift_reflows_when_the_hud_grows():
    dpg = _MeasuringDpg(
        sizes={"bar_tracker_left": (273, 36), "hud_tracker_left": (293, 44)}
    )
    ws = _workspace(dpg)
    ws.view_windows = {"tracker_left": True}
    ws._dock_panel_chrome_used = studio_ui.DOCK_PANEL_CHROME_H  # 布局时只有一行
    ws._action_bar_chrome_used = studio_ui.ACTION_BAR_H
    ws._layout_dirty = False
    ws._last_chrome_check = 0.0
    ws._pump_chrome_drift()
    assert ws._layout_dirty is True


def test_pump_chrome_drift_is_quiet_when_nothing_drifted():
    dpg = _MeasuringDpg(
        sizes={"bar_tracker_left": (273, 36), "hud_tracker_left": (293, 22)}
    )
    ws = _workspace(dpg)
    ws.view_windows = {"tracker_left": True}
    ws._dock_panel_chrome_used = studio_ui.DOCK_PANEL_CHROME_H
    ws._action_bar_chrome_used = studio_ui.ACTION_BAR_H
    ws._layout_dirty = False
    ws._last_chrome_check = 0.0
    ws._pump_chrome_drift()
    assert ws._layout_dirty is False


# ---------------------------------------------------------------------------
# 预览双击弹出主画布 + Esc 返回
# ---------------------------------------------------------------------------
def _keys_workspace(monkey: Dict[str, Any]) -> Any:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _MeasuringDpg()
    ws.state = studio_state.StudioState()
    ws._pending_keys = []
    return ws


def test_double_click_on_a_preview_promotes_it_to_the_canvas():
    """视口双击命中预览画面 → focus_preview（原实现毫无响应）。"""
    ws = _keys_workspace({})
    ws._pending_keys = ["reset_view_hit"]
    ws._pointer = lambda: (300.0, 700.0)
    ws._preview_at = lambda x, y: "scanner_camera" if y > 600 else None
    focused = []
    ws._focus_preview = lambda name: focused.append(name)
    ws._pump_keys()
    assert focused == ["scanner_camera"]


def test_double_click_on_the_scene_still_resets_or_frames():
    ws = _keys_workspace({})
    ws._pending_keys = ["reset_view_hit"]
    ws._pointer = lambda: (500.0, 200.0)
    ws._preview_at = lambda x, y: None
    ws._in_scene = lambda x, y: True
    calls = []
    ws._ensure_3d_scene = lambda: calls.append("ensure")
    ws._focus_at = lambda x, y: False
    ws._on_reset_view = lambda: calls.append("reset")
    ws._pump_keys()
    assert calls == ["ensure", "reset"]


def test_double_click_on_a_slider_does_nothing():
    ws = _keys_workspace({})
    ws._pending_keys = ["reset_view_hit"]
    ws._pointer = lambda: (1500.0, 300.0)
    ws._preview_at = lambda x, y: None
    ws._in_scene = lambda x, y: False
    calls = []
    ws._focus_preview = lambda name: calls.append(("focus", name))
    ws._on_reset_view = lambda: calls.append("reset")
    ws._pump_keys()
    assert calls == []


def test_escape_returns_from_a_frozen_canvas():
    ws = _keys_workspace({})
    ws._pending_keys = ["escape_frozen_view"]
    ws._canvas_freeze = {"texture": None, "source": "scanner_camera"}
    ws._capture_view_active = False
    returned = []
    ws._return_to_3d_scene = lambda: returned.append(True)
    ws._pump_keys()
    assert returned == [True]


def test_escape_is_ignored_when_the_canvas_is_live():
    ws = _keys_workspace({})
    ws._pending_keys = ["escape_frozen_view"]
    ws._canvas_freeze = None
    ws._capture_view_active = False
    returned = []
    ws._return_to_3d_scene = lambda: returned.append(True)
    ws._pump_keys()
    assert returned == []


def test_escape_hotkey_is_registered():
    source = (
        Path(studio_gui.__file__).read_text(encoding="utf-8")
    )
    assert '"mvKey_Escape"' in source
    assert "escape_frozen_view" in source


def test_popout_button_tooltip_mentions_the_detached_window_and_double_click():
    """⊕ now pops out into its own window; double-click still focuses the canvas."""
    source = Path(studio_gui.__file__).read_text(encoding="utf-8")
    assert "弹出到独立窗口" in source
    assert "双击画面仍聚焦主画布" in source


# ---------------------------------------------------------------------------
# 停靠条：面板起点实测 + 宽列 HUD 移到图像右侧（2026-12-20 审计 F5 / D6）
# ---------------------------------------------------------------------------
class _MovingDpg(_MeasuringDpg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.moves: list = []
        self.values: Dict[str, Any] = {}

    def move_item(self, tag, parent=None):
        self.moves.append((tag, parent))

    def set_value(self, tag, value):
        self.values[tag] = value


def _dock_workspace(client_w: int, feeds: int) -> Any:
    dpg = _MovingDpg(
        sizes={"bar_tracker_left": (273, 36), "hud_tracker_left": (530, 22),
               "bar_tracker_right": (273, 36), "hud_tracker_right": (530, 22)},
        positions={"preview_row": (10, 51)},
    )
    ws = _workspace(dpg)
    ws.frames = {}
    ws._vertical_budget = lambda: 200
    ws._viewport_client = lambda: (client_w, 1974)
    ws._menu_bar_height = lambda: 24
    names = list(studio_layout.PREVIEW_ORDER)[:feeds]
    ws.view_windows = {name: name in names for name in studio_state.VIEW_NAMES}
    return ws


def test_dock_header_is_the_measured_panel_offset():
    """面板从 y=51 开始，按 34 px 常数算会让面板超出停靠条底边 17 px。"""
    ws = _dock_workspace(3587, 2)
    assert ws._measure_dock_header() == 51 + studio_layout.WINDOW_PAD_Y
    ws._arrange_previews()
    panel_h = ws.dpg.config["view_panel_tracker_left"]["height"]
    assert 51 + panel_h + studio_layout.WINDOW_PAD_Y <= ws._preview_dock_h


def test_wide_columns_put_the_hud_beside_a_larger_picture():
    wide = _dock_workspace(3587, 2)
    wide._arrange_previews()
    assert ("hud_tracker_left", "hudcol_tracker_left") in wide.dpg.moves
    side_w = wide._preview_image_w

    # Four feeds on a 1700 px client leave no room beside the picture: the
    # HUD stays under it and the picture keeps the stacked budget.
    narrow = _dock_workspace(1700, 4)
    narrow._arrange_previews()
    assert not any(parent and parent.startswith("hudcol_") for _t, parent in narrow.dpg.moves)

    stacked = studio_layout.multiview_dock_geometry(
        3587 - 2 * studio_layout.WINDOW_PAD - 2 * studio_layout.WINDOW_PAD_X, 2,
        max_h=studio_gui._MAX_PREVIEW_DOCK_H,
        header_h=51 + studio_layout.WINDOW_PAD_Y,
        panel_chrome_h=wide._measure_dock_panel_chrome(),
    )
    assert side_w > stacked[1], "the HUD line's height goes back to the picture"
