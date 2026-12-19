# -*- coding: utf-8 -*-
"""Tracker 放大区覆盖层开关：点击开关不得退出放大视图。

DPG 的鼠标双击处理器注册在 viewport 作用域，无法区分「双击图片」和
「连点图片上方的覆盖层开关」。修复前连点「标志点 / 编号」会把
``reset_view_hit`` 送进场景处理器，pump() 判定指针仍在画布内，于是执行
``_return_to_3d_scene()``——用户看到的就是放大图闪回底部缩略图。
"""
from __future__ import annotations

import inspect
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui, studio_state  # noqa: E402


class _RectDpg:
    """最小 DPG 几何桩：子窗口位置 + 按钮 viewport 矩形。"""

    def __init__(self) -> None:
        self.positions = {"freeze_bar": (400, 60)}
        self.sizes = {"freeze_bar": (520, 56)}
        self.rects = {
            "btn_freeze_markers": (500, 70),
            "btn_freeze_ids": (690, 70),
        }
        self.button_sizes = {
            "btn_freeze_markers": (176, 36),
            "btn_freeze_ids": (150, 36),
        }

    def does_item_exist(self, _tag: Any) -> bool:
        return True

    def is_item_visible(self, _tag: Any) -> bool:
        return True

    def get_item_pos(self, tag: Any) -> list:
        return list(self.positions.get(tag, (0, 0)))

    def get_item_parent(self, _tag: Any) -> None:
        return None

    def get_item_rect_size(self, tag: Any) -> list:
        if tag in self.button_sizes:
            return list(self.button_sizes[tag])
        return list(self.sizes.get(tag, (0, 0)))

    def get_item_rect_min(self, tag: Any) -> list:
        return list(self.rects.get(tag, (0, 0)))


def _ws(dpg: Any = None) -> Any:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = dpg or _RectDpg()
    ws.state = studio_state.StudioState()
    return ws


def _armed_pump(ws: Any, exits: list) -> None:
    """把双击路由到「退出放大」路径，便于断言守卫是否拦住它。"""
    ws._pending_keys = ["reset_view_hit"]
    ws._pointer = lambda: (500.0, 200.0)
    ws._preview_at = lambda x, y: None
    ws._in_scene = lambda x, y: True
    ws._return_to_3d_scene = lambda: exits.append("exit")


def test_toggle_bar_owns_its_button_and_title_rects():
    ws = _ws()
    ws._canvas_freeze = {"pair": True}
    assert ws._canvas_overlay_at(510, 80) is True  # 标志点按钮
    assert ws._canvas_overlay_at(700, 80) is True  # 编号按钮
    assert ws._canvas_overlay_at(420, 70) is True  # 标题也在同一浮层上
    assert ws._canvas_overlay_at(950, 400) is False  # 画布其余部分照常响应
    ws._canvas_freeze = {"pair": False}
    assert ws._canvas_overlay_at(510, 80) is False


def test_second_click_on_a_toggle_keeps_the_enlarged_pair():
    """连点覆盖层开关产生的伪双击不得关闭放大画面。"""
    ws = _ws()
    ws._canvas_freeze = {"pair": True}
    exits: list = []
    _armed_pump(ws, exits)
    ws._pointer = lambda: (510.0, 80.0)
    ws._pump_keys()
    assert exits == []


def test_toggle_timestamp_guards_even_without_live_rects():
    """首帧 DPG 尚未布局浮层时，按钮时间戳仍能挡住伪双击。"""
    ws = _ws()
    ws._canvas_freeze = {"pair": True}
    ws._freeze_bar_click_t = time.monotonic()
    exits: list = []
    _armed_pump(ws, exits)
    ws._canvas_overlay_at = lambda x, y: False
    ws._pump_keys()
    assert exits == []


def test_real_double_click_on_picture_still_exits():
    """守卫不能吃掉真正的「再次双击退出」契约。"""
    ws = _ws()
    ws._canvas_freeze = {"pair": True}
    ws._freeze_bar_click_t = float("-inf")
    exits: list = []
    _armed_pump(ws, exits)
    ws._canvas_overlay_at = lambda x, y: False
    ws._pump_keys()
    assert exits == ["exit"]


def test_switch_callback_stamps_click_and_queues_command():
    ws = _ws()
    queued: list = []
    ws._queue_command = lambda command: queued.append(command)  # type: ignore[method-assign]
    before = time.monotonic()
    ws._queue_freeze_bar_command("freeze_markers")
    assert queued == ["freeze_markers"]
    assert before <= ws._freeze_bar_click_t <= time.monotonic()


def test_build_ui_routes_switches_through_the_guard():
    source = inspect.getsource(studio_gui._StudioWorkspace._build_ui)
    assert 'self._queue_freeze_bar_command("freeze_markers")' in source
    assert 'self._queue_freeze_bar_command("freeze_ids")' in source


def test_pump_keys_hit_tests_overlay_before_scene():
    source = inspect.getsource(studio_gui._StudioWorkspace._pump_keys)
    assert "self._canvas_overlay_at(pos[0], pos[1])" in source
    assert "_FREEZE_BAR_CLICK_GUARD_S" in source


# ---------------------------------------------------------------------------
# 真正漏掉的单击路径：_in_scene -> _ensure_3d_scene -> _return_to_3d_scene
# 双击守卫只挡 reset_view_hit；单击 / 拖拽 / 滚轮都经 _in_scene 退出放大。
# ---------------------------------------------------------------------------
def test_in_scene_rejects_toggle_bar_but_keeps_picture():
    ws = _ws()
    ws._canvas_freeze = {"pair": True}
    # 伪造场景矩形，令 _in_scene 的几何判定认为画面覆盖 (400..1000, 60..500)
    ws._scene_widget_rect = lambda: (400.0, 60.0, 600.0, 440.0)
    assert ws._in_scene(510, 80) is False   # 标志点按钮：不算场景
    assert ws._in_scene(700, 80) is False   # 编号按钮：不算场景
    assert ws._in_scene(900, 400) is True   # 画面其余部分：仍是场景


def test_single_click_on_toggle_does_not_leave_frozen_view():
    """单击浮层按钮（含其后的 pick）不得触发退出放大。"""
    ws = _ws()
    ws._canvas_freeze = {"pair": True}
    ws._scene_widget_rect = lambda: (400.0, 60.0, 600.0, 440.0)
    ws._pointer = lambda: (510.0, 80.0)
    ws._press_pos = (510.0, 80.0)
    ws._pick_pending = True
    exits: list = []
    ws._return_to_3d_scene = lambda: exits.append("exit")
    ws._pump_pick()
    assert exits == []


def test_single_click_on_picture_keeps_frozen_view():
    """新契约：只有再次双击 / Esc / 返回按钮才缩小，单击画面也不退出。"""
    ws = _ws()
    ws._canvas_freeze = {"pair": True}
    ws._scene_widget_rect = lambda: (400.0, 60.0, 600.0, 440.0)
    ws._pointer = lambda: (900.0, 400.0)
    ws._press_pos = (900.0, 400.0)
    ws._pick_pending = True
    ws._freeze_bar_click_t = float("-inf")
    exits: list = []
    ws._ensure_3d_scene = lambda: exits.append("ensure")
    ws._pump_pick()
    assert exits == []


def test_camera_gestures_never_leave_frozen_view():
    """拖拽与滚轮在冻结态下不得经 _ensure_3d_scene 退出放大。"""
    drag = inspect.getsource(studio_gui._StudioWorkspace._pump_drag)
    assert "if self._canvas_is_frozen():" in drag
    wheel = inspect.getsource(studio_gui._StudioWorkspace._pump_wheel)
    assert "if self._canvas_is_frozen():" in wheel
    pick = inspect.getsource(studio_gui._StudioWorkspace._pump_pick)
    assert "if self._canvas_is_frozen():" in pick


def test_in_scene_guards_every_camera_entry_point():
    """click / drag / wheel / double-click 统一经 _in_scene，守卫只写一处。"""
    source = inspect.getsource(studio_gui._StudioWorkspace._in_scene)
    assert "self._canvas_overlay_at(x, y)" in source
    for name in ("_pump_pick", "_pump_drag", "_pump_wheel"):
        body = inspect.getsource(getattr(studio_gui._StudioWorkspace, name))
        assert "_in_scene(" in body, name
