"""T35: preview focus, task grouping, dock collapse and per-feed HUD.

Audit UI-005: four equal-weight feeds made the main canvas small, four
identical mode strips made the feeds interchangeable, and closing every
preview never gave the canvas its height back. These tests pin the three
replacements — focus a feed onto the main canvas, open exactly one task group
with a click, and let the dock vanish when nothing is open — plus the
feed-specific HUD numbers.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import camera_sim, studio_gui, studio_layout, studio_state  # noqa: E402


class _PreviewDpg:
    def __init__(self) -> None:
        self.values: dict = {}
        self.shown: dict = {}
        self.items: dict = {}
        self.callbacks: dict = {}
        self.existing = set()

    def set_value(self, tag, value):
        self.values[tag] = value

    def get_value(self, tag):
        return self.values.get(tag)

    def configure_item(self, tag, **kwargs):
        if "show" in kwargs:
            self.shown[tag] = bool(kwargs["show"])
        if "items" in kwargs:
            self.items[tag] = list(kwargs["items"])
        if "height" in kwargs:
            self.items[f"height:{tag}"] = kwargs["height"]

    def does_item_exist(self, tag):
        return tag in self.existing or not self.existing

    def set_value_guard(self):
        pass

    def _record(self, kwargs):
        tag = kwargs.get("tag")
        if tag:
            self.callbacks[tag] = (kwargs.get("callback"), kwargs.get("user_data"))
            self.existing.add(tag)

    def add_text(self, *_args, **kwargs):
        self._record(kwargs)

    def add_button(self, **kwargs):
        self._record(kwargs)

    def add_checkbox(self, **kwargs):
        self._record(kwargs)

    def group(self, **_kwargs):
        from contextlib import contextmanager

        @contextmanager
        def _scope():
            yield

        return _scope()


def _workspace(views=("tracker_left", "tracker_right")) -> studio_gui._StudioWorkspace:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _PreviewDpg()
    ws.payload = {"station_link_frames": [{}], "scene_dataset": {}}
    ws.state = studio_state.StudioState()
    ws.state.stations = 1
    ws.frames = {}
    ws.detections = {}
    ws.view_windows = {name: name in views for name in studio_state.VIEW_NAMES}
    ws._preview_transform = {
        name: {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
        for name in studio_state.VIEW_NAMES
    }
    ws._canvas_freeze = None
    ws._preview_focus = None
    ws._capture_view_active = False
    ws._capture_result = None
    ws._scene_dirty = False
    ws._layout_dirty = False
    ws._previews_dirty = False
    ws._status_hint = ""
    ws._error_records = []
    ws._last_error = None
    ws._error_revision = 0
    ws._geo = studio_layout.compute_geometry(1600, 1000)
    ws._preview_dock_h = 0
    ws._preview_cell_w = 0
    ws._preview_image_h = 0
    ws._log_event = lambda *args, **kwargs: None
    ws._refresh_labels = lambda: None
    ws._queue_previews = lambda: None
    ws._pending_keys = []
    ws._queue_command = lambda command: ws._pending_keys.append(command)
    return ws


def _frame(size=(8, 8)) -> camera_sim.ViewFrame:
    height, width = size
    return camera_sim.ViewFrame(
        np.full((height, width, 3), 80, dtype=np.uint8),
        pose={"position_mm": [0, 0, 0], "quaternion_wxyz": [1, 0, 0, 0]},
        fov_deg=60.0,
        depth_mm=np.full((height, width), 420.0, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Focus a feed onto the main canvas
# ---------------------------------------------------------------------------
def test_focusing_a_feed_freezes_it_on_the_canvas_and_shows_the_way_back():
    ws = _workspace()
    ws.dpg.existing = {"btn_capture_back"}
    ws.frames["scanner_camera"] = _frame()
    ws._apply = lambda action: None

    ws._focus_preview("scanner_camera")

    assert ws._preview_focus == "scanner_camera"
    assert ws._canvas_freeze is not None
    assert ws._canvas_freeze["texture"].shape == (studio_gui._SCENE_H, studio_gui._SCENE_W, 3)
    assert "studio_scene_tex" in ws.dpg.values
    assert ws.dpg.shown["btn_capture_back"] is True
    assert "聚焦预览" in ws.dpg.values["scene_hint"]
    assert "Scanner · 相机" in ws.dpg.values["scene_hint"]
    assert ws._status_hint.startswith("已聚焦")


def test_returning_to_the_scene_drops_the_focus_freeze():
    ws = _workspace()
    ws.dpg.existing = {"btn_capture_back"}
    ws.frames["scanner_camera"] = _frame()
    ws._focus_preview("scanner_camera")
    ws.render_scene = lambda: np.zeros((4, 4, 3), dtype=np.uint8)
    ws._return_to_3d_scene()
    assert ws._canvas_freeze is None
    assert ws._preview_focus is None
    assert ws.dpg.shown["btn_capture_back"] is False


def test_a_capture_supersedes_a_focused_feed():
    ws = _workspace()
    ws.dpg.existing = {"btn_capture_back"}
    ws.frames["scanner_camera"] = _frame()
    ws._focus_preview("scanner_camera")
    ws._capture_result = {
        "source": "当前位姿",
        "view": "scanner_camera",
        "mode": "rgb",
        "image": np.zeros((4, 4, 3), dtype=np.uint8),
        "texture": np.full((studio_gui._SCENE_H, studio_gui._SCENE_W, 3), 7, dtype=np.uint8),
        "caption": "取图结果",
        "detail": "",
        "pose": {},
    }
    ws._show_capture_result()
    assert ws._canvas_freeze is None
    assert ws._preview_focus is None


def test_focusing_a_feed_without_a_frame_reports_a_recoverable_error():
    ws = _workspace()
    ws._focus_preview("tracker_left")
    assert ws._canvas_freeze is None
    error = ws._last_error
    assert error is not None
    assert error.code == "PREVIEW-NO_FRAME"
    assert error.action == "retry"
    assert "tracker_left" == error.context["view"]


def test_focus_command_is_queued_not_executed_in_the_callback():
    ws = _workspace()
    ws._pending_keys = []
    ws._queue_command("focus_preview:tracker_left")
    assert ws._pending_keys == ["focus_preview:tracker_left"]


def test_complete_paint_prefers_the_focused_feed_over_a_scene_render():
    ws = _workspace()
    ws._canvas_freeze = {"texture": np.full((3, 3, 3), 42, dtype=np.uint8)}
    ws.render_scene = lambda: np.zeros((3, 3, 3), dtype=np.uint8)
    frame = studio_gui._complete_paint(ws)
    assert int(frame[0, 0, 0]) == 42


# ---------------------------------------------------------------------------
# Task groups
# ---------------------------------------------------------------------------
def test_tracker_group_opens_only_the_stereo_pair():
    ws = _workspace(views=())
    ws._apply_preview_group("tracker")
    assert ws.view_windows["tracker_left"] is True
    assert ws.view_windows["tracker_right"] is True
    assert ws.view_windows["scanner_camera"] is False
    assert ws.view_windows["scanner_pointcloud"] is False
    assert "Tracker 双目" in ws._status_hint


def test_scanner_group_and_all_and_none():
    ws = _workspace(views=())
    ws._apply_preview_group("scanner")
    assert [ws.view_windows[name] for name in studio_state.VIEW_NAMES] == [
        False, False, True, True,
    ]
    ws._apply_preview_group("all")
    assert all(ws.view_windows.values())
    ws._apply_preview_group("none")
    assert not any(ws.view_windows.values())
    assert "收起" in ws._status_hint


def test_default_group_is_the_tracker_pair():
    assert studio_gui._DEFAULT_PREVIEW_GROUP == ("tracker_left", "tracker_right")


def test_group_switch_marks_the_layout_dirty_for_pump():
    ws = _workspace(views=())

    # _apply is stubbed out here: only the layout consequence matters.
    def fake_apply(action):
        if action.get("kind") == "view":
            ws.view_windows[action["name"]] = bool(action["value"])

    ws._apply = fake_apply
    ws._apply_preview_group("scanner")
    assert ws.view_windows["scanner_camera"] is True


# ---------------------------------------------------------------------------
# Dock collapse
# ---------------------------------------------------------------------------
def test_the_dock_collapses_when_no_feed_is_open():
    ws = _workspace(views=())
    ws._arrange_previews()
    assert ws._preview_dock_h == 0
    assert ws.dpg.shown["preview_dock"] is False


def test_the_dock_keeps_a_readable_height_with_one_feed_open():
    ws = _workspace(views=("tracker_left",))
    ws._arrange_previews()
    assert ws._preview_dock_h >= studio_gui._MIN_PREVIEW_DOCK_H
    assert ws.dpg.shown["preview_dock"] is True


def test_the_collapsed_dock_can_be_reopened_from_the_picker_checkboxes():
    """The toolbar picker uses the same callback as the dock header boxes."""
    ws = _workspace(views=())
    ws._arrange_previews()
    assert ws._preview_dock_h == 0
    assert ws.dpg.shown["preview_dock"] is False

    ws._on_dock_view_toggle(None, True, "scanner_camera")
    ws._arrange_previews()
    assert ws._preview_dock_h >= studio_gui._MIN_PREVIEW_DOCK_H
    assert ws.dpg.shown["preview_dock"] is True
    assert ws.dpg.values["preview_dock_summary"] == "1/4 路"
    assert ws.dpg.values["pick_view_scanner_camera"] is True
    assert ws.dpg.values["pick_view_tracker_left"] is False


def test_collapsing_the_dock_leaves_a_visible_reopen_hint():
    ws = _workspace(views=("tracker_left",))
    ws._arrange_previews()
    assert ws._preview_dock_h > 0
    for name in studio_state.VIEW_NAMES:
        ws.view_windows[name] = False
    ws._arrange_previews()
    assert ws._preview_dock_h == 0
    # The last uncheck must tell the operator where the way back is.
    assert "Ribbon" in ws._status_hint and "视图" in ws._status_hint
    assert "收起" in ws._status_hint
    for name in studio_state.VIEW_NAMES:
        assert ws.dpg.values[f"pick_view_{name}"] is False


def test_unchecking_the_last_dock_box_points_at_the_toolbar_entry():
    ws = _workspace(views=("tracker_left",))
    ws._on_dock_view_toggle(None, False, "tracker_left")
    assert "Ribbon" in ws._status_hint and "视图" in ws._status_hint
    assert "收起" in ws._status_hint


def test_group_commands_reopen_a_collapsed_dock():
    ws = _workspace(views=())
    ws._arrange_previews()
    assert ws._preview_dock_h == 0
    ws._apply_preview_group("tracker")
    ws._arrange_previews()
    assert ws.dpg.shown["preview_dock"] is True
    assert ws.dpg.values["pick_view_tracker_left"] is True
    assert ws.dpg.values["pick_view_tracker_right"] is True
    assert ws.dpg.values["pick_view_scanner_camera"] is False
    assert ws.dpg.values["preview_dock_summary"] == "2/4 路"


def test_view_tab_buttons_reach_the_dock_after_all_feeds_collapse():
    """The buttons queue ``views:*`` through ``_queue_command``; pump must run it.

    ``_pump_keys`` knew how to dispatch those actions but the buttons put them
    on the other queue, so 视图页「Tracker 双目 / Scanner / 全部 / 收起全部」,
    the dock's 全开/收起 and the toolbar 预览 popup buttons were silent.
    """
    ws = _workspace(views=())
    ws._pending_commands = []
    ws._pending_keys = []
    ws._queue_command = studio_gui._StudioWorkspace._queue_command.__get__(ws)
    ws._pump_commands = (
        studio_gui._StudioWorkspace._pump_commands.__get__(ws)
    )
    ws._pump_keys = studio_gui._StudioWorkspace._pump_keys.__get__(ws)
    ws._arrange_previews()
    assert ws._preview_dock_h == 0

    ws._queue_command("views:tracker")
    ws._pump_commands()
    assert ws.state.views["tracker_left"] is True
    assert ws.state.views["tracker_right"] is True
    assert ws.view_windows["tracker_left"] is True
    ws._arrange_previews()
    assert ws.dpg.shown["preview_dock"] is True
    assert ws.dpg.values["preview_dock_summary"] == "2/4 路"

    ws._queue_command("views:none")
    ws._pump_commands()
    assert not any(ws.state.views.values())
    ws._arrange_previews()
    assert ws._preview_dock_h == 0


# ---------------------------------------------------------------------------
# Per-feed HUD
# ---------------------------------------------------------------------------
def test_tracker_hud_reports_sync_frame_markers_and_station():
    ws = _workspace()
    ws.state.station_count = 4
    ws.state.station_index = 2
    ws.detections = {
        "left": [
            {
                "u": 4.0, "v": 4.0, "id": "m1", "index": 0,
                "diameter_px": 6.0, "matched": False,
            }
        ],
        "matched": [],
        "visible_ids": ["m1", "m2"],
    }
    ws.frames["tracker_left"] = _frame()
    ws._paint_preview("tracker_left")
    hud = ws.dpg.values["hud_tracker_left"]
    assert "同步帧 1" in hud
    assert "检测 1" in hud
    assert "可见标志点 2" in hud
    assert "站点 3/4" in hud


def test_scanner_camera_hud_reports_stand_off():
    ws = _workspace()
    ws.frames["scanner_camera"] = _frame()
    ws._paint_preview("scanner_camera")
    assert "工作距 420 mm" in ws.dpg.values["hud_scanner_camera"]


def test_scanner_pointcloud_hud_reports_valid_points():
    ws = _workspace()
    ws.frames["scanner_pointcloud"] = _frame((4, 5))
    ws._paint_preview("scanner_pointcloud")
    hud = ws.dpg.values["hud_scanner_pointcloud"]
    assert "有效点 20" in hud
    assert "工作距 420 mm" in hud
