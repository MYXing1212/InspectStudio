# -*- coding: utf-8 -*-
"""面板控件随宽度拉伸 + Tracker 双相机放大显示的回归。

用户报告两个问题：

1. 右侧面板拉宽之后，控件仍按构建时算好的宽度紧靠左侧排列，右侧留白；
2. 双击 Tracker 缩略图放大到主画布时只显示被双击的那一半，且没有
   「标志点高亮 / 编号」开关，取消开关会退出放大。

本文件钉住三件事：``_sync_panel_widths`` 在每次 re-flow 时重算控件宽度；
Tracker 双击提升为左右双图合成（``_tracker_pair_image`` +
``_fit_image_to_canvas`` 等比居中）；覆盖层开关只重渲染、绝不退出放大，
唯一退出路径是再次双击 / Esc / 返回按钮。
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np

import sim.studio_gui as studio_gui
import sim.studio_state as studio_state
import sim.studio_view as studio_view_module


# ---------------------------------------------------------------------------
# fake workspace helpers
# ---------------------------------------------------------------------------
def _ws(**extra) -> studio_gui._StudioWorkspace:
    """A bare _StudioWorkspace with just the attributes these tests touch."""
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.state = studio_state.StudioState()
    ws.frames = {}
    ws.dpg = SimpleNamespace(configure_item=None, set_value=None)
    ws._panel_stretch = []
    ws._canvas_freeze = None
    ws._preview_focus = None
    ws._capture_view_active = False
    ws._canvas_scale = 1.0
    ws._canvas_fast = False
    ws._interact_until = 0.0
    ws._scene_dirty = False
    ws._status_hint = ""
    ws._geometry = lambda: SimpleNamespace(panel_w=800)
    ws._apply = lambda action: None
    ws._has_item = lambda tag: False
    ws._upload_canvas = lambda texture: None
    ws._refresh_labels = lambda: None
    ws._log_event = lambda *a, **k: None
    for key, value in extra.items():
        setattr(ws, key, value)
    return ws


# ---------------------------------------------------------------------------
# 面板控件拉伸
# ---------------------------------------------------------------------------
def test_form_row_registers_field_for_stretch():
    """_form_row 产出的字段必须登记进 _panel_stretch，re-flow 时重适配。"""
    source = inspect.getsource(studio_gui._StudioWorkspace._form_row)
    assert "_panel_stretch" in source
    assert '"field"' in source


def test_toggle_row_registers_switch_for_stretch():
    source = inspect.getsource(studio_gui._StudioWorkspace._toggle_row)
    assert "_panel_stretch" in source
    assert '"switch"' in source


def test_sync_panel_widths_refits_registered_items():
    """宽面板下字段宽度 = 行可用宽 - 标签列；开关占满剩余宽度。"""
    configured = {}

    def configure(item, **kwargs):
        configured[item] = kwargs

    ws = _ws()
    ws.dpg = SimpleNamespace(configure_item=configure, set_value=None)
    field, switch = object(), object()
    ws._panel_stretch = [(field, "field"), (switch, "switch")]
    ws._sync_panel_widths()
    label_w, field_w = ws._row_widths()
    assert configured[field]["width"] == field_w
    # the switch pill and its label column split the row; together (plus the
    # ~7 px item gap) they span the full usable width.
    available = 800 - 56
    label_col, switch_w = ws._switch_widths()
    assert configured[switch]["width"] == switch_w
    assert label_col + 7 + switch_w == available
    assert label_col > switch_w  # captions like "标志点识别 / 双目匹配" must fit


def test_sync_panel_widths_survives_stale_items():
    """已删除的控件配置失败必须被吞掉，绝不打断 re-flow。"""
    def configure(item, **kwargs):
        raise RuntimeError("stale item")

    ws = _ws()
    ws.dpg = SimpleNamespace(configure_item=configure, set_value=None)
    ws._panel_stretch = [(object(), "field")]
    ws._sync_panel_widths()  # must not raise


def test_layout_now_invokes_panel_width_sync():
    """_layout_now -> _apply_geometry -> _sync_panel_widths。"""
    source = inspect.getsource(studio_gui._StudioWorkspace._apply_geometry)
    assert "_sync_panel_widths()" in source


def test_inspector_switch_and_focus_registered():
    source = inspect.getsource(studio_gui._StudioWorkspace._build_planning_tab)
    # 可见性开关与聚焦按钮都进入拉伸登记
    assert source.count('_panel_stretch') >= 2


# ---------------------------------------------------------------------------
# Tracker 双相机合成
# ---------------------------------------------------------------------------
def _frame_pair():
    left = np.full((200, 400, 3), 200, dtype=np.uint8)
    right = np.full((200, 360, 3), 60, dtype=np.uint8)
    return left, right


def test_tracker_pair_image_joins_both_sides():
    """双击任一半，合成图必须同时包含左右两路画面。"""
    ws = _ws()
    left, right = _frame_pair()
    ws.frames = {"tracker_left": object(), "tracker_right": object()}
    ws._image_for_frame = lambda name, frame, mode, transform=False, overlay=True: (
        left if name == "tracker_left" else right
    )
    image = ws._tracker_pair_image()
    assert image is not None
    assert image.shape[0] == 200
    assert image.shape[1] == 400 + 360 + 6  # seam gap
    assert image[100, 10].tolist() == [200, 200, 200]      # left half
    assert image[100, 760].tolist() == [60, 60, 60]        # right half
    assert image[100, 403].tolist() == [0, 0, 0]           # dark seam


def test_tracker_pair_image_needs_at_least_one_frame():
    ws = _ws()
    assert ws._tracker_pair_image() is None


def test_fit_image_to_canvas_letterboxes_centred():
    ws = _ws()
    image = np.full((200, 400, 3), 128, dtype=np.uint8)
    canvas = ws._fit_image_to_canvas(image)
    assert canvas.shape == (studio_gui._SCENE_H, studio_gui._SCENE_W, 3)
    # scale = min(1440/400, 900/200) = 2.25 -> 900x450 centred
    assert canvas[225, 270].tolist() == [128, 128, 128]
    assert canvas[0, 0].tolist() == [0, 0, 0]
    assert canvas[-1, -1].tolist() == [0, 0, 0]


def test_focus_preview_tracker_promotes_pair():
    """双击 tracker_left 也要携带右相机画面，并标记 pair 契约。"""
    ws = _ws()
    left, right = _frame_pair()
    ws.frames = {"tracker_left": object(), "tracker_right": object()}

    def image_for(name, frame, mode, transform=False, overlay=True):
        return left if name == "tracker_left" else right

    ws._image_for_frame = image_for
    values = {}

    def set_value(tag, value):
        values[tag] = value

    ws.dpg = SimpleNamespace(configure_item=None, set_value=set_value)
    ws._focus_preview("tracker_left")
    freeze = ws._canvas_freeze
    assert freeze is not None
    assert freeze["pair"] is True
    assert freeze["source"] == "tracker_left"
    assert freeze["texture"].shape == (
        studio_gui._SCENE_H,
        studio_gui._SCENE_W,
        3,
    )
    assert "Tracker" in values["scene_hint"]


def test_focus_preview_single_feed_unchanged():
    ws = _ws()
    frame_img = np.full((480, 640, 3), 90, dtype=np.uint8)
    ws.frames = {"scanner_camera": object()}
    ws._image_for_frame = lambda name, frame, mode, transform=False, overlay=True: frame_img
    ws.dpg = SimpleNamespace(configure_item=None, set_value=lambda t, v: None)
    ws._focus_preview("scanner_camera")
    assert ws._canvas_freeze["pair"] is False


# ---------------------------------------------------------------------------
# 覆盖层开关：只重渲染，不退出放大
# ---------------------------------------------------------------------------
def test_toggle_freeze_overlay_rerenders_without_exit():
    ws = _ws()
    left, right = _frame_pair()
    ws.frames = {"tracker_left": object(), "tracker_right": object()}
    ws._image_for_frame = lambda name, frame, mode, transform=False, overlay=True: (
        left if name == "tracker_left" else right
    )
    ws.dpg = SimpleNamespace(configure_item=None, set_value=lambda t, v: None)
    ws._focus_preview("tracker_right")
    assert ws.state.show_detections is True
    actions = []

    def record_and_apply(action):
        actions.append(action)
        studio_state.apply_action(ws.state, action)

    ws._apply = record_and_apply
    uploads = []
    ws._upload_canvas = lambda texture: uploads.append(texture)
    ws._toggle_freeze_overlay("detections")
    assert actions == [{"kind": "detections", "value": False}]
    assert ws.state.show_detections is False
    # 放大显示没有被退出
    assert ws._canvas_freeze is not None
    assert ws._canvas_freeze["pair"] is True
    assert uploads, "重渲染后必须重新上传纹理"


def test_toggle_freeze_overlay_is_noop_without_freeze():
    ws = _ws()
    actions = []
    ws._apply = lambda action: actions.append(action)
    ws._toggle_freeze_overlay("detections")
    assert actions == []


def test_toggle_freeze_overlay_unknown_kind_ignored():
    ws = _ws()
    left, _right = _frame_pair()
    ws.frames = {"tracker_left": object(), "tracker_right": object()}
    ws._image_for_frame = lambda name, frame, mode, transform=False, overlay=True: left
    ws.dpg = SimpleNamespace(configure_item=None, set_value=lambda t, v: None)
    ws._focus_preview("tracker_left")
    actions = []
    ws._apply = lambda action: actions.append(action)
    ws._toggle_freeze_overlay("bogus")
    assert actions == []


def test_refresh_freeze_overlay_buttons_only_for_pair():
    ws = _ws()
    ws.state.show_detections = False
    # configure_item=None -> early return, but must not raise on pair=False
    ws._refresh_freeze_overlay_buttons()
    ws._canvas_freeze = {"pair": True}
    ws._refresh_freeze_overlay_buttons()  # still no raise


# ---------------------------------------------------------------------------
# 退出路径与胶囊接线
# ---------------------------------------------------------------------------
def test_second_double_click_exits_frozen_view():
    """再次双击 = 唯一手势退出路径；覆盖层开关不在此列。"""
    source = inspect.getsource(studio_gui._StudioWorkspace._pump_keys)
    assert "_return_to_3d_scene()" in source
    assert "A second double-click dismisses" in source


def test_pump_commands_route_freeze_toggles():
    source = inspect.getsource(studio_gui._StudioWorkspace._pump_commands)
    assert '"freeze_markers"' in source
    assert '"freeze_ids"' in source
    assert '_toggle_freeze_overlay("detections")' in source
    assert '_toggle_freeze_overlay("marker_ids")' in source


def test_freeze_bar_floats_over_the_canvas():
    """Tracker 覆盖层开关浮在显示区顶部（freeze_bar），不在底部胶囊里。"""
    source = inspect.getsource(studio_gui._StudioWorkspace._build_ui)
    assert '"freeze_bar"' in source
    assert '"btn_freeze_markers"' in source
    assert '"btn_freeze_ids"' in source
    assert 'self._queue_freeze_bar_command("freeze_markers")' in source
    # 不再塞进底部传输胶囊（那里只有站点播放与返回按钮）。
    capsule_start = source.index("transport_capsule")
    capsule_end = source.index("freeze_bar", capsule_start)
    assert "btn_freeze_markers" not in source[capsule_start:capsule_end]


def test_freeze_bar_positioning_pins_top_centre():
    source = inspect.getsource(studio_gui._StudioWorkspace._sync_freeze_bar)
    assert "img_origin" in source
    assert "+ 10" in source  # 顶部 10 px
    assert "image_w" in source


def test_sync_transport_delegates_freeze_bar():
    source = inspect.getsource(studio_gui._StudioWorkspace._sync_transport)
    assert "_sync_freeze_bar(" in source


def test_return_to_3d_hides_freeze_bar():
    source = inspect.getsource(studio_gui._StudioWorkspace._return_to_3d_scene)
    assert '"freeze_bar"' in source


def test_capture_result_hides_freeze_toggles():
    """捕获结果与 Tracker 放大互斥：显示捕获时必须收起覆盖层开关。"""
    source = inspect.getsource(studio_gui._StudioWorkspace._show_capture_result)
    assert "_refresh_freeze_overlay_buttons()" in source


def test_overlay_toggle_uses_state_actions():
    """开关走既有 detections / marker_ids action，工具栏复选框保持同源。"""
    state = studio_state.StudioState()
    studio_state.apply_action(state, {"kind": "detections", "value": False})
    assert state.show_detections is False
    studio_state.apply_action(state, {"kind": "marker_ids", "value": False})
    assert state.show_marker_ids is False


# ---------------------------------------------------------------------------
# 视图页去重复：场景树是图层显隐唯一入口
# ---------------------------------------------------------------------------
def test_view_tab_keeps_only_tree_unique_controls():
    """视图页不再有场景图层区；保留诊断着色 / Tracker 叠加 / 传感器预览。"""
    source = inspect.getsource(studio_gui._StudioWorkspace._build_view_tab)
    assert "sect_layers" not in source
    assert "layer_chk_" not in source
    assert "btn_layer_group_" not in source
    assert "sect_view_diag" in source
    assert "chk_scan_reason_colors" in source
    assert "sect_tracker" in source
    assert "sect_feeds" in source


def test_stretch_tag_map_covers_all_tabs():
    """每个页签都有进入拉伸登记的控件（规划/仿真/视图/取图/运动学）。"""
    kinds = set(studio_gui._PANEL_STRETCH_TAGS.values())
    assert {"field", "full", "half", "third", "quarter"} <= kinds
    source = inspect.getsource(studio_gui._StudioWorkspace._sync_panel_widths)
    assert "_PANEL_STRETCH_TAGS" in source


def test_sync_panel_widths_applies_tag_map():
    ws = _ws()
    configured = {}

    def configure(item, **kwargs):
        configured[item] = kwargs

    exists_fn = lambda tag: tag in ("sim_timeline", "btn_plan_play", "combo_sim_speed")
    ws.dpg = SimpleNamespace(
        configure_item=configure, set_value=None, does_item_exist=exists_fn
    )
    ws._sync_panel_widths()
    label_w, field_w = ws._row_widths()
    available = 800 - 56
    assert configured["sim_timeline"]["width"] == field_w
    assert configured["btn_plan_play"]["width"] == max(88, (available - 14) // 3)
    assert configured["combo_sim_speed"]["width"] == max(88, (available - 7) // 2)


def test_sync_panel_widths_tag_map_skips_missing_items():
    ws = _ws()

    def configure(item, **kwargs):
        raise RuntimeError("missing")

    ws.dpg = SimpleNamespace(
        configure_item=configure, set_value=None, does_item_exist=lambda tag: False
    )
    ws._sync_panel_widths()  # must not raise


# ---------------------------------------------------------------------------
# 层次感升级：分区标题带主题、仿真页分区块
# ---------------------------------------------------------------------------
def test_section_headers_carry_the_section_theme():
    source = inspect.getsource(studio_gui._StudioWorkspace._section)
    assert "studio_theme_section" in source


def test_section_theme_registered():
    source = inspect.getsource(studio_gui._StudioWorkspace._bind_state_themes)
    assert '"studio_theme_section"' in source


def test_simulation_tab_is_structured_into_sections():
    """仿真页从平铺列表改为「回放控制 / 位姿得分热图」两区块。"""
    source = inspect.getsource(studio_view_module.StudioViewMixin._build_simulation_tab)
    assert 'self._section("回放控制"' in source
    assert 'self._section("位姿得分热图"' in source
    assert "_hint_line" in source


def test_simulation_widgets_keep_their_tags():
    source = inspect.getsource(studio_view_module.StudioViewMixin._build_simulation_tab)
    for tag in (
        "btn_sim_play", "btn_sim_stop", "sim_timeline",
        "combo_sim_speed", "combo_sim_view", "chk_sim_loop",
        "score_strip_image",
    ):
        assert f'tag="{tag}"' in source, tag
