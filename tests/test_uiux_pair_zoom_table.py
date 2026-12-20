# -*- coding: utf-8 -*-
"""Tracker 放大区：鼠标中心同步缩放 + 标志点重绘 + 单一匹配点表格。

验收契约：
1. 滚轮以光标所在的画布像素为中心放缩，左右两路共享同一 zoom/pan；
2. 放大后标志点的圆环 / 编号按新比例重投影，字号保持可读（不是放大位图）；
3. 两侧图像底部各一份的「匹配: m0,m1,...」文本行移除，改为图像下方**一份**
   带配色的表格；表格「序号」与「标志点编号」用不同颜色，避免混淆。
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from sim import camera_sim, pair_zoom, preview_transform, studio_gui, studio_state, studio_ui

SCREEN_W, SCREEN_H = studio_gui._SCENE_W, studio_gui._SCENE_H


# ---------------------------------------------------------------------------
# 纯几何：以光标为中心缩放
# ---------------------------------------------------------------------------
def test_zoom_at_point_keeps_cursor_pixel_fixed():
    u, v = 1080.0, 240.0
    zoom, px, py = pair_zoom.zoom_at_point(1.0, 0.0, 0.0, 2.0, u, v, SCREEN_W, SCREEN_H)
    assert zoom == pytest.approx(2.0)
    assert pair_zoom.point_to_canvas(u, v, zoom, px, py, SCREEN_W, SCREEN_H) == pytest.approx((u, v))

    # 连续多档仍锁定同一像素
    z2, px2, py2 = pair_zoom.zoom_at_point(zoom, px, py, 1.5, u, v, SCREEN_W, SCREEN_H)
    assert pair_zoom.point_to_canvas(u, v, z2, px2, py2, SCREEN_W, SCREEN_H) == pytest.approx((u, v))


def test_zoom_at_point_clamps_and_zooms_out():
    zoom, px, py = pair_zoom.zoom_at_point(1.0, 0.0, 0.0, 100.0, 10.0, 10.0, SCREEN_W, SCREEN_H)
    assert zoom == pytest.approx(pair_zoom.ZOOM_MAX)
    px, py = preview_transform.clamp_preview_pan(zoom, px, py, SCREEN_W, SCREEN_H)
    assert abs(px) <= abs(zoom - 1.0) * SCREEN_W / 2.0 + 1e-6

    z_out, _, _ = pair_zoom.zoom_at_point(2.0, 0.0, 0.0, 1.0 / 1.1, 700.0, 450.0,
                                         SCREEN_W, SCREEN_H)
    assert z_out < 2.0 and z_out >= pair_zoom.ZOOM_MIN


def test_point_to_canvas_matches_apply_zoom_pan():
    """重投影的闭式解必须与像素变换一致，否则标记会漂离特征。"""
    src = np.zeros((40, 60, 3), dtype=np.uint8)
    src[20, 30] = 255
    z, px, py = 2.0, 8.0, -6.0
    out = preview_transform.apply_zoom_pan(src, z, px, py, out_w=60, out_h=40)
    ys, xs = np.nonzero(out[:, :, 0])
    assert len(xs) >= 1
    cx, cy = pair_zoom.point_to_canvas(30.0, 20.0, z, px, py, 60, 40)
    assert abs(cx - xs.mean()) <= 1.5
    assert abs(cy - ys.mean()) <= 1.5


# ---------------------------------------------------------------------------
# 纯几何：匹配点表格数据
# ---------------------------------------------------------------------------
def test_matched_rows_emit_one_row_per_marker():
    detections = {
        "left": [
            {"id": "cage_m0", "index": 3}, {"id": "cage_m1", "index": 4},
        ],
        "right": [
            {"id": "cage_m0", "index": 9}, {"id": "cage_m1", "index": 10},
        ],
    }
    rows = pair_zoom.matched_rows(["cage_m0", "cage_m1"], detections)
    assert [r["seq"] for r in rows] == [1, 2]
    assert [r["marker"] for r in rows] == ["m0", "m1"]
    assert rows[0]["left"] == 3 and rows[0]["right"] == 9
    assert len(rows) == 2, "左右同号只出一份，不再重复一行"


def test_overlay_points_reproject_to_canvas_and_mark_matched():
    img = np.zeros((200, 400, 3), dtype=np.uint8)
    layout = pair_zoom.pair_layout([img, img])
    fit = pair_zoom.fit_layout(int(layout["total_width"]), 200, SCREEN_W, SCREEN_H)
    dets = [{"id": "cage_m0", "index": 2, "u": 100.0, "v": 80.0, "diameter_px": 14.0}]
    base = pair_zoom.overlay_points(dets, ["cage_m0"], layout, fit, "left", 1.0, 0.0, 0.0)
    zoomed = pair_zoom.overlay_points(dets, ["cage_m0"], layout, fit, "left", 3.0, 0.0, 0.0)
    assert len(base) == len(zoomed) == 1
    assert base[0]["matched"] is True
    assert zoomed[0]["radius"] == pytest.approx(base[0]["radius"] * 3.0), (
        "放大后圆环半径必须跟随画面比例，否则框不住放大的标志点"
    )
    assert zoomed[0]["x"] != pytest.approx(base[0]["x"]) or zoomed[0]["y"] != pytest.approx(base[0]["y"])


def test_overlay_detections_draws_without_hud_footer():
    img = np.zeros((200, 400, 3), dtype=np.uint8)
    points = [{"x": 100.0, "y": 80.0, "radius": 8.0,
               "label": "m0", "index": 2, "matched": True}]
    out = camera_sim.overlay_markers(img, points, show_ids=True)
    assert not np.array_equal(out, img)
    assert camera_sim.overlay_markers(img, points, show_markers=False).tolist() == img.tolist()


# ---------------------------------------------------------------------------
# GUI 接线
# ---------------------------------------------------------------------------
def _ws(**extra):
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.state = studio_state.StudioState()
    ws.frames = {}
    ws.detections = {}
    ws._canvas_freeze = None
    ws._pair_zoom = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
    ws._pair_layout = {}
    ws._pair_fit = {}
    ws._matched_row_tags = []
    ws._matched_table_key = None
    ws._scene_image_h = 600
    ws._scene_dirty = False
    ws._interact_until = 0.0
    ws._canvas_scale = 1.0
    ws._canvas_fast = False
    ws._geometry = lambda: SimpleNamespace(image_w=1000, image_h=600)
    ws._scene_widget_rect = lambda: (100.0, 40.0, 1000.0, 600.0)
    ws._upload_canvas = lambda texture: None
    ws._refresh_labels = lambda: None
    ws._refresh_freeze_overlay_buttons = lambda: None
    ws._has_item = lambda tag: False
    ws._log_event = lambda *a, **k: None
    ws.dpg = SimpleNamespace(configure_item=None, set_value=lambda tag, value: None,
                             does_item_exist=lambda tag: False, delete_item=None,
                             table_row=None, add_text=None)
    for key, value in extra.items():
        setattr(ws, key, value)
    return ws


def test_wheel_routes_frozen_pair_to_zoom_not_exit():
    ws = _ws()
    ws._pointer = lambda: (600.0, 300.0)
    ws._preview_at = lambda x, y: None
    ws._in_scene = lambda x, y: True
    ws._canvas_freeze = {"pair": True, "texture": np.zeros((SCREEN_H, SCREEN_W, 3), np.uint8)}
    ws.detections = {"matched": [], "left": [], "right": []}
    ws.frames = {"tracker_left": object(), "tracker_right": object()}
    ws._image_for_frame = lambda name, frame, mode, transform=False, overlay=True: (
        np.full((200, 400, 3), 128, np.uint8)
    )
    exits, zooms = [], []
    ws._return_to_3d_scene = lambda: exits.append("exit")
    ws._zoom_pair_at = lambda delta, x, y: zooms.append((delta, x, y))
    ws._wheel_request = 1.0
    ws._pump_wheel()
    assert zooms == [(1.0, 600.0, 300.0)]
    assert exits == [], "滚轮只能缩放，绝不退出放大视图"


def test_zoom_pair_at_renders_and_keeps_pair_state():
    ws = _ws()
    freeze = {"pair": True, "texture": None}
    ws._canvas_freeze = freeze
    ws._scene_widget_rect = lambda: (0.0, 0.0, SCREEN_W, SCREEN_H)
    ws.detections = {"matched": [], "left": [], "right": []}
    ws.frames = {"tracker_left": object(), "tracker_right": object()}
    ws._image_for_frame = lambda name, frame, mode, transform=False, overlay=True: (
        np.full((200, 400, 3), 128, np.uint8)
    )
    uploads = []
    ws._upload_canvas = lambda texture: uploads.append(texture)
    ws._zoom_pair_at(1.0, 1000.0, 200.0)
    assert ws._pair_zoom["zoom"] > 1.0
    assert ws._pair_zoom["pan_x"] != 0.0, "光标偏离中心时pan必须跟着移动"
    assert freeze["texture"] is not None and uploads
    assert ws._canvas_freeze["pair"] is True

    # 回到 1:1 不能越界
    ws._zoom_pair_at(-5.0, 1000.0, 200.0)
    assert ws._pair_zoom["zoom"] == pytest.approx(pair_zoom.ZOOM_MIN)


def test_focus_and_return_reset_zoom_and_table():
    ws = _ws()
    ws._pair_zoom = {"zoom": 5.0, "pan_x": 120.0, "pan_y": -60.0}
    source = inspect.getsource(studio_gui._StudioWorkspace._focus_preview)
    assert 'self._pair_zoom = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}' in source
    assert "_render_pair_texture()" in source
    ws._return_to_3d_scene()
    assert ws._pair_zoom == {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
    assert ws._matched_table_key is None


def test_table_uses_distinct_colours_for_seq_and_marker():
    source = inspect.getsource(studio_gui._StudioWorkspace._populate_matched_table)
    assert 'palette["info"]' in source, "序号列用蓝色"
    assert 'palette["ok"]' in source, "标志点编号用青绿色"
    assert 'palette["text_dim"]' in source, "左右目检测序号用灰色"
    # The id already carries its "m" prefix; a second one rendered "mm0".
    assert 'f"m{row[\'marker\']}"' not in source
    assert 'str(row["marker"])' in source
    widget = inspect.getsource(studio_gui._StudioWorkspace._build_ui)
    assert 'tag="matched_table"' in widget
    assert 'label="序号"' in widget and 'label="标志点"' in widget
    assert 'configure_item("matched_table", show=False)' in widget


def test_populate_matched_table_builds_rows_and_only_rebuilds_on_change():
    """表必须用 table_row 上下文建行；滚轮重复刷新不得清空/重建同一份表。"""
    ws = _ws()
    ws._canvas_freeze = {"pair": True}
    ws.detections = {
        "matched": ["cage_m0", "cage_m1"],
        "left": [{"id": "cage_m0", "index": 3}, {"id": "cage_m1", "index": 4}],
        "right": [{"id": "cage_m0", "index": 9}, {"id": "cage_m1", "index": 10}],
    }
    log = {"rows": [], "row_tags": [], "texts": [], "deleted": [], "open": None}

    class _Row:
        def __init__(self, tag):
            self.tag = tag

        def __enter__(self):
            log["open"] = self.tag
            return self

        def __exit__(self, *_exc):
            log["rows"].append(self.tag)
            log["open"] = None
            return False

    class _FakeDpg:
        def does_item_exist(self, tag):
            return tag == "matched_table_rows" or tag in log["rows"]

        def delete_item(self, tag):
            log["deleted"].append(tag)
            if tag in log["rows"]:
                log["rows"].remove(tag)

        def table_row(self, parent=None, tag=None, height=None):
            assert parent == "matched_table_rows"
            return _Row(tag)

        def add_text(self, value, color=None):
            log["texts"].append((log["open"], value, tuple(color or ())))

    ws.dpg = _FakeDpg()
    ws._populate_matched_table()
    assert log["rows"] == ["matched_row_1", "matched_row_2"]
    assert ws._matched_row_tags == ["matched_row_1", "matched_row_2"]
    assert [value for _row, value, _color in log["texts"]] == [
        "1", "m0", "#3", "#9", "2", "m1", "#4", "#10",
    ]
    palette = studio_ui.PALETTE
    assert [color for _row, _value, color in log["texts"][:4]] == [
        tuple(palette["info"]), tuple(palette["ok"]),
        tuple(palette["text_dim"]), tuple(palette["text_dim"]),
    ]

    ws._populate_matched_table()
    assert log["deleted"] == [], "同一匹配集不应因滚轮刷新被重建"
    assert len(ws._matched_row_tags) == 2

    ws.detections = {
        "matched": ["cage_m0", "cage_m1", "cage_m2"],
        "left": [
            {"id": "cage_m0", "index": 3}, {"id": "cage_m1", "index": 4},
            {"id": "cage_m2", "index": 5},
        ],
        "right": [
            {"id": "cage_m0", "index": 9}, {"id": "cage_m1", "index": 10},
            {"id": "cage_m2", "index": 11},
        ],
    }
    ws._populate_matched_table()
    assert log["deleted"] == ["matched_row_1", "matched_row_2"]
    assert ws._matched_row_tags == ["matched_row_1", "matched_row_2", "matched_row_3"]


def test_enlarged_pair_keeps_label_font_constant_and_avoids_overlap():
    """放缩只放大画面：编号字号恒定，拥挤时按碰撞避让，不堆成一团。"""
    renderer = inspect.getsource(studio_gui._StudioWorkspace._render_pair_texture)
    assert "font_size = 18" in renderer
    assert "zoom ** 0.5" not in renderer
    overlay = inspect.getsource(camera_sim.overlay_markers)
    assert "overlaps" in overlay and "placed" in overlay
    assert "Matched markers first" in overlay


def test_no_duplicate_match_footer_in_enlarged_pair():
    """放大视图不使用 overlay_detections 的匹配文本行。"""
    renderer = inspect.getsource(studio_gui._StudioWorkspace._render_pair_texture)
    assert "overlay_detections(" not in renderer
    assert "overlay_markers(" in renderer and "overlay_pair_banner(" in renderer
    # The composer that feeds the pair (now split so each half can be zoomed
    # inside its own column) must never bake the per-feed match footer in.
    composer = inspect.getsource(studio_gui._StudioWorkspace._tracker_pair_parts)
    assert "overlay=False" in composer
