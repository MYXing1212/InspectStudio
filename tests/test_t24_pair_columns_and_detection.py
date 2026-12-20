# -*- coding: utf-8 -*-
"""T24: 放大双目视图的 50/50 分栏、中键平移、匹配计数与检测几何。

验收契约：

1. 放大视图左右两路**始终各占画布 50%**：滚轮缩放只放大各自分栏内的画面，
   不会让左图挤占右图；
2. 中键拖动在放大视图内平移画面（左右共享同一 pan 状态）；
3. 左下角匹配表面板**始终**显示匹配点总数；滚轮落在面板上不得缩放图像；
4. 检测按几何判定：法向与观测方向夹角过大、或被工件遮挡的标志点不算检测，
   只有**双目共同观测**到的标志点才计入匹配（左右目数量可以不同）。
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from sim import camera_sim, pair_zoom, preview_transform, studio_gui, studio_state
from sim.studio_preview_mixin import StudioPreviewMixin

SCENE_W, SCENE_H = studio_gui._SCENE_W, studio_gui._SCENE_H
LEFT_W = SCENE_W // 2
IDENTITY = [1.0, 0.0, 0.0, 0.0]


# ---------------------------------------------------------------------------
# 1) 50/50 分栏
# ---------------------------------------------------------------------------
def _pair_workspace(left_rgb=200, right_rgb=60):
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.state = studio_state.StudioState()
    ws.frames = {"tracker_left": object(), "tracker_right": object()}
    ws.detections = {}
    ws._pair_zoom = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
    ws._pair_layout = {}
    ws._pair_fit = {}
    ws._scene_widget_rect = lambda: (0.0, 0.0, SCENE_W, SCENE_H)

    def _image(name, frame, mode, transform=True, overlay=True):
        value = left_rgb if name == "tracker_left" else right_rgb
        return np.full((400, 640, 3), value, dtype=np.uint8)

    ws._image_for_frame = _image
    return ws


def test_enlarged_pair_keeps_an_exact_fifty_fifty_split_at_every_zoom():
    ws = _pair_workspace()
    for zoom in (1.0, 2.0, 4.0):
        ws._pair_zoom = {"zoom": zoom, "pan_x": 0.0, "pan_y": 0.0}
        texture = StudioPreviewMixin._render_pair_texture(ws)
        assert texture is not None
        assert texture.shape == (SCENE_H, SCENE_W, 3)
        row = SCENE_H // 2
        # Both columns still carry their own feed: the left one never grows
        # over the right one, whatever the zoom.
        assert int(texture[row, LEFT_W // 2].mean()) > 150, f"left faded at zoom {zoom}"
        assert int(texture[row, LEFT_W + LEFT_W // 2].mean()) < 110, (
            f"right column lost at zoom {zoom}"
        )
        # A bright 2-px core flanked by dark edges: the rule stays readable
        # over both the dark scene and bright hardware.
        assert texture[row, LEFT_W - 1].tolist() == [206, 220, 238]
        assert texture[row, LEFT_W].tolist() == [206, 220, 238]
        assert texture[row, LEFT_W - 2].tolist() == [16, 22, 30]
        assert texture[row, LEFT_W + 1].tolist() == [16, 22, 30]


def test_right_feed_labels_never_spill_into_the_left_window():
    """右目的 marker 圆环与 label 只能落在右半，不得越过分割线。"""
    ws = _pair_workspace(left_rgb=200, right_rgb=60)
    ws.state.show_detections = True
    ws.state.show_marker_ids = True
    ws.detections = {
        "left": [],
        # A marker hugging the right half's left edge is exactly the case
        # whose label used to be placed on the *left* of the ring, i.e. in the
        # other eye's window.
        "right": [{"id": "m7", "index": 7, "u": 4.0, "v": 200.0, "diameter_px": 12.0}],
        "matched": ["m7"],
    }
    textured = StudioPreviewMixin._render_pair_texture(ws)
    ws.state.show_detections = False
    plain = StudioPreviewMixin._render_pair_texture(ws)
    # The left eye owns its window: not one pixel left of the rule changes.
    assert np.array_equal(textured[:, : LEFT_W - 2], plain[:, : LEFT_W - 2])
    # The right half did receive its own ring/label.
    assert not np.array_equal(textured[:, LEFT_W + 2 :], plain[:, LEFT_W + 2 :])


def test_pair_markers_project_inside_their_own_half():
    ws = _pair_workspace()
    image = np.zeros((400, 640, 3), dtype=np.uint8)
    fit = StudioPreviewMixin._pair_half_fit(ws, image, LEFT_W)
    layout_one = {"offsets": [0, 0], "side_scales": [1.0, 1.0], "height": 400}
    det = [{"id": "m0", "index": 0, "u": 320.0, "v": 200.0, "diameter_px": 12.0}]
    left_pt = pair_zoom.overlay_points(det, ["m0"], layout_one, fit, "left", 1.0, 0.0, 0.0)[0]
    right_pt = pair_zoom.overlay_points(det, ["m0"], layout_one, fit, "right", 1.0, 0.0, 0.0)[0]
    assert 0.0 <= left_pt["x"] < LEFT_W
    assert right_pt["x"] == pytest.approx(left_pt["x"])
    assert left_pt["matched"] is True


# ---------------------------------------------------------------------------
# 2) 中键平移
# ---------------------------------------------------------------------------
def test_middle_drag_pans_the_pair_and_clamps_inside_the_half():
    ws = _pair_workspace()
    ws._canvas_freeze = {"pair": True, "texture": None}
    ws._pair_zoom = {"zoom": 2.0, "pan_x": 0.0, "pan_y": 0.0}
    refreshes = []
    ws._refresh_pair_texture = lambda hint: refreshes.append(hint)
    StudioPreviewMixin._pan_pair(ws, 40.0, -20.0)
    assert ws._pair_zoom["pan_x"] > 0.0
    assert ws._pair_zoom["pan_y"] < 0.0
    assert refreshes
    # A huge drag clamps at the envelope instead of sliding the picture away.
    StudioPreviewMixin._pan_pair(ws, 1e6, 1e6)
    limit = (ws._pair_zoom["zoom"] - 1.0) * LEFT_W / 2.0
    assert abs(ws._pair_zoom["pan_x"]) <= limit + 1e-6


def test_zoom_pair_keeps_the_cursor_pixel_in_its_own_half():
    ws = _pair_workspace()
    ws._canvas_freeze = {"pair": True, "texture": None}
    ws._pair_zoom = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
    ws._refresh_pair_texture = lambda hint: None
    # Cursor over the right half, 100 px right of the seam.
    StudioPreviewMixin._zoom_pair_at(ws, 1.0, float(LEFT_W + 100), SCENE_H / 2)
    zoom = ws._pair_zoom["zoom"]
    assert zoom > 1.0
    # Same local pixel in each half maps back to itself after the zoom.
    local_before = 100.0
    x, y = pair_zoom.point_to_canvas(
        local_before, SCENE_H / 2, zoom, ws._pair_zoom["pan_x"],
        ws._pair_zoom["pan_y"], LEFT_W, SCENE_H,
    )
    assert x == pytest.approx(local_before, abs=1e-6)
    assert y == pytest.approx(SCENE_H / 2, abs=1e-6)


# ---------------------------------------------------------------------------
# 3) 匹配表总数 / 滚轮归属
# ---------------------------------------------------------------------------
def test_matched_table_total_always_refreshes_even_with_identical_rows():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._canvas_freeze = {"pair": True}
    ws._matched_row_tags = []
    ws._matched_table_key = None
    values = {}

    class _Row:
        def __init__(self): pass
        def __enter__(self): return self
        def __exit__(self, *_exc): return False

    class _Dpg:
        def does_item_exist(self, tag): return tag in ("matched_table_rows", "matched_table_total")
        def delete_item(self, tag): pass
        def table_row(self, parent=None, tag=None, height=None): return _Row()
        def add_text(self, value, color=None): pass
        def set_value(self, tag, value): values[tag] = value

    ws.dpg = _Dpg()
    ws.detections = {
        "matched": ["m1", "m2"],
        "left": [{"id": "m1", "index": 0}, {"id": "m2", "index": 1}],
        "right": [{"id": "m1", "index": 0}],
    }
    StudioPreviewMixin._populate_matched_table(ws)
    assert "匹配点总数 2" in values["matched_table_total"]
    # Same row set again: the total must still be pushed (it is read live).
    ws.detections["matched"] = ["m1", "m2", "m3"]
    StudioPreviewMixin._populate_matched_table(ws)
    assert "匹配点总数 3" in values["matched_table_total"]


def test_matched_table_shows_an_empty_state_instead_of_a_bare_header():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._canvas_freeze = {"pair": True}
    ws._matched_row_tags = []
    ws._matched_table_key = None
    texts = []

    class _Row:
        def __enter__(self): return self
        def __exit__(self, *_exc): return False

    class _Dpg:
        def does_item_exist(self, tag): return tag == "matched_table_rows"
        def delete_item(self, tag): pass
        def table_row(self, parent=None, tag=None, height=None): return _Row()
        def add_text(self, value, color=None): texts.append(str(value))
        def set_value(self, tag, value): pass

    ws.dpg = _Dpg()
    ws.detections = {"matched": [], "left": [], "right": []}
    StudioPreviewMixin._populate_matched_table(ws)
    assert any("未同时观测" in text for text in texts)
    assert "0" in texts


def test_wheel_over_canvas_chrome_never_zooms_the_pair():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._wheel_request = 1.0
    ws._pointer = lambda: (120.0, 700.0)
    ws._canvas_overlay_at = lambda x, y: True
    zooms, previews = [], []
    ws._zoom_pair_at = lambda delta, x, y: zooms.append(delta)
    ws._preview_at = lambda x, y: previews.append((x, y)) or None
    ws._in_scene = lambda x, y: True
    studio_gui._StudioWorkspace._pump_wheel(ws)
    assert zooms == [] and previews == []


# ---------------------------------------------------------------------------
# 4) 检测几何：法向 / 遮挡 / 双目交集
# ---------------------------------------------------------------------------
CENTER_CAM = {"position_mm": [0.0, 0.0, 0.0], "quaternion_wxyz": IDENTITY, "fov_deg": 60.0}
LEFT_CAM = {"position_mm": [-500.0, 0.0, 0.0], "quaternion_wxyz": IDENTITY, "fov_deg": 60.0}
RIGHT_CAM = {"position_mm": [500.0, 0.0, 0.0], "quaternion_wxyz": IDENTITY, "fov_deg": 60.0}
SHIFTED_CAM = {"position_mm": [100.0, 0.0, 0.0], "quaternion_wxyz": IDENTITY, "fov_deg": 60.0}


def test_detection_rejects_a_marker_whose_normal_faces_away():
    # m0 faces +Z (both cameras); m1's normal leans +X hard enough that the
    # left eye sees it at ~91° (lost) while the right eye sees it at ~38°.
    normal = np.array([0.9, 0.0, 0.436], dtype=float)
    normal /= np.linalg.norm(normal)
    markers = {
        "ids": ["m0", "m1"],
        "positions": [[-100.0, 0.0, -1000.0], [0.0, 0.0, -1000.0]],
        "normals": [[0.0, 0.0, 1.0], normal.tolist()],
        "diameter_mm": 8.0,
    }
    result = camera_sim.stereo_detections(
        [LEFT_CAM, RIGHT_CAM], markers, None, 640, 400
    )
    assert [item["id"] for item in result["left"]] == ["m0"]
    assert sorted(item["id"] for item in result["right"]) == ["m0", "m1"]
    assert result["matched"] == ["m0"]
    assert result["right_only"] == ["m1"]
    assert result["rejected"]["normal"] >= 1


def test_detection_rejects_a_marker_hidden_behind_the_workpiece():
    occluder = {
        "vertices": [[-200.0, -200.0, -500.0], [200.0, -200.0, -500.0],
                     [200.0, 200.0, -500.0], [-200.0, 200.0, -500.0]],
        "triangles": [[0, 1, 2], [0, 2, 3]],
    }
    markers = {
        "ids": ["behind", "clear"],
        "positions": [[0.0, 0.0, -1000.0], [0.0, 500.0, -1000.0]],
        "diameter_mm": 8.0,
    }
    result = camera_sim.stereo_detections(
        [CENTER_CAM, CENTER_CAM], markers, None, 640, 400, occluder=occluder
    )
    assert [item["id"] for item in result["left"]] == ["clear"]
    assert result["matched"] == ["clear"]
    assert result["rejected"]["occluded"] >= 1


def test_matched_count_is_the_intersection_not_either_side():
    """左右目数量可以不同；匹配只数双目共同看到的。"""
    markers = {
        "ids": ["edge", "both"],
        "positions": [[-520.0, 0.0, -600.0], [0.0, 0.0, -1000.0]],
        "diameter_mm": 8.0,
    }
    # ``edge`` is inside the centre camera's frame and outside the shifted
    # camera's margin, so it can only ever be a left-only detection.
    result = camera_sim.stereo_detections(
        [CENTER_CAM, SHIFTED_CAM], markers, None, 640, 400
    )
    left_ids = {item["id"] for item in result["left"]}
    right_ids = {item["id"] for item in result["right"]}
    assert "edge" in left_ids and "edge" not in right_ids
    assert result["matched"] == ["both"]
    assert "edge" in result["left_only"]


def test_mesh_blocks_segment_ignores_geometry_behind_the_target():
    vertices = np.array([[0.0, 0.0, -2000.0], [100.0, 0.0, -2000.0],
                         [0.0, 100.0, -2000.0]])
    triangles = np.array([[0, 1, 2]])
    assert not camera_sim.mesh_blocks_segment(
        [0.0, 0.0, 0.0], [0.0, 0.0, -1000.0], vertices, triangles
    )
    assert camera_sim.mesh_blocks_segment(
        [0.0, 0.0, 0.0], [10.0, 10.0, -3000.0], vertices, triangles
    )
