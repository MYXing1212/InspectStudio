"""T32: 3D picking, focus-on-object and the selection inspector.

The audit's UI-004: clicking a prop in the canvas must select the same node
the scene tree would select, double-clicking must frame that object, and the
inspector must read from the one selection model. The picker is a cheap
box-projection pass -- no GPU read-back -- so these tests pin the math and the
press/release-vs-drag discrimination rather than a rendered image.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui, studio_state  # noqa: E402


class _PickDpg:
    def __init__(self) -> None:
        self.values = {}
        self.mouse = (100.0, 100.0)

    def set_value(self, tag, value):
        self.values[tag] = value

    def get_mouse_pos(self, local=False):
        return self.mouse


def _workspace() -> studio_gui._StudioWorkspace:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _PickDpg()
    ws.state = studio_state.StudioState()
    ws.payload = {}
    ws._scene_dirty = False
    ws._status_hint = ""
    ws._yaw = 0.0
    ws._pitch = 0.0
    ws._distance = 2000.0
    ws._center = np.zeros(3, dtype=float)
    ws._prop_boxes = {}
    ws._pick_pending = False
    ws._press_pos = None
    ws._drag_pos = None
    ws._gizmo_drag = None
    ws._replans = 0
    ws._previews_dirty = False
    ws._scan_result = None
    return ws


def _box(centre, half):
    centre = np.asarray(centre, dtype=float)
    half = np.asarray(half, dtype=float)
    return centre - half, centre + half


# ---------------------------------------------------------------------------
# Mapping and pure pick math
# ---------------------------------------------------------------------------
def test_layer_nodes_cover_every_visible_layer():
    for node_id, _label, layer in studio_state.SCENE_TREE:
        if layer:
            assert studio_gui._LAYER_NODE[layer] in {item[0] for item in studio_state.SCENE_TREE}


def test_pick_returns_the_prop_whose_projected_box_contains_the_pixel():
    ws = _workspace()
    ws._prop_boxes = {
        "workpiece": _box((0.0, 0.0, 0.0), (50.0, 50.0, 50.0)),
        "tracker_stand_left": _box((600.0, 0.0, 400.0), (40.0, 40.0, 300.0)),
    }
    camera = ws._gizmo_camera()
    centre_pixel, visible = camera.project(np.zeros((1, 3)))
    assert bool(visible[0])
    px, py = float(centre_pixel[0][0]), float(centre_pixel[0][1])
    assert ws._scene_pick((px, py)) == "workpiece"


def test_pick_prefers_the_nearest_of_two_overlapping_boxes():
    # yaw=pitch=0 puts the eye on +X, so depth is the X coordinate.
    ws = _workspace()
    ws._prop_boxes = {
        "far": _box((-800.0, 0.0, 0.0), (60.0, 60.0, 60.0)),
        "near": _box((400.0, 0.0, 0.0), (60.0, 60.0, 60.0)),
    }
    camera = ws._gizmo_camera()
    centre_pixel, _visible = camera.project(np.zeros((1, 3)))
    px, py = float(centre_pixel[0][0]), float(centre_pixel[0][1])
    assert ws._scene_pick((px, py)) == "near"


def test_pick_returns_none_over_empty_space():
    ws = _workspace()
    ws._prop_boxes = {"workpiece": _box((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))}
    assert ws._scene_pick((2.0, 2.0)) is None


def test_pick_ignores_degenerate_boxes():
    ws = _workspace()
    ws._prop_boxes = {"empty": (np.zeros(3), np.zeros(3))}
    assert ws._scene_pick((720.0, 450.0)) is None


# ---------------------------------------------------------------------------
# Press/release vs drag
# ---------------------------------------------------------------------------
def test_release_without_movement_is_a_pick(monkeypatch):
    ws = _workspace()
    ws._pick_pending = True
    ws._press_pos = (100.0, 100.0)
    ws.dpg.mouse = (101.0, 100.5)
    monkeypatch.setattr(ws, "_in_scene", lambda x, y: True)
    monkeypatch.setattr(ws, "_pick_object_at", lambda x, y: "workpiece")
    ws._pump_pick()
    assert ws.state.selected == "scene_workpiece"


def test_release_after_a_drag_is_not_a_pick(monkeypatch):
    ws = _workspace()
    ws._pick_pending = True
    ws._press_pos = (100.0, 100.0)
    ws.dpg.mouse = (160.0, 100.0)   # 60 px: an orbit, not a click
    monkeypatch.setattr(ws, "_in_scene", lambda x, y: True)
    monkeypatch.setattr(ws, "_pick_object_at", lambda x, y: "workpiece")
    ws._pump_pick()
    assert ws.state.selected == ""


def test_click_on_empty_canvas_clears_the_selection(monkeypatch):
    """The select tool is a mode now; empty canvas / Esc are the deselect paths."""
    ws = _workspace()
    ws.state.selected = "scene_workpiece"
    ws._pick_pending = True
    ws._press_pos = (100.0, 100.0)
    ws.dpg.mouse = (100.0, 100.0)
    monkeypatch.setattr(ws, "_in_scene", lambda x, y: True)
    monkeypatch.setattr(ws, "_pick_object_at", lambda x, y: None)
    monkeypatch.setattr(ws, "_sync_tree_selection", lambda: None)
    monkeypatch.setattr(ws, "_refresh_inspector", lambda: None)
    ws._pump_pick()
    assert ws.state.selected == ""


def test_click_outside_the_canvas_does_not_select(monkeypatch):
    ws = _workspace()
    ws._pick_pending = True
    ws._press_pos = (10.0, 10.0)
    ws.dpg.mouse = (10.0, 10.0)
    monkeypatch.setattr(ws, "_in_scene", lambda x, y: False)
    monkeypatch.setattr(ws, "_pick_object_at", lambda x, y: "workpiece")
    ws._pump_pick()
    assert ws.state.selected == ""


def test_gizmo_release_never_triggers_a_pick():
    ws = _workspace()
    ws._gizmo_drag = {"mode": "translate"}
    ws._on_mouse_release()
    assert ws._pick_pending is False


def test_plain_release_asks_pump_to_pick():
    ws = _workspace()
    ws._on_mouse_release()
    assert ws._pick_pending is True


# ---------------------------------------------------------------------------
# Double-click focus
# ---------------------------------------------------------------------------
def test_double_click_frames_the_object_under_the_pointer(monkeypatch):
    ws = _workspace()
    ws._prop_boxes = {"workpiece": _box((120.0, -30.0, 10.0), (40.0, 40.0, 40.0))}
    monkeypatch.setattr(ws, "_pick_object_at", lambda x, y: "workpiece")
    assert ws._focus_at(500.0, 400.0) is True
    assert np.allclose(ws._center, [120.0, -30.0, 10.0])
    assert ws._distance >= studio_gui._MIN_FOCUS_DISTANCE_MM
    assert ws._distance <= studio_gui._MAX_FOCUS_DISTANCE_MM


def test_double_click_on_empty_space_falls_back_to_reset(monkeypatch):
    ws = _workspace()
    monkeypatch.setattr(ws, "_pick_object_at", lambda x, y: None)
    assert ws._focus_at(500.0, 400.0) is False


# ---------------------------------------------------------------------------
# Inspector reads the shared selection model
# ---------------------------------------------------------------------------
def test_inspector_reports_the_selected_layer_and_bounds():
    ws = _workspace()
    ws._prop_boxes = {"workpiece": _box((0.0, 0.0, 0.0), (50.0, 20.0, 10.0))}
    ws.state.selected = "scene_workpiece"
    ws._refresh_inspector()
    assert "工件" in ws.dpg.values["inspector_name"]
    assert "workpiece" in ws.dpg.values["inspector_layer"]
    assert "1 个对象" in ws.dpg.values["inspector_layer"]
    assert "可见：是" == ws.dpg.values["inspector_visible"]
    assert "100.0 × 40.0 × 20.0 mm" in ws.dpg.values["inspector_box"]


def test_inspector_says_unselected_without_a_selection():
    ws = _workspace()
    ws.state.selected = ""
    ws._refresh_inspector()
    assert "未选择" in ws.dpg.values["inspector_name"]


def test_prop_labels_are_human_readable():
    assert studio_gui._prop_label("workpiece") == "工件"
    assert studio_gui._prop_label("scanner_body") == "末端 Scanner"
    assert studio_gui._prop_label("cage_tube") == "Scanner 球笼"
    assert studio_gui._prop_label("urdf:link_3:0").startswith("机械臂")
