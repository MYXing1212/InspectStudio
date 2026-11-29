"""T08: preview-window mode switching without opening a GUI window."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import camera_sim, studio_gui, studio_state  # noqa: E402


class _FakeDpg:
    def __init__(self):
        self.values = {}

    def set_value(self, tag, value):
        self.values[tag] = value


def _workspace():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _FakeDpg()
    ws.payload = {}
    ws._replans = 0
    ws.state = studio_state.StudioState()
    ws.detections = {
        "left": [{"id": "m0", "index": 0, "u": 100.0, "v": 100.0, "diameter_px": 20.0, "depth_mm": 500.0}],
        "right": [],
        "matched": [],
        "visible_ids": ["m0", "m1"],
    }
    yy, xx = np.mgrid[0:60, 0:96]
    rgb = np.zeros((60, 96, 3), dtype=np.uint8)
    rgb[:, :, 0] = 40 + xx
    rgb[:, :, 1] = 60 + yy
    rgb[:, :, 2] = 120
    depth = np.full((60, 96), 500.0 + yy, dtype=np.float32)
    ws.frames = {
        "tracker_left": camera_sim.ViewFrame(
            rgb,
            pose={"position_mm": [0, 0, 0], "quaternion_wxyz": [1, 0, 0, 0]},
            fov_deg=60.0,
            depth_mm=depth,
        )
    }
    return ws


def test_mode_combo_repaints_texture_and_hud():
    ws = _workspace()
    ws._paint_preview("tracker_left")
    rgb_texture = ws.dpg.values["tex_tracker_left"].copy()
    assert ws.dpg.values["hud_tracker_left"] == "模式 RGB | 检测 1 | 匹配 0"

    ws._on_view_mode("tracker_left", "depth")
    assert ws.state.view_modes["tracker_left"] == "depth"
    assert ws.dpg.values["hud_tracker_left"] == "模式 DEPTH | 检测 1 | 匹配 0"
    assert not np.array_equal(ws.dpg.values["tex_tracker_left"], rgb_texture)

    ws._on_view_mode("tracker_left", "pointcloud")
    assert ws.dpg.values["hud_tracker_left"] == "模式 POINTCLOUD | 检测 1 | 匹配 0"


def test_detection_overlay_can_be_switched_off_without_changing_frame():
    ws = _workspace()
    ws.state.view_modes["tracker_left"] = "rgb"
    ws._paint_preview("tracker_left")
    with_overlay = ws.dpg.values["tex_tracker_left"].copy()
    ws.state.show_detections = False
    ws._paint_preview("tracker_left")
    assert ws.dpg.values["hud_tracker_left"] == "模式 RGB | 检测 1 | 匹配 0"
    assert not np.array_equal(ws.dpg.values["tex_tracker_left"], with_overlay)
