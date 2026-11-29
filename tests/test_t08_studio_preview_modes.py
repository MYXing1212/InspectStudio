"""T08: preview-window mode switching without opening a GUI window."""

import sys
import types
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


class _TickDpg(_FakeDpg):
    """Fake DPG that records queued frame callbacks."""

    def __init__(self):
        super().__init__()
        self.queued = []
        self.frame = 0

    def get_frame_count(self):
        return self.frame

    def set_frame_callback(self, frame, callback):
        self.queued.append((frame, callback))


def test_dispose_stops_playback_and_queued_tick_chain_is_inert():
    ws = _workspace()
    tick_dpg = _TickDpg()
    ws.dpg = tick_dpg
    ws._playing = True
    ws.state.playback_speed = 1.0

    # Pre-dispose: a tick advances a station and re-queues itself.
    ws._playback_step = lambda: None  # keep the test focused on scheduling
    ws._schedule_tick()
    assert tick_dpg.queued, "a live tick must re-queue itself"
    first_frame, first_cb = tick_dpg.queued[-1]
    assert first_frame > tick_dpg.frame

    # A queued callback captured before teardown must become inert after dispose.
    ws.dispose()
    assert ws._playing is False
    before = len(tick_dpg.queued)
    first_cb()
    assert len(tick_dpg.queued) == before, "disposed tick must not re-queue"


def test_playback_step_never_renders_3d_scene():
    """A playback tick must not drive the Open3D GPU scene.

    DPG 2.x flushes queued frame callbacks during viewport teardown. If a tick
    called ``render_scene`` there, Open3D's Filament/Vulkan backend would abort
    the process with ``getState: ... This thread has not been adopted``.
    """
    ws = _workspace()
    calls = {"render": 0, "preview": 0}

    def fake_render():
        calls["render"] += 1
        return np.zeros((2, 2, 3), dtype=np.uint8)

    def fake_preview():
        calls["preview"] += 1

    ws.render_scene = fake_render
    ws.refresh_previews = fake_preview
    ws._playback_step()
    assert calls["render"] == 0, "playback must not touch the 3D GPU scene"
    assert calls["preview"] == 1, "playback must still repaint previews"


def test_run_studio_disposes_before_destroy_context(monkeypatch):
    """Teardown must stop playback before DPG drops its context."""
    events = []

    class FakeDpg(types.ModuleType):
        def create_context(self):
            events.append("create")

        def create_viewport(self, **kwargs):
            pass

        def setup_dearpygui(self):
            pass

        def show_viewport(self):
            pass

        def start_dearpygui(self):
            raise RuntimeError("viewport closed")

        def destroy_context(self):
            events.append("destroy")

    fake_dpg = FakeDpg("dearpygui.dearpygui")
    fake_pkg = types.ModuleType("dearpygui")
    fake_pkg.dearpygui = fake_dpg
    monkeypatch.setitem(sys.modules, "dearpygui", fake_pkg)
    monkeypatch.setitem(sys.modules, "dearpygui.dearpygui", fake_dpg)
    monkeypatch.setattr(studio_gui, "studio_available", lambda: (True, ""))

    class FakeWorkspace:
        def __init__(self, *args, **kwargs):
            pass

        def refresh(self):
            pass

        def dispose(self):
            events.append("dispose")

        def snapshot(self):
            return {"status": "rendered"}

    monkeypatch.setattr(studio_gui, "_StudioWorkspace", FakeWorkspace)

    result = studio_gui.run_studio({})
    assert result["status"] == "degraded"
    assert events == ["create", "dispose", "destroy"]

