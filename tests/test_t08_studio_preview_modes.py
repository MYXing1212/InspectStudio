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
    hud = ws.dpg.values["hud_tracker_left"]
    assert hud.startswith("模式 彩色 | 同步帧 1 | 检测 1 | 匹配 0")

    ws._on_view_mode("tracker_left", "depth")
    assert ws.state.view_modes["tracker_left"] == "depth"
    hud = ws.dpg.values["hud_tracker_left"]
    assert hud.startswith("模式 深度 | 同步帧 1 | 检测 1 | 匹配 0")
    assert not np.array_equal(ws.dpg.values["tex_tracker_left"], rgb_texture)

    ws._on_view_mode("tracker_left", "pointcloud")
    hud = ws.dpg.values["hud_tracker_left"]
    assert hud.startswith("模式 点云 | 同步帧 1 | 检测 1 | 匹配 0")


def test_detection_overlay_can_be_switched_off_without_changing_frame():
    ws = _workspace()
    ws.state.view_modes["tracker_left"] = "rgb"
    ws._paint_preview("tracker_left")
    with_overlay = ws.dpg.values["tex_tracker_left"].copy()
    ws.state.show_detections = False
    ws._paint_preview("tracker_left")
    hud = ws.dpg.values["hud_tracker_left"]
    assert hud.startswith("模式 彩色 | 同步帧 1 | 检测 1 | 匹配 0")
    assert not np.array_equal(ws.dpg.values["tex_tracker_left"], with_overlay)


def test_pump_throttles_and_stops_after_dispose():
    """Playback is pumped from the render loop, never queued as a DPG callback."""
    ws = _workspace()
    steps = {"n": 0}
    ws._playback_step = lambda: steps.__setitem__("n", steps["n"] + 1)
    ws.state.playback_speed = 8.0
    ws._playing = True
    ws._last_playback_tick = 0.0

    ws.pump()
    assert steps["n"] == 1, "first pump advances immediately"
    ws.pump()  # same instant -> throttled
    assert steps["n"] == 1, "a second pump within the interval is throttled"

    ws.dispose()
    assert ws._playing is False
    ws.pump()
    assert steps["n"] == 1, "a disposed workspace must not advance"


def test_drag_callback_only_defers_and_pump_renders():
    """A DPG drag callback must not touch DPG/GPU; the render loop must."""
    ws = _workspace()
    renders = {"n": 0}
    ws.render_scene = lambda **_: renders.__setitem__("n", renders["n"] + 1)

    # Fake DPG reports a mouse position for the deferred pump.
    ws.dpg.get_mouse_pos = lambda local=False: (200.0, 150.0)
    ws._drag_pos = None
    ws._playing = False
    ws._yaw, ws._pitch = -0.85, 0.42

    # The event callback itself only records a request -- no render, no DPG call.
    ws._on_scene_drag(None, None, None)
    assert renders["n"] == 0, "drag callback must not render inline"
    assert ws._drag_mouse is not None, "drag callback must defer its work"

    # The main loop resolves it: first press records the anchor, no render yet.
    ws.pump()
    assert renders["n"] == 0, "first drag pump only records the anchor"

    # A second drag move now changes the camera and requests a render.
    ws.dpg.get_mouse_pos = lambda local=False: (260.0, 180.0)
    ws._on_scene_drag(None, None, None)
    ws.pump()
    assert renders["n"] == 1, "pump must perform the deferred GPU render"


def test_playback_step_never_renders_3d_scene():
    """A playback tick must not drive the Open3D GPU scene.

    DPG 2.x flushes queued frame callbacks during viewport teardown. If a tick
    called ``render_scene`` there, Open3D's Filament/Vulkan backend would abort
    the process with ``getState: ... This thread has not been adopted``.
    """
    ws = _workspace()
    calls = {"render": 0, "preview": 0}

    def fake_render(defer_present=False):
        calls["render"] += 1
        return np.zeros((2, 2, 3), dtype=np.uint8)

    def fake_preview():
        calls["preview"] += 1

    ws.render_scene = fake_render
    ws.refresh_previews = fake_preview
    ws._playback_step()
    assert calls["render"] == 0, "playback must not touch the 3D GPU scene"
    # A tick only queues the preview refresh; pump() performs it, so no DPG
    # callback ever reaches the shared GPU renderer.
    assert ws._previews_dirty is True
    assert calls["preview"] == 0
    ws.pump()
    assert calls["preview"] == 1, "pump must repaint queued previews"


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

        def is_dearpygui_running(self):
            events.append("loop")
            return False  # render loop exits on the first check

        def render_dearpygui_frame(self):
            events.append("frame")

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

        def pump(self):
            pass

        def dispose(self):
            events.append("dispose")

        def snapshot(self):
            return {"status": "rendered"}

    monkeypatch.setattr(studio_gui, "_StudioWorkspace", FakeWorkspace)

    result = studio_gui.run_studio({})
    assert result["status"] == "rendered"
    assert events == ["create", "loop", "dispose", "destroy"]

