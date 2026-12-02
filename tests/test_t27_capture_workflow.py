"""UI/UX round: pose/trajectory capture workflow and result presentation.

The old Studio made the operator hunt across the 3D canvas, kinematics tab,
view tab and four floating windows to answer "what does this trajectory point
actually see?". These tests pin the new single-path workflow: a validated
source selection, a frozen result, and a readable caption that travels with
the exported PNG.
"""

from __future__ import annotations

import inspect
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import camera_sim, capture_workflow, studio_gui, studio_state  # noqa: E402


# ---------------------------------------------------------------------------
# Pure selection model
# ---------------------------------------------------------------------------
def test_current_pose_is_always_available_and_pointcloud_is_forced_for_scanner():
    selection = capture_workflow.CaptureSelection()
    resolved, reason = capture_workflow.resolve_selection(selection, 0, [])
    assert reason == ""
    assert resolved is not None
    assert resolved.source_label == "当前位姿"
    assert resolved.mode == "rgb"

    resolved, reason = capture_workflow.resolve_selection(
        capture_workflow.CaptureSelection(
            view="scanner_pointcloud", mode="depth"
        ),
        0,
        [],
    )
    assert reason == ""
    assert resolved is not None
    assert resolved.mode == "pointcloud"


def test_station_selection_clamps_and_reports_when_no_stations_exist():
    selection = capture_workflow.CaptureSelection(
        source=capture_workflow.SOURCE_STATION, station_index=99
    )
    resolved, reason = capture_workflow.resolve_selection(selection, 3, [])
    assert reason == ""
    assert resolved is not None
    assert resolved.station_index == 2
    assert resolved.source_label == "站点 3/3"

    resolved, reason = capture_workflow.resolve_selection(selection, 0, [])
    assert resolved is None
    assert reason == "载荷中没有规划测量站点"


def test_trajectory_point_selection_uses_group_and_point_names():
    groups = [
        SimpleNamespace(name="组 A", points=[object(), object()]),
        SimpleNamespace(name="组 B", points=[object()]),
    ]
    selection = capture_workflow.CaptureSelection(
        source=capture_workflow.SOURCE_TRAJECTORY,
        group_index=1,
        point_index=5,
    )
    resolved, reason = capture_workflow.resolve_selection(selection, 0, groups)
    assert reason == ""
    assert resolved is not None
    assert (resolved.group_index, resolved.point_index) == (1, 0)
    assert resolved.source_label == "组 B · P1"

    empty = [SimpleNamespace(name="空组", points=[])]
    resolved, reason = capture_workflow.resolve_selection(selection, 0, empty)
    assert resolved is None
    assert reason == "当前轨迹组尚无轨迹点"


def test_caption_and_export_name_are_readable_and_safe():
    resolved, reason = capture_workflow.resolve_selection(
        capture_workflow.CaptureSelection(
            source=capture_workflow.SOURCE_STATION,
            station_index=2,
            view="scanner_pointcloud",
        ),
        4,
        [],
    )
    assert reason == ""
    assert resolved is not None
    caption = capture_workflow.format_caption(resolved, (640, 400), "有效点 1234")
    assert "站点 3/4" in caption
    assert "Scanner · 视场点云" in caption
    assert "点云" in caption
    assert "640×400" in caption
    assert "有效点 1234" in caption
    name = capture_workflow.safe_filename(resolved)
    assert name.endswith(".png")
    assert "/" not in name and "\\" not in name


# ---------------------------------------------------------------------------
# GUI plumbing (headless)
# ---------------------------------------------------------------------------
class _CaptureDpg:
    """Minimal recorder for the capture tab's callbacks and values."""

    def __init__(self) -> None:
        self.values: dict = {}
        self.callbacks: dict = {}
        self.items: dict = {}
        self.shown: dict = {}

    def set_value(self, tag, value):
        self.values[tag] = value

    def get_value(self, tag):
        return self.values.get(tag)

    def configure_item(self, tag, **kwargs):
        if "items" in kwargs:
            self.items[tag] = list(kwargs["items"])
        if "show" in kwargs:
            self.shown[tag] = bool(kwargs["show"])

    def does_item_exist(self, tag):
        return True

    def _record(self, kwargs):
        tag = kwargs.get("tag")
        if tag:
            self.callbacks[tag] = (kwargs.get("callback"), kwargs.get("user_data"))

    @contextmanager
    def tab(self, **_kwargs):
        yield

    @contextmanager
    def group(self, **_kwargs):
        yield

    @contextmanager
    def file_dialog(self, **_kwargs):
        yield

    def add_text(self, *_args, **_kwargs):
        pass

    def add_separator(self, *_args, **_kwargs):
        pass

    def add_combo(self, **kwargs):
        self._record(kwargs)

    def add_button(self, **kwargs):
        self._record(kwargs)

    def add_file_extension(self, *_args, **_kwargs):
        pass


def _workspace():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _CaptureDpg()
    ws.payload = {}
    ws.state = studio_state.StudioState()
    ws._capture_selection = capture_workflow.CaptureSelection()
    ws._capture_result = None
    ws._capture_view_active = False
    ws._capture_station_items = ()
    ws._capture_group_items = ()
    ws._capture_point_items = ()
    ws._status_hint = ""
    ws.frames = {}
    ws.detections = {}
    ws._log_event = lambda *args, **kwargs: None
    ws._refresh_labels = lambda: None
    ws._set_disabled_look = lambda tag, disabled: None
    return ws


def _invoke(entry, app_data, user_data=None):
    callback, recorded_user_data = entry
    count = len(inspect.signature(callback).parameters)
    args = ("sender", app_data, recorded_user_data if recorded_user_data is not None else user_data)
    return callback(*args[:count])


def test_capture_tab_builds_a_single_linear_workflow():
    ws = _workspace()
    ws._build_capture_tab()
    for tag in (
        "cap_source", "cap_station", "cap_group", "cap_point",
        "btn_capture_locate", "cap_view", "cap_mode", "btn_capture",
        "btn_capture_show", "btn_capture_save", "capture_save_dialog",
    ):
        assert tag in ws.dpg.callbacks or tag in ws.dpg.items or tag == "capture_save_dialog"


def test_combo_callbacks_update_the_selection_and_source_status():
    ws = _workspace()
    ws.payload = {"station_link_frames": [[np.eye(4).tolist()]]}
    ws._build_capture_tab()

    _invoke(ws.dpg.callbacks["cap_source"], "示教轨迹点")
    assert ws._capture_selection.source == capture_workflow.SOURCE_TRAJECTORY
    assert "当前轨迹组尚无轨迹点" in ws.dpg.values["cap_source_status"]

    _invoke(ws.dpg.callbacks["cap_source"], "规划测量站点")
    ws._build_capture_tab()
    _invoke(ws.dpg.callbacks["cap_station"], "站点 1/1")
    assert ws._capture_selection.station_index == 0
    assert "来源可用" in ws.dpg.values["cap_source_status"]

    _invoke(ws.dpg.callbacks["cap_view"], "Scanner · 视场点云")
    _invoke(ws.dpg.callbacks["cap_mode"], "深度")
    assert ws._capture_selection.view == "scanner_pointcloud"
    assert ws._capture_selection.mode == "depth"


def test_locate_station_and_trajectory_point_updates_live_pose(monkeypatch):
    ws = _workspace()
    frames = [[np.eye(4).tolist()], [np.eye(4).tolist()]]
    ws.payload = {"station_link_frames": frames}
    ws._sync_station_pose = lambda: None
    ws._queue_previews = lambda: None
    monkeypatch.setattr(
        ws, "_apply", lambda action: studio_state.apply_action(ws.state, action)
    )
    ws.state.trajectory.add_point([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], np.eye(4))

    ws._capture_selection = capture_workflow.CaptureSelection(
        source=capture_workflow.SOURCE_STATION, station_index=1
    )
    ws._run_capture_locate()
    assert ws.state.station_index == 1

    ws._capture_selection = capture_workflow.CaptureSelection(
        source=capture_workflow.SOURCE_TRAJECTORY, point_index=0
    )
    ws._run_capture_locate()
    assert ws.state.joint_angles == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert ws.state.trajectory.active_point == 0


def test_station_preview_uses_aligned_verdict_and_resolved_seed_index():
    ws = _workspace()
    ws.payload = {
        "scene_dataset": {
            "markers": {
                "ids": ["m0", "m1"],
                "positions": [[0, 0, 0], [10, 0, 0]],
            }
        },
        "marker_visibility": {
            "visible_ids": ["m0", "m1"],
            "by_station": [
                {"station_index": 0, "visible_ids": ["m0"]},
                {"station_index": 1, "visible_ids": ["m1"]},
            ],
        },
    }
    ws.state.station_index = 0
    markers, visible = ws._preview_markers([np.eye(4)], station_index=1)
    assert markers["ids"] == ["m0", "m1"]
    assert visible == ["m1"]
    context = ws._preview_context(
        frames_override=[np.eye(4)], station_index=1
    )
    assert context["station_index"] == 1
    assert ws._seed_for("tracker", context["station_index"]) != ws._seed_for(
        "tracker", ws.state.station_index
    )


def test_capture_from_current_pose_freezes_a_depth_frame(monkeypatch):
    ws = _workspace()
    rgb = np.full((8, 8, 3), 70, dtype=np.uint8)
    depth = np.full((8, 8), 480.0, dtype=np.float32)
    ws.frames["scanner_camera"] = camera_sim.ViewFrame(
        rgb,
        pose={"position_mm": [0, 0, 0], "quaternion_wxyz": [1, 0, 0, 0]},
        fov_deg=60.0,
        depth_mm=depth,
    )
    monkeypatch.setattr(ws, "_preview_context", lambda **_kwargs: {"ctx": True})
    monkeypatch.setattr(ws, "_render_preview_view", lambda name, ctx: None)
    monkeypatch.setattr(ws, "_show_capture_result", lambda: None)

    ws._capture_selection = capture_workflow.CaptureSelection(
        source=capture_workflow.SOURCE_CURRENT,
        view="scanner_camera",
        mode="depth",
    )
    ws._run_capture()

    result = ws._capture_result
    assert result is not None
    assert result["mode"] == "depth"
    assert result["image"].shape == (8, 8, 3)
    assert "中心距 480 mm" in result["caption"]
    assert "当前位姿" in result["caption"]
    assert "Scanner · 相机" in result["caption"]
    # The stored image is a copy: repainting the live frame must not change it.
    ws.frames["scanner_camera"].rgb[:] = 0
    assert np.all(result["image"] == camera_sim.apply_view_mode(
        camera_sim.ViewFrame(rgb, depth_mm=depth, fov_deg=60.0), "depth"
    ))


def test_showing_result_uses_the_canvas_and_back_button_restores_it(monkeypatch):
    ws = _workspace()
    image = np.full((4, 4, 3), 90, dtype=np.uint8)
    ws._capture_result = {
        "source": "当前位姿",
        "view": "scanner_camera",
        "mode": "rgb",
        "image": image,
        "texture": image,
        "caption": "取图结果：当前位姿 · Scanner · 相机 · 彩色 · 4×4",
        "detail": "",
        "pose": {},
    }
    ws.render_scene = lambda: np.zeros((4, 4, 3), dtype=np.uint8)
    ws._scene_dirty = False

    ws._show_capture_result()
    assert ws._capture_view_active is True
    assert ws.dpg.values["scene_hint"].startswith("取图结果")
    assert ws.dpg.shown["btn_capture_back"] is True
    assert "studio_scene_tex" in ws.dpg.values

    ws._return_to_3d_scene()
    assert ws._capture_view_active is False
    assert ws.dpg.shown["btn_capture_back"] is False
    assert ws._scene_dirty is True


def test_complete_paint_exports_the_frozen_result_not_the_live_scene():
    texture = np.full((4, 4, 3), 123, dtype=np.uint8)
    calls = {"render": 0}

    def fail_if_called():
        calls["render"] += 1
        return np.zeros((4, 4, 3), dtype=np.uint8)

    workspace = SimpleNamespace(
        _capture_view_active=True,
        _capture_result={"texture": texture},
        render_scene=fail_if_called,
    )
    frame = studio_gui._complete_paint(workspace)
    assert calls["render"] == 0
    assert np.array_equal(frame, texture)


def test_export_writes_the_frozen_result_png(tmp_path):
    ws = _workspace()
    image = np.zeros((6, 8, 3), dtype=np.uint8)
    image[:, :, 0] = 180
    ws._capture_result = {
        "source": "当前位姿",
        "view": "scanner_camera",
        "mode": "rgb",
        "image": image,
        "texture": image,
        "caption": "结果",
        "detail": "",
        "pose": {},
    }
    target = tmp_path / "capture.png"
    ws._on_capture_saved(None, {"file_path": str(target)})
    assert target.exists()
    from PIL import Image

    assert np.asarray(Image.open(target).convert("RGB"))[0, 0, 0] == 180
