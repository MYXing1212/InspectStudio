"""T29: 预览画面视野框、编号开关位置、gizmo 损坏帧常显。

三组断言分别对应现场反馈：

* Tracker 双目预览不该渲染 Scanner 的测量体（黄色线框）；
* 「标志点编号」开关必须在预览工具栏，而不是埋在「视图」选项卡里；
* 读回损坏时画布保留上一帧，工具坐标系必须跟那张帧一起常显，且拖动时
  不能被四路相机预览抢走帧预算。
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui, studio_state, studio_ui  # noqa: E402


_POSE = {
    "position_mm": [0.0, 0.0, 1000.0],
    "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
}


def _good() -> np.ndarray:
    return np.full((8, 8, 3), 60, dtype=np.uint8)


def _preview_workspace() -> tuple:
    """A bare workspace with a scene that records geometry removal."""
    removed: list[str] = []

    class _Scene:
        def has_geometry(self, name: str) -> bool:
            return True

        def remove_geometry(self, name: str) -> None:
            removed.append(name)

    class _Renderer:
        scene = _Scene()

        def setup_camera(self, *_args) -> None:
            pass

        def render_to_image(self):
            return _good()

    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.renderer = _Renderer()
    ws._added_props = {
        "tracker_head": object(),
        "scanner_fov": object(),
        "scanner_body": object(),
    }
    ws._hide_props = lambda prefix: []
    ws._restore_props = lambda hidden: None
    ws._preview_damaged = 0
    ws._preview_retries = 0
    ws._renderer_rebuilds = 0
    return ws, removed


def test_tracker_feed_hides_only_the_scanner_measurement_volume():
    """The yellow FOV box is a planning aid, not what a Tracker camera sees."""
    ws, removed = _preview_workspace()
    out = ws._render_camera_frame(_POSE, 60.0, hide_prefix="tracker_")
    assert out is not None
    assert "scanner_fov" in removed, "the FOV wire box still reaches the Tracker feed"
    assert "scanner_body" not in removed, "only the named prop may be hidden"
    assert "tracker_head" not in removed, "the prefix path still owns its own props"


def test_scanner_feed_keeps_its_own_measurement_volume():
    """Hiding by name must not leak into the Scanner's own preview."""
    ws, removed = _preview_workspace()
    assert ws._render_camera_frame(
        _POSE, 60.0, hide_prefix="scanner_"
    ) is not None
    assert "scanner_fov" not in removed


# ---------------------------------------------------------------------------
# Marker-ID switch placement
# ---------------------------------------------------------------------------


def test_marker_id_switch_sits_in_the_canvas_toolbar():
    """Regression guard for the requested control placement.

    The switch is a Ribbon control on the 视图 page「显示与叠加」group (the top
    chrome that replaced the flat toolbar), never a row buried in the right
    panel's view tab.
    """
    placed = {
        item.tag: (page.key, item.command)
        for page in studio_ui.RIBBON_PAGES
        for group in page.groups
        for item in group.items
    }
    assert placed["chk_marker_ids_toolbar"] == ("view", "marker_ids")

    # ... and it must not reappear inside the view section (a diagnostics
    # drawer since the 2026-12-07 audit).
    source = Path(studio_gui.__file__).read_text(encoding="utf-8")
    view_start = source.index("def _build_view_tab")
    view_end = source.index("def _build_capture_tab", view_start)
    assert "chk_marker_ids_toolbar" not in source[view_start:view_end]


def test_marker_id_action_still_round_trips_through_the_state():
    state = studio_state.StudioState()
    description = studio_state.apply_action(
        state, {"kind": "marker_ids", "value": False}
    )
    assert description == "marker_ids:off"
    assert state.show_marker_ids is False
    assert state.to_dict()["show_marker_ids"] is False


# ---------------------------------------------------------------------------
# Gizmo on a damaged read-back
# ---------------------------------------------------------------------------


def _gizmo_workspace(frame_current: bool) -> tuple:
    frame = np.eye(4)
    frame[:3, 3] = [300.0, -470.0, 500.0]
    composed: list[tuple] = []
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._populate_scene = lambda: None
    ws._update_pose_transforms = lambda: None
    ws._set_scene_camera = lambda: None
    ws._safe_render = lambda: np.full((4, 4, 3), 40, dtype=np.uint8)
    ws._frame_placeholder = False
    ws._frame_current = frame_current
    ws._gizmo_frame = lambda: frame
    camera = SimpleNamespace(tag="camera")
    ws._gizmo_camera = lambda: camera
    ws._gizmo_last_frame = frame.copy()
    ws._gizmo_last_camera = camera
    ws._compose_gizmo = (
        lambda rgb, f=None, c=None: composed.append((f, c)) or rgb
    )
    ws.dpg = SimpleNamespace(set_value=lambda *_args: None)
    return ws, composed, frame, camera


def test_a_damaged_read_keeps_the_gizmo_on_the_cached_picture():
    """A stale canvas must not silently drop the tool-frame manipulator."""
    ws, composed, _frame, camera = _gizmo_workspace(frame_current=False)
    ws.render_scene()
    assert len(composed) == 1, "the gizmo vanished on a damaged read-back"
    assert np.array_equal(composed[0][0], ws._gizmo_last_frame)
    assert composed[0][1] is camera


def test_a_drag_keeps_the_handle_live_on_a_damaged_read():
    """A grabbed handle must follow the cursor even when the canvas is stale."""
    ws, composed, frame, camera = _gizmo_workspace(frame_current=False)
    moved = frame.copy()
    moved[:3, 3] += [20.0, 0.0, 0.0]
    ws._gizmo_frame = lambda: moved
    ws._gizmo_drag = {"mode": "translate", "axis": 0}
    ws.render_scene()
    assert np.array_equal(composed[0][0], moved), "the handle froze mid-drag"


def test_a_complete_read_refreshes_the_cached_gizmo_pose():
    ws, composed, frame, camera = _gizmo_workspace(frame_current=True)
    moved = frame.copy()
    moved[:3, 3] += [20.0, 0.0, 0.0]
    ws._gizmo_frame = lambda: moved
    ws.render_scene()
    assert len(composed) == 1
    assert np.array_equal(ws._gizmo_last_frame, moved)
    assert composed[0][1] is camera


def test_gizmo_drag_defers_everything_but_the_stereo_previews():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._previews_pending = []
    ws.view_windows = {name: True for name in studio_state.VIEW_NAMES}
    ws._gizmo_drag = {"mode": "translate", "axis": 0}
    ws._queue_previews()
    assert ws._previews_pending == ["tracker_left", "tracker_right"]
