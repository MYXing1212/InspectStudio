"""T23: render performance -- no stutter, no black frames.

Pins the contracts of the performance rework:

* camera previews are time-sliced: one GPU render per pump tick, so a pose
  drag repaints the four windows across four frames instead of one 4x frame;
* the 3D canvas repaints at most ~30 fps while the pose changes (the flag
  stays armed and the freshest pose is painted on the next tick);
* a failed preview render keeps the previous frame instead of painting black;
* a coverage evaluation swaps the recoloured mesh into the live scene in
  place instead of forcing a full ``_populate_scene`` rebuild.
"""

import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import scan_coverage, studio_gui, studio_state  # noqa: E402


def _view_windows():
    return {name: True for name in studio_state.VIEW_NAMES}


class _PumpWorkspace:
    """Minimal workspace with every pump dependency stubbed out."""

    def __init__(self):
        self.state = studio_state.StudioState()
        self.payload = {}
        self.view_windows = _view_windows()
        self.frames = {}
        self.detections = {}
        self._previews_dirty = False
        self._previews_pending = []
        self._scene_dirty = False
        self._last_scene_paint = 0.0
        self._kin_demo = False
        self._playing = False
        self._turntable_geometry_stale = False
        self._pending_part_path = None
        self._scene_renders = [0]
        self._preview_renders = []
        self._update_scan_overlay = lambda: False
        self._pump_keys = lambda: None
        self._pump_commands = lambda: None
        self._pump_active_tab = lambda: None
        self._pump_window_state = lambda: None
        self._pump_layout = lambda: None
        self._pump_drag = lambda: None
        self._pump_wheel = lambda: None
        self._kin_demo_step = lambda: None
        self._load_part = lambda path: None
        self.render_scene = lambda: self._scene_renders.__setitem__(0, self._scene_renders[0] + 1)
        self._preview_context = lambda: {"ctx": True}
        self._render_preview_view = (
            lambda name, ctx: self._preview_renders.append(name)
        )

        # The class is a plain object, so attribute lookup would miss
        # _StudioWorkspace's methods.  Bind the real implementations that are
        # safe on a bare workspace; everything else keeps its stub above.
        for name in (
            "pump",
            "_queue_previews",
            "_requeue_failed_preview",
            "refresh_previews",
            "_scene_signature",
            "_add_material",
            "_scan_active",
            "_update_scan_overlay",
            "_scan_trace",
        ):
            setattr(
                self, name,
                getattr(studio_gui._StudioWorkspace, name).__get__(self),
            )


def test_queue_previews_coalesces_into_one_slice_per_open_window():
    ws = _PumpWorkspace()
    ws._queue_previews()
    ws._queue_previews()
    assert ws._previews_dirty is True
    assert ws._previews_pending == list(studio_state.VIEW_NAMES)


def test_refresh_previews_paints_stereo_pair_in_one_slice():
    ws = _PumpWorkspace()
    ws._queue_previews()
    ws.refresh_previews()
    # Both Tracker eyes are painted together, from the same pose snapshot.
    assert ws._preview_renders == ["tracker_left", "tracker_right"]
    assert ws._previews_pending == list(studio_state.VIEW_NAMES)[2:]
    # One more slice drains the remaining two windows.
    ws.refresh_previews()
    assert not ws._previews_pending
    assert ws._preview_renders == list(studio_state.VIEW_NAMES)
    ws.refresh_previews()  # idle call: all four at once
    assert len(ws._preview_renders) == 8


def test_pump_drains_the_preview_queue_across_ticks():
    ws = _PumpWorkspace()
    ws._queue_previews()
    ws.pump()
    assert ws._previews_dirty is True  # scanner slice still armed
    ws.pump()  # second slice drains the queue
    assert ws._previews_dirty is False  # queue settled


def test_pump_throttles_scene_repaints_to_the_frame_budget(monkeypatch):
    ws = _PumpWorkspace()
    ws._scene_dirty = True
    clock = {"now": 1000.0}
    monkeypatch.setattr(studio_gui.time, "perf_counter", lambda: clock["now"])
    ws.pump()
    assert ws._scene_renders[0] == 1
    assert ws._scene_dirty is False
    # A pose change 10 ms later: too soon to repaint -- the flag stays armed.
    ws._scene_dirty = True
    clock["now"] += 0.010
    ws.pump()
    assert ws._scene_renders[0] == 1
    assert ws._scene_dirty is True
    # The next tick past the budget paints the freshest pose.
    clock["now"] += 0.050
    ws.pump()
    assert ws._scene_renders[0] == 2
    assert ws._scene_dirty is False


def test_a_failed_preview_render_keeps_the_previous_frame():
    ws = _PumpWorkspace()
    previous = object()
    ws.frames["tracker_left"] = previous
    ws._render_camera_frame = lambda *a, **k: None
    ws._paint_preview = lambda name: None
    ws._seed_for = lambda *a: 1
    context = {
        "cameras_2d": [{"id": "L", "position_mm": [0, 0, 1000], "quaternion_wxyz": [1, 0, 0, 0], "fov_deg": 60.0}, {}],
        "markers": {"ids": [], "positions": [], "diameter_mm": 8.0},
        "workpiece": {"vertices": [], "triangles": []},
        "scanner_pose": {"position_mm": [0, 0, 0], "quaternion_wxyz": [1, 0, 0, 0]},
        "render_fov": 55.0, "fov_w": None, "fov_h": None,
        "dof_min": 350.0, "dof_max": 650.0,
    }
    studio_gui._StudioWorkspace._render_preview_view(ws, "tracker_left", context)
    assert ws.frames["tracker_left"] is previous  # no black frame ever painted


class _MeshOverlay:
    available = True

    def display_mesh(self):
        vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        triangles = np.array([[0, 1, 2]])
        return vertices, triangles


class _RecordingScene:
    def __init__(self):
        self.calls = []

    def add_geometry(self, name, geometry, material):
        self.calls.append(("add", name))

    def remove_geometry(self, name):
        self.calls.append(("remove", name))


def test_apply_scan_colors_swaps_the_mesh_in_place_without_a_rebuild():
    o3d = pytest.importorskip("open3d")
    import types

    ws = _PumpWorkspace()
    ws.o3d = o3d
    ws._scan = _MeshOverlay()
    ws._scan_mesh = None
    ws._scan_mesh_key = (0, 0)
    ws._imported_mesh = None
    ws._imported_bounds = None
    ws.scene = _RecordingScene()
    ws.rendering = types.SimpleNamespace(
        MaterialRecord=lambda: type("Material", (), {})()
    )
    ws._added_props = {}
    ws._trace_scene_item = lambda *a: None
    ws._urdf = None
    ws._scene_signature_cache = studio_gui._StudioWorkspace._scene_signature(ws)
    result = scan_coverage.ScanResult(
        coverage=np.array([1.0, 0.5, 0.0]), ratio=0.5, covered=1, total=2, available=True
    )
    studio_gui._StudioWorkspace._apply_scan_colors(ws, result)
    assert ("remove", "workpiece") in ws.scene.calls
    assert ("add", "workpiece") in ws.scene.calls
    # The signature cache survives: the next pump must not rebuild the workcell.
    assert ws._scene_signature_cache is not None
    assert ws._scene_dirty is True


class _TransformScene:
    """Scene double that records transforms and refuses to be rebuilt."""

    def __init__(self):
        self.transforms = {}
        self.rebuilds = []

    def add_geometry(self, name, geometry, material):
        self.rebuilds.append(("add", name))

    def remove_geometry(self, name):
        self.rebuilds.append(("remove", name))

    def clear_geometry(self):
        self.rebuilds.append(("clear",))

    def set_geometry_transform(self, name, transform):
        self.transforms[name] = np.asarray(transform, dtype=float)


def _pose_workspace(frames_now, frames_built):
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.state = studio_state.StudioState()
    ws.payload = {}
    ws.scene = _TransformScene()
    ws._current_frames = lambda payload=None: [
        np.asarray(f, dtype=float).tolist() for f in frames_now
    ]
    ws._pose_bindings = [("urdf:link_1:0", 1), ("scanner_body", len(frames_built) - 1)]
    ws._pose_ref_frames = [np.asarray(f, dtype=float) for f in frames_built]
    ws._pose_ref_inverse = [np.linalg.inv(f) for f in ws._pose_ref_frames]
    ws._pose_ref_source = "kinematics"
    ws._robot_kin = types.SimpleNamespace(dof=len(frames_built))
    ws.state.joint_angles = [0.0] * len(frames_built)
    ws._scene_signature_cache = ("cached",)
    return ws


def _translated(x):
    matrix = np.eye(4)
    matrix[0, 3] = x
    return matrix


def test_a_joint_change_moves_geometry_instead_of_rebuilding_it():
    """The drag path must be matrix updates only -- no clear, no re-add.

    Measured on this machine the rebuild path cost ~29 ms per frame and made
    Filament drop whole frames (50 of 200 black at 900x600). Every object the
    arm and the scanner consist of is already uploaded, so a pose change is
    ``frame_now @ inv(frame_built)`` per object.
    """
    built = [np.eye(4) for _ in range(7)]
    now = [np.eye(4) for _ in range(7)]
    now[1] = _translated(250.0)
    now[6] = _translated(30.0)
    ws = _pose_workspace(now, built)

    moved = studio_gui._StudioWorkspace._update_pose_transforms(ws)

    assert moved == 2
    assert set(ws.scene.transforms) == {"urdf:link_1:0", "scanner_body"}
    assert ws.scene.transforms["urdf:link_1:0"][0, 3] == pytest.approx(250.0)
    assert ws.scene.transforms["scanner_body"][0, 3] == pytest.approx(30.0)
    assert ws.scene.rebuilds == [], "a pose change must not touch scene membership"
    assert ws._scene_signature_cache == ("cached",)


def test_a_rotated_joint_is_carried_by_the_same_delta():
    """Rotation, not just translation: the delta is a full rigid transform."""
    built = [np.eye(4) for _ in range(7)]
    now = [np.eye(4) for _ in range(7)]
    angle = np.radians(35.0)
    now[1][:3, :3] = np.array(
        [[np.cos(angle), -np.sin(angle), 0.0],
         [np.sin(angle), np.cos(angle), 0.0],
         [0.0, 0.0, 1.0]]
    )
    now[1][:3, 3] = [120.0, -60.0, 400.0]
    ws = _pose_workspace(now, built)

    studio_gui._StudioWorkspace._update_pose_transforms(ws)

    applied = ws.scene.transforms["urdf:link_1:0"]
    assert np.allclose(applied, now[1])
    point = np.array([10.0, 0.0, 0.0, 1.0])
    assert np.allclose(applied @ point, now[1] @ point)


def test_a_changed_chain_invalidates_the_pose_table():
    """A different DOF or frame convention must fall back to a rebuild.

    Moving a link with a delta from another chain would place it somewhere
    plausible-looking but wrong -- worse than one slow frame.
    """
    built = [np.eye(4) for _ in range(7)]
    ws = _pose_workspace([np.eye(4) for _ in range(5)], built)

    assert studio_gui._StudioWorkspace._update_pose_transforms(ws) == 0
    assert ws._scene_signature_cache is None, "the next frame must rebuild"
    assert ws.scene.transforms == {}

    ws = _pose_workspace([np.eye(4) for _ in range(7)], built)
    ws._pose_ref_source = "payload"  # table built from the other convention
    assert studio_gui._StudioWorkspace._update_pose_transforms(ws) == 0
    assert ws._scene_signature_cache is None


def test_a_joint_change_does_not_invalidate_the_rebuild_signature():
    """The signature only describes structure once a URDF drives the arm.

    If the joint vector stayed in it, every drag frame would clear and rebuild
    the workcell -- the exact behaviour that produced black frames.
    """
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.state = studio_state.StudioState()
    ws.payload = {}
    ws._imported_mesh = None
    ws._imported_bounds = None
    ws._urdf = types.SimpleNamespace(source="demo.urdf")
    ws.state.joint_angles = [0.0] * 6
    before = studio_gui._StudioWorkspace._scene_signature(ws)
    ws.state.joint_angles = [0.4, -0.2, 0.1, 0.0, 0.7, 0.0]
    assert studio_gui._StudioWorkspace._scene_signature(ws) == before

    # Without a URDF the arm is a line skeleton built from those frames, so the
    # pose has to stay in the signature.
    ws._urdf = None
    ws.state.joint_angles = [0.0] * 6
    before = studio_gui._StudioWorkspace._scene_signature(ws)
    ws.state.joint_angles = [0.4, -0.2, 0.1, 0.0, 0.7, 0.0]
    assert studio_gui._StudioWorkspace._scene_signature(ws) != before


def test_a_lost_frame_is_retried_before_the_last_good_frame_is_reused():
    """One re-render recovers a dropped frame; only then fall back.

    Filament occasionally returns an all-black image even when nothing in the
    scene changed. Measured 2/2 recoveries on the first retry, so retrying is
    what keeps a lost frame from being painted as black.
    """
    black = np.zeros((4, 4, 3), np.uint8)
    good = np.full((4, 4, 3), 80, np.uint8)
    previous = np.full((4, 4, 3), 40, np.uint8)

    class _FlakyRenderer:
        def __init__(self, frames):
            self.frames = list(frames)

        def render_to_image(self):
            return self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]

    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.renderer = _FlakyRenderer([black, good])
    ws._last_good_scene = previous
    ws._renderer_rebuilds = 0
    ws._render_retries = 0

    assert np.array_equal(ws._safe_render(), good)
    assert ws._render_retries == 1
    assert ws._renderer_rebuilds == 0
    assert np.array_equal(ws._last_good_scene, good)


def test_restoring_a_hidden_prop_reapplies_its_pose():
    """A prop put back after a preview render must not snap to the build pose.

    ``_hide_props`` / ``_restore_props`` delete and re-add the entity, and a
    freshly added entity starts with an identity transform. Without replaying
    the pose table the scanner would jump back to where it was built the first
    time a sensor preview rendered -- a bug that only shows up with a preview
    window open, which is exactly where nobody looks during a drag.
    """
    built = [np.eye(4) for _ in range(7)]
    now = [np.eye(4) for _ in range(7)]
    now[6] = _translated(75.0)
    ws = _pose_workspace(now, built)
    ws.renderer = types.SimpleNamespace(scene=ws.scene)
    ws._added_props = {"scanner_body": (object(), object())}

    studio_gui._StudioWorkspace._restore_props(ws, ["scanner_body"])

    assert ("add", "scanner_body") in ws.scene.rebuilds
    assert ws.scene.transforms["scanner_body"][0, 3] == pytest.approx(75.0)


def test_failed_preview_is_requeued_with_a_hard_cap():
    ws = _PumpWorkspace()
    ws._queue_previews()
    for _ in range(5):
        studio_gui._StudioWorkspace._requeue_failed_preview(ws, "tracker_left")
    assert ws._previews_pending.count("tracker_left") == 1
    assert ws._preview_retry_streak["tracker_left"] == 3
    assert ws._previews_dirty is True
