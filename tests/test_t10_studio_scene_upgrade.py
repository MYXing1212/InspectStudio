"""T10: permanent scene tree, sensor props, CAD import and black-frame recovery."""

import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import scene_props, studio_gui, studio_state  # noqa: E402


# ---------------------------------------------------------------------------
# 3D sensor props
# ---------------------------------------------------------------------------
def test_tracker_props_cover_every_camera_and_reach_the_floor():
    """The Tracker is one crossbar stereo head on a three-legged tripod.

    Modelled after the reference photo (a survey Tracker): the two fixed
    cameras are the two ends of a single crossbar, and a single tripod stands
    under the crossbar midpoint.  It is *not* two independent columns -- that
    earlier model was the reason the scene did not look like the hardware.
    """
    o3d = pytest.importorskip("open3d")
    cameras = [
        {
            "id": "CAM_L",
            "position_mm": [0.0, 1800.0, 2100.0],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "baseline_mm": 120.0,
        },
        {
            "id": "CAM_R",
            "position_mm": [0.0, -1800.0, 2100.0],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        },
    ]
    props = scene_props.build_tracker_props(o3d, cameras)
    names = [item[0] for item in props]
    assert "tracker_body_0" in names and "tracker_body_1" in names
    assert "tracker_lens_0_l" in names and "tracker_lens_1_r" in names
    assert "tracker_stand_0" in names and "tracker_base_1" in names
    # New hardware-faithful parts: a shared crossbar, the status module and
    # three tripod legs (each tagged tracker_base_<leg+1>).
    assert "tracker_crossbar" in names
    assert "tracker_module" in names and "tracker_status" in names
    assert "tracker_base_1" in names and "tracker_base_2" in names and "tracker_base_3" in names
    for _name, mesh, _colour in props:
        assert len(mesh.vertices) > 0
    # Single central column: floor up to just below the crossbar midpoint.
    stand = next(mesh for name, mesh, _ in props if name == "tracker_stand_0")
    points = np.asarray(stand.vertices)
    assert points[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert points[:, 2].max() == pytest.approx(2100.0 - 60.0, abs=1e-3)
    # Crossbar spans between the two camera heads.
    bar = next(mesh for name, mesh, _ in props if name == "tracker_crossbar")
    bar_points = np.asarray(bar.vertices)
    # The bar is centred on the midpoint (y=0) and runs along Y here.
    assert bar_points[:, 1].min() <= -1700.0
    assert bar_points[:, 1].max() >= 1700.0


def test_scanner_prop_follows_the_tool_frame():
    o3d = pytest.importorskip("open3d")
    frame = np.eye(4)
    frame[:3, 3] = [300.0, -200.0, 900.0]
    props = scene_props.build_scanner_prop(o3d, frame, focus=[320.0, -130.0, 60.0])
    names = {item[0] for item in props}
    assert {"scanner_mount", "scanner_body", "scanner_lens_main", "scanner_fov"} <= names
    body = next(mesh for name, mesh, _, _ in props if name == "scanner_body")
    centre = np.asarray(body.get_center())
    assert centre[0] == pytest.approx(300.0, abs=1e-3)
    assert centre[1] == pytest.approx(-200.0, abs=1e-3)
    # The body sits behind the ring plane (the ring is the frontmost part), so
    # its centre is the tool-frame offset, not the cage plane at 1000.
    assert centre[2] == pytest.approx(900.0 + scene_props._BODY_CENTRE_LOCAL[2], abs=1e-3)
    fov = next(mesh for name, mesh, _, _ in props if name == "scanner_fov")
    # 4 corner rays + near cap + far cap = 12 segments (T22 measurement volume).
    assert len(fov.lines) == 12

    rotated = np.array(frame, copy=True)
    rotated[:3, 3] = [10.0, 20.0, 30.0]
    moved = scene_props.build_scanner_prop(o3d, rotated, focus=[320.0, -130.0, 60.0])
    moved_body = next(mesh for name, mesh, _, _ in moved if name == "scanner_body")
    assert np.asarray(moved_body.get_center())[0] == pytest.approx(10.0, abs=1e-3)


def test_scanner_measurement_volume_rides_the_sensor_frame_rigidly():
    """The volume must follow the wrist pose, not re-aim at the workpiece.

    The operator's core ask: rotate the wrist and the drawn measurement
    volume rotates with it.  The exact sensor frame wins over any focus
    re-aim, and the rectangular FOV/DOF numbers shape the prism.
    """
    o3d = pytest.importorskip("open3d")
    frame = np.eye(4)
    frame[:3, 3] = [300.0, -200.0, 900.0]
    sensor = np.array(frame, copy=True)
    sensor[:3, :3] = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    sensor[:3, 3] = [300.0, -200.0, 1020.0]
    props = scene_props.build_scanner_prop(
        o3d, frame, sensor_frame=sensor,
        fov_width_deg=38.26, fov_height_deg=21.94, near_mm=350.0, far_mm=650.0,
    )
    volume = next(mesh for name, mesh, _, _ in props if name == "scanner_fov")
    points = np.asarray(volume.points)
    assert len(points) == 8
    assert len(volume.lines) == 12
    # The near cap sits 350 mm along the sensor's +Z, centred on its origin.
    near_cap = points[:4]
    assert np.allclose(near_cap[:, 2], 1020.0 + 350.0, atol=1e-9)
    assert np.allclose(near_cap.mean(axis=0)[:2], [300.0, -200.0], atol=1e-9)
    # The far cap spans the full rectangular FOV at the far DOF bound.  The
    # sensor frame's local X maps to world +Y here (its rotation is +90° about
    # Z), so the world X span equals the *height* FOV and vice versa.
    far_cap = points[4:]
    half_w = 650.0 * math.tan(math.radians(38.26) * 0.5)
    half_h = 650.0 * math.tan(math.radians(21.94) * 0.5)
    assert np.allclose(np.abs(far_cap[:, 0] - 300.0).max(), half_h, atol=1e-6)
    assert np.allclose(np.abs(far_cap[:, 1] + 200.0).max(), half_w, atol=1e-6)


def test_measurement_volume_lines_shape_and_dof_truncation():
    points, segments = scene_props.measurement_volume_lines(
        np.eye(4), 38.26, 21.94, 350.0, 650.0
    )
    assert points.shape == (8, 3)
    assert segments.shape == (12, 2)
    # Near plane width is smaller than the far plane width (a true pyramid).
    near_width = float(np.abs(points[:4, 0]).max() * 2.0)
    far_width = float(np.abs(points[4:, 0]).max() * 2.0)
    assert near_width < far_width
    assert np.allclose(points[:4, 2], 350.0)
    assert np.allclose(points[4:, 2], 650.0)


def test_fit_camera_frames_an_imported_part():
    centre, distance = scene_props.fit_camera_to_bounds(
        [-50.0, -100.0, 0.0], [450.0, 200.0, 200.0]
    )
    assert centre == pytest.approx([200.0, 50.0, 100.0])
    assert 600.0 <= distance <= 3200.0
    assert distance > 250.0  # comfortably outside the part's bounding sphere


# ---------------------------------------------------------------------------
# Black-frame detection and recovery
# ---------------------------------------------------------------------------
def test_blank_frame_detects_black_and_keeps_real_images():
    assert studio_gui._StudioWorkspace._blank_frame(np.zeros((4, 4, 3), np.uint8))
    assert studio_gui._StudioWorkspace._blank_frame(np.array([]))
    bright = np.full((4, 4, 3), 90, dtype=np.uint8)
    assert not studio_gui._StudioWorkspace._blank_frame(bright)


class _FakeScene:
    def clear_geometry(self):
        pass

    def add_geometry(self, *_args, **_kwargs):
        pass

    def set_background(self, *_args):
        pass

    def set_lighting(self, *_args):
        pass

    def show_ground_plane(self, *_args):
        pass


class _FakeRenderer:
    def __init__(self, frames):
        # Keep the shared list: rebuilding the renderer must see the frames
        # already consumed by the first (black) render.
        self.frames = frames
        self.scene = _FakeScene()

    def render_to_image(self):
        frame = self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]
        return frame


def _render_workspace(frames):
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.scene = _FakeScene()
    ws.rendering = types.SimpleNamespace(
        OffscreenRenderer=lambda _w, _h: _FakeRenderer(frames)
    )
    ws.renderer = ws.rendering.OffscreenRenderer(960, 600)
    ws._populate_scene = lambda: None
    ws._set_scene_camera = lambda: None
    ws._last_good_scene = None
    ws._renderer_rebuilds = 0
    return ws


def test_safe_render_does_not_rebuild_after_a_black_frame():
    """A black frame is a valid render result, never a reason to rebuild.

    Rebuilding the offscreen renderer mid-session used to free a Filament
    scene whose Renderable still held the unlitBackground MaterialInstance,
    aborting the process. The renderer must live for the whole GUI session.
    """
    black = np.zeros((2, 2, 3), np.uint8)
    ws = _render_workspace([black])
    first_renderer = ws.renderer
    rgb = ws._safe_render()
    # With no complete frame to fall back to, the canvas gets the plain
    # background -- never the all-zero buffer, which is what the operator
    # reports as a black hole cut into the workcell.
    assert rgb.shape == (studio_gui._SCENE_H, studio_gui._SCENE_W, 3)
    assert np.all(rgb == np.asarray(studio_gui._SCENE_BG_RGB, dtype=np.uint8))
    assert ws._frame_placeholder is True
    assert ws._renderer_rebuilds == 0
    assert ws.renderer is first_renderer, "a black frame must not replace the renderer"
    assert ws._last_good_scene is None


def test_safe_render_falls_back_to_last_good_frame():
    black = np.zeros((2, 2, 3), np.uint8)
    good = np.full((2, 2, 3), 70, np.uint8)
    ws = _render_workspace([black])
    ws._last_good_scene = good
    first_renderer = ws.renderer
    assert np.array_equal(ws._safe_render(), good)
    assert ws._renderer_rebuilds == 0
    assert ws.renderer is first_renderer


def test_studio_rotation_never_rebuilds_renderer():
    """40 rotating black frames across both poles must never rebuild Filament.

    This is the field-crash path: drag -> dirty -> render_scene -> black frame
    used to construct a second OffscreenRenderer whose teardown aborted the
    process. It also pins the camera-up fix: view and up must stay non-collinear
    at every reachable pitch.
    """
    black = np.zeros((2, 2, 3), np.uint8)

    class _RotatingRenderer:
        def __init__(self):
            self.scene = _FakeScene()
            self.cameras = []

        def setup_camera(self, *_args):
            self.cameras.append(tuple(_args))

        def render_to_image(self):
            return black

    created = {"n": 0}

    def factory(_w, _h):
        created["n"] += 1
        return _RotatingRenderer()

    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.rendering = types.SimpleNamespace(OffscreenRenderer=factory)
    ws.renderer = factory(960, 600)
    ws.scene = ws.renderer.scene
    ws._populate_scene = lambda: None
    ws._last_good_scene = None
    ws._renderer_rebuilds = 0
    ws._scene_signature_cache = None
    ws._yaw, ws._pitch = -0.85, -1.4
    ws._center = np.zeros(3)
    ws._distance = 1650.0
    first_renderer = ws.renderer

    for frame in range(40):
        ws._yaw += 0.05
        ws._pitch = -1.4 + frame * (2.8 / 39.0)
        ws._set_scene_camera()  # real implementation: no instance override
        result = ws._safe_render()
        assert isinstance(result, np.ndarray)
        assert result.shape == (studio_gui._SCENE_H, studio_gui._SCENE_W, 3)
        assert ws._renderer_rebuilds == 0, f"rebuild on rotating frame {frame}"
        assert ws.renderer is first_renderer

    assert created["n"] == 1, "exactly one renderer for the whole session"
    cameras = ws.renderer.cameras
    assert len(cameras) == 40
    for _fov, center, eye, up, *_rest in cameras:
        view = np.asarray(eye, dtype=float) - np.asarray(center, dtype=float)
        view /= np.linalg.norm(view)
        upv = np.asarray(up, dtype=float)
        assert abs(float(upv @ upv) - 1.0) < 1e-6, "up must stay a unit vector"
        # A fixed world-Z up reaches |dot| = sin(1.4) = 0.985 at the poles;
        # switching to world-Y keeps this below 0.9 for every reachable angle.
        assert abs(float(view @ upv)) < 0.9, "up must not align with view"


def test_render_exception_falls_back_to_last_good_without_rebuilding():
    """A render_to_image exception must never replace the renderer.

    The lead's minimal reproduction showed that even clear_geometry + del +
    gc.collect before building a replacement still aborts in Filament. So the
    exception path is last-good fallback only, with an all-black array as the
    last resort -- no rebuild, no scene clearing, no collection.
    """
    good = np.full((2, 2, 3), 90, np.uint8)

    class _FailingScene(_FakeScene):
        def clear_geometry(self):
            pytest.fail("an exception fallback must not clear the live scene")

    class _FailingRenderer:
        def __init__(self):
            self.scene = _FailingScene()

        def render_to_image(self):
            raise RuntimeError("GPU lost")

    ws = object.__new__(studio_gui._StudioWorkspace)
    first_renderer = _FailingRenderer()
    ws.renderer = first_renderer
    ws.scene = first_renderer.scene
    ws.rendering = types.SimpleNamespace(
        OffscreenRenderer=lambda _w, _h: pytest.fail(
            "a render exception must never construct a second OffscreenRenderer"
        )
    )
    ws._scene_signature_cache = None
    ws._last_good_scene = good
    ws._renderer_rebuilds = 0

    # With a cached frame: return it, renderer and scene untouched.
    assert np.array_equal(ws._safe_render(), good)
    assert ws.renderer is first_renderer
    assert ws._renderer_rebuilds == 0

    # Without one: the plain background at the canvas size, still no rebuild.
    ws._last_good_scene = None
    result = ws._safe_render()
    assert result.shape == (studio_gui._SCENE_H, studio_gui._SCENE_W, 3)
    assert np.all(result == np.asarray(studio_gui._SCENE_BG_RGB, dtype=np.uint8))
    assert ws.renderer is first_renderer
    assert ws._renderer_rebuilds == 0


# ---------------------------------------------------------------------------
# Workpiece import through the paused pump
# ---------------------------------------------------------------------------
def _tiny_stl(path: Path) -> None:
    path.write_text(
        """solid part
facet normal 0 0 1
 outer loop
  vertex 0 0 0
  vertex 10 0 0
  vertex 0 10 0
 endloop
endfacet
endsolid part
""",
        encoding="ascii",
    )


def test_part_dialog_callback_only_defers_and_pump_imports(tmp_path):
    o3d = pytest.importorskip("open3d")
    part = tmp_path / "part.stl"
    _tiny_stl(part)
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = types.SimpleNamespace(
        show_item=lambda tag: None,
        set_value=lambda tag, value: None,
    )
    ws.state = studio_state.StudioState()
    ws.o3d = o3d
    ws.payload = {}
    ws._pending_part_path = None
    ws._imported_mesh = None
    ws._imported_bounds = None
    ws._center = np.array([250.0, -150.0, 350.0])
    ws._distance = 1650.0
    ws._scene_dirty = False
    ws._playing = False
    ws._previews_dirty = False
    views = []
    ws._queue_previews = lambda: views.append(True)
    ws._refresh_labels = lambda: None
    # The GPU work is covered by the render tests above; here we only care
    # that the deferred import happened inside pump().
    ws.render_scene = lambda **_: np.zeros((2, 2, 3), np.uint8)
    ws.refresh_previews = lambda: None
    ws._current_frames = lambda: []
    ws._sync_tree_checks = lambda: None

    ws._on_part_selected(None, {"file_path": str(tmp_path), "file_name": "part.stl"})
    assert ws._pending_part_path == str(part)
    assert ws._imported_mesh is None, "the callback must not triangulate inline"

    ws.pump()
    assert ws._imported_mesh is not None
    assert len(ws._imported_mesh.vertices) == 3
    assert ws.state.part_path == str(part)
    assert ws.state.part_triangles == 1
    assert views, "pump must queue the camera previews after an import"
    assert ws.state.layers["heatmap"] is False, "stale box heatmap must be hidden"
    assert ws._center == pytest.approx([(10 - 0) / 2, (10 - 0) / 2, 0.0])


def test_scene_tree_is_permanent_and_scanner_is_a_layer():
    assert "场景树" not in studio_state.RIBBON_TABS
    assert "scanner" in studio_state.StudioState().layers
    assert ("sensor_scanner", "末端 3D Scanner", "scanner") in studio_state.SCENE_TREE
    assert studio_gui._layer_group("scanner_body") == "scanner"
    assert studio_gui._layer_group("tracker_body_0") == "tracker"
