"""T11: regression tests for the GUI/3D audit fixes (R1-R4, QA-A1..A7).

Every test drives a real implementation path with a fake DearPyGui scene
(recording geometry/material/values) or a real head-less Open3D object. No
window is ever created, so the suite runs on a display-free machine.
"""

from __future__ import annotations

import sys
import types
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import (  # noqa: E402
    robot_kinematics,
    scene_builder,
    scene_props,
    studio_gui,
    studio_state,
    urdf_visual,
    visualizer,
)

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "configs" / "demo_arm.urdf"


# ---------------------------------------------------------------------------
# Fakes shared across tests
# ---------------------------------------------------------------------------
class _FakeDpg:
    """Minimal DearPyGui stand-in that records widget tags and values."""

    def __init__(self) -> None:
        self.values: dict = {}
        self.slider_tags: list = []
        self.slider_kwargs: dict = {}
        self.configured: dict = {}
        self.text_tags: list = []
        self.deleted: list = []
        self.mouse_pos = (100.0, 100.0)

    def set_value(self, tag, value):
        self.values[tag] = value

    def get_value(self, tag):
        return self.values.get(tag)

    def get_mouse_pos(self, **_kwargs):
        return self.mouse_pos

    def configure_item(self, tag, **kwargs):
        self.values[f"{tag}:items"] = kwargs.get("items")
        self.configured.setdefault(tag, {}).update(kwargs)

    def does_item_exist(self, _tag):
        return True

    def delete_item(self, tag):
        self.deleted.append(tag)

    def add_text(self, *args, **kwargs):
        if kwargs.get("tag"):
            self.text_tags.append(kwargs["tag"])

    def add_slider_float(self, *args, **kwargs):
        if kwargs.get("tag"):
            self.slider_tags.append(kwargs["tag"])
            self.slider_kwargs[kwargs["tag"]] = dict(kwargs)

    def show_item(self, _tag):
        pass

    @contextmanager
    def group(self, **_kwargs):
        yield


class _RecordingScene:
    """Open3D scene double: keeps the material used for each named geometry."""

    def __init__(self) -> None:
        self.items: dict = {}

    def clear_geometry(self):
        self.items.clear()

    def add_geometry(self, name, _geometry, material):
        self.items[name] = material

    def set_background(self, *_args):
        pass

    def set_lighting(self, *_args):
        pass

    def show_ground_plane(self, *_args):
        pass


def _gui_workspace():
    """Bare workspace with only the attributes GUI callbacks touch."""
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _FakeDpg()
    ws.state = studio_state.StudioState()
    ws.payload = {}
    ws._replans = 0
    ws._robot_kin = None
    ws._urdf = None
    ws._scene_dirty = False
    ws._previews_dirty = False
    ws._scene_signature_cache = None
    ws._joint_slider_rows = 0
    ws._joint_slider_rows_built = -1
    ws._imported_mesh = None
    ws._imported_bounds = None
    ws._imported_geometry = None
    return ws


def _seven_axis_urdf() -> str:
    lines = ['<robot name="seven_axis">']
    for index in range(8):
        lines.append(
            f'<link name="l{index}"><visual><geometry>'
            f'<box size="0.1 0.1 0.1"/></geometry></visual></link>'
        )
    for index in range(7):
        lines.append(
            f'<joint name="j{index}" type="revolute">'
            f'<parent link="l{index}"/><child link="l{index + 1}"/>'
            f'<origin xyz="0 0 0.1"/><axis xyz="0 0 1"/>'
            f'<limit lower="-3.14" upper="3.14" effort="1" velocity="1"/>'
            f'</joint>'
        )
    lines.append("</robot>")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# T1 (QA-B1): _load_urdf full implementation trace
# ---------------------------------------------------------------------------
def test_load_urdf_success_populates_state_kinematics_and_dirty_flag():
    ws = _gui_workspace()
    path = str(DEMO)
    ws._load_urdf(path)
    assert len(ws.state.joint_limits) == 6
    assert ws._robot_kin is not None and ws._robot_kin.dof == 6
    assert ws._scene_dirty is True
    assert ws.state.urdf_link_count == 7
    assert ws.state.last_action == f"urdf:{path}"
    # The teach panel was rebuilt to match the 6-axis model.
    assert ws._joint_slider_rows == 6
    assert ws.dpg.slider_tags == [f"kin_joint_{i}" for i in range(6)]


def test_load_urdf_parse_failure_is_reported_without_raising(monkeypatch):
    ws = _gui_workspace()

    def boom(_path):
        raise ValueError("bad xml")

    monkeypatch.setattr(studio_gui.urdf_visual, "parse_urdf_visual", boom)
    ws._load_urdf("broken.urdf")
    assert ws.state.last_action == "urdf:failed:ValueError"
    assert ws._robot_kin is None
    assert ws._scene_dirty is False


def test_load_urdf_non_chain_keeps_scene_renderable(monkeypatch):
    ws = _gui_workspace()
    robot = urdf_visual.UrdfRobotVisual(
        name="non_chain", source="<inline>",
        links=[urdf_visual.UrdfLink("base")], joints=[],
    )
    monkeypatch.setattr(
        studio_gui.urdf_visual, "parse_urdf_visual", lambda _path: robot
    )
    ws._load_urdf("non_chain.urdf")
    # RobotKinematics raised ValueError -> teaching model disabled, but the
    # visual robot is still loaded and the 3D scene is scheduled to repaint.
    assert ws._robot_kin is None
    assert ws._urdf is robot
    assert ws._scene_dirty is True
    assert ws.state.urdf_link_count == 1


# ---------------------------------------------------------------------------
# T2 (QA-B2): _populate_scene + _add_material through a recording scene
# ---------------------------------------------------------------------------
def _scene_workspace():
    o3d = pytest.importorskip("open3d")
    rendering = pytest.importorskip("open3d.visualization.rendering")
    ws = _gui_workspace()
    ws.o3d = o3d
    ws.rendering = rendering
    ws.scene = _RecordingScene()
    ws.payload = {
        "scene_dataset": {
            "workpiece": {
                "vertices": [[0, 0, 0], [10, 0, 0], [0, 10, 0]],
                "triangles": [[0, 1, 2]],
            },
            "cameras": [
                {"id": "CAM_L", "position_mm": [0, 1800, 2100],
                 "quaternion_wxyz": [1, 0, 0, 0]}
            ],
        },
        "coverage_payload": {},
        "trajectory_payload": {},
        "link_frames": [np.eye(4) for _ in range(7)],
    }
    return ws, o3d


def test_populate_scene_skips_disabled_layers():
    ws, _o3d = _scene_workspace()
    ws.state.layers["tracker"] = False
    ws.state.layers["scanner"] = False
    ws._populate_scene()
    names = list(ws.scene.items)
    assert not any(name.startswith("tracker") for name in names)
    assert not any(name.startswith("scanner") for name in names)
    assert "workpiece" in names  # enabled layer still present


def test_populate_scene_imported_part_replaces_standin_box():
    ws, o3d = _scene_workspace()
    src = ws.payload["scene_dataset"]["workpiece"]
    imported = visualizer._make_mesh(
        o3d, src["vertices"], src["triangles"], (0.8, 0.8, 0.8)
    )
    ws._imported_mesh = imported
    ws._imported_bounds = (np.zeros(3), np.ones(3) * 10)
    ws._populate_scene()
    names = list(ws.scene.items)
    assert "workpiece" not in names, "stand-in box must be hidden"
    assert "__imported_part__" in names, "imported CAD mesh must be drawn"


def test_populate_scene_adds_tracker_and_scanner_props():
    ws, _o3d = _scene_workspace()
    ws._populate_scene()
    names = set(ws.scene.items)
    assert "tracker_body_0" in names
    assert "scanner_body" in names
    assert "tracker_cameras" in names


def test_add_material_matte_uses_rough_non_metallic_shading():
    ws, o3d = _scene_workspace()
    frame = np.eye(4)
    props = scene_props.build_scanner_prop(o3d, frame, focus=[10, 0, 0])
    shader_by_name = {name: shader for name, _g, _c, shader in props}
    assert shader_by_name["scanner_body"] == "defaultLit"
    for name, geometry, _colour, shader in props:
        ws._add_material(name, geometry, shader,
                         matte=(shader == "defaultLit"))
    body = ws.scene.items["scanner_body"]
    assert float(body.base_roughness) == pytest.approx(0.95, abs=0.02)
    assert float(body.base_metallic) == pytest.approx(0.0, abs=1e-6)


def test_add_material_default_unlit_sets_point_size_for_point_clouds():
    """T16/QA: point clouds arrive as "defaultUnlit"; the old branch tested a
    bare "unlit" that no caller passes, so point_size was silently dropped and
    marker/heat-map points rendered at the default tiny size."""
    ws, o3d = _scene_workspace()
    cloud = o3d.geometry.PointCloud()
    # Two points, not one: a cloud collapsed to a single repeated point has a
    # zero-extent AABB, which Filament rejects with a fatal precondition, so
    # _add_material deliberately skips it (see test_t23's empty-geometry case).
    cloud.points = o3d.utility.Vector3dVector(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    )
    ws._add_material("__points__", cloud, "defaultUnlit")
    material = ws.scene.items["__points__"]
    assert float(material.point_size) == pytest.approx(
        float(visualizer.POINT_SIZE_PX), abs=1e-6
    ), "defaultUnlit point clouds must carry the project point size"
    # A lit mesh must NOT receive the project point size (it is a mesh shader).
    ws._add_material("__mesh__", cloud, "defaultLit", matte=True)
    assert float(ws.scene.items["__mesh__"].point_size) != pytest.approx(
        float(visualizer.POINT_SIZE_PX), abs=1e-6
    ), "only unlit point clouds should get the enlarged point size"


def test_populate_scene_signature_cache_skips_rebuild_when_unchanged():
    ws, _o3d = _scene_workspace()

    class CountingScene(_RecordingScene):
        def __init__(self):
            super().__init__()
            self.clears = 0

        def clear_geometry(self):
            self.clears += 1
            super().clear_geometry()

    ws.scene = CountingScene()
    ws._populate_scene()
    assert ws.scene.clears == 1
    ws._populate_scene()  # identical signature -> no work
    assert ws.scene.clears == 1
    ws.state.joint_angles = [0.1] + [0.0] * 5
    ws._populate_scene()  # joint change -> rebuild
    assert ws.scene.clears == 2


def test_replan_invalidates_scene_cache_when_payload_mutates_in_place():
    ws, _o3d = _scene_workspace()
    ws._populate_scene()
    cached = ws._scene_signature_cache
    assert cached is not None
    ws.on_replan = lambda _state: {"coverage_payload": {"global_coverage": 0.9}}
    ws._queue_previews = lambda: None
    ws._on_replan_clicked()
    # The payload id is unchanged by .update(), but the cache must be dropped
    # so the next frame re-tessellates the new scene.
    assert id(ws.payload) == cached[0]
    assert ws._scene_signature_cache is None
    assert ws._scene_dirty is True


# ---------------------------------------------------------------------------
# T3 (QA-B3): drag callback -> pump decoupling
# ---------------------------------------------------------------------------
def test_drag_callback_only_stashes_request_without_touching_dpg_or_gpu():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._drag_mouse = None

    def forbidden(*_a, **_k):
        raise AssertionError("DPG/GPU must not be touched in a drag callback")

    ws.dpg = types.SimpleNamespace(get_mouse_pos=forbidden)
    ws.renderer = types.SimpleNamespace(render_to_image=forbidden)
    ws._on_scene_drag(None, None, None)
    assert ws._drag_mouse == ("drag",)


def test_pump_drag_resolves_yaw_pitch_and_dirties_scene():
    ws = _gui_workspace()
    ws.dpg.mouse_pos = (100.0, 100.0)
    ws._drag_pos = (0.0, 0.0)
    ws._drag_mouse = ("drag",)
    ws._yaw, ws._pitch = -0.85, 0.42
    ws._scene_dirty = False
    ws._pump_drag()
    assert ws._yaw == pytest.approx(-0.85 - 100 * 0.006)
    assert ws._pitch == pytest.approx(0.42 + 100 * 0.006)
    assert ws._scene_dirty is True
    assert ws._drag_mouse is None
    assert ws._drag_pos == (100.0, 100.0)


def test_pump_wires_deferred_drag_into_render_scene():
    ws = _gui_workspace()
    ws.dpg.mouse_pos = (50.0, 0.0)
    ws._drag_pos = (0.0, 0.0)
    ws._drag_mouse = ("drag",)
    ws._yaw, ws._pitch = 0.0, 0.0
    ws._scene_dirty = False
    ws._previews_dirty = False
    ws._playing = False
    ws._kin_demo = False
    ws._pending_part_path = None
    calls = []
    ws.render_scene = lambda **_: calls.append(True)
    ws.pump()
    assert calls == [True], "pump must render the resolved drag"
    assert ws._yaw != 0.0
    assert ws._drag_mouse is None


# ---------------------------------------------------------------------------
# T4 (QA-B4): scene focus fits joint AABB of workpiece + robot arm
# ---------------------------------------------------------------------------
def _tiny_stl(path: Path) -> None:
    path.write_text(
        "solid part\n"
        "facet normal 0 0 1\n outer loop\n"
        "  vertex 0 0 0\n  vertex 10 0 0\n  vertex 0 10 0\n"
        " endloop\nendfacet\nendsolid part\n",
        encoding="ascii",
    )


def test_load_part_fits_joint_bounds_with_real_robot_kinematics(tmp_path):
    o3d = pytest.importorskip("open3d")
    ws = _gui_workspace()
    ws.o3d = o3d
    ws._robot_kin = robot_kinematics.RobotKinematics(
        urdf_visual.parse_urdf_visual(str(DEMO))
    )
    ws.state.joint_limits = [
        [j.lower_rad, j.upper_rad] for j in ws._robot_kin.joints
    ]
    ws.state.joint_angles = [0.2, -0.3, 0.5, 0.1, -0.4, 0.3]
    ws._queue_previews = lambda: None
    ws._sync_tree_checks = lambda: None
    ws._center = np.array([250.0, -150.0, 350.0])
    ws._distance = 1650.0

    part = tmp_path / "part.stl"
    _tiny_stl(part)
    ws._load_part(str(part))

    # Expected AABB centre of [imported corners] + [all arm frame origins].
    points = [np.array([0.0, 0.0, 0.0]), np.array([10.0, 10.0, 0.0])]
    for frame in ws._current_frames():
        points.append(np.asarray(frame, dtype=float)[:3, 3])
    bounds = np.vstack(points)
    expected = (bounds.min(axis=0) + bounds.max(axis=0)) / 2.0
    assert ws._center == pytest.approx(expected)
    assert 1200.0 <= ws._distance <= 2400.0


# ---------------------------------------------------------------------------
# QA-A1: imported part also feeds every CPU preview geometry
# ---------------------------------------------------------------------------
def test_preview_geometry_uses_imported_part_and_focus(monkeypatch):
    ws = _gui_workspace()
    ws.view_windows = {name: True for name in studio_state.VIEW_NAMES}
    ws.frames = {}
    ws.detections = {}
    imported = {
        "vertices": np.array([[1000.0, 0, 0], [0, 1000.0, 0], [0, 0, 1000.0]]),
        "triangles": np.array([[0, 1, 2]]),
    }
    ws._imported_geometry = imported
    ws._imported_bounds = (np.zeros(3), np.array([1000.0, 1000.0, 1000.0]))
    ws.payload = {"scene_dataset": {"workpiece": {
        "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        "triangles": [[0, 1, 2]],
    }}}

    preview_wp = ws._preview_workpiece()
    assert np.allclose(preview_wp["vertices"], imported["vertices"])
    assert preview_wp["triangles"] == [[0, 1, 2]]
    assert ws._scene_focus() == pytest.approx([500.0, 500.0, 500.0])

    captured = {}

    def fake_render(pose, fov, geometry=None, fringe=False, hide_prefix=None):
        captured["geometry"] = geometry
        captured["hide"] = hide_prefix
        return np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8), np.float32)

    monkeypatch.setattr(ws, "_render_camera_frame", fake_render)
    monkeypatch.setattr(studio_gui.camera_sim, "lens_effects", lambda rgb, seed: rgb)
    monkeypatch.setattr(ws, "_paint_preview", lambda name: None)
    ws.refresh_previews()
    geometry = captured["geometry"]
    assert np.allclose(geometry["workpiece"]["vertices"], imported["vertices"])
    assert geometry["workpiece"]["triangles"] == [[0, 1, 2]]


# ---------------------------------------------------------------------------
# R2 / QA-A2: non-6-axis URDF support end to end
# ---------------------------------------------------------------------------
def test_joint_limits_action_rebuilds_non_six_axis_vectors():
    state = studio_state.StudioState()
    result = studio_state.apply_action(
        state, {"kind": "joint_limits", "value": [[-1.0, 1.0]] * 7}
    )
    assert result == "joint_limits:updated:7"
    assert len(state.joint_limits) == 7
    assert len(state.joint_angles) == 7
    assert state.joint_angles[-1] == 0.0


def test_seven_axis_urdf_builds_seven_sliders_and_mirrors_all_axes():
    kin = robot_kinematics.RobotKinematics(
        urdf_visual.parse_urdf_visual(_seven_axis_urdf())
    )
    assert kin.dof == 7
    ws = _gui_workspace()
    ws._robot_kin = kin
    ws.state.joint_limits = [[j.lower_rad, j.upper_rad] for j in kin.joints]
    ws.state.joint_angles = [0.0] * 7
    ws._rebuild_joint_sliders()
    assert ws._joint_slider_rows == 7
    assert ws.dpg.slider_tags == [f"kin_joint_{i}" for i in range(7)]

    ws.state.joint_angles = [0.1] * 7
    ws._sync_kinematics()
    assert ws.dpg.values["kin_angle_6"] == "5.7°"


# ---------------------------------------------------------------------------
# QA-A3 / QA-A4 / QA-A6: black-frame thresholds, rebuild count, bad STL
# ---------------------------------------------------------------------------
def test_blank_frame_threshold_boundary():
    blank = studio_gui._StudioWorkspace._blank_frame
    assert blank(np.full((4, 4, 3), 1.4))
    assert not blank(np.full((4, 4, 3), 1.5))
    assert not blank(np.full((4, 4, 3), 1.6))


def test_safe_render_black_frame_never_counts_a_rebuild():
    class _BlackRenderer:
        def __init__(self):
            self.scene = _RecordingScene()

        def render_to_image(self):
            return np.zeros((2, 2, 3), np.uint8)

    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.renderer = _BlackRenderer()
    # pytest.fail derives from BaseException, so it cannot be swallowed by the
    # renderer-exception handler: any rebuild attempt fails this test loudly.
    ws.rendering = types.SimpleNamespace(
        OffscreenRenderer=lambda _w, _h: pytest.fail(
            "a black frame must never construct a second OffscreenRenderer"
        )
    )
    ws.scene = ws.renderer.scene
    ws._populate_scene = lambda: None
    ws._set_scene_camera = lambda: None
    ws._scene_signature_cache = None
    ws._last_good_scene = None
    ws._renderer_rebuilds = 0
    first_renderer = ws.renderer
    result = ws._safe_render()
    assert ws._renderer_rebuilds == 0
    assert ws.renderer is first_renderer
    # A damaged read is never handed to the canvas: with no complete frame in
    # hand the result is the plain background, not the empty buffer.
    assert np.all(result == np.asarray(studio_gui._SCENE_BG_RGB, dtype=np.uint8))


def test_bad_stl_import_is_reported_without_raising(tmp_path):
    o3d = pytest.importorskip("open3d")
    ws = _gui_workspace()
    ws.o3d = o3d
    bad = tmp_path / "bad.stl"
    bad.write_text("this is not a mesh", encoding="ascii")
    ws._load_part(str(bad))
    assert ws.state.last_action.startswith("part:failed:")
    assert ws._imported_mesh is None
    assert ws._imported_bounds is None
    assert "导入失败" in ws.dpg.values["part_path_text"]


# ---------------------------------------------------------------------------
# R3: disk mesh cache avoids re-reading URDF mesh files each frame
# ---------------------------------------------------------------------------
def test_build_link_meshes_caches_disk_mesh_but_reuses_fresh_copies(tmp_path):
    class _FakeMesh:
        def __init__(self):
            self.vertices = [object()]

        def clone(self):
            new = _FakeMesh()
            new.cloned = True
            return new

        def scale(self, *_a):
            self.scaled = True

        def compute_vertex_normals(self):
            pass

        def paint_uniform_color(self, _colour):
            pass

        def transform(self, _matrix):
            self.transformed = True

    reads = []

    class _FakeIo:
        def read_triangle_mesh(self, path):
            reads.append(path)
            return _FakeMesh()

    o3d = types.SimpleNamespace(io=_FakeIo())
    stl = tmp_path / "link.stl"
    stl.write_text("solid x\nendsolid x\n", encoding="ascii")
    xml = (
        '<robot name="mesh_cache"><link name="base"><visual><geometry>'
        f'<mesh filename="{stl}"/>'
        '</geometry></visual></link></robot>'
    )
    robot = urdf_visual.parse_urdf_visual(xml)
    urdf_visual.clear_mesh_cache()
    try:
        first = urdf_visual.build_link_meshes(o3d, robot, [np.eye(4)])
        second = urdf_visual.build_link_meshes(o3d, robot, [np.eye(4)])
        assert len(reads) == 1, "cached mesh file must be read only once"
        assert len(first) == 1 and len(second) == 1
        # Each call operates on a fresh copy, so transforms never accumulate.
        assert first[0][1] is not second[0][1]
        assert getattr(second[0][1], "cloned", False)
    finally:
        urdf_visual.clear_mesh_cache()


# ---------------------------------------------------------------------------
# R4: CJK font fallback chain
# ---------------------------------------------------------------------------
def test_resolve_cjk_font_falls_back_and_reports_none(monkeypatch, tmp_path):
    fonts = tmp_path / "Fonts"
    fonts.mkdir()
    monkeypatch.setenv("WINDIR", str(tmp_path))
    assert studio_gui._resolve_cjk_font() is None

    (fonts / "simhei.ttf").write_bytes(b"font")
    assert studio_gui._resolve_cjk_font() == str(fonts / "simhei.ttf")

    (fonts / "msyh.ttc").write_bytes(b"font")
    assert studio_gui._resolve_cjk_font() == str(fonts / "msyh.ttc")


# ---------------------------------------------------------------------------
# A-05 / A-06 / A-13: diagnostic labels, no-URDF playback, station em dash
# ---------------------------------------------------------------------------
def test_refresh_labels_recomputes_coverage_and_trajectory_after_replan():
    ws = _gui_workspace()
    ws.payload = {
        "coverage_payload": {"global_coverage": 0.873},
        "trajectory_payload": {"valid": True, "measurement_station_count": 9},
    }
    ws.state.station_count = 9
    ws.state.station_index = 2
    ws._refresh_labels()
    assert ws.dpg.values["diag_coverage"] == "覆盖率：0.873"
    assert ws.dpg.values["diag_trajectory"] == "轨迹有效：是"
    assert ws.dpg.values["diag_stations"] == "测量站点：3/9"
    # A replan with fresh values must overwrite the stale labels.
    ws.payload["coverage_payload"]["global_coverage"] = 0.951
    ws.payload["trajectory_payload"]["valid"] = False
    ws._refresh_labels()
    assert ws.dpg.values["diag_coverage"] == "覆盖率：0.951"
    assert ws.dpg.values["diag_trajectory"] == "轨迹有效：否"


def test_station_label_shows_em_dash_when_no_stations():
    ws = _gui_workspace()
    ws._refresh_labels()
    # Stations are their own status segment since the 2026-12-07 audit.
    assert ws.dpg.values["status_stations"] == "站点 —"
    assert ws.dpg.values["diag_stations"] == "测量站点：—"


def test_playback_without_urdf_dirties_scene_for_skeleton_refresh():
    ws = _gui_workspace()
    ws._robot_kin = None
    ws._scene_dirty = False
    ws._playback_step()
    assert ws._scene_dirty is True, "no-URDF skeleton must repaint on station change"


# ---------------------------------------------------------------------------
# Joint limits must reach the teach surface, not just the planner
# ---------------------------------------------------------------------------


def test_slider_ranges_follow_the_state_joint_limits():
    ws = _gui_workspace()
    tight = [(-3.14, 3.14), (-2.5, 2.5), (-2.5, 2.5),
             (-3.14, 3.14), (-2.0, 2.0), (-6.28, 6.28)]
    ws.state.joint_limits = list(tight)
    ws._add_joint_slider_rows()
    for index, pair in enumerate(tight):
        kwargs = ws.dpg.slider_kwargs[f"kin_joint_{index}"]
        assert kwargs["min_value"] == pytest.approx(np.degrees(pair[0]))
        assert kwargs["max_value"] == pytest.approx(np.degrees(pair[1]))


def test_sync_kinematics_updates_the_slider_tracks_after_limits_change():
    ws = _gui_workspace()
    ws.state.joint_limits = [(-1.0, 1.0)] * 6
    studio_gui._StudioWorkspace._sync_kinematics(ws, sync_sliders=True)
    configured = ws.dpg.configured["kin_joint_0"]
    assert configured["min_value"] == pytest.approx(np.degrees(-1.0))
    assert configured["max_value"] == pytest.approx(np.degrees(1.0))


def test_urdf_import_does_not_widen_configured_limits():
    ws = _gui_workspace()
    ws.state.joint_limits = [(-1.0, 1.0)] * 6
    ws._load_urdf(str(DEMO))
    assert ws.state.joint_limits == [(-1.0, 1.0)] * 6


def test_demo_urdf_agrees_with_the_planning_joint_limits():
    from inspect_studio import scenario
    from inspect_studio.config import load_config

    expected = [tuple(pair) for pair in scenario._joint_limits(load_config())]
    ws = _gui_workspace()
    ws._load_urdf(str(DEMO))
    # The demo URDF declares the same envelope for the tightened axes.
    for index in (1, 2, 4):
        assert ws.state.joint_limits[index] == pytest.approx(expected[index], abs=1e-4)


def test_teach_recall_clamps_the_saved_pose():
    ws = _gui_workspace()
    ws.state.joint_limits = [(-1.0, 1.0)] * 6
    ws.state.teach_points = [[9.0] * 6]
    studio_state.apply_action(ws.state, {"kind": "teach_recall", "index": 0})
    assert ws.state.joint_angles == [1.0] * 6
