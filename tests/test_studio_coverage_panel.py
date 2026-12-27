"""Coverage overview card, default workcell and realistic AUBO visuals."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sim import coverage_panel, studio_gui, studio_layout  # noqa: E402
from test_t17_studio_layout import _workspace  # noqa: E402


def _two_face_mesh():
    vertices = np.array(
        [
            [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0],
            [20.0, 0.0, 0.0], [30.0, 0.0, 0.0], [20.0, 10.0, 0.0],
        ],
        dtype=float,
    )
    triangles = np.array([[0, 1, 2], [3, 4, 5]], dtype=int)
    return vertices, triangles


def test_coverage_panel_highlights_history_current_and_single_history_point():
    model = coverage_panel.CoveragePanelModel()
    vertices, triangles = _two_face_mesh()
    model.set_geometry(vertices, triangles)
    model.set_waypoints([np.eye(4), np.eye(4), np.eye(4)])
    # Point 0 covers face 0, point 1 covers face 1, point 2 covers face 0.
    model.set_coverage(0, [1, 1, 1, 0, 0, 0])
    model.set_coverage(1, [0, 0, 0, 1, 1, 1])
    model.set_coverage(2, [1, 1, 1, 0, 0, 0])
    # Cumulative through point 2: current wins on face 0, history owns face 1.
    states = model._face_states("cumulative", 2, 0)
    assert states.tolist() == [2, 1]
    assert model.union_ratio([0, 1]) == pytest.approx(1.0)
    # History mode shows only the selected earlier point.
    assert model._face_states("history", 2, 0).tolist() == [1, 0]
    assert model._face_states("history", 2, 1).tolist() == [0, 1]
    assert model.union_ratio([1]) == pytest.approx(0.5)


def test_coverage_panel_render_and_viewcube_camera_controls():
    pytest.importorskip("open3d")
    model = coverage_panel.CoveragePanelModel()
    vertices, triangles = _two_face_mesh()
    model.set_geometry(vertices, triangles)
    model.set_waypoints([np.eye(4), np.eye(4)])
    model.set_coverage(0, [1, 1, 1, 0, 0, 0])
    model.set_coverage(1, [0, 0, 0, 1, 1, 1])
    image = model.render(
        coverage_panel.COVERAGE_TEX_W,
        coverage_panel.COVERAGE_TEX_H,
        mode="cumulative",
        current_index=1,
        history_index=0,
    )
    assert image.shape == (
        coverage_panel.COVERAGE_TEX_H,
        coverage_panel.COVERAGE_TEX_W,
        3,
    )
    assert float(image.mean()) > 15.0
    # The ViewCube lives in the bottom-left corner and its cells snap the view.
    zones = coverage_panel.viewcube_zones(
        coverage_panel.COVERAGE_TEX_W, coverage_panel.COVERAGE_TEX_H
    )
    zx, zy, zw, zh = zones["top"]
    assert zx < coverage_panel.COVERAGE_TEX_W / 2
    assert zy > coverage_panel.COVERAGE_TEX_H / 2
    assert (
        coverage_panel.viewcube_hit(
            zx + zw / 2, zy + zh / 2,
            coverage_panel.COVERAGE_TEX_W, coverage_panel.COVERAGE_TEX_H,
        )
        == "top"
    )
    before = (model.yaw, model.pitch)
    assert model.preset("top")
    assert (model.yaw, model.pitch) != before
    distance = model.distance
    model.zoom_direction(1)
    assert model.distance < distance
    model.orbit(12.0, 4.0)
    model.pan(10.0, 5.0, coverage_panel.COVERAGE_TEX_W, coverage_panel.COVERAGE_TEX_H)
    assert not np.allclose(model.target, model._center)
    model.fit_view()
    assert model.distance == pytest.approx(model._home_distance)


def test_panel_raycast_interpolates_highlight_at_the_hit_barycentric_weights():
    pytest.importorskip("open3d")
    model = coverage_panel.CoveragePanelModel()
    vertices = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 20.0, 0.0]])
    model.set_geometry(vertices, np.array([[0, 1, 2]], dtype=int))
    model.set_waypoints([np.eye(4)])
    width = height = 160
    eye = np.array([0.0, 0.0, 80.0])
    forward = np.array([0.0, 0.0, -1.0])
    right = np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, 1.0, 0.0])
    # A point inside the face sitting 70% of the way to vertex 1.
    point = 0.7 * vertices[1] + 0.15 * vertices[0] + 0.15 * vertices[2]
    delta = point - eye
    tan_half = math.tan(math.radians(coverage_panel.CAMERA_FOV_DEG) * 0.5)
    x = (delta @ right) / (delta @ forward) / (tan_half * width / height)
    y = (delta @ up) / (delta @ forward) / tan_half
    column = int(round(((x + 1.0) / 2.0) * width - 0.5))
    row = int(round(((1.0 - y) / 2.0) * height - 0.5))

    def pixel(covered: int) -> np.ndarray:
        mask = np.zeros(3)
        mask[covered] = 1.0
        model.set_coverage(0, mask)
        image = model._raycast_image(
            model._mesh, width, height, eye, forward, right, up,
            mode="cumulative", current_index=0, history_index=0,
        )
        return image[row, column].astype(float)

    near = pixel(1)
    far = pixel(0)
    # At 70% weight on vertex 1, covering vertex 1 must paint the pixel much
    # hotter than covering vertex 0.  A cyclic mix-up of Open3D's primitive_uvs
    # (weight of vertex 1, weight of vertex 2) would swap the two.
    assert near[0] > far[0] + 30.0


def test_workspace_coverage_modes_and_history_selector():
    ws = _workspace()
    ws._coverage_panel = coverage_panel.CoveragePanelModel()
    ws._coverage_mode = "cumulative"
    ws._coverage_history_index = 0
    ws._coverage_last_ui = None
    ws._coverage_panel_dirty = False
    ws.state.station_count = 3
    ws.state.station_index = 2
    ws.payload = {
        "trajectory_payload": {
            "waypoints": [
                {
                    "q_rad": [0.0] * 6,
                    "sensor_pose": {
                        "position_mm": [100.0 + index * 10.0, 0.0, 500.0],
                        "orientation": {"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0},
                    },
                }
                for index in range(3)
            ]
        }
    }
    ws._sync_coverage_waypoints()
    model = ws._coverage_panel
    assert model.waypoint_count == 3
    assert np.allclose(model.waypoints[1][:3, 3], [110.0, 0.0, 500.0])
    info, items, value, show = ws._coverage_info_text()
    assert "P01→P03" in info
    assert show is False

    ws._set_coverage_mode("history")
    info, items, value, show = ws._coverage_info_text()
    assert "历史点 P02" in info
    assert items == ["P01", "P02"]
    assert show is True and value == "P02"
    ws._on_coverage_history_change(None, "P01")
    assert ws._coverage_history_index == 0
    assert "历史点 P01" in ws._coverage_info_text()[0]

    distance = model.distance
    ws._coverage_zoom(1)
    assert model.distance < distance
    ws._coverage_reset_view()
    assert model.distance == pytest.approx(model._home_distance)


def test_coverage_panel_widget_wiring_and_viewcube_click():
    ws = _workspace()
    ws._coverage_panel = coverage_panel.CoveragePanelModel()
    ws._coverage_mode = "cumulative"
    ws._coverage_history_index = 0
    ws._coverage_last_ui = None
    ws._build_coverage_panel(ws._geometry())
    for tag in (
        "coverage_overview",
        "btn_cov_mode_cumulative",
        "btn_cov_mode_history",
        "btn_cov_zoom_in",
        "btn_cov_zoom_out",
        "btn_cov_reset",
        "coverage_history_combo",
    ):
        assert tag in ws.dpg.kwargs, f"{tag} missing from coverage panel"
    assert callable(ws.dpg.callbacks["btn_cov_mode_history"][0])
    ws._sync_coverage_controls()
    assert ws.dpg.config["btn_cov_mode_cumulative"]["label"] == "累计 ●"
    assert ws.dpg.config["coverage_history_combo"]["show"] is False

    # ViewCube click maps through the panel picture rectangle.
    ws._coverage_panel_at = lambda _x, _y: True
    ws._coverage_image_pixel = lambda _x, _y: (
        coverage_panel.viewcube_zones(
            coverage_panel.COVERAGE_TEX_W, coverage_panel.COVERAGE_TEX_H
        )["top"][0]
        + 5,
        coverage_panel.viewcube_zones(
            coverage_panel.COVERAGE_TEX_W, coverage_panel.COVERAGE_TEX_H
        )["top"][1]
        + 5,
    )
    before = (ws._coverage_panel.yaw, ws._coverage_panel.pitch)
    assert ws._coverage_panel_click((10.0, 10.0)) is True
    assert (ws._coverage_panel.yaw, ws._coverage_panel.pitch) != before


def test_default_studio_workbench_loads_aubo_i10_and_car_door(monkeypatch, tmp_path):
    from inspect_studio import cli

    captured = {}

    class _FakeStudio:
        @classmethod
        def run_studio(cls, payload, **kwargs):
            captured["payload"] = payload
            captured["kwargs"] = kwargs
            return {"status": "ok"}

    monkeypatch.setattr(cli, "_load_studio", lambda: _FakeStudio)
    args = cli.build_parser().parse_args(
        [
            "run", "--config", str(ROOT / "configs" / "cell.json"),
            "--studio", "--out", str(tmp_path / "out"),
        ]
    )
    assert cli._run_studio_workbench(args, cli._load(args)) == 0
    kwargs = captured["kwargs"]
    assert Path(kwargs["urdf_path"]).name == "aubo_i10.urdf"
    assert Path(kwargs["part_path"]).name == "car_door_inner_panel.stl"
    # The default door asset is authored upright at its fixture pose, so no
    # separate launch offset is applied.
    assert kwargs["part_offset"] is None
    assert captured["payload"]["trajectory_payload"]["waypoints"] == []


def test_default_studio_command_uses_door_fixture_workcell_tracker(monkeypatch, tmp_path):
    from inspect_studio import cli

    captured = {}

    class _FakeStudio:
        @classmethod
        def run_studio(cls, payload, **kwargs):
            captured["payload"] = payload
            captured["kwargs"] = kwargs
            return {"status": "ok"}

    monkeypatch.setattr(cli, "_load_studio", lambda: _FakeStudio)
    args = cli.build_parser().parse_args(
        ["run", "--studio", "--out", str(tmp_path / "out")]
    )
    assert cli._command_run(args) == 0
    cameras = captured["payload"]["scene_dataset"]["cameras"]
    positions = sorted(
        (round(float(cam["position_mm"][0]), 1),
         round(float(cam["position_mm"][1]), 1),
         round(float(cam["position_mm"][2]), 1))
        for cam in cameras
    )
    assert positions == [(-800.0, -240.0, 1500.0), (-800.0, 120.0, 1500.0)]
    # The stereo pair must face the workcell symmetrically (both optical axes
    # point forward into the cell instead of both looking off to one side).
    from sim import sensor_views

    forward = []
    for cam in cameras:
        quat = [float(v) for v in cam["quaternion_wxyz"]]
        forward.append(sensor_views.quaternion_to_matrix(quat)[:, 2])
    axis_mid = 0.5 * (forward[0] + forward[1])
    axis_mid /= np.linalg.norm(axis_mid)
    assert axis_mid[0] > 0.85, "both cameras must look into the +X workcell"
    assert abs(float(forward[0][1] + forward[1][1])) < 1e-3
    assert float(forward[0][1]) * float(forward[1][1]) < 0.0


def test_door_fixture_is_floor_standing_with_clamps_and_locator_pins():
    o3d = pytest.importorskip("open3d")
    from sim import scene_props

    props = scene_props.build_door_fixture_props(
        o3d, [642.0, -520.0, 650.0], [658.0, 400.0, 1190.0]
    )
    names = [name for name, _geometry, _colour in props]
    assert names and all(name.startswith("obstacle_fixture_") for name in names)
    assert any("upright" in name for name in names)
    assert any("clamp_handle" in name for name in names)
    assert any("locator_pin" in name for name in names)
    assert any("skid" in name for name in names)
    assert len(props) >= 20
    vertices = np.vstack([np.asarray(geometry.vertices) for _n, geometry, _c in props])
    # Floor-standing skid reaches the floor and the frame rises above the door.
    assert float(vertices[:, 2].min()) <= 1.0
    assert float(vertices[:, 2].max()) > 1190.0
    # The fixture surrounds the door in Y instead of covering its front face.
    assert float(vertices[:, 1].min()) < -520.0
    assert float(vertices[:, 1].max()) > 400.0


def test_door_fixture_props_carry_flat_face_normals():
    """The checking fixture must not shade with diagonal corner wedges.

    Open3D's ``create_box`` shares its 8 corners between the 6 faces, so
    ``compute_vertex_normals`` blends the meeting face normals into
    (+-0.577, +-0.577, +-0.577) corners: every box face then carries a
    light/dark wedge that slides across the panel as the camera orbits.
    ``create_cylinder`` likewise tilts each cap normal towards the wall.
    The fixture builder therefore emits explicit normals: one plane normal
    per box face, exact +-Z cap normals and purely radial barrel normals.
    """
    o3d = pytest.importorskip("open3d")
    from sim import scene_props

    box = scene_props._box(o3d, (10.0, 20.0, 30.0), (1.0, 2.0, 3.0))
    box_normals = np.asarray(box.vertex_normals)
    unique = np.unique(np.round(box_normals, 6), axis=0)
    assert len(unique) == 6
    assert np.allclose(np.abs(unique).sum(axis=1), 1.0)
    # Face winding still matches the outward normal (no inside-out faces).
    triangles = np.asarray(box.triangles)
    vertices = np.asarray(box.vertices)
    face_normals = np.cross(
        vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
        vertices[triangles[:, 2]] - vertices[triangles[:, 0]],
    )
    face_normals /= np.linalg.norm(face_normals, axis=1, keepdims=True)
    assert float(
        np.einsum("ij,ij->i", face_normals, box_normals[triangles[:, 0]]).min()
    ) > 0.9999

    cylinder = scene_props._capped_cylinder_mesh(o3d, 20.0, 40.0, 24)
    cyl_normals = np.asarray(cylinder.vertex_normals)
    assert np.allclose(np.linalg.norm(cyl_normals, axis=1), 1.0, atol=1e-9)
    # Side rings (first 48 vertices) carry radial normals; cap vertices
    # (centre + rim copies of each end) carry exact +-Z normals.
    side = cyl_normals[:48]
    caps = cyl_normals[48:]
    assert np.allclose(side[:, 2], 0.0, atol=1e-9)
    assert np.allclose(np.linalg.norm(side[:, :2], axis=1), 1.0, atol=1e-9)
    assert np.allclose(np.abs(caps[:, 2]), 1.0, atol=1e-9)

    axis = np.array([1.0, 2.0, 3.0])
    axis /= np.linalg.norm(axis)
    tube = scene_props._oriented_tube(
        o3d, 11.0, 90.0, (5.0, 6.0, 7.0), axis, 14
    )
    tube_normals = np.asarray(tube.vertex_normals)
    # Open3D's rotate() must rotate the explicit normals with the vertices.
    along = tube_normals @ axis
    cap_mask = np.abs(along) > 0.999
    assert int(cap_mask.sum()) == 2 * (14 + 1)
    assert np.allclose(tube_normals[~cap_mask] @ axis, 0.0, atol=1e-6)

    props = scene_props.build_door_fixture_props(
        o3d, [642.0, -520.0, 650.0], [658.0, 400.0, 1190.0]
    )
    for name, geometry, _colour in props:
        vertices = np.asarray(geometry.vertices)
        normals = np.asarray(geometry.vertex_normals)
        triangles = np.asarray(geometry.triangles)
        assert len(normals) == len(vertices), name
        assert np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-6), name
        geometric = np.cross(
            vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
            vertices[triangles[:, 2]] - vertices[triangles[:, 0]],
        )
        geometric /= np.linalg.norm(geometric, axis=1, keepdims=True)
        dots = np.einsum("ij,ij->i", geometric, normals[triangles[:, 0]])
        # Smooth barrels are allowed their inscribed-polygon tilt; caps and
        # flat box faces must align exactly.  A shared-corner box would show
        # ~0.58 here.
        assert float(dots.min()) > 0.97, (name, float(dots.min()))


def test_workspace_activates_fixture_for_upright_door_only():
    o3d = pytest.importorskip("open3d")
    ws = _workspace()
    ws.o3d = o3d
    ws._scene_dirty = False
    ws._set_fixture_from_bounds([642.0, -520.0, 650.0], [658.0, 400.0, 1190.0])
    assert ws._fixture_active is True
    assert ws._fixture_bounds is not None
    props = ws._fixture_props()
    assert len(props) >= 20
    obstacles = ws._fixture_planner_obstacles()
    assert len(obstacles) == 1
    assert obstacles[0]["id"] == "door_checking_fixture"
    assert len(obstacles[0]["vertices"]) > 1000

    # A flat part or the stand-in box must not get a door jig.
    ws._set_fixture_from_bounds([120.0, -280.0, -100.0], [520.0, 20.0, 100.0])
    assert ws._fixture_active is False
    assert ws._fixture_props() == []


def test_upright_door_auto_targets_use_robot_facing_side():
    from sim.scene_builder import SceneBuilder
    from inspect_studio.target_spec import auto_target_spec_from_mesh

    loaded = SceneBuilder().load_mesh(str(ROOT / "configs" / "car_door_inner_panel.stl"))
    document = auto_target_spec_from_mesh(
        loaded.vertices,
        loaded.triangles,
        coverage_threshold=0.2,
        source="car_door_inner_panel.stl",
        fallback_to_side=True,
    )
    target = document["targets"][0]
    assert target["id"] == "studio_part_robot_facing_faces"
    assert target["sensor_hint"] == pytest.approx([-1.0, 0.0, 0.0], abs=1e-6)
    points = np.asarray(target["points_mm"], dtype=float)
    normals = np.asarray(target["normals"], dtype=float)
    assert points[:, 0].max() < 648.0, "targets must sit on the robot-facing face"
    assert np.allclose(normals, [-1.0, 0.0, 0.0], atol=1e-6)
    assert points[:, 2].min() >= 650.0 and points[:, 2].max() <= 1190.0


def test_aubo_visual_ply_carries_real_orange_and_grey_materials():
    o3d = pytest.importorskip("open3d")
    from sim import robot_kinematics, urdf_visual

    urdf = ROOT / "resources" / "URDF" / "aubo_i10" / "aubo_i10.urdf"
    robot = urdf_visual.parse_urdf_visual(str(urdf))
    assert robot.links[2].visuals[0].params["filename"].endswith(".ply")
    kin = robot_kinematics.RobotKinematics(robot, tip_link="wrist3_Link")
    frames = kin.link_frames(np.zeros(6))
    meshes = urdf_visual.build_link_meshes(o3d, robot, frames)
    assert len(meshes) == 7
    by_link = {name.split(":")[1]: geometry for name, geometry, _c in meshes}
    upper_arm = by_link["upperArm_Link"]
    colours = np.asarray(upper_arm.vertex_colors, dtype=float)
    unique = np.unique(np.round(colours, 2), axis=0)
    assert len(unique) >= 2, "AUBO upper arm must keep its multi-material colours"
    orange = unique[(unique[:, 0] > unique[:, 2] * 2.0) & (unique[:, 0] > unique[:, 1])]
    assert len(orange) >= 1, "AUBO orange joint cover colour is missing"
    assert len(upper_arm.triangles) > 500, "visual PLY should be detailed, not collision shell"
    cloud = np.vstack([np.asarray(geometry.vertices) for _n, geometry, _c in meshes])
    assert 1000.0 < float(cloud[:, 2].max() - cloud[:, 2].min()) < 2000.0
