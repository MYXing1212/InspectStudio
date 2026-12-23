# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T69 -- AUBO URDF resources + external axes / fixtures with loads, collision and occlusion.

Covers the two feature requests:

* vendored AUBO i3/i5/i7/i10/i16 URDFs under ``resources/URDF`` import as a
  normal 6-axis arm: the trailing massless ``world`` anchor is dropped, the
  tip resolves to ``wrist3_Link`` instead of ``links[-1]``, mesh references
  are normalised to millimetre collision STLs, and loading one replaces the
  demo arm in the Studio while keeping the demo gripper-hiding rule intact;
* imported turntables / linear rails / fixtures form a kinematic forest with
  loads (workpiece + other axes), state-axis guides, and feed the *same*
  world-space meshes into:
    - the scan-coverage overlay occluders,
    - the Tracker line-of-sight occluder (and the mesh fallback for markers),
    - the pose-score collision scene (BVH rebuilds when an axis moves even
      though the obstacle count stays the same),
    - the planner override via ``cli._route_studio_external``.
"""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim import (  # noqa: E402
    external_axes,
    native_file_dialog,
    pose_probe,
    studio_gui,
    studio_state,
    urdf_visual,
)

URDF_ROOT = ROOT / "resources" / "URDF"
MODELS = ROOT / "resources" / "models"
AUBO_MODELS = ("aubo_i3", "aubo_i5", "aubo_i7", "aubo_i10", "aubo_i16")
TURNTABLE_STL = MODELS / "inspection_turntable_320mm.stl"
MIT_TURNTABLE_STL = MODELS / "motorized_turntable_100mm.stl"
RAIL_STL = MODELS / "linear_axis_rail_600mm.stl"


# ---------------------------------------------------------------------------
# Doubles
# ---------------------------------------------------------------------------
class _QuietDpg:
    """DPG stand-in with no widgets: GUI commands must stay head-less."""

    def __init__(self) -> None:
        self.values: dict = {}

    def does_item_exist(self, _tag) -> bool:
        return False

    def set_value(self, tag, value) -> None:
        self.values[tag] = value

    def get_value(self, tag):
        return self.values.get(tag)

    def configure_item(self, *args, **kwargs) -> None:
        pass


class _RecordingScene:
    """Open3D Scene double recording names, geometry and transforms."""

    def __init__(self) -> None:
        self.items: dict = {}
        self.geometries: dict = {}
        self.transforms: dict = {}
        self.clears = 0

    def clear_geometry(self) -> None:
        self.clears += 1
        self.items.clear()
        self.geometries.clear()
        self.transforms.clear()

    def add_geometry(self, name, geometry, material) -> None:
        self.items[name] = material
        self.geometries[name] = geometry

    def remove_geometry(self, name) -> None:
        self.items.pop(name, None)
        self.geometries.pop(name, None)
        self.transforms.pop(name, None)

    def has_geometry(self, name) -> bool:
        return name in self.items

    def set_geometry_transform(self, name, matrix) -> None:
        self.transforms[name] = np.asarray(matrix, dtype=float)

    def get_geometry_transform(self, name):
        return self.transforms.get(name, np.eye(4))

    def geometry_is_visible(self, name) -> bool:
        return name in self.items

    def set_background(self, *_args) -> None:
        pass

    def set_lighting(self, *_args) -> None:
        pass

    def show_ground_plane(self, *_args) -> None:
        pass


def _gui_workspace():
    """Bare workspace with only the attributes external-axis commands touch."""
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _QuietDpg()
    ws.state = studio_state.StudioState()
    ws.payload = {}
    ws._status_hint = ""
    ws._refresh_labels = lambda: None
    ws._log_event = lambda *args, **kwargs: None
    ws._queue_previews = lambda: None
    ws._turntable_pivot = lambda: (0.0, 0.0)
    ws._external_mesh_cache = {}
    ws._external_selected = ""
    ws._params_dirty = False
    ws._scene_dirty = False
    ws._previews_dirty = False
    ws._score_final_dirty = False
    ws._turntable_geometry_stale = False
    ws._scene_signature_cache = None
    ws._imported_mesh = None
    ws._imported_bounds = None
    ws._imported_geometry = None
    ws._urdf = None
    ws._robot_kin = None
    return ws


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
                "vertices": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
                "triangles": [[0, 1, 2]],
            },
            "cameras": [],
        },
        "coverage_payload": {},
        "trajectory_payload": {},
        "link_frames": [np.eye(4) for _ in range(7)],
    }
    for layer in ("tracker", "scanner", "markers", "path", "grid", "turntable"):
        ws.state.layers[layer] = False
    return ws, o3d


def _urdf_workspace():
    ws = _gui_workspace()
    ws._sync_collision_highlight = lambda *args, **kwargs: None
    ws._rebuild_joint_sliders = lambda *args, **kwargs: None
    ws._sync_kinematics = lambda *args, **kwargs: None
    return ws


# ---------------------------------------------------------------------------
# AUBO URDF resources
# ---------------------------------------------------------------------------
def test_aubo_resource_manifest_lists_five_normalised_models():
    manifest = json.loads(
        (URDF_ROOT / "manifest.json").read_text(encoding="utf-8-sig")
    )
    assert [model["id"] for model in manifest["models"]] == list(AUBO_MODELS)
    assert "BSD" in manifest["license"]
    assert "mesh_normalisation" in manifest
    for model in manifest["models"]:
        urdf = URDF_ROOT / model["urdf"]
        assert urdf.is_file(), f"missing {urdf}"
        text = urdf.read_text(encoding="utf-8-sig")
        assert "package://" not in text, "mesh paths must be relative after normalisation"
        assert ".DAE" not in text, "Open3D cannot read DAE: must use collision STL"
        assert 'scale="1000 1000 1000"' in text, "metre STL needs the mm scale"
        for relative in model["files"]:
            assert (URDF_ROOT / relative).is_file(), f"manifest file missing: {relative}"


@pytest.mark.parametrize("model_id", AUBO_MODELS)
def test_aubo_urdf_drops_world_anchor_and_resolves_wrist_tip(model_id):
    from sim import robot_kinematics

    urdf = URDF_ROOT / model_id / f"{model_id}.urdf"
    robot = urdf_visual.parse_urdf_visual(str(urdf))
    names = [link.name for link in robot.links]
    assert names == [
        "base_link",
        "shoulder_Link",
        "upperArm_Link",
        "foreArm_Link",
        "wrist1_Link",
        "wrist2_Link",
        "wrist3_Link",
    ], "the trailing world link must be stripped"
    assert urdf_visual.default_tip_link(robot) == "wrist3_Link"
    kin = robot_kinematics.RobotKinematics(robot, tip_link="wrist3_Link")
    assert kin.dof == 6
    frames = kin.link_frames(np.zeros(6))
    assert len(frames) == 7
    assert np.shape(frames[-1]) == (4, 4)
    assert np.all(np.isfinite(np.asarray(frames, dtype=float)))


@pytest.mark.parametrize("model_id", AUBO_MODELS)
def test_aubo_link_meshes_are_non_empty_and_in_millimetres(model_id):
    o3d = pytest.importorskip("open3d")
    from sim import robot_kinematics

    urdf = URDF_ROOT / model_id / f"{model_id}.urdf"
    robot = urdf_visual.parse_urdf_visual(str(urdf))
    kin = robot_kinematics.RobotKinematics(robot, tip_link="wrist3_Link")
    frames = kin.link_frames(np.zeros(6))
    meshes = urdf_visual.build_link_meshes(o3d, robot, frames)
    assert len(meshes) == 7
    points = []
    for name, geometry, _colour in meshes:
        assert name.startswith("urdf:")
        vertices = np.asarray(geometry.vertices, dtype=float).reshape(-1, 3)
        assert len(vertices) > 0, f"{name} has no vertices"
        points.append(vertices)
    cloud = np.vstack(points)
    height = float(cloud[:, 2].max() - cloud[:, 2].min())
    # Collision STLs are metres; with scale=1000 an industrial 6-axis arm is
    # 0.5..2.5 m tall.  A missing scale would read 0.5..2.5 (mm-like) here.
    assert 500.0 < height < 2500.0, f"{model_id} mesh scale looks wrong: {height}"


def test_visual_dae_reference_resolves_to_collision_stl_and_empty_mesh_is_none():
    o3d = pytest.importorskip("open3d")
    urdf = URDF_ROOT / "aubo_i5" / "aubo_i5.urdf"
    resolved = urdf_visual._resolve_mesh_path(
        "package://aubo_description/meshes/aubo_i5/visual/link0.DAE", str(urdf)
    )
    assert resolved is not None
    path = Path(resolved)
    assert path.is_file()
    assert "collision" in path.parts and path.suffix.upper() == ".STL"

    empty = ROOT / ".tmp_t69_empty.stl"
    try:
        empty.write_text("solid x\nendsolid x\n", encoding="ascii")
        assert urdf_visual._cached_mesh(o3d, str(empty), [1.0, 1.0, 1.0]) is None
    finally:
        empty.unlink(missing_ok=True)


def test_scene_builder_loads_aubo_urdf_for_the_planner():
    from sim import scene_builder

    result = scene_builder.SceneBuilder().load_urdf(
        str(URDF_ROOT / "aubo_i5" / "aubo_i5.urdf")
    )
    link_names = [
        entry.get("name") if isinstance(entry, dict) else str(entry)
        for entry in result["links"]
    ]
    assert "base_link" in link_names and "wrist3_Link" in link_names
    assert len(result["joints"]) == 7, "6 revolute + 1 fixed world joint"


def test_studio_load_urdf_switches_to_aubo_tip_and_keeps_limits():
    ws = _urdf_workspace()
    path = str(URDF_ROOT / "aubo_i5" / "aubo_i5.urdf")
    ws._load_urdf(path)
    assert ws._robot_kin is not None
    assert ws._robot_kin.dof == 6
    assert ws._robot_kin.tip_link == "wrist3_Link"
    assert ws.state.urdf_link_count == 7
    assert ws._scene_dirty is True and ws._scene_signature_cache is None
    limits = ws.state.joint_limits
    assert len(limits) == 6
    for low, high in limits:
        assert low < high
        assert low >= -math.pi - 1e-9 and high <= math.pi + 1e-9, (
            "URDF ±2π must be intersected with the planning limits, not widen them"
        )
    frames = ws._current_frames()
    assert len(frames) == 7
    assert np.allclose(frames[-1], ws._robot_kin.link_frames(ws.state.joint_angles)[-1])
    assert ws._urdf_demo_tip_link() == "", "AUBO flange mesh must stay visible"
    assert ws._arm_part_of("urdf:wrist3_Link:0") == "arm_links"


def test_demo_arm_keeps_its_tool0_tip_and_hidden_gripper_rule():
    ws = _urdf_workspace()
    ws._load_urdf(str(ROOT / "configs" / "demo_arm.urdf"))
    assert ws._robot_kin.tip_link == "tool0"
    assert ws._urdf_demo_tip_link() == "tool0"
    assert ws._arm_part_of("urdf:tool0:0") == "arm_tool"


# ---------------------------------------------------------------------------
# external_axes model (pure numpy, no GUI / Open3D)
# ---------------------------------------------------------------------------
def _turntable_spec(**overrides):
    spec = {
        "kind": "turntable",
        "id": "rot_1",
        "model_path": str(TURNTABLE_STL),
        "position_mm": [100.0, 200.0, 0.0],
        "yaw_deg": 30.0,
        "motion": 15.0,
        "size_mm": [320.0, 300.0, 36.0],
        "top_z_mm": 36.0,
    }
    spec.update(overrides)
    return spec


def _linear_spec(**overrides):
    spec = {
        "kind": "linear",
        "id": "lin_1",
        "model_path": str(RAIL_STL),
        "position_mm": [0.0, 0.0, 0.0],
        "motion": 40.0,
        "size_mm": [600.0, 150.0, 53.0],
        "top_z_mm": 53.0,
    }
    spec.update(overrides)
    return spec


def test_normalise_clamps_motion_and_cuts_bad_parent_links():
    objects = external_axes.normalise_objects(
        [
            {"kind": "turntable", "id": "a", "motion": 999.0, "parent": "missing"},
            {"kind": "linear", "id": "b", "motion": -9999.0, "parent": "a"},
            {"kind": "linear", "id": "c", "motion": 10.0, "parent": "b"},
            {"kind": "fixture", "id": "d", "motion": 50.0, "parent": "c"},
            {"kind": "fixture", "id": "a", "motion": 0.0},
            {"kind": "bogus", "id": "x"},
            "not a mapping",
        ]
    )
    by_id = {item["id"]: item for item in objects}
    assert set(by_id) == {"a", "b", "c", "d", "a_2"}
    assert by_id["a"]["motion"] == 180.0, "turntable travel is clamped to ±180°"
    assert by_id["a"]["parent"] == "", "missing parent becomes a world root"
    assert by_id["b"]["motion"] == -250.0, "linear travel clamps to the default ±250 mm"
    assert by_id["b"]["travel_min"] == -250.0 and by_id["b"]["travel_max"] == 250.0
    assert by_id["d"]["motion"] == 0.0, "fixtures have no motion coordinate"
    assert by_id["d"]["travel_min"] == 0.0 and by_id["d"]["travel_max"] == 0.0
    assert by_id["a"]["motion_unit"] == "deg"
    assert by_id["b"]["motion_unit"] == "mm"


def test_normalise_cuts_cycles_and_allocates_unique_ids():
    objects = external_axes.normalise_objects(
        [
            {"kind": "turntable", "id": "a", "parent": "b"},
            {"kind": "turntable", "id": "b", "parent": "a"},
            {"kind": "linear", "id": "a"},
            {"kind": "linear", "id": "a"},
        ]
    )
    ids = [item["id"] for item in objects]
    assert len(ids) == len(set(ids)), "ids must be unique"
    assert any(item["id"] == "a_2" for item in objects)
    # At least one branch of the a<->b cycle must be cut so world_matrix ends.
    for item in objects:
        if item["id"] in ("a", "b") or item["id"].startswith(("a_", "b_")):
            assert item["parent"] != item["id"]
    matrix = external_axes.world_matrix(objects, "a")
    assert matrix.shape == (4, 4) and np.all(np.isfinite(matrix))


def test_add_object_allocates_ids_and_remove_reroots_children():
    objects: list = []
    first = external_axes.add_object(objects, _turntable_spec())
    assert first["id"] == "rot_1"
    duplicate = external_axes.add_object(objects, _turntable_spec())
    assert duplicate["id"] == "rot_2", "an explicit duplicate id must not replace the first"
    rail = external_axes.add_object(objects, _linear_spec(parent="rot_1"))
    assert rail["parent"] == "rot_1"
    assert external_axes.add_object(objects, {"kind": "bogus"}) is None
    assert external_axes.add_object(objects, "nope") is None

    before = external_axes.world_matrix(objects, "lin_1")
    assert external_axes.remove_object(objects, "rot_1") is True
    after = external_axes.world_matrix(objects, "lin_1")
    assert np.allclose(before, after, atol=1e-9), "re-rooting must keep the world pose"
    assert external_axes.find_object(objects, "lin_1")["parent"] == ""
    assert external_axes.remove_object(objects, "rot_1") is False


def test_world_matrix_composes_position_yaw_and_motion():
    obj = {
        "kind": "turntable",
        "position_mm": [100.0, 50.0, 0.0],
        "yaw_deg": 90.0,
        "motion": 90.0,
    }
    matrix = external_axes.local_matrix(obj)
    # Rz(90) @ Rz(90) = Rz(180); translation stays at the mount point.
    assert np.allclose(matrix[:3, :3], np.diag([-1.0, -1.0, 1.0]), atol=1e-9)
    assert np.allclose(matrix[:3, 3], [100.0, 50.0, 0.0], atol=1e-9)

    rail = _linear_spec(position_mm=[10.0, 20.0, 0.0], axis=[0.0, 1.0, 0.0], motion=-30.0)
    moved = external_axes.local_matrix(rail)
    assert np.allclose(moved[:3, 3], [10.0, -10.0, 0.0], atol=1e-9)

    parent = _turntable_spec(position_mm=[0.0, 0.0, 0.0], yaw_deg=0.0, motion=90.0)
    child = _linear_spec(id="lin_1", parent="rot_1", position_mm=[100.0, 0.0, 0.0], motion=0.0)
    world = external_axes.world_matrix([parent, child], "lin_1")
    assert np.allclose(world[:3, 3], [0.0, 100.0, 0.0], atol=1e-6), (
        "a child on a rotating turntable orbits with it"
    )


def test_set_parent_preserves_world_pose_and_rejects_cycles():
    objects = [
        external_axes.normalise_objects([_turntable_spec(id="rot_1", position_mm=[0, 0, 0], yaw_deg=0.0, motion=30.0)])[0],
        external_axes.normalise_objects([_linear_spec(id="lin_1", position_mm=[120.0, 40.0, 0.0], motion=0.0)])[0],
    ]
    before = external_axes.world_matrix(objects, "lin_1")
    assert external_axes.set_parent(objects, "lin_1", "rot_1") is True
    after = external_axes.world_matrix(objects, "lin_1")
    assert np.allclose(before, after, atol=1e-9)
    assert external_axes.find_object(objects, "lin_1")["parent"] == "rot_1"
    assert external_axes.can_parent(objects, "rot_1", "lin_1") is False
    assert external_axes.set_parent(objects, "rot_1", "lin_1") is False
    assert external_axes.can_parent(objects, "lin_1", "lin_1") is False
    assert external_axes.set_parent(objects, "lin_1", "missing") is False
    assert external_axes.descendants(objects, "rot_1") == ["lin_1"]


def test_workpiece_world_matrix_follows_parent_and_rejects_invalid_loads():
    objects = [
        external_axes.normalise_objects([_turntable_spec(id="rot_1", position_mm=[0, 0, 0], yaw_deg=0.0, motion=0.0)])[0]
    ]
    local = np.eye(4)
    local[:3, 3] = [50.0, 0.0, 10.0]
    load = {"parent": "rot_1", "local_matrix": local.reshape(-1).tolist()}
    zero = external_axes.workpiece_world_matrix(objects, load)
    assert np.allclose(zero[:3, 3], [50.0, 0.0, 10.0])
    objects[0]["motion"] = 90.0
    turned = external_axes.workpiece_world_matrix(objects, load)
    assert np.allclose(turned[:3, 3], [0.0, 50.0, 10.0], atol=1e-6)
    assert external_axes.workpiece_world_matrix(objects, None) is None
    assert external_axes.workpiece_world_matrix(objects, {"parent": "nope", "local_matrix": local.reshape(-1).tolist()}) is None
    assert external_axes.workpiece_world_matrix(objects, {"parent": "rot_1", "local_matrix": [1.0]}) is None
    assert external_axes.workpiece_world_matrix(objects, {"parent": "rot_1", "local_matrix": ["x"] * 16}) is None


def test_world_solid_obstacles_transform_meshes_and_skip_missing_sources():
    mesh = (
        np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 20.0, 0.0]]),
        np.array([[0, 1, 2]]),
    )
    objects = [
        external_axes.normalise_objects([_turntable_spec(id="rot_1", position_mm=[100.0, 0.0, 0.0], yaw_deg=0.0, motion=0.0)])[0],
        external_axes.normalise_objects([_linear_spec(id="lin_1", model_path="missing.stl")])[0],
    ]
    obstacles = external_axes.world_solid_obstacles(
        objects, {str(TURNTABLE_STL): mesh, "missing.stl": (np.zeros((0, 3)), np.zeros((0, 3), dtype=int))}
    )
    assert len(obstacles) == 1
    assert obstacles[0]["id"] == "external:rot_1"
    assert obstacles[0]["kind"] == "turntable"
    assert np.allclose(obstacles[0]["vertices"][0], [100.0, 0.0, 0.0])
    assert np.allclose(obstacles[0]["vertices"][1], [110.0, 0.0, 0.0])


def test_signature_tracks_structure_motion_and_load():
    objects = external_axes.normalise_objects([_turntable_spec(motion=0.0)])
    load = {"parent": "rot_1", "local_matrix": np.eye(4).reshape(-1).tolist()}
    base = external_axes.signature(objects, load)
    assert external_axes.signature(
        [dict(item) for item in objects], dict(load)
    ) == base
    assert external_axes.signature(external_axes.normalise_objects([_turntable_spec(motion=5.0)]), load) != base
    assert external_axes.signature(objects, None) != base
    moved = external_axes.normalise_objects([_turntable_spec(position_mm=[0.0, 0.0, 0.0])])
    assert external_axes.signature(moved, load) != base


def test_axis_guides_exist_for_axes_only_and_span_the_travel():
    table = _turntable_spec()
    points, lines = external_axes.axis_line_geometry(table)
    assert len(points) > 30 and len(lines) > 30
    cursor_points, cursor_lines = external_axes.axis_cursor_geometry(table)
    assert len(cursor_points) == 4 and len(cursor_lines) == 2

    rail = _linear_spec(travel_min=-150.0, travel_max=200.0)
    points, lines = external_axes.axis_line_geometry(rail)
    along_x = points[:, 0]
    assert along_x.min() < -150.0 and along_x.max() > 200.0, "guide covers the full travel"
    cursor_points, cursor_lines = external_axes.axis_cursor_geometry(rail)
    assert len(cursor_points) == 6 and len(cursor_lines) == 3

    fixture = {"kind": "fixture", "size_mm": [30.0, 30.0, 20.0], "top_z_mm": 20.0}
    assert len(external_axes.axis_line_geometry(fixture)[0]) == 0
    assert len(external_axes.axis_cursor_geometry(fixture)[0]) == 0


def test_new_object_spec_derives_bounds_travel_and_validates_kind():
    vertices = np.array([[0.0, -50.0, 0.0], [600.0, 50.0, 0.0], [0.0, 50.0, 53.0]])
    triangles = np.array([[0, 1, 2]])
    rail = external_axes.new_object_spec("linear", "rail.stl", vertices, triangles, title="导轨")
    assert rail["size_mm"] == [600.0, 100.0, 53.0]
    assert rail["top_z_mm"] == 53.0
    assert rail["travel_min"] == -250.0 and rail["travel_max"] == 250.0
    assert rail["title"] == "导轨"
    assert Path(rail["model_path"]).is_absolute()

    short = external_axes.new_object_spec("linear", "short.stl", [[0, 0, 0], [120, 0, 0], [0, 10, 0]], [[0, 1, 2]])
    assert short["travel_min"] == -60.0 and short["travel_max"] == 60.0

    table = external_axes.new_object_spec(
        "turntable", "t.stl", vertices, triangles, position_mm=[10.0, 20.0, 0.0]
    )
    assert table["motion"] == 0.0 and "travel_min" not in table
    with pytest.raises(ValueError):
        external_axes.new_object_spec("bogus", "b.stl", vertices, triangles)


# ---------------------------------------------------------------------------
# studio_state actions
# ---------------------------------------------------------------------------
def test_state_actions_add_move_parent_attach_and_remove():
    state = studio_state.StudioState()
    assert studio_state.apply_action(
        state, {"kind": "external_add", "object": _turntable_spec()}
    ) == "external_add:turntable:rot_1"
    assert studio_state.apply_action(
        state, {"kind": "external_add", "object": _linear_spec(parent="rot_1")}
    ) == "external_add:linear:lin_1"
    assert state.external_objects[1]["parent"] == "rot_1"

    assert studio_state.apply_action(
        state, {"kind": "external_motion", "id": "rot_1", "value": 270.0}
    ).startswith("external_motion:rot_1:")
    assert state.external_objects[0]["motion"] == 180.0
    assert studio_state.apply_action(
        state, {"kind": "external_motion", "id": "lin_1", "value": -400.0}
    ) == "external_motion:lin_1:-250.00"

    assert studio_state.apply_action(
        state, {"kind": "external_position", "id": "rot_1", "position_mm": [1.0, 2.0, 3.0], "yaw_deg": 45.0}
    ) == "external_position:rot_1"
    assert state.external_objects[0]["position_mm"] == [1.0, 2.0, 3.0]
    assert state.external_objects[0]["yaw_deg"] == 45.0

    assert studio_state.apply_action(
        state, {"kind": "external_parent", "id": "lin_1", "parent": "rot_1"}
    ) == "external_parent:lin_1:rot_1"
    assert studio_state.apply_action(
        state, {"kind": "external_parent", "id": "rot_1", "parent": "lin_1"}
    ) == "ignored:external_parent", "a parent cycle must be refused"

    local = np.eye(4).reshape(-1).tolist()
    assert studio_state.apply_action(
        state, {"kind": "external_attach_workpiece", "parent": "rot_1", "local_matrix": local}
    ) == "external_attach_workpiece:rot_1"
    assert state.workpiece_load == {"parent": "rot_1", "local_matrix": local}
    assert studio_state.apply_action(
        state, {"kind": "external_show_axes", "value": False}
    ) == "external_show_axes:off"
    assert state.show_external_axes is False

    # Removing the parent drops the workpiece load attached under it and
    # re-roots children while the load disappears.
    assert studio_state.apply_action(
        state, {"kind": "external_remove", "id": "rot_1"}
    ) == "external_remove:rot_1"
    assert state.workpiece_load is None
    assert [item["id"] for item in state.external_objects] == ["lin_1"]
    assert state.external_objects[0]["parent"] == ""


def test_state_external_actions_ignore_bad_inputs():
    state = studio_state.StudioState()
    studio_state.apply_action(state, {"kind": "external_add", "object": _turntable_spec()})
    studio_state.apply_action(state, {"kind": "external_add", "object": {"kind": "fixture", "id": "fix_1"}})
    assert studio_state.apply_action(state, {"kind": "external_add", "object": {"kind": "bad"}}) == "ignored:external_add"
    assert studio_state.apply_action(state, {"kind": "external_remove", "id": "nope"}) == "ignored:external_remove"
    assert studio_state.apply_action(state, {"kind": "external_motion", "id": "fix_1", "value": 5.0}) == "ignored:external_motion"
    assert studio_state.apply_action(state, {"kind": "external_motion", "id": "rot_1", "value": float("nan")}) == "ignored:external_motion"
    assert studio_state.apply_action(state, {"kind": "external_motion", "id": "rot_1", "value": "abc"}) == "ignored:external_motion"
    assert studio_state.apply_action(
        state, {"kind": "external_position", "id": "rot_1", "position_mm": [1.0, 2.0]}
    ) == "ignored:external_position"
    assert studio_state.apply_action(
        state, {"kind": "external_position", "id": "rot_1", "yaw_deg": float("inf")}
    ) == "ignored:external_position"
    assert studio_state.apply_action(
        state, {"kind": "external_attach_workpiece", "parent": "nope", "local_matrix": list(range(16))}
    ) == "ignored:external_attach_workpiece"
    assert studio_state.apply_action(
        state, {"kind": "external_attach_workpiece", "parent": "rot_1", "local_matrix": [1.0, 2.0]}
    ) == "ignored:external_attach_workpiece"
    # Detach is always accepted.
    assert studio_state.apply_action(
        state, {"kind": "external_attach_workpiece", "parent": ""}
    ) == "external_attach_workpiece:none"
    assert state.workpiece_load is None


def test_state_to_dict_carries_external_objects_load_and_axis_visibility():
    state = studio_state.StudioState()
    studio_state.apply_action(state, {"kind": "external_add", "object": _turntable_spec()})
    local = np.eye(4).reshape(-1).tolist()
    studio_state.apply_action(
        state, {"kind": "external_attach_workpiece", "parent": "rot_1", "local_matrix": local}
    )
    studio_state.apply_action(state, {"kind": "external_show_axes", "value": False})
    payload = state.to_dict()
    assert payload["external_objects"][0]["id"] == "rot_1"
    assert payload["workpiece_load"]["parent"] == "rot_1"
    assert payload["show_external_axes"] is False
    assert "external_objects" in payload and "workpiece_load" in payload


# ---------------------------------------------------------------------------
# Studio GUI: import, loads, apply
# ---------------------------------------------------------------------------
def test_import_external_models_registers_all_three_kinds():
    ws = _gui_workspace()
    table = ws._import_external_model("turntable", str(TURNTABLE_STL))
    assert table == "rot_1"
    assert "转台" in ws._status_hint and "状态转轴" in ws._status_hint
    rail = ws._import_external_model("linear_axis", str(RAIL_STL))
    assert rail == "lin_1"
    fixture = ws._import_external_model("fixture", str(MIT_TURNTABLE_STL))
    assert fixture == "fix_1"
    kinds = {item["id"]: item["kind"] for item in ws.state.external_objects}
    assert kinds == {"rot_1": "turntable", "lin_1": "linear", "fix_1": "fixture"}
    table_entry = ws.state.external_objects[0]
    assert table_entry["travel_min"] == -180.0 and table_entry["travel_max"] == 180.0
    assert table_entry["top_z_mm"] == pytest.approx(36.0)
    assert ws._external_selected == "fix_1"
    assert ws._scene_dirty is True and ws._scene_signature_cache is None
    assert ws.state.dirty_parameters is True
    assert ws._turntable_geometry_stale is True


def test_import_external_model_reports_bad_path_and_kind():
    ws = _gui_workspace()
    assert ws._import_external_model("turntable", str(MODELS / "nope.stl")) is None
    assert "不存在" in ws._status_hint
    assert ws._import_external_model("bogus", str(TURNTABLE_STL)) is None
    assert "未知" in ws._status_hint
    assert ws.state.external_objects == []


@pytest.mark.parametrize(
    "method, kind, expected_kind",
    [
        ("_on_import_turntable", "turntable", "turntable"),
        ("_on_import_linear_axis", "linear_axis", "linear"),
        ("_on_import_fixture", "fixture", "fixture"),
    ],
)
def test_external_import_dialogs_queue_native_request_and_dispatch(
    monkeypatch, tmp_path, method, kind, expected_kind
):
    ws = _gui_workspace()
    ws._pending_file_dialog = None
    ws._import_dialog_open = False
    ws._native_dialog_open = False
    ws._import_dialog_dir = str(ROOT)
    ws._pending_external_import = None
    ws._pending_part_path = None
    ws._pending_plan_import = None
    ws._wheel_request = 0.0
    ws._dialog_owner_hwnd = lambda: 99

    getattr(ws, method)()
    request = ws._pending_file_dialog
    assert request["kind"] == kind
    assert request["title"] == studio_gui._FILE_DIALOG_TITLES[kind]
    assert request["filters"] == studio_gui._FILE_DIALOG_FILTERS[kind]
    assert request["filters"] == studio_gui._EXTERNAL_MODEL_FILTERS

    calls = []
    monkeypatch.setattr(native_file_dialog, "available", lambda: True)
    monkeypatch.setattr(
        native_file_dialog,
        "open_file",
        lambda **kwargs: calls.append(kwargs) or str(TURNTABLE_STL),
    )
    ws._pump_file_dialog()
    assert len(calls) == 1
    assert calls[0]["title"] == studio_gui._FILE_DIALOG_TITLES[kind]
    assert ws._pending_external_import == (expected_kind, str(TURNTABLE_STL))
    assert ws._pending_part_path is None and ws._pending_plan_import is None


def test_attach_workpiece_follows_turntable_and_rail_motion_and_detaches():
    ws = _gui_workspace()
    rot = ws._import_external_model("turntable", str(TURNTABLE_STL))
    rail = ws._import_external_model("linear_axis", str(RAIL_STL))
    assert ws._attach_workpiece_to(rot) is True
    assert ws.state.workpiece_load["parent"] == rot
    assert np.allclose(ws._workpiece_transform(), np.eye(4), atol=1e-9)
    studio_state.apply_action(ws.state, {"kind": "external_motion", "id": rot, "value": 90.0})
    turned = ws._workpiece_transform()
    assert np.allclose(turned[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-9)
    assert turned[2, 3] == pytest.approx(0.0, abs=1e-9)

    # Moving the rail moves the turntable and the part attached to it.
    assert ws._attach_workpiece_to(rail) is True
    assert ws.state.workpiece_load["parent"] == rail
    before = ws._workpiece_transform()
    studio_state.apply_action(ws.state, {"kind": "external_motion", "id": rail, "value": 120.0})
    after = ws._workpiece_transform()
    assert after[0, 3] - before[0, 3] == pytest.approx(120.0, abs=1e-6)

    ws._detach_workpiece()
    assert ws.state.workpiece_load is None
    assert np.allclose(ws._workpiece_transform(), np.eye(4), atol=1e-9)
    assert ws._attach_workpiece_to("missing") is False


def test_apply_external_actions_sets_flags_and_hints():
    ws = _gui_workspace()
    rail = ws._import_external_model("linear_axis", str(RAIL_STL))
    ws._scene_dirty = False
    ws._score_final_dirty = False
    ws._turntable_geometry_stale = False
    ws._params_dirty = False
    ws.state.dirty_parameters = False
    ws._apply({"kind": "external_motion", "id": rail, "value": 500.0})
    assert ws.state.external_objects[0]["motion"] == 250.0
    assert ws._scene_dirty and ws._score_final_dirty and ws._turntable_geometry_stale
    assert ws._params_dirty and ws.state.dirty_parameters
    assert ws._status_hint == "外部轴已运动"
    ws._apply({"kind": "external_show_axes", "value": False})
    assert ws.state.show_external_axes is False
    assert ws._status_hint == "状态转轴已隐藏"


# ---------------------------------------------------------------------------
# Scene geometry, state-axis guides and occlusion
# ---------------------------------------------------------------------------
def test_external_scene_props_draw_body_and_guides_with_binding_modes():
    o3d = pytest.importorskip("open3d")
    ws = _gui_workspace()
    ws.o3d = o3d
    rot = ws._import_external_model("turntable", str(TURNTABLE_STL))
    rail = ws._import_external_model("linear_axis", str(RAIL_STL))
    fix = ws._import_external_model("fixture", str(MIT_TURNTABLE_STL))
    props = ws._external_scene_props()
    by_name = {entry[0]: entry for entry in props}
    assert set(by_name) == {
        f"ext:{rot}:body",
        f"extaxis_{rot}_line",
        f"extaxis_{rot}_cursor",
        f"ext:{rail}:body",
        f"extaxis_{rail}_line",
        f"extaxis_{rail}_cursor",
        f"ext:{fix}:body",
    }
    assert by_name[f"extaxis_{rot}_line"][5] == "body", "turntable pointer rotates with the table"
    assert by_name[f"extaxis_{rail}_line"][5] == "mount", "rail guide stays on the static mount"
    assert by_name[f"extaxis_{rail}_cursor"][5] == "body"
    assert by_name[f"extaxis_{rot}_line"][3] == "unlitLine"
    assert by_name[f"ext:{rot}:body"][3] == "defaultLit"
    assert len(by_name[f"ext:{fix}:body"][1].vertices) > 0

    ws.state.show_external_axes = False
    hidden = {entry[0] for entry in ws._external_scene_props()}
    assert hidden == {f"ext:{rot}:body", f"ext:{rail}:body", f"ext:{fix}:body"}


def test_scene_draws_external_body_and_axes_and_motion_moves_only_transforms():
    ws, o3d = _scene_workspace()
    rot = ws._import_external_model("turntable", str(TURNTABLE_STL))
    rail = ws._import_external_model("linear_axis", str(RAIL_STL))
    ws.state.external_objects[0]["position_mm"] = [5.0, 5.0, 0.0]
    # Mount the rail on the turntable so its guide must follow the *parent's*
    # static mount (mode "mount") while its body also follows its own travel.
    ws.state.external_objects[1]["parent"] = rot
    ws.state.external_objects[1]["position_mm"] = [10.0, 0.0, 0.0]
    ws._populate_scene()
    names = set(ws.scene.items)
    assert f"ext:{rot}:body" in names
    assert f"extaxis_{rot}_line" in names and f"extaxis_{rot}_cursor" in names
    assert f"ext:{rail}:body" in names and f"extaxis_{rail}_line" in names
    bindings = {name: (oid, mode) for name, oid, mode in ws._external_bindings}
    assert bindings[f"ext:{rot}:body"] == (rot, "body")
    assert bindings[f"extaxis_{rail}_line"] == (rail, "mount")
    assert f"ext:{rot}:body" in ws._prop_boxes, "imported bodies are pickable scene objects"

    ws._update_pose_transforms()
    assert np.allclose(ws.scene.transforms[f"ext:{rot}:body"][:3, 3], [5.0, 5.0, 0.0])
    clears_before = ws.scene.clears
    studio_state.apply_action(ws.state, {"kind": "external_motion", "id": rail, "value": 120.0})
    # Motion does not change the structural signature: no rebuild required,
    # the transforms carry the movement.
    ws._populate_scene()
    assert ws.scene.clears == clears_before, "motion must not rebuild the scene"
    ws._update_pose_transforms()
    rail_mount = ws.scene.transforms[f"extaxis_{rail}_line"]
    assert np.allclose(rail_mount[:3, 3], [15.0, 5.0, 0.0]), "guide stays on the parent mount"
    rail_body = ws.scene.transforms[f"ext:{rail}:body"]
    assert np.allclose(rail_body[:3, 3], [135.0, 5.0, 0.0], atol=1e-6)

    # Hiding the guides is structural: the next populate drops the line sets.
    studio_state.apply_action(ws.state, {"kind": "external_show_axes", "value": False})
    ws._populate_scene()
    names = set(ws.scene.items)
    assert f"ext:{rot}:body" in names
    assert not any(name.startswith("extaxis_") for name in names)


class _Geometry:
    def __init__(self, vertices, triangles):
        self.vertices = np.asarray(vertices, dtype=float)
        self.triangles = np.asarray(triangles, dtype=np.int32)


class _OccluderScene:
    def __init__(self, transforms=None):
        self.transforms = dict(transforms or {})

    def get_geometry_transform(self, name):
        return self.transforms.get(name, np.eye(4))

    def geometry_is_visible(self, name):
        return True


def _plate(z: float = 0.0, half: float = 50.0):
    vertices = [[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]]
    return _Geometry(vertices, [[0, 1, 2], [0, 2, 3]])


def _blocks_marker(occluder) -> bool:
    fractions = occluder.visible_fractions(
        [0.0, 0.0, 900.0],
        np.array([[0.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 1.0]]),
        np.array([6.0]),
    )
    return bool(fractions[0] < 0.5)


def test_external_body_enters_ray_occluder_but_axis_guide_lines_never_do():
    ws = object.__new__(studio_gui._StudioWorkspace)
    plate = _plate(z=0.0)
    lift = np.eye(4)
    lift[2, 3] = 500.0
    ws._added_props = {
        "ext:rot_1:body": (plate, None),
        "extaxis_rot_1_line": (plate, None),  # even a solid impostor must be skipped
        "extaxis_rot_1_cursor": (plate, None),
    }
    ws.scene = _OccluderScene({"ext:rot_1:body": lift})
    occluder = ws._scene_ray_occluder()
    assert occluder is not None and occluder.triangle_count == 2
    assert _blocks_marker(occluder) is True

    ws2 = object.__new__(studio_gui._StudioWorkspace)
    ws2._added_props = {
        "extaxis_rot_1_line": (plate, None),
        "extaxis_rot_1_cursor": (plate, None),
    }
    ws2.scene = _OccluderScene()
    assert ws2._scene_ray_occluder() is None


def test_external_body_blocks_marker_visibility_as_mesh_fallback():
    from sim import pose_probe, pose_score, sensor_views

    def camera(position, target):
        pose = sensor_views.look_at_camera_pose(position, target)
        return {
            "id": "cam",
            "position_mm": pose["position_mm"],
            "quaternion_wxyz": pose["quaternion_wxyz"],
            "fov_deg": 60.0,
        }

    cameras = [
        camera([-60.0, 0.0, 900.0], [0.0, 0.0, 0.0]),
        camera([60.0, 0.0, 900.0], [0.0, 0.0, 0.0]),
    ]
    markers = {
        "ids": ["m0"],
        "positions": [[0.0, 0.0, 0.0]],
        "diameter_mm": 40.0,
        "normals": [[0.0, 0.0, 1.0]],
    }
    plate = (
        [[-100.0, -100.0, 400.0], [100.0, -100.0, 400.0],
         [100.0, 100.0, 400.0], [-100.0, 100.0, 400.0]],
        [[0, 1, 2], [0, 2, 3]],
    )
    assert pose_probe.marker_visibility(markers, cameras, occluders=[])["visible"] == ["m0"]
    blocked = pose_probe.marker_visibility(markers, cameras, occluders=[plate])
    assert blocked["visible"] == [] and blocked["reasons"].get("occluded") == 2

    engine = pose_probe.ScoreEngine()
    engine.observe(
        pose_probe.PoseInputs(
            markers=markers,
            cameras=cameras,
            collision=False,
            tracker=True,
            occluders=[plate],
            timestamp=1.0,
        )
    )
    report = engine.last_reports["tracker"]
    assert isinstance(report, pose_score.TrackerReport)
    assert report.matched == 0 and report.missing == ["m0"]
    engine.observe(
        pose_probe.PoseInputs(
            markers=markers,
            cameras=cameras,
            collision=False,
            tracker=True,
            occluders=[],
            timestamp=2.0,
        )
    )
    assert engine.last_reports["tracker"].matched == 1


def test_score_inputs_hands_external_mesh_to_the_tracker_occluder_fallback():
    ws = _gui_workspace()
    ws._import_external_model("turntable", str(TURNTABLE_STL))
    ws._score_engine = SimpleNamespace(
        continuity=SimpleNamespace(push=lambda *a, **k: None),
        series_of=lambda payload: None,
        overlap_for=lambda masks, index: 0.0,
        configure_scene=lambda *a, **k: True,
    )
    ws._current_frames = lambda: [np.eye(4) for _ in range(7)]
    ws._sensor_frame = lambda: np.eye(4)
    ws._flange_to_sensor_matrix = lambda: np.eye(4)
    ws._preview_context = lambda: {
        "workpiece": {"vertices": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "triangles": [[0, 1, 2]]},
        "markers": {},
        "cameras_2d": [],
    }
    ws._scene_ray_occluder = lambda: "-ray-occluder"
    ws._scan_result = None
    ws._score_masks = {}
    inputs = ws._score_inputs(1.0)
    assert inputs is not None
    assert inputs.occluder == "-ray-occluder"
    assert len(inputs.occluders) == 2, "workpiece + the imported turntable body"
    external_verts = np.asarray(inputs.occluders[1][0])
    expected = ws._external_solid_obstacles()[0]["vertices"]
    assert external_verts.shape == expected.shape
    assert np.allclose(external_verts, expected)


def test_sync_scan_geometry_includes_external_mesh_and_updates_with_motion():
    ws = _gui_workspace()
    ws.payload = {
        "scene_dataset": {
            "workpiece": {"vertices": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], "triangles": [[0, 1, 2]]},
            "obstacles": [
                {
                    "id": "fixture",
                    "vertices": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    "triangles": [[0, 1, 2]],
                }
            ],
        }
    }

    class _Overlay:
        def __init__(self):
            self.geometry = None
            self.occluders = None
            self.probes = SimpleNamespace(size=0)

        def set_geometry(self, vertices, triangles):
            self.geometry = (vertices, triangles)

        def set_occluders(self, occluders):
            self.occluders = list(occluders)

    ws._scan = _Overlay()
    rot = ws._import_external_model("turntable", str(TURNTABLE_STL))
    ws._sync_scan_geometry()
    assert ws._scan.geometry is not None
    assert len(ws._scan.occluders) == 2, "payload obstacle + imported turntable"
    first = np.asarray(ws._scan.occluders[1][0], dtype=float)
    assert first.shape[0] == len(ws._external_solid_obstacles()[0]["vertices"])

    studio_state.apply_action(ws.state, {"kind": "external_motion", "id": rot, "value": 60.0})
    ws._sync_scan_geometry()
    second = np.asarray(ws._scan.occluders[1][0], dtype=float)
    assert not np.allclose(first, second), "occluder mesh must follow the rotated table"


def test_score_scene_configuration_adds_external_obstacles_and_rebuilds_on_motion():
    ws = _gui_workspace()
    ws.payload = {
        "scene_dataset": {
            "workpiece": {"vertices": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], "triangles": [[0, 1, 2]]},
            "obstacles": [
                {
                    "id": "cell_fixture",
                    "vertices": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    "triangles": [[0, 1, 2]],
                }
            ],
            "link_radii_mm": [20.0, 20.0],
        }
    }
    calls = []

    class _Engine:
        def configure_scene(self, workpiece, obstacles, radii, **kwargs):
            calls.append(
                {
                    "obstacles": obstacles,
                    "names": list(kwargs.get("obstacle_names") or []),
                    "fidelity": kwargs.get("fidelity"),
                }
            )
            return True

    rot = ws._import_external_model("turntable", str(TURNTABLE_STL))
    ws._score_masks = {}
    key_before = ws._score_geometry_key()
    ws._configure_score_scene(_Engine())
    ws._configure_score_scene(_Engine())
    assert len(calls) == 1, "unchanged geometry key must reuse the BVH build"
    assert calls[0]["names"] == ["cell_fixture", f"external:{rot}"]
    assert len(calls[0]["obstacles"]) == 2
    verts_before = np.asarray(calls[0]["obstacles"][1]["vertices"], dtype=float)

    studio_state.apply_action(ws.state, {"kind": "external_motion", "id": rot, "value": 45.0})
    key_after = ws._score_geometry_key()
    assert key_after != key_before, "moving an axis must invalidate the collision scene key"
    ws._configure_score_scene(_Engine())
    assert len(calls) == 2
    verts_after = np.asarray(calls[1]["obstacles"][1]["vertices"], dtype=float)
    assert not np.allclose(verts_before, verts_after)


def test_collision_probe_signature_rebuilds_when_obstacle_vertices_move():
    built = []

    class _FakeMesh:
        pass

    class _FakeScene:
        pass

    class _FakeChecker:
        def __init__(self, scene, radii=None):
            self.scene = scene
            self.radii = radii
            built.append(self)

        def set_self_collision_enabled(self, _value):
            pass

        def build(self):
            pass

    class _FakeCore:
        Scene = _FakeScene
        Mesh = _FakeMesh
        CollisionChecker = _FakeChecker

    engine = pose_probe.ScoreEngine(core=_FakeCore())
    workpiece = {
        "vertices": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
        "triangles": [[0, 1, 2]],
    }
    obstacle = {
        "id": "external:lin_1",
        "vertices": np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=float),
        "triangles": np.array([[0, 1, 2]], dtype=np.int64),
    }
    assert engine.configure_scene(workpiece, [obstacle], [20.0], obstacle_names=["external:lin_1"]) is True
    assert engine.collision._names == ["external:lin_1"]
    assert len(built) == 1
    assert engine.configure_scene(workpiece, [obstacle], [20.0], obstacle_names=["external:lin_1"]) is True
    assert len(built) == 1, "identical geometry must reuse the checker"

    moved = dict(obstacle)
    moved["vertices"] = obstacle["vertices"] + np.array([25.0, 0.0, 0.0])
    assert engine.configure_scene(workpiece, [moved], [20.0], obstacle_names=["external:lin_1"]) is True
    assert len(built) == 2, "same obstacle count with moved vertices must rebuild the BVH"


# ---------------------------------------------------------------------------
# Replan snapshot + CLI planner routing
# ---------------------------------------------------------------------------
def test_replan_snapshot_carries_external_obstacles_and_signature():
    from sim.studio_constants import _plan_inputs

    ws = _gui_workspace()
    rot = ws._import_external_model("turntable", str(TURNTABLE_STL))
    snapshot = studio_gui._StudioWorkspace._replan_snapshot(ws)
    assert snapshot["part_plan"] is None
    assert snapshot["external_plan_signature"] == external_axes.signature(
        ws.state.external_objects, ws.state.workpiece_load
    )
    assert len(snapshot["external_obstacles"]) == 1
    assert snapshot["external_obstacles"][0]["id"] == f"external:{rot}"
    inputs = _plan_inputs(snapshot)
    assert "external_plan_signature" in inputs
    assert inputs["external_plan_signature"] == snapshot["external_plan_signature"]


def test_cli_route_studio_external_writes_binary_stls_and_override(tmp_path):
    from inspect_studio import cli

    vertices = [
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [0.0, 0.0, 10.0],
    ]
    triangles = [[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]]
    args = SimpleNamespace(out=str(tmp_path))
    params = {
        "external_obstacles": [
            {"id": "external:rot_1", "vertices": vertices, "triangles": triangles},
            {"id": "bad", "vertices": [], "triangles": []},
            "not a mapping",
        ]
    }
    overrides = cli._route_studio_external(args, params)
    assert len(overrides) == 1
    prefix = cli._STUDIO_EXTERNAL_OBSTACLE_KEY + "="
    assert overrides[0].startswith(prefix)
    paths = json.loads(overrides[0][len(prefix):])
    assert len(paths) == 1
    written = Path(paths[0])
    assert written.is_file()
    assert written.name == "external_rot_1.stl"
    raw = written.read_bytes()
    assert struct.unpack("<I", raw[80:84])[0] == 4
    assert len(raw) == 84 + 50 * 4

    assert cli._route_studio_external(args, {}) == []
    assert cli._route_studio_external(args, {"external_obstacles": []}) == []
