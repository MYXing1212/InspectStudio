"""T36: the selection highlight must paint, and must never end the session.

The reported symptom was "clicking the workpiece in the object tree crashes with
exit code 2". The tree was innocent: selecting a node rebuilds the scene with a
highlighted material, and that material set ``MaterialRecord.base_emissive`` --
a field that has never existed in Open3D. The AttributeError escaped ``pump()``,
the workspace declared itself "degraded", and the launcher exited 2. One
cosmetic defect therefore took down a whole session, for *any* tree node.

These tests pin the two halves of the fix: the highlight uses a channel this
Open3D build actually honours, and a failing scene rebuild is contained instead
of terminating the workspace.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_errors, studio_gui, studio_state  # noqa: E402


class _FakeDpg:
    """Recorder covering the widgets the status/inspector writes touch."""

    def __init__(self) -> None:
        self.values: dict = {}
        self.shown: dict = {}
        self.labels: dict = {}

    def set_value(self, tag, value):
        self.values[tag] = value

    def get_value(self, tag):
        return self.values.get(tag)

    def configure_item(self, tag, **kwargs):
        if "show" in kwargs:
            self.shown[tag] = bool(kwargs["show"])
        if "label" in kwargs:
            self.labels[tag] = kwargs["label"]

    def does_item_exist(self, _tag):
        return True

    def add_text(self, text="", **kwargs):
        if kwargs.get("tag"):
            self.values[kwargs["tag"]] = text

    def add_button(self, **_kwargs):
        pass

    def add_separator(self, *_args, **_kwargs):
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

    def remove_geometry(self, name):
        self.items.pop(name, None)

    def has_geometry(self, name):
        return name in self.items

    def set_background(self, *_args):
        pass

    def set_lighting(self, *_args):
        pass

    def show_ground_plane(self, *_args):
        pass


def _workspace():
    """Bare workspace wired to a real Open3D material factory."""
    o3d = pytest.importorskip("open3d")
    rendering = pytest.importorskip("open3d.visualization.rendering")
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _FakeDpg()
    ws.o3d = o3d
    ws.rendering = rendering
    ws.scene = _RecordingScene()
    ws.state = studio_state.StudioState()
    ws.payload = {}
    ws._added_props = {}
    ws._prop_boxes = {}
    ws._imported_mesh = None
    ws._imported_bounds = None
    ws._imported_geometry = None
    ws._urdf = None
    ws._robot_kin = None
    ws._scan = None
    ws._scan_mesh = None
    ws._scene_signature_cache = None
    ws._scene_error_key = None
    ws._error_records = []
    ws._last_error = None
    ws._last_good_scene = None
    ws._frame_current = False
    ws._frame_placeholder = False
    ws._yaw = 0.0
    ws._pitch = 0.5
    ws._center = np.zeros(3)
    ws._distance = 2400.0
    ws._gizmo_last_frame = None
    ws._gizmo_last_camera = None
    # Scene rebuilding is what these tests exercise; camera/renderer work is
    # covered elsewhere and would need a live Filament engine here.
    ws._set_scene_camera = lambda: None
    ws._update_pose_transforms = lambda: None
    ws._safe_render = lambda: np.zeros(
        (studio_gui._SCENE_H, studio_gui._SCENE_W, 3), np.uint8
    )
    ws._gizmo_frame = lambda: None
    return ws


def _box(o3d, size: float = 10.0):
    mesh = o3d.geometry.TriangleMesh.create_box(size, size, size)
    mesh.compute_vertex_normals()
    return o3d.t.geometry.TriangleMesh.from_legacy(mesh)


# ---------------------------------------------------------------------------
# The defect itself: every shading branch must survive ``highlight=True``
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "shader,kwargs",
    [
        ("defaultLit", {}),
        ("defaultLit", {"matte": True}),
        ("defaultLit", {"satin": True}),
        ("defaultUnlit", {}),
        ("unlitLine", {"line_width": 2.0}),
    ],
)
def test_highlight_never_sets_a_field_material_record_lacks(shader, kwargs):
    """Any assignment to a non-existent field raises right here.

    ``base_emissive`` was such a field: it looked plausible, so the mistake
    survived from T10 until an operator clicked a tree node. Exercising all
    five shading branches with a *real* MaterialRecord is what makes a future
    typo fail in CI instead of in the operator's session.
    """
    ws = _workspace()
    ws._add_material("probe", _box(ws.o3d), shader, highlight=True, **kwargs)
    assert "probe" in ws.scene.items


def test_highlight_tints_warm_without_washing_the_surface_out():
    """Selection feedback is a hue shift, not a white-out.

    The old intent was additive (0.34 emissive); a multiplicative tint is what
    this build honours, so the blue channel must drop out while red stays put --
    that reads as "picked" on the pale arm instead of a blown-out silhouette.
    """
    ws = _workspace()
    ws._add_material("part", _box(ws.o3d), "defaultLit", highlight=True)
    material = ws.scene.items["part"]
    red, green, blue = (float(v) for v in material.base_color[:3])
    assert red == pytest.approx(1.0), "red must not be attenuated: it stays lit"
    assert red > green > blue, "a warm tint needs the channels to descend"
    assert blue > 0.05, "a near-black blue channel would be a colour cast"


def test_dark_satin_parts_get_gloss_because_tinting_black_does_nothing():
    """A 0.03 carbon housing cannot be tinted -- so it gets a specular glint."""
    ws = _workspace()
    ws._add_material("housing", _box(ws.o3d), "defaultLit", highlight=True, satin=True)
    material = ws.scene.items["housing"]
    assert float(material.base_metallic) >= 0.8
    assert float(material.base_roughness) <= 0.2


def test_unselected_geometry_keeps_the_neutral_material():
    """Only the selected object may be tinted, or everything looks selected."""
    ws = _workspace()
    ws._add_material("plain", _box(ws.o3d), "defaultLit")
    material = ws.scene.items["plain"]
    assert list(material.base_color)[:3] == pytest.approx([1.0, 1.0, 1.0])
    assert float(material.base_roughness) > 0.2


# ---------------------------------------------------------------------------
# End to end through the tree: every node selects and repaints
# ---------------------------------------------------------------------------
def _scene_payload() -> dict:
    return {
        "scene_dataset": {
            "workpiece": {
                "vertices": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
                "triangles": [[0, 1, 2]],
            },
            "cameras": [
                {
                    "id": "CAM_L",
                    "position_mm": [0.0, 1800.0, 2100.0],
                    "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                }
            ],
        },
        "coverage_payload": {},
        "trajectory_payload": {},
        "link_frames": [np.eye(4) for _ in range(7)],
    }


@pytest.fixture()
def scene_workspace():
    ws = _workspace()
    ws.payload = _scene_payload()
    ws._queue_previews = lambda: None
    ws._log_event = lambda *args, **kwargs: None
    ws._refresh_labels = lambda: None
    return ws


def test_every_tree_node_can_be_selected_and_repainted(scene_workspace):
    """The reported crash, replayed once per node.

    ``_on_tree_select`` schedules a repaint and the repaint is where the old
    AttributeError surfaced, so the test has to do both: select, then rebuild.
    """
    ws = scene_workspace
    for node_id, _label, _layer in studio_state.SCENE_TREE:
        ws._on_tree_select(node_id)
        assert ws.state.selected == node_id
        ws._populate_scene()
        ws._scene_signature_cache = None


def test_selecting_a_layer_tints_exactly_that_layer(scene_workspace):
    """Selection has to reach the material, not just the tree label."""
    ws = scene_workspace
    ws._populate_scene()
    ws._on_tree_select("scene_workpiece")
    ws._scene_signature_cache = None
    ws._populate_scene()
    tinted = [
        name for name, material in ws.scene.items.items()
        if list(np.asarray(material.base_color)[:3]) != [1.0, 1.0, 1.0]
    ]
    assert tinted, "the selected layer must be tinted"
    assert all("workpiece" in name or name == "__imported_part__" for name in tinted)


def test_selection_change_invalidates_the_scene_signature(scene_workspace):
    """A rebuild cache that ignored the selection would freeze the highlight."""
    ws = scene_workspace
    before = ws._scene_signature()
    ws.state.selected = "scene_workpiece"
    assert ws._scene_signature() != before


# ---------------------------------------------------------------------------
# Containment: a failing rebuild must not end the session
# ---------------------------------------------------------------------------
def test_scene_rebuild_failure_keeps_the_session_alive(scene_workspace):
    ws = scene_workspace
    previous = np.full((studio_gui._SCENE_H, studio_gui._SCENE_W, 3), 7, np.uint8)
    ws._last_good_scene = previous

    def boom():
        raise AttributeError("'MaterialRecord' object has no attribute 'base_emissive'")

    ws._populate_scene = boom
    frame = ws.render_scene()

    assert frame is previous, "the last coherent picture must stay on the canvas"
    assert ws._last_error is not None
    assert ws._last_error.code.startswith("SCENE-REBUILD")
    assert ws._last_error.trace_id, "an unexpected failure carries a report id"
    assert ws._scene_error_key is not None


def test_first_paint_failure_returns_the_placeholder(scene_workspace):
    """With no previous frame there is nothing to keep: show the empty canvas."""
    ws = scene_workspace
    ws._populate_scene = lambda: (_ for _ in ()).throw(ValueError("bad scene"))
    frame = ws.render_scene()
    assert frame.shape == (studio_gui._SCENE_H, studio_gui._SCENE_W, 3)
    assert ws._last_error is not None


def test_repeated_identical_failure_is_reported_once(scene_workspace):
    """A broken builder runs every frame; the operator needs one report."""
    ws = scene_workspace
    ws._populate_scene = lambda: (_ for _ in ()).throw(ValueError("same failure"))
    ws.render_scene()
    ws.render_scene()
    ws.render_scene()
    assert len(ws._error_records) == 1


def test_a_different_failure_is_reported_again(scene_workspace):
    ws = scene_workspace
    ws._populate_scene = lambda: (_ for _ in ()).throw(ValueError("first"))
    ws.render_scene()
    ws._populate_scene = lambda: (_ for _ in ()).throw(ValueError("second"))
    ws.render_scene()
    assert len(ws._error_records) == 2


def test_successful_rebuild_clears_the_dedupe_key(scene_workspace):
    ws = scene_workspace
    ws._populate_scene = lambda: (_ for _ in ()).throw(ValueError("once"))
    ws.render_scene()
    assert ws._scene_error_key is not None

    calls = {"n": 0}

    def populate():
        calls["n"] += 1

    ws._populate_scene = populate
    ws.render_scene()
    assert ws._scene_error_key is None, "a later identical failure is news again"


# ---------------------------------------------------------------------------
# The error itself must be classifiable
# ---------------------------------------------------------------------------
def test_highlight_attribute_error_classifies_as_a_program_defect():
    error = studio_errors.error_from_exception(
        AttributeError("'MaterialRecord' object has no attribute 'base_emissive'"),
        code="SCENE-REBUILD",
    )
    assert error.expected is False, "a missing field is a defect, not user input"
    assert error.trace_id
    assert error.code == "SCENE-REBUILD-UNKNOWN" or error.code.startswith(
        "SCENE-REBUILD"
    )
