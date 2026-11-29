# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Head-less tests for the Open3D GUI bridge (``sim.visualizer``).

Real Open3D geometry objects are used (no display needed), but the window is a
fake that records add/remove/callback calls. This catches the wiring bugs that
mock-only tests miss while keeping CI display-free.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import interactive as I  # noqa: E402
from sim import visualizer as V  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


class FakeVis:
    """Minimal stand-in for ``VisualizerWithKeyCallback``."""

    def __init__(self):
        self.added = []
        self.removed = []
        self.keys = {}
        self.animations = []
        self.resets = 0

    def add_geometry(self, geometry, reset):
        self.added.append(geometry)

    def remove_geometry(self, geometry, reset):
        self.removed.append(geometry)

    def reset_view_point(self, value):
        self.resets += 1

    def register_key_action_callback(self, key, callback):
        self.keys[key] = callback

    def register_animation_callback(self, callback):
        self.animations.append(callback)


@pytest.fixture()
def sample_payloads():
    scene = {
        "workpiece": {
            "vertices": [[0, 0, 0], [10, 0, 0], [0, 10, 0]],
            "triangles": [[0, 1, 2]],
        },
        "markers": {"ids": ["m1", "m2"], "positions": [[1, 1, 1], [2, 2, 2]]},
        "cameras": [{"position_mm": [0, 0, 100], "quaternion_wxyz": [1, 0, 0, 0]}],
        "targets": [
            {"positions": [[1, 1, 0], [2, 1, 0]], "normals": [[0, 0, 1], [0, 0, 1]]}
        ],
    }
    coverage = {
        "per_point_best_quality": [0.9, 0.5],
        "per_point_covered": [True, True],
        "fidelity": {"level": "mid"},
    }
    trajectory = {
        "waypoints": [
            {
                "sensor_pose": {
                    "position_mm": [0, 0, 50],
                    "orientation": {"qw": 1, "qx": 0, "qy": 0, "qz": 0},
                },
                "is_measurement": True,
            },
            {
                "sensor_pose": {
                    "position_mm": [1, 0, 50],
                    "orientation": {"qw": 1, "qx": 0, "qy": 0, "qz": 0},
                },
                "is_measurement": False,
            },
            {
                "sensor_pose": {
                    "position_mm": [2, 0, 50],
                    "orientation": {"qw": 1, "qx": 0, "qy": 0, "qz": 0},
                },
                "is_measurement": True,
            },
        ],
        "segments": [],
    }
    return scene, coverage, trajectory


@pytest.fixture()
def viewer_factory(sample_payloads):
    o3d = V._import_open3d()
    scene, coverage, trajectory = sample_payloads

    def make(state=None, *, callbacks=None, station_frames=None, on_fidelity_change=None):
        layers, counts = V._build_layers(
            o3d,
            scene_dataset=scene,
            coverage_payload=coverage,
            trajectory_payload=trajectory,
            marker_visibility=None,
        )
        st = state or I.InteractiveState(station_count=2)
        viewer = V.InteractiveViewer(
            o3d, layers, st,
            station_link_frames=station_frames,
            on_fidelity_change=(on_fidelity_change if on_fidelity_change is not None else callbacks),
        )
        return viewer, counts, (scene, coverage, trajectory)

    return make


def test_build_layers_names_are_covered_by_logical_groups(viewer_factory):
    viewer, counts, _ = viewer_factory()
    names = list(viewer._geometry)
    assert "workpiece" in names
    assert "coverage_heatmap" in names
    assert "stations_axis_0" in names
    assert all(I.layer_group(name) in I.LOGICAL_LAYERS for name in names)
    assert counts["markers_visible"] == 2


def test_install_registers_all_bound_keys_and_animation(viewer_factory):
    viewer, _, _ = viewer_factory()
    vis = FakeVis()
    viewer.install(vis)
    assert set(vis.keys) == set(I.KEY_ACTIONS)
    assert len(vis.animations) == 1


def test_key_toggle_adds_removes_geometry_and_keeps_camera(viewer_factory):
    viewer, _, _ = viewer_factory()
    vis = FakeVis()
    viewer.install(vis)
    viewer.sync_visibility(vis)
    initial = len(vis.added)
    assert initial > 0

    # Digit 6 toggles the heatmap group off.
    assert vis.keys[54](vis, 54, 1, 0) is True
    assert "heatmap" not in viewer.state.visible_layers()
    assert len(vis.removed) > 0
    after_off = len(vis.added)

    # Toggling back on adds exactly one geometry (the heatmap cloud).
    assert vis.keys[54](vis, 54, 1, 0) is True
    assert "heatmap" in viewer.state.visible_layers()
    assert len(vis.added) == after_off + 1


def test_release_action_is_ignored(viewer_factory):
    viewer, _, _ = viewer_factory()
    vis = FakeVis()
    viewer.install(vis)
    viewer.sync_visibility(vis)
    before = viewer.state.to_dict()
    assert vis.keys[54](vis, 54, 0, 0) is False  # GLFW_RELEASE
    assert viewer.state.to_dict() == before


def test_help_key_prints_to_stderr_and_records_state(viewer_factory, capsys):
    viewer, _, _ = viewer_factory()
    vis = FakeVis()
    viewer.install(vis)
    # 'H' = 72; help must never go to stdout (the CLI keeps it JSON-pure).
    assert vis.keys[72](vis, 72, 1, 0) is True
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "InspectStudio interactive keys" in captured.err
    assert viewer.state.last_action == "view:help"


def test_station_key_updates_arm_skeleton_geometry(viewer_factory):
    o3d = V._import_open3d()
    base = [[[1, 0, 0, i], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] for i in range(7)]
    shifted = [[[1, 0, 0, i + 5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] for i in range(7)]

    # The viewer's _build_layers call in the fixture has no arm layer (no
    # link_frames), so build one explicitly with an initial arm configuration.
    layers, _ = V._build_layers(
        o3d,
        scene_dataset={"workpiece": {"vertices": [[0, 0, 0]], "triangles": []}},
        coverage_payload={},
        trajectory_payload={},
        marker_visibility=None,
        link_frames=base,
    )
    assert any(name == "arm_skeleton" for name, _, _ in layers)
    viewer = V.InteractiveViewer(
        o3d, layers, I.InteractiveState(station_count=2),
        station_link_frames=[base, shifted],
    )
    skeleton = viewer._geometry["arm_skeleton"]
    first_x = float(skeleton.points[0][0])
    vis = FakeVis()
    viewer.install(vis)
    assert vis.keys[263](vis, 263, 1, 0) is True  # prev -> station 1
    assert float(skeleton.points[0][0]) == pytest.approx(first_x + 5.0)


def test_animation_advances_only_after_cadence(viewer_factory):
    viewer, _, _ = viewer_factory()
    vis = FakeVis()
    viewer.install(vis)
    viewer.state.set_playing(True)
    for _ in range(viewer._PLAYBACK_FRAMES_PER_STATION - 1):
        assert vis.animations[0](vis) is False
        assert viewer.state.station_index == 0
    assert vis.animations[0](vis) is True
    assert viewer.state.station_index == 1


def test_fidelity_without_callback_is_rejected_honestly(viewer_factory):
    viewer, _, _ = viewer_factory()
    vis = FakeVis()
    viewer.install(vis)
    assert viewer.state.fidelity_level == "mid"
    assert vis.keys[290](vis, 290, 1, 0) is True  # F1 = low
    assert viewer.state.fidelity_applied is False
    assert viewer.state.fidelity_level == "mid"
    assert viewer.state.last_action == "fidelity:rejected:low"


def test_fidelity_with_callback_applies_and_rebuilds(viewer_factory):
    viewer, _, payloads = viewer_factory()
    scene, coverage, trajectory = payloads

    def replan(level):
        return {
            "scene_dataset": scene,
            "coverage_payload": coverage,
            "trajectory_payload": trajectory,
            "marker_visibility": None,
            "link_frames": None,
            "station_link_frames": [],
            "fidelity_level": level,
        }

    viewer._on_fidelity_change = replan
    vis = FakeVis()
    viewer.install(vis)
    assert vis.keys[292](vis, 292, 1, 0) is True  # F3 = high
    assert viewer.state.fidelity_level == "high"
    assert viewer.state.fidelity_applied is True
    assert viewer.state.pending_fidelity is None
    assert viewer.state.last_action == "fidelity:applied:high"


def test_failing_callback_rejects_fidelity(viewer_factory):
    viewer, _, _ = viewer_factory(on_fidelity_change=lambda _level: None)
    vis = FakeVis()
    viewer.install(vis)
    vis.keys[291](vis, 291, 1, 0)  # F2 = mid
    assert viewer.state.fidelity_level == "mid"
    assert viewer.state.fidelity_applied is False


def test_snapshot_is_json_serialisable_and_has_fixed_keys(viewer_factory):
    viewer, _, _ = viewer_factory()
    vis = FakeVis()
    viewer.install(vis)
    snap = viewer.snapshot()
    assert snap["station_count"] == 2
    assert snap["layers_drawn"] == len(viewer._geometry)
    assert set(snap) == {
        "layers", "station_index", "station_count", "playing", "view_preset",
        "fidelity_level", "pending_fidelity", "fidelity_applied", "last_action",
        "layers_drawn",
    }
    json.dumps(snap)  # must not carry Open3D objects


def test_render_interactive_degrades_when_window_cannot_be_created(
    sample_payloads, monkeypatch
):
    scene, coverage, trajectory = sample_payloads
    o3d = V._import_open3d()

    class NoWindow:
        def create_window(self, **_kwargs):
            return False

    monkeypatch.setattr(o3d.visualization, "VisualizerWithKeyCallback", NoWindow)
    result = V.render_interactive(
        scene_dataset=scene,
        coverage_payload=coverage,
        trajectory_payload=trajectory,
        marker_visibility=None,
    )
    assert result.status == "degraded"
    assert "could not create a window" in result.reason
    assert result.interaction is None
    assert "interaction" not in result.to_dict()


def test_render_interactive_degrades_when_window_raises(sample_payloads, monkeypatch):
    scene, coverage, trajectory = sample_payloads
    o3d = V._import_open3d()

    class BrokenWindow:
        def create_window(self, **_kwargs):
            raise RuntimeError("no display")

    monkeypatch.setattr(o3d.visualization, "VisualizerWithKeyCallback", BrokenWindow)
    result = V.render_interactive(
        scene_dataset=scene,
        coverage_payload=coverage,
        trajectory_payload=trajectory,
        marker_visibility=None,
    )
    assert result.status == "degraded"
    assert "no display" in result.reason


def test_visualization_result_carries_interaction_snapshot(viewer_factory):
    viewer, _, _ = viewer_factory()
    result = V.VisualizationResult(
        status="rendered", interaction=viewer.snapshot(), layers={"workpiece": 1}
    )
    payload = result.to_dict()
    assert payload["interaction"]["station_count"] == 2
    assert payload["layers"] == {"workpiece": 1}
