# SPDX-License-Identifier: Apache-2.0
"""The part imported in the Studio is the part F5 plans.

Before this change the Studio only *displayed* an imported part: F5 planned the
configured stand-in box and its 3x3 reference targets, while the scan overlay
on screen was computed on the imported part.  These tests pin the routing:
file + import translation + workpiece pose reach the planner, a default target
spec is generated from the very mesh that is planned, and moving or replacing
the part marks the plan stale.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inspect_studio import cli, target_spec  # noqa: E402
from sim import studio_gui, studio_state  # noqa: E402

PART = ROOT / "tests" / "data" / "flange_housing.stl"


def _box(z0: float = 0.0, z1: float = 10.0, inward: bool = False):
    vertices = [
        [0, 0, z0], [10, 0, z0], [10, 10, z0], [0, 10, z0],
        [0, 0, z1], [10, 0, z1], [10, 10, z1], [0, 10, z1],
    ]
    faces = [
        [0, 2, 1], [0, 3, 2],  # bottom (outward -Z)
        [4, 5, 6], [4, 6, 7],  # top (outward +Z)
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ]
    if inward:
        faces = [[a, c, b] for a, b, c in faces]
    return vertices, faces


@pytest.mark.parametrize("inward", [False, True])
def test_auto_targets_on_a_closed_part_use_only_its_top(inward):
    vertices, faces = _box(inward=inward)
    document = target_spec.auto_target_spec_from_mesh(
        vertices, faces, coverage_threshold=0.8, max_points=12
    )
    target = document["targets"][0]
    points = np.asarray(target["points_mm"])
    assert len(points) == 12
    # Every sample is on the top face with the outward normal, whatever the
    # file's winding: the bottom is a closed part's underside.
    assert np.allclose(points[:, 2], 10.0)
    assert np.allclose(target["normals"], [[0.0, 0.0, 1.0]] * 12)
    assert target["tolerance"]["coverage_threshold"] == 0.8
    built, datasets = target_spec.build_targets_from_spec(document, 42)
    assert len(built) == 1 and len(datasets[0]["point_ids"]) == 12


def test_auto_targets_orient_an_open_sheet_upward():
    vertices = [[0, 0, 5], [10, 0, 5], [10, 10, 5], [0, 10, 5]]
    faces = [[0, 2, 1], [0, 3, 2]]  # wound downward
    document = target_spec.auto_target_spec_from_mesh(
        vertices, faces, coverage_threshold=1.0, max_points=6
    )
    assert np.allclose(document["targets"][0]["normals"], [[0.0, 0.0, 1.0]] * 6)


def test_auto_targets_refuse_a_part_without_an_upward_face():
    vertices = [[0, 0, 0], [10, 0, 0], [0, 0, 10]]  # one vertical facet
    with pytest.raises(Exception, match="upward-facing"):
        target_spec.auto_target_spec_from_mesh(
            vertices, [[0, 1, 2]], coverage_threshold=1.0
        )


def _studio_args(tmp_path, *extra):
    return cli.build_parser().parse_args(
        ["run", "--studio", "--out", str(tmp_path / "out"), *extra]
    )


def test_studio_replan_routes_the_imported_part(monkeypatch, tmp_path):
    captured = {}

    def fake_replan(args, level):
        captured["overrides"] = list(args.overrides)
        captured["target_spec"] = args.target_spec
        return {"fidelity_level": level}

    monkeypatch.setattr(cli, "_replan_payload", fake_replan)
    args = _studio_args(tmp_path, "--set", "cell.scene.workpiece_translation_mm=[1,2,3]")
    result = cli._studio_replan(
        args,
        {
            "fidelity": "mid",
            "target_coverage": 0.7,
            "part_plan": {"path": str(PART), "translation": [320.0, -130.0, 36.0],
                          "pose": np.eye(4).tolist()},
        },
    )
    overrides = captured["overrides"]
    assert f"cell.scene.workpiece_mesh_path={PART.as_posix()}" in overrides
    assert "cell.scene.workpiece_format=STL" in overrides
    assert "cell.scene.workpiece_translation_mm=[320.0, -130.0, 36.0]" in overrides
    # The launch translation is superseded, not stacked or conflicting.
    assert "cell.scene.workpiece_translation_mm=[1,2,3]" not in overrides
    spec = target_spec.load_target_spec(captured["target_spec"])
    points = np.asarray(spec["targets"][0]["points_mm"])
    assert spec["targets"][0]["tolerance"]["coverage_threshold"] == 0.7
    assert points[:, 0].min() > 200.0, "targets sit on the translated part"
    plan = result["studio_part_plan"]
    assert plan["auto_targets"] is True and plan["posed"] is False


def test_studio_replan_bakes_the_workpiece_pose(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(
        cli, "_replan_payload",
        lambda args, level: captured.update(overrides=list(args.overrides),
                                            spec=args.target_spec) or {},
    )
    pose = np.eye(4)
    pose[:3, 3] = [0.0, 0.0, 50.0]
    result = cli._studio_replan(
        _studio_args(tmp_path),
        {"fidelity": "mid", "target_coverage": 1.0,
         "part_plan": {"path": str(PART), "translation": [0.0, 0.0, 0.0],
                       "pose": pose.tolist()}},
    )
    plan = result["studio_part_plan"]
    assert plan["posed"] is True
    posed = Path(plan["mesh_path"])
    assert posed.is_file() and posed.suffix == ".stl"
    assert f"cell.scene.workpiece_mesh_path={posed.resolve().as_posix()}" in captured["overrides"]
    from sim.scene_builder import SceneBuilder

    original = np.asarray(SceneBuilder().load_mesh(str(PART)).vertices)
    moved = np.asarray(SceneBuilder().load_mesh(str(posed)).vertices)
    assert moved[:, 2].min() == pytest.approx(original[:, 2].min() + 50.0, abs=1e-3)


def test_studio_replan_keeps_an_explicit_target_spec(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(
        cli, "_replan_payload",
        lambda args, level: captured.update(spec=args.target_spec) or {},
    )
    spec = ROOT / "configs" / "demo_part_targets.json"
    result = cli._studio_replan(
        _studio_args(tmp_path, "--target-spec", str(spec)),
        {"fidelity": "mid", "part_plan": {"path": str(PART), "translation": [0, 0, 0]}},
    )
    assert captured["spec"] == str(spec)
    assert result["studio_part_plan"]["auto_targets"] is False


def test_moving_an_imported_part_marks_the_plan_dirty():
    from test_t17_studio_layout import _workspace

    ws = _workspace()
    ws.view_model = None
    ws.state.dirty_parameters = False
    ws._apply({"kind": "object_pose", "name": "tracker",
               "value": {"position_mm": [5.0, 0.0, 0.0]}})
    assert ws.state.dirty_parameters is False, "tracker pose is not planned"
    ws.state.part_path = "parts/bracket.stl"
    ws._apply({"kind": "object_pose", "name": "workpiece",
               "value": {"position_mm": [5.0, 0.0, 0.0]}})
    assert ws.state.dirty_parameters is True


def test_replan_snapshot_carries_the_part_placement():
    from test_t17_studio_layout import _workspace

    ws = _workspace()
    assert ws._replan_snapshot()["part_plan"] is None
    ws.state.part_path = "parts/bracket.stl"
    ws._imported_mesh = object()
    ws._part_translation = (320.0, -130.0, 36.0)
    ws._object_transform = lambda name: np.eye(4)
    plan = ws._replan_snapshot()["part_plan"]
    assert plan["path"] == "parts/bracket.stl"
    assert plan["translation"] == [320.0, -130.0, 36.0]
    assert np.allclose(plan["pose"], np.eye(4))
    assert "part_plan" in studio_gui._PLAN_INPUT_KEYS
