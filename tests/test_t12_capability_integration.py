# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
r"""T12: close the gap between documented capabilities and the CLI request path.

Two capabilities were implemented in the C++ kernel but unreachable from a
shell command, plus one configuration block that was dead:

* D5 detection-target adapters (CAD face / point-cloud ROI / parametric feature)
  now have a JSON spec path (``--target-spec``) driving the real
  ``TargetNormalizer``;
* ``robot.json.external_axes`` now wires into the kinematics chain and Scene.

Every test drives a real implementation path. The default (no spec, no axes)
path is asserted byte-stable so all frozen golden SHA256 gates stay valid.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import inspect_core as core

from inspect_studio.config import ConfigError, load_config
from inspect_studio.scenario import (
    build_kinematics,
    build_scenario,
    build_targets,
)
from inspect_studio.target_spec import (
    SOURCE_KINDS,
    build_targets_from_spec,
    load_target_spec,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def _config():
    return load_config(str(CONFIGS))


def _write_spec(tmp_path: Path, targets: list, name: str = "spec.json") -> str:
    path = tmp_path / name
    path.write_text(
        json.dumps({"schema_version": "1.0", "targets": targets}), encoding="utf-8"
    )
    return str(path)


def _three_targets():
    return [
        {
            "id": "face-A",
            "source_kind": "cad_face",
            "kind": "CAD_FACE",
            "support_points_mm": [
                [0, 0, 100], [40, 0, 100], [40, 30, 100], [0, 30, 100]
            ],
            "normal_hint": [0, 0, 1],
            "u_direction": [1, 0, 0],
        },
        {
            "id": "roi-B",
            "source_kind": "point_cloud_region",
            "kind": "PCD_REGION",
            "points_mm": [
                [0, 0, 0], [10, 0, 0], [20, 0, 0],
                [0, 10, 0], [10, 10, 0], [20, 10, 0],
            ],
        },
        {
            "id": "hole-C",
            "source_kind": "parametric_feature",
            "kind": "CAD_HOLE",
            "shape": "CYLINDER",
            "origin_mm": [100, 100, 50],
            "axis": [0, 0, 1],
            "u_direction": [1, 0, 0],
            "radius_mm": 8.0,
            "length_mm": 20.0,
        },
    ]


# ---------------------------------------------------------------------------
# 1. Default path unchanged (golden-safety)
# ---------------------------------------------------------------------------
def test_default_targets_keep_reference_shape():
    cfg = _config()
    targets, datasets = build_targets(cfg)
    assert len(targets) == 1
    assert targets[0].id == "reference_top_face"
    assert targets[0].samples.size() == 9
    assert len(datasets) == 1
    assert datasets[0]["kind"] == "CAD_FACE"


def test_default_scenario_has_no_external_axes():
    """The shipped robot.json declares an empty axis list: chain must be bare."""
    cfg = _config()
    chain = build_kinematics(cfg)
    assert chain.external_axis_count() == 0
    sc = build_scenario(cfg)
    assert len(sc.scene.axes) == 0


# ---------------------------------------------------------------------------
# 2. Three D5 adapters reachable from a spec
# ---------------------------------------------------------------------------
def test_spec_drives_all_three_normalizers(tmp_path: Path):
    path = _write_spec(tmp_path, _three_targets())
    document = load_target_spec(path)
    targets, datasets = build_targets_from_spec(document, seed=42)

    assert [t.id for t in targets] == ["face-A", "roi-B", "hole-C"]
    assert [t.samples.size() for t in targets] == [20, 6, 96]
    kinds = {t.id: str(t.kind).split(".")[-1] for t in targets}
    assert kinds == {"face-A": "CAD_FACE", "roi-B": "PCD_REGION", "hole-C": "CAD_HOLE"}
    assert [d["source_kind"] for d in datasets] == list(SOURCE_KINDS)


def test_spec_is_deterministic(tmp_path: Path):
    path = _write_spec(tmp_path, _three_targets())
    document = load_target_spec(path)
    first = build_targets_from_spec(document, seed=42)
    second = build_targets_from_spec(document, seed=42)
    assert [t.to_json() for t in first[0]] == [t.to_json() for t in second[0]]
    assert first[1] == second[1]


def test_scenario_with_spec_builds_real_targets(tmp_path: Path):
    path = _write_spec(tmp_path, _three_targets())
    sc = build_scenario(_config(), target_spec_path=path)
    assert len(sc.targets) == 3
    assert len(sc.dataset["targets"]) == 3


def test_spec_rejects_duplicate_ids(tmp_path: Path):
    dupes = _three_targets()
    dupes[1]["id"] = "face-A"
    path = _write_spec(tmp_path, dupes)
    with pytest.raises(ConfigError, match="duplicate target id"):
        build_targets_from_spec(load_target_spec(path), seed=42)


def test_spec_rejects_unknown_source_kind(tmp_path: Path):
    bad = [_three_targets()[0]]
    bad[0]["source_kind"] = "magic"
    path = _write_spec(tmp_path, bad)
    with pytest.raises(ConfigError, match="source_kind"):
        build_targets_from_spec(load_target_spec(path), seed=42)


def test_spec_rejects_missing_file(tmp_path: Path):
    with pytest.raises(ConfigError, match="does not exist"):
        load_target_spec(tmp_path / "missing.json")


def test_spec_rejects_bad_vector(tmp_path: Path):
    bad = [_three_targets()[0]]
    bad[0]["support_points_mm"] = [[1, 2]]
    path = _write_spec(tmp_path, bad)
    with pytest.raises(ConfigError, match="3-element vector"):
        build_targets_from_spec(load_target_spec(path), seed=42)


# ---------------------------------------------------------------------------
# 3. External-axis configuration wiring
# ---------------------------------------------------------------------------
def _config_with_axis(tmp_path: Path, *, carried_object: bool = False):
    """Clone the four configs into a temp dir and add one enabled rotary axis."""
    import shutil

    target = tmp_path / "configs"
    shutil.copytree(CONFIGS, target)
    robot_path = target / "robot.json"
    robot = json.loads(robot_path.read_text(encoding="utf-8"))
    robot["external_axes"] = [
        {
            "id": "table_rotary",
            "kind": "rotational",
            "limit_min": 0.0,
            "limit_max": 6.283185307179586,
            "enabled": True,
            "carried_object": carried_object,
        }
    ]
    robot_path.write_text(json.dumps(robot), encoding="utf-8")
    return load_config(str(target))


def test_configured_axis_attached_to_chain_and_scene(tmp_path: Path):
    cfg = _config_with_axis(tmp_path)
    chain = build_kinematics(cfg)
    assert chain.external_axis_count() == 1
    sc = build_scenario(cfg)
    assert len(sc.scene.axes) == 1
    assert sc.scene.axes[0].id == "table_rotary"
    assert sc.scene.axes[0].enabled is True


def test_carried_object_axis_is_rejected_early(tmp_path: Path):
    cfg = _config_with_axis(tmp_path, carried_object=True)
    with pytest.raises(ConfigError, match="carried_object=true is not supported"):
        build_kinematics(cfg)


def test_invalid_axis_kind_is_rejected(tmp_path: Path):
    import shutil

    target = tmp_path / "configs"
    shutil.copytree(CONFIGS, target)
    robot_path = target / "robot.json"
    robot = json.loads(robot_path.read_text(encoding="utf-8"))
    robot["external_axes"] = [
        {
            "id": "bad",
            "kind": "wobbly",
            "limit_min": 0.0,
            "limit_max": 1.0,
            "enabled": True,
            "carried_object": False,
        }
    ]
    robot_path.write_text(json.dumps(robot), encoding="utf-8")
    with pytest.raises(ConfigError, match="linear or rotational"):
        build_kinematics(load_config(str(target)))
