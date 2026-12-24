# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T41 — the configured workpiece mesh actually reaches the planner.

Three defects this file pins, all found by running a real planning pass with
``configs/demo_part.stl``:

1. ``--part`` was wired into the Studio 3D view only. ``run --part x.stl
   --headless`` accepted the flag, ignored it, and reported the reference
   ``workpiece_box`` -- the operator's own part never entered the pipeline and
   nothing in the output said so.
2. ``cell.scene.workpiece_mesh_path`` is listed as a run input by
   ``docs/design/02-接口契约与配置规范.md`` but ``build_scenario`` always built
   the stand-in box, so a ``--set`` of that field was recorded as applied and
   then silently discarded (``LoadedConfig.workpiece_mesh_path`` had no caller).
3. ``CoverageReport.per_target_coverage.append(...)`` does nothing: pybind11
   list properties hand out a copy, so the per-target column was empty in every
   report while ``summary.md`` kept asking for it.

Run from the repository root:
    python -m pytest tests/test_t41_workpiece_mesh_path.py -v
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

import inspect_core as core

from inspect_studio import cli
from inspect_studio.config import ConfigError, load_config
from inspect_studio.scenario import _face_normals, _workpiece_mesh, build_targets

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
DEMO_PART = CONFIGS / "demo_part.stl"
DEMO_SPEC = CONFIGS / "demo_part_targets.json"


def _args(**overrides: object) -> argparse.Namespace:
    base = {"part": None, "studio": False, "headless": True, "overrides": []}
    base.update(overrides)
    return argparse.Namespace(**base)


def _config(**kwargs: object):
    return load_config(CONFIGS, **kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------- routing
def test_headless_part_becomes_a_workpiece_override() -> None:
    args = _args(part=str(DEMO_PART))
    cli._apply_part_as_workpiece(args)
    joined = " ".join(args.overrides)
    assert "cell.scene.workpiece_mesh_path=" in joined
    assert "cell.scene.workpiece_format=STL" in joined
    # Absolute on purpose: the config resolver joins relative paths onto the
    # config directory, which is not the caller's working directory. The
    # override is rendered with forward slashes so a backslash never reaches the
    # `--set` parser as an escape.
    assert DEMO_PART.as_posix() in joined


def test_part_still_only_sets_the_studio_view_in_a_studio_session() -> None:
    args = _args(part=str(DEMO_PART), studio=True, headless=False)
    cli._apply_part_as_workpiece(args)
    assert list(args.overrides) == []


def test_studio_plan_on_start_routes_imported_part_to_the_planner() -> None:
    """``--studio --plan-on-start`` plans the imported part, not the stand-in box."""
    args = _args(
        part=str(DEMO_PART), studio=True, headless=False, plan_on_start=True
    )
    cli._apply_part_as_workpiece(args)
    joined = " ".join(args.overrides)
    assert "cell.scene.workpiece_mesh_path=" in joined
    assert DEMO_PART.as_posix() in joined


def test_a_missing_part_file_is_reported_before_anything_is_planned(
    tmp_path: Path,
) -> None:
    args = _args(part=str(tmp_path / "nothing.stl"))
    with pytest.raises(cli.CliError) as excinfo:
        cli._apply_part_as_workpiece(args)
    assert excinfo.value.code == "FILE_MISSING"


def test_an_unsupported_part_extension_is_refused(tmp_path: Path) -> None:
    thing = tmp_path / "part.xyz"
    thing.write_text("not a mesh", encoding="utf-8")
    args = _args(part=str(thing))
    with pytest.raises(cli.CliError) as excinfo:
        cli._apply_part_as_workpiece(args)
    assert excinfo.value.code == "CONFIG_INVALID"


# ----------------------------------------------------------------- mesh loading
def test_face_normals_give_the_exact_top_normal_on_a_triangle_soup() -> None:
    """STL carries no vertex normals; the kernel interpolates whatever we pass."""

    vertices = [
        [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0],
        [-1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, -1.0], [1.0, -1.0, -1.0],
    ]
    triangles = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]]
    normals = _face_normals(vertices, triangles)
    assert len(normals) == len(vertices)
    assert normals[0] == pytest.approx([0.0, 0.0, 1.0])
    assert normals[2] == pytest.approx([0.0, 0.0, 1.0])
    assert normals[4] == pytest.approx([0.0, 0.0, -1.0])


def test_a_configured_mesh_replaces_the_reference_box() -> None:
    config = _config(overrides=(f"cell.scene.workpiece_mesh_path={DEMO_PART}",))
    mesh, dataset = _workpiece_mesh(config, config.workpiece_dimensions_mm())
    # The stand-in is 12 triangles / 24 vertices; the demo part is a real mesh.
    assert mesh.id == "demo_part"
    assert len(mesh.triangles) == 2748
    assert len(mesh.vertices) == 4702
    # STL has no normals in the file, and an empty normal array degrades every
    # incidence/occlusion verdict, so they must be synthesised 1:1.
    assert len(mesh.normals) == len(mesh.vertices)
    assert dataset["source_path"].endswith("demo_part.stl")


def test_no_configured_mesh_still_builds_the_reference_box() -> None:
    config = _config()
    mesh, dataset = _workpiece_mesh(config, config.workpiece_dimensions_mm())
    assert mesh.id == "workpiece_box"
    assert len(mesh.triangles) == 12
    assert "source_path" not in dataset


def test_a_mesh_without_a_target_spec_is_refused_not_planned_against_the_box() -> None:
    config = _config(overrides=(f"cell.scene.workpiece_mesh_path={DEMO_PART}",))
    with pytest.raises(ConfigError) as excinfo:
        build_targets(config, None)
    assert excinfo.value.field == "cell.scene.workpiece_mesh_path"
    assert "--target-spec" in str(excinfo.value)


# --------------------------------------------------------- pybind list property
def test_per_target_coverage_cannot_be_appended_in_place() -> None:
    """The trap this round fixed; guards the workaround, not the library.

    ``report.per_target_coverage.append`` writes into a copy. Any future edit
    that goes back to append-in-place fails here instead of shipping another
    permanently empty column.
    """

    report = core.CoverageReport()
    report.per_target_coverage = [0.5]
    report.per_target_coverage.append(0.9)
    assert list(report.per_target_coverage) == [0.5]
    report.per_target_coverage = [0.5, 0.9]
    assert list(report.per_target_coverage) == [0.5, 0.9]


# ------------------------------------------------------------------- end to end
def test_the_report_names_the_mesh_that_was_actually_measured(tmp_path: Path) -> None:
    out = tmp_path / "plan"
    completed = subprocess.run(
        [
            sys.executable, "-m", "inspect_studio", "run",
            "--headless",
            "--part", str(DEMO_PART),
            "--target-spec", str(DEMO_SPEC),
            "--target-coverage", "0.5",
            "--out", str(out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert completed.returncode in (0, 3), completed.stderr[-2000:]
    report = json.loads((out / "report.json").read_text(encoding="utf-8-sig"))
    assert report["scene"]["workpiece"]["id"] == "demo_part"
    assert report["scene"]["workpiece"]["triangle_count"] == 2748
    assert report["scene"]["targets"]["point_count"] == 22
    # The per-target column used to be empty because of the pybind copy.
    per_target = report["coverage"]["per_target_coverage"]
    assert len(per_target) == 1
    assert per_target[0] == pytest.approx(report["coverage"]["global_coverage"])
    # The replay scores interpolated poses, so its coverage can exceed the value
    # proven at the stations. The report says so instead of printing two numbers.
    replay = report["simulation"]["coverage"]
    proven = report["coverage"]["global_coverage"]
    warnings = " ".join(report["simulation"].get("warnings", []))
    if replay > proven:
        assert "simulation_coverage_uses_interpolated_poses" in warnings
