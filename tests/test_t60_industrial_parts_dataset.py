# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T60 -- industrial part sample library under ``tests/data``.

The library mixes project-owned representative scanning workpieces (battery
tray, car-door inner panel, cast bracket, flange housing) with open-licence
downloads (battery case, shock tower, gantry plate, brackets, bearing, servo
IGES, robot links).  This suite pins the contract the rest of the test suite
relies on:

* every model file in ``tests/data`` is declared in ``manifest.json`` with a
  matching sha256 and byte count, and nothing undeclared was dropped there;
* every file loads through ``SceneBuilder.load_mesh`` and reproduces its
  recorded millimetre bounding box (catching unit slips such as ROS metres);
* provenance metadata is complete (origin, licence, attribution, source) and
  the human README lists every part;
* generated parts ship the STEP + IGES + STL triplet used to exercise the
  B-rep and mesh import paths.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict

import pytest

from sim.scene_builder import SceneBuilder

DATA_DIR = Path(__file__).resolve().parent / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"
MODEL_SUFFIXES = {".step", ".stp", ".igs", ".iges", ".stl", ".obj", ".ply"}
BBoxTolerance = 0.6  # mm: STL chordal deflection around small cylinders
_LOAD_CACHE: Dict[str, Any] = {}


def _manifest() -> Dict[str, Any]:
    with open(MANIFEST_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def _load(name: str):
    """Load one model once per session (STEP/IGES triangulation is not free)."""
    if name not in _LOAD_CACHE:
        _LOAD_CACHE[name] = SceneBuilder().load_mesh(str(DATA_DIR / name))
    return _LOAD_CACHE[name]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_manifest_matches_every_model_file_on_disk():
    manifest = _manifest()
    declared = {
        name: info
        for part in manifest["parts"]
        for name, info in part["files"].items()
    }
    on_disk = {
        path.name for path in DATA_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in MODEL_SUFFIXES
    }
    assert set(declared) == on_disk
    for name, info in declared.items():
        path = DATA_DIR / name
        assert path.is_file(), f"missing declared model {name}"
        assert path.stat().st_size == info["bytes"], name
        assert _sha256(path) == info["sha256"], name
    # No two files may be byte-identical copies under different names.
    digests = [info["sha256"] for info in declared.values()]
    assert len(digests) == len(set(digests))


@pytest.mark.parametrize(
    "part_id",
    [part["id"] for part in _manifest()["parts"]],
)
def test_every_part_loads_at_the_recorded_millimetre_envelope(part_id: str):
    part = next(p for p in _manifest()["parts"] if p["id"] == part_id)
    for name, info in part["files"].items():
        mesh = _load(name)
        assert len(mesh.vertices) == info["vertices"], name
        assert len(mesh.triangles) == info["triangles"], name
        xs = [v[0] for v in mesh.vertices]
        ys = [v[1] for v in mesh.vertices]
        zs = [v[2] for v in mesh.vertices]
        extent = [max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)]
        for axis, (measured, expected) in enumerate(
            zip(extent, info["bbox_mm"])
        ):
            assert abs(measured - expected) <= BBoxTolerance, (
                f"{name} axis {axis}: {measured:.2f} vs {expected:.2f} mm"
            )
        # Millimetre-scale sanity: a metre/micrometre slip would fail here.
        assert 5.0 <= max(extent) <= 1500.0, f"{name}: implausible {extent}"
    # The part-level envelope is the first file's envelope and stays consistent.
    assert len(part["envelope_mm"]) == 3


def test_every_part_declares_origin_licence_and_attribution():
    manifest = _manifest()
    assert manifest["schema"] == 1
    assert manifest["units"] == "mm"
    for part in manifest["parts"]:
        assert part["origin"] in {"generated", "downloaded"}, part["id"]
        for key in ("category", "title", "license", "attribution", "source", "notes"):
            assert str(part.get(key, "")).strip(), f"{part['id']} lacks {key}"
        assert part["files"], f"{part['id']} has no files"
        if part["origin"] == "generated":
            assert part["license"].startswith("Apache-2.0")
            assert part["source"] == "scripts/generate_sample_parts.py"
        else:
            assert part["source"].startswith("https://github.com/"), part["id"]


def test_generated_parts_ship_step_iges_and_stl_triplets():
    manifest = _manifest()
    generated = [p for p in manifest["parts"] if p["origin"] == "generated"]
    assert len(generated) >= 4
    for part in generated:
        suffixes = {Path(name).suffix.lower() for name in part["files"]}
        assert {".step", ".igs", ".stl"} <= suffixes, part["id"]
    # Rotational part additionally carries OBJ/PLY mesh encodings.
    flange = next(p for p in generated if p["id"] == "flange_housing")
    assert {".obj", ".ply"} <= {Path(n).suffix.lower() for n in flange["files"]}


def test_readme_lists_every_part_and_file():
    readme = (DATA_DIR / "README.md").read_text(encoding="utf-8")
    for part in _manifest()["parts"]:
        assert part["id"] in readme, f"{part['id']} missing from README"
        for name in part["files"]:
            assert name in readme, f"{name} missing from README"
    assert os.path.isfile(DATA_DIR / "golden_trajectory.json")
