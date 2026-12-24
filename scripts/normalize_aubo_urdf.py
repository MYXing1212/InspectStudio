"""Normalises the vendored AUBO URDF resources for InspectStudio.

The upstream ``AuboRobot/aubo_description`` repository (BSD licensed) ships
each robot as ``urdf/aubo_<model>.urdf`` with ``package://aubo_description/...``
mesh URLs, visual meshes as Collada (``.DAE``) and collision meshes as
``.STL``.  Three conventions do not fit this workspace:

* ``package://`` URLs only resolve inside a catkin install space.  The
  resources live under ``resources/URDF/<model>/`` with a sibling ``meshes``
  directory, so every mesh reference is rewritten to a path relative to the
  URDF file.
* Open3D cannot read Collada.  :mod:`scripts.convert_aubo_visual` extracts the
  detailed visual geometry (including per-vertex normals and the orange/grey
  AUBO material colours) into ``visual/linkN.ply`` files; ``<visual>`` points
  at those PLY files instead of the low-poly collision STL shells.  Collision
  geometry keeps its ``collision/*.STL`` references.
* Upstream meshes are authored in metres while the Studio scene works in
  millimetres, so every mesh carries ``scale="1000 1000 1000"``.

Run from the repository root::

    python scripts/normalize_aubo_urdf.py
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Optional

try:  # executed as a script from ``scripts/``
    from convert_aubo_visual import convert_dae
except Exception:  # pragma: no cover - imported as a package/module
    convert_dae = None  # type: ignore[assignment]

_PACKAGE_PREFIX = "package://aubo_description/"
_VISUAL_BLOCK = re.compile(r"<visual>.*?</visual>", re.S)
_COLLISION_BLOCK = re.compile(r"<collision>.*?</collision>", re.S)
_MESH_IN_BLOCK = re.compile(r'<mesh\s+filename="(?P<filename>[^"]+)"[^>]*/>')


def _relative_mesh_path(filename: str) -> str:
    raw = str(filename).replace("\\", "/").strip()
    if raw.startswith(_PACKAGE_PREFIX):
        raw = raw[len(_PACKAGE_PREFIX) :]
    return raw


def _model_of(raw: str, urdf: Path) -> str:
    parts = raw.split("/")
    if len(parts) >= 3 and parts[0] == "meshes":
        return parts[1]
    return urdf.stem


def _visual_target(raw: str, urdf: Path) -> str:
    """Resolves one ``<visual>`` mesh reference to a readable PLY/STL file."""
    model = _model_of(raw, urdf)
    candidate = (urdf.parent / raw).resolve()
    if raw.lower().endswith(".dae"):
        ply = candidate.with_suffix(".ply")
        if not ply.is_file() and candidate.is_file() and convert_dae is not None:
            try:
                convert_dae(candidate)
            except Exception:  # pragma: no cover - conversion diagnostics
                pass
        if ply.is_file():
            return f"meshes/{model}/visual/{ply.stem}.ply"
    if "/collision/" in raw.lower() and raw.lower().endswith(".stl"):
        # Older normalised files pointed visual at the collision STL; prefer
        # the converted coloured PLY when it exists beside it.
        ply = (
            urdf.parent
            / raw.replace("/collision/", "/visual/").replace("/Collision/", "/visual/")
        ).with_suffix(".ply")
        if ply.is_file():
            return f"meshes/{model}/visual/{ply.stem}.ply"
    return raw


def _fix_visual(block: re.Match[str], urdf: Path) -> str:
    def replace(match: re.Match[str]) -> str:
        raw = _relative_mesh_path(match.group("filename"))
        target = _visual_target(raw, urdf)
        return f'<mesh filename="{target}" scale="1000 1000 1000" />'

    return _MESH_IN_BLOCK.sub(replace, block.group(0))


def _fix_collision(block: re.Match[str], urdf: Path) -> str:
    def replace(match: re.Match[str]) -> str:
        raw = _relative_mesh_path(match.group("filename"))
        return f'<mesh filename="{raw}" scale="1000 1000 1000" />'

    return _MESH_IN_BLOCK.sub(replace, block.group(0))


def normalise_urdf(path: Path) -> bool:
    text = path.read_text(encoding="utf-8-sig")
    updated = _VISUAL_BLOCK.sub(lambda match: _fix_visual(match, path), text)
    updated = _COLLISION_BLOCK.sub(
        lambda match: _fix_collision(match, path), updated
    )
    if updated == text:
        return False
    path.write_text(updated, encoding="utf-8")
    return True


def _update_manifest(root_path: Path) -> None:
    manifest = root_path / "manifest.json"
    if not manifest.is_file():
        return
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    for model in data.get("models", []):
        files = list(model.get("files") or [])
        model_id = str(model.get("id") or "")
        if not model_id:
            continue
        visual_dir = root_path / model_id / "meshes" / model_id / "visual"
        for ply in sorted(visual_dir.glob("link*.ply")):
            relative = str(ply.relative_to(root_path)).replace("\\", "/")
            if relative not in files:
                files.append(relative)
        model["files"] = files
    data["mesh_normalisation"] = {
        "script": "scripts/normalize_aubo_urdf.py",
        "visual": (
            "converted Collada -> visual/linkN.ply with vertex normals/colours, "
            "path relative to URDF, scale=1000 (m -> mm)"
        ),
        "visual_converter": "scripts/convert_aubo_visual.py",
        "collision": "path relative to URDF, scale=1000 (m -> mm)",
    }
    manifest.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main(argv: Optional[list[str]] = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default=str(root / "resources" / "URDF"),
        help="directory holding <model>/<model>.urdf",
    )
    args = parser.parse_args(argv)
    root_path = Path(args.root)
    changed: list[str] = []
    for urdf in sorted(root_path.glob("*/*.urdf")):
        if normalise_urdf(urdf):
            changed.append(str(urdf.relative_to(root_path)).replace("\\", "/"))
    _update_manifest(root_path)
    print(f"normalised {len(changed)} URDF files under {root_path}")
    for name in changed:
        print("  " + name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
