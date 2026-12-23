"""Normalises the vendored AUBO URDF resources for InspectStudio.

The upstream ``AuboRobot/aubo_description`` repository (BSD licensed) ships
each robot as ``urdf/aubo_<model>.urdf`` with ``package://aubo_description/...``
mesh URLs, visual meshes as Collada (``.DAE``) and collision meshes as
``.STL``.  Two upstream conventions do not fit this workspace:

* ``package://`` URLs only resolve inside a catkin install space.  The
  resources live under ``resources/URDF/<model>/`` with a sibling ``meshes``
  directory, so every mesh reference is rewritten to a path relative to the
  URDF file.
* Open3D cannot read Collada, and upstream meshes are authored in metres
  while the Studio scene works in millimetres.  The visual geometry therefore
  reuses the binary collision ``.STL`` (visually the same link shell) with an
  explicit ``scale="1000 1000 1000"``; collision geometry gets the same scale
  so any consumer of ``<collision>`` stays consistent.

Run from the repository root::

    python scripts/normalize_aubo_urdf.py
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

_MESH_TAG = re.compile(
    r'<mesh\s+filename="package://aubo_description/(meshes/(?P<model>[^/"]+)/'
    r'(?P<kind>visual|collision)/(?P<file>[^"/]+))"\s*/>'
)


def _replace(match: re.Match[str]) -> str:
    model = match.group("model")
    kind = match.group("kind")
    filename = match.group("file")
    stem = Path(filename).stem
    # Visual DAE -> collision STL (same link shell, readable by Open3D).
    # Both kinds are in metres upstream, hence the explicit mm scale.
    target = f"meshes/{model}/collision/{stem}.STL"
    if kind == "collision":
        # Keep the upstream file name when it already is an STL.
        target = f"meshes/{model}/{kind}/{filename}"
    return f'<mesh filename="{target}" scale="1000 1000 1000" />'


def normalise_urdf(path: Path) -> bool:
    text = path.read_text(encoding="utf-8-sig")
    updated = _MESH_TAG.sub(_replace, text)
    if updated == text:
        return False
    path.write_text(updated, encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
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
    manifest = root_path / "manifest.json"
    if manifest.is_file():
        data = json.loads(manifest.read_text(encoding="utf-8-sig"))
        data["mesh_normalisation"] = {
            "script": "scripts/normalize_aubo_urdf.py",
            "visual": "collision STL, path relative to URDF, scale=1000 (m -> mm)",
            "collision": "path relative to URDF, scale=1000 (m -> mm)",
        }
        manifest.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(f"normalised {len(changed)} URDF files under {root_path}")
    for name in changed:
        print("  " + name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
