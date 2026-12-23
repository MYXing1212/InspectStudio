"""Generate InspectStudio's self-authored turntable / linear-axis models.

The downloaded open-licence models in ``resources/models`` come from external
projects; these three industrial-style fixtures are original assets released
under Apache-2.0 so the repository still has realistic inspection hardware even
without network access:

* ``inspection_turntable_320mm.stl`` - Ø320 mm motorised indexing table, top
  exactly at z = 36 mm (the workcell's workpiece baseline).
* ``inspection_turntable_220mm.stl`` - compact Ø220 mm inspection turntable.
* ``linear_axis_rail_600mm.stl`` - 600 mm linear guide rail with a moving
  carriage (the carriage travel centre sits at x = 0, z = 34..50 mm).

Run::

    PYTHONPATH= .venv/Scripts/python.exe scripts/generate_resource_models.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]


def _mesh_arrays(mesh: o3d.geometry.TriangleMesh) -> Tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
    triangles = np.asarray(mesh.triangles, dtype=np.int64).reshape(-1, 3)
    return vertices, triangles


def _cylinder(radius: float, height: float, z0: float, segments: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    mesh = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=height, resolution=segments)
    mesh.translate(np.array([0.0, 0.0, z0 + height * 0.5], dtype=float))
    return _mesh_arrays(mesh)


def _box(
    size: Sequence[float], centre: Sequence[float]
) -> Tuple[np.ndarray, np.ndarray]:
    width, depth, height = (float(value) for value in size)
    mesh = o3d.geometry.TriangleMesh.create_box(width=width, height=depth, depth=height)
    # Open3D boxes are corner anchored; translate to the requested centre.
    mesh.translate(np.array([-width * 0.5, -depth * 0.5, -height * 0.5], dtype=float))
    mesh.translate(np.array([float(value) for value in centre], dtype=float))
    return _mesh_arrays(mesh)


def _merge(parts: Iterable[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    vertices: List[np.ndarray] = []
    triangles: List[np.ndarray] = []
    offset = 0
    for verts, tris in parts:
        vertices.append(verts)
        triangles.append(tris + offset)
        offset += len(verts)
    return np.vstack(vertices), np.vstack(triangles)


def _bolt_circle(radius: float, z0: float, height: float, count: int, bolt_radius: float = 6.0) -> List[Tuple[np.ndarray, np.ndarray]]:
    parts = []
    for index in range(count):
        angle = 2.0 * math.pi * index / count
        verts, tris = _cylinder(bolt_radius, height, z0, 20)
        verts = verts + np.array([radius * math.cos(angle), radius * math.sin(angle), 0.0])
        parts.append((verts, tris))
    return parts


def _sector_box(
    radius_inner: float,
    radius_outer: float,
    width: float,
    z0: float,
    height: float,
    count: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Radial ribs/vanes around a hub, used as machined detail on housings."""
    parts = []
    length = radius_outer - radius_inner
    middle = 0.5 * (radius_inner + radius_outer)
    for index in range(count):
        angle = 2.0 * math.pi * index / count
        verts, tris = _box((length, width, height), (0.0, 0.0, 0.0))
        verts = verts + np.array([0.0, 0.0, z0 + height * 0.5])
        # Rotate the box (axis along X) to the radial direction.
        rot = np.array(
            [
                [math.cos(angle), -math.sin(angle), 0.0],
                [math.sin(angle), math.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        verts = verts @ rot.T
        verts = verts + np.array([middle * math.cos(angle), middle * math.sin(angle), 0.0])
        parts.append((verts, tris))
    return parts


def build_turntable(diameter_mm: float, height_mm: float, style: str = "indexing") -> Tuple[np.ndarray, np.ndarray]:
    radius = diameter_mm * 0.5
    # Proportions scale with the platter; the platter top is always height_mm.
    base_h = round(height_mm * 0.52, 1)
    hub_h = round(height_mm * 0.22, 1)
    plate_h = round(height_mm - base_h - hub_h, 1)
    base_r = radius * 0.88
    hub_r = radius * 0.62
    parts: List[Tuple[np.ndarray, np.ndarray]] = [
        _cylinder(base_r * 0.92, base_h * 0.22, 0.0, 72),
        _cylinder(base_r, base_h * 0.55, base_h * 0.22, 72),
        _cylinder(base_r * 0.96, base_h * 0.23, base_h * 0.77, 72),
        _cylinder(hub_r, hub_h, base_h, 72),
        # Platter with a small chamfer step; top face lands at height_mm.
        _cylinder(radius, plate_h * 0.55, base_h + hub_h, 96),
        _cylinder(radius * 0.97, plate_h * 0.45, height_mm - plate_h * 0.45, 96),
        # Machined ring groove read as a dark seam at grazing angles.
        _cylinder(radius * 0.86, 1.2, height_mm - 1.2, 96),
    ]
    parts += _bolt_circle(base_r * 0.90, base_h * 0.55, base_h * 0.28, 8, bolt_radius=max(3.0, radius * 0.025))
    parts += _sector_box(base_r * 0.78, base_r * 0.995, max(4.0, radius * 0.045), base_h * 0.30, base_h * 0.34, 12)
    # Side-mounted drive housing + cable box make the silhouette a motorised
    # inspection stage rather than a plain disc.
    motor_w = radius * 0.36
    motor_d = radius * 0.50
    motor_h = min(base_h * 1.45, height_mm * 0.55)
    parts.append(_box((motor_w, motor_d, motor_h), (base_r + motor_w * 0.35, 0.0, motor_h * 0.5)))
    parts.append(_box((motor_w * 0.55, motor_d * 0.62, motor_h * 0.62), (base_r + motor_w * 0.78, 0.0, motor_h * 0.31)))
    parts.append(_box((radius * 0.22, radius * 0.28, base_h * 0.55), (-base_r - radius * 0.05, 0.0, base_h * 0.28)))
    # Index mark on the platter edge (small raised tab inside the top band).
    tab = _box((radius * 0.10, radius * 0.05, plate_h * 0.6), (radius * 0.82, 0.0, height_mm - plate_h * 0.55))
    parts.append(tab)
    return _merge(parts)


def build_linear_rail(length_mm: float = 600.0) -> Tuple[np.ndarray, np.ndarray]:
    half = length_mm * 0.5
    bed_h = 22.0
    rail_h = 12.0
    carb_h = 16.0
    parts: List[Tuple[np.ndarray, np.ndarray]] = [
        # Bed and end blocks.
        _box((length_mm, 110.0, bed_h), (0.0, 0.0, bed_h * 0.5)),
        _box((16.0, 118.0, 32.0), (-half + 8.0, 0.0, 16.0)),
        _box((16.0, 118.0, 32.0), (half - 8.0, 0.0, 16.0)),
        # Twin profiled guide rails.
        _box((length_mm, 16.0, rail_h), (0.0, -36.0, bed_h + rail_h * 0.5)),
        _box((length_mm, 16.0, rail_h), (0.0, 36.0, bed_h + rail_h * 0.5)),
        # Timing-belt / rack cover between the rails.
        _box((length_mm - 60.0, 18.0, 6.0), (0.0, 0.0, bed_h + 3.0)),
        # Moving carriage, drawn at travel centre x = 0.
        _box((150.0, 132.0, carb_h), (0.0, 0.0, bed_h + rail_h + carb_h * 0.5)),
        _box((150.0, 10.0, 14.0), (0.0, -62.0, bed_h + rail_h + 4.0)),
        _box((150.0, 10.0, 14.0), (0.0, 62.0, bed_h + rail_h + 4.0)),
        # Carriage mounting bosses on the top plate.
        _box((44.0, 88.0, 3.0), (-38.0, 0.0, bed_h + rail_h + carb_h + 1.5)),
        _box((44.0, 88.0, 3.0), (38.0, 0.0, bed_h + rail_h + carb_h + 1.5)),
    ]
    parts += [
        (_cylinder(7.0, 3.0, bed_h + rail_h + carb_h, 20)[0] + np.array([x, y, 0.0]), _cylinder(7.0, 3.0, bed_h + rail_h + carb_h, 20)[1])
        for x in (-38.0, 38.0)
        for y in (-30.0, 30.0)
    ]
    # Cable chain trough alongside the bed.
    parts.append(_box((length_mm * 0.55, 26.0, 10.0), (-length_mm * 0.12, 70.0, bed_h + 5.0)))
    return _merge(parts)


def write_binary_stl(path: Path, vertices: np.ndarray, triangles: np.ndarray, header: bytes = b"InspectStudio resource model") -> None:
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    tri = vertices[triangles]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    normals = np.divide(normals, np.where(lengths > 1e-12, lengths, 1.0)[:, None])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(header.ljust(80, b"\0")[:80])
        handle.write(struct.pack("<I", len(triangles)))
        for normal, face in zip(normals, tri):
            handle.write(struct.pack("<12fH", *normal, *face[0], *face[1], *face[2], 0))


def _fingerprint(path: Path, title: str, license_name: str, source: str) -> dict:
    data = path.read_bytes()
    mesh = o3d.io.read_triangle_mesh(str(path))
    vertices = np.asarray(mesh.vertices, dtype=float).reshape(-1, 3)
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    return {
        "file": path.name,
        "title": title,
        "license": license_name,
        "source": source,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "triangles": int(len(mesh.triangles)),
        "bbox_mm": [round(float(v), 2) for v in high - low],
        "min_mm": [round(float(v), 2) for v in low],
        "max_mm": [round(float(v), 2) for v in high],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "resources" / "models"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    targets = {
        "inspection_turntable_320mm.stl": build_turntable(320.0, 36.0),
        "inspection_turntable_220mm.stl": build_turntable(220.0, 30.0),
        "linear_axis_rail_600mm.stl": build_linear_rail(600.0),
    }
    for name, (verts, tris) in targets.items():
        path = out / name
        write_binary_stl(path, verts, tris)
        print(f"{name}: {len(tris)} triangles, {path.stat().st_size} bytes")

    manifest_path = out / "manifest.json"
    manifest = {"schema": 1, "units": "mm", "assets": []}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        except Exception:
            pass
    entries = {entry["file"]: entry for entry in manifest.get("assets", []) if isinstance(entry, dict)}
    for name, title in (
        ("inspection_turntable_320mm.stl", "Ø320 工业检测转台（原创，顶面 z=36 mm）"),
        ("inspection_turntable_220mm.stl", "Ø220 紧凑型检测转台（原创，顶面 z=30 mm）"),
        ("linear_axis_rail_600mm.stl", "600 mm 直线导轨平移轴（原创，滑台行程中心 x=0）"),
    ):
        entries[name] = _fingerprint(
            out / name, title, "Apache-2.0",
            "scripts/generate_resource_models.py（InspectStudio 原创）",
        )
    manifest["assets"] = list(entries.values())
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
