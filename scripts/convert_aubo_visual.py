"""Converts the vendored AUBO Collada visual meshes to coloured PLY.

Open3D cannot read ``.DAE``, so the normalised AUBO URDFs previously pointed
``<visual>`` at the low-poly collision ``.STL`` shells.  The result was a
crude, flat-coloured robot: no orange joint covers, no fasteners, no rounded
castings.  The upstream package already ships detailed visual geometry in
``meshes/<model>/visual/linkN.DAE``; this script extracts positions, normals,
triangles and diffuse material colours from those files and writes a binary
``linkN.ply`` next to each DAE.  Open3D reads PLY (including vertex colours
and normals) natively.

The conversion keeps the upstream metre units: the URDF keeps its
``scale="1000 1000 1000"`` so the converted mesh lands in millimetres exactly
where the collision STL did.

Run from the repository root::

    python scripts/convert_aubo_visual.py
"""

from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
#: Fallback used when a primitive has no material colour.
_DEFAULT_RGB = (0.411765, 0.411765, 0.411765)


def _tag(node: ET.Element) -> str:
    return node.tag.rsplit("}", 1)[-1]


def _floats(text: Optional[str]) -> np.ndarray:
    if not text:
        return np.zeros(0, dtype=float)
    return np.fromstring(text.replace(",", " "), sep=" ", dtype=float)


def _ints(text: Optional[str]) -> np.ndarray:
    if not text:
        return np.zeros(0, dtype=int)
    return np.fromstring(text.replace(",", " "), sep=" ", dtype=int)


def _source_array(mesh: ET.Element, source_id: str) -> Tuple[np.ndarray, int]:
    """Returns ``(flat array, stride)`` for one ``<source>``."""
    source = None
    for candidate in mesh.findall("c:source", _NS):
        if candidate.get("id") == source_id:
            source = candidate
            break
    if source is None:
        return np.zeros(0, dtype=float), 3
    float_node = source.find("c:float_array", _NS)
    values = _floats(float_node.text if float_node is not None else None)
    stride = 3
    accessor = source.find("c:technique_common/c:accessor", _NS)
    if accessor is not None:
        try:
            stride = max(1, int(accessor.get("stride") or 1))
        except (TypeError, ValueError):
            stride = 3
    return values, stride


def _parse_geometry(mesh: ET.Element) -> List[Dict[str, object]]:
    """Extracts every triangle primitive from one ``<mesh>``."""
    sources: Dict[str, np.ndarray] = {}
    for source in mesh.findall("c:source", _NS):
        values, stride = _source_array(mesh, source.get("id", ""))
        if stride > 0 and len(values) % stride == 0:
            sources[source.get("id", "")] = values.reshape(-1, stride)
    vertex_positions: Dict[str, str] = {}
    for vertices in mesh.findall("c:vertices", _NS):
        for input_node in vertices.findall("c:input", _NS):
            if input_node.get("semantic") == "POSITION":
                vertex_positions[vertices.get("id", "")] = str(
                    input_node.get("source", "")
                ).lstrip("#")
    primitives: List[Dict[str, object]] = []

    def resolve_inputs(node: ET.Element) -> Tuple[int, Dict[str, Tuple[int, str]]]:
        inputs: Dict[str, Tuple[int, str]] = {}
        stride = 1
        for input_node in node.findall("c:input", _NS):
            semantic = str(input_node.get("semantic") or "")
            source = str(input_node.get("source") or "").lstrip("#")
            try:
                offset = int(input_node.get("offset") or 0)
            except (TypeError, ValueError):
                offset = 0
            stride = max(stride, offset + 1)
            if semantic == "VERTEX":
                source = vertex_positions.get(source, source)
            inputs[semantic] = (offset, source)
        return stride, inputs

    def add_triangle(
        position_indices: Sequence[int],
        normal_indices: Optional[Sequence[int]],
        material: str,
    ) -> None:
        positions = sources.get(
            inputs["VERTEX"][1] if "VERTEX" in inputs else "", np.zeros((0, 3))
        )
        normals = None
        if "NORMAL" in inputs:
            normals = sources.get(inputs["NORMAL"][1])
        valid = [int(i) for i in position_indices if 0 <= int(i) < len(positions)]
        if len(valid) != 3:
            return
        nrm: Optional[Tuple[int, int, int]] = None
        if normals is not None and normal_indices is not None:
            nvalid = [
                int(i) if 0 <= int(i) < len(normals) else -1
                for i in normal_indices
            ]
            if all(i >= 0 for i in nvalid):
                nrm = (nvalid[0], nvalid[1], nvalid[2])
        primitives.append(
            {
                "positions": positions,
                "normals": normals,
                "position_indices": tuple(valid),
                "normal_indices": nrm,
                "material": material,
            }
        )

    inputs: Dict[str, Tuple[int, str]] = {}
    for node in list(mesh):
        kind = _tag(node)
        if kind not in ("triangles", "polylist", "polygons", "tristrips", "trifans"):
            continue
        stride, inputs = resolve_inputs(node)
        material = str(node.get("material") or "")
        vertex_offset, _vertex_source = inputs.get("VERTEX", (0, ""))
        normal_offset = inputs.get("NORMAL", (None, ""))[0]

        def tuple_at(values: np.ndarray, index: int) -> Tuple[int, Optional[int]]:
            base = index * stride
            if base + vertex_offset >= len(values):
                return (-1, None)
            position = int(values[base + vertex_offset])
            normal = (
                int(values[base + normal_offset])
                if normal_offset is not None and base + normal_offset < len(values)
                else None
            )
            return position, normal

        if kind == "triangles":
            indices = _ints(node.findtext("c:p", default="", namespaces=_NS))
            for triangle in range(0, len(indices) // (3 * stride)):
                tri_pos: List[int] = []
                tri_nrm: List[int] = []
                ok = True
                for corner in range(3):
                    position, normal = tuple_at(indices, triangle * 3 + corner)
                    if position < 0:
                        ok = False
                        break
                    tri_pos.append(position)
                    if normal is None:
                        ok = False
                        break
                    tri_nrm.append(normal)
                if ok:
                    add_triangle(tri_pos, tri_nrm, material)
                elif len(tri_pos) == 3:
                    add_triangle(tri_pos, None, material)
        elif kind == "polylist":
            counts = _ints(node.findtext("c:vcount", default="", namespaces=_NS))
            indices = _ints(node.findtext("c:p", default="", namespaces=_NS))
            cursor = 0
            for count in counts:
                count = int(count)
                if count < 3:
                    cursor += count
                    continue
                corners: List[Tuple[int, Optional[int]]] = []
                for offset in range(count):
                    corners.append(tuple_at(indices, cursor + offset))
                cursor += count
                for offset in range(1, count - 1):
                    tri = [corners[0], corners[offset], corners[offset + 1]]
                    tri_pos = [item[0] for item in tri]
                    tri_nrm = [item[1] for item in tri]
                    if all(value >= 0 for value in tri_pos) and all(
                        value is not None for value in tri_nrm
                    ):
                        add_triangle(tri_pos, [int(v) for v in tri_nrm], material)  # type: ignore[arg-type]
                    elif all(value >= 0 for value in tri_pos):
                        add_triangle(tri_pos, None, material)
        else:
            # polygons: one <p> per polygon (ignore <ph> holes); strips/fans
            # carry a single <p> sequence.
            groups: List[np.ndarray] = []
            if kind == "polygons":
                for p_node in node.findall("c:p", _NS):
                    groups.append(_ints(p_node.text))
            else:
                groups.append(
                    _ints(node.findtext("c:p", default="", namespaces=_NS))
                )
            for values in groups:
                count = len(values) // max(1, stride)
                if count < 3:
                    continue
                corners = [tuple_at(values, index) for index in range(count)]
                if kind == "trifans":
                    tris = [
                        [corners[0], corners[index], corners[index + 1]]
                        for index in range(1, count - 1)
                    ]
                elif kind == "tristrips":
                    tris = []
                    for index in range(count - 2):
                        if index % 2 == 0:
                            tris.append([corners[index], corners[index + 1], corners[index + 2]])
                        else:
                            tris.append([corners[index], corners[index + 2], corners[index + 1]])
                else:
                    tris = [
                        [corners[0], corners[index], corners[index + 1]]
                        for index in range(1, count - 1)
                    ]
                for tri in tris:
                    tri_pos = [item[0] for item in tri]
                    tri_nrm = [item[1] for item in tri]
                    if all(value >= 0 for value in tri_pos) and all(
                        value is not None for value in tri_nrm
                    ):
                        add_triangle(tri_pos, [int(v) for v in tri_nrm], material)  # type: ignore[arg-type]
                    elif all(value >= 0 for value in tri_pos):
                        add_triangle(tri_pos, None, material)
    return primitives


def _parse_materials(root: ET.Element) -> Tuple[Dict[str, Tuple[float, float, float]], Dict[str, str]]:
    """Returns ``material id -> RGB`` and ``material id -> effect id``."""
    effect_colour: Dict[str, Tuple[float, float, float]] = {}
    for effect in root.findall(".//c:library_effects/c:effect", _NS):
        colour = _DEFAULT_RGB
        # Phong / lambert / blinn all put the base colour under <diffuse>.
        diffuse = effect.find(".//c:diffuse/c:color", _NS)
        if diffuse is not None and diffuse.text:
            values = _floats(diffuse.text)
            if len(values) >= 3:
                colour = (float(values[0]), float(values[1]), float(values[2]))
        effect_colour[effect.get("id", "")] = colour
    material_colour: Dict[str, Tuple[float, float, float]] = {}
    material_effect: Dict[str, str] = {}
    for material in root.findall(".//c:library_materials/c:material", _NS):
        instance = material.find("c:instance_effect", _NS)
        effect_id = (
            str(instance.get("url", "")).lstrip("#") if instance is not None else ""
        )
        material_id = material.get("id", "")
        material_effect[material_id] = effect_id
        material_colour[material_id] = effect_colour.get(effect_id, _DEFAULT_RGB)
    return material_colour, material_effect


def _matrix_from_node(node: ET.Element) -> np.ndarray:
    """Local transform of one visual-scene node.

    The FBX COLLADA exporter writes the 16 values in row-major order (verified
    against the collision STL bounds of every link); applying them row-major
    reproduces the upstream link frame exactly.
    """
    matrix = np.eye(4, dtype=float)
    for child in list(node):
        kind = _tag(child)
        if kind == "matrix":
            values = _floats(child.text)
            if len(values) == 16:
                matrix = matrix @ values.reshape(4, 4)
        elif kind == "translate":
            values = _floats(child.text)
            if len(values) >= 3:
                step = np.eye(4, dtype=float)
                step[:3, 3] = values[:3]
                matrix = matrix @ step
        elif kind == "scale":
            values = _floats(child.text)
            if len(values) >= 3:
                step = np.eye(4, dtype=float)
                step[0, 0], step[1, 1], step[2, 2] = values[:3]
                matrix = matrix @ step
        elif kind == "rotate":
            values = _floats(child.text)
            if len(values) >= 4:
                axis = values[:3]
                length = float(np.linalg.norm(axis))
                if length > 1e-12:
                    axis = axis / length
                    angle = math.radians(float(values[3]))
                    c, s = math.cos(angle), math.sin(angle)
                    x, y, z = axis
                    rot = np.array(
                        [
                            [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                            [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                            [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
                        ],
                        dtype=float,
                    )
                    step = np.eye(4, dtype=float)
                    step[:3, :3] = rot
                    matrix = matrix @ step
    return matrix


def _node_instances(
    node: ET.Element,
    parent: np.ndarray,
    geometries: Dict[str, List[Dict[str, object]]],
    material_colour: Dict[str, Tuple[float, float, float]],
) -> List[Dict[str, object]]:
    """Flattens a visual-scene node tree into transformed primitives."""
    world = parent @ _matrix_from_node(node)
    instances: List[Dict[str, object]] = []
    for child in list(node):
        if _tag(child) != "instance_geometry":
            continue
        geometry_id = str(child.get("url", "")).lstrip("#")
        primitives = geometries.get(geometry_id, [])
        if not primitives:
            continue
        bindings: Dict[str, str] = {}
        for binding in child.findall(".//c:instance_material", _NS):
            bindings[str(binding.get("symbol") or "")] = str(
                binding.get("target") or ""
            ).lstrip("#")
        for primitive in primitives:
            symbol = str(primitive.get("material") or "")
            target = bindings.get(symbol, "")
            colour = material_colour.get(target, _DEFAULT_RGB)
            instances.append(
                {
                    "world": world,
                    "primitive": primitive,
                    "colour": colour,
                }
            )
    for child in list(node):
        if _tag(child) == "node":
            instances.extend(
                _node_instances(child, world, geometries, material_colour)
            )
    return instances


def convert_dae(path: Path) -> Dict[str, object]:
    """Converts one ``.DAE`` visual link mesh to a binary coloured ``.PLY``."""
    root = ET.parse(path).getroot()
    geometries: Dict[str, List[Dict[str, object]]] = {}
    for geometry in root.findall(".//c:library_geometries/c:geometry", _NS):
        mesh = geometry.find("c:mesh", _NS)
        if mesh is not None:
            geometries[geometry.get("id", "")] = _parse_geometry(mesh)
    material_colour, _effects = _parse_materials(root)
    instances: List[Dict[str, object]] = []
    for scene in root.findall(".//c:library_visual_scenes/c:visual_scene", _NS):
        for node in scene.findall("c:node", _NS):
            instances.extend(
                _node_instances(node, np.eye(4, dtype=float), geometries, material_colour)
            )
    if not instances:
        raise ValueError(f"no visual geometry instances in {path}")

    # Deduplicate vertices by (position, normal, colour) so material seams and
    # hard edges stay crisp while shared smooth vertices stay welded.
    vertex_map: Dict[Tuple[Any, ...], int] = {}
    vertices: List[np.ndarray] = []
    normals: List[np.ndarray] = []
    colours: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []
    def _srgb_to_linear(value: float) -> float:
        value = max(0.0, min(1.0, float(value)))
        if value <= 0.04045:
            return value / 12.92
        return ((value + 0.055) / 1.055) ** 2.4

    def colour_key(rgb: Sequence[float]) -> Tuple[int, int, int]:
        # COLLADA/FBX diffuse colours are display-referred sRGB; Open3D and
        # Filament consume vertex colours as linear RGB.  Converting here makes
        # the rendered orange (#E88300) and grey match the vendor material
        # instead of washing out to yellow/light grey.
        return tuple(
            int(round(_srgb_to_linear(channel) * 255.0)) for channel in rgb[:3]
        )

    for instance_index, instance in enumerate(instances):
        world = np.asarray(instance["world"], dtype=float)
        primitive = instance["primitive"]
        positions = np.asarray(primitive["positions"], dtype=float)
        normal_source = primitive["normals"]
        normal_array = (
            np.asarray(normal_source, dtype=float)
            if normal_source is not None
            else None
        )
        rotation = world[:3, :3]
        translation = world[:3, 3]
        rgb = tuple(float(c) for c in instance["colour"])
        rgb_key = colour_key(rgb)
        pos_indices = tuple(int(i) for i in primitive["position_indices"])
        nrm_indices = primitive.get("normal_indices")
        tri_vertices: List[int] = []
        for corner in range(3):
            p_index = pos_indices[corner]
            point = positions[p_index]
            world_point = rotation @ point + translation
            if normal_array is not None and nrm_indices is not None:
                normal_index = int(nrm_indices[corner])
                normal = normal_array[normal_index]
                try:
                    world_normal = np.linalg.inv(rotation).T @ normal
                except np.linalg.LinAlgError:
                    world_normal = rotation @ normal
                length = float(np.linalg.norm(world_normal))
                if length > 1e-12:
                    world_normal = world_normal / length
                n_key = int(round(world_normal[0] * 1e4)), int(round(world_normal[1] * 1e4)), int(round(world_normal[2] * 1e4))
            else:
                world_normal = np.zeros(3, dtype=float)
                n_key = -1
            # Position indices are local to one instanced primitive, so the
            # instance ordinal is part of the dedup key.
            key = (instance_index, p_index, n_key, rgb_key)
            existing = vertex_map.get(key)
            if existing is None:
                existing = len(vertices)
                vertex_map[key] = existing
                vertices.append(world_point)
                normals.append(world_normal)
                colours.append(rgb)
            tri_vertices.append(existing)
        faces.append((tri_vertices[0], tri_vertices[1], tri_vertices[2]))

    vertex_array = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    normal_array = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    face_array = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    # Drop degenerate triangles; they add nothing to the render and upset
    # normal generation on the remaining shells.
    if len(face_array):
        p0 = vertex_array[face_array[:, 0]]
        p1 = vertex_array[face_array[:, 1]]
        p2 = vertex_array[face_array[:, 2]]
        area = np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
        face_array = face_array[area > 1e-12]
    # Any missing normal (primitive without NORMAL input) gets an area-weighted
    # vertex normal so every PLY has usable shading data.
    missing = np.linalg.norm(normal_array, axis=1) < 1e-6
    if bool(np.any(missing)) and len(face_array):
        computed = np.zeros((len(vertex_array), 3), dtype=np.float64)
        p0 = vertex_array[face_array[:, 0]].astype(float)
        p1 = vertex_array[face_array[:, 1]].astype(float)
        p2 = vertex_array[face_array[:, 2]].astype(float)
        face_normals = np.cross(p1 - p0, p2 - p0)
        for corner in range(3):
            np.add.at(computed, face_array[:, corner], face_normals)
        lengths = np.linalg.norm(computed, axis=1)
        valid = lengths > 1e-12
        computed[valid] /= lengths[valid, None]
        normal_array[missing] = computed[missing].astype(np.float32)
    colour_array = np.asarray(
        [colour_key(rgb) for rgb in colours], dtype=np.uint8
    ).reshape(-1, 3)

    output = path.with_suffix(".ply")
    _write_ply(output, vertex_array, normal_array, colour_array, face_array)
    return {
        "path": str(output),
        "vertices": int(len(vertex_array)),
        "triangles": int(len(face_array)),
        "bounds_min": [round(float(v), 4) for v in vertex_array.min(axis=0)] if len(vertex_array) else [],
        "bounds_max": [round(float(v), 4) for v in vertex_array.max(axis=0)] if len(vertex_array) else [],
    }


def _write_ply(
    path: Path,
    vertices: np.ndarray,
    normals: np.ndarray,
    colours: np.ndarray,
    faces: np.ndarray,
) -> None:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment AUBO visual mesh converted from COLLADA by InspectStudio\n"
        f"element vertex {len(vertices)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        f"element face {len(faces)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    )
    vertex_dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("nx", "<f4"),
            ("ny", "<f4"),
            ("nz", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    packed = np.empty(len(vertices), dtype=vertex_dtype)
    packed["x"], packed["y"], packed["z"] = vertices[:, 0], vertices[:, 1], vertices[:, 2]
    packed["nx"], packed["ny"], packed["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
    packed["red"], packed["green"], packed["blue"] = colours[:, 0], colours[:, 1], colours[:, 2]
    face_dtype = np.dtype([("count", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
    packed_faces = np.empty(len(faces), dtype=face_dtype)
    packed_faces["count"] = 3
    packed_faces["i0"], packed_faces["i1"], packed_faces["i2"] = faces[:, 0], faces[:, 1], faces[:, 2]
    path.write_bytes(header.encode("ascii") + packed.tobytes() + packed_faces.tobytes())


def main(argv: Optional[Sequence[str]] = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default=str(root / "resources" / "URDF"),
        help="directory holding <model>/meshes/<model>/visual/*.DAE",
    )
    args = parser.parse_args(argv)
    root_path = Path(args.root)
    dae_files = sorted(root_path.glob("*/meshes/*/visual/*.DAE"))
    if not dae_files:
        print(f"no DAE visual meshes found under {root_path}")
        return 1
    for dae in dae_files:
        try:
            info = convert_dae(dae)
        except Exception as exc:  # pragma: no cover - conversion diagnostics
            print(f"[FAIL] {dae}: {type(exc).__name__}: {exc}")
            continue
        print(
            f"[OK] {dae.relative_to(root_path)} -> {Path(info['path']).name} "
            f"({info['vertices']} verts / {info['triangles']} tris, "
            f"{info['bounds_min']} .. {info['bounds_max']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
