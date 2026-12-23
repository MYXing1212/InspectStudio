"""External axis / fixture scene graph for InspectStudio.

An *external object* is a turntable, a linear rail or a fixture imported from
a mesh file.  Objects form a small kinematic forest rooted at the world:

    world ─┬─ turntable_A ── linear_B ── fixture_C
           └─ linear_D

Every object carries a *static* mount (``position_mm`` + ``yaw_deg`` in its
parent's frame) and, for axes, a *motion* coordinate (degrees for a turntable
about local ``+Z``, millimetres along local ``+X`` for a linear axis).  The
world transform is therefore::

    local(o) = T(position) @ Rz(yaw) @ motion(o)
    world(o) = world(parent) @ local(o)

The workpiece (the inspected part) can additionally be attached as a load of
any object; its rigid local transform is stored in ``StudioState.workpiece_load``
and composed with the same parent chain.  Everything in this module is plain
numpy/list data so it can be unit-tested without Open3D or a GUI.

Only rigid transforms built from translations and rotations about world Z are
produced; :func:`set_parent` relies on that when it decomposes the preserved
pose back into ``position_mm`` / ``yaw_deg``.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "KINDS",
    "AXIS_KINDS",
    "TURNTABLE_LIMIT_DEG",
    "LINEAR_DEFAULT_TRAVEL_MM",
    "DEFAULT_TRAVEL_MM",
    "normalise_objects",
    "find_object",
    "add_object",
    "remove_object",
    "can_parent",
    "descendants",
    "set_parent",
    "static_local_matrix",
    "motion_matrix",
    "local_matrix",
    "world_matrix",
    "world_transforms",
    "workpiece_local_matrix",
    "workpiece_world_matrix",
    "world_solid_obstacles",
    "signature",
    "axis_line_geometry",
    "axis_cursor_geometry",
    "new_object_spec",
]

KINDS: Tuple[str, ...] = ("turntable", "linear", "fixture")
AXIS_KINDS: Tuple[str, ...] = ("turntable", "linear")
TURNTABLE_LIMIT_DEG = 180.0
LINEAR_DEFAULT_TRAVEL_MM = (-250.0, 250.0)
#: Public alias used by tests and the GUI.
DEFAULT_TRAVEL_MM = LINEAR_DEFAULT_TRAVEL_MM

_KIND_TITLES = {"turntable": "旋转轴", "linear": "平移轴", "fixture": "夹具"}
_KIND_PREFIX = {"turntable": "rot", "linear": "lin", "fixture": "fix"}


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _vec3(value: Any, default: Sequence[float]) -> List[float]:
    if value is None:
        return [float(v) for v in default]
    try:
        parts = [float(v) for v in value]
    except (TypeError, ValueError):
        return [float(v) for v in default]
    if len(parts) != 3 or not all(math.isfinite(v) for v in parts):
        return [float(v) for v in default]
    return parts


def _translation(xyz: Sequence[float]) -> np.ndarray:
    matrix = np.eye(4, dtype=float)
    matrix[:3, 3] = [float(v) for v in xyz]
    return matrix


def _rot_z(degrees: float) -> np.ndarray:
    radians = math.radians(float(degrees))
    cosine, sine = math.cos(radians), math.sin(radians)
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = np.array(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    return matrix


def _yaw_deg(matrix: np.ndarray) -> float:
    return math.degrees(math.atan2(float(matrix[1, 0]), float(matrix[0, 0])))


def _axis_of(obj: Mapping[str, Any]) -> np.ndarray:
    kind = str(obj.get("kind", "fixture"))
    if kind == "turntable":
        axis = np.array([0.0, 0.0, 1.0], dtype=float)
    elif kind == "linear":
        axis = np.asarray(_vec3(obj.get("axis"), (1.0, 0.0, 0.0)), dtype=float)
        norm = float(np.linalg.norm(axis))
        axis = axis / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0])
    else:
        axis = np.zeros(3, dtype=float)
    return axis


def normalise_objects(objects: Any) -> List[Dict[str, Any]]:
    """Returns a sanitised deep-ish copy suitable for ``StudioState``.

    Keeps only known keys, validates ids/parents (broken parents become world
    roots, cycles are cut), ensures unique ids and clamps motion to travel.
    """
    result: List[Dict[str, Any]] = []
    if not isinstance(objects, list):
        return result
    seen: set[str] = set()
    for raw in objects:
        if not isinstance(raw, Mapping):
            continue
        kind = str(raw.get("kind", ""))
        if kind not in KINDS:
            continue
        model_path = str(raw.get("model_path", "") or "")
        base_id = str(raw.get("id", "") or "") or f"{_KIND_PREFIX[kind]}_{len(result) + 1}"
        object_id = base_id
        suffix = 2
        while object_id in seen:
            object_id = f"{base_id}_{suffix}"
            suffix += 1
        seen.add(object_id)
        if kind == "turntable":
            travel = (
                -TURNTABLE_LIMIT_DEG,
                TURNTABLE_LIMIT_DEG,
            )
            unit = "deg"
        elif kind == "linear":
            travel = LINEAR_DEFAULT_TRAVEL_MM
            unit = "mm"
        else:
            travel = (0.0, 0.0)
            unit = ""
        low = _finite(raw.get("travel_min"), travel[0])
        high = _finite(raw.get("travel_max"), travel[1])
        if kind in AXIS_KINDS:
            if kind == "turntable":
                low = max(-TURNTABLE_LIMIT_DEG, min(low, TURNTABLE_LIMIT_DEG))
                high = max(-TURNTABLE_LIMIT_DEG, min(high, TURNTABLE_LIMIT_DEG))
            if not (low < high):
                low, high = travel
        else:
            low, high = 0.0, 0.0
        motion = _finite(raw.get("motion"), 0.0)
        motion = max(low, min(high, motion)) if kind in AXIS_KINDS else 0.0
        entry: Dict[str, Any] = {
            "id": object_id,
            "kind": kind,
            "title": str(raw.get("title") or f"{_KIND_TITLES[kind]} {object_id}"),
            "model_path": model_path,
            "parent": str(raw.get("parent", "") or ""),
            "position_mm": _vec3(raw.get("position_mm"), (0.0, 0.0, 0.0)),
            "yaw_deg": _finite(raw.get("yaw_deg"), 0.0),
            "motion": motion,
            "motion_unit": unit,
            "travel_min": low,
            "travel_max": high,
            "axis": [float(v) for v in _axis_of({"kind": kind, "axis": raw.get("axis")})],
            "size_mm": [max(0.0, _finite(v, 0.0)) for v in _vec3(raw.get("size_mm"), (0.0, 0.0, 0.0))],
            "top_z_mm": _finite(raw.get("top_z_mm"), 0.0),
        }
        result.append(entry)
    # Reject missing parents and cut cycles (walking up from each node).
    ids = {item["id"] for item in result}
    for item in result:
        if item["parent"] not in ids or item["parent"] == item["id"]:
            item["parent"] = ""
    changed = True
    while changed:
        changed = False
        for item in result:
            seen_chain: set[str] = set()
            cursor = item
            while cursor["parent"]:
                if cursor["id"] in seen_chain or cursor["parent"] == item["id"]:
                    item["parent"] = ""
                    changed = True
                    break
                seen_chain.add(cursor["id"])
                nxt = next((o for o in result if o["id"] == cursor["parent"]), None)
                if nxt is None:
                    item["parent"] = ""
                    changed = True
                    break
                cursor = nxt
    return result


def find_object(objects: Any, object_id: str) -> Optional[Dict[str, Any]]:
    for item in objects or []:
        if str(item.get("id", "")) == str(object_id):
            return item
    return None


def add_object(objects: List[Dict[str, Any]], spec: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Appends one validated object in place and returns it (``None`` if bad)."""
    if not isinstance(spec, Mapping):
        return None
    kind = str(spec.get("kind", ""))
    if kind not in KINDS:
        return None
    existing = {str(item.get("id", "")) for item in objects}
    clean = normalise_objects([dict(spec)])[0]
    if not clean.get("id") or (clean["id"] in existing and spec.get("id")):
        # Caller supplied an already-used id: allocate a fresh one instead of
        # silently replacing another object.
        prefix = _KIND_PREFIX[kind]
        index = len(objects) + 1
        while f"{prefix}_{index}" in existing:
            index += 1
        clean["id"] = f"{prefix}_{index}"
    requested_parent = str(spec.get("parent", "") or "")
    if (
        requested_parent
        and not clean["parent"]
        and requested_parent in existing
        and requested_parent != clean["id"]
    ):
        # ``normalise_objects`` only saw this one spec, so it could not know
        # that the requested parent already lives in the scene list: restore
        # it instead of silently detaching the new object to the world.
        clean["parent"] = requested_parent
    if clean["parent"] and clean["parent"] not in existing:
        clean["parent"] = ""
    objects.append(clean)
    return clean


def descendants(objects: Any, object_id: str) -> List[str]:
    """All transitive children of ``object_id`` (excluding itself)."""
    result: List[str] = []
    stack = [str(object_id)]
    seen: set[str] = {str(object_id)}
    while stack:
        current = stack.pop()
        for item in objects or []:
            if str(item.get("parent", "")) == current and item["id"] not in seen:
                seen.add(item["id"])
                result.append(item["id"])
                stack.append(item["id"])
    return result


def can_parent(objects: Any, object_id: str, parent_id: str) -> bool:
    """Whether ``object_id`` may be re-parented under ``parent_id``."""
    object_id, parent_id = str(object_id), str(parent_id or "")
    if find_object(objects, object_id) is None:
        return False
    if not parent_id:
        return True
    if parent_id == object_id or find_object(objects, parent_id) is None:
        return False
    return parent_id not in descendants(objects, object_id)


def remove_object(objects: List[Dict[str, Any]], object_id: str) -> bool:
    """Removes one object; children are re-rooted at the world, keeping pose."""
    target = find_object(objects, object_id)
    if target is None:
        return False
    for child_id in descendants(objects, object_id):
        child = find_object(objects, child_id)
        if child is not None and child.get("parent") == str(object_id):
            set_parent(objects, child_id, "")
    objects.remove(target)
    return True


def static_local_matrix(obj: Mapping[str, Any]) -> np.ndarray:
    return _translation(obj.get("position_mm") or (0.0, 0.0, 0.0)) @ _rot_z(
        float(obj.get("yaw_deg", 0.0))
    )


def motion_matrix(obj: Mapping[str, Any]) -> np.ndarray:
    kind = str(obj.get("kind", "fixture"))
    motion = float(obj.get("motion", 0.0) or 0.0)
    if kind == "turntable":
        return _rot_z(motion)
    if kind == "linear":
        offset = _axis_of(obj) * motion
        return _translation(offset)
    return np.eye(4, dtype=float)


def local_matrix(obj: Mapping[str, Any]) -> np.ndarray:
    return static_local_matrix(obj) @ motion_matrix(obj)


def world_matrix(objects: Any, object_id: str) -> np.ndarray:
    """World transform of ``object_id``; identity for unknown ids/cycles."""
    by_id = {str(item.get("id", "")): item for item in (objects or [])}
    cursor = by_id.get(str(object_id))
    if cursor is None:
        return np.eye(4, dtype=float)
    chain: List[Mapping[str, Any]] = []
    visited: set[str] = set()
    while cursor is not None and cursor["id"] not in visited:
        visited.add(cursor["id"])
        chain.append(cursor)
        parent_id = str(cursor.get("parent", "") or "")
        cursor = by_id.get(parent_id) if parent_id else None
    matrix = np.eye(4, dtype=float)
    for item in reversed(chain):
        matrix = matrix @ local_matrix(item)
    return matrix


def world_transforms(objects: Any) -> Dict[str, np.ndarray]:
    return {str(item.get("id", "")): world_matrix(objects, str(item.get("id", ""))) for item in (objects or [])}


def set_parent(objects: List[Dict[str, Any]], object_id: str, parent_id: str) -> bool:
    """Re-parents ``object_id`` while keeping its current world pose.

    The object's own motion coordinate is preserved: only the static mount
    is re-expressed in the new parent frame.
    """
    target = find_object(objects, object_id)
    if target is None or not can_parent(objects, object_id, parent_id):
        return False
    parent_id = str(parent_id or "")
    current_world = world_matrix(objects, str(object_id))
    parent_world = world_matrix(objects, parent_id) if parent_id else np.eye(4, dtype=float)
    try:
        pose_part = np.linalg.inv(parent_world) @ current_world @ np.linalg.inv(
            motion_matrix(target)
        )
    except np.linalg.LinAlgError:  # pragma: no cover - rigid transforms only
        return False
    target["parent"] = parent_id
    target["position_mm"] = [float(value) for value in pose_part[:3, 3]]
    target["yaw_deg"] = float(_yaw_deg(pose_part))
    return True


def workpiece_local_matrix(load: Any) -> Optional[np.ndarray]:
    """Parses ``StudioState.workpiece_load['local_matrix']`` into a 4x4."""
    if not isinstance(load, Mapping):
        return None
    raw = load.get("local_matrix")
    if raw is None:
        return None
    try:
        values = np.asarray([float(v) for v in raw], dtype=float)
    except (TypeError, ValueError):
        return None
    if values.size != 16 or not np.all(np.isfinite(values)):
        return None
    return values.reshape(4, 4)


def workpiece_world_matrix(objects: Any, load: Any) -> Optional[np.ndarray]:
    """World transform of a workpiece attached to an external object.

    Returns ``None`` when there is no attachment (or the parent vanished);
    callers then fall back to the standalone workpiece/turntable transform.
    """
    if not isinstance(load, Mapping):
        return None
    parent_id = str(load.get("parent", "") or "")
    local = workpiece_local_matrix(load)
    if not parent_id or local is None or find_object(objects, parent_id) is None:
        return None
    return world_matrix(objects, parent_id) @ local


def world_solid_obstacles(
    objects: Any,
    meshes: Mapping[str, Tuple[Any, Any]],
) -> List[Dict[str, Any]]:
    """World-space triangle meshes of every external object, for occlusion/collision.

    ``meshes`` maps ``model_path`` to ``(vertices, triangles)`` source arrays.
    Each returned dict matches the payload obstacle contract consumed by the
    collision probe and scan-coverage overlay (``id`` / ``vertices`` /
    ``triangles``).
    """
    result: List[Dict[str, Any]] = []
    for obj in objects or []:
        path = str(obj.get("model_path", "") or "")
        source = meshes.get(path)
        if source is None:
            continue
        raw_vertices, raw_triangles = source
        vertices = np.asarray(raw_vertices, dtype=float).reshape(-1, 3)
        triangles = np.asarray(raw_triangles, dtype=np.int64).reshape(-1, 3)
        if len(vertices) == 0 or len(triangles) == 0:
            continue
        matrix = world_matrix(objects, str(obj.get("id", "")))
        moved = vertices @ matrix[:3, :3].T + matrix[:3, 3]
        result.append(
            {
                "id": f"external:{obj.get('id', '')}",
                "kind": str(obj.get("kind", "")),
                "vertices": moved,
                "triangles": triangles,
            }
        )
    return result


def signature(objects: Any, load: Any = None) -> Tuple[Any, ...]:
    """Hashable fingerprint of external geometry *including motion*.

    Used in the pose-score geometry key so moving an axis rebuilds the
    collision BVH, and in the replan snapshot so a plan knows what was on
    screen.
    """
    object_parts = []
    for obj in objects or []:
        object_parts.append(
            (
                str(obj.get("id", "")),
                str(obj.get("kind", "")),
                str(obj.get("model_path", "")),
                str(obj.get("parent", "")),
                tuple(round(float(v), 4) for v in (obj.get("position_mm") or (0.0, 0.0, 0.0))),
                round(float(obj.get("yaw_deg", 0.0)), 4),
                round(float(obj.get("motion", 0.0)), 4),
            )
        )
    attachment: Tuple[Any, ...] = ()
    if isinstance(load, Mapping):
        local = workpiece_local_matrix(load)
        if local is not None:
            attachment = (
                str(load.get("parent", "")),
                tuple(round(float(v), 6) for v in local.reshape(-1)),
            )
    return (tuple(object_parts), attachment)


def axis_line_geometry(obj: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """State-axis guide drawn in the object's *static* local frame.

    For a turntable this is the vertical rotation axis with arrow heads and a
    graduation ring; for a linear axis it is the travel rail with end arrows
    and ticks.  Returns ``(points, line_pairs)``.  Fixtures return empty
    arrays (they have no motion axis).
    """
    kind = str(obj.get("kind", "fixture"))
    size = obj.get("size_mm") or (0.0, 0.0, 0.0)
    top = max(1.0, float(obj.get("top_z_mm", 0.0) or 0.0))
    if kind == "turntable":
        radius = max(24.0, 0.5 * max(float(size[0]), float(size[1])) + 8.0)
        z_low, z_high = -12.0, top + 90.0
        z_ring = top + 6.0
        points: List[List[float]] = [
            [0.0, 0.0, z_low],
            [0.0, 0.0, z_high],
        ]
        lines: List[List[int]] = [[0, 1]]
        # Arrow heads in two orthogonal planes so the direction reads from any
        # camera angle (Z up).
        apex = len(points)
        points.append([0.0, 0.0, z_high + 14.0])
        for dx, dy in ((10.0, 0.0), (-10.0, 0.0), (0.0, 10.0), (0.0, -10.0)):
            points.append([dx, dy, z_high])
        lines.extend([[apex, 2], [apex, 3], [apex, 4], [apex, 5]])
        ring_start = len(points)
        segments = 32
        ring_radius = radius
        for index in range(segments):
            angle = 2.0 * math.pi * index / segments
            points.append(
                [ring_radius * math.cos(angle), ring_radius * math.sin(angle), z_ring]
            )
        for index in range(segments):
            lines.append(
                [ring_start + index, ring_start + (index + 1) % segments]
            )
        # Radial pointer rotates with the table's motion (it lives in the
        # object frame, which includes the turntable rotation).
        pointer_base = ring_start  # angle 0 point on the ring
        pointer_tip = len(points)
        points.append([ring_radius * 1.35, 0.0, z_ring])
        lines.append([pointer_base, pointer_tip])
        points.append([0.0, 0.0, z_ring])
        lines.append([len(points) - 1, pointer_tip])
        return np.asarray(points, dtype=float), np.asarray(lines, dtype=np.int64)
    if kind == "linear":
        low = float(obj.get("travel_min", LINEAR_DEFAULT_TRAVEL_MM[0]))
        high = float(obj.get("travel_max", LINEAR_DEFAULT_TRAVEL_MM[1]))
        if not (low < high):
            low, high = LINEAR_DEFAULT_TRAVEL_MM
        axis = _axis_of(obj)
        base = axis * (low - 35.0)
        end = axis * (high + 35.0)
        lift = np.array([0.0, 0.0, top + 18.0], dtype=float)
        base = base + lift
        end = end + lift
        points = [list(base), list(end)]
        lines = [[0, 1]]
        # End arrows point outward along the axis.
        for anchor_index, direction, tip in ((0, -1.0, base), (1, 1.0, end)):
            apex = len(points)
            points.append(list(tip + axis * (direction * 16.0)))
            # Perpendicular offsets for the arrow barbs.
            perp = np.array([0.0, 1.0, 0.0]) if abs(axis[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
            for sign in (-1.0, 1.0):
                points.append(list(tip + perp * (sign * 8.0) + axis * (direction * 5.0)))
                lines.append([apex, len(points) - 1])
        span = high - low
        ticks = max(2, int(round(span / 50.0)))
        for index in range(ticks + 1):
            position = low + span * index / ticks
            centre = axis * position + lift
            perp = np.array([0.0, 1.0, 0.0]) if abs(axis[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
            half = 10.0 if index % 2 == 0 else 6.0
            start = len(points)
            points.append(list(centre - perp * half))
            points.append(list(centre + perp * half))
            lines.append([start, start + 1])
        return np.asarray(points, dtype=float), np.asarray(lines, dtype=np.int64)
    return np.zeros((0, 3), dtype=float), np.zeros((0, 2), dtype=np.int64)


def axis_cursor_geometry(obj: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Moving pointer drawn in the object's animated local frame.

    For a linear axis it marks the carriage position (moves along the rail with
    ``motion``); for a turntable the radial pointer in
    :func:`axis_line_geometry` already shows the angle, so this returns a
    compact centre cross.  Fixtures return empty geometry.
    """
    kind = str(obj.get("kind", "fixture"))
    if kind not in AXIS_KINDS:
        return np.zeros((0, 3), dtype=float), np.zeros((0, 2), dtype=np.int64)
    size = obj.get("size_mm") or (0.0, 0.0, 0.0)
    top = max(1.0, float(obj.get("top_z_mm", 0.0) or 0.0))
    if kind == "linear":
        z = top + 18.0
        arm = 16.0
        points = [
            [0.0, -arm, z],
            [0.0, arm, z],
            [0.0, 0.0, z - arm],
            [0.0, 0.0, z + arm],
            [-6.0, 0.0, z],
            [6.0, 0.0, z],
        ]
        lines = [[0, 1], [2, 3], [4, 5]]
        return np.asarray(points, dtype=float), np.asarray(lines, dtype=np.int64)
    # Turntable: the ring/pointer already in axis_line_geometry rotates with
    # the object frame; add a small hub cross on top.
    z = top + 6.0
    hub = max(6.0, 0.2 * float(size[0] or 20.0))
    points = [
        [-hub, 0.0, z],
        [hub, 0.0, z],
        [0.0, -hub, z],
        [0.0, hub, z],
    ]
    lines = [[0, 1], [2, 3]]
    return np.asarray(points, dtype=float), np.asarray(lines, dtype=np.int64)


def new_object_spec(
    kind: str,
    model_path: str,
    vertices: Any,
    triangles: Any,
    *,
    title: str = "",
    position_mm: Sequence[float] = (0.0, 0.0, 0.0),
    yaw_deg: float = 0.0,
    travel_min: Optional[float] = None,
    travel_max: Optional[float] = None,
) -> Dict[str, Any]:
    """Builds an object spec from a mesh's bounds (before an id is assigned)."""
    if kind not in KINDS:
        raise ValueError(f"unknown external object kind: {kind!r}")
    pts = np.asarray(vertices, dtype=float).reshape(-1, 3)
    if len(pts):
        low, high = pts.min(axis=0), pts.max(axis=0)
        size = [float(v) for v in (high - low)]
        top_z = float(high[2])
    else:
        size = [0.0, 0.0, 0.0]
        top_z = 0.0
    spec: Dict[str, Any] = {
        "kind": kind,
        "title": title or _KIND_TITLES[kind],
        "model_path": os.path.abspath(str(model_path)),
        "position_mm": [float(v) for v in position_mm],
        "yaw_deg": float(yaw_deg),
        "motion": 0.0,
        "size_mm": size,
        "top_z_mm": top_z,
    }
    if kind == "linear":
        span = max(abs(float(size[0])), 60.0)
        default = min(LINEAR_DEFAULT_TRAVEL_MM[1], max(60.0, span * 0.5 - 40.0))
        low = -default if travel_min is None else float(travel_min)
        high = default if travel_max is None else float(travel_max)
        spec["travel_min"] = low
        spec["travel_max"] = high
        spec["axis"] = [1.0, 0.0, 0.0]
    return spec
