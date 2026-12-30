# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CAD feature extraction for feature-oriented viewpoint planning.

Turns an imported CAD part into a deterministic list of measurement features
(holes, slots, rectangular cut-outs, openings) so the operator can review the
feature list and pick which ones the FMQ planner should measure.

Two extraction paths, matching the two import paths of
:mod:`sim.scene_builder`:

* **STEP / IGES (exact B-rep)** -- planar faces are read through OCP/OCCT.
  Every inner wire of a planar face is a candidate feature contour; the outer
  wire is the face boundary.  Ring edges are sampled from their exact curve
  (line / circle / B-spline) and chained into a closed polygon.
* **STL / PLY / OBJ (triangle mesh)** -- planar regions are grown on the
  welded mesh by normal and plane-offset agreement; their boundary edges form
  closed loops.  Inner loops are the features, mirroring the B-rep result.

Features that appear on two opposite faces of a through-hole / through-slot
are merged by a geometric dedupe (parallel normals, same projected centre,
same area).  Each feature carries an ordered contour (resampled to at most
``max_points`` points), its plane normal, centre, area and a shape kind.

Pure NumPy; OCP is imported lazily only for STEP/IGES.  Nothing here touches
the C++ contract or the planner JSON layout.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from sim.scene_builder import SceneBuilder, _native_stdout_to_stderr

__all__ = [
    "CadFeatureError",
    "FEATURE_KINDS",
    "FEATURE_KIND_LABELS",
    "DEFAULT_MAX_FEATURE_POINTS",
    "DEFAULT_MAX_FEATURES",
    "extract_features",
    "feature_regions",
    "feature_kind_counts",
    "extract_brep_features",
    "extract_mesh_features",
]

#: Maximum contour points kept per feature (matches feature_viewpoint default).
DEFAULT_MAX_FEATURE_POINTS = 64
#: Maximum number of features returned (largest areas first).
DEFAULT_MAX_FEATURES = 128

_BREP_FORMATS = {"STEP", "STP", "IGES", "IGS"}
_MESH_FORMATS = {"STL", "PLY", "OBJ"}

#: Feature kind ids and their user-facing Chinese labels.
FEATURE_KINDS = ("hole", "slot", "rect", "aperture", "contour")
FEATURE_KIND_LABELS: Dict[str, str] = {
    "hole": "圆孔",
    "slot": "腰形槽",
    "rect": "矩形槽",
    "aperture": "开口",
    "contour": "轮廓",
}


class CadFeatureError(ValueError):
    """Raised for unreadable CAD input or unsupported geometry formats."""


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------
def _normalize(vector: np.ndarray, fallback: Optional[np.ndarray] = None) -> np.ndarray:
    value = np.asarray(vector, dtype=float).reshape(3)
    length = float(np.linalg.norm(value))
    if length < 1e-12:
        if fallback is not None:
            return np.asarray(fallback, dtype=float)
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return value / length


def _plane_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Right-handed orthonormal (u, v) in the plane for a unit normal."""
    n = _normalize(normal)
    helper = (
        np.array([0.0, 0.0, 1.0], dtype=float)
        if abs(float(n[2])) < 0.9
        else np.array([0.0, 1.0, 0.0], dtype=float)
    )
    u = np.cross(n, helper)
    length = float(np.linalg.norm(u))
    if length < 1e-12:
        u = np.cross(n, np.array([1.0, 0.0, 0.0], dtype=float))
        length = float(np.linalg.norm(u)) or 1.0
    u = u / length
    v = np.cross(n, u)
    return u, v


def _clean_ring(points: Any, tolerance: float) -> np.ndarray:
    """Drops consecutive duplicate points (including the closing duplicate)."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(pts) < 2:
        return pts
    eps = max(1e-9, float(tolerance) * 0.5)
    kept = [0]
    for index in range(1, len(pts)):
        if float(np.linalg.norm(pts[index] - pts[kept[-1]])) > eps:
            kept.append(index)
    ring = pts[kept]
    if len(ring) > 1 and float(np.linalg.norm(ring[-1] - ring[0])) <= eps:
        ring = ring[:-1]
    return ring


def _ring_area_centroid_2d(uv: np.ndarray) -> Tuple[float, float, float, float]:
    """Signed shoelace area, centroid and orientation sign of a 2D ring."""
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    if len(uv) < 3:
        if len(uv) == 0:
            return 0.0, 0.0, 0.0, 1.0
        return 0.0, float(uv[:, 0].mean()), float(uv[:, 1].mean()), 1.0
    x = uv[:, 0]
    y = uv[:, 1]
    x1 = np.roll(x, -1)
    y1 = np.roll(y, -1)
    cross = x * y1 - x1 * y
    twice = float(cross.sum())
    area = 0.5 * twice
    if abs(twice) < 1e-12:
        return 0.0, float(x.mean()), float(y.mean()), 1.0
    cx = float(((x + x1) * cross).sum() / (3.0 * twice))
    cy = float(((y + y1) * cross).sum() / (3.0 * twice))
    return abs(area), cx, cy, (1.0 if twice >= 0.0 else -1.0)


def _closed_polyline_length(points: np.ndarray) -> float:
    ring = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(ring) < 2:
        return 0.0
    closed = np.vstack([ring, ring[0]])
    return float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())


def _resample_closed_ring(points: Any, max_points: int) -> np.ndarray:
    """Uniform arc-length resampling of a closed ring, canonical start point."""
    ring = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(ring) == 0:
        return np.zeros((0, 3), dtype=float)
    # Deterministic start: the lexicographically largest (x, then y, then z).
    order = np.lexsort((-ring[:, 2], -ring[:, 1], -ring[:, 0]))
    ring = np.roll(ring, -int(order[0]), axis=0)
    if len(ring) < 3:
        return ring
    closed = np.vstack([ring, ring[0]])
    steps = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(steps)))
    total = float(cumulative[-1])
    if total <= 1e-9:
        return ring[:1]
    limit = int(max(3, max_points))
    count = int(min(limit, max(12, math.ceil(total / 3.0))))
    targets = np.linspace(0.0, total, count, endpoint=False)
    index = np.searchsorted(cumulative, targets, side="right") - 1
    index = np.clip(index, 0, len(closed) - 2)
    span = np.maximum(cumulative[index + 1] - cumulative[index], 1e-12)
    fraction = (targets - cumulative[index]) / span
    result = closed[index] + fraction[:, None] * (closed[index + 1] - closed[index])
    if not np.all(np.isfinite(result)):
        return ring
    return result


def _corner_count(points: Any) -> int:
    """Number of sharp turns on a coarse uniform resampling of the ring."""
    ring = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(ring) < 4:
        return 0
    coarse = _resample_closed_ring(ring, 48)
    if len(coarse) < 4:
        return 0
    edges = np.roll(coarse, -1, axis=0) - coarse
    lengths = np.linalg.norm(edges, axis=1)
    valid = lengths > 1e-9
    if int(valid.sum()) < 3:
        return 0
    unit = np.zeros_like(edges)
    unit[valid] = edges[valid] / lengths[valid, None]
    nxt = np.roll(unit, -1, axis=0)
    dots = np.clip(np.einsum("ij,ij->i", unit, nxt), -1.0, 1.0)
    angles = np.arccos(dots)
    threshold = math.radians(35.0)
    return int(np.sum(angles > threshold))


def _convex_hull_2d(uv: np.ndarray) -> np.ndarray:
    """Andrew monotone-chain convex hull of 2D points (CCW, unique)."""
    points = np.unique(np.round(np.asarray(uv, dtype=float).reshape(-1, 2), 9), axis=0)
    if len(points) <= 2:
        return points

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float(
            (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
        )

    lower: List[np.ndarray] = []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    upper: List[np.ndarray] = []
    for point in points[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=float)


def _min_area_rect_2d(uv: np.ndarray) -> Tuple[float, float, float]:
    """Minimum-area bounding rectangle: (long side, short side, fill ratio)."""
    points = np.asarray(uv, dtype=float).reshape(-1, 2)
    hull = _convex_hull_2d(points)
    if len(hull) < 3:
        if len(points) == 0:
            return 0.0, 0.0, 0.0
        width = float(np.ptp(points[:, 0]))
        height = float(np.ptp(points[:, 1]))
        area = 0.5 * width * height
        return max(width, height), min(width, height), area
    best_area = float("inf")
    best_long, best_short = 0.0, 0.0
    for index in range(len(hull)):
        edge = hull[(index + 1) % len(hull)] - hull[index]
        length = float(np.linalg.norm(edge))
        if length < 1e-12:
            continue
        axis_u = edge / length
        axis_v = np.array([-axis_u[1], axis_u[0]], dtype=float)
        along_u = points @ axis_u
        along_v = points @ axis_v
        span_u = float(np.ptp(along_u))
        span_v = float(np.ptp(along_v))
        box_area = span_u * span_v
        if box_area < best_area:
            best_area = box_area
            best_long = max(span_u, span_v)
            best_short = min(span_u, span_v)
    if not math.isfinite(best_area) or best_area <= 1e-12:
        return 0.0, 0.0, 0.0
    return best_long, best_short, best_area


def _classify_feature(
    points: np.ndarray,
    normal: np.ndarray,
    area: float,
    perimeter: float,
) -> Tuple[str, float, float]:
    """Classifies a closed contour; returns ``(kind, long_side, short_side)``."""
    ring = np.asarray(points, dtype=float).reshape(-1, 3)
    u_dir, v_dir = _plane_basis(normal)
    uv = np.stack([ring @ u_dir, ring @ v_dir], axis=1)
    box_long, box_short, box_area = _min_area_rect_2d(uv)
    fill = area / max(box_area, 1e-9)
    aspect = box_long / max(box_short, 1e-9)
    circularity = 4.0 * math.pi * area / max(perimeter * perimeter, 1e-12)
    corners = _corner_count(ring)
    if circularity >= 0.90 and aspect <= 1.2 and fill <= 0.88:
        kind = "hole"
    elif corners == 4 and fill >= 0.88:
        kind = "aperture" if area >= 20000.0 else "rect"
    elif aspect >= 1.25 and 0.76 <= fill <= 0.985:
        kind = "slot"
    elif area >= 5000.0 or (aspect <= 1.4 and fill >= 0.82):
        kind = "aperture"
    else:
        kind = "contour"
    return kind, float(box_long), float(box_short)


def _finalize_candidates(
    candidates: List[Dict[str, Any]],
    *,
    max_points: int,
    max_features: int,
    normal_tolerance_deg: float,
    translation: Sequence[float],
    source: str,
) -> List[Dict[str, Any]]:
    """Deduplicates, classifies, resamples and numbers feature candidates."""
    normal_floor = math.cos(math.radians(float(normal_tolerance_deg)))
    ordered = sorted(
        candidates,
        key=lambda item: (
            -float(item["area"]),
            round(float(item["center"][0]), 6),
            round(float(item["center"][1]), 6),
            round(float(item["center"][2]), 6),
        ),
    )
    kept: List[Dict[str, Any]] = []
    for candidate in ordered:
        normal = _normalize(np.asarray(candidate["normal"], dtype=float))
        center = np.asarray(candidate["center"], dtype=float).reshape(3)
        area = float(candidate["area"])
        duplicate = False
        for existing in kept:
            other_normal = existing["_normal"]
            if abs(float(np.dot(normal, other_normal))) < normal_floor:
                continue
            delta = center - existing["_center"]
            radial = delta - float(np.dot(delta, other_normal)) * other_normal
            if float(np.linalg.norm(radial)) > 0.5:
                continue
            base = max(float(existing["area"]), 1e-9)
            if abs(area - float(existing["area"])) / base <= 0.03:
                duplicate = True
                break
        if duplicate:
            continue
        points = _resample_closed_ring(candidate["points"], max_points)
        if len(points) < 3:
            continue
        perimeter = _closed_polyline_length(points)
        if candidate.get("perimeter") is not None:
            perimeter = float(candidate["perimeter"])
        kept.append(
            {
                "_normal": normal,
                "_center": center,
                "points": points,
                "area": area,
                "perimeter": perimeter,
                "normal": normal,
                "center": center,
                "source": source,
                "source_index": int(candidate.get("source_index", -1)),
                "size_mm": candidate.get("size_mm"),
                "curve_types": candidate.get("curve_types", ""),
            }
        )
        if len(kept) >= max_features:
            break

    shift = np.asarray(translation, dtype=float).reshape(3)
    features: List[Dict[str, Any]] = []
    for index, item in enumerate(kept, start=1):
        points = np.asarray(item["points"], dtype=float) + shift
        center = np.asarray(item["center"], dtype=float) + shift
        normal = _normalize(item["normal"])
        kind, long_side, short_side = _classify_feature(
            points, normal, float(item["area"]), float(item["perimeter"])
        )
        feature: Dict[str, Any] = {
            "id": f"F{index:03d}",
            "kind": kind,
            "kind_label": FEATURE_KIND_LABELS.get(kind, "轮廓"),
            "center": [round(float(value), 4) for value in center],
            "normal": [round(float(value), 6) for value in normal],
            "area": round(float(item["area"]), 3),
            "perimeter": round(float(item["perimeter"]), 3),
            "size_mm": [round(long_side, 3), round(short_side, 3)],
            "points": [
                [round(float(value), 4) for value in point] for point in points
            ],
            "point_count": int(len(points)),
            "closed": True,
            "source": str(item.get("source", "contour")),
            "source_index": int(item.get("source_index", -1)),
        }
        if kind == "hole":
            feature["diameter_mm"] = round(long_side, 3)
        features.append(feature)
    return features


# ---------------------------------------------------------------------------
# STEP / IGES exact B-rep path
# ---------------------------------------------------------------------------
def _read_brep_shape(path: str) -> Any:
    from OCP.IFSelect import IFSelect_RetDone

    extension = os.path.splitext(path)[1].lstrip(".").upper()
    try:
        with _native_stdout_to_stderr():
            if extension in {"STEP", "STP"}:
                from OCP.STEPControl import STEPControl_Reader

                reader = STEPControl_Reader()
                status = reader.ReadFile(path)
                if status != IFSelect_RetDone:
                    raise CadFeatureError(f"STEP reader rejected {path}: {status}")
                reader.TransferRoots()
                return reader.OneShape()
            if extension in {"IGES", "IGS"}:
                from OCP.IGESControl import IGESControl_Reader

                reader = IGESControl_Reader()
                status = reader.ReadFile(path)
                if status != IFSelect_RetDone:
                    raise CadFeatureError(f"IGES reader rejected {path}: {status}")
                reader.TransferRoots()
                return reader.OneShape()
    except CadFeatureError:
        raise
    except Exception as exc:
        raise CadFeatureError(f"B-rep read failed for {path}: {exc}") from exc
    raise CadFeatureError(f"unsupported B-rep format '.{extension}': {path}")


def _gp_point(value: Any) -> np.ndarray:
    return np.array([float(value.X()), float(value.Y()), float(value.Z())], dtype=float)


def _gp_direction(value: Any) -> np.ndarray:
    return np.array([float(value.X()), float(value.Y()), float(value.Z())], dtype=float)


def _edge_segment(edge: Any) -> Optional[Tuple[np.ndarray, str]]:
    """Samples one B-rep edge into a polyline plus a curve-type code."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line
    from OCP.TopAbs import TopAbs_REVERSED

    try:
        curve = BRepAdaptor_Curve(edge)
        t0 = float(curve.FirstParameter())
        t1 = float(curve.LastParameter())
        if not (math.isfinite(t0) and math.isfinite(t1)):
            return None
        kind = curve.GetType()
        if kind == GeomAbs_Line:
            ts = np.linspace(t0, t1, 2)
            code = "L"
        elif kind == GeomAbs_Circle:
            radius = float(curve.Circle().Radius())
            arc = abs(t1 - t0) * max(radius, 1e-9)
            count = int(min(48, max(6, math.ceil(arc / 0.5))))
            ts = np.linspace(t0, t1, count)
            code = "C"
        else:
            ts = np.linspace(t0, t1, 16)
            code = "X"
        points = np.array(
            [_gp_point(curve.Value(float(parameter))) for parameter in ts],
            dtype=float,
        )
        if edge.Orientation() == TopAbs_REVERSED:
            points = points[::-1]
        return points, code
    except Exception:
        return None


def _loops_from_segments(
    segments: Sequence[Tuple[np.ndarray, str]], join_tolerance: float
) -> List[Tuple[np.ndarray, List[str]]]:
    """Chains edge polylines into closed rings (largest ring first)."""
    remaining = [
        (np.asarray(points, dtype=float).reshape(-1, 3), str(code))
        for points, code in segments
        if len(points) >= 2
    ]
    loops: List[Tuple[np.ndarray, List[str]]] = []
    while remaining:
        points, code = remaining.pop(0)
        if len(points) >= 4 and float(np.linalg.norm(points[0] - points[-1])) <= join_tolerance:
            ring = _clean_ring(points[:-1], join_tolerance)
            if len(ring) >= 3:
                loops.append((ring, [code]))
            continue
        chain = [points]
        codes = [code]
        closed = False
        while True:
            end = chain[-1][-1]
            if len(chain) >= 2 and float(np.linalg.norm(end - chain[0][0])) <= join_tolerance:
                closed = True
                break
            if not remaining:
                break
            best_index = -1
            best_reverse = False
            best_distance = join_tolerance
            for index, (segment, _segment_code) in enumerate(remaining):
                d0 = float(np.linalg.norm(segment[0] - end))
                d1 = float(np.linalg.norm(segment[-1] - end))
                if d0 < best_distance:
                    best_index, best_reverse, best_distance = index, False, d0
                if d1 < best_distance:
                    best_index, best_reverse, best_distance = index, True, d1
            if best_index < 0:
                break
            segment, segment_code = remaining.pop(best_index)
            chain.append(segment[::-1] if best_reverse else segment)
            codes.append(segment_code)
        if not closed:
            end = chain[-1][-1]
            closed = len(chain) >= 2 and float(np.linalg.norm(end - chain[0][0])) <= join_tolerance
        if not closed:
            continue
        merged = np.vstack(chain)
        ring = _clean_ring(merged, join_tolerance)
        if len(ring) >= 3:
            loops.append((ring, codes))
    loops.sort(key=lambda item: -_abs_polygon_area(item[0]))
    return loops


def _abs_polygon_area(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(pts) < 3:
        return 0.0
    origin = pts[0]
    accumulated = np.zeros(3, dtype=float)
    for index in range(1, len(pts) - 1):
        accumulated += np.cross(pts[index] - origin, pts[index + 1] - origin)
    return 0.5 * float(np.linalg.norm(accumulated))


def extract_brep_features(
    path: str,
    *,
    max_points: int = DEFAULT_MAX_FEATURE_POINTS,
    max_features: int = DEFAULT_MAX_FEATURES,
    min_area_mm2: float = 3.0,
    normal_tolerance_deg: float = 1.0,
    translation: Sequence[float] = (0.0, 0.0, 0.0),
) -> List[Dict[str, Any]]:
    """Extracts planar inner-wire features from a STEP/IGES B-rep."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_WIRE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    shape = _read_brep_shape(path)
    candidates: List[Dict[str, Any]] = []
    face_index = -1
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face_s(explorer.Current())
        face_index += 1
        explorer.Next()
        try:
            adaptor = BRepAdaptor_Surface(face, True)
            if adaptor.GetType() != GeomAbs_Plane:
                continue
            plane = adaptor.Plane()
            position = plane.Position()
            origin = _gp_point(position.Location())
            u_dir = _gp_direction(position.XDirection())
            v_dir = _gp_direction(position.YDirection())
            normal = _gp_direction(position.Direction())
            if face.Orientation() == TopAbs_REVERSED:
                normal = -normal
            normal = _normalize(normal)
            u_dir = _normalize(u_dir - normal * float(np.dot(u_dir, normal)))
            v_dir = _normalize(
                v_dir - normal * float(np.dot(v_dir, normal)) - u_dir * float(np.dot(v_dir, u_dir))
            )
            if float(np.linalg.norm(v_dir)) < 1e-9:
                v_dir = np.cross(normal, u_dir)
            props = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, props)
            if float(props.Mass()) < min_area_mm2:
                continue
        except Exception:
            continue

        wire_explorer = TopExp_Explorer(face, TopAbs_WIRE)
        wires: List[Dict[str, Any]] = []
        while wire_explorer.More():
            wire = TopoDS.Wire_s(wire_explorer.Current())
            wire_explorer.Next()
            segments: List[Tuple[np.ndarray, str]] = []
            edge_explorer = TopExp_Explorer(wire, TopAbs_EDGE)
            while edge_explorer.More():
                edge = TopoDS.Edge_s(edge_explorer.Current())
                edge_explorer.Next()
                segment = _edge_segment(edge)
                if segment is not None:
                    segments.append(segment)
            if not segments:
                continue
            loops = _loops_from_segments(segments, join_tolerance=1e-3)
            if not loops:
                continue
            ring, codes = loops[0]
            uv = np.stack(
                [
                    (ring - origin) @ u_dir,
                    (ring - origin) @ v_dir,
                ],
                axis=1,
            )
            area, cx, cy, _orientation = _ring_area_centroid_2d(uv)
            if area <= 0.0:
                continue
            center = origin + cx * u_dir + cy * v_dir
            width = float(np.ptp(uv[:, 0]))
            height = float(np.ptp(uv[:, 1]))
            wires.append(
                {
                    "points": ring,
                    "area": area,
                    "center": center,
                    "size_mm": [max(width, height), min(width, height)],
                    "curve_types": "".join(sorted(set(codes))),
                    "source_index": face_index,
                }
            )
        if len(wires) < 2:
            # Only the outer boundary: no interior feature on this face.
            continue
        wires.sort(key=lambda item: -float(item["area"]))
        outer = wires[0]
        for wire in wires[1:]:
            if float(wire["area"]) < min_area_mm2:
                continue
            if _same_ring_geometry(wire, outer):
                continue
            candidates.append(
                {
                    "points": wire["points"],
                    "normal": normal,
                    "center": wire["center"],
                    "area": wire["area"],
                    "perimeter": _closed_polyline_length(wire["points"]),
                    "size_mm": wire["size_mm"],
                    "curve_types": wire["curve_types"],
                    "source_index": int(wire["source_index"]),
                }
            )
    return _finalize_candidates(
        candidates,
        max_points=max_points,
        max_features=max_features,
        normal_tolerance_deg=normal_tolerance_deg,
        translation=translation,
        source="brep",
    )


def _same_ring_geometry(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """True when two wires share the same centre, area and size."""
    if abs(float(a["area"]) - float(b["area"])) > 1e-6:
        return False
    if float(np.linalg.norm(np.asarray(a["center"]) - np.asarray(b["center"]))) > 1e-4:
        return False
    return True


# ---------------------------------------------------------------------------
# Triangle-mesh planar-region path
# ---------------------------------------------------------------------------
def _ray_hits(
    vertices: np.ndarray,
    triangles: np.ndarray,
    origin: np.ndarray,
    direction: np.ndarray,
    epsilon: float = 1e-4,
) -> bool:
    """Möller–Trumbore ray test against all triangles."""
    if len(triangles) == 0:
        return False
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    edge1 = v1 - v0
    edge2 = v2 - v0
    pvec = np.cross(direction, edge2)
    det = np.einsum("ij,ij->i", edge1, pvec)
    valid = np.abs(det) > 1e-12
    if not bool(np.any(valid)):
        return False
    inv = np.zeros_like(det)
    inv[valid] = 1.0 / det[valid]
    tvec = origin - v0
    u = np.einsum("ij,ij->i", tvec, pvec) * inv
    qvec = np.cross(tvec, edge1)
    v = (qvec @ direction) * inv
    t = np.einsum("ij,ij->i", edge2, qvec) * inv
    hit = (
        valid
        & (u >= -1e-9)
        & (v >= -1e-9)
        & (u + v <= 1.0 + 1e-9)
        & (t > epsilon)
    )
    return bool(np.any(hit))


def _weld_mesh(
    vertices: np.ndarray, triangles: np.ndarray, tolerance: float
) -> Tuple[np.ndarray, np.ndarray]:
    quantized = np.round(vertices / tolerance).astype(np.int64)
    _unique, first_index, inverse = np.unique(
        quantized, axis=0, return_index=True, return_inverse=True
    )
    welded = vertices[first_index]
    remapped = inverse.reshape(-1)[triangles]
    valid = (
        (remapped[:, 0] != remapped[:, 1])
        & (remapped[:, 1] != remapped[:, 2])
        & (remapped[:, 0] != remapped[:, 2])
    )
    remapped = remapped[valid]
    if len(remapped) == 0:
        return welded, remapped
    keys = np.sort(remapped, axis=1)
    _unique_keys, keep = np.unique(keys, axis=0, return_index=True)
    remapped = remapped[np.sort(keep)]
    return welded, remapped


def _component_loops(
    vertices: np.ndarray,
    triangles: np.ndarray,
    edge_faces: Mapping[Tuple[int, int], List[int]],
    component: np.ndarray,
    component_id: int,
    triangle_indices: np.ndarray,
) -> List[np.ndarray]:
    """Boundary loops of one planar triangle region (ordered vertex arrays)."""
    boundary: set = set()
    for triangle_index in triangle_indices:
        a, b, c = (int(value) for value in triangles[triangle_index])
        for first, second in ((a, b), (b, c), (c, a)):
            key = (first, second) if first < second else (second, first)
            neighbors = edge_faces.get(key, [])
            if len(neighbors) == 1 or any(
                int(component[other]) != int(component_id) for other in neighbors
            ):
                boundary.add(key)
    if not boundary:
        return []
    adjacency: Dict[int, List[int]] = {}
    for first, second in boundary:
        adjacency.setdefault(first, []).append(second)
        adjacency.setdefault(second, []).append(first)
    if any(len(neighbors) != 2 for neighbors in adjacency.values()):
        return []
    loops: List[np.ndarray] = []
    used: set = set()
    for start in sorted(adjacency):
        if start in used:
            continue
        loop: List[int] = []
        previous: Optional[int] = None
        current = start
        while True:
            loop.append(current)
            used.add(current)
            candidates = [n for n in adjacency[current] if n != previous]
            if not candidates:
                break
            nxt = candidates[0]
            previous, current = current, nxt
            if current == start:
                break
            if current in used:
                break
        if current == start and len(loop) >= 3:
            loops.append(vertices[np.asarray(loop, dtype=int)])
    return loops


def extract_mesh_features(
    path: str,
    *,
    max_points: int = DEFAULT_MAX_FEATURE_POINTS,
    max_features: int = DEFAULT_MAX_FEATURES,
    min_area_mm2: float = 3.0,
    min_region_area_mm2: float = 20.0,
    planar_tolerance_mm: float = 0.05,
    normal_tolerance_deg: float = 1.0,
    translation: Sequence[float] = (0.0, 0.0, 0.0),
) -> List[Dict[str, Any]]:
    """Extracts planar-region inner loops from a triangle mesh."""
    data = SceneBuilder().load_mesh(path)
    vertices = np.asarray(data.vertices, dtype=float).reshape(-1, 3)
    triangles = np.asarray(data.triangles, dtype=int).reshape(-1, 3)
    if len(vertices) == 0 or len(triangles) == 0:
        return []
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    diagonal = float(np.linalg.norm(high - low))
    weld_tolerance = max(1e-5, diagonal * 1e-6)
    welded, triangles = _weld_mesh(vertices, triangles, weld_tolerance)
    if len(triangles) == 0:
        return []

    corners = welded[triangles]
    raw_normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(raw_normals, axis=1)
    valid_faces = lengths > 1e-12
    normals = np.zeros_like(raw_normals)
    normals[valid_faces] = raw_normals[valid_faces] / lengths[valid_faces, None]
    areas = 0.5 * lengths

    edge_faces: Dict[Tuple[int, int], List[int]] = {}
    for triangle_index, (a, b, c) in enumerate(triangles):
        if not valid_faces[triangle_index]:
            continue
        for first, second in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            key = (first, second) if first < second else (second, first)
            edge_faces.setdefault(key, []).append(triangle_index)

    cosine_limit = math.cos(math.radians(float(normal_tolerance_deg)))
    adjacency: List[List[int]] = [[] for _ in range(len(triangles))]
    for neighbors in edge_faces.values():
        if len(neighbors) != 2:
            continue
        a, b = neighbors
        if not (valid_faces[a] and valid_faces[b]):
            continue
        if float(np.dot(normals[a], normals[b])) < cosine_limit:
            continue
        anchor_a = welded[triangles[a, 0]]
        anchor_b = welded[triangles[b, 0]]
        if abs(float(np.dot(normals[a], anchor_a - anchor_b))) > planar_tolerance_mm:
            continue
        adjacency[a].append(b)
        adjacency[b].append(a)

    component = -np.ones(len(triangles), dtype=int)
    component_groups: List[List[int]] = []
    for seed in range(len(triangles)):
        if component[seed] >= 0 or not valid_faces[seed]:
            continue
        component_id = len(component_groups)
        stack = [seed]
        component[seed] = component_id
        members: List[int] = []
        while stack:
            current = stack.pop()
            members.append(current)
            for neighbor in adjacency[current]:
                if component[neighbor] < 0:
                    component[neighbor] = component_id
                    stack.append(neighbor)
        component_groups.append(members)

    candidates: List[Dict[str, Any]] = []
    for component_id, members in enumerate(component_groups):
        triangle_indices = np.asarray(members, dtype=int)
        if len(triangle_indices) < 2:
            continue
        region_areas = areas[triangle_indices]
        region_area = float(region_areas.sum())
        if region_area < min_region_area_mm2:
            continue
        normal_sum = (normals[triangle_indices] * region_areas[:, None]).sum(axis=0)
        normal = _normalize(normal_sum)
        loops = _component_loops(
            welded, triangles, edge_faces, component, component_id, triangle_indices
        )
        if len(loops) < 2:
            continue
        u_dir, v_dir = _plane_basis(normal)
        projected: List[Tuple[float, np.ndarray, np.ndarray]] = []
        for loop in loops:
            local = loop - loop[0]
            uv = np.stack([local @ u_dir, local @ v_dir], axis=1)
            area, cx, cy, _orientation = _ring_area_centroid_2d(uv)
            projected.append((area, np.array([cx, cy]), loop))
        projected.sort(key=lambda item: -item[0])
        if projected[0][0] <= 0.0:
            continue
        for area, centroid, loop in projected[1:]:
            if area < min_area_mm2:
                continue
            origin_point = loop[0]
            center = origin_point + centroid[0] * u_dir + centroid[1] * v_dir
            if _ray_hits(welded, triangles, center + 1e-3 * normal, normal):
                continue
            local = loop - origin_point
            uv = np.stack([local @ u_dir, local @ v_dir], axis=1)
            width = float(np.ptp(uv[:, 0]))
            height = float(np.ptp(uv[:, 1]))
            candidates.append(
                {
                    "points": loop,
                    "normal": normal,
                    "center": center,
                    "area": float(area),
                    "size_mm": [max(width, height), min(width, height)],
                    "curve_types": "",
                    "source_index": int(component_id),
                }
            )
    return _finalize_candidates(
        candidates,
        max_points=max_points,
        max_features=max_features,
        normal_tolerance_deg=normal_tolerance_deg,
        translation=translation,
        source="mesh",
    )


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------
def extract_features(
    path: str,
    *,
    translation: Optional[Sequence[float]] = None,
    max_points: int = DEFAULT_MAX_FEATURE_POINTS,
    max_features: int = DEFAULT_MAX_FEATURES,
    min_area_mm2: float = 3.0,
) -> List[Dict[str, Any]]:
    """Extracts the full feature list of a CAD file (STEP/IGES/STL/PLY/OBJ).

    Returns feature dictionaries ordered by descending area with stable ids
    ``F001``...  Coordinates are in the CAD file frame plus ``translation``
    (the import offset applied by the workspace).
    """
    if not isinstance(path, (str, os.PathLike)):
        raise CadFeatureError("path must be a string")
    text = os.fspath(path)
    if not os.path.isfile(text):
        raise CadFeatureError(f"CAD file not found: {text}")
    if not isinstance(max_points, (int, np.integer)) or int(max_points) < 3:
        raise CadFeatureError("max_points must be an integer >= 3")
    if not isinstance(max_features, (int, np.integer)) or int(max_features) < 1:
        raise CadFeatureError("max_features must be an integer >= 1")
    if not math.isfinite(float(min_area_mm2)) or float(min_area_mm2) < 0.0:
        raise CadFeatureError("min_area_mm2 must be non-negative and finite")
    offset = (
        np.zeros(3, dtype=float)
        if translation is None
        else np.asarray(translation, dtype=float).reshape(3)
    )
    if not np.all(np.isfinite(offset)):
        raise CadFeatureError("translation must be finite")
    extension = os.path.splitext(text)[1].lstrip(".").upper()
    if extension in _BREP_FORMATS:
        return extract_brep_features(
            text,
            max_points=int(max_points),
            max_features=int(max_features),
            min_area_mm2=float(min_area_mm2),
            translation=offset,
        )
    if extension in _MESH_FORMATS:
        return extract_mesh_features(
            text,
            max_points=int(max_points),
            max_features=int(max_features),
            min_area_mm2=float(min_area_mm2),
            translation=offset,
        )
    raise CadFeatureError(f"unsupported CAD feature format '.{extension}': {text}")


def feature_kind_counts(features: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    """Counts features per kind, always including every known kind key."""
    counts: Dict[str, int] = {kind: 0 for kind in FEATURE_KINDS}
    for feature in features or ():
        kind = str(feature.get("kind", "contour"))
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def _matrix_4x4(transform: Any) -> np.ndarray:
    matrix = np.asarray(transform, dtype=float)
    if matrix.shape == (3, 4):
        result = np.eye(4, dtype=float)
        result[:3, :4] = matrix
        return result
    if matrix.shape != (4, 4):
        raise CadFeatureError("transform must be a 4x4 or 4x3 matrix")
    if not np.all(np.isfinite(matrix)):
        raise CadFeatureError("transform must be finite")
    return matrix


def feature_regions(
    features: Iterable[Any],
    *,
    transform: Any = None,
    depth_threshold_mm: float = 0.0,
    max_points: Optional[int] = None,
) -> List[Any]:
    """Builds :class:`sim.feature_viewpoint.FeatureRegion` objects.

    ``transform`` is an optional rigid 4x4 world matrix (workpiece pose /
    turntable) applied to points and normals.  Mappings without points are
    skipped; already-built ``FeatureRegion`` objects pass through unchanged.
    """
    from sim.feature_viewpoint import FeatureRegion

    matrix = np.eye(4, dtype=float) if transform is None else _matrix_4x4(transform)
    rotation = matrix[:3, :3]
    shift = matrix[:3, 3]
    threshold = float(depth_threshold_mm)
    if not math.isfinite(threshold) or threshold < 0.0:
        raise CadFeatureError("depth_threshold_mm must be non-negative and finite")
    limit = None
    if max_points is not None:
        if not isinstance(max_points, (int, np.integer)) or int(max_points) < 3:
            raise CadFeatureError("max_points must be an integer >= 3")
        limit = int(max_points)

    regions: List[Any] = []
    for item in features or ():
        if isinstance(item, FeatureRegion):
            regions.append(item)
            continue
        if not isinstance(item, Mapping):
            continue
        raw_points = item.get("points")
        if raw_points is None:
            raw_points = item.get("vertices")
        if raw_points is None:
            continue
        points = np.asarray(raw_points, dtype=float).reshape(-1, 3)
        if len(points) == 0:
            continue
        raw_normal = item.get("normal")
        raw_normals = item.get("normals")
        if raw_normals is not None:
            normals = np.asarray(raw_normals, dtype=float)
            if normals.ndim == 1:
                normals = normals.reshape(1, 3)
            if len(normals) == 1 and len(points) > 1:
                normals = np.repeat(normals, len(points), axis=0)
            if len(normals) != len(points):
                raise CadFeatureError("feature normals count must match points")
        elif raw_normal is not None:
            single = np.asarray(raw_normal, dtype=float).reshape(1, 3)
            normals = np.repeat(single, len(points), axis=0)
        else:
            raise CadFeatureError("feature mapping needs normal or normals")
        points = points @ rotation.T + shift
        normals = normals @ rotation.T
        if limit is not None and len(points) > limit:
            points = _resample_closed_ring(points, limit)
            single_normal = normals[0]
            normals = np.repeat(single_normal.reshape(1, 3), len(points), axis=0)
        regions.append(
            FeatureRegion(
                points=points,
                normals=normals,
                inward_normals=None,
                feature_id=str(item.get("id", item.get("feature_id", ""))),
                kind=str(item.get("kind", "contour")),
                closed=bool(item.get("closed", True)),
                depth_threshold_mm=threshold,
            )
        )
    return regions
