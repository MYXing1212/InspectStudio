# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Surface coverage probes derived from the part mesh.

Why this module exists
----------------------
The inspection targets describe *what* has to be measured, but a sparse target
list (the Studio default samples 48 points) samples the part by area: large
flat faces get many points while narrow rims, hole borders and panel edges get
almost none.  A planner that only certifies the 48 targets stops as soon as
they are covered and leaves those border strips unscanned even though the
sensor can see them from a nearby broad viewpoint.

This module turns the inspected part mesh into a compact, spatially spread set
of surface probes that the planner can use as auxiliary coverage goals: the
points are farthest-point sampled from a dense pool (mesh vertices, edge
midpoints and area-uniform interior samples) over the mesh faces that face the
same side as the inspection targets (outward normals aligned with a target
normal), so both large faces and rims/hole borders are represented.  Their
normals are smoothed, welded vertex normals — the same convention the Studio
coverage overlay evaluates — so a rim probe is only marked covered by a pose
that genuinely sees that rim at an admissible incidence angle.
It is pure NumPy and knows nothing about a specific robot, scanner or part.

The probes are *planning* goals only: they never enter the inspection report
or the target coverage metric.
"""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

__all__ = ["build_surface_probes"]

#: Fraction of the default probe pool that is drawn area-uniformly; the rest
#: of the pool is mesh vertices and edge midpoints (rims, hole borders), so
#: farthest-point sampling can pick those extreme features too.
_POOL_UNIFORM_PER_PROBE = 12
_MIN_POOL_UNIFORM = 1024


def _face_geometry(points: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns ``(valid, unit_normals, areas)`` for every triangle."""
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    cross = np.cross(b - a, c - a)
    norm = np.linalg.norm(cross, axis=1)
    valid = norm > 1e-12
    normals = np.zeros_like(cross, dtype=float)
    normals[valid] = cross[valid] / norm[valid, None]
    return valid, normals, 0.5 * norm


def _signed_volume(points: np.ndarray, faces: np.ndarray) -> float:
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0


def _vertex_normals(
    points: np.ndarray, faces: np.ndarray, face_normals: np.ndarray, valid: np.ndarray,
    face_areas: np.ndarray, orientation: float, tolerance: float = 1e-4,
) -> np.ndarray:
    """Area-weighted smoothed vertex normals, oriented outward as the faces.

    Coincident vertices are welded first: a CAD export often duplicates a
    boundary vertex for the flat face and for the adjacent return flange, and
    smoothing only within each disconnected copy would give a flat face no
    tilted rim normals at all.  The coverage overlay welds the same way, so
    the probes carry the same rim normals the overlay evaluates.
    """
    if len(points):
        quantized = np.round(points / max(float(tolerance), 1e-9)).astype(np.int64)
        _unique, welded = np.unique(quantized, axis=0, return_inverse=True)
        welded = welded.reshape(-1)
    else:
        welded = np.zeros(0, dtype=np.int64)
    welded_count = int(welded.max()) + 1 if len(welded) else 0
    accumulated = np.zeros((welded_count, 3), dtype=float)
    contribution = (face_normals * face_areas[:, None] * orientation)[valid]
    welded_faces = welded[faces[valid]]
    for corner in range(3):
        np.add.at(accumulated, welded_faces[:, corner], contribution)
    lengths = np.linalg.norm(accumulated, axis=1, keepdims=True)
    accumulated = np.where(
        lengths > 1e-12, accumulated / np.maximum(lengths, 1e-12), 0.0
    )
    return accumulated[welded] if welded_count else np.zeros_like(points)


def _orientation_sign(points: np.ndarray, faces: np.ndarray, face_normals: np.ndarray,
                      valid: np.ndarray, face_areas: np.ndarray,
                      target_normals: np.ndarray, min_alignment: float) -> float:
    """Sign flipping raw face normals toward the target-facing hemisphere.

    Closed meshes use the signed volume; open sheets pick the global sign
    whose target-aligned area is larger.
    """
    volume = _signed_volume(points, faces)
    sign = 1.0 if volume >= 0.0 else -1.0
    if abs(volume) > 1e-9:
        return sign
    normalized = _normalized(target_normals)
    orientation = face_normals * sign
    plus = valid & (np.max(orientation @ normalized.T, axis=1) >= float(min_alignment))
    minus = valid & (np.max((-orientation) @ normalized.T, axis=1) >= float(min_alignment))
    if float(face_areas[minus].sum()) > float(face_areas[plus].sum()):
        return -sign
    return sign


def _normalized(values: np.ndarray) -> np.ndarray:
    norm = np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
    return values / norm


def _farthest_point_indices(coordinates: np.ndarray, count: int) -> np.ndarray:
    """Deterministic farthest-point sampling (starts farthest from centroid)."""
    if count <= 0 or len(coordinates) == 0:
        return np.zeros(0, dtype=np.int64)
    count = min(int(count), len(coordinates))
    centroid = coordinates.mean(axis=0)
    distances = np.einsum("ij,ij->i", coordinates - centroid, coordinates - centroid)
    first = int(np.argmax(distances))
    chosen = [first]
    nearest = np.einsum(
        "ij,ij->i", coordinates - coordinates[first], coordinates - coordinates[first]
    )
    while len(chosen) < count:
        index = int(np.argmax(nearest))
        if float(nearest[index]) <= 1e-18:
            # Every remaining coordinate coincides with a chosen one.
            break
        chosen.append(index)
        delta = coordinates - coordinates[index]
        nearest = np.minimum(nearest, np.einsum("ij,ij->i", delta, delta))
    return np.asarray(chosen, dtype=np.int64)


def build_surface_probes(
    vertices: Any,
    triangles: Any,
    target_positions: Any,
    target_normals: Any,
    *,
    max_points: int = 96,
    min_alignment: float = 0.5,
    seed: int = 0x5A17C0DE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns ``(positions, normals)`` of at most ``max_points`` surface probes.

    Probes are farthest-point sampled from a pool made of the mesh vertices,
    edge midpoints and area-uniform interior samples on the faces whose
    outward normal faces the inspection targets.  Their normals are smoothed
    vertex normals (area-weighted across incident faces), the same convention
    the Studio coverage overlay uses: a rim vertex shared with a return flange
    carries a tilted normal, so a plan only lights it up when a station views
    that rim obliquely.  Using raw face normals would mark the rim as "seen"
    from a straight-on frontal pose that the overlay scores as too oblique.

    Args:
        vertices: ``(n, 3)`` mesh vertices in millimetres.
        triangles: ``(m, 3)`` triangle indices.
        target_positions: Target sample positions (kept for signature symmetry;
            the inspected side is defined by ``target_normals``).
        target_normals: Target sample normals.
        max_points: Maximum number of probes.
        min_alignment: Cosine threshold between a face/vertex normal and the
            best matching target normal for the probe to be in scope.
        seed: RNG seed for the auxiliary uniform pool (deterministic).

    Returns:
        ``positions`` ``(k, 3)`` float array and unit ``normals`` ``(k, 3)``.
    """
    del target_positions
    empty = (np.zeros((0, 3), dtype=float), np.zeros((0, 3), dtype=float))
    if vertices is None or triangles is None or target_normals is None:
        return empty
    points = np.asarray(vertices, dtype=float).reshape(-1, 3)
    faces = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    normals_in = np.asarray(target_normals, dtype=float).reshape(-1, 3)
    if not len(points) or not len(faces) or not len(normals_in) or int(max_points) <= 0:
        return empty
    normalized_in = _normalized(normals_in)
    valid, face_normals, face_areas = _face_geometry(points, faces)
    if not bool(valid.any()):
        return empty
    orientation = _orientation_sign(
        points, faces, face_normals, valid, face_areas, normalized_in, float(min_alignment)
    )
    oriented = face_normals * orientation
    face_align = np.max(oriented @ normalized_in.T, axis=1)
    eligible = valid & (face_align >= float(min_alignment))
    if not bool(eligible.any()):
        return empty
    vertex_normals = _vertex_normals(
        points, faces, face_normals, valid, face_areas, orientation
    )
    vertex_align = np.max(vertex_normals @ normalized_in.T, axis=1)
    pool_points = []
    pool_normals = []
    # 1. Surface vertices with smoothed normals (rim/hole-border probes carry
    #    the tilted normal that makes frontal views fail the incidence gate).
    vertex_ids = np.unique(faces[eligible])
    vertex_ids = vertex_ids[vertex_align[vertex_ids] >= float(min_alignment) - 1e-9]
    if len(vertex_ids):
        pool_points.append(points[vertex_ids])
        pool_normals.append(vertex_normals[vertex_ids])
    # 2. Edge midpoints of in-scope faces (interpolated smoothed normals).
    face_ids = np.flatnonzero(eligible)
    rng = np.random.default_rng(int(seed))
    midpoint_positions = []
    midpoint_normals = []
    seen_midpoints = set()
    for index in face_ids:
        face = faces[int(index)]
        for corner in range(3):
            left, right = int(face[corner]), int(face[(corner + 1) % 3])
            midpoint = 0.5 * (points[left] + points[right])
            key = (
                round(float(midpoint[0]), 3),
                round(float(midpoint[1]), 3),
                round(float(midpoint[2]), 3),
            )
            if key in seen_midpoints:
                continue
            seen_midpoints.add(key)
            normal = vertex_normals[left] + vertex_normals[right]
            length = float(np.linalg.norm(normal))
            if length <= 1e-12:
                continue
            normal = normal / length
            if float(np.max(normal @ normalized_in.T)) < float(min_alignment) - 1e-9:
                continue
            midpoint_positions.append(midpoint)
            midpoint_normals.append(normal)
    if midpoint_positions:
        pool_points.append(np.asarray(midpoint_positions, dtype=float))
        pool_normals.append(np.asarray(midpoint_normals, dtype=float))
    # 3. Area-uniform interior samples (dense pool for even spacing).
    uniform_count = max(_MIN_POOL_UNIFORM, int(max_points) * _POOL_UNIFORM_PER_PROBE)
    face_areas_eligible = face_areas[face_ids]
    total_area = float(face_areas_eligible.sum())
    if total_area > 1e-12:
        cumulative = np.cumsum(face_areas_eligible)
        positions = (
            (np.arange(uniform_count) + rng.uniform(size=uniform_count))
            / uniform_count
            * total_area
        )
        slots = np.minimum(len(face_ids) - 1, np.searchsorted(cumulative, positions))
        interior_positions = []
        interior_normals = []
        for slot in slots:
            face = faces[int(face_ids[int(slot)])]
            r1 = float(np.sqrt(rng.uniform()))
            r2 = float(rng.uniform())
            point = (
                (1.0 - r1) * points[face[0]]
                + r1 * (1.0 - r2) * points[face[1]]
                + r1 * r2 * points[face[2]]
            )
            interior_positions.append(point)
            interior_normals.append(oriented[int(face_ids[int(slot)])])
        if interior_positions:
            pool_points.append(np.asarray(interior_positions, dtype=float))
            pool_normals.append(np.asarray(interior_normals, dtype=float))
    if not pool_points:
        return empty
    pool = np.vstack(pool_points)
    pool_normals_arr = np.vstack(pool_normals)
    chosen = _farthest_point_indices(pool, int(max_points))
    if not len(chosen):
        return empty
    return pool[chosen].copy(), pool_normals_arr[chosen].copy()
