"""Live "what can the scanner still measure?" overlay for the studio viewport.

The operator needs to see, for the *current* tool pose, which part of the
workpiece surface is inside the structured-light sensor's measurement volume
and which part is not.  This module owns that answer; the GUI only uploads the
resulting per-vertex colours and paints the HUD text.

Why the verdict comes from the kernel
-------------------------------------
The mask is produced by the kernel's own ``SensorModel.is_measurable`` (the
same predicate the planner's coverage evaluator uses), never by a Python
re-implementation of the FOV/DOF/incidence box.  A second implementation would
drift from the planner the first time a sensor parameter changed, and the
overlay would then advertise regions the plan does not count.  The only thing
added here is *self-occlusion*, which the single-point kernel predicate cannot
know about (it takes no scene): a CPU depth buffer rendered from the sensor
pose rejects surface points hidden behind nearer material.

Axis convention (important)
---------------------------
The structured-light sensor model looks along its **local +Z** (kernel:
``depth = p_sensor.z()``).  That is *not* the camera preview convention in
:mod:`sim.camera_sim`, which looks along local -Z (``depth = -p_sensor.z()``).
Both conventions are in use in this repository for good reasons -- the previews
show a camera, the sensor measures something else -- so the depth buffer here
is rasterised in the sensor convention rather than reusing the camera one.

Costs (measured on the reference cell, RTX 4070 Ti SUPER host)
-------------------------------------------------------------
``is_measurable`` costs ~1.8 us per point, so the sample budget is capped at
:data:`MAX_SAMPLES`; a 4.7 k-vertex part is ~10 ms for the kernel pass plus the
back-face cull, which the GUI throttles so a joint drag stays interactive.

The *exact* occlusion pass used to be a different story: a 240x160 depth
buffer over 2748 triangles rasterised in ~103 ms (the hot spot was one
``np.meshgrid`` per triangle), far too slow to run per frame.  It now casts
one ray per pixel through Open3D's multi-threaded Embree scene (~3 ms on the
same part), with the original NumPy edge-function rasteriser kept as the
fallback for missing raycasting or near-plane geometry; it is still a second
tier that only runs once the pose has settled -- see ``_SCAN_SETTLE_S`` in
the GUI.  The raycast backend is fast enough for much larger meshes (see
:data:`RAYCAST_TRIANGLE_LIMIT`); only when it is unavailable does
:data:`DEPTH_TRIANGLE_LIMIT` apply and the result gets labelled as an
approximation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "COLOR_CURRENT",
    "COLOR_PLAYED",
    "COLOR_SCANNABLE",
    "COLOR_UNSCANNABLE",
    "DEPTH_TRIANGLE_LIMIT",
    "MAX_SAMPLES",
    "RAYCAST_TRIANGLE_LIMIT",
    "REFINE_MAX_VERTICES",
    "REFINE_MIN_EDGE_MM",
    "REFINE_TARGET_DIVISOR",
    "REASON_COLORS",
    "REASON_CODES",
    "ProbeSet",
    "ScanOverlay",
    "ScanResult",
    "SensorGeometry",
    "build_probe_set",
    "evaluate_coverage",
    "rasterise_depth",
    "replay_vertex_colors",
    "sensor_geometry",
    "vertex_colors",
    "vertex_colors_by_reason",
]

#: Amber for "measurable from here".  Calibrated against *rendered pixels*, not
#: against the numbers below: Filament's tone map plus the studio's own (fairly
#: strong, whitish) scene lighting flatten saturation hard, and the white
#: ambient is a floor the surface cannot render below (~96 in every channel).
#: Measured on the reference cell at the reference part pose:
#:
#: ====== ====================== ============================ ===============
#: input  rendered mean          vs slate baseline (96,105,122) verdict
#: ====== ====================== ============================ ===============
#: green  (0.00, 0.90, 0.10)     (100,168,123)  +68 G          unmistakable
#: ----   (0.55, 0.16, 0.00)     (140,112,102)  +44 R          too dull, reads
#:                                                             as "warm grey"
#: amber  (1.00, 0.14, 0.00)     (163,111,104)  +67 R -18 B    readable orange
#: ====== ====================== ============================ ===============
#:
#: Green is the yardstick: anything that does not separate from the slate
#: baseline by ~60 output levels on its dominant channel is not readable in the
#: viewport. Red is the only lever here (green/blue inputs only add white), and
#: it is pinned at 1.0 because the tone map compresses ~0.45 units of red input
#: to ~1 output level -- past 1.0 there is nothing left to spend.
COLOR_SCANNABLE: Tuple[float, float, float] = (1.00, 0.14, 0.00)
#: Neutral surface tone for "not measurable from here".  It is the same
#: light-grey the workpiece itself is drawn with (``visualizer.COLOR_WORKPIECE``)
#: so unobserved surface does not read as a highlight at all: the scan layer
#: may only make measurable regions stand out in amber.
COLOR_UNSCANNABLE: Tuple[float, float, float] = (0.78, 0.78, 0.80)

#: Trajectory-replay highlight palette.  Same semantics as the coverage card:
#: cyan = surface measured by already-played trajectory points, orange = surface
#: measured by the active (current) trajectory point.  Both are separate from
#: the live amber (``COLOR_SCANNABLE``) so "what the current manual pose sees"
#: and "what the played trajectory has covered" never read as the same layer.
COLOR_PLAYED: Tuple[float, float, float] = (0.05, 0.72, 0.90)
COLOR_CURRENT: Tuple[float, float, float] = (1.00, 0.48, 0.06)

# ---------------------------------------------------------------------------
# Reason-coded palette (score panel: "按原因着色")
# ---------------------------------------------------------------------------
#: Why a sample was rejected, as a small integer per vertex.  Six buckets is
#: what an operator can tell apart on a shaded body; the eleven kernel codes map
#: onto them 1:1 or many:1 (:data:`REASON_CODES`), so the palette can never
#: grow a seventh colour without a deliberate edit here.
#:
#: ``0`` covered / ``1`` out of FOV / ``2`` out of depth / ``3`` too oblique /
#: ``4`` occluded / ``5`` imaging quality / ``6`` unmapped kernel reason /
#: ``255`` no probe (a strided mesh left this vertex unsampled).
COVERED_CODE = 0
FOV_CODE = 1
DOF_CODE = 2
INCIDENCE_CODE = 3
OCCLUDED_CODE = 4
QUALITY_CODE = 5
OTHER_CODE = 6
UNSAMPLED_CODE = 255

#: Kernel reason string -> bucket code.  A code that is not listed here lands in
#: ``OTHER_CODE`` and is still counted, so a new kernel reason shows up as
#: "其它" instead of vanishing from the histogram.
REASON_CODES: Dict[str, int] = {
    "out_of_fov": FOV_CODE,
    "behind_sensor": FOV_CODE,
    "projector_outside_fov": FOV_CODE,
    "projector_out_of_fov": FOV_CODE,
    "out_of_dof": DOF_CODE,
    "below_min_scan_distance": DOF_CODE,
    "incidence": INCIDENCE_CODE,
    "incidence_exceeded": INCIDENCE_CODE,
    "projector_incidence": INCIDENCE_CODE,
    "occluded": OCCLUDED_CODE,
    "projector_shadowed": OCCLUDED_CODE,
    "low_modulation": QUALITY_CODE,
    "low_contrast": QUALITY_CODE,
    "specular_glare": QUALITY_CODE,
    "saturated": QUALITY_CODE,
    "low_quality": QUALITY_CODE,
    "resolution_insufficient": QUALITY_CODE,
}

#: Bucket -> linear vertex colour.  Same constraint as the amber/slate pair
#: above: Filament's tone map plus the studio lighting compress saturation, so
#: each colour spends its budget on one dominant channel and the six are
#: separated by *which* channel moves, not only how far.  Verified against
#: rendered pixels (see the T54 notes): green/red/yellow/purple separate by
#: 55 output levels or more on their dominant channel.
REASON_COLORS: Dict[int, Tuple[float, float, float]] = {
    COVERED_CODE: (0.00, 0.90, 0.10),      # green   -- measurable from here
    FOV_CODE: (0.30, 0.32, 0.36),          # slate   -- outside the field of view
    DOF_CODE: (0.55, 0.12, 0.95),          # purple  -- outside the depth of field
    INCIDENCE_CODE: (0.95, 0.85, 0.05),    # yellow  -- too oblique
    OCCLUDED_CODE: (1.00, 0.06, 0.04),     # red     -- blocked by geometry
    QUALITY_CODE: (1.00, 0.45, 0.00),      # orange  -- imaging quality
    OTHER_CODE: (0.16, 0.18, 0.22),        # near-black -- unmapped reason
    UNSAMPLED_CODE: (0.10, 0.11, 0.14),    # old slate -- not sampled
}

#: Sample budget: 9000 points x 1.8 us ~= 16 ms per evaluation.
MAX_SAMPLES = 9000
#: Below this the mesh is midpoint-subdivided so a 12-triangle placeholder box
#: is not judged from its eight corners alone.
MIN_SAMPLES = 1500
MAX_SUBDIVISIONS = 4

# --- display-surface refinement (visual highlight fidelity) ------------------
#: The preview colours vertices, so coverage resolution is limited by triangle
#: size: the default car-door STL mixes 6 mm detail triangles with 200 mm wide
#: sheets and 840 mm slivers.  A highlight painted from those vertices shows
#: long stretched facets.  ``build_probe_set(refine_surface=True)`` therefore
#: welds duplicated STL vertices and splits the largest triangles along their
#: longest edge, inside a fixed vertex budget, until every face shrinks below
#: the target area.  The work happens once on import; the evaluator then
#: samples the refined display vertices, so the highlight and the mesh agree.
#: Target edge = bbox diagonal / divisor -- 8.9 mm on the 1.07 m door.
#: Finer than the first 13 mm pass: the coloured boundary now moves in steps
#: below 1 % of the part size instead of showing individual facets.
REFINE_TARGET_DIVISOR = 120.0
#: Absolute floor so a tiny part does not refine to sub-millimetre triangles.
REFINE_MIN_EDGE_MM = 2.0
#: Vertex budget for the refined display mesh (~22 k points on the default
#: door).  The evaluator culls back faces before calling the kernel, so only
#: about half of the budget reaches ``is_measurable`` per pose; a 24 k mesh
#: stays in the same per-pose time band as the earlier 12 k mesh.
REFINE_MAX_VERTICES = 24000
#: Safety cap on longest-edge bisection rounds.
REFINE_MAX_ROUNDS = 32
#: Position tolerance for welding duplicated STL vertices (mm).  The finest
#: feature on the default door is 0.2 mm, three orders above this.
WELD_TOLERANCE_MM = 1e-4

#: Occlusion buffer.  Coarse on purpose: it only has to separate "this surface
#: patch is behind that one", not to look like a depth image.
DEPTH_WIDTH = 240
DEPTH_HEIGHT = 160
#: Absorption tolerance in mm, plus a relative term so a 2 m stand-off is not
#: rejected by interpolation error across a large triangle.
DEPTH_TOL_MM = 2.0
DEPTH_TOL_RATIO = 0.012


# ---------------------------------------------------------------------------
# Sensor geometry (projection only -- never the measurability verdict)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SensorGeometry:
    """Pinhole description of the measurement volume, used for projection.

    ``fx``/``fy`` reproduce the kernel's rectangular FOV test exactly:
    ``|x| / z <= tan(fov_w / 2)`` is the same half-plane as ``|u - cx| <= cx``.
    """

    fov_width_deg: float
    fov_height_deg: float
    working_distance_mm: float
    dof_min_mm: float
    dof_max_mm: float

    def intrinsics(self, width: int, height: int) -> Tuple[float, float, float, float]:
        cx = 0.5 * float(width)
        cy = 0.5 * float(height)
        fx = cx / math.tan(math.radians(self.fov_width_deg) * 0.5)
        fy = cy / math.tan(math.radians(self.fov_height_deg) * 0.5)
        return fx, fy, cx, cy


def _finite_positive(value: Any) -> Optional[float]:
    """Returns ``value`` when it is a finite positive number, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        return None
    return number


def sensor_geometry(params: Any) -> Optional[SensorGeometry]:
    """Derives the projection geometry from a kernel sensor-parameter object.

    The area sensor publishes explicit horizontal/vertical FOVs.  The
    multi-line head publishes a frame size instead, so its equivalent FOV is
    derived from ``frame / working_distance``.  Anything unresolvable (missing
    or uncalibrated ``working_distance_mm``) returns ``None``; the caller must
    then report the overlay as unavailable rather than invent a cone.
    """
    fov_w = _finite_positive(getattr(params, "fov_width_deg", None))
    fov_h = _finite_positive(getattr(params, "fov_height_deg", None))
    distance = _finite_positive(getattr(params, "working_distance_mm", None))
    if (fov_w is None or fov_h is None) and distance is not None:
        frame_w = _finite_positive(getattr(params, "frame_width_mm", None))
        frame_h = _finite_positive(getattr(params, "frame_height_mm", None))
        if frame_w is not None and frame_h is not None:
            fov_w = 2.0 * math.degrees(math.atan(0.5 * frame_w / distance))
            fov_h = 2.0 * math.degrees(math.atan(0.5 * frame_h / distance))
    if fov_w is None or fov_h is None or distance is None:
        return None
    if not (0.0 < fov_w < 179.0 and 0.0 < fov_h < 179.0):
        return None
    dof_min = _finite_positive(getattr(params, "dof_min_mm", None))
    dof_max = _finite_positive(getattr(params, "dof_max_mm", None))
    if dof_min is None or dof_max is None or dof_max <= dof_min:
        # A missing depth of field still allows the overlay; the kernel verdict
        # already encodes the real limits.  The numbers only drive the HUD.
        dof_min = dof_min if dof_min is not None else distance * 0.5
        dof_max = dof_max if dof_max is not None else distance * 1.5
        if dof_max <= dof_min:
            dof_max = dof_min * 2.0
    return SensorGeometry(fov_w, fov_h, distance, dof_min, dof_max)


# ---------------------------------------------------------------------------
# Mesh helpers (numpy only: no Open3D, so this is testable head-less)
# ---------------------------------------------------------------------------
def _as_vertices(values: Any) -> np.ndarray:
    return np.asarray(values if values is not None else [], dtype=float).reshape(-1, 3)


def _as_triangles(values: Any) -> np.ndarray:
    return np.asarray(values if values is not None else [], dtype=int).reshape(-1, 3)


def vertex_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals, normalised; degenerate rows become +Z.

    Open3D computes the same quantity for display, but the sampler must not
    depend on the display mesh carrying normals (an imported STL does not).

    Normals follow the triangle winding, so a mesh whose triangles are wound
    clockwise-when-seen-from-outside comes back with every normal pointing
    *into* the solid.  The back-face cull in :func:`evaluate_coverage` would
    then delete exactly the surface facing the scanner and keep the far side --
    the "measurable areas are dark, hidden areas are lit" failure.  Imported
    CAD and hand-built boxes have both shipped with that winding, so the
    orientation is verified here instead of trusted: for a closed mesh the
    signed volume ``sum(v0 . (v1 x v2)) / 6`` is positive exactly when the
    winding is outward, and a negative value flips every normal.
    """
    count = len(vertices)
    normals = np.zeros((count, 3), dtype=float)
    if count == 0 or len(triangles) == 0:
        normals[:, 2] = 1.0
        return normals
    p0 = vertices[triangles[:, 0]]
    p1 = vertices[triangles[:, 1]]
    p2 = vertices[triangles[:, 2]]
    face = np.cross(p1 - p0, p2 - p0)  # magnitude == 2 * triangle area
    for corner in range(3):
        np.add.at(normals, triangles[:, corner], face)
    length = np.linalg.norm(normals, axis=1)
    flat = length < 1e-12
    length[flat] = 1.0
    normals /= length[:, None]
    normals[flat] = (0.0, 0.0, 1.0)
    volume = float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum()) / 6.0
    if volume < 0.0:
        normals = -normals
    return normals


def _subdivide_once(
    vertices: np.ndarray, triangles: np.ndarray, parents: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One midpoint subdivision pass, keeping every sub-triangle's origin.

    Shared edges share their midpoint, so a closed mesh stays closed and the
    sample count stays proportional to area (not to topology).
    """
    points = [np.asarray(row, dtype=float) for row in vertices]
    cache: Dict[Tuple[int, int], int] = {}

    def midpoint(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        found = cache.get(key)
        if found is not None:
            return found
        index = len(points)
        points.append(0.5 * (np.asarray(vertices[key[0]]) + np.asarray(vertices[key[1]])))
        cache[key] = index
        return index

    new_triangles: List[Tuple[int, int, int]] = []
    new_parents: List[int] = []
    for face_index, (a, b, c) in enumerate(triangles):
        ab = midpoint(int(a), int(b))
        bc = midpoint(int(b), int(c))
        ca = midpoint(int(c), int(a))
        for sub in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)):
            new_triangles.append((int(sub[0]), int(sub[1]), int(sub[2])))
            new_parents.append(int(parents[face_index]))
    return (
        np.asarray(points, dtype=float).reshape(-1, 3),
        np.asarray(new_triangles, dtype=int).reshape(-1, 3),
        np.asarray(new_parents, dtype=int),
    )


#: (vertex index pair) for edge columns 0=bc, 1=ca, 2=ab.
_EDGE_CORNERS: Tuple[Tuple[int, int], ...] = ((1, 2), (2, 0), (0, 1))


def _weld_mesh(
    vertices: Any, triangles: Any
) -> Tuple[np.ndarray, np.ndarray]:
    """Merges vertices that share a position (STL ships unshared corners).

    STL stores every triangle with its own three vertices, so the renderer and
    the coverage evaluator see flat shading and discontinuous vertex colours
    even on a smooth sheet.  Welding by position restores shared vertices (and
    lets area-weighted vertex normals shade the surface smoothly) without
    moving any geometry.  Degenerate faces created by the merge are dropped.
    """
    verts = _as_vertices(vertices)
    tris = _as_triangles(triangles)
    if len(verts) == 0 or len(tris) == 0:
        return verts, tris
    keys = np.round(verts / WELD_TOLERANCE_MM).astype(np.int64)
    _, first, inverse = np.unique(
        keys, axis=0, return_index=True, return_inverse=True
    )
    if len(first) == len(verts):
        return verts, tris
    order = np.argsort(first)
    remap = np.empty(len(first), dtype=int)
    remap[order] = np.arange(len(first), dtype=int)
    faces = remap[np.asarray(inverse, dtype=int).reshape(-1)][tris]
    valid = ((faces >= 0) & (faces < len(first))).all(axis=1)
    valid &= (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 2] != faces[:, 0])
    )
    return verts[first[order]], faces[valid]


def _refine_display_mesh(
    vertices: Any,
    triangles: Any,
    *,
    target_edge: float,
    min_vertices: int,
    max_vertices: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Budgeted longest-edge bisection for the coloured display surface.

    Each round splits triangles whose area exceeds the target (the area of an
    equilateral triangle with side ``target_edge``) along their longest edge,
    largest faces first, until the vertex budget is spent or every face is
    below the target.  A shared edge gets exactly one midpoint, so the mesh
    stays watertight (no T-junctions) and the split does not move the surface:
    the area sum is preserved to rounding error.  Longest-edge bisection also
    tends to equalise face shape instead of shaving one corner.

    The first phase (``len(verts) < min_vertices``) grows a coarse placeholder
    mesh up to the sample floor even when its faces are already below target,
    preserving the old guarantee that a 12-triangle box is not judged from its
    eight corners alone.

    Returns ``(vertices, triangles, parents)`` where ``parents[i]`` is the
    index of the input triangle ``triangles[i]`` was cut from.
    """
    verts = np.asarray(vertices, dtype=float).reshape(-1, 3).copy()
    tris = np.asarray(triangles, dtype=int).reshape(-1, 3).copy()
    parents = np.arange(len(tris), dtype=int)
    target_area = 0.4330127018922193 * float(target_edge) ** 2
    rounds = 0
    while (
        rounds < REFINE_MAX_ROUNDS
        and len(verts) < int(max_vertices)
        and len(tris) > 0
    ):
        a = verts[tris[:, 0]]
        b = verts[tris[:, 1]]
        c = verts[tris[:, 2]]
        lengths = np.stack(
            [
                np.linalg.norm(b - c, axis=1),
                np.linalg.norm(c - a, axis=1),
                np.linalg.norm(a - b, axis=1),
            ],
            axis=1,
        )
        areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        split = areas > target_area
        if not bool(np.any(split)) and len(verts) < int(min_vertices):
            # Coarse floor: keep bisecting even when already under target.
            split = np.ones(len(tris), dtype=bool)
        if not bool(np.any(split)):
            break
        edges = np.stack(
            [tris[:, [1, 2]], tris[:, [2, 0]], tris[:, [0, 1]]], axis=1
        )
        longest = np.argmax(lengths, axis=1)
        trigger = np.nonzero(split)[0]
        candidates = np.sort(edges[trigger, longest[trigger]], axis=1)
        order = np.argsort(-areas[trigger], kind="stable")
        candidates = candidates[order]
        stride = len(verts) + 1
        keys = (
            candidates[:, 0].astype(np.int64) * stride
            + candidates[:, 1].astype(np.int64)
        )
        _, first_seen = np.unique(keys, return_index=True)
        candidates = candidates[np.sort(first_seen)]
        budget = int(max_vertices) - len(verts)
        if budget <= 0 or len(candidates) == 0:
            break
        selected = candidates[:budget]
        selected_keys = (
            selected[:, 0].astype(np.int64) * stride
            + selected[:, 1].astype(np.int64)
        )
        sorted_edges = np.sort(edges, axis=2)
        face_keys = (
            sorted_edges[..., 0].astype(np.int64) * stride
            + sorted_edges[..., 1].astype(np.int64)
        )
        selected_mask = np.isin(face_keys, selected_keys)
        cut = selected_mask.any(axis=1)
        if not bool(np.any(cut)):
            break

        # One shared midpoint per selected edge.
        chosen = sorted_edges[selected_mask]
        unique_edges, _ = np.unique(chosen, axis=0, return_inverse=True)
        base = len(verts)
        middles = 0.5 * (verts[unique_edges[:, 0]] + verts[unique_edges[:, 1]])
        verts = np.vstack([verts, middles])
        midpoint = {
            (int(i), int(j)): base + idx
            for idx, (i, j) in enumerate(unique_edges)
        }

        def edge_mid(rows: np.ndarray, i: int, j: int) -> np.ndarray:
            lo = np.minimum(rows[:, i], rows[:, j])
            hi = np.maximum(rows[:, i], rows[:, j])
            return np.fromiter(
                (midpoint[(int(x), int(y))] for x, y in zip(lo, hi)),
                dtype=int,
                count=len(lo),
            )

        new_faces = [tris[~cut]]
        new_parents = [parents[~cut]]
        cut_edges = selected_mask.sum(axis=1)
        for count in (1, 2, 3):
            rows = np.nonzero(cut_edges == count)[0]
            if len(rows) == 0:
                continue
            face_rows = tris[rows]
            mask_rows = selected_mask[rows]
            parent_rows = parents[rows]
            if count == 1:
                for column in range(3):
                    pick = mask_rows[:, column]
                    if not bool(np.any(pick)):
                        continue
                    f = face_rows[pick]
                    p = parent_rows[pick]
                    i, j = _EDGE_CORNERS[column]
                    a = f[:, i]
                    b = f[:, j]
                    c = f[:, 3 - i - j]
                    mid = edge_mid(f, i, j)
                    new_faces.append(np.stack([a, mid, c], axis=1))
                    new_faces.append(np.stack([mid, b, c], axis=1))
                    new_parents.append(p)
                    new_parents.append(p)
            elif count == 2:
                for missing in range(3):
                    pick = ~mask_rows[:, missing]
                    if not bool(np.any(pick)):
                        continue
                    f = face_rows[pick]
                    p = parent_rows[pick]
                    # The two cut edges meet at the vertex opposite the
                    # uncut (missing) edge.  Cyclic order of a face is
                    # 0 -> 1 -> 2, so ``shared`` has neighbours ``next_v``
                    # and ``prev_v`` in that order.
                    first_col, second_col = [
                        column for column in range(3) if column != missing
                    ]
                    shared = next(
                        iter(
                            set(_EDGE_CORNERS[first_col])
                            & set(_EDGE_CORNERS[second_col])
                        )
                    )
                    next_v = (shared + 1) % 3
                    prev_v = (shared + 2) % 3
                    next_col = next(
                        column
                        for column in range(3)
                        if set(_EDGE_CORNERS[column]) == {shared, next_v}
                    )
                    prev_col = next(
                        column
                        for column in range(3)
                        if set(_EDGE_CORNERS[column]) == {shared, prev_v}
                    )
                    vs = f[:, shared]
                    v_next = f[:, next_v]
                    v_prev = f[:, prev_v]
                    m_next = edge_mid(f, *_EDGE_CORNERS[next_col])
                    m_prev = edge_mid(f, *_EDGE_CORNERS[prev_col])
                    # Corner (shared, m_next, m_prev) keeps the face winding;
                    # the remaining quad is next -> prev -> m_prev -> m_next.
                    corner = np.stack([vs, m_next, m_prev], axis=1)
                    # Split the quad along the shorter diagonal to avoid slivers.
                    use_m_next_diag = np.linalg.norm(
                        verts[m_next] - verts[v_prev], axis=1
                    ) <= np.linalg.norm(verts[v_next] - verts[m_prev], axis=1)
                    t1 = np.where(
                        use_m_next_diag[:, None],
                        np.stack([v_next, v_prev, m_next], axis=1),
                        np.stack([v_next, v_prev, m_prev], axis=1),
                    )
                    t2 = np.where(
                        use_m_next_diag[:, None],
                        np.stack([v_prev, m_prev, m_next], axis=1),
                        np.stack([v_next, m_prev, m_next], axis=1),
                    )
                    new_faces.extend([corner, t1, t2])
                    new_parents.extend([p, p, p])
            else:
                f = face_rows
                p = parent_rows
                a, b, c = f[:, 0], f[:, 1], f[:, 2]
                mab = edge_mid(f, 0, 1)
                mbc = edge_mid(f, 1, 2)
                mca = edge_mid(f, 2, 0)
                new_faces.extend(
                    [
                        np.stack([a, mab, mca], axis=1),
                        np.stack([mab, b, mbc], axis=1),
                        np.stack([mca, mbc, c], axis=1),
                        np.stack([mab, mbc, mca], axis=1),
                    ]
                )
                new_parents.extend([p, p, p, p])
        tris = np.concatenate(new_faces, axis=0)
        parents = np.concatenate(new_parents, axis=0)
        rounds += 1
    return verts, tris, parents


@dataclass
class ProbeSet:
    """Surface samples used for one evaluation, plus how to map them back.

    ``mode`` says how :func:`evaluate_coverage` must interpret the samples:

    ``"vertex"``
        Every display vertex is a sample; the verdict is per display vertex.
    ``"subdivided"``
        The display mesh was rebuilt (welded and/or adaptively refined); the
        samples are its vertices and ``refined_vertices`` / ``sub_triangles``
        hold the mesh the GUI must draw.  ``sub_parents`` maps each refined
        triangle back to its source face (diagnostics only).
    ``"strided"``
        The mesh exceeded :data:`MAX_SAMPLES`; a deterministic subset of the
        display vertices is sampled and the rest inherit the average of their
        probed corners.
    """

    points: np.ndarray
    normals: np.ndarray
    mode: str
    vertex_count: int
    triangle_count: int
    probe_indices: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    sub_parents: Optional[np.ndarray] = None
    sub_triangles: Optional[np.ndarray] = None
    #: Set when the mesh was midpoint-subdivided: the refined copy looks
    #: identical (subdivision does not move any surface) but carries enough
    #: vertices to *show* where the coverage boundary is. A 12-triangle box has
    #: four vertices per face, so the colour map alone could never say which
    #: half of a face is inside the measurement volume.
    refined_vertices: Optional[np.ndarray] = None

    @property
    def size(self) -> int:
        return int(len(self.points))

    def display_mesh(self) -> Tuple[np.ndarray, np.ndarray]:
        """``(vertices, triangles)`` the coverage array is indexed by."""
        if self.refined_vertices is not None and self.sub_triangles is not None:
            return self.refined_vertices, self.sub_triangles
        return self.points, np.zeros((0, 3), dtype=int)


def build_probe_set(
    vertices: Any,
    triangles: Any,
    *,
    min_samples: int = MIN_SAMPLES,
    max_samples: int = MAX_SAMPLES,
    refine_surface: bool = False,
) -> ProbeSet:
    """Chooses the cheapest sampling strategy that still resolves the surface.

    ``refine_surface=True`` (used by :class:`ScanOverlay` for the viewport
    highlight) first welds duplicated STL vertices and then refines triangles
    larger than a scale-relative target edge with longest-edge bisection,
    within :data:`REFINE_MAX_VERTICES`.  The refined copy becomes the display
    mesh, so the highlight is painted at a resolution the surface actually has
    instead of stretching across 200 mm faces.  The default ``False`` keeps the
    original sampling contract for callers that evaluate the raw mesh.
    """
    verts = _as_vertices(vertices)
    tris = _as_triangles(triangles)
    count = len(verts)
    if count == 0 or len(tris) == 0:
        return ProbeSet(np.zeros((0, 3)), np.zeros((0, 3)), "empty", count, len(tris))

    if bool(refine_surface) and count <= int(REFINE_MAX_VERTICES):
        welded, welded_tris = _weld_mesh(verts, tris)
        if len(welded) > 0 and len(welded_tris) > 0:
            low, high = welded.min(axis=0), welded.max(axis=0)
            diagonal = float(np.linalg.norm(high - low))
            if not math.isfinite(diagonal) or diagonal <= 0.0:
                target_edge = REFINE_MIN_EDGE_MM
            else:
                target_edge = max(
                    REFINE_MIN_EDGE_MM, diagonal / REFINE_TARGET_DIVISOR
                )
            refined, refined_tris, parents = _refine_display_mesh(
                welded,
                welded_tris,
                target_edge=target_edge,
                min_vertices=int(min_samples),
                max_vertices=int(REFINE_MAX_VERTICES),
            )
            reshaped = (
                len(refined) != count
                or len(refined_tris) != len(tris)
                or not np.array_equal(refined, verts)
                or not np.array_equal(refined_tris, tris)
            )
            if reshaped:
                subdivided = (
                    len(refined) != len(welded)
                    or len(refined_tris) != len(welded_tris)
                )
                return ProbeSet(
                    np.ascontiguousarray(refined, dtype=float),
                    vertex_normals(refined, refined_tris),
                    "subdivided" if subdivided else "vertex",
                    count,
                    len(tris),
                    probe_indices=np.arange(len(refined), dtype=int),
                    sub_parents=parents,
                    sub_triangles=refined_tris,
                    refined_vertices=refined,
                )

    if count > int(max_samples):
        # Large CAD tessellations: sample a deterministic subset.  A stride
        # (rather than a random draw) keeps the result reproducible and spreads
        # the samples over the whole part even when vertex order is block-wise.
        step = int(math.ceil(count / float(max_samples)))
        indices = np.arange(0, count, max(1, step), dtype=int)
        return ProbeSet(
            verts[indices].copy(),
            vertex_normals(verts, tris)[indices].copy(),
            "strided",
            count,
            len(tris),
            probe_indices=indices,
        )

    if count >= int(min_samples):
        return ProbeSet(
            verts.copy(),
            vertex_normals(verts, tris),
            "vertex",
            count,
            len(tris),
            probe_indices=np.arange(count, dtype=int),
        )

    # Too few vertices to trust: a 12-triangle box judged from its 8 corners
    # reports "no coverage" for a pose that clearly covers a whole face.
    refined, refined_tris, parents = verts, tris, np.arange(len(tris), dtype=int)
    rounds = 0
    while len(refined) < int(min_samples) and rounds < MAX_SUBDIVISIONS:
        refined, refined_tris, parents = _subdivide_once(refined, refined_tris, parents)
        rounds += 1
    return ProbeSet(
        refined,
        vertex_normals(refined, refined_tris),
        "subdivided",
        count,
        len(tris),
        sub_parents=parents,
        sub_triangles=refined_tris,
        refined_vertices=refined,
    )


# ---------------------------------------------------------------------------
# Occlusion
# ---------------------------------------------------------------------------
def project(
    points: np.ndarray, pose: np.ndarray, geometry: SensorGeometry, width: int, height: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sensor-convention projection: local +Z forward, +Y up."""
    matrix = np.asarray(pose, dtype=float).reshape(4, 4)
    rotation = matrix[:3, :3]
    origin = matrix[:3, 3]
    camera = (np.asarray(points, dtype=float).reshape(-1, 3) - origin) @ rotation
    depth = camera[:, 2]
    safe = np.where(np.abs(depth) > 1e-9, depth, 1e-9)
    fx, fy, cx, cy = geometry.intrinsics(width, height)
    u = cx + fx * camera[:, 0] / safe
    v = cy - fy * camera[:, 1] / safe
    return u, v, depth


#: Single-entry cache for the raycast scene of the current workpiece layers.
_RAYCAST_SCENE: Dict[str, Any] = {"key": None, "scene": None}
_RAY_GRID_CACHE: Dict[Tuple[float, float, float, float, int, int], np.ndarray] = {}


def _import_raycast() -> Optional[Any]:
    """Returns the ``open3d`` module when its Embree raycasting is usable."""
    try:
        import open3d as o3d
    except Exception:  # pragma: no cover - open3d is a declared dependency
        return None
    geometry = getattr(getattr(o3d, "t", None), "geometry", None)
    if geometry is None or not hasattr(geometry, "RaycastingScene"):
        return None
    return o3d


def _sensor_ray_directions(
    fx: float, fy: float, cx: float, cy: float, width: int, height: int
) -> np.ndarray:
    """Cached ``(height*width, 3)`` sensor-convention ray directions (+Z forward)."""
    key = (round(float(fx), 6), round(float(fy), 6), round(float(cx), 6), round(float(cy), 6), int(width), int(height))
    cached = _RAY_GRID_CACHE.get(key)
    if cached is not None:
        return cached
    us = (np.arange(width, dtype=np.float32) + 0.5 - np.float32(cx)) / np.float32(fx)
    vs = (np.float32(cy) - np.arange(height, dtype=np.float32) - 0.5) / np.float32(fy)
    grid = np.empty((height * width, 3), dtype=np.float32)
    grid[:, 0] = np.broadcast_to(us[None, :], (height, width)).reshape(-1)
    grid[:, 1] = np.broadcast_to(vs[:, None], (height, width)).reshape(-1)
    grid[:, 2] = 1.0
    if len(_RAY_GRID_CACHE) >= 8:
        _RAY_GRID_CACHE.clear()
    _RAY_GRID_CACHE[key] = grid
    return grid


def _raycast_scene(o3d: Any, geometry_list: Sequence[Tuple[Any, Any]]) -> Dict[str, Any]:
    """Builds (once) a combined Embree scene for all mesh layers."""
    arrays: List[Tuple[np.ndarray, np.ndarray]] = []
    keys: List[Tuple[Any, ...]] = []
    for vertices, triangles in geometry_list:
        verts = _as_vertices(vertices)
        tris = _as_triangles(triangles)
        if len(verts) == 0 or len(tris) == 0:
            continue
        arrays.append((verts, tris))
        keys.append((verts.shape, tris.shape, hash(verts.tobytes()), hash(tris.tobytes())))
    if not arrays:
        return {"scene": None, "arrays": arrays}
    key = tuple(keys)
    if _RAYCAST_SCENE["key"] == key:
        return {"scene": _RAYCAST_SCENE["scene"], "arrays": arrays}
    verts_all = np.concatenate([item[0] for item in arrays], axis=0)
    tris_all: List[np.ndarray] = []
    offset = 0
    for verts, tris in arrays:
        tris_all.append(tris + offset)
        offset += len(verts)
    combined = np.concatenate(tris_all, axis=0)
    in_range = ((combined >= 0) & (combined < len(verts_all))).all(axis=1)
    combined = combined[in_range]
    scene = None
    if len(combined):
        mesh = o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(np.ascontiguousarray(verts_all, dtype=np.float32)),
            o3d.core.Tensor(np.ascontiguousarray(combined, dtype=np.int32)),
        )
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(mesh)
    _RAYCAST_SCENE["key"] = key
    _RAYCAST_SCENE["scene"] = scene
    return {"scene": scene, "arrays": arrays}


def _raycast_depth(
    geometry_list: Sequence[Tuple[Any, Any]],
    matrix: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
) -> Optional[np.ndarray]:
    """Exact sensor-convention depth buffer via Open3D's Embree raycasting.

    Rays start at the sensor origin and run along ``(x, y, 1)`` in sensor
    space; the hit parameter is then exactly the local ``z`` (depth), so the
    buffer agrees with :func:`project`.  Returns ``None`` when raycasting is
    unavailable or any vertex sits on/behind the near plane -- the legacy
    edge-function rasteriser then handles that (rare) pose exactly.
    """
    o3d = _import_raycast()
    if o3d is None:
        return None
    built = _raycast_scene(o3d, geometry_list)
    if not built["arrays"]:
        return np.zeros((height, width), dtype=np.float32)
    scene = built["scene"]
    if scene is None:
        return np.zeros((height, width), dtype=np.float32)
    rotation = matrix[:3, :3]
    origin = matrix[:3, 3]
    for verts, _tris in built["arrays"]:
        local_z = ((verts - origin) @ rotation)[:, 2]
        if float(np.min(local_z)) <= 1.0:
            return None
    grid = _sensor_ray_directions(fx, fy, cx, cy, width, height)
    directions = (grid.astype(np.float64) @ rotation.T).astype(np.float32)
    rays = np.empty((len(grid), 6), dtype=np.float32)
    rays[:, :3] = origin.astype(np.float32)
    rays[:, 3:] = directions
    try:
        answer = scene.cast_rays(o3d.core.Tensor(rays))
        t_hit = answer["t_hit"].numpy().reshape(height, width)
    except Exception:  # pragma: no cover - defensive: fall back to NumPy
        return None
    hit = np.isfinite(t_hit) & (t_hit > 1.0)
    buffer = np.zeros((height, width), dtype=np.float32)
    buffer[hit] = t_hit[hit]
    return buffer


def rasterise_depth(
    geometry_list: Sequence[Tuple[Any, Any]],
    pose: np.ndarray,
    sensor: SensorGeometry,
    width: int = DEPTH_WIDTH,
    height: int = DEPTH_HEIGHT,
) -> np.ndarray:
    """Nearest-surface depth buffer from the sensor pose (``0`` = no surface).

    Mirrors the edge-function rasteriser already used by the previews, but in
    the sensor convention, so the buffer and :func:`project` agree pixel for
    pixel.  Everything is clipped to the image: a triangle straddling the
    camera plane is skipped rather than producing garbage.

    The fast path casts one ray per pixel through Open3D's Embree scene
    (multi-threaded C++, ~3 ms instead of ~100 ms for the 2748-triangle
    reference part); the NumPy edge-function rasteriser stays as the exact
    fallback whenever raycasting is unavailable or geometry touches the near
    plane.
    """
    matrix = np.asarray(pose, dtype=float).reshape(4, 4)
    fx, fy, cx, cy = sensor.intrinsics(width, height)
    raycast = _raycast_depth(geometry_list, matrix, fx, fy, cx, cy, width, height)
    if raycast is not None:
        return raycast
    nearest = np.full((height, width), np.inf, dtype=np.float32)
    rotation = matrix[:3, :3]
    origin = matrix[:3, 3]
    for vertices, triangles in geometry_list:
        verts = _as_vertices(vertices)
        tris = _as_triangles(triangles)
        if len(verts) == 0 or len(tris) == 0:
            continue
        camera = (verts - origin) @ rotation
        depth = camera[:, 2]
        safe = np.where(np.abs(depth) > 1e-9, depth, 1e-9)
        u = cx + fx * camera[:, 0] / safe
        v = cy - fy * camera[:, 1] / safe
        for tri in tris:
            ids = (int(tri[0]), int(tri[1]), int(tri[2]))
            if min(ids) < 0 or max(ids) >= len(verts):
                continue
            if depth[ids[0]] <= 1.0 or depth[ids[1]] <= 1.0 or depth[ids[2]] <= 1.0:
                continue
            p0 = (float(u[ids[0]]), float(v[ids[0]]))
            p1 = (float(u[ids[1]]), float(v[ids[1]]))
            p2 = (float(u[ids[2]]), float(v[ids[2]]))
            x0 = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))))
            x1 = min(width - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))))
            y0 = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))))
            y1 = min(height - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))))
            if x1 < x0 or y1 < y0:
                continue
            xs, ys = np.meshgrid(
                np.arange(x0, x1 + 1, dtype=np.float32) + 0.5,
                np.arange(y0, y1 + 1, dtype=np.float32) + 0.5,
            )

            def edge(a: Tuple[float, float], b: Tuple[float, float]) -> np.ndarray:
                return (b[0] - a[0]) * (ys - a[1]) - (b[1] - a[1]) * (xs - a[0])

            area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
            if abs(area) < 1e-9:
                continue
            sign = 1.0 if area > 0.0 else -1.0
            e0, e1, e2 = edge(p0, p1), edge(p1, p2), edge(p2, p0)
            inside = (sign * e0 >= 0) & (sign * e1 >= 0) & (sign * e2 >= 0)
            if not np.any(inside):
                continue
            w0 = sign * e1 / abs(area)
            w1 = sign * e2 / abs(area)
            w2 = sign * e0 / abs(area)
            # Perspective-correct (1/z) interpolation so the occlusion buffer
            # agrees with the projected geometry across large triangles.
            corners = np.array([depth[ids[0]], depth[ids[1]], depth[ids[2]]])
            inv_depth = 1.0 / np.maximum(corners, 1e-6)
            interpolated = (
                1.0 / np.maximum(w0 * inv_depth[0] + w1 * inv_depth[1] + w2 * inv_depth[2], 1e-9)
            ).astype(np.float32)
            block = nearest[y0 : y1 + 1, x0 : x1 + 1]
            np.minimum(block, np.where(inside, interpolated, np.inf), out=block)
    buffer = np.zeros((height, width), dtype=np.float32)
    valid = np.isfinite(nearest)
    buffer[valid] = nearest[valid]
    return buffer


def _occluded(
    points: np.ndarray,
    pose: np.ndarray,
    sensor: SensorGeometry,
    buffer: np.ndarray,
) -> np.ndarray:
    """True where a sample sits measurably behind the nearest surface."""
    height, width = buffer.shape[:2]
    u, v, depth = project(points, pose, sensor, width, height)
    columns = np.floor(u).astype(int)
    rows = np.floor(v).astype(int)
    inside = (
        (depth > 1.0)
        & (columns >= 0)
        & (columns < width)
        & (rows >= 0)
        & (rows < height)
    )
    blocked = np.zeros(len(points), dtype=bool)
    if not np.any(inside):
        return blocked
    seen = buffer[rows[inside], columns[inside]].astype(float)
    tolerance = DEPTH_TOL_MM + DEPTH_TOL_RATIO * np.abs(depth[inside])
    hidden = (seen > 0.0) & (depth[inside] > seen + tolerance)
    blocked[inside] = hidden
    return blocked


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@dataclass
class ScanResult:
    """Per-vertex measurability plus the numbers the HUD reports."""

    coverage: np.ndarray
    ratio: float = 0.0
    covered: int = 0
    total: int = 0
    reasons: Dict[str, int] = field(default_factory=dict)
    available: bool = True
    detail: str = ""
    #: Same indexing as :attr:`coverage`; one :data:`REASON_CODES` bucket per
    #: display vertex.  ``None`` when the sampling mode could not map a verdict
    #: onto a vertex (the overlay then keeps the coverage blend).
    reason_codes: Optional[np.ndarray] = None

    @property
    def percent(self) -> float:
        return 100.0 * float(self.ratio)

    def summary(self) -> str:
        """One-line Chinese summary for the status bar / diagnostics page."""
        if not self.available:
            return f"可扫描区域：不可用（{self.detail or '缺少传感器参数'}）"
        return (
            f"可扫描区域：{self.percent:.1f}% 面积"
            f"（采样 {self.covered}/{self.total}）"
        )


def _unavailable(reason: str, vertex_count: int) -> ScanResult:
    return ScanResult(
        coverage=np.zeros(max(0, int(vertex_count)), dtype=float),
        available=False,
        detail=reason,
    )


def evaluate_coverage(
    probes: ProbeSet,
    surface_vertices: Any,
    surface_triangles: Any,
    sensor: Any,
    pose: Any,
    profile: Any,
    *,
    occluders: Sequence[Tuple[Any, Any]] = (),
    sensor_pose_matrix: Optional[np.ndarray] = None,
    occlusion: bool = True,
    depth_occlusion: bool = False,
) -> ScanResult:
    """Runs the kernel predicate over the probe set and returns per-vertex coverage.

    Args:
        probes: Sampling strategy from :func:`build_probe_set`.
        surface_vertices: Display-mesh vertices (the ones that get coloured).
        surface_triangles: Display-mesh triangles.
        sensor: Kernel ``SensorModel`` (``is_measurable``).
        pose: Kernel ``Pose`` for the current tool frame.
        profile: Kernel ``FidelityProfile`` the view should honour.
        occluders: ``[(vertices, triangles), ...]`` rasterised into the depth
            buffer *in addition to* the workpiece itself.
        sensor_pose_matrix: The 4x4 the pose came from; projection needs the
            matrix, the kernel needs the ``Pose``.
        occlusion: ``False`` disables every occlusion test (comparison mode).
        depth_occlusion: ``True`` adds the exact depth-buffer test on top of
            back-face culling.  It costs ~35 us per triangle, so the GUI only
            runs it once the pose settles; see the module docstring.
    """
    verts = _as_vertices(surface_vertices)
    tris = _as_triangles(surface_triangles)
    # A welded / refined probe set carries the display mesh it was built for;
    # verdicts index that mesh, so coverage, per-face area shares and reason
    # codes must be mapped on it rather than on the raw tessellation.
    display_verts, display_tris = verts, tris
    if probes.refined_vertices is not None and probes.sub_triangles is not None:
        display_verts = _as_vertices(probes.refined_vertices)
        display_tris = _as_triangles(probes.sub_triangles)
    if sensor is None or pose is None:
        return _unavailable("未加载传感器模型", len(display_verts))
    if probes.size == 0:
        return _unavailable("工件网格为空", len(display_verts))

    mask = np.zeros(probes.size, dtype=bool)
    quality = np.zeros(probes.size, dtype=float)
    codes = np.full(probes.size, UNSAMPLED_CODE, dtype=np.uint8)
    reasons: Dict[str, int] = {}
    probe_points = probes.points
    probe_normals = probes.normals
    geometry = sensor_geometry(getattr(sensor, "params", lambda: None)())
    blocked = np.zeros(probes.size, dtype=bool)
    if occlusion:
        # (1) Back-face cull.  The kernel's incidence test uses |cos|, so a
        #     surface whose normal points *away* from the sensor still passes
        #     it; without this every closed mesh would light up on the far
        #     side.  Cheap (one dot product per sample) and exact for convex
        #     regions.
        if sensor_pose_matrix is not None:
            matrix = np.asarray(sensor_pose_matrix, dtype=float).reshape(4, 4)
            to_sensor = matrix[:3, 3][None, :] - probe_points
            facing = np.einsum("ij,ij->i", probe_normals, to_sensor)
            blocked |= facing <= 0.0
        # (2) Depth-buffer test: catches concave self-occlusion (a groove, the
        #     inside of a bore) that the back-face test cannot see.
        if depth_occlusion and geometry is not None and sensor_pose_matrix is not None:
            layers: List[Tuple[Any, Any]] = [(surface_vertices, surface_triangles)]
            layers.extend(occluders)
            buffer = rasterise_depth(layers, sensor_pose_matrix, geometry)
            blocked |= _occluded(probe_points, sensor_pose_matrix, geometry, buffer)

    # (3) Frustum / depth pre-cull for the real area sensor.  Its kernel
    #     predicate rejects depth <= 0, depth outside the DOF and points
    #     outside the rectangular FOV *before* any other check
    #     (SensorModel.cpp), and those three tests depend only on the sensor
    #     params -- not on the fidelity profile or the normals.  A single
    #     station only keeps ~9% of the visible candidates inside the
    #     measurement volume, so doing the tests vectorised here skips ~90%
    #     of the per-point Python -> C++ calls while assigning exactly the
    #     reason the kernel would.  Margins keep boundary points for the
    #     kernel so rounding can never change a verdict.  Stand-in sensors
    #     (tests, legacy models) expose no ``type`` and fall back to the full
    #     loop unchanged.
    prefiltered = np.zeros(probes.size, dtype=bool)
    type_fn = getattr(sensor, "type", None)
    params_fn = getattr(sensor, "params", None)
    if (
        callable(type_fn)
        and callable(params_fn)
        and sensor_pose_matrix is not None
    ):
        try:
            is_area = str(type_fn()) == "SensorType.AREA_STRUCTURED_LIGHT"
        except Exception:  # pragma: no cover - defensive
            is_area = False
        if is_area:
            params = params_fn()
            fov_w = _finite_positive(getattr(params, "fov_width_deg", None))
            fov_h = _finite_positive(getattr(params, "fov_height_deg", None))
            dof_min = _finite_positive(getattr(params, "dof_min_mm", None))
            dof_max = _finite_positive(getattr(params, "dof_max_mm", None))
            if fov_w is not None and fov_h is not None:
                matrix = np.asarray(sensor_pose_matrix, dtype=float).reshape(4, 4)
                rotation = matrix[:3, :3]
                origin = matrix[:3, 3]
                candidates = np.nonzero(~blocked)[0]
                if candidates.size:
                    local = (probe_points[candidates] - origin) @ rotation
                    depth = local[:, 2]
                    behind = depth < -1e-6
                    if behind.any():
                        codes[candidates[behind]] = np.uint8(
                            REASON_CODES.get("behind_sensor", OTHER_CODE)
                        )
                        reasons["behind_sensor"] = (
                            reasons.get("behind_sensor", 0) + int(behind.sum())
                        )
                        prefiltered[candidates[behind]] = True
                    remaining = ~behind
                    if dof_min is not None and dof_max is not None:
                        out_of_dof = remaining & (
                            (depth < dof_min - 1e-6) | (depth > dof_max + 1e-6)
                        )
                    else:
                        out_of_dof = np.zeros_like(behind)
                    if out_of_dof.any():
                        codes[candidates[out_of_dof]] = np.uint8(
                            REASON_CODES.get("out_of_dof", OTHER_CODE)
                        )
                        reasons["out_of_dof"] = (
                            reasons.get("out_of_dof", 0) + int(out_of_dof.sum())
                        )
                        prefiltered[candidates[out_of_dof]] = True
                    remaining &= ~out_of_dof
                    tan_w = math.tan(0.5 * float(fov_w) * math.pi / 180.0)
                    tan_h = math.tan(0.5 * float(fov_h) * math.pi / 180.0)
                    half_w = depth * tan_w
                    half_h = depth * tan_h
                    out_of_fov = remaining & (
                        (np.abs(local[:, 0]) > half_w + 1e-6)
                        | (np.abs(local[:, 1]) > half_h + 1e-6)
                    )
                    if out_of_fov.any():
                        codes[candidates[out_of_fov]] = np.uint8(
                            REASON_CODES.get("out_of_fov", OTHER_CODE)
                        )
                        reasons["out_of_fov"] = (
                            reasons.get("out_of_fov", 0) + int(out_of_fov.sum())
                        )
                        prefiltered[candidates[out_of_fov]] = True

    # A culled sample can never be covered, so the kernel predicate only needs
    # to run on the visible candidates that survived the frustum pre-cull.
    # On the closed door panel that removes roughly half via back faces and
    # another ~90% via depth/FOV, which is what lets the finer display mesh
    # keep (and beat) the per-pose budget of the earlier coarse one.
    # Occlusion still owns the final code/colour for culled samples.
    is_measurable = sensor.is_measurable
    if occlusion:
        evaluated = np.nonzero(~blocked & ~prefiltered)[0].tolist()
    else:
        evaluated = np.nonzero(~prefiltered)[0].tolist()
    for index in evaluated:
        verdict = is_measurable(probe_points[index], probe_normals[index], pose, profile)
        measurable = bool(getattr(verdict, "measurable", False))
        mask[index] = measurable
        if measurable:
            quality[index] = float(getattr(verdict, "quality", 0.0) or 0.0)
            codes[index] = COVERED_CODE
        else:
            reason = str(getattr(verdict, "reason", "") or "rejected")
            reasons[reason] = reasons.get(reason, 0) + 1
            codes[index] = np.uint8(REASON_CODES.get(reason, OTHER_CODE))

    if occlusion:
        hidden = int(np.count_nonzero(blocked))
        if hidden:
            reasons["occluded"] = reasons.get("occluded", 0) + hidden
        # An occluded sample is *the* actionable case, so it owns the colour
        # even when the kernel also rejected it for incidence -- occlusion is
        # what the operator can fix by moving, the angle usually follows.
        codes[blocked] = np.uint8(OCCLUDED_CODE)
        mask &= ~blocked

    coverage, per_face = _coverage_maps(
        probes, mask, quality, display_tris, len(display_verts)
    )
    total = int(probes.size)
    covered = int(np.count_nonzero(mask))
    # The HUD number is a *surface share*: area-weighted, not a sample count.
    # Sample density follows tessellation, so a finely meshed pocket would
    # otherwise dominate a coarse flat face.  Refinement preserves the total
    # area, so the display-mesh share equals the original-model share.
    areas = face_areas(display_verts, display_tris)
    if len(areas) == len(per_face) and float(areas.sum()) > 0.0 and len(per_face):
        ratio = float(np.dot(per_face, areas) / float(areas.sum()))
    else:
        ratio = (covered / total) if total else 0.0
    return ScanResult(
        coverage=coverage,
        ratio=ratio,
        covered=covered,
        total=total,
        reasons=dict(sorted(reasons.items(), key=lambda item: -item[1])),
        reason_codes=_reason_map(
            probes, codes, len(display_verts), display_tris, coverage
        ),
    )


# ---------------------------------------------------------------------------
# Native capability evaluation (the same chain as the planner's coverage)
# ---------------------------------------------------------------------------
def _enum_text(value: Any, core: Any, helper: str) -> str:
    """Stable lowercase text of a kernel enum (helper first, name fallback)."""
    convert = getattr(core, helper, None) if core is not None else None
    if callable(convert):
        try:
            text = str(convert(value)).strip().lower()
            if text:
                return text
        except Exception:  # pragma: no cover - enum from another build
            pass
    return str(value).strip().lower().rsplit(".", 1)[-1]


def native_fov_cone(capability: Any, core: Any) -> Dict[str, Any]:
    """Conservative half-tangent envelope of a capability's effective FOV.

    The native ``EvaluateMeasurability`` judges FOV through the kernel's one
    ``EffectiveFov`` (rectangle/circle; angle/footprint/profile).  Display
    passes evaluate tens of thousands of refined probe vertices per pose and
    cannot call the scalar kernel once per vertex cheaply, so this derives the
    *largest* half-extent/depth ratio the effective FOV can have over the DOF.
    Only probes clearly outside that envelope are culled (with the kernel's own
    reason names); every remaining probe goes through
    ``evaluate_measurability_batch`` unchanged, so the cull can never change a
    kernel verdict -- at most it spares the kernel an obvious rejection.

    A profile FOV interpolates half-widths linearly in depth; ``half(z)/z`` is
    monotone between samples, so the largest ratio sits at a profile endpoint.
    """
    fov = capability.effective_fov()
    shape = _enum_text(getattr(fov, "shape", ""), core, "fov_shape_to_string")
    representation = _enum_text(
        getattr(fov, "representation", ""), core, "fov_representation_to_string"
    )
    tan_w = tan_h = tan_r = 0.0
    if "profile" in representation:
        wd = [float(v) for v in (getattr(fov, "wd_mm", None) or [])]
        widths = [float(v) for v in (getattr(fov, "half_width_mm", None) or [])]
        heights = [float(v) for v in (getattr(fov, "half_height_mm", None) or [])]
        radii = [float(v) for v in (getattr(fov, "radius_mm", None) or [])]
        ratios_w = [w / d for w, d in zip(widths, wd) if d > 0.0]
        ratios_h = [h / d for h, d in zip(heights, wd) if d > 0.0]
        ratios_r = [r / d for r, d in zip(radii, wd) if d > 0.0]
        tan_w = max(ratios_w) if ratios_w else 0.0
        tan_h = max(ratios_h) if ratios_h else 0.0
        tan_r = max(ratios_r) if ratios_r else 0.0
    elif "footprint" in representation:
        reference = float(getattr(fov, "reference_wd_mm", 0.0) or 0.0)
        if reference > 0.0:
            tan_w = float(getattr(fov, "half_width_ref_mm", 0.0) or 0.0) / reference
            tan_h = float(getattr(fov, "half_height_ref_mm", 0.0) or 0.0) / reference
            tan_r = float(getattr(fov, "radius_ref_mm", 0.0) or 0.0) / reference
    else:
        tan_w = float(getattr(fov, "tan_half_width", 0.0) or 0.0)
        tan_h = float(getattr(fov, "tan_half_height", 0.0) or 0.0)
        tan_r = float(getattr(fov, "tan_half_radius", 0.0) or 0.0)
    return {
        "circle": "circle" in shape,
        "tan_w": max(0.0, tan_w),
        "tan_h": max(0.0, tan_h),
        "tan_r": max(0.0, tan_r),
    }


def sensor_geometry_from_capability(capability: Any, core: Any) -> Optional[SensorGeometry]:
    """``SensorGeometry`` for previews, derived from the native capability."""
    try:
        cone = native_fov_cone(capability, core)
    except Exception:
        return None
    if cone["circle"]:
        tan_w = tan_h = cone["tan_r"] if cone["tan_r"] > 0.0 else min(cone["tan_w"], cone["tan_h"])
    else:
        tan_w, tan_h = cone["tan_w"], cone["tan_h"]
    if not (tan_w > 0.0 and tan_h > 0.0):
        return None
    fov_w = math.degrees(2.0 * math.atan(tan_w))
    fov_h = math.degrees(2.0 * math.atan(tan_h))
    if not (0.0 < fov_w < 179.0 and 0.0 < fov_h < 179.0):
        return None
    dof = getattr(capability, "dof_mm", None)
    dof_min = float(getattr(dof, "min", 0.0) or 0.0)
    dof_max = float(getattr(dof, "max", 0.0) or 0.0)
    working = float(getattr(capability, "best_working_distance_mm", 0.0) or 0.0)
    if not (working > 0.0):
        working = 0.5 * (dof_min + dof_max) if dof_max > dof_min > 0.0 else 490.0
    if not (dof_min > 0.0 and dof_max > dof_min):
        dof_min, dof_max = working * 0.5, working * 1.5
    return SensorGeometry(fov_w, fov_h, working, dof_min, dof_max)


def _native_prefilter(
    points: np.ndarray,
    normals: np.ndarray,
    matrix: np.ndarray,
    capability: Any,
    cone: Mapping[str, Any],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Rejects probes the native kernel would reject on camera-side geometry.

    Mirrors the kernel's early returns in order (behind sensor -> minimum
    scan distance -> DOF -> FOV -> camera incidence) with tolerances that only
    ever keep a boundary sample for the kernel.  Returns ``(culled, codes,
    reasons)`` indexing the probe array.
    """
    count = len(points)
    culled = np.zeros(count, dtype=bool)
    codes = np.full(count, UNSAMPLED_CODE, dtype=np.uint8)
    reasons: Dict[str, int] = {}
    if count == 0:
        return culled, codes, reasons
    rotation = matrix[:3, :3]
    origin = matrix[:3, 3]
    local = (points - origin) @ rotation
    depth = local[:, 2]

    def reject(mask: np.ndarray, reason: str) -> None:
        number = int(np.count_nonzero(mask))
        if not number:
            return
        culled[mask] = True
        codes[mask] = np.uint8(REASON_CODES.get(reason, OTHER_CODE))
        reasons[reason] = reasons.get(reason, 0) + number

    reject(depth <= 0.0, "behind_sensor")
    if not culled.all():
        min_scan = float(getattr(capability, "min_scan_distance_mm", 0.0) or 0.0)
        if not math.isfinite(min_scan) or min_scan < 0.0:
            min_scan = 0.0
        if min_scan > 0.0:
            reject(~culled & (depth < min_scan - 1e-6), "below_min_scan_distance")
        dof = getattr(capability, "dof_mm", None)
        dof_min = float(getattr(dof, "min", 0.0) or 0.0)
        dof_max = float(getattr(dof, "max", 0.0) or 0.0)
        if dof_min > 0.0 and dof_max > dof_min:
            out_of_dof = ~culled & (
                (depth < dof_min - 1e-6) | (depth > dof_max + 1e-6)
            )
            reject(out_of_dof, "out_of_dof")
    if not culled.all():
        z = np.maximum(depth, 1e-9)
        if cone.get("circle"):
            radius_limit = z * float(cone.get("tan_r") or 0.0) * 1.001 + 1e-3
            outside = (local[:, 0] ** 2 + local[:, 1] ** 2) > radius_limit ** 2
        else:
            outside = (np.abs(local[:, 0]) > z * float(cone.get("tan_w") or 0.0) * 1.001 + 1e-3) | (
                np.abs(local[:, 1]) > z * float(cone.get("tan_h") or 0.0) * 1.001 + 1e-3
            )
        reject(~culled & outside, "out_of_fov")
    if not culled.all():
        max_inc = float(getattr(capability, "max_incidence_deg", 0.0) or 0.0)
        if max_inc > 0.0:
            cos_limit = math.cos(min(math.pi, math.radians(max_inc) + 1e-4))
            survivors = np.nonzero(~culled)[0]
            to_sensor = origin[None, :] - points[survivors]
            lengths = np.linalg.norm(to_sensor, axis=1)
            safe = np.where(lengths > 1e-9, lengths, 1.0)
            cos_camera = np.einsum(
                "ij,ij->i", normals[survivors], to_sensor / safe[:, None]
            )
            bad = survivors[cos_camera < cos_limit]
            if bad.size:
                culled[bad] = True
                codes[bad] = np.uint8(
                    REASON_CODES.get("incidence_exceeded", INCIDENCE_CODE)
                )
                reasons["incidence_exceeded"] = reasons.get(
                    "incidence_exceeded", 0
                ) + int(bad.size)
    return culled, codes, reasons


def _assemble_scan_result(
    probes: ProbeSet,
    mask: np.ndarray,
    quality: np.ndarray,
    codes: np.ndarray,
    reasons: Mapping[str, int],
    display_vertices: np.ndarray,
    display_triangles: np.ndarray,
    detail: str = "",
) -> ScanResult:
    """Shared per-sample -> per-vertex coverage assembly for both chains."""
    coverage, per_face = _coverage_maps(
        probes, mask, quality, display_triangles, len(display_vertices)
    )
    total = int(probes.size)
    covered = int(np.count_nonzero(mask))
    areas = face_areas(display_vertices, display_triangles)
    if len(areas) == len(per_face) and float(areas.sum()) > 0.0 and len(per_face):
        ratio = float(np.dot(per_face, areas) / float(areas.sum()))
    else:
        ratio = (covered / total) if total else 0.0
    return ScanResult(
        coverage=coverage,
        ratio=ratio,
        covered=covered,
        total=total,
        reasons=dict(sorted(reasons.items(), key=lambda item: -item[1])),
        reason_codes=_reason_map(
            probes, codes, len(display_vertices), display_triangles, coverage
        ),
        detail=detail,
    )


def _embree_blocked(
    occluder: Any,
    origin: np.ndarray,
    targets: np.ndarray,
    margin_mm: float,
) -> np.ndarray:
    """True where the segment origin -> target hits a surface before the target.

    ``margin_mm`` shortens the tested segment exactly like the kernel's
    ``OcclusionEndpoint`` (so a capability's occlusion margin is honoured).
    The tolerance absorbs float32 ray precision at the target's own triangle:
    measured self-hit distance gaps on the reference cell sit around 1e-6 mm,
    while real occluders sit millimetres in front of the surface.
    """
    if len(targets) == 0:
        return np.zeros(0, dtype=bool)
    delta = targets - origin
    length = np.linalg.norm(delta, axis=1)
    safe = np.maximum(length, 1e-12)
    direction = delta / safe[:, None]
    end_length = np.maximum(length - margin_mm, 0.0)
    endpoints = origin + direction * end_length[:, None]
    hit = np.asarray(occluder.first_hit(origin, endpoints), dtype=float)
    tolerance = np.maximum(1e-4, 2e-5 * end_length)
    return np.isfinite(hit) & (hit < end_length - tolerance)


def evaluate_native_coverage(
    probes: ProbeSet,
    surface_vertices: Any,
    surface_triangles: Any,
    capability: Any,
    sensor_pose_matrix: Any,
    *,
    core: Any = None,
    policy: Any = None,
    ray_occluder: Any = None,
    occlusion: bool = True,
    cone: Optional[Mapping[str, Any]] = None,
) -> ScanResult:
    """Grades the probe set with the native capability chain + Embree occlusion.

    This is the display counterpart of the planner's authoritative
    ``evaluate_measurability_batch`` pass: camera depth/DOF/FOV/incidence,
    projector FOV/incidence and quality grading all come from the kernel with
    the same ``ScannerCapability`` and ``MeasurabilityPolicy`` the report used.
    Only the ray occlusion stage is executed here (Embree over the workpiece +
    occluder meshes) instead of the kernel's per-sample brute-force triangle
    scan, because a display probe set has ~20 k vertices while a plan has ~50
    target samples.  The occlusion policy/margin/tolerance are honoured, so
    the resulting per-vertex verdict matches the planner's coverage criterion.
    """
    verts = _as_vertices(surface_vertices)
    tris = _as_triangles(surface_triangles)
    display_vertices, display_triangles = verts, tris
    if probes.refined_vertices is not None and probes.sub_triangles is not None:
        display_vertices = _as_vertices(probes.refined_vertices)
        display_triangles = _as_triangles(probes.sub_triangles)
    if probes.size == 0:
        return _unavailable("工件网格为空", len(display_vertices))
    if capability is None:
        return _unavailable("未加载扫描仪能力模板", len(display_vertices))
    if core is None:
        try:
            import inspect_core as core  # type: ignore
        except Exception as exc:  # pragma: no cover - install dependent
            return _unavailable(f"内核不可用：{type(exc).__name__}", len(display_vertices))
    matrix = np.asarray(sensor_pose_matrix, dtype=float).reshape(4, 4)
    if not np.all(np.isfinite(matrix)):
        return _unavailable("位姿矩阵非有限", len(display_vertices))
    points = probes.points
    normals = probes.normals
    try:
        if cone is None:
            cone = native_fov_cone(capability, core)
        culled, codes, reasons = _native_prefilter(
            points, normals, matrix, capability, cone
        )
    except Exception as exc:
        return _unavailable(f"能力模板不可用：{type(exc).__name__}", len(display_vertices))
    mask = np.zeros(probes.size, dtype=bool)
    quality = np.zeros(probes.size, dtype=float)
    survivors = np.nonzero(~culled)[0]
    if len(survivors):
        try:
            pose = core.pose_from_matrix(matrix)
            samples = core.SampleBatch()
            samples.ids = [f"probe-{int(index)}" for index in survivors]
            samples.positions_world_mm = [points[index] for index in survivors]
            samples.normals_world = [normals[index] for index in survivors]
            samples.weights = [1.0] * len(survivors)
            samples.validate()
            poses = core.PoseBatch()
            poses.ids = ["current"]
            poses.scanner_to_base = [pose.to_isometry()]
            poses.ik_reachable = [1]
            poses.axis_reachable = [1]
            poses.collision_free = [1]
            poses.validate()
            if policy is None:
                policy = core.MeasurabilityPolicy()
            # Empty scene: optical grading only, occlusion is applied below
            # through Embree.  The core still marks occlusion "evaluated" with
            # ratio 0, matching the quality of unoccluded samples.
            batch = core.evaluate_measurability_batch(
                samples, poses, capability, core.Scene(), policy
            )
        except Exception as exc:
            return _unavailable(
                f"原生能力评估失败：{type(exc).__name__}: {exc}", len(display_vertices)
            )
        verdicts = list(getattr(batch, "verdicts", ()) or ())
        if len(verdicts) != len(survivors):
            return _unavailable("原生能力评估结果不完整", len(display_vertices))
        for offset, verdict in enumerate(verdicts):
            index = int(survivors[offset])
            if bool(getattr(verdict, "measurable", False)):
                mask[index] = True
                quality[index] = float(getattr(verdict, "quality_score", 0.0) or 0.0)
                codes[index] = COVERED_CODE
            else:
                reason = str(getattr(verdict, "primary_reason", "") or "other")
                reasons[reason] = reasons.get(reason, 0) + 1
                codes[index] = np.uint8(REASON_CODES.get(reason, OTHER_CODE))

    if occlusion and ray_occluder is not None and np.any(mask):
        try:
            measurable = np.nonzero(mask)[0]
            targets = points[measurable]
            margin = float(getattr(capability, "occlusion_margin_mm", 0.0) or 0.0)
            if not math.isfinite(margin) or margin < 0.0:
                margin = 0.0
            origin = matrix[:3, 3]
            camera_blocked = _embree_blocked(ray_occluder, origin, targets, margin)
            baseline = float(getattr(capability, "projector_baseline_mm", 0.0) or 0.0)
            project_shadow = bool(getattr(policy, "project_shadow", True))
            projector_blocked = np.zeros(len(targets), dtype=bool)
            if project_shadow and baseline > 0.0:
                projector_origin = origin + matrix[:3, :3] @ np.array(
                    [-baseline, 0.0, 0.0], dtype=float
                )
                projector_blocked = _embree_blocked(
                    ray_occluder, projector_origin, targets, margin
                )
            rays = 1 + (1 if (project_shadow and baseline > 0.0) else 0)
            blocked_count = camera_blocked.astype(float) + projector_blocked.astype(float)
            ratio = blocked_count / float(rays)
            policy_name = _enum_text(
                getattr(capability, "occlusion_policy", ""), core, "occlusion_policy_to_string"
            )
            tolerance = float(getattr(capability, "occlusion_tolerance", 0.0) or 0.0)
            if "score" in policy_name:
                # Score policy: occlusion only lowers the quality; substitute
                # the measured occlusion ratio into the kernel's weighted score.
                weights = [
                    float(getattr(policy, name, 0.0) or 0.0)
                    for name in (
                        "weight_distance", "weight_incidence",
                        "weight_occlusion", "weight_resolution",
                    )
                ]
                total_weight = sum(weights)
                if total_weight > 0.0 and float(weights[2]) > 0.0:
                    quality[measurable] -= (float(weights[2]) / total_weight) * ratio
                min_quality = float(getattr(policy, "quality_min_threshold", 0.0) or 0.0)
                low = quality[measurable] < min_quality - 1e-12
                if bool(np.any(low)):
                    mask[measurable[low]] = False
                    quality[measurable[low]] = 0.0
                    codes[measurable[low]] = np.uint8(
                        REASON_CODES.get("low_quality", OTHER_CODE)
                    )
                    reasons["low_quality"] = reasons.get("low_quality", 0) + int(low.sum())
            else:
                reject = blocked_count > 0.0 if "reject" in policy_name or "tolerance" not in policy_name else ratio > tolerance + 1e-12
                if bool(np.any(reject)):
                    rejected = measurable[reject]
                    mask[rejected] = False
                    quality[rejected] = 0.0
                    codes[rejected] = np.uint8(OCCLUDED_CODE)
                    camera_only = camera_blocked[reject]
                    occluded_n = int(np.count_nonzero(camera_only))
                    shadow_n = int(reject.sum()) - occluded_n
                    if occluded_n:
                        reasons["occluded"] = reasons.get("occluded", 0) + occluded_n
                    if shadow_n:
                        reasons["projector_shadowed"] = (
                            reasons.get("projector_shadowed", 0) + shadow_n
                        )
        except Exception as exc:
            return _unavailable(
                f"遮挡评估失败：{type(exc).__name__}: {exc}", len(display_vertices)
            )

    return _assemble_scan_result(
        probes,
        mask,
        quality,
        codes,
        reasons,
        display_vertices,
        display_triangles,
        detail="原生能力链覆盖（scanner capability，与规划报告同一判据）",
    )


def _reason_map(
    probes: ProbeSet,
    codes: np.ndarray,
    vertex_count: int,
    triangles: Optional[np.ndarray] = None,
    coverage: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Projects per-sample buckets onto the display mesh, or ``None``.

    ``vertex`` and ``subdivided`` modes are 1:1 (the refined copy *is* what is
    drawn), so the array can be handed back unchanged.  A strided mesh only
    probed a subset; restricting the rest to :data:`UNSAMPLED_CODE` painted a
    checkerboard of dark "no data" holes across large CAD parts whose area
    coverage (interpolated from the very same sampled corners) was 100%.  The
    unsampled vertices now inherit the verdict of their nearest sampled
    neighbours along incident triangle edges -- exactly the same propagation
    ``_coverage_maps`` uses -- and a vertex whose interpolated coverage is
    positive is marked :data:`COVERED_CODE` so the reason palette can never
    contradict the coverage colour.  Only an isolated vertex with no sampled
    neighbour up to the pass budget keeps :data:`UNSAMPLED_CODE`.
    """
    if probes.mode != "strided":
        if probes.mode in ("vertex", "subdivided", "empty"):
            return codes
        return None
    if vertex_count <= 0:
        return None
    raw = np.full(vertex_count, -1, dtype=int)
    indices = probes.probe_indices
    if len(indices) == len(codes):
        raw[indices] = np.asarray(codes, dtype=int).reshape(-1)
    known = raw >= 0
    if triangles is not None and len(triangles) and not bool(np.all(known)):
        tris = np.asarray(triangles, dtype=int).reshape(-1, 3)
        valid = (tris >= 0).all(axis=1) & (tris < vertex_count).all(axis=1)
        tris = tris[valid]
        for _ in range(64):
            unknown = raw < 0
            if not bool(np.any(unknown)):
                break
            changed = False
            for corner in range(3):
                target_index = tris[:, corner]
                need = unknown[target_index]
                if not bool(np.any(need)):
                    continue
                target = target_index[need]
                first = raw[tris[need, (corner + 1) % 3]]
                second = raw[tris[need, (corner + 2) % 3]]
                pick = np.where(first >= 0, first, second)
                ok = pick >= 0
                if bool(np.any(ok)):
                    raw[target[ok]] = pick[ok]
                    changed = True
            if not changed:
                break
    out = np.where(raw >= 0, raw, UNSAMPLED_CODE).astype(np.uint8)
    if coverage is not None and len(coverage) == vertex_count:
        # A vertex the vertex-colour blend paints as covered must never keep
        # a rejection bucket (the covered-green rule also enforces this).
        out[np.asarray(coverage, dtype=float) > 0.0] = COVERED_CODE
    return out


def _coverage_maps(
    probes: ProbeSet,
    mask: np.ndarray,
    quality: np.ndarray,
    triangles: np.ndarray,
    vertex_count: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Maps sample verdicts onto the display mesh.

    Returns ``(per_vertex, per_face)``; both are in ``[0, 1]``. ``per_face``
    drives the area-weighted percentage in the HUD, ``per_vertex`` the colours.
    """
    faces = max(0, len(triangles))
    if vertex_count <= 0:
        return np.zeros(0, dtype=float), np.zeros(faces, dtype=float)
    values = np.where(mask, np.clip(0.70 + 0.30 * quality, 0.70, 1.0), 0.0)

    if probes.mode != "strided":
        # "vertex" / "subdivided": probes.points are the display mesh's own
        # vertices, so the verdict is already per displayed vertex and the
        # per-face share follows the displayed triangles directly.
        per_face = (
            np.zeros(faces, dtype=float)
            if faces == 0
            else values[triangles].mean(axis=1)
        )
        return values, per_face

    blended = np.full(vertex_count, np.nan, dtype=float)
    indices = probes.probe_indices
    if len(indices) == len(values):
        blended[indices] = values
    known = ~np.isnan(blended)
    if np.all(known):
        per_face = (
            np.zeros(faces, dtype=float)
            if faces == 0
            else blended[triangles].mean(axis=1)
        )
        return blended, per_face

    # "strided": probed vertices keep their own verdict, the rest inherit the
    # average of whichever corners of their incident triangles were probed.
    corner_values = blended[triangles]
    valid = ~np.isnan(corner_values)
    sums = np.where(valid, corner_values, 0.0).sum(axis=1)
    counts = valid.sum(axis=1)
    per_face = np.divide(
        sums, counts, out=np.full(faces, np.nan), where=counts > 0
    )
    have_face = ~np.isnan(per_face)
    gain = np.zeros(vertex_count, dtype=float)
    weight = np.zeros(vertex_count, dtype=float)
    for corner in range(3):
        np.add.at(gain, triangles[have_face, corner], per_face[have_face])
        np.add.at(weight, triangles[have_face, corner], 1.0)
    fallback = np.divide(gain, weight, out=np.zeros_like(gain), where=weight > 0)
    return np.where(known, blended, fallback), np.nan_to_num(per_face, nan=0.0)


def face_areas(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Triangle areas in mm^2; used to report a *surface share*, not a sample count."""
    if len(triangles) == 0 or len(vertices) == 0:
        return np.zeros(0, dtype=float)
    p0 = vertices[triangles[:, 0]]
    p1 = vertices[triangles[:, 1]]
    p2 = vertices[triangles[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)


def vertex_colors(coverage: np.ndarray) -> np.ndarray:
    """Blends the neutral workpiece tone -> amber by measurable coverage.

    Vertices with zero coverage keep the neutral workpiece colour, so the
    default overlay highlights only the region the scanner can actually
    measure from the current pose.  Returns an ``(N, 3)`` colour array.
    """
    values = np.clip(np.asarray(coverage, dtype=float).reshape(-1), 0.0, 1.0)
    base = np.asarray(COLOR_UNSCANNABLE, dtype=float)
    hot = np.asarray(COLOR_SCANNABLE, dtype=float)
    return (base[None, :] * (1.0 - values[:, None]) + hot[None, :] * values[:, None])


def replay_vertex_colors(
    played: Any,
    current: Any,
    *,
    base: Tuple[float, float, float] = COLOR_UNSCANNABLE,
    played_color: Tuple[float, float, float] = COLOR_PLAYED,
    current_color: Tuple[float, float, float] = COLOR_CURRENT,
    opacity: float = 1.0,
) -> np.ndarray:
    """Per-vertex colours for the trajectory playback highlight.

    ``played`` and ``current`` are per-vertex coverage values (or boolean
    masks): 0 means "not measurable from those waypoints", >0 means measured.
    Already-played surface is painted ``played_color``; the active waypoint's
    surface is painted ``current_color`` and wins where both overlap.
    Everything else keeps the neutral workpiece tone so the highlight marks
    only measurable surface.

    ``opacity`` (0..1) scales the highlight strength: at 0 every vertex keeps
    the base tone, at 1 fully covered vertices take the highlight colour.  The
    blend is against the neutral base because the 3D viewport's per-vertex
    colours are opaque; this gives the same translucent read as a translucent
    overlay without needing alpha blending in the legacy Open3D renderer.
    """
    played_values = np.clip(
        np.asarray(played, dtype=float).reshape(-1), 0.0, 1.0
    )
    current_values = np.clip(
        np.asarray(current, dtype=float).reshape(-1), 0.0, 1.0
    )
    if len(played_values) != len(current_values):
        raise ValueError("played/current coverage lengths differ")
    try:
        strength = float(opacity)
    except (TypeError, ValueError):
        strength = 1.0
    if not np.isfinite(strength):
        strength = 1.0
    strength = max(0.0, min(1.0, strength))
    count = len(played_values)
    base_rgb = np.asarray(base, dtype=float)
    played_rgb = np.asarray(played_color, dtype=float)
    current_rgb = np.asarray(current_color, dtype=float)
    colors = np.empty((count, 3), dtype=float)
    colors[:, :] = base_rgb
    if count and strength > 0.0:
        played_mask = played_values > 0.0
        if np.any(played_mask):
            fraction = played_values[played_mask, None] * strength
            colors[played_mask] = (
                base_rgb[None, :] * (1.0 - fraction)
                + played_rgb[None, :] * fraction
            )
        current_mask = current_values > 0.0
        if np.any(current_mask):
            fraction = current_values[current_mask, None] * strength
            colors[current_mask] = (
                base_rgb[None, :] * (1.0 - fraction)
                + current_rgb[None, :] * fraction
            )
    return colors


def vertex_colors_by_reason(
    coverage: np.ndarray, codes: Optional[np.ndarray]
) -> Optional[np.ndarray]:
    """One flat colour per :data:`REASON_CODES` bucket; ``None`` when unusable.

    The blend :func:`vertex_colors` answers "how much can I measure"; this
    answers "why not", which is the question the score panel's legend poses.
    A length mismatch returns ``None`` rather than a shorter array -- the
    caller keeps the previous colouring instead of raising inside Open3D.
    """
    if codes is None:
        return None
    values = np.asarray(coverage, dtype=float).reshape(-1)
    buckets = np.asarray(codes, dtype=int).reshape(-1)
    if len(values) != len(buckets) or len(values) == 0:
        return None
    colors = np.zeros((len(buckets), 3), dtype=float)
    for code, colour in REASON_COLORS.items():
        colors[buckets == int(code)] = colour
    # A covered sample keeps the *green* even if quality was mediocre: the
    # palette is about rejection reasons, and a half-quality covered point is
    # still measurable from here.
    colors[values > 0.0] = REASON_COLORS[COVERED_CODE]
    return colors


# ---------------------------------------------------------------------------
# Session-level helper
# ---------------------------------------------------------------------------
#: Above this triangle count the NumPy edge-function fallback depth pass is
#: skipped: at ~35 us per triangle it would freeze the viewport for over
#: 200 ms.  The Embree raycast path (``_raycast_depth``) is used up to
#: :data:`RAYCAST_TRIANGLE_LIMIT` instead, so real CAD parts (e.g. a 10 k
#: triangle door panel) still get exact self-occlusion instead of leaving
#: hidden cavities highlighted for their whole session.
DEPTH_TRIANGLE_LIMIT = 6000
RAYCAST_TRIANGLE_LIMIT = 200_000


class ScanOverlay:
    """Owns the sensor instance, the probe set and the pose cache for one session.

    The GUI asks for a result every time the tool pose changes and paints the
    colours; everything else (kernel objects, sampling, caching) lives here so
    it can be exercised without a display.

    Two tiers, deliberately:

    * **fast** -- kernel ``is_measurable`` + back-face cull, ~10 ms for a
      5 k-vertex part. Runs on every pose change, which is what makes the
      highlight follow a joint slider.
    * **refined** -- adds the depth-buffer self-occlusion pass (~100 ms) and is
      only requested once the pose stops moving.

    The kernel sensor instance is created here from the *configuration text*,
    never borrowed from the planner: ``SensorModel`` carries sweep-phase state
    and a preview must not perturb the run the report describes.
    """

    def __init__(
        self,
        sensors_json: str = "",
        fidelity_json: str = "",
        fidelity_level: str = "mid",
        *,
        core: Any = None,
        capability: Any = None,
    ) -> None:
        self._core = core
        self._sensors_json = str(sensors_json or "")
        self._fidelity_json = str(fidelity_json or "")
        self._level = str(fidelity_level or "mid")
        #: Native schema-2 scanner capability.  When provided, the overlay
        #: grades with the kernel's ``evaluate_measurability_batch`` -- the
        #: same chain the planner's coverage report uses -- instead of the
        #: legacy ``SensorModel`` predicate.  ``None`` keeps the legacy chain
        #: (compatibility-only ``sensors.json`` runs and direct unit callers).
        self._capability: Any = capability
        self._native_cone: Optional[Mapping[str, Any]] = None
        self._native_policy: Any = None
        self._ray_occluder: Any = None
        self._ray_occluder_ready = False
        self._sensor: Any = None
        self._profile: Any = None
        #: Geometric proxy profile (low tier): the display fallback when the
        #: configured tier's projector-baseline gate rejects every vertex.
        self._geometric_profile: Any = None
        self._geometric_profile_checked = False
        self._error = ""
        #: Set once the kernel objects could not be built; the overlay then
        #: reports the reason instead of silently painting nothing.
        self.available = True
        self.probes: Optional[ProbeSet] = None
        self.occluders: List[Tuple[np.ndarray, np.ndarray]] = []
        self._vertices: Optional[np.ndarray] = None
        self._triangles: Optional[np.ndarray] = None
        self._cache_key: Optional[Tuple[Any, ...]] = None
        self._cache: Optional[ScanResult] = None
        self.last_result: Optional[ScanResult] = None

    # -- setup ---------------------------------------------------------
    def _ensure_core(self) -> Any:
        if self._core is not None:
            return self._core
        try:
            import inspect_core as core  # type: ignore
        except Exception as exc:  # pragma: no cover - install dependent
            self.available = False
            self._error = f"内核不可用：{type(exc).__name__}"
            return None
        self._core = core
        return core

    def set_capability(self, capability: Any) -> None:
        """Switches to the native capability chain (or back to legacy with None)."""
        if capability is self._capability:
            return
        self._capability = capability
        self._native_cone = None
        self._cache_key = None
        self._cache = None

    def _build_kernel_objects(self) -> bool:
        if self._sensor is not None and self._profile is not None:
            return True
        if not self.available:
            return False
        core = self._ensure_core()
        if core is None:
            return False
        try:
            self._sensor = core.make_area_sensor(self._sensors_json)
            if not self._fidelity_json.strip():
                raise ValueError("fidelity.json 未提供")
            self._profile = core.make_fidelity_profile(self._fidelity_json, self._level)
        except Exception as exc:
            self.available = False
            self._error = f"传感器模型不可用：{exc}"
            self._sensor = None
            self._profile = None
            return False
        return True

    def set_geometry(self, vertices: Any, triangles: Any) -> None:
        """Rebuilds the probe set; call on import, replan or layer reset."""
        verts = _as_vertices(vertices)
        tris = _as_triangles(triangles)
        if (
            self._vertices is not None
            and np.array_equal(self._vertices, verts)
            and np.array_equal(self._triangles, tris)
        ):
            return
        self._vertices = verts
        self._triangles = tris
        self.probes = build_probe_set(verts, tris, refine_surface=True)
        self._cache_key = None
        self._cache = None
        self._ray_occluder = None
        self._ray_occluder_ready = False

    def set_occluders(self, geometry_list: Sequence[Tuple[Any, Any]]) -> None:
        self.occluders = [
            (_as_vertices(verts), _as_triangles(tris)) for verts, tris in geometry_list
        ]
        self._cache_key = None
        self._ray_occluder = None
        self._ray_occluder_ready = False

    def _native_occluder(self) -> Any:
        """Embree scene over the workpiece + occluder layers, cached per geometry."""
        if self._ray_occluder_ready:
            return self._ray_occluder
        layers: List[Tuple[Any, Any]] = []
        if self._vertices is not None and self._triangles is not None and len(self._triangles):
            layers.append((self._vertices, self._triangles))
        layers.extend(self.occluders)
        occluder = None
        if layers:
            try:
                from sim import camera_sim

                occluder = camera_sim.RayOccluder.from_meshes(layers)
            except Exception:  # pragma: no cover - Open3D raycasting dependent
                occluder = None
        self._ray_occluder = occluder
        self._ray_occluder_ready = True
        return occluder

    @property
    def geometry_ready(self) -> bool:
        return self.probes is not None and self.probes.size > 0

    def display_mesh(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """The mesh the coverage array indexes into (refined copy when one exists)."""
        if self.probes is None or self._vertices is None:
            return None, None
        if (
            self.probes.refined_vertices is not None
            and self.probes.sub_triangles is not None
        ):
            return self.probes.refined_vertices, self.probes.sub_triangles
        return self._vertices, self._triangles

    def sensor_view_geometry(self) -> Optional[SensorGeometry]:
        """Rectangular FOV / working distance / DOF for the preview views.

        The same derivation the overlay's projection uses, exposed so the
        scanner camera and point-cloud previews draw the true measurement
        window instead of a hard-coded 55° cone.  Returns ``None`` when the
        kernel sensor cannot be built (head-less or mis-configured).
        """
        if self._capability is not None:
            derived = sensor_geometry_from_capability(self._capability, self._ensure_core())
            if derived is not None:
                return derived
        if not self._build_kernel_objects():
            return None
        try:
            params = self._sensor.params()
        except Exception:  # pragma: no cover - kernel build dependent
            return None
        return sensor_geometry(params)

    def _resolve_geometric_profile(self) -> Any:
        """Low-tier profile used for the display coverage verdict.

        Disables only the projector-side optical checks relative to ``mid`` /
        ``high``; camera FOV, DOF, incidence and occlusion stay identical.
        That is the geometric surface view the viewport highlight and replay
        masks want (the planner's coverage is not gated by projector
        incidence either).  Cached once per session.
        """
        if self._geometric_profile_checked:
            return self._geometric_profile
        self._geometric_profile_checked = True
        self._geometric_profile = None
        if not self._fidelity_json.strip():
            return None
        core = self._core
        if core is None or not hasattr(core, "make_fidelity_profile"):
            return None
        try:
            self._geometric_profile = core.make_fidelity_profile(
                self._fidelity_json, "low"
            )
        except Exception:  # pragma: no cover - fidelity without a low tier
            self._geometric_profile = None
        return self._geometric_profile

    @property
    def error(self) -> str:
        return self._error

    def unavailable(self, reason: str) -> ScanResult:
        count = 0 if self._vertices is None else int(len(self._vertices))
        return _unavailable(reason, count)

    # -- evaluation ----------------------------------------------------
    @staticmethod
    def pose_key(pose_matrix: Any) -> Tuple[float, ...]:
        """Quantised cache key: 0.1 mm / 0.1 deg, so sub-tenth jitter is free."""
        matrix = np.asarray(pose_matrix, dtype=float).reshape(4, 4)
        return tuple(round(float(value), 1) for value in matrix.reshape(-1))

    @staticmethod
    def _exact_limit() -> int:
        """Largest triangle count the available depth backend can refine."""
        return (
            RAYCAST_TRIANGLE_LIMIT
            if _import_raycast() is not None
            else DEPTH_TRIANGLE_LIMIT
        )

    @property
    def refine_useful(self) -> bool:
        """True when the exact occlusion pass is affordable for this part."""
        return (
            self._triangles is not None
            and 0 < len(self._triangles) <= self._exact_limit()
        )

    def _evaluate_native(self, core: Any, matrix: np.ndarray) -> ScanResult:
        """Native capability verdict for one pose (display highlight path)."""
        if self._native_policy is None:
            self._native_policy = core.MeasurabilityPolicy()
        if self._native_cone is None:
            try:
                self._native_cone = native_fov_cone(self._capability, core)
            except Exception as exc:
                return self.unavailable(f"能力模板不可用：{type(exc).__name__}")
        return evaluate_native_coverage(
            self.probes,
            self._vertices,
            self._triangles,
            self._capability,
            matrix,
            core=core,
            policy=self._native_policy,
            ray_occluder=self._native_occluder(),
            occlusion=True,
            cone=self._native_cone,
        )

    def update(
        self,
        pose_matrix: Any,
        *,
        depth_occlusion: bool = False,
        force: bool = False,
    ) -> ScanResult:
        """Returns the coverage for one tool pose, reusing the cache when possible."""
        if self._vertices is None or self._triangles is None or not self.geometry_ready:
            return self.unavailable("工件网格未就绪")
        matrix = np.asarray(pose_matrix, dtype=float).reshape(4, 4)
        if not np.all(np.isfinite(matrix)):
            return self.unavailable("位姿矩阵非有限")
        native_mode = self._capability is not None
        if native_mode:
            core = self._ensure_core()
            if core is None:
                return self.unavailable(self._error or "内核不可用")
            # Native path always applies exact Embree occlusion; both
            # depth_occlusion tiers share one cache entry.
            refine = True
        else:
            if not self._build_kernel_objects():
                return self.unavailable(self._error or "传感器模型不可用")
            core = self._core
            limit = self._exact_limit()
            refine = bool(depth_occlusion) and len(self._triangles) <= limit
        key = (
            self.pose_key(matrix),
            refine,
            len(self._triangles),
            bool(native_mode),
        )
        if not force and key == self._cache_key and self._cache is not None:
            return self._cache
        if native_mode:
            result = self._evaluate_native(core, matrix)
            self._cache_key = key
            self._cache = result
            self.last_result = result
            return result
        try:
            pose = core.pose_from_matrix(matrix)
        except Exception as exc:
            return self.unavailable(f"位姿不可用：{type(exc).__name__}")
        limit = self._exact_limit()
        # The viewport highlight answers "which surface can the scanner's
        # camera see from here", not "does the projector's fringe pattern
        # reach every vertex".  The configured tier's projector-baseline gate
        # rejects whole structured-light-typical surfaces at once (e.g. the
        # default door: all vertices fail projector incidence at ``mid`` while
        # the planner's coverage is non-zero), which would blank the highlight
        # and the replay masks.  Use the geometric (low-tier) profile for the
        # display verdict whenever the configured tier is stricter; camera
        # FOV/DOF/incidence and occlusion stay identical.  Single evaluation
        # keeps a 12 k-vertex part at ~22 ms per pose on the display path.
        profile = self._profile
        display_geometric = False
        if str(self._level) != "low":
            geometric_profile = self._resolve_geometric_profile()
            if geometric_profile is not None:
                profile = geometric_profile
                display_geometric = True
        result = evaluate_coverage(
            self.probes,
            self._vertices,
            self._triangles,
            self._sensor,
            pose,
            profile,
            occluders=tuple(self.occluders),
            sensor_pose_matrix=matrix,
            occlusion=True,
            depth_occlusion=refine,
        )
        if display_geometric and result.available:
            result.detail = "几何可见覆盖（显示端未计入投影仪基线判据）"
        if not refine and len(self._triangles) > limit:
            result.detail = "遮挡：背面剔除近似（网格过大，跳过精确遮挡）"
        self._cache_key = key
        self._cache = result
        self.last_result = result
        return result

    def evaluate_target_points(
        self,
        points: Any,
        normals: Any,
        pose_matrices: Sequence[Any],
    ) -> Optional[ScanResult]:
        """Cumulative coverage over the *planning* target points, several stations.

        :meth:`update` grades one pose against the display mesh's probe set;
        the planner, though, samples a set of target points on the part and
        asks "after all N stations, how many of those targets have been
        measured at least once?".  Grading the *current* station against the
        whole workpiece answers a different question -- a single station only
        ever sees a few percent of the part, which is how the HUD ended up
        reading "覆盖率 0%" on a perfectly good plan.

        This method walks the planned stations in order, unions their per-point
        verdicts, and reports the share of target points covered at least once.

        Args:
            points: ``(N, 3)`` target points (planner target sampling).
            normals: ``(N, 3)`` surface normals at those points.
            pose_matrices: sequence of 4x4 sensor (tool) poses, one per station.

        Returns ``None`` when the kernel objects are missing or the inputs are
        empty -- the caller keeps its previous coverage input instead of
        showing a fabricated zero.
        """
        # The kernel objects are built lazily by :meth:`update`; a caller that
        # asks for target-point coverage *before* the first mesh evaluation
        # (e.g. right after a plan import) must trigger the build itself, or
        # the HUD coverage row silently falls back to the single-station mesh
        # ratio -- the "覆盖 0 分" report on a perfectly good plan.
        if self._capability is not None:
            if self._ensure_core() is None:
                return None
        elif not self._build_kernel_objects():
            return None
        pts = _as_vertices(points)
        nrm = np.asarray(normals if normals is not None else [], dtype=float).reshape(
            -1, 3
        )
        matrices = list(pose_matrices or [])
        station_count = len(matrices)
        if pts.shape[0] == 0 or not matrices or nrm.shape != pts.shape:
            return None
        core = self._core
        if core is None:
            try:
                import inspect_core as core  # type: ignore
            except Exception:
                return None
            self._core = core
        total = int(pts.shape[0])
        covered = np.zeros(total, dtype=bool)
        first_reason = ["other"] * total
        if self._capability is not None:
            # Native chain: same verdicts the plan report certifies.
            core = self._ensure_core()
            if core is None:
                return None
            if self._native_policy is None:
                self._native_policy = core.MeasurabilityPolicy()
            if self._native_cone is None:
                try:
                    self._native_cone = native_fov_cone(self._capability, core)
                except Exception:
                    return None
            target_probes = ProbeSet(
                points=np.ascontiguousarray(pts, dtype=float),
                normals=np.ascontiguousarray(nrm, dtype=float),
                mode="vertex",
                vertex_count=total,
                triangle_count=0,
                probe_indices=np.arange(total, dtype=int),
            )
            empty_tris = np.zeros((0, 3), dtype=int)
            occluder = self._native_occluder()
            code_names = {int(v): str(k) for k, v in REASON_CODES.items()}
            for raw in matrices:
                try:
                    matrix = np.asarray(raw, dtype=float).reshape(4, 4)
                    if not np.all(np.isfinite(matrix)):
                        continue
                except Exception:
                    continue
                station = evaluate_native_coverage(
                    target_probes,
                    pts,
                    empty_tris,
                    self._capability,
                    matrix,
                    core=core,
                    policy=self._native_policy,
                    ray_occluder=occluder,
                    occlusion=True,
                    cone=self._native_cone,
                )
                if not station.available:
                    continue
                if station.reason_codes is not None:
                    uncovered = (~covered) & (station.coverage <= 0.0)
                    for index in np.nonzero(uncovered)[0]:
                        if first_reason[int(index)] == "other":
                            code = int(station.reason_codes[int(index)])
                            first_reason[int(index)] = code_names.get(code, "other")
                covered |= np.asarray(station.coverage, dtype=float) > 0.0
            matrices = []
        for raw in matrices:
            try:
                matrix = np.asarray(raw, dtype=float).reshape(4, 4)
                if not np.all(np.isfinite(matrix)):
                    continue
                pose = core.pose_from_matrix(matrix)
            except Exception:
                continue
            # Back-face cull per station: the kernel's incidence test uses
            # |cos|, so a face turned away from the sensor would still pass
            # it (same reasoning as :func:`evaluate_coverage`).
            sensor_origin = matrix[:3, 3]
            to_sensor = sensor_origin[None, :] - pts
            facing = np.einsum("ij,ij->i", nrm, to_sensor)
            for index in range(total):
                if covered[index]:
                    continue
                if facing[index] <= 0.0:
                    continue
                verdict = self._sensor.is_measurable(
                    pts[index], nrm[index], pose, self._profile
                )
                if bool(getattr(verdict, "measurable", False)):
                    covered[index] = True
                else:
                    first_reason[index] = str(
                        getattr(verdict, "reason", "") or "other"
                    )
        covered_count = int(np.count_nonzero(covered))
        reasons: Dict[str, int] = {}
        for index in np.nonzero(~covered)[0]:
            reason = first_reason[index] or "other"
            reasons[reason] = reasons.get(reason, 0) + 1
        return ScanResult(
            coverage=covered.astype(float),
            ratio=covered_count / total,
            covered=covered_count,
            total=total,
            reasons=reasons,
            available=True,
            detail=f"规划目标点累计覆盖（前 {station_count} 站）",
        )

