# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Detection-target spec loader — turns a JSON spec into C++ ``DetectionTarget``.

Decision D5 requires three input modalities (CAD face/hole/point, point-cloud
region, parametric feature) to be supported "from day one". The C++ kernel has
had all three normalizers since T02 (:class:`inspect_core.TargetNormalizer`),
but the offline CLI only ever built one hard-coded 3x3 reference target, so the
capability was unreachable from a shell command.

This module closes that gap. It is deliberately Python-only and pure: it parses
a JSON document, validates it into the frozen C++ input structs, and calls the
existing normalizers. No kernel signature, config schema or trajectory contract
changes. When no spec is supplied the caller keeps the reference path unchanged,
so every golden SHA256 stays valid.

Spec format (one JSON object, UTF-8)::

    {
      "schema_version": "1.0",
      "targets": [
        {"id": "face-A", "source_kind": "cad_face",
         "kind": "CAD_FACE",
         "support_points_mm": [[x,y,z], ...],
         "normal_hint": [nx,ny,nz], "u_direction": [ux,uy,uz],
         "tolerance": {"position_tol_mm": 0.05,
                       "angular_tol_rad": 0.35,
                       "coverage_threshold": 1.0}},
        {"id": "roi-B", "source_kind": "point_cloud_region",
         "points_mm": [[x,y,z], ...], "normals": [[nx,ny,nz], ...],
         "sensor_hint": [nx,ny,nz]},
        {"id": "hole-C", "source_kind": "parametric_feature",
         "shape": "CYLINDER", "origin_mm": [x,y,z], "axis": [0,0,1],
         "u_direction": [1,0,0], "radius_mm": 8.0, "length_mm": 20.0}
      ]
    }

``source_kind`` selects the C++ adapter; ``kind`` (optional) overrides the
resulting ``DetectionTarget.kind`` when a caller needs CAD_HOLE/CAD_POINT rather
than the adapter default. Unknown keys (top level, per target, per tolerance)
are rejected with a "did you mean" hint so a typo never degrades into a
silently defaulted target (leading-underscore keys such as ``_note`` remain
allowed as inert annotations), and ``schema_version`` must be ``"1.0"`` when
present.

Iteration 18 hardening: duplicate JSON keys anywhere are rejected instead of
silently keeping the last value; ``seed`` (optional) must be an unsigned 64-bit
integer and, when present, overrides the ``TargetNormalizer`` seed used to
derive the stable sample point ids (it does not change sampled positions or the
planner seed); a target ``id`` must be a JSON string (numbers, booleans, arrays
and objects are no longer coerced through ``str()``); integers outside the
IEEE-754 double range are reported as ``CONFIG_INVALID`` instead of raising
``OverflowError`` into the catch-all INTERNAL handler.
"""

from __future__ import annotations

import difflib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import inspect_core as core

from .config import ConfigError

__all__ = [
    "TARGET_SPEC_SCHEMA_VERSION",
    "SOURCE_KINDS",
    "AUTO_TARGET_MIN_UP",
    "AUTO_TARGET_MAX_POINTS",
    "auto_target_spec_from_mesh",
    "load_target_spec",
    "build_targets_from_spec",
]

#: Default selection for :func:`auto_target_spec_from_mesh`: triangles whose
#: outward normal is within 60 degrees of +Z, i.e. the surfaces a scanner
#: carried above the part can face.  Undersides and vertical walls beyond that
#: are not requested; a supplied ``--target-spec`` replaces the whole rule.
AUTO_TARGET_MIN_UP = 0.5
#: Sample budget of the default spec.  Coverage is evaluated per sample, per
#: candidate pose, with a ray cast through the whole mesh, so the budget bounds
#: the Studio F5 time on 10k+ triangle CAD parts.
AUTO_TARGET_MAX_POINTS = 48

TARGET_SPEC_SCHEMA_VERSION = "1.0"

SOURCE_KINDS = ("cad_face", "point_cloud_region", "parametric_feature")

_KINDS = {
    "CAD_FACE": core.TargetKind.CAD_FACE,
    "CAD_HOLE": core.TargetKind.CAD_HOLE,
    "CAD_POINT": core.TargetKind.CAD_POINT,
    "PCD_REGION": core.TargetKind.PCD_REGION,
    "PARAMETRIC": core.TargetKind.PARAMETRIC,
}

_SHAPES = {
    "PLANE": core.ParametricShape.PLANE,
    "CIRCLE": core.ParametricShape.CIRCLE,
    "CYLINDER": core.ParametricShape.CYLINDER,
    "PATCH": core.ParametricShape.PATCH,
}

_DEFAULT_POSITION_TOL_MM = 0.05
_DEFAULT_ANGULAR_TOL_RAD = 0.35
_DEFAULT_COVERAGE_THRESHOLD = 1.0
#: ``TargetNormalizer(std::uint64_t seed)`` — the spec-level seed is the
#: 64-bit salt of ``RngFactory``; ``cell.seed`` is separate and limited to
#: signed 32-bit by ``PlanInputFingerprint::seed``.
_SPEC_SEED_MAX = 0xFFFFFFFFFFFFFFFF

_TOP_LEVEL_KEYS = frozenset({"schema_version", "seed", "targets"})
_TOLERANCE_KEYS = frozenset(
    {"position_tol_mm", "angular_tol_rad", "coverage_threshold"}
)
_TARGET_COMMON_KEYS = frozenset({"id", "source_kind", "kind", "tolerance"})
_CAD_KINDS = ("CAD_FACE", "CAD_HOLE", "CAD_POINT")
_TARGET_KIND_KEYS = {
    "cad_face": frozenset(
        {"support_points_mm", "normal_hint", "u_direction", "radius_mm", "length_mm"}
    ),
    "point_cloud_region": frozenset({"points_mm", "normals", "sensor_hint"}),
    "parametric_feature": frozenset(
        {
            "shape", "origin_mm", "axis", "u_direction", "radius_mm",
            "length_mm", "extent_u_mm", "extent_v_mm",
        }
    ),
}


class _DuplicateKeyError(ValueError):
    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


def _object_without_duplicates(pairs: Sequence[Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(key)
        result[key] = value
    return result


def _short_repr(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _reject_unknown_keys(
    mapping: Mapping[str, Any], allowed: frozenset[str], field: str
) -> None:
    """Rejects unknown keys with a typo hint instead of silently ignoring them.

    The module docstring promises that a typo never degrades into a silently
    defaulted target. Without this gate, ``tolerence`` dropped a requested
    coverage threshold back to 1.0 and ``extentU_mm`` silently fell back to
    the 40x30 mm default patch.
    """
    # Leading-underscore keys are inert annotations (``_note`` / ``_units``),
    # matching the convention used by configs/*.json and demo_part_targets.json.
    unknown = sorted(
        str(key)
        for key in mapping.keys()
        if key not in allowed
        and not (isinstance(key, str) and key.startswith("_"))
    )
    if not unknown:
        return
    allowed_sorted = sorted(allowed)
    described: List[str] = []
    for key in unknown:
        match = difflib.get_close_matches(key, allowed_sorted, n=1, cutoff=0.6)
        described.append(f"{key!r} (did you mean {match[0]!r}?)" if match else repr(key))
    raise ConfigError(
        f"{field} has unknown key(s): {', '.join(described)}; "
        f"allowed keys: {', '.join(allowed_sorted)}",
        field=f"{field}.{unknown[0]}",
        violations=[
            {"field": f"{field}.{key}", "message": "unknown key"} for key in unknown
        ],
    )


def _validate_document(document: Mapping[str, Any]) -> None:
    """Structural gate shared by :func:`load_target_spec` and the builder."""
    if not isinstance(document, Mapping):
        raise ConfigError("target spec must be a JSON object", field="target_spec")
    _reject_unknown_keys(document, _TOP_LEVEL_KEYS, "target_spec")
    if "schema_version" in document:
        version = document["schema_version"]
        if not isinstance(version, str) or version.strip() != TARGET_SPEC_SCHEMA_VERSION:
            raise ConfigError(
                f"unsupported target spec schema_version {version!r}; "
                f"supported: {TARGET_SPEC_SCHEMA_VERSION!r}",
                field="target_spec.schema_version",
                violations=[
                    {
                        "field": "target_spec.schema_version",
                        "message": f"expected {TARGET_SPEC_SCHEMA_VERSION!r}",
                    }
                ],
            )
    if "seed" in document:
        # ``seed`` used to be listed as a known top-level key yet was never
        # read or validated: ``"seed": "abc"`` (or true / -5 / 42.0 / null)
        # exited 0 while ``"seed": 7`` silently kept ``cell.seed``.
        spec_seed = document["seed"]
        if isinstance(spec_seed, bool) or not isinstance(spec_seed, int):
            raise ConfigError(
                f"target_spec.seed must be an integer in [0, {_SPEC_SEED_MAX}], "
                f"got {_short_repr(spec_seed)}",
                field="target_spec.seed",
                violations=[
                    {
                        "field": "target_spec.seed",
                        "message": f"must be an integer in [0, {_SPEC_SEED_MAX}]",
                    }
                ],
            )
        if not 0 <= spec_seed <= _SPEC_SEED_MAX:
            raise ConfigError(
                f"target_spec.seed must be in [0, {_SPEC_SEED_MAX}], got {_short_repr(spec_seed)}",
                field="target_spec.seed",
                violations=[
                    {
                        "field": "target_spec.seed",
                        "message": f"must be in [0, {_SPEC_SEED_MAX}]",
                    }
                ],
            )
    targets = document.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ConfigError(
            "target spec must contain a non-empty 'targets' array",
            field="target_spec.targets",
        )


def _vec3(value: Any, field: str) -> List[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ConfigError(
            f"{field} must be a 3-element vector",
            field=field,
            violations=[{"field": field, "message": "expected [x, y, z]"}],
        )
    out: List[float] = []
    for component in value:
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            raise ConfigError(
                f"{field} contains a non-numeric component",
                field=field,
                violations=[{"field": field, "message": "numeric components required"}],
            )
        try:
            out.append(float(component))
        except OverflowError as exc:
            # A JSON integer such as 10**400 cannot be represented as a double;
            # ``float()`` raises OverflowError, which used to escape as
            # INTERNAL (exit 5) instead of CONFIG_INVALID (exit 2).
            raise ConfigError(
                f"{field} contains a component outside the double range",
                field=field,
                violations=[
                    {"field": field, "message": "component must fit in a double"}
                ],
            ) from exc
    if not all(math.isfinite(value) for value in out):
        raise ConfigError(
            f"{field} contains a non-finite component",
            field=field,
            violations=[{"field": field, "message": "finite components required"}],
        )
    return out


def _direction(value: Any, field: str) -> List[float]:
    """Validates a direction vector; a zero vector cannot name a direction.

    The C++ normalizers silently replace a zero hint/axis with +Z (or +X for
    the in-plane basis), which turned a typo such as ``[0, 0, 0]`` into a
    plausible-looking target facing the wrong way. Reject it by name instead.
    """
    vector = _vec3(value, field)
    if math.sqrt(sum(component * component for component in vector)) <= 1e-9:
        raise ConfigError(
            f"{field} must be a non-zero direction vector",
            field=field,
            violations=[
                {"field": field, "message": "zero vector cannot define a direction"}
            ],
        )
    return vector


def _points(value: Any, field: str) -> List[List[float]]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ConfigError(
            f"{field} must be a non-empty array of points",
            field=field,
            violations=[{"field": field, "message": "at least one point required"}],
        )
    return [_vec3(point, f"{field}[{i}]") for i, point in enumerate(value)]


def _number(value: Any, field: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(
            f"{field} must be a number",
            field=field,
            violations=[{"field": field, "message": "numeric value required"}],
        )
    try:
        number = float(value)
    except OverflowError as exc:
        # See ``_vec3``: an integer beyond the double range must be a
        # configuration error ("must be finite"), not an uncaught OverflowError.
        raise ConfigError(
            f"{field} must be finite",
            field=field,
            violations=[{"field": field, "message": "value must fit in a double"}],
        ) from exc
    # ``nan <= 0`` is False, so a NaN used to pass the positivity gate and
    # reach Tolerance/sample construction, where it poisoned every later
    # coverage comparison. Reject non-finite values explicitly.
    if not math.isfinite(number):
        raise ConfigError(
            f"{field} must be finite",
            field=field,
            violations=[{"field": field, "message": "finite value required"}],
        )
    if positive and number <= 0.0:
        raise ConfigError(
            f"{field} must be positive",
            field=field,
            violations=[{"field": field, "message": "value must be > 0"}],
        )
    return number


def _tolerance(item: Mapping[str, Any], field: str) -> core.Tolerance:
    raw = item.get("tolerance")
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ConfigError(
            f"{field}.tolerance must be an object",
            field=f"{field}.tolerance",
        )
    _reject_unknown_keys(raw, _TOLERANCE_KEYS, f"{field}.tolerance")
    tolerance = core.Tolerance()
    tolerance.position_tol_mm = _number(
        raw.get("position_tol_mm", _DEFAULT_POSITION_TOL_MM),
        f"{field}.tolerance.position_tol_mm", positive=True,
    )
    tolerance.angular_tol_rad = _number(
        raw.get("angular_tol_rad", _DEFAULT_ANGULAR_TOL_RAD),
        f"{field}.tolerance.angular_tol_rad", positive=True,
    )
    coverage = _number(
        raw.get("coverage_threshold", _DEFAULT_COVERAGE_THRESHOLD),
        f"{field}.tolerance.coverage_threshold", positive=True,
    )
    if coverage > 1.0:
        raise ConfigError(
            f"{field}.tolerance.coverage_threshold must be in (0, 1]",
            field=f"{field}.tolerance.coverage_threshold",
        )
    tolerance.coverage_threshold = coverage
    return tolerance


def load_target_spec(path: str | Path) -> Dict[str, Any]:
    """Loads and structurally validates a target spec file.

    Args:
        path: Path to a UTF-8 JSON spec.

    Returns:
        The parsed document (unmodified).

    Raises:
        ConfigError: On missing file, invalid JSON or a structurally invalid
            document. All failures are machine-readable ``CONFIG_INVALID``.
    """
    spec_path = Path(path)
    if not spec_path.exists():
        raise ConfigError(
            f"target spec file does not exist: {spec_path}",
            field="target_spec.path",
            violations=[{"field": "target_spec.path", "message": "file not found"}],
        )
    if not spec_path.is_file():
        raise ConfigError(
            f"target spec path is not a regular file: {spec_path}",
            field="target_spec.path",
            violations=[{"field": "target_spec.path", "message": "not a regular file"}],
        )
    try:
        document = json.loads(
            spec_path.read_text(encoding="utf-8-sig"),
            object_pairs_hook=_object_without_duplicates,
        )
    except _DuplicateKeyError as exc:
        # ``json.loads`` keeps the last value for a repeated key, so a spec
        # with two ``tolerance`` blocks or two ``position_tol_mm`` entries
        # silently planned against whichever value came last.
        raise ConfigError(
            f"target spec has duplicate key {exc.key!r}",
            field="target_spec.json",
            violations=[{"field": exc.key, "message": "duplicate key"}],
        ) from exc
    except (ValueError, OSError) as exc:
        raise ConfigError(
            f"cannot parse target spec {spec_path}: {exc}",
            field="target_spec.json",
        ) from exc
    _validate_document(document)
    return document


def build_targets_from_spec(
    document: Mapping[str, Any], seed: int
) -> tuple[List[core.DetectionTarget], List[Dict[str, Any]]]:
    """Normalizes every target in a spec via the frozen C++ adapters.

    Args:
        document: A validated spec from :func:`load_target_spec`.
        seed: Fallback determinism seed for ``TargetNormalizer``; an explicit
            top-level ``seed`` in the document takes precedence.

    Returns:
        ``(targets, datasets)`` where ``datasets`` mirrors the reference target
        dataset shape consumed by the report and the Open3D heat map.

    Raises:
        ConfigError: On any malformed or inconsistent target entry.
    """
    _validate_document(document)
    if "seed" in document:
        # The C++ ``TargetNormalizer`` is constructed with the document's
        # seed so the spec is reproducible on its own; sample positions are
        # seed-independent, only the stable point-id salt changes.
        normalizer = core.TargetNormalizer(int(document["seed"]))
    else:
        normalizer = core.TargetNormalizer(int(seed))
    targets: List[core.DetectionTarget] = []
    datasets: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    for index, item in enumerate(document["targets"]):
        field = f"target_spec.targets[{index}]"
        if not isinstance(item, Mapping):
            raise ConfigError(f"{field} must be an object", field=field)
        raw_id = item.get("id")
        # ``str(item.get("id") or "")`` used to turn 123 / true / ["a"] /
        # {"a": 1} into "123" / "True" / "['a']" / "{'a': 1}" and accept them.
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ConfigError(
                f"{field}.id must be a non-empty string, got {_short_repr(raw_id)}",
                field=f"{field}.id",
                violations=[
                    {"field": f"{field}.id", "message": "non-empty string required"}
                ],
            )
        target_id = raw_id.strip()
        if target_id in seen_ids:
            raise ConfigError(
                f"duplicate target id {target_id!r}", field=f"{field}.id"
            )
        seen_ids.add(target_id)

        tolerance = _tolerance(item, field)
        source_kind = str(item.get("source_kind") or "").strip().lower()
        if source_kind not in SOURCE_KINDS:
            raise ConfigError(
                f"{field}.source_kind must be one of {SOURCE_KINDS}, "
                f"got {source_kind!r}",
                field=f"{field}.source_kind",
            )
        _reject_unknown_keys(
            item,
            _TARGET_COMMON_KEYS | _TARGET_KIND_KEYS[source_kind],
            field,
        )
        requested_kind = None
        requested_kind_name = ""
        if "kind" in item:
            kind_raw = str(item["kind"]).strip().upper()
            if kind_raw not in _KINDS:
                raise ConfigError(
                    f"{field}.kind must be one of {tuple(_KINDS)}, got {kind_raw!r}",
                    field=f"{field}.kind",
                )
            requested_kind = _KINDS[kind_raw]
            requested_kind_name = kind_raw

        if source_kind == "cad_face":
            # ``kind`` selects the CAD adapter branch (face grid / hole wall /
            # explicit points). Before iteration 12 it only relabelled the
            # target after a CAD_FACE grid had already been sampled, so a
            # CAD_HOLE request silently produced a flat patch.
            if requested_kind_name and requested_kind_name not in _CAD_KINDS:
                raise ConfigError(
                    f"{field}.kind for source_kind 'cad_face' must be one of "
                    f"{_CAD_KINDS}, got {requested_kind_name!r}",
                    field=f"{field}.kind",
                )
            selection = core.CadFeatureSelection()
            selection.feature_id = target_id
            selection.kind = (
                requested_kind if requested_kind is not None else core.TargetKind.CAD_FACE
            )
            selection.support_points = _points(
                item.get("support_points_mm"), f"{field}.support_points_mm"
            )
            if "normal_hint" in item:
                selection.normal_hint = _direction(item["normal_hint"], f"{field}.normal_hint")
            if "u_direction" in item:
                selection.u_direction = _direction(item["u_direction"], f"{field}.u_direction")
            if "radius_mm" in item:
                selection.radius_mm = _number(item["radius_mm"], f"{field}.radius_mm", positive=True)
            if "length_mm" in item:
                selection.length_mm = _number(item["length_mm"], f"{field}.length_mm", positive=True)
            target = normalizer.from_cad_feature(selection, tolerance)
        elif source_kind == "point_cloud_region":
            region = core.PointCloudRegion()
            region.region_id = target_id
            region.points = _points(item.get("points_mm"), f"{field}.points_mm")
            if "normals" in item:
                normals = item["normals"]
                if not isinstance(normals, (list, tuple)) or len(normals) != len(region.points):
                    raise ConfigError(
                        f"{field}.normals length must match points_mm",
                        field=f"{field}.normals",
                    )
                region.normals = [
                    _vec3(normal, f"{field}.normals[{i}]")
                    for i, normal in enumerate(normals)
                ]
            if "sensor_hint" in item:
                region.sensor_hint = _direction(item["sensor_hint"], f"{field}.sensor_hint")
            target = normalizer.from_point_cloud_region(region, tolerance)
        else:
            spec = core.ParametricFeatureSpec()
            spec.feature_id = target_id
            shape_raw = str(item.get("shape") or "").strip().upper()
            if shape_raw not in _SHAPES:
                raise ConfigError(
                    f"{field}.shape must be one of {tuple(_SHAPES)}, got {shape_raw!r}",
                    field=f"{field}.shape",
                )
            spec.shape = _SHAPES[shape_raw]
            spec.origin = _vec3(item.get("origin_mm"), f"{field}.origin_mm")
            spec.axis = _direction(item.get("axis", [0.0, 0.0, 1.0]), f"{field}.axis")
            spec.u_direction = _direction(
                item.get("u_direction", [1.0, 0.0, 0.0]), f"{field}.u_direction"
            )
            if "radius_mm" in item:
                spec.radius_mm = _number(item["radius_mm"], f"{field}.radius_mm", positive=True)
            if "length_mm" in item:
                spec.length_mm = _number(item["length_mm"], f"{field}.length_mm", positive=True)
            if "extent_u_mm" in item:
                spec.extent_u_mm = _number(item["extent_u_mm"], f"{field}.extent_u_mm", positive=True)
            if "extent_v_mm" in item:
                spec.extent_v_mm = _number(item["extent_v_mm"], f"{field}.extent_v_mm", positive=True)
            target = normalizer.from_parametric_feature(spec, tolerance)

        if requested_kind is not None:
            target.kind = requested_kind

        validation_error = str(target.validate_error() or "")
        if validation_error:
            raise ConfigError(
                f"{field} produced an invalid target: {validation_error}",
                field=field,
            )
        target.id = target_id

        samples = target.samples
        datasets.append(
            {
                "id": target.id,
                "kind": str(target.kind).split(".")[-1],
                "source_kind": source_kind,
                "point_ids": list(samples.ids),
                "positions": [list(p) for p in samples.positions],
                "normals": [list(n) for n in samples.normals],
                "coverage_threshold": float(target.tolerance.coverage_threshold),
                "tolerance": {
                    "position_tol_mm": float(target.tolerance.position_tol_mm),
                    "angular_tol_rad": float(target.tolerance.angular_tol_rad),
                    "coverage_threshold": float(target.tolerance.coverage_threshold),
                },
                "sampling_version": TARGET_SPEC_SCHEMA_VERSION,
            }
        )
        targets.append(target)

    return targets, datasets


def _welded_vertex_ids(points: Any, cell: float) -> Any:
    """Maps each point to an id shared by every near-coincident point.

    Two offset integer grids (``cell`` and half-cell shifted) are used because
    a single ``round(p/cell)`` grid splits two points that sit either side of
    a bin boundary; any pair within half a cell lands in the same bin on at
    least one of the two grids.  Ties are resolved by union-find, so the result
    is a true equivalence partition and independent of point order.
    """
    import numpy as np

    coordinates = np.asarray(points, dtype=float).reshape(-1, 3)
    count = len(coordinates)
    parent = np.arange(count, dtype=np.int64)

    def find(index: int) -> int:
        root = index
        while int(parent[root]) != root:
            root = int(parent[root])
        while int(parent[index]) != root:
            following = int(parent[index])
            parent[index] = root
            index = following
        return root

    def merge_grid(shifted: Any) -> None:
        keys = np.floor(shifted / cell).astype(np.int64)
        order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
        ordered = keys[order]
        same = np.all(ordered[1:] == ordered[:-1], axis=1)
        for position in np.flatnonzero(same):
            left = find(int(order[position]))
            right = find(int(order[position + 1]))
            if left != right:
                parent[right] = left

    merge_grid(coordinates)
    merge_grid(coordinates + 0.5 * cell)
    roots = np.asarray([find(index) for index in range(count)], dtype=np.int64)
    _unique, inverse = np.unique(roots, return_inverse=True)
    return np.asarray(inverse, dtype=np.int64).reshape(-1)


def _is_closed(triangles: Any, vertices: Any = None) -> bool:
    """True when the mesh is a closed, coherently wound 2-manifold.

    Binary STL and many CAD exports store a triangle soup: every corner carries
    its own copy of the position, so index-based edge tests see every triangle
    as an isolated island and call a closed door shell "open".  The door panel
    then took the open-sheet branch, which flips every face toward the robot --
    back faces that sit 2.5 mm behind the front face became additional targets
    no sensor can ever see (measured: 19 of 48 samples were on the hidden back
    layer, capping coverage near 58%).  Weld coincident corners before testing
    closure and winding coherence.

    The weld cell scales with the mesh bounding-box diagonal (1e-6 of the
    diagonal), so the same test works for a millimetre-scale fixture and a
    metre-scale panel or an STL exported in different units.
    """
    import numpy as np

    faces = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if not len(faces):
        return False
    if vertices is not None:
        points = np.asarray(vertices, dtype=float).reshape(-1, 3)
        if len(points) == 0:
            return False
        diagonal = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
        cell = max(1e-9, 1e-6 * diagonal)
        welded = _welded_vertex_ids(points, cell)[faces]
    else:
        welded = faces
    if np.any(welded < 0):
        return False
    edges = np.concatenate(
        [welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [2, 0]]]
    )
    if np.any(edges[:, 0] == edges[:, 1]):
        return False
    # Every undirected edge must be shared by exactly two triangles, and the
    # two must traverse it in opposite directions (a consistently wound
    # surface); a non-manifold seam with four incident faces fails the count.
    undirected = np.sort(edges, axis=1)
    _unique, counts = np.unique(undirected, axis=0, return_counts=True)
    if not bool(np.all(counts == 2)):
        return False
    directed = {tuple(int(v) for v in edge) for edge in edges.tolist()}
    return len(directed) == len(edges) and all(
        (b, a) in directed for a, b in directed
    )


def auto_target_spec_from_mesh(
    vertices: Any,
    triangles: Any,
    *,
    coverage_threshold: float,
    source: str = "",
    max_points: int = AUTO_TARGET_MAX_POINTS,
    min_up: float = AUTO_TARGET_MIN_UP,
    position_tol_mm: float = _DEFAULT_POSITION_TOL_MM,
    fallback_to_side: bool = False,
    all_faces: bool = False,
) -> Dict[str, Any]:
    """Default detection-target spec for a mesh that came without one.

    The Studio lets an operator import a part and press F5 without writing a
    spec, but a configured mesh is not plannable without targets (see
    ``scenario.build_targets``).  This builds the documented default instead
    of guessing silently: one ``point_cloud_region`` target sampled from the
    triangles that face upward (outward normal z >= ``min_up``).  With
    ``all_faces=True`` every outward-facing facet is sampled instead, which is
    the right target set when the workcell carries a workpiece axis (a
    turntable can present the back, sides and edges to the scanner too).

    * Orientation: a closed mesh uses its outward normals (winding flipped when
      the signed volume is negative); an open mesh has no inside, so each facet
      is oriented toward +Z (single-face mode) or away from the mesh centroid
      (all-faces mode) and the test becomes ``|n_z| >= min_up``.
    * Sampling is deterministic and area-weighted: ``max_points`` stratified
      positions along the cumulative selected area, each mapped to a point
      strictly inside its triangle, with that facet's normal.
    * ``coverage_threshold`` should be the operator's target coverage, so the
      export gate and the planner ask for the same fraction.

    Raises:
        ConfigError: When the mesh is empty or has no upward-facing surface.
    """
    import numpy as np

    points = np.asarray(vertices, dtype=float).reshape(-1, 3)
    faces = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if not len(points) or not len(faces):
        raise ConfigError(
            "cannot build default targets: the part mesh has no triangles",
            field="target_spec.auto",
        )
    if not (0.0 < float(coverage_threshold) <= 1.0):
        raise ConfigError(
            f"coverage_threshold must be in (0, 1], got {coverage_threshold!r}",
            field="target_spec.auto.coverage_threshold",
        )
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    cross = np.cross(b - a, c - a)
    norm = np.linalg.norm(cross, axis=1)
    valid = norm > 1e-12
    normals = np.zeros_like(cross)
    normals[valid] = cross[valid] / norm[valid, None]
    closed = _is_closed(faces, points)
    if closed:
        signed_volume = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0
        if signed_volume < 0.0:
            normals = -normals
        facing = normals[:, 2] >= float(min_up)
    else:
        if all_faces:
            # An open sheet has no inside; orient each facet away from the
            # mesh centroid so both sides of a non-closed part are sampled.
            centroids = (a + b + c) / 3.0
            centre = points.mean(axis=0)
            flip = np.einsum("ij,ij->i", normals, centroids - centre) < 0.0
            normals[flip] = -normals[flip]
        else:
            flip = normals[:, 2] < 0.0
            normals[flip] = -normals[flip]
        facing = normals[:, 2] >= float(min_up)
    if all_faces:
        selected = np.flatnonzero(valid)
        target_id = "studio_part_all_faces"
        sensor_hint = [0.0, 0.0, 1.0]
        facing_note = "any outward-facing surface (all faces)"
    else:
        selected = np.flatnonzero(valid & facing)
        target_id = "studio_part_upward_faces"
        sensor_hint = [0.0, 0.0, 1.0]
        facing_note = "outward normal z >="
    areas_all = 0.5 * norm
    total_area = float(areas_all[valid].sum())
    upward_share = (
        float(areas_all[valid & facing].sum()) / total_area
        if total_area > 1e-12
        else 0.0
    )
    # An upright panel has only slivers of upward-facing edge geometry; if the
    # operator asked for side fallback and upward faces are not the dominant
    # surface, aim at the robot-facing side instead.
    use_side = bool(fallback_to_side) and not all_faces and (
        not len(selected) or upward_share < 0.35
    )
    if use_side:
        # Upright panels (car door on a checking fixture) have no dominant
        # upward face.  Orient every normal toward the robot base (origin), pick
        # the dominant planar direction, then keep only the faces whose outward
        # normal points toward the robot.  For a closed shell that keeps the
        # visible front face and rejects the hidden back face automatically.
        centroids = (a + b + c) / 3.0
        outward = normals.copy()
        oriented = normals.copy()
        toward_origin = -centroids
        dots = np.einsum("ij,ij->i", oriented, toward_origin)
        flip = dots < 0.0
        oriented[flip] = -oriented[flip]
        keys = np.round(oriented, 1)
        best_key = None
        best_area = -1.0
        for key in np.unique(keys[valid], axis=0):
            mask = valid & np.all(np.abs(keys - key) <= 1e-6, axis=1)
            area = float(areas_all[mask].sum())
            if area > best_area:
                best_area = area
                best_key = key
        if best_key is not None and best_area > 0.0:
            direction = np.asarray(best_key, dtype=float)
            length = float(np.linalg.norm(direction))
            if length > 1e-9:
                direction = direction / length
                if closed:
                    alignment = outward @ direction
                    selected = np.flatnonzero(valid & (alignment >= float(min_up)))
                    normals = outward
                else:
                    alignment = oriented @ direction
                    aligned = valid & (alignment >= float(min_up))
                    if bool(np.any(aligned)):
                        proj = centroids @ direction
                        max_proj = float(proj[aligned].max())
                        span_proj = float(proj[aligned].max() - proj[aligned].min())
                        margin = max(3.0, min(25.0, 0.12 * span_proj))
                        selected = np.flatnonzero(aligned & (proj >= max_proj - margin))
                        normals = oriented
                if len(selected):
                    target_id = "studio_part_robot_facing_faces"
                    sensor_hint = [float(value) for value in direction]
                    facing_note = "robot-facing outward normal >="
    if not len(selected):
        raise ConfigError(
            "cannot build default targets: the part has no upward-facing "
            f"surface (normal z >= {min_up:g}); supply --target-spec",
            field="target_spec.auto",
        )
    areas = 0.5 * norm[selected]
    cumulative = np.cumsum(areas)
    total = float(cumulative[-1])
    # A coarse CAD face is often two triangles, so the budget is not capped by
    # the triangle count: several strata may share one large facet.
    count = int(max(1, int(max_points)))
    sample_points: List[List[float]] = []
    sample_normals: List[List[float]] = []
    seen: set[tuple] = set()
    for k in range(count):
        position = (k + 0.5) / count * total
        slot = int(min(len(selected) - 1, np.searchsorted(cumulative, position)))
        start = float(cumulative[slot - 1]) if slot > 0 else 0.0
        local = (position - start) / float(areas[slot]) if areas[slot] > 0 else 0.5
        local = min(max(local, 0.05), 0.95)
        # Square-root warp keeps the point uniformly inside the triangle; the
        # second coordinate is a fixed irrational stride of the first, so two
        # strata landing on one large facet never share a point.
        r1 = math.sqrt(local)
        r2 = min(max((local * 7.0 + 0.381966) % 1.0, 0.05), 0.95)
        face = faces[selected[slot]]
        point = (
            (1.0 - r1) * points[face[0]]
            + r1 * (1.0 - r2) * points[face[1]]
            + r1 * r2 * points[face[2]]
        )
        key = tuple(np.round(point, 6))
        if key in seen:
            continue
        seen.add(key)
        sample_points.append([float(value) for value in point])
        sample_normals.append([float(value) for value in normals[selected[slot]]])
    return {
        "schema_version": TARGET_SPEC_SCHEMA_VERSION,
        "_note": (
            "Studio default targets (auto-generated, not an inspection plan "
            "authored by a person): area-weighted samples on the faces of "
            f"{source or 'the imported part'} whose {facing_note}"
            + ("" if all_faces else f" {min_up:g}")
            + f" ({'closed' if closed else 'open'} mesh). Replace with "
            "--target-spec to inspect other faces."
        ),
        "targets": [
            {
                "id": target_id,
                "source_kind": "point_cloud_region",
                "kind": "PCD_REGION",
                "points_mm": sample_points,
                "normals": sample_normals,
                "sensor_hint": sensor_hint,
                "tolerance": {
                    "position_tol_mm": float(position_tol_mm),
                    "angular_tol_rad": _DEFAULT_ANGULAR_TOL_RAD,
                    "coverage_threshold": float(coverage_threshold),
                },
            }
        ],
    }
