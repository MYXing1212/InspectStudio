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
than the adapter default. Unknown keys are rejected so a typo never degrades
into a silently empty target.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import inspect_core as core

from .config import ConfigError

__all__ = [
    "TARGET_SPEC_SCHEMA_VERSION",
    "SOURCE_KINDS",
    "load_target_spec",
    "build_targets_from_spec",
]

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
        out.append(float(component))
    if not all(math.isfinite(value) for value in out):
        raise ConfigError(
            f"{field} contains a non-finite component",
            field=field,
            violations=[{"field": field, "message": "finite components required"}],
        )
    return out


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
    number = float(value)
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
    raw = item.get("tolerance") or {}
    if not isinstance(raw, Mapping):
        raise ConfigError(
            f"{field}.tolerance must be an object",
            field=f"{field}.tolerance",
        )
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
    if not spec_path.is_file():
        raise ConfigError(
            f"target spec file does not exist: {spec_path}",
            field="target_spec.path",
            violations=[{"field": "target_spec.path", "message": "file not found"}],
        )
    try:
        document = json.loads(spec_path.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError) as exc:
        raise ConfigError(
            f"cannot parse target spec {spec_path}: {exc}",
            field="target_spec.json",
        ) from exc
    if not isinstance(document, Mapping):
        raise ConfigError("target spec must be a JSON object", field="target_spec")
    targets = document.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ConfigError(
            "target spec must contain a non-empty 'targets' array",
            field="target_spec.targets",
        )
    return document


def build_targets_from_spec(
    document: Mapping[str, Any], seed: int
) -> tuple[List[core.DetectionTarget], List[Dict[str, Any]]]:
    """Normalizes every target in a spec via the frozen C++ adapters.

    Args:
        document: A validated spec from :func:`load_target_spec`.
        seed: Determinism seed for ``TargetNormalizer``.

    Returns:
        ``(targets, datasets)`` where ``datasets`` mirrors the reference target
        dataset shape consumed by the report and the Open3D heat map.

    Raises:
        ConfigError: On any malformed or inconsistent target entry.
    """
    normalizer = core.TargetNormalizer(int(seed))
    targets: List[core.DetectionTarget] = []
    datasets: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    for index, item in enumerate(document["targets"]):
        field = f"target_spec.targets[{index}]"
        if not isinstance(item, Mapping):
            raise ConfigError(f"{field} must be an object", field=field)
        target_id = str(item.get("id") or "").strip()
        if not target_id:
            raise ConfigError(
                f"{field}.id must be a non-empty string", field=f"{field}.id"
            )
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

        if source_kind == "cad_face":
            selection = core.CadFeatureSelection()
            selection.feature_id = target_id
            selection.kind = core.TargetKind.CAD_FACE
            selection.support_points = _points(
                item.get("support_points_mm"), f"{field}.support_points_mm"
            )
            if "normal_hint" in item:
                selection.normal_hint = _vec3(item["normal_hint"], f"{field}.normal_hint")
            if "u_direction" in item:
                selection.u_direction = _vec3(item["u_direction"], f"{field}.u_direction")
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
                region.sensor_hint = _vec3(item["sensor_hint"], f"{field}.sensor_hint")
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
            spec.axis = _vec3(item.get("axis", [0.0, 0.0, 1.0]), f"{field}.axis")
            spec.u_direction = _vec3(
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

        if "kind" in item:
            kind_raw = str(item["kind"]).strip().upper()
            if kind_raw not in _KINDS:
                raise ConfigError(
                    f"{field}.kind must be one of {tuple(_KINDS)}, got {kind_raw!r}",
                    field=f"{field}.kind",
                )
            target.kind = _KINDS[kind_raw]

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
