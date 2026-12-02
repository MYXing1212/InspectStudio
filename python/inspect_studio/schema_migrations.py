# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""sensors.json schema migration: ``0.1`` -> ``2.0`` (design §5.3, §10.1).

The legacy ``configs/sensors.json`` mixes three kinds of data: public
reference values, ``null`` placeholders for anything the vendor did not
publish, and an explicit ``simulation_assumptions`` block.  Schema 2.0
replaces it with one Scanner *template* per sensor key, and this module is
the only sanctioned way to get from one to the other.

Rules that the migration must never break:

* a formal field that is ``null`` stays ``None`` after migration – it is
  never filled from ``simulation_assumptions`` (the caller decides whether a
  simulation run may read the assumptions, which travel unmodified under
  ``extensions.simulation_assumptions``);
* nothing is guessed.  ``working_distance.min_mm/max_mm`` do not exist in
  schema 0.1, so they migrate as ``None`` plus a warning;
* a migrated document is a *compatibility* document
  (``MigrationResult.compat_mode``): it may feed a simulation, never a
  production export, and its provenance says so.

Only the standard library is used; no dependency on ``inspect_core``.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from inspect_studio.config import SENSOR_TYPES, ConfigError

__all__ = [
    "LEGACY_SCHEMA_VERSION",
    "LATEST_SCHEMA_VERSION",
    "MIGRATION_TIMESTAMP_UTC",
    "MigrationResult",
    "coded_error",
    "detect_schema_version",
    "looks_like_legacy_sensor",
    "migrate_sensors_document",
    "migrate_sensors_file",
    "sensor_document_to_capabilities",
    "version_is_newer_than_latest",
]

LEGACY_SCHEMA_VERSION = "0.1"
LATEST_SCHEMA_VERSION = "2.0"

#: Fixed audit timestamp for migrated/capability templates so that the output
#: is byte-for-byte reproducible (the real migration time is not a property of
#: the data).  Same convention as the §10.1 example.
MIGRATION_TIMESTAMP_UTC = "2026-12-01T00:00:00Z"

#: Engineering FOV consistency tolerance written into migrated templates that
#: carry both angles and a reference footprint (see `_migrate_sensor`).  The
#: kernel default is 1e-6; 1e-3 is what two-decimal legacy angles support.
FOV_CONSISTENCY_TOLERANCE_MIGRATED = 1e-3

_TEMPLATE_UNITS: Dict[str, str] = {"length": "mm", "angle": "deg", "time": "s"}

#: Legacy sensor keys that are consumed by an explicit mapping rule below.
_MAPPED_SENSOR_KEYS = frozenset(
    {
        "type",
        "enabled",
        "model_name",
        "fov_width_deg",
        "fov_height_deg",
        "dof_min_mm",
        "dof_max_mm",
        "working_distance_mm",
        "max_incidence_deg",
        "best_incidence_deg",
        "accuracy_mm",
        "point_spacing_mm",
        "repeatability_mm",
        "frame_width_mm",
        "frame_height_mm",
        "frame_width_station",
    }
)

#: Legacy keys that become ``extensions.structured_light`` members verbatim.
_STRUCTURED_LIGHT_KEYS = (
    "line_count",
    "sweep_steps",
    "stripe_width_mm",
    "line_spacing_deg",
    "phase_steps",
    "exposure_time_s",
    "pattern",
    "laser_color",
    "scan_mode",
    "phase_period_s",
    "frame_time_s",
)

WarningDetails = List[Dict[str, str]]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class CodedConfigError(ConfigError):
    """A :class:`ConfigError` whose ``code`` is not ``CONFIG_INVALID``.

    ``config.ConfigError`` hard-codes ``code = CONFIG_INVALID`` as a class
    attribute and its ``to_payload`` only exposes ``field``/``violations``.
    The scanner contract (design §10.5) needs ``VERSION_UNSUPPORTED``,
    ``TEMPLATE_CONFLICT`` and ``TEMPLATE_IO_ERROR`` with free-form
    ``details``.  Instances are still ``ConfigError`` for every caller that
    only catches the base class.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        field: Optional[str] = None,
        violations: Optional[Sequence[Mapping[str, Any]]] = None,
        details: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(message, field=field, violations=violations)
        self.code = str(code)
        self.details: Dict[str, Any] = copy.deepcopy(dict(details or {}))

    def to_payload(self) -> Dict[str, Any]:
        payload = super().to_payload()
        payload["details"] = {**payload["details"], **copy.deepcopy(self.details)}
        return payload


def coded_error(
    code: str,
    message: str,
    *,
    field: Optional[str] = None,
    violations: Optional[Sequence[Mapping[str, Any]]] = None,
    details: Optional[Mapping[str, Any]] = None,
) -> CodedConfigError:
    """Builds a :class:`ConfigError` carrying a non-default machine code."""
    return CodedConfigError(code, message, field=field, violations=violations, details=details)


def _invalid(message: str, *, field_name: Optional[str] = None) -> CodedConfigError:
    return coded_error("CONFIG_INVALID", message, field=field_name)


def _version_unsupported(message: str, *, version: Optional[str] = None) -> CodedConfigError:
    details: Dict[str, Any] = {"latest_supported": LATEST_SCHEMA_VERSION}
    if version is not None:
        details["schema_version"] = version
    return coded_error("VERSION_UNSUPPORTED", message, details=details)


# ---------------------------------------------------------------------------
# Version detection
# ---------------------------------------------------------------------------
def _version_key(version: str) -> Optional[tuple]:
    """``"2.0" -> (2, 0)``; ``None`` when the text is not dotted integers."""
    parts = version.split(".")
    if not parts or not parts[0]:
        return None
    try:
        return tuple(int(part) for part in parts)
    except ValueError:
        return None


def detect_schema_version(document: Mapping[str, Any]) -> str:
    """Returns the ``schema_version`` of *document* as a normalised string.

    Numbers are accepted and rendered like JSON floats would be (``0.1`` ->
    ``"0.1"``, ``2`` -> ``"2.0"``).  A missing, boolean or non-scalar
    ``schema_version`` is ``CONFIG_INVALID``; the *value* is not judged here –
    :func:`migrate_sensors_document` decides whether it can be handled.
    """
    if not isinstance(document, Mapping):
        raise _invalid("document must be a JSON object", field_name="schema_version")
    raw = document.get("schema_version")
    if raw is None:
        raise _invalid("schema_version is missing", field_name="schema_version")
    if isinstance(raw, bool):
        raise _invalid("schema_version must be a string", field_name="schema_version")
    if isinstance(raw, (int, float)):
        if not math.isfinite(raw):
            raise _invalid("schema_version must be finite", field_name="schema_version")
        return repr(float(raw))
    if isinstance(raw, str):
        return raw.strip()
    raise _invalid("schema_version must be a string", field_name="schema_version")


def version_is_newer_than_latest(version: str) -> bool:
    """``True`` when *version* parses as dotted integers above ``2.0``."""
    key = _version_key(version)
    return key is not None and key > _version_key(LATEST_SCHEMA_VERSION)  # type: ignore[operator]


def looks_like_legacy_sensor(document: Mapping[str, Any]) -> bool:
    """``True`` for a bare schema 0.1 ``sensors.<key>`` fragment (no ``schema_version``).

    A fragment is recognised by its ``type`` (one of the sensor types) plus at
    least one legacy field name; this is the only case where a document
    without ``schema_version`` is accepted, and only by
    :func:`inspect_studio.scanner_templates.import_template`.
    """
    if not isinstance(document, Mapping) or "schema_version" in document:
        return False
    if document.get("type") not in SENSOR_TYPES:
        return False
    return any(key in document for key in _MAPPED_SENSOR_KEYS | set(_STRUCTURED_LIGHT_KEYS) if key not in {"type"})


# ---------------------------------------------------------------------------
# Migration
# ---------------------------------------------------------------------------
@dataclass
class MigrationResult:
    """Result of migrating one sensors document.

    Attributes:
        document: The schema ``2.0`` document (always a deep copy).
        source_version: Version that was read.
        target_version: :data:`LATEST_SCHEMA_VERSION`.
        migration_warnings: Sorted, de-duplicated machine warning codes.
        compat_mode: ``True`` when the document was migrated from a legacy
            schema.  Such a document may only feed a simulation and must never
            bypass schema/version/digest bookkeeping.
        warning_details: One record per warning occurrence (``code``,
            ``sensor``, ``field``, ``message``) – the un-duplicated view.
    """

    document: Dict[str, Any]
    source_version: str
    target_version: str
    migration_warnings: List[str]
    compat_mode: bool
    warning_details: WarningDetails = field(default_factory=list)


def _audit_block() -> Dict[str, Any]:
    return {
        "created_by": "migrated",
        "modified_by": "migrated",
        "created_at_utc": MIGRATION_TIMESTAMP_UTC,
        "modified_at_utc": MIGRATION_TIMESTAMP_UTC,
        "change_set": [],
        "source_preset": None,
    }


def _migrate_sensor(
    key: str,
    sensor: Mapping[str, Any],
    assumptions: Optional[Mapping[str, Any]],
    assumption_note: Any,
    source_notes: Dict[str, Any],
    warn,
) -> Dict[str, Any]:
    if not isinstance(sensor, Mapping):
        raise _invalid(f"sensors.{key} must be a JSON object", field_name=f"sensors.{key}")

    get = sensor.get
    horizontal = get("fov_width_deg")
    vertical = get("fov_height_deg")
    width = get("frame_width_mm")
    height = get("frame_height_mm")
    station = get("frame_width_station")
    best_wd = get("working_distance_mm")
    dof_near = get("dof_min_mm")
    dof_far = get("dof_max_mm")
    max_inc = get("max_incidence_deg")
    best_inc = get("best_incidence_deg")

    if horizontal is None and vertical is None and width is None and height is None:
        warn("fov_incomplete", key, "fov", "no FOV angle or footprint value in the legacy document")
    if best_inc is None:
        # UI default only (design §5.2); explicitly *not* a hardware optimum.
        best_inc = 0.0
        warn(
            "best_incidence_ui_default",
            key,
            "incidence.best_deg",
            "best_incidence_deg was absent; 0.0 is a UI default, not a hardware-optimum claim",
        )
    if max_inc is None:
        warn("max_incidence_missing", key, "incidence.max_deg", "max_incidence_deg is null")
    if best_wd is None:
        warn("working_distance_best_missing", key, "working_distance.best_mm", "working_distance_mm is null")
    # Schema 0.1 has no working-distance range at all: min/max stay null, never guessed.
    warn(
        "working_distance_range_incomplete",
        key,
        "working_distance.min_mm",
        "schema 0.1 has no working_distance range; min_mm/max_mm are left null",
    )
    if dof_near is None or dof_far is None:
        warn("dof_incomplete", key, "dof", "dof_min_mm/dof_max_mm is null")

    if horizontal is not None or vertical is not None:
        representation = "angles"
    elif width is not None or height is not None:
        representation = "footprint"
    else:
        representation = "angles"

    # Schema 0.1 stores the FOV twice: reverse-computed, rounded angles
    # (38.26/21.94 deg) AND the frame they were derived from (340x190 mm @ 490).
    # They agree only to ~2e-4 relative, so the kernel's 1e-6 default would
    # reject every migrated document. We declare the engineering tolerance the
    # data actually supports instead of hiding it (design §5.2: "或配置明确的
    # 工程 tolerance"); the warning keeps the relaxation auditable.
    consistency_tolerance: Optional[float] = None
    if (horizontal is not None or vertical is not None) and (width is not None or height is not None):
        consistency_tolerance = FOV_CONSISTENCY_TOLERANCE_MIGRATED
        warn(
            "fov_consistency_tolerance_declared",
            key,
            "fov.consistency_tolerance",
            f"legacy angles are rounded reverse-computed values; consistency_tolerance set to {FOV_CONSISTENCY_TOLERANCE_MIGRATED}",
        )

    structured_light: Dict[str, Any] = {}
    for name in _STRUCTURED_LIGHT_KEYS:
        if name in sensor:
            structured_light[name] = copy.deepcopy(sensor[name])
    # imaging and any other unmapped key travel verbatim as well (§5.3: "保留原始字段和来源").
    for name, value in sensor.items():
        if name in _MAPPED_SENSOR_KEYS or name in structured_light:
            continue
        if isinstance(name, str) and name.startswith("_note"):
            continue
        structured_light[name] = copy.deepcopy(value)

    extensions: Dict[str, Any] = {"structured_light": structured_light}
    if sensor.get("enabled") is not None or sensor.get("type") is not None:
        extensions["legacy_sensor"] = {
            "enabled": copy.deepcopy(sensor.get("enabled")),
            "type": copy.deepcopy(sensor.get("type")),
            "_note": "carried over from schema 0.1 sensors.<key>; informational only",
        }
    if assumptions is not None:
        block = copy.deepcopy(dict(assumptions))
        if assumption_note is not None and "_note" not in block:
            block = {"_note": copy.deepcopy(assumption_note), **block}
        extensions["simulation_assumptions"] = block
        warn(
            "simulation_assumptions_are_not_calibration",
            key,
            "extensions.simulation_assumptions",
            "simulation assumptions were carried over verbatim; they are not calibrated hardware values",
        )

    provenance: Dict[str, Any] = {
        "status": "simulation_assumption",
        "source": "migrated_from_schema_0.1",
        "calibration_id": None,
        "source_note": copy.deepcopy(sensor.get("_note")),
        "source_notes": copy.deepcopy(source_notes),
    }

    return {
        "schema_version": LATEST_SCHEMA_VERSION,
        "template_id": key,
        "config_version": 1,
        "model_name": copy.deepcopy(get("model_name")),
        "sensor_type": copy.deepcopy(get("type")),
        "units": dict(_TEMPLATE_UNITS),
        "fov": {
            "shape": "rectangle",
            "representation": representation,
            "horizontal_deg": copy.deepcopy(horizontal),
            "vertical_deg": copy.deepcopy(vertical),
            "reference_working_distance_mm": copy.deepcopy(best_wd),
            "reference_footprint_mm": {
                "width": copy.deepcopy(width),
                "height": copy.deepcopy(height),
            },
            "reference_footprint_station": copy.deepcopy(station),
            "consistency_tolerance": consistency_tolerance,
            "vs_working_distance": [],
        },
        "working_distance": {
            # Schema 0.1 has no working-distance range: left unknown on purpose (never guessed).
            "min_mm": None,
            "max_mm": None,
            "best_mm": copy.deepcopy(best_wd),
            "min_scan_distance_mm": None,
        },
        "dof": {"near_mm": copy.deepcopy(dof_near), "far_mm": copy.deepcopy(dof_far)},
        "incidence": {"best_deg": best_inc, "max_deg": copy.deepcopy(max_inc)},
        "occlusion": {"policy": "reject", "tolerance": 0.0, "margin_mm": 0.0},
        "resolution": {
            "point_spacing_mm": copy.deepcopy(get("point_spacing_mm")),
            "lateral_resolution_mm": None,
            "depth_resolution_mm": copy.deepcopy(get("accuracy_mm")),
            "repeatability_mm": copy.deepcopy(get("repeatability_mm")),
        },
        "extensions": extensions,
        "provenance": provenance,
        "audit": _audit_block(),
    }


def migrate_sensors_document(document: Mapping[str, Any]) -> MigrationResult:
    """Migrates a sensors document to :data:`LATEST_SCHEMA_VERSION`.

    * schema ``0.1`` is migrated (``compat_mode=True``) with every sensor
      turned into a Scanner template under ``sensors.<key>``;
    * schema ``2.0`` is returned unchanged (deep copy, ``compat_mode=False``);
    * anything newer, or an older version without a migration path, raises
      ``VERSION_UNSUPPORTED`` – there is never an automatic downgrade.
    """
    version = detect_schema_version(document)
    if version == LATEST_SCHEMA_VERSION:
        return MigrationResult(
            document=copy.deepcopy(dict(document)),
            source_version=LATEST_SCHEMA_VERSION,
            target_version=LATEST_SCHEMA_VERSION,
            migration_warnings=[],
            compat_mode=False,
        )
    if version_is_newer_than_latest(version):
        raise _version_unsupported(
            f"schema_version {version} is newer than the supported {LATEST_SCHEMA_VERSION}; "
            "upgrade the software or migrate manually (no automatic downgrade)",
            version=version,
        )
    if version != LEGACY_SCHEMA_VERSION:
        raise _version_unsupported(
            f"schema_version {version} has no migration path to {LATEST_SCHEMA_VERSION}",
            version=version,
        )

    sensors = document.get("sensors")
    if not isinstance(sensors, Mapping):
        raise _invalid("sensors must be a JSON object", field_name="sensors")
    raw_assumptions = document.get("simulation_assumptions")
    if raw_assumptions is None:
        raw_assumptions = {}
    if not isinstance(raw_assumptions, Mapping):
        raise _invalid("simulation_assumptions must be a JSON object", field_name="simulation_assumptions")
    raw_notes = document.get("_notes")
    notes: Mapping[str, Any] = raw_notes if isinstance(raw_notes, Mapping) else {}

    details: WarningDetails = []
    codes: set = set()

    def warn(code: str, sensor_key: str, pointer: str, message: str) -> None:
        codes.add(code)
        details.append({"code": code, "sensor": sensor_key, "field": pointer, "message": message})

    warn(
        "compat_mode_simulation_only",
        "*",
        "schema_version",
        "document was migrated from schema 0.1; simulation use only, never a production export",
    )

    migrated: Dict[str, Any] = {}
    for key in sensors:
        if not isinstance(key, str) or not key:
            raise _invalid("sensor keys must be non-empty strings", field_name="sensors")
        prefix = f"{key}."
        source_notes = {name: value for name, value in notes.items() if isinstance(name, str) and name.startswith(prefix)}
        migrated[key] = _migrate_sensor(
            key,
            sensors[key],
            raw_assumptions.get(key),
            raw_assumptions.get("_note"),
            source_notes,
            warn,
        )

    output = copy.deepcopy({k: v for k, v in document.items() if k != "sensors"})
    output["schema_version"] = LATEST_SCHEMA_VERSION
    output["sensors"] = migrated
    # The assumptions now live next to the sensor they belong to.
    output.pop("simulation_assumptions", None)
    output["migration"] = {
        "source_version": LEGACY_SCHEMA_VERSION,
        "target_version": LATEST_SCHEMA_VERSION,
        "migrated_at_utc": MIGRATION_TIMESTAMP_UTC,
        "compat_mode": True,
        "migration_warnings": sorted(codes),
        "_note": "compatibility document: simulation only; formal fields that were null stay null",
    }
    return MigrationResult(
        document=output,
        source_version=LEGACY_SCHEMA_VERSION,
        target_version=LATEST_SCHEMA_VERSION,
        migration_warnings=sorted(codes),
        compat_mode=True,
        warning_details=details,
    )


def _read_json_text(text: str, *, label: str) -> Any:
    try:
        return json.loads(text)
    except ValueError as exc:
        raise _invalid(f"{label}: invalid JSON ({exc})", field_name=label) from exc


def migrate_sensors_file(path: str | Path) -> MigrationResult:
    """Reads (``utf-8-sig``) and migrates the sensors document at *path*."""
    file_path = Path(path)
    label = file_path.name
    try:
        text = file_path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise _invalid(f"configuration file not found: {label}", field_name=label) from exc
    except OSError as exc:
        raise coded_error(
            "TEMPLATE_IO_ERROR",
            f"cannot read {label}: {exc}",
            field=label,
            details={"path": str(file_path)},
        ) from exc
    document = _read_json_text(text, label=label)
    if not isinstance(document, Mapping):
        raise _invalid(f"{label}: top-level value must be a JSON object", field_name=label)
    return migrate_sensors_document(document)


def sensor_document_to_capabilities(document: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Returns ``{sensor_key: Scanner template}`` for a schema ``2.0`` sensors document.

    The document must already be migrated; a legacy document is rejected with
    ``VERSION_UNSUPPORTED`` so that compatibility mode can never be entered
    implicitly (call :func:`migrate_sensors_document` first).
    """
    version = detect_schema_version(document)
    if version_is_newer_than_latest(version):
        raise _version_unsupported(
            f"schema_version {version} is newer than the supported {LATEST_SCHEMA_VERSION}",
            version=version,
        )
    if version != LATEST_SCHEMA_VERSION:
        raise _version_unsupported(
            f"schema_version {version} must be migrated to {LATEST_SCHEMA_VERSION} before use",
            version=version,
        )
    sensors = document.get("sensors")
    if not isinstance(sensors, Mapping):
        raise _invalid("sensors must be a JSON object", field_name="sensors")
    capabilities: Dict[str, Dict[str, Any]] = {}
    for key in sensors:
        block = sensors[key]
        if not isinstance(block, Mapping):
            raise _invalid(f"sensors.{key} must be a JSON object", field_name=f"sensors.{key}")
        template = copy.deepcopy(dict(block))
        if "schema_version" not in template:
            # A bare 2.0 sensor block: give it the template envelope.
            template = {
                "schema_version": LATEST_SCHEMA_VERSION,
                "template_id": key,
                "config_version": 1,
                "units": dict(_TEMPLATE_UNITS),
                "audit": _audit_block(),
                **template,
            }
        capabilities[str(key)] = template
    return capabilities
