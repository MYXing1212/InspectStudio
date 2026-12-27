# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configuration loading, dotted-path overrides and structural validation.

This module is the single place where T05 reads ``configs/*.json``. It is
deliberately free of any dependency on :mod:`inspect_core`: validation is a
pure JSON-shape concern, so it can run (and be unit tested) without the C++
extension being importable.

Design references:
  * ``docs/design/02-接口契约与配置规范.md`` §1.3 (naming/units/error codes),
    §3–§6 (field dictionaries) and §7 step 3 (structural validation rules).
  * ``docs/design/01-系统架构与任务分解.md`` §9.3 (JSON, ``schema_version`` /
    ``_note`` mandatory) and §9.5 (``CONFIG_INVALID`` on failure).

Two levels of checking are provided, matching the two layers named in the
contract:

``validate_structure``
    Always run on load. Accepts the T01 skeleton (``null`` / ``"TODO_CONFIRM"``
    placeholders) but rejects anything structurally impossible: bad DOF, a
    joint whose ``q_min >= q_max``, a non-cubic 4-quaternion, two kinematics
    sources at once, a non-stereo Tracker, out-of-envelope workpiece size, ...

``unresolved_fields``
    The run-readiness scan. It *reports* every ``null`` / ``"TODO_CONFIRM"``
    leaf instead of silently substituting a default. The CLI surfaces this list
    in its JSON output, and every value the kernel actually consumes comes from
    the explicit ``simulation_assumptions`` block that ships in ``configs/`` –
    never from a hard-coded fallback in code.
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

__all__ = [
    "COLLISION_MODES",
    "CONFIG_ERROR_CODE",
    "CONFIG_FILE_NAMES",
    "CONFIG_ROOT_KEYS",
    "ConfigError",
    "FIDELITY_LEVELS",
    "FIDELITY_TO_COLLISION_MODE",
    "LoadedConfig",
    "PLACEHOLDER_STRING",
    "SENSOR_TYPES",
    "WORKPIECE_ENVELOPE_MM",
    "apply_overrides",
    "default_config_dir",
    "load_config",
    "parse_override",
    "validate_structure",
]

CONFIG_ERROR_CODE = "CONFIG_INVALID"
CONFIG_ROOT_KEYS: Tuple[str, ...] = ("cell", "robot", "sensors", "fidelity")
CONFIG_FILE_NAMES: Dict[str, str] = {key: f"{key}.json" for key in CONFIG_ROOT_KEYS}

FIDELITY_LEVELS: Tuple[str, ...] = ("low", "mid", "high")
FIDELITY_TO_COLLISION_MODE: Dict[str, str] = {
    "low": "fast",
    "mid": "balanced",
    "high": "precise",
}
COLLISION_MODES: Tuple[str, ...] = ("fast", "balanced", "precise")
SENSOR_TYPES: Tuple[str, ...] = (
    "area_structured_light",
    "multi_line_structured_light",
)

PLACEHOLDER_STRING = "TODO_CONFIRM"

#: Allowed workpiece envelope in mm (contract §5, rule 4 / research §5.4).
WORKPIECE_ENVELOPE_MM: Dict[str, Tuple[float, float]] = {
    "length_mm": (300.0, 600.0),
    "width_mm": (200.0, 400.0),
    "height_mm": (100.0, 300.0),
}

#: Keys that carry documentation rather than data and are skipped by the
#: placeholder scan (contract §1.2).
_DOCUMENTATION_KEYS = frozenset({"_note", "_notes"})

#: ``cell.seed`` also reaches ``PlanInputFingerprint::seed`` (``int``, i.e.
#: signed 32-bit, ExportGate.h), ``PlannerSettings::seed`` (``std::uint32_t``)
#: and ``KernelParams/Config::seed`` (uint64). The tightest of these domains
#: is the signed 32-bit fingerprint field: 2**31 passed validation and blew up
#: inside a pybind11 setter as an INTERNAL TypeError (exit 5) instead of
#: CONFIG_INVALID.
CELL_SEED_MAX = 0x7FFFFFFF


class ConfigError(RuntimeError):
    """A ``CONFIG_INVALID`` failure with a machine-readable field path.

    Mirrors the C++ ``InspectError`` shape so the CLI can emit one error format
    for both layers: ``args[0]`` on the C++ side is ``{code, message, details}``
    and :meth:`to_payload` produces exactly that dictionary here.

    Attributes:
        code: Always :data:`CONFIG_ERROR_CODE`.
        field: Dotted path of the offending value, or ``None``.
        violations: Every violation found, as ``{field, message}`` dicts. The
            structural validator reports all problems at once instead of
            stopping at the first one, so a field-by-field fix pass is possible.
    """

    code = CONFIG_ERROR_CODE

    def __init__(
        self,
        message: str,
        *,
        field: Optional[str] = None,
        violations: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> None:
        super().__init__(message)
        self.message = str(message)
        self.field = field
        self.violations: List[Dict[str, Any]] = [
            dict(item) for item in (violations or [])
        ]

    def to_payload(self) -> Dict[str, Any]:
        """Returns the ``{status, code, message, details}`` error dictionary."""
        details: Dict[str, Any] = {}
        if self.field is not None:
            details["field"] = self.field
        if self.violations:
            details["violations"] = [dict(item) for item in self.violations]
            details["violation_count"] = len(self.violations)
        return {
            "status": "error",
            "code": self.code,
            "message": self.message,
            "details": details,
        }


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def default_config_dir() -> Path:
    """Returns the ``configs/`` directory next to the repository root.

    The repository layout puts this module at ``<root>/python/inspect_studio/``,
    so ``parents[2]`` is the root. Installed wheels do not ship ``configs/``
    (they are deployment data, not code), hence the fallback to ``./configs``.
    """
    candidate = Path(__file__).resolve().parents[2] / "configs"
    if candidate.is_dir():
        return candidate
    return Path.cwd() / "configs"


# ---------------------------------------------------------------------------
# Dotted-path overrides
# ---------------------------------------------------------------------------
def parse_override(text: str, *, index: int = 0) -> Tuple[str, Tuple[str, ...], Any]:
    """Parses one ``root.a.b=value`` override.

    The first segment must name one of the four configuration roots so that an
    override can never land in an ambiguous document.

    Args:
        text: The raw ``KEY=VALUE`` string from ``--set``.
        index: Positional index of the override, used only in error messages.

    Returns:
        ``(root, path_without_root, value)`` where ``value`` is the result of
        ``json.loads`` when the right-hand side is valid JSON, else the raw
        string (so enum names such as ``area_structured_light`` need no quotes).

    Raises:
        ConfigError: Malformed override, unknown root, or an empty path.
    """
    if not isinstance(text, str) or "=" not in text:
        raise ConfigError(
            f"override #{index} is not of the form <root>.<path>=<value>: {text!r}",
            field=f"overrides[{index}]",
        )
    key, _, raw_value = text.partition("=")
    key = key.strip()
    if not key:
        raise ConfigError(
            f"override #{index} has an empty key: {text!r}",
            field=f"overrides[{index}]",
        )
    segments = key.split(".")
    if len(segments) < 2:
        raise ConfigError(
            f"override #{index} must name a value below a config root, "
            f"e.g. cell.scene.candidate_pose_count=8: {text!r}",
            field=f"overrides[{index}]",
        )
    root = segments[0]
    if root not in CONFIG_ROOT_KEYS:
        raise ConfigError(
            f"override #{index} uses unknown config root {root!r}",
            field=f"overrides[{index}].root",
            violations=[
                {
                    "field": f"overrides[{index}].root",
                    "message": f"unknown root {root!r}",
                    "allowed": list(CONFIG_ROOT_KEYS),
                }
            ],
        )
    path = tuple(segments[1:])
    if not path or any(not segment for segment in path):
        raise ConfigError(
            f"override #{index} contains an empty path segment: {text!r}",
            field=f"overrides[{index}].path",
        )
    for segment in path:
        if any(character.isspace() for character in segment):
            raise ConfigError(
                f"override #{index} has a path segment with whitespace: {text!r}",
                field=f"overrides[{index}].path",
                violations=[
                    {
                        "field": f"overrides[{index}].path",
                        "message": f"path segment {segment!r} must not contain whitespace",
                    }
                ],
            )
    stripped = raw_value.strip()
    try:
        value: Any = json.loads(stripped)
    except json.JSONDecodeError:
        value = stripped
    return root, path, value


#: Optional configuration keys recognised by :class:`LoadedConfig` accessors
#: even though the shipped documents omit them; ``--set`` may create them.
_OPTIONAL_OVERRIDE_PATHS: Dict[str, Tuple[str, ...]] = {
    "cell": ("scene.workpiece_translation_mm",),
}

_READ_ONLY_OVERRIDE_KEYS = frozenset({"schema_version"})


def _collect_override_targets(node: Any, prefix: str = "") -> Tuple[set, set]:
    """Collects the dotted paths of every data key below *node*.

    Documentation keys (``_note`` / ``_notes`` and anything else starting with
    an underscore) and root ``schema_version`` values are metadata, not data:
    overrides may not touch them. The result is ``(known_paths,
    container_paths)``, both using paths relative to the configuration root.
    """
    known: set = set()
    containers: set = set()
    if isinstance(node, Mapping):
        for key, value in node.items():
            name = str(key)
            if name.startswith("_"):
                continue
            if not prefix and name in _READ_ONLY_OVERRIDE_KEYS:
                continue
            path = f"{prefix}.{name}" if prefix else name
            known.add(path)
            if isinstance(value, Mapping):
                containers.add(path)
                child_known, child_containers = _collect_override_targets(value, path)
                known |= child_known
                containers |= child_containers
    return known, containers


def _override_suggestions(relative: str, root: str, known: set) -> List[str]:
    """Returns close known override paths for a mistyped key.

    Leaf names under the same parent are compared first, so
    ``cell.scene.candidate_pose_cnt`` suggests ``cell.scene.candidate_pose_count``
    instead of a look-alike full path; a full-path pass is the fallback for
    misspellings inside the parent path itself.
    """
    parent, _, leaf = relative.rpartition(".")
    same_parent = [
        item for item in known
        if item.rpartition(".")[0] == parent and item != relative
    ]
    leaf_matches = difflib.get_close_matches(
        leaf, [item.rpartition(".")[2] for item in same_parent], n=3, cutoff=0.6
    )
    suggestions: List[str] = []
    for match in leaf_matches:
        for item in same_parent:
            if item.rpartition(".")[2] == match:
                suggestions.append(f"{root}.{item}")
                break
    if suggestions:
        return suggestions
    return difflib.get_close_matches(
        f"{root}.{relative}",
        [f"{root}.{item}" for item in sorted(known)],
        n=2,
        cutoff=0.8,
    )


def apply_overrides(
    documents: MutableMapping[str, Dict[str, Any]],
    overrides: Iterable[str],
) -> Dict[str, Any]:
    """Applies dotted-path overrides in place.

    Every override must name a key that actually exists in the loaded
    documents (or a documented optional key such as
    ``cell.scene.workpiece_translation_mm``). A typo like
    ``cell.scene.tolerence_mm=0.1`` used to be written into the document and
    reported as applied while no planner code ever read it. Two overrides that
    resolve to the same path with different values are also rejected instead
    of silently letting the last one win (for example ``--part-offset`` versus
    ``--set cell.scene.workpiece_translation_mm=...``).

    Args:
        documents: Mapping ``{root: parsed_json}``; mutated.
        overrides: Raw ``KEY=VALUE`` strings.

    Returns:
        A ``{override_text: resolved_dotted_path}`` mapping for the report.

    Raises:
        ConfigError: On a malformed override, an unknown or read-only key, a
            conflicting duplicate path, or an override that would replace a
            non-container intermediate value.
    """
    applied: Dict[str, Any] = {}
    known: Dict[str, set] = {}
    containers: Dict[str, set] = {}
    seen: Dict[str, Tuple[int, str, str]] = {}
    for index, text in enumerate(overrides):
        root, path, value = parse_override(text, index=index)
        if root not in known:
            paths, container_paths = _collect_override_targets(documents.get(root, {}))
            for extra in _OPTIONAL_OVERRIDE_PATHS.get(root, ()):
                paths.add(extra)
            known[root] = paths
            containers[root] = container_paths
        dotted = f"{root}.{'.'.join(path)}"
        if any(segment.startswith("_") for segment in path) or (
            len(path) == 1 and path[0] in _READ_ONLY_OVERRIDE_KEYS
        ):
            raise ConfigError(
                f"override #{index} targets read-only configuration key {dotted!r}",
                field=f"overrides[{index}]",
                violations=[
                    {
                        "field": f"overrides[{index}]",
                        "message": f"{dotted} is documentation/metadata and cannot be overridden",
                        "path": dotted,
                    }
                ],
            )
        # Non-mutating descent check first, so descending through an existing
        # scalar keeps reporting that scalar's own field path.
        cursor: Any = documents[root]
        for position, segment in enumerate(path[:-1]):
            if not isinstance(cursor, dict):
                raise ConfigError(
                    f"override {text!r} descends through a non-object value at "
                    f"{root}.{'.'.join(path[:position])}",
                    field=f"{root}.{'.'.join(path[:position])}",
                )
            existing = cursor.get(segment)
            if existing is None:
                break
            if not isinstance(existing, dict):
                if isinstance(existing, list):
                    raise ConfigError(
                        f"override {text!r} cannot descend through the list "
                        f"{root}.{'.'.join(path[:position + 1])}; replace the whole "
                        f"list instead",
                        field=f"{root}.{'.'.join(path[:position + 1])}",
                    )
                raise ConfigError(
                    f"override {text!r} cannot descend through the scalar "
                    f"{root}.{'.'.join(path[: position + 1])}",
                    field=f"{root}.{'.'.join(path[: position + 1])}",
                )
            cursor = existing
        relative = ".".join(path)
        if relative not in known[root]:
            suggestions = _override_suggestions(relative, root, known[root])
            message = f"override #{index} sets unknown configuration key {dotted!r}"
            if suggestions:
                message += f" (did you mean {suggestions[0]!r}?)"
            raise ConfigError(
                message,
                field=f"overrides[{index}]",
                violations=[
                    {
                        "field": f"overrides[{index}]",
                        "message": f"unknown configuration key {dotted!r}",
                        "path": dotted,
                        "suggestions": suggestions,
                    }
                ],
            )
        if relative in containers[root] and not isinstance(value, Mapping):
            raise ConfigError(
                f"override #{index} replaces configuration object {dotted} with a "
                f"non-object value ({json.dumps(value, ensure_ascii=False)})",
                field=dotted,
                violations=[
                    {
                        "field": dotted,
                        "message": f"{dotted} is an object; override a key below it instead",
                    }
                ],
            )
        signature = json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
        previous = seen.get(dotted)
        if previous is not None:
            if previous[2] != signature:
                raise ConfigError(
                    f"override #{index} conflicts with override #{previous[0]} on "
                    f"{dotted}: {previous[1]!r} vs {text!r}",
                    field=f"overrides[{index}]",
                    violations=[
                        {
                            "field": f"overrides[{index}]",
                            "message": (
                                f"{dotted} is already set by override #{previous[0]} "
                                f"({previous[1]}) with a different value"
                            ),
                            "path": dotted,
                            "first_override": previous[1],
                            "second_override": text,
                        }
                    ],
                )
            applied[text] = dotted
            continue
        cursor = documents[root]
        for segment in path[:-1]:
            existing = cursor.get(segment)
            if not isinstance(existing, dict):
                existing = {}
                cursor[segment] = existing
            cursor = existing
        cursor[path[-1]] = copy.deepcopy(value)
        applied[text] = dotted
        seen[dotted] = (index, text, signature)
    return applied


# ---------------------------------------------------------------------------
# Small helpers used by the validator
# ---------------------------------------------------------------------------
def _is_number(value: Any) -> bool:
    """True for a finite JSON number (bools are explicitly excluded)."""
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    return value == value and value not in (float("inf"), float("-inf"))


def _quaternions_in(node: Any, prefix: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Collects every ``rotation_quat``-shaped object under ``prefix``."""
    found: List[Tuple[str, Dict[str, Any]]] = []
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if key in {"rotation_quat", "orientation"} and isinstance(value, dict):
                found.append((path, value))
            else:
                found.extend(_quaternions_in(value, path))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found.extend(_quaternions_in(value, f"{prefix}[{index}]"))
    return found


def _walk_placeholders(node: Any, prefix: str) -> List[str]:
    """Returns every dotted path whose leaf is ``null`` or ``TODO_CONFIRM``."""
    found: List[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key in _DOCUMENTATION_KEYS:
                continue
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, (dict, list)):
                found.extend(_walk_placeholders(value, path))
            elif value is None:
                found.append(path)
            elif isinstance(value, str) and value == PLACEHOLDER_STRING:
                found.append(path)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found.extend(_walk_placeholders(value, f"{prefix}[{index}]"))
    return found


def _get(document: Mapping[str, Any], path: str, default: Any = None) -> Any:
    """Reads ``a.b.c`` out of a nested mapping; ``default`` when absent."""
    cursor: Any = document
    for segment in path.split("."):
        if not isinstance(cursor, Mapping) or segment not in cursor:
            return default
        cursor = cursor[segment]
    return cursor


def _require_mapping(
    document: Mapping[str, Any],
    path: str,
    violations: List[Dict[str, Any]],
    root: str,
) -> Mapping[str, Any]:
    """Returns the mapping at ``path``, recording a violation when it is absent."""
    value = _get(document, path)
    if not isinstance(value, Mapping):
        violations.append(
            {
                "field": f"{root}.{path}",
                "message": f"expected an object at {path}, got {type(value).__name__}",
            }
        )
        return {}
    return value


# ---------------------------------------------------------------------------
# Structural validation (contract §7 step 3)
# ---------------------------------------------------------------------------
def validate_structure(documents: Mapping[str, Mapping[str, Any]]) -> None:
    """Validates the four documents against the frozen field dictionaries.

    Accepts the T01 skeleton (placeholders are *not* errors at this layer) but
    rejects anything structurally impossible. Every problem is collected before
    raising so one pass can fix all of them.

    Args:
        documents: ``{root: parsed_json}`` for the four config files.

    Raises:
        ConfigError: If any structural rule fails; ``violations`` lists them all.
    """
    violations: List[Dict[str, Any]] = []

    for root in CONFIG_ROOT_KEYS:
        if root not in documents:
            violations.append({"field": root, "message": "configuration document missing"})
            continue
        document = documents[root]
        if not isinstance(document, Mapping):
            violations.append(
                {"field": root, "message": "configuration document is not an object"}
            )
            continue
        schema_version = document.get("schema_version")
        if not isinstance(schema_version, str) or not schema_version:
            violations.append(
                {
                    "field": f"{root}.schema_version",
                    "message": "mandatory string field is missing or empty",
                }
            )
        if not isinstance(document.get("_note"), str):
            violations.append(
                {"field": f"{root}._note", "message": "mandatory string field is missing"}
            )

    robot = documents.get("robot") or {}
    sensors = documents.get("sensors") or {}
    cell = documents.get("cell") or {}
    fidelity = documents.get("fidelity") or {}

    # ---- robot.json -------------------------------------------------------
    dof = _get(robot, "robot.dof")
    if not isinstance(dof, int) or isinstance(dof, bool) or dof != 6:
        violations.append(
            {
                "field": "robot.robot.dof",
                "message": f"decision D1 fixes dof=6, got {dof!r}",
            }
        )

    joints = _get(robot, "joints")
    if not isinstance(joints, list) or len(joints) != 6:
        violations.append(
            {
                "field": "robot.joints",
                "message": f"expected exactly 6 joints, got "
                f"{len(joints) if isinstance(joints, list) else type(joints).__name__}",
            }
        )
    else:
        for index, joint in enumerate(joints):
            if not isinstance(joint, Mapping):
                violations.append(
                    {
                        "field": f"robot.joints[{index}]",
                        "message": "joint entry is not an object",
                    }
                )
                continue
            if joint.get("index") != index:
                violations.append(
                    {
                        "field": f"robot.joints[{index}].index",
                        "message": f"expected index {index}, got {joint.get('index')!r}",
                    }
                )
            low = joint.get("q_min_rad")
            high = joint.get("q_max_rad")
            if _is_number(low) and _is_number(high) and float(low) >= float(high):
                violations.append(
                    {
                        "field": f"robot.joints[{index}].q_min_rad",
                        "message": f"q_min_rad ({low}) must be < q_max_rad ({high})",
                    }
                )

    kinematics_source = _get(robot, "robot.kinematics_source")
    if isinstance(kinematics_source, str) and kinematics_source != PLACEHOLDER_STRING:
        if kinematics_source not in {"dh", "urdf"}:
            violations.append(
                {
                    "field": "robot.robot.kinematics_source",
                    "message": f"must be one of dh | urdf, got {kinematics_source!r}",
                    "allowed": ["dh", "urdf"],
                }
            )
    dh_parameters = _get(robot, "dh_parameters")
    urdf_path = _get(robot, "urdf_reference.path")
    dh_filled = isinstance(dh_parameters, list) and len(dh_parameters) > 0
    urdf_filled = isinstance(urdf_path, str) and urdf_path != ""
    if dh_filled and urdf_filled:
        violations.append(
            {
                "field": "robot.dh_parameters",
                "message": "dh_parameters and urdf_reference.path are mutually "
                "exclusive; exactly one kinematics source may be filled",
            }
        )
    if kinematics_source == "dh":
        if not dh_filled or len(dh_parameters) != 6:
            violations.append(
                {
                    "field": "robot.dh_parameters",
                    "message": "kinematics_source='dh' requires 6 DH parameter entries",
                }
            )
    if kinematics_source == "urdf" and not urdf_filled:
        violations.append(
            {
                "field": "robot.urdf_reference.path",
                "message": "kinematics_source='urdf' requires urdf_reference.path",
            }
        )

    link_radii = _get(robot, "collision.link_radii_mm")
    if isinstance(link_radii, list) and link_radii:
        expected = (dof if isinstance(dof, int) and dof > 0 else 6) + 1
        if len(link_radii) != expected:
            violations.append(
                {
                    "field": "robot.collision.link_radii_mm",
                    "message": f"length must equal dof+1 = {expected}, "
                    f"got {len(link_radii)}",
                }
            )
        for index, radius in enumerate(link_radii):
            if not _is_number(radius) or float(radius) <= 0.0:
                violations.append(
                    {
                        "field": f"robot.collision.link_radii_mm[{index}]",
                        "message": f"capsule radius must be a positive number, got {radius!r}",
                    }
                )
    safety_margin = _get(robot, "collision.safety_margin_mm")
    if safety_margin is not None and (
        not _is_number(safety_margin) or float(safety_margin) < 0.0
    ):
        violations.append(
            {
                "field": "robot.collision.safety_margin_mm",
                "message": f"must be a number >= 0, got {safety_margin!r}",
            }
        )
    tool_length = _get(robot, "collision.tool_envelope_length_mm")
    if tool_length is not None and (
        not _is_number(tool_length) or float(tool_length) <= 0.0
    ):
        violations.append(
            {
                "field": "robot.collision.tool_envelope_length_mm",
                "message": f"must be a number > 0 when provided, got {tool_length!r}",
            }
        )
    collision_mode = _get(robot, "collision.mode")
    if isinstance(collision_mode, str) and collision_mode != PLACEHOLDER_STRING:
        if collision_mode not in COLLISION_MODES:
            violations.append(
                {
                    "field": "robot.collision.mode",
                    "message": f"must be one of {list(COLLISION_MODES)}, "
                    f"got {collision_mode!r}",
                    "allowed": list(COLLISION_MODES),
                }
            )

    # ---- sensors.json -----------------------------------------------------
    for sensor_name in SENSOR_TYPES:
        block = _require_mapping(sensors, f"sensors.{sensor_name}", violations, "sensors")
        if block and block.get("type") != sensor_name:
            violations.append(
                {
                    "field": f"sensors.sensors.{sensor_name}.type",
                    "message": f"expected {sensor_name!r}, got {block.get('type')!r}",
                }
            )
        dof_min = block.get("dof_min_mm") if block else None
        dof_max = block.get("dof_max_mm") if block else None
        if _is_number(dof_min) and _is_number(dof_max) and float(dof_max) <= float(dof_min):
            violations.append(
                {
                    "field": f"sensors.sensors.{sensor_name}.dof_max_mm",
                    "message": f"dof_max_mm ({dof_max}) must be > dof_min_mm ({dof_min})",
                }
            )

    # ---- cell.json --------------------------------------------------------
    cameras = _get(cell, "tracker.cameras")
    if not isinstance(cameras, list) or len(cameras) != 2:
        violations.append(
            {
                "field": "cell.tracker.cameras",
                "message": "decision D4 fixes a two-camera (stereo) Tracker, "
                f"got {len(cameras) if isinstance(cameras, list) else type(cameras).__name__}",
            }
        )
    else:
        for index, camera in enumerate(cameras):
            if isinstance(camera, Mapping) and camera.get("attached_to_arm") is not False:
                violations.append(
                    {
                        "field": f"cell.tracker.cameras[{index}].attached_to_arm",
                        "message": "decision D4 fixes the Tracker cameras; "
                        "attached_to_arm must be false",
                    }
                )

    deployment = _get(cell, "tracker.deployment")
    if isinstance(deployment, str) and deployment not in {
        "fixed_stereo",
        "arm_mounted",
        "multi_camera",
    }:
        violations.append(
            {
                "field": "cell.tracker.deployment",
                "message": f"must be fixed_stereo | arm_mounted | multi_camera, "
                f"got {deployment!r}",
            }
        )

    dimensions = _get(cell, "scene.workpiece_dimensions_mm")
    if not isinstance(dimensions, Mapping):
        violations.append(
            {
                "field": "cell.scene.workpiece_dimensions_mm",
                "message": "mandatory object is missing",
            }
        )
    else:
        for key, (low, high) in WORKPIECE_ENVELOPE_MM.items():
            value = dimensions.get(key)
            if not _is_number(value):
                violations.append(
                    {
                        "field": f"cell.scene.workpiece_dimensions_mm.{key}",
                        "message": f"must be a number in [{low}, {high}] mm, got {value!r}",
                    }
                )
            elif not low <= float(value) <= high:
                violations.append(
                    {
                        "field": f"cell.scene.workpiece_dimensions_mm.{key}",
                        "message": f"{value} mm is outside the allowed envelope "
                        f"[{low}, {high}] mm",
                    }
                )

    tolerance = _get(cell, "scene.brep_triangulation_tolerance_mm")
    if not _is_number(tolerance) or not 0.0 < float(tolerance) <= 1.0:
        violations.append(
            {
                "field": "cell.scene.brep_triangulation_tolerance_mm",
                "message": f"must be a number in (0, 1] mm, got {tolerance!r}",
            }
        )

    seed = cell.get("seed")
    if (
        not isinstance(seed, int)
        or isinstance(seed, bool)
        or not 0 <= seed <= CELL_SEED_MAX
    ):
        # PlanInputFingerprint::seed is a signed 32-bit int: values above
        # 2**31-1 used to pass here and raise TypeError inside the pybind11
        # setter (exit 5). 2**31-1 itself reaches every kernel field.
        violations.append(
            {
                "field": "cell.seed",
                "message": f"must be an integer in [0, {CELL_SEED_MAX}], got {seed!r}",
            }
        )

    candidate_count = _get(cell, "scene.candidate_pose_count")
    if candidate_count is not None and (
        not isinstance(candidate_count, int)
        or isinstance(candidate_count, bool)
        or candidate_count <= 0
    ):
        violations.append(
            {
                "field": "cell.scene.candidate_pose_count",
                "message": f"must be a positive integer when configured, got {candidate_count!r}",
            }
        )
    sampling_density = _get(cell, "scene.sampling_density_per_mm2")
    if sampling_density is not None and (
        not _is_number(sampling_density) or float(sampling_density) <= 0.0
    ):
        violations.append(
            {
                "field": "cell.scene.sampling_density_per_mm2",
                "message": f"must be a finite number > 0 when configured, got {sampling_density!r}",
            }
        )
    planning_budget = _get(cell, "scene.max_planning_time_s")
    if planning_budget is not None and (
        not _is_number(planning_budget) or float(planning_budget) <= 0.0
    ):
        violations.append(
            {
                "field": "cell.scene.max_planning_time_s",
                "message": f"must be a finite number > 0 when configured, got {planning_budget!r}",
            }
        )

    # ---- fidelity.json ----------------------------------------------------
    default_level = fidelity.get("default_level")
    if default_level not in FIDELITY_LEVELS:
        violations.append(
            {
                "field": "fidelity.default_level",
                "message": f"must be one of {list(FIDELITY_LEVELS)}, "
                f"got {default_level!r}",
                "allowed": list(FIDELITY_LEVELS),
            }
        )
    levels = fidelity.get("levels")
    if not isinstance(levels, Mapping):
        violations.append(
            {"field": "fidelity.levels", "message": "mandatory object is missing"}
        )
    else:
        required_blocks = (
            "noise",
            "occlusion",
            "optical_degradation",
            "calibration_error",
        )
        for level in FIDELITY_LEVELS:
            block = levels.get(level)
            if not isinstance(block, Mapping):
                violations.append(
                    {
                        "field": f"fidelity.levels.{level}",
                        "message": "fidelity tier is missing",
                    }
                )
                continue
            for name in required_blocks:
                if not isinstance(block.get(name), Mapping):
                    violations.append(
                        {
                            "field": f"fidelity.levels.{level}.{name}",
                            "message": "required block is missing",
                        }
                    )
            for key in (
                "tracker_n_min",
                "noncoplanarity_threshold",
                "coverage_tolerance",
            ):
                if key not in block:
                    violations.append(
                        {
                            "field": f"fidelity.levels.{level}.{key}",
                            "message": "required key is missing",
                        }
                    )
            matched = block.get("tracker_min_matched")
            if matched is not None and (
                isinstance(matched, bool)
                or not _is_number(matched)
                or float(matched) < 1.0
            ):
                violations.append(
                    {
                        "field": f"fidelity.levels.{level}.tracker_min_matched",
                        "message": (
                            "must be null or a finite number >= 1 "
                            f"(minimum stereo-matched markers), got {matched!r}"
                        ),
                    }
                )
        assumed_matched = (
            fidelity.get("simulation_assumptions", {}) or {}
        ).get("tracker_min_matched") if isinstance(
            fidelity.get("simulation_assumptions"), Mapping
        ) else None
        if assumed_matched is not None and (
            isinstance(assumed_matched, bool)
            or not _is_number(assumed_matched)
            or float(assumed_matched) < 1.0
        ):
            violations.append(
                {
                    "field": "fidelity.simulation_assumptions.tracker_min_matched",
                    "message": (
                        "must be null or a finite number >= 1 "
                        f"(minimum stereo-matched markers), got {assumed_matched!r}"
                    ),
                }
            )

    # ---- quaternions, across all four documents ---------------------------
    for root in CONFIG_ROOT_KEYS:
        document = documents.get(root)
        if not isinstance(document, Mapping):
            continue
        for path, quaternion in _quaternions_in(document, root):
            components = [quaternion.get(key) for key in ("qx", "qy", "qz", "qw")]
            if not all(_is_number(component) for component in components):
                continue  # placeholders are legal at this layer
            norm_squared = sum(float(component) ** 2 for component in components)
            if norm_squared <= 0.0:
                violations.append(
                    {
                        "field": path,
                        "message": "quaternion is zero and cannot be normalised",
                    }
                )

    if violations:
        violations.sort(key=lambda item: str(item.get("field", "")))
        first = violations[0]
        raise ConfigError(
            f"configuration validation failed with {len(violations)} violation(s); "
            f"first: {first['field']}: {first['message']}",
            field=str(first.get("field", "")) or None,
            violations=violations,
        )


# ---------------------------------------------------------------------------
# Typed view over the merged documents
# ---------------------------------------------------------------------------
@dataclass
class LoadedConfig:
    """Validated, override-applied view over the four configuration documents.

    The raw dictionaries stay available (``documents``) because the C++ kernels
    consume the JSON text directly, while the typed accessors below give the CLI
    and report layer a single place where unit conversion and enum validation
    happen.

    Attributes:
        documents: ``{root: parsed_json}`` after overrides are applied.
        config_dir: Directory the files were read from, as provided by the
            caller (never an absolute path in exported artefacts).
        overrides: The raw ``--set`` strings, in the order given.
        applied_overrides: ``{override_text: resolved_dotted_path}``.
        fidelity_level: The resolved fidelity tier.
        source_file_digests: ``{root: sha256}`` of the bytes read from disk.
        effective_file_digests: ``{root: sha256}`` of canonical JSON after overrides.
        file_digests: Legacy filename-keyed alias of effective digests.
        file_names: ``{root: file_name}`` for the files actually read.
    """

    documents: Dict[str, Dict[str, Any]]
    config_dir: str
    overrides: Tuple[str, ...] = ()
    applied_overrides: Dict[str, str] = field(default_factory=dict)
    fidelity_level: str = "mid"
    source_file_digests: Dict[str, str] = field(default_factory=dict)
    effective_file_digests: Dict[str, str] = field(default_factory=dict)
    # Kept for consumers of the pre-FEAT-002 report shape. New code must use
    # the root-keyed maps above because filenames are not unique identifiers.
    file_digests: Dict[str, str] = field(default_factory=dict)
    file_names: Dict[str, str] = field(default_factory=dict)

    # -- provenance ------------------------------------------------------
    def file_names_map(self) -> Dict[str, str]:
        """Returns ``{root: file_name}``; paths are stripped for reproducibility."""
        return dict(self.file_names or CONFIG_FILE_NAMES)

    @property
    def digest(self) -> str:
        """SHA-256 over all four canonical documents, order-independent."""
        payload = json.dumps(
            {root: self.documents[root] for root in CONFIG_ROOT_KEYS},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        """Returns the provenance block embedded in every exported report."""
        return {
            "schema_version": str(_get(self.documents["cell"], "schema_version", "0.1")),
            "files": self.file_names_map(),
            "source_file_digests": dict(sorted(self.source_file_digests.items())),
            "effective_file_digests": dict(sorted(self.effective_file_digests.items())),
            # Deprecated filename-keyed view retained for older report readers.
            "file_digests": dict(sorted(self.file_digests.items())),
            "combined_digest": self.digest,
            "fidelity_level": self.fidelity_level,
            "overrides": list(self.overrides),
            "applied_overrides": dict(sorted(self.applied_overrides.items())),
            "unresolved_fields": self.unresolved_fields(),
            "unresolved_field_count": len(self.unresolved_fields()),
        }

    def unresolved_fields(self) -> List[str]:
        """Returns every ``null`` / ``TODO_CONFIRM`` leaf, root-prefixed and sorted.

        Deterministic: the same documents always produce the same list. The CLI
        prints it verbatim so nothing is silently defaulted.
        """
        found: List[str] = []
        for root in CONFIG_ROOT_KEYS:
            document = self.documents.get(root)
            if isinstance(document, Mapping):
                found.extend(_walk_placeholders(document, root))
        return sorted(found)

    # -- typed accessors -------------------------------------------------
    def seed(self) -> int:
        """Global determinism seed (contract §5); always an ``int``."""
        return int(_get(self.documents["cell"], "seed", 42))

    def joint_sample_step_rad(self) -> float:
        """Target joint sampling step in rad -- a goal, not an upper bound.

        ``Planner::setSettings`` only requires the value to be finite and
        positive; it deliberately imposes no lower bound, because a floor with
        no measured basis would reject configurations that are legal today.
        The cost of a very fine step is paid explicitly instead: when a segment
        would need more than ``kMaxSamplesPerSegment`` samples the kernel emits
        ``joint_sampling_truncated`` with both ``configured_step_rad`` and
        ``effective_step_rad``, so the caller can see the resolution it actually
        got (see ``cpp/src/Planner.cpp:469``).

        No range check here: the single source of validation is the kernel. This
        accessor only carries the value. ``0.05`` matches ``Planner.h``'s
        built-in default and is a control resolution, not a measured quantity.
        """
        value = _get(self.documents["cell"], "planner.joint_sample_step_rad")
        return 0.05 if value is None else float(value)

    def dof(self) -> int:
        """Degrees of freedom of the arm (fixed at 6 by decision D1)."""
        return int(_get(self.documents["robot"], "robot.dof", 6))

    def link_radii_mm(self) -> List[float]:
        """Capsule radii, length ``dof + 1``; empty when the config leaves them out."""
        radii = _get(self.documents["robot"], "collision.link_radii_mm")
        if not isinstance(radii, list) or not radii:
            return []
        return [float(value) for value in radii]

    def safety_margin_mm(self) -> float:
        """Collision safety margin in mm (defaults to 0.0 per contract §3)."""
        value = _get(self.documents["robot"], "collision.safety_margin_mm", 0.0)
        return 0.0 if value is None else float(value)

    def tool_envelope_length_mm(self) -> float:
        """Conservative flange/tool envelope length; zero means unmodeled."""
        value = _get(self.documents["robot"], "collision.tool_envelope_length_mm")
        return 0.0 if value is None else float(value)

    def tracker_min_matched(self, level: Optional[str] = None) -> int:
        """Minimum stereo-matched Tracker markers for a usable station.

        Resolution order mirrors the kernel's fidelity resolution:

        1. ``fidelity.levels.<tier>.tracker_min_matched`` when explicitly set;
        2. ``fidelity.simulation_assumptions.tracker_min_matched``;
        3. the fail-closed built-in minimum ``4`` (same value the HUD's
           ``score.json`` uses for localisation, and the kernel's
           ``tracker_n_min`` default).

        The value is a hard criterion on every planned measurement station:
        the planner evaluates each candidate's real stereo matched count and
        rejects poses below this threshold instead of proposing stations the
        operator cannot localise.  Reading it from the fidelity document keeps
        it configurable per tier through ``--set`` and the Studio ribbon.
        """
        tier = str(level or self.fidelity_level)
        levels = _get(self.documents["fidelity"], "levels", {})
        block = levels.get(tier) if isinstance(levels, Mapping) else None
        candidates = []
        if isinstance(block, Mapping):
            candidates.append(block.get("tracker_min_matched"))
        assumptions = _get(
            self.documents["fidelity"], "simulation_assumptions", {}
        )
        if isinstance(assumptions, Mapping):
            candidates.append(assumptions.get("tracker_min_matched"))
        for raw in candidates:
            if raw is None or isinstance(raw, bool):
                continue
            if isinstance(raw, (int, float)) and _is_number(raw) and float(raw) >= 1.0:
                return int(round(float(raw)))
        return 4

    def collision_mode(self) -> str:
        """Collision accuracy tier.

        ``robot.collision.mode`` wins when it names a valid tier; otherwise the
        tier is derived from the fidelity level (low→fast / mid→balanced /
        high→precise) exactly as contract §3 requires.
        """
        configured = _get(self.documents["robot"], "collision.mode")
        if isinstance(configured, str) and configured in COLLISION_MODES:
            return configured
        return FIDELITY_TO_COLLISION_MODE[self.fidelity_level]

    def workpiece_dimensions_mm(self) -> Dict[str, float]:
        """Validated workpiece bounding box in mm."""
        block = _get(self.documents["cell"], "scene.workpiece_dimensions_mm", {})
        return {
            key: float(block.get(key, 0.0))
            for key in ("length_mm", "width_mm", "height_mm")
        }

    def brep_triangulation_tolerance_mm(self) -> float:
        """Chordal tolerance for STEP/IGES triangulation (mm)."""
        return float(
            _get(self.documents["cell"], "scene.brep_triangulation_tolerance_mm", 0.02)
        )

    def workpiece_mesh_path(self) -> Optional[str]:
        """Configured workpiece mesh path, resolved against ``config_dir``."""
        path = _get(self.documents["cell"], "scene.workpiece_mesh_path")
        return self._resolve(path)

    def workpiece_translation_mm(self) -> List[float]:
        """Optional rigid translation applied to a configured workpiece mesh.

        CAD fixtures are commonly modelled around their own origin while the
        workcell expects the part on the plate at positive X/Y.  The three
        values move the planning mesh (and its dataset) without rewriting the
        source file.  Missing values mean the historic identity placement.
        """
        raw = _get(self.documents["cell"], "scene.workpiece_translation_mm")
        if raw is None:
            return [0.0, 0.0, 0.0]
        if not isinstance(raw, (list, tuple)) or len(raw) != 3 or not all(
            _is_number(item) for item in raw
        ):
            raise ConfigError(
                "cell.scene.workpiece_translation_mm must be [x, y, z] millimetres",
                field="cell.scene.workpiece_translation_mm",
            )
        return [float(item) for item in raw]

    def obstacle_mesh_paths(self) -> List[str]:
        """Configured obstacle meshes, resolved against ``config_dir``."""
        paths = _get(self.documents["cell"], "scene.obstacle_mesh_paths", [])
        resolved = [self._resolve(item) for item in paths if isinstance(item, str)]
        return [item for item in resolved if item]

    def _resolve(self, path: Optional[str]) -> Optional[str]:
        """Resolves a config-relative path; ``None`` for placeholders."""
        self._require_real_path(path, "cell.scene")
        if not isinstance(path, str) or not path:
            return None
        if os.path.isabs(path):
            return path
        joined = os.path.join(self.config_dir, path)
        self._require_real_path(joined, "cell.scene")
        return joined

    @staticmethod
    def _require_real_path(path: Optional[str], field_name: str) -> None:
        """Rejects placeholders masquerading as file references."""
        if isinstance(path, str) and path == PLACEHOLDER_STRING:
            raise ConfigError(
                f"{field_name} still holds the placeholder {PLACEHOLDER_STRING!r}; "
                "fill in a real mesh path or leave it null",
                field=field_name,
            )

    def candidate_pose_count(self) -> Optional[int]:
        """Configured candidate count, or ``None`` when the config leaves it open."""
        value = _get(self.documents["cell"], "scene.candidate_pose_count")
        return int(value) if isinstance(value, int) and not isinstance(value, bool) else None

    def sampling_density_per_mm2(self) -> Optional[float]:
        """Configured reference-target density, or ``None`` for the 3x3 default."""
        value = _get(self.documents["cell"], "scene.sampling_density_per_mm2")
        return float(value) if _is_number(value) else None

    def max_planning_time_s(self) -> Optional[float]:
        """Configured planning budget in seconds, or ``None``."""
        value = _get(self.documents["cell"], "scene.max_planning_time_s")
        return float(value) if _is_number(value) else None

    def resolve_active_sensor(self, requested: Optional[str] = None) -> Tuple[str, str]:
        """Resolves which structured-light model to plan for.

        Precedence: explicit request → ``sensors.active_sensor`` when it names a
        real type → the first ``enabled`` sensor block in document order. The
        second element of the returned tuple records *why*, so the report never
        hides a fallback behind a silent default.

        Args:
            requested: Sensor type from ``--sensor``, if any.

        Returns:
            ``(sensor_type, source)`` with ``source`` in
            ``{"requested", "config", "enabled_default"}``.

        Raises:
            ConfigError: Unknown sensor type.
        """
        if requested is not None:
            if requested not in SENSOR_TYPES:
                raise ConfigError(
                    f"unknown sensor type {requested!r}",
                    field="sensors.active_sensor",
                    violations=[
                        {
                            "field": "sensors.active_sensor",
                            "message": f"unknown sensor type {requested!r}",
                            "allowed": list(SENSOR_TYPES),
                        }
                    ],
                )
            return requested, "requested"

        configured = _get(self.documents["sensors"], "active_sensor")
        if isinstance(configured, str) and configured in SENSOR_TYPES:
            return configured, "config"

        blocks = _get(self.documents["sensors"], "sensors", {})
        if isinstance(blocks, Mapping):
            for name in SENSOR_TYPES:
                block = blocks.get(name)
                if isinstance(block, Mapping) and block.get("enabled") is True:
                    return name, "enabled_default"
        raise ConfigError(
            "no structured-light sensor is enabled and sensors.active_sensor is unset",
            field="sensors.active_sensor",
        )

    def simulation_assumptions(self, section: str) -> Dict[str, Any]:
        """Returns a read-only copy of ``<root>.simulation_assumptions``.

        The kernel reads these blocks for the values that remain placeholders in
        the formal fields. Returning a copy keeps callers from mutating the
        loaded configuration.
        """
        if section not in CONFIG_ROOT_KEYS:
            raise ConfigError(
                f"unknown configuration root {section!r}",
                field="simulation_assumptions",
            )
        block = self.documents[section].get("simulation_assumptions", {})
        return copy.deepcopy(block) if isinstance(block, Mapping) else {}

    def _resolve_motion_limits(self, assume: bool = False):
        """Shared resolution for :meth:`motion_limits` / :meth:`motion_limits_status`.

        ``null`` is a legal placeholder (design/08 v1.1 §B.3): it makes the
        corresponding list ``None``, never a guessed number. Explicitly invalid
        values (<= 0 / non-finite) always fail loudly with the joint index.
        """
        fields = ("velocity_max_rad_s", "acceleration_max_rad_s2", "jerk_max_rad_s3")
        joints = self.documents["robot"].get("joints", [])
        assumed = self.simulation_assumptions("robot").get("motion_limits", {})
        if not isinstance(assumed, Mapping):
            assumed = {}
        values: Dict[str, List[float]] = {field: [] for field in fields}
        missing: Dict[str, List[int]] = {field: [] for field in fields}
        illegal: List[Dict[str, Any]] = []
        source = "config"
        for index in range(self.dof()):
            joint = joints[index] if isinstance(joints, list) and index < len(joints) else {}
            for field in fields:
                raw = joint.get(field) if isinstance(joint, Mapping) else None
                if raw is None and assume:
                    fallback = assumed.get(field)
                    if isinstance(fallback, list) and index < len(fallback):
                        raw = fallback[index]
                        if raw is not None:
                            source = "simulation_assumption"
                path = f"robot.joints[{index}].{field}"
                if raw is None:
                    missing[field].append(index)
                    continue
                if isinstance(raw, bool) or not isinstance(raw, (int, float)) or \
                        not math.isfinite(float(raw)) or float(raw) <= 0.0:
                    illegal.append({"field": path, "joint_index": index,
                                    "message": "motion limit must be finite and positive"})
                    continue
                values[field].append(float(raw))
        if illegal:
            raise ConfigError(
                "robot motion limit is invalid for the requested time law",
                field="robot.joints", violations=illegal,
            )
        reason_parts = [
            f"{field} missing at joints {indices}"
            for field, indices in missing.items() if indices
        ]
        skip_reason = "; ".join(reason_parts)
        if reason_parts and source != "simulation_assumption":
            source = "none"
        result = tuple(
            None if missing[field] else values[field] for field in fields
        )
        return (*result, source, skip_reason)

    def motion_limits(self, assume: bool = False):
        """Returns ``(velocity|None, acceleration|None, jerk|None)``."""
        return self._resolve_motion_limits(assume)[:3]

    def motion_limits_status(self, assume: bool = False) -> Tuple[str, str]:
        """Returns ``(source, skip_reason)`` for the same resolution."""
        return self._resolve_motion_limits(assume)[3:]

    def sensors_json(self) -> str:
        """The ``sensors.json`` text handed to ``inspect_core``."""
        return json.dumps(self.documents["sensors"], ensure_ascii=False)

    def robot_json(self) -> str:
        """The ``robot.json`` text handed to ``inspect_core``."""
        return json.dumps(self.documents["robot"], ensure_ascii=False)

    def cell_json(self) -> str:
        """The ``cell.json`` text handed to ``inspect_core``."""
        return json.dumps(self.documents["cell"], ensure_ascii=False)

    def fidelity_json(self) -> str:
        """The ``fidelity.json`` text handed to ``inspect_core``."""
        return json.dumps(self.documents["fidelity"], ensure_ascii=False)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _canonical_digest(document: Mapping[str, Any]) -> str:
    """SHA-256 of a canonical (sorted, compact) serialisation."""
    text = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_document(path: Path, root: str) -> Dict[str, Any]:
    """Reads and parses one JSON document, mapping failures to ``CONFIG_INVALID``."""
    if not path.is_file():
        raise ConfigError(
            f"configuration file not found: {path.name}",
            field=root,
            violations=[{"field": root, "message": f"file not found: {path.name}"}],
        )
    # utf-8-sig strips a BOM that Notepad/Excel add on save; without it
    # json.loads fails with "line 1 column 1" and the operator has no way to
    # tell the file is fine except for its encoding.
    text = path.read_text(encoding="utf-8-sig")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"{path.name} is not valid JSON: {exc.msg} (line {exc.lineno}, "
            f"column {exc.colno})",
            field=root,
            violations=[
                {
                    "field": root,
                    "message": f"invalid JSON at line {exc.lineno} column {exc.colno}: {exc.msg}",
                }
            ],
        ) from exc
    if not isinstance(parsed, dict):
        raise ConfigError(
            f"{path.name} must contain a JSON object at the top level",
            field=root,
            violations=[{"field": root, "message": "top-level value is not an object"}],
        )
    return parsed


def load_config(
    config_dir: Optional[str | os.PathLike[str]] = None,
    *,
    overrides: Sequence[str] = (),
    fidelity_level: Optional[str] = None,
    paths: Optional[Mapping[str, str | os.PathLike[str]]] = None,
    validate: bool = True,
) -> LoadedConfig:
    """Loads ``cell/robot/sensors/fidelity``, applies overrides, validates.

    Args:
        config_dir: Directory holding the four JSON files. Defaults to
            :func:`default_config_dir`.
        overrides: Raw ``root.path.to.key=value`` strings from ``--set``.
        fidelity_level: Tier override; defaults to ``fidelity.default_level``.
        paths: Per-root path overrides (``{"robot": "elsewhere/robot.json"}``),
            used by the ``--config/--robot/--sensors`` CLI flags without forcing
            all four documents into one directory.
        validate: Run :func:`validate_structure` (tests disable it to exercise
            the validator directly).

    Returns:
        The populated :class:`LoadedConfig`.

    Raises:
        ConfigError: Missing/invalid file, malformed override, or a structural
            violation.
    """
    directory = Path(config_dir) if config_dir is not None else default_config_dir()
    documents: Dict[str, Dict[str, Any]] = {}
    source_file_digests: Dict[str, str] = {}
    resolved_paths: Dict[str, Path] = {}
    for root in CONFIG_ROOT_KEYS:
        override_path = (paths or {}).get(root)
        path = Path(override_path) if override_path is not None else (
            directory / CONFIG_FILE_NAMES[root]
        )
        document = _read_document(path, root)
        documents[root] = document
        resolved_paths[root] = path
        # Source provenance is the exact bytes read from disk. Root keys keep
        # same-named files from overwriting one another.
        source_file_digests[root] = hashlib.sha256(path.read_bytes()).hexdigest()

    applied = apply_overrides(documents, overrides) if overrides else {}
    effective_file_digests = {
        root: _canonical_digest(documents[root]) for root in CONFIG_ROOT_KEYS
    }
    # Compatibility only: callers needing unambiguous provenance must use the
    # root-keyed maps. A duplicate filename necessarily aliases here.
    file_digests = {
        resolved_paths[root].name: effective_file_digests[root]
        for root in CONFIG_ROOT_KEYS
    }

    if fidelity_level is None:
        configured = documents["fidelity"].get("default_level", "mid")
        fidelity_level = str(configured)
    if fidelity_level not in FIDELITY_LEVELS:
        raise ConfigError(
            f"unknown fidelity level {fidelity_level!r}",
            field="fidelity.default_level",
            violations=[
                {
                    "field": "fidelity.default_level",
                    "message": f"unknown fidelity level {fidelity_level!r}",
                    "allowed": list(FIDELITY_LEVELS),
                }
            ],
        )

    loaded = LoadedConfig(
        documents=documents,
        config_dir=str(resolved_paths["cell"].parent),
        overrides=tuple(overrides),
        applied_overrides=applied,
        fidelity_level=fidelity_level,
        source_file_digests=source_file_digests,
        effective_file_digests=effective_file_digests,
        file_digests=file_digests,
        file_names={root: resolved_paths[root].name for root in CONFIG_ROOT_KEYS},
    )
    if validate:
        validate_structure(documents)
    return loaded
