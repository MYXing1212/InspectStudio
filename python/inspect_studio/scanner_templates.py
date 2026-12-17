# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scanner template presets and lifecycle (design §5.4, §10.1, §10.5, §11.1).

A *template* is a plain ``dict`` following the schema ``2.0`` Scanner JSON of
§10.1.  C++ only ever consumes a parsed, validated template; this module owns
everything around it: presets, new/edit/copy, atomic save, import/export,
validation and digests.

Invariants this module guarantees:

* **No silent overwrite.**  Saving over a different template with the same
  id raises ``TEMPLATE_CONFLICT`` and keeps both semantic summaries.
* **Atomic writes.**  A temporary file in the target directory plus
  :func:`os.replace`; any failure is ``TEMPLATE_IO_ERROR`` and the previous
  file is untouched.  Success is never reported for a failed replace.
* **Digests are semantic.**  ``semantic_digest`` ignores ``audit`` (with its
  timestamps), ``_note*`` documentation, ``source_note`` and the identity
  fields ``template_id``/``config_version``; equal semantics => equal digest,
  any semantic change => different digest (§11.2).
* **Missing hardware values are never invented.**  They stay ``None`` and the
  template is ``unverified``/``simulation_assumption``; validation reports
  them as ``[unverified]`` hints so drafts can be saved, but a template that
  claims ``configured`` with holes is rejected.
* ``None`` is the only "missing" marker – a legitimate ``0.0`` is a value.

Standard library only.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from inspect_studio import schema_migrations
from inspect_studio.config import SENSOR_TYPES, ConfigError, default_config_dir
from inspect_studio.schema_migrations import LATEST_SCHEMA_VERSION, coded_error

__all__ = [
    "PRESET_IDS",
    "TemplateStore",
    "capability_digest",
    "canonical_semantic_json",
    "copy_template",
    "default_scanner_dir",
    "edit_template",
    "export_template",
    "import_template",
    "kernel_capability",
    "kernel_missing_fields",
    "kernel_problems",
    "kernel_readiness",
    "list_presets",
    "new_template",
    "rebase_source_digest",
    "save_template",
    "semantic_change_set",
    "semantic_digest",
    "source_digest",
    "touch_audit",
    "validate_template",
]

#: Ids of the presets shipped under ``configs/scanners/``.
PRESET_IDS: Tuple[str, ...] = ("area_structured_light", "multi_line_structured_light")

SCANNER_DIR_ENV = "INSPECT_STUDIO_SCANNERS_DIR"
CONFIG_DIR_ENV = "INSPECT_STUDIO_CONFIG_DIR"

FOV_SHAPES = ("rectangle", "circle")
FOV_REPRESENTATIONS = ("angles", "footprint", "profile")
OCCLUSION_POLICIES = ("reject", "score", "tolerance")
PROVENANCE_STATUSES = ("configured", "simulation_assumption", "unverified")

#: Written next to the template on disk; excluded from every digest.
DIGEST_KEYS: Tuple[str, ...] = ("capability_digest", "semantic_digest", "source_digest")
#: Identity/bookkeeping keys: changing them is not a semantic change.
_IDENTITY_KEYS = frozenset({"template_id", "config_version"})
_NON_SEMANTIC_KEYS = frozenset({"audit", "source_note", "source_notes"})

_TEMPLATE_ID_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")
_UNVERIFIED_PREFIX = "[unverified] "

PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# Errors and small helpers
# ---------------------------------------------------------------------------
def _invalid(
    message: str,
    *,
    field_name: Optional[str] = None,
    violations: Optional[Sequence[Mapping[str, Any]]] = None,
    details: Optional[Mapping[str, Any]] = None,
) -> ConfigError:
    return coded_error("CONFIG_INVALID", message, field=field_name, violations=violations, details=details)


def _io_error(message: str, *, path: Optional[Path] = None, cause: Optional[BaseException] = None) -> ConfigError:
    details: Dict[str, Any] = {"retryable": True}
    if path is not None:
        details["path"] = str(path)
    error = coded_error("TEMPLATE_IO_ERROR", message, details=details)
    error.__cause__ = cause
    return error


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def default_scanner_dir() -> Path:
    """The ``configs/scanners`` directory: ``<root>/configs/scanners`` by default.

    Resolution order (first hit wins): ``$INSPECT_STUDIO_SCANNERS_DIR``,
    ``$INSPECT_STUDIO_CONFIG_DIR/scanners``, then
    ``default_config_dir() / "scanners"`` – same spirit as
    :func:`inspect_studio.config.default_config_dir`.
    """
    override = os.environ.get(SCANNER_DIR_ENV)
    if override:
        return Path(override)
    config_override = os.environ.get(CONFIG_DIR_ENV)
    if config_override:
        return Path(config_override) / "scanners"
    return default_config_dir() / "scanners"


def _resolve_dir(directory: Optional[PathLike]) -> Path:
    return Path(directory) if directory is not None else default_scanner_dir()


def _check_template_id(template_id: Any, *, label: str = "template_id") -> str:
    if not isinstance(template_id, str) or not _TEMPLATE_ID_RE.match(template_id):
        raise _invalid(
            f"{label} must match {_TEMPLATE_ID_RE.pattern!r} (got {template_id!r})",
            field_name=label,
        )
    return template_id


def _template_path(directory: Path, template_id: str) -> Path:
    return directory / f"{_check_template_id(template_id)}.json"


def _violations_from_issues(issues: Sequence[str]) -> List[Dict[str, Any]]:
    violations: List[Dict[str, Any]] = []
    for item in issues:
        head, sep, tail = item.partition(": ")
        violations.append({"field": head, "message": tail if sep else head})
    return violations


# ---------------------------------------------------------------------------
# Canonical form and digests
# ---------------------------------------------------------------------------
def _is_non_semantic_key(key: Any) -> bool:
    return isinstance(key, str) and (key.startswith("_note") or key in _NON_SEMANTIC_KEYS)


def _strip(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _strip(item) for key, item in value.items() if not _is_non_semantic_key(key)}
    if isinstance(value, list):
        return [_strip(item) for item in value]
    return value


def _semantic_tree(document: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        key: _strip(value)
        for key, value in document.items()
        if key not in _IDENTITY_KEYS and key not in DIGEST_KEYS and not _is_non_semantic_key(key)
    }


def _canonical_json(document: Mapping[str, Any]) -> str:
    try:
        return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise _invalid(f"document is not canonicalisable: {exc}", field_name="template") from exc


def canonical_semantic_json(template: Mapping[str, Any]) -> str:
    """Canonical text of the semantic tree of *template*.

    Drops ``audit``, ``_note*``/``source_note`` documentation, the embedded
    digest keys and the identity keys ``template_id``/``config_version``; the
    remainder is serialised with sorted keys, no whitespace, UTF-8 and the
    shortest round-trip float form.  NaN/Infinity are rejected.
    """
    if not isinstance(template, Mapping):
        raise _invalid("template must be a JSON object", field_name="template")
    return _canonical_json(_semantic_tree(template))


def _sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def semantic_digest(template: Mapping[str, Any]) -> str:
    """``"sha256:<hex>"`` over :func:`canonical_semantic_json`."""
    return _sha256_text(canonical_semantic_json(template))


def kernel_capability(template: Mapping[str, Any]):
    """Parses *template* with the C++ kernel and returns ``inspect_core.ScannerCapability``.

    The kernel is the single authority for the capability contract (design
    §5.1/§10.3: "不得在 wrapper 里复制几何规则"). ``CONFIG_INVALID`` /
    ``CONFIG_INCOMPLETE`` from the kernel surface as :class:`ConfigError` with
    the kernel's ``code`` and ``details`` (``field`` etc.) attached, so the
    caller sees exactly what the kernel judged.
    """
    if not isinstance(template, Mapping):
        raise _invalid("template must be a JSON object", field_name="template")
    import inspect_core as core  # local import: keeps module importable without the extension

    try:
        text = json.dumps(dict(template), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise _invalid(f"template is not serialisable: {exc}", field_name="template") from exc
    try:
        return core.parse_scanner_capability(text, source=str(template.get("template_id", "")))
    except ValueError as exc:
        raise _invalid(f"template is not valid JSON: {exc}", field_name="template") from exc
    except core.InspectRuntimeError as exc:
        # The translator raises InspectRuntimeError(args[0]) with
        # args[0] == {"code", "message", "details"} (details is a JSON string).
        payload = exc.args[0] if exc.args and isinstance(exc.args[0], dict) else {}
        code_name = str(payload.get("code", "CONFIG_INVALID"))
        try:
            details = json.loads(payload.get("details") or "{}")
        except (TypeError, ValueError):
            details = {}
        if not isinstance(details, dict):
            details = {}
        raise coded_error(code_name, str(payload.get("message") or exc), field=details.get("field"), details=details) from exc


def capability_digest(template: Mapping[str, Any]) -> str:
    """``"sha256:<hex>"`` of the capability as the kernel will consume it.

    Computed by the kernel (``ScannerCapabilityDigest``): it covers every
    quantity the kernel reads – FOV, WD/DOF, incidence, occlusion, resolution,
    frame time, projector baseline, ``provenance.status`` and the semantic
    content of ``extensions`` (``_note*``/``source_note*`` stripped).  It is
    the ``scanner_capability_digest`` of ``PlanInputFingerprint`` (§7.2), so it
    must over-invalidate rather than miss a change: a narrower Python-side
    hash would let a sampling-relevant ``extensions`` edit reuse a stale plan.
    """
    return kernel_capability(template).digest()


def source_digest(text: Union[str, bytes]) -> str:
    """``"sha256:<hex>"`` of the raw file text/bytes."""
    data = text.encode("utf-8") if isinstance(text, str) else bytes(text)
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _document_source_digest(document: Mapping[str, Any]) -> str:
    """Content digest of a stored document: canonical body without ``source_digest``.

    Formatting independent, so a re-indented file keeps its digest while any
    content edit (including ``_note`` text) changes it.
    """
    body = {key: value for key, value in document.items() if key != "source_digest"}
    return _sha256_text(_canonical_json(body))


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
#: (dotted path, rule) for every optional numeric leaf; ``None`` is allowed (reported as unverified).
_NUMERIC_RULES: Tuple[Tuple[str, str], ...] = (
    ("fov.horizontal_deg", "positive"),
    ("fov.vertical_deg", "positive"),
    ("fov.diameter_deg", "positive"),
    ("fov.reference_working_distance_mm", "positive"),
    ("fov.reference_footprint_mm.width", "positive"),
    ("fov.reference_footprint_mm.height", "positive"),
    ("fov.reference_footprint_mm.diameter", "positive"),
    ("working_distance.min_mm", "positive"),
    ("working_distance.max_mm", "positive"),
    ("working_distance.best_mm", "positive"),
    ("working_distance.min_scan_distance_mm", "positive"),
    ("dof.near_mm", "positive"),
    ("dof.far_mm", "positive"),
    ("incidence.best_deg", "nonnegative"),
    ("incidence.max_deg", "positive"),
    ("occlusion.tolerance", "nonnegative"),
    ("occlusion.margin_mm", "nonnegative"),
    ("resolution.point_spacing_mm", "positive"),
    ("resolution.lateral_resolution_mm", "positive"),
    ("resolution.depth_resolution_mm", "positive"),
    ("resolution.repeatability_mm", "nonnegative"),
    ("resolution.samples_per_frame", "positive"),
)

#: Hardware quantities without a trustworthy default (design §5.2).
_REQUIRED_PATHS: Tuple[str, ...] = (
    # Keep this list as the UI-facing superset of the native required-field
    # contract.  FOV is conditional (angles, footprint or profile), so its
    # presence is reported by ScannerCapabilityMissingFields instead of being
    # duplicated here.
    "working_distance.min_mm",
    "working_distance.max_mm",
    "working_distance.best_mm",
    "working_distance.min_scan_distance_mm",
    "dof.near_mm",
    "dof.far_mm",
    "incidence.max_deg",
    "resolution.point_spacing_mm",
)


def _resolve_path(template: Mapping[str, Any], dotted: str) -> Any:
    node: Any = template
    for part in dotted.split("."):
        if not isinstance(node, Mapping):
            return None
        node = node.get(part)
    return node


def _check_object(errors: List[str], value: Any, dotted: str) -> bool:
    if value is None:
        return False
    if not isinstance(value, Mapping):
        errors.append(f"{dotted}: must be an object")
        return False
    return True


def _validate_profile(errors: List[str], profile: Any, shape: str) -> None:
    if profile is None:
        return
    if not isinstance(profile, list):
        errors.append("fov.vs_working_distance: must be an array")
        return
    previous: Optional[float] = None
    size_keys = ("diameter",) if shape == "circle" else ("width", "height")
    for index, sample in enumerate(profile):
        base = f"fov.vs_working_distance[{index}]"
        if not isinstance(sample, Mapping):
            errors.append(f"{base}: must be an object")
            continue
        wd = sample.get("working_distance_mm")
        if not _is_number(wd) or wd <= 0:
            errors.append(f"{base}.working_distance_mm: must be a finite number > 0")
        elif previous is not None and wd <= previous:
            errors.append(f"{base}.working_distance_mm: must strictly increase ({wd!r} <= {previous!r})")
        else:
            previous = float(wd)
        for key in size_keys:
            size = sample.get(key)
            if not _is_number(size) or size <= 0:
                errors.append(f"{base}.{key}: must be a finite number > 0")
        for key in sample:
            if not _is_non_semantic_key(key) and key != "working_distance_mm" and key not in size_keys:
                errors.append(f"{base}.{key}: not a footprint key for shape {shape}")


def _has_fov_value(fov: Mapping[str, Any]) -> bool:
    footprint = fov.get("reference_footprint_mm")
    profile = fov.get("vs_working_distance")
    return (
        fov.get("horizontal_deg") is not None
        or fov.get("vertical_deg") is not None
        or fov.get("diameter_deg") is not None
        or (
            isinstance(footprint, Mapping)
            and any(footprint.get(key) is not None for key in ("width", "height", "diameter"))
        )
        or (isinstance(profile, list) and len(profile) > 0)
    )


def validate_template(template: Mapping[str, Any]) -> List[str]:
    """Validates *template*; returns the problem list (empty == passes).

    Two kinds of entries:

    * hard errors (type, finiteness, range, cross-field constraints,
      inconsistent status) – the template must not be saved or consumed;
    * ``"[unverified] ..."`` hints – a judgement-critical hardware quantity
      is ``None``.  Drafts may be saved in this state, but only while
      ``provenance.status`` is ``unverified`` or ``simulation_assumption``.

    Entries are ``"<dotted.path>: <message>"``, hard errors first, each
    group sorted, so the list is deterministic.
    """
    if not isinstance(template, Mapping):
        return ["template: must be a JSON object"]
    errors: List[str] = []
    hints: List[str] = []

    version = template.get("schema_version")
    if version is None:
        errors.append("schema_version: is missing")
    elif not isinstance(version, str):
        errors.append("schema_version: must be a string")
    elif version != LATEST_SCHEMA_VERSION:
        errors.append(f"schema_version: {version!r} is not {LATEST_SCHEMA_VERSION!r} (migrate first)")

    template_id = template.get("template_id")
    if not isinstance(template_id, str) or not _TEMPLATE_ID_RE.match(template_id):
        errors.append(f"template_id: must match {_TEMPLATE_ID_RE.pattern!r}")

    config_version = template.get("config_version")
    if not isinstance(config_version, int) or isinstance(config_version, bool) or config_version < 1:
        errors.append("config_version: must be an integer >= 1")

    model_name = template.get("model_name")
    if not isinstance(model_name, str) or not model_name.strip():
        errors.append("model_name: must be a non-empty string")

    sensor_type = template.get("sensor_type")
    if sensor_type not in SENSOR_TYPES:
        errors.append(f"sensor_type: must be one of {list(SENSOR_TYPES)} (got {sensor_type!r})")

    units = template.get("units")
    if units is not None:
        if not isinstance(units, Mapping):
            errors.append("units: must be an object")
        else:
            for key, expected in (("length", "mm"), ("angle", "deg"), ("time", "s")):
                if units.get(key) != expected:
                    errors.append(f"units.{key}: must be {expected!r} (got {units.get(key)!r})")

    provenance = template.get("provenance")
    status: Any = None
    if _check_object(errors, provenance, "provenance"):
        status = provenance.get("status")
        if status not in PROVENANCE_STATUSES:
            errors.append(f"provenance.status: must be one of {list(PROVENANCE_STATUSES)} (got {status!r})")
        source = provenance.get("source")
        if source is not None and not isinstance(source, str):
            errors.append("provenance.source: must be a string or null")

    for section in ("audit", "extensions"):
        if template.get(section) is not None and not isinstance(template.get(section), Mapping):
            errors.append(f"{section}: must be an object")

    # --- numeric leaves -----------------------------------------------------
    for dotted, rule in _NUMERIC_RULES:
        value = _resolve_path(template, dotted)
        if value is None:
            continue
        if not _is_number(value):
            errors.append(f"{dotted}: must be a finite number (got {value!r})")
        elif rule == "positive" and value <= 0:
            errors.append(f"{dotted}: must be > 0 (got {value!r})")
        elif rule == "nonnegative" and value < 0:
            errors.append(f"{dotted}: must be >= 0 (got {value!r})")

    # --- fov ----------------------------------------------------------------
    shape: Any = "rectangle"
    if _check_object(errors, template.get("fov"), "fov"):
        fov = template["fov"]
        shape = fov.get("shape", "rectangle")
        if shape not in FOV_SHAPES:
            errors.append(f"fov.shape: must be one of {list(FOV_SHAPES)} (got {shape!r})")
            shape = "rectangle"
        representation = fov.get("representation", "angles")
        if representation not in FOV_REPRESENTATIONS:
            errors.append(f"fov.representation: must be one of {list(FOV_REPRESENTATIONS)} (got {representation!r})")
        footprint = fov.get("reference_footprint_mm")
        if footprint is not None and not isinstance(footprint, Mapping):
            errors.append("fov.reference_footprint_mm: must be an object")
        allowed_footprint = ("diameter",) if shape == "circle" else ("width", "height")
        if isinstance(footprint, Mapping):
            for key in footprint:
                if not _is_non_semantic_key(key) and key not in allowed_footprint:
                    errors.append(f"fov.reference_footprint_mm.{key}: not a footprint key for shape {shape}")
        if shape == "circle":
            for key in ("horizontal_deg", "vertical_deg"):
                if fov.get(key) is not None:
                    errors.append(f"fov.{key}: not accepted for shape circle")
        elif fov.get("diameter_deg") is not None:
            errors.append("fov.diameter_deg: not accepted for shape rectangle")
        profile = fov.get("vs_working_distance")
        if representation == "profile":
            if not isinstance(profile, list) or len(profile) < 2:
                errors.append("fov.vs_working_distance: representation 'profile' needs at least 2 samples")
        elif profile not in (None, []):
            errors.append("fov.vs_working_distance: only valid with representation 'profile'")
        _validate_profile(errors, profile, shape)
        tolerance = fov.get("consistency_tolerance")
        if tolerance is not None:
            if not _is_number(tolerance):
                errors.append(f"fov.consistency_tolerance: must be a finite number (got {tolerance!r})")
            elif not (0.0 < tolerance < 1.0):
                errors.append(f"fov.consistency_tolerance: must be within (0, 1) (got {tolerance!r}); the kernel default is 1e-6")
        if not _has_fov_value(fov):
            hints.append("fov: no FOV value (angles, footprint or profile) is set")

    # --- cross-field constraints (only judged where the operands exist) -----
    def num(dotted: str) -> Optional[float]:
        value = _resolve_path(template, dotted)
        return float(value) if _is_number(value) else None

    wd_min, wd_best, wd_max = num("working_distance.min_mm"), num("working_distance.best_mm"), num("working_distance.max_mm")
    min_scan = num("working_distance.min_scan_distance_mm")
    dof_near, dof_far = num("dof.near_mm"), num("dof.far_mm")
    inc_best, inc_max = num("incidence.best_deg"), num("incidence.max_deg")

    if inc_max is not None and not (0 < inc_max < 90):
        errors.append(f"incidence.max_deg: must satisfy 0 < max < 90 (got {inc_max!r})")
    if inc_best is not None:
        if inc_best < 0:
            errors.append(f"incidence.best_deg: must be >= 0 (got {inc_best!r})")
        elif inc_max is not None and inc_best > inc_max:
            errors.append(f"incidence: best_deg {inc_best!r} must be <= max_deg {inc_max!r}")
    tolerance = num("occlusion.tolerance")
    if tolerance is not None and not (0 <= tolerance <= 1):
        errors.append(f"occlusion.tolerance: must be within [0, 1] (got {tolerance!r})")
    margin = num("occlusion.margin_mm")
    if margin is not None and margin < 0:
        errors.append(f"occlusion.margin_mm: must be >= 0 (got {margin!r})")
    policy = _resolve_path(template, "occlusion.policy")
    if policy is not None and policy not in OCCLUSION_POLICIES:
        errors.append(f"occlusion.policy: must be one of {list(OCCLUSION_POLICIES)} (got {policy!r})")

    chain = (
        ("working_distance.min_scan_distance_mm", min_scan),
        ("working_distance.min_mm", wd_min),
        ("working_distance.best_mm", wd_best),
        ("working_distance.max_mm", wd_max),
    )
    for (left_name, left), (right_name, right) in zip(chain, chain[1:]):
        if left is not None and right is not None and left > right:
            errors.append(f"working_distance: {left_name} ({left!r}) must be <= {right_name} ({right!r})")
    if dof_near is not None and dof_far is not None and dof_near > dof_far:
        errors.append(f"dof: near_mm ({dof_near!r}) must be <= far_mm ({dof_far!r})")
    if dof_near is not None and wd_best is not None and dof_near > wd_best:
        errors.append(f"dof: near_mm ({dof_near!r}) must be <= working_distance.best_mm ({wd_best!r})")
    if dof_far is not None and wd_best is not None and dof_far < wd_best:
        errors.append(f"dof: far_mm ({dof_far!r}) must be >= working_distance.best_mm ({wd_best!r})")
    if dof_near is not None and min_scan is not None and dof_near < min_scan:
        errors.append(f"dof: near_mm ({dof_near!r}) must be >= min_scan_distance_mm ({min_scan!r})")
    if dof_far is not None and wd_max is not None and dof_far > wd_max:
        errors.append(f"dof: far_mm ({dof_far!r}) must be <= working_distance.max_mm ({wd_max!r})")

    spacing = num("resolution.point_spacing_mm")
    footprint = _resolve_path(template, "fov.reference_footprint_mm")
    sizes = [float(v) for v in footprint.values() if _is_number(v)] if isinstance(footprint, Mapping) else []
    if spacing is not None and sizes and spacing >= max(sizes):
        errors.append(f"resolution.point_spacing_mm ({spacing!r}) must be < max footprint dimension ({max(sizes)!r})")

    # --- unverified hardware quantities -------------------------------------
    for dotted in _REQUIRED_PATHS:
        if _resolve_path(template, dotted) is None:
            hints.append(f"{dotted}: required hardware value is null")

    # Kernel verdict (single authority). Reported after the lint so the list
    # stays deterministic; duplicates of lint messages are impossible because
    # kernel entries carry the kernel's own wording.
    errors.extend(item for item in kernel_problems(template) if item not in errors)
    try:
        # Required-field presence is conditional on the native FOV model.  Use
        # the native result here rather than maintaining a second Python list
        # that can drift when the C++ contract evolves.
        native_missing = kernel_missing_fields(template)
    except ConfigError:
        native_missing = []
    for dotted in native_missing:
        hints.append(f"{dotted}: required hardware value is null")
    hints = sorted(set(hints))
    if status == "configured" and hints:
        errors.append(
            "provenance.status: 'configured' requires every hardware value ("
            + "; ".join(f"{item.split(': ', 1)[0]}" for item in hints)
            + ")"
        )

    return sorted(set(errors)) + sorted(f"{_UNVERIFIED_PREFIX}{hint}" for hint in hints)


def _split_issues(template: Mapping[str, Any]) -> Tuple[List[str], List[str]]:
    issues = validate_template(template)
    hard = [item for item in issues if not item.startswith(_UNVERIFIED_PREFIX)]
    return hard, [item[len(_UNVERIFIED_PREFIX):] for item in issues if item.startswith(_UNVERIFIED_PREFIX)]


def kernel_problems(template: Mapping[str, Any]) -> List[str]:
    """Hard problems the kernel sees (``"<field>: <message>"``), empty when it parses.

    Draft strictness: only constraints on present values are judged.  Presence
    of every judging quantity is reported separately by
    :func:`kernel_missing_fields` so drafts stay saveable.
    """
    try:
        kernel_capability(template)
    except ConfigError as exc:
        if getattr(exc, "code", None) != "CONFIG_INVALID":
            return [f"template: {exc}"]
        field = getattr(exc, "field", None) or "template"
        return [f"{field}: {exc}"]
    return []


def kernel_missing_fields(template: Mapping[str, Any]) -> List[str]:
    """Judging quantities the kernel reports as absent (schema 2.0 dotted paths)."""
    return list(kernel_capability(template).missing_fields())


def kernel_readiness(template: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the native required/readiness result without copying its rules.

    ``missing_fields`` is conditional on the native FOV representation and
    ``production_ready`` also includes native status/calibration policy.  The
    result is intentionally a small JSON-ready transport object for CLI/report
    callers; Python does not reinterpret either boolean.
    """
    capability = kernel_capability(template)
    return {
        "missing_fields": list(capability.missing_fields()),
        "production_ready": bool(capability.is_production_ready()),
        "status": str(capability.status),
        "calibration_status": str(capability.calibration_status),
        "capability_digest": str(capability.digest()),
    }


def _raise_if_invalid(template: Mapping[str, Any]) -> List[str]:
    hard, hints = _split_issues(template)
    if not hard:
        # Kernel gate (single authority, fail closed): the Python lint above
        # is the human-readable superset used by the UI; nothing the kernel
        # rejects may be saved, imported or consumed even if the lint misses it.
        hard = kernel_problems(template)
    if hard:
        template_id = template.get("template_id") if isinstance(template, Mapping) else None
        raise _invalid(
            "scanner template is invalid: " + "; ".join(hard),
            field_name=str(template_id) if template_id is not None else None,
            violations=_violations_from_issues(hard),
        )
    return hints


# ---------------------------------------------------------------------------
# Change set (semantic diff)
# ---------------------------------------------------------------------------
def _escape_pointer_token(token: Any) -> str:
    return str(token).replace("~", "~0").replace("/", "~1")


def _diff(before: Any, after: Any, pointer: str, out: List[Dict[str, Any]]) -> None:
    if isinstance(before, dict) and isinstance(after, dict):
        for key in before.keys() | after.keys():
            child = f"{pointer}/{_escape_pointer_token(key)}"
            if key not in before:
                out.append({"pointer": child, "op": "add", "after": copy.deepcopy(after[key])})
            elif key not in after:
                out.append({"pointer": child, "op": "remove", "before": copy.deepcopy(before[key])})
            else:
                _diff(before[key], after[key], child, out)
        return
    if type(before) is not type(after) or before != after:
        entry: Dict[str, Any] = {"pointer": pointer or "/", "op": "replace"}
        if pointer:
            entry["before"] = copy.deepcopy(before)
            entry["after"] = copy.deepcopy(after)
        out.append(entry)


def semantic_change_set(before: Mapping[str, Any], after: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Semantic differences between two templates as ``{pointer, op, before, after}``.

    Pointers are RFC 6901 JSON Pointers into the *semantic* tree and the list
    is sorted by pointer.  ``audit.*``, ``_note*`` and ``source_note`` edits
    produce no entry; lists are compared as a whole.
    """
    out: List[Dict[str, Any]] = []
    _diff(_semantic_tree(dict(before)), _semantic_tree(dict(after)), "", out)
    return sorted(out, key=lambda item: item["pointer"])


# ---------------------------------------------------------------------------
# File I/O (atomic)
# ---------------------------------------------------------------------------
def _build_document(template: Mapping[str, Any]) -> Dict[str, Any]:
    document = {key: copy.deepcopy(value) for key, value in template.items() if key not in DIGEST_KEYS}
    document["capability_digest"] = capability_digest(template)
    document["semantic_digest"] = semantic_digest(template)
    document["source_digest"] = _document_source_digest(document)
    return document


def _serialize_document(document: Mapping[str, Any]) -> str:
    return json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _atomic_write(path: Path, text: str) -> None:
    """Writes *text* to *path* via a sibling temporary file and ``os.replace``.

    Any failure raises ``TEMPLATE_IO_ERROR`` after removing the temporary
    file; the previous content of *path* stays untouched.
    """
    directory = path.parent
    handle: Any = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=directory,
            delete=False,
        )
    except OSError as exc:
        raise _io_error(f"cannot create a temporary file next to {path.name}: {exc}", path=path, cause=exc) from exc
    tmp_name = handle.name
    try:
        with handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, str(path))
    except BaseException as exc:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise _io_error(f"cannot write {path.name}: {exc}", path=path, cause=exc) from exc


def _read_text(path: Path) -> str:
    label = path.name
    try:
        return path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise _invalid(f"file not found: {label}", field_name=label, details={"path": str(path)}) from exc
    except UnicodeDecodeError as exc:
        raise _invalid(f"{label}: not UTF-8 text ({exc})", field_name=label) from exc
    except OSError as exc:
        raise _invalid(f"cannot read {label}: {exc}", field_name=label, details={"path": str(path)}) from exc


def _parse_json(text: str, label: str) -> Any:
    try:
        return json.loads(text)
    except ValueError as exc:
        raise _invalid(f"{label}: invalid JSON ({exc})", field_name=label) from exc


def _embedded_digest_problems(document: Mapping[str, Any]) -> List[str]:
    """Embedded digests must match the content, so hand edits cannot bypass them."""
    problems: List[str] = []
    for key, recompute in (
        ("semantic_digest", semantic_digest),
        ("capability_digest", capability_digest),
        ("source_digest", _document_source_digest),
    ):
        embedded = document.get(key)
        if embedded is None:
            continue
        recomputed = recompute(document)
        if embedded != recomputed:
            problems.append(f"{key}: embedded {embedded} does not match content {recomputed}")
    return problems


def _version_unsupported(label: str, version: str) -> ConfigError:
    return coded_error(
        "VERSION_UNSUPPORTED",
        f"{label}: schema_version {version!r} is newer than the supported {LATEST_SCHEMA_VERSION!r}; "
        "upgrade the software or migrate manually (no automatic downgrade)",
        field=label,
        details={"schema_version": version, "latest_supported": LATEST_SCHEMA_VERSION},
    )


def _load_template_file(path: Path) -> Dict[str, Any]:
    """Reads one schema 2.0 template file: parse -> version -> digests -> validate."""
    text = _read_text(path)
    document = _parse_json(text, path.name)
    if not isinstance(document, Mapping):
        raise _invalid(f"{path.name}: top-level value must be a JSON object", field_name=path.name)
    version = schema_migrations.detect_schema_version(document)
    if schema_migrations.version_is_newer_than_latest(version):
        raise _version_unsupported(path.name, version)
    if version != LATEST_SCHEMA_VERSION:
        raise _invalid(
            f"{path.name}: schema_version {version!r} must be migrated to {LATEST_SCHEMA_VERSION!r} "
            "(use import_template)",
            field_name=path.name,
            details={"schema_version": version},
        )
    problems = _embedded_digest_problems(document)
    if problems:
        raise _invalid(
            f"{path.name}: embedded digests do not match the content: " + "; ".join(problems),
            field_name=path.name,
            violations=_violations_from_issues(problems),
        )
    template = {key: copy.deepcopy(value) for key, value in document.items() if key not in DIGEST_KEYS}
    _raise_if_invalid(template)
    audit = template.get("audit") if isinstance(template.get("audit"), Mapping) else {}
    template["audit"] = {
        **audit,
        "source_digest": source_digest(text),
        "source_path": str(path),
    }
    return template


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------
def list_presets(directory: Optional[PathLike] = None) -> List[Dict[str, Any]]:
    """Lists the preset templates in ``configs/scanners`` (or *directory*).

    Returns ``[{preset_id, path, template}, ...]`` sorted by id.  A preset
    that cannot be parsed or whose embedded digests are stale raises
    ``CONFIG_INVALID`` – presets are shipped content and must be consistent.
    """
    root = _resolve_dir(directory)
    if not root.is_dir():
        return []
    items: List[Dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        items.append({"preset_id": path.stem, "path": str(path), "template": _load_template_file(path)})
    return items


def _load_preset(preset_id: str, directory: Optional[PathLike]) -> Dict[str, Any]:
    root = _resolve_dir(directory)
    path = _template_path(root, preset_id)
    if not path.is_file():
        available = sorted(item["preset_id"] for item in list_presets(directory))
        raise _invalid(
            f"unknown preset {preset_id!r}; available: {', '.join(available) or '(none)'}",
            field_name="base_preset",
            details={"path": str(path)},
        )
    return _load_template_file(path)


# ---------------------------------------------------------------------------
# Template lifecycle
# ---------------------------------------------------------------------------
def _fresh_audit(actor: str, source_preset: Optional[str] = None) -> Dict[str, Any]:
    stamp = _utc_now_iso()
    return {
        "created_by": actor,
        "modified_by": actor,
        "created_at_utc": stamp,
        "modified_at_utc": stamp,
        "change_set": [],
        "source_preset": source_preset,
    }


def _base_skeleton(sensor_type: str) -> Dict[str, Any]:
    """Safe UI defaults only (§5.2); hardware quantities stay ``None``."""
    return {
        "schema_version": LATEST_SCHEMA_VERSION,
        "template_id": f"{sensor_type}-{uuid.uuid4().hex[:8]}",
        "config_version": 1,
        "model_name": "TODO_CONFIRM",
        "sensor_type": sensor_type,
        "units": {"length": "mm", "angle": "deg", "time": "s"},
        "fov": {
            "shape": "rectangle",
            "representation": "angles",
            "horizontal_deg": None,
            "vertical_deg": None,
            "reference_working_distance_mm": None,
            "reference_footprint_mm": {"width": None, "height": None},
            "vs_working_distance": [],
        },
        "working_distance": {"min_mm": None, "max_mm": None, "best_mm": None, "min_scan_distance_mm": None},
        "dof": {"near_mm": None, "far_mm": None},
        "incidence": {"best_deg": 0.0, "max_deg": None},
        "occlusion": {"policy": "reject", "tolerance": 0.0, "margin_mm": 0.0},
        "resolution": {
            "point_spacing_mm": None,
            "lateral_resolution_mm": None,
            "depth_resolution_mm": None,
            "repeatability_mm": None,
        },
        "extensions": {},
        "provenance": {"status": "unverified", "source": "user", "calibration_id": None},
        "audit": _fresh_audit("user"),
    }


def new_template(
    base_preset: Optional[str] = None,
    template_id: Optional[str] = None,
    sensor_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Returns a fresh, editable template.

    Without *base_preset* the result holds the safe UI defaults only: rectangle
    FOV / angles representation, ``best_incidence=0``, reject/0/0 occlusion and
    optional resolution fields.  Judgement-critical hardware quantities (FOV
    values, WD, DOF, max incidence, point spacing) are ``None`` and the
    template is ``provenance.status="unverified"``.

    With *base_preset* the preset is cloned under a new id (keeping its
    provenance, so a simulation-assumption preset stays marked as such) with
    ``config_version=1``.

    ``sensor_type=None`` keeps the preset's type, or ``area_structured_light``
    for a blank template; an explicit value must be a known sensor type.
    """
    if base_preset is None:
        if sensor_type is None:
            sensor_type = "area_structured_light"
        template = _base_skeleton(sensor_type)
    else:
        template = _load_preset(base_preset, None)
        template["config_version"] = 1
        template["audit"] = _fresh_audit("user", source_preset=base_preset)
        if sensor_type is None:
            sensor_type = template.get("sensor_type")
    if sensor_type not in SENSOR_TYPES:
        raise _invalid(
            f"sensor_type must be one of {list(SENSOR_TYPES)} (got {sensor_type!r})",
            field_name="sensor_type",
        )
    template["sensor_type"] = sensor_type
    template["template_id"] = _check_template_id(
        template_id if template_id is not None else template.get("template_id")
    )
    return template


def _apply_patch(target: Dict[str, Any], patch: Mapping[str, Any]) -> None:
    for key, value in patch.items():
        if isinstance(value, Mapping) and isinstance(target.get(key), dict):
            _apply_patch(target[key], value)
        else:
            target[key] = copy.deepcopy(dict(value)) if isinstance(value, Mapping) else copy.deepcopy(value)


def edit_template(
    template: Mapping[str, Any],
    patch: Mapping[str, Any],
    actor: Optional[str] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Applies *patch* to a copy of *template* (nested dicts merge, the rest replaces).

    Returns ``(new_template, change_set)``; the input is not modified and the
    change set lists semantic changes only, sorted by JSON Pointer.  Pass
    *actor* to also stamp the audit block (see :func:`touch_audit`).
    """
    if not isinstance(template, Mapping):
        raise _invalid("template must be a JSON object", field_name="template")
    if not isinstance(patch, Mapping):
        raise _invalid("patch must be a JSON object", field_name="patch")
    updated = copy.deepcopy(dict(template))
    _apply_patch(updated, patch)
    change_set = semantic_change_set(template, updated)
    if actor is not None:
        updated = touch_audit(updated, actor, change_set)
    return updated, change_set


def copy_template(template: Mapping[str, Any], new_id: str) -> Dict[str, Any]:
    """Deep-copies *template* under *new_id*; ``config_version`` restarts at 1."""
    if not isinstance(template, Mapping):
        raise _invalid("template must be a JSON object", field_name="template")
    _check_template_id(new_id)
    clone = copy.deepcopy(dict(template))
    previous_id = clone.get("template_id")
    previous_audit = clone.get("audit") if isinstance(clone.get("audit"), Mapping) else {}
    stamp = _utc_now_iso()
    clone["template_id"] = new_id
    clone["config_version"] = 1
    clone["audit"] = {
        **previous_audit,
        "created_by": "copy",
        "created_at_utc": stamp,
        "modified_by": "copy",
        "modified_at_utc": stamp,
        "change_set": [],
        "copied_from": previous_id,
        "source_preset": None,
    }
    return clone


def touch_audit(
    template: Mapping[str, Any],
    actor: str,
    change_set: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Returns a copy of *template* with ``audit`` advanced by one version.

    Sets ``modified_by=actor``, ``modified_at_utc`` (now, ISO-8601 UTC),
    ``config_version += 1`` and ``change_set`` sorted by JSON Pointer.  The
    timestamps live in ``audit`` and therefore never enter a digest.
    """
    if not isinstance(actor, str) or not actor.strip():
        raise _invalid("actor must be a non-empty string", field_name="actor")
    if not isinstance(template, Mapping):
        raise _invalid("template must be a JSON object", field_name="template")
    updated = copy.deepcopy(dict(template))
    previous = updated.get("audit") if isinstance(updated.get("audit"), Mapping) else {}
    version = updated.get("config_version")
    if isinstance(version, int) and not isinstance(version, bool) and version >= 1:
        updated["config_version"] = version + 1
    else:
        updated["config_version"] = 1
    stamp = _utc_now_iso()
    managed = {"created_by", "modified_by", "created_at_utc", "modified_at_utc", "change_set"}
    updated["audit"] = {
        **{key: value for key, value in previous.items() if key not in managed},
        "created_by": previous.get("created_by", actor),
        "created_at_utc": previous.get("created_at_utc", stamp),
        "modified_by": actor,
        "modified_at_utc": stamp,
        "change_set": sorted(
            (copy.deepcopy(dict(item)) for item in change_set), key=lambda item: str(item.get("pointer", ""))
        ),
    }
    return updated


# ---------------------------------------------------------------------------
# Save / import / export
# ---------------------------------------------------------------------------
def _summary(template: Mapping[str, Any]) -> Dict[str, Any]:
    audit = template.get("audit") if isinstance(template.get("audit"), Mapping) else {}
    provenance = template.get("provenance") if isinstance(template.get("provenance"), Mapping) else {}
    return {
        "semantic_digest": semantic_digest(template),
        "capability_digest": capability_digest(template),
        "config_version": template.get("config_version"),
        "modified_by": audit.get("modified_by"),
        "modified_at_utc": audit.get("modified_at_utc"),
        "provenance_status": provenance.get("status"),
        "model_name": template.get("model_name"),
        "sensor_type": template.get("sensor_type"),
    }


def _write_template(template: Mapping[str, Any], path: Path) -> Path:
    """Validates, then atomically writes *template* (plus digests) to *path*."""
    _raise_if_invalid(template)
    document = _build_document(template)
    _atomic_write(path, _serialize_document(document))
    return path


def _read_disk_template(path: Path) -> Dict[str, Any]:
    """Loads the template currently at *path* for the conflict check."""
    text = _read_text(path)
    document = _parse_json(text, path.name)
    if not isinstance(document, Mapping):
        raise _invalid(f"{path.name}: top-level value must be a JSON object", field_name=path.name)
    return {key: copy.deepcopy(value) for key, value in document.items() if key not in DIGEST_KEYS}


def rebase_source_digest(
    template: Mapping[str, Any],
    directory: Optional[PathLike] = None,
) -> Dict[str, Any]:
    """Returns a copy of *template* re-baselined to the library file on disk.

    ``save_template(..., overwrite=True)`` refuses to clobber a library file
    when ``audit.source_digest`` no longer matches the file on disk.  A CLI
    edit necessarily loads a *different* source file (the exported draft), so
    every edited template trips that stale-source guard even though the user
    explicitly asked to overwrite.  This helper exists for that explicit
    confirmation path only: it stamps ``audit.source_digest`` with the current
    library file digest (when the file exists) without touching semantics,
    validation or digests.  Callers that did not explicitly confirm an
    overwrite must never call it.
    """
    if not isinstance(template, Mapping):
        raise _invalid("template must be a JSON object", field_name="template")
    template_id = template.get("template_id")
    if isinstance(template_id, str):
        _check_template_id(template_id)
    path = _template_path(_resolve_dir(directory), template_id)
    updated = copy.deepcopy(dict(template))
    audit = updated.get("audit") if isinstance(updated.get("audit"), Mapping) else {}
    audit = dict(audit)
    audit["source_digest"] = source_digest(_read_text(path)) if path.is_file() else None
    audit["source_path"] = str(path)
    updated["audit"] = audit
    return updated


def save_template(
    template: Mapping[str, Any],
    directory: Optional[PathLike] = None,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically saves *template* as ``<directory>/<template_id>.json``.

    * validation problems other than ``[unverified]`` hints -> ``CONFIG_INVALID``;
    * same id on disk with a different ``semantic_digest`` -> ``TEMPLATE_CONFLICT``
      (``details.disk`` / ``details.memory`` / ``details.diff`` for comparison)
      unless ``overwrite=True`` – the caller's explicit confirmation;
    * ``overwrite=True`` still conflicts when the file changed on disk since the
      template was loaded from it (``audit.source_digest`` mismatch), so a
      concurrent editor is never clobbered;
    * same id with the same digest -> idempotent overwrite;
    * any write failure -> ``TEMPLATE_IO_ERROR``; never reports success.
    """
    if not isinstance(template, Mapping):
        raise _invalid("template must be a JSON object", field_name="template")
    template_id = template.get("template_id")
    if isinstance(template_id, str):
        _check_template_id(template_id)
    _raise_if_invalid(template)
    path = _template_path(_resolve_dir(directory), template_id)
    if path.is_file():
        disk = _read_disk_template(path)
        same_semantics = semantic_digest(disk) == semantic_digest(template)
        if not same_semantics:
            audit = template.get("audit") if isinstance(template.get("audit"), Mapping) else {}
            loaded_from = audit.get("source_digest")
            if not overwrite:
                raise _conflict(template_id, path, disk, template, reason="different semantics")
            if loaded_from is not None and loaded_from != source_digest(_read_text(path)):
                raise _conflict(
                    template_id,
                    path,
                    disk,
                    template,
                    reason="changed on disk after this template was loaded from it",
                )
    return _write_template(template, path)


def _conflict(
    template_id: Any,
    path: Path,
    disk: Mapping[str, Any],
    template: Mapping[str, Any],
    *,
    reason: str,
) -> ConfigError:
    return coded_error(
        "TEMPLATE_CONFLICT",
        f"template {template_id!r} already exists on disk ({reason})",
        field=template_id,
        details={
            "path": str(path),
            "disk": _summary(disk),
            "memory": _summary(template),
            "diff": semantic_change_set(disk, template),
        },
    )


def import_template(path: PathLike, sensor_key: Optional[str] = None) -> Dict[str, Any]:
    """Reads *path* into a validated template **without writing anything to disk**.

    Schema 2.0 template files are checked for embedded digests.  Legacy schema
    0.1 documents (a full ``sensors.json`` or a single sensor fragment) go
    through :mod:`schema_migrations` first and come back marked
    ``simulation_assumption`` / ``migrated_from_schema_0.1``.  A newer schema
    raises ``VERSION_UNSUPPORTED``.  Overwriting an existing template is the
    caller's decision (``save_template`` enforces the confirmation).
    """
    file_path = Path(path)
    text = _read_text(file_path)
    document = _parse_json(text, file_path.name)
    if not isinstance(document, Mapping):
        raise _invalid(f"{file_path.name}: top-level value must be a JSON object", field_name=file_path.name)
    if schema_migrations.looks_like_legacy_sensor(document):
        # A bare sensors.<key> fragment carries no schema_version; it is schema 0.1 by shape.
        version = schema_migrations.LEGACY_SCHEMA_VERSION
    else:
        version = schema_migrations.detect_schema_version(document)
    if schema_migrations.version_is_newer_than_latest(version):
        raise _version_unsupported(file_path.name, version)

    if version == LATEST_SCHEMA_VERSION:
        problems = _embedded_digest_problems(document)
        if problems:
            raise _invalid(
                f"{file_path.name}: embedded digests do not match the content: " + "; ".join(problems),
                field_name=file_path.name,
                violations=_violations_from_issues(problems),
            )
        template = {key: copy.deepcopy(value) for key, value in document.items() if key not in DIGEST_KEYS}
        compat = False
    elif version == schema_migrations.LEGACY_SCHEMA_VERSION:
        legacy = _legacy_document_for_import(document, file_path.name, sensor_key)
        result = schema_migrations.migrate_sensors_document(legacy)
        capabilities = schema_migrations.sensor_document_to_capabilities(result.document)
        template = next(iter(capabilities.values()))
        compat = True
    else:
        raise coded_error(
            "VERSION_UNSUPPORTED",
            f"{file_path.name}: schema_version {version!r} has no migration path to {LATEST_SCHEMA_VERSION!r}",
            field=file_path.name,
            details={"schema_version": version, "latest_supported": LATEST_SCHEMA_VERSION},
        )

    _raise_if_invalid(template)
    audit = template.get("audit") if isinstance(template.get("audit"), Mapping) else {}
    template["audit"] = {
        **audit,
        "source_digest": source_digest(text),
        "source_path": str(file_path),
        "imported_from_schema_version": version,
    }
    if compat:
        template["audit"]["migration_warnings"] = list(result.migration_warnings)
    return template


def _legacy_document_for_import(
    document: Mapping[str, Any], label: str, sensor_key: Optional[str]
) -> Dict[str, Any]:
    """Normalises a schema 0.1 file into ``{..., sensors: {key: sensor}}`` with one chosen sensor."""
    if "sensors" not in document:
        fragment_key = sensor_key
        if fragment_key is None:
            fragment_key = document.get("template_id")
        if not isinstance(fragment_key, str) or not fragment_key:
            fragment_key = document.get("type")
        if not isinstance(fragment_key, str) or not fragment_key:
            raise _invalid(
                f"{label}: legacy sensor fragment needs a 'type' or 'template_id' (or pass sensor_key)",
                field_name=label,
            )
        return {
            **copy.deepcopy(dict(document)),
            "schema_version": schema_migrations.LEGACY_SCHEMA_VERSION,
            "sensors": {fragment_key: copy.deepcopy(dict(document))},
        }

    sensors = document.get("sensors")
    if not isinstance(sensors, Mapping) or not sensors:
        raise _invalid(f"{label}: legacy document has no sensors", field_name="sensors")
    key = sensor_key
    if key is None:
        active = document.get("active_sensor")
        if isinstance(active, str) and active in sensors:
            key = active
        elif len(sensors) == 1:
            key = next(iter(sensors))
    if key is None:
        raise _invalid(
            f"{label}: legacy document holds several sensors; pass sensor_key to choose one "
            f"({', '.join(sorted(sensors))})",
            field_name="sensors",
        )
    if key not in sensors:
        raise _invalid(f"{label}: unknown sensor {key!r}", field_name="sensors")
    return {
        **copy.deepcopy(dict(document)),
        "active_sensor": key,
        "sensors": {key: copy.deepcopy(sensors[key])},
    }


def export_template(template: Mapping[str, Any], path: PathLike) -> Path:
    """Atomically writes *template* to *path* including all three digests.

    The file holds ``capability_digest``, ``semantic_digest`` and
    ``source_digest`` (content digest of the exported body).  An existing file
    at *path* is replaced – exporting is an explicit user action.
    """
    if not isinstance(template, Mapping):
        raise _invalid("template must be a JSON object", field_name="template")
    return _write_template(template, Path(path))


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------
class TemplateStore:
    """A directory of ``<template_id>.json`` scanner templates."""

    def __init__(self, directory: Optional[PathLike] = None) -> None:
        self.directory = _resolve_dir(directory)

    def path_for(self, template_id: str) -> Path:
        return _template_path(self.directory, template_id)

    def list(self) -> List[Dict[str, Any]]:
        """Summaries ``[{template_id, path, sensor_type, model_name, provenance_status, config_version, modified_at_utc}]``."""
        if not self.directory.is_dir():
            return []
        items: List[Dict[str, Any]] = []
        for file_path in sorted(self.directory.glob("*.json")):
            template = _load_template_file(file_path)
            audit = template.get("audit") if isinstance(template.get("audit"), Mapping) else {}
            provenance = template.get("provenance") if isinstance(template.get("provenance"), Mapping) else {}
            items.append(
                {
                    "template_id": template.get("template_id"),
                    "path": str(file_path),
                    "sensor_type": template.get("sensor_type"),
                    "model_name": template.get("model_name"),
                    "provenance_status": provenance.get("status"),
                    "config_version": template.get("config_version"),
                    "modified_at_utc": audit.get("modified_at_utc"),
                }
            )
        return sorted(items, key=lambda item: str(item["template_id"]))

    def get(self, template_id: str) -> Dict[str, Any]:
        template = _load_template_file(self.path_for(template_id))
        if template.get("template_id") != template_id:
            raise _invalid(
                f"template file holds template_id {template.get('template_id')!r}, expected {template_id!r}",
                field_name="template_id",
            )
        return template

    def put(self, template: Mapping[str, Any], *, overwrite: bool = False) -> Path:
        """Saves *template*; ``overwrite=True`` is the caller's confirmation to replace."""
        return save_template(template, self.directory, overwrite=overwrite)

    def delete(self, template_id: str) -> None:
        path = self.path_for(template_id)
        try:
            path.unlink()
        except FileNotFoundError as exc:
            raise _invalid(f"template {template_id!r} is not stored", field_name="template_id") from exc
        except OSError as exc:
            raise _io_error(f"cannot delete {path.name}: {exc}", path=path, cause=exc) from exc

    def export(self, template_id: str, path: PathLike) -> Path:
        return export_template(self.get(template_id), path)
