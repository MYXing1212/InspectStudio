# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Portable planning-result bundles: export, re-import and reproducibility check.

A planning run produces many artefacts (report, trajectory, coverage, timeline,
scene).  None of them was a single self-contained file an operator could hand to
a colleague and load again: the Studio's export button only printed a hint and
``--out`` wrote a directory whose report did not carry the timeline or the scene
needed for playback.

This module defines one deterministic JSON document, ``plan_bundle.json``:

* ``payload`` is the complete Studio/planner payload (scene dataset, trajectory,
  coverage, station frames, simulation timeline, gate, parameters);
* ``report`` is the optional CLI report when one was produced;
* ``digest`` is the SHA-256 of the canonical document without the digest field.

The digest makes silent edits detectable on import.  The bundle writer adds
no timestamps, PIDs or export paths of its own, so exporting the same plan
twice yields byte-identical files and the same auto-export directory.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping as _MappingABC
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

__all__ = [
    "BUNDLE_FILENAME",
    "BUNDLE_KIND",
    "BUNDLE_SCHEMA_VERSION",
    "PlanBundleError",
    "auto_export_plan",
    "build_plan_bundle",
    "default_export_root",
    "dumps",
    "export_plan_bundle",
    "jsonable",
    "load_plan_bundle",
    "reproduce_plan_bundle",
]

BUNDLE_SCHEMA_VERSION = "1.0"
BUNDLE_KIND = "inspect_studio.plan_result"
BUNDLE_FILENAME = "plan_bundle.json"


class PlanBundleError(ValueError):
    """Raised when a bundle cannot be read, is malformed, or fails its digest."""

    def __init__(self, code: str, message: str, *, field: str = "") -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.field = str(field)


def jsonable(value: Any) -> Any:
    """Converts numpy containers/scalars and tuples into JSON-native values."""
    value_type = type(value)
    if (
        value is None
        or value_type is str
        or value_type is int
        or value_type is float
        or value_type is bool
    ):
        return value
    if value_type is list or value_type is tuple:
        return [jsonable(item) for item in value]
    if value_type is dict:
        return {
            (key if type(key) is str else str(key)): jsonable(item)
            for key, item in value.items()
        }
    if isinstance(value, Path):
        return value.as_posix()
    # Subclasses (numpy scalars, custom mappings) go through the ABC checks.
    # ``collections.abc`` avoids the typing alias ``__instancecheck__`` wrapper,
    # which dominated this function when converting the large plan payloads.
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, _MappingABC):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    # numpy arrays/scalars without importing numpy at module import time
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return jsonable(tolist())
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return jsonable(item())
        except Exception:  # pragma: no cover - exotic scalar
            pass
    raise TypeError(f"value of type {type(value).__name__} is not JSON serialisable")


def _dumps_clean(value: Any) -> str:
    """Canonical pretty JSON for an already :func:`jsonable` document."""
    return (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )


def dumps(payload: Any) -> str:
    """Canonical deterministic JSON text (sorted keys, LF terminated)."""
    return _dumps_clean(jsonable(payload))


def _compact_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _digest_clean(document: Mapping[str, Any]) -> str:
    body = {key: value for key, value in document.items() if key != "digest"}
    return "sha256:" + hashlib.sha256(_compact_json(body).encode("utf-8")).hexdigest()


def _digest(document: Mapping[str, Any]) -> str:
    body = {key: value for key, value in document.items() if key != "digest"}
    return _digest_clean(jsonable(body))


def _payload_digest_clean(payload: Mapping[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(_compact_json(payload).encode("utf-8")).hexdigest()


def _payload_digest(payload: Mapping[str, Any]) -> str:
    return _payload_digest_clean(jsonable(payload))


def build_plan_bundle(
    payload: Mapping[str, Any], report: Optional[Mapping[str, Any]] = None
) -> Dict[str, Any]:
    """Builds the self-contained, digest-sealed planning-result bundle."""
    clean_payload = jsonable(dict(payload))
    trajectory = clean_payload.get("trajectory_payload") or {}
    coverage = clean_payload.get("coverage_payload") or {}
    timeline = clean_payload.get("simulation_timeline") or {}
    stations = clean_payload.get("station_link_frames") or []
    report_version = ""
    if isinstance(report, Mapping):
        report_version = str(report.get("plan_version") or "")
    # Everything fed to the digest/serialisers below comes from ``clean_payload``
    # or goes through ``jsonable`` once, so the clean helpers skip the repeated
    # tree walk that used to dominate bundle exports.
    clean_report = jsonable(dict(report)) if report is not None else None
    bundle: Dict[str, Any] = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "kind": BUNDLE_KIND,
        "plan_version": str(
            trajectory.get("plan_version")
            or timeline.get("plan_version")
            or clean_payload.get("plan_version")
            or report_version
            or ""
        ),
        "trajectory_digest": _payload_digest_clean(trajectory),
        "timeline_digest": str(timeline.get("timeline_digest") or ""),
        "station_count": len(stations),
        "coverage": coverage.get("global_coverage"),
        "payload": clean_payload,
    }
    if clean_report is not None:
        bundle["report"] = clean_report
    bundle["digest"] = _digest_clean(bundle)
    return bundle


def export_plan_bundle(
    payload: Mapping[str, Any],
    target: str | Path,
    *,
    report: Optional[Mapping[str, Any]] = None,
    extra_files: Optional[Mapping[str, bytes]] = None,
) -> Path:
    """Writes ``plan_bundle.json`` into ``target`` (directory or .json path)."""
    destination = Path(target)
    if destination.suffix.lower() == ".json":
        bundle_path = destination
        directory = destination.parent
    else:
        directory = destination
        bundle_path = directory / BUNDLE_FILENAME
    directory.mkdir(parents=True, exist_ok=True)
    bundle = build_plan_bundle(payload, report)
    bundle_path.write_bytes(_dumps_clean(bundle).encode("utf-8"))
    for name, content in (extra_files or {}).items():
        safe = Path(str(name)).name
        if safe and safe not in {"", ".", ".."}:
            (directory / safe).write_bytes(content)
    return bundle_path


def default_export_root() -> Path:
    """Default root for automatic exports (``results/plans`` under the repo).

    ``INSPECT_STUDIO_EXPORT_DIR`` overrides it for tests and sighted users who
    keep results on another drive.  The path is never embedded in the bundle.
    """
    override = os.environ.get("INSPECT_STUDIO_EXPORT_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    repo = Path(__file__).resolve().parents[2]
    return repo / "results" / "plans"


def auto_export_plan(
    payload: Mapping[str, Any],
    *,
    report: Optional[Mapping[str, Any]] = None,
    root: Optional[str | Path] = None,
    bundle: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Exports one plan into a content-addressed directory under ``root``.

    The directory name is derived from the bundle digest, so repeated runs of
    the same plan overwrite identical bytes while a changed plan never aliases
    the previous result.  Sidecars (trajectory, coverage, summary) are written
    next to the bundle for quick inspection without opening the Studio.

    ``bundle`` may carry an already built bundle from :func:`build_plan_bundle`
    for the same ``payload``/``report``; the CLI passes it so one run does not
    serialise and digest the same document twice.
    """
    if bundle is None:
        bundle = build_plan_bundle(payload, report)
    digest = str(bundle["digest"]).split(":", 1)[-1]
    base = Path(root) if root is not None else default_export_root()
    directory = base / f"plan_{digest[:16]}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / BUNDLE_FILENAME).write_bytes(_dumps_clean(bundle).encode("utf-8"))
    trajectory = bundle["payload"].get("trajectory_payload") or {}
    coverage = bundle["payload"].get("coverage_payload") or {}
    timeline = bundle["payload"].get("simulation_timeline") or {}
    (directory / "trajectory.json").write_bytes(_dumps_clean(trajectory).encode("utf-8"))
    (directory / "coverage.json").write_bytes(_dumps_clean(coverage).encode("utf-8"))
    stations = bundle.get("station_count", 0)
    coverage_value = bundle.get("coverage")
    lines = [
        "# InspectStudio 规划结果导出",
        "",
        f"- 结果摘要：`{bundle['digest']}`",
        f"- 轨迹摘要：`{bundle['trajectory_digest']}`",
        f"- 时间轴摘要：`{bundle['timeline_digest'] or '（无）'}`",
        f"- 测量站数：{stations}",
        f"- 全局覆盖率：{coverage_value if coverage_value is not None else '—'}",
        f"- 包含报告：{'是' if 'report' in bundle else '否'}",
        "",
        "在 Studio 的文件菜单选择「导入规划结果…」并选中 `plan_bundle.json`，",
        "即可恢复场景、轨迹、时间轴与导出闸门状态；也可用",
        "`python -m inspect_studio.cli replay --input plan_bundle.json` 校验并回放。",
        "",
    ]
    (directory / "summary.md").write_bytes("\n".join(lines).encode("utf-8"))
    return directory / BUNDLE_FILENAME


def load_plan_bundle(path: str | Path) -> Dict[str, Any]:
    """Loads and validates a bundle; directory paths find ``plan_bundle.json``."""
    source = Path(path)
    if source.is_dir():
        source = source / BUNDLE_FILENAME
    if not source.is_file():
        raise PlanBundleError(
            "PLAN_BUNDLE_MISSING",
            f"plan bundle does not exist: {source}",
            field="path",
        )
    try:
        # ``utf-8-sig`` accepts bundles saved by Notepad / PowerShell with a
        # UTF-8 BOM (the same convention as the config and sample readers);
        # plain UTF-8 input is unaffected.
        raw = source.read_text(encoding="utf-8-sig")
        document = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PlanBundleError(
            "PLAN_BUNDLE_INVALID",
            f"plan bundle is not valid UTF-8 JSON: {exc}",
            field="file",
        ) from exc
    if not isinstance(document, Mapping):
        raise PlanBundleError(
            "PLAN_BUNDLE_INVALID", "plan bundle root must be an object", field="root"
        )
    if document.get("kind") != BUNDLE_KIND:
        raise PlanBundleError(
            "PLAN_BUNDLE_INVALID",
            f"unsupported plan bundle kind: {document.get('kind')!r}",
            field="kind",
        )
    if str(document.get("schema_version")) != BUNDLE_SCHEMA_VERSION:
        raise PlanBundleError(
            "PLAN_BUNDLE_VERSION",
            f"unsupported plan bundle schema_version: {document.get('schema_version')!r}",
            field="schema_version",
        )
    expected = str(document.get("digest") or "")
    if not expected:
        raise PlanBundleError(
            "PLAN_BUNDLE_INVALID", "plan bundle has no digest", field="digest"
        )
    try:
        # ``document`` was parsed from JSON, so every node is already JSON-native.
        actual = _digest_clean(document)
    except (TypeError, ValueError) as exc:
        raise PlanBundleError(
            "PLAN_BUNDLE_INVALID",
            f"plan bundle contains non-serialisable values: {exc}",
            field="payload",
        ) from exc
    if actual != expected:
        raise PlanBundleError(
            "PLAN_BUNDLE_DIGEST_MISMATCH",
            "plan bundle digest does not match its contents (file was modified or truncated)",
            field="digest",
        )
    payload = document.get("payload")
    if not isinstance(payload, Mapping):
        raise PlanBundleError(
            "PLAN_BUNDLE_INVALID", "plan bundle payload must be an object", field="payload"
        )
    for key in ("trajectory_payload", "coverage_payload"):
        if not isinstance(payload.get(key), Mapping):
            raise PlanBundleError(
                "PLAN_BUNDLE_INVALID",
                f"plan bundle payload is missing {key}",
                field=f"payload.{key}",
            )
    return dict(document)


def _require_strict_int(value: Any, field: str, label: str) -> int:
    """Counts must be JSON integers; ``28.9``/``True``/``"28"`` are corruption."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise PlanBundleError(
            "PLAN_BUNDLE_INVALID",
            f"{label} must be an integer, got {value!r}",
            field=field,
        )
    return value


def _require_sequence(value: Any, field: str, label: str) -> list:
    """Optional list fields accept ``None`` (absent), never scalars or mappings."""
    if value is None:
        return []
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(
        value, (list, tuple)
    ):
        raise PlanBundleError(
            "PLAN_BUNDLE_INVALID",
            f"{label} must be a list, got {type(value).__name__}",
            field=field,
        )
    return list(value)


def reproduce_plan_bundle(bundle: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Validates internal consistency and returns ``(payload, replay_summary)``.

    This is a deterministic reconstruction check, not a second planner run: it
    verifies station alignment, timeline frame integrity, and (when the bundle
    carries a report) that the report trajectory matches the payload trajectory.
    """
    payload = jsonable(dict(bundle.get("payload") or {}))
    trajectory = dict(payload.get("trajectory_payload") or {})
    coverage = dict(payload.get("coverage_payload") or {})
    stations = _require_sequence(
        payload.get("station_link_frames"),
        "payload.station_link_frames",
        "station_link_frames",
    )
    station_angles = _require_sequence(
        payload.get("station_joint_angles"),
        "payload.station_joint_angles",
        "station_joint_angles",
    )
    for index, frame in enumerate(stations):
        if not isinstance(frame, (list, tuple)):
            raise PlanBundleError(
                "PLAN_BUNDLE_INVALID",
                f"station_link_frames[{index}] must be a list of link matrices, "
                f"got {type(frame).__name__}",
                field=f"payload.station_link_frames[{index}]",
            )
    for index, angles in enumerate(station_angles):
        if not isinstance(angles, (list, tuple)):
            raise PlanBundleError(
                "PLAN_BUNDLE_INVALID",
                f"station_joint_angles[{index}] must be a list of joint values, "
                f"got {type(angles).__name__}",
                field=f"payload.station_joint_angles[{index}]",
            )
    timeline = payload.get("simulation_timeline")
    frames = []
    timeline_digest = ""
    if timeline is not None and not isinstance(timeline, Mapping):
        raise PlanBundleError(
            "PLAN_BUNDLE_INVALID",
            f"payload simulation_timeline must be an object, got {type(timeline).__name__}",
            field="payload.simulation_timeline",
        )
    if isinstance(timeline, Mapping):
        frames = _require_sequence(
            timeline.get("frames"),
            "payload.simulation_timeline.frames",
            "timeline frames",
        )
        timeline_digest = str(timeline.get("timeline_digest") or "")
        declared = timeline.get("frame_count")
        if declared is not None:
            declared_frames = _require_strict_int(
                declared,
                "payload.simulation_timeline.frame_count",
                "timeline frame_count",
            )
            if declared_frames != len(frames):
                raise PlanBundleError(
                    "PLAN_BUNDLE_INVALID",
                    f"timeline frame_count {declared} != {len(frames)} frames",
                    field="payload.simulation_timeline.frame_count",
                )
        for index, frame in enumerate(frames):
            if not isinstance(frame, Mapping):
                raise PlanBundleError(
                    "PLAN_BUNDLE_INVALID",
                    f"timeline frame {index} must be an object, got {type(frame).__name__}",
                    field=f"payload.simulation_timeline.frames[{index}]",
                )
        declared_timeline_digest = str(bundle.get("timeline_digest") or "")
        if declared_timeline_digest and timeline_digest and (
            declared_timeline_digest != timeline_digest
        ):
            raise PlanBundleError(
                "PLAN_BUNDLE_INVALID",
                "payload timeline does not match the bundle timeline_digest",
                field="timeline_digest",
            )
    declared_stations = bundle.get("station_count")
    if declared_stations is not None:
        declared_station_count = _require_strict_int(
            declared_stations, "station_count", "bundle station_count"
        )
        if stations and declared_station_count != len(stations):
            raise PlanBundleError(
                "PLAN_BUNDLE_INVALID",
                f"bundle station_count {declared_stations} != {len(stations)} station frames",
                field="station_count",
            )
    if station_angles and stations and len(station_angles) != len(stations):
        raise PlanBundleError(
            "PLAN_BUNDLE_INVALID",
            "station_joint_angles and station_link_frames have different lengths",
            field="payload.station_joint_angles",
        )
    trajectory_stations = trajectory.get("measurement_station_count")
    if trajectory_stations is not None:
        trajectory_station_count = _require_strict_int(
            trajectory_stations,
            "payload.trajectory_payload.measurement_station_count",
            "trajectory measurement_station_count",
        )
        if stations and trajectory_station_count != len(stations):
            raise PlanBundleError(
                "PLAN_BUNDLE_INVALID",
                f"trajectory reports {trajectory_stations} stations but payload carries "
                f"{len(stations)} station frames",
                field="payload.station_link_frames",
            )
    report = bundle.get("report")
    if isinstance(report, Mapping):
        report_trajectory = report.get("trajectory")
        if isinstance(report_trajectory, Mapping):
            if _payload_digest_clean(report_trajectory) != _payload_digest_clean(trajectory):
                raise PlanBundleError(
                    "PLAN_BUNDLE_INVALID",
                    "embedded report trajectory does not match payload trajectory",
                    field="report.trajectory",
                )
    trajectory_digest = _payload_digest_clean(trajectory)
    if bundle.get("trajectory_digest") and trajectory_digest != bundle["trajectory_digest"]:
        raise PlanBundleError(
            "PLAN_BUNDLE_INVALID",
            "payload trajectory does not match the bundle trajectory_digest",
            field="trajectory_digest",
        )
    summary = {
        "digest": str(bundle.get("digest") or ""),
        "plan_version": str(
            trajectory.get("plan_version")
            or (timeline.get("plan_version") if isinstance(timeline, Mapping) else "")
            or bundle.get("plan_version")
            or (report.get("plan_version") if isinstance(report, Mapping) else "")
            or ""
        ),
        "trajectory_digest": trajectory_digest,
        "timeline_digest": str(
            (timeline.get("timeline_digest") if isinstance(timeline, Mapping) else "")
            or bundle.get("timeline_digest")
            or ""
        ),
        "station_count": len(stations),
        "frame_count": len(frames),
        "coverage": coverage.get("global_coverage"),
        "valid": bool(trajectory.get("valid", False)),
        "reproduced": True,
    }
    return payload, summary
