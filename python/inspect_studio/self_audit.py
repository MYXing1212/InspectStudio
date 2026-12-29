# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Automated self-audit, failure triage and iteration history.

This module turns the lessons of the industrial-part planning iterations into a
repeatable loop:

1. **Built-in contract checks** -- fast Python-only probes for the failure
   modes that actually escaped earlier rounds: native IGES stdout banners,
   malformed lazy config values, point-cloud ROI over-decimation, bundle
   digest/version drift, replay offset accumulation, missing artefact paths and
   Studio UI entry points.
2. **Pytest stage with transient retry** -- runs a focused or full pytest
   selection, parses failures into diagnoses, retries only when the failure
   signature is a known transient file-lock race on Windows, and resolves the
   attempt once the rerun passes.
3. **History ledger** -- appends a compact summary (tier, commit, status,
   failing checks, diagnosis codes) as JSON Lines so improvements or
   regressions across iterations are visible.

Usage::

    python -m inspect_studio.self_audit --tier quick --out results/self_audit/latest
    python -m inspect_studio.self_audit --tier standard --history
    python -m inspect_studio.self_audit --tier full --targets tests/test_t62_industrial_planning_iterations.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time as time_module
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "AUDIT_KIND",
    "AUDIT_SCHEMA_VERSION",
    "DIAGNOSIS_RULES",
    "append_audit_history",
    "diagnose_failure",
    "main",
    "parse_pytest_summary",
    "run_audit",
    "run_builtin_checks",
    "run_pytest_stage",
    "write_audit_report",
]

AUDIT_KIND = "inspect_studio.self_audit"
AUDIT_SCHEMA_VERSION = "1.0"

Runner = Callable[[Sequence[str]], Tuple[int, str]]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Failure triage
# ---------------------------------------------------------------------------

#: Signature -> diagnosis.  ``transient`` failures may be retried once (or as
#: many times as the caller allows); everything else is a real defect signal.
DIAGNOSIS_RULES: Tuple[Dict[str, Any], ...] = (
    {
        "code": "TRANSIENT_FILE_LOCK",
        "pattern": r"PermissionError|WinError 5|being used by another process|Access is denied|另一个程序正在使用|os\.replace",
        "summary": "Windows file lock / atomic replace race (timing.json or temp artefacts)",
        "suggestions": [
            "Retry the failed node once; fail closed if it repeats.",
            "Avoid keeping result files open while os.replace writes them.",
        ],
        "transient": True,
    },
    {
        "code": "NATIVE_STDOUT_POLLUTION",
        "pattern": r"Total number of loaded entities|Expecting value: line 1 column 1|JSONDecodeError",
        "summary": "Native reader banner leaked onto stdout and broke the single-JSON CLI contract",
        "suggestions": [
            "Keep fd1 redirected to stderr around OCCT/B-rep ReadFile/TransferRoots.",
            "Re-run tests/test_t62_industrial_planning_iterations.py IGES case.",
        ],
        "transient": False,
    },
    {
        "code": "CORE_BUILD_MISSING",
        "pattern": r"DLL load failed|找不到指定的模块|No module named ['\"]?inspect_core|ImportError:.*inspect_core",
        "summary": "inspect_core extension or CUDA runtime DLL is not resolvable",
        "suggestions": [
            "Import inspect_studio before inspect_core (registers CUDA DLL dirs).",
            "Run bash scripts/build_core.sh to rebuild and sync the .pyd.",
        ],
        "transient": False,
    },
    {
        "code": "BUNDLE_INTEGRITY",
        "pattern": r"PLAN_BUNDLE_|timeline_digest|trajectory_digest|plan_bundle",
        "summary": "Plan bundle digest/version/timeline consistency failure",
        "suggestions": [
            "Check build_plan_bundle/reproduce_plan_bundle validation and report fallback.",
            "Confirm replay --part-offset is absolute and idempotent.",
        ],
        "transient": False,
    },
    {
        "code": "TARGET_SAMPLING",
        "pattern": r"FromPointCloudRegion|point_cloud_roi|point_count|ROI.*sample|target.*sample",
        "summary": "Target sampling/count regression (explicit ROI points thinned or duplicated)",
        "suggestions": [
            "Verify FromPointCloudRegion only merges coincident points (Decimate 0.1 mm).",
            "Check scene.targets.point_count equals spec points for small parts.",
        ],
        "transient": False,
    },
    {
        "code": "CONFIG_VALIDATION",
        "pattern": r"CONFIG_INVALID|workpiece_translation_mm|validate_rejects",
        "summary": "Lazy configuration validation returned ok for malformed input",
        "suggestions": [
            "Call optional accessors from validate and report the failing field.",
        ],
        "transient": False,
    },
    {
        "code": "VISUALIZATION_RENDER",
        "pattern": r"plan_video|render_plan_video|Open3D|Filament|GIF|_native_stdout",
        "summary": "Rendering/video pipeline regression",
        "suggestions": [
            "Run the replay/video test subset headless and inspect the generated GIF.",
            "Confirm CJK font discovery and Pillow availability.",
        ],
        "transient": False,
    },
    {
        "code": "STUDIO_UI",
        "pattern": r"studio_menu|studio_ui|part_path_text|_load_part|_part_translation|studio_gui",
        "summary": "Studio UI/menu/status contract regression",
        "suggestions": [
            "Check menu tokens, status feedback and imported placement reporting.",
        ],
        "transient": False,
    },
)


def diagnose_failure(text: str) -> List[Dict[str, Any]]:
    """Classifies failure output into actionable diagnosis dictionaries."""
    haystack = str(text or "")
    matched: List[Dict[str, Any]] = []
    for rule in DIAGNOSIS_RULES:
        if re.search(rule["pattern"], haystack, flags=re.IGNORECASE):
            matched.append(
                {
                    "code": rule["code"],
                    "summary": rule["summary"],
                    "suggestions": list(rule["suggestions"]),
                    "transient": bool(rule["transient"]),
                }
            )
    if not matched:
        matched.append(
            {
                "code": "UNCLASSIFIED_FAILURE",
                "summary": "No known signature matched; inspect the pytest tail",
                "suggestions": [
                    "Reproduce the failing node directly with -vv.",
                    "Add a regression test before changing production code.",
                ],
                "transient": False,
            }
        )
    return matched


# ---------------------------------------------------------------------------
# Built-in contract checks (fast, no full planning run)
# ---------------------------------------------------------------------------


def _matrix(x: float, y: float, z: float) -> List[List[float]]:
    return [
        [1.0, 0.0, 0.0, float(x)],
        [0.0, 1.0, 0.0, float(y)],
        [0.0, 0.0, 1.0, float(z)],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _synthetic_payload(stations: int = 1) -> Dict[str, Any]:
    frames = []
    for index in range(stations + 1):
        frames.append(
            {
                "time_s": float(index) * 0.5,
                "q_rad": [0.05 * index] + [0.0] * 5,
                "link_frames": [
                    _matrix(index * 10.0, -20.0, 100.0 + index * 5.0)
                    for _ in range(7)
                ],
                "sensor_pose": {
                    "position_mm": [index * 30.0, -40.0, 180.0],
                    "orientation": {"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0},
                },
                "cumulative_coverage": float(index)
                / float(stations + 1),
                "measurement_active": True,
                "waypoint_index": index,
            }
        )
    station_frames = [
        [_matrix(index * 25.0, -50.0, 150.0) for _ in range(7)]
        for index in range(stations)
    ]
    waypoints = [
        {
            "q_rad": [0.0] * 6,
            "is_measurement": True,
            "sensor_pose": {
                "position_mm": [index * 25.0, -50.0, 150.0],
                "orientation": {"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0},
            },
            "cumulative_coverage": float(index + 1) / stations,
        }
        for index in range(stations)
    ]
    trajectory = {
        "waypoints": waypoints,
        "segments": [],
        "measurement_station_count": stations,
        "plan_version": "audit-plan-1",
        "valid": True,
    }
    timeline = {
        "frames": frames,
        "frame_count": len(frames),
        "timeline_digest": "sha256:audit-timeline",
        "plan_version": "audit-plan-1",
        "total_time_s": 1.0,
    }
    return {
        "scene_dataset": {
            "workpiece": {
                "id": "audit_cube",
                "vertices": [
                    [300.0, -130.0, 100.0],
                    [340.0, -130.0, 100.0],
                    [340.0, -90.0, 100.0],
                    [300.0, -90.0, 100.0],
                    [300.0, -130.0, 140.0],
                    [340.0, -130.0, 140.0],
                    [340.0, -90.0, 140.0],
                    [300.0, -90.0, 140.0],
                ],
                "triangles": [
                    [0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7],
                    [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                    [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
                ],
            },
            "obstacles": [],
        },
        "trajectory_payload": trajectory,
        "coverage_payload": {
            "global_coverage": 1.0,
            "per_point_covered": [True, True],
        },
        "station_link_frames": station_frames,
        "station_joint_angles": [[0.0] * 6 for _ in range(stations)],
        "simulation_timeline": timeline,
        "export_gate": {"allowed": False, "blocking_reasons": []},
        "parameters": {"target_coverage": 1.0},
    }


def _check_core_kernel_import() -> str:
    import inspect_studio  # noqa: F401  (registers CUDA DLL directories)
    import inspect_core as core

    info = core.build_info()
    if "inspect_core" not in str(info):
        raise AssertionError(f"unexpected build_info: {info!r}")
    return str(info)


def _check_point_cloud_sampling() -> str:
    from . import target_spec

    points = [
        [324.7285, -130.8501, 43.02],
        [309.8268, -129.0296, 43.02],
        [317.9159, -120.0005, 43.02],
        [316.0643, -139.4224, 43.02],
        [326.9319, -122.4916, 43.02],
        [324.2991, -138.7157, 43.02],
        [316.4496, -126.7522, 43.02],
        [315.3810, -133.2274, 43.02],
    ]
    spec = {
        "targets": [
            {
                "id": "audit_roi",
                "source_kind": "point_cloud_region",
                "points_mm": points,
                "normals": [[0.0, 0.0, 1.0]] * len(points),
                "tolerance": {
                    "position_tol_mm": 0.5,
                    "angular_tol_rad": 0.35,
                    "coverage_threshold": 0.6,
                },
            }
        ]
    }
    _, datasets = target_spec.build_targets_from_spec(spec, 42)
    kept = len(datasets[0]["point_ids"])
    if kept != len(points):
        raise AssertionError(
            f"ROI points were thinned: kept {kept} of {len(points)}"
        )
    duplicate = {
        "targets": [
            {
                "id": "audit_dup",
                "source_kind": "point_cloud_region",
                "points_mm": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
            }
        ]
    }
    _, dup = target_spec.build_targets_from_spec(duplicate, 42)
    if len(dup[0]["point_ids"]) != 2:
        raise AssertionError("coincident ROI points were not merged")
    return f"{kept}/{len(points)} ROI points preserved; duplicate merged"


def _check_plan_bundle_roundtrip() -> str:
    from . import plan_bundle

    payload = _synthetic_payload(stations=2)
    report = {
        "plan_version": "audit-plan-1",
        "trajectory": payload["trajectory_payload"],
    }
    with tempfile.TemporaryDirectory(prefix="inspect_audit_bundle_") as tmp:
        first = plan_bundle.export_plan_bundle(
            payload, Path(tmp) / "a", report=report
        )
        second = plan_bundle.export_plan_bundle(
            payload, Path(tmp) / "b", report=report
        )
        if first.read_bytes() != second.read_bytes():
            raise AssertionError("bundle export is not byte-deterministic")
        loaded = plan_bundle.load_plan_bundle(first)
        _, summary = plan_bundle.reproduce_plan_bundle(loaded)
        if not summary.get("reproduced") or summary.get("station_count") != 2:
            raise AssertionError(f"unexpected reproduce summary: {summary}")
        tampered = json.loads(first.read_text(encoding="utf-8"))
        tampered["payload"]["coverage_payload"]["global_coverage"] = 0.0
        bad = Path(tmp) / "tampered.json"
        bad.write_text(json.dumps(tampered), encoding="utf-8")
        try:
            plan_bundle.load_plan_bundle(bad)
        except plan_bundle.PlanBundleError as exc:
            if exc.code != "PLAN_BUNDLE_DIGEST_MISMATCH":
                raise AssertionError(f"unexpected tamper code: {exc.code}")
        else:
            raise AssertionError("tampered bundle was accepted")
    return "deterministic export, reproduce and digest tamper rejection"


def _check_plan_video() -> str:
    from . import plan_video

    with tempfile.TemporaryDirectory(prefix="inspect_audit_video_") as tmp:
        target = Path(tmp) / "audit.gif"
        info = plan_video.render_plan_video(
            _synthetic_payload(stations=1),
            target,
            width=160,
            height=120,
            fps=2.0,
            max_frames=2,
        )
        if not target.is_file() or int(info.get("frame_count", 0)) < 1:
            raise AssertionError(f"video was not produced: {info}")
    return f"GIF {info.get('width')}x{info.get('height')} frames={info.get('frame_count')}"


def _check_cli_contract() -> str:
    from . import cli

    parser = cli.build_parser()
    choices = None
    for action in parser._subparsers._group_actions:
        choices = getattr(action, "choices", None)
        if choices:
            break
    for command in ("run", "replay", "validate"):
        if not choices or command not in choices:
            raise AssertionError(f"missing CLI subcommand: {command}")
    run_parser = choices["run"]
    target_action = next(
        action for action in run_parser._actions if action.dest == "target_coverage"
    )
    if "tolerance.coverage_threshold" not in target_action.help:
        raise AssertionError("--target-coverage help lost the gate threshold source")
    payload = _synthetic_payload(stations=1)
    workpiece = payload["scene_dataset"]["workpiece"]
    workpiece["vertices"] = [
        [300.0 + 320.0, -130.0 - 130.0, 100.0 + 36.0],
        [340.0 + 320.0, -130.0 - 130.0, 100.0 + 36.0],
    ]
    workpiece["translation_mm"] = [320.0, -130.0, 36.0]
    first = cli._override_workpiece_translation(payload, [320.0, -130.0, 36.0])
    if first != [320.0, -130.0, 36.0] or workpiece["vertices"][0] != pytest_approx(
        [620.0, -260.0, 136.0]
    ):
        raise AssertionError("replay offset override is not absolute/idempotent")
    refs = cli._artifact_refs(
        Path("results") / "audit_run", {"report": Path("audit_run") / "report.json"}
    )
    if refs.get("report") != str(Path("results") / "audit_run" / "report.json"):
        raise AssertionError(f"artifact path lost its parent: {refs}")
    return "subcommands, coverage help, replay offset and artifact paths intact"


def pytest_approx(value: Sequence[float], tol: float = 1e-6) -> Any:
    class _Approx:
        def __eq__(self, other: object) -> bool:
            try:
                return all(
                    abs(float(a) - float(b)) <= tol
                    for a, b in zip(value, other)  # type: ignore[arg-type]
                )
            except TypeError:
                return False

    return _Approx()


def _check_studio_contract() -> str:
    source = (_repo_root() / "sim" / "studio_gui.py").read_text(
        encoding="utf-8-sig"
    )
    required = (
        "导入规划结果…",
        "生成规划视频",
        "播放规划视频",
        "_part_translation",
        "part_dialog",
    )
    missing = [token for token in required if token not in source]
    if missing:
        raise AssertionError(f"Studio contract missing: {missing}")
    return "menu entries, plan import/export/video and placement feedback present"


def _check_kinematic_consistency() -> str:
    from sim import kinematic_audit

    root = _repo_root()
    targets: List[Any] = [root / "configs" / "demo_arm.urdf"]
    urdf_root = root / "resources" / "URDF"
    if urdf_root.is_dir():
        targets.extend(sorted(urdf_root.glob("*/*.urdf")))
    elif not targets[0].is_file():
        raise AssertionError("missing URDF files under configs/ and resources/URDF/")
    details: List[str] = []
    failures: List[str] = []
    for path in targets:
        if not path.is_file():
            failures.append(f"{path.name}: missing URDF file")
            continue
        report = kinematic_audit.audit_kinematic_consistency(str(path))
        if not report.get("passed"):
            codes = sorted(
                {
                    str(item.get("code", "error"))
                    for item in report.get("issues", [])
                }
            )
            failures.append(f"{path.name}: {', '.join(codes) or 'audit failed'}")
            continue
        details.append(
            f"{path.stem}: dof={report.get('dof')} "
            f"witness_delta={float(report.get('witness_max_delta_mm', 0.0)):.1e}mm"
        )
    if failures:
        raise AssertionError("; ".join(failures))
    return "; ".join(details)


def _check_planning_methods_contract() -> str:
    """Registry/Studio parity plus a smoke plan for the feature-aware methods."""
    import numpy as np

    from sim import planning_methods, studio_state

    expected = tuple(planning_methods.PLANNING_METHODS)
    if tuple(studio_state.PLANNING_METHODS) != expected:
        raise AssertionError("studio_state.PLANNING_METHODS is out of sync")
    for method in ("feature_fmq", "degeneracy_nbv"):
        if method not in expected:
            raise AssertionError(f"missing planning method: {method}")
        if not planning_methods.METHOD_LABELS.get(method):
            raise AssertionError(f"missing label for planning method: {method}")
    axis = np.linspace(-50.0, 50.0, 3)
    vertices = np.asarray(
        [[float(x), float(y), 0.0] for y in axis for x in axis], dtype=float
    )
    triangles = np.asarray(
        [
            [0, 1, 3], [1, 4, 3], [1, 2, 4], [2, 5, 4],
            [3, 4, 6], [4, 7, 6], [4, 5, 7], [5, 8, 7],
        ],
        dtype=int,
    )
    surface = planning_methods.SurfaceModel(vertices, triangles, np.zeros((0, 3)))
    cone = planning_methods.ScanCone(
        fov_width_deg=45.0,
        fov_height_deg=30.0,
        working_distance_mm=300.0,
        dof_min_mm=200.0,
        dof_max_mm=400.0,
        max_incidence_deg=45.0,
        detector_width_px=2048,
        max_gsd_mm=0.6,
    )
    scene = planning_methods.PlanningScene(surface, cone)
    fmq = planning_methods.plan(scene, "feature_fmq", spacing_mm=25.0, max_views=4)
    if int(fmq.stats.get("feature_total", 0)) < 1 or not fmq.stats.get(
        "feature_reports"
    ):
        raise AssertionError("feature_fmq did not report per-feature FMQ metrics")
    nbv = planning_methods.plan(scene, "degeneracy_nbv", spacing_mm=25.0, max_views=4)
    if not isinstance(nbv.stats.get("observability"), dict) or not nbv.stats.get(
        "reliability"
    ):
        raise AssertionError("degeneracy_nbv did not report pose observability")
    return (
        f"feature_fmq={len(fmq.viewpoints)} views, "
        f"degeneracy_nbv={len(nbv.viewpoints)} views, "
        f"methods={len(expected)}"
    )


BUILTIN_CHECKS: Tuple[Tuple[str, str, Callable[[], str]], ...] = (
    ("core_kernel_import", "内核/CUDA 运行时加载", _check_core_kernel_import),
    ("point_cloud_sampling", "点云 ROI 目标采样", _check_point_cloud_sampling),
    ("plan_bundle_roundtrip", "规划结果包往返/确定性/篡改", _check_plan_bundle_roundtrip),
    ("plan_video_render", "规划视频离屏渲染", _check_plan_video),
    ("cli_contract", "CLI 契约/回放偏移/产物路径", _check_cli_contract),
    ("studio_contract", "Studio 菜单与摆放反馈契约", _check_studio_contract),
    ("kinematic_consistency", "运动学双链单关节 witness 一致性", _check_kinematic_consistency),
    (
        "planning_methods_contract",
        "特征 FMQ / 退化感知 NBV 规划契约",
        _check_planning_methods_contract,
    ),
)


def run_builtin_checks() -> List[Dict[str, Any]]:
    """Runs all fast contract probes and returns structured check results."""
    results: List[Dict[str, Any]] = []
    for check_id, title, function in BUILTIN_CHECKS:
        started = time_module.perf_counter()
        try:
            detail = str(function())
            passed = True
            error = ""
        except Exception as exc:  # pragma: no cover - failure path exercised in tests
            detail = ""
            passed = False
            error = f"{type(exc).__name__}: {exc}"
        results.append(
            {
                "id": check_id,
                "title": title,
                "passed": passed,
                "detail": detail,
                "error": error,
                "duration_ms": round(
                    (time_module.perf_counter() - started) * 1000.0, 2
                ),
            }
        )
    return results


# ---------------------------------------------------------------------------
# Pytest stage with transient retry and failure triage
# ---------------------------------------------------------------------------


def parse_pytest_summary(text: str) -> Dict[str, int]:
    """Extracts passed/failed/skipped/errors counts from pytest's last line."""
    summary = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
    matches = re.findall(
        r"(\d+)\s+(passed|failed|skipped|errors?)\b", str(text or "")
    )
    for raw, label in matches:
        key = "errors" if label.startswith("error") else label
        if key in summary:
            summary[key] = int(raw)
    return summary


def _failed_node_ids(text: str) -> List[str]:
    nodes: List[str] = []
    for line in str(text or "").splitlines():
        match = re.match(r"^FAILED\s+(\S+)", line.strip())
        if match and match.group(1) not in nodes:
            nodes.append(match.group(1))
    return nodes


def _default_pytest_runner(targets: Sequence[str]) -> Tuple[int, str]:
    root = _repo_root()
    env = dict(os.environ)
    paths = [str(root), str(root / "python")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    command = [
        sys.executable,
        "-m",
        "pytest",
        *[str(target) for target in targets],
        "-q",
        "-p",
        "no:cacheprovider",
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1800,
        )
    except subprocess.TimeoutExpired as exc:
        return 124, f"pytest timed out after {exc.timeout}s"
    except OSError as exc:
        return 125, f"pytest could not start: {exc}"
    return completed.returncode, (completed.stdout or "") + (completed.stderr or "")


def run_pytest_stage(
    targets: Sequence[str],
    *,
    runner: Optional[Runner] = None,
    retries: int = 1,
) -> Dict[str, Any]:
    """Runs pytest on ``targets``, retrying only known transient failures.

    When a run fails with a transient signature (Windows file lock around
    atomic temp replacement), the failed node ids are extracted from pytest's
    summary and only those nodes are rerun.  Permanent failures return
    immediately with diagnoses attached.
    """
    execute = runner or _default_pytest_runner
    initial_targets = [str(target) for target in targets]
    current_targets = list(initial_targets)
    attempts: List[Dict[str, Any]] = []
    status = "failed"
    diagnoses: List[Dict[str, Any]] = []
    output_tail = ""
    summary = parse_pytest_summary("")
    for attempt_index in range(max(0, int(retries)) + 1):
        started = time_module.perf_counter()
        code, output = execute(current_targets)
        duration = round(time_module.perf_counter() - started, 2)
        diagnoses = diagnose_failure(output)
        transient = any(item.get("transient") for item in diagnoses)
        summary = parse_pytest_summary(output)
        tail = "\n".join(str(output or "").splitlines()[-40:])
        attempt = {
            "attempt": attempt_index + 1,
            "targets": list(current_targets),
            "exit_code": int(code),
            "duration_s": duration,
            "transient": transient,
            "diagnosis_codes": [item["code"] for item in diagnoses],
            "summary": summary,
            "output_tail": tail,
        }
        attempts.append(attempt)
        output_tail = tail
        if int(code) == 0:
            status = "passed"
            diagnoses = []
            break
        if not transient or attempt_index >= max(0, int(retries)):
            break
        failed_nodes = _failed_node_ids(output)
        if failed_nodes:
            current_targets = failed_nodes
    return {
        "stage": "pytest",
        "initial_targets": initial_targets,
        "status": status,
        "attempts": attempts,
        "diagnoses": diagnoses,
        "summary": summary,
        "output_tail": output_tail,
    }


# ---------------------------------------------------------------------------
# Audit aggregation, reporting and history
# ---------------------------------------------------------------------------


def _git_commit(root: Optional[Path] = None) -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root or _repo_root()),
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return ""
    if completed.returncode != 0:
        return ""
    return completed.stdout.strip()


def run_audit(
    tier: str = "quick",
    *,
    targets: Optional[Sequence[str]] = None,
    runner: Optional[Runner] = None,
    retries: int = 1,
    root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Runs built-in checks plus the requested pytest tier and aggregates results."""
    tier_name = str(tier)
    selected_targets = [str(target) for target in (targets or [])]
    if not selected_targets:
        if tier_name == "standard":
            selected_targets = [
                "tests/test_t61_plan_export_replay_video.py",
                "tests/test_t62_industrial_planning_iterations.py",
            ]
        elif tier_name == "full":
            selected_targets = ["tests"]
    checks = run_builtin_checks()
    pytest_stage = None
    if selected_targets:
        pytest_stage = run_pytest_stage(
            selected_targets, runner=runner, retries=retries
        )
    failed_checks = [check["id"] for check in checks if not check["passed"]]
    pytest_failed = bool(pytest_stage and pytest_stage["status"] != "passed")
    diagnoses: List[Dict[str, Any]] = []
    if pytest_stage:
        diagnoses.extend(pytest_stage.get("diagnoses") or [])
    for check in checks:
        if not check["passed"]:
            diagnoses.extend(diagnose_failure(check.get("error") or check["id"]))
    status = "failed" if (failed_checks or pytest_failed) else "passed"
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "kind": AUDIT_KIND,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "commit": _git_commit(root),
        "tier": tier_name,
        "targets": selected_targets,
        "status": status,
        "checks": checks,
        "pytest": pytest_stage,
        "failed_checks": failed_checks,
        "diagnoses": diagnoses,
    }


def _audit_markdown(audit: Mapping[str, Any]) -> str:
    lines = [
        "# InspectStudio 自动化自检报告",
        "",
        f"- 时间（UTC）：{audit.get('generated_at', '')}",
        f"- 提交：`{audit.get('commit', '') or '—'}`",
        f"- 档位：`{audit.get('tier', '')}`",
        f"- 结论：**{audit.get('status', '')}**",
        "",
        "## 内置契约探针",
        "",
        "| 探针 | 内容 | 结果 | 耗时(ms) | 详情 |",
        "|---|---|---|---|---|",
    ]
    for check in audit.get("checks") or []:
        detail = check.get("detail") if check.get("passed") else check.get("error")
        lines.append(
            f"| `{check.get('id')}` | {check.get('title')} | "
            f"{'通过' if check.get('passed') else '失败'} | "
            f"{check.get('duration_ms')} | {str(detail).replace('|', '/')} |"
        )
    pytest_stage = audit.get("pytest")
    lines.extend(["", "## Pytest 阶段", ""])
    if not pytest_stage:
        lines.append("未运行 pytest（quick 档位或未指定 targets）。")
    else:
        lines.append(
            f"- 目标：`{' '.join(pytest_stage.get('initial_targets') or [])}`"
        )
        lines.append(
            f"- 状态：**{pytest_stage.get('status')}**；"
            f"单次统计：{pytest_stage.get('summary')}"
        )
        for attempt in pytest_stage.get("attempts") or []:
            lines.append(
                f"- 第 {attempt.get('attempt')} 次：exit={attempt.get('exit_code')}，"
                f"耗时 {attempt.get('duration_s')} s，瞬时故障="
                f"{attempt.get('transient')}，诊断={attempt.get('diagnosis_codes')}"
            )
        if pytest_stage.get("output_tail"):
            lines.extend(["", "```text", pytest_stage["output_tail"], "```"])
    lines.extend(["", "## 自动诊断与建议", ""])
    if not audit.get("diagnoses"):
        lines.append("无失败诊断。")
    else:
        seen = set()
        for item in audit.get("diagnoses") or []:
            code = item.get("code")
            if code in seen:
                continue
            seen.add(code)
            lines.append(
                f"- **{code}**（瞬时：{item.get('transient')}）：{item.get('summary')}"
            )
            for suggestion in item.get("suggestions") or []:
                lines.append(f"  - {suggestion}")
    lines.extend(
        [
            "",
            "## 迭代闭环",
            "",
            "1. 复现失败并归类（本报告诊断码）。",
            "2. 最小修复生产代码，同时补回归测试（先失败后通过）。",
            "3. 运行本自检 standard 档，再运行全量 pytest（full 档）。",
            "4. 更新测试报告、决策记录与记忆，提交并推送远端。",
            "",
        ]
    )
    return "\n".join(lines)


def write_audit_report(
    audit: Mapping[str, Any], out_dir: str | Path
) -> Tuple[Path, Path]:
    """Writes ``audit.json`` and ``audit.md`` and returns both paths."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "audit.json"
    md_path = directory / "audit.md"
    json_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(_audit_markdown(audit), encoding="utf-8")
    return json_path, md_path


def append_audit_history(
    audit: Mapping[str, Any], path: Optional[str | Path] = None
) -> Path:
    """Appends a compact audit summary line for cross-iteration tracking."""
    history = (
        Path(path)
        if path is not None
        else _repo_root() / "results" / "self_audit" / "history.jsonl"
    )
    history.parent.mkdir(parents=True, exist_ok=True)
    pytest_stage = audit.get("pytest") or {}
    entry = {
        "generated_at": audit.get("generated_at"),
        "commit": audit.get("commit"),
        "tier": audit.get("tier"),
        "status": audit.get("status"),
        "failed_checks": list(audit.get("failed_checks") or []),
        "diagnosis_codes": sorted(
            {
                str(item.get("code"))
                for item in (audit.get("diagnoses") or [])
                if isinstance(item, Mapping)
            }
        ),
        "pytest_status": pytest_stage.get("status") if pytest_stage else "",
        "pytest_summary": pytest_stage.get("summary") if pytest_stage else {},
        "retries": max(0, len(pytest_stage.get("attempts") or []) - 1)
        if pytest_stage
        else 0,
    }
    with history.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
    return history


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m inspect_studio.self_audit",
        description=(
            "Run InspectStudio built-in contract probes and a pytest tier, "
            "retry known transient failures, diagnose failures and optionally "
            "write Markdown/JSON reports and a history entry."
        ),
    )
    parser.add_argument(
        "--tier",
        choices=("quick", "standard", "full"),
        default="standard",
        help="quick = built-in probes only; standard = probes + t61/t62; full = probes + all tests",
    )
    parser.add_argument(
        "--targets",
        nargs="*",
        default=None,
        help="explicit pytest targets overriding --tier's selection",
    )
    parser.add_argument("--retries", type=int, default=1, help="transient retry count")
    parser.add_argument("--out", default=None, help="directory for audit.json/audit.md")
    parser.add_argument(
        "--history",
        nargs="?",
        const="",
        default=None,
        help="append a summary line to history.jsonl (optional path)",
    )
    args = parser.parse_args(argv)
    audit = run_audit(
        args.tier,
        targets=args.targets or None,
        retries=max(0, int(args.retries)),
    )
    written: Dict[str, str] = {}
    if args.out:
        json_path, md_path = write_audit_report(audit, args.out)
        written = {"json": str(json_path), "markdown": str(md_path)}
    if args.history is not None:
        history_path = append_audit_history(
            audit, args.history or None
        )
        written["history"] = str(history_path)
    if written:
        audit = dict(audit)
        audit["report_paths"] = written
    # ASCII-escaped JSON keeps redirected stdout valid on every Windows code page.
    print(json.dumps(audit, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if audit.get("status") == "passed" else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
