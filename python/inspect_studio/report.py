# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Result export: deterministic JSON artefacts plus a human-readable summary.

Contract sources
----------------
* ``docs/design/01`` §9.10: JSON first, CSV secondary; the report must carry
  ``backend``, ``fidelity``, ``schema_version``, the uncovered point id list and
  the visibility-rejection statistics.
* ``docs/design/01`` §7 T05: "结果导出" and the reproducibility acceptance item.
* ``docs/design/02`` §2.3: the CLI's machine-readable output is JSON.

Reproducibility rule (hard)
---------------------------
Same configuration in, byte-identical JSON out. Concretely, no artefact written
by this module contains a wall-clock timestamp, a host name, an absolute path, a
process id, or a random value. Configuration provenance is recorded as *file
names plus SHA-256 digests*, never as directories, so moving the repository does
not change a single exported byte.

The one genuinely non-deterministic quantity in a run is the planner wall-clock
attribution (``Planner.last_timing()``). It is therefore written to its own
``timing.json``, explicitly flagged ``"deterministic": false``, and kept out of
``report.json``. That keeps the reproducibility guarantee meaningful instead of
quietly degrading it: everything that can be byte-identical is, and the one
diagnostic that cannot be says so in the file itself.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from inspect_studio.fingerprint import fingerprint_from_run

__all__ = [
    "ARTIFACT_COVERAGE",
    "ARTIFACT_REPORT",
    "ARTIFACT_SUMMARY",
    "ARTIFACT_MOTION_TIMING",
    "ARTIFACT_TIMING",
    "ARTIFACT_TRAJECTORY",
    "ARTIFACT_UNCOVERED",
    "REPORT_SCHEMA",
    "SCHEMA_VERSION",
    "artifact_paths",
    "build_report",
    "coverage_section",
    "dumps",
    "render_markdown",
    "write_artifacts",
]

SCHEMA_VERSION = "0.1"
REPORT_SCHEMA = "inspect_studio.t05.report/1"

ARTIFACT_REPORT = "report.json"
ARTIFACT_TRAJECTORY = "trajectory.json"
ARTIFACT_COVERAGE = "coverage.json"
ARTIFACT_UNCOVERED = "uncovered_points.json"
ARTIFACT_TIMING = "timing.json"
ARTIFACT_MOTION_TIMING = "motion_timing.json"
ARTIFACT_SUMMARY = "summary.md"

#: Schema of the appended coverage keys (design §10.4). Kept equal to
#: ``HeatmapDataset``'s own version so the appended fields and the heat-map
#: artefact can never claim different generations of the same contract.
MEASURABILITY_CLASSIFICATION_SCHEMA = "1.0"
HEATMAP_SCHEMA_VERSION = "1.0"

#: Artefacts whose bytes are guaranteed stable for identical inputs.
DETERMINISTIC_ARTIFACTS: Tuple[str, ...] = (
    ARTIFACT_REPORT,
    ARTIFACT_TRAJECTORY,
    ARTIFACT_COVERAGE,
    ARTIFACT_UNCOVERED,
    ARTIFACT_SUMMARY,
    ARTIFACT_MOTION_TIMING,
)
#: The report's own list must stay byte-identical on the default off path, so
#: the optional artefact is filtered out of that list until it is produced.
OPTIONAL_DETERMINISTIC_ARTIFACTS: Tuple[str, ...] = (ARTIFACT_MOTION_TIMING,)


def dumps(payload: Any) -> str:
    """Serialises ``payload`` canonically: sorted keys, 2-space indent, UTF-8.

    Sorting keys and fixing the indentation is what makes two runs comparable
    with ``cmp``/SHA-256 rather than a semantic diff.

    Args:
        payload: Any JSON-serialisable value.

    Returns:
        The JSON text, terminated by a single newline.
    """
    return (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )


def _digest(payload: Any) -> str:
    """SHA-256 of the canonical serialisation of ``payload``."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Run outcome
# ---------------------------------------------------------------------------
@dataclass
class PlanningOutcome:
    """Everything one CLI run produced.

    Holds the kernel result objects next to the provenance needed to interpret
    them, so :func:`build_report` is a pure transformation with no hidden state.

    Attributes:
        config: The loaded configuration.
        scenario: The assembled scenario.
        backend: Name of the compute backend actually used (``cpu``).
        visibility: ``VisibilityFilterReport`` from the hard pruning stage.
        visible_indices: Candidate indices that survived pruning, ascending.
        trajectory: ``Trajectory`` from the planner.
        coverage: ``CoverageReport`` the planner consumed.
        timing: ``Planner.last_timing()`` dictionary.
        cuda_verification: ``--verify-cuda`` probe result, or ``None``.
        visualization: Visualization status block, or ``None``.
        backend_probe_skipped: Human-readable reason when ``--verify-cuda`` was
            skipped, so the skip is recorded in the artefacts too.
    """

    config: Any
    scenario: Any
    backend: str
    visibility: Any
    visible_indices: List[int]
    trajectory: Any
    coverage: Any
    timing: Dict[str, Any]
    cuda_verification: Optional[Dict[str, Any]] = None
    visualization: Optional[Dict[str, Any]] = None
    backend_probe_skipped: Optional[str] = None
    #: T14 independent time-law payload; None means the default off path.
    motion_timing: Optional[Dict[str, Any]] = None
    #: FEAT-002 immutable scanner/run snapshot and native evidence.
    input_fingerprint: Any = None
    scanner_contract: Optional[Dict[str, Any]] = None
    native_measurability: Optional[Dict[str, Any]] = None
    simulation_verdict: Optional[str] = None
    calibration_verified: bool = False
    current_fingerprint: Any = None
    simulation_context: Any = None
    plan_state: str = "PLAN_READY"


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------
def _scene_summary(scenario: Any) -> Dict[str, Any]:
    """Summarises the scene without dumping geometry into the report."""
    dataset = scenario.dataset
    workpiece = dataset.get("workpiece", {})
    obstacles = dataset.get("obstacles", [])
    markers = dataset.get("markers", {})
    targets = dataset.get("targets", [])
    point_count = sum(len(target.get("point_ids", [])) for target in targets)
    triangle_count = len(workpiece.get("triangles", []))
    triangle_count += sum(len(item.get("triangles", [])) for item in obstacles)
    return {
        "workpiece": {
            "id": workpiece.get("id", ""),
            "vertex_count": len(workpiece.get("vertices", [])),
            "triangle_count": len(workpiece.get("triangles", [])),
        },
        "obstacles": {
            "count": len(obstacles),
            "ids": [item.get("id", "") for item in obstacles],
            "triangle_count": sum(
                len(item.get("triangles", [])) for item in obstacles
            ),
        },
        "total_triangle_count": triangle_count,
        "ball_cage": {
            "marker_count": len(markers.get("positions", [])),
            "diameter_mm": markers.get("diameter_mm"),
            "layout": markers.get("layout"),
            "radius_mm": markers.get("radius_mm"),
        },
        "targets": {
            "count": len(targets),
            "ids": [target.get("id", "") for target in targets],
            "point_count": point_count,
            "sampling_area_mm2": targets[0].get("sampling_area_mm2") if targets else None,
            "configured_sampling_density_per_mm2": (
                targets[0].get("configured_sampling_density_per_mm2")
                if targets else None
            ),
            "effective_sampling_density_per_mm2": (
                targets[0].get("sampling_density_per_mm2") if targets else None
            ),
            "sampling_density_source": (
                targets[0].get("sampling_density_source") if targets else None
            ),
        },
    }


def _visibility_summary(outcome: PlanningOutcome) -> Dict[str, Any]:
    """Normalises the pruning report into a stable, sorted dictionary."""
    report = outcome.visibility
    payload = json.loads(report.to_json())
    rejected = sorted(int(index) for index in report.rejected_indices)
    reasons = list(report.rejected_reasons)
    reason_counts: Dict[str, int] = {}
    for reason in reasons:
        if reason:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    return {
        "candidate_count": len(reasons),
        "visible_count": len(outcome.visible_indices),
        "rejected_count": len(rejected),
        "reason_counts": dict(sorted(reason_counts.items())),
        "rejected_indices": rejected,
        "visible_indices": list(outcome.visible_indices),
        "effective_thresholds": payload.get("effective_thresholds", {}),
        "warnings": list(payload.get("warnings", [])),
        "dispatch": payload.get("dispatch", {}),
    }


def _coverage_threshold(scenario: Any) -> float:
    """Returns the coverage acceptance threshold this run was judged against.

    The threshold belongs to the detection target's tolerance block
    (``scenario.py``), not to ``LoadedConfig``: a primary target carries its own
    ``coverage_threshold`` and the dataset mirror keeps the same number. Reading
    it from the mirror first keeps the report and the artefact consistent even
    for a legacy dataset written before tolerances were configurable.

    Args:
        scenario: The scenario the plan was built from.

    Returns:
        The threshold in ``(0, 1]``; ``1.0`` when nothing declares one, which is
        the strictest value and therefore never lets a weak plan through.
    """
    dataset = getattr(scenario, "dataset", None) or {}
    for target in dataset.get("targets", []) or []:
        value = target.get("coverage_threshold")
        if value is not None:
            threshold = float(value)
            if math.isfinite(threshold) and 0.0 < threshold <= 1.0:
                return threshold
    for target in getattr(scenario, "targets", []) or []:
        tolerance = getattr(target, "tolerance", None)
        value = getattr(tolerance, "coverage_threshold", None)
        if value is not None:
            threshold = float(value)
            if math.isfinite(threshold) and 0.0 < threshold <= 1.0:
                return threshold
    return 1.0


def _plan_gate_section(
    outcome: PlanningOutcome,
    fingerprint: Any = None,
    simulation: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Plan version, input fingerprint, capability status and the export gate.

    Design §10.4. Everything here is derived from what this run actually
    produced: the gate is evaluated, not assumed, and a run that cannot prove
    its evidence reports ``allowed: false`` with the reason. The report itself
    is always written - it is the diagnostic artefact that explains why an
    export was refused.
    """
    import inspect_core as core

    from inspect_studio.fingerprint import fingerprint_from_run, plan_version_for

    if fingerprint is None:
        fingerprint = getattr(outcome, "input_fingerprint", None)
    if fingerprint is None:
        fingerprint = fingerprint_from_run(
            outcome.scenario, outcome.config,
            scanner_capability_digest=getattr(outcome, "scanner_capability_digest", None),
        )
    contract = getattr(outcome, "scanner_contract", None) or {}
    collision = _collision_summary(outcome.trajectory)
    coverage = json.loads(outcome.coverage.to_json())

    gate = core.ExportGateInput()
    gate.current_fingerprint = (
        getattr(outcome, "current_fingerprint", None) or fingerprint
    )
    gate.result_fingerprint = fingerprint
    gate.plan_state = str(getattr(outcome, "plan_state", "PLAN_READY"))
    if gate.plan_state == "PLAN_READY" and not bool(outcome.trajectory.valid):
        gate.plan_state = "NO_PLAN"
    gate.plan_version = plan_version_for(fingerprint)
    # The gate sees the simulation's *real* verdict: "not_run" when no timeline
    # could be built, otherwise whatever the simulation gate concluded - which
    # for a sampled collision proof is at best "passed_approximate".
    gate.simulation_verdict = str(
        (simulation or {}).get("status")
        or getattr(outcome, "simulation_verdict", "not_run")
    )
    gate.global_coverage = float(coverage.get("global_coverage", 0.0))
    gate.coverage_threshold = _coverage_threshold(outcome.scenario)
    gate.collision_proof_status = str(collision.get("proof_status", "unknown"))
    gate.strict_swept_ccd = bool(collision.get("strict_ccd", False))
    gate.unmodeled_entities = list(collision.get("unmodeled_entities", []))
    gate.scanner_capability_status = str(
        contract.get("status") or getattr(outcome, "scanner_capability_status", "legacy_compatibility")
    )
    gate.scanner_production_ready = bool(
        contract.get("production_ready", getattr(outcome, "scanner_production_ready", False))
    )
    gate.backend_parity = str(
        (getattr(outcome, "native_measurability", None) or {}).get("backend", {}).get("parity")
        or getattr(outcome, "backend_parity", "not_evaluated")
    )
    gate.backend_parity_required = True
    gate.calibration_verified = bool(
        getattr(outcome, "calibration_verified", False)
        or contract.get("calibration_status") == "calibrated"
    )
    decision = core.evaluate_export_gate(gate)

    return {
        "plan_version": gate.plan_version,
        "plan_state": gate.plan_state,
        "input_fingerprint": json.loads(fingerprint.to_json()),
        "scanner_capability": {
            "id": str(contract.get("id") or getattr(outcome, "scanner_capability_id", "")) or None,
            "digest": fingerprint.scanner_capability_digest or None,
            "status": gate.scanner_capability_status,
            "calibration_status": contract.get("calibration_status", "unverified"),
            "production_ready": gate.scanner_production_ready,
            "source": contract.get("source", "legacy_sensors"),
            "compatibility_mode": bool(contract.get("compat_mode", not fingerprint.scanner_capability_digest)),
        },
        "planner": {
            "version": fingerprint.planner_version,
            "backend_semantic_version": fingerprint.backend_semantic_version,
            "seed": fingerprint.seed,
            "effective_candidate_count": len(outcome.visible_indices),
        },
        "export_gate": json.loads(decision.to_json()),
    }


def _collision_summary(trajectory: Any) -> Dict[str, Any]:
    """Summarises sampled collision feasibility and proof limits per segment."""
    segments = list(trajectory.segments)
    blocked = [
        index for index, segment in enumerate(segments)
        if not segment.collision_free
    ]
    proof_status = str(getattr(trajectory, "collision_proof_status", "partial"))
    unmodeled_entities = list(
        getattr(trajectory, "collision_unmodeled_entities", [])
    )
    strict_ccd = False
    return {
        "segment_count": len(segments),
        # Backward-compatible sampled result: this is not a continuous proof.
        "collision_free": not blocked,
        "sampled_collision_free": not blocked,
        "blocked_segment_indices": blocked,
        "rrt_fallback_segment_indices": [
            index for index, segment in enumerate(segments)
            if segment.requires_rrt_fallback
        ],
        "proof_status": proof_status,
        "proof_complete": (
            proof_status == "complete" and not unmodeled_entities and strict_ccd
        ),
        "collision_sources": list(getattr(trajectory, "collision_sources", [])),
        "checked_scope": list(getattr(trajectory, "collision_scope", [])),
        "unmodeled_entities": unmodeled_entities,
        "strict_ccd": strict_ccd,
    }


def coverage_section(outcome: PlanningOutcome) -> Dict[str, Any]:
    """Returns the exported coverage payload: kernel fields plus §10.4 additions.

    ``CoverageReport.to_json()`` stays the authority for ``global_coverage``,
    ``per_point_best_quality`` and the rest of the frozen field set. The unified
    measurability chain's additions are appended here, in one place, so
    ``report["coverage"]`` and ``coverage.json`` are the same bytes and no
    consumer can see a different coverage schema depending on which artefact it
    reads.

    The native chain is now the planner authority for Scanner-capable runs;
    legacy ``sensors.json`` remains an explicit compatibility path. Formal
    target tolerances and sampling provenance are carried alongside the native
    verdict so they cannot be mistaken for a second Python geometry rule set.

    Args:
        outcome: The completed run.

    Returns:
        A JSON-serialisable dict: verbatim kernel coverage plus four keys.
    """
    payload = json.loads(outcome.coverage.to_json())
    native = getattr(outcome, "native_measurability", None)
    if native is None:
        payload.update({
            "classification": {
                "available": False,
                "schema_version": MEASURABILITY_CLASSIFICATION_SCHEMA,
                "class_counts": {},
                "reason_counts": {},
                "reason": "legacy compatibility mode did not run the native "
                          "Scanner measurability chain",
            },
            "reason_mask_u64": {
                "available": False,
                "schema_version": MEASURABILITY_CLASSIFICATION_SCHEMA,
                "reason": "no native MeasurabilityVerdict was produced for this run",
            },
            "threshold_evidence": {
                "available": False,
                "schema_version": MEASURABILITY_CLASSIFICATION_SCHEMA,
                "reason": "no native MeasurabilityVerdict was produced for this run",
            },
            "heatmap_schema_version": HEATMAP_SCHEMA_VERSION,
        })
        return payload

    heatmap = dict(native["heatmap"])
    payload.update({
        "classification": {
            "available": True,
            "schema_version": MEASURABILITY_CLASSIFICATION_SCHEMA,
            "class_counts": dict(native["classification_counts"]),
            "reason_counts": dict(native["reason_counts"]),
        },
        "reason_mask_u64": {
            "available": True,
            "schema_version": MEASURABILITY_CLASSIFICATION_SCHEMA,
            "values": list(heatmap.get("reason_mask_u64", [])),
            "primary_reason": list(heatmap.get("primary_reason", [])),
        },
        "threshold_evidence": {
            "available": True,
            "schema_version": MEASURABILITY_CLASSIFICATION_SCHEMA,
            "effective_thresholds": dict(native["effective_thresholds"]),
            "verdicts": list(native["verdicts"]),
        },
        "heatmap_schema_version": HEATMAP_SCHEMA_VERSION,
        "heatmap": heatmap,
        "measurability_backend": dict(native["backend"]),
        "target_tolerances": list(native.get("target_tolerances") or []),
        "sampling_provenance": dict(native.get("sampling_provenance") or {}),
        "authority": str(native.get("authority") or "native_measurability"),
    })
    return payload


def _simulation_section(outcome: PlanningOutcome, fingerprint: Any) -> Dict[str, Any]:
    """Simulation timeline verdict (design §8.4).

    The section is always present, and its ``status`` is whatever the gate
    actually concluded. A run without a time law produces a *normalized*
    timeline (``time_basis = "normalized"``) rather than a fabricated duration,
    and a sampled collision proof can only reach ``passed_approximate``.

    Args:
        outcome: The completed run.
        fingerprint: The kernel fingerprint of the run.

    Returns:
        A JSON-serialisable dict; on a build error it reports the failure
        instead of pretending the simulation ran.
    """
    from inspect_studio.simulation import simulate

    try:
        payload = simulate(
            outcome,
            fingerprint=fingerprint,
            coverage_threshold=_coverage_threshold(outcome.scenario),
        )
    except Exception as exc:  # noqa: BLE001 - the report must survive this
        # A missing timeline is itself a gate result: report it, do not crash the
        # export that explains it.
        return {
            "status": "not_run",
            "code": "SIMULATION_FAILED",
            "error": f"{type(exc).__name__}: {exc}",
            "timeline_digest": "",
            "frame_count": 0,
            "note": "no simulation timeline could be built for this run",
        }
    return payload


def _flag_interpolated_coverage(
    simulation: Dict[str, Any], coverage: Any
) -> None:
    """Explains a replay coverage figure that exceeds the planner's proven bound.

    The simulation samples the trajectory at fixed time steps and evaluates
    measurability at *every* sample, so an interpolated pose between two stations
    can score a sample that neither station reaches. Measured on
    ``configs/demo_part.stl``: the replay reported 0.818182 against 0.772727
    proven at the stations, one sample being measurable only mid-segment.

    The gate is not affected -- ``ExportGateInput.global_coverage`` comes from the
    coverage report, the proven lower bound -- but a report must not print two
    coverage numbers without saying why they differ. This warning is that
    sentence.  Aligning the two numbers means scoring station frames only inside
    ``Simulation.cpp``; that needs a kernel rebuild and is recorded in
    ``docs/decisions/OPEN-DECISIONS.md`` (2026-12-07「仿真覆盖率口径」).

    Args:
        simulation: The report's ``simulation`` section; mutated in place.
        coverage: The planner's :class:`inspect_core.CoverageReport`.
    """
    replay = simulation.get("coverage")
    if isinstance(replay, bool) or not isinstance(replay, (int, float)):
        return
    proven = float(getattr(coverage, "global_coverage", 0.0) or 0.0)
    if float(replay) <= proven + 1e-9:
        return
    simulation.setdefault("warnings", []).append(
        "simulation_coverage_uses_interpolated_poses: replay="
        f"{float(replay):.6f} proven_at_stations={proven:.6f}; the replay scores "
        "measurability at every timeline sample, including poses interpolated "
        "between stations, so its coverage is an upper bound. Acceptance uses "
        "the proven value (export_gate.global_coverage)"
    )


def build_report(
    outcome: PlanningOutcome,
    *,
    simulation: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Builds the deterministic report dictionary for one run.

    ``simulation`` lets the CLI hand over the timeline verdict it already
    computed for the same outcome instead of sampling and validating the very
    same timeline a second time.  The section is copied shallowly (with its own
    warnings list) so later edits to the report never leak back into the
    payload that was exported before the report was built.

    The ``trajectory`` and ``coverage`` sections are the *verbatim* payloads of
    ``Trajectory.to_json()`` and ``CoverageReport.to_json()``: field names are
    never renamed, so a consumer that already parses those objects needs no
    second schema. Everything this module adds lives outside those two sections.

    The per-point arrays (``per_point_covered`` / ``per_point_best_quality``)
    have exactly one home: ``coverage``. The coverage heat-map reads them from
    there, so there is no second copy to drift out of sync.

    Args:
        outcome: The completed run.

    Returns:
        A JSON-serialisable report dictionary.
    """
    scenario = outcome.scenario
    config = outcome.config
    trajectory_json = json.loads(outcome.trajectory.to_json())
    coverage_json = json.loads(outcome.coverage.to_json())
    uncovered_ids = list(outcome.coverage.uncovered_point_ids)
    point_count = sum(
        len(target.get("point_ids", []))
        for target in scenario.dataset.get("targets", [])
    )

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "report_schema": REPORT_SCHEMA,
        "status": "ok" if bool(outcome.trajectory.valid) else "infeasible",
        "tool": {
            "name": "inspect-studio",
            "version": _package_version(),
            "core_build_info": _core_build_info(),
        },
        "backend": outcome.backend,
        "seed": config.seed(),
        "fidelity": {
            "level": config.fidelity_level,
            "profile": dict(scenario.profile_payload),
        },
        "config": config.to_dict(),
        "value_sources": dict(sorted(scenario.value_sources.items())),
        "sensor": {
            "type": scenario.sensor_type,
            "source": scenario.sensor_source,
            "sweep_phases_used": list(outcome.coverage.sweep_phases_used),
        },
        "scene": _scene_summary(scenario),
        "candidates": {
            "count": len(scenario.candidate_poses),
            "configured_count": config.candidate_pose_count(),
            "effective_count": len(scenario.candidate_poses),
            "joint_space_lattice": config.candidate_pose_count(),
            "lattice_digest": _digest(scenario.candidate_joint_angles),
            "source": (
                "urdf_chain_with_target_oriented_candidates"
                if (
                    (getattr(scenario, "dataset", {}) or {})
                    .get("candidate_generation", {})
                    .get("urdf_path")
                )
                else (
                    "seeded_joint_space_sampling"
                    if config.candidate_pose_count() is not None
                    else "reference_lattice_forward_kinematics"
                )
            ),
        },
        "visibility": _visibility_summary(outcome),
        "planning": {
            "configured_max_planning_time_s": config.max_planning_time_s(),
            "effective_max_planning_time_s": config.max_planning_time_s(),
            "deadline_enabled": config.max_planning_time_s() is not None,
        },
        "coverage": coverage_json,
        "uncovered_points": {
            "uncovered_point_ids": uncovered_ids,
            "uncovered_count": len(uncovered_ids),
            "total_point_count": point_count,
        },
        "trajectory": trajectory_json,
        "collision": _collision_summary(outcome.trajectory),
        "warnings": list(outcome.trajectory.warnings),
        "reproducibility": {
            "deterministic_artifacts": [
                name for name in DETERMINISTIC_ARTIFACTS
                if name not in OPTIONAL_DETERMINISTIC_ARTIFACTS
            ],
            "non_deterministic_artifacts": [ARTIFACT_TIMING],
            "note": "identical configuration + seed produce byte-identical "
            "artefacts; timing.json is a wall-clock diagnostic and is excluded",
        },
    }
    if outcome.cuda_verification is not None:
        report["cuda_verification"] = dict(outcome.cuda_verification)
    if outcome.backend_probe_skipped is not None:
        report["cuda_verification_skipped"] = outcome.backend_probe_skipped
    if outcome.visualization is not None:
        report["visualization"] = dict(outcome.visualization)
    # One immutable fingerprint is produced by the CLI orchestration and reused
    # by simulation, the export gate, and this report.  The fallback keeps
    # direct report callers backward compatible.
    fingerprint = getattr(outcome, "input_fingerprint", None)
    if fingerprint is None:
        fingerprint = fingerprint_from_run(
            outcome.scenario, outcome.config,
            scanner_capability_digest=getattr(outcome, "scanner_capability_digest", None),
        )
    if simulation is None:
        report["simulation"] = _simulation_section(outcome, fingerprint)
    else:
        section = dict(simulation)
        if isinstance(section.get("warnings"), list):
            section["warnings"] = list(section["warnings"])
        report["simulation"] = section
    _flag_interpolated_coverage(report["simulation"], outcome.coverage)
    # Design §10.4: plan version, input fingerprint, capability status and the
    # export gate. Appended after the frozen sections so no existing consumer
    # sees a changed field.
    report.update(_plan_gate_section(outcome, fingerprint, report["simulation"]))
    report["coverage"] = coverage_section(outcome)
    gate = report["export_gate"]
    simulation_status = str(report["simulation"].get("status", "not_run"))
    if report.get("plan_state") == "STALE":
        report["status"] = "stale"
    elif report["status"] == "infeasible":
        pass
    elif simulation_status in {"failed", "not_run"}:
        report["status"] = "simulation_failed"
    elif not bool(gate.get("allowed")):
        # A diagnostic run may still exit zero, but it must not claim an
        # exportable/production result through status=ok.
        report["status"] = "blocked"
    else:
        report["status"] = "ok"
    native = getattr(outcome, "native_measurability", None)
    if native is not None:
        report["measurability"] = {
            "backend": dict(native["backend"]),
            "heatmap_digest": native["heatmap_digest"],
            "target_spec_digest": native["target_spec_digest"],
            "sampling_digest": native["sampling_digest"],
        }
    if outcome.motion_timing is not None:
        report["motion_timing"] = dict(outcome.motion_timing)
        report["reproducibility"]["deterministic_artifacts"] = list(DETERMINISTIC_ARTIFACTS)
        if outcome.motion_timing.get("status") == "skipped":
            report["warnings"].append(
                "motion_timing_skipped: " + str(outcome.motion_timing.get("skip_reason") or "unknown")
            )
        if outcome.motion_timing.get("source") == "simulation_assumption":
            report["warnings"].append(
                "motion_timing: motion limits come from simulation_assumptions, "
                "not from measured robot parameters"
            )
    return report


def _package_version() -> str:
    """Returns ``inspect_studio.__version__`` without a circular import."""
    try:
        from . import __version__

        return str(__version__)
    except Exception:  # pragma: no cover - defensive
        return "0.0.0"


def _core_build_info() -> str:
    """Returns ``inspect_core.build_info()`` or an explicit marker."""
    try:
        import inspect_core as core

        return str(core.build_info())
    except Exception as exc:  # pragma: no cover - extension unavailable
        return f"inspect_core unavailable: {type(exc).__name__}"


# ---------------------------------------------------------------------------
# Markdown summary
# ---------------------------------------------------------------------------
def _format_float(value: Any, digits: int = 3) -> str:
    """Formats a number for the summary; placeholders pass through as text."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "n/a" if value is None else str(value)
    return f"{float(value):.{digits}f}"


def _table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> List[str]:
    """Renders a GitHub-flavoured markdown table."""
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def _value_source_heading(value_sources: Mapping[str, Any]) -> List[str]:
    """One line saying what the provenance list below actually is.

    The list used to hold two rows and sit under "未回填占位字段：N 个（数值由
    ``simulation_assumptions`` 块提供）". It is now a full ledger that also
    contains values which came from the config files, so that sentence would
    describe the wrong thing. The counts are computed from the rows rather than
    asserted, and the two producers are reported separately because they answer
    two different questions.
    """
    cpp = python = 0
    for row in value_sources.values():
        if not isinstance(row, Mapping):
            continue
        if row.get("origin") == "cpp":
            cpp += 1
        elif row.get("origin") == "python":
            python += 1
    return [
        f"- 配置溯源：内核解析 {cpp} 条（`解析端 cpp`）、"
        f"场景假设 {python} 条（`解析端 python`）；两份账分列，不可相加"
    ]


def _value_source_lines(value_sources: Mapping[str, Any]) -> List[str]:
    """Renders the provenance section of the summary.

    Split out of :func:`render_markdown` so it can be asserted directly. The
    whole point of this section is to say *where* a value came from, and a
    renderer that silently drops a field of the provenance row is
    indistinguishable from one that never had it -- the summary would just say
    less, and nothing would fail. Keeping it a pure function gives the one place
    that formats these rows a test of its own.

    Args:
        value_sources: ``{key: {"source": ..., "origin": ..., ...}}`` as built by
            :func:`inspect_studio.report.build_report`.

    Returns:
        One markdown bullet per provenance row, sorted by key.
    """
    lines: List[str] = []
    for source_field, row in sorted(value_sources.items()):
        if isinstance(row, Mapping):
            source = row.get("source", "")
            origin = row.get("origin")
        else:
            # Rows written before the origin tag existed, or by a caller that
            # only knows the source. Rendered as before rather than guessed.
            source, origin = row, None
        suffix = "" if origin is None else f"（解析端 {origin}）"
        lines.append(f"  - `{source_field}` 取自 `{source}`{suffix}")
    return lines


def render_markdown(report: Mapping[str, Any]) -> str:
    """Renders the human-readable summary.

    Deterministic by construction: every value comes from :func:`build_report`
    and no clock, host or path information is introduced.

    Args:
        report: The dictionary returned by :func:`build_report`.

    Returns:
        Markdown text terminated by a single newline.
    """
    trajectory = report["trajectory"]
    coverage = report["coverage"]
    visibility = report["visibility"]
    scene = report["scene"]
    config = report["config"]
    collision = report["collision"]
    status = report["status"]

    lines: List[str] = []
    lines.append("# InspectStudio 规划报告")
    lines.append("")
    lines.append(
        f"- 状态：**{status}**"
        + ("" if status == "ok" else "（未满足验收条件，详见警告与碰撞段）")
    )
    lines.append(f"- backend：`{report['backend']}` ｜ 保真度档位：`{report['fidelity']['level']}`")
    lines.append(f"- 传感器：`{report['sensor']['type']}`（来源 `{report['sensor']['source']}`）")
    lines.append(f"- seed：`{report['seed']}` ｜ 内核：`{report['tool']['core_build_info']}`")
    lines.append("")

    lines.append("## 1. 配置溯源")
    lines.append("")
    lines.extend(
        _table(
            ("配置", "文件名", "源文件 SHA-256", "有效文档 SHA-256"),
            [
                (
                    root,
                    name,
                    config.get("source_file_digests", {}).get(root, ""),
                    config.get("effective_file_digests", {}).get(root, ""),
                )
                for root, name in sorted(config["files"].items())
            ],
        )
    )
    lines.append("")
    lines.append(f"- 合并摘要（有效文档）：`{config['combined_digest']}`")
    lines.append(f"- 命令行覆盖：{len(config['overrides'])} 项")
    for override in config["overrides"]:
        lines.append(f"  - `{override}` → `{config['applied_overrides'].get(override, '')}`")
    lines.append(f"- 未回填占位字段：{config['unresolved_field_count']} 个")
    lines.extend(_value_source_heading(report["value_sources"]))
    lines.extend(_value_source_lines(report["value_sources"]))
    lines.append("")

    lines.append("## 2. 场景")
    lines.append("")
    lines.extend(
        _table(
            ("项目", "数值"),
            [
                ("工件三角面", scene["workpiece"]["triangle_count"]),
                ("障碍物数量", scene["obstacles"]["count"]),
                ("场景三角面总数", scene["total_triangle_count"]),
                ("球笼标志点", scene["ball_cage"]["marker_count"]),
                ("检测目标", scene["targets"]["count"]),
                ("目标采样点", scene["targets"]["point_count"]),
            ],
        )
    )
    lines.append("")

    lines.append("## 3. Tracker 可见性硬剪枝")
    lines.append("")
    lines.append(
        f"候选位姿 {visibility['candidate_count']} 个 → 通过 {visibility['visible_count']} 个 → "
        f"剔除 {visibility['rejected_count']} 个（在覆盖评估前完成）。"
    )
    lines.append("")
    if visibility["reason_counts"]:
        lines.extend(
            _table(
                ("剔除原因", "数量"),
                sorted(visibility["reason_counts"].items()),
            )
        )
    else:
        lines.append("无剔除。")
    lines.append("")
    if visibility["rejected_indices"]:
        lines.append(
            "- 被剔除的候选索引："
            + ", ".join(str(index) for index in visibility["rejected_indices"])
        )
        lines.append("")

    lines.append("## 4. 覆盖率")
    lines.append("")
    lines.extend(
        _table(
            ("指标", "数值"),
            [
                ("全局覆盖率", _format_float(coverage["global_coverage"], 6)),
                ("单目标覆盖率", ", ".join(
                    _format_float(value, 6) for value in coverage["per_target_coverage"]
                ) or "n/a"),
                ("选中的检测位数量", len(coverage["selected_pose_indices"])),
                ("诊断", coverage["diagnostic"]),
                ("扫掠相位", ", ".join(str(v) for v in coverage["sweep_phases_used"])),
            ],
        )
    )
    lines.append("")
    uncovered = report["uncovered_points"]
    if uncovered["uncovered_count"]:
        lines.append(
            f"未覆盖点 {uncovered['uncovered_count']} / {uncovered['total_point_count']}："
        )
        for point_id in uncovered["uncovered_point_ids"]:
            lines.append(f"- `{point_id}`")
    else:
        lines.append(f"未覆盖点：0 / {uncovered['total_point_count']}（全部覆盖）。")
    lines.append("")

    lines.append("## 5. 规划轨迹")
    lines.append("")
    lines.extend(
        _table(
            ("指标", "数值"),
            [
                ("valid", trajectory["valid"]),
                ("测量站点数", trajectory["measurement_station_count"]),
                ("路径总长 (mm)", _format_float(trajectory["total_travel_mm"])),
                ("站点排序方法", trajectory["ordering_method"]),
                ("策略", trajectory["planner_name"]),
                ("IK 求解次数", trajectory["ik_solve_count"]),
                ("碰撞查询次数", trajectory["collision_query_count"]),
            ],
        )
    )
    lines.append("")
    if trajectory["waypoints"]:
        rows = []
        for index, waypoint in enumerate(trajectory["waypoints"]):
            rows.append(
                (
                    index,
                    waypoint["source_pose_index"],
                    _format_float(waypoint["travel_from_prev_mm"]),
                    _format_float(waypoint["coverage_gain"], 4),
                    _format_float(waypoint["cumulative_coverage"], 4),
                )
            )
        lines.extend(
            _table(
                ("站点", "候选位姿索引", "行程 (mm)", "本段增量", "累计覆盖率"),
                rows,
            )
        )
        lines.append("")

    lines.append("## 6. 碰撞检查")
    lines.append("")
    lines.append(
        f"- 轨迹段数 {collision['segment_count']} ｜ 无碰撞：`{collision['collision_free']}`"
    )
    if collision["blocked_segment_indices"]:
        lines.append(
            "- 碰撞段索引：" + ", ".join(str(i) for i in collision["blocked_segment_indices"])
        )
        lines.append("")
        lines.extend(
            _table(
                ("段", "起-止站点", "诊断"),
                [
                    (
                        index,
                        f"{trajectory['segments'][index]['start_waypoint']}-"
                        f"{trajectory['segments'][index]['end_waypoint']}",
                        "; ".join(trajectory["segments"][index]["diagnostics"]) or "-",
                    )
                    for index in collision["blocked_segment_indices"]
                ],
            )
        )
    else:
        lines.append("- 没有碰撞段。")
    lines.append("")

    lines.append("## 7. 警告")
    lines.append("")
    if report["warnings"]:
        for warning in report["warnings"]:
            lines.append(f"- `{warning}`")
    else:
        lines.append("无警告。")
    lines.append("")

    if "cuda_verification" in report or "cuda_verification_skipped" in report:
        lines.append("## 8. CUDA 对拍")
        lines.append("")
        if "cuda_verification" in report:
            payload = report["cuda_verification"]
            for key in sorted(payload):
                lines.append(f"- `{key}`: `{payload[key]}`")
        if "cuda_verification_skipped" in report:
            lines.append(f"- 已跳过：{report['cuda_verification_skipped']}")
        lines.append("")

    if "visualization" in report:
        lines.append("## 9. 可视化")
        lines.append("")
        payload = report["visualization"]
        for key in sorted(payload):
            lines.append(f"- `{key}`: `{payload[key]}`")
        lines.append("")

    lines.append("## 附：可复现性")
    lines.append("")
    lines.append(
        "同一配置（相同 `combined_digest`）与相同 seed 下，"
        + "、".join(f"`{name}`" for name in report["reproducibility"]["deterministic_artifacts"])
        + " 逐字节相同。"
    )
    lines.append(
        f"`{ARTIFACT_TIMING}` 记录 `Planner.last_timing()` 的墙钟耗时归因，"
        "天然不可复现，故单列并标注 `deterministic=false`，不参与字节级比对。"
    )
    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def artifact_paths(out_dir: str | Path) -> Dict[str, Path]:
    """Returns the artefact name → path mapping for ``out_dir``."""
    directory = Path(out_dir)
    return {
        "report": directory / ARTIFACT_REPORT,
        "trajectory": directory / ARTIFACT_TRAJECTORY,
        "coverage": directory / ARTIFACT_COVERAGE,
        "uncovered_points": directory / ARTIFACT_UNCOVERED,
        "timing": directory / ARTIFACT_TIMING,
        "summary": directory / ARTIFACT_SUMMARY,
        "motion_timing": directory / ARTIFACT_MOTION_TIMING,
    }


def build_timing_payload(outcome: PlanningOutcome) -> Dict[str, Any]:
    """Wraps ``Planner.last_timing()`` with an explicit determinism flag.

    Args:
        outcome: The completed run.

    Returns:
        The ``timing.json`` payload.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "report_schema": "inspect_studio.t05.timing/1",
        "deterministic": False,
        "diagnostic_only": True,
        "note": "Planner.last_timing() wall-clock attribution. Excluded from "
        "report.json because milliseconds differ between runs even when every "
        "geometric result is identical.",
        "backend": outcome.backend,
        "fidelity_level": outcome.config.fidelity_level,
        "planning": dict(outcome.timing),
    }


def write_artifacts(
    outcome: PlanningOutcome,
    out_dir: str | Path,
    *,
    report: Optional[Mapping[str, Any]] = None,
    extra_files: Optional[Mapping[str, bytes]] = None,
) -> Dict[str, Path]:
    """Writes every artefact for one run into ``out_dir``.

    Args:
        outcome: The completed run.
        out_dir: Target directory; created if missing.
        report: Pre-built report, so the CLI does not build it twice.
        extra_files: Additional ``{file_name: bytes}`` payloads (for example a
            rendered PNG). They are written verbatim and are not part of the
            byte-identical guarantee unless the caller guarantees determinism.

    Returns:
        ``{"report": path, "trajectory": path, ...}`` plus one entry per entry in
        ``extra_files`` keyed by its file name.
    """
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    payload = dict(report) if report is not None else build_report(outcome)

    def write_text_lf(path: Path, text: str) -> None:
        """Writes UTF-8 with LF endings on every platform.

        ``Path.write_text`` translates ``\n`` to ``os.linesep`` unless a newline
        is given, so the same run would produce CRLF bytes on Windows and LF
        bytes elsewhere. For an artefact whose contract is *byte* reproducibility
        (and whose bytes must equal what the CLI wrote to stdout) that is a bug,
        so the encoded bytes are written directly.
        """
        path.write_bytes(text.encode("utf-8"))

    paths = artifact_paths(directory)
    write_text_lf(paths["report"], dumps(payload))
    write_text_lf(
        paths["trajectory"], dumps(json.loads(outcome.trajectory.to_json()))
    )
    write_text_lf(paths["coverage"], dumps(payload["coverage"]))
    write_text_lf(
        paths["uncovered_points"],
        dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "uncovered_point_ids": list(outcome.coverage.uncovered_point_ids),
                "uncovered_count": len(outcome.coverage.uncovered_point_ids),
                "total_point_count": int(
                    payload.get("uncovered_points", {}).get("total_point_count", 0)
                ),
            }
        ),
    )
    write_text_lf(paths["timing"], dumps(build_timing_payload(outcome)))
    write_text_lf(paths["summary"], render_markdown(payload))
    if outcome.motion_timing is not None:
        write_text_lf(paths["motion_timing"], dumps(outcome.motion_timing))
    else:
        paths.pop("motion_timing", None)

    for name, content in (extra_files or {}).items():
        target = directory / name
        target.write_bytes(content)
        paths[name] = target
    return paths
