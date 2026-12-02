# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Simulation timeline wrapper (design §8.1-§8.4).

The kernel owns the timeline: fixed, deterministic sampling of the planned
motion plus the simulation gate. This module assembles the kernel request from a
planning outcome (plan version, input fingerprint, sampling density) and reports
honestly when a real duration is unavailable.

The playback state is *not* re-implemented here: :class:`SimulationState` is
re-exported from :mod:`inspect_studio.simulation_state`, which is the single
implementation shared with the GUI. Two classes with the same name and
different ``cursor`` semantics is exactly the drift this re-export prevents.

Nothing here re-derives geometry. A frame's verdict comes from the timeline; the
renderer only draws it.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Optional, Tuple

from inspect_studio.simulation_state import (
    SPEED_MAX,
    SPEED_MIN,
    SPEED_PRESETS,
    SimulationState,
)

__all__ = [
    "DEFAULT_SAMPLE_COUNT",
    "SPEED_MAX",
    "SPEED_MIN",
    "SPEED_PRESETS",
    "SPEED_STEPS",
    "SimulationState",
    "build_timeline",
    "build_timeline_payload",
    "simulate",
    "timeline_view_model",
    "timing_law_for",
]

#: §8.1: enough samples for a smooth scrub without bloating the report.
DEFAULT_SAMPLE_COUNT = 240

#: §8.3 speed presets; the continuous range is ``[0.1, 4.0]``.
SPEED_STEPS: Tuple[float, ...] = SPEED_PRESETS

#: Time laws the wrapper can request, in the order of increasing cost.
_TIME_LAW_METHODS = {
    "off": 0,
    "trapezoidal": 1,
    "scurve": 2,
}


def timing_law_for(config: Any) -> str:
    """Returns the configured time law name, defaulting to ``off``.

    ``off`` is the honest default: without a trustworthy duration the timeline
    reports ``time_basis = normalized`` and the report says so, instead of
    presenting an assumption as a measurement.

    Args:
        config: A ``LoadedConfig``.

    Returns:
        One of ``off`` / ``trapezoidal`` / ``scurve``.
    """
    name = str(getattr(config, "time_law", "off") or "off")
    return name if name in _TIME_LAW_METHODS else "off"


def build_timeline(
    outcome: Any,
    *,
    sample_count: int = DEFAULT_SAMPLE_COUNT,
    fingerprint: Any = None,
    plan_version: Optional[str] = None,
) -> Any:
    """Builds the kernel ``SimulationTimeline`` for a completed planning run.

    Args:
        outcome: A ``PlanningOutcome`` (needs ``trajectory``, ``config`` and
            ``scenario``).
        sample_count: Frames to sample; clamped by the kernel to >= 2.
        fingerprint: Kernel fingerprint of the run. Used for
            ``input_fingerprint`` so the gate can prove the simulation belongs to
            these inputs; ``None`` leaves it empty (= not proven).
        plan_version: Plan version to stamp; defaults to the fingerprint's.

    Returns:
        ``inspect_core.SimulationTimeline``.

    Raises:
        InspectRuntimeError: ``CONFIG_INVALID`` when the trajectory cannot be
            sampled (no waypoints).
    """
    import inspect_core as core

    from inspect_studio.fingerprint import plan_version_for

    trajectory = outcome.trajectory
    version = plan_version or (plan_version_for(fingerprint) if fingerprint is not None else "")
    timing = _motion_timing(outcome)
    context = getattr(outcome, "simulation_context", None)
    if timing is None:
        timing = _skipped_timing(trajectory)
    spec = core.TimelineSpec(version, _fingerprint_text(fingerprint), int(sample_count),
                             timing is not None)

    if context is None:
        scenario = getattr(outcome, "scenario", None)
        chain = getattr(scenario, "chain", None)
        contract = getattr(outcome, "scanner_contract", None) or {}
        capability = contract.get("capability") if isinstance(contract, Mapping) else None
        if chain is not None:
            context = core.SimulationContext()
            context.has_robot = True
            context.robot = chain
            if capability is not None:
                context.has_scanner = True
                context.scanner = capability
            context.scene_fingerprint = _fingerprint_text(fingerprint)
    if context is not None:
        return core.build_simulation_timeline(trajectory, timing, spec, context)
    return core.build_simulation_timeline(trajectory, timing, spec)


def _fingerprint_text(fingerprint: Any) -> str:
    """``sha256:<hex>`` identity of a fingerprint, ``""`` when unknown."""
    if fingerprint is None:
        return ""
    digest = getattr(fingerprint, "digest", None)
    return digest() if callable(digest) else ""


def _skipped_timing(trajectory: Any) -> Any:
    """Builds deterministic normalized waypoint coordinates without claiming seconds."""
    import inspect_core as core

    timing = core.MotionTiming()
    timing.method = "normalized"
    timing.status = "ok"
    count = len(getattr(trajectory, "waypoints", ()) or ())
    timing.total_duration_s = 1.0
    timing.waypoint_times_s = [
        float(index) / float(count - 1) for index in range(count)
    ] if count > 1 else ([0.0] if count == 1 else [])
    timing.skip_reason = "physical motion limits unavailable; normalized playback only"
    return timing


def _motion_timing(outcome: Any) -> Optional[Any]:
    """Returns the run's motion timing when it carries a usable duration."""
    payload = getattr(outcome, "motion_timing", None)
    if payload is None:
        return None
    status = str(payload.get("status", ""))
    if status != "ok":
        return None
    # Rebuild the kernel object from the exported payload so the timeline uses
    # the same numbers the report shows, not a second computation.
    import inspect_core as core

    timing = core.MotionTiming()
    timing.method = str(payload.get("method", "off"))
    timing.status = status
    timing.total_duration_s = float(payload.get("total_duration_s", 0.0))
    timing.waypoint_times_s = [float(value) for value in payload.get("waypoint_times_s", [])]
    return timing


def build_timeline_payload(
    trajectory: Any,
    motion_timing: Optional[Mapping[str, Any]] = None,
    *,
    input_fingerprint: str = "",
    plan_version: str = "",
    sample_count: int = DEFAULT_SAMPLE_COUNT,
    context: Any = None,
) -> Dict[str, Any]:
    """Build the one JSON frame snapshot used by the Studio renderer."""
    import inspect_core as core

    timing_data = dict(motion_timing or {})
    timing = core.MotionTiming()
    has_physical_timing = str(timing_data.get("status", "")) == "ok" and bool(
        timing_data.get("waypoint_times_s")
    )
    if has_physical_timing:
        timing.method = str(timing_data.get("method", "off"))
        timing.status = "ok"
        timing.total_duration_s = float(timing_data.get("total_duration_s", 0.0) or 0.0)
        timing.waypoint_times_s = [
            float(value) for value in timing_data.get("waypoint_times_s", [])
        ]
    else:
        timing = _skipped_timing(trajectory)

    spec = core.TimelineSpec(
        str(plan_version), str(input_fingerprint), int(sample_count),
        timing.status == "ok",
    )
    if context is not None:
        timeline = core.build_simulation_timeline(trajectory, timing, spec, context)
    else:
        timeline = core.build_simulation_timeline(trajectory, timing, spec)
    return timeline_view_model(timeline)


def timeline_view_model(timeline: Any) -> Dict[str, Any]:
    """Copies the complete native timeline once into an immutable GUI payload.

    The renderer receives this snapshot, never the mutable pybind object.  A
    frame therefore remains tied to the native digest while playback only
    changes an integer cursor.
    """
    payload = json.loads(timeline.to_json())
    if not isinstance(payload, dict):
        raise TypeError("native simulation timeline must serialize to an object")
    payload["timeline_digest"] = str(payload.get("timeline_digest") or timeline.digest())
    return payload


def simulate(
    outcome: Any,
    *,
    sample_count: int = DEFAULT_SAMPLE_COUNT,
    fingerprint: Any = None,
    plan_version: Optional[str] = None,
    coverage_threshold: float = 1.0,
    measurement_only: bool = True,
) -> Dict[str, Any]:
    """Builds the timeline, validates it and returns the report section.

    Args:
        outcome: A ``PlanningOutcome``.
        sample_count: Frames to sample.
        fingerprint: Kernel fingerprint of the run.
        plan_version: Plan version to stamp.
        coverage_threshold: Coverage the run had to reach.
        measurement_only: Restrict hard-failure checks to measuring frames.

    Returns:
        ``{"status", "timeline_digest", "frame_count", "total_time_s",
        "time_basis", "proof_status", "failures", "warnings", "code"}``.

    Raises:
        InspectRuntimeError: ``CONFIG_INVALID`` when no timeline can be built.
    """
    import inspect_core as core

    timeline = build_timeline(outcome, sample_count=sample_count, fingerprint=fingerprint,
                              plan_version=plan_version)
    requirements = core.SimulationRequirements()
    requirements.coverage_threshold = float(coverage_threshold)
    requirements.measurement_only = bool(measurement_only)
    context = getattr(outcome, "simulation_context", None)
    requirements.require_scanner_evidence = bool(
        context is not None and getattr(context, "has_scanner", False)
    )
    verdict = core.validate_simulation_timeline(timeline, requirements, _fingerprint_text(fingerprint))
    timeline_payload = timeline_view_model(timeline)
    return {
        "status": verdict.status,
        "code": verdict.code,
        "timeline_digest": verdict.timeline_digest,
        "frame_count": len(timeline.frames),
        "total_time_s": float(timeline.total_time_s),
        "time_basis": timeline.time_basis,
        "proof_status": timeline.proof_status,
        "proof_limits": list(timeline.proof_limits),
        "coverage": float(verdict.coverage),
        "hard_failure_frames": int(verdict.hard_failure_frames),
        "unreachable_frames": int(verdict.unreachable_frames),
        "failures": list(verdict.failures),
        "warnings": list(verdict.warnings),
        "schema_version": timeline.schema_version,
        "timeline": timeline_payload,
    }
