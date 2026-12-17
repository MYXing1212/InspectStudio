# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic merge of per-axis-slice coverage reports and trajectories.

The merge is union/best-of, never a sum of gains: weighted coverage in
CoverageEvaluator is bounded by [0, 1] and adding slices would certify coverage
that the workpiece never actually received.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

import inspect_core as core

from .config import ConfigError

__all__ = ["merge_coverage", "merge_trajectories"]


def _flatten_weights(targets: Sequence[Any]) -> tuple[List[float], List[str], List[float]]:
    """FlattenTargets order: target index outer, sample index inner."""
    weights: List[float] = []
    ids: List[str] = []
    per_target: List[float] = []
    for target in targets:
        sample_weights = [float(value) for value in target.samples.weights]
        per_target.append(math.fsum(sample_weights))
        weights.extend(sample_weights)
        ids.extend(str(value) for value in target.samples.ids)
    return weights, ids, per_target


def _as_payload(report: Any) -> Dict[str, Any]:
    if isinstance(report, core.CoverageReport):
        return json.loads(report.to_json())
    if isinstance(report, Mapping):
        if "coverage" in report:
            payload = _as_payload(report["coverage"])
            visible = report.get("visible_indices")
            if visible is None:
                # A raw report without the slice's visible-index map can only
                # be interpreted on its own index basis; cover the largest
                # selected index so a sparse selection never raises.
                span = max(
                    len(payload["selected_pose_indices"]),
                    max(payload["selected_pose_indices"], default=-1) + 1,
                )
                visible = range(span)
            payload["__visible_indices"] = list(visible)
            return payload
        return dict(report)
    raise TypeError("coverage report must be a CoverageReport or a JSON mapping")


def _argmax_coverage(payloads: Sequence[Mapping[str, Any]]) -> int:
    best = 0
    for index in range(1, len(payloads)):
        if float(payloads[index]["global_coverage"]) > float(
            payloads[best]["global_coverage"]
        ):
            best = index
    return best


def merge_coverage(reports: Sequence[Any], targets: Sequence[Any]) -> Any:
    """Union per-point coverage; never sum gains across axis slices."""
    if not reports:
        raise ConfigError("no coverage reports to merge", field="robot.external_axes")
    payloads = [_as_payload(report) for report in reports]
    weights, ids, per_target_weights = _flatten_weights(targets)
    count = len(weights)
    for payload in payloads:
        if len(payload["per_point_covered"]) != count:
            raise ConfigError(
                "coverage sample count does not match the flattened targets",
                field="robot.external_axes",
            )

    covered = [
        any(bool(payload["per_point_covered"][j]) for payload in payloads)
        for j in range(count)
    ]
    quality = [0.0] * count
    sigma = [0.0] * count
    covering_failure: List[Any] = [None] * count
    all_failures: List[List[int]] = [[] for _ in range(count)]
    for payload in payloads:
        flags = [bool(item) for item in payload["per_point_covered"]]
        failures = [int(item) for item in payload["per_point_worst_failure"]]
        for j in range(count):
            candidate = float(payload["per_point_best_quality"][j])
            if candidate > quality[j]:
                quality[j] = candidate
                sigma[j] = float(payload["per_point_best_sigma_mm"][j])
            all_failures[j].append(failures[j])
            if flags[j] and (
                covering_failure[j] is None or failures[j] < covering_failure[j]
            ):
                covering_failure[j] = failures[j]
    failure = [
        covering_failure[j]
        if covering_failure[j] is not None
        else max(all_failures[j])
        for j in range(count)
    ]

    covered_weight = math.fsum(
        weight for weight, flag in zip(weights, covered) if flag
    )
    total_weight = math.fsum(weights)
    per_target_coverage: List[float] = []
    offset = 0
    for target_index, target_weight in enumerate(per_target_weights):
        size = int(targets[target_index].samples.size())
        flags = covered[offset : offset + size]
        covered_here = math.fsum(
            weight for weight, flag in zip(weights[offset : offset + size], flags)
            if flag
        )
        per_target_coverage.append(
            covered_here / target_weight if target_weight > 0.0 else 1.0
        )
        offset += size

    selected: Dict[int, Any] = {}
    gain: Dict[int, float] = {}
    for payload in payloads:
        visible = payload.get("__visible_indices") or list(
            range(len(payload["selected_pose_indices"]))
        )
        poses = payload.get("selected_poses", [])
        for local, pose_index in enumerate(payload["selected_pose_indices"]):
            # ``visible`` maps a slice-local pose index (index into the slice's
            # visible_poses) back to the shared candidate list.  Using the
            # enumeration position (``local``) instead of the selected pose
            # index silently rewrote every selection to 0..n-1.
            key = int(visible[int(pose_index)])
            if key not in selected:
                selected[key] = (
                    poses[int(local)] if int(local) < len(poses) else None
                )
            gain[key] = max(
                gain.get(key, -math.inf),
                float(payload["per_pose_gain"][int(local)])
                if int(local) < len(payload["per_pose_gain"])
                else 0.0,
            )
    selected_indices = sorted(selected)
    phases = [
        max(
            (
                int(payload["sweep_phases_used"][index])
                if index < len(payload["sweep_phases_used"])
                else 0
            )
            for payload in payloads
        )
        for index in range(
            max((len(payload["sweep_phases_used"]) for payload in payloads), default=0)
        )
    ]

    dispatch: Dict[str, int] = {}
    for payload in payloads:
        for key, value in payload["dispatch"].items():
            dispatch[key] = dispatch.get(key, 0) + int(value)
    provenance = payloads[_argmax_coverage(payloads)]
    result = core.CoverageReport()
    result.per_target_coverage = per_target_coverage
    result.global_coverage = covered_weight / total_weight if total_weight > 0 else 0.0
    result.uncovered_point_ids = [name for name, flag in zip(ids, covered) if not flag]
    result.selected_pose_indices = selected_indices
    result.selected_poses = [
        selected[index] for index in selected_indices if selected[index] is not None
    ]
    result.per_point_covered = [1 if flag else 0 for flag in covered]
    result.per_point_best_quality = quality
    result.per_point_best_sigma_mm = sigma
    result.per_point_worst_failure = failure
    result.imaging_diagnostic = provenance["imagingDiagnostic"]
    result.per_pose_gain = [gain[index] for index in selected_indices]
    result.sweep_phases_used = phases
    result.backend_name = payloads[0]["backend"]
    result.dispatch_log_json = json.dumps(
        dispatch, sort_keys=True, separators=(",", ":")
    )
    result.diagnostic = payloads[0]["diagnostic"]
    result.footprint_basis = getattr(
        core.FootprintBasis,
        "SCENE_SURFACE" if provenance["footprintBasis"] == "kSceneSurface"
        else "NOMINAL_PLANE",
    )
    result.standoff_deviation_mm = float(provenance["standoffDeviationMm"])
    return result


def _trajectory(item: Any) -> Any:
    return item["trajectory"] if isinstance(item, Mapping) else item


def _slice_is_empty(item: Any) -> bool:
    """True for an axis orientation where no target is measurable at all.

    The planner deliberately reports an empty trajectory as invalid
    (``measurementStationCount > 0`` gate), but an axis orientation whose
    coverage report proves zero measurable samples is not a failure: it simply
    contributes no station.  Treating it as ``valid=False`` used to poison the
    merged ``valid = AND_k valid`` and inject the slice's own
    ``coverage_shortfall`` warning, so a plan with complete coverage from the
    remaining orientations exited 3 as a coverage shortfall.
    """
    trajectory = _trajectory(item)
    if int(getattr(trajectory, "measurement_station_count", 0)) != 0:
        return False
    if any(
        bool(getattr(waypoint, "is_measurement", False))
        for waypoint in trajectory.waypoints
    ):
        return False
    if not isinstance(item, Mapping):
        return True
    coverage = item.get("coverage")
    if coverage is None:
        return True
    try:
        payload = (
            coverage
            if isinstance(coverage, Mapping)
            else json.loads(coverage.to_json())
        )
    except Exception:  # noqa: BLE001 - unreadable report must not look empty
        return False
    return not any(bool(flag) for flag in payload.get("per_point_covered", []))


def merge_trajectories(segments: Sequence[Any], coverage: Any) -> Any:
    """Concatenate waypoints/remap segments; recompute travel and coverage curve."""
    if not segments:
        raise ConfigError("no trajectory segments to merge", field="robot.external_axes")
    merged = core.Trajectory()
    empty_flags = [_slice_is_empty(item) for item in segments]
    active = [item for item, empty in zip(segments, empty_flags) if not empty]
    # def_readwrite exposes std::vector as a Python list copy: mutate local
    # lists and assign once, otherwise every append is silently discarded.
    waypoints: List[Any] = []
    segment_list: List[Any] = []
    offset = 0
    total_travel = 0.0
    gains: List[float] = []
    for position, item in enumerate(segments):
        trajectory = _trajectory(item)
        theta = list(item.get("theta", ())) if isinstance(item, Mapping) else []
        # ``def_readwrite`` builds a fresh list (and fresh Waypoint wrappers) on
        # every attribute access, so ``waypoint is trajectory.waypoints[0]``
        # was always False and the cross-segment hop distance silently never
        # entered total_travel_mm. Compare the index instead.
        for waypoint_index, waypoint in enumerate(trajectory.waypoints):
            copy = core.Waypoint()
            copy.q = list(waypoint.q)
            copy.sensor_pose = waypoint.sensor_pose
            copy.source_pose_index = waypoint.source_pose_index
            copy.is_measurement = waypoint.is_measurement
            copy.cumulative_coverage = waypoint.cumulative_coverage
            copy.coverage_gain = waypoint.coverage_gain
            copy.travel_from_prev_mm = waypoint.travel_from_prev_mm
            copy.external_axis_values = list(theta)
            if position and waypoints and waypoint_index == 0:
                previous = waypoints[-1].sensor_pose.position
                current = waypoint.sensor_pose.position
                distance = float(
                    np.linalg.norm(np.asarray(current) - np.asarray(previous))
                )
                copy.travel_from_prev_mm = distance
                total_travel += distance
            waypoints.append(copy)
            if copy.is_measurement:
                gains.append(max(0.0, float(copy.coverage_gain)))
        for segment in trajectory.segments:
            copy = core.TrajectorySegment()
            copy.start_waypoint = segment.start_waypoint + offset
            copy.end_waypoint = segment.end_waypoint + offset
            copy.cartesian_length_mm = segment.cartesian_length_mm
            copy.max_joint_span_rad = segment.max_joint_span_rad
            copy.collision_free = segment.collision_free
            copy.requires_rrt_fallback = segment.requires_rrt_fallback
            copy.diagnostics = list(segment.diagnostics)
            segment_list.append(copy)
        total_travel += float(trajectory.total_travel_mm)
        offset += len(trajectory.waypoints)

    if isinstance(segments[0], Mapping) and segments[0].get("targets"):
        weights, _, _ = _flatten_weights(segments[0]["targets"])
    else:
        weights = [1.0] * len(coverage.per_point_covered)
    total_weight = math.fsum(weights)
    gain_sum = math.fsum(gains)
    scale = (
        max(0.0, float(coverage.global_coverage) * total_weight) / gain_sum
        if gain_sum > 0.0
        else 0.0
    )
    running = 0.0
    for waypoint in waypoints:
        if waypoint.is_measurement:
            running += max(0.0, float(waypoint.coverage_gain)) * scale
        waypoint.cumulative_coverage = min(
            float(coverage.global_coverage),
            running / total_weight if total_weight > 0.0 else 0.0,
        )

    first = _trajectory(segments[0])
    merged.waypoints = waypoints
    merged.segments = segment_list
    merged.coverage = coverage
    merged.total_travel_mm = total_travel
    merged.global_coverage = float(coverage.global_coverage)
    merged.valid = bool(active) and all(_trajectory(item).valid for item in active)
    warnings: List[str] = []
    # An empty orientation contributes its warnings only when every orientation
    # is empty (then the plan really is a coverage shortfall); otherwise its
    # "no station selected"/"coverage_shortfall" lines describe a skipped slice.
    warning_segments = active if active else list(segments)
    for item in warning_segments:
        for warning in _trajectory(item).warnings:
            if warning not in warnings:
                warnings.append(warning)
    if active and len(active) != len(segments):
        skipped = [
            list(item.get("theta", ()))
            for item in segments
            if isinstance(item, Mapping) and _slice_is_empty(item)
        ]
        warnings.append(
            "axis_slice_skipped: orientations with no measurable target: "
            + json.dumps(skipped, separators=(",", ":"))
        )
    merged.warnings = warnings
    merged.rng_seed = first.rng_seed
    merged.planner_name = first.planner_name
    merged.ordering_method = first.ordering_method
    merged.ik_solve_count = sum(_trajectory(item).ik_solve_count for item in segments)
    merged.collision_query_count = sum(
        _trajectory(item).collision_query_count for item in segments
    )
    merged.measurement_station_count = sum(
        1 for waypoint in waypoints if waypoint.is_measurement
    )

    # Preserve the proof provenance from every external-axis slice.  The
    # merged trajectory is the report boundary, so dropping these fields would
    # make an approximate or partial slice look like an unannotated result.
    proof_rank = {"complete": 0, "approximate": 1, "partial": 2}
    proof_status = "complete" if active else "partial"
    collision_sources: List[str] = []
    collision_scope: List[str] = []
    unmodeled_entities: List[str] = []
    for item in (active if active else segments):
        trajectory = _trajectory(item)
        status = str(getattr(trajectory, "collision_proof_status", "partial"))
        if proof_rank.get(status, proof_rank["partial"]) > proof_rank[proof_status]:
            proof_status = status if status in proof_rank else "partial"
        for value in getattr(trajectory, "collision_sources", []):
            if value not in collision_sources:
                collision_sources.append(str(value))
        for value in getattr(trajectory, "collision_scope", []):
            if value not in collision_scope:
                collision_scope.append(str(value))
        for value in getattr(trajectory, "collision_unmodeled_entities", []):
            if value not in unmodeled_entities:
                unmodeled_entities.append(str(value))
    merged.collision_proof_status = proof_status
    merged.collision_sources = collision_sources
    merged.collision_scope = collision_scope
    merged.collision_unmodeled_entities = unmodeled_entities
    return merged
