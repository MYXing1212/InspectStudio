# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Workpiece-side axis orchestration: grid slices, independent evaluation, merge.

Every C++ signature and JSON key set stays frozen. The arm chain never sees a
workpiece axis; each slice is an ordinary axis-free plan over transformed
target/workpiece geometry, and the slices are merged deterministically.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence

import inspect_core as core

from .config import ConfigError
from .object_axis_merge import merge_coverage, merge_trajectories
from .policies import make_policy

__all__ = [
    "axis_grid",
    "has_object_axes",
    "merge_coverage",
    "merge_trajectories",
    "plan_object_axes",
]


def has_object_axes(scene: Any) -> bool:
    """True when at least one enabled axis explicitly carries the workpiece."""
    return any(core.carries_workpiece(axis) for axis in scene.axes)


def axis_grid(axes_meta: Sequence[Any]) -> List[List[float]]:
    """Closed-interval grid, axis 0 slowest (same order as ExternalAxisGrid)."""
    per_axis: List[List[float]] = []
    for axis in axes_meta:
        step = float(axis.grid_step)
        if not math.isfinite(step) or step <= 0.0:
            raise ConfigError(
                "workpiece axis grid_step must be finite and positive",
                field="robot.external_axes.grid_step",
            )
        count = math.floor(
            (float(axis.limit_max) - float(axis.limit_min)) / step + 1e-9
        ) + 1
        if count > int(axis.grid_max):
            raise ConfigError(
                "workpiece axis grid exceeds grid_max; widen grid_step instead",
                field="robot.external_axes.grid_max",
                violations=[
                    {
                        "field": "robot.external_axes.grid_max",
                        "axis_id": axis.id,
                        "grid_points": count,
                        "limit": int(axis.grid_max),
                    }
                ],
            )
        per_axis.append(
            [
                value
                for value in (
                    float(axis.limit_min) + index * step for index in range(count)
                )
                if value <= float(axis.limit_max)
            ]
        )
    grid: List[List[float]] = [[]]
    for values in per_axis:
        grid = [prefix + [value] for prefix in grid for value in values]
    return grid if axes_meta else []


def _collision_checker(config: Any, scene: Any, from_cli: Any) -> Any:
    radius_mm = config.link_radii_mm()
    if not radius_mm:
        raise ConfigError(
            "robot.collision.link_radii_mm is empty; collision checking cannot "
            "be configured and 'valid' would be meaningless",
            field="robot.collision.link_radii_mm",
        )
    checker = core.CollisionChecker.from_config(scene, config.robot_json())
    checker.build()
    checker.set_default_mode(getattr(core.CollisionMode, from_cli[config.fidelity_level]))
    checker.set_safety_margin_mm(config.safety_margin_mm())
    return checker


def _planner_settings(config: Any, args: Any, from_cli: Any, deadline: Any) -> Any:
    settings = core.PlannerSettings()
    settings.target_coverage = float(args.target_coverage)
    settings.seed = config.seed()
    settings.joint_sample_step_rad = config.joint_sample_step_rad()
    settings.sample_mode = core.CollisionMode.FAST
    settings.validate_mode = getattr(core.CollisionMode, from_cli[config.fidelity_level])
    settings.max_planning_time_s = deadline.remaining_s()
    return settings


def _merged_filter_report(segments: Sequence[Mapping[str, Any]], poses: Sequence[Any]) -> Any:
    """Union of slice verdicts on one shared candidate-pose basis."""
    report = core.VisibilityFilterReport()
    reasons: List[str] = []
    rejected: List[int] = []
    dispatch: Dict[str, int] = {}
    for index in range(len(poses)):
        first_reason = ""
        for segment in segments:
            source = segment["filter_report"]
            if index in set(int(value) for value in source.rejected_indices):
                first_reason = str(source.rejected_reasons[index])
                break
        if first_reason:
            rejected.append(index)
        reasons.append(first_reason)
    profile_copied = False
    merged_warnings: List[str] = []
    merged_threshold_warnings: List[str] = []
    for segment in segments:
        source = segment["filter_report"]
        if not profile_copied:
            report.effective_thresholds = source.effective_thresholds
            profile_copied = True
            merged_threshold_warnings.extend(
                list(report.effective_thresholds.warnings)
            )
        for warning in list(source.warnings):
            if warning not in merged_warnings:
                merged_warnings.append(warning)
        for warning in list(source.effective_thresholds.warnings):
            if warning not in merged_threshold_warnings:
                merged_threshold_warnings.append(warning)
        for key, value in json_dispatch(source).items():
            dispatch[key] = dispatch.get(key, 0) + int(value)
    # Both are pybind11 list properties: they hand back a copy, so appending to
    # ``report.warnings`` / ``report.effective_thresholds.warnings`` in place is
    # silently discarded. Accumulate locally and assign once.
    report.warnings = merged_warnings
    thresholds = report.effective_thresholds
    thresholds.warnings = merged_threshold_warnings
    report.effective_thresholds = thresholds
    report.visible = [pose for index, pose in enumerate(poses) if index not in set(rejected)]
    report.rejected_reasons = reasons
    report.rejected_indices = rejected
    report.dispatch_log_json = compact_json(dispatch)
    return report


def json_dispatch(report: Any) -> Dict[str, Any]:
    import json

    return json.loads(report.to_json()).get("dispatch", {})


def compact_json(value: Any) -> str:
    import json

    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _merged_marker_visibility(
    segments: Sequence[Mapping[str, Any]], scenario: Any
) -> Dict[str, Any]:
    marker_ids = [str(item) for item in scenario.dataset["markers"]["ids"]]
    visible = set()
    station_visibility: List[Dict[str, Any]] = []
    for segment in segments:
        for waypoint in segment["trajectory"].waypoints:
            if not waypoint.is_measurement:
                continue
            panel = segment["checker"].is_pose_visible(
                waypoint.sensor_pose, segment["scene"], scenario.profile
            )
            station_visible = {str(item) for item in panel.visible_marker_ids}
            visible.update(station_visible)
            station_visibility.append(
                {
                    "station_index": len(station_visibility),
                    "visible_ids": sorted(station_visible),
                    "invisible_ids": [
                        item for item in marker_ids if item not in station_visible
                    ],
                }
            )
    return {
        "visible_ids": sorted(visible),
        "invisible_ids": [item for item in marker_ids if item not in visible],
        "station_count": len(station_visibility),
        "by_station": station_visibility,
    }


def plan_object_axes(ctx: Mapping[str, Any]) -> Dict[str, Any]:
    """Runs the sliced plan; ctx carries args/config/scenario/backend."""
    # Local import: cli.py imports this module at module scope.
    from .cli import (
        _FIDELITY_COLLISION_MODE,
        CliError,
        _evaluator_for,
        _native_coverage_report,
        _sensor_for,
        _transformed_target_rows,
    )

    args = ctx["args"]
    config = ctx["config"]
    scenario = ctx["scenario"]
    backend = str(ctx.get("backend") or "cpu")
    capability = ctx.get("capability")
    deadline = ctx.get("deadline")
    if deadline is None:
        # Direct callers retain the historical unlimited behaviour.
        class _UnlimitedDeadline:
            def check(self, _stage: str) -> None:
                return
            def remaining_s(self) -> float:
                return 0.0
        deadline = _UnlimitedDeadline()
    deadline.check("object_axis_start")
    radius_check = config.link_radii_mm()
    if not radius_check:
        raise CliError(
            "CONFIG_INVALID",
            "robot.collision.link_radii_mm is empty; collision checking cannot "
            "be configured and 'valid' would be meaningless",
            {"field": "robot.collision.link_radii_mm"},
        )
    # Geometric slicing is backend-independent: visibility stays on the CPU
    # path even when coverage sampling runs on CUDA (bit-exact predicates).
    checker = core.make_tracker_visibility_checker_with_profile(
        config.cell_json(), scenario.profile, "cpu"
    )
    evaluator = _evaluator_for(scenario, backend)
    sensor = _sensor_for(scenario)
    segments: List[Dict[str, Any]] = []
    policies: List[Any] = []

    for theta in axis_grid(scenario.object_axis_meta):
        deadline.check("object_axis_slice_start")
        transform = core.workpiece_object_transform(scenario.scene.axes, list(theta))
        scene_k = core.transform_scene_workpiece(scenario.scene, transform)
        targets_k = core.transform_detection_targets(scenario.targets, transform)
        filter_k = checker.filter_candidates_detailed(
            scenario.candidate_poses, scene_k, scenario.profile
        )
        deadline.check("object_axis_visibility_complete")
        rejected = set(int(index) for index in filter_k.rejected_indices)
        visible_indices = [
            index for index in range(len(scenario.candidate_poses))
            if index not in rejected
        ]
        visible_poses = [scenario.candidate_poses[index] for index in visible_indices]
        # Scanner-capable runs must use the same native measurability chain as
        # the unsliced path: the legacy evaluator fed with the capability
        # adapter reported 0 coverage for every slice (and therefore 0
        # stations), turning each workpiece-axis plan into an infeasible run.
        native_k = None
        if capability is not None:
            native_k = _native_coverage_report(
                scenario,
                capability,
                visible_poses,
                [scenario.candidate_joint_angles[index] for index in visible_indices],
                backend=backend,
                target_rows=_transformed_target_rows(scenario, targets_k),
                scene=scene_k,
                digest_rows=list(scenario.dataset.get("targets", [])),
            )
        if native_k is not None:
            coverage_k = native_k
        else:
            coverage_k = evaluator.evaluate(
                targets_k, visible_poses, sensor, scene_k, scenario.profile
            )
        deadline.check("object_axis_coverage_complete")
        planner = core.Planner(scene_k)
        planner.set_kinematics(scenario.chain)
        planner.set_coverage_report(coverage_k)
        planner.set_collision_checker(
            _collision_checker(config, scene_k, _FIDELITY_COLLISION_MODE)
        )
        planner.set_sensor_offset_mm(config.tool_envelope_length_mm())
        planner.set_safety_margin_mm(config.safety_margin_mm())
        planner.set_settings(_planner_settings(
            config, args, _FIDELITY_COLLISION_MODE, deadline
        ))
        deadline.check("object_axis_planner_start")
        policy = make_policy(args)
        policies.append(policy)
        trajectory_k = planner.plan(targets_k, visible_poses, scene_k, policy)
        deadline.check("object_axis_planner_complete")
        for waypoint in trajectory_k.waypoints:
            waypoint.external_axis_values = list(theta)
        segments.append(
            {
                "theta": list(theta),
                "scene": scene_k,
                "targets": targets_k,
                "checker": checker,
                "filter_report": filter_k,
                "visible_indices": visible_indices,
                "coverage": coverage_k,
                "trajectory": trajectory_k,
                "timing": dict(planner.last_timing()),
            }
        )

    deadline.check("object_axis_merge_start")
    coverage = merge_coverage(segments, scenario.targets)
    trajectory = merge_trajectories(segments, coverage)
    timing: Dict[str, float] = {}
    for segment in segments:
        for key, value in segment["timing"].items():
            if isinstance(value, (int, float)):
                timing[key] = timing.get(key, 0.0) + float(value)
    visible_indices = sorted(
        set(index for segment in segments for index in segment["visible_indices"])
    )
    return {
        "policies": policies,
        "scenario": scenario,
        "filter_report": _merged_filter_report(segments, scenario.candidate_poses),
        "visible_indices": visible_indices,
        "coverage": coverage,
        "trajectory": trajectory,
        "timing": timing,
        "marker_visibility": _merged_marker_visibility(segments, scenario),
    }
