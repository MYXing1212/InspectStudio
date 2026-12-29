# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T76: turntable-rotation swept collision check and arm retreat bridges.

The workpiece turntable rotates the carried part *and* fixture.  A slice-
stitched trajectory used to jump from one slice angle to the next with no
segment, no sweep check and no arm clearance.  These tests pin:

* the minimum-enclosing-circle footprint pivot helper;
* 2*pi-periodic orientation equivalence and the static-pose sweep check;
* the retreat / rotate / approach bridge planner (`_plan_axis_transition`);
* bridge insertion into `merge_trajectories` (consecutive segments, travel,
  proof provenance, unresolved seams never silently pass);
* GPU-free timeline frame sync helpers for the Studio replay.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

import inspect_core as core

from inspect_studio import cli
from inspect_studio import object_axis_plan as oap
from inspect_studio.object_axis_merge import merge_trajectories
from sim import studio_view, visualizer
from test_t13_object_axis_plan import _args, _config, _object_axis


# ---------------------------------------------------------------------------
# Pivot helper
# ---------------------------------------------------------------------------


def test_minimum_enclosing_circle_center_basic_point_sets() -> None:
    assert oap.minimum_enclosing_circle_center([]) is None
    assert oap.minimum_enclosing_circle_center([(3.0, 4.0)]) == pytest.approx((3.0, 4.0))
    assert oap.minimum_enclosing_circle_center([(1.0, 1.0), (5.0, 5.0)]) == pytest.approx(
        (3.0, 3.0)
    )
    # Axis-aligned square: centre is the diagonal midpoint, radius 5*sqrt(2)/2.
    square = [(0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (0.0, 6.0), (3.0, 3.0)]
    assert oap.minimum_enclosing_circle_center(square) == pytest.approx((3.0, 3.0))
    # Right triangle: circumcentre is the hypotenuse midpoint.
    triangle = [(0.0, 0.0), (4.0, 0.0), (0.0, 3.0)]
    centre = oap.minimum_enclosing_circle_center(triangle)
    assert centre == pytest.approx((2.0, 1.5))
    for x, y in triangle:
        assert math.hypot(x - centre[0], y - centre[1]) <= 2.5 + 1e-6
    # Collinear points: extreme pair defines the circle.
    assert oap.minimum_enclosing_circle_center(
        [(0.0, 0.0), (3.0, 0.0), (10.0, 0.0)]
    ) == pytest.approx((5.0, 0.0))


# ---------------------------------------------------------------------------
# Shared carried-axis scene (small t13-style cell, 3 active slices)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def carried_plan(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("t76")
    config = _config(tmp, [_object_axis()])
    planned = cli._plan_core(_args(), config)
    scenario = planned["scenario"]
    sweep = oap._RotationSweep(
        scenario,
        config,
        cli._FIDELITY_COLLISION_MODE,
        float(config.tool_envelope_length_mm()),
    )
    return SimpleNamespace(
        config=config, planned=planned, scenario=scenario, sweep=sweep
    )


def test_same_orientation_is_two_pi_periodic(carried_plan) -> None:
    sweep = carried_plan.sweep
    assert sweep.same_orientation([0.0], [2.0 * math.pi]) is True
    assert sweep.same_orientation([-math.pi], [math.pi]) is True
    # A half turn is *not* the same carried placement.
    assert sweep.same_orientation([0.0], [math.pi]) is False
    assert sweep.same_orientation([0.0], [math.pi / 2.0]) is False


def test_rotation_sweep_checks_static_pose_over_arc(carried_plan) -> None:
    sweep = carried_plan.sweep
    trajectory = carried_plan.planned["trajectory"]
    q0 = list(trajectory.waypoints[0].q)
    assert sweep.free_at(q0, [0.0]) is True
    before = sweep.queries
    free, clearance, worst = sweep.check_sweep(
        q0, [0.0], [math.pi], step_deg=15.0, swept=True
    )
    assert free is True
    assert clearance > 0.0
    assert worst is None
    assert sweep.queries - before > 1


def test_plan_axis_transition_retreats_rotates_and_approaches(carried_plan) -> None:
    scenario = carried_plan.scenario
    sweep = carried_plan.sweep
    planned = carried_plan.planned
    waypoints = list(planned["trajectory"].waypoints)
    q_prev = list(waypoints[0].q)
    # First waypoint of the next orientation slice (after the inserted bridge).
    q_next = list(waypoints[2].q)
    assert waypoints[2].external_axis_values[0] == pytest.approx(math.pi)

    rng = np.random.default_rng(0x7A57)
    bridge = oap._plan_axis_transition(
        sweep,
        scenario.chain,
        [0.0],
        [math.pi],
        q_prev,
        q_next,
        rng,
        joint_step_rad=0.05,
    )
    assert bridge["warnings"] == []
    assert bridge["retreat"] is True
    assert bridge["park_q"] is not None
    assert len(bridge["segments"]) == len(bridge["waypoints"]) + 1
    assert all(item["collision_free"] for item in bridge["segments"])
    assert bridge["collision_queries"] > 0
    # The verified park pose must clear the whole rotation arc.
    free, clearance, _worst = sweep.check_sweep(
        bridge["park_q"], [0.0], [math.pi], step_deg=10.0, swept=False
    )
    assert free is True and clearance > 0.0
    # Any inserted bridge waypoint is a non-measurement axis pose.
    for spec in bridge["waypoints"]:
        assert spec["theta"] in ([0.0], [math.pi])


def test_plan_axis_transition_reports_unresolved_sweep(carried_plan) -> None:
    scenario = carried_plan.scenario
    sweep = oap._RotationSweep.__new__(oap._RotationSweep)
    sweep.queries = 0
    sweep.kinds = ["rotational"]
    sweep.check_sweep = lambda *args, **kwargs: (False, -1.0, None)
    waypoints = list(carried_plan.planned["trajectory"].waypoints)
    bridge = oap._plan_axis_transition(
        sweep,
        scenario.chain,
        [0.0],
        [math.pi],
        list(waypoints[0].q),
        list(waypoints[2].q),
        np.random.default_rng(7),
        joint_step_rad=0.05,
    )
    assert bridge["retreat"] is False
    assert bridge["segments"] == [
        {
            "collision_free": False,
            "requires_rrt_fallback": False,
            "diagnostics": [
                "turntable_sweep_no_safe_retreat: every candidate park pose "
                "collides during the rotation arc"
            ],
        }
    ]
    assert any(
        item.startswith("turntable_sweep_unresolved:") for item in bridge["warnings"]
    )


def test_rewrap_trajectory_to_reference_shifts_wide_joint_branch(carried_plan) -> None:
    chain = carried_plan.scenario.chain
    trajectory = core.Trajectory()
    first = core.Waypoint()
    first.q = [0.0, 0.0, 0.0, 0.0, 0.0, -3.0]
    first.is_measurement = True
    first.external_axis_values = [0.5]
    pose = core.Pose()
    pose.position = [10.0, 20.0, 30.0]
    first.sensor_pose = pose
    second = core.Waypoint()
    second.q = [0.0, 0.0, 0.0, 0.0, 0.0, -2.9]
    second.is_measurement = False
    second.external_axis_values = [0.5]
    second.sensor_pose = pose
    trajectory.waypoints = [first, second]

    reference = [0.0, 0.0, 0.0, 0.0, 0.0, 3.0]
    returned = oap._rewrap_trajectory_to_reference(
        chain, trajectory, reference, list(first.q)
    )
    assert returned[5] == pytest.approx(-3.0 + 2.0 * math.pi)
    shifted = list(trajectory.waypoints)
    assert shifted[0].q[5] == pytest.approx(-3.0 + 2.0 * math.pi)
    assert shifted[1].q[5] == pytest.approx(-2.9 + 2.0 * math.pi)
    assert shifted[0].is_measurement is True and shifted[1].is_measurement is False
    assert list(shifted[0].external_axis_values) == [pytest.approx(0.5)]
    assert list(shifted[0].sensor_pose.position) == pytest.approx([10.0, 20.0, 30.0])


# ---------------------------------------------------------------------------
# Merge: bridge waypoints / segments / travel / proof provenance
# ---------------------------------------------------------------------------


def _slice_trajectory(
    q,
    position,
    *,
    is_measurement: bool = True,
    travel: float = 0.0,
    proof: str = "complete",
):
    waypoint = core.Waypoint()
    waypoint.q = [float(value) for value in q]
    pose = core.Pose()
    pose.position = [float(value) for value in position]
    waypoint.sensor_pose = pose
    waypoint.is_measurement = is_measurement
    waypoint.coverage_gain = 1.0 if is_measurement else 0.0
    waypoint.cumulative_coverage = 0.0
    waypoint.travel_from_prev_mm = 0.0
    waypoint.external_axis_values = []
    trajectory = core.Trajectory()
    trajectory.waypoints = [waypoint]
    trajectory.segments = []
    trajectory.total_travel_mm = float(travel)
    trajectory.measurement_station_count = 1 if is_measurement else 0
    trajectory.valid = True
    trajectory.collision_proof_status = proof
    trajectory.collision_sources = ["workpiece"]
    trajectory.collision_scope = ["workpiece_geometry"]
    trajectory.warnings = []
    return trajectory


def test_merge_trajectories_inserts_bridge_waypoints_and_segments() -> None:
    coverage = core.CoverageReport()
    coverage.per_point_covered = [1]
    coverage.global_coverage = 1.0
    first = {
        "theta": [0.0],
        "trajectory": _slice_trajectory([0.0] * 6, (0.0, 0.0, 0.0), travel=5.0),
    }
    second = {
        "theta": [math.pi / 2.0],
        "trajectory": _slice_trajectory([0.4] * 6, (100.0, 0.0, 0.0), travel=7.0),
    }
    park_pose = core.Pose()
    park_pose.position = [30.0, 0.0, 0.0]
    bridge = {
        "waypoints": [
            {"q": [0.1] * 6, "theta": [0.0], "sensor_pose": park_pose},
            {"q": [0.1] * 6, "theta": [math.pi / 2.0], "sensor_pose": park_pose},
        ],
        "segments": [
            {"collision_free": True, "requires_rrt_fallback": False, "diagnostics": []},
            {"collision_free": True, "requires_rrt_fallback": False, "diagnostics": []},
            {"collision_free": True, "requires_rrt_fallback": True, "diagnostics": ["leg"]},
        ],
        "warnings": ["bridge_note: ok"],
        "collision_queries": 12,
    }
    merged = merge_trajectories([first, second], coverage, bridges=[bridge])

    waypoints = list(merged.waypoints)
    segments = list(merged.segments)
    assert len(waypoints) == 4
    assert len(segments) == len(waypoints) - 1
    assert all(bool(w.is_measurement) for w in (waypoints[0], waypoints[3]))
    for waypoint in waypoints[1:3]:
        assert waypoint.is_measurement is False
        assert waypoint.source_pose_index == -1
        assert waypoint.coverage_gain == 0.0
    assert list(waypoints[1].external_axis_values) == [pytest.approx(0.0)]
    assert list(waypoints[2].external_axis_values) == [pytest.approx(math.pi / 2.0)]
    for index, segment in enumerate(segments):
        assert (segment.start_waypoint, segment.end_waypoint) == (index, index + 1)
        assert segment.collision_free is True
    # Rotation segment joins the two park poses (same q, different table angle).
    assert segments[1].max_joint_span_rad == pytest.approx(0.0)
    assert segments[1].cartesian_length_mm == pytest.approx(0.0)
    assert segments[2].requires_rrt_fallback is True
    # Travel: 5 (slice 1) + 30 (to park) + 0 (rotation) + 70 (to slice 2) + 7.
    assert merged.total_travel_mm == pytest.approx(112.0)
    assert merged.waypoints[1].travel_from_prev_mm == pytest.approx(30.0)
    assert merged.waypoints[3].travel_from_prev_mm == pytest.approx(70.0)
    assert merged.valid is True
    assert merged.collision_query_count == 12
    # Bridge sampling invalidates a "complete" proof claim.
    assert merged.collision_proof_status == "partial"
    assert "axis_transition_sweep" in list(merged.collision_sources)
    assert "arm_vs_rotating_workpiece_and_fixture" in list(merged.collision_scope)
    assert "bridge_note: ok" in list(merged.warnings)


def test_merge_marks_missing_bridge_segment_unresolved() -> None:
    coverage = core.CoverageReport()
    coverage.per_point_covered = [1]
    coverage.global_coverage = 1.0
    first = {
        "theta": [0.0],
        "trajectory": _slice_trajectory([0.0] * 6, (0.0, 0.0, 0.0)),
    }
    second = {
        "theta": [math.pi],
        "trajectory": _slice_trajectory([0.4] * 6, (50.0, 0.0, 0.0)),
    }
    bridge = {"waypoints": [], "segments": [{"collision_free": False, "diagnostics": ["blocked"]}]}
    merged = merge_trajectories([first, second], coverage, bridges=[bridge])
    assert merged.valid is False
    segment = list(merged.segments)[0]
    assert segment.collision_free is False
    # Without descriptors every connector is flagged, never silently free.
    merged_missing = merge_trajectories(
        [first, second],
        coverage,
        bridges=[{"waypoints": [], "segments": []}],
    )
    assert merged_missing.valid is False
    missing = list(merged_missing.segments)[0]
    assert missing.collision_free is False
    assert "axis_transition_missing_segment" in list(missing.diagnostics)


# ---------------------------------------------------------------------------
# End-to-end carried-axis planning
# ---------------------------------------------------------------------------


def test_end_to_end_carried_plan_has_verified_transitions(carried_plan) -> None:
    planned = carried_plan.planned
    trajectory = planned["trajectory"]
    waypoints = list(trajectory.waypoints)
    segments = list(trajectory.segments)

    assert trajectory.valid is True
    assert len(segments) == len(waypoints) - 1
    for index, segment in enumerate(segments):
        assert (segment.start_waypoint, segment.end_waypoint) == (index, index + 1)
        assert segment.collision_free is True

    stats = planned["axis_transitions"]
    assert stats["seams"] == 2
    assert stats["safe_seams"] == 2
    assert stats["detour_unresolved"] == 0
    assert stats["collision_queries"] > 0
    assert set(stats["rrt_adaptive"]) == {
        "runs",
        "samples",
        "rejected_samples",
        "max_batch",
        "mean_invalid_sample_rate",
    }

    non_measurement = [w for w in waypoints if not w.is_measurement]
    assert non_measurement, "bridge waypoints must be inserted at the slice seams"
    for waypoint in non_measurement:
        assert waypoint.source_pose_index == -1
        assert waypoint.coverage_gain == 0.0

    # Every seam has a pure-rotation connector: same arm posture, turned table.
    pure_rotation = False
    for segment in segments:
        left = waypoints[int(segment.start_waypoint)]
        right = waypoints[int(segment.end_waypoint)]
        if (
            left.external_axis_values
            and right.external_axis_values
            and abs(
                float(left.external_axis_values[0]) - float(right.external_axis_values[0])
            )
            > 1e-6
            and np.allclose(list(left.q), list(right.q), atol=1e-9)
        ):
            pure_rotation = True
            assert segment.max_joint_span_rad == pytest.approx(0.0)
    assert pure_rotation is True

    assert "axis_transition_sweep" in list(trajectory.collision_sources)
    assert "arm_vs_rotating_workpiece_and_fixture" in list(trajectory.collision_scope)
    assert trajectory.collision_proof_status in {"partial", "approximate"}
    values = {
        round(float(waypoint.external_axis_values[0]), 6)
        for waypoint in waypoints
        if waypoint.external_axis_values
    }
    assert values == {
        0.0,
        round(math.pi, 6),
        round(math.tau, 6),
    }
    assert trajectory.measurement_station_count == 3


def test_end_to_end_unresolved_sweep_invalidates_plan(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        oap._RotationSweep,
        "check_sweep",
        lambda self, *args, **kwargs: (False, -1.0, None),
    )
    planned = cli._plan_core(_args(), _config(tmp_path, [_object_axis()]))
    trajectory = planned["trajectory"]
    assert trajectory.valid is False
    warnings = list(trajectory.warnings)
    assert any(item.startswith("turntable_sweep_unresolved:") for item in warnings)
    blocked = [segment for segment in trajectory.segments if not segment.collision_free]
    assert blocked
    assert all(
        "turntable_sweep_no_safe_retreat" in list(segment.diagnostics)[0]
        for segment in blocked
    )
    stats = planned["axis_transitions"]
    assert stats["seams"] == 2
    assert stats["safe_seams"] == 0


# ---------------------------------------------------------------------------
# Studio replay / visualization guards
# ---------------------------------------------------------------------------


def test_timeline_frame_sync_maps_to_measurement_station_and_turntable() -> None:
    state = SimpleNamespace(
        turntable_enabled=False,
        turntable_angle_deg=0.0,
        station_index=-1,
        station_count=2,
    )
    fake = SimpleNamespace(
        state=state,
        payload={
            "trajectory_payload": {
                "waypoints": [
                    {"is_measurement": True},
                    {"is_measurement": False},
                    {"is_measurement": True},
                ]
            }
        },
        _turntable_geometry_stale=False,
        _refresh_labels=lambda: None,
    )
    studio_view.StudioViewMixin._sync_turntable_from_frame(
        fake, {"external_axis_values": [math.pi / 2.0]}
    )
    assert state.turntable_enabled is True
    assert state.turntable_angle_deg == pytest.approx(90.0)
    assert fake._turntable_geometry_stale is True

    # A bridge (non-measurement) waypoint keeps the preceding station label.
    studio_view.StudioViewMixin._sync_station_from_frame(
        fake, {"waypoint_index": 1}, {}
    )
    assert state.station_index == 0
    studio_view.StudioViewMixin._sync_station_from_frame(
        fake, {"waypoint_index": 2}, {}
    )
    assert state.station_index == 1


def test_visualizer_skips_waypoints_without_pose() -> None:
    assert visualizer._pose_position({"sensor_pose": None}) is None
    assert visualizer._pose_position({"sensor_pose": {}}) is None
    assert visualizer._pose_position(
        {"sensor_pose": {"position_mm": [1.0, 2.0, 3.0]}}
    ) == [1.0, 2.0, 3.0]
