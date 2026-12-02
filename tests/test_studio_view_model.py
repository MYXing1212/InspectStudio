"""§10.6 ``StudioViewModel``: plan/gate/playback projection (pure, no GUI).

These tests pin the three things the ribbon depends on:

1. the banner never over-claims (a GUI replay is not a simulation verdict);
2. a semantic edit always closes the export gate and flips the banner to
   ``STALE`` while the old plan stays visible;
3. the timeline reports its real time basis instead of inventing seconds.
"""

from __future__ import annotations

import json

import pytest

from inspect_studio.config import ConfigError
from inspect_studio.replanning import DirtyDomain, PlanState
from inspect_studio.simulation_state import SimulationState
from inspect_studio.studio_view_model import (
    STUDIO_VIEW_SCHEMA_VERSION,
    StudioViewModel,
    plan_summary_from_payload,
    timeline_from_payload,
)

VIEW_MODEL_KEYS = {
    "top_status",
    "state",
    "dirty_domains",
    "active_plan_summary",
    "old_plan_summary",
    "comparison",
    "export_gate",
    "simulation_controls",
    "timeline_cursor",
    "backend_status",
    "audit_tail",
}


def payload(*, stations: int = 4, timing=None, coverage: float = 0.87) -> dict:
    return {
        "fidelity_level": "mid",
        "coverage_payload": {
            "global_coverage": coverage,
            "per_point_covered": [True] * 8 + [False] * 2,
            "per_point_best_quality": [1.0] * 6 + [0.5] * 2 + [0.0] * 2,
            "backend": "cpu",
        },
        "trajectory_payload": {
            "waypoints": [{} for _ in range(stations)],
            "measurement_station_count": stations,
            "total_travel_mm": 480.0,
        },
        "motion_timing": dict(timing or {}),
    }


def seeded(**kwargs) -> StudioViewModel:
    view = StudioViewModel()
    view.seed_plan(payload(**kwargs))
    return view


# ---------------------------------------------------------------------------
# construction / seeding
# ---------------------------------------------------------------------------
def test_empty_view_model_has_no_plan_and_a_blocked_gate() -> None:
    view = StudioViewModel()
    data = view.to_dict()
    assert VIEW_MODEL_KEYS <= set(data)
    assert data["schema_version"] == STUDIO_VIEW_SCHEMA_VERSION
    assert data["state"] == PlanState.NO_PLAN.value
    assert data["top_status"] == "NO_PLAN"
    assert data["export_gate"]["allowed"] is False
    assert "PLAN_REQUIRED" in data["export_gate"]["blocking_reasons"]
    assert data["banner"]["severity"] == "warn"
    assert data["active_plan_summary"] is None
    assert data["timeline_cursor"] is None
    assert data["simulation_controls"]["available"] is False
    json.dumps(data)


def test_seed_plan_publishes_the_plan_on_screen_without_a_replan() -> None:
    view = seeded()
    data = view.to_dict()
    assert data["state"] == PlanState.PLAN_READY.value
    summary = data["active_plan_summary"]
    assert summary["global_coverage"] == pytest.approx(0.87)
    assert summary["station_count"] == 4
    assert summary["path_length_mm"] == pytest.approx(480.0)
    assert summary["unmeasurable_count"] == 2      # kernel's uncovered points
    # Three-level counts are NOT re-derived in Python.
    assert summary["best_count"] == 0 and summary["degraded_count"] == 0
    assert summary["classification_available"] is False
    assert data["classification_available"] is False
    # Partial proof keeps the export closed and says why.
    assert data["export_gate"]["allowed"] is False
    assert any("PROOF_INCOMPLETE" in reason for reason in data["export_gate"]["blocking_reasons"])


def test_seed_plan_without_stations_stays_no_plan() -> None:
    view = StudioViewModel()
    view.seed_plan({"coverage_payload": {}, "trajectory_payload": {}})
    assert view.to_dict()["state"] == PlanState.NO_PLAN.value


def test_plan_summary_is_projected_from_the_payload_only() -> None:
    summary = plan_summary_from_payload(payload(stations=3), generation_id=7)
    assert summary.generation_id == 7
    assert summary.station_count == 3
    assert summary.proof_status == "partial"          # fail-closed default
    assert summary.backend_requested == "cpu"
    assert summary.backend_parity == "not_evaluated"


# ---------------------------------------------------------------------------
# timeline basis
# ---------------------------------------------------------------------------
def test_timeline_uses_motion_timing_when_it_matches_the_station_count() -> None:
    timing = {"waypoint_times_s": [0.0, 0.4, 1.1, 2.0], "total_duration_s": 2.0}
    times, waypoints, basis = timeline_from_payload(payload(stations=4, timing=timing))
    assert basis == "motion_timing"
    assert times == (0.0, 0.4, 1.1, 2.0)
    assert waypoints == times


def test_timeline_falls_back_to_a_normalised_axis_and_says_so() -> None:
    timing = {"waypoint_times_s": [0.0, 1.0], "total_duration_s": 1.0}  # wrong count
    times, _waypoints, basis = timeline_from_payload(payload(stations=4, timing=timing))
    assert basis == "normalized"
    assert times == (0.0, pytest.approx(1 / 3), pytest.approx(2 / 3), 1.0)
    view = seeded(timing=timing)
    assert view.time_basis == "normalized"
    assert any("归一化" in item for item in view.to_dict()["banner"]["detail"])


def test_timeline_rejects_a_non_monotonic_motion_timing() -> None:
    timing = {"waypoint_times_s": [0.0, 0.9, 0.8, 1.2]}
    _times, _waypoints, basis = timeline_from_payload(payload(stations=4, timing=timing))
    assert basis == "normalized"


def test_native_timeline_keeps_frame_and_waypoint_cursors_distinct() -> None:
    frames = [{"q_rad": [float(index)], "sensor_pose_status": "unknown"} for index in range(9)]
    view = StudioViewModel()
    view.seed_plan(payload(stations=4, timing={"waypoint_times_s": [0.0, 0.3, 0.7, 1.0], "total_duration_s": 1.0}))
    payload_value = payload(
        stations=4,
        timing={"waypoint_times_s": [0.0, 0.3, 0.7, 1.0], "total_duration_s": 1.0},
    )
    payload_value["simulation_timeline"] = {
        "sample_times_s": [index / 8.0 for index in range(9)],
        "frames": frames,
        "time_basis": "complete",
        "timeline_digest": "sha256:" + "d" * 64,
    }
    view.install_timeline(payload_value)
    assert view.simulation.frame_count == 9
    assert view.simulation.waypoint_times == (0.0, 0.3, 0.7, 1.0)
    view.dispatch("simulation", command="seek_fraction", value=0.4)
    cursor = view.to_dict()["timeline_cursor"]
    assert cursor["frame_index"] == 3
    assert cursor["waypoint_index"] == 1
    assert cursor["frame"]["q_rad"] == [3.0]
    events = [item["event"] for item in view.to_dict()["audit_tail"]]
    assert "SIMULATION_SEEKED" in events



def test_semantic_edit_marks_stale_and_blocks_export() -> None:
    view = seeded()
    assert view.dispatch("mark_dirty", domain="target", path="planner.target_coverage") is True
    data = view.to_dict()
    assert data["state"] == PlanState.STALE.value
    assert data["top_status"] == "STALE"
    assert "target" in data["dirty_domains"]
    assert data["banner"]["severity"] == "warn"
    assert any("目标" in item for item in data["banner"]["detail"])
    reasons = data["export_gate"]["blocking_reasons"]
    assert any(reason.startswith("PLAN_STALE") for reason in reasons)
    # The old result stays on screen: stale is not "no plan".
    assert data["active_plan_summary"] is not None


def test_unknown_dirty_domain_is_rejected() -> None:
    view = seeded()
    with pytest.raises(ConfigError):
        view.dispatch("mark_dirty", domain="lighting")


def test_replan_cycle_clears_dirty_and_supersedes_the_old_plan() -> None:
    view = seeded()
    view.dispatch("mark_dirty", domain="planner", path="fidelity.level")
    assert view.dispatch("plan_started") is True
    planning = view.to_dict()
    assert planning["state"] == PlanState.PLANNING.value
    # The result is stale during the replan; the banner says so without ever
    # presenting the old scene as a fresh verdict.
    assert planning["banner"]["severity"] == "info"
    assert planning["banner"]["status"] == "STALE"
    assert "规划中" in planning["banner"]["text"]
    # A second submit while one is in flight is refused, never queued.
    assert view.dispatch("plan_started") is False
    assert view.dispatch("plan_applied", payload=payload(coverage=0.95)) is True
    data = view.to_dict()
    assert data["state"] == PlanState.PLAN_READY.value
    assert data["dirty_domains"] == []
    assert data["active_plan_summary"]["global_coverage"] == pytest.approx(0.95)
    assert data["old_plan_summary"]["global_coverage"] == pytest.approx(0.87)
    assert data["comparison"]["coverage_delta_pct"] == pytest.approx(9.2, abs=0.05)


def test_failed_replan_keeps_the_old_result_and_blocks_export() -> None:
    view = seeded()
    view.dispatch("mark_dirty", domain="robot", path="robot.collision.safety_margin_mm")
    view.dispatch("plan_started")
    assert view.dispatch("plan_failed", message="infeasible") is True
    data = view.to_dict()
    assert data["state"] == PlanState.STALE.value
    assert data["active_plan_summary"] is not None
    assert data["export_gate"]["allowed"] is False


def test_plan_failed_without_a_generation_is_a_no_op() -> None:
    view = seeded()
    assert view.dispatch("plan_failed", message="nothing running") is False


# ---------------------------------------------------------------------------
# playback
# ---------------------------------------------------------------------------
def test_playback_controls_move_the_cursor_only() -> None:
    timing = {"waypoint_times_s": [0.0, 0.5, 1.0, 1.5], "total_duration_s": 1.5}
    view = seeded(stations=4, timing=timing)
    assert view.dispatch("simulation", command="play") is True
    assert view.simulation.playing is True
    assert view.dispatch("simulation", command="advance", value=0.75) is not None
    cursor = view.to_dict()["timeline_cursor"]
    assert cursor["time_s"] == pytest.approx(0.75)
    assert cursor["frame_index"] == 1
    assert view.dispatch("simulation", command="pause") is True
    assert view.simulation.playing is False
    assert view.dispatch("simulation", command="step_waypoint_forward") is True
    assert view.to_dict()["timeline_cursor"]["time_s"] == pytest.approx(1.0)
    assert view.dispatch("simulation", command="stop") is True
    assert view.to_dict()["timeline_cursor"]["frame_index"] == 0


def test_playback_never_claims_a_simulation_verdict() -> None:
    view = seeded()
    view.dispatch("simulation", command="play")
    view.dispatch("simulation", command="advance", value=10.0)
    data = view.to_dict()
    assert data["state"] == PlanState.PLAN_READY.value
    assert data["export_gate"]["allowed"] is False
    assert "SIM_NOT_PASSED" in data["export_gate"]["blocking_reasons"]


def test_speed_seek_loop_and_view_mode() -> None:
    view = seeded()
    assert view.dispatch("simulation", command="speed", value=2.0) is True
    assert view.simulation.speed == 2.0
    with pytest.raises(ConfigError):
        view.dispatch("simulation", command="speed", value=99.0)
    assert view.dispatch("simulation", command="seek_fraction", value=0.5) is True
    assert view.to_dict()["timeline_cursor"]["progress_fraction"] == pytest.approx(0.5)
    assert view.dispatch("simulation", command="loop", value=True) is True
    assert view.simulation.loop is True
    assert view.dispatch("simulation", command="view_mode", value="top") is True
    assert view.to_dict()["simulation_controls"]["view_mode"] == "top"


def test_unknown_action_and_command_raise() -> None:
    view = seeded()
    with pytest.raises(ConfigError):
        view.dispatch("polish_scene")
    with pytest.raises(ConfigError):
        view.dispatch("simulation", command="teleport")


def test_simulation_commands_without_a_timeline_are_refused() -> None:
    view = StudioViewModel()
    assert view.dispatch("simulation", command="play") is False
    assert view.to_dict()["simulation_controls"]["available"] is False


# ---------------------------------------------------------------------------
# gate monotonicity and host decisions
# ---------------------------------------------------------------------------
def test_host_gate_can_never_open_what_the_controller_blocks() -> None:
    view = seeded()

    class Gate:
        allowed = True
        blocking_reasons = []

    view.set_gate(Gate())
    assert view.export_enabled() is False
    assert "SIM_NOT_PASSED" in view.export_block_reasons()


def test_hud_matches_the_full_snapshot() -> None:
    view = seeded()
    view.dispatch("mark_dirty", domain="scanner", path="scanner.type")
    hud = view.hud()
    full = view.to_dict()
    for key in ("top_status", "state", "dirty_domains", "banner", "export_gate",
                "simulation_controls", "timeline_cursor"):
        assert hud[key] == full[key]
    assert hud["banner"]["severity"] == "warn"


def test_export_attempt_is_audited() -> None:
    view = seeded()
    before = len(view.to_dict()["audit_tail"])
    assert view.dispatch("export_attempt") is True
    events = [item["event"] for item in view.to_dict()["audit_tail"]]
    assert len(events) == before + 1
    assert events[-1] == "EXPORT_BLOCKED"


def test_view_model_is_json_round_trippable_with_playback() -> None:
    view = seeded()
    view.dispatch("simulation", command="play")
    view.dispatch("simulation", command="seek_fraction", value=0.25)
    payload_dict = json.loads(json.dumps(view.to_dict()))
    assert payload_dict["timeline_cursor"]["frame_index"] == 0
    assert isinstance(SimulationState, type)
    assert DirtyDomain.TARGET.value == "target"


# ---------------------------------------------------------------------------
# C: infeasible plans open in diagnostic mode, never as deliverables
# ---------------------------------------------------------------------------
def _infeasible_payload() -> dict:
    data = payload(coverage=8.0 / 9.0)
    data["plan_diagnostic"] = {
        "infeasible": True,
        "code": "COVERAGE_SHORTFALL",
        "message": "the achieved coverage is below the configured threshold",
        "warnings": [
            "coverage_shortfall: global_coverage=0.888889 target=1.000000",
            "collision_proof_partial: unmodeled collision entities",
        ],
        "global_coverage": 8.0 / 9.0,
        "target_coverage": 1.0,
        "plan_state": "NO_PLAN",
    }
    return data


def test_infeasible_plan_is_seeded_as_a_diagnostic_not_a_ready_plan() -> None:
    view = StudioViewModel()
    view.seed_plan(_infeasible_payload())
    data = view.to_dict()
    assert data["diagnostic"]["infeasible"] is True
    assert data["diagnostic"]["code"] == "COVERAGE_SHORTFALL"
    banner = data["banner"]
    assert banner["severity"] == "error"
    assert banner["text"] == "规划不可行（诊断模式：COVERAGE_SHORTFALL）"
    assert "诊断模式" in banner["detail"][0]
    assert any("coverage_shortfall" in item for item in banner["detail"])
    # The scene is on screen (timeline installed) but nothing may be exported.
    assert data["timeline_cursor"] is not None
    assert data["export_enabled"] is False
    assert "PLAN_INFEASIBLE" in data["export_gate"]["blocking_reasons"]
    json.dumps(data)


def test_an_allowed_host_gate_cannot_open_an_infeasible_plan() -> None:
    view = StudioViewModel()
    view.seed_plan(_infeasible_payload())
    view.set_gate({"allowed": True, "blocking_reasons": []})
    assert view.export_enabled() is False
    assert "PLAN_INFEASIBLE" in view.export_block_reasons()


def test_a_stale_edit_out_ranks_the_stored_infeasibility_verdict() -> None:
    view = StudioViewModel()
    view.seed_plan(_infeasible_payload())
    view.dispatch("mark_dirty", domain=DirtyDomain.TARGET, path="planner.target_coverage")
    banner = view.banner()
    assert banner["text"] == "规划已失效"
    assert banner["severity"] == "warn"
    assert view.export_enabled() is False


def test_a_feasible_replan_clears_the_diagnostic_block() -> None:
    view = StudioViewModel()
    view.seed_plan(_infeasible_payload())
    assert "PLAN_INFEASIBLE" in view.export_block_reasons()
    view.dispatch("plan_started")
    feasible = payload(coverage=1.0)
    feasible["plan_diagnostic"] = {
        "infeasible": False, "code": "", "warnings": [], "plan_state": "PLAN_READY"
    }
    view.dispatch("plan_applied", payload=feasible)
    data = view.to_dict()
    assert data["diagnostic"]["infeasible"] is False
    assert "PLAN_INFEASIBLE" not in data["export_gate"]["blocking_reasons"]
    assert "规划不可行" not in data["banner"]["text"]
