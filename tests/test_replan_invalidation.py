"""§11.1 / §11.5: replan invalidation, latest-wins commit and the export gate.

Pure Python: no GUI, no planner, no C++ kernel.  Workers are simulated by
calling ``commit``/``fail``/``progress`` directly (and from threads).
"""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import pytest

from inspect_studio.config import ConfigError
from inspect_studio.fingerprint import (
    PlanInputFingerprint,
    build_fingerprint,
    cache_key,
    fingerprint_diff,
)
from inspect_studio.replanning import (
    AUDIT_EVENTS,
    INCOMPLETE_PROOF_STATUSES,
    PLAN_STATUS_ACTIVE,
    PLAN_STATUS_STALE,
    PLAN_STATUS_SUPERSEDED,
    AuditActor,
    AuditEvent,
    CommitOutcome,
    DirtyDomain,
    PlanComparison,
    PlanState,
    PlanSummary,
    ReplanController,
    TopStatus,
    compare_plans,
    is_semantic_change,
)

ALL_DOMAINS = list(DirtyDomain)
LIVE_STATES = [
    PlanState.PLAN_READY,
    PlanState.SIM_PENDING,
    PlanState.SIM_RUNNING,
    PlanState.SIM_PASSED,
    PlanState.SIM_FAILED,
]


def digest(n: int) -> str:
    return "sha256:" + f"{n:064x}"


def summary(**changes: Any) -> PlanSummary:
    base: Dict[str, Any] = dict(global_coverage=0.9, best_count=80, degraded_count=10, station_count=5)
    base.update(changes)
    return PlanSummary(**base)


def same_result(first: PlanSummary, second: PlanSummary) -> bool:
    """Equality ignoring ``status`` (the controller re-stamps it on stale/superseded)."""
    return replace(first, status="") == replace(second, status="")


class FixedClock:
    """Injectable clock: one tick per call, strictly increasing."""

    def __init__(self, start: datetime = datetime(2026, 1, 1, tzinfo=timezone.utc)) -> None:
        self.start = start
        self.ticks = 0

    def __call__(self) -> datetime:
        self.ticks += 1
        return self.start + timedelta(seconds=self.ticks)


def ready_controller(seed: int = 1, **changes: Any) -> ReplanController:
    """A controller with one committed plan in ``PLAN_READY``."""
    controller = ReplanController()
    generation = controller.request_replan(digest(seed))
    outcome = controller.commit(
        generation, snapshot_digest=digest(seed), summary=summary(**changes)
    )
    assert outcome.committed
    return controller


def events_of(controller: ReplanController, name: str) -> List[AuditEvent]:
    return [event for event in controller.audit_events() if event.event == name]


def reach(controller: ReplanController, target: PlanState) -> None:
    """Walks the legal simulation chain from PLAN_READY up to ``target``."""
    if target in (PlanState.PLAN_READY,):
        return
    controller.transition_simulation(PlanState.SIM_PENDING)
    if target == PlanState.SIM_PENDING:
        return
    controller.transition_simulation(PlanState.SIM_RUNNING)
    if target == PlanState.SIM_RUNNING:
        return
    controller.transition_simulation(target)


# ---------------------------------------------------------------------------
# §11.1 state machine
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("domain", ALL_DOMAINS)
def test_every_dirty_domain_triggers_stale(domain: DirtyDomain) -> None:
    controller = ready_controller()
    plan = controller.active_plan
    assert controller.state == PlanState.PLAN_READY
    assert controller.mark_dirty(domain, changed_paths=("sensors.json",), reason="edit")
    assert controller.state == PlanState.STALE
    assert controller.dirty_domains == {domain}
    # The old result stays visible (greyed out by the GUI) and is flagged stale.
    assert same_result(controller.active_plan, plan)
    assert controller.active_plan.status == PLAN_STATUS_STALE
    names = [event.event for event in controller.audit_events()]
    assert names[-2:] == ["CONFIG_CHANGED", "PLAN_INVALIDATED"]
    assert controller.top_status() == TopStatus.STALE
    assert not controller.export_allowed()


@pytest.mark.parametrize("state", LIVE_STATES)
def test_live_states_become_stale_on_semantic_change(state: PlanState) -> None:
    controller = ready_controller()
    reach(controller, state)
    assert controller.mark_dirty(DirtyDomain.SCENE)
    assert controller.state == PlanState.STALE


def test_dirty_without_plan_keeps_no_plan() -> None:
    controller = ReplanController()
    assert not controller.mark_dirty(DirtyDomain.ROBOT)
    assert controller.state == PlanState.NO_PLAN
    assert controller.dirty_domains == {DirtyDomain.ROBOT}
    assert events_of(controller, "CONFIG_CHANGED")
    assert not events_of(controller, "PLAN_INVALIDATED")
    assert controller.top_status() == TopStatus.NO_PLAN


@pytest.mark.parametrize(
    "domain, path",
    [
        (DirtyDomain.SCANNER, "view.camera"),
        (DirtyDomain.SCANNER, "view"),
        (DirtyDomain.SIMULATION, "playback.speed"),
        (DirtyDomain.SIMULATION, "layers.heatmap"),
        (DirtyDomain.SIMULATION, "layers"),
        (DirtyDomain.SIMULATION, "window.size"),
        (DirtyDomain.EXPORT, "window.pos"),
    ],
)
def test_ui_only_paths_are_not_semantic_and_do_not_stale(
    domain: DirtyDomain, path: str
) -> None:
    assert is_semantic_change(domain, path) is False
    assert ReplanController().is_semantic_change(domain, path) is False
    controller = ready_controller()
    # The GUI only reports semantic edits; a UI-only change is not an edit.
    if controller.is_semantic_change(domain, path):
        controller.mark_dirty(domain, changed_paths=(path,))
    assert controller.state == PlanState.PLAN_READY
    assert controller.dirty_domains == set()
    assert controller.top_status() == TopStatus.PROOF_INCOMPLETE  # default proof "partial"


@pytest.mark.parametrize(
    "domain, path",
    [
        (DirtyDomain.SCANNER, "sensors.fov.horizontal_deg"),
        (DirtyDomain.TARGET, "target.coverage_threshold"),
        (DirtyDomain.PLANNER, "seed"),
        (DirtyDomain.SIMULATION, "simulation.collision_policy"),
        (DirtyDomain.ROBOT, "viewport"),  # not a registered UI-only prefix
        (DirtyDomain.SCANNER, None),
        (DirtyDomain.SCANNER, ""),
    ],
)
def test_semantic_paths_are_reported_true(domain: DirtyDomain, path: Optional[str]) -> None:
    assert is_semantic_change(domain, path) is True


def test_unknown_domain_is_treated_as_semantic() -> None:
    assert is_semantic_change("no_such_domain", "view.camera") is True
    with pytest.raises(ConfigError):
        ReplanController().mark_dirty("no_such_domain")


def test_second_replan_request_while_planning_is_rejected() -> None:
    controller = ready_controller()
    controller.mark_dirty(DirtyDomain.SCANNER)
    generation = controller.request_replan(digest(2))
    assert controller.state == PlanState.PLANNING
    with pytest.raises(ConfigError) as info:
        controller.request_replan(digest(3))
    assert str(info.value) == "PLAN_BUSY"
    # The caller must cancel first; only then a new generation may start.
    assert controller.cancel(generation)
    next_generation = controller.request_replan(digest(3))
    assert next_generation == generation + 1


def test_latest_generation_commits_and_old_plan_is_archived() -> None:
    controller = ready_controller(global_coverage=0.5)
    first = controller.active_plan
    controller.mark_dirty(DirtyDomain.SCANNER, fingerprint_digest=digest(2))
    generation = controller.request_replan(digest(2))
    outcome = controller.commit(
        generation, snapshot_digest=digest(2), summary=summary(global_coverage=0.8)
    )
    assert isinstance(outcome, CommitOutcome)
    assert outcome.committed is True and outcome.reason == ""
    assert outcome.generation_id == generation
    assert controller.state == PlanState.PLAN_READY
    assert controller.dirty_domains == set()
    assert controller.active_plan.plan_version == "plan-000002"
    assert controller.active_plan.status == PLAN_STATUS_ACTIVE
    assert controller.active_plan.generation_id == generation
    # Old plan kept for comparison, explicitly archived as superseded.
    assert controller.old_plan is not None
    assert controller.old_plan.plan_version == first.plan_version
    assert controller.old_plan.status == PLAN_STATUS_SUPERSEDED
    assert controller.old_plan.global_coverage == pytest.approx(0.5)
    names = [event.event for event in controller.audit_events()]
    assert names[-2:] == ["OLD_PLAN_SUPERSEDED", "REPLAN_COMPLETED"]


def test_cancelled_generation_result_is_discarded() -> None:
    controller = ready_controller()
    controller.mark_dirty(DirtyDomain.SCANNER, fingerprint_digest=digest(2))
    old = controller.request_replan(digest(2))
    assert controller.cancel(old)
    new = controller.request_replan(digest(2))
    outcome = controller.commit(old, snapshot_digest=digest(2), summary=summary(best_count=1))
    assert outcome.committed is False
    assert outcome.reason == "cancelled"
    discarded = events_of(controller, "STALE_RESULT_DISCARDED")
    assert len(discarded) == 1 and discarded[0].generation_id == old
    assert controller.state == PlanState.PLANNING  # untouched
    assert controller.commit(new, snapshot_digest=digest(2), summary=summary(best_count=2)).committed
    assert controller.active_plan.best_count == 2


def test_superseded_generation_result_is_discarded() -> None:
    controller = ready_controller()
    first = controller.request_replan(digest(2))  # policy-driven replan, nothing dirty
    assert controller.fail(first, "boom")
    second = controller.request_replan(digest(2))
    outcome = controller.commit(first, snapshot_digest=digest(2), summary=summary())
    assert outcome.committed is False
    assert outcome.reason == "superseded_generation"
    assert controller.state == PlanState.PLANNING
    assert controller.commit(second, snapshot_digest=digest(2), summary=summary()).committed
    # A result arriving after the generation finished is discarded as well.
    late = controller.commit(second, snapshot_digest=digest(2), summary=summary())
    assert late.committed is False and late.reason == "no_active_generation"


def test_commit_with_snapshot_digest_mismatch_is_discarded() -> None:
    controller = ready_controller()
    controller.mark_dirty(DirtyDomain.TARGET, fingerprint_digest=digest(2))
    generation = controller.request_replan(digest(2))
    # The worker planned the pre-edit snapshot: must not be committed.
    outcome = controller.commit(generation, snapshot_digest=digest(1), summary=summary())
    assert outcome.committed is False
    assert outcome.reason == "snapshot_mismatch"
    assert events_of(controller, "STALE_RESULT_DISCARDED")
    assert controller.state == PlanState.PLANNING
    assert controller.active_plan.plan_version == "plan-000001"


def test_edit_during_planning_invalidates_the_in_flight_result() -> None:
    controller = ready_controller()
    generation = controller.request_replan(digest(1))
    # Another semantic edit lands while the worker runs (digest not yet rebuilt).
    controller.mark_dirty(DirtyDomain.TRACKER)
    outcome = controller.commit(generation, snapshot_digest=digest(1), summary=summary())
    assert outcome.committed is False
    assert outcome.reason == "snapshot_changed"
    assert controller.state == PlanState.PLANNING
    assert controller.dirty_domains == {DirtyDomain.TRACKER}


@pytest.mark.parametrize("action", ["fail", "cancel"])
def test_fail_and_cancel_keep_the_old_plan(action: str) -> None:
    controller = ready_controller()
    plan = controller.active_plan
    controller.mark_dirty(DirtyDomain.SCENE)
    generation = controller.request_replan(digest(2))
    if action == "fail":
        assert controller.fail(generation, "planner exploded")
    else:
        assert controller.cancel(generation)
    assert controller.state == PlanState.STALE
    assert same_result(controller.active_plan, plan)
    assert controller.active_plan.status == PLAN_STATUS_STALE
    assert controller.old_plan is None
    failed = events_of(controller, "REPLAN_FAILED")
    assert len(failed) == 1
    assert failed[0].reason == ("planner exploded" if action == "fail" else "cancelled")
    assert failed[0].old_state == "planning" and failed[0].new_state == "stale"
    assert not controller.export_allowed()


def test_fail_without_plan_is_replan_failed_and_keeps_no_result() -> None:
    controller = ReplanController()
    generation = controller.request_replan(digest(1))
    assert controller.fail(generation, "no candidates")
    assert controller.state == PlanState.REPLAN_FAILED
    assert controller.active_plan is None
    assert controller.top_status() == TopStatus.NO_PLAN
    # Cancel without plan goes back to NO_PLAN.
    generation = controller.request_replan(digest(1))
    assert controller.cancel(generation)
    assert controller.state == PlanState.NO_PLAN


def test_fail_and_cancel_ignore_stale_generations() -> None:
    controller = ready_controller()
    generation = controller.request_replan(digest(1))
    assert controller.cancel(generation)
    assert not controller.cancel(generation)
    assert not controller.fail(generation, "late")
    assert len(events_of(controller, "REPLAN_FAILED")) == 1
    assert not controller.progress(generation, 0.5)


def test_cancel_restores_the_previous_live_state_when_nothing_is_dirty() -> None:
    controller = ready_controller()
    reach(controller, PlanState.SIM_PASSED)
    generation = controller.request_replan(digest(1))
    assert controller.state == PlanState.PLANNING
    assert controller.cancel(generation)
    assert controller.state == PlanState.SIM_PASSED


# ---------------------------------------------------------------------------
# comparison and top status
# ---------------------------------------------------------------------------
def test_comparison_percentages_and_zero_division() -> None:
    old = summary(
        global_coverage=0.8,
        path_length_mm=0.0,
        estimated_time_s=20.0,
        station_count=5,
        best_count=80,
        degraded_count=10,
        unmeasurable_count=10,
        collision_hits=1,
        unreachable_count=0,
        proof_status="approximate",
        backend_requested="cuda",
        backend_effective="cuda",
        backend_parity="passed",
    )
    new = summary(
        global_coverage=0.9,
        path_length_mm=1200.0,
        estimated_time_s=15.0,
        station_count=6,
        best_count=90,
        degraded_count=5,
        unmeasurable_count=5,
        collision_hits=0,
        unreachable_count=2,
        proof_status="complete",
        backend_requested="cuda",
        backend_effective="cpu",
        backend_parity="failed",
    )
    comparison = compare_plans(old, new)
    assert isinstance(comparison, PlanComparison)
    assert comparison.coverage_delta_pct == pytest.approx(12.5)
    assert comparison.path_length_delta_pct is None  # old value 0 -> no division
    assert comparison.time_delta_pct == pytest.approx(-25.0)
    assert comparison.station_count_delta == 1
    assert comparison.classification_deltas == {"best": 10, "degraded": -5, "unmeasurable": -5}
    assert comparison.collision_hits_delta == -1
    assert comparison.unreachable_delta == 2
    assert comparison.proof_status_change == {"old": "approximate", "new": "complete"}
    assert comparison.backend_change["old"]["effective"] == "cuda"
    assert comparison.backend_change["new"]["effective"] == "cpu"
    assert comparison.changed_domains == (
        "coverage",
        "path_length",
        "time",
        "station_count",
        "best",
        "degraded",
        "unmeasurable",
        "collision_hits",
        "unreachable",
        "proof_status",
        "backend",
    )
    payload = comparison.to_dict()
    assert json.loads(json.dumps(payload))["classification_deltas"]["best"] == 10
    identical = compare_plans(new, new)
    assert identical.changed_domains == () and identical.backend_change is None
    assert identical.proof_status_change is None
    assert identical.coverage_delta_pct == 0


def test_compare_active_vs_old_requires_both_plans() -> None:
    controller = ready_controller(global_coverage=0.5)
    assert controller.compare_active_vs_old() is None
    controller.mark_dirty(DirtyDomain.TARGET, fingerprint_digest=digest(2))
    generation = controller.request_replan(digest(2))
    controller.commit(generation, snapshot_digest=digest(2), summary=summary(global_coverage=0.75))
    comparison = controller.compare_active_vs_old()
    assert comparison is not None
    assert comparison.coverage_delta_pct == pytest.approx(50.0)


def test_top_status_priority() -> None:
    controller = ReplanController()
    assert controller.top_status() == TopStatus.NO_PLAN
    controller = ready_controller()
    assert controller.state == PlanState.PLAN_READY
    # Default proof is "partial": evidence incomplete beats exportable.
    assert controller.top_status() == TopStatus.PROOF_INCOMPLETE
    reach(controller, PlanState.SIM_FAILED)
    assert controller.top_status() == TopStatus.SIM_FAILED  # > PROOF_INCOMPLETE
    controller.mark_dirty(DirtyDomain.PLANNER)
    assert controller.top_status() == TopStatus.STALE  # > SIM_FAILED
    # Planning with a stale plan still shows the stale banner.
    generation = controller.request_replan(digest(2))
    assert controller.state == PlanState.PLANNING
    assert controller.top_status() == TopStatus.STALE
    controller.cancel(generation)
    # Fresh planning with nothing stale shows "planning".
    fresh = ReplanController()
    fresh.request_replan(digest(1))
    assert fresh.top_status() == TopStatus.PLANNING


@pytest.mark.parametrize("proof", sorted(INCOMPLETE_PROOF_STATUSES))
def test_incomplete_proof_blocks_export_even_after_simulation_passes(proof: str) -> None:
    controller = ready_controller(proof_status=proof)
    reach(controller, PlanState.SIM_PASSED)
    assert controller.top_status() == TopStatus.PROOF_INCOMPLETE
    assert not controller.export_allowed()
    assert "PROOF_INCOMPLETE:" + proof in controller.export_blocking_reasons()


def test_export_allowed_only_when_passed_complete_and_clean() -> None:
    controller = ready_controller(proof_status="complete")
    assert controller.top_status() == TopStatus.EXPORTABLE
    assert not controller.export_allowed()  # not simulated yet
    assert "SIM_NOT_PASSED" in controller.export_blocking_reasons()
    reach(controller, PlanState.SIM_PASSED)
    assert controller.export_allowed()
    assert controller.export_blocking_reasons() == []
    controller.mark_dirty(DirtyDomain.EXPORT)
    assert not controller.export_allowed()
    assert controller.export_blocking_reasons() == ["PLAN_STALE", "PLAN_STALE:dirty:export"]


def test_simulation_transitions_are_guarded() -> None:
    controller = ReplanController()
    with pytest.raises(ConfigError) as info:
        controller.transition_simulation(PlanState.SIM_PENDING)
    assert str(info.value) == "INVALID_TRANSITION"
    controller = ready_controller()
    for illegal in (PlanState.SIM_RUNNING, PlanState.SIM_PASSED, PlanState.SIM_FAILED, PlanState.NO_PLAN):
        with pytest.raises(ConfigError) as info:
            controller.transition_simulation(illegal)
        assert str(info.value) == "INVALID_TRANSITION"
    assert controller.transition_simulation(PlanState.SIM_PENDING) == PlanState.SIM_PENDING
    with pytest.raises(ConfigError):
        controller.transition_simulation(PlanState.SIM_PASSED)  # skipping SIM_RUNNING
    controller.transition_simulation(PlanState.SIM_RUNNING)
    with pytest.raises(ConfigError):
        controller.transition_simulation(PlanState.SIM_PENDING)
    with pytest.raises(ConfigError):
        controller.transition_simulation("not_a_state")
    controller.transition_simulation(PlanState.SIM_FAILED)
    assert [event.event for event in controller.audit_events()[-3:]] == [
        "SIMULATION_STARTED",
        "SIMULATION_STARTED",
        "SIMULATION_FAILED",
    ]
    # A stale plan cannot be simulated.
    controller = ready_controller()
    controller.mark_dirty(DirtyDomain.SCANNER)
    with pytest.raises(ConfigError):
        controller.transition_simulation(PlanState.SIM_PENDING)


def test_passed_simulation_is_blocked_by_a_later_edit() -> None:
    controller = ready_controller(proof_status="complete")
    reach(controller, PlanState.SIM_PASSED)
    assert controller.export_allowed()
    controller.mark_dirty(DirtyDomain.ROBOT, reason="URDF changed")
    assert controller.state == PlanState.STALE
    assert not controller.export_allowed()
    with pytest.raises(ConfigError) as info:
        controller.record_export(blocked=False)
    assert str(info.value) == "EXPORT_BLOCKED"
    assert not events_of(controller, "EXPORT_COMPLETED")


def test_export_and_backend_records_are_audited() -> None:
    controller = ready_controller()
    reasons = controller.record_export(blocked=True)
    assert "SIM_NOT_PASSED" in reasons
    blocked = events_of(controller, "EXPORT_BLOCKED")
    assert blocked[-1].payload["reasons"] == reasons
    custom = controller.record_export(blocked=True, reasons=["CALIBRATION_UNVERIFIED"])
    assert custom == ["CALIBRATION_UNVERIFIED"]
    fallback = controller.record_backend_fallback("cuda", "cpu", "GPU_OUT_OF_MEMORY")
    assert fallback.event == "BACKEND_FALLBACK"
    assert fallback.payload == {"from_backend": "cuda", "to_backend": "cpu"}
    parity = controller.record_parity_failed({"kernel": "fov", "mismatch": 3})
    assert parity.event == "PARITY_FAILED"
    assert parity.payload == {"details": {"kernel": "fov", "mismatch": 3}}
    paused = controller.record_event("SIMULATION_PAUSED")
    seeked = controller.record_simulation_seeked(1.25)
    assert seeked.payload == {"time_s": 1.25}
    assert paused.event in AUDIT_EVENTS
    with pytest.raises(ConfigError):
        controller.record_event("NOT_AN_EVENT")
    with pytest.raises(ConfigError):
        AuditEvent(event_id=1, timestamp_utc="2026-01-01T00:00:00Z", actor="user", event="NOPE")
    with pytest.raises(ConfigError):
        controller.record_simulation_seeked(float("nan"))


# ---------------------------------------------------------------------------
# fingerprint (§7.2)
# ---------------------------------------------------------------------------
def test_fingerprint_missing_domains() -> None:
    empty = PlanInputFingerprint()
    assert empty.is_complete() is False
    assert empty.missing_domains() == [
        "scanner_capability",
        "target_spec",
        "sampling",
        "workpiece",
        "cell_environment",
        "robot_tool",
        "tracker",
        "fidelity",
        "planner_version",
        "backend_semantic_version",
        "seed",
    ]
    partial = PlanInputFingerprint(scanner_capability_digest=digest(1), seed=42)
    assert partial.is_complete() is False
    assert "scanner_capability" not in partial.missing_domains()
    assert "seed" not in partial.missing_domains()
    assert len(partial.missing_domains()) == 9
    full = build_fingerprint(
        scanner_capability_digest=digest(1),
        target_spec_digest=digest(2),
        sampling_digest=digest(3),
        workpiece_digest=digest(4),
        cell_environment_digest=digest(5),
        robot_tool_digest=digest(6),
        tracker_digest=digest(7),
        fidelity_digest=digest(8),
        planner_version="planner-1.2.3+abc",
        backend_semantic_version="cpu-ref-v1",
        seed=42,
    )
    assert full.is_complete() is True
    assert full.missing_domains() == []
    assert full.schema_version == "1.0"


def test_fingerprint_serialisation_is_deterministic() -> None:
    kwargs = dict(scanner_capability_digest=digest(1), seed=0)
    first = build_fingerprint(**kwargs)
    second = build_fingerprint(**kwargs)
    assert first == second
    assert first.digest() == second.digest()
    assert first.digest().startswith("sha256:") and len(first.digest()) == 71
    assert list(first.to_dict()) == [
        "schema_version",
        "scanner_capability_digest",
        "target_spec_digest",
        "sampling_digest",
        "workpiece_digest",
        "cell_environment_digest",
        "robot_tool_digest",
        "tracker_digest",
        "fidelity_digest",
        "planner_version",
        "backend_semantic_version",
        "seed",
    ]
    assert first.to_dict()["target_spec_digest"] is None
    assert json.loads(first.canonical_json()) == first.to_dict()
    assert " " not in first.canonical_json()
    # seed 0 is a legitimate value and must not be replaced by a default.
    assert first.seed == 0
    assert build_fingerprint(seed=7).digest() != first.digest()
    changed = dict(kwargs, scanner_capability_digest=digest(2))
    assert build_fingerprint(**changed).digest() != first.digest()


def test_fingerprint_rejects_malformed_digests() -> None:
    with pytest.raises(ConfigError):
        PlanInputFingerprint(scanner_capability_digest="sha256:short")
    with pytest.raises(ConfigError):
        PlanInputFingerprint(scanner_capability_digest="md5:" + "0" * 64)
    with pytest.raises(ConfigError):
        PlanInputFingerprint(scanner_capability_digest=42)
    with pytest.raises(ConfigError):
        PlanInputFingerprint(seed="42")


def test_build_fingerprint_backfills_from_loaded_config() -> None:
    class FakeLoadedConfig:
        effective_file_digests = {"cell": "a" * 64, "robot": "b" * 64, "fidelity": "c" * 64}
        source_file_digests = {"cell": "d" * 64, "robot": "e" * 64, "fidelity": "f" * 64}

        def seed(self) -> int:
            return 11

    config = FakeLoadedConfig()
    fingerprint = build_fingerprint(
        loaded_config=config,
        scanner_capability_digest=digest(1),
        target_spec_digest=digest(2),
        sampling_digest=digest(3),
        workpiece_digest=digest(4),
        tracker_digest=digest(5),
        planner_version="p",
        backend_semantic_version="b",
    )
    # effective digests (after overrides) win over the source file digests.
    assert fingerprint.cell_environment_digest == "sha256:" + "a" * 64
    assert fingerprint.robot_tool_digest == "sha256:" + "b" * 64
    assert fingerprint.fidelity_digest == "sha256:" + "c" * 64
    assert fingerprint.seed == 11
    assert fingerprint.is_complete()
    # Explicit arguments beat the config.
    overridden = build_fingerprint(loaded_config=config, robot_tool_digest=digest(9), seed=0)
    assert overridden.robot_tool_digest == digest(9)
    assert overridden.seed == 0
    # A config without effective digests falls back to the source digests.
    bare = build_fingerprint(loaded_config=type("C", (), {"source_file_digests": {"cell": "1" * 64}})())
    assert bare.cell_environment_digest == "sha256:" + "1" * 64
    assert bare.robot_tool_digest is None and bare.seed is None
    assert build_fingerprint().seed is None


def test_fingerprint_diff_lists_only_changed_domains() -> None:
    old = build_fingerprint(scanner_capability_digest=digest(1), robot_tool_digest=digest(2), seed=1)
    same = build_fingerprint(scanner_capability_digest=digest(1), robot_tool_digest=digest(2), seed=1)
    assert fingerprint_diff(old, same) == []
    new = build_fingerprint(scanner_capability_digest=digest(1), robot_tool_digest=digest(3), seed=1)
    assert fingerprint_diff(old, new) == [
        {"domain": "robot_tool_digest", "old": digest(2), "new": digest(3)}
    ]
    grown = build_fingerprint(
        scanner_capability_digest=digest(1), robot_tool_digest=digest(2), seed=2,
        target_spec_digest=digest(4),
    )
    assert [item["domain"] for item in fingerprint_diff(old, grown)] == [
        "target_spec_digest",
        "seed",
    ]
    assert fingerprint_diff(old, grown)[0] == {
        "domain": "target_spec_digest", "old": None, "new": digest(4)
    }


def test_cache_key_combines_fingerprint_and_policy() -> None:
    fingerprint = build_fingerprint(scanner_capability_digest=digest(1), seed=1)
    key = cache_key(fingerprint, "production")
    assert key.startswith("sha256:") and len(key) == 71
    assert key == cache_key(fingerprint, "production")
    assert key != cache_key(fingerprint, "diagnostic")
    assert key != cache_key(build_fingerprint(scanner_capability_digest=digest(2), seed=1), "production")
    with pytest.raises(ConfigError):
        cache_key(fingerprint, None)


# ---------------------------------------------------------------------------
# audit trail, concurrency, serialisation
# ---------------------------------------------------------------------------
def test_event_ids_are_monotonic_and_timestamps_use_injected_clock() -> None:
    clock = FixedClock()
    controller = ReplanController(actor=AuditActor.CLI, clock=clock)
    controller.mark_dirty(DirtyDomain.SCANNER, old_digest=digest(1), new_digest=digest(2))
    controller.cancel(controller.request_replan(digest(2)))
    events = controller.audit_events()
    ids = [event.event_id for event in events]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    assert ids == list(range(1, len(events) + 1))
    stamps = [event.timestamp_utc for event in events]
    assert stamps == [f"2026-01-01T00:00:0{index}Z" for index in range(1, len(events) + 1)]
    assert all(stamp.endswith("Z") for stamp in stamps)
    assert {event.actor for event in events} == {"cli"}
    changed = events[0]
    assert changed.event == "CONFIG_CHANGED"
    assert changed.old_digest == digest(1) and changed.new_digest == digest(2)
    assert changed.changed_paths == ()
    assert changed.to_dict()["actor"] == "cli"
    restored = ReplanController(clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc))
    restored.mark_dirty(DirtyDomain.SCANNER)
    assert restored.audit_events()[0].timestamp_utc == "2026-01-01T00:00:00Z"


def test_default_clock_is_utc() -> None:
    event = ReplanController().record_event("SIMULATION_PAUSED")
    assert event.timestamp_utc.endswith("Z")
    parsed = datetime.fromisoformat(event.timestamp_utc.replace("Z", "+00:00"))
    assert parsed.tzinfo is not None
    assert abs((datetime.now(timezone.utc) - parsed).total_seconds()) < 60


def test_progress_only_for_current_generation_and_coalesced() -> None:
    controller = ready_controller()
    generation = controller.request_replan(digest(1))
    assert controller.progress(generation, 0.25, "loading")
    assert controller.progress(generation, 0.5)
    assert controller.progress(generation + 1, 0.9) is False
    progress = events_of(controller, "REPLAN_PROGRESS")
    assert len(progress) == 1 and progress[0].payload == {"fraction": 0.5, "message": None}
    assert controller.planning_progress() == {
        "generation_id": generation, "active": True, "fraction": 0.5, "message": None
    }
    with pytest.raises(ConfigError):
        controller.progress(generation, 1.5)
    with pytest.raises(ConfigError):
        controller.progress(generation, float("inf"))


def test_audit_tail_is_bounded_but_history_is_complete() -> None:
    controller = ReplanController()
    generation = controller.request_replan(digest(1))
    for step in range(500):
        controller.record_event("SIMULATION_PAUSED", payload={"step": step})
    assert len(controller.audit_events()) == 501
    assert len(controller.audit_tail) == 200
    assert controller.audit_tail[-1] is controller.audit_events()[-1]
    # Progress updates are coalesced per generation so they never flush the tail.
    for step in range(500):
        assert controller.progress(generation, (step % 100) / 100.0)
    progress = events_of(controller, "REPLAN_PROGRESS")
    assert len(progress) == 1 and progress[0].payload["fraction"] == pytest.approx(0.99)
    assert len(controller.audit_tail) == 200
    view = controller.view_model()
    assert len(view["audit_tail"]) == 200
    assert view["audit_tail"][0]["event_id"] == controller.audit_tail[0].event_id


def test_view_model_shape() -> None:
    controller = ready_controller(global_coverage=0.5)
    controller.mark_dirty(DirtyDomain.TARGET, fingerprint_digest=digest(2))
    generation = controller.request_replan(digest(2))
    controller.commit(generation, snapshot_digest=digest(2), summary=summary(global_coverage=0.75))
    view = controller.view_model()
    for key in (
        "top_status",
        "state",
        "dirty_domains",
        "active_plan_summary",
        "old_plan_summary",
        "comparison",
        "export_gate",
        "backend_status",
        "audit_tail",
    ):
        assert key in view
    # Playback belongs to the view model, not to the plan-state slice.
    assert "simulation_controls" not in view and "timeline_cursor" not in view
    assert view["state"] == "plan_ready"
    assert view["dirty_domains"] == []
    assert view["active_plan_summary"]["global_coverage"] == pytest.approx(0.75)
    assert view["old_plan_summary"]["status"] == PLAN_STATUS_SUPERSEDED
    assert view["comparison"]["coverage_delta_pct"] == pytest.approx(50.0)
    assert view["export_gate"]["allowed"] is False
    assert view["export_gate"]["status"] == "blocked"
    assert "SIM_NOT_PASSED" in view["export_gate"]["blocking_reasons"]
    assert view["backend_status"] == {"requested": "", "effective": "", "parity": ""}
    assert view["audit_tail"][-1]["event"] == "REPLAN_COMPLETED"
    json.dumps(view)  # must be JSON-ready for headless acceptance


def test_to_dict_restore_round_trip_is_json_safe() -> None:
    controller = ready_controller(proof_status="complete")
    reach(controller, PlanState.SIM_RUNNING)
    controller.record_backend_fallback("cuda", "cpu")
    payload = json.loads(json.dumps(controller.to_dict()))
    restored = ReplanController.from_dict(payload, clock=FixedClock())
    assert restored.to_dict() == payload
    assert restored.state == PlanState.SIM_RUNNING
    assert restored.active_plan == controller.active_plan
    assert [event.event for event in restored.audit_events()] == [
        event.event for event in controller.audit_events()
    ]
    assert restored.export_allowed() is False
    # The restored controller keeps numbering where the snapshot left it.
    restored.transition_simulation(PlanState.SIM_PASSED)
    last = restored.audit_events()[-1]
    assert last.event_id == payload["next_event_id"]
    assert restored.export_allowed() is True
    restored.record_export(blocked=False)
    assert restored.audit_events()[-1].event == "EXPORT_COMPLETED"


def test_concurrent_generations_only_latest_commits() -> None:
    controller = ready_controller()
    jobs: List[tuple] = []
    for index in range(3):
        if jobs:
            assert controller.cancel(jobs[-1][0])
        snapshot = digest(10 + index)
        jobs.append((controller.request_replan(snapshot), snapshot))
    start = threading.Barrier(3)
    outcomes: Dict[int, CommitOutcome] = {}

    def worker(generation: int, snapshot: str) -> None:
        start.wait()
        outcomes[generation] = controller.commit(
            generation, snapshot_digest=snapshot, summary=summary(station_count=generation)
        )

    threads = [threading.Thread(target=worker, args=job) for job in jobs]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    latest = jobs[-1][0]
    assert outcomes[latest].committed is True
    assert all(outcomes[generation].committed is False for generation, _snapshot in jobs[:-1])
    assert {outcomes[generation].reason for generation, _snapshot in jobs[:-1]} == {"cancelled"}
    assert controller.state == PlanState.PLAN_READY
    assert controller.active_plan.generation_id == latest
    assert len(events_of(controller, "STALE_RESULT_DISCARDED")) == 2
    ids = [event.event_id for event in controller.audit_events()]
    assert ids == sorted(ids) == list(range(1, len(ids) + 1))


def test_concurrent_progress_and_fail_keep_audit_consistent() -> None:
    controller = ready_controller()
    generation = controller.request_replan(digest(1))
    start = threading.Barrier(9)

    def spam() -> None:
        start.wait()
        for step in range(100):
            controller.progress(generation, (step % 100) / 100.0)
            controller.fail(generation, "late")

    threads = [threading.Thread(target=spam) for _ in range(8)]
    for thread in threads:
        thread.start()
    start.wait()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert len(events_of(controller, "REPLAN_FAILED")) <= 1
    events = controller.audit_events()
    ids = [event.event_id for event in events]
    assert ids == sorted(ids) == list(range(1, len(ids) + 1))
    # Once failed, the generation is closed and later progress is ignored.
    assert not controller.progress(generation, 0.5)
    assert not controller.fail(generation, "again")


# ---------------------------------------------------------------------------
# §7.2/§10.4: the UI pre-check and the kernel gate must not contradict
# ---------------------------------------------------------------------------
def complete_fingerprint(seed: int = 7, *, scanner_digest: Optional[str] = None):
    """A fingerprint with all eight judged domains present (~7.2).

    The kernel refuses to compare *incomplete* fingerprints: treating missing
    domains as equal would let a half-built plan look fresh.  Evidence fixtures
    for an allowed gate must therefore carry all eight, not just a seed.
    """
    return build_fingerprint(
        scanner_capability_digest=scanner_digest or digest(1),
        target_spec_digest=digest(2),
        sampling_digest=digest(3),
        workpiece_digest=digest(4),
        cell_environment_digest=digest(5),
        robot_tool_digest=digest(6),
        tracker_digest=digest(7),
        fidelity_digest=digest(8),
        planner_version="p",
        backend_semantic_version="b",
        seed=seed,
    )


COMPLETE_EVIDENCE: Dict[str, Any] = {
    "result_fingerprint": complete_fingerprint().to_kernel(),
    "simulation_verdict": "passed",
    "scanner_capability_status": "configured",
    "scanner_production_ready": True,
    "calibration_verified": True,
    "backend_parity": "passed",
    "strict_swept_ccd": True,
    "unmodeled_entities": (),
}


def test_controller_state_maps_onto_the_kernel_gate_input() -> None:
    """The bridge reports the controller's own verdict, not a hopeful default."""
    controller = ready_controller(global_coverage=0.8, proof_status="complete")
    gate = controller.export_gate_input()
    assert gate.plan_state == "PLAN_READY"
    assert gate.global_coverage == pytest.approx(0.8)
    assert gate.collision_proof_status == "complete"
    # Unknown evidence stays "not proven": the defaults are the pessimistic side.
    assert gate.simulation_verdict == "not_run"
    assert gate.scanner_capability_status == "legacy_sensors"
    assert gate.calibration_verified is False
    assert gate.backend_parity == "not_evaluated"
    assert list(gate.unmodeled_entities) == []
    # A dirty domain is reported as stale even before a state transition.
    controller.mark_dirty(DirtyDomain.SCANNER)
    assert controller.export_gate_input().plan_state == "STALE"


def test_ui_precheck_never_allows_what_the_kernel_blocks() -> None:
    """Blocking is monotone: the fast UI check is a subset of the kernel's."""
    cases = [
        (PlanState.PLAN_READY, {}),
        (PlanState.SIM_FAILED, {}),
        (PlanState.SIM_PASSED, {"proof_status": "partial"}),
        (PlanState.SIM_PASSED, {"proof_status": "approximate"}),
    ]
    for state, changes in cases:
        controller = ready_controller(**changes)
        reach(controller, state)
        decision = controller.kernel_export_decision(**COMPLETE_EVIDENCE)
        assert decision.allowed is False
        assert not controller.export_allowed()
        # The kernel's own reason list is not empty either.
        assert decision.blocking_reasons


def test_kernel_gate_allows_only_when_controller_and_evidence_agree() -> None:
    """With complete evidence and a simulated, clean plan both layers agree."""
    controller = ready_controller(proof_status="complete", global_coverage=1.0)
    reach(controller, PlanState.SIM_PASSED)
    decision = controller.kernel_export_decision(**COMPLETE_EVIDENCE)
    assert decision.allowed is True, decision.to_json()
    assert controller.export_allowed()


def test_gate_input_accepts_a_real_fingerprint() -> None:
    """A caller holding the run fingerprint gets it compared, not discarded."""
    import inspect_core as core

    fingerprint = complete_fingerprint(7).to_kernel()
    controller = ready_controller(proof_status="complete")
    gate = controller.export_gate_input(
        **{**COMPLETE_EVIDENCE, "result_fingerprint": fingerprint}
    )
    assert gate.current_fingerprint.seed == 7
    assert gate.result_fingerprint.seed == 7
    # A different fingerprint on one side is a stale result for the gate.
    other = complete_fingerprint(7, scanner_digest=digest(99)).to_kernel()
    gate.result_fingerprint = other
    decision = core.evaluate_export_gate(gate)
    assert "plan_stale" in list(decision.blocking_reasons)
