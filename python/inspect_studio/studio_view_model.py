# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``StudioViewModel``: the one plain dictionary the GUI renders (design §10.6).

The view model is the *only* place the ribbon reads plan state, gate state and
playback state from.  It composes two authorities and never re-derives either:

* :class:`inspect_studio.replanning.ReplanController` owns *when* a result is
  current (state machine, dirty domains, generations, export pre-check);
* :class:`inspect_studio.simulation_state.SimulationState` owns *where* the
  playhead is (play/pause/seek/step/speed/loop).

Nothing here evaluates geometry, classification or the export gate: it projects
what the kernel/controller already decided into a JSON-ready dictionary, plus a
``banner`` that says what the operator is allowed to do right now.  A DearPyGui
callback only queues a :meth:`StudioViewModel.dispatch` action; the pump applies
it, so no callback ever walks a scene or runs a planner.

Two deliberately conservative rules:

* a GUI replay is **not** a simulation verdict.  Playback never moves the plan
  to ``SIM_PASSED``; the export gate therefore stays closed with
  ``SIM_NOT_PASSED`` until a real ``validate_simulation_timeline`` result is
  supplied by the host;
* a missing number is reported as ``None``/``classification_available=False``,
  never as a zero that reads like a measurement (the kernel still does not emit
  the three-level classification).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from inspect_studio.config import ConfigError
from inspect_studio.replanning import (
    DirtyDomain,
    PlanState,
    PlanSummary,
    ReplanController,
    TopStatus,
)
from inspect_studio.simulation_state import (
    SPEED_MAX,
    SPEED_MIN,
    SPEED_PRESETS,
    SimulationState,
    ViewMode,
)

__all__ = [
    "BANNER_SEVERITIES",
    "STUDIO_VIEW_SCHEMA_VERSION",
    "StudioViewModel",
    "plan_summary_from_payload",
    "timeline_from_payload",
]

#: Wire version of :meth:`StudioViewModel.to_dict`. 1.1 adds the optional
#: ``diagnostic`` block for the infeasible-plan (diagnostic mode) path.
STUDIO_VIEW_SCHEMA_VERSION = "1.1"

#: Severities the GUI maps to a theme colour.
BANNER_SEVERITIES: Tuple[str, ...] = ("ok", "info", "warn", "error")

#: Top status -> banner severity.  ``PROOF_INCOMPLETE`` is a warning, not an
#: error: the plan is usable, the export is not.
_SEVERITY: Dict[TopStatus, str] = {
    TopStatus.EXPORTABLE: "ok",
    TopStatus.PLANNING: "info",
    TopStatus.NO_PLAN: "warn",
    TopStatus.STALE: "warn",
    TopStatus.PROOF_INCOMPLETE: "warn",
    TopStatus.SIM_FAILED: "error",
}

_HEADLINE: Dict[TopStatus, str] = {
    TopStatus.EXPORTABLE: "规划可导出",
    TopStatus.PLANNING: "规划中…",
    TopStatus.NO_PLAN: "尚无规划",
    TopStatus.STALE: "规划已失效",
    TopStatus.PROOF_INCOMPLETE: "规划可用，碰撞证据不完整",
    TopStatus.SIM_FAILED: "规划可用，仿真未通过",
}

#: One primary action per status.  The banner shows it as a real button so the
#: operator never has to guess that F5 is the only way forward.
_NEXT_ACTION: Dict[TopStatus, Tuple[str, str]] = {
    TopStatus.NO_PLAN: ("准备输入并规划", "replan"),
    TopStatus.PLANNING: ("等待规划完成", ""),
    TopStatus.STALE: ("重新规划并应用", "replan"),
    TopStatus.PROOF_INCOMPLETE: ("查看证明范围", "diagnostics"),
    TopStatus.SIM_FAILED: ("查看仿真失败原因", "simulation"),
    TopStatus.EXPORTABLE: ("导出报告", "export"),
}

_DOMAIN_LABELS: Dict[str, str] = {
    DirtyDomain.SCANNER.value: "Scanner 参数",
    DirtyDomain.TARGET.value: "目标/覆盖要求",
    DirtyDomain.SCENE.value: "工件或工装",
    DirtyDomain.ROBOT.value: "机器人或工具",
    DirtyDomain.TRACKER.value: "Tracker 参数",
    DirtyDomain.PLANNER.value: "规划器参数",
    DirtyDomain.SIMULATION.value: "仿真设置",
    DirtyDomain.EXPORT.value: "导出设置",
}


# ---------------------------------------------------------------------------
# Payload projection
# ---------------------------------------------------------------------------
def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _count(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _number(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if number == number and abs(number) != float("inf") else 0.0


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def plan_summary_from_payload(
    payload: Mapping[str, Any],
    *,
    generation_id: int = 0,
    plan_version: str = "",
) -> PlanSummary:
    """Projects a viewer payload into a :class:`PlanSummary`.

    Only fields the payload actually carries are filled.  The three-level
    classification is *not* re-derived in Python: ``best_count`` and
    ``degraded_count`` stay ``0`` and the view model flags
    ``classification_available=False`` so nothing reads as a measurement that was
    never made.  ``unmeasurable_count`` is the kernel's uncovered-point count,
    which is a real verdict (``per_point_covered``).

    Args:
        payload: Studio viewer payload (``coverage_payload`` /
            ``trajectory_payload`` / ``motion_timing``).
        generation_id: Generation that produced the payload.
        plan_version: Plan version, when the host already assigned one.

    Returns:
        A summary with fail-closed defaults (``proof_status="partial"``).
    """
    coverage = _mapping(payload.get("coverage_payload"))
    trajectory = _mapping(payload.get("trajectory_payload"))
    timing = _mapping(payload.get("motion_timing"))
    fingerprint = _mapping(payload.get("input_fingerprint"))
    heatmap = _mapping(payload.get("heatmap")) or _mapping(coverage.get("heatmap"))
    classification = _mapping(coverage.get("classification"))
    class_counts = _mapping(classification.get("class_counts"))
    covered = coverage.get("per_point_covered")
    if isinstance(heatmap.get("classification"), Sequence):
        classes = [str(item) for item in heatmap.get("classification", ())]
        best_count = sum(item == "best_measurable" for item in classes)
        degraded_count = sum(item == "measurable_degraded" for item in classes)
    else:
        best_count = int(class_counts.get("best_measurable", 0) or 0)
        degraded_count = int(class_counts.get("measurable_degraded", 0) or 0)
    uncovered = (
        sum(1 for item in covered if not item) if isinstance(covered, Sequence) else 0
    )
    waypoints = trajectory.get("waypoints")
    stations = _count(trajectory.get("measurement_station_count")) or (
        len(waypoints) if isinstance(waypoints, Sequence) else 0
    )
    return PlanSummary(
        plan_version=str(_mapping(payload.get("export_gate")).get("plan_version") or plan_version),
        generation_id=int(generation_id),
        fingerprint_digest=str(fingerprint.get("digest") or ""),
        global_coverage=_number(
            heatmap.get("global_coverage", coverage.get("global_coverage"))
        ),
        best_count=best_count,
        degraded_count=degraded_count,
        unmeasurable_count=uncovered,
        path_length_mm=_number(trajectory.get("total_travel_mm")),
        estimated_time_s=_number(timing.get("total_duration_s")),
        station_count=stations,
        collision_hits=0,
        unreachable_count=0,
        # The trajectory JSON does not carry the proof status; "partial" is the
        # only honest default and it keeps the export closed.
        proof_status=str(trajectory.get("collision_proof_status") or "partial"),
        backend_requested=str(coverage.get("backend") or ""),
        backend_effective=str(coverage.get("backend") or ""),
        backend_parity="not_evaluated",
    )


def _native_timeline(payload: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    candidate = payload.get("simulation_timeline") or payload.get("timeline")
    return candidate if isinstance(candidate, Mapping) else None


def _timeline_times(payload: Mapping[str, Any]) -> Optional[Tuple[Tuple[float, ...], Mapping[str, Any]]]:
    timeline = _native_timeline(payload)
    if timeline is None:
        return None
    raw = timeline.get("sample_times_s")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return None
    try:
        times = tuple(float(value) for value in raw)
    except (TypeError, ValueError):
        return None
    if len(times) < 2 or times[0] != 0.0 or any(
        not later > earlier for earlier, later in zip(times, times[1:])
    ):
        return None
    frames = timeline.get("frames")
    if not isinstance(frames, Sequence) or len(frames) != len(times):
        return None
    if any(not isinstance(frame, Mapping) for frame in frames):
        return None
    return times, timeline


def _waypoint_times_from_frames(
    times: Tuple[float, ...],
    timeline: Mapping[str, Any],
    station_count: int,
) -> Tuple[float, ...]:
    """Derives waypoint times from the first frame stamped with each index.

    The kernel simulator stamps every interpolated frame with the waypoint it
    has reached, so the first sample carrying index ``i`` is the moment the
    arm sits on waypoint ``i``.  Accepted only when the indices form the
    complete, strictly increasing ``0..n-1`` sequence (and ``n`` agrees with
    the trajectory's station count when one is known); otherwise ``()`` -- the
    same "no waypoint stepping" answer as before.
    """
    frames = timeline.get("frames")
    if not isinstance(frames, Sequence) or len(frames) != len(times):
        return ()
    first: Dict[int, float] = {}
    for sample_time, frame in zip(times, frames):
        if not isinstance(frame, Mapping):
            return ()
        raw = frame.get("waypoint_index")
        if raw is None:
            continue
        try:
            index = int(raw)
        except (TypeError, ValueError):
            return ()
        if index < 0 or index in first:
            continue
        first[index] = float(sample_time)
    if not first:
        return ()
    count = max(first) + 1
    if len(first) != count:
        return ()
    if station_count and count != station_count:
        return ()
    sequence = tuple(first[index] for index in range(count))
    if sequence[0] != 0.0:
        return ()
    if any(not later > earlier for earlier, later in zip(sequence, sequence[1:])):
        return ()
    if sequence[-1] > times[-1]:
        return ()
    return sequence


def timeline_from_payload(
    payload: Mapping[str, Any],
) -> Tuple[Tuple[float, ...], Tuple[float, ...], str]:
    """Builds the playback timeline of a payload.

    A native ``simulation_timeline`` is authoritative and may contain many
    interpolated frames. Waypoint stepping remains separate and uses motion-law
    waypoint times when present; without them the waypoint stamps carried by
    the timeline frames themselves supply the stepping times. Legacy payloads
    retain their station-based compatibility behavior.

    Args:
        payload: Studio viewer payload.

    Returns:
        ``(sample_times, waypoint_times, time_basis)`` where ``time_basis`` is
        ``"motion_timing"`` or ``"normalized"``.
    """
    native = _timeline_times(payload)
    if native is not None:
        times, timeline = native
        basis = str(timeline.get("time_basis") or "normalized")
        # Waypoint stepping remains an independent cursor. A frame count must
        # never be treated as a station count.
        trajectory = _mapping(payload.get("trajectory_payload"))
        waypoints = trajectory.get("waypoints")
        station_count = len(waypoints) if isinstance(waypoints, Sequence) else 0
        timing = _mapping(payload.get("motion_timing"))
        reported = timing.get("waypoint_times_s")
        if isinstance(reported, Sequence) and len(reported) == station_count:
            try:
                waypoint_times = tuple(float(value) for value in reported)
            except (TypeError, ValueError):
                waypoint_times = ()
            if waypoint_times and waypoint_times[0] == 0.0 and all(
                later > earlier for earlier, later in zip(waypoint_times, waypoint_times[1:])
            ) and waypoint_times[-1] <= times[-1]:
                return times, waypoint_times, basis
        # The kernel simulator publishes no motion_timing block: derive the
        # waypoint times from the frames' own waypoint stamps so the
        # previous/next-waypoint controls are live instead of silently dead.
        return times, _waypoint_times_from_frames(times, timeline, station_count), basis

    trajectory = _mapping(payload.get("trajectory_payload"))
    waypoints = trajectory.get("waypoints")
    stations = _count(trajectory.get("measurement_station_count")) or (
        len(waypoints) if isinstance(waypoints, Sequence) else 0
    )
    if stations <= 1:
        return (0.0,), (0.0,), "normalized"
    timing = _mapping(payload.get("motion_timing"))
    reported = timing.get("waypoint_times_s")
    if isinstance(reported, Sequence) and len(reported) == stations:
        try:
            times = tuple(float(value) for value in reported)
        except (TypeError, ValueError):
            times = ()
        if (
            len(times) == stations
            and times[0] == 0.0
            and all(later > earlier for earlier, later in zip(times, times[1:]))
        ):
            return times, times, "motion_timing"
    normalized = tuple(index / (stations - 1) for index in range(stations))
    return normalized, normalized, "normalized"


# ---------------------------------------------------------------------------
# View model
# ---------------------------------------------------------------------------
class StudioViewModel:
    """§10.6 snapshot plus the dispatch table the ribbon calls.

    Args:
        controller: Plan-state authority.  A fresh controller is created when
            omitted, which starts in ``NO_PLAN``.
        simulation: Playback state.  ``None`` until a payload installs a
            timeline (the panel is then disabled instead of inventing frames).
    """

    def __init__(
        self,
        controller: Optional[ReplanController] = None,
        simulation: Optional[SimulationState] = None,
    ) -> None:
        self._controller = controller if controller is not None else ReplanController()
        self._simulation = simulation
        self._time_basis = "normalized" if simulation is not None else "unavailable"
        self._timeline_digest: Optional[str] = None
        self._pending_generation: Optional[int] = None
        self._host_gate: Optional[Dict[str, Any]] = None
        self._classification_available = False
        # Fail-closed diagnostic context. An infeasible plan may still be put
        # on screen so the operator can inspect it, but it can never become a
        # deliverable result: the gate stays closed while this is populated.
        self._diagnostic: Dict[str, Any] = {}
        #: Evidence summary from the host payload (``simulation_only``,
        #: ``proof_status``, ``calibration_status``, ``unresolved_field_count``).
        #: Empty means "the host supplied no evidence", which the banner reports
        #: as unknown instead of inventing a green ready state.
        self._readiness: Dict[str, Any] = {}

    # -- accessors ---------------------------------------------------------
    @property
    def controller(self) -> ReplanController:
        return self._controller

    @property
    def simulation(self) -> Optional[SimulationState]:
        return self._simulation

    @property
    def time_basis(self) -> str:
        return self._time_basis

    @property
    def has_timeline(self) -> bool:
        return self._simulation is not None

    def install_timeline(self, payload: Mapping[str, Any]) -> bool:
        """Replaces the playback state with the payload's timeline.

        Returns True when a timeline was installed.  A payload with no station
        leaves the panel unavailable rather than showing a fabricated frame.
        """
        times, waypoints, basis = timeline_from_payload(payload)
        native = _timeline_times(payload)
        if len(times) <= 1:
            self._simulation = None
            self._timeline_digest = None
            self._time_basis = "unavailable"
            return False
        frames = list(native[1].get("frames") or ()) if native is not None else None
        self._timeline_digest = (
            str(native[1].get("timeline_digest") or "") if native is not None else None
        )
        self._simulation = SimulationState(
            times, waypoint_times_s=waypoints or None, frames=frames
        )
        self._time_basis = basis
        return True

    def install_readiness(self, payload: Mapping[str, Any]) -> None:
        """Records the host's fail-closed evidence summary.

        ``readiness`` is authored by the CLI from the real config/plan state:
        simulation-only, proof scope, calibration status and the unresolved
        placeholder count.  An absent block leaves the previous summary in
        place rather than fabricating a ready state.
        """
        raw = payload.get("readiness")
        if isinstance(raw, Mapping):
            self._readiness = dict(raw)

    def install_diagnostic(self, payload: Mapping[str, Any]) -> None:
        """Publishes the host's infeasibility evidence for the banner.

        The payload is authored by the CLI from the *real* trajectory verdict;
        nothing is inferred here. An empty/absent block means "no infeasibility
        verdict was supplied", which leaves the normal banner in charge.
        """
        raw = payload.get("plan_diagnostic")
        self._diagnostic = dict(raw) if isinstance(raw, Mapping) else {}

    def seed_plan(self, payload: Mapping[str, Any], *, plan_version: str = "") -> None:
        """Publishes the initial (already rendered) plan without a replan cycle.

        Used once at startup: the scene on screen *is* a plan, so the banner must
        not claim ``NO_PLAN``.  The gate still opens only through
        :meth:`StudioViewModel.set_gate`. An infeasible result is seeded too, but
        with an explicit diagnostic banner and a closed gate.
        """
        self.install_diagnostic(payload)
        self.install_readiness(payload)
        summary = plan_summary_from_payload(payload, plan_version=plan_version)
        if summary.station_count <= 0 and not _mapping(payload.get("coverage_payload")):
            # Nothing was planned (empty payload): staying in NO_PLAN is the
            # truth; publishing a zero-station "ready" plan would not be.
            return
        fingerprint = _mapping(payload.get("input_fingerprint"))
        fingerprint_digest = str(fingerprint.get("digest") or "") or None
        self._controller.set_active_fingerprint(fingerprint_digest)
        generation = self._controller.request_replan(fingerprint_digest)
        self._controller.commit(
            generation,
            snapshot_digest=fingerprint_digest,
            summary=summary,
        )
        classification = _mapping(_mapping(payload.get("coverage_payload")).get("classification"))
        self._classification_available = bool(classification.get("available", False))
        gate = payload.get("export_gate")
        if isinstance(gate, Mapping):
            self.set_gate(gate)
        simulation = _mapping(payload.get("simulation"))
        if simulation.get("status") in {"passed", "failed", "passed_approximate"}:
            self.set_simulation_verdict(
                str(simulation["status"]),
                failures=tuple(simulation.get("failures") or ()),
                timeline_digest=str(simulation.get("timeline_digest") or ""),
            )
        self.install_timeline(payload)

    def set_gate(self, gate: Any) -> None:
        """Records a host-supplied kernel gate decision (``ExportGateDecision``).

        Only an explicit ``allowed=True`` opens the button; anything else is
        reported as blocked with the gate's own reasons.
        """
        if isinstance(gate, Mapping):
            allowed = bool(gate.get("allowed", False))
            reasons = [str(item) for item in (gate.get("blocking_reasons") or [])]
        else:
            allowed = bool(getattr(gate, "allowed", False))
            reasons = [str(item) for item in (getattr(gate, "blocking_reasons", []) or [])]
        self._host_gate = {"allowed": allowed, "blocking_reasons": reasons}
        if reasons:
            self._controller.record_export(blocked=True, reasons=reasons)

    # -- dispatch ----------------------------------------------------------
    def dispatch(self, action: str, **kwargs: Any) -> bool:
        """Applies one queued action; returns True when something changed.

        Unknown actions raise :class:`ConfigError` instead of being ignored: a
        silent no-op hides a wiring mistake until an operator reports that a
        button "does nothing".
        """
        name = str(action)
        if name == "mark_dirty":
            return self._dispatch_dirty(**kwargs)
        if name == "plan_started":
            return self._dispatch_plan_started()
        if name == "plan_applied":
            return self._dispatch_plan_applied(**kwargs)
        if name == "plan_failed":
            return self._dispatch_plan_failed(**kwargs)
        if name == "simulation":
            return self._dispatch_simulation(**kwargs)
        if name == "export_attempt":
            self._controller.record_export(
                blocked=not self.export_enabled(), reasons=self.export_block_reasons()
            )
            return True
        raise ConfigError(f"unknown view-model action {action!r}", field="action")

    def _dispatch_dirty(self, *, domain: Any = DirtyDomain.PLANNER, path: str = "") -> bool:
        if isinstance(domain, DirtyDomain):
            # ``str(DirtyDomain.TARGET)`` is "DirtyDomain.TARGET" on 3.11+, so a
            # plain ``DirtyDomain(str(domain))`` would reject a valid member.
            resolved = domain
        else:
            try:
                resolved = DirtyDomain(str(domain))
            except ValueError:
                raise ConfigError(
                    f"unknown dirty domain {domain!r}", field="domain"
                ) from None
        paths = (str(path),) if path else ()
        return self._controller.mark_dirty(resolved, changed_paths=paths)

    def _dispatch_plan_started(self, *, snapshot_digest: Optional[str] = None, **_: Any) -> bool:
        try:
            generation = self._controller.request_replan(snapshot_digest)
        except ConfigError:
            # PLAN_BUSY: a second submit while one is in flight is refused, and
            # the running generation keeps ownership of the result.
            return False
        self._pending_generation = generation
        return True

    def _dispatch_plan_applied(self, *, payload: Mapping[str, Any], **_: Any) -> bool:
        fingerprint = _mapping(payload.get("input_fingerprint"))
        snapshot_digest = str(fingerprint.get("digest") or "") or None
        generation = self._pending_generation
        if generation is None:
            # A host that never announced the start still gets a truthful
            # capture: open a generation for the replacement snapshot.
            generation = self._controller.request_replan(snapshot_digest)
        self.install_diagnostic(payload)
        self.install_readiness(payload)
        summary = plan_summary_from_payload(payload, generation_id=generation)
        outcome = self._controller.commit(
            generation, snapshot_digest=snapshot_digest, summary=summary
        )
        self._pending_generation = None
        if not outcome.committed:
            self._controller.fail(generation, f"commit rejected: {outcome.reason}")
            return False
        gate = payload.get("export_gate")
        if isinstance(gate, Mapping):
            self.set_gate(gate)
        simulation = _mapping(payload.get("simulation"))
        if simulation.get("status") in {"passed", "failed", "passed_approximate"}:
            self.set_simulation_verdict(
                str(simulation["status"]),
                failures=tuple(simulation.get("failures") or ()),
                timeline_digest=str(simulation.get("timeline_digest") or ""),
            )
        self.install_timeline(payload)
        return True

    def _dispatch_plan_failed(self, *, message: str = "", **_: Any) -> bool:
        generation = self._pending_generation
        self._pending_generation = None
        if generation is None:
            return False
        return self._controller.fail(generation, str(message))

    def _record_simulation_event(
        self, event: str, *, reason: str = "", payload: Optional[Mapping[str, Any]] = None
    ) -> None:
        self._controller.record_event(event, reason=reason, payload=payload)

    def set_simulation_verdict(
        self, status: str, *, failures: Sequence[str] = (), timeline_digest: str = ""
    ) -> bool:
        """Applies an actual validator verdict; replay never calls this path."""
        verdict = str(status)
        if verdict == "passed":
            if self._controller.state == PlanState.PLAN_READY:
                self._controller.transition_simulation(PlanState.SIM_PENDING)
                self._controller.transition_simulation(PlanState.SIM_RUNNING)
            elif self._controller.state == PlanState.SIM_PENDING:
                self._controller.transition_simulation(PlanState.SIM_RUNNING)
            if self._controller.state != PlanState.SIM_RUNNING:
                return False
            self._controller.transition_simulation(
                PlanState.SIM_PASSED,
                reason="validator_passed" + (f":timeline={timeline_digest}" if timeline_digest else ""),
            )
            return True
        if verdict in {"failed", "passed_approximate"}:
            if self._controller.state == PlanState.PLAN_READY:
                self._controller.transition_simulation(PlanState.SIM_PENDING)
                self._controller.transition_simulation(PlanState.SIM_RUNNING)
            elif self._controller.state == PlanState.SIM_PENDING:
                self._controller.transition_simulation(PlanState.SIM_RUNNING)
            if self._controller.state != PlanState.SIM_RUNNING:
                return False
            reason = "approximate_proof" if verdict == "passed_approximate" else "validator_failed"
            if timeline_digest:
                reason += f":timeline={timeline_digest}"
            if failures:
                reason += ":" + ",".join(str(item) for item in failures)
            self._controller.transition_simulation(PlanState.SIM_FAILED, reason=reason)
            return True
        return False

    def _dispatch_simulation(self, *, command: str, value: Any = None) -> bool:
        state = self._simulation
        if state is None:
            return False
        command = str(command)
        if command == "play":
            changed = state.play()
            if changed:
                self._record_simulation_event("SIMULATION_STARTED", payload={"mode": "replay"})
            return changed
        if command == "pause":
            changed = state.pause()
            if changed:
                self._controller.record_simulation_paused()
            return changed
        if command == "toggle":
            if state.playing:
                changed = state.pause()
                if changed:
                    self._controller.record_simulation_paused()
                return changed
            changed = state.play()
            if changed:
                self._record_simulation_event("SIMULATION_STARTED", payload={"mode": "replay"})
            return changed
        if command == "stop":
            state.stop()
            self._controller.record_simulation_paused()
            return True
        if command == "step_forward":
            state.pause()
            cursor = state.step_forward()
            self._controller.record_simulation_seeked(cursor.time_s)
            return True
        if command == "step_backward":
            state.pause()
            cursor = state.step_backward()
            self._controller.record_simulation_seeked(cursor.time_s)
            return True
        if command == "step_waypoint_forward":
            if not state.waypoints_available:
                return False
            state.pause()
            state.step_waypoint_forward()
            return True
        if command == "step_waypoint_backward":
            if not state.waypoints_available:
                return False
            state.pause()
            state.step_waypoint_backward()
            return True
        if command == "seek_fraction":
            time_s = state.seek_fraction(value)
            self._controller.record_simulation_seeked(time_s)
            return True
        if command == "seek_time":
            cursor = state.seek(value)
            self._controller.record_simulation_seeked(cursor.time_s)
            return True
        if command == "speed":
            state.set_speed(value)
            return True
        if command == "loop":
            state.set_loop(bool(value))
            return True
        if command == "view_mode":
            state.set_view_mode(value)
            return True
        if command == "advance":
            state.advance(value)
            return True
        raise ConfigError(f"unknown simulation command {command!r}", field="command")

    # -- state projection --------------------------------------------------
    def _plan_payload(self) -> Dict[str, Any]:
        return self._controller.view_model()

    def _evidence(self) -> Dict[str, Any]:
        """Fail-closed evidence summary the banner always shows.

        ``simulation_only``/``partial``/``unverified`` are the honest defaults
        when the host supplied no readiness block: the absence of evidence must
        never render as a green "ready".
        """
        raw = self._readiness
        gate = self._gate()
        return {
            "simulation_only": bool(raw.get("simulation_only", True)),
            "proof_status": str(raw.get("proof_status") or "partial"),
            "strict_ccd": bool(raw.get("strict_ccd", False)),
            "calibration": str(raw.get("calibration_status") or "unverified"),
            "unresolved": _count(raw.get("unresolved_field_count")),
            "collision_mode": str(raw.get("collision_mode") or ""),
            "export_allowed": bool(gate.get("allowed")),
            "export_reasons": list(gate.get("blocking_reasons") or []),
        }

    def _next_action(self, status: TopStatus) -> Dict[str, str]:
        label, command = _NEXT_ACTION.get(status, ("", ""))
        return {"label": label, "command": command}

    def _gate(self) -> Dict[str, Any]:
        allowed = bool(self._controller.export_allowed())
        reasons = list(self._controller.export_blocking_reasons())
        host = getattr(self, "_host_gate", None)
        if host is not None:
            allowed = allowed and bool(host["allowed"])
            reasons = _unique(reasons + list(host["blocking_reasons"]))
        if bool(self._diagnostic.get("infeasible")):
            # Diagnostic mode is strictly read-only. Even a host that reports
            # an allowed export gate cannot open the button for an infeasible
            # plan: there is no valid result to deliver.
            allowed = False
            reasons = _unique(reasons + ["PLAN_INFEASIBLE"])
        if self._simulation is not None and "SIM_NOT_PASSED" not in reasons and not allowed:
            # The GUI only replays; it never certifies.  Say so explicitly
            # instead of showing an empty reason list.
            reasons = _unique(reasons + ["SIM_NOT_PASSED"])
        return {
            "allowed": allowed,
            "status": "allowed" if allowed else "blocked",
            "blocking_reasons": reasons,
        }

    def _simulation_controls(self) -> Dict[str, Any]:
        state = self._simulation
        if state is None:
            return {
                "available": False,
                "time_basis": "unavailable",
                "frame_count": 0,
                "waypoint_count": 0,
                "playing": False,
                "speed": 1.0,
                "speeds": list(SPEED_PRESETS),
                "speed_range": [SPEED_MIN, SPEED_MAX],
                "loop": False,
                "view_mode": ViewMode.FREE.value,
                "view_modes": [mode.value for mode in ViewMode],
                "degenerate": True,
                "total_time_s": 0.0,
            }
        return {
            "available": True,
            "time_basis": self._time_basis,
            "frame_count": state.frame_count,
            "waypoint_count": len(state.waypoint_times or ()),
            "playing": state.playing,
            "speed": state.speed,
            "speeds": list(SPEED_PRESETS),
            "speed_range": [SPEED_MIN, SPEED_MAX],
            "loop": state.loop,
            "view_mode": state.view_mode.value,
            "view_modes": [mode.value for mode in ViewMode],
            "degenerate": state.degenerate,
            "total_time_s": state.total_time(),
        }

    def _timeline_cursor(self) -> Optional[Dict[str, Any]]:
        if self._simulation is None:
            return None
        state = self._simulation
        cursor = state.cursor
        return {
            "time_s": cursor.time_s,
            "frame_index": cursor.frame_index,
            "frame_count": state.frame_count,
            "progress_fraction": state.progress_fraction(),
            "waypoint_label": state.waypoint_label(),
            "waypoint_index": cursor.waypoint_index,
            "segment_index": cursor.segment_index,
            "timeline_digest": self._timeline_digest,
            "frame": _thaw(state.current_frame),
            "at_end": state.at_end,
        }

    def banner(self) -> Dict[str, Any]:
        """Headline, severity and the reasons behind it.

        Uses the controller's cheap accessors, not ``view_model()``: this runs
        once per frame, and building the audit tail on every frame would cost
        more than the whole 3D repaint it annotates.
        """
        status = self._controller.top_status()
        planning = self._controller.planning
        reasons = self._gate()["blocking_reasons"]
        detail: List[str] = []
        dirty = [domain.value for domain in self._controller.dirty_domains]
        if dirty:
            labels = [_DOMAIN_LABELS.get(item, item) for item in dirty]
            detail.append("已改动：" + "、".join(labels))
        if self._time_basis == "normalized" and self._simulation is not None:
            detail.append("时间轴为归一化基准（未加载运动学时序）")
        if not self._classification_available:
            detail.append("三段分类未由内核提供（classification_available=False）")
        infeasible = bool(self._diagnostic.get("infeasible"))
        if infeasible:
            # The scene on screen is a real planner output, but its verdict was
            # infeasible. Say so instead of pretending a usable plan exists, and
            # quote the planner's own warnings rather than inventing a cause.
            warnings = [str(item) for item in self._diagnostic.get("warnings") or ()]
            detail.insert(0, "诊断模式：仅查看场景，不能导出")
            detail.extend(warnings[:3])
            if len(warnings) > 3:
                detail.append(f"…另有 {len(warnings) - 3} 条规划诊断")
        # While a generation is in flight the *result* is stale by definition,
        # but "规划中" is what the operator needs to read: the old scene is
        # still on screen and must not look like a fresh verdict. A stale edit
        # likewise outranks the old infeasibility verdict; re-planning is the
        # operator's next action in that case.
        if planning:
            severity, text = "info", "规划中…（场景仍为旧结果）"
        elif status == TopStatus.STALE:
            severity, text = "warn", _HEADLINE[status]
        elif infeasible:
            code = str(self._diagnostic.get("code") or "INFEASIBLE")
            severity, text = "error", f"规划不可行（诊断模式：{code}）"
        else:
            severity, text = _SEVERITY.get(status, "warn"), _HEADLINE.get(status, status.value)
        return {
            "severity": severity,
            "text": text,
            "status": status.name,
            "status_label": status.value,
            "planning": planning,
            "detail": detail,
            "blocking_reasons": reasons,
            "next_action": self._next_action(status),
            "evidence": self._evidence(),
        }

    def export_enabled(self) -> bool:
        """True only when the controller *and* a host gate both allow export."""
        return bool(self._gate()["allowed"])

    def export_block_reasons(self) -> List[str]:
        return list(self._gate()["blocking_reasons"])

    # -- snapshots ---------------------------------------------------------
    def hud(self) -> Dict[str, Any]:
        """Cheap per-frame slice: banner, gate, controls and cursor only.

        Every field comes from an accessor that allocates O(1) (plus the audit
        tail's *references*, never a copy of it).
        """
        controller = self._controller
        status = controller.top_status()
        active = controller.active_plan
        return {
            "top_status": status.name,
            "top_status_label": status.value,
            "state": controller.state.value,
            "dirty_domains": [domain.value for domain in controller.dirty_domains],
            "plan_version": active.plan_version if active is not None else None,
            "planning": controller.planning,
            "banner": self.banner(),
            "export_gate": self._gate(),
            "readiness": self._evidence(),
            "simulation_controls": self._simulation_controls(),
            "timeline_cursor": self._timeline_cursor(),
        }

    def to_dict(self) -> Dict[str, Any]:
        """Complete §10.6 view model; JSON-ready for a headless snapshot."""
        plan = self._plan_payload()
        backend = plan.get("backend_status") or {}
        active = plan.get("active_plan_summary")
        if isinstance(active, Mapping):
            active = dict(active)
            active["classification_available"] = self._classification_available
        old = plan.get("old_plan_summary")
        if isinstance(old, Mapping):
            old = dict(old)
            old["classification_available"] = self._classification_available
        return {
            "schema_version": STUDIO_VIEW_SCHEMA_VERSION,
            "top_status": plan["top_status"],
            "top_status_label": plan.get("top_status_label", ""),
            "state": plan["state"],
            "dirty_domains": list(plan.get("dirty_domains") or []),
            "active_plan_summary": active,
            "old_plan_summary": old,
            "comparison": plan.get("comparison"),
            "export_gate": self._gate(),
            "export_enabled": self.export_enabled(),
            "banner": self.banner(),
            "readiness": self._evidence(),
            "simulation_controls": self._simulation_controls(),
            "timeline_cursor": self._timeline_cursor(),
            "backend_status": backend,
            "audit_tail": list(plan.get("audit_tail") or []),
            "plan_version": plan.get("plan_version"),
            "generation_id": plan.get("generation_id"),
            "planning": bool(plan.get("planning")),
            "planning_progress": plan.get("planning_progress") or {},
            "classification_available": self._classification_available,
            "diagnostic": dict(self._diagnostic),
        }


def _unique(items: Sequence[str]) -> List[str]:
    seen: List[str] = []
    for item in items:
        if item and item not in seen:
            seen.append(item)
    return seen
