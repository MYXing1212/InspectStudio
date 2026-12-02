"""Replanning state machine, audit trail and latest-wins commit rules.

Implements the Python half of design doc §7.1–§7.5, §10.5 and §10.6:

* every *semantic* input change invalidates the active plan (``STALE``) while
  keeping the old result on screen;
* a replan runs under a monotonically increasing ``generation_id``; only the
  newest, uncancelled generation computed from the current snapshot may
  commit (latest-wins).  Everything else is discarded and audited;
* the export gate is fail-closed: stale, un-simulated, dirty or
  approximately-proved plans can never be exported.

The module never plans anything and never starts a thread.  The owner runs
the worker on another thread and calls :meth:`ReplanController.commit` /
:meth:`ReplanController.fail` from there; every public method takes a lock so
the state changes are atomic.  No GUI dependency: the view-model returned by
:meth:`ReplanController.view_model` is a plain dictionary.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Deque, Dict, FrozenSet, Iterable, List, Mapping, Optional, Set, Tuple

from inspect_studio.config import ConfigError

__all__ = [
    "AUDIT_EVENTS",
    "INCOMPLETE_PROOF_STATUSES",
    "PLAN_STATUS_ACTIVE",
    "PLAN_STATUS_STALE",
    "PLAN_STATUS_SUPERSEDED",
    "UI_ONLY_PATHS",
    "AuditActor",
    "AuditEvent",
    "CommitOutcome",
    "DirtyDomain",
    "PlanComparison",
    "PlanState",
    "PlanSummary",
    "ReplanController",
    "TopStatus",
    "compare_plans",
    "is_semantic_change",
]

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
class PlanState(str, Enum):
    """Lifecycle of the active plan (§7.3)."""

    NO_PLAN = "no_plan"
    PLANNING = "planning"
    PLAN_READY = "plan_ready"
    SIM_PENDING = "sim_pending"
    SIM_RUNNING = "sim_running"
    SIM_PASSED = "sim_passed"
    SIM_FAILED = "sim_failed"
    STALE = "stale"
    REPLAN_FAILED = "replan_failed"


#: States whose result is still displayed; any input change turns them ``STALE``.
_LIVE_STATES: FrozenSet[PlanState] = frozenset(
    {
        PlanState.PLAN_READY,
        PlanState.SIM_PENDING,
        PlanState.SIM_RUNNING,
        PlanState.SIM_PASSED,
        PlanState.SIM_FAILED,
    }
)


class DirtyDomain(str, Enum):
    """Layered dirty flags (§7.3 ``*_dirty``)."""

    SCANNER = "scanner"
    TARGET = "target"
    SCENE = "scene"
    ROBOT = "robot"
    TRACKER = "tracker"
    PLANNER = "planner"
    SIMULATION = "simulation"
    EXPORT = "export"


class AuditActor(str, Enum):
    """Who caused an event."""

    USER = "user"
    SYSTEM = "system"
    WORKER = "worker"
    CLI = "cli"


class TopStatus(str, Enum):
    """Top-bar status, value is the Chinese label (§7.3 priority order)."""

    PLANNING = "规划中"
    STALE = "规划失效"
    SIM_FAILED = "仿真未通过"
    PROOF_INCOMPLETE = "证据不完整"
    EXPORTABLE = "可导出"
    NO_PLAN = "尚无规划"


#: Event names fixed by §10.6.
AUDIT_EVENTS: FrozenSet[str] = frozenset(
    {
        "CONFIG_CHANGED",
        "PLAN_INVALIDATED",
        "REPLAN_REQUESTED",
        "REPLAN_PROGRESS",
        "REPLAN_COMPLETED",
        "REPLAN_FAILED",
        "OLD_PLAN_SUPERSEDED",
        "SIMULATION_STARTED",
        "SIMULATION_PAUSED",
        "SIMULATION_SEEKED",
        "SIMULATION_FAILED",
        "SIMULATION_PASSED",
        "BACKEND_FALLBACK",
        "PARITY_FAILED",
        "EXPORT_BLOCKED",
        "EXPORT_COMPLETED",
        "STALE_RESULT_DISCARDED",
    }
)

#: ``PlanSummary.status`` values.
PLAN_STATUS_ACTIVE = "active"
PLAN_STATUS_STALE = "stale"
PLAN_STATUS_SUPERSEDED = "superseded"

#: proof_status values that keep export closed (strict swept CCD not done).
INCOMPLETE_PROOF_STATUSES: FrozenSet[str] = frozenset({"approximate", "partial"})

#: Display-only path patterns that never invalidate a plan (§7.1).
_UI_ONLY_PATTERNS: Tuple[str, ...] = ("view.*", "playback.speed", "layers.*", "window.*")

#: Per-domain UI-only paths.  The display-only paths are the same for every
#: domain today; the mapping exists so a domain can grow its own later.
UI_ONLY_PATHS: Dict[DirtyDomain, Tuple[str, ...]] = {
    domain: _UI_ONLY_PATTERNS for domain in DirtyDomain
}


def _path_matches(path: str, pattern: str) -> bool:
    if pattern.endswith(".*"):
        return path == pattern[:-2] or path.startswith(pattern[:-1])
    return path == pattern


def is_semantic_change(domain: Any, path: Optional[str]) -> bool:
    """False only for known display-only paths, otherwise True (fail-closed).

    Callers use this to decide whether :meth:`ReplanController.mark_dirty`
    should be invoked at all; a playhead, layer, camera or window change must
    not touch the plan.
    """
    try:
        resolved = DirtyDomain(domain)
    except ValueError:
        return True
    if path is None:
        return True
    text = str(path).strip()
    if not text:
        return True
    return not any(_path_matches(text, pattern) for pattern in UI_ONLY_PATHS[resolved])


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------
def _iso_utc(value: Any) -> str:
    """UTC ISO-8601 with a ``Z`` suffix for ``datetime`` or string clocks."""
    if isinstance(value, datetime):
        moment = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if isinstance(value, str):
        return value
    raise ConfigError("clock must return a datetime or an ISO-8601 string")


def _finite(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{name} must be a finite number", field=name) from None
    if not math.isfinite(number):
        raise ConfigError(f"{name} must be a finite number", field=name)
    return number


def _count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} must be an int", field=name)
    if value < 0:
        raise ConfigError(f"{name} must be >= 0", field=name)
    return value


def _actor(value: Any) -> AuditActor:
    if isinstance(value, AuditActor):
        return value
    try:
        return AuditActor(str(value))
    except ValueError:
        return AuditActor(str(value).lower())


@dataclass(frozen=True)
class AuditEvent:
    """One audit record; ``to_dict()`` is JSON-ready and deterministic."""

    event_id: int
    timestamp_utc: str
    actor: str
    event: str
    old_state: Optional[str] = None
    new_state: Optional[str] = None
    changed_paths: Tuple[str, ...] = ()
    old_digest: Optional[str] = None
    new_digest: Optional[str] = None
    plan_version: Optional[str] = None
    generation_id: Optional[int] = None
    reason: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.event not in AUDIT_EVENTS:
            raise ConfigError(f"unknown audit event {self.event!r}", field="event")
        object.__setattr__(self, "actor", _actor(self.actor).value)
        object.__setattr__(self, "changed_paths", tuple(str(item) for item in self.changed_paths))
        object.__setattr__(self, "payload", dict(self.payload))

    def to_dict(self) -> Dict[str, Any]:
        data = {item.name: getattr(self, item.name) for item in fields(self)}
        data["changed_paths"] = list(self.changed_paths)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AuditEvent":
        known = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})


@dataclass(frozen=True)
class PlanSummary:
    """Immutable, GUI-facing summary of one plan result."""

    plan_version: str = ""
    generation_id: int = 0
    fingerprint_digest: str = ""
    global_coverage: float = 0.0
    best_count: int = 0
    degraded_count: int = 0
    unmeasurable_count: int = 0
    path_length_mm: float = 0.0
    estimated_time_s: float = 0.0
    station_count: int = 0
    collision_hits: int = 0
    unreachable_count: int = 0
    proof_status: str = "partial"
    backend_requested: str = ""
    backend_effective: str = ""
    backend_parity: str = ""
    status: str = PLAN_STATUS_ACTIVE

    def __post_init__(self) -> None:
        for name in ("global_coverage", "path_length_mm", "estimated_time_s"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        for name in (
            "generation_id",
            "best_count",
            "degraded_count",
            "unmeasurable_count",
            "station_count",
            "collision_hits",
            "unreachable_count",
        ):
            object.__setattr__(self, name, _count(getattr(self, name), name))

    def to_dict(self) -> Dict[str, Any]:
        return {item.name: getattr(self, item.name) for item in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PlanSummary":
        known = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})


def _pct_change(old: float, new: float) -> Optional[float]:
    """Relative change in percent; ``None`` when the old value is 0 (no division by zero)."""
    if old == 0:
        return None
    return (new - old) / old * 100.0


def _changed(old: float, new: float) -> bool:
    return not math.isclose(old, new, rel_tol=0.0, abs_tol=1e-12)


def _backend_triple(summary: PlanSummary) -> Dict[str, str]:
    return {
        "requested": summary.backend_requested,
        "effective": summary.backend_effective,
        "parity": summary.backend_parity,
    }


@dataclass(frozen=True)
class PlanComparison:
    """Item-by-item difference between the superseded plan and the active one."""

    coverage_delta_pct: Optional[float]
    path_length_delta_pct: Optional[float]
    time_delta_pct: Optional[float]
    station_count_delta: int
    classification_deltas: Dict[str, int]
    collision_hits_delta: int
    unreachable_delta: int
    proof_status_change: Optional[Dict[str, Optional[str]]]
    backend_change: Optional[Dict[str, Dict[str, str]]]
    changed_domains: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "coverage_delta_pct": self.coverage_delta_pct,
            "path_length_delta_pct": self.path_length_delta_pct,
            "time_delta_pct": self.time_delta_pct,
            "station_count_delta": self.station_count_delta,
            "classification_deltas": dict(self.classification_deltas),
            "collision_hits_delta": self.collision_hits_delta,
            "unreachable_delta": self.unreachable_delta,
            "proof_status_change": self.proof_status_change,
            "backend_change": self.backend_change,
            "changed_domains": list(self.changed_domains),
        }


def compare_plans(old: PlanSummary, new: PlanSummary) -> PlanComparison:
    """``new`` relative to ``old``; percentages are ``None`` when ``old`` is 0."""
    changed: List[str] = []
    if _changed(old.global_coverage, new.global_coverage):
        changed.append("coverage")
    if _changed(old.path_length_mm, new.path_length_mm):
        changed.append("path_length")
    if _changed(old.estimated_time_s, new.estimated_time_s):
        changed.append("time")
    station_delta = new.station_count - old.station_count
    if station_delta != 0:
        changed.append("station_count")
    classification = {
        "best": new.best_count - old.best_count,
        "degraded": new.degraded_count - old.degraded_count,
        "unmeasurable": new.unmeasurable_count - old.unmeasurable_count,
    }
    changed.extend(name for name, delta in classification.items() if delta != 0)
    collision_delta = new.collision_hits - old.collision_hits
    if collision_delta != 0:
        changed.append("collision_hits")
    unreachable_delta = new.unreachable_count - old.unreachable_count
    if unreachable_delta != 0:
        changed.append("unreachable")
    proof_change: Optional[Dict[str, Optional[str]]] = None
    if old.proof_status != new.proof_status:
        proof_change = {"old": old.proof_status, "new": new.proof_status}
        changed.append("proof_status")
    old_backend = _backend_triple(old)
    new_backend = _backend_triple(new)
    backend_change: Optional[Dict[str, Dict[str, str]]] = None
    if old_backend != new_backend:
        backend_change = {"old": old_backend, "new": new_backend}
        changed.append("backend")
    return PlanComparison(
        coverage_delta_pct=_pct_change(old.global_coverage, new.global_coverage),
        path_length_delta_pct=_pct_change(old.path_length_mm, new.path_length_mm),
        time_delta_pct=_pct_change(old.estimated_time_s, new.estimated_time_s),
        station_count_delta=station_delta,
        classification_deltas=classification,
        collision_hits_delta=collision_delta,
        unreachable_delta=unreachable_delta,
        proof_status_change=proof_change,
        backend_change=backend_change,
        changed_domains=tuple(changed),
    )


@dataclass(frozen=True)
class CommitOutcome:
    """Result of :meth:`ReplanController.commit`; ``reason`` is ``""`` on success."""

    committed: bool = False
    reason: str = ""
    plan_version: Optional[str] = None
    generation_id: Optional[int] = None


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------
#: (from, to) -> audit event for the legal simulation transitions.
_SIMULATION_TRANSITIONS: Dict[Tuple[PlanState, PlanState], str] = {
    (PlanState.PLAN_READY, PlanState.SIM_PENDING): "SIMULATION_STARTED",
    (PlanState.SIM_PENDING, PlanState.SIM_RUNNING): "SIMULATION_STARTED",
    (PlanState.SIM_RUNNING, PlanState.SIM_PASSED): "SIMULATION_PASSED",
    (PlanState.SIM_RUNNING, PlanState.SIM_FAILED): "SIMULATION_FAILED",
}

_DEFAULT_CLOCK: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
_UNSET = object()

#: Controller state -> kernel gate ``plan_state``. The gate's vocabulary is
#: about plan *currency* (NO_PLAN / STALE / PLAN_READY); the simulation phase is
#: reported separately through ``simulation_verdict``. Collapsing the live
#: simulation states here keeps one meaning per field.
_GATE_PLAN_STATES: Dict[PlanState, str] = {
    PlanState.NO_PLAN: "NO_PLAN",
    PlanState.PLANNING: "PLANNING",
    PlanState.PLAN_READY: "PLAN_READY",
    PlanState.SIM_PENDING: "PLAN_READY",
    PlanState.SIM_RUNNING: "PLAN_READY",
    PlanState.SIM_PASSED: "PLAN_READY",
    PlanState.SIM_FAILED: "PLAN_READY",
    PlanState.STALE: "STALE",
    PlanState.REPLAN_FAILED: "STALE",
}


def _kernel() -> Any:
    """Imports ``inspect_core`` lazily.

    The state machine itself is pure Python and must stay usable without the
    extension; only the export decision needs the kernel, and that decision is
    worthless if it is re-implemented in Python.

    Returns:
        The kernel module.

    Raises:
        ConfigError: When the extension is unavailable.
    """
    try:
        import inspect_core as core
    except ImportError as exc:  # pragma: no cover - build without the kernel
        raise ConfigError(
            f"the inspect_core extension is required for the export gate: {exc}",
            field="inspect_core",
        ) from None
    return core


def _placeholder_fingerprint() -> Any:
    """A valid but deliberately empty kernel fingerprint.

    The controller stores one *digest string* as the snapshot identity (see
    :meth:`ReplanController.set_active_fingerprint`); it does not keep the whole
    fingerprint, because the GUI compares identities and the report owns the
    structured form. When the gate is asked for a decision from controller state
    alone, both ``current`` and ``result`` fingerprints are this placeholder:
    equality holds, so the gate does not raise a spurious ``fingerprint_changed``
    while staleness is still decided by the controller, which is the component
    that actually saw the edit. Callers holding a real kernel fingerprint pass it
    as ``result_fingerprint``.

    Returns:
        ``inspect_core.PlanInputFingerprint`` with empty digests (legal: "not
        computed"), valid versions and seed 0.
    """
    core = _kernel()
    fingerprint = core.PlanInputFingerprint()
    fingerprint.planner_version = "controller-state"
    fingerprint.backend_semantic_version = "controller-state"
    fingerprint.seed = 0
    return fingerprint


class ReplanController:
    """Thread-safe replan state machine (no planning, no threads inside).

    All public methods take ``self._lock``; ``progress``/``commit``/``fail``
    are meant to be called from the worker thread, everything else from the
    UI thread.  Attributes are read-only properties; mutate through methods.
    """

    AUDIT_TAIL_MAXLEN = 200

    def __init__(
        self,
        *,
        actor: Any = AuditActor.USER,
        clock: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._actor = _actor(actor)
        self._clock = clock if clock is not None else _DEFAULT_CLOCK
        self._state: PlanState = PlanState.NO_PLAN
        self._dirty: Set[DirtyDomain] = set()
        self._active_plan: Optional[PlanSummary] = None
        self._old_plan: Optional[PlanSummary] = None
        self._active_fingerprint_digest: Optional[str] = None
        self._generation_id: int = 0
        self._generation_active: bool = False
        self._cancelled: Set[int] = set()
        self._resume_state: Optional[PlanState] = None
        # Number of semantic edits so far; compared against the value captured
        # at request time to detect edits made while a worker was running.
        self._edit_seq: int = 0
        self._request_edit_seq: int = 0
        self._progress_fraction: float = 0.0
        self._progress_message: Optional[str] = None
        self._next_event_id: int = 1
        self._next_plan_seq: int = 1
        self._events: List[AuditEvent] = []
        self._tail: Deque[AuditEvent] = deque(maxlen=self.AUDIT_TAIL_MAXLEN)

    # -- read-only properties ---------------------------------------------
    @property
    def state(self) -> PlanState:
        with self._lock:
            return self._state

    @property
    def dirty_domains(self) -> FrozenSet[DirtyDomain]:
        with self._lock:
            return frozenset(self._dirty)

    @property
    def active_plan(self) -> Optional[PlanSummary]:
        with self._lock:
            return self._active_plan

    @property
    def old_plan(self) -> Optional[PlanSummary]:
        with self._lock:
            return self._old_plan

    @property
    def active_fingerprint_digest(self) -> Optional[str]:
        with self._lock:
            return self._active_fingerprint_digest

    @property
    def generation_id(self) -> int:
        """Latest allocated generation (0 before the first replan)."""
        with self._lock:
            return self._generation_id

    @property
    def planning(self) -> bool:
        """True while a replan generation is in flight (second request → PLAN_BUSY)."""
        with self._lock:
            return self._generation_active

    @property
    def actor(self) -> AuditActor:
        return self._actor

    @property
    def audit_tail(self) -> Tuple[AuditEvent, ...]:
        """Bounded (200) most recent audit events, oldest first."""
        with self._lock:
            return tuple(self._tail)

    def audit_events(self) -> List[AuditEvent]:
        """Every audit event since construction / restore, oldest first."""
        with self._lock:
            return list(self._events)

    # -- audit plumbing -----------------------------------------------------
    def _emit(
        self,
        event: str,
        *,
        old_state: Optional[PlanState],
        new_state: Optional[PlanState],
        changed_paths: Iterable[str] = (),
        old_digest: Optional[str] = None,
        new_digest: Optional[str] = None,
        reason: str = "",
        generation_id: Optional[int] = None,
        payload: Optional[Mapping[str, Any]] = None,
        plan_version: Any = _UNSET,
        coalesce: bool = False,
    ) -> AuditEvent:
        # Caller holds the lock.  Progress events replace the previous progress
        # event of the same generation so they never flush the bounded tail.
        if coalesce and self._events:
            last = self._events[-1]
            if last.event == event and last.generation_id == generation_id:
                self._events.pop()
                if self._tail and self._tail[-1] is last:
                    self._tail.pop()
        if plan_version is _UNSET:
            plan_version = self._active_plan.plan_version if self._active_plan else None
        record = AuditEvent(
            event_id=self._next_event_id,
            timestamp_utc=_iso_utc(self._clock()),
            actor=self._actor.value,
            event=event,
            old_state=old_state.value if old_state is not None else None,
            new_state=new_state.value if new_state is not None else None,
            changed_paths=tuple(str(item) for item in changed_paths),
            old_digest=old_digest,
            new_digest=new_digest,
            plan_version=plan_version,
            generation_id=generation_id,
            reason=str(reason),
            payload=dict(payload or {}),
        )
        self._next_event_id += 1
        self._events.append(record)
        self._tail.append(record)
        return record

    @staticmethod
    def _domain(domain: Any) -> DirtyDomain:
        try:
            return DirtyDomain(domain)
        except ValueError:
            raise ConfigError(f"unknown dirty domain {domain!r}", field="domain") from None

    @staticmethod
    def _text_or_none(value: Any, name: str) -> Optional[str]:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ConfigError(f"{name} must be a string or None", field=name)
        return value

    @staticmethod
    def _state_value(value: Any, name: str) -> PlanState:
        try:
            return PlanState(value)
        except ValueError:
            raise ConfigError(f"unknown plan state {value!r}", field=name) from None

    # -- invalidation (§7.1) ------------------------------------------------
    def is_semantic_change(self, domain: Any, path: Optional[str]) -> bool:
        """Convenience wrapper around the module-level :func:`is_semantic_change`."""
        return is_semantic_change(domain, path)

    def set_active_fingerprint(self, digest: Optional[str]) -> None:
        """Records the digest of the *current* (edited) effective input snapshot.

        This is the value every commit is checked against.  Not a state
        transition, so no audit event is written here; the edit itself is
        audited by :meth:`mark_dirty`.
        """
        digest = self._text_or_none(digest, "digest")
        with self._lock:
            self._active_fingerprint_digest = digest

    def mark_dirty(
        self,
        domain: Any,
        *,
        changed_paths: Iterable[str] = (),
        old_digest: Optional[str] = None,
        new_digest: Optional[str] = None,
        reason: str = "",
        fingerprint_digest: Optional[str] = None,
    ) -> bool:
        """Records a semantic input change.

        Writes ``CONFIG_CHANGED`` and, when a plan exists, ``PLAN_INVALIDATED``
        and moves ``PLAN_READY/SIM_*`` to ``STALE`` (old result kept).  With no
        plan the state stays ``NO_PLAN``.  Returns True when a plan was
        invalidated.  ``fingerprint_digest`` atomically updates the current
        snapshot digest (see :meth:`set_active_fingerprint`).

        Only call this for semantic changes, i.e. when :func:`is_semantic_change`
        is True for the edited path.  Display-only changes are not edits.
        """
        resolved = self._domain(domain)
        paths = tuple(str(item) for item in changed_paths)
        old_digest = self._text_or_none(old_digest, "old_digest")
        new_digest = self._text_or_none(new_digest, "new_digest")
        fingerprint_digest = self._text_or_none(fingerprint_digest, "fingerprint_digest")
        with self._lock:
            self._edit_seq += 1
            if fingerprint_digest is not None:
                self._active_fingerprint_digest = fingerprint_digest
            self._emit(
                "CONFIG_CHANGED",
                old_state=self._state,
                new_state=self._state,
                changed_paths=paths,
                old_digest=old_digest,
                new_digest=new_digest,
                reason=reason,
            )
            self._dirty.add(resolved)
            invalidated = False
            if self._active_plan is not None:
                previous = self._state
                self._active_plan = replace(self._active_plan, status=PLAN_STATUS_STALE)
                if previous in _LIVE_STATES:
                    self._state = PlanState.STALE
                    invalidated = True
                self._emit(
                    "PLAN_INVALIDATED",
                    old_state=previous,
                    new_state=self._state,
                    changed_paths=paths,
                    old_digest=old_digest,
                    new_digest=new_digest,
                    reason=reason or f"{resolved.value}_dirty",
                )
            return invalidated

    # -- replan generation (§7.5) -------------------------------------------
    def request_replan(self, snapshot_digest: Optional[str]) -> int:
        """Starts a new generation for ``snapshot_digest``.

        The state becomes ``PLANNING``.  Raises ``ConfigError("PLAN_BUSY")``
        while another generation is in flight (§7.4): cancel it first.
        """
        snapshot_digest = self._text_or_none(snapshot_digest, "snapshot_digest")
        with self._lock:
            if self._generation_active:
                raise ConfigError("PLAN_BUSY", field="generation_id")
            self._generation_id += 1
            self._generation_active = True
            self._resume_state = self._state
            self._request_edit_seq = self._edit_seq
            self._progress_fraction = 0.0
            self._progress_message = None
            if snapshot_digest is not None:
                self._active_fingerprint_digest = snapshot_digest
            previous = self._state
            self._state = PlanState.PLANNING
            self._emit(
                "REPLAN_REQUESTED",
                old_state=previous,
                new_state=PlanState.PLANNING,
                new_digest=snapshot_digest,
                generation_id=self._generation_id,
            )
            return self._generation_id

    def _is_current(self, generation_id: Any) -> bool:
        # Caller holds the lock.
        return self._generation_active and generation_id == self._generation_id

    def progress(self, generation_id: int, fraction: Any, message: Optional[str] = None) -> bool:
        """Records progress for the current generation only; returns False if ignored."""
        value = _finite(fraction, "fraction")
        if not 0.0 <= value <= 1.0:
            raise ConfigError("fraction must be within [0, 1]", field="fraction")
        with self._lock:
            if not self._is_current(generation_id):
                return False
            self._progress_fraction = value
            self._progress_message = None if message is None else str(message)
            self._emit(
                "REPLAN_PROGRESS",
                old_state=self._state,
                new_state=self._state,
                generation_id=self._generation_id,
                payload={"fraction": value, "message": self._progress_message},
                coalesce=True,
            )
            return True

    def commit(
        self,
        generation_id: int,
        *,
        snapshot_digest: Optional[str],
        summary: PlanSummary,
    ) -> CommitOutcome:
        """Latest-wins commit of a worker result.

        Checked under one lock: the generation is still the newest and not
        cancelled, ``snapshot_digest`` equals the current effective digest and
        no edit happened since the request.  Any failure discards the result
        with ``STALE_RESULT_DISCARDED``.  On success the previous active plan
        is archived as ``superseded``, dirty flags are cleared and the state
        becomes ``PLAN_READY``.
        """
        snapshot_digest = self._text_or_none(snapshot_digest, "snapshot_digest")
        if not isinstance(summary, PlanSummary):
            raise ConfigError("summary must be a PlanSummary", field="summary")
        with self._lock:
            reason = ""
            if generation_id in self._cancelled:
                reason = "cancelled"
            elif not self._generation_active:
                reason = "no_active_generation"
            elif generation_id != self._generation_id:
                reason = "superseded_generation"
            elif snapshot_digest != self._active_fingerprint_digest:
                reason = "snapshot_mismatch"
            elif self._edit_seq != self._request_edit_seq:
                reason = "snapshot_changed"
            if reason:
                self._emit(
                    "STALE_RESULT_DISCARDED",
                    old_state=self._state,
                    new_state=self._state,
                    new_digest=snapshot_digest,
                    generation_id=generation_id,
                    reason=reason,
                )
                return CommitOutcome(committed=False, reason=reason, generation_id=generation_id)

            plan_version = summary.plan_version
            if not plan_version:
                plan_version = f"plan-{self._next_plan_seq:06d}"
                self._next_plan_seq += 1
            new_plan = replace(
                summary,
                plan_version=plan_version,
                generation_id=generation_id,
                fingerprint_digest=summary.fingerprint_digest or snapshot_digest or "",
                status=PLAN_STATUS_ACTIVE,
            )
            superseded = self._active_plan
            previous = self._state
            if superseded is not None:
                self._old_plan = replace(superseded, status=PLAN_STATUS_SUPERSEDED)
                self._emit(
                    "OLD_PLAN_SUPERSEDED",
                    old_state=previous,
                    new_state=previous,
                    old_digest=superseded.fingerprint_digest or None,
                    new_digest=new_plan.fingerprint_digest or None,
                    plan_version=superseded.plan_version or None,
                    payload={"old_plan_version": superseded.plan_version},
                )
            self._active_plan = new_plan
            self._dirty.clear()
            self._generation_active = False
            self._resume_state = None
            self._progress_fraction = 1.0
            self._progress_message = None
            self._state = PlanState.PLAN_READY
            self._emit(
                "REPLAN_COMPLETED",
                old_state=previous,
                new_state=PlanState.PLAN_READY,
                new_digest=new_plan.fingerprint_digest or None,
                generation_id=generation_id,
                payload={"summary": new_plan.to_dict()},
            )
            return CommitOutcome(
                committed=True,
                reason="",
                plan_version=plan_version,
                generation_id=generation_id,
            )

    def fail(self, generation_id: int, message: str = "") -> bool:
        """Marks the current generation failed; stale generations are dropped.

        Keeps the old result untouched: the state becomes ``STALE`` when a plan
        exists, ``REPLAN_FAILED`` otherwise.  Returns True when handled.
        """
        with self._lock:
            if not self._is_current(generation_id):
                return False
            self._generation_active = False
            self._resume_state = None
            self._progress_fraction = 0.0
            self._progress_message = None
            previous = self._state
            if self._active_plan is not None:
                self._active_plan = replace(self._active_plan, status=PLAN_STATUS_STALE)
                self._state = PlanState.STALE
            else:
                self._state = PlanState.REPLAN_FAILED
            self._emit(
                "REPLAN_FAILED",
                old_state=previous,
                new_state=self._state,
                generation_id=generation_id,
                reason=message,
            )
            return True

    def cancel(self, generation_id: int) -> bool:
        """Cancels the current generation; the old result is never modified.

        Restores the state that was active before :meth:`request_replan`,
        downgraded to ``STALE`` when edits happened in the meantime.  Audited
        as ``REPLAN_FAILED`` with reason ``cancelled``.  Non-current
        generations are ignored (returns False).
        """
        with self._lock:
            if not self._is_current(generation_id):
                return False
            self._generation_active = False
            self._cancelled.add(generation_id)
            self._progress_fraction = 0.0
            self._progress_message = None
            previous = self._state
            self._state = self._state_after_cancel()
            self._resume_state = None
            self._emit(
                "REPLAN_FAILED",
                old_state=previous,
                new_state=self._state,
                generation_id=generation_id,
                reason="cancelled",
            )
            return True

    def _state_after_cancel(self) -> PlanState:
        # Caller holds the lock.
        if self._active_plan is None:
            return PlanState.NO_PLAN
        if self._dirty or self._resume_state in (PlanState.STALE, PlanState.REPLAN_FAILED):
            return PlanState.STALE
        if self._resume_state in _LIVE_STATES:
            return self._resume_state
        return PlanState.PLAN_READY

    # -- simulation gate (§7.3) ---------------------------------------------
    def transition_simulation(self, new_state: Any, *, reason: str = "") -> PlanState:
        """Moves along ``PLAN_READY→SIM_PENDING→SIM_RUNNING→SIM_PASSED/SIM_FAILED``.

        Anything else raises ``ConfigError("INVALID_TRANSITION")``.  A plan
        must be active and not dirty, so a stale plan can never be simulated.
        """
        target = self._state_value(new_state, "new_state")
        with self._lock:
            event = _SIMULATION_TRANSITIONS.get((self._state, target))
            if event is None or self._active_plan is None or self._dirty:
                raise ConfigError("INVALID_TRANSITION", field="new_state")
            previous = self._state
            self._state = target
            self._emit(event, old_state=previous, new_state=target, reason=reason)
            return target

    def record_event(
        self,
        event: str,
        *,
        reason: str = "",
        payload: Optional[Mapping[str, Any]] = None,
    ) -> AuditEvent:
        """Writes a non-transition audit event (e.g. ``SIMULATION_PAUSED``/``SEEKED``)."""
        if event not in AUDIT_EVENTS:
            raise ConfigError(f"unknown audit event {event!r}", field="event")
        with self._lock:
            return self._emit(
                event,
                old_state=self._state,
                new_state=self._state,
                reason=reason,
                payload=payload,
            )

    def record_simulation_paused(self) -> AuditEvent:
        with self._lock:
            return self._emit("SIMULATION_PAUSED", old_state=self._state, new_state=self._state)

    def record_simulation_seeked(self, time_s: Any) -> AuditEvent:
        with self._lock:
            return self._emit(
                "SIMULATION_SEEKED",
                old_state=self._state,
                new_state=self._state,
                payload={"time_s": _finite(time_s, "time_s")},
            )

    def record_backend_fallback(
        self, from_backend: str, to_backend: str, reason: str = ""
    ) -> AuditEvent:
        """Audits a backend fallback (e.g. GPU→CPU) for the current generation."""
        with self._lock:
            return self._emit(
                "BACKEND_FALLBACK",
                old_state=self._state,
                new_state=self._state,
                generation_id=self._generation_id,
                reason=reason,
                payload={"from_backend": str(from_backend), "to_backend": str(to_backend)},
            )

    def record_parity_failed(self, details: Any = "") -> AuditEvent:
        """Audits ``PARITY_FAILED``; discarding the GPU result is the caller's job."""
        with self._lock:
            payload_details: Any = dict(details) if isinstance(details, Mapping) else details
            return self._emit(
                "PARITY_FAILED",
                old_state=self._state,
                new_state=self._state,
                generation_id=self._generation_id,
                reason="BACKEND_PARITY_FAILED",
                payload={"details": payload_details},
            )

    def record_export(self, blocked: bool, reasons: Iterable[str] = ()) -> List[str]:
        """Audits ``EXPORT_BLOCKED`` / ``EXPORT_COMPLETED`` and enforces the gate.

        ``blocked=True`` records the given reasons (or the current blocking
        list).  ``blocked=False`` is only accepted while :meth:`export_allowed`
        is True; otherwise ``ConfigError("EXPORT_BLOCKED")`` is raised and
        nothing is recorded, so export cannot bypass a stale plan.
        """
        reason_list = [str(item) for item in reasons]
        with self._lock:
            if blocked:
                reason_list = reason_list or self._export_reasons_locked()
                self._emit(
                    "EXPORT_BLOCKED",
                    old_state=self._state,
                    new_state=self._state,
                    payload={"reasons": list(reason_list)},
                )
                return reason_list
            if not self._export_allowed_locked():
                raise ConfigError("EXPORT_BLOCKED", field="export")
            self._emit(
                "EXPORT_COMPLETED",
                old_state=self._state,
                new_state=self._state,
                payload={"reasons": []},
            )
            return []

    # -- derived views -------------------------------------------------------
    def _plan_incomplete_proof(self) -> bool:
        # Caller holds the lock.
        return self._active_plan is not None and (
            self._active_plan.proof_status in INCOMPLETE_PROOF_STATUSES
        )

    def _top_status_locked(self) -> TopStatus:
        # Priority (§7.3): 规划失效 > 仿真未通过 > 证据不完整 > 可导出.
        if self._active_plan is not None and (
            self._state in (PlanState.STALE, PlanState.REPLAN_FAILED) or self._dirty
        ):
            return TopStatus.STALE
        if self._state == PlanState.PLANNING:
            return TopStatus.PLANNING
        if self._active_plan is None:
            return TopStatus.NO_PLAN
        if self._state == PlanState.SIM_FAILED:
            return TopStatus.SIM_FAILED
        if self._plan_incomplete_proof():
            return TopStatus.PROOF_INCOMPLETE
        return TopStatus.EXPORTABLE

    def top_status(self) -> TopStatus:
        with self._lock:
            return self._top_status_locked()

    def _export_reasons_locked(self) -> List[str]:
        reasons: List[str] = []
        if self._state == PlanState.NO_PLAN or self._active_plan is None:
            reasons.append("PLAN_REQUIRED")
        if self._state in (PlanState.STALE, PlanState.REPLAN_FAILED):
            reasons.append("PLAN_STALE")
        if self._dirty:
            dirty = ",".join(domain.value for domain in DirtyDomain if domain in self._dirty)
            reasons.append(f"PLAN_STALE:dirty:{dirty}")
        if self._state == PlanState.PLANNING:
            reasons.append("PLAN_BUSY")
        if self._state == PlanState.SIM_FAILED:
            reasons.append("SIMULATION_FAILED")
        elif self._state in (PlanState.PLAN_READY, PlanState.SIM_PENDING, PlanState.SIM_RUNNING):
            reasons.append("SIM_NOT_PASSED")
        if self._plan_incomplete_proof():
            reasons.append(f"PROOF_INCOMPLETE:{self._active_plan.proof_status}")
        return reasons

    def export_blocking_reasons(self) -> List[str]:
        """Machine-readable reasons (built from §10.5 codes) that keep export closed."""
        with self._lock:
            return self._export_reasons_locked()

    def export_gate_input(
        self,
        *,
        simulation_verdict: str = "not_run",
        scanner_capability_status: str = "legacy_sensors",
        scanner_production_ready: bool = False,
        calibration_verified: bool = False,
        backend_parity: str = "not_evaluated",
        strict_swept_ccd: bool = False,
        unmodeled_entities: Iterable[str] = (),
        coverage_threshold: float = 1.0,
        result_fingerprint: Any = _UNSET,
    ) -> Any:
        """Builds the kernel ``ExportGateInput`` for the current controller state.

        The state machine owns *when* a result is current; the kernel owns *what
        counts as a deliverable proof*. This method is the single place the two
        meet, so a GUI export decision and a report's ``export_gate`` section are
        computed from the same evidence in the same shape.

        Nothing is invented here: an argument left at its default means "this
        run has that evidence missing", which the gate reports as a blocking
        reason rather than passing.

        Args:
            simulation_verdict: ``passed`` / ``passed_approximate`` / ``failed``
                / ``not_run`` as reported by the simulation stage.
            scanner_capability_status: Kernel ``CapabilityStatus`` string.
            scanner_production_ready: ``is_scanner_production_ready`` result.
            calibration_verified: Real calibration evidence exists.
            backend_parity: ``passed`` / ``failed`` / ``not_evaluated``.
            strict_swept_ccd: Continuous collision proof was performed.
            unmodeled_entities: Entities excluded from the collision model.
            result_fingerprint: Kernel fingerprint the result was built from;
                defaults to the controller's active fingerprint digest
                (a fingerprint whose digests are empty, because the digest is
                the comparison key here).

        Returns:
            ``inspect_core.ExportGateInput``.

        Raises:
            ConfigError: When the kernel extension is unavailable.
        """
        core = _kernel()
        with self._lock:
            plan = self._active_plan
            state = self._state
            digest = self._active_fingerprint_digest or ""
            dirty = bool(self._dirty)
            plan_version = plan.plan_version if plan is not None else ""
            coverage = plan.global_coverage if plan is not None else 0.0
            proof_status = plan.proof_status if plan is not None else "partial"

        gate = core.ExportGateInput()
        if result_fingerprint is _UNSET:
            result_fingerprint = _placeholder_fingerprint()
        gate.current_fingerprint = result_fingerprint
        gate.result_fingerprint = result_fingerprint
        # A dirty domain is a stale result even if no edit has reached the state
        # machine yet. Otherwise the gate asks one question only - "is the plan
        # current?" - so every live simulation phase maps to PLAN_READY; the
        # simulation phase itself travels in ``simulation_verdict`` and must not
        # be smuggled into the plan state.
        gate.plan_state = "STALE" if dirty else _GATE_PLAN_STATES[state]
        gate.plan_version = plan_version
        gate.simulation_verdict = str(simulation_verdict)
        gate.global_coverage = float(coverage)
        gate.coverage_threshold = float(coverage_threshold)
        gate.collision_proof_status = str(proof_status)
        gate.strict_swept_ccd = bool(strict_swept_ccd)
        gate.unmodeled_entities = [str(item) for item in unmodeled_entities]
        gate.scanner_capability_status = str(scanner_capability_status)
        gate.scanner_production_ready = bool(scanner_production_ready)
        gate.backend_parity = str(backend_parity)
        gate.calibration_verified = bool(calibration_verified)
        return gate

    def kernel_export_decision(self, **evidence: Any) -> Any:
        """The authoritative export decision, evaluated by the kernel gate.

        ``export_allowed`` is the fast UI pre-check; this is the decision that
        decides whether bytes may leave the tool. The two can never contradict
        each other in the dangerous direction: whenever the UI pre-check blocks,
        the kernel gate blocks too (asserted in
        ``tests/test_export_gate.py::test_ui_precheck_never_allows_what_the_kernel_blocks``).

        Args:
            **evidence: Keyword arguments of :meth:`export_gate_input`.

        Returns:
            ``inspect_core.ExportGateDecision``.
        """
        return _kernel().evaluate_export_gate(self.export_gate_input(**evidence))

    def _export_allowed_locked(self) -> bool:
        return (
            self._top_status_locked() == TopStatus.EXPORTABLE
            and self._state == PlanState.SIM_PASSED
            and not self._dirty
        )

    def export_allowed(self) -> bool:
        """``top_status == EXPORTABLE and state == SIM_PASSED and no dirty domain``."""
        with self._lock:
            return self._export_allowed_locked()

    def compare_active_vs_old(self) -> Optional[PlanComparison]:
        """Active plan relative to the superseded one, or ``None`` without both."""
        with self._lock:
            if self._active_plan is None or self._old_plan is None:
                return None
            return compare_plans(self._old_plan, self._active_plan)

    def planning_progress(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "generation_id": self._generation_id,
                "active": self._generation_active,
                "fraction": self._progress_fraction,
                "message": self._progress_message,
            }

    def view_model(self) -> Dict[str, Any]:
        """Plan/gate slice of the §10.6 view model; safe for a render thread.

        Simulation fields are deliberately absent: playback lives in
        :class:`inspect_studio.simulation_state.SimulationState` and the complete
        view model is assembled by
        :class:`inspect_studio.studio_view_model.StudioViewModel`.  Emitting
        empty placeholders here would invite a second source of truth.
        """
        with self._lock:
            status = self._top_status_locked()
            allowed = self._export_allowed_locked()
            plan = self._active_plan
            comparison = (
                compare_plans(self._old_plan, self._active_plan)
                if self._active_plan is not None and self._old_plan is not None
                else None
            )
            return {
                "top_status": status.name,
                "top_status_label": status.value,
                "state": self._state.value,
                "dirty_domains": [
                    domain.value for domain in DirtyDomain if domain in self._dirty
                ],
                "active_plan_summary": plan.to_dict() if plan is not None else None,
                "old_plan_summary": (
                    self._old_plan.to_dict() if self._old_plan is not None else None
                ),
                "comparison": comparison.to_dict() if comparison is not None else None,
                "export_gate": {
                    "allowed": allowed,
                    "blocking_reasons": self._export_reasons_locked(),
                    "status": "allowed" if allowed else "blocked",
                },
                "backend_status": _backend_triple(plan) if plan is not None else {},
                "audit_tail": [record.to_dict() for record in self._tail],
                "plan_version": plan.plan_version if plan is not None else None,
                "generation_id": self._generation_id,
                "planning": self._generation_active,
                "planning_progress": {
                    "fraction": self._progress_fraction,
                    "message": self._progress_message,
                },
            }

    # -- serialisation --------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        """JSON-ready snapshot (state, counters and the complete audit trail)."""
        with self._lock:
            return {
                "schema_version": "1.0",
                "actor": self._actor.value,
                "state": self._state.value,
                "dirty_domains": [
                    domain.value for domain in DirtyDomain if domain in self._dirty
                ],
                "active_plan": self._active_plan.to_dict() if self._active_plan else None,
                "old_plan": self._old_plan.to_dict() if self._old_plan else None,
                "active_fingerprint_digest": self._active_fingerprint_digest,
                "generation_id": self._generation_id,
                "generation_active": self._generation_active,
                "cancelled_generations": sorted(self._cancelled),
                "resume_state": self._resume_state.value if self._resume_state else None,
                "edit_seq": self._edit_seq,
                "request_edit_seq": self._request_edit_seq,
                "progress_fraction": self._progress_fraction,
                "progress_message": self._progress_message,
                "next_event_id": self._next_event_id,
                "next_plan_seq": self._next_plan_seq,
                "audit_events": [record.to_dict() for record in self._events],
            }

    @classmethod
    def from_dict(
        cls, state_dict: Mapping[str, Any], *, clock: Optional[Callable[[], Any]] = None
    ) -> "ReplanController":
        """Builds a controller from :meth:`to_dict` output."""
        controller = cls(actor=state_dict.get("actor", AuditActor.USER), clock=clock)
        controller.restore(state_dict)
        return controller

    def restore(self, state_dict: Mapping[str, Any]) -> None:
        """Replaces the in-memory state with a :meth:`to_dict` snapshot (in place)."""
        with self._lock:
            self._state = self._state_value(state_dict["state"], "state")
            self._dirty = {self._domain(item) for item in state_dict.get("dirty_domains", [])}
            active = state_dict.get("active_plan")
            old = state_dict.get("old_plan")
            self._active_plan = PlanSummary.from_dict(active) if active else None
            self._old_plan = PlanSummary.from_dict(old) if old else None
            self._active_fingerprint_digest = self._text_or_none(
                state_dict.get("active_fingerprint_digest"), "active_fingerprint_digest"
            )
            self._generation_id = _count(state_dict.get("generation_id", 0), "generation_id")
            self._generation_active = bool(state_dict.get("generation_active", False))
            self._cancelled = {
                _count(item, "cancelled_generations")
                for item in state_dict.get("cancelled_generations", [])
            }
            resume = state_dict.get("resume_state")
            self._resume_state = self._state_value(resume, "resume_state") if resume else None
            self._edit_seq = _count(state_dict.get("edit_seq", 0), "edit_seq")
            self._request_edit_seq = _count(state_dict.get("request_edit_seq", 0), "request_edit_seq")
            self._progress_fraction = _finite(
                state_dict.get("progress_fraction", 0.0), "progress_fraction"
            )
            self._progress_message = state_dict.get("progress_message")
            self._next_event_id = _count(state_dict.get("next_event_id", 1), "next_event_id")
            self._next_plan_seq = _count(state_dict.get("next_plan_seq", 1), "next_plan_seq")
            events = [AuditEvent.from_dict(item) for item in state_dict.get("audit_events", [])]
            self._events = events
            self._tail = deque(events[-self.AUDIT_TAIL_MAXLEN :], maxlen=self.AUDIT_TAIL_MAXLEN)
