# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Continuous joint-space station route for smooth measurement trajectories.

Why this module exists
----------------------
Scattered random candidates cover the part but produce trajectories whose
consecutive stations sit in unrelated kinematic branches: re-solving IK with a
zero or chained seed lands on different elbow/wrist flips, which the operator
sees as the arm jumping back and forth.  Ordering alone cannot repair this --
the pairwise joint distances are already large.

This module walks the arm through *configuration space*: starting from a
feasible station it samples neighbours inside a bounded joint step, scores
them by how many still-uncovered target points they measure (weighted by
point scarcity, minus a small joint-travel cost) and extends the best routes
with a beam search.  Because every accepted station is at most one bounded
step (largest single-joint change) from the previous one, consecutive
stations stay in one kinematic branch and correspond to one short physical
motion.  The beam keeps several alternative partial routes alive, so a locally
attractive branch that dead-ends before all points are covered does not
discard the route that finishes.

Portability
-----------
The walk knows nothing about a specific robot, scanner or part:

* joint count, joint limits and forward kinematics come from the caller
  (the loaded chain / URDF);
* what counts as a good station (coverage quality) and what is allowed at all
  (collision, tracker visibility, stereo matched markers) is injected as
  callbacks, so the same walk works for any sensor/target combination;
* the step bound is a configuration-space angle, independent of link lengths.

The caller decides whether the resulting route replaces/joins the candidate
pool; this module only proposes a route.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: Defaults are in configuration-space units (degrees / radians), never in
#: robot-specific millimetres: one bounded joint step keeps the physical arm
#: motion short on any arm scale.
DEFAULT_MAX_JOINT_STEP_DEG = 10.0
DEFAULT_SAMPLES_PER_STEP = 384
DEFAULT_MAX_STATIONS = 32
DEFAULT_BEAM_WIDTH = 4
DEFAULT_BRANCH_PER_STATE = 2
DEFAULT_STEP_COST_PER_RAD = 0.015
DEFAULT_TURN_COST_PER_RAD = 1.2
DEFAULT_DIRECTION_BIAS = 0.0
DEFAULT_LINE_PROBES = 0
DEFAULT_PROGRESS_WEIGHT = 0.05
DEFAULT_TRANSIT_FRACTION = 0.5
DEFAULT_MIN_STEP_FRACTION = 0.25
DEFAULT_SHORTLIST = 64
DEFAULT_TIME_BUDGET_S = 30.0
DEFAULT_REFINE_SWEEPS = 10
DEFAULT_REFINE_SAMPLES = 64
DEFAULT_REFINE_SIGMA_DEG = 2.5


@dataclass(frozen=True)
class SmoothRouteSettings:
    """Tunable parameters of the joint-space walk (all robot-agnostic)."""

    max_joint_step_deg: float = DEFAULT_MAX_JOINT_STEP_DEG
    samples_per_step: int = DEFAULT_SAMPLES_PER_STEP
    max_stations: int = DEFAULT_MAX_STATIONS
    beam_width: int = DEFAULT_BEAM_WIDTH
    branch_per_state: int = DEFAULT_BRANCH_PER_STATE
    step_cost_per_rad: float = DEFAULT_STEP_COST_PER_RAD
    #: Penalty on the change of the joint-step vector between two consecutive
    #: stations (``||delta_k - delta_{k-1}||``).  Uniform random exploration
    #: zig-zags around the goal while every single step still fits the bound;
    #: this term plus the momentum-biased proposals keeps the walk moving in
    #: one continuous joint-space direction (low curvature, few reversals).
    turn_cost_per_rad: float = DEFAULT_TURN_COST_PER_RAD
    #: Fraction of proposals drawn around the previous step direction.
    direction_bias: float = DEFAULT_DIRECTION_BIAS
    #: Number of deterministic "keep going straight" probes per expansion.
    line_probes: int = DEFAULT_LINE_PROBES
    #: Weight of progress towards the nearest remaining goal anchor.
    progress_weight: float = DEFAULT_PROGRESS_WEIGHT
    #: A zero-gain move is a lawful transit step when it closes at least this
    #: fraction of its own joint length on the nearest uncovered goal anchor.
    transit_fraction: float = DEFAULT_TRANSIT_FRACTION
    min_step_fraction: float = DEFAULT_MIN_STEP_FRACTION
    shortlist: int = DEFAULT_SHORTLIST
    time_budget_s: float = DEFAULT_TIME_BUDGET_S
    refine_sweeps: int = DEFAULT_REFINE_SWEEPS
    refine_samples: int = DEFAULT_REFINE_SAMPLES
    refine_sigma_deg: float = DEFAULT_REFINE_SIGMA_DEG


@dataclass
class SmoothRouteResult:
    """Joint vectors of one route plus the diagnostics needed to audit it."""

    stations: List[np.ndarray] = field(default_factory=list)
    masks: List[np.ndarray] = field(default_factory=list)
    covered: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    steps_deg: List[float] = field(default_factory=list)
    expanded_states: int = 0
    evaluated_steps: int = 0
    refined_moves: int = 0
    depth_best_covered: List[int] = field(default_factory=list)
    rejected_gate_checks: int = 0
    rejected_collision_checks: int = 0
    stopped_reason: str = "not_started"
    elapsed_s: float = 0.0

    @property
    def reached_goal(self) -> bool:
        return self.stopped_reason == "goal_covered"

    def summary(self, goal_points: Optional[int] = None) -> Dict[str, Any]:
        """JSON-friendly diagnostics for the sampler report."""
        covered_points = int(np.count_nonzero(self.covered))
        return {
            "stations": int(len(self.stations)),
            "covered_points": covered_points,
            "goal_points": int(goal_points) if goal_points is not None else covered_points,
            "steps_deg": [round(float(value), 2) for value in self.steps_deg],
            "max_jump_deg": round(max(self.steps_deg), 2) if self.steps_deg else 0.0,
            "total_step_deg": round(sum(self.steps_deg), 2),
            "expanded_states": int(self.expanded_states),
            "evaluated_steps": int(self.evaluated_steps),
            "refined_moves": int(self.refined_moves),
            "depth_best_covered": list(self.depth_best_covered),
            "rejected_gate_checks": int(self.rejected_gate_checks),
            "rejected_collision_checks": int(self.rejected_collision_checks),
            "stopped_reason": str(self.stopped_reason),
            "elapsed_s": round(float(self.elapsed_s), 2),
        }


@dataclass
class _BeamState:
    stations: List[np.ndarray]
    masks: List[np.ndarray]
    covered: np.ndarray
    steps_deg: List[float]
    joint_travel: float
    last_step: Optional[np.ndarray] = None
    bend: float = 0.0


def _prune_route(
    state: _BeamState,
    goal: np.ndarray,
    step_rad: float,
) -> _BeamState:
    """Drops stations whose removal keeps goal coverage and the step bound.

    A route station with no *exclusive* target point (every point it measures
    is also measured by another station on the route) is redundant: the
    planner's coverage report will skip it when its points happen to be
    covered earlier, which would leave a gap between its neighbours and turn
    the bounded walk step into a two-step jump.  Removing such stations here
    makes the route inclusion-minimal, so every station has a private point
    and survives report selection.  Endpoints need no jump check; interior
    removals are accepted only when the bridge edge still fits the bound.
    """
    stations = [row.copy() for row in state.stations]
    masks = [row.copy() for row in state.masks]
    if len(stations) <= 1:
        return state
    tolerance = step_rad * (1.0 + 1e-9)
    changed = True
    while changed and len(stations) > 1:
        changed = False
        best_index = -1
        best_benefit = -1.0
        count = len(stations)
        for index in range(count):
            union = np.zeros(goal.shape[0], dtype=bool)
            for other in range(count):
                if other != index:
                    union |= masks[other]
            if bool((goal & ~union).any()):
                continue  # station owns a private goal point
            if 0 < index < count - 1:
                bridge = _joint_jump_deg(stations[index - 1], stations[index + 1])
                if bridge > math.degrees(tolerance):
                    continue
                before = _joint_jump_deg(stations[index - 1], stations[index]) + _joint_jump_deg(stations[index], stations[index + 1])
                benefit = before - bridge
            elif index == 0:
                benefit = _joint_jump_deg(stations[0], stations[1])
            else:
                benefit = _joint_jump_deg(stations[-2], stations[-1])
            if benefit > best_benefit:
                best_benefit = benefit
                best_index = index
        if best_index >= 0:
            stations.pop(best_index)
            masks.pop(best_index)
            changed = True
    covered = np.zeros(goal.shape[0], dtype=bool)
    for mask in masks:
        covered |= mask
    steps = [
        _joint_jump_deg(stations[i], stations[i - 1])
        for i in range(1, len(stations))
    ]
    joint_travel = 0.0
    for i in range(1, len(stations)):
        joint_travel += float(
            np.linalg.norm(np.asarray(stations[i], float) - np.asarray(stations[i - 1], float))
        )
    return _BeamState(
        stations=stations,
        masks=masks,
        covered=covered,
        steps_deg=steps,
        joint_travel=joint_travel,
    )


def _joint_jump_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)))))


def _state_from_result(result: SmoothRouteResult, state: _BeamState, reason: str) -> SmoothRouteResult:
    result.stations = [row.copy() for row in state.stations]
    result.masks = [row.copy() for row in state.masks]
    result.covered = state.covered.copy()
    result.steps_deg = list(state.steps_deg)
    result.stopped_reason = reason
    return result


def plan_smooth_route(
    *,
    dof: int,
    limits: Sequence[Tuple[float, float]],
    forward: Callable[[np.ndarray], Any],
    evaluate_many: Callable[[Sequence[Any]], np.ndarray],
    seed_joint: np.ndarray,
    goal_mask: np.ndarray,
    goal_weights: Optional[np.ndarray] = None,
    goal_anchors: Optional[Sequence[Optional[np.ndarray]]] = None,
    rng: np.random.Generator,
    valid: Optional[Callable[[np.ndarray], bool]] = None,
    station_ok: Optional[Callable[[np.ndarray, Any], bool]] = None,
    settings: Optional[SmoothRouteSettings] = None,
    clock: Callable[[], float] = time.perf_counter,
) -> SmoothRouteResult:
    """Beam-walks from ``seed_joint`` in bounded joint steps, collecting stations.

    Args:
        dof: Joint count of ``forward``/``limits``.
        limits: Per-joint ``(low, high)`` radians, aligned with the joints.
        forward: Forward kinematics ``q -> pose`` used by the evaluators.
        evaluate_many: ``poses -> (poses, points)`` quality array with values
            ``> 0`` where the point is measurable from that pose.
        seed_joint: Starting configuration (assumed already gate-approved).
        goal_mask: Boolean ``(points,)`` mask of points the walk tries to
            cover.  Points outside the mask are ignored.
        goal_weights: Optional per-point weights (e.g. inverse scarcity across
            the candidate pool) so rare points are preferred when nearby.
        goal_anchors: Optional per-point joint configurations that are known
            to measure the goal point (e.g. the surviving candidate pool rows
            covering it).  They turn zero-gain stretches between target
            patches into directed transit steps towards the nearest remaining
            goal instead of an undirected random walk, so the step bound can
            be small without dead-ending between patches.
        rng: Deterministic random generator (reproducible routes).
        valid: Optional collision predicate on ``q`` (hard gate).
        station_ok: Optional predicate ``(q, pose)`` carrying the remaining
            hard gates (tracker visibility, stereo matched-marker minimum...).
        settings: Walk parameters; defaults are robot-agnostic.
        clock: Injectable time source for tests.

    Returns:
        :class:`SmoothRouteResult` whose first station is ``seed_joint``.
    """
    start = clock()
    cfg = settings or SmoothRouteSettings()
    result = SmoothRouteResult()
    low = np.asarray([pair[0] for pair in limits], dtype=float)
    high = np.asarray([pair[1] for pair in limits], dtype=float)
    goal = np.asarray(goal_mask, dtype=bool)
    weights = (
        np.asarray(goal_weights, dtype=float)
        if goal_weights is not None
        else np.ones(goal.shape[0], dtype=float)
    )
    if weights.shape[0] != goal.shape[0]:
        raise ValueError("goal_weights must align with goal_mask")
    weights = np.where(goal, np.maximum(weights, 0.0), 0.0)
    anchor_rows: List[np.ndarray] = []
    anchor_point_ids: List[int] = []
    if goal_anchors is not None:
        if len(goal_anchors) != goal.shape[0]:
            raise ValueError("goal_anchors must align with goal_mask")
        for point_index, rows in enumerate(goal_anchors):
            if not bool(goal[point_index]) or rows is None:
                continue
            matrix = np.asarray(rows, dtype=float)
            if matrix.size == 0:
                continue
            matrix = matrix.reshape(-1, int(dof))
            anchor_rows.append(matrix)
            anchor_point_ids.extend([point_index] * len(matrix))
    anchors_q = (
        np.vstack(anchor_rows) if anchor_rows else np.zeros((0, int(dof)), dtype=float)
    )
    anchors_point = np.asarray(anchor_point_ids, dtype=int)
    result.covered = np.zeros(goal.shape[0], dtype=bool)
    if goal.size == 0 or not bool(goal.any()):
        seed = np.asarray(seed_joint, dtype=float).reshape(-1)
        if seed.shape[0] != int(dof):
            raise ValueError(
                f"seed_joint has {seed.shape[0]} values, forward kinematics needs {int(dof)}"
            )
        seed = np.clip(seed, low, high)
        result.stations.append(seed.copy())
        result.masks.append(np.zeros(goal.shape[0], dtype=bool))
        result.stopped_reason = "goal_covered"
        result.elapsed_s = float(clock() - start)
        return result
    step_rad = math.radians(max(1e-6, float(cfg.max_joint_step_deg)))
    samples = max(1, int(cfg.samples_per_step))
    shortlist = max(1, int(cfg.shortlist))
    beam_width = max(1, int(cfg.beam_width))
    branch = max(1, int(cfg.branch_per_state))
    deadline = start + max(0.0, float(cfg.time_budget_s))

    seed = np.asarray(seed_joint, dtype=float).reshape(-1)
    if seed.shape[0] != int(dof):
        raise ValueError(
            f"seed_joint has {seed.shape[0]} values, forward kinematics needs {int(dof)}"
        )
    seed = np.clip(seed, low, high)
    seed_mask = (np.asarray(evaluate_many([forward(seed)])[0], dtype=float) > 0.0) & goal
    seed_state = _BeamState(
        stations=[seed.copy()],
        masks=[seed_mask],
        covered=seed_mask.copy(),
        steps_deg=[],
        joint_travel=0.0,
    )
    beam: List[_BeamState] = [seed_state]
    best_state: Optional[_BeamState] = None
    best_seen: _BeamState = seed_state

    def _leaf(qv: np.ndarray, pose: Any) -> bool:
        if valid is not None and not bool(valid(qv)):
            result.rejected_collision_checks += 1
            return False
        if station_ok is not None and not bool(station_ok(qv, pose)):
            result.rejected_gate_checks += 1
            return False
        return True

    def _score_state(state: _BeamState) -> Tuple[int, float, float]:
        return (
            int(np.count_nonzero(state.covered & goal)),
            float(np.asarray(state.covered, float) @ weights),
            -float(state.joint_travel) - 0.5 * float(state.bend),
        )

    result.stopped_reason = ""
    while beam:
        initial_solved = [
            state for state in beam if not bool((goal & ~state.covered).any())
        ]
        if initial_solved:
            best_state = max(initial_solved, key=_score_state)
            break
        if len(beam[0].stations) >= int(cfg.max_stations):
            result.stopped_reason = "max_stations"
            break
        if clock() >= deadline:
            result.stopped_reason = "time_budget"
            break
        children: List[_BeamState] = []
        for state in beam:
            if clock() >= deadline:
                result.stopped_reason = "time_budget"
                break
            result.expanded_states += 1
            result.evaluated_steps += 1
            q = state.stations[-1]
            prev_step = state.last_step
            dirs = rng.normal(size=(samples, int(dof)))
            if prev_step is not None and float(cfg.direction_bias) > 0.0:
                unit = np.asarray(prev_step, dtype=float)
                length = float(np.linalg.norm(unit))
                if length > 1e-12:
                    unit = unit / length
                    biased = min(samples, max(1, int(round(samples * float(cfg.direction_bias)))))
                    # Momentum proposals keep the joint-space direction across
                    # steps instead of re-rolling a random walk direction.
                    dirs[:biased] = unit[None, :] + 0.55 * dirs[:biased]
            scale = np.max(np.abs(dirs), axis=1)
            scale[scale <= 1e-12] = 1.0
            dirs = dirs / scale[:, None]
            radii = (
                rng.uniform(float(cfg.min_step_fraction), 1.0, size=(samples, 1))
                ** (1.0 / 3.0)
            )
            # Largest single-joint change from the previous station is bounded
            # by ``step_rad`` by construction (directions are max-normalised
            # and then clipped into the joint box, which only shrinks them).
            candidates = [q[None, :] + dirs * radii * step_rad]
            line_count = max(0, int(cfg.line_probes)) if prev_step is not None else 0
            if line_count:
                scales = np.linspace(0.35, 1.0, line_count)[:, None]
                candidates.append(q[None, :] + np.asarray(prev_step, dtype=float)[None, :] * scales)
            uncovered = goal & ~state.covered
            if anchors_point.size:
                anchor_subset = anchors_q[uncovered[anchors_point]]
            else:
                anchor_subset = np.zeros((0, int(dof)), dtype=float)
            dist_before = 0.0
            if anchor_subset.shape[0]:
                anchor_distance = np.linalg.norm(anchor_subset - q[None, :], axis=1)
                nearest = np.argsort(anchor_distance, kind="stable")[:3]
                dist_before = float(anchor_distance[int(nearest[0])])
                targeted: List[np.ndarray] = []
                for anchor_index in nearest:
                    step_vector = anchor_subset[int(anchor_index)] - q
                    if float(np.linalg.norm(step_vector)) <= 1e-9:
                        continue
                    clipped = np.clip(step_vector, -step_rad, step_rad)
                    for factor in (0.5, 0.75, 1.0):
                        targeted.append(q + factor * clipped)
                if targeted:
                    candidates.append(np.asarray(targeted, dtype=float))
            candidates = np.clip(np.vstack(candidates), low, high)
            poses = [forward(row) for row in candidates]
            quality = np.asarray(evaluate_many(poses), dtype=float)
            if quality.shape[0] != candidates.shape[0] or quality.shape[1] != goal.shape[0]:
                result.stopped_reason = "evaluator_shape_mismatch"
                break
            measurable = quality > 0.0
            fresh = measurable & goal[None, :] & ~state.covered[None, :]
            new_counts = fresh.sum(axis=1)
            new_gain = fresh.astype(float) @ weights
            delta = candidates - q[None, :]
            joint_steps = np.linalg.norm(delta, axis=1)
            if prev_step is not None:
                turn = np.linalg.norm(delta - np.asarray(prev_step, dtype=float)[None, :], axis=1)
            else:
                turn = np.zeros(len(candidates), dtype=float)
            progress = np.zeros(len(candidates), dtype=float)
            if anchor_subset.shape[0]:
                diff = candidates[:, None, :] - anchor_subset[None, :, :]
                nearest_distance = np.sqrt(
                    np.min(np.einsum("ijk,ijk->ij", diff, diff), axis=1)
                )
                progress = dist_before - nearest_distance
            transit = (
                (new_counts == 0)
                & (joint_steps > 1e-9)
                & (progress >= float(cfg.transit_fraction) * joint_steps)
            )
            scores = (
                new_gain
                + float(cfg.progress_weight) * progress
                - float(cfg.step_cost_per_rad) * joint_steps
                - float(cfg.turn_cost_per_rad) * turn
            )
            primary = np.flatnonzero(((new_counts > 0) | transit) & (joint_steps > 1e-9))
            if not primary.size:
                continue
            order = primary[np.argsort(-scores[primary], kind="stable")]
            tried = 0
            accepted = 0
            seen_masks = set()
            for index in order:
                index = int(index)
                if tried >= shortlist or accepted >= branch:
                    break
                tried += 1
                if not _leaf(candidates[index], poses[index]):
                    continue
                mask = measurable[index] & goal
                key = mask.tobytes()
                if key in seen_masks:
                    continue
                seen_masks.add(key)
                covered = state.covered | mask
                jump = _joint_jump_deg(candidates[index], q)
                children.append(
                    _BeamState(
                        stations=state.stations + [candidates[index].copy()],
                        masks=state.masks + [mask],
                        covered=covered,
                        steps_deg=state.steps_deg + [jump],
                        joint_travel=state.joint_travel + float(joint_steps[index]),
                        last_step=delta[index].copy(),
                        bend=state.bend + float(turn[index]),
                    )
                )
                accepted += 1
        if result.stopped_reason:
            break
        if not children:
            result.stopped_reason = "no_feasible_step"
            break
        solved = [state for state in children if not bool((goal & ~state.covered).any())]
        if solved:
            best_state = max(solved, key=_score_state)
            result.stopped_reason = "goal_covered"
            break
        # Rank children by weighted coverage and keep the beam diverse: two
        # states with the same covered-point mask explore the same frontier,
        # so only the shorter-travel one is kept.
        ordered = sorted(children, key=_score_state, reverse=True)
        next_beam: List[_BeamState] = []
        seen_covered = set()
        for child in ordered:
            key = child.covered.tobytes()
            if key in seen_covered:
                continue
            seen_covered.add(key)
            next_beam.append(child)
            if len(next_beam) >= beam_width:
                break
        beam = next_beam
        best_seen = max(beam, key=_score_state)
        result.depth_best_covered.append(
            int(np.count_nonzero(best_seen.covered & goal))
        )
    def _refine_state(state: _BeamState) -> _BeamState:
        stations = [row.copy() for row in state.stations]
        masks = [row.copy() for row in state.masks]
        count = len(stations)
        if count < 2 or int(cfg.refine_sweeps) <= 0:
            return state
        sigma = math.radians(max(0.0, float(cfg.refine_sigma_deg)))
        sample_count = max(0, int(cfg.refine_samples))

        def _jumps(row: np.ndarray, index: int) -> Tuple[float, float]:
            prev_jump = (
                _joint_jump_deg(row, stations[index - 1]) if index > 0 else 0.0
            )
            next_jump = (
                _joint_jump_deg(row, stations[index + 1])
                if index + 1 < count
                else 0.0
            )
            return max(prev_jump, next_jump), prev_jump + next_jump

        def _local_bend(row: np.ndarray, index: int) -> float:
            """Joint-space curvature (degrees) at the three stations around ``index``."""
            def at(j: int) -> np.ndarray:
                return row if j == index else stations[j]

            bend = 0.0
            for k in (index - 1, index, index + 1):
                if k <= 0 or k >= count - 1:
                    continue
                before = at(k) - at(k - 1)
                after = at(k + 1) - at(k)
                bend += float(np.degrees(np.linalg.norm(after - before)))
            return bend

        def _jumps_rows(rows: np.ndarray, index: int) -> Tuple[np.ndarray, np.ndarray]:
            """Vectorized ``_jumps`` for many candidate rows at one station."""
            if index > 0:
                prev_jump = np.degrees(
                    np.max(np.abs(rows - stations[index - 1][None, :]), axis=1)
                )
            else:
                prev_jump = np.zeros(len(rows), dtype=float)
            if index + 1 < count:
                next_jump = np.degrees(
                    np.max(np.abs(rows - stations[index + 1][None, :]), axis=1)
                )
            else:
                next_jump = np.zeros(len(rows), dtype=float)
            return np.maximum(prev_jump, next_jump), prev_jump + next_jump

        def _bend_rows(rows: np.ndarray, index: int) -> np.ndarray:
            """Vectorized ``_local_bend`` for many candidate rows at one station."""
            bend = np.zeros(len(rows), dtype=float)
            for k in (index - 1, index, index + 1):
                if k <= 0 or k >= count - 1:
                    continue
                before = (rows if k == index else stations[k][None, :]) - (
                    rows if k - 1 == index else stations[k - 1][None, :]
                )
                after = (rows if k + 1 == index else stations[k + 1][None, :]) - (
                    rows if k == index else stations[k][None, :]
                )
                bend = bend + np.degrees(np.linalg.norm(after - before, axis=1))
            return bend

        # Adjacent-station jump of the route, maintained incrementally: only
        # the two edges touching a moved station change, so the route
        # bottleneck query stays O(1) per station instead of recomputing every
        # pair.  Values come from the same ``_joint_jump_deg`` calls the
        # recomputed maximum used, so scoring decisions are unchanged.
        pair_jumps = [
            _joint_jump_deg(stations[k], stations[k - 1])
            for k in range(1, count)
        ]
        for _sweep in range(int(cfg.refine_sweeps)):
            if clock() >= deadline:
                break
            # First sweeps are strict bottleneck descent (the largest single
            # joint jump only ever shrinks).  The remaining sweeps are allowed
            # to trade local step growth under that established bottleneck for
            # lower curvature, which removes acceleration reversals without
            # ever increasing the reported worst jump.
            hard_phase = _sweep < (int(cfg.refine_sweeps) + 1) // 2
            moves_before_sweep = result.refined_moves
            for index in range(count):
                if clock() >= deadline:
                    break
                q = stations[index]
                # Exclusivity is what keeps a station in the coverage
                # report's greedy selection (a station without a private
                # target point is skipped once the others cover everything,
                # leaving a gap between its neighbours).  Record every
                # station's private points and keep them private; prefix/
                # suffix OR builds each "all other masks" union in O(count)
                # mask ORs instead of O(count^2).
                zero_mask = np.zeros(goal.shape[0], dtype=bool)
                prefix = [zero_mask]
                for station_index in range(count):
                    prefix.append(prefix[-1] | masks[station_index])
                suffix = [zero_mask for _ in range(count + 1)]
                for station_index in range(count - 1, -1, -1):
                    suffix[station_index] = suffix[station_index + 1] | masks[station_index]
                privacy: List[np.ndarray] = []
                for station_index in range(count):
                    others = prefix[station_index] | suffix[station_index + 1]
                    privacy.append(masks[station_index] & goal & ~others)
                exclusive = privacy[index]
                peer_rows = [
                    privacy[other]
                    for other in range(count)
                    if other != index and bool(privacy[other].any())
                ]
                if peer_rows:
                    peer_matrix = np.asarray(peer_rows, dtype=bool)
                else:
                    peer_matrix = np.zeros((0, goal.shape[0]), dtype=bool)
                proposals: List[np.ndarray] = [q]
                if index > 0:
                    prev = stations[index - 1]
                    proposals.extend(q + factor * (prev - q) for factor in (0.2, 0.4, 0.7))
                if index + 1 < count:
                    nxt = stations[index + 1]
                    proposals.extend(q + factor * (nxt - q) for factor in (0.2, 0.4, 0.7))
                if 0 < index < count - 1:
                    midpoint = 0.5 * (stations[index - 1] + stations[index + 1])
                    proposals.append(midpoint)
                    if index >= 2 and index + 2 < count:
                        # Four-point cubic interpolation target: pulls a kink
                        # into the smooth curve through both neighbouring
                        # stations instead of only the straight chord.
                        cubic = (
                            -stations[index - 2]
                            + 9.0 * stations[index - 1]
                            + 9.0 * stations[index + 1]
                            - stations[index + 2]
                        ) / 16.0
                        proposals.extend(
                            q + factor * (cubic - q) for factor in (0.5, 0.75, 1.0)
                        )
                if sample_count > 0 and sigma > 0.0:
                    dirs = rng.normal(size=(sample_count, int(dof)))
                    scale = np.max(np.abs(dirs), axis=1)
                    scale[scale <= 1e-12] = 1.0
                    dirs = dirs / scale[:, None]
                    radii = (
                        rng.uniform(0.05, 1.0, size=(sample_count, 1)) ** (1.0 / 3.0)
                    )
                    proposals.extend(q[None, :] + dirs * radii * sigma)
                proposals_arr = np.clip(np.asarray(proposals, dtype=float), low, high)
                poses = [forward(row) for row in proposals_arr]
                quality = np.asarray(evaluate_many(poses), dtype=float)
                if (
                    quality.shape[0] != proposals_arr.shape[0]
                    or quality.shape[1] != goal.shape[0]
                ):
                    continue
                candidate_masks = (quality > 0.0) & goal[None, :]
                keeps = ~(exclusive[None, :] & ~candidate_masks).any(axis=1)
                if peer_matrix.shape[0]:
                    # A candidate passes only when every peer's private mask
                    # keeps at least one point uncovered by this proposal
                    # (same condition as the per-candidate python loop, now
                    # evaluated for all candidates in one boolean tensor).
                    keeps &= (
                        (peer_matrix[None, :, :] & ~candidate_masks[:, None, :])
                        .any(axis=2)
                        .all(axis=1)
                    )
                current_worst = max(pair_jumps) if pair_jumps else 0.0
                base_worst, base_total = _jumps(q, index)
                base_bend = _local_bend(q, index)
                base_score = base_worst + 0.6 * base_bend + 0.2 * base_total
                scored: List[Tuple[float, float, float, int]] = []
                if len(proposals_arr) > 1:
                    cand_rows = proposals_arr[1:]
                    cand_worst, cand_total = _jumps_rows(cand_rows, index)
                    cand_bend = _bend_rows(cand_rows, index)
                    # Vectorized acceptance test: the same comparisons in the
                    # same order as the per-candidate python loop, so the
                    # accepted set, scores and tie-break order are identical.
                    eligible = np.asarray(keeps[1:], dtype=bool) & (
                        candidate_masks[1:].any(axis=1)
                    )
                    if hard_phase:
                        accepts = (cand_worst < base_worst - 1e-9) | (
                            (np.abs(cand_worst - base_worst) <= 1e-9)
                            & (
                                (cand_bend < base_bend - 1e-9)
                                | (
                                    (np.abs(cand_bend - base_bend) <= 1e-9)
                                    & (cand_total < base_total - 1e-9)
                                )
                            )
                        )
                        cand_score = cand_worst + 0.5 * cand_bend + 0.15 * cand_total
                    else:
                        # Never raise the route's global bottleneck; a locally
                        # larger step still under that bottleneck is accepted
                        # when it flattens joint-space curvature.
                        cand_score = cand_worst + 0.6 * cand_bend + 0.2 * cand_total
                        accepts = (cand_worst <= current_worst + 1e-9) & (
                            cand_score < base_score - 1e-6
                        )
                    picked = np.flatnonzero(accepts & eligible)
                    scored = [
                        (
                            float(cand_score[int(i)]),
                            float(cand_worst[int(i)]),
                            float(cand_total[int(i)]),
                            int(i) + 1,
                        )
                        for i in picked
                    ]
                else:
                    empty = np.zeros(0, dtype=float)
                    cand_worst, cand_total, cand_bend = empty, empty, empty
                scored.sort(key=lambda item: (round(item[0], 9), round(item[1], 9)))
                for _score, _worst, _total, candidate_index in scored[:8]:
                    if _leaf(proposals_arr[candidate_index], poses[candidate_index]):
                        stations[index] = proposals_arr[candidate_index].copy()
                        masks[index] = candidate_masks[candidate_index].copy()
                        result.refined_moves += 1
                        if index > 0:
                            pair_jumps[index - 1] = _joint_jump_deg(
                                stations[index], stations[index - 1]
                            )
                        if index + 1 < count:
                            pair_jumps[index] = _joint_jump_deg(
                                stations[index + 1], stations[index]
                            )
                        break
            if result.refined_moves == moves_before_sweep:
                break  # converged: a full sweep accepted no move
        covered = np.zeros(goal.shape[0], dtype=bool)
        for mask in masks:
            covered |= mask
        steps = [
            _joint_jump_deg(stations[i], stations[i - 1])
            for i in range(1, len(stations))
        ]
        joint_travel = 0.0
        for i in range(1, len(stations)):
            joint_travel += float(
                np.linalg.norm(
                    np.asarray(stations[i], float) - np.asarray(stations[i - 1], float)
                )
            )
        return _BeamState(
            stations=stations,
            masks=masks,
            covered=covered,
            steps_deg=steps,
            joint_travel=joint_travel,
        )

    if best_state is not None:
        best_state = _prune_route(best_state, goal, step_rad)
        best_state = _refine_state(best_state)
        best_state = _prune_route(best_state, goal, step_rad)
        _state_from_result(result, best_state, "goal_covered")
    else:
        if not result.stopped_reason:
            result.stopped_reason = "max_stations"
        _state_from_result(result, best_seen, result.stopped_reason)
    result.elapsed_s = float(clock() - start)
    return result
