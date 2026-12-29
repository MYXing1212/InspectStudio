# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Workpiece-side axis orchestration: grid slices, independent evaluation, merge.

Every C++ signature and JSON key set stays frozen. The arm chain never sees a
workpiece axis; each slice is an ordinary axis-free plan over transformed
target/workpiece geometry, and the slices are merged deterministically.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

import inspect_core as core

from .config import ConfigError
from .object_axis_merge import merge_coverage, merge_trajectories
from .policies import make_policy

__all__ = [
    "axis_grid",
    "has_object_axes",
    "merge_coverage",
    "merge_trajectories",
    "minimum_enclosing_circle_center",
    "plan_object_axes",
    "scene_and_targets_for_axis",
]


def _wrap_towards_previous(
    chain: Any, q: Sequence[float], previous: Sequence[float] | None
) -> List[float]:
    """Returns the equivalent joint vector closest to ``previous``.

    Robots with a wide rotary range (e.g. +/-2*pi) can realise the same pose
    with a joint angle shifted by multiples of 2*pi.  Raw differences then look
    like hundreds of degrees although the physical motion is a few tens.
    Shifting each joint to the nearest equivalent angle keeps both the emitted
    waypoint and the smoothness metric honest.
    """
    values = [float(value) for value in q]
    if len(previous or ()) != len(values):
        previous = None
    two_pi = 2.0 * math.pi
    for index, value in enumerate(values):
        options: List[float] = []
        for shift in (-2, -1, 0, 1, 2):
            candidate = value + shift * two_pi
            if abs(candidate - value) < 1e-12 and abs(value) > 0.0:
                # still test the unshifted value
                pass
            trial = list(values)
            trial[index] = candidate
            try:
                if bool(chain.within_limits(np.asarray(trial, dtype=float))):
                    options.append(candidate)
            except Exception:
                continue
        if not options:
            continue
        canonical = [
            candidate for candidate in options if abs(candidate) <= math.pi + 1e-9
        ]
        band = [
            candidate for candidate in options if abs(candidate) <= 1.5 * math.pi + 1e-9
        ]
        pool = band or canonical or options
        if previous is not None:
            reference = float(previous[index])
            # Prefer the physically shortest move but never wind past an
            # intermediate band: staying clear of the hard stops avoids a
            # later multi-hundred-degree unwind when the next pose needs the
            # other representation.
            values[index] = min(
                pool, key=lambda candidate: (abs(candidate - reference), abs(candidate))
            )
        elif canonical:
            values[index] = min(canonical, key=lambda candidate: abs(candidate))
        else:
            values[index] = min(options, key=lambda candidate: abs(candidate))
    return values


def smooth_selected_joints(
    chain: Any,
    visible_poses: Sequence[Any],
    visible_joints: Sequence[Sequence[float]],
    selected_indices: Sequence[int],
    previous_q: Sequence[float] | None = None,
    collision_ok: Any = None,
) -> List[List[float]]:
    """Re-solves selected station joints along one continuous IK branch chain.

    Every candidate carries the IK branch the sampler happened to converge to,
    so two stations that are close in Cartesian space can still sit in
    unrelated elbow/wrist branches.  Walking the selected stations in a
    nearest-neighbour order and seeding each IK solve with the previous joint
    vector keeps them on one continuous branch (and carries the arm across
    slices when ``previous_q`` is supplied).  Local IK from a single seed can
    fail to reach a pose that is far from the seed, so several deterministic
    seeds around the previous configuration are tried and the converged
    branch closest to the previous configuration wins.  When ``collision_ok``
    is supplied only collision-free branches are adopted.  A station keeps its
    original joint vector when no seeded solve succeeds, so coverage is never
    affected -- only the joint-space realisation changes.
    """
    joints = [[float(value) for value in item] for item in visible_joints]
    selected = sorted(
        {int(index) for index in selected_indices if 0 <= int(index) < len(joints)}
    )
    if len(selected) < 2 or chain is None:
        return joints
    dof = int(chain.dof())

    def _gap(left: Sequence[float], right: Sequence[float]) -> float:
        return float(np.max(np.abs(np.asarray(left) - np.asarray(right))))

    def _fk_ok(q: Sequence[float], pose: Any) -> bool:
        try:
            achieved = chain.forward_kinematics(np.asarray(q, dtype=float))
            position_error = float(
                np.linalg.norm(
                    np.asarray(achieved.position, dtype=float)
                    - np.asarray(pose.position, dtype=float)
                )
            )
            qa = np.asarray(achieved.orientation, dtype=float)
            qb = np.asarray(pose.orientation, dtype=float)
            dot = float(np.clip(abs(np.dot(qa, qb)), 0.0, 1.0))
            angle_error = 2.0 * math.acos(dot)
            return position_error <= 8e-4 and angle_error <= 8e-4
        except Exception:
            return False

    def _branch_seeds(
        reference: Sequence[float], original: Sequence[float]
    ) -> List[List[float]]:
        seeds: List[List[float]] = []
        for base in (reference, original):
            if base is not None and len(base) == dof:
                seeds.append([float(value) for value in base])
        seeds.append([0.0] * dof)
        if reference is None or len(reference) != dof:
            return seeds
        # Deterministic neighbourhood around the reference: single-joint
        # offsets explore adjacent solution basins (elbow/wrist flips) without
        # any robot-specific branch formula.
        for axis in range(dof):
            for delta in (0.7, -0.7, 1.4, -1.4):
                seed = [float(value) for value in reference]
                seed[axis] += delta
                seeds.append(seed)
        rng = np.random.default_rng(0x51A7)
        for _ in range(6):
            offsets = rng.uniform(-1.2, 1.2, size=dof)
            seeds.append([float(value) for value in reference + offsets])
        return seeds

    def _solve_near(
        pose: Any, reference: Sequence[float], original: Sequence[float]
    ) -> List[float]:
        reference_arr = np.asarray(reference, dtype=float)
        best: List[float] | None = None
        best_key: tuple | None = None
        seen: set = set()

        def _consider(candidate: List[float]) -> None:
            nonlocal best, best_key
            key = tuple(round(value, 4) for value in candidate)
            if key in seen:
                return
            seen.add(key)
            try:
                if not bool(chain.within_limits(np.asarray(candidate, dtype=float))):
                    return
            except Exception:
                return
            if not _fk_ok(candidate, pose):
                return
            if collision_ok is not None:
                try:
                    if not bool(collision_ok(candidate)):
                        return
                except Exception:
                    return
            gaps = np.abs(np.asarray(candidate, dtype=float) - reference_arr)
            candidate_key = (round(float(gaps.max()), 6), round(float(gaps.sum()), 6))
            if best_key is None or candidate_key < best_key:
                best = candidate
                best_key = candidate_key

        for seed in _branch_seeds(reference, original):
            try:
                solution = chain.inverse_kinematics(
                    pose, np.asarray(seed, dtype=float)
                )
            except Exception:
                solution = None
            if solution is not None:
                _consider([float(value) for value in solution])
        if best is None:
            # Every local seed landed in a colliding (or non-converging)
            # branch; sample the whole joint range deterministically to find
            # any other free branch for the same pose.
            try:
                import json as _json

                joints_meta = _json.loads(chain.to_json()).get("joints") or []
                low = np.asarray(
                    [float(j.get("q_min", -math.pi)) for j in joints_meta],
                    dtype=float,
                )
                high = np.asarray(
                    [float(j.get("q_max", math.pi)) for j in joints_meta],
                    dtype=float,
                )
            except Exception:
                low = np.full(dof, -math.pi, dtype=float)
                high = np.full(dof, math.pi, dtype=float)
            if len(low) == dof and len(high) == dof:
                rng = np.random.default_rng(0xB4A2C)
                for _ in range(64):
                    seed = rng.uniform(low, high)
                    try:
                        solution = chain.inverse_kinematics(pose, seed)
                    except Exception:
                        solution = None
                    if solution is not None:
                        _consider([float(value) for value in solution])
        if best is None:
            best = [float(value) for value in original]
        return best

    remaining = list(selected)
    positions: Dict[int, np.ndarray] = {}
    for index in selected:
        try:
            positions[index] = np.asarray(
                visible_poses[index].position, dtype=float
            ).reshape(3)
        except Exception:
            positions[index] = np.zeros(3, dtype=float)
    if previous_q is not None:
        previous = [float(value) for value in previous_q]
        if len(previous) != dof:
            start = remaining[0]
            previous = list(joints[start])
        else:
            try:
                anchor = np.asarray(
                    chain.forward_kinematics(np.asarray(previous, dtype=float)).position,
                    dtype=float,
                ).reshape(3)
            except Exception:
                anchor = positions[remaining[0]]
            start = min(
                remaining,
                key=lambda index: (
                    float(np.linalg.norm(positions[index] - anchor)),
                    _gap(joints[index], previous),
                    index,
                ),
            )
    else:
        start = remaining[0]
        previous = list(joints[start])
    remaining.remove(start)
    order = [start]
    # Stations are visited in tool-position nearest-neighbour order: stations
    # that scan neighbouring surface regions give the IK chain a physically
    # short path to follow.  The IK is then re-solved sequentially along that
    # order, seeding each station from the previous one.
    while remaining:
        current = positions[order[-1]]
        nxt = min(
            remaining,
            key=lambda index: (
                float(np.linalg.norm(positions[index] - current)),
                _gap(joints[index], joints[order[-1]]),
                index,
            ),
        )
        order.append(nxt)
        remaining.remove(nxt)

    seed = previous
    for index in order:
        pose = visible_poses[index]
        original = joints[index]
        adopted = _solve_near(pose, seed, original)
        adopted = _wrap_towards_previous(chain, adopted, seed)
        joints[index] = adopted
        seed = adopted
    return joints


def _order_slices(scenario: Any, grid: Sequence[Sequence[float]]) -> List[List[float]]:
    """Orders slices as one monotonic turntable sweep starting near zero.

    Rotational values are wrapped into [0, 2*pi) so the physical sequence of
    orientations is continuous across the +/-pi seam (e.g. 0, 45, ..., 180,
    -135, ..., -45 instead of starting at the far side and reversing).
    Linear axes keep their natural order.
    """
    meta = list(getattr(scenario, "object_axis_meta", ()) or ())
    two_pi = 2.0 * math.pi

    def key(theta: Sequence[float]) -> tuple:
        parts: List[float] = []
        for index, value in enumerate(theta):
            kind = str(getattr(meta[index], "kind", "")) if index < len(meta) else ""
            numeric = float(value)
            if kind == "rotational":
                numeric = math.fmod(numeric, two_pi)
                if numeric < -1e-9:
                    numeric += two_pi
                if abs(numeric - two_pi) < 1e-9:
                    numeric = 0.0
            parts.append(round(numeric, 9))
        return tuple(parts)

    return [list(item) for item in sorted(grid, key=key)]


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


def _is_carried_obstacle(obstacle: Any) -> bool:
    """True when an obstacle is mounted on the carried workpiece fixture.

    The Studio's checking fixture travels with the turntable (together with
    the part it clamps).  Explicit ``carried`` marks are honoured for imported
    fixtures; the built-in fixture and any obstacle whose id names a fixture
    are treated as carried so existing scenes need no new JSON key.
    """
    if isinstance(obstacle, Mapping):
        if bool(obstacle.get("carried")):
            return True
        identity = str(
            obstacle.get("id")
            or obstacle.get("source_path")
            or obstacle.get("name")
            or ""
        )
    else:
        identity = str(getattr(obstacle, "id", "") or "")
    lowered = identity.lower()
    return "fixture" in lowered or "door_checking" in lowered


def _rotate_points(vertices: Any, transform: np.ndarray, *, normals: bool = False) -> List[List[float]]:
    points = np.asarray(vertices, dtype=float).reshape(-1, 3)
    if len(points) == 0:
        return []
    matrix = np.asarray(transform, dtype=float).reshape(4, 4)
    if normals:
        lengths = np.linalg.norm(points, axis=1)
        rotated = points @ matrix[:3, :3].T
        safe = np.where(lengths > 1e-12, lengths, 1.0)
        # Re-normalise after the rotation so non-unit inputs stay meaningful.
        rotated_lengths = np.linalg.norm(rotated, axis=1)
        rotated = rotated / np.where(rotated_lengths > 1e-12, rotated_lengths, 1.0)[:, None]
        rotated[lengths <= 1e-12] = (0.0, 0.0, 1.0)
        del safe
    else:
        rotated = points @ matrix[:3, :3].T + matrix[:3, 3]
    return rotated.tolist()


def _transform_mesh(mesh: Any, transform: np.ndarray) -> Any:
    """Returns a rotated copy of a kernel mesh (obstacles are not cloned by core)."""
    clone = core.Mesh()
    clone.id = str(getattr(mesh, "id", "") or "")
    clone.vertices = _rotate_points(getattr(mesh, "vertices", []), transform)
    normals = getattr(mesh, "normals", [])
    if len(normals):
        clone.normals = _rotate_points(normals, transform, normals=True)
    else:
        clone.normals = []
    clone.triangles = [
        [int(value) for value in triangle]
        for triangle in getattr(mesh, "triangles", [])
    ]
    return clone


def _transform_dataset_mesh(mesh: Any, transform: np.ndarray) -> Dict[str, Any]:
    if not isinstance(mesh, Mapping):
        return dict(mesh or {})
    rotated = dict(mesh)
    if rotated.get("vertices") is not None:
        rotated["vertices"] = _rotate_points(rotated.get("vertices"), transform)
    if rotated.get("normals") is not None:
        rotated["normals"] = _rotate_points(
            rotated.get("normals"), transform, normals=True
        )
    return rotated


def _transform_target_rows(rows: Any, transform: np.ndarray) -> List[Dict[str, Any]]:
    transformed: List[Dict[str, Any]] = []
    for row in rows or []:
        if not isinstance(row, Mapping):
            continue
        copy = dict(row)
        if copy.get("positions") is not None:
            copy["positions"] = _rotate_points(copy.get("positions"), transform)
        if copy.get("normals") is not None:
            copy["normals"] = _rotate_points(copy.get("normals"), transform, normals=True)
        transformed.append(copy)
    return transformed


def _filter_target_rows(
    rows: Any, keep_indices: set[int]
) -> List[Dict[str, Any]]:
    """Keeps only selected flattened target samples, preserving row metadata."""
    filtered: List[Dict[str, Any]] = []
    offset = 0
    for row in rows or []:
        if not isinstance(row, Mapping):
            continue
        positions = list(row.get("positions") or [])
        count = len(positions)
        local = [i for i in range(count) if (offset + i) in keep_indices]
        offset += count
        if not local:
            continue
        copy = dict(row)
        for key, value in row.items():
            if isinstance(value, (list, tuple)) and len(value) == count and key != "id":
                copy[key] = [value[i] for i in local]
        copy["positions"] = [positions[i] for i in local]
        filtered.append(copy)
    return filtered


def _flatten_target_samples(scenario: Any) -> tuple[np.ndarray, np.ndarray]:
    """Flattened sample positions/normals (target-major, sample-minor)."""
    rows = list(scenario.dataset.get("targets") or [])
    points: List[np.ndarray] = []
    normals: List[np.ndarray] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        positions = np.asarray(row.get("positions") or [], dtype=float).reshape(-1, 3)
        normal_rows = np.asarray(row.get("normals") or [], dtype=float).reshape(-1, 3)
        if len(normal_rows) != len(positions):
            normal_rows = np.tile(np.array([0.0, 0.0, 1.0]), (len(positions), 1))
        lengths = np.linalg.norm(normal_rows, axis=1)
        safe = np.where(lengths > 1e-12, lengths, 1.0)
        normal_rows = normal_rows / safe[:, None]
        normal_rows[lengths <= 1e-12] = (0.0, 0.0, 1.0)
        points.extend(positions)
        normals.extend(normal_rows)
    if not points:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.asarray(points, dtype=float), np.asarray(normals, dtype=float)


def _slice_score_matrix(
    scenario: Any,
    grid: Sequence[Sequence[float]],
    points: np.ndarray,
    normals: np.ndarray,
) -> np.ndarray:
    """Orientation score ``normal . dir(base)`` of every point at every slice."""
    if len(points) == 0 or not grid:
        return np.zeros((len(grid), len(points)), dtype=float)
    try:
        frames = scenario.chain.link_frames(
            np.zeros(int(scenario.chain.dof()), dtype=float)
        )
        base = np.asarray(frames[0], dtype=float).reshape(4, 4)[:3, 3]
    except Exception:
        base = np.zeros(3, dtype=float)
    rows: List[np.ndarray] = []
    for theta in grid:
        transform = core.workpiece_object_transform(scenario.scene.axes, list(theta))
        matrix = np.asarray(transform, dtype=float).reshape(4, 4)
        world_points = points @ matrix[:3, :3].T + matrix[:3, 3]
        world_normals = normals @ matrix[:3, :3].T
        lengths = np.linalg.norm(world_normals, axis=1)
        world_normals = world_normals / np.where(lengths > 1e-12, lengths, 1.0)[:, None]
        directions = base[None, :] - world_points
        spans = np.linalg.norm(directions, axis=1)
        directions = directions / np.where(spans > 1e-12, spans, 1.0)[:, None]
        rows.append((world_normals * directions).sum(axis=1))
    return np.asarray(rows, dtype=float)


def _assign_target_slices(
    scenario: Any, grid: Sequence[Sequence[float]]
) -> List[List[int]]:
    """Assigns every target sample to the turntable angle facing the robot base.

    The planning problem spans target orientation as well as arm posture; a
    generic criterion is needed so every slice does not waste its station
    budget covering the same already-visible face.  Each sample is assigned to
    the slice where its outward normal points most directly at the robot base
    (the URDF root frame), which is the configuration where the scanner can
    see it at low incidence from the robot side.  No part-specific geometry or
    fixed axis direction is assumed.
    """
    points, normals = _flatten_target_samples(scenario)
    if len(points) == 0 or not grid:
        return [[] for _ in grid]
    scores_matrix = _slice_score_matrix(scenario, grid, points, normals)
    # Each point is assigned among the slices whose viewing incidence is close
    # to its best orientation (within ~50 deg of the best) while balancing the
    # number of targets per slice.  A single front face is thus split across
    # its central and neighbouring angles (a smooth route can finish each
    # slice) and top/bottom faces with orientation-independent scores prefer
    # the smallest wrist travel instead of piling onto one slice.
    assignments: List[List[int]] = [[] for _ in grid]
    counts = [0] * len(grid)
    # Process points whose best orientation is strongest first so ambiguous
    # near-perpendicular faces cannot steal capacity from clearly-facing ones.
    order = sorted(
        range(len(points)),
        key=lambda index: (-float(np.max(scores_matrix[:, index])), index),
    )
    for index in order:
        column = scores_matrix[:, index]
        best_score = float(np.max(column))
        candidates = [
            slice_index
            for slice_index in range(len(grid))
            if float(column[slice_index]) >= best_score - 0.10
        ]
        if not candidates:
            candidates = [int(np.argmax(column))]
        best_slice = min(
            candidates,
            key=lambda slice_index: (
                counts[slice_index],
                -round(float(column[slice_index]), 6),
                abs(float(grid[slice_index][0])) if grid[slice_index] else 0.0,
                slice_index,
            ),
        )
        assignments[best_slice].append(index)
        counts[best_slice] += 1
    return assignments


def scene_and_targets_for_axis(
    scenario: Any, theta: Sequence[float]
) -> tuple[np.ndarray, Any, List[Any]]:
    """Rotates workpiece, carried fixture obstacles and targets for one slice.

    ``core.transform_scene_workpiece`` deliberately moves only the workpiece;
    the Studio's checking fixture is mounted on the same turntable, so its
    obstacle meshes must follow the same rigid transform.  Fixtures not marked
    as carried stay world-fixed (the machine base around the turntable).
    """
    values = [float(value) for value in theta]
    transform = core.workpiece_object_transform(scenario.scene.axes, values)
    scene_k = core.transform_scene_workpiece(scenario.scene, transform)
    targets_k = core.transform_detection_targets(scenario.targets, transform)
    obstacles = list(scene_k.obstacles)
    changed = False
    for index, obstacle in enumerate(obstacles):
        if _is_carried_obstacle(obstacle):
            obstacles[index] = _transform_mesh(obstacle, transform)
            changed = True
    if changed:
        scene_k.obstacles = obstacles
    return transform, scene_k, targets_k


def _scenario_slice(
    scenario: Any,
    theta: Sequence[float],
    target_indices: Sequence[int] | None = None,
) -> Any:
    """Builds an independent sampler scenario for one axis orientation."""
    from dataclasses import replace

    transform, scene_k, targets_k = scene_and_targets_for_axis(scenario, theta)
    base_dataset = scenario.dataset
    dataset: Dict[str, Any] = dict(base_dataset)
    dataset["workpiece"] = _transform_dataset_mesh(
        base_dataset.get("workpiece") or {}, transform
    )
    obstacles: List[Any] = []
    for obstacle in base_dataset.get("obstacles") or []:
        if isinstance(obstacle, Mapping) and _is_carried_obstacle(obstacle):
            obstacles.append(_transform_dataset_mesh(obstacle, transform))
        else:
            obstacles.append(dict(obstacle) if isinstance(obstacle, Mapping) else obstacle)
    dataset["obstacles"] = obstacles
    target_rows = _transform_target_rows(
        base_dataset.get("targets") or [], transform
    )
    if target_indices is not None:
        target_rows = _filter_target_rows(target_rows, set(int(v) for v in target_indices))
    dataset["targets"] = target_rows
    generation = dict(base_dataset.get("candidate_generation") or {})
    generation["lattice_count"] = 0
    generation["target_oriented_count"] = 0
    generation["target_oriented_sampling"] = {}
    generation["smooth_route"] = {"used": False}
    generation["axis_slice"] = [float(value) for value in theta]
    dataset["candidate_generation"] = generation
    return replace(
        scenario,
        scene=scene_k,
        targets=targets_k,
        candidate_joint_angles=[],
        candidate_poses=[],
        dataset=dataset,
    )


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


def _make_collision_ok(
    chain: Any, checker: Any, mode: Any, sensor_offset_mm: float
) -> Any:
    """Callable testing collision for a joint vector against one slice scene."""

    def collision_ok(q: Sequence[float]) -> bool:
        frames = chain.link_frames(np.asarray(q, dtype=float))
        capsules = checker.build_link_capsules(frames, float(sensor_offset_mm))
        query = checker.make_query(capsules)
        query.mode = mode
        return not bool(checker.query(query).collided)

    return collision_ok


def _pose_reached(chain: Any, q: Sequence[float], pose: Any) -> bool:
    try:
        achieved = chain.forward_kinematics(np.asarray(q, dtype=float))
        position_error = float(
            np.linalg.norm(
                np.asarray(achieved.position, dtype=float)
                - np.asarray(pose.position, dtype=float)
            )
        )
        qa = np.asarray(achieved.orientation, dtype=float)
        qb = np.asarray(pose.orientation, dtype=float)
        angle_error = 2.0 * math.acos(float(np.clip(abs(np.dot(qa, qb)), 0.0, 1.0)))
        return position_error <= 8e-4 and angle_error <= 8e-4
    except Exception:
        return False


def _free_ik_branch(
    chain: Any,
    pose: Any,
    original: Sequence[float],
    collision_ok: Any,
    limit_tries: int = 64,
) -> List[float] | None:
    """Returns any collision-free IK solution for ``pose`` or None.

    The sampler can hand over a joint vector that its lightweight guard
    considered free while the planner's validate-mode collision model rejects
    it (tool envelope, tighter margins).  A pose whose sampled branch collides
    may still have another collision-free branch, so a deterministic sweep
    over the joint range is tried before the station is declared infeasible.
    """
    dof = int(chain.dof())
    candidates: List[Sequence[float]] = [[float(v) for v in original], [0.0] * dof]
    for axis in range(dof):
        for delta in (0.7, -0.7, 1.4, -1.4):
            seed = [float(v) for v in original]
            seed[axis] += delta
            candidates.append(seed)
    try:
        import json as _json

        joints_meta = _json.loads(chain.to_json()).get("joints") or []
        low = np.asarray(
            [float(j.get("q_min", -math.pi)) for j in joints_meta], dtype=float
        )
        high = np.asarray(
            [float(j.get("q_max", math.pi)) for j in joints_meta], dtype=float
        )
    except Exception:
        low = np.full(dof, -math.pi, dtype=float)
        high = np.full(dof, math.pi, dtype=float)
    rng = np.random.default_rng(0xF4EE)
    for _ in range(limit_tries):
        candidates.append(rng.uniform(low, high).tolist())
    seen: set = set()
    for seed in candidates:
        try:
            solution = chain.inverse_kinematics(pose, np.asarray(seed, dtype=float))
        except Exception:
            solution = None
        if solution is None:
            continue
        candidate = [float(value) for value in solution]
        key = tuple(round(value, 4) for value in candidate)
        if key in seen:
            continue
        seen.add(key)
        try:
            if not bool(chain.within_limits(np.asarray(candidate, dtype=float))):
                continue
        except Exception:
            continue
        if not _pose_reached(chain, candidate, pose):
            continue
        try:
            if not bool(collision_ok(candidate)):
                continue
        except Exception:
            continue
        return candidate
    return None


# ---------------------------------------------------------------------------
# Turntable rotation safety: swept-collision check + arm retreat (avoidance)
# ---------------------------------------------------------------------------

def _convex_hull_2d(points: Any) -> List[tuple[float, float]]:
    """Monotone-chain convex hull of XY points (deterministic, lexicographic)."""
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return []
    xy = arr[:, :2]
    xy = xy[np.isfinite(xy).all(axis=1)]
    if len(xy) == 0:
        return []
    unique = np.unique(np.round(xy, 6), axis=0)
    pts = [(float(x), float(y)) for x, y in unique]
    if len(pts) <= 2:
        return pts

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[tuple[float, float]] = []
    for point in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 1e-9:
            lower.pop()
        lower.append(point)
    upper: List[tuple[float, float]] = []
    for point in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 1e-9:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def minimum_enclosing_circle_center(points: Any) -> Optional[tuple[float, float]]:
    """Smallest enclosing circle centre of XY points.

    A turntable carrying a part and its fixture should spin about the centre
    of that combined footprint, not the arithmetic mean of vertices: the
    minimum-enclosing-circle centre minimises the swept radius, which is what
    keeps the rotating assembly clear of fixed cell bodies (the robot base
    column in particular).  The incremental algorithm is exact and fully
    deterministic for a given hull.
    """
    hull = _convex_hull_2d(points)
    if not hull:
        return None
    if len(hull) == 1:
        return hull[0]
    if len(hull) == 2:
        return (
            (hull[0][0] + hull[1][0]) * 0.5,
            (hull[0][1] + hull[1][1]) * 0.5,
        )

    def circle_two(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float, float]:
        cx = (a[0] + b[0]) * 0.5
        cy = (a[1] + b[1]) * 0.5
        return cx, cy, math.hypot(a[0] - b[0], a[1] - b[1]) * 0.5

    def circle_three(
        a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
    ) -> tuple[float, float, float]:
        ax, ay = a
        bx, by = b
        cx0, cy0 = c
        denominator = 2.0 * (ax * (by - cy0) + bx * (cy0 - ay) + cx0 * (ay - by))
        if abs(denominator) < 1e-12:
            # Collinear support points: the farthest pair defines the circle.
            pairs = ((a, b), (a, c), (b, c))
            pair = max(pairs, key=lambda item: math.hypot(item[0][0] - item[1][0], item[0][1] - item[1][1]))
            return circle_two(pair[0], pair[1])
        a2 = ax * ax + ay * ay
        b2 = bx * bx + by * by
        c2 = cx0 * cx0 + cy0 * cy0
        ux = (a2 * (by - cy0) + b2 * (cy0 - ay) + c2 * (ay - by)) / denominator
        uy = (a2 * (cx0 - bx) + b2 * (ax - cx0) + c2 * (bx - ax)) / denominator
        return ux, uy, math.hypot(ux - ax, uy - ay)

    cx, cy, radius = hull[0][0], hull[0][1], 0.0

    def outside(px: float, py: float) -> bool:
        return math.hypot(px - cx, py - cy) > radius + 1e-7

    for i, p in enumerate(hull):
        if not outside(p[0], p[1]):
            continue
        cx, cy, radius = p[0], p[1], 0.0
        for j in range(i):
            q = hull[j]
            if not outside(q[0], q[1]):
                continue
            cx, cy, radius = circle_two(p, q)
            for k in range(j):
                r = hull[k]
                if not outside(r[0], r[1]):
                    continue
                cx, cy, radius = circle_three(p, q, r)
    return float(cx), float(cy)


def _joint_limits(chain: Any) -> tuple[np.ndarray, np.ndarray]:
    dof = int(chain.dof())
    try:
        joints = json.loads(chain.to_json()).get("joints") or []
        low = np.asarray([float(item.get("q_min", -math.pi)) for item in joints], dtype=float)
        high = np.asarray([float(item.get("q_max", math.pi)) for item in joints], dtype=float)
        if len(low) == dof and len(high) == dof:
            return low, high
    except Exception:
        pass
    return np.full(dof, -math.pi, dtype=float), np.full(dof, math.pi, dtype=float)


def _subset_scene(scene: Any, workpiece: Any, obstacles: Sequence[Any]) -> Any:
    subset = core.Scene()
    subset.robot = scene.robot
    subset.workpiece = workpiece
    subset.obstacles = list(obstacles)
    subset.axes = list(scene.axes)
    return subset


class _RotationSweep:
    """Static-arm vs rotating-carried-assembly collision evaluator.

    Rotating the workpiece and its carried fixture by transform ``T(theta)`` is
    equivalent to moving the arm link frames by ``T(theta)^-1`` and querying
    the resting geometry.  One BVH is therefore built per planning call and
    every sweep sample costs only a query, not a scene rebuild.  Fixed scene
    obstacles (and the immovable robot base link capsule) are checked in world
    space separately.
    """

    def __init__(
        self,
        scenario: Any,
        config: Any,
        fidelity_map: Mapping[str, str],
        sensor_offset_mm: float,
    ) -> None:
        self.chain = scenario.chain
        self.axes = list(scenario.scene.axes)
        self.kinds = [
            str(getattr(meta, "kind", "rotational"))
            for meta in (getattr(scenario, "object_axis_meta", None) or [])
        ]
        self.sensor_offset_mm = float(sensor_offset_mm)
        self.mode = getattr(core.CollisionMode, fidelity_map[config.fidelity_level])
        self.queries = 0
        carried = [o for o in scenario.scene.obstacles if _is_carried_obstacle(o)]
        fixed = [o for o in scenario.scene.obstacles if not _is_carried_obstacle(o)]
        self._carried = _collision_checker(
            config,
            _subset_scene(scenario.scene, scenario.scene.workpiece, carried),
            fidelity_map,
        )
        self._fixed = (
            _collision_checker(
                config,
                _subset_scene(scenario.scene, core.Mesh(), fixed),
                fidelity_map,
            )
            if fixed
            else None
        )
        self._inverse: Dict[tuple[float, ...], np.ndarray] = {}

    def _inverse_transform(self, theta: Sequence[float]) -> np.ndarray:
        key = tuple(round(float(value), 9) for value in theta)
        cached = self._inverse.get(key)
        if cached is None:
            transform = np.asarray(
                core.workpiece_object_transform(self.axes, [float(value) for value in theta]),
                dtype=float,
            ).reshape(4, 4)
            cached = np.linalg.inv(transform)
            self._inverse[key] = cached
        return cached

    def _link_frames(self, q: Sequence[float]) -> List[np.ndarray]:
        return [
            np.asarray(frame, dtype=float)
            for frame in self.chain.link_frames(np.asarray(q, dtype=float))
        ]

    def _query(self, checker: Any, frames: Sequence[np.ndarray], inverse: Optional[np.ndarray] = None) -> Any:
        if inverse is not None:
            frames = [inverse @ np.asarray(frame, dtype=float) for frame in frames]
        capsules = checker.build_link_capsules(frames, self.sensor_offset_mm)
        query = checker.make_query(capsules)
        query.mode = self.mode
        self.queries += 1
        return checker.query(query)

    def _axis_span(self, theta_from: Sequence[float], theta_to: Sequence[float]) -> float:
        return max(
            (abs(float(b) - float(a)) for a, b in zip(theta_from, theta_to)),
            default=0.0,
        )

    def same_orientation(self, theta_from: Sequence[float], theta_to: Sequence[float]) -> bool:
        """True when both axis vectors produce the same carried placement.

        A rotary axis is 2*pi-periodic: a slice grid bounded at 0..2*pi yields
        both 0 and 2*pi, which are the *same* physical placement.  Treating
        them as different would demand a full redundant turn (and, worse,
        insert a parking manoeuvre into a plan that needs no table motion at
        all), so compare rotational coordinates modulo 2*pi.
        """
        if len(theta_from) != len(theta_to):
            return False
        for index, (a, b) in enumerate(zip(theta_from, theta_to)):
            kind = self.kinds[index] if index < len(self.kinds) else "rotational"
            delta = float(b) - float(a)
            if kind == "linear":
                if abs(delta) > 1e-9:
                    return False
                continue
            wrapped = (delta + math.pi) % (2.0 * math.pi) - math.pi
            if abs(wrapped) > 1e-9:
                return False
        return True

    def sample_positions(
        self,
        theta_from: Sequence[float],
        theta_to: Sequence[float],
        step_deg: float = 4.0,
        linear_step: float = 5.0,
    ) -> List[List[float]]:
        start = [float(value) for value in theta_from]
        end = [float(value) for value in theta_to]
        if len(start) != len(end):
            end = list(start)
        deltas = [b - a for a, b in zip(start, end)]
        steps = 1
        for index, delta in enumerate(deltas):
            kind = self.kinds[index] if index < len(self.kinds) else "rotational"
            if kind == "linear":
                if abs(delta) > 1e-9:
                    steps = max(steps, int(math.ceil(abs(delta) / max(float(linear_step), 1e-6))))
            else:
                span = abs(math.degrees(delta))
                if span > 1e-9:
                    steps = max(steps, int(math.ceil(span / max(float(step_deg), 1e-3))))
        return [
            [a + d * k / steps for a, d in zip(start, deltas)]
            for k in range(steps + 1)
        ]

    def check_sweep(
        self,
        q: Sequence[float],
        theta_from: Sequence[float],
        theta_to: Sequence[float],
        step_deg: float = 4.0,
        swept: bool = False,
        linear_step: float = 5.0,
    ) -> tuple[bool, float, Optional[List[float]]]:
        """Checks a static arm pose across the whole rotation arc.

        Returns ``(free, min_clearance_mm, worst_theta)``.  With
        ``swept=True`` consecutive samples are also tested with the kernel's
        swept-capsule pre-filter, so a thin clamp passing between two coarse
        angles is still caught.
        """
        frames = self._link_frames(q)
        worst = math.inf
        if self._fixed is not None:
            hit = self._query(self._fixed, frames)
            worst = min(worst, float(hit.min_distance_mm))
            if bool(hit.collided):
                return False, float(hit.min_distance_mm), [float(v) for v in theta_from]
        previous_query = None
        for theta in self.sample_positions(theta_from, theta_to, step_deg, linear_step):
            inverse = self._inverse_transform(theta)
            transformed = [inverse @ np.asarray(frame, dtype=float) for frame in frames]
            capsules = self._carried.build_link_capsules(transformed, self.sensor_offset_mm)
            query = self._carried.make_query(capsules)
            query.mode = self.mode
            self.queries += 1
            hit = self._carried.query(query)
            worst = min(worst, float(hit.min_distance_mm))
            if bool(hit.collided):
                return False, float(hit.min_distance_mm), list(theta)
            if swept and previous_query is not None:
                self.queries += 1
                swept_hit = self._carried.query_swept(previous_query, query)
                worst = min(worst, float(swept_hit.min_distance_mm))
                if bool(swept_hit.collided):
                    return False, float(swept_hit.min_distance_mm), list(theta)
            previous_query = query
        return True, float(worst), None

    def free_at(self, q: Sequence[float], theta: Sequence[float]) -> bool:
        frames = self._link_frames(q)
        if self._fixed is not None:
            hit = self._query(self._fixed, frames)
            if bool(hit.collided):
                return False
        hit = self._query(self._carried, frames, self._inverse_transform(theta))
        return not bool(hit.collided)


def _segment_frames_free(
    sweep: _RotationSweep,
    start: Sequence[float],
    end: Sequence[float],
    theta: Sequence[float],
    step_rad: float,
) -> bool:
    q0 = np.asarray(start, dtype=float)
    q1 = np.asarray(end, dtype=float)
    if len(q0) != len(q1):
        return False
    span = float(np.max(np.abs(q1 - q0))) if len(q0) else 0.0
    count = max(2, int(math.ceil(span / max(float(step_rad), 1e-6))) + 1)
    for index in range(count):
        q = q0 + (q1 - q0) * (index / (count - 1))
        if not sweep.free_at(q, theta):
            return False
    return True


def _shortcut_joint_path(
    sweep: _RotationSweep,
    path: Sequence[np.ndarray],
    theta: Sequence[float],
    dense_step: float,
    rng: np.random.Generator,
    iterations: int = 16,
) -> List[np.ndarray]:
    points = [np.asarray(point, dtype=float) for point in path]
    if len(points) <= 2:
        return points
    for _ in range(iterations):
        if len(points) <= 2:
            break
        left = int(rng.integers(0, len(points) - 2))
        right = int(rng.integers(left + 2, len(points)))
        if _segment_frames_free(sweep, points[left], points[right], theta, dense_step):
            points = points[: left + 1] + points[right:]
    simplified = [points[0]]
    index = 0
    while index < len(points) - 1:
        farthest = len(points) - 1
        while farthest > index + 1 and not _segment_frames_free(
            sweep, points[index], points[farthest], theta, dense_step
        ):
            farthest -= 1
        simplified.append(points[farthest])
        index = farthest
    return simplified


def _joint_rrt_connect(
    sweep: _RotationSweep,
    chain: Any,
    start: Sequence[float],
    goal: Sequence[float],
    theta: Sequence[float],
    rng: np.random.Generator,
    step_rad: float = 0.3,
    dense_step: float = 0.05,
    max_iterations: int = 140,
    stats: Optional[Dict[str, Any]] = None,
) -> Optional[List[np.ndarray]]:
    """Bounded bidirectional RRT-Connect between two joint configurations.

    Used only when the straight joint-space transition between a station and
    the parking pose is blocked.  Every node and sampled midpoint is checked
    against the carried/fixed scene at the fixed turntable angle, and the
    returned path is re-checked densely before it is accepted.

    Sampling adapts to the observed invalid-sample rate (FLIT*-inspired rule,
    no learned policy): a high rejection rate shrinks the steer step and
    batches several independent samples per iteration to find a narrow passage,
    while a low rejection rate widens the step and uses one sample.  The
    behaviour stays fully deterministic for a given RNG state.
    """
    base_step = max(1e-6, float(step_rad))
    current_step = base_step
    window: List[bool] = []
    sample_count = 0
    rejected_count = 0
    max_batch = 1
    iterations_run = 0
    dense_rejections = 0
    trees: List[Dict[str, Any]] = []

    def note_sample(accepted: bool) -> None:
        nonlocal sample_count, rejected_count
        sample_count += 1
        if not accepted:
            rejected_count += 1
        window.append(bool(accepted))
        if len(window) > 12:
            del window[0]

    def invalid_rate() -> float:
        if not window:
            return 0.0
        return float(sum(1 for ok in window if not ok)) / float(len(window))

    def adapt_step() -> None:
        nonlocal current_step
        rate = invalid_rate()
        factor = max(0.55, min(1.35, 1.35 - 0.85 * rate))
        current_step = base_step * factor

    def write_stats(succeeded: bool, stop: str) -> None:
        if stats is None:
            return
        rate = float(rejected_count) / float(sample_count) if sample_count else 0.0
        stats.update(
            {
                "succeeded": bool(succeeded),
                "stop_reason": stop,
                "iterations": int(iterations_run),
                "samples": int(sample_count),
                "rejected_samples": int(rejected_count),
                "invalid_sample_rate": float(rate),
                "base_step_rad": float(base_step),
                "final_step_rad": float(current_step),
                "max_batch": int(max_batch),
                "dense_rejections": int(dense_rejections),
                "nodes": int(
                    len(trees[0]["nodes"]) + len(trees[1]["nodes"])
                ) if trees else 0,
            }
        )

    start_arr = np.asarray(start, dtype=float).reshape(-1)
    goal_arr = np.asarray(goal, dtype=float).reshape(-1)
    if len(start_arr) != len(goal_arr):
        write_stats(False, "dimension_mismatch")
        return None
    low, high = _joint_limits(chain)
    if len(low) != len(start_arr):
        low = np.full(len(start_arr), -math.pi, dtype=float)
        high = np.full(len(start_arr), math.pi, dtype=float)
    if not sweep.free_at(start_arr, theta) or not sweep.free_at(goal_arr, theta):
        write_stats(False, "endpoint_collision")
        return None

    trees = [
        {"nodes": [start_arr], "parents": [-1]},
        {"nodes": [goal_arr], "parents": [-1]},
    ]

    def nearest(nodes: List[np.ndarray], target: np.ndarray) -> int:
        distances = np.linalg.norm(np.asarray(nodes) - target[None, :], axis=1)
        return int(np.argmin(distances))

    def steer(source: np.ndarray, target: np.ndarray, step: float) -> np.ndarray:
        diff = target - source
        distance = float(np.max(np.abs(diff)))
        if distance <= step:
            return target.copy()
        return source + diff * (step / distance)

    def extend(tree: Dict[str, Any], target: np.ndarray, step: float) -> Optional[int]:
        index = nearest(tree["nodes"], target)
        source = tree["nodes"][index]
        candidate = steer(source, target, step)
        if not sweep.free_at(candidate, theta):
            return None
        if not sweep.free_at((source + candidate) * 0.5, theta):
            return None
        tree["nodes"].append(candidate)
        tree["parents"].append(index)
        return len(tree["nodes"]) - 1

    def path_to(tree: Dict[str, Any], index: int) -> List[np.ndarray]:
        path: List[np.ndarray] = []
        while index != -1:
            path.append(tree["nodes"][index])
            index = tree["parents"][index]
        path.reverse()
        return path

    active_index = 0
    for _ in range(max_iterations):
        iterations_run += 1
        adapt_step()
        rate = invalid_rate()
        if rate < 0.35:
            batch = 1
        elif rate < 0.65:
            batch = 2
        else:
            batch = 3
        max_batch = max(max_batch, batch)
        active = trees[active_index]
        new_index = None
        for _attempt in range(batch):
            if rng.random() < 0.1:
                q_rand = goal_arr if active_index == 0 else start_arr
            else:
                q_rand = rng.uniform(low, high)
            new_index = extend(active, q_rand, current_step)
            note_sample(new_index is not None)
            if new_index is not None:
                break
        if new_index is None:
            active_index = 1 - active_index
            continue
        passive = trees[1 - active_index]
        connected_index = None
        while True:
            target = active["nodes"][new_index]
            passive_index = nearest(passive["nodes"], target)
            source = passive["nodes"][passive_index]
            candidate = steer(source, target, current_step)
            if not sweep.free_at(candidate, theta):
                break
            if not sweep.free_at((source + candidate) * 0.5, theta):
                break
            passive["nodes"].append(candidate)
            passive["parents"].append(passive_index)
            latest = len(passive["nodes"]) - 1
            if float(np.max(np.abs(candidate - target))) <= 1e-9:
                connected_index = latest
                break
        if connected_index is not None:
            active_path = path_to(active, new_index)
            passive_path = path_to(passive, connected_index)
            if active_index == 0:
                full = active_path + passive_path[::-1][1:]
            else:
                full = passive_path + active_path[::-1][1:]
            dense = _shortcut_joint_path(sweep, full, theta, dense_step, rng)
            densely_valid = True
            for left, right in zip(dense[:-1], dense[1:]):
                if not _segment_frames_free(sweep, left, right, theta, dense_step):
                    densely_valid = False
                    break
            if not densely_valid:
                # A coarse RRT edge can clip a thin forbidden band between its
                # midpoint samples.  Reject this connection and keep growing
                # both trees instead of throwing the whole search away.
                dense_rejections += 1
                active_index = 1 - active_index
                continue
            write_stats(True, "connected")
            return dense
        active_index = 1 - active_index
    write_stats(False, "max_iterations")
    return None


def _plan_arm_leg(
    sweep: _RotationSweep,
    chain: Any,
    start: Sequence[float],
    end: Sequence[float],
    theta: Sequence[float],
    rng: np.random.Generator,
    joint_step_rad: float,
    stats: Optional[Dict[str, Any]] = None,
) -> Optional[tuple[List[List[float]], bool]]:
    """Free path (optionally via RRT) between two arm configurations."""
    if _segment_frames_free(sweep, start, end, theta, joint_step_rad):
        return [], False
    path = _joint_rrt_connect(
        sweep,
        chain,
        start,
        end,
        theta,
        rng,
        dense_step=joint_step_rad,
        stats=stats,
    )
    if path is None:
        return None
    return [[float(v) for v in point] for point in path[1:-1]], True


def _park_pose_candidates(
    chain: Any,
    previous_q: Sequence[float],
    next_q: Sequence[float],
    rng: np.random.Generator,
    extra: Sequence[Sequence[float]] = (),
) -> List[tuple[float, List[float]]]:
    """Deterministic candidate retreat postures ordered by joint travel."""
    dof = int(chain.dof())
    low, high = _joint_limits(chain)
    if len(low) != dof:
        low = np.full(dof, -math.pi, dtype=float)
        high = np.full(dof, math.pi, dtype=float)
    seen: set = set()
    raw: List[List[float]] = []

    def add(values: Any) -> None:
        try:
            arr = [float(value) for value in values]
        except (TypeError, ValueError):
            return
        if len(arr) != dof or not all(math.isfinite(value) for value in arr):
            return
        if np.any(np.asarray(arr) < low - 1e-9) or np.any(np.asarray(arr) > high + 1e-9):
            return
        key = tuple(round(value, 4) for value in arr)
        if key in seen:
            return
        seen.add(key)
        raw.append(arr)

    add([0.0] * dof)
    for values in extra:
        add(values)
    previous = np.asarray(previous_q, dtype=float).reshape(-1) if previous_q is not None else None
    upcoming = np.asarray(next_q, dtype=float).reshape(-1) if next_q is not None else None
    for base in (previous, upcoming):
        if base is None or len(base) != dof or not np.all(np.isfinite(base)):
            continue
        # Holding the pose the arm is already in (or the one it needs next)
        # across the turn is the cheapest legal bridge whenever that pose
        # clears the whole rotation arc; only retract to a different parking
        # posture when it does not.
        add(base.tolist())
        for joint in range(dof):
            for delta in (-1.8, -1.2, -0.6, 0.6, 1.2, 1.8):
                trial = base.copy()
                trial[joint] += delta
                add(trial.tolist())
        for _ in range(10):
            add((base + rng.normal(0.0, 0.7, dof)).tolist())
    for _ in range(48):
        add(rng.uniform(low, high).tolist())

    scored: List[tuple[float, List[float]]] = []
    for candidate in raw:
        arr = np.asarray(candidate, dtype=float)
        cost = 0.0
        if previous is not None and len(previous) == dof:
            cost += float(np.max(np.abs(arr - previous)))
        if upcoming is not None and len(upcoming) == dof:
            cost += float(np.max(np.abs(arr - upcoming)))
        scored.append((cost, candidate))
    scored.sort(key=lambda item: (item[0], tuple(round(v, 4) for v in item[1])))
    return scored


def _axis_pose(chain: Any, q: Sequence[float]) -> Any:
    try:
        return chain.forward_kinematics(np.asarray(q, dtype=float))
    except Exception:
        return None


def _plan_axis_transition(
    sweep: _RotationSweep,
    chain: Any,
    theta_prev: Sequence[float],
    theta_next: Sequence[float],
    q_prev: Sequence[float],
    q_next: Sequence[float],
    rng: np.random.Generator,
    joint_step_rad: float,
    extra_parks: Sequence[Sequence[float]] = (),
) -> Dict[str, Any]:
    """Plans the collision-free retreat/rotate/approach between two slices.

    The arm never rotates together with the table while still reaching into
    the measurement zone: it first retracts to a parking posture verified
    against every sampled angle of the rotation arc, the table turns while the
    arm holds that posture (pure rotation segment), and the arm approaches the
    next slice's first station at the new table angle.  Both arm legs are
    validated in joint space (straight interpolation, RRT fallback).  The
    returned bridge carries waypoints + per-connector segments for the merge.
    """
    queries_start = int(sweep.queries)
    previous = [float(value) for value in q_prev]
    upcoming = [float(value) for value in q_next]
    theta_from = [float(value) for value in theta_prev]
    theta_to = [float(value) for value in theta_next]
    result: Dict[str, Any] = {
        "waypoints": [],
        "segments": [],
        "warnings": [],
        "park_q": None,
        "clearance_mm": None,
        "used_rrt": False,
        "retreat": False,
        "collision_queries": 0,
        "rrt_stats": [],
    }
    rrt_stats: List[Dict[str, Any]] = []

    def _rrt_leg(
        start_q: Sequence[float], end_q: Sequence[float], theta: Sequence[float]
    ) -> Optional[tuple[List[List[float]], bool]]:
        leg_stats: Dict[str, Any] = {}
        leg = _plan_arm_leg(
            sweep, chain, start_q, end_q, theta, rng, joint_step_rad, stats=leg_stats
        )
        if leg_stats:
            rrt_stats.append(leg_stats)
        return leg

    if sweep.same_orientation(theta_from, theta_to):
        # Same table angle: no retreat needed, but the arm transition itself
        # must still be a checked segment (the merge used to leave a hole).
        direct = _segment_frames_free(sweep, previous, upcoming, theta_from, joint_step_rad)
        via: List[List[float]] = []
        used_rrt = False
        if not direct:
            same_stats: Dict[str, Any] = {}
            path = _joint_rrt_connect(
                sweep,
                chain,
                previous,
                upcoming,
                theta_from,
                rng,
                dense_step=joint_step_rad,
                stats=same_stats,
            )
            rrt_stats.append(same_stats)
            if path is None:
                result["segments"] = [
                    {
                        "collision_free": False,
                        "requires_rrt_fallback": False,
                        "diagnostics": ["axis_transition_collision: no free arm path"],
                    }
                ]
                result["warnings"].append(
                    "axis_transition_collision: no collision-free arm path between "
                    f"slices at {theta_from}"
                )
                result["collision_queries"] = int(sweep.queries) - queries_start
                result["rrt_stats"] = rrt_stats
                return result
            via = [[float(v) for v in point] for point in path[1:-1]]
            used_rrt = True
        for q in via:
            result["waypoints"].append(
                {"q": q, "theta": list(theta_from), "sensor_pose": _axis_pose(chain, q)}
            )
        result["segments"] = [
            {
                "collision_free": True,
                "requires_rrt_fallback": used_rrt,
                "diagnostics": [],
            }
            for _ in range(len(via) + 1)
        ]
        result["used_rrt"] = used_rrt
        result["collision_queries"] = int(sweep.queries) - queries_start
        result["rrt_stats"] = rrt_stats
        return result

    candidates = _park_pose_candidates(chain, previous, upcoming, rng, extra_parks)
    for _cost, park in candidates:
        free, clearance, _worst = sweep.check_sweep(
            park, theta_from, theta_to, step_deg=5.0, swept=False
        )
        if not free:
            continue
        leg_previous = _rrt_leg(previous, park, theta_from)
        if leg_previous is None:
            continue
        leg_next = _rrt_leg(park, upcoming, theta_to)
        if leg_next is None:
            continue
        free_fine, clearance_fine, _worst = sweep.check_sweep(
            park, theta_from, theta_to, step_deg=2.0, swept=True
        )
        if not free_fine:
            continue
        via_previous, rrt_previous = leg_previous
        via_next, rrt_next = leg_next
        previous_array = np.asarray(previous, dtype=float)
        upcoming_array = np.asarray(upcoming, dtype=float)
        park_array = np.asarray(park, dtype=float)
        same_previous = (
            not via_previous
            and len(previous_array) == len(park_array)
            and float(np.max(np.abs(park_array - previous_array))) <= 1e-6
        )
        same_next = (
            not via_next
            and len(upcoming_array) == len(park_array)
            and float(np.max(np.abs(park_array - upcoming_array))) <= 1e-6
        )
        if same_previous and same_next:
            # The arm already sits in a posture that clears the whole rotation
            # arc: the seam is one pure turntable rotation with no extra
            # waypoints and no arm motion.
            result.update(
                {
                    "waypoints": [],
                    "segments": [
                        {
                            "collision_free": True,
                            "requires_rrt_fallback": False,
                            "diagnostics": ["axis_transition_rotate_in_place"],
                        }
                    ],
                    "park_q": list(park),
                    "clearance_mm": float(clearance_fine),
                    "used_rrt": False,
                    "retreat": True,
                    "collision_queries": int(sweep.queries) - queries_start,
                    "rrt_stats": rrt_stats,
                }
            )
            return result
        via_previous = [] if same_previous else via_previous
        via_next = [] if same_next else via_next
        waypoints: List[Dict[str, Any]] = []
        for q in via_previous:
            waypoints.append(
                {"q": list(q), "theta": list(theta_from), "sensor_pose": _axis_pose(chain, q)}
            )
        if not same_previous:
            waypoints.append(
                {
                    "q": list(park),
                    "theta": list(theta_from),
                    "sensor_pose": _axis_pose(chain, park),
                }
            )
        if not same_next:
            waypoints.append(
                {
                    "q": list(park),
                    "theta": list(theta_to),
                    "sensor_pose": _axis_pose(chain, park),
                }
            )
        for q in via_next:
            waypoints.append(
                {"q": list(q), "theta": list(theta_to), "sensor_pose": _axis_pose(chain, q)}
            )
        if same_previous:
            rotation_segment_index = 0
        else:
            rotation_segment_index = 1 + len(via_previous)
        segments: List[Dict[str, Any]] = []
        for segment_index in range(len(waypoints) + 1):
            if segment_index == rotation_segment_index:
                requires_rrt = False
            elif segment_index < rotation_segment_index:
                requires_rrt = bool(rrt_previous)
            else:
                requires_rrt = bool(rrt_next)
            segments.append(
                {
                    "collision_free": True,
                    "requires_rrt_fallback": requires_rrt,
                    "diagnostics": [],
                }
            )
        result.update(
            {
                "waypoints": waypoints,
                "segments": segments,
                "park_q": list(park),
                "clearance_mm": float(clearance_fine),
                "used_rrt": bool(rrt_previous or rrt_next),
                "retreat": True,
                "collision_queries": int(sweep.queries) - queries_start,
                "rrt_stats": rrt_stats,
            }
        )
        return result

    result["segments"] = [
        {
            "collision_free": False,
            "requires_rrt_fallback": False,
            "diagnostics": [
                "turntable_sweep_no_safe_retreat: every candidate park pose "
                "collides during the rotation arc"
            ],
        }
    ]
    result["warnings"].append(
        "turntable_sweep_unresolved: no safe retreat pose for rotation "
        f"{[round(math.degrees(float(v)), 1) for v in theta_from]} -> "
        f"{[round(math.degrees(float(v)), 1) for v in theta_to]}"
    )
    result["collision_queries"] = int(sweep.queries) - queries_start
    result["rrt_stats"] = rrt_stats
    return result


def _rewrap_trajectory_to_reference(
    chain: Any,
    trajectory: Any,
    reference_q: Sequence[float],
    current_first_q: Sequence[float],
) -> List[float]:
    """Shifts a slice's joint representation by 2*pi to continue a branch.

    Joints with a +/-2*pi range have equivalent representations; when the next
    slice was planned on another branch, interpolating from the retreat pose to
    its raw values would spin the wrist unnecessarily (and check the wrong
    motion).  A uniform per-joint 2*pi shift is applied to the whole slice when
    every waypoint stays within limits; otherwise the original values are kept.
    """
    first = [float(value) for value in current_first_q]
    try:
        wrapped = _wrap_towards_previous(chain, first, reference_q)
    except Exception:
        return first
    if len(wrapped) != len(first):
        return first
    shifts: List[int] = []
    for before, after in zip(first, wrapped):
        delta = (after - before) / (2.0 * math.pi)
        if abs(delta - round(delta)) > 1e-6:
            return first
        shifts.append(int(round(delta)))
    if all(shift == 0 for shift in shifts):
        return first
    waypoints = list(trajectory.waypoints)
    if not waypoints:
        return first
    trials: List[tuple[Any, List[float]]] = []
    for waypoint in waypoints:
        q = [float(value) for value in waypoint.q]
        if len(q) != len(first):
            return first
        shifted = [
            value + shift * 2.0 * math.pi for value, shift in zip(q, shifts)
        ]
        try:
            if not bool(chain.within_limits(np.asarray(shifted, dtype=float))):
                return first
        except Exception:
            return first
        trials.append((waypoint, shifted))
    rebuilt: List[Any] = []
    for waypoint, shifted in trials:
        copy = core.Waypoint()
        copy.q = shifted
        copy.sensor_pose = waypoint.sensor_pose
        copy.source_pose_index = waypoint.source_pose_index
        copy.is_measurement = waypoint.is_measurement
        copy.cumulative_coverage = waypoint.cumulative_coverage
        copy.coverage_gain = waypoint.coverage_gain
        copy.travel_from_prev_mm = waypoint.travel_from_prev_mm
        copy.external_axis_values = list(waypoint.external_axis_values)
        rebuilt.append(copy)
    trajectory.waypoints = rebuilt
    return list(rebuilt[0].q)


def _copy_waypoint(
    source: Any,
    *,
    q: Optional[Sequence[float]] = None,
    sensor_pose: Any = None,
    is_measurement: Optional[bool] = None,
    theta: Optional[Sequence[float]] = None,
) -> Any:
    copy = core.Waypoint()
    copy.q = [float(value) for value in (q if q is not None else source.q)]
    copy.sensor_pose = sensor_pose if sensor_pose is not None else source.sensor_pose
    copy.source_pose_index = (
        int(source.source_pose_index) if is_measurement is None else -1
    )
    copy.is_measurement = (
        bool(source.is_measurement) if is_measurement is None else bool(is_measurement)
    )
    copy.cumulative_coverage = (
        float(source.cumulative_coverage) if is_measurement is None else 0.0
    )
    copy.coverage_gain = float(source.coverage_gain) if is_measurement is None else 0.0
    copy.travel_from_prev_mm = float(source.travel_from_prev_mm) if is_measurement is None else 0.0
    copy.external_axis_values = [
        float(value)
        for value in (theta if theta is not None else source.external_axis_values)
    ]
    return copy


def _detour_candidate_thetas(
    sweep: _RotationSweep,
    theta: Sequence[float],
    candidate_thetas: Sequence[Sequence[float]],
) -> List[List[float]]:
    """Turntable orientations tried when an in-slice arm move is blocked.

    Re-orienting the table moves the carried fixture out of the arm's way, so
    a branch change that is unreachable at one angle (e.g. a base joint that
    would have to rotate nearly 360 degrees because the target lies just
    across its +/-pi limit) can become reachable.  Only rotational axes are
    detoured; candidate angles are ordered by distance from the slice angle.
    """
    if len(theta) != 1:
        return []
    axes = list(sweep.axes)
    if len(axes) != 1:
        return []
    axis = axes[0]
    kind = sweep.kinds[0] if sweep.kinds else "rotational"
    if kind != "rotational":
        return []
    low = float(getattr(axis, "limit_min", -math.pi))
    high = float(getattr(axis, "limit_max", math.pi))
    current = float(theta[0])
    raw: List[float] = []
    for candidate in candidate_thetas or ():
        if len(candidate) == 1:
            raw.append(float(candidate[0]))
    for offset in (
        math.pi / 4.0,
        -math.pi / 4.0,
        math.pi / 2.0,
        -math.pi / 2.0,
        3.0 * math.pi / 4.0,
        -3.0 * math.pi / 4.0,
    ):
        raw.append(current + offset)
    scored: List[tuple[float, float]] = []
    seen: set = set()
    for value in raw:
        if value < low - 1e-9 or value > high + 1e-9:
            continue
        key = round(value, 6)
        if key in seen:
            continue
        seen.add(key)
        delta = abs(value - current)
        if delta <= 1e-6 or delta > math.pi + 1e-6:
            continue
        scored.append((delta, value))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [[value] for _delta, value in scored]


def _plan_turntable_detour(
    sweep: _RotationSweep,
    chain: Any,
    q_start: Sequence[float],
    q_goal: Sequence[float],
    theta: Sequence[float],
    joint_step_rad: float,
    candidate_thetas: Sequence[Sequence[float]] = (),
) -> Optional[Dict[str, Any]]:
    """Finds a collision-free arm path by temporarily re-orienting the table.

    The returned path starts and ends at the same slice angle ``theta``:
    rotate the table with the arm parked at ``q_start``, move the arm to
    ``q_goal`` at the intermediate angle, then turn back with the arm parked
    at ``q_goal``.  Every rotation arc is checked at dense samples and the arm
    leg at the intermediate angle is found by bidirectional RRT-Connect.
    """
    angles = _detour_candidate_thetas(sweep, theta, candidate_thetas)
    if not angles:
        return None
    target_theta = [float(value) for value in theta]
    start = [float(value) for value in q_start]
    goal = [float(value) for value in q_goal]
    rng = np.random.default_rng(0xD37A)
    rrt_stats: List[Dict[str, Any]] = []
    for candidate in angles:
        step = max(0.05, float(joint_step_rad))
        free_start, clearance_start, _worst = sweep.check_sweep(
            start, target_theta, candidate, step_deg=5.0, swept=False
        )
        if not free_start:
            continue
        free_goal, clearance_goal, _worst = sweep.check_sweep(
            goal, candidate, target_theta, step_deg=5.0, swept=False
        )
        if not free_goal:
            continue
        leg_stats: Dict[str, Any] = {}
        path = _joint_rrt_connect(
            sweep,
            chain,
            start,
            goal,
            candidate,
            rng,
            step_rad=0.45,
            dense_step=step,
            max_iterations=1200,
            stats=leg_stats,
        )
        if leg_stats:
            rrt_stats.append(leg_stats)
        if path is None or len(path) < 2:
            continue
        fine_start, fine_clearance_start, _worst = sweep.check_sweep(
            start, target_theta, candidate, step_deg=2.0, swept=True
        )
        if not fine_start:
            continue
        fine_goal, fine_clearance_goal, _worst = sweep.check_sweep(
            goal, candidate, target_theta, step_deg=2.0, swept=True
        )
        if not fine_goal:
            continue
        # Ensure the produced path connects the requested endpoints exactly.
        points = [[float(value) for value in point] for point in path]
        points[0] = start
        points[-1] = goal
        if not all(
            _segment_frames_free(sweep, left, right, candidate, step)
            for left, right in zip(points[:-1], points[1:])
        ):
            continue
        return {
            "theta": candidate,
            "path": points,
            "clearance_mm": min(
                clearance_start,
                clearance_goal,
                fine_clearance_start,
                fine_clearance_goal,
            ),
            "rrt_stats": rrt_stats,
        }
    return None


def _repair_slice_trajectory(
    sweep: _RotationSweep,
    chain: Any,
    trajectory: Any,
    theta: Sequence[float],
    joint_step_rad: float,
    candidate_thetas: Sequence[Sequence[float]] = (),
    max_repairs: int = 6,
) -> Dict[str, Any]:
    """Replaces blocked in-slice arm moves with table-assisted detours.

    The C++ planner returns a segment with ``collision_free=False`` when its
    RRT fallback cannot connect two stations at a fixed table angle (common
    when a pose lies just across a +/-pi base-joint limit and the direct move
    would have to rotate almost a full turn).  Re-orienting the table during
    the transit moves the fixture out of the way and makes the pose
    reachable without dropping the measurement station.
    """
    repaired: List[Dict[str, Any]] = []
    unresolved: List[int] = []
    queries_before = int(sweep.queries)
    for _ in range(max_repairs):
        waypoints = list(trajectory.waypoints)
        segments = list(trajectory.segments)
        bad_index = next(
            (
                index
                for index, segment in enumerate(segments)
                if not bool(getattr(segment, "collision_free", True))
            ),
            None,
        )
        if bad_index is None:
            break
        bad = segments[bad_index]
        start_index = int(bad.start_waypoint)
        end_index = int(bad.end_waypoint)
        if not (
            0 <= start_index < len(waypoints)
            and end_index == start_index + 1
            and end_index < len(waypoints)
        ):
            unresolved.append(bad_index)
            break
        start_wp = waypoints[start_index]
        end_wp = waypoints[end_index]
        detour = _plan_turntable_detour(
            sweep,
            chain,
            list(start_wp.q),
            list(end_wp.q),
            theta,
            joint_step_rad,
            candidate_thetas=candidate_thetas,
        )
        if detour is None:
            unresolved.append(bad_index)
            break
        angle = [float(value) for value in detour["theta"]]
        path = detour["path"]
        inserted: List[Any] = []
        pose_start = start_wp.sensor_pose
        pose_goal = end_wp.sensor_pose
        for path_index, point in enumerate(path):
            if path_index == 0:
                pose = pose_start
            elif path_index == len(path) - 1:
                pose = pose_goal
            else:
                pose = _axis_pose(chain, point)
                if pose is None:
                    pose = pose_start
            inserted.append(
                _copy_waypoint(
                    start_wp,
                    q=point,
                    sensor_pose=pose,
                    is_measurement=False,
                    theta=angle,
                )
            )
        # Rebuild the waypoint list with the detour inserted after start_wp.
        new_waypoints: List[Any] = []
        for index, waypoint in enumerate(waypoints):
            if index == start_index:
                new_waypoints.append(_copy_waypoint(waypoint))
            elif index == end_index:
                new_waypoints.extend(inserted)
                copy_end = _copy_waypoint(waypoint)
                copy_end.travel_from_prev_mm = 0.0
                new_waypoints.append(copy_end)
            elif index > end_index:
                new_waypoints.append(_copy_waypoint(waypoint))
            else:
                new_waypoints.append(_copy_waypoint(waypoint))
        inserted_count = len(inserted)
        # Build replacement segments for the blocked move.
        node_q: List[List[float]] = [list(start_wp.q)] + path + [list(end_wp.q)]
        node_poses: List[np.ndarray] = [np.asarray(pose_start.position, dtype=float)]
        node_poses.append(np.asarray(pose_start.position, dtype=float))
        for point in path[1:-1]:
            pose = _axis_pose(chain, point)
            node_poses.append(
                np.asarray(pose.position if pose is not None else pose_start.position, dtype=float)
            )
        node_poses.append(np.asarray(pose_goal.position, dtype=float))
        node_poses.append(np.asarray(pose_goal.position, dtype=float))
        replacement: List[Any] = []
        new_travel = 0.0
        total_new_segments = inserted_count + 1
        for seg_offset in range(total_new_segments):
            left_q = np.asarray(node_q[seg_offset], dtype=float)
            right_q = np.asarray(node_q[seg_offset + 1], dtype=float)
            piece = core.TrajectorySegment()
            piece.start_waypoint = start_index + seg_offset
            piece.end_waypoint = start_index + seg_offset + 1
            piece.max_joint_span_rad = (
                float(np.max(np.abs(right_q - left_q))) if len(left_q) else 0.0
            )
            length = float(
                np.linalg.norm(
                    node_poses[seg_offset + 1] - node_poses[seg_offset]
                )
            )
            piece.cartesian_length_mm = length
            new_travel += length
            piece.collision_free = True
            if seg_offset == 0:
                piece.requires_rrt_fallback = False
                piece.diagnostics = ["axis_detour:rotate_to_safe_angle"]
            elif seg_offset == total_new_segments - 1:
                piece.requires_rrt_fallback = False
                piece.diagnostics = ["axis_detour:rotate_back"]
            else:
                piece.requires_rrt_fallback = True
                piece.diagnostics = ["axis_detour:arm_reconfigure"]
            replacement.append(piece)
        new_segments: List[Any] = []
        for index, segment in enumerate(segments):
            if index == bad_index:
                new_segments.extend(replacement)
                continue
            piece = core.TrajectorySegment()
            start_old = int(segment.start_waypoint)
            end_old = int(segment.end_waypoint)
            shift = inserted_count if start_old >= end_index else 0
            shift_end = inserted_count if end_old >= end_index else 0
            piece.start_waypoint = start_old + shift
            piece.end_waypoint = end_old + shift_end
            piece.cartesian_length_mm = float(segment.cartesian_length_mm)
            piece.max_joint_span_rad = float(segment.max_joint_span_rad)
            piece.collision_free = bool(segment.collision_free)
            piece.requires_rrt_fallback = bool(segment.requires_rrt_fallback)
            piece.diagnostics = list(segment.diagnostics)
            new_segments.append(piece)
        old_length = float(bad.cartesian_length_mm)
        trajectory.waypoints = new_waypoints
        trajectory.segments = new_segments
        try:
            trajectory.total_travel_mm = max(
                0.0, float(trajectory.total_travel_mm) + new_travel - old_length
            )
        except Exception:
            pass
        repaired.append(
            {
                "start_index": start_index,
                "end_index": end_index,
                "theta": angle,
                "waypoints_inserted": inserted_count,
                "clearance_mm": float(detour["clearance_mm"]),
                "rrt_stats": [
                    dict(item)
                    for item in (detour.get("rrt_stats") or [])
                    if isinstance(item, Mapping)
                ],
            }
        )
    try:
        trajectory.collision_query_count = int(
            getattr(trajectory, "collision_query_count", 0) or 0
        ) + max(0, int(sweep.queries) - queries_before)
    except Exception:
        pass
    # A repaired slice must not keep advertising the blocked segments that no
    # longer exist: the C++ planner had set valid=False and pushed
    # "collision_detected: ..." for them.  Once every segment is verified free
    # again, drop that stale warning and restore validity unless some other
    # (non-collision) gate already failed.
    try:
        still_blocked = any(
            not bool(getattr(segment, "collision_free", True))
            for segment in trajectory.segments
        )
        if repaired and not still_blocked and not unresolved:
            warnings = [
                str(value)
                for value in trajectory.warnings
                if not str(value).startswith("collision_detected:")
            ]
            other_failures = any(
                value.startswith(
                    (
                        "coverage_shortfall:",
                        "coverage_unverified",
                        "no_measurement_station",
                        "station_configuration",
                    )
                )
                for value in warnings
            )
            trajectory.warnings = warnings
            if not other_failures:
                trajectory.valid = True
    except Exception:
        pass
    return {"repaired": repaired, "unresolved": unresolved}


def _segment_is_empty(item: Mapping[str, Any]) -> bool:
    """Same emptiness rule as ``object_axis_merge._slice_is_empty``."""
    trajectory = item["trajectory"]
    if int(getattr(trajectory, "measurement_station_count", 0)) != 0:
        return False
    if any(bool(getattr(w, "is_measurement", False)) for w in trajectory.waypoints):
        return False
    coverage = item.get("coverage")
    if coverage is None:
        return True
    try:
        payload = json.loads(coverage.to_json())
    except Exception:
        return False
    return not any(bool(flag) for flag in payload.get("per_point_covered", []))


def _failed_transition_bridge(
    theta_prev: Sequence[float],
    theta_next: Sequence[float],
    error: str,
    label: str = "",
) -> Dict[str, Any]:
    return {
        "waypoints": [],
        "segments": [
            {
                "collision_free": False,
                "requires_rrt_fallback": False,
                "diagnostics": [f"axis_transition_check_unavailable: {error}"],
            }
        ],
        "warnings": [
            f"axis_transition_check_unavailable{(': ' + label) if label else ''}: {error}"
        ],
        "park_q": None,
        "clearance_mm": None,
        "used_rrt": False,
        "retreat": False,
        "collision_queries": 0,
    }


def _planner_settings(config: Any, args: Any, from_cli: Any, deadline: Any) -> Any:
    settings = core.PlannerSettings()
    settings.target_coverage = float(args.target_coverage)
    settings.seed = config.seed()
    settings.joint_sample_step_rad = config.joint_sample_step_rad()
    settings.sample_mode = core.CollisionMode.FAST
    settings.validate_mode = getattr(core.CollisionMode, from_cli[config.fidelity_level])
    settings.max_planning_time_s = deadline.remaining_s()
    # Sliced plans reconnect the arm across a wide turntable reorientation;
    # when a station pair straddles a joint limit the direct interpolation has
    # to take the long way round and the default 5000-iteration RRT budget can
    # run out just shy of a tight passage.  Keep the fallback deterministic but
    # give it enough budget to finish instead of returning a blocked segment.
    settings.rrt_max_iterations = max(5000, int(settings.rrt_max_iterations) * 4)
    return settings


def _merged_filter_report(segments: Sequence[Mapping[str, Any]], poses: Sequence[Any]) -> Any:
    """Union of slice verdicts on the shared global candidate-pose basis."""
    report = core.VisibilityFilterReport()
    count = len(poses)
    reasons: List[str] = [""] * count
    tested = [False] * count
    ever_visible = [False] * count
    dispatch: Dict[str, int] = {}
    merged_warnings: List[str] = []
    merged_threshold_warnings: List[str] = []
    profile_copied = False
    for segment in segments:
        source = segment["filter_report"]
        local_to_global = list(segment.get("candidate_indices") or range(count))
        rejected = set(int(value) for value in source.rejected_indices)
        source_reasons = list(getattr(source, "rejected_reasons", []) or [])
        for local, global_index in enumerate(local_to_global):
            if global_index < 0 or global_index >= count:
                continue
            tested[global_index] = True
            if local in rejected:
                if not reasons[global_index]:
                    reasons[global_index] = (
                        str(source_reasons[local])
                        if local < len(source_reasons)
                        else "rejected"
                    )
            else:
                ever_visible[global_index] = True
        if not profile_copied:
            report.effective_thresholds = source.effective_thresholds
            profile_copied = True
            merged_threshold_warnings.extend(list(report.effective_thresholds.warnings))
        for warning in list(source.warnings):
            if warning not in merged_warnings:
                merged_warnings.append(warning)
        for warning in list(source.effective_thresholds.warnings):
            if warning not in merged_threshold_warnings:
                merged_threshold_warnings.append(warning)
        for key, value in json_dispatch(source).items():
            dispatch[key] = dispatch.get(key, 0) + int(value)
    rejected_indices: List[int] = []
    for index in range(count):
        if tested[index] and not ever_visible[index] and not reasons[index]:
            reasons[index] = "rejected"
        if reasons[index]:
            rejected_indices.append(index)
    rejected_set = set(rejected_indices)
    report.warnings = merged_warnings
    thresholds = report.effective_thresholds
    thresholds.warnings = merged_threshold_warnings
    report.effective_thresholds = thresholds
    report.visible = [
        pose for index, pose in enumerate(poses) if index not in rejected_set
    ]
    report.rejected_reasons = reasons
    report.rejected_indices = rejected_indices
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
    urdf_path = (
        getattr(args, "urdf", None)
        or (scenario.dataset.get("candidate_generation") or {}).get("urdf_path")
    )
    sample_urdf = bool(urdf_path)
    max_candidates = int(getattr(config, "turntable_candidates_per_slice", 0) or 0)
    if max_candidates <= 0:
        max_candidates = 32
    sampler = None
    if sample_urdf:
        from .target_pose_sampler import augment_scenario_with_target_candidates

        sampler = augment_scenario_with_target_candidates

    raw_grid = axis_grid(scenario.object_axis_meta)
    if sample_urdf:
        grid: List[List[float]] = []
        seen_transforms: set = set()
        for theta in raw_grid:
            transform = core.workpiece_object_transform(scenario.scene.axes, list(theta))
            key = tuple(
                np.round(np.asarray(transform, dtype=float).reshape(-1), 6).tolist()
            )
            if key in seen_transforms:
                continue
            seen_transforms.add(key)
            grid.append(list(theta))
        grid = _order_slices(scenario, grid)
    else:
        grid = raw_grid
    assignments = _assign_target_slices(scenario, grid) if grid else []
    point_positions, point_normals = _flatten_target_samples(scenario)
    score_matrix = (
        _slice_score_matrix(scenario, grid, point_positions, point_normals)
        if grid and len(point_positions)
        else None
    )
    segments: List[Dict[str, Any]] = []
    policies: List[Any] = []
    previous_end_q: List[float] | None = None

    def _evaluate_pool(state: Mapping[str, Any]) -> Dict[str, Any]:
        """Visibility filter + coverage report for the slice's whole pool."""
        candidate_indices = list(state["candidate_indices"])
        scene_k = state["scene"]
        targets_k = state["targets"]
        slice_poses = [scenario.candidate_poses[index] for index in candidate_indices]
        filter_k = checker.filter_candidates_detailed(
            slice_poses, scene_k, scenario.profile
        )
        deadline.check("object_axis_visibility_complete")
        rejected_local = set(int(index) for index in filter_k.rejected_indices)
        local_visible = [
            index for index in range(len(slice_poses)) if index not in rejected_local
        ]
        ordered_visible = local_visible
        smooth_chain = list(state.get("smooth_chain") or [])
        if smooth_chain:
            accepted = set(local_visible)
            chain_ordered = [index for index in smooth_chain if index in accepted]
            if chain_ordered:
                # Keep the smooth chain first (the native greedy station picker
                # prefers early poses on ties and the joint-aware route ordering
                # sees a contiguous chain) but do NOT discard the remaining
                # visible candidates: they may still cover samples outside the
                # chain's goal set.
                chain_set = set(chain_ordered)
                ordered_visible = chain_ordered + [
                    index for index in local_visible if index not in chain_set
                ]
        visible_indices: List[int] = []
        visible_poses: List[Any] = []
        visible_joints: List[List[float]] = []
        collision_ok = state.get("collision_ok")
        if collision_ok is None and sample_urdf:
            collision_k = _collision_checker(
                config, scene_k, _FIDELITY_COLLISION_MODE
            )
            collision_mode = getattr(
                core.CollisionMode, _FIDELITY_COLLISION_MODE[config.fidelity_level]
            )
            collision_ok = _make_collision_ok(
                scenario.chain,
                collision_k,
                collision_mode,
                float(config.tool_envelope_length_mm()),
            )
            state["collision_checker"] = collision_k
            state["collision_ok"] = collision_ok
        for index in ordered_visible:
            global_index = candidate_indices[index]
            pose = scenario.candidate_poses[global_index]
            joint = [
                float(value)
                for value in scenario.candidate_joint_angles[global_index]
            ]
            if collision_ok is not None:
                try:
                    free = bool(collision_ok(joint))
                except Exception:
                    free = True
                if not free:
                    # The sampled branch collides under the planner's own
                    # validate-mode model; look for another free branch for the
                    # same sensor pose, and drop the pose only when none exists
                    # (a colliding station can never be part of a valid plan).
                    alternative = _free_ik_branch(
                        scenario.chain, pose, joint, collision_ok
                    )
                    if alternative is None:
                        continue
                    joint = alternative
            visible_indices.append(global_index)
            visible_poses.append(pose)
            visible_joints.append(joint)
        rows_k = state.get("rows_k")
        rows_k = state.get("rows_k")
        if rows_k is None:
            rows_k = _transformed_target_rows(scenario, targets_k)
            state["rows_k"] = rows_k
        native_k = None
        if capability is not None:
            native_k = _native_coverage_report(
                scenario,
                capability,
                visible_poses,
                visible_joints,
                backend=backend,
                target_rows=rows_k,
                scene=scene_k,
                digest_rows=list(scenario.dataset.get("targets", [])),
            )
        if native_k is not None:
            coverage_k = native_k
            # The slice's coverage report is the authority for which stations
            # the planner may select.  Do NOT pad it with zero-gain stations:
            # the planner would replay every padded pose as a certificate stop,
            # inflating the station count and the joint travel between them.
        else:
            coverage_k = evaluator.evaluate(
                targets_k, visible_poses, sensor, scene_k, scenario.profile
            )
        deadline.check("object_axis_coverage_complete")
        return {
            "filter_report": filter_k,
            "visible_indices": visible_indices,
            "visible_poses": visible_poses,
            "visible_joints": visible_joints,
            "native": native_k,
            "coverage": coverage_k,
        }

    slice_plans: List[tuple[Dict[str, Any], Dict[str, Any]]] = []
    if sample_urdf:
        states: List[Dict[str, Any]] = []
        for slice_index, theta in enumerate(grid):
            deadline.check("object_axis_slice_start")
            _transform, scene_k, targets_k = scene_and_targets_for_axis(
                scenario, theta
            )
            assigned = (
                assignments[slice_index] if slice_index < len(assignments) else []
            )
            base_count = len(scenario.candidate_poses)
            smooth_chain: List[int] = []
            guidance = set(int(value) for value in assigned)
            if score_matrix is not None and slice_index < score_matrix.shape[0]:
                column = score_matrix[slice_index]
                for point_index in np.argsort(-column):
                    if len(guidance) >= 24:
                        break
                    if float(column[point_index]) < -0.2:
                        break
                    guidance.add(int(point_index))
            view = _scenario_slice(
                scenario, theta, target_indices=sorted(guidance)
            )
            if len(view.dataset.get("targets") or []) or base_count:
                sampler(
                    view,
                    capability=capability,
                    max_candidates=max_candidates,
                    include_smooth_route=True,
                    surface_probes=False,
                )
                deadline.check("object_axis_sampling_complete")
                for joint in view.candidate_joint_angles:
                    scenario.candidate_joint_angles.append(
                        [float(value) for value in joint]
                    )
                for pose in view.candidate_poses:
                    scenario.candidate_poses.append(pose)
                smooth = (
                    view.dataset.get("candidate_generation") or {}
                ).get("smooth_route") or {}
                if smooth.get("used"):
                    smooth_chain = [
                        int(index)
                        for index in smooth.get("indices") or []
                        if 0 <= int(index) < len(view.candidate_poses)
                    ]
            states.append(
                {
                    "theta": list(theta),
                    "scene": scene_k,
                    "targets": targets_k,
                    "candidate_indices": list(
                        range(base_count, len(scenario.candidate_poses))
                    ),
                    "smooth_chain": smooth_chain,
                    "assigned": set(int(value) for value in assigned),
                    "rows_k": None,
                }
            )
        # --- Coverage feedback: retry uncovered samples at other angles -----
        # The geometric assignment is a good first guess, but an assigned
        # sample can still be unmeasurable at its primary angle (grazing
        # incidence, fixture occlusion) while another turntable orientation
        # sees it well.  Any sample still uncovered by the union of all slice
        # pools is handed to the next-best slice and that slice's sampler is
        # asked specifically for it.  This is generic: it only uses sample
        # normals, the robot base direction and the measured coverage report.
        point_positions, point_normals = _flatten_target_samples(scenario)
        total_points = int(len(point_positions))
        if len(grid) > 1 and capability is not None and total_points:
            tried: List[set] = [set() for _ in range(total_points)]
            for slice_index, state in enumerate(states):
                for point_index in state["assigned"]:
                    if 0 <= point_index < total_points:
                        tried[point_index].add(slice_index)
            pools: List[Any] = [None] * len(states)
            for _round in range(3):
                for slice_index, state in enumerate(states):
                    if pools[slice_index] is None:
                        pools[slice_index] = _evaluate_pool(state)
                covered = np.zeros(total_points, dtype=bool)
                for pool in pools:
                    flags = list(pool["coverage"].per_point_covered)
                    for point_index in range(min(total_points, len(flags))):
                        if bool(flags[point_index]):
                            covered[point_index] = True
                uncovered = [
                    point_index
                    for point_index in range(total_points)
                    if not covered[point_index]
                ]
                if not uncovered:
                    break
                extras: List[set] = [set() for _ in states]
                for point_index in uncovered:
                    options = [
                        slice_index
                        for slice_index in range(len(states))
                        if slice_index not in tried[point_index]
                    ]
                    if not options:
                        continue
                    chosen = max(
                        options,
                        key=lambda slice_index: (
                            round(float(score_matrix[slice_index, point_index]), 6),
                            -slice_index,
                        ),
                    )
                    tried[point_index].add(chosen)
                    extras[chosen].add(point_index)
                added_any = False
                for slice_index, state in enumerate(states):
                    if not extras[slice_index]:
                        continue
                    added_any = True
                    state["assigned"].update(extras[slice_index])
                    view = _scenario_slice(
                        scenario,
                        state["theta"],
                        target_indices=sorted(state["assigned"]),
                    )
                    base_count = len(scenario.candidate_poses)
                    sampler(
                        view,
                        capability=capability,
                        max_candidates=max(
                            6, min(max_candidates, 2 * len(extras[slice_index]) + 8)
                        ),
                        include_smooth_route=False,
                        surface_probes=False,
                    )
                    deadline.check("object_axis_sampling_complete")
                    for joint in view.candidate_joint_angles:
                        scenario.candidate_joint_angles.append(
                            [float(value) for value in joint]
                        )
                    for pose in view.candidate_poses:
                        scenario.candidate_poses.append(pose)
                    state["candidate_indices"] = list(state["candidate_indices"]) + list(
                        range(base_count, len(scenario.candidate_poses))
                    )
                    pools[slice_index] = None
                if not added_any:
                    break
        for state in states:
            slice_plans.append((state, _evaluate_pool(state)))
    else:
        for theta in grid:
            transform, scene_k, targets_k = scene_and_targets_for_axis(scenario, theta)
            state = {
                "theta": list(theta),
                "scene": scene_k,
                "targets": targets_k,
                "candidate_indices": list(range(len(scenario.candidate_poses))),
                "smooth_chain": [],
                "assigned": set(),
                "rows_k": None,
            }
            slice_plans.append((state, _evaluate_pool(state)))

    sweep: Optional[_RotationSweep] = None
    sweep_error: Optional[str] = None
    joint_step = float(config.joint_sample_step_rad())
    if not math.isfinite(joint_step) or joint_step <= 0.0:
        joint_step = 0.05
    try:
        sweep = _RotationSweep(
            scenario,
            config,
            _FIDELITY_COLLISION_MODE,
            float(config.tool_envelope_length_mm()),
        )
    except Exception as exc:  # pragma: no cover - malformed config path
        sweep = None
        sweep_error = f"{type(exc).__name__}: {exc}"
    detour_stats: Dict[str, Any] = {"repaired": [], "unresolved": 0}
    candidate_axis_thetas = [list(item) for item in grid]

    for state, pool in slice_plans:
        deadline.check("object_axis_slice_start")
        theta = state["theta"]
        scene_k = state["scene"]
        targets_k = state["targets"]
        smooth_chain = list(state.get("smooth_chain") or [])
        candidate_indices = list(state["candidate_indices"])
        filter_k = pool["filter_report"]
        visible_indices = list(pool["visible_indices"])
        visible_poses = list(pool["visible_poses"])
        visible_joints = [list(item) for item in pool["visible_joints"]]
        coverage_k = pool["coverage"]
        collision_k = state.get("collision_checker")
        collision_ok = state.get("collision_ok")
        if collision_k is None:
            collision_k = _collision_checker(
                config, scene_k, _FIDELITY_COLLISION_MODE
            )
            collision_mode_k = getattr(
                core.CollisionMode,
                _FIDELITY_COLLISION_MODE[config.fidelity_level],
            )
            collision_ok = _make_collision_ok(
                scenario.chain,
                collision_k,
                collision_mode_k,
                float(config.tool_envelope_length_mm()),
            )
        if pool["native"] is not None and sample_urdf:
            # Re-solve the stations the report selected from a chained joint
            # seed so consecutive stations share one IK branch; the selected
            # pose indices and coverage verdicts do not change.
            selected_for_smoothing = [
                int(value)
                for value in coverage_k.selected_pose_indices
                if 0 <= int(value) < len(visible_joints)
            ]
            if len(selected_for_smoothing) >= 2:
                visible_joints = smooth_selected_joints(
                    scenario.chain,
                    visible_poses,
                    visible_joints,
                    selected_for_smoothing,
                    previous_q=previous_end_q,
                    collision_ok=collision_ok,
                )
        planner = core.Planner(scene_k)
        planner.set_kinematics(scenario.chain)
        planner.set_coverage_report(coverage_k)
        planner.set_collision_checker(collision_k)
        if sample_urdf and visible_joints:
            planner.set_candidate_joints(visible_joints)
        planner.set_sensor_offset_mm(config.tool_envelope_length_mm())
        planner.set_safety_margin_mm(config.safety_margin_mm())
        settings_k = _planner_settings(
            config, args, _FIDELITY_COLLISION_MODE, deadline
        )
        # Across several axis orientations, a single slice only owns part of
        # the target set (the rest is visible at other angles), so the global
        # target_coverage gate must not be applied to every slice.  Each slice
        # is required to reach the coverage its own candidates can certify;
        # the merged plan is held to the configured target after the merge.
        if sample_urdf and len(grid) > 1:
            slice_coverage = float(coverage_k.global_coverage)
            if slice_coverage > 0.0:
                settings_k.target_coverage = max(
                    1e-9, min(float(settings_k.target_coverage), slice_coverage)
                )
        planner.set_settings(settings_k)
        deadline.check("object_axis_planner_start")
        policy = make_policy(args)
        policies.append(policy)
        trajectory_k = planner.plan(targets_k, visible_poses, scene_k, policy)
        deadline.check("object_axis_planner_complete")
        # ``Trajectory.waypoints`` is a def_readwrite vector: every attribute
        # access returns fresh Waypoint copies, so edits must be assigned back
        # as one list or they are silently discarded.
        waypoints_k = list(trajectory_k.waypoints)
        for waypoint in waypoints_k:
            waypoint.external_axis_values = list(theta)
        if sample_urdf:
            # Emit each joint angle in the equivalent representation closest to
            # the previous waypoint.  A +/-2*pi shift is the same physical pose
            # on a wide-range joint but looks like a hundreds-of-degrees jump in
            # the waypoint list and in any raw per-segment delta metric.
            for waypoint in waypoints_k:
                waypoint.q = _wrap_towards_previous(
                    scenario.chain, list(waypoint.q), previous_end_q
                )
                previous_end_q = [float(value) for value in waypoint.q]
        else:
            for waypoint in reversed(waypoints_k):
                if bool(getattr(waypoint, "is_measurement", True)):
                    previous_end_q = [float(value) for value in waypoint.q]
                    break
        trajectory_k.waypoints = waypoints_k
        if sweep is not None and sample_urdf:
            repair = _repair_slice_trajectory(
                sweep,
                scenario.chain,
                trajectory_k,
                theta,
                joint_step,
                candidate_thetas=candidate_axis_thetas,
            )
            for item in repair["repaired"]:
                entry = dict(item)
                entry["slice_theta"] = list(theta)
                detour_stats["repaired"].append(entry)
            detour_stats["unresolved"] += len(repair["unresolved"])
        segments.append(
            {
                "theta": list(theta),
                "scene": scene_k,
                "targets": targets_k,
                "checker": checker,
                "filter_report": filter_k,
                "candidate_indices": candidate_indices,
                "visible_indices": visible_indices,
                "coverage": coverage_k,
                "trajectory": trajectory_k,
                "timing": dict(planner.last_timing()),
            }
        )

    deadline.check("object_axis_merge_start")
    # --- Turntable rotation safety: retreat / rotate / approach bridges -----
    # Every merge seam between two active slices used to be a raw jump that
    # changed the arm pose and the turntable angle simultaneously without any
    # segment or collision proof.  Plan each seam explicitly: park the arm in
    # a posture verified free across the whole rotation arc, turn the table
    # while the arm holds still, then approach the next slice at the new angle.
    bridges: List[Dict[str, Any]] = []
    transition_stats: Dict[str, Any] = {
        "seams": 0,
        "safe_seams": 0,
        "retreated_seams": 0,
        "rrt_legs": 0,
        "collision_queries": 0,
        "detours": len(detour_stats["repaired"]),
        "detour_unresolved": int(detour_stats["unresolved"]),
        "rrt_adaptive": {
            "runs": 0,
            "samples": 0,
            "rejected_samples": 0,
            "max_batch": 1,
            "mean_invalid_sample_rate": 0.0,
        },
    }
    active_positions = [
        position
        for position, item in enumerate(segments)
        if not _segment_is_empty(item)
    ]
    if len(active_positions) > 1:
        rng = np.random.default_rng(0x7A57)
        previous_park: Optional[List[float]] = None
        for order in range(1, len(active_positions)):
            deadline.check("object_axis_transition_start")
            previous_segment = segments[active_positions[order - 1]]
            next_segment = segments[active_positions[order]]
            theta_prev = list(previous_segment["theta"])
            theta_next = list(next_segment["theta"])
            previous_waypoints = list(previous_segment["trajectory"].waypoints)
            next_waypoints = list(next_segment["trajectory"].waypoints)
            q_prev = [float(value) for value in previous_waypoints[-1].q]
            q_next = [float(value) for value in next_waypoints[0].q]
            if (
                sweep is not None
                and len(q_prev) == len(q_next)
                and next_waypoints
            ):
                # Put the next slice on the same +/-2*pi branch as the seam so
                # both retreat legs interpolate the real short motion.
                q_next = _rewrap_trajectory_to_reference(
                    scenario.chain, next_segment["trajectory"], q_prev, q_next
                )
            if sweep is None:
                bridge = _failed_transition_bridge(
                    theta_prev,
                    theta_next,
                    sweep_error or "rotation sweep evaluator unavailable",
                    label=f"{order - 1}->{order}",
                )
            else:
                bridge = _plan_axis_transition(
                    sweep,
                    scenario.chain,
                    theta_prev,
                    theta_next,
                    q_prev,
                    q_next,
                    rng,
                    joint_step_rad=joint_step,
                    extra_parks=([previous_park] if previous_park is not None else ()),
                )
                if bridge.get("park_q") is not None:
                    previous_park = list(bridge["park_q"])
            bridges.append(bridge)
            transition_stats["seams"] += 1
            transition_stats["safe_seams"] += int(
                bool(bridge.get("segments"))
                and all(bool(item.get("collision_free")) for item in bridge["segments"])
            )
            transition_stats["retreated_seams"] += int(bool(bridge.get("retreat")))
            transition_stats["rrt_legs"] += int(bool(bridge.get("used_rrt")))
        if sweep is not None:
            transition_stats["collision_queries"] = int(sweep.queries)
        deadline.check("object_axis_transition_complete")

    rrt_items = [
        item
        for bridge in bridges
        for item in (bridge.get("rrt_stats") or [])
        if isinstance(item, Mapping)
    ]
    rrt_items.extend(
        item
        for entry in detour_stats["repaired"]
        for item in (entry.get("rrt_stats") or [])
        if isinstance(item, Mapping)
    )
    if rrt_items:
        samples = sum(int(item.get("samples", 0)) for item in rrt_items)
        rejected = sum(int(item.get("rejected_samples", 0)) for item in rrt_items)
        rates = [float(item.get("invalid_sample_rate", 0.0)) for item in rrt_items]
        transition_stats["rrt_adaptive"] = {
            "runs": len(rrt_items),
            "samples": samples,
            "rejected_samples": rejected,
            "max_batch": max(int(item.get("max_batch", 1)) for item in rrt_items),
            "mean_invalid_sample_rate": (
                float(sum(rates)) / float(len(rates)) if rates else 0.0
            ),
        }

    coverage = merge_coverage(segments, scenario.targets)
    trajectory = merge_trajectories(segments, coverage, bridges=bridges)
    merged_coverage = float(coverage.global_coverage)
    target_coverage = float(getattr(args, "target_coverage", 1.0))
    if trajectory.valid and merged_coverage + 1e-12 < target_coverage:
        trajectory.valid = False
    if merged_coverage + 1e-12 < target_coverage:
        warnings = list(trajectory.warnings)
        if not any(str(item).startswith("coverage_shortfall") for item in warnings):
            warnings.insert(
                0,
                "coverage_shortfall: global_coverage="
                f"{merged_coverage:.6f} target={target_coverage:.6f}",
            )
        trajectory.warnings = warnings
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
        "axis_transitions": transition_stats,
        "axis_detours": detour_stats["repaired"],
    }
