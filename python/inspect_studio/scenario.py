# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic reference scenario assembly for the offline CLI.

This module turns the four configuration documents into the objects the kernels
consume: a :class:`inspect_core.KinematicChain`, a :class:`inspect_core.Scene`,
a list of :class:`inspect_core.DetectionTarget`, a :class:`SensorModel` and the
Cartesian candidate pose set.

Why a dedicated module
----------------------
The CLI has to complete the whole chain
``config -> scene -> visibility pruning -> coverage -> planning -> collision``
from a shell command, with no test fixture in sight. Keeping the assembly here
(rather than inside ``cli.py``) means the scenario is unit-testable on its own
and that the CLI stays a thin orchestration layer. It is an addition to the
file list in ``docs/design/01`` §7 T05 (which names ``cli.py``/``config.py``/
``report.py``/``agent.py``/``sim/visualizer.py``); the alternative was a
1000-line CLI, so the split is deliberate and documented.

Determinism
-----------
Everything here is a pure function of the configuration documents:

* the candidate set is a fixed joint-space lattice, clamped to the joint limits
  declared in ``robot.json``;
* the ball-cage marker layout is the same Fibonacci sphere the T03 tests use;
* no ``time``, ``random`` or environment lookups are involved.

Two runs with the same configuration therefore produce byte-identical candidate
poses, and hence byte-identical exports.

Placeholders
------------
``configs/*.json`` ships with ``null`` / ``"TODO_CONFIRM"`` in the *formal*
fields (robot model, FOV, calibration, ...) and with concrete values in the
``simulation_assumptions`` blocks, which are explicitly labelled as simulation
assumptions in the JSON itself. This module reads the formal fields first and
only falls back to the ``simulation_assumptions`` block, recording which source
each value came from in :attr:`Scenario.value_sources` so the report can print
it instead of hiding a default.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import inspect_core as core

from .config import (
    ConfigError,
    LoadedConfig,
    PLACEHOLDER_STRING,
)

__all__ = [
    "PLATE_TOP_Z_MM",
    "REFERENCE_TARGET_COLUMNS",
    "REFERENCE_TARGET_ROWS",
    "Scenario",
    "build_fidelity_profile",
    "build_kinematics",
    "build_scenario",
    "build_sensor",
    "build_targets",
    "candidate_joint_angles",
    "probe_kernel_params",
    "ObjectAxisMeta",
]

#: Number of markers in the reference ball cage when the config is silent.
_DEFAULT_MARKER_COUNT = 8

#: Height of the workpiece top face in the world frame (mm). The workpiece box
#: sits on the cell floor, so its top face is at ``height_mm / 2`` when the box
#: is centred on the origin in Z; the reference cell lifts it to this value so
#: the sensor's 350-650 mm depth of field is usable.
PLATE_TOP_Z_MM = 100.0

#: Reference sampling window on the workpiece top face, in mm, expressed as
#: (x0, x1, y0, y1). Three rows by three columns of points is enough to exercise
#: multi-station ordering (a single station cannot cover it) while keeping the
#: CLI fast enough for the test suite.
REFERENCE_TARGET_COLUMNS: Tuple[float, ...] = (220.0, 340.0, 460.0)
REFERENCE_TARGET_ROWS: Tuple[float, ...] = (-280.0, -180.0, -80.0)

#: Joint-space lattice used to generate Cartesian candidate poses. The values
#: cover the shoulder/elbow/wrist span that the reference cell can reach; each
#: lattice point is pushed through forward kinematics, so ``q -> pose`` is exact
#: by construction and the planner's IK never chases an unreachable pose.
_LATTICE_JOINT_0: Tuple[float, ...] = (-0.6, -0.3, 0.0, 0.3, 0.6, 0.9, 1.2)
_LATTICE_JOINT_1: Tuple[float, ...] = (1.2, 1.5)
_LATTICE_JOINT_2: Tuple[float, ...] = (-1.4, -0.9)
_LATTICE_FIXED_TAIL: Tuple[float, float, float] = (0.0, 1.4, 0.0)


# ---------------------------------------------------------------------------
# Fidelity
# ---------------------------------------------------------------------------
# There is deliberately no tier -> FidelityLevel table here. The kernel owns it
# (`LevelFromString`), `make_fidelity_profile` needs nothing else, and a second
# table on this side would be a mapping nobody maintains that still looks
# authoritative the day a tier is added.


def build_fidelity_profile(
    config: LoadedConfig,
    level: Optional[str] = None,
) -> Tuple[core.FidelityProfile, Dict[str, Any]]:
    """Builds the kernel :class:`FidelityProfile` for one tier.

    The profile is produced by the kernel (``make_fidelity_profile``) and the
    payload is that same profile serialized back (``fidelity_profile_json_of``).
    Nothing is copied field by field, so the report can never describe a
    different profile from the one the kernels ran with.

    This used to be a manual copy: the kernel returned JSON text, ``json.loads``
    turned it into a dict, and eight members were assigned onto a fresh
    ``FidelityProfile``. The struct has seventeen. The nine that were skipped
    included ``optical_degradation``, which ``fidelity.json`` switches on for the
    ``mid`` and ``high`` tiers -- so the report printed
    ``optical_degradation: true`` while every visibility and quality computation
    ran with it ``false``. Nothing noticed because the matching intensity is
    ``null`` and therefore multiplies by exactly 1.0; the divergence was real but
    invisible in the numbers.

    Args:
        config: The loaded configuration.
        level: Tier override; defaults to ``config.fidelity_level``.

    Returns:
        ``(profile, payload)`` where ``payload`` is the serialized form of the
        very profile returned (embedded in the report for auditability).

    Raises:
        ConfigError: On an unknown tier name; the kernel owns the tier table.
    """
    tier = level or config.fidelity_level
    profile = core.make_fidelity_profile(config.fidelity_json(), tier)
    payload = json.loads(core.fidelity_profile_json_of(profile))
    return profile, payload


# ---------------------------------------------------------------------------
# Robot / kinematics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ObjectAxisMeta:
    """Python-side grid metadata for one workpiece-carrying axis.

    Grid parameters deliberately stay out of the frozen C++
    ``ExternalAxisSpec`` wire shape; only the rigid mount information crosses
    the boundary. ``kind`` is the lower-case config spelling, which is what the
    grid generator compares.
    """

    index: int
    id: str
    kind: str
    limit_min: float
    limit_max: float
    grid_step: float
    grid_max: int


def _carried_axis_error(field_path: str) -> ConfigError:
    """The original T04-2c fail-loud error, kept byte-identical for no-mount axes."""
    return ConfigError(
        f"{field_path}.carried_object=true is not supported: workpiece-side "
        "axes require transforming the target point set, which this build "
        "does not implement (fail loud, never silently ignore)",
        field=f"{field_path}.carried_object",
        violations=[
            {
                "field": f"{field_path}.carried_object",
                "message": "only axes carrying the manipulator are supported",
            }
        ],
    )


def _axis_limits(low: Any, high: Any, field_path: str) -> Tuple[float, float]:
    """Validates one external axis range: numeric, finite, and ordered.

    A NaN limit used to slip through ``float()`` (every comparison against NaN
    is false), and an inverted range produced an empty grid that only surfaced
    much later as "no coverage reports to merge" with no hint at the real
    field. Both are rejected here, at the source.
    """
    values: List[float] = []
    for name, raw in (("limit_min", low), ("limit_max", high)):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ConfigError(
                f"{field_path}.{name} must be numeric",
                field=f"{field_path}.{name}",
                violations=[
                    {"field": f"{field_path}.{name}", "message": "numeric value required"}
                ],
            )
        value = float(raw)
        if not math.isfinite(value):
            raise ConfigError(
                f"{field_path}.{name} must be finite",
                field=f"{field_path}.{name}",
                violations=[
                    {"field": f"{field_path}.{name}", "message": "finite value required"}
                ],
            )
        values.append(value)
    if values[0] >= values[1]:
        raise ConfigError(
            f"{field_path}.limit_min must be smaller than limit_max "
            f"(got {values[0]} >= {values[1]})",
            field=field_path,
            violations=[
                {
                    "field": field_path,
                    "reason": "inverted_limits",
                    "message": "limit_min must be < limit_max",
                }
            ],
        )
    return values[0], values[1]


def _axis_pose(value: Any, field_path: str) -> core.Pose:
    """Parses a w-first rigid pose, failing with the original carried-axis error."""
    try:
        if not isinstance(value, Mapping):
            raise _carried_axis_error(field_path)
        position = value.get("position_mm")
        orientation = value.get("orientation_wxyz")
        if not isinstance(position, (list, tuple)) or len(position) != 3:
            raise _carried_axis_error(field_path)
        if not isinstance(orientation, (list, tuple)) or len(orientation) != 4:
            raise _carried_axis_error(field_path)
        pos = np.asarray(position, dtype=float)
        quat = np.asarray(orientation, dtype=float)
        if not np.all(np.isfinite(pos)) or not np.all(np.isfinite(quat)):
            raise _carried_axis_error(field_path)
        pose = core.Pose()
        pose.position = pos
        pose.orientation = quat  # setter normalises; rejects a zero quaternion
        return pose
    except (TypeError, ValueError, core.InspectRuntimeError) as exc:
        raise _carried_axis_error(field_path) from exc


def _external_axes(
    config: LoadedConfig,
    *,
    meta: Optional[List[ObjectAxisMeta]] = None,
) -> List[core.ExternalAxisSpec]:
    """Builds :class:`ExternalAxisSpec` objects from ``robot.json``.

    The shipped configuration declares ``external_axes: []`` (D1: first release
    ships none), in which case this returns an empty list and the chain is
    byte-for-byte identical to the pre-wiring reference scenario. When entries
    are present, they use the frozen element schema at
    ``robot._notes._external_axes_element_schema``: ``id`` (string), ``kind``
    (``linear`` / ``rotational``), ``limit_min`` / ``limit_max`` (numbers),
    ``enabled`` (bool) and ``carried_object`` (bool).

    An axis that carries the *workpiece* is only admitted when it opts in with
    a finite ``mount_pose``. Without one it is rejected here with the original
    ``CONFIG_INVALID`` message and details, so the T04/T12 fail-loud contracts
    stay byte-identical. A workpiece axis never enters the manipulator chain
    (see :func:`build_kinematics`); its ``grid_step``/``grid_max`` are recorded
    in ``meta`` for the Python-side分片编排.
    """
    raw = config.documents["robot"].get("external_axes") or []
    if not isinstance(raw, list) or not raw:
        return []

    axes: List[core.ExternalAxisSpec] = []
    for index, item in enumerate(raw):
        field_path = f"robot.external_axes[{index}]"
        if not isinstance(item, Mapping):
            raise ConfigError(
                f"{field_path} must be an object",
                field=field_path,
                violations=[{"field": field_path, "message": "expected an object"}],
            )
        axis_id = str(item.get("id") or f"external_axis_{index}")
        kind_raw = str(item.get("kind") or "").strip().lower()
        if kind_raw in ("rotational", "rotary", "rotation"):
            kind = core.AxisKind.ROTATIONAL
        elif kind_raw in ("linear", "prismatic", "translation"):
            kind = core.AxisKind.LINEAR
        else:
            raise ConfigError(
                f"{field_path}.kind must be linear or rotational, got {kind_raw!r}",
                field=f"{field_path}.kind",
                violations=[
                    {"field": f"{field_path}.kind", "message": "unsupported axis kind"}
                ],
            )
        low = item.get("limit_min")
        high = item.get("limit_max")
        if low is None or high is None:
            raise ConfigError(
                f"{field_path} is missing limit_min/limit_max",
                field=field_path,
                violations=[
                    {"field": field_path, "message": "numeric limits are required"}
                ],
            )
        limit_min, limit_max = _axis_limits(low, high, field_path)

        axis = core.ExternalAxisSpec()
        axis.id = axis_id
        axis.kind = kind
        axis.limit_min = limit_min
        axis.limit_max = limit_max
        axis.enabled = bool(item.get("enabled", False))
        axis.carried_object = bool(item.get("carried_object", False))

        if axis.carried_object:
            # Explicit opt-in only. Missing / null / non-finite mount keeps the
            # original fail-loud error verbatim.
            axis.mount_pose = _axis_pose(item.get("mount_pose"), field_path)
            axis.has_mount_pose = True
            axis.object_mount = _axis_pose(
                item["object_mount"], field_path
            ) if item.get("object_mount") is not None else core.Pose()
            step_raw = item.get("grid_step")
            try:
                step = float(step_raw)
            except (TypeError, ValueError) as exc:
                raise _carried_axis_error(field_path) from exc
            if not math.isfinite(step) or step <= 0.0:
                raise _carried_axis_error(field_path)
            max_raw = item.get("grid_max", 64)
            try:
                grid_max = int(max_raw)
            except (TypeError, ValueError) as exc:
                raise _carried_axis_error(field_path) from exc
            if grid_max < 1:
                raise _carried_axis_error(field_path)
            if meta is not None:
                meta.append(
                    ObjectAxisMeta(
                        index=len(axes),
                        id=axis_id,
                        kind="rotational" if kind == core.AxisKind.ROTATIONAL else "linear",
                        limit_min=axis.limit_min,
                        limit_max=axis.limit_max,
                        grid_step=step,
                        grid_max=grid_max,
                    )
                )
        axes.append(axis)

    carrying = [axis for axis in axes if axis.carried_object and axis.has_mount_pose]
    if carrying and any(
        axis.enabled and not axis.carried_object for axis in axes
    ):
        raise ConfigError(
            "robot.external_axes mixes workpiece-side and manipulator-side "
            "enabled axes; this build supports only one carriage kind",
            field="robot.external_axes",
            violations=[
                {
                    "field": "robot.external_axes",
                    "reason": "mixed_carriage",
                    "message": "mixed workpiece-side and manipulator-side axes",
                }
            ],
        )
    return axes


def _flange_to_sensor_payload(config: LoadedConfig) -> Dict[str, Any]:
    """Resolved flange -> sensor transform (formal robot fields, then assumptions).

    Mirrors the payload writer in ``cli.py`` so the URDF-backed kernel chain
    applies the exact rigid offset the Studio composes onto its URDF tool frame.
    """
    def _pick(section: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        translation = section.get("translation_mm") or {}
        rotation = section.get("rotation_quat") or {}
        xyz = [translation.get("x"), translation.get("y"), translation.get("z")]
        quat = [rotation.get("qw"), rotation.get("qx"), rotation.get("qy"), rotation.get("qz")]
        if any(value is None or isinstance(value, bool) for value in xyz + quat):
            return None
        return {
            "translation_mm": [float(value) for value in xyz],
            "quaternion_wxyz": [float(value) for value in quat],
        }

    robot = config.documents["robot"]
    formal = _pick(robot.get("flange_to_sensor") or {})
    if formal is not None:
        return formal
    assumptions = config.simulation_assumptions("robot").get("flange_to_sensor", {})
    assumed = _pick(assumptions or {})
    if assumed is not None:
        return assumed
    return {"translation_mm": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}


def _urdf_chain(config: LoadedConfig, urdf_path: Optional[str]) -> Optional[core.KinematicChain]:
    """Builds the kernel chain from a URDF when one is supplied.

    The kernel evaluates URDF joints with the standard convention
    ``T_parent * T_origin * R(axis, q)``; the flange -> sensor offset from
    robot.json is then applied as the tool transform so chain FK returns the
    scanner frame.  Joint limits are the intersection of the URDF and the
    configured limits so a tighter planning assumption is never widened.
    """
    if not urdf_path:
        return None
    from sim.scene_builder import SceneBuilder

    parsed = SceneBuilder().load_urdf(str(urdf_path))
    chain = core.KinematicChain.from_parsed_urdf_json(json.dumps(parsed))
    payload = _flange_to_sensor_payload(config)
    tool = core.Pose()
    tool.position = payload["translation_mm"]
    tool.orientation = payload["quaternion_wxyz"]
    chain.set_tool_transform(tool.to_isometry())

    configured = _joint_limits(config)
    parsed_limits: List[Tuple[float, float]] = []
    for joint in parsed.get("joints", []):
        if str(joint.get("type", "revolute")) == "fixed":
            continue
        lower = joint.get("limit_lower_rad")
        upper = joint.get("limit_upper_rad")
        if not isinstance(lower, (int, float)) or not isinstance(upper, (int, float)):
            lower, upper = -math.pi, math.pi
        parsed_limits.append((float(lower), float(upper)))
    if len(parsed_limits) == chain.dof() and len(configured) >= chain.dof():
        lower: List[float] = []
        upper: List[float] = []
        for index in range(chain.dof()):
            low = max(parsed_limits[index][0], float(configured[index][0]))
            high = min(parsed_limits[index][1], float(configured[index][1]))
            if low >= high:
                low, high = parsed_limits[index]
            lower.append(low)
            upper.append(high)
        chain.set_joint_limits(lower, upper)
    return chain


def build_kinematics(
    config: LoadedConfig, urdf_path: Optional[str] = None
) -> core.KinematicChain:
    """Builds the chain from robot.json, or from a URDF when one is supplied.

    ``KinematicChain.from_simulation_config`` reads the formal ``dh_parameters``
    / ``joints`` fields and falls back to ``simulation_assumptions`` only for the
    values that are still placeholders, which is exactly the behaviour the T03
    and T04 kernels already rely on. Configured external axes (``external_axes``)
    are appended to the chain so the CLI path matches what the T04-2c tests build
    by hand; the shipped empty list leaves the reference scenario unchanged.

    Args:
        config: The loaded configuration.
        urdf_path: Optional URDF model. When given, the chain is built from its
            joint origins/axes/limits (development rule 3: URDF is the preferred
            robot input) instead of the DH assumption block.

    Returns:
        The chain, with ``dof()`` equal to ``robot.dof``.
    """
    urdf_chain = _urdf_chain(config, urdf_path)
    chain = urdf_chain if urdf_chain is not None else core.KinematicChain.from_simulation_config(config.robot_json())
    dof = config.dof()
    if chain.dof() != dof:
        raise ConfigError(
            f"kinematics chain reports dof={chain.dof()} but robot.json declares "
            f"dof={dof}",
            field="robot.robot.dof",
            violations=[
                {
                    "field": "robot.robot.dof",
                    "message": f"chain dof {chain.dof()} != configured dof {dof}",
                }
            ],
        )
    for axis in _external_axes(config):
        # A workpiece-side axis moves the target geometry, not the sensor. It
        # must never enter chain_, otherwise Planner would apply the opposite
        # kinematics convention (and reject carriedObject outright).
        if axis.carried_object:
            continue
        chain.add_external_axis(axis)
    return chain


def _joint_limits(config: LoadedConfig) -> List[Tuple[float, float]]:
    """Reads joint limits, preferring the formal fields over the assumptions.

    Returns:
        One ``(q_min, q_max)`` tuple per joint; joints without limits fall back
        to a full turn, which is what "no limit declared" means for a revolute
        joint.
    """
    joints = config.documents["robot"].get("joints", [])
    limits: List[Tuple[float, float]] = []
    for index, joint in enumerate(joints if isinstance(joints, list) else []):
        if not isinstance(joint, Mapping):
            continue
        low = joint.get("q_min_rad")
        high = joint.get("q_max_rad")
        if isinstance(low, (int, float)) and isinstance(high, (int, float)):
            limits.append((float(low), float(high)))
            continue
        assumed = config.simulation_assumptions("robot").get("joint_limits_rad")
        if isinstance(assumed, list) and index < len(assumed):
            pair = assumed[index]
            if isinstance(pair, list) and len(pair) == 2:
                limits.append((float(pair[0]), float(pair[1])))
                continue
        limits.append((-math.pi, math.pi))
    return limits


def candidate_joint_angles(config: LoadedConfig) -> List[List[float]]:
    """Returns deterministic candidates, preserving the historic default lattice.

    An omitted ``candidate_pose_count`` intentionally keeps the fixed 7x2x2
    lattice. An explicit count switches to seeded uniform joint-space samples so
    the configured count is both effective and reproducible.
    """
    limits = _joint_limits(config)
    dof = config.dof()
    requested = config.candidate_pose_count()

    def clamp(index: int, value: float) -> float:
        if index >= len(limits):
            return value
        low, high = limits[index]
        return min(max(value, low), high)

    lattice: List[List[float]] = []
    for q0 in _LATTICE_JOINT_0:
        for q1 in _LATTICE_JOINT_1:
            for q2 in _LATTICE_JOINT_2:
                values = [q0, q1, q2] + list(_LATTICE_FIXED_TAIL)
                lattice.append([clamp(index, values[index]) for index in range(dof)])

    if requested is not None:
        rng = random.Random(config.seed())
        if requested <= len(lattice):
            rng.shuffle(lattice)
            return lattice[:requested]
        return lattice + [
            [
                clamp(index, rng.uniform(low, high))
                for index, (low, high) in enumerate(limits[:dof])
            ]
            for _ in range(requested - len(lattice))
        ]
    return lattice


# ---------------------------------------------------------------------------
# Sensors and scene
# ---------------------------------------------------------------------------
def build_sensor(config: LoadedConfig, sensor_type: str) -> core.SensorModel:
    """Builds one structured-light sensor model from ``sensors.json``.

    Args:
        config: The loaded configuration.
        sensor_type: ``area_structured_light`` or ``multi_line_structured_light``.

    Returns:
        The sensor model.

    Raises:
        ConfigError: On an unsupported sensor type.
    """
    if sensor_type == "area_structured_light":
        return core.make_area_sensor(config.sensors_json())
    if sensor_type == "multi_line_structured_light":
        return core.make_multiline_sensor(config.sensors_json())
    raise ConfigError(
        f"unknown sensor type {sensor_type!r}",
        field="sensors.active_sensor",
        violations=[
            {
                "field": "sensors.active_sensor",
                "message": f"unknown sensor type {sensor_type!r}",
            }
        ],
    )


def _box_mesh(
    mesh_id: str,
    center: Tuple[float, float, float],
    half_extents: Tuple[float, float, float],
) -> Tuple[core.Mesh, Dict[str, Any]]:
    """Builds a closed axis-aligned box (12 triangles, 24 vertices) plus its dict.

    Winding matters, and getting it backwards was a real defect, not a
    cosmetic one:

    * ``sim.scan_coverage`` culls back faces with ``n . (sensor - p) > 0``.  The
      previous ordering produced *inward* normals, so the coverage overlay lit
      the far side of the workpiece and left the side facing the scanner dark
      -- "areas I can measure are not highlighted, areas I cannot are";
    * Open3D derives shading normals from the same winding, so the stand-in box
      was lit from the inside.

    The box is built with **four vertices per face, not eight shared corners**,
    because ``Mesh.normals`` is load bearing: the kernel interpolates it on
    scene-surface raycasts (:func:`RayHitSurface`).  Eight shared corners force
    every vertex normal to be a cube diagonal, which tilts the interpolated
    normal by up to 45 degrees near a face edge and changes measurability
    there.  Four per face gives exact ``+Z`` on the top face -- the surface the
    reference targets sit on -- and exact lateral normals elsewhere.

    Args:
        mesh_id: Stable mesh identifier.
        center: Box centre in the world frame (mm).
        half_extents: Half sizes along X, Y and Z (mm).

    Returns:
        ``(mesh, dataset)``; the dataset form is JSON-serialisable for the
        report and the visualizer.
    """
    cx, cy, cz = center
    hx, hy, hz = half_extents
    #: ``(normal, four corners counter-clockwise seen from outside)``.  Corner
    #: components are signed unit offsets on (x, y, z) in that order.
    faces: Tuple[Tuple[Tuple[float, float, float], Tuple[Tuple[float, float, float], ...]], ...] = (
        ((0.0, 0.0, 1.0), ((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))),
        ((0.0, 0.0, -1.0), ((-1, -1, -1), (-1, 1, -1), (1, 1, -1), (1, -1, -1))),
        ((0.0, -1.0, 0.0), ((-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1))),
        ((0.0, 1.0, 0.0), ((-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1))),
        ((1.0, 0.0, 0.0), ((1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1))),
        ((-1.0, 0.0, 0.0), ((-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1))),
    )
    vertices: List[List[float]] = []
    normals: List[List[float]] = []
    triangles: List[List[int]] = []
    for normal, corners in faces:
        base = len(vertices)
        for x_sign, y_sign, z_sign in corners:
            vertices.append(
                [cx + x_sign * hx, cy + y_sign * hy, cz + z_sign * hz]
            )
            normals.append([float(normal[0]), float(normal[1]), float(normal[2])])
        triangles.extend(
            [[base, base + 1, base + 2], [base, base + 2, base + 3]]
        )
    mesh = core.Mesh()
    mesh.id = mesh_id
    mesh.vertices = vertices
    mesh.normals = normals
    mesh.triangles = triangles
    dataset = {
        "id": mesh_id,
        "vertices": vertices,
        "triangles": triangles,
    }
    return mesh, dataset


def _ball_cage_markers(config: LoadedConfig) -> Tuple[core.MarkerSet, Dict[str, Any], str]:
    """Builds the deterministic Fibonacci-sphere ball cage (cage-local frame).

    Formal fields (``ball_cage.marker_count`` / ``layout_params``) win when they
    are filled in; otherwise the explicitly-labelled ``simulation_assumptions``
    block is used.

    Args:
        config: The loaded configuration.

    Returns:
        ``(marker_set, dataset, source)`` where ``source`` names the block the
        values came from.
    """
    cage = config.documents["cell"].get("ball_cage", {}) or {}
    assumptions = config.simulation_assumptions("cell").get("ball_cage", {}) or {}

    def pick(formal_key: str, assumption_key: Optional[str] = None) -> Tuple[Any, str]:
        value = cage.get(formal_key)
        if value is not None and value != PLACEHOLDER_STRING:
            return value, "ball_cage"
        key = assumption_key or formal_key
        return assumptions.get(key), "simulation_assumptions"

    layout_params = cage.get("layout_params", {}) or {}
    count, count_source = pick("marker_count")
    radius, _ = pick("radius_mm", "radius_mm")
    diameter, _ = pick("marker_diameter_mm")
    prefix = layout_params.get("id_prefix")
    prefix_source = "ball_cage.layout_params"
    if not isinstance(prefix, str) or prefix == PLACEHOLDER_STRING:
        prefix, prefix_source = assumptions.get("id_prefix"), "simulation_assumptions"
    if isinstance(layout_params.get("radius_mm"), (int, float)):
        radius = layout_params["radius_mm"]

    if not isinstance(count, int) or count <= 0:
        count = _DEFAULT_MARKER_COUNT
        count_source = "reference_default"
    if not isinstance(radius, (int, float)) or radius <= 0:
        radius = 60.0
    if not isinstance(diameter, (int, float)) or diameter <= 0:
        diameter = 8.0
    if not isinstance(prefix, str) or not prefix:
        prefix = "sim_marker"

    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    positions: List[List[float]] = []
    ids: List[str] = []
    for index in range(int(count)):
        y = 1.0 - (2.0 * index) / max(1, int(count) - 1) if count > 1 else 0.0
        ring = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden_angle * index
        positions.append(
            [
                float(radius) * ring * math.cos(theta),
                float(radius) * y,
                float(radius) * ring * math.sin(theta),
            ]
        )
        ids.append(f"{prefix}:{index:04d}")

    markers = core.MarkerSet()
    markers.positions = positions
    markers.ids = ids
    markers.diameter_mm = float(diameter)
    dataset = {
        "ids": ids,
        "positions": positions,
        "diameter_mm": float(diameter),
        "layout": "fibonacci_sphere",
        "radius_mm": float(radius),
    }
    source = (
        "simulation_assumptions"
        if count_source == "simulation_assumptions"
        else count_source
    )
    if prefix_source == "simulation_assumptions":
        source = "simulation_assumptions"
    return markers, dataset, source


def _quaternion_component(
    rotation: Mapping[str, Any], key: str, default: float, field_path: str
) -> float:
    """Reads one wxyz component, treating an explicit ``0.0`` as a real value.

    ``mapping.get(key, default) or default`` silently rewrites a legal zero
    component into the identity default. A 180 degree rotation has ``qw == 0``
    (the shipped ``cell.json`` tracker cameras are exactly that), so the
    truthiness shortcut turned ``[0, 0, 1, 0]`` into the non-unit
    ``[1, 0, 1, 0]`` and swung every tracker camera by 90 degrees. Absence must
    be tested with ``is None``; anything else non-numeric fails loud.
    """
    value = rotation.get(key)
    if value is None:
        return float(default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(
            f"{field_path}.{key} must be numeric",
            field=f"{field_path}.{key}",
            violations=[
                {"field": f"{field_path}.{key}", "message": "numeric value required"}
            ],
        )
    component = float(value)
    if not math.isfinite(component):
        raise ConfigError(
            f"{field_path}.{key} must be finite",
            field=f"{field_path}.{key}",
            violations=[
                {"field": f"{field_path}.{key}", "message": "finite value required"}
            ],
        )
    return component


def _positive_fov(camera: Mapping[str, Any], field_path: str) -> float:
    """Reads ``fov_deg`` without letting ``0`` fall through to the default."""
    value = camera.get("fov_deg")
    if value is None:
        return 60.0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(
            f"{field_path}.fov_deg must be numeric",
            field=f"{field_path}.fov_deg",
            violations=[
                {"field": f"{field_path}.fov_deg", "message": "numeric value required"}
            ],
        )
    fov = float(value)
    if not math.isfinite(fov) or fov <= 0.0 or fov >= 180.0:
        raise ConfigError(
            f"{field_path}.fov_deg must be finite and inside (0, 180)",
            field=f"{field_path}.fov_deg",
            violations=[
                {"field": f"{field_path}.fov_deg", "message": "0 < fov_deg < 180"}
            ],
        )
    return fov


def _tracker_cameras(config: LoadedConfig) -> Tuple[List[Dict[str, Any]], str]:
    """Returns the Tracker camera poses used for visualization.

    The cameras are placed in the *dataset* only; they are not written into
    ``Scene.cameras`` because the visibility checker is already configured from
    ``cell.json`` and a second registration of the same hardware would be
    ambiguous.

    Args:
        config: The loaded configuration.

    Returns:
        ``(cameras, source)`` with each camera as
        ``{id, position_mm, quaternion_wxyz, fov_deg, attached_to_arm}``.
    """
    tracker = config.documents["cell"].get("tracker", {}) or {}
    assumptions = config.simulation_assumptions("cell").get("tracker", {}) or {}

    formal = tracker.get("cameras")
    use_formal = (
        isinstance(formal, list)
        and len(formal) > 0
        and all(
            isinstance(item, Mapping) and item.get("id") != PLACEHOLDER_STRING
            for item in formal
        )
    )
    source_list = formal if use_formal else assumptions.get("cameras", [])
    source = "tracker.cameras" if use_formal else "simulation_assumptions"

    cameras: List[Dict[str, Any]] = []
    for index, camera in enumerate(source_list if isinstance(source_list, list) else []):
        if not isinstance(camera, Mapping):
            continue
        field_path = f"{source}[{index}]"
        extrinsic = camera.get("extrinsic", {}) or {}
        translation = extrinsic.get("translation_mm", {}) or {}
        rotation = extrinsic.get("rotation_quat", {}) or {}
        position = [
            float(translation.get("x", 0.0) or 0.0),
            float(translation.get("y", 0.0) or 0.0),
            float(translation.get("z", 0.0) or 0.0),
        ]
        quaternion = [
            _quaternion_component(rotation, "qw", 1.0, field_path),
            _quaternion_component(rotation, "qx", 0.0, field_path),
            _quaternion_component(rotation, "qy", 0.0, field_path),
            _quaternion_component(rotation, "qz", 0.0, field_path),
        ]
        # The kernel visibility checker treats the camera's local +Z as the
        # optical axis, while every Open3D/DearPyGui preview looks along -Z.
        # Publish a *separate* preview pose rotated 180 deg about the local Y
        # axis (q * Ry(pi)); the original quaternion still drives the 3D body
        # and the planner's visibility verdict, so no convention is mixed.
        w, x, y, z = quaternion
        preview_quaternion = [-y, -z, w, x]
        cameras.append(
            {
                "id": str(camera.get("id") or f"camera_{index}"),
                "position_mm": position,
                "quaternion_wxyz": quaternion,
                "preview_quaternion_wxyz": preview_quaternion,
                "fov_deg": _positive_fov(camera, field_path),
                "attached_to_arm": bool(camera.get("attached_to_arm", False)),
            }
        )
    return cameras, source


def build_targets(
    config: LoadedConfig, spec_path: Optional[str] = None
) -> Tuple[List[core.DetectionTarget], Dict[str, Any]]:
    """Builds detection targets, from a spec when given, else the reference grid.

    With ``spec_path=None`` (the CLI default) this builds the historic 3x3
    reference target on the workpiece top face, keeping every golden trajectory
    SHA256 valid. With a spec path it delegates to
    :func:`inspect_studio.target_spec.build_targets_from_spec`, which drives the
    three C++ ``TargetNormalizer`` adapters (D5) so CAD faces, point-cloud ROIs
    and parametric features become reachable from a shell command.

    Args:
        config: The loaded configuration.
        spec_path: Optional path to a detection-target JSON spec.

    Returns:
        ``(targets, dataset)``; the dataset holds the point ids and positions
        for the report and the coverage heat-map.
    """
    if spec_path:
        # Lazy import keeps the reference path free of any extra module load.
        from .target_spec import build_targets_from_spec, load_target_spec

        document = load_target_spec(spec_path)
        spec_targets, target_datasets = build_targets_from_spec(
            document, config.seed()
        )
        return spec_targets, target_datasets

    # A configured workpiece and no spec is not a smaller version of a plan, it
    # is a category error: the reference grid is a 3x3 lattice pinned to the
    # *reference box* top face at z = PLATE_TOP_Z_MM, and an imported mesh is at
    # some other place with some other topology. Sampling that grid on a real
    # part puts points in mid-air or inside the material, and the coverage figure
    # that comes out describes nothing. Refusing is the only honest answer; the
    # message names the flag that fixes it.
    if config.workpiece_mesh_path():
        raise ConfigError(
            "a workpiece mesh is configured but no detection target was given: "
            f"the reference 3x3 grid is defined on the stand-in box top face "
            f"(z = {PLATE_TOP_Z_MM:g} mm) and does not correspond to an imported "
            "mesh; pass --target-spec to say which faces/regions of the mesh are "
            "to be inspected",
            field="cell.scene.workpiece_mesh_path",
            violations=[
                {
                    "field": "cell.scene.workpiece_mesh_path",
                    "message": "workpiece mesh requires --target-spec",
                }
            ],
        )

    x0, x1 = REFERENCE_TARGET_COLUMNS[0], REFERENCE_TARGET_COLUMNS[-1]
    y0, y1 = REFERENCE_TARGET_ROWS[0], REFERENCE_TARGET_ROWS[-1]
    width = float(x1 - x0)
    height = float(y1 - y0)
    area_mm2 = width * height
    density = config.sampling_density_per_mm2()
    if density is None:
        grid_columns = tuple(float(value) for value in REFERENCE_TARGET_COLUMNS)
        grid_rows = tuple(float(value) for value in REFERENCE_TARGET_ROWS)
        sample_count = len(grid_columns) * len(grid_rows)
        density_source = "reference_default"
        density_value = sample_count / area_mm2
        positions = [
            [column, row, PLATE_TOP_Z_MM]
            for row in grid_rows
            for column in grid_columns
        ]
    else:
        sample_count = max(1, int(math.ceil(area_mm2 * density)))
        columns = max(1, int(math.ceil(math.sqrt(sample_count * width / height))))
        rows = max(1, int(math.ceil(sample_count / columns)))
        positions = []
        for index in range(sample_count):
            row = index // columns
            column = index % columns
            positions.append(
                [
                    x0 + width * (column + 0.5) / columns,
                    y0 + height * (row + 0.5) / rows,
                    PLATE_TOP_Z_MM,
                ]
            )
        density_source = "cell.scene.sampling_density_per_mm2"
        density_value = sample_count / area_mm2

    normals: List[List[float]] = [[0.0, 0.0, 1.0] for _ in positions]
    weights: List[float] = [1.0 for _ in positions]
    ids: List[str] = [f"p{index:02d}" for index in range(len(positions))]

    samples = core.SamplePointSet()
    samples.positions = positions
    samples.normals = normals
    samples.weights = weights
    samples.ids = ids

    tolerance = core.Tolerance()
    tolerance.position_tol_mm = 0.05
    tolerance.angular_tol_rad = 0.35
    tolerance.coverage_threshold = 1.0

    target = core.DetectionTarget()
    target.id = "reference_top_face"
    target.kind = core.TargetKind.CAD_FACE
    target.samples = samples
    target.tolerance = tolerance

    dataset = {
        "id": target.id,
        "kind": "CAD_FACE",
        "point_ids": ids,
        "positions": positions,
        "normals": normals,
        "coverage_threshold": 1.0,
        "sampling_area_mm2": area_mm2,
        "sampling_density_per_mm2": density_value,
        "configured_sampling_density_per_mm2": density,
        "sampling_density_source": density_source,
        "sampling_version": "reference-grid-v1",
        "source_kind": "reference_only",
        "tolerance": {
            "position_tol_mm": float(tolerance.position_tol_mm),
            "angular_tol_rad": float(tolerance.angular_tol_rad),
            "coverage_threshold": float(tolerance.coverage_threshold),
        },
    }
    return [target], [dataset]


def _face_normals(
    vertices: Sequence[Sequence[float]], triangles: Sequence[Sequence[int]]
) -> List[List[float]]:
    """Area-weighted per-vertex normals for a triangle mesh without them.

    ``Mesh.normals`` is load bearing: the kernel interpolates it on scene
    raycasts, so an empty normal array silently degrades every incidence and
    occlusion verdict. ``SceneBuilder.load_mesh`` only forwards normals the file
    already carried, and STL never carries vertex normals -- a welded soup would
    therefore reach the kernel bare.

    STL is a triangle soup (every triangle owns its three vertices), so the
    accumulation below reproduces the exact face normal per vertex. A welded mesh
    (PLY/OBJ sharing vertices) gets the usual area-weighted smoothing across
    shared edges, which is the same approximation Open3D's
    ``compute_vertex_normals`` makes; edges between smooth and sharp faces are
    the known cost of accepting n-gon meshes at all.

    Args:
        vertices: Vertex positions (mm).
        triangles: Zero-based vertex index triples.

    Returns:
        One unit normal per vertex, in vertex order.
    """
    accumulated = [[0.0, 0.0, 0.0] for _ in vertices]
    for a, b, c in triangles:
        p0 = vertices[int(a)]
        p1 = vertices[int(b)]
        p2 = vertices[int(c)]
        ux, uy, uz = (p1[i] - p0[i] for i in range(3))
        vx, vy, vz = (p2[i] - p0[i] for i in range(3))
        # Un-normalised cross product: its length is twice the triangle area, so
        # summing it weights each face by area, as the name says.
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        for index in (int(a), int(b), int(c)):
            accumulated[index][0] += nx
            accumulated[index][1] += ny
            accumulated[index][2] += nz
    out: List[List[float]] = []
    for nx, ny, nz in accumulated:
        length = math.sqrt(nx * nx + ny * ny + nz * nz)
        if length <= 0.0:
            # A degenerate fan (collinear vertices) has no direction to report;
            # +Z keeps the array well-formed instead of injecting NaN.
            out.append([0.0, 0.0, 1.0])
        else:
            out.append([nx / length, ny / length, nz / length])
    return out


def _workpiece_mesh(
    config: LoadedConfig, dimensions: Dict[str, float]
) -> Tuple[core.Mesh, Dict[str, Any]]:
    """Loads ``scene.workpiece_mesh_path``, else builds the reference stand-in box.

    ``docs/design/02-接口契约与配置规范.md`` lists ``scene.workpiece_mesh_path``
    as a *run* input ("运行前是"), but the planner ignored it: it always built the
    reference 400x300x200 box. A configuration that pinned a real part therefore
    planned, measured and reported the stand-in -- the report's
    ``scene.workpiece`` even named ``workpiece_box`` -- while
    ``sim.scene_builder`` rendered the configured part in the Studio view. The
    two halves of the product disagreed about what was being measured.

    An empty value keeps the historic box, so every golden hash stays valid.

    Mesh units are read as millimetres, matching the rest of the configuration
    (``scene.dimension_scale_mm`` is not applied: it is a hint, not a scale).

    Args:
        config: The loaded configuration.
        dimensions: ``workpiece_dimensions_mm``; only the box path uses it.

    Returns:
        ``(mesh, dataset)``, in the same shape :func:`_box_mesh` returns.

    Raises:
        ConfigError: When a configured mesh cannot be read or has no triangles.
    """
    path = config.workpiece_mesh_path()
    if not path:
        return _box_mesh(
            "workpiece_box",
            center=(320.0, -130.0, PLATE_TOP_Z_MM - dimensions["height_mm"] * 0.5),
            half_extents=(
                dimensions["length_mm"] * 0.5,
                dimensions["width_mm"] * 0.5,
                dimensions["height_mm"] * 0.5,
            ),
        )
    try:
        from sim.scene_builder import SceneBuildError, SceneBuilder
    except ImportError as exc:  # pragma: no cover - depends on CWD
        raise ConfigError(
            "a workpiece mesh is configured but sim.scene_builder is not "
            "importable; run the CLI from the repository root",
            field="cell.scene.workpiece_mesh_path",
        ) from exc

    builder = SceneBuilder(config.brep_triangulation_tolerance_mm())
    try:
        loaded = builder.load_mesh(path)
    except SceneBuildError as exc:
        raise ConfigError(
            f"workpiece mesh cannot be loaded: {exc}",
            field="cell.scene.workpiece_mesh_path",
            violations=[
                {"field": "cell.scene.workpiece_mesh_path", "message": str(exc)}
            ],
        ) from exc

    vertices = [[float(c) for c in vertex] for vertex in loaded.vertices]
    triangles = [[int(i) for i in face] for face in loaded.triangles]
    if not triangles:
        raise ConfigError(
            f"workpiece mesh has no triangles: {path}",
            field="cell.scene.workpiece_mesh_path",
        )
    normals = (
        [[float(c) for c in normal] for normal in loaded.normals]
        if loaded.normals
        else _face_normals(vertices, triangles)
    )
    if len(normals) != len(vertices):
        # A partial normal array indexes out of range in the interpolator; the
        # honest repair is to recompute for every vertex, not to pad with zeros.
        normals = _face_normals(vertices, triangles)

    translation = config.workpiece_translation_mm()
    if any(abs(value) > 1e-12 for value in translation):
        dx, dy, dz = translation
        vertices = [[v[0] + dx, v[1] + dy, v[2] + dz] for v in vertices]
    mesh = core.Mesh()
    mesh.id = loaded.id or "workpiece"
    mesh.vertices = vertices
    mesh.normals = normals
    mesh.triangles = triangles
    dataset = {
        "id": mesh.id,
        "vertices": vertices,
        "triangles": triangles,
        "source_path": path,
    }
    if any(abs(value) > 1e-12 for value in translation):
        dataset["translation_mm"] = list(translation)
    return mesh, dataset


def _obstacles(config: LoadedConfig) -> Tuple[List[core.Mesh], List[Dict[str, Any]]]:
    """Loads configured obstacle meshes, if any.

    Mesh I/O lives in ``sim.scene_builder`` (Open3D / OCP). It is imported
    lazily so a configuration without obstacles never touches Open3D from the
    CLI path.

    Args:
        config: The loaded configuration.

    Returns:
        ``(meshes, datasets)``.
    """
    paths = config.obstacle_mesh_paths()
    if not paths:
        return [], []
    try:  # pragma: no cover - depends on sim being importable from CWD
        from sim.scene_builder import SceneBuilder
    except ImportError as exc:  # pragma: no cover
        raise ConfigError(
            "obstacle meshes are configured but sim.scene_builder is not "
            "importable; run the CLI from the repository root",
            field="cell.scene.obstacle_mesh_paths",
        ) from exc

    builder = SceneBuilder(config.brep_triangulation_tolerance_mm())
    meshes: List[core.Mesh] = []
    datasets: List[Dict[str, Any]] = []
    for index, path in enumerate(paths):
        loaded = builder.load_mesh(path)
        loaded.id = loaded.id or f"obstacle_{index:03d}"
        mesh = core.Mesh()
        mesh.id = loaded.id
        mesh.vertices = loaded.vertices
        mesh.normals = loaded.normals
        mesh.triangles = loaded.triangles
        meshes.append(mesh)
        datasets.append(
            {
                "id": loaded.id,
                "vertices": loaded.vertices,
                "triangles": loaded.triangles,
            }
        )
    return meshes, datasets


# ---------------------------------------------------------------------------
# Scenario bundle
# ---------------------------------------------------------------------------
@dataclass
class Scenario:
    """Everything one planning run needs, plus the plain-data mirror.

    Attributes:
        config: The loaded configuration.
        sensor_type: Resolved structured-light type.
        sensor_source: Why that type was chosen (``requested`` / ``config`` /
            ``enabled_default``).
        profile: Kernel fidelity profile.
        profile_payload: Plain dictionary the profile was built from.
        chain: The 6-axis kinematic chain.
        scene: The kernel scene (workpiece + obstacles + ball cage).
        targets: Detection targets.
        candidate_joint_angles: Joint-space lattice, clamped to the limits.
        candidate_poses: Cartesian poses via forward kinematics of the lattice.
        dataset: JSON-serialisable mirror used by the report and the visualizer.
        value_sources: ``{key: {"source": ..., "origin": ..., "value": ...}}``
            for provenance the kernel or this module resolved. Rows whose
            ``origin`` is ``"cpp"`` come from the kernel's config resolution and
            are the ones the config warnings describe; rows whose ``origin`` is
            ``"python"`` are this module's own scene assumptions. The two are
            counted separately and must not be added together.

            Only ``cpp`` rows carry ``value``, because only they describe a
            scalar field. A ``python`` row says which configuration block a whole
            group came from (``ball_cage`` / ``tracker.cameras``), so there is no
            number to put there; ``"value": null`` would look uniform while
            carrying nothing. The difference is a contract, asserted in both
            directions by ``tests/test_t05_config_resolution.py``.
    """

    config: LoadedConfig
    sensor_type: str
    sensor_source: str
    profile: core.FidelityProfile
    profile_payload: Dict[str, Any]
    chain: core.KinematicChain
    scene: core.Scene
    targets: List[core.DetectionTarget]
    candidate_joint_angles: List[List[float]]
    candidate_poses: List[core.Pose]
    dataset: Dict[str, Any] = field(default_factory=dict)
    value_sources: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    object_axis_meta: List[ObjectAxisMeta] = field(default_factory=list)
    _sensor_instance: Any = field(default=None, repr=False, compare=False)

    def sensor_model(self) -> Any:
        """Returns the scenario's sensor model, creating it on first use.

        The model is cached because it carries mutable sweep-phase state and the
        coverage evaluator expects a single instance per run.

        Returns:
            The ``inspect_core`` sensor model for :attr:`sensor_type`.
        """
        if self._sensor_instance is None:
            self._sensor_instance = build_sensor(self.config, self.sensor_type)
        return self._sensor_instance

    def link_frames(self, joint_angles: Optional[Sequence[float]] = None) -> List[Any]:
        """Returns the ``dof + 1`` link frames for a configuration.

        Args:
            joint_angles: Joint vector; defaults to all zeros (the arm's
                ``q = 0`` configuration).

        Returns:
            A list of 4x4 homogeneous matrices, ``[0]`` = base, ``back()`` = tool.
        """
        q = (
            np.zeros(self.chain.dof(), dtype=float)
            if joint_angles is None
            else np.array(list(joint_angles), dtype=float)
        )
        return [
            [[float(value) for value in row] for row in matrix]
            for matrix in self.chain.link_frames(q)
        ]


#: Producer tag for the provenance rows this module writes itself.
#:
#: The kernel's config resolution tags its rows ``"cpp"``; these two scene
#: assumptions are this module's own, so they are a different producer and are
#: counted separately. The literal is written here once -- a tag spelled out at
#: each call site is wrong the first time one is missed, and the resulting set
#: mismatch shows up somewhere unrelated.
_PYTHON_ORIGIN = "python"


def _python_source(field_name: str, source: str) -> Tuple[str, Dict[str, Any]]:
    """Builds one ``origin == "python"`` provenance row.

    Args:
        field_name: The key this row is stored under.
        source: Which configuration block the value came from, stated by the
            caller that made the choice.

    Returns:
        ``(field_name, row)`` so the result can be splatted into the dict. No
        ``value`` is attached: these rows describe which block an entire group
        came from, not a single scalar, and inventing a value would make the
        shape look uniform while carrying nothing.
    """
    return field_name, {"source": source, "origin": _PYTHON_ORIGIN}


#: Distance outside the placed mesh AABB that still counts as "near the part".
_TARGET_WORKPIECE_MARGIN_MM = 10.0

#: Reference workbench placement anchor used to suggest ``--part-offset``
#: values: centred at x=320, y=-130 with the part bottom at z=36 mm.
_WORKBENCH_ANCHOR_XY = (320.0, -130.0)
_WORKBENCH_ANCHOR_Z_MM = 36.0


def _xy_distance_to_origin(bounds: Mapping[str, Sequence[float]]) -> float:
    xmin, ymin = float(bounds["min"][0]), float(bounds["min"][1])
    xmax, ymax = float(bounds["max"][0]), float(bounds["max"][1])
    dx = 0.0 if xmin <= 0.0 <= xmax else min(abs(xmin), abs(xmax))
    dy = 0.0 if ymin <= 0.0 <= ymax else min(abs(ymin), abs(ymax))
    return math.hypot(dx, dy)


def format_part_offset_option(values: Sequence[float]) -> str:
    """Formats a translation triple as the CLI ``--part-offset X,Y,Z`` option."""
    parts = []
    for value in values:
        number = round(float(value), 4)
        if abs(number) < 1e-9:
            number = 0.0
        parts.append(f"{number:.4f}".rstrip("0").rstrip("."))
    return "--part-offset " + ",".join(parts)


def suggested_workpiece_translation(
    bounds: Mapping[str, Sequence[float]],
    *,
    clearance: float = 0.0,
    translation: Sequence[float] = (0.0, 0.0, 0.0),
) -> List[float]:
    """Suggests a ``--part-offset`` that places a world-space AABB on the bench.

    The part is centred on the reference anchor ``(320, -130)`` with its bottom
    at ``z = 36``.  If the anchor placement would intrude into the robot base
    keep-out cylinder (``clearance`` mm from the base axis at x=y=0), the anchor
    is pushed into the clear quadrant so the suggestion does not simply trade a
    placement mismatch for a base collision.

    Args:
        bounds: World-space AABB of the mesh (``min`` / ``max`` triples).
        clearance: Robot base radius plus safety margin in mm (0 disables).
        translation: Translation already applied to the mesh; the returned
            offset is expressed as a replacement ``--part-offset``.

    Returns:
        A rounded ``[x, y, z]`` translation triple.
    """
    minimum = [float(value) for value in bounds["min"][:3]]
    maximum = [float(value) for value in bounds["max"][:3]]
    anchor_x, anchor_y = _WORKBENCH_ANCHOR_XY
    size_x = maximum[0] - minimum[0]
    size_y = maximum[1] - minimum[1]
    anchor_bounds = {
        "min": [anchor_x - size_x * 0.5, anchor_y - size_y * 0.5],
        "max": [anchor_x + size_x * 0.5, anchor_y + size_y * 0.5],
    }
    if clearance > 0.0 and _xy_distance_to_origin(anchor_bounds) < clearance:
        shift_x = max(0.0, clearance - anchor_bounds["min"][0])
        shift_y = min(0.0, -clearance - anchor_bounds["max"][1])
        anchor_x += shift_x
        anchor_y += shift_y
    delta = [
        anchor_x - (minimum[0] + maximum[0]) * 0.5,
        anchor_y - (minimum[1] + maximum[1]) * 0.5,
        _WORKBENCH_ANCHOR_Z_MM - minimum[2],
    ]
    current = [float(value) for value in list(translation)[:3]]
    if len(current) < 3:
        current += [0.0] * (3 - len(current))
    return [round(current[i] + delta[i], 4) for i in range(3)]


def _bounds_from_points(points: Sequence[Sequence[float]]) -> Dict[str, List[float]]:
    axes = list(zip(*points))
    return {
        "min": [min(float(value) for value in axis) for axis in axes[:3]],
        "max": [max(float(value) for value in axis) for axis in axes[:3]],
    }


def _format_bounds(bounds: Mapping[str, Sequence[float]]) -> str:
    return (
        f"x[{bounds['min'][0]:.1f}, {bounds['max'][0]:.1f}] "
        f"y[{bounds['min'][1]:.1f}, {bounds['max'][1]:.1f}] "
        f"z[{bounds['min'][2]:.1f}, {bounds['max'][2]:.1f}]"
    )


def _validate_targets_overlap_workpiece(
    workpiece_dataset: Mapping[str, Any],
    target_datasets: Sequence[Mapping[str, Any]],
    *,
    clearance: float = 0.0,
    translation: Sequence[float] = (0.0, 0.0, 0.0),
) -> None:
    """Refuses a target spec that describes a different placement than the mesh.

    Passing the placed part's spec together with the *raw* CAD mesh used to plan
    silently: the targets sat near the workcell, the mesh sat at its CAD origin
    hundreds of millimetres away, and the coverage figure described points in
    mid-air.  Mirror the missing-spec refusal: when a mesh is configured and
    none of the target positions fall inside its world AABB (expanded by a
    small tolerance so surface samples nudged along the normal still count),
    raise ``ConfigError`` naming both bounds and the placement flag that fixes
    it.
    """
    vertices = (
        workpiece_dataset.get("vertices")
        if isinstance(workpiece_dataset, Mapping)
        else None
    )
    if not isinstance(vertices, (list, tuple)) or not vertices:
        return
    try:
        mesh_bounds = _bounds_from_points(
            [[float(row[0]), float(row[1]), float(row[2])] for row in vertices]
        )
    except (TypeError, ValueError, IndexError):
        return
    positions: List[List[float]] = []
    for entry in target_datasets or ():
        if not isinstance(entry, Mapping):
            continue
        entry_positions = entry.get("positions")
        if not isinstance(entry_positions, (list, tuple)):
            continue
        for point in entry_positions:
            try:
                positions.append([float(point[0]), float(point[1]), float(point[2])])
            except (TypeError, ValueError, IndexError):
                continue
    if not positions:
        return
    margin = _TARGET_WORKPIECE_MARGIN_MM
    minimum = mesh_bounds["min"]
    maximum = mesh_bounds["max"]
    if any(
        all(
            minimum[axis] - margin <= point[axis] <= maximum[axis] + margin
            for axis in range(3)
        )
        for point in positions
    ):
        return
    target_bounds = _bounds_from_points(positions)
    mesh_text = _format_bounds(mesh_bounds)
    target_text = _format_bounds(target_bounds)
    suggested = suggested_workpiece_translation(
        mesh_bounds, clearance=clearance, translation=translation
    )
    suggestion_text = format_part_offset_option(suggested)
    message = (
        f"none of the {len(positions)} detection targets lie within "
        f"{margin:g} mm of the placed workpiece mesh bounds ({mesh_text}; "
        f"targets {target_text}). The mesh and target spec describe different "
        "placements: check --part-offset / cell.scene.workpiece_translation_mm "
        "or pass a target spec sampled on the placed mesh "
        f"(suggested workbench placement: {suggestion_text})."
    )
    raise ConfigError(
        message,
        field="target_spec",
        violations=[
            {
                "field": "target_spec",
                "message": (
                    f"target bounds {target_text} do not overlap placed mesh "
                    f"bounds {mesh_text} (margin {margin:g} mm)"
                ),
            },
            {
                "field": "cell.scene.workpiece_translation_mm",
                "message": (
                    "check --part-offset matches the placement used to sample "
                    f"the target spec (suggested: {suggestion_text})"
                ),
            },
        ],
    )


def build_scenario(
    config: LoadedConfig,
    sensor_type: Optional[str] = None,
    *,
    profile: Optional[core.FidelityProfile] = None,
    profile_payload: Optional[Mapping[str, Any]] = None,
    target_spec_path: Optional[str] = None,
    urdf_path: Optional[str] = None,
) -> Scenario:
    """Assembles the full reference scenario from a loaded configuration.

    Args:
        config: Loaded + validated configuration.
        sensor_type: Explicit sensor type (``--sensor``); resolved from config
            when ``None``.
        profile: Pre-built fidelity profile; built for ``config.fidelity_level``
            when ``None``.
        profile_payload: Plain dictionary describing ``profile``; serialized from
            ``profile`` itself when ``None``. Callers that adjusted the profile
            should still pass their updated payload, but the fallback no longer
            re-resolves ``fidelity.json`` -- doing that described the *configured*
            tier, which is not necessarily the profile handed in, and made the
            report an account of the configuration instead of the run. Note that
            a ``--set fidelity.levels.<tier>.<field>=…`` override does **not**
            need this: it changes the configuration, so
            :func:`build_fidelity_profile` already returns the resolved payload.
        target_spec_path: Optional detection-target spec; ``None`` keeps the
            reference 3x3 target and all frozen golden hashes.

    Returns:
        A fully populated :class:`Scenario`.

    Raises:
        ConfigError: On sensor/kinematics inconsistencies.
    """
    resolved_sensor, sensor_source = config.resolve_active_sensor(sensor_type)
    if profile is None:
        resolved_profile, resolved_payload = build_fidelity_profile(
            config, config.fidelity_level
        )
    else:
        resolved_profile = profile
        resolved_payload = dict(profile_payload) if profile_payload is not None else (
            json.loads(core.fidelity_profile_json_of(profile))
        )

    chain = build_kinematics(config, urdf_path)
    # The fixed lattice belongs to the DH assumption arm; with a real URDF
    # chain its poses were tuned for a different robot, so a URDF run starts
    # with an empty base and lets the target-oriented sampler (called on the
    # built scenario) fill the candidate list with reachable views.
    lattice = [] if urdf_path else candidate_joint_angles(config)
    lattice_count = len(lattice)
    candidate_poses: List[core.Pose] = [
        chain.forward_kinematics(np.array(angles, dtype=float)) for angles in lattice
    ]

    markers, marker_dataset, marker_source = _ball_cage_markers(config)
    cameras, camera_source = _tracker_cameras(config)

    dimensions = config.workpiece_dimensions_mm()
    workpiece, workpiece_dataset = _workpiece_mesh(config, dimensions)
    obstacles, obstacle_datasets = _obstacles(config)

    scene = core.Scene()
    scene.workpiece = workpiece
    scene.obstacles = obstacles
    scene.workpiece_geometry_complete = bool(workpiece.triangles)
    scene.obstacle_geometry_complete = all(bool(mesh.triangles) for mesh in obstacles)
    scene.ball_cage_markers = markers
    scene.active_fidelity = resolved_profile
    # The scene keeps every configured axis (including workpiece-side ones) as
    # provenance and as input to the rigid transform helper. The arm chain is
    # built separately and excludes workpiece axes.
    object_axis_meta: List[ObjectAxisMeta] = []
    scene.axes = _external_axes(config, meta=object_axis_meta)

    targets, target_datasets = build_targets(config, target_spec_path)
    if urdf_path:
        # Target-oriented candidates need the real scene/targets and the
        # kernel's occlusion verdict, so they are appended by
        # ``augment_scenario_with_target_candidates`` once the scenario exists
        # (the CLI planning path calls it right before visibility/coverage).
        target_candidates = {
            "urdf_path": str(urdf_path),
            "source": "urdf_chain_forward_kinematics",
            "lattice_count": 0,
            "target_oriented_count": 0,
            "target_oriented_sampling": {},
        }
    else:
        target_candidates = {
            "source": "reference_lattice_forward_kinematics",
            "lattice_count": lattice_count,
            "target_oriented_count": 0,
        }
    if config.workpiece_mesh_path():
        radii = config.link_radii_mm()
        clearance = max(0.0, (radii[0] if radii else 0.0) + config.safety_margin_mm())
        _validate_targets_overlap_workpiece(
            workpiece_dataset,
            target_datasets,
            clearance=clearance,
            translation=config.workpiece_translation_mm(),
        )

    dataset: Dict[str, Any] = {
        "workpiece": workpiece_dataset,
        "obstacles": obstacle_datasets,
        "markers": marker_dataset,
        "cameras": cameras,
        "targets": list(target_datasets),
        "link_radii_mm": config.link_radii_mm(),
        "link_frames": [],
        "plate_top_z_mm": PLATE_TOP_Z_MM,
        "candidate_generation": dict(target_candidates),
    }

    # Provenance is two ledgers in one dictionary, never one sum. The kernel
    # resolves every configuration field and tags its rows "cpp"; the two scene
    # assumptions above are this module's own and are tagged "python".
    #
    # Only `value_sources` is taken; `config_warnings` -- the other outlet of the
    # same parse -- is deliberately dropped. The warning list is the subset of
    # rows whose `source` is `builtin_default`, rendered as sentences, and §7 of
    # the report already prints every row with its `source`. Keeping both would
    # give "which fields fell back" two sources that can only drift apart.
    #
    # "Deliberately dropped" is a checkable claim, not an opinion: the criterion
    # is the set equality
    #     extract_paths(config_warnings) == {k for k, v in value_sources.items()
    #                                        if v["source"] == "builtin_default"}
    # asserted in tests/test_t05_config_resolution.py on a fully-sparse config
    # (38 == 38) and on the shipped one (empty == empty). As long as that holds,
    # the half that is dropped carries no independent information.
    #
    # Filter by `source`, not by `origin`. The two columns are orthogonal -- the
    # shipped configuration has 52 `origin == "cpp"` rows and zero warnings -- so
    # an `origin` comparison would only be accidentally right on a config where
    # nothing was filled in.
    value_sources: Dict[str, Dict[str, Any]] = dict(
        [
            _python_source("ball_cage", marker_source),
            _python_source("tracker.cameras", camera_source),
        ]
    )
    value_sources.update(
        core.resolve_config_warnings(
            config.cell_json(),
            config.sensors_json(),
            config.fidelity_json(),
            config.fidelity_level,
        )["value_sources"]
    )

    scenario = Scenario(
        config=config,
        sensor_type=resolved_sensor,
        sensor_source=sensor_source,
        profile=resolved_profile,
        profile_payload=resolved_payload,
        chain=chain,
        scene=scene,
        targets=targets,
        candidate_joint_angles=lattice,
        candidate_poses=candidate_poses,
        dataset=dataset,
        value_sources=value_sources,
        object_axis_meta=object_axis_meta,
    )
    return scenario


def probe_kernel_params(config: LoadedConfig) -> core.KernelParams:
    """Builds a tiny :class:`KernelParams` sample for ``--verify-cuda``.

    The CPU/CUDA parity probe only needs a consistent kernel parameter set, so a
    two-point sample is enough; nothing is executed on the GPU unless the build
    actually contains a CUDA kernel.

    Args:
        config: The loaded configuration.

    Returns:
        A ``KernelParams`` whose ``seed`` is the configured determinism seed.
    """
    params = core.KernelParams()
    params.points = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]
    params.normals = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    # IsConsistent() requires primary.size() == points.size(); an extra sample
    # made --verify-cuda skip forever even after a kernel was registered.
    params.primary = [0.1, 0.9]
    params.thresholds = [0.6]
    params.seed = config.seed()
    return params
