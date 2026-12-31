"""Target-oriented sensor station candidates (URDF-backed planning path).

Why this module exists
----------------------
The historical candidate set is a fixed 7x2x2 joint-space lattice
(``scenario.candidate_joint_angles``).  It was tuned around the reference DH
chain and mostly sends a different arm's end effector past the workpiece.  When
planning uses a real URDF chain (rule 3: URDF is the preferred robot input),
the lattice is kept for backward compatibility, but it cannot be relied on to
put the scanner in front of the target at all.

How candidates are produced
---------------------------
1. Sample the configured joint box with a fixed RNG seed (forward kinematics of
   a sampled configuration is always reachable by construction -- there is no
   inverse-kinematics hit-or-miss).
2. Pre-filter samples with the same optical envelope the kernel uses (working
   distance dof, camera FOV, projector FOV and incidence) to keep the handful
   of configurations that face the target.
3. Evaluate each surviving pose with the kernel's own coverage evaluator on
   the real scene, so occlusion and projector shadow are accounted for exactly
   as the planner will see them.
4. Drop candidates the fixed tracker cameras cannot see and candidates the
   Studio's own :class:`sim.pose_probe.CollisionProbe` flags (including its
   capsule self-collision pairs and proximity margin), then run a greedy
   weighted set-cover over the surviving kernel verdicts (redundancy +
   joint-space separation), biased towards comfortable, far-from-limit joint
   postures.  A posture floor is chosen adaptively: the highest comfort
   threshold whose pool still spans every coverable target point.  Full-turn
   revolute joints are folded into the canonical [-pi, pi] branch first, so
   the same physical pose is not proposed twice with a 2*pi offset.
5. Re-solve each selected camera pose with IK from comfortable seeds and the
   previous station, keeping the most natural collision-free branch
   (continuity-weighted comfort) -- the pose is fixed by coverage, the arm
   branch is free.  If a coverable target is only covered by colliding poses,
   a local perturbation search around those poses looks for a collision-free
   neighbour.  When no collision-free pose can be found, the colliding pose
   is not proposed: the Studio must never import a station the planner calls
   collision-free and the operator sees red.  The planner's station ordering
   then blends tool distance with wrapped joint-space distance so consecutive
   stations stay in one kinematic branch.

The sampler proposes, the kernel disposes: candidates only enter a trajectory
if the same visibility/coverage/collision pipeline accepts them.

Portability
-----------
Nothing in the sampler is specialised to one robot, scanner or part:

* robot axis count, joint limits, kinematics and reach come from the loaded
  URDF/chain and ``robot.json``; collision radii, safety margin and tool
  envelope come from the same config the HUD's :class:`CollisionProbe` uses;
* the optical envelope (working distance, DOF, camera FOV, incidence, stereo
  projector baseline) is read from the active kernel sensor model
  (``scenario.sensor_model().params()``), so switching presets or editing
  ``sensors.json`` changes the filter without touching code; a head without a
  projector contributes no projector geometry;
* the target geometry is whatever ``scenario.dataset["targets"]`` contains;
  closed-mesh detection welds coincident vertices at a scale derived from the
  mesh bounding box, so any STL/CAD export at any part scale takes the correct
  closed/open branch;
* joint-space notions (comfort, branch continuity, unwrapping) are expressed
  relative to each joint's own limits and to the arm's measured reach or DOF
  count, never in absolute robot-specific units.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import inspect_core as core

#: Number of joint-space samples evaluated with forward kinematics.  FK costs a
#: couple of microseconds per configuration, so a large sample makes the
#: reachable view set dense without making planning slow.
_SAMPLES = 320_000

#: Samples are processed in batches so the (batch x points) arrays stay small.
_BATCH = 8192
# Row block size of the geometric quality pre-filter (cache-sized).
_QUALITY_CHUNK = 512

#: Hard cap on appended candidates so planning time stays bounded.
_MAX_EXTRA_CANDIDATES = 48

#: Upper bound on poses sent to the kernel evaluator.  The native batch chain
#: evaluates a few thousand poses in well under a second, so the cap is set
#: above the feasible-pose count of a 320k-sample sweep: capping at 600 kept
#: only a third of the optically feasible postures and silently lost
#: coverable target points that no selected station then measured.
_MAX_KERNEL_EVAL = 4096

#: Each target point is asked to be covered by this many distinct candidates
#: (redundancy against occlusion, collision and tracker-visibility rejections).
_REDUNDANCY = 1

#: Minimum joint-space distance between two selected candidates, so the greedy
#: cover does not spend its budget on near-identical arm poses.
_MIN_JOINT_SEPARATION = 0.25

#: Comfort bias: comfortable pose keeps full gain, awkward pose keeps this
#: share.  Kept low (0.10) so a twisted wrist cannot win on coverage alone --
#: the operator asked for poses that do not fold the arm back on itself.
_COMFORT_FLOOR = 0.10

#: Local repair around a colliding candidate.
_REPAIR_SAMPLES = 240
_REPAIR_SIGMA_RAD = 0.12
_REPAIR_SEEDS = 6

#: Rare-target anchor enrichment.  A target point whose surviving pool has
#: fewer than ``_ANCHOR_POOL_ROWS`` camera poses leaves the continuous route
#: with at most a handful of isolated anchors, so the bounded joint walk can
#: stall before covering the last few points.  Around each rare point's
#: kernel-verified rows we search a local joint neighbourhood for extra poses
#: that clear every gate (limits, collision, tracker visibility, stereo
#: matched markers, native measurability) and keep a spread set as anchors.
_ANCHOR_POOL_ROWS = 4
_ANCHOR_PER_POINT = 4
_ANCHOR_PERTURB_SAMPLES = 240
_ANCHOR_PERTURB_SEEDS = 6
_ANCHOR_PERTURB_SIGMA_RAD = 0.12
_ANCHOR_CANDIDATE_LIMIT = 16
_ANCHOR_MIN_SEPARATION = 0.08
#: Directed target-facing views (IK from the sensor pose that stares at the
#: point) for points whose local perturbation found too few anchors.
_ANCHOR_MAX_POSE_TRIALS = 64
#: Auxiliary surface-coverage probes derived from the part mesh.  They are
#: planning goals for the smooth walk only (never report targets): covering
#: them forces stations to view rims/hole borders obliquely, which is where
#: the highlight used to stop short of the surface the sensor can actually see.
_SURFACE_GOAL_PROBES = 96

#: Pull towards the joint-space neighbourhood of already chosen stations: a
#: candidate 1 rad away from every chosen pose keeps 1/(1+0.6) of its gain.
#: This keeps one plan inside one kinematic branch instead of hopping between
#: elbow/shoulder flips whose TCP poses happen to be close.
_CHAIN_PULL = 3.0

#: Per-station IK re-solve: decay of the continuity score per radian of RMS
#: joint distance from the previous station.  RMS (norm / sqrt(dof)) keeps the
#: trade-off between comfort and continuity independent of how many joints the
#: arm has.
_CONTINUITY_DECAY_PER_RMS_RAD = 1.1

#: IK verification tolerances for a re-solved sensor pose (mm / rad).  They are
#: pose equality checks, not a robot-specific model: any chain whose IK obeys
#: the frozen ``inverseKinematics`` tolerance passes them.
_IK_POSITION_TOL_MM = 1e-2
_IK_ROTATION_TOL = 2e-3


def _canonical_joints(samples: np.ndarray, limits: Sequence[Tuple[float, float]]) -> np.ndarray:
    """Fold full-turn joints into the canonical [-pi, pi] branch.

    Joints whose limits span a full turn (J4 +-pi, J6 +-2pi on the demo arm)
    describe the same physical pose with a 2*pi offset.  Leaving that offset
    in makes a harmless wrist turn look like a 6.28 rad jump between stations.
    """
    out = np.array(samples, dtype=float, copy=True)
    for column, (low, high) in enumerate(limits):
        low = float(low)
        high = float(high)
        span = high - low
        if span < 2.0 * math.pi - 1e-6:
            continue
        if low <= -math.pi + 1e-6 and high >= math.pi - 1e-6:
            # Symmetric +-pi limits (the common joint convention): fold into
            # the canonical [-pi, pi] branch.
            wrapped = (out[:, column] + math.pi) % (2.0 * math.pi) - math.pi
            out[:, column] = np.clip(wrapped, low, high)
        else:
            # Any other full-turn range (e.g. [0, 2*pi]) keeps a 2*pi window
            # anchored at its lower bound; clipping makes the fold harmless.
            folded = low + np.mod(out[:, column] - low, 2.0 * math.pi)
            out[:, column] = np.clip(folded, low, high)
    return out


def _comfort(joints: np.ndarray, limits: Sequence[Tuple[float, float]]) -> np.ndarray:
    """0..1 posture comfort: 1 at mid-range, 0 near the joint limits.

    The cost blends the mean fourth-power travel fraction with the **worst**
    joint's fourth power (weight 0.6), mirroring :func:`sim.pose_probe._comfort`
    so the planner's bias and the HUD's smoothness row agree: a single wrist
    wound to its stop must not be diluted by five comfortable joints.
    """
    low = np.asarray([pair[0] for pair in limits], dtype=float)
    high = np.asarray([pair[1] for pair in limits], dtype=float)
    center = 0.5 * (low + high)
    half = np.maximum(0.5 * (high - low), 1e-6)
    fraction = np.abs(np.asarray(joints, dtype=float) - center[None, :]) / half[None, :]
    fraction = np.clip(fraction, 0.0, 1.0)
    fourth = fraction ** 4
    cost = fourth.mean(axis=1) + 0.6 * fourth.max(axis=1)
    return np.exp(-4.0 * cost)


def _profile_level_name(profile: Any) -> str:
    """Normalised lower-case fidelity level of a profile (``low``/``mid``/``high``)."""
    level = getattr(profile, "level", None)
    if level is None:
        return "mid"
    text = str(getattr(level, "name", None) or level).strip().lower()
    if "low" in text:
        return "low"
    if "high" in text:
        return "high"
    return "mid"


def _collision_guard(
    scenario: Any,
    config: Any,
    urdf_path: Optional[str],
) -> Tuple[Optional[Callable[[Sequence[float]], bool]], Any]:
    """Return (valid, kinematics) using the Studio's own collision score.

    The Studio HUD scores a pose with :class:`sim.pose_probe.CollisionProbe`:
    the kernel BVH over the drawn workpiece + obstacle meshes, capsule
    envelopes from ``robot.collision.link_radii_mm`` with the tool/sensor
    capsule extension, and the geometric self-collision pass (capsules that
    meet at a joint are connected, any other pair must clear the margin).
    Mesh-only URDF visuals have no analytic primitives, so the older visual
    primitive model reported ``available=False`` and the sampler appended
    stations the HUD immediately painted as self-colliding (measured: 3 of 7
    stations, up to -54 mm).  Using the same probe the HUD uses makes the
    proposal and the picture agree.  Everything robot-specific (joint count,
    link frames, capsule radii, tool extension, safety margin) is read from
    the loaded URDF, robot config and cell fixtures, so another arm or
    another fixture goes through the identical path.  Returns (None,
    kinematics) when the probe cannot be built.
    """
    if not urdf_path:
        return None, None
    try:
        from sim.urdf_visual import parse_urdf_visual
        from sim.robot_kinematics import RobotKinematics
        from sim.pose_probe import CollisionProbe

        robot = parse_urdf_visual(str(urdf_path))
        kinematics = RobotKinematics(robot)
        probe = CollisionProbe(core)
        workpiece = scenario.dataset.get("workpiece") or {}
        obstacles = list(scenario.dataset.get("obstacles") or [])
        radii = list(
            scenario.dataset.get("link_radii_mm")
            or config.link_radii_mm()
            or []
        )
        level = _profile_level_name(scenario.profile)
        margin = float(config.safety_margin_mm())
        tool = float(config.tool_envelope_length_mm())
        if not probe.configure(
            workpiece, obstacles, radii, fidelity=level, urdf=robot
        ):
            return None, kinematics
    except Exception:
        return None, None
    cache: Dict[Tuple[float, ...], bool] = {}

    def valid(q: Sequence[float]) -> bool:
        key = tuple(round(float(value), 5) for value in q)
        hit = cache.get(key)
        if hit is not None:
            return hit
        try:
            frames = kinematics.link_frames(np.asarray(q, dtype=float))
            # Boolean clearance: same verdict as measure() (scene clearance
            # beyond margin+2 mm and geometric self pass) without the
            # per-capsule pair enumeration the HUD report needs.
            verdict = bool(
                probe.clear(
                    frames, safety_margin_mm=margin, sensor_offset_mm=tool
                )
            )
        except Exception:
            verdict = False
        cache[key] = verdict
        return verdict

    return valid, kinematics


def _limits_for_urdf(urdf_path: str, dof: int) -> Optional[List[Tuple[float, float]]]:
    """URDF joint limits (revolute joints in declaration order)."""
    try:
        from sim.urdf_visual import parse_urdf_visual
        robot = parse_urdf_visual(str(urdf_path))
    except Exception:
        return None
    limits: List[Tuple[float, float]] = []
    for joint in getattr(robot, "joints", ()) or ():
        if str(getattr(joint, "joint_type", "revolute")) == "fixed":
            continue
        low = getattr(joint, "lower", None)
        high = getattr(joint, "upper", None)
        if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
            low, high = -math.pi, math.pi
        limits.append((float(low), float(high)))
    return limits if len(limits) == dof else None


def _intersect_limits(
    first: Sequence[Tuple[float, float]], second: Sequence[Tuple[float, float]]
) -> List[Tuple[float, float]]:
    merged: List[Tuple[float, float]] = []
    for (low_a, high_a), (low_b, high_b) in zip(first, second):
        low = max(float(low_a), float(low_b))
        high = min(float(high_a), float(high_b))
        if low >= high:
            low, high = float(low_a), float(high_a)
        merged.append((low, high))
    return merged


def _number(mapping: Mapping[str, Any], key: str) -> Optional[float]:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _finite_attr(params: Any, name: str) -> Optional[float]:
    value = getattr(params, name, None)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _sensor_geometry(scenario: Any, config: Any) -> Dict[str, float]:
    """Resolves the optical envelope used by the geometric pre-filter.

    The authoritative source is the kernel sensor model the scenario already
    builds (``SensorModel.params()``), because that object has already merged
    ``sensors.json`` formal fields with the documented simulation assumptions
    for whichever scanner type is active.  Reading it keeps the sampler
    scanner-agnostic:

    * area structured light publishes explicit camera FOVs and a projector
      baseline -> full camera box + stereo projector chevron + incidence;
    * multi-line structured light publishes a frame size / line count instead
      -> the frame-derived FOV cone is a conservative superset of the kernel's
      fan and its ``projector_baseline_mm`` is absent, so no area-only
      projector geometry is invented for it.

    The config lookup below is only a fallback for lightweight test doubles
    that expose no kernel sensor model; it reads the same files without a
    model-specific constant.
    """
    params: Any = None
    try:
        model = scenario.sensor_model() if hasattr(scenario, "sensor_model") else None
        getter = getattr(model, "params", None)
        params = getter() if callable(getter) else None
    except Exception:
        params = None

    if params is not None:
        dof_min = _finite_attr(params, "dof_min_mm")
        dof_max = _finite_attr(params, "dof_max_mm")
        working = _finite_attr(params, "working_distance_mm")
        max_incidence = _finite_attr(params, "max_incidence_deg")
        fov_w = _finite_attr(params, "fov_width_deg")
        fov_h = _finite_attr(params, "fov_height_deg")
        if (fov_w is None or fov_h is None) and working and working > 0.0:
            # Frame-based head (multi-line): equivalent FOV at the working
            # distance, same derivation as sim.scan_coverage.sensor_geometry.
            frame_w = _finite_attr(params, "frame_width_mm")
            frame_h = _finite_attr(params, "frame_height_mm")
            if frame_w and frame_h and frame_w > 0.0 and frame_h > 0.0:
                fov_w = math.degrees(2.0 * math.atan(0.5 * frame_w / working))
                fov_h = math.degrees(2.0 * math.atan(0.5 * frame_h / working))
        if (
            dof_min is not None
            and dof_max is not None
            and dof_max > dof_min
            and working is not None
            and working > 0.0
            and fov_w is not None
            and fov_h is not None
            and fov_w > 0.0
            and fov_h > 0.0
            and max_incidence is not None
            and max_incidence > 0.0
        ):
            baseline = _finite_attr(params, "projector_baseline_mm") or 0.0
            return {
                "working": working,
                "dof_min": dof_min,
                "dof_max": dof_max,
                "fov_w": fov_w,
                "fov_h": fov_h,
                "max_incidence": max_incidence,
                "baseline": max(0.0, baseline),
            }

    sensor_type = str(getattr(scenario, "sensor_type", "") or "")
    sensors_doc = config.documents.get("sensors", {})
    formal = (sensors_doc.get("sensors") or {}).get(sensor_type) or {}
    assumed = (sensors_doc.get("simulation_assumptions") or {}).get(sensor_type) or {}
    imaging = assumed.get("imaging") if isinstance(assumed, Mapping) else None

    def pick(key: str, default: Optional[float]) -> Optional[float]:
        value = _number(formal, key)
        if value is None:
            value = _number(assumed, key)
        if value is None and isinstance(imaging, Mapping):
            # Stereo baselines live under simulation_assumptions.<type>.imaging.
            value = _number(imaging, key)
        return default if value is None else value

    working = float(pick("working_distance_mm", 490.0) or 490.0)
    dof_min = float(pick("dof_min_mm", 350.0) or 350.0)
    dof_max = float(pick("dof_max_mm", 650.0) or 650.0)
    if not (dof_min < dof_max):
        dof_min, dof_max = 350.0, 650.0
    fov_w = float(pick("fov_width_deg", 38.26) or 38.26)
    fov_h = float(pick("fov_height_deg", 21.94) or 21.94)
    max_incidence = float(pick("max_incidence_deg", 45.0) or 45.0)
    baseline = float(pick("projector_baseline_mm", 0.0) or 0.0)
    return {
        "working": working,
        "dof_min": dof_min,
        "dof_max": dof_max,
        "fov_w": fov_w,
        "fov_h": fov_h,
        "max_incidence": max_incidence,
        "baseline": baseline,
    }


def _limits_for_config(config: Any, dof: int) -> List[Tuple[float, float]]:
    """Joint limits used for sampling (simulation fallback included)."""
    row = config.documents.get("robot", {}).get("joints", [])
    assumed = (config.documents.get("robot", {}).get("simulation_assumptions") or {}).get(
        "joint_limits_rad", []
    )
    limits: List[Tuple[float, float]] = []
    for index in range(dof):
        low: Optional[float] = None
        high: Optional[float] = None
        if isinstance(row, list) and index < len(row) and isinstance(row[index], Mapping):
            low = row[index].get("q_min_rad") if isinstance(row[index].get("q_min_rad"), (int, float)) else None
            high = row[index].get("q_max_rad") if isinstance(row[index].get("q_max_rad"), (int, float)) else None
        if (low is None or high is None) and isinstance(assumed, list) and index < len(assumed):
            pair = assumed[index]
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                if low is None:
                    low = pair[0]
                if high is None:
                    high = pair[1]
        if low is None or high is None or not float(low) < float(high):
            low, high = -math.pi, math.pi
        limits.append((float(low), float(high)))
    return limits


def _collect_targets(
    target_datasets: Sequence[Mapping[str, Any]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Flattens target rows into world-frame point and unit-normal arrays."""
    points: List[np.ndarray] = []
    normals: List[np.ndarray] = []
    for row in target_datasets:
        positions = np.asarray(row.get("positions") or [], dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 3 or len(positions) == 0:
            continue
        normal = np.asarray(row.get("normals") or [], dtype=float)
        if normal.shape != positions.shape:
            normal = np.tile(np.array([0.0, 0.0, 1.0]), (len(positions), 1))
        lengths = np.linalg.norm(normal, axis=1)
        safe = np.where(lengths > 1e-9, lengths, 1.0)
        normal = normal / safe[:, None]
        normal[lengths <= 1e-9] = (0.0, 0.0, 1.0)
        points.append(positions)
        normals.append(normal)
    if not points:
        return np.zeros((0, 3), dtype=float), np.zeros((0, 3), dtype=float)
    return np.concatenate(points, axis=0), np.concatenate(normals, axis=0)


def _public_smooth_record(smooth: Any, goal_points: int) -> Dict[str, Any]:
    """Deterministic smooth-route diagnostics stored in the scene dataset.

    ``summary()`` keeps ``elapsed_s`` for direct callers, but scene-dataset
    records flow into ``plan_bundle.json`` and the content-addressed export
    directory, so a wall-clock field there makes byte-identical planning runs
    produce different bundles.  Drop it at the boundary.
    """
    record = smooth.summary(goal_points)
    record.pop("elapsed_s", None)
    return record


def _quality_batch(
    poses: Sequence[Any],
    points: np.ndarray,
    normals: np.ndarray,
    geometry: Mapping[str, float],
    projector_checks: bool,
) -> np.ndarray:
    """Geometric pre-filter mirroring the kernel's optical envelope.

    Returns a ``(batch, points)`` float32 matrix where ``0`` means outside the
    camera/projector envelope and a positive value is the raw confidence.
    Occlusion is deliberately not modelled here: surviving poses are scored by
    the kernel evaluator on the real scene afterwards.  ``geometry`` comes from
    :func:`_sensor_geometry` (kernel sensor parameters), so the filter follows
    whichever scanner profile is active; for a head whose envelope is not the
    area-sensor box (e.g. the multi-line fan) the derived frame FOV is a
    conservative superset -- it never drops a pose the kernel would accept, the
    kernel still decides the exact verdict.
    """
    batch = len(poses)
    count = len(points)
    if batch == 0 or count == 0:
        return np.zeros((batch, count), dtype=np.float32)
    matrices = np.asarray([pose.to_isometry() for pose in poses], dtype=float)
    return _quality_batch_from_matrices(
        matrices, points, normals, geometry, projector_checks
    )


def _quality_batch_from_matrices(
    matrices: np.ndarray,
    points: np.ndarray,
    normals: np.ndarray,
    geometry: Mapping[str, float],
    projector_checks: bool,
) -> np.ndarray:
    """Geometric pre-filter from precomputed scanner-to-base 4x4 matrices.

    Same numbers as :func:`_quality_batch` (every row is independent); the
    batch-FK sampler path hands the matrices over directly so the 320k-pose
    sweep does not build one ``Pose`` object and ``to_isometry`` copy per row.
    """
    batch = len(matrices)
    count = len(points)
    if batch == 0 or count == 0:
        return np.zeros((batch, count), dtype=np.float32)
    # Every row is independent of the others: score cache-sized blocks so the
    # (block, points, 3) intermediates stay hot instead of streaming tens of
    # megabytes per temporary across an 8192-pose sweep.
    if batch <= _QUALITY_CHUNK:
        return _quality_batch_block(
            matrices, points, normals, geometry, projector_checks
        )
    quality = np.empty((batch, count), dtype=np.float32)
    for start in range(0, batch, _QUALITY_CHUNK):
        stop = min(batch, start + _QUALITY_CHUNK)
        quality[start:stop] = _quality_batch_block(
            matrices[start:stop], points, normals, geometry, projector_checks
        )
    return quality


def _quality_batch_block(
    matrices: np.ndarray,
    points: np.ndarray,
    normals: np.ndarray,
    geometry: Mapping[str, float],
    projector_checks: bool,
) -> np.ndarray:
    working = float(geometry["working"])
    dof_min = float(geometry["dof_min"])
    dof_max = float(geometry["dof_max"])
    tan_w = math.tan(math.radians(float(geometry["fov_w"])) * 0.5)
    tan_h = math.tan(math.radians(float(geometry["fov_h"])) * 0.5)
    max_inc = float(geometry["max_incidence"])

    # Fast row rejection against the bounding sphere of the target points: a
    # row can only produce a positive score when that sphere intersects the
    # camera frustum (depth window + lateral cone).  Each cone boundary is a
    # 1-Lipschitz function, so ``f(centre) <= radius * ||grad f||`` is a
    # necessary condition; the 1e-9 slack keeps the rejection conservative.
    # Rows kept here run the unchanged exact per-point code below, which is
    # where nearly all of the work went (a uniform joint sweep leaves ~0.3% of
    # the rows in the frustum).
    total_rows = matrices.shape[0]
    if total_rows == 0 or points.shape[0] == 0:
        return np.zeros((total_rows, points.shape[0]), dtype=np.float32)
    sphere = 0.5 * (points.min(axis=0) + points.max(axis=0))
    radius = float(np.linalg.norm(points - sphere, axis=1).max()) + 1e-6
    rotation = matrices[:, :3, :3]
    translation = matrices[:, :3, 3]
    scanner_centre = np.einsum(
        "bj,bjk->bk", sphere[None, :] - translation, rotation
    )
    centre_x = scanner_centre[:, 0]
    centre_y = scanner_centre[:, 1]
    centre_z = scanner_centre[:, 2]
    keep = (
        (centre_z + radius >= max(dof_min, 0.0) - 1e-9)
        & (centre_z - radius <= dof_max + 1e-9)
        & (
            np.abs(centre_x) - centre_z * tan_w
            <= radius * math.sqrt(1.0 + tan_w * tan_w) + 1e-9
        )
        & (
            np.abs(centre_y) - centre_z * tan_h
            <= radius * math.sqrt(1.0 + tan_h * tan_h) + 1e-9
        )
    )
    if not bool(keep.any()):
        return np.zeros((total_rows, points.shape[0]), dtype=np.float32)
    if not bool(keep.all()):
        subset = np.flatnonzero(keep)
        reduced = _quality_batch_block(
            matrices[subset], points, normals, geometry, projector_checks
        )
        quality = np.zeros((total_rows, points.shape[0]), dtype=np.float32)
        quality[subset] = reduced
        return quality
    # local[b, p] = R_b^T (point_p - t_b); local_normal[b, p] = R_b^T normal_p.
    # Batched matmul runs the 3x3 products in BLAS instead of a generic einsum
    # loop and keeps the same summation order, so values are bit-identical.
    local = np.matmul(points[None, :, :] - translation[:, None, :], rotation)
    local_normal = np.matmul(normals[None, :, :], rotation)
    depth = local[..., 2]

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ok = (depth > 0.0) & (depth >= dof_min) & (depth <= dof_max)
        ok &= np.abs(local[..., 0]) <= depth * tan_w
        ok &= np.abs(local[..., 1]) <= depth * tan_h
        if projector_checks:
            baseline = float(geometry["baseline"])
            if baseline > 0.0:
                length = math.hypot(baseline, working)
                cos_theta = working / length
                sin_theta = -baseline / length
                offset = local - np.array([baseline, 0.0, 0.0])
                ox = offset[..., 0]
                oy = offset[..., 1]
                oz = offset[..., 2]
                qx = cos_theta * ox - sin_theta * oz
                qy = oy
                qz = sin_theta * ox + cos_theta * oz
                ok &= (qz > 0.0) & (np.abs(qx) <= qz * tan_w) & (np.abs(qy) <= qz * tan_h)
                to_x = baseline - local[..., 0]
                to_y = -local[..., 1]
                to_z = -local[..., 2]
                to_norm = np.sqrt(to_x * to_x + to_y * to_y + to_z * to_z)
                to_proj = np.stack((to_x / to_norm, to_y / to_norm, to_z / to_norm), axis=-1)
                projector_cos = np.abs(np.sum(local_normal * to_proj, axis=-1))
                ok &= projector_cos >= math.cos(math.radians(max_inc))
        camera_cos = np.abs(local_normal[..., 2])
        ok &= camera_cos >= math.cos(math.radians(max_inc))

        incidence = np.degrees(np.arccos(np.clip(camera_cos, -1.0, 1.0)))
        incidence_ratio = incidence / max_inc if max_inc > 0.0 else np.zeros_like(incidence)
        span = max(dof_max - working, working - dof_min)
        depth_ratio = np.abs(depth - working) / span if span > 0.0 else np.zeros_like(depth)
        raw = 1.0 - 0.6 * incidence_ratio - 0.4 * depth_ratio
        measurable = ok & (raw > 0.0)
        quality = np.where(measurable, raw, 0.0).astype(np.float32)
    return quality


def _select_kernel_rows(
    geometric: np.ndarray,
    joints: np.ndarray,
    limits: Sequence[Tuple[float, float]],
    max_rows: int,
) -> np.ndarray:
    """Picks which optically feasible rows go to the authoritative kernel pass.

    Ranking purely by total geometric strength keeps the poses that see the
    most points at once -- centre views of the part.  A target near a border
    or in a recess is then measured only by side-on poses with low total
    strength; those lose their seat, leaving the target with no kernel-verified
    candidate (or a single isolated anchor that breaks the continuous route).
    The budget is therefore split per target first: every present target gets
    its best rows, spread in normalized joint space so they cover different
    kinematic branches, and the remaining seats go to the globally strongest
    rows.  Selection is deterministic.
    """
    count, point_count = geometric.shape
    if count <= max_rows:
        return np.arange(count)
    positive = geometric > 0.0
    present = np.flatnonzero(positive.any(axis=0))
    if present.size == 0:
        strength = geometric.sum(axis=1)
        return np.argsort(-strength, kind="stable")[:max_rows]
    low = np.asarray([pair[0] for pair in limits], dtype=float)
    high = np.asarray([pair[1] for pair in limits], dtype=float)
    span = np.maximum(high - low, 1e-9)
    coords = (joints - low[None, :]) / span[None, :]
    # Reserve one best row per point, then an equal spread share for each.
    per_point = max(1, (int(max_rows) - int(present.size)) // int(present.size) + 1)
    selected = np.zeros(count, dtype=bool)
    for point_index in present:
        rows = np.flatnonzero(positive[:, point_index])
        quality = geometric[rows, point_index]
        take = min(int(per_point), int(rows.size))
        if take <= 0:
            continue
        candidate_count = min(int(rows.size), max(take * 8, take))
        order = np.argsort(-quality, kind="stable")[:candidate_count]
        candidate_rows = rows[order]
        if candidate_rows.size <= take:
            selected[candidate_rows] = True
            continue
        local = coords[candidate_rows]
        chosen = [0]
        nearest = np.full(len(candidate_rows), np.inf)
        for _ in range(take - 1):
            step = local[chosen[-1]]
            dist = np.linalg.norm(local - step[None, :], axis=1)
            np.minimum(nearest, dist, out=nearest)
            nearest[chosen] = -1.0
            nxt = int(np.argmax(nearest))
            if nearest[nxt] <= 1e-12:
                break
            chosen.append(nxt)
        selected[candidate_rows[np.asarray(chosen, dtype=int)]] = True
    chosen_count = int(selected.sum())
    if chosen_count < max_rows:
        strength = geometric.sum(axis=1)
        order = np.argsort(-strength, kind="stable")
        fill = order[~selected[order]][: max_rows - chosen_count]
        selected[fill] = True
    elif chosen_count > max_rows:
        # Defensive: never exceed the kernel budget (keep strongest selected).
        strength = geometric.sum(axis=1)
        keep = np.flatnonzero(selected)
        keep_order = keep[np.argsort(-strength[keep], kind="stable")[:max_rows]]
        selected = np.zeros(count, dtype=bool)
        selected[keep_order] = True
    return np.flatnonzero(selected)


def _select_candidates(
    quality: np.ndarray,
    joints: np.ndarray,
    *,
    max_candidates: int = _MAX_EXTRA_CANDIDATES,
    redundancy: int = _REDUNDANCY,
    min_separation: float = _MIN_JOINT_SEPARATION,
    comfort: Optional[np.ndarray] = None,
    valid: Optional[Callable[[Sequence[float]], bool]] = None,
    allowed: Optional[np.ndarray] = None,
    rejected: Optional[List[int]] = None,
) -> Tuple[List[int], np.ndarray, np.ndarray]:
    """Greedy weighted set-cover with joint-space separation.

    Args:
        quality: ``(candidates, points)`` positive where measurable, else 0.
        joints: ``(candidates, dof)`` joint vectors aligned with ``quality``.
        comfort: optional ``(candidates,)`` 0..1 posture bias multiplying the gain.
        valid: optional collision predicate; a candidate that fails it is
            skipped and its index recorded in ``rejected`` (rows of ``joints``).

    Returns:
        ``(chosen_indices, covered_counts, usable_rows)``; chosen indices refer
        to ``usable_rows`` (rows with at least one measurable point).
    """
    usable = np.flatnonzero(quality.sum(axis=1) > 0.0)
    if usable.size == 0:
        return [], np.zeros(quality.shape[1], dtype=int), usable
    q = quality[usable]
    j = joints[usable]
    covered = np.zeros(q.shape[1], dtype=int)
    active = np.ones(len(usable), dtype=bool)
    if allowed is not None:
        mask = np.asarray(allowed, dtype=bool)
        if mask.shape[0] == quality.shape[0]:
            active = mask[usable].copy()
    # Points no *selectable* candidate can measure (outside the optical
    # envelope, hidden from the tracker or colliding at every pose) are not
    # requirements: leaving their weight at 1 kept the greedy loop padding the
    # candidate list to ``max_candidates`` forever.
    coverable = ((q > 0.0) & active[:, None]).any(axis=0)
    weights = np.where(coverable, float(redundancy), 0.0)
    strength = q.sum(axis=1).astype(float)
    bias = np.ones(len(usable), dtype=float)
    if comfort is not None:
        rows = np.asarray(comfort, dtype=float)
        if rows.shape[0] == quality.shape[0]:
            bias = _COMFORT_FLOOR + (1.0 - _COMFORT_FLOOR) * rows[usable] ** 2
    chosen: List[int] = []
    while len(chosen) < max_candidates and active.any():
        if not weights.any():
            break
        gain = (q @ weights) * bias
        if chosen:
            distances = np.linalg.norm(
                j[:, None, :] - j[chosen][None, :, :], axis=2
            ).min(axis=1)
            gain = gain / (1.0 + _CHAIN_PULL * distances)
        gain = np.where(active, gain + 1e-3 * strength, -np.inf)
        best = -1
        while True:
            candidate = int(np.argmax(gain))
            if not np.isfinite(gain[candidate]) or gain[candidate] <= 1e-9:
                break
            if valid is not None and not valid(j[candidate]):
                active[candidate] = False
                gain[candidate] = -np.inf
                if rejected is not None:
                    rejected.append(int(usable[candidate]))
                continue
            best = candidate
            break
        if best < 0:
            break
        chosen.append(best)
        covered += (q[best] > 0.0).astype(int)
        weights = np.maximum(0.0, float(redundancy) - covered).astype(float)
        weights[~coverable] = 0.0
        if not weights.any():
            break
        distance = np.linalg.norm(j - j[best], axis=1)
        active &= distance >= min_separation
        active[best] = False
    return chosen, covered, usable


class _NativeKernelEvaluator:
    """Scores candidate poses with the authoritative native measurability chain.

    The report's coverage authority is ``core.evaluate_measurability_batch``
    driven by the schema-2 ``ScannerCapability``.  Scoring candidate poses with
    the legacy ``AreaCoverageEvaluator`` instead can pick poses whose raycast
    hit normals pass the geometric predicate while the native chain (using the
    declared target normals) rejects every sample, leaving an invalid plan even
    though the sampler reported coverable points.  Using the same chain here
    keeps proposal and verdict consistent.
    """

    def __init__(
        self,
        scenario: Any,
        capability: Any,
        extra_positions: Optional[np.ndarray] = None,
        extra_normals: Optional[np.ndarray] = None,
    ) -> None:
        self.capability = capability
        self.scene = scenario.scene
        self.samples = core.SampleBatch()
        ids: List[str] = []
        positions: List[Any] = []
        normals: List[Any] = []
        for target in scenario.dataset.get("targets", []):
            ids.extend(str(item) for item in target.get("point_ids", []))
            positions.extend(target.get("positions", []))
            normals.extend(target.get("normals", []))
        #: Number of real target samples; auxiliary surface-coverage probes
        #: (when supplied) occupy the trailing columns of the quality matrix.
        self.target_columns = len(ids)
        if extra_positions is not None and extra_normals is not None:
            extra_positions_arr = np.asarray(extra_positions, dtype=float).reshape(-1, 3)
            extra_normals_arr = np.asarray(extra_normals, dtype=float).reshape(-1, 3)
            if len(extra_positions_arr) == len(extra_normals_arr):
                for index in range(len(extra_positions_arr)):
                    ids.append(f"surface_coverage_probe_{index}")
                    positions.append(extra_positions_arr[index])
                    normals.append(extra_normals_arr[index])
        self.samples.ids = ids
        self.samples.positions_world_mm = [np.asarray(item, dtype=float) for item in positions]
        self.samples.normals_world = [np.asarray(item, dtype=float) for item in normals]
        self.samples.weights = [1.0] * len(ids)
        self.samples.validate()
        self.policy = core.MeasurabilityPolicy()
        # Batch ids are labels only (the quality matrix is indexed by row/column
        # position); caching them avoids rebuilding and formatting the same
        # naming list on every smooth-route expansion.
        self._batch_id_cache: Dict[int, List[str]] = {}

    def _pose_batch(self, poses: Sequence[Any]) -> Any:
        batch = core.PoseBatch()
        count = len(poses)
        ids = self._batch_id_cache.get(count)
        if ids is None:
            ids = [f"candidate_{index}" for index in range(count)]
            self._batch_id_cache[count] = ids
        batch.ids = ids
        batch.scanner_to_base = [pose.to_isometry() for pose in poses]
        batch.ik_reachable = [1] * count
        batch.axis_reachable = [1] * count
        batch.collision_free = [1] * count
        batch.validate()
        return batch

    def _batch(self, poses: Sequence[Any]) -> Any:
        return core.evaluate_measurability_batch(
            self.samples, self._pose_batch(poses), self.capability,
            self.scene, self.policy
        )

    def evaluate(self, pose: Any) -> Tuple[np.ndarray, np.ndarray]:
        result = self._batch([pose])
        covered = np.asarray(
            [bool(verdict.measurable) for verdict in result.verdicts], dtype=bool
        )
        quality = np.asarray(
            [float(verdict.quality_score) if verdict.measurable else 0.0
             for verdict in result.verdicts],
            dtype=float,
        )
        return covered, quality

    def evaluate_many(self, poses: Sequence[Any]) -> np.ndarray:
        """Scores many poses in one native call.

        Returns ``(poses, points)`` quality with 0 where the verdict is not
        measurable.  One batch call evaluates a few thousand poses in under a
        second; looping single-pose calls was both slow and the reason the
        candidate sweep had to be capped.
        """
        count = len(poses)
        quality = np.zeros((count, len(self.samples.ids)), dtype=np.float32)
        if count == 0:
            return quality
        batch = self._pose_batch(poses)
        # The kernel can return just the dense sample x pose score matrix
        # (same numbers, no verdict/evidence objects); this is the hot path of
        # every smooth-route expansion.
        fast = getattr(core, "evaluate_measurability_quality_matrix", None)
        if fast is not None:
            dense = np.asarray(
                fast(self.samples, batch, self.capability, self.scene,
                     self.policy),
                dtype=np.float32,
            )
            rows = min(count, dense.shape[1])
            cols = min(quality.shape[1], dense.shape[0])
            if rows > 0 and cols > 0:
                quality[:rows, :cols] = dense[:cols, :rows].T
            return quality
        result = core.evaluate_measurability_batch(
            self.samples, batch, self.capability, self.scene, self.policy
        )
        # The kernel already assembles the dense sample x pose score matrix;
        # reading it avoids a Python loop over tens of thousands of verdict
        # objects on every smooth-route expansion.
        matrix = getattr(result, "quality_matrix", None)
        if matrix is not None:
            dense = np.asarray(matrix, dtype=np.float32)
            rows = min(count, dense.shape[1])
            cols = min(quality.shape[1], dense.shape[0])
            if rows > 0 and cols > 0:
                quality[:rows, :cols] = dense[:cols, :rows].T
            return quality
        rows = result.all_pose_verdicts
        for sample_index, verdicts in enumerate(rows):
            if sample_index >= quality.shape[1]:
                break
            for pose_index, verdict in enumerate(verdicts):
                if pose_index >= count:
                    break
                if verdict.measurable:
                    score = float(verdict.quality_score)
                    if score > 0.0:
                        quality[pose_index, sample_index] = score
        return quality


def _evaluator_for_sensor(sensor_type: str) -> Any:
    if sensor_type == "area_structured_light":
        evaluator = core.AreaCoverageEvaluator()
    elif sensor_type == "multi_line_structured_light":
        evaluator = core.MultiLineCoverageEvaluator()
    else:
        return None
    evaluator.use_backend("cpu")
    return evaluator


def _kernel_masks(
    scenario: Any,
    sensor: Any,
    evaluator: Any,
    joints: np.ndarray,
    expected_points: int,
    native: Optional[_NativeKernelEvaluator] = None,
) -> np.ndarray:
    """Runs the kernel coverage evaluator on each pose.

    With the native chain active the whole candidate batch is evaluated in
    chunked native calls (occlusion and projector shadow included, exactly as
    the planner's coverage report sees them).  The legacy evaluator still
    runs pose-by-pose because it has no batch entry point.
    """
    quality = np.zeros((len(joints), expected_points), dtype=np.float32)
    if native is not None:
        chunk = 256
        for start in range(0, len(joints), chunk):
            stop = min(len(joints), start + chunk)
            poses = [
                scenario.chain.forward_kinematics(np.asarray(row, dtype=float))
                for row in joints[start:stop]
            ]
            values = native.evaluate_many(poses)
            if values.shape[1] != expected_points:
                continue
            finite = np.isfinite(values) & (values > 0.0)
            quality[start:stop] = np.where(finite, values, 0.0)
        return quality
    for index, row in enumerate(joints):
        pose = scenario.chain.forward_kinematics(np.asarray(row, dtype=float))
        report = evaluator.evaluate(
            scenario.targets, [pose], sensor, scenario.scene, scenario.profile
        )
        covered = np.asarray([bool(value) for value in report.per_point_covered])
        values = np.asarray(report.per_point_best_quality, dtype=float)
        if covered.size != expected_points or values.size != expected_points:
            continue
        positive = covered & np.isfinite(values) & (values > 0.0)
        quality[index] = np.where(positive, values, 0.0)
    return quality


def _unwrap_full_turn(
    vector: np.ndarray,
    previous: Optional[np.ndarray],
    limits: Sequence[Tuple[float, float]],
) -> np.ndarray:
    """Picks the ``2*pi``-equivalent branch of full-turn joints nearest to the
    previous station for *any* limit range whose span covers a full turn.

    The same physical sensor pose has infinitely many wrist angles; picking the
    equivalent closest to the previous station turns a 311 degree wrist "flip"
    into the 49 degree move the arm actually performs.  The valid branch count
    is derived from the joint limits instead of assuming ``-pi..pi`` or a
    particular wrist joint, so another arm's asymmetric limits (e.g.
    ``[0, 2*pi]`` or ``[-4*pi, 2*pi]``) are handled identically.
    """
    out = np.asarray(vector, dtype=float).copy()
    if previous is None:
        return out
    turn = 2.0 * math.pi
    for column, (low, high) in enumerate(limits):
        low = float(low)
        high = float(high)
        if high - low < turn - 1e-6:
            continue
        # All k with q + k*2*pi inside [low, high]; the limits themselves are
        # the table, no hard-coded branch list.
        k_low = math.ceil((low - float(out[column])) / turn - 1e-9)
        k_high = math.floor((high - float(out[column])) / turn + 1e-9)
        if k_low > k_high:
            continue
        nearest = int(round((float(previous[column]) - float(out[column])) / turn))
        k = min(max(nearest, k_low), k_high)
        out[column] = float(out[column]) + k * turn
    return out


def _polish_candidate_joints(
    chain: Any,
    joints: np.ndarray,
    limits: Sequence[Tuple[float, float]],
    valid: Callable[[Sequence[float]], bool],
    seed: int,
) -> Tuple[np.ndarray, int]:
    """Re-solves each selected sensor pose to its most natural arm branch.

    Random joint-space sampling reaches a face pose through whatever wrist
    fold happened to hit it, so neighbouring stations can sit in different
    elbow/wrist branches (measured: 153-177 degree flips between adjacent
    targets).  The camera pose is what coverage depends on; the arm
    configuration reaching it is free.  For each station the pose is re-solved
    from comfortable seeds and from the previous station's configuration,
    keeping only collision-free solutions, and the one with the best comfort /
    continuity score wins.  Sensor-pose equality keeps coverage and tracker
    visibility identical to the sampled candidate.
    """
    rows = np.asarray(joints, dtype=float)
    count = len(rows)
    if count == 0 or not hasattr(chain, "inverse_kinematics"):
        return rows, 0
    dof = int(rows.shape[1])
    low = np.asarray([pair[0] for pair in limits], dtype=float)
    high = np.asarray([pair[1] for pair in limits], dtype=float)
    mid = 0.5 * (low + high)
    half = 0.5 * (high - low)
    rng = np.random.default_rng((int(seed) ^ 0x1D0C) & 0xFFFFFFFF)
    # Seeds: the chain's zero pose, the box centre, then spread-out restarts
    # inside 75% of each joint's range (symmetric around the limits, so an
    # asymmetric joint box is sampled as densely as a symmetric one).
    seeds: List[np.ndarray] = [np.zeros(dof), mid]
    seeds += [
        np.clip(mid + rng.uniform(-0.75, 0.75, size=dof) * half, low, high)
        for _ in range(14)
    ]
    polished: List[np.ndarray] = []
    changed = 0
    previous: Optional[np.ndarray] = None
    for row in rows:
        base = np.asarray(row, dtype=float)
        pose = chain.forward_kinematics(base)
        target_matrix = np.asarray(pose.to_isometry(), dtype=float)
        trial_seeds = [base, *seeds]
        if previous is not None:
            trial_seeds.append(previous)
        solutions: List[np.ndarray] = [
            _unwrap_full_turn(base, previous, limits)
        ]
        for trial in trial_seeds:
            try:
                solved = chain.inverse_kinematics(pose, np.asarray(trial, dtype=float))
            except Exception:
                solved = None
            if solved is None:
                continue
            candidate = np.asarray(solved, dtype=float)
            if not bool(chain.within_limits(candidate)):
                continue
            candidate = _unwrap_full_turn(candidate, previous, limits)
            if not bool(chain.within_limits(candidate)):
                continue
            matrix = np.asarray(chain.forward_kinematics(candidate).to_isometry(), dtype=float)
            if (
                float(np.linalg.norm(matrix[:3, 3] - target_matrix[:3, 3]))
                > _IK_POSITION_TOL_MM
            ):
                continue
            if not np.allclose(
                matrix[:3, :3], target_matrix[:3, :3], atol=_IK_ROTATION_TOL
            ):
                continue
            solutions.append(candidate)
        unique: List[np.ndarray] = []
        seen: set = set()
        for candidate in solutions:
            key = tuple(np.round(candidate, 4).tolist())
            if key in seen:
                continue
            seen.add(key)
            unique.append(candidate)
        comfort = _comfort(np.asarray(unique), limits)
        if previous is None:
            score = comfort
        else:
            distances = np.linalg.norm(np.asarray(unique) - previous[None, :], axis=1)
            # RMS per joint keeps the continuity trade-off independent of DOF.
            rms = distances / math.sqrt(float(dof))
            score = comfort * np.exp(-_CONTINUITY_DECAY_PER_RMS_RAD * rms)
        order = np.argsort(-score, kind="stable")
        chosen: Optional[np.ndarray] = None
        for index in order:
            candidate = unique[int(index)]
            try:
                ok = bool(valid(candidate))
            except Exception:
                ok = False
            if ok:
                chosen = candidate
                break
        if chosen is None:
            chosen = unique[0]
        if not np.allclose(chosen, base, atol=1e-4):
            changed += 1
        polished.append(np.asarray(chosen, dtype=float))
        previous = np.asarray(chosen, dtype=float)
    return np.asarray(polished, dtype=float), changed


def _rare_point_anchors(
    scenario: Any,
    points: np.ndarray,
    normals: np.ndarray,
    geometry: Mapping[str, float],
    projector_checks: bool,
    limits: Sequence[Tuple[float, float]],
    feasible_joints: np.ndarray,
    kernel_quality: np.ndarray,
    comfort: np.ndarray,
    target_indices: Sequence[int],
    valid: Optional[Callable[[Sequence[float]], bool]],
    checker: Any,
    matcher: Any,
    native: Any,
    seed: int,
) -> Tuple[Dict[int, List[np.ndarray]], int]:
    """Extra gate-approved poses around weakly supported target points.

    Every target keeps at least a handful of candidate cameras after the hard
    gates, otherwise the continuous joint-space route has only an isolated
    anchor for it and may never reach it within its bounded step.  This
    searches a local joint neighbourhood around the existing kernel-verified
    rows of each rare point and returns up to ``_ANCHOR_PER_POINT`` spread
    solutions that clear collision, tracker visibility, stereo matching and
    the native measurability chain -- the same gates the route applies to
    stations.
    """
    anchors: Dict[int, List[np.ndarray]] = {}
    generated = 0
    if native is None or len(feasible_joints) == 0:
        return anchors, generated
    rng = np.random.default_rng((int(seed) ^ 0x51A7) & 0xFFFFFFFF)
    dof = int(feasible_joints.shape[1])
    comfort_arr = np.asarray(comfort, dtype=float)
    for point_index in target_indices:
        rows = np.flatnonzero(kernel_quality[:, point_index] > 0.0)
        if rows.size == 0:
            continue
        order = rows[np.argsort(-comfort_arr[rows], kind="stable")]
        seed_rows = order[:_ANCHOR_PERTURB_SEEDS]
        base_rows = np.asarray(feasible_joints[seed_rows], dtype=float)
        bases = np.repeat(base_rows, _ANCHOR_PERTURB_SAMPLES, axis=0)
        noise = rng.normal(
            0.0,
            _ANCHOR_PERTURB_SIGMA_RAD,
            size=(bases.shape[0], dof),
        )
        batch = _canonical_joints(bases + noise, limits)
        poses = [scenario.chain.forward_kinematics(row) for row in batch]
        single_point = points[int(point_index) : int(point_index) + 1]
        single_normal = normals[int(point_index) : int(point_index) + 1]
        geom = _quality_batch(
            poses,
            single_point,
            single_normal,
            geometry,
            projector_checks and native is None,
        ).reshape(-1)
        candidates = np.flatnonzero(geom > 0.0)
        if candidates.size == 0:
            continue
        batch_comfort = _comfort(batch[candidates], limits)
        score = geom[candidates].astype(float) * (0.1 + batch_comfort)
        ranked = candidates[np.argsort(-score, kind="stable")][
            :_ANCHOR_CANDIDATE_LIMIT
        ]
        accepted: List[np.ndarray] = []
        for candidate_index in ranked:
            index = int(candidate_index)
            q = np.asarray(batch[index], dtype=float)
            try:
                if not bool(scenario.chain.within_limits(q)):
                    continue
            except Exception:
                continue
            if valid is not None and not bool(valid(q)):
                continue
            pose = poses[index]
            if checker is not None:
                try:
                    verdict = checker.is_pose_visible(
                        pose, scenario.scene, scenario.profile
                    )
                except Exception:
                    continue
                if not bool(getattr(verdict, "ok", False)):
                    continue
            covered, values = native.evaluate(pose)
            if not (
                bool(np.asarray(covered)[point_index])
                and float(np.asarray(values)[point_index]) > 0.0
            ):
                continue
            if matcher is not None:
                fast = getattr(matcher, "ok", None)
                try:
                    if callable(fast):
                        if not bool(fast(q)):
                            continue
                    else:
                        result = matcher.evaluate_many([q])
                        if not result or not bool(result[0].ok):
                            continue
                except Exception:
                    continue
            if accepted and min(
                float(np.linalg.norm(q - previous)) for previous in accepted
            ) < _ANCHOR_MIN_SEPARATION:
                continue
            accepted.append(q)
            if len(accepted) >= _ANCHOR_PER_POINT:
                break
        if accepted:
            anchors[int(point_index)] = accepted
            generated += len(accepted)
    return anchors, generated


def _directed_view_anchors(
    scenario: Any,
    points: np.ndarray,
    normals: np.ndarray,
    geometry: Mapping[str, float],
    limits: Sequence[Tuple[float, float]],
    feasible_joints: np.ndarray,
    kernel_quality: np.ndarray,
    comfort: np.ndarray,
    target_indices: Sequence[int],
    seed_joints: Optional[np.ndarray],
    valid: Optional[Callable[[Sequence[float]], bool]],
    checker: Any,
    matcher: Any,
    native: Any,
) -> Tuple[Dict[int, List[np.ndarray]], int]:
    """Target-facing approach views solved with IK for points short of anchors.

    Some coverable points sit in a corner where random joint sampling finds
    only one gate-approved camera pose, and local perturbation around it stays
    trapped behind a collision or visibility barrier.  The scanner geometry
    itself says where a valid camera must be: in front of the surface point,
    between the range limits, tilted and rolled around the surface normal.
    Each such view is solved to joint configurations with IK seeded by the
    point's existing kernel rows and the selected stations, filtered with the
    same gates as any station, and kept as a spread anchor set.  Works for any
    part/robot: the pose follows the target normal and the sensor geometry.
    """
    anchors: Dict[int, List[np.ndarray]] = {}
    generated = 0
    if native is None or len(feasible_joints) == 0:
        return anchors, generated
    chain = scenario.chain
    if not hasattr(chain, "inverse_kinematics"):
        return anchors, generated
    dof = int(feasible_joints.shape[1])
    working = float(geometry["working"])
    dof_min = float(geometry["dof_min"])
    dof_max = float(geometry["dof_max"])
    max_inc = float(geometry["max_incidence"])
    distances = [working]
    for factor in (0.85, 1.15):
        candidate_dist = working * factor
        if dof_min + 5.0 <= candidate_dist <= dof_max - 5.0:
            distances.append(candidate_dist)
    tilt_cap = max(0.0, min(35.0, 0.8 * max_inc))
    tilts = [0.0]
    if tilt_cap > 1.0:
        tilts.extend([0.5 * tilt_cap, tilt_cap])
    rolls = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
    low = np.asarray([pair[0] for pair in limits], dtype=float)
    high = np.asarray([pair[1] for pair in limits], dtype=float)
    comfort_arr = np.asarray(comfort, dtype=float)
    cache: Dict[Tuple[float, ...], Tuple[bool, Optional[np.ndarray]]] = {}

    def _validate(q: np.ndarray, pose: Any) -> Tuple[bool, Optional[np.ndarray]]:
        key = tuple(round(float(value), 6) for value in q)
        cached = cache.get(key)
        if cached is not None:
            return cached
        ok = True
        mask: Optional[np.ndarray] = None
        try:
            if not bool(chain.within_limits(q)):
                ok = False
        except Exception:
            ok = False
        if ok and valid is not None:
            try:
                ok = bool(valid(q))
            except Exception:
                ok = False
        if ok and checker is not None:
            try:
                ok = bool(
                    getattr(
                        checker.is_pose_visible(pose, scenario.scene, scenario.profile),
                        "ok",
                        False,
                    )
                )
            except Exception:
                ok = False
        if ok:
            covered, values = native.evaluate(pose)
            mask = np.asarray(covered, dtype=bool) & (
                np.asarray(values, dtype=float) > 0.0
            )
        if ok and matcher is not None and mask is not None and bool(mask.any()):
            fast = getattr(matcher, "ok", None)
            try:
                if callable(fast):
                    ok = bool(fast(q))
                else:
                    result = matcher.evaluate_many([q])
                    ok = bool(result and result[0].ok)
            except Exception:
                ok = False
        cache[key] = (ok, mask)
        return ok, mask

    for point_index in target_indices:
        point = np.asarray(points[int(point_index)], dtype=float).reshape(3)
        normal = np.asarray(normals[int(point_index)], dtype=float).reshape(3)
        normal_length = float(np.linalg.norm(normal))
        if normal_length <= 1e-12:
            continue
        normal = normal / normal_length
        helper = (
            np.array([0.0, 0.0, 1.0])
            if abs(float(normal[2])) < 0.9
            else np.array([1.0, 0.0, 0.0])
        )
        e1 = np.cross(helper, normal)
        e1 /= max(1e-12, float(np.linalg.norm(e1)))
        e2 = np.cross(normal, e1)
        seeds: List[np.ndarray] = []
        rows = np.flatnonzero(kernel_quality[:, int(point_index)] > 0.0)
        if rows.size:
            order = rows[np.argsort(-comfort_arr[rows], kind="stable")][:3]
            seeds.extend(np.asarray(feasible_joints[row], dtype=float) for row in order)
        if seed_joints is not None and len(seed_joints):
            for row in np.asarray(seed_joints, dtype=float)[:2]:
                seeds.append(np.asarray(row, dtype=float))
        if not seeds:
            seeds = [
                np.zeros(dof, dtype=float),
                0.5 * (low + high) if low is not None and high is not None else np.zeros(dof),
            ]
        accepted: List[np.ndarray] = []
        trials = 0
        for distance in distances:
            for tilt in tilts:
                azimuths = (0.0,) if tilt <= 0.0 else tuple(np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False))
                for azimuth in azimuths:
                    tilt_rad = math.radians(tilt)
                    direction = math.cos(tilt_rad) * normal + math.sin(tilt_rad) * (
                        math.cos(azimuth) * e1 + math.sin(azimuth) * e2
                    )
                    direction /= max(1e-12, float(np.linalg.norm(direction)))
                    position = point + distance * direction
                    z_axis = -direction
                    reference = np.array([1.0, 0.0, 0.0])
                    if abs(float(np.dot(reference, z_axis))) > 0.9:
                        reference = np.array([0.0, 1.0, 0.0])
                    x0 = np.cross(reference, z_axis)
                    x0 /= max(1e-12, float(np.linalg.norm(x0)))
                    y0 = np.cross(z_axis, x0)
                    for roll in rolls:
                        if trials >= _ANCHOR_MAX_POSE_TRIALS:
                            break
                        if len(accepted) >= _ANCHOR_PER_POINT:
                            break
                        roll_rad = math.radians(roll)
                        xa = math.cos(roll_rad) * x0 + math.sin(roll_rad) * y0
                        ya = math.cos(roll_rad) * y0 - math.sin(roll_rad) * x0
                        matrix = np.eye(4, dtype=float)
                        matrix[:3, 0] = xa
                        matrix[:3, 1] = ya
                        matrix[:3, 2] = z_axis
                        matrix[:3, 3] = position
                        try:
                            pose = core.pose_from_matrix(matrix)
                        except Exception:
                            continue
                        trials += 1
                        for seed_q in seeds:
                            try:
                                solved = chain.inverse_kinematics(pose, np.asarray(seed_q, dtype=float))
                            except Exception:
                                solved = None
                            if solved is None:
                                continue
                            q = np.asarray(solved, dtype=float).reshape(-1)
                            if q.size != dof:
                                continue
                            try:
                                pose_fk = chain.forward_kinematics(q)
                                matrix_fk = np.asarray(pose_fk.to_isometry(), dtype=float)
                            except Exception:
                                continue
                            if (
                                float(np.linalg.norm(matrix_fk[:3, 3] - position))
                                > _IK_POSITION_TOL_MM
                                or not np.allclose(
                                    matrix_fk[:3, :3], matrix[:3, :3], atol=_IK_ROTATION_TOL
                                )
                            ):
                                continue
                            if low is not None and high is not None:
                                if np.any(q < low - 1e-9) or np.any(q > high + 1e-9):
                                    continue
                            ok, mask = _validate(q, pose_fk)
                            if not ok or mask is None or not bool(mask[int(point_index)]):
                                continue
                            if accepted and min(
                                float(np.linalg.norm(q - previous)) for previous in accepted
                            ) < _ANCHOR_MIN_SEPARATION:
                                continue
                            accepted.append(q)
                            break
                    if trials >= _ANCHOR_MAX_POSE_TRIALS or len(accepted) >= _ANCHOR_PER_POINT:
                        break
                if trials >= _ANCHOR_MAX_POSE_TRIALS or len(accepted) >= _ANCHOR_PER_POINT:
                    break
            if trials >= _ANCHOR_MAX_POSE_TRIALS or len(accepted) >= _ANCHOR_PER_POINT:
                break
        if accepted:
            anchors[int(point_index)] = accepted
            generated += len(accepted)
    return anchors, generated


def _repair_uncovered(
    scenario: Any,
    sensor: Any,
    evaluator: Any,
    points: np.ndarray,
    normals: np.ndarray,
    geometry: Mapping[str, float],
    projector_checks: bool,
    limits: Sequence[Tuple[float, float]],
    feasible_joints: np.ndarray,
    kernel_quality: np.ndarray,
    uncovered: Sequence[int],
    valid: Optional[Callable[[Sequence[float]], bool]],
    comfort: np.ndarray,
    seed: int,
    native: Optional[_NativeKernelEvaluator] = None,
) -> List[Tuple[np.ndarray, int]]:
    """Looks for a collision-free neighbour of a colliding covering pose.

    A target whose only kernel-covering samples are visually self-colliding
    keeps one station's worth of coverage missing.  Around the best such
    samples a small Gaussian perturbation search finds a nearby pose that is
    still inside the optical envelope, collision-free and kernel-confirmed.
    """
    repaired: List[Tuple[np.ndarray, int]] = []
    if len(uncovered) == 0 or len(feasible_joints) == 0:
        return repaired
    rng = np.random.default_rng((int(seed) ^ 0x7A11) & 0xFFFFFFFF)
    dof = int(feasible_joints.shape[1])
    for target_index in uncovered:
        rows = np.flatnonzero(kernel_quality[:, target_index] > 0.0)
        if rows.size == 0:
            continue
        score = kernel_quality[rows, target_index] * np.asarray(comfort, dtype=float)[rows]
        order = rows[np.argsort(-score, kind="stable")[:_REPAIR_SEEDS]]
        found: Optional[np.ndarray] = None
        for seed_row in order:
            base = np.asarray(feasible_joints[seed_row], dtype=float)
            noise = rng.normal(0.0, _REPAIR_SIGMA_RAD, size=(_REPAIR_SAMPLES, dof))
            batch = _canonical_joints(base[None, :] + noise, limits)
            poses = [scenario.chain.forward_kinematics(row) for row in batch]
            single_point = points[target_index : target_index + 1]
            single_normal = normals[target_index : target_index + 1]
            geom = _quality_batch(
                poses, single_point, single_normal, geometry, projector_checks
            ).reshape(-1)
            candidates = np.flatnonzero(geom > 0.0)
            if candidates.size == 0:
                continue
            comfort_batch = _comfort(batch[candidates], limits)
            ranked = candidates[np.argsort(-comfort_batch, kind="stable")][:12]
            for index in ranked:
                q = np.asarray(batch[index], dtype=float)
                if valid is not None and not valid(q):
                    continue
                try:
                    if not bool(scenario.chain.within_limits(q)):
                        continue
                except Exception:
                    continue
                pose = scenario.chain.forward_kinematics(q)
                if native is not None:
                    covered, values = native.evaluate(pose)
                else:
                    report = evaluator.evaluate(
                        scenario.targets, [pose], sensor, scenario.scene, scenario.profile
                    )
                    values = np.asarray(report.per_point_best_quality, dtype=float)
                    covered = np.asarray([bool(value) for value in report.per_point_covered])
                if (
                    values.size == len(points)
                    and covered.size == len(points)
                    and bool(covered[target_index])
                    and float(values[target_index]) > 0.0
                ):
                    found = q
                    break
            if found is not None:
                break
        if found is not None:
            repaired.append((found, int(target_index)))
    return repaired


def augment_scenario_with_target_candidates(
    scenario: Any,
    *,
    capability: Any = None,
    max_candidates: int = _MAX_EXTRA_CANDIDATES,
    include_smooth_route: bool = True,
    surface_probes: bool = True,
) -> Dict[str, Any]:
    """Appends reachable, target-facing candidates to a URDF-backed scenario.

    The base lattice stays in place at indices ``[0, lattice_count)`` so
    existing pose indices and provenance remain stable; the new joint vectors
    are appended and mirrored into ``candidate_poses`` by the same forward
    kinematics.  ``scenario.dataset["candidate_generation"]`` records the
    sampling diagnostics.

    Args:
        scenario: Scenario built by :func:`build_scenario` with ``urdf_path``.
        capability: Optional schema-2 ``ScannerCapability``.  When given, the
            authoritative native measurability chain scores candidates so the
            sampler does not propose poses the report will reject.
        max_candidates: Cap on appended candidates.

    Returns:
        Diagnostics dictionary (also stored in the dataset mirror).
    """
    rows = list(scenario.dataset.get("targets") or [])
    points, normals = _collect_targets(rows)
    stats: Dict[str, Any] = {
        "sample_count": 0,
        "feasible_samples": 0,
        "kernel_evaluated": 0,
        "target_points": int(len(points)),
        "coverable_points": 0,
        "selected_candidates": 0,
        "redundancy": int(_REDUNDANCY),
    }
    generation = scenario.dataset.setdefault("candidate_generation", {})
    base_count = int(generation.get("lattice_count", len(scenario.candidate_poses)))
    if len(points) == 0:
        generation["target_oriented_sampling"] = dict(stats)
        return stats
    config = scenario.config
    chain = scenario.chain
    dof = int(chain.dof())
    geometry = _sensor_geometry(scenario, config)
    limits = _limits_for_config(config, dof)
    urdf_path = generation.get("urdf_path")
    if isinstance(urdf_path, str) and urdf_path:
        urdf_limits = _limits_for_urdf(urdf_path, dof)
        if urdf_limits:
            limits = _intersect_limits(limits, urdf_limits)
    valid, _kinematics = _collision_guard(
        scenario, config, urdf_path if isinstance(urdf_path, str) else None
    )
    stats["collision_filter"] = bool(valid is not None)
    projector_checks = _profile_level_name(scenario.profile) != "low"
    # Stereo matched-marker hard gate: the HUD's real stereo detection model
    # decides whether a candidate station can localise at all.  Building the
    # matcher is best-effort here (lightweight test doubles without real
    # geometry leave the historical path intact); the planner re-checks every
    # surviving candidate with the same matcher in ``_plan_core``.
    stereo_threshold = 4
    matcher: Any = None
    try:
        from sim.tracker_match import TrackerStereoMatcher

        resolver = getattr(config, "tracker_min_matched", None)
        if callable(resolver):
            stereo_threshold = int(resolver())
        else:
            stereo_threshold = int(getattr(config, "_tracker_min_matched", 4))
        matcher = TrackerStereoMatcher(
            scenario.dataset,
            urdf_path=urdf_path if isinstance(urdf_path, str) else None,
            threshold=stereo_threshold,
        )
        if not matcher.available:
            matcher = None
    except Exception:
        matcher = None
    stats["stereo_match"] = bool(matcher is not None)
    stats["stereo_min_matched"] = int(stereo_threshold)
    native = (
        _NativeKernelEvaluator(scenario, capability) if capability is not None else None
    )
    surface_probe_points = np.zeros((0, 3), dtype=float)
    surface_probe_normals = np.zeros((0, 3), dtype=float)
    if native is not None and surface_probes:
        try:
            from .surface_probes import build_surface_probes

            workpiece = (scenario.dataset.get("workpiece") or {})
            probe_points, probe_normals = build_surface_probes(
                workpiece.get("vertices"),
                workpiece.get("triangles"),
                points,
                normals,
                max_points=_SURFACE_GOAL_PROBES,
            )
            if len(probe_points):
                surface_probe_points = probe_points
                surface_probe_normals = probe_normals
        except Exception:
            surface_probe_points = np.zeros((0, 3), dtype=float)
            surface_probe_normals = np.zeros((0, 3), dtype=float)
    stats["surface_probes"] = int(len(surface_probe_points))
    rng = np.random.default_rng(
        (int(getattr(config, "seed", lambda: 42)()) ^ 0x5A17C9) & 0xFFFFFFFF
    )
    low = np.asarray([pair[0] for pair in limits], dtype=float)
    high = np.asarray([pair[1] for pair in limits], dtype=float)
    samples = rng.uniform(low, high, size=(int(_SAMPLES), dof))
    anchors = np.vstack((np.zeros((1, dof)), ((low + high) * 0.5)[None, :]))
    samples = np.vstack((anchors, samples))
    samples = _canonical_joints(samples, limits)

    geometric = np.empty((len(samples), len(points)), dtype=np.float32)
    # Native chains expose one batched FK returning (N, 16) row-major 4x4
    # matrices; lightweight test doubles without it keep the pose-object path.
    batch_fk = getattr(chain, "forward_kinematics_batch", None)
    for start in range(0, len(samples), _BATCH):
        stop = min(len(samples), start + _BATCH)
        matrices = None
        if callable(batch_fk):
            try:
                candidate = np.asarray(
                    batch_fk(np.asarray(samples[start:stop], dtype=float)),
                    dtype=float,
                )
                if candidate.size == (stop - start) * 16:
                    matrices = candidate.reshape(stop - start, 4, 4)
            except Exception:
                matrices = None
        # With the native chain active, leave projector filtering to it: the
        # geometric proxy's projector side (+baseline) disagrees with the
        # capability evaluator's (-baseline), so pre-filtering on it could
        # discard the very poses the authoritative verdict would accept.
        if matrices is not None:
            geometric[start:stop] = _quality_batch_from_matrices(
                matrices, points, normals, geometry, projector_checks and native is None
            )
        else:
            poses = [chain.forward_kinematics(row) for row in samples[start:stop]]
            geometric[start:stop] = _quality_batch(
                poses, points, normals, geometry, projector_checks and native is None
            )
    feasible_rows = np.flatnonzero(geometric.sum(axis=1) > 0.0)
    stats["sample_count"] = int(len(samples))
    stats["feasible_samples"] = int(feasible_rows.size)
    if feasible_rows.size == 0:
        generation["target_oriented_sampling"] = dict(stats)
        return stats

    feasible_joints = samples[feasible_rows]
    if feasible_joints.shape[0] > _MAX_KERNEL_EVAL:
        # Per-target seat allocation instead of a pure global strength ranking:
        # border/recess targets stay represented in the kernel-verified pool.
        keep_rows = _select_kernel_rows(
            geometric[feasible_rows],
            feasible_joints,
            limits,
            int(_MAX_KERNEL_EVAL),
        )
        feasible_joints = feasible_joints[keep_rows]
    kernel_quality = _kernel_masks(
        scenario, scenario.sensor_model(), _evaluator_for_sensor(scenario.sensor_type),
        feasible_joints, len(points), native=native,
    )
    stats["kernel_source"] = (
        "native_measurability" if native is not None else "area_coverage_evaluator"
    )
    stats["kernel_evaluated"] = int(len(feasible_joints))
    stats["coverable_points"] = int(np.count_nonzero((kernel_quality > 0.0).any(axis=0)))
    comfort = _comfort(feasible_joints, limits)
    # Tracker visibility and HUD collision are hard gates downstream: a pose
    # the fixed stereo cameras cannot see or the Studio paints red loses its
    # station no matter how well it measures the part.  Measured on the default
    # door station 32 of 48 set-cover picks were rejected after planning (67%)
    # and 3 of 7 stations the HUD flagged had self-colliding wrist capsules;
    # the sampler must not spend its candidate budget on those postures.
    allowed = np.zeros(len(feasible_joints), dtype=bool)
    candidate_rows = np.flatnonzero((kernel_quality > 0.0).any(axis=1))
    allowed[candidate_rows] = True
    checker: Any = None
    try:
        checker = core.make_tracker_visibility_checker_with_profile(
            config.cell_json(), scenario.profile, "cpu"
        )
        candidate_poses = [
            chain.forward_kinematics(np.asarray(row, dtype=float))
            for row in feasible_joints[candidate_rows]
        ]
        filter_report = checker.filter_candidates_detailed(
            candidate_poses, scenario.scene, scenario.profile
        )
        rejected_visible = {int(index) for index in filter_report.rejected_indices}
        visible_local = np.asarray(
            [index not in rejected_visible for index in range(len(candidate_rows))],
            dtype=bool,
        )
        allowed[candidate_rows[~visible_local]] = False
        stats["tracker_filter"] = True
        stats["tracker_rejected"] = int(len(candidate_rows) - int(visible_local.sum()))
    except Exception:
        stats["tracker_filter"] = False
    rejected: List[int] = []
    if valid is not None:
        for row in candidate_rows:
            if not allowed[row]:
                continue
            if not valid(feasible_joints[row]):
                allowed[row] = False
                rejected.append(int(row))
    stats["collision_rejected"] = len(rejected)
    # Posture floor: pick the highest comfort threshold whose surviving pool
    # can still measure every coverable point.  Multiplying the greedy gain by
    # a comfort bias was not enough -- a folded wrist covering one extra point
    # could still win over a natural posture.  Adaptive because a lower
    # threshold is the right fallback for parts whose only views are awkward.
    coverable = (kernel_quality > 0.0).any(axis=0)
    comfort_floor = 0.0
    if allowed.any():
        for threshold in np.arange(0.65, -1e-9, -0.025):
            pool = allowed & (comfort >= float(threshold))
            if not bool(pool.any()):
                continue
            seen = (kernel_quality[pool] > 0.0).any(axis=0)
            if bool(np.all(seen | ~coverable)):
                comfort_floor = float(threshold)
                break
    allowed &= comfort >= comfort_floor
    stats["comfort_floor"] = round(float(comfort_floor), 4)
    stats["candidate_pool"] = int(allowed.sum())
    stereo_rejected_rows: List[int] = []
    selected_stereo_min: Optional[int] = None

    def _select_with_stereo() -> Tuple[List[int], np.ndarray, np.ndarray, List[Any]]:
        nonlocal stereo_rejected_rows
        chosen_local, covered_local, usable_local = _select_candidates(
            kernel_quality,
            feasible_joints,
            max_candidates=int(max_candidates),
            comfort=comfort,
            valid=None,
            allowed=allowed,
        )
        selected_results: List[Any] = []
        if matcher is not None:
            # A candidate that fails the stereo minimum is not usable: remove
            # it from the pool and re-run the greedy cover so its budget goes
            # to the next best station instead of being silently dropped later.
            for _attempt in range(8):
                if not chosen_local:
                    selected_results = []
                    break
                rows = [int(usable_local[index]) for index in chosen_local]
                selected_results = matcher.evaluate_many(
                    [feasible_joints[row] for row in rows]
                )
                failures = [
                    (row, result)
                    for row, result in zip(rows, selected_results)
                    if not bool(getattr(result, "ok", False))
                ]
                if not failures:
                    break
                for row, _result in failures:
                    allowed[row] = False
                    stereo_rejected_rows.append(int(row))
                chosen_local, covered_local, usable_local = _select_candidates(
                    kernel_quality,
                    feasible_joints,
                    max_candidates=int(max_candidates),
                    comfort=comfort,
                    valid=None,
                    allowed=allowed,
                )
                selected_results = []
        return chosen_local, covered_local, usable_local, selected_results

    chosen, covered, usable, selected_results = _select_with_stereo()
    kernel_counts = (kernel_quality > 0.0).sum(axis=0)
    pool_counts = ((kernel_quality > 0.0) & allowed[:, None]).sum(axis=0)
    rare_points = np.flatnonzero(coverable & (pool_counts < 8))
    stats["rare_pool_points"] = [
        {
            "point": int(index),
            "kernel_rows": int(kernel_counts[index]),
            "pool_rows": int(pool_counts[index]),
        }
        for index in rare_points
    ]
    stats["stereo_rejected"] = len(stereo_rejected_rows)
    stats["candidate_pool"] = int(allowed.sum())
    if selected_results:
        selected_stereo_min = min(int(result.matched) for result in selected_results)
        stats["stereo_selected_min"] = int(selected_stereo_min)
    selected_joints = np.asarray(
        [feasible_joints[usable[index]] for index in chosen], dtype=float
    )
    if len(selected_joints) and valid is not None:
        polished_joints, polished_count = _polish_candidate_joints(
            chain,
            selected_joints,
            limits,
            valid,
            int(getattr(config, "seed", lambda: 42)()),
        )
        if matcher is not None and len(polished_joints):
            # Re-solving IK can land on a different arm branch for the same
            # camera pose; self-occlusion of the cage can then change.  Keep a
            # polished branch only when it still meets the stereo minimum,
            # otherwise fall back to the collision-valid sampled branch.
            polished_results = matcher.evaluate_many(polished_joints)
            kept: List[np.ndarray] = []
            for index, result in enumerate(polished_results):
                if bool(result.ok):
                    kept.append(polished_joints[index])
                else:
                    kept.append(selected_joints[index])
            polished_joints = np.asarray(kept, dtype=float)
            if selected_results and len(selected_results) == len(polished_results):
                kept_matches = [
                    int(polished_results[i].matched)
                    if bool(polished_results[i].ok)
                    else int(selected_results[i].matched)
                    for i in range(len(polished_results))
                ]
                stats["stereo_selected_min"] = int(min(kept_matches))
        stats["polished_candidates"] = int(polished_count)
        selected_joints = polished_joints
    else:
        stats["polished_candidates"] = 0
    extra_anchors: Dict[int, List[np.ndarray]] = {}
    if native is not None:
        anchor_pool = ((kernel_quality > 0.0) & allowed[:, None]).any(axis=0)
        anchor_counts = ((kernel_quality > 0.0) & allowed[:, None]).sum(axis=0)
        anchor_targets = np.flatnonzero(
            anchor_pool & (anchor_counts < _ANCHOR_POOL_ROWS)
        )
        if anchor_targets.size:
            extra_anchors, anchor_generated = _rare_point_anchors(
                scenario,
                points,
                normals,
                geometry,
                projector_checks,
                limits,
                feasible_joints,
                kernel_quality,
                comfort,
                [int(value) for value in anchor_targets],
                valid,
                checker,
                matcher,
                native,
                int(getattr(config, "seed", lambda: 42)()),
            )
            stats["anchor_seeded_points"] = int(len(extra_anchors))
            stats["anchors_generated"] = int(anchor_generated)
            deficit = [
                int(index)
                for index in anchor_targets
                if int(anchor_counts[index])
                + len(extra_anchors.get(int(index), []))
                < _ANCHOR_POOL_ROWS
            ]
            if deficit:
                directed, directed_generated = _directed_view_anchors(
                    scenario,
                    points,
                    normals,
                    geometry,
                    limits,
                    feasible_joints,
                    kernel_quality,
                    comfort,
                    deficit,
                    selected_joints,
                    valid,
                    checker,
                    matcher,
                    native,
                )
                for index, vectors in directed.items():
                    extra_anchors.setdefault(int(index), []).extend(
                        np.asarray(vectors, dtype=float)
                    )
                stats["anchor_directed_points"] = int(len(directed))
                stats["anchor_directed"] = int(directed_generated)
                stats["anchors_generated"] = int(
                    anchor_generated + directed_generated
                )
    uncovered = [
        index
        for index in range(len(points))
        if bool((kernel_quality > 0.0).any(axis=0)[index]) and covered[index] == 0
    ]
    repaired = _repair_uncovered(
        scenario,
        scenario.sensor_model(),
        _evaluator_for_sensor(scenario.sensor_type),
        points,
        normals,
        geometry,
        projector_checks,
        limits,
        feasible_joints,
        kernel_quality,
        uncovered,
        valid,
        comfort,
        int(getattr(config, "seed", lambda: 42)()),
        native=native,
    )
    stats["repaired_candidates"] = len(repaired)
    if repaired and matcher is not None:
        repaired_results = matcher.evaluate_many([vector for vector, _target in repaired])
        accepted = [
            (vector, target)
            for (vector, target), result in zip(repaired, repaired_results)
            if bool(result.ok)
        ]
        stats["stereo_repaired_rejected"] = len(repaired) - len(accepted)
        repaired = accepted
    appended: List[List[float]] = []
    for row in selected_joints:
        q = [float(value) for value in row]
        try:
            if not bool(chain.within_limits(np.asarray(q, dtype=float))):
                continue
        except Exception:
            continue
        scenario.candidate_joint_angles.append(q)
        scenario.candidate_poses.append(chain.forward_kinematics(np.asarray(q, dtype=float)))
        appended.append(q)
    for vector, _target_index in repaired:
        if len(appended) >= int(max_candidates):
            break
        q = [float(value) for value in vector]
        try:
            if not bool(chain.within_limits(np.asarray(q, dtype=float))):
                continue
        except Exception:
            continue
        scenario.candidate_joint_angles.append(q)
        scenario.candidate_poses.append(chain.forward_kinematics(np.asarray(q, dtype=float)))
        appended.append(q)

    # 5b. Continuous joint-space walk: add a smooth station route at the end of
    # the candidate list.  Each station is at most one bounded joint step from
    # the last one and is gated exactly like a normal candidate (collision +
    # tracker visibility + stereo matched markers).  ``generation["smooth_route"]``
    # records the appended indices so the planner can prefer the route when it
    # proves full coverable coverage; otherwise the scattered pool is kept.
    smooth_record: Dict[str, Any] = {"used": False}
    chain_appended = 0
    if native is not None and len(selected_joints) and include_smooth_route:
        try:
            from .smooth_route import (
                DEFAULT_MAX_STATIONS,
                SmoothRouteSettings,
                plan_smooth_route,
            )

            goal_mask = ((kernel_quality > 0.0) & allowed[:, None]).any(axis=0)
            # Rarely-measurable points (few candidate pool rows can see them)
            # get a higher walk weight so a station passing near them does not
            # spend its step on an already-common point and lose the view.
            point_frequency = ((kernel_quality > 0.0) & allowed[:, None]).sum(axis=0)
            frequency_peak = max(1, int(point_frequency.max())) if point_frequency.size else 1
            goal_weights = np.where(
                goal_mask, 1.0 + (1.0 - point_frequency / float(frequency_peak)), 0.0
            )
            # Joint-space anchors per goal point: surviving pool rows that
            # actually measure it.  The walk steers through zero-gain gaps
            # towards the nearest remaining anchor instead of drifting.
            # Among the rows that see a point, prefer the *broad* views (rows
            # measuring many goal points at once) over comfortable close-ups:
            # a close-up certifies one point but its small optical footprint
            # leaves most of the surrounding surface unscanned, and the walk
            # would need many extra stations to finish.  Comfort only breaks
            # ties between equally wide views.
            pool_comfort = _comfort(feasible_joints, limits)
            row_breadth = (kernel_quality > 0.0).sum(axis=1).astype(float)
            goal_anchors: List[Any] = [None] * len(points)
            for point_index in range(len(points)):
                if not bool(goal_mask[point_index]):
                    continue
                rows = np.flatnonzero(
                    (kernel_quality[:, point_index] > 0.0) & allowed
                )
                extra = extra_anchors.get(int(point_index))
                if rows.size == 0 and not extra:
                    continue
                if rows.size > 8:
                    rank = row_breadth[rows] + 0.25 * pool_comfort[rows]
                    order = np.argsort(-rank, kind="stable")[:8]
                    rows = rows[order]
                base_rows = feasible_joints[rows] if rows.size else None
                if extra:
                    added = np.asarray(extra, dtype=float).reshape(-1, int(dof))
                    base_rows = (
                        added if base_rows is None else np.vstack((base_rows, added))
                    )
                if base_rows is not None:
                    goal_anchors[point_index] = base_rows
            seed_rows = [int(usable[index]) for index in chosen]
            if seed_rows:
                seed_quality = kernel_quality[seed_rows]
                seed_cover = (seed_quality > 0.0).sum(axis=1).astype(float)
                seed_bias = np.asarray(
                    _comfort(feasible_joints[seed_rows], limits), dtype=float
                )
                seed_index = int(np.argmax(seed_cover * seed_bias))
                seed_q = np.asarray(selected_joints[seed_index], dtype=float)
                gate_cache: Dict[Tuple[float, ...], bool] = {}

                def _smooth_station_ok(qv: np.ndarray, pose: Any) -> bool:
                    key = tuple(round(float(value), 6) for value in qv)
                    cached = gate_cache.get(key)
                    if cached is not None:
                        return cached
                    ok = True
                    if checker is not None:
                        try:
                            verdict = checker.is_pose_visible(
                                pose, scenario.scene, scenario.profile
                            )
                            ok = bool(verdict.ok)
                        except Exception:
                            ok = False
                    if ok and matcher is not None:
                        fast = getattr(matcher, "ok", None)
                        if callable(fast):
                            ok = bool(fast(qv))
                        else:
                            ok = bool(matcher.evaluate_many([qv])[0].ok)
                    gate_cache[key] = ok
                    return ok

                # Auxiliary surface-coverage goals: the mesh-derived probes are
                # evaluated by a second native evaluator whose quality matrix
                # carries them in trailing columns.  Pool rows (already
                # collision/tracker/stereo approved) decide which probes are
                # reachable and provide their joint-space anchors.  The walk
                # covers targets and probes together, so it visits the oblique
                # views that light up rims and hole borders instead of stopping
                # as soon as the sparse targets are done.
                walk_goal_mask = goal_mask
                walk_weights = goal_weights
                walk_anchors = goal_anchors
                walk_evaluate = native.evaluate_many
                aux_total = 0
                if len(surface_probe_points):
                    pooled_rows = np.flatnonzero(allowed)
                    if pooled_rows.size:
                        walk_native = _NativeKernelEvaluator(
                            scenario,
                            capability,
                            surface_probe_points,
                            surface_probe_normals,
                        )
                        pooled_poses = [
                            chain.forward_kinematics(
                                np.asarray(feasible_joints[row], dtype=float)
                            )
                            for row in pooled_rows
                        ]
                        pooled_matrix = np.asarray(
                            walk_native.evaluate_many(pooled_poses), dtype=float
                        )
                        aux_count = len(surface_probe_points)
                        aux_columns = pooled_matrix[:, len(points):len(points) + aux_count]
                        aux_measure = aux_columns > 0.0
                        aux_coverable = aux_measure.any(axis=0)
                        aux_total = int(np.count_nonzero(aux_coverable))
                        stats["surface_goal_points"] = aux_total
                        if aux_total:
                            aux_frequency = aux_measure.sum(axis=0)
                            aux_peak = max(1, int(aux_frequency.max()))
                            pooled_comfort = pool_comfort[pooled_rows]
                            pooled_breadth = (
                                row_breadth[pooled_rows]
                                + aux_measure.sum(axis=1).astype(float)
                            )
                            probe_anchors: List[Any] = [None] * aux_count
                            for probe_index in np.flatnonzero(aux_coverable):
                                local_rows = np.flatnonzero(
                                    aux_measure[:, int(probe_index)]
                                )
                                if local_rows.size > 8:
                                    rank = (
                                        pooled_breadth[local_rows]
                                        + 0.25 * pooled_comfort[local_rows]
                                    )
                                    local_rows = local_rows[
                                        np.argsort(-rank, kind="stable")[:8]
                                    ]
                                probe_anchors[int(probe_index)] = feasible_joints[
                                    pooled_rows[local_rows]
                                ]
                            aux_weights = np.where(
                                aux_coverable,
                                1.0 + (1.0 - aux_frequency / float(aux_peak)),
                                0.0,
                            )
                            walk_goal_mask = np.concatenate(
                                [goal_mask, aux_coverable]
                            )
                            walk_weights = np.concatenate([goal_weights, aux_weights])
                            walk_anchors = list(goal_anchors) + probe_anchors
                            walk_evaluate = walk_native.evaluate_many
                            # Start the walk at the selected station that sees
                            # the widest combined set of targets + surface
                            # probes: a broad first view sets the route on the
                            # coverage-rich side of the joint space instead of
                            # starting from a narrow close-up.
                            row_to_pool = {
                                int(row): position
                                for position, row in enumerate(pooled_rows)
                            }
                            best_seed_score = -1.0
                            for selected_index in range(len(selected_joints)):
                                row = int(usable[int(chosen[selected_index])])
                                position = row_to_pool.get(row)
                                if position is None:
                                    continue
                                seen = int(
                                    np.count_nonzero(pooled_matrix[position] > 0.0)
                                )
                                score = float(seen) * float(
                                    pool_comfort[row]
                                )
                                if score > best_seed_score:
                                    best_seed_score = score
                                    seed_q = np.asarray(
                                        selected_joints[selected_index], dtype=float
                                    )

                smooth_seed = (
                    int(getattr(config, "seed", lambda: 42)()) ^ 0x5A17C9A5
                ) & 0xFFFFFFFF

                def _run_walk(
                    walk_mask: np.ndarray,
                    walk_weight: np.ndarray,
                    walk_anchor: List[Any],
                    evaluator: Any,
                ) -> Any:
                    goal_count = int(np.count_nonzero(walk_mask))
                    station_cap = max(
                        int(DEFAULT_MAX_STATIONS),
                        min(240, int(math.ceil(goal_count * 0.75)) + 8),
                    )
                    return plan_smooth_route(
                        dof=dof,
                        limits=limits,
                        forward=chain.forward_kinematics,
                        evaluate_many=evaluator,
                        seed_joint=seed_q,
                        goal_mask=walk_mask,
                        goal_weights=walk_weight,
                        goal_anchors=walk_anchor,
                        rng=np.random.default_rng(smooth_seed),
                        valid=(lambda q: bool(valid(q))) if valid is not None else None,
                        station_ok=_smooth_station_ok,
                        settings=SmoothRouteSettings(max_stations=station_cap),
                    )

                smooth = _run_walk(
                    walk_goal_mask, walk_weights, walk_anchors, walk_evaluate
                )
                goal_points = int(np.count_nonzero(walk_goal_mask))
                covered_goal = int(
                    np.count_nonzero(
                        np.asarray(smooth.covered, dtype=bool) & walk_goal_mask
                    )
                )
                surface_fallback = False
                if (
                    aux_total
                    and not (
                        smooth.reached_goal
                        and covered_goal >= goal_points
                    )
                ):
                    # A probe the sampled pool saw once but the bounded walk
                    # could not reach must not cost the plan its target
                    # coverage: retry with the sparse targets alone.
                    stats["surface_walk_fallback"] = True
                    surface_fallback = True
                    smooth = _run_walk(
                        goal_mask, goal_weights, goal_anchors, native.evaluate_many
                    )
                    goal_points = int(np.count_nonzero(goal_mask))
                    covered_goal = int(
                        np.count_nonzero(
                            np.asarray(smooth.covered, dtype=bool) & goal_mask
                        )
                    )
                smooth_record = _public_smooth_record(smooth, goal_points)
                smooth_record["enabled"] = True
                smooth_record["surface_goal_points"] = int(
                    0 if surface_fallback else aux_total
                )
                smooth_record["surface_covered"] = int(np.count_nonzero(smooth.covered))
                smooth_record["used"] = bool(
                    smooth.reached_goal and covered_goal >= goal_points
                )
                chain_indices: List[int] = []
                if smooth_record["used"]:
                    joint_index: Dict[Tuple[float, ...], int] = {
                        tuple(round(float(value), 6) for value in joint): index
                        for index, joint in enumerate(scenario.candidate_joint_angles)
                    }
                    for station in smooth.stations:
                        key = tuple(round(float(value), 6) for value in station)
                        index = joint_index.get(key)
                        if index is None:
                            q = [float(value) for value in station]
                            if not bool(chain.within_limits(np.asarray(q, dtype=float))):
                                continue
                            scenario.candidate_joint_angles.append(q)
                            scenario.candidate_poses.append(chain.forward_kinematics(np.asarray(q, dtype=float)))
                            index = len(scenario.candidate_joint_angles) - 1
                            chain_appended += 1
                            joint_index[key] = index
                        if index not in chain_indices:
                            chain_indices.append(int(index))
                smooth_record["indices"] = chain_indices
                if not chain_indices:
                    smooth_record["used"] = False
                stats["smooth_route"] = dict(smooth_record)
        except Exception as exc:  # pragma: no cover - defensive fallback
            smooth_record = {
                "enabled": False,
                "used": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            stats["smooth_route"] = dict(smooth_record)
    else:
        stats["smooth_route"] = dict(smooth_record)
    stats["selected_candidates"] = len(appended) + chain_appended
    covered_total = int(np.count_nonzero(covered > 0))
    if repaired:
        covered_total = int(
            np.count_nonzero(covered > 0)
            + len({target for _vector, target in repaired})
        )
    if chosen or repaired:
        stats["covered_points_after_selection"] = min(
            covered_total, int(stats["coverable_points"])
        )
    generation.update(
        {
            "source": "urdf_chain_with_target_oriented_candidates",
            "lattice_count": base_count,
            "target_oriented_count": len(appended) + chain_appended,
            "target_oriented_sampling": dict(stats),
            "smooth_route": dict(smooth_record),
        }
    )
    return stats
