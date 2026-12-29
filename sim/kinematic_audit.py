# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kinematic consistency gate: kernel chain vs. Studio URDF kinematics.

Inspired by JointProbe (https://github.com/sige0002/jointprobe, MIT License):
zero-pose agreement is necessary but *not* sufficient for a correct robot
model.  A swapped joint index can pass every zero-position check and still
separate the tool by tens of millimetres as soon as a single joint moves, so
this module checks the wiring itself:

1. **Joint metadata** -- the kernel URDF loader (``urdf_parser_py`` via
   :class:`sim.scene_builder.SceneBuilder`) and the Studio loader
   (:func:`sim.urdf_visual.parse_urdf_visual`) must agree on movable joint
   names, declaration order, types, axes, origins and effective limits.
2. **Single-joint witnesses** -- from the zero pose every movable joint is
   perturbed by ``perturb_rad`` on both chains.  The TCP displacement of each
   joint is its witness; the two chains must agree on every witness vector and
   every joint must produce a non-zero witness (a dead / mis-wired joint is
   reported, not silently accepted).
3. **Wiring suspects** -- when witness ``i`` mismatches but matches witness
   ``j`` (and vice versa), the pair is reported as a suspected swap.
4. **Combined poses** -- deterministic random configurations inside the joint
   limits compare full FK position and orientation.

The gate is intentionally dependency-light (NumPy + existing loaders) and
pure Python; it never touches the C++ JSON contracts.  Run it as a CLI::

    python -m sim.kinematic_audit --urdf configs/demo_arm.urdf
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "DEFAULT_PERTURB_RAD",
    "DEFAULT_POSITION_TOLERANCE_MM",
    "DEFAULT_ROTATION_TOLERANCE_RAD",
    "audit_kinematic_consistency",
    "detect_suspected_swaps",
    "format_audit_text",
    "main",
]

DEFAULT_PERTURB_RAD = 0.5
DEFAULT_POSITION_TOLERANCE_MM = 0.01
DEFAULT_ROTATION_TOLERANCE_RAD = 1e-5
DEFAULT_WITNESS_MIN_MM = 1e-3
DEFAULT_METADATA_TOLERANCE = 1e-4
DEFAULT_COMBINED_SAMPLES = 16


def _core() -> Any:
    import inspect_studio  # noqa: F401  -- registers the CUDA/kernel DLL dirs
    import inspect_core

    return inspect_core


def _rotation_angle(first: np.ndarray, second: np.ndarray) -> float:
    """Shortest rotation angle between two 3x3 rotation matrices (rad)."""
    relative = np.asarray(first, dtype=float).T @ np.asarray(second, dtype=float)
    cosine = 0.5 * (float(np.trace(relative)) - 1.0)
    return float(math.acos(max(-1.0, min(1.0, cosine))))


def _rotation_vector(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Axis-angle vector ``e`` with ``first @ exp(e) ~= second`` (rad)."""
    relative = np.asarray(first, dtype=float).T @ np.asarray(second, dtype=float)
    cosine = 0.5 * (float(np.trace(relative)) - 1.0)
    cosine = max(-1.0, min(1.0, cosine))
    skew = np.array(
        [
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ],
        dtype=float,
    ) * 0.5
    sine = float(np.linalg.norm(skew))
    if sine < 1e-9:
        if cosine > 0.0:
            return np.zeros(3, dtype=float)
        diagonal = np.maximum(np.diag(relative) + 1.0, 0.0)
        index = int(np.argmax(diagonal))
        vector = np.zeros(3, dtype=float)
        vector[index] = math.sqrt(max(0.0, diagonal[index] * 0.5))
        pivot = vector[index]
        if pivot > 1e-9:
            for other in range(3):
                if other == index:
                    continue
                vector[other] = (
                    relative[index, other] + relative[other, index]
                ) * 0.25 / pivot
        norm = float(np.linalg.norm(vector))
        return vector * (math.pi / norm) if norm > 1e-9 else np.zeros(3)
    angle = math.atan2(sine, cosine)
    return skew * (angle / sine)


def _origin_delta_mm_rpy(
    first_xyz: Sequence[float],
    first_rpy: Sequence[float],
    second_xyz: Sequence[float],
    second_rpy: Sequence[float],
) -> float:
    xyz = np.asarray(first_xyz, dtype=float) - np.asarray(second_xyz, dtype=float)
    rpy = np.asarray(first_rpy, dtype=float) - np.asarray(second_rpy, dtype=float)
    return float(max(np.max(np.abs(xyz)), np.max(np.abs(rpy))))


def _axis_delta(first: Any, second: Any) -> float:
    a = np.asarray(first, dtype=float).reshape(3)
    b = np.asarray(second, dtype=float).reshape(3)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12:
        a, na = np.array([0.0, 0.0, 1.0]), 1.0
    if nb <= 1e-12:
        b, nb = np.array([0.0, 0.0, 1.0]), 1.0
    return float(np.max(np.abs(a / na - b / nb)))


def _effective_limits(
    joint_type: str, lower: Any, upper: Any
) -> Tuple[float, float]:
    """Limits both loaders should end up with for a joint declaration."""
    fallback = (
        1000.0
        if str(joint_type) == "prismatic"
        else float(math.pi)
    )
    valid = (
        isinstance(lower, (int, float))
        and isinstance(upper, (int, float))
        and math.isfinite(float(lower))
        and math.isfinite(float(upper))
        and float(lower) < float(upper)
    )
    if str(joint_type) == "continuous" or not valid:
        return -fallback, fallback
    return float(lower), float(upper)


def _perturbation(
    base: float, lower: float, upper: float, magnitude: float
) -> float:
    """Signed joint perturbation that stays inside ``[lower, upper]``."""
    if base + magnitude <= upper:
        return magnitude
    if base - magnitude >= lower:
        return -magnitude
    span = min(upper - base, base - lower)
    if span <= 1e-9:
        return 0.0
    return math.copysign(span * 0.5, upper - base if upper - base > 0 else -1.0)


def _load_chains(
    urdf_path: str, tip_link: str = ""
) -> Tuple[Any, Any, Dict[str, Any], Any]:
    """Builds the kernel chain and Studio kinematics from the same URDF file.

    Each parser runs once: the kernel composes movable joints in declaration
    order and returns one frame per joint, so its last frame is the last
    movable joint's child link.  Unless the caller overrides the tip, that
    link is used as the Studio tip too, keeping both chains on the same frame
    even when a trailing fixed tool link exists.
    """
    from sim.scene_builder import SceneBuilder
    from sim import robot_kinematics, urdf_visual

    parsed = SceneBuilder().load_urdf(str(urdf_path))
    core = _core()
    chain = core.KinematicChain.from_parsed_urdf_json(json.dumps(parsed))
    visual = urdf_visual.parse_urdf_visual(str(urdf_path))
    resolved_tip = str(tip_link or "")
    if not resolved_tip:
        link_names = {link.name for link in visual.links}
        moving = [
            item
            for item in (parsed.get("joints") or [])
            if isinstance(item, Mapping)
            and str(item.get("type", "")) != "fixed"
        ]
        last_child = str(moving[-1].get("child", "")) if moving else ""
        if last_child and last_child in link_names:
            resolved_tip = last_child
    studio = robot_kinematics.RobotKinematics(visual, tip_link=resolved_tip)
    return chain, studio, parsed, core


def _joint_metadata(
    parsed: Mapping[str, Any],
    studio: Any,
    *,
    tolerance: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """Compares declaration-order joint metadata from both loaders."""
    raw_joints = [
        item
        for item in (parsed.get("joints") or [])
        if isinstance(item, Mapping) and str(item.get("type", "")) != "fixed"
    ]
    fixed_joints = [
        str(item.get("name", ""))
        for item in (parsed.get("joints") or [])
        if isinstance(item, Mapping) and str(item.get("type", "")) == "fixed"
    ]
    issues: List[Dict[str, Any]] = []
    names_parsed = [str(item.get("name", "")) for item in raw_joints]
    names_studio = [str(item.name) for item in studio.joints]
    if names_parsed != names_studio:
        issues.append(
            {
                "code": "joint_order_mismatch",
                "kernel": names_parsed,
                "studio": names_studio,
                "detail": "movable joint declaration order differs between loaders",
            }
        )
    rows: List[Dict[str, Any]] = []
    for index in range(max(len(raw_joints), len(studio.joints))):
        parsed_joint = raw_joints[index] if index < len(raw_joints) else None
        studio_joint = studio.joints[index] if index < len(studio.joints) else None
        if parsed_joint is None or studio_joint is None:
            rows.append(
                {
                    "index": index,
                    "name": names_parsed[index] if parsed_joint else names_studio[index],
                    "ok": False,
                }
            )
            continue
        joint_type = str(parsed_joint.get("type", ""))
        lower, upper = _effective_limits(
            joint_type,
            parsed_joint.get("limit_lower_rad"),
            parsed_joint.get("limit_upper_rad"),
        )
        problems: List[str] = []
        axis_delta = _axis_delta(parsed_joint.get("axis", [0.0, 0.0, 1.0]), studio_joint.axis)
        if axis_delta > tolerance:
            problems.append("axis")
        origin_delta = _origin_delta_mm_rpy(
            parsed_joint.get("origin_xyz_mm", [0.0, 0.0, 0.0]),
            parsed_joint.get("origin_rpy_rad", [0.0, 0.0, 0.0]),
            studio_joint.origin_mm,
            studio_joint.origin_rpy_rad,
        )
        if origin_delta > tolerance:
            problems.append("origin")
        if joint_type != str(studio_joint.joint_type):
            problems.append("type")
        limit_delta = max(
            abs(lower - float(studio_joint.lower_rad)),
            abs(upper - float(studio_joint.upper_rad)),
        )
        if limit_delta > tolerance:
            problems.append("limits")
        row = {
            "index": index,
            "name": str(parsed_joint.get("name", "")),
            "type": joint_type,
            "axis_delta": axis_delta,
            "origin_delta": origin_delta,
            "limit_delta": limit_delta,
            "ok": not problems,
        }
        if problems:
            row["problems"] = problems
            issues.append(
                {
                    "code": "joint_metadata_mismatch",
                    "joint": row["name"],
                    "problems": problems,
                }
            )
        rows.append(row)
    return rows, issues, fixed_joints


def _kernel_matrix(chain: Any, q: np.ndarray) -> np.ndarray:
    pose = chain.forward_kinematics(q)
    return np.asarray(pose.to_isometry(), dtype=float)


def detect_suspected_swaps(
    kernel_vectors: Sequence[Sequence[float]],
    studio_vectors: Sequence[Sequence[float]],
    tolerance_mm: float,
    *,
    kernel_rotations: Optional[Sequence[Sequence[float]]] = None,
    studio_rotations: Optional[Sequence[Sequence[float]]] = None,
    rotation_tolerance_rad: float = DEFAULT_ROTATION_TOLERANCE_RAD,
) -> List[List[int]]:
    """Finds pairs of witness indices that look swapped between the chains.

    A pair ``[i, j]`` is reported when the direct witness ``i`` disagrees but
    kernel witness ``i`` matches studio witness ``j`` and kernel ``j`` matches
    studio ``i``.  When rotation-witness vectors are supplied they must match
    too, so a translation-free wrist joint cannot hide a swap behind a zero
    displacement.  Empty lists mean no swap signal.
    """
    count = min(len(kernel_vectors), len(studio_vectors))
    if count < 2:
        return []
    kernel = np.asarray(kernel_vectors[:count], dtype=float)
    studio = np.asarray(studio_vectors[:count], dtype=float)
    distance = np.linalg.norm(kernel[:, None, :] - studio[None, :, :], axis=2)
    use_rotation = (
        kernel_rotations is not None and studio_rotations is not None
    )
    rotation_distance = None
    if use_rotation:
        kernel_rot = np.asarray(kernel_rotations[:count], dtype=float)
        studio_rot = np.asarray(studio_rotations[:count], dtype=float)
        rotation_distance = np.linalg.norm(
            kernel_rot[:, None, :] - studio_rot[None, :, :], axis=2
        )

    def matches(i: int, j: int) -> bool:
        if float(distance[i, j]) > float(tolerance_mm):
            return False
        if (
            rotation_distance is not None
            and float(rotation_distance[i, j]) > float(rotation_tolerance_rad)
        ):
            return False
        return True

    suspected: List[List[int]] = []
    for i in range(count):
        if matches(i, i):
            continue
        for j in range(count):
            if j == i:
                continue
            if matches(i, j) and matches(j, i):
                pair = [min(i, j), max(i, j)]
                if pair not in suspected:
                    suspected.append(pair)
    return sorted(suspected)


def audit_kinematic_consistency(
    urdf_path: str,
    *,
    perturb_rad: float = DEFAULT_PERTURB_RAD,
    combined_samples: int = DEFAULT_COMBINED_SAMPLES,
    seed: int = 42,
    position_tolerance_mm: float = DEFAULT_POSITION_TOLERANCE_MM,
    rotation_tolerance_rad: float = DEFAULT_ROTATION_TOLERANCE_RAD,
    witness_min_mm: float = DEFAULT_WITNESS_MIN_MM,
    metadata_tolerance: float = DEFAULT_METADATA_TOLERANCE,
    tip_link: str = "",
) -> Dict[str, Any]:
    """Runs the full kinematic consistency audit and returns a JSON-safe dict.

    ``passed`` is ``True`` only when the metadata matches, every single-joint
    witness is non-zero and agrees between the two chains, and the combined
    random-pose FK error stays inside the position/rotation tolerances.
    """
    report: Dict[str, Any] = {
        "urdf": str(urdf_path),
        "passed": False,
        "dof": 0,
        "joints": [],
        "fixed_joints": [],
        "zero": {},
        "witnesses": [],
        "suspected_swaps": [],
        "combined": {},
        "issues": [],
    }
    try:
        chain, studio, parsed, _core_module = _load_chains(
            str(urdf_path), str(tip_link or "")
        )
    except Exception as exc:  # fail closed with a structured report
        report["issues"].append(
            {"code": "load_failed", "detail": f"{type(exc).__name__}: {exc}"}
        )
        return report

    dof = int(chain.dof())
    report["dof"] = dof
    report["tip_link"] = studio.tip_link
    metadata_rows, metadata_issues, fixed_joints = _joint_metadata(
        parsed, studio, tolerance=metadata_tolerance
    )
    report["joints"] = metadata_rows
    report["fixed_joints"] = fixed_joints
    report["issues"].extend(metadata_issues)
    if int(studio.dof) != dof:
        report["issues"].append(
            {
                "code": "dof_mismatch",
                "kernel": dof,
                "studio": int(studio.dof),
            }
        )
        report["witness_max_delta_mm"] = 0.0
        report["witness_max_rotation_delta_rad"] = 0.0
        return report

    lower = np.asarray(studio.lower_limits, dtype=float)
    upper = np.asarray(studio.upper_limits, dtype=float)
    zero = np.zeros(dof, dtype=float)
    kernel_zero = _kernel_matrix(chain, zero)
    studio_zero = np.asarray(studio.forward_kinematics(zero), dtype=float)
    zero_position_error = float(
        np.linalg.norm(kernel_zero[:3, 3] - studio_zero[:3, 3])
    )
    zero_rotation_error = _rotation_angle(kernel_zero[:3, :3], studio_zero[:3, :3])
    report["zero"] = {
        "position_error_mm": zero_position_error,
        "rotation_error_rad": zero_rotation_error,
    }
    if (
        zero_position_error > position_tolerance_mm
        or zero_rotation_error > rotation_tolerance_rad
    ):
        report["issues"].append(
            {
                "code": "zero_pose_mismatch",
                "position_error_mm": zero_position_error,
                "rotation_error_rad": zero_rotation_error,
            }
        )

    kernel_vectors: List[np.ndarray] = []
    studio_vectors: List[np.ndarray] = []
    kernel_rotations: List[np.ndarray] = []
    studio_rotations: List[np.ndarray] = []
    witnesses: List[Dict[str, Any]] = []
    for index in range(dof):
        # Witnesses are measured from a base pose that is guaranteed to lie
        # inside the joint limits.  Most URDF joints include 0 rad, but offset
        # prismatic sliders (e.g. [10, 20] mm) must be perturbed from their
        # nearest legal value instead of from an out-of-range zero pose.
        low_i = float(lower[index])
        high_i = float(upper[index])
        base_value = min(max(0.0, low_i), high_i)
        base_q = zero.copy()
        base_q[index] = base_value
        if base_value == 0.0:
            kernel_base = kernel_zero
            studio_base = studio_zero
        else:
            kernel_base = _kernel_matrix(chain, base_q)
            studio_base = np.asarray(
                studio.forward_kinematics(base_q), dtype=float
            )
        delta = _perturbation(
            base_value,
            low_i,
            high_i,
            float(perturb_rad),
        )
        q = base_q.copy()
        q[index] += delta
        kernel_frame = _kernel_matrix(chain, q)
        studio_frame = np.asarray(studio.forward_kinematics(q), dtype=float)
        k_vec = kernel_frame[:3, 3] - kernel_base[:3, 3]
        s_vec = studio_frame[:3, 3] - studio_base[:3, 3]
        k_rot_vec = _rotation_vector(kernel_base[:3, :3], kernel_frame[:3, :3])
        s_rot_vec = _rotation_vector(studio_base[:3, :3], studio_frame[:3, :3])
        kernel_vectors.append(k_vec)
        studio_vectors.append(s_vec)
        kernel_rotations.append(k_rot_vec)
        studio_rotations.append(s_rot_vec)
        k_rot = float(np.linalg.norm(k_rot_vec))
        s_rot = float(np.linalg.norm(s_rot_vec))
        delta_mm = float(np.linalg.norm(k_vec - s_vec))
        delta_rot = float(np.linalg.norm(k_rot_vec - s_rot_vec))
        active = bool(
            float(np.linalg.norm(k_vec)) > witness_min_mm
            or float(np.linalg.norm(s_vec)) > witness_min_mm
            or k_rot > 1e-4
            or s_rot > 1e-4
        )
        name = (
            str(studio.joints[index].name)
            if index < len(studio.joints)
            else f"joint_{index}"
        )
        entry = {
            "index": index,
            "name": name,
            "base_rad": base_value,
            "kernel_mm": float(np.linalg.norm(k_vec)),
            "studio_mm": float(np.linalg.norm(s_vec)),
            "delta_mm": delta_mm,
            "kernel_rotation_rad": float(k_rot),
            "studio_rotation_rad": float(s_rot),
            "delta_rotation_rad": delta_rot,
            "active": active,
            "ok": bool(
                active
                and delta_mm <= position_tolerance_mm
                and delta_rot <= rotation_tolerance_rad
            ),
        }
        witnesses.append(entry)
        if not active:
            report["issues"].append(
                {"code": "inactive_joint", "joint": name, "index": index}
            )
        if delta_mm > position_tolerance_mm or delta_rot > rotation_tolerance_rad:
            report["issues"].append(
                {
                    "code": "witness_mismatch",
                    "joint": name,
                    "index": index,
                    "delta_mm": delta_mm,
                    "delta_rotation_rad": delta_rot,
                }
            )
    report["witnesses"] = witnesses
    report["witness_max_delta_mm"] = float(
        max((item["delta_mm"] for item in witnesses), default=0.0)
    )
    report["witness_max_rotation_delta_rad"] = float(
        max((item["delta_rotation_rad"] for item in witnesses), default=0.0)
    )
    swaps = detect_suspected_swaps(
        [vector.tolist() for vector in kernel_vectors],
        [vector.tolist() for vector in studio_vectors],
        position_tolerance_mm,
        kernel_rotations=[vector.tolist() for vector in kernel_rotations],
        studio_rotations=[vector.tolist() for vector in studio_rotations],
        rotation_tolerance_rad=rotation_tolerance_rad,
    )
    report["suspected_swaps"] = swaps
    for pair in swaps:
        report["issues"].append({"code": "suspected_joint_swap", "pair": pair})

    rng = np.random.default_rng(int(seed))
    max_position = 0.0
    max_rotation = 0.0
    samples = max(0, int(combined_samples))
    for _ in range(samples):
        q = rng.uniform(
            np.where(np.isfinite(lower), lower, -math.pi),
            np.where(np.isfinite(upper), upper, math.pi),
        )
        kernel_frame = _kernel_matrix(chain, q)
        studio_frame = np.asarray(studio.forward_kinematics(q), dtype=float)
        max_position = max(
            max_position,
            float(np.linalg.norm(kernel_frame[:3, 3] - studio_frame[:3, 3])),
        )
        max_rotation = max(
            max_rotation,
            _rotation_angle(kernel_frame[:3, :3], studio_frame[:3, :3]),
        )
    report["combined"] = {
        "samples": samples,
        "seed": int(seed),
        "max_position_error_mm": max_position,
        "max_rotation_error_rad": max_rotation,
    }
    if (
        max_position > position_tolerance_mm
        or max_rotation > rotation_tolerance_rad
    ):
        report["issues"].append(
            {
                "code": "combined_pose_mismatch",
                "max_position_error_mm": max_position,
                "max_rotation_error_rad": max_rotation,
            }
        )
    report["passed"] = not report["issues"]
    return report


def format_audit_text(report: Mapping[str, Any]) -> str:
    """Compact single-line summary for self-audit and CI logs."""
    if not report.get("passed"):
        codes = sorted({str(item.get("code", "error")) for item in report.get("issues", [])})
        return f"{report.get('urdf', '')}: FAILED ({', '.join(codes) or 'unknown'})"
    combined = report.get("combined") or {}
    return (
        f"{report.get('urdf', '')}: dof={report.get('dof')} "
        f"witness_max_delta={float(report.get('witness_max_delta_mm', 0.0)):.3e} mm "
        f"combined_max={float(combined.get('max_position_error_mm', 0.0)):.3e} mm "
        f"/ {float(combined.get('max_rotation_error_rad', 0.0)):.3e} rad"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kinematic_audit",
        description="Compare kernel and Studio URDF kinematics (JointProbe-style gate).",
    )
    parser.add_argument("--urdf", required=True, help="URDF file to audit")
    parser.add_argument("--tip-link", default="", help="override Studio tip link")
    parser.add_argument("--perturb-rad", type=float, default=DEFAULT_PERTURB_RAD)
    parser.add_argument("--combined-samples", type=int, default=DEFAULT_COMBINED_SAMPLES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true", help="emit the full JSON report")
    args = parser.parse_args(argv)
    report = audit_kinematic_consistency(
        args.urdf,
        perturb_rad=args.perturb_rad,
        combined_samples=args.combined_samples,
        seed=args.seed,
        tip_link=args.tip_link,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_audit_text(report))
        for issue in report.get("issues", []):
            print(f"  - {issue}", file=sys.stderr)
    return 0 if report.get("passed") else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
