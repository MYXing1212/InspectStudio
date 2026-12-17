# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hand-eye calibration from paired robot / target poses (NumPy only).

This fills the gap between the ``null`` ``flange_to_sensor`` / Tracker
extrinsics in ``configs/*.json`` and a deployable cell: the planner cannot be
run on a real machine until those transforms are measured.  The solver is
self-contained (NumPy + standard library, no OpenCV / ROS / C++ dependency),
so it can be executed headlessly and unit-tested like the rest of ``sim/``.

Conventions
-----------
All poses are column-vector, row-major 4x4 rigid transforms: ``T_a_b`` maps
a point expressed in frame ``b`` into frame ``a``.  Rotations use the same
``w, x, y, z`` quaternion layout as ``sim/sensor_views.py``.

* ``eye_in_hand``: ``G_i = T_base_flange`` (robot controller),
  ``C_i = T_camera_target`` (PnP result), unknown ``X = T_flange_camera``.
  For any pair ``i, j``::

      G_j^-1 G_i @ X = X @ C_j C_i^-1      (AX = XB)

  With the true ``X``, ``T_base_target_i = G_i @ X @ C_i`` is **constant**.
  That invariance is the verification metric: it is an observable
  physical quantity, unlike the algebraic ``||AX - XB||`` residue, which is
 零 whenever the two sides are merely consistent but the frame chain is wrong.
* ``eye_to_hand``: ``G_i = T_base_target`` (target pose taught with the robot),
  ``C_i = T_camera_target``, unknown ``X = T_base_camera``.  Here
  ``G_i = X @ C_i`` directly, solved by orthogonal Procrustes.

Borrowed design (not code) from the MIT-licensed
``songzaiyang7-maker/realsense-hand-eye-calibration``: solve with more than
one method, report cross-method agreement, diagnose pose diversity, detect
outliers from the verification residual, and verify with target-in-base
constancy.  The algorithms themselves are the classical Tsai-Lenz
quaternion linear solution, a SE(3) Gauss-Newton refinement, and Procrustes;
they are implemented here from the published equations, not copied.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "CalibrationError",
    "HandEyeSample",
    "CalibrationResult",
    "matrix_from_pose",
    "pose_from_matrix",
    "solve_hand_eye",
    "calibration_payload",
    "load_samples",
]


class CalibrationError(ValueError):
    """Raised when the calibration samples cannot yield a usable transform."""


# ---------------------------------------------------------------------------
# Rigid-transform helpers
# ---------------------------------------------------------------------------
def _as_matrix(value: Any, label: str) -> np.ndarray:
    try:
        matrix = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(f"{label} must be a numeric 4x4 matrix") from exc
    if matrix.shape != (4, 4):
        raise CalibrationError(f"{label} must be a 4x4 matrix, got {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise CalibrationError(f"{label} contains non-finite values")
    bottom = matrix[3]
    if not np.allclose(bottom, [0.0, 0.0, 0.0, 1.0], atol=1e-9):
        raise CalibrationError(f"{label} bottom row must be [0, 0, 0, 1]")
    rotation = matrix[:3, :3]
    gram = rotation.T @ rotation
    if not np.allclose(gram, np.eye(3), atol=1e-6):
        raise CalibrationError(f"{label} rotation is not orthonormal")
    if np.linalg.det(rotation) <= 0.0:
        raise CalibrationError(f"{label} rotation has negative determinant")
    return matrix


def _pose_vector(value: Any, size: int, label: str, name: str) -> np.ndarray:
    """Converts ``value`` to a flat float vector, raising CalibrationError.

    ``np.asarray(...).reshape(3)`` used to leak ``ValueError`` for wrong-length
    or non-numeric pose payloads, turning a malformed sample file into an
    exit-5 INTERNAL error instead of a CONFIG_INVALID envelope.
    """
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(f"{label} {name} contains non-numeric values") from exc
    if array.size != size:
        raise CalibrationError(
            f"{label} {name} must have {size} numbers, got {array.size}"
        )
    return array.reshape(size)


def matrix_from_pose(payload: Any, label: str = "pose") -> np.ndarray:
    """Builds a 4x4 matrix from a nested matrix or a ``position_mm`` /
    ``quaternion_wxyz`` mapping (the format used throughout this project).
    """
    if isinstance(payload, Mapping):
        if "matrix_4x4" in payload:
            return _as_matrix(payload["matrix_4x4"], label)
        if "matrix" in payload:
            return _as_matrix(payload["matrix"], label)
        pos = payload.get("position_mm", payload.get("translation_mm"))
        quat = payload.get("quaternion_wxyz", payload.get("rotation_quat_wxyz"))
        if (
            pos is None
            and quat is None
            and {"x", "y", "z", "qw", "qx", "qy", "qz"} <= set(payload)
        ):
            pos = [payload["x"], payload["y"], payload["z"]]
            quat = [payload["qw"], payload["qx"], payload["qy"], payload["qz"]]
        if pos is None or quat is None:
            raise CalibrationError(
                f"{label} needs matrix_4x4 or position_mm + quaternion_wxyz"
            )
        position = _pose_vector(pos, 3, label, "position_mm")
        quaternion = _pose_vector(quat, 4, label, "quaternion_wxyz")
    else:
        try:
            array = np.asarray(payload, dtype=float)
        except (TypeError, ValueError) as exc:
            raise CalibrationError(f"{label} cannot be interpreted as a pose") from exc
        if array.shape == (4, 4):
            return _as_matrix(array, label)
        if array.shape == (7,):
            position, quaternion = array[:3], array[3:]
        else:
            raise CalibrationError(f"{label} cannot be interpreted as a pose")
    if not np.all(np.isfinite(position)) or not np.all(np.isfinite(quaternion)):
        raise CalibrationError(f"{label} contains non-finite values")
    rotation = _quat_to_matrix(quaternion)
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = position
    return matrix


def pose_from_matrix(matrix: np.ndarray) -> Dict[str, Any]:
    """Returns the project's pose mapping for a rigid transform."""
    rigid = _as_matrix(matrix, "matrix")
    quaternion = _matrix_to_quat(rigid[:3, :3])
    return {
        "position_mm": [float(v) for v in rigid[:3, 3]],
        "quaternion_wxyz": [float(v) for v in quaternion],
    }


def _quat_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=float).reshape(4)
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-12:
        raise CalibrationError("quaternion has zero or non-finite norm")
    w, x, y, z = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _matrix_to_quat(rotation: np.ndarray) -> np.ndarray:
    """Shepperd's method; returns wxyz with w >= 0 for a stable sign."""
    m = np.asarray(rotation, dtype=float)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=float)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0.0 else -q


def _rotvec(rotation: np.ndarray) -> np.ndarray:
    """SO(3) logarithm; the returned vector has norm |angle| <= pi.

    Goes through the quaternion rather than the usual ``axis / (2 sin a)``
    formula: the latter divides by zero at 180 degrees, which is exactly the
    pose diversity hand-eye data tends to contain.
    """
    q = _matrix_to_quat(rotation)
    w = max(-1.0, min(1.0, float(q[0])))
    angle = 2.0 * math.acos(w)
    sin_half = math.sqrt(max(0.0, 1.0 - w * w))
    if sin_half < 1e-9:
        return q[1:] * 2.0
    return q[1:] * (angle / sin_half)


def _exp_rotvec(vector: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(vector))
    if theta < 1e-12:
        skew = np.array(
            [
                [0.0, -vector[2], vector[1]],
                [vector[2], 0.0, -vector[0]],
                [-vector[1], vector[0], 0.0],
            ]
        )
        return np.eye(3) + skew
    axis = np.asarray(vector, dtype=float) / theta
    skew = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return (
        np.eye(3)
        + math.sin(theta) * skew
        + (1.0 - math.cos(theta)) * (skew @ skew)
    )


def _exp_se3(twist: np.ndarray) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = _exp_rotvec(np.asarray(twist, dtype=float)[3:6])
    result[:3, 3] = np.asarray(twist, dtype=float)[:3]
    return result


def _relative_pairs(samples: Sequence["HandEyeSample"]) -> Tuple[np.ndarray, np.ndarray]:
    """Returns A_i = G_0^-1 G_i and B_i = C_0 C_i^-1 against sample 0.

    Derivation: with ``G_i X C_i`` constant, ``G_0^-1 G_i X = X C_0 C_i^-1``.
    """
    a_mats: List[np.ndarray] = []
    b_mats: List[np.ndarray] = []
    g0 = np.linalg.inv(samples[0].robot_pose)
    c0 = samples[0].target_pose
    for sample in samples[1:]:
        a_mats.append(g0 @ sample.robot_pose)
        b_mats.append(c0 @ np.linalg.inv(sample.target_pose))
    return np.stack(a_mats), np.stack(b_mats)


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------
def _solve_tsai_lenz(a_mats: np.ndarray, b_mats: np.ndarray) -> np.ndarray:
    """Classical two-stage solution of ``AX = XB``.

    Stage 1 solves for the rotation.  Similar rotations share their angle,
    and their axes obey ``R_X a_B = a_A``; stacking those equations turns the
    rotation into a Wahba/Procrustes problem with a closed-form SVD answer.
    The equivalent quaternion form ``L(q_A) q_X = R(q_B) q_X`` produces an
    antisymmetric 4x4 matrix whose nullspace is *two*-dimensional (q_X and an
    orthogonal rotation axis), so taking its smallest singular vector gives
    a wrong answer.  The axis form is used for that reason.

    Stage 2 solves ``(R_A - I) t_X = R_X t_B - t_A`` by least squares.
    """
    axes_a: List[np.ndarray] = []
    axes_b: List[np.ndarray] = []
    for a_mat, b_mat in zip(a_mats, b_mats):
        va, vb = _rotvec(a_mat[:3, :3]), _rotvec(b_mat[:3, :3])
        na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
        if na > 1e-7 and nb > 1e-7:
            axes_a.append(va / na)
            axes_b.append(vb / nb)
    if len(axes_a) < 2:
        raise CalibrationError("relative rotations are too small to determine R_X")
    covariance = np.stack(axes_b, axis=1) @ np.stack(axes_a, axis=1).T
    u, _, vt = np.linalg.svd(covariance)
    correction = np.diag([1.0, 1.0, 1.0 if np.linalg.det(vt.T @ u.T) > 0.0 else -1.0])
    rx = vt.T @ correction @ u.T

    lhs: List[np.ndarray] = []
    rhs: List[np.ndarray] = []
    for a_mat, b_mat in zip(a_mats, b_mats):
        ra = a_mat[:3, :3]
        lhs.append(ra - np.eye(3))
        rhs.append(rx @ b_mat[:3, 3] - a_mat[:3, 3])
    tx = np.linalg.lstsq(np.concatenate(lhs), np.concatenate(rhs), rcond=None)[0]

    result = np.eye(4)
    result[:3, :3] = rx
    result[:3, 3] = tx
    return result


def _residuals(x_mat: np.ndarray, a_mats: np.ndarray, b_mats: np.ndarray) -> np.ndarray:
    """6 values per pair: SO(3) log residual plus translation mismatch."""
    rx = x_mat[:3, :3]
    tx = x_mat[:3, 3]
    rx_t = rx.T
    out: List[np.ndarray] = []
    for a_mat, b_mat in zip(a_mats, b_mats):
        ra, ta = a_mat[:3, :3], a_mat[:3, 3]
        rb, tb = b_mat[:3, :3], b_mat[:3, 3]
        rotation_error = _rotvec(ra @ rx @ rb.T @ rx_t)
        translation_error = ra @ tx + ta - rx @ tb - tx
        out.append(np.concatenate([translation_error, rotation_error]))
    return np.concatenate(out)


def _solve_refined(
    a_mats: np.ndarray, b_mats: np.ndarray, seed: np.ndarray, iterations: int = 24
) -> np.ndarray:
    """Damped Gauss-Newton refinement on the SE(3) manifold.

    Parameters are a left-multiplied twist; the numerical Jacobian keeps the
    implementation short and robust for the small problem sizes involved
    (typically 9-20 samples).
    """
    current = seed.copy()
    step = 1e-6
    for _ in range(max(1, int(iterations))):
        residual = _residuals(current, a_mats, b_mats)
        cost = float(residual @ residual)
        if not math.isfinite(cost) or cost < 1e-16:
            break
        jacobian = np.empty((residual.size, 6), dtype=float)
        for k in range(6):
            direction = np.zeros(6)
            direction[k] = step
            plus = _residuals(_exp_se3(direction) @ current, a_mats, b_mats)
            minus = _residuals(_exp_se3(-direction) @ current, a_mats, b_mats)
            jacobian[:, k] = (plus - minus) / (2.0 * step)
        normal = jacobian.T @ jacobian
        damping = 1e-8 + 1e-6 * np.trace(normal) / 6.0
        try:
            update = np.linalg.solve(
                normal + damping * np.eye(6), -jacobian.T @ residual
            )
        except np.linalg.LinAlgError:  # pragma: no cover - pathological input
            break
        norm = float(np.linalg.norm(update))
        if norm > 0.5:  # trust-region clamp, in mm / rad
            update *= 0.5 / norm
        candidate = _exp_se3(update) @ current
        if float(np.sum(_residuals(candidate, a_mats, b_mats) ** 2)) <= cost:
            current = candidate
    return current


def _solve_procrustes(samples: Sequence["HandEyeSample"]) -> np.ndarray:
    """Eye-to-hand: ``G_i = X @ C_i``, solved by orthogonal Procrustes."""
    target_in_base = np.stack([s.robot_pose[:3, 3] for s in samples])
    target_in_camera = np.stack([s.target_pose[:3, 3] for s in samples])
    p_bar = target_in_camera.mean(axis=0)
    q_bar = target_in_base.mean(axis=0)
    covariance = (target_in_camera - p_bar).T @ (target_in_base - q_bar)
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0.0:
        vt[-1] *= -1.0
        rotation = vt.T @ u.T
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = q_bar - rotation @ p_bar
    return result


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HandEyeSample:
    """One synchronised pair of robot and target poses."""

    robot_pose: np.ndarray
    target_pose: np.ndarray
    index: int = 0

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any], index: int = 0) -> "HandEyeSample":
        if not isinstance(payload, Mapping):
            raise CalibrationError(f"sample {index} must be a JSON object")
        robot = payload.get("robot_pose", payload.get("gripper_pose"))
        target = payload.get("target_pose_in_camera", payload.get("target_pose"))
        if robot is None or target is None:
            raise CalibrationError(
                f"sample {index} needs robot_pose and target_pose_in_camera"
            )
        return cls(matrix_from_pose(robot, f"sample {index} robot_pose"),
                   matrix_from_pose(target, f"sample {index} target_pose"),
                   index)


@dataclass
class CalibrationResult:
    """Solution plus the evidence needed to decide whether to trust it."""

    convention: str
    method: str
    transform: np.ndarray
    methods: Dict[str, Dict[str, float]] = field(default_factory=dict)
    verification_errors_mm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    rotation_error_deg: float = 0.0
    outliers: List[int] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def _pose_diversity(samples: Sequence[HandEyeSample]) -> Dict[str, Any]:
    rotations: List[np.ndarray] = []
    for sample in samples[1:]:
        relative = np.linalg.inv(samples[0].robot_pose) @ sample.robot_pose
        rotations.append(_rotvec(relative[:3, :3]))
    vectors = np.stack(rotations) if rotations else np.zeros((0, 3))
    angles = np.degrees(np.linalg.norm(vectors, axis=1)) if len(vectors) else np.zeros(0)
    positions = np.stack([s.robot_pose[:3, 3] for s in samples])
    scatter = (positions - positions.mean(axis=0)).T @ (positions - positions.mean(axis=0))
    eigen = np.linalg.eigvalsh(scatter)
    span = float(np.max(np.ptp(positions, axis=0))) if len(positions) else 0.0
    return {
        "rotation_range_deg": [float(angles.min()), float(angles.max())] if len(angles) else [0.0, 0.0],
        "position_span_mm": span,
        "position_rank": int(np.sum(eigen > max(1e-9, 1e-6 * float(eigen.max())))) if len(eigen) else 0,
        "condition_number": float(math.sqrt(eigen.max() / max(eigen.min(), 1e-12))) if len(eigen) else float("inf"),
    }


def _verification(
    samples: Sequence[HandEyeSample], x_mat: np.ndarray, convention: str
) -> Tuple[np.ndarray, float]:
    """Deviation of the target-in-base transform from its robust centre."""
    estimates: List[np.ndarray] = []
    for sample in samples:
        if convention == "eye_in_hand":
            estimates.append(sample.robot_pose @ x_mat @ sample.target_pose)
        else:
            estimates.append(x_mat @ sample.target_pose)
    positions = np.stack([e[:3, 3] for e in estimates])
    centre = np.median(positions, axis=0)
    errors = np.linalg.norm(positions - centre, axis=1)
    # Rotation consistency, expressed as an equivalent arc length at 100 mm.
    base = estimates[0][:3, :3]
    rotation_errors = [
        math.degrees(float(np.linalg.norm(_rotvec(est[:3, :3] @ base.T))))
        for est in estimates
    ]
    return errors, float(max(rotation_errors))


def solve_hand_eye(
    samples: Sequence[HandEyeSample],
    convention: str = "eye_in_hand",
    exclude: Sequence[int] = (),
    auto_outliers: bool = True,
) -> CalibrationResult:
    """Solves ``AX = XB`` (or Procrustes for eye-to-hand) and verifies it.

    ``auto_outliers`` removes samples whose target-in-base position differs
    from the median by more than ``3 * 1.4826 * MAD`` and resolves once.
    """
    if convention not in ("eye_in_hand", "eye_to_hand"):
        raise CalibrationError(f"unknown convention {convention!r}")
    if len(samples) < 3:
        raise CalibrationError("hand-eye calibration needs at least 3 pose pairs")
    excluded = {int(v) for v in exclude}
    active = [s for s in samples if s.index not in excluded]
    if len(active) < 3:
        raise CalibrationError("too many excluded samples: at least 3 pairs remain")

    diversity = _pose_diversity(active)
    warnings: List[str] = []
    low, high = diversity["rotation_range_deg"]
    if high < 20.0:
        warnings.append(
            f"机器人相对旋转仅 {high:.1f}°（建议 ≥20°），旋转解可能病态"
        )
    if diversity["position_rank"] < 2:
        warnings.append("机器人平移样本近似共线，建议改变末端位置后重采")

    methods: Dict[str, Dict[str, float]] = {}
    if convention == "eye_to_hand":
        candidates = {"procrustes": _solve_procrustes(active)}
    else:
        a_mats, b_mats = _relative_pairs(active)
        linear = _solve_tsai_lenz(a_mats, b_mats)
        candidates = {
            "tsai_lenz": linear,
            "se3_refined": _solve_refined(a_mats, b_mats, linear),
        }
    for name, transform in candidates.items():
        errors, rotation_deg = _verification(active, transform, convention)
        methods[name] = {
            "median_error_mm": float(np.median(errors)),
            "max_error_mm": float(np.max(errors)),
            "rotation_spread_deg": rotation_deg,
        }
    best_name = min(methods, key=lambda n: methods[n]["median_error_mm"])
    best = candidates[best_name]

    outliers: List[int] = []
    if auto_outliers and len(active) > 4:
        errors, _ = _verification(active, best, convention)
        median = float(np.median(errors))
        mad = float(np.median(np.abs(errors - median)))
        threshold = max(0.05, median + 3.0 * 1.4826 * mad)
        outliers = [s.index for s, e in zip(active, errors) if e > threshold]
        if outliers and len(active) - len(outliers) >= 3:
            kept = [s for s in active if s.index not in set(outliers)]
            if convention == "eye_to_hand":
                refined = _solve_procrustes(kept)
            else:
                a_kept, b_kept = _relative_pairs(kept)
                seed = _solve_tsai_lenz(a_kept, b_kept)
                refined = _solve_refined(a_kept, b_kept, seed)
            refined_errors, refined_rotation = _verification(kept, refined, convention)
            if np.median(refined_errors) <= np.median(errors):
                best = refined
                best_name = best_name + "+outlier-filtered"
                methods[best_name] = {
                    "median_error_mm": float(np.median(refined_errors)),
                    "max_error_mm": float(np.max(refined_errors)),
                    "rotation_spread_deg": refined_rotation,
                }
            else:
                outliers = []
        else:
            outliers = []

    errors, rotation_deg = _verification(active, best, convention)
    if np.median(errors) > 1.0:
        warnings.append(
            f"靶标在基座系的一致性中位偏差 {np.median(errors):.2f} mm，"
            "请检查位姿同步时间戳与样本质量"
        )
    return CalibrationResult(
        convention=convention,
        method=best_name,
        transform=best,
        methods=methods,
        verification_errors_mm=errors,
        rotation_error_deg=rotation_deg,
        outliers=outliers,
        diagnostics=diversity,
        warnings=warnings,
    )


def calibration_payload(result: CalibrationResult) -> Dict[str, Any]:
    """JSON envelope for the ``calibrate`` subcommand and for config backfill."""
    pose = pose_from_matrix(result.transform)
    patch: Dict[str, Any]
    if result.convention == "eye_in_hand":
        patch = {
            "robot.json": {
                "flange_to_sensor": {
                    "translation_mm": {
                        axis: value
                        for axis, value in zip("xyz", pose["position_mm"])
                    },
                    "rotation_quat": {
                        "qx": pose["quaternion_wxyz"][1],
                        "qy": pose["quaternion_wxyz"][2],
                        "qz": pose["quaternion_wxyz"][3],
                        "qw": pose["quaternion_wxyz"][0],
                    },
                    "calibration_source": "hand_eye_calibration",
                }
            }
        }
    else:
        patch = {
            "cell.json": {
                "tracker": {"extrinsics": pose, "calibration_source": "hand_eye_calibration"}
            }
        }
    return {
        "status": "ok",
        "convention": result.convention,
        "method": result.method,
        "transform": {"matrix_4x4": result.transform.tolist(), **pose},
        "quality": {
            "median_target_in_base_error_mm": float(np.median(result.verification_errors_mm)),
            "max_target_in_base_error_mm": float(np.max(result.verification_errors_mm)),
            "rotation_spread_deg": result.rotation_error_deg,
            "diagnostics": result.diagnostics,
            "methods": result.methods,
            "outliers": result.outliers,
            "warnings": result.warnings,
        },
        "config_patch": patch,
    }


def load_samples(path: Any) -> List[HandEyeSample]:
    """Loads ``{"convention": ..., "samples": [...]}`` using utf-8-sig."""
    text = Path(path).read_text(encoding="utf-8-sig")
    document = json.loads(text) if isinstance(text, str) else None
    if not isinstance(document, Mapping):
        raise CalibrationError("sample file must contain a JSON object")
    payload = document.get("samples")
    if not isinstance(payload, list):
        raise CalibrationError("sample file must contain a 'samples' array")
    return [HandEyeSample.from_payload(item, i) for i, item in enumerate(payload)]

