"""Industrial-style robot kinematics for the Studio simulator.

This module follows the **standard URDF / KDL convention**::

    child_frame = parent_frame @ joint_origin @ rotation(axis, q)

The planning kernel intentionally uses a different order (``rotation @ origin``)
for its own frozen trajectory contract.  Mixing the two makes visual links tear
apart at non-zero joint angles, so the Studio uses this module for interactive
teaching, TCP readouts and IK, and never feeds its result back into planning.

Scope: revolute / continuous / prismatic / fixed joints, joint limits, forward
kinematics, damped-least-squares inverse kinematics with random restarts, and
joint-space interpolation.  Pure Python + NumPy, no external dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "JointState",
    "IkResult",
    "RobotKinematics",
    "rotation_axis_angle",
    "rotation_error",
]


def rotation_axis_angle(axis: Sequence[float], angle: float) -> np.ndarray:
    """Rodrigues rotation matrix about a (not necessarily normalised) axis."""
    vector = np.asarray(axis, dtype=float).reshape(3)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        return np.eye(4)
    k = vector / norm
    kx, ky, kz = k
    skew = np.array(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=float
    )
    rotation = (
        np.eye(3)
        + math.sin(angle) * skew
        + (1.0 - math.cos(angle)) * (skew @ skew)
    )
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    return matrix


def rotation_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Axis-angle vector ``e`` with ``R_current @ exp(e) ≈ R_target``."""
    relative = current.T @ target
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
            return np.zeros(3)
        # Exactly π: recover the axis from the diagonal of R + I.
        diagonal = np.diag(relative) + 1.0
        index = int(np.argmax(diagonal))
        vector = np.zeros(3)
        vector[index] = math.sqrt(max(0.0, diagonal[index]))
        if vector[0] < 0.0:
            vector = -vector
        return vector * math.pi
    angle = math.atan2(sine, cosine)
    return skew * (angle / sine)


@dataclass(frozen=True)
class JointState:
    """One movable joint of the teaching model."""

    name: str
    index: int
    parent: str
    child: str
    joint_type: str
    axis: Tuple[float, float, float]
    lower_rad: float
    upper_rad: float
    origin_mm: Tuple[float, float, float]
    origin_rpy_rad: Tuple[float, float, float]


@dataclass(frozen=True)
class IkResult:
    """Outcome of one numerical inverse-kinematics solve."""

    success: bool
    q: Tuple[float, ...]
    position_error_mm: float
    rotation_error_rad: float
    iterations: int
    restarts: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "q": list(self.q),
            "position_error_mm": self.position_error_mm,
            "rotation_error_rad": self.rotation_error_rad,
            "iterations": self.iterations,
            "restarts": self.restarts,
        }


class RobotKinematics:
    """Kinematic tree built from a :class:`~sim.urdf_visual.UrdfRobotVisual`.

    Args:
        robot: Parsed URDF with links and joints (visual primitives unused).
        tip_link: Link whose frame is reported as the TCP.  Defaults to the
            last link in the URDF, which is ``tool0`` for the demo arm.
    """

    def __init__(self, robot: Any, tip_link: str = "") -> None:
        self.robot = robot
        link_names = [link.name for link in robot.links]
        if not link_names:
            raise ValueError("URDF has no links")
        self.link_names: List[str] = list(link_names)
        self._link_index: Dict[str, int] = {
            name: index for index, name in enumerate(link_names)
        }

        children: Dict[str, List[Any]] = {name: [] for name in link_names}
        has_parent: set[str] = set()
        for joint in robot.joints:
            parent = getattr(joint, "parent", "")
            child = getattr(joint, "child", "")
            if parent in children and child in self._link_index:
                children[parent].append(joint)
                has_parent.add(child)
        roots = [name for name in link_names if name not in has_parent]
        if not roots:
            raise ValueError("URDF kinematic tree has no root link")

        ordered: List[Tuple[Any, str]] = []  # (joint, parent link name)
        visited: set[str] = set()

        def walk(name: str) -> None:
            if name in visited:
                return
            visited.add(name)
            for joint in children.get(name, []):
                ordered.append((joint, name))
                walk(joint.child)

        for root in roots:
            walk(root)
        # Links unreachable from declared roots (malformed URDF) are appended
        # so every visual still gets a deterministic frame.
        for name in link_names:
            if name not in visited:
                walk(name)

        joints: List[JointState] = []
        self._all_joints: List[Tuple[JointState, np.ndarray, str]] = []
        for joint, parent_name in ordered:
            joint_type = str(getattr(joint, "joint_type", "fixed"))
            axis = np.asarray(getattr(joint, "axis", [0.0, 0.0, 1.0]), dtype=float).reshape(3)
            norm = float(np.linalg.norm(axis))
            axis = list(axis / norm) if norm > 1e-12 else [0.0, 0.0, 1.0]
            lower, upper = self._limits(joint, joint_type)
            xyz = [float(value) for value in getattr(joint, "origin_xyz_mm", [0.0] * 3)]
            rpy = [float(value) for value in getattr(joint, "origin_rpy_rad", [0.0] * 3)]
            state = JointState(
                name=str(getattr(joint, "name", f"joint_{len(joints) + 1}")),
                index=len(joints),
                parent=parent_name,
                child=str(getattr(joint, "child", "")),
                joint_type=joint_type,
                axis=tuple(axis),
                lower_rad=lower,
                upper_rad=upper,
                origin_mm=tuple(xyz),
                origin_rpy_rad=tuple(rpy),
            )
            origin = self._origin_matrix(xyz, rpy)
            self._all_joints.append((state, origin, parent_name))
            if joint_type != "fixed":
                joints.append(state)

        self.joints: List[JointState] = joints
        self.dof = len(joints)
        if self.dof == 0:
            raise ValueError("URDF has no movable joints")
        self.tip_link = tip_link or link_names[-1]
        if self.tip_link not in self._link_index:
            raise ValueError(f"unknown tip link {tip_link!r}")

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _limits(joint: Any, joint_type: str) -> Tuple[float, float]:
        lower = getattr(joint, "lower", None)
        upper = getattr(joint, "upper", None)
        if joint_type == "continuous" or lower is None or upper is None:
            return -math.pi, math.pi
        lower, upper = float(lower), float(upper)
        return (lower, upper) if lower < upper else (-math.pi, math.pi)

    @staticmethod
    def _origin_matrix(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
        roll, pitch, yaw = [float(value) for value in rpy]
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        matrix = np.eye(4)
        matrix[:3, :3] = np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ],
            dtype=float,
        )
        matrix[:3, 3] = [float(value) for value in xyz]
        return matrix

    # ------------------------------------------------------------------
    # Joint-space helpers
    # ------------------------------------------------------------------
    @property
    def lower_limits(self) -> np.ndarray:
        return np.array([joint.lower_rad for joint in self.joints], dtype=float)

    @property
    def upper_limits(self) -> np.ndarray:
        return np.array([joint.upper_rad for joint in self.joints], dtype=float)

    @property
    def joint_names(self) -> List[str]:
        return [joint.name for joint in self.joints]

    def home(self) -> np.ndarray:
        """Mid-range, collision-neutral configuration."""
        return (self.lower_limits + self.upper_limits) * 0.5

    def zero(self) -> np.ndarray:
        return np.zeros(self.dof, dtype=float)

    def clamp(self, q: Sequence[float]) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=float).reshape(self.dof), self.lower_limits, self.upper_limits)

    def within_limits(self, q: Sequence[float]) -> bool:
        values = np.asarray(q, dtype=float).reshape(-1)
        if values.size != self.dof or not np.all(np.isfinite(values)):
            return False
        return bool(np.all(values >= self.lower_limits - 1e-9) and np.all(values <= self.upper_limits + 1e-9))

    def random_configuration(self, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        generator = rng or np.random.default_rng()
        return generator.uniform(self.lower_limits, self.upper_limits, size=self.dof)

    @staticmethod
    def interpolate(q0: Sequence[float], q1: Sequence[float], ratio: float) -> np.ndarray:
        start = np.asarray(q0, dtype=float)
        end = np.asarray(q1, dtype=float)
        t = max(0.0, min(1.0, float(ratio)))
        return start + t * (end - start)

    # ------------------------------------------------------------------
    # Forward kinematics
    # ------------------------------------------------------------------
    def link_frames(self, q: Sequence[float]) -> List[np.ndarray]:
        """Returns one 4x4 frame per URDF link, in ``self.link_names`` order.

        A child frame is ``parent @ origin @ R(axis, q)``: the joint origin is
        fixed in the parent frame, so a revolute joint rotates the child link
        *about its own origin* without moving that origin.  This is the property
        that keeps rendered links physically connected.
        """
        values = np.asarray(q, dtype=float).reshape(-1)
        if values.size != self.dof:
            raise ValueError(f"expected {self.dof} joint values, got {values.size}")
        frames = [np.eye(4) for _ in self.link_names]
        by_name: Dict[str, np.ndarray] = dict(zip(self.link_names, frames))
        for state, origin, parent_name in self._all_joints:
            frame = by_name[parent_name] @ origin
            if state.joint_type == "revolute" or state.joint_type == "continuous":
                frame = frame @ rotation_axis_angle(state.axis, float(values[state.index]))
            elif state.joint_type == "prismatic":
                translation = np.eye(4)
                translation[:3, 3] = np.asarray(state.axis) * float(values[state.index])
                frame = frame @ translation
            by_name[state.child] = frame
        return [by_name[name] for name in self.link_names]

    def forward_kinematics(self, q: Sequence[float]) -> np.ndarray:
        """TCP frame (4x4) for a joint configuration."""
        return self.link_frames(q)[self._link_index[self.tip_link]]

    def tcp_pose(self, q: Sequence[float]) -> Dict[str, List[float]]:
        """JSON-friendly TCP pose: millimetres + roll/pitch/yaw in degrees."""
        frame = self.forward_kinematics(q)
        rotation = frame[:3, :3]
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        pitch = math.atan2(-rotation[2, 0], math.hypot(rotation[2, 1], rotation[2, 2]))
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        return {
            "position_mm": [float(value) for value in frame[:3, 3]],
            "rpy_deg": [math.degrees(value) for value in (roll, pitch, yaw)],
        }

    # ------------------------------------------------------------------
    # Inverse kinematics
    # ------------------------------------------------------------------
    def inverse_kinematics(
        self,
        target_position_mm: Sequence[float],
        target_rpy_rad: Sequence[float] = (0.0, 0.0, 0.0),
        seed: Optional[Sequence[float]] = None,
        *,
        position_tolerance_mm: float = 0.5,
        rotation_tolerance_rad: float = 0.02,
        damping: float = 0.05,
        max_step_rad: float = 0.25,
        max_iterations: int = 120,
        restarts: int = 4,
        rng: Optional[np.random.Generator] = None,
    ) -> IkResult:
        """Damped least-squares IK with joint limits and random restarts.

        The pose target is TCP position (mm) and roll/pitch/yaw (rad).  A
        solution must satisfy both tolerances *and* all joint limits; otherwise
        the best (lowest-error) limited configuration is returned with
        ``success=False``.
        """
        generator = rng or np.random.default_rng(42)
        target_xyz = np.asarray(target_position_mm, dtype=float).reshape(3)
        roll, pitch, yaw = [float(value) for value in target_rpy_rad]
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        target_rotation = np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ],
            dtype=float,
        )

        seeds: List[np.ndarray] = []
        if seed is not None:
            seeds.append(self.clamp(seed))
        seeds.append(self.home())
        seeds.append(self.zero())
        for _ in range(max(0, restarts)):
            seeds.append(self.random_configuration(generator))

        best_q = seeds[0]
        best_error = float("inf")
        best_iterations = 0
        used_restarts = 0
        identity6 = np.eye(6)

        for restart_index, start in enumerate(seeds):
            used_restarts = restart_index
            q = self.clamp(start)
            for iteration in range(1, max_iterations + 1):
                frame = self.forward_kinematics(q)
                position = frame[:3, 3]
                rotation = frame[:3, :3]
                linear_error = target_xyz - position
                angular_error = rotation_error(rotation, target_rotation)
                error_vector = np.concatenate((linear_error, angular_error))
                position_error = float(np.linalg.norm(linear_error))
                rotation_error_norm = float(np.linalg.norm(angular_error))
                score = position_error + 200.0 * rotation_error_norm
                if score < best_error:
                    best_error = score
                    best_q = q.copy()
                    best_iterations = iteration
                if (
                    position_error <= position_tolerance_mm
                    and rotation_error_norm <= rotation_tolerance_rad
                ):
                    return IkResult(
                        True, tuple(float(value) for value in q),
                        position_error, rotation_error_norm, iteration, restart_index,
                    )

                # Numerical Jacobian: d(position, rotation-error)/dq.
                epsilon = 1e-4
                jacobian = np.zeros((6, self.dof), dtype=float)
                for index in range(self.dof):
                    perturbed = q.copy()
                    step = epsilon
                    if q[index] + step > self.upper_limits[index]:
                        step = -epsilon
                    perturbed[index] += step
                    other = self.forward_kinematics(perturbed)
                    other_error = np.concatenate(
                        (
                            target_xyz - other[:3, 3],
                            rotation_error(other[:3, :3], target_rotation),
                        )
                    )
                    jacobian[:, index] = (other_error - error_vector) / step

                damping_sq = damping * damping
                try:
                    # Jacobian is d(error)/dq = -d(x)/dq, so descend along -J^+e.
                    step = -jacobian.T @ np.linalg.solve(
                        jacobian @ jacobian.T + damping_sq * identity6, error_vector
                    )
                except np.linalg.LinAlgError:
                    break
                norm = float(np.linalg.norm(step))
                if norm < 1e-10 or not np.isfinite(norm):
                    break
                if norm > max_step_rad:
                    step = step * (max_step_rad / norm)
                q = self.clamp(q + step)
                if np.allclose(q, self.clamp(q - step), atol=1e-9):
                    break  # pinned against every limit

        frame = self.forward_kinematics(best_q)
        position_error = float(np.linalg.norm(target_xyz - frame[:3, 3]))
        rotation_error_norm = float(
            np.linalg.norm(rotation_error(frame[:3, :3], target_rotation))
        )
        success = (
            position_error <= position_tolerance_mm
            and rotation_error_norm <= rotation_tolerance_rad
        )
        return IkResult(
            success, tuple(float(value) for value in best_q),
            position_error, rotation_error_norm, best_iterations, used_restarts,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Pure-data description for reports and tests."""
        return {
            "name": getattr(self.robot, "name", "robot"),
            "links": list(self.link_names),
            "tip_link": self.tip_link,
            "joints": [
                {
                    "name": joint.name,
                    "parent": joint.parent,
                    "child": joint.child,
                    "type": joint.joint_type,
                    "axis": list(joint.axis),
                    "lower_rad": joint.lower_rad,
                    "upper_rad": joint.upper_rad,
                }
                for joint in self.joints
            ],
        }
