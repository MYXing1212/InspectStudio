# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Arm-feasible view space for robotic structured-light scanning.

Wraps a URDF 6-axis serial arm (:class:`sim.robot_kinematics.RobotKinematics`)
and exposes the quantities needed for *view planning on the arm-feasible
manifold*:

* ``sensor_state(q)`` -> sensor origin ``x`` (mm), optical unit axis ``a`` and
  analytic Jacobians ``J_x = dx/dq`` (3x6, mm/rad), ``J_a = da/dq`` (3x6).
  The sensor sits at ``tool_offset_mm`` in the flange frame and looks along
  flange ``+Z`` (AUBO i10 wrist3_Link convention, matching the Studio tool
  convention of a 120 mm flange->sensor offset).
* ``ik(x, a, seed, ...)`` -> 5-DOF damped-least-squares IK (position + optical
  axis; roll about the optical axis is free, which is physically irrelevant for
  fringe projection up to pattern orientation).  Deterministic multi-seed
  schedule; respects joint limits.
* ``clearance_mm(q)`` / ``feasible(q)`` -> joint-limit, collision (link sample
  points vs. CAD mesh closest-point distance and table plane) and singularity
  (smallest singular value of the scaled geometric Jacobian) checks.

Joint limits: the AUBO URDF declares continuous revolute limits (+-2pi); for
planning we impose a finite operating limit ``limit_rad`` (default pi = 180 deg)
and document it explicitly.

Pure NumPy + Open3D distance queries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["ArmModel"]


class ArmModel:
    """6-axis arm with a rigidly mounted scanner."""

    def __init__(
        self,
        urdf_path: str,
        *,
        tip_link: str = "wrist3_Link",
        tool_offset_mm: Sequence[float] = (0.0, 0.0, 120.0),
        limit_rad: float = math.pi,
        min_clearance_mm: float = 45.0,
        min_table_clearance_mm: float = 15.0,
        min_pos_sigma_mm: float = 50.0,
        table_z_mm: float = 0.0,
    ) -> None:
        from sim import robot_kinematics, urdf_visual

        robot = urdf_visual.parse_urdf_visual(str(urdf_path))
        self.robot = robot
        self.kin = robot_kinematics.RobotKinematics(robot, tip_link=tip_link)
        self.dof = int(self.kin.dof)
        if self.dof != 6:
            raise ValueError(f"expected a 6-axis arm, got dof={self.dof}")
        self.tip_link = str(tip_link)
        self.offset = np.asarray(tool_offset_mm, dtype=float).reshape(3)
        self.lo = np.full(self.dof, -float(limit_rad), dtype=float)
        self.hi = np.full(self.dof, float(limit_rad), dtype=float)
        self.min_clearance_mm = float(min_clearance_mm)
        self.min_table_clearance_mm = float(min_table_clearance_mm)
        self.min_pos_sigma_mm = float(min_pos_sigma_mm)
        self.table_z_mm = float(table_z_mm)
        self._steps = self.kin._frame_steps
        self._n_links = len(self.kin.link_names)
        self._link_idx = {n: i for i, n in enumerate(self.kin.link_names)}
        self._tip_idx = self._link_idx.get(self.tip_link, self._n_links - 1)
        # Pre-compiled chain steps for fast 3x3 forward kinematics (bit-equivalent
        # formula to link_frames: frame = parent @ origin @ R(axis, q)).
        self._fast_steps: List[Tuple] = []
        for st, origin, parent_name, kind, data in self._steps:
            if st.index < 0 or parent_name not in self._link_idx:
                continue
            pi = self._link_idx[parent_name]
            ci = self._link_idx[st.child] if st.child in self._link_idx else -1
            t_o = np.asarray(origin[:3, 3], dtype=float).reshape(3)
            r_o = np.asarray(origin[:3, :3], dtype=float)
            if kind == 0 and data is not None:
                skew, skew_sq = data
                axis_local = np.asarray(st.axis, dtype=float)
                axis_local = axis_local / max(float(np.linalg.norm(axis_local)), 1e-12)
                self._fast_steps.append((pi, ci, t_o, r_o, 0, int(st.index), skew, skew_sq, axis_local))
            else:
                self._fast_steps.append((pi, ci, t_o, r_o, int(kind), -1, np.zeros((3, 3)), np.zeros((3, 3)), np.zeros(3)))
        self._scene = None           # Open3D RaycastingScene of workpiece
        self._cache: Dict[Tuple, Dict[str, Any]] = {}
        self._ik_cache: Dict[Tuple, Tuple[np.ndarray, bool, float, float]] = {}

    # -- workpiece collision setup ---------------------------------------
    def attach_workpiece(self, vertices_mm: np.ndarray, triangles: np.ndarray, *, table_z_mm: Optional[float] = None) -> None:
        import open3d as o3d

        v = np.asarray(vertices_mm, dtype=np.float32).reshape(-1, 3)
        t = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
        mesh = o3d.t.geometry.TriangleMesh(o3d.core.Tensor(v), o3d.core.Tensor(t))
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(mesh)
        self._scene = scene
        self._o3d = o3d
        if table_z_mm is not None:
            self.table_z_mm = float(table_z_mm)
        self._cache.clear()
        self._clr_cache = {}
        self._ik_cache.clear()

    # -- kinematics -------------------------------------------------------
    def clamp(self, q: Sequence[float], margin_rad: float = 0.0) -> np.ndarray:
        lo = self.lo + margin_rad
        hi = self.hi - margin_rad
        return np.clip(np.asarray(q, dtype=float).reshape(self.dof), lo, hi)

    def within_limits(self, q: Sequence[float], margin_rad: float = 0.0) -> bool:
        v = np.asarray(q, dtype=float).reshape(-1)
        return bool(v.shape == (self.dof,) and np.all(np.isfinite(v))
                    and np.all(v >= self.lo + margin_rad - 1e-9)
                    and np.all(v <= self.hi - margin_rad + 1e-9))

    def link_frames(self, q: Sequence[float]) -> List[np.ndarray]:
        return self.kin.link_frames(q)

    def _fast_fk_chain(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, np.ndarray, np.ndarray]]]:
        """Forward kinematics for all links: ``(P[nL,3], R[nL,3,3], joints)``.

        Each revolute step records ``(joint_index, pivot_world, axis_world)``
        before the joint rotation (identical pivot/axis convention to URDF).
        """
        values = np.asarray(q, dtype=float).reshape(self.dof)
        R = np.zeros((self._n_links, 3, 3), dtype=float)
        P = np.zeros((self._n_links, 3), dtype=float)
        if self._n_links:
            R[0] = np.eye(3)
        joints: List[Tuple[int, np.ndarray, np.ndarray]] = []
        eye3 = np.eye(3)
        for pi, ci, t_o, r_o, kind, jidx, skew, skew_sq, axis_local in self._fast_steps:
            if pi >= self._n_links or ci < 0:
                continue
            rp = R[pi]
            rr = rp @ r_o
            pr = P[pi] + rp @ t_o
            if kind == 0:
                a = float(values[jidx])
                rj = eye3 + math.sin(a) * skew + (1.0 - math.cos(a)) * skew_sq
                rc = rr @ rj
            else:
                rc = rr
            R[ci] = rc
            P[ci] = pr
            if kind == 0:
                joints.append((jidx, pr, rr @ axis_local))
        return P, R, joints

    def sensor_state(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        P, R, joints = self._fast_fk_chain(q)
        r = R[self._tip_idx]
        pos = P[self._tip_idx] + r @ self.offset
        axis = r @ np.array([0.0, 0.0, 1.0])
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        jp = np.zeros((3, self.dof), dtype=float)
        ja = np.zeros((3, self.dof), dtype=float)
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        ax, ay, az = float(axis[0]), float(axis[1]), float(axis[2])
        for jidx, piv, w in joints:
            wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
            dx, dy, dz = px - float(piv[0]), py - float(piv[1]), pz - float(piv[2])
            jp[0, jidx] = wy * dz - wz * dy
            jp[1, jidx] = wz * dx - wx * dz
            jp[2, jidx] = wx * dy - wy * dx
            ja[0, jidx] = wy * az - wz * ay
            ja[1, jidx] = wz * ax - wx * az
            ja[2, jidx] = wx * ay - wy * ax
        return pos, axis, jp, ja

    def pos_sigma_min(self, q: Sequence[float]) -> float:
        """Smallest singular value of the 3x6 sensor-origin Jacobian (mm/rad)."""
        _p, _a, jp, _ja = self.sensor_state(q)
        s = np.linalg.svd(jp, compute_uv=False)
        return float(s[-1]) if len(s) else 0.0

    def clearance_detail(self, q: Sequence[float]) -> Tuple[float, float]:
        """Return ``(workpiece_mesh_min_mm, table_plane_clearance_mm)``.

        Sampled along the arm links from ``shoulder_Link`` (which is above the
        support plane; the base column between ``base_link`` and the shoulder is
        below/at the mounting pedestal and excluded) down to the sensor optical
        centre.  A point below ``table_z_mm`` yields a negative table clearance.
        """
        ckey = tuple(np.round(np.asarray(q, dtype=float), 4))
        if ckey in getattr(self, "_clr_cache", {}):
            return self._clr_cache[ckey]
        P, _R, _joints = self._fast_fk_chain(q)
        chain_names = self._chain_link_names()
        chain_idx = [self._link_idx[n] for n in chain_names if n in self._link_idx]
        pts: List[np.ndarray] = []
        for ia, ib in zip(chain_idx[:-1], chain_idx[1:]):
            pa, pb = P[ia], P[ib]
            for t in (0.0, 0.2, 0.4, 0.6, 0.8):
                pts.append(pa + t * (pb - pa))
        r_tip = _R[self._tip_idx]
        pos = P[self._tip_idx] + r_tip @ self.offset
        # Also sample the tool/flange->optical-centre segment (120 mm tool body).
        pt = P[self._tip_idx] if self.tip_link in self._link_idx else P[chain_idx[-1]]
        for t in (0.25, 0.5, 0.75):
            pts.append(pt + t * (pos - pt))
        pts.append(pos)
        arr = np.asarray(pts, dtype=np.float32)
        dmin = float("inf")
        if self._scene is not None:
            closest = self._scene.compute_closest_points(self._o3d.core.Tensor(arr))["points"].numpy()
            dmin = float(np.min(np.linalg.norm(closest - arr, axis=1))) if len(arr) else float("inf")
        zmin = float(np.min(arr[:, 2] - self.table_z_mm)) if len(arr) else float("inf")
        if not hasattr(self, "_clr_cache"):
            self._clr_cache = {}
        if len(self._clr_cache) > 200000:
            self._clr_cache.clear()
        self._clr_cache[ckey] = (dmin, zmin)
        return dmin, zmin

    def clearance_mm(self, q: Sequence[float]) -> float:
        """Minimum distance from arm sample points to the workpiece mesh (mm)."""
        return self.clearance_detail(q)[0]

    def _chain_link_names(self) -> List[str]:
        # Start at shoulder_Link so links anchored at/below the mounting plane do
        # not produce spurious negative table clearances; shoulder..wrist3 segments
        # must still stay above table_z_mm + min_table_clearance_mm.
        names = ["shoulder_Link"] if "shoulder_Link" in self.kin.link_names else []
        for st, _o, _p, kind, _d in self._steps:
            if st.index >= 0 and st.child not in names and st.child != "world":
                names.append(st.child)
        return names

    def feasibility_detail(self, q: Sequence[float], *, check_collision: bool = True) -> Dict[str, Any]:
        key = tuple(np.round(np.asarray(q, dtype=float), 4))
        cache_key = (key, bool(check_collision), round(self.table_z_mm, 3))
        if cache_key in self._cache:
            return self._cache[cache_key]
        reasons: List[str] = []
        if not self.within_limits(q):
            reasons.append("limits")
        s_ratio = self.pos_sigma_min(q)
        if s_ratio < self.min_pos_sigma_mm:
            reasons.append("singular")
        clr, tclr = self.clearance_detail(q) if check_collision else (float("inf"), float("inf"))
        if check_collision and clr < self.min_clearance_mm:
            reasons.append("collision")
        if check_collision and tclr < self.min_table_clearance_mm:
            reasons.append("table")
        info = {
            "feasible": not reasons,
            "reasons": reasons,
            "clearance_mm": float(clr),
            "table_clearance_mm": float(tclr),
            "pos_sigma_min": float(s_ratio),
        }
        self._cache[cache_key] = info
        return info

    def feasible(self, q: Sequence[float], *, check_collision: bool = True) -> bool:
        return bool(self.feasibility_detail(q, check_collision=check_collision)["feasible"])

    # -- inverse kinematics -------------------------------------------------
    def ik(
        self,
        target_pos_mm: Sequence[float],
        target_axis: Sequence[float],
        seed: Optional[Sequence[float]] = None,
        *,
        n_seeds: int = 5,
        max_iterations: int = 70,
        pos_tol_mm: float = 2.0,
        ang_tol_rad: float = 0.06,
        check_collision: bool = True,
        seed_offset: int = 0,
        rotation_weight_mm: float = 80.0,
    ) -> Tuple[np.ndarray, bool, float, float]:
        """5-DOF DLS IK; returns ``(q, ok, pos_err_mm, ang_err_rad)``."""
        xt = np.asarray(target_pos_mm, dtype=float).reshape(3)
        at = np.asarray(target_axis, dtype=float).reshape(3)
        at = at / max(float(np.linalg.norm(at)), 1e-12)
        key = (
            tuple(np.round(xt, 2)), tuple(np.round(at, 3)),
            tuple(np.round(np.asarray(seed, dtype=float), 3)) if seed is not None else None,
            int(n_seeds), bool(check_collision), int(seed_offset),
        )
        if key in self._ik_cache:
            q_c, ok_c, pe, ae = self._ik_cache[key]
            return q_c.copy(), ok_c, pe, ae

        rng = np.random.default_rng(20260000 + int(seed_offset))
        seeds: List[np.ndarray] = []
        if seed is not None:
            seeds.append(self.clamp(seed))
        presets = [
            np.array([0.0, -0.8, 1.6, 0.0, 1.0, 0.0]),
            np.array([0.0, 0.6, 1.5, 0.0, -1.2, 0.0]),
            np.array([-0.6, -1.0, 2.0, 0.5, 1.2, 0.0]),
            np.array([0.8, -1.2, 1.8, -0.6, 0.9, 0.0]),
            np.array([-1.2, 0.9, 1.4, 0.8, -0.8, 0.0]),
        ]
        # Always try all 5 fixed presets plus the optional warm-start seed so that
        # cold-start (seed=None) and warm-start calls share the same solution set.
        seeds = [self.clamp(p) for p in presets]
        if seed is not None:
            seeds.insert(0, self.clamp(seed))
        budget = max(n_seeds, 5) + (1 if seed is not None else 0)
        while len(seeds) < budget:
            seeds.append(self.clamp(rng.uniform(self.lo, self.hi)))

        best_q = seeds[0]
        best_score = float("inf")
        best_pe, best_ae = float("inf"), float("inf")
        for s in seeds[:budget]:
            q = self.clamp(s)
            for _ in range(max_iterations):
                pos, ax, jp, ja = self.sensor_state(q)
                ep = xt - pos
                ea = at - ax
                pe = float(np.linalg.norm(ep))
                ae = float(np.arccos(np.clip(np.dot(ax, at), -1.0, 1.0)))
                if pe < pos_tol_mm and ae < ang_tol_rad:
                    if not check_collision or self.feasible(q):
                        self._ik_cache[key] = (q.copy(), True, pe, ae)
                        return q, True, pe, ae
                    # Orientation/position reached but in collision: perturb and continue.
                    q = self.clamp(q + rng.normal(0.0, 0.15, self.dof))
                    continue
                j = np.vstack([jp, rotation_weight_mm * ja])
                e = np.concatenate([ep, rotation_weight_mm * ea])
                jj = j @ j.T
                sv = np.linalg.svd(j, compute_uv=False)
                lam2 = (0.03 * max(float(sv[0]), 1.0)) ** 2 * 0.05 + 1e-2
                try:
                    dq = j.T @ np.linalg.solve(jj + lam2 * np.eye(6), e)
                except np.linalg.LinAlgError:
                    break
                n = float(np.linalg.norm(dq))
                if n > 0.4:
                    dq *= 0.4 / n
                q = self.clamp(q + dq)
            pos, ax, _jp, _ja = self.sensor_state(q)
            pe = float(np.linalg.norm(xt - pos))
            ae = float(np.arccos(np.clip(np.dot(ax, at), -1.0, 1.0)))
            score = pe + 100.0 * ae
            if score < best_score:
                best_score, best_q, best_pe, best_ae = score, q, pe, ae

        ok = bool(best_pe < pos_tol_mm and best_ae < ang_tol_rad and (
            not check_collision or self.feasible(best_q)
        ))
        self._ik_cache[key] = (best_q.copy(), ok, best_pe, best_ae)
        return best_q, ok, best_pe, best_ae
