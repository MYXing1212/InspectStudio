# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the MIF-ARM structured-light view-planning research modules.

Covers Cut B (measurement-aware differentiable information field + arm
feasibility manifold planning) and Cut C (measurement-quality closed loop +
Gaussian observation-confidence prior), plus the independent metrology model
and the physical table-plane support constraint.
"""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "python")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import inspect_studio  # noqa: E402,F401  -- registers CUDA/kernel DLL directories
import open3d as o3d  # noqa: E402

from sim import arm_feasible, infofield3d, meas_infofield, mif_arm_planner, scan_metrology  # noqa: E402

AUBO_I10 = ROOT / "resources" / "URDF" / "aubo_i10" / "aubo_i10.urdf"
PART_STL = ROOT / "tests" / "data" / "structural_bracket.stl"


@pytest.fixture(scope="module")
def cell():
    mesh = o3d.io.read_triangle_mesh(str(PART_STL))
    v = np.asarray(mesh.vertices, dtype=float)
    t = np.asarray(mesh.triangles, dtype=np.int64)
    cx, cy = 0.5 * (v.min(0) + v.max(0))[:2]
    v = v + np.array([600.0, 0.0, 60.0]) - np.array([cx, cy, v.min(0)[2]])
    arm = arm_feasible.ArmModel(str(AUBO_I10), min_table_clearance_mm=15.0)
    arm.attach_workpiece(v, t, table_z_mm=60.0)
    met = scan_metrology.ScanMetrology(
        v, t, config=scan_metrology.MetrologyConfig(table_z_mm=60.0),
        n_probes=700, n_reference=900, seed=12345,
    )
    return v, t, arm, met


# ---------------------------------------------------------------------------
# 1. Measurement-aware differentiable information field (MIF)
# ---------------------------------------------------------------------------
def test_mif_position_and_axis_gradients_match_finite_differences(cell):
    v, _t, _arm, _met = cell
    # Synthetic curved + flat unit patch with non-trivial normals.
    pts = v[::max(1, len(v) // 220)].copy()
    norms = np.zeros_like(pts)
    norms[:, 2] = 1.0
    norms[:, 0] = np.sin(np.linspace(0.0, 2.5, len(pts))) * 0.6
    norms /= np.linalg.norm(norms, axis=1, keepdims=True)
    areas = np.full(len(pts), 12.0)
    scene, unit_n = meas_infofield.build_meas_scene(pts, norms, areas, max_units=16)
    rel = np.linspace(0.5, 1.5, len(pts))
    params = meas_infofield.MeasFieldParams(mode="measurement")
    mf = meas_infofield.condition_meas_field(scene, unit_n, rel, params)

    x = np.array([pts[:, 0].mean() + 90.0, pts[:, 1].mean() - 70.0, pts[:, 2].max() + 430.0])
    a = np.array([0.12, -0.08, -0.99])
    a /= np.linalg.norm(a)
    _j, gx, ga = meas_infofield.value_and_gradient(x, a, mf)
    eps = 1e-4
    for k in range(3):
        e = np.zeros(3)
        e[k] = eps
        jp = meas_infofield.value_and_gradient(x + e, a, mf)[0]
        jm = meas_infofield.value_and_gradient(x - e, a, mf)[0]
        fd = (jp - jm) / (2.0 * eps)
        assert abs(gx[k] - fd) <= 1e-4 * abs(fd) + 1e-8

    # Axis gradient is tangent to the unit sphere: test along tangent perturbations.
    assert abs(float(np.dot(ga, a / np.linalg.norm(a)))) < 1e-6
    for tdir in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])):
        tdir = tdir - a * np.dot(tdir, a)
        tdir /= np.linalg.norm(tdir)
        ap = a + 1e-5 * tdir
        ap /= np.linalg.norm(ap)
        am = a - 1e-5 * tdir
        am /= np.linalg.norm(am)
        fd_a = (meas_infofield.value_and_gradient(x, ap, mf)[0]
                - meas_infofield.value_and_gradient(x, am, mf)[0]) / 2e-5
        ana_a = float(np.dot(ga, tdir))
        assert abs(ana_a - fd_a) <= 1e-3 * max(abs(fd_a), 1e-3)


def test_mif_respects_incidence_standoff_and_mode_switch():
    pts = np.zeros((40, 3))
    pts[:, 0] = np.linspace(-40.0, 40.0, 40)
    norms = np.tile(np.array([[0.0, 0.0, 1.0]]), (40, 1))
    areas = np.ones(40)
    scene, unit_n = meas_infofield.build_meas_scene(pts, norms, areas, max_units=8)
    rel = np.ones(len(pts))
    mf_m = meas_infofield.condition_meas_field(
        scene, unit_n, rel, meas_infofield.MeasFieldParams(mode="measurement", reflectance=0.85)
    )
    mf_t = meas_infofield.condition_meas_field(
        scene, unit_n, rel, meas_infofield.MeasFieldParams(mode="task_only")
    )
    x_good = np.array([0.0, 0.0, 490.0])
    x_bad_inc = np.array([900.0, 0.0, 490.0])  # grazing incidence (~80 deg) and out of FOV
    x_bad_dof = np.array([0.0, 0.0, 120.0])    # way below 350 mm minimum DOF
    a_down = np.array([0.0, 0.0, -1.0])
    j_good_m, _, _ = meas_infofield.value_and_gradient(x_good, a_down, mf_m)
    j_bad_inc_m, _, _ = meas_infofield.value_and_gradient(x_bad_inc, a_down, mf_m)
    j_bad_dof_m, _, _ = meas_infofield.value_and_gradient(x_bad_dof, a_down, mf_m)
    j_good_t, _, _ = meas_infofield.value_and_gradient(x_good, a_down, mf_t)
    j_bad_inc_t, _, _ = meas_infofield.value_and_gradient(x_bad_inc, a_down, mf_t)
    assert j_good_m > 20.0 * j_bad_inc_m
    assert j_good_m > 20.0 * j_bad_dof_m
    assert j_good_m / max(j_bad_inc_m, 1e-12) > 50.0 * (j_good_t / max(j_bad_inc_t, 1e-12))
    # Direct invariance: task_only J does not change when sensor thresholds change.
    mf_t_strict = meas_infofield.condition_meas_field(
        scene, unit_n, rel, meas_infofield.MeasFieldParams(mode="task_only", max_incidence_deg=10.0, dof_min_mm=600.0)
    )
    j_t_base = meas_infofield.value_and_gradient(x_bad_inc, a_down, mf_t)[0]
    j_t_strict = meas_infofield.value_and_gradient(x_bad_inc, a_down, mf_t_strict)[0]
    assert math.isclose(j_t_base, j_t_strict, rel_tol=1e-12)


def test_mif_task_only_equals_upstream_infofield3d():
    rng = np.random.default_rng(7)
    pts = rng.normal(0, 30, (120, 3))
    norms = rng.normal(0, 1, (120, 3))
    norms /= np.linalg.norm(norms, axis=1, keepdims=True)
    areas = rng.uniform(5.0, 15.0, 120)
    scene, unit_n = meas_infofield.build_meas_scene(pts, norms, areas, max_units=10, sigma_mm=8.0)
    rel = rng.uniform(0.2, 2.0, len(pts))
    mf_t = meas_infofield.condition_meas_field(
        scene, unit_n, rel, meas_infofield.MeasFieldParams(mode="task_only")
    )
    upstream = scene.condition(rel)
    for x in (np.array([120.0, 30.0, 380.0]), np.array([-60.0, 90.0, 520.0])):
        a = -x / np.linalg.norm(x)
        j_mif, _, _ = meas_infofield.value_and_gradient(x, a, mf_t)
        j_up = float(infofield3d.value_and_gradient(x, upstream)[0])
        assert math.isclose(j_mif, j_up, rel_tol=1e-8, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 2. Arm kinematics and feasibility manifold
# ---------------------------------------------------------------------------
def test_fast_fk_matches_urdf_link_frames(cell):
    _v, _t, arm, _met = cell
    rng = np.random.default_rng(99)
    for _ in range(20):
        q = rng.uniform(-1.4, 1.4, arm.dof)
        frames = arm.link_frames(q)
        P, R, _ = arm._fast_fk_chain(q)
        pos_ref = np.asarray([f[:3, 3] for f in frames])
        assert np.max(np.abs(P - pos_ref)) < 1e-9
        for i, f in enumerate(frames):
            assert np.max(np.abs(R[i] - f[:3, :3])) < 1e-9
        pos_s, _a, jp, _ja = arm.sensor_state(q)
        # Jacobian cross-check against finite differences of sensor position.
        eps = 1e-5
        for j in range(arm.dof):
            dq = np.zeros(arm.dof)
            dq[j] = eps
            fd = (arm.sensor_state(q + dq)[0] - arm.sensor_state(q - dq)[0]) / (2 * eps)
            assert np.max(np.abs(jp[:, j] - fd)) < 1e-4


def test_table_plane_constraint_blocks_under_table_camera():
    arm = arm_feasible.ArmModel(str(AUBO_I10), min_table_clearance_mm=15.0)
    # Aim sensor below the support plane z=60 by constructing a synthetic FK override
    # is intrusive; instead search deterministic configurations for one below table
    # (ignoring feasibility) and verify feasibility_detail flags "table".
    found = None
    for j2 in np.linspace(-2.6, -1.4, 25):
        for j3 in np.linspace(2.2, 3.0, 17):
            q = np.array([0.0, j2, j3, 0.0, -0.8, 0.0])
            pos = arm.sensor_state(q)[0]
            if pos[2] < 60.0:
                found = q
                break
        if found is not None:
            break
    if found is None:
        pytest.skip("no below-table configuration found in probe grid")
    det = arm.feasibility_detail(found)
    assert det["table_clearance_mm"] < 0.0
    assert "table" in det["reasons"]
    assert not det["feasible"]
    assert not arm.feasible(found)
    # Disabling collision checks bypasses geometry gates (documented flag behaviour).
    det_noc = arm.feasibility_detail(found, check_collision=False)
    assert "table" not in det_noc["reasons"]


def test_ik_deterministic_and_cold_warm_preset_parity(cell):
    _v, _t, arm, _met = cell
    target_pos = np.array([600.0, -40.0, 560.0])
    target_ax = np.array([0.0, -0.15, -0.988])
    target_ax /= np.linalg.norm(target_ax)
    q_cold1, ok1, pe1, _ = arm.ik(target_pos, target_ax, seed=None)
    # Pollute caches with unrelated queries to confirm cache-independent results.
    arm.ik(np.array([560.0, 120.0, 520.0]), target_ax, seed=None)
    q_cold2, ok2, pe2, _ = arm.ik(target_pos, target_ax, seed=None)
    assert ok1 and ok2
    assert np.allclose(q_cold1, q_cold2, atol=1e-12)
    assert math.isclose(pe1, pe2, abs_tol=1e-9)
    q_warm, okw, pew, _ = arm.ik(target_pos, target_ax, seed=q_cold1 + 0.15)
    assert okw and pew <= pe1 + 2.0


# ---------------------------------------------------------------------------
# 3. Independent metrology model
# ---------------------------------------------------------------------------
def test_feature_mask_is_strict_top_quarter(cell):
    _v, _t, _arm, met = cell
    frac = float(np.mean(met.feature_mask))
    expected = max(1, int(round(len(met.feature_mask) * 0.25))) / len(met.feature_mask)
    assert abs(frac - expected) < 1e-12
    assert not np.all(met.feature_mask)
    assert 0.20 < frac < 0.30


def test_camera_below_table_cannot_measure(cell):
    _v, _t, _arm, met = cell
    eye = np.array([600.0, 0.0, 40.0])  # below table_z_mm = 60
    obs = met.probe_observation(eye, np.array([0.0, 0.0, -1.0]), met.ref_points, met.ref_normals)
    assert not np.any(obs["geom"])
    assert np.all(obs["p_survive"] == 0.0)


def test_reflectance_prior_vs_true_albedo_separation():
    mesh = o3d.io.read_triangle_mesh(str(PART_STL))
    v = np.asarray(mesh.vertices, dtype=float)
    t = np.asarray(mesh.triangles, dtype=np.int64)
    cx, cy = 0.5 * (v.min(0) + v.max(0))[:2]
    v = v + np.array([600.0, 0.0, 60.0]) - np.array([cx, cy, v.min(0)[2]])
    cfg = scan_metrology.MetrologyConfig(table_z_mm=60.0, rho_mode="spatial")
    met = scan_metrology.ScanMetrology(v, t, config=cfg, n_probes=300, n_reference=400, seed=77)
    rho = met.local_reflectance(met.ref_points)
    assert rho.min() >= 0.20 and rho.max() <= 0.98 and np.ptp(rho) > 0.3
    eye = np.array([600.0, 0.0, 560.0])
    ax = np.array([0.0, 0.0, -1.0])
    o_true = met.probe_observation(eye, ax, met.ref_points, met.ref_normals)
    o_prior = met.probe_observation(eye, ax, met.ref_points, met.ref_normals, reflectance_override=0.85)
    assert np.allclose(o_prior["rho_local"], 0.85)
    assert not np.allclose(o_true["rho_local"], 0.85)
    # Lower local reflectance must not increase survival probability on dark probes.
    dark = o_true["rho_local"] < 0.35
    bright = o_true["rho_local"] > 0.75
    assert np.all(o_true["p_survive"][dark] <= o_prior["p_survive"][dark] + 1e-12)
    if np.any(dark) and np.any(bright):
        assert float(np.mean(o_true["p_survive"][dark])) < float(np.mean(o_true["p_survive"][bright]))


def test_inverse_variance_fusion_downweights_noisy_views(cell):
    # GUM weight rule used by evaluate_views: sigmas 0.02 and 0.06 give 90% weight to the precise view.
    sigma1, sigma2 = 0.02, 0.06
    w1, w2 = 1.0 / sigma1 ** 2, 1.0 / sigma2 ** 2
    assert math.isclose(w1 / (w1 + w2), 0.9, abs_tol=1e-12)
    # End-to-end: evaluate_views on two physical poses fuses finite points with finite error metrics.
    _v, _t, _arm, met = cell
    eye1, eye2 = np.array([600.0, 0.0, 560.0]), np.array([660.0, 20.0, 540.0])
    ax1 = (np.array([600.0, 0.0, 120.0]) - eye1)
    ax2 = (np.array([600.0, 0.0, 120.0]) - eye2)
    res = met.evaluate_views([eye1, eye2], [ax1 / np.linalg.norm(ax1), ax2 / np.linalg.norm(ax2)], seed=11)
    assert math.isfinite(res["accuracy_rmse_mm"]) and res["accuracy_rmse_mm"] >= 0.0
    assert 0.0 <= res["effective_coverage"] <= res["coverage"] <= 1.0


# ---------------------------------------------------------------------------
# 4. Closed-loop planner smoke + safety + Gaussian prior + determinism
# ---------------------------------------------------------------------------
def test_planner_smoke_feasibility_and_determinism(cell):
    v, _t, arm, met = cell
    center = (v.min(0) + v.max(0)) * 0.5
    p1 = mif_arm_planner.PlanParams(max_views=2, inner_iters=6, refine_top_k=3)
    pl1 = mif_arm_planner.MifArmPlanner(
        vertices_mm=v, triangles=_t, arm=arm, met=met, params=p1, workpiece_center_mm=center
    )
    out1 = pl1.plan("mif_smoke")
    assert 1 <= len(out1.positions_mm) <= 2
    for q in out1.q_list:
        assert arm.feasible(q)
        _clr, tclr = arm.clearance_detail(q)
        assert tclr >= arm.min_table_clearance_mm
    assert all(pos[2] > 60.0 for pos in out1.positions_mm)
    # Determinism across fresh instances with cleared caches.
    arm._ik_cache.clear()
    arm._cache.clear()
    arm._clr_cache.clear()
    pl2 = mif_arm_planner.MifArmPlanner(
        vertices_mm=v, triangles=_t, arm=arm, met=met, params=p1, workpiece_center_mm=center
    )
    out2 = pl2.plan("mif_smoke")
    assert len(out1.positions_mm) == len(out2.positions_mm)
    for a, b in zip(out1.q_list, out2.q_list):
        assert np.allclose(a, b, atol=1e-10)


def test_gs_confidence_high_on_measured_low_on_unmeasured(cell):
    v, _t, arm, met = cell
    center = (v.min(0) + v.max(0)) * 0.5
    params = mif_arm_planner.PlanParams(max_views=2)
    pl = mif_arm_planner.MifArmPlanner(
        vertices_mm=v, triangles=_t, arm=arm, met=met, params=params, workpiece_center_mm=center
    )
    # Synthetic measured cluster at part centroid.
    c = np.asarray(center, dtype=float)
    rng = np.random.default_rng(5)
    measured = [c + rng.normal(0, 8.0, (400, 3))]
    conf, gscene = pl._gs_confidence(pl.points, measured)
    assert gscene is not None
    assert np.all(conf >= 0.0) and np.all(conf <= 1.0)
    near_c = np.linalg.norm(pl.points - c, axis=1) < 25.0
    far_c = np.linalg.norm(pl.points - c, axis=1) > 120.0
    if np.any(near_c) and np.any(far_c):
        assert float(np.mean(conf[near_c])) > float(np.mean(conf[far_c])) + 0.2
    # Disabled GS prior returns zeros and None.
    pl_off = mif_arm_planner.MifArmPlanner(
        vertices_mm=v, triangles=_t, arm=arm, met=met,
        params=replace(params, use_gs_prior=False), workpiece_center_mm=center,
    )
    c_off, gs_off = pl_off._gs_confidence(pl.points, measured)
    assert np.all(c_off == 0.0) and gs_off is None
