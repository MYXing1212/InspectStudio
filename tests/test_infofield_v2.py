# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Round-2 MIF-ARM v2 physical, field and closed-loop modules."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from sim import arm_feasible, meas_infofield, scan_metrology, yang_nbv


def _make_field(fov_profile: str):
    rng = np.random.default_rng(123)
    pts = rng.normal(size=(240, 3)) * 45.0 + np.array([500.0, 0.0, 110.0])
    nrm = rng.normal(size=(240, 3))
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    scene, un = meas_infofield.build_meas_scene(pts, nrm, np.ones(len(pts)), max_units=24, min_units_per_geometry=4, degree=4, sigma_mm=8.0)
    params = meas_infofield.MeasFieldParams(fov_profile=fov_profile)
    mf = meas_infofield.condition_meas_field(scene, un, rng.uniform(0.5, 1.5, len(pts)), params)
    return mf


@pytest.mark.parametrize("profile", ["circle", "rect"])
def test_mif_analytic_gradients_match_finite_differences(profile: str):
    mf = _make_field(profile)
    x = np.array([710.0, 60.0, 480.0])
    a = np.array([-0.5, -0.1, -0.85])
    a /= np.linalg.norm(a)
    j, gx, ga = meas_infofield.value_and_gradient(x, a, mf)
    eps = 1e-5
    gx_fd = np.zeros(3)
    ga_fd = np.zeros(3)
    for k in range(3):
        dx = np.zeros(3)
        dx[k] = eps
        gx_fd[k] = (meas_infofield.value_and_gradient(x + dx, a, mf)[0] - meas_infofield.value_and_gradient(x - dx, a, mf)[0]) / (2 * eps)
        da = np.zeros(3)
        da[k] = eps
        a1, a0 = a + da, a - da
        a1 /= np.linalg.norm(a1)
        a0 /= np.linalg.norm(a0)
        ga_fd[k] = (meas_infofield.value_and_gradient(x, a1, mf)[0] - meas_infofield.value_and_gradient(x, a0, mf)[0]) / (2 * eps)
    assert np.linalg.norm(gx - gx_fd) / max(np.linalg.norm(gx_fd), 1e-30) < 1e-5
    assert np.linalg.norm(ga - ga_fd) / max(np.linalg.norm(ga_fd), 1e-30) < 1e-5
    js = meas_infofield.field_scores(mf, x[None, :], axis=a)[0]
    assert js == pytest.approx(j, rel=1e-9)


def test_flange_rotation_changes_rectangular_fov_visibility():
    """A point 14 deg off-axis horizontally is inside 38.26x21.94 FOV only when
    camera x-axis is aligned with that offset direction."""
    # Flat horizontal patch at z=100 with normal +Z; camera 490 mm directly above.
    v = np.array([[-1000, -1000, 100], [1000, -1000, 100], [1000, 1000, 100], [-1000, 1000, 100]], dtype=float)
    t = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    met = scan_metrology.ScanMetrology(v, t, config=scan_metrology.MetrologyConfig(table_z_mm=None), n_probes=50, n_reference=50, seed=1)
    eye = np.array([0.0, 0.0, 590.0])
    axis = np.array([0.0, 0.0, -1.0])
    # Offset point at angle 14 deg along world x: tan(14 deg)*490 = 122.1 mm.
    dx = 490.0 * np.tan(np.radians(14.0))
    p = np.array([[dx, 0.0, 100.0]])
    n = np.array([[0.0, 0.0, 1.0]])
    R0 = met.camera_frame(axis)  # x_cam horizontal along world -y or +x depending on up
    # Choose explicit R_cam with x_cam = world x, y_cam = -y so right-handed with z_cam = -z:
    R_ax = np.column_stack([np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), axis])
    R_ay = np.column_stack([np.array([0.0, -1.0, 0.0]), np.array([-1.0, 0.0, 0.0]), axis])
    obs_x = met.probe_observation(eye, axis, p, n, R_cam=R_ax)
    obs_y = met.probe_observation(eye, axis, p, n, R_cam=R_ay)
    assert bool(obs_x["geom"][0]) is True   # 14 deg < 19.13 deg half-width
    assert bool(obs_y["geom"][0]) is False  # 14 deg > 10.97 deg half-height
    _ = R0


def test_sensor_frame_and_ik_pose_roll_and_self_collision():
    arm = arm_feasible.ArmModel("resources/URDF/aubo_i10/aubo_i10.urdf", enable_self_collision=True)
    q0 = np.array([0.0, -0.6, 1.4, 0.0, 1.0, 0.0])
    pos, ax, R_cam, J_x, J_y = arm.sensor_frame(q0)
    assert np.linalg.det(R_cam) == pytest.approx(1.0, abs=1e-9)
    assert np.allclose(np.cross(R_cam[:, 0], R_cam[:, 1]), R_cam[:, 2], atol=1e-9)
    for k in range(6):
        dq = np.zeros(6)
        dq[k] = 1e-6
        dx1 = arm.sensor_frame(q0 + dq)[2][:, 0]
        dx0 = arm.sensor_frame(q0 - dq)[2][:, 0]
        assert np.allclose(J_x[:, k], (dx1 - dx0) / 2e-6, atol=1e-5)
    R_target = arm_feasible.camera_rotation_from_axis_roll(ax, roll_rad=0.45)
    q1, ok, pe, ae = arm.ik_pose(pos, R_target, seed=q0, check_collision=False)
    assert ok and pe < 2.0 and ae < 0.05
    # Non-adjacent capsule self-collision triggers on folded configurations.
    rng = np.random.default_rng(99)
    found = 0
    for _ in range(300):
        qr = rng.uniform(arm.lo, arm.hi)
        sm = arm.self_collision_margin_mm(qr)
        assert math_isfinite(sm)
        if sm < 0:
            info = arm.feasibility_detail(qr)
            assert not info["feasible"] and "self_collision" in info["reasons"]
            found += 1
            break
    assert found >= 1


def math_isfinite(x: float) -> bool:
    import math
    return math.isfinite(float(x))


def test_segment_path_feasible_detects_midpoint_violation():
    arm = arm_feasible.ArmModel("resources/URDF/aubo_i10/aubo_i10.urdf", enable_self_collision=True)
    rng = np.random.default_rng(7)
    feas = []
    for _ in range(600):
        q = rng.uniform(arm.lo, arm.hi)
        if arm.feasible(q):
            feas.append(q)
        if len(feas) >= 40:
            break
    found_mid_fail = False
    for i in range(len(feas)):
        for j in range(i + 1, len(feas)):
            qa, qb = feas[i], feas[j]
            qm = 0.5 * (qa + qb)
            if not arm.feasible(qm):
                ok, step = arm.segment_path_feasible(qa, qb, n_steps=8)
                assert not ok
                found_mid_fail = True
                break
        if found_mid_fail:
            break
    assert found_mid_fail


def test_bayesian_reflectance_posterior_direction_and_normalisation():
    cfg = scan_metrology.MetrologyConfig(rho_mode="spatial")
    # Minimal 1x1 mesh is fine for probe_observation geometry via met scene; use flat patch.
    v = np.array([[-1000, -1000, 0], [1000, -1000, 0], [1000, 1000, 0], [-1000, 1000, 0]], dtype=float)
    t = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    met = scan_metrology.ScanMetrology(v, t, config=cfg, n_probes=400, n_reference=100, seed=3)
    from sim.mif_arm_planner import MifArmPlanner, PlanParams
    pl = SimpleNamespace(
        params=PlanParams(use_belief_rho=True, belief_grid_n=32),
        refl=0.85,
        points=met.planner_points,
        met=met,
    )
    MifArmPlanner._init_rho_belief(pl)
    assert np.allclose(pl.post_rho.sum(axis=1), 1.0, atol=1e-10)
    eye = met.planner_points[0] + np.array([0.0, 0.0, 490.0])
    axis = np.array([0.0, 0.0, -1.0])
    obs = met.probe_observation(eye, axis, pl.points, np.tile(np.array([0.0, 0.0, 1.0]), (len(pl.points), 1)))
    # Simulate all visible probes returning valid (survive=True) then all dropping out.
    surv_all = obs["geom"].copy()
    MifArmPlanner._update_rho_posterior(pl, obs, surv_all)
    mean_after_surv = (pl.post_rho * pl.rho_grid[None, :]).sum(axis=1)
    vis_idx = np.flatnonzero(obs["geom"])
    if len(vis_idx):
        assert np.all(mean_after_surv[vis_idx] > 0.80)
        prev = mean_after_surv.copy()
        for _ in range(8):
            MifArmPlanner._update_rho_posterior(pl, obs, np.zeros(len(pl.points), dtype=bool))
            cur = (pl.post_rho * pl.rho_grid[None, :]).sum(axis=1)
            assert np.all(cur[vis_idx] <= prev[vis_idx] + 1e-12)
            prev = cur
        mean_after_drop = prev
        assert np.all(mean_after_drop[vis_idx] < mean_after_surv[vis_idx] - 0.05)
    assert np.allclose(pl.post_rho.sum(axis=1), 1.0, atol=1e-8)


def test_yang_observability_normal_diversity_and_selection():
    # Three orthogonal normals -> M_n = I/3 -> eigenvalue ratio ~ 1.0.
    N = np.eye(3)
    s3 = yang_nbv.degeneracy_scores(np.eye(6), N, np.ones(3), 0.8)
    assert s3["D_n"] == pytest.approx(1.0, abs=1e-9)
    # Single normal -> M_n rank 1 -> D_n ~ 0.
    s1 = yang_nbv.degeneracy_scores(np.eye(6), np.array([[0.0, 0.0, 1.0]]), np.ones(1), 0.8)
    assert s1["D_n"] < 1e-10

    # Two candidates: candidate 0 repeats observed planar patch, candidate 1 sees novel side points.
    pts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 40.0]])
    nrm = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 1, 0]], dtype=float)
    vis = np.array([[True, True, True, False], [False, False, False, True]])
    u = np.array([True, True, True, False])
    pos = np.array([[0.0, 0.0, 490.0], [0.0, 490.0, 0.0]])
    R = np.tile(np.eye(3), (2, 1, 1))
    allowed = np.array([True, False])
    out_masked = yang_nbv.select_next_view_yang(pos, R, vis, u, pts, nrm, np.zeros(3), 50.0, np.eye(6), 0, allowed_mask=allowed)
    assert out_masked["index"] == 0
    out_none = yang_nbv.select_next_view_yang(
        pos, R, vis, u, pts, nrm, np.zeros(3), 50.0, np.eye(6), 0,
        allowed_mask=np.zeros(2, dtype=bool),
    )
    assert out_none["index"] == -1
    # When candidate 0 has novel_count 0 and candidate 1 novel, with both allowed candidate 1 wins via G_obs.
    out_both = yang_nbv.select_next_view_yang(pos, R, vis, u, pts, nrm, np.zeros(3), 50.0, np.eye(6), 0)
    assert out_both["index"] == 1


def test_prefix_curve_equals_full_evaluation():
    v = np.array([[-500, -500, 0], [500, -500, 0], [500, 500, 0], [-500, 500, 0]], dtype=float)
    t = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    met = scan_metrology.ScanMetrology(v, t, config=scan_metrology.MetrologyConfig(table_z_mm=None), n_probes=300, n_reference=400, seed=5)
    positions, axes, rcams = [], [], []
    for i in range(4):
        eye = np.array([-60.0 + 40 * i, 10.0 * i, 490.0])
        axis = np.array([0.0, 0.0, -1.0])
        positions.append(eye)
        axes.append(axis)
        rcams.append(scan_metrology.ScanMetrology.camera_frame(met, axis))
    pc = met.evaluate_prefix_curve(positions, axes, seed=23, rotations=rcams)
    full = met.evaluate_views(positions, axes, seed=23, rotations=rcams)
    assert pc["effective_coverage"][-1] == pytest.approx(full["effective_coverage"], abs=1e-12)
    assert pc["feature_effective_coverage"][-1] == pytest.approx(full["feature_effective_coverage"], abs=1e-12)
    assert pc["coverage"][-1] == pytest.approx(full["coverage"], abs=1e-12)
    assert pc["accuracy_rmse_mm"][-1] == pytest.approx(full["accuracy_rmse_mm"], abs=1e-12)
    assert pc["gum_std_unc_mm"][-1] == pytest.approx(full["gum_std_unc_mm"], abs=1e-12)


def test_fair_baseline_executes_only_verified_feasible_q():
    import open3d as o3d
    from sim import fair_baselines as fb, mif_arm_planner as mp

    mesh = o3d.io.read_triangle_mesh("tests/data/gantry_plate.stl")
    v = np.asarray(mesh.vertices, float)
    t = np.asarray(mesh.triangles, int)
    Vw = v - np.array([0.5 * (v[:, 0].min() + v[:, 0].max()), 0.5 * (v[:, 1].min() + v[:, 1].max()), v[:, 2].min()]) + np.array([570.0, 0.0, 60.0])
    arm = arm_feasible.ArmModel("resources/URDF/aubo_i10/aubo_i10.urdf", min_table_clearance_mm=15.0)
    arm.attach_workpiece(Vw, t, table_z_mm=60.0)
    met = scan_metrology.ScanMetrology(Vw, t, config=scan_metrology.MetrologyConfig(table_z_mm=60.0), n_probes=1500, n_reference=2000, seed=7)
    out = fb.run_baseline_fair("visibility_cone", vertices_mm=Vw, triangles_mm=t, arm=arm, met=met, max_views=8, options={"spacing_mm": 14.0})
    assert len(out.positions_mm) >= 1
    assert len(out.positions_mm) == len(out.q_list) == len(out.r_cams)
    for q in out.q_list:
        arm.enable_self_collision = True
        assert arm.feasible(q)
    # Executed poses match sensor_frame(q) exactly (no mismatched camera roll).
    for q, pos, R_cam in zip(out.q_list, out.positions_mm, out.r_cams):
        p_actual, _a, R_actual, _, _ = arm.sensor_frame(q)
        assert np.allclose(pos, p_actual, atol=1e-9)
        assert np.allclose(R_cam, R_actual, atol=1e-9)
    _ = mp


def test_part_catalogue_and_shock_tower_provenance():
    import hashlib
    from pathlib import Path
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    import infofield_v2_harness as h

    assert set(h.DEV_PARTS).isdisjoint(set(h.HOLDOUT_PARTS))
    assert len(h.DEV_PARTS) == 6 and len(h.HOLDOUT_PARTS) == 6
    for name, spec in h.PART_SPECS.items():
        assert (root / spec["path"]).is_file(), name
        assert "license" in spec
    mf = json.loads((root / "paper/infofield_mif_arm/parts/shock_tower_manifest.json").read_text(encoding="utf-8"))
    sha = hashlib.sha256((root / mf["file"]).read_bytes()).hexdigest()
    assert sha == mf["stl_sha256"]
    assert mf["source_license"] == "MIT" and mf["uniform_scale"] == 3.2


def test_planparams_v2_defaults_preserve_legacy_behaviour():
    from sim.mif_arm_planner import PlanParams
    p = PlanParams()
    assert p.pool_mode == "legacy" and p.w_div == 0.0 and p.coverage_state == "model"
    assert p.move_cost_mode == "joint" and p.segment_steps == 6 and p.belief_prior_mean < 0.0


def test_multi_shell_pool_belief_div_and_determinism():
    from sim.mif_arm_planner import MifArmPlanner, PlanParams
    # Flat plate above table at x=570 (known reachable region for aubo_i10).
    v = np.array([[-80, -80, 0], [80, -80, 0], [80, 80, 0], [-80, 80, 0]], dtype=float)
    t = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    Vw = v + np.array([570.0, 0.0, 60.0])

    def _run_once():
        arm = arm_feasible.ArmModel("resources/URDF/aubo_i10/aubo_i10.urdf", min_table_clearance_mm=15.0)
        arm.attach_workpiece(Vw, t, table_z_mm=60.0)
        met = scan_metrology.ScanMetrology(
            Vw, t, config=scan_metrology.MetrologyConfig(table_z_mm=60.0, rho_mode="spatial"),
            n_probes=500, n_reference=600, seed=17,
        )
        params = PlanParams(
            max_views=3, stop_at_target=False, pool_mode="multi_shell",
            pool_max_size=24, pool_candidate_budget=50, pool_target_count=8,
            enable_self_collision=True, segment_safe=True, segment_steps=11,
            use_flange_rcam=True, optimize_roll=True, fov_profile="rect", flange_basis_field=True,
            coverage_state="posterior", use_belief_rho=True, belief_prior_mean=0.55, belief_prior_sigma=0.25,
            w_div=0.5, inner_iters=2, inner_step_rad=0.03, refine_top_k=2, inner_checkpoints=4,
        )
        pl = MifArmPlanner(vertices_mm=Vw, triangles=t, arm=arm, met=met, params=params, workpiece_center_mm=(570.0, 0.0, 60.0))
        out = pl.plan("ms_test")
        post = pl.post_rho.copy()
        return arm, out, post

    arm, out1, post1 = _run_once()
    arm2, out2, _ = _run_once()
    assert len(out1.q_list) >= 1 and out1.stats["pool_size"] > 0
    assert np.allclose(post1.sum(axis=1), 1.0, atol=1e-9)
    q_prev = np.array([0.0, -0.6, 1.4, 0.0, 1.0, 0.0])
    for q, pos in zip(out1.q_list, out1.positions_mm):
        arm.enable_self_collision = True
        assert arm.feasible(q)
        assert arm.segment_path_feasible(q_prev, q, n_steps=11)[0]
        q_prev = q
    # Deterministic replay: identical joint trajectories and camera positions.
    assert len(out1.q_list) == len(out2.q_list)
    for q1, q2, p1, p2 in zip(out1.q_list, out2.q_list, out1.positions_mm, out2.positions_mm):
        assert np.allclose(q1, q2, atol=1e-10)
        assert np.allclose(p1, p2, atol=1e-9)
    _ = arm2


def test_v2_round_payloads_match_target_schemas():
    """Pre-flight guard: every R22-R41 cell payload must dispatch cleanly.

    Guards against custom baseline labels being passed as planning_methods
    method names (R30 regression) and against misspelled PlanParams/YangNbvParams keys.
    """
    import sys
    from dataclasses import fields as dc_fields
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_infofield_v2_iterations as drv
    from sim import planning_methods
    from sim.yang_nbv import YangNbvParams
    from sim.mif_arm_planner import PlanParams

    pp_fields = {f.name for f in dc_fields(PlanParams)}
    yp_fields = {f.name for f in dc_fields(YangNbvParams)}
    pm_methods = set(planning_methods.PLANNING_METHODS)

    for rid in range(22, 42):
        spec = drv.round_meta(rid, frozen={"params": drv.V2_REF})
        for c in spec["cells"]:
            pay = c["payload"]
            kind = c["kind"]
            if kind == "variant":
                bad = set(pay) - pp_fields - {"max_views"}
                assert not bad, f"R{rid} {c['label']} invalid PlanParams keys: {sorted(bad)}"
            elif kind == "yang":
                bad = set(pay.get("_yang_params", {})) - yp_fields
                assert not bad, f"R{rid} {c['label']} invalid YangNbvParams keys: {sorted(bad)}"
            elif kind == "baseline":
                bm = pay.get("_base_method", c["label"])
                assert bm in pm_methods, f"R{rid} {c['label']} resolves to unknown baseline method {bm!r}"

    # R30 custom labels must carry explicit underlying baseline method names.
    spec30 = drv.round_meta(30)
    labels30 = {c["label"]: c["payload"] for c in spec30["cells"]}
    assert labels30["base_nbv_seg_off"]["_base_method"] == "nbv"
    assert labels30["base_visc_seg_off"]["_base_method"] == "visibility_cone"
