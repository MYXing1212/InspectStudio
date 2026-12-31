
## Round 00 -- Round 0 (baseline reconnaissance): existing methods + mif default on 4 parts

- suite `dev`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11], max_views=10, wall=68.86s
- variants/params:
  - `mif_default`: `{}`
  - `normal_raster`: `{"spacing_mm": 25.0}`
  - `visibility_cone`: `{"spacing_mm": 20.0, "target_fraction": 0.98}`
  - `nbv`: `{"spacing_mm": 20.0, "target_fraction": 0.98}`
  - `gs_nbv`: `{"spacing_mm": 20.0, "target_fraction": 0.98, "top_k": 24, "render_width": 96, "render_height": 64}`
  - `feature_fmq`: `{"spacing_mm": 20.0, "max_views": 10}`
  - `degeneracy_nbv`: `{"spacing_mm": 20.0, "max_views": 10}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
mif_default | 9.7500 | 0.6047 | 0.5628 | 0.5628 | 0.0353 | 6.8693 | 1.5666 | 7.9848 | 9.1821 | 0.0000
nbv | 7.7500 | 0.5496 | 0.4981 | 0.4981 | 0.0333 | 10.17 | 5.0622 | 7.9718 | 0.1691 | 0.0000
visibility_cone | 7.7500 | 0.5142 | 0.4613 | 0.4613 | 0.0355 | 12.38 | 9.4587 | 8.9895 | 1.2927 | 0.0000
degeneracy_nbv | 8.2500 | 0.3631 | 0.3327 | 0.3327 | 0.0386 | 7.5948 | 3.1125 | 7.4023 | 1.4667 | 0.0000
gs_nbv | 4.7500 | 0.2180 | 0.2114 | 0.2114 | 0.0264 | 1.9844 | 0.3139 | 3.0055 | 1.6133 | 0.0000
feature_fmq | 3.0000 | 0.2160 | 0.1902 | 0.1902 | 0.0370 | 5.1582 | 22.55 | 3.6610 | 1.3527 | 0.0000
normal_raster | 7.7500 | 0.1429 | 0.1381 | 0.1381 | 0.0304 | 4.1776 | 2.1913 | 5.1190 | 2.0326 | 0.0000

## Round 01 -- Fairness fix: baseline reachability gate aims at each candidate's own target point (was global centroid); log gate rejection breakdown. Baselines now compete on equal IK terms.

- suite `dev`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11], max_views=10, wall=70.6s
- variants/params:
  - `mif_default`: `{}`
  - `normal_raster`: `{"spacing_mm": 25.0}`
  - `visibility_cone`: `{"spacing_mm": 20.0, "target_fraction": 0.98}`
  - `nbv`: `{"spacing_mm": 20.0, "target_fraction": 0.98}`
  - `gs_nbv`: `{"spacing_mm": 20.0, "target_fraction": 0.98, "top_k": 24, "render_width": 96, "render_height": 64}`
  - `feature_fmq`: `{"spacing_mm": 20.0, "max_views": 10}`
  - `degeneracy_nbv`: `{"spacing_mm": 20.0, "max_views": 10}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
mif_default | 9.7500 | 0.6047 | 0.5628 | 0.5628 | 0.0353 | 6.8693 | 1.5666 | 7.9848 | 9.3825 | 0.0000
nbv | 7.5000 | 0.5315 | 0.4828 | 0.4828 | 0.0334 | 9.4181 | 4.8366 | 7.5163 | 0.1869 | 0.0000
visibility_cone | 7.5000 | 0.5054 | 0.4527 | 0.4527 | 0.0352 | 12.11 | 11.82 | 8.7528 | 1.3331 | 0.0000
degeneracy_nbv | 8.5000 | 0.3594 | 0.3294 | 0.3294 | 0.0387 | 7.9204 | 3.4552 | 7.6980 | 1.4860 | 0.0000
gs_nbv | 4.7500 | 0.2180 | 0.2114 | 0.2114 | 0.0264 | 1.9844 | 0.3139 | 3.0055 | 1.6825 | 0.0000
feature_fmq | 3.2500 | 0.2238 | 0.1979 | 0.1979 | 0.0366 | 5.4790 | 20.44 | 3.8975 | 1.4196 | 0.0000
normal_raster | 7.7500 | 0.1429 | 0.1381 | 0.1381 | 0.0304 | 4.1776 | 2.1913 | 5.1190 | 2.0523 | 0.0000

> **[Audit note]** Round 00 and Round 01 above are *exploratory pilot runs only* and are excluded from all paper claims. Post-hoc audit revealed two confounds: (i) table-plane collision was disabled, so cameras dipping below z=60 mm could scan the fixture-contact bottom face from underneath the support plane; (ii) baseline internal probes came from STL vertex voxel-thinning rather than area-weighted surface samples. Rounds 02-21 constitute the 20 formal post-fix iterations.

## Round 02 -- Post-fix baseline: enforce table-plane collision/clearance (sensor and shoulder-to-tool links >=15 mm above z=60) + solid table support in metrology + IK preset parity + area-weighted surface probes for baselines (spacing=14mm) + 7 baselines incl. gain_frontier

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11], max_views=10, wall=142.74s
- variants/params:
  - `mif_default`: `{}`
  - `mif_no_manifold`: `{"optimize_on_manifold": false}`
  - `mif_task_only_field`: `{"field_mode": "task_only"}`
  - `normal_raster`: `{"spacing_mm": 18.0}`
  - `visibility_cone`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `gs_nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98, "top_k": 24, "render_width": 96, "render_height": 64}`
  - `feature_fmq`: `{"spacing_mm": 14.0, "max_views": 10}`
  - `degeneracy_nbv`: `{"spacing_mm": 14.0, "max_views": 10, "max_candidates": 120}`
  - `gain_frontier`: `{"spacing_mm": 14.0, "max_views": 10}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
mif_default | 10.00 | 0.4949 | 0.4608 | 0.4608 | 0.0338 | 6.4638 | 1.2431 | 8.0023 | 9.4785 | 0.0000
nbv | 7.5000 | 0.4744 | 0.4356 | 0.4356 | 0.0316 | 8.7813 | 5.1031 | 7.3563 | 0.4667 | 0.0000
degeneracy_nbv | 7.7500 | 0.4682 | 0.4079 | 0.4079 | 0.0421 | 8.1726 | 4.5267 | 7.5183 | 1.5552 | 0.0000
visibility_cone | 7.7500 | 0.4297 | 0.3916 | 0.3916 | 0.0354 | 8.9128 | 4.2028 | 8.0610 | 3.5882 | 0.0000
feature_fmq | 6.5000 | 0.4333 | 0.3903 | 0.3903 | 0.0351 | 7.6480 | 5.7455 | 6.5205 | 2.0906 | 0.0000
mif_no_manifold | 10.00 | 0.3897 | 0.3740 | 0.3740 | 0.0298 | 5.3576 | 1.1268 | 7.0477 | 4.0427 | 0.0000
gain_frontier | 7.5000 | 0.3125 | 0.2812 | 0.2812 | 0.0355 | 11.89 | 12.35 | 8.9883 | 0.4856 | 0.0000
gs_nbv | 4.2500 | 0.2831 | 0.2713 | 0.2713 | 0.0235 | 0.3303 | 0.0143 | 1.7472 | 1.9282 | 0.0000
normal_raster | 10.00 | 0.2107 | 0.2083 | 0.2083 | 0.0202 | 1.7705 | 0.3161 | 4.7960 | 4.7922 | 0.0000
mif_task_only_field | 10.00 | 0.0654 | 0.0512 | 0.0512 | 0.0498 | 1.4201 | 0.2712 | 4.3545 | 7.0831 | 0.0000

## Round 03 -- Fix feature_mask to strict top-25% kNN normal-dispersion subset; dual-channel candidate pool (field SLSQP + uncovered cone-ring multi-angle proposals) with pos/axis NMS and channel quota

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11], max_views=10, wall=159.68s
- variants/params:
  - `mif_default`: `{}`
  - `mif_legacy_pool`: `{"cand_mode": "legacy"}`
  - `mif_no_manifold`: `{"optimize_on_manifold": false}`
  - `mif_task_only_field`: `{"field_mode": "task_only"}`
  - `nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `visibility_cone`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `degeneracy_nbv`: `{"spacing_mm": 14.0, "max_views": 10, "max_candidates": 120}`
  - `feature_fmq`: `{"spacing_mm": 14.0, "max_views": 10}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
mif_legacy_pool | 10.00 | 0.4949 | 0.4608 | 0.4492 | 0.0338 | 6.4638 | 1.2431 | 8.0023 | 9.4970 | 0.0000
nbv | 7.5000 | 0.4744 | 0.4356 | 0.3856 | 0.0316 | 8.7813 | 5.1031 | 7.3563 | 6.1208 | 0.0000
degeneracy_nbv | 7.7500 | 0.4682 | 0.4079 | 0.4050 | 0.0421 | 8.1726 | 4.5267 | 7.5183 | 1.6151 | 0.0000
visibility_cone | 7.7500 | 0.4297 | 0.3916 | 0.3636 | 0.0354 | 8.9128 | 4.2028 | 8.0610 | 0.5392 | 0.0000
feature_fmq | 6.5000 | 0.4333 | 0.3903 | 0.3550 | 0.0351 | 7.6480 | 5.7455 | 6.5205 | 2.1729 | 0.0000
mif_default | 10.00 | 0.3635 | 0.3417 | 0.3038 | 0.0384 | 3.4285 | 0.7152 | 6.1558 | 9.9735 | 0.0000
mif_no_manifold | 10.00 | 0.3126 | 0.3009 | 0.2286 | 0.0260 | 1.4393 | 0.2564 | 3.3230 | 2.8055 | 0.0000
mif_task_only_field | 10.00 | 0.0425 | 0.0347 | 0.0204 | 0.0417 | 0.6960 | 0.0273 | 3.3342 | 6.9977 | 0.0000

## Round 04 -- Candidate pool R3 lesson: keep legacy broad center-aimed ring + field proposals, add uncovered-centroid oblique ring proposals (cand_mode=cluster_ring, top 8 ring picks by MIF); also test lower w_info=0.15

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11], max_views=10, wall=156.82s
- variants/params:
  - `mif_default`: `{}`
  - `mif_cluster_ring`: `{"cand_mode": "cluster_ring"}`
  - `mif_cluster_ring_w015`: `{"cand_mode": "cluster_ring", "w_info": 0.15}`
  - `nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `visibility_cone`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `degeneracy_nbv`: `{"spacing_mm": 14.0, "max_views": 10, "max_candidates": 120}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
mif_default | 10.00 | 0.4949 | 0.4608 | 0.4492 | 0.0338 | 6.4638 | 1.2431 | 8.0023 | 9.3558 | 0.0000
mif_cluster_ring | 10.00 | 0.4820 | 0.4475 | 0.4202 | 0.0354 | 6.3595 | 1.3706 | 7.8045 | 11.13 | 0.0000
nbv | 7.5000 | 0.4744 | 0.4356 | 0.3856 | 0.0316 | 8.7813 | 5.1031 | 7.3563 | 5.8761 | 0.0000
degeneracy_nbv | 7.7500 | 0.4682 | 0.4079 | 0.4050 | 0.0421 | 8.1726 | 4.5267 | 7.5183 | 1.5438 | 0.0000
mif_cluster_ring_w015 | 10.00 | 0.4174 | 0.3971 | 0.3650 | 0.0303 | 5.0777 | 1.0759 | 7.1015 | 10.66 | 0.0000
visibility_cone | 7.7500 | 0.4297 | 0.3916 | 0.3636 | 0.0354 | 8.9128 | 4.2028 | 8.0610 | 0.4822 | 0.0000

## Round 05 -- Outer objective scale calibration on legacy pool: gain_eff per view is ~0.05-0.15 whereas min-max info_norm spans [0,1], so w_info=0.30 and lambda_move=0.35 dominate actual new coverage; sweep w_info and lambda_move

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11], max_views=10, wall=431.75s
- variants/params:
  - `mif_default`: `{}`
  - `w_info_010`: `{"w_info": 0.1}`
  - `w_info_005`: `{"w_info": 0.05}`
  - `w_info_000`: `{"w_info": 0.0}`
  - `w005_move010`: `{"w_info": 0.05, "lambda_move": 0.1}`
  - `w005_move060`: `{"w_info": 0.05, "lambda_move": 0.6}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
mif_default | 10.00 | 0.4949 | 0.4608 | 0.4492 | 0.0338 | 6.4638 | 1.2431 | 8.0023 | 19.09 | 0.0000
w005_move010 | 10.00 | 0.4568 | 0.4268 | 0.4138 | 0.0313 | 7.0024 | 1.3736 | 8.2208 | 18.71 | 0.0000
w_info_010 | 10.00 | 0.3810 | 0.3633 | 0.3174 | 0.0270 | 3.2439 | 0.5556 | 5.8338 | 17.33 | 0.0000
w_info_000 | 10.00 | 0.3397 | 0.3327 | 0.2794 | 0.0233 | 3.7008 | 0.7842 | 6.2830 | 18.44 | 0.0000
w_info_005 | 10.00 | 0.3396 | 0.3308 | 0.2748 | 0.0240 | 3.3919 | 0.7347 | 6.1908 | 17.17 | 0.0000
w005_move060 | 10.00 | 0.3352 | 0.3270 | 0.2652 | 0.0222 | 2.3756 | 0.2566 | 5.4285 | 16.70 | 0.0000

## Round 06 -- Inner-objective mismatch fix: manifold path maximisation (evaluate outer score at checkpoints along analytic log-J ascent path, keep best incl. q0 -> monotone outer acceptance, fixed pre-refinement info_norm bounds) + coverage weight w_cov rebalancing

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11], max_views=10, wall=486.31s
- variants/params:
  - `mif_wcov3`: `{"w_cov": 3.0}`
  - `mif_wcov5`: `{"w_cov": 5.0}`
  - `path_wcov1`: `{"inner_mode": "path"}`
  - `path_wcov3`: `{"inner_mode": "path", "w_cov": 3.0}`
  - `path_wcov3_move015`: `{"inner_mode": "path", "w_cov": 3.0, "lambda_move": 0.15}`
  - `nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
path_wcov3_move015 | 10.00 | 0.5299 | 0.4864 | 0.4970 | 0.0366 | 10.47 | 2.2369 | 9.7870 | 20.96 | 0.0000
mif_wcov5 | 10.00 | 0.5083 | 0.4690 | 0.4682 | 0.0362 | 8.7149 | 2.4489 | 9.1120 | 15.72 | 0.0000
path_wcov3 | 10.00 | 0.5081 | 0.4679 | 0.4746 | 0.0359 | 7.7418 | 1.3046 | 8.7837 | 22.02 | 0.0000
nbv | 7.5000 | 0.4744 | 0.4356 | 0.3856 | 0.0316 | 8.7813 | 5.1031 | 7.3563 | 16.81 | 0.0000
mif_wcov3 | 10.00 | 0.4457 | 0.4199 | 0.4042 | 0.0350 | 5.5332 | 1.1480 | 7.4570 | 20.79 | 0.0000
path_wcov1 | 10.00 | 0.4421 | 0.4052 | 0.3906 | 0.0366 | 5.9219 | 1.1115 | 7.7090 | 24.83 | 0.0000

## Round 07 -- Adopt path inner + w_cov=3 default; inner_iters 25->16 and checkpoints 6->5 for speed; tune outer lambda_move and lambda_smooth for coverage/travel/smoothness Pareto dominance

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11], max_views=10, wall=147.04s
- variants/params:
  - `mif_default`: `{}`
  - `move020`: `{"lambda_move": 0.2}`
  - `move050`: `{"lambda_move": 0.5}`
  - `smooth020`: `{"lambda_smooth": 0.2}`
  - `cov4_move025`: `{"w_cov": 4.0, "lambda_move": 0.25}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
move020 | 10.00 | 0.5231 | 0.4763 | 0.4816 | 0.0355 | 8.2462 | 1.4721 | 8.9200 | 6.4737 | 0.0000
cov4_move025 | 10.00 | 0.5112 | 0.4624 | 0.4592 | 0.0368 | 7.8135 | 1.5015 | 8.6675 | 6.1438 | 0.0000
move050 | 10.00 | 0.4827 | 0.4550 | 0.4510 | 0.0327 | 5.9131 | 0.8538 | 7.7633 | 7.6228 | 0.0000
smooth020 | 10.00 | 0.4627 | 0.4370 | 0.4414 | 0.0314 | 6.0230 | 0.7071 | 7.8647 | 7.7453 | 0.0000
mif_default | 10.00 | 0.4661 | 0.4263 | 0.4140 | 0.0350 | 6.3147 | 0.9517 | 8.0145 | 8.5749 | 0.0000

## Round 08 -- Metrology fusion -> GUM inverse-variance weighting (shared across all methods); planner precision-weighted effective gain prec_weight sweep on top of lambda_move=0.20 path planner

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11], max_views=10, wall=179.49s
- variants/params:
  - `r08_base`: `{"lambda_move": 0.2}`
  - `prec_w03`: `{"lambda_move": 0.2, "prec_weight": 0.3}`
  - `prec_w06`: `{"lambda_move": 0.2, "prec_weight": 0.6}`
  - `prec_w06_move03`: `{"lambda_move": 0.3, "prec_weight": 0.6}`
  - `prec_w10`: `{"lambda_move": 0.2, "prec_weight": 1.0}`
  - `nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `visibility_cone`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
prec_w06 | 10.00 | 0.5253 | 0.4788 | 0.4810 | 0.0341 | 8.4313 | 1.4599 | 8.8102 | 7.0757 | 0.0000
r08_base | 10.00 | 0.5231 | 0.4763 | 0.4816 | 0.0351 | 8.2462 | 1.4721 | 8.9200 | 8.6165 | 0.0000
prec_w03 | 10.00 | 0.5160 | 0.4717 | 0.4734 | 0.0342 | 8.1600 | 1.4224 | 8.6768 | 7.4453 | 0.0000
prec_w10 | 10.00 | 0.4817 | 0.4392 | 0.4370 | 0.0320 | 6.2184 | 1.1223 | 7.7440 | 7.0492 | 0.0000
nbv | 7.5000 | 0.4744 | 0.4356 | 0.3856 | 0.0314 | 8.7813 | 5.1031 | 7.3563 | 6.3158 | 0.0000
prec_w06_move03 | 10.00 | 0.4737 | 0.4336 | 0.4196 | 0.0338 | 6.7191 | 1.2228 | 8.1832 | 7.6615 | 0.0000
visibility_cone | 7.7500 | 0.4297 | 0.3916 | 0.3636 | 0.0349 | 8.9128 | 4.2028 | 8.0610 | 0.4906 | 0.0000

## Round 09 -- Module ablation matrix at candidate default (lambda_move=0.20, prec_weight=0.45, path inner, w_cov=3): closed_loop, GS prior, manifold inner, path vs j_only inner, measurement vs task_only field

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11], max_views=10, wall=194.58s
- variants/params:
  - `mif_default`: `{}`
  - `mif_no_loop`: `{"closed_loop": false}`
  - `mif_no_gs`: `{"use_gs_prior": false}`
  - `mif_no_loop_no_gs`: `{"closed_loop": false, "use_gs_prior": false}`
  - `mif_no_manifold`: `{"optimize_on_manifold": false}`
  - `mif_j_only_inner`: `{"inner_mode": "j_only"}`
  - `mif_task_only_field`: `{"field_mode": "task_only"}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
mif_default | 10.00 | 0.5218 | 0.4765 | 0.4784 | 0.0341 | 8.2320 | 1.4643 | 8.7148 | 8.8201 | 0.0000
mif_no_gs | 10.00 | 0.4939 | 0.4449 | 0.4376 | 0.0369 | 7.1676 | 1.3097 | 8.0895 | 7.4893 | 0.0000
mif_j_only_inner | 10.00 | 0.4861 | 0.4414 | 0.4368 | 0.0369 | 7.6331 | 1.6324 | 8.4760 | 7.7927 | 0.0000
mif_no_manifold | 10.00 | 0.4759 | 0.4386 | 0.4340 | 0.0350 | 7.0829 | 1.1174 | 8.1587 | 3.8637 | 0.0000
mif_no_loop | 10.00 | 0.4388 | 0.4106 | 0.3552 | 0.0303 | 5.2147 | 0.9008 | 7.0263 | 7.8617 | 0.0000
mif_task_only_field | 10.00 | 0.3600 | 0.3132 | 0.2384 | 0.0380 | 6.0827 | 1.2543 | 7.3235 | 6.1757 | 0.0000
mif_no_loop_no_gs | 10.00 | 0.2919 | 0.2902 | 0.2050 | 0.0182 | 1.0013 | 0.0725 | 3.8605 | 6.3668 | 0.0000

## Round 10 -- Cut B post-hoc feasibility filtering vs manifold-bound planning on identical MIF field: batch post-filter (plan 10 Cartesian, drop IK/collision failures) and fill post-filter (walk down 40 Cartesian views until 10 pass IK)

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11], max_views=10, wall=256.03s
- variants/params:
  - `mif_default`: `{}`
  - `posthoc_batch`: `{"_posthoc": "batch"}`
  - `posthoc_fill`: `{"_posthoc": "fill"}`
  - `nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `visibility_cone`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
posthoc_fill | 10.00 | 0.5645 | 0.5280 | 0.5554 | 0.0321 | 19.98 | 18.39 | 13.46 | 18.51 | 0.0000
posthoc_batch | 8.0000 | 0.5352 | 0.4915 | 0.4954 | 0.0345 | 15.69 | 18.46 | 10.66 | 4.9701 | 0.0000
mif_default | 10.00 | 0.5218 | 0.4765 | 0.4784 | 0.0341 | 8.2320 | 1.4643 | 8.7148 | 21.17 | 0.0000
nbv | 7.5000 | 0.4744 | 0.4356 | 0.3856 | 0.0314 | 8.7813 | 5.1031 | 7.3563 | 17.93 | 0.0000
visibility_cone | 7.7500 | 0.4297 | 0.3916 | 0.3636 | 0.0349 | 8.9128 | 4.2028 | 8.0610 | 1.0905 | 0.0000

## Round 11 -- Cold-cache timing isolation (clear shared IK/feasibility caches per run); closed-loop feedback source ablation: model-probability vs observed-reconstruction belief vs hybrid, and noise-perturbed points for GS prior

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11], max_views=10, wall=570.36s
- variants/params:
  - `mif_default`: `{}`
  - `fb_obs`: `{"feedback_source": "observed"}`
  - `fb_hybrid`: `{"feedback_source": "hybrid"}`
  - `fb_model_noisygs`: `{"gs_noisy_obs": true}`
  - `fb_obs_noisygs`: `{"feedback_source": "observed", "gs_noisy_obs": true}`
  - `nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `visibility_cone`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
mif_default | 10.00 | 0.5218 | 0.4765 | 0.4784 | 0.0341 | 8.2320 | 1.4643 | 8.7148 | 17.68 | 0.0000
fb_model_noisygs | 10.00 | 0.5196 | 0.4739 | 0.4780 | 0.0346 | 8.7525 | 1.8826 | 8.9320 | 22.13 | 0.0000
fb_obs | 10.00 | 0.5044 | 0.4650 | 0.4654 | 0.0340 | 6.8414 | 1.1856 | 8.1035 | 17.50 | 0.0000
fb_obs_noisygs | 10.00 | 0.4873 | 0.4540 | 0.4574 | 0.0339 | 7.9455 | 1.6247 | 8.6497 | 21.48 | 0.0000
fb_hybrid | 10.00 | 0.4875 | 0.4375 | 0.4382 | 0.0359 | 7.7478 | 1.6035 | 8.6330 | 22.46 | 0.0000
nbv | 7.5000 | 0.4744 | 0.4356 | 0.3856 | 0.0314 | 8.7813 | 5.1031 | 7.3563 | 20.32 | 0.0000
visibility_cone | 7.7500 | 0.4297 | 0.3916 | 0.3636 | 0.0349 | 8.9128 | 4.2028 | 8.0610 | 20.55 | 0.0000

## Round 12 -- Pure efficiency optimisation (manual cross products in FK/Jacobian, batched PCA eigendecomposition for GS prior, remove array repeat in field gradient); cold-cache fairness: identical default metrics to Round 11, all 7 baselines timed cold

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11], max_views=10, wall=340.73s
- variants/params:
  - `mif_default`: `{}`
  - `mif_no_manifold`: `{"optimize_on_manifold": false}`
  - `mif_no_loop`: `{"closed_loop": false}`
  - `mif_task_only_field`: `{"field_mode": "task_only"}`
  - `normal_raster`: `{"spacing_mm": 18.0}`
  - `visibility_cone`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `gs_nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98, "top_k": 24, "render_width": 96, "render_height": 64}`
  - `feature_fmq`: `{"spacing_mm": 14.0, "max_views": 10}`
  - `degeneracy_nbv`: `{"spacing_mm": 14.0, "max_views": 10, "max_candidates": 120}`
  - `gain_frontier`: `{"spacing_mm": 14.0, "max_views": 10}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
mif_default | 10.00 | 0.5269 | 0.4803 | 0.4826 | 0.0342 | 8.2382 | 1.4646 | 8.7248 | 12.47 | 0.0000
mif_no_manifold | 10.00 | 0.4759 | 0.4386 | 0.4340 | 0.0350 | 7.0829 | 1.1174 | 8.1587 | 4.1680 | 0.0000
nbv | 7.5000 | 0.4744 | 0.4356 | 0.3856 | 0.0314 | 8.7813 | 5.1031 | 7.3563 | 8.2219 | 0.0000
mif_no_loop | 10.00 | 0.4388 | 0.4106 | 0.3552 | 0.0303 | 5.2147 | 0.9008 | 7.0263 | 10.77 | 0.0000
degeneracy_nbv | 7.7500 | 0.4682 | 0.4079 | 0.4050 | 0.0417 | 8.1726 | 4.5267 | 7.5183 | 2.2343 | 0.0000
visibility_cone | 7.7500 | 0.4297 | 0.3916 | 0.3636 | 0.0349 | 8.9128 | 4.2028 | 8.0610 | 8.2073 | 0.0000
feature_fmq | 6.5000 | 0.4333 | 0.3903 | 0.3550 | 0.0348 | 7.6480 | 5.7455 | 6.5205 | 2.8806 | 0.0000
mif_task_only_field | 10.00 | 0.3600 | 0.3132 | 0.2384 | 0.0380 | 6.0827 | 1.2543 | 7.3235 | 8.2992 | 0.0000
gain_frontier | 7.5000 | 0.3125 | 0.2812 | 0.2724 | 0.0352 | 11.89 | 12.35 | 8.9883 | 8.3449 | 0.0000
gs_nbv | 4.2500 | 0.2831 | 0.2713 | 0.1814 | 0.0234 | 0.3303 | 0.0143 | 1.7472 | 11.21 | 0.0000
normal_raster | 10.00 | 0.2107 | 0.2083 | 0.1360 | 0.0198 | 1.7705 | 0.3161 | 4.7960 | 7.9060 | 0.0000

## Round 13 -- Cut C albedo model-mismatch benchmark (true rho spatially varying 0.20-0.98 with dark patch, unknown to planner predictive prior rho=0.85): closed-loop feedback source (model vs observed vs hybrid) vs open-loop (no_loop_no_gs) and NBV/visibility_cone baselines evaluated under identical true rho

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11], max_views=10, wall=339.28s
- variants/params:
  - `mif_default`: `{}`
  - `fb_obs`: `{"feedback_source": "observed"}`
  - `fb_hybrid`: `{"feedback_source": "hybrid"}`
  - `mif_no_loop_no_gs`: `{"closed_loop": false, "use_gs_prior": false}`
  - `mif_no_loop`: `{"closed_loop": false}`
  - `mif_no_gs`: `{"use_gs_prior": false}`
  - `nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `visibility_cone`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
fb_obs | 10.00 | 0.5018 | 0.4640 | 0.4450 | 0.0406 | 7.6198 | 1.5118 | 8.4578 | 11.20 | 0.0000
mif_default | 10.00 | 0.5164 | 0.4595 | 0.4574 | 0.0434 | 7.9925 | 1.4048 | 8.6530 | 10.54 | 0.0000
fb_hybrid | 10.00 | 0.5132 | 0.4468 | 0.4498 | 0.0458 | 7.8898 | 1.4550 | 8.5460 | 12.75 | 0.0000
mif_no_gs | 10.00 | 0.4939 | 0.4359 | 0.4298 | 0.0456 | 7.1676 | 1.3097 | 8.0895 | 13.43 | 0.0000
nbv | 7.5000 | 0.4744 | 0.4296 | 0.3790 | 0.0390 | 8.7813 | 5.1031 | 7.3563 | 6.1508 | 0.0000
mif_no_loop | 10.00 | 0.4598 | 0.4269 | 0.3674 | 0.0389 | 5.4712 | 0.7620 | 7.3265 | 12.91 | 0.0000
visibility_cone | 7.7500 | 0.4297 | 0.3843 | 0.3584 | 0.0441 | 8.9128 | 4.2028 | 8.0610 | 4.7593 | 0.0000
mif_no_loop_no_gs | 10.00 | 0.2919 | 0.2900 | 0.2050 | 0.0226 | 1.0013 | 0.0725 | 3.8605 | 12.49 | 0.0000

## Round 14 -- Gaussian prior and feedback hyperparameter sweep on nominal suite: gs_bandwidth_mm in {25,45,65}, gs_gamma in {0.5,1.0,2.0}, cov_gamma in {1.0,1.4}

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11], max_views=10, wall=128.72s
- variants/params:
  - `mif_default`: `{}`
  - `gs_bw25`: `{"gs_bandwidth_mm": 25.0}`
  - `gs_bw65`: `{"gs_bandwidth_mm": 65.0}`
  - `gs_g20`: `{"gs_gamma": 2.0}`
  - `gs_g05`: `{"gs_gamma": 0.5}`
  - `cov_g14`: `{"cov_gamma": 1.4}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
mif_default | 10.00 | 0.5269 | 0.4803 | 0.4826 | 0.0342 | 8.2382 | 1.4646 | 8.7248 | 5.2626 | 0.0000
cov_g14 | 10.00 | 0.5239 | 0.4778 | 0.4906 | 0.0355 | 7.9257 | 1.5311 | 8.6730 | 5.2488 | 0.0000
gs_g20 | 10.00 | 0.4967 | 0.4539 | 0.4570 | 0.0350 | 8.1399 | 1.6606 | 8.8610 | 5.3919 | 0.0000
gs_g05 | 10.00 | 0.4975 | 0.4487 | 0.4510 | 0.0366 | 6.8502 | 1.0633 | 8.1650 | 5.3223 | 0.0000
gs_bw25 | 10.00 | 0.5033 | 0.4464 | 0.4542 | 0.0366 | 8.2110 | 1.5893 | 8.7922 | 5.3346 | 0.0000
gs_bw65 | 10.00 | 0.4889 | 0.4340 | 0.4286 | 0.0357 | 7.3754 | 1.4933 | 8.1067 | 5.3893 | 0.0000

## Round 15 -- MIF smooth-response steepness and field-vs-sensor incidence threshold mismatch: k_inc {8,30} (default 18), k_dof {0.02,0.12} (default 0.05), planner field max_incidence_deg {38,52} vs physical 45 deg

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11], max_views=10, wall=125.59s
- variants/params:
  - `k_inc_08`: `{"k_inc": 8.0}`
  - `k_inc_30`: `{"k_inc": 30.0}`
  - `k_dof_002`: `{"k_dof": 0.02}`
  - `k_dof_012`: `{"k_dof": 0.12}`
  - `fld_inc_38`: `{"max_incidence_deg": 38.0}`
  - `fld_inc_52`: `{"max_incidence_deg": 52.0}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
k_inc_08 | 10.00 | 0.5286 | 0.4777 | 0.4992 | 0.0373 | 8.5385 | 1.4899 | 9.1345 | 5.1305 | 0.0000
fld_inc_52 | 10.00 | 0.5245 | 0.4688 | 0.4788 | 0.0370 | 7.9291 | 1.6159 | 8.8980 | 5.1585 | 0.0000
k_dof_012 | 10.00 | 0.5107 | 0.4447 | 0.4574 | 0.0388 | 7.1966 | 1.2674 | 8.3893 | 5.1872 | 0.0000
fld_inc_38 | 10.00 | 0.4934 | 0.4401 | 0.4458 | 0.0352 | 7.2717 | 1.2973 | 8.3972 | 5.1577 | 0.0000
k_inc_30 | 10.00 | 0.4472 | 0.4104 | 0.4050 | 0.0340 | 6.4004 | 1.2087 | 7.6895 | 5.3978 | 0.0000
k_dof_002 | 10.00 | 0.4346 | 0.3886 | 0.3848 | 0.0366 | 5.8848 | 1.0969 | 7.4227 | 5.1387 | 0.0000

## Round 16 -- Cross-part generalisation with frozen params on expanded 6-part suite (add fanuc link_1 and link_3) vs all 7 cold-timed baselines, 2 independent metrology draw seeds (plan once, multi-seed evaluation)

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part', 'link_1', 'link_3'], draw seeds=[11, 23], max_views=10, wall=155.03s
- variants/params:
  - `mif_default`: `{}`
  - `normal_raster`: `{"spacing_mm": 18.0}`
  - `visibility_cone`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `gs_nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98, "top_k": 24, "render_width": 96, "render_height": 64}`
  - `feature_fmq`: `{"spacing_mm": 14.0, "max_views": 10}`
  - `degeneracy_nbv`: `{"spacing_mm": 14.0, "max_views": 10, "max_candidates": 120}`
  - `gain_frontier`: `{"spacing_mm": 14.0, "max_views": 10}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
mif_default | 10.00 | 0.5770 | 0.5236 | 0.5043 | 0.0351 | 7.9993 | 1.4881 | 8.7240 | 5.2777 | 0.0000
nbv | 8.3333 | 0.5490 | 0.5065 | 0.4585 | 0.0330 | 11.10 | 8.1709 | 8.8405 | 3.4957 | 0.0000
degeneracy_nbv | 8.5000 | 0.5184 | 0.4629 | 0.4452 | 0.0396 | 9.5883 | 5.6804 | 8.6543 | 0.7281 | 0.0000
visibility_cone | 7.8333 | 0.4716 | 0.4326 | 0.4131 | 0.0359 | 10.39 | 8.4331 | 8.6377 | 3.4690 | 0.0000
feature_fmq | 6.3333 | 0.4636 | 0.4135 | 0.3662 | 0.0369 | 7.6357 | 6.9099 | 6.4007 | 1.0038 | 0.0000
gain_frontier | 8.0000 | 0.4128 | 0.3704 | 0.3687 | 0.0366 | 13.53 | 17.06 | 9.9450 | 3.4897 | 0.0000
gs_nbv | 4.8333 | 0.2848 | 0.2721 | 0.2028 | 0.0271 | 1.2880 | 0.1718 | 2.6302 | 4.5850 | 0.0000
normal_raster | 10.00 | 0.1984 | 0.1961 | 0.1419 | 0.0221 | 1.6281 | 0.2211 | 4.8010 | 3.5760 | 0.0000

## Round 17 -- Cross-arm generalisation on AUBO i5 (placement x=430, table z=40; frozen planner params), 2 draw seeds vs all 7 baselines

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11, 23], max_views=10, wall=200.91s
- variants/params:
  - `mif_default`: `{}`
  - `normal_raster`: `{"spacing_mm": 18.0}`
  - `visibility_cone`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `gs_nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98, "top_k": 24, "render_width": 96, "render_height": 64}`
  - `feature_fmq`: `{"spacing_mm": 14.0, "max_views": 10}`
  - `degeneracy_nbv`: `{"spacing_mm": 14.0, "max_views": 10, "max_candidates": 120}`
  - `gain_frontier`: `{"spacing_mm": 14.0, "max_views": 10}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
degeneracy_nbv | 8.5000 | 0.4520 | 0.4135 | 0.3893 | 0.0359 | 14.64 | 20.91 | 11.05 | 1.8007 | 0.0000
nbv | 7.5000 | 0.4388 | 0.4110 | 0.3543 | 0.0301 | 10.87 | 9.7367 | 8.7885 | 7.9625 | 0.0000
mif_default | 10.00 | 0.3936 | 0.3762 | 0.3517 | 0.0313 | 6.2017 | 2.3453 | 7.3608 | 6.7869 | 0.0000
visibility_cone | 6.7500 | 0.3953 | 0.3687 | 0.2940 | 0.0308 | 8.8259 | 7.7333 | 7.5403 | 7.9390 | 0.0000
gain_frontier | 6.7500 | 0.3838 | 0.3549 | 0.3005 | 0.0331 | 8.0830 | 7.5718 | 6.9345 | 7.9122 | 0.0000
feature_fmq | 3.5000 | 0.3356 | 0.2993 | 0.2293 | 0.0375 | 3.4448 | 1.2577 | 3.1585 | 2.7565 | 0.0000
gs_nbv | 5.5000 | 0.2853 | 0.2765 | 0.1857 | 0.0214 | 0.5952 | 0.0271 | 2.4930 | 9.5019 | 0.0000
normal_raster | 10.00 | 0.2168 | 0.2140 | 0.1491 | 0.0209 | 1.6484 | 0.1060 | 4.9600 | 5.3591 | 0.0000

## Round 18 -- Cross-arm generalisation on AUBO i7 (placement x=460, table z=40; frozen planner params), 2 draw seeds vs all 7 baselines

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11, 23], max_views=10, wall=268.18s
- variants/params:
  - `mif_default`: `{}`
  - `normal_raster`: `{"spacing_mm": 18.0}`
  - `visibility_cone`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `gs_nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98, "top_k": 24, "render_width": 96, "render_height": 64}`
  - `feature_fmq`: `{"spacing_mm": 14.0, "max_views": 10}`
  - `degeneracy_nbv`: `{"spacing_mm": 14.0, "max_views": 10, "max_candidates": 120}`
  - `gain_frontier`: `{"spacing_mm": 14.0, "max_views": 10}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
mif_default | 10.00 | 0.4400 | 0.4079 | 0.3831 | 0.0333 | 10.77 | 3.6950 | 10.15 | 7.2895 | 0.0000
feature_fmq | 4.5000 | 0.3427 | 0.3076 | 0.2308 | 0.0342 | 5.1083 | 3.4132 | 4.5140 | 3.3791 | 0.0000
nbv | 6.0000 | 0.3051 | 0.2817 | 0.2675 | 0.0341 | 10.90 | 11.50 | 8.0805 | 11.25 | 0.0000
visibility_cone | 5.5000 | 0.2904 | 0.2691 | 0.2430 | 0.0346 | 10.62 | 17.22 | 7.1870 | 11.25 | 0.0000
gs_nbv | 6.7500 | 0.2854 | 0.2680 | 0.2453 | 0.0324 | 11.09 | 9.8075 | 8.3253 | 12.83 | 0.0000
gain_frontier | 5.7500 | 0.2898 | 0.2630 | 0.2498 | 0.0382 | 10.13 | 11.84 | 7.4465 | 11.30 | 0.0000
degeneracy_nbv | 6.0000 | 0.2587 | 0.2227 | 0.2194 | 0.0459 | 11.24 | 12.06 | 7.6692 | 2.1412 | 0.0000
normal_raster | 7.5000 | 0.1903 | 0.1798 | 0.1415 | 0.0300 | 3.1954 | 1.4264 | 4.6605 | 7.4316 | 0.0000

## Round 19 -- Cell-layout reach-envelope correction for AUBO i5 discovered in R17: workpiece bottom-centre moved from x=430 (far-side 490mm standoff beyond ~1000mm arm+tool reach -> travel collapsed to 2.7 rad on flange/bracket) to x=330 inside reach envelope, shared identically by all methods; planner params frozen

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part'], draw seeds=[11, 23], max_views=10, wall=184.13s
- variants/params:
  - `mif_default`: `{}`
  - `normal_raster`: `{"spacing_mm": 18.0}`
  - `visibility_cone`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `gs_nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98, "top_k": 24, "render_width": 96, "render_height": 64}`
  - `feature_fmq`: `{"spacing_mm": 14.0, "max_views": 10}`
  - `degeneracy_nbv`: `{"spacing_mm": 14.0, "max_views": 10, "max_candidates": 120}`
  - `gain_frontier`: `{"spacing_mm": 14.0, "max_views": 10}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
nbv | 7.5000 | 0.4441 | 0.4136 | 0.3531 | 0.0314 | 10.00 | 9.0015 | 8.4675 | 7.2545 | 0.0000
mif_default | 10.00 | 0.4168 | 0.3943 | 0.3896 | 0.0303 | 7.3868 | 2.3887 | 8.4295 | 6.3551 | 0.0000
degeneracy_nbv | 8.0000 | 0.4310 | 0.3867 | 0.3578 | 0.0400 | 8.0692 | 6.4504 | 8.2933 | 1.5709 | 0.0000
gain_frontier | 7.0000 | 0.4125 | 0.3808 | 0.3262 | 0.0330 | 6.8530 | 4.1163 | 6.6422 | 7.3204 | 0.0000
visibility_cone | 6.7500 | 0.4027 | 0.3784 | 0.3055 | 0.0303 | 6.4734 | 3.6724 | 6.3645 | 7.2158 | 0.0000
feature_fmq | 4.7500 | 0.3740 | 0.3376 | 0.2774 | 0.0345 | 6.4721 | 8.2024 | 5.3610 | 2.3416 | 0.0000
gs_nbv | 5.5000 | 0.2834 | 0.2734 | 0.1832 | 0.0222 | 0.6247 | 0.0214 | 2.5892 | 8.7567 | 0.0000
normal_raster | 9.2500 | 0.2093 | 0.2072 | 0.1321 | 0.0187 | 2.4566 | 2.8900 | 4.8498 | 5.0146 | 0.0000

## Round 20 -- FINAL MAIN BENCHMARK (frozen params): 6 parts x 5 metrology draw seeds (30 paired runs per method) for proposed MIF-ARM vs all 7 cold-timed literature/baseline planners; plan once per part, 5 independent held-out evaluations

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part', 'link_1', 'link_3'], draw seeds=[11, 23, 37, 51, 67], max_views=10, wall=157.1s
- variants/params:
  - `mif_default`: `{}`
  - `normal_raster`: `{"spacing_mm": 18.0}`
  - `visibility_cone`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98}`
  - `gs_nbv`: `{"spacing_mm": 14.0, "target_fraction": 0.98, "top_k": 24, "render_width": 96, "render_height": 64}`
  - `feature_fmq`: `{"spacing_mm": 14.0, "max_views": 10}`
  - `degeneracy_nbv`: `{"spacing_mm": 14.0, "max_views": 10, "max_candidates": 120}`
  - `gain_frontier`: `{"spacing_mm": 14.0, "max_views": 10}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
mif_default | 10.00 | 0.5770 | 0.5242 | 0.5049 | 0.0348 | 7.9993 | 1.4881 | 8.7240 | 5.3445 | 0.0000
nbv | 8.3333 | 0.5490 | 0.5089 | 0.4605 | 0.0329 | 11.10 | 8.1709 | 8.8405 | 3.4816 | 0.0000
degeneracy_nbv | 8.5000 | 0.5184 | 0.4638 | 0.4464 | 0.0392 | 9.5883 | 5.6804 | 8.6543 | 0.7394 | 0.0000
visibility_cone | 7.8333 | 0.4716 | 0.4334 | 0.4134 | 0.0357 | 10.39 | 8.4331 | 8.6377 | 3.4813 | 0.0000
feature_fmq | 6.3333 | 0.4636 | 0.4138 | 0.3672 | 0.0364 | 7.6357 | 6.9099 | 6.4007 | 1.0163 | 0.0000
gain_frontier | 8.0000 | 0.4128 | 0.3716 | 0.3714 | 0.0361 | 13.53 | 17.06 | 9.9450 | 3.4786 | 0.0000
gs_nbv | 4.8333 | 0.2848 | 0.2720 | 0.2032 | 0.0268 | 1.2880 | 0.1718 | 2.6302 | 4.6082 | 0.0000
normal_raster | 10.00 | 0.1984 | 0.1961 | 0.1417 | 0.0221 | 1.6281 | 0.2211 | 4.8010 | 3.5671 | 0.0000

## Round 21 -- FINAL FROZEN ABLATION BENCHMARK: 6 parts x 5 draw seeds, identical seeds to Round 20 for paired Wilcoxon tests; also verifies cross-process determinism of mif_default against Round 20

- suite `full`, parts=['flange', 'bracket', 'plate', 'demo_part', 'link_1', 'link_3'], draw seeds=[11, 23, 37, 51, 67], max_views=10, wall=209.97s
- variants/params:
  - `mif_default`: `{}`
  - `mif_no_manifold`: `{"optimize_on_manifold": false}`
  - `posthoc_batch`: `{"_posthoc": "batch"}`
  - `mif_task_only_field`: `{"field_mode": "task_only"}`
  - `mif_no_loop_no_gs`: `{"closed_loop": false, "use_gs_prior": false}`
  - `mif_no_loop`: `{"closed_loop": false}`
  - `mif_no_gs`: `{"use_gs_prior": false}`
  - `mif_j_only_inner`: `{"inner_mode": "j_only"}`

method | views | cov | eff_cov | feat_cov | rmse | travel | smooth | cycle_s | plan_s | infeas
---|---|---|---|---|---|---|---|---|---|---
mif_default | 10.00 | 0.5770 | 0.5242 | 0.5049 | 0.0348 | 7.9993 | 1.4881 | 8.7240 | 5.2328 | 0.0000
posthoc_batch | 7.5000 | 0.5548 | 0.5077 | 0.4797 | 0.0345 | 14.43 | 17.20 | 9.9138 | 1.9285 | 0.0000
mif_j_only_inner | 10.00 | 0.5532 | 0.5058 | 0.4786 | 0.0357 | 8.3683 | 1.8676 | 8.8863 | 5.0726 | 0.0000
mif_no_loop | 10.00 | 0.5303 | 0.4949 | 0.4188 | 0.0310 | 6.9470 | 1.3693 | 7.9900 | 5.5105 | 0.0000
mif_no_gs | 10.00 | 0.5381 | 0.4920 | 0.4648 | 0.0352 | 7.1959 | 1.3296 | 8.2035 | 5.3893 | 0.0000
mif_no_manifold | 10.00 | 0.4806 | 0.4501 | 0.4416 | 0.0317 | 7.6653 | 1.2894 | 8.5017 | 2.0129 | 0.0000
mif_task_only_field | 10.00 | 0.3646 | 0.3171 | 0.2394 | 0.0370 | 5.9824 | 1.2295 | 7.1098 | 4.0102 | 0.0000
mif_no_loop_no_gs | 10.00 | 0.3164 | 0.3072 | 0.2277 | 0.0232 | 1.9245 | 0.2233 | 4.6578 | 5.1512 | 0.0000
