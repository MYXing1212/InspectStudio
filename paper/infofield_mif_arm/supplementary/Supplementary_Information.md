# Supplementary Information for: Measurement-aware information fields on the robot kinematic manifold

This supplementary document accompanies the manuscript *Measurement-aware information fields on the robot kinematic manifold: closed-loop viewpoint planning for structured-light 3D measurement*. All values are generated programmatically from `paper_stats.json`, `frozen_params.json`, `paper_extra_facts.json` and the raw round JSON files so that they match the main text exactly.

## 1. Frozen parameter tables

**Table S1.** Frozen `PlanParams` configuration of MIF-ARM.

| Parameter | Frozen value | Role |
|:---|:---|:---|
| `cand_mode` | legacy | `legacy` broad pool composition |
| `closed_loop` | True | Enable coverage/relevance belief updates |
| `coarse_pool` | 14 | Shortlist primary top-J count |
| `cone_angles_deg` | [0.0, 24.0, 40.0] | Frozen model/planner parameter |
| `cone_azimuths` | 4 | Frozen model/planner parameter |
| `cov_gamma` | 1.0 | Coverage decay exponent in relevance update |
| `degree` | 4 | Frozen model/planner parameter |
| `dof_max_mm` | 650.0 | Frozen model/planner parameter |
| `dof_min_mm` | 350.0 | Frozen model/planner parameter |
| `feedback_source` | model | Source of field-relevance coverage belief (`model`, `observed`, `hybrid`) |
| `field_mode` | measurement | Measurement quality modulation enabled (`task_only` for ablation) |
| `field_quota_frac` | 0.5 | Frozen model/planner parameter |
| `fov_h_deg` | 21.94 | Frozen model/planner parameter |
| `fov_w_deg` | 38.26 | Frozen model/planner parameter |
| `free_space_starts` | 3 | Frozen model/planner parameter |
| `gs_bandwidth_mm` | 45.0 | In-plane bandwidth of Gaussian prior kernels (mm) |
| `gs_gamma` | 1.0 | Gaussian confidence exponent in relevance update |
| `gs_max_points` | 2500 | Maximum measured points retained for Gaussian prior |
| `gs_noisy_obs` | False | Frozen model/planner parameter |
| `inner_checkpoints` | 5 | Maximum checkpoints subsampled along trace |
| `inner_iters` | 16 | Maximum accepted inner log-J ascent steps |
| `inner_mode` | path | `path` (checkpoint selection) vs `j_only` |
| `inner_step_rad` | 0.1 | Normalised inner step length in joint space (rad) |
| `joint_margin_rad` | 0.05 | Joint-limit clamping margin (rad) |
| `k_dof` | 0.05 | Frozen model/planner parameter |
| `k_fov` | 150.0 | Frozen model/planner parameter |
| `k_inc` | 18.0 | Frozen model/planner parameter |
| `lambda_move` | 0.2 | Outer squared-travel penalty weight |
| `lambda_move_inner` | 0.02 | Inner tether weight to previous configuration |
| `lambda_smooth` | 0.05 | Outer squared second-difference penalty weight |
| `max_incidence_deg` | 45.0 | Frozen model/planner parameter |
| `max_units` | 120 | Frozen model/planner parameter |
| `max_views` | 10 | Maximum number of executed views K_max |
| `nms_axis_deg` | 12.0 | Frozen model/planner parameter |
| `nms_pos_mm` | 40.0 | Frozen model/planner parameter |
| `num_sphere` | 14 | Frozen model/planner parameter |
| `num_uncovered` | 6 | Frozen model/planner parameter |
| `obs_feedback_gain` | 0.85 | Survival gain in observed coverage update O |
| `optimize_on_manifold` | True | Enable inner joint-space refinement |
| `prec_weight` | 0.45 | Precision weight blend factor p_w |
| `refine_top_k` | 5 | Number of Stage-1 candidates refined on manifold |
| `sigma_mm` | 6.0 | Frozen model/planner parameter |
| `smooth_ref_rad2` | 1.0 | Outer roughness normalising reference (rad^2) |
| `standoff_mm` | 490.0 | Nominal sensor-to-target standoff distance (mm) |
| `stop_at_target` | True | Enable model-belief early stopping |
| `target_eff_cov` | 0.85 | Internal effective coverage early-stop target |
| `travel_ref_rad2` | 4.0 | Outer travel normalising reference (rad^2) |
| `uncovered_seed_count` | 10 | Frozen model/planner parameter |
| `use_gs_prior` | True | Use flattened Gaussian point-density prior |
| `w_cov` | 3.0 | Weight of precision-weighted effective gain in outer score |
| `w_info` | 0.3 | Weight of normalised log field value in outer score |

**Table S2.** Frozen `MeasFieldParams` of the measurement-aware information field.

| Parameter | Frozen value | Role |
|:---|:---|:---|
| `dof_max_mm` | 650.0 | Frozen model/planner parameter |
| `dof_min_mm` | 350.0 | Frozen model/planner parameter |
| `fov_h_deg` | 21.94 | Frozen model/planner parameter |
| `fov_w_deg` | 38.26 | Frozen model/planner parameter |
| `k_dof` | 0.05 | Frozen model/planner parameter |
| `k_fov` | 150.0 | Frozen model/planner parameter |
| `k_inc` | 18.0 | Frozen model/planner parameter |
| `max_incidence_deg` | 45.0 | Frozen model/planner parameter |
| `mode` | measurement | Frozen model/planner parameter |
| `reflectance` | 0.85 | Frozen model/planner parameter |
| `tau0` | 3.0 | Frozen model/planner parameter |
| `tau_power` | 4.0 | Frozen model/planner parameter |

**Table S3.** Frozen `MetrologyConfig` of the independent evaluator (`table_z_mm` is set to 60 for i10 and 40 for i5/i7).

| Parameter | Frozen value | Role |
|:---|:---|:---|
| `base_sigma_mm` | 0.03 | Frozen model/planner parameter |
| `bias0_mm` | 0.04 | Frozen model/planner parameter |
| `dof_max_mm` | 650.0 | Frozen model/planner parameter |
| `dof_min_mm` | 350.0 | Frozen model/planner parameter |
| `feature_percentile` | 75.0 | Frozen model/planner parameter |
| `fov_h_deg` | 21.94 | Frozen model/planner parameter |
| `fov_w_deg` | 38.26 | Frozen model/planner parameter |
| `max_incidence_deg` | 45.0 | Frozen model/planner parameter |
| `min_survival_prob` | 0.0 | Frozen model/planner parameter |
| `occlusion_tol_mm` | 3.0 | Frozen model/planner parameter |
| `reflectance` | 0.85 | Frozen model/planner parameter |
| `rho_mode` | uniform | Frozen model/planner parameter |
| `table_z_mm` | None (set per cell) | Frozen model/planner parameter |
| `working_distance_mm` | 490.0 | Frozen model/planner parameter |

## 2. Extended benchmark tables

**Table S4.** Extended main-benchmark metrics (mean $\pm$ SD where applicable) on 30 paired runs.

| Method | MAE (mm) | P95 (mm) | Max step (rad) | Cycle (s) | Plan (s) | Mean min. clr. (mm) | Mean min. tbl. clr. (mm) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| MIF-ARM | $0.0264 \pm 0.0032$ | $0.0710 \pm 0.0084$ | $1.604 \pm 0.343$ | $8.72 \pm 0.53$ | $5.34 \pm 0.46$ | 228.8 | 28.63 |
| Greedy NBV | $0.0249 \pm 0.0019$ | $0.0665 \pm 0.0054$ | $2.859 \pm 1.661$ | $8.84 \pm 4.11$ | $3.48 \pm 2.05$ | 197.3 | 42.91 |
| Degeneracy-NBV | $0.0296 \pm 0.0029$ | $0.0793 \pm 0.0069$ | $3.077 \pm 1.049$ | $8.65 \pm 2.48$ | $0.74 \pm 0.09$ | 277.2 | 68.88 |
| Vis.-cone | $0.0273 \pm 0.0024$ | $0.0720 \pm 0.0091$ | $3.450 \pm 1.557$ | $8.64 \pm 3.86$ | $3.48 \pm 2.05$ | 220.3 | 41.27 |
| FMQ feature | $0.0279 \pm 0.0041$ | $0.0735 \pm 0.0117$ | $2.883 \pm 0.687$ | $6.40 \pm 2.72$ | $1.02 \pm 0.53$ | 274.6 | 67.36 |
| Gain-frontier | $0.0275 \pm 0.0024$ | $0.0737 \pm 0.0096$ | $4.377 \pm 2.240$ | $9.94 \pm 4.52$ | $3.48 \pm 2.06$ | 197.1 | 35.08 |
| GS-NBV | $0.0203 \pm 0.0048$ | $0.0550 \pm 0.0135$ | $0.384 \pm 0.621$ | $2.63 \pm 2.65$ | $4.61 \pm 3.01$ | 386.7 | 99.75 |
| Normal raster | $0.0156 \pm 0.0047$ | $0.0461 \pm 0.0164$ | $0.368 \pm 0.379$ | $4.80 \pm 1.23$ | $3.57 \pm 2.51$ | 362.2 | 68.22 |

**Table S5.** Per-workpiece mean effective coverage across all eight methods (5 draw seeds per cell).

| Method | Flange | Bracket | Plate | Demo | Link 1 | Link 3 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| MIF-ARM | 0.5179 | 0.5137 | 0.4291 | 0.4618 | 0.5846 | 0.6382 |
| Greedy NBV | 0.4642 | 0.5145 | 0.3375 | 0.4384 | 0.6341 | 0.6644 |
| Degeneracy-NBV | 0.3920 | 0.3598 | 0.4614 | 0.4276 | 0.5764 | 0.5655 |
| Vis.-cone | 0.4994 | 0.5030 | 0.3357 | 0.2310 | 0.3736 | 0.6575 |
| FMQ feature | 0.4093 | 0.4301 | 0.3753 | 0.3521 | 0.3927 | 0.5230 |
| Gain-frontier | 0.4209 | 0.2122 | 0.3375 | 0.1624 | 0.4663 | 0.6302 |
| GS-NBV | 0.2205 | 0.2669 | 0.3375 | 0.2622 | 0.3870 | 0.1579 |
| Normal raster | 0.1011 | 0.2757 | 0.3672 | 0.0900 | 0.1344 | 0.2079 |

**Table S6.** Per-workpiece mean feature effective coverage across all eight methods.

| Method | Flange | Bracket | Plate | Demo | Link 1 | Link 3 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| MIF-ARM | 0.4894 | 0.5458 | 0.4456 | 0.4493 | 0.5170 | 0.5822 |
| Greedy NBV | 0.4133 | 0.5454 | 0.1654 | 0.4317 | 0.5733 | 0.6338 |
| Degeneracy-NBV | 0.3680 | 0.3555 | 0.4866 | 0.4266 | 0.4523 | 0.5896 |
| Vis.-cone | 0.4325 | 0.5640 | 0.1638 | 0.2874 | 0.4221 | 0.6104 |
| FMQ feature | 0.4195 | 0.4043 | 0.2490 | 0.3600 | 0.3517 | 0.4189 |
| Gain-frontier | 0.3336 | 0.3562 | 0.1654 | 0.2488 | 0.5166 | 0.6075 |
| GS-NBV | 0.2230 | 0.1614 | 0.1654 | 0.1802 | 0.3179 | 0.1710 |
| Normal raster | 0.0806 | 0.1646 | 0.1800 | 0.1171 | 0.1136 | 0.1944 |

**Table S7.** Extended ablation and counterfactual metrics from Round 21.

| Variant | Views | MAE (mm) | P95 (mm) | Max step (rad) | Cycle (s) | Plan (s) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| mif_default | $10.00 \pm 0.00$ | 0.0264 | 0.0710 | 1.604 | $8.72 \pm 0.53$ | $5.23 \pm 0.33$ |
| posthoc_batch | $7.50 \pm 1.38$ | 0.0265 | 0.0692 | 3.211 | $9.91 \pm 2.60$ | $1.93 \pm 0.30$ |
| posthoc_fill | $10.00 \pm 0.00$ | 0.0243 | 0.0642 | 3.648 | $13.69 \pm 1.15$ | $7.34 \pm 1.05$ |
| mif_j_only_inner | $10.00 \pm 0.00$ | 0.0273 | 0.0718 | 1.750 | $8.89 \pm 0.86$ | $5.07 \pm 0.49$ |
| mif_no_loop | $10.00 \pm 0.00$ | 0.0236 | 0.0624 | 1.518 | $7.99 \pm 1.80$ | $5.51 \pm 0.46$ |
| mif_no_gs | $10.00 \pm 0.00$ | 0.0268 | 0.0709 | 1.649 | $8.20 \pm 0.80$ | $5.39 \pm 0.35$ |
| mif_no_manifold | $10.00 \pm 0.00$ | 0.0242 | 0.0642 | 1.635 | $8.50 \pm 0.83$ | $2.01 \pm 0.33$ |
| mif_task_only_field | $10.00 \pm 0.00$ | 0.0283 | 0.0746 | 1.562 | $7.11 \pm 1.90$ | $4.01 \pm 0.41$ |
| mif_no_loop_no_gs | $10.00 \pm 0.00$ | 0.0172 | 0.0469 | 0.602 | $4.66 \pm 1.65$ | $5.15 \pm 0.30$ |

## 3. Unit tests, determinism and reproduction

Two pytest modules guard the implementation (`24 passed` at submission preparation):

- `tests/test_infofield_bc.py` (12 tests): analytic MIF position/axis gradients vs. central finite differences; tangent gradient orthogonality to unit axis; `task_only` invariance to steepness parameters and relative equivalence with upstream `value_and_gradient` to 1e-8; FK sensor position and Jacobian finite-difference checks; below-table pose rejection; IK cold-start determinism; strict top-25% feature mask; below-table camera geometric unmeasurability; nominal reflectance prior separation from true dark-patch reflectance; GUM inverse-variance fusion weights and finite metrics.
- `tests/test_t72_infofield3d.py` (12 tests): upstream InfoField3D field construction, Gaussian unit scene build, analytic value/gradient regression, planner smoke-test determinism, executed-pose feasibility and table-clearance invariants, Gaussian prior confidence field behaviour and exact zeroing when `use_gs_prior=False`.

Cross-process determinism check: comparing Round 20 and the independent Round 21 rerun for `mif_default` across the same 30 `(part, seed)` keys, maximum absolute differences are `effective_coverage=0`, `feature_effective_coverage=0`, `coverage=0`, `accuracy_rmse_mm=0`, `accuracy_mae_mm=0`, `p95_error_mm=0`, `joint_travel_rad=0`, `joint_smoothness=0`, `max_joint_step_rad=0`, `cycle_time_s=0` and `view_count=0` (wall-clock `plan_time_s` excluded from determinism checks because it depends on host scheduling load).

Full reproduction commands, script locations and data provenance are documented in `paper/infofield_mif_arm/README_REPRODUCE.md`.

## CRediT authorship contribution statement

To be completed by the authors upon finalisation of author order (Conceptualization, Methodology, Software, Investigation, Validation, Formal analysis, Writing – original draft, Writing – review & editing, Supervision, Funding acquisition).

## Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Data and code availability

All simulation scripts, the frozen parameter configuration, the complete 20-round iteration logs (R00–R21), raw result JSON files, statistical analyses and figure-generation scripts are organised in the project repository on branch `research/infofield3d-measurement-nbv` (public repository URL and archival DOI to be inserted by the authors prior to submission).

## Declaration of generative AI and AI-assisted technologies in the writing process

During the preparation of this work the authors used AI-assisted software development and language tools to assist with code drafting, data processing scripts and language editing. After using these tools, the authors reviewed and edited the content as needed and take full responsibility for the content of the publication. [Authors: confirm or adapt to actual usage before submission.]

## Acknowledgements and funding

[Funding sources and grant numbers to be completed by the authors.]


# References
