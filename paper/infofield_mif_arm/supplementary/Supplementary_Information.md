# Supplementary Information for: Coverage–travel trade-offs of measurement-aware viewpoint planning for robot-mounted structured-light inspection

This supplementary document accompanies the manuscript *Coverage–travel trade-offs of measurement-aware viewpoint planning for robot-mounted structured-light inspection: a controlled simulation study*. All values are generated programmatically from the archived simulation artefacts (`round_22.json`--`round_41.json` and per-probe error arrays under `data/rounds_v2/`), the frozen parameter file `frozen_params_v2.json` and mesh/placement metadata, so they agree numerically with the main manuscript. Development-stage mechanism comparisons use the reference preset (`mif_v2_ref`), whereas the freezing stage and all subsequent held-out experiments use the frozen configuration (`mif_arm_frozen`). Archive file names, study-round identifiers (R22--R41) and internal configuration or method keys are retained in the supplementary tables so that every value can be traced directly to the archived logs; the main text uses descriptive names. The main-text terminology 'model-based fused uncertainty' refers to the stored metric labelled `gum_std_unc_mm`, an inverse-variance fused standard uncertainty that follows GUM weighting but excludes Type B components.

## 1. Frozen configuration and integrity digests

**Table S1.** Frozen PlanParams dictionary (method `mif_arm_frozen`). Last columns compare against legacy PlanParams defaults (legacy defaults preserve the earlier prototype behaviour; the physical upgrades differ intentionally). Canonical JSON SHA-256 is listed below.

| Parameter | Frozen value | Legacy default | Differs? | Role |
|:---|:---|:---|:---|:---|
| `belief_prior_mean` | 0.55 | -1.0 |  **yes** | Grid Gaussian prior mean reflectance |
| `belief_prior_sigma` | 0.25 | 0.12 |  **yes** | Grid Gaussian prior reflectance standard deviation |
| `closed_loop` | True | True | no | PlanParams model/planner parameter |
| `coverage_state` | `posterior` | model |  **yes** | Residual coverage state (posterior / observed / model) |
| `div_mode` | `viewing_dir` | viewing_dir | no | Direction vector used in moment matrix (viewing_dir / normal) |
| `enable_self_collision` | True | False |  **yes** | Enforce non-adjacent capsule self-collision margins |
| `feedback_source` | `model` | model | no | PlanParams model/planner parameter |
| `field_mode` | `measurement` | measurement | no | PlanParams model/planner parameter |
| `flange_basis_field` | True | False |  **yes** | Align field image basis to previous flange camera y-axis |
| `fov_profile` | `rect` | circle |  **yes** | Smooth rectangular FOV gate vs legacy circle cone |
| `gs_noisy_obs` | True | False |  **yes** | Build Gaussian prior from noisy/dropout point clouds |
| `inner_checkpoints` | 7 | 5 |  **yes** | Checkpoints along inner trace re-ranked on outer score |
| `inner_iters` | 4 | 16 |  **yes** | Maximum accepted inner trust-region ascent steps |
| `inner_step_rad` | 0.03 | 0.1 |  **yes** | Inner manifold step size (rad) |
| `lambda_move` | 0.02 | 0.2 |  **yes** | PlanParams model/planner parameter |
| `lambda_move_inner` | 0.2 | 0.02 |  **yes** | Inner tether weight to previous configuration |
| `optimize_on_manifold` | True | True | no | PlanParams model/planner parameter |
| `optimize_roll` | True | False |  **yes** | Search roll offsets around optical axis |
| `pool_candidate_budget` | 420 | 360 |  **yes** | Initial IK candidate attempt budget |
| `pool_max_size` | 220 | 200 |  **yes** | Maximum verified poses retained in pool |
| `pool_mode` | `multi_shell` | legacy |  **yes** | Multi-standoff pool (legacy = normal shell) |
| `pool_standoffs_mm` | [380.0, 440.0, 500.0] | [460.0, 520.0] |  **yes** | Candidate standoff distances (mm) |
| `refine_top_k` | 4 | 5 |  **yes** | Top discrete candidates receiving manifold inner refinement |
| `segment_safe` | True | False |  **yes** | Enforce interpolated joint-segment safety |
| `segment_steps` | 11 | 6 |  **yes** | Interior interpolation points checked per segment (11 -> t=j/12) |
| `stop_at_target` | False | True |  **yes** | Enable early stopping at model target coverage (disabled by default) |
| `use_belief_rho` | True | False |  **yes** | Modulate field & gain survival by posterior expected survival |
| `use_flange_rcam` | True | False |  **yes** | Use true FK flange camera basis R_cam |
| `use_gs_prior` | True | True | no | PlanParams model/planner parameter |
| `w_cov` | 4.0 | 3.0 |  **yes** | PlanParams model/planner parameter |
| `w_div` | 0.6 | 0.0 |  **yes** | Weight of D-optimal viewing-direction log-determinant gain |
| `w_info` | 0.4 | 0.3 |  **yes** | PlanParams model/planner parameter |

*Note.* param_sha256 = 90e96b8303bb94a940e49e3448b6348995820484cc38be74c870638a2291f7b3; frozen timestamp = 2027-01-01T06:02:28.479665 (parameter freezing).

**Table S2.** SHA-256 digests of planning, physics, metrology and driver source files recorded at parameter freezing. The driver verifies `param_sha256` before every held-out study.

| Source file | SHA-256 at freeze |
|:---|:---|
| `scripts/infofield_v2_harness.py` | `06a6308712d4fb8f15f5d43ba8b1f97484a301c23d75718206264e85ab3a0778` |
| `scripts/run_infofield_v2_iterations.py` | `48ebd867034be3981d45b928c7af1d7a1cafa5cb41976ca7becf67bcbf5c7685` |
| `sim/arm_feasible.py` | `4106f3a3d277fb2df70bbe20d9e4606a83fa904b6fd28cce625496efb80d5e9c` |
| `sim/fair_baselines.py` | `b1a57d42ef9812fd3cde1125bf11dad9b3ac715311dd3b8c57748d2fd91aa1bc` |
| `sim/meas_infofield.py` | `f950508009b699c83b52eedc771a378b0c7b8923e9271c14845a8931544be330` |
| `sim/mif_arm_planner.py` | `c0907f420355de1eaa6a2bda9be48cc08d941d8ef984f5e72dd83b26260cb542` |
| `sim/scan_metrology.py` | `80d4118c9ee6b2805db9508b152af2910004fd502db4541de87b4fb20260c62a` |
| `sim/yang_nbv.py` | `db981866b1cf400c33439437bf061b5a49d2dc6cd3ab95c76666f3c23119926b` |

*Note.* Determinism replay: max |Δq| = 0.000e+00 rad, max metric diff = 0.000e+00.

**Table S3.** Physical sensor, photometric regime and kinematic audit constants used throughout the study.

| Quantity | Value | Description |
|:---|:---|:---|
| FOV (horizontal × vertical) | 38.26° × 21.94° | Smooth rectangular frustum (logistic edge) in `probe_observation` |
| DOF window (mm) | 350 – 650 | Nominal depth of field |
| Max incidence angle | 45° | Ray-to-normal angle $\theta$ |
| Working distance $d_{\mathrm{ref}}$ | 490 mm | Reference standoff for intensity & noise scaling |
| Reference reflectance $\rho_{\mathrm{nom}}$ | 0.85 | Planner prior reflectance (unknown spatial truth differs) |
| n_probes (planner) / n_reference | 3000 / 8000 | Separate surface point samples |
| Feature probe subset | Top 25% curvature rank | Normal-dispersion kNN (k=10) angle proxy, percentile=75 |
| Nominal dropout weights | (2.0, -1.2, -2.4, 1.6) | $(w_0, w_d, w_\theta, w_I)$ logistic model |
| Spatial reflectance $A_{\mathrm{dark}}, \rho_{\min}$ | 0.50, 0.20 | Dark patch depth/min clip; sinusoidal base 0.80, amplitude 0.18 |
| Stress dropout weights | (2.8, -2.0, -5.5, 5.5) | Steeper intensity/incidence sensitivity |
| Stress $A_{\mathrm{dark}}, \rho_{\min}$ | 0.65, 0.12 | Stronger low-reflectance patch |
| Noise $\sigma_0$ (nom/spat; stress) | 0.030 mm; 0.045 mm | Base range noise at reference distance and incidence |
| Bias $b_0$ (nom/spat; stress) | 0.040 mm; 0.060 mm | Oblique-incidence systematic phase bias scale |
| Segment safety check points | 11 interior ($t=j/12$) | Identical audit for MIF-ARM and all baselines |
| URDF robot models | AUBO i10 / i7 / i5 | Worktable z = 60 / 40 / 40 mm, base x = 600 / 460 / 330 mm |

## 2. Extended held-out benchmark tables

**Table S4.** Full held-out results under nominal albedo (6 held-out parts × 5 seeds = 30 runs per method, mean ± SD).

| Method | Eff. cov. | Eff/$U_{\mathrm{geom}}$ | Feat. eff. | RMSE (mm) | Fused $u_c$ (mm) | Travel (rad) | Views |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| MIF-ARM | $0.3631 \pm 0.1690$ | 0.741 | $0.2839 \pm 0.2532$ | $0.0316 \pm 0.0109$ | $0.0291 \pm 0.0096$ | $11.39 \pm 3.35$ | 10.00 |
| Greedy NBV | $0.3470 \pm 0.1400$ | 0.734 | $0.2633 \pm 0.2234$ | $0.0310 \pm 0.0061$ | $0.0287 \pm 0.0053$ | $7.63 \pm 1.82$ | 9.67 |
| Vis.-cone cover | $0.3292 \pm 0.1428$ | 0.695 | $0.2435 \pm 0.2207$ | $0.0339 \pm 0.0061$ | $0.0313 \pm 0.0050$ | $8.77 \pm 1.69$ | 9.50 |
| Degeneracy NBV | $0.3046 \pm 0.1483$ | 0.641 | $0.2210 \pm 0.1874$ | $0.0383 \pm 0.0091$ | $0.0346 \pm 0.0085$ | $11.27 \pm 5.48$ | 10.00 |
| Feature FMQ | $0.2700 \pm 0.1245$ | 0.570 | $0.2259 \pm 0.2049$ | $0.0355 \pm 0.0068$ | $0.0328 \pm 0.0051$ | $8.31 \pm 3.93$ | 6.33 |
| Gain frontier | $0.2850 \pm 0.1766$ | 0.602 | $0.1951 \pm 0.2267$ | $0.0324 \pm 0.0046$ | $0.0297 \pm 0.0038$ | $9.38 \pm 1.15$ | 9.50 |
| Normal raster | $0.3222 \pm 0.1382$ | 0.674 | $0.2467 \pm 0.2199$ | $0.0310 \pm 0.0063$ | $0.0287 \pm 0.0058$ | $8.09 \pm 1.79$ | 10.00 |
| 3DGS-splat NBV | $0.1772 \pm 0.0236$ | 0.418 | $0.1231 \pm 0.0790$ | $0.0245 \pm 0.0049$ | $0.0221 \pm 0.0030$ | $1.58 \pm 1.09$ | 6.00 |
| Yang score (full budget) | $0.3947 \pm 0.1655$ | 0.816 | $0.3067 \pm 0.2548$ | $0.0344 \pm 0.0044$ | $0.0317 \pm 0.0040$ | $17.05 \pm 4.08$ | 10.00 |
| Yang degen. NBV | $0.2897 \pm 0.0727$ | 0.647 | $0.1992 \pm 0.1275$ | $0.0404 \pm 0.0072$ | $0.0378 \pm 0.0071$ | $8.76 \pm 4.79$ | 6.33 |

**Table S5.** Full held-out results under spatial albedo (6 held-out parts × 5 seeds = 30 runs per method, mean ± SD).

| Method | Eff. cov. | Eff/$U_{\mathrm{geom}}$ | Feat. eff. | RMSE (mm) | Fused $u_c$ (mm) | Travel (rad) | Views |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| MIF-ARM | $0.3604 \pm 0.1641$ | 0.740 | $0.2810 \pm 0.2500$ | $0.0378 \pm 0.0107$ | $0.0347 \pm 0.0095$ | $11.85 \pm 2.41$ | 10.00 |
| Greedy NBV | $0.3435 \pm 0.1375$ | 0.728 | $0.2611 \pm 0.2216$ | $0.0367 \pm 0.0065$ | $0.0339 \pm 0.0054$ | $7.63 \pm 1.82$ | 9.67 |
| Vis.-cone cover | $0.3257 \pm 0.1406$ | 0.688 | $0.2408 \pm 0.2190$ | $0.0406 \pm 0.0072$ | $0.0370 \pm 0.0053$ | $8.77 \pm 1.69$ | 9.50 |
| Degeneracy NBV | $0.3010 \pm 0.1463$ | 0.635 | $0.2183 \pm 0.1853$ | $0.0455 \pm 0.0103$ | $0.0406 \pm 0.0091$ | $11.27 \pm 5.48$ | 10.00 |
| Feature FMQ | $0.2653 \pm 0.1220$ | 0.561 | $0.2219 \pm 0.2021$ | $0.0428 \pm 0.0066$ | $0.0395 \pm 0.0045$ | $8.31 \pm 3.93$ | 6.33 |
| Gain frontier | $0.2822 \pm 0.1745$ | 0.596 | $0.1933 \pm 0.2241$ | $0.0375 \pm 0.0052$ | $0.0345 \pm 0.0042$ | $9.38 \pm 1.15$ | 9.50 |
| Normal raster | $0.3189 \pm 0.1376$ | 0.667 | $0.2436 \pm 0.2184$ | $0.0367 \pm 0.0071$ | $0.0339 \pm 0.0064$ | $8.09 \pm 1.79$ | 10.00 |
| 3DGS-splat NBV | $0.1766 \pm 0.0232$ | 0.417 | $0.1227 \pm 0.0787$ | $0.0308 \pm 0.0053$ | $0.0281 \pm 0.0041$ | $1.58 \pm 1.09$ | 6.00 |
| Yang score (full budget) | $0.3902 \pm 0.1629$ | 0.808 | $0.3003 \pm 0.2504$ | $0.0396 \pm 0.0036$ | $0.0365 \pm 0.0033$ | $17.30 \pm 3.23$ | 10.00 |
| Yang degen. NBV | $0.2848 \pm 0.0705$ | 0.639 | $0.1953 \pm 0.1253$ | $0.0472 \pm 0.0095$ | $0.0435 \pm 0.0088$ | $9.57 \pm 4.98$ | 6.50 |

**Table S6.** Full held-out results under photometric stress (6 held-out parts × 5 seeds = 30 runs per method, mean ± SD).

| Method | Eff. cov. | Eff/$U_{\mathrm{geom}}$ | Feat. eff. | RMSE (mm) | Fused $u_c$ (mm) | Travel (rad) | Views |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| MIF-ARM | $0.3640 \pm 0.1835$ | 0.742 | $0.2844 \pm 0.2689$ | $0.0557 \pm 0.0156$ | $0.0499 \pm 0.0133$ | $9.93 \pm 2.70$ | 10.00 |
| Greedy NBV | $0.3490 \pm 0.1392$ | 0.743 | $0.2667 \pm 0.2265$ | $0.0573 \pm 0.0085$ | $0.0525 \pm 0.0073$ | $7.65 \pm 1.81$ | 9.67 |
| Vis.-cone cover | $0.3224 \pm 0.1275$ | 0.691 | $0.2450 \pm 0.2216$ | $0.0623 \pm 0.0087$ | $0.0560 \pm 0.0059$ | $8.76 \pm 1.69$ | 9.50 |
| Degeneracy NBV | $0.2886 \pm 0.1384$ | 0.617 | $0.2105 \pm 0.1807$ | $0.0691 \pm 0.0130$ | $0.0609 \pm 0.0114$ | $11.27 \pm 5.48$ | 10.00 |
| Feature FMQ | $0.2691 \pm 0.1245$ | 0.571 | $0.2250 \pm 0.2073$ | $0.0667 \pm 0.0072$ | $0.0607 \pm 0.0054$ | $8.31 \pm 3.93$ | 6.33 |
| Gain frontier | $0.2843 \pm 0.1717$ | 0.604 | $0.1936 \pm 0.2217$ | $0.0582 \pm 0.0078$ | $0.0530 \pm 0.0065$ | $9.37 \pm 1.15$ | 9.50 |
| Normal raster | $0.3252 \pm 0.1376$ | 0.684 | $0.2506 \pm 0.2228$ | $0.0569 \pm 0.0107$ | $0.0524 \pm 0.0098$ | $8.09 \pm 1.79$ | 10.00 |
| 3DGS-splat NBV | $0.1779 \pm 0.0234$ | 0.422 | $0.1235 \pm 0.0798$ | $0.0504 \pm 0.0089$ | $0.0453 \pm 0.0071$ | $1.58 \pm 1.09$ | 6.00 |
| Yang score (full budget) | $0.3961 \pm 0.1634$ | 0.825 | $0.3034 \pm 0.2514$ | $0.0620 \pm 0.0046$ | $0.0569 \pm 0.0047$ | $16.55 \pm 4.47$ | 10.00 |
| Yang degen. NBV | $0.2614 \pm 0.0943$ | 0.612 | $0.1738 \pm 0.1312$ | $0.0750 \pm 0.0159$ | $0.0693 \pm 0.0146$ | $7.96 \pm 4.21$ | 6.17 |

## 3. Per-workpiece coverage breakdowns on held-out parts

**Table S7.** Per-workpiece mean effective coverage on the six held-out parts under spatial regime (5 seeds per cell).

| Method | Fanuc base | Turntable | Linear rail | Battery tray | Shock tower | Car door |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| MIF-ARM | 0.6652 | 0.1676 | 0.2969 | 0.2251 | 0.4551 | 0.3523 |
| Greedy NBV | 0.5793 | 0.1897 | 0.3066 | 0.1906 | 0.4397 | 0.3553 |
| Vis.-cone cover | 0.5687 | 0.1881 | 0.2871 | 0.1764 | 0.4492 | 0.2846 |
| Degeneracy NBV | 0.5281 | 0.1836 | 0.2230 | 0.1465 | 0.4754 | 0.2494 |
| Feature FMQ | 0.5077 | 0.1446 | 0.2521 | 0.1431 | 0.2532 | 0.2911 |
| Gain frontier | 0.5832 | 0.1856 | 0.2885 | 0.0711 | 0.4207 | 0.1443 |
| Normal raster | 0.5631 | 0.1712 | 0.2516 | 0.1886 | 0.4225 | 0.3167 |
| 3DGS-splat NBV | 0.2061 | 0.1553 | 0.1683 | 0.1677 | 0.1519 | 0.2103 |
| Yang score (full budget) | 0.6642 | 0.1922 | 0.3222 | 0.2613 | 0.5408 | 0.3606 |
| Yang degen. NBV | 0.2774 | 0.1770 | 0.3222 | 0.2118 | 0.3597 | 0.3606 |

**Table S8.** Per-workpiece mean effective coverage on the six held-out parts under stress regime (5 seeds per cell).

| Method | Fanuc base | Turntable | Linear rail | Battery tray | Shock tower | Car door |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| MIF-ARM | 0.6955 | 0.1590 | 0.3064 | 0.1887 | 0.4893 | 0.3449 |
| Greedy NBV | 0.5937 | 0.1910 | 0.3145 | 0.1965 | 0.4298 | 0.3686 |
| Vis.-cone cover | 0.5364 | 0.1898 | 0.2979 | 0.1805 | 0.4347 | 0.2953 |
| Degeneracy NBV | 0.4849 | 0.1840 | 0.2184 | 0.1304 | 0.4712 | 0.2431 |
| Feature FMQ | 0.5207 | 0.1456 | 0.2606 | 0.1506 | 0.2562 | 0.2807 |
| Gain frontier | 0.5767 | 0.1871 | 0.2984 | 0.0720 | 0.4212 | 0.1502 |
| Normal raster | 0.5693 | 0.1712 | 0.2632 | 0.1935 | 0.4204 | 0.3335 |
| 3DGS-splat NBV | 0.2055 | 0.1555 | 0.1704 | 0.1707 | 0.1521 | 0.2134 |
| Yang score (full budget) | 0.6696 | 0.1919 | 0.3245 | 0.2676 | 0.5434 | 0.3795 |
| Yang degen. NBV | 0.1268 | 0.1745 | 0.3245 | 0.2147 | 0.3485 | 0.3795 |

**Table S9.** Pairwise common-mask RMSE paired comparison on held-out workpieces. For each (method, part, seed), RMSE is computed only on probes fused by BOTH MIF-ARM and that baseline. Δ = MIF-ARM minus baseline (negative favours MIF-ARM). Holm p adjusts seed-level Wilcoxon over the 9 baselines within each regime.

| Baseline | Regime | MIF cm-RMSE | Base cm-RMSE | Δ (mm) | 95% CI (mm) | Holm p |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Greedy NBV | nominal | 0.0306 | 0.0297 | +0.00086 | $[-0.00583, +0.00855]$ | 1.0000 |
| Vis.-cone cover | nominal | 0.0320 | 0.0326 | -0.00061 | $[-0.01007, +0.01058]$ | 1.0000 |
| Degeneracy NBV | nominal | 0.0312 | 0.0358 | -0.00462 | $[-0.01014, -0.00036]$ | 0.0269 |
| Feature FMQ | nominal | 0.0307 | 0.0349 | -0.00417 | $[-0.01082, +0.00394]$ | 0.1171 |
| Gain frontier | nominal | 0.0283 | 0.0308 | -0.00247 | $[-0.00745, +0.00250]$ | 0.1047 |
| Normal raster | nominal | 0.0314 | 0.0302 | +0.00121 | $[-0.00285, +0.00656]$ | 1.0000 |
| 3DGS-splat NBV | nominal | 0.0304 | 0.0244 | +0.00602 | $[-0.00196, +0.01530]$ | 0.0695 |
| Yang score (full budget) | nominal | 0.0315 | 0.0332 | -0.00169 | $[-0.00747, +0.00400]$ | 0.6318 |
| Yang degen. NBV | nominal | 0.0309 | 0.0395 | -0.00857 | $[-0.01864, +0.00148]$ | 0.0609 |
| Greedy NBV | spatial | 0.0373 | 0.0354 | +0.00192 | $[-0.00551, +0.01021]$ | 0.6075 |
| Vis.-cone cover | spatial | 0.0378 | 0.0400 | -0.00225 | $[-0.01203, +0.00754]$ | 0.9291 |
| Degeneracy NBV | spatial | 0.0376 | 0.0436 | -0.00600 | $[-0.01312, -0.00155]$ | 0.0002 |
| Feature FMQ | spatial | 0.0369 | 0.0425 | -0.00551 | $[-0.01290, +0.00413]$ | 0.1222 |
| Gain frontier | spatial | 0.0338 | 0.0359 | -0.00215 | $[-0.00789, +0.00327]$ | 0.6075 |
| Normal raster | spatial | 0.0380 | 0.0361 | +0.00189 | $[-0.00175, +0.00624]$ | 0.5472 |
| 3DGS-splat NBV | spatial | 0.0381 | 0.0305 | +0.00755 | $[-0.00109, +0.01645]$ | 0.0462 |
| Yang score (full budget) | spatial | 0.0375 | 0.0387 | -0.00126 | $[-0.00770, +0.00430]$ | 0.9291 |
| Yang degen. NBV | spatial | 0.0368 | 0.0465 | -0.00968 | $[-0.02232, +0.00054]$ | 0.1222 |
| Greedy NBV | stress | 0.0548 | 0.0553 | -0.00048 | $[-0.01272, +0.01269]$ | 1.0000 |
| Vis.-cone cover | stress | 0.0544 | 0.0604 | -0.00594 | $[-0.02167, +0.01073]$ | 0.5316 |
| Degeneracy NBV | stress | 0.0541 | 0.0665 | -0.01241 | $[-0.02381, -0.00405]$ | 0.0000 |
| Feature FMQ | stress | 0.0550 | 0.0658 | -0.01079 | $[-0.02193, +0.00325]$ | 0.0120 |
| Gain frontier | stress | 0.0487 | 0.0562 | -0.00747 | $[-0.01675, +0.00180]$ | 0.0530 |
| Normal raster | stress | 0.0560 | 0.0555 | +0.00047 | $[-0.00493, +0.00703]$ | 1.0000 |
| 3DGS-splat NBV | stress | 0.0606 | 0.0492 | +0.01145 | $[-0.00128, +0.02445]$ | 0.0142 |
| Yang score (full budget) | stress | 0.0545 | 0.0603 | -0.00581 | $[-0.01810, +0.00525]$ | 0.4763 |
| Yang degen. NBV | stress | 0.0534 | 0.0739 | -0.02047 | $[-0.04177, -0.00305]$ | 0.0083 |

**Table S10.** Extended motion, planning-time and safety audit on held-out workpieces (stress regime unless noted).

| Method | Plan (s, spat.) | Cycle (s) | Smoothness | Min clr (mm) | Station viol. | Interp fail/check |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| MIF-ARM | 27.17±0.94 | 9.54 | 2.2849 | 176.6 | 0 | 0/2970 |
| Greedy NBV | 45.33±3.88 | 8.44 | 1.9197 | 139.1 | 0 | 0/2860 |
| Vis.-cone cover | 44.23±3.31 | 9.05 | 2.3723 | 135.1 | 0 | 0/2805 |
| Degeneracy NBV | 6.29±0.71 | 10.34 | 7.4881 | 172.0 | 0 | 0/2970 |
| Feature FMQ | 12.26±4.71 | 6.78 | 4.8663 | 204.0 | 0 | 0/1760 |
| Gain frontier | 45.03±3.02 | 8.98 | 4.4750 | 118.7 | 0 | 10/2805 |
| Normal raster | 37.51±8.28 | 9.11 | 2.3330 | 173.1 | 0 | 0/2970 |
| 3DGS-splat NBV | 50.54±2.99 | 3.56 | 0.3404 | 308.4 | 0 | 0/1650 |
| Yang score (full budget) | 65.71±5.23 | 12.32 | 11.2652 | 107.1 | 0 | 0/2970 |
| Yang degen. NBV | 61.65±7.52 | 6.62 | 8.0777 | 159.4 | 0 | 0/1705 |

## 4. Development-stage study tables

**Table S11.** Development baseline landscape, mean ± SD on AUBO i10 (6 development parts × 5 seeds).

| Method | Eff. (spat.) | Feat eff. (spat.) | Eff/$U_{\mathrm{geom}}$ (spat.) | Eff. (stress) | Fused $u_c$ (stress) | Travel (spat.) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| MIF-ARM (preset) | $0.5817 \pm 0.1032$ | $0.5811 \pm 0.0723$ | $0.8183 \pm 0.0393$ | 0.6085 | 0.0486 | 12.07 |
| Greedy NBV | $0.5298 \pm 0.1150$ | $0.4762 \pm 0.1357$ | $0.7424 \pm 0.0899$ | 0.5361 | 0.0540 | 9.28 |
| Vis.-cone cover | $0.4682 \pm 0.1024$ | $0.4157 \pm 0.1314$ | $0.6616 \pm 0.1154$ | 0.4685 | 0.0562 | 8.29 |
| Degeneracy NBV | $0.4913 \pm 0.0873$ | $0.5046 \pm 0.0883$ | $0.6922 \pm 0.0501$ | 0.4837 | 0.0627 | 9.91 |
| Feature FMQ | $0.4169 \pm 0.0663$ | $0.3704 \pm 0.0983$ | $0.5907 \pm 0.0688$ | 0.4151 | 0.0627 | 7.83 |
| Gain frontier | $0.4720 \pm 0.1145$ | $0.4402 \pm 0.1414$ | $0.6592 \pm 0.0844$ | 0.4769 | 0.0585 | 9.78 |
| Normal raster | $0.4580 \pm 0.1530$ | $0.3957 \pm 0.1717$ | $0.6334 \pm 0.1299$ | 0.4583 | 0.0425 | 8.23 |
| 3DGS-splat NBV | $0.2720 \pm 0.0429$ | $0.2222 \pm 0.0645$ | $0.3906 \pm 0.0827$ | 0.2758 | 0.0408 | 2.51 |
| Yang score (full budget) | $0.5966 \pm 0.0935$ | $0.5875 \pm 0.0763$ | $0.8411 \pm 0.0237$ | 0.5988 | 0.0552 | 19.58 |
| Yang degen. NBV | $0.2776 \pm 0.1127$ | $0.2549 \pm 0.1130$ | $0.4172 \pm 0.2091$ | 0.2677 | 0.0647 | 2.64 |

**Table S12.** Full physical-consistency cumulative upgrade results on development parts under spatial albedo (5 seeds, mean ± SD).

| Variant | Eff. cov. | Feat. eff. | RMSE (mm) | Fused $u_c$ (mm) | Travel (rad) | Plan (s) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `phys_legacy` | $0.5167 \pm 0.0658$ | $0.5096 \pm 0.0469$ | $0.0400 \pm 0.0054$ | $0.0369 \pm 0.0048$ | $10.58 \pm 2.17$ | 4.4 |
| `phys_fov_rect` | $0.5094 \pm 0.0891$ | $0.4819 \pm 0.0724$ | $0.0397 \pm 0.0042$ | $0.0365 \pm 0.0038$ | $10.92 \pm 2.94$ | 4.9 |
| `phys_plus_flange_basis` | $0.5044 \pm 0.0763$ | $0.4776 \pm 0.0581$ | $0.0416 \pm 0.0033$ | $0.0382 \pm 0.0028$ | $10.77 \pm 2.46$ | 4.7 |
| `phys_plus_rcam` | $0.5345 \pm 0.0578$ | $0.5180 \pm 0.0313$ | $0.0400 \pm 0.0053$ | $0.0367 \pm 0.0046$ | $12.79 \pm 3.03$ | 4.8 |
| `phys_plus_roll` | $0.5518 \pm 0.0975$ | $0.5246 \pm 0.0756$ | $0.0411 \pm 0.0048$ | $0.0375 \pm 0.0041$ | $12.89 \pm 1.87$ | 6.1 |
| `phys_plus_safety` | $0.5528 \pm 0.0969$ | $0.5262 \pm 0.0752$ | $0.0411 \pm 0.0048$ | $0.0375 \pm 0.0041$ | $12.94 \pm 1.82$ | 9.2 |
| `phys_full_v2ref` | $0.5817 \pm 0.1032$ | $0.5811 \pm 0.0723$ | $0.0375 \pm 0.0077$ | $0.0343 \pm 0.0068$ | $12.07 \pm 2.10$ | 24.3 |

**Table S13.** Threshold and stopping sensitivity on development parts under nominal and spatial albedo (3 seeds): Yang degeneracy early-stop under gamma_obs/gamma_ov/gamma_n and weight perturbations, MIF model-target early stopping, MIF reference preset.

| Variant | Eff. (nom.) | Eff. (spat.) | Views (spat.) | Fused $u_c$ (spat.) | Travel (spat.) | Plan (s) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `mif_stop_t045` | 0.4952 | 0.4856 | 7.00 | 0.0354 | 8.15 | 23.5 |
| `mif_stop_t055` | 0.5569 | 0.5508 | 8.83 | 0.0350 | 10.57 | 26.7 |
| `mif_stop_t065` | 0.5716 | 0.5662 | 9.50 | 0.0346 | 11.37 | 27.9 |
| `yang_gn0.01` | 0.2406 | 0.2441 | 2.17 | 0.0423 | 1.75 | 44.2 |
| `yang_gn0.04` | 0.4085 | 0.4093 | 4.17 | 0.0404 | 6.09 | 47.8 |
| `yang_gobs0.001_gov0.3` | 0.2743 | 0.2775 | 2.67 | 0.0399 | 2.64 | 46.7 |
| `yang_gobs0.001_gov0.45` | 0.2743 | 0.2775 | 2.67 | 0.0399 | 2.64 | 46.7 |
| `yang_gobs0.001_gov0.6` | 0.2743 | 0.2775 | 2.67 | 0.0399 | 2.64 | 46.6 |
| `yang_gobs0.002_gov0.3` | 0.2743 | 0.2775 | 2.67 | 0.0399 | 2.64 | 46.8 |
| `yang_gobs0.002_gov0.45` | 0.2743 | 0.2775 | 2.67 | 0.0399 | 2.64 | 46.9 |
| `yang_gobs0.002_gov0.6` | 0.2743 | 0.2775 | 2.67 | 0.0399 | 2.64 | 46.8 |
| `yang_gobs0.005_gov0.3` | 0.2743 | 0.2775 | 2.67 | 0.0399 | 2.64 | 46.5 |
| `yang_gobs0.005_gov0.45` | 0.2743 | 0.2775 | 2.67 | 0.0399 | 2.64 | 46.5 |
| `yang_gobs0.005_gov0.6` | 0.2743 | 0.2775 | 2.67 | 0.0399 | 2.64 | 45.3 |
| `yang_orig_eb` | 0.2743 | 0.2775 | 2.67 | 0.0399 | 2.64 | 46.4 |
| `yangfill_eta0.25_0.6` | 0.6012 | 0.5946 | 10.00 | 0.0352 | 20.61 | 55.7 |
| `yangfill_eta0.55_0.3` | 0.6048 | 0.5967 | 10.00 | 0.0367 | 19.11 | 56.1 |
| `mif_v2_ref` | 0.5872 | 0.5820 | 10.00 | 0.0343 | 12.07 | 28.5 |

**Table S14.** Extended precision and prefix-AUC metrics for key posterior-feedback belief variants (stress regime, mean ± SD where applicable).

| Variant | Eff/$U_{\mathrm{geom}}$ (spat.) | Feat RMSE (mm) | RMSE (mm) | Prefix AUC eff | Views | Plan (s) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `cl_open_loop` | 0.757 | $0.0505 \pm 0.0165$ | $0.0507 \pm 0.0162$ | 0.4285 | 10.00 | 28.8 |
| `cl_model_nominal` | 0.826 | $0.0571 \pm 0.0083$ | $0.0556 \pm 0.0097$ | 0.4579 | 10.00 | 26.1 |
| `cl_obs_nominal` | 0.829 | $0.0575 \pm 0.0081$ | $0.0551 \pm 0.0092$ | 0.4607 | 10.00 | 26.0 |
| `belief_post_s025` | 0.818 | $0.0552 \pm 0.0072$ | $0.0530 \pm 0.0083$ | 0.4552 | 10.00 | 28.8 |

**Table S15.** Combined outer-weight, manifold inner trust-region/roll and Gaussian-prior (field-scale) sweeps on development parts (3 seeds per cell).

| Study | Variant | Eff. (spat.) | Eff. (stress) | Fused $u_c$ (stress) | Travel (stress) | Plan (s) |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| Outer weights | `j_wcov4` | 0.6003 | 0.6068 | 0.0500 | 13.28 | 26.9 |
| Outer weights | `j_wd0.4_wi0.3_lm03` | 0.5899 | 0.5928 | 0.0496 | 12.21 | 28.3 |
| Outer weights | `j_wd0.4_wi0.4_lm03` | 0.5816 | 0.5974 | 0.0488 | 11.92 | 28.7 |
| Outer weights | `j_wd0.4_wi0.5_lm03` | 0.5735 | 0.5921 | 0.0506 | 11.97 | 28.4 |
| Outer weights | `j_wd0.6_wi0.3_lm03` | 0.5936 | 0.6026 | 0.0495 | 12.82 | 28.7 |
| Outer weights | `j_wd0.6_wi0.4_lm03` | 0.5820 | 0.6084 | 0.0486 | 12.83 | 28.6 |
| Outer weights | `j_wd0.6_wi0.5_lm03` | 0.5803 | 0.5926 | 0.0498 | 13.13 | 28.4 |
| Outer weights | `j_wd0.8_wi0.3_lm03` | 0.5935 | 0.6018 | 0.0492 | 12.69 | 28.3 |
| Outer weights | `j_wd0.8_wi0.4_lm03` | 0.5969 | 0.6014 | 0.0499 | 12.89 | 27.6 |
| Outer weights | `j_wd0.8_wi0.5_lm03` | 0.5863 | 0.5978 | 0.0496 | 12.83 | 27.6 |
| Outer weights | `j_wd06_wi04_lm0.0` | 0.5823 | 0.5999 | 0.0490 | 12.99 | 27.4 |
| Outer weights | `j_wd06_wi04_lm0.015` | 0.5878 | 0.5988 | 0.0492 | 12.63 | 27.4 |
| Outer weights | `j_wd06_wi04_lm0.06` | 0.5834 | 0.5890 | 0.0505 | 11.93 | 27.1 |
| Inner trust region | `in_it3_st0.03_lmi0.15_tk4_nc7` | 0.5777 | 0.5957 | 0.0493 | 12.30 | 27.0 |
| Inner trust region | `in_it3_st0.03_lmi0.15_tk6_nc9` | 0.5862 | 0.5969 | 0.0497 | 12.43 | 29.3 |
| Inner trust region | `in_it3_st0.03_lmi0.3_tk4_nc7` | 0.5808 | 0.5994 | 0.0481 | 12.26 | 27.2 |
| Inner trust region | `in_it3_st0.03_lmi0.3_tk6_nc9` | 0.5873 | 0.5970 | 0.0481 | 12.23 | 29.2 |
| Inner trust region | `in_it4_st0.03_lmi0.15_tk4_nc7` | 0.5827 | 0.6012 | 0.0489 | 12.87 | 27.9 |
| Inner trust region | `in_it4_st0.03_lmi0.15_tk6_nc9` | 0.5889 | 0.5974 | 0.0489 | 12.60 | 30.9 |
| Inner trust region | `in_it4_st0.03_lmi0.3_tk4_nc7` | 0.5851 | 0.6002 | 0.0497 | 12.38 | 28.3 |
| Inner trust region | `in_it4_st0.03_lmi0.3_tk6_nc9` | 0.5835 | 0.5871 | 0.0499 | 12.41 | 30.8 |
| Inner trust region | `in_it4_st0.05_lmi0.15_tk4_nc7` | 0.5887 | 0.6064 | 0.0504 | 12.77 | 28.1 |
| Inner trust region | `in_it4_st0.05_lmi0.15_tk6_nc9` | 0.5853 | 0.5960 | 0.0492 | 12.60 | 30.5 |
| Inner trust region | `in_it4_st0.05_lmi0.3_tk4_nc7` | 0.5864 | 0.6041 | 0.0503 | 12.54 | 28.1 |
| Inner trust region | `in_it4_st0.05_lmi0.3_tk6_nc9` | 0.5890 | 0.6035 | 0.0488 | 12.65 | 29.9 |
| Inner trust region | `in_it6_st0.03_lmi0.15_tk4_nc7` | 0.5863 | 0.5988 | 0.0497 | 12.71 | 30.0 |
| Inner trust region | `in_it6_st0.03_lmi0.15_tk6_nc9` | 0.5890 | 0.5911 | 0.0499 | 12.42 | 33.0 |
| Inner trust region | `in_it6_st0.03_lmi0.3_tk4_nc7` | 0.5889 | 0.5914 | 0.0506 | 12.23 | 30.1 |
| Inner trust region | `in_it6_st0.03_lmi0.3_tk6_nc9` | 0.5872 | 0.5904 | 0.0500 | 12.07 | 33.0 |
| Inner trust region | `in_om_off` | 0.5696 | 0.5896 | 0.0492 | 13.04 | 24.1 |
| Inner trust region | `in_roll_off` | 0.5779 | 0.6021 | 0.0485 | 12.80 | 24.3 |
| Inner trust region | `in_roll_wide` | 0.5848 | 0.6072 | 0.0487 | 13.08 | 26.9 |
| Gaussian prior | `field_sigma4` | 0.5797 | 0.5960 | 0.0496 | 12.70 | 28.8 |
| Gaussian prior | `field_sigma9` | 0.5765 | 0.5898 | 0.0489 | 12.23 | 28.1 |
| Gaussian prior | `gs_bw30` | 0.5783 | 0.6076 | 0.0505 | 12.87 | 28.5 |
| Gaussian prior | `gs_bw65` | 0.5870 | 0.6147 | 0.0488 | 12.78 | 28.4 |
| Gaussian prior | `gs_clean_truth` | 0.5820 | 0.6044 | 0.0486 | 12.53 | 28.0 |
| Gaussian prior | `gs_gamma05` | 0.5807 | 0.6060 | 0.0502 | 13.04 | 28.3 |
| Gaussian prior | `gs_gamma2` | 0.5822 | 0.5971 | 0.0501 | 12.40 | 28.5 |
| Gaussian prior | `gs_off` | 0.5862 | 0.6078 | 0.0497 | 12.76 | 28.3 |
| Gaussian prior | `gs_on_base` | 0.5820 | 0.6084 | 0.0486 | 12.83 | 28.7 |

**Table S16.** Cross-arm baseline comparisons (all 12 parts per arm, 5 seeds): baseline coverages and MIF-minus-baseline paired coverage difference with 95% part-cluster bootstrap CI and Holm-adjusted seed Wilcoxon p on stress coverage.

| Arm | Baseline | Eff (spat.) | Eff (stress) | Fused $u_c$ (stress) | MIF−base Δ [CI] | Holm p |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| i10 | Greedy NBV | 0.4367 | 0.4426 | 0.0532 | +0.0428 $[+0.0100, +0.0801]$ | 0.0000 |
| i10 | Vis.-cone cover | 0.3970 | 0.3955 | 0.0561 | +0.0899 $[+0.0398, +0.1489]$ | 0.0000 |
| i10 | Degeneracy NBV | 0.3961 | 0.3862 | 0.0618 | +0.0992 $[+0.0649, +0.1319]$ | 0.0000 |
| i10 | Yang score (full budget) | 0.4934 | 0.4975 | 0.0560 | -0.0121 $[-0.0330, +0.0082]$ | 0.0139 |
| i7 | Greedy NBV | 0.2998 | 0.2978 | 0.0496 | +0.0827 $[+0.0416, +0.1338]$ | 0.0000 |
| i7 | Vis.-cone cover | 0.2848 | 0.2835 | 0.0517 | +0.0970 $[+0.0560, +0.1434]$ | 0.0000 |
| i7 | Degeneracy NBV | 0.2801 | 0.2695 | 0.0610 | +0.1110 $[+0.0741, +0.1485]$ | 0.0000 |
| i7 | Yang score (full budget) | 0.3711 | 0.3643 | 0.0519 | +0.0162 $[+0.0007, +0.0354]$ | 0.0025 |
| i5 | Greedy NBV | 0.3646 | 0.3650 | 0.0496 | +0.0684 $[+0.0231, +0.1215]$ | 0.0000 |
| i5 | Vis.-cone cover | 0.3568 | 0.3598 | 0.0513 | +0.0736 $[+0.0289, +0.1229]$ | 0.0000 |
| i5 | Degeneracy NBV | 0.3637 | 0.3538 | 0.0623 | +0.0796 $[+0.0571, +0.1039]$ | 0.0000 |
| i5 | Yang score (full budget) | 0.4356 | 0.4316 | 0.0546 | +0.0018 $[-0.0193, +0.0270]$ | 0.8713 |

**Table S17.** ±20% one-at-a-time hyperparameter sensitivity on development parts (3 seeds). Δ column is stress effective coverage minus `base_candidate`.

| Perturbation | Eff (nom.) | Eff (spat.) | Eff (stress) | Δ stress | Fused $u_c$ (stress) | Travel (stress) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `base_candidate` | 0.5872 | 0.5820 | 0.6084 | +0.0000 | 0.0486 | 12.83 |
| `bp_sigma_minus20` | 0.5900 | 0.5820 | 0.6087 | +0.0003 | 0.0486 | 12.82 |
| `bp_sigma_plus20` | 0.5899 | 0.5805 | 0.6036 | -0.0049 | 0.0497 | 12.53 |
| `cov_gamma_minus20` | 0.5870 | 0.5873 | 0.6033 | -0.0051 | 0.0497 | 12.79 |
| `cov_gamma_plus20` | 0.5872 | 0.5820 | 0.6084 | +0.0000 | 0.0486 | 12.83 |
| `gs_bw_minus20` | 0.5876 | 0.5798 | 0.5926 | -0.0158 | 0.0505 | 12.46 |
| `gs_bw_plus20` | 0.5856 | 0.5858 | 0.6037 | -0.0047 | 0.0497 | 12.68 |
| `lambda_move_minus20` | 0.5878 | 0.5808 | 0.6021 | -0.0063 | 0.0492 | 12.66 |
| `lambda_move_plus20` | 0.5872 | 0.5790 | 0.6064 | -0.0020 | 0.0494 | 12.79 |
| `prec_w_minus20` | 0.5896 | 0.5859 | 0.5985 | -0.0099 | 0.0502 | 12.79 |
| `prec_w_plus20` | 0.5806 | 0.5781 | 0.6050 | -0.0034 | 0.0494 | 12.61 |
| `w_cov_minus20` | 0.5781 | 0.5673 | 0.5995 | -0.0089 | 0.0495 | 12.54 |
| `w_cov_plus20` | 0.5956 | 0.5880 | 0.6006 | -0.0078 | 0.0495 | 12.84 |
| `w_div_minus20` | 0.5814 | 0.5736 | 0.5968 | -0.0116 | 0.0500 | 12.00 |
| `w_div_plus20` | 0.5919 | 0.5923 | 0.5995 | -0.0089 | 0.0497 | 12.74 |
| `w_info_minus20` | 0.5936 | 0.5939 | 0.6045 | -0.0039 | 0.0486 | 12.63 |
| `w_info_plus20` | 0.5781 | 0.5731 | 0.5951 | -0.0134 | 0.0496 | 13.04 |

**Table S18.** Full held-out ablation matrix (6 held-out parts × 5 seeds, mean ± SD). fused $u_c$ and RMSE are on surviving fused probes and must be interpreted together with effective coverage.

| Variant | Eff. (spat.) | Eff. (stress) | Feat eff. (stress) | RMSE (mm) | Fused $u_c$ (mm) | Travel (rad) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `abl_full` | $0.3604 \pm 0.1641$ | $0.3640 \pm 0.1835$ | $0.2844 \pm 0.2689$ | $0.0557 \pm 0.0156$ | $0.0499 \pm 0.0133$ | $9.93 \pm 2.70$ |
| `abl_no_manifold_inner` | $0.3375 \pm 0.1646$ | $0.3420 \pm 0.1747$ | $0.2845 \pm 0.2700$ | $0.0539 \pm 0.0143$ | $0.0484 \pm 0.0126$ | $11.23 \pm 2.39$ |
| `abl_task_only_field` | $0.3525 \pm 0.1655$ | $0.3534 \pm 0.1762$ | $0.2828 \pm 0.2639$ | $0.0525 \pm 0.0159$ | $0.0481 \pm 0.0139$ | $9.53 \pm 3.16$ |
| `abl_no_closed_loop` | $0.3528 \pm 0.1397$ | $0.3547 \pm 0.1635$ | $0.2691 \pm 0.2393$ | $0.0542 \pm 0.0161$ | $0.0489 \pm 0.0140$ | $9.59 \pm 2.76$ |
| `abl_no_gs_prior` | $0.3533 \pm 0.1670$ | $0.3412 \pm 0.1818$ | $0.2741 \pm 0.2626$ | $0.0560 \pm 0.0203$ | $0.0493 \pm 0.0163$ | $9.65 \pm 3.19$ |
| `abl_circle_fov_field` | $0.3484 \pm 0.1576$ | $0.3486 \pm 0.1725$ | $0.2740 \pm 0.2600$ | $0.0580 \pm 0.0157$ | $0.0519 \pm 0.0141$ | $10.92 \pm 1.66$ |
| `abl_no_roll_opt` | $0.3625 \pm 0.1606$ | $0.3703 \pm 0.1803$ | $0.2941 \pm 0.2708$ | $0.0539 \pm 0.0160$ | $0.0493 \pm 0.0149$ | $10.40 \pm 3.58$ |
| `abl_no_div_diversity` | $0.3449 \pm 0.1668$ | $0.3490 \pm 0.1709$ | $0.2771 \pm 0.2496$ | $0.0574 \pm 0.0176$ | $0.0524 \pm 0.0157$ | $8.28 \pm 3.10$ |
| `abl_no_belief_nominal` | $0.3504 \pm 0.1492$ | $0.3521 \pm 0.1662$ | $0.2791 \pm 0.2492$ | $0.0575 \pm 0.0177$ | $0.0523 \pm 0.0157$ | $11.19 \pm 3.77$ |
| `abl_obs_cov_instead` | $0.3552 \pm 0.1581$ | $0.3558 \pm 0.1644$ | $0.2834 \pm 0.2487$ | $0.0586 \pm 0.0177$ | $0.0533 \pm 0.0159$ | $10.77 \pm 3.32$ |
| `abl_legacy_pool` | $0.3494 \pm 0.1627$ | $0.3586 \pm 0.1881$ | $0.2758 \pm 0.2608$ | $0.0585 \pm 0.0195$ | $0.0512 \pm 0.0151$ | $10.44 \pm 3.17$ |
| `abl_no_self_seg_safety` | $0.3623 \pm 0.1654$ | $0.3595 \pm 0.1816$ | $0.2853 \pm 0.2685$ | $0.0548 \pm 0.0164$ | $0.0490 \pm 0.0137$ | $10.28 \pm 3.44$ |

**Table S19.** Complete view-budget scaling table on held-out workpieces (3 seeds per budget and part): coverage in all three photometric regimes, stress fused uncertainty and stress travel.

| Method | K | Eff (nom.) | Eff (spat.) | Eff (stress) | Fused $u_c$ (stress) | Travel (stress) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| MIF-ARM | 4 | 0.2581 | 0.2547 | 0.2483 | 0.0539 | 3.65 |
| MIF-ARM | 6 | 0.3104 | 0.3078 | 0.2967 | 0.0526 | 5.87 |
| MIF-ARM | 8 | 0.3333 | 0.3324 | 0.3491 | 0.0515 | 8.53 |
| MIF-ARM | 10 | 0.3628 | 0.3599 | 0.3640 | 0.0500 | 9.93 |
| MIF-ARM | 12 | 0.3807 | 0.3782 | 0.3744 | 0.0484 | 11.66 |
| Greedy NBV | 4 | 0.2402 | 0.2364 | 0.2416 | 0.0590 | 3.03 |
| Greedy NBV | 6 | 0.2984 | 0.2943 | 0.3008 | 0.0574 | 5.44 |
| Greedy NBV | 8 | 0.3285 | 0.3249 | 0.3312 | 0.0548 | 6.70 |
| Greedy NBV | 10 | 0.3466 | 0.3432 | 0.3488 | 0.0524 | 7.65 |
| Greedy NBV | 12 | 0.3590 | 0.3560 | 0.3609 | 0.0507 | 9.83 |
| Vis.-cone cover | 4 | 0.1867 | 0.1840 | 0.1813 | 0.0591 | 2.96 |
| Vis.-cone cover | 6 | 0.2591 | 0.2555 | 0.2533 | 0.0579 | 4.91 |
| Vis.-cone cover | 8 | 0.3001 | 0.2969 | 0.2942 | 0.0573 | 7.36 |
| Vis.-cone cover | 10 | 0.3292 | 0.3258 | 0.3223 | 0.0560 | 8.76 |
| Vis.-cone cover | 12 | 0.3426 | 0.3393 | 0.3370 | 0.0546 | 9.33 |
| Degeneracy NBV | 4 | 0.1950 | 0.1907 | 0.1816 | 0.0723 | 4.40 |
| Degeneracy NBV | 6 | 0.2488 | 0.2442 | 0.2335 | 0.0681 | 6.78 |
| Degeneracy NBV | 8 | 0.2819 | 0.2781 | 0.2667 | 0.0638 | 8.52 |
| Degeneracy NBV | 10 | 0.3048 | 0.3012 | 0.2888 | 0.0609 | 11.27 |
| Degeneracy NBV | 12 | 0.3292 | 0.3258 | 0.3129 | 0.0602 | 13.15 |
| Normal raster | 4 | 0.2077 | 0.2044 | 0.2116 | 0.0630 | 4.36 |
| Normal raster | 6 | 0.2752 | 0.2708 | 0.2789 | 0.0616 | 6.56 |
| Normal raster | 8 | 0.2989 | 0.2957 | 0.3014 | 0.0565 | 7.38 |
| Normal raster | 10 | 0.3225 | 0.3192 | 0.3251 | 0.0524 | 8.09 |
| Normal raster | 12 | 0.3429 | 0.3400 | 0.3462 | 0.0496 | 9.27 |
| Yang score (full budget) | 4 | 0.2615 | 0.2571 | 0.2486 | 0.0682 | 5.02 |
| Yang score (full budget) | 6 | 0.3253 | 0.3261 | 0.3226 | 0.0642 | 8.55 |
| Yang score (full budget) | 8 | 0.3651 | 0.3611 | 0.3654 | 0.0588 | 12.69 |
| Yang score (full budget) | 10 | 0.3946 | 0.3905 | 0.3963 | 0.0570 | 16.55 |
| Yang score (full budget) | 12 | 0.4147 | 0.4128 | 0.4165 | 0.0549 | 20.59 |
| Yang degen. NBV | 4 | 0.2346 | 0.2307 | 0.2074 | 0.0709 | 3.96 |
| Yang degen. NBV | 6 | 0.2653 | 0.2617 | 0.2383 | 0.0706 | 5.79 |
| Yang degen. NBV | 8 | 0.2779 | 0.2726 | 0.2491 | 0.0690 | 7.09 |
| Yang degen. NBV | 10 | 0.2896 | 0.2850 | 0.2615 | 0.0692 | 7.96 |
| Yang degen. NBV | 12 | 0.2997 | 0.2959 | 0.2712 | 0.0689 | 9.10 |

## 5. Execution audit, placements and reference ceilings

**Table S20.** Per-study execution log. All cells are archived under `paper/infofield_mif_arm/data/rounds_v2/`; wall time is elapsed multiprocess wall time including planning, execution and metrology. Study identifiers and titles in this table are reproduced verbatim from the archived log for traceability; they are internal labels and are not used in the main text.

| Study ID | Study title (archived) | Rows | Bundles | Wall (s) | Errors | Frozen SHA |
|:---|:---|---:|---:|---:|---:|:---|
| R22 | R22 Physical-consistency upgrade audit (field, flange R_cam,… | 210 | 42 | 44.7 | 0 | -- |
| R23 | R23 Information-field FOV geometry and conditioning ablation | 180 | 36 | 92.8 | 0 | -- |
| R24 | R24 Candidate-pool geometry and motion-cost model study | 324 | 108 | 240.6 | 0 | -- |
| R25 | R25 Fair execution-verified baseline landscape (Round-2 prot… | 900 | 180 | 537.0 | 0 | -- |
| R26 | R26 Closed-loop feedback source and Bayesian reflectance bel… | 540 | 108 | 264.7 | 0 | -- |
| R27 | R27 D-optimal viewing-direction diversity mechanism tuning | 504 | 168 | 422.0 | 0 | -- |
| R28 | R28 Metrology metric audit and survivor-bias quantification | 630 | 126 | 391.6 | 0 | -- |
| R29 | R29 Yang degeneracy threshold and stopping-criterion sensiti… | 648 | 216 | 812.2 | 0 | -- |
| R30 | R30 Self-collision and interpolated-path safety constraint a… | 108 | 36 | 85.1 | 0 | -- |
| R31 | R31 Outer-objective joint weight refinement on DEV (stage 1) | 702 | 234 | 586.6 | 0 | -- |
| R32 | R32 Manifold inner-loop trust region and roll refinement tun… | 684 | 228 | 572.1 | 0 | -- |
| R33 | R33 Gaussian-prior confidence feedback and field-scale ablat… | 324 | 108 | 264.0 | 0 | -- |
| R34 | R34 Cross-arm placement-verified transfer on DEV (pre-freeze) | 162 | 54 | 182.6 | 0 | -- |
| R35 | R35 +/-20% one-at-a-time hyperparameter sensitivity (Yang Ta… | 918 | 306 | 750.0 | 0 | -- |
| R36 | R36 Frozen-parameter checkpoint on DEV (pre-holdout lock) | 900 | 180 | 528.8 | 0 | 90e96b8303bb… |
| R37 | R37 Strict held-out generalisation test (6 unseen parts, fro… | 900 | 180 | 621.1 | 0 | 90e96b8303bb… |
| R38 | R38 Cross-arm frozen generalisation (i10/i7/i5 with reach-ve… | 1800 | 360 | 1017.3 | 0 | 90e96b8303bb… |
| R39 | R39 Full module ablation matrix on held-out parts | 720 | 144 | 307.9 | 0 | 90e96b8303bb… |
| R40 | R40 Budget-vs-coverage-precision curves and photometric stre… | 1890 | 630 | 2138.9 | 0 | 90e96b8303bb… |
| R41 | R41 Deterministic replay, uncontended cold-timing and summar… | audit | -- | 1215.8 | 0 | -- |

**Table S21.** Reach-verified workpiece placement coordinates (mm; table z equals placement z, with x and y listed) and reference geometric visibility ceiling $U_{\mathrm{geom}}$ on AUBO i10. Development and held-out parts use the identical placement rule.

| Workpiece | Split | i10 place (x,y,z) | i7 place | i5 place | $U_{\mathrm{geom}}$ spat. | $U_{\mathrm{geom}}$ stress |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `flange` | development | (570, 0, 60) | (250, 0, 40) | (250, 0, 40) | 0.6894 | 0.6894 |
| `bracket` | development | (570, 0, 60) | (250, 0, 40) | (250, 0, 40) | 0.6321 | 0.6323 |
| `plate` | development | (570, 0, 60) | (250, 0, 40) | (190, 0, 40) | 0.6061 | 0.6061 |
| `demo_part` | development | (430, 0, 60) | (320, 0, 40) | (310, 0, 40) | 0.6496 | 0.6486 |
| `link_1` | development | (430, 0, 60) | (460, 0, 40) | (310, 0, 40) | 0.9001 | 0.9001 |
| `link_3` | development | (570, 0, 60) | (320, 0, 40) | (310, 0, 40) | 0.7718 | 0.7718 |
| `fanuc_base` | held-out | (570, 0, 60) | (320, 0, 40) | (190, 0, 40) | 0.7145 | 0.7145 |
| `turntable_220` | held-out | (570, 0, 60) | (250, 0, 40) | (190, 0, 40) | 0.1998 | 0.1998 |
| `linear_rail` | held-out | (570, 0, 60) | (250, 0, 40) | (250, 0, 40) | 0.4302 | 0.4302 |
| `battery_tray` | held-out | (570, 0, 60) | (530, 0, 40) | (370, 0, 40) | 0.5249 | 0.5109 |
| `shock_tower` | held-out | (570, 0, 60) | (320, 0, 40) | (310, 0, 40) | 0.5957 | 0.5957 |
| `car_door` | held-out | (570, 0, 60) | (250, 0, 40) | (190, 0, 40) | 0.4490 | 0.4415 |

**Table S22.** Provenance of the nine baseline configurations. Only two are reimplementations of published planners; the rest are in-house heuristics or an author-defined variant. None was tuned on held-out workpieces or under an explicit travel budget.

| Baseline | Provenance class | Source | Key settings / note |
|:---|:---|:---|:---|
| Normal raster | in-house | -- | mesh-normal samples, coverage + proximity ordering |
| Visibility-cone cover | in-house | standard greedy set cover | visibility cone per probe, 14 mm grid, target fraction 0.98 |
| Greedy NBV | in-house | -- | GSD/incidence-weighted new area minus travel cost (weight 0.02) |
| 3DGS-splat NBV | mesh-derived surrogate | Kerbl et al. 2023; Li et al. 2024 | Gaussian field rendered from CAD mesh, not trained from images |
| Feature FMQ | published-planner reimplementation | Zhang et al. 2026 (Opt. Laser Technol.) | feature clustering, cone viewpoints, greedy feature coverage, native stop |
| Degeneracy NBV | in-house heuristic | Yang, Gai & Da 2026 (IEEE TVCG) | point-to-plane Hessian conditioning over candidate subsets |
| Gain frontier | in-house heuristic | Dosi et al. 2026 | weakest-first uncovered branch, centroid aiming, gain vs travel |
| Yang degeneracy NBV | published-planner reimplementation | Yang, Gai & Da 2026 (IEEE TVCG) | Eqs. (20)–(34), native degeneracy early stopping |
| Yang score (full budget) | author-defined variant | Yang, Gai & Da 2026 (IEEE TVCG) | same score, all stopping triggers disabled, fills budget K |

## 6. Unit tests, provenance and reproduction notes

Three dedicated pytest modules guard the information-field planner, physical consistency and planning/metrology mechanisms (`tests/test_infofield_bc.py`, `tests/test_t72_infofield3d.py` and `tests/test_infofield_v2.py`, 36 tests total). In addition to analytic-vs-finite-difference gradient checks, rectangular FOV basis orthogonality, URDF forward kinematics consistency, table-clearance and singularity rejection, Bayesian posterior direction and normalisation, Yang observability/diversity formulas and segment-gate behaviour, `test_infofield_v2.py` explicitly verifies that default `PlanParams()` values reproduce the legacy planner behaviour and that a `multi_shell` pool with posterior belief and diversity enabled produces deterministic, segment-safe trajectories across two independent runs.

Yang NBV provenance statement: `sim/yang_nbv.py` was written independently from Eqs. (20)--(34) of Yang, Gai & Da, IEEE TVCG 32(12):10642–10656, 2026 (doi:10.1109/TVCG.2026.3741083). The authors' public repository (https://github.com/dancelycs/VCMB-PCR) was **not** cloned, downloaded or inspected during implementation; zero source lines were copied. All meshes and their licences are listed in main Table 1 and in the project licence review ledger (Section 16 under `docs/`). Full reproduction commands, environment variables and runtime guidance are given in `paper/infofield_mif_arm/README_REPRODUCE.md`.

## CRediT authorship contribution statement

Author contributions will be declared with the CRediT taxonomy in the final version (Conceptualization, Methodology, Software, Investigation, Validation, Formal analysis, Writing – original draft, Writing – review & editing, Supervision, Funding acquisition).

## Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Data and code availability

All simulation scripts, the SHA-256-locked frozen parameter configuration, the per-study simulation logs, numerical result files, statistical analyses and figure-generation scripts are organised in the project repository. These materials will be deposited in a public repository with an archival DOI upon acceptance, and the frozen configuration and analysis scripts are available to reviewers on request. The analysis workflow reproduces every reported number deterministically from the frozen configuration and the recorded random seeds.

## Declaration of generative AI and AI-assisted technologies in the writing process

During the preparation of this work the authors used AI-assisted software development and language tools to assist with code drafting, data processing scripts and language editing. After using these tools, the authors reviewed and edited the content as needed and take full responsibility for the content of the publication.

## Acknowledgements and funding

Funding sources and grant numbers will be listed in the final version of the manuscript.
