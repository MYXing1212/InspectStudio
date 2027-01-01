# Coverage–travel trade-offs of measurement-aware viewpoint planning for robot-mounted structured-light inspection: a controlled simulation study

**Authors:** Author names withheld in this review draft (to be inserted at submission)  

**Affiliation:** Affiliations withheld in this review draft  

**Corresponding author:** Corresponding e-mail withheld in this review draft

**Abstract.** Robot-mounted structured-light inspection requires viewpoints that balance surface coverage, accuracy and motion cost under kinematic, collision and photometric limits, yet it is unclear how much measurement-aware viewpoint scoring adds over a strong coverage-oriented view score. This paper reports a controlled surrogate-simulation study with 12 industrial workpieces (six development, six held out), three AUBO arms, three photometric regimes and nine execution-verified baseline configurations: two reimplementations of published planners and seven in-house variants, including the full-budget Yang score obtained by disabling its early-stopping triggers. Parameters were SHA-256 locked before held-out runs. On held-out parts under photometric stress at ten views, the proposed MIF-ARM planner attains effective coverage 0.3640, below the full-budget Yang score (0.3961) and above native Yang early stopping (0.2614), and is the best method on one of six held-out parts. It reduces joint travel by about 40% (9.93 vs. 16.55 rad) and gives model-based inverse-variance fused uncertainty 0.0499 mm versus 0.0569 mm, although the paired interval includes zero. Common-mask RMSE is mixed. Of eleven held-out ablations, only the Gaussian confidence prior has a resolved coverage contribution; posterior reflectance feedback, D-optimal diversity and manifold refinement are not resolved. Coverage ordering at matched travel depends on budget. The demonstrated benefit of measurement-aware planning in this setting is therefore travel efficiency rather than higher coverage, and a surrogate study cannot establish physical metrology performance.

**Keywords:** Structured-light 3D measurement; Viewpoint planning; Information field; Robot kinematic manifold; Reflectance belief update; Measurement uncertainty

![**Graphical abstract.** MIF-ARM overview. A measurement-aware information field with smooth tangent-rectangle field-of-view support is defined on the 6-DoF robot kinematic manifold (left). Outer discrete candidate scoring and trust-region manifold refinement jointly optimise residual/posterior coverage, precision, D-optimal viewing-direction diversity and travel (centre). Executed views yield Bernoulli survival observations that can update an optional local reflectance posterior, while independent held-out reference probes evaluate coverage and model-based fused uncertainty (right).](figures/graphical_abstract_v2.png){ width=100% }

## Nomenclature

| Symbol | Meaning |
|:---|:---|
| $q \in \mathbb{R}^6$ | Six-axis robot joint configuration (rad) |
| $T_{\mathrm{flange}}(q), R_{\mathrm{flange}}(q)$ | Forward-kinematics flange pose and rotation |
| $x(q), a(q), R_{\mathrm{cam}}(q)$ | Sensor optical centre, viewing axis and 3D camera basis |
| $\rho(x)$ | True local diffuse reflectance (unknown to planner prior) |
| $I(x), \theta(x)$ | Normalised signal intensity and incidence angle (deg) |
| $p_{\mathrm{surv}}(x, q)$ | Probability that probe $x$ returns a usable depth sample |
| $J_{\mathrm{MIF}}(x, a)$ | Measurement-aware continuous information field |
| $s_{\mathrm{fov}}, s_{\mathrm{inc}}, s_{\mathrm{dof}}$ | Smooth field-of-view, incidence and depth-of-field gates |
| $\mathcal{P}_{\mathrm{exec}}$ | Multi-standoff executable verified candidate pool |
| $\mathrm{gain}_{\mathrm{eff}}$ | Precision-weighted expected new effective coverage |
| $M_{\mathrm{dir}}, \Delta \log \det$ | Viewing-direction moment matrix and D-optimal marginal gain |
| $p(\rho_i \mid y_{1:t})$ | Grid posterior over reflectance at probe $i$ after $t$ views |
| $U_{\mathrm{geom}}, E_{\mathrm{eff}}/U_{\mathrm{geom}}$ | Reference geometric coverage ceiling and normalised coverage |
| $u_c$ | Model-based inverse-variance fused standard uncertainty per probe (mm) |
| $w_{\mathrm{cov}}, w_{\mathrm{info}}, w_{\mathrm{div}}$ | Coverage, field-value and diversity weights |
| $\lambda_{\mathrm{move}}, \lambda_{\mathrm{smooth}}$ | Joint-motion and acceleration penalty coefficients |
| $C_{\mathrm{move}}, C_{\mathrm{smooth}}$ | Joint-space motion and finite-difference acceleration costs |
| $N_{\mathrm{pool}}, N_p, N_{\mathrm{ref}}$ | Candidate-pool cap, planner probes and evaluator probes |
| $\sigma_{i,q}, b_{i,q}$ | Per-observation noise standard deviation and normal bias (mm) |
| $E_{\mathrm{RMSE}}$ | Surviving-probe root-mean-square surface error (mm) |
| $\mathcal{F}$ | High-curvature feature probe mask |
| $K$ | Maximum view budget |

## 1. Introduction

### 1.1 Industrial measurement viewpoint planning versus registration-oriented view selection

Structured-light fringe-projection scanning is widely used for non-contact dimensional inspection of machined, stamped and cast industrial components because of its non-destructive operation and dense point-cloud output [1,2,3,4,5]. Across these systems, pattern codification and phase recovery determine single-view accuracy [6,7], whereas the placement and number of views determine what fraction of the part is measured at all. Mounting the scanner on a six-axis robot arm decouples measurement poses from part fixturing, but turns data acquisition into a constrained sequential decision problem: each candidate sensor pose must be reachable without collision with the workpiece, table or robot body, respect incidence and depth-of-field (DOF) limits, avoid kinematic singularities and view baselines, and deliver complete, accurate surface geometry within a bounded number of scans [8,9,10,11,12,13]. Registration and camera-calibration pipelines provide the geometric substrate for these decisions [14,15]. Unlike scene reconstruction benchmarks that reward photometric novelty, dimensional metrology is judged by traceable surface coverage and by measurement error and uncertainty on surfaces that were actually measured.

A recurrent source of mismatch in robotic viewpoint planning is the objective used to decide *when to stop* and *what to count as useful information*. Yang, Gai and Da [16] recently proposed a visibility-constrained model-based point-cloud registration pipeline with a degeneracy-aware next-best-view (NBV) mechanism for robotic manipulation. Their NBV criterion constructs a point-to-point registration Hessian on a CAD model, monitors its minimum eigenvalue and information-matrix conditioning together with observation coverage and viewing overlap, and terminates view acquisition as soon as the model alignment becomes well conditioned. This is an appropriate stopping rule for pose estimation and grasping, where six degrees of freedom of object pose suffice. Dimensional inspection, however, has a different success condition: a thin flange or shaft housing can exhibit a non-degenerate point-to-plane registration Hessian after two or three views on one side while the remaining 40--60% of its area remains unmeasured. Our experiments quantify this objective mismatch directly (Sections 6.1 and 6.4) and compare against both Yang's native early-stopping criterion and a budget-filled version that reuses their observation-information score without their stopping rule.

### 1.2 Related work

This review is selective rather than systematic: it concentrates on model-based view planning for dimensional inspection, structured-light sensing and uncertainty models, and active perception or next-best-view planning, and does not attempt an exhaustive survey of fringe-analysis, calibration or registration algorithms beyond the components used here.

*Model-based coverage and feature-oriented view planning.* Early survey work established the distinction between model-based sensor planning, where a CAD model and sensor constraints are known before scanning, and model-free exploratory reconstruction [8]. Coverage-based planners generate candidate poses on normal shells around the surface, discretise the part into visible surface elements and solve approximate set-covering or greedy submodular maximisation problems [8,17]; information-gain formulations for active reconstruction have been compared systematically [18,19], and recent work has incorporated measurability directly into multi-line structured-light path planning [20]. To align inspection viewpoints with geometrically salient regions rather than uniform area, Zhang et al. [5] formulated feature-oriented automatic viewpoint planning for structured-light 3D measurement in this journal, weighting candidate viewpoints by geometric feature importance. Our work inherits the CAD-model-based inspection setting and feature sensitivity of that line of research, but replaces discrete fixed-basis scoring with a continuous measurement-quality field on the robot joint manifold and augments area/feature coverage with precision and viewing-direction diversity.

*Active learning, next-best view and neural rendering.* Active perception frames sensing as closed-loop belief maximisation under uncertainty [9]. In three-dimensional reconstruction, NeU-NBV scores candidate views using neural-rendering uncertainty [21], while 3D Gaussian Splatting (3DGS) has enabled real-time radiance-field rendering and spawned active reconstruction planners such as ActiveSplat, frequency-based view selection and informative object-centric NBV [22,23,24,25]. Exploration-oriented and world-model approaches predict coverage gain or task-relevant state transitions [26,27]. These methods primarily target visual completeness or rendering fidelity. When applied to metrology, three issues arise: (i) visual photometric loss is not a calibrated proxy for fringe contrast and phase-unwrapping reliability under dark reflectance; (ii) neural rendering candidates are often planned in free SE(3) without enforcing arm self-collision and joint-interpolation segment feasibility; and (iii) precision metrics are rarely accompanied by explicit combined standard uncertainty analysis.

*Differentiable information fields.* InfoField3D [28] introduced a differentiable information field for embodied task-oriented view planning, enabling continuous gradient refinement of sensor positions and axes on a kinematic manifold. A differentiable field is attractive for robot-mounted scanning because discrete candidate pools quantise viewing angle and standoff distance, whereas local continuous motion can recover grazing-angle or DOF-boundary losses. However, naively transplanting a task field into structured-light metrology leaves critical gaps: circular or world-axis-aligned field-of-view (FOV) approximations do not match a rectangular fringe projector rotated about the optical axis; greedy discrete coverage maximisation collapses viewpoints onto a narrow baseline fan; and model-predicted coverage beliefs never recover from falsely assumed successful returns on dark patches.

### 1.3 Deficiencies addressed in this study

An earlier prototype of an information-field planner on a six-axis arm, retained in the supplementary audit trail, was appraised against journal reporting and validation standards and six substantive weaknesses were identified. First, the field used an inscribed circular cone and a world-fixed reference up-vector, inconsistent with the 38.26° × 21.94° rectangular sensor FOV and optical roll about the viewing axis. Second, candidate views lay almost exclusively on a single 490 mm normal shell with fixed roll, restricting both baselines and close-up irradiance rescue for dark patches. Third, greedy coverage scoring lacked an explicit geometric diversity objective, producing clustered baselines. Fourth, the feedback coverage state was always updated from nominal model survival probabilities regardless of observed dropouts, so dark patches that failed to yield depth points were permanently treated as covered. Fifth, collision checks ignored non-adjacent link self-collision and interpolated path segments, and baselines did not share an identical executable pose and segment-safety gate. Sixth, evaluation mixed development and test evidence, reported surviving-probe RMSE subject to view-dropping survivor bias without uncertainty analysis or pairwise common-mask controls, and used naive per-seed tests without workpiece-level clustering.

This paper reports a complete methodological and experimental redesign (evaluated in a pre-specified sequence of simulation studies, executed with frozen code paths and archived raw JSON and per-probe error arrays). The redesign upgrades the physical model and information field, reformulates the outer sequential objective and feedback state, re-implements Yang's degeneracy-aware view planning from its published equations [16] without using the authors' code, and imposes a strict development/holdout partition with hash-locked parameters.

### 1.4 Contributions and main findings

Because the held-out results do not support uniform superiority of measurement-aware scoring (Section 6.4), the contributions below are stated as a study design, an open method specification and a set of findings rather than as a claimed new best planner.

- **Controlled, provenance-explicit comparison protocol.** We evaluate 12 industrial workpieces (6 development, 6 strictly held out), 3 AUBO arms with reach-verified placement, 3 photometric regimes and 9 execution-verified baseline configurations that are explicitly classified by provenance: 2 reimplementations of published planners (Feature FMQ [5]; the equation-level Yang degeneracy NBV [16]) and 7 in-house or ablated variants, among them the full-budget Yang score obtained by disabling Yang's early-stopping triggers. All methods share one self-collision and 11-point segment-safety gate, parameters are SHA-256 locked before held-out runs, and we report part-cluster bootstrap intervals, Wilcoxon--Holm tests, effect sizes and per-part breakdowns (Sections 5 and 6).
- **Open specification of a measurement-aware information field on the 6-DoF flange manifold.** We specify a differentiable structured-light quality field with a smooth tangent-rectangle FOV gate (logistic edge steepness $k_{\mathrm{fov,ang}}=90$ rad$^{-1}$, analytic gradients), flange-referenced image basis, incidence and DOF gates, a multi-standoff collision-verified candidate pool (380/440/500 mm), D-optimal viewing-direction diversity, trust-region refinement re-ranked on the outer objective, and an optional Bernoulli grid posterior over surface reflectance (Sections 2--4). The specification is released so that others can reuse or refute it; we do not claim that all of its modules improve held-out coverage.
- **What measurement-aware scoring does and does not buy.** On held-out parts under photometric stress at ten views, MIF-ARM reaches effective coverage 0.3640, below the full-budget Yang score (0.3961) and above native Yang early stopping (0.2614), while using about 40% less joint travel (9.93 vs. 16.55 rad). Fused uncertainty is lower by a point estimate only (pair-cluster interval includes zero) and common-mask RMSE is mixed. The clearest held-out separation is therefore travel efficiency, not coverage, and the ordering at matched travel depends on budget (Sections 6.4, 6.5 and 6.7).
- **Module-level attribution on held-out workpieces.** Of 11 single-module removals, only the Gaussian confidence prior has a resolved coverage contribution (change $+0.0227$, 95% CI $[+0.0075, +0.0379]$, six-part Wilcoxon $p = 0.0312$); posterior reflectance feedback, D-optimal diversity, manifold refinement, FOV shape, flange roll and pool design are not resolved at $n = 6$ held-out parts (Section 6.6). Development-stage selection of the frozen configuration did not transfer: the configuration beat the strongest baseline on development parts but trailed it on held-out parts (Section 6.3).
- **Metrology-oriented evaluation toolkit.** Ceiling-normalised effective and feature coverage, model-based inverse-variance fused standard uncertainty $u_c$ (GUM weighting without Type B terms), pairwise common-mask RMSE to remove survivor bias, matched-travel interpolation and cross-process determinism checks are defined so that planners can be compared on coverage, accuracy and motion cost with explicit uncertainty (Section 4.2).

## 2. Measurement model and differentiable information field

![**Figure 1.** Overview of MIF-ARM. Column I defines the physical sensor return model, smooth rectangular field of view and 6-DoF flange pose map together with executable manifold constraints. Column II performs outer multi-standoff pool scoring and trust-region manifold refinement with D-optimal viewing-direction diversity. Column III simulates spatial photometric acquisition, optionally updates a Bernoulli reflectance posterior and evaluates independent reference probes with coverage, common-mask RMSE and model-based fused uncertainty.](figures/fig_v2_2_framework.png){ width=100% }

### 2.1 Structured-light return model: geometry, survival, noise and bias

We consider a fringe-projection scanner with horizontal and vertical full FOV angles $W_{\mathrm{fov}} = 38.26^\circ$ and $H_{\mathrm{fov}} = 21.94^\circ$, nominal working distance $d_{\mathrm{ref}} = 490$ mm, admissible depth of field $[d_{\min}, d_{\max}] = [350, 650]$ mm and maximum incidence angle $\theta_{\max} = 45^\circ$ measured from the local surface normal. For a surface point $x$ with outward unit normal $n(x)$ and a sensor pose with optical centre $s$, optical axis $a$ (unit vector pointing from camera into the scene) and camera basis $R_{\mathrm{cam}} = [x_{\mathrm{cam}}, y_{\mathrm{cam}}, a]$, let $d = s - x$ be the vector from surface point to optical centre, $r = \|d\|_2$ the standoff distance, $-d/r$ the unit ray from sensor to point, $\eta = n(x)^\top d / r = \cos\theta$ the cosine of incidence angle $\theta$ between outward normal $n(x)$ and the point-to-sensor direction. Geometric measurability $g(x, q) \in \{0, 1\}$ requires the point to lie inside the smooth tangent-rectangle frustum (logistic edge steepness $k_{\mathrm{fov,ang}}$), within incidence and DOF bounds, and unoccluded by the workpiece mesh along the ray from $s$ (ray--mesh occlusion with tolerance).

Geometric visibility alone is insufficient for dark or steeply inclined metallic surfaces. We therefore adopt a four-parameter logistic sensor-return model giving the probability that a geometrically visible point yields a usable phase measurement (a surviving sample). The normalised signal intensity and design vector are

$$
I(x, q) = \mathrm{clip}\!\left(\rho(x)\,\eta_{\perp}\,(d_{\mathrm{ref}}/r)^2, 0, 1\right), \qquad \eta_{\perp} = \max(\cos\theta, 0.02) \qquad (1)
$$

$$
p_{\mathrm{surv}}(x, q) = \frac{1}{1 + \exp\!\left[-(w_0 + w_d (r/d_{\mathrm{ref}} - 1) + w_{\theta} (\theta/90^\circ) + w_I (I - 0.5))\right]} \qquad (2)
$$

where $\rho(x) \in [0, 1]$ is the local reflectance and $(w_0, w_d, w_{\theta}, w_I)$ are $(2.0, -1.2, -2.4, 1.6)$ in nominal and spatial regimes, and $(2.8, -2.0, -5.5, 5.5)$ in the photometric stress regime. Increasing $w_I$ to $5.5$ makes depth-return survival highly sensitive to intensity $I$: moving closer to a dark patch (increasing $(d_{\mathrm{ref}}/r)^2$) or reducing off-axis obliquity directly increases $p_{\mathrm{surv}}$. This explicit physical dependence is the reason our candidate pool includes close-up standoffs of 380 and 440 mm rather than a single 490 mm shell (Section 3.1). The effective coverage of a view set $\mathcal{Q}_t$ over reference probes with normalised area weights $a_i$ ($\sum_i a_i = 1$) is the area fraction of probes that both satisfy geometry and survive in at least one view:

$$
E_{\mathrm{eff}} = \sum_{i \in \mathcal{M}_{\mathrm{surv}}} a_i, \qquad \mathcal{M}_{\mathrm{surv}} = \left\{ i : \bigcup_{q \in \mathcal{Q}_t} \{ g(x_i, q) = 1 \land y_{i,q} = 1 \} \right\} \qquad (3)
$$

For a surviving observation from view $q$ at probe $i$, the simulated point cloud position is displaced along the local normal by a systematic bias $b_{i,q}$ and additive Gaussian noise $\epsilon_{i,q} \sim \mathcal{N}(0, \sigma_{i,q}^2)$:

$$
\sigma_{i,q} = \sigma_0 \left(\frac{r_{i,q}}{d_{\mathrm{ref}}}\right)^2 \frac{1}{\max(\cos^2\theta_{i,q}, 10^{-4})} \frac{\rho_{\mathrm{nom}}}{\max(\rho(x_i), 0.05)}, \qquad b_{i,q} = b_0 \left(\frac{1}{\max(\cos\theta_{i,q}, 0.05)} - 1\right) \left(\frac{r_{i,q}}{d_{\mathrm{ref}}}\right)^2 \frac{\rho_{\mathrm{nom}}}{\max(\rho(x_i), 0.05)} \qquad (4)
$$

with nominal reference reflectance $\rho_{\mathrm{nom}} = 0.85$, $\sigma_0 = 0.030$ mm and $b_0 = 0.040$ mm in nominal/spatial regimes, and $\sigma_0 = 0.045$ mm, $b_0 = 0.060$ mm in stress. Low-reflectance dark patches therefore not only drop out more frequently (Eq. 2) but also suffer 3--4 times larger noise and incidence-induced phase bias when they do survive, linking viewpoint geometry directly to metrological uncertainty. Because $b_0 > 0$ and $(1/\max(\cos\theta, 0.05) - 1) \ge 0$, the systematic term is one-sided: oblique and distant views bias the reconstructed point away from the sensor along the local normal. This is a conservative surrogate for calibration- and incidence-induced phase bias; the reflectance ratio $\rho_{\mathrm{nom}}/\max(\rho, 0.05)$ represents the empirical degradation of fringe modulation on dark surfaces. All surrogate coefficients are fixed physical assumptions (Table S3), not fitted to a particular commercial sensor.

**Optical interpretation and limits of the surrogate.** The factors in Eq. (1) mirror the three optical mechanisms that govern fringe-projection signal quality: surface reflectance sets the fringe modulation depth; incidence reduces the effective projected period and the collected modulation; and standoff changes both illumination (inverse-square) and defocus. In fringe analysis the phase error grows roughly inversely with modulation, so the same variables that lower $I$ also raise the standard deviation of the reconstructed point [1,2,6]. Equations (2) and (4) encode this coupling as smooth parametric surrogates rather than a full optical forward model: projector distortion, gamma, phase-shifting algorithm, speckle, inter-reflection and camera noise statistics are not simulated, and the planning gates $s_{\mathrm{inc}}$, $s_{\mathrm{dof}}$ and $s_{\mathrm{fov}}$ (Section 2.2) are the planning-stage counterparts of the same modulation envelope. We therefore use the model to rank viewpoints and to generate controlled dropout and noise heterogeneity; no conclusion in this paper depends on the absolute magnitude of the surrogate constants, and the resulting simulation-to-real limits are stated in Section 6.9.

### 2.2 Smooth tangent-rectangle information field in the flange basis

InfoField3D-style differentiable planning assigns a scalar quality field $J(x, a)$ to candidate view direction $a$ (unit vector from sensor to target) at surface position $x$ [28]. Our measurement-aware field modulates the reflectance prior $\rho(x)$ (nominally $\rho_{\mathrm{nom}} = 0.85$, replaced by the posterior group mean when the grid belief is active) by three smooth quality factors and a task/feature relevance weight:

$$
J_{\mathrm{MIF}}(x, a) = J_{\mathrm{task}}(x)\, \rho(x)\, s_{\mathrm{inc}}(\eta)\, s_{\mathrm{dof}}(r)\, s_{\mathrm{fov}}(\alpha_x, \alpha_y) \qquad (5)
$$

$$
s_{\mathrm{inc}} = \sigma\!\left(k_{\mathrm{inc}}(\eta - \cos 45^\circ)\right), \quad s_{\mathrm{dof}} = \sigma\!\left(k_{\mathrm{dof}}(r - 350)\right)\,\sigma\!\left(k_{\mathrm{dof}}(650 - r)\right), \quad \sigma(z) = \frac{1}{1 + e^{-z}} \qquad (6)
$$

where $\eta = n(x)^\top d / r$ is the cosine of incidence ($d = s - x$ points from target to sensor). $J_{\mathrm{task}}$ is the upstream task field of InfoField3D [28]: a sum over local surface units $u$ of a Beer--Lambert transmittance $T_u(x)$ along the ray from the sensor to unit $u$ multiplied by a spherical-harmonic directional response evaluated at the unit-to-sensor direction. In $J_{\mathrm{MIF}}$ each unit's contribution is further multiplied by the local measurement-quality product $\rho_u\,s_{\mathrm{inc}}\,s_{\mathrm{dof}}\,s_{\mathrm{fov}}$ evaluated at that unit, so the two ablations of Section 6.6 correspond to (i) setting all quality factors to one (task-only field, recovering the original task field) and (ii) replacing the rectangular gate and flange basis by their legacy counterparts. $k_{\mathrm{inc}} = 18.0$ and $k_{\mathrm{dof}} = 0.05$ mm$^{-1}$. The legacy inscribed-circle FOV gate $s_{\mathrm{fov}}^{\mathrm{circ}} = \sigma(k_{\mathrm{fov}}(a^\top (-d/r) - \cos(10.97^\circ)))$ with $k_{\mathrm{fov}} = 150$ restricts valid directions to the inscribed cone of half-angle 10.97°, discarding roughly two thirds of the usable rectangular sensor aperture (Fig. 2a). The smooth tangent-rectangle gate uses tangent slopes in the camera frame, evaluated for surface points in front of the sensor ($(x - s)^\top a > 0$):

$$
u_x = \frac{(x - s)^\top x_{\mathrm{cam}}}{(x - s)^\top a}, \quad u_y = \frac{(x - s)^\top y_{\mathrm{cam}}}{(x - s)^\top a}, \quad \alpha_x = \arctan u_x, \quad \alpha_y = \arctan u_y \qquad (7)
$$

$$
s_{\mathrm{fov}}^{\mathrm{rect}} = \sigma\!\left(k_{\mathrm{fov,ang}}(W_{\mathrm{fov}}/2 - \tilde{\alpha}_x)\right) \sigma\!\left(k_{\mathrm{fov,ang}}(H_{\mathrm{fov}}/2 - \tilde{\alpha}_y)\right), \quad \tilde{\alpha}_x = \sqrt{\alpha_x^2 + \epsilon_a^2}, \quad \tilde{\alpha}_y = \sqrt{\alpha_y^2 + \epsilon_a^2} \qquad (8)
$$

with half-angles $W_{\mathrm{fov}}/2 = 19.13^\circ$ and $H_{\mathrm{fov}}/2 = 10.97^\circ$ (evaluated in radians), steepness $k_{\mathrm{fov,ang}} = 90$ rad$^{-1}$ and smoothing offset $\epsilon_a = 0.01$ rad ensuring differentiability at the optical axis. Crucially, the horizontal image basis vector $x_{\mathrm{cam}} \propto u_{\mathrm{ref}} \times a$ is built from a reference vertical vector $u_{\mathrm{ref}}$ orthogonalised against $a$. By default $u_{\mathrm{ref}}$ is world $z$, whereas in the flange-basis field mode it is $y_{\mathrm{cam}}(q_{\mathrm{prev}})$ from the forward-kinematics camera rotation $R_{\mathrm{cam}}$, so that the rectangular field co-rotates with optical roll instead of remaining locked to world $z$. Analytic partial derivatives with respect to the unit view direction $\hat{d} = (x - s)/\|x - s\|$ and the axis $a$ include the Jacobian of $(x_{\mathrm{cam}}, y_{\mathrm{cam}})$ with respect to $a$; after orthogonal tangent projection onto the unit sphere of axes, central finite-difference verification in our unit tests agrees with analytic position and axis gradients to relative error below $10^{-5}$.

![**Figure 2.** (a, b) Smooth FOV gate response $s_{\mathrm{fov}}$ computed with the default gate parameters (circle: $k_{\mathrm{fov}}=150$ on cosine of the inscribed half-angle $10.97^\circ$; rectangle: logistic edge with $k_{\mathrm{fov,ang}}=90$ on tangent-slope angles and $\epsilon_a=0.01$ rad). Coral dashed lines mark the nominal rectangular boundary with half-angles $19.13^\circ \times 10.97^\circ$; blue dashed lines mark the inscribed circle. (c) Cumulative physical-consistency upgrades from the legacy configuration to the reference multi-standoff configuration on development parts under spatial albedo; error bars denote ±1 SD over 5 seeds × 6 parts (n = 30).](figures/fig_v2_3_fov_physics.png){ width=100% }

### 2.3 Sensor frame on the kinematic manifold and feasibility gate

The robot is described by its URDF forward kinematics using one consistent joint ordering throughout. Joint configurations $q \in \mathbb{R}^6$ map to flange pose $(p_f(q), R_f(q))$ and, through a fixed tool transform $T_{\mathrm{tool}}$, to scanner pose

$$
T_{\mathrm{sensor}}(q) = T_{\mathrm{flange}}(q)\, T_{\mathrm{tool}} = \begin{pmatrix} R_{\mathrm{cam}}(q) & x(q) \\ 0 & 1 \end{pmatrix} \qquad (9)
$$

The camera basis $R_{\mathrm{cam}}(q)$ therefore carries the true physical roll of the scanner about its optical axis instead of an arbitrary Euler-angle convention. For any sensor position and axis, we solve bounded 6-DoF damped least-squares inverse kinematics (DLS-IK) using geometric position and orientation Jacobians with cold-start multi-seed restarts, enforcing URDF joint limits (with margin 0.05 rad), a minimum singular value threshold on the positional/orientational Jacobian (singularity avoidance), workpiece and table collision margins (table clearance $\ge 15$ mm), and capsule-based non-adjacent link self-collision distance margins.

Pointwise station feasibility does not guarantee a collision-free motion between consecutive stations. Every planned transition $q_{k-1} \to q_k$ in the linear joint-space interpolation is checked at 11 interior points $t_j = j/12$, $j = 1, \dots, 11$, for joint limits, singularity, workpiece, table and self-collision. This 11-point check is applied *identically* to MIF-ARM and to every baseline candidate segment, and we separately audit residual interpolation failures on a dense post-hoc grid (Section 6.2). We also enforce a flange-roll candidate search during candidate generation: for each IK solution, roll offsets $\Delta \psi \in \{-0.6, -0.3, 0, +0.3, +0.6\}$ rad are applied to the camera frame, re-solved by IK and retained only if geometrically measurable, collision-free and segment-safe, choosing the roll offset that maximises mean expected probe survival (or geometric coverage) on a representative probe subset.

## 3. Joint information-field planning on the kinematic manifold

### 3.1 Multi-standoff collision-verified candidate pool

A narrow candidate pool confines both discrete search and inner refinement to a single viewing distance and a narrow fan of normals. For the multi-shell pool mode, we first select $N_{\mathrm{tar}} = 48$ target points on the surface via farthest-point sampling (FPS) to guarantee spatial spread, and around each target generate viewing directions from local normal cones at half-angles $\{0^\circ, 24^\circ, 38^\circ\}$ together with 8 quasi-uniform hemisphere directions (Fibonacci sphere directions with $d_z \ge 0.08$). Candidate standoffs are $\{380, 440, 500\}$ mm. Each candidate is solved by 6-DoF IK with self-collision and segment-safety checks and best roll selection as in Section 2.3, deduplicated by joint distance and capped at $|\mathcal{P}_{\mathrm{exec}}| = N_{\mathrm{pool}} = 220$ poses. Building this pool requires approximately $12$--$18$ s on a 28-core workstation and, for fairness, the entire pool construction wall time is included in MIF-ARM's reported planning time (cold cache).

For every pool pose $p_k \in \mathcal{P}_{\mathrm{exec}}$ with pose $q^{(k)}$, camera position $s^{(k)}$ and axis $a^{(k)}$, we precompute once on the planner's 3000 surface probe points: geometric visibility matrix $G_{k,i} \in \{0, 1\}$, nominal expected measurement standard deviation $\sigma^{\mathrm{exp}}_{k,i}$ evaluated at prior reflectance (geometric-only conditioning), nominal survival probability $p^{\mathrm{nom}}_{k,i}$, and, when posterior feedback is active, the full survival lookup tensor $P^{\mathrm{grid}}_{k,i,g} = p_{\mathrm{surv}}(\rho_g \mid r_{k,i}, \theta_{k,i})$ of shape $(N_{\mathrm{pool}}, N_p, G)$ for the $G = 32$ reflectance grid values (Section 4.1). Vectorised matrix multiplication then scores the entire 220-pose pool under the current Bayesian posterior in a few milliseconds per planning step.

### 3.2 Outer sequence objective with precision gain and D-optimal diversity

At outer step $t$, let $\mathcal{Q}_{t-1}$ be the sequence of selected configurations and $q_{\mathrm{prev}}$ the previous robot configuration ($q_{\mathrm{init}}$ for $t = 1$). Each candidate pool entry $p_k$ receives a discrete score combining four measurement-geometric terms and two motion regularisers:

$$
S(p_k \mid \mathcal{Q}_{t-1}) = w_{\mathrm{cov}}\, g_{\mathrm{eff}}(k) + w_{\mathrm{info}}\, \widetilde{\log J}_k + w_{\mathrm{div}}\, \Delta \log \det(M_k) - \lambda_{\mathrm{move}} C_{\mathrm{move}}(k) - \lambda_{\mathrm{smooth}} C_{\mathrm{smooth}}(k) \qquad (10)
$$

where $\widetilde{\log J}_k$ is the min--max normalised logarithmic mean field value over short-listed candidates, and the precision-weighted expected new effective coverage gain is

$$
g_{\mathrm{eff}}(k) = \sum_{i=1}^{N_p} a_i^{\mathrm{pl}}(1 - c_{t-1, i})\, p^{\mathrm{plan}}_{k,i}\, \left[(1 - w_p) + w_p \frac{1}{1 + (\sigma^{\mathrm{exp}}_{k,i} / \sigma_0)^4}\right] \qquad (11)
$$

Here $w_p = 0.45$ blends uniform area weighting with a precision weight $\varphi_{\mathrm{prec}} = (1 + (\sigma/\sigma_0)^4)^{-1}$ that discounts oblique or distant observations whose expected noise variance is high. The residual factor $(1 - c_{t-1, i})$ depends on the feedback coverage state: in model-based mode $c_{t-1,i}$ is the nominal model-predicted coverage probability (the baseline behaviour); in the observed or posterior mode $c_{t-1,i}$ is derived from the measured-once indicator $m_{t,i}$ (Section 4.1), so failed observations keep a high residual priority.

To counteract the well-known clustering of greedy area-coverage maximisation (all chosen views ending up on one side of a component with short baselines), we introduce a D-optimal experimental-design diversity term [29,30]. Let $v_{k,i}$ be the unit viewing direction $(x_i - s^{(k)}) / \|x_i - s^{(k)}\|$ for the viewing-direction diversity mode (or the surface normal $n(x_i)$ for the surface-normal diversity mode). Accumulating the area- and novelty-weighted outer-product moment matrix over executed views yields

$$
M_{t} = M_{t-1} + \Delta M_{k_t}, \qquad \Delta M_k = \sum_{i \in \mathcal{G}_k} \omega_{k,i}\, v_{k,i} v_{k,i}^\top, \qquad \omega_{k,i} = \frac{A_i}{A_{\mathrm{tot}}} p^{\mathrm{plan}}_{k,i} (1 - c_{t-1,i}) \qquad (12)
$$

where $\mathcal{G}_k$ is the set of probes with positive predicted survival and $M_0 = 0$. Because greedy sequences can start with rank-deficient directions, we regularise the determinant with a scaled identity $\bar{M}_t = M_t + \lambda_{\mathrm{div}} (\mathrm{tr}(M_t)/3)\, I_3$ ($\lambda_{\mathrm{div}} = 0.05$) and score the marginal log-determinant (D-optimality criterion in nats):

$$
\Delta \log \det(M_k) = \log \det(\bar{M}_{t-1} + \Delta M_k) - \log \det(\bar{M}_{t-1}) \qquad (13)
$$

Unlike normalised per-step heuristic scores, the log-determinant increment is measured in fixed physical units (nats) and naturally favours orthogonal or large-angle viewing baselines once one or two viewing directions are well observed. We additionally penalise joint motion $C_{\mathrm{move}}(k) = \|q^{(k)} - q_{\mathrm{prev}}\|_2^2 / r_{\mathrm{ref}}^2$ with $r_{\mathrm{ref}}^2 = 4.0$ rad$^2$, and finite-difference acceleration $C_{\mathrm{smooth}}(k) = \|q^{(k)} - 2q_{\mathrm{prev}} + q_{\mathrm{prev2}}\|_2^2 / r_{\mathrm{smooth}}^2$ with $r_{\mathrm{smooth}}^2 = 1.0$ rad$^2$ ($q_{\mathrm{prev2}} = q_{\mathrm{prev}}$ at $t = 1$). In Cartesian mode the motion penalty is instead the dimensionless pose-displacement penalty scaled by reference distance and angle as in Yang et al. [16], $C_{\mathrm{move}}(k) = \|s^{(k)} - s_{\mathrm{prev}}\| / d_{\max} + \beta_r \theta_{\mathrm{rot}} / \theta_{\max}$ ($d_{\max} = 1500$ mm, $\theta_{\max} = 90^\circ$, $\beta_r = 0.7$). Candidates already selected or within joint distance 0.10 rad of an already selected configuration are masked out to prevent duplicate stations, and top candidates are screened with the 11-point segment gate before selection.

### 3.3 Trust-region manifold inner refinement

Discrete pool poses are separated by tens of millimetres and several degrees of orientation, leaving residual fringe orientation and incidence losses. Starting from the $K_{\mathrm{ref}} = 4$ highest outer-scoring discrete candidates, we run $N_{\mathrm{inner}} = 4$ accepted gradient-ascent steps on $\log J_{\mathrm{MIF}}$ with trust-region step size $\alpha_{\mathrm{in}} = 0.03$ rad, pulling field gradients back to joint space via the kinematic Jacobian and projecting onto the tangent space of unit axes. An inner tether penalty $\lambda_{\mathrm{in}} \|q - q_{\mathrm{prev}}\|^2 / r_{\mathrm{ref}}^2$ ($\lambda_{\mathrm{in}} = 0.2$) keeps the trajectory close to the collision-verified discrete solution. Unconstrained inner ascent can move far from the pool optimum (for example, 16 steps of 0.1 rad would displace a candidate by up to 1.6 rad) and thereby degrade both coverage and precision; we therefore use the restricted four-step, 0.03 rad trust region above and record checkpoints along each trace (up to 7 subsampled checkpoints per candidate). Every checkpoint is re-solved for full 6-DoF IK and collision/segment feasibility and **re-ranked by the full outer score** $S$ (Eq. 10), so refinement never accepts a continuous step that worsens the outer sequence objective relative to the pool candidate. Stopping before $K = 10$ views is disabled by default for metrology completeness, but explicitly benchmarked in Section 6.2.

## 4. Posterior reflectance feedback and metrology evaluation

### 4.1 Grid reflectance posterior and measured-once residual state

In an industrial cell, true surface reflectance $\rho(x)$ is spatially non-uniform due to oxidation, machining marks, oil films or dark coatings and is unknown to the planner before scanning. A nominal model-based belief that treats every geometrically visible point as 'covered' commits a systematic error: dark patches drop out in early views yet their predicted coverage saturates, preventing re-inspection. To model this uncertainty explicitly without assuming a parametric spatial pattern, we maintain an independent grid posterior over reflectance at each of the $N_p = 3000$ planner probe points. Using a discrete grid $\rho_g \in [0.06, 1.0]$ ($g = 1, \dots, G$, $G = 32$) with Gaussian prior $\pi(\rho_g) \propto \exp(-(\rho_g - \mu_0)^2 / (2\sigma_\rho^2))$ ($\mu_0 = 0.55$, $\sigma_\rho = 0.25$), we integrate the truncated Gaussian over each grid bin and normalise the prior weights. Because each probe is assigned a reflectance value from the grid rather than a continuous conjugate family, the discrete Bayes posterior update [31] after observing the Bernoulli survival indicator $y_{t,i} \in \{0, 1\}$ at view $t$ is

$$
\ell_{i,g}(y_{t,i}) = \begin{cases} P_{t,i,g}, & y_{t,i} = 1 \\ 1 - P_{t,i,g}, & y_{t,i} = 0 \end{cases}, \qquad \pi_t(\rho_g \mid i) = \frac{\pi_{t-1}(\rho_g \mid i)\, \ell_{i,g}(y_{t,i})}{\sum_{g'} \pi_{t-1}(\rho_{g'} \mid i)\, \ell_{i,g'}(y_{t,i})} \qquad (14)
$$

for probes with geometric visibility ($g_{t,i} = 1$); geometrically invisible probes are left unchanged so occlusion is never misinterpreted as low reflectance. From the posterior we compute two quantities: (i) the posterior-integrated predicted survival probability for any candidate view $k$,

$$
p^{\mathrm{post}}_{k,i} = \sum_{g=1}^{G} \pi_{t-1}(\rho_g \mid i)\, P^{\mathrm{grid}}_{k,i,g} = \mathbb{E}_{\pi_{t-1}}[p_{\mathrm{surv}}(\rho \mid r_{k,i}, \theta_{k,i})] \qquad (15)
$$

used in place of nominal $p_{\mathrm{surv}}$ when the reflectance-belief option is enabled, and (ii) the posterior mean reflectance $\bar{\rho}_i = \mathbb{E}_{\pi_{t-1}}[\rho]$, averaged within surface feature groups to modulate the information-field reflectance weight $\rho(x)$ in Eq. 5. Simultaneously, we maintain the binary measured-once indicator $m_{t,i} = \bigvee_{\tau = 1}^{t} y_{\tau, i}$ and set the residual coverage state

$$
c_{t,i} = \begin{cases} m_{t,i}, & \text{observed or posterior state} \\ p^{\mathrm{cov,model}}_{t,i}, & \text{model state} \end{cases} \qquad (16)
$$

so in the proposed configuration (the posterior state) only probes that have *actually survived at least one real simulated observation* are removed from residual demand. Note the distinction from simply plugging $1 - m_{t,i}$ into $p^{\mathrm{plan}}$: for probes never measured ($m_{t,i}=0$), $g_{\mathrm{eff}}$ is weighted by $p^{\mathrm{post}}_{k,i}$ which downweights hopeless low-probability views and upweights close-up high-intensity poses where dark patches are more likely to survive. Section 6.2 compares the model, observed, hybrid and posterior coverage-state definitions on both spatial and stress regimes. Because $\rho(x)$ multiplies $J_{\mathrm{MIF}}$ in Eq. (5), dark cells receive a lower per-hit information value. This is intentional: a single return from a low-reflectance cell is less reliable (higher dropout and noise), so the field is not meant to over-weight it. Re-inspection is driven by the residual state $c_{t,i}$ (Eq. 16) and the posterior survival probability $p^{\mathrm{post}}_{k,i}$ (Eq. 15), which keep unmeasured cells in demand and rank candidate views by their chance of yielding a surviving return; Eq. (5) ranks how informative a *successful* return would be. The two mechanisms therefore separate return quality from missing-return status.

In addition to coverage and reflectance feedback, executed point clouds (containing simulated noise, incidence bias and dropout holes) are converted into a flattened Gaussian point-density confidence prior in the information field (Gaussian prior enabled, bandwidth $\sigma_{\mathrm{gs}} = 45$ mm, confidence exponent of one, maximum 2500 measured points), and surface-feature relevance is modulated by an uncovered-feature exponent of one. The Gaussian prior is thus computed from the same imperfect observations available to a real planner, never from clean ground-truth surface labels.

### 4.2 Independent metrology evaluator and fused uncertainty

All metrics are computed by a standalone evaluator that never shares planner beliefs. For each workpiece placement and photometric regime, the evaluator samples $N_{\mathrm{ref}} = 8000$ independent reference surface probes (fixed seed across all methods and budgets) with area weights $a_i = A_i / \sum_j A_j$ and normals, plus $N_p = 3000$ separate planner probes for planning-stage scoring. High-curvature feature probes are defined by local normal dispersion: for each reference probe we compute the mean angular deviation $\arccos(n_i^\top n_j)$ against its 10 nearest neighbours and mark the top 25% by rank as the feature mask $\mathcal{F}$ (a strict subset of reference probes). All sensor, photometric and kinematic constants are tabulated in Table S3.

Given executed views $(s_v, a_v, R_v)$ and draw seed, probe $i$ receives perturbed points $\tilde{x}_{i,v} = x_i + n_i (b_{i,v} + \epsilon_{i,v})$ for each view in which $y_{i,v} = 1$. Multi-view fusion uses inverse-variance weights $w_{i,v} = 1/\max(\sigma_{i,v}, 10^{-4})^2$ so oblique and distant returns are downweighted following GUM inverse-variance weighting principles [32]:

$$
\hat{x}_i = \frac{\sum_{v} w_{i,v} \tilde{x}_{i,v}}{\sum_{v} w_{i,v}}, \qquad u_{c,i} = \frac{1}{\sqrt{\sum_{v} w_{i,v}}} \qquad (17)
$$

over all surviving observations $v$ of probe $i$. This is a model-based fused standard uncertainty: it propagates per-observation noise only and is not a complete fused uncertainty budget because Type B calibration components and inter-probe correlations are omitted (Section 6.9). Let $\mathcal{F}_{\mathrm{obs}} = \{i : \sum_v w_{i,v} > 0\}$ be the set of fused probes. The true closest-point distance on the CAD mesh $e_i = \|\hat{x}_i - \Pi_{\mathcal{M}}(\hat{x}_i)\|_2$ gives surviving-only accuracy metrics (reported transparently with their selection bias):

$$
E_{\mathrm{RMSE}} = \sqrt{\frac{1}{|\mathcal{F}_{\mathrm{obs}}|} \sum_{i \in \mathcal{F}_{\mathrm{obs}}} e_i^2}, \qquad u_c = \frac{\sum_{i \in \mathcal{F}_{\mathrm{obs}}} a_i u_{c,i}}{\sum_{i \in \mathcal{F}_{\mathrm{obs}}} a_i} \qquad (18)
$$

We also report feature effective coverage $E_{\mathrm{eff},\mathcal{F}} = \sum_{i \in \mathcal{F} \cap \mathcal{M}_{\mathrm{surv}}} a_i / \sum_{j \in \mathcal{F}} a_j$, feature RMSE on $\mathcal{F} \cap \mathcal{F}_{\mathrm{obs}}$, and MAE/P95 error. Three safeguards prevent misleading comparisons when methods measure different subsets of the part:

- **Ceiling-normalised effective coverage.** A context-only reference reachability audit constructs an independent pool of executable poses from 40 FPS target seeds and normal-cone directions at 490 mm (outside any planner's pool), computes the union geometric visibility area $U_{\mathrm{geom}}$ and union expected survival $\sum_i a_i (1 - \prod_q (1 - p_{\mathrm{surv},q,i}))$, and reports $E_{\mathrm{eff}} / U_{\mathrm{geom}}$ (and $E_{\mathrm{eff},\mathcal{F}} / U_{\mathrm{geom},\mathcal{F}}$). Because $U_{\mathrm{geom}}$ is a finite reference-pool union rather than an exhaustive global optimum over SE(3), $E_{\mathrm{eff}}/U_{\mathrm{geom}}$ can approach or marginally exceed unity; we treat it as a normalised reachability reference rather than a strict proof bound.
- **Pairwise common-mask RMSE.** For each method pair (A, B) and each (part, seed) cell, we compute $E_{\mathrm{RMSE}}$ for A and B restricted to probes fused in *both* A and B simultaneously (requiring at least 20 common probes). Comparing each method's own surviving-only RMSE against a baseline that stops after only a few views would otherwise mix geometry sampling with sensor quality, and taking a global intersection across all 10 methods collapses to zero common probes. Pairwise common-mask RMSE is tested by paired Wilcoxon with Holm correction. Full held-out pairwise common-mask RMSE tests are reported in Table S9.
- **Motion and computational cost.** Joint travel is the open-path joint-space arc length $\sum_{t=1}^{K-1} \|q_{t+1} - q_t\|_2$ (no return to home is charged to any method). Cycle motion time is estimated from trapezoidal/triangular velocity profiles with joint limits $v_{\max} = 2$ rad/s and $a_{\max} = 4$ rad/s$^2$ plus 0.2 s exposure dwell per view. Planning wall time is measured cold-cache (IK and collision caches cleared immediately before each planning run) once per unique (part, arm, regime, method, budget) configuration and shared deterministically by its draw seeds, and includes multi-shell pool construction for MIF-ARM.

## 5. Experimental protocol and statistical design

### 5.1 Workpieces, robot arms and reach-verified placement

The evaluation suite contains 12 industrial components partitioned into two disjoint sets of six workpieces (Table 1). Development workpieces (flange, bracket, plate, demo_part, link_1, link_3) were used exclusively in development studies to compare algorithms, select hyperparameters and diagnose failure modes. Strictly held-out workpieces (fanuc_base, turntable_220, linear_rail, battery_tray, shock_tower, car_door) were never used in any hyperparameter sweep, threshold selection or ablation before parameter freezing. To ensure every workpiece is physically reachable by every robot arm rather than confounding cross-arm comparisons with bad manual placement, we run an automatic placement search per (part, arm) pair over a horizontal grid of bottom-centre $x$ coordinates (and $y = 0$) on the worktable ($z_{\mathrm{table}} = 60$ mm for AUBO i10, 40 mm for i7 and i5). Placements are scored by reachable IK feasibility on a canonical set of normal-cone probe viewpoints and collision clearance, selected once before planning and shared identically by all methods. Resulting per-arm placement coordinates are listed in Table S21.

**Table 1.** Workpiece benchmark suite (dimensions in mm after placement scaling, triangle count and mesh licence). Development parts are used for all hyperparameter selection; held-out parts are touched only after parameter locking.

| Workpiece | Split | Bounding box (mm) | Triangles | Asset licence |
|:---|:---:|:---:|:---:|:---|
| flange | development | 184×184×100 | 2498 | Apache-2.0 |
| bracket | development | 230×170×78 | 2598 | Apache-2.0 |
| plate | development | 66×66×3 | 5344 | CC-BY-SA-4.0 |
| demo_part | development | 320×240×210 | 2748 | Apache-2.0 |
| link_1 | development | 158×199×239 | 3494 | BSD-3-Clause |
| link_3 | development | 223×139×140 | 6762 | BSD-3-Clause |
| fanuc_base | held-out | 194×190×85 | 518 | BSD-3-Clause |
| turntable_220 | held-out | 253×220×30 | 7552 | Apache-2.0 |
| linear_rail | held-out | 600×150×53 | 944 | Apache-2.0 |
| battery_tray | held-out | 640×490×97 | 4420 | Apache-2.0 |
| shock_tower | held-out | 222×186×118 | 6784 | MIT |
| car_door | held-out | 920×540×16 | 5628 | Apache-2.0 |

*Note.* Attribution: plate (gantry_plate.stl) derives from FreeCAD Parts Library contributors including OpenBuilds, LLC designs (CC BY-SA 4.0, unmodified geometry; placement translation only); link_1, link_3 and fanuc_base derive from ROS-Industrial Fanuc (TU Delft Robotics Institute, BSD-3-Clause); shock_tower is uniformly scaled (3.2×) from NVIDIA-Omniverse RC-Car-CAD shock_tower_front.stp (MIT licence, manifest and SHA-256 recorded); all remaining parts are InspectStudio-generated (Apache-2.0).

Three robot models with standard URDF descriptions are tested: AUBO i10 (primary arm, URDF aubo_i10.urdf), AUBO i7 and AUBO i5 (compact arms with reduced reach, URDFs aubo_i7.urdf and aubo_i5.urdf). The primary held-out benchmark, held-out ablations and view-budget scaling run on AUBO i10; cross-arm generalisation is assessed on development parts before freezing and across all 12 parts and all three arms after freezing.

### 5.2 Photometric regimes and draw seeds

Each (part, regime, method) configuration is evaluated over five random draw seeds (11, 23, 37, 51, 67) that control Bernoulli depth-return survival realisations and measurement noise draws. Three regimes isolate different physical difficulty sources. (1) nominal: uniform reflectance $\rho = \rho_{\mathrm{nom}} = 0.85$, default logistic weights and baseline noise $\sigma_0 = 0.030$ mm, $b_0 = 0.040$ mm. (2) spatial albedo: smooth spatial reflectance field $\rho(u_x, u_y) = \mathrm{clip}(\rho_{\mathrm{base}} + \rho_{\mathrm{amp}} \sin(3.1 u_x)\cos(3.1 u_y) - A_{\mathrm{dark}} \exp(-((u_x - 0.15)^2 + (u_y + 0.10)^2)/0.18), \rho_{\min}, \rho_{\max})$, with $A_{\mathrm{dark}} = 0.50$, $\rho_{\min} = 0.20$, producing reflectance roughly in $[0.20, 0.98]$ and one dark low-return patch that is unknown to the planner's nominal prior. (3) photometric stress: the same spatial reflectance structure with stronger dark patch ($A_{\mathrm{dark}} = 0.65$, $\rho_{\min} = 0.12$), steeper dropout logistic weights $(2.8, -2.0, -5.5, 5.5)$ and higher noise/bias coefficients ($\sigma_0 = 0.045$ mm, $b_0 = 0.060$ mm), which reduces dark-patch survival to approximately 0.16--0.32 for mid-shell far/oblique views and amplifies dark-spot noise and bias by 3--4×.

### 5.3 Execution-verified baselines and provenance

We compare MIF-ARM against nine baseline configurations under a shared execution gate with self-collision and 11-point segment safety enabled for all methods. Every baseline candidate pose is a verified joint vector $q$ bound to its camera position and optical axis through forward kinematics (eliminating position/IK mismatch). For budget-filling baselines, candidate poses are selected and ordered by a deterministic segment-order repair procedure that minimises broken (unsafe interpolation) edges and swaps out unreachable or colliding poses; for methods that encode their own stopping rule, native early stopping is preserved and reported honestly together with mean executed view count and prefix-budget AUC. To make the strength of the comparison auditable, each baseline is tagged in the list below as a published-planner reimplementation, a mesh-derived surrogate, or an in-house variant defined in this study; only two of the nine are reimplementations of published planners.

- **Normal raster (in-house)**: uniform raster of surface-normal-oriented viewpoints on an 18 mm surface grid, ordered by coverage and proximity to the previous view.
- **Visibility-cone cover (in-house greedy set-cover)**: per-probe visibility cone (incidence, field of view, depth of field and occlusion) with greedy set cover (14 mm grid spacing, target fraction 0.98).
- **Greedy NBV (in-house)**: each step selects the view maximising newly covered surface area weighted by measurement quality (GSD and incidence) minus travel cost (14 mm grid, travel weight 0.02).
- **3DGS-splat NBV (mesh-derived surrogate; not a trained 3DGS reconstruction)**: next-best-view scoring by rendering a 3D Gaussian-splat field built directly from the CAD mesh (alpha and splat depth encode visibility) rather than from posed images or neural training, as a stand-in for splat-based NBV families [22,24] (96 × 64 render, top-24 candidate shortlist).
- **Feature FMQ (published-planner reimplementation)**: feature-contour clustering, viewpoint generation on a cone about each cluster normal, nominal and depth-offset measurability screening, and greedy feature-coverage and quality maximisation with native stopping on high-curvature feature completion, after Zhang et al. [5].
- **Degeneracy NBV (in-house Hessian heuristic)**: point-to-plane registration-Hessian observability conditioning over candidate subsets (at most 120 candidates), inspired by the conditioning analysis of Yang et al. [16].
- **Gain frontier (in-house, exploration-inspired)**: new-probe coverage of every candidate is estimated from the visibility matrix, the most constrained uncovered branch is cleared first (weakest-first), and the next view is aimed at the branch centroid while scoring gain against travel.
- **Yang degeneracy NBV (published-planner reimplementation)**: an independent Python implementation of Eqs. (20)–(34) of Yang, Gai & Da [16] at fixed parameters — point-to-point Hessian $H$, new-information matrix $\Delta H$, observability and overlap ratios, minimum-eigenvalue degeneracy triggers ($\gamma_{\mathrm{obs}} = 0.002$, $\gamma_{\mathrm{ov}} = 0.45$, $\gamma_n = 0.02$, $\kappa = 2.0$) and view-score weights $(\eta_{\mathrm{new}}, \eta_{\mathrm{obs}}, \eta_{\mathrm{cost}}) = (0.35, 0.45, 0.20)$ — with its native early-stopping rule active. Only the viewpoint-selection and stopping module is compared; their pGW region-screening and 3-clique registration front-end are not re-implemented.
- **Yang score (full budget; in-house variant)**: the identical Yang information-observation view score with all degeneracy and overlap early-stopping triggers disabled so that it fills the budget $K$ under the same ordering-repair gate. This configuration isolates stopping-rule mismatch from scoring-function quality; it is not a configuration published by Yang et al., and it is typically the strongest baseline in mean coverage.

Baseline configurations and tuning protocol. Every baseline is executed under the same feasibility gate and the same 11-point segment-safety check described above, with deterministic segment-order repair for budget-filling methods; candidate sets follow the resolution stated for each method. Hyperparameters (grid spacings, cone angles, coverage target, travel weight and stopping thresholds) were taken from the original publications where available or from standard default values before held-out evaluation, and were never tuned on the six held-out workpieces. This asymmetry is deliberate but material: MIF-ARM received development-stage tuning (Section 6.3) whereas baselines did not, so differences against weaker in-house variants should not be read as evidence of methodological superiority. The suite includes a greedy set-cover baseline, a frontier-based exploration-inspired baseline, a mesh-derived splat surrogate and an independent reimplementation of Yang's score with and without its early-stopping rule, but no POMDP or learned inspection policy and no travel-matched baseline re-tuning; the implementations and their equation-to-code mapping are included in the reproducibility package (Table S22).

Mechanism and sensitivity studies (Sections 6.1–6.5) use a common reference preset, whereas all held-out experiments (Sections 6.4–6.8) use one frozen parameter set selected only from development-stage evidence (Section 6.3). Planning wall time for MIF-ARM includes multi-shell pool construction; for baselines, it includes their candidate pool generation, scoring and segment-order repair. Full per-experiment cell counts, wall times and error logs are archived in Table S20.

### 5.4 Leakage prevention, freezing and hash audit

Three software guards prevent data leakage and post-hoc tuning. First, the experiment driver asserts at run time that no development-stage cell contains a held-out workpiece. Second, the freezing run loads the chosen parameters from a pre-registered selection record written before that run, evaluates them on development parts for reference confirmation and writes the frozen-parameter file containing the canonical JSON parameters, their SHA-256 digest, code SHA-256 hashes of all planning, physics and metrology modules and the development summary. Third, every subsequent held-out experiment reads only the frozen-parameter file and recomputes and verifies the digest before executing any cell. No parameter was adjusted after seeing any held-out result; any non-significant or negative ablation outcome is reported as measured.

### 5.5 Statistical analysis

Paired comparisons match methods on identical (part, seed) cells (and identical arm and budget where applicable). We report four complementary statistical views. (1) **Seed-level paired Wilcoxon signed-rank tests** [33] ($n = N_{\mathrm{parts}} \times N_{\mathrm{seeds}}$) with Holm family-wise error correction [34] across all 9 baseline comparisons within each metric and photometric regime; because seeds on the same part are correlated, seed-level $p$-values alone overstate effective sample size. (2) **Independent workpiece-level Wilcoxon** on the six part-mean differences ($n = 6$ independent clusters), which is conservative and bounded in resolution: with 6 pairs, the smallest achievable two-sided Wilcoxon $p$-value is $2/2^6 = 0.03125$ (attainable only when all six part means share the same sign). (3) **Part-cluster bootstrap 95% confidence intervals** [35] computed by resampling the six independent part-mean differences with replacement ($B = 2000$ bootstrap replicates, fixed RNG seed 202701) and taking the 2.5th and 97.5th percentiles — this is our primary interval estimator for generalisation across workpieces. (4) **Effect sizes and win/loss counts**: the matched-pairs rank-biserial correlation $r$ on the 30 paired seed differences (oriented so that positive values always favour MIF-ARM in the comparison tables) together with win/loss counts; per-workpiece means are reported explicitly so that geometry-dependent heterogeneity remains visible. For metrological uncertainty $u_c$, RMSE and joint travel, smaller values are better; coverage and efficiency ratios are higher-is-better.

**Primary and secondary analyses.** One comparison is designated primary: the held-out photometric-stress difference in effective coverage between the frozen MIF-ARM configuration and the strongest coverage competitor (the full-budget Yang score), tested with the part-cluster bootstrap interval and the Holm-adjusted seed-level Wilcoxon test. All other baseline contrasts, regimes, metrics (feature coverage, fused uncertainty, RMSE, travel), ablations, cross-arm and budget analyses are secondary and exploratory; their $p$-values are descriptive. Because the independent unit is the workpiece ($n = 6$), we call a claimed *advantage* resolved only when the 95% part-cluster interval excludes zero on the favourable side and the six-part Wilcoxon test gives $p \le 0.05$; effects that meet only the interval criterion are reported as unresolved. For the primary comparison the interval excludes zero on the side of the competitor, while the conservative six-part test does not reach 0.05; we report that as a deficit consistent in sign but limited in resolution. The same rule is applied uniformly in Section 6 so that borderline intervals are not treated as findings.

## 6. Results and discussion

### 6.1 Development-stage physical, pool and landscape evidence

The physical-upgrade study isolates the cumulative effect of physical consistency upgrades on development parts under spatial albedo (budget $K = 10$, 5 seeds, $n = 30$ paired cells per variant). Upgrading from the legacy physical model to the reference configuration raises mean effective coverage from 0.5167 to 0.5817 and feature effective coverage to 0.5811 (Fig. 2c). This cumulative change bundles the rectangular gate, flange-referenced basis, roll-offset exploration and segment safety; the next table separates the field variants. Full per-metric results are given in Table S12.

**Table 2.** FOV geometry and field-basis ablation on development parts under spatial albedo (5 seeds, mean ± SD).

| Field variant | Eff. coverage | Feature eff. | RMSE (mm) | Fused $u_c$ (mm) | Travel (rad) |
|:---|:---:|:---:|:---:|:---:|:---:|
| Circle FOV, world up | $0.5758 \pm 0.1110$ | $0.5766 \pm 0.0832$ | $0.0371 \pm 0.0079$ | $0.0342 \pm 0.0068$ | 13.05 |
| Rect FOV, world up | $0.5698 \pm 0.1037$ | $0.5527 \pm 0.0739$ | $0.0357 \pm 0.0054$ | $0.0327 \pm 0.0051$ | 13.02 |
| Rect FOV, flange basis (ref) | $0.5817 \pm 0.1032$ | $0.5811 \pm 0.0723$ | $0.0375 \pm 0.0077$ | $0.0343 \pm 0.0068$ | 12.07 |
| Task-only field (no meas. gates) | $0.5764 \pm 0.1115$ | $0.5642 \pm 0.0793$ | $0.0354 \pm 0.0073$ | $0.0325 \pm 0.0062$ | 14.08 |

*Note.* A circular FOV gate with a flange-aligned basis (same configuration with flange_basis_field enabled) yields values identical to the first row and is omitted: a circular cone is invariant to roll about the optical axis, so the image basis matters only for the rectangular gate. Likewise, a measurement field evaluated with a world-fixed up-vector at a rectangular FOV reduces to the rect-FOV/world-up row and is not listed twice.

Table 2 separates the field variants under spatial albedo. The rectangular gate with a world-fixed up-vector reaches 0.5698 mean effective coverage, slightly below the circular gate (0.5758), whereas the flange-referenced rectangular gate reaches 0.5817. The aperture shape alone therefore did not raise coverage here; the gain appeared when the rectangular aperture co-rotated with optical roll. The task-only field without measurement gates reaches 0.5764, so the measurement gates contribute mainly in combination with the flange-referenced basis. The legacy value 0.5167 in the preceding paragraph comes from the full cumulative upgrade sequence and is not directly comparable with the 0.5758 circular-gate row, which already includes several other upgrades.

**Table 3.** Candidate pool geometry and motion-cost penalty on development parts (3 seeds). Nominal/spatial effective coverage, spatial fused uncertainty, joint travel and cold planning time are averaged over 6 development parts.

| Pool / weight configuration | Eff. (nom.) | Eff. (spat.) | Fused $u_c$ (spat., mm) | Travel (rad) | Plan time (s) |
|:---|:---:|:---:|:---:|:---:|---:|
| Legacy pool, w_info = 0.4 | 0.5426 | 0.5259 | 0.0354 | 12.88 | 12.4 |
| Legacy pool, w_info = 1.2 | 0.5758 | 0.5597 | 0.0367 | 15.81 | 12.2 |
| Multi-shell, w_info = 0.2 | 0.5683 | 0.5659 | 0.0326 | 11.51 | 28.3 |
| Multi-shell, w_info = 0.4 | 0.5872 | 0.5820 | 0.0343 | 12.07 | 28.1 |
| Multi-shell, w_info = 0.8 | 0.5805 | 0.5761 | 0.0356 | 13.73 | 28.1 |
| Multi-shell, joint cost, lambda_move = 0 | 0.5893 | 0.5823 | 0.0347 | 12.92 | 27.8 |
| Multi-shell, joint cost, lambda_move = 0.15 | 0.5937 | 0.5807 | 0.0344 | 11.06 | 27.6 |
| Multi-shell, Cartesian cost, lambda_move = 0.2 | 0.5771 | 0.5690 | 0.0325 | 11.39 | 27.7 |
| Multi-shell, Cartesian cost, lambda_move = 0.5 | 0.5438 | 0.5317 | 0.0307 | 9.81 | 27.3 |

![**Figure 3.** Two central evaluation questions quantified on development parts. (a) Registration-oriented stopping versus metrology budget under spatial albedo: Yang's original degeneracy-aware early-stopping rule terminates after a small number of views and achieves limited surface coverage, whereas running the same view score to the full budget recovers coverage at higher travel. Mean executed view counts are printed inside the bars. (b) Metric audit under photometric stress: comparing surviving-only RMSE across methods can favour methods that drop difficult views; model-based fused standard uncertainty $u_c$ and common-mask RMSE provide complementary checks. Error bars denote ±1 SD over n = 30 runs.](figures/fig_v2_1_motivation.png){ width=100% }

**Table 4.** Development baseline landscape on AUBO i10 (6 development parts, 5 seeds, budget K = 10). The MIF-ARM row is the reference preset used for development comparisons, not the frozen configuration evaluated in Section 6.4. Executed views reflect native early stopping where enabled. Full mean ± SD values appear in Table S11.

| Method | Eff. (nom.) | Eff. (spat.) | Eff. (stress) | Views (stress) | Fused $u_c$ (mm) | Travel (rad) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| MIF-ARM (preset) | 0.5868 | 0.5817 | 0.6085 | 10.0 | 0.0486 | 12.83 |
| Yang score (full budget) | 0.6006 | 0.5966 | 0.5988 | 10.0 | 0.0552 | 19.77 |
| Greedy NBV | 0.5364 | 0.5298 | 0.5361 | 8.5 | 0.0540 | 9.31 |
| Vis.-cone cover | 0.4731 | 0.4682 | 0.4685 | 8.3 | 0.0562 | 8.29 |
| Degeneracy NBV | 0.4988 | 0.4913 | 0.4837 | 9.2 | 0.0627 | 9.71 |
| Feature FMQ | 0.4242 | 0.4169 | 0.4151 | 6.0 | 0.0627 | 7.85 |
| Gain frontier | 0.4778 | 0.4720 | 0.4769 | 8.2 | 0.0585 | 9.81 |
| Normal raster | 0.4616 | 0.4580 | 0.4583 | 10.0 | 0.0425 | 8.00 |
| 3DGS-splat NBV | 0.2735 | 0.2720 | 0.2758 | 6.5 | 0.0408 | 2.51 |
| Yang degen. NBV | 0.2744 | 0.2776 | 0.2677 | 2.2 | 0.0647 | 2.08 |

Under the common execution gate, the strongest baseline in mean coverage on development is the full-budget Yang score (0.5988 on stress), while Yang's native early-stopping criterion executes only 2.17 views on average under stress and reaches 0.2677 effective coverage (Fig. 3a). This confirms that comparing MIF-ARM solely against native early-stopped NBV variants would overstate coverage improvements; the full-budget Yang score is therefore treated as the strongest coverage competitor.

### 6.2 Reflectance-belief, diversity and sensitivity mechanisms

**Table 5.** World-model and reflectance-belief feedback study on development parts (5 seeds, budget K = 10). Extended precision and prefix-AUC metrics appear in Table S14.

| Feedback variant | Eff. (spat.) | Feat. eff. (spat.) | Eff. (stress) | Fused $u_c$ (stress, mm) | RMSE (stress, mm) |
|:---|:---:|:---:|:---:|:---:|:---:|
| Open loop (no feedback, no prior) | 0.5389 | 0.4848 | 0.5488 | 0.0461 | 0.0507 |
| Model-state coverage, nominal belief | 0.5866 | 0.5832 | 0.5906 | 0.0510 | 0.0556 |
| Observed-state coverage, nominal belief | 0.5882 | 0.5851 | 0.5984 | 0.0506 | 0.0551 |
| Hybrid feedback | 0.5858 | 0.5809 | 0.6077 | 0.0506 | 0.0555 |
| Model belief, sigma_rho = 0.25 | 0.5840 | 0.5872 | 0.5959 | 0.0487 | 0.0530 |
| Posterior belief, sigma_rho = 0.15 | 0.5801 | 0.5802 | 0.6075 | 0.0484 | 0.0530 |
| Posterior belief, sigma_rho = 0.25 | 0.5817 | 0.5811 | 0.6085 | 0.0486 | 0.0530 |
| Posterior belief, sigma_rho = 0.40 | 0.5803 | 0.5805 | 0.5984 | 0.0505 | 0.0546 |
| Posterior belief, prior mean 0.5 | 0.5802 | 0.5804 | 0.6050 | 0.0494 | 0.0537 |

Table 5 isolates the contribution of posterior feedback on the development workpieces under photometric stress. The open-loop variant (no posterior update and no Gaussian confidence prior) reaches 0.5488 mean effective coverage. Closing the loop with model-state coverage and a nominal reflectance belief raises this to 0.5906; observed-state coverage with a nominal belief gives 0.5984, hybrid feedback gives 0.6077, and the posterior coverage state with $\sigma_\rho = 0.25$ (the reference preset) gives 0.6085. Every feedback variant therefore improves on open-loop control by 0.042--0.060 effective coverage, whereas the spread among the four feedback variants is only 0.018. Comparing model belief with posterior belief at the same $\sigma_\rho = 0.25$ separates the effect of the coverage-state definition from the effect of the reflectance tilt weight, and $\sigma_\rho \in [0.15, 0.40]$ and prior-mean $0.5$ variants in the same table show the result to be insensitive to the belief hyperparameters. These are development-workpiece comparisons and serve to choose the feedback mechanism, not as held-out evidence.

**Table 6.** D-optimal diversity weight w_div and moment direction mode on development parts (viewing direction vs. surface normal; 3 seeds).

| Moment mode | $w_{\mathrm{div}}$ | Eff. (spat.) | Eff. (stress) | Fused $u_c$ (mm) | Travel (stress, rad) |
|:---|:---:|:---:|:---:|:---:|:---:|
| Viewing direction | 0.0 | 0.5672 | 0.5756 | 0.0511 | 11.80 |
| Surface normal | 0.0 | 0.5672 | 0.5756 | 0.0511 | 11.80 |
| Viewing direction | 0.2 | 0.5671 | 0.5897 | 0.0502 | 11.91 |
| Surface normal | 0.2 | 0.5670 | 0.5925 | 0.0523 | 12.44 |
| Viewing direction | 0.4 | 0.5816 | 0.5974 | 0.0488 | 11.92 |
| Surface normal | 0.4 | 0.5904 | 0.6025 | 0.0509 | 12.38 |
| Viewing direction | 0.6 | 0.5820 | 0.6084 | 0.0486 | 12.83 |
| Surface normal | 0.6 | 0.5845 | 0.6064 | 0.0492 | 13.78 |
| Viewing direction | 0.8 | 0.5969 | 0.6014 | 0.0499 | 12.89 |
| Surface normal | 0.8 | 0.5854 | 0.5908 | 0.0506 | 13.25 |
| Viewing direction | 1.2 | 0.5892 | 0.6102 | 0.0483 | 13.18 |
| Surface normal | 1.2 | 0.5887 | 0.6086 | 0.0504 | 13.98 |

**Table 7.** Metrology metric audit under stress (development parts, 5 seeds). Common-mask RMSE shows mean RMSE (MIF-ARM preset vs. baseline) restricted pairwise to probes measured by both.

| Method | Eff. cov. | Naive RMSE (mm) | Fused $u_c$ (mm) | Common-mask RMSE (mm) | Views |
|:---|:---:|:---:|:---:|:---:|:---:|
| Normal raster | 0.4583 | 0.0471 | 0.0425 | 0.0496 vs 0.0455 | 10.0 |
| Vis.-cone cover | 0.4685 | 0.0617 | 0.0562 | 0.0505 vs 0.0604 | 8.3 |
| Greedy NBV | 0.5361 | 0.0594 | 0.0540 | 0.0500 vs 0.0576 | 8.5 |
| Degeneracy NBV | 0.4837 | 0.0689 | 0.0627 | 0.0506 vs 0.0668 | 9.2 |
| Yang degen. NBV | 0.2677 | 0.0676 | 0.0647 | 0.0477 vs 0.0661 | 2.2 |
| Yang score (full budget) | 0.5988 | 0.0610 | 0.0552 | 0.0511 vs 0.0581 | 10.0 |
| MIF-ARM (preset) | 0.6085 | 0.0530 | 0.0486 | ref. | 10.0 |

*Note.* Naive surviving-only RMSE and fused $u_c$ are computed over each method's own fused probes; common-mask RMSE eliminates subset-selection asymmetry.

To test whether Yang's degeneracy early-stopping behaviour is an artefact of a single hand-tuned threshold, a threshold-sensitivity sweep considers $\gamma_{\mathrm{obs}} \in \{0.001, 0.002, 0.005\}$ and $\gamma_{\mathrm{ov}} \in \{0.30, 0.45, 0.60\}$ (9 grid combinations), normal-direction threshold $\gamma_n \in \{0.01, 0.04\}$ and observation/information weights following the sensitivity protocol style of Yang et al. [16] (Table IX therein), alongside MIF-ARM model-belief early stopping at target effective coverage $\tau \in \{0.45, 0.55, 0.65\}$. Across the 12 early-stopped Yang threshold configurations on development spatial albedo, mean effective coverage ranges from 0.2441 (gamma_n = 0.01) to 0.4093 (gamma_n = 0.04) with mean executed views between 2.17 and 4.17, whereas filling the budget with the same view score yields 0.5820 for the MIF-ARM preset. Full threshold-sensitivity tables are reported in Table S13 of the Supplementary Information.

A notable mechanistic observation from the threshold sweep is that all 9 ($\gamma_{\mathrm{obs}}$, $\gamma_{\mathrm{ov}}$) combinations produce an identical stopping prefix (spatial effective-coverage spread < 0.0001 across the grid). In our implementation of the joint trigger, a view iteration continues while *any* of the three degeneracy conditions holds, so stopping occurs at the first view where all three are simultaneously satisfied. Over this parameter grid the normal-direction conditioning threshold $\gamma_n$ is the rate-limiting criterion: changing $\gamma_n$ from 0.01 to 0.04 shifts mean executed views from 2.17 to 4.17, whereas the observability and overlap thresholds were already crossed within that prefix. This explains why global coverage saturation of registration-oriented stopping cannot be cured by small local tweaks of $\gamma_{\mathrm{obs}}$ alone.

**Table 8.** Self-collision and interpolated-segment safety audit on development parts under spatial albedo, for the multi-shell pool used in the main study and for the narrower single-shell cumulative upgrade sequence. Violation counts are summed over 18 trajectories per method in the multi-shell block and 30 trajectories per configuration in the single-shell block; the post-hoc audit independently re-evaluates 11 interior points per segment (t = k/12, k = 1..11) with self-collision forced ON for every configuration.

| Planner / gate variant | Eff. cov. | Travel (rad) | Station collisions/self | Interp. unsafe checks / total |
|:---|:---:|:---:|:---:|:---:|
| Multi-shell: full gate (self-collision + segment) | 0.5820 | 12.07 | 0 | 0 / 1782 (0.00%) |
| Multi-shell: segment gate disabled | 0.5747 | 12.24 | 0 | 0 / 1782 (0.00%) |
| Multi-shell: self-collision gate disabled | 0.5811 | 12.08 | 0 | 0 / 1782 (0.00%) |
| Multi-shell: both gates disabled | 0.5747 | 12.24 | 0 | 0 / 1782 (0.00%) |
| Multi-shell: Greedy NBV, segment gate disabled | 0.5327 | 10.65 | 0 | 45 / 1485 (3.03%) |
| Multi-shell: visibility-cone cover, segment gate disabled | 0.4648 | 8.64 | 0 | 18 / 1485 (1.21%) |
| Single-shell cumulative: legacy configuration | 0.5167 | 10.58 | 0 | 85 / 2970 (2.86%) |
| single-shell: + rectangular FOV gate | 0.5094 | 10.92 | 0 | 105 / 2970 (3.54%) |
| single-shell: + flange-referenced image basis | 0.5044 | 10.77 | 0 | 105 / 2970 (3.54%) |
| single-shell: + FK camera basis | 0.5345 | 12.79 | 0 | 155 / 2970 (5.22%) |
| single-shell: + roll-offset search | 0.5518 | 12.89 | 0 | 105 / 2970 (3.54%) |
| single-shell: + self-collision and segment gates | 0.5528 | 12.94 | 0 | 0 / 2970 (0.00%) |
| single-shell: full reference preset | 0.5817 | 12.07 | 0 | 0 / 2970 (0.00%) |

Table 8 summarises a post-hoc safety audit on development parts. In the single-shell block, the cumulative configurations without the full safety gate accumulated 85--155 failing interior points along interpolated transitions, which dropped to 0 as soon as self-collision and segment checks were enabled. On the multi-shell pool, the four MIF gate variants recorded interpolation failures of 0, 0, 0 and 0 respectively, whereas the two baseline NBV runs with their segment gate disabled recorded 45 and 18 unsafe interior points. We therefore retain self-collision and 11-point segment gates for execution validity and tail-risk containment, even when pool-level pre-filtering on well-conditioned shells already keeps mean collision exposure low. The post-hoc audit counts an interior point as failed if it violates *any* feasibility condition (joint limits, singularity margin, environment clearance, table clearance or self-collision), not solely self-collision.

These mechanism sweeps were run under the reference preset, not under the final frozen configuration. Outer-weight joint refinement (13 configurations) reaches its best mean stress effective coverage of 0.6084 at w_div = 0.6, w_info = 0.4, lambda_move = 0.3. Trust-region inner-loop tuning (19 configurations on spatial and stress regimes) confirms that small-step trust regions outperform disabling manifold refinement: turning off inner refinement yields 0.5896 stress coverage compared with 0.6064 for the best trust-region setting. Gaussian-prior scale and feedback ablation gives stress effective coverage 0.6084 with the Gaussian prior enabled versus 0.6078 with it disabled; full tables appear in Table S15 of the Supplementary Information. Because these sweeps did not evaluate the final $w_{\mathrm{cov}}=4.0$ and $\lambda_{\mathrm{move}}=0.02$ combination, they are used as mechanism evidence rather than as the provenance of the frozen values.

Two features of these development sweeps deserve emphasis because they anticipate unresolved results on held-out parts. First, the Gaussian-prior ablation at the reference preset changes stress coverage only from 0.6078 (prior disabled) to 0.6084 (prior enabled), a difference of +0.0006. In the held-out ablation (Section 6.6), removing the same prior changes coverage by 0.0227 in favour of the full model (95% CI $[+0.0075, +0.0379]$, six-part Wilcoxon $p = 0.0312$), the only resolved effect among eleven held-out ablations. The two estimates come from different configurations (reference preset versus frozen parameter set), part sets and draws, and differ by roughly an order of magnitude; we report both, treat the held-out estimate as the one relevant to the claims, and flag the discrepancy as unresolved pending independent replication (Section 6.9). Second, the outer-weight and inner-loop sweeps are non-monotonic across neighbouring settings (for example, $w_{\mathrm{div}}$ between 0.4 and 1.2 in Table 6), which is why we do not interpret small stress-coverage differences between mechanism variants as reliable rankings.

One-at-a-time ±20% hyperparameter sensitivity (following the protocol of Yang et al.'s Table IX [16]) perturbs eight parameters ($w_{\mathrm{cov}}$, $w_{\mathrm{info}}$, $w_{\mathrm{div}}$, $\lambda_{\mathrm{move}}$, coverage decay exponent, Gaussian kernel bandwidth, belief prior width and precision weight) on three photometric regimes. On stress albedo, the largest absolute shift from the unperturbed candidate effective coverage (0.6084) across all ±20% perturbations is 0.0158 (all values and 95% spreads in Table S17).

### 6.3 Parameter freezing and development confirmation

Parameter selection used development parts only. A pre-freeze confirmation compared five candidate configurations across all three regimes (540 runs, five seeds). The reference preset reached mean effective coverage 0.5868 (nominal), 0.5817 (spatial) and 0.6085 (stress), whereas the selected configuration ($w_{\mathrm{cov}}=4.0$, $\lambda_{\mathrm{move}}=0.02$) reached 0.6034, 0.5999 and 0.6068; the full-budget Yang score reached 0.6006 and 0.5988 on the corresponding nominal and stress runs. The selection record states: *On the 6 development workpieces with 5 random seeds per photometric regime (pre-freeze confirmation, 540 runs), w_cov=4.0 and lambda_move=0.02 (selected from the outer-weight sweep and the motion-weight study) gave the highest three-regime mean effective coverage (0.6034 versus 0.5987 for the strongest full-budget baseline, with positive mean differences in every regime: +0.0028 nominal, +0.0034 spatial and +0.0079 stress), higher mean feature effective coverage (0.5973 versus 0.5903), lower model-based fused uncertainty in all three regimes (0.0288/0.0335/0.0500 mm versus 0.0308/0.0361/0.0552 mm, regime mean 0.0374 versus 0.0407 mm), 33.0% shorter joint travel (13.23 versus 19.76 rad) and roughly half the cold planning time (28.2 versus 54.3 s). By contrast the unmodified reference preset trailed the full-budget Yang score on nominal and spatial effective coverage (-0.0137 and -0.0149).* The canonical parameter dictionary was hashed with SHA-256 (90e96b8303bb94a9…, full digest in Table S1 and code hashes in Table S2) and written to the frozen-parameter file. The frozen model then reached development effective coverage 0.6034 (nominal), 0.5999 (spatial) and 0.6068 (stress). All subsequent held-out experiments load this immutable file and verify the digest before running.

**Development-to-held-out reversal.** On the six development parts the selected configuration exceeded the full-budget Yang score in all three regimes (+0.0028 nominal, +0.0034 spatial, +0.0079 stress), which was the stated reason for selecting it. On the six held-out parts the ordering reverses: MIF-ARM reaches 0.3640 versus 0.3961 under stress (difference -0.0321) and 0.3604 versus 0.3902 under spatial albedo. The coverage levels themselves also drop: the strongest planners reach about 0.58--0.61 mean coverage on the development set but only 0.35--0.40 on the held-out set, and across all methods held-out coverage spans 0.18--0.40. MIF-ARM's per-part held-out mean ranges from 0.16 (turntable_220) to 0.67 (fanuc_base) (Table 12). The held-out set contains several large or thin parts (car_door 920×540×16 mm, battery_tray 640×490×97 mm, linear_rail 600×150×53 mm, turntable_220 253×220×30 mm) whose surface-to-view ratio demands wide travel, whereas the development set is dominated by compact bodies. A selection rule that maximises mean coverage on six easy development parts therefore need not preserve ranking on six harder, flatter held-out parts. Hash-locking excludes information leakage but does not exclude selection overfitting at this sample size; with only six development parts we could not run a nested hold-out selection. We report the reversal as a substantive finding about development-based selection and return to it in Section 6.9.

### 6.4 Primary held-out generalisation benchmark

We now report the primary evidence on the six strictly held-out workpieces (fanuc_base, turntable_220, linear_rail, battery_tray, shock_tower, car_door), none of which contributed to parameter tuning or placement-specific rule design for MIF-ARM. Every method runs on the identical AUBO i10 placements, reference probe sets and 11-point segment-safety gate for budgets $K = 10$ and 5 draw seeds, giving $n = 30$ paired cells per method and regime across all 10 methods and 3 photometric regimes (900 executed trajectories in total).

![**Figure 4.** Main benchmark on the six strictly held-out workpieces (AUBO i10, 5 seeds, budget K = 10) under the spatial albedo regime: effective coverage, ceiling-normalised effective coverage, feature effective coverage, surviving-probe RMSE, model-based fused standard uncertainty $u_c$ and open-path joint travel. Bar colours are consistent across all figures (MIF-ARM teal; baselines from blue through grey to dark red and pink). Error bars denote ±1 SD over the 30 paired (part, seed) runs. Mean values are listed in Table 9; corresponding stress and nominal regime tables appear in Tables S4–S6. Because between-part variation dominates the error bars, paired differences with part-cluster intervals are reported in Table 10 and Table 11.](figures/fig_v2_4_main_benchmark.png){ width=84% }

**Table 9.** Held-out benchmark on 6 unseen workpieces with AUBO i10 (budget K = 10, 5 seeds, mean values over n = 30 runs). Methods are ordered with the proposed method first, then baseline classes. Full mean ± SD values for all three regimes are in Supplementary Tables S4–S6; effective-coverage paired tests and pairwise common-mask RMSE for MIF-ARM against every baseline are given in the statistical comparison tables immediately below.

| Method | Eff. (spat.) | Eff/$U_{\mathrm{geom}}$ (spat.) | Feat. eff. (spat.) | Eff. (stress) | Fused $u_c$ (mm, stress) | Travel (rad, stress) | Views (stress) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| MIF-ARM | 0.3604 | 0.740 | 0.2810 | 0.3640 | 0.0499 | 9.9 | 10.0 |
| Greedy NBV | 0.3435 | 0.728 | 0.2611 | 0.3490 | 0.0525 | 7.6 | 9.7 |
| Vis.-cone cover | 0.3257 | 0.688 | 0.2408 | 0.3224 | 0.0560 | 8.8 | 9.5 |
| Degeneracy NBV | 0.3010 | 0.635 | 0.2183 | 0.2886 | 0.0609 | 11.3 | 10.0 |
| Feature FMQ | 0.2653 | 0.561 | 0.2219 | 0.2691 | 0.0607 | 8.3 | 6.3 |
| Gain frontier | 0.2822 | 0.596 | 0.1933 | 0.2843 | 0.0530 | 9.4 | 9.5 |
| Normal raster | 0.3189 | 0.667 | 0.2436 | 0.3252 | 0.0524 | 8.1 | 10.0 |
| 3DGS-splat NBV | 0.1766 | 0.417 | 0.1227 | 0.1779 | 0.0453 | 1.6 | 6.0 |
| Yang score (full budget) | 0.3902 | 0.808 | 0.3003 | 0.3961 | 0.0569 | 16.5 | 10.0 |
| Yang degen. NBV | 0.2848 | 0.639 | 0.1953 | 0.2614 | 0.0693 | 8.0 | 6.2 |

**Table 10.** Statistical comparison of frozen MIF-ARM against each baseline on held-out parts (spatial albedo). Positive Δ and CI mean MIF-ARM achieves higher effective coverage. Holm p is family-wise adjusted over 9 baselines at the seed level; part-level Wilcoxon is computed over 6 independent workpiece means; W/L is the win/loss count over the 30 paired seeds and r is the matched-pairs rank-biserial correlation (positive favours MIF-ARM). Last column gives pairwise common-mask RMSE (MIF-ARM / baseline, mm).

| Baseline | Δ Eff. (MIF − base) | Part-cluster 95% CI | Holm $p$ (seed) | Part Wilcoxon $p$ | W/L (seeds) | Rank-biserial $r$ | Common-mask RMSE |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Greedy NBV | +0.0168 | $[-0.0085, +0.0485]$ | 0.1644 | 0.5625 | 16/14 | +0.36 | 0.0373/0.0354 |
| Vis.-cone cover | +0.0347 | $[+0.0042, +0.0678]$ | 0.0018 | 0.1562 | 24/6 | +0.72 | 0.0378/0.0400 |
| Degeneracy NBV | +0.0594 | $[+0.0140, +0.1055]$ | 0.0010 | 0.1562 | 20/10 | +0.76 | 0.0376/0.0436 |
| Feature FMQ | +0.0951 | $[+0.0491, +0.1476]$ | 1.7e-08 | 0.0312 | 30/0 | +1.00 | 0.0369/0.0425 |
| Gain frontier | +0.0782 | $[+0.0194, +0.1447]$ | 8.0e-05 | 0.0938 | 25/5 | +0.83 | 0.0338/0.0359 |
| Normal raster | +0.0415 | $[+0.0207, +0.0700]$ | 4.6e-05 | 0.0625 | 25/5 | +0.94 | 0.0380/0.0361 |
| 3DGS-splat NBV | +0.1838 | $[+0.0715, +0.3133]$ | 1.4e-05 | 0.0312 | 30/0 | +1.00 | 0.0381/0.0305 |
| Yang score (full budget) | -0.0298 | $[-0.0544, -0.0106]$ | 3.3e-05 | 0.0625 | 2/28 | -0.96 | 0.0375/0.0387 |
| Yang degen. NBV | +0.0756 | $[-0.0096, +0.2078]$ | 0.1644 | 0.5625 | 15/15 | +0.35 | 0.0368/0.0465 |

**Table 11.** Statistical comparison of frozen MIF-ARM against each baseline on held-out parts (photometric stress). Positive Δ and CI mean MIF-ARM achieves higher effective coverage. Holm p is family-wise adjusted over 9 baselines at the seed level; part-level Wilcoxon is computed over 6 independent workpiece means; W/L is the win/loss count over the 30 paired seeds and r is the matched-pairs rank-biserial correlation (positive favours MIF-ARM). Last column gives pairwise common-mask RMSE (MIF-ARM / baseline, mm).

| Baseline | Δ Eff. (MIF − base) | Part-cluster 95% CI | Holm $p$ (seed) | Part Wilcoxon $p$ | W/L (seeds) | Rank-biserial $r$ | Common-mask RMSE |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Greedy NBV | +0.0149 | $[-0.0198, +0.0582]$ | 1.0000 | 1.0000 | 10/20 | +0.10 | 0.0548/0.0553 |
| Vis.-cone cover | +0.0415 | $[+0.0018, +0.0915]$ | 0.0018 | 0.1562 | 25/5 | +0.72 | 0.0544/0.0604 |
| Degeneracy NBV | +0.0753 | $[+0.0221, +0.1377]$ | 0.0001 | 0.0938 | 25/5 | +0.83 | 0.0541/0.0665 |
| Feature FMQ | +0.0949 | $[+0.0368, +0.1597]$ | 1.7e-08 | 0.0312 | 30/0 | +1.00 | 0.0550/0.0658 |
| Gain frontier | +0.0797 | $[+0.0220, +0.1353]$ | 0.0004 | 0.0938 | 25/5 | +0.83 | 0.0487/0.0562 |
| Normal raster | +0.0388 | $[+0.0034, +0.0810]$ | 0.0018 | 0.2188 | 20/10 | +0.70 | 0.0560/0.0555 |
| 3DGS-splat NBV | +0.1861 | $[+0.0534, +0.3325]$ | 1.4e-05 | 0.0312 | 30/0 | +1.00 | 0.0606/0.0492 |
| Yang score (full budget) | -0.0321 | $[-0.0573, -0.0046]$ | 0.0001 | 0.0938 | 5/25 | -0.83 | 0.0545/0.0603 |
| Yang degen. NBV | +0.1026 | $[-0.0255, +0.3005]$ | 1.0000 | 1.0000 | 10/20 | +0.10 | 0.0534/0.0739 |

Table 9, Fig. 4 and Fig. 5 summarise held-out performance. Four observations stand out. First, **registration early stopping limits dimensional completeness**: Yang's native degeneracy-aware criterion stops after 6.17 views on average on stress workpieces and achieves 0.2614 effective coverage, well below budget-filling coverage planners such as Greedy NBV (0.3490) and the same Yang view score executed to the full budget (0.3961 on stress).

Second, **coverage leadership on unseen parts does not automatically follow from development-stage selection**. Against the strongest full-budget baseline by mean stress coverage (the Yang view score at full budget, 0.3961 stress coverage), MIF-ARM obtains 0.3640 mean effective coverage, which is lower than that baseline: difference -0.0321 with part-cluster bootstrap 95% CI $[-0.0573, -0.0046]$ (Holm-adjusted seed-level Wilcoxon $p = 0.0001118$, conservative 6-part Wilcoxon $p = 0.0938$, W/L over 30 paired runs = 5/25). The part-cluster interval excludes zero while the conservative 6-part Wilcoxon test remains above 0.05, so evidence for the difference is consistent across part-cluster intervals and seed-level tests but limited by having only six independent workpiece clusters. The same qualitative ordering holds on spatial albedo (MIF-ARM 0.3604 vs. 0.3902, difference -0.0298, CI $[-0.0544, -0.0106]$) and nominal albedo (MIF-ARM 0.3631 vs. best baseline 0.3947). Per-part results reinforce the point: MIF-ARM achieves the highest mean effective coverage on only one of the six held-out workpieces (fanuc_base) in both spatial and stress regimes, while the full-budget Yang score is best on the other five (Table 12). Relative to conventional Greedy NBV (0.3490 on stress), MIF-ARM's stress coverage difference is +0.0149 (CI $[-0.0198, +0.0582]$, part Wilcoxon p = 1.0000).

Third, **precision and motion efficiency must be read jointly with coverage**. Mean model-based fused standard uncertainty under stress is 0.0499 mm for MIF-ARM versus 0.0569 mm for the Yang view score at full budget (paired difference -0.00697 mm, part-cluster CI $[-0.01646, +0.00091]$ mm, part Wilcoxon $p = 0.4375$). Because this interval includes zero, a precision advantage over the strongest coverage baseline is not established; the point estimate is lower by about 14% but remains suggestive. Pairwise common-mask RMSE is mixed: MIF-ARM is lower (better) than the full-budget Yang score (spatial: 0.0375 vs. 0.0387 mm); Greedy NBV (stress: 0.0548 vs. 0.0553 mm); the full-budget Yang score (stress: 0.0545 vs. 0.0603 mm), while it is higher (worse) than Greedy NBV (spatial: 0.0373 vs. 0.0354 mm); Normal raster (spatial: 0.0380 vs. 0.0361 mm); 3DGS-splat NBV (spatial: 0.0381 vs. 0.0305 mm); Normal raster (stress: 0.0560 vs. 0.0555 mm); 3DGS-splat NBV (stress: 0.0606 vs. 0.0492 mm). These two accuracy metrics answer different questions: fused $u_c$ propagates only the inverse-variance-weighted per-return standard deviation of surviving probes (Type A terms) and therefore falls when high-confidence close-up returns dominate, whereas common-mask RMSE compares each commonly measured probe with the reference and also reflects geometric bias and sampling density. A lower fused $u_c$ therefore does not imply a lower common-mask RMSE. Open-path joint travel on stress is 9.93 rad for MIF-ARM, 40.0% shorter than the full-budget Yang score (paired part Wilcoxon p = 0.0312, CI $[-9.42, -3.91]$ rad, W/L = 30/0); it is longer than that of Greedy NBV (9.93 vs. 7.65 rad; paired difference +2.28 rad, part Wilcoxon p = 0.2188). Individual workpiece heterogeneity (Table 12) reveals which geometries favour each approach rather than hiding trade-offs behind a single grand mean.

Fourth, **coverage comparisons depend on the joint-travel budget**. At $K=10$ the full-budget Yang score uses 16.55 rad versus 9.93 rad for MIF-ARM. Linear interpolation of the three-seed budget means shows that at MIF-ARM's $K=8$ travel (8.53 rad), MIF-ARM reaches 0.3491, Greedy NBV 0.3537 and the interpolated Yang score 0.3222; at MIF-ARM's $K=10$ travel (9.93 rad), MIF-ARM reaches 0.3640 and the interpolated Yang score 0.3368, whereas Greedy NBV's largest tested travel is 9.83 rad (not available at 9.93 rad). These interpolated values are approximate (three seeds per budget, piecewise-linear between $K=4,6,8,10,12$) and do not replace a travel-budgeted baseline; they show that coverage ordering is not uniform at matched travel.

**Table 12.** Per-workpiece mean effective coverage of MIF-ARM and the best-performing method on each held-out part (5 seeds each). Full 10-method per-part breakdowns are in Tables S7 and S8.

| Held-out workpiece | MIF eff. (spat.) | Best method (spat.) | MIF eff. (stress) | Best method (stress) |
|:---|:---:|:---:|:---:|:---:|
| fanuc_base | 0.6652 | MIF-ARM | 0.6955 | MIF-ARM |
| turntable_220 | 0.1676 | Yang score (full budget) | 0.1590 | Yang score (full budget) |
| linear_rail | 0.2969 | Yang score (full budget) | 0.3064 | Yang score (full budget) |
| battery_tray | 0.2251 | Yang score (full budget) | 0.1887 | Yang score (full budget) |
| shock_tower | 0.4551 | Yang score (full budget) | 0.4893 | Yang score (full budget) |
| car_door | 0.3523 | Yang score (full budget) | 0.3449 | Yang score (full budget) |

*Note.* Ties are broken by listing order. On car_door and linear_rail Yang's early-stopping criterion does not trigger before the budget, so the early-stopped and full-budget Yang scores are identical there; the tie is shown under the full-budget label.

![**Figure 5.** Qualitative held-out surface measurement and viewpoint comparison under photometric stress. Teal facets are reference-probe-confirmed measured surface area; coral facets are unmeasured low-reflectance patches and pale beige facets are other unmeasured surface. Camera frusta are drawn as translucent cones whose colours cycle with view order; the orange polyline and numbered circular markers show the executed camera-station sequence, and the robot arm shows the final joint configuration. Rows show two held-out parts and one development reference part (not used for this test). On the inner car-door panel Yang's original early-stopping criterion did not trigger before the budget, so its column coincides with the full-budget Yang column; MIF-ARM is not the best method on every individual part (for example, on this panel it trails Greedy NBV and Yang, and on the shock tower it trails the full-budget Yang score while using about half its joint travel).](figures/fig_v2_5_qualitative_3d.png){ width=100% }

![**Figure 6.** (a) Posterior-feedback state and reflectance-belief variants on development parts under spatial and photometric stress albedo, shown as mean ± 1 SD (n = 30 paired runs) connected per albedo regime; the vertical axis is truncated to 0.38–0.78 to resolve the small between-variant differences. (b) Coverage–joint-travel Pareto landscape on held-out photometric stress; each bubble is a method mean and bubble area increases with model-based fused standard uncertainty $u_c$ (a size key is printed inside the panel), so larger bubbles indicate higher measurement uncertainty. Axes in (b) are truncated to the data range.](figures/fig_v2_6_closed_loop_pareto.png){ width=100% }

### 6.5 Cross-arm transfer with reach-verified placement

**Table 13.** Cross-arm frozen-parameter generalisation across all 12 workpieces with automatic reach-verified placement per arm (5 seeds per arm and part).

| Method | Spat. i10 | Spat. i7 | Spat. i5 | Stress i10 | Stress i7 | Stress i5 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| MIF-ARM | 0.4802 | 0.3855 | 0.4265 | 0.4854 | 0.3805 | 0.4334 |
| Greedy NBV | 0.4367 | 0.2998 | 0.3646 | 0.4426 | 0.2978 | 0.3650 |
| Vis.-cone cover | 0.3970 | 0.2848 | 0.3568 | 0.3955 | 0.2835 | 0.3598 |
| Degeneracy NBV | 0.3961 | 0.2801 | 0.3637 | 0.3862 | 0.2695 | 0.3538 |
| Yang score (full budget) | 0.4934 | 0.3711 | 0.4356 | 0.4975 | 0.3643 | 0.4316 |

Reach-verified automatic placement prevents degenerate cross-arm comparisons caused by placing a part outside an arm's workspace. Table 13 and Fig. 8a report frozen parameters without any per-arm re-tuning: on AUBO i10 (MIF-ARM 0.4854 vs. best tested baseline 0.4975); on AUBO i7 (MIF-ARM 0.3805 vs. best tested baseline 0.3643); on AUBO i5 (MIF-ARM 0.4334 vs. best tested baseline 0.4316). The strongest tested baseline on each arm is the full-budget Yang score. Mean stress-coverage differences from that baseline are small and not uniformly resolved: on AUBO i10 -0.0121 (part-cluster CI $[-0.0330, +0.0082]$, six-part Wilcoxon p = 0.3013); on AUBO i7 +0.0162 (part-cluster CI $[+0.0007, +0.0354]$, six-part Wilcoxon p = 0.2036); on AUBO i5 +0.0018 (part-cluster CI $[-0.0193, +0.0270]$, six-part Wilcoxon p = 0.9697). The part-cluster intervals include zero on i10 and i5, and on i7 the interval only just excludes zero while the six-part Wilcoxon test is non-significant. Against Greedy NBV, Vis.-cone cover and Degeneracy NBV, MIF-ARM's mean stress coverage is higher on all three arms and most part-cluster intervals exclude zero (Table S16), but these are not the strongest coverage competitors. Under photometric stress, MIF-ARM joint travel is 10.8 rad on i7 and 11.9 rad on i5, about half the full-budget Yang score's 21.1 and 23.4 rad and similar to Greedy NBV (Table S16); on i10 the corresponding travel is 11.6 rad versus 18.2 rad for the full-budget Yang score. On the reach-constrained arms the clear separation is therefore shorter travel rather than higher mean coverage. As a pre-freeze check on development parts under spatial albedo, the reference candidate achieved effective coverage of 0.5820, 0.4559 and 0.5076 on i10, i7 and i5 respectively (versus Greedy NBV 0.5301, 0.3669 and 0.4121); all three arms beat Greedy NBV in spatial coverage before parameter freezing, while all three arms remain at or below the full-budget Yang score.

### 6.6 Held-out module ablation

![**Figure 7.** Forest plot of paired change in effective coverage (ablated variant minus frozen full MIF-ARM) on held-out workpieces under photometric stress (5 seeds, six parts). Bars show mean differences and whiskers show 95% part-cluster bootstrap confidence intervals (2000 resamples, seed 202701, identical to Table 14). Negative shifts indicate a performance drop when the module is removed; dark teal marks intervals that exclude zero on the negative side, grey marks intervals spanning zero, and coral marks positive mean shifts.](figures/fig_v2_7_ablation.png){ width=100% }

**Table 14.** Held-out module ablation (6 unseen parts, 5 seeds): change in effective coverage (ablation minus full frozen model, where ablation minus full < 0 means the module contributes positively to coverage). CIs, fused $u_c$ values and Wilcoxon p refer to photometric stress. The *Gaussian confidence prior* is the flattened Gaussian point-density weighting of executed returns, whereas the *posterior reflectance belief* is the 32-level grid posterior; both are defined in Section 4.1 and are distinct modules.

| Removed / modified module | Δ Eff. (stress) | Δ Eff. 95% CI (stress) | Δ Eff. (spat.) | Ablated $u_c$ (mm) | Part Wilcoxon $p$ |
|:---|:---:|:---:|:---:|:---:|:---:|
| w/o manifold inner refinement | -0.0220 | $[-0.0532, +0.0080]$ | -0.0229 | 0.0484 | 0.5625 |
| task-only field (no measurement modulation) | -0.0106 | $[-0.0222, -0.0001]$ | -0.0079 | 0.0481 | 0.2188 |
| w/o posterior feedback | -0.0092 | $[-0.0314, +0.0073]$ | -0.0076 | 0.0489 | 0.8438 |
| w/o Gaussian confidence prior | -0.0227 | $[-0.0379, -0.0075]$ | -0.0071 | 0.0493 | 0.0312 |
| circle FOV field + world basis | -0.0153 | $[-0.0387, +0.0065]$ | -0.0120 | 0.0519 | 0.6875 |
| w/o flange roll optimisation | +0.0063 | $[-0.0025, +0.0142]$ | +0.0021 | 0.0493 | 0.2188 |
| w/o D-optimal diversity ($w_{\mathrm{div}}=0$) | -0.0150 | $[-0.0367, +0.0067]$ | -0.0155 | 0.0524 | 0.3125 |
| w/o posterior reflectance belief (model state) | -0.0118 | $[-0.0389, +0.0095]$ | -0.0100 | 0.0523 | 0.8438 |
| observed-only residual instead of posterior | -0.0082 | $[-0.0368, +0.0161]$ | -0.0051 | 0.0533 | 1.0000 |
| legacy normal-shell pool (490 mm) | -0.0053 | $[-0.0198, +0.0102]$ | -0.0110 | 0.0512 | 0.8438 |
| w/o self-collision & segment safety | -0.0045 | $[-0.0111, +0.0004]$ | +0.0019 | 0.0490 | 0.3750 |

Fig. 7 and Table 14 report single-module removals from the frozen configuration on the *held-out* parts, so no ablation choice was tuned for this test. In Table 14, Δ is consistently reported as ablation minus full MIF-ARM (negative Δ = removing the module hurts coverage), whereas in the sentences below we quote the positive contribution full minus ablation for readability. Variants whose removal lowers mean held-out stress coverage by more than 0.002 with a 95% part-cluster bootstrap interval strictly above zero for the positive contribution (full minus ablation) are: removing the Gaussian confidence prior ($+0.0227$, 95% CI $[+0.0075, +0.0379]$, part Wilcoxon $p = 0.0312$); using the task-only field (no measurement modulation) ($+0.0106$, 95% CI $[+0.0001, +0.0222]$, part Wilcoxon $p = 0.2188$). Evidence is strongest for removing the Gaussian confidence prior (conservative six-part Wilcoxon $p \leq 0.05$). For using the task-only field (no measurement modulation) the bootstrap lower bound excludes zero only marginally while the six-part Wilcoxon test remains above 0.05, so the contribution is suggestive rather than established. Conversely, removing or modifying some modules increased mean stress coverage relative to the full model on these six held-out parts (ablation minus full: removing flange roll optimisation (+0.0063, 95% CI $[-0.0025, +0.0142]$, part Wilcoxon $p = 0.2188$)); these intervals include zero, so the sign reversal is best read as neutral-to-mildly-negative evidence for the module rather than a demonstrated improvement.Modest positive mean contributions whose part-cluster interval still includes zero are not treated as resolved: removing the manifold inner refinement (+0.0220, 95% CI $[-0.0080, +0.0532]$, part Wilcoxon $p = 0.5625$); using a circular FOV with a world-aligned basis (+0.0153, 95% CI $[-0.0065, +0.0387]$, part Wilcoxon $p = 0.6875$); removing D-optimal diversity (+0.0150, 95% CI $[-0.0067, +0.0367]$, part Wilcoxon $p = 0.3125$); replacing the Bayesian reflectance belief by a nominal model state (+0.0118, 95% CI $[-0.0095, +0.0389]$, part Wilcoxon $p = 0.8438$); removing posterior feedback (+0.0092, 95% CI $[-0.0073, +0.0314]$, part Wilcoxon $p = 0.8438$); using the observed-only residual instead of the posterior (+0.0082, 95% CI $[-0.0161, +0.0368]$, part Wilcoxon $p = 1.0000$); reverting to the legacy normal-shell pool (490 mm) (+0.0053, 95% CI $[-0.0102, +0.0198]$, part Wilcoxon $p = 0.8438$); removing self-collision and segment safety (+0.0045, 95% CI $[-0.0004, +0.0111]$, part Wilcoxon $p = 0.3750$). In particular, removing the posterior reflectance belief or replacing the posterior by an observed-only residual does not produce a resolved held-out coverage loss, so we do not claim a held-out coverage benefit for the Bayesian reflectance module; the Gaussian confidence prior is the only module with an interval strictly above zero and a six-part Wilcoxon $p \leq 0.05$. We report non-contributing or mildly negative ablations explicitly rather than selecting only favourable modules to discuss: in a multi-module planner, regularisation or surrogate-prior terms can interact with pool geometry and part size, and redundancy between modules is itself an empirical finding. Corresponding effects on fused uncertainty and joint travel (Table S18) should be consulted alongside coverage before drawing causal conclusions.

### 6.7 View-budget scaling

![**Figure 8.** (a) Cross-arm transfer across AUBO i10, i7 and i5 on spatial albedo with reach-verified placement for the five methods of Table 13 (n = 60 runs per bar). (b) Budget–coverage curves on held-out parts under photometric stress for budgets K ∈ {4, 6, 8, 10, 12}; square markers denote MIF-ARM and circular markers the baselines. The vertical axis of (b) is truncated to 0.15–0.45.](figures/fig_v2_8_crossarm_budget.png){ width=100% }

**Table 15.** View-budget scaling on held-out parts (3 seeds per budget): effective coverage at K = 4, 6, 8, 10, 12 under stress and normalised trapezoidal AUC of effective coverage over K for stress and nominal regimes.

| Method | K = 4 | K = 6 | K = 8 | K = 10 | K = 12 | AUC (stress) | AUC (nom.) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| MIF-ARM | 0.2482 | 0.2967 | 0.3492 | 0.3640 | 0.3744 | 0.3303 | 0.3315 |
| Greedy NBV | 0.2416 | 0.3008 | 0.3312 | 0.3488 | 0.3609 | 0.3205 | 0.3183 |
| Vis.-cone cover | 0.1814 | 0.2534 | 0.2942 | 0.3223 | 0.3371 | 0.2823 | 0.2883 |
| Degeneracy NBV | 0.1816 | 0.2335 | 0.2666 | 0.2888 | 0.3129 | 0.2591 | 0.2744 |
| Yang score (full budget) | 0.2486 | 0.3226 | 0.3654 | 0.3963 | 0.4165 | 0.3542 | 0.3558 |
| Yang degen. NBV | 0.2074 | 0.2383 | 0.2491 | 0.2615 | 0.2712 | 0.2470 | 0.2750 |
| Normal raster | 0.2116 | 0.2789 | 0.3014 | 0.3251 | 0.3462 | 0.2961 | 0.2930 |

Table 15 and Fig. 8b examine whether performance depends on a single budget $K=10$. For MIF-ARM under photometric stress, mean effective coverage increases from 0.2482 at $K=4$ to 0.3744 at $K=12$. At $K=12$, mean effective coverage is 0.3744 for MIF-ARM, 0.3609 for Greedy NBV, 0.4165 for the full-budget Yang score and 0.2712 for Yang degeneracy-aware NBV. Normalised mean coverage over the budget interval $[K_{\min}, K_{\max}]$ (trapezoidal AUC) is 0.3303 for MIF-ARM, 0.3205 for Greedy NBV, 0.3542 for the full-budget Yang score and 0.2470 for Yang degeneracy-aware NBV. The early-stopping Yang degeneracy-aware planner remains the method that executes the fewest views at every budget (3.50 at $K=4$ rising to 6.83 at $K=12$), yet its mean coverage still grows from 0.2074 to 0.2712 because the sweep caps the available budget rather than forcing the stopping rule to fire at small $K$; its curve is therefore not budget-independent, only consistently below the budget-filling planners. By contrast, MIF-ARM and the budget-filled Yang score saturate the budget at every $K$ and convert additional views into monotone coverage gains, with the same ordering at $K=12$ as at $K=10$. Full precision, fused-uncertainty and travel curves across all three photometric regimes are provided in Table S19.

Matching view count is not matching joint travel. At $K=10$ the full-budget Yang score uses 16.55 rad versus 9.93 rad for MIF-ARM (67% more). The approximate matched-travel comparison obtained by piecewise-linear interpolation of the three-seed budget means, and its caveats, are reported once in Section 6.4 and not repeated here; the underlying per-budget travel and coverage values are listed in Table S19.

### 6.8 Reproducibility, cold-cache planning time and execution safety

**Table 16.** Computational cost and motion audit. Cold-cache parallel-pool planning wall time from the held-out benchmark (spatial regime, mean ± SD over the 6 held-out parts; each unique part-method plan is timed once with caches cleared and shared across its 5 draw seeds), uncontended single-process cold timing from the determinism audit (6 audited parts, IK/collision caches explicitly cleared before every method), estimated robot cycle motion time and the mean of the per-trajectory maximum joint step in the stress regime. Extended motion and safety metrics appear in Table S10.

| Method | Parallel plan time (s) | Single-process cold (s) | Cycle time (s, stress) | Mean max joint step (rad) |
|:---|:---:|:---:|:---:|:---:|
| MIF-ARM | 27.17 ± 0.94 | 13.84 | 9.54 | 2.014 |
| Greedy NBV | 45.33 ± 3.88 | 19.15 | 8.44 | 1.723 |
| Vis.-cone cover | 44.23 ± 3.31 | 19.12 | 9.05 | 1.998 |
| Degeneracy NBV | 6.29 ± 0.71 | 2.91 | 10.34 | 2.554 |
| Feature FMQ | 12.26 ± 4.71 | 4.95 | 6.78 | 2.507 |
| Gain frontier | 45.03 ± 3.02 | 19.13 | 8.98 | 2.733 |
| Normal raster | 37.51 ± 8.28 | 15.13 | 9.11 | 2.068 |
| 3DGS-splat NBV | 50.54 ± 2.99 | 24.66 | 3.56 | 0.761 |
| Yang score (full budget) | 65.71 ± 5.23 | 29.17 | 12.32 | 3.454 |
| Yang degen. NBV | 61.65 ± 7.52 | 25.03 | 6.62 | 2.024 |

In an independent fresh-process determinism audit, each selected part was planned twice from completely cleared caches in separate planner and kinematics instances. Across all audited parts, the maximum absolute difference between joint trajectories was 0.000e+00 rad and the maximum absolute difference in coverage/RMSE metrics was 0.000e+00, confirming bit-level deterministic replay of the planner independent of multiprocessing task scheduling (wall-clock timing excluded). Uncontended single-process cold planning times are reported in the second numeric column of Table 16. Across all 900 held-out trajectories (10 methods × 6 parts × 3 regimes × 5 draw seeds), there were 0 recorded station collision, self-collision or table violations, and 30 failing post-hoc 11-point interpolation checks. All 30 failing checks belong to the Gain-frontier baseline on the battery-tray part in all three regimes: its deterministic segment-order repair falls back to the least-unsafe ordering when no fully safe successor exists, so residual unsafe transitions remain for that baseline, whereas MIF-ARM and the other eight baselines record zero.

### 6.9 Threats to validity and limitations

- **Simulation-to-real transfer gap.** The fringe-return dropout model (Eq. 2) and bias/noise model (Eq. 4) are physically motivated parametric surrogates calibrated to plausible structured-light behaviour, not calibrated to a specific commercial projector-camera model's empirical intensity histogram. Real surfaces with specular multiple reflections, subsurface scattering or ambient illumination flicker may exhibit different dropout surfaces. Validating the same planner on a physical robot–scanner cell with calibrated Type B uncertainty components is essential future work.
- **Model-based geometry and known registration.** The planner and metrology evaluator assume an accurate CAD model of the workpiece and accurate robot–part placement. In a real inspection cell, workpiece localisation error, thermal deformation, robot absolute kinematic accuracy (typically 0.5–1 mm for industrial arms without calibration) and flange calibration error are not modelled; base-frame drift is outside the scope of viewpoint planning alone.
- **Effective sample size of workpiece clusters.** Although we execute 30 paired runs per method-regime comparison on held-out parts, the independent sampling unit for generalisation across geometry is the *workpiece* ($n = 6$). Six part-mean clusters limit two-sided Wilcoxon resolution to a minimum $p = 0.03125$ and make bootstrap intervals discrete; we therefore report effect sizes, per-part breakdowns and explicit confidence intervals rather than relying on binary significance labels. Expanding to 20–30 real CAD parts would tighten cluster-level inference.
- **Candidate-pool and field local optima.** The outer planner scores a finite pool of ~220 pre-verified poses and refines locally in a trust region of ~0.12 rad radius. Global non-convex optimum trajectories with large arm reconfigurations or multi-flip wrist solutions outside the pool remain inaccessible. Planning wall time of tens of seconds (including pool construction in Python) is suitable for offline inspection program generation before a production run, not for sub-second reactive grasping loops.
- **Discrete safety sampling.** Collision and feasibility of interpolated transitions are verified at 11 interior points per segment along the linear joint-space path; robot links are represented by capsules for non-adjacent self-collision, and no continuous swept-volume collision check or online re-planning between stations is performed. A thin obstacle intersecting the swept volume between two sample points could therefore escape detection. The post-hoc audit uses the same 11-point discretisation and measures consistency of gating rather than geometric fidelity; certifying physical execution would require swept-CCD or continuous collision checking.
- **Model-based, not full GUM, uncertainty.** Our fused standard uncertainty $u_c$ follows inverse-variance GUM weighting but is not a complete GUM uncertainty budget: it excludes Type B calibration uncertainties (camera intrinsic calibration, projector focus, kinematic chain error) and correlation between overlapping fringe patches, and, like all fused metrics, is evaluated on the measured subset unless common-masked. It should not be read as metrological traceability.
- **Coverage comparison is not travel-matched.** View budgets were matched by view count, not by joint travel; at $K=10$ the full-budget Yang score uses about 67% more joint travel than MIF-ARM. Interpolated matched-travel comparisons (Sections 6.4 and 6.7) are approximate, based on three seeds per budget and piecewise-linear interpolation, and are not a substitute for re-tuning each baseline under an explicit travel budget.
- **Mixed accuracy evidence and unresolved posterior feedback.** Pairwise common-mask RMSE does not favour MIF-ARM uniformly, and the part-cluster interval for the fused-uncertainty difference against the strongest baseline includes zero. Held-out ablations resolve a coverage contribution for the Gaussian confidence prior but not for the Bayesian reflectance belief or observed-only residual variants; the posterior module is therefore retained as optional and should not be regarded as a validated coverage driver.
- **Development-based selection did not transfer.** The frozen configuration beat the strongest baseline on the six development parts (+0.0028 nominal, +0.0034 spatial, +0.0079 stress coverage) but trailed it on the six held-out parts (-0.0298 spatial, -0.0321 stress). Hash-locking excludes information leakage but not selection error at $n = 6$ development parts, and no nested hold-out selection was possible; the parameter choice should therefore be read as an illustration of small-sample selection risk rather than as a tuned optimum.
- **Gaussian-prior evidence is inconsistent across stages.** At the reference preset on development parts the prior changes stress coverage by only about 0.0006, whereas the held-out ablation attributes 0.0227 to it (the only resolved module effect). Configurations and part sets differ, so the discrepancy is unresolved and needs independent replication before the prior is described as a validated component.
- **Baseline provenance limits the comparison.** Only two of the nine baseline configurations reimplement published planners (Feature FMQ and the Yang degeneracy NBV); seven are in-house or ablated variants, the 3DGS-splat baseline is a mesh-derived surrogate rather than an image-trained reconstruction, and the full-budget Yang score is an author-defined variant. Baselines received no development-stage tuning comparable to MIF-ARM and were not travel-matched, and the suite contains no POMDP or learned inspection policy. Comparisons against weaker in-house variants therefore bound what simple heuristics achieve, not the best achievable by a strong or learned planner.

## 7. Conclusions

This study asked what measurement-aware viewpoint planning buys for robot-mounted structured-light inspection within a controlled surrogate simulation of 12 industrial workpieces, three arms, three photometric regimes and nine execution-verified baseline configurations. Under a common execution-verified safety gate, Yang's native degeneracy-aware early stopping terminated after 6.17 views on average on held-out stress parts and covered 0.2614 of the reference area, whereas budget-filling the same view score raised mean stress coverage to 0.3961 at 16.55 rad travel. MIF-ARM reached 0.3640 at 9.93 rad, about 40% less travel, and was the best method on one of six held-out parts. It therefore does not dominate the full-budget Yang score in coverage, and at matched travel the coverage ordering depends on the budget.

The held-out evidence on the individual modules is equally restrictive. Of eleven single-module ablations, only the Gaussian confidence prior has a resolved coverage contribution (+0.0227, 95% CI $[+0.0075, +0.0379]$, six-part Wilcoxon $p = 0.0312$); posterior reflectance feedback, D-optimal viewing-direction diversity, trust-region manifold refinement, the rectangular FOV gate, flange roll optimisation and the multi-standoff pool are not resolved. The frozen configuration that had beaten the strongest baseline on development parts reversed its ordering on held-out parts, which we read as a warning about parameter selection on six workpieces rather than as an incidental difference. Common-mask RMSE is mixed and the part-cluster interval for the fused-uncertainty difference includes zero. We therefore present the smooth tangent-rectangle field, the multi-standoff pool, the D-optimal diversity term, the trust-region refinement and the Bernoulli reflectance posterior as an open method specification and this paper as a controlled characterization of what such a planner does and does not buy, not as a claim of state-of-the-art coverage.

On the strictly held-out suite under photometric stress, MIF-ARM achieved mean effective coverage 0.3640 (spatial albedo 0.3604), mean model-based fused standard uncertainty 0.0499 mm and open-path joint travel 9.93 rad, with deterministic cross-process replay and fused safety-audit totals of 0 station and 30 interpolated failures summed over the three held-out photometric regimes (all from the Gain-frontier baseline, with zero failures for MIF-ARM; per-method stress-regime counts are in Table S10). Held-out module ablations, cross-arm tests, budget scaling and matched-travel interpolation (Sections 6.5–6.7) delineate which components carry measurable effects on unseen geometries and which are geometry- or regime-dependent. Before physical deployment, three extensions are required: equal-travel baseline tuning, a full GUM uncertainty budget with calibrated Type B components, and physical-cell validation with a real structured-light scanner and measured surface reflectance maps.

For inspection practice the interim recommendation is concrete: when views are limited, a budget-filled Yang-style coverage score is a strong baseline that measurement-aware scoring did not surpass at equal view count in this simulation; measurement-aware planning should be expected to reduce motion cost rather than to raise coverage, and only a physical-cell study with calibrated optics and a travel-matched baseline design can establish whether that expectation transfers to a real cell.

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


# References

**[1]** S. S. Gorthi, P. Rastogi, Fringe projection techniques: Whither we are?, Optics and Lasers in Engineering 48 (2) (2010) 133--140.

**[2]** S. Zhang, High-speed 3D shape measurement with structured light methods: A review, Optics and Lasers in Engineering 106 (2018) 119--131. https://doi.org/10.1016/j.optlaseng.2018.02.017

**[3]** S. Van der Jeught, J. J. J. Dirckx, Real-time structured light profilometry: a review, Optics and Lasers in Engineering 87 (2016) 18--31. https://doi.org/10.1016/j.optlaseng.2016.01.011

**[4]** G. Sansoni, M. Trebeschi, F. Docchio, State-of-the-art and applications of 3D imaging sensors in industry, cultural heritage, medicine, and criminal investigation, Sensors 9 (1) (2009) 568--601. https://doi.org/10.3390/s90100568

**[5]** P. Zhang, Y. Ma, W. He, Z. Zhong, K. Zhong, Z. Li, Feature-oriented automatic viewpoint planning for structured-light 3D measurement, Optics & Laser Technology 203 (2026) 116282. https://doi.org/10.1016/j.optlastec.2026.116282

**[6]** J. Salvi, J. Pages, J. Batlle, Pattern codification strategies in structured light systems, Pattern Recognition 37 (4) (2004) 827--849. https://doi.org/10.1016/j.patcog.2003.10.002

**[7]** S. Zhang, Recent progresses on real-time 3D shape measurement using digital fringe projection techniques, Optics and Lasers in Engineering 48 (2) (2010) 149--158. https://doi.org/10.1016/j.optlaseng.2009.03.008

**[8]** W. R. Scott, G. Roth, J.-F. Rivest, View planning for automated three-dimensional object reconstruction and inspection, ACM Computing Surveys 35 (1) (2003) 64--96.

**[9]** R. Bajcsy, Active perception, Proceedings of the IEEE 76 (8) (1988) 966--1005.

**[10]** C. Connolly, The determination of next best views, in: Proceedings of the 1985 IEEE International Conference on Robotics and Automation, Vol. 2, 1985, pp. 432--435. https://doi.org/10.1109/ROBOT.1985.1087372

**[11]** M. Krainin, B. Curless, D. Fox, Autonomous generation of complete 3D object models using next best view manipulation planning, in: Proceedings of the 2011 IEEE International Conference on Robotics and Automation (ICRA), 2011, pp. 5031--5037. https://doi.org/10.1109/ICRA.2011.5980429

**[12]** J. I. Vasquez-Gomez, L. E. Sucar, R. Murrieta-Cid, View planning for 3D object reconstruction with a mobile manipulator robot, in: Proceedings of the 2014 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2014, pp. 4227--4233. https://doi.org/10.1109/IROS.2014.6943158

**[13]** M. Mendoza, J. I. Vasquez-Gomez, H. Taud, L. E. Sucar, C. Reta, Supervised learning of the next-best-view for 3D object reconstruction, Pattern Recognition Letters 133 (2020) 224--231. https://doi.org/10.1016/j.patrec.2020.02.024

**[14]** P. J. Besl, N. D. McKay, A method for registration of 3-D shapes, IEEE Transactions on Pattern Analysis and Machine Intelligence 14 (2) (1992) 239--256. https://doi.org/10.1109/34.121791

**[15]** Z. Zhang, A flexible new technique for camera calibration, IEEE Transactions on Pattern Analysis and Machine Intelligence 22 (11) (2000) 1330--1334. https://doi.org/10.1109/34.888718

**[16]** J. Yang, S. Gai, F. Da, Visibility-constrained model-based point cloud registration with degeneracy-aware view planning for robotic manipulation, IEEE Transactions on Visualization and Computer Graphics 32 (12) (2026) 10642--10656.

**[17]** S. Kriegel, C. Rink, T. Bodenmüller, M. Suppa, Efficient next-best-scan planning for autonomous 3D surface reconstruction of unknown objects, Journal of Real-Time Image Processing 10 (4) (2015) 611--631. https://doi.org/10.1007/s11554-013-0386-6

**[18]** J. Delmerico, S. Isler, R. Sabzevari, D. Scaramuzza, A comparison of volumetric information gain metrics for active 3D object reconstruction, Autonomous Robots 42 (2) (2018) 197--208. https://doi.org/10.1007/s10514-017-9634-0

**[19]** A. Bircher, M. Kamel, K. Alexis, H. Oleynikova, R. Siegwart, Receding horizon ``Next-Best-View'' planner for 3D exploration, in: Proceedings of the 2016 IEEE International Conference on Robotics and Automation (ICRA), 2016, pp. 1462--1468. https://doi.org/10.1109/ICRA.2016.7487281

**[20]** R. Xia, H. Chen, Y. Zhang, H. Deng, Measurability and measurement path planning of multi-line structured light 3D profiling, Measurement 273 (2026) 121172. https://doi.org/10.1016/j.measurement.2026.121172

**[21]** L. Jin, X. Chen, J. Rückin, M. Popović, NeU-NBV: Next best view planning using uncertainty estimation in image-based neural rendering, in: Proc. 2023 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2023, pp. 11305–11312. doi:10.1109/IROS55552.2023.10342226.

**[22]** B. Kerbl, G. Kopanas, T. Leimkuhler, G. Drettakis, 3D Gaussian splatting for real-time radiance field rendering, ACM Transactions on Graphics 42 (4) (2023) 139.

**[23]** Y. Li, Z. Kuang, T. Li, G. Zhou, S. Zhang, Z. Yan, ActiveSplat: High-fidelity scene reconstruction through active Gaussian splatting, arXiv:2410.21955 (2024).

**[24]** M. M. Q. Li, P.-Y. Lajoie, G. Beltrame, Frequency-based view selection in Gaussian splatting reconstruction, arXiv:2409.16470 (2024).

**[25]** S. Jeong, E. Lee, J. Kim, A. Kim, Informative object-centric next best view for object-aware 3D Gaussian splatting in cluttered scenes, arXiv:2602.08266 (2026).

**[26]** S. Dosi, I. Kadosh, Y. Xiang, IntelX: Autonomous indoor exploration via local coverage gain prediction and structure-aware planning, arXiv:2612.40651 (2026).

**[27]** N. Sarawgi, O. M. Manyar, S. K. Gupta, Incorporating world models in decision making for next best view selection in active sensing, arXiv:2611.13229 (2026).

**[28]** H. Lyu, Y. Luo, InfoField3D: Differentiable information field for embodied task-oriented view planning, arXiv:2611.29230 (2026).

**[29]** V. V. Fedorov, Theory of Optimal Experiments, Academic Press, New York, 1972.

**[30]** A. C. Atkinson, A. N. Donev, R. D. Tobias, Optimum Experimental Designs, with SAS, 2nd ed., Oxford University Press, Oxford, 2007.

**[31]** C. M. Bishop, Pattern Recognition and Machine Learning, Springer, New York, 2006.

**[32]** Joint Committee for Guides in Metrology (JCGM), Evaluation of measurement data — Guide to the expression of uncertainty in measurement (GUM), JCGM 100:2008, BIPM, 2008.

**[33]** F. Wilcoxon, Individual comparisons by ranking methods, Biometrics Bulletin 1 (6) (1945) 80--83.

**[34]** S. Holm, A simple sequentially rejective multiple test procedure, Scandinavian Journal of Statistics 6 (2) (1979) 65--70.

**[35]** B. Efron, R. J. Tibshirani, An Introduction to the Bootstrap, Chapman & Hall, 1993.
