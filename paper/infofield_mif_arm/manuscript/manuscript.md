# Measurement-aware information fields on the robot kinematic manifold: closed-loop viewpoint planning for structured-light 3D measurement

**Authors:** [First Author] (ORCID to add), [Second Author], [Corresponding Author]* — *to be completed by the authors*  

**Affiliation:** [Department / Institute, University, City, Postal Code, Country — to be completed]  

**Corresponding author:** E-mail: [to be completed]

**Target journal:** *Optics & Laser Technology* (Elsevier)

**Abstract.** Viewpoint planning for robot-arm structured-light 3D measurement must trade measurement quality and surface coverage against kinematic reachability, collision clearance and joint motion smoothness. We propose MIF-ARM, a viewpoint planner that embeds a differentiable measurement-quality response (incidence angle, depth-of-field, field-of-view and reflectance factors) into a task-oriented information field and optimises viewpoints directly on the six-axis robot kinematic manifold. An outer sequential stage scores inverse-kinematics-bound candidates by expected precision-weighted effective coverage gain, normalised log-field value and joint-space travel and roughness penalties; an inner manifold stage ascends the log information field in joint space along a feasible trajectory and selects among checkpoints using the outer objective. Closed-loop belief updates couple model-based, observed-reconstruction and hybrid feedback with a geometric Gaussian density prior. An independent photometric-dropout and range-error metrology model, inverse-variance fusion and held-out probes are used for evaluation. In simulation over six industrial workpieces and five independent draw seeds (30 paired runs per method), MIF-ARM achieved effective coverage 0.524 versus 0.509 for Greedy NBV (not significant after Holm correction, $p_{\mathrm{Holm}}=0.1359$) and feature-subset coverage 0.505 versus 0.460 ($p_{\mathrm{Holm}}=0.1357$), while reducing joint path roughness by 81.8% (1.49 vs. 8.17 rad$^2$, $p_{\mathrm{Holm}}=7.1\times10^{-5}$) and joint travel by 28.0% ($p_{\mathrm{Holm}}=0.0613$, marginal after correction), with zero clearance-threshold violations in all 240 main-benchmark runs. Effective coverage exceeded six adapted baseline planners other than NBV, with trade-offs in dimensional error and against coverage-maximising post-hoc filtered sequences that travel up to 2.6 times further. Under unknown spatially varying surface reflectance with dark patches, observed-reconstruction feedback removed the statistically significant coverage drop suffered by model-based priors. All results are obtained in a controlled simulation environment; physical validation remains future work.

**Keywords:** Structured-light 3D measurement; Viewpoint planning; Information field; Robot kinematic manifold; Next-best view; Active measurement

## Highlights

- Measurement-aware field embeds structured-light quality into view information
- Analytic field gradients drive inner ascent on the six-axis joint manifold
- Outer score jointly balances coverage, precision and joint path regularity
- Observed feedback resists unknown albedo shifts better than model priors
- Path roughness falls 81.8% vs. NBV with zero clearance-limit violations

![**Graphical abstract.** Overview of MIF-ARM. A measurement-aware information field $J(\mathbf{x},\mathbf{a})$ is conditioned on task relevance, coverage belief and a geometric Gaussian prior built from measured points. Candidate camera poses are bound to robot joint configurations via 5-DoF inverse kinematics; an inner manifold refinement ascends $\log J$ along feasible joint paths while an outer score balances expected effective coverage, precision and joint motion regularity. An independent metrology model supplies dropout and error realisations on held-out reference probes.](figures/graphical_abstract.png){ width=100% }

## Nomenclature

| Symbol | Meaning |
|:---|:---|
| $\mathbf{x}, \mathbf{a}$ | Candidate sensor optical centre (mm) and unit viewing direction (optical axis) |
| $\mathbf{q} \in \mathbb{R}^6$ | Six-axis robot joint vector (rad) |
| $c_s, \mathbf{n}_s, r_s$ | Field unit centre, unit normal and distance $r_s=\mathrm{norm}_2(\mathbf{x}-\mathbf{c}_s)$ |
| $\mathbf{d}_s$ | Unit vector from field unit $s$ towards the camera: $(\mathbf{x}-\mathbf{c}_s)/r_s$ |
| $\eta_s$ | Incidence cosine $\mathbf{n}_s\cdot\mathbf{d}_s$ |
| $q_s(\mathbf{x},\mathbf{a})$ | Measurement-quality modulation factor of unit $s$ (dimensionless) |
| $T_s(\mathbf{x})$ | Generalised Beer-Lambert transmittance of unit $s$ along the sensor ray |
| $J(\mathbf{x},\mathbf{a})$ | Measurement-aware information-field value at pose $(\mathbf{x},\mathbf{a})$ |
| $C_{\mathrm{cov},j}, p_{\mathrm{surv},j}$ | Accumulated geometric coverage probability and predicted survival probability at internal probe $j$ |
| $\rho_l, \rho_{\mathrm{prior}}$ | True local surface reflectance and planner nominal reflectance prior (0.85) |
| $\sigma_j, b_j$ | Per-observation random-noise standard deviation and normal systematic bias (mm) |
| $C_{\mathrm{eff}}, C_{\mathrm{feat}}$ | Area-weighted effective coverage and feature-subset effective coverage |
| $L_{\mathrm{tr}}, S_{\mathrm{path}}$ | Executed joint travel ($\mathrm{rad}$) and mean squared second difference (path roughness, $\mathrm{rad}^2$) |

## 1. Introduction

Structured-light 3D measurement is widely used for non-contact industrial inspection because it acquires dense surface geometry at sub-millimetre accuracy without contacting the workpiece [1]. Mounting the sensor on a six-axis industrial robot extends the measurable envelope to large or geometrically complex components, but turns data acquisition into a coupled viewpoint-planning problem: a candidate view is useful only if its optical geometry is sound, enough triangulated fringe pixels survive photometric degradation to cover previously unmeasured surface, and the robot can reach and connect the corresponding joint configurations safely and smoothly [2]. Classical viewpoint-planning surveys distinguish model-based, surface-based and volumetric representations, and most implementations score candidates by geometric visibility or estimated coverage [2].

Three persistent mismatches limit purely geometric or purely Cartesian viewpoint planners. **First, geometric visibility is not measurement quality.** A surface patch can satisfy a binary viewing cone and still suffer severe grazing incidence, operation outside the depth-of-field, low contrast on dark or specular surface patches, or excessive range noise; fringe-projection accuracy degrades systematically with incidence angle, standoff distance and surface reflectance [1]. **Second, task-relevant fields are not inherently constrained to a robot kinematic manifold.** Differentiable information fields such as InfoField3D provide smooth gradients with respect to camera position and viewing direction [3], which is attractive for local view refinement. However, ascending such a field in Cartesian pose space or filtering independently proposed Cartesian views by inverse kinematics (IK) afterwards can waste field-optimal proposals on unreachable orientations and produce large inter-view joint jumps. **Third, simulated coverage feedback can be optimistic under surface-property mismatch.** If the planner predicts measurement yield from a nominal uniform reflectance prior while the real surface contains dark patches or spatially varying albedo, model-based coverage belief overestimates what was actually acquired and suppresses re-inspection of poorly measured regions.

This work investigates two coupled cuts at the intersection of differentiable information fields, 3D Gaussian scene representations and robot-arm structured-light metrology. The first cut asks how a continuous information field can be coupled to the *kinematic manifold of a six-axis robot* rather than optimised in an abstract Euclidean pose space (Cut B). The second cut asks how *active measurement feedback and an explicit metrological forward model* can close the loop between planning and acquired surface quality without assuming that the planner's internal model of reflectance is exact (Cut C). Rather than claiming a complete end-to-end 3D Gaussian Splatting (3DGS) radiance-field reconstruction, we isolate the geometric Gaussian unit representation and its differentiable field machinery and build a transparent measurement-quality model around it.

The specific contributions of this paper are as follows:

- **Measurement-aware information field (MIF).** We augment the task-oriented differentiable information field of InfoField3D [3] with an analytic measurement-quality factor combining incidence-angle, depth-of-field, field-of-view and reflectance response terms, and derive the exact position and optical-axis gradients including the chain rule through the quality factor. Setting the quality factor to unity recovers the upstream task-only field exactly (verified to relative tolerance $10^{-8}$ in unit tests).
- **Manifold-constrained inner–outer planner.** Viewpoints are evaluated as joint configurations on a URDF-defined six-axis robot (AUBO series) through 5-DoF IK with joint-limit, manipulability (minimum position-Jacobian singular value), workpiece clearance and table-clearance gates. A path-based inner stage ascends $\log J$ along feasible joint steps and selects among evenly spaced checkpoints with the outer coverage–precision–motion objective, guaranteeing that refined candidates never degrade their outer score relative to their unrefined starting point.
- **Closed-loop belief update with explicit albedo-mismatch diagnosis.** Coverage probability and a flattened-Gaussian geometric confidence prior on surviving measured points update the field relevance between acquisitions. Comparing model-based, observed-reconstruction and hybrid feedback under controlled spatial reflectance variation with dark patches isolates when model priors fail and why observed feedback is robust.
- **Independent metrological benchmark and counterfactuals.** An independent evaluator with exact rectangular FOV, ray-cast occlusion, solid-table occlusion, logistic survival probability, normal-direction systematic bias and range-dependent noise, together with Guide to the Expression of Uncertainty in Measurement (GUM) inverse-variance fusion [4], evaluates held-out reference probes that are never exposed to the planner's internal scoring state.
- **Twenty-round iterative evidence trail and honest boundary reporting.** We document 20 formal iterations (R02–R21) plus two audited exploratory pre-studies (R00–R01), including failed candidate pool redesigns, scale-mismatch diagnoses, cold-cache timing isolation, counterfactual post-hoc IK filtering (both batch and deep fill) and cross-arm tests. Unfavourable results—non-significant coverage differences versus Greedy NBV, slightly higher dimensional RMSE than some low-coverage baselines, and superior raw coverage of deep post-hoc fill at a large motion penalty—are reported explicitly rather than omitted.

All quantitative evidence in this paper comes from controlled simulation with realistic CAD meshes and an AUBO URDF kinematic chain. No physical fringe-projection hardware experiments were performed; Section 6.8 analyses the resulting external-validity limits and the steps required before industrial deployment.

## 2. Related work

### 2.1 Viewpoint and next-best-view planning for optical 3D measurement

Early model-based and sensor-based view planning established geometric constraints such as field of view, depth of field, incidence angle and occlusion alongside coverage-driven greedy selection [2]. In fringe-projection structured-light measurement, measurement quality depends strongly on surface slope, fringe contrast and projection–observation geometry [1]. Feature-oriented planning explicitly prioritises geometrically rich features rather than uniform surface area: Zhang et al. [5] proposed feature-oriented automatic viewpoint planning for structured-light 3D measurement, motivating our inclusion of a feature-subset effective coverage metric and an adapted feature-modulation baseline (`feature_fmq`). Yang et al. [6] coupled visibility-constrained registration with degeneracy-aware view selection, illustrating that viewpoint value depends on downstream geometric conditioning; our `degeneracy_nbv` baseline adapts that degeneracy-awareness idea. Orthogonally, many industrial planners compute Cartesian candidate views and filter or sort them by robot IK feasibility afterwards. Our post-hoc counterfactuals (Section 6.2) quantify what happens when feasibility is applied as a post-filter rather than embedded in optimisation.

### 2.2 Information fields, neural/radiance representations and active sensing

Active perception frames sensing as a closed-loop decision process driven by expectations and uncertainty [7]. InfoField3D [3] introduced a differentiable information field built on anisotropic Gaussian scene units with higher-order directional response, smooth positive projection and ray-integral occlusion transmittance, enabling end-to-end task-oriented viewpoint optimisation in pose space. It models what is *task-relevant* in an embodied scene, whereas structured-light inspection requires what is *measurable with acceptable metrological quality*; MIF keeps the field mathematics but replaces the pure task-relevance product by a metrology-conditioned response.

Concurrent work couples 3DGS or neural rendering with active view selection. 3DGS itself represents scenes as anisotropic Gaussians with spherical-harmonic colour and optimises them for differentiable rendering [8]. ActiveSplat [9] and frequency-based view selection in Gaussian splatting [10] use Gaussian-scene information and frequency content to guide reconstruction viewpoints; Jeong et al. [11] target object-centric informative views in cluttered scenes; NeU-NBV [12] exploits uncertainty estimates in neural rendering for next-best-view planning. Our `gs_nbv` baseline adapts Gaussian-splatting-inspired view scoring to surface viewpoint planning; crucially, it is not a re-implementation of any single training loop from those papers, and MIF's `conf_gs` term is likewise an explicit geometric density prior on surviving measured points rather than a photometrically trained 3DGS radiance field. World models in active sensing have also been reported to reduce acquisition counts [13]; our model-based feedback branch plays a related role, predicting coverage from a nominal measurement model. Finally, local coverage-gain and weakest-first branch reasoning in structure-aware exploration [14] inspired our `gain_frontier` baseline, again adapted to surface viewpoint selection.

Table 1 summarises how MIF-ARM differs from the closest families of methods in field response, constraint handling and feedback.

**Table 1.** Positioning of MIF-ARM relative to representative view-planning paradigms.

| Paradigm / method | Field or score response | Kinematic constraint handling | Closed-loop belief |
|:---|:---|:---|:---|
| Classical NBV / visibility-cone [2] | Geometric coverage / visibility gain | Cartesian pool + IK reachability filter | Geometric coverage set |
| Feature-oriented FMQ [5] | Feature richness / curvature weighting | Adapted: IK binding of ordered candidates | Internal geometric coverage |
| Degeneracy-aware NBV [6] | Geometric information + degeneracy proxy | Adapted: IK binding of ordered candidates | Internal geometric coverage |
| InfoField3D [3] | Task-relevant unit response $\Phi(\mathrm{raw})$ | Continuous pose-space gradient (task field, not robot IK) | Relevance conditioning on task |
| GS / neural uncertainty NBV [10,12] | Rendering uncertainty or frequency content | Pose-space or candidate-based, scene dependent | Uncertainty map |
| **MIF-ARM (this work)** | Measurement-quality-weighted field $q_s\cdot\mathrm{raw}_s$ | Manifold inner ascent in $\mathbf{q}$ + outer joint motion penalties | Model, observed or hybrid coverage + Gaussian point prior |

## 3. Measurement-aware information field

### 3.1 Field units and viewpoint information

We follow the Gaussian unit representation of InfoField3D [3]. A workpiece mesh is converted into at most $S=120$ local surface units with centres $\mathbf{c}_s$, unit outward normals $\mathbf{n}_s$, anisotropic spatial kernels of nominal scale $\sigma_u=6$ mm, and polynomial directional responses of degree $d_{\mathrm{poly}}=4$. For a candidate sensor optical centre $\mathbf{x}\in\mathbb{R}^3$ (in mm), define the ray from field unit $s$ to the sensor and its length:

$$
\mathbf{d}_s(\mathbf{x}) = \frac{\mathbf{x}-\mathbf{c}_s}{r_s(\mathbf{x})}, \qquad r_s(\mathbf{x}) = \|\mathbf{x}-\mathbf{c}_s\|_2 . \qquad (1)
$$

Under this convention $\mathbf{d}_s$ points from the surface unit *towards* the camera. For a viewing direction $\mathbf{a}$ (unit vector pointing from the sensor into the scene), on-axis alignment of a unit located roughly along the view ray gives $\mathbf{d}_s\cdot\mathbf{a}\approx -1$. Each unit contributes a directional monomial response $\mathrm{raw}_s(\mathbf{d}_s)$ contracted from its fitted polynomial coefficients. To account for occlusion between units, the upstream ray-integral optical depth $\tau_s(\mathbf{x})$ of an anisotropic Gaussian density field is mapped through a generalised Beer–Lambert law:

$$
T_s(\mathbf{x}) = \exp\!\left[-\tau_s(\mathbf{x})\left(1+\left(\frac{\tau_s(\mathbf{x})}{\tau_0}\right)^{p}\right)^{-1/p}\right], \qquad (2)
$$

with $\tau_0=3.0$ and $p=4$; the transition smoothly saturates transmittance attenuation for optically thick paths. Let $\Phi$ denote the smooth positive projection of InfoField3D with smoothing constant $\varepsilon_0$:

$$
\Phi(u) = \begin{cases} \tfrac{1}{2}\left(u+\sqrt{u^2+\varepsilon_0^2}\right), & u \ge 0,\\[2pt] \tfrac{\varepsilon_0^2}{2\left(\sqrt{u^2+\varepsilon_0^2}-u\right)}, & u < 0, \end{cases} \qquad (3)
$$

The scalar information field value at pose $(\mathbf{x},\mathbf{a})$ is

$$
J(\mathbf{x},\mathbf{a}) = \frac{1}{\mathrm{scale}_{\mathrm{base}}}\sum_{s=1}^{S} T_s(\mathbf{x})\,\Phi\!\big(\mathrm{raw}_s(\mathbf{d}_s)\,q_s(\mathbf{x},\mathbf{a})\big), \qquad (4)
$$

where $\mathrm{scale}_{\mathrm{base}}$ is the first channel scale returned by the upstream field normalisation (guarded below by $10^{-12}$) and $q_s(\mathbf{x},\mathbf{a})\ge 0$ is the measurement-quality factor defined below. In the `task_only` mode $q_s\equiv 1$, recovering the upstream task-oriented field.

### 3.2 Metrology-conditioned response factor

For measurement mode (`mode="measurement"`), $q_s$ combines four smooth physical gates and a nominal reflectance prior $\rho_{\mathrm{prior}}$:

$$
q_s(\mathbf{x},\mathbf{a}) = \rho_{\mathrm{prior}}\, s_{\mathrm{inc}}(\eta_s)\, s_{\mathrm{near}}(r_s)\, s_{\mathrm{far}}(r_s)\, s_{\mathrm{fov}}(\mathbf{d}_s,\mathbf{a}), \qquad (5)
$$

$$
\begin{aligned} s_{\mathrm{inc}} &= \sigma_{\mathrm{log}}\!\left(k_{\mathrm{inc}}\left(\eta_s - \cos\theta_{\mathrm{inc}}^{\max}\right)\right), \quad \eta_s = \mathbf{n}_s\cdot\mathbf{d}_s,\\ s_{\mathrm{near}} &= \sigma_{\mathrm{log}}\!\left(k_{\mathrm{dof}}\left(r_s - r_{\min}^{\mathrm{dof}}\right)\right), \quad s_{\mathrm{far}} = \sigma_{\mathrm{log}}\!\left(k_{\mathrm{dof}}\left(r_{\max}^{\mathrm{dof}} - r_s\right)\right),\\ s_{\mathrm{fov}} &= \sigma_{\mathrm{log}}\!\left(k_{\mathrm{fov}}\left(c_{\mathrm{ax}} - c_{\mathrm{fov}}\right)\right), \quad c_{\mathrm{ax}} = -\mathbf{d}_s\cdot\mathbf{a}, \end{aligned} \qquad (6)
$$

where $\sigma_{\mathrm{log}}(z)=(1+e^{-z})^{-1}$, $\theta_{\mathrm{inc}}^{\max}=45^\circ$, $r_{\min}^{\mathrm{dof}}=350$ mm, $r_{\max}^{\mathrm{dof}}=650$ mm, $k_{\mathrm{inc}}=18$, $k_{\mathrm{dof}}=0.05$ mm$^{-1}$, $k_{\mathrm{fov}}=150$, and $\rho_{\mathrm{prior}}=0.85$ by default. To preserve smoothness of $q_s$ on the unit sphere, the field's field-of-view cosine $c_{\mathrm{fov}}$ uses the inscribed-circle half-angle $c_{\mathrm{fov}}=\cos(0.5\min(38.26^\circ,21.94^\circ))=\cos(10.97^\circ)$ of the nominal rectangular FOV ($38.26^\circ\times21.94^\circ$). Importantly, the *independent metrology evaluator* (Section 5.1) does not use this approximation: it tests the exact rectangular FOV half-angles separately along the two optical axes. Section 6.6 further tests deliberate mismatches between the field incidence-angle threshold ($38^\circ$ or $52^\circ$) and the true $45^\circ$ gate.

The physical interpretation of Eqs. (4) and (6) is direct. For a fixed sensor pose, a unit contributes most when its surface normal faces the camera ($\eta_s$ near 1), its distance lies well inside the depth of field, it projects near the optical axis, and its nominal reflectance is adequate. Because $q_s$ is smooth and differentiable, it shapes the *local gradient landscape* of the field rather than acting as a binary filter: a candidate slightly beyond $45^\circ$ receives a degraded but non-zero score and can still be pulled back onto the admissible manifold by local refinement. By contrast, if $q_s$ is replaced by the spatially varying *true* reflectance during planning, the planner would be given privileged knowledge unavailable in practice; instead, the planner always evaluates $J$ with nominal $\rho_{\mathrm{prior}}=0.85$ and learns about albedo discrepancies only through feedback.

### 3.3 Analytic gradients with respect to sensor position and axis

Both $\mathbf{x}$ and $\mathbf{a}$ enter Eq. (4) explicitly: $\mathbf{x}$ moves the ray origin (changing $\mathbf{d}_s$, $r_s$, and optical depth $\tau_s$) and $\mathbf{a}$ rotates the optical axis inside $c_{\mathrm{ax}}$. Using $\partial\Phi/\partial u = \Phi(u)/\sqrt{u^2+\varepsilon_0^2}$, the partial derivatives $\nabla_{\mathbf{x}}J$ and the raw derivative $\nabla_{\mathbf{a}}J$ are computed in closed form through the sigmoid derivatives $s(1-s)$. Because viewpoints require $\|\mathbf{a}\|=1$, the axis gradient is projected onto the tangent plane of the unit sphere:

$$
g_{\mathbf{a}}(\mathbf{x},\mathbf{a}) = \nabla_{\mathbf{a}}J - \mathbf{a}\left(\mathbf{a}\cdot\nabla_{\mathbf{a}}J\right). \qquad (7)
$$

These analytic gradients are verified in unit tests against central finite differences of $J(\mathbf{x},\mathbf{a})$. In addition, a regression test confirms that `task_only` mode is invariant to all smoothness steepness parameters ($k_{\mathrm{inc}}, k_{\mathrm{dof}}, k_{\mathrm{fov}}$) and matches the upstream InfoField3D value function to relative tolerance $10^{-8}$, ensuring that our measurement augmentation did not silently alter the underlying occlusion or response field.

### 3.4 Task relevance and belief-conditioned field

In task-oriented fields, per-unit relevance weights focus the field on unfinished or important surface. We compute a mild geometry prior on the planner's internal area-sampled probes ($N_{\mathrm{plan}}=3000$) from local normal dispersion. For probe $j$ with eight-neighbour mean normal angle $\bar{\alpha}_j$ (kNN size 9 including the query probe),

$$
w_{\mathrm{task},j} = 1 + 0.5\,\mathrm{clip}\!\left(\frac{\bar{\alpha}_j}{\max(P_{90}(\bar{\alpha}),10^{-6})},\,0,\,1\right), \qquad (8)
$$

so $w_{\mathrm{task}}\in[1,1.5]$: it gives a modest emphasis (up to 50%) to curved feature regions without starving flat areas. Between views $t$ and $t+1$, per-probe relevance combines geometric coverage belief $C_j$, task prior and the geometric Gaussian confidence prior (Section 4.5):

$$
r_j = \max\!\left(\varepsilon_r,\; w_{\mathrm{task},j}\,\big(1-C_{{\mathrm{cov}},j}\big)^{\gamma_c}\left[(1-\mathrm{conf}_{\mathrm{gs},j})^{\gamma_{\mathrm{gs}}}+\varepsilon_0'\right]\right),\quad \varepsilon_r=10^{-4},\;\varepsilon_0'=0.05, \qquad (9)
$$

with $\gamma_c=1.0$ and $\gamma_{\mathrm{gs}}=1.0$. Passing the per-probe relevance vector $\mathbf{r}$ (length equal to the number of internal input probes, aggregated onto the Gaussian field units by the upstream field conditioner) into `condition` produces the updated field $J_t$ for the next planning step. Note that $\varepsilon_0'=0.05$ keeps a non-zero floor on already-observed Gaussian kernels so that high-uncertainty or uncertain-boundary locations are not permanently frozen.

## 4. Manifold-constrained planner and active measurement loop

This section presents the robot-constrained planner and its active measurement loop. Fig. 1 illustrates the scene, field-conditioned viewpoints and field slices on the flange housing, while Fig. 2 summarises the end-to-end dataflow from the CAD workpiece and URDF kinematic tree through candidate generation, manifold refinement and closed-loop feedback.

![**Figure 1.** Concept overview on the flange housing. (a) Measurement-aware scene and workpiece; (b) field-conditioned viewpoints and robot configuration; (c) measurement-quality and task relevance field slices; (d) candidate camera positions and optical axes. All poses executed by the planner satisfy the joint-limit, manipulability, workpiece-clearance and table-clearance gates.](figures/fig1_concept.png){ width=100% }

### 4.1 Robot kinematics, IK and feasibility set

The robot is an AUBO six-axis manipulator represented by its URDF kinematic tree (an overview of the field-conditioned robot scene is shown in Fig. 1); the default benchmark robot is the AUBO i10, with AUBO i7 and AUBO i5 used in cross-arm tests (Section 6.4). The scanner is rigidly mounted on the `wrist3_Link` flange with optical-centre offset $\mathbf{o}=(0,0,120)^{\mathsf{T}}$ mm along the flange local $z$-axis. Given joint angles $\mathbf{q}\in\mathbb{R}^6$, forward kinematics gives flange transform $(\mathbf{R}_{\mathrm{tip}},\mathbf{P}_{\mathrm{tip}})$ and hence sensor position and optical axis

$$
\mathbf{x}(\mathbf{q}) = \mathbf{P}_{\mathrm{tip}}(\mathbf{q}) + \mathbf{R}_{\mathrm{tip}}(\mathbf{q})\mathbf{o}, \qquad \mathbf{a}(\mathbf{q}) = \mathbf{R}_{\mathrm{tip}}(\mathbf{q})\mathbf{e}_3 . \qquad (10)
$$

For each revolute joint $j$ with world-axis unit vector $\boldsymbol{\omega}_j$ and pivot $\mathbf{p}_j$, the geometric position and axis Jacobian columns are $\mathbf{J}_p[:,j]=\boldsymbol{\omega}_j\times(\mathbf{x}-\mathbf{p}_j)$ and $\mathbf{J}_a[:,j]=\boldsymbol{\omega}_j\times\mathbf{a}$; both are computed analytically and verified against finite-difference FK derivatives in unit tests.

Structured-light scanning does not require constraining roll about the camera optical axis at the IK stage (its influence on acquisition is instead captured by incidence and geometry constraints elsewhere). We therefore use a 5-DoF damped least-squares (DLS) IK solver on the residual $\mathbf{e}=[\mathbf{x}_t-\mathbf{x}(\mathbf{q});\; w_a(\mathbf{a}_t-\mathbf{a}(\mathbf{q}))]$ with weight $w_a=80$ mm/rad and stacked Jacobian $\mathbf{J}_{\mathrm{aug}}=[\mathbf{J}_p;\,w_a\mathbf{J}_a]$. At each damped step the joint update is

$$
\Delta\mathbf{q} = \mathbf{J}_{\mathrm{aug}}^{\mathsf{T}}\left(\mathbf{J}_{\mathrm{aug}}\mathbf{J}_{\mathrm{aug}}^{\mathsf{T}} + \lambda_{\mathrm{DLS}}^2\mathbf{I}\right)^{-1}\mathbf{e},\quad \lambda_{\mathrm{DLS}}^2 = 0.05\left(0.03\max(\sigma_{\max},1)\right)^2 + 10^{-2}, \qquad (11)
$$

with $\sigma_{\max}$ the largest singular value of $\mathbf{J}_{\mathrm{aug}}$. Single-step joint increments are norm-clamped to $0.4$ rad. The solver runs at most $70$ iterations and terminates when position error is below $2.0$ mm and axis error is below $0.06$ rad. Seeds are attempted *sequentially* in the fixed order `[clamped warm seed (if supplied)]` followed by five fixed preset configurations; if no warm seed is supplied (`seed=None`, as in baseline reachability gates), only the five presets are tried. The solver **returns the first seed that converges**—it does not enumerate all solutions and pick a minimum-error or minimum-travel one. IK results are cached by rounded target position, axis and seed.

A joint vector $\mathbf{q}$ belongs to the feasible set $\mathcal{C}_{\mathrm{arm}}$ only if all four conditions hold: (i) joint limits $\pm\pi$ rad (all URDF limits in the benchmark chain are $\pm\pi$ rad), with candidate joint vectors clamped to a $0.05$ rad margin from limits and additionally required to pass `within_limits` with a $0.025$ rad margin; (ii) manipulability gate: minimum singular value of the position Jacobian $\sigma_{\min}(\mathbf{J}_p)\ge 50$ mm/rad; (iii) workpiece clearance $d_{\mathrm{mesh}}(\mathbf{q})\ge 45$ mm; and (iv) table clearance $d_{\mathrm{table}}(\mathbf{q})\ge 15$ mm. Clearances are evaluated on discrete sample points along link centre lines from the shoulder link to the wrist (five equally spaced interior points per segment, parameter $t\in\{0,0.2,\dots,0.8\}$), five points along the tool/flange segment and the optical centre: $d_{\mathrm{mesh}}$ is the minimum distance from these points to the workpiece triangle mesh (Open3D closest-point queries [15]), and $d_{\mathrm{table}}=\min(z_{\mathrm{sample}}-z_{\mathrm{table}})$. In addition, the metrology evaluator models the table as an opaque solid plane: any viewpoint with $\mathbf{x}_z\le z_{\mathrm{table}}$ is geometrically unmeasurable and never contributes coverage. Importantly, our clearance check is a *sampled centre-line* clearance test rather than a full solid-volume or swept-volume collision detection (Section 6.8, limitation L3); we therefore report minimum sampled clearances explicitly instead of claiming certified whole-arm collision freedom.

### 4.2 Candidate pool and IK-bound Stage 1

Planning proceeds sequentially up to $K_{\max}=10$ views unless early stopping triggers. At step $t$, with previous accepted joint configurations $\mathbf{q}_{\mathrm{prev}}$ and $\mathbf{q}_{\mathrm{prev2}}$ (both initialised to the robot home posture $\mathbf{q}_{\mathrm{init}}$), the planner builds the `legacy` candidate pool of Cartesian pose proposals $(\mathbf{x}_c,\mathbf{a}_c)$ from three sources:

- **Free-space field proposals:** continuous maximisation of $J$ inside a bounding box around the part using $\mathbf{a}$ on the unit sphere from 3 starting poses with SLSQP.
- **Uncovered-biased normal-offset proposals:** internal probes ordered by uncovered relevance are non-maximally suppressed (minimum pairwise probe distance $45$ mm, at most $\max(2N_{\mathrm{unc}},12)=12$ probes); probe $j$ proposes $\mathbf{x}_c=\mathbf{P}_j+\mathbf{n}_j^{+}d_{\mathrm{so}}$ (normal oriented to positive $z$, clamped to bounds) and $\mathbf{a}_c=\mathrm{unit}(\mathbf{P}_j-\mathbf{x}_c)$, with standoff $d_{\mathrm{so}}=490$ mm.
- **Spherical ring proposals:** $N_{\mathrm{sph}}=14$ Fibonacci sphere directions with deterministic phase $0.3(t\bmod 5)$, discarding downward directions with $d_z<-0.15$, placed at $\mathbf{x}_c=\mathrm{clip}(\mathbf{x}_{\mathrm{cent}} + d_{\mathrm{so}}\mathbf{d})$ and aimed at the part centre $\mathbf{x}_{\mathrm{cent}}$.

Every pool proposal receives a raw field score $J(\mathbf{x}_c,\mathbf{a}_c)$. The shortlist for expensive IK binding comprises the top $\max(N_{\mathrm{coarse}},2k_{\mathrm{ref}})=14$ proposals by raw $J$ plus six evenly spaced indices from the remaining tail to retain pose diversity (at most 20 candidates). Each shortlisted pose is converted to joint space by `ik(x_c, a_c, seed=q_prev)` (warm start plus the five presets, collision check disabled inside IK itself), and candidates failing IK, `feasibility_detail` or the $0.025$ rad joint-limit margin are discarded. Surviving candidates form Stage 1.

### 4.3 Outer score: effective gain, precision weighting and motion cost

For an IK-bound candidate $\mathbf{q}$ with sensor pose $(\mathbf{x},\mathbf{a})$, the planner's internal metrology model predicts, for each internal probe $j$, its geometric visibility indicator or probability together with a nominal survival probability $p_{\mathrm{surv},j}$ and expected per-observation range standard deviation $\sigma_j$ (formulas in Section 5.2). Crucially, prediction during planning is evaluated under the **nominal reflectance prior** $\rho_{\mathrm{prior}}=0.85$, never under true local albedo. The expected *precision-weighted effective coverage gain* is

$$
g_{\mathrm{eff}}(\mathbf{q}) = \frac{1}{A_{\mathrm{tot}}}\sum_{j=1}^{N_{\mathrm{plan}}} A_j\,p_{\mathrm{surv},j}\,\big(1-C_{{\mathrm{cov}},j}\big)\,w_{\mathrm{prec},j},\quad w_{\mathrm{prec},j} = (1-p_w) + p_w\,q_{\mathrm{prec},j},\quad q_{\mathrm{prec},j} = \frac{1}{1+(\sigma_j/\sigma_{\mathrm{base}})^4}, \qquad (12)
$$

where $A_j$ is probe area weight, $C_{\mathrm{cov},j}$ is the accumulated model coverage probability from previously executed views, $\sigma_{\mathrm{base}}=0.03$ mm and $p_w=0.45$ (`prec_weight`). The fourth-power weighting penalises grazing or long-standoff observations without forbidding them. To combine quantities of different magnitudes, the log field value $\ell_j = \ln(\max(J_j,10^{-12})/10^{-3})$ is min–max normalised using bounds computed once over Stage-1 candidates *before* inner refinement ($\ell_{\min,0}, s_0$):

$$
S(\mathbf{q}) = w_{\mathrm{cov}}g_{\mathrm{eff}}(\mathbf{q}) + w_{\mathrm{info}}\,\mathrm{norm}_{\ell}(J) - \lambda_{\mathrm{move}}\frac{\|\mathbf{q}-\mathbf{q}_{\mathrm{prev}}\|_2^2}{r_{\mathrm{tr}}} - \lambda_{\mathrm{smooth}}\frac{\|\mathbf{q}-2\mathbf{q}_{\mathrm{prev}}+\mathbf{q}_{\mathrm{prev2}}\|_2^2}{r_{\mathrm{sm}}}, \qquad (13)
$$

with frozen parameters $w_{\mathrm{cov}}=3.00$, $w_{\mathrm{info}}=0.30$, $\lambda_{\mathrm{move}}=0.20$, $\lambda_{\mathrm{smooth}}=0.05$, reference scales $r_{\mathrm{tr}}=4.0$ rad$^2$ and $r_{\mathrm{sm}}=1.0$ rad$^2$, and $\mathrm{norm}_\ell(J)=(\ell-\ell_{\min,0})/\max(s_0,10^{-9})$ (zero when $s_0\le 10^{-9}$). The normalisation bounds $(\ell_{\min,0}, s_0)$ are intentionally frozen during inner refinement: otherwise maximising $\log J$ would simultaneously inflate the normalised field term and erase the benefit of coverage-oriented checkpoints.

### 4.4 Inner manifold refinement along the log-field ascent path

Free-space field optima rarely correspond to reachable, singularity-free robot postures. Instead of refining $(\mathbf{x},\mathbf{a})$ in Cartesian space, we refine directly in joint space on the top $k_{\mathrm{ref}}=5$ Stage-1 candidates ranked by $S$. For a starting joint vector $\mathbf{q}^{(0)}=\mathbf{q}_{\mathrm{start}}$, the inner objective and its gradient are

$$
f(\mathbf{q}) = \ln J(\mathbf{x}(\mathbf{q}),\mathbf{a}(\mathbf{q})) - \lambda_{\mathrm{inner}}\|\mathbf{q}-\mathbf{q}_{\mathrm{prev}}\|_2^2,\quad \lambda_{\mathrm{inner}}=0.02, \qquad (14)
$$

$$
\nabla_{\mathbf{q}}f = \frac{\mathbf{J}_p^{\mathsf{T}}\nabla_{\mathbf{x}}J + \mathbf{J}_a^{\mathsf{T}}g_{\mathbf{a}}}{J} - 2\lambda_{\mathrm{inner}}\big(\mathbf{q}-\mathbf{q}_{\mathrm{prev}}\big), \qquad (15)
$$

where $\mathbf{J}_p$ and $\mathbf{J}_a$ come from FK (`sensor_state`) (Fig. 3 illustrates the field slices and inner ascent path) and $g_{\mathbf{a}}$ is the tangent optical-axis gradient of Eq. (7). At iteration $k$, a normalised step $\Delta\mathbf{q} = \eta_{\mathrm{in}}\,\nabla_{\mathbf{q}}f/\|\nabla_{\mathbf{q}}f\|_2$ with $\eta_{\mathrm{in}}=0.10$ rad is attempted with multiplicative backtracking factors $(1, 0.5, 0.25, 0.1)$. A trial point $\mathbf{q}_{\mathrm{try}}=\mathrm{clamp}(\mathbf{q}^{(k)}+\Delta\mathbf{q},\;0.05\text{ rad})$ is accepted if and only if $f(\mathbf{q}_{\mathrm{try}})\ge f(\mathbf{q}^{(k)})-10^{-9}$ **and** $\mathbf{q}_{\mathrm{try}}\in\mathcal{C}_{\mathrm{arm}}$ (full feasibility gate, collision/clearance enabled). Up to 16 accepted steps are taken, and the trace $[\mathbf{q}^{(0)},\mathbf{q}^{(1)},\dots,\mathbf{q}^{(M)}]$ records every accepted iterate including the start.

Pure inner maximisation of $\log J$ (labelled `j_only` in ablations) simply takes $\mathbf{q}^{(M)}$. Our default `path` mode instead subsamples up to five checkpoints from the trace at rounded indices $\mathrm{round}(\mathrm{linspace}(0,M,5))$—which always include index $0$, i.e. $\mathbf{q}^{(0)}$—and scores every feasible checkpoint with the outer objective $S$ using the frozen bounds $(\ell_{\min,0},s_0)$. The checkpoint with highest $S$ replaces that candidate in Stage 1. Because index $0$ is always evaluated and outer scoring is deterministic, each refined candidate's outer score is at least its unrefined score ($S(\mathbf{q}_{\mathrm{best\ cp}})\ge S(\mathbf{q}^{(0)})$), while still allowing intermediate steps along the log-field path to win when they improve coverage, precision or motion regularity. Finally, all Stage-1 candidates—both the five replaced refined entries and the remaining unrefined ones—are re-scored with the same fixed bounds and the global argmax is executed. Hence the selected view's outer score is guaranteed to be at least the best unrefined Stage-1 outer score.

### 4.5 Closed-loop belief update, geometric Gaussian prior and stopping

After selecting and executing a viewpoint $\mathbf{q}_{t}$, the simulator generates a physical measurement outcome `obs_true` using **true local reflectance** $\rho_l$ (including unknown dark patches in mismatch experiments) and draws surviving probes with a planner-internal generator $\mathrm{RNG}(770000+131t+11)$: a probe survives iff it is geometrically visible and its uniform draw is below $p_{\mathrm{surv}}^{\mathrm{true}}$. This internal seed sequence is independent of the evaluation seeds used for reporting, so planned trajectories are invariant to the evaluation draw seeds. Two internal states are tracked: the model-based coverage probability $C_j$, updated for every run by $C_j\leftarrow 1-(1-C_j)(1-p_{\mathrm{surv},j}^{\mathrm{nom}})$, and the observation-driven coverage $O_j$, updated only for `observed` and `hybrid` feedback by

$$
O_j \leftarrow 1 - (1-O_j)\big(1 - g_{\mathrm{obs}}\,\mathbb{1}_{\mathrm{surv},j}\big),\qquad g_{\mathrm{obs}}=0.85, \qquad (16)
$$

where $\mathbb{1}_{\mathrm{surv},j}\in\{0,1\}$ is the physical survival indicator at the executed view. The parameter `feedback_source` selects which quantity enters the field-relevance coverage term $C_{\mathrm{cov}}$ in Eq. (9):

- `model` (default `mif_default`): $C_{\mathrm{cov}} = C$, i.e. purely model-predicted nominal coverage under $\rho_{\mathrm{prior}}=0.85$; the field relevance is not informed by real survival.
- `observed` (`fb_obs`): $C_{\mathrm{cov}} = O$, the decayed survival count belief driven by actual surviving probes, which directly reflects true local albedo.
- `hybrid` (`fb_hybrid`): $C_{\mathrm{cov}} = \tfrac{1}{2}(C+O)$, an equal blend of model and observed belief.

In the current implementation, `feedback_source` controls field-relevance conditioning; candidate expected gain $g_{\mathrm{eff}}$ and the early-stopping estimate continue to use the model-based nominal belief $C$ (predicted with $\rho_{\mathrm{prior}}=0.85$). Point cloud positions fed into the Gaussian prior are the *nominal* probe locations `points[surv]` (`gs_noisy_obs=False` by default; noisy offsets using $\sigma_j, b_j$ were additionally tested in Round 11 without changing conclusions).

Independently of coverage probability, a geometric confidence field $\mathrm{conf}_{\mathrm{gs}}$ is maintained over measured (surviving) points when `use_gs_prior=True`. Let $\mathcal{P}_{\mathrm{obs}}$ be the set of surviving measured points (capped at $N_{\mathrm{gs,max}}=2500$). A deterministic uniform subset of $n_{\mathrm{sub}}=\min(N_{\mathrm{obs}},900)$ centres is chosen; each centre $\mathbf{c}_g$ gets an outward normal $\mathbf{n}_g$ from the principal eigenvector (smallest eigenvalue of the covariance matrix via batched `eigh`) of its 8 nearest neighbours. Each point is represented by a flattened 3D Gaussian kernel with local axes $(b_w, b_w, 0.22 b_w)$ where $b_w=45$ mm (`gs_bandwidth_mm`). At a query point $\mathbf{u}$, summing the unweighted Gaussian density kernels over the $k=\min(24,n_{\mathrm{sub}})$ nearest Gaussian centres gives an overlap $\mathrm{overlap}(\mathbf{u})=\sum_{g\in\mathcal{N}_{24}(\mathbf{u})}\exp[-\tfrac12\sum_{d=1}^{3}(([\mathbf{R}_g^{\mathsf{T}}(\mathbf{u}-\mathbf{c}_g)]_d)/s_{g,d})^2]$, and the local geometric confidence is

$$
\mathrm{conf}_{\mathrm{gs}}(\mathbf{u}) = \mathrm{clip}\!\left(1 - \exp\!\left[-\tfrac{1}{2}\,\mathrm{overlap}(\mathbf{u})\right],\,0,\,1\right). \qquad (17)
$$

We emphasise what this term is and is not: it is a *local surface-sampling density prior* in flattened anisotropic Gaussian form, borrowing the geometric primitive of 3DGS [8] to down-weight regions already densely populated by surviving measurements. It does not represent optical texture, colour or radiance, and no neural or rasterisation-based 3DGS optimisation loop is run. Early stopping is triggered after executing the current view if the planner's internal estimated effective coverage reaches $\tau_{\mathrm{cov}}=0.85$ (`stop_at_target=True`). On the main benchmark this threshold is never reached under the physical dropout ceiling, so MIF-ARM executes all 10 views for every workpiece and seed.

![**Figure 2.** Full MIF-ARM pipeline from CAD workpiece and URDF robot model to measurement-aware field conditioning, legacy candidate pool, Stage-1 IK binding and outer scoring, path-mode manifold refinement with checkpoint selection, and closed-loop feedback from model or observed survival.](figures/fig2_framework.png){ width=100% }

![**Figure 3.** Measurement-aware information field slices and manifold inner refinement. (a) Field and measurement-quality response evaluation; (b) conditioned relevance and geometric weighting; (c) joint-space log-$J$ ascent trace with start configuration $q(0)$, end of log-$J$ ascent and the outer-optimal checkpoint ($\max S$, selected) connected by feasible joint steps.](figures/fig3_field_manifold.png){ width=100% }

### 4.6 Counterfactual post-hoc feasibility filtering

To isolate Cut B (manifold-integrated planning versus post-hoc Cartesian planning) we implemented `plan_posthoc`, which mimics the common engineering practice of first computing a view sequence for the sensor and only afterwards checking robot reachability. It proceeds in two strictly separated phases. In phase one, a purely Cartesian sequence of $n_{\mathrm{cart}}$ views is planned **without any IK, joint-limit or clearance query**. At each Cartesian step it forms a candidate pool from `legacy` proposals plus uncovered-normal cone candidates, scores each proposal by

$$
S_{\mathrm{cart}}(\mathbf{x},\mathbf{a}) = w_{\mathrm{cov}}\,g(\mathbf{x},\mathbf{a}) + w_{\mathrm{info}}\,\mathrm{norm}_{\ell}(J),\quad g = \frac{1}{A_{\mathrm{tot}}}\sum_j A_j\,p_{\mathrm{surv},j}\,(1-C_j), \qquad (18)
$$

where $g$ is the model-predicted new survival-weighted coverage gain without the $w_{\mathrm{prec}}$ factor and with no travel or smoothness term. Poses that are near-duplicates of an already chosen Cartesian view (Euclidean distance $<15$ mm **and** axis dot product $>0.995$ simultaneously) are skipped. After each Cartesian choice, `covered_prob` and `measured_pts` (from the same internal RNG draw) are updated as if the view had actually been acquired by the robot, and the conditioned field is updated accordingly. In phase two, the fixed list `cart_views` of length $n_{\mathrm{cart}}$—in its original order, with no 2-opt or joint-space reordering—is bound sequentially by `arm.ik(x, a, seed=q_seed)` followed by `arm.feasible` and the $0.025$ rad limit margin. Here `q_seed` is initialised to $\mathrm{clamp}([0,-0.6,1.4,0,1.0,0])$ and is updated to $\mathbf{q}$ **only after a successful binding** (it is left unchanged when a candidate is rejected). Candidates that fail IK or feasibility are simply skipped, producing a jump directly from the last accepted joint configuration to the next accepted one. Binding stops as soon as $K_{\max}=10$ views have been accepted. Two variants are evaluated:

- **`posthoc_batch`:** $n_{\mathrm{cart}}=K_{\max}=10$ Cartesian views are planned and then all 10 are offered to phase-two IK binding. Rejected views are not replaced, so mean executed views are 7.50 out of 10 (mean rejection fraction 25.0%, corresponding to an average of 2.50 rejected proposals per run).
- **`posthoc_fill`:** $n_{\mathrm{cart}}=40$ Cartesian views are planned and offered to phase-two binding in sequence until 10 pass. This variant always reaches 10 executed views (mean 10.0), with an average rejection fraction of 7.08% (range 2.5–15.0%, or 2.83 rejected proposals on average before the 10-view target is filled).

We stress two interpretive caveats for Section 6.2. First, in phase one the Cartesian belief update treats rejected Cartesian views as if they had been measured, so internal belief and physical acquisition decouple. Second, when an intermediate waypoint is rejected in `posthoc_fill`, its neighbours become adjacent in the *executed* sequence even though they were far apart in the planned Cartesian trajectory, which directly inflates executed joint travel and roughness. Moreover, because `posthoc_*` uses an augmented pool (adding `unc_cands`) and omits precision weighting and inner refinement, differences relative to `mif_default` reflect the whole two-stage design rather than IK post-filtering in isolation.

## 5. Structured-light metrology model and experimental protocol

### 5.1 Geometric visibility and physical unobservability of table contact

The simulated scanner is parameterised by horizontal and vertical FOV angles of $38.26^\circ\times21.94^\circ$, nominal working distance $490$ mm, depth of field $[350,650]$ mm, maximum incidence angle $\theta_{\mathrm{inc}}^{\max}=45^\circ$ and occlusion tolerance $\tau_{\mathrm{occ}}=3.0$ mm. For a target point $\mathbf{P}_j$ with outward normal $\mathbf{n}_j$ and a sensor at $(\mathbf{x},\mathbf{a})$, geometric measurability $\mathrm{geom}_j$ requires simultaneously: (i) projection inside the *exact rectangular* FOV (both horizontal and vertical half-angle inequalities); (ii) range $r_j=\|\mathbf{x}-\mathbf{P}_j\|$ within $[350,650]$ mm; (iii) incidence angle $\eta_j^{\mathrm{deg}}=\arccos(\max(\mathbf{n}_j\cdot\hat{\mathbf{d}}_j,0))\le 45^\circ$ with $\hat{\mathbf{d}}_j$ pointing from surface to camera; (iv) line-of-sight clearance via Open3D ray casting, i.e. first intersection distance $t_{\mathrm{hit}}\ge r_j-3.0$ mm; and (v) sensor position above the table ($\mathbf{x}_z>z_{\mathrm{table}}$).

All workpiece AABBs rest directly on the table plane $z=z_{\mathrm{table}}$ (with `table_z_mm` = 60 mm for the i10 suite and 40 mm for the i5/i7 cell layouts). Any surface element facing downward into contact with the table ($n_z\approx-1$) is physically occluded from *every* viewpoint above the table. For the thin plate, the flat contact area alone accounts for 37.75% of total surface area; more generally, 21.5%–37.8% of area has $n_z<-0.2$ across the six workpieces (Table 2). Consequently, nominal 100% full-surface coverage is physically unattainable, and we introduce a free-space reference upper bound $U_{\mathrm{free}}$ to contextualise achievable coverage.

$U_{\mathrm{free}}$ is computed with no robot arm and no joint limits by sampling 300 Fibonacci sphere directions around the part at the nominal standoff of 490 mm (filtered to camera above the table), testing incidence $\le 45^\circ$, depth-of-field and FOV membership, ray occlusion and ignoring photometric dropout. It represents a kinematically unconstrained geometric union reference—not a strict mathematical supremum of optimal free-space placement—so ratios of achieved coverage to $U_{\mathrm{free}}$ are interpreted as reference-normalised scores.

**Table 2.** Workpiece geometry, table support and free-space coverage reference.

| Workpiece | AABB (mm) | Area ($10^3$ mm$^2$) | $z_{\mathrm{tab}}$ (mm) | Flat contact | $n_z<-0.2$ | $U_{\mathrm{free}}$ | MIF geom. / $U_{\mathrm{free}}$ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Flange housing | $184.0 \times 183.8 \times 100.0$ | 109.2 | 60 | 20.1\% | 21.6\% | 0.7043 | 78.7\% |
| Structural bracket | $230.0 \times 170.0 \times 78.0$ | 126.5 | 60 | 28.8\% | 31.4\% | 0.6360 | 84.5\% |
| Thin plate | $65.5 \times 65.5 \times 3.0$ | 18.7 | 60 | 37.8\% | 37.8\% | 0.6156 | 79.9\% |
| Demo housing | $320.0 \times 240.0 \times 210.0$ | 274.8 | 60 | 28.0\% | 35.8\% | 0.6591 | 79.5\% |
| Robot link 1 | $158.0 \times 199.2 \times 239.2$ | 176.6 | 60 | 9.9\% | 22.1\% | 0.9001 | 72.4\% |
| Robot link 3 | $223.4 \times 138.9 \times 140.4$ | 113.7 | 60 | 1.4\% | 33.8\% | 0.7963 | 88.3\% |

*Note.* Mean $U_{\mathrm{free}}$ across the six workpieces is 0.7186; MIF-ARM's mean ratio of geometric union coverage to $U_{\mathrm{free}}$ is 0.8054. Flat contact is the area fraction with surface normal essentially parallel to $-z$ in contact with the table plane; $n_z<-0.2$ is the total downward-facing area fraction.

### 5.2 Photometric dropout, measurement error and GUM fusion

For a geometrically visible probe $j$ at range $r_j$, incidence angle $\eta_{j}^{\mathrm{deg}}$ (in degrees) and true local reflectance $\rho_{l,j}$ (0.85 in uniform-albedo benchmarks), normalised signal intensity is

$$
I_j = \mathrm{clip}\!\left(\rho_{l,j}\,\max(\cos\eta_j^{\mathrm{deg}},\,0.02)\,\left(\frac{490}{\max(r_j,1)}\right)^2,\,0,\,1\right). \qquad (19)
$$

Point dropout is modelled by a four-parameter logistic survival model with fixed, declared weights $\mathbf{w}_{\mathrm{surv}}=[2.0,-1.2,-2.4,1.6]$ applied to features $[1,\; r_j/490-1,\; \eta_j^{\mathrm{deg}}/90,\; I_j-0.5]$:

$$
p_{\mathrm{surv},j} = \sigma_{\mathrm{log}}\!\left(2.0 - 1.2\!\left(\frac{r_j}{490}-1\right) - 2.4\,\frac{\eta_j^{\mathrm{deg}}}{90} + 1.6\,(I_j-0.5)\right). \qquad (20)
$$

At nominal working distance, normal incidence and mid-grey intensity $I=0.5$, survival probability is $\sigma_{\mathrm{log}}(2.0)=0.8808$: even ideal observations have an expected 11.9% point attrition per single view. For each surviving observation, the random range noise standard deviation $\sigma_j$ and normal-direction systematic bias $b_j$ are

$$
\sigma_j = \sigma_0\left(\frac{r_j}{490}\right)^2\frac{1}{\max(\cos^2\eta_j,10^{-4})}\frac{0.85}{\max(\rho_{l,j},0.05)},\quad \sigma_0=0.03\ \mathrm{mm}, \qquad (21)
$$

$$
b_j = b_0\left(\frac{1}{\max(\cos\eta_j,0.05)}-1\right)\left(\frac{r_j}{490}\right)^2\frac{0.85}{\max(\rho_{l,j},0.05)},\quad b_0=0.04\ \mathrm{mm}, \qquad (22)
$$

so a single noisy point along the surface normal is $\mathbf{y}_j = \mathbf{P}_j + \mathbf{n}_j(b_j + \xi\sigma_j)$ with $\xi\sim\mathcal{N}(0,1)$. Multi-view point fusion for **all** planners and baselines uses GUM inverse-variance weights [4]

$$
\hat{\mathbf{P}}_j = \frac{\sum_{m\in\mathcal{M}_j} w_{m,j}\,\mathbf{y}_{m,j}}{\sum_{m\in\mathcal{M}_j} w_{m,j}},\qquad w_{m,j} = \frac{1}{\max(\sigma_{m,j},10^{-4})^2}, \qquad (23)
$$

where $\mathcal{M}_j$ is the set of observations in which probe $j$ survived. Inverse-variance averaging reduces independent zero-mean random variance by $\sim 1/|\mathcal{M}_j|$ but **cannot average away systematic normal bias** $b_j$ when views repeat similar incidence angles—one reason angular diversity matters for dimensional accuracy.

Transparency statement: the survival weights, $\sigma_0$ and $b_0$ form an *explicit parametric simulation model* chosen to reproduce realistic qualitative trends (higher attrition and error at grazing angles, larger ranges and low reflectance). They were not calibrated by fitting to a specific commercial fringe projector–camera pair. This keeps planner evaluation fully reproducible and completely independent of planner internals, at the cost of simulation-to-real transfer limitations discussed in Section 6.8.

### 5.3 Independent evaluation probes and metrics

Strict separation is maintained between planner probes and evaluation probes. The planner operates on 3000 internal probes; all reported metrics are computed on a separate set of $5000$ area-weighted reference surface probes generated for each workpiece with a dedicated seed (`seed + 991`) and never exposed to the planner's scoring functions. For each `(workpiece, method)` pair the viewpoint sequence is planned **once**, and only the random dropout draws and Gaussian measurement noise realisations on the held-out probes vary across five independent draw seeds $\{11,23,37,51,67\}$. Thus 30 paired `(workpiece, seed)` runs comprise 6 geometry instances × 5 independent stochastic measurement realisations.

- **Geometric union coverage** $C_{\mathrm{geom}}$: area-weighted fraction of reference probes geometrically measurable by at least one executed view.
- **Effective coverage** $C_{\mathrm{eff}}$: area-weighted fraction of reference probes with at least one surviving observation in the fused reconstruction (incorporating dropout).
- **Feature effective coverage** $C_{\mathrm{feat}}$: among a strict feature subset $\mathcal{F}$ of reference probes, $C_{\mathrm{feat}} = \sum_{j\in\mathcal{F}} A_j s_j / \sum_{j\in\mathcal{F}} A_j$, where $s_j\in\{0,1\}$ is survival union and $\mathcal{F}$ is the top 25% by kNN normal-dispersion score (k=11 including self, mean normal angle over the 10 neighbours; percentile threshold $P_{75}$). Dividing by $\sum_{j\in\mathcal{F}}A_j$ normalises to the feature subset itself.
- **Dimensional accuracy**: Euclidean distance from each fused surviving point $\hat{\mathbf{P}}_j$ to its closest point on the ground-truth triangle mesh (`compute_closest_points`), reported as RMSE, MAE and 95th percentile (P95). It is a 3D Euclidean deviation, not only a normal component.
- **Joint motion metrics**: computed on the *executed* joint sequence $\mathbf{q}_1,\dots,\mathbf{q}_n$ only (the common robot motion from home posture to $\mathbf{q}_1$ and return motion are excluded for all methods). Joint travel is $L_{\mathrm{tr}}=\sum_{i=1}^{n-1}\|\mathbf{q}_{i+1}-\mathbf{q}_i\|_2$ (rad); path roughness is $S_{\mathrm{path}}=\frac{1}{\max(n-2,1)}\sum_{i=1}^{n-2}\|\mathbf{q}_{i+2}-2\mathbf{q}_{i+1}+\mathbf{q}_i\|_2^2$ (rad$^2$, defined as 0 when $n<3$); maximum step is $\max_i\|\mathbf{q}_{i+1}-\mathbf{q}_i\|_2$.
- **Approximate cycle time**: for each consecutive pair of executed joint configurations, per-axis change $\Delta q_d$ is assigned trapezoidal motion duration $t_d=\Delta q_d/v_{\max}+v_{\max}/a_{\max}$ if $\Delta q_d>v_{\max}^2/a_{\max}$ and $2\sqrt{\Delta q_d/a_{\max}}$ otherwise, with $v_{\max}=2.0$ rad/s and $a_{\max}=4.0$ rad/s$^2$. Per-view transit time is $\max_d t_d$, summed over consecutive pairs plus $0.2$ s per view for acquisition. This is an approximate screening proxy, not a controller-certified cycle time.
- **Safety counts**: `table_violations` counts executed views violating table clearance, and `infeasible_exec` counts executed views failing the feasibility gate.

### 5.4 Baseline planners and fairness adaptation

Seven baseline planners are compared (Table 3). Reimplementing literature view planners carries well-known fairness risks: naively evaluating them on STL vertex voxels under-represents dense or finely tessellated patches, and evaluating their Cartesian proposals without robot reachability penalises them unfairly while filtering ours by IK—or vice versa. Our adaptation enforces four shared fairness rules:

- **Common surface probe model.** Every baseline's internal `planning_methods` surface representation uses 24,000 area-weighted surface samples drawn from the triangle mesh (`seed=555001`), voxelised to the baseline's spacing (14 mm for all adaptive baselines, 18 mm for `normal_raster`) instead of raw STL vertices. Final scoring is always performed by the *same* `ScanMetrology.evaluate_views` on the held-out probes, never by a baseline's internal coverage proxy.
- **Uniform reachability gate.** During baseline candidate filtering (`reachable(point, eye)`), orientation is aimed at that candidate's own target point ($\mathbf{a}=\mathrm{unit}(\mathrm{point}-\mathrm{eye})$), not a global centroid (fixed after pre-study audit R01). Reachability uses `ik` with `seed=None` (the five fixed presets, identical for all methods) plus `feasibility_detail`.
- **Sequential IK binding without order repair.** The ordered view list returned by each baseline's internal `plan` is preserved in original sequence (no 2-opt route smoothing for baselines, so smoothness comparisons are genuine). Views are bound by `ik(seed=q_seed)` warm-started sequentially; IK-infeasible or clearance-violating views are skipped and `q_seed` advances only on accepted views. Consequently a baseline with many unreachable internal views can terminate with fewer than 10 executed views.
- **Baseline-specific internal stopping.** Greedy NBV, Vis.-cone and GS-NBV are configured with `target_fraction=0.98` relative to their **internal geometric coverage** proxy. Because geometric visibility ignores dropout and reaches its ceiling early on some shapes (especially small or partially occluded shapes), NBV executes on average 8.33 views rather than 10 (and as few as 1 view on the small thin plate on the narrower i7 cell). We do not artificially force extra views onto baseline outputs.

**Table 3.** Baseline planners, literature origin and fair adaptation settings.

| Method key | Display name | Origin / principle | Internal settings (after fair adaptation) |
|:---|:---|:---|:---|
| `nbv` | Greedy NBV | Classic greedy geometric coverage NBV [2] | spacing 14 mm, target_fraction 0.98 |
| `degeneracy_nbv` | Degeneracy-NBV | Degeneracy-aware view planning adapted from Yang et al. [6] | spacing 14 mm, max_candidates 120 |
| `visibility_cone` | Vis.-cone | Visibility-cone / incidence-constrained geometric NBV | spacing 14 mm, target_fraction 0.98 |
| `feature_fmq` | FMQ feature | Feature-oriented modulation quality (FMQ) adapted from Zhang et al. [5] | spacing 14 mm, max_views 10 |
| `gain_frontier` | Gain-frontier | Local coverage gain and weakest-first frontier branching adapted from IntelX [14] | spacing 14 mm |
| `gs_nbv` | GS-NBV (adapted) | Gaussian-splatting-inspired view information scoring adapted from 3DGS/active GS ideas [8,10,11] | spacing 14 mm, top_k 24, render $96 \times 64$, target_fraction 0.98 |
| `normal_raster` | Normal raster | Deterministic orientation-grouped raster sweep | spacing 18 mm |

*Note.* All baselines are adapted to surface-viewpoint selection on the shared 24,000-sample surface model and bound by the same URDF IK and feasibility gate; they are not verbatim runs of the original authors' codebases or full neural/3DGS training pipelines. `posthoc_batch` and `posthoc_fill` additionally serve as MIF-based post-hoc counterfactuals (Section 4.6).

### 5.5 Frozen hyperparameters, cold timing and statistical analysis

Planner, field and metrology parameters were frozen before running the final benchmarks (complete parameter listings are given in Supplementary Tables S1–S3). MIF-ARM defaults are `field_mode='measurement'`, `optimize_on_manifold=True`, `inner_mode='path'`, `closed_loop=True`, `feedback_source='model'`, `use_gs_prior=True`, `cand_mode='legacy'` and `max_views=10`.

Timing protocol: before timing each baseline `(part, method)` run we clear the shared IK cache (`arm._ik_cache`), feasibility cache (`arm._cache`) and clearance cache (`arm._clr_cache`) so planners do not benefit from warm memoisation left by earlier methods. Each `(part, method, seed)` row records cold planning time `plan_time_s`. Wall-clock times vary with CPU load across separate process invocations (e.g. `mif_default` averages 5.34 s in Round 20 versus 5.23 s in the independent Round 21 rerun), whereas non-timing trajectory and coverage metrics reproduce bit-for-bit across processes (maximum absolute difference across all 11 geometric/motion/coverage metrics = 0.0).

Statistical inference is pre-declared to avoid selective reporting. Primary significance claims use two-sided paired Wilcoxon signed-rank tests [16] with Holm–Bonferroni step-down correction [17] **within each metric family** of comparisons against the reference (family size 7 baselines for the main benchmark; family size 8 for the ablation benchmark), at $\alpha=0.05$. Two-sided rank-biserial correlation $r_{\mathrm{rb}}$ and 95% percentile bootstrap confidence intervals (10,000 resamples of paired differences with fixed seed 20270101) [18] of the mean difference are reported alongside. Because the Wilcoxon test weights rank magnitudes whereas bootstrap CIs describe the mean of raw differences, the two can disagree when a few pairs improve by large amounts while a majority move slightly in the opposite direction; we report such cases explicitly rather than choosing whichever test favours our method. To probe sensitivity to treating five stochastic seeds of the same geometry as independent draws, we additionally compute workpiece-aggregated paired Wilcoxon tests over the six workpiece means ($n=6$ pairs) as a conservative robustness check.

## 6. Results and discussion

### 6.1 Main benchmark: coverage–accuracy–motion trade-offs

Table 4 reports overall performance on the six-workpiece benchmark (30 paired `(part, seed)` runs per method, frozen parameters), and Table 5–Table 6 give paired comparisons against MIF-ARM. Greedy NBV remains the strongest baseline on raw coverage and accuracy among the tested methods, and we do not claim uniform dominance over it. MIF-ARM's effective coverage (0.5242) and feature effective coverage (0.5049) exceed NBV's (0.5089, 0.4605, a relative feature gain of 9.6%), but **neither coverage difference is statistically significant after Holm correction**: effective coverage $p_{\mathrm{Holm}}=0.1359$ (95% CI [-0.0011, +0.0325], 17/30 runs with higher MIF effective coverage), and feature coverage $p_{\mathrm{Holm}}=0.1357$ (17/30 better, 12/30 worse, 1 ties). Notably, the feature-coverage bootstrap 95% CI [+0.0062, +0.0870] excludes zero while the Wilcoxon–Holm test does not reach significance: a subset of large feature-coverage gains coexists with many small pairwise losses (rank-biserial $r_{\mathrm{rb}}=0.315$). We pre-declared Wilcoxon–Holm as the decision criterion and therefore classify the coverage advantage over NBV as *suggestive, not confirmed*.

The decisive and statistically robust difference against Greedy NBV is **path regularity**. MIF-ARM reduces joint path roughness from 8.17 to 1.49 rad$^2$ (81.8% reduction, $p_{\mathrm{Holm}}=7.1\times10^{-5}$, lower on 25/30 runs) and maximum joint step from 2.86 to 1.60 rad. Mean joint travel drops by 28.0% (11.10 to 8.00 rad; raw Wilcoxon $p=0.0153$), but the Holm-adjusted value is $p_{\mathrm{Holm}}=0.0613$—just above the 0.05 threshold, so we describe the travel reduction as marginal after multiplicity correction. NBV's early geometric stopping (mean 8.33 views) helps its geometric economy per acquired view but leaves uncovered pockets that MIF-ARM's ten views and field-conditioned proposals can still reach.

Against the other six baselines, MIF-ARM achieves significantly higher effective coverage and feature effective coverage (all $p_{\mathrm{Holm}}\le 4.5\times10^{-4}$ in Table 5). Two of these baselines—GS-NBV (adapted) and Normal raster—show much smaller travel (1.29 rad and 1.63 rad) and roughness (0.17 and 0.22 rad$^2$) than MIF-ARM ($p_{\mathrm{Holm}}=1.1\times10^{-5}$ and $4.3\times10^{-5}$). This is not evidence of superior motion efficiency: their mean view counts are 4.83 and 10.00 respectively and their effective coverages collapse to 0.272 and 0.196 (viewing only small or narrowly oriented surface regions). Conversely, Degeneracy-NBV and Vis.-cone have travel not significantly lower than MIF-ARM ($p_{\mathrm{Holm}}=0.0613$ and $0.1126$).

Dimensional accuracy exhibits a genuine coverage–accuracy trade-off. MIF-ARM's mean fusion RMSE is 0.0348 mm (P95 0.0710 mm). It is significantly better than Degeneracy-NBV (0.0392 mm, $p_{\mathrm{Holm}}=0.0014$) and comparable to Feature-FMQ and Gain-frontier, but is **significantly worse** than Greedy NBV (0.0329 mm; MIF − NBV = +0.0019 mm, $p_{\mathrm{Holm}}=0.0176$) and higher than Normal raster (0.0221 mm) and GS-NBV (0.0269 mm). As predicted by Eqs. (21) and (22), methods that revisit a restricted set of favourable viewpoints accumulate high-quality, low-angle measurements on those regions while leaving larger, rougher errors on unmeasured or obliquely measured regions, whereas broad coverage forces some views at larger incidence angles. Fig. 4(c) plots this travel–roughness Pareto geometry explicitly.

![**Figure 4.** Main benchmark results (Round 20: six workpieces × five independent draw seeds). (a) Effective coverage and feature effective coverage per method relative to the free-space reference $U_{\mathrm{free}}$ (dashed line, $U_{\mathrm{free}}$ per part); (b) per-part distributions and mean effective coverage; (c) joint travel versus path roughness Pareto view; (d) fusion RMSE with standard deviation whiskers (dashed line marks nominal $\sigma_0=0.03$ mm).](figures/fig4_main_benchmark.png){ width=100% }

**Table 4.** Main benchmark overall metrics on six workpieces (mean, or mean $\pm$ SD for the two coverage columns).

| Method | Views | Geom. cov. | Eff. cov. | Feat. eff. cov. | RMSE (mm) | Travel (rad) | Rough. (rad$^2$) | Plan (s) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| MIF-ARM | 10.00 | 0.5770 | $0.5242 \pm 0.0704$ | $0.5049 \pm 0.0497$ | 0.0348 | 8.00 | 1.49 | 5.34 |
| Greedy NBV | 8.33 | 0.5490 | $0.5089 \pm 0.1128$ | $0.4605 \pm 0.1529$ | 0.0329 | 11.10 | 8.17 | 3.48 |
| Degeneracy-NBV | 8.50 | 0.5184 | $0.4638 \pm 0.0820$ | $0.4464 \pm 0.0788$ | 0.0392 | 9.59 | 5.68 | 0.74 |
| Vis.-cone | 7.83 | 0.4716 | $0.4334 \pm 0.1376$ | $0.4134 \pm 0.1529$ | 0.0357 | 10.39 | 8.43 | 3.48 |
| FMQ feature | 6.33 | 0.4636 | $0.4138 \pm 0.0547$ | $0.3672 \pm 0.0593$ | 0.0364 | 7.64 | 6.91 | 1.02 |
| Gain-frontier | 8.00 | 0.4128 | $0.3716 \pm 0.1574$ | $0.3714 \pm 0.1506$ | 0.0361 | 13.53 | 17.06 | 3.48 |
| GS-NBV | 4.83 | 0.2848 | $0.2720 \pm 0.0745$ | $0.2032 \pm 0.0553$ | 0.0269 | 1.29 | 0.17 | 4.61 |
| Normal raster | 10.00 | 0.1984 | $0.1960 \pm 0.0999$ | $0.1417 \pm 0.0406$ | 0.0221 | 1.63 | 0.22 | 3.57 |

*Note.* Best effort budget is 10 views. Greedy NBV, Vis.-cone and GS-NBV stop early based on internal geometric target_fraction=0.98. Complete mean $\pm$ SD values for all 18 metrics, including MAE, P95, cycle time and minimum clearances, are given in Supplementary Table S4. MIF-ARM cold-cache planning time is 5.34 s versus 3.48 s for NBV (adaptive search costs more time than greedy scoring).

**Table 5.** Paired coverage differences (MIF − baseline) versus MIF-ARM ($n=30$ pairs).

| Baseline | Eff. cov. diff [95% CI] | Eff. $p_{\mathrm{Holm}}$ | Feat. diff [95% CI] | Feat. $p_{\mathrm{Holm}}$ |
|:---|:---:|:---:|:---:|:---:|
| Greedy NBV | +0.0154 [-0.001, +0.033] | $0.1359$ | +0.0444 [+0.006, +0.087] | $0.1357$ |
| Degeneracy-NBV | +0.0604 [+0.037, +0.084] | $0.0001$ | +0.0585 [+0.030, +0.088] | $0.0032$ |
| Vis.-cone | +0.0909 [+0.056, +0.126] | $0.0004$ | +0.0915 [+0.054, +0.131] | $0.0008$ |
| FMQ feature | +0.1105 [+0.096, +0.125] | $1.3\times10^{-8}$ | +0.1377 [+0.121, +0.153] | $1.0\times10^{-5}$ |
| Gain-frontier | +0.1526 [+0.114, +0.192] | $8.7\times10^{-6}$ | +0.1335 [+0.094, +0.172] | $0.0005$ |
| GS-NBV | +0.2522 [+0.211, +0.296] | $8.7\times10^{-6}$ | +0.3017 [+0.276, +0.328] | $1.3\times10^{-8}$ |
| Normal raster | +0.3282 [+0.277, +0.375] | $1.3\times10^{-8}$ | +0.3631 [+0.344, +0.380] | $1.0\times10^{-5}$ |

*Note.* Positive differences favour MIF-ARM. Holm correction is applied across the 7 baselines within each metric family. Wilcoxon–Holm $p$-values are the pre-declared decision criterion.

**Table 6.** Paired motion and RMSE differences (MIF − baseline) versus MIF-ARM: mean diff (Holm $p$).

| Baseline | Travel diff (p) | Rough. diff (p) | RMSE diff (p) |
|:---|:---:|:---:|:---:|
| Greedy NBV | -3.10 ($p=0.0613$) | -6.68 ($p=7.1\times10^{-5}$) | +0.0019 ($p=0.0176$) |
| Degeneracy-NBV | -1.59 ($p=0.0613$) | -4.19 ($p=4.3\times10^{-5}$) | -0.0043 ($p=0.0014$) |
| Vis.-cone | -2.39 ($p=0.1126$) | -6.95 ($p=4.3\times10^{-5}$) | -0.0009 ($p=0.7418$) |
| FMQ feature | +0.36 ($p=0.2787$) | -5.42 ($p=4.3\times10^{-5}$) | -0.0015 ($p=0.0339$) |
| Gain-frontier | -5.53 ($p=0.0027$) | -15.57 ($p=4.3\times10^{-5}$) | -0.0013 ($p=0.7418$) |
| GS-NBV | +6.71 ($p=1.1\times10^{-5}$) | +1.32 ($p=1.1\times10^{-5}$) | +0.0080 ($p=1.3\times10^{-8}$) |
| Normal raster | +6.37 ($p=1.1\times10^{-5}$) | +1.27 ($p=4.3\times10^{-5}$) | +0.0128 ($p=1.3\times10^{-8}$) |

*Note.* Negative differences mean smaller (better) travel, roughness or RMSE for MIF-ARM. *ns* cases have Holm $p\ge 0.05$.

**Table 7.** Per-workpiece effective/feature coverage and early-stopping view counts (means over 5 draw seeds).

| Workpiece | MIF eff. | NBV eff. | MIF feat. | NBV feat. | NBV views | MIF geom. / $U_{\mathrm{free}}$ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Flange housing | 0.5179 | 0.4642 | 0.4894 | 0.4133 | 9.00 | 78.7\% |
| Structural bracket | 0.5137 | 0.5145 | 0.5458 | 0.5454 | 10.00 | 84.5\% |
| Thin plate | 0.4291 | 0.3375 | 0.4456 | 0.1654 | 1.00 | 79.9\% |
| Demo housing | 0.4618 | 0.4384 | 0.4493 | 0.4317 | 10.00 | 79.5\% |
| Robot link 1 | 0.5846 | 0.6341 | 0.5170 | 0.5733 | 10.00 | 72.4\% |
| Robot link 3 | 0.6382 | 0.6644 | 0.5822 | 0.6338 | 10.00 | 88.3\% |

*Note.* Full eight-method per-workpiece results are given in Supplementary Tables S5–S6. On the thin plate NBV stops after 1.0 view (mean; zero inter-station travel) because its internal geometric target_fraction=0.98 is reached almost immediately, yielding 0.3375 effective coverage (feature 0.1654); MIF-ARM uses 10 views to reach 0.4291 (feature 0.4456).

Safety and physical clearance invariants were verified across all 240 main-benchmark runs (240\times10 = 2400 executed-view slots): total table clearance violations = 0, total infeasible executed views = 0. Across all methods and runs the minimum sampled workpiece-to-link clearance was 45.18 mm (limit 45 mm; MIF-ARM minimum 45.18 mm), and minimum table clearance was 15.00 mm (limit 15 mm; MIF-ARM minimum 16.50 mm). Relative to the free-space reference, MIF-ARM's geometric union coverage averages 80.5% of $U_{\mathrm{free}}$ (workpiece range 72.4%–88.3%). Normalising effective coverage by $U_{\mathrm{free}}$ gives mean ratio 0.7320 for MIF-ARM and 0.7034 for NBV (paired difference +0.0286, exploratory raw $p=0.0897$).

**Unit-of-analysis robustness check ($n=6$ workpieces).** Because the 30 pairs consist of six fixed geometries measured under five stochastic realisations, viewpoints of a given method on the same workpiece are identical across seeds and only dropout/noise realisations change. Aggregating each workpiece to one mean and running paired Wilcoxon tests over the six workpiece means (with Holm correction over 7 baselines) yields **no Holm-significant difference at $\alpha=0.05$** (`workpiece_level_paired_n6` in the released data). For example, effective-coverage Holm $p$ at the workpiece level is 0.6875 against NBV (3/6 workpieces favouring MIF-ARM), 0.2812 against Degeneracy-NBV (5/6 workpieces better), 0.3125 against Vis.-cone (5/6 better) and 0.2188 against Feature-FMQ, Gain-frontier, GS-NBV and Normal raster (all 6/6 better on mean effective coverage). This demonstrates directional consistency across workpieces for the weaker baselines while showing that **seed-level $n=30$ $p$-values overstate independent geometric sample size**. We therefore treat $n=30$ tests as measuring robustness across measurement realisations on a fixed test suite, and identify geometric diversity (more workpieces) rather than more random seeds as the priority for future validation.

### 6.2 Module ablations and counterfactual post-hoc filtering

Table 8 and Fig. 5 report the frozen ablation benchmark from Round 21 ($n=30$ pairs per comparison, Holm family size 8). Removing measurement-quality modulation (`mif_task_only_field`, $q_s\equiv 1$) causes the largest collapse of any module: effective coverage drops from 0.5242 to 0.3171 (mean diff +0.2071, $p_{\mathrm{Holm}}=1.2\times10^{-5}$) and feature coverage drops from 0.5049 to 0.2394 ($p_{\mathrm{Holm}}=1.5\times10^{-8}$). Without metrology gating, the task field drives viewpoints toward task-salient orientations that frequently violate incidence-angle, depth-of-field or field-of-view admissibility. **Measurement quality modulation is therefore the single most critical component of MIF-ARM**, confirming the central hypothesis of this study.

Removing manifold refinement (`mif_no_manifold`, which evaluates the unrefined Stage-1 candidates) reduces effective coverage to 0.4501 ($p_{\mathrm{Holm}}=9.6\times10^{-5}$) and feature coverage to 0.4416 ($p_{\mathrm{Holm}}=0.0002$), while cutting planning time by roughly 62% (2.01 s versus 5.23 s) and slightly reducing mean roughness (1.29 vs. 1.49 rad$^2$, $p_{\mathrm{Holm}}=0.0341$). Choosing only the log-field ascent endpoint (`mif_j_only_inner`) instead of path checkpoints likewise degrades effective coverage (0.5058, $p_{\mathrm{Holm}}=0.0440$) and feature coverage (0.4786, $p_{\mathrm{Holm}}=0.0128$). Together these results support both parts of Cut B: manifold-constrained refinement adds substantial achievable coverage, and outer-aligned path checkpoints outperform pure field maximisation.

Closed-loop belief conditioning and the Gaussian prior act partly redundantly on overall effective coverage but strongly on feature coverage. Removing closed-loop updates (`mif_no_loop`) lowers effective coverage to 0.4949 ($p_{\mathrm{Holm}}=0.0440$) and feature coverage to 0.4188 ($p_{\mathrm{Holm}}=0.0001$); removing $\mathrm{conf}_{\mathrm{gs}}$ (`mif_no_gs`) lowers effective coverage to 0.4920 ($p_{\mathrm{Holm}}=0.0440$) and feature coverage to 0.4649 ($p_{\mathrm{Holm}}=0.0096$). When both are removed simultaneously (`mif_no_loop_no_gs`), effective coverage collapses to 0.3072 with joint travel only 1.92 rad. Minimal travel here is a symptom of stagnation—repeatedly selecting poses with high nominal prior weight rather than exploring new surface—illustrating why low travel must never be interpreted independently of coverage.

**Honest counterfactual with post-hoc filtering.** The two `posthoc_*` variants isolate Cut B and produce the paper's most instructive trade-off. `posthoc_batch` drops an average of 25% of its 10 Cartesian proposals in phase-two IK binding, yielding only 7.50 executed views. Although its mean effective coverage (0.5077) is not significantly different from full MIF-ARM ($p_{\mathrm{Holm}}=0.3388$) and its planning is faster (1.93 s vs. 5.23 s), its executed travel and roughness balloon to 14.43 rad and 17.20 rad$^2$ ($p_{\mathrm{Holm}}=1.3\times10^{-5}$ for both).

`posthoc_fill` is the strongest *pure coverage* planner in the entire study. With deep proposal replacement it attains effective coverage 0.5598, significantly **higher** than MIF-ARM (MIF − fill = -0.0356, $p_{\mathrm{Holm}}=0.0026$), and feature coverage 0.5655 versus 0.5049 (MIF − fill = -0.0607, $p_{\mathrm{Holm}}=1.2\times10^{-5}$, **posthoc_fill beats MIF-ARM on feature coverage in 30 out of 30 paired runs**), together with significantly lower RMSE (0.0320 mm vs. 0.0348 mm, $p_{\mathrm{Holm}}=0.0094$). The price is severe kinematic inefficiency: travel rises to 20.60 rad (2.57$\times$ MIF-ARM) and roughness to 18.73 rad$^2$ (12.59$\times$ MIF-ARM, both $p_{\mathrm{Holm}}=1.3\times10^-5$), while approximate cycle time increases by 56.9% (13.69 s vs. 8.72 s) and planning time rises to 7.34 s. The mechanism is transparent: phase one optimises a 40-view Cartesian itinerary that never considers joint-space distance; after phase two skips rejected waypoints, the robot makes long joint-space jumps directly between surviving Cartesian waypoints. MIF-ARM trades roughly 3.6 percentage points of raw effective coverage (and 6.1 points of feature coverage) for 2.58-times-lower travel and 12.6-times-lower path roughness. For applications where an external positioner or unlimited joint reconfiguration time is available, coverage-maximising Cartesian planning with IK filtering is a valid alternative; for on-line robot-mounted scanning where motion time and joint excitation matter, MIF-ARM occupies a markedly more practical operating point.

![**Figure 5.** Ablation and post-hoc counterfactual results (Round 21, 30 paired runs). (a) Effective and feature coverage across module variants; (b) travel and (c) path roughness comparisons on compact single-line labels; (d) planning-time and coverage trade-offs. Panel labels and notes explicitly mark the 2.6$\times$ travel and 12.6$\times$ roughness penalties of `posthoc_fill`.](figures/fig5_ablation_posthoc.png){ width=100% }

**Table 8.** Ablation and counterfactual benchmark (mean values, Holm $p$ versus Full MIF-ARM in parentheses).

| Variant | Views | Eff. cov. ($p$) | Feat. cov. ($p$) | RMSE (mm) | Travel (rad) | Rough. | Plan (s) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Full MIF-ARM (proposed) | 10.00 | 0.5242 (1 (ref)) | 0.5049 (1 (ref)) | 0.0348 | 8.00 | 1.49 | 5.23 |
| Task-only field ($q_s\equiv 1$) | 10.00 | 0.3171 ($1.2\times10^{-5}$) | 0.2394 ($1.5\times10^{-8}$) | 0.0370 | 5.98 | 1.23 | 4.01 |
| No manifold inner refinement | 10.00 | 0.4501 ($9.6\times10^{-5}$) | 0.4416 ($0.0002$) | 0.0317 | 7.67 | 1.29 | 2.01 |
| Inner `j_only` endpoint (no path cp.) | 10.00 | 0.5058 ($0.0440$) | 0.4786 ($0.0128$) | 0.0357 | 8.37 | 1.87 | 5.07 |
| No closed-loop belief update | 10.00 | 0.4949 ($0.0440$) | 0.4188 ($0.0001$) | 0.0310 | 6.95 | 1.37 | 5.51 |
| No Gaussian prior $\mathrm{conf}_{\mathrm{gs}}$ | 10.00 | 0.4920 ($0.0440$) | 0.4649 ($0.0096$) | 0.0352 | 7.20 | 1.33 | 5.39 |
| No loop + no Gaussian prior | 10.00 | 0.3072 ($1.5\times10^{-8}$) | 0.2277 ($1.2\times10^{-5}$) | 0.0232 | 1.92 | 0.22 | 5.15 |
| Post-hoc `batch` (10 Cartesian) | 7.50 | 0.5077 ($0.3388$) | 0.4797 ($0.9569$) | 0.0345 | 14.43 | 17.20 | 1.93 |
| Post-hoc `fill` (40 Cartesian) | 10.00 | 0.5598 ($0.0026$) | 0.5655 ($1.2\times10^{-5}$) | 0.0320 | 20.60 | 18.73 | 7.34 |

*Note.* Family size for Holm correction is 8 (all non-reference rows). Note that `mif_no_loop` exhibits a numerically lower RMSE (0.0310 mm) that is not statistically significant after Holm correction ($p_{\mathrm{Holm}}=0.0770$), and `mif_no_manifold` has a slightly lower roughness at the cost of a large significant coverage drop.

### 6.3 Albedo model mismatch and the value of observed feedback

Fig. 6 illustrates the albedo-mismatch setup and closed-loop behaviour. In the nominal benchmark the true reflectance is uniform ($\rho_l=0.85$), so planner predictions under $\rho_{\mathrm{prior}}=0.85$ are exact. Industrial surfaces, however, exhibit dark coatings, oxide films, shadows and reflectivity variation. We construct a spatially varying true reflectance field on each mesh with nominal range $[0.20, 0.98]$ containing local dark patches, unknown to the planner (after clamping to $[0.02,1]$, realised per-part area coverage sees values from 0.353 to 0.979 reflectance units, with 91% or more of area below 0.85). The planner continues to predict nominal survival using $\rho_{\mathrm{prior}}=0.85$, whereas physical survival and error models use true $\rho_{l,j}$.

Under this mismatch the default model-based feedback suffers a small but highly systematic and statistically significant degradation: effective coverage falls by 0.0151 (0.5242 to 0.5091, paired Wilcoxon $p=1.7\times10^{-6})$ and feature coverage falls by 0.0160 ($p=0.0001)$. The nominal prior predicts higher point survival on dark patches than actually occurs; the field relevance $C_{\mathrm{cov}}$ consequently treats those patches as better covered than they are and under-samples them. By contrast, `fb_obs` (observed survival feedback) is statistically **insensitive** to the albedo shift: its effective coverage changes by +0.0033 ($p=0.7343$, not significant) and its feature coverage changes by -0.0004 ($p=0.8210)$. The hybrid feedback `fb_hybrid` is likewise insensitive ($p=0.9426$ and $p=0.9590$). `fb_obs` achieves the highest mean effective coverage under mismatch (0.5180), numerically above `mif_default` (0.5091), although the paired difference is not significant after Holm correction (mean diff `fb_obs` − `mif_default` = +0.0088, bootstrap 95% CI [+0.0016, +0.0166], raw $p=0.1301$).

Two nuanced observations prevent over-interpreting this result. First, rank tests at $n=30$ are sensitive to consistent small shifts: NBV's effective coverage also drops by a tiny amount (-0.0056) that is statistically significant in rank ($p=1.7\times10^{-6})$, yet its absolute spatial effective coverage (0.5033) remains slightly below MIF-ARM's (0.5091) and far below `fb_obs` (0.5180). Second, under *uniform* albedo `fb_obs` is slightly less accurate in belief calibration than model feedback: `fb_obs` effective coverage is 0.5147 versus 0.5242 for `mif_default` (paired raw $p=0.1414)$ and feature coverage 0.4892 versus 0.5049 (paired raw $p=0.0066)$). Binary survival feedback has variance and is scaled by gain $g_{\mathrm{obs}}=0.85$, making observed belief noisier than nominal model probability on well-behaved surfaces. Because `feedback_source` was frozen to `model` before the final benchmark, we do not retroactively switch the main benchmark to `fb_obs`. Instead we recommend `observed` (or `hybrid` as a compromise) for deployment on parts with unknown or strongly heterogeneous coatings, and keep `model` as the default for nominal surfaces.

![**Figure 6.** Cut C albedo-mismatch and closed-loop feedback study (six parts × five seeds). (a) Flange housing with true spatially varying reflectance and dark patches unknown to the planner; (b) uniform versus spatial effective coverage by feedback strategy; (c) and (d) cumulative coverage prefixes over executed view budgets $k=1..10$. Prefix means are computed by carrying each sequence's final value forward after early stopping so that truncated baseline sequences do not artificially inflate later budget steps.](figures/fig6_albedo_closed_loop.png){ width=100% }

**Table 9.** Uniform versus spatial reflectance (30 paired runs per regime): mean values and paired uniform$\to$spatial shift (raw Wilcoxon $p$).

| Method / feedback | Eff. (unif.) | Eff. (spat.) | Eff. $\Delta$ (raw p) | Feat. (unif.) | Feat. (spat.) | Feat. $\Delta$ (raw p) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| MIF-ARM | 0.5242 | 0.5091 | -0.0151 ($p=1.7\times10^{-6}$) | 0.5049 | 0.4889 | -0.0160 ($p=0.0001$) |
| fb_obs | 0.5147 | 0.5180 | +0.0033 ($p=0.7343$) | 0.4892 | 0.4888 | -0.0004 ($p=0.8210$) |
| fb_hybrid | 0.5010 | 0.5014 | +0.0004 ($p=0.9426$) | 0.4829 | 0.4861 | +0.0032 ($p=0.9590$) |
| mif_no_loop | 0.4949 | 0.5046 | +0.0096 ($p=0.0038$) | 0.4188 | 0.4277 | +0.0089 ($p=0.0038$) |
| mif_no_gs | 0.4920 | 0.4848 | -0.0071 ($p=1.7\times10^{-6}$) | 0.4649 | 0.4585 | -0.0063 ($p=1.7\times10^{-6}$) |
| mif_no_loop_no_gs | 0.3072 | 0.3058 | -0.0014 ($p=0.0001$) | 0.2277 | 0.2267 | -0.0010 ($p=0.0006$) |
| Greedy NBV | 0.5089 | 0.5033 | -0.0056 ($p=1.7\times10^{-6}$) | 0.4605 | 0.4554 | -0.0051 ($p=1.7\times10^{-6}$) |
| Vis.-cone | 0.4334 | 0.4279 | -0.0054 ($p=1.9\times10^{-9}$) | 0.4134 | 0.4083 | -0.0051 ($p=2.9\times10^{-6}$) |

*Note.* Shifts are paired over the same 30 `(part, seed)` keys between the uniform run (R20/R21) and spatial-reflectance run (`supp_spatial5.json`). `p`-values in this table are unadjusted raw Wilcoxon values for uniform-to-spatial shifts within each method; cross-method comparisons in the text use Holm-adjusted values as stated.

### 6.4 Cross-arm generalisation on AUBO i7 and i5

Fig. 7(a,b) summarises cross-arm coverage while Fig. 7(c,d) previews the budget dependence. To test whether frozen planner parameters transfer to smaller robots with different reach envelopes, we evaluated AUBO i7 (`table_z` = 40 mm, workpiece centre `x` = 460 mm) and AUBO i5 (`table_z` = 40 mm) with parameters frozen from i10. Because i7 and i5 suites cover the four development parts (`flange`, `bracket`, `plate`, `demo_part`), cross-arm comparisons in Table 10 use `common4`—the mean over those four shared parts, with i10's `common4` taken from Round 20 on the same four parts ($n=20$ method runs per method for i10; $n=8$ method runs for i7 and i5). Each i7/i5 part has only two draw seeds, so paired tests between i7/i5 MIF-ARM and NBV have **$n=8$ pairs** with correspondingly low statistical power.

**Table 10.** Cross-arm comparison on the four shared development parts (`common4_overall`).

| Arm / layout | Method | Views | Eff. cov. | Feat. cov. | Travel (rad) | Rough. (rad$^2$) |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| i10 (common4) | MIF-ARM | 10.00 | 0.4806 | 0.4825 | 8.24 | 1.46 |
|  | Greedy NBV | 7.50 | 0.4387 | 0.3890 | 8.78 | 5.10 |
| i7 (common4) | MIF-ARM | 10.00 | 0.4079 | 0.3831 | 10.77 | 3.70 |
|  | Greedy NBV | 6.00 | 0.2817 | 0.2675 | 10.90 | 11.50 |
| i5, x=330 (common4) | MIF-ARM | 10.00 | 0.3943 | 0.3896 | 7.39 | 2.39 |
|  | Greedy NBV | 7.50 | 0.4136 | 0.3531 | 10.00 | 9.00 |

*Note.* Values are arithmetic means over the four development parts (equal part weighting). Full per-part RMSE values for i7/i5 are omitted here because several baselines execute zero views on `plate` for i7, making their per-view RMSE undefined (Section 6.4 text).

On **i10** (`common4` means), MIF-ARM achieves effective coverage 0.4806 versus NBV 0.4387 and feature coverage 0.4825 versus 0.3890, with far lower roughness (1.46 vs. 5.10 rad$^2$). On **i7**, MIF-ARM's mean effective coverage advantage over NBV grows substantially (0.4079 vs. 0.2817, a relative gain of 44.8%), and feature coverage rises from 0.2675 to 0.3831. However, the paired Wilcoxon test over $n=8$ pairs is **not significant** after Holm correction for effective coverage (mean diff +0.1262, $p_{\mathrm{Holm}}=0.1484$, 6/8 pairs better; bootstrap 95% CI [+0.0028, +0.2885]—another illustration of bootstrap CI and rank-test divergence at tiny sample sizes) and feature coverage ($p_{\mathrm{Holm}}=0.1328$), nor roughness ($p_{\mathrm{Holm}}=0.1562$ despite 3.70 vs. 11.50 rad$^2$). We report these large numerical gains as promising evidence requiring more workpieces and draw seeds to confirm statistically, not as established proof.

A particularly informative event occurs on `plate` for i7: **MIF-ARM places 10 feasible views in both draw seeds** (effective coverage 0.4706 and 0.4702), whereas **Greedy NBV, Vis.-cone, GS-NBV, Normal raster and Gain-frontier all execute zero views** (effective coverage 0.0, RMSE undefined), and Feature-FMQ and Degeneracy-NBV each place only a single view. On this small $65.5 \times 65.5 \times 3$ mm part at `x` = 460 mm on the i7 reach envelope, the baselines' initial candidate pools and their five fixed IK presets rarely yield reachable poses after sequential filtering, whereas MIF-ARM's free-space field proposals plus joint-space manifold refinement around warm-started IK solutions recover feasible, well-oriented views. Eliminating zero-view failures on constrained reach envelopes is a practical advantage of coupling refinement directly to joint space.

On **i5** with corrected workpiece placement `x` = 330 mm (Round 19), NBV obtains slightly higher mean effective coverage (0.4136 vs. 0.3943; paired diff -0.0193, $p_{\mathrm{Holm}}=1.0000$, not significant), while MIF-ARM achieves higher feature coverage (0.3896 vs. 0.3531), shorter travel (7.39 vs. 10.00 rad) and much lower roughness (2.39 vs. 9.00 rad$^2$; paired raw $p=0.0312$, Holm $p=0.0938$). The original i5 cell placement `x` = 430 mm used in Round 17 placed far-side 490 mm standoff views near or beyond the i5 arm-plus-tool reach envelope, collapsing MIF-ARM travel to about 2.7 rad on large parts. Discovering and correcting that cell-layout reach problem (Round 19) is part of the 20-round evidence trail (Section 6.7) and is shared identically by all methods.

![**Figure 7.** Cross-arm and view-budget generalisation with frozen parameters. (a, b) Effective and feature coverage across AUBO i10 (6-part and common4 scopes), i7 and i5 on their shared four development parts; (c, d) coverage and path roughness as a function of view budget $K\in\{4,6,8,10\}$.](figures/fig7_cross_arm_budget.png){ width=100% }

### 6.5 View-budget sensitivity

We vary the maximum view budget $K\in\{4,6,8,10\}$ for MIF-ARM, Greedy NBV and Vis.-cone on the development suite (K=4, 6 and 8 are planned with `max_views=K` directly in the budget supplement rather than truncated from the 10-view plan; K=10 comes from Round 20). Table 11 shows that MIF-ARM's feature coverage exceeds NBV's at **every** budget level (0.312 vs. 0.269 at K=4, 0.412 vs. 0.352 at K=6, 0.464 vs. 0.426 at K=8, and 0.505 vs. 0.460 at K=10). Overall effective coverage favours MIF-ARM at K=4 (0.3615 vs. 0.3505) and K=6 (0.4437 vs. 0.4348), is slightly lower at K=8 (0.4803 vs. 0.4942, partly because NBV's early-stopped budget concentrates on high-yield patches), and is higher at K=10. MIF-ARM's path roughness remains substantially lower than NBV's at all four budgets (for example 2.11 vs. 10.34 rad$^2$ at K=6).

**Table 11.** View-budget sweep means (six parts, five draw seeds for K=10; development suite for K=4, 6, 8).

| Budget $K$ | MIF eff. | NBV eff. | Vis.-cone eff. | MIF feat. | NBV feat. | MIF rough. | NBV rough. |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 4 | 0.3615 | 0.3505 | 0.2550 | 0.3122 | 0.2688 | 2.12 | 7.48 |
| 6 | 0.4437 | 0.4348 | 0.3006 | 0.4119 | 0.3516 | 2.11 | 10.34 |
| 8 | 0.4803 | 0.4942 | 0.3831 | 0.4643 | 0.4256 | 1.67 | 8.97 |
| 10 | 0.5242 | 0.5089 | 0.4334 | 0.5049 | 0.4605 | 1.49 | 8.17 |

### 6.6 Parameter and threshold sensitivity

Rounds 14, 15 and 8 swept selected hyperparameters on the four development workpieces with a single draw seed (four runs per variant). Because these runs share only $n=4$ geometries and one stochastic seed, we treat them strictly as exploratory landscape checks and attach **no significance claims**. Three conclusions emerge (Table 12). First, the default Gaussian prior bandwidth $b_w=45$ mm (0.4803 effective coverage) outperforms both narrower ($b_w=25$ mm, 0.4464) and wider ($b_w=65$ mm, 0.4340) kernels: too small a kernel only suppresses points immediately adjacent to existing measurements, while too wide a kernel suppresses still-uncovered neighbouring patches. Second, deviating from the physical incidence threshold $45^\circ$ in the field hurts: setting the field threshold to $38^\circ$ or $52^\circ$ reduces effective coverage to 0.4401 and 0.4688, and steepening or flattening $k_{\mathrm{inc}}$ to 8 or 30 yields 0.4777 (feature 0.4992) and 0.4104, compared with 0.4803 for the frozen defaults (note that Round 15 did not re-run the default variant in-process, so the reference value is taken from Round 14 under the identical frozen configuration).

Third, precision weighting $p_w$ (`prec_weight`) is a genuine coverage–accuracy knob. At $p_w=0.45$ (`r08_base`) effective coverage is 0.4763 and RMSE is 0.0351 mm. Raising $p_w$ to 0.6 slightly increases effective coverage (0.4788) while lowering RMSE to 0.0341 mm, whereas pure precision weighting ($p_w=1.0$) lowers RMSE further to 0.0320 mm (8.9% relative to `r08_base`) at the cost of dropping effective coverage to 0.4392 and feature coverage to 0.4370. An intermediate weight of $p_w=0.45$ sits near the knee of this trade-off.

**Table 12.** Exploratory parameter sweeps (four development workpieces, single draw seed; $n=4$ per row).

| Round and variant setting | Eff. cov. | Feat. cov. | RMSE (mm) |
|:---|:---:|:---:|:---:|
| R14: Ref. ($b_w=45$, $\gamma_{\mathrm{gs}}=1$, $\gamma_c=1$) | 0.4803 | 0.4826 | 0.0342 |
| R14: GS bandwidth $b_w=25$ mm | 0.4464 | 0.4542 | 0.0366 |
| R14: GS bandwidth $b_w=65$ mm | 0.4340 | 0.4286 | 0.0357 |
| R14: GS exponent $\gamma_{\mathrm{gs}}=0.5$ | 0.4487 | 0.4510 | 0.0366 |
| R14: GS exponent $\gamma_{\mathrm{gs}}=2.0$ | 0.4539 | 0.4570 | 0.0350 |
| R14: Coverage exponent $\gamma_c=1.4$ | 0.4778 | 0.4906 | 0.0355 |
| R15: $k_{\mathrm{inc}}=8$ | 0.4777 | 0.4992 | 0.0373 |
| R15: $k_{\mathrm{inc}}=30$ | 0.4104 | 0.4050 | 0.0340 |
| R15: Field incidence $38^\circ$ | 0.4401 | 0.4458 | 0.0352 |
| R15: Field incidence $52^\circ$ | 0.4688 | 0.4788 | 0.0370 |
| R15: $k_{\mathrm{dof}}=0.02$ mm$^{-1}$ | 0.3886 | 0.3848 | 0.0366 |
| R15: $k_{\mathrm{dof}}=0.12$ mm$^{-1}$ | 0.4447 | 0.4574 | 0.0388 |
| R08: `prec_weight`=0.3 | 0.4717 | 0.4734 | 0.0342 |
| R08: `prec_weight`=0.45 (`r08_base` default) | 0.4763 | 0.4816 | 0.0351 |
| R08: `prec_weight`=0.6 | 0.4788 | 0.4810 | 0.0341 |
| R08: `prec_weight`=1.0 | 0.4392 | 0.4370 | 0.0320 |

*Note.* Round 15 lacks an in-process default rerun; compare its rows with the R14 reference row (same frozen defaults). Round 8 rows are planned on the pre-R16 four-part configuration and are comparable within Round 8.

### 6.7 Twenty-round iterative evolution and failure-driven corrections

The method was developed through 20 formal iterations (R02–R21) preceded by two exploratory reconnaissance runs (R00–R01). Fig. 8 and Table 13 summarise this trajectory. We report R00–R01 explicitly because auditing them revealed two serious experimental confounds before formal iteration began: (1) disabling table collision allowed cameras below $z=z_{\mathrm{table}}$ to image downward-facing bottom surfaces from underneath the table, artificially inflating MIF-ARM's apparent four-part effective coverage to 0.5628; and (2) baseline internal surface probes were derived by voxelising raw STL vertices rather than uniformly sampling surface area, biasing baselines on large flat facets with sparse CAD triangulation. Fixing both in R02 reset MIF-ARM's honest four-part baseline to 0.4608 and simultaneously *improved* baseline credibility. R01 had already fixed a subtler fairness bug in which baseline reachability checked orientation towards the global part centroid rather than each candidate's own target point.

The subsequent formal rounds document non-monotonic, failure-driven progress rather than a smoothly tuned success story. Round 03's dual-channel quota candidate pool was a clear regression (0.3417 versus 0.4608 for the legacy pool evaluated in the same process) and was reverted in R04. Round 05 exposed an outer-objective scale mismatch ($g_{\mathrm{eff}}$ per view of order 0.05–0.15 versus `info_norm` spanning $[0,1]$), motivating Round 06's path-checkpoint inner mode with frozen pre-refinement normalisation bounds. Round 07's attempt to cut computation by reducing inner iterations from 25 to 16 and checkpoints from 6 to 5 temporarily degraded default effective coverage to 0.4263 until $\lambda_{\mathrm{move}}=0.20$ recovered 0.4763. Round 10 highlighted suite-load timing noise; Round 11 isolated timing with cold caches; Round 12's pure vectorisation slightly shifted floating-point results from 0.4766 to 0.4804 (0.0038 absolute change, attributable to non-associative floating-point summation in batched PCA and hand-written cross products, not a behavioural redesign). Round 17's cross-arm layout failure led directly to the reach-envelope correction in R19. Finally, R21 independently reproduced R20's `mif_default` with zero difference on all non-timing metrics and produced the frozen ablation numbers used above.

![**Figure 8.** Iterative development trajectory. (a) Effective coverage evolution across the 20 formal iterations (R02–R21), colour-coded by experiment context (nominal i10 connected; spatial-albedo, cross-arm and non-nominal runs shown with distinct markers; dashed bridges skip non-comparable rounds); (b) motion roughness on nominal i10 reference runs; (c) cold-cache planning time on nominal i10 reference runs (axis range [0, 26] s keeps all points inside the panel).](figures/fig8_iterations.png){ width=100% }

**Table 13.** Summary of pre-study reconnaissance (R00–R01*) and 20 formal iterations (R02–R21).

| Round | Focus (representative config.) | Eff. cov. | Feat. cov. | Key finding or decision |
|:---|:---|:---:|:---:|:---|
| R00* | Initial exploratory run (pre-audit) | 0.5628 | 0.5628 | Table collision not enforced: eff. inflated by sub-table underside views (confound). |
| R01* | Fix baseline reachability aim point | 0.5628 | 0.5628 | Gate now aims at candidate's own target point (not global centroid); sub-table issue remained. |
| R02 | Table + area-probe fairness reset, 7 baselines (default) | 0.4608 | 0.4608 | Table constraints and area-weighted baseline probes removed pre-study confounds; 4-part eff. = 0.4608. |
| R03 | Strict 25% feature mask + dual-channel quota pool (default) | 0.3417 | 0.3038 | Dual-channel quota pool collapsed eff. to 0.3417 (legacy pool in same run still 0.4608); revert. |
| R04 | Restore legacy pool; add uncovered ring options (default) | 0.4608 | 0.4492 | Recovering legacy broad pool restored 0.4608 without quota bottlenecks. |
| R05 | Outer scale-mismatch sweep ($w_{\mathrm{info}}, \lambda_{\mathrm{move}}$) (default) | 0.4608 | 0.4492 | Diagnosed scale gap: single-view gain_eff $\approx$ 0.05–0.15 vs. info_norm $\in[0,1]$; motivated R06. |
| R06 | Path-mode inner checkpoints; $w_{\mathrm{cov}}$ sweep (`path_wcov3`) | 0.4679 | 0.4746 | `path_wcov3` reached 0.4679; `path_wcov3_move015` reached 0.4864; path checkpoints beat j_only. |
| R07 | Adopt path + $w_{\mathrm{cov}}=3$; cut iters; $\lambda_{\mathrm{move}}$ sweep (default) | 0.4263 | 0.4140 | Cutting inner budget to 16 iters / 5 checkpoints dropped default to 0.4263; $\lambda_{\mathrm{move}}=0.20$ (`move020`) gave 0.4763. |
| R08 | GUM fusion for all methods; `prec_weight` sweep (`r08_base`) | 0.4763 | 0.4816 | `r08_base` ($\lambda_{\mathrm{move}}=0.20$) gave 0.4763; shared GUM fusion removed fusion-model confounding. |
| R09 | Full module ablation matrix (default) | 0.4765 | 0.4784 | Established task-only field and manifold ablation directions; default eff. 0.4766. |
| R10 | Counterfactual post-hoc batch and fill introduced (default) | 0.4765 | 0.4784 | Post-hoc fill found higher-coverage sequences at high travel; planning-time load variance noted. |
| R11 | Cold-cache timing isolation; feedback-source ablation (default) | 0.4765 | 0.4784 | Clearing IK/feasibility caches per run removed cross-method memoisation bias; default 0.4766. |
| R12 | Pure vectorisation and code efficiency pass (default) | 0.4803 | 0.4826 | Manual cross products, batched PCA `eigh`, field-gradient dedup; eff. shifted slightly 0.4766 $\to$ 0.4804 from FP non-associativity. |
| R13 | Spatial albedo mismatch benchmark ($\rho\in[0.2,0.98]$) (default) | 0.4595 | 0.4574 | First mismatch diagnosis: default 0.4595 on 4 dev parts; observed feedback more stable. |
| R14 | GS prior bandwidth and exponent sweep (default) | 0.4803 | 0.4826 | $b_w=45$ mm confirmed optimal; reference eff. 0.4803 (4 dev parts, 1 seed). |
| R15 | Field steepness and threshold mismatch sweep (`k_inc_08`) | 0.4777 | 0.4992 | Default not rerun in-process; best sweep `k_inc_08` gave 0.4777 (ref. 0.4803 from R14). |
| R16 | Expand to 6 parts (add robot links 1 and 3) (default) | 0.5236 | 0.5043 | Frozen parameters generalise to new geometries: eff. 0.5236, feat. 0.5043 (2 draw seeds). |
| R17 | First cross-arm test on AUBO i5 (`x`=430 mm) (default) | 0.3762 | 0.3517 | Far-side 490 mm standoff exceeded i5 reach envelope on large parts; travel collapsed to $\approx 2.7$ rad. |
| R18 | Cross-arm test on AUBO i7 (`x`=460 mm) (default) | 0.4079 | 0.3831 | MIF eff. 0.4079 vs. NBV 0.2817 (n=8 pairs, not significant); MIF avoids zero-view failure on plate. |
| R19 | Corrected i5 cell placement (`x`=330 mm) (default) | 0.3943 | 0.3896 | Reach-envelope layout fix shared by all methods; MIF eff. 0.3943, feat. 0.3896 > NBV 0.3531. |
| R20 | Frozen main benchmark: 6 parts $\times$ 5 seeds (default) | 0.5242 | 0.5049 | Final frozen evaluation vs. 7 cold-timed baselines; eff. 0.5242, rough. 1.49 rad$^2$. |
| R21 | Frozen ablation benchmark + determinism check (default) | 0.5242 | 0.5049 | Default reproduced R20 with max abs. diff. 0.0 on all non-timing metrics; ablations isolated. |

*Note.* Rows R00–R01* are exploratory pre-study runs on four development parts with unenforced table collision (marked with asterisks, never mixed into formal statistics). R02–R15 use the four development parts; R16 and R20–R21 use six parts; R17–R19 use four parts on i5/i7. Where a sweep round has no `mif_default` row (R06, R08, R15) the named representative variant from that round's JSON is tabulated and explicitly labelled in column 2. Complete per-round parameters and multi-variant tables are in `data/table_iterations.csv` and `data/iterations_log.md`.

### 6.8 Limitations and threats to validity

The evidence above supports the internal validity of our simulation findings within the stated model, but several boundaries must be respected before interpreting or deploying MIF-ARM:

- **L1 — Simulation-only validation.** No physical fringe-projection sensor, robot controller or optical track was used. All coverage, dropout and dimensional error metrics derive from a parametric forward model on CAD meshes. Real fringe contrast, phase unwrapping failures, inter-reflections, ambient light, motion blur and calibration residuals can alter both optimal viewpoints and achievable accuracy. Submission to an experimental metrology journal requires physical hardware validation (Section 6.8 outlook).
- **L2 — Uncalibrated parametric survival and error weights.** The logistic survival weights $[2.0,-1.2,-2.4,1.6]$, $\sigma_0=0.03$ mm and $b_0=0.04$ mm are plausible declared values, not empirical fits to a specific commercial sensor. Quantitative margins (e.g. exact RMSE values of 0.03 mm) should not be read as predictions of field performance on a specific instrument.
- **L3 — Sampled centre-line clearance, not full solid or swept-volume collision checking.** `feasibility_detail` checks discrete sample points along shoulder-to-wrist link centre lines and the tool segment against workpiece distance ($\ge 45$ mm) and table height ($\ge 15$ mm), plus joint limits and $\sigma_{\min}(\mathbf{J}_p)\ge 50$ mm/rad. It does **not** perform full mesh-to-mesh self-collision checking between non-adjacent robot links, nor continuous swept-volume collision detection along joint-space transitions between stations. Strict swept CCD and whole-arm body collision envelopes remain open engineering work; joint-space interpolation between planned views must therefore be verified by a full robot simulator before execution on real hardware.
- **L4 — 5-DoF IK releases optical-axis roll.** Releasing rotation about the viewing axis is legitimate for the axis alignment task, but a real binocular fringe-projection head is not rotationally symmetric about its optical axis: camera–projector baseline orientation relative to surface edges changes with roll and can affect occlusion and fringe phase quality. Our metrology model scores each probe from a single effective camera pose without modelling stereo baseline orientation explicitly.
- **L5 — Adapted baselines and counterfactual confounding.** All seven baselines were reimplemented or adapted to our surface-point and IK-binding framework rather than run from authors' original codebases; `gs_nbv` and `gain_frontier` are adaptations of literature ideas, not full 3DGS training or U-Net indoor-exploration systems. Baseline candidate pools and internal geometric stopping rules differ from ours by design. Similarly, `posthoc_*` differs from MIF-ARM in pool composition, precision weighting and inner refinement in addition to post-hoc filtering, so the `posthoc_fill` comparison is a comparison of complete planning strategies, not a controlled single-variable intervention.
- **L6 — Effective sample size and statistical power.** The 30 paired runs in the main and ablation benchmarks share only six fixed geometries; as shown by the $n=6$ workpiece-aggregated tests, Holm-adjusted significance does not transfer across independent workpieces without testing more parts. Cross-arm i7 and i5 comparisons have only $n=8$ pairs and i5/i7 RMSE comparisons are further complicated by zero-view baseline runs (undefined RMSE); parameter sweeps use $n=4$ with one draw seed.
- **L7 — Gaussian confidence prior is geometric, not photometric 3DGS.** $\mathrm{conf}_{\mathrm{gs}}$ encodes spatial density of surviving points with flattened Gaussian kernels of fixed bandwidth and opacity stored only as scene metadata. It does not model appearance, textureless versus textured patches, view-dependent BRDF effects or rendering uncertainty from a trained radiance field.
- **L8 — Travel metrics start after the first view.** Joint travel, roughness and approximate cycle time are computed on executed inter-station transitions $\mathbf{q}_1\to\dots\to\mathbf{q}_n$ and exclude the common home-to-$\mathbf{q}_1$ transit and return-to-home motion. Including a common initial transit would reduce relative differences between methods with different first view locations.
- **L9 — Simplified robot limit model and standoff bounds.** Joint limits in the benchmark chain are $\pm\pi$ rad and candidate positions are clamped to a workpiece-centred bounding box; sensor orientation is limited by ray/clearance gates rather than explicit cable, flange-tool housing geometry or joint torque constraints.

## 7. Conclusion

We presented MIF-ARM, a viewpoint planner for robot-arm structured-light 3D measurement that couples a measurement-aware differentiable information field with the kinematic manifold of a six-axis industrial robot and closes the loop with explicit measurement feedback. Embedding smooth incidence-angle, depth-of-field, field-of-view and reflectance response factors into InfoField3D's Gaussian-unit field proved decisive: replacing this measurement response by pure task relevance collapsed effective coverage from 0.524 to 0.317. Optimising along feasible joint space log-field ascent paths with outer-aligned checkpoints, rather than accepting unrefined Stage-1 candidates or pure inner endpoints, further improved coverage significantly.

Across six industrial workpieces, MIF-ARM matched Greedy NBV's effective coverage (0.524 vs. 0.509, Holm-corrected Wilcoxon not significant) while reducing joint path roughness by 81.8% (p_Holm $<10^{-4}$) and achieving zero clearance-threshold violations in 240 runs. Its advantages over the remaining six adapted baselines were clear on effective and feature coverage, whereas trade-offs remained in dimensional RMSE and against coverage-maximising post-hoc sequences (`posthoc_fill` reached higher coverage and feature coverage in 30/30 pairs, but at 2.58-times joint travel and 12.6-times roughness). Under unknown spatially varying reflectance with dark patches, observed-survival feedback (`fb_obs`) eliminated the statistically significant coverage loss experienced by nominal-model feedback. The 20-round iteration log (R02–R21) and pre-study audit (R00–R01) document how fairness corrections, failure analysis and layout fixes shaped the final method. Immediate next steps are physical AUBO-plus-structured-light experiments with independently calibrated dropout/noise models, full-body swept collision verification including roll-aware stereo geometry, and broader workpiece diversity to raise statistical power beyond six part geometries.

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

**[1]** S. S. Gorthi, P. Rastogi, Fringe projection techniques: Whither we are?, Optics and Lasers in Engineering 48 (2) (2010) 133--140.

**[2]** W. R. Scott, G. Roth, J.-F. Rivest, View planning for automated three-dimensional object reconstruction and inspection, ACM Computing Surveys 35 (1) (2003) 64--96.

**[3]** H. Lyu, Y. Luo, InfoField3D: Differentiable information field for embodied task-oriented view planning, arXiv:2611.29230 (2026).

**[4]** Joint Committee for Guides in Metrology (JCGM), Evaluation of measurement data — Guide to the expression of uncertainty in measurement (GUM), JCGM 100:2008, BIPM, 2008.

**[5]** P. Zhang, Y. Ma, W. He, Z. Zhong, K. Zhong, Z. Li, Feature-oriented automatic viewpoint planning for structured-light 3D measurement, Optics & Laser Technology 203 (2026) 116282. https://doi.org/10.1016/j.optlastec.2026.116282

**[6]** J. Yang, S. Gai, F. Da, Visibility-constrained model-based point cloud registration with degeneracy-aware view planning for robotic manipulation, IEEE Transactions on Visualization and Computer Graphics 32 (12) (2026) 10642--10656.

**[7]** R. Bajcsy, Active perception, Proceedings of the IEEE 76 (8) (1988) 966--1005.

**[8]** B. Kerbl, G. Kopanas, T. Leimkuhler, G. Drettakis, 3D Gaussian splatting for real-time radiance field rendering, ACM Transactions on Graphics 42 (4) (2023) 139.

**[9]** Y. Li, Z. Kuang, T. Li, G. Zhou, S. Zhang, Z. Yan, ActiveSplat: High-fidelity scene reconstruction through active Gaussian splatting, arXiv:2410.21955 (2024).

**[10]** M. M. Q. Li, P.-Y. Lajoie, G. Beltrame, Frequency-based view selection in Gaussian splatting reconstruction, arXiv:2409.16470 (2024).

**[11]** S. Jeong, E. Lee, J. Kim, A. Kim, Informative object-centric next best view for object-aware 3D Gaussian splatting in cluttered scenes, arXiv:2602.08266 (2026).

**[12]** L. Jin, X. Chen, J. Rückin, M. Popović, NeU-NBV: Next best view planning using uncertainty estimation in image-based neural rendering, in: Proc. 2023 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2023, pp. 11305–11312. doi:10.1109/IROS55552.2023.10342226.

**[13]** N. Sarawgi, O. M. Manyar, S. K. Gupta, Incorporating world models in decision making for next best view selection in active sensing, arXiv:2611.13229 (2026).

**[14]** S. Dosi, I. Kadosh, Y. Xiang, IntelX: Autonomous indoor exploration via local coverage gain prediction and structure-aware planning, arXiv:2612.40651 (2026).

**[15]** Q.-Y. Zhou, J. Park, V. Koltun, Open3D: A modern library for 3D data processing, arXiv:1801.09847 (2018).

**[16]** F. Wilcoxon, Individual comparisons by ranking methods, Biometrics Bulletin 1 (6) (1945) 80--83.

**[17]** S. Holm, A simple sequentially rejective multiple test procedure, Scandinavian Journal of Statistics 6 (2) (1979) 65--70.

**[18]** B. Efron, R. J. Tibshirani, An Introduction to the Bootstrap, Chapman & Hall, 1993.
