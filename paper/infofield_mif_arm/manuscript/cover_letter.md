Dear Editor-in-Chief and Associate Editors of *Optics & Laser Technology*,

We are pleased to submit our manuscript entitled "Measurement-aware information fields on the robot kinematic manifold: closed-loop viewpoint planning for structured-light 3D measurement" for consideration as a research article in *Optics & Laser Technology*.

Three-dimensional structured-light scanning is central to non-contact optical inspection, yet viewpoint planning for robot-mounted scanners is still commonly evaluated either by geometric visibility alone or by stopping rules inherited from point-cloud registration. Following our review of the literature, including your journal's recent feature-oriented viewpoint planning work (Zhang et al., *Opt. Laser Technol.* 203 (2026) 116282), and the differentiable information field paradigm of InfoField3D, this manuscript makes three concrete advances for optical measurement:

1. We formulate a differentiable measurement-quality information field with an exact tangent-rectangle FOV gate evaluated in the true 6-DoF flange-referenced camera basis, coupled to URDF kinematics, capsule self-collision and 11-point interpolation segment safety.
2. We develop a manifold-coupled closed-loop planner combining a multi-standoff collision-verified pool, precision-weighted posterior coverage gain, D-optimal viewing-direction log-determinant diversity, trust-region inner refinement, and a Bernoulli grid posterior over surface reflectance that directs re-inspection toward dark patches that dropped out.
3. We provide a rigorous metrology-oriented evaluation protocol on 12 workpieces (6 development, 6 strictly held-out) against nine execution-verified baselines, including an independent equation-level re-implementation of Yang, Gai & Da's degeneracy-aware view planner (IEEE TVCG 2026), comparing both its native registration stopping rule and a full-budget version of its view score. Parameters are SHA-256 frozen prior to holdout evaluation, and all metrics include ceiling-normalised coverage, pairwise common-mask RMSE and GUM standard uncertainty alongside part-cluster bootstrap confidence intervals and Wilcoxon–Holm tests.

On strictly held-out workpieces under photometric stress, MIF-ARM achieves effective coverage 0.3640 (vs. 0.3961 for the strongest baseline by mean stress coverage and 0.2614 for native Yang early stopping), with mean GUM standard uncertainty 0.0499 mm and joint travel 9.93 rad.

We confirm that this manuscript is original, has not been published previously and is not under consideration elsewhere. All simulation data, raw round logs and evaluation scripts are organised for open reproducibility upon acceptance. Declaration of AI-assisted tools usage and author details will be finalised by the authors prior to formal submission.

Sincerely,
The Authors
