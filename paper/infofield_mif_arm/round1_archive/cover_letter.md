Dear Editor-in-Chief and Associate Editors of *Optics & Laser Technology*,

We are pleased to submit our manuscript entitled **"Measurement-aware information fields on the robot kinematic manifold: closed-loop viewpoint planning for structured-light 3D measurement"** for consideration as a research article in *Optics & Laser Technology*.

Viewpoint planning for robot-mounted structured-light 3D measurement sits squarely within the journal's scope in optical metrology, non-contact optical measurement and optical imaging systems. Unlike purely geometric next-best-view planners, our method embeds smooth structured-light measurement-quality response terms (incidence angle, depth of field, field of view and reflectance) into a differentiable information field and refines viewpoints directly along feasible joint-space paths of a six-axis robot.

We believe the manuscript will interest *Optics & Laser Technology* readers for four reasons:
1. **Measurement-aware field formulation.** We derive analytic position and optical-axis gradients for a measurement-quality-modulated information field and verify that the `task_only` limit recovers the upstream field exactly. Removing this quality modulation reduces effective coverage from 52.4% to 31.7% in our benchmark.
2. **Kinematic-manifold refinement with outer-aligned checkpoints.** An inner joint-space log-field ascent path combined with outer coverage–precision–motion checkpoint selection significantly outperforms unrefined and pure-endpoint variants while keeping path roughness 81.8% lower than Greedy NBV (Holm-corrected Wilcoxon p = 7.1e-05).
3. **Controlled active-measurement loop and albedo-mismatch diagnosis.** Under unknown spatially varying reflectance with dark patches, nominal-model belief feedback loses significant coverage, whereas feedback from observed surviving points is statistically invariant to the mismatch.
4. **Transparent, reproducible evidence.** We release the complete 20-round iteration history (including two audited exploratory pre-study runs, failed pool designs and cross-arm layout fixes), cold-cache timing protocols, frozen parameter tables and independent held-out metrology evaluation code.

In keeping with rigorous reporting standards, we also state plainly in the manuscript what our results do *not* show: effective coverage against Greedy NBV is numerically comparable (0.524 vs. 0.509) but not statistically significant after Holm correction (p_Holm = 0.1359 for overall and 0.1357 for feature coverage); dimensional RMSE involves a genuine coverage–accuracy trade-off; and all experiments are currently simulation-based using a declared parametric photometric-dropout and range-error model rather than physical hardware.

We confirm that this manuscript is original, has not been published previously and is not under consideration elsewhere. [Author names, affiliations, funding and competing-interest declarations to be confirmed by the corresponding author prior to submission.]

Sincerely,

[Corresponding Author Name, on behalf of all authors]
[Affiliation, Address, E-mail]
