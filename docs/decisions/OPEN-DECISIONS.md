# Open Decisions / Technical Debt

Deferred items deliberately **not** executed in the current remediation round.
They are recorded here rather than in code to avoid high-risk refactors that
could regress the frozen GUI/3D contracts.

| Date | Source | Open Item | Related Constraints | Current Leaning | Blocked By | Resolves When | Status |
|------|--------|-----------|---------------------|-----------------|------------|---------------|--------|
| 2026-11-29 | A-04 (architect/QA audit) | Split `sim/studio_gui.py` (~1544 lines) into mixins/modules | Must not break hard constraints 1-5 (DPG callback/pump split, `_safe_render` black-frame recovery, CPU depth rasterisation, matte props, dual kinematics convention); file coverage only ~34.5% | Defer: large-scale split is high regression risk and is not a functional defect. Keep monolith for now, add seam tests first | Dedicated refactor window + QA re-verification capacity | A future maintenance iteration with a full GUI regression suite in place | design-decision-to-evaluate |
| 2026-11-29 | QA-A8 (QA audit) | Add a CI assertion on the collected test-case count | No CI runner is configured on this host | Record as recommendation only; do not add a brittle count assertion | CI pipeline provisioning | When a CI job is introduced and the baseline test count is intentionally locked | design-decision-to-evaluate |
| 2026-11-29 | A-09 / A-07 / A-08 (QA audit) | Move IK callback into pump; extract helpers; unify scene-tree data source | Hard constraint 1 (callbacks only set dirty flags / state) must be preserved | Low-to-medium value refactors; defer to avoid churn this round | Next planning cycle | Scoped refactor with regression tests | design-decision-to-evaluate |
| 2026-11-29 | A-11 (QA audit) | Tracker body purple colour scheme needs a design sign-off | Visual identity decision, out of scope for a bugfix round | Leave current colour; do not change without design approval | Design confirmation | Designer signs off a palette update | design-decision-to-evaluate |
