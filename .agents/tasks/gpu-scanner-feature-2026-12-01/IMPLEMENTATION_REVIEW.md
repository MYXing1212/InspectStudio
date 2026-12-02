# GPU-first Scanner Implementation Review

## Convergence pass

- Iteration: 2
- Worktree: `e:\Hexagon\InspectStudio`
- Starting verdict: `CHANGES_REQUESTED`
- Scope: the seven findings in `2026-12-02-113652-review.md`; unrelated user/other-tool changes were preserved.

## Findings fixed

1. **Legacy/native coverage seam:** `cli.py` now carries per-waypoint native feasibility flags instead of fabricated all-true/all-trajectory values. Native heatmap coverage arrays replace the legacy coverage arrays in the report authority when the native chain runs, preserving old field names. The report/gate consumes that same result.
2. **Pose evidence:** IK derives from each waypoint's joint limits; external-axis reachability is explicitly unknown when no evaluator ran; collision flags use incident trajectory segments, with unknown for a station with no checked incident segment.
3. **CUDA bypass:** explicit `--backend cuda` now returns structured `BACKEND_MISMATCH` because semantic Scanner stage kernels are not implemented. Primitive CUDA remains a separate API; CPU values are never labelled CUDA.
4. **Motionless normalized playback:** skipped physical timing now produces deterministic normalized waypoint times. Native interpolation traverses the planned path while `time_basis` remains `normalized`, so no physical duration is claimed.
5. **Studio evidence/gate:** CLI builds a validator preview before opening Studio and passes scanner contract, fingerprint, native heatmap/classification, simulation verdict, and export-gate evidence. `StudioViewModel` binds the active fingerprint, consumes native class counts, installs the actual gate, and applies only the validator verdict; GUI diagnostics render scanner, heatmap, simulation/gate, and selected-frame evidence.
6. **Run-level gate inputs:** `PlanningOutcome` now carries current fingerprint and calibration evidence; report gate evaluation uses those fields and the capability calibration status instead of an absent default. Replan payloads are generated through the same evidence-bearing Studio payload path.
7. **Template lifecycle:** the CLI now exposes `scanner-template list/new/copy/edit/import/export/save`, backed by the existing audited `scanner_templates`/`TemplateStore` APIs. Drafts remain saveable, production readiness remains native/fail-closed, and edits retain audit/change-set semantics.

## Verification

Executed from `e:\Hexagon\InspectStudio`:

- PASS: `python -m compileall -q python sim tests` — exit 0.
- PASS: `git diff --check` — exit 0; only existing LF/CRLF conversion warnings.
- PASS: `python tools/check_dependency_lock.py` — exit 0; 11 exact SHA-256 entries.
- BLOCKED: `python -m pytest tests -q -p no:cacheprovider` — exit 1; `E:\PythonProjects\miniconda3\python.exe: No module named pytest`.
- BLOCKED: `python -m cmake --build build/skbuild --config Release --target inspect_core` — exit 1; `E:\PythonProjects\miniconda3\python.exe: No module named cmake`.
- BLOCKED: `python -c "import inspect_core as core; print(core.build_info())"` — exit 1; `ModuleNotFoundError: No module named inspect_core`.
- BLOCKED: `python tools/check_license_evidence.py --release` — exit 1; `RELEASE BLOCKED: occt: pending; internal_assets: pending`.
- Not claimed: focused pytest, native C++/pybind build/import, desktop DearPyGui/Open3D snapshot, USE_CUDA=ON semantic stage/business parity, strict swept CCD, or real scanner/robot/tracker calibration.

## Feature handoff status

- FEAT-001: pending because native focused tests/build/import remain blocked; source changes and exact blocked commands are recorded in its JSON.
- FEAT-002: blocked because full/focused pytest, native build/import, CLI runtime smoke, GUI runtime, and release license evidence remain unavailable.
- FEAT-003: pending; explicit CUDA is fail-closed, but no semantic CUDA build/parity/performance evidence exists.
- FEAT-004: completed at source level; runtime/native/GUI verification remains blocked.

Strict swept CCD remains approximate/partial. Complete CUDA business parity and real hardware/calibration credibility remain unverified and production export stays fail-closed until independently proven.
