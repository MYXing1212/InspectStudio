# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Layered stage kernels: chunk invariance, budgets and parity (design §9.2-§9.5).

The properties under test are the ones that make a GPU stage usable at all:

* chunking must not change a single byte of the result (fixed-order reduction);
* a stage that cannot run must say so instead of returning CPU numbers labelled
  "cuda";
* a budget/timeout abort must return *no* result, because a partial verdict must
  never reach the planner;
* parity is exact on flags/masks and tolerance-bounded on numerics.
"""

from __future__ import annotations

import json
import math

import pytest

import inspect_core as core


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _fov() -> core.EffectiveFov:
    """A 340 x 190 mm rectangle at 490 mm, i.e. the area-sensor preset shape."""
    capability = core.parse_scanner_capability(_TEMPLATE, "test")
    return core.make_effective_fov(capability)


_TEMPLATE = json.dumps({
    "schema_version": "2.0",
    "template_id": "stage-test-area",
    "config_version": 1,
    "model_name": "TEST",
    "manufacturer": "TEST",
    "sensor_type": "area_structured_light",
    "units": {"length": "mm", "angle": "deg", "time": "s"},
    "fov": {
        "shape": "rectangle",
        "representation": "profile",
        "horizontal_deg": 38.26,
        "vertical_deg": 21.94,
        "reference_working_distance_mm": 490.0,
        "reference_footprint_mm": {"width": 340.0, "height": 190.0},
        "vs_working_distance": [
            {"working_distance_mm": 350.0, "width": 240.0, "height": 130.0},
            {"working_distance_mm": 490.0, "width": 340.0, "height": 190.0},
            {"working_distance_mm": 650.0, "width": 455.0, "height": 252.0},
        ],
    },
    "working_distance": {"min_mm": 300.0, "max_mm": 700.0, "best_mm": 490.0},
    "depth_of_field": {"near_mm": 400.0, "far_mm": 580.0},
    "incidence": {"best_deg": 10.0, "max_deg": 45.0},
    "occlusion": {"camera_policy": "raycast", "projector_policy": "raycast"},
    "resolution": {"point_spacing_mm": 0.25, "lateral_resolution_mm": 0.2},
    "projector_baseline_mm": 333.0,
    "provenance": {"source": "simulation_assumption"},
    "capability_status": "configured",
    "calibration_status": "unverified",
})


def _geometry(**overrides) -> core.StageGeometry:
    geometry = core.StageGeometry(
        _fov(),
        core.MeasurabilityPolicy(),
        300.0,   # min working distance
        700.0,   # max working distance
        490.0,   # nominal working distance
    )
    geometry.incidence_best_deg = 10.0
    geometry.incidence_max_deg = 45.0
    geometry.dof_half_mm = 40.0
    geometry.reference_footprint_mm = 340.0
    for key, value in overrides.items():
        setattr(geometry, key, value)
    return geometry


def _samples(count: int = 24) -> core.SampleBatch:
    """Points on the plate plus deliberate depth and tilt excursions.

    The scanner sits at base z=490 looking down, so a point on the plate (z=0) is
    at the nominal 490 mm working distance. The z excursions of +-60 mm push
    samples out of the +-40 mm depth of field, and the tilt fan crosses the
    0..45 deg incidence band, so every branch of the stage is exercised by the
    default batch instead of only the happy path.
    """
    samples = core.SampleBatch()
    positions = []
    normals = []
    ids = []
    for index in range(count):
        # Most points sit inside the 340 x 190 mm footprint at 490 mm; the last
        # few leave it sideways so "outside the FOV" is exercised too.
        x = -150.0 + 300.0 * (index % 6) / 5.0
        y = -80.0 + 160.0 * ((index // 6) % 2)
        if index >= 20:
            x = 240.0 if index % 2 else -240.0
        z = (0.0, -60.0, 60.0)[index % 3]
        positions.append([x, y, z])
        tilt_deg = (0.0, 15.0, 40.0, 60.0)[(index // 3) % 4]
        tilt = math.radians(tilt_deg)
        # Outward surface normal: a flat plate faces +Z, so a head-on sample has
        # normal (0, 0, 1) in the base frame and (0, 0, -1) in the scanner frame.
        normals.append([math.sin(tilt), 0.0, math.cos(tilt)])
        ids.append(f"p{index:02d}")
    samples.positions_world_mm = positions
    samples.normals_world = normals
    samples.ids = ids
    samples.weights = [1.0] * count
    return samples


def _poses(count: int = 3) -> core.PoseBatch:
    """A few scanner poses looking down at the plate from different seats."""
    poses = core.PoseBatch()
    ids = []
    matrices = []
    for index in range(count):
        offset = 40.0 * index
        side = 30.0 * index
        # Scanner +z looks along -Z of the base frame; translation lifts it up.
        matrix = [
            [1.0, 0.0, 0.0, side],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 490.0 + offset],
            [0.0, 0.0, 0.0, 1.0],
        ]
        matrices.append(matrix)
        ids.append(f"pose{index}")
    poses.scanner_to_base = matrices
    poses.ids = ids
    poses.ik_reachable = [1] * count
    poses.axis_reachable = [1] * count
    poses.collision_free = [1] * count
    return poses


def _run(kind, *, chunk=65536, samples=None, poses=None, geometry=None,
         backend=None, plan=None, budget_ms=0.0, memory=0, allow_fallback=False):
    """Runs one stage with the given knobs and returns the StageRun."""
    stage_plan = plan or core.StagePlan(
        target_chunk_samples=chunk,
        time_budget_ms=budget_ms,
        memory_budget_bytes=memory,
        allow_cpu_fallback=allow_fallback,
    )
    return core.run_stage(
        kind,
        geometry if geometry is not None else _geometry(),
        samples if samples is not None else _samples(),
        poses if poses is not None else _poses(),
        stage_plan,
        core.StageBackend.CPU_REFERENCE if backend is None else backend,
    )


# ---------------------------------------------------------------------------
# 1. Results are correct before they are fast
# ---------------------------------------------------------------------------
def test_geometry_stage_returns_one_aligned_pair_per_sample_and_pose():
    run = _run(core.StageKind.FOV_WD_DOF)
    assert run.ok is True
    pairs = run.pairs
    assert len(pairs) == 24 * 3
    assert list(pairs.sample_index) == [index // 3 for index in range(24 * 3)]
    assert list(pairs.pose_index) == [index % 3 for index in range(24 * 3)]
    # Every pair carries a definable verdict, never a NaN.
    for value in pairs.incidence_deg:
        assert math.isfinite(value) and 0.0 <= value <= 180.0
    for value in pairs.quality:
        assert math.isfinite(value) and 0.0 <= value <= 1.0
    # The dispatch record names the kernel, the backend and the determinism mode.
    dispatch = json.loads(run.dispatch.to_json())
    assert dispatch["kernel"] == "fov_wd_dof"
    assert dispatch["backend"] == "cpu-ref-v1"
    assert dispatch["determinism"] == "fixed-order"
    assert dispatch["batch_size"] == 24
    assert dispatch["chunk_samples"] == 24


def test_points_behind_the_scanner_are_unmeasurable_not_misclassified():
    samples = _samples(4)
    # Scanner at base z=490 looking down, so distance = 490 - z.
    samples.positions_world_mm = [[0.0, 0.0, 300.0],   # 190 mm: too close
                                 [0.0, 0.0, -300.0],   # 790 mm: too far
                                 [0.0, 0.0, 0.0],      # 490 mm: nominal
                                 [0.0, 0.0, -60.0]]    # 550 mm: outside the DOF
    samples.normals_world = [[0.0, 0.0, 1.0]] * 4
    samples.ids = ["too_close", "too_far", "nominal", "outside_dof"]
    run = _run(core.StageKind.FOV_WD_DOF, samples=samples, poses=_poses(1))
    pairs = run.pairs
    assert list(pairs.distance_mm) == pytest.approx([190.0, 790.0, 490.0, 550.0])
    # Outside the configured working-distance window: not measurable at all.
    assert list(pairs.depth_ok) == [0, 0, 1, 1]
    # 300..700 mm is the window, but only +-40 mm around 490 is inside the DOF.
    assert list(pairs.dof_ok) == [0, 0, 1, 0]
    assert pairs.quality[0] == 0.0 and pairs.quality[1] == 0.0
    assert pairs.quality[2] > 0.0     # the only usable seat
    assert pairs.quality[3] == 0.0


def test_non_finite_input_is_rejected_before_a_stage_runs():
    """§9.5: non-finite floats are refused, not classified as "out of FOV"."""
    samples = _samples(3)
    samples.positions_world_mm = [[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0],
                                 [0.0, 0.0, 0.0]]
    samples.normals_world = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, float("inf"), 1.0]]
    samples.ids = ["ok", "nan", "inf"]
    with pytest.raises(core.InspectRuntimeError) as info:
        _run(core.StageKind.INCIDENCE_QUALITY, samples=samples, poses=_poses(1))
    payload = info.value.args[0]
    assert payload["code"] == "TARGET_INVALID"
    assert json.loads(payload["details"])["index"] == 1  # the first offender
    # And every pair of an accepted batch is finite by construction.
    run = _run(core.StageKind.INCIDENCE_QUALITY)
    assert set(run.pairs.finite) == {1}


def test_heatmap_reduce_folds_the_pairs_into_per_sample_best():
    run = _run(core.StageKind.HEATMAP_REDUCE)
    assert run.ok is True
    heatmap = run.heatmap
    assert heatmap.sample_count == 24
    assert len(heatmap.best_quality) == 24
    assert len(heatmap.reason_mask) == 24
    for index in range(24):
        assert 0.0 <= heatmap.best_quality[index] <= 1.0
        # best_quality is the max over poses, so at least one pose equals it.
        if heatmap.best_quality[index] > 0.0:
            assert heatmap.coverage_count[index] >= 1
        else:
            assert heatmap.coverage_count[index] == 0
            assert heatmap.reason_mask[index] != 0


# ---------------------------------------------------------------------------
# 2. Chunking cannot change the result (§9.3)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("chunk", [1, 2, 5, 7, 23, 24, 25, 1000])
@pytest.mark.parametrize(
    "kind",
    [core.StageKind.TRANSFORM_AND_NORMAL, core.StageKind.FOV_WD_DOF,
     core.StageKind.INCIDENCE_QUALITY, core.StageKind.HEATMAP_REDUCE],
)
def test_chunking_never_changes_a_single_byte(kind, chunk):
    """The reduction order is fixed, so the chunk size is a performance knob only."""
    monolithic = _run(kind, chunk=1_000_000)
    chunked = _run(kind, chunk=chunk)
    assert chunked.ok is True
    # Compare the full payload minus the dispatch record: elapsed_ms is a
    # wall-clock measurement and legitimately differs.
    chunked_payload = json.loads(chunked.to_json())
    monolithic_payload = json.loads(monolithic.to_json())
    chunked_payload.pop("dispatch")
    monolithic_payload.pop("dispatch")
    assert chunked_payload == monolithic_payload
    assert chunked.dispatch.chunk_count == math.ceil(24 / chunk)


def test_heatmap_reduction_matches_a_hand_written_fold():
    """Independent recomputation: the reduction is not allowed to be its own oracle."""
    samples = _samples()
    poses = _poses()
    pairs = _run(core.StageKind.INCIDENCE_QUALITY, samples=samples, poses=poses).pairs
    heatmap = _run(core.StageKind.HEATMAP_REDUCE, samples=samples, poses=poses).heatmap

    best = [0.0] * samples.size
    counts = [0] * samples.size
    for index in range(len(pairs)):
        sample = pairs.sample_index[index]
        quality = pairs.quality[index]
        if quality > 0.0:
            counts[sample] += 1
            best[sample] = max(best[sample], quality)
    assert list(heatmap.best_quality) == pytest.approx(best, abs=0.0)
    assert list(heatmap.coverage_count) == counts


def test_five_identical_runs_are_bit_identical():
    payloads = {json.loads(_run(core.StageKind.HEATMAP_REDUCE, chunk=5).to_json())["best_quality"]
                and json.dumps(json.loads(_run(core.StageKind.HEATMAP_REDUCE, chunk=5).to_json())["best_quality"])
                for _ in range(5)}
    assert len(payloads) == 1


# ---------------------------------------------------------------------------
# 3. Budgets, OOM and timeouts are fail-closed (§9.4)
# ---------------------------------------------------------------------------
def test_cuda_request_without_a_semantic_stage_kernel_is_a_hard_error():
    """Primitive CUDA availability must not masquerade as stage support."""
    # The current bridge contains only primitive elementwise kernels, so this
    # remains true in both CPU-only and primitive CUDA builds.
    assert core.stage_cuda_available() is False
    with pytest.raises(core.InspectRuntimeError) as info:
        _run(core.StageKind.FOV_WD_DOF, backend=core.StageBackend.CUDA)
    payload = info.value.args[0]
    assert payload["code"] == "BACKEND_MISMATCH"
    details = json.loads(payload["details"])
    assert details["requested_backend"] == "cuda"
    assert details["effective_backend"] == "none"
    assert details["kernel"] == "fov_wd_dof"
    assert details["primitive_cuda_available"] == core.CudaBackend.kernel_registered()


def test_auto_backend_falls_back_to_the_cpu_and_says_so():
    run = _run(core.StageKind.FOV_WD_DOF, backend=core.StageBackend.AUTO)
    assert run.ok is True
    dispatch = json.loads(run.dispatch.to_json())
    assert dispatch["requested_backend"] == "auto"
    assert dispatch["backend"] == "cpu-ref-v1"
    assert dispatch["fallback_reason"] == "CUDA_SEMANTIC_UNAVAILABLE"


def test_real_cuda_stage_parity_is_only_run_when_semantic_cuda_exists():
    """A CUDA-labelled stage result must be compared only when it exists."""
    if not core.stage_cuda_available():  # pragma: no cover - target CUDA job
        pytest.skip("semantic CUDA stage kernels are unavailable in this build")
    reference = _run(core.StageKind.INCIDENCE_QUALITY)
    candidate = _run(core.StageKind.INCIDENCE_QUALITY,
                     backend=core.StageBackend.CUDA)
    assert candidate.dispatch.backend_name == "cuda"
    parity = core.compare_stages(reference, candidate, core.StageTolerance())
    assert parity.matches is True


def test_memory_budget_too_small_for_one_sample_is_gpu_out_of_memory():
    run = _run(core.StageKind.FOV_WD_DOF, memory=64)  # bytes_per_sample defaults to 512
    assert run.ok is False
    assert len(run.pairs) == 0 and run.heatmap.sample_count == 0
    assert "GPU_OUT_OF_MEMORY" in run.message or "memory budget" in run.message
    assert json.loads(run.details_json)["code"] == "GPU_OUT_OF_MEMORY"


def test_memory_budget_shrinks_the_chunk_without_changing_the_result():
    roomy = _run(core.StageKind.HEATMAP_REDUCE, memory=0)
    tight = _run(core.StageKind.HEATMAP_REDUCE, memory=512 * 4)  # four samples at a time
    assert tight.ok is True
    assert tight.dispatch.chunk_samples == 4
    assert tight.dispatch.chunk_count == 6
    assert json.loads(tight.to_json())["best_quality"] == json.loads(roomy.to_json())["best_quality"]


def test_fallback_reruns_the_whole_batch_and_records_why():
    samples = _samples(4000)
    run = _run(core.StageKind.HEATMAP_REDUCE, samples=samples, memory=64, allow_fallback=True)
    assert run.ok is True
    assert run.heatmap.sample_count == 4000
    dispatch = json.loads(run.dispatch.to_json())
    assert dispatch["fallback_reason"] == "GPU_OUT_OF_MEMORY"
    assert dispatch["requested_backend"] == "cpu-ref-v1"


def test_timeout_returns_no_partial_result():
    """A budget of 0 disables the check; a nanosecond budget must abort cleanly."""
    samples = _samples(2000)
    run = _run(core.StageKind.HEATMAP_REDUCE, samples=samples, budget_ms=1e-9)
    assert run.ok is False
    assert run.heatmap.sample_count == 0
    assert len(run.pairs) == 0
    assert json.loads(run.details_json)["code"] == "GPU_TIMEOUT"


def test_timeout_with_fallback_completes_on_the_cpu():
    samples = _samples(500)
    run = _run(core.StageKind.HEATMAP_REDUCE, samples=samples, budget_ms=1e-9,
               allow_fallback=True)
    assert run.ok is True
    assert run.heatmap.sample_count == 500
    assert json.loads(run.dispatch.to_json())["fallback_reason"] == "GPU_TIMEOUT"


# ---------------------------------------------------------------------------
# 4. Input validation is explicit
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("changes", [
    {"best_working_distance_mm": 0.0},
    {"best_working_distance_mm": 200.0},   # outside the window
    {"max_working_distance_mm": 200.0},    # unordered window
    {"incidence_max_deg": -1.0},
    {"incidence_best_deg": 60.0},          # best > max
    {"dof_half_mm": -0.5},
    {"reference_footprint_mm": -1.0},
])
def test_unusable_geometry_is_config_invalid(changes):
    with pytest.raises(core.InspectRuntimeError) as info:
        _run(core.StageKind.FOV_WD_DOF, geometry=_geometry(**changes))
    payload = info.value.args[0]
    assert payload["code"] == "CONFIG_INVALID"
    assert json.loads(payload["details"])["field"].startswith("geometry.")


def test_empty_batches_are_rejected_instead_of_returning_an_empty_success():
    empty = core.SampleBatch()
    with pytest.raises(core.InspectRuntimeError) as info:
        core.run_stage(core.StageKind.FOV_WD_DOF, _geometry(), empty, _poses(),
                       core.StagePlan(), core.StageBackend.CPU_REFERENCE)
    # The batch validator is the boundary that speaks first; a stage never
    # reports success over zero samples.
    assert info.value.args[0]["code"] == "TARGET_INVALID"


# ---------------------------------------------------------------------------
# 5. Stage parity (§9.5)
# ---------------------------------------------------------------------------
def test_a_stage_is_identical_to_itself():
    reference = _run(core.StageKind.INCIDENCE_QUALITY)
    candidate = _run(core.StageKind.INCIDENCE_QUALITY, chunk=7)
    parity = core.compare_stages(reference, candidate, core.StageTolerance())
    payload = json.loads(parity.to_json())
    assert parity.matches is True
    assert payload["exact_mismatches"] == 0
    assert payload["tolerance_mismatches"] == 0
    assert payload["compared_pairs"] == len(reference.pairs)


def test_parity_detects_a_classification_difference_exactly():
    """Flags are compared exactly: no tolerance may soften a classification."""
    reference = _run(core.StageKind.FOV_WD_DOF)
    # 500 mm upper bound: the 550 mm samples become out-of-window, which is a
    # classification change and must be caught exactly.
    different = _run(core.StageKind.FOV_WD_DOF,
                     geometry=_geometry(max_working_distance_mm=500.0))
    parity = core.compare_stages(reference, different, core.StageTolerance())
    assert parity.matches is False
    assert json.loads(parity.to_json())["exact_mismatches"] > 0


def test_parity_detects_a_numeric_difference_beyond_tolerance():
    strict = _run(core.StageKind.INCIDENCE_QUALITY)
    # Halving the reference footprint halves the resolution term, which is a
    # numeric-only difference: 1e-12 tolerance must catch it.
    sloppy = _run(core.StageKind.INCIDENCE_QUALITY,
                  geometry=_geometry(reference_footprint_mm=170.0))
    tolerance = core.StageTolerance()
    tolerance.quality = 1e-12
    parity = core.compare_stages(strict, sloppy, tolerance)
    assert parity.tolerance_mismatches > 0
    assert parity.matches is False


def test_parity_refuses_two_failed_runs():
    failed = _run(core.StageKind.FOV_WD_DOF, memory=64)
    parity = core.compare_stages(failed, failed, core.StageTolerance())
    assert parity.matches is False
    assert json.loads(parity.to_json())["first_mismatches"][0]["field"] == "ok"


def test_tolerance_defaults_are_declared_and_serialised():
    payload = json.loads(core.StageTolerance().to_json())
    assert payload == {"angle_rad": 1e-6, "distance_mm": 1e-5, "quality": 1e-6}
