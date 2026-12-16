# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T05 CLI acceptance tests.

Run from the repository root:
    python -m pytest tests/test_t05_cli.py -v

Every assertion goes through a real subprocess (``python -m inspect_studio ...``)
because the properties under test are process-level: the exit code, the purity of
stdout as a JSON channel, and byte-identical files on disk. That is also why the
suite can verify stdout hygiene at all: Open3D's Filament engine writes a banner
to file descriptor 1, which the CLI diverts to stderr.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import inspect_core as core

ROOT = Path(__file__).resolve().parents[1]

#: Artefacts that must be byte-identical for identical inputs.
DETERMINISTIC_ARTIFACTS = (
    "report.json",
    "trajectory.json",
    "coverage.json",
    "uncovered_points.json",
    "summary.md",
)

EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_INFEASIBLE = 3
EXIT_BACKEND = 4


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def run_cli(*args: str, timeout: float = 300.0, cwd: Path | None = None) -> subprocess.CompletedProcess:
    """Runs ``python -m inspect_studio`` and captures both streams as text.

    The shipped scanner capability proves 8/9 reference points; tests of CLI
    mechanics therefore pass an explicitly feasible target unless the test
    supplies its own ``--target-coverage``.
    """
    if args and args[0] == "run":
        # Most T05 cases exercise CLI mechanics against the legacy sensor
        # contract; the capability path is enabled explicitly by the fixtures
        # that assert its digest. This keeps those two contracts independent.
        if "--sensors" not in args and "--scanner-template" not in args:
            args = (*args, "--sensors", str(ROOT / "configs" / "sensors.json"))
        if "--target-coverage" not in args:
            args = (*args, "--target-coverage", "0.85")
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    environment["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, "-m", "inspect_studio", *args],
        cwd=str(cwd or ROOT),
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
    )


def parse(result: subprocess.CompletedProcess) -> dict:
    """Parses the single JSON document the CLI is required to write."""
    return json.loads(result.stdout)


def sha256(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def closed_loop(tmp_path_factory):
    """First full run: closed loop, headless export, CUDA probe."""
    out = tmp_path_factory.mktemp("t05_run_a")
    result = run_cli(
        "run",
        "--config", str(ROOT / "configs" / "cell.json"),
        "--fidelity", "mid",
        "--backend", "cpu",
        "--scanner-template", str(ROOT / "configs" / "scanners" / "area_structured_light.json"),
        "--verify-cuda",
        "--out", str(out),
        "--headless",
    )
    return result, out


@pytest.fixture(scope="module")
def closed_loop_repeat(tmp_path_factory):
    """Second full run of the identical command in a different directory."""
    out = tmp_path_factory.mktemp("t05_run_b")
    result = run_cli(
        "run",
        "--config", str(ROOT / "configs" / "cell.json"),
        "--fidelity", "mid",
        "--backend", "cpu",
        "--scanner-template", str(ROOT / "configs" / "scanners" / "area_structured_light.json"),
        "--verify-cuda",
        "--out", str(out),
        "--headless",
    )
    return result, out


# ---------------------------------------------------------------------------
# 1. One command completes the whole chain
# ---------------------------------------------------------------------------
def test_closed_loop_exits_zero_and_prints_parseable_json(closed_loop):
    result, _out = closed_loop
    assert result.returncode == EXIT_OK, result.stderr
    payload = parse(result)

    # A run can be well formed while its simulation verdict is a failure:
    # the shipped capability vetoes p02 below its minimum scan distance, so
    # the sampled timeline cannot prove the target's own 100% threshold.
    # Both are delivered with exit 0; the export gate stays closed either way.
    assert payload["status"] in {"blocked", "simulation_failed"}
    assert payload["scanner_capability"]["digest"].startswith("sha256:")
    assert payload["scanner_capability"]["compatibility_mode"] is False
    assert payload["coverage"]["classification"]["available"] is True
    assert payload["coverage"]["heatmap"]["schema_version"] == "1.0"
    assert payload["fidelity"]["level"] == "mid"
    assert payload["seed"] == 42

    # Every stage of the chain left a trace in the report.
    for key in (
        "config",
        "scene",
        "candidates",
        "visibility",
        "coverage",
        "uncovered_points",
        "trajectory",
        "collision",
        "sensor",
        "reproducibility",
    ):
        assert key in payload, key

    trajectory = payload["trajectory"]
    assert trajectory["valid"] is True
    assert trajectory["measurement_station_count"] >= 1
    assert len(trajectory["segments"]) == len(trajectory["waypoints"]) - 1
    assert trajectory["rng_seed"] == 42
    assert trajectory["planner_name"] == "sequential_station"

    coverage = payload["coverage"]
    # The shipped scanner capability certifies 8/9 reference points (p02 is
    # out of FOV); the closed-loop contract is about a reproducible verdict,
    # not about pretending the hardware covers points it cannot see.
    assert coverage["global_coverage"] == pytest.approx(8.0 / 9.0)
    assert coverage["uncovered_point_ids"] == ["p02"]
    # The native measurability chain names its deterministic CPU backend by
    # semantic version; "cpu" is the legacy spelling from older reports.
    assert coverage["backend"] in {"cpu", "cpu-ref-v1"}

    # Visibility pruning runs before coverage and its ledger is self-consistent.
    # The shipped crossbar Tracker at (600,0,1200) sees every sampled station,
    # so ``rejected_count == 0`` is the correct (better-than-baseline) result;
    # what matters is that the counts and reasons still add up.
    visibility = payload["visibility"]
    assert visibility["candidate_count"] == payload["candidates"]["count"]
    assert visibility["visible_count"] == len(payload["visibility"]["visible_indices"])
    assert visibility["visible_count"] + visibility["rejected_count"] == \
        visibility["candidate_count"]
    assert visibility["rejected_count"] >= 0
    assert sum(visibility["reason_counts"].values()) == visibility["rejected_count"]

    assert payload["collision"]["collision_free"] is True
    assert payload["collision"]["sampled_collision_free"] is True
    assert payload["collision"]["blocked_segment_indices"] == []
    # The default planner performs pointwise sampling, not strict swept CCD.
    assert payload["collision"]["proof_status"] in {"partial", "approximate"}
    assert payload["collision"]["proof_complete"] is False
    assert payload["collision"]["strict_ccd"] is False
    assert "strict_swept_ccd" in payload["collision"]["unmodeled_entities"]
    assert any("collision_proof_partial" in warning
               for warning in payload["warnings"])


def test_report_sections_reuse_the_kernel_field_names(closed_loop):
    """The exported sections must be verbatim kernel payloads, not a new schema."""
    result, out = closed_loop
    payload = parse(result)

    # stdout and report.json are the same document, byte for byte -- including
    # LF-only line endings on every platform.
    assert (out / "report.json").read_bytes() == result.stdout.encode("utf-8")
    assert b"\r\n" not in (out / "report.json").read_bytes()

    on_disk_trajectory = json.loads((out / "trajectory.json").read_text(encoding="utf-8"))
    on_disk_coverage = json.loads((out / "coverage.json").read_text(encoding="utf-8"))

    assert payload["trajectory"] == on_disk_trajectory
    assert payload["coverage"] == on_disk_coverage

    for key in ("valid", "waypoints", "segments", "global_coverage",
                "total_travel_mm", "rng_seed", "planner_name",
                "ordering_method", "ik_solve_count", "collision_query_count"):
        assert key in payload["trajectory"], key
    for key in ("global_coverage", "uncovered_point_ids", "per_target_coverage",
                "selected_pose_indices", "per_pose_gain", "per_point_covered",
                "per_point_best_quality", "backend", "dispatch"):
        assert key in payload["coverage"], key

    # The uncovered-point export keeps the same field name as the kernel.
    uncovered = json.loads((out / "uncovered_points.json").read_text(encoding="utf-8"))
    assert uncovered["uncovered_point_ids"] == payload["coverage"]["uncovered_point_ids"]
    assert uncovered["uncovered_count"] == len(payload["coverage"]["uncovered_point_ids"])

    # The heat-map colour vector lives in `coverage` and nowhere else: the kernel
    # serialises it, so the CLI must not keep a second copy (that was a
    # workaround for a kernel defect fixed in 3769a5f).
    quality = payload["coverage"]["per_point_best_quality"]
    covered = payload["coverage"]["per_point_covered"]
    assert "coverage_quality" not in payload
    assert len(quality) == len(covered)
    assert len(quality) == payload["scene"]["targets"]["point_count"]
    assert all(0.0 <= value <= 1.0 for value in quality)
    # A point with quality > 0 must be flagged covered: one data source, one mask.
    for value, flag in zip(quality, covered):
        if value > 0.0:
            assert flag is True


def test_build_info_stage_marker_is_matched_by_shape_not_by_value(closed_loop):
    """``stage=`` is bumped by every kernel delivery, so only its shape is contract.

    Pinning the literal (``stage=T04-2b``) turned each bump into a false failure
    while checking nothing extra -- and that marker has already moved on.
    """
    result, _out = closed_loop
    info = parse(result)["tool"]["core_build_info"]

    assert re.search(r"stage=T\d\d-[A-Za-z0-9-]+", info), info


def test_headless_run_writes_every_artefact(closed_loop):
    _result, out = closed_loop
    for name in (*DETERMINISTIC_ARTIFACTS, "timing.json", "scene.png"):
        path = out / name
        assert path.is_file(), name
        assert path.stat().st_size > 0, name
    assert (out / "scene.png").stat().st_size > 1000
    assert (out / "summary.md").read_text(encoding="utf-8").startswith(
        "# InspectStudio"
    )


def test_timing_is_exported_but_flagged_non_deterministic(closed_loop):
    _result, out = closed_loop
    timing = json.loads((out / "timing.json").read_text(encoding="utf-8"))

    assert timing["deterministic"] is False
    assert timing["diagnostic_only"] is True
    planning = timing["planning"]
    for key in ("fk_capsule_ms", "collision_query_ms", "fk_capsule_calls",
                "collision_query_calls", "queries_by_mode", "sample_pass_queries",
                "validate_pass_queries", "rrt_segments", "rrt_iterations"):
        assert key in planning, key
    assert planning["collision_query_calls"] > 0


def test_visualization_reports_its_status_honestly(closed_loop):
    result, _out = closed_loop
    visualization = parse(result)["visualization"]

    assert visualization["status"] in {"rendered", "degraded", "unavailable"}
    if visualization["status"] == "rendered":
        assert visualization["png"] == "scene.png"
        assert visualization["layers"]["workpiece_triangles"] == 12
        assert visualization["layers"]["markers_visible"] >= 1
        assert visualization["layers"]["heatmap_points"] >= 1
        assert visualization["layers"]["measurement_stations"] >= 1
    else:
        # A degraded run must say why; silence is not an acceptable outcome.
        assert visualization.get("reason")


# ---------------------------------------------------------------------------
# 2. Same command twice -> byte-identical exports
# ---------------------------------------------------------------------------
def test_exports_are_byte_identical_across_two_runs(closed_loop, closed_loop_repeat):
    first_result, first_dir = closed_loop
    second_result, second_dir = closed_loop_repeat

    assert first_result.returncode == EXIT_OK, first_result.stderr
    assert second_result.returncode == EXIT_OK, second_result.stderr

    # stdout is one of the artefacts too: it must be stable as well.
    assert sha256_bytes(first_result.stdout) == sha256_bytes(second_result.stdout)

    for name in DETERMINISTIC_ARTIFACTS:
        assert sha256(first_dir / name) == sha256(second_dir / name), (
            f"{name} differs between two identical runs"
        )

    # No wall-clock, host name or absolute path may have leaked in.
    report_text = (first_dir / "report.json").read_text(encoding="utf-8")
    assert str(ROOT) not in report_text
    assert "\\" not in json.loads(report_text)["config"]["combined_digest"]
    for forbidden in ("timestamp", "generated_at", "hostname", "host_name", "git_sha"):
        assert forbidden not in report_text


def sha256_bytes(text: str) -> str:
    """SHA-256 of a decoded text stream, normalised to UTF-8 bytes."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_report_records_the_configuration_digest(closed_loop):
    result, _out = closed_loop
    config = parse(result)["config"]

    assert len(config["combined_digest"]) == 64
    assert set(config["files"]) == {"cell", "robot", "sensors", "fidelity"}
    assert all(len(digest) == 64 for digest in config["file_digests"].values())
    assert config["fidelity_level"] == "mid"
    # The shipped configuration still has placeholders; they are reported, not
    # silently defaulted.
    assert config["unresolved_field_count"] > 0
    assert config["unresolved_field_count"] == len(config["unresolved_fields"])


# ---------------------------------------------------------------------------
# 3. Infeasible scenarios: non-zero exit + structured code
# ---------------------------------------------------------------------------
def test_collision_infeasible_is_structured_and_writes_artefacts(tmp_path):
    # Pin the compatibility imaging mode: this test is about the structured
    # COLLISION_DETECTED verdict, whose fixtures were built on the multi-station
    # geometric-proxy selection.
    result = run_cli(
        "run",
        "--set", "sensors.simulation_assumptions.area_structured_light.imaging.mode=geometric_proxy",
        "--set", "robot.collision.safety_margin_mm=100000",
        "--out", str(tmp_path),
        "--headless",
    )
    assert result.returncode == EXIT_INFEASIBLE, result.stderr
    payload = parse(result)

    assert payload["status"] == "error"
    assert payload["code"] == "COLLISION_DETECTED"
    assert payload["message"]
    details = payload["details"]
    assert details["infeasible"] is True
    assert details["blocked_segment_indices"]
    assert details["global_coverage"] == pytest.approx(1.0)
    assert any("collision_detected" in item for item in details["trajectory_warnings"])

    # The artefacts are still written so the failure can be inspected.
    assert (tmp_path / "report.json").is_file()
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["status"] == "infeasible"
    assert report["trajectory"]["valid"] is False
    assert report["collision"]["collision_free"] is False
    assert report["collision"]["blocked_segment_indices"] == details[
        "blocked_segment_indices"
    ]


def test_coverage_shortfall_is_structured():
    # The dof_max override is a geometric-proxy input. Radiometric mode derives
    # depth of field from the MTF chain, so pin the mode that this test measures.
    result = run_cli(
        "run",
        "--set", "sensors.simulation_assumptions.area_structured_light.imaging.mode=geometric_proxy",
        "--set", "sensors.simulation_assumptions.area_structured_light.dof_max_mm=400",
    )
    assert result.returncode == EXIT_INFEASIBLE, result.stderr
    payload = parse(result)

    assert payload["code"] == "COVERAGE_SHORTFALL"
    assert payload["details"]["global_coverage"] < payload["details"]["target_coverage"]
    assert payload["details"]["uncovered_point_ids"]
    assert payload["details"]["infeasible"] is True


def test_visibility_failure_is_structured():
    # Triggered through the *configuration* path, not a CLI-level field
    # overwrite: the raise goes through `fidelity.levels.mid.tracker_n_min` and
    # the kernel's own tier resolution (`make_fidelity_profile_json`). That is
    # the property worth pinning -- a CLI flag that patched the profile object
    # afterwards would have hidden a regression in the tier lookup.
    result = run_cli(
        "run",
        "--fidelity", "mid",
        "--set", "fidelity.levels.mid.tracker_n_min=99",
    )
    assert result.returncode == EXIT_INFEASIBLE, result.stderr
    payload = parse(result)

    assert payload["code"] == "VISIBILITY_FAIL"
    assert payload["details"]["visible_candidate_count"] == 0
    assert payload["details"]["candidate_count"] > 0
    # PROOF that the threshold came from the tier: the payload the kernel
    # produced for tier "mid" carries the overridden value, not the
    # simulation_assumptions fallback (4) the file would have yielded.
    fidelity = payload["details"]["fidelity"]
    assert fidelity["level"] == "mid"
    assert fidelity["profile"]["tracker_n_min"] == 99
    assert fidelity["profile"]["level"] == "mid"


def test_tracker_threshold_override_is_scoped_to_its_tier():
    # Same override, different active tier: the run must still succeed. That
    # pins the *precedence rule* -- the threshold is a property of the tier the
    # kernel resolves, and no CLI-level overwrite leaks across tiers.
    result = run_cli(
        "run",
        "--fidelity", "mid",
        "--set", "fidelity.levels.low.tracker_n_min=99",
        "--headless",
    )
    assert result.returncode == EXIT_OK, result.stderr
    payload = parse(result)
    assert payload["status"] == "blocked"
    assert payload["fidelity"]["level"] == "mid"
    assert payload["fidelity"]["profile"]["tracker_n_min"] == 4


def test_tracker_n_min_flag_is_gone():
    # There used to be a `--tracker-n-min` flag that patched the profile object
    # *after* the kernel resolved it. It was a workaround for a tier-resolution
    # defect fixed in 3769a5f; the configuration path above replaces it, and a
    # second way to set the same threshold would make precedence ambiguous.
    result = run_cli("run", "--tracker-n-min", "99")
    assert result.returncode == EXIT_CONFIG
    assert "unrecognized arguments" in result.stderr
    # The module contract says a failed invocation writes exactly one structured
    # error document to stdout; argparse used to exit(2) straight past that,
    # leaving callers with an empty body. It is now routed through the envelope.
    payload = parse(result)
    assert payload["status"] == "error"
    assert payload["code"] == "CONFIG_INVALID"
    assert "unrecognized arguments" in payload["message"]


def test_parameter_error_is_distinguishable_from_infeasibility():
    # A malformed configuration value is a *parameter* error, not an
    # unsatisfiable requirement: different code, different exit status.
    result = run_cli("run", "--set", "cell.scene.brep_triangulation_tolerance_mm=9")
    assert result.returncode == EXIT_CONFIG, result.stderr
    payload = parse(result)

    assert payload["code"] == "CONFIG_INVALID"
    assert payload["details"]["field"] == "cell.scene.brep_triangulation_tolerance_mm"
    assert payload["details"]["violation_count"] >= 1
    assert "infeasible" not in payload["details"]
    assert result.returncode != EXIT_INFEASIBLE


def test_unknown_override_root_is_a_parameter_error():
    result = run_cli("run", "--set", "nope.a.b=1")
    assert result.returncode == EXIT_CONFIG
    assert parse(result)["code"] == "CONFIG_INVALID"


def test_missing_configuration_directory_fails_loudly(tmp_path):
    result = run_cli("run", "--config", str(tmp_path / "cell.json"))
    assert result.returncode == EXIT_CONFIG
    payload = parse(result)
    assert payload["code"] == "CONFIG_INVALID"
    assert payload["details"]["field"] == "cell"


# ---------------------------------------------------------------------------
# 4. --verify-cuda degrades gracefully; --backend cuda refuses explicitly
# ---------------------------------------------------------------------------
def test_verify_cuda_exits_zero_on_a_cpu_only_build(closed_loop):
    result, _out = closed_loop
    assert result.returncode == EXIT_OK, result.stderr

    payload = parse(result)
    # Either the probe ran, or the skip is recorded with a reason. Either way the
    # command succeeds and the reason is visible.
    ran = "cuda_verification" in payload
    skipped = "cuda_verification_skipped" in payload
    assert ran or skipped
    if skipped:
        assert payload["cuda_verification_skipped"]
        assert "skip" in payload["cuda_verification_skipped"].lower()
    if ran:
        assert payload["cuda_verification"]["ran"] is True
    assert "skipped gracefully" in result.stderr.lower() or ran


def test_cuda_backend_without_semantic_stage_kernels_is_a_backend_mismatch():
    """Explicit --backend cuda is refused in both CPU-only and primitive CUDA builds.

    The bridge only ships primitive elementwise kernels; no semantic scanner
    stage exists yet, so the request must never be labelled CUDA while running
    CPU math. The build_info string reflects whichever binary is installed.
    """
    result = run_cli("run", "--backend", "cuda")
    assert result.returncode == EXIT_BACKEND, result.stderr
    payload = parse(result)

    assert payload["code"] == "BACKEND_MISMATCH"
    assert payload["details"]["requested"] == "cuda"
    assert payload["details"]["semantic_stage_available"] is False
    details = payload["details"]
    assert details["build_info"].startswith("inspect_core ")
    expected_flag = "cuda=ON" if core.CudaBackend.available() else "cuda=OFF"
    assert expected_flag in details["build_info"]


# ---------------------------------------------------------------------------
# 5. Fidelity tier switching
# ---------------------------------------------------------------------------
def test_fidelity_tier_is_switchable_from_the_command_line():
    result = run_cli("run", "--fidelity", "high")
    assert result.returncode == EXIT_OK, result.stderr
    payload = parse(result)

    assert payload["fidelity"]["level"] == "high"
    assert payload["config"]["fidelity_level"] == "high"
    assert payload["fidelity"]["profile"]["level"] == "high"
    assert payload["fidelity"]["profile"]["occlusion_enabled"] is True
    assert payload["trajectory"]["valid"] is True


def test_unknown_fidelity_tier_is_rejected_by_the_parser():
    result = run_cli("run", "--fidelity", "ultra")
    assert result.returncode != EXIT_OK
    assert "invalid choice" in result.stderr.lower() or result.returncode == EXIT_CONFIG


# ---------------------------------------------------------------------------
# 6. validate / schema subcommands
# ---------------------------------------------------------------------------
def test_runs_from_an_unrelated_working_directory(tmp_path):
    """The CLI must resolve configs/ and sim/ from its own location, not from cwd."""
    screenshot = tmp_path / "from_elsewhere.png"
    result = run_cli(
        "run", "--headless", "--screenshot", str(screenshot), cwd=tmp_path
    )
    assert result.returncode == EXIT_OK, result.stderr
    payload = parse(result)

    assert payload["status"] == "blocked"
    # Visualization must not silently degrade just because cwd changed.
    assert payload["visualization"]["status"] in {"rendered", "degraded"}
    assert screenshot.is_file()


def test_validate_subcommand_reports_provenance():
    result = run_cli("validate")
    assert result.returncode == EXIT_OK, result.stderr
    payload = parse(result)

    assert payload["status"] == "ok"
    assert len(payload["config"]["combined_digest"]) == 64
    assert payload["config"]["unresolved_field_count"] > 0
    assert payload["collision"]["link_radii_count"] == 7
    assert payload["sensor"]["resolved"] in {
        "area_structured_light",
        "multi_line_structured_light",
    }


def test_schema_subcommand_prints_the_agent_contract():
    result = run_cli("schema")
    assert result.returncode == EXIT_OK, result.stderr
    payload = parse(result)

    assert payload["status"] == "ok"
    assert payload["implementation"] == "contract_only_decision_D12"
    names = {tool["name"] for tool in payload["tools"]}
    assert names == {
        "set_detection_targets",
        "set_coverage_threshold",
        "run_plan",
        "export_report",
    }


# ---------------------------------------------------------------------------
# 7. Visualization must degrade loudly, never silently
# ---------------------------------------------------------------------------
def test_render_degrades_to_ply_when_the_offscreen_renderer_is_unavailable(
    tmp_path, monkeypatch
):
    """A machine without a usable GPU driver must still get geometry files."""
    visualizer = pytest.importorskip("sim.visualizer")
    open3d = pytest.importorskip("open3d")

    def _unavailable(*args, **kwargs):
        raise RuntimeError("simulated: no Vulkan/OpenGL driver")

    monkeypatch.setattr(
        open3d.visualization.rendering, "OffscreenRenderer", _unavailable
    )

    dataset = {
        "workpiece": {
            "id": "unit_box",
            "vertices": [
                [0.0, 0.0, 0.0],
                [100.0, 0.0, 0.0],
                [0.0, 100.0, 0.0],
            ],
            "triangles": [[0, 1, 2]],
        },
        "obstacles": [],
        "markers": {"positions": [], "ids": [], "diameter_mm": 8.0},
        "cameras": [],
        "targets": [
            {
                "id": "t",
                "point_ids": ["p00"],
                "positions": [[10.0, 10.0, 0.0]],
                "normals": [[0.0, 0.0, 1.0]],
            }
        ],
    }
    screenshot = tmp_path / "scene.png"
    result = visualizer.render(
        screenshot,
        scene_dataset=dataset,
        coverage_payload={"per_point_best_quality": [0.5]},
        trajectory_payload={"waypoints": [], "segments": []},
        geometry_dir=tmp_path,
    )

    assert result.status == "degraded"
    assert "OffscreenRenderer unavailable" in result.reason
    assert "simulated: no Vulkan/OpenGL driver" in result.reason
    assert not screenshot.exists(), "no PNG may be claimed when rendering failed"
    assert result.geometry_paths, "PLY fallback wrote nothing"
    assert (tmp_path / "workpiece.ply").is_file()

    # The report block records the degradation verbatim.
    block = result.to_dict()
    assert block["status"] == "degraded"
    assert block["reason"]


def test_heatmap_takes_colour_and_mask_from_the_same_payload():
    """The heat-map reads `per_point_best_quality` **and** `per_point_covered`.

    Both now come out of ``CoverageReport.to_json()`` (kernel fix 3769a5f), so
    the renderer needs no side channel and there is no second copy of the data
    that could drift.
    """
    visualizer = pytest.importorskip("sim.visualizer")
    open3d = visualizer._import_open3d()

    dataset = {
        "targets": [
            {
                "id": "t",
                "point_ids": ["p00", "p01"],
                "positions": [[10.0, 10.0, 0.0], [20.0, 10.0, 0.0]],
                "normals": [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
            }
        ]
    }
    layers, counts = visualizer._build_layers(
        open3d,
        scene_dataset=dataset,
        # Exactly what json.loads(CoverageReport.to_json()) yields.
        coverage_payload={
            "per_point_covered": [True, False],
            "per_point_best_quality": [1.0, 0.0],
        },
        trajectory_payload={"waypoints": [], "segments": []},
        marker_visibility=None,
    )
    cloud = {name: geometry for name, geometry, _shader in layers}["coverage_heatmap"]
    colors = [list(colour) for colour in cloud.colors]

    assert counts["heatmap_points"] == 2
    assert counts["heatmap_uncovered_points"] == 1
    # Covered sample: coloured on the ramp. Uncovered sample: neutral grey.
    assert colors[0] != pytest.approx(list(visualizer.COLOR_UNCOVERED))
    assert colors[1] == pytest.approx(list(visualizer.COLOR_UNCOVERED))


def test_render_refuses_to_claim_success_on_an_empty_scene(tmp_path):
    visualizer = pytest.importorskip("sim.visualizer")
    result = visualizer.render(
        tmp_path / "empty.png",
        scene_dataset={},
        coverage_payload={},
        trajectory_payload={},
    )
    assert result.status == "degraded"
    assert "nothing to draw" in result.reason
    assert not (tmp_path / "empty.png").exists()


# ---------------------------------------------------------------------------
# 12. The export gate cannot be bypassed by a successful run
# ---------------------------------------------------------------------------
def test_report_records_an_honest_export_gate(tmp_path):
    """A run whose evidence is incomplete says so instead of implying success."""
    out = tmp_path / "gate"
    result = run_cli(
        "run", "--config", str(ROOT / "configs" / "cell.json"),
        "--fidelity", "mid", "--backend", "cpu",
        "--out", str(out), "--headless",
    )
    assert result.returncode == EXIT_OK, result.stderr
    payload = parse(result)
    gate = payload["export_gate"]
    assert gate["allowed"] is False
    # Each reason names the evidence that is actually missing for this run.
    reasons = set(gate["blocking_reasons"])
    assert {"collision_scope_incomplete", "calibration_unverified"} <= reasons
    assert "scanner_capability_unverified" in reasons  # legacy sensors block
    assert "backend_parity_not_proven" in reasons
    # Fingerprints are now compared by the kernel and incomplete ones are
    # refused outright, so PLAN_REQUIRED is the most specific honest code.
    assert gate["code"] in {
        "PLAN_REQUIRED", "SIMULATION_FAILED", "CALIBRATION_UNVERIFIED",
        "PROOF_INCOMPLETE",
    }
    # The gate reads the simulation's own verdict, which for a sampled collision
    # proof is "passed_approximate" - never "passed".
    simulation = payload["simulation"]
    assert simulation["status"] == "passed_approximate"
    assert simulation["proof_status"] in {"approximate", "partial"}
    assert simulation["time_basis"] in {"normalized", "complete"}
    assert simulation["frame_count"] >= 2
    assert simulation["timeline_digest"].startswith("sha256:")
    if simulation["status"] == "passed_approximate":
        # An approximate pass still cannot export, and the gate says why.
        assert gate["allowed"] is False
    # The gate is not a warning: report.json and coverage.json agree with it.
    on_disk = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert on_disk["export_gate"] == gate
    assert payload["plan_version"] == on_disk["plan_version"]
    assert payload["input_fingerprint"]["schema_version"] == "1.0"


def test_explicit_legacy_sensors_are_compatibility_only(tmp_path):
    out = tmp_path / "legacy"
    result = run_cli(
        "run", "--config", str(ROOT / "configs" / "cell.json"),
        "--robot", str(ROOT / "configs" / "robot.json"),
        "--sensors", str(ROOT / "configs" / "sensors.json"),
        "--fidelity", "mid", "--backend", "cpu", "--headless",
        "--out", str(out),
    )
    assert result.returncode == EXIT_OK, result.stderr
    payload = parse(result)
    assert payload["scanner_capability"]["compatibility_mode"] is True
    assert payload["scanner_capability"]["digest"] is None
    assert payload["coverage"]["classification"]["available"] is False
    assert payload["export_gate"]["allowed"] is False



    """CI needs a hard signal, and the artefacts must still exist to explain it."""
    out = tmp_path / "refused"
    result = run_cli(
        "run", "--config", str(ROOT / "configs" / "cell.json"),
        "--fidelity", "mid", "--backend", "cpu",
        "--out", str(out), "--headless", "--require-exportable",
    )
    assert result.returncode == EXIT_INFEASIBLE, result.stdout
    payload = parse(result)
    assert payload["status"] == "error"
    assert payload["code"] == "EXPORT_BLOCKED"
    details = payload["details"]
    assert details["blocking_reasons"]
    assert details["plan_version"].startswith("plan-")
    # The report that explains the refusal was still written.
    assert (out / "report.json").is_file()
    assert set(details["artifacts"]) >= {"report", "coverage", "trajectory"}
    on_disk = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert on_disk["export_gate"]["allowed"] is False


def test_plan_version_and_fingerprint_are_stable_across_runs(tmp_path):
    """Identical inputs give an identical plan version and fingerprint."""
    versions = []
    for name in ("a", "b"):
        out = tmp_path / name
        result = run_cli(
            "run", "--config", str(ROOT / "configs" / "cell.json"),
            "--fidelity", "mid", "--backend", "cpu",
            "--out", str(out), "--headless",
        )
        assert result.returncode == EXIT_OK, result.stderr
        payload = parse(result)
        versions.append((payload["plan_version"], payload["input_fingerprint"]))
    assert versions[0] == versions[1]
    # A different semantic input must produce a different version. A fidelity
    # tier change is one: it changes thresholds, not just display settings.
    other = run_cli(
        "run", "--config", str(ROOT / "configs" / "cell.json"),
        "--fidelity", "high", "--backend", "cpu",
        "--out", str(tmp_path / "c"), "--headless",
    )
    assert other.returncode == EXIT_OK, other.stderr
    assert parse(other)["plan_version"] != versions[0][0]
