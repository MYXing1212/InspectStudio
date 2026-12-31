# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline command line interface.

Implements the declarative contract in ``docs/design/02`` §2.3 and the T05
acceptance items in ``docs/design/01`` §7:

    python -m inspect_studio.cli run \\
      --config configs/cell.json --robot configs/robot.json \\
      --sensors configs/sensors.json --fidelity mid --backend cpu \\
      --verify-cuda --out results/

One command completes the whole chain
``config -> scene -> visibility pruning -> coverage -> planning -> collision ->
export/visualize``.

Output discipline
-----------------
* **stdout carries exactly one JSON document** (the report on success, the
  structured error on failure), so the CLI is pipeable into ``jq``.
* **stderr carries human logs**, including the single planning summary line that
  ``docs/design/01`` §9.6 asks for. Logs never enter the report.
* Artefacts are written only under ``--out``; nothing else is touched.

Exit codes (distinct on purpose, see :func:`exit_code_for`)
-----------------------------------------------------------
===  ============================================================
  0  success
  2  parameter / configuration error (``CONFIG_INVALID``,
     ``CONFIG_INCOMPLETE``, ``VERSION_UNSUPPORTED``, ``TEMPLATE_*``,
     ``TARGET_INVALID``, ``CALIBRATION_UNVERIFIED``)
  3  the scenario is infeasible or a gate refused to deliver
     (coverage shortfall, collision, unreachable IK, nothing visible,
     ``PROOF_INCOMPLETE``, ``SIMULATION_FAILED``, ``EXPORT_BLOCKED``,
     ``PLAN_STALE``/``PLAN_REQUIRED``)
  4  backend failure (``--backend cuda`` without a CUDA build,
     ``GPU_OUT_OF_MEMORY``, ``GPU_TIMEOUT``, ``BACKEND_PARITY_FAILED``)
  5  internal error (``INTERNAL``, ``DETERMINISM_VIOLATION``)
===  ============================================================

"参数错误" and "不可行" are deliberately different codes: a typo in a config
file must never look like an unsatisfiable coverage requirement.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import inspect_core as core

from . import __version__
from . import agent as agent_contract
from . import scanner_templates
from . import simulation as simulation_pipeline
from .config import (
    FIDELITY_LEVELS,
    SENSOR_TYPES,
    ConfigError,
    LoadedConfig,
    default_config_dir,
    load_config,
)
from .fingerprint import fingerprint_from_run, plan_version_for
from .report import (
    PlanningOutcome,
    _coverage_threshold,
    build_report,
    dumps,
    write_artifacts,
)
from .object_axis_plan import (
    _is_carried_obstacle,
    has_object_axes,
    minimum_enclosing_circle_center,
    plan_object_axes,
)
from .policies import collect_transitions, make_policy
from .scenario import (
    Scenario,
    _joint_limits,
    build_fidelity_profile,
    build_scenario,
    format_part_offset_option,
    probe_kernel_params,
    suggested_workpiece_translation,
)

__all__ = [
    "EXIT_BACKEND",
    "EXIT_CONFIG",
    "EXIT_INFEASIBLE",
    "EXIT_INTERNAL",
    "EXIT_OK",
    "CliError",
    "build_parser",
    "exit_code_for",
    "main",
]

EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_INFEASIBLE = 3
EXIT_BACKEND = 4
EXIT_INTERNAL = 5

#: Codes that mean "the request was well formed but the scenario cannot be
#: satisfied". Kept in one place so the exit-code mapping cannot drift.
INFEASIBLE_CODES = frozenset(
    {
        "COVERAGE_SHORTFALL",
        "COLLISION_DETECTED",
        "VISIBILITY_FAIL",
        "IK_UNREACHABLE",
        "INFEASIBLE",
        "PLANNING_TIMEOUT",
        # GPU-first scanner design §10.5: a gate refused to deliver a result.
        # The request was well formed; the evidence is not sufficient.
        "PROOF_INCOMPLETE",
        "SIMULATION_FAILED",
        "EXPORT_BLOCKED",
        "PLAN_STALE",
        "PLAN_REQUIRED",
    }
)

#: Design §10.5: the user can fix these by correcting an input; they must
#: never be reported as "infeasible".
CONFIG_CODES = frozenset(
    {
        "CONFIG_INVALID",
        "CONFIG_INCOMPLETE",
        "VERSION_UNSUPPORTED",
        "TEMPLATE_CONFLICT",
        "TEMPLATE_IO_ERROR",
        "TARGET_INVALID",
        "CALIBRATION_UNVERIFIED",
    }
)

#: Design §10.5: the compute backend failed, the scenario is not at fault.
BACKEND_CODES = frozenset(
    {
        "BACKEND_MISMATCH",
        "GPU_OUT_OF_MEMORY",
        "GPU_TIMEOUT",
        "BACKEND_PARITY_FAILED",
    }
)

#: Design §10.5: a development/system error that must never be downgraded
#: to "feasible" by retrying.
INTERNAL_CODES = frozenset({"INTERNAL", "DETERMINISM_VIOLATION"})

_LOG_PREFIX = "[inspect_studio.cli]"

#: Mapping from fidelity tier to the collision mode used for segment validation
#: (contract §3: low→fast, mid→balanced, high→precise).
_FIDELITY_COLLISION_MODE = {"low": "FAST", "mid": "BALANCED", "high": "PRECISE"}


class CliError(RuntimeError):
    """A CLI-level failure carrying an ``ErrorCode``-compatible name."""

    def __init__(self, code: str, message: str, details: Optional[Mapping[str, Any]] = None):
        super().__init__(message)
        self.code = code
        self.message = str(message)
        self.details: Dict[str, Any] = dict(details or {})


class _PlanningDeadline:
    """Shared monotonic budget for Python stages and sliced planning."""

    def __init__(self, max_seconds: Optional[float]) -> None:
        self.max_seconds = max_seconds
        self.started = time.monotonic()
        self.deadline = (
            self.started + max_seconds if max_seconds is not None else None
        )

    def remaining_s(self) -> float:
        if self.deadline is None:
            return 0.0
        return max(0.0, self.deadline - time.monotonic())

    def check(self, stage: str) -> None:
        if self.deadline is None or time.monotonic() <= self.deadline:
            return
        raise CliError(
            "PLANNING_TIMEOUT",
            "planning deadline exceeded",
            {
                "stage": stage,
                "max_planning_time_s": self.max_seconds,
                "remaining_s": 0.0,
                "partial_result_discarded": True,
            },
        )


# ---------------------------------------------------------------------------
# Exit codes and emitters
# ---------------------------------------------------------------------------
def exit_code_for(code: str) -> int:
    """Maps an ``ErrorCode`` name to the CLI exit code.

    Args:
        code: One of the C++ ``ErrorCode`` names (or the CLI-level
            ``INFEASIBLE``).

    Returns:
        The process exit code; see the module docstring for the table.
    """
    if code in CONFIG_CODES:
        return EXIT_CONFIG
    if code in INFEASIBLE_CODES:
        return EXIT_INFEASIBLE
    if code in BACKEND_CODES:
        return EXIT_BACKEND
    return EXIT_INTERNAL


def _emit(payload: Mapping[str, Any]) -> None:
    """Writes one canonical JSON document to stdout.

    Once a visualization has been rendered, Open3D's Filament engine owns file
    descriptor 1 and prints a multi-line banner there at process exit (it cannot
    be silenced through ``set_verbosity_level`` and destroying the renderer does
    not destroy the engine). :func:`_protect_stdout` therefore diverts fd 1 to
    stderr and keeps a duplicate of the original stdout, which this function
    writes to directly. stdout stays exactly one parseable JSON document in every
    code path.
    """
    text = dumps(payload)
    if _STDOUT_FD is not None:
        os.write(_STDOUT_FD, text.encode("utf-8"))
        return
    sys.stdout.write(text)
    sys.stdout.flush()


#: Duplicate of the original stdout, set by :func:`_protect_stdout`.
_STDOUT_FD: Optional[int] = None


def _protect_stdout() -> None:
    """Diverts file descriptor 1 to stderr, keeping JSON on the saved duplicate.

    Called immediately before the first Open3D render in a process. The diversion
    is intentionally process-wide and never undone: undoing it would hand fd 1
    back to Filament's exit-time banner, which is the whole problem. In-process
    callers that trigger a render should therefore capture the CLI through a
    subprocess (the test suite does exactly that).
    """
    global _STDOUT_FD
    if _STDOUT_FD is not None:
        return
    try:
        saved = os.dup(1)
    except OSError:  # pragma: no cover - exotic platform
        _STDOUT_FD = None
        return
    try:
        os.dup2(2, 1)
    except OSError:  # pragma: no cover - exotic platform
        os.close(saved)
        _STDOUT_FD = None
        return
    _STDOUT_FD = saved


def _log(message: str) -> None:
    """Writes a human log line to stderr."""
    sys.stderr.write(f"{_LOG_PREFIX} {message}\n")
    sys.stderr.flush()


def _emit_error(code: str, message: str, details: Optional[Mapping[str, Any]] = None) -> int:
    """Emits the structured error document and returns the matching exit code."""
    _emit(
        {
            "status": "error",
            "code": code,
            "message": str(message),
            "details": dict(details or {}),
        }
    )
    return exit_code_for(code)


def _core_error_payload(exc: BaseException) -> Tuple[str, str, Dict[str, Any]]:
    """Unwraps a ``inspect_core.InspectRuntimeError`` into ``(code, message, details)``.

    The C++ side raises with ``args[0] == {code, message, details}`` where
    ``details`` is a JSON *string*; this normalises that into a dictionary so the
    CLI emits a single error shape for both layers.
    """
    payload: Mapping[str, Any] = {}
    if exc.args and isinstance(exc.args[0], Mapping):
        payload = exc.args[0]
    code = str(payload.get("code", "INTERNAL"))
    message = str(payload.get("message", str(exc)))
    raw_details = payload.get("details", {})
    details: Dict[str, Any] = {}
    if isinstance(raw_details, Mapping):
        details = dict(raw_details)
    elif isinstance(raw_details, str) and raw_details:
        try:
            parsed = json.loads(raw_details)
        except json.JSONDecodeError:
            details = {"raw": raw_details}
        else:
            details = parsed if isinstance(parsed, Mapping) else {"raw": parsed}
    return code, message, details


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
def _add_config_arguments(parser: argparse.ArgumentParser) -> None:
    """Adds the configuration flags shared by every subcommand."""
    parser.add_argument(
        "--config",
        default=None,
        metavar="PATH",
        help="cell configuration path (default: <configs>/cell.json)",
    )
    parser.add_argument(
        "--robot",
        default=None,
        metavar="PATH",
        help="robot configuration path (default: robot.json next to --config)",
    )
    parser.add_argument(
        "--sensors",
        default=None,
        metavar="PATH",
        help="sensor configuration path (default: sensors.json next to --config)",
    )
    parser.add_argument(
        "--scanner-template",
        dest="scanner_template",
        default=None,
        metavar="PATH",
        help="schema-2 Scanner capability template; when omitted, a shipped "
        "preset is selected only if --sensors is not explicitly supplied",
    )
    parser.add_argument(
        "--fidelity-file",
        dest="fidelity_file",
        default=None,
        metavar="PATH",
        help="fidelity configuration path (default: fidelity.json next to --config)",
    )
    parser.add_argument(
        "--fidelity",
        choices=list(FIDELITY_LEVELS),
        default=None,
        help="fidelity tier (default: fidelity.default_level)",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=None,
        metavar="ROOT.PATH=VALUE",
        help="override one parameter, e.g. --set cell.scene.candidate_pose_count=8 "
        "(repeatable; ROOT is one of cell|robot|sensors|fidelity)",
    )


class _UsageError(Exception):
    """Bad command-line usage, reported as ``CONFIG_INVALID`` instead of exiting."""


class _JsonArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that routes usage errors into the JSON error envelope.

    Stock ``argparse`` prints usage to stderr and calls ``sys.exit(2)``, which
    bypasses this module's contract that stdout carries exactly one structured
    error document. Raising instead lets ``main`` emit ``CONFIG_INVALID``.
    ``--help`` / ``--version`` still exit normally, since those go through
    ``exit()`` on purpose.
    """

    def error(self, message: str) -> None:  # pragma: no cover - argparse hook
        raise _UsageError(message)


def build_parser() -> argparse.ArgumentParser:
    """Builds the argument parser for all subcommands."""
    parser = _JsonArgumentParser(
        prog="inspect-studio",
        description="InspectStudio offline planner: config -> scene -> visibility "
        "-> coverage -> planning -> collision -> export.",
    )
    parser.add_argument("--version", action="version", version=f"inspect-studio {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser(
        "run",
        help="run the complete planning loop and emit a structured report",
        description="Runs the full T05 loop and prints the report as JSON.",
    )
    _add_config_arguments(run)
    run.add_argument(
        "--backend",
        choices=["cpu", "cuda"],
        default="cpu",
        help="compute backend (default: cpu)",
    )
    run.add_argument(
        "--verify-cuda",
        dest="verify_cuda",
        action="store_true",
        help="run the CPU/CUDA parity probe; skipped gracefully without a GPU",
    )
    run.add_argument(
        "--sensor",
        choices=list(SENSOR_TYPES),
        default=None,
        help="structured-light type (default: sensors.active_sensor)",
    )
    run.add_argument(
        "--target-coverage",
        dest="target_coverage",
        type=float,
        default=1.0,
        metavar="X",
        help=(
            "planner coverage target in (0, 1] (default: 1.0). The "
            "simulation/export gate still checks the detection target's "
            "tolerance.coverage_threshold from --target-spec"
        ),
    )
    run.add_argument(
        "--target-spec",
        dest="target_spec",
        default=None,
        metavar="PATH",
        help="JSON file describing detection targets via the three D5 adapters "
        "(cad_face / point_cloud_region / parametric_feature). Omit to use the "
        "reference 3x3 grid.",
    )
    run.add_argument(
        "--policy",
        choices=["rule", "rl"],
        default="rule",
        help="station-selection policy (default: rule; rl uses linear Q weights)",
    )
    run.add_argument(
        "--policy-weights",
        dest="policy_weights",
        default=None,
        metavar="PATH",
        help="JSON weights for --policy rl (default: rule-equivalent baseline)",
    )
    run.add_argument(
        "--record-transitions",
        dest="record_transitions",
        action="store_true",
        help="with --policy rl, export transitions.json for offline training",
    )
    run.add_argument(
        "--time-law",
        choices=["off", "trapezoidal", "scurve"],
        default="off",
        help="offline time-law estimate (default: off; no report key)",
    )
    run.add_argument(
        "--time-law-assume",
        dest="time_law_assume",
        action="store_true",
        help="with --time-law, use explicit simulation assumptions for null limits",
    )
    run.add_argument(
        "--require-exportable",
        dest="require_exportable",
        action="store_true",
        help="treat a refused export gate as a hard failure (EXPORT_BLOCKED, "
        "exit 3). Artefacts are still written: report.json explains exactly "
        "which evidence was missing. Without this flag the run reports the "
        "gate verdict but exits 0, so a diagnostic run stays possible.",
    )
    run.add_argument(
        "--out",
        default=None,
        metavar="DIR",
        help="write report.json / trajectory.json / coverage.json / "
        "uncovered_points.json / timing.json / summary.md into DIR",
    )
    run.add_argument(
        "--headless",
        action="store_true",
        help="never open a window: export PNG/PLY only",
    )
    run.add_argument(
        "--visualize",
        action="store_true",
        help="open an interactive window after planning (ignored with --headless)",
    )
    run.add_argument(
        "--studio",
        action="store_true",
        help="open the ribbon Studio workspace (takes precedence over --visualize); "
        "opens with NO plan -- the operator starts planning from the ribbon",
    )
    run.add_argument(
        "--plan-on-start",
        action="store_true",
        help="with --studio, keep the legacy behaviour of planning before the "
        "workspace opens (scripted runs only; the interactive default is no plan)",
    )
    run.add_argument(
        "--urdf",
        default=None,
        metavar="PATH",
        help="URDF robot model. Planning uses the same URDF joints/axes as "
        "the 3D arm (target-oriented candidates are added); --studio also "
        "loads it into the workspace",
    )
    run.add_argument(
        "--part",
        default=None,
        metavar="PATH",
        help="workpiece mesh for this run (STL/PLY/OBJ/STEP/IGES). With "
        "--studio it is loaded into the 3D view and planned on F5 (with "
        "--target-spec when given, else default targets on its upward faces); "
        "without --studio the mesh becomes cell.scene.workpiece_mesh_path, so a "
        "headless run plans on the real part and requires --target-spec (the "
        "reference 3x3 grid belongs to the stand-in box)",
    )
    run.add_argument(
        "--part-offset",
        dest="part_offset",
        default=None,
        metavar="X,Y,Z",
        help="rigid millimetre translation applied to the workpiece mesh "
        "(sets cell.scene.workpiece_translation_mm); CAD fixtures modelled "
        "around their own origin usually need e.g. 320,-130,0 to sit on the "
        "workcell plate",
    )
    run.add_argument(
        "--plan-video",
        dest="plan_video",
        default=None,
        metavar="PATH",
        help="render the planning result timeline to an animated GIF (or MP4 "
        "when ffmpeg is installed) at PATH",
    )
    run.add_argument(
        "--video-fps",
        dest="video_fps",
        type=float,
        default=8.0,
        help="frame rate for --plan-video (default: 8)",
    )
    run.add_argument(
        "--views",
        nargs="*",
        default=[],
        choices=[
            "tracker_left",
            "tracker_right",
            "scanner_camera",
            "scanner_pointcloud",
        ],
        help="preview windows to open at startup (requires --studio)",
    )
    run.add_argument(
        "--screenshot",
        default=None,
        metavar="PATH",
        help="offscreen PNG output path (implies offscreen rendering)",
    )
    run.add_argument("--width", type=int, default=1280, help="image width in pixels")
    run.add_argument("--height", type=int, default=800, help="image height in pixels")

    validate = subparsers.add_parser(
        "validate",
        help="validate the configuration and print its provenance",
        description="Loads and structurally validates the four configuration "
        "documents without planning.",
    )
    _add_config_arguments(validate)

    replay = subparsers.add_parser(
        "replay",
        help="load an exported plan bundle, verify it and replay its video",
        description="Re-imports plan_bundle.json, verifies the digest and "
        "internal consistency (station counts, timeline frames, report vs "
        "payload trajectory) and optionally re-renders or plays its animation.",
    )
    replay.add_argument(
        "--input",
        required=True,
        metavar="PATH",
        help="plan_bundle.json (or the directory containing it)",
    )
    replay.add_argument(
        "--out",
        default=None,
        metavar="DIR",
        help="write reconstructed trajectory/coverage/timeline/replay summary into DIR",
    )
    replay.add_argument(
        "--video",
        default=None,
        metavar="PATH",
        help="render the re-imported plan timeline to an animated GIF at PATH",
    )
    replay.add_argument(
        "--play",
        action="store_true",
        help="play the video (requires --video or an existing plan_preview.gif "
        "next to the bundle)",
    )
    replay.add_argument("--fps", type=float, default=8.0, help="video frame rate (default: 8)")
    replay.add_argument("--width", type=int, default=960, help="video width in pixels")
    replay.add_argument("--height", type=int, default=600, help="video height in pixels")
    replay.add_argument(
        "--part-offset",
        dest="part_offset",
        default=None,
        metavar="X,Y,Z",
        help="override the workpiece absolute translation on replay "
        "(replaces the translation stored in the bundle; diagnostic aid)",
    )

    schema = subparsers.add_parser(
        "schema",
        help="print the Agent / MCP tool contract",
        description="Prints the JSON schema of the Agent tools reserved by "
        "decision D12 (or the MCP / OpenAI / Anthropic adapter shapes); the "
        "command only reports the contract, it does not execute any tool.",
    )
    schema.add_argument(
        "--format",
        choices=["agent", "openai", "anthropic", "mcp"],
        default="agent",
        help="contract shape to print (default: agent, the frozen D12 schema)",
    )

    mcp = subparsers.add_parser(
        "mcp",
        help="serve the Agent / MCP tool contract over stdio",
        description="Starts the Model Context Protocol stdio server "
        "(newline-delimited JSON-RPC 2.0). The same server can be launched "
        "with `python -m inspect_studio.mcp_server`.",
    )
    mcp.add_argument(
        "--work-dir",
        dest="work_dir",
        default=None,
        metavar="DIR",
        help="directory for generated target specs and run artefacts "
        "(default: a private temporary directory)",
    )

    calibrate = subparsers.add_parser(
        "calibrate",
        help="solve hand-eye calibration from paired robot / target poses",
        description="Solves AX=XB (eye-in-hand) or Procrustes (eye-to-hand) "
        "and emits the transform together with verification diagnostics "
        "and a config backfill patch.",
    )
    calibrate.add_argument(
        "--samples", required=True, metavar="PATH",
        help="JSON with {'convention': ..., 'samples': [{robot_pose, "
        "target_pose_in_camera}, ...]}",
    )
    calibrate.add_argument(
        "--convention", choices=["eye_in_hand", "eye_to_hand"], default=None,
        help="overrides the convention stored in the sample file",
    )
    calibrate.add_argument(
        "--exclude", type=int, nargs="*", default=(), metavar="IDX",
        help="sample indices to drop before solving",
    )
    calibrate.add_argument(
        "--no-outlier-filter", action="store_true",
        help="keep all samples even when the verification residual flags outliers",
    )
    calibrate.add_argument("--out", default=None, metavar="PATH", help="write the JSON result to a file")

    quality = subparsers.add_parser(
        "quality",
        help="estimate effective coverage from measured sensor return",
        description="Fits a compact distance/incidence/intensity dropout model "
        "and reports area-weighted effective coverage next to geometric coverage.",
    )
    quality.add_argument(
        "--samples", required=True, metavar="PATH",
        help="JSON with a samples array of {distance_mm, incidence_deg, "
        "intensity, valid, area_mm2}",
    )
    quality.add_argument(
        "--no-fit", action="store_true",
        help="use the conservative built-in prior instead of fitting the samples",
    )
    quality.add_argument("--out", default=None, metavar="PATH", help="write the JSON result to a file")

    scanner = subparsers.add_parser(
        "scanner-template",
        help="manage schema-2 Scanner capability templates",
        description="Create, edit, copy, save, import, export, and list the "
        "audited Scanner template library.",
    )
    scanner_sub = scanner.add_subparsers(dest="scanner_action", required=True)
    scanner_list = scanner_sub.add_parser("list", help="list the template library")
    scanner_list.add_argument("--directory", default=None, metavar="PATH")
    scanner_new = scanner_sub.add_parser("new", help="create a draft or preset copy")
    scanner_new.add_argument("--base-preset", default=None)
    scanner_new.add_argument("--template-id", default=None)
    scanner_new.add_argument("--sensor-type", choices=list(SENSOR_TYPES), default=None)
    scanner_new.add_argument("--out", required=True, metavar="PATH")
    scanner_copy = scanner_sub.add_parser("copy", help="copy an existing template")
    scanner_copy.add_argument("--source", required=True, metavar="PATH")
    scanner_copy.add_argument("--new-id", required=True)
    scanner_copy.add_argument("--out", required=True, metavar="PATH")
    scanner_edit = scanner_sub.add_parser("edit", help="apply a JSON patch object")
    scanner_edit.add_argument("--source", required=True, metavar="PATH")
    scanner_edit.add_argument("--patch", required=True, metavar="PATH")
    scanner_edit.add_argument("--actor", default="user")
    scanner_edit.add_argument("--out", required=True, metavar="PATH")
    scanner_import = scanner_sub.add_parser("import", help="import and normalize a template")
    scanner_import.add_argument("--source", required=True, metavar="PATH")
    scanner_import.add_argument("--sensor-key", default=None)
    scanner_import.add_argument("--out", required=True, metavar="PATH")
    scanner_export = scanner_sub.add_parser("export", help="export a stored template")
    scanner_export.add_argument("--source", required=True, metavar="PATH")
    scanner_export.add_argument("--out", required=True, metavar="PATH")
    scanner_save = scanner_sub.add_parser("save", help="save into a template library")
    scanner_save.add_argument("--source", required=True, metavar="PATH")
    scanner_save.add_argument("--directory", required=True, metavar="PATH")
    scanner_save.add_argument("--overwrite", action="store_true")
    scanner_save.add_argument(
        "--force", action="store_true",
        help="with --overwrite, also accept a template edited from a different source file "
             "(re-baselines the stale-source guard; validation is never skipped)",
    )

    return parser


# ---------------------------------------------------------------------------
# Configuration resolution
# ---------------------------------------------------------------------------
def _resolve_paths(args: argparse.Namespace) -> Tuple[Path, Dict[str, Path]]:
    """Resolves the four config file paths from the CLI flags.

    ``--config`` anchors the directory; ``--robot``/``--sensors``/
    ``--fidelity-file`` may point anywhere. Defaults are siblings of
    ``--config`` so the documented single-flag invocation works.

    Args:
        args: Parsed arguments.

    Returns:
        ``(directory, {root: path})``.
    """
    default_dir = default_config_dir()
    cell_path = Path(args.config) if args.config else default_dir / "cell.json"
    directory = cell_path.parent
    paths: Dict[str, Path] = {"cell": cell_path}
    overrides = {
        "robot": args.robot,
        "sensors": args.sensors,
        "fidelity": args.fidelity_file,
    }
    for root, value in overrides.items():
        paths[root] = Path(value) if value else directory / f"{root}.json"
    return directory, paths


#: Mesh extensions ``--part`` accepts, mapped onto the ``scene.workpiece_format``
#: enum. Two extensions map to one value on purpose (``.STP``/``.STEP``,
#: ``.IGS``/``.IGES``): the format field describes the container, not the suffix.
_PART_FORMATS: Dict[str, str] = {
    ".STL": "STL",
    ".PLY": "PLY",
    ".OBJ": "OBJ",
    ".STEP": "STEP",
    ".STP": "STEP",
    ".IGES": "IGES",
    ".IGS": "IGES",
}


def _parse_part_offset(raw: Any) -> List[float]:
    """Parses ``X,Y,Z`` (millimetres) into a validated 3-vector."""
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        values = [float(item) for item in raw]
    else:
        parts = [chunk.strip() for chunk in str(raw or "").split(",")]
        if len(parts) != 3:
            raise CliError(
                "CONFIG_INVALID",
                f"--part-offset expects X,Y,Z in millimetres, got {raw!r}",
                {"field": "--part-offset", "value": str(raw)},
            )
        try:
            values = [float(chunk) for chunk in parts]
        except ValueError as exc:
            raise CliError(
                "CONFIG_INVALID",
                f"--part-offset expects three numbers, got {raw!r}",
                {"field": "--part-offset", "value": str(raw)},
            ) from exc
    if not all(math.isfinite(value) for value in values):
        raise CliError(
            "CONFIG_INVALID",
            f"--part-offset must be finite, got {raw!r}",
            {"field": "--part-offset", "value": str(raw)},
        )
    return values


def _override_workpiece_translation(
    payload: Dict[str, Any], offset: Sequence[float]
) -> List[float]:
    """Sets a bundle workpiece's absolute translation without double-shifting.

    A bundle carries geometry that was already translated when it was planned.
    Adding a new ``--part-offset`` blindly stacked the offsets (replaying a
    part exported at 320,-130,36 with the same flag moved it to 640,-260,72).
    Replay therefore treats the option as an *override*: subtract the recorded
    previous translation and apply the requested one, making repeated calls
    idempotent.
    """
    target = [float(value) for value in offset]
    dataset = payload.get("scene_dataset")
    if not isinstance(dataset, dict):
        return target
    workpiece = dataset.get("workpiece")
    if not isinstance(workpiece, dict):
        return target
    previous_raw = workpiece.get("translation_mm")
    previous = [0.0, 0.0, 0.0]
    if isinstance(previous_raw, (list, tuple)) and len(previous_raw) == 3:
        try:
            previous = [float(value) for value in previous_raw]
        except (TypeError, ValueError):
            previous = [0.0, 0.0, 0.0]
    delta = [target[index] - previous[index] for index in range(3)]
    vertices = workpiece.get("vertices")
    if isinstance(vertices, list) and any(abs(value) > 1e-12 for value in delta):
        dx, dy, dz = delta
        workpiece["vertices"] = [
            [coord[0] + dx, coord[1] + dy, coord[2] + dz]
            for coord in vertices
            if isinstance(coord, (list, tuple)) and len(coord) >= 3
        ]
    workpiece["translation_mm"] = list(target)
    return list(target)


def _apply_part_as_workpiece(args: argparse.Namespace) -> None:
    """Routes ``--part`` into the planner when the run is not a Studio session.

    ``--part`` was wired only into the Studio 3D view, so
    ``run --part housing.stl --headless`` accepted the flag, ignored it and
    produced a report about the reference box -- the operator's own part never
    entered the pipeline, and nothing in the output said so. The planner reads
    ``cell.scene.workpiece_mesh_path``, so the flag becomes an override of that
    field (and of ``workpiece_format``) and the report's ``config`` section
    records it like any other override.

    Interactive Studio sessions without ``--plan-on-start`` are not routed
    here: the workbench opens with no plan, and F5 routes the part that is
    *currently imported* (with its on-screen placement) through
    :func:`_route_studio_part` instead.  With ``--plan-on-start`` the initial
    plan runs through :func:`_plan_core` immediately, so ``--part`` must be
    routed here too or the plan would target the stand-in box while the Studio
    shows the imported part.

    Args:
        args: Parsed CLI namespace; mutated in place.

    Raises:
        CliError: ``FILE_MISSING`` when the path does not exist,
            ``CONFIG_INVALID`` when the extension is not a supported mesh.
    """
    offset_raw = getattr(args, "part_offset", None)
    if offset_raw not in (None, ""):
        offset = _parse_part_offset(offset_raw)
        overrides = list(args.overrides or ())
        overrides.append(
            f"cell.scene.workpiece_translation_mm={json.dumps(offset)}"
        )
        args.overrides = overrides
        args.plan_part_offset = offset
        _log(f"--part-offset applied to workpiece mesh: {offset}")
    raw = str(getattr(args, "part", None) or "").strip()
    if not raw:
        return
    if (
        getattr(args, "studio", False)
        and not args.headless
        and not getattr(args, "plan_on_start", False)
    ):
        return
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path)
    if not path.is_file():
        raise CliError(
            "FILE_MISSING",
            f"--part file does not exist: {path}",
            {"field": "--part", "path": str(path)},
        )
    suffix = path.suffix.upper()
    if suffix not in _PART_FORMATS:
        raise CliError(
            "CONFIG_INVALID",
            f"unsupported --part format {suffix or '(none)'}: expected one of "
            f"{', '.join(sorted(_PART_FORMATS))}",
            {"field": "--part", "path": str(path)},
        )
    overrides = list(args.overrides or ())
    overrides.append(f"cell.scene.workpiece_mesh_path={path.as_posix()}")
    overrides.append(f"cell.scene.workpiece_format={_PART_FORMATS[suffix]}")
    args.overrides = overrides
    _log(f"--part routed to cell.scene.workpiece_mesh_path: {path}")


def _load(args: argparse.Namespace) -> LoadedConfig:
    """Loads and validates the configuration described by ``args``."""
    directory, paths = _resolve_paths(args)
    return load_config(
        directory,
        paths=paths,
        overrides=tuple(args.overrides or ()),
        fidelity_level=args.fidelity,
    )


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------
def _resolve_backend(name: str) -> str:
    """Validates that the requested backend exists in this build.

    Args:
        name: ``cpu`` or ``cuda``.

    Returns:
        The backend name.

    Raises:
        CliError: ``BACKEND_MISMATCH`` when a CUDA backend is requested from a
            CPU-only build. Continuing anyway would silently change the numbers
            the report claims, so this is a hard failure.
    """
    if name == "cpu":
        return "cpu"
    build_info = core.build_info()
    # The CUDA bridge currently exposes primitive probes only; no semantic
    # scanner stage is implemented.  Reject explicit requests rather than
    # letting legacy coverage produce CPU values under a CUDA label.
    raise CliError(
        "BACKEND_MISMATCH",
        "semantic Scanner CUDA stages are unavailable; explicit --backend cuda "
        "cannot be honoured until a matching stage kernel runs",
        {
            "requested": name,
            "effective": "none",
            "semantic_stage_available": False,
            "build_info": build_info,
        },
    )


def _evaluator_for(scenario: Scenario, backend: str = "cpu") -> Any:
    """Builds the matching coverage evaluator for the scenario's sensor type."""
    if scenario.sensor_type == "area_structured_light":
        evaluator: Any = core.AreaCoverageEvaluator()
    elif scenario.sensor_type == "multi_line_structured_light":
        evaluator = core.MultiLineCoverageEvaluator()
    else:  # pragma: no cover - resolve_active_sensor already validated this
        raise CliError(
            "CONFIG_INVALID",
            f"no coverage evaluator for sensor type {scenario.sensor_type!r}",
            {"field": "sensors.active_sensor", "value": scenario.sensor_type},
        )
    evaluator.use_backend(backend)
    return evaluator


def _placement_offset_text(values: Sequence[float]) -> str:
    """Formats a translation triple the way ``--part-offset`` expects."""
    parts = []
    for value in values:
        number = round(float(value), 4)
        if abs(number) < 1e-9:
            number = 0.0
        parts.append(f"{number:.4f}".rstrip("0").rstrip("."))
    return ",".join(parts)


def _bounds_distance_to_origin_xy(bounds: Mapping[str, Sequence[float]]) -> float:
    """Shortest horizontal distance from the robot base axis to an AABB."""
    xmin, ymin = float(bounds["min"][0]), float(bounds["min"][1])
    xmax, ymax = float(bounds["max"][0]), float(bounds["max"][1])
    dx = 0.0 if xmin <= 0.0 <= xmax else min(abs(xmin), abs(xmax))
    dy = 0.0 if ymin <= 0.0 <= ymax else min(abs(ymin), abs(ymax))
    return math.hypot(dx, dy)


def _workpiece_bounds(scenario: Any) -> Dict[str, List[float]]:
    """AABB of the placed workpiece mesh, or ``{}`` when unavailable."""
    dataset = getattr(scenario, "dataset", None) or {}
    workpiece = dataset.get("workpiece") if isinstance(dataset, Mapping) else None
    vertices = workpiece.get("vertices") if isinstance(workpiece, Mapping) else None
    if not isinstance(vertices, list) or not vertices:
        return {}
    axes = list(zip(*vertices))
    try:
        return {
            "min": [round(min(float(v) for v in axis), 4) for axis in axes[:3]],
            "max": [round(max(float(v) for v in axis), 4) for axis in axes[:3]],
        }
    except (TypeError, ValueError):
        return {}


def _workpiece_base_clearance(config: LoadedConfig) -> float:
    radii = config.link_radii_mm()
    return max(0.0, (radii[0] if radii else 0.0) + config.safety_margin_mm())


def _workpiece_overlaps_base_keepout(config: LoadedConfig, scenario: Any) -> bool:
    """True when the placed workpiece bounds enter the base keep-out circle."""
    try:
        bounds = _workpiece_bounds(scenario)
        clearance = _workpiece_base_clearance(config)
    except (ConfigError, TypeError, ValueError):
        return False
    if not bounds:
        return False
    return _bounds_distance_to_origin_xy(bounds) < clearance - 1e-9


def _workpiece_placement_hint(
    config: LoadedConfig,
    scenario: Any,
    blocked_segment_indices: Sequence[Any],
) -> Optional[Dict[str, Any]]:
    """Explains workpiece-placement collisions in actionable terms.

    Two cases share one fix (``--part-offset``):

    * ``WORKPIECE_AT_ORIGIN`` – industrial fixtures under ``tests/data`` are
      modelled around their own origin, while the workcell sits in positive
      X/Y; planning the raw mesh blocks every segment.
    * ``WORKPIECE_OVERLAPS_ROBOT_BASE`` – a translated placement can still
      collide when a large part's bounds cover the robot base cylinder (for
      example a 640 mm tray centred at the legacy ``320,-130,36`` anchor).
      The hint then computes a bounds-aware offset that clears the configured
      base radius plus safety margin instead of repeating the same anchor.

    Returns ``None`` when there is no mesh, no blocked segment, or the placed
    part is already clear of the robot base.
    """
    try:
        mesh_path = config.workpiece_mesh_path()
        translation = [float(value) for value in config.workpiece_translation_mm()]
        clearance = _workpiece_base_clearance(config)
    except (ConfigError, TypeError, ValueError):
        return None
    if not mesh_path or len(translation) < 3 or not blocked_segment_indices:
        return None
    translated = any(abs(value) > 1e-12 for value in translation)

    bounds = _workpiece_bounds(scenario)

    if translated:
        if not bounds:
            return None
        if _bounds_distance_to_origin_xy(bounds) >= clearance - 1e-9:
            return None

    if bounds:
        suggested = suggested_workpiece_translation(
            bounds, clearance=clearance, translation=translation
        )
    else:
        suggested = [320.0, -130.0, 36.0]

    option = format_part_offset_option(suggested)
    if translated:
        code = "WORKPIECE_OVERLAPS_ROBOT_BASE"
        message = (
            "the placed workpiece bounds overlap the robot base keep-out zone "
            f"(clearance {_placement_offset_text([clearance])} mm from the base "
            "axis), blocking collision segments. Pass --part-offset X,Y,Z to "
            "shift it clear of the base while keeping it near the detection "
            f"window (suggested placement: {option})."
        )
    else:
        code = "WORKPIECE_AT_ORIGIN"
        message = (
            "the workpiece mesh is used at its CAD origin (translation "
            "[0, 0, 0]); CAD fixtures modelled around their own origin can "
            "overlap the robot base or miss the detection targets and block "
            "the whole trajectory. Pass --part-offset X,Y,Z to place it on "
            f"the workcell plate (suggested placement: {option})."
        )
    return {
        "code": code,
        "message": message,
        "translation_mm": [round(value, 4) for value in translation],
        "suggested_translation_mm": [round(float(value), 4) for value in suggested],
        "bounds_mm": bounds,
        "base_clearance_mm": round(clearance, 4),
        "option": option,
    }


def _infeasibility(
    trajectory: Any,
    visible_count: int,
    candidate_generation: Optional[Mapping[str, Any]] = None,
) -> Tuple[str, str]:
    """Chooses the ``ErrorCode`` that explains why a trajectory is invalid.

    The mapping follows the warning codes the planner itself emits, so the CLI
    never invents a diagnosis:
    ``collision_detected`` → ``COLLISION_DETECTED``,
    ``coverage_shortfall`` → ``COVERAGE_SHORTFALL``,
    ``ik_*`` → ``IK_UNREACHABLE``. An empty visible set is
    ``VISIBILITY_FAIL``; anything unexplained is ``INFEASIBLE``.

    Args:
        trajectory: The planner output (``valid == False``).
        visible_count: Number of candidates that survived visibility pruning.

    Returns:
        ``(code, message)``.
    """
    warnings = [str(item) for item in trajectory.warnings]
    if visible_count == 0:
        generation = candidate_generation or {}
        stats = generation.get("target_oriented_sampling") or {}
        total = generation.get("lattice_count", 0) + generation.get(
            "target_oriented_count", 0
        )
        if stats and not int(stats.get("selected_candidates") or 0):
            return (
                "VISIBILITY_FAIL",
                "URDF target-oriented sampling produced no candidate pose "
                f"(feasible_samples={stats.get('feasible_samples', 0)}, "
                f"coverable_points={stats.get('coverable_points', 0)}); "
                "check sensor/target placement and optical envelope",
            )
        if not total and generation.get("urdf_path"):
            return (
                "VISIBILITY_FAIL",
                "the configured URDF chain produced no candidate pose; "
                "check the URDF, joint limits and target placement",
            )
        return (
            "VISIBILITY_FAIL",
            "no candidate pose passed the Tracker visibility gate; check "
            "tracker_n_min, tracker_min_matched, occlusion and marker layout",
        )
    if any(item.startswith("collision_detected") for item in warnings):
        return (
            "COLLISION_DETECTED",
            "the trajectory contains at least one collision segment",
        )
    if any(item.startswith("ik_") for item in warnings):
        return ("IK_UNREACHABLE", "at least one measurement station is unreachable")
    if any(item.startswith("coverage_shortfall") for item in warnings):
        return (
            "COVERAGE_SHORTFALL",
            "the achieved coverage is below the configured threshold",
        )
    return (
        "INFEASIBLE",
        "the planner produced an invalid trajectory",
    )


def _coverage_shortfall_detail(
    coverage_value: float,
    target_coverage: float,
    uncovered_point_ids: Sequence[str],
    total_points: int,
    *,
    limit: int = 12,
) -> str:
    """Formats the human-readable stderr diagnostic for a coverage shortfall.

    The JSON error payload already carries the achieved/target coverage and the
    full uncovered point ids, but stderr only printed the generic error message.
    Listing the short point labels (everything after the last ``:`` of each id)
    lets a terminal operator tune the target spec or coverage threshold without
    opening the artefact directory.
    """
    labels = [str(item).rsplit(":", 1)[-1] or str(item) for item in uncovered_point_ids]
    listed = ", ".join(labels[:limit])
    if len(labels) > limit:
        listed += f" (+{len(labels) - limit} more)"
    text = (
        f"coverage shortfall: achieved {float(coverage_value):.4f} < "
        f"target {float(target_coverage):.4f}; uncovered "
        f"{len(uncovered_point_ids)}/{int(total_points)}"
    )
    return text + (f": {listed}" if listed else "")


def _marker_visibility(
    checker: Any,
    scenario: Scenario,
    waypoints: Sequence[Any],
) -> Dict[str, Any]:
    """Splits the ball-cage markers into visible / invisible for the drawing.

    The split is the union over the *measurement stations actually used*, which
    is what an operator wants to see: "would the Tracker have seen this marker at
    any of my chosen stations?".

    Args:
        checker: The configured ``TrackerVisibilityChecker``.
        scenario: The scenario (for the marker ids).
        waypoints: Trajectory waypoints; only measurement stations are used.

    Returns:
        ``{"visible_ids": [...], "invisible_ids": [...], "station_count": n}``
        with both id lists sorted, so the block is deterministic.
    """
    marker_ids = [str(item) for item in scenario.dataset["markers"]["ids"]]
    visible: set = set()
    station_visibility: List[Dict[str, Any]] = []
    stations = 0
    for waypoint in waypoints:
        if not getattr(waypoint, "is_measurement", True):
            continue
        panel = checker.is_pose_visible(waypoint.sensor_pose, scenario.scene, scenario.profile)
        station_visible = {str(item) for item in panel.visible_marker_ids}
        visible.update(station_visible)
        station_visibility.append(
            {
                "station_index": stations,
                "visible_ids": sorted(station_visible),
                "invisible_ids": [item for item in marker_ids if item not in station_visible],
            }
        )
        stations += 1
    return {
        "visible_ids": sorted(visible),
        "invisible_ids": [item for item in marker_ids if item not in visible],
        "station_count": stations,
        "by_station": station_visibility,
    }


def _load_visualizer() -> Any:
    """Imports ``sim.visualizer`` from the repository root.

    ``sim/`` is not an installed package (it is simulation tooling, not kernel
    code), so an installed wheel cannot ``import sim``. Three escalating
    strategies keep ``python -m inspect_studio.cli`` working from any directory:
    a plain import (repository root on ``sys.path``), a temporary ``sys.path``
    entry for the repository root, and finally a load by file path.

    Returns:
        The imported module.

    Raises:
        CliError: ``INTERNAL`` with the concrete reason when the module cannot be
            loaded at all.
    """
    import importlib
    import importlib.util

    try:
        return importlib.import_module("sim.visualizer")
    except Exception:
        pass

    module_path = Path(__file__).resolve().parents[2] / "sim" / "visualizer.py"
    if not module_path.is_file():
        raise CliError(
            "INTERNAL",
            "sim/visualizer.py is not available; visualization cannot be produced",
            {"expected_path_suffix": "sim/visualizer.py"},
        )

    root = str(module_path.parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
        try:
            return importlib.import_module("sim.visualizer")
        except Exception:
            pass
        finally:
            try:
                sys.path.remove(root)
            except ValueError:  # pragma: no cover - defensive
                pass
        if "sim" in sys.modules and "sim.visualizer" in sys.modules:
            return sys.modules["sim.visualizer"]

    # Last resort: load the file directly. The module must be registered in
    # ``sys.modules`` *before* execution, because ``@dataclass`` resolves
    # ``sys.modules[cls.__module__].__dict__`` while the class body runs.
    spec = importlib.util.spec_from_file_location("inspect_studio_sim_visualizer", module_path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise CliError(
            "INTERNAL", f"cannot load the visualizer module from {module_path.name}"
        )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # pragma: no cover - depends on open3d
        sys.modules.pop(spec.name, None)
        raise CliError(
            "INTERNAL",
            f"visualizer import failed ({type(exc).__name__}: {exc})",
            {"reason": str(exc)},
        ) from exc
    return module


def _render_visualization(
    args: argparse.Namespace,
    scenario: Scenario,
    trajectory: Any,
    coverage: Any,
    marker_visibility: Mapping[str, Any],
    png_path: Optional[Path],
    fidelity_level: str = "mid",
    config: Optional[LoadedConfig] = None,
    motion_timing: Optional[Mapping[str, Any]] = None,
    input_fingerprint: Any = None,
    simulation_context: Any = None,
    scanner_contract: Optional[Mapping[str, Any]] = None,
    native_measurability: Optional[Mapping[str, Any]] = None,
    simulation: Optional[Mapping[str, Any]] = None,
    export_gate: Optional[Mapping[str, Any]] = None,
    plan_diagnostic: Optional[Mapping[str, Any]] = None,
    studio_part_plan: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Produces the visualization block for the report.

    Never raises for a rendering problem: a machine without a GPU driver must
    still get its planning result, with the degradation recorded verbatim.

    Args:
        args: Parsed arguments.
        scenario: The scenario.
        trajectory: Trajectory result.
        coverage: Coverage result.
        marker_visibility: Marker split for the drawing.
        png_path: Destination PNG, or ``None`` for no image.
        fidelity_level: Tier the displayed data was planned with; handed to
            the interactive window so a tier switch starts from the truth.

    Returns:
        The ``visualization`` report block.
    """
    try:
        visualizer = _load_visualizer()
    except CliError as exc:
        _log(f"visualization skipped: {exc.message}")
        return {"status": "unavailable", "reason": exc.message}

    ok, reason = visualizer.available()
    if not ok:
        _log(f"visualization skipped: {reason}")
        return {"status": "unavailable", "reason": reason}

    # From here on Open3D may create its Filament engine, which owns fd 1 for the
    # rest of the process. Divert it before that happens so stdout stays JSON.
    _protect_stdout()

    first_station = trajectory.waypoints[0].q if trajectory.waypoints else None
    link_frames = scenario.link_frames(first_station)
    trajectory_payload = json.loads(trajectory.to_json())
    # Single data source: the renderer reads `per_point_covered` /
    # `per_point_best_quality` straight out of `CoverageReport.to_json()`.
    coverage_payload = json.loads(coverage.to_json())

    if getattr(args, "studio", False) and not args.headless:
        try:
            studio_gui = _load_studio()
        except Exception as exc:
            _log(f"studio workspace unavailable: {type(exc).__name__}: {exc}")
            return {"status": "unavailable", "reason": str(exc)}
        payload = _studio_payload(
            args, config, scenario, trajectory, coverage, marker_visibility,
            fidelity_level, motion_timing, input_fingerprint, simulation_context,
            scanner_contract, native_measurability, simulation, export_gate,
            plan_diagnostic,
        )
        if studio_part_plan is not None:
            payload["studio_part_plan"] = studio_part_plan
        result = studio_gui.run_studio(
            payload,
            on_replan=lambda params: _studio_replan(args, params),
            urdf_path=str(getattr(args, "urdf", None) or ""),
            initial_views=tuple(getattr(args, "views", []) or []),
            part_path=str(getattr(args, "part", None) or ""),
            part_offset=getattr(args, "plan_part_offset", None),
        )
        if result.get("status") != "degraded":
            return result
        _log(f"studio workspace degraded: {result.get('reason')}")

    if args.visualize and not args.headless:
        result = visualizer.render_interactive(
            scene_dataset=scenario.dataset,
            coverage_payload=coverage_payload,
            trajectory_payload=trajectory_payload,
            marker_visibility=marker_visibility,
            link_frames=link_frames,
            station_link_frames=_station_link_frames(scenario, trajectory),
            on_fidelity_change=lambda level: _replan_payload(args, level),
            fidelity_level=fidelity_level,
        )
        if result.status == "rendered":
            return result.to_dict()
        _log(f"interactive view unavailable: {result.reason}")

    if png_path is None:
        return {
            "status": "not_requested",
            "reason": "no --screenshot/--out given and --visualize refused",
        }

    result = visualizer.render(
        png_path,
        scene_dataset=scenario.dataset,
        coverage_payload=coverage_payload,
        trajectory_payload=trajectory_payload,
        marker_visibility=marker_visibility,
        link_frames=link_frames,
        width=args.width,
        height=args.height,
        geometry_dir=str(Path(png_path).parent),
    )
    if result.status != "rendered":
        _log(f"visualization degraded: {result.reason}")
    return result.to_dict()


def _verify_cuda(config: LoadedConfig) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Runs the CPU/CUDA parity probe, tolerating a GPU-less build.

    Args:
        config: The loaded configuration (for the determinism seed).

    Returns:
        ``(payload, skipped_reason)``. ``payload`` is the probe result when it
        actually ran; ``skipped_reason`` explains a graceful skip.
    """
    try:
        payload = json.loads(core.verify_cuda_framework(probe_kernel_params(config)))
    except core.InspectRuntimeError as exc:  # pragma: no cover - defensive
        code, message, _details = _core_error_payload(exc)
        return None, f"{code}: {message}"
    if isinstance(payload, Mapping) and payload.get("ran"):
        return dict(payload), None
    message = "CUDA parity probe did not run in this build"
    if isinstance(payload, Mapping) and payload.get("message"):
        message = str(payload["message"])
    return None, message


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------
def _command_validate(args: argparse.Namespace) -> int:
    """``validate``: load + structurally validate, then print the provenance."""
    config = _load(args)
    sensor_type, sensor_source = config.resolve_active_sensor(None)
    # Optional accessors are validated lazily; ``validate`` is the command whose
    # whole job is to surface malformed configuration, so call them here.
    translation = config.workpiece_translation_mm()
    payload = {
        "status": "ok",
        "schema_version": "0.1",
        "config": config.to_dict(),
        "sensor": {"resolved": sensor_type, "source": sensor_source},
        "collision": {
            "mode": config.collision_mode(),
            "link_radii_count": len(config.link_radii_mm()),
            "safety_margin_mm": config.safety_margin_mm(),
        },
        "workpiece": {
            "mesh_path": config.workpiece_mesh_path(),
            "translation_mm": translation,
        },
    }
    _emit(payload)
    _log(
        "configuration ok: "
        f"digest={config.digest[:12]} unresolved={len(config.unresolved_fields())} "
        f"fidelity={config.fidelity_level}"
    )
    return EXIT_OK


def _command_schema(args: argparse.Namespace) -> int:
    """``schema``: print the Agent tool contract in the requested shape."""
    fmt = str(getattr(args, "format", "agent") or "agent")
    if fmt == "agent":
        payload = json.loads(agent_contract.dumps_schemas())
        payload["status"] = "ok"
        payload["implementation"] = "contract_only_decision_D12"
        _emit(payload)
        return EXIT_OK
    from . import agent_runtime, mcp_server

    base = {
        "status": "ok",
        "format": fmt,
        "contract_version": agent_contract.AGENT_CONTRACT_VERSION,
        "runtime_version": agent_runtime.RUNTIME_VERSION,
    }
    if fmt == "openai":
        base["tools"] = agent_contract.openai_tool_definitions()
    elif fmt == "anthropic":
        base["tools"] = agent_runtime.anthropic_tool_definitions()
    else:  # mcp
        base["protocol_versions"] = list(agent_runtime.MCP_PROTOCOL_VERSIONS)
        base["default_protocol_version"] = agent_runtime.DEFAULT_MCP_PROTOCOL_VERSION
        base["tools"] = agent_runtime.mcp_tool_descriptors()
    _emit(base)
    return EXIT_OK


def _command_mcp(args: argparse.Namespace) -> int:
    """``mcp``: run the MCP stdio server until the client closes stdin."""
    from . import agent_runtime, mcp_server

    runtime = agent_runtime.AgentRuntime(work_dir=getattr(args, "work_dir", None))
    mcp_server.serve_stdio(runtime=runtime)
    return EXIT_OK



def _scanner_contract(args: argparse.Namespace, scenario: Scenario) -> Dict[str, Any]:
    """Resolve one schema-2 capability or explicitly mark legacy compatibility."""
    template = None
    compat_mode = False
    source = "legacy_sensors"
    path = getattr(args, "scanner_template", None)
    if path:
        template = scanner_templates.import_template(path, sensor_key=scenario.sensor_type)
        source = "scanner_template"
    elif getattr(args, "sensors", None) is None:
        preset = scanner_templates.default_scanner_dir() / f"{scenario.sensor_type}.json"
        template = scanner_templates.import_template(preset, sensor_key=scenario.sensor_type)
        source = "scanner_preset"
    else:
        # An explicit sensors.json is intentionally compatibility-only.  Do not
        # silently replace its unknown hardware values with a shipped preset.
        compat_mode = True

    if template is None:
        return {
            "template": None,
            "capability": None,
            "digest": None,
            "id": scenario.sensor_type,
            "source": source,
            "compat_mode": compat_mode,
            "status": "legacy_compatibility",
            "calibration_status": "unverified",
            "production_ready": False,
        }
    if template.get("sensor_type") != scenario.sensor_type:
        raise CliError(
            "CONFIG_INVALID",
            "scanner template sensor_type does not match the selected sensor",
            {"field": "scanner_template.sensor_type", "expected": scenario.sensor_type,
             "actual": template.get("sensor_type")},
        )
    try:
        capability = scanner_templates.kernel_capability(template)
        capability.validate(core.CapabilityValidation.REQUIRED)
    except core.InspectRuntimeError as exc:
        code, message, details = _core_error_payload(exc)
        raise CliError(code, f"scanner capability is not ready: {message}", details) from exc
    except (ConfigError, ValueError) as exc:
        raise CliError(
            getattr(exc, "code", "CONFIG_INCOMPLETE"),
            f"scanner capability is not ready: {exc}",
            {"field": "scanner_template", "template_id": template.get("template_id")},
        ) from exc
    return {
        "template": template,
        "capability": capability,
        "digest": str(capability.digest()),
        "id": str(template.get("template_id") or scenario.sensor_type),
        "source": source,
        "compat_mode": False,
        "status": core.capability_status_to_string(capability.status),
        "calibration_status": core.calibration_status_to_string(capability.calibration_status),
        "production_ready": bool(capability.is_production_ready()),
    }


def _inherit_scenario_imaging(adapted: Any, scenario: Scenario) -> None:
    """Copies the scenario's imaging block onto a capability-adapted sensor.

    A bare C++ sensor built from ``AreaSensorParams`` starts with a
    default-constructed ``ImagingParams`` (mode ``radiometric`` with empty
    intrinsics).  The radiometric predictor fails closed on those zeros, so the
    coverage evaluator scored every pose 0 and URDF target sampling appended no
    candidates at all (``VISIBILITY_FAIL``).  Imaging intrinsics are resolved
    from ``sensors.json`` assumptions, not from the schema-2 capability, so the
    adapted sensor has to inherit the same block the configured sensor uses.
    """
    provider = getattr(scenario, "sensor_model", None)
    if not callable(provider):
        return
    base = provider()
    if base is None or base is adapted:
        return
    adapted.set_imaging(base.imaging())


def _sensor_from_capability(scenario: Scenario, capability: Any) -> Optional[Any]:
    """Adapt native capability values to the existing C++ planner sensor API."""
    if scenario.sensor_type == "area_structured_light":
        if float(capability.fov_horizontal_deg) <= 0.0 or float(capability.fov_vertical_deg) <= 0.0:
            return None
        params = core.AreaSensorParams()
        params.fov_width_deg = float(capability.fov_horizontal_deg)
        params.fov_height_deg = float(capability.fov_vertical_deg)
        params.dof_min_mm = float(capability.dof_mm.min)
        params.dof_max_mm = float(capability.dof_mm.max)
        params.working_distance_mm = float(capability.best_working_distance_mm)
        params.max_incidence_deg = float(capability.max_incidence_deg)
        params.accuracy_mm = float(capability.resolution.depth_resolution_mm or 0.0)
        params.frame_width_mm = float(capability.reference_footprint_mm.width)
        params.frame_height_mm = float(capability.reference_footprint_mm.height)
        params.projector_baseline_mm = float(capability.projector_baseline_mm)
        params.dof_from_config = True
        params.swath_from_config = True
        adapted = core.AreaStructuredLightSensor(params)
        _inherit_scenario_imaging(adapted, scenario)
        return adapted
    if scenario.sensor_type == "multi_line_structured_light":
        footprint = capability.reference_footprint_mm
        params = core.MultiLineSensorParams()
        params.dof_min_mm = float(capability.dof_mm.min)
        params.dof_max_mm = float(capability.dof_mm.max)
        params.working_distance_mm = float(capability.best_working_distance_mm)
        params.max_incidence_deg = float(capability.max_incidence_deg)
        params.accuracy_mm = float(capability.resolution.depth_resolution_mm or 0.0)
        params.frame_width_mm = float(footprint.width)
        params.frame_height_mm = float(footprint.height)
        params.dof_from_config = True
        adapted = core.MultiLineStructuredLightSensor(params)
        _inherit_scenario_imaging(adapted, scenario)
        return adapted
    return None


def _native_measurability_for_poses(
    scenario: Scenario,
    capability: Any,
    pose_objects: Sequence[Any],
    pose_ids: Sequence[str],
    joint_vectors: Sequence[Sequence[float]],
    *,
    backend: str,
    collision_flags: Optional[Sequence[int]] = None,
    axis_flags: Optional[Sequence[int]] = None,
    scope: str = "trajectory",
    target_rows: Optional[Sequence[Any]] = None,
    scene: Any = None,
    digest_rows: Optional[Sequence[Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Evaluate one immutable native sample/pose batch.

    The planner and the final trajectory deliberately share this adapter.  The
    planner uses the scanner geometry before station selection; the final pass
    supplies the incident collision and external-axis flags that are only known
    after a trajectory exists.

    ``target_rows``/``scene`` let the workpiece-axis slicer evaluate a rotated
    copy of the targets against the rotated scene while ``digest_rows`` keeps
    the target/sampling digests anchored to the unrotated spec document (the
    plan identity must not change shape with the axis angle).
    """
    if capability is None or not pose_objects:
        return None
    eval_rows = list(
        target_rows if target_rows is not None
        else scenario.dataset.get("targets", [])
    )
    proof_rows = list(eval_rows if digest_rows is None else digest_rows)
    eval_scene = scene if scene is not None else scenario.scene
    sample_ids: List[str] = []
    positions: List[Any] = []
    normals: List[Any] = []
    for target in eval_rows:
        sample_ids.extend(str(item) for item in target.get("point_ids", []))
        positions.extend(target.get("positions", []))
        normals.extend(target.get("normals", []))
    if not sample_ids:
        return None

    samples = core.SampleBatch()
    samples.ids = sample_ids
    samples.positions_world_mm = [np.asarray(item, dtype=float) for item in positions]
    samples.normals_world = [np.asarray(item, dtype=float) for item in normals]
    samples.weights = [1.0] * len(sample_ids)
    samples.validate()
    poses = core.PoseBatch()
    poses.ids = [str(item) for item in pose_ids]
    poses.scanner_to_base = [item.to_isometry() for item in pose_objects]
    chain = getattr(scenario, "chain", None)
    ik_flags: List[int] = []
    for q in joint_vectors:
        if chain is None:
            ik_flags.append(-1)
            continue
        try:
            ik_flags.append(1 if chain.within_limits(np.asarray(q, dtype=float)) else 0)
        except (TypeError, ValueError, RuntimeError):
            ik_flags.append(-1)
    poses.ik_reachable = ik_flags
    poses.axis_reachable = list(axis_flags or [1] * len(pose_objects))
    poses.collision_free = list(collision_flags or [1] * len(pose_objects))
    poses.validate()
    policy = core.MeasurabilityPolicy()
    result = core.evaluate_measurability_batch(
        samples, poses, capability, eval_scene, policy
    )
    heatmap = core.HeatmapDataset.from_batch(samples, result)
    from .fingerprint import canonical_digest

    proof_ids: List[str] = []
    proof_positions: List[Any] = []
    proof_normals: List[Any] = []
    for target in proof_rows:
        proof_ids.extend(str(item) for item in target.get("point_ids", []))
        proof_positions.extend(target.get("positions", []))
        proof_normals.extend(target.get("normals", []))
    target_digest = canonical_digest(proof_rows)
    sampling_payload = {
        "source": [target.get("sampling_density_source", "") for target in proof_rows],
        "version": "scenario-sampling-v1",
        "sample_ids": proof_ids,
        "positions": proof_positions,
        "normals": proof_normals,
        "tolerances": [dict(target.get("tolerance") or {}) for target in proof_rows],
    }
    sampling_digest = canonical_digest(sampling_payload)
    heatmap.target_spec_digest = target_digest
    heatmap.sampling_source = (
        str(proof_rows[0].get("source_kind") or proof_rows[0].get("kind") or "reference_only")
        if proof_rows else "reference_only"
    )
    heatmap.sampling_version = "scenario-sampling-v1"
    heatmap.backend_requested = backend
    heatmap.backend_effective = str(result.backend_name)
    heatmap.backend_parity = "not_evaluated"
    heatmap.validate()
    return {
        "result": result,
        "heatmap": json.loads(heatmap.to_json()),
        "sample_ids": list(sample_ids),
        "heatmap_digest": str(heatmap.digest()),
        "target_spec_digest": target_digest,
        "sampling_digest": sampling_digest,
        "target_tolerances": [dict(target.get("tolerance") or {}) for target in proof_rows],
        "sampling_provenance": {
            "source": [target.get("sampling_density_source", "") for target in proof_rows],
            "version": "scenario-sampling-v1",
        },
        "classification_counts": json.loads(result.classification_counts),
        "reason_counts": json.loads(result.reason_counts),
        "effective_thresholds": json.loads(result.effective_thresholds_json),
        "verdicts": [json.loads(item.to_json()) for item in result.verdicts],
        "backend": {
            "requested": backend,
            "effective": str(result.backend_name),
            "parity": "not_evaluated",
        },
        "authority": "native_measurability",
        "scope": scope,
    }


def _native_coverage_report(
    scenario: Scenario,
    capability: Any,
    pose_objects: Sequence[Any],
    joint_vectors: Sequence[Sequence[float]],
    *,
    backend: str,
    target_rows: Optional[Sequence[Any]] = None,
    scene: Any = None,
    digest_rows: Optional[Sequence[Any]] = None,
) -> Optional[Any]:
    """Adapt the native scanner aggregate to the planner's frozen report API."""
    native = _native_measurability_for_poses(
        scenario, capability, pose_objects,
        [f"candidate-{index:04d}" for index in range(len(pose_objects))],
        joint_vectors, backend=backend, scope="planner_preview",
        target_rows=target_rows, scene=scene, digest_rows=digest_rows,
    )
    if native is None:
        return None
    result = native["result"]
    heatmap = native["heatmap"]
    # The report's selected stations are the planner's certificate: only poses
    # that add at least one newly measurable sample may enter it.  Listing all
    # candidates with zero gains (what this adapter used to do) made the
    # planner replay every candidate as a zero-gain certificate station -- 28
    # stations where the legacy evaluator certified the same coverage with 1.
    selected_indices, selected_gains = _native_greedy_stations(
        result, len(pose_objects)
    )
    report = core.CoverageReport()
    report.selected_pose_indices = selected_indices
    report.selected_poses = [pose_objects[index] for index in selected_indices]
    report.per_pose_gain = selected_gains
    covered = [int(value) > 0 for value in heatmap.get("coverage_count", [])]
    report.per_point_covered = covered
    report.per_point_best_quality = [float(value) for value in heatmap.get("quality_score", [])]
    report.per_point_best_sigma_mm = [0.0] * len(covered)
    report.per_point_worst_failure = [0] * len(covered)
    report.uncovered_point_ids = [
        sample_id for sample_id, is_covered in zip(native["sample_ids"], covered)
        if not is_covered
    ]
    report.global_coverage = float(sum(covered)) / float(len(covered)) if covered else 0.0
    # Build the whole list first, then assign once. ``CoverageReport`` is a
    # pybind11 binding whose list properties hand out a *copy*: calling
    # ``report.per_target_coverage.append(...)`` writes into that copy and is
    # silently discarded, which is why this field used to be empty in every
    # report while the summary table asked for it.
    per_target_coverage: List[float] = []
    offset = 0
    coverage_rows = (
        target_rows if target_rows is not None
        else scenario.dataset.get("targets", [])
    )
    for target in coverage_rows:
        count = len(target.get("point_ids", []))
        values = covered[offset:offset + count]
        per_target_coverage.append(
            float(sum(values)) / float(count) if values else 0.0
        )
        offset += count
    report.per_target_coverage = per_target_coverage
    report.backend_name = str(result.backend_name)
    # ``CoverageReport.dispatch_log_json`` is the per-kernel *count* map that
    # ``merge_coverage`` sums across axis slices (design 07 §4.2).  The native
    # ``MeasurabilityBatchResult.dispatch`` is a StageDispatch record (strings:
    # stage/backend/fallback), so copying it here crashed the merge with
    # ``int('cpu-ref-v1')``.  Report the native kernel evaluations instead.
    report.dispatch_log_json = json.dumps(
        {"measurability_sample": len(covered) * len(pose_objects)},
        sort_keys=True, separators=(",", ":"),
    )
    report.diagnostic = "native_measurability_authoritative:collision_pending"
    return report


def _native_greedy_stations(result: Any, pose_count: int) -> tuple[List[int], List[float]]:
    """Greedy set-cover over the native verdict matrix, deterministic ties.

    Returns ``(selected_pose_indices, gains)`` where each gain is the number of
    samples newly certified by that pose.  Equal-gain poses prefer the one
    whose newly covered samples are graded ``BEST_MEASURABLE`` over
    ``DEGRADED_MEASURABLE``; remaining ties break to the lowest pose index so
    the report never depends on evaluation order.
    """
    verdicts = list(getattr(result, "all_pose_verdicts", ()) or ())
    best_class = core.MeasurabilityClass.BEST_MEASURABLE

    def measurable(sample: int, pose: int) -> bool:
        row = verdicts[sample]
        return pose < len(row) and bool(row[pose].measurable)

    def is_best(sample: int, pose: int) -> bool:
        row = verdicts[sample]
        return pose < len(row) and row[pose].classification == best_class

    covered = [False] * len(verdicts)
    used = [False] * pose_count
    selected: List[int] = []
    gains: List[float] = []
    while True:
        best_pose = -1
        best_gain = 0
        best_quality = 0
        for pose in range(pose_count):
            if used[pose]:
                continue
            gain = 0
            quality = 0
            for sample in range(len(verdicts)):
                if covered[sample] or not measurable(sample, pose):
                    continue
                gain += 1
                if is_best(sample, pose):
                    quality += 1
            if gain > best_gain or (
                gain > 0 and gain == best_gain and quality > best_quality
            ):
                best_gain = gain
                best_quality = quality
                best_pose = pose
        if best_pose < 0:
            break
        used[best_pose] = True
        selected.append(best_pose)
        gains.append(float(best_gain))
        for sample in range(len(verdicts)):
            if measurable(sample, best_pose):
                covered[sample] = True
    return selected, gains


def _axis_flag_for_waypoint(scene: Any, waypoint: Any) -> int:
    """Evaluates the workpiece-axis reachability flag for one waypoint.

    ``external_axis_values`` are the carried-axis coordinates produced by
    ``axis_grid``; a waypoint with a commanded value inside every carried
    axis' declared limits is reachable (``1``), a value outside or non-finite
    is unreachable (``0``), and a command that cannot be paired with the scene
    axes stays "not evaluated" (``-1``) so the kernel fails closed.
    """
    raw_values = list(getattr(waypoint, "external_axis_values", ()) or ())
    if not raw_values:
        return 1
    axes = [
        axis for axis in (getattr(scene, "axes", ()) or ())
        if bool(getattr(axis, "carried_object", False))
    ]
    if len(axes) != len(raw_values):
        return -1
    for axis, raw in zip(axes, raw_values):
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return 0
        if not math.isfinite(value):
            return 0
        if (
            value < float(axis.limit_min) - 1e-9
            or value > float(axis.limit_max) + 1e-9
        ):
            return 0
    return 1


def _native_measurability(
    scenario: Scenario,
    trajectory: Any,
    capability: Any,
    *,
    backend: str,
) -> Optional[Dict[str, Any]]:
    """Run the native verdict chain once and return its immutable heatmap view."""
    waypoints = [
        (index, item) for index, item in enumerate(trajectory.waypoints)
        if getattr(item, "is_measurement", True)
    ]
    if not waypoints:
        return None
    pose_ids = [f"station-{index:04d}" for index in range(len(waypoints))]
    ik_flags: List[int] = []
    axis_flags: List[int] = []
    collision_flags: List[int] = []
    for original_index, waypoint in waypoints:
        incident = [
            segment for segment in trajectory.segments
            if int(getattr(segment, "start_waypoint", -1)) == original_index
            or int(getattr(segment, "end_waypoint", -1)) == original_index
        ]
        axis_flags.append(_axis_flag_for_waypoint(scenario.scene, waypoint))
        # A single-station trajectory has zero segments: there is no motion
        # that could collide, so its station verdict is not "proof incomplete".
        # Marking it -1 made the native chain score 0/8 coverage for a valid
        # one-station plan now that greedy selection emits minimal stations.
        if not incident and not getattr(trajectory, "segments", ()):
            collision_flags.append(1)
        else:
            collision_flags.append(
                -1 if not incident else (1 if all(bool(segment.collision_free) for segment in incident) else 0)
            )
        try:
            ik_flags.append(
                1 if getattr(scenario, "chain", None) is not None and
                scenario.chain.within_limits(np.asarray(waypoint.q, dtype=float)) else 0
            )
        except (TypeError, ValueError, RuntimeError):
            ik_flags.append(-1)
    result = _native_measurability_for_poses(
        scenario, capability, [item.sensor_pose for _, item in waypoints], pose_ids,
        [item.q for _, item in waypoints], backend=backend,
        collision_flags=collision_flags, axis_flags=axis_flags, scope="trajectory",
    )
    if result is not None:
        result["ik_flags"] = ik_flags
    return result


_HEATMAP_CLASS_RANK = {
    "unmeasurable": 0,
    "degraded_measurable": 1,
    "best_measurable": 2,
}


def _transformed_target_rows(scenario: Scenario, targets_k: Sequence[Any]) -> List[Dict[str, Any]]:
    """Copies the scenario target rows with positions/normals from ``targets_k``.

    The native chain reads its sample batch from row dictionaries; a workpiece
    axis slice moves the samples, so the rows must follow
    :func:`inspect_core.transform_detection_targets` exactly (ids and order
    unchanged).
    """
    rows: List[Dict[str, Any]] = []
    for base, target in zip(scenario.dataset.get("targets", []), targets_k):
        row = dict(base)
        row["positions"] = [
            [float(value) for value in point] for point in target.samples.positions
        ]
        row["normals"] = [
            [float(value) for value in normal] for normal in target.samples.normals
        ]
        rows.append(row)
    return rows


def _heatmap_canonical_digest(heatmap: Mapping[str, Any]) -> str:
    """Recomputes ``HeatmapDataset::Digest`` in Python (sorted-key JSON)."""
    import hashlib

    canonical = {
        key: value
        for key, value in heatmap.items()
        if key not in ("heatmap_digest", "plan_version")
    }
    text = json.dumps(
        canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _merge_axis_heatmaps(
    slices: Sequence[Dict[str, Any]], base_rows: Sequence[Mapping[str, Any]]
) -> Optional[Dict[str, Any]]:
    """Unions per-slice native evidence on the shared, unrotated sample set.

    Each slice evaluated the same stable sample ids at a different axis angle.
    The merged heat map keeps the spec-frame positions/normals, picks per point
    the best slice verdict (class rank, then quality), and lists every station
    id that measured the point, so ``coverage_count == len(selected_pose_ids)``
    and ``primary_reason`` still agrees with ``reason_mask_u64``.
    """
    if not slices:
        return None
    heatmaps = [dict(item["heatmap"]) for item in slices]
    base_ids = [str(item) for item in heatmaps[0].get("sample_ids", [])]
    if not base_ids:
        return None
    index_maps: List[List[int]] = []
    for heat in heatmaps:
        ids = [str(item) for item in heat.get("sample_ids", [])]
        if ids == base_ids:
            index_maps.append(list(range(len(base_ids))))
            continue
        if len(ids) != len(base_ids) or set(ids) != set(base_ids):
            raise ValueError("workpiece-axis slices disagree on the sample set")
        lookup = {sample_id: index for index, sample_id in enumerate(ids)}
        index_maps.append([lookup[sample_id] for sample_id in base_ids])

    count = len(base_ids)
    classification: List[str] = []
    quality: List[float] = []
    primary_reason: List[str] = []
    reason_mask: List[int] = []
    evidence_index: List[int] = []
    coverage_count: List[int] = []
    selected_ids: List[List[str]] = []
    verdicts: List[Any] = []
    verdict_lists = [list(item.get("verdicts") or []) for item in slices]

    for j in range(count):
        best_key = None
        best_meta: Optional[tuple] = None
        covering: List[str] = []
        for si, heat in enumerate(heatmaps):
            index = index_maps[si][j]
            klass = str(heat["classification"][index])
            score = float(heat["quality_score"][index])
            key = (_HEATMAP_CLASS_RANK.get(klass, 0), score)
            if best_key is None or key > best_key:
                best_key = key
                best_meta = (
                    si,
                    index,
                    klass,
                    score,
                    str(heat["primary_reason"][index]),
                    int(heat["reason_mask_u64"][index]),
                    int(heat["best_worst_evidence_index"][index]),
                )
            for pose_id in heat["selected_pose_ids"][index]:
                text = str(pose_id)
                if text not in covering:
                    covering.append(text)
        assert best_meta is not None
        si, index, klass, score, reason, mask, evidence = best_meta
        covering.sort()
        classification.append(klass)
        quality.append(score)
        primary_reason.append(reason)
        reason_mask.append(mask)
        evidence_index.append(evidence)
        coverage_count.append(len(covering))
        selected_ids.append(covering)
        chosen_verdicts = verdict_lists[si]
        verdicts.append(
            chosen_verdicts[index] if index < len(chosen_verdicts) else None
        )

    merged = dict(heatmaps[0])
    merged.pop("plan_version", None)
    merged.pop("heatmap_digest", None)
    base_normals: List[List[float]] = []
    for row in base_rows:
        for normal in row.get("normals", []):
            vector = np.asarray(normal, dtype=float)
            length = float(np.linalg.norm(vector))
            base_normals.append(
                (vector / length).tolist() if length > 1e-12 else [0.0, 0.0, 1.0]
            )
    base_positions = [
        [float(value) for value in point]
        for row in base_rows
        for point in row.get("positions", [])
    ]
    if len(base_positions) != count or len(base_normals) != count:
        raise ValueError("base target rows do not match the native sample set")
    merged.update(
        {
            "schema_version": "1.0",
            "sample_ids": base_ids,
            "positions_mm": base_positions,
            "normals": base_normals,
            "classification": classification,
            "quality_score": quality,
            "reason_mask_u64": reason_mask,
            "primary_reason": primary_reason,
            "best_worst_evidence_index": evidence_index,
            "coverage_count": coverage_count,
            "selected_pose_ids": selected_ids,
            "plan_version": "",
        }
    )
    merged["heatmap_digest"] = _heatmap_canonical_digest(merged)
    class_counts: Dict[str, int] = {}
    for klass in classification:
        class_counts[klass] = class_counts.get(klass, 0) + 1
    reason_counts: Dict[str, int] = {}
    for reason in primary_reason:
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
    first = slices[0]
    return {
        "result": first.get("result"),
        "heatmap": merged,
        "sample_ids": base_ids,
        "heatmap_digest": merged["heatmap_digest"],
        "target_spec_digest": first["target_spec_digest"],
        "sampling_digest": first["sampling_digest"],
        "target_tolerances": first.get("target_tolerances") or [],
        "sampling_provenance": first.get("sampling_provenance") or {},
        "classification_counts": class_counts,
        "reason_counts": reason_counts,
        "effective_thresholds": first.get("effective_thresholds") or {},
        "verdicts": verdicts,
        "backend": first.get("backend") or {},
        "authority": first.get("authority") or "native_measurability",
        "scope": "trajectory",
        "axis_slices": [
            {"theta": list(item.get("theta") or []), "heatmap_digest": item["heatmap_digest"]}
            for item in slices
        ],
    }


def _native_measurability_axis(
    scenario: Scenario,
    trajectory: Any,
    capability: Any,
    *,
    backend: str,
) -> Optional[Dict[str, Any]]:
    """Native verdict chain for a merged workpiece-axis trajectory.

    A sliced plan has measurement stations at several axis angles; one batch
    cannot represent them because the workpiece (and its target samples) move
    with the axis.  Each angle is evaluated on its rotated targets/scene and
    the per-point results are unioned on the shared spec-frame sample set.
    """
    if capability is None:
        return None
    waypoints = [
        (index, item) for index, item in enumerate(trajectory.waypoints)
        if getattr(item, "is_measurement", True)
    ]
    if not waypoints:
        return None
    groups: Dict[tuple, List[tuple]] = {}
    for index, waypoint in waypoints:
        key = tuple(
            round(float(value), 12)
            for value in (getattr(waypoint, "external_axis_values", ()) or ())
        )
        groups.setdefault(key, []).append((index, waypoint))
    base_rows = list(scenario.dataset.get("targets", []))
    slices: List[Dict[str, Any]] = []
    for key, group in groups.items():
        theta = list(key)
        if theta and list(getattr(scenario.scene, "axes", ()) or ()):
            from .object_axis_plan import scene_and_targets_for_axis

            # The same rigid transform as planning: workpiece, targets and the
            # carried fixture obstacles rotate together.
            _transform, scene_k, targets_k = scene_and_targets_for_axis(
                scenario, theta
            )
            rows_k = _transformed_target_rows(scenario, targets_k)
        else:
            scene_k = scenario.scene
            rows_k = None
        pose_ids = [f"station-{index:04d}" for index, _ in group]
        collision_flags: List[int] = []
        axis_flags: List[int] = []
        for original_index, waypoint in group:
            incident = [
                segment for segment in trajectory.segments
                if int(getattr(segment, "start_waypoint", -1)) == original_index
                or int(getattr(segment, "end_waypoint", -1)) == original_index
            ]
            axis_flags.append(_axis_flag_for_waypoint(scenario.scene, waypoint))
            if not incident and not getattr(trajectory, "segments", ()):
                collision_flags.append(1)
            else:
                collision_flags.append(
                    -1 if not incident
                    else (1 if all(bool(segment.collision_free) for segment in incident) else 0)
                )
        native = _native_measurability_for_poses(
            scenario,
            capability,
            [item.sensor_pose for _, item in group],
            pose_ids,
            [item.q for _, item in group],
            backend=backend,
            collision_flags=collision_flags,
            axis_flags=axis_flags,
            scope="trajectory",
            target_rows=rows_k,
            scene=scene_k,
            digest_rows=base_rows,
        )
        if native is None:
            return None
        native["theta"] = theta
        slices.append(native)
    return _merge_axis_heatmaps(slices, base_rows)


def _enrich_plan_with_scanner(
    args: argparse.Namespace, config: LoadedConfig, planned: Dict[str, Any], backend: str
) -> Dict[str, Any]:
    scenario = planned["scenario"]
    contract = planned.get("scanner_contract") or _scanner_contract(args, scenario)
    capability = contract["capability"]
    if capability is not None:
        adapted = _sensor_from_capability(scenario, capability)
        if adapted is not None:
            scenario._sensor_instance = adapted
    if has_object_axes(scenario.scene):
        native = _native_measurability_axis(
            scenario, planned["trajectory"], capability, backend=backend
        )
    else:
        native = _native_measurability(
            scenario, planned["trajectory"], capability, backend=backend
        )
    if native is not None:
        # Once the native chain has run, its aggregate is the report/gate
        # authority.  Keep legacy CoverageReport keys, but replace their
        # values with the immutable heatmap evidence instead of publishing two
        # contradictory coverage results.
        heatmap = native.get("heatmap") or {}
        covered = [int(value) > 0 for value in heatmap.get("coverage_count", [])]
        coverage = planned.get("coverage")
        if coverage is not None and len(covered) == len(getattr(coverage, "per_point_covered", ())):
            coverage.per_point_covered = covered
            coverage.per_point_best_quality = [
                float(value) for value in heatmap.get("quality_score", [])
            ]
            coverage.uncovered_point_ids = [
                sample_id for sample_id, is_covered in zip(native.get("sample_ids", []), covered)
                if not is_covered
            ]
            coverage.global_coverage = (
                float(sum(covered)) / float(len(covered)) if covered else 0.0
            )

    fingerprint = fingerprint_from_run(
        scenario,
        config,
        scanner_capability_digest=contract["digest"],
        target_spec_digest=native["target_spec_digest"] if native else None,
        sampling_digest=native["sampling_digest"] if native else None,
        backend_semantic_version=("cpu-ref-v1" if backend == "cpu" else f"{backend}-semantic-v1"),
    )
    if native is not None:
        # The heatmap is built from the native batch before the run fingerprint
        # (and therefore the plan version) exists, leaving its plan_version
        # empty in reports and exported bundles. Stamp the same version the
        # report/gate use; the heatmap digest deliberately excludes it.
        heatmap_payload = native.get("heatmap")
        if isinstance(heatmap_payload, dict):
            heatmap_payload["plan_version"] = plan_version_for(fingerprint)
    context = core.SimulationContext()
    context.has_robot = True
    context.robot = scenario.chain
    if capability is not None:
        context.has_scanner = True
        context.scanner = capability
        context.has_scene = True
        context.scene = scenario.scene
        if native is not None:
            target_rows = list(scenario.dataset.get("targets", []))
            context.scanner_samples = core.SampleBatch()
            context.scanner_samples.ids = list(native.get("sample_ids", []))
            context.scanner_samples.positions_world_mm = [
                np.asarray(item, dtype=float)
                for target in target_rows for item in target.get("positions", [])
            ]
            context.scanner_samples.normals_world = [
                np.asarray(item, dtype=float)
                for target in target_rows for item in target.get("normals", [])
            ]
            context.scanner_samples.weights = [
                1.0 for _ in context.scanner_samples.ids
            ]
            context.scanner_samples.validate()
            context.has_scanner_samples = True
            context.scanner_policy = core.MeasurabilityPolicy()
    context.scene_fingerprint = str(fingerprint.digest())
    planned.update({
        "scanner_contract": contract,
        "native_measurability": native,
        "input_fingerprint": fingerprint,
        "current_fingerprint": fingerprint,
        "calibration_verified": contract.get("calibration_status") == "calibrated",
        "simulation_context": context,
    })
    return planned


def _plan_core(
    args: argparse.Namespace, config: LoadedConfig, backend: str = "cpu"
) -> Dict[str, Any]:
    """Runs config -> scene -> visibility -> coverage -> planning -> collision.

    Extracted so the interactive viewer can replan at a different fidelity tier
    without a second copy of the pipeline (a second copy would silently drift
    from the report's numbers). CUDA parity probing stays in the caller: it is
    a verification side-effect, not part of producing a trajectory.
    """
    deadline = _PlanningDeadline(config.max_planning_time_s())
    deadline.check("plan_start")
    # The tier threshold comes from `fidelity.json` only. `--set
    # fidelity.levels.<tier>.tracker_n_min=N` changes it *through* the kernel's
    # tier resolution (`make_fidelity_profile`), so there is exactly one
    # precedence rule and no CLI-level field overwrite shadowing the config.
    # One resolution, and the payload comes back from the profile it returned,
    # so the report cannot describe a different profile from the one below.
    profile, profile_payload = build_fidelity_profile(config, config.fidelity_level)
    scenario = build_scenario(
        config,
        args.sensor,
        profile=profile,
        profile_payload=profile_payload,
        target_spec_path=getattr(args, "target_spec", None),
        urdf_path=getattr(args, "urdf", None),
    )
    deadline.check("scenario_complete")
    # Resolve the scanner contract before coverage so the existing C++ planner
    # sensor adapter consumes the selected schema-2 values when representable.
    scanner_contract = _scanner_contract(args, scenario)
    if scanner_contract["capability"] is not None:
        adapted_sensor = _sensor_from_capability(scenario, scanner_contract["capability"])
        if adapted_sensor is not None:
            scenario._sensor_instance = adapted_sensor

    # Workpiece-side axes move the target geometry, not the sensor. The sliced
    # path returns exactly the same seven keys, so report export stays untouched.
    if has_object_axes(scenario.scene):
        planned = plan_object_axes(
            {
                "args": args,
                "config": config,
                "scenario": scenario,
                "backend": backend,
                "deadline": deadline,
                "capability": scanner_contract.get("capability"),
            }
        )
        planned["scanner_contract"] = scanner_contract
        return _enrich_plan_with_scanner(args, config, planned, backend)

    # URDF planning: append reachable target-facing candidates (verified by
    # the kernel's own occlusion-aware evaluator) after the frozen lattice.
    if getattr(args, "urdf", None):
        from .target_pose_sampler import augment_scenario_with_target_candidates

        augment_scenario_with_target_candidates(
            scenario, capability=scanner_contract.get("capability")
        )
        deadline.check("target_candidates_complete")

    # 1. Tracker visibility hard pruning, before any coverage work.
    deadline.check("visibility_start")
    checker = core.make_tracker_visibility_checker_with_profile(
        config.cell_json(), profile, backend
    )
    filter_report = checker.filter_candidates_detailed(
        scenario.candidate_poses, scenario.scene, scenario.profile
    )
    deadline.check("visibility_complete")
    rejected = set(int(index) for index in filter_report.rejected_indices)
    visible_indices = [
        index for index in range(len(scenario.candidate_poses)) if index not in rejected
    ]
    # 1b. Stereo matched-marker hard gate (fidelity.tracker_min_matched).
    # The kernel visibility checker only knows geometric marker visibility;
    # the HUD's real stereo model additionally requires incidence/ellipse/size
    # and triangulation consistency.  A trajectory point with fewer matched
    # markers than the configured minimum cannot localise the tool, so it is
    # rejected here before coverage/planning -- the same hard-filter layer as
    # the kernel visibility gate.
    tracker_match: Dict[str, Any] = {
        "threshold": int(config.tracker_min_matched(config.fidelity_level)),
        "available": False,
        "expected": 0,
        "evaluated": 0,
        "rejected_indices": [],
        "rejected": [],
        "matched": {},
    }
    stereo_matcher: Any = None
    stereo_cache: Dict[Tuple[float, ...], Any] = {}
    urdf_path = getattr(args, "urdf", None) or (
        scenario.dataset.get("candidate_generation") or {}
    ).get("urdf_path")
    try:
        from sim.tracker_match import TrackerStereoMatcher

        stereo_matcher = TrackerStereoMatcher(
            scenario.dataset,
            urdf_path=str(urdf_path) if urdf_path else None,
            threshold=int(tracker_match["threshold"]),
        )
        if not stereo_matcher.available:
            tracker_match["detail"] = stereo_matcher.error
            stereo_matcher = None
    except Exception as exc:  # pragma: no cover - defensive fallback
        tracker_match["detail"] = f"{type(exc).__name__}: {exc}"
        stereo_matcher = None
    if stereo_matcher is not None:
        candidate_joints = [
            [float(value) for value in scenario.candidate_joint_angles[index]]
            for index in visible_indices
        ]
        results = stereo_matcher.evaluate_many(candidate_joints)
        tracker_match["available"] = True
        tracker_match["expected"] = int(getattr(results[0], "expected", 0)) if results else 0
        tracker_match["evaluated"] = len(results)
        kept: List[int] = []
        matched_by_pose: Dict[str, int] = {}
        for index, result in zip(visible_indices, results):
            matched_by_pose[str(int(index))] = int(result.matched)
            if bool(result.ok):
                kept.append(int(index))
            else:
                tracker_match["rejected_indices"].append(int(index))
                entry = result.to_dict()
                entry["pose_index"] = int(index)
                tracker_match["rejected"].append(entry)
            stereo_cache[tuple(round(value, 6) for value in scenario.candidate_joint_angles[index])] = result
        tracker_match["matched"] = matched_by_pose
        if results:
            tracker_match["min_matched"] = int(min(int(r.matched) for r in results))
        visible_indices = kept
    # 1c. Smooth route preference: when the joint-space walk in the sampler
    # produced a gate-approved station chain that covers every coverable point,
    # plan over that chain alone so consecutive stations stay within one
    # bounded joint step.  Falls back to the full pool when the chain is absent
    # or partially rejected above.
    smooth_route = (
        (scenario.dataset.get("candidate_generation") or {}).get("smooth_route") or {}
    )
    if smooth_route.get("used"):
        route_indices = [int(index) for index in smooth_route.get("indices") or []]
        kept_set = set(visible_indices)
        chain_indices = [index for index in route_indices if index in kept_set]
        if chain_indices:
            visible_indices = chain_indices
            tracker_match["smooth_route"] = {
                "used": True,
                "stations": len(chain_indices),
                "dropped_indices": [
                    index for index in route_indices if index not in kept_set
                ],
            }
    visible_poses = [scenario.candidate_poses[index] for index in visible_indices]

    # 2. Scanner-capable runs build the planner report from the native
    # measurability aggregate. Legacy coverage is evaluated only when the run
    # is explicitly compatibility-only or no Scanner template was selected.
    deadline.check("coverage_start")
    native_coverage = _native_coverage_report(
        scenario,
        scanner_contract.get("capability"),
        visible_poses,
        [scenario.candidate_joint_angles[index] for index in visible_indices],
        backend=backend,
    )
    if native_coverage is None:
        evaluator = _evaluator_for(scenario, backend)
        coverage = evaluator.evaluate(
            scenario.targets,
            visible_poses,
            _sensor_for(scenario),
            scenario.scene,
            scenario.profile,
        )
    else:
        coverage = native_coverage
    if (
        native_coverage is not None
        and smooth_route.get("used")
        and smooth_route.get("indices")
    ):
        # The smooth chain is a continuous walk: every station is at most one
        # bounded joint step from its neighbours.  Greedy set-cover only keeps
        # stations that certify a new target and drops zero-gain bridge
        # stations, which would reconnect the remaining stations with jumps of
        # several steps.  Keep the whole chain in the report as explicit
        # zero-gain certificate stations so the planner visits it in order.
        selected_indices = [int(value) for value in native_coverage.selected_pose_indices]
        per_pose_gain = [float(value) for value in native_coverage.per_pose_gain]
        already = set(selected_indices)
        for pose_index in range(len(visible_poses)):
            if pose_index not in already:
                selected_indices.append(pose_index)
                per_pose_gain.append(0.0)
        native_coverage.selected_pose_indices = selected_indices
        native_coverage.per_pose_gain = per_pose_gain
    deadline.check("coverage_complete")

    # 3. Planning with the single collision configuration (contract §2.3).
    radius_mm = config.link_radii_mm()
    if not radius_mm:
        raise CliError(
            "CONFIG_INVALID",
            "robot.collision.link_radii_mm is empty; collision checking cannot be "
            "configured and 'valid' would be meaningless",
            {"field": "robot.collision.link_radii_mm"},
        )
    checker_collision = core.CollisionChecker.from_config(scenario.scene, config.robot_json())
    checker_collision.build()
    checker_collision.set_default_mode(
        getattr(core.CollisionMode, _FIDELITY_COLLISION_MODE[config.fidelity_level])
    )
    checker_collision.set_safety_margin_mm(config.safety_margin_mm())

    planner = core.Planner(scenario.scene)
    planner.set_kinematics(scenario.chain)
    planner.set_coverage_report(coverage)
    # The target-oriented sampler produces URDF poses as FK of sampled joint
    # vectors; hand those configurations to the planner as IK seeds so a
    # reachable pose is never dropped as `ik_unreachable` because local IK
    # missed its branch.  The reference DH lattice keeps the historical
    # local-IK path: its golden trajectory and heat-map digests depend on it.
    generation = scenario.dataset.get("candidate_generation") or {}
    if generation.get("urdf_path"):
        planner.set_candidate_joints(
            [
                [float(value) for value in scenario.candidate_joint_angles[index]]
                for index in visible_indices
            ]
        )
    planner.set_collision_checker(checker_collision)
    planner.set_sensor_offset_mm(config.tool_envelope_length_mm())
    planner.set_safety_margin_mm(config.safety_margin_mm())
    settings = core.PlannerSettings()
    settings.target_coverage = float(args.target_coverage)
    settings.seed = config.seed()
    settings.joint_sample_step_rad = config.joint_sample_step_rad()
    settings.sample_mode = core.CollisionMode.FAST
    settings.validate_mode = getattr(
        core.CollisionMode, _FIDELITY_COLLISION_MODE[config.fidelity_level]
    )
    settings.max_planning_time_s = deadline.remaining_s()
    planner.set_settings(settings)
    deadline.check("planner_start")
    policy = make_policy(args)

    trajectory = planner.plan(scenario.targets, visible_poses, scenario.scene, policy)
    deadline.check("planner_complete")
    if stereo_matcher is not None:
        station_joints = [
            [float(value) for value in waypoint.q]
            for waypoint in trajectory.waypoints
            if getattr(waypoint, "is_measurement", True)
        ]
        station_results: List[Any] = []
        missing_eval: List[int] = []
        for index, joint in enumerate(station_joints):
            key = tuple(round(value, 6) for value in joint)
            result = stereo_cache.get(key)
            if result is None:
                missing_eval.append(index)
                result = None
            station_results.append(result)
        if missing_eval:
            computed = stereo_matcher.evaluate_many(
                [station_joints[index] for index in missing_eval]
            )
            for index, result in zip(missing_eval, computed):
                station_results[index] = result
        tracker_match["stations"] = {
            "count": len(station_results),
            "matched": [int(result.matched) for result in station_results],
            "expected": int(station_results[0].expected) if station_results else 0,
            "ratio": [round(float(result.ratio), 4) for result in station_results],
            "min_matched": (
                int(min(int(result.matched) for result in station_results))
                if station_results
                else 0
            ),
            "ok": all(bool(result.ok) for result in station_results),
            "failed_station_indices": [
                int(index)
                for index, result in enumerate(station_results)
                if not bool(result.ok)
            ],
        }
    planned = {
        "policies": [policy],
        "scenario": scenario,
        "filter_report": filter_report,
        "visible_indices": visible_indices,
        "coverage": coverage,
        "trajectory": trajectory,
        "timing": dict(planner.last_timing()),
        "marker_visibility": _marker_visibility(checker, scenario, trajectory.waypoints),
        "tracker_match": tracker_match,
    }
    return _enrich_plan_with_scanner(args, config, planned, backend)


def _station_link_frames(scenario: Scenario, trajectory: Any) -> List[Any]:
    """One arm configuration per measurement station, in station order."""
    frames: List[Any] = []
    for waypoint in trajectory.waypoints:
        if not getattr(waypoint, "is_measurement", True):
            continue
        frames.append(scenario.link_frames(list(waypoint.q)))
    return frames


def _station_joint_angles(trajectory: Any) -> List[List[float]]:
    """One joint vector per measurement station, aligned with the station frames.

    The ribbon needs the joints, not only the link frames: with a URDF loaded
    the 3D arm and the tool cameras are posed from ``joint_angles``, so station
    playback that only moved ``station_index`` changed the status text and
    nothing else.
    """
    return [
        [float(value) for value in waypoint.q]
        for waypoint in trajectory.waypoints
        if getattr(waypoint, "is_measurement", True)
    ]


def _station_external_axis_values(trajectory: Any) -> List[List[float]]:
    """External axis values (turntable angle, ...) per measurement station.

    Aligned one-to-one with :func:`_station_joint_angles` so the Studio can
    step through the trajectory and restore the turntable orientation of each
    recorded waypoint during replay.
    """
    return [
        [float(value) for value in (getattr(waypoint, "external_axis_values", None) or [])]
        for waypoint in trajectory.waypoints
        if getattr(waypoint, "is_measurement", True)
    ]


def _flange_to_sensor_payload(config: LoadedConfig) -> Dict[str, Any]:
    """The flange→sensor rigid transform the kernel's FK applies to the tool.

    The Studio composes it onto the URDF tool frame so the scanner preview,
    the measurement-volume lines and the coverage overlay all sit on the same
    sensor frame the planner evaluates.  Formal robot fields win; the
    explicitly-labelled simulation assumptions are the fallback.  When neither
    is usable the identity is returned and the Studio draws the sensor on the
    flange itself (the historical behaviour).
    """

    def _pick(section: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        t = section.get("translation_mm") or {}
        r = section.get("rotation_quat") or {}
        xyz = [t.get("x"), t.get("y"), t.get("z")]
        q = [r.get("qw"), r.get("qx"), r.get("qy"), r.get("qz")]
        if any(value is None or isinstance(value, bool) for value in xyz + q):
            return None
        return {
            "translation_mm": [float(value) for value in xyz],
            "quaternion_wxyz": [float(value) for value in q],
        }

    robot = config.documents["robot"]
    formal = _pick(robot.get("flange_to_sensor") or {})
    if formal is not None:
        return formal
    assumptions = config.simulation_assumptions("robot").get(
        "flange_to_sensor", {}
    )
    assumed = _pick(assumptions or {})
    if assumed is not None:
        return assumed
    return {
        "translation_mm": [0.0, 0.0, 0.0],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
    }


def _auto_export_quietly(
    payload: Mapping[str, Any],
    report: Optional[Mapping[str, Any]] = None,
    *,
    bundle: Optional[Mapping[str, Any]] = None,
) -> Optional[Path]:
    """Writes the auto-export bundle; never lets an IO problem fail planning."""
    try:
        from .plan_bundle import auto_export_plan

        path = auto_export_plan(payload, report=report, bundle=bundle)
        _log(f"plan bundle exported: {path}")
        return path
    except Exception as exc:  # pragma: no cover - disk/permission dependent
        _log(f"plan bundle export skipped: {type(exc).__name__}: {exc}")
        return None


def _replan_payload(args: argparse.Namespace, level: str) -> Optional[Dict[str, Any]]:
    """Replans at ``level`` and returns a viewer payload, or ``None`` on failure.

    Used by the interactive fidelity keys. A failure (bad config, infeasible
    scenario) returns ``None`` so the viewer rejects the request instead of
    showing a stale scene under a new tier label.
    """
    directory, paths = _resolve_paths(args)
    config = load_config(
        directory,
        paths=paths,
        overrides=tuple(args.overrides or ()),
        fidelity_level=level,
    )
    planned = _plan_core(args, config)
    scenario = planned["scenario"]
    trajectory = planned["trajectory"]
    motion_timing = _build_motion_timing(args, config, trajectory)
    outcome = PlanningOutcome(
        config=config,
        scenario=scenario,
        backend="cpu",
        visibility=planned["filter_report"],
        visible_indices=list(planned["visible_indices"]),
        trajectory=trajectory,
        coverage=planned["coverage"],
        timing=dict(planned.get("timing") or {}),
        motion_timing=motion_timing,
        input_fingerprint=planned.get("input_fingerprint"),
        current_fingerprint=planned.get("current_fingerprint"),
        simulation_context=planned.get("simulation_context"),
        scanner_contract=planned.get("scanner_contract"),
        native_measurability=planned.get("native_measurability"),
        calibration_verified=bool(planned.get("calibration_verified", False)),
        plan_state="PLAN_READY" if bool(trajectory.valid) else "NO_PLAN",
    )
    try:
        simulation_preview = simulation_pipeline.simulate(
            outcome,
            fingerprint=planned.get("input_fingerprint"),
            coverage_threshold=_coverage_threshold(scenario),
        )
    except Exception as exc:
        simulation_preview = {
            "status": "not_run",
            "code": "SIMULATION_FAILED",
            "error": f"{type(exc).__name__}: {exc}",
            "timeline_digest": "",
        }
    from .report import _plan_gate_section
    gate_preview = _plan_gate_section(
        outcome, planned.get("input_fingerprint"), simulation_preview
    )["export_gate"]
    payload = _studio_payload(
        args,
        config,
        scenario,
        trajectory,
        planned["coverage"],
        planned["marker_visibility"],
        config.fidelity_level,
        motion_timing,
        planned.get("input_fingerprint"),
        planned.get("simulation_context"),
        planned.get("scanner_contract"),
        planned.get("native_measurability"),
        simulation_preview,
        gate_preview,
        tracker_match=planned.get("tracker_match"),
    )
    # Every planning execution leaves a portable export behind, including the
    # F5 replans triggered from the Studio ribbon.
    _auto_export_quietly(payload)
    return payload


def _load_studio() -> Any:
    """Imports the ribbon workspace from the repository root."""
    import importlib

    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    return importlib.import_module("sim.studio_gui")


def _studio_payload(
    args: argparse.Namespace,
    config: LoadedConfig,
    scenario: Any,
    trajectory: Any,
    coverage: Any,
    marker_visibility: Mapping[str, Any],
    fidelity_level: str,
    motion_timing: Optional[Mapping[str, Any]] = None,
    input_fingerprint: Any = None,
    simulation_context: Any = None,
    scanner_contract: Optional[Mapping[str, Any]] = None,
    native_measurability: Optional[Mapping[str, Any]] = None,
    simulation: Optional[Mapping[str, Any]] = None,
    export_gate: Optional[Mapping[str, Any]] = None,
    plan_diagnostic: Optional[Mapping[str, Any]] = None,
    tracker_match: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:

    profile_payload = build_fidelity_profile(config, fidelity_level)[1]
    # The ribbon needs one concrete pose to draw the flange/sensor link frames;
    # an empty trajectory has none and gets an honest None, not an invented zero.
    first = trajectory.waypoints[0].q if trajectory.waypoints else None
    sensor = getattr(args, "sensor", None) or "area_structured_light"
    # The ribbon edits these four values and sends them back on replan. Without
    # seeding the panel from the values the first plan actually ran with, the
    # widgets showed invented defaults (1.00 / 5.0 / 4) and the first F5 wrote
    # them into the planner, silently replacing `--target-coverage 0.85` and the
    # configured safety margin.
    parameters = {
        "target_coverage": float(getattr(args, "target_coverage", 1.0)),
        "safety_margin_mm": float(config.safety_margin_mm()),
        "tracker_n_min": int(profile_payload.get("tracker_n_min") or 4),
        "tracker_min_matched": int(config.tracker_min_matched(fidelity_level)),
        "occlusion": bool(profile_payload.get("occlusion_enabled", True)),
        "sensor": str(sensor),
        # The teach sliders must expose the *same* limits the planner assumes;
        # otherwise the operator can jog into a self-colliding pose that no
        # candidate station would ever use.
        "joint_limits": [list(pair) for pair in _joint_limits(config)],
    }
    simulation_timeline: Optional[Dict[str, Any]] = None
    existing_timeline = (
        simulation.get("timeline") if isinstance(simulation, Mapping) else None
    )
    if isinstance(existing_timeline, Mapping) and existing_timeline:
        # The validated simulation timeline already carries the real
        # plan_version and digest.  Rebuilding it here without a plan_version
        # produced a second, diverging timeline whose digest/version disagreed
        # with the report and left exported bundles with an empty plan_version.
        simulation_timeline = dict(existing_timeline)
    else:
        try:
            fingerprint_text = (
                str(input_fingerprint.digest())
                if input_fingerprint is not None and callable(getattr(input_fingerprint, "digest", None))
                else ""
            )
            plan_version = ""
            if input_fingerprint is not None:
                from .fingerprint import plan_version_for

                plan_version = plan_version_for(input_fingerprint)
            simulation_timeline = simulation_pipeline.build_timeline_payload(
                trajectory, motion_timing, input_fingerprint=fingerprint_text,
                plan_version=plan_version, context=simulation_context,
            )
        except Exception as exc:
            simulation_timeline = None
            _log(f"simulation timeline unavailable: {type(exc).__name__}: {exc}")
    coverage_payload = json.loads(coverage.to_json())
    native_payload = dict(native_measurability or {})
    native_heatmap = native_payload.get("heatmap")
    if isinstance(native_heatmap, Mapping):
        coverage_payload.update({
            "classification": {
                "available": True,
                "class_counts": dict(native_payload.get("classification_counts") or {}),
                "reason_counts": dict(native_payload.get("reason_counts") or {}),
            },
            "heatmap": dict(native_heatmap),
            "measurability_backend": dict(native_payload.get("backend") or {}),
            "target_tolerances": list(native_payload.get("target_tolerances") or []),
            "sampling_provenance": dict(native_payload.get("sampling_provenance") or {}),
            "authority": str(native_payload.get("authority") or "native_measurability"),
        })
    contract_payload = {
        key: value for key, value in dict(scanner_contract or {}).items()
        if key != "capability"
    }
    native_view = {
        key: value for key, value in native_payload.items()
        if key not in {"result", "verdicts"}
    }
    trajectory_payload = json.loads(trajectory.to_json())
    # Readiness is a fail-closed evidence summary, not a verdict: the Studio
    # banner must say "simulation only / partial proof / unverified calibration"
    # without the operator opening the diagnostics tab.  ``unresolved`` keeps
    # its full count; only a short sample of names travels with the payload.
    unresolved = list(config.unresolved_fields())
    readiness = {
        "simulation_only": True,
        "proof_status": str(trajectory_payload.get("collision_proof_status") or "partial"),
        "strict_ccd": bool(trajectory_payload.get("strict_ccd", False)),
        "calibration_status": "unverified",
        "unresolved_field_count": len(unresolved),
        "unresolved_fields": unresolved[:32],
        "collision_mode": str(config.collision_mode()),
        "fidelity_level": str(fidelity_level),
    }
    station_external_axis_values = _station_external_axis_values(trajectory)
    turntable_payload: Optional[Dict[str, Any]] = None
    for meta in getattr(scenario, "object_axis_meta", None) or []:
        if str(getattr(meta, "kind", "")) == "rotational":
            turntable_payload = {
                "enabled": True,
                "axis_id": str(getattr(meta, "id", "") or "door_turntable"),
                "angle_deg": 0.0,
            }
            break
    if turntable_payload is None and any(station_external_axis_values):
        turntable_payload = {
            "enabled": True,
            "axis_id": "door_turntable",
            "angle_deg": 0.0,
        }
    return {
        "coverage_payload": coverage_payload,
        "trajectory_payload": trajectory_payload,
        "marker_visibility": dict(marker_visibility),
        # The Studio renderer reads camera/workpiece/obstacle/marker geometry
        # exclusively from this dataset. Dropping it silently blanks the fixed
        # Tracker heads and the part while every visibility layer stays on.
        "scene_dataset": scenario.dataset,
        "link_frames": scenario.link_frames(first),
        "station_link_frames": _station_link_frames(scenario, trajectory),
        "station_joint_angles": _station_joint_angles(trajectory),
        "station_external_axis_values": station_external_axis_values,
        "turntable": turntable_payload,
        "fidelity_level": fidelity_level,
        "sensor": sensor,
        "parameters": parameters,
        "sensors_json": config.sensors_json(),
        "fidelity_json": config.fidelity_json(),
        "flange_to_sensor": _flange_to_sensor_payload(config),
        # Wall-clock waypoint times when a time law ran: the simulation panel
        # then scrubs real seconds instead of a normalised axis.  An empty dict
        # is the honest "no timing" answer and makes the panel say so.
        "motion_timing": dict(motion_timing or {}),
        "simulation_timeline": simulation_timeline,
        "input_fingerprint": (
            json.loads(input_fingerprint.to_json())
            if input_fingerprint is not None and callable(getattr(input_fingerprint, "to_json", None))
            else None
        ),
        "scanner_contract": contract_payload,
        "native_measurability": native_view,
        "heatmap": native_view.get("heatmap"),
        "simulation": dict(simulation or {}),
        "export_gate": dict(export_gate or {}),
        # Diagnostic mode: an infeasible plan is still worth inspecting in the
        # GUI, but the view model keeps the banner red and the export closed.
        "plan_diagnostic": dict(plan_diagnostic or {}),
        "tracker_match": dict(tracker_match or {}),
        "readiness": readiness,
    }


def _default_fidelity_level(args: argparse.Namespace) -> str:
    """Reads ``fidelity.default_level`` instead of assuming ``mid``.

    A ribbon replan that carries no explicit tier must land on the same tier a
    plain ``run`` would, otherwise a configuration whose default is ``high``
    silently drops to ``mid`` after the first GUI replan.
    """
    try:
        directory, paths = _resolve_paths(args)
        return load_config(
            directory,
            paths=paths,
            overrides=tuple(args.overrides or ()),
            fidelity_level=None,
        ).fidelity_level
    except (CliError, ConfigError, OSError, ValueError, KeyError):
        # The replan itself re-loads and reports the real failure; this is only
        # a tier-name lookup, so a broken file must not fail twice.
        return "mid"


#: Workpiece keys owned by the Studio's imported part once one is planned.
_STUDIO_PART_KEYS = (
    "cell.scene.workpiece_mesh_path=",
    "cell.scene.workpiece_format=",
    "cell.scene.workpiece_translation_mm=",
)


def _write_binary_stl(path: Path, vertices: Any, triangles: Any) -> None:
    """Writes a little-endian binary STL (facet normals from the winding)."""
    points = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal, axis=1)
    length[length <= 0.0] = 1.0
    normal = normal / length[:, None]
    record = np.zeros(
        len(faces),
        dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")],
    )
    record["n"] = normal
    record["v"] = np.stack([a, b, c], axis=1)
    with open(path, "wb") as handle:
        handle.write(b"InspectStudio studio part (posed)".ljust(80, b" "))
        handle.write(np.uint32(len(faces)).tobytes())
        handle.write(record.tobytes())


#: Keys owned by the Studio's external axes/fixtures once they are planned.
_STUDIO_EXTERNAL_OBSTACLE_KEY = "cell.scene.obstacle_mesh_paths"


def _route_studio_external(
    args: argparse.Namespace, params: Mapping[str, Any]
) -> List[str]:
    """Bakes Studio external axes/fixtures into planner obstacle files.

    The Studio scene graph resolves every turntable / linear rail / fixture to
    a world-space mesh for its collision probe and occlusion tests.  Planning
    must see the same bodies: each mesh is written as a binary STL under
    ``<out>/studio_external`` and passed to the planner through the existing
    ``cell.scene.obstacle_mesh_paths`` override (world coordinates are already
    baked in, so no translation override is needed).
    """
    raw = params.get("external_obstacles")
    if not isinstance(raw, (list, tuple)) or not raw:
        return []
    out_dir = Path(getattr(args, "out", None) or "results/studio") / "studio_external"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            continue
        try:
            vertices = np.asarray(item.get("vertices"), dtype=float).reshape(-1, 3)
            triangles = np.asarray(item.get("triangles"), dtype=np.int64).reshape(-1, 3)
        except (TypeError, ValueError):
            continue
        if len(vertices) == 0 or len(triangles) == 0:
            continue
        raw_id = str(item.get("id") or f"external_{index}")
        safe_id = "".join(
            char if (char.isalnum() or char in "_.-") else "_" for char in raw_id
        ) or f"external_{index}"
        path = out_dir / f"{safe_id}.stl"
        _write_binary_stl(path, vertices, triangles)
        paths.append(path.resolve().as_posix())
    if not paths:
        return []
    return [f"{_STUDIO_EXTERNAL_OBSTACLE_KEY}={json.dumps(paths)}"]


def _route_studio_part(
    args: argparse.Namespace,
    part_plan: Mapping[str, Any],
    level: str,
    coverage_threshold: float,
    *,
    carried_points: Optional[Sequence[Any]] = None,
) -> Tuple[List[str], Optional[str], Dict[str, Any]]:
    """Turns the Studio's imported part into planner inputs.

    The Studio used to plan the configured workpiece (the reference stand-in
    box and its 3x3 targets) no matter which part the operator had imported,
    while the scan overlay on screen was computed on the imported part.  The
    part now reaches the planner exactly as it is shown:

    * the file is loaded with the planner's own B-rep tolerance, the import
      translation is applied, and the operator's workpiece pose (gizmo) is
      baked in.  With an identity pose the original file is routed with a
      translation override; otherwise the posed mesh is written as a binary
      STL under ``<out>/studio_part`` and that file is routed;
    * without ``--target-spec`` a default spec is generated from that same
      mesh (:func:`target_spec.auto_target_spec_from_mesh`) and written next
      to it, so the report points at the exact targets that were planned.

    Returns:
        ``(overrides, target_spec_path, provenance)``.
    """
    from sim.scene_builder import SceneBuilder

    from .target_spec import auto_target_spec_from_mesh

    raw = str(part_plan.get("path") or "").strip()
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.is_file():
        raise CliError(
            "FILE_MISSING",
            f"imported part does not exist: {path}",
            {"field": "studio.part_path", "path": str(path)},
        )
    suffix = path.suffix.upper()
    if suffix not in _PART_FORMATS:
        raise CliError(
            "CONFIG_INVALID",
            f"unsupported part format {suffix or '(none)'}",
            {"field": "studio.part_path", "path": str(path)},
        )
    translation = [float(value) for value in (part_plan.get("translation") or (0.0, 0.0, 0.0))]
    pose = np.asarray(part_plan.get("pose") if part_plan.get("pose") is not None else np.eye(4),
                      dtype=float).reshape(4, 4)
    if len(translation) != 3 or not all(math.isfinite(v) for v in translation) or not np.all(
        np.isfinite(pose)
    ):
        raise CliError(
            "CONFIG_INVALID",
            "imported part placement must be finite",
            {"field": "studio.part_pose"},
        )
    directory, paths = _resolve_paths(args)
    config = load_config(
        directory, paths=paths, overrides=tuple(args.overrides or ()), fidelity_level=level
    )
    loaded = SceneBuilder(config.brep_triangulation_tolerance_mm()).load_mesh(str(path))
    vertices = np.asarray(loaded.vertices, dtype=float).reshape(-1, 3) + np.asarray(translation)
    triangles = np.asarray(loaded.triangles, dtype=np.int64).reshape(-1, 3)
    out_dir = Path(getattr(args, "out", None) or "results/studio") / "studio_part"
    out_dir.mkdir(parents=True, exist_ok=True)
    posed = not np.allclose(pose, np.eye(4), atol=1e-12)
    if posed:
        vertices = vertices @ pose[:3, :3].T + pose[:3, 3]
        # The planner reads the STL back as float32; sample on those values.
        vertices = vertices.astype(np.float32).astype(float)
        mesh_path = out_dir / f"{path.stem}_posed.stl"
        _write_binary_stl(mesh_path, vertices, triangles)
        overrides = [
            f"cell.scene.workpiece_mesh_path={mesh_path.resolve().as_posix()}",
            "cell.scene.workpiece_format=STL",
            "cell.scene.workpiece_translation_mm=[0.0, 0.0, 0.0]",
        ]
    else:
        mesh_path = path
        overrides = [
            f"cell.scene.workpiece_mesh_path={path.as_posix()}",
            f"cell.scene.workpiece_format={_PART_FORMATS[suffix]}",
            f"cell.scene.workpiece_translation_mm={json.dumps(translation)}",
        ]
    spec_path = getattr(args, "target_spec", None)
    auto = not spec_path
    sample_count = None
    if auto:
        # A workpiece turntable presents the whole part to the scanner, so
        # the default target set samples all outward-facing facets (front,
        # back, edges) instead of only the upward/robot-facing face.
        document = auto_target_spec_from_mesh(
            vertices,
            triangles,
            coverage_threshold=coverage_threshold,
            source=path.name,
            fallback_to_side=True,
            all_faces=True,
            max_points=96,
        )
        sample_count = len(document["targets"][0]["points_mm"])
        spec_file = out_dir / f"{path.stem}_auto_targets.json"
        spec_file.write_text(
            json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        spec_path = str(spec_file)
    final_vertices = np.asarray(vertices, dtype=float).reshape(-1, 3)
    # The turntable carries the part *and* its fixture, so its pivot is the
    # minimum-enclosing-circle centre of that combined footprint: the spin
    # radius is then as small as possible, keeping the carried assembly clear
    # of the fixed cell bodies (robot base column) through a full turn.
    point_sets: List[np.ndarray] = []
    if len(final_vertices):
        point_sets.append(final_vertices[:, :2])
    for item in carried_points or ():
        extra = np.asarray(item, dtype=float)
        if extra.ndim == 2 and extra.shape[1] >= 2 and len(extra):
            point_sets.append(extra[:, :2])
    center = minimum_enclosing_circle_center(np.vstack(point_sets)) if point_sets else None
    if center is not None:
        pivot = [float(center[0]), float(center[1])]
    else:  # pragma: no cover - empty mesh rejected by loader
        pivot = [0.0, 0.0]
    provenance = {
        "source_path": str(path),
        "mesh_path": str(mesh_path),
        "posed": bool(posed),
        "translation_mm": translation,
        "target_spec": str(spec_path),
        "auto_targets": bool(auto),
        "auto_sample_count": sample_count,
        "turntable_pivot": pivot,
    }
    return overrides, str(spec_path), provenance


def _studio_replan(
    args: argparse.Namespace,
    params: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    """Replans from ribbon parameters, rejecting the request on any error."""
    level = str(
        params.get("fidelity")
        or getattr(args, "fidelity", None)
        or _default_fidelity_level(args)
    )
    studio_args = argparse.Namespace(**vars(args))
    loaded_urdf = params.get("urdf_path") if isinstance(params, Mapping) else None
    if isinstance(loaded_urdf, str) and loaded_urdf.strip():
        studio_args.urdf = loaded_urdf
    studio_args.target_coverage = float(params.get("target_coverage", args.target_coverage))
    sensor = params.get("sensor")
    if sensor in SENSOR_TYPES:
        studio_args.sensor = str(sensor)
    safety = float(params.get("safety_margin_mm", 5.0))
    n_min = int(params.get("tracker_n_min", 4))
    matched_raw = params.get("tracker_min_matched")
    matched_min = (
        int(matched_raw)
        if isinstance(matched_raw, (int, float)) and not isinstance(matched_raw, bool)
        and int(matched_raw) >= 1
        else None
    )
    base_overrides = [str(value) for value in (getattr(args, "overrides", None) or [])]
    part_plan = params.get("part_plan")
    part_provenance: Optional[Dict[str, Any]] = None
    if isinstance(part_plan, Mapping) and str(part_plan.get("path") or "").strip():
        # The imported part replaces whatever workpiece the launch configured
        # (including a --part-offset translation, which the GUI already
        # applied when it loaded the part).
        base_overrides = [
            item for item in base_overrides if not item.startswith(_STUDIO_PART_KEYS)
        ]
        carried_points = [
            item.get("vertices")
            for item in (params.get("external_obstacles") or ())
            if isinstance(item, Mapping) and _is_carried_obstacle(item)
            and item.get("vertices") is not None
        ]
        part_overrides, spec_path, part_provenance = _route_studio_part(
            studio_args,
            part_plan,
            level,
            float(studio_args.target_coverage),
            carried_points=carried_points,
        )
        base_overrides += part_overrides
        studio_args.target_spec = spec_path
        # Default Studio workcell: a workpiece turntable carrying both the
        # part and the checking fixture, free to rotate 360 deg.  The pivot is
        # the part's own footprint centre (never hard-coded), and an explicit
        # robot.external_axes override from the launch/command line always wins.
        configured_axes = any(
            str(item).startswith("robot.external_axes")
            for item in (getattr(args, "overrides", None) or [])
        )
        pivot = (part_provenance or {}).get("turntable_pivot")
        if not configured_axes and isinstance(pivot, (list, tuple)) and len(pivot) == 2:
            axis_spec = [
                {
                    "id": "door_turntable",
                    "kind": "rotational",
                    "limit_min": -math.pi,
                    "limit_max": math.pi,
                    "enabled": True,
                    "carried_object": True,
                    "mount_pose": {
                        "position_mm": [float(pivot[0]), float(pivot[1]), 0.0],
                        "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
                    },
                    "grid_step": math.pi / 4.0,
                    "grid_max": 16,
                }
            ]
            base_overrides.append("robot.external_axes=" + json.dumps(axis_spec))
    external_overrides = _route_studio_external(studio_args, params)
    if external_overrides:
        base_overrides = [
            item
            for item in base_overrides
            if not item.startswith(_STUDIO_EXTERNAL_OBSTACLE_KEY + "=")
        ]
        base_overrides += external_overrides
    safety_override = f"robot.collision.safety_margin_mm={safety}"
    tracker_override = f"fidelity.levels.{level}.tracker_n_min={n_min}"
    matched_override = (
        f"fidelity.levels.{level}.tracker_min_matched={matched_min}"
        if matched_min is not None
        else None
    )
    tracker_overrides = (
        [tracker_override, matched_override]
        if matched_override is not None
        else [tracker_override]
    )
    # The ribbon's 「启用遮挡判据」 switch marks the plan dirty and promises
    # "关闭后退化为仅视场/景深筛选", but the value was never forwarded: every
    # replan silently used the tier's configured occlusion setting.
    occlusion_overrides: List[str] = []
    if params.get("occlusion") is not None:
        occlusion = "true" if bool(params.get("occlusion")) else "false"
        occlusion_overrides.append(
            f"fidelity.levels.{level}.occlusion.enabled={occlusion}"
        )
    studio_args.overrides = (
        base_overrides + [safety_override] + tracker_overrides + occlusion_overrides
    )
    try:
        planned = _replan_payload(studio_args, level)
    except (CliError, ValueError, KeyError):
        # The tracker thresholds may be absent from a custom fidelity file;
        # retry without them.  The occlusion switch is kept: every tier
        # carries an ``occlusion`` block, and dropping it here would plan with
        # a setting the operator explicitly turned off.
        studio_args.overrides = base_overrides + [safety_override] + occlusion_overrides
        planned = _replan_payload(studio_args, level)
    if planned is not None and part_provenance is not None:
        # Lets the ribbon say *what* was planned (the imported file and
        # whether its targets were auto-generated) next to the result.
        planned["studio_part_plan"] = part_provenance
    return planned


_TIME_LAW_METHODS = {
    "trapezoidal": core.TimeLawMethod.trapezoidal,
    "scurve": core.TimeLawMethod.scurve,
}


def _build_motion_timing(
    args: argparse.Namespace, config: LoadedConfig, trajectory: Any
) -> Optional[Dict[str, Any]]:
    """Side-channel timing estimate; null limits skip instead of guessing."""
    name = getattr(args, "time_law", "off") or "off"
    if name == "off":
        return None
    assume = bool(getattr(args, "time_law_assume", False))
    velocity, acceleration, jerk = config.motion_limits(assume=assume)
    source, missing = config.motion_limits_status(assume=assume)
    if velocity is None or acceleration is None or (name == "scurve" and jerk is None):
        timing = core.MotionTiming()
        timing.method = name
        timing.status = "skipped"
        timing.skip_reason = missing or "motion limits unavailable"
        return json.loads(timing.to_json())
    payload = core.compute_time_law(
        trajectory, _TIME_LAW_METHODS[name], velocity, acceleration, jerk or []
    )
    result = json.loads(payload.to_json())
    result["source"] = source
    return result


def _run_studio_workbench(args: argparse.Namespace, config: LoadedConfig) -> int:
    """Opens the Studio ribbon with **no plan** and no deliverable evidence.

    The scene is built from configuration exactly as a planned run would build
    it, so the operator can inspect the workcell while choosing the target.
    Planning, simulation validation and export are deferred until the operator
    presses 开始规划 (F5); the queued ``on_replan`` callback then performs the
    same ``_plan_core`` pipeline a headless run uses, with no second copy.
    """
    try:
        studio_gui = _load_studio()
    except Exception as exc:  # a missing GUI must fail before any planning
        _log(f"studio workspace unavailable: {type(exc).__name__}: {exc}")
        return 1

    profile, profile_payload = build_fidelity_profile(config, config.fidelity_level)
    # Default workcell for the interactive workbench: an AUBO i10 arm and a
    # stamped car-door inner panel placed on the bench.  Explicit --urdf /
    # --part always win, and plan-on-start runs keep the configured scenario so
    # headless planning contracts are unchanged.
    urdf_path = getattr(args, "urdf", None)
    part_path = str(getattr(args, "part", None) or "")
    part_offset = getattr(args, "plan_part_offset", None)
    if not getattr(args, "plan_on_start", False):
        repo_root = Path(__file__).resolve().parents[2]
        if not urdf_path:
            default_urdf = repo_root / "resources" / "URDF" / "aubo_i10" / "aubo_i10.urdf"
            if default_urdf.is_file():
                urdf_path = str(default_urdf)
                args.urdf = urdf_path
        if not part_path:
            # The default car-door asset is already authored upright at its
            # fixture pose (world millimetres), so no extra offset is applied.
            default_part = repo_root / "configs" / "car_door_inner_panel.stl"
            if default_part.is_file():
                part_path = str(default_part)
                args.part = part_path
                args.plan_part_offset = part_offset
    scenario = build_scenario(
        config,
        args.sensor,
        profile=profile,
        profile_payload=profile_payload,
        target_spec_path=getattr(args, "target_spec", None),
        urdf_path=urdf_path,
    )
    dof = int(scenario.chain.dof())
    identity = [[1.0 if row == col else 0.0 for col in range(4)] for row in range(4)]
    level = config.fidelity_level
    sensor = getattr(args, "sensor", None) or "area_structured_light"
    tier = build_fidelity_profile(config, level)[1]
    default_target_coverage = float(getattr(args, "target_coverage", 1.0))
    if not getattr(args, "plan_on_start", False):
        # The default interactive workcell carries the door on a turntable
        # with the checking fixture clamped around its edges.  A few target
        # samples sit inside clamp geometry and are physically unmeasurable,
        # so a strict 100% gate would reject an otherwise complete plan; 95%
        # is the documented default target for that scene (the operator can
        # still raise it to 1.0 in the ribbon).
        default_target_coverage = min(default_target_coverage, 0.95)
    parameters = {
        "target_coverage": default_target_coverage,
        "safety_margin_mm": float(config.safety_margin_mm()),
        "tracker_n_min": int(tier.get("tracker_n_min") or 4),
        "tracker_min_matched": int(config.tracker_min_matched(level)),
        "occlusion": bool(tier.get("occlusion_enabled", True)),
        "sensor": str(sensor),
        "joint_limits": [list(pair) for pair in _joint_limits(config)],
    }
    payload: Dict[str, Any] = {
        # Geometry is authoritative even with no plan: the operator must see
        # the real workcell while choosing target parameters.
        "scene_dataset": scenario.dataset,
        # An EMPTY coverage mapping is deliberate: StudioViewModel.seed_plan
        # treats a non-empty coverage with zero stations as a ready plan.
        "coverage_payload": {},
        "trajectory_payload": {
            "waypoints": [], "segments": [], "measurement_station_count": 0,
        },
        "marker_visibility": {},
        "link_frames": [[row[:] for row in identity] for _ in range(dof + 1)],
        "station_link_frames": [],
        "station_joint_angles": [],
        "station_external_axis_values": [],
        "turntable": (
            {"enabled": True, "axis_id": "door_turntable", "angle_deg": 0.0}
            if not getattr(args, "plan_on_start", False)
            else None
        ),
        "fidelity_level": level,
        "sensor": sensor,
        "parameters": parameters,
        "sensors_json": config.sensors_json(),
        "fidelity_json": config.fidelity_json(),
        "flange_to_sensor": _flange_to_sensor_payload(config),
        "motion_timing": {},
        "simulation_timeline": None,
        "input_fingerprint": None,
        "scanner_contract": {},
        "native_measurability": {},
        "heatmap": None,
        "simulation": {},
        "export_gate": {"allowed": False, "blocking_reasons": ["PLAN_REQUIRED"]},
        "plan_diagnostic": {},
        "tracker_match": {},
    }
    result = studio_gui.run_studio(
        payload,
        on_replan=lambda params: _studio_replan(args, params),
        urdf_path=str(urdf_path or ""),
        initial_views=tuple(getattr(args, "views", []) or []),
        part_path=str(part_path or ""),
        part_offset=part_offset,
    )
    return 0 if result.get("status") != "degraded" else 2


def _video_fps_option(value: Any, flag: str) -> float:
    """Validates a video frame-rate option before planning or rendering.

    ``argparse`` accepts ``nan``/``inf`` for ``type=float``; ``--fps 0`` used
    to fall back to 8.0 through ``or 8.0`` and NaN was clamped to 1.0.
    """
    try:
        fps = float(value)
    except (TypeError, ValueError) as exc:
        raise CliError(
            "CONFIG_INVALID",
            f"{flag} must be a finite number greater than 0, got {value!r}",
            {"field": "video.fps", "flag": flag, "value": str(value)},
        ) from exc
    if not math.isfinite(fps) or fps <= 0.0:
        raise CliError(
            "CONFIG_INVALID",
            f"{flag} must be a finite number greater than 0, got {value!r}",
            {"field": "video.fps", "flag": flag, "value": str(value)},
        )
    return fps


def _video_dimension_option(value: Any, flag: str) -> int:
    """Validates ``--width``/``--height`` instead of silently clamping them."""
    try:
        dimension = int(value)
    except (TypeError, ValueError) as exc:
        raise CliError(
            "CONFIG_INVALID",
            f"{flag} must be a positive integer, got {value!r}",
            {"field": f"video.{flag.lstrip('-')}", "flag": flag, "value": str(value)},
        ) from exc
    if dimension <= 0:
        raise CliError(
            "CONFIG_INVALID",
            f"{flag} must be a positive integer, got {value!r}",
            {"field": f"video.{flag.lstrip('-')}", "flag": flag, "value": str(value)},
        )
    return dimension


def _render_run_plan_video(
    payload: Mapping[str, Any], path: str, fps: float
) -> Dict[str, Any]:
    """Renders ``--plan-video`` and returns a JSON-safe status record.

    A rendering failure is recorded (``status=failed`` with the error) instead
    of being logged and dropped: the run report and stdout must state whether
    the requested video exists.
    """
    from .plan_video import PlanVideoError, render_plan_video

    try:
        summary = render_plan_video(payload, path, fps=fps)
    except (PlanVideoError, OSError) as exc:
        _log(f"plan video failed: {type(exc).__name__}: {exc}")
        return {
            "status": "failed",
            "requested_path": path,
            "path": None,
            "format": Path(path).suffix.lstrip(".").lower() or None,
            "error": str(exc),
            "error_type": type(exc).__name__,
        }
    _log(
        "plan video written: "
        f"{summary['path']} ({summary['frame_count']} frames, "
        f"{summary['width']}x{summary['height']})"
    )
    return {"status": "rendered", "requested_path": path, **summary}


def _maybe_auto_spec_for_studio_start(
    args: argparse.Namespace, config: LoadedConfig
) -> Optional[Dict[str, Any]]:
    """Auto-generates a target spec for ``--studio --plan-on-start --part``.

    An interactive Studio session auto-generates targets for an imported part
    via :func:`_route_studio_part`.  ``--plan-on-start`` enters ``_plan_core``
    directly, so without the same auto-spec it would fail with
    ``CONFIG_INVALID`` while pressing F5 in the same session succeeds.
    """
    if not (
        getattr(args, "studio", False)
        and not args.headless
        and getattr(args, "plan_on_start", False)
        and getattr(args, "part", None)
        and not getattr(args, "target_spec", None)
    ):
        return None
    _overrides, spec_path, provenance = _route_studio_part(
        args,
        {
            "path": args.part,
            "translation": getattr(args, "plan_part_offset", None) or [0.0, 0.0, 0.0],
        },
        config.fidelity_level,
        float(args.target_coverage),
    )
    args.target_spec = spec_path
    return provenance


def _command_run(args: argparse.Namespace) -> int:
    """``run``: the complete closed loop."""
    # Interactive Studio without an explicit --config opens the dedicated
    # demonstration workcell: upright car door on a checking fixture, AUBO i10
    # arm and a Tracker placed to see the tool ball cage over the panel.  The
    # reference configs/cell.json stays untouched for offline golden runs.
    if (
        getattr(args, "studio", False)
        and not args.headless
        and not getattr(args, "plan_on_start", False)
        and getattr(args, "config", None) is None
    ):
        studio_config = Path(__file__).resolve().parents[2] / "configs" / "studio" / "cell.json"
        if studio_config.is_file():
            args.config = str(studio_config)
    _apply_part_as_workpiece(args)
    video_path_raw = getattr(args, "plan_video", None)
    video_path: Optional[str] = None
    video_fps: Optional[float] = None
    if video_path_raw is not None:
        video_path = str(video_path_raw)
        if not video_path.strip():
            raise CliError(
                "CONFIG_INVALID",
                "--plan-video needs a file path (for example plan_preview.gif)",
                {"field": "video.path", "flag": "--plan-video"},
            )
        video_fps = _video_fps_option(getattr(args, "video_fps", 8.0), "--video-fps")
        if Path(video_path).is_dir():
            raise CliError(
                "CONFIG_INVALID",
                f"--plan-video points to a directory: {video_path!r}; "
                "pass a file path such as plan_preview.gif",
                {"field": "video.path", "flag": "--plan-video", "path": video_path},
            )
    config = _load(args)
    backend = _resolve_backend(args.backend)

    # The Studio is an interactive workbench: opening it must never silently
    # plan a target the operator has not selected. Scripted users can opt back
    # into the legacy behaviour with --plan-on-start.
    if (
        getattr(args, "studio", False)
        and not args.headless
        and not getattr(args, "plan_on_start", False)
    ):
        return _run_studio_workbench(args, config)

    if not 0.0 < float(args.target_coverage) <= 1.0:
        raise CliError(
            "CONFIG_INVALID",
            f"--target-coverage must be in (0, 1], got {args.target_coverage}",
            {"field": "planner.target_coverage", "value": args.target_coverage},
        )

    part_provenance = _maybe_auto_spec_for_studio_start(args, config)
    planned = _plan_core(args, config, backend=backend)
    scenario = planned["scenario"]
    filter_report = planned["filter_report"]
    visible_indices = planned["visible_indices"]
    coverage = planned["coverage"]
    trajectory = planned["trajectory"]
    timing = planned["timing"]
    marker_visibility = planned["marker_visibility"]
    motion_timing = _build_motion_timing(args, config, trajectory)

    verification, probe_skipped = (None, None)
    if args.verify_cuda:
        verification, probe_skipped = _verify_cuda(config)
        if probe_skipped is not None:
            _log(f"--verify-cuda skipped gracefully: {probe_skipped}")

    out_dir = Path(args.out) if args.out else None
    png_path: Optional[Path] = Path(args.screenshot) if args.screenshot else None
    if png_path is None and out_dir is not None and (args.headless or not args.visualize):
        png_path = out_dir / "scene.png"

    # Build the immutable run evidence before opening Studio so the GUI cannot
    # replay a payload that is missing the validator/gate decision.
    outcome = PlanningOutcome(
        config=config,
        scenario=scenario,
        backend=backend,
        visibility=filter_report,
        visible_indices=visible_indices,
        trajectory=trajectory,
        coverage=coverage,
        timing=timing,
        cuda_verification=verification,
        visualization=None,
        backend_probe_skipped=probe_skipped,
        motion_timing=motion_timing,
        input_fingerprint=planned.get("input_fingerprint"),
        current_fingerprint=planned.get("current_fingerprint"),
        simulation_context=planned.get("simulation_context"),
        scanner_contract=planned.get("scanner_contract"),
        native_measurability=planned.get("native_measurability"),
        calibration_verified=bool(planned.get("calibration_verified", False)),
        plan_state="PLAN_READY" if bool(trajectory.valid) else "NO_PLAN",
    )
    try:
        simulation_preview = simulation_pipeline.simulate(
            outcome,
            fingerprint=planned.get("input_fingerprint"),
            coverage_threshold=_coverage_threshold(scenario),
        )
    except Exception as exc:  # report the failure; do not certify replay
        simulation_preview = {
            "status": "not_run",
            "code": "SIMULATION_FAILED",
            "error": f"{type(exc).__name__}: {exc}",
            "timeline_digest": "",
        }
    from .report import _plan_gate_section
    gate_preview = _plan_gate_section(
        outcome, planned.get("input_fingerprint"), simulation_preview
    )["export_gate"]

    # Diagnostic mode (C): an infeasible run still opens the workbench so the
    # operator can inspect the scene and the planner's own warnings. The view
    # model turns this into a red banner and a permanently closed export gate;
    # the report/exit code below stay unchanged. This must be emitted BEFORE
    # the visualization call -- that call is what starts the GUI.
    infeasible = not bool(trajectory.valid)
    infeasible_code, infeasible_message = (
        _infeasibility(
            trajectory,
            len(visible_indices),
            scenario.dataset.get("candidate_generation"),
        )
        if infeasible else ("", "")
    )
    plan_diagnostic: Dict[str, Any] = {
        "infeasible": infeasible,
        "code": infeasible_code,
        "message": infeasible_message,
        "warnings": [str(item) for item in trajectory.warnings],
        "global_coverage": float(coverage.global_coverage),
        "target_coverage": float(args.target_coverage),
        "plan_state": "NO_PLAN" if infeasible else "PLAN_READY",
    }

    # Self-contained payload: used for the automatic export, the optional
    # video and the --out bundle.  Built before the visualization call so an
    # interactive Studio session still has its initial plan exported before
    # the GUI blocks the CLI thread.
    export_payload = _studio_payload(
        args,
        config,
        scenario,
        trajectory,
        coverage,
        marker_visibility,
        config.fidelity_level,
        motion_timing,
        planned.get("input_fingerprint"),
        planned.get("simulation_context"),
        planned.get("scanner_contract"),
        planned.get("native_measurability"),
        simulation_preview,
        gate_preview,
        plan_diagnostic,
        tracker_match=planned.get("tracker_match"),
    )
    if part_provenance is not None:
        export_payload["studio_part_plan"] = part_provenance
    video_record: Optional[Dict[str, Any]] = None
    if video_path is not None:
        video_record = _render_run_plan_video(
            export_payload, video_path, float(video_fps if video_fps is not None else 8.0)
        )
    exported_before_gui = False
    if getattr(args, "studio", False) and not args.headless:
        _auto_export_quietly(export_payload)
        exported_before_gui = True

    visualization = _render_visualization(
        args, scenario, trajectory, coverage, marker_visibility, png_path,
        fidelity_level=config.fidelity_level, config=config,
        motion_timing=motion_timing,
        input_fingerprint=planned.get("input_fingerprint"),
        simulation_context=planned.get("simulation_context"),
        scanner_contract=planned.get("scanner_contract"),
        native_measurability=planned.get("native_measurability"),
        simulation=simulation_preview,
        export_gate=gate_preview,
        plan_diagnostic=plan_diagnostic,
        studio_part_plan=part_provenance,
    )
    outcome.visualization = visualization
    outcome.simulation_verdict = str(simulation_preview.get("status", "not_run"))

    # The timeline above was built from this very outcome; reuse its verdict
    # instead of sampling and validating an identical timeline a second time.
    report = build_report(
        outcome,
        simulation=None if "error" in simulation_preview else simulation_preview,
    )
    if video_record is not None:
        # Recorded before the auto-export/bundle/artefact writes so report.json,
        # plan_bundle.json and stdout all carry the same video status.
        report["plan_video"] = video_record

    extra_files: Dict[str, bytes] = {}
    # A weights file may set ``record_transitions: true`` without the CLI flag;
    # export whenever the policy recorded transitions instead of gating the
    # export on the flag alone (rule policies have no transitions to collect).
    policy_transitions = collect_transitions(planned.get("policies", []))
    if policy_transitions is not None:
        extra_files["transitions.json"] = dumps(policy_transitions).encode("utf-8")

    # Every planning execution auto-exports a portable, digest-sealed bundle.
    # Build it once and share it between the content-addressed export and the
    # ``plan_bundle.json`` sidecar instead of digesting the same document twice.
    bundle_for_sidecar: Optional[Dict[str, Any]] = None
    if not exported_before_gui:
        try:
            from .plan_bundle import build_plan_bundle

            bundle_for_sidecar = build_plan_bundle(export_payload, report)
        except Exception:  # pragma: no cover - serialisation guard
            bundle_for_sidecar = None
        _auto_export_quietly(export_payload, report=report, bundle=bundle_for_sidecar)
    target_tolerance = _coverage_threshold(scenario)
    if abs(float(args.target_coverage) - target_tolerance) > 1e-9:
        _log(
            f"note: --target-coverage {float(args.target_coverage):g} steers the planner; "
            f"the simulation/export gate uses target-spec coverage_threshold "
            f"{target_tolerance:g}"
        )

    if out_dir is not None:
        try:
            from .plan_bundle import build_plan_bundle, dumps as bundle_dumps

            if bundle_for_sidecar is None:
                bundle_for_sidecar = build_plan_bundle(export_payload, report)
            extra_files["plan_bundle.json"] = bundle_dumps(
                bundle_for_sidecar
            ).encode("utf-8")
        except Exception as exc:  # pragma: no cover - serialisation guard
            _log(f"plan bundle sidecar skipped: {type(exc).__name__}: {exc}")

    written: Dict[str, Path] = {}
    if out_dir is not None:
        written = write_artifacts(outcome, out_dir, report=report, extra_files=extra_files)

    coverage_value = float(coverage.global_coverage)
    blocked = sum(1 for segment in trajectory.segments if not segment.collision_free)
    proof_status = str(getattr(trajectory, "collision_proof_status", "partial"))
    proof_complete = bool(report["collision"].get("proof_complete", False))
    _log(
        "plan summary: "
        f"seed={config.seed()} backend={backend} fidelity={config.fidelity_level} "
        f"candidates={len(scenario.candidate_poses)} "
        f"visible={len(visible_indices)} coverage={coverage_value:.6f} "
        f"stations={trajectory.measurement_station_count} collisions={blocked} "
        f"valid={bool(trajectory.valid)} proof_status={proof_status} "
        f"proof_complete={proof_complete} "
        f"fk_capsule_ms={float(timing.get('fk_capsule_ms', 0.0)):.3f} "
        f"collision_ms={float(timing.get('collision_query_ms', 0.0)):.3f}"
    )

    if bool(trajectory.valid):
        if written:
            _log(f"artefacts written to {out_dir}")
        # Design §10.4/§11.2: an export may never be granted by a run whose own
        # report says the gate refused it. ``--require-exportable`` is the
        # machine-checkable form of that rule for CI: the artefacts are already
        # on disk (the report *is* the explanation), but the exit code says the
        # result is not deliverable.
        gate = report.get("export_gate") or {}
        if getattr(args, "require_exportable", False) and not bool(gate.get("allowed")):
            reasons = [str(item) for item in gate.get("blocking_reasons", [])]
            gate_details: Dict[str, Any] = {
                "blocking_reasons": reasons,
                "gate_code": gate.get("code"),
                "warnings": [str(item) for item in gate.get("warnings", [])],
                "plan_version": report.get("plan_version"),
                "artifacts": _artifact_refs(out_dir, written) if written else {},
            }
            if video_record is not None:
                gate_details["plan_video"] = video_record
            raise CliError(
                "EXPORT_BLOCKED",
                "the export gate refused this result: "
                + (", ".join(reasons) if reasons else "no reason reported"),
                gate_details,
            )
        if video_record is not None and video_record.get("status") != "rendered":
            # The plan itself is valid and its artefacts (including the report
            # that records the failed video) are on disk, but the explicit
            # --plan-video request was not fulfilled: never exit 0 for that.
            raise CliError(
                "CONFIG_INVALID",
                f"plan video was not written: {video_record.get('error')}",
                {
                    "stage": "run.plan_video",
                    "field": "video.path",
                    "path": video_record.get("requested_path"),
                    "error": video_record.get("error"),
                    "error_type": video_record.get("error_type"),
                    "plan_version": report.get("plan_version"),
                    "plan_video": video_record,
                    "artifacts": _artifact_refs(out_dir, written) if written else {},
                },
            )
        _emit(report)
        return EXIT_OK

    # Infeasible: the run is well formed, the requirement is not satisfiable.
    # The code was already computed for the GUI diagnostic payload; emit the
    # same verdict here so the screen and the JSON cannot disagree.
    code, message = infeasible_code, infeasible_message
    details: Dict[str, Any] = {
        "trajectory_warnings": list(trajectory.warnings),
        "global_coverage": coverage_value,
        "target_coverage": float(args.target_coverage),
        "uncovered_point_ids": list(coverage.uncovered_point_ids),
        "blocked_segment_indices": report["collision"]["blocked_segment_indices"],
        "visible_candidate_count": len(visible_indices),
        "candidate_count": len(scenario.candidate_poses),
        "candidate_generation": scenario.dataset.get("candidate_generation"),
        # The *effective* tier profile, as resolved by the kernel, so an
        # infeasibility verdict can be read back without guessing which
        # threshold actually applied (same shape as report["fidelity"]).
        "fidelity": {
            "level": config.fidelity_level,
            "profile": dict(scenario.profile_payload),
        },
        "infeasible": True,
        # Proves whether an operator could actually see the scene while this
        # verdict was produced. A headless CI run reports false honestly.
        "diagnostic_mode": bool(
            plan_diagnostic["infeasible"]
            and getattr(args, "studio", False)
            and not args.headless
            and visualization.get("status") == "rendered"
        ),
        "visualization_status": str(visualization.get("status") or ""),
    }
    if written:
        details["artifacts"] = _artifact_refs(out_dir, written)
    if video_record is not None:
        details["plan_video"] = video_record
    blocked_indices = report["collision"]["blocked_segment_indices"]
    placement_hint = _workpiece_placement_hint(config, scenario, blocked_indices)
    if (
        placement_hint is None
        and not blocked_indices
        and not list(getattr(trajectory, "waypoints", ()) or ())
        and _workpiece_overlaps_base_keepout(config, scenario)
    ):
        # A zero-station infeasible trajectory has no segment that could be
        # blocked, so the collision-driven hint cannot fire; the placement is
        # still the actionable cause when its bounds enter the base keep-out.
        placement_hint = _workpiece_placement_hint(config, scenario, [0])
    if placement_hint is not None:
        details["placement_hint"] = placement_hint
    _log(f"{code}: {message}")
    if code == "COVERAGE_SHORTFALL":
        _log(
            _coverage_shortfall_detail(
                coverage_value,
                float(args.target_coverage),
                list(coverage.uncovered_point_ids),
                len(coverage.per_point_covered),
            )
        )
    if placement_hint is not None:
        _log(
            f"placement hint [{placement_hint['code']}]: "
            f"{placement_hint['message']}"
        )
    return _emit_error(code, message, details)


def _command_replay(args: argparse.Namespace) -> int:
    """``replay``: re-imports an exported plan bundle and reproduces it."""
    from .plan_bundle import (
        PlanBundleError,
        dumps as bundle_dumps,
        load_plan_bundle,
        reproduce_plan_bundle,
    )
    from .plan_video import PlanVideoError, play_plan_video, render_plan_video

    source = Path(str(args.input))
    try:
        bundle = load_plan_bundle(source)
        payload, summary = reproduce_plan_bundle(bundle)
    except PlanBundleError as exc:
        raise CliError(
            "CONFIG_INVALID",
            exc.message,
            {"code": exc.code, "field": exc.field, "path": str(source)},
        ) from exc

    offset_raw = getattr(args, "part_offset", None)
    translation_override: Optional[List[float]] = None
    if offset_raw not in (None, ""):
        translation_override = _override_workpiece_translation(
            payload, _parse_part_offset(offset_raw)
        )

    out_dir = Path(args.out) if args.out else None
    written: Dict[str, str] = {}
    if out_dir is not None:
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            # ``--out`` naming an existing file (or a path under one) used to
            # escape as exit 5 INTERNAL from cli.main.
            raise CliError(
                "CONFIG_INVALID",
                f"cannot create replay output directory {str(out_dir)!r}: {exc}",
                {"stage": "replay.out", "field": "out", "path": str(out_dir)},
            ) from exc

    video_info: Optional[Dict[str, Any]] = None
    video_path = getattr(args, "video", None)
    should_play = bool(getattr(args, "play", False))
    if should_play and not video_path:
        bundle_dir = source if source.is_dir() else source.parent
        video_path = str(bundle_dir / "plan_preview.gif")
    if video_path:
        fps = _video_fps_option(getattr(args, "fps", 8.0), "--fps")
        width = _video_dimension_option(getattr(args, "width", 960), "--width")
        height = _video_dimension_option(getattr(args, "height", 600), "--height")
        try:
            video_info = render_plan_video(
                payload, video_path, width=width, height=height, fps=fps
            )
        except PlanVideoError as exc:
            raise CliError(
                "CONFIG_INVALID",
                str(exc),
                {"stage": "replay.video", "path": str(video_path)},
            ) from exc

    if out_dir is not None:
        trajectory = payload.get("trajectory_payload") or {}
        coverage = payload.get("coverage_payload") or {}
        timeline = payload.get("simulation_timeline") or {}
        replay_summary: Dict[str, Any] = {"summary": summary, "reproduced": True}
        if translation_override is not None:
            replay_summary["workpiece_translation_mm"] = list(translation_override)
        if video_info is not None:
            replay_summary["video"] = video_info
        files = {
            "replay_summary.json": bundle_dumps(replay_summary).encode("utf-8"),
            "trajectory.json": bundle_dumps(trajectory).encode("utf-8"),
            "coverage.json": bundle_dumps(coverage).encode("utf-8"),
            "timeline.json": bundle_dumps(timeline).encode("utf-8"),
        }
        if isinstance(bundle.get("report"), Mapping):
            files["report.json"] = bundle_dumps(bundle["report"]).encode("utf-8")
        lines = [
            "# InspectStudio 规划结果回放",
            "",
            f"- 结果摘要：`{summary['digest']}`",
            f"- 轨迹摘要：`{summary['trajectory_digest']}`",
            f"- 时间轴摘要：`{summary['timeline_digest'] or '（无）'}`",
            f"- 测量站数：{summary['station_count']}",
            f"- 时间轴帧数：{summary['frame_count']}",
            f"- 全局覆盖率：{summary['coverage'] if summary['coverage'] is not None else '—'}",
            f"- 轨迹有效：{'是' if summary['valid'] else '否'}",
            "",
        ]
        if translation_override is not None:
            lines.append(
                "- 工件平移覆盖："
                + ", ".join(f"{value:g}" for value in translation_override)
                + " mm（仅用于回放/视频显示，不重新规划）"
            )
        if video_info is not None:
            lines.append(
                f"- 规划视频：`{video_info['path']}`（{video_info['frame_count']} 帧，"
                f"{video_info['width']}x{video_info['height']}，{video_info['fps']:g} fps）"
            )
        files["summary.md"] = "\n".join(lines).encode("utf-8")
        try:
            for name, content in files.items():
                target = out_dir / name
                target.write_bytes(content)
                written[name] = str(target)
        except OSError as exc:
            raise CliError(
                "CONFIG_INVALID",
                f"cannot write replay artefacts to {str(out_dir)!r}: {exc}",
                {"stage": "replay.out", "field": "out", "path": str(out_dir)},
            ) from exc
    played = bool(play_plan_video(video_info["path"])) if should_play and video_info else False

    _emit(
        {
            "reproduced": True,
            "summary": summary,
            "input": str(source),
            "artifacts": written,
            "video": video_info,
            "played": played,
            "workpiece_translation_mm": (
                list(translation_override)
                if translation_override is not None
                else _payload_workpiece_translation(payload)
            ),
        }
    )
    return EXIT_OK


def _payload_workpiece_translation(payload: Mapping[str, Any]) -> List[float]:
    dataset = payload.get("scene_dataset")
    workpiece = dataset.get("workpiece") if isinstance(dataset, Mapping) else None
    raw = workpiece.get("translation_mm") if isinstance(workpiece, Mapping) else None
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        try:
            return [float(value) for value in raw]
        except (TypeError, ValueError):
            pass
    return [0.0, 0.0, 0.0]


def _artifact_refs(out_dir: Path, written: Mapping[str, Any]) -> Dict[str, str]:
    """Keeps the caller's ``--out`` path in error envelopes.

    Error details used to report only ``<out_dir.name>/<file>``, dropping any
    parent directories, so an artefact written to a nested or absolute ``--out``
    could not be located from the JSON error alone.
    """
    refs: Dict[str, str] = {}
    for name, path in sorted(written.items()):
        filename = Path(str(path)).name
        refs[str(name)] = str(out_dir / filename)
    return refs


def _sensor_for(scenario: Scenario) -> Any:
    """Returns the scenario's sensor model (created once, cached on the scenario).

    ``Scenario`` caches the model rather than rebuilding it because the sensor
    carries sweep-phase state and the coverage evaluator expects a single
    instance per run.
    """
    return scenario.sensor_model()


# ---------------------------------------------------------------------------
# Calibration and measurement-quality tools
# ---------------------------------------------------------------------------
def _read_json_value(path: str, label: str) -> Any:
    """Reads any JSON document (object, array, ...) with a CLI error envelope."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise CliError(
            "CONFIG_INVALID", f"cannot read {label} {path!r}: {exc}",
            {"stage": label, "path": path},
        ) from exc


def _read_json_document(path: str, label: str) -> Dict[str, Any]:
    document = _read_json_value(path, label)
    if not isinstance(document, dict):
        raise CliError("CONFIG_INVALID", f"{label} must contain a JSON object",
                       {"stage": label, "path": path})
    return document


def _write_result(
    path: Optional[str], payload: Mapping[str, Any], *, stage: str = "cli.write_result"
) -> None:
    """Writes a tool result JSON, creating missing parent directories.

    A missing parent directory or a directory passed as ``--out`` is a caller
    path error; it used to escape as exit 5 INTERNAL from ``cli.write_result``.
    """
    if not path:
        return
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise CliError(
            "CONFIG_INVALID",
            f"cannot write {stage} result {str(path)!r}: {exc}",
            {"stage": stage, "field": "out", "path": str(path)},
        ) from exc


def _command_calibrate(args: argparse.Namespace) -> int:
    from sim import hand_eye

    negative = [int(value) for value in (args.exclude or ()) if int(value) < 0]
    if negative:
        raise CliError(
            "CONFIG_INVALID",
            f"--exclude indices must be non-negative sample indices, got {negative[0]}",
            {"stage": "calibrate", "field": "exclude", "values": negative},
        )
    document = _read_json_document(args.samples, "calibration samples")
    convention = args.convention or document.get("convention", "eye_in_hand")
    try:
        samples = hand_eye.load_samples(args.samples)
        result = hand_eye.solve_hand_eye(
            samples,
            convention=convention,
            exclude=args.exclude,
            auto_outliers=not args.no_outlier_filter,
        )
    except hand_eye.CalibrationError as exc:
        raise CliError("CONFIG_INVALID", str(exc),
                       {"stage": "calibrate", "path": args.samples}) from exc
    payload = hand_eye.calibration_payload(result)
    _write_result(args.out, payload, stage="calibrate")
    _emit(payload)
    return EXIT_OK


def _command_quality(args: argparse.Namespace) -> int:
    from sim import measurement_quality as quality_model

    # ``samples_from_payload`` accepts a bare samples array as well as
    # ``{"samples": [...]}``; reading through ``_read_json_document`` rejected
    # the documented bare-list form before the model ever saw it.
    document = _read_json_value(args.samples, "measurement samples")
    try:
        samples = quality_model.samples_from_payload(document)
        if args.no_fit:
            model = quality_model.default_model()
            fit_payload: Dict[str, Any] = {
                "model": model.to_payload(), "source": "builtin_prior"
            }
        else:
            fit = quality_model.fit_dropout_model(samples)
            model = fit.model
            fit_payload = {**fit.to_payload(), "source": "fitted"}
        distances = [s.distance_mm for s in samples]
        incidence = [s.incidence_deg for s in samples]
        intensities = [s.intensity for s in samples]
        areas = [s.area_mm2 for s in samples]
        coverage = quality_model.effective_coverage(
            model, distances, incidence, intensities, areas
        )
        total_area = max(sum(areas), 1e-12)
        coverage["observed_valid_area_fraction"] = float(
            sum(a for s, a in zip(samples, areas) if s.valid) / total_area
        )
        coverage["model_source"] = fit_payload["source"]
    except (ValueError, TypeError) as exc:
        raise CliError("CONFIG_INVALID", str(exc),
                       {"stage": "quality", "path": args.samples}) from exc
    payload = {"status": "ok", "fit": fit_payload, "coverage": coverage}
    _write_result(args.out, payload, stage="quality")
    _emit(payload)
    return EXIT_OK


def _read_scanner_patch(path: Path) -> Any:
    """Reads a scanner-template edit patch with CLI error envelopes.

    Missing/unreadable files and malformed JSON used to escape as
    ``FileNotFoundError``/``JSONDecodeError`` and surface as exit 5
    ``INTERNAL``; they are caller input errors and must be ``CONFIG_INVALID``
    naming the offending file, matching ``scanner-template import``.
    """
    details = {"stage": "scanner-template.edit", "field": path.name, "path": str(path)}
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise CliError("CONFIG_INVALID", f"patch file not found: {path.name}", details) from exc
    except UnicodeDecodeError as exc:
        raise CliError("CONFIG_INVALID", f"{path.name}: not UTF-8 text ({exc})", details) from exc
    except OSError as exc:
        raise CliError("CONFIG_INVALID", f"cannot read patch file {path.name}: {exc}", details) from exc
    try:
        return json.loads(text)
    except ValueError as exc:
        raise CliError("CONFIG_INVALID", f"{path.name}: invalid JSON ({exc})", details) from exc


def _command_scanner_template(args: argparse.Namespace) -> int:
    """Manage the audited schema-2 Scanner template library."""
    action = str(args.scanner_action)
    if action == "list":
        summaries = scanner_templates.TemplateStore(args.directory).list()
        _emit({"status": "ok", "action": action, "templates": summaries})
        return EXIT_OK

    if action == "new":
        template = scanner_templates.new_template(
            base_preset=args.base_preset,
            template_id=args.template_id,
            sensor_type=args.sensor_type,
        )
        path = scanner_templates.export_template(template, args.out)
        _emit({"status": "ok", "action": action, "path": str(path), "template_id": template["template_id"]})
        return EXIT_OK

    if action == "copy":
        template = scanner_templates.copy_template(
            scanner_templates.import_template(args.source), args.new_id
        )
        path = scanner_templates.export_template(template, args.out)
        _emit({"status": "ok", "action": action, "path": str(path), "template_id": args.new_id})
        return EXIT_OK

    if action == "edit":
        template = scanner_templates.import_template(args.source)
        patch = _read_scanner_patch(Path(args.patch))
        updated, change_set = scanner_templates.edit_template(template, patch, actor=args.actor)
        path = scanner_templates.export_template(updated, args.out)
        _emit({"status": "ok", "action": action, "path": str(path), "change_set": change_set})
        return EXIT_OK

    if action == "import":
        template = scanner_templates.import_template(args.source, sensor_key=args.sensor_key)
        path = scanner_templates.export_template(template, args.out)
        _emit({
            "status": "ok", "action": action, "path": str(path),
            "template_id": template.get("template_id"),
            "compatibility_mode": bool(template.get("audit", {}).get("imported_from_schema_version") == "0.1"),
        })
        return EXIT_OK

    if action == "export":
        source = Path(args.source)
        template = scanner_templates.import_template(source)
        path = scanner_templates.export_template(template, args.out)
        _emit({"status": "ok", "action": action, "path": str(path), "template_id": template.get("template_id")})
        return EXIT_OK

    if action == "save":
        template = scanner_templates.import_template(args.source)
        if getattr(args, "force", False):
            template = scanner_templates.rebase_source_digest(template, args.directory)
        path = scanner_templates.save_template(template, args.directory, overwrite=args.overwrite)
        _emit({"status": "ok", "action": action, "path": str(path), "template_id": template.get("template_id")})
        return EXIT_OK

    raise CliError("CONFIG_INVALID", f"unknown scanner-template action {action!r}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    """Runs the CLI.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        The process exit code (see the module docstring).
    """
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except _UsageError as exc:
        _log(f"invalid arguments: {exc}")
        return _emit_error(
            "CONFIG_INVALID",
            f"invalid arguments: {exc}",
            {"stage": "cli.parse_args"},
        )

    try:
        if args.command == "run":
            return _command_run(args)
        if args.command == "replay":
            return _command_replay(args)
        if args.command == "validate":
            return _command_validate(args)
        if args.command == "schema":
            return _command_schema(args)
        if args.command == "mcp":
            return _command_mcp(args)
        if args.command == "calibrate":
            return _command_calibrate(args)
        if args.command == "quality":
            return _command_quality(args)
        if args.command == "scanner-template":
            return _command_scanner_template(args)
        return _emit_error("INTERNAL", f"unknown subcommand {args.command!r}")
    except ConfigError as exc:
        _log(f"configuration error: {exc.message}")
        return _emit_error(exc.code, exc.message, exc.to_payload()["details"])
    except CliError as exc:
        _log(f"{exc.code}: {exc.message}")
        return _emit_error(exc.code, exc.message, exc.details)
    except core.InspectRuntimeError as exc:
        code, message, details = _core_error_payload(exc)
        _log(f"{code}: {message}")
        return _emit_error(code, message, details)
    except KeyboardInterrupt:  # pragma: no cover - interactive
        return _emit_error("INTERNAL", "interrupted")
    except Exception as exc:  # pragma: no cover - defensive
        _log(f"INTERNAL: {type(exc).__name__}: {exc}")
        return _emit_error(
            "INTERNAL",
            f"{type(exc).__name__}: {exc}",
            {"stage": "cli.main"},
        )


if __name__ == "__main__":  # pragma: no cover - module entry point
    sys.exit(main())
