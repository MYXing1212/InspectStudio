# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Config resolution: one pass over the config, two outlets.

Run from the repository root:
    python -m pytest tests/test_t05_config_resolution.py -v

The fallback warnings used to be built inside each resolver lambda as
``"[" + module + "] WARN ..."`` while the structured view did not exist at all.
Three defects came out of that:

    1. a double bracket -- the helper wrapped a module name the caller had
       already wrapped, 39 of 41 lines;
    2. two different devices' identically named fields rendered the same text
       (``max_incidence_deg`` for the area sensor and for the multi-line sensor),
       so a reader could not tell which device the fallback applied to;
    3. the fidelity fields were resolved TWICE per run, because ``cli.py`` built
       the profile and then asked the checker to rebuild it from the level text.

The fix is a single ``ConfigResolutionLog`` whose ``Warnings()`` and
``ValueSourcesJson()`` both render from one ``std::vector<ResolvedValue>``. The
tests below pin the three properties that make that claim checkable:

    * both outlets describe the same number of fields, from one pass;
    * every warning line carries exactly one scope bracket, and the scope names
      the device;
    * the CLI path resolves the fidelity fields once instead of twice.

Every subprocess assertion redirects file descriptor 2 to a real file handle on
purpose. ``contextlib.redirect_stderr`` and pytest's ``capsys`` replace
``sys.stderr``, which is a Python object; ``std::cerr`` writes to file
descriptor 2 and never passes through it, so those two would silently capture
nothing and the count assertion would be vacuous.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import inspect_core as core

ROOT = Path(__file__).resolve().parents[1]

#: A warning line is ``[<scope>] ...`` with exactly one bracket pair.
WARNING_LINE_RE = re.compile(r"^\[[^\[\]]+\] ")
DOUBLE_BRACKET = "[["

#: The three fidelity fields that made the duplicate-parse defect visible.
FIDELITY_FIELDS = ("tracker_n_min", "noncoplanarity_threshold",
                   "coverage_tolerance")


# ---------------------------------------------------------------------------
# Fixtures: a sparse but structurally valid configuration set
# ---------------------------------------------------------------------------
def _sparse_configs() -> dict:
    """Strips every field the resolver has to fall back on.

    The fields are *removed* rather than set to null so the result is still a
    runtime-ready configuration: the point is to exercise the resolver, not the
    placeholder validator. Values are irrelevant to these tests -- only which
    fields are missing.
    """
    sensors = json.loads((ROOT / "configs" / "sensors.json").read_text("utf-8"))
    sensors["sensors"] = {
        "area_structured_light": {},
        "multi_line_structured_light": {},
    }
    sensors.pop("simulation_assumptions", None)

    fidelity = json.loads((ROOT / "configs" / "fidelity.json").read_text("utf-8"))
    for tier in ("low", "mid", "high"):
        for key in FIDELITY_FIELDS:
            fidelity["levels"][tier][key] = None
    fidelity.pop("simulation_assumptions", None)

    cell = json.loads((ROOT / "configs" / "cell.json").read_text("utf-8"))
    cell["simulation_assumptions"] = {}

    return {
        "cell": json.dumps(cell),
        "sensors": json.dumps(sensors),
        "fidelity": json.dumps(fidelity),
    }


def _real_configs() -> dict:
    return {
        name: (ROOT / "configs" / f"{name}.json").read_text("utf-8")
        for name in ("cell", "sensors", "fidelity")
    }


#: Probe run in a subprocess so ``std::cerr`` reaches a real file descriptor.
#:
#: ``mode == "before"`` reproduces the old CLI shape: the profile is built and
#: the checker is then handed the level text, which makes it resolve the same
#: fidelity fields again. ``mode == "after"`` is the new shape: the profile is
#: built once and handed over.
_PROBE = r"""
import json
import sys

import inspect_core as core

root, mode = sys.argv[1], sys.argv[2]

sensors = json.loads(open(root + "/configs/sensors.json", encoding="utf-8").read())
sensors["sensors"] = {"area_structured_light": {}, "multi_line_structured_light": {}}
sensors.pop("simulation_assumptions", None)

fidelity = json.loads(open(root + "/configs/fidelity.json", encoding="utf-8").read())
for tier in ("low", "mid", "high"):
    for key in ("tracker_n_min", "noncoplanarity_threshold", "coverage_tolerance"):
        fidelity["levels"][tier][key] = None
fidelity.pop("simulation_assumptions", None)

cell = json.loads(open(root + "/configs/cell.json", encoding="utf-8").read())
cell["simulation_assumptions"] = {}

sensors_text = json.dumps(sensors)
fidelity_text = json.dumps(fidelity)
cell_text = json.dumps(cell)

print("@@fidelity", file=sys.stderr, flush=True)
payload = json.loads(core.make_fidelity_profile_json(fidelity_text, "mid"))
profile = core.FidelityProfile()
profile.level = core.FidelityLevel.MID
for name, payload_key in (
    ("tracker_n_min", "tracker_n_min"),
    ("noncoplanarity_threshold", "noncoplanarity_threshold"),
    ("coverage_tolerance", "coverage_tolerance"),
    ("occlusion_enabled", "occlusion_enabled"),
    ("occlusion_ray_cast", "occlusion_ray_cast"),
    ("occlusion_margin_mm", "occlusion_margin_mm"),
):
    value = payload.get(payload_key)
    if value is not None:
        setattr(profile, name, value)

print("@@checker", file=sys.stderr, flush=True)
if mode == "before":
    core.make_tracker_visibility_checker(cell_text, fidelity_text, "mid", "cpu")
else:
    core.make_tracker_visibility_checker(cell_text, profile, "cpu")

print("@@sensor_area", file=sys.stderr, flush=True)
core.make_area_sensor(sensors_text)
print("@@sensor_multiline", file=sys.stderr, flush=True)
core.make_multiline_sensor(sensors_text)
print("@@end", file=sys.stderr, flush=True)
"""


def probe(tmp_path: Path, mode: str) -> tuple:
    """Runs the probe, returns ``(total, {scope: count}, raw_lines)``."""
    log = tmp_path / f"stderr_{mode}.txt"
    with open(log, "wb") as handle:
        completed = subprocess.run(
            [sys.executable, "-", str(ROOT), mode],
            input=_PROBE,
            text=True,
            stdout=subprocess.DEVNULL,
            stderr=handle,
            cwd=str(ROOT),
            timeout=300.0,
        )
    assert completed.returncode == 0, log.read_text("utf-8", errors="replace")

    lines = log.read_text("utf-8", errors="replace").splitlines()
    counts: dict = {}
    scope = None
    for line in lines:
        if line.startswith("@@"):
            scope = line[2:].strip()
            counts.setdefault(scope, 0)
            continue
        if WARNING_LINE_RE.match(line):
            counts[scope] = counts.get(scope, 0) + 1
    total = sum(counts.get(name, 0) for name in
                ("fidelity", "checker", "sensor_area", "sensor_multiline"))
    return total, counts, lines


# ---------------------------------------------------------------------------
# 1. One pass, two outlets, same fields
# ---------------------------------------------------------------------------
def test_the_two_outlets_describe_the_same_number_of_fields():
    """``value_sources`` and ``config_warnings`` come from the same records.

    On the sparse fixture every field falls back, so the two outlets must be
    exactly the same size. A structured view built by a second, parallel code
    path would not stay in step -- that is the defect this pins.
    """
    configs = _sparse_configs()
    resolved = core.resolve_config_warnings(
        configs["cell"], configs["sensors"], configs["fidelity"], "mid"
    )
    warnings = resolved["config_warnings"]
    sources = resolved["value_sources"]

    assert len(warnings) == len(sources) == 38
    assert [row["source"] for row in sources.values()] == ["builtin_default"] * 38
    # Nothing was resolvable, so nothing may claim to come from a config file.
    assert {row["source"] for row in sources.values()} == {"builtin_default"}


def test_every_warning_names_its_device_with_exactly_one_bracket():
    """The scope bracket is written in one place, so it cannot double up."""
    configs = _sparse_configs()
    resolved = core.resolve_config_warnings(
        configs["cell"], configs["sensors"], configs["fidelity"], "mid"
    )
    warnings = resolved["config_warnings"]

    assert not [line for line in warnings if DOUBLE_BRACKET in line]
    for line in warnings:
        assert WARNING_LINE_RE.match(line), line
    # Exactly one scope bracket per line: the remainder must be clean.
    for line in warnings:
        assert line.count("[") == line.count("]") == 1, line

    scopes = {line.split("]")[0] + "]" for line in warnings}
    assert scopes == {"[sensor.area]", "[sensor.multiline]", "[tracker]"}


def test_a_missing_scalar_uses_the_documented_sentence():
    configs = _sparse_configs()
    resolved = core.resolve_config_warnings(
        configs["cell"], configs["sensors"], configs["fidelity"], "mid"
    )
    warnings = resolved["config_warnings"]

    assert (
        "[sensor.area] field 'max_incidence_deg' missing; "
        "using documented simulation default 45.000000"
    ) in warnings


# ---------------------------------------------------------------------------
# 2. Two devices, one field name, two identities
# ---------------------------------------------------------------------------
def test_the_two_sensors_keep_their_own_max_incidence_degree():
    """A second device's field is not a duplicate of the first one's.

    Both sensors have a ``max_incidence_deg``. Deduplicating them would delete a
    real configuration field, so the namespace has to be part of the identity --
    the key carries it, and the rendered text carries it too.
    """
    configs = _sparse_configs()
    resolved = core.resolve_config_warnings(
        configs["cell"], configs["sensors"], configs["fidelity"], "mid"
    )
    sources = resolved["value_sources"]

    assert "sensor.area.max_incidence_deg" in sources
    assert "sensor.multiline.max_incidence_deg" in sources
    assert sources["sensor.area.max_incidence_deg"]["value"] == 45.0
    assert sources["sensor.multiline.max_incidence_deg"]["value"] == 45.0

    rendered = [line for line in resolved["config_warnings"]
                if "max_incidence_deg" in line]
    assert len(rendered) == 2
    # Same value, different device: the two lines must differ.
    assert len(set(rendered)) == 2


def test_a_camera_index_is_part_of_the_field_identity():
    """Two cameras with the same missing field are two fields, not one."""
    cell = json.loads((ROOT / "configs" / "cell.json").read_text("utf-8"))
    cameras = cell["simulation_assumptions"]["tracker"]["cameras"]
    assert len(cameras) == 2
    for camera in cameras:
        camera.pop("fov_deg", None)

    configs = _real_configs()
    resolved = core.resolve_config_warnings(
        json.dumps(cell), configs["sensors"], configs["fidelity"], "mid"
    )
    sources = resolved["value_sources"]

    assert "tracker.cameras.0.fov_deg" in sources
    assert "tracker.cameras.1.fov_deg" in sources
    assert "[tracker] field 'cameras.0.fov_deg' missing; " \
           "using documented simulation default 60.000000" in resolved["config_warnings"]


def test_a_rejected_quaternion_is_still_reported_as_a_default():
    """A configured-but-unusable value is a fallback, not a config value.

    The record's source decides whether a warning is printed, so an orientation
    that exists but cannot be normalised has to be recorded as the built-in
    identity. Recording it as "config" would drop the warning silently -- and the
    line would disappear from the count without anything failing.
    """
    cell = json.loads((ROOT / "configs" / "cell.json").read_text("utf-8"))
    quat = cell["simulation_assumptions"]["tracker"]["t_world_tracker"][
        "rotation_quat"
    ]
    for component in ("qx", "qy", "qz", "qw"):
        quat[component] = None

    configs = _real_configs()
    resolved = core.resolve_config_warnings(
        json.dumps(cell), configs["sensors"], configs["fidelity"], "mid"
    )
    key = "tracker.t_world_tracker.rotation_quat"
    assert resolved["config_warnings"] == [
        "[tracker] field 't_world_tracker.rotation_quat' is not a normalisable "
        "quaternion; using identity"
    ]
    assert resolved["value_sources"][key]["source"] == "builtin_default"


# ---------------------------------------------------------------------------
# 3. The CLI path resolves the fidelity fields once
# ---------------------------------------------------------------------------
def test_the_cli_path_resolves_fidelity_once_instead_of_twice(tmp_path):
    """41 -> 38: the three re-resolved fidelity fields are the whole delta.

    Measured through file descriptor 2 of a real process, because that is where
    ``std::cerr`` goes. The "before" shape is the old CLI: build the profile, then
    hand the checker the level text. The "after" shape hands over the profile.
    """
    before_total, before_counts, before_lines = probe(tmp_path, "before")
    after_total, after_counts, after_lines = probe(tmp_path, "after")

    assert before_total == 41, before_counts
    assert after_total == 38, after_counts
    assert before_counts["checker"] - after_counts["checker"] == 3
    # The sensor groups and the fidelity group are untouched: the delta is the
    # duplicate parse and nothing else.
    assert after_counts["fidelity"] == before_counts["fidelity"] == 3
    assert after_counts["sensor_area"] == before_counts["sensor_area"] == 11
    assert after_counts["sensor_multiline"] == before_counts["sensor_multiline"] == 14

    def fidelity_lines(lines):
        return [line for line in lines if any(field in line for field in FIDELITY_FIELDS)]

    assert len(fidelity_lines(before_lines)) == 6
    assert len(fidelity_lines(after_lines)) == 3


def test_no_warning_carries_a_double_bracket_in_either_shape(tmp_path):
    _before_total, _before_counts, before_lines = probe(tmp_path, "before")
    _after_total, _after_counts, after_lines = probe(tmp_path, "after")

    assert not [line for line in before_lines if DOUBLE_BRACKET in line]
    assert not [line for line in after_lines if DOUBLE_BRACKET in line]


# ---------------------------------------------------------------------------
# 4. A complete configuration reports no fallback and claims its sources
# ---------------------------------------------------------------------------
def test_a_complete_configuration_has_no_fallback_but_still_reports_sources():
    """The sources table is a provenance record, not a list of problems.

    A complete config produces zero warnings; a caller asking where the values
    came from still gets an answer for every field the kernel read.
    """
    configs = _real_configs()
    resolved = core.resolve_config_warnings(
        configs["cell"], configs["sensors"], configs["fidelity"], "mid"
    )

    assert resolved["config_warnings"] == []
    sources = resolved["value_sources"]
    assert len(sources) > 40
    assert {row["source"] for row in sources.values()} <= {
        "config", "simulation_assumption"
    }
    assert sources["sensor.area.fov_width_deg"]["source"] == "config"


# ---------------------------------------------------------------------------
# 5. The profile-taking overload builds the same checker
# ---------------------------------------------------------------------------
def test_the_profile_overload_builds_the_same_checker_as_the_level_overload():
    """Reusing a resolved profile must not change what the checker is.

    The overload exists only to avoid a second parse; if it also changed the
    configuration, the duplicate-parse removal would be a behaviour change.
    """
    configs = _real_configs()
    level_checker = core.make_tracker_visibility_checker(
        configs["cell"], configs["fidelity"], "mid", "cpu"
    )

    payload = json.loads(core.make_fidelity_profile_json(configs["fidelity"], "mid"))
    profile = core.FidelityProfile()
    profile.level = core.FidelityLevel.MID
    for name, payload_key in (
        ("tracker_n_min", "tracker_n_min"),
        ("noncoplanarity_threshold", "noncoplanarity_threshold"),
        ("coverage_tolerance", "coverage_tolerance"),
    ):
        setattr(profile, name, payload[payload_key])
    profile_checker = core.make_tracker_visibility_checker(
        configs["cell"], profile, "cpu"
    )

    assert level_checker.camera_count() == profile_checker.camera_count() == 2
    assert level_checker.backend_name() == profile_checker.backend_name() == "cpu"


def test_the_level_overload_still_wins_on_four_arguments():
    """The pre-existing call shape must keep resolving to the level overload."""
    configs = _real_configs()
    checker = core.make_tracker_visibility_checker(
        configs["cell"], configs["fidelity"], "high", "cpu"
    )
    assert checker.camera_count() == 2


@pytest.mark.parametrize("level", ["low", "mid", "high"])
def test_the_same_level_selects_the_same_dropout_field(level):
    """The tier still reaches the checker through whichever overload is used.

    The dropout probability is per tier, so removing one tier's entry must
    produce exactly one warning naming *that* tier -- which is also what proves
    the profile-taking overload still knows which tier is live.
    """
    cell = json.loads((ROOT / "configs" / "cell.json").read_text("utf-8"))
    tracker = cell["simulation_assumptions"]["tracker"]
    assert set(tracker["marker_dropout_probability"]) == {"low", "mid", "high"}
    tracker.pop("marker_dropout_probability")

    configs = _real_configs()
    resolved = core.resolve_config_warnings(
        json.dumps(cell), configs["sensors"], configs["fidelity"], level
    )
    assert resolved["config_warnings"] == [
        f"[tracker] field 'marker_dropout_probability.{level}' missing; "
        "using documented simulation default 0.000000"
    ]
    assert (
        resolved["value_sources"][f"tracker.marker_dropout_probability.{level}"]["source"]
        == "builtin_default"
    )
