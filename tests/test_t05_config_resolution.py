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

import inspect_studio  # noqa: F401  (registers CUDA runtime DLL directories)
import inspect_core as core

ROOT = Path(__file__).resolve().parents[1]

#: A warning line is ``[<scope>] field '<path>'; ...`` with exactly one bracket
#: pair. Parsing it back out is what makes the "two outlets agree" assertion a
#: real round-trip instead of a count comparison.
WARNING_LINE_RE = re.compile(r"^\[[^\[\]]+\] ")
WARNING_FIELD_RE = re.compile(r"^\[(?P<scope>[^\[\]]+)\] field '(?P<path>[^']+)'")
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


def _resolve_configs(configs: dict, level: str = "mid") -> dict:
    """One config-resolution pass over a ``{"cell"/"sensors"/"fidelity"}`` dict."""
    return core.resolve_config_warnings(
        configs["cell"], configs["sensors"], configs["fidelity"], level
    )


def extract_paths(warnings) -> set:
    """Recovers the namespaced field key from each rendered warning.

    The scope bracket and the field path are rendered as two pieces, so joining
    them back together is a round-trip test of the renderer: a renderer that
    dropped or duplicated either piece cannot produce a key that matches
    ``value_sources``. Every warning must be parseable -- an unparseable line is
    a formatting regression, not a skipped case.
    """
    paths = set()
    for line in warnings:
        match = WARNING_FIELD_RE.match(line)
        assert match is not None, line
        paths.add(f"{match['scope']}.{match['path']}")
    return paths


def fallback_keys(sources: dict) -> set:
    """The keys a warning line can come from: the value came from nowhere.

    ``source`` is the right column, not ``origin``. The two are orthogonal: the
    complete configuration has 54 rows with ``origin == "cpp"`` and *zero*
    warnings, so an ``origin``-based criterion is only accidentally true on a
    fixture where every field fell back -- it would go red on any other config.
    """
    return {key for key, row in sources.items()
            if row["source"] == "builtin_default"}


#: Probe run in a subprocess so ``std::cerr`` reaches a real file descriptor.
#:
#: ``mode == "before"`` reproduces the old CLI *call graph*: the profile is built
#: and the checker is then handed the level text, which makes it resolve the same
#: fidelity fields again. ``mode == "after"`` is the new shape: the profile is
#: built once and handed over. The two are not "old code vs new code" -- there is
#: one binary here -- they differ only in which entry point is called.
#:
#: The configuration texts arrive as files so this probe does not need a third
#: copy of the sparse fixture.
_PROBE = r"""
import json
import sys

import inspect_studio  # noqa: F401  (registers CUDA runtime DLL directories)
import inspect_core as core

workspace, mode = sys.argv[1], sys.argv[2]


def read(name):
    with open(workspace + "/" + name + ".json", encoding="utf-8") as handle:
        return handle.read()


sensors_text = read("sensors")
fidelity_text = read("fidelity")
cell_text = read("cell")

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
    core.make_tracker_visibility_checker_with_profile(cell_text, profile, "cpu")

print("@@sensor_area", file=sys.stderr, flush=True)
core.make_area_sensor(sensors_text)
print("@@sensor_multiline", file=sys.stderr, flush=True)
core.make_multiline_sensor(sensors_text)
print("@@end", file=sys.stderr, flush=True)
"""


def run_fd2_probe(tmp_path: Path, name: str, source: str,
                  args: tuple = ()) -> tuple:
    """Runs ``source`` in a subprocess with file descriptor 2 on a real file.

    Returns ``(stderr_lines, stdout_text)``. Two processes are needed for some
    checks, so the redirection lives here rather than inside ``probe()``.
    """
    log = tmp_path / f"stderr_{name}.txt"
    with open(log, "wb") as handle:
        completed = subprocess.run(
            [sys.executable, "-", *args],
            input=source,
            text=True,
            stdout=subprocess.PIPE,
            stderr=handle,
            cwd=str(ROOT),
            timeout=300.0,
        )
    assert completed.returncode == 0, log.read_text("utf-8", errors="replace")
    return log.read_text("utf-8", errors="replace").splitlines(), completed.stdout


def write_sparse_configs(tmp_path: Path) -> Path:
    """Drops the sparse fixture next to the probe so it can read the texts."""
    workspace = tmp_path / "probe_configs"
    workspace.mkdir(exist_ok=True)
    for name, text in _sparse_configs().items():
        (workspace / f"{name}.json").write_text(text, encoding="utf-8")
    return workspace


def probe(tmp_path: Path, mode: str) -> tuple:
    """Runs the probe, returns ``(total, {scope: count}, raw_lines)``."""
    workspace = write_sparse_configs(tmp_path)
    lines, _stdout = run_fd2_probe(tmp_path, mode, _PROBE,
                                   (str(workspace), mode))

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
# 1. One pass, two outlets, the same field identities
# ---------------------------------------------------------------------------
def test_sparse_profile_keeps_noncoplanarity_gate_fail_closed():
    """Both public profile outlets use the documented 1.0 mm fallback."""
    fidelity = _sparse_configs()["fidelity"]

    json_profile = json.loads(core.make_fidelity_profile_json(fidelity, "mid"))
    object_profile = core.make_fidelity_profile(fidelity, "mid")
    object_payload = json.loads(core.fidelity_profile_json_of(object_profile))

    assert json_profile["noncoplanarity_threshold"] == pytest.approx(1.0)
    assert object_profile.noncoplanarity_threshold == pytest.approx(1.0)
    assert object_payload["noncoplanarity_threshold"] == pytest.approx(1.0)


def test_the_two_outlets_describe_the_same_fields():
    """``config_warnings`` and the ``builtin_default`` rows of ``value_sources``.

    Set equality rather than equal counts on purpose: equal counts is blind to a
    swap -- dropping one field and adding another keeps the total at 40 while
    silently deleting a device's provenance, which is the failure this whole
    change exists to prevent.
    """
    configs = _sparse_configs()
    resolved = core.resolve_config_warnings(
        configs["cell"], configs["sensors"], configs["fidelity"], "mid"
    )
    warnings = resolved["config_warnings"]
    sources = resolved["value_sources"]

    # 38 -> 40 (P0-a1 ⑥ frame_width_station) -> 41 (P0-a2 projector baseline)
    # -> 119 (P0-c: 39 imaging.* keys for each of the two devices, §10.5).
    # This constant is not "the correct count" -- it forces a look at the key
    # table whenever the parsed key set changes.
    assert len(warnings) == 119
    assert extract_paths(warnings) == fallback_keys(sources)
    # On this fixture every field fell back, so the criterion collapses to "all
    # of them". Stated so a reader can see the whole row set is involved.
    assert fallback_keys(sources) == set(sources)
    assert {row["source"] for row in sources.values()} == {"builtin_default"}


def test_every_row_says_which_side_produced_it():
    """`origin` is a real dimension, and the kernel only ever writes one value.

    A row without a producer cannot be counted against anything, so the tag is
    generated in one place and checked here rather than trusted.
    """
    configs = _sparse_configs()
    resolved = core.resolve_config_warnings(
        configs["cell"], configs["sensors"], configs["fidelity"], "mid"
    )
    origins = {row["origin"] for row in resolved["value_sources"].values()}
    assert origins == {"cpp"}


def test_a_complete_configuration_keeps_the_outlets_consistent():
    """The same invariant on a config where nothing fell back.

    Zero warnings must equal "no row is a builtin_default". Stating it on both
    fixtures is what makes the invariant a property of the code rather than of
    one fixture's accident: an ``origin``-based criterion passes here only if it
    is also written as "and source == builtin_default", and then it is no longer
    an ``origin`` criterion at all.
    """
    configs = _real_configs()
    resolved = core.resolve_config_warnings(
        configs["cell"], configs["sensors"], configs["fidelity"], "mid"
    )
    assert resolved["config_warnings"] == []
    assert extract_paths(resolved["config_warnings"]) == fallback_keys(
        resolved["value_sources"]
    ) == set()
    # The 133 rows are all cpp and all accounted for by the config -- which is
    # exactly why `origin` cannot be the criterion. (55 before P0-c.)
    assert {row["origin"] for row in resolved["value_sources"].values()} == {"cpp"}
    assert len(resolved["value_sources"]) == 133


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
    """41 vs 38: one process, and the three re-resolved fields are the delta.

    **Read the two numbers as a single-process account.** Both runs here are one
    process; the legacy entry points each keep their own log and still print one
    line per resolved field, so a four-subprocess probe sees 41 either way -- the
    cross-outlet dedup is simply not observable from outside. Quoting "41 -> 38"
    without that qualifier reads as "three warnings disappeared", which is not
    what happened: before the fix the report had **zero** configuration warnings
    because all 41 lines died on fd 2.

    Measured through file descriptor 2 of a real process, because that is where
    ``std::cerr`` goes. The "before" shape is "if ``cli.py`` still handed the
    checker the level text" -- there is one binary here, so this is a call-graph
    counterfactual, not an old commit.
    """
    before_total, before_counts, before_lines = probe(tmp_path, "before")
    after_total, after_counts, after_lines = probe(tmp_path, "after")

    # P0-a1 ⑥ added one frame_width_station key per device, P0-a2 the area
    # projector baseline, and P0-c 39 imaging.* keys per device. The delta
    # between before and after is still exactly the three re-resolved fidelity
    # fields. (Before P0-c: 44 / 41 / 13 / 15.)
    assert before_total == 122, before_counts
    assert after_total == 119, after_counts
    assert before_counts["checker"] - after_counts["checker"] == 3
    # The sensor groups and the fidelity group are untouched: the delta is the
    # duplicate parse and nothing else.
    assert after_counts["fidelity"] == before_counts["fidelity"] == 3
    assert after_counts["sensor_area"] == before_counts["sensor_area"] == 52
    assert after_counts["sensor_multiline"] == before_counts["sensor_multiline"] == 54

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
# 5. The profile-taking entry point builds the same checker
# ---------------------------------------------------------------------------
def test_the_profile_entry_point_builds_the_same_checker_as_the_level_one():
    """Reusing a resolved profile must not change what the checker is.

    The profile entry point exists only to avoid a second parse; if it also
    changed the configuration, the duplicate-parse removal would be a behaviour
    change.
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
    profile_checker = core.make_tracker_visibility_checker_with_profile(
        configs["cell"], profile, "cpu"
    )

    assert level_checker.camera_count() == profile_checker.camera_count() == 2
    assert level_checker.backend_name() == profile_checker.backend_name() == "cpu"


def test_the_level_entry_point_still_takes_four_positional_arguments():
    """The pre-existing call shape is part of the contract and must not move.

    The profile-taking path got its own name precisely so this one could stay
    put: same name, same argument count, same order.
    """
    configs = _real_configs()
    checker = core.make_tracker_visibility_checker(
        configs["cell"], configs["fidelity"], "high", "cpu"
    )
    assert checker.camera_count() == 2


def test_the_profile_entry_point_has_its_own_name():
    """No same-name overloading: Python cannot tell two of those apart.

    Asserted on the docstring because that is the signature a Python caller
    actually sees -- `inspect.signature` refuses pybind11 builtins. The
    parameter list and the order are the contract: the four-argument call has to
    keep landing on the level-taking function.
    """
    assert core.make_tracker_visibility_checker.__doc__.startswith(
        "make_tracker_visibility_checker(cell_json: str, fidelity_json: str, "
        "level: str, backend: str = 'cpu')"
    )
    assert core.make_tracker_visibility_checker_with_profile.__doc__.startswith(
        "make_tracker_visibility_checker_with_profile(cell_json: str, "
        "profile: inspect_core.FidelityProfile, backend: str = 'cpu')"
    )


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


# ---------------------------------------------------------------------------
# 6. Two producers, one dictionary, two ledgers
# ---------------------------------------------------------------------------
def test_the_two_producers_share_one_dictionary_without_being_summed():
    """`origin` is what keeps the two ledgers apart.

    The kernel resolves configuration fields; `scenario.py` makes two scene
    assumptions of its own. Both land in one `value_sources` dictionary because
    that is what the report reads, so the distinction has to be carried by the
    row and not by the container.
    """
    from inspect_studio.config import load_config
    from inspect_studio.scenario import build_scenario

    config = load_config()
    scenario = build_scenario(config)
    sources = scenario.value_sources

    # Both producers are actually wired up: only "cpp" would mean the scene
    # assumptions were dropped, only "python" would mean the kernel's rows never
    # arrived.
    assert {row["origin"] for row in sources.values()} == {"cpp", "python"}
    assert sources["ball_cage"]["origin"] == "python"
    assert sources["tracker.cameras"]["origin"] == "python"
    # The two scene assumptions kept the claim they always made.
    assert sources["tracker.cameras"]["source"] == "simulation_assumptions"

    kernel_rows = core.resolve_config_warnings(
        config.cell_json(),
        config.sensors_json(),
        config.fidelity_json(),
        config.fidelity_level,
    )["value_sources"]
    # The merge is exact: the cpp side of the dictionary is the kernel's answer,
    # nothing added, nothing dropped, nothing rewritten on the way in.
    merged_cpp = {k: v for k, v in sources.items() if v["origin"] == "cpp"}
    assert merged_cpp == kernel_rows


def test_the_summary_reports_which_side_produced_each_value():
    """The report must not silently drop `origin`.

    Nothing else in the suite looks at the summary text -- there is no snapshot
    of it -- so a renderer that reads only `source` would keep every test green
    while quietly printing less than it knows. That is the failure mode this
    whole change is about, so the renderer gets its own assertion.
    """
    from inspect_studio import report

    rows = {
        "sensor.area.fov_width_deg": {
            "source": "config",
            "origin": "cpp",
            "value": 38.26,
        },
        "ball_cage": {"source": "simulation_assumptions", "origin": "python"},
    }
    lines = report._value_source_lines(rows)
    text = "\n".join(lines)

    assert len(lines) == 2
    assert text.count("解析端") == 2, text
    assert "解析端 cpp" in text
    assert "解析端 python" in text
    assert "`sensor.area.fov_width_deg` 取自 `config`" in text
    assert "`ball_cage` 取自 `simulation_assumptions`" in text


def test_the_summary_heading_counts_the_two_ledgers_separately():
    """The heading must describe the list that follows it.

    The list is a full ledger now, so "数值由 simulation_assumptions 块提供"
    would be describing the wrong thing -- most rows say the value came from the
    config. The counts are computed, not asserted, and the two producers are
    reported apart because adding them together compares two different things.
    """
    from inspect_studio import report

    rows = {
        "sensor.area.fov_width_deg": {"source": "config", "origin": "cpp",
                                      "value": 38.26},
        "sensor.area.accuracy_mm": {"source": "builtin_default", "origin": "cpp",
                                    "value": 0.015},
        "ball_cage": {"source": "simulation_assumptions", "origin": "python"},
    }
    heading = "\n".join(report._value_source_heading(rows))
    assert "内核解析 2 条" in heading
    assert "场景假设 1 条" in heading
    assert "不可相加" in heading


def test_a_row_without_an_origin_renders_as_it_used_to():
    """A caller that only knows the source is not guessed at.

    Omitting the suffix is the honest rendering of "no producer recorded"; the
    assertion is that it is omitted deliberately and not turned into a literal
    `None`.
    """
    from inspect_studio import report

    lines = report._value_source_lines({"ball_cage": "simulation_assumptions"})
    assert lines == ["  - `ball_cage` 取自 `simulation_assumptions`"]
    assert "None" not in lines[0]


def _assert_row_shape(value_sources: dict) -> None:
    """Asserts the per-row contract of `value_sources`.

    The two producers do not have the same shape: a `cpp` row is a scalar field
    and must carry `value`; a `python` row names a whole configuration block and
    must not. That difference is deliberate, so it needs a guard in *both*
    directions -- a `cpp` row that forgot `value` would have a reader treat a
    missing number as "this field has no value", and a `python` row that grew one
    would be inventing a scalar that does not exist.
    """
    assert value_sources, "expected at least one provenance row"
    for key, row in value_sources.items():
        assert row["origin"] in {"cpp", "python"}, (key, row)
        assert ("value" in row) == (row["origin"] == "cpp"), (key, row)
        assert isinstance(row["source"], str) and row["source"], (key, row)


def test_a_row_carries_a_value_exactly_when_it_describes_a_scalar():
    """The shape difference is asserted, not just documented."""
    configs = _sparse_configs()
    kernel_rows = core.resolve_config_warnings(
        configs["cell"], configs["sensors"], configs["fidelity"], "mid"
    )["value_sources"]
    _assert_row_shape(kernel_rows)
    assert {row["origin"] for row in kernel_rows.values()} == {"cpp"}

    from inspect_studio.config import load_config
    from inspect_studio.scenario import build_scenario

    _assert_row_shape(build_scenario(load_config()).value_sources)


# ---------------------------------------------------------------------------
# 7. The two outlets of ONE parse cannot disagree -- checked on the stderr side
# ---------------------------------------------------------------------------
#: Only the tracker channel, in one process: the level-taking checker entry point
#: resolves the fidelity fields and the checker fields through a single log and
#: renders all of them to fd 2. That is the only legacy entry whose field set is a
#: subset of what `resolve_config_warnings` records, which is what makes the
#: comparison below an equality and not an inequality.
_TRACKER_PROBE = r"""
import sys

import inspect_studio  # noqa: F401  (registers CUDA runtime DLL directories)
import inspect_core as core

workspace = sys.argv[1]


def read(name):
    with open(workspace + "/" + name + ".json", encoding="utf-8") as handle:
        return handle.read()


core.make_tracker_visibility_checker(read("cell"), read("fidelity"), "mid", "cpu")
"""


def test_the_stderr_outlet_and_the_structured_outlet_cannot_diverge(tmp_path):
    """One parse, two renderings: the lines and the rows must be the same fields.

    `Warnings()` filters the log's records down to the built-in defaults and
    `ValueSourcesJson()` exports all of them, so "they cannot drift" is only true
    while both read the same vector. Asserted as a set equality plus a count
    equality, because either alone is blind to the interesting failures: equal
    counts survive a swap, and a set that is built by parsing the text cannot
    notice a field that was rendered twice as one line.
    """
    workspace = write_sparse_configs(tmp_path)
    lines, _stdout = run_fd2_probe(tmp_path, "tracker_only", _TRACKER_PROBE,
                                   (str(workspace),))
    rendered = [line for line in lines if WARNING_LINE_RE.match(line)]
    on_stderr = extract_paths(rendered)

    configs = _sparse_configs()
    sources = core.resolve_config_warnings(
        configs["cell"], configs["sensors"], configs["fidelity"], "mid"
    )["value_sources"]
    tracker_rows = {key for key in fallback_keys(sources)
                    if key.startswith("tracker.")}

    assert on_stderr == tracker_rows
    assert len(rendered) == len(tracker_rows)


# ---------------------------------------------------------------------------
# 8. A declared audit scope with zero producers
# ---------------------------------------------------------------------------
_KINEMATICS_PROBE = r"""
import json
import sys

import numpy as np

import inspect_studio  # noqa: F401  (registers CUDA runtime DLL directories)
import inspect_core as core

workspace = sys.argv[1]


def read(name):
    with open(workspace + "/" + name + ".json", encoding="utf-8") as handle:
        return handle.read()


def fk(text):
    chain = core.KinematicChain.from_simulation_config(text)
    q = np.array([0.1, 1.2, -0.9, 0.0, 1.1, 0.2])
    return chain.forward_kinematics(q).to_isometry().tolist()


print(json.dumps({"broken": fk(read("robot_broken")),
                  "zeroed": fk(read("robot_zeroed")),
                  "real": fk(read("robot_real"))}))

# Self-proof that this harness captures warnings at all: the very same process
# resolves a device whose fields are missing, and those lines must reach fd 2.
core.make_area_sensor(read("sensors"))
"""


def _kinematics_fixtures(tmp_path: Path) -> Path:
    """Writes a `robot.json` whose kinematics fields are missing, and its twin.

    The "twin" states the values the missing fields would have fallen back to, so
    "the fallback happened" and "the fallback produced 0.0" are two separate
    observations instead of one assumption.
    """
    robot = json.loads((ROOT / "configs" / "robot.json").read_text("utf-8"))
    # The shipped assumptions, used only to build the twin below.
    assert robot["simulation_assumptions"]["flange_to_sensor"][
        "translation_mm"]["z"] == 120.0

    broken = json.loads(json.dumps(robot))
    for row in broken["simulation_assumptions"]["dh_parameters"]:
        row.pop("theta_offset_rad", None)
    broken["simulation_assumptions"]["flange_to_sensor"][
        "translation_mm"].pop("z", None)
    broken["simulation_assumptions"]["flange_to_sensor"]["rotation_quat"] = {}

    zeroed = json.loads(json.dumps(robot))
    for row in zeroed["simulation_assumptions"]["dh_parameters"]:
        row["theta_offset_rad"] = 0.0
    zeroed["simulation_assumptions"]["flange_to_sensor"][
        "translation_mm"]["z"] = 0.0
    zeroed["simulation_assumptions"]["flange_to_sensor"]["rotation_quat"] = {
        "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0
    }

    workspace = write_sparse_configs(tmp_path)
    (workspace / "robot_broken.json").write_text(json.dumps(broken), encoding="utf-8")
    (workspace / "robot_zeroed.json").write_text(json.dumps(zeroed), encoding="utf-8")
    (workspace / "robot_real.json").write_text(json.dumps(robot), encoding="utf-8")
    return workspace


def _documented_scopes() -> set:
    """The closed set as design 02 §10.4 publishes it.

    Deliberately the *weaker* of the two sources: the kernel's own set is
    available as ``core.config_scopes()``. Reading the document here is what
    turns it from an authority into a party that can be wrong.
    """
    text = (ROOT / "docs" / "design" / "02-接口契约与配置规范.md").read_text("utf-8")
    start = text.find("kConfigScopes")
    assert start >= 0, "§10.4 的 kConfigScopes 代码块不见了"
    block = text[start:text.find("};", start)]
    return set(re.findall(r'"([a-z.]+)"', block))


def test_the_scope_set_in_the_kernel_document_and_data_agree():
    """Three sources, no self-certification.

    The kernel exports the array (`core.config_scopes()`), design 02 §10.4
    republishes it, and the resolver renders namespaces in its warnings. Any two
    of them can agree while the third forks -- a deleted array entry with a stale
    document, a new namespace with no producer, a producer under an unregistered
    prefix. So all three are compared here, and each pair is its own assertion so
    a failure says which source moved.

    The third source is the *rendered* bracket, not a prefix of the key: the
    whole point of the closed set is that `ScopeOfKey()` decides the bracket, so
    re-deriving it here by splitting the key would test the test instead.

    Before the binding existed this test could only compare the document with
    itself: deleting `"kinematics"` from the array would have left it green.
    """
    kernel = set(core.config_scopes())
    documented = _documented_scopes()
    produced = {line.split("]")[0].lstrip("[")
                for line in _resolve_configs(_sparse_configs())["config_warnings"]}

    assert kernel == documented
    assert kernel >= produced, (sorted(kernel), sorted(produced))
    # Every scope with a producer must be one the kernel knows, and the kernel
    # knows at least the three that the reference configuration exercises.
    assert produced == {"sensor.area", "sensor.multiline", "tracker"}
    # Order is part of the contract: the resolver matches longest prefix first,
    # so `sensor.area` has to be tried before a hypothetical `sensor`.
    order = core.config_scopes()
    assert order.index("sensor.area") < order.index("tracker")


def test_kinematics_fallbacks_are_currently_invisible(tmp_path):
    """KNOWN GAP: `kinematics` is a declared audit scope with zero producers.

    `cpp/src/KinematicChain.cpp` has twelve `NumberWithFallback(..., nullptr,
    "kinematics")` call sites: the namespace is in `kConfigScopes`, but every
    caller drops the log, so no kinematics fallback can reach either outlet. Two
    more defaults (`qMinRad` / `qMaxRad`) are ternaries that never go through
    `NumberWithFallback` at all.

    This test ASSERTS THE GAP, with a deliberately incomplete `robot.json`, so the
    silence is demonstrated on a concrete input instead of inferred from a grep.
    The day someone wires the log, this test goes red -- that red means "retire
    this marker", not "you broke something".

    It also pins why the gap cannot be found by reading the closed set: the
    namespace is a single segment, so a key `kinematics.qx` would render the same
    with or without the entry. Membership is unobservable until a producer exists,
    which is exactly why the gap needs a test and not a `grep`.
    """
    workspace = _kinematics_fixtures(tmp_path)
    lines, stdout = run_fd2_probe(tmp_path, "kinematics", _KINEMATICS_PROBE,
                                  (str(workspace),))
    matrices = json.loads(stdout)

    # (1) The namespace is declared -- in the kernel, not just in the document.
    assert "kinematics" in core.config_scopes()
    assert "kinematics" in _documented_scopes()

    # (2) ... the fallbacks really happened, and really produced the defaults:
    # deleting `theta_offset_rad` / `translation_mm.z` / the quaternion
    # components is indistinguishable from stating them as 0.0 / identity.
    assert matrices["broken"] == matrices["zeroed"]
    # ... and they mattered: joint 2's offset is a quarter turn and the flange
    # sits 120 mm along z, so a silently-defaulted chain is a different robot.
    assert matrices["broken"] != matrices["real"]

    # (3) ... and no outlet said a word about it.
    assert [line for line in lines if line.startswith("[kinematics]")] == []
    assert "kinematics" not in {line.split("]")[0].lstrip("[")
                                for line in lines if WARNING_LINE_RE.match(line)}

    # (4) Self-proof that the harness would have caught a warning: the same
    # process resolved a sparse device, and those lines did reach fd 2.
    assert [line for line in lines if line.startswith("[sensor.area]")], lines


# ---------------------------------------------------------------------------
# 9. The hand-written key table in design 02 §10.5 is a contract, not prose
# ---------------------------------------------------------------------------
DOC = ROOT / "docs" / "design" / "02-接口契约与配置规范.md"
DOC_EXTRA_CAPTION = "**完整配置在稀疏配置之外多出的键**"
LEVEL_TOKEN = "<level>"
_TABLE_ROW_RE = re.compile(
    r"^\|\s*`(?P<scope>[^`]+)`（(?P<count>\d+)）\s*\|\s*(?P<keys>.+?)\s*\|\s*$")


def _doc_section(title: str, end: str) -> str:
    """One section of design 02, or a failure that names the section."""
    text = DOC.read_text("utf-8")
    start = text.find(title)
    assert start >= 0, f"{DOC.name} 里找不到 {title}"
    stop = text.find(end, start + len(title))
    assert stop > start, f"{DOC.name} 的 {title} 之后找不到 {end}"
    return text[start:stop]


def _expand_braces(span: str) -> list:
    """``a.{x,y,z}`` -> three keys. Cartesian, so nesting works by construction."""
    out, pending = set(), [span]
    while pending:
        item = pending.pop()
        brace = re.search(r"\{([^{}]*)\}", item)
        if brace is None:
            out.add(item)
            continue
        for piece in brace.group(1).split(","):
            pending.append(item[:brace.start()] + piece.strip() + item[brace.end():])
    return sorted(out)


def _documented_rows(body: str) -> dict:
    """``{scope: [keys]}`` from one markdown table, with the declared counts checked.

    The ``（11）`` in the row label is not decoration: a row that grows without its
    number being updated is the same "count written into a template" failure that
    §10.7 exists to forbid, so it is compared here rather than trusted.
    """
    rows: dict = {}
    for line in body.splitlines():
        match = _TABLE_ROW_RE.match(line)
        if match is None:
            continue
        scope = match["scope"]
        keys: list = []
        for span in re.findall(r"`([^`]+)`", match["keys"]):
            assert not span.startswith(scope + "."), (scope, span)
            keys.extend(f"{scope}.{expanded}" for expanded in _expand_braces(span))
        assert len(keys) == int(match["count"]), (
            f"§10.5 的 `{scope}` 行标了 {match['count']} 个键，实际列了 {len(keys)} 个"
        )
        rows[scope] = keys
    return rows


def _resolve_documented(keys: list, measured: set) -> set:
    """Turns ``<level>`` into "whatever the kernel calls the live tier".

    Hard-coding `mid` would rot the day a tier is added -- silently, because the
    string would still be a valid key. A wildcard plus "must hit at least one
    measured key" fails loudly instead.
    """
    resolved: set = set()
    for key in keys:
        if LEVEL_TOKEN not in key:
            resolved.add(key)
            continue
        pattern = re.compile(
            re.escape(key).replace(re.escape(LEVEL_TOKEN), r"[^.]+") + r"\Z")
        matched = {candidate for candidate in measured if pattern.match(candidate)}
        assert matched, f"§10.5 的通配键 {key} 一个实测键都没命中"
        resolved |= matched
    return resolved


def test_the_documented_key_table_matches_the_kernel():
    """§10.5 is the one place §10.7's rule is waived, so it is guarded instead.

    A key the table omits and a key it invents are reported as different failures
    on purpose: one means a device lost its provenance, the other means the
    document describes a field that does not exist. They are not the same bug and
    a single "!=" would hide which one happened.
    """
    body = _doc_section("### 10.5", "### 10.6")
    parts = body.split(DOC_EXTRA_CAPTION)
    assert len(parts) == 2, f"§10.5 里找不到补充表标题 {DOC_EXTRA_CAPTION}"

    sparse = _resolve_configs(_sparse_configs())
    full = _resolve_configs(_real_configs())
    measured_sparse = set(sparse["value_sources"])
    measured_full = set(full["value_sources"])

    documented: set = set()
    for scope, keys in _documented_rows(parts[0]).items():
        resolved = _resolve_documented(keys, measured_sparse)
        documented |= resolved
        # Counts, prefixes and identities all at once: the row must describe
        # exactly the measured keys that live under its own namespace.
        assert resolved == {key for key in measured_sparse
                            if key.startswith(scope + ".")}, scope

    assert documented == measured_sparse
    assert documented <= measured_full


def test_the_documented_extra_table_covers_the_rest_of_a_full_config():
    """The second table is the difference between "block missing" and "defaulted".

    That difference is the only observable distinction between the two phenomena,
    so the table cannot be allowed to drift from the one set difference that shows
    it: 133 keys minus 119 keys (55 and 41 before P0-c).
    """
    body = _doc_section("### 10.5", "### 10.6")
    parts = body.split(DOC_EXTRA_CAPTION)
    assert len(parts) == 2, f"§10.5 里找不到补充表标题 {DOC_EXTRA_CAPTION}"

    measured_sparse = set(_resolve_configs(_sparse_configs())["value_sources"])
    measured_full = set(_resolve_configs(_real_configs())["value_sources"])

    documented: set = set()
    for keys in _documented_rows(parts[1]).values():
        documented |= _resolve_documented(keys, measured_full)

    assert documented == measured_full - measured_sparse
    assert measured_sparse <= measured_full
