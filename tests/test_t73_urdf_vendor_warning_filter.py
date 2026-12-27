# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T73 -- AUBO vendor URDF extensions must not look like launch errors.

``urdf_parser_py`` implements the ROS URDF schema only.  AUBO's public URDF
exports carry a few vendor fields (`start_stop` on <limit>, <property> in
joints, and <dh_type>/<safety_para>/<friction_coeff> under <robot>), so every
normal launch printed 14-15 "Unknown attribute/tag" lines to stderr before the
window appeared.  They are harmless -- the planner uses only standard URDF
fields -- but the console read like a failure log.  ``SceneBuilder.load_urdf``
now filters exactly that documented set and forwards every other warning.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim import scene_builder  # noqa: E402

URDF_DIR = ROOT / "resources" / "URDF"


def test_aubo_urdf_load_does_not_print_vendor_unknown_warnings(capsys):
    data = scene_builder.SceneBuilder().load_urdf(
        str(URDF_DIR / "aubo_i10" / "aubo_i10.urdf")
    )
    captured = capsys.readouterr()
    assert "Unknown attribute" not in captured.err
    assert "Unknown tag" not in captured.err
    # The real robot is still parsed: 6 joints + one fixed world anchor.
    assert data["name"] == "aubo_i10"
    assert len(data["joints"]) == 7
    names = {joint["name"] for joint in data["joints"]}
    assert {"shoulder_joint", "upperArm_joint", "foreArm_joint",
            "wrist1_joint", "wrist2_joint", "wrist3_joint"} <= names
    shoulder = next(j for j in data["joints"] if j["name"] == "shoulder_joint")
    assert shoulder["limit_lower_rad"] == pytest.approx(-6.283185307179586)
    assert shoulder["limit_upper_rad"] == pytest.approx(6.283185307179586)


def test_all_bundled_aubo_variants_load_without_vendor_warnings(capsys):
    files = sorted(URDF_DIR.glob("aubo_*/*.urdf"))
    assert len(files) >= 5
    for path in files:
        data = scene_builder.SceneBuilder().load_urdf(str(path))
        err = capsys.readouterr().err
        assert "Unknown attribute" not in err, (path.name, err)
        assert "Unknown tag" not in err, (path.name, err)
        assert len(data["joints"]) == 7, path.name


def test_filter_forwards_warnings_that_are_not_known_vendor_fields(capsys):
    from urdf_parser_py.xml_reflection import core

    with scene_builder._quiet_urdf_vendor_extensions():
        core.on_error('Unknown attribute "start_stop" in /robot/joint/limit')
        core.on_error('Unknown tag "property" in /robot/joint')
        core.on_error('Unknown tag "dh_type" in /robot')
        core.on_error('Unknown tag "safety_para" in /robot')
        core.on_error('Unknown tag "friction_coeff" in /robot')
        core.on_error('Unknown tag "typo_field" in /robot')
        core.on_error('Unknown attribute "typo_attr" in /robot/joint')
    err = capsys.readouterr().err
    assert "start_stop" not in err and "property" not in err
    assert "dh_type" not in err and "safety_para" not in err
    assert "friction_coeff" not in err
    assert 'Unknown tag "typo_field"' in err
    assert 'Unknown attribute "typo_attr"' in err


def test_filter_restores_the_parser_error_handler(capsys):
    from urdf_parser_py.xml_reflection import core

    before = core.on_error
    with scene_builder._quiet_urdf_vendor_extensions():
        assert core.on_error is not before
        core.on_error('Unknown attribute "start_stop" in /robot/joint/limit')
    assert core.on_error is before
    # After the context the original stderr handler is active again: even a
    # vendor-style message is no longer swallowed outside the URDF load.
    core.on_error('Unknown attribute "start_stop" in /robot/joint/limit')
    assert "start_stop" in capsys.readouterr().err
