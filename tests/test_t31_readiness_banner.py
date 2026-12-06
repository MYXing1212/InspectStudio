"""T31: fail-closed readiness evidence and the four-zone status banner.

The audit's UI-003/UI-007: the banner must answer three questions in three
seconds -- what state am I in, why can't I export, what is the next action --
and it must never render "simulation feasible" as a green production-ready
verdict.  These tests pin the data contract (``readiness``), the banner fields
and the one-line evidence text.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inspect_studio.studio_view_model import StudioViewModel  # noqa: E402
from sim import studio_view  # noqa: E402


def _payload(readiness=None, gate=None):
    payload = {
        "coverage_payload": {
            "global_coverage": 0.9,
            "per_point_covered": [True, True, False],
        },
        "trajectory_payload": {
            "measurement_station_count": 3,
            "waypoints": [],
            "total_travel_mm": 42.0,
        },
        "export_gate": gate or {
            "allowed": False,
            "blocking_reasons": ["SIM_NOT_PASSED"],
        },
    }
    if readiness is not None:
        payload["readiness"] = readiness
    return payload


def test_readiness_lands_in_the_banner_and_hud():
    vm = StudioViewModel()
    vm.seed_plan(_payload({
        "simulation_only": True,
        "proof_status": "partial",
        "strict_ccd": False,
        "calibration_status": "unverified",
        "unresolved_field_count": 169,
    }))
    evidence = vm.banner()["evidence"]
    assert evidence["simulation_only"] is True
    assert evidence["proof_status"] == "partial"
    assert evidence["strict_ccd"] is False
    assert evidence["calibration"] == "unverified"
    assert evidence["unresolved"] == 169
    assert evidence["export_allowed"] is False
    assert vm.hud()["readiness"] == evidence
    assert vm.to_dict()["readiness"]["unresolved"] == 169


def test_missing_readiness_is_fail_closed_not_green():
    vm = StudioViewModel()
    vm.seed_plan(_payload())
    evidence = vm.banner()["evidence"]
    # No host evidence must read as simulation-only / partial / unverified,
    # never as a ready-for-production state.
    assert evidence["simulation_only"] is True
    assert evidence["proof_status"] == "partial"
    assert evidence["calibration"] == "unverified"


def test_banner_next_action_follows_the_state():
    stale = StudioViewModel()
    stale.seed_plan(_payload({
        "proof_status": "partial",
        "unresolved_field_count": 0,
    }))
    stale.dispatch("mark_dirty", domain="scanner", path="scanner.type")
    assert stale.banner()["next_action"] == {
        "label": "重新规划并应用",
        "command": "replan",
    }

    proof = StudioViewModel()
    proof.seed_plan(_payload({
        "proof_status": "partial",
        "unresolved_field_count": 3,
    }))
    # PROOF_INCOMPLETE comes from the controller, not from the payload text.
    assert proof.banner()["next_action"]["command"] in ("diagnostics", "replan", "")


def test_non_infeasible_plan_never_claims_export_ready_without_a_host_gate():
    vm = StudioViewModel()
    vm.seed_plan(_payload(readiness={"proof_status": "partial"}))
    assert vm.banner()["evidence"]["export_allowed"] is False
    assert vm.export_enabled() is False


def test_evidence_line_names_scope_proof_calibration_and_export():
    text = studio_view._format_evidence({
        "simulation_only": True,
        "proof_status": "partial",
        "strict_ccd": False,
        "calibration": "unverified",
        "unresolved": 169,
        "export_allowed": False,
    })
    assert "仿真专用" in text
    assert "partial" in text
    assert "近似 swept" in text
    assert "unverified" in text
    assert "169" in text
    assert "阻断" in text


def test_evidence_line_is_explicit_when_no_host_block_arrived():
    text = studio_view._format_evidence({})
    assert "未提供" in text


@pytest.mark.parametrize(
    "severity, glyph",
    # Every glyph here must exist in the UI font (Microsoft YaHei covers the
    # Geometric Shapes / Arrows blocks but *not* Dingbats): a Dingbat such as
    # U+2714 renders as a '?' box, which is a silent loss of the second cue.
    [("ok", "√"), ("info", "…"), ("warn", "▲"), ("error", "×")],
)
def test_each_severity_has_a_distinct_glyph(severity, glyph):
    assert studio_view._STATUS_GLYPHS[severity] == glyph
    # Colour plus glyph plus wording: removing colour still leaves two cues.
    assert studio_view.BANNER_COLORS[severity] != (0, 0, 0)


def test_export_gate_reasons_reach_the_banner():
    vm = StudioViewModel()
    vm.seed_plan(_payload(gate={
        "allowed": False,
        "blocking_reasons": ["PROOF_PARTIAL", "SIM_NOT_PASSED"],
    }))
    banner = vm.banner()
    assert banner["evidence"]["export_reasons"]
    assert "PROOF_PARTIAL" in "、".join(banner["evidence"]["export_reasons"])
