# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plan input fingerprint and the fail-closed export gate (design §7.2, §10.4).

The gate must never become a rubber stamp: every test below is a way a result
could leave the application without sufficient evidence.
"""

from __future__ import annotations

import json

import pytest

import inspect_core as core


DIGEST_A = "sha256:" + "a" * 64
DIGEST_B = "sha256:" + "b" * 64


def _fingerprint(**overrides) -> core.PlanInputFingerprint:
    fingerprint = core.PlanInputFingerprint()
    fingerprint.scanner_capability_digest = DIGEST_A
    fingerprint.target_spec_digest = DIGEST_A
    fingerprint.sampling_digest = DIGEST_A
    fingerprint.workpiece_digest = DIGEST_A
    fingerprint.cell_environment_digest = DIGEST_A
    fingerprint.robot_tool_digest = DIGEST_A
    fingerprint.tracker_digest = DIGEST_A
    fingerprint.fidelity_digest = DIGEST_A
    fingerprint.planner_version = "planner-1.0.0"
    fingerprint.backend_semantic_version = "cpu-ref-v1"
    fingerprint.seed = 42
    for key, value in overrides.items():
        setattr(fingerprint, key, value)
    return fingerprint


def _input(**overrides) -> core.ExportGateInput:
    gate = core.ExportGateInput()
    gate.current_fingerprint = _fingerprint()
    gate.result_fingerprint = _fingerprint()
    gate.plan_state = "PLAN_READY"
    gate.plan_version = "plan-000042"
    gate.simulation_verdict = "passed"
    gate.global_coverage = 1.0
    gate.coverage_threshold = 0.98
    gate.collision_proof_status = "complete"
    gate.strict_swept_ccd = True
    gate.unmodeled_entities = []
    gate.scanner_capability_status = "configured"
    gate.scanner_production_ready = True
    gate.backend_parity = "passed"
    gate.backend_parity_required = True
    gate.calibration_verified = True
    for key, value in overrides.items():
        setattr(gate, key, value)
    return gate


# ---------------------------------------------------------------------------
# Fingerprint
# ---------------------------------------------------------------------------
def test_fingerprint_round_trips_the_documented_fields():
    payload = json.loads(_fingerprint().to_json())
    assert set(payload) == {
        "schema_version", "scanner_capability_digest", "target_spec_digest",
        "sampling_digest", "workpiece_digest", "cell_environment_digest",
        "robot_tool_digest", "tracker_digest", "fidelity_digest",
        "planner_version", "backend_semantic_version", "seed",
    }
    assert payload["seed"] == 42 and payload["schema_version"] == "1.0"


def test_fingerprint_cache_key_ignores_nothing_and_separates_policies():
    base = _fingerprint()
    key = base.cache_key()
    assert key.startswith("sha256:") and len(key) == 71
    assert base.cache_key("production") != base.cache_key("simulation")
    for field in ("scanner_capability_digest", "target_spec_digest", "sampling_digest",
                  "workpiece_digest", "cell_environment_digest", "robot_tool_digest",
                  "tracker_digest", "fidelity_digest"):
        changed = _fingerprint(**{field: DIGEST_B})
        assert changed.cache_key() != key, field
    assert _fingerprint(seed=43).cache_key() != key
    assert _fingerprint(planner_version="planner-1.0.1").cache_key() != key
    assert _fingerprint(backend_semantic_version="cuda-v1").cache_key() != key


def test_fingerprint_validation_rejects_malformed_digests_but_allows_empty():
    _fingerprint().validate()
    _fingerprint(scanner_capability_digest="").validate()  # not computed yet
    for bad in ("sha256:short", "md5:" + "0" * 64, "a" * 64, "sha256:" + "z" * 64):
        with pytest.raises(core.InspectRuntimeError) as exc:
            _fingerprint(scanner_capability_digest=bad).validate()
        assert exc.value.args[0]["code"] == "CONFIG_INVALID"
    with pytest.raises(core.InspectRuntimeError):
        _fingerprint(planner_version="").validate()
    with pytest.raises(core.InspectRuntimeError):
        _fingerprint(backend_semantic_version="").validate()
    with pytest.raises(core.InspectRuntimeError):
        _fingerprint(seed=-1).validate()


# ---------------------------------------------------------------------------
# Gate: the happy path and each blocking reason
# ---------------------------------------------------------------------------
def test_complete_evidence_allows_the_export():
    decision = core.evaluate_export_gate(_input())
    assert decision.allowed is True
    assert decision.blocking_reasons == [] and decision.code == "ok"
    assert json.loads(decision.to_json())["allowed"] is True


@pytest.mark.parametrize(
    "patch, reason, code",
    [
        ({"plan_state": "STALE"}, "plan_stale", "PLAN_STALE"),
        ({"plan_state": "NO_PLAN"}, "no_plan", "PLAN_REQUIRED"),
        ({"plan_state": "PLANNING"}, "plan_not_ready", "PLAN_REQUIRED"),
        ({"plan_state": "REPLAN_FAILED"}, "plan_not_ready", "PLAN_REQUIRED"),
        ({"simulation_verdict": "failed"}, "simulation_failed", "SIMULATION_FAILED"),
        ({"simulation_verdict": "not_run"}, "simulation_not_run", "SIMULATION_FAILED"),
        ({"global_coverage": 0.5}, "coverage_shortfall", "COVERAGE_SHORTFALL"),
        ({"strict_swept_ccd": False}, "strict_swept_ccd_unverified", "PROOF_INCOMPLETE"),
        ({"collision_proof_status": "unknown"}, "collision_proof_unknown", "PROOF_INCOMPLETE"),
        ({"scanner_production_ready": False}, "scanner_capability_unverified", "CALIBRATION_UNVERIFIED"),
        ({"calibration_verified": False}, "calibration_unverified", "CALIBRATION_UNVERIFIED"),
        ({"backend_parity": "failed"}, "backend_parity_failed", "BACKEND_PARITY_FAILED"),
        ({"backend_parity": "not_evaluated"}, "backend_parity_not_proven", "BACKEND_PARITY_FAILED"),
    ],
)
def test_each_missing_piece_of_evidence_blocks_the_export(patch, reason, code):
    decision = core.evaluate_export_gate(_input(**patch))
    assert decision.allowed is False
    assert reason in decision.blocking_reasons
    # the first blocking reason decides the CLI code
    assert decision.code == code


def test_stale_fingerprint_blocks_even_when_the_state_says_ready():
    stale = _input(result_fingerprint=_fingerprint(fidelity_digest=DIGEST_B))
    decision = core.evaluate_export_gate(stale)
    assert decision.allowed is False and "plan_stale" in decision.blocking_reasons


def test_empty_or_partial_fingerprint_blocks_a_ready_plan():
    empty = _input(current_fingerprint=_fingerprint(scanner_capability_digest=""))
    decision = core.evaluate_export_gate(empty)
    assert decision.allowed is False
    assert "current_fingerprint_incomplete" in decision.blocking_reasons

    partial = _input(result_fingerprint=_fingerprint(target_spec_digest=""))
    decision = core.evaluate_export_gate(partial)
    assert decision.allowed is False
    assert "result_fingerprint_incomplete" in decision.blocking_reasons


def test_unverified_capability_and_optional_parity_never_pass():
    capability = core.evaluate_export_gate(
        _input(scanner_capability_status="simulation_assumption"))
    assert capability.allowed is False
    assert "scanner_capability_unverified" in capability.blocking_reasons
    parity = core.evaluate_export_gate(_input(backend_parity="not_evaluated",
                                               backend_parity_required=False))
    assert parity.allowed is False
    assert "backend_parity_not_proven" in parity.blocking_reasons



    partial = _input(collision_proof_status="approximate", strict_swept_ccd=False,
                     unmodeled_entities=["strict_swept_ccd", "robot_self_collision"])
    blocked = core.evaluate_export_gate(partial)
    assert blocked.allowed is False
    assert "collision_scope_incomplete" in blocked.blocking_reasons
    assert "collision_proof_approximate" in blocked.blocking_reasons
    assert "collision_proof_approximate" in blocked.warnings

    scoped = _input(collision_proof_status="approximate", strict_swept_ccd=False,
                    unmodeled_entities=[])
    blocked = core.evaluate_export_gate(scoped)
    assert blocked.allowed is False
    assert "collision_proof_approximate" in blocked.blocking_reasons


def test_approximate_simulation_is_diagnostic_only():
    decision = core.evaluate_export_gate(_input(simulation_verdict="passed_approximate"))
    assert decision.allowed is False
    assert "simulation_passed_approximate" in decision.blocking_reasons
    assert decision.warnings == ["simulation_passed_approximate"]


def test_blocking_reasons_are_stable_and_de_duplicated():
    broken = core.evaluate_export_gate(_input(
        plan_state="STALE", simulation_verdict="failed", global_coverage=0.1,
        strict_swept_ccd=False, scanner_production_ready=False,
        calibration_verified=False, backend_parity="failed"))
    first = list(broken.blocking_reasons)
    assert len(first) == len(set(first))
    second = core.evaluate_export_gate(_input(
        plan_state="STALE", simulation_verdict="failed", global_coverage=0.1,
        strict_swept_ccd=False, scanner_production_ready=False,
        calibration_verified=False, backend_parity="failed"))
    assert list(second.blocking_reasons) == first
    assert broken.code == "PLAN_STALE"  # first reason in the documented order
    assert json.loads(broken.to_json())["blocking_reasons"] == first


def test_gate_is_pure_and_does_not_mutate_its_input():
    gate = _input()
    before = json.dumps(json.loads(gate.current_fingerprint.to_json()), sort_keys=True)
    core.evaluate_export_gate(gate)
    core.evaluate_export_gate(gate)
    assert json.dumps(json.loads(gate.current_fingerprint.to_json()), sort_keys=True) == before
    assert gate.plan_state == "PLAN_READY"


# ---------------------------------------------------------------------------
# §7.2: one fingerprint, one hashing implementation
# ---------------------------------------------------------------------------
def test_python_and_kernel_fingerprints_share_one_digest_and_cache_key():
    """The transport object must not have its own idea of "same inputs"."""
    from inspect_studio.fingerprint import (
        PlanInputFingerprint,
        build_fingerprint,
        cache_key,
    )

    python_fingerprint = build_fingerprint(
        scanner_capability_digest=DIGEST_A, planner_version="p",
        backend_semantic_version="b", seed=3,
    )
    kernel_fingerprint = python_fingerprint.to_kernel()
    assert kernel_fingerprint.digest() == python_fingerprint.digest()
    assert cache_key(python_fingerprint, "production") == kernel_fingerprint.cache_key("production")
    # A missing domain is None here and "" in the kernel: same meaning, and the
    # conversion is lossless in both directions.
    assert python_fingerprint.target_spec_digest is None
    assert kernel_fingerprint.target_spec_digest == ""
    assert PlanInputFingerprint.from_kernel(kernel_fingerprint) == python_fingerprint
    # Different inputs must never share an identity.
    other = build_fingerprint(
        scanner_capability_digest=DIGEST_B, planner_version="p",
        backend_semantic_version="b", seed=3,
    )
    assert other.digest() != python_fingerprint.digest()
    assert cache_key(other, "production") != cache_key(python_fingerprint, "production")


def test_canonical_digest_reuses_the_kernel_sha256():
    """Per-domain digests are hashed by the kernel, not by a second hashlib call."""
    from inspect_studio.fingerprint import canonical_digest

    payload = {"b": [2, 3], "a": {"z": 1, "y": None}}
    expected = core.sha256_hex(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                          ensure_ascii=False, allow_nan=False))
    assert canonical_digest(payload) == expected
    # Version/timestamp keys and _note documentation never affect the digest.
    noisy = dict(payload, schema_version="9.9", created_at_utc="2026-01-01T00:00:00Z")
    noisy["_note"] = "explains the numbers"
    assert canonical_digest(noisy) == expected


def test_plan_version_is_derived_from_the_cache_key():
    from inspect_studio.fingerprint import build_fingerprint, plan_version_for

    fingerprint = build_fingerprint(
        scanner_capability_digest=DIGEST_A, planner_version="p",
        backend_semantic_version="b", seed=1,
    )
    version = plan_version_for(fingerprint)
    assert version.startswith("plan-") and len(version) == len("plan-") + 12
    assert version == plan_version_for(fingerprint.to_kernel())
    changed = build_fingerprint(
        scanner_capability_digest=DIGEST_A, planner_version="p",
        backend_semantic_version="b", seed=2,
    )
    assert plan_version_for(changed) != version


def test_kernel_fingerprint_rejects_a_malformed_digest_from_python():
    """The kernel stays the validator even when Python built the object."""
    from inspect_studio.config import ConfigError
    from inspect_studio.fingerprint import build_fingerprint

    fingerprint = build_fingerprint(
        scanner_capability_digest=DIGEST_A, planner_version="p",
        backend_semantic_version="b", seed=1,
    )
    kernel = fingerprint.to_kernel()
    kernel.workpiece_digest = "sha256:not-hex"
    with pytest.raises(core.InspectRuntimeError) as info:
        kernel.validate()
    assert info.value.args[0]["code"] == "CONFIG_INVALID"
    # And the Python layer refuses the same value earlier, with the same field.
    with pytest.raises(ConfigError):
        build_fingerprint(workpiece_digest="sha256:not-hex")
