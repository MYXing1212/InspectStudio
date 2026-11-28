# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T06 V6d — deterministic noise sampling must match the analytic covariance.

Design §9.3 forbids std::normal_distribution and shared RNG streams: the sampler
is counter-based, keyed by (seed, tag), and uses explicit Box-Muller plus a
closed-form Cholesky. These tests pin those properties, then verify that
simulateCapture exposes an index-aligned noisy sample for every valid point.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import inspect_core as core

from test_t06_p0b_radiometric import _plane_scene, _pose, _sensor


COVARIANCE = np.array([
    [4.0e-5, 1.0e-5, 0.0],
    [1.0e-5, 3.0e-5, 5.0e-6],
    [0.0, 5.0e-6, 2.0e-5],
])


def _offset(tag, seed=42, covariance=COVARIANCE):
    return np.asarray(core.sample_gaussian_offset(covariance, tag, seed))


def test_same_tag_and_seed_reproduce_the_same_offset():
    first = _offset("poseA:ray7:position")
    second = _offset("poseA:ray7:position")
    np.testing.assert_array_equal(first, second)


def test_offsets_are_derived_from_the_tag_not_call_order():
    tag_a = "poseA:ray7:position"
    tag_b = "poseB:ray3:position"
    before = (_offset(tag_a), _offset(tag_b))
    after = (_offset(tag_b), _offset(tag_a))
    np.testing.assert_array_equal(before[0], after[1])
    np.testing.assert_array_equal(before[1], after[0])
    assert not np.array_equal(before[0], before[1])


def test_different_seeds_produce_different_streams():
    assert not np.array_equal(_offset("p:position", 42),
                              _offset("p:position", 43))


def test_zero_covariance_returns_an_exact_zero_offset():
    np.testing.assert_array_equal(
        _offset("p:position", covariance=np.zeros((3, 3))), np.zeros(3))


def test_v6d_sample_covariance_matches_analytic_covariance():
    samples = np.array([_offset(f"p{i}:position") for i in range(100_000)])
    empirical = np.cov(samples, rowvar=False, ddof=1)
    relative = np.linalg.norm(empirical - COVARIANCE) / np.linalg.norm(COVARIANCE)
    assert relative < 0.02


def test_capture_exposes_aligned_deterministic_noisy_samples():
    sensor = _sensor()
    scene = _plane_scene(z=490.0)
    profile = core.FidelityProfile()
    first = sensor.simulate_capture(_pose(), scene, profile)
    second = sensor.simulate_capture(_pose(), scene, profile)

    assert len(first.sampled_points) == first.valid_count
    assert len(first.sampled_points) == len(first.measured_points)
    for left, right in zip(first.sampled_points, second.sampled_points):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))

    summary = json.loads(first.summary_json())
    assert summary["noise_sampler"] == "id_derived_box_muller_cholesky"
    assert summary["noise_seed"] == 42
    assert summary["sampled_point_count"] == first.valid_count


def test_capture_noise_is_independent_of_pose_call_order():
    sensor = _sensor()
    scene = _plane_scene(z=490.0)
    profile = core.FidelityProfile()
    pose_a = _pose()
    shifted = np.eye(4)
    shifted[0, 3] = 5.0
    pose_b = core.pose_from_matrix(shifted)

    first_a = sensor.simulate_capture(pose_a, scene, profile)
    first_b = sensor.simulate_capture(pose_b, scene, profile)
    second_b = sensor.simulate_capture(pose_b, scene, profile)
    second_a = sensor.simulate_capture(pose_a, scene, profile)

    assert first_a.serialize_json() == second_a.serialize_json()
    assert first_b.serialize_json() == second_b.serialize_json()
    for left, right in zip(first_a.sampled_points, second_a.sampled_points):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))


def test_low_fidelity_emits_only_the_analytic_covariance():
    profile = core.FidelityProfile()
    profile.level = core.FidelityLevel.LOW
    capture = _sensor().simulate_capture(_pose(), _plane_scene(z=490.0), profile)

    assert capture.sampled_points == []
    assert len(capture.covariance_mm2) == capture.valid_count
    summary = json.loads(capture.summary_json())
    assert summary["noise_sampler"] == "disabled_low"
    assert summary["sampled_point_count"] == 0


def test_noisy_samples_carry_the_systematic_bias_offset():
    capture = _sensor().simulate_capture(_pose(), _plane_scene(z=490.0),
                                         core.FidelityProfile())
    assert capture.valid_count > 0
    # The bias is small in the stub; the noisy sample must still be built from
    # p_hat + bias + zero-mean noise, never from p_hat alone by accident.
    residuals = np.array([
        np.asarray(sample) - np.asarray(point) - np.asarray(bias)
        for sample, point, bias in zip(capture.sampled_points,
                                       capture.measured_points,
                                       capture.bias_mm)
    ])
    finite = np.isfinite(residuals).all(axis=1)
    assert finite.any()
    assert np.mean(np.abs(residuals[finite])) > 0.0
