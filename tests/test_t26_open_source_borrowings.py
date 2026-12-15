# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Functional additions borrowed from surveyed GitHub open-source projects.

Licence note: the reference projects are MIT / GPL and are used for *ideas*
only.  Every implementation here is independent, NumPy/standard-library only,
and never links or vendors their code.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import hand_eye, measurement_quality, viewpoint_sampling  # noqa: E402
from inspect_studio import cli  # noqa: E402


RNG_SEED = 20261201


def _random_pose(rng: np.random.Generator, centre=None, spread=200.0) -> np.ndarray:
    matrix = np.eye(4)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    matrix[:3, :3] = hand_eye._exp_rotvec(axis * rng.uniform(0.2, 2.5))
    if centre is None:
        matrix[:3, 3] = rng.uniform(-spread, spread, size=3)
    else:
        matrix[:3, 3] = np.asarray(centre, dtype=float) + rng.normal(0.0, spread, 3)
    return matrix


def _eye_in_hand_data(count=10, noise=0.0, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    true_x = _random_pose(rng, (40.0, 0.0, 120.0), 10.0)
    target = _random_pose(rng, (320.0, -130.0, 100.0), 5.0)
    samples = []
    for index in range(count):
        robot = _random_pose(rng)
        camera = np.linalg.inv(true_x) @ np.linalg.inv(robot) @ target
        if noise:
            camera[:3, 3] += rng.normal(0.0, noise, 3)
        samples.append(hand_eye.HandEyeSample(robot, camera, index))
    return true_x, samples


def _pose_error(left: np.ndarray, right: np.ndarray) -> tuple:
    position = float(np.linalg.norm(left[:3, 3] - right[:3, 3]))
    rotation = math.degrees(float(np.linalg.norm(
        hand_eye._rotvec(left[:3, :3] @ right[:3, :3].T))))
    return position, rotation


# ---------------------------------------------------------------------------
# Hand-eye calibration
# ---------------------------------------------------------------------------
def test_pose_conversion_round_trip():
    pose = _random_pose(np.random.default_rng(1))
    mapping = hand_eye.pose_from_matrix(pose)
    assert np.allclose(hand_eye.matrix_from_pose(mapping), pose, atol=1e-12)
    nested = {"matrix_4x4": pose.tolist()}
    assert np.allclose(hand_eye.matrix_from_pose(nested), pose, atol=1e-12)


def test_pose_validation_rejects_broken_transforms():
    bad = np.eye(4)
    bad[0, 0] = 2.0
    with pytest.raises(hand_eye.CalibrationError):
        hand_eye.matrix_from_pose(bad.tolist())
    with pytest.raises(hand_eye.CalibrationError):
        hand_eye.matrix_from_pose(np.eye(3))
    with pytest.raises(hand_eye.CalibrationError):
        hand_eye.solve_hand_eye([], "eye_in_hand")


def test_eye_in_hand_recovers_the_exact_transform_without_noise():
    true_x, samples = _eye_in_hand_data()
    result = hand_eye.solve_hand_eye(samples, auto_outliers=False)
    position, rotation = _pose_error(result.transform, true_x)
    assert position < 1e-6
    assert rotation < 1e-6
    assert float(np.max(result.verification_errors_mm)) < 1e-6
    assert result.method in result.methods


def test_eye_in_hand_tolerates_small_pose_noise():
    true_x, samples = _eye_in_hand_data(noise=0.2)
    result = hand_eye.solve_hand_eye(samples, auto_outliers=False)
    position, rotation = _pose_error(result.transform, true_x)
    assert position < 2.0
    assert rotation < 1.0
    assert float(np.median(result.verification_errors_mm)) < 1.0


def test_eye_to_hand_uses_procrustes_and_is_exact():
    rng = np.random.default_rng(3)
    true_x = _random_pose(rng, (100.0, 20.0, 700.0), 4.0)
    samples = []
    for index in range(8):
        camera = _random_pose(rng)
        robot = true_x @ camera
        samples.append(hand_eye.HandEyeSample(robot, camera, index))
    result = hand_eye.solve_hand_eye(samples, "eye_to_hand", auto_outliers=False)
    position, rotation = _pose_error(result.transform, true_x)
    assert position < 1e-6
    assert rotation < 1e-6
    assert result.method == "procrustes"


def test_translation_only_poses_are_rejected_as_degenerate():
    rng = np.random.default_rng(4)
    true_x = _random_pose(rng, (40.0, 0.0, 120.0), 10.0)
    target = _random_pose(rng, (320.0, -130.0, 100.0), 5.0)
    samples = []
    for index in range(6):
        robot = np.eye(4)
        robot[:3, 3] = np.array([300.0 + 30.0 * index, -100.0, 500.0])
        camera = np.linalg.inv(true_x) @ np.linalg.inv(robot) @ target
        samples.append(hand_eye.HandEyeSample(robot, camera, index))
    diversity = hand_eye._pose_diversity(samples)
    assert diversity["rotation_range_deg"] == [0.0, 0.0]
    with pytest.raises(hand_eye.CalibrationError, match="rotations are too small"):
        hand_eye.solve_hand_eye(samples, auto_outliers=False)


def test_verification_warning_appears_when_pose_chain_is_wrong():
    _, samples = _eye_in_hand_data(count=6)
    broken = []
    for index, sample in enumerate(samples):
        target = sample.target_pose.copy()
        target[:3, 3] += np.array([3.0 * index, 0.0, 0.0])
        broken.append(hand_eye.HandEyeSample(sample.robot_pose, target, index))
    result = hand_eye.solve_hand_eye(broken, auto_outliers=False)
    assert float(np.median(result.verification_errors_mm)) > 1.0
    assert any("一致性" in warning for warning in result.warnings)


def test_outlier_sample_is_reported_and_filtered():
    true_x, samples = _eye_in_hand_data(count=10)
    corrupted = list(samples)
    bad = samples[4].target_pose.copy()
    bad[:3, 3] += np.array([40.0, 0.0, 0.0])
    corrupted[4] = hand_eye.HandEyeSample(samples[4].robot_pose, bad, 4)
    result = hand_eye.solve_hand_eye(corrupted, auto_outliers=True)
    assert 4 in result.outliers
    position, rotation = _pose_error(result.transform, true_x)
    assert position < 1e-3
    assert rotation < 1e-3


def test_calibration_payload_contains_config_backfill():
    _, samples = _eye_in_hand_data()
    result = hand_eye.solve_hand_eye(samples)
    payload = hand_eye.calibration_payload(result)
    assert payload["status"] == "ok"
    patch = payload["config_patch"]["robot.json"]["flange_to_sensor"]
    assert patch["calibration_source"] == "hand_eye_calibration"
    assert set(patch["translation_mm"]) == {"x", "y", "z"}
    assert set(patch["rotation_quat"]) == {"qx", "qy", "qz", "qw"}
    assert len(payload["transform"]["matrix_4x4"]) == 4


def test_load_samples_accepts_bom_and_pose_mappings(tmp_path):
    _, samples = _eye_in_hand_data(count=4)
    payload = {
        "convention": "eye_in_hand",
        "samples": [
            {"robot_pose": hand_eye.pose_from_matrix(s.robot_pose),
             "target_pose_in_camera": hand_eye.pose_from_matrix(s.target_pose)}
            for s in samples
        ],
    }
    path = tmp_path / "samples.json"
    path.write_text("\ufeff" + json.dumps(payload), encoding="utf-8")
    loaded = hand_eye.load_samples(path)
    assert len(loaded) == 4
    assert np.allclose(loaded[0].robot_pose, samples[0].robot_pose)


# ---------------------------------------------------------------------------
# Measurement dropout / effective coverage
# ---------------------------------------------------------------------------
def test_default_model_is_monotonic_in_all_three_features():
    model = measurement_quality.default_model()
    assert model.probability(300, 0, 0.5) > model.probability(800, 0, 0.5)
    assert model.probability(490, 5, 0.5) > model.probability(490, 60, 0.5)
    assert model.probability(490, 0, 0.9) > model.probability(490, 0, 0.1)
    assert 0.0 <= float(model.probability(490, 0, 0.5)) <= 1.0


def test_fit_recovers_known_logistic_weights():
    rng = np.random.default_rng(9)
    truth = np.array([1.8, -1.0, -2.2, 1.4])
    samples = []
    for _ in range(600):
        distance = float(rng.uniform(300.0, 700.0))
        incidence = float(rng.uniform(0.0, 80.0))
        intensity = float(rng.uniform(0.0, 1.0))
        design = np.array([1.0, distance / 490.0 - 1.0, incidence / 90.0,
                           intensity - 0.5])
        probability = 1.0 / (1.0 + math.exp(-float(design @ truth)))
        samples.append(measurement_quality.MeasurementSample(
            distance, incidence, intensity, bool(rng.random() < probability)))
    fit = measurement_quality.fit_dropout_model(samples)
    assert np.allclose(fit.model.weights, truth, atol=0.4)
    assert np.all(np.sign(fit.model.weights[1:]) == np.sign(truth[1:]))
    assert fit.log_loss > 0.0
    assert fit.iterations > 0


def test_fit_requires_both_classes_and_enough_samples():
    only_valid = [measurement_quality.MeasurementSample(490, 0, 0.5, True)] * 6
    with pytest.raises(ValueError):
        measurement_quality.fit_dropout_model(only_valid)
    with pytest.raises(ValueError):
        measurement_quality.fit_dropout_model(only_valid[:3])


def test_effective_coverage_is_area_weighted():
    model = measurement_quality.DropoutModel(np.array([0.0, 0.0, 0.0, 0.0]))
    coverage = measurement_quality.effective_coverage(
        model, [490, 490], [0, 0], [0.5, 0.5], [900.0, 100.0]
    )
    assert coverage["effective_coverage"] == pytest.approx(0.5)
    assert coverage["geometric_coverage"] == 1.0
    assert coverage["effective_area_mm2"] == pytest.approx(500.0)
    with pytest.raises(ValueError):
        measurement_quality.effective_coverage(model, [490], [0], [0.5], [1, 2])


def test_measurement_samples_from_payload_validates_ranges():
    good = {"samples": [{"distance_mm": 490, "incidence_deg": 12,
                         "intensity": 0.7, "valid": True, "area_mm2": 3}]}
    assert len(measurement_quality.samples_from_payload(good)) == 1
    bad = {"samples": [{"distance_mm": -1, "incidence_deg": 12,
                        "intensity": 0.7, "valid": True}]}
    with pytest.raises(ValueError):
        measurement_quality.samples_from_payload(bad)


# ---------------------------------------------------------------------------
# Viewpoint candidates and set cover
# ---------------------------------------------------------------------------
def test_fibonacci_hemisphere_is_deterministic_and_axis_aligned():
    first = viewpoint_sampling.fibonacci_hemisphere(200, (0, 0, -1))
    second = viewpoint_sampling.fibonacci_hemisphere(200, (0, 0, -1))
    assert np.array_equal(first, second)
    assert first.shape == (200, 3)
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0)
    assert float(np.max(first[:, 2])) < 1e-9
    assert np.allclose(np.diag(first.T @ first) / 200, [1 / 3] * 3, atol=0.05)
    along = viewpoint_sampling.fibonacci_hemisphere(50, (1, 0, 0))
    assert float(np.min(along[:, 0])) > -1e-9


def test_look_at_poses_point_at_the_target_with_valid_rotations():
    directions = viewpoint_sampling.fibonacci_hemisphere(12)
    poses = viewpoint_sampling.look_at_poses((320, -130, 100), 450.0, directions)
    assert poses.shape == (12, 4, 4)
    centre = np.array([320.0, -130.0, 100.0])
    for pose in poses:
        assert np.allclose(pose[3], [0, 0, 0, 1])
        assert np.linalg.det(pose[:3, :3]) == pytest.approx(1.0)
        assert np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-9)
        assert np.allclose(pose[:3, 2], (pose[:3, 3] - centre) / 450.0, atol=1e-9)
        # Optical axis is local -Z: it must point from the camera at the target.
        optical_axis = -pose[:3, 2]
        to_target = centre - pose[:3, 3]
        assert float(np.dot(optical_axis, to_target / np.linalg.norm(to_target))) == pytest.approx(1.0)


def test_greedy_set_cover_is_minimal_and_reproducible():
    matrix = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=bool)
    first = viewpoint_sampling.greedy_set_cover(matrix)
    second = viewpoint_sampling.greedy_set_cover(matrix)
    assert first.selected == second.selected
    assert first.covered_fraction == second.covered_fraction
    assert first.covered_fraction == 1.0
    assert first.steps == 2
    assert np.array_equal(first.covered, np.any(matrix[list(first.selected)], axis=0))
    expensive = viewpoint_sampling.greedy_set_cover(
        matrix, costs=np.array([100.0, 1.0, 100.0])
    )
    assert expensive.selected[0] == 1
    empty = viewpoint_sampling.greedy_set_cover(np.zeros((0, 3), dtype=bool))
    assert empty.covered_fraction == 0.0
    with pytest.raises(ValueError):
        viewpoint_sampling.greedy_set_cover(matrix, target_fraction=1.5)


# ---------------------------------------------------------------------------
# CLI surface
# ---------------------------------------------------------------------------
def _write_sample_files(tmp_path):
    true_x, samples = _eye_in_hand_data(count=6)
    calib = tmp_path / "calib.json"
    calib.write_text(json.dumps({
        "convention": "eye_in_hand",
        "samples": [
            {"robot_pose": s.robot_pose.tolist(),
             "target_pose_in_camera": s.target_pose.tolist()}
            for s in samples
        ],
    }), encoding="utf-8")
    rng = np.random.default_rng(5)
    observations = []
    for _ in range(40):
        distance = float(rng.uniform(350.0, 650.0))
        incidence = float(rng.uniform(0.0, 50.0))
        intensity = float(rng.uniform(0.1, 1.0))
        probability = 1.0 / (1.0 + math.exp(-(
            2.0 - 1.2 * (distance / 490.0 - 1.0)
            - 2.4 * (incidence / 90.0) + 1.6 * (intensity - 0.5))))
        observations.append({
            "distance_mm": distance, "incidence_deg": incidence,
            "intensity": intensity, "valid": bool(rng.random() < probability),
        })
    quality = tmp_path / "quality.json"
    quality.write_text(json.dumps({"samples": observations}), encoding="utf-8")
    return calib, quality


def _capture_emitted(monkeypatch):
    """The CLI protects fd 1, so intercept its emitter instead of stdout."""
    calls: list = []
    monkeypatch.setattr(cli, "_emit", lambda payload: calls.append(payload))
    return calls


def test_calibrate_subcommand_emits_one_json_document(tmp_path, monkeypatch):
    calib, _ = _write_sample_files(tmp_path)
    out = tmp_path / "result.json"
    calls = _capture_emitted(monkeypatch)
    assert cli.main(["calibrate", "--samples", str(calib), "--out", str(out)]) == 0
    assert len(calls) == 1
    payload = calls[0]
    assert payload["status"] == "ok"
    assert payload["config_patch"]["robot.json"]["flange_to_sensor"]
    assert out.exists()
    assert json.loads(out.read_text(encoding="utf-8")) == payload


def test_quality_subcommand_uses_builtin_prior_with_no_fit(tmp_path, monkeypatch):
    _, quality = _write_sample_files(tmp_path)
    calls = _capture_emitted(monkeypatch)
    assert cli.main(["quality", "--samples", str(quality), "--no-fit"]) == 0
    assert len(calls) == 1
    payload = calls[0]
    assert payload["fit"]["source"] == "builtin_prior"
    assert 0.0 <= payload["coverage"]["effective_coverage"] <= 1.0
    assert "observed_valid_area_fraction" in payload["coverage"]


def test_new_subcommands_report_config_errors_as_json(tmp_path, monkeypatch):
    missing = tmp_path / "missing.json"
    calls = _capture_emitted(monkeypatch)
    assert cli.main(["calibrate", "--samples", str(missing)]) == cli.EXIT_CONFIG
    assert len(calls) == 1
    assert calls[0]["status"] == "error"
    assert calls[0]["code"] == "CONFIG_INVALID"
