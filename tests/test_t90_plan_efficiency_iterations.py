# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T90 -- invariants kept by the ten planning-efficiency iterations.

Each optimisation in this series had to keep the planning result byte-identical
to the reference implementation while removing redundant work.  These focused
tests pin the equivalences that are easy to break later:

* ``VisualSelfCollisionModel.clear`` is the boolean form of ``not measure``;
* ``RobotKinematics.link_frames`` keeps the ``rotation_axis_angle`` arithmetic
  while reusing per-joint skew matrices;
* ``camera_sim._pixel_ray_from_model`` is the same ray as ``_pixel_ray``;
* ``PosedRayCaster.any_hit_before`` skips already-blocked rays across bodies
  without changing any per-target verdict;
* ``plan_bundle.jsonable`` / ``dumps`` / digest helpers match the reference
  recursive conversion and canonical JSON bytes, and ``auto_export_plan`` can
  reuse an already built bundle;
* the scene-dataset smooth-route record drops the wall-clock ``elapsed_s`` so
  content-addressed plan bundles stay deterministic.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))

import inspect_studio  # noqa: E402,F401  (registers CUDA DLL dirs before inspect_core)
import inspect_core as core  # noqa: E402

from inspect_studio import plan_bundle, target_pose_sampler  # noqa: E402
from sim import camera_sim, pose_probe, robot_kinematics, urdf_visual  # noqa: E402


# ---------------------------------------------------------------------------
# Visual self-collision boolean gate
# ---------------------------------------------------------------------------
def _demo_visual_model():
    robot = urdf_visual.parse_urdf_visual(str(ROOT / "configs" / "demo_arm.urdf"))
    kin = robot_kinematics.RobotKinematics(robot, tip_link="tool0")
    return pose_probe.VisualSelfCollisionModel(robot), kin


def test_visual_clear_matches_not_measure():
    model, kin = _demo_visual_model()
    rng = np.random.default_rng(2026)
    poses = [
        np.zeros(6),
        np.radians([0.0, 61.0, 70.1, 53.6, 0.0, 0.0]),
        np.radians([0.0, -90.0, 0.0, 0.0, 0.0, 0.0]),
        np.radians([0.0, 0.0, -45.0, 0.0, 0.0, 0.0]),
    ]
    poses += [rng.uniform(-1.2, 1.2, size=6) for _ in range(16)]
    collisions = 0
    for q in poses:
        frames = kin.link_frames(q)
        rows = model.measure(frames)
        assert rows is not None
        declared_clear = model.clear(frames)
        assert declared_clear is not None
        assert declared_clear == (rows == []), f"clear() disagreed with measure() at {q.tolist()}"
        collisions += int(bool(rows))
    # The sample set must exercise both branches, not just the clear one.
    assert 0 < collisions < len(poses)


# ---------------------------------------------------------------------------
# Robot kinematics precomputed constants
# ---------------------------------------------------------------------------
def test_link_frames_match_rotation_axis_angle_reference():
    robot = urdf_visual.parse_urdf_visual(str(ROOT / "configs" / "demo_arm.urdf"))
    kin = robot_kinematics.RobotKinematics(robot, tip_link="tool0")
    rng = np.random.default_rng(7)
    for _ in range(6):
        q = rng.uniform(-1.0, 1.0, size=kin.dof)
        frames = dict(zip(kin.link_names, kin.link_frames(q)))
        reference = {name: np.eye(4) for name in kin.link_names}
        for state, origin, parent, kind, data in kin._frame_steps:
            base = reference[parent] @ origin
            if kind == 0:
                base = base @ robot_kinematics.rotation_axis_angle(state.axis, float(q[state.index]))
            elif kind == 1:
                move = np.eye(4)
                move[:3, 3] = data * float(q[state.index])
                base = base @ move
            reference[state.child] = base
        for name in kin.link_names:
            assert np.array_equal(frames[name], reference[name]), f"frame {name} diverged"


# ---------------------------------------------------------------------------
# Stereo pixel ray model
# ---------------------------------------------------------------------------
def test_pixel_ray_model_matches_pixel_ray():
    camera = {
        "position_mm": [120.0, -240.0, 310.0],
        "quaternion_wxyz": [0.9239, 0.0, 0.3827, 0.0],
    }
    model = camera_sim._pixel_ray_model(camera, 60.0, 1280, 720)
    rng = np.random.default_rng(11)
    pixels = np.column_stack([rng.uniform(0.0, 1280.0, 24), rng.uniform(0.0, 720.0, 24)])
    for u, v in pixels:
        old_origin, old_direction = camera_sim._pixel_ray(camera, float(u), float(v), 60.0, 1280, 720)
        new_origin, new_direction = camera_sim._pixel_ray_from_model(model, float(u), float(v))
        assert np.array_equal(old_origin, new_origin)
        assert np.array_equal(old_direction, new_direction)


# ---------------------------------------------------------------------------
# PosedRayCaster early-skip across bodies
# ---------------------------------------------------------------------------
def test_posed_ray_caster_skip_matches_per_body_reference():
    rng = np.random.default_rng(19)
    mismatches = 0
    for _case in range(4):
        bodies = []
        for index in range(4):
            vertices = rng.normal(size=(80, 3)) * 20.0
            triangles = rng.integers(0, len(vertices), size=(40, 3)).astype(np.int32)
            caster = core.RayCaster()
            caster.build(
                np.ascontiguousarray(vertices, dtype=np.float64),
                np.ascontiguousarray(triangles),
            )
            if index == 0:
                bodies.append((caster, None, None))
            else:
                rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
                if np.linalg.det(rotation) < 0:
                    rotation[:, 0] *= -1.0
                translation = rng.normal(size=3) * 15.0
                bodies.append((caster, rotation, translation))
        posed = core.PosedRayCaster()
        for caster, rotation, translation in bodies:
            if rotation is None:
                posed.add_static(caster)
            else:
                posed.add_body(
                    caster,
                    np.ascontiguousarray(rotation, dtype=np.float64),
                    np.ascontiguousarray(translation, dtype=np.float64),
                )
        for _query in range(8):
            origin = rng.normal(size=3) * 30.0
            targets = rng.normal(size=(24, 3)) * 30.0
            lengths = np.linalg.norm(targets - origin, axis=1)
            thresholds = lengths * rng.uniform(0.05, 1.0, size=24)
            got = np.asarray(posed.any_hit_before(origin, targets, thresholds), dtype=bool)
            reference = np.zeros(24, dtype=bool)
            for caster, rotation, translation in bodies:
                if rotation is None:
                    hits = caster.any_hit_before(origin, targets, thresholds)
                else:
                    hits = caster.any_hit_before(
                        (origin - translation) @ rotation,
                        (targets - translation) @ rotation,
                        thresholds,
                    )
                reference |= np.asarray(hits, dtype=bool)
            if not np.array_equal(got, reference):
                mismatches += 1
    assert mismatches == 0


# ---------------------------------------------------------------------------
# plan_bundle clean helpers and bundle reuse
# ---------------------------------------------------------------------------
def _reference_jsonable(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return value.as_posix()
    if hasattr(value, "tolist"):
        return _reference_jsonable(value.tolist())
    if hasattr(value, "item"):
        return _reference_jsonable(value.item())
    if isinstance(value, MappingProxyType) or isinstance(value, dict):
        return {str(key) if not isinstance(key, str) else key: _reference_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_reference_jsonable(item) for item in value]
    raise TypeError(type(value))


def test_plan_bundle_clean_helpers_match_legacy_reference():
    payload = {
        "array": np.array([[1.5, 2.0, 3.25], [4.0, 5.0, 6.0]]),
        "scalar": np.float64(0.125),
        "integer": np.int64(7),
        "path": Path("a/b/c.json"),
        "nested": (
            {"tuple": (1, 2, {"inner": [np.int32(3), True, None]})},
            MappingProxyType({"proxy": "value"}),
        ),
    }
    expected = _reference_jsonable(payload)
    assert plan_bundle.jsonable(payload) == expected
    legacy_text = (
        json.dumps(expected, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    assert plan_bundle.dumps(payload) == legacy_text
    body = {key: value for key, value in expected.items() if key != "digest"}
    compact = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    expected_digest = "sha256:" + hashlib.sha256(compact.encode("utf-8")).hexdigest()
    document = dict(expected)
    document["digest"] = "sha256:ignored"
    assert plan_bundle._digest(document) == expected_digest
    assert plan_bundle._digest_clean(document) == expected_digest
    with pytest.raises(TypeError):
        plan_bundle.jsonable(object())


def _sample_payload() -> dict:
    trajectory = {
        "waypoints": [{"q_rad": [0.0] * 6, "is_measurement": True}],
        "segments": [],
        "measurement_station_count": 1,
        "plan_version": "t90-plan",
        "valid": True,
    }
    coverage = {"global_coverage": 0.75, "per_point_covered": [True, False, True, False]}
    timeline = {"frames": [], "frame_count": 0, "timeline_digest": "sha256:t90", "plan_version": "t90-plan"}
    return {
        "trajectory_payload": trajectory,
        "coverage_payload": coverage,
        "simulation_timeline": timeline,
        "station_link_frames": [[[[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]]],
    }


def test_auto_export_reuses_prebuilt_bundle(tmp_path: Path):
    payload = _sample_payload()
    report = {"plan_version": "t90-plan", "status": "ok"}
    bundle = plan_bundle.build_plan_bundle(payload, report)
    assert bundle["digest"] == plan_bundle._digest_clean(bundle)
    assert bundle["trajectory_digest"] == plan_bundle._payload_digest_clean(
        plan_bundle.jsonable(payload)["trajectory_payload"]
    )
    first = plan_bundle.auto_export_plan(payload, report=report, root=tmp_path / "plain")
    second = plan_bundle.auto_export_plan(payload, root=tmp_path / "reused", bundle=bundle)
    assert first.parent.name == second.parent.name
    assert first.parent.name.startswith("plan_")
    for name in ("plan_bundle.json", "trajectory.json", "coverage.json", "summary.md"):
        assert (first.parent / name).read_bytes() == (second.parent / name).read_bytes()


# ---------------------------------------------------------------------------
# Smooth-route scene dataset record is deterministic
# ---------------------------------------------------------------------------
def test_public_smooth_record_drops_elapsed_s():
    class _Summary:
        calls = 0

        def summary(self, goal_points):
            self.calls += 1
            return {
                "elapsed_s": 1.25,
                "goal_points": int(goal_points),
                "stations": 5,
                "reached_goal": True,
            }

    smooth = _Summary()
    record = target_pose_sampler._public_smooth_record(smooth, 12)
    assert "elapsed_s" not in record
    assert record == {"goal_points": 12, "stations": 5, "reached_goal": True}
    assert smooth.calls == 1
    assert math.isfinite(1.25)
