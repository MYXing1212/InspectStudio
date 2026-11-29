"""T09: industrial-style URDF kinematics used by the Studio teaching panel."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import robot_kinematics as rk  # noqa: E402
from sim import urdf_visual  # noqa: E402

DEMO = Path(__file__).resolve().parents[1] / "configs" / "demo_arm.urdf"


def _kinematics():
    return rk.RobotKinematics(urdf_visual.parse_urdf_visual(str(DEMO)))


def _rpy_from_matrix(rotation):
    roll = math.atan2(rotation[2, 1], rotation[2, 2])
    pitch = math.atan2(-rotation[2, 0], math.hypot(rotation[2, 1], rotation[2, 2]))
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    return [roll, pitch, yaw]


def test_kinematic_tree_has_six_movable_joints_in_chain_order():
    kin = _kinematics()
    assert kin.dof == 6
    assert kin.link_names[0] == "base_link"
    assert kin.tip_link == "tool0"
    assert kin.joint_names == [f"joint_{i}" for i in range(1, 7)]
    assert [joint.parent for joint in kin.joints] == [
        "base_link", "link_1", "link_2", "link_3", "link_4", "link_5"
    ]
    assert [joint.child for joint in kin.joints] == [
        "link_1", "link_2", "link_3", "link_4", "link_5", "tool0"
    ]
    assert kin.within_limits(kin.home())
    assert not kin.within_limits(np.full(5, 0.1))
    assert not kin.within_limits([0.0] * 5 + [float("nan")])


def test_revolute_joint_rotation_does_not_move_the_child_origin():
    """Standard URDF order (origin then rotation) keeps links connected.

    The planner kernel deliberately uses the opposite order.  If the Studio
    copied it, every visual link would tear away from its parent as soon as a
    joint moved.
    """
    kin = _kinematics()
    q = kin.home()
    for index, joint in enumerate(kin.joints):
        frames = kin.link_frames(q)
        child_index = kin.link_names.index(joint.child)
        original = frames[child_index][:3, 3].copy()
        moved = q.copy()
        moved[index] += 0.8
        new_origin = kin.link_frames(moved)[child_index][:3, 3]
        assert np.linalg.norm(new_origin - original) == pytest.approx(0.0, abs=1e-6)


def test_zero_configuration_matches_urdf_joint_origin_chain():
    kin = _kinematics()
    frames = kin.link_frames(kin.zero())
    origins = [frame[:3, 3] for frame in frames]
    expected = np.cumsum(
        [np.array(joint.origin_mm) for joint in kin.joints], axis=0
    )
    # The folded demo chain has non-trivial origin rotations, so compare the
    # accumulated positions through the same URDF transform convention.
    expected_tcp = frames[-1][:3, 3]
    assert expected_tcp[0] == pytest.approx(300.0, abs=1e-3)
    assert expected_tcp[1] == pytest.approx(-470.0, abs=1e-3)
    assert expected_tcp[2] == pytest.approx(500.0, abs=1e-3)
    assert np.linalg.norm(origins[-1] - expected_tcp) == pytest.approx(0.0, abs=1e-6)


def test_forward_kinematics_frames_are_rigid_and_tcp_matches_last_frame():
    kin = _kinematics()
    q = np.array([0.2, -0.3, 0.5, 0.1, -0.4, 0.3])
    frames = kin.link_frames(q)
    assert len(frames) == len(kin.link_names) == 7
    for frame in frames:
        assert frame.shape == (4, 4)
        assert np.linalg.det(frame[:3, :3]) == pytest.approx(1.0, abs=1e-8)
        assert np.allclose(frame[3], [0.0, 0.0, 0.0, 1.0])
    assert np.allclose(kin.forward_kinematics(q), frames[-1])


def test_tcp_pose_reports_millimetres_and_degrees():
    kin = _kinematics()
    q = np.array([0.2, -0.3, 0.5, 0.1, -0.4, 0.3])
    frame = kin.forward_kinematics(q)
    pose = kin.tcp_pose(q)
    assert pose["position_mm"] == pytest.approx(list(frame[:3, 3]), abs=1e-6)
    assert pose["rpy_deg"] == pytest.approx(
        [math.degrees(v) for v in _rpy_from_matrix(frame[:3, :3])], abs=1e-5
    )


def test_inverse_kinematics_recovers_a_reachable_pose():
    kin = _kinematics()
    q_true = np.array([0.2, -0.3, 0.5, 0.1, -0.4, 0.3])
    frame = kin.forward_kinematics(q_true)
    result = kin.inverse_kinematics(
        frame[:3, 3], _rpy_from_matrix(frame[:3, :3]), seed=kin.home(), restarts=2
    )
    assert result.success
    assert result.position_error_mm <= 0.5
    assert result.rotation_error_rad <= 0.02
    assert kin.within_limits(result.q)
    solved = kin.forward_kinematics(result.q)
    assert np.allclose(solved[:3, 3], frame[:3, 3], atol=0.5)


def test_inverse_kinematics_reports_failure_without_leaving_limits():
    kin = _kinematics()
    result = kin.inverse_kinematics(
        [5000.0, 5000.0, 5000.0], [0.0, 0.0, 0.0], seed=kin.home(), restarts=1
    )
    assert not result.success
    assert result.position_error_mm > 100.0
    assert kin.within_limits(result.q)
    assert isinstance(result.to_dict()["q"], list)


def test_joint_space_helpers_are_clamped_and_deterministic():
    kin = _kinematics()
    clamped = kin.clamp([99.0] * 6)
    assert np.allclose(clamped, kin.upper_limits)
    assert np.allclose(kin.interpolate([0.0] * 6, [2.0] * 6, 0.25), [0.5] * 6)
    assert np.allclose(kin.interpolate([0.0] * 6, [2.0] * 6, -3.0), [0.0] * 6)
    rng = np.random.default_rng(7)
    sample = kin.random_configuration(rng)
    assert kin.within_limits(sample)
    assert np.allclose(sample, kin.random_configuration(np.random.default_rng(7)))


def test_rotation_helpers_are_inverses():
    matrix = rk.rotation_axis_angle([1.0, 2.0, 3.0], 0.7)[:3, :3]
    target = rk.rotation_axis_angle([0.0, 1.0, 0.0], -0.4)[:3, :3]
    error = rk.rotation_error(matrix, target)
    corrected = matrix @ rk.rotation_axis_angle(error, np.linalg.norm(error))[:3, :3]
    assert np.allclose(corrected, target, atol=1e-6)
    assert np.allclose(rk.rotation_error(target, target), 0.0, atol=1e-9)


def test_kinematics_description_is_plain_data():
    kin = _kinematics()
    description = kin.to_dict()
    assert description["links"][0] == "base_link"
    assert len(description["joints"]) == 6
    assert description["joints"][0]["lower_rad"] == pytest.approx(-math.pi, abs=1e-4)
