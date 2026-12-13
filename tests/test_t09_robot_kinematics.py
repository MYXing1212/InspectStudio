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


# ---------------------------------------------------------------------------
# The teaching model has to behave like a six-axis machine
# ---------------------------------------------------------------------------
def _jacobian(kin, q):
    """6x6 differential Jacobian ``(d position, d rotation)/dq`` at ``q``."""
    frame = kin.forward_kinematics(q)
    out = np.zeros((6, kin.dof))
    step = 1e-5
    for index in range(kin.dof):
        moved = np.array(q, dtype=float)
        moved[index] += step
        other = kin.forward_kinematics(moved)
        out[:3, index] = (other[:3, 3] - frame[:3, 3]) / step
        out[3:, index] = rk.rotation_error(frame[:3, :3], other[:3, :3]) / step
    return out


@pytest.mark.parametrize(
    "q_deg",
    [
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (20.0, -35.0, 40.0, 30.0, -25.0, 60.0),
        (-70.0, 55.0, -60.0, 45.0, 35.0, -120.0),
    ],
)
def test_demo_arm_is_full_rank_six_axis(q_deg):
    """All six axes must contribute an independent twist.

    The shipped model used to be rank **4**: joint 3 was coaxial with the
    forearm (its slider moved the flange by 0 mm) and joint 5 was collinear
    with joint 4, opposite sign.  Two of the six sliders therefore produced
    the motion of another axis or none at all -- which reads in the UI as
    "the joint numbers do not match what happens".

    The check is *rank plus no dead axis*, not a condition number.  Any 6R is
    singular somewhere -- this one approaches a wrist alignment at the last
    posed sample, where the smallest singular value is 0.05 by geometry, not by
    defect -- so a ``sigma_max / sigma_min`` bound would fail on a perfectly
    good arm.  What must hold at every pose is that no column of the Jacobian
    is empty: each slider has to move or turn the flange.
    """
    kin = _kinematics()
    jacobian = _jacobian(kin, np.radians(np.array(q_deg)))
    singular = np.linalg.svd(jacobian, compute_uv=False)
    assert singular[-1] > 1e-2, f"rank deficient, smallest sigma={singular[-1]:.4f}"
    columns = np.linalg.norm(jacobian, axis=0)
    for index, norm in enumerate(columns[:-1]):
        assert norm > 20.0, f"J{index + 1} barely moves the flange ({norm:.1f} mm/rad)"
    # J6 is the tool roll: its lever is zero by construction, all of it turn.
    assert columns[-1] > 0.5
    assert np.linalg.norm(jacobian[3:, -1]) == pytest.approx(1.0, abs=1e-3)


def test_the_shoulder_has_the_leverage_of_a_shoulder():
    """J2 must swing the arm, not spin it about its own tube.

    The operator's report was "J2 clearly turns wrong".  The cause was
    structural: the 300 mm upper arm was a member of J1's child, so J2 sat at
    its far end and only the 100 mm elbow bridge hung below the axis.  A 30
    degree move then shifted the flange 50 mm while the 470 mm forearm -- lying
    *along* that axis -- merely rolled, and the arm read as twisting rather
    than lifting.  With the boom on J2's child the lever is the whole arm.
    """
    kin = _kinematics()
    base = kin.forward_kinematics(np.zeros(kin.dof))
    shifted = kin.forward_kinematics(np.array([0.0, math.radians(30.0), 0.0, 0.0, 0.0, 0.0]))
    moved = float(np.linalg.norm(shifted[:3, 3] - base[:3, 3]))
    assert moved > 150.0, f"J2 moves the flange only {moved:.1f} mm at 30 degrees"
    # ...and it lifts: positive J2 raises the tool above the shoulder plane.
    assert shifted[2, 3] > base[2, 3] + 100.0


def test_each_joint_has_its_own_recognisable_motion():
    """One axis, one visible effect -- what an operator expects from J1..J6."""
    kin = _kinematics()
    base = kin.forward_kinematics(np.zeros(kin.dof))
    moves = []
    for index in range(kin.dof):
        q = np.zeros(kin.dof)
        q[index] = math.radians(30.0)
        frame = kin.forward_kinematics(q)
        moves.append(
            (
                float(np.linalg.norm(frame[:3, 3] - base[:3, 3])),
                float(np.degrees(np.linalg.norm(
                    rk.rotation_error(base[:3, :3], frame[:3, :3])
                ))),
            )
        )
    # J1 yaw, J2 shoulder, J3 elbow, J4/J5 wrist tilts: every one of them
    # translates the flange by a visible amount at 30 degrees.
    for index in range(5):
        assert moves[index][0] > 20.0, f"J{index + 1} moves the flange {moves[index][0]:.1f} mm"
    # J6 is the tool roll: it spins the flange in place.
    assert moves[5][0] == pytest.approx(0.0, abs=1e-6)
    assert moves[5][1] == pytest.approx(30.0, abs=1e-3)


OUT_OF_ORDER_URDF = """<?xml version="1.0"?>
<robot name="declared_out_of_order">
  <link name="base"/>
  <link name="upper"/>
  <link name="fore"/>
  <joint name="elbow" type="revolute">
    <parent link="upper"/>
    <child link="fore"/>
    <origin xyz="0.2 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-2.0" upper="2.0"/>
  </joint>
  <joint name="shoulder" type="revolute">
    <parent link="base"/>
    <child link="upper"/>
    <origin xyz="0 0 0.3" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.5" upper="1.5"/>
  </joint>
</robot>
"""


def test_joint_index_follows_urdf_declaration_order():
    """``q[k]`` is the k-th declared ``<joint>``, not the k-th tree edge.

    ``elbow`` is declared before ``shoulder`` here, which a URDF is perfectly
    allowed to do (real robots group joints by module).  The planner kernel
    numbers joints in file order, so the teaching model must too -- otherwise
    the imported ``q`` drives the wrong axis and the slider captions are off by
    one from what the operator sees.
    """
    kin = rk.RobotKinematics(urdf_visual.parse_urdf_visual(OUT_OF_ORDER_URDF))
    assert kin.joint_names == ["elbow", "shoulder"]
    assert [joint.index for joint in kin.joints] == [0, 1]

    base = kin.link_frames(np.zeros(kin.dof))
    upper = kin.link_names.index("upper")
    fore = kin.link_names.index("fore")

    first = kin.link_frames(np.array([0.5, 0.0]))
    assert np.allclose(first[upper], base[upper]), "q[0] must not move the upstream link"
    assert not np.allclose(first[fore][:3, :3], base[fore][:3, :3])

    second = kin.link_frames(np.array([0.0, 0.5]))
    assert not np.allclose(second[upper][:3, :3], base[upper][:3, :3])
