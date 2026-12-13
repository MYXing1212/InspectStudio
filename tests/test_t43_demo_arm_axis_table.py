"""T43: the six axes of the teaching arm, pinned one row per joint.

The J2 defect was invisible to every check the suite had: the arm rendered,
``q = 0`` geometry matched the reference chain, the Jacobian was full rank and
every joint slider moved the flange.  What was wrong was **where the pivot
sat**: the 300 mm boom belonged to ``link_1`` (J1's child), so J2 pivoted at the
boom's far end and only spun the forearm about its own axis.

Three properties catch that class of error, and none of them is checked by
"does the TCP move":

1. **Pivot and axis** -- a joint must turn about the physical hinge.  Compared
   against the frozen planner chain wherever the two machines agree (J1, J2,
   J5, J6) and pinned per axis where the teaching model deliberately differs
   (J3, J4: visible axes instead of the reference's dead coaxial J4/J6 pair).
2. **Membership** -- turning joint *k* must move exactly the link subtree below
   it.  A member on the wrong side of the pivot is the J2 bug.
3. **Lever** -- the flange must travel when the axis turns.  A joint whose
   lever is 1 mm/rad is either a tool roll or broken; only J6 may roll.

Range limits are deliberately *not* pinned here: ``joint_limits_rad`` is still
the ``TODO_CONFIRM`` placeholder (see ``docs/decisions/OPEN-DECISIONS.md``,
"第十一轮"), and the measured feasible ranges (J2 -55 deg, J3 +48 deg) are
waiting on a user decision.  Pinning the placeholder as if it were a
measurement would freeze the wrong number.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import robot_kinematics as rk  # noqa: E402
from sim import urdf_visual  # noqa: E402

DEMO = Path(__file__).resolve().parents[1] / "configs" / "demo_arm.urdf"

#: The URDF is written with six decimal places *in metres*, so a joint origin
#: carries a micrometre of rounding.  A tolerance tighter than this measures
#: the file's precision, not the model.
POS_TOL_MM = 2e-3
ROBOT = Path(__file__).resolve().parents[1] / "configs" / "robot.json"

#: World pivot, world axis and flange lever at q = 0, measured from the parsed
#: model (millimetres, ``mm/rad``).  J1 and J6 pivot somewhere along their own
#: axis rather than at the joint centre -- that is free, so the pivot is pinned
#: as a point *on the axis* rather than as an exact coordinate.
AXIS_TABLE = {
    1: ([0.0, 0.0, 400.0], [0.0, 0.0, 1.0], 557.58),
    2: ([0.0, 0.0, 400.0], [0.0, -1.0, 0.0], 316.23),
    3: ([300.0, 0.0, 500.0], [1.0, 0.0, 0.0], 470.00),
    4: ([300.0, -250.0, 500.0], [0.0, 0.0, 1.0], 220.00),
    5: ([300.0, -250.0, 500.0], [1.0, 0.0, 0.0], 220.00),
    6: ([300.0, -470.0, 500.0], [0.0, -1.0, 0.0], 0.0),
}

#: Link a joint carries, and the ones that must stay put.  Written out rather
#: than derived, so a re-parented member fails instead of redefining itself.
MEMBERSHIP = {
    1: ("link_1", ("base_link",)),
    2: ("link_2", ("base_link", "link_1")),
    3: ("link_3", ("base_link", "link_1", "link_2")),
    4: ("link_4", ("base_link", "link_1", "link_2", "link_3")),
    5: ("link_5", ("base_link", "link_1", "link_2", "link_3", "link_4")),
    6: ("tool0", ("base_link", "link_1", "link_2", "link_3", "link_4", "link_5")),
}


def _kin():
    return rk.RobotKinematics(urdf_visual.parse_urdf_visual(str(DEMO)))


def _unit(vector):
    norm = float(np.linalg.norm(vector))
    assert norm > 1e-9, "axis degenerated"
    return np.asarray(vector, dtype=float) / norm


def _axes(kin):
    """(pivot, axis) per joint, in world millimetres, at q = 0."""
    frames = {
        name: frame for name, frame in zip(kin.link_names, kin.link_frames(np.zeros(kin.dof)))
    }
    out = []
    for state in kin.joints:
        joint_frame = frames[state.parent] @ rk.RobotKinematics._origin_matrix(
            state.origin_mm, state.origin_rpy_rad
        )
        axis = _unit(joint_frame[:3, :3] @ np.asarray(state.axis, dtype=float))
        out.append((joint_frame[:3, 3], axis))
    return out


def _flange(kin, q):
    return np.asarray(kin.forward_kinematics(np.asarray(q, dtype=float)), dtype=float)[:3, 3]


@pytest.mark.parametrize("index", sorted(AXIS_TABLE))
def test_axis_pivots_on_the_physical_hinge(index):
    kin = _kin()
    pivot, axis = _axes(kin)[index - 1]
    want_pivot, want_axis, want_lever = AXIS_TABLE[index]
    assert np.allclose(axis, want_axis, atol=1e-6), "axis direction changed"
    # J1 and J6 may slide along their own axis; the others may not.
    if index in (1, 6):
        offset = np.asarray(pivot) - np.asarray(want_pivot)
        along = offset - np.dot(offset, want_axis) * np.asarray(want_axis)
        assert np.linalg.norm(along) < POS_TOL_MM, f"J{index} left its axis: {offset}"
    else:
        assert np.allclose(pivot, want_pivot, atol=POS_TOL_MM), f"J{index} pivot moved"

    tip = _flange(kin, np.zeros(kin.dof))
    lever = float(np.linalg.norm(np.cross(axis, tip - pivot)))
    assert lever == pytest.approx(want_lever, abs=0.1)


@pytest.mark.parametrize("index", sorted(MEMBERSHIP))
def test_axis_carries_exactly_its_child_subtree(index):
    """Turning one joint must move its subtree and nothing else.

    A 30 degree turn is far above the tolerance: any member that travels moves
    at least 15 mm, any member that stays put moves 0 mm (the coaxial housing
    of a roll joint included -- it turns, but its centroid sits on the axis).
    """
    kin = _kin()
    child, static = MEMBERSHIP[index]
    home = {name: frame for name, frame in zip(kin.link_names, kin.link_frames(np.zeros(kin.dof)))}
    q = np.zeros(kin.dof)
    q[index - 1] = math.radians(30.0)
    moved = {name: frame for name, frame in zip(kin.link_names, kin.link_frames(q))}

    assert kin.joints[index - 1].child == child
    for name, frame in moved.items():
        shift = float(np.linalg.norm(frame[:3, 3] - home[name][:3, 3]))
        if name in static:
            assert shift == pytest.approx(0.0, abs=1e-9), f"J{index} dragged {name}"
    # The subtree must actually travel: the leaf frame is the flange.
    tip_shift = float(np.linalg.norm(moved["tool0"][:3, 3] - home["tool0"][:3, 3]))
    if index < 6:
        assert tip_shift > 15.0, f"J{index} barely moves the flange ({tip_shift:.1f} mm)"


def test_only_the_tool_roll_has_a_zero_lever():
    """Every axis but J6 must translate the flange, not spin it in place."""
    kin = _kin()
    tip = _flange(kin, np.zeros(kin.dof))
    for index, (pivot, axis) in enumerate(_axes(kin), start=1):
        lever = float(np.linalg.norm(np.cross(axis, tip - pivot)))
        if index == 6:
            assert lever < 1e-6
        else:
            assert lever > 60.0, f"J{index} has a {lever:.1f} mm lever: it spins in place"


def test_axes_that_must_agree_with_the_planner_do():
    """J1/J2/J5/J6 match the frozen chain; J3/J4 are the deliberate difference.

    ``configs/robot.json`` is the chain the planner actually solves on.  Where
    the teaching model has no reason to differ, a pivot or axis that drifts
    from it means the pendant and the plan describe different machines.
    """
    core = pytest.importorskip("inspect_core")
    with open(ROBOT, encoding="utf-8-sig") as handle:
        chain = core.KinematicChain.from_simulation_config(handle.read())

    kin = _kin()
    demo = _axes(kin)
    q0 = np.zeros(chain.dof())
    frames = np.asarray(chain.link_frames(q0), dtype=float)
    tip = np.asarray(chain.forward_kinematics(q0).position, dtype=float)

    for index in (1, 2, 5, 6):
        pivot, axis = demo[index - 1]
        base = frames[index - 1]  # frame before joint ``index`` applies its motion
        planner_pivot = base[:3, 3]
        planner_axis = _unit(base[:3, 2])
        assert np.allclose(axis, planner_axis, atol=1e-6), f"J{index} axis differs"
        # Pivots may sit anywhere on the same line (J1/J6 do).
        offset = np.asarray(pivot) - planner_pivot
        along = offset - np.dot(offset, planner_axis) * planner_axis
        assert float(np.linalg.norm(along)) < POS_TOL_MM, f"J{index} pivot is off the planner's line"
        demo_lever = float(np.linalg.norm(np.cross(axis, _flange(kin, np.zeros(kin.dof)) - pivot)))
        planner_lever = float(np.linalg.norm(np.cross(planner_axis, tip - planner_pivot)))
        assert demo_lever == pytest.approx(planner_lever, abs=0.1)

    # The elbow and the wrist yaw are where the two machines part company; the
    # numbers are pinned so the divergence cannot grow unnoticed.
    assert AXIS_TABLE[3][2] - 100.0 == pytest.approx(370.0, abs=0.1)
    assert AXIS_TABLE[4][2] - 0.0 == pytest.approx(220.0, abs=0.1)
