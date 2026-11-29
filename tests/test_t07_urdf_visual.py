"""T07: URDF visual geometry used by the Studio 3D scene."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import urdf_visual  # noqa: E402

DEMO = Path(__file__).resolve().parents[1] / "configs" / "demo_arm.urdf"


def test_demo_urdf_is_self_contained_and_matches_the_kinematic_chain():
    robot = urdf_visual.parse_urdf_visual(str(DEMO))
    assert robot.name == "inspectstudio_demo_arm"
    assert len(robot.links) == 7  # base + 6 axes, same as Scenario.link_frames
    assert len(robot.joints) == 6
    assert all(joint.joint_type == "revolute" for joint in robot.joints)
    assert robot.joints[0].parent == "base_link"
    assert robot.joints[-1].child == "tool0"
    assert robot.joints[0].lower is not None
    assert robot.joints[0].axis == [0.0, 0.0, 1.0]


def test_urdf_metres_are_converted_to_millimetres():
    robot = urdf_visual.parse_urdf_visual(str(DEMO))
    visual = robot.links[0].visuals[0]
    assert visual.kind == "cylinder"
    assert visual.params["radius_mm"] == pytest.approx(90.0)
    assert visual.params["height_mm"] == pytest.approx(150.0)
    assert visual.origin_xyz_mm == pytest.approx([0.0, 0.0, 75.0])


def test_inline_xml_is_accepted():
    xml = """<robot name="inline">
      <link name="base"><visual><origin xyz="0 0 0.5"/>
        <geometry><box size="0.2 0.3 0.4"/></geometry></visual></link>
    </robot>"""
    robot = urdf_visual.parse_urdf_visual(xml)
    assert robot.source == "<inline>"
    assert robot.links[0].visuals[0].params["size_mm"] == pytest.approx([200.0, 300.0, 400.0])


def test_invalid_xml_is_rejected():
    with pytest.raises(ValueError):
        urdf_visual.parse_urdf_visual("<not-a-robot/>")


def test_build_link_meshes_applies_link_frames_and_colours():
    o3d = pytest.importorskip("open3d")
    robot = urdf_visual.parse_urdf_visual(str(DEMO))
    frames = [np.eye(4) for _ in range(7)]
    meshes = urdf_visual.build_link_meshes(o3d, robot, frames)
    assert len(meshes) == 25  # multi-primitive industrial demo arm
    assert all(len(geometry.vertices) > 0 for _, geometry, _ in meshes)
    assert all(len(colour) == 3 for _, _, colour in meshes)
    assert meshes[0][0].startswith("urdf:base_link")
    assert meshes[0][2] == pytest.approx([0.16, 0.19, 0.23])
    assert meshes[1][2] == pytest.approx([0.95, 0.42, 0.10])


def test_mesh_file_missing_is_skipped_not_fatal():
    o3d = pytest.importorskip("open3d")
    xml = """<robot name="mesh">
      <link name="base"><visual><geometry>
        <mesh filename="does-not-exist.stl"/>
      </geometry></visual></link>
    </robot>"""
    robot = urdf_visual.parse_urdf_visual(xml)
    assert urdf_visual.build_link_meshes(o3d, robot, [np.eye(4)]) == []


def test_demo_urdf_text_is_stable():
    assert urdf_visual.demo_urdf_text() == DEMO.read_text(encoding="utf-8")


def test_demo_link_members_follow_the_folded_dh_chain():
    """Each link's main member must point at the next DH frame, not straight up.

    Regression guard: an earlier demo stacked every primitive along local +Z,
    which rendered as a pile of disconnected blocks instead of an arm.
    """
    robot = urdf_visual.parse_urdf_visual(str(DEMO))
    # (link index, expected local member direction of its long cylinder)
    expected = {
        1: (1.0, 0.0, 0.0),   # upper arm along +X
        2: (0.0, 1.0, 0.0),   # elbow bridge along +Y
        3: (0.0, 0.0, 1.0),   # forearm along +Z
        5: (0.0, 0.0, 1.0),   # wrist along +Z
    }
    for link_index, want in expected.items():
        visuals = robot.links[link_index].visuals
        member = next(v for v in visuals if v.kind == "cylinder")
        direction = urdf_visual._rpy_matrix(member.origin_rpy_rad) @ np.array([0.0, 0.0, 1.0])
        assert direction == pytest.approx(want, abs=1e-6), (
            f"link {link_index} member points at {direction}, expected {want}"
        )


def test_demo_joint_origins_match_consecutive_dh_frames():
    """Joint origins are the exact relative transforms of the reference chain."""
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    from inspect_studio.config import load_config  # noqa: E402
    from inspect_studio.scenario import build_kinematics  # noqa: E402

    chain = build_kinematics(load_config(_Path(__file__).resolve().parents[1] / "configs"))
    frames = [np.asarray(f) for f in chain.link_frames(np.zeros(chain.dof()))]
    robot = urdf_visual.parse_urdf_visual(str(DEMO))
    for index, joint in enumerate(robot.joints):
        relative = np.linalg.inv(frames[index]) @ frames[index + 1]
        assert joint.origin_xyz_mm == pytest.approx(relative[:3, 3], abs=1e-3)
