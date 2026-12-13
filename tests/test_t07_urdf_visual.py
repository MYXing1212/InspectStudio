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
    assert len(meshes) == 31  # multi-primitive industrial demo arm
    assert all(len(geometry.vertices) > 0 for _, geometry, _ in meshes)
    assert all(len(colour) == 3 for _, _, colour in meshes)
    assert meshes[0][0].startswith("urdf:base_link")
    assert meshes[0][2] == pytest.approx([0.16, 0.19, 0.23])
    assert any(
        tag.startswith("urdf:base_link") and colour == pytest.approx([0.95, 0.42, 0.10])
        for tag, _geometry, colour in meshes
    )
    assert meshes[6][0].startswith("urdf:link_1")
    # link_1 is the shoulder yoke only: the 300 mm upper arm belongs to link_2,
    # J2's child, so that the shoulder pivots on the column (see the pivot note
    # in ``urdf_visual.demo_urdf_text``).
    assert meshes[6][2] == pytest.approx([0.16, 0.19, 0.23])
    assert any(
        tag.startswith("urdf:link_2")
        and colour == pytest.approx([0.95, 0.42, 0.10])
        for tag, _geometry, colour in meshes
    )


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
    # link 1 has no long member any more: its only cylinder is the shoulder
    # yoke.  The upper arm is link 2's, so that J2 -- not J1 -- carries the boom.
    expected = {
        2: (1.0, 0.0, 0.0),   # upper arm along +X, then the bridge along +Y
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


def test_demo_primary_members_bridge_consecutive_joint_origins():
    """Every link must actually reach its child joint, not float nearby.

    Checked as a *chain of endpoints* rather than one cylinder per link: a link
    may be an L (link_2 carries the 300 mm upper arm **and** the 100 mm elbow
    bridge, so that the shoulder pivots on the column), and requiring the first
    cylinder alone to span the whole gap would force the boom back onto J1's
    child -- which is exactly the defect this model was fixed for.
    """
    from sim import robot_kinematics  # noqa: E402

    robot = urdf_visual.parse_urdf_visual(str(DEMO))
    kin = robot_kinematics.RobotKinematics(robot)
    frames = kin.link_frames(kin.zero())
    for index in (2, 3, 5):
        target = (np.linalg.inv(frames[index]) @ frames[index + 1])[:3, 3]
        ends = []
        for member in robot.links[index].visuals:
            if member.kind != "cylinder":
                continue
            direction = urdf_visual._rpy_matrix(member.origin_rpy_rad) @ np.array([0.0, 0.0, 1.0])
            half = 0.5 * float(member.params["height_mm"])
            centre = np.asarray(member.origin_xyz_mm, dtype=float)
            ends.append(centre - direction * half)
            ends.append(centre + direction * half)
        assert min(np.linalg.norm(end) for end in ends) < 1e-3, (
            f"link {index} members do not start at its joint"
        )
        assert min(np.linalg.norm(end - target) for end in ends) < 1e-3, (
            f"link {index} members miss the child joint at {target}"
        )


def test_demo_geometry_meets_the_reference_chain_at_zero():
    """The teaching arm must build the *same machine* as the planner chain.

    ``configs/robot.json`` is the frozen reference; the Studio shows the URDF.
    Both are sampled at ``q = 0``, where every joint frame of the chain has to
    be touched by the arm's metal -- a joint origin or a member end.  Pinning
    the per-joint *origins* instead would go further than the truth: the kernel
    composes ``R(q) @ T_origin`` (the rotation pivots at the parent frame), the
    URDF composes ``T_origin @ R(q)`` (it pivots at the joint), so a joint may
    legitimately sit at the previous frame's origin.  What may never happen is
    the arm missing part of the reference skeleton.
    """
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    from inspect_studio.config import load_config  # noqa: E402
    from inspect_studio.scenario import build_kinematics  # noqa: E402
    from sim import robot_kinematics  # noqa: E402

    chain = build_kinematics(load_config(_Path(__file__).resolve().parents[1] / "configs"))
    reference = [np.asarray(f)[:3, 3] for f in chain.link_frames(np.zeros(chain.dof()))]
    robot = urdf_visual.parse_urdf_visual(str(DEMO))
    kin = robot_kinematics.RobotKinematics(robot)
    frames = kin.link_frames(kin.zero())

    points = [np.asarray(frame[:3, 3]) for frame in frames]
    for index, link in enumerate(robot.links):
        origin = frames[index][:3, 3]
        for member in link.visuals:
            if member.kind == "sphere":
                points.append(origin + frames[index][:3, :3] @ np.asarray(member.origin_xyz_mm))
            elif member.kind == "cylinder":
                direction = urdf_visual._rpy_matrix(member.origin_rpy_rad) @ np.array([0.0, 0.0, 1.0])
                half = 0.5 * float(member.params["height_mm"])
                centre = origin + frames[index][:3, :3] @ np.asarray(member.origin_xyz_mm)
                points.extend((centre - frames[index][:3, :3] @ direction * half,
                               centre + frames[index][:3, :3] @ direction * half))
    for wanted in reference:
        assert min(np.linalg.norm(point - wanted) for point in points) < 1.0, (
            f"no arm part reaches the reference chain frame at {np.round(wanted, 1)}"
        )
    # ...and the flange itself must land on the published pose.  1e-3 mm: the
    # URDF stores origins to 1e-6 m, so six compositions drift by 1e-4 mm.
    assert frames[-1][:3, 3] == pytest.approx([300.0, -470.0, 500.0], abs=1e-3)


# ---------------------------------------------------------------------------
# Primitive conventions
# ---------------------------------------------------------------------------
def test_every_primitive_is_centred_on_its_visual_origin():
    """A URDF primitive is centred; Open3D's ``create_box`` is not.

    Regression guard: ``create_box(w, h, d)`` spans ``[0, w] x [0, h] x [0, d]``
    while ``create_cylinder`` / ``create_sphere`` are centred, so applying a
    visual origin straight to a raw box shifts it by half its size.  The demo
    arm's 240 mm side panels then hung 120 mm past the elbow as floating slabs
    and the two gripper fingers collapsed into one offset block -- the arm read
    as "joints not connected" although the kinematic chain was correct.
    """
    o3d = pytest.importorskip("open3d")
    robot = urdf_visual.parse_urdf_visual(str(DEMO))
    frames = [np.eye(4) for _ in range(len(robot.links))]
    meshes = urdf_visual.build_link_meshes(o3d, robot, frames)

    # Identity frames and every demo primitive resolvable -> strict lockstep.
    assert len(meshes) == sum(len(link.visuals) for link in robot.links)
    cursor = 0
    for link in robot.links:
        for visual in link.visuals:
            geometry = meshes[cursor][1]
            cursor += 1
            vertices = np.asarray(geometry.vertices, dtype=float)
            centre = 0.5 * (vertices.min(axis=0) + vertices.max(axis=0))
            assert centre == pytest.approx(
                np.asarray(visual.origin_xyz_mm, dtype=float), abs=1e-6
            ), f"{link.name} {visual.kind} is off its visual origin by {centre}"


def test_box_visuals_are_still_centred_after_a_composed_link_frame():
    """Centring must survive ``frame @ visual_origin``, not cancel it out."""
    o3d = pytest.importorskip("open3d")
    xml = """<robot name="plate">
      <link name="a">
        <visual>
          <origin xyz="0.1 0.02 -0.03" rpy="0 0.5 0.25"/>
          <geometry><box size="0.24 0.035 0.11"/></geometry>
        </visual>
      </link>
      <link name="b"/>
      <joint name="j" type="fixed"><parent link="a"/><child link="b"/>
        <origin xyz="0 0 0"/></joint>
    </robot>"""
    robot = urdf_visual.parse_urdf_visual(xml)
    frame = np.eye(4)
    frame[:3, 3] = [300.0, -200.0, 500.0]
    meshes = urdf_visual.build_link_meshes(o3d, robot, [frame, frame])
    assert len(meshes) == 1
    vertices = np.asarray(meshes[0][1].vertices, dtype=float)
    visual = robot.links[0].visuals[0]
    # Express the built vertices back in the visual's own frame: there the box
    # must be exactly +/- size/2, which proves neither the frame nor the visual
    # origin leaked a translation.
    applied = frame @ urdf_visual._visual_origin_matrix(visual)
    homogeneous = np.column_stack([vertices, np.ones(len(vertices))])
    back = (np.linalg.inv(applied) @ homogeneous.T).T[:, :3]
    half = np.array([240.0, 35.0, 110.0], dtype=float) / 2.0
    assert back.min(axis=0) == pytest.approx(-half, abs=1e-6)
    assert back.max(axis=0) == pytest.approx(half, abs=1e-6)


def test_the_gripper_fingers_straddle_the_tool_axis_symmetrically():
    """A parallel gripper is mirror-symmetric; an offset must be visible here."""
    o3d = pytest.importorskip("open3d")
    robot = urdf_visual.parse_urdf_visual(str(DEMO))
    frames = [np.eye(4) for _ in range(len(robot.links))]
    tool_index = [link.name for link in robot.links].index("tool0")
    tool_meshes = [
        geometry
        for tag, geometry, _colour in urdf_visual.build_link_meshes(o3d, robot, frames)
        if tag.startswith("urdf:tool0:")
    ]
    assert len(tool_meshes) == len(robot.links[tool_index].visuals)

    fingers = []
    for geometry in tool_meshes:
        vertices = np.asarray(geometry.vertices, dtype=float)
        extent = vertices.max(axis=0) - vertices.min(axis=0)
        if np.allclose(extent, [22.0, 34.0, 95.0], atol=1e-6):
            fingers.append(0.5 * (vertices.min(axis=0) + vertices.max(axis=0)))
    assert len(fingers) == 2, "both gripper fingers must be built from the same box"
    centres = sorted(fingers, key=lambda value: value[0])
    assert centres[0][0] == pytest.approx(-44.0, abs=1e-6)
    assert centres[1][0] == pytest.approx(44.0, abs=1e-6)
    assert centres[0][0] == pytest.approx(-centres[1][0], abs=1e-9)
    # Fingers sit at the far end of the tool, above the flange -- not beside it.
    assert centres[0][2] == pytest.approx(112.0, abs=1e-6)


def test_no_arm_part_floats_away_from_the_assembly():
    """Every solid must touch another solid in every pose.

    Objective form of the user-reported symptom ("many joints are not
    connected"): a primitive anchored at the wrong corner, or a frame applied
    twice, moves a part away from its neighbours and leaves it touching nothing.
    AABB overlap with 1 mm of slack catches that while tolerating housings that
    merely butt against each other.
    """
    o3d = pytest.importorskip("open3d")
    from sim import robot_kinematics

    robot = urdf_visual.parse_urdf_visual(str(DEMO))
    kinematics = robot_kinematics.RobotKinematics(robot)
    poses = {
        "zero": [0.0] * 6,
        "folded": [58.791, 36.125, 97.994, -103.021, 163.208, 139.031],
        "stretched": [0.0, 45.0, -60.0, 0.0, 40.0, 0.0],
    }
    slack = 1.0
    # link_2 starts where link_1 does (the shoulder pivots on the column) and
    # reaches the elbow across the boom and the bridge: sqrt(300^2 + 100^2).
    nominal_steps = [400.0, 0.0, 316.2278, 250.0, 0.0, 220.0]
    for label, joints in poses.items():
        frames = kinematics.link_frames([np.radians(value) for value in joints])
        boxes = []
        for tag, geometry, _colour in urdf_visual.build_link_meshes(o3d, robot, frames):
            box = geometry.get_axis_aligned_bounding_box()
            boxes.append(
                (
                    tag,
                    np.asarray(box.get_min_bound(), dtype=float),
                    np.asarray(box.get_max_bound(), dtype=float),
                )
            )
        assert len(boxes) > 20, "the demo arm must actually produce geometry"
        orphans = []
        for index, (tag, low, high) in enumerate(boxes):
            attached = False
            for other in range(len(boxes)):
                if other == index:
                    continue
                _, other_low, other_high = boxes[other]
                if np.all(low <= other_high + slack) and np.all(other_low <= high + slack):
                    attached = True
                    break
            if not attached:
                orphans.append(tag)
        assert orphans == [], f"parts floating free in pose {label}: {orphans}"
        # A rigid chain keeps consecutive link origins at a fixed distance; a
        # joint that translated its child would show up here first.
        steps = [
            float(np.linalg.norm(frames[k][:3, 3] - frames[k - 1][:3, 3]))
            for k in range(1, len(frames))
        ]
        assert steps == pytest.approx(nominal_steps, abs=1e-3), f"pose {label}: {steps}"
