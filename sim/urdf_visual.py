"""URDF visual geometry for the Studio 3D scene.

The kernel already parses URDF kinematics (:meth:`SceneBuilder.load_urdf`),
but its dict drops ``<visual>`` nodes because the planner only needs joint
axes and limits.  This module is the *rendering* counterpart: it keeps visual
primitives, resolves mesh files, and places them with the link frames that the
kinematic chain produces.  It deliberately does not re-implement IK/FK.
"""

from __future__ import annotations

import copy
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "UrdfVisual",
    "UrdfLink",
    "UrdfJoint",
    "parse_urdf_visual",
    "build_link_meshes",
    "build_link_highlight_meshes",
    "clear_mesh_cache",
    "default_tip_link",
    "demo_urdf_text",
]

#: Collision highlight red: saturated enough to read against the dark canvas
#: and distinct from the orange selection tint the scene already uses.
_COLLISION_HIGHLIGHT_RGB: Tuple[float, float, float] = (1.0, 0.16, 0.12)

_MM_PER_M = 1000.0

#: Disk-backed triangle meshes are expensive to re-read on every GUI frame.
#: Keyed by ``(o3d identity, absolute path)`` with an mtime guard so an edited
#: mesh is picked up.  Values are the *untransformed* source geometry; callers
#: clone before applying per-frame transforms so poses never accumulate.
_MESH_CACHE: Dict[Tuple[int, str], Tuple[float, Any]] = {}


def clear_mesh_cache() -> None:
    """Drops cached URDF mesh geometry (used on renderer rebuild and in tests)."""
    _MESH_CACHE.clear()


def _cached_mesh(o3d: Any, path: str, scale: Sequence[float]) -> Any:
    """Returns a fresh, scaled copy of a disk mesh, reusing a cached source.

    Returns ``None`` when the file yields no geometry (Open3D silently returns
    an empty mesh for unsupported formats such as Collada).  Open3D's
    ``scale`` is uniform-only, so non-uniform URDF scales are applied to the
    vertex array directly.
    """
    absolute = os.path.abspath(path)
    try:
        mtime = float(os.path.getmtime(absolute))
    except OSError:  # pragma: no cover - unreadable file falls through to read
        mtime = -1.0
    key = (id(o3d), absolute)
    entry = _MESH_CACHE.get(key)
    if entry is not None and entry[0] == mtime:
        base = entry[1]
    else:
        base = o3d.io.read_triangle_mesh(path)
        _MESH_CACHE[key] = (mtime, base)
    if base is None:
        return None
    clone = getattr(base, "clone", None)
    if callable(clone):
        geometry = clone()
    else:
        # Open3D's TriangleMesh has no clone() in 0.20; returning the cached
        # object directly let scale()/transform() mutate the cache, so the
        # second call scaled the arm by 1000 again (metre-tall links became
        # kilometres).  Deep-copy the cached source instead.
        geometry_ctor = getattr(getattr(o3d, "geometry", None), "TriangleMesh", None)
        try:
            geometry = geometry_ctor(base) if geometry_ctor is not None else copy.deepcopy(base)
        except Exception:  # pragma: no cover - fake mesh in tests
            geometry = copy.deepcopy(base)
    factors = [max(1e-6, float(v)) for v in scale]
    try:
        if len(geometry.vertices) == 0:
            return None
    except Exception:  # pragma: no cover - exotic geometry double
        pass
    if all(abs(value - factors[0]) <= 1e-12 for value in factors):
        geometry.scale(factors[0], np.array([0.0, 0.0, 0.0], dtype=float))
        return geometry
    try:
        vertices = np.asarray(geometry.vertices, dtype=float)
        if vertices.size:
            geometry.vertices = o3d.utility.Vector3dVector(vertices * np.asarray(factors))
            return geometry
    except Exception:  # pragma: no cover - non-numeric fake mesh in tests
        pass
    geometry.scale(factors[0], np.array([0.0, 0.0, 0.0], dtype=float))
    return geometry


@dataclass
class UrdfVisual:
    kind: str
    params: Dict[str, Any]
    origin_xyz_mm: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    origin_rpy_rad: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    color_rgb: Optional[List[float]] = None


@dataclass
class UrdfLink:
    name: str
    visuals: List[UrdfVisual] = field(default_factory=list)


@dataclass
class UrdfJoint:
    name: str
    joint_type: str
    parent: str
    child: str
    origin_xyz_mm: List[float]
    origin_rpy_rad: List[float]
    axis: List[float]
    lower: Optional[float]
    upper: Optional[float]


@dataclass
class UrdfRobotVisual:
    name: str
    source: str
    links: List[UrdfLink]
    joints: List[UrdfJoint]


def _xyz(value: Optional[str], default: Sequence[float] = (0.0, 0.0, 0.0)) -> List[float]:
    if not value:
        return [float(v) for v in default]
    parts = [float(v) for v in value.replace(",", " ").split()]
    if len(parts) != 3:
        raise ValueError(f"expected 3 numbers, got {value!r}")
    return [part * _MM_PER_M for part in parts]


def _rpy(value: Optional[str]) -> List[float]:
    if not value:
        return [0.0, 0.0, 0.0]
    parts = [float(v) for v in value.replace(",", " ").split()]
    if len(parts) != 3:
        raise ValueError(f"expected 3 angles, got {value!r}")
    return parts


def _origin(node: Optional[ET.Element]) -> Tuple[List[float], List[float]]:
    if node is None:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    return _xyz(node.get("xyz")), _rpy(node.get("rpy"))


def parse_urdf_visual(source: str) -> UrdfRobotVisual:
    """Parses a URDF file path or inline XML, keeping ``<visual>`` geometry."""
    try:
        if os.path.isfile(source):
            root = ET.parse(source).getroot()
            resolved_source = os.path.abspath(source)
        else:
            root = ET.fromstring(source)
            resolved_source = "<inline>"
    except (OSError, ET.ParseError) as exc:
        raise ValueError(f"URDF parse failed: {exc}") from exc
    if root.tag != "robot":
        raise ValueError(f"URDF root must be <robot>, got <{root.tag}>")

    links: List[UrdfLink] = []
    for node in root.findall("link"):
        link = UrdfLink(name=node.get("name", ""))
        for visual_node in node.findall("visual"):
            xyz, rpy = _origin(visual_node.find("origin"))
            geometry = visual_node.find("geometry")
            if geometry is None or len(geometry) == 0:
                continue
            child = list(geometry)[0]
            kind = child.tag
            params: Dict[str, Any] = {}
            if kind == "box":
                params["size_mm"] = _xyz(child.get("size"), (0.1, 0.1, 0.1))
            elif kind == "cylinder":
                params["radius_mm"] = float(child.get("radius", "0.01")) * _MM_PER_M
                params["height_mm"] = float(child.get("length", "0.1")) * _MM_PER_M
            elif kind == "sphere":
                params["radius_mm"] = float(child.get("radius", "0.01")) * _MM_PER_M
            elif kind == "mesh":
                params["filename"] = str(child.get("filename", ""))
                scale = _xyz(child.get("scale"), (1.0, 1.0, 1.0))
                # URDF scale is dimensionless; _xyz already multiplied by 1000.
                params["scale"] = [value / _MM_PER_M for value in scale]
            else:
                continue
            material = visual_node.find("material")
            colour_node = material.find("color") if material is not None else None
            rgba = colour_node.get("rgba") if colour_node is not None else None
            colour: Optional[List[float]] = None
            if rgba:
                parts = rgba.replace(",", " ").split()
                if len(parts) >= 3:
                    candidate = [float(value) for value in parts[:3]]
                    # A plain white <color rgba="1 1 1 1"/> is the vendor
                    # placeholder in ROS descriptions (AUBO ships it on every
                    # link).  Treating it as a real colour paints the whole
                    # robot flat white; leave it unset so the per-link palette
                    # distinguishes the joints.
                    if min(candidate) < 0.999:
                        colour = candidate
            link.visuals.append(
                UrdfVisual(
                    kind, params, origin_xyz_mm=xyz, origin_rpy_rad=rpy,
                    color_rgb=colour,
                )
            )
        links.append(link)

    joints: List[UrdfJoint] = []
    for node in root.findall("joint"):
        xyz, rpy = _origin(node.find("origin"))
        axis_node = node.find("axis")
        axis = _xyz(axis_node.get("xyz"), (0.0, 0.0, 1.0)) if axis_node is not None else [0.0, 0.0, 1.0]
        axis = [value / _MM_PER_M for value in axis]  # direction, not position
        limit_node = node.find("limit")
        lower = float(limit_node.get("lower")) if limit_node is not None and limit_node.get("lower") else None
        upper = float(limit_node.get("upper")) if limit_node is not None and limit_node.get("upper") else None
        joints.append(
            UrdfJoint(
                name=node.get("name", ""),
                joint_type=node.get("type", "fixed"),
                parent=(node.find("parent").get("link", "") if node.find("parent") is not None else ""),
                child=(node.find("child").get("link", "") if node.find("child") is not None else ""),
                origin_xyz_mm=xyz,
                origin_rpy_rad=rpy,
                axis=axis,
                lower=lower,
                upper=upper,
            )
        )
    # ROS descriptions (AUBO, many vendor exports) prepend a massless
    # `world` link joined to the real base by a fixed identity joint.  It is
    # an anchor for scene placement, not a robot link: keeping it would make
    # `links[-1]`/`frames[-1]` point at the world origin instead of the
    # flange and hide every moving link from the tool frame.  Drop only the
    # unambiguous wrapper (no visuals, single fixed joint to another link, no
    # movable joint at all), never a real link that merely happens to be
    # called something else.
    link_by_name = {link.name: link for link in links}
    if "world" in link_by_name:
        world_joints = [joint for joint in joints if joint.parent == "world"]
        incoming = [joint for joint in joints if joint.child == "world"]
        if (
            len(links) > 1
            and not link_by_name["world"].visuals
            and len(world_joints) == 1
            and world_joints[0].joint_type == "fixed"
            and not incoming
            and world_joints[0].child in link_by_name
            and world_joints[0].child != "world"
        ):
            links = [link for link in links if link.name != "world"]
            joints = [joint for joint in joints if joint is not world_joints[0]]
    return UrdfRobotVisual(
        name=root.get("name", "robot"),
        source=resolved_source,
        links=links,
        joints=joints,
    )


def _rpy_matrix(rpy: Sequence[float]) -> np.ndarray:
    roll, pitch, yaw = [float(value) for value in rpy]
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def _visual_origin_matrix(visual: UrdfVisual) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = _rpy_matrix(visual.origin_rpy_rad)
    matrix[:3, 3] = visual.origin_xyz_mm
    return matrix


def _resolve_mesh_path(
    filename: str, urdf_source: str, *, allow_collision_fallback: bool = True
) -> Optional[str]:
    """Resolves a URDF ``<mesh filename>`` to a readable local file.

    Handles absolute paths, paths relative to the URDF directory, and
    ``package://<pkg>/...`` URLs.  A ROS package usually keeps its URDF under
    ``<pkg>/urdf`` and its meshes under ``<pkg>/meshes``, so both the URDF
    directory and its parent are searched for the package-relative suffix.

    When the referenced file is a Collada ``.DAE`` (which Open3D cannot read),
    the matching collision ``.STL`` shipped by common robot descriptions
    (``.../visual/linkN.DAE`` -> ``.../collision/linkN.STL``) is used
    instead when present.  The authoritative conversion belongs in the
    resource files (see ``scripts/normalize_aubo_urdf.py``); this fallback is
    only for URDFs dropped in from elsewhere.
    """
    if not filename:
        return None
    raw = filename.replace("\\", "/")
    candidates: List[Tuple[str, bool]] = []  # (path, came_from_dae)
    if raw.startswith("package://"):
        suffix = raw[len("package://") :]
        suffix = suffix.split("/", 1)[-1] if "/" in suffix else suffix
        bases: List[str] = []
        if urdf_source != "<inline>":
            directory = os.path.dirname(urdf_source)
            bases = [directory, os.path.join(directory, os.pardir)]
        for base in bases:
            candidates.append((os.path.normpath(os.path.join(base, suffix)), suffix.lower().endswith(".dae")))
        # Inline XML has no directory to search; fall back to CWD-relative.
        if urdf_source == "<inline>":
            candidates.append((suffix, suffix.lower().endswith(".dae")))
    else:
        is_dae = raw.lower().endswith(".dae")
        if os.path.isabs(raw):
            candidates.append((raw, is_dae))
        else:
            if urdf_source != "<inline>":
                candidates.append((os.path.join(os.path.dirname(urdf_source), raw), is_dae))
            candidates.append((raw, is_dae))
    for candidate, came_from_dae in candidates:
        if came_from_dae or candidate.lower().endswith(".dae"):
            # Open3D cannot read DAE.  The vendored AUBO resources ship a
            # converted coloured PLY beside each DAE; external URDFs fall back
            # to the sibling collision STL when no conversion exists.
            converted = os.path.splitext(candidate)[0] + ".ply"
            if os.path.isfile(converted):
                return os.path.normpath(converted)
            replaced = candidate.replace("/visual/", "/collision/").replace("\\visual\\", "\\collision\\")
            replaced = os.path.splitext(replaced)[0] + ".STL"
            if replaced != candidate and os.path.isfile(replaced):
                return os.path.normpath(replaced)
            if came_from_dae or candidate.lower().endswith(".dae"):
                continue
        if os.path.isfile(candidate):
            return os.path.normpath(candidate)
    if allow_collision_fallback and raw.lower().endswith(".dae"):
        return None
    return None


def default_tip_link(robot: UrdfRobotVisual) -> str:
    """Last link carrying visual geometry, else the last declared link.

    ROS robot descriptions often append a massless ``world`` link after the
    real flange (removed during parsing) or keep a trailing fixed tool frame;
    ``links[-1]`` is not a reliable TCP.  The last *visual* link is the
    physical tool flange in both the demo arm (``tool0``) and vendor URDFs
    such as AUBO (``wrist3_Link``).
    """
    for link in reversed(robot.links):
        if link.visuals:
            return link.name
    return robot.links[-1].name if robot.links else ""


_PALETTE: Tuple[Tuple[float, float, float], ...] = (
    (0.22, 0.55, 0.92),
    (0.31, 0.72, 0.68),
    (0.92, 0.66, 0.24),
    (0.72, 0.45, 0.86),
    (0.40, 0.78, 0.42),
    (0.88, 0.42, 0.46),
    (0.55, 0.62, 0.72),
)


def _centred_box(o3d: Any, size: Sequence[float]) -> Any:
    """URDF ``<box>`` semantics: centred on the visual origin.

    Open3D's ``create_box`` is **corner**-anchored (``create_box(2, 2, 2)`` spans
    ``[0, 2]`` on every axis) while ``create_cylinder`` / ``create_sphere`` are
    centred.  Applying a URDF visual origin straight to a ``create_box`` result
    therefore shifts the part by half its size -- for the demo arm's 240 mm side
    panels that is a 120 mm displacement, which turns structural panels into
    floating slabs and tears the gripper apart.  Same convention fix as
    ``scene_props._box``; keep the two in sync.
    """
    width, height, depth = (max(0.1, float(value)) for value in size)
    mesh = o3d.geometry.TriangleMesh.create_box(width, height, depth)
    mesh.translate(np.array([-width, -height, -depth], dtype=float) / 2.0)
    return mesh


def build_link_meshes(
    o3d: Any,
    robot: UrdfRobotVisual,
    link_frames: Sequence[Sequence[Sequence[float]]],
) -> List[Tuple[str, Any, List[float]]]:
    """Builds one coloured triangle mesh per URDF visual primitive.

    Each link frame is a 4x4 world transform from the existing kinematic
    chain.  URDF visual origins are applied *inside* that frame, which keeps
    the rendering consistent with the planner's FK and avoids a second,
    divergent kinematics implementation.
    """
    meshes: List[Tuple[str, Any, List[float]]] = []
    for index, link in enumerate(robot.links):
        if index >= len(link_frames) or not link.visuals:
            continue
        frame = np.asarray(link_frames[index], dtype=float)
        if frame.shape != (4, 4):
            continue
        palette_colour = list(_PALETTE[index % len(_PALETTE)])
        for part, visual in enumerate(link.visuals):
            colour = list(visual.color_rgb) if visual.color_rgb else list(palette_colour)
            geometry: Any = None
            if visual.kind == "box":
                geometry = _centred_box(o3d, visual.params["size_mm"])
            elif visual.kind == "cylinder":
                radius = max(0.1, float(visual.params["radius_mm"]))
                height = max(0.1, float(visual.params["height_mm"]))
                geometry = o3d.geometry.TriangleMesh.create_cylinder(radius, height, 32, 2)
            elif visual.kind == "sphere":
                geometry = o3d.geometry.TriangleMesh.create_sphere(
                    max(0.1, float(visual.params["radius_mm"])), 24
                )
            elif visual.kind == "mesh":
                path = _resolve_mesh_path(visual.params["filename"], robot.source)
                if path is None:
                    continue
                geometry = _cached_mesh(o3d, path, visual.params["scale"])
            if geometry is None or len(geometry.vertices) == 0:
                continue
            # Converted vendor visual meshes (AUBO PLY) carry their real
            # normals and per-vertex material colours; keep them instead of
            # flattening the whole link to the palette colour.  Primitive /
            # STL visuals have no vertex colours and still get painted.
            has_colours = False
            try:
                colours = getattr(geometry, "vertex_colors", None)
                has_colours = (
                    colours is not None
                    and len(colours) == len(geometry.vertices)
                    and len(geometry.vertices) > 0
                )
            except Exception:  # pragma: no cover - fake mesh in tests
                has_colours = False
            has_normals = False
            try:
                checker = getattr(geometry, "has_vertex_normals", None)
                if callable(checker):
                    has_normals = bool(checker())
            except Exception:  # pragma: no cover - fake mesh in tests
                has_normals = False
            if not has_normals:
                geometry.compute_vertex_normals()
            if has_colours:
                try:
                    mean = np.asarray(geometry.vertex_colors, dtype=float).mean(axis=0)
                    colour = [float(value) for value in mean[:3]]
                except Exception:  # pragma: no cover - fake mesh in tests
                    pass
            else:
                geometry.paint_uniform_color(colour)
            geometry.transform(frame @ _visual_origin_matrix(visual))
            meshes.append((f"urdf:{link.name}:{part}", geometry, colour))
    return meshes


def build_link_highlight_meshes(
    o3d: Any,
    robot: UrdfRobotVisual,
    link_frames: Sequence[Sequence[Sequence[float]]],
    link_indices: Sequence[int],
    *,
    grow_mm: float = 2.0,
    color_rgb: Sequence[float] = _COLLISION_HIGHLIGHT_RGB,
) -> List[Tuple[str, Any, int]]:
    """Builds red highlight shells for the given link indices.

    The shell is the link's *own* visual geometry inflated by ``grow_mm`` along
    its vertex normals and painted collision red.  Drawing it over the arm
    makes the colliding links read as red from any camera angle, including the
    near-black housings a material tint cannot brighten.  It is an overlay,
    not a replacement: removing the named geometry restores the original
    appearance exactly, which is what clears the warning when the collision
    resolves.

    Returns ``(mesh_name, geometry, link_index)`` in the same ``urdf:*`` naming
    scheme as :func:`build_link_meshes` so callers can bind each shell to its
    link frame.
    """
    wanted = {int(index) for index in link_indices}
    if not wanted:
        return []
    owners = {
        f"urdf:{link.name}:{part}": index
        for index, link in enumerate(robot.links)
        for part in range(len(link.visuals))
    }
    growth = float(grow_mm)
    if not math.isfinite(growth) or growth <= 0.0:
        growth = 0.0
    colour = [float(max(0.0, min(1.0, value))) for value in color_rgb]
    highlight: List[Tuple[str, Any, int]] = []
    for name, geometry, _colour in build_link_meshes(o3d, robot, link_frames):
        owner = owners.get(name)
        if owner is None or owner not in wanted:
            continue
        try:
            vertices = np.asarray(geometry.vertices, dtype=float)
            normals = np.asarray(geometry.vertex_normals, dtype=float)
            if normals.shape != vertices.shape:
                geometry.compute_vertex_normals()
                normals = np.asarray(geometry.vertex_normals, dtype=float)
            if normals.shape == vertices.shape and growth > 0.0:
                geometry.vertices = o3d.utility.Vector3dVector(
                    vertices + normals * growth
                )
                # Normals stay outward; the offset is small and uniform, so
                # lighting on the shell matches the surface underneath.
                geometry.vertex_normals = o3d.utility.Vector3dVector(normals)
            geometry.paint_uniform_color(colour)
        except Exception:  # pragma: no cover - defensive against exotic meshes
            continue
        highlight.append((name, geometry, owner))
    return highlight


#: Joint-indexed demo limits (radians), matching the tighter planning envelope
#: in ``configs/robot.json``. Without these the teach sliders allowed the arm
#: to fold straight through itself while the planner never proposed such a pose.
#:
#: J2 is the one axis whose *reachable* range is wider than its *mechanical*
#: one.  The shoulder really swings the 300 mm upper arm now, so below about
#: -55 deg the boom's surface overlaps the pedestal (15 mm at -60 deg, coaxial
#: with the column at -90 deg).  The envelope stays at the planning value
#: because ``tests/test_t11_gui_audit_fixes.py`` pins the teach model to the
#: planner's limits, and the planner's own ``joint_limits_rad`` is a placeholder
#: (``TODO_CONFIRM``) whose tightening already moves a pinned detour
#: (``test_t04_2b_detour_numbers_are_pinned``).  Fill in the real machine's
#: envelope before kiosk use; until then J2 < -55 deg shows the boom inside the
#: base, which is a limits problem, not a kinematic one.
_DEMO_JOINT_LIMITS = {
    # Mirrors configs/robot.json::simulation_assumptions.joint_limits_rad.
    # These are still the placeholder envelope, not a measurement: the measured
    # feasible ranges are about J2 -50..+150 deg, J3 -150..+40 deg and J4
    # +-125 deg (see docs/decisions/OPEN-DECISIONS.md, "第十一轮").  Narrowing
    # them moves ``RobotKinematics.home()`` -- the midpoint of this table -- and
    # with it every default pose, so it is a re-calibration of the planner
    # baseline, not a lone edit.
    1: (-3.14159, 3.14159),
    2: (-2.5, 2.5),
    3: (-2.5, 2.5),
    4: (-3.14159, 3.14159),
    5: (-2.0, 2.0),
    6: (-6.28318, 6.28318),
}


def demo_urdf_text() -> str:
    """Returns a self-contained 6-axis URDF for the reference cell.

    The link/joint topology mirrors ``configs/robot.json`` (7 links, 6 joints)
    so the same arm can be rendered from either the planner chain or the
    interactive teaching model.  Each link's visual primitives are built
    *between its own joint origin and its child joint origin*, in the link's
    local frame, so the arm stays physically connected at any joint angle.

    Reference chain at ``q = 0`` (millimetres, link-local vectors)::

        base ─+Z400→ shoulder ─+X300→ elbow ─+Y100→ wrist
             ─+Z250→ roll ─(coincident)→ wrist ─+Z220→ flange

    The wrist is a **spherical wrist**: joints 4/5/6 must be three mutually
    perpendicular axes meeting at the wrist centre, or the arm is not a 6-DOF
    manipulator.  The tube's axis is the tool roll (joint 6), so joints 4 and
    5 have to be the two directions perpendicular to that tube -- world ``+Z``
    and ``+X`` at ``q = 0``.

    Joint roles at ``q = 0`` (world axes and pivots, measured from the parsed
    model)::

        J1  +Z  at (0,0,400)      base yaw, turns the whole arm about the column
        J2  -Y  at (0,0,400)      shoulder pitch, swings the 300 mm upper arm
        J3  +X  at (300,0,500)    elbow pitch, folds the forearm in the YZ plane
        J4  +Z  at (300,-250,500) wrist yaw (perpendicular to the wrist tube)
        J5  +X  at (300,-250,500) wrist pitch, perpendicular to J4 and J6
        J6  -Y  at (300,-470,500) tool roll, spins the flange about the tube

    **J2 pivots on the column, not at the end of the upper arm.**  The upper
    arm used to be a member of ``link_1`` -- i.e. of J1's child -- so J2 sat at
    its far end and only the 100 mm elbow bridge hung below the axis.  The
    shoulder then had a 100 mm lever on the flange: 30 degrees moved the tool
    by 50 mm while it *spun* the forearm about its own axis, which reads in the
    pendant as "J2 turns the arm the wrong way" (the operator's report).  The
    reference chain in ``configs/robot.json`` has always had this joint at the
    column top (316 mm lever at ``q = 0``); the URDF simply put the boom on the
    wrong side of it.  Moving the boom into ``link_2`` -- J2's child, where a
    shoulder's upper arm belongs -- gives the same 316 mm lever as the planner,
    leaves the ``q = 0`` geometry untouched, and leaves J3..J6 alone.

    Each axis is set through ``JOINT_AXES`` (a single ``<axis>`` attribute per
    joint) and each pivot through the joint origin.  The ``q = 0`` geometry is
    a published invariant of this model -- ``tests/test_t07_urdf_visual.py``
    checks the members and the flange at ``(300, -470, 500) mm`` -- because the
    frozen planner chain and the teaching model must show the same arm.

    The previous model gave joints 1/2/3 distinct directions but left the
    wrist wrong: joint 3 rolled *about* the forearm (its axis was collinear
    with the member, so the slider moved the TCP by 0 mm) and joint 5 had been
    nudged onto ``+Y``, which the joint frame maps to world ``-X`` -- exactly
    joint 4's axis with the opposite sign.  Two of the six axes therefore did
    nothing the operator could see and the 6x6 Jacobian had rank 4.  The
    axis table below is full rank at zero, mid-range and typical poses
    (``tests/test_t09_robot_kinematics.py`` pins the singular values).

    The geometry is illustrative simulation content, not a manufacturer
    model; the Studio labels it as such.
    """
    dark = "0.16 0.19 0.23 1"
    light = "0.82 0.85 0.88 1"
    orange = "0.95 0.42 0.10 1"
    steel = "0.55 0.60 0.66 1"
    half_pi = 1.5707963267948966
    #: Joint index (1-based, ``joint_<i>``) -> axis in the *joint* frame (the
    #: frame the joint origin's rpy produces).  Only the joints whose default
    #: local ``+Z`` would land on the wrong world direction are listed.
    joint_axes: Dict[int, Tuple[float, float, float]] = {
        3: (0.0, -1.0, 0.0),   # local -Y -> world +X: elbow pitch
        4: (1.0, 0.0, 0.0),    # local +X -> world +Z: wrist yaw
        5: (0.0, -1.0, 0.0),   # local -Y -> world +X: wrist pitch
    }

    # (link name, incoming joint xyz in metres, incoming joint rpy in rad).
    links: Tuple[Tuple[str, Optional[Tuple[float, float, float]], Optional[Tuple[float, float, float]]], ...] = (
        ("base_link", None, None),
        # Joint 1 is the base yaw about the world vertical.  It used to be
        # rotated onto -Y by this origin's rpy, which made joints 1/2/3 all
        # parallel: the wrist centre could then only move in one plane and the
        # arm was a 5-DOF machine (no tool tilt was reachable).  Dropping the
        # rpy here and moving it onto joint 2's origin keeps the q = 0 pose of
        # every link identical -- link_1's members are all coaxial with X, so
        # the rotation is invisible on them -- while giving the chain the
        # missing third translation axis.
        ("link_1", (0.0, 0.0, 0.4), (0.0, 0.0, 0.0)),
        # Joint 2's origin is the column top as well: the shoulder rotates the
        # upper arm, so the 300 mm boom has to be link_2's member.  The origin
        # used to be (0.3, 0, 0) in link_1 -- the far end of the boom -- which
        # left the joint pivoting 300 mm outboard of the column and the whole
        # child side (bridge + forearm) lying along the axis it was turning.
        ("link_2", (0.0, 0.0, 0.0), (half_pi, 0.0, 0.0)),
        # The elbow therefore sits at (0.3, 0.1, 0) in link_2's frame, i.e. still
        # at (300, 0, 500) mm in the world: the boom (local +X) plus the bridge
        # (local +Y, world +Z) are both members of link_2 now.
        ("link_3", (0.3, 0.1, 0.0), (0.0, 0.0, half_pi)),
        ("link_4", (0.0, 0.0, 0.25), (half_pi, 0.0, 0.0)),
        ("link_5", (0.0, 0.0, 0.0), (-half_pi, 0.0, 0.0)),
        ("tool0", (0.0, 0.0, 0.22), (0.0, 0.0, 0.0)),
    )

    # Visual spec: (geometry XML, origin xyz in metres, rpy, rgba).
    # Cylinders default to local +Z; rpy rotates them onto each link's member.
    # The first cylinder of every long link spans the full parent→child gap.
    visuals: Dict[str, List[Tuple[str, Tuple[float, float, float], Tuple[float, float, float], str]]] = {
        "base_link": [
            # Core pedestal (kept as the first primitive for contract tests).
            ('<cylinder radius="0.090" length="0.150"/>', (0, 0, 0.075), (0, 0, 0), dark),
            ('<cylinder radius="0.160" length="0.040"/>', (0, 0, 0.020), (0, 0, 0), dark),
            ('<cylinder radius="0.125" length="0.025"/>', (0, 0, 0.052), (0, 0, 0), orange),
            # Fixed column reaching the first axis at z = 0.400 m.
            ('<cylinder radius="0.082" length="0.305"/>', (0, 0, 0.2475), (0, 0, 0), orange),
            ('<cylinder radius="0.092" length="0.035"/>', (0, 0, 0.3825), (0, 0, 0), steel),
            ('<sphere radius="0.105"/>', (0, 0, 0.400), (0, 0, 0), dark),
        ],
        "link_1": [
            # Shoulder yoke only.  link_1 is J1's child: it turns with the base
            # yaw and must *not* carry the upper arm, or J2 has nothing but the
            # elbow bridge below its axis (see the pivot note in the docstring).
            # No side panels: a thin flat plate bolted 70 mm off a round member
            # protrudes ~12 mm past the member radius, and from the workcell
            # camera it silhouettes *in front of* the arm and reads as a loose
            # slab ("joints not connected") even when it is mathematically
            # embedded. Round members between machined housings read correctly
            # from every angle, so the decoration was dropped rather than tuned.
            ('<cylinder radius="0.108" length="0.080"/>', (0, 0, 0), (0, half_pi, 0), dark),
        ],
        "link_2": [
            # Upper arm (boom, local +X, 0 → 0.300 m) plus the elbow bridge
            # (local +Y, world +Z, 0.300 → 0.400 m): one rigid body that J2
            # swings about the column.  link_2's frame is the shoulder, so both
            # members start at x = 0 or at the boom's far end -- at q = 0 the
            # metal lands exactly where it did before the split.
            ('<cylinder radius="0.075" length="0.300"/>', (0.150, 0, 0), (0, half_pi, 0), orange),
            ('<cylinder radius="0.082" length="0.020"/>', (0.040, 0, 0), (0, half_pi, 0), steel),
            ('<sphere radius="0.088"/>', (0.300, 0, 0), (0, 0, 0), dark),
            ('<cylinder radius="0.064" length="0.100"/>', (0.300, 0.050, 0), (-half_pi, 0, 0), orange),
            ('<cylinder radius="0.092" length="0.060"/>', (0.300, 0, 0), (-half_pi, 0, 0), dark),
            ('<cylinder radius="0.070" length="0.016"/>', (0.300, 0.020, 0), (-half_pi, 0, 0), steel),
            ('<sphere radius="0.080"/>', (0.300, 0.100, 0), (0, 0, 0), dark),
        ],
        "link_3": [
            # Forearm: local +Z, 0 → 0.250 m.
            ('<cylinder radius="0.055" length="0.250"/>', (0, 0, 0.125), (0, 0, 0), orange),
            ('<cylinder radius="0.066" length="0.130"/>', (0, 0, 0.085), (0, 0, 0), light),
            ('<cylinder radius="0.060" length="0.020"/>', (0, 0, 0.225), (0, 0, 0), steel),
            ('<sphere radius="0.076"/>', (0, 0, 0.250), (0, 0, 0), dark),
        ],
        "link_4": [
            # Coincident roll axis: housing only, no translational member.
            ('<cylinder radius="0.062" length="0.090"/>', (0, 0, 0), (0, 0, 0), orange),
            ('<cylinder radius="0.070" length="0.018"/>', (0, 0, 0.045), (0, 0, 0), steel),
            ('<cylinder radius="0.070" length="0.018"/>', (0, 0, -0.045), (0, 0, 0), dark),
            ('<sphere radius="0.052"/>', (0, 0, 0), (0, 0, 0), dark),
        ],
        "link_5": [
            # Wrist: local +Z, 0 → 0.220 m.
            ('<cylinder radius="0.045" length="0.220"/>', (0, 0, 0.110), (0, 0, 0), orange),
            ('<cylinder radius="0.054" length="0.095"/>', (0, 0, 0.060), (0, 0, 0), dark),
            ('<cylinder radius="0.052" length="0.018"/>', (0, 0, 0.190), (0, 0, 0), steel),
            ('<cylinder radius="0.065" length="0.022"/>', (0, 0, 0.220), (0, 0, 0), steel),
        ],
        "tool0": [
            # Tool flange + parallel gripper.
            ('<cylinder radius="0.060" length="0.024"/>', (0, 0, 0.012), (0, 0, 0), orange),
            ('<box size="0.110 0.085 0.045"/>', (0, 0, 0.046), (0, 0, 0), dark),
            ('<box size="0.022 0.034 0.095"/>', (0.044, 0, 0.112), (0, 0, 0), steel),
            ('<box size="0.022 0.034 0.095"/>', (-0.044, 0, 0.112), (0, 0, 0), steel),
            ('<box size="0.070 0.012 0.018"/>', (0, 0, 0.150), (0, 0, 0), light),
        ],
    }
    lines = ['<?xml version="1.0"?>', '<robot name="inspectstudio_demo_arm">']
    for link_name, _joint_xyz, _joint_rpy in links:
        lines.append(f'  <link name="{link_name}">')
        for geometry, origin, rpy, colour in visuals[link_name]:
            xyz = " ".join(f"{value:.6f}" for value in origin)
            angles = " ".join(f"{value:.6f}" for value in rpy)
            lines.append("    <visual>")
            lines.append(f'      <origin xyz="{xyz}" rpy="{angles}"/>')
            lines.append("      <geometry>")
            lines.append(f"        {geometry}")
            lines.append("      </geometry>")
            lines.append(f'      <material name="studio_material"><color rgba="{colour}"/></material>')
            lines.append("    </visual>")
        lines.append("  </link>")
    for index in range(1, len(links)):
        parent = links[index - 1][0]
        child, child_xyz, child_rpy = links[index]
        assert child_xyz is not None and child_rpy is not None
        xyz = " ".join(f"{value:.6f}" for value in child_xyz)
        angles = " ".join(f"{value:.6f}" for value in child_rpy)
        lines.append(f'  <joint name="joint_{index}" type="revolute">')
        lines.append(f'    <parent link="{parent}"/>')
        lines.append(f'    <child link="{child}"/>')
        lines.append(f'    <origin xyz="{xyz}" rpy="{angles}"/>')
        axis = joint_axes.get(index, (0.0, 0.0, 1.0))
        lines.append('    <axis xyz="{}"/>'.format(
            " ".join(f"{value:g}" for value in axis)
        ))
        # Mirrors configs/robot.json::simulation_assumptions.joint_limits_rad;
        # test_demo_urdf_text_is_stable pins the generated text to that file.
        low, high = _DEMO_JOINT_LIMITS.get(index, (-3.14159, 3.14159))
        lines.append(
            f'    <limit lower="{low}" upper="{high}" effort="100" velocity="2"/>'
        )
        lines.append("  </joint>")
    lines.append("</robot>")
    return "\n".join(lines) + "\n"
