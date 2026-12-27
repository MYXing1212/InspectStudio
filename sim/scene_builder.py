# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python-side scene construction (geometry I/O only, no planning logic).

Sources:
  * Robot: URDF via ``urdf_parser_py`` (BSD-3, rule 3 preferred input). A
    JSON parameterised description remains a documented fallback.
  * Workpiece STEP/IGES: exact B-rep via OCP (OCCT binding) + chordal
    triangulation with a configurable tolerance (default 0.02 mm).
  * STL/PLY/OBJ and point clouds: Open3D 0.20.0 (MIT).

The returned dictionaries mirror the frozen C++ ``Scene`` layout so T04's
pybind11 layer can consume them without re-deriving geometry. Open3D is never
imported by the C++ kernel (architecture §9.8).
"""

from __future__ import annotations

import math
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

__all__ = [
    "DEFAULT_BREP_TOLERANCE_MM",
    "SceneBuildError",
    "MeshData",
    "SceneBuilder",
]

DEFAULT_BREP_TOLERANCE_MM = 0.02
_TRISTEP_FORMATS = {"STEP", "STP", "IGES", "IGS"}
_MESH_FORMATS = {"STL", "PLY", "OBJ"}

#: Vendor extension fields in AUBO's public URDF exports.  ``urdf_parser_py``
#: implements the ROS URDF schema only, so it prints one "Unknown ..." line
#: for every such field (15 lines for aubo_i10: 6x start_stop, 6x property,
#: dh_type, safety_para, friction_coeff).  The planner never reads these
#: fields; leaving the noise on stderr made a normal launch look like a list
#: of errors.  Only this known set is silenced -- any other parser warning
#: still reaches the original handler.
_URDF_VENDOR_WARNING_PREFIXES = (
    'Unknown attribute "start_stop" in ',
    'Unknown tag "property" in ',
    'Unknown tag "dh_type" in ',
    'Unknown tag "safety_para" in ',
    'Unknown tag "friction_coeff" in ',
)


@contextmanager
def _quiet_urdf_vendor_extensions() -> Iterator[None]:
    """Suppress only the documented AUBO vendor-extension parser warnings."""
    try:
        from urdf_parser_py.xml_reflection import core as _urdf_core
    except Exception:  # pragma: no cover - urdf_parser_py is a declared dep
        yield
        return
    original = getattr(_urdf_core, "on_error", None)
    if original is None:  # pragma: no cover - unexpected parser version
        yield
        return

    def _filtered(message: str) -> None:
        text = str(message)
        if any(text.startswith(prefix) for prefix in _URDF_VENDOR_WARNING_PREFIXES):
            return
        original(message)

    _urdf_core.on_error = _filtered
    try:
        yield
    finally:
        _urdf_core.on_error = original


class SceneBuildError(RuntimeError):
    """Raised for unreadable geometry, missing optional backends or bad input."""


@contextmanager
def _native_stdout_to_stderr() -> Iterator[None]:
    """Keeps C++ library banners off stdout while a native reader runs.

    OCCT's IGES/STEP readers print progress lines such as
    ``Total number of loaded entities 340.`` straight to file descriptor 1.
    The CLI promises stdout is exactly one JSON document, so during the native
    read fd 1 is pointed at stderr and restored afterwards.  Redirecting at the
    descriptor level (rather than rebinding ``sys.stdout``) is required because
    the write happens in C++.
    """
    try:
        sys.stdout.flush()
        saved = os.dup(1)
    except (OSError, ValueError):  # pragma: no cover - exotic platform
        yield
        return
    devnull = None
    try:
        try:
            os.dup2(2, 1)
        except OSError:  # pragma: no cover - no stderr handle
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, 1)
        yield
    finally:
        try:
            if devnull is not None:
                os.close(devnull)
            os.dup2(saved, 1)
        finally:
            os.close(saved)


def _import_ocp() -> Any:
    """Import OCP lazily so STL-only workflows do not require the OCCT wheel."""
    try:
        import OCP  # noqa: F401  (presence check)
    except ImportError as exc:  # pragma: no cover - depends on install state
        raise SceneBuildError(
            "OCP/OCCT binding is not installed; STEP/IGES import unavailable. "
            "Install 'cadquery-ocp-novtk' (see README third-party notices)."
        ) from exc
    return OCP


@dataclass
class MeshData:
    """Triangle mesh with world/base-frame coordinates in millimetres."""

    id: str
    vertices: List[List[float]] = field(default_factory=list)
    triangles: List[List[int]] = field(default_factory=list)
    normals: List[List[float]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "vertices": self.vertices,
            "triangles": self.triangles,
            "normals": self.normals,
        }


class SceneBuilder:
    """Assembles a serialisable Scene description from configuration + assets."""

    def __init__(self, brep_tolerance_mm: float = DEFAULT_BREP_TOLERANCE_MM) -> None:
        if not isinstance(brep_tolerance_mm, (int, float)) or not math.isfinite(
            float(brep_tolerance_mm)
        ):
            raise SceneBuildError("brep_tolerance_mm must be a finite number")
        if not 0.0 < float(brep_tolerance_mm) <= 1.0:
            raise SceneBuildError("brep_tolerance_mm must be in (0, 1] mm")
        self.brep_tolerance_mm = float(brep_tolerance_mm)

    # ------------------------------------------------------------------
    # URDF (preferred robot input, rule 3)
    # ------------------------------------------------------------------
    def load_urdf(self, source: str) -> Dict[str, Any]:
        """Parse a URDF file path or inline XML string into a plain dict.

        Returns link/joint names, joint axes, limits and the parent/child tree.
        The JSON parameterised config stays available as a fallback; this
        method never performs kinematics itself (T03 owns FK/IK).
        """
        try:
            from urdf_parser_py.urdf import URDF
        except ImportError as exc:  # pragma: no cover - install dependent
            raise SceneBuildError(
                "urdf_parser_py is not installed; URDF import unavailable"
            ) from exc
        try:
            with _quiet_urdf_vendor_extensions():
                if os.path.isfile(source):
                    robot = URDF.from_xml_file(source)
                else:
                    robot = URDF.from_xml_string(source)
        except Exception as exc:  # urdf_parser_py raises several exception types
            raise SceneBuildError(f"URDF parse failed: {exc}") from exc

        def vector3(value: Any, default: Sequence[float]) -> List[float]:
            """urdf_parser_py exposes xyz/rpy either as attributes or raw lists."""
            if value is None:
                return [float(v) for v in default]
            if hasattr(value, "xyz"):
                return [float(v) for v in value.xyz]
            if isinstance(value, dict):
                return [float(value.get(key, 0.0)) for key in ("x", "y", "z")]
            return [float(v) for v in value]

        joints: List[Dict[str, Any]] = []
        for joint in robot.joints:
            axis = vector3(joint.axis, [0.0, 0.0, 1.0])
            origin_xyz_raw = (
                vector3(
                    joint.origin.xyz if hasattr(joint.origin, "xyz") else None,
                    [0.0, 0.0, 0.0],
                )
                if joint.origin is not None
                else [0.0, 0.0, 0.0]
            )
            # URDF `<origin xyz>` is in metres (ROS convention); the kernel
            # chain and the visual model both work in millimetres.  Returning
            # the raw value here scaled every robot down by 1000x, so a chain
            # built from load_urdf() put all joints at the base origin.
            origin_xyz = [float(v) * 1000.0 for v in origin_xyz_raw]
            origin_rpy = (
                [float(v) for v in joint.origin.rpy]
                if hasattr(joint.origin, "rpy") else [0.0, 0.0, 0.0]
            ) if joint.origin is not None else [0.0, 0.0, 0.0]
            lower = joint.limit.lower if joint.limit is not None else None
            upper = joint.limit.upper if joint.limit is not None else None

            def link_name(value: Any) -> str:
                return str(value.link) if hasattr(value, "link") else str(value)

            joints.append(
                {
                    "name": joint.name,
                    "type": joint.type,
                    "parent": link_name(joint.parent),
                    "child": link_name(joint.child),
                    "axis": [float(v) for v in axis],
                    "origin_xyz_mm": [float(v) for v in origin_xyz],
                    "origin_rpy_rad": [float(v) for v in origin_rpy],
                    "limit_lower_rad": None if lower is None else float(lower),
                    "limit_upper_rad": None if upper is None else float(upper),
                }
            )
        return {
            "name": robot.name,
            "links": [link.name for link in robot.links],
            "joints": joints,
            "source": source,
        }

    # ------------------------------------------------------------------
    # Mesh / point-cloud I/O
    # ------------------------------------------------------------------
    def load_mesh(self, path: str) -> MeshData:
        """Read STL/PLY/OBJ via Open3D or STEP/IGES via OCP B-rep triangulation."""
        if not os.path.isfile(path):
            raise SceneBuildError(f"mesh file not found: {path}")
        extension = os.path.splitext(path)[1].lstrip(".").upper()
        mesh_id = os.path.splitext(os.path.basename(path))[0]
        if extension in _TRISTEP_FORMATS:
            return self.triangulate_brep(path, mesh_id=mesh_id)
        if extension not in _MESH_FORMATS:
            raise SceneBuildError(f"unsupported mesh format '.{extension}': {path}")

        try:
            import open3d as o3d
        except ImportError as exc:  # pragma: no cover - install dependent
            raise SceneBuildError("open3d is not installed") from exc
        try:
            mesh = o3d.io.read_triangle_mesh(path)
        except Exception as exc:
            raise SceneBuildError(f"Open3D failed to read {path}: {exc}") from exc
        if mesh is None or len(mesh.vertices) == 0:
            raise SceneBuildError(f"mesh has no vertices: {path}")

        vertices = [
            [float(point[0]), float(point[1]), float(point[2])]
            for point in mesh.vertices
        ]
        triangles = [
            [int(index) for index in face] for face in mesh.triangles
        ]
        normals: List[List[float]] = []
        if mesh.has_vertex_normals():
            normals = [
                [float(n[0]), float(n[1]), float(n[2])] for n in mesh.vertex_normals
            ]
        return MeshData(mesh_id, vertices, triangles, normals)

    def load_point_cloud(self, path: str) -> Dict[str, Any]:
        """Read PCD/PLY/XYZ via Open3D; returns positions and optional normals."""
        if not os.path.isfile(path):
            raise SceneBuildError(f"point cloud file not found: {path}")
        try:
            import open3d as o3d
        except ImportError as exc:  # pragma: no cover - install dependent
            raise SceneBuildError("open3d is not installed") from exc
        try:
            cloud = o3d.io.read_point_cloud(path)
        except Exception as exc:
            raise SceneBuildError(f"Open3D failed to read {path}: {exc}") from exc
        if cloud is None or len(cloud.points) == 0:
            raise SceneBuildError(f"point cloud has no points: {path}")
        result: Dict[str, Any] = {
            "positions": [
                [float(p[0]), float(p[1]), float(p[2])] for p in cloud.points
            ]
        }
        if cloud.has_normals():
            result["normals"] = [
                [float(n[0]), float(n[1]), float(n[2])] for n in cloud.normals
            ]
        return result

    # ------------------------------------------------------------------
    # STEP / IGES exact B-rep -> triangulated mesh
    # ------------------------------------------------------------------
    def triangulate_brep(
        self,
        path: str,
        tolerance_mm: Optional[float] = None,
        mesh_id: str = "brep",
    ) -> MeshData:
        """Read a STEP/IGES B-rep and triangulate with a chordal tolerance.

        The tolerance defaults to 0.02 mm (about 1/4 of the 0.08 mm structured
        light point spacing) so mesh coarseness cannot masquerade as an
        uncovered region during coverage evaluation.
        """
        if not os.path.isfile(path):
            raise SceneBuildError(f"B-rep file not found: {path}")
        tolerance = self.brep_tolerance_mm if tolerance_mm is None else float(tolerance_mm)
        if not 0.0 < tolerance <= 1.0:
            raise SceneBuildError("B-rep triangulation tolerance must be in (0, 1] mm")

        _import_ocp()
        from OCP.BRep import BRep_Tool
        from OCP.BRepMesh import BRepMesh_IncrementalMesh
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopLoc import TopLoc_Location
        from OCP.TopoDS import TopoDS

        extension = os.path.splitext(path)[1].lstrip(".").upper()
        try:
            with _native_stdout_to_stderr():
                if extension in {"STEP", "STP"}:
                    from OCP.STEPControl import STEPControl_Reader

                    reader = STEPControl_Reader()
                    status = reader.ReadFile(path)
                    if status != IFSelect_RetDone:
                        raise SceneBuildError(f"STEP reader rejected {path}: {status}")
                    reader.TransferRoots()
                    shape = reader.OneShape()
                elif extension in {"IGES", "IGS"}:
                    from OCP.IGESControl import IGESControl_Reader

                    reader = IGESControl_Reader()
                    status = reader.ReadFile(path)
                    if status != IFSelect_RetDone:
                        raise SceneBuildError(f"IGES reader rejected {path}: {status}")
                    reader.TransferRoots()
                    shape = reader.OneShape()
                else:
                    raise SceneBuildError(f"unsupported B-rep format '.{extension}'")
        except SceneBuildError:
            raise
        except Exception as exc:
            raise SceneBuildError(f"B-rep read failed for {path}: {exc}") from exc

        try:
            BRepMesh_IncrementalMesh(shape, tolerance, False, 0.5)
        except Exception as exc:
            raise SceneBuildError(f"B-rep triangulation failed: {exc}") from exc

        vertices: List[List[float]] = []
        triangles: List[List[int]] = []
        vertex_map: Dict[Tuple[float, float, float], int] = {}

        def add_vertex(point: Any) -> int:
            coordinates = (float(point.X()), float(point.Y()), float(point.Z()))
            key = (
                round(coordinates[0], 9),
                round(coordinates[1], 9),
                round(coordinates[2], 9),
            )
            existing = vertex_map.get(key)
            if existing is not None:
                return existing
            index = len(vertices)
            vertex_map[key] = index
            vertices.append(list(coordinates))
            return index

        explorer = TopExp_Explorer(shape, TopAbs_FACE)
        while explorer.More():
            face = TopoDS.Face_s(explorer.Current())
            location = TopLoc_Location()
            triangulation = BRep_Tool.Triangulation_s(face, location)
            node_count = triangulation.NbNodes()
            if node_count > 0:
                transform = location.Transformation()
                indices: List[int] = []
                for node_index in range(1, node_count + 1):
                    point = triangulation.Node(node_index)
                    if location.IsIdentity():
                        indices.append(add_vertex(point))
                    else:
                        indices.append(add_vertex(point.Transformed(transform)))
                reversed_winding = face.Orientation() == TopAbs_REVERSED
                for triangle_index in range(1, triangulation.NbTriangles() + 1):
                    triangle = triangulation.Triangle(triangle_index)
                    a, b, c = (
                        indices[triangle.Value(1) - 1],
                        indices[triangle.Value(2) - 1],
                        indices[triangle.Value(3) - 1],
                    )
                    triangles.append([a, c, b] if reversed_winding else [a, b, c])
            explorer.Next()

        if not vertices or not triangles:
            raise SceneBuildError(f"B-rep produced no triangles: {path}")

        normals = self._vertex_normals(vertices, triangles)
        return MeshData(mesh_id, vertices, triangles, normals)

    @staticmethod
    def _vertex_normals(
        vertices: Sequence[Sequence[float]], triangles: Sequence[Sequence[int]]
    ) -> List[List[float]]:
        """Area-weighted vertex normals, accumulated in fixed triangle order."""
        accumulated = [[0.0, 0.0, 0.0] for _ in vertices]
        for a, b, c in triangles:
            ax, ay, az = vertices[a]
            bx, by, bz = vertices[b]
            cx, cy, cz = vertices[c]
            ux, uy, uz = bx - ax, by - ay, bz - az
            vx, vy, vz = cx - ax, cy - ay, cz - az
            nx, ny, nz = (
                uy * vz - uz * vy,
                uz * vx - ux * vz,
                ux * vy - uy * vx,
            )
            for index in (a, b, c):
                accumulated[index][0] += nx
                accumulated[index][1] += ny
                accumulated[index][2] += nz
        result: List[List[float]] = []
        for normal in accumulated:
            length = math.sqrt(sum(component * component for component in normal))
            if length <= 1e-12:
                result.append([0.0, 0.0, 1.0])
            else:
                result.append([component / length for component in normal])
        return result

    # ------------------------------------------------------------------
    # Scene assembly
    # ------------------------------------------------------------------
    def build_scene(
        self,
        config: Dict[str, Any],
        robot_config: Optional[Dict[str, Any]] = None,
        config_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Assemble a serialisable Scene dict from cell.json (+ robot.json).

        Placeholder calibration values are passed through unchanged; the C++
        ConfigLoader rejects them before planning. This builder never invent
        hardware-specific numbers.
        """
        if not isinstance(config, dict):
            raise SceneBuildError("config must be a dictionary")
        scene_cfg = config.get("scene", {})
        base_dir = config_dir or os.getcwd()

        def resolve(path_value: Optional[str]) -> Optional[str]:
            if not path_value:
                return None
            return path_value if os.path.isabs(path_value) else os.path.join(base_dir, path_value)

        workpiece_path = resolve(scene_cfg.get("workpiece_mesh_path"))
        workpiece = MeshData("workpiece").to_dict()
        if workpiece_path:
            workpiece = self.load_mesh(workpiece_path).to_dict()

        obstacles: List[Dict[str, Any]] = []
        for index, obstacle_path in enumerate(scene_cfg.get("obstacle_mesh_paths", [])):
            resolved = resolve(obstacle_path)
            if resolved:
                mesh = self.load_mesh(resolved)
                mesh.id = mesh.id or f"obstacle_{index:03d}"
                obstacles.append(mesh.to_dict())

        robot_cfg = robot_config or {}
        robot_block = robot_cfg.get("robot", {})
        urdf_reference = robot_cfg.get("urdf_reference", {})
        flange = robot_cfg.get("flange_to_sensor", {})
        robot_reference = {
            "model_name": robot_block.get("model_name", "TODO_CONFIRM"),
            "kinematics_source": robot_block.get("kinematics_source", "TODO_CONFIRM"),
            "urdf_path": urdf_reference.get("path"),
            "root_link": urdf_reference.get("root_link"),
            "tip_link": urdf_reference.get("tip_link"),
            "dof": int(robot_block.get("dof", 6)),
            "flange_to_sensor": flange,
            "external_axes": robot_cfg.get("external_axes", []),
        }
        urdf_path = resolve(urdf_reference.get("path"))
        if urdf_path and robot_reference["kinematics_source"] == "urdf":
            robot_reference["urdf"] = self.load_urdf(urdf_path)

        markers = self._marker_layout(config.get("ball_cage", {}))
        tracker = config.get("tracker", {})
        return {
            "schema_version": config.get("schema_version", "0.1"),
            "seed": config.get("seed", 42),
            "brep_triangulation_tolerance_mm": scene_cfg.get(
                "brep_triangulation_tolerance_mm", self.brep_tolerance_mm
            ),
            "robot": robot_reference,
            "obstacles": obstacles,
            "workpiece": workpiece,
            "axes": robot_reference["external_axes"],
            "ball_cage_markers": markers,
            "tracker_extrinsic": tracker.get("t_world_tracker", {}),
            "cameras": tracker.get("cameras", []),
        }

    @staticmethod
    def _marker_layout(ball_cage: Dict[str, Any]) -> Dict[str, Any]:
        """Deterministic Fibonacci-sphere marker layout (scene construction).

        Actual visibility/FIM evaluation belongs to T03; this is only the
        parameterised geometry of the ball cage.
        """
        params = ball_cage.get("layout_params", {}) or {}
        count = ball_cage.get("marker_count")
        radius = params.get("radius_mm")
        if not isinstance(count, int) or count <= 0:
            return {"positions": [], "ids": [], "diameter_mm": ball_cage.get("marker_diameter_mm")}
        if not isinstance(radius, (int, float)) or radius <= 0:
            return {"positions": [], "ids": [], "diameter_mm": ball_cage.get("marker_diameter_mm")}

        prefix = params.get("id_prefix") or "marker"
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        positions: List[List[float]] = []
        ids: List[str] = []
        for index in range(count):
            y = 1.0 - (2.0 * index) / max(1, count - 1) if count > 1 else 0.0
            ring_radius = math.sqrt(max(0.0, 1.0 - y * y))
            theta = golden_angle * index
            positions.append(
                [
                    radius * ring_radius * math.cos(theta),
                    radius * y,
                    radius * ring_radius * math.sin(theta),
                ]
            )
            ids.append(f"{prefix}:{index:04d}")
        return {
            "positions": positions,
            "ids": ids,
            "diameter_mm": ball_cage.get("marker_diameter_mm"),
        }

    # Contract aliases (class diagram uses camelCase; PEP 8 uses snake_case).
    loadMesh = load_mesh  # type: ignore[assignment]
    loadPointCloud = load_point_cloud  # type: ignore[assignment]
    buildScene = build_scene  # type: ignore[assignment]

    # Convenience alias used by the pybind11-facing description in §3.2 of the
    # architecture document.
    build_scene_from_config = build_scene
