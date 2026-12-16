# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate representative industrial parts for structured-light scanning tests.

The manifest in ``tests/data/manifest.json`` mixes two asset families:

* *Generated* parts produced here from scratch with OCP (OpenCascade).  They are
  original project assets (Apache-2.0) shaped like the workpieces a structured
  light cell is normally commissioned with, sized in millimetres:
    - ``battery_tray``           EV battery-pack lower tray (thin wall, top
                                 flange with bolt pattern, internal rib grid,
                                 end-wall cable ports, corner bosses)
    - ``car_door_inner_panel``   stamped door inner panel (window aperture and
                                 raised frame, speaker boss, service aperture,
                                 hinge / latch reinforcement plates, embossed
                                 stiffening beads, harness and drain holes)
    - ``structural_bracket``     die-cast mounting bracket (base plate with
                                 lightening slots, bored tower with cap and
                                 bolt circle, three gusset ribs)
    - ``flange_housing``         rotational machined housing (stepped bores,
                                 bolt circle, radial oil port)
* *Downloaded* open-licence parts fetched separately (see README.md); this
  script never touches them.

Each part is written as STEP (AP214), IGES and binary STL.  Re-run with::

    .venv/Scripts/python.exe scripts/generate_sample_parts.py --out tests/data

Requires the OCP binding already used by ``sim/scene_builder.py``.  Geometry is
deterministic: same inputs -> same B-rep -> same files up to the STEP/IGES
timestamp header written by OCCT.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Transform,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
)
from OCP.GeomAbs import GeomAbs_Line
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.IGESControl import IGESControl_Controller, IGESControl_Writer
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.StlAPI import StlAPI_Writer
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS
from OCP.TopTools import TopTools_IndexedMapOfShape
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

#: Chordal tolerance used when writing STL previews (mm).  Finer than the
#: 0.02 mm import tolerance only for small radii; 0.15 mm keeps the test files
#: a few megabytes while preserving every hole and rib.
STL_LINEAR_DEFLECTION_MM = 0.15
STL_ANGULAR_DEFLECTION_RAD = 0.35


# ---------------------------------------------------------------------------
# B-rep helpers
# ---------------------------------------------------------------------------
def _edges(shape) -> List[TopoDS.Edge]:
    """Unique edges of *shape* (each box/cylinder edge seen once)."""
    edge_map = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, edge_map)
    return [
        TopoDS.Edge_s(edge_map.FindKey(index))
        for index in range(1, edge_map.Extent() + 1)
    ]


def _fillet_vertical(shape, radius: float):
    """Round the four (or n) edges parallel to Z of an extruded shape."""
    builder = BRepFilletAPI_MakeFillet(shape)
    added = 0
    for edge in _edges(shape):
        curve = BRepAdaptor_Curve(edge)
        if curve.GetType() != GeomAbs_Line:
            continue
        p0 = curve.Value(curve.FirstParameter())
        p1 = curve.Value(curve.LastParameter())
        if (
            abs(p1.Z() - p0.Z()) > 1e-6
            and abs(p1.X() - p0.X()) < 1e-6
            and abs(p1.Y() - p0.Y()) < 1e-6
        ):
            builder.Add(radius, edge)
            added += 1
    if added == 0:
        return shape
    builder.Build()
    if not builder.IsDone():
        raise RuntimeError(f"vertical fillet R{radius} failed")
    return builder.Shape()


def _box(
    x0: float,
    y0: float,
    z0: float,
    dx: float,
    dy: float,
    dz: float,
    radius: float = 0.0,
):
    """Axis-aligned box; *radius* rounds its vertical edges (XY corners)."""
    shape = BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), dx, dy, dz).Shape()
    if radius > 0.0:
        shape = _fillet_vertical(shape, radius)
    return shape


def _cyl_z(cx: float, cy: float, z0: float, radius: float, height: float):
    """Cylinder whose axis runs along +Z from *z0*."""
    axis = gp_Ax2(gp_Pnt(cx, cy, z0), gp_Dir(0.0, 0.0, 1.0))
    return BRepPrimAPI_MakeCylinder(axis, radius, height).Shape()


def _cyl_axis(
    origin: Sequence[float],
    direction: Sequence[float],
    radius: float,
    height: float,
):
    """Cylinder along an arbitrary axis (used for radial holes)."""
    axis = gp_Ax2(gp_Pnt(*origin), gp_Dir(*direction))
    return BRepPrimAPI_MakeCylinder(axis, radius, height).Shape()


def _cut(base, tool):
    op = BRepAlgoAPI_Cut(base, tool)
    op.Build()
    if not op.IsDone():
        raise RuntimeError("boolean cut failed")
    return op.Shape()


def _fuse(base, tool):
    op = BRepAlgoAPI_Fuse(base, tool)
    op.Build()
    if not op.IsDone():
        raise RuntimeError("boolean fuse failed")
    return op.Shape()


def _fuse_all(base, tools: Iterable):
    shape = base
    for tool in tools:
        shape = _fuse(shape, tool)
    return shape


def _cut_all(base, tools: Iterable):
    shape = base
    for tool in tools:
        shape = _cut(shape, tool)
    return shape


def _rotated_z(shape, degrees: float):
    trsf = gp_Trsf()
    trsf.SetRotation(
        gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)),
        math.radians(degrees),
    )
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def _gusset(
    r_inner: float,
    r_outer: float,
    z_bottom: float,
    z_top: float,
    thickness: float,
):
    """Triangular rib in the XZ plane, extruded in Y and centred on y=0."""
    xz = [
        (r_inner, z_bottom),
        (r_outer, z_bottom),
        (r_inner, z_top),
    ]
    points = [gp_Pnt(x, -thickness / 2.0, z) for x, z in xz]
    edges = []
    for index in range(3):
        start = points[index]
        end = points[(index + 1) % 3]
        edges.append(BRepBuilderAPI_MakeEdge(start, end).Edge())
    wire_builder = BRepBuilderAPI_MakeWire()
    for edge in edges:
        wire_builder.Add(edge)
    wire = wire_builder.Wire()
    face = BRepBuilderAPI_MakeFace(wire).Face()
    return BRepPrimAPI_MakePrism(
        face, gp_Vec(0.0, thickness, 0.0)
    ).Shape()


def _volume_mm3(shape) -> float:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return float(props.Mass())


def _bbox(shape) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    return (xmin, ymin, zmin), (xmax, ymax, zmax)


def _check_valid(shape, name: str):
    if not BRepCheck_Analyzer(shape).IsValid():
        raise RuntimeError(f"{name}: B-rep failed BRepCheck_Analyzer")
    return shape


# ---------------------------------------------------------------------------
# Part builders
# ---------------------------------------------------------------------------
def build_battery_tray():
    """EV battery-pack lower tray: 640 x 490 x 97 mm envelope.

    Thin-wall open tray (4 mm wall / floor), perimeter mounting flange with 16
    bolt holes, 2 longitudinal + 3 transverse stiffening ribs forming module
    bays, two end-wall cable ports, four corner bosses with blind stud holes.
    """
    wall = 4.0
    height = 88.0
    outer = _box(-300.0, -225.0, 0.0, 600.0, 450.0, height, radius=22.0)
    cavity = _box(
        -300.0 + wall,
        -225.0 + wall,
        wall,
        600.0 - 2.0 * wall,
        450.0 - 2.0 * wall,
        height + 2.0,
        radius=18.0,
    )
    tray = _cut(outer, cavity)

    flange_outer = _box(-320.0, -245.0, 85.0, 640.0, 490.0, 12.0, radius=28.0)
    flange_hole = _box(
        -300.0 + wall,
        -225.0 + wall,
        82.0,
        600.0 - 2.0 * wall,
        450.0 - 2.0 * wall,
        20.0,
        radius=18.0,
    )
    tray = _fuse(tray, _cut(flange_outer, flange_hole))

    # Stiffening rib grid inside the tray.
    ribs = [
        _box(-298.0, -74.0, wall, 596.0, 4.0, 52.0),
        _box(-298.0, 70.0, wall, 596.0, 4.0, 52.0),
        _box(-192.0, -223.0, wall, 4.0, 446.0, 52.0),
        _box(-2.0, -223.0, wall, 4.0, 446.0, 52.0),
        _box(188.0, -223.0, wall, 4.0, 446.0, 52.0),
    ]
    tray = _fuse_all(tray, ribs)

    # Corner mounting bosses with blind holes for studs.
    bosses = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            bosses.append(_cyl_z(sx * 262.0, sy * 190.0, wall, 11.0, 58.0))
    tray = _fuse_all(tray, bosses)

    # Flange bolt pattern (M8 clearance), 10 on the long sides + 6 on the ends.
    bolt_holes = []
    for sy in (-1.0, 1.0):
        for x in (-260.0, -130.0, 0.0, 130.0, 260.0):
            bolt_holes.append(_cyl_z(x, sy * 233.0, 78.0, 4.5, 30.0))
    for sx in (-1.0, 1.0):
        for y in (-130.0, 0.0, 130.0):
            bolt_holes.append(_cyl_z(sx * 308.0, y, 78.0, 4.5, 30.0))
    # Boss stud holes (blind, 26 mm deep from the boss top).
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            bolt_holes.append(
                _cyl_z(sx * 262.0, sy * 190.0, 36.0, 3.2, 40.0)
            )
    tray = _cut_all(tray, bolt_holes)

    # End-wall cable ports.
    ports = [
        _box(-310.0, -40.0, 34.0, 18.0, 80.0, 26.0),
        _box(292.0, -40.0, 34.0, 18.0, 80.0, 26.0),
    ]
    tray = _cut_all(tray, ports)
    return _check_valid(tray, "battery_tray")


def build_car_door_inner_panel():
    """Stamped car-door inner panel: 920 x 540 mm, 2.5 mm sheet envelope.

    Window aperture with raised frame, speaker boss with mounting holes,
    service aperture with raised rim, hinge and latch reinforcement plates with
    fasteners, embossed stiffening beads, wiring-harness and drain holes.
    """
    sheet = 2.5
    plate = _box(-460.0, -270.0, 0.0, 920.0, 540.0, sheet, radius=40.0)

    # Raised window frame ring around the glass aperture.
    frame_outer = _box(-335.0, 22.0, 0.0, 670.0, 240.0, 16.0, radius=40.0)
    frame_hole = _box(-300.0, 55.0, -2.0, 600.0, 190.0, 22.0, radius=32.0)
    plate = _fuse(plate, _cut(frame_outer, frame_hole))

    # Speaker boss (with through aperture and four mounting holes on the ring).
    plate = _fuse(plate, _cyl_z(-255.0, -140.0, 0.0, 105.0, 6.0))

    # Service aperture rim (window regulator access).
    service_outer = _box(50.0, -210.0, 0.0, 220.0, 150.0, 12.0, radius=38.0)
    service_hole = _box(70.0, -195.0, -2.0, 180.0, 120.0, 24.0, radius=28.0)
    plate = _fuse(plate, _cut(service_outer, service_hole))

    # Hinge reinforcement plates (front edge) and latch plate (rear edge).
    plate = _fuse(plate, _box(-452.0, 140.0, 0.0, 64.0, 95.0, 6.0))
    plate = _fuse(plate, _box(-452.0, -235.0, 0.0, 64.0, 95.0, 6.0))
    plate = _fuse(plate, _box(388.0, -70.0, 0.0, 64.0, 115.0, 6.0))

    # Embossed stiffening beads (raised 4.5 mm ridges with rounded ends).
    beads = [
        _box(-430.0, -8.0, 0.0, 860.0, 12.0, 4.5, radius=5.9),
        _box(-420.0, -256.0, 0.0, 840.0, 10.0, 4.5, radius=4.9),
        _box(285.0, -78.0, 0.0, 95.0, 10.0, 4.5, radius=4.9),
        _box(-405.0, -235.0, 0.0, 10.0, 70.0, 4.5, radius=4.9),
    ]
    plate = _fuse_all(plate, beads)

    # Through cuts: window, speaker, service aperture, holes.
    cuts = [
        _box(-300.0, 55.0, -2.0, 600.0, 190.0, 22.0, radius=32.0),
        _cyl_z(-255.0, -140.0, -2.0, 80.0, 12.0),
        _box(70.0, -195.0, -2.0, 180.0, 120.0, 24.0, radius=28.0),
    ]
    for angle in (45.0, 135.0, 225.0, 315.0):
        rad = math.radians(angle)
        cuts.append(
            _cyl_z(
                -255.0 + 93.0 * math.cos(rad),
                -140.0 + 93.0 * math.sin(rad),
                -2.0,
                2.25,
                14.0,
            )
        )
    # Speaker aperture above was cut at the boss centre; harness + drain holes.
    cuts.append(_cyl_z(440.0, 200.0, -2.0, 11.0, 14.0))
    cuts.append(_cyl_z(-440.0, 60.0, -2.0, 9.0, 14.0))
    cuts.append(_cyl_z(0.0, -232.0, -2.0, 9.0, 14.0))
    for x in (-150.0, 0.0, 150.0):
        cuts.append(_cyl_z(x, -263.0, -2.0, 3.5, 14.0))

    # Hinge plate bolts (two per plate).
    for y_base in (140.0, -235.0):
        for dy in (28.0, 67.0):
            cuts.append(_cyl_z(-420.0, y_base + dy, -2.0, 4.0, 16.0))
    # Latch plate bolts (three).
    for y in (-45.0, -12.0, 22.0):
        cuts.append(_cyl_z(420.0, y, -2.0, 4.0, 16.0))

    plate = _cut_all(plate, cuts)
    return _check_valid(plate, "car_door_inner_panel")


def build_structural_bracket():
    """Die-cast structural bracket: 230 x 170 x 78 mm.

    Rounded base plate with four mounting holes and two lightening slots, a
    bored central tower with cap and four cap-screw holes, and three gusset
    ribs tying the tower to the base.
    """
    base = _box(-115.0, -85.0, 0.0, 230.0, 170.0, 12.0, radius=24.0)
    tower = _cyl_z(0.0, 0.0, 10.0, 48.0, 68.0)
    cap = _cyl_z(0.0, 0.0, 68.0, 58.0, 10.0)
    shape = _fuse_all(base, [tower, cap])

    rib = _gusset(44.0, 78.0, 9.0, 64.0, 8.0)
    for angle in (90.0, 210.0, 330.0):
        shape = _fuse(shape, _rotated_z(rib, angle))

    cuts = [
        # Central through bore + top counterbore.
        _cyl_z(0.0, 0.0, -2.0, 14.0, 104.0),
        _cyl_z(0.0, 0.0, 64.0, 23.0, 40.0),
    ]
    # Four mounting holes in the base plate.
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            cuts.append(_cyl_z(sx * 88.0, sy * 58.0, -2.0, 5.5, 18.0))
    # Two lightening slots either side of the tower.
    cuts.append(_box(60.0, -9.0, -2.0, 36.0, 18.0, 18.0, radius=8.5))
    cuts.append(_box(-96.0, -9.0, -2.0, 36.0, 18.0, 18.0, radius=8.5))
    # Cap screw holes on a 38 mm bolt circle.
    for angle in (45.0, 135.0, 225.0, 315.0):
        rad = math.radians(angle)
        cuts.append(
            _cyl_z(
                38.0 * math.cos(rad),
                38.0 * math.sin(rad),
                54.0,
                4.0,
                28.0,
            )
        )
    shape = _cut_all(shape, cuts)
    return _check_valid(shape, "structural_bracket")


def build_flange_housing():
    """Machined flange housing: 184 mm flange, 100 mm tall body.

    Rotational part with base flange and six-hole bolt circle, stepped bores
    (bottom pilot, through bore, top bearing counterbore) and a radial oil port
    with its own counterbore.
    """
    flange = _cyl_z(0.0, 0.0, 0.0, 92.0, 16.0)
    body = _cyl_z(0.0, 0.0, 0.0, 55.0, 100.0)
    shape = _fuse(flange, body)

    cuts = [
        _cyl_z(0.0, 0.0, -2.0, 30.0, 108.0),  # through bore
        _cyl_z(0.0, 0.0, -2.0, 36.0, 10.0),  # bottom pilot bore
        _cyl_z(0.0, 0.0, 79.0, 40.0, 26.0),  # top bearing counterbore
    ]
    for index in range(6):
        angle = math.radians(index * 60.0)
        cuts.append(
            _cyl_z(
                74.0 * math.cos(angle),
                74.0 * math.sin(angle),
                -2.0,
                5.5,
                22.0,
            )
        )
    # Radial oil port (+X) and its counterbore.
    cuts.append(_cyl_axis((25.0, 0.0, 52.0), (1.0, 0.0, 0.0), 5.0, 40.0))
    cuts.append(_cyl_axis((47.0, 0.0, 52.0), (1.0, 0.0, 0.0), 9.0, 24.0))
    shape = _cut_all(shape, cuts)
    return _check_valid(shape, "flange_housing")


PART_BUILDERS: Dict[str, Callable[[], object]] = {
    "battery_tray": build_battery_tray,
    "car_door_inner_panel": build_car_door_inner_panel,
    "structural_bracket": build_structural_bracket,
    "flange_housing": build_flange_housing,
}


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_part(shape, out_dir: str, name: str) -> Dict[str, object]:
    """Write STEP + IGES + binary STL for one part and return its stats."""
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    Interface_Static.SetCVal_s("write.step.schema", "AP214")
    step_writer = STEPControl_Writer()
    step_writer.Transfer(shape, STEPControl_AsIs)
    step_path = os.path.join(out_dir, f"{name}.step")
    status = step_writer.Write(step_path)
    if status != IFSelect_RetDone:
        raise RuntimeError(f"{name}: STEP write failed ({status})")

    IGESControl_Controller.Init_s()
    iges_writer = IGESControl_Writer("MM", 0)
    iges_writer.AddShape(shape)
    iges_path = os.path.join(out_dir, f"{name}.igs")
    if not iges_writer.Write(iges_path):
        raise RuntimeError(f"{name}: IGES write failed")

    BRepMesh_IncrementalMesh(
        shape,
        STL_LINEAR_DEFLECTION_MM,
        False,
        STL_ANGULAR_DEFLECTION_RAD,
        True,
    )
    stl_writer = StlAPI_Writer()
    stl_writer.ASCIIMode = False
    stl_path = os.path.join(out_dir, f"{name}.stl")
    if not stl_writer.Write(shape, stl_path):
        raise RuntimeError(f"{name}: STL write failed")

    bbox_min, bbox_max = _bbox(shape)
    stats: Dict[str, object] = {
        "kind": "generated",
        "license": "Apache-2.0 (original InspectStudio asset)",
        "source": "scripts/generate_sample_parts.py",
        "bbox_mm": {
            "min": [round(value, 2) for value in bbox_min],
            "max": [round(value, 2) for value in bbox_max],
            "size": [
                round(bbox_max[i] - bbox_min[i], 2) for i in range(3)
            ],
        },
        "volume_cm3": round(_volume_mm3(shape) / 1000.0, 1),
        "files": {},
    }
    for path in (step_path, iges_path, stl_path):
        stats["files"][os.path.basename(path)] = {
            "sha256": _sha256(path),
            "bytes": os.path.getsize(path),
        }
    return stats


def main(argv: Sequence[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=os.path.join("tests", "data"),
        help="output directory (default: tests/data)",
    )
    parser.add_argument(
        "--only",
        default="",
        help="comma separated subset of part names to build",
    )
    parser.add_argument(
        "--report",
        default="",
        help="optional path to write the generated-part stats JSON",
    )
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    wanted = [item for item in args.only.split(",") if item] or list(
        PART_BUILDERS
    )
    report: Dict[str, object] = {}
    for name in wanted:
        if name not in PART_BUILDERS:
            raise SystemExit(f"unknown part: {name}")
        shape = PART_BUILDERS[name]()
        stats = export_part(shape, args.out, name)
        report[name] = stats
        print(
            f"{name}: bbox {stats['bbox_mm']['size']} mm, "
            f"volume {stats['volume_cm3']} cm3, "
            + ", ".join(
                f"{fname} {info['bytes'] / 1024:.0f} KiB"
                for fname, info in stats["files"].items()
            )
        )
    if args.report:
        with open(args.report, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
