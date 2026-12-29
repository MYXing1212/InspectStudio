"""Pure state model for the InspectStudio ribbon workspace.

The GUI in :mod:`sim.studio_gui` only mirrors this state; all transitions live
here so they are testable without a display.  No planning decision is ever
made in this module: changing a parameter only records an intent until the
owner re-plans and confirms it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from sim import external_axes
from sim import figure_style
from sim.camera_sim import VIEW_MODES
from sim.trajectory_model import TrajectoryBook

__all__ = [
    "FIDELITY_LEVELS",
    "SENSOR_TYPES",
    "RIBBON_TABS",
    "VIEW_NAMES",
    "SCENE_TREE",
    "TREE_GROUPS",
    "TURNTABLE_LIMIT_DEG",
    "GIZMO_MODES",
    "GIZMO_TARGETS",
    "GIZMO_FRAMES",
    "OBJECT_POSE_TARGETS",
    "StudioState",
    "apply_action",
    "selected_layer",
    "object_pose",
    "tree_group_layers",
    "ARM_PART_NODES",
    "tree_node_visible",
    "tree_group_visible",
    "tree_group_any_visible",
]

#: Scene-tree node catalogue: (node id, human label, controlling layer or "").
#: Children with a layer id drive visibility; structural groups have "".
#: The two ``arm`` rows (base / joint links) additionally carry their own
#: switch in :data:`ARM_PART_NODES` so hiding one part never hides the whole
#: robot; ``arm_tool`` drives the Scanner layer because the mounted Scanner is
#: the tool on ``tool0`` (the URDF gripper meshes are replaced by it).
#: Kept here (pure data) so the tree can be validated without a GUI.
SCENE_TREE: Tuple[Tuple[str, str, str], ...] = (
    ("root_arm", "机械臂 (Robot Arm)", ""),
    ("arm_base", "基座 / base_link", "arm"),
    ("arm_links", "关节连杆 (6 轴)", "arm"),
    ("arm_tool", "末端工具 / Scanner (tool0)", "scanner"),
    ("root_scene", "检测场景 (Scene)", ""),
    ("scene_workpiece", "工件 (Workpiece)", "workpiece"),
    ("scene_scan_cover", "可扫描区域 (Scan Coverage)", "scan_coverage"),
    ("scene_markers", "球笼标志点 (Markers)", "markers"),
    ("scene_heatmap", "覆盖率热力图 (Heatmap)", "heatmap"),
    ("scene_obstacles", "障碍物 (Obstacles)", "obstacles"),
    ("root_external", "外部轴 (External Axes)", ""),
    ("external_turntable", "工件转台 (Turntable)", "turntable"),
    ("root_sensors", "传感器 (Sensors)", ""),
    ("sensor_tracker", "Tracker 双目", "tracker"),
    ("sensor_scanner", "末端 3D Scanner", "scanner"),
    ("sensor_stations", "测量站点 (Stations)", "stations"),
    ("root_path", "轨迹 (Trajectory)", ""),
    ("path_line", "路径线", "path"),
    ("root_ref", "参考系 (Reference)", ""),
    ("ref_grid", "地面网格", "grid"),
)


def _tree_groups() -> Dict[str, Tuple[str, ...]]:
    """Maps every ``root_*`` node onto the visibility nodes it contains.

    Derived from :data:`SCENE_TREE` so the panel, the state and the tests can
    never disagree about which nodes belong to "机械臂" or "传感器". Only nodes
    that actually control a layer are members; a group with no members is
    dropped.
    """
    groups: Dict[str, List[str]] = {}
    current: Optional[str] = None
    for node_id, _label, layer in SCENE_TREE:
        if node_id.startswith("root_"):
            current = node_id
            groups[current] = []
        elif current is not None and layer:
            groups[current].append(node_id)
    return {root: tuple(nodes) for root, nodes in groups.items() if nodes}


#: Group id -> member node ids (reading order).
TREE_GROUPS: Dict[str, Tuple[str, ...]] = _tree_groups()

#: Arm rows that share the ``arm`` layer but keep an independent switch.
#: Without this split, unchecking one row cleared ``layers["arm"]`` and hid
#: the whole robot.  ``arm_tool`` is intentionally not listed: the mounted
#: Scanner owns ``tool0``, so its row drives the ``scanner`` layer and the
#: sensor-scanner row shares that state.
ARM_PART_NODES: Tuple[str, ...] = ("arm_base", "arm_links")


def tree_group_layers(group: str) -> Tuple[str, ...]:
    """Distinct scene layers controlled by one tree group, in reading order."""
    layer_by_id = {item[0]: item[2] for item in SCENE_TREE}
    layers: List[str] = []
    for node_id in TREE_GROUPS.get(str(group), ()):
        layer = layer_by_id.get(node_id, "")
        if layer and layer not in layers:
            layers.append(layer)
    return tuple(layers)


FIDELITY_LEVELS: Tuple[str, ...] = ("low", "mid", "high")
SENSOR_TYPES: Tuple[str, ...] = (
    "area_structured_light",
    "multi_line_structured_light",
)
#: Viewpoint-planning methods offered by the plan ribbon.  Mirrors
#: ``sim.planning_methods.PLANNING_METHODS`` (pinned by a test so the wiring
#: cannot drift); duplicated here to keep this module import-light.
PLANNING_METHODS: Tuple[str, ...] = (
    "normal_raster",
    "visibility_cone",
    "nbv",
    "feature_density",
    "gs_nbv",
    "gain_frontier",
    "feature_fmq",
    "degeneracy_nbv",
)
#: The scene tree is a permanently visible right-hand panel, not a ribbon tab.
RIBBON_TABS: Tuple[str, ...] = ("规划", "仿真", "视图", "取图", "URDF", "运动学", "诊断")
VIEW_NAMES: Tuple[str, ...] = (
    "tracker_left",
    "tracker_right",
    "scanner_camera",
    "scanner_pointcloud",
)

_LAYER_NAMES: Tuple[str, ...] = (
    "workpiece",
    "scan_coverage",
    "obstacles",
    "arm",
    "tracker",
    "scanner",
    "markers",
    "heatmap",
    "path",
    "stations",
    "grid",
    "turntable",
)

#: Turntable slider range, in degrees (a full revolution each way).
TURNTABLE_LIMIT_DEG = 360.0

#: Gizmo handles: move the tool frame, or spin it about its own axes.
GIZMO_MODES: Tuple[str, ...] = ("translate", "rotate")

#: Objects the manipulator can drive. ``scanner`` keeps the original IK-backed
#: tool-frame behaviour; ``tracker`` and ``workpiece`` are GUI-side fixture
#: poses (like the turntable) and are never fed back into the planner.
GIZMO_TARGETS: Tuple[str, ...] = ("scanner", "tracker", "workpiece")

#: Handle axis convention. ``local`` rotates with the object; ``world`` keeps
#: the axes aligned with the cell, which is the usual CAD-style manipulator.
GIZMO_FRAMES: Tuple[str, ...] = ("local", "world")

#: Subset of :data:`GIZMO_TARGETS` whose pose is stored as a rigid delta.
OBJECT_POSE_TARGETS: Tuple[str, ...] = ("tracker", "workpiece")


def _empty_object_pose() -> Dict[str, List[float]]:
    """Identity rigid delta: no translation, no rotation."""
    return {"position_mm": [0.0, 0.0, 0.0], "rpy_deg": [0.0, 0.0, 0.0]}


@dataclass
class StudioState:
    """Everything the ribbon can change during one viewing session."""

    fidelity: str = "mid"
    sensor: str = SENSOR_TYPES[0]
    target_coverage: float = 1.0
    #: Viewpoint-planning method (mirrors sim.planning_methods.PLANNING_METHODS).
    #: Kept as a local tuple so this module stays import-light; a test pins the
    #: two lists together.
    planning_method: str = "normal_raster"
    safety_margin_mm: float = 5.0
    tracker_n_min: int = 4
    tracker_min_matched: int = 4
    occlusion: bool = True
    playback_speed: float = 1.0
    station_index: int = -1
    station_count: int = 0
    urdf_path: str = ""
    urdf_link_count: int = 0
    part_path: str = ""
    part_triangles: int = 0
    active_tab: str = RIBBON_TABS[0]
    layers: Dict[str, bool] = field(
        default_factory=lambda: {name: True for name in _LAYER_NAMES}
    )
    #: 3D canvas appearance preset (``figure_style.SCENE_THEME_NAMES``): the
    #: dark Studio ramp, a light grey canvas or a pure white paper canvas.
    scene_bg: str = figure_style.DEFAULT_SCENE_THEME
    #: Language of exported publication figures.  Paper-style figures default
    #: to English labels; turning it off switches every figure to Chinese.
    figure_english: bool = True
    #: Independent switches for the arm rows that share the ``arm`` layer.
    #: The master layer still gates both (a legacy ``layer:arm:off`` action
    #: hides the whole arm); the tree's row checkboxes flip one part at a time.
    arm_parts: Dict[str, bool] = field(
        default_factory=lambda: {node: True for node in ARM_PART_NODES}
    )
    views: Dict[str, bool] = field(
        default_factory=lambda: {name: False for name in VIEW_NAMES}
    )
    view_modes: Dict[str, str] = field(
        default_factory=lambda: {name: "rgb" for name in VIEW_NAMES}
    )
    show_detections: bool = True
    #: ID labels next to each marker ring in the Tracker previews.  Rings and
    #: the status HUD follow ``show_detections``; labels have their own switch
    #: because 240 labels on one frame is noise.
    show_marker_ids: bool = True
    #: Opt-in diagnostic overlay: paint every rejected surface vertex with its
    #: rejection-reason palette colour.  Off by default -- the scan-coverage
    #: layer only highlights the measurable region; the reason map used to be
    #: unconditional and made never-observed faces look highlighted.
    scan_reason_colors: bool = False
    #: Trajectory playback highlight: measurable surface of already-played
    #: waypoints and of the active waypoint.  A view-level master switch so the
    #: operator can turn every replay highlight off or back on without touching
    #: the plan or the scene layers.
    replay_highlight: bool = True
    #: Replay highlight appearance: colours for the already-played set and the
    #: active waypoint, plus one shared opacity (0 = invisible, 1 = solid).
    #: Defaults match ``scan_coverage.COLOR_PLAYED`` / ``COLOR_CURRENT``.
    replay_played_color: Tuple[float, float, float] = (0.05, 0.72, 0.90)
    replay_current_color: Tuple[float, float, float] = (1.00, 0.48, 0.06)
    replay_opacity: float = 1.0
    #: Semantic scan-envelope overlay (green optimal work distance, amber DOF
    #: envelope, red DOF limits, cyan grating/normal arrow).  On by default so
    #: the structured-light sensing volume is self-explanatory in the 3D view.
    show_scan_zones: bool = True
    selected: str = ""
    last_action: str = ""
    dirty_parameters: bool = False
    # Interactive teaching model (radians internally, degrees at the UI edge).
    joint_angles: List[float] = field(
        default_factory=lambda: [0.0] * 6
    )
    joint_limits: List[Tuple[float, float]] = field(
        default_factory=lambda: [(-math.pi, math.pi)] * 6
    )
    teach_points: List[List[float]] = field(default_factory=list)
    tcp_pose: Dict[str, List[float]] = field(
        default_factory=lambda: {"position_mm": [0.0] * 3, "rpy_deg": [0.0] * 3}
    )
    ik_status: str = ""
    kinematics_mode: str = "manual"
    # Workpiece-side external axis (GUI simulation only; the frozen planner
    # config keeps ``external_axes: []`` until a real axis is calibrated).
    turntable_enabled: bool = False
    turntable_angle_deg: float = 0.0
    # Imported external objects (turntables, linear rails, fixtures) form a
    # small load forest rooted at the world; see ``sim.external_axes``.  The
    # workpiece itself can be attached as a load via ``workpiece_load``.
    external_objects: List[Dict[str, Any]] = field(default_factory=list)
    workpiece_load: Optional[Dict[str, Any]] = None
    show_external_axes: bool = True
    # Tool-frame gizmo and the operator's hand-built trajectory.  ``trajectory``
    # is *not* the planner's ``Trajectory``: it is a list of poses the operator
    # captured by hand, and it never reaches the planner.
    gizmo_mode: str = GIZMO_MODES[0]
    #: Whether the manipulator handles are drawn/grabbable. The coordinate
    #: frame itself is always drawn, so the sensor's orientation stays readable
    #: even with the (potentially click-stealing) handles switched off.
    gizmo_enabled: bool = True
    #: Which object the handles drive, and whether their axes follow it.
    gizmo_target: str = GIZMO_TARGETS[0]
    gizmo_frame: str = GIZMO_FRAMES[0]
    #: Fixture deltas relative to the *configured* pose, in millimetres and
    #: degrees.  The pivot is deliberately not stored here: it is derived from
    #: the current camera rig / part bounds by the GUI, so a replan cannot
    #: leave a stale pivot in the state.  Rotation is always about that pivot.
    tracker_pose: Dict[str, List[float]] = field(default_factory=_empty_object_pose)
    workpiece_pose: Dict[str, List[float]] = field(default_factory=_empty_object_pose)
    trajectory: TrajectoryBook = field(default_factory=TrajectoryBook)

    def to_dict(self) -> Dict[str, Any]:
        """JSON-friendly snapshot used by CLI reports and tests."""
        return {
            "fidelity": self.fidelity,
            "sensor": self.sensor,
            "target_coverage": self.target_coverage,
            "planning_method": self.planning_method,
            "safety_margin_mm": self.safety_margin_mm,
            "tracker_n_min": self.tracker_n_min,
            "tracker_min_matched": self.tracker_min_matched,
            "occlusion": self.occlusion,
            "playback_speed": self.playback_speed,
            "station_index": self.station_index,
            "station_count": self.station_count,
            "urdf_path": self.urdf_path,
            "urdf_link_count": self.urdf_link_count,
            "part_path": self.part_path,
            "part_triangles": self.part_triangles,
            "active_tab": self.active_tab,
            "layers": dict(self.layers),
            "scene_bg": self.scene_bg,
            "figure_english": self.figure_english,
            "arm_parts": dict(self.arm_parts),
            "views": dict(self.views),
            "view_modes": dict(self.view_modes),
            "show_detections": self.show_detections,
            "show_marker_ids": self.show_marker_ids,
            "scan_reason_colors": self.scan_reason_colors,
            "replay_highlight": self.replay_highlight,
            "replay_played_color": list(self.replay_played_color),
            "replay_current_color": list(self.replay_current_color),
            "replay_opacity": self.replay_opacity,
            "show_scan_zones": self.show_scan_zones,
            "selected": self.selected,
            "last_action": self.last_action,
            "dirty_parameters": self.dirty_parameters,
            "joint_angles": list(self.joint_angles),
            "joint_limits": [list(limit) for limit in self.joint_limits],
            "teach_points": [list(point) for point in self.teach_points],
            "tcp_pose": {key: list(value) for key, value in self.tcp_pose.items()},
            "ik_status": self.ik_status,
            "kinematics_mode": self.kinematics_mode,
            "turntable_enabled": self.turntable_enabled,
            "turntable_angle_deg": self.turntable_angle_deg,
            "external_objects": [
                {
                    key: (list(value) if isinstance(value, list) else value)
                    for key, value in item.items()
                }
                for item in (self.external_objects or [])
            ],
            "workpiece_load": (
                None
                if not isinstance(self.workpiece_load, Mapping)
                else {
                    "parent": str(self.workpiece_load.get("parent", "") or ""),
                    "local_matrix": [
                        float(value)
                        for value in (self.workpiece_load.get("local_matrix") or [])
                    ],
                }
            ),
            "show_external_axes": bool(self.show_external_axes),
            "gizmo_mode": self.gizmo_mode,
            "gizmo_enabled": self.gizmo_enabled,
            "gizmo_target": self.gizmo_target,
            "gizmo_frame": self.gizmo_frame,
            "tracker_pose": {key: list(value) for key, value in self.tracker_pose.items()},
            "workpiece_pose": {key: list(value) for key, value in self.workpiece_pose.items()},
            "trajectory": self.trajectory.to_dict(),
        }


def selected_layer(state: "StudioState") -> str:
    """Returns the scene layer a tree selection highlights, or "" for none."""
    for node_id, _label, layer in SCENE_TREE:
        if node_id == state.selected:
            return layer
    return ""


def tree_node_visible(state: "StudioState", node_id: str) -> bool:
    """Whether one scene-tree row is currently drawn.

    A row with a layer follows that layer, except the two arm rows that share
    ``arm`` (:data:`ARM_PART_NODES`): those also carry an independent
    ``arm_parts`` switch, and the master layer still gates both.  Structural
    group rows and unknown ids report ``False``.
    """
    node = str(node_id)
    layers = getattr(state, "layers", None) or {}
    parts = getattr(state, "arm_parts", None) or {}
    for item_id, _label, layer in SCENE_TREE:
        if item_id != node:
            continue
        if not layer:
            return False
        if item_id in ARM_PART_NODES:
            return bool(layers.get(layer, True)) and bool(parts.get(item_id, True))
        return bool(layers.get(layer, True))
    return False


def tree_group_visible(state: "StudioState", group: str) -> bool:
    """True when every member of a tree group is drawn (group eye checked)."""
    nodes = TREE_GROUPS.get(str(group), ())
    return bool(nodes) and all(tree_node_visible(state, node) for node in nodes)


def tree_group_any_visible(state: "StudioState", group: str) -> bool:
    """True when at least one member is drawn (group row stays undimmed)."""
    nodes = TREE_GROUPS.get(str(group), ())
    return any(tree_node_visible(state, node) for node in nodes)


def object_pose(state: "StudioState", name: str) -> Dict[str, List[float]]:
    """Returns the mutable fixture delta for ``tracker`` / ``workpiece``."""
    if name == "tracker":
        return state.tracker_pose
    if name == "workpiece":
        return state.workpiece_pose
    raise KeyError(name)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _parse_color(
    value: Any, fallback: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    """Coerces a colour action value to an ``(r, g, b)`` tuple in 0..1.

    Accepts ``#rrggbb`` / ``#rgb`` strings (the text fallback in the view tab)
    and numeric triples, either normalised 0..1 or 0..255 (DearPyGui colour
    pickers emit 0..255 RGBA).  Invalid input keeps ``fallback``.
    """
    if isinstance(value, str):
        text = value.strip().lstrip("#")
        if len(text) == 3:
            text = "".join(ch * 2 for ch in text)
        if len(text) >= 6:
            try:
                rgb = tuple(int(text[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
                return (rgb[0], rgb[1], rgb[2])
            except ValueError:
                return fallback
        return fallback
    if isinstance(value, Mapping):
        try:
            value = [value.get("r"), value.get("g"), value.get("b")]
        except Exception:  # pragma: no cover - defensive
            return fallback
    try:
        components = [float(component) for component in value][:3]
    except (TypeError, ValueError):
        return fallback
    if len(components) < 3 or not all(math.isfinite(c) for c in components):
        return fallback
    if max(abs(c) for c in components) > 1.0:
        components = [c / 255.0 for c in components]
    return (
        _clamp(components[0], 0.0, 1.0),
        _clamp(components[1], 0.0, 1.0),
        _clamp(components[2], 0.0, 1.0),
    )


def _color_hex(color: Tuple[float, float, float]) -> str:
    return "#" + "".join(
        f"{int(round(max(0.0, min(1.0, float(component))) * 255.0)):02x}"
        for component in color
    )


def _as_int(value: Any, default: int = -1) -> int:
    """Integer coercion that never raises: the ribbon sends strings and None."""
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _matrix_from_tcp(tcp_pose: Mapping[str, Any]) -> List[float]:
    """Row-major 4x4 built from the state's ``position_mm`` / ``rpy_deg`` pair.

    Deliberately dependency-free (no numpy, no kinematics import): this module
    is the pure state model, and a trajectory point only needs a pose that can
    be drawn and replayed.  ZYX convention, matching ``robot_kinematics``.
    """
    position = [float(value) for value in (tcp_pose.get("position_mm") or (0, 0, 0))]
    rpy = [math.radians(float(value)) for value in (tcp_pose.get("rpy_deg") or (0, 0, 0))]
    cr, sr = math.cos(rpy[0]), math.sin(rpy[0])
    cp, sp = math.cos(rpy[1]), math.sin(rpy[1])
    cy, sy = math.cos(rpy[2]), math.sin(rpy[2])
    return [
        cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, position[0],
        sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, position[1],
        -sp, cp * sr, cp * cr, position[2],
        0.0, 0.0, 0.0, 1.0,
    ]


def _capture_trajectory_point(
    state: "StudioState", action: Mapping[str, Any]
) -> Optional[Tuple[List[float], List[float]]]:
    """Resolves the pose a trajectory action should record.

    The GUI passes the exact tool frame it just rendered (``tool_pose``, 16
    floats); headless callers may omit it and the state then composes one from
    its own ``tcp_pose``.  An explicit but malformed pose is rejected rather
    than silently replaced -- a silently wrong capture is worse than a no-op.
    """
    q = action.get("q")
    if q is None:
        q = list(state.joint_angles)
    try:
        values = [float(value) for value in q]
        pose = action.get("tool_pose")
        if pose is None:
            return values, _matrix_from_tcp(state.tcp_pose)
        floats = [float(value) for value in pose]
    except (TypeError, ValueError):
        return None
    if len(values) != len(state.joint_angles):
        return None
    if len(floats) != 16:
        return None
    return values, floats


def apply_action(state: StudioState, action: Mapping[str, Any]) -> str:
    """Applies one ribbon action and returns a stable description of it.

    Supported actions (``kind`` key): ``tab``, ``layer``, ``scene_bg``,
    ``figure_english``, ``view``,
    ``station``, ``station_index``, ``playback_speed``, ``replay_highlight``,
    ``replay_played_color``, ``replay_current_color``, ``replay_opacity``,
    ``fidelity``, ``sensor``,
    ``target_coverage``, ``safety_margin``, ``tracker_n_min``,
    ``tracker_min_matched``, ``occlusion``, ``urdf``, ``view_mode``, ``detections``, ``select``,
    ``tree_visibility``, ``tree_group``, ``joint_limits``, ``joint``,
    ``joint_vector``, ``joint_home``, ``teach_save``, ``teach_recall``,
    ``teach_clear``, ``ik``, ``part``, ``turntable``, ``turntable_toggle``,
    ``gizmo_mode``, ``gizmo_toggle``, ``gizmo_target``, ``gizmo_frame``,
    ``object_pose``, ``object_pose_reset``, ``traj_add``, ``traj_insert``,
    ``traj_point``, ``traj_recall``, ``traj_remove``, ``traj_clear``,
    ``traj_group_new``, ``traj_group_select``, ``traj_group_remove``,
    ``confirm``.
    Unknown actions are reported as
    ``ignored:<kind>`` rather than mutating state silently.
    """
    kind = str(action.get("kind", ""))
    if kind == "tab":
        tab = str(action.get("value", ""))
        if tab not in RIBBON_TABS:
            return "ignored:tab"
        state.active_tab = tab
        description = f"tab:{tab}"
    elif kind == "layer":
        name = str(action.get("name", ""))
        if name not in state.layers:
            return "ignored:layer"
        enabled = bool(action.get("value", not state.layers[name]))
        state.layers[name] = enabled
        description = f"layer:{name}:{'on' if enabled else 'off'}"
    elif kind == "scene_bg":
        name = str(action.get("value", "")).strip().lower()
        if name not in figure_style.SCENE_THEMES:
            return "ignored:scene_bg"
        state.scene_bg = name
        description = f"scene_bg:{name}"
    elif kind == "figure_english":
        state.figure_english = bool(
            action.get("value", not state.figure_english)
        )
        description = f"figure_english:{'on' if state.figure_english else 'off'}"
    elif kind == "view":
        name = str(action.get("name", ""))
        if name not in state.views:
            return "ignored:view"
        enabled = bool(action.get("value", not state.views[name]))
        state.views[name] = enabled
        description = f"view:{name}:{'open' if enabled else 'closed'}"
    elif kind == "station":
        count = state.station_count
        if count <= 0:
            state.station_index = -1
            return "station:none"
        step = int(action.get("value", 1))
        current = state.station_index if state.station_index >= 0 else -1
        index = (current + step) % count
        state.station_index = index
        description = f"station:{index}"
    elif kind == "station_index":
        # Absolute jump for the simulation timeline: a frame *is* a station.
        # Kept separate from the relative "station" action so a dropped frame
        # can never accumulate into a drift the way repeated deltas would.
        count = state.station_count
        if count <= 0:
            state.station_index = -1
            return "station:none"
        state.station_index = max(0, min(_as_int(action.get("value"), 0), count - 1))
        description = f"station:{state.station_index}"
    elif kind == "playback_speed":
        state.playback_speed = _clamp(action.get("value", 1.0), 0.25, 4.0)
        description = f"playback_speed:{state.playback_speed:g}"
    elif kind == "fidelity":
        level = str(action.get("value", ""))
        if level not in FIDELITY_LEVELS:
            return "ignored:fidelity"
        state.fidelity = level
        state.dirty_parameters = True
        description = f"fidelity:pending:{level}"
    elif kind == "sensor":
        sensor = str(action.get("value", ""))
        if sensor not in SENSOR_TYPES:
            return "ignored:sensor"
        state.sensor = sensor
        state.dirty_parameters = True
        description = f"sensor:pending:{sensor}"
    elif kind == "target_coverage":
        state.target_coverage = _clamp(action.get("value", 1.0), 0.5, 1.0)
        state.dirty_parameters = True
        description = f"target_coverage:{state.target_coverage:.3f}"
    elif kind == "planning_method":
        method = str(action.get("value", ""))
        if method not in PLANNING_METHODS:
            return "ignored:planning_method"
        state.planning_method = method
        state.dirty_parameters = True
        description = f"planning_method:{method}"
    elif kind == "safety_margin":
        state.safety_margin_mm = _clamp(action.get("value", 5.0), 0.0, 50.0)
        state.dirty_parameters = True
        description = f"safety_margin:{state.safety_margin_mm:.1f}"
    elif kind == "tracker_n_min":
        state.tracker_n_min = int(_clamp(action.get("value", 4), 3, 12))
        state.dirty_parameters = True
        description = f"tracker_n_min:{state.tracker_n_min}"
    elif kind == "tracker_min_matched":
        state.tracker_min_matched = max(
            1, min(int(_clamp(action.get("value", 4), 1, 10000)), 10000)
        )
        state.dirty_parameters = True
        description = f"tracker_min_matched:{state.tracker_min_matched}"
    elif kind == "occlusion":
        state.occlusion = bool(action.get("value", not state.occlusion))
        state.dirty_parameters = True
        description = f"occlusion:{'on' if state.occlusion else 'off'}"
    elif kind == "view_mode":
        name = str(action.get("name", ""))
        mode = str(action.get("value", ""))
        if name not in state.view_modes or mode not in VIEW_MODES:
            return "ignored:view_mode"
        state.view_modes[name] = mode
        description = f"view_mode:{name}:{mode}"
    elif kind == "detections":
        state.show_detections = bool(action.get("value", not state.show_detections))
        description = f"detections:{'on' if state.show_detections else 'off'}"
    elif kind == "marker_ids":
        state.show_marker_ids = bool(action.get("value", not state.show_marker_ids))
        description = f"marker_ids:{'on' if state.show_marker_ids else 'off'}"
    elif kind == "scan_reason_colors":
        state.scan_reason_colors = bool(
            action.get("value", not state.scan_reason_colors)
        )
        description = (
            f"scan_reason_colors:{'on' if state.scan_reason_colors else 'off'}"
        )
    elif kind == "replay_highlight":
        state.replay_highlight = bool(
            action.get("value", not state.replay_highlight)
        )
        description = (
            f"replay_highlight:{'on' if state.replay_highlight else 'off'}"
        )
    elif kind in ("replay_played_color", "replay_current_color"):
        current_color = getattr(state, kind)
        parsed = _parse_color(action.get("value", current_color), current_color)
        setattr(state, kind, parsed)
        description = f"{kind}:{_color_hex(parsed)}"
    elif kind == "replay_opacity":
        try:
            opacity = float(action.get("value", state.replay_opacity))
        except (TypeError, ValueError):
            opacity = state.replay_opacity
        if not math.isfinite(opacity):
            opacity = state.replay_opacity
        state.replay_opacity = _clamp(opacity, 0.0, 1.0)
        description = f"replay_opacity:{state.replay_opacity:g}"
    elif kind == "scan_zones":
        state.show_scan_zones = bool(
            action.get("value", not state.show_scan_zones)
        )
        description = f"scan_zones:{'on' if state.show_scan_zones else 'off'}"
    elif kind == "select":
        node = str(action.get("name", ""))
        valid = {item[0] for item in SCENE_TREE}
        if node and node not in valid:
            return "ignored:select"
        state.selected = node
        description = f"select:{node or 'none'}"
    elif kind == "tree_visibility":
        node = str(action.get("name", ""))
        layer_by_id = {item[0]: item[2] for item in SCENE_TREE}
        layer = layer_by_id.get(node, "")
        parts = getattr(state, "arm_parts", None)
        if node in ARM_PART_NODES and isinstance(parts, dict) and node in parts:
            # The two arm rows that share the ``arm`` layer own a per-part
            # switch; toggling one used to clear the master layer and hide the
            # whole robot.  Ticking a row while the master layer is off must
            # bring that part back, so the master is re-enabled with it.
            enabled = bool(action.get("value", not parts[node]))
            parts[node] = enabled
            if enabled:
                state.layers["arm"] = True
            description = f"tree_visibility:{node}:{'on' if enabled else 'off'}"
        elif not layer or layer not in state.layers:
            return f"ignored:tree_visibility"
        else:
            enabled = bool(action.get("value", not state.layers[layer]))
            state.layers[layer] = enabled
            description = f"tree_visibility:{node}:{'on' if enabled else 'off'}"
    elif kind == "tree_group":
        # A group row toggles every layer (and arm part switch) below it in
        # one click. ``value`` may be omitted: then the group flips as a whole
        # (all-on -> all-off), which is the behaviour of the tri-state header
        # checkbox.
        group = str(action.get("name", ""))
        layers = tree_group_layers(group)
        if not layers:
            return "ignored:tree_group"
        members = TREE_GROUPS.get(group, ())
        part_nodes = [node for node in members if node in ARM_PART_NODES]
        requested = action.get("value")
        if requested is None:
            enabled = not tree_group_visible(state, group)
        else:
            enabled = bool(requested)
        for layer in layers:
            state.layers[layer] = enabled
        parts = getattr(state, "arm_parts", None)
        if isinstance(parts, dict):
            for node in part_nodes:
                if node in parts:
                    parts[node] = enabled
        description = f"tree_group:{group}:{'on' if enabled else 'off'}"
    elif kind == "urdf":
        state.urdf_path = str(action.get("value", ""))
        state.urdf_link_count = int(action.get("link_count", 0))
        description = f"urdf:{state.urdf_path}"
    elif kind == "part":
        state.part_path = str(action.get("value", ""))
        state.part_triangles = int(action.get("triangles", 0))
        description = f"part:{state.part_path}:{state.part_triangles}"
    elif kind == "joint_limits":
        # A URDF may declare any number of movable joints, not just six.  The
        # limits are the authoritative DOF source: rebuild both vectors to
        # match the parsed joint count, preserving angles by index where the
        # previous configuration was longer and zero-filling new axes.  A
        # length guard here used to silently lock every non-6-axis robot.
        limits = action.get("value") or []
        if not limits:
            return "ignored:joint_limits"
        parsed: List[Tuple[float, float]] = []
        for pair in limits:
            low, high = float(pair[0]), float(pair[1])
            if not (low < high):
                return "ignored:joint_limits"
            parsed.append((low, high))
        previous = list(getattr(state, "joint_angles", []))
        state.joint_limits = parsed
        state.joint_angles = [
            _clamp(previous[index], *pair) if index < len(previous) else 0.0
            for index, pair in enumerate(parsed)
        ]
        # A different DOF invalidates every recorded teach point: replaying a
        # 6-vector into a 7-axis model was accepted by teach_recall and then
        # broke every later joint_vector action (length guard rejects it and the
        # arm silently reverted to the payload frames).
        stale = [point for point in state.teach_points if len(point) != len(parsed)]
        if stale:
            state.teach_points = [
                point for point in state.teach_points if len(point) == len(parsed)
            ]
        # Same reasoning for the hand-built trajectory: a 6-vector replayed
        # into a 7-axis model would feed garbage to the first six axes.
        state.trajectory.drop_dof(len(parsed))
        description = f"joint_limits:updated:{len(parsed)}"
    elif kind == "joint":
        index = int(action.get("index", -1))
        if not (0 <= index < len(state.joint_angles)):
            return "ignored:joint"
        low, high = state.joint_limits[index]
        state.joint_angles[index] = _clamp(action.get("value", 0.0), low, high)
        state.kinematics_mode = "manual"
        description = f"joint:{index + 1}:{state.joint_angles[index]:.4f}"
    elif kind == "joint_vector":
        values = [float(value) for value in (action.get("value") or [])]
        if len(values) != len(state.joint_angles):
            return "ignored:joint_vector"
        state.joint_angles = [
            _clamp(value, *pair) for value, pair in zip(values, state.joint_limits)
        ]
        state.kinematics_mode = str(action.get("mode") or "manual")
        description = "joint_vector:applied"
    elif kind == "joint_home":
        # Zero must be clamped into the effective teach limits: a URDF whose
        # axis starts above 0 (e.g. [0.1, 2.0] rad) would otherwise be driven
        # outside its own envelope, and the slider could never represent it.
        limits = list(state.joint_limits or ())
        state.joint_angles = [
            _clamp(0.0, *limits[i]) if i < len(limits) else 0.0
            for i in range(len(state.joint_angles))
        ]
        state.kinematics_mode = "manual"
        state.ik_status = "已回零"
        description = "joint_home"
    elif kind == "turntable":
        state.turntable_enabled = True
        state.turntable_angle_deg = _clamp(
            action.get("value", 0.0), -TURNTABLE_LIMIT_DEG, TURNTABLE_LIMIT_DEG
        )
        description = f"turntable:{state.turntable_angle_deg:.2f}"
    elif kind == "turntable_toggle":
        state.turntable_enabled = bool(
            action.get("value", not state.turntable_enabled)
        )
        description = f"turntable:{'on' if state.turntable_enabled else 'off'}"
    elif kind == "external_add":
        entry = external_axes.add_object(
            state.external_objects, action.get("object") or {}
        )
        if entry is None:
            return "ignored:external_add"
        if entry.get("parent") and external_axes.find_object(
            state.external_objects, entry["parent"]
        ) is None:
            entry["parent"] = ""
        description = f"external_add:{entry['kind']}:{entry['id']}"
    elif kind == "external_remove":
        object_id = str(action.get("id", "") or "")
        if external_axes.find_object(state.external_objects, object_id) is None:
            return "ignored:external_remove"
        load = state.workpiece_load
        if isinstance(load, Mapping):
            parent = str(load.get("parent", "") or "")
            if parent == object_id or parent in external_axes.descendants(
                state.external_objects, object_id
            ):
                state.workpiece_load = None
        external_axes.remove_object(state.external_objects, object_id)
        description = f"external_remove:{object_id}"
    elif kind == "external_motion":
        object_id = str(action.get("id", "") or "")
        target = external_axes.find_object(state.external_objects, object_id)
        if target is None or target.get("kind") not in external_axes.AXIS_KINDS:
            return "ignored:external_motion"
        try:
            value = float(action.get("value", 0.0))
        except (TypeError, ValueError):
            return "ignored:external_motion"
        if not math.isfinite(value):
            return "ignored:external_motion"
        low = float(target.get("travel_min", 0.0))
        high = float(target.get("travel_max", 0.0))
        target["motion"] = max(low, min(high, value))
        description = f"external_motion:{object_id}:{target['motion']:.2f}"
    elif kind == "external_position":
        object_id = str(action.get("id", "") or "")
        target = external_axes.find_object(state.external_objects, object_id)
        if target is None:
            return "ignored:external_position"
        if "position_mm" in action and action.get("position_mm") is not None:
            try:
                position = [float(value) for value in action.get("position_mm")]
            except (TypeError, ValueError):
                return "ignored:external_position"
            if len(position) != 3 or not all(math.isfinite(v) for v in position):
                return "ignored:external_position"
            target["position_mm"] = position
        if "yaw_deg" in action and action.get("yaw_deg") is not None:
            try:
                yaw = float(action.get("yaw_deg"))
            except (TypeError, ValueError):
                return "ignored:external_position"
            if not math.isfinite(yaw):
                return "ignored:external_position"
            target["yaw_deg"] = yaw
        description = f"external_position:{object_id}"
    elif kind == "external_parent":
        object_id = str(action.get("id", "") or "")
        parent = str(action.get("parent", "") or "")
        if not external_axes.set_parent(state.external_objects, object_id, parent):
            return "ignored:external_parent"
        description = f"external_parent:{object_id}:{parent or 'world'}"
    elif kind == "external_attach_workpiece":
        parent = str(action.get("parent", "") or "")
        if not parent:
            state.workpiece_load = None
            description = "external_attach_workpiece:none"
        else:
            if external_axes.find_object(state.external_objects, parent) is None:
                return "ignored:external_attach_workpiece"
            raw = action.get("local_matrix")
            try:
                matrix = [float(value) for value in (raw or [])]
            except (TypeError, ValueError):
                return "ignored:external_attach_workpiece"
            if len(matrix) != 16 or not all(math.isfinite(v) for v in matrix):
                return "ignored:external_attach_workpiece"
            state.workpiece_load = {"parent": parent, "local_matrix": matrix}
            description = f"external_attach_workpiece:{parent}"
    elif kind == "external_show_axes":
        state.show_external_axes = bool(
            action.get("value", not state.show_external_axes)
        )
        description = (
            f"external_show_axes:{'on' if state.show_external_axes else 'off'}"
        )
    elif kind == "teach_save":
        point = [float(value) for value in state.joint_angles]
        if point in state.teach_points:
            description = "teach_save:duplicate"
        else:
            state.teach_points.append(point)
            description = f"teach_save:{len(state.teach_points)}"
    elif kind == "teach_recall":
        index = int(action.get("index", -1))
        if not (0 <= index < len(state.teach_points)):
            return "ignored:teach_recall"
        limits = getattr(state, "joint_limits", None) or [(-math.pi, math.pi)] * len(state.joint_angles)
        state.joint_angles = [
            _clamp(float(value), *pair)
            for value, pair in zip(state.teach_points[index], limits)
        ]
        state.kinematics_mode = "manual"
        description = f"teach_recall:{index + 1}"
    elif kind == "teach_clear":
        state.teach_points.clear()
        description = "teach_clear"
    elif kind == "ik":
        values = [float(value) for value in (action.get("q") or [])]
        if len(values) != len(state.joint_angles):
            return "ignored:ik"
        state.joint_angles = [
            _clamp(value, *pair) for value, pair in zip(values, state.joint_limits)
        ]
        state.ik_status = str(action.get("status") or "")
        state.kinematics_mode = "manual"
        description = "ik:applied"
    elif kind == "gizmo_mode":
        mode = str(action.get("value", ""))
        if mode not in GIZMO_MODES:
            return "ignored:gizmo_mode"
        state.gizmo_mode = mode
        description = f"gizmo_mode:{mode}"
    elif kind == "gizmo_toggle":
        state.gizmo_enabled = bool(action.get("value", not state.gizmo_enabled))
        description = f"gizmo:{'on' if state.gizmo_enabled else 'off'}"
    elif kind == "gizmo_target":
        target = str(action.get("value", ""))
        if target not in GIZMO_TARGETS:
            return "ignored:gizmo_target"
        state.gizmo_target = target
        description = f"gizmo_target:{target}"
    elif kind == "gizmo_frame":
        frame = str(action.get("value", ""))
        if not frame:
            frame = GIZMO_FRAMES[1] if state.gizmo_frame == GIZMO_FRAMES[0] else GIZMO_FRAMES[0]
        if frame not in GIZMO_FRAMES:
            return "ignored:gizmo_frame"
        state.gizmo_frame = frame
        description = f"gizmo_frame:{frame}"
    elif kind == "object_pose":
        # The tracker pose delta is GUI simulation only (the turntable
        # precedent). The workpiece pose of an *imported* part is baked into
        # the planned mesh by cli._route_studio_part, and the workspace marks
        # the plan dirty for it (studio_gui._apply). A partial update is allowed so a drag
        # can write only the coordinate it solved; a malformed vector is
        # rejected wholesale rather than half-applying a pose.
        name = str(action.get("name", ""))
        if name not in OBJECT_POSE_TARGETS:
            return "ignored:object_pose"
        value = action.get("value")
        if not isinstance(value, Mapping):
            return "ignored:object_pose"
        pose = object_pose(state, name)
        for key in ("position_mm", "rpy_deg"):
            if key not in value:
                continue
            raw = value.get(key)
            try:
                numbers = [float(item) for item in raw]
            except (TypeError, ValueError):
                return "ignored:object_pose"
            if len(numbers) != 3 or not all(math.isfinite(item) for item in numbers):
                return "ignored:object_pose"
            if key == "position_mm":
                pose[key] = [
                    _clamp(item, -10000.0, 10000.0) for item in numbers
                ]
            else:
                # Wrap angles so a long rotate drag cannot accumulate a
                # numerically meaningless 720-degree readout.
                pose[key] = [
                    math.degrees(math.atan2(math.sin(math.radians(item)), math.cos(math.radians(item))))
                    for item in numbers
                ]
        description = f"object_pose:{name}"
    elif kind == "object_pose_reset":
        name = str(action.get("name", ""))
        if name not in OBJECT_POSE_TARGETS:
            return "ignored:object_pose_reset"
        object_pose(state, name).clear()
        object_pose(state, name).update(_empty_object_pose())
        description = f"object_pose_reset:{name}"
    elif kind in ("traj_add", "traj_insert"):
        captured = _capture_trajectory_point(state, action)
        if captured is None:
            return f"ignored:{kind}"
        q, pose = captured
        book = state.trajectory
        if kind == "traj_add":
            index = book.add_point(q, pose)
        else:
            # Insert *after* the selected point: that is what "insert here"
            # means in a sequence editor.  With no selection it appends, so a
            # stray click never silently jumps the new point to the head.
            anchor = action.get("index")
            if anchor is None:
                anchor = (
                    len(book.group().points)
                    if book.active_point < 0
                    else book.active_point + 1
                )
            index = book.insert_point(_as_int(anchor, len(book.group().points)), q, pose)
        description = f"{kind}:{index + 1}/{len(book.group().points)}"
    elif kind == "traj_point":
        book = state.trajectory
        index = _as_int(action.get("index"))
        if not (0 <= index < len(book.group().points)):
            return "ignored:traj_point"
        book.active_point = index
        description = f"traj_point:{index + 1}"
    elif kind == "traj_recall":
        point = state.trajectory.point(
            None if action.get("index") is None else _as_int(action.get("index"))
        )
        if point is None or len(point.q) != len(state.joint_angles):
            return "ignored:traj_recall"
        state.joint_angles = [
            _clamp(value, *pair) for value, pair in zip(point.q, state.joint_limits)
        ]
        state.kinematics_mode = "traj"
        description = "traj_recall:applied"
    elif kind == "traj_remove":
        book = state.trajectory
        index = book.active_point if action.get("index") is None else _as_int(action.get("index"))
        if not book.remove_point(index):
            return "ignored:traj_remove"
        description = f"traj_remove:{len(book.group().points)}"
    elif kind == "traj_clear":
        count = state.trajectory.clear_group()
        description = f"traj_clear:{count}"
    elif kind == "traj_group_new":
        index = state.trajectory.new_group(str(action.get("value") or ""))
        state.trajectory.select_group(index)
        description = f"traj_group_new:{index + 1}"
    elif kind == "traj_group_select":
        book = state.trajectory
        raw = action.get("index")
        if raw is None:
            raw = action.get("value", -1)
        if not book.select_group(_as_int(raw)):
            return "ignored:traj_group_select"
        description = f"traj_group_select:{book.active_group + 1}"
    elif kind == "traj_group_remove":
        book = state.trajectory
        index = book.active_group if action.get("index") is None else _as_int(action.get("index"))
        if not book.remove_group(index):
            return "ignored:traj_group_remove"
        description = f"traj_group_remove:{len(book.groups)}"
    elif kind == "confirm":
        state.dirty_parameters = False
        description = "confirm"
    else:
        return f"ignored:{kind}"
    state.last_action = description
    return description
