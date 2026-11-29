"""Pure state model for the InspectStudio ribbon workspace.

The GUI in :mod:`sim.studio_gui` only mirrors this state; all transitions live
here so they are testable without a display.  No planning decision is ever
made in this module: changing a parameter only records an intent until the
owner re-plans and confirms it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from sim.camera_sim import VIEW_MODES

__all__ = [
    "FIDELITY_LEVELS",
    "SENSOR_TYPES",
    "RIBBON_TABS",
    "VIEW_NAMES",
    "SCENE_TREE",
    "StudioState",
    "apply_action",
    "selected_layer",
]

#: Scene-tree node catalogue: (node id, human label, controlling layer or "").
#: Children with a layer id drive visibility; structural groups have "".
#: Kept here (pure data) so the tree can be validated without a GUI.
SCENE_TREE: Tuple[Tuple[str, str, str], ...] = (
    ("root_arm", "机械臂 (Robot Arm)", ""),
    ("arm_base", "基座 / base_link", "arm"),
    ("arm_links", "关节连杆 (6 轴)", "arm"),
    ("arm_tool", "末端工具 / tool0", "arm"),
    ("root_scene", "检测场景 (Scene)", ""),
    ("scene_workpiece", "工件 (Workpiece)", "workpiece"),
    ("scene_markers", "球笼标志点 (Markers)", "markers"),
    ("scene_heatmap", "覆盖率热力图 (Heatmap)", "heatmap"),
    ("scene_obstacles", "障碍物 (Obstacles)", "obstacles"),
    ("root_sensors", "传感器 (Sensors)", ""),
    ("sensor_tracker", "Tracker 双目", "tracker"),
    ("sensor_stations", "测量站点 (Stations)", "stations"),
    ("root_path", "轨迹 (Trajectory)", ""),
    ("path_line", "路径线", "path"),
    ("root_ref", "参考系 (Reference)", ""),
    ("ref_grid", "地面网格", "grid"),
)

FIDELITY_LEVELS: Tuple[str, ...] = ("low", "mid", "high")
SENSOR_TYPES: Tuple[str, ...] = (
    "area_structured_light",
    "multi_line_structured_light",
)
RIBBON_TABS: Tuple[str, ...] = ("规划", "视图", "场景树", "URDF", "诊断")
VIEW_NAMES: Tuple[str, ...] = (
    "tracker_left",
    "tracker_right",
    "scanner_camera",
    "scanner_pointcloud",
)

_LAYER_NAMES: Tuple[str, ...] = (
    "workpiece",
    "obstacles",
    "arm",
    "tracker",
    "markers",
    "heatmap",
    "path",
    "stations",
    "grid",
)


@dataclass
class StudioState:
    """Everything the ribbon can change during one viewing session."""

    fidelity: str = "mid"
    sensor: str = SENSOR_TYPES[0]
    target_coverage: float = 1.0
    safety_margin_mm: float = 5.0
    tracker_n_min: int = 4
    occlusion: bool = True
    playback_speed: float = 1.0
    station_index: int = -1
    station_count: int = 0
    urdf_path: str = ""
    urdf_link_count: int = 0
    active_tab: str = RIBBON_TABS[0]
    layers: Dict[str, bool] = field(
        default_factory=lambda: {name: True for name in _LAYER_NAMES}
    )
    views: Dict[str, bool] = field(
        default_factory=lambda: {name: False for name in VIEW_NAMES}
    )
    view_modes: Dict[str, str] = field(
        default_factory=lambda: {name: "rgb" for name in VIEW_NAMES}
    )
    show_detections: bool = True
    selected: str = ""
    last_action: str = ""
    dirty_parameters: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """JSON-friendly snapshot used by CLI reports and tests."""
        return {
            "fidelity": self.fidelity,
            "sensor": self.sensor,
            "target_coverage": self.target_coverage,
            "safety_margin_mm": self.safety_margin_mm,
            "tracker_n_min": self.tracker_n_min,
            "occlusion": self.occlusion,
            "playback_speed": self.playback_speed,
            "station_index": self.station_index,
            "station_count": self.station_count,
            "urdf_path": self.urdf_path,
            "urdf_link_count": self.urdf_link_count,
            "active_tab": self.active_tab,
            "layers": dict(self.layers),
            "views": dict(self.views),
            "view_modes": dict(self.view_modes),
            "show_detections": self.show_detections,
            "selected": self.selected,
            "last_action": self.last_action,
            "dirty_parameters": self.dirty_parameters,
        }


def selected_layer(state: "StudioState") -> str:
    """Returns the scene layer a tree selection highlights, or "" for none."""
    for node_id, _label, layer in SCENE_TREE:
        if node_id == state.selected:
            return layer
    return ""


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def apply_action(state: StudioState, action: Mapping[str, Any]) -> str:
    """Applies one ribbon action and returns a stable description of it.

    Supported actions (``kind`` key): ``tab``, ``layer``, ``view``,
    ``station``, ``playback_speed``, ``fidelity``, ``sensor``,
    ``target_coverage``, ``safety_margin``, ``tracker_n_min``,
    ``occlusion``, ``urdf``, ``view_mode``, ``detections``, ``select``,
    ``tree_visibility``, ``confirm``.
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
    elif kind == "safety_margin":
        state.safety_margin_mm = _clamp(action.get("value", 5.0), 0.0, 50.0)
        state.dirty_parameters = True
        description = f"safety_margin:{state.safety_margin_mm:.1f}"
    elif kind == "tracker_n_min":
        state.tracker_n_min = int(_clamp(action.get("value", 4), 3, 12))
        state.dirty_parameters = True
        description = f"tracker_n_min:{state.tracker_n_min}"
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
        if not layer or layer not in state.layers:
            return f"ignored:tree_visibility"
        enabled = bool(action.get("value", not state.layers[layer]))
        state.layers[layer] = enabled
        description = f"tree_visibility:{node}:{'on' if enabled else 'off'}"
    elif kind == "urdf":
        state.urdf_path = str(action.get("value", ""))
        state.urdf_link_count = int(action.get("link_count", 0))
        description = f"urdf:{state.urdf_path}"
    elif kind == "confirm":
        state.dirty_parameters = False
        description = "confirm"
    else:
        return f"ignored:{kind}"
    state.last_action = description
    return description
