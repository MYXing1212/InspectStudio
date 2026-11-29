"""Ribbon-style InspectStudio workspace.

The UI is built with DearPyGui (MIT) and the 3D canvas is an Open3D offscreen
render of the exact geometry the planner used.  This split is deliberate:
Open3D's own ``gui`` module cannot create a visible window in every desktop
session, while its offscreen renderer is reliable; DearPyGui gives us real
tabs, sliders, controls and closable child windows.

This is a viewer, not a second planner.  Planning parameters only become
visible after ``on_replan`` returns a fresh payload; a rejected replan keeps
the currently displayed scene.
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from sim import (  # noqa: E402
    camera_sim,
    preview_transform,
    robot_kinematics,
    scene_builder,
    scene_props,
    sensor_views,
    studio_state,
    urdf_visual,
    visualizer,
)

__all__ = ["run_studio", "studio_available"]

_SCENE_W, _SCENE_H = 960, 600
_PREVIEW_W, _PREVIEW_H = 640, 400
_TAB_TAGS = {
    "规划": "tab_planning",
    "视图": "tab_view",
    "URDF": "tab_urdf",
    "运动学": "tab_kinematics",
    "诊断": "tab_diagnostic",
}
_CENTER = np.array([250.0, -150.0, 350.0])
#: Extensions accepted by the workpiece import dialog.
_PART_EXTENSIONS = (".stl", ".obj", ".ply", ".step", ".stp", ".iges", ".igs")
_NEAR_MM, _FAR_MM = 10.0, 20000.0
#: Pitch limits shared by drag, presets and programmatic set_view(). The range
#: stays strictly inside +-pi/2 so the world-Z projection used for ``up``
#: never degenerates (see :func:`_scene_camera_up`).
_PITCH_LIMIT = 1.4

#: Preview window origins (viewport coordinates). Shared with the mouse
#: routing in pump() so a wheel/drag over a preview never orbits the 3D scene.
_PREVIEW_POSITIONS: Dict[str, List[float]] = {
    "tracker_left": [1740.0, 40.0],
    "tracker_right": [2460.0, 40.0],
    "scanner_camera": [1740.0, 600.0],
    "scanner_pointcloud": [2460.0, 600.0],
}
_PREVIEW_WINDOW_SIZE = (_PREVIEW_W + 20, _PREVIEW_H + 100)
#: The 3D scene child window plus a small padding tolerance. The teach sliders
#: live in the control panel to the right of this region and must never orbit
#: the camera when dragged. The right edge stops at the tree panel's left edge
#: (~858) minus a margin so a drag that starts on the leftmost tree checkbox
#: (x~866) cannot orbit the camera.
_SCENE_REGION = (0.0, 0.0, 850.0, 730.0)


def _preview_window_at(x: float, y: float) -> Optional[str]:
    """Name of the preview window under a viewport point, if any."""
    width, height = _PREVIEW_WINDOW_SIZE
    for name, (left, top) in _PREVIEW_POSITIONS.items():
        if left <= x <= left + width and top <= y <= top + height:
            return name
    return None


def _scene_region_contains(x: float, y: float) -> bool:
    """True when a viewport point belongs to the 3D scene interaction area."""
    left, top, right, bottom = _SCENE_REGION
    return left <= x <= right and top <= y <= bottom

#: Ordered CJK font fallback chain.  DearPyGui's default font has no Chinese
#: glyphs; without an explicit font the whole ribbon renders as tofu boxes.
_CJK_FONT_CANDIDATES = (
    "msyh.ttc",     # Microsoft YaHei (Windows 10/11)
    "msyhbd.ttc",   # Microsoft YaHei bold
    "simhei.ttf",   # SimHei
    "simsun.ttc",   # SimSun
    "Deng.ttf",     # DengXian
)


def _resolve_cjk_font() -> Optional[str]:
    """First existing CJK font from the fallback chain, or None if absent."""
    fonts_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for name in _CJK_FONT_CANDIDATES:
        candidate = fonts_dir / name
        if candidate.is_file():
            return str(candidate)
    return None


def studio_available() -> Tuple[bool, Optional[str]]:
    try:
        import dearpygui.dearpygui  # noqa: F401
        import open3d  # noqa: F401
    except Exception as exc:  # pragma: no cover - install dependent
        return False, f"Studio UI dependency unavailable: {exc}"
    return True, None


def _texture_data(rgb: np.ndarray) -> np.ndarray:
    """Converts an RGB uint8 image into a flattened RGBA float texture."""
    array = np.asarray(rgb, dtype=np.uint8)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    height, width = array.shape[:2]
    rgba = np.ones((height, width, 4), dtype=np.float32)
    rgba[:, :, :3] = array[:, :, :3].astype(np.float32) / 255.0
    return np.ascontiguousarray(rgba).reshape(-1)


def _grid_lineset(o3d: Any, half: float = 1600.0, step: float = 200.0) -> Any:
    """Builds a sparse, low-contrast XY grid.

    Open3D's built-in ``show_ground_plane`` draws a dense high-frequency grid
    that aliases into strong moiré bands at oblique camera angles. A coarse
    fixed-spacing line set keeps the spatial reference without the shimmer.
    """
    coords = np.arange(-half, half + step, step, dtype=float)
    points: List[List[float]] = []
    lines: List[List[int]] = []
    for value in coords:
        points.append([value, -half, 0.0]); points.append([value, half, 0.0])
        lines.append([len(points) - 2, len(points) - 1])
        points.append([-half, value, 0.0]); points.append([half, value, 0.0])
        lines.append([len(points) - 2, len(points) - 1])
    grid = o3d.geometry.LineSet()
    grid.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=float))
    grid.lines = o3d.utility.Vector2iVector(np.asarray(lines, dtype=int))
    grid.paint_uniform_color([0.17, 0.20, 0.26])
    return grid


def _scene_view_direction(yaw: float, pitch: float) -> np.ndarray:
    """Unit vector from the orbit centre towards the eye (world Z-up)."""
    return np.array(
        [
            math.cos(float(yaw)) * math.cos(float(pitch)),
            math.sin(float(yaw)) * math.cos(float(pitch)),
            math.sin(float(pitch)),
        ],
        dtype=float,
    )


def _scene_camera_up(yaw: float, pitch: float) -> np.ndarray:
    """Continuous, non-collinear ``up`` for the offscreen orbit camera.

    The old implementation switched ``up`` between world-Z and world-Y at a
    pitch threshold. The threshold is a hard binary decision, so dragging the
    mouse across it changed the camera roll in a single frame -- a visible
    jump. A linear Z->Y blend is no better: for some yaw/pitch the blended
    vector points *towards* the view axis and makes the lookAt basis worse.

    Here ``up`` is the Gram-Schmidt projection of world-Z onto the plane
    perpendicular to the view axis, i.e. ``normalize(Z - (Z·d) d)``. Within
    the reachable pitch range (``|pitch| <= 1.4 < pi/2``) this is a smooth
    function of yaw and pitch: the projection length is ``cos(pitch) >= 0.17``,
    so it never approaches zero and ``dot(view, up)`` is exactly 0 by
    construction. No threshold, no blend, no discontinuity, no renderer
    rebuild -- the renderer and its scene are untouched by camera motion.

    A world-Y fallback remains for defensive use if a caller ever supplies a
    view axis aligned with world-Z (outside the reachable pitch range).
    """
    direction = _scene_view_direction(yaw, pitch)
    ref = np.array([0.0, 0.0, 1.0])
    up = ref - float(ref @ direction) * direction
    length = float(np.linalg.norm(up))
    if length < 1e-6:
        ref = np.array([0.0, 1.0, 0.0])
        up = ref - float(ref @ direction) * direction
        length = float(np.linalg.norm(up))
    if length < 1e-6:  # pragma: no cover - unreachable within the pitch clamp
        return np.array([0.0, 1.0, 0.0])
    return up / length


class _StudioWorkspace:
    def __init__(
        self,
        payload: Mapping[str, Any],
        on_replan: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]],
        urdf_path: str,
        initial_views: Sequence[str] = (),
    ) -> None:
        import dearpygui.dearpygui as dpg
        import open3d as o3d
        import open3d.visualization.rendering as rendering

        self.dpg = dpg
        self.o3d = o3d
        self.rendering = rendering
        self.payload = dict(payload)
        self.on_replan = on_replan
        self._replans = 0
        self._urdf: Optional[urdf_visual.UrdfRobotVisual] = None
        self._robot_kin: Optional[robot_kinematics.RobotKinematics] = None
        self._yaw = -0.85
        self._pitch = 0.42
        self._distance = 1650.0
        self._playing = False
        self._last_playback_tick = 0.0
        self._kin_demo = False
        self._last_kin_demo_tick = 0.0
        self._scene_dirty = False          # 3D GPU re-render deferred to pump()
        self._previews_dirty = False       # camera previews also run in pump()
        self._pending_part_path: Optional[str] = None
        self._imported_mesh: Optional[Any] = None
        self._imported_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._imported_geometry: Optional[Dict[str, Any]] = None  # vertices/triangles for previews
        self._scene_signature_cache: Optional[Tuple[Any, ...]] = None
        self._joint_slider_rows = 0   # requested teach-pendant slider count
        self._joint_slider_rows_built = -1  # rows currently built in DPG
        self._last_good_scene: Optional[np.ndarray] = None
        self._renderer_rebuilds = 0
        self._center = _CENTER.copy()
        self._drag_mouse: Optional[Tuple[float, float]] = None
        self.view_windows: Dict[str, bool] = {}
        self.texture_tags: Dict[str, str] = {}
        self.frames: Dict[str, camera_sim.ViewFrame] = {}
        self.detections: Dict[str, Any] = {}
        self._drag_pos: Optional[Tuple[float, float]] = None
        # Per-preview view transform lives in the workspace, never in
        # StudioState, so the CLI/JSON payload stays byte-for-byte unchanged.
        self._preview_transform: Dict[str, Dict[str, float]] = {
            name: {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
            for name in studio_state.VIEW_NAMES
        }
        self._wheel_request = 0.0  # deferred wheel delta, resolved in pump()

        stations = len(self.payload.get("station_link_frames") or [])
        self.state = studio_state.StudioState(
            fidelity=str(self.payload.get("fidelity_level") or "mid"),
            sensor=str(self.payload.get("sensor") or studio_state.SENSOR_TYPES[0]),
            station_count=stations,
            station_index=0 if stations else -1,
            urdf_path=urdf_path,
        )
        # Optional initial joint vector (degrees) for kiosk/automated runs.
        joint_env = os.environ.get("INSPECT_STUDIO_Q", "").strip()
        if joint_env:
            try:
                values = [math.radians(float(part)) for part in joint_env.split(",")]
                if len(values) == 6:
                    self.state.joint_angles = values
            except (TypeError, ValueError):
                pass
        if os.environ.get("INSPECT_STUDIO_DEMO", "").strip().lower() in ("1", "true", "yes"):
            self._kin_demo = True
        self.renderer = rendering.OffscreenRenderer(_SCENE_W, _SCENE_H)
        self.scene = self.renderer.scene
        self._build_ui()
        for name in initial_views:
            if name in studio_state.VIEW_NAMES:
                studio_state.apply_action(
                    self.state, {"kind": "view", "name": name, "value": True}
                )
                self.view_windows[name] = True
                self.dpg.configure_item(f"win_{name}", show=True)
                self.dpg.set_value(f"chk_{name}", True)
        if urdf_path:
            self._load_urdf(urdf_path)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _bind_theme(self) -> None:
        """Industrial dark theme with larger hit targets and accent colours.

        Colour/constant names differ slightly between DearPyGui builds, so a
        missing enum must not prevent the workspace from opening.
        """
        dpg = self.dpg
        try:
            with dpg.theme(tag="studio_theme") as theme:
                with dpg.theme_component(dpg.mvAll):
                    dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 10, 8)
                    dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 7, 5)
                    dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 8, 6)
                    dpg.add_theme_style(dpg.mvStyleVar_ItemInnerSpacing, 5, 4)
                    dpg.add_theme_style(dpg.mvStyleVar_GrabMinSize, 13)
                    dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (30, 36, 47, 255))
                    dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered, (40, 48, 62, 255))
                    dpg.add_theme_color(dpg.mvThemeCol_Button, (26, 86, 140, 255))
                    dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (34, 116, 182, 255))
                    dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (44, 146, 220, 255))
                    dpg.add_theme_color(dpg.mvThemeCol_Header, (24, 78, 126, 255))
                    dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered, (32, 106, 168, 255))
                    dpg.add_theme_color(dpg.mvThemeCol_TabActive, (210, 96, 28, 255))
                    dpg.add_theme_color(dpg.mvThemeCol_TabHovered, (232, 118, 42, 255))
                    dpg.add_theme_color(dpg.mvThemeCol_SliderGrab, (240, 138, 44, 255))
                    dpg.add_theme_color(dpg.mvThemeCol_SliderGrabActive, (255, 164, 66, 255))
            dpg.bind_theme(theme)
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _build_ui(self) -> None:
        dpg = self.dpg
        # Chinese labels need an explicit CJK font: DearPyGui's default font
        # has no glyphs for them and silently renders '?' / tofu boxes.  Walk
        # a fallback chain and warn loudly if none is available so a missing
        # font is never a silent degradation.  The size is deliberately
        # generous -- at 18 px the ribbon and slider readouts are unreadable
        # on a scaled desktop.  Override with INSPECT_STUDIO_FONT_SIZE.
        font_path = _resolve_cjk_font()
        font_size = int(os.environ.get("INSPECT_STUDIO_FONT_SIZE", "26"))
        if font_path:
            with dpg.font_registry():
                dpg.add_font(font_path, font_size, tag="studio_cjk_font")
            dpg.bind_font("studio_cjk_font")
        else:  # pragma: no cover - depends on host fonts
            print(
                "[InspectStudio] WARNING: no CJK font found (tried "
                + ", ".join(_CJK_FONT_CANDIDATES)
                + "); Chinese labels may render as boxes. Install a CJK font "
                + "or set WINDIR to a Fonts directory containing one.",
                file=sys.stderr,
            )
        self._bind_theme()
        with dpg.texture_registry(show=False):
            blank = _texture_data(
                np.zeros((_SCENE_H, _SCENE_W, 3), dtype=np.uint8)
            )
            dpg.add_dynamic_texture(
                _SCENE_W, _SCENE_H, default_value=blank, tag="studio_scene_tex"
            )
            for name in studio_state.VIEW_NAMES:
                preview = _texture_data(
                    np.zeros((_PREVIEW_H, _PREVIEW_W, 3), dtype=np.uint8)
                )
                dpg.add_dynamic_texture(
                    _PREVIEW_W, _PREVIEW_H, default_value=preview, tag=f"tex_{name}"
                )

        with dpg.viewport_menu_bar():
            dpg.add_menu_item(label="导入零件…", callback=self._on_import_part)
            dpg.add_menu_item(label="重新规划", callback=self._on_replan_clicked)
            dpg.add_menu_item(label="重置视角", callback=self._on_reset_view)
            with dpg.menu(label="视角预设"):
                dpg.add_menu_item(label="等轴", callback=lambda: self._preset("iso"))
                dpg.add_menu_item(label="顶视", callback=lambda: self._preset("top"))
                dpg.add_menu_item(label="正视", callback=lambda: self._preset("front"))
            dpg.add_menu_item(label="帮助", callback=self._show_help)

        # Handler registries must be created at viewport scope, not inside a
        # window/child-window context, or DPG rejects their children.
        with dpg.handler_registry(tag="studio_scene_handlers"):
            dpg.add_mouse_drag_handler(
                button=dpg.mvMouseButton_Left, callback=self._on_scene_drag
            )
            dpg.add_mouse_release_handler(
                button=dpg.mvMouseButton_Left,
                callback=lambda _s, _d, _u: setattr(self, "_drag_pos", None),
            )
            dpg.add_mouse_wheel_handler(callback=self._on_scene_wheel)

        with dpg.window(label="InspectStudio · Studio", tag="studio_main"):
            with dpg.group(horizontal=True):
                with dpg.child_window(
                    label="3D 场景", width=830, height=700, border=True
                ):
                    dpg.add_text(
                        "工件 / 标志点 / Tracker / 末端 Scanner / 轨迹 / URDF 机械臂"
                        "（左键拖拽旋转 · 滚轮缩放）",
                        wrap=800,
                    )
                    dpg.add_image("studio_scene_tex", width=810, height=506)
                    with dpg.group(horizontal=True):
                        dpg.add_button(label="上一站", callback=lambda: self._apply({"kind": "station", "value": -1}))
                        dpg.add_button(label="下一站", callback=lambda: self._apply({"kind": "station", "value": 1}))
                        dpg.add_button(label="播放 / 暂停", callback=self._toggle_playback)
                    with dpg.group(horizontal=True):
                        dpg.add_button(label="等轴视角", callback=lambda: self._preset("iso"))
                        dpg.add_button(label="顶视", callback=lambda: self._preset("top"))
                        dpg.add_button(label="正视", callback=lambda: self._preset("front"))
                        dpg.add_button(label="导入零件…", callback=self._on_import_part)
                # The scene tree is always on screen, mirroring the permanent
                # workcell panel of an industrial cell viewer.
                self._build_tree_panel(width=330, height=700)
                with dpg.child_window(
                    label="控制面板", width=540, height=700, border=True
                ):
                    with dpg.tab_bar(tag="studio_tabs"):
                        self._build_planning_tab()
                        self._build_view_tab()
                        self._build_urdf_tab()
                        self._build_kinematics_tab()
                        self._build_diagnostic_tab()
            dpg.add_separator()
            dpg.add_text("状态：初始化", tag="studio_status", wrap=1700)

        self._build_preview_windows()
        # Optional deep link used by automation and kiosk setups, e.g.
        # INSPECT_STUDIO_TAB=运动学 opens straight into the teach pendant.
        startup_tab = os.environ.get("INSPECT_STUDIO_TAB", "").strip()
        if startup_tab in _TAB_TAGS:
            dpg.set_value("studio_tabs", _TAB_TAGS[startup_tab])

    def _build_planning_tab(self) -> None:
        dpg = self.dpg
        with dpg.tab(label="规划 / 参数", tag="tab_planning"):
            dpg.add_text("参数改动后按“重新规划并应用”才会生效")
            dpg.add_combo(
                label="保真度档位",
                items=list(studio_state.FIDELITY_LEVELS),
                default_value=self.state.fidelity,
                callback=lambda _s, v: self._apply({"kind": "fidelity", "value": v}),
            )
            dpg.add_combo(
                label="传感器",
                items=list(studio_state.SENSOR_TYPES),
                default_value=self.state.sensor,
                callback=lambda _s, v: self._apply({"kind": "sensor", "value": v}),
            )
            dpg.add_slider_float(
                label="目标覆盖率",
                min_value=0.5,
                max_value=1.0,
                default_value=self.state.target_coverage,
                clamped=True,
                callback=lambda _s, v: self._apply({"kind": "target_coverage", "value": v}),
            )
            dpg.add_input_float(
                label="碰撞安全余量 mm",
                min_value=0.0,
                max_value=50.0,
                default_value=self.state.safety_margin_mm,
                callback=lambda _s, v: self._apply({"kind": "safety_margin", "value": v}),
            )
            dpg.add_input_int(
                label="Tracker N_min",
                min_value=3,
                max_value=12,
                default_value=self.state.tracker_n_min,
                callback=lambda _s, v: self._apply({"kind": "tracker_n_min", "value": v}),
            )
            dpg.add_checkbox(
                label="启用遮挡判据",
                default_value=self.state.occlusion,
                callback=lambda _s, v: self._apply({"kind": "occlusion", "value": v}),
            )
            dpg.add_button(label="重新规划并应用", callback=self._on_replan_clicked, width=200)

    def _build_tree_panel(self, width: int = 330, height: int = 700) -> None:
        """Permanent scene-tree panel (not a tab) with the workpiece importer."""
        dpg = self.dpg
        with dpg.child_window(
            label="场景树", tag="tree_panel", width=width, height=height, border=True
        ):
            dpg.add_text("场景树 · 始终可见", tag="tree_panel_title")
            dpg.add_text("勾选切换可见性 · 点击选中高亮", wrap=width - 24)
            dpg.add_button(label="导入零件…", callback=self._on_import_part, width=width - 24)
            dpg.add_text("零件：未导入", tag="part_path_text", wrap=width - 24)
            dpg.add_separator()
            groups = (
                ("机械臂 (Robot Arm)", (
                    ("arm_base", "基座 / base_link"),
                    ("arm_links", "关节连杆 (6 轴)"),
                    ("arm_tool", "末端工具 / tool0"),
                )),
                ("检测场景 (Scene)", (
                    ("scene_workpiece", "工件 (Workpiece)"),
                    ("scene_markers", "球笼标志点 (Markers)"),
                    ("scene_heatmap", "覆盖率热力图 (Heatmap)"),
                    ("scene_obstacles", "障碍物 (Obstacles)"),
                )),
                ("传感器 (Sensors)", (
                    ("sensor_tracker", "Tracker 双目"),
                    ("sensor_scanner", "末端 3D Scanner"),
                    ("sensor_stations", "测量站点 (Stations)"),
                )),
                ("轨迹 (Trajectory)", (
                    ("path_line", "路径线"),
                )),
                ("参考系 (Reference)", (
                    ("ref_grid", "地面网格"),
                )),
            )
            layer_by_id = {item[0]: item[2] for item in studio_state.SCENE_TREE}
            for group_label, children in groups:
                with dpg.tree_node(label=group_label, default_open=True):
                    for node_id, child_label in children:
                        layer = layer_by_id.get(node_id, "")
                        with dpg.group(horizontal=True):
                            dpg.add_checkbox(
                                tag=f"tree_chk_{node_id}",
                                default_value=self.state.layers.get(layer, True),
                                # DPG's run_callbacks passes (sender, app_data,
                                # user_data) for a 3-parameter callback. A
                                # default arg here would be overwritten by
                                # user_data=None when the widget has none.
                                callback=lambda _s, v, n: self._apply(
                                    {"kind": "tree_visibility", "name": n, "value": v}
                                ),
                                user_data=node_id,
                            )
                            dpg.add_selectable(
                                label=child_label,
                                span_columns=True,
                                tag=f"tree_sel_{node_id}",
                                callback=lambda _s, _v, n: self._on_tree_select(n),
                                user_data=node_id,
                            )
            dpg.add_separator()
            dpg.add_text("选中：未选择", tag="tree_selected_text", wrap=width - 24)
            dpg.add_text(
                "支持 STL / OBJ / PLY / STEP / IGES", wrap=width - 24
            )

        with dpg.file_dialog(
            directory_selector=False,
            show=False,
            callback=self._on_part_selected,
            tag="part_dialog",
            width=760,
            height=480,
        ):
            if hasattr(dpg, "add_file_extension"):
                for extension in _PART_EXTENSIONS:
                    dpg.add_file_extension(extension, color=(120, 200, 255, 255))
                    dpg.add_file_extension(
                        extension.upper(), color=(120, 200, 255, 255)
                    )

    def _on_tree_select(self, node_id: str) -> None:
        self._apply({"kind": "select", "name": node_id})
        label = next(
            (item[1] for item in studio_state.SCENE_TREE if item[0] == node_id),
            node_id,
        )
        self.dpg.set_value("tree_selected_text", f"选中：{label}")
        self._scene_dirty = True  # re-render on the next pump, not in a DPG callback

    def _build_view_tab(self) -> None:
        dpg = self.dpg
        with dpg.tab(label="视图 / 回放", tag="tab_view"):
            dpg.add_text("图层")
            for name, text in (
                ("workpiece", "工件"),
                ("obstacles", "障碍物"),
                ("arm", "机械臂"),
                ("tracker", "Tracker"),
                ("markers", "标志点"),
                ("heatmap", "覆盖热图"),
                ("path", "轨迹"),
                ("stations", "测量站点"),
                ("grid", "地面网格"),
            ):
                dpg.add_checkbox(
                    label=text,
                    tag=f"layer_chk_{name}",
                    default_value=self.state.layers[name],
                    callback=lambda _s, v, layer: self._apply(
                        {"kind": "layer", "name": layer, "value": v}
                    ),
                    user_data=name,
                )
            dpg.add_separator()
            dpg.add_checkbox(
                label="叠加标志点识别 / 双目匹配",
                default_value=self.state.show_detections,
                callback=lambda _s, v: self._apply({"kind": "detections", "value": v}),
            )
            dpg.add_text("传感器预览子窗口（可单独关闭、可切模式）")
            for name, text in (
                ("tracker_left", "Tracker 左目"),
                ("tracker_right", "Tracker 右目"),
                ("scanner_camera", "Scanner 相机"),
                ("scanner_pointcloud", "Scanner 视场点云"),
            ):
                dpg.add_checkbox(
                    label=text,
                    default_value=False,
                    tag=f"chk_{name}",
                    callback=lambda _s, v, view: self._apply(
                        {"kind": "view", "name": view, "value": v}
                    ),
                    user_data=name,
                )

    def _build_urdf_tab(self) -> None:
        dpg = self.dpg
        with dpg.tab(label="URDF 机械臂", tag="tab_urdf"):
            dpg.add_text("正式模型请导入 URDF；演示 URDF 仅为仿真示意几何")
            dpg.add_button(label="导入 URDF 文件…", callback=self._on_import_urdf)
            dpg.add_button(label="加载演示 URDF", callback=self._on_load_demo_urdf)
            dpg.add_text("未加载", tag="urdf_path_text", wrap=490)
            dpg.add_text("link 数：0", tag="urdf_link_text")

        with dpg.file_dialog(
            directory_selector=False,
            show=False,
            callback=self._on_urdf_selected,
            tag="urdf_dialog",
            width=720,
            height=460,
        ):
            if hasattr(dpg, "add_file_extension"):
                dpg.add_file_extension(".urdf", color=(120, 190, 255, 255))

    def _joint_dof(self) -> int:
        """Number of teachable axes for the currently loaded robot."""
        kin = getattr(self, "_robot_kin", None)
        if kin is not None:
            return int(kin.dof)
        return len(self.state.joint_angles) or 6

    def _add_joint_slider_rows(self, parent: Optional[str] = None) -> None:
        """Renders one slider/readout row per movable axis."""
        dpg = self.dpg
        group = dpg.group
        for index in range(self._joint_dof()):
            kwargs: Dict[str, Any] = {
                "horizontal": True,
                "tag": f"kin_joint_row_{index}",
            }
            if parent is not None:
                kwargs["parent"] = parent
            with group(**kwargs):
                dpg.add_text(f"J{index + 1}")
                dpg.add_slider_float(
                    tag=f"kin_joint_{index}",
                    min_value=-180.0,
                    max_value=180.0,
                    default_value=math.degrees(
                        float(self.state.joint_angles[index])
                    ) if index < len(self.state.joint_angles) else 0.0,
                    width=276,
                    format="%.1f",
                    callback=lambda _s, value, idx: self._apply(
                        {
                            "kind": "joint",
                            "index": idx,
                            "value": math.radians(float(value)),
                        }
                    ),
                    # P0: without explicit user_data DPG overwrites idx with
                    # None, int(None) raises and the joint action is silently
                    # swallowed -- the arm never moves.
                    user_data=index,
                )
                dpg.add_text("0.0°", tag=f"kin_angle_{index}")
        self._joint_slider_rows = self._joint_dof()
        self._joint_slider_rows_built = self._joint_dof()

    def _rebuild_joint_sliders(self) -> None:
        """Rebuilds the teach sliders after a URDF changes the robot's DOF.

        Deletes the previous tagged rows and re-creates exactly one row per
        movable axis.  No DPG query or GPU work happens here beyond item
        construction, so it is safe to call from the deferred UI path.
        """
        dpg = self.dpg
        delete = getattr(dpg, "delete_item", None)
        exists = getattr(dpg, "does_item_exist", None)
        for index in range(int(getattr(self, "_joint_slider_rows_built", 0))):
            tag = f"kin_joint_row_{index}"
            if delete is not None and (exists is None or exists(tag)):
                delete(tag)
        if hasattr(dpg, "add_slider_float"):
            self._add_joint_slider_rows(parent="kin_sliders_container")
        else:  # pragma: no cover - minimal fake without a widget tree
            self._joint_slider_rows = self._joint_dof()
            self._joint_slider_rows_built = self._joint_dof()

    def _build_kinematics_tab(self) -> None:
        """Industrial-style teach pendant: live joints, TCP readout and IK."""
        dpg = self.dpg
        with dpg.tab(label="运动学仿真", tag="tab_kinematics"):
            dpg.add_text("实时关节控制 · 关节角以度显示 · 限位内有效", wrap=500)
            dpg.add_text("TCP 位置：—", tag="kin_tcp_pos", wrap=500)
            dpg.add_text("TCP 姿态 RPY：—", tag="kin_tcp_rpy", wrap=500)
            dpg.add_text("状态：手动示教", tag="kin_mode", wrap=500)
            dpg.add_text("IK：—", tag="kin_ik_status", wrap=500)
            dpg.add_separator()
            dpg.add_text("关节轴", tag="kin_joint_header")
            # R2: the slider count follows the loaded robot's DOF. A stable
            # container tag lets _rebuild_joint_sliders replace the rows when
            # a URDF with a different axis count is imported.
            with dpg.group(tag="kin_sliders_container"):
                self._add_joint_slider_rows()
            dpg.add_separator()
            with dpg.group(horizontal=True):
                dpg.add_button(label="回零", callback=self._on_joint_home, width=112)
                dpg.add_button(label="随机位姿", callback=self._on_joint_random, width=122)
                dpg.add_button(label="记录示教点", callback=self._on_teach_save, width=140)
            with dpg.group(horizontal=True):
                dpg.add_button(label="演示运动", callback=self._toggle_kin_demo, width=112)
                dpg.add_text("关节按正弦轨迹循环", tag="kin_demo_hint")
            with dpg.group(horizontal=True):
                dpg.add_combo(tag="kin_teach_combo", items=[], width=206)
                dpg.add_button(label="调用", callback=self._on_teach_recall, width=78)
                dpg.add_button(label="清空", callback=self._on_teach_clear, width=78)
            dpg.add_separator()
            dpg.add_text("笛卡尔 IK 目标（mm / deg）")
            with dpg.group(horizontal=True):
                dpg.add_input_float(label="X", tag="kin_ik_x", default_value=300.0, width=142)
                dpg.add_input_float(label="Y", tag="kin_ik_y", default_value=-200.0, width=142)
                dpg.add_input_float(label="Z", tag="kin_ik_z", default_value=600.0, width=142)
            with dpg.group(horizontal=True):
                dpg.add_input_float(label="R", tag="kin_ik_roll", default_value=0.0, width=142)
                dpg.add_input_float(label="P", tag="kin_ik_pitch", default_value=0.0, width=142)
                dpg.add_input_float(label="Y", tag="kin_ik_yaw", default_value=0.0, width=142)
            dpg.add_button(label="IK 求解并应用", callback=self._on_ik_solve, width=220)
            dpg.add_text("提示：先加载 URDF，再拖动关节滑块观察 3D 实时联动。", wrap=500)

    def _build_diagnostic_tab(self) -> None:
        dpg = self.dpg
        coverage = (self.payload.get("coverage_payload") or {}).get("global_coverage", "—")
        trajectory = self.payload.get("trajectory_payload") or {}
        with dpg.tab(label="诊断", tag="tab_diagnostic"):
            dpg.add_text(f"覆盖率：{coverage}", tag="diag_coverage")
            dpg.add_text(
                f"测量站点：{trajectory.get('measurement_station_count', '—')}",
                tag="diag_stations",
            )
            dpg.add_text(
                f"轨迹有效：{trajectory.get('valid', '—')}", tag="diag_trajectory"
            )
            dpg.add_text("重规划次数：0", tag="diag_replans")
            dpg.add_text("最近操作：—", tag="diag_action")

    def _build_preview_windows(self) -> None:
        dpg = self.dpg
        titles = {
            "tracker_left": "Tracker · 左目",
            "tracker_right": "Tracker · 右目",
            "scanner_camera": "Scanner · 相机",
            "scanner_pointcloud": "Scanner · 视场点云",
        }
        # Keep the previews clear of the permanent tree panel and the ribbon.
        # The same table drives mouse routing in pump().
        for name in studio_state.VIEW_NAMES:
            with dpg.window(
                label=titles[name], tag=f"win_{name}", width=_PREVIEW_W + 20,
                height=_PREVIEW_H + 100, show=False
            ):
                with dpg.group(horizontal=True):
                    dpg.add_text(titles[name])
                    dpg.add_combo(
                        items=list(camera_sim.VIEW_MODES),
                        default_value=self.state.view_modes[name],
                        width=120,
                        tag=f"mode_{name}",
                        callback=lambda _s, v, view: self._on_view_mode(view, v),
                        user_data=name,
                    )
                    dpg.add_button(
                        label="重置",
                        tag=f"reset_{name}",
                        callback=lambda _s, _v, view: self._reset_preview(view),
                        user_data=name,
                        width=70,
                    )
                dpg.add_image(f"tex_{name}", width=_PREVIEW_W, height=_PREVIEW_H)
                dpg.add_text("模式：RGB", tag=f"hud_{name}", wrap=_PREVIEW_W)
            dpg.set_item_pos(f"win_{name}", _PREVIEW_POSITIONS[name])
            self.view_windows[name] = False
        dpg.set_item_pos("studio_main", [20, 20])

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _current_frames(self, payload: Optional[Mapping[str, Any]] = None) -> List[Any]:
        # Teaching mode drives both the 3D arm and the tool-mounted cameras.
        kin = getattr(self, "_robot_kin", None)
        if kin is not None and len(self.state.joint_angles) == kin.dof:
            return [frame.tolist() for frame in kin.link_frames(self.state.joint_angles)]
        source = payload or self.payload
        frames = source.get("station_link_frames") or []
        index = self.state.station_index
        if 0 <= index < len(frames):
            return list(frames[index])
        return list(source.get("link_frames") or [])

    def _set_camera(
        self,
        yaw: Optional[float] = None,
        pitch: Optional[float] = None,
        distance: Optional[float] = None,
    ) -> None:
        if yaw is not None:
            self._yaw = float(yaw)
        if pitch is not None:
            self._pitch = max(-_PITCH_LIMIT, min(_PITCH_LIMIT, float(pitch)))
        if distance is not None:
            self._distance = max(600.0, min(3200.0, float(distance)))
        self._scene_dirty = True

    def _on_reset_view(self) -> None:
        self._preset("iso")

    def _preset(self, name: str) -> None:
        presets = {
            "iso": (-0.85, 0.42, 1650.0),
            "top": (-0.90, 1.35, 1700.0),
            "front": (-math.pi / 2.0, 0.05, 1650.0),
        }
        self._yaw, self._pitch, self._distance = presets.get(name, presets["iso"])
        self.state.last_action = f"view:{name}"
        self._scene_dirty = True

    def _on_scene_drag(self, _sender: Any, _app_data: Any, _user: Any) -> None:
        # Defer both the DPG mouse query and the GPU re-render to pump().
        # A drag callback that runs during viewport teardown must not touch
        # DPG or Open3D -- otherwise it raises the native "thread not adopted"
        # assertion and aborts the process. Here we only stash a request.
        self._drag_mouse = ("drag",)

    def _on_scene_wheel(self, _sender: Any, app_data: Any, _user: Any) -> None:
        """Stash the wheel delta; routing happens in pump() where we may query."""
        try:
            delta = float(app_data)
        except (TypeError, ValueError):
            return
        self._wheel_request = getattr(self, "_wheel_request", 0.0) + delta

    def _pump_wheel(self) -> None:
        """Route a deferred wheel event to the preview under the cursor."""
        delta = getattr(self, "_wheel_request", 0.0)
        self._wheel_request = 0.0
        if not delta:
            return
        x, y = [float(value) for value in self.dpg.get_mouse_pos(local=False)]
        name = _preview_window_at(x, y)
        if name is not None:
            self._zoom_preview(name, delta)
            return
        if not _scene_region_contains(x, y):
            return  # a wheel over the sliders/tree must not change the camera
        self._distance = max(600.0, min(3200.0, self._distance - delta * 80.0))
        self._scene_dirty = True

    def _pump_drag(self) -> None:
        """Resolve a deferred drag request from the main render loop.

        Hit-testing happens here (never in the DPG callback): a drag over a
        sensor preview pans that preview, a drag over the scene orbits it, and
        a drag anywhere else -- notably the teach sliders -- does neither.
        """
        request = getattr(self, "_drag_mouse", None)
        self._drag_mouse = None
        if not request:
            return
        x, y = [float(value) for value in self.dpg.get_mouse_pos(local=False)]
        name = _preview_window_at(x, y)
        if self._drag_pos is not None:
            dx, dy = x - self._drag_pos[0], y - self._drag_pos[1]
            if name is not None:
                self._pan_preview(name, dx, dy)
            elif _scene_region_contains(x, y):
                self._yaw -= dx * 0.006
                self._pitch = max(-_PITCH_LIMIT, min(_PITCH_LIMIT, self._pitch + dy * 0.006))
                self._scene_dirty = True
        self._drag_pos = (x, y)

    def _preview_state(self, name: str) -> Dict[str, float]:
        transforms = getattr(self, "_preview_transform", None)
        if transforms is None:
            transforms = {
                view: {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
                for view in studio_state.VIEW_NAMES
            }
            self._preview_transform = transforms
        return transforms.setdefault(name, {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0})

    def _zoom_preview(self, name: str, delta: float) -> None:
        state = self._preview_state(name)
        factor = 1.1 if delta > 0 else 1.0 / 1.1
        state["zoom"] = max(
            preview_transform.ZOOM_MIN,
            min(preview_transform.ZOOM_MAX, float(state["zoom"]) * factor),
        )
        state["pan_x"], state["pan_y"] = preview_transform.clamp_preview_pan(
            state["zoom"], state["pan_x"], state["pan_y"], _PREVIEW_W, _PREVIEW_H
        )
        self._previews_dirty = True

    def _pan_preview(self, name: str, dx: float, dy: float) -> None:
        state = self._preview_state(name)
        pan_x, pan_y = preview_transform.clamp_preview_pan(
            state["zoom"],
            float(state["pan_x"]) + dx,
            float(state["pan_y"]) + dy,
            _PREVIEW_W,
            _PREVIEW_H,
        )
        state["pan_x"], state["pan_y"] = pan_x, pan_y
        self._previews_dirty = True

    def _reset_preview(self, name: str) -> None:
        """Reset one view to identity; called from a DPG button callback."""
        self._preview_transform[name] = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
        self._previews_dirty = True

    def _add_material(
        self,
        name: str,
        geometry: Any,
        colour: Sequence[float],
        shader: str = "defaultLit",
        *,
        highlight: bool = False,
        line_width: float = 3.0,
        matte: bool = False,
    ) -> None:
        material = self.rendering.MaterialRecord()
        material.shader = shader
        # Every solid mesh in this scene is painted with vertex colours (the
        # planner's own renderer relies on them). Adding a material base colour
        # on top double-multiplies and can wash dark props out to white.
        if shader == "unlitLine":
            material.line_width = line_width
        elif shader == "defaultUnlit":
            # Point clouds (marker layer, coverage heat map) arrive with the
            # "defaultUnlit" shader. This branch used to test for a bare
            # "unlit" that no caller ever passes, so point_size was silently
            # dropped and every point fell through to the lit branch below.
            material.point_size = float(visualizer.POINT_SIZE_PX)
        elif not matte:
            material.base_metallic = 0.35
            material.base_roughness = 0.32
            material.base_clearcoat = 0.25
            material.base_clearcoat_roughness = 0.2
        else:
            material.base_metallic = 0.0
            material.base_roughness = 0.95
            material.base_clearcoat = 0.0
        if highlight:
            material.base_emissive = [0.34, 0.20, 0.06, 1.0]
        self.scene.add_geometry(name, geometry, material)

    def _scene_signature(self) -> Tuple[Any, ...]:
        """Identity of everything ``_populate_scene`` draws.

        A stable signature lets ``render_scene`` skip the expensive
        ``_build_layers`` / ``build_link_meshes`` work on frames where nothing
        changed (e.g. a pure camera drag). The renderer and its scene live for
        the whole GUI session; a black frame never touches the cache.
        """
        layers = frozenset(
            name for name, enabled in self.state.layers.items() if enabled
        )
        imported = self._imported_mesh
        imported_id = id(imported) if imported is not None else 0
        if self._imported_bounds is not None:
            low, high = self._imported_bounds
            bounds_key: Tuple[Any, ...] = (
                tuple(float(v) for v in np.asarray(low).reshape(-1)),
                tuple(float(v) for v in np.asarray(high).reshape(-1)),
            )
        else:
            bounds_key = ()
        urdf_source = (
            getattr(self, "_urdf", None).source
            if getattr(self, "_urdf", None) is not None else ""
        )
        return (
            id(self.payload),
            tuple(float(v) for v in self.state.joint_angles),
            layers,
            self.state.station_index,
            getattr(self.state, "selected", ""),
            imported_id,
            bounds_key,
            urdf_source,
        )

    def _populate_scene(self) -> None:
        """Fills the current Open3D scene with every visible 3D object.

        Geometry is rebuilt only when the scene signature changes, so a
        100-frame camera drag does not re-tessellate the whole workcell every
        frame.  Clearing ``_scene_signature_cache`` (e.g. after a replan)
        forces a fresh rebuild since a tuple != None.
        """
        signature = self._scene_signature()
        if signature == getattr(self, "_scene_signature_cache", None):
            return
        self.scene.clear_geometry()
        # The teaching model owns the displayed arm pose: it uses the standard
        # URDF frame order so every visual link stays attached when a joint
        # moves.  The planner's own frames are only a fallback before a URDF
        # kinematics model is available.
        frames = self._current_frames()
        source = self.payload
        layers, _counts = visualizer._build_layers(
            self.o3d,
            scene_dataset=source.get("scene_dataset") or {},
            coverage_payload=source.get("coverage_payload") or {},
            trajectory_payload=source.get("trajectory_payload") or {},
            marker_visibility=source.get("marker_visibility"),
            link_frames=frames,
        )
        highlight = studio_state.selected_layer(self.state)
        for name, geometry, shader in layers:
            # An imported CAD part replaces the stand-in box from the frozen
            # planning payload; showing both would be a duplicate workpiece.
            if name == "workpiece" and self._imported_mesh is not None:
                continue
            group = _layer_group(name)
            if group and not self.state.layers.get(group, True):
                continue
            self._add_material(
                name,
                geometry,
                (0.8, 0.8, 0.8),
                shader or "defaultLit",
                highlight=bool(highlight and group == highlight and shader == "defaultLit"),
            )
        if self._urdf is not None and self.state.layers.get("arm", True):
            for name, geometry, colour in urdf_visual.build_link_meshes(self.o3d, self._urdf, frames):
                self._add_material(
                    name, geometry, colour, highlight=(highlight == "arm")
                )
        if self._imported_mesh is not None and self.state.layers.get("workpiece", True):
            self._add_material(
                "__imported_part__",
                self._imported_mesh,
                (0.82, 0.84, 0.88),
                highlight=(highlight == "workpiece"),
            )
        # Fixed Tracker bodies at the recorded camera poses.
        cameras = list((source.get("scene_dataset") or {}).get("cameras") or [])
        if cameras and self.state.layers.get("tracker", True):
            for name, geometry, colour in scene_props.build_tracker_props(self.o3d, cameras):
                self._add_material(
                    name, geometry, colour, highlight=(highlight == "tracker")
                )
        # Scanner rides on the last URDF link frame, so it follows the joints.
        if frames and self.state.layers.get("scanner", True):
            focus = self._scene_focus()
            dataset = source.get("scene_dataset") or {}
            cage_kwargs = scene_props.cage_kwargs_from_dataset(dataset)
            for name, geometry, colour, shader in scene_props.build_scanner_prop(
                self.o3d, frames[-1], focus=focus, **cage_kwargs
            ):
                self._add_material(
                    name,
                    geometry,
                    colour,
                    shader,
                    highlight=(highlight == "scanner" and shader == "defaultLit"),
                    line_width=2.0,
                    matte=(shader == "defaultLit"),
                )
        self.scene.set_background([0.09, 0.11, 0.15, 1.0])
        self.scene.set_lighting(
            self.rendering.Open3DScene.LightingProfile.SOFT_SHADOWS,
            np.array([0.45, -0.65, -0.61], dtype=np.float32),
        )
        # Sparse custom grid replaces Open3D's dense ground plane (heavy moiré).
        self.scene.show_ground_plane(False, self.rendering.Scene.GroundPlane.XY)
        if self.state.layers.get("grid", True):
            self._add_material(
                "__grid__", _grid_lineset(self.o3d), (0.17, 0.20, 0.26),
                "unlitLine", line_width=1.0,
            )
        self._scene_signature_cache = signature

    def _scene_focus(self) -> np.ndarray:
        """Workpiece centre used to aim the tool-mounted scanner."""
        if self._imported_bounds is not None:
            low, high = self._imported_bounds
            return (np.asarray(low) + np.asarray(high)) / 2.0
        workpiece = (self.payload.get("scene_dataset") or {}).get("workpiece") or {}
        vertices = np.asarray(workpiece.get("vertices") or [], dtype=float).reshape(-1, 3)
        if len(vertices):
            return np.mean(vertices, axis=0)
        return np.array([280.0, -180.0, 100.0])

    def _set_scene_camera(self) -> None:
        """Aim the offscreen camera with a continuous, non-collinear up axis.

        ``up`` is the world-Z projection onto the plane perpendicular to the
        eye-to-centre axis (see :func:`_scene_camera_up`). Unlike the old
        threshold switch it is a smooth function of yaw and pitch, so dragging
        across a pole never changes roll in a single frame. ``dot(view, up)``
        is zero at every reachable angle, so the lookAt basis stays well
        conditioned and Filament never emits an all-black frame.

        This method only calls ``setup_camera`` on the renderer created in
        ``__init__``. It never replaces or rebuilds the renderer, including on
        black frames or render exceptions (see :meth:`_safe_render`).
        """
        direction = _scene_view_direction(self._yaw, self._pitch)
        eye = self._center + self._distance * direction
        up = _scene_camera_up(self._yaw, self._pitch)
        self.renderer.setup_camera(
            50.0, self._center, eye, up, 1.0, 20000.0
        )

    @staticmethod
    def _blank_frame(rgb: Any) -> bool:
        """Detects the Vulkan/Filament all-black frame that used to stick."""
        array = np.asarray(rgb)
        if array.ndim < 3 or array.size == 0:
            return True
        return float(np.mean(array[:, :, :3])) < 1.5

    def _safe_render(self) -> np.ndarray:
        """Render the current scene. The renderer is never replaced at runtime.

        The offscreen renderer is created once in :meth:`__init__` and lives
        for the whole GUI session. Machine-level reproduction showed that
        *any* runtime destruction of an Open3D 0.20.0 OffscreenRenderer aborts
        this process with a Filament ``destroy`` precondition failure --
        even when the old scene is cleared first (the material merely changes
        from unlitBackground to defaultLit). So there is deliberately no
        rebuild path at all, not even on an exception.

        A black frame is a legitimate result (empty view, extreme pitch,
        transient GPU state): prefer the last-good frame when one exists to
        avoid flicker, otherwise return the frame as-is. A render exception
        falls back the same way, with an all-black array as the last resort.
        ``_renderer_rebuilds`` stays at 0 for diagnostic visibility.
        """
        try:
            raw = self.renderer.render_to_image()
        except Exception:  # pragma: no cover - environmental renderer failure
            raw = None
        rgb: Optional[np.ndarray] = None
        if raw is not None:
            try:
                array = np.asarray(raw)
                rgb = array[:, :, :3].copy() if array.ndim >= 3 else None
            except Exception:  # pragma: no cover - malformed renderer output
                rgb = None
        if rgb is not None and not self._blank_frame(rgb):
            self._last_good_scene = rgb
            return rgb
        if self._last_good_scene is not None:
            return self._last_good_scene
        if rgb is not None:
            return rgb  # a black frame is a legitimate render result
        return np.zeros((_SCENE_H, _SCENE_W, 3), dtype=np.uint8)

    def render_scene(self) -> np.ndarray:
        self._populate_scene()
        self._set_scene_camera()
        rgb = self._safe_render()
        self.dpg.set_value("studio_scene_tex", _texture_data(rgb))
        return rgb

    def _queue_previews(self) -> None:
        """Requests a camera-preview refresh from the main render loop.

        DPG callbacks must never touch the GPU renderer: teardown flushes
        queued callbacks on an unadopted thread.  Deferring here keeps every
        ``render_to_image`` call inside :meth:`pump`.
        """
        self._previews_dirty = True

    def _render_camera_frame(
        self,
        pose: Mapping[str, Any],
        fov_deg: float,
        geometry: Optional[Mapping[str, Any]] = None,
        fringe: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Renders the actual planner scene through one camera pose."""
        rotation = sensor_views.quaternion_to_matrix(
            pose.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
        )
        eye = np.asarray(pose.get("position_mm", [0.0, 0.0, 0.0]), dtype=float).reshape(3)
        forward = -rotation[:, 2]
        up = rotation[:, 1]
        try:
            self.renderer.setup_camera(
                float(fov_deg), eye + forward * 1000.0, eye, up, _NEAR_MM, _FAR_MM
            )
            rendered = np.asarray(self.renderer.render_to_image())[:, :, :3].copy()
            if self._blank_frame(rendered):
                # A bad camera frame must not poison the shared renderer; force
                # the main canvas to rebuild on the next pump iteration.
                self._scene_dirty = True
                raise RuntimeError("blank camera frame")
        except Exception:  # pragma: no cover - environmental renderer failure
            rendered = np.zeros((_SCENE_H, _SCENE_W, 3), dtype=np.uint8)
        rgb = rendered
        from PIL import Image

        resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
        rgb = np.asarray(
            Image.fromarray(rgb).resize((_PREVIEW_W, _PREVIEW_H), resample)
        ).astype(np.uint8)
        geometry = geometry or {}
        depth = camera_sim.depth_from_geometry(
            geometry.get("workpiece") or {},
            geometry.get("markers") or {},
            pose,
            fov_deg,
            _PREVIEW_W,
            _PREVIEW_H,
        )
        if fringe:
            pattern = 0.78 + 0.22 * np.cos(
                2.0 * math.pi * np.arange(_PREVIEW_W) / 18.0
            )
            factor = np.where(depth > 0.0, pattern[None, :], 1.0)
            rgb = np.clip(
                rgb.astype(np.float32) * factor[:, :, None], 0.0, 255.0
            ).astype(np.uint8)
        return rgb, depth

    def _paint_preview(self, name: str) -> None:
        frame = self.frames.get(name)
        if frame is None:
            return
        mode = self.state.view_modes.get(name, "rgb")
        image = camera_sim.apply_view_mode(frame, mode)
        if name.startswith("tracker") and self.state.show_detections and self.detections:
            side = "left" if name == "tracker_left" else "right"
            image = camera_sim.overlay_detections(
                image,
                self.detections.get(side) or [],
                self.detections.get("matched") or [],
                side,
                len(self.detections.get("visible_ids") or []),
                show=True,
            )
        transform = (getattr(self, "_preview_transform", {}) or {}).get(name) or {}
        zoom = float(transform.get("zoom", 1.0))
        pan_x = float(transform.get("pan_x", 0.0))
        pan_y = float(transform.get("pan_y", 0.0))
        zoomed = not preview_transform.is_default_transform(zoom, pan_x, pan_y)
        if zoomed:
            # The transform is applied to the final image (after mode and
            # detection overlays) so every pixel the operator sees is zoomed.
            image = preview_transform.apply_zoom_pan(
                image, zoom, pan_x, pan_y,
                out_w=int(image.shape[1]), out_h=int(image.shape[0]),
            )
        self.dpg.set_value(f"tex_{name}", _texture_data(image))
        detail = ""
        if name.startswith("tracker") and self.detections:
            side = "left" if name == "tracker_left" else "right"
            detail = (
                f" | 检测 {len(self.detections.get(side) or [])}"
                f" | 匹配 {len(self.detections.get('matched') or [])}"
            )
        zoom_text = f" | 缩放 {zoom:.1f}x" if zoomed else ""
        self.dpg.set_value(f"hud_{name}", f"模式 {mode.upper()}{detail}{zoom_text}")

    def _on_view_mode(self, name: str, mode: str) -> None:
        description = studio_state.apply_action(
            self.state, {"kind": "view_mode", "name": name, "value": mode}
        )
        if not description.startswith("ignored"):
            self._paint_preview(name)
        self._refresh_labels()

    @staticmethod
    def _seed_for(name: str, station_index: int) -> int:
        return sum((index + 1) * ord(char) for index, char in enumerate(name)) + (
            station_index + 1
        ) * 7919

    def _preview_workpiece(self) -> Dict[str, Any]:
        """Workpiece geometry consumed by the CPU depth/pointcloud rasteriser.

        R1: once a CAD part is imported it replaces the frozen stand-in box in
        the 3D scene, so the tracker/scanner previews must rasterise the same
        imported triangles instead of the placeholder's.  The dict keeps the
        ``{vertices, triangles, ...}`` contract of ``depth_from_geometry`` and
        ``scanner_pointcloud``.
        """
        dataset = self.payload.get("scene_dataset") or {}
        workpiece = dict(dataset.get("workpiece") or {})
        imported = getattr(self, "_imported_geometry", None)
        if imported is not None:
            # Consumers (depth_from_geometry / scanner_pointcloud) use the
            # ``workpiece.get("vertices") or []`` idiom, which raises on a
            # numpy array's ambiguous truth value. Keep the JSON-like list
            # contract of the frozen payload's workpiece.
            workpiece["vertices"] = np.asarray(imported["vertices"]).tolist()
            workpiece["triangles"] = np.asarray(imported["triangles"]).tolist()
        return workpiece

    def refresh_previews(self) -> None:
        dataset = self.payload.get("scene_dataset") or {}
        markers = dataset.get("markers") or dataset.get("ball_cage") or {}
        cameras = list(dataset.get("cameras") or [])
        workpiece = self._preview_workpiece()
        visibility = self.payload.get("marker_visibility") or {}
        visible_ids = list(visibility.get("visible_ids") or [])
        # R1: aim every camera at the same focus the 3D scene uses (imported
        # part bounds when present), not the placeholder's local mean.
        focus = self._scene_focus()
        frames = self._current_frames()
        tool = sensor_views.station_camera_pose(frames[-1]) if frames else {
            "position_mm": [280.0, -180.0, 900.0],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        }
        scanner_pose = sensor_views.look_at_camera_pose(tool["position_mm"], focus)
        cameras_2d: List[Dict[str, Any]] = []
        for index in range(2):
            source = cameras[index] if index < len(cameras) else {
                "id": f"CAM{index}",
                "position_mm": [250.0 + index * 600.0, 0.0, 1200.0],
                "fov_deg": 60.0,
            }
            camera = dict(source)
            aimed = sensor_views.look_at_camera_pose(
                camera.get("position_mm", [0.0, 0.0, 1200.0]), focus
            )
            camera["quaternion_wxyz"] = aimed["quaternion_wxyz"]
            camera["fov_deg"] = float(camera.get("fov_deg") or 60.0)
            cameras_2d.append(camera)
        self.detections = camera_sim.stereo_detections(
            cameras_2d, markers, visible_ids, _PREVIEW_W, _PREVIEW_H
        )
        for name in studio_state.VIEW_NAMES:
            if not self.view_windows.get(name):
                continue
            if name in ("tracker_left", "tracker_right"):
                camera = cameras_2d[0 if name == "tracker_left" else 1]
                rgb, depth = self._render_camera_frame(
                    camera, camera["fov_deg"], geometry={"workpiece": workpiece, "markers": markers}
                )
                rgb = camera_sim.lens_effects(
                    rgb, self._seed_for(str(camera.get("id", name)), self.state.station_index)
                )
                self.frames[name] = camera_sim.ViewFrame(
                    rgb, pose=camera, fov_deg=camera["fov_deg"], depth_mm=depth, label=name
                )
            elif name == "scanner_camera":
                rgb, depth = self._render_camera_frame(
                    scanner_pose, 55.0,
                    geometry={"workpiece": workpiece, "markers": markers}, fringe=True,
                )
                rgb = camera_sim.lens_effects(
                    rgb, self._seed_for(name, self.state.station_index)
                )
                self.frames[name] = camera_sim.ViewFrame(
                    rgb, pose=scanner_pose, fov_deg=55.0, depth_mm=depth, label=name
                )
            else:
                points, colours = sensor_views.scanner_pointcloud(scanner_pose, workpiece)
                rgb = sensor_views.render_pointcloud_image(
                    points, colours, _PREVIEW_W, _PREVIEW_H, pose=scanner_pose, fov_deg=55.0
                )
                depth = camera_sim.depth_image_from_points(
                    points, scanner_pose, 55.0, _PREVIEW_W, _PREVIEW_H
                )
                self.frames[name] = camera_sim.ViewFrame(
                    rgb, pose=scanner_pose, fov_deg=55.0, depth_mm=depth, label=name
                )
            self._paint_preview(name)

    def refresh(self) -> None:
        self.state.last_action = "init"
        self.render_scene()
        self.refresh_previews()
        self._refresh_labels()
        self._sync_kinematics()

    # ------------------------------------------------------------------
    # State + callbacks
    # ------------------------------------------------------------------
    def _refresh_labels(self) -> None:
        dpg = self.dpg
        coverage = (self.payload.get("coverage_payload") or {}).get("global_coverage", "—")
        trajectory = self.payload.get("trajectory_payload") or {}
        # A-13: no measurement stations yet -> show an em dash, not "0/0".
        station = (
            f"{self.state.station_index + 1}/{self.state.station_count}"
            if self.state.station_count > 0 and self.state.station_index >= 0
            else "—"
        )
        dpg.set_value(
            "studio_status",
            f"覆盖率 {coverage} | 档位 {self.state.fidelity} | "
            f"站点 {station} | "
            f"URDF {self.state.urdf_link_count or '—'} links | "
            f"零件 {Path(self.state.part_path).name or '—'} | "
            f"{'参数待应用' if self.state.dirty_parameters else '已同步'}",
        )
        # A-05: recompute coverage/trajectory validity from the (possibly
        # re-planned) payload instead of leaving static construction-time
        # text behind.
        dpg.set_value("diag_coverage", f"覆盖率：{coverage}")
        dpg.set_value("diag_stations", f"测量站点：{station}")
        dpg.set_value("diag_trajectory", f"轨迹有效：{trajectory.get('valid', '—')}")
        dpg.set_value("diag_replans", f"重规划次数：{self._replans}")
        dpg.set_value("diag_action", f"最近操作：{self.state.last_action}")
        dpg.set_value("urdf_path_text", self.state.urdf_path or "未加载")
        dpg.set_value("urdf_link_text", f"link 数：{self.state.urdf_link_count}")

    def _sync_tree_checks(self) -> None:
        """Keeps the view-tab layer boxes and scene-tree boxes in agreement."""
        dpg = self.dpg
        has_item = getattr(dpg, "does_item_exist", None)
        for layer_name, enabled in self.state.layers.items():
            tag = f"layer_chk_{layer_name}"
            if has_item is None or has_item(tag):
                dpg.set_value(tag, enabled)
        for node_id, _label, layer in studio_state.SCENE_TREE:
            if not layer:
                continue
            tag = f"tree_chk_{node_id}"
            if has_item is None or has_item(tag):
                dpg.set_value(tag, self.state.layers.get(layer, True))

    def _apply(self, action: Mapping[str, Any]) -> None:
        description = studio_state.apply_action(self.state, action)
        kind = action.get("kind")
        kinematics_kinds = (
            "joint_limits", "joint", "joint_vector", "joint_home",
            "teach_save", "teach_recall", "teach_clear", "ik",
        )
        if kind in (
            "layer", "station", "fidelity", "sensor", "tree_visibility",
            "joint_limits", "joint", "joint_vector", "joint_home",
            "teach_recall", "ik",
        ):
            self._scene_dirty = True
            if kind in ("station", "tree_visibility"):
                self._queue_previews()
        if kind in kinematics_kinds:
            # A slider drag already shows the new value; do not fight the user
            # by writing the slider back while it is being dragged.
            self._sync_kinematics(sync_sliders=(kind != "joint"))
            # The tool-mounted scanner and its preview follow every joint.
            self._queue_previews()
        if kind in ("layer", "tree_visibility"):
            self._sync_tree_checks()
        if kind == "view":
            name = str(action.get("name", ""))
            enabled = bool(self.state.views.get(name))
            self.view_windows[name] = enabled
            self.dpg.configure_item(f"win_{name}", show=enabled)
            if enabled:
                self._queue_previews()
        if kind == "detections":
            for name in ("tracker_left", "tracker_right"):
                self._paint_preview(name)
        self._refresh_labels()

    def _toggle_playback(self) -> None:
        self._playing = not self._playing
        self._last_playback_tick = 0.0  # advance on the very next pump
        self.state.last_action = f"playback:{'on' if self._playing else 'off'}"
        self._refresh_labels()

    def _playback_step(self) -> None:
        """Advance one station during playback without touching the 3D GPU scene.

        Playback is driven from :meth:`pump` inside the manual render loop, so
        no DearPyGui ``set_frame_callback`` is ever queued. DPG 2.x cannot
        cancel a queued frame callback and flushes it during viewport teardown;
        a tick running there would touch an unadopted thread and abort the
        process. Driving playback from our own loop removes that queue entirely.

        The 3D scene is refreshed only on explicit user actions (parameter
        change, replan, camera drag); playback repaints the CPU previews only.
        """
        studio_state.apply_action(self.state, {"kind": "station", "value": 1})
        if getattr(self, "_robot_kin", None) is None:
            # A-06: without a URDF teaching model, the 3D arm skeleton is the
            # fallback and follows the station frame. Mark it dirty so the
            # next pump repaints it (with a URDF, joints own the pose already).
            self._scene_dirty = True
        self._queue_previews()
        self._refresh_labels()

    def pump(self) -> None:
        """Called once per frame by the manual render loop.

        Uses a wall-clock interval instead of queued DPG frame callbacks, so
        teardown has no pending callback to flush. The first tick fires
        immediately after playback is enabled; subsequent ticks are spaced by
        ``1 / playback_speed`` seconds (min 4 fps to avoid flooding the CPU
        preview renderer).
        """
        # Resolve deferred camera interaction first. All DPG queries and GPU
        # renders happen here in the main loop, never in a DPG event callback
        # that might be flushed during teardown.
        self._pump_drag()
        self._pump_wheel()
        pending = getattr(self, "_pending_part_path", None)
        if pending:
            self._pending_part_path = None
            self._load_part(pending)
        if getattr(self, "_kin_demo", False):
            self._kin_demo_step()
        if getattr(self, "_scene_dirty", False):
            self._scene_dirty = False
            self.render_scene()
        if getattr(self, "_previews_dirty", False):
            self._previews_dirty = False
            self.refresh_previews()

        if not getattr(self, "_playing", False):
            return
        now = time.monotonic()
        interval = 1.0 / max(0.5, min(8.0, float(self.state.playback_speed)))
        if self._last_playback_tick and (now - self._last_playback_tick) < interval:
            return
        self._last_playback_tick = now
        self._playback_step()

    def dispose(self) -> None:
        """Stop playback and joint demo before dropping the DPG context."""
        self._playing = False
        self._kin_demo = False

    def _on_replan_clicked(self) -> None:
        if self.on_replan is None:
            self.state.last_action = "replan:no-callback"
            self._refresh_labels()
            return
        try:
            replacement = self.on_replan(self.state.to_dict())
        except Exception as exc:  # replan failures must not close the viewer
            replacement = None
            self.state.last_action = f"replan:rejected:{type(exc).__name__}"
        if replacement is None:
            studio_state.apply_action(self.state, {"kind": "confirm"})
            self.state.last_action = "replan:rejected（保留当前场景）"
            self._refresh_labels()
            return
        new_level = replacement.get("fidelity_level")
        if new_level in studio_state.FIDELITY_LEVELS:
            self.state.fidelity = str(new_level)
        self.payload.update(replacement)
        # A replan mutates the payload in place, so its ``id`` (part of the
        # scene signature) is unchanged. Invalidate explicitly to avoid
        # serving stale geometry from the cache.
        self._scene_signature_cache = None
        stations = len(replacement.get("station_link_frames") or [])
        self.state.station_count = stations
        self.state.station_index = 0 if stations else -1
        self._replans += 1
        studio_state.apply_action(self.state, {"kind": "confirm"})
        self.state.last_action = "replan:applied"
        self._scene_dirty = True
        self._queue_previews()
        self._refresh_labels()

    def _on_import_part(self) -> None:
        self.dpg.show_item("part_dialog")

    def _on_part_selected(self, _sender: Any, app_data: Any) -> None:
        # File dialogs run on DPG's callbacks: only stash the path, the actual
        # B-rep triangulation and GPU work happen in pump().
        if isinstance(app_data, dict):
            directory = str(app_data.get("file_path", ""))
            name = str(app_data.get("file_name", ""))
            if directory and name:
                self._pending_part_path = os.path.join(directory, name)
        elif app_data:
            self._pending_part_path = str(app_data)

    def _load_part(self, path: str) -> None:
        """Imports a workpiece using the project's exact B-rep/mesh loader."""
        try:
            data = scene_builder.SceneBuilder().load_mesh(path)
            mesh = visualizer._make_mesh(
                self.o3d, data.vertices, data.triangles, (0.82, 0.84, 0.88)
            )
        except Exception as exc:
            self.state.last_action = f"part:failed:{type(exc).__name__}"
            self.dpg.set_value("part_path_text", f"导入失败：{type(exc).__name__}")
            self._refresh_labels()
            return
        vertices = np.asarray(data.vertices, dtype=float).reshape(-1, 3)
        triangles = np.asarray(data.triangles, dtype=int).reshape(-1, 3)
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        self._imported_mesh = mesh
        self._imported_bounds = (low, high)
        # R1: keep the rasterisable geometry so all four previews (tracker L/R,
        # scanner camera, scanner pointcloud) align on the imported part too.
        self._imported_geometry = {"vertices": vertices, "triangles": triangles}
        # The imported part replaces the stand-in workpiece in every preview.
        self._scene_signature_cache = None
        # The frozen heatmap samples the stand-in box, not the imported CAD
        # part; leaving it on would paint a false rectangle over the part.
        self.state.layers["heatmap"] = False
        # Frame the whole workcell, not just the part: the arm, the fixed
        # Tracker heads and the imported workpiece must all stay in view.
        points = [low, high]
        for frame in self._current_frames():
            points.append(np.asarray(frame, dtype=float)[:3, 3])
        # Tracker heads sit 2 m up; including them would push the camera back
        # so far that the workpiece and the arm become unreadable. Their
        # stands are still in frame at this working distance.
        bounds = np.vstack(points)
        self._center, self._distance = scene_props.fit_camera_to_bounds(
            bounds.min(axis=0), bounds.max(axis=0),
            minimum_mm=1200.0, maximum_mm=2400.0,
        )
        studio_state.apply_action(
            self.state,
            {"kind": "part", "value": path, "triangles": len(data.triangles)},
        )
        self.dpg.set_value(
            "part_path_text",
            f"{os.path.basename(path)} · {len(data.triangles)} 三角面",
        )
        self._scene_dirty = True
        self._queue_previews()
        self._sync_tree_checks()
        self._refresh_labels()

    def _on_import_urdf(self) -> None:
        self.dpg.show_item("urdf_dialog")

    def _on_urdf_selected(self, _sender: Any, app_data: Any) -> None:
        if isinstance(app_data, dict):
            path = str(app_data.get("file_path", ""))
            name = str(app_data.get("file_name", ""))
            if path and name:
                self._load_urdf(os.path.join(path, name))
        elif app_data:
            self._load_urdf(str(app_data))

    def _on_load_demo_urdf(self) -> None:
        self._load_urdf(str(Path(_ROOT) / "configs" / "demo_arm.urdf"))

    def _load_urdf(self, path: str) -> None:
        try:
            robot = urdf_visual.parse_urdf_visual(path)
        except (ValueError, OSError) as exc:
            self.state.last_action = f"urdf:failed:{type(exc).__name__}"
            self._refresh_labels()
            return
        self._urdf = robot
        try:
            self._robot_kin = robot_kinematics.RobotKinematics(robot)
            limits = [
                [joint.lower_rad, joint.upper_rad]
                for joint in self._robot_kin.joints
            ]
            studio_state.apply_action(
                self.state, {"kind": "joint_limits", "value": limits}
            )
        except ValueError:
            # A non-chain URDF can still be rendered; the teach panel stays
            # inactive rather than breaking the workspace.
            self._robot_kin = None
        studio_state.apply_action(
            self.state,
            {"kind": "urdf", "value": path, "link_count": len(robot.links)},
        )
        # R2: a URDF may have a different DOF than the initial six axes, so
        # rebuild the teach sliders to match the new joint vector length.
        self._rebuild_joint_sliders()
        # A new kinematic topology invalidates cached scene geometry.
        self._scene_signature_cache = None
        self._scene_dirty = True
        self._queue_previews()
        self._refresh_labels()
        self._sync_kinematics()

    # ------------------------------------------------------------------
    # Kinematics teaching callbacks
    # ------------------------------------------------------------------
    def _sync_kinematics(self, sync_sliders: bool = True) -> None:
        """Mirrors the joint state into the teach-pendant readouts."""
        dpg = self.dpg
        has_item = getattr(dpg, "does_item_exist", None)
        kin = getattr(self, "_robot_kin", None)
        q = list(getattr(self.state, "joint_angles", []))

        def present(tag: str) -> bool:
            return has_item is None or bool(has_item(tag))

        # R2: mirror every axis, not just the first six (non-6-DOF URDFs).
        for index, value in enumerate(q):
            if present(f"kin_angle_{index}"):
                dpg.set_value(f"kin_angle_{index}", f"{math.degrees(float(value)):.1f}°")
            if sync_sliders and present(f"kin_joint_{index}"):
                dpg.set_value(f"kin_joint_{index}", math.degrees(float(value)))
        mode = getattr(self.state, "kinematics_mode", "manual")
        if present("kin_mode"):
            dpg.set_value("kin_mode", f"状态：{'手动示教' if mode == 'manual' else mode}")
        if present("kin_ik_status"):
            dpg.set_value(
                "kin_ik_status", f"IK：{getattr(self.state, 'ik_status', '') or '—'}"
            )
        if kin is not None and len(q) == kin.dof:
            pose = kin.tcp_pose(q)
            if present("kin_tcp_pos"):
                xyz = pose["position_mm"]
                dpg.set_value(
                    "kin_tcp_pos",
                    f"TCP 位置：{xyz[0]:.1f}, {xyz[1]:.1f}, {xyz[2]:.1f} mm",
                )
            if present("kin_tcp_rpy"):
                rpy = pose["rpy_deg"]
                dpg.set_value(
                    "kin_tcp_rpy",
                    f"TCP 姿态 RPY：{rpy[0]:.1f}°, {rpy[1]:.1f}°, {rpy[2]:.1f}°",
                )
        configure = getattr(dpg, "configure_item", None)
        if configure is not None and present("kin_teach_combo"):
            labels = [
                f"P{index + 1} · "
                + ", ".join(f"{math.degrees(value):.0f}" for value in point[:3])
                + "°"
                for index, point in enumerate(getattr(self.state, "teach_points", []))
            ]
            configure("kin_teach_combo", items=labels)

    def _toggle_kin_demo(self) -> None:
        self._kin_demo = not getattr(self, "_kin_demo", False)
        hint = "演示运动中 · 再次点击停止" if self._kin_demo else "关节按正弦轨迹循环"
        if getattr(self.dpg, "set_value", None):
            self.dpg.set_value("kin_demo_hint", hint)
        self.state.last_action = f"kin_demo:{'on' if self._kin_demo else 'off'}"
        self._refresh_labels()

    def _kin_demo_step(self) -> None:
        """Advance one smooth joint-space demo frame from the main loop."""
        kin = getattr(self, "_robot_kin", None)
        if kin is None:
            self._kin_demo = False
            return
        now = time.monotonic()
        last = getattr(self, "_last_kin_demo_tick", 0.0)
        if last and (now - last) < 0.04:
            return
        self._last_kin_demo_tick = now
        low, high = kin.lower_limits, kin.upper_limits
        amplitude = np.minimum(1.2, (high - low) * 0.35)
        centre = (low + high) * 0.5
        q = centre + amplitude * np.sin(
            now * 0.9 + np.arange(kin.dof, dtype=float) * 0.85
        )
        self._apply(
            {"kind": "joint_vector", "value": list(q), "mode": "demo"}
        )

    def _on_joint_home(self) -> None:
        self._apply({"kind": "joint_home"})

    def _on_joint_random(self) -> None:
        kin = getattr(self, "_robot_kin", None)
        if kin is None:
            self.state.last_action = "joint_random:no-urdf"
            self._refresh_labels()
            return
        self._apply(
            {"kind": "joint_vector", "value": list(kin.random_configuration())}
        )

    def _on_teach_save(self) -> None:
        self._apply({"kind": "teach_save"})

    def _on_teach_recall(self) -> None:
        dpg = self.dpg
        index = 0
        get_value = getattr(dpg, "get_value", None)
        if get_value is not None:
            try:
                label = get_value("kin_teach_combo")
                if isinstance(label, str) and label.startswith("P"):
                    index = int(label[1:].split(" ", 1)[0]) - 1
            except (TypeError, ValueError):
                index = 0
        self._apply({"kind": "teach_recall", "index": index})

    def _on_teach_clear(self) -> None:
        self._apply({"kind": "teach_clear"})

    def _on_ik_solve(self) -> None:
        dpg = self.dpg
        kin = getattr(self, "_robot_kin", None)
        if kin is None:
            self.state.ik_status = "未加载 URDF，无法求解 IK"
            self._sync_kinematics(sync_sliders=False)
            self._refresh_labels()
            return
        get_value = getattr(dpg, "get_value", None)
        if get_value is None:  # pragma: no cover - real DPG always provides it
            return

        def read(tag: str, default: float) -> float:
            try:
                return float(get_value(tag))
            except (TypeError, ValueError):
                return default

        xyz = [
            read(f"kin_ik_{axis}", default)
            for axis, default in zip("xyz", (300.0, -200.0, 600.0))
        ]
        rpy_deg = [read(f"kin_ik_{axis}", 0.0) for axis in ("roll", "pitch", "yaw")]
        result = kin.inverse_kinematics(
            xyz,
            [math.radians(value) for value in rpy_deg],
            seed=self.state.joint_angles,
        )
        if result.success:
            status = (
                f"收敛 · 误差 {result.position_error_mm:.2f} mm / "
                f"{math.degrees(result.rotation_error_rad):.2f}°"
            )
        else:
            status = (
                f"未收敛 · 误差 {result.position_error_mm:.1f} mm"
                "（目标可能超出工作空间）"
            )
        self._apply({"kind": "ik", "q": list(result.q), "status": status})

    def _show_help(self) -> None:
        self.state.last_action = (
            "页签切换 / 参数调节 / 预览子窗口开关 / 站点回放 / URDF 导入"
        )
        self._refresh_labels()

    def snapshot(self) -> Dict[str, Any]:
        return {
            "status": "rendered",
            "interaction": self.state.to_dict(),
            "views_open": sorted(name for name, shown in self.view_windows.items() if shown),
            "urdf_links": self.state.urdf_link_count,
            "replans": self._replans,
        }


def _layer_group(name: str) -> str:
    if name.startswith("workpiece"):
        return "workpiece"
    if name.startswith("obstacle"):
        return "obstacles"
    if name.startswith("tracker"):
        return "tracker"
    if name.startswith("scanner"):
        return "scanner"
    if name.startswith("marker"):
        return "markers"
    if name.startswith("heatmap"):
        return "heatmap"
    if name.startswith("station"):
        return "stations"
    if name.startswith("urdf:") or name.startswith("arm_"):
        return "arm"
    if name.startswith("path") or name.startswith("collision"):
        return "path"
    return ""


def run_studio(
    payload: Mapping[str, Any],
    on_replan: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
    urdf_path: str = "",
    initial_views: Sequence[str] = (),
    part_path: str = "",
) -> Dict[str, Any]:
    """Opens the ribbon workspace and blocks until the viewport is closed."""
    available, reason = studio_available()
    if not available:
        return {"status": "unavailable", "reason": reason}
    import dearpygui.dearpygui as dpg

    dpg.create_context()
    workspace: Optional[_StudioWorkspace] = None
    try:
        workspace = _StudioWorkspace(payload, on_replan, urdf_path, initial_views)
        if part_path:
            # Called from the main flow (not a DPG event callback), so the
            # B-rep triangulation and GPU upload happen on the render thread.
            workspace._load_part(str(part_path))
        # A-14: the right preview column starts at x=2460 and is 660 px wide
        # (right edge 3120); a 2920 px viewport clipped it. Keep the default
        # viewport wider than the widest docked preview window.
        dpg.create_viewport(
            title="InspectStudio Studio", width=3200, height=1200, resizable=True
        )
        dpg.setup_dearpygui()
        dpg.show_viewport()
        workspace.refresh()
        # Optional PNG dump of the actual 3D canvas, useful for headless CI
        # verification when the desktop framebuffer cannot be captured.
        snapshot = os.environ.get("INSPECT_STUDIO_SNAPSHOT", "").strip()
        if snapshot:
            try:
                from PIL import Image

                Image.fromarray(workspace.render_scene()).save(snapshot)
            except Exception:
                pass
        # Drive the GUI with our own render loop instead of start_dearpygui().
        # Playback advances in workspace.pump() using a wall-clock interval, so
        # no set_frame_callback is ever queued. DPG 2.x flushes queued frame
        # callbacks during viewport teardown and a tick firing there touches an
        # unadopted thread -> native abort (getState "thread not adopted").
        while dpg.is_dearpygui_running():
            workspace.pump()
            dpg.render_dearpygui_frame()
        return workspace.snapshot()
    except Exception as exc:  # pragma: no cover - depends on display driver
        import traceback

        return {
            "status": "degraded",
            "reason": f"studio workspace unavailable ({type(exc).__name__}: {exc})\n"
            + traceback.format_exc(limit=6),
        }
    finally:
        # Stop the playback tick chain before destroying the context; a queued
        # tick firing during teardown raises DPG's "thread not adopted" assert.
        if workspace is not None:
            workspace.dispose()
        dpg.destroy_context()
