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
    robot_kinematics,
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
    "场景树": "tab_tree",
    "URDF": "tab_urdf",
    "运动学": "tab_kinematics",
    "诊断": "tab_diagnostic",
}
_CENTER = np.array([250.0, -150.0, 350.0])
_NEAR_MM, _FAR_MM = 10.0, 20000.0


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
        self._drag_mouse: Optional[Tuple[float, float]] = None
        self.view_windows: Dict[str, bool] = {}
        self.texture_tags: Dict[str, str] = {}
        self.frames: Dict[str, camera_sim.ViewFrame] = {}
        self.detections: Dict[str, Any] = {}
        self._drag_pos: Optional[Tuple[float, float]] = None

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
        # has no glyphs for them and silently renders '?' instead.  The size
        # is deliberately generous -- at 18 px the ribbon and slider readouts
        # are unreadable on a scaled desktop.  Override with
        # INSPECT_STUDIO_FONT_SIZE if the display needs a different size.
        font_path = str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc")
        font_size = int(os.environ.get("INSPECT_STUDIO_FONT_SIZE", "26"))
        if Path(font_path).is_file():
            with dpg.font_registry():
                dpg.add_font(font_path, font_size, tag="studio_cjk_font")
            dpg.bind_font("studio_cjk_font")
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
                    label="3D 场景", width=900, height=660, border=True
                ):
                    dpg.add_text("工件 / 标志点 / Tracker / 轨迹 / URDF 机械臂（左键拖拽旋转 · 滚轮缩放）")
                    dpg.add_image("studio_scene_tex", width=870, height=580)
                    with dpg.group(horizontal=True):
                        dpg.add_button(label="◀ 上一站", callback=lambda: self._apply({"kind": "station", "value": -1}))
                        dpg.add_button(label="下一站 ▶", callback=lambda: self._apply({"kind": "station", "value": 1}))
                        dpg.add_button(label="播放 / 暂停", callback=self._toggle_playback)
                        dpg.add_button(label="等轴视角", callback=lambda: self._preset("iso"))
                        dpg.add_button(label="顶视", callback=lambda: self._preset("top"))
                        dpg.add_button(label="正视", callback=lambda: self._preset("front"))
                with dpg.child_window(
                    label="控制面板", width=540, height=660, border=True
                ):
                    with dpg.tab_bar(tag="studio_tabs"):
                        self._build_planning_tab()
                        self._build_view_tab()
                        self._build_tree_tab()
                        self._build_urdf_tab()
                        self._build_kinematics_tab()
                        self._build_diagnostic_tab()
            dpg.add_separator()
            dpg.add_text("状态：初始化", tag="studio_status", wrap=1420)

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

    def _build_tree_tab(self) -> None:
        """Hierarchical scene tree mirroring InspectPlanner's SceneTree."""
        dpg = self.dpg
        with dpg.tab(label="场景树", tag="tab_tree"):
            dpg.add_text("场景对象 · 勾选控制可见性 · 点击选中高亮")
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
                                callback=lambda _s, v, n=node_id: self._apply(
                                    {"kind": "tree_visibility", "name": n, "value": v}
                                ),
                            )
                            dpg.add_selectable(
                                label=child_label,
                                span_columns=True,
                                tag=f"tree_sel_{node_id}",
                                callback=lambda n=node_id: self._on_tree_select(n),
                            )
            dpg.add_separator()
            dpg.add_text("选中：未选择", tag="tree_selected_text", wrap=480)
            dpg.add_text("可见性勾选会同步到「视图」页签图层", wrap=480)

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
                    callback=lambda _s, v, layer=name: self._apply(
                        {"kind": "layer", "name": layer, "value": v}
                    ),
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
                    callback=lambda _s, v, view=name: self._apply(
                        {"kind": "view", "name": view, "value": v}
                    ),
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
            for index in range(6):
                with dpg.group(horizontal=True):
                    dpg.add_text(f"J{index + 1}")
                    dpg.add_slider_float(
                        tag=f"kin_joint_{index}",
                        min_value=-180.0,
                        max_value=180.0,
                        default_value=0.0,
                        width=276,
                        format="%.1f",
                        callback=lambda _s, value, idx=index: self._apply(
                            {
                                "kind": "joint",
                                "index": idx,
                                "value": math.radians(float(value)),
                            }
                        ),
                    )
                    dpg.add_text("0.0°", tag=f"kin_angle_{index}")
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
            dpg.add_text(f"覆盖率：{coverage}")
            dpg.add_text(
                f"测量站点：{trajectory.get('measurement_station_count', '—')}",
                tag="diag_stations",
            )
            dpg.add_text(f"轨迹有效：{trajectory.get('valid', '—')}")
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
        positions = {
            "tracker_left": [1520, 40],
            "tracker_right": [2200, 40],
            "scanner_camera": [1520, 600],
            "scanner_pointcloud": [2200, 600],
        }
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
                        callback=lambda _s, v, view=name: self._on_view_mode(view, v),
                    )
                dpg.add_image(f"tex_{name}", width=_PREVIEW_W, height=_PREVIEW_H)
                dpg.add_text("模式：RGB", tag=f"hud_{name}", wrap=_PREVIEW_W)
            dpg.set_item_pos(f"win_{name}", positions[name])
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
            self._pitch = max(-1.4, min(1.4, float(pitch)))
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
        try:
            delta = float(app_data)
        except (TypeError, ValueError):
            return
        self._distance = max(600.0, min(3200.0, self._distance - delta * 80.0))
        self._scene_dirty = True  # re-render on the next pump, not in the callback

    def _pump_drag(self) -> None:
        """Resolve a deferred drag request from the main render loop."""
        request = getattr(self, "_drag_mouse", None)
        self._drag_mouse = None
        if not request:
            return
        x, y = [float(value) for value in self.dpg.get_mouse_pos(local=False)]
        if self._drag_pos is not None:
            dx, dy = x - self._drag_pos[0], y - self._drag_pos[1]
            self._yaw -= dx * 0.006
            self._pitch = max(-1.4, min(1.4, self._pitch + dy * 0.006))
            self._scene_dirty = True
        self._drag_pos = (x, y)

    def render_scene(self) -> np.ndarray:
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
            group = _layer_group(name)
            if group and not self.state.layers.get(group, True):
                continue
            material = self.rendering.MaterialRecord()
            material.shader = shader or "defaultLit"
            if shader == "unlitLine":
                material.line_width = 3.0
            elif shader == "unlit":
                material.point_size = float(visualizer.POINT_SIZE_PX)
            if highlight and group == highlight and shader == "defaultLit":
                material.base_emissive = [0.30, 0.34, 0.40, 1.0]
            self.scene.add_geometry(name, geometry, material)
        if self._urdf is not None and self.state.layers.get("arm", True):
            arm_highlight = highlight == "arm"
            for name, geometry, colour in urdf_visual.build_link_meshes(self.o3d, self._urdf, frames):
                material = self.rendering.MaterialRecord()
                material.shader = "defaultLit"
                material.base_color = [float(colour[0]), float(colour[1]), float(colour[2]), 1.0]
                material.base_metallic = 0.35
                material.base_roughness = 0.32
                material.base_clearcoat = 0.25
                material.base_clearcoat_roughness = 0.2
                if arm_highlight:
                    material.base_emissive = [0.34, 0.18, 0.04, 1.0]
                self.scene.add_geometry(name, geometry, material)
        self.scene.set_background([0.09, 0.11, 0.15, 1.0])
        self.scene.set_lighting(
            self.rendering.Open3DScene.LightingProfile.SOFT_SHADOWS,
            np.array([0.45, -0.65, -0.61], dtype=np.float32),
        )
        # Sparse custom grid replaces Open3D's dense ground plane (heavy moiré).
        self.scene.show_ground_plane(False, self.rendering.Scene.GroundPlane.XY)
        if self.state.layers.get("grid", True):
            grid_material = self.rendering.MaterialRecord()
            grid_material.shader = "unlitLine"
            grid_material.line_width = 1.0
            self.scene.add_geometry("__grid__", _grid_lineset(self.o3d), grid_material)
        eye = _CENTER + self._distance * np.array(
            [
                math.cos(self._yaw) * math.cos(self._pitch),
                math.sin(self._yaw) * math.cos(self._pitch),
                math.sin(self._pitch),
            ]
        )
        self.renderer.setup_camera(50.0, _CENTER, eye, [0.0, 0.0, 1.0], 1.0, 20000.0)
        image = self.renderer.render_to_image()
        rgb = np.asarray(image)[:, :, :3].copy()
        self.dpg.set_value("studio_scene_tex", _texture_data(rgb))
        return rgb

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
        self.renderer.setup_camera(
            float(fov_deg), eye + forward * 1000.0, eye, up, _NEAR_MM, _FAR_MM
        )
        rgb = np.asarray(self.renderer.render_to_image())[:, :, :3].copy()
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
        self.dpg.set_value(f"tex_{name}", _texture_data(image))
        detail = ""
        if name.startswith("tracker") and self.detections:
            side = "left" if name == "tracker_left" else "right"
            detail = (
                f" | 检测 {len(self.detections.get(side) or [])}"
                f" | 匹配 {len(self.detections.get('matched') or [])}"
            )
        self.dpg.set_value(f"hud_{name}", f"模式 {mode.upper()}{detail}")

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

    def refresh_previews(self) -> None:
        dataset = self.payload.get("scene_dataset") or {}
        markers = dataset.get("markers") or dataset.get("ball_cage") or {}
        cameras = list(dataset.get("cameras") or [])
        workpiece = dataset.get("workpiece") or {}
        visibility = self.payload.get("marker_visibility") or {}
        visible_ids = list(visibility.get("visible_ids") or [])
        vertices = np.asarray(workpiece.get("vertices") or [], dtype=float).reshape(-1, 3)
        focus = np.mean(vertices, axis=0) if len(vertices) else np.array([280.0, -180.0, 100.0])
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
        dpg.set_value(
            "studio_status",
            f"覆盖率 {coverage} | 档位 {self.state.fidelity} | "
            f"站点 {self.state.station_index + 1}/{self.state.station_count} | "
            f"URDF {self.state.urdf_link_count or '—'} links | "
            f"{'参数待应用' if self.state.dirty_parameters else '已同步'}",
        )
        dpg.set_value(
            "diag_stations",
            f"测量站点：{self.state.station_index + 1}/{self.state.station_count}",
        )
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
                self.refresh_previews()
        if kind in kinematics_kinds:
            # A slider drag already shows the new value; do not fight the user
            # by writing the slider back while it is being dragged.
            self._sync_kinematics(sync_sliders=(kind != "joint"))
        if kind in ("layer", "tree_visibility"):
            self._sync_tree_checks()
        if kind == "view":
            name = str(action.get("name", ""))
            enabled = bool(self.state.views.get(name))
            self.view_windows[name] = enabled
            self.dpg.configure_item(f"win_{name}", show=enabled)
            if enabled:
                self.refresh_previews()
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
        self.refresh_previews()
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
        if getattr(self, "_kin_demo", False):
            self._kin_demo_step()
        if getattr(self, "_scene_dirty", False):
            self._scene_dirty = False
            self.render_scene()

        if not self._playing:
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
        stations = len(replacement.get("station_link_frames") or [])
        self.state.station_count = stations
        self.state.station_index = 0 if stations else -1
        self._replans += 1
        studio_state.apply_action(self.state, {"kind": "confirm"})
        self.state.last_action = "replan:applied"
        self._scene_dirty = True
        self.refresh_previews()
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
        self._scene_dirty = True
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

        for index, value in enumerate(q[:6]):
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
        dpg.create_viewport(
            title="InspectStudio Studio", width=2920, height=1200, resizable=True
        )
        dpg.setup_dearpygui()
        dpg.show_viewport()
        workspace.refresh()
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
