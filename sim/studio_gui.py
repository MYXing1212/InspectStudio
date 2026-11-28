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
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from sim import sensor_views, studio_state, urdf_visual, visualizer  # noqa: E402

__all__ = ["run_studio", "studio_available"]

_SCENE_W, _SCENE_H = 960, 600
_PREVIEW_W, _PREVIEW_H = 640, 400
_CENTER = np.array([250.0, -150.0, 350.0])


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
        self._yaw = -0.85
        self._pitch = 0.42
        self._distance = 1650.0
        self._playing = False
        self.view_windows: Dict[str, bool] = {}
        self.texture_tags: Dict[str, str] = {}

        stations = len(self.payload.get("station_link_frames") or [])
        self.state = studio_state.StudioState(
            fidelity=str(self.payload.get("fidelity_level") or "mid"),
            sensor=str(self.payload.get("sensor") or studio_state.SENSOR_TYPES[0]),
            station_count=stations,
            station_index=0 if stations else -1,
            urdf_path=urdf_path,
        )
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
    def _build_ui(self) -> None:
        dpg = self.dpg
        # Chinese labels need an explicit CJK font: DearPyGui's default font
        # has no glyphs for them and silently renders '?' instead.
        font_path = str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc")
        if Path(font_path).is_file():
            with dpg.font_registry():
                dpg.add_font(font_path, 18, tag="studio_cjk_font")
            dpg.bind_font("studio_cjk_font")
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
            dpg.add_menu_item(label="帮助", callback=self._show_help)

        with dpg.window(label="InspectStudio · Studio", tag="studio_main"):
            with dpg.group(horizontal=True):
                with dpg.child_window(
                    label="3D 场景", width=780, height=560, border=True
                ):
                    dpg.add_text("工件 / 标志点 / Tracker / 轨迹 / URDF 机械臂")
                    dpg.add_image("studio_scene_tex", width=750, height=470)
                    with dpg.group(horizontal=True):
                        dpg.add_button(label="◀ 上一站", callback=lambda: self._apply({"kind": "station", "value": -1}))
                        dpg.add_button(label="下一站 ▶", callback=lambda: self._apply({"kind": "station", "value": 1}))
                        dpg.add_button(label="播放 / 暂停", callback=self._toggle_playback)
                        dpg.add_button(label="视角重置", callback=self._on_reset_view)
                with dpg.child_window(
                    label="控制面板", width=540, height=560, border=True
                ):
                    with dpg.tab_bar():
                        self._build_planning_tab()
                        self._build_view_tab()
                        self._build_urdf_tab()
                        self._build_diagnostic_tab()
            dpg.add_separator()
            dpg.add_text("状态：初始化", tag="studio_status", wrap=980)

        self._build_preview_windows()

    def _build_planning_tab(self) -> None:
        dpg = self.dpg
        with dpg.tab(label="规划 / 参数"):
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

    def _build_view_tab(self) -> None:
        dpg = self.dpg
        with dpg.tab(label="视图 / 回放"):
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
            ):
                dpg.add_checkbox(
                    label=text,
                    default_value=self.state.layers[name],
                    callback=lambda _s, v, layer=name: self._apply(
                        {"kind": "layer", "name": layer, "value": v}
                    ),
                )
            dpg.add_separator()
            dpg.add_text("传感器预览子窗口（可单独关闭）")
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
        with dpg.tab(label="URDF 机械臂"):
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

    def _build_diagnostic_tab(self) -> None:
        dpg = self.dpg
        coverage = (self.payload.get("coverage_payload") or {}).get("global_coverage", "—")
        trajectory = self.payload.get("trajectory_payload") or {}
        with dpg.tab(label="诊断"):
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
            "tracker_left": [40, 90],
            "tracker_right": [760, 90],
            "scanner_camera": [40, 590],
            "scanner_pointcloud": [760, 590],
        }
        for name in studio_state.VIEW_NAMES:
            with dpg.window(
                label=titles[name], tag=f"win_{name}", width=_PREVIEW_W + 20,
                height=_PREVIEW_H + 60, show=False
            ):
                dpg.add_text(titles[name])
                dpg.add_image(f"tex_{name}", width=_PREVIEW_W, height=_PREVIEW_H)
            dpg.set_item_pos(f"win_{name}", positions[name])
            self.view_windows[name] = False

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _current_frames(self, payload: Optional[Mapping[str, Any]] = None) -> List[Any]:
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
        self.render_scene()

    def _on_reset_view(self) -> None:
        self._yaw, self._pitch, self._distance = -0.85, 0.42, 1650.0
        self.render_scene()

    def render_scene(self) -> np.ndarray:
        self.scene.clear_geometry()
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
            self.scene.add_geometry(name, geometry, material)
        if self._urdf is not None and self.state.layers.get("arm", True):
            for name, geometry, _colour in urdf_visual.build_link_meshes(self.o3d, self._urdf, frames):
                material = self.rendering.MaterialRecord()
                material.shader = "defaultLit"
                self.scene.add_geometry(name, geometry, material)
        self.scene.set_background([0.06, 0.08, 0.12, 1.0])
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

    def refresh_previews(self) -> None:
        dataset = self.payload.get("scene_dataset") or {}
        markers = dataset.get("markers") or dataset.get("ball_cage") or {}
        cameras = list(dataset.get("cameras") or [])
        workpiece = dataset.get("workpiece") or {}
        visibility = self.payload.get("marker_visibility") or {}
        visible_ids = list(visibility.get("visible_ids") or [])
        frames = self._current_frames()
        if frames:
            tool = sensor_views.station_camera_pose(frames[-1])
            vertices = np.asarray(workpiece.get("vertices") or [], dtype=float).reshape(-1, 3)
            focus = np.mean(vertices, axis=0) if len(vertices) else np.array([280.0, -180.0, 100.0])
            pose = sensor_views.look_at_camera_pose(tool["position_mm"], focus)
        else:
            pose = {
                "position_mm": [0.0, 0.0, 0.0],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            }
        for name in studio_state.VIEW_NAMES:
            if not self.view_windows.get(name):
                continue
            image: Optional[np.ndarray] = None
            if name in ("tracker_left", "tracker_right"):
                index = 0 if name == "tracker_left" else 1
                camera = cameras[index] if index < len(cameras) else {
                    "id": f"CAM{index}",
                    "position_mm": [0.0, 0.0, 1200.0],
                    "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "fov_deg": 60.0,
                }
                tracker_pose = sensor_views.look_at_camera_pose(
                    camera.get("position_mm", [0.0, 0.0, 1200.0]),
                    focus,
                )
                camera = dict(camera)
                camera["quaternion_wxyz"] = tracker_pose["quaternion_wxyz"]
                image = sensor_views.render_tracker_image(
                    camera, markers, visible_ids, _PREVIEW_W, _PREVIEW_H
                )
            elif name == "scanner_camera":
                image = sensor_views.render_scanner_image(
                    pose, workpiece, _PREVIEW_W, _PREVIEW_H
                )
            elif name == "scanner_pointcloud":
                points, colours = sensor_views.scanner_pointcloud(pose, workpiece)
                image = sensor_views.render_pointcloud_image(
                    points, colours, _PREVIEW_W, _PREVIEW_H, pose=pose
                )
            if image is not None:
                self.dpg.set_value(f"tex_{name}", _texture_data(image))

    def refresh(self) -> None:
        self.state.last_action = "init"
        self.render_scene()
        self.refresh_previews()
        self._refresh_labels()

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

    def _apply(self, action: Mapping[str, Any]) -> None:
        description = studio_state.apply_action(self.state, action)
        kind = action.get("kind")
        if kind in ("layer", "station", "fidelity", "sensor"):
            self.render_scene()
            if kind == "station":
                self.refresh_previews()
        if kind == "view":
            name = str(action.get("name", ""))
            enabled = bool(self.state.views.get(name))
            self.view_windows[name] = enabled
            self.dpg.configure_item(f"win_{name}", show=enabled)
            if enabled:
                self.refresh_previews()
        self._refresh_labels()

    def _toggle_playback(self) -> None:
        self._playing = not self._playing
        self.state.last_action = f"playback:{'on' if self._playing else 'off'}"
        self._refresh_labels()
        if self._playing:
            self._schedule_tick()

    def _schedule_tick(self) -> None:
        if not self._playing:
            return
        self._apply({"kind": "station", "value": 1})
        frame = self.dpg.get_frame_count() + max(4, int(24 / self.state.playback_speed))
        self.dpg.set_frame_callback(frame, lambda: self._schedule_tick())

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
        self.render_scene()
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
        studio_state.apply_action(
            self.state,
            {"kind": "urdf", "value": path, "link_count": len(robot.links)},
        )
        self.render_scene()
        self._refresh_labels()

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
    try:
        workspace = _StudioWorkspace(payload, on_replan, urdf_path, initial_views)
        dpg.create_viewport(
            title="InspectStudio Studio", width=1500, height=880, resizable=True
        )
        dpg.setup_dearpygui()
        dpg.show_viewport()
        workspace.refresh()
        dpg.start_dearpygui()
        return workspace.snapshot()
    except Exception as exc:  # pragma: no cover - depends on display driver
        import traceback

        return {
            "status": "degraded",
            "reason": f"studio workspace unavailable ({type(exc).__name__}: {exc})\n"
            + traceback.format_exc(limit=6),
        }
    finally:
        dpg.destroy_context()
