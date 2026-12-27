# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Studio integration for InfoField3D: window, commands, textures and overlay.

The algorithm lives in :mod:`sim.infofield3d` (vendor-adapted MIT upstream)
and :mod:`sim.infofield_planner`; the four-stage image is drawn by
:mod:`sim.infofield_view`.  This mixin is the thin DearPyGui / scene bridge:

* ribbon command ``infofield`` -> ``_toggle_infofield_window``;
* window controls queue ``infofield_run`` / ``infofield_stage`` /
  ``infofield_overlay`` / ``infofield_close`` and run in ``pump()``;
* the rendered dashboard is uploaded to the dynamic texture ``infofield_tex``;
* the same result is drawn on the main 3D canvas as an optional overlay:
  task-weighted surface points, gradient-ascent path, start/best markers and
  the recommended camera frustum.

All heavy work happens on the pump/render thread (never inside a DPG callback).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from sim import infofield_planner, infofield_view

__all__ = ["StudioInfoFieldMixin"]

_TASK_LABEL_TO_MODE = {
    label: mode for mode, label in infofield_planner.INFOFIELD_TASK_LABELS.items()
}
_STAGE_LABEL_TO_KEY = {
    label: key
    for label, key in zip(
        infofield_view.INFOFIELD_STAGE_LABELS, infofield_view.INFOFIELD_STAGES
    )
}


class StudioInfoFieldMixin:
    """InfoField3D window + main-canvas overlay for :class:`_StudioWorkspace`."""

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------
    def _infofield_default_task_mode(self) -> str:
        """Default to payload-target relevance when real target points exist."""
        try:
            if len(self._infofield_targets_mm()) > 0:
                return "targets"
        except Exception:  # pragma: no cover - bare test workspace
            pass
        return "curvature"

    def _infofield_targets_mm(self) -> np.ndarray:
        """Detection target positions from the frozen payload, in millimetres."""
        payload = getattr(self, "payload", None) or {}
        dataset = payload.get("scene_dataset") or {}
        chunks: List[np.ndarray] = []
        for target in dataset.get("targets") or []:
            if not isinstance(target, Mapping):
                continue
            try:
                arr = np.asarray(
                    target.get("positions") or [], dtype=float
                ).reshape(-1, 3)
            except Exception:
                continue
            if len(arr):
                chunks.append(arr[np.all(np.isfinite(arr), axis=1)])
        if not chunks:
            return np.zeros((0, 3), dtype=float)
        return np.concatenate(chunks, axis=0)

    def _infofield_workpiece_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        getter = getattr(self, "_preview_workpiece", None)
        if not callable(getter):
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
        workpiece = getter() or {}
        vertices = np.asarray(workpiece.get("vertices") or [], dtype=float).reshape(-1, 3)
        triangles = np.asarray(workpiece.get("triangles") or [], dtype=int).reshape(-1, 3)
        return vertices, triangles

    def _infofield_current_digest(self) -> str:
        try:
            vertices, triangles = self._infofield_workpiece_arrays()
            if len(vertices) == 0 or len(triangles) == 0:
                return ""
            return infofield_planner.workpiece_digest(vertices, triangles)
        except Exception:  # pragma: no cover - bare test workspace
            return ""

    def _infofield_cone_defaults(self) -> Tuple[float, float]:
        """Working-distance standoff and scanner FOV from the live cone."""
        try:
            cone = self._planning_cone()
            standoff = float(cone.standoff_mm())
            fov = float(getattr(cone, "fov_width_deg", 45.0))
            if not math.isfinite(standoff) or standoff <= 0.0:
                standoff = 500.0
            if not math.isfinite(fov) or not (5.0 <= fov <= 120.0):
                fov = 45.0
            return standoff, fov
        except Exception:  # pragma: no cover - bare test workspace
            return 500.0, 45.0

    def _infofield_texture_payload(self, rgb: np.ndarray) -> np.ndarray:
        """DPG dynamic textures require flat float32 RGBA in [0, 1]."""
        arr = np.asarray(rgb, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError("InfoField3D image must be RGB uint8")
        out = np.empty((arr.shape[0], arr.shape[1], 4), dtype=np.float32)
        np.divide(arr.astype(np.float32), np.float32(255.0), out=out[:, :, :3])
        out[:, :, 3] = 1.0
        return out.reshape(-1)

    def _infofield_window_is_open(self) -> bool:
        getter = getattr(self.dpg, "get_item_configuration", None)
        if getter is not None:
            try:
                return bool((getter("infofield_window") or {}).get("show"))
            except Exception:
                pass
        return bool(getattr(self, "_infofield_open", False))

    # ------------------------------------------------------------------
    # Window construction
    # ------------------------------------------------------------------
    def _ensure_infofield_texture(self) -> bool:
        """Creates the 1400x900 dynamic texture lazily (own registry)."""
        dpg = self.dpg
        make = getattr(dpg, "add_dynamic_texture", None)
        registry = getattr(dpg, "texture_registry", None)
        if make is None or registry is None:
            return False
        if self._has_item("infofield_tex"):
            return True
        try:
            placeholder = infofield_view.render_dashboard(None, "overview")
            data = self._infofield_texture_payload(placeholder)
            with registry(show=False):
                make(
                    infofield_view.INFOFIELD_IMG_W,
                    infofield_view.INFOFIELD_IMG_H,
                    default_value=data,
                    tag="infofield_tex",
                )
            return True
        except Exception as exc:  # pragma: no cover - old/limited DPG build
            try:
                self._log_event(
                    "WARN", f"InfoField3D 纹理创建失败：{type(exc).__name__}: {exc}",
                    source="infofield",
                )
            except Exception:
                pass
            return False

    def _ensure_infofield_window(self) -> bool:
        """Creates the floating InfoField3D window once, then reuses it."""
        dpg = self.dpg
        if self._has_item("infofield_window"):
            return True
        window = getattr(dpg, "window", None)
        if window is None:
            return False
        if not self._ensure_infofield_texture():
            return False
        vw, vh = 1536, 864
        getter = getattr(self, "_preview_popout_viewport", None)
        if callable(getter):
            try:
                vw, vh = getter()
            except Exception:
                pass
        # Window chrome (DPG titlebar + 2 header lines + controls + overlay
        # toggle + 2 summary lines + padding).  Measured on the real 1786x968
        # client: generous margin keeps the image from being clipped at the
        # bottom; the window height is sized to fit inside the DPG viewport.
        chrome_h = 286
        img_w = min(
            1120,
            max(640, int(vw) - 220),
            max(640, int((int(vh) - chrome_h - 24) * 1400 / 900)),
        )
        img_h = int(round(img_w * 900 / 1400))
        win_w = img_w + 36
        win_h = img_h + chrome_h
        pos = [max(10, (int(vw) - win_w) // 2), max(12, (int(vh) - win_h) // 2)]
        self._infofield_img_size = (img_w, img_h)
        default_task = infofield_planner.INFOFIELD_TASK_LABELS[
            self._infofield_default_task_mode()
        ]
        try:
            with window(
                label="InfoField3D · 任务信息场视点规划",
                tag="infofield_window",
                show=False,
                width=win_w,
                height=win_h,
                pos=pos,
                no_scrollbar=True,
            ):
                add_text = dpg.add_text
                add_button = dpg.add_button
                add_combo = dpg.add_combo
                add_group = getattr(dpg, "group", None)
                add_spacer = getattr(dpg, "add_spacer", None)
                title = add_text("InfoField3D  ·  任务加权可微信息场视点规划")
                try:
                    self._caption_font(title)
                except Exception:
                    pass
                add_text(
                    "Lyu & Luo, arXiv:2611.29230  ·  "
                    "表面权重 → 信息场 J(x) → 可行域 → 视点优化",
                    wrap=win_w - 44,
                )
                if add_group is not None:
                    with add_group(horizontal=True):
                        add_text("任务权重")
                        add_combo(
                            items=list(infofield_planner.INFOFIELD_TASK_LABELS.values()),
                            default_value=default_task,
                            tag="combo_infofield_task",
                            width=178,
                        )
                        add_text("起始机位")
                        add_combo(
                            items=list(infofield_planner.INFOFIELD_START_LABELS),
                            default_value=infofield_planner.INFOFIELD_START_LABELS[0],
                            tag="combo_infofield_start",
                            width=152,
                        )
                        add_text("视图")
                        add_combo(
                            items=list(infofield_view.INFOFIELD_STAGE_LABELS),
                            default_value=infofield_view.INFOFIELD_STAGE_LABELS[0],
                            tag="combo_infofield_stage",
                            width=166,
                            callback=lambda _s, _v: self._queue_command("infofield:stage"),
                        )
                        add_button(
                            label="运行 InfoField3D",
                            tag="btn_infofield_run",
                            width=162,
                            callback=lambda: self._queue_command("infofield:run"),
                        )
                        add_button(
                            label="关闭",
                            tag="btn_infofield_close",
                            width=58,
                            callback=lambda: self._queue_command("infofield:close"),
                        )
                    with add_group(horizontal=True):
                        add_checkbox = getattr(dpg, "add_checkbox", None)
                        if add_checkbox is not None:
                            add_checkbox(
                                label="叠加到主画布（任务权重点云 + 优化路径 + 最优相机视锥）",
                                tag="chk_infofield_overlay",
                                default_value=bool(
                                    getattr(self, "_infofield_overlay_enabled", True)
                                ),
                                callback=lambda _s, _v: self._queue_command(
                                    "infofield:overlay"
                                ),
                            )
                        if add_spacer is not None:
                            add_spacer(width=8)
                        add_text(
                            "关闭本窗口可查看主画布叠加",
                            color=(143, 169, 197, 255),
                        )
                summary = add_text(
                    "", tag="infofield_summary", wrap=win_w - 44,
                    color=(196, 218, 240, 255),
                )
                try:
                    self._caption_font(summary)
                except Exception:
                    pass
                add_image = getattr(dpg, "add_image", None)
                if add_image is not None:
                    add_image(
                        "infofield_tex",
                        tag="infofield_image",
                        width=img_w,
                        height=img_h,
                    )
        except Exception as exc:  # pragma: no cover - DPG build dependent
            try:
                self._log_event(
                    "WARN", f"InfoField3D 窗口创建失败：{type(exc).__name__}: {exc}",
                    source="infofield",
                )
            except Exception:
                pass
            return False
        self._infofield_open = False
        self._infofield_window_ready = True
        return True

    def _toggle_infofield_window(self) -> None:
        """Ribbon InfoField3D button: show/hide the InfoField3D window."""
        if self._infofield_window_is_open():
            self._close_infofield_window()
        else:
            self._show_infofield_window()

    def _show_infofield_window(self) -> None:
        if not self._ensure_infofield_window():
            self._status_hint = "InfoField3D 窗口不可用（当前 DPG 缺少纹理/窗口 API）"
            self._refresh_labels()
            return
        configure = getattr(self.dpg, "configure_item", None)
        if configure is not None:
            try:
                configure("infofield_window", show=True)
            except Exception:
                pass
        self._infofield_open = True
        # First open: seed the image/summary.  Re-open after a result keeps it.
        try:
            if getattr(self, "_infofield_result", None) is None:
                self._render_infofield_image()
                if not getattr(self, "_infofield_last_error", ""):
                    self._set_infofield_summary(
                        "InfoField3D 就绪：选择『任务权重』与『起始机位』，"
                        "点击『运行 InfoField3D』。\n"
                        "四阶段：任务权重 → 信息场 J(x) → 可行域 → 视点优化（解析梯度 + SLSQP）。"
                    )
            else:
                self._render_infofield_image()
        except Exception:
            pass
        self._status_hint = (
            "InfoField3D 视点规划已打开：选任务权重与起始机位，点『运行 InfoField3D』"
        )
        self._refresh_labels()

    def _close_infofield_window(self) -> None:
        configure = getattr(self.dpg, "configure_item", None)
        if configure is not None:
            try:
                configure("infofield_window", show=False)
            except Exception:
                pass
        self._infofield_open = False
        self._status_hint = "InfoField3D 窗口已关闭（结果叠加保留在主画布，可在 Ribbon 重新打开）"
        self._refresh_labels()

    # ------------------------------------------------------------------
    # Run / render
    # ------------------------------------------------------------------
    def _set_infofield_summary(self, text: str) -> None:
        setter = getattr(self.dpg, "set_value", None)
        if setter is not None and self._has_item("infofield_summary"):
            try:
                setter("infofield_summary", str(text))
            except Exception:
                pass

    def _infofield_summary_text(self, result: infofield_planner.InfoFieldResult) -> str:
        # The image footer carries the full metrics; keep the DPG text to two
        # lines so the 4-stage image fits inside the 968 px client.
        return "\n".join(
            [
                f"任务权重：{result.task_label} · {result.task_note}"
                f" · 采样 {result.points_count} 点 → {result.units} 信息单元",
                f"J(x)：{result.start_score:.4f} → {result.best_score:.4f}"
                f"（{result.gain_fraction * 100:+.1f}%） · {result.iterations} 次迭代"
                f" · 路径 {result.path_length_mm:.0f} mm · {result.elapsed_s:.2f} s"
                f" · 最优机位 ({result.best_mm[0]:.0f}, {result.best_mm[1]:.0f}, {result.best_mm[2]:.0f}) mm",
            ]
        )

    def _render_infofield_image(self) -> None:
        """Renders the current stage/result and uploads it to the DPG texture."""
        stage = str(getattr(self, "_infofield_stage", "overview") or "overview")
        result = getattr(self, "_infofield_result", None)
        try:
            image = infofield_view.render_dashboard(
                result,
                stage if result is not None else "overview",
                reason=getattr(self, "_infofield_placeholder_reason", ""),
            )
        except Exception as exc:  # pragma: no cover - visual fallback
            try:
                self._log_event(
                    "ERROR", f"InfoField3D 图像渲染失败：{type(exc).__name__}: {exc}",
                    source="infofield",
                )
            except Exception:
                pass
            image = infofield_view.render_dashboard(
                None, "overview", reason=f"InfoField3D 图像渲染失败：{type(exc).__name__}"
            )
        self._infofield_image = image
        setter = getattr(self.dpg, "set_value", None)
        if setter is not None and self._has_item("infofield_tex"):
            try:
                setter("infofield_tex", self._infofield_texture_payload(image))
            except Exception as exc:  # pragma: no cover - DPG build dependent
                try:
                    self._log_event(
                        "ERROR", f"InfoField3D 纹理上传失败：{type(exc).__name__}: {exc}",
                        source="infofield",
                    )
                except Exception:
                    pass

    def _infofield_ui_value(self, tag: str, default: Any) -> Any:
        getter = getattr(self.dpg, "get_value", None)
        if getter is not None and self._has_item(tag):
            try:
                value = getter(tag)
                if value is not None:
                    return value
            except Exception:
                pass
        return default

    def _run_infofield_plan(self) -> None:
        """Runs the actual InfoField3D pipeline on the current workpiece."""
        # Read the controls first (pump/render thread, never a DPG callback).
        mode = _TASK_LABEL_TO_MODE.get(
            str(self._infofield_ui_value(
                "combo_infofield_task",
                infofield_planner.INFOFIELD_TASK_LABELS.get(
                    getattr(self, "_infofield_task_mode", "curvature"), "高曲率棱边"
                ),
            )),
            getattr(self, "_infofield_task_mode", "curvature"),
        )
        start_label = str(
            self._infofield_ui_value(
                "combo_infofield_start", infofield_planner.INFOFIELD_START_LABELS[0]
            )
        )
        try:
            start_index = list(infofield_planner.INFOFIELD_START_LABELS).index(start_label)
        except ValueError:
            start_index = 0
        _start_key, dyaw, pitch_override = infofield_planner.INFOFIELD_START_DIRECTIONS[
            start_index
        ]
        stage_label = str(
            self._infofield_ui_value(
                "combo_infofield_stage", infofield_view.INFOFIELD_STAGE_LABELS[0]
            )
        )
        self._infofield_stage = _STAGE_LABEL_TO_KEY.get(stage_label, "overview")
        self._infofield_last_error = ""

        if not self._has_item("infofield_window"):
            self._ensure_infofield_window()
            self._show_infofield_window()
        self._set_infofield_summary(
            "InfoField3D 正在构建信息场并优化视点…（解析梯度 + SLSQP）"
        )
        status_setter = getattr(self.dpg, "set_value", None)
        if status_setter is not None and self._has_item("plan_bar_state"):
            try:
                status_setter("plan_bar_state", "InfoField3D：构建信息场…")
            except Exception:
                pass
        try:
            vertices, triangles = self._infofield_workpiece_arrays()
            if len(vertices) == 0 or len(triangles) == 0:
                raise ValueError("当前没有可用的工件网格；请先导入工件")
            standoff_mm, fov_deg = self._infofield_cone_defaults()
            targets_mm = self._infofield_targets_mm()
            result = infofield_planner.run_infofield(
                vertices,
                triangles,
                task_mode=mode,
                yaw=float(getattr(self, "_yaw", -0.85)),
                pitch=float(getattr(self, "_pitch", 0.42)),
                start_dyaw=float(dyaw),
                start_pitch=pitch_override,
                target_positions_mm=targets_mm if len(targets_mm) else None,
                standoff_mm=standoff_mm,
                fov_deg=fov_deg,
            )
        except Exception as exc:
            self._infofield_last_error = f"{type(exc).__name__}: {exc}"
            self._infofield_placeholder_reason = (
                f"InfoField3D 运行失败：{type(exc).__name__}: {exc}"
            )
            message = (
                f"InfoField3D 运行失败：{type(exc).__name__}: {exc}\n"
                "请确认已导入工件、起始方向在可行域内，或更换任务权重后重试。"
            )
            self._set_infofield_summary(message)
            self._status_hint = f"InfoField3D 运行失败：{type(exc).__name__}: {exc}"
            try:
                self._log_event("ERROR", message, source="infofield")
            except Exception:
                pass
            try:
                self._render_infofield_image()
            except Exception:
                pass
            self._refresh_labels()
            return

        self._infofield_result = result
        self._infofield_task_mode = result.task_mode
        self._infofield_start_key = _start_key
        self._infofield_placeholder_reason = ""
        self._infofield_overlay_enabled = bool(
            getattr(self, "_infofield_overlay_enabled", True)
        )
        self._infofield_overlay_version = int(
            getattr(self, "_infofield_overlay_version", 0)
        ) + 1
        self._scene_signature_cache = None
        self._scene_dirty = True
        ensure = getattr(self, "_ensure_3d_scene", None)
        if callable(ensure):
            try:
                ensure()
            except Exception:
                pass
        self._render_infofield_image()
        self._set_infofield_summary(self._infofield_summary_text(result))
        self._status_hint = (
            f"InfoField3D：J {result.start_score:.4f} → {result.best_score:.4f}"
            f"（{result.gain_fraction * 100:+.1f}%）· 最优机位 "
            f"({result.best_mm[0]:.0f}, {result.best_mm[1]:.0f}, {result.best_mm[2]:.0f}) mm"
            f" · {result.elapsed_s:.2f} s"
        )
        try:
            self._log_event(
                "INFO",
                "InfoField3D "
                + f"task={result.task_mode} points={result.points_count} units={result.units} "
                + f"J={result.start_score:.4f}->{result.best_score:.4f} "
                + f"best_mm=({result.best_mm[0]:.1f},{result.best_mm[1]:.1f},{result.best_mm[2]:.1f}) "
                + f"iters={result.iterations} time={result.elapsed_s:.2f}s",
                source="infofield",
            )
        except Exception:
            pass
        self._refresh_labels()

    def _apply_infofield_stage(self) -> None:
        label = str(
            self._infofield_ui_value(
                "combo_infofield_stage", infofield_view.INFOFIELD_STAGE_LABELS[0]
            )
        )
        stage = _STAGE_LABEL_TO_KEY.get(label, "overview")
        if stage == getattr(self, "_infofield_stage", None):
            return
        self._infofield_stage = stage
        self._render_infofield_image()

    def _set_infofield_overlay(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == bool(getattr(self, "_infofield_overlay_enabled", True)):
            return
        self._infofield_overlay_enabled = enabled
        self._infofield_overlay_version = int(
            getattr(self, "_infofield_overlay_version", 0)
        ) + 1
        self._scene_signature_cache = None
        self._scene_dirty = True
        ensure = getattr(self, "_ensure_3d_scene", None)
        if callable(ensure):
            try:
                ensure()
            except Exception:
                pass
        self._status_hint = (
            "InfoField3D：主画布叠加已开启" if enabled else "InfoField3D：主画布叠加已关闭"
        )
        self._refresh_labels()

    def _apply_infofield_overlay_from_ui(self) -> None:
        value = self._infofield_ui_value(
            "chk_infofield_overlay", bool(getattr(self, "_infofield_overlay_enabled", True))
        )
        self._set_infofield_overlay(bool(value))

    def _invalidate_infofield(self, reason: str = "") -> None:
        """Called when the displayed workpiece/plan changes: drop stale study."""
        if getattr(self, "_infofield_result", None) is None:
            return
        self._infofield_result = None
        self._infofield_image = None
        self._infofield_last_error = ""
        self._infofield_placeholder_reason = reason or "工件已变化，请重新运行 InfoField3D"
        self._infofield_overlay_version = int(
            getattr(self, "_infofield_overlay_version", 0)
        ) + 1
        self._scene_signature_cache = None
        self._scene_dirty = True
        if self._has_item("infofield_window"):
            try:
                self._render_infofield_image()
                self._set_infofield_summary(
                    (reason or "工件已变化，请重新运行 InfoField3D")
                    + "\n点击『运行 InfoField3D』按当前工件重新计算。"
                )
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Main-canvas overlay
    # ------------------------------------------------------------------
    def _infofield_scene_token(self) -> Tuple[Any, ...]:
        """Scene-signature fragment: changes whenever the overlay must rebuild."""
        result = getattr(self, "_infofield_result", None)
        if result is None or not bool(getattr(self, "_infofield_overlay_enabled", True)):
            return (0, 0)
        return (
            int(getattr(self, "_infofield_overlay_version", 0)),
            result.workpiece_digest,
            id(getattr(self, "_imported_mesh", None)),
            id(getattr(self, "payload", None)),
            bool(getattr(getattr(self, "state", None), "turntable_enabled", False)),
            round(float(getattr(getattr(self, "state", None), "turntable_angle_deg", 0.0)), 4),
        )

    def _infofield_overlay_geometries(
        self, result: infofield_planner.InfoFieldResult
    ) -> List[Tuple[str, Any, str, Dict[str, Any]]]:
        """Open3D geometries for the main-canvas InfoField3D overlay."""
        o3d = getattr(self, "o3d", None)
        if o3d is None:
            return []
        items: List[Tuple[str, Any, str, Dict[str, Any]]] = []
        # Task-weighted surface points sit 1.5 mm above the mesh to avoid z-fight.
        colors, _level = infofield_view._surface_colors(result)
        points = result.points_mm + result.normals * 1.5
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=float))
        cloud.colors = o3d.utility.Vector3dVector(
            np.asarray(colors, dtype=float) / 255.0
        )
        items.append(("infofield_weights", cloud, "defaultUnlit", {}))

        # Gradient-ascent path, amber -> mint.
        path = np.asarray(result.path_mm, dtype=float).reshape(-1, 3)
        if len(path) >= 2:
            lineset = o3d.geometry.LineSet()
            lineset.points = o3d.utility.Vector3dVector(path)
            lineset.lines = o3d.utility.Vector2iVector(
                [[i, i + 1] for i in range(len(path) - 1)]
            )
            ramp = np.array(
                [
                    infofield_view._ramp(0.15 + 0.85 * i / max(1, len(path) - 2), (
                        infofield_view.AMBER, (255, 224, 140), infofield_view.MINT,
                    )) for i in range(len(path) - 1)
                ],
                dtype=float,
            ) / 255.0
            lineset.colors = o3d.utility.Vector3dVector(ramp)
            items.append(("infofield_path", lineset, "unlitLine", {"line_width": 4.0}))

        # Recommended camera frustum (mint) + its look-at ray; start frustum amber.
        for tag_name, eye, colour, width in (
            ("infofield_camera", result.best_mm, infofield_view.MINT, 3.0),
            ("infofield_camera_start", result.start_mm, infofield_view.AMBER, 2.0),
        ):
            pts, segs = infofield_view._frustum(
                eye, result.look_at_mm, result.fov_deg, aspect=1.6
            )
            if len(pts):
                ls = o3d.geometry.LineSet()
                ls.points = o3d.utility.Vector3dVector(np.asarray(pts, dtype=float))
                ls.lines = o3d.utility.Vector2iVector(segs)
                c = np.asarray(colour, dtype=float) / 255.0
                ls.colors = o3d.utility.Vector3dVector(np.tile(c, (len(segs), 1)))
                items.append((tag_name, ls, "unlitLine", {"line_width": width}))

        # Start / best / aim marker beads.
        marker_pts = np.vstack(
            [result.start_mm, result.best_mm, result.look_at_mm]
        ).astype(float)
        marker_cols = np.asarray(
            [infofield_view.AMBER, infofield_view.MINT, (255, 255, 255)], dtype=float
        ) / 255.0
        markers = o3d.geometry.PointCloud()
        markers.points = o3d.utility.Vector3dVector(marker_pts)
        markers.colors = o3d.utility.Vector3dVector(marker_cols)
        items.append(("infofield_markers", markers, "defaultUnlit", {}))
        return items

    def _add_infofield_overlay(self) -> None:
        """Adds the current InfoField3D overlay when the scene is rebuilt."""
        result = getattr(self, "_infofield_result", None)
        if result is None or not bool(getattr(self, "_infofield_overlay_enabled", True)):
            return
        if self._infofield_current_digest() != result.workpiece_digest:
            return
        add = getattr(self, "_add_material", None)
        if not callable(add):
            return
        try:
            geometries = self._infofield_overlay_geometries(result)
        except Exception:
            return
        for name, geometry, shader, options in geometries:
            try:
                add(name, geometry, shader, **options)
            except Exception:  # pragma: no cover - keep the main scene alive
                continue

    # ------------------------------------------------------------------
    # Command routing (called from _pump_commands)
    # ------------------------------------------------------------------
    def _handle_infofield_command(self, action: str) -> None:
        action = str(action)
        if action in ("open", "toggle"):
            self._toggle_infofield_window()
        elif action == "show":
            self._show_infofield_window()
        elif action == "close":
            self._close_infofield_window()
        elif action == "run":
            self._run_infofield_plan()
        elif action == "stage":
            self._apply_infofield_stage()
        elif action == "overlay":
            self._apply_infofield_overlay_from_ui()
