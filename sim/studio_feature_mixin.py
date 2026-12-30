# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CAD feature browser for the studio planning panel.

Industrial feature-management behaviour for the extracted CAD features:

* filter by kind with live counts, free-text search (id / kind / size / area),
  three deterministic sort orders;
* per-row checkbox selection plus an *active* row that exposes full geometry
  details (centre, normal, size, contour points, planning verdict);
* selection actions (all / none / invert visible / only active) and a camera
  focus on the active feature;
* after an FMQ run, each row shows its verdict (✓ feasible / ✗ infeasible) and
  the detail card shows completeness / uniformity;
* selected and active contours are drawn as colour-coded overlays in the 3D
  viewport (cyan = selected, amber = active) that follow the workpiece pose.

Everything degrades gracefully on bare/test workspaces without a renderer or
full DPG build.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from sim import cad_features

__all__ = ["StudioFeatureMixin"]

_KIND_SYMBOLS = {
    "hole": "◉",
    "slot": "▬",
    "rect": "▭",
    "aperture": "▢",
    "contour": "◇",
}
_SORT_MODES = ("area_desc", "id_asc", "kind")
_SORT_LABELS = {
    "area_desc": "⇅ 面积↓",
    "id_asc": "⇅ 编号↑",
    "kind": "⇅ 类型",
}
_ACTIVE_GUIDE_COLOR = (1.0, 0.62, 0.28)
_SELECTED_GUIDE_COLOR = (0.30, 0.78, 1.0)


class StudioFeatureMixin:
    """Feature list, selection and 3D guide overlay on the workspace."""

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------
    def _feature_state(self) -> Tuple[List[Dict[str, Any]], set]:
        features = getattr(self, "_cad_features", None)
        if not isinstance(features, list):
            features = []
            self._cad_features = features
        selected = getattr(self, "_selected_feature_ids", None)
        if not isinstance(selected, set):
            selected = {str(value) for value in (selected or [])}
            self._selected_feature_ids = selected
        reports = getattr(self, "_feature_plan_reports", None)
        if not isinstance(reports, dict):
            reports = {}
            self._feature_plan_reports = reports
        return features, selected

    def _selected_feature_mappings(self) -> list:
        """Currently ticked CAD feature dictionaries, in list order."""
        features, selected = self._feature_state()
        if not selected:
            return []
        ids = {str(value) for value in selected}
        return [
            item
            for item in features
            if isinstance(item, Mapping) and str(item.get("id", "")) in ids
        ]

    def _feature_by_id(self, feature_id: str) -> Optional[Mapping[str, Any]]:
        target = str(feature_id or "")
        if not target:
            return None
        features, _selected = self._feature_state()
        for item in features:
            if isinstance(item, Mapping) and str(item.get("id", "")) == target:
                return item
        return None

    def _active_feature(self) -> Optional[Mapping[str, Any]]:
        return self._feature_by_id(str(getattr(self, "_feature_active_id", "") or ""))

    def _feature_report(self, feature_id: str) -> Optional[Mapping[str, Any]]:
        reports = getattr(self, "_feature_plan_reports", None)
        if not isinstance(reports, Mapping):
            return None
        report = reports.get(str(feature_id or ""))
        return report if isinstance(report, Mapping) else None

    # ------------------------------------------------------------------
    # Presentation helpers (pure, unit-testable)
    # ------------------------------------------------------------------
    @staticmethod
    def _feature_symbol(kind: Any) -> str:
        return _KIND_SYMBOLS.get(str(kind), "◇")

    @staticmethod
    def _feature_size_text(feature: Mapping[str, Any]) -> str:
        kind = str(feature.get("kind", "contour"))
        size = feature.get("size_mm") or [0.0, 0.0]
        try:
            long_side = float(size[0])
            short_side = float(size[1]) if len(size) > 1 else long_side
        except (TypeError, ValueError, IndexError):
            long_side = short_side = 0.0
        if kind == "hole":
            diameter = float(feature.get("diameter_mm", long_side) or long_side)
            return f"Ø{diameter:.1f}"
        return f"{long_side:.0f}×{short_side:.0f}"

    @staticmethod
    def _feature_area_text(area: float) -> str:
        value = float(area or 0.0)
        if value >= 10000.0:
            return f"{value / 1000.0:.1f}k"
        if value >= 100.0:
            return f"{value:.0f}"
        return f"{value:.1f}"

    def _feature_row_label(self, feature: Mapping[str, Any]) -> str:
        kind = str(feature.get("kind", "contour"))
        kind_label = str(
            feature.get("kind_label")
            or cad_features.FEATURE_KIND_LABELS.get(kind, "轮廓")
        )
        feature_id = str(feature.get("id", "?"))
        size_text = self._feature_size_text(feature)
        area_text = self._feature_area_text(float(feature.get("area", 0.0) or 0.0))
        report = self._feature_report(feature_id)
        status = ""
        if report is not None:
            status = "  ✓" if report.get("feasible") else "  ✗"
        return (
            f"{feature_id}  {self._feature_symbol(kind)} {kind_label} "
            f"{size_text} · {area_text} mm²{status}"
        )

    def _feature_tooltip(self, feature: Mapping[str, Any]) -> str:
        center = feature.get("center") or [0.0, 0.0, 0.0]
        normal = feature.get("normal") or [0.0, 0.0, 1.0]
        try:
            center_text = ", ".join(f"{float(value):.1f}" for value in center)
            normal_text = ", ".join(f"{float(value):.2f}" for value in normal)
        except (TypeError, ValueError):
            center_text = normal_text = "—"
        text = (
            f"{feature.get('id', '?')} · 中心 ({center_text}) mm"
            f" · 法向 ({normal_text}) · 轮廓 {int(feature.get('point_count', 0))} 点"
            f" · 面积 {float(feature.get('area', 0.0)):.1f} mm²"
        )
        report = self._feature_report(str(feature.get("id", "")))
        if report is not None:
            verdict = "可测" if report.get("feasible") else "不可测"
            text += (
                f" · 上次规划：{verdict}（完整度 {float(report.get('completeness', 0.0)) * 100:.0f}%"
                f" · 均匀性 {float(report.get('uniformity', 0.0)):.2f}）"
            )
        return text

    def _feature_summary_text(self) -> str:
        features, selected = self._feature_state()
        error = str(getattr(self, "_feature_parse_error", "") or "")
        has_part = bool(getattr(self.state, "part_path", ""))
        if not features:
            if error:
                return f"特征：解析失败（{error}）"
            if not has_part:
                return "特征：等待工件导入"
            return "特征：未解析到孔 / 槽 / 开口特征"
        counts = cad_features.feature_kind_counts(features)
        parts = [
            f"{cad_features.FEATURE_KIND_LABELS[kind]}{counts.get(kind, 0)}"
            for kind in cad_features.FEATURE_KINDS
            if counts.get(kind, 0)
        ]
        ids = {str(item.get("id", "")) for item in features}
        selected_count = len({str(value) for value in selected} & ids)
        note = "（" + " · ".join(parts) + "）" if parts else ""
        visible_count = len(self._visible_features())
        filter_note = (
            f" · 显示 {visible_count}" if visible_count != len(features) else ""
        )
        reports = [
            self._feature_report(str(item.get("id", ""))) for item in features
        ]
        planned = [report for report in reports if report is not None]
        plan_note = ""
        if planned:
            feasible = sum(1 for report in planned if report.get("feasible"))
            plan_note = f" · 可测 {feasible}/{len(planned)}"
        return (
            f"特征：共 {len(features)} 个{note} · 已选 {selected_count}"
            f"{filter_note}{plan_note}"
        )

    def _feature_detail_text(self) -> str:
        feature = self._active_feature()
        if feature is None:
            return "点击列表行查看特征详情；勾选复选框选择参与规划的特征。"
        feature_id = str(feature.get("id", "?"))
        kind = str(feature.get("kind", "contour"))
        kind_label = str(
            feature.get("kind_label")
            or cad_features.FEATURE_KIND_LABELS.get(kind, "轮廓")
        )
        center = feature.get("center") or [0.0, 0.0, 0.0]
        normal = feature.get("normal") or [0.0, 0.0, 1.0]
        try:
            center_text = ", ".join(f"{float(v):.1f}" for v in center)
            normal_text = ", ".join(f"{float(v):.2f}" for v in normal)
        except (TypeError, ValueError):
            center_text = normal_text = "—"
        text = (
            f"{feature_id} {self._feature_symbol(kind)} {kind_label}"
            f" · {self._feature_size_text(feature)} mm"
            f" · 面积 {float(feature.get('area', 0.0)):.1f} mm²"
            f" · 中心 ({center_text}) · 法向 ({normal_text})"
            f" · {int(feature.get('point_count', 0))} 点"
        )
        report = self._feature_report(feature_id)
        if report is not None:
            verdict = "✓ 可测" if report.get("feasible") else "✗ 不可测"
            text += (
                f" · 上次规划 {verdict}"
                f"（完整度 {float(report.get('completeness', 0.0)) * 100:.0f}%"
                f" · 均匀性 {float(report.get('uniformity', 0.0)):.2f}）"
            )
        else:
            text += " · 尚未规划"
        return text

    # ------------------------------------------------------------------
    # Filter / search / sort
    # ------------------------------------------------------------------
    def _visible_features(self) -> List[Mapping[str, Any]]:
        features, _selected = self._feature_state()
        kind_filter = str(getattr(self, "_feature_filter_kind", "all") or "all")
        items = [
            item for item in features if isinstance(item, Mapping)
        ]
        if kind_filter != "all":
            items = [item for item in items if str(item.get("kind")) == kind_filter]
        query = str(getattr(self, "_feature_search_text", "") or "").strip().lower()
        if query:
            tokens = [token for token in query.split() if token]

            def matches(feature: Mapping[str, Any]) -> bool:
                haystack = " ".join(
                    (
                        str(feature.get("id", "")),
                        str(feature.get("kind", "")),
                        str(feature.get("kind_label", "")),
                        self._feature_size_text(feature),
                        f"{float(feature.get('area', 0.0)):.1f}",
                        f"{float(feature.get('area', 0.0)) / 1000.0:.1f}k",
                    )
                ).lower()
                return all(token in haystack for token in tokens)

            items = [item for item in items if matches(item)]
        mode = str(getattr(self, "_feature_sort_mode", "area_desc") or "area_desc")
        if mode == "id_asc":
            items.sort(key=lambda item: str(item.get("id", "")))
        elif mode == "kind":
            order = {kind: index for index, kind in enumerate(cad_features.FEATURE_KINDS)}
            items.sort(
                key=lambda item: (
                    order.get(str(item.get("kind", "contour")), len(order)),
                    -float(item.get("area", 0.0) or 0.0),
                    str(item.get("id", "")),
                )
            )
        else:
            items.sort(
                key=lambda item: (
                    -float(item.get("area", 0.0) or 0.0),
                    str(item.get("id", "")),
                )
            )
        return items

    @staticmethod
    def _sort_label(mode: str) -> str:
        return _SORT_LABELS.get(str(mode), _SORT_LABELS["area_desc"])

    def _feature_filter_options(self) -> Tuple[List[str], str]:
        features, _selected = self._feature_state()
        counts = cad_features.feature_kind_counts(features)
        current_kind = str(getattr(self, "_feature_filter_kind", "all") or "all")
        labels: List[Tuple[str, str]] = [("all", f"全部 ({len(features)})")]
        for kind in cad_features.FEATURE_KINDS:
            count = int(counts.get(kind, 0))
            if count or kind == current_kind:
                labels.append(
                    (kind, f"{cad_features.FEATURE_KIND_LABELS[kind]} ({count})")
                )
        current = labels[0][1]
        for kind, label in labels:
            if kind == current_kind:
                current = label
                break
        return [label for _kind, label in labels], current

    # ------------------------------------------------------------------
    # UI sync
    # ------------------------------------------------------------------
    def _sync_feature_summary(self) -> None:
        dpg = getattr(self, "dpg", None)
        set_value = getattr(dpg, "set_value", None)
        if set_value is None:
            return
        checker = getattr(self, "_has_item", None)
        if callable(checker) and not checker("features_summary"):
            return
        try:
            set_value("features_summary", self._feature_summary_text())
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _sync_feature_detail(self) -> None:
        dpg = getattr(self, "dpg", None)
        set_value = getattr(dpg, "set_value", None)
        if set_value is None:
            return
        checker = getattr(self, "_has_item", None)
        if callable(checker) and not checker("feature_detail"):
            return
        try:
            set_value("feature_detail", self._feature_detail_text())
        except Exception:  # pragma: no cover - depends on DPG build
            pass
        active = bool(getattr(self, "_feature_active_id", ""))
        configure = getattr(dpg, "configure_item", None)
        if callable(configure):
            for tag in ("btn_feature_only", "btn_feature_focus"):
                if callable(checker) and not checker(tag):
                    continue
                try:
                    configure(tag, enabled=active)
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
                look = getattr(self, "_set_disabled_look", None)
                if callable(look):
                    try:
                        look(tag, not active)
                    except Exception:  # pragma: no cover - bare workspace
                        pass

    def _sync_feature_controls(self) -> None:
        dpg = getattr(self, "dpg", None)
        if dpg is None:
            return
        checker = getattr(self, "_has_item", None)

        def exists(tag: str) -> bool:
            return (not callable(checker)) or bool(checker(tag))

        items, current = self._feature_filter_options()
        configure = getattr(dpg, "configure_item", None)
        set_value = getattr(dpg, "set_value", None)
        if exists("combo_feature_filter"):
            if callable(configure):
                try:
                    configure("combo_feature_filter", items=items)
                except Exception:  # pragma: no cover - DPG build differences
                    pass
            if callable(set_value):
                try:
                    set_value("combo_feature_filter", current)
                except Exception:  # pragma: no cover - DPG build differences
                    pass
        if exists("btn_feature_sort") and callable(configure):
            try:
                configure(
                    "btn_feature_sort",
                    label=self._sort_label(
                        str(getattr(self, "_feature_sort_mode", "area_desc"))
                    ),
                )
            except Exception:  # pragma: no cover - DPG build differences
                pass

    def _sync_feature_checkboxes(self) -> None:
        dpg = getattr(self, "dpg", None)
        set_value = getattr(dpg, "set_value", None)
        if set_value is None:
            return
        checker = getattr(self, "_has_item", None)
        features, selected = self._feature_state()
        for feature in features:
            if not isinstance(feature, Mapping):
                continue
            feature_id = str(feature.get("id", ""))
            if not feature_id:
                continue
            tag = f"feat_chk_{feature_id}"
            if callable(checker) and not checker(tag):
                continue
            try:
                set_value(tag, feature_id in selected)
            except Exception:  # pragma: no cover - item gone
                pass

    def _sync_feature_row_styles(self) -> None:
        dpg = getattr(self, "dpg", None)
        if dpg is None:
            return
        checker = getattr(self, "_has_item", None)
        set_value = getattr(dpg, "set_value", None)
        active = str(getattr(self, "_feature_active_id", "") or "")
        features, _selected = self._feature_state()
        for feature in features:
            if not isinstance(feature, Mapping):
                continue
            feature_id = str(feature.get("id", ""))
            if not feature_id:
                continue
            tag = f"feat_row_{feature_id}"
            if callable(checker) and not checker(tag):
                continue
            is_active = feature_id == active
            self._apply_item_theme(
                tag,
                "studio_theme_feature_active"
                if is_active
                else "studio_theme_feature_row",
            )
            # Selectable draws its Header fill only while its own value is
            # true, so the active row has to carry selected state as well as
            # the accent theme; a theme alone leaves it looking idle.
            if callable(set_value):
                try:
                    set_value(tag, is_active)
                except Exception:  # pragma: no cover - fake/partial DPG
                    pass

    def _populate_feature_list(self) -> None:
        """Rebuilds the visible feature rows (filter/search/sort applied)."""
        dpg = getattr(self, "dpg", None)
        add_checkbox = getattr(dpg, "add_checkbox", None)
        delete_item = getattr(dpg, "delete_item", None)
        if dpg is None or add_checkbox is None or delete_item is None:
            return
        checker = getattr(self, "_has_item", None)
        if callable(checker) and not checker("features_list"):
            return
        try:
            delete_item("features_list", children_only=True)
        except Exception:  # pragma: no cover - item gone
            return
        features, selected = self._feature_state()
        error = str(getattr(self, "_feature_parse_error", "") or "")
        add_text = getattr(dpg, "add_text", None)
        add_group = getattr(dpg, "add_group", None)
        add_selectable = getattr(dpg, "add_selectable", None)
        wrap_getter = getattr(self, "_wrap", None)
        wrap = int(wrap_getter()) if callable(wrap_getter) else 320
        if not features:
            if callable(add_text):
                message = (
                    f"解析失败：{error}"
                    if error
                    else "（未解析到孔 / 槽 / 开口特征）"
                )
                try:
                    add_text(message, wrap=wrap, parent="features_list")
                except Exception:  # pragma: no cover - DPG missing
                    pass
            self._sync_feature_controls()
            self._sync_feature_detail()
            return
        visible = self._visible_features()
        if not visible:
            if callable(add_text):
                try:
                    add_text(
                        "（当前筛选 / 搜索无匹配特征）",
                        wrap=wrap,
                        parent="features_list",
                    )
                except Exception:  # pragma: no cover - DPG missing
                    pass
            self._sync_feature_controls()
            self._sync_feature_detail()
            return
        active = str(getattr(self, "_feature_active_id", "") or "")
        selectable_width = max(140, wrap - 36)
        tip_adder = getattr(self, "_add_tip", None)
        caption_font = getattr(self, "_caption_font", None)
        for feature in visible:
            feature_id = str(feature.get("id", ""))
            if not feature_id:
                continue
            row_parent = "features_list"
            if callable(add_group):
                try:
                    add_group(
                        horizontal=True,
                        tag=f"feat_row_group_{feature_id}",
                        parent="features_list",
                    )
                    row_parent = f"feat_row_group_{feature_id}"
                except Exception:  # pragma: no cover - DPG build differences
                    row_parent = "features_list"
            checkbox = None
            try:
                checkbox = add_checkbox(
                    label="",
                    tag=f"feat_chk_{feature_id}",
                    parent=row_parent,
                    default_value=feature_id in selected,
                    callback=self._on_feature_toggle,
                    user_data=feature_id,
                )
            except Exception:  # pragma: no cover - DPG build differences
                checkbox = None
            if checkbox is not None:
                self._apply_item_theme(checkbox, "studio_theme_feature_check")
            if callable(add_selectable):
                row_item = None
                try:
                    row_item = add_selectable(
                        label=self._feature_row_label(feature),
                        tag=f"feat_row_{feature_id}",
                        parent=row_parent,
                        width=selectable_width,
                        default_value=(feature_id == active),
                        callback=self._on_feature_row_clicked,
                        user_data=feature_id,
                    )
                except Exception:  # pragma: no cover - DPG build differences
                    row_item = None
                if row_item is not None:
                    self._apply_item_theme(
                        row_item,
                        "studio_theme_feature_active"
                        if feature_id == active
                        else "studio_theme_feature_row",
                    )
                    if callable(caption_font):
                        caption_font(row_item)
                    if callable(tip_adder):
                        tip_adder(row_item, self._feature_tooltip(feature))
            elif callable(add_text):
                try:
                    add_text(
                        self._feature_row_label(feature),
                        wrap=wrap,
                        parent=row_parent,
                    )
                except Exception:  # pragma: no cover - DPG missing
                    pass
        self._sync_feature_controls()
        self._sync_feature_row_styles()
        self._sync_feature_detail()

    # ------------------------------------------------------------------
    # 3D contour guides
    # ------------------------------------------------------------------
    def _feature_guide_geometries(self) -> List[Tuple[str, Any, str, Dict[str, Any]]]:
        o3d = getattr(self, "o3d", None)
        if o3d is None:
            return []
        features, selected = self._feature_state()
        active = str(getattr(self, "_feature_active_id", "") or "")
        if not features or (not selected and not active):
            return []
        if not bool(getattr(self, "_feature_overlay_enabled", True)):
            return []
        state = getattr(self, "state", None)
        layers = getattr(state, "layers", None)
        if isinstance(layers, Mapping) and not bool(layers.get("workpiece", True)):
            # Feature guides belong to the workpiece layer; hiding the part
            # must hide its contours too.
            return []
        guide_points: List[np.ndarray] = []
        guide_lines: List[np.ndarray] = []
        guide_colors: List[Tuple[float, float, float]] = []
        offset_count = 0
        for feature in features:
            if not isinstance(feature, Mapping):
                continue
            feature_id = str(feature.get("id", ""))
            if feature_id not in selected and feature_id != active:
                continue
            raw_points = feature.get("points")
            if raw_points is None:
                continue
            points = np.asarray(raw_points, dtype=float).reshape(-1, 3)
            if len(points) < 3:
                continue
            normal = np.asarray(
                feature.get("normal", (0.0, 0.0, 1.0)), dtype=float
            ).reshape(3)
            length = float(np.linalg.norm(normal))
            if length > 1e-9:
                # Sit just above the surface so the outline does not z-fight.
                points = points + (normal / length) * 0.25
            color = _ACTIVE_GUIDE_COLOR if feature_id == active else _SELECTED_GUIDE_COLOR
            count = len(points)
            indices = np.arange(count)
            segments = np.stack([indices, (indices + 1) % count], axis=1)
            segments = segments + offset_count
            guide_points.append(points)
            guide_lines.append(segments)
            guide_colors.extend([color] * count)
            offset_count += count
        if not guide_lines:
            return []
        try:
            lineset = o3d.geometry.LineSet()
            lineset.points = o3d.utility.Vector3dVector(
                np.vstack(guide_points).astype(np.float64)
            )
            lineset.lines = o3d.utility.Vector2iVector(
                np.vstack(guide_lines).astype(np.int32)
            )
            lineset.colors = o3d.utility.Vector3dVector(
                np.asarray(guide_colors, dtype=np.float64)
            )
        except Exception:  # pragma: no cover - degenerate geometry
            return []
        return [("__feature_guides__", lineset, "unlitLine", {"line_width": 4.0})]

    def _add_feature_overlay(self) -> List[str]:
        """Adds the current feature guides during a scene rebuild."""
        names: List[str] = []
        add = getattr(self, "_add_material", None)
        if not callable(add):
            self._feature_guide_names = names
            return names
        for name, geometry, shader, options in self._feature_guide_geometries():
            try:
                add(name, geometry, shader, **options)
            except Exception:  # pragma: no cover - renderer unavailable
                continue
            boxes = getattr(self, "_prop_boxes", None)
            if isinstance(boxes, dict):
                boxes.pop(name, None)
            names.append(name)
        self._feature_guide_names = list(names)
        return names

    def _sync_feature_overlay(self) -> None:
        """Replaces the feature contour overlay without rebuilding the scene."""
        self._scene_dirty = True
        scene = getattr(self, "scene", None)
        if scene is None:
            return
        previous = list(getattr(self, "_feature_guide_names", None) or [])
        remove = getattr(scene, "remove_geometry", None)
        props = getattr(self, "_added_props", None)
        boxes = getattr(self, "_prop_boxes", None)
        for name in previous:
            if callable(remove):
                try:
                    remove(name)
                except Exception:  # pragma: no cover - absent geometry
                    pass
            if isinstance(props, dict):
                props.pop(name, None)
            if isinstance(boxes, dict):
                boxes.pop(name, None)
        new_names = self._add_feature_overlay()
        prop_names = getattr(self, "_workpiece_prop_names", None)
        if isinstance(prop_names, list):
            for name in previous:
                if name in prop_names:
                    prop_names.remove(name)
            prop_names.extend(new_names)
        cache = getattr(self, "_object_transforms_applied", None)
        if isinstance(cache, dict):
            cache.pop("workpiece", None)

    # ------------------------------------------------------------------
    # Loading & extraction
    # ------------------------------------------------------------------
    def _load_cad_features(
        self, path: str, translation: Optional[Any] = None
    ) -> None:
        """Extracts the CAD feature list after import (never raises)."""
        features: List[Dict[str, Any]] = []
        error = ""
        offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        if translation is not None:
            try:
                offset = tuple(float(value) for value in translation)
            except (TypeError, ValueError):
                offset = (0.0, 0.0, 0.0)
        if path:
            try:
                features = cad_features.extract_features(path, translation=offset)
            except Exception as exc:  # feature parsing must not block import
                features = []
                error = f"{type(exc).__name__}: {exc}"
        self._cad_features = list(features)
        self._feature_parse_error = error
        self._selected_feature_ids = {
            str(item.get("id", "")) for item in features if item.get("id")
        }
        self._feature_active_id = (
            str(features[0].get("id", "")) if features else ""
        )
        self._feature_plan_reports = {}
        self._feature_filter_kind = "all"
        self._feature_search_text = ""
        self._feature_sort_mode = "area_desc"
        dpg = getattr(self, "dpg", None)
        set_value = getattr(dpg, "set_value", None)
        checker = getattr(self, "_has_item", None)
        if callable(set_value) and (
            not callable(checker) or checker("input_feature_search")
        ):
            try:
                set_value("input_feature_search", "")
            except Exception:  # pragma: no cover - item absent
                pass
        self._populate_feature_list()
        self._sync_feature_summary()
        self._sync_feature_detail()
        self._sync_feature_overlay()

    def _on_extract_features(self) -> None:
        """Re-runs feature extraction for the currently loaded part."""
        path = str(getattr(self.state, "part_path", "") or "")
        if not path:
            self._status_hint = "请先导入 CAD 模型"
            self._refresh_labels()
            return
        self._load_cad_features(path, getattr(self, "_part_translation", None))
        count = len(getattr(self, "_cad_features", None) or [])
        error = str(getattr(self, "_feature_parse_error", "") or "")
        if error:
            self._status_hint = f"特征解析失败：{error}"
        else:
            self._status_hint = f"已解析 {count} 个特征"
        self._refresh_labels()

    # ------------------------------------------------------------------
    # Selection callbacks
    # ------------------------------------------------------------------
    def _ensure_feature_method(self) -> bool:
        """Switches the planning method to FMQ when a feature is chosen."""
        method = str(getattr(self.state, "planning_method", "normal_raster"))
        if method == "feature_fmq":
            return False
        apply = getattr(self, "_apply", None)
        if callable(apply):
            try:
                apply({"kind": "planning_method", "value": "feature_fmq"})
            except Exception:  # pragma: no cover - bare test workspace
                return False
        refresher = getattr(self, "_refresh_labels", None)
        if callable(refresher):
            try:
                refresher()
            except Exception:  # pragma: no cover - bare test workspace
                pass
        return True

    def _set_all_features_selected(self, selected: bool) -> None:
        features, chosen = self._feature_state()
        ids = {
            str(item.get("id", ""))
            for item in features
            if isinstance(item, Mapping) and item.get("id")
        }
        chosen.clear()
        if selected:
            chosen.update(ids)
        self._sync_feature_checkboxes()
        self._sync_feature_summary()
        self._sync_feature_detail()
        self._sync_feature_overlay()

    def _on_features_all(self) -> None:
        self._set_all_features_selected(True)
        self._refresh_labels()

    def _on_features_none(self) -> None:
        self._set_all_features_selected(False)
        self._refresh_labels()

    def _on_features_invert(self) -> None:
        visible_ids = {
            str(item.get("id", ""))
            for item in self._visible_features()
            if item.get("id")
        }
        _features, chosen = self._feature_state()
        for feature_id in visible_ids:
            if feature_id in chosen:
                chosen.discard(feature_id)
            else:
                chosen.add(feature_id)
        self._sync_feature_checkboxes()
        self._sync_feature_summary()
        self._sync_feature_overlay()
        self._refresh_labels()

    def _on_feature_toggle(
        self, _sender: Any = None, app_data: Any = None, user_data: Any = None
    ) -> None:
        feature_id = str(user_data or "")
        if not feature_id:
            return
        features, chosen = self._feature_state()
        if not any(str(item.get("id", "")) == feature_id for item in features):
            return
        checked = bool(app_data)
        if checked:
            chosen.add(feature_id)
        else:
            chosen.discard(feature_id)
        self._feature_active_id = feature_id
        if checked:
            if self._ensure_feature_method():
                self._status_hint = "已勾选特征：规划方法切换为「特征测量质量（FMQ）」"
        self._sync_feature_checkboxes()
        self._sync_feature_row_styles()
        self._sync_feature_detail()
        self._sync_feature_summary()
        self._sync_feature_overlay()
        refresher = getattr(self, "_refresh_labels", None)
        if callable(refresher):
            try:
                refresher()
            except Exception:  # pragma: no cover - bare test workspace
                pass

    def _on_feature_row_clicked(
        self, _sender: Any = None, app_data: Any = None, user_data: Any = None
    ) -> None:
        feature_id = str(user_data or "")
        if self._feature_by_id(feature_id) is None:
            return
        self._feature_active_id = feature_id
        self._sync_feature_row_styles()
        self._sync_feature_detail()
        self._sync_feature_overlay()

    def _on_feature_only_clicked(self) -> None:
        feature = self._active_feature()
        if feature is None:
            self._status_hint = "请先在特征列表中选择一行"
            self._refresh_labels()
            return
        feature_id = str(feature.get("id", ""))
        _features, chosen = self._feature_state()
        chosen.clear()
        chosen.add(feature_id)
        if self._ensure_feature_method():
            self._status_hint = f"仅选特征 {feature_id}：规划方法切换为「特征测量质量（FMQ）」"
        else:
            self._status_hint = f"仅选特征 {feature_id}"
        self._sync_feature_checkboxes()
        self._sync_feature_summary()
        self._sync_feature_detail()
        self._sync_feature_overlay()
        self._refresh_labels()

    def _on_feature_focus_clicked(self) -> None:
        feature = self._active_feature()
        if feature is None:
            self._status_hint = "请先在特征列表中选择一行"
            self._refresh_labels()
            return
        try:
            center = np.asarray(
                feature.get("center", (0.0, 0.0, 0.0)), dtype=float
            ).reshape(3)
            getter = getattr(self, "_workpiece_transform", None)
            transform = (
                np.asarray(getter(), dtype=float)
                if callable(getter)
                else np.eye(4, dtype=float)
            )
            if transform.shape == (4, 4):
                world = center @ transform[:3, :3].T + transform[:3, 3]
            else:
                world = center
        except Exception:
            world = np.asarray(feature.get("center", (0.0, 0.0, 0.0)), dtype=float).reshape(3)
        size = float(max(feature.get("size_mm") or [10.0]))
        distance = float(np.clip(max(size, 10.0) * 4.5, 180.0, 2000.0))
        self._center = world.copy()
        self._center_home = world.copy()
        self._distance = distance
        self._scene_dirty = True
        self._status_hint = f"聚焦特征 {feature.get('id', '?')}"
        self._refresh_labels()

    # ------------------------------------------------------------------
    # Filter / search / sort callbacks
    # ------------------------------------------------------------------
    def _on_feature_filter_changed(
        self, _sender: Any = None, app_data: Any = None, _user_data: Any = None
    ) -> None:
        label = str(app_data or "")
        base = label.split(" (")[0].strip()
        kind = "all"
        if base and base != "全部":
            for key, text in cad_features.FEATURE_KIND_LABELS.items():
                if text == base:
                    kind = key
                    break
        self._feature_filter_kind = kind
        self._populate_feature_list()
        self._sync_feature_summary()

    def _on_feature_search_changed(
        self, _sender: Any = None, app_data: Any = None, _user_data: Any = None
    ) -> None:
        self._feature_search_text = str(app_data or "")
        self._populate_feature_list()
        self._sync_feature_summary()

    def _on_feature_sort_clicked(self) -> None:
        current = str(getattr(self, "_feature_sort_mode", "area_desc") or "area_desc")
        try:
            index = _SORT_MODES.index(current)
        except ValueError:
            index = 0
        self._feature_sort_mode = _SORT_MODES[(index + 1) % len(_SORT_MODES)]
        self._populate_feature_list()
        self._sync_feature_summary()

    def _on_feature_overlay_toggled(
        self, _sender: Any = None, app_data: Any = None, _user_data: Any = None
    ) -> None:
        self._feature_overlay_enabled = bool(app_data)
        self._sync_feature_overlay()
        self._status_hint = (
            "特征轮廓高亮：开" if self._feature_overlay_enabled else "特征轮廓高亮：关"
        )
        refresher = getattr(self, "_refresh_labels", None)
        if callable(refresher):
            try:
                refresher()
            except Exception:  # pragma: no cover - bare test workspace
                pass
