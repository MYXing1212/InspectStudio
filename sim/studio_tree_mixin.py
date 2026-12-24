"""Scene tree panel, trajectory-point branch and its edits, tree
filter/selection and the object inspector.

Split out of ``sim.studio_gui._StudioWorkspace`` (2026-12-20 audit, D5).
Methods are unchanged; they run on the workspace instance (``self``) and
rely on the attributes it initialises.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from sim import (
    plan_edit,
    robot_kinematics,
    sensor_views,
    studio_layout,
    studio_state,
    studio_ui,
)
from sim.studio_constants import (  # noqa: F401
    _TREE_FOOTER_H,
    _layer_group,
    _scene_subsystem,
    _tree_primary_label,
)

__all__ = ["StudioTreeMixin"]


class StudioTreeMixin:
    """Scene tree, trajectory-point branch and inspector."""

    def _tree_summary(self) -> str:
        """Header count for the scene tree: groups and leaf rows below them."""
        groups = studio_state.TREE_GROUPS
        leaves = sum(len(members) for members in groups.values())
        return f"{len(groups)} 组 · {leaves} 项"

    def _build_tree_panel(self, width: int = 340, height: int = 700) -> None:
        """Left scene tree, built the way industrial simulation shells do it.

        Three hierarchy cues stack before any label is read:

        * each subsystem group owns a **tinted header band** (its own hue over
          the raised panel surface) carrying the disclosure chevron, the
          subsystem badge, a body-font name with its member count, and the
          whole-group eye at the right edge;
        * leaf rows drop to the caption tier on a tight pitch, indented so the
          box-drawing guide column hangs exactly under the chevron, with the
          subsystem badge repeating the group hue;
        * visibility lives in one compact **eye column pinned to the right**,
          the convention operators know from RoboDK / Process Simulate, instead
          of a body-font checkbox squatting in the middle of every row.

        A filter box narrows the tree live (matching groups auto-expand), and
        expand / collapse-all reach every group in one click.  Hidden objects
        stay listed but recede to the muted tier.  The header stays pinned and
        the tree body scrolls on its own.

        Groups and members still come from :data:`studio_state.SCENE_TREE` /
        :data:`studio_state.TREE_GROUPS` instead of a second hand-written copy,
        so a new layer can never appear in one place and be missing in the
        other.  The object inspector stays in the right panel.
        """
        dpg = self.dpg
        palette = studio_ui.PALETTE
        spacer = getattr(dpg, "add_spacer", None)
        inner = max(120, int(width) - 2 * studio_layout.WINDOW_PAD)
        name_w = studio_ui.tree_name_width(inner)
        with dpg.child_window(
            label="场景树",
            tag="tree_panel",
            width=width,
            height=height,
            border=True,
            no_scrollbar=True,
        ):
            with dpg.group(horizontal=True, tag="tree_header"):
                dpg.add_text("场景对象", tag="tree_panel_title")
                summary = dpg.add_text(
                    self._tree_summary(),
                    tag="tree_summary",
                    color=palette["text_muted"],
                )
                self._caption_font(summary)
            with dpg.group(horizontal=True, tag="tree_filter_row"):
                # The expand/collapse-all and import/reveal verbs live on the
                # Ribbon (工具 > 场景树 / 文件 / 视图), so the tree header keeps
                # only the live filter box; the hierarchy gets its vertical
                # room back.
                filter_box = dpg.add_input_text(
                    tag="tree_filter",
                    hint="筛选对象 / 图层…",
                    width=max(80, inner - 8),
                    callback=lambda _s, text, _u: self._apply_tree_filter(
                        str(text or "")
                    ),
                    user_data="tree_filter",
                )
                self._caption_font(filter_box)
                self._add_tip(
                    filter_box, "按名称 / 图层 / 节点 id 筛选，命中分组自动展开"
                )
            # Two chip rows: five type chips in one 260 px column clipped the
            # fifth label on a 150% scaled 1080p desktop.
            for row_index, chunk in enumerate(
                (studio_ui.TREE_TYPE_CHIPS[:3], studio_ui.TREE_TYPE_CHIPS[3:])
            ):
                with dpg.group(horizontal=True, tag=f"tree_chip_row_{row_index}"):
                    for offset, (label, _groups) in enumerate(chunk):
                        index = row_index * 3 + offset
                        chip = dpg.add_button(
                            label=label,
                            tag=f"tree_chip_{index}",
                            callback=lambda _s, _v, text=label: self._on_tree_chip(text),
                        )
                        self._caption_font(chip)
                        self._apply_tree_chip_theme(chip, label)
            with dpg.group(horizontal=True, tag="tree_action_row"):
                iso = dpg.add_button(
                    label="独显选中",
                    tag="btn_tree_isolate",
                    callback=self._on_tree_isolate,
                )
                self._caption_font(iso)
                self._add_tip(iso, "仅显示当前选中对象所在图层，隐藏其他（不改变过滤条件）")
                show_all = dpg.add_button(
                    label="全部显示",
                    tag="btn_tree_show_all",
                    callback=self._on_show_all_layers,
                )
                self._caption_font(show_all)
                self._add_tip(show_all, "恢复所有场景图层的可见性")
            part = dpg.add_text("工件：未导入", tag="part_path_text", wrap=inner)
            self._caption_font(part)
            # Lightweight guide pulse beside the workpiece node while the
            # scene has no imported part; cleared after a successful import.
            pulse = dpg.add_text(
                "● 待导入工件 — 点击 Ribbon「导入工件」或拖拽模型文件",
                tag="tree_workpiece_hint",
                color=palette["accent"],
                # One line is ~25 glyphs, the column holds ~12: without a wrap
                # the instruction was cut off mid-word at the panel edge.  The
                # tree body below measures its live y offset, so the extra
                # line moves the body down instead of pushing the footer out.
                wrap=inner,
                show=not bool(getattr(self.state, "part_path", "")),
            )
            self._caption_font(pulse)
            dpg.add_separator()
            # The body is its own scroll region: the header (title, filter,
            # import, reveal-all) never scrolls away while the hierarchy is long.
            with dpg.child_window(
                tag="tree_body",
                width=inner,
                height=self._tree_body_height(int(height)),
                border=False,
            ):
                self._apply_item_theme("tree_body", "studio_theme_tree_body")
                label_by_id = {item[0]: item[1] for item in studio_state.SCENE_TREE}
                layer_by_id = {item[0]: item[2] for item in studio_state.SCENE_TREE}
                for group_id, members in studio_state.TREE_GROUPS.items():
                    layers = studio_state.tree_group_layers(group_id)
                    group_label = label_by_id.get(group_id, group_id)
                    group_glyph = studio_ui.TREE_ICONS.get(group_id, "□")
                    group_tone = studio_ui.TREE_TONES.get(group_id, "text_dim")
                    with dpg.group(tag=f"tree_branch_{group_id}"):
                        # ---- tinted group band --------------------------
                        with dpg.child_window(
                            tag=f"tree_band_{group_id}",
                            width=inner,
                            height=studio_ui.TREE_BAND_H,
                            border=False,
                            no_scrollbar=True,
                        ):
                            self._apply_item_theme(
                                f"tree_band_{group_id}",
                                f"studio_theme_tree_band_{group_id}",
                            )
                            with dpg.group(
                                horizontal=True, tag=f"tree_group_row_{group_id}"
                            ):
                                # 2 px main-colour vertical bar on the left.
                                with dpg.child_window(
                                    tag=f"tree_band_bar_{group_id}",
                                    width=2,
                                    height=studio_ui.TREE_BAND_H - 4,
                                    border=False,
                                    no_scrollbar=True,
                                ):
                                    pass
                                self._apply_item_theme(
                                    f"tree_band_bar_{group_id}",
                                    "studio_theme_tree_bar",
                                )
                                chevron = dpg.add_button(
                                    label=studio_ui.TREE_CHEVRON_OPEN,
                                    tag=f"tree_expand_{group_id}",
                                    width=studio_ui.TREE_CHEVRON_W,
                                    callback=lambda _s, _v, g: self._toggle_tree_group(g),
                                    user_data=group_id,
                                )
                                self._apply_item_theme(
                                    chevron, "studio_theme_tree_chevron"
                                )
                                self._caption_font(chevron)
                                self._add_tip(chevron, f"展开 / 收起「{group_label}」")
                                g_icon = dpg.add_text(
                                    group_glyph,
                                    color=palette[group_tone],
                                    tag=f"tree_gicon_{group_id}",
                                )
                                self._caption_font(g_icon)
                                self._add_tip(g_icon, group_label)
                                group_headline = _tree_primary_label(group_label)
                                group_sel = dpg.add_selectable(
                                    label=f"{group_headline} · {len(members)}",
                                    width=name_w,
                                    tag=f"tree_sel_{group_id}",
                                    callback=lambda _s, _v, n: self._on_tree_select(n),
                                    user_data=group_id,
                                )
                                self._add_tip(
                                    group_sel,
                                    f"{group_label}：{len(members)} 个子项，点击选中该组",
                                )
                                box = dpg.add_checkbox(
                                    tag=f"tree_group_{group_id}",
                                    # A group eye is "on" only when every member
                                    # is drawn: arm parts have their own switches
                                    # on top of the shared layer.
                                    default_value=studio_state.tree_group_visible(
                                        self.state, group_id
                                    ),
                                    callback=lambda _s, v, g: self._apply(
                                        {"kind": "tree_group", "name": g, "value": v}
                                    ),
                                    user_data=group_id,
                                )
                                self._caption_font(box)
                                self._apply_item_theme(box, "studio_theme_tree_eye")
                                self._add_tip(
                                    box, f"{group_label}：整组显示 / 隐藏（{len(members)} 项）"
                                )
                        # ---- indented leaves ----------------------------
                        with dpg.group(tag=f"tree_children_{group_id}"):
                            last_index = len(members) - 1
                            for index, node_id in enumerate(members):
                                layer = layer_by_id.get(node_id, "")
                                label = label_by_id.get(node_id, node_id)
                                headline = _tree_primary_label(label)
                                tone = studio_ui.TREE_TONES.get(layer, "text_dim")
                                glyph = studio_ui.TREE_ICONS.get(layer, "□")
                                elbow = (
                                    studio_ui.TREE_BRANCH_LAST
                                    if index == last_index
                                    else studio_ui.TREE_BRANCH
                                )
                                with dpg.group(
                                    horizontal=True, tag=f"tree_row_{node_id}"
                                ):
                                    if spacer is not None:
                                        spacer(width=studio_ui.TREE_INDENT)
                                    guide = dpg.add_button(
                                        label=elbow,
                                        tag=f"tree_elbow_{node_id}",
                                        width=studio_ui.TREE_ELBOW_W,
                                    )
                                    self._apply_item_theme(
                                        guide, "studio_theme_tree_elbow"
                                    )
                                    self._caption_font(guide)
                                    icon = dpg.add_text(
                                        glyph,
                                        color=palette[tone],
                                        tag=f"tree_icon_{node_id}",
                                    )
                                    self._caption_font(icon)
                                    row_sel = dpg.add_selectable(
                                        label=headline,
                                        width=name_w,
                                        tag=f"tree_sel_{node_id}",
                                        callback=lambda _s, _v, n: self._on_tree_select(n),
                                        user_data=node_id,
                                    )
                                    self._caption_font(row_sel)
                                    self._add_tip(row_sel, f"{label} · 图层 {layer}")
                                    box = dpg.add_checkbox(
                                        tag=f"tree_chk_{node_id}",
                                        # Arm base / link rows have their own
                                        # switch; all other rows follow the
                                        # layer.  tree_node_visible resolves
                                        # both so the initial tick and the
                                        # _sync_tree_checks refresh agree.
                                        default_value=studio_state.tree_node_visible(
                                            self.state, node_id
                                        ),
                                        # DPG's run_callbacks passes (sender,
                                        # app_data, user_data) for a 3-parameter
                                        # callback; user_data is the node id.
                                        callback=lambda _s, v, n: self._apply(
                                            {
                                                "kind": "tree_visibility",
                                                "name": n,
                                                "value": v,
                                            }
                                        ),
                                        user_data=node_id,
                                    )
                                    self._caption_font(box)
                                    self._apply_item_theme(
                                        box, "studio_theme_tree_eye"
                                    )
                                    if node_id in studio_state.ARM_PART_NODES:
                                        box_tip = (
                                            f"{label}：仅显示 / 隐藏此部件"
                                            "（整组开关在分组行）"
                                        )
                                    elif node_id == "arm_tool":
                                        box_tip = (
                                            f"{label}：显示 / 隐藏法兰上的 Scanner"
                                        )
                                    else:
                                        box_tip = f"{label}：显示 / 隐藏"
                                    self._add_tip(box, box_tip)
                            if group_id == "root_path":
                                # The planned waypoints live under the 轨迹 group
                                # as an expandable branch; row children are
                                # rebuilt from the payload whenever it changes.
                                self._build_trajectory_tree_branch(inner, name_w)
            # Fixed bottom status strip outside the scrolling tree body so
            # it never consumes hierarchy height or scrolls away.
            with dpg.child_window(
                tag="tree_footer",
                width=inner,
                height=_TREE_FOOTER_H,
                border=False,
                no_scrollbar=True,
            ):
                self._apply_item_theme("tree_footer", "studio_theme_status_dim")
                selected = dpg.add_text(
                    "选中：未选择", tag="tree_selected_text", wrap=inner
                )
                self._caption_font(selected)
                hint = dpg.add_text(
                    "STL / OBJ / PLY / STEP / IGES",
                    color=palette["text_muted"],
                    wrap=inner,
                )
                self._caption_font(hint)

    def _build_trajectory_tree_branch(self, inner: int, name_w: int) -> None:
        """Builds the expandable 「轨迹点」 branch under the 轨迹 group.

        The parent row shows a disclosure chevron, a badge and the live point
        count; its child rows (one per planned waypoint, built on demand by
        :meth:`_rebuild_trajectory_tree`) show ``P01 (x, y, z)`` in the same
        sensor frame the 3D canvas draws.
        """
        dpg = self.dpg
        palette = studio_ui.PALETTE
        spacer = getattr(dpg, "add_spacer", None)
        self._tree_name_width = int(name_w)
        self._tp_rows = 0
        self._tp_registries = []
        self._tp_row_labels = []
        tone = studio_ui.TREE_TONES.get("path", "ok")
        row_w = max(80, int(name_w) - studio_ui.TREE_INDENT)
        try:
            with dpg.group(tag="tree_tp_branch"):
                with dpg.group(horizontal=True, tag="tree_tp_parent_row"):
                    if spacer is not None:
                        spacer(width=studio_ui.TREE_INDENT)
                    chevron = dpg.add_button(
                        label=(
                            studio_ui.TREE_CHEVRON_OPEN
                            if getattr(self, "_tp_expanded", True)
                            else studio_ui.TREE_CHEVRON_CLOSED
                        ),
                        tag="tree_tp_expand",
                        width=studio_ui.TREE_CHEVRON_W,
                        callback=self._toggle_trajectory_tree,
                    )
                    self._apply_item_theme(chevron, "studio_theme_tree_chevron")
                    self._caption_font(chevron)
                    self._add_tip(chevron, "展开 / 收起轨迹点列表")
                    icon = dpg.add_text(
                        "◇",
                        color=palette[tone],
                        tag="tree_tp_icon",
                    )
                    self._caption_font(icon)
                    title = dpg.add_selectable(
                        label="轨迹点 · 0",
                        width=row_w,
                        tag="tree_tp_title",
                        callback=self._toggle_trajectory_tree,
                    )
                    self._caption_font(title)
                    self._add_tip(
                        title,
                        "规划轨迹的测量点：展开查看每个点的传感器位置 (mm)；"
                        "单击选中，双击跳转到该点，右键可编辑 / 插入 / 删除",
                    )
                with dpg.group(
                    tag="tree_tp_rows",
                    show=bool(getattr(self, "_tp_expanded", True)),
                ):
                    pass
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _displayed_trajectory(self) -> Mapping[str, Any]:
        """Trajectory block with waypoint poses re-projected onto the model."""
        payload = getattr(self, "payload", None)
        if not isinstance(payload, Mapping):
            return {}
        trajectory = payload.get("trajectory_payload")
        if not isinstance(trajectory, Mapping):
            return {}
        display = getattr(self, "_display_trajectory_payload", None)
        if display is None:
            return trajectory
        try:
            projected = display(trajectory)
        except Exception:  # pragma: no cover - malformed payload block
            return trajectory
        return projected if isinstance(projected, Mapping) else trajectory

    @staticmethod
    def _trajectory_positions_from(
        trajectory: Mapping[str, Any],
    ) -> List[Tuple[float, float, float]]:
        """Sensor-frame (x, y, z) in mm for every waypoint of ``trajectory``."""
        waypoints = (
            trajectory.get("waypoints") if isinstance(trajectory, Mapping) else None
        )
        positions: List[Tuple[float, float, float]] = []
        if not isinstance(waypoints, Sequence) or isinstance(
            waypoints, (str, bytes)
        ):
            return positions
        for waypoint in waypoints:
            position = (0.0, 0.0, 0.0)
            if isinstance(waypoint, Mapping):
                pose = waypoint.get("sensor_pose")
                if isinstance(pose, Mapping):
                    raw = pose.get("position_mm")
                    if (
                        isinstance(raw, Sequence)
                        and not isinstance(raw, (str, bytes))
                        and len(raw) >= 3
                    ):
                        try:
                            position = (
                                float(raw[0]),
                                float(raw[1]),
                                float(raw[2]),
                            )
                        except (TypeError, ValueError):
                            pass
            positions.append(position)
        return positions

    def _trajectory_point_positions(self) -> List[Tuple[float, float, float]]:
        """Positions of every planned waypoint as the 3D canvas displays them."""
        return self._trajectory_positions_from(self._displayed_trajectory())

    def _tp_row_label(self, index: int, position: Sequence[float]) -> str:
        """One tree row: ``P01 (x, y, z)`` with whole millimetres."""
        return (
            f"P{index + 1:02d} ({position[0]:.0f}, "
            f"{position[1]:.0f}, {position[2]:.0f})"
        )

    def _tp_row_tooltip(
        self,
        index: int,
        position: Sequence[float],
        trajectory: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Multi-line tooltip: full coordinates, joints, provenance, hints."""
        source = trajectory if isinstance(trajectory, Mapping) else self._displayed_trajectory()
        waypoints = source.get("waypoints") if isinstance(source, Mapping) else None
        total = int(getattr(self, "_tp_rows", 0) or 0)
        if total <= 0 and isinstance(waypoints, Sequence):
            total = len(waypoints)
        lines = [f"轨迹点 P{index + 1:02d} / {max(total, index + 1)}"]
        lines.append(
            "传感器位置 (mm)："
            f"({float(position[0]):.2f}, {float(position[1]):.2f}, {float(position[2]):.2f})"
        )
        if (
            isinstance(waypoints, Sequence)
            and not isinstance(waypoints, (str, bytes))
            and 0 <= index < len(waypoints)
        ):
            waypoint = waypoints[index]
            if isinstance(waypoint, Mapping):
                q_values = waypoint.get("q_rad")
                if (
                    isinstance(q_values, Sequence)
                    and q_values
                    and not isinstance(q_values, (str, bytes))
                ):
                    try:
                        degrees = " / ".join(
                            f"{math.degrees(float(value)):.1f}°"
                            for value in q_values
                        )
                        lines.append(f"关节角：{degrees}")
                    except (TypeError, ValueError):
                        pass
                source_index = waypoint.get("source_pose_index")
                if source_index is not None:
                    lines.append(f"来源位姿 #{source_index}")
        edit = source.get("local_edit") if isinstance(source, Mapping) else None
        if isinstance(edit, Mapping) and edit.get("edited"):
            lines.append(
                f"本地编辑 第 {int(edit.get('revision', 0) or 0)} 版："
                "未经规划器碰撞 / 覆盖校验"
            )
        lines.append("双击：跳转到此轨迹点；右键：编辑 / 插入 / 删除")
        return "\n".join(lines)

    def _rebuild_trajectory_tree(self) -> None:
        """Rebuilds the trajectory-point rows from the current payload."""
        dpg = getattr(self, "dpg", None)
        delete_item = getattr(dpg, "delete_item", None)
        set_value = getattr(dpg, "set_value", None)
        trajectory = self._displayed_trajectory()
        positions = self._trajectory_positions_from(trajectory)
        count = len(positions)
        self._tp_rows = count
        self._tp_row_labels = [
            self._tp_row_label(index, position)
            for index, position in enumerate(positions)
        ]
        if delete_item is None or not self._has_item("tree_tp_rows"):
            # Static / minimal fake DPG: keep the header count truthful and
            # skip row creation (the real build always has delete_item).
            self._set_tp_title(count)
            return
        for registry in list(getattr(self, "_tp_registries", ()) or ()):
            try:
                delete_item(registry)
            except Exception:
                pass
        self._tp_registries = []
        try:
            delete_item("tree_tp_rows", children_only=True)
        except Exception:
            return
        selected = getattr(self, "_tp_selected", None)
        if selected is not None:
            try:
                selected = int(selected)
            except (TypeError, ValueError):
                selected = None
        if selected is None or not (0 <= selected < count):
            state = getattr(self, "state", None)
            # ``station_index`` 0 is a valid station: never fold it into the
            # ``-1`` sentinel with ``or``.
            raw_station = getattr(state, "station_index", -1)
            try:
                station_index = int(raw_station) if raw_station is not None else -1
            except (TypeError, ValueError):
                station_index = -1
            selected = station_index if 0 <= station_index < count else None
        self._tp_selected = selected
        group = getattr(dpg, "group", None)
        add_button = getattr(dpg, "add_button", None)
        add_text = getattr(dpg, "add_text", None)
        add_selectable = getattr(dpg, "add_selectable", None)
        add_registry = getattr(dpg, "add_item_handler_registry", None)
        add_click = getattr(dpg, "add_item_clicked_handler", None)
        add_double = getattr(dpg, "add_item_double_clicked_handler", None)
        bind_handler = getattr(dpg, "bind_item_handler_registry", None)
        spacer = getattr(dpg, "add_spacer", None)
        right_button = getattr(dpg, "mvMouseButton_Right", 1)
        left_button = getattr(dpg, "mvMouseButton_Left", 0)
        palette = studio_ui.PALETTE
        tone = studio_ui.TREE_TONES.get("path", "ok")
        name_w = max(
            80,
            int(getattr(self, "_tree_name_width", 200)) - studio_ui.TREE_INDENT,
        )
        if None in (group, add_button, add_text, add_selectable):
            self._set_tp_title(count)
            return
        try:
            for index, position in enumerate(positions):
                elbow_tag = f"tree_tp_elbow_{index}"
                icon_tag = f"tree_tp_icon_{index}"
                select_tag = f"tree_tp_sel_{index}"
                registry_tag = f"tree_tp_registry_{index}"
                registry_ready = False
                if (
                    add_registry is not None
                    and add_click is not None
                    and add_double is not None
                    and bind_handler is not None
                ):
                    try:
                        add_registry(tag=registry_tag)
                        add_click(
                            button=right_button,
                            parent=registry_tag,
                            callback=self._on_trajectory_point_right_click,
                            user_data=index,
                        )
                        add_double(
                            button=left_button,
                            parent=registry_tag,
                            callback=self._on_trajectory_point_double_click,
                            user_data=index,
                        )
                        registry_ready = True
                        self._tp_registries.append(registry_tag)
                    except Exception:
                        registry_ready = False
                        try:
                            delete_item(registry_tag)
                        except Exception:
                            pass
                elbow = (
                    studio_ui.TREE_BRANCH_LAST
                    if index == count - 1
                    else studio_ui.TREE_BRANCH
                )
                # Parent the row under the persistent container: rows are
                # created after _build_tree_panel, so without an explicit
                # parent DearPyGui would attach them to the root window and
                # delete_item("tree_tp_rows", children_only=True) / show=False
                # on the container would not reach them.
                with group(
                    horizontal=True,
                    tag=f"tree_tp_row_{index}",
                    parent="tree_tp_rows",
                ):
                    if spacer is not None:
                        spacer(width=studio_ui.TREE_INDENT * 2)
                    guide = add_button(
                        label=elbow,
                        tag=elbow_tag,
                        width=studio_ui.TREE_ELBOW_W,
                    )
                    self._apply_item_theme(guide, "studio_theme_tree_elbow")
                    self._caption_font(guide)
                    icon = add_text(
                        "→",
                        color=palette[tone],
                        tag=icon_tag,
                    )
                    self._caption_font(icon)
                    active = selected is not None and int(selected) == index
                    row = add_selectable(
                        label=self._tp_row_labels[index],
                        width=name_w,
                        tag=select_tag,
                        default_value=active,
                        callback=lambda _s, _v, idx=index: self._on_trajectory_point_click(
                            int(idx)
                        ),
                        user_data=index,
                    )
                    self._caption_font(row)
                    self._add_tip(
                        row, self._tp_row_tooltip(index, position, trajectory)
                    )
                    self._apply_item_theme(
                        select_tag,
                        "studio_theme_tree_selected"
                        if active
                        else "studio_theme_section",
                    )
                if registry_ready:
                    try:
                        bind_handler(select_tag, registry_tag)
                    except Exception:  # pragma: no cover - depends on DPG build
                        pass
        except Exception:  # pragma: no cover - depends on DPG build
            pass
        self._set_tp_title(count)
        self._apply_trajectory_tree_open()
        filter_text = getattr(self, "_tree_filter_text", "") or ""
        if filter_text:
            self._apply_tree_filter(filter_text)

    def _set_tp_title(self, count: int) -> None:
        """Writes the point count into the 「轨迹点」 header row.

        The row is a selectable, whose visible text is its *label*; its value
        is the selected flag.  ``set_value`` with the caption left the real
        window reading "轨迹点 · 0" beside two planned points.
        """
        configure = getattr(self.dpg, "configure_item", None)
        if configure is None or not self._has_item("tree_tp_title"):
            return
        try:
            configure("tree_tp_title", label=f"轨迹点 · {int(count)}")
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _toggle_trajectory_tree(self, *_args: Any) -> None:
        """Expands or collapses the trajectory-point rows in the scene tree."""
        self._tp_expanded = not bool(getattr(self, "_tp_expanded", True))
        self._apply_trajectory_tree_open()

    def _apply_trajectory_tree_open(self) -> None:
        configure = getattr(getattr(self, "dpg", None), "configure_item", None)
        if configure is None:
            return
        expanded = bool(getattr(self, "_tp_expanded", True))
        updates = (
            ("tree_tp_rows", {"show": expanded}),
            (
                "tree_tp_expand",
                {
                    "label": (
                        studio_ui.TREE_CHEVRON_OPEN
                        if expanded
                        else studio_ui.TREE_CHEVRON_CLOSED
                    )
                },
            ),
        )
        for tag, kwargs in updates:
            try:
                configure(tag, **kwargs)
            except Exception:  # pragma: no cover - depends on DPG build
                pass

    def _sync_trajectory_point_selection(self) -> None:
        """Highlights the selected trajectory-point row (and only it)."""
        dpg = getattr(self, "dpg", None)
        set_value = getattr(dpg, "set_value", None)
        exists = getattr(dpg, "does_item_exist", None)
        selected = getattr(self, "_tp_selected", None)
        for index in range(int(getattr(self, "_tp_rows", 0) or 0)):
            tag = f"tree_tp_sel_{index}"
            if exists is not None:
                try:
                    if not exists(tag):
                        continue
                except Exception:
                    continue
            active = selected is not None and int(selected) == index
            if set_value is not None:
                try:
                    set_value(tag, active)
                except Exception:
                    pass
            self._apply_item_theme(
                tag,
                "studio_theme_tree_selected" if active else "studio_theme_section",
            )

    def _tp_index_from_sender(self, sender: Any) -> Optional[int]:
        """Extracts the row index from a ``tree_tp_*_<n>`` tag."""
        digits = ""
        for char in reversed(str(sender or "")):
            if char.isdigit():
                digits = char + digits
            else:
                break
        if not digits:
            return None
        try:
            return int(digits)
        except ValueError:
            return None

    def _on_trajectory_point_click(self, index: Any) -> None:
        """Single click: selects the row without moving the scene."""
        try:
            position = int(index)
        except (TypeError, ValueError):
            return
        positions = self._trajectory_point_positions()
        if not (0 <= position < len(positions)):
            return
        self._tp_selected = position
        self._sync_trajectory_point_selection()
        point = positions[position]
        set_value = getattr(getattr(self, "dpg", None), "set_value", None)
        if set_value is not None:
            try:
                set_value(
                    "tree_selected_text",
                    f"选中：轨迹点 P{position + 1:02d} "
                    f"({point[0]:.1f}, {point[1]:.1f}, {point[2]:.1f}) mm",
                )
            except Exception:
                pass
        self._status_hint = (
            f"已选中轨迹点 P{position + 1:02d}：双击跳转到该点，右键可编辑 / 插入 / 删除"
        )
        refresh = getattr(self, "_refresh_labels", None)
        if refresh is not None:
            try:
                refresh()
            except Exception:  # pragma: no cover - bare test workspace
                pass

    def _on_trajectory_point_double_click(
        self, _sender: Any = None, _app_data: Any = None, user_data: Any = None
    ) -> None:
        """Double click: queues a jump; pump() moves the arm and previews."""
        try:
            position = int(user_data)
        except (TypeError, ValueError):
            position = self._tp_index_from_sender(_sender)
        if position is None or position < 0:
            return
        self._queue_command(f"tp_jump:{position}")

    def _on_trajectory_point_right_click(
        self, _sender: Any = None, _app_data: Any = None, user_data: Any = None
    ) -> None:
        """Right click: records the row; pump() positions and shows the menu."""
        try:
            position = int(user_data)
        except (TypeError, ValueError):
            position = self._tp_index_from_sender(_sender)
        if position is None or position < 0:
            return
        self._tp_selected = position
        self._tp_menu_index = position
        self._tp_menu_request = True
        self._sync_trajectory_point_selection()
        self._status_hint = f"轨迹点 P{position + 1:02d}：请选择右键菜单中的操作"
        refresh = getattr(self, "_refresh_labels", None)
        if refresh is not None:
            try:
                refresh()
            except Exception:  # pragma: no cover - bare test workspace
                pass

    def _build_trajectory_popups(self) -> None:
        """Creates the trajectory-point context menu and position editor once."""
        dpg = self.dpg
        window = getattr(dpg, "window", None)
        if window is None:
            return
        add_item = getattr(dpg, "add_menu_item", None)
        if add_item is not None:
            try:
                with window(
                    label="轨迹点",
                    tag="tp_context_menu",
                    popup=True,
                    show=False,
                    autosize=True,
                    no_title_bar=True,
                    no_move=True,
                    no_resize=True,
                    no_collapse=True,
                    no_scrollbar=True,
                ):
                    for label, action in (
                        ("跳转到此轨迹点", "tp_jump"),
                        ("更新为当前位姿", "tp_update_current"),
                        ("编辑位置…", "tp_edit_position"),
                        ("", ""),
                        ("在此点之前插入当前位姿", "tp_insert_before"),
                        ("在此点之后插入当前位姿", "tp_insert_after"),
                        ("", ""),
                        ("删除此轨迹点", "tp_delete"),
                    ):
                        if not action:
                            separator = getattr(dpg, "add_separator", None)
                            if separator is not None:
                                separator()
                            continue
                        add_item(
                            label=label,
                            callback=lambda *_a, act=action: self._on_tp_menu(act),
                        )
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        try:
            with window(
                label="编辑轨迹点位置",
                tag="tp_edit_window",
                show=False,
                width=360,
                height=250,
                pos=(300, 200),
                no_collapse=True,
            ):
                dpg.add_text(
                    "输入传感器目标位置 (mm)，保持当前朝向；应用后重新求解 IK 并更新轨迹。",
                    wrap=330,
                )
                add_input = getattr(dpg, "add_input_float", None)
                if add_input is not None:
                    for axis, text in (("x", "X (mm)"), ("y", "Y (mm)"), ("z", "Z (mm)")):
                        with dpg.group(horizontal=True):
                            dpg.add_text(text)
                            add_input(
                                tag=f"tp_edit_{axis}",
                                default_value=0.0,
                                format="%.2f",
                                step=1.0,
                                width=200,
                            )
                dpg.add_text("", tag="tp_edit_status", wrap=330)
                add_button = getattr(dpg, "add_button", None)
                if add_button is not None:
                    with dpg.group(horizontal=True):
                        add_button(
                            label="应用",
                            tag="tp_edit_apply_btn",
                            width=100,
                            callback=lambda: self._queue_command("tp_edit_apply"),
                        )
                        add_button(
                            label="取消",
                            tag="tp_edit_cancel_btn",
                            width=100,
                            callback=lambda: self._queue_command("tp_edit_cancel"),
                        )
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _on_tp_menu(self, action: Any) -> None:
        """Context-menu click: hide the menu and queue the chosen operation."""
        index = getattr(self, "_tp_menu_index", None)
        self._hide_trajectory_popup()
        if index is None:
            return
        try:
            value = int(index)
        except (TypeError, ValueError):
            return
        self._queue_command(f"{str(action)}:{value}")

    def _hide_trajectory_popup(self) -> None:
        configure = getattr(getattr(self, "dpg", None), "configure_item", None)
        if configure is None:
            return
        try:
            configure("tp_context_menu", show=False)
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _pump_trajectory_menu(self) -> None:
        """Shows the right-click menu at the pointer (DPG has no open_popup)."""
        if not getattr(self, "_tp_menu_request", False):
            return
        self._tp_menu_request = False
        dpg = getattr(self, "dpg", None)
        configure = getattr(dpg, "configure_item", None)
        if configure is None:
            return
        if not self._has_item("tp_context_menu"):
            return
        pos = self._pointer()
        if pos is None:
            return
        x, y = pos
        try:
            configure("tp_context_menu", pos=(int(x), int(y)), show=True)
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _set_trajectory_hint(self, text: str, *, level: Optional[str] = None) -> None:
        """Operator-facing outcome line for a trajectory edit (never raises)."""
        self._status_hint = str(text)
        if level:
            log = getattr(self, "_log_event", None)
            if log is not None:
                try:
                    log(level, self._status_hint, source="trajectory")
                except Exception:
                    pass
        refresh = getattr(self, "_refresh_labels", None)
        if refresh is not None:
            try:
                refresh()
            except Exception:  # pragma: no cover - bare test workspace
                pass

    def _handle_trajectory_command(self, command: str) -> None:
        """Runs one queued trajectory-point command on the render thread."""
        name, _sep, raw_index = str(command).partition(":")
        try:
            index = int(raw_index) if raw_index != "" else -1
        except (TypeError, ValueError):
            index = -1
        if name == "tp_jump":
            self._jump_to_trajectory_point(index)
        elif name in ("tp_update_current", "tp_insert_before", "tp_insert_after"):
            snapshot = self._current_pose_snapshot()
            if snapshot is None:
                self._set_trajectory_hint(
                    "当前没有可用位姿：无法写入轨迹点", level="WARN"
                )
                return
            if name == "tp_update_current":
                self._apply_local_trajectory_edit(
                    "replace",
                    index,
                    snapshot["q_rad"],
                    sensor_pose=snapshot["sensor_pose"],
                    link_frames=snapshot["link_frames"],
                    description=f"已用当前位姿更新轨迹点 P{index + 1:02d}",
                )
                return
            target = index + 1 if name == "tp_insert_after" else index
            where = "之后" if name == "tp_insert_after" else "之前"
            self._apply_local_trajectory_edit(
                "insert",
                target,
                snapshot["q_rad"],
                sensor_pose=snapshot["sensor_pose"],
                link_frames=snapshot["link_frames"],
                description=f"已在轨迹点 P{index + 1:02d} {where}插入当前位姿",
            )
        elif name == "tp_delete":
            self._apply_local_trajectory_edit(
                "remove",
                index,
                description=f"已删除轨迹点 P{index + 1:02d}",
            )
        elif name == "tp_edit_position":
            self._open_tp_edit_window(index)
        elif name == "tp_edit_apply":
            self._apply_tp_edit_window()
        elif name == "tp_edit_cancel":
            self._close_tp_edit_window()
            self._set_trajectory_hint("已取消轨迹点位置编辑")
        else:
            self._set_trajectory_hint(f"未知的轨迹点命令：{command}")

    def _jump_to_trajectory_point(self, index: Any) -> None:
        """Moves the arm, timeline cursor and previews to one trajectory point."""
        try:
            position = int(index)
        except (TypeError, ValueError):
            return
        positions = self._trajectory_point_positions()
        if not (0 <= position < len(positions)):
            self._set_trajectory_hint("轨迹点不存在：无法跳转", level="WARN")
            return
        state = getattr(self, "state", None)
        if state is not None and int(getattr(state, "station_count", 0) or 0) != len(positions):
            state.station_count = len(positions)
        self._apply({"kind": "station_index", "value": position})
        # With a URDF the station pose writer already seeks the timeline; the
        # no-URDF path relies on the timeline frame alone, so seek explicitly.
        try:
            self._sync_timeline_to_station(position)
        except Exception:  # pragma: no cover - bare test workspace
            pass
        self._tp_selected = position
        self._sync_trajectory_point_selection()
        point = positions[position]
        set_value = getattr(getattr(self, "dpg", None), "set_value", None)
        if set_value is not None:
            try:
                set_value(
                    "tree_selected_text",
                    f"选中：轨迹点 P{position + 1:02d} "
                    f"({point[0]:.1f}, {point[1]:.1f}, {point[2]:.1f}) mm",
                )
            except Exception:
                pass
        self._scene_dirty = True
        queue = getattr(self, "_queue_previews", None)
        if queue is not None:
            queue()
        self._status_hint = f"已定位到轨迹点 P{position + 1:02d}"
        refresh = getattr(self, "_refresh_labels", None)
        if refresh is not None:
            try:
                refresh()
            except Exception:  # pragma: no cover - bare test workspace
                pass

    def _current_pose_snapshot(self) -> Optional[Dict[str, Any]]:
        """The pose currently shown on the canvas, in payload conventions.

        With a URDF the chain is the teaching model's forward kinematics and
        the last frame is composed with ``flange_to_sensor`` so it is the
        sensor frame the planner stores; without one the displayed chain is
        already the payload convention (its last frame *is* the sensor).
        """
        kin = getattr(self, "_robot_kin", None)
        state = getattr(self, "state", None)
        if (
            kin is not None
            and state is not None
            and len(getattr(state, "joint_angles", ()) or ()) == kin.dof
        ):
            q = [float(value) for value in state.joint_angles]
            try:
                raw = [
                    np.asarray(frame, dtype=float)
                    for frame in kin.link_frames(np.asarray(q, dtype=float))
                ]
                if not raw:
                    return None
                sensor = raw[-1] @ self._flange_to_sensor_matrix()
            except Exception:  # pragma: no cover - malformed kinematics
                return None
            frames = [frame.tolist() for frame in raw]
            frames[-1] = sensor.tolist()
            quaternion = sensor_views._matrix_to_quaternion(sensor[:3, :3])
            return {
                "q_rad": q,
                "link_frames": frames,
                "sensor_pose": {
                    "position_mm": [float(value) for value in sensor[:3, 3]],
                    "orientation": {
                        "qw": float(quaternion[0]),
                        "qx": float(quaternion[1]),
                        "qy": float(quaternion[2]),
                        "qz": float(quaternion[3]),
                    },
                },
            }
        try:
            raw_frames = self._current_frames()
        except Exception:  # pragma: no cover - partially built workspace
            raw_frames = []
        if not raw_frames:
            return None
        try:
            chain = [np.asarray(frame, dtype=float) for frame in raw_frames]
            sensor = chain[-1]
            if sensor.shape != (4, 4) or not np.all(np.isfinite(sensor)):
                return None
            frames = [frame.tolist() for frame in chain]
        except Exception:  # pragma: no cover - malformed frames
            return None
        q_values: List[float] = []
        frame = getattr(self, "_timeline_frame", None)
        if isinstance(frame, Mapping):
            candidate = frame.get("q_rad")
            if isinstance(candidate, Sequence) and not isinstance(
                candidate, (str, bytes)
            ):
                try:
                    q_values = [float(value) for value in candidate]
                except (TypeError, ValueError):
                    q_values = []
        if not q_values:
            payload = getattr(self, "payload", None)
            stations = (
                payload.get("station_joint_angles") if isinstance(payload, Mapping) else None
            ) or []
            station_index = int(getattr(state, "station_index", 0) or 0)
            if isinstance(stations, Sequence) and 0 <= station_index < len(stations):
                candidate = stations[station_index]
                if isinstance(candidate, Sequence) and not isinstance(
                    candidate, (str, bytes)
                ):
                    try:
                        q_values = [float(value) for value in candidate]
                    except (TypeError, ValueError):
                        q_values = []
        if not q_values and state is not None:
            q_values = [float(value) for value in (state.joint_angles or ())]
        quaternion = sensor_views._matrix_to_quaternion(sensor[:3, :3])
        return {
            "q_rad": q_values,
            "link_frames": frames,
            "sensor_pose": {
                "position_mm": [float(value) for value in sensor[:3, 3]],
                "orientation": {
                    "qw": float(quaternion[0]),
                    "qx": float(quaternion[1]),
                    "qy": float(quaternion[2]),
                    "qz": float(quaternion[3]),
                },
            },
        }

    def _displayed_waypoint_joints(self, index: int) -> Optional[List[float]]:
        """Joint vector of waypoint ``index`` (displayed block, station fallback)."""
        trajectory = self._displayed_trajectory()
        waypoints = trajectory.get("waypoints") if isinstance(trajectory, Mapping) else None
        if (
            isinstance(waypoints, Sequence)
            and not isinstance(waypoints, (str, bytes))
            and 0 <= index < len(waypoints)
        ):
            waypoint = waypoints[index]
            if isinstance(waypoint, Mapping):
                candidate = waypoint.get("q_rad")
                if (
                    isinstance(candidate, Sequence)
                    and candidate
                    and not isinstance(candidate, (str, bytes))
                ):
                    try:
                        return [float(value) for value in candidate]
                    except (TypeError, ValueError):
                        return None
        payload = getattr(self, "payload", None)
        stations = (
            payload.get("station_joint_angles") if isinstance(payload, Mapping) else None
        ) or []
        if isinstance(stations, Sequence) and 0 <= index < len(stations):
            candidate = stations[index]
            if isinstance(candidate, Sequence) and candidate:
                try:
                    return [float(value) for value in candidate]
                except (TypeError, ValueError):
                    return None
        return None

    def _open_tp_edit_window(self, index: Any) -> None:
        """Opens the sensor-position editor for one trajectory point."""
        kin = getattr(self, "_robot_kin", None)
        if kin is None:
            self._set_trajectory_hint(
                "需要先加载 URDF 才能按位置编辑轨迹点", level="WARN"
            )
            return
        try:
            position = int(index)
        except (TypeError, ValueError):
            return
        positions = self._trajectory_point_positions()
        if not (0 <= position < len(positions)):
            self._set_trajectory_hint("轨迹点不存在：无法编辑", level="WARN")
            return
        point = positions[position]
        dpg = getattr(self, "dpg", None)
        set_value = getattr(dpg, "set_value", None)
        if set_value is not None:
            for axis, value in zip("xyz", point):
                try:
                    set_value(f"tp_edit_{axis}", float(value))
                except Exception:
                    pass
            try:
                set_value(
                    "tp_edit_status",
                    f"轨迹点 P{position + 1:02d}：输入传感器目标位置 (mm)，"
                    "保持当前朝向；应用后重新求解 IK 并更新轨迹。",
                )
            except Exception:
                pass
        self._tp_edit_index = position
        configure = getattr(dpg, "configure_item", None)
        if configure is not None:
            try:
                configure("tp_edit_window", show=True)
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        self._set_trajectory_hint(f"正在编辑轨迹点 P{position + 1:02d} 的位置")

    def _set_tp_edit_status(self, text: str) -> None:
        set_value = getattr(getattr(self, "dpg", None), "set_value", None)
        if set_value is not None:
            try:
                set_value("tp_edit_status", str(text))
            except Exception:
                pass

    def _close_tp_edit_window(self, reset_index: bool = True) -> None:
        configure = getattr(getattr(self, "dpg", None), "configure_item", None)
        if configure is not None:
            try:
                configure("tp_edit_window", show=False)
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        if reset_index:
            self._tp_edit_index = None

    def _apply_tp_edit_window(self) -> None:
        """Reads the three position fields and applies the IK-moved waypoint."""
        index = getattr(self, "_tp_edit_index", None)
        if index is None:
            self._set_trajectory_hint("未打开轨迹点位置编辑窗口", level="WARN")
            return
        dpg = getattr(self, "dpg", None)
        get_value = getattr(dpg, "get_value", None)
        coordinates: List[float] = []
        error = ""
        for axis in "xyz":
            value = None
            if get_value is not None:
                try:
                    value = get_value(f"tp_edit_{axis}")
                except Exception:
                    value = None
            try:
                number = float(value)
            except (TypeError, ValueError):
                error = f"{axis.upper()} 坐标无效：请输入数值 (mm)"
                break
            if not math.isfinite(number):
                error = f"{axis.upper()} 坐标无效：请输入有限数值 (mm)"
                break
            coordinates.append(number)
        if not error:
            ok, detail = self._edit_trajectory_point_position(index, coordinates)
            if ok:
                self._set_tp_edit_status(f"已应用：{detail}")
                self._close_tp_edit_window(reset_index=True)
                return
            error = detail or "编辑失败"
        self._set_tp_edit_status(error)
        self._set_trajectory_hint(error, level="WARN")

    def _edit_trajectory_point_position(
        self, index: Optional[int], xyz: Sequence[float]
    ) -> Tuple[bool, str]:
        """Moves one waypoint to sensor position ``xyz`` (mm), holding its orientation.

        Returns ``(True, detail)`` on success (the payload is already updated)
        or ``(False, reason)`` with an operator-facing Chinese message.
        """
        kin = getattr(self, "_robot_kin", None)
        if kin is None:
            return False, "需要先加载 URDF 才能按位置编辑轨迹点"
        if index is None:
            return False, "未选择要编辑的轨迹点"
        try:
            position = int(index)
        except (TypeError, ValueError):
            return False, "未选择要编辑的轨迹点"
        positions = self._trajectory_point_positions()
        if not (0 <= position < len(positions)):
            return False, "轨迹点不存在：无法编辑"
        try:
            target = [float(value) for value in xyz]
        except (TypeError, ValueError):
            return False, "请输入有效的数值坐标 (mm)"
        if len(target) != 3 or not all(math.isfinite(value) for value in target):
            return False, "请输入有效的数值坐标 (mm)"
        q_seed = self._displayed_waypoint_joints(position)
        if q_seed is None or len(q_seed) != kin.dof:
            return False, "轨迹点缺少关节角，无法求解 IK"
        try:
            flange_to_sensor = self._flange_to_sensor_matrix()
            seed_frames = kin.link_frames(np.asarray(q_seed, dtype=float))
            sensor_now = np.asarray(seed_frames[-1], dtype=float) @ flange_to_sensor
            target_sensor = np.eye(4, dtype=float)
            target_sensor[:3, :3] = sensor_now[:3, :3]
            target_sensor[:3, 3] = target
            target_flange = target_sensor @ np.linalg.inv(flange_to_sensor)
            target_rpy = robot_kinematics.rpy_from_rotation(target_flange[:3, :3])
            result = kin.inverse_kinematics(
                target_flange[:3, 3].tolist(), list(target_rpy), seed=q_seed
            )
        except Exception as exc:  # pragma: no cover - defensive
            return False, f"IK 求解失败：{type(exc).__name__}: {exc}"
        if not result.success:
            return (
                False,
                f"IK 未收敛：位置误差 {float(result.position_error_mm):.1f} mm"
                "（目标可能超出工作空间）",
            )
        q_new = [float(value) for value in result.q]
        limits = getattr(getattr(self, "state", None), "joint_limits", None) or []
        for joint_index, value in enumerate(q_new):
            if joint_index < len(limits):
                low = float(limits[joint_index][0])
                high = float(limits[joint_index][1])
                if value < low - 1e-6 or value > high + 1e-6:
                    return False, f"IK 解超出关节 {joint_index + 1} 限位，未应用"
        try:
            raw = [
                np.asarray(frame, dtype=float)
                for frame in kin.link_frames(np.asarray(q_new, dtype=float))
            ]
            sensor_new = raw[-1] @ flange_to_sensor
            frames = [frame.tolist() for frame in raw]
            frames[-1] = sensor_new.tolist()
            quaternion = sensor_views._matrix_to_quaternion(sensor_new[:3, :3])
        except Exception as exc:  # pragma: no cover - defensive
            return False, f"正运动学复核失败：{type(exc).__name__}: {exc}"
        sensor_pose = {
            "position_mm": [float(value) for value in sensor_new[:3, 3]],
            "orientation": {
                "qw": float(quaternion[0]),
                "qx": float(quaternion[1]),
                "qy": float(quaternion[2]),
                "qz": float(quaternion[3]),
            },
        }
        applied = self._apply_local_trajectory_edit(
            "replace",
            position,
            q_new,
            sensor_pose=sensor_pose,
            link_frames=frames,
            description=f"已按位置编辑轨迹点 P{position + 1:02d}",
        )
        if not applied:
            hint = str(getattr(self, "_status_hint", "") or "编辑失败")
            return False, hint
        return True, (
            f"P{position + 1:02d} → "
            f"({target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f}) mm"
        )

    def _apply_local_trajectory_edit(
        self,
        op: str,
        index: Any,
        q_rad: Optional[Sequence[float]] = None,
        *,
        sensor_pose: Optional[Mapping[str, Any]] = None,
        link_frames: Optional[Sequence[Any]] = None,
        description: str = "",
    ) -> bool:
        """Applies one local waypoint edit (replace / insert / remove).

        The edit is explicitly *unverified*: :mod:`sim.plan_edit` marks the
        payload, closes the export gate and re-seeds the view model; no plan
        bundle is auto-exported and no collision / coverage claim survives.
        """
        payload = getattr(self, "payload", None)
        if not isinstance(payload, Mapping) or not isinstance(payload, dict):
            self._set_trajectory_hint("当前没有可编辑的规划轨迹", level="WARN")
            return False
        trajectory = payload.get("trajectory_payload")
        waypoints = (
            trajectory.get("waypoints") if isinstance(trajectory, Mapping) else None
        )
        if not isinstance(waypoints, (list, tuple)) or not waypoints:
            self._set_trajectory_hint("当前没有可编辑的规划轨迹", level="WARN")
            return False
        controller = getattr(getattr(self, "view_model", None), "controller", None)
        if getattr(controller, "planning", False):
            self._set_trajectory_hint(
                "规划任务进行中：请等待完成或取消后再编辑轨迹点", level="WARN"
            )
            return False
        try:
            edit_index = int(index)
        except (TypeError, ValueError):
            self._set_trajectory_hint("编辑失败：轨迹点索引无效", level="WARN")
            return False
        try:
            if op == "replace":
                new_payload = plan_edit.replace_waypoint(
                    payload,
                    edit_index,
                    q_rad,
                    sensor_pose=sensor_pose,
                    link_frames=link_frames,
                )
            elif op == "insert":
                new_payload = plan_edit.insert_waypoint(
                    payload,
                    edit_index,
                    q_rad,
                    sensor_pose=sensor_pose,
                    link_frames=link_frames,
                )
            elif op == "remove":
                new_payload = plan_edit.remove_waypoint(payload, edit_index)
            else:
                self._set_trajectory_hint(f"编辑失败：未知操作 {op}", level="WARN")
                return False
        except ValueError as exc:
            self._set_trajectory_hint(f"编辑失败：{exc}", level="WARN")
            return False
        except Exception as exc:  # pragma: no cover - defensive
            self._set_trajectory_hint(
                f"编辑失败：{type(exc).__name__}: {exc}", level="ERROR"
            )
            return False
        new_trajectory = new_payload.get("trajectory_payload") or {}
        new_count = len(new_trajectory.get("waypoints") or [])
        if new_count <= 0:
            self._set_trajectory_hint("编辑失败：编辑后轨迹为空", level="WARN")
            return False
        payload.update(dict(new_payload))
        self._scene_signature_cache = None
        self._timeline_frame = None
        self._vm_cursor_key = None
        self._vm_last_hud = None
        self._vm_pending = None
        self._vm_last_tick = 0.0
        self._vm_scrub_until = 0.0
        if op == "remove":
            target = min(max(0, edit_index), new_count - 1)
        else:
            target = min(max(0, edit_index), new_count - 1)
        state = getattr(self, "state", None)
        if state is not None:
            state.station_count = new_count
            state.station_index = target
            state.last_action = f"trajectory_edit:{op}:{edit_index}"
        self._tp_selected = target
        try:
            from inspect_studio.studio_view_model import StudioViewModel

            vm = StudioViewModel()
            vm.seed_plan(payload)
            self.view_model = vm
        except Exception as exc:  # pragma: no cover - defensive
            log = getattr(self, "_log_event", None)
            if log is not None:
                try:
                    log("WARN", f"轨迹编辑后的结果模型未更新：{exc}", source="trajectory")
                except Exception:
                    pass
        self._vm_cursor_key = None
        self._vm_last_hud = None
        self._timeline_frame = None
        self._vm_pending = None
        try:
            if getattr(self, "_robot_kin", None) is not None:
                self._sync_station_pose(align_cursor=True)
            else:
                self._sync_timeline_to_station(target)
        except Exception:  # pragma: no cover - bare test workspace
            pass
        self._scene_dirty = True
        self._score_final_dirty = True
        reset_scan = getattr(self, "_reset_scan_overlay", None)
        if reset_scan is not None:
            try:
                reset_scan()
            except Exception:
                pass
        queue = getattr(self, "_queue_previews", None)
        if queue is not None:
            queue()
        rebuild = getattr(self, "_rebuild_trajectory_tree", None)
        if rebuild is not None:
            rebuild()
        self._status_hint = (
            f"{description or '本地编辑'}"
            "（本地编辑：未经规划器碰撞 / 覆盖 / 仿真校验）"
        )
        log = getattr(self, "_log_event", None)
        if log is not None:
            try:
                log("INFO", self._status_hint, source="trajectory")
            except Exception:
                pass
        refresh = getattr(self, "_refresh_labels", None)
        if refresh is not None:
            try:
                refresh()
            except Exception:  # pragma: no cover - bare test workspace
                pass
        return True

    def _toggle_tree_group(self, group_id: Any) -> None:
        """Collapses or expands one subsystem group in the scene tree."""
        group_id = str(group_id)
        collapsed = set(getattr(self, "_tree_collapsed_groups", ()) or ())
        if group_id in collapsed:
            collapsed.discard(group_id)
        else:
            collapsed.add(group_id)
        self._tree_collapsed_groups = collapsed
        self._apply_tree_group_open(group_id)

    def _apply_tree_group_open(self, group_id: str) -> None:
        """Mirrors the collapsed set onto the chevron label and child rows."""
        group_id = str(group_id)
        collapsed = group_id in (getattr(self, "_tree_collapsed_groups", ()) or ())
        configure = getattr(self.dpg, "configure_item", None)
        if configure is None:  # pragma: no cover - very old DPG / test double
            return
        updates = (
            (
                f"tree_children_{group_id}",
                {"show": not collapsed},
            ),
            (
                f"tree_expand_{group_id}",
                {
                    "label": (
                        studio_ui.TREE_CHEVRON_CLOSED
                        if collapsed
                        else studio_ui.TREE_CHEVRON_OPEN
                    )
                },
            ),
        )
        for tag, kwargs in updates:
            try:
                configure(tag, **kwargs)
            except Exception:  # pragma: no cover - depends on DPG build
                pass

    def _set_all_tree_groups(self, open_it: bool) -> None:
        """Expand / collapse every subsystem group in one click."""
        groups = set(studio_state.TREE_GROUPS)
        self._tree_collapsed_groups = set() if open_it else groups
        for group_id in studio_state.TREE_GROUPS:
            self._apply_tree_group_open(group_id)
        self._tp_expanded = bool(open_it)
        self._apply_trajectory_tree_open()
        # A live filter owns the open state of matching groups; re-apply it so
        # the two controls never disagree about what is on screen.
        self._apply_tree_filter(getattr(self, "_tree_filter_text", "") or "")

    def _apply_tree_chip_theme(self, item: Any, label: str) -> None:
        """Highlights only the active type chip (colour + glyph, not colour)."""
        active = getattr(self, "_tree_type_filter", "全部") == label
        theme = "studio_theme_tabsel_plan_on" if active else "studio_theme_ghost"
        self._apply_item_theme(item, theme)
        configure = getattr(self.dpg, "configure_item", None)
        if configure is not None:
            try:
                configure(item, label=f"● {label}" if active else label)
            except Exception:  # pragma: no cover - depends on DPG build
                pass

    def _on_tree_chip(self, label: str) -> None:
        """Applies a scene-tree type filter chip (does not change visibility)."""
        self._tree_type_filter = str(label)
        for index, (name, _groups) in enumerate(studio_ui.TREE_TYPE_CHIPS):
            if self._has_item(f"tree_chip_{index}"):
                self._apply_tree_chip_theme(f"tree_chip_{index}", name)
        self._apply_tree_filter(getattr(self, "_tree_filter_text", "") or "")
        self._status_hint = f"场景树筛选：{label}"

    def _on_tree_isolate(self) -> None:
        """Isolates the selected object's layer (industrial 'Isolate')."""
        node = str(getattr(self.state, "selected", "") or "")
        layer = next(
            (item[2] for item in studio_state.SCENE_TREE if item[0] == node), ""
        )
        if not layer:
            self._status_hint = "独显：请先在场景树或 3D 视口中选中一个对象"
            self._refresh_labels()
            return
        for key in list(self.state.layers):
            self.state.layers[key] = (key == layer)
        for part in studio_state.ARM_PART_NODES:
            getattr(self.state, "arm_parts")[part] = True
        self._sync_tree_checks()
        self._scene_dirty = True
        self._queue_previews()
        self._status_hint = f"独显：{layer}（其余图层已隐藏）"
        self._refresh_labels()

    def _apply_tree_filter(self, text: str) -> None:
        """Narrows the tree to rows whose name / layer / id contains ``text``.

        Matching groups auto-expand while the filter is live; clearing it
        restores both the full row set and the operator's collapsed groups.
        The header count switches to ``匹配 n / total`` so the filter never
        silently hides half the scene.
        """
        text = str(text or "").strip().lower()
        self._tree_filter_text = text
        dpg = self.dpg
        configure = getattr(dpg, "configure_item", None)
        if configure is None:  # pragma: no cover - very old DPG / test double
            return
        label_by_id = {item[0]: item[1] for item in studio_state.SCENE_TREE}
        layer_by_id = {item[0]: item[2] for item in studio_state.SCENE_TREE}
        tp_labels = list(getattr(self, "_tp_row_labels", []) or [])
        tp_total = len(tp_labels)
        tp_hits: List[int] = []
        for row_index, row_label in enumerate(tp_labels):
            haystack = " ".join(
                (
                    "轨迹点 轨迹 point waypoint tp",
                    f"p{row_index + 1:02d}",
                    f"p{row_index + 1}",
                    str(row_label),
                )
            ).lower()
            if not text or text in haystack:
                tp_hits.append(row_index)
        chip = getattr(self, "_tree_type_filter", "全部")
        allowed_groups = set(studio_ui.tree_groups_for_chip(chip))
        has_tp_rows = self._has_item("tree_tp_rows")
        matched = 0
        for group_id, members in studio_state.TREE_GROUPS.items():
            if group_id not in allowed_groups:
                try:
                    configure(f"tree_branch_{group_id}", show=False)
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
                continue
            hits = []
            for node_id in members:
                label = label_by_id.get(node_id, node_id)
                haystack = " ".join(
                    (
                        node_id,
                        label,
                        _tree_primary_label(label),
                        layer_by_id.get(node_id, ""),
                    )
                ).lower()
                if not text or text in haystack:
                    hits.append(node_id)
            matched += len(hits)
            group_tp_hits = tp_hits if group_id == "root_path" else []
            try:
                configure(
                    f"tree_branch_{group_id}",
                    show=bool(hits) or bool(group_tp_hits) or not text,
                )
                for node_id in members:
                    configure(
                        f"tree_row_{node_id}", show=not text or node_id in hits
                    )
                if text:
                    configure(
                        f"tree_children_{group_id}",
                        show=bool(hits) or bool(group_tp_hits),
                    )
                    configure(
                        f"tree_expand_{group_id}",
                        label=studio_ui.TREE_CHEVRON_OPEN,
                    )
            except Exception:  # pragma: no cover - depends on DPG build
                pass
            if group_id == "root_path" and has_tp_rows:
                try:
                    configure("tree_tp_branch", show=bool(group_tp_hits) or not text)
                    for row_index in range(tp_total):
                        configure(
                            f"tree_tp_row_{row_index}",
                            show=not text or row_index in group_tp_hits,
                        )
                    if text:
                        configure("tree_tp_rows", show=bool(group_tp_hits))
                        configure(
                            "tree_tp_expand",
                            label=studio_ui.TREE_CHEVRON_OPEN,
                        )
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
            if not text:
                self._apply_tree_group_open(group_id)
        if not text:
            self._apply_trajectory_tree_open()
        elif has_tp_rows:
            matched += len(tp_hits)
        leaves = sum(len(members) for members in studio_state.TREE_GROUPS.values())
        if has_tp_rows:
            leaves += tp_total
        set_value = getattr(dpg, "set_value", None)
        if set_value is not None:
            try:
                note = f"匹配 {matched} / {leaves}" if text else self._tree_summary()
                if chip != "全部":
                    note += f" · {chip}"
                set_value("tree_summary", note)
            except Exception:  # pragma: no cover - depends on DPG build
                pass

    def _tree_row_theme(self, node_id: str) -> str:
        """Selection wins over dimming; a fully hidden group/leaf recedes."""
        if str(getattr(self.state, "selected", "") or "") == str(node_id):
            return "studio_theme_tree_selected"
        if node_id in studio_state.TREE_GROUPS:
            # A group dims only when nothing below it is drawn; a partially
            # hidden group (e.g. one arm part off) stays readable.
            visible = studio_state.tree_group_any_visible(self.state, node_id)
        else:
            visible = studio_state.tree_node_visible(self.state, node_id)
        if not visible:
            return "studio_theme_tree_hidden"
        return "studio_theme_section"

    def _sync_tree_selection(self) -> None:
        """Highlights the whole tree row that owns the current selection.

        A checkbox tick is a *visibility* state; it must not double as "this
        is the object I am inspecting".  DearPyGui draws a selectable's
        selected state with the Header colour, so the per-item theme swaps a
        blue-grey row in and the neutral section theme back out.
        """
        set_value = getattr(self.dpg, "set_value", None)
        if set_value is None:
            return
        selected = str(getattr(self.state, "selected", "") or "")
        exists = getattr(self.dpg, "does_item_exist", None)
        for node_id, _label, _layer in studio_state.SCENE_TREE:
            tag = f"tree_sel_{node_id}"
            if exists is not None and not exists(tag):
                continue
            active = node_id == selected
            try:
                set_value(tag, active)
            except Exception:  # pragma: no cover - depends on DPG build
                pass
            self._apply_item_theme(tag, self._tree_row_theme(node_id))

    def _on_tree_select(self, node_id: str) -> None:
        self._apply({"kind": "select", "name": node_id})
        self._sync_tree_selection()
        label = next(
            (item[1] for item in studio_state.SCENE_TREE if item[0] == node_id),
            node_id,
        )
        self.dpg.set_value("tree_selected_text", f"选中：{label}")
        self._refresh_inspector()
        self._scene_dirty = True  # re-render on the next pump, not in a DPG callback

    def _on_inspector_visibility_toggle(self) -> None:
        """Visibility switch on the selected-object card."""
        node = str(getattr(self.state, "selected", "") or "")
        if not node:
            self._status_hint = "先在场景树或 3D 视口选中一个对象"
            self._refresh_labels()
            return
        if node in studio_state.TREE_GROUPS:
            # Flip the whole group: a partially hidden group comes back fully
            # on, a fully shown one goes fully off (same tri-state rule as the
            # tree header checkbox).
            self._apply(
                {
                    "kind": "tree_group",
                    "name": node,
                    "value": not studio_state.tree_group_visible(self.state, node),
                }
            )
        else:
            layer = next(
                (item[2] for item in studio_state.SCENE_TREE if item[0] == node),
                "",
            )
            if not layer and node not in studio_state.ARM_PART_NODES:
                return
            self._apply(
                {
                    "kind": "tree_visibility",
                    "name": node,
                    "value": not studio_state.tree_node_visible(self.state, node),
                }
            )
        self._refresh_inspector()

    def _refresh_inspector(self) -> None:
        """Writes the selected node's layer, visibility and world bounds.

        The same selection model drives the tree and the 3D picker: this panel
        is the read side of it, so an operator who clicked an object in the
        canvas sees exactly what the tree would have told them.
        """
        set_value = getattr(self.dpg, "set_value", None)
        if set_value is None:
            return
        node = str(getattr(self.state, "selected", "") or "")
        entry = next((item for item in studio_state.SCENE_TREE if item[0] == node), None)
        label = entry[1] if entry is not None else ""
        layer = entry[2] if entry is not None else ""
        # Empty-selection state collapses to one hint line instead of seven
        # blank inspector rows (P0 space / hierarchy).
        configure = getattr(self.dpg, "configure_item", None)
        if configure is not None:
            for tag, show in (
                ("inspector_empty_line", entry is None),
                ("inspector_details", entry is not None),
            ):
                if self._has_item(tag):
                    try:
                        configure(tag, show=bool(show))
                    except Exception:  # pragma: no cover - depends on DPG build
                        pass
        boxes = getattr(self, "_prop_boxes", None) or {}
        if node in studio_state.ARM_PART_NODES:
            # The base / link rows share the "arm" layer but own a part
            # switch; inspect only the members that row controls.
            members = [
                name for name in boxes if self._arm_part_of(name) == node
            ]
        else:
            members = [name for name in boxes if layer and _layer_group(name) == layer]
        if node in studio_state.TREE_GROUPS:
            visible = studio_state.tree_group_visible(self.state, node)
        elif layer or node in studio_state.ARM_PART_NODES:
            visible = studio_state.tree_node_visible(self.state, node)
        else:
            visible = False
        type_text = _scene_subsystem(node)
        box_text = "—"
        centre_text = "—"
        if members:
            lows = np.array([boxes[name][0] for name in members], dtype=float)
            highs = np.array([boxes[name][1] for name in members], dtype=float)
            size = highs.max(axis=0) - lows.min(axis=0)
            centre = 0.5 * (lows.min(axis=0) + highs.max(axis=0))
            box_text = f"{size[0]:.1f} × {size[1]:.1f} × {size[2]:.1f} mm"
            centre_text = f"({centre[0]:.1f}, {centre[1]:.1f}, {centre[2]:.1f}) mm"
        for tag, text in (
            ("inspector_name", f"名称：{label or '未选择'}"),
            ("inspector_type", f"类型：{type_text}"),
            ("inspector_layer", f"图层：{layer or '—'}（{len(members)} 个对象）"),
            ("inspector_visible", f"可见：{'是' if visible else '否'}"),
            ("inspector_box", f"包围盒：{box_text}"),
            ("inspector_pose", f"位姿中心：{centre_text}"),
        ):
            try:
                set_value(tag, text)
            except Exception:  # pragma: no cover - widget not built yet
                pass
        if self._has_item("chk_inspector_visible"):
            self._sync_switch("chk_inspector_visible", bool(visible))

    def _on_show_all_layers(self) -> None:
        """Recovery affordance: an operator who hid everything gets it back."""
        for layer in list(self.state.layers):
            studio_state.apply_action(
                self.state, {"kind": "layer", "name": layer, "value": True}
            )
        for node in studio_state.ARM_PART_NODES:
            studio_state.apply_action(
                self.state, {"kind": "tree_visibility", "name": node, "value": True}
            )
        self._sync_tree_checks()
        self._scene_dirty = True
        self._queue_previews()
        self._status_hint = "已显示全部图层"
        self._refresh_labels()

    def _sync_tree_checks(self) -> None:
        """Keeps the view-tab layer boxes, tree boxes and group rows in step."""
        dpg = self.dpg
        has_item = getattr(dpg, "does_item_exist", None)
        if has_item is None or has_item("chk_scan_reason_colors"):
            dpg.set_value(
                "chk_scan_reason_colors", bool(self.state.scan_reason_colors)
            )
        for layer_name, enabled in self.state.layers.items():
            for tag in (f"layer_chk_{layer_name}", f"obj_chk_{layer_name}"):
                if has_item is None or has_item(tag):
                    dpg.set_value(tag, enabled)
        for node_id, _label, layer in studio_state.SCENE_TREE:
            if not layer:
                continue
            tag = f"tree_chk_{node_id}"
            if has_item is None or has_item(tag):
                # Arm base / link rows have their own switch; all other rows
                # follow the layer.  Resolving both here keeps one source of
                # truth with the initial checkbox values.
                dpg.set_value(
                    tag, studio_state.tree_node_visible(self.state, node_id)
                )
        # A group row is "on" only when every member (layer and arm part) is
        # shown, which is what makes the click-to-toggle-all behaviour
        # predictable.
        for group_id in studio_state.TREE_GROUPS:
            tag = f"tree_group_{group_id}"
            if has_item is None or has_item(tag):
                dpg.set_value(
                    tag, studio_state.tree_group_visible(self.state, group_id)
                )
        # Hidden objects recede to the muted tier (name + badge), the way an
        # industrial tree greys out what the viewport is not drawing.  Cached
        # by state signature so a steady scene does not rebind 20 items/frame.
        signature = (
            str(getattr(self.state, "selected", "") or ""),
            tuple(sorted((k, bool(v)) for k, v in self.state.layers.items())),
            tuple(
                sorted(
                    (k, bool(v))
                    for k, v in (getattr(self.state, "arm_parts", None) or {}).items()
                )
            ),
        )
        if signature == getattr(self, "_tree_dim_sig", None):
            return
        self._tree_dim_sig = signature
        palette = studio_ui.PALETTE
        configure = getattr(dpg, "configure_item", None)
        for node_id, _label, layer in studio_state.SCENE_TREE:
            if not layer:
                continue
            hidden = not studio_state.tree_node_visible(self.state, node_id)
            self._apply_item_theme(f"tree_sel_{node_id}", self._tree_row_theme(node_id))
            if configure is not None and (has_item is None or has_item(f"tree_icon_{node_id}")):
                try:
                    configure(
                        f"tree_icon_{node_id}",
                        color=palette["text_muted"]
                        if hidden
                        else palette[studio_ui.TREE_TONES.get(layer, "text_dim")],
                    )
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
        for group_id in studio_state.TREE_GROUPS:
            hidden = not studio_state.tree_group_any_visible(self.state, group_id)
            self._apply_item_theme(f"tree_sel_{group_id}", self._tree_row_theme(group_id))
            if configure is not None and (has_item is None or has_item(f"tree_gicon_{group_id}")):
                try:
                    configure(
                        f"tree_gicon_{group_id}",
                        color=palette["text_muted"]
                        if hidden
                        else palette[studio_ui.TREE_TONES.get(group_id, "text_dim")],
                    )
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
