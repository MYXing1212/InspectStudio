"""Sensor preview dock widgets, the detached preview window, the
enlarged Tracker pair (zoom, overlays, matched table) and freezing.

Split out of ``sim.studio_gui._StudioWorkspace`` (2026-12-20 audit, D5).
Methods are unchanged; they run on the workspace instance (``self``) and
rely on the attributes it initialises.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from sim import (
    camera_sim,
    pair_zoom,
    preview_transform,
    studio_errors,
    studio_layout,
    studio_state,
    studio_ui,
)
from sim.studio_constants import (  # noqa: F401
    _DEFAULT_PREVIEW_GROUP,
    _FREEZE_BAR_H,
    _FREEZE_BAR_W,
    _MATCHED_TABLE_H,
    _MATCHED_TABLE_MARGIN,
    _PREVIEW_POPOUT_CAPTION_H,
    _PREVIEW_POPOUT_GAP,
    _PREVIEW_POPOUT_HEADER_H,
    _PREVIEW_SHORT_TITLES,
    _PREVIEW_H,
    _PREVIEW_TITLES,
    _PREVIEW_W,
    _SCENE_H,
    _SCENE_W,
    _VIEW_MODE_LABELS,
    _display_label,
    _resize_image,
)

__all__ = ["StudioPreviewMixin"]


class StudioPreviewMixin:
    """Preview dock, detached previews and the enlarged Tracker pair."""

    def _sync_freeze_bar(
        self, geo: Any, img_origin: Tuple[int, int], image_w: int
    ) -> None:
        """Pins the frozen tracker-pair bar to the top centre of the image.

        The bottom capsule already holds the transport controls and the
        return button; the marker toggles read as *properties of the picture
        itself*, so they float where the eye lands first -- opposite corner
        from the pose HUD, clear of the transport row.
        """
        configure = getattr(self.dpg, "configure_item", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if configure is None or (exists is not None and not exists("freeze_bar")):
            return
        # The bar belongs to an enlarged tracker *pair*: the freeze state, not a
        # widget query, says whether it is on screen -- the query lags the
        # ``show=True`` that was configured earlier in the same frame.
        shown = bool((getattr(self, "_canvas_freeze", None) or {}).get("pair"))
        if not shown:
            return
        bar_w = min(_FREEZE_BAR_W, max(300, int(image_w) - 24))
        bar_h = _FREEZE_BAR_H
        pos = (
            img_origin[0] + max(0, (int(image_w) - bar_w) // 2),
            img_origin[1] + 10,
        )
        try:
            configure(
                "freeze_bar",
                width=int(bar_w),
                height=int(bar_h),
                pos=[int(pos[0]), int(pos[1])],
            )
        except Exception:  # pragma: no cover - depends on DPG build
            pass
        self._sync_matched_table(img_origin, image_w)

    def _sync_matched_table(
        self, img_origin: Tuple[int, int], image_w: int
    ) -> None:
        """Pins the single matched-ID table to the canvas' bottom-left."""
        configure = getattr(self.dpg, "configure_item", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if configure is None or (exists is not None and not exists("matched_table")):
            return
        freeze = getattr(self, "_canvas_freeze", None) or {}
        if not bool(freeze.get("pair")):
            return
        pos = (
            img_origin[0] + _MATCHED_TABLE_MARGIN,
            img_origin[1] + max(0, int(getattr(self, "_scene_image_h", 0))
                               - _MATCHED_TABLE_H - _MATCHED_TABLE_MARGIN),
        )
        try:
            configure("matched_table", pos=[int(pos[0]), int(pos[1])])
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    @staticmethod
    def _rejection_note(detections: Mapping[str, Any]) -> str:
        """One-line reason why markers were dropped ('' when none were).

        A tracker that silently reports fewer targets than the plan expected
        looks like a bug; naming the dominant *image quality* reason (flat
        blob, partial occlusion, too small, below the quality score) turns it
        into a diagnosis.  Structural reasons -- the far side of the cage, a
        marker outside the frame -- are always large numbers and say nothing
        about extraction quality, so they stay in the detection record only.
        """
        rejected = detections.get("rejected") or {}
        labels = (
            ("flat", "过扁"),
            ("occluded", "遮挡"),
            ("small", "过小"),
            ("quality", "质量"),
        )
        parts = []
        for key, label in labels:
            try:
                count = int(rejected.get(key) or 0)
            except (TypeError, ValueError):
                continue
            if count:
                parts.append(f"{label}{count}")
        return " · 剔除 " + "、".join(parts) if parts else ""

    def _populate_matched_table(self) -> None:
        """Rebuilds the shared matched-ID table from the frozen detections.

        ``seq`` (row number) is deliberately coloured differently from the
        marker's own detection number: teal for the row, amber for the marker
        ID, dim for the per-camera indices.  That separation is the whole
        point of the table -- a row count must not read like marker ``m12``.
        """
        dpg = self.dpg
        exists = getattr(dpg, "does_item_exist", None)
        if exists is not None and not exists("matched_table_rows"):
            return
        delete = getattr(dpg, "delete_item", None)
        # ``add_table_row`` is the immediate API and returns the row UUID, not
        # a context manager; the row's cells must be added while it is on the
        # container stack, so use DearPyGui's ``table_row`` context helper.
        table_row = getattr(dpg, "table_row", None)
        add_text = getattr(dpg, "add_text", None)
        if delete is None or table_row is None or add_text is None:
            return
        freeze = getattr(self, "_canvas_freeze", None) or {}
        if not bool(freeze.get("pair")):
            return
        detections = getattr(self, "detections", {}) or {}
        matched = detections.get("matched") or []
        left_count = len(detections.get("left") or [])
        right_count = len(detections.get("right") or [])
        # The total is refreshed on *every* call, independent of the row cache:
        # it is the number the operator reads at a glance and it must stay
        # correct even when the row set happens to be unchanged.
        set_value = getattr(dpg, "set_value", None)
        if set_value is not None and (
            exists is None or exists("matched_table_total")
        ):
            try:
                set_value(
                    "matched_table_total",
                    f"匹配点总数 {len(matched)} · 左目 {left_count} · 右目 {right_count}"
                    + self._rejection_note(detections),
                )
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        # Rebuilding 240 rows on every wheel notch is wasteful.  The table
        # only depends on the matched set and the two feeds' detection lists,
        # so a cheap key of those ids suppresses identical repopulations.
        key = (
            tuple(str(value) for value in matched),
            tuple(
                str(item.get("id", "")) for item in detections.get("left") or []
            ),
            tuple(
                str(item.get("id", "")) for item in detections.get("right") or []
            ),
        )
        if key == getattr(self, "_matched_table_key", None):
            return
        # Only tear down the old rows once we know a rebuild is needed; doing
        # it before the key check emptied ``_matched_row_tags`` on every wheel
        # notch and left the visible rows untracked (so they could pile up).
        for tag in list(getattr(self, "_matched_row_tags", [])):
            try:
                if exists is None or exists(tag):
                    delete(tag)
            except Exception:  # pragma: no cover - stale DPG id
                pass
        self._matched_row_tags = []
        self._matched_table_key = key
        rows = pair_zoom.matched_rows(matched, detections)
        palette = studio_ui.PALETTE
        if not rows:
            # An empty panel with only a header reads as a broken widget; say
            # explicitly that zero markers are seen by both eyes.
            tag = "matched_row_empty"
            with table_row(parent="matched_table_rows", tag=tag, height=22):
                add_text("0", color=palette["info"])
                add_text("双目未同时观测到标志点", color=palette["text_dim"])
                add_text("-", color=palette["text_dim"])
                add_text("-", color=palette["text_dim"])
            self._matched_row_tags.append(tag)
            return
        for row in rows:
            tag = f"matched_row_{int(row['seq'])}"
            with table_row(parent="matched_table_rows", tag=tag, height=22):
                add_text(str(row["seq"]), color=palette["info"])
                # The marker id already carries its "m" prefix ("m0"); adding
                # another one rendered every row as "mm0".
                add_text(str(row["marker"]), color=palette["ok"])
                add_text(
                    "-" if row["left"] is None else f"#{row['left']}",
                    color=palette["text_dim"],
                )
                add_text(
                    "-" if row["right"] is None else f"#{row['right']}",
                    color=palette["text_dim"],
                )
            self._matched_row_tags.append(tag)

    def _build_preview_windows(self) -> None:
        """Builds the bottom feed dock: a compact count band plus four panels.

        Feed visibility is switched from the Ribbon 视图 page「传感器预览」
        group (four checks + 全开/收起), so the dock header only states which
        feeds are on screen; ``_arrange_previews`` lays every checked feed
        side by side in one horizontal row.  With no feed checked the dock
        collapses and the 3D canvas takes the height back.
        """
        dpg = self.dpg
        palette = studio_ui.PALETTE
        width, height = self._preview_size()
        inner_w = max(200, width - 2 * studio_layout.WINDOW_PAD)
        # ---- header band + one shared toolbar (no per-feed duplicates) ----
        with dpg.group(horizontal=True, tag="preview_dock_bar"):
            dpg.add_text("传感器预览", tag="preview_dock_title")
            summary = dpg.add_text("0/4 路", tag="preview_dock_summary")
            self._caption_font(summary)
            hint = dpg.add_text(
                "· Ribbon「视图」页可切换 1–4 路",
                tag="preview_dock_hint",
                color=studio_ui.PALETTE["text_muted"],
            )
            self._caption_font(hint)
        with dpg.group(horizontal=True, tag="preview_global_bar"):
            sync = dpg.add_button(
                label="同步", tag="btn_preview_sync_all",
                callback=lambda: self._queue_command("queue_previews"),
            )
            self._caption_font(sync)
            self._add_tip(sync, "同步刷新全部已开启的传感器预览")
            mode = dpg.add_combo(
                items=[
                    _display_label(_VIEW_MODE_LABELS, m)
                    for m in camera_sim.VIEW_MODES
                ],
                default_value=_display_label(
                    _VIEW_MODE_LABELS, self.state.view_modes.get("tracker_left", "rgb")
                ),
                width=96,
                tag="combo_preview_global_mode",
                callback=self._on_global_view_mode,
            )
            self._caption_font(mode)
            self._add_tip(mode, "统一切换所有预览的显示模式（彩色 / 灰度 / 深度 / 点云）")
            overlay = dpg.add_button(
                label="覆盖层", tag="btn_preview_overlay",
                callback=lambda: self._queue_command("marker_ids"),
            )
            self._caption_font(overlay)
            self._add_tip(overlay, "切换 Tracker 标志点识别 / 编号覆盖层")
            for label, key, tip in (
                ("缩略条", "thumb", "收窄为底部缩略条，把高度还给 3D 视口"),
                ("1大3小", "master", "主路大画面 + 其余三路缩略（主从布局）"),
                ("2×2", "grid", "四路两行等高网格"),
                ("等宽", "equal", "四路等宽并排"),
            ):
                btn = dpg.add_button(
                    label=label,
                    tag=f"btn_preview_layout_{key}",
                    callback=lambda _s, _v, layout=key: self._set_preview_layout(layout),
                )
                self._caption_font(btn)
                self._add_tip(btn, tip)
        # ---- feed panels: one child window per feed, shown on demand -----
        with dpg.group(horizontal=True, tag="preview_row"):
            for name in studio_state.VIEW_NAMES:
                panel_maker = getattr(dpg, "child_window", None)
                if panel_maker is not None:
                    ctx = panel_maker(
                        tag=f"view_panel_{name}",
                        width=0,
                        height=0,
                        border=True,
                        no_scrollbar=True,
                        show=False,
                    )
                else:  # pragma: no cover - test double / old build
                    ctx = dpg.group(tag=f"view_panel_{name}", show=False)
                with ctx:
                    with dpg.group(tag=f"win_{name}"):
                        # Per-feed toolbar: title, display mode, view verbs.
                        with dpg.group(horizontal=True, tag=f"bar_{name}"):
                            title = dpg.add_text(
                                _PREVIEW_SHORT_TITLES[name], tag=f"title_{name}"
                            )
                            self._caption_font(title)
                            self._add_tip(
                                title, f"{_PREVIEW_TITLES[name]} 预览"
                            )
                            # Status lamp: green dot + 同步 when this feed has
                            # a frame, grey + 离线 before the first capture.
                            lamp = dpg.add_text(
                                "○ 离线",
                                tag=f"lamp_{name}",
                                color=palette["text_muted"],
                            )
                            self._caption_font(lamp)
                            self._add_tip(lamp, f"{_PREVIEW_TITLES[name]}：同步 / 离线状态")
                            # Per-feed mode / reset / close controls are kept
                            # as tags for legacy contracts but hidden: the
                            # global toolbar above owns display mode, and each
                            # feed keeps only title + lamp + maximize.
                            mode_combo = dpg.add_combo(
                                items=[
                                    _display_label(_VIEW_MODE_LABELS, mode)
                                    for mode in camera_sim.VIEW_MODES
                                ],
                                default_value=_display_label(
                                    _VIEW_MODE_LABELS, self.state.view_modes[name]
                                ),
                                width=96,
                                tag=f"mode_{name}",
                                callback=lambda _s, v, view: self._on_view_mode(view, v),
                                user_data=name,
                                show=False,
                            )
                            max_btn = dpg.add_button(
                                label="□",
                                tag=f"btn_preview_max_{name}",
                                width=26,
                                callback=lambda _s, _v, view=name: self._queue_command(
                                    f"popout_preview:{view}"
                                ),
                            )
                            self._add_tip(
                                max_btn, f"最大化「{_PREVIEW_TITLES[name]}」到独立窗口"
                            )
                            for label, tag_prefix, tip, action in (
                                ("←", "reset", "适应 / 重置缩放与平移",
                                 lambda _s, _v, view=name: self._reset_preview(view)),
                                ("⊕", "focus",
                                 "弹出到独立窗口（再点一次收回 · 双击画面仍聚焦主画布）",
                                 lambda _s, _v, view=name: self._queue_command(
                                     f"popout_preview:{view}")),
                                ("×", "close", "收起这一路预览",
                                 lambda _s, _v, view=name: self._apply(
                                     {"kind": "view", "name": view, "value": False})),
                            ):
                                item = dpg.add_button(
                                    label=label,
                                    tag=f"{tag_prefix}_{name}",
                                    callback=action,
                                    user_data=name,
                                    width=26,
                                    show=False,
                                )
                                self._add_tip(item, tip)
                                if tag_prefix == "focus":
                                    # The active theme marks the feeds that
                                    # are currently shown in the detached
                                    # window; _sync_preview_popout rebinds it.
                                    self._apply_item_theme(item, "studio_theme_ghost")
                        spacer = getattr(dpg, "add_spacer", None)
                        with dpg.group(horizontal=True, tag=f"imgrow_{name}"):
                            if spacer is not None:
                                spacer(tag=f"imgpad_{name}", width=0)
                            with dpg.group(tag=f"imgcol_{name}"):
                                dpg.add_image(
                                    f"tex_{name}", tag=f"img_{name}",
                                    width=min(inner_w, _PREVIEW_W), height=_PREVIEW_H,
                                )
                                # Centred weak empty hint, shown until this
                                # feed receives its first frame.
                                empty_text = (
                                    "等待取图 / 覆盖率 0.0% · 当前视点未到位 / 未触发采集"
                                    if name in ("scanner_camera", "scanner_pointcloud")
                                    else "等待取图 / 双目同步 0 帧"
                                )
                                hint = dpg.add_text(
                                    empty_text,
                                    tag=f"empty_hint_{name}",
                                    color=palette["text_muted"],
                                )
                                self._caption_font(hint)
                                goto = dpg.add_button(
                                    label="跳转至当前视点",
                                    tag=f"btn_preview_goto_{name}",
                                    callback=self._on_preview_goto_station,
                                )
                                self._caption_font(goto)
                                self._add_tip(
                                    goto, "定位到当前测量站并打开取图工作台（F6）"
                                )
                                # Fixed bottom data strip: mode, sync frame,
                                # detections, markers / distance / coverage.
                                # The text is Chinese, so it must stay on the
                                # CJK caption font -- Consolas renders every
                                # CJK glyph as "?".
                                hud = dpg.add_text(
                                    "模式：彩色", tag=f"hud_{name}", wrap=inner_w
                                )
                                self._caption_font(hud)
                                self._add_tip(
                                    hud,
                                    "预览统计 HUD：模式 / 同步帧 / 检测 / 匹配 / 可见标志点 / 工作距 / 覆盖率",
                                )
                            # Side column: on a wide column the hint and HUD
                            # move here (``_place_dock_hud``) so the picture
                            # gets their line of height back.
                            with dpg.group(tag=f"hudcol_{name}"):
                                pass
                self.view_windows[name] = False
                if getattr(self, "view_tabs_shown", None) is None:
                    self.view_tabs_shown = {}
                self.view_tabs_shown[name] = False
            # Second row used only by the 2x2 master/slave layout; empty here
            # so the default single-row layout keeps its exact geometry.
            with dpg.group(horizontal=True, tag="preview_row_2", show=False):
                pass

    def _on_dock_view_toggle(self, _sender: Any, value: Any, name: Any) -> None:
        """Applies one feed visibility (same path as the Ribbon view checks)."""
        self._apply({"kind": "view", "name": str(name), "value": bool(value)})

    def _on_global_view_mode(self, _sender: Any, value: Any) -> None:
        """One display-mode selector drives every open feed."""
        label_to_mode = {label: mode for mode, label in _VIEW_MODE_LABELS.items()}
        mode = label_to_mode.get(str(value))
        if mode is None:
            return
        for name in studio_state.VIEW_NAMES:
            if (getattr(self, "view_windows", {}) or {}).get(name):
                self._apply({"kind": "view_mode", "name": name, "value": mode})
        self._status_hint = f"预览显示模式：{value}"

    def _set_preview_layout(self, layout: str) -> None:
        """Switches the dock's master/slave layout (thumb/master/grid/equal)."""
        key = str(layout or "equal")
        if key not in ("thumb", "master", "grid", "equal"):
            return
        self._preview_layout = key
        arrange = getattr(self, "_arrange_previews", None)
        if arrange is not None:
            arrange()
        labels = {
            "thumb": "缩略条",
            "master": "1 大 3 小",
            "grid": "2×2",
            "equal": "等宽",
        }
        self._status_hint = f"传感器预览布局：{labels[key]}"
        refresh = getattr(self, "_refresh_labels", None)
        if refresh is not None:
            refresh()

    def _on_preview_goto_station(self, *_args: Any) -> None:
        """Empty-feed CTA: jump to the current station's capture workbench."""
        index = int(getattr(self.state, "station_index", -1))
        if index < 0:
            self._apply({"kind": "station", "value": 0})
        else:
            self._apply({"kind": "station_index", "value": index})
        self._queue_command("capture_tab")

    def _build_preview_popout(self) -> None:
        """Creates the separate floating window fed by the dock's ⊕ buttons.

        One clicked feed fills it; a second adds the left/right pair; three or
        four use a 2x2 grid (the third is centred in the second row).  The
        window auto-sizes to the rebuilt grid, sits above the dock's per-feed
        ⊕ row so feeds can still be added/removed while it is open, can be
        moved, and is closed by its title-bar X or the header 关闭 button.  It
        never touches the dock checkboxes, unlike the old ⊕ behaviour which
        froze one feed onto the main 3D canvas.
        """
        dpg = self.dpg
        exists = getattr(dpg, "does_item_exist", None)
        if exists is not None and exists("preview_popout"):
            return
        window = getattr(dpg, "window", None)
        add_text = getattr(dpg, "add_text", None)
        add_button = getattr(dpg, "add_button", None)
        add_group = getattr(dpg, "add_group", None)
        if window is None or add_text is None or add_button is None:
            return
        try:
            with window(
                label="传感器预览 · 弹出",
                tag="preview_popout",
                show=False,
                autosize=True,
                no_resize=True,
                no_collapse=True,
                no_scrollbar=True,
            ):
                with dpg.group(horizontal=True, tag="preview_popout_header"):
                    title = add_text("传感器预览 · 弹出", tag="preview_popout_title")
                    self._caption_font(title)
                    reset = add_button(
                        label="重置缩放",
                        tag="btn_preview_popout_reset_zoom",
                        width=84,
                        callback=lambda: self._queue_command("popout_reset_zoom"),
                    )
                    self._add_tip(
                        reset,
                        "重置弹出窗口内各路的缩放与平移；也可双击某一路画面重置该路",
                    )
                    add_button(
                        label="关闭",
                        tag="btn_preview_popout_close",
                        width=64,
                        callback=lambda: self._queue_command("popout_close"),
                    )
                if add_group is not None:
                    add_group(tag="preview_popout_body")
                else:  # pragma: no cover - old DPG
                    with dpg.group(tag="preview_popout_body"):
                        pass
        except Exception:  # pragma: no cover - DPG without autosize support
            return

    def _preview_popout_viewport(self) -> Tuple[int, int]:
        """Client size used to keep the detached grid on screen."""
        dpg = self.dpg
        try:
            width = int(dpg.get_viewport_client_width())
            height = int(dpg.get_viewport_client_height())
        except Exception:  # pragma: no cover - bare test double
            width = height = 0
        if width <= 0 or height <= 0:
            return 1536, 864
        return width, height

    def _preview_popout_dock_top(self) -> Optional[float]:
        """Viewport y of the dock's top edge, or ``None`` when unavailable.

        The detached window sits above the dock so the dock's per-feed ⊕
        buttons stay visible and clickable while it is open.
        """
        getter = getattr(self.dpg, "get_item_pos", None)
        if getter is None:
            return None
        try:
            pos = getter("preview_dock")
            if not pos:
                return None
            wx, wy = self._workspace_origin()
            return float(wy) + float(pos[1])
        except Exception:  # pragma: no cover - bare test double / first frame
            return None

    def _preview_popout_bottom_limit(self) -> Optional[float]:
        """Lowest viewport y the detached window may reach.

        The 2x2 grid needs vertical room; anchoring to the dock's *top* would
        leave small cells.  What must stay reachable while the popup is open
        is the dock's per-feed ⊕ row (adding/removing feeds), so the budget
        runs to just above those buttons.  The dock header may sit behind the
        popup; the ⊕ row stays visible.
        """
        getter = getattr(self.dpg, "get_item_rect_min", None)
        if getter is not None:
            try:
                ys = []
                for name in studio_state.VIEW_NAMES:
                    tag = f"focus_{name}"
                    if not self._has_item(tag):
                        continue
                    y = float(getter(tag)[1])
                    if y > 100.0:
                        ys.append(y)
                if ys:
                    # 24 px of headroom: a 2x2 row of long HUD captions wraps
                    # to two lines and autosize grows a few px past the estimate.
                    return min(ys) - 24.0
            except Exception:  # pragma: no cover - fake/legacy DPG
                pass
        dock_top = self._preview_popout_dock_top()
        if dock_top is not None and dock_top > 240:
            return dock_top - 24.0
        return None

    def _preview_popout_cell_size(
        self, count: int, rows: int, cols: int
    ) -> Tuple[int, int]:
        """Image size for each popout cell, capped by width and dock-⊕ space.

        Cells keep the feed's 16:10 aspect.  The 2x2 grid for three/four
        feeds is height-driven: the height budget runs from the top of the
        screen to just above the dock's ⊕ row, then the width follows the
        aspect; when the width would not fit, the width budget wins and the
        height shrinks proportionally.
        """
        vw, vh = self._preview_popout_viewport()
        max_w = max(480, min(1706, vw - 90))
        top = 24
        bottom = self._preview_popout_bottom_limit()
        if bottom is not None and bottom - top > 240:
            budget_h = int(bottom - top)
        else:
            budget_h = max(280, min(800, vh - 200))
        # Title bar + window padding + header are not part of the image cells.
        # 60 px covers the measured title/header chrome plus the two-line
        # captions the 2x2 cells get at 340 px width.
        content_budget = max(220, budget_h - 60)
        if count <= 1:
            cell_w = min(960, max_w)
        else:
            cell_w = (max_w - _PREVIEW_POPOUT_GAP * (cols - 1)) // max(1, cols)
        row_chrome = _PREVIEW_POPOUT_CAPTION_H + 8
        avail_h = (
            content_budget
            - _PREVIEW_POPOUT_HEADER_H
            - 12
            - rows * row_chrome
            - max(0, rows - 1) * _PREVIEW_POPOUT_GAP
        )
        cell_h = int(round(cell_w * _PREVIEW_H / _PREVIEW_W))
        max_cell_h = max(110, avail_h // max(1, rows))
        if cell_h > max_cell_h:
            cell_h = max_cell_h
            cell_w = int(round(cell_h * _PREVIEW_W / _PREVIEW_H))
        return max(140, cell_w), max(90, cell_h)

    def _preview_popout_caption(self, name: str) -> str:
        """Caption under a popped feed: short title + the dock's live HUD."""
        short = _PREVIEW_SHORT_TITLES.get(name, name)
        getter = getattr(self.dpg, "get_value", None)
        hud = ""
        if getter is not None:
            try:
                hud = str(getter(f"hud_{name}") or "")
            except Exception:  # pragma: no cover - fake/legacy DPG
                hud = ""
        if not hud:
            mode = self.state.view_modes.get(name, "rgb")
            hud = f"模式 {_display_label(_VIEW_MODE_LABELS, mode)}"
        if self.frames.get(name) is None:
            hud += " · 等待帧数据"
        return f"{short} · {hud}"

    def _preview_popout_at(self, x: float, y: float) -> Optional[str]:
        """Popped-out feed image under a viewport point, or ``None``.

        Uses the live rectangles of ``preview_popout_img_<name>`` (the image
        widget, not the cell incl. caption/header) so wheel zoom and drag pan
        apply exactly on the visible picture.  The window itself is a floating
        view: title bar / header / captions are not "over a feed".
        """
        if not getattr(self, "_popout_open", False):
            return None
        get_min = getattr(self.dpg, "get_item_rect_min", None)
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        if get_min is None or get_size is None:
            return None
        for name in list(getattr(self, "_popout_views", []) or []):
            tag = f"preview_popout_img_{name}"
            if not self._has_item(tag):
                continue
            try:
                left, top = get_min(tag)
                width, height = get_size(tag)
            except Exception:  # pragma: no cover - fake/legacy DPG
                continue
            if float(width) <= 0.0 or float(height) <= 0.0:
                continue
            if (
                float(left) <= x <= float(left) + float(width)
                and float(top) <= y <= float(top) + float(height)
            ):
                return str(name)
        return None

    def _preview_popout_pan_scale(self, name: str) -> float:
        """Screen px -> preview px for panning a popped cell at its own width.

        The dock's pan scale assumes its own thumbnail width; a popped cell
        can be much wider (1-up / 2-up) or narrower (2x2), so panning must use
        the actual image widget width for a 1:1 follow-the-cursor feel.
        """
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        width = 0.0
        if get_size is not None:
            try:
                width = float(get_size(f"preview_popout_img_{name}")[0])
            except Exception:  # pragma: no cover - fake/legacy DPG
                width = 0.0
        if width <= 1.0:
            width = float(getattr(self, "_popout_cell_w", 0) or _PREVIEW_W)
        return float(_PREVIEW_W) / max(1.0, width)

    def _rebuild_preview_popout_body(
        self, names: Sequence[str], cell_w: int, cell_h: int
    ) -> None:
        """Rebuilds the auto-sized grid for the current popped-feed list.

        DPG 2.3.1 has no reorder/reparent call, so changing the N-up layout
        (1 → 2 → 3 → 4) deletes the body children and recreates the rows.
        The image widgets keep the *texture* tags ``tex_<name>``, so they stay
        live with the dock; captions read the same HUD state.
        """
        dpg = self.dpg
        body = "preview_popout_body"
        if not self._has_item(body):
            return
        delete = getattr(dpg, "delete_item", None)
        add_text = getattr(dpg, "add_text", None)
        add_image = getattr(dpg, "add_image", None)
        group = getattr(dpg, "group", None)
        spacer = getattr(dpg, "add_spacer", None)
        if delete is None or add_text is None or add_image is None or group is None:
            return
        try:
            delete(body, children_only=True)
        except Exception:  # pragma: no cover - depends on DPG build
            return
        palette = studio_ui.PALETTE
        rows = studio_ui.preview_popout_rows(list(names))
        _rows, cols = studio_ui.preview_popout_grid(len(names))
        try:
            for row_index, row_names in enumerate(rows):
                with group(
                    horizontal=True,
                    tag=f"preview_popout_row_{row_index}",
                    parent=body,
                ):
                    if len(row_names) == 1 and cols > 1:
                        # 3-up: centre the lone trailing image under the pair
                        # instead of gluing it to the left edge.
                        if spacer is not None:
                            spacer(width=(cell_w + _PREVIEW_POPOUT_GAP) // 2)
                    for index, name in enumerate(row_names):
                        if index and spacer is not None:
                            spacer(width=_PREVIEW_POPOUT_GAP)
                        with group(
                            tag=f"preview_popout_cell_{name}",
                            parent=f"preview_popout_row_{row_index}",
                        ):
                            add_image(
                                f"tex_{name}",
                                tag=f"preview_popout_img_{name}",
                                width=cell_w,
                                height=cell_h,
                            )
                            caption = add_text(
                                self._preview_popout_caption(name),
                                tag=f"preview_popout_caption_{name}",
                                color=palette["text_dim"],
                                wrap=cell_w,
                            )
                            self._caption_font(caption)
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _style_preview_popout_buttons(self, names: Sequence[str]) -> None:
        """Lights the dock ⊕ buttons of the feeds currently popped out."""
        binder = getattr(self.dpg, "bind_item_theme", None)
        if binder is None:
            return
        active = set(names)
        for name in studio_state.VIEW_NAMES:
            tag = f"focus_{name}"
            if not self._has_item(tag):
                continue
            try:
                binder(
                    tag,
                    "studio_theme_rail_active"
                    if name in active
                    else "studio_theme_ghost",
                )
            except Exception:  # pragma: no cover - depends on DPG build
                pass

    def _sync_preview_popout(self) -> None:
        """Shows, reflows or hides the detached window for ``_popout_views``."""
        views = getattr(self, "_popout_views", None)
        if not isinstance(views, list):
            self._popout_views = views = []
        names = [str(name) for name in views if str(name) in studio_state.VIEW_NAMES]
        self._popout_views = names
        self._popout_sig = tuple(names)
        self._style_preview_popout_buttons(names)
        if not self._has_item("preview_popout"):
            self._popout_open = bool(names)
            return
        configure = getattr(self.dpg, "configure_item", None)
        if not names:
            if configure is not None:
                try:
                    configure("preview_popout", show=False)
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
            self._popout_open = False
            return
        rows, cols = studio_ui.preview_popout_grid(len(names))
        cell_w, cell_h = self._preview_popout_cell_size(len(names), rows, cols)
        self._popout_cell_w = int(cell_w)
        if self._has_item("preview_popout_title"):
            try:
                self.dpg.set_value(
                    "preview_popout_title",
                    f"传感器预览 · 弹出（{len(names)}/4 路）",
                )
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        self._rebuild_preview_popout_body(names, cell_w, cell_h)
        # The window auto-sizes to the rebuilt grid; estimate its footprint
        # only to centre it over the workspace when it opens/changes count.
        content_w = cols * cell_w + max(0, cols - 1) * _PREVIEW_POPOUT_GAP
        content_h = (
            _PREVIEW_POPOUT_HEADER_H
            + 12
            + rows * (cell_h + _PREVIEW_POPOUT_CAPTION_H + 8)
            + max(0, rows - 1) * _PREVIEW_POPOUT_GAP
        )
        est_w = content_w + 40
        vw, _vh = self._preview_popout_viewport()
        # Anchored at the top, centred horizontally: the space between it and
        # the dock keeps every dock ⊕ button reachable for adding/removing
        # feeds while the popup is open.
        pos = [max(12, (vw - est_w) // 2), 24]
        if configure is not None:
            try:
                configure("preview_popout", show=True, pos=pos)
            except Exception:
                try:
                    configure("preview_popout", show=True)
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
        self._popout_open = True

    def _pump_preview_popout(self) -> None:
        """Keeps the detached window in step with dock/feed closes and its X."""
        views = getattr(self, "_popout_views", None)
        if not isinstance(views, list):
            return
        changed = False
        open_feeds = getattr(self, "view_windows", None) or {}
        for name in list(views):
            if name not in studio_state.VIEW_NAMES or not open_feeds.get(name):
                views.remove(name)
                changed = True
        if getattr(self, "_popout_open", False):
            show = None
            getter = getattr(self.dpg, "get_item_configuration", None)
            if getter is not None:
                try:
                    show = bool(getter("preview_popout").get("show"))
                except Exception:  # pragma: no cover - fake/legacy DPG
                    show = None
            if show is None:
                visible = getattr(self.dpg, "is_item_visible", None)
                if visible is not None:
                    try:
                        show = bool(visible("preview_popout"))
                    except Exception:  # pragma: no cover - not laid out yet
                        show = None
            if show is False:
                views.clear()
                self._popout_open = False
                changed = True
        if changed:
            if views:
                self._status_hint = f"独立预览窗口：{len(views)} 路（已同步停靠条）"
            else:
                self._status_hint = "独立预览窗口已收起（停靠条 ⊕ 可再次弹出）"
        if changed or tuple(views) != getattr(self, "_popout_sig", None):
            self._sync_preview_popout()

    def _toggle_popout_preview(self, name: str) -> None:
        """Dock ⊕ payload: add/remove one feed from the detached window."""
        name = str(name)
        if name not in studio_state.VIEW_NAMES:
            return
        views = getattr(self, "_popout_views", None)
        if not isinstance(views, list):
            self._popout_views = views = []
        if name in views:
            views.remove(name)
        else:
            if not (getattr(self, "view_windows", {}) or {}).get(name, False):
                self._status_hint = (
                    f"「{_PREVIEW_TITLES[name]}」未打开，先在停靠条勾选这一路"
                )
                self._refresh_labels()
                return
            views.append(name)
        self._sync_preview_popout()
        if views:
            self._status_hint = (
                f"独立预览窗口：{len(views)} 路"
                "（滚轮缩放 · 拖动平移 · 双击画面重置该路；"
                "停靠条 ⊕ 增减，X /「关闭」收起）"
            )
        else:
            self._status_hint = "独立预览窗口已收起（停靠条 ⊕ 可再次弹出）"
        self._refresh_labels()

    def _close_preview_popout(self) -> None:
        """Header 关闭 button: hides the window and forgets its feed list."""
        views = getattr(self, "_popout_views", None)
        if isinstance(views, list):
            views.clear()
        self._sync_preview_popout()
        self._status_hint = "独立预览窗口已收起（停靠条 ⊕ 可再次弹出）"
        self._refresh_labels()

    def _reset_popout_previews(self) -> None:
        """Popup header 重置缩放: identity transform for every popped feed."""
        names = [
            str(name)
            for name in (getattr(self, "_popout_views", None) or [])
            if str(name) in studio_state.VIEW_NAMES
        ]
        for name in names:
            self._reset_preview(name)
        self._status_hint = (
            "已重置弹出窗口缩放（滚轮缩放 · 拖动平移 · 双击画面重置该路）"
        )
        self._refresh_labels()

    def _tracker_pair_parts(self) -> List[Tuple[str, str, np.ndarray]]:
        """The tracker feeds as height-aligned parts, left first.

        Split out of :meth:`_tracker_pair_image` so the enlarged view can
        letterbox and zoom each half *inside its own fixed 50 % column*
        instead of magnifying one composed raster.
        """
        parts: List[Tuple[str, str, np.ndarray]] = []
        for name in ("tracker_left", "tracker_right"):
            frame = self.frames.get(name)
            if frame is None:
                continue
            mode = self.state.view_modes.get(name, "rgb")
            image = np.asarray(
                self._image_for_frame(name, frame, mode, transform=False, overlay=False)
            )
            parts.append((name, mode, image))
        if not parts:
            self._pair_layout = {}
            return []
        target_h = max(int(img.shape[0]) for _, _, img in parts)
        aligned: List[Tuple[str, str, np.ndarray]] = []
        for name, mode, img in parts:
            if int(img.shape[0]) != target_h:
                scale = target_h / max(1, int(img.shape[0]))
                img = _resize_image(
                    img, max(1, int(img.shape[1] * scale)), target_h
                )
            aligned.append((name, mode, img))
        self._pair_layout = pair_zoom.pair_layout([img for _, _, img in aligned])
        return aligned

    def _tracker_pair_image(self) -> Optional[np.ndarray]:
        """The tracker's left and right feeds side by side on one image.

        Used for exports/captures.  The enlarged view paints two equal halves
        (:meth:`_render_pair_texture`); this composer stays for the frozen
        image the operator can save, where one flat raster is what is wanted.
        """
        aligned = self._tracker_pair_parts()
        if not aligned:
            return None
        target_h = int(aligned[0][2].shape[0])
        gap = pair_zoom.DEFAULT_GAP
        width = sum(int(img.shape[1]) for _, _, img in aligned) + gap * (len(aligned) - 1)
        canvas = np.zeros((target_h, width, 3), dtype=np.uint8)
        x = 0
        for _name, _mode, img in aligned:
            canvas[:, x : x + int(img.shape[1])] = img
            x += int(img.shape[1]) + gap
        return canvas

    @staticmethod
    def _pair_half_widths() -> Tuple[int, int]:
        """``(left_w, right_w)`` of the enlarged canvas: a strict 50/50 split.

        The split is a property of the window, never of the zoom: each feed
        always owns its own half, so magnifying cannot push one side over the
        other.
        """
        left = int(_SCENE_W) // 2
        return left, int(_SCENE_W) - left

    def _pair_half_fit(self, image: np.ndarray, width: int) -> Dict[str, float]:
        """Aspect-preserving letterbox of one feed inside its half column."""
        return pair_zoom.fit_layout(
            int(image.shape[1]), int(image.shape[0]), int(width), int(_SCENE_H)
        )

    def _render_pair_texture(self) -> Optional[np.ndarray]:
        """Composes the enlarged pair with crisp markers at the current zoom.

        Each feed is letterboxed into its own fixed half of the canvas and
        zoomed *inside that half*, then the two halves are joined at the exact
        centre line.  The operator therefore always sees a 50/50 window -- a
        deep zoom magnifies the picture in both halves instead of letting the
        left one grow over the right.
        """
        from PIL import Image

        parts = self._tracker_pair_parts()
        if not parts:
            return None
        left_w, right_w = self._pair_half_widths()
        widths = [left_w, right_w]
        canvas = np.zeros((int(_SCENE_H), int(_SCENE_W), 3), dtype=np.uint8)
        fit = pair_zoom.fit_layout(
            int(self._pair_layout.get("total_width") or 1),
            int(self._pair_layout.get("height") or 1),
            int(_SCENE_W),
            int(_SCENE_H),
        )
        state = getattr(self, "_pair_zoom", None) or {
            "zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0,
        }
        zoom = float(state.get("zoom", 1.0))
        pan_x = float(state.get("pan_x", 0.0))
        pan_y = float(state.get("pan_y", 0.0))
        detections = getattr(self, "detections", {}) or {}
        matched = detections.get("matched") or []
        # Marker IDs stay at a fixed screen size while the picture scales;
        # letting the font grow with zoom would re-create the overlap the zoom
        # is meant to undo.
        font_size = 18
        half_fits: List[Dict[str, float]] = []
        for index, (_name, _mode, image) in enumerate(parts[:2]):
            half_w = widths[index]
            half_fit = self._pair_half_fit(image, half_w)
            half_fits.append(half_fit)
            # Letterbox the feed into its half column, then zoom inside it.
            scale = float(half_fit["scale"])
            new_w = max(1, int(image.shape[1] * scale))
            new_h = max(1, int(image.shape[0] * scale))
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", 1)
            resized = np.asarray(
                Image.fromarray(np.asarray(image, dtype=np.uint8)).resize(
                    (new_w, new_h), resample
                )
            ).astype(np.uint8)
            half = np.zeros((int(_SCENE_H), half_w, 3), dtype=np.uint8)
            ox = max(0, (half_w - new_w) // 2)
            oy = max(0, (int(_SCENE_H) - new_h) // 2)
            half[oy : oy + new_h, ox : ox + new_w] = resized
            half = preview_transform.apply_zoom_pan(
                half, zoom, pan_x, pan_y, out_w=half_w, out_h=int(_SCENE_H)
            )
            # Markers and ID labels are drawn *inside their own half* so a
            # label near the seam can never spill into the other eye's window
            # (the feed that owns the marker owns every pixel of its glyphs).
            dets = (getattr(self, "detections", {}) or {}).get(
                "left" if index == 0 else "right"
            ) or []
            if dets and bool(getattr(self.state, "show_detections", True)):
                layout_one = {
                    "offsets": [0, 0],
                    "side_scales": [1.0, 1.0],
                    "height": int(image.shape[0]),
                }
                points = pair_zoom.overlay_points(
                    dets, matched, layout_one, half_fit,
                    "left" if index == 0 else "right",
                    zoom, pan_x, pan_y,
                )
                half = camera_sim.overlay_markers(
                    half, points,
                    show_ids=bool(getattr(self.state, "show_marker_ids", True)),
                    show_markers=True, font_size=font_size,
                )
            canvas[:, index * left_w : index * left_w + half_w] = half
        texture = canvas
        # Per-feed HUD stays readable: one caption per half, no repeated
        # matched-ID list (that now lives in the single shared table).
        captions: List[Tuple[int, str]] = []
        for index, name in enumerate(("tracker_left", "tracker_right")):
            frame = self.frames.get(name)
            if frame is None:
                continue
            side = "left" if index == 0 else "right"
            detected = len(detections.get(side) or [])
            captions.append((
                index * left_w + 8,
                f"{_display_label(_VIEW_MODE_LABELS, self.state.view_modes.get(name, 'rgb'))}"
                f" · {side} · 检测 {detected} · 匹配 {len(matched)}",
            ))
        texture = camera_sim.overlay_pair_banner(
            texture, captions, font_size=max(18, min(26, 18 + int(zoom)))
        )
        # A high-contrast 4-px rule marks the stereo baseline.  A single dark
        # pixel vanished against the dark scene; this one stays visible over
        # bright hardware too.  It is painted *last* so neither the marker
        # labels nor the caption strips can break it.
        seam_dark = (16, 22, 30)
        seam_bright = (206, 220, 238)
        for offset, colour in (
            (-2, seam_dark), (-1, seam_bright), (0, seam_bright), (1, seam_dark),
        ):
            column = left_w + offset
            if 0 <= column < int(_SCENE_W):
                texture[:, column] = colour
        #: ``_pair_fit`` reports the left half's letterbox, which is the fit
        #: the operator perceives (both halves use identical parameters).
        self._pair_fit = half_fits[0] if half_fits else fit
        return texture

    def _zoom_pair_at(self, delta: float, x: float, y: float) -> None:
        """Wheel-zooms the enlarged pair about the cursor, both halves at once.

        Called from pump() only, so the DPG callback stays a state write.  The
        pointer is converted to the pixel *inside its own half*: both halves
        share one zoom/pan state, so the same local pixel stays under the
        cursor in the left and the right picture alike.
        """
        freeze = getattr(self, "_canvas_freeze", None)
        if freeze is None or not freeze.get("pair"):
            return
        state = getattr(self, "_pair_zoom", None)
        if state is None:
            state = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
            self._pair_zoom = state
        factor = 1.1 if delta > 0 else 1.0 / 1.1
        left_w, right_w = self._pair_half_widths()
        u, v = left_w / 2.0, _SCENE_H / 2.0
        rect = self._scene_widget_rect()
        if rect is not None:
            left, top, width, height = rect
            canvas_x = (float(x) - float(left)) / max(1.0, float(width)) * _SCENE_W
            canvas_y = (float(y) - float(top)) / max(1.0, float(height)) * _SCENE_H
            u = canvas_x - left_w if canvas_x >= left_w else canvas_x
            u = min(max(0.0, u), float(right_w))
            v = min(max(0.0, canvas_y), float(_SCENE_H))
        zoom, pan_x, pan_y = pair_zoom.zoom_at_point(
            state["zoom"], state["pan_x"], state["pan_y"],
            factor, u, v, left_w, int(_SCENE_H),
        )
        if (
            abs(zoom - state["zoom"]) < 1e-9
            and abs(pan_x - state["pan_x"]) < 1e-9
            and abs(pan_y - state["pan_y"]) < 1e-9
        ):
            return
        state.update(zoom=zoom, pan_x=pan_x, pan_y=pan_y)
        self._refresh_pair_texture(
            f"Tracker 双相机 · 缩放 {zoom:.1f}x（滚轮以光标为中心 · 左右各占 50%） · "
            "中键拖动平移 · 再次双击画面、Esc 或「返回 3D 场景」退出放大"
        )

    def _pan_pair(self, dx: float, dy: float) -> None:
        """Middle-drag pan of the enlarged pair (both halves, one state)."""
        freeze = getattr(self, "_canvas_freeze", None)
        if freeze is None or not freeze.get("pair"):
            return
        state = getattr(self, "_pair_zoom", None)
        if state is None:
            return
        rect = self._scene_widget_rect()
        scale_x = _SCENE_W / max(1.0, float(rect[2])) if rect is not None else 1.0
        scale_y = _SCENE_H / max(1.0, float(rect[3])) if rect is not None else 1.0
        left_w, _right_w = self._pair_half_widths()
        pan_x, pan_y = preview_transform.clamp_preview_pan(
            float(state.get("zoom", 1.0)),
            float(state.get("pan_x", 0.0)) + float(dx) * scale_x,
            float(state.get("pan_y", 0.0)) + float(dy) * scale_y,
            left_w,
            int(_SCENE_H),
        )
        state["pan_x"], state["pan_y"] = pan_x, pan_y
        self._refresh_pair_texture("Tracker 双相机 · 中键拖动平移")

    def _refresh_pair_texture(self, hint: str) -> None:
        """Re-renders the frozen pair texture and reports the interaction."""
        freeze = getattr(self, "_canvas_freeze", None) or {}
        texture = self._render_pair_texture()
        if texture is None:
            return
        freeze["texture"] = texture
        self._canvas_freeze = freeze
        self._upload_canvas(texture)
        self._refresh_freeze_overlay_buttons()
        self._refresh_labels()
        set_value = getattr(getattr(self, "dpg", None), "set_value", None)
        if set_value is not None:
            try:
                set_value("scene_hint", hint)
            except Exception:  # pragma: no cover - depends on DPG build
                pass

    def _fit_image_to_canvas(self, image: np.ndarray) -> np.ndarray:
        """Letterboxes an image onto the canvas texture, aspect preserved.

        A stereo pair is roughly twice as wide as one feed; stretching it to
        the canvas would flatten both halves.  Fitting with a centred, black
        letterbox keeps every pixel square at any canvas size.
        """
        from PIL import Image

        resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", 3)
        height, width = int(image.shape[0]), int(image.shape[1])
        scale = min(_SCENE_W / max(1, width), _SCENE_H / max(1, height))
        new_w = max(1, int(width * scale))
        new_h = max(1, int(height * scale))
        fitted = np.asarray(
            Image.fromarray(image).resize((new_w, new_h), resample)
        ).astype(np.uint8)
        canvas = np.zeros((_SCENE_H, _SCENE_W, 3), dtype=np.uint8)
        ox = max(0, (_SCENE_W - new_w) // 2)
        oy = max(0, (_SCENE_H - new_h) // 2)
        canvas[oy : oy + new_h, ox : ox + new_w] = fitted
        return canvas

    def _focus_preview(self, name: str) -> None:
        """Promotes one feed to the main canvas; the rest stay in the strip.

        The capture result and a focused feed are mutually exclusive: the
        canvas holds exactly one frozen image, and whichever the operator
        asked for last wins. Both are dismissed by the same「返回 3D 场景」
        button, so there is one way back instead of two.

        A tracker feed is promoted as the stereo *pair*: left and right are
        shown side by side regardless of which half was double-clicked, with
        the marker-overlay toggles on the transport capsule. The pair is only
        dismissed by a second double-click, Esc, or the return button.
        """
        if name not in studio_state.VIEW_NAMES:
            return
        frame = self.frames.get(name)
        if frame is None:
            self._report_error(
                studio_errors.error_from_reason(
                    code="PREVIEW-NO_FRAME",
                    title=f"「{_PREVIEW_TITLES[name]}」还没有可用帧",
                    detail="该路预览尚未渲染成功，没有可聚焦的画面。",
                    recovery="先在视图页打开这一路，等缩略图出现后再次聚焦。",
                    action="retry",
                    context={"view": name},
                ),
                source="preview",
                retry=lambda: self._focus_preview(name),
            )
            self._refresh_labels()
            return
        mode = self.state.view_modes.get(name, "rgb")
        pair = name.startswith("tracker")
        from PIL import Image

        resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", 3)
        if pair:
            # Each focus starts at 1:1 -- an old zoom must never carry over
            # into a different station's picture.
            self._pair_zoom = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0}
            image = self._tracker_pair_image()
            texture = self._render_pair_texture()
            if texture is None:
                # The clicked half exists but the pair composer found nothing
                # (defensive): fall back to the single feed, never to a crash.
                image = self._image_for_frame(name, frame, mode)
                texture = self._fit_image_to_canvas(image)
        else:
            image = self._image_for_frame(name, frame, mode)
            texture = np.asarray(
                Image.fromarray(image).resize((_SCENE_W, _SCENE_H), resample)
            ).astype(np.uint8)
        self._canvas_freeze = {
            "texture": texture,
            "image": image,
            "source": name,
            "mode": mode,
            "pair": pair,
        }
        self._preview_focus = name
        self._capture_view_active = False
        self._scene_dirty = False
        # Full quality for a frozen feed for the same reason as a capture.
        self._canvas_scale = 1.0
        self._canvas_fast = False
        self._interact_until = 0.0
        self._upload_canvas(texture)
        configure = getattr(self.dpg, "configure_item", None)
        if configure is not None and self._has_item("btn_capture_back"):
            configure("btn_capture_back", show=True)
        self._refresh_freeze_overlay_buttons()
        if pair:
            self.dpg.set_value(
                "scene_hint",
                f"聚焦 Tracker 双相机（{_display_label(_VIEW_MODE_LABELS, mode)}）"
                " · 胶囊按钮切换标志点高亮 / 编号 · 再次双击画面、Esc 或"
                "「返回 3D 场景」退出放大",
            )
        else:
            self.dpg.set_value(
                "scene_hint",
                f"聚焦预览：{_PREVIEW_TITLES[name]}（{_display_label(_VIEW_MODE_LABELS, mode)}）"
                " · 拖动 / 滚轮 / Esc 或点「返回 3D 场景」回到三维视图",
            )
        self._status_hint = (
            "已聚焦 Tracker 双相机" if pair else f"已聚焦 {_PREVIEW_TITLES[name]}"
        )
        self._log_event("INFO", self._status_hint, source="preview")
        self._refresh_labels()

    def _refresh_freeze_overlay_buttons(self) -> None:
        """Shows the floating pair bar only while a tracker pair is frozen."""
        configure = getattr(self.dpg, "configure_item", None)
        if configure is None:
            return
        freeze = getattr(self, "_canvas_freeze", None) or {}
        if not bool(freeze.get("pair")):
            for tag in ("freeze_bar", "matched_table"):
                if self._has_item(tag):
                    try:
                        configure(tag, show=False)
                    except Exception:  # pragma: no cover - depends on build
                        pass
            return
        if self._has_item("freeze_bar"):
            try:
                configure("freeze_bar", show=True)
            except Exception:  # pragma: no cover - depends on build
                pass
        if self._has_item("matched_table"):
            try:
                configure("matched_table", show=True)
            except Exception:  # pragma: no cover - depends on build
                pass
            self._populate_matched_table()
        # Each button is a real switch: green "● 开" / grey "○ 关" (the same
        # two themes the panel's switches use), not a bare label change.
        for tag, caption, on in (
            ("btn_freeze_markers", "标志点", bool(self.state.show_detections)),
            ("btn_freeze_ids", "编号", bool(self.state.show_marker_ids)),
        ):
            if not self._has_item(tag):
                continue
            try:
                configure(tag, label=f"{caption} {self._switch_text(on)}")
            except Exception:  # pragma: no cover - depends on DPG build
                continue
            self._apply_item_theme(
                tag, "studio_theme_switch_on" if on else "studio_theme_switch_off"
            )
        # The bar is positioned absolutely, and only the layout pass used to do
        # it -- a bar shown *between* layout passes sat at its build-time
        # origin, i.e. below the canvas, where the viewport clips it away.
        self._sync_canvas_overlays()

    def _sync_canvas_overlays(self) -> None:
        """Re-places every floating widget over the canvas for the current mode.

        An enlarged feed or a capture result replaces the 3D picture, so the
        cards that describe the *3D scene* (the empty-state prompt and the pose
        score) must step aside, and the transport capsule / freeze bar must be
        re-measured: they are absolutely positioned and the layout pass is not
        the only moment their state changes.
        """
        geo = self._geometry()
        for step in (self._sync_empty_state, self._sync_score_hud, self._sync_transport):
            try:
                step(geo)
            except Exception:  # pragma: no cover - partially built workspace
                continue

    def _canvas_is_frozen(self) -> bool:
        """True while a focused feed or a capture result owns the canvas."""
        return bool(getattr(self, "_canvas_freeze", None)) or bool(
            getattr(self, "_capture_view_active", False)
        )

    def _queue_freeze_bar_command(self, command: str) -> None:
        """Queue a Tracker toggle and mark it as a button, not a scene gesture.

        DPG's mouse-double-click handler is viewport-wide and cannot tell a
        picture from a switch floating above it.  Two clicks on the same switch
        therefore also queue ``reset_view_hit``; the timestamp lets pump()
        discard that stray event instead of leaving the enlarged pair.
        """
        self._freeze_bar_click_t = time.monotonic()
        self._queue_command(command)

    def _toggle_freeze_overlay(self, kind: str) -> None:
        """Marker highlight / id toggle for the frozen tracker pair.

        Toggling re-renders the pair *in place*: the enlarged view stays up --
        exiting is deliberately reserved for a second double-click, Esc or
        the return button, so a mis-click on a toggle cannot throw the
        operator out of the view they are inspecting.
        """
        freeze = getattr(self, "_canvas_freeze", None)
        if freeze is None or not freeze.get("pair"):
            return
        attr = {"detections": "show_detections", "marker_ids": "show_marker_ids"}.get(
            kind
        )
        if attr is None:
            return
        self._apply({"kind": kind, "value": not bool(getattr(self.state, attr))})
        image = self._tracker_pair_image()
        texture = self._render_pair_texture()
        if image is None or texture is None:
            return
        freeze["image"] = image
        freeze["texture"] = texture
        self._canvas_scale = 1.0
        self._canvas_fast = False
        self._upload_canvas(freeze["texture"])
        self._refresh_freeze_overlay_buttons()
        self._refresh_labels()

    def _apply_preview_group(self, group: str) -> None:
        """Checks one task-relevant group of feeds, or all/none of them.

        Driven from pump(), not from the button callback: this writes four
        checkboxes and four panel visibilities through the same view action
        the dock header's checkboxes use.
        """
        groups = {
            "tracker": ("tracker_left", "tracker_right"),
            "scanner": ("scanner_camera", "scanner_pointcloud"),
            "all": tuple(studio_state.VIEW_NAMES),
            "none": (),
            "default": _DEFAULT_PREVIEW_GROUP,
        }
        wanted = groups.get(str(group))
        if wanted is None:
            return
        for name in studio_state.VIEW_NAMES:
            self._apply({"kind": "view", "name": name, "value": name in wanted})
        self._status_hint = {
            "tracker": "已切到 Tracker 双目预览",
            "scanner": "已切到 Scanner 预览",
            "all": "已打开全部四路预览",
            "none": "预览已全部收起（停靠条收起，画布取回高度）· Ribbon「视图」页可重新打开",
            "default": "预览已恢复默认分组",
        }.get(str(group), "预览分组已切换")
        self._refresh_labels()
