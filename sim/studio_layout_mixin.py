"""Layout of the Studio workspace: geometry, measured chrome budgets,
splitters, form-row widths, overlay placement and the preview dock.

Split out of ``sim.studio_gui._StudioWorkspace`` (2026-12-20 audit, D5).
Methods are unchanged; they run on the workspace instance (``self``) and
rely on the attributes it initialises.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from sim import pose_score, studio_layout, studio_state, studio_ui
from sim.studio_constants import (  # noqa: F401
    _DOCK_HUD_SIDE_MAX_W,
    _DOCK_HUD_SIDE_MIN_W,
    _EMPTY_CARD_H,
    _LABEL_W,
    _MAX_PREVIEW_DOCK_H,
    _MIN_PREVIEW_DOCK_H,
    _MIN_SCENE_BODY_H,
    _PANEL_STRETCH_TAGS,
    _PREVIEW_WINDOW_SIZE,
    _SPLITTER_H,
    _SPLITTER_W,
    _TREE_BODY_HEADER_H,
    _TREE_FOOTER_H,
)

__all__ = ["StudioLayoutMixin"]


class StudioLayoutMixin:
    """Workspace layout: geometry, measured budgets, splitters, overlays, dock."""

    def _empty_card_height(self) -> int:
        """Height the empty-state card needs for its three measured children.

        Two measurements, the larger wins.  Summing the reported rect sizes
        under-measures by ~11 px on a CJK font -- DearPyGui lays text out at
        its *line height*, which is taller than the reported rect (the same
        lesson ``_measure_top_chrome`` learned the hard way), and the button
        ended up clipped at its bottom edge on every cold start.  Reading the
        button's own bottom edge is exact once the card has been laid out, so
        it is preferred whenever it is available.
        """
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        if get_size is None:
            return 0
        total = 0
        for tag in ("empty_title", "empty_body", "btn_empty_import"):
            try:
                height = int(list(get_size(tag))[1])
            except Exception:  # pragma: no cover - depends on DPG build
                return 0
            if height <= 0:
                return 0
            total += height
        rows = 3
        summed = (
            total
            + (rows - 1) * studio_layout.ITEM_SPACING_Y
            + 2 * studio_layout.WINDOW_PAD_Y
            + 4
        )
        # Exact alternative: where the last child actually ends, plus the
        # bottom padding.  A not-yet-laid-out child reports pos (0, 0), which
        # yields a value far *below* the sum -- hence max(), never replace.
        get_pos = getattr(self.dpg, "get_item_pos", None)
        if get_pos is not None:
            try:
                bottom = int(list(get_pos("btn_empty_import"))[1]) + int(
                    list(get_size("btn_empty_import"))[1]
                )
                summed = max(summed, bottom + studio_layout.WINDOW_PAD_Y + 2)
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        return summed

    def _sync_empty_state(self, geo: Any) -> None:
        """Shows/hides the card and centres it on the *image*, not the panel.

        The card is positioned absolutely, so its origin is the panel's content
        origin -- which also holds the hint row.  Offsetting by a guessed 46 px
        put the card over that row on a large client.  Both the image offset and
        the card size are measured instead, so the card centres on the canvas on
        any font size and any client.
        """
        configure = getattr(self.dpg, "configure_item", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if configure is None or (exists is not None and not exists("empty_state_card")):
            return
        # An enlarged feed / capture result replaces the 3D picture, so the
        # "no workpiece yet" prompt about that picture steps aside with it.
        has_part = bool(getattr(self.state, "part_path", "")) or self._canvas_is_frozen()
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        get_pos = getattr(self.dpg, "get_item_pos", None)

        def size_of(tag: str) -> Tuple[int, int]:
            if get_size is None:
                return (0, 0)
            try:
                size = list(get_size(tag))
                return (int(size[0]), int(size[1]))
            except Exception:  # pragma: no cover - depends on DPG build
                return (0, 0)

        # Content-driven height first: the body line wraps differently with the
        # font size and the card width, so the children are measured and the
        # window is resized to hold them.  Centring then uses that same number
        # in this very pass, so the card does not drift a frame behind.
        needs = self._empty_card_height()
        card_w, measured_h = size_of("empty_state_card")
        card_h = needs or measured_h
        if card_w <= 0 or card_h <= 0:  # not laid out yet: estimate for frame 1
            card_w = min(360, max(240, int(getattr(geo, "scene_w", 800)) - 180))
            card_h = _EMPTY_CARD_H
        if needs and abs(needs - measured_h) > 1:
            try:
                configure("empty_state_card", height=int(needs))
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        # ``get_item_pos`` is parent-content relative and matches the space
        # ``pos=`` is applied in, which is why the image offset is read from the
        # image rather than assumed from the hint-row height.
        image_origin = (0, 43)
        if get_pos is not None:
            try:
                origin = list(get_pos("scene_image"))
                image_origin = (int(origin[0]), int(origin[1]))
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        image_w, image_h = size_of("scene_image")
        if image_w <= 0 or image_h <= 0:
            image_w = int(getattr(geo, "image_w", 800))
            image_h = int(getattr(geo, "image_h", 400))
        base_x = image_origin[0] + max(0, (image_w - card_w) // 2)
        base_y = image_origin[1] + max(0, (image_h - card_h) // 2)
        # On a clean launch (no part imported) the centred import prompt sits
        # right on top of the default Scanner gizmo, making its arrows/rings
        # look unusable.  The Scanner is mid-canvas, so keep the card at the
        # top edge while handles are armed; it returns to the centre when the
        # gizmo is put away (选择) or once a part is imported and it hides.
        # (A bottom anchor was tried first: on a short canvas the 151 px card
        # still reached the gizmo at ~56% height.)
        if not has_part and self._gizmo_handles_are_visible():
            base_y = image_origin[1] + 12
        # The pose-score card owns the canvas' top-left corner.  On a canvas
        # narrower than ~1000 px the centred prompt landed on top of it and
        # the two translucent cards printed through each other ("警告" under
        # "尚未导入工件", the score bars under the body text).  Step aside:
        # right of the score card, else below it, else the far corner.
        if not has_part:
            base_x, base_y = self._empty_card_avoid_score(
                (base_x, base_y, card_w, card_h), image_origin, image_w, image_h
            )
        # Compact centred card is draggable so it never permanently hides the
        # arm or tracker; its offset is clamped inside the picture.
        off_x, off_y = getattr(self, "_empty_card_offset", (0, 0)) or (0, 0)
        min_dx = image_origin[0] - base_x
        max_dx = image_origin[0] + max(0, image_w - card_w) - base_x
        min_dy = image_origin[1] - base_y
        max_dy = image_origin[1] + max(0, image_h - card_h) - base_y
        off_x = max(min_dx, min(max_dx, int(off_x)))
        off_y = max(min_dy, min(max_dy, int(off_y)))
        self._empty_card_offset = (off_x, off_y)
        pos = (base_x + off_x, base_y + off_y)
        self._empty_card_pos = (int(pos[0]), int(pos[1]), int(card_w), int(card_h))
        # Viewport-space rect for drag hit-testing.  ``pos`` is relative to the
        # scene panel's content origin, so derive that origin from the live
        # image: its viewport rect minus its parent-relative position.  The old
        # code used the workspace origin instead, which shifted the hit rect by
        # the whole scene-panel offset -- the visible card could not be grabbed
        # and the shifted rect stole clicks elsewhere on the canvas.
        vp_origin = None
        rect = self._scene_widget_rect() if hasattr(self, "_scene_widget_rect") else None
        if rect is not None and get_pos is not None:
            try:
                local = list(get_pos("scene_image"))
                vp_origin = (
                    float(rect[0]) - float(local[0]),
                    float(rect[1]) - float(local[1]),
                )
            except Exception:  # pragma: no cover - depends on DPG build
                vp_origin = None
        if vp_origin is None and get_pos is not None:
            try:
                panel_pos = list(get_pos("scene_panel"))
                wx, wy = self._workspace_origin()
                vp_origin = (
                    wx + float(panel_pos[0]) + studio_layout.WINDOW_PAD_X,
                    wy + float(panel_pos[1]) + studio_layout.WINDOW_PAD_Y,
                )
            except Exception:  # pragma: no cover - depends on DPG build
                vp_origin = None
        if vp_origin is not None:
            self._empty_card_viewport = (
                vp_origin[0] + pos[0],
                vp_origin[1] + pos[1],
                int(card_w),
                int(card_h),
            )
        try:
            configure("empty_state_card", show=not has_part, pos=[int(pos[0]), int(pos[1])])
        except Exception:  # pragma: no cover - depends on DPG build
            try:
                configure("empty_state_card", show=not has_part)
            except Exception:
                pass

    def _score_hud_rect(
        self, image_origin: Tuple[int, int], image_w: int, image_h: int
    ) -> Optional[Tuple[int, int, int, int]]:
        """Panel-content rect of the pose-score card, or None when hidden.

        Mirrors :meth:`_sync_score_hud` (same anchor, margin and size rules)
        so another overlay can be placed against it in the same pass.
        """
        exists = getattr(self.dpg, "does_item_exist", None)
        try:
            if exists is not None and not exists("score_hud"):
                return None
        except Exception:  # pragma: no cover - depends on DPG build
            return None
        if self._canvas_is_frozen() or not bool(getattr(self.state, "part_path", "")):
            return None
        margin = 14
        width = min(studio_ui.SCORE_HUD_W, max(220, int(image_w) - 2 * margin))
        height = min(self._score_hud_height(), max(60, int(image_h) - 2 * margin))
        return (
            int(image_origin[0]) + margin,
            int(image_origin[1]) + margin,
            int(width),
            int(height),
        )

    def _empty_card_avoid_score(
        self,
        card: Tuple[int, int, int, int],
        image_origin: Tuple[int, int],
        image_w: int,
        image_h: int,
    ) -> Tuple[int, int]:
        """Base position for the empty-state card that clears the score card."""
        x, y, w, h = (int(value) for value in card)
        hud = self._score_hud_rect(image_origin, image_w, image_h)
        if hud is None:
            return x, y
        hx, hy, hw, hh = hud

        def overlaps(px: int, py: int) -> bool:
            return px < hx + hw and hx < px + w and py < hy + hh and hy < py + h

        if not overlaps(x, y):
            return x, y
        gap = 12
        left, top = int(image_origin[0]), int(image_origin[1])
        right, bottom = left + int(image_w), top + int(image_h)
        beside = hx + hw + gap
        if beside + w <= right:
            return beside, y
        below = hy + hh + gap
        if below + h <= bottom:
            return left + max(0, (int(image_w) - w) // 2), below
        return max(left, right - w), max(top, bottom - h)

    def _empty_card_at(self, x: float, y: float) -> bool:
        """True when the pointer is over the draggable empty-state card."""
        if bool(getattr(self.state, "part_path", "")):
            return False
        rect = getattr(self, "_empty_card_viewport", None)
        if not rect:
            return False
        left, top, width, height = rect
        return left <= x <= left + width and top <= y <= top + height

    def _score_hud_height(self) -> int:
        """Height the card needs for its current tier -- measured, not summed.

        The constants are only the seed for the very first frame; afterwards
        the widgets that were actually laid out decide, because a text lays out
        by its line height and not by the height handed to ``add_text``.  On the
        live card the seed was 136 px while the four rows ended at 216 px, which
        is why rows three and four were cut off.
        """
        if getattr(self, "_score_open", False):
            seed = studio_ui.SCORE_HUD_EXPANDED_H + int(
                getattr(self, "_hud_extra_h", 0) or 0
            )
        else:
            seed = studio_ui.SCORE_HUD_COLLAPSED_H
        measured = self._measure_score_hud_content()
        if measured > 0:
            self._score_hud_measured = measured
            return measured
        return int(getattr(self, "_score_hud_measured", 0) or seed)

    def _measure_score_hud_content(self) -> int:
        """Bottom of the last laid-out item plus the bottom pad, in client px.

        Returns 0 when nothing has been laid out yet (or in a bare test
        workspace), so the caller keeps its seed instead of collapsing the card
        to nothing.
        """
        dpg = self.dpg
        get_pos = getattr(dpg, "get_item_pos", None)
        get_size = getattr(dpg, "get_item_rect_size", None)
        exists = getattr(dpg, "does_item_exist", None)
        if get_pos is None or get_size is None:
            return 0
        last = (
            "score_body"
            if getattr(self, "_score_open", False)
            else f"score_row_{pose_score.DIMENSIONS[-1]}"
        )
        if exists is not None:
            try:
                if not exists(last):
                    return 0
            except Exception:  # pragma: no cover - depends on DPG build
                return 0
        try:
            point = list(get_pos(last))
            size = list(get_size(last))
        except Exception:  # pragma: no cover - depends on DPG build
            return 0
        if len(point) < 2 or len(size) < 2:
            return 0
        if float(size[1]) <= 0.0:
            # Never laid out (or a hidden group): a zero-height rect would
            # otherwise report the card as shorter than the rows above it.
            return 0
        top = float(point[1])
        bottom = top + float(size[1])
        if top <= 0.0:
            # A body that is toggled off reports a zero rect: it must not
            # shrink the card around the rows that are still visible.
            return 0
        return int(round(bottom + studio_ui.SCORE_HUD_PAD))

    def _sync_score_hud(self, geo: Any) -> None:
        """Pins the card to the canvas' top-left, one margin inside it.

        The navigation cube owns the top-*right* corner (``cube_zones``), so the
        HUD takes the opposite corner.  Anchoring to the *image* origin rather
        than the panel origin is what keeps it off the hint row above the
        canvas.  On a narrow canvas the card shrinks instead of running off the
        picture.
        """
        configure = getattr(self.dpg, "configure_item", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if configure is None or (exists is not None and not exists("score_hud")):
            return
        get_pos = getattr(self.dpg, "get_item_pos", None)
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        origin = (0, 43)
        if get_pos is not None:
            try:
                point = list(get_pos("scene_image"))
                origin = (int(point[0]), int(point[1]))
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        image_w, image_h = int(getattr(geo, "image_w", 800)), int(getattr(geo, "image_h", 400))
        if get_size is not None:
            try:
                size = list(get_size("scene_image"))
                if int(size[0]) > 0 and int(size[1]) > 0:
                    image_w, image_h = int(size[0]), int(size[1])
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        margin = 14
        width = min(studio_ui.SCORE_HUD_W, max(220, image_w - 2 * margin))
        height = min(self._score_hud_height(), max(60, image_h - 2 * margin))
        try:
            configure(
                "score_hud",
                width=int(width),
                height=int(height),
                pos=[origin[0] + margin, origin[1] + margin],
                # The score describes the 3D pose of an imported workpiece:
                # hide it over an enlarged feed, and gate it completely before
                # import so step 02 never shows a score for a part that does
                # not exist (P0 workflow gate).
                show=(not self._canvas_is_frozen())
                and bool(getattr(self.state, "part_path", "")),
            )
        except Exception:  # pragma: no cover - depends on DPG build
            pass

    def _geometry(self) -> studio_layout.StudioGeometry:
        """Current column split, falling back to a default for bare workspaces."""
        geo = getattr(self, "_geo", None)
        if geo is not None:
            return geo
        return studio_layout.compute_geometry(1600, 1000)

    def _preview_size(self) -> Tuple[int, int]:
        geo = getattr(self, "_geo", None)
        return geo.preview_size if geo is not None else _PREVIEW_WINDOW_SIZE

    def _viewport_client(self) -> Tuple[int, int]:
        """Client size in DPG points, or the planned size when unavailable."""
        dpg = self.dpg
        get_w = getattr(dpg, "get_viewport_client_width", None)
        get_h = getattr(dpg, "get_viewport_client_height", None)
        plan = getattr(self, "_plan", None)
        fallback = (plan.width, plan.height) if plan is not None else (1600, 1000)
        if get_w is None or get_h is None:
            return fallback
        try:
            width, height = int(get_w()), int(get_h())
        except Exception:  # pragma: no cover - viewport not created yet
            return fallback
        if width < 320 or height < 240:
            return fallback
        return width, height

    def _tree_body_height(self, panel_h: int) -> int:
        """Height of the scrolling tree body that keeps the footer on screen.

        The body starts below a pinned header whose height depends on the font
        and on whether the import hint is showing, so the live y offset of the
        body is used when DearPyGui can report it; the constant is only the
        first-frame estimate.  The fixed footer strip, the item gap above it
        and the panel's bottom pad are charged as well.
        """
        top = _TREE_BODY_HEADER_H
        get_pos = getattr(self.dpg, "get_item_pos", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if get_pos is not None and (exists is None or exists("tree_body")):
            try:
                measured = int(list(get_pos("tree_body"))[1])
                if measured > 0:
                    top = measured
            except Exception:  # pragma: no cover - not laid out yet
                pass
        reserve = (
            _TREE_FOOTER_H
            + studio_layout.ITEM_SPACING_Y
            + studio_layout.WINDOW_PAD_Y
        )
        return max(80, int(panel_h) - top - reserve)

    def _apply_geometry(self, geo: studio_layout.StudioGeometry) -> None:
        """Pushes one geometry into the live widget tree."""
        dpg = self.dpg
        configure = getattr(dpg, "configure_item", None)
        exists = getattr(dpg, "does_item_exist", None)
        if configure is None:
            self._geo = geo
            return

        def resize(tag: str, width: float, height: Optional[float] = None) -> None:
            if exists is not None and not exists(tag):
                return
            kwargs: Dict[str, Any] = {"width": int(width)}
            if height is not None:
                kwargs["height"] = int(height)
            configure(tag, **kwargs)

        resize("scene_panel", geo.scene_w, geo.body_h)
        if geo.tree_visible:
            resize("tree_panel", geo.tree_w, geo.body_h)
            inner = max(120, geo.tree_w - 2 * studio_layout.WINDOW_PAD)
            resize("tree_body", inner, self._tree_body_height(geo.body_h))
            # One name width for band rows and leaf rows keeps every eye on
            # the same right-hand column at any panel width.
            name_w = studio_ui.tree_name_width(inner)
            for node_id, _label, _layer in studio_state.SCENE_TREE:
                resize(f"tree_sel_{node_id}", name_w)
            for group_id in studio_state.TREE_GROUPS:
                resize(f"tree_sel_{group_id}", name_w)
                resize(f"tree_band_{group_id}", inner)
            resize("tree_filter", max(80, inner - 8))
            # Trajectory-point rows are rebuilt after every plan edit; keep the
            # name width so new rows line up with the static tree rows.
            self._tree_name_width = name_w
            resize("tree_tp_title", max(80, name_w - studio_ui.TREE_INDENT))
            for row_index in range(int(getattr(self, "_tp_rows", 0) or 0)):
                resize(
                    f"tree_tp_sel_{row_index}",
                    max(80, name_w - studio_ui.TREE_INDENT),
                )
        # A collapsed column must be *hidden*, not merely narrowed: a zero-width
        # child window still draws its border and steals a row of pixels from
        # the canvas.  ``show=False`` removes it from the layout entirely.
        # Separators shrink with their columns and disappear with a collapsed
        # side, so a narrow layout never pays for a handle it cannot use.
        resize("tree_splitter", _SPLITTER_W, geo.body_h)
        resize("panel_splitter", _SPLITTER_W, geo.body_h)
        dock_open = int(getattr(self, "_preview_dock_h", 0) or 0) > 0
        resize(
            "dock_splitter",
            max(320, geo.window_w - 2 * studio_layout.WINDOW_PAD),
            _SPLITTER_H,
        )
        for tag, visible in (
            ("tree_panel", geo.tree_visible),
            ("control_panel", geo.panel_visible),
            ("tree_splitter", geo.tree_visible),
            ("panel_splitter", geo.panel_visible),
            ("dock_splitter", dock_open),
        ):
            if exists is not None and not exists(tag):
                continue
            try:
                configure(tag, show=bool(visible))
            except Exception:  # pragma: no cover - depends on DPG build
                pass
        if geo.panel_visible:
            resize("control_panel", geo.panel_w, geo.body_h)
            # Exact split: the panel's own padding, the gap, then the pinned
            # action band.  The old -46 left the primary button floating with
            # a strip of dead panel underneath it.
            resize(
                "control_scroll",
                geo.panel_w - 24,
                self._joint_scroll_height(geo),
            )
            bar_w = max(160, int(geo.panel_w) - 44)
            for tag in ("plan_progress", "btn_replan_primary"):
                if exists is None or exists(tag):
                    try:
                        configure(tag, width=bar_w)
                    except Exception:  # pragma: no cover - depends on DPG build
                        pass
            # Form fields and switches keep hugging their build-time widths
            # unless re-fitted here: widening the panel must widen them too.
            self._sync_panel_widths()
        if exists is None or exists("scene_image"):
            # uv crops the render to the canvas aspect instead of stretching the
            # scene; a failure here is cosmetic only, so never abort the layout.
            try:
                configure(
                    "scene_image",
                    width=int(geo.image_w),
                    height=int(geo.image_h),
                    uv_min=[float(geo.uv[0]), float(geo.uv[1])],
                    uv_max=[float(geo.uv[2]), float(geo.uv[3])],
                )
            except Exception:  # pragma: no cover - depends on DPG build
                resize("scene_image", geo.image_w, geo.image_h)
        for tag, wrap in (("scene_hint", geo.scene_w - 28),):
            if exists is None or exists(tag):
                configure(tag, wrap=int(wrap))
        # The status row re-pins itself instead of wrapping: see
        # _sync_status_row for why a wrap width cannot right-align the hint.
        self._sync_status_row()
        self._sync_empty_state(geo)
        self._sync_transport(geo)
        self._sync_score_hud(geo)
        sync_joint = getattr(self, "_sync_joint_dock", None)
        if sync_joint is not None:
            sync_joint(geo)
        sync_coverage = getattr(self, "_sync_coverage_panel", None)
        if sync_coverage is not None:
            sync_coverage(geo)
        self._sync_side_toggle(geo)
        self._geo = geo

    def _measure_top_chrome(self) -> Optional[int]:
        """Offset of the body row from the window origin, or ``None``.

        This is the whole fixed band above the body: window padding, the icon
        toolbar, the plan banner (whose height depends on the font and on how
        many lines the message wraps to) and the item spacing between them.

        Measuring the *sum of the row heights* is not enough -- DearPyGui lays
        text out at its line height, which is a few points taller than the
        reported rect size, so the sum came out ~27 px short and the deficit was
        taken from the last row of the window: the status bar, silently clipped.
        Reading one real position is exact.
        """
        get_pos = getattr(self.dpg, "get_item_pos", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if get_pos is None or (exists is not None and not exists("body_row")):
            return None
        try:
            y = int(list(get_pos("body_row"))[1])
        except Exception:  # pragma: no cover - depends on DPG build
            return None
        # A row that has not been laid out yet reports 0; falling back to the
        # constant is better than a body that swallows the status bar.
        return y if y >= 40 else None

    def _measure_scene_chrome(self) -> Optional[int]:
        """In-panel chrome above the 3D image, measured from the live widgets.

        The scene panel stacks a caption hint row and then the image; the
        transport capsule floats and the capture-back button is hidden, so no
        button row is in flow.  Reading the image's own offset (plus the bottom
        window padding) is exact and independent of the font, of how many lines
        the hint wraps to and of the panel width.  ``None`` on the first frame,
        when the child windows are not laid out yet.
        """
        get_pos = getattr(self.dpg, "get_item_pos", None)
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if get_pos is None or get_size is None:
            return None
        if exists is not None and not exists("scene_image"):
            return None
        try:
            top = int(list(get_pos("scene_image"))[1])
            hint = int(list(get_size("scene_hint"))[1])
        except Exception:  # pragma: no cover - depends on DPG build
            return None
        # A not-yet-laid-out image reports 0; the hint may legitimately be one
        # or two lines, so only reject values that cannot be real.
        if top < 24 or hint <= 0:
            return None
        return top + studio_layout.WINDOW_PAD_Y

    def _vertical_budget(self) -> int:
        """Everything above, beside and below the body, in client units.

        ``_measure_top_chrome`` reports the real offset of the body row (so the
        banner may be one line or three); the two band gaps and the status bar
        are constants because nothing above changes their height.
        """
        top = self._measure_top_chrome()
        if top is None:  # first frame: nothing is laid out yet
            return studio_layout.chrome_budget(include_menu=False)
        return (
            top
            + 2 * studio_layout.ITEM_SPACING_Y
            + studio_ui.STATUS_BAR_H
            + studio_layout.WINDOW_PAD_Y
        )

    def _menu_bar_height(self) -> int:
        """Height of the viewport menu bar in DPG points.

        The menu bar is painted over the client area, so the workspace has to
        start below it. The live height depends on the font size, hence the
        query; :data:`studio_layout.MENU_BAR_HEIGHT` is only a first-frame
        estimate (a wrong value for one frame costs no more than a clipped row).
        """
        if getattr(self, "_ribbon_shell", None) is not None:
            # The Qt Ribbon replaced the DPG menu bar; the workspace starts
            # at the top of the embedded viewport.
            return 0
        dpg = self.dpg
        getter = getattr(dpg, "get_item_rect_size", None)
        if getter is not None:
            try:
                size = getter("studio_menu_bar")
                height = int(list(size)[1])
            except Exception:  # pragma: no cover - item not laid out yet
                height = 0
            if 8 <= height <= 200:
                return height
        return studio_layout.MENU_BAR_HEIGHT

    def _layout_now(self) -> None:
        """Recomputes the layout from the live client size (called from pump).

        The workspace is a normal (title-bar-less) window placed below the
        viewport menu bar. The preview strip is a child of that window, so the
        workspace now uses the *full* client width; only its body loses the
        dock height. No preview can be hidden behind the canvas any more.
        """
        self._arrange_previews()
        arrangement = getattr(self, "_arrangement", None)
        if arrangement is None:  # pragma: no cover - defensive
            return
        client_w, client_h = self._viewport_client()
        band = int(arrangement.app_top)
        dock_h = int(getattr(self, "_preview_dock_h", 0))
        # The horizontal separator sits between the body and the dock, and DPG
        # puts an item-spacing gap on both sides of it. Charge the same budget
        # the body would have lost if the dock itself were taller.
        dock_budget = dock_h + (_SPLITTER_H + studio_layout.GAP if dock_h else 0)
        # ``client_h - band`` is already the workspace window height, so the
        # menu band is not part of the budget any more -- it used to be
        # subtracted twice, which is why the old numbers only *looked* right.
        self._chrome_h = self._vertical_budget()
        geo = studio_layout.compute_geometry(
            client_w,
            client_h - band,
            self._preview_size(),
            preview_dock_h=dock_budget,
            side=str(getattr(self, "_side_pref", "auto") or "auto"),
            chrome_h=self._chrome_h,
            splitter_w=_SPLITTER_W,
            scene_chrome_h=self._measure_scene_chrome(),
        )
        geo = studio_layout.apply_split_overrides(
            geo, getattr(self, "_split_overrides", None)
        )
        self._apply_geometry(geo)
        configure = getattr(self.dpg, "configure_item", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if configure is not None and (exists is None or exists("studio_main")):
            configure(
                "studio_main",
                width=geo.window_w,
                height=geo.window_h,
                pos=[0, band],
            )
        self._docked = arrangement.docked
        if getattr(self, "_console_visible", False):
            # The console is anchored to the canvas, so a resize must move it
            # with the canvas instead of leaving it over the scene tree.
            self._place_console()
        if os.environ.get("INSPECT_STUDIO_SCENE_DEBUG", "").strip():
            # Where DearPyGui thinks the 3D image lives, in the same coordinate
            # space the mouse reports. The gizmo hit test depends on it: if this
            # is parent-relative instead of viewport-absolute, every grab lands
            # offset by the panel origin and the manipulator looks dead.
            rect = ""
            get_min = getattr(self.dpg, "get_item_rect_min", None)
            get_size = getattr(self.dpg, "get_item_rect_size", None)
            if get_min is not None and get_size is not None:
                try:
                    origin = get_min("scene_image")
                    size = get_size("scene_image")
                    rect = (
                        f" rect=({origin[0]:.0f},{origin[1]:.0f})"
                        f"+{size[0]:.0f}x{size[1]:.0f}"
                        f" centre=({origin[0] + size[0] / 2:.0f},"
                        f"{origin[1] + size[1] / 2:.0f})"
                    )
                except Exception as exc:  # pragma: no cover - DPG build dependent
                    rect = f" rect=unavailable:{type(exc).__name__}"
            print(f"[layout] canvas{rect}", file=sys.stderr)
        if os.environ.get("INSPECT_STUDIO_LAYOUT_TRACE", "").strip():
            print(
                f"[layout] client={self._viewport_client()} mode=dock "
                f"top={band} app={geo.window_w}x{geo.window_h} "
                f"scene={geo.scene_w} tree={geo.tree_w} panel={geo.panel_w} "
                f"body={geo.body_h} image={geo.image_w}x{geo.image_h} uv={geo.uv} "
                f"dock={dock_h} origins={getattr(self, '_preview_origins', {})}",
                file=sys.stderr,
            )

    def _on_viewport_resize(self, _sender: Any = None, _app_data: Any = None) -> None:
        """DPG resize callback: only flags the re-flow for pump()."""
        self._layout_dirty = True

    def _pump_layout(self) -> None:
        if not getattr(self, "_layout_dirty", False):
            # Cold-start settle: the startup layout ran before any widget had
            # been laid out, so every "measured" value was still a constant.
            # One re-flow once DearPyGui has really laid the rows out (a few
            # frames in) replaces those constants with live numbers -- the
            # cold-start clip fix; afterwards only drift triggers a re-flow.
            frames = int(getattr(self, "_layout_settle_frames", 0) or 0) + 1
            self._layout_settle_frames = frames
            if frames == 4:
                self._layout_dirty = True
            elif frames > 4:
                self._pump_chrome_drift()
            return
        now = time.monotonic()
        if now - float(getattr(self, "_last_layout_tick", 0.0)) < 0.15:
            return
        self._layout_dirty = False
        self._last_layout_tick = now
        self._layout_now()

    def _pump_chrome_drift(self) -> None:
        """A 2 Hz check that the measured chrome still matches the layout.

        The feed dock's per-feed chrome and the pinned action bar depend on
        live text (a HUD gains its second line when the first sensor frame
        arrives; the action bar grows with the font).  The startup layout can
        only guess at both, so the first live frame clipped its bottom row.
        When the measurement drifts from what the layout applied, re-flow
        through the same throttled path a resize takes.
        """
        now = time.monotonic()
        if now - float(getattr(self, "_last_chrome_check", 0.0)) < 0.5:
            return
        self._last_chrome_check = now
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        if get_size is None:
            return
        try:
            dock_chrome = self._measure_dock_panel_chrome()
            exists = getattr(self.dpg, "does_item_exist", None)
            action_h = 0
            if exists is None or exists("action_bar"):
                action_h = int(list(get_size("action_bar"))[1])
        except Exception:  # pragma: no cover - fake/legacy DPG
            return
        applied_dock = getattr(self, "_dock_panel_chrome_used", None)
        if applied_dock is not None and dock_chrome != int(applied_dock):
            self._layout_dirty = True
            return
        applied_action = getattr(self, "_action_bar_chrome_used", None)
        if (
            action_h > studio_ui.ACTION_BAR_H
            and applied_action is not None
            and action_h != int(applied_action)
        ):
            self._layout_dirty = True

    def _workspace_origin(self) -> Tuple[float, float]:
        """Viewport origin of the workspace window (below the menu band)."""
        get_pos = getattr(self.dpg, "get_item_pos", None)
        if get_pos is not None:
            try:
                pos = get_pos("studio_main")
                if pos:
                    return float(pos[0]), float(pos[1])
            except Exception:  # pragma: no cover - window not laid out yet
                pass
        return 0.0, float(self._menu_bar_height())

    def _splitter_rects(self) -> Dict[str, Tuple[float, float, float, float]]:
        """Viewport rectangles of the visible separators.

        DPG 2.3.1's ``get_item_rect_min`` raises ``KeyError('rect_min')`` for
        child windows, so it cannot be used here.  ``get_item_pos`` is reliable:
        for a child it is relative to the parent window's content origin, and
        the workspace is a direct child of the viewport, so adding the parent
        window's viewport position gives the same space as ``get_mouse_pos``.
        Comparing those two spaces used to be off by the whole toolbar/banner
        stack (~39 px), which made the grab zone miss the painted divider.
        """
        geo = self._geometry()
        origin_x, origin_y = self._workspace_origin()
        scene_left, _, _, _ = geo.scene_rect()
        fallbacks: Dict[str, Tuple[float, float, float, float]] = {}
        if geo.tree_visible and geo.tree_w > 0:
            fallbacks["tree_splitter"] = (
                origin_x + scene_left - studio_layout.GAP - _SPLITTER_W,
                origin_y + studio_layout.WINDOW_PAD,
                float(_SPLITTER_W),
                float(geo.body_h),
            )
        if geo.panel_visible and geo.panel_w > 0:
            fallbacks["panel_splitter"] = (
                origin_x + scene_left + geo.scene_w + studio_layout.GAP,
                origin_y + studio_layout.WINDOW_PAD,
                float(_SPLITTER_W),
                float(geo.body_h),
            )
        if int(getattr(self, "_preview_dock_h", 0) or 0) > 0:
            fallbacks["dock_splitter"] = (
                origin_x + studio_layout.WINDOW_PAD,
                origin_y + studio_layout.WINDOW_PAD + geo.body_h + studio_layout.GAP,
                float(max(320, geo.window_w - 2 * studio_layout.WINDOW_PAD)),
                float(_SPLITTER_H),
            )

        rects: Dict[str, Tuple[float, float, float, float]] = {}
        get_pos = getattr(self.dpg, "get_item_pos", None)
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        configure = getattr(self.dpg, "get_item_configuration", None)
        for tag, fallback in fallbacks.items():
            if exists is not None and not exists(tag):
                continue
            if configure is not None:
                try:
                    if not bool(configure(tag).get("show", True)):
                        continue
                except Exception:  # pragma: no cover - fake DPG/legacy build
                    pass
            if get_pos is not None and get_size is not None:
                try:
                    pos = list(get_pos(tag))
                    size = list(get_size(tag))
                    if size and size[0] > 0 and size[1] > 0:
                        rects[tag] = (
                            origin_x + float(pos[0]), origin_y + float(pos[1]),
                            float(size[0]), float(size[1]),
                        )
                        continue
                except Exception:  # pragma: no cover - not laid out yet
                    pass
            rects[tag] = fallback
        return rects

    def _splitter_at(self, x: float, y: float) -> Optional[str]:
        """Separator under a viewport point, with a small grab margin."""
        for tag, (left, top, width, height) in self._splitter_rects().items():
            if (left - 4 <= x <= left + width + 4
                    and top - 4 <= y <= top + height + 4):
                return tag
        return None

    def _splitter_cursor(self) -> Optional[str]:
        """Resize cursor direction for the current separator gesture (Win32).

        Called on every ``WM_SETCURSOR`` message, so it must stay allocation
        free and never touch DPG.  An active drag keeps its cursor even when
        the pointer slips a few pixels off the thin divider.
        """
        drag = getattr(self, "_splitter_drag", None)
        name = drag.get("name") if drag else getattr(self, "_splitter_hot", None)
        if name == "dock_splitter":
            return "ns"
        if name in ("tree_splitter", "panel_splitter"):
            return "ew"
        return None

    def _set_splitter_hot(self, name: Optional[str]) -> None:
        if name == getattr(self, "_splitter_hot", None):
            return
        previous = getattr(self, "_splitter_hot", None)
        if previous:
            self._apply_item_theme(previous, "studio_theme_splitter")
        if name:
            self._apply_item_theme(name, "studio_theme_splitter_hot")
        self._splitter_hot = name
        hook = getattr(self, "_file_drop", None)
        refresher = getattr(hook, "refresh_cursor", None)
        if refresher is not None:
            refresher()  # WM_SETCURSOR is not sent again until the mouse moves

    def _pump_splitter(self) -> None:
        """Turns a press/drag on a separator into a clamped layout override."""
        pos = self._pointer()
        picker = self._import_dialog_active() or bool(
            getattr(self, "_press_in_import_dialog", False)
        )
        self._set_splitter_hot(self._splitter_at(*pos) if pos and not picker else None)

        if getattr(self, "_splitter_press_pending", False):
            self._splitter_press_pending = False
            # A press on a floating window or on the modal import picker that
            # sits above the canvas belongs to that window, even when it lands
            # on a separator underneath it.
            name = (
                None
                if not pos or picker or self._floating_view_at(*pos)
                else self._splitter_at(*pos)
            )
            if name is not None:
                geo = self._geometry()
                self._splitter_drag = {
                    "name": name,
                    "x": pos[0],
                    "y": pos[1],
                    "start_tree": int(geo.tree_w),
                    "start_panel": int(geo.panel_w),
                    "start_dock": int(getattr(self, "_preview_dock_h", 0) or 0),
                    "dx": 0.0,
                    "dy": 0.0,
                }
                # A separator grab must never also orbit the camera or select
                # an object when the button is released.
                self._drag_pos = None
                self._press_pos = None
                self._pick_pending = False

        drag = getattr(self, "_splitter_drag", None)
        if drag is None or pos is None:
            return
        dx, dy = pos[0] - drag["x"], pos[1] - drag["y"]
        if abs(dx - drag["dx"]) < 1.0 and abs(dy - drag["dy"]) < 1.0:
            return
        drag["dx"], drag["dy"] = dx, dy
        name = drag["name"]
        if name == "tree_splitter":
            self._split_overrides["tree"] = int(drag["start_tree"] + dx)
        elif name == "panel_splitter":
            # The panel sits to the right of the handle: dragging right makes
            # the canvas wider and the panel correspondingly narrower.
            self._split_overrides["panel"] = int(drag["start_panel"] - dx)
        elif name == "dock_splitter":
            # The dock sits below the handle: dragging up makes it taller.
            self._dock_height_override = int(drag["start_dock"] - dy)
        self._last_layout_tick = 0.0  # no 0.15 s throttle while dragging
        self._layout_dirty = True

    def _row_widths(self) -> Tuple[int, int]:
        """Label/field widths that fit the control column.

        The panel is ~354 px of usable width on a 1440 screen while the fixed
        row was 176 + 6 + 220 = 418 px: the right end of every slider and the
        spin buttons of every numeric input were clipped, on every resolution
        below 2560 at 150% scaling. Descend from the design widths instead of
        overflowing, and never go below a readable minimum.
        """
        geo = self._geometry()
        available = max(240, int(geo.panel_w) - 56)  # scroll padding + spacing
        # Fixed 110 px label column (the redesign grid); the control column
        # takes the remainder.  Only on a panel too narrow to hold both
        # minimums does the label shrink so the field never clips.
        label = max(96, min(_LABEL_W, 110))
        if label + 120 + 14 > available:
            label = max(96, available - 120 - 14)
        field = max(120, available - label - 14)
        return label, field

    def _switch_widths(self) -> Tuple[int, int]:
        """(label, switch) widths of a switch row.

        The label gets the larger share: Chinese captions such as
        "标志点识别 / 双目匹配" are ~10 glyphs wide and were clipped when the
        pill took everything the old fixed 120 px label left over.
        """
        available = max(240, int(self._geometry().panel_w) - 56)
        switch = max(88, min(112, int(available * 0.30)))
        label = max(120, available - switch - 7)
        return label, switch

    def _sync_panel_widths(self) -> None:
        """Re-fits every registered panel control to the current column.

        ``_form_row`` / ``_toggle_row`` size their widgets once at build time;
        widening the panel afterwards used to leave them hugging the left
        edge with dead space on the right.  Each re-flow re-runs this, so the
        control column always ends at the same x as the panel's right edge.
        """
        configure = getattr(self.dpg, "configure_item", None)
        if configure is None:
            return
        label_w, field_w = self._row_widths()
        available = max(240, int(self._geometry().panel_w) - 56)
        _switch_label, switch_w = self._switch_widths()
        # Equal-split rows: the gaps between DPG group items cost ~7 px each.
        half_w = max(88, (available - 7) // 2)
        third_w = max(88, (available - 14) // 3)
        quarter_w = max(72, (available - 21) // 4)
        widths = {
            "field": field_w,
            "switch": switch_w,
            "half": half_w,
            "third": third_w,
            "quarter": quarter_w,
            "full": available,
            # Pendant header buttons: what the title and the axis count leave.
            "jbtn": max(56, (available - 204) // 3),
            # A bordered card inside a section card: one border + padding each.
            "card": max(200, available - 24),
            "kpi": max(88, (available - 18) // 3),
        }
        targets = list(getattr(self, "_panel_stretch", []) or [])
        exists = getattr(self.dpg, "does_item_exist", None)
        for tag, kind in _PANEL_STRETCH_TAGS.items():
            if exists is not None and not exists(tag):
                continue
            targets.append((tag, kind))
        for item, kind in targets:
            width = widths.get(kind)
            if width is None:
                width = self._weighted_width(kind, available, field_w)
            try:
                configure(item, width=width)
            except Exception:  # pragma: no cover - stale/deleted item
                pass
        self._sync_text_wraps()

    @staticmethod
    def _weighted_width(kind: str, available: int, default: int) -> int:
        """Width of one cell of a weighted row (``"row:<index>/<w0>,<w1>,..."``).

        A row of mixed controls (a combo plus two buttons) cannot use the equal
        ``half`` / ``third`` kinds; the weights say how the usable width is
        split.  The ~7 px gap DearPyGui leaves between group items is charged
        before the split, so the last cell ends at the panel's right edge.
        """
        try:
            head, _, tail = str(kind).partition("/")
            if not head.startswith("row:"):
                return default
            index = int(head[4:])
            weights = [max(0.01, float(part)) for part in tail.split(",")]
            usable = max(1, int(available) - 7 * (len(weights) - 1))
            return max(48, int(usable * weights[index] / sum(weights)))
        except (ValueError, IndexError):
            return default

    def _sync_text_wraps(self) -> None:
        """Re-wraps the panel's full-row text to the live column width.

        Hint and readout lines are built with ``wrap=self._wrap()`` -- the
        width of the panel *at build time*.  After the column widened they kept
        breaking at the old, narrow measure, so every explanation stayed a thin
        ragged column on the left of a wide panel.  Only full-row wraps (>=
        200 px) are touched; the small label wraps beside a field are left as
        they are.
        """
        dpg = self.dpg
        children = getattr(dpg, "get_item_children", None)
        item_type = getattr(dpg, "get_item_type", None)
        get_config = getattr(dpg, "get_item_configuration", None)
        configure = getattr(dpg, "configure_item", None)
        exists = getattr(dpg, "does_item_exist", None)
        if None in (children, item_type, get_config, configure):
            return
        if exists is not None and not exists("control_scroll"):
            return
        wrap = int(self._wrap())
        if wrap == int(getattr(self, "_wrap_synced", 0)):
            return
        stack: List[Any] = ["control_scroll"]
        seen = 0
        while stack and seen < 4000:
            node = stack.pop()
            try:
                slots = children(node) or {}
            except Exception:  # pragma: no cover - stale item
                continue
            for kids in (slots.values() if isinstance(slots, dict) else ()):
                for kid in kids or ():
                    seen += 1
                    stack.append(kid)
                    try:
                        if not str(item_type(kid)).endswith("mvText"):
                            continue
                        current = int(get_config(kid).get("wrap", 0) or 0)
                        if current >= 200 and current != wrap:
                            configure(kid, wrap=wrap)
                    except Exception:  # pragma: no cover - stale item
                        continue
        self._wrap_synced = wrap

    def _measure_dock_header(self) -> int:
        """Dock height above the feed panels plus the dock's bottom pad.

        ``studio_ui.DOCK_HEADER_H`` (34 px) is the bar's own height, but the
        panels start where the dock's top pad, the 36 px bar and one item gap
        end: measured ``preview_row`` y = 51 in a 300 px dock, so the panels
        ran 17 px past the dock's bottom and the HUD's last line was cut.  The
        live y offset of ``preview_row`` plus the bottom pad is the real band;
        the constant stays as the floor for the first frame.
        """
        base = studio_ui.DOCK_HEADER_H
        get_pos = getattr(self.dpg, "get_item_pos", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if get_pos is None or (exists is not None and not exists("preview_row")):
            return base
        try:
            top = int(list(get_pos("preview_row"))[1])
        except Exception:  # pragma: no cover - not laid out yet
            return base
        if top <= 0:
            return base
        return max(base, top + studio_layout.WINDOW_PAD_Y)

    def _measure_dock_panel_chrome(self) -> int:
        """Per-feed chrome (everything but the picture), measured live.

        ``studio_ui.DOCK_PANEL_CHROME_H`` assumed a one-line HUD; a live
        tracker feed's HUD wraps to two lines and its bottom row was clipped
        by ~18 px on every cold start (measured: hud ends at 236 inside a 226
        panel).  The real chrome is pad + title bar + two spacings + the
        tallest HUD on screen; the constant stays as the floor so the first
        frame -- before any feed has been laid out -- keeps today's budget.
        """
        base = studio_ui.DOCK_PANEL_CHROME_H
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if get_size is None:
            return base
        bar_h = hud_h = 0
        for name in studio_state.VIEW_NAMES:
            if not getattr(self, "view_windows", {}).get(name):
                continue
            for prefix, store in ((f"bar_{name}", "bar"), (f"hud_{name}", "hud")):
                if exists is not None and not exists(prefix):
                    continue
                try:
                    height = int(list(get_size(prefix))[1])
                except Exception:  # pragma: no cover - not laid out yet
                    continue
                if height <= 0:
                    continue
                if store == "bar":
                    bar_h = max(bar_h, height)
                else:
                    hud_h = max(hud_h, height)
        if bar_h <= 0:
            return base
        chrome = (
            2 * studio_layout.WINDOW_PAD_Y
            + bar_h
            + 2 * studio_layout.ITEM_SPACING_Y
            + max(hud_h, studio_ui.DOCK_HUD_MIN_H)
        )
        return max(base, chrome)

    def _dock_side_chrome(self) -> int:
        """Per-feed chrome when the HUD sits beside the picture.

        Pad + title bar + one spacing: the HUD line and the spacing above it
        are no longer stacked under the image.  The floor is the constant
        budget minus that one-line strip, mirroring ``_measure_dock_panel_chrome``.
        """
        strip = studio_ui.DOCK_HUD_MIN_H + studio_layout.ITEM_SPACING_Y
        base = studio_ui.DOCK_PANEL_CHROME_H - strip
        get_size = getattr(self.dpg, "get_item_rect_size", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if get_size is None:
            return base
        bar_h = 0
        for name in studio_state.VIEW_NAMES:
            if not getattr(self, "view_windows", {}).get(name):
                continue
            tag = f"bar_{name}"
            if exists is not None and not exists(tag):
                continue
            try:
                bar_h = max(bar_h, int(list(get_size(tag))[1]))
            except Exception:  # pragma: no cover - not laid out yet
                continue
        if bar_h <= 0:
            return base
        return max(base, 2 * studio_layout.WINDOW_PAD_Y + bar_h + studio_layout.ITEM_SPACING_Y)

    def _place_dock_hud(self, name: str, side: bool) -> None:
        """Moves one feed's empty hint and HUD beside or under its picture."""
        placed = getattr(self, "_dock_hud_side", None)
        if placed is None:
            placed = self._dock_hud_side = {}
        if placed.get(name, False) == bool(side):
            return
        move = getattr(self.dpg, "move_item", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        parent = f"hudcol_{name}" if side else f"imgcol_{name}"
        if move is None or (exists is not None and not exists(parent)):
            return
        try:
            for tag in (f"empty_hint_{name}", f"hud_{name}"):
                if exists is None or exists(tag):
                    move(tag, parent=parent)
        except Exception:  # pragma: no cover - depends on DPG build
            return
        placed[name] = bool(side)

    def _arrange_previews(self) -> None:
        """Lays out the checkable feed combination inside the bottom dock.

        Every checked feed gets an equal column in one horizontal row
        (:func:`studio_layout.multiview_dock_geometry`), so 1-4 pictures keep
        the native 640x400 aspect and the dock keeps one fixed height budget
        instead of growing with the number of feeds.  With no feed checked the
        whole dock collapses and the 3D canvas takes the height back.

        ``_preview_origins`` still publishes a fallback origin for every open
        feed so the wheel/drag hit test works without a DPG query on the
        callback thread; :meth:`_preview_at` prefers the live widget rects.
        """
        client_w, client_h = self._viewport_client()
        band = self._menu_bar_height()
        views = getattr(self, "view_windows", {}) or {}
        names = [name for name in studio_layout.PREVIEW_ORDER if views.get(name)]

        # Horizontal budget: the workspace window and the dock child window
        # each inset their content by WINDOW_PAD, and the former by
        # WINDOW_PAD_X more; leaving that out clipped the fourth panel's right
        # edge when all four feeds were checked.
        available_w = max(
            320,
            client_w
            - 2 * studio_layout.WINDOW_PAD
            - 2 * studio_layout.WINDOW_PAD_X,
        )
        available_h = max(1, client_h - band)
        # The dock must never eat the 3D canvas: reserve a usable body first,
        # then hand the remainder to the dock.  Below a readable minimum the
        # strip is hidden rather than squashed into an unusable sliver.
        reserve = self._vertical_budget() + _MIN_SCENE_BODY_H
        max_dock_h = max(0, available_h - reserve)
        header_h = self._measure_dock_header()
        # Measured, not assumed: the HUD's line count is a property of the
        # live text, and a stale constant clipped its bottom row.
        panel_chrome = self._measure_dock_panel_chrome()
        self._dock_panel_chrome_used = panel_chrome
        panel_w = image_w = image_h = dock_h = 0
        hud_side = False
        hud_w = 0
        panel_chrome_used = panel_chrome
        layout = getattr(self, "_preview_layout", "equal")
        if names:
            budget = min(_MAX_PREVIEW_DOCK_H, max_dock_h)
            if layout == "thumb":
                budget = min(budget, 170)
            override = getattr(self, "_dock_height_override", None)
            if override is not None and max_dock_h >= _MIN_PREVIEW_DOCK_H:
                # A dragged separator is a *desired* total dock height: clamp
                # it to what this client can spare, then fit the columns into
                # the resulting picture budget.
                budget = studio_layout.clamp_dock_height(
                    override, max_dock_h, _MIN_PREVIEW_DOCK_H
                )
            # Wide columns (one or two feeds on a large client) put the HUD
            # beside the picture: the picture was ~240 px wide in a 1766 px
            # column while the HUD line under it took its height.  The side
            # layout is used only when the HUD keeps a readable width there.
            side_chrome = self._dock_side_chrome()
            side = studio_layout.multiview_dock_geometry(
                available_w,
                len(names),
                max_h=budget,
                header_h=header_h,
                panel_chrome_h=side_chrome,
            )
            room = side[0] - side[1] - 2 * studio_layout.WINDOW_PAD_X - studio_layout.GAP - 8
            if layout in ("grid", "thumb"):
                side = None
            if (
                side is not None
                and room >= _DOCK_HUD_SIDE_MIN_W
                and layout == "equal"
            ):
                panel_w, image_w, image_h, dock_h = side
                hud_side = True
                hud_w = min(_DOCK_HUD_SIDE_MAX_W, room)
                panel_chrome_used = side_chrome
            elif layout == "grid":
                # Two rows of two: split the available vertical budget between
                # two equal panel rows, two columns horizontally.
                two = studio_layout.multiview_dock_geometry(
                    available_w, 2, max_h=budget,
                    header_h=header_h, panel_chrome_h=panel_chrome,
                )
                panel_w, image_w = two[0], two[1]
                row_h = max(90, (budget - header_h - 8) // 2)
                image_h = max(60, row_h - panel_chrome)
                dock_h = min(budget, header_h + 2 * (image_h + panel_chrome) + 8)
            else:
                panel_w, image_w, image_h, dock_h = studio_layout.multiview_dock_geometry(
                    available_w,
                    len(names),
                    max_h=budget,
                    header_h=header_h,
                    panel_chrome_h=panel_chrome,
                )
            if dock_h < _MIN_PREVIEW_DOCK_H:
                panel_w = image_w = image_h = dock_h = 0

        # The primary feed is the most recently opened one while it is still
        # open: focus/diagnostics read it, and it falls back to the first open
        # feed so a closed favourite never leaves the dock without an anchor.
        current = getattr(self, "_preview_tab", None)
        active = current if current in names else (names[0] if names else None)
        self._preview_tab = active

        was_open = int(getattr(self, "_preview_dock_h", 0) or 0) > 0
        self._preview_dock_h = dock_h
        self._preview_cell_w = image_w
        self._preview_image_w = image_w
        self._preview_image_h = image_h
        self._preview_panel_w = panel_w
        if was_open and not names:
            # The last feed was just unchecked and the dock collapsed.  Point
            # at the Ribbon 视图 page where the preview checks live.
            self._status_hint = "传感器预览已全部收起 · Ribbon「视图」页可重新打开"
        tabs_shown = getattr(self, "view_tabs_shown", None)
        if tabs_shown is None:  # bare test doubles skip __init__
            tabs_shown = self.view_tabs_shown = {}
        self._arrangement = studio_layout.Arrangement(
            "dock", client_w, client_h - band, {}, band
        )

        configure = getattr(self.dpg, "configure_item", None)
        set_value = getattr(self.dpg, "set_value", None)
        exists = getattr(self.dpg, "does_item_exist", None)
        if configure is not None:
            try:
                configure("preview_dock", height=dock_h, show=bool(dock_h))
            except Exception:  # pragma: no cover - depends on DPG build
                try:
                    configure("preview_dock", height=dock_h)
                except Exception:
                    pass
        if set_value is not None:
            for name in studio_state.VIEW_NAMES:
                shown = name in names
                for tag in (
                    f"chk_{name}",
                    f"menu_view_{name}",
                    f"pick_view_{name}",
                ):
                    if exists is not None and not exists(tag):
                        continue
                    try:
                        set_value(tag, bool(shown))
                    except Exception:  # pragma: no cover - depends on DPG build
                        pass
            if exists is None or exists("preview_dock_summary"):
                try:
                    set_value(
                        "preview_dock_summary",
                        f"{len(names)}/4 路" if names else "未开启",
                    )
                except Exception:  # pragma: no cover
                    pass
        if configure is not None:
            panel_h = max(60, image_h + panel_chrome_used)
            move = getattr(self.dpg, "move_item", None)
            exists = getattr(self.dpg, "does_item_exist", None)
            row2 = exists is None or exists("preview_row_2")
            for index, name in enumerate(studio_state.VIEW_NAMES):
                shown = name in names
                if tabs_shown.get(name) != shown:
                    tabs_shown[name] = shown
                    try:
                        configure(f"view_panel_{name}", show=bool(shown))
                    except Exception:  # pragma: no cover - depends on DPG build
                        pass
                if not shown:
                    continue
                # Master/slave widths: the first open feed owns 56% of the row,
                # the rest share the remaining 44% evenly.
                if layout == "master" and len(names) > 1:
                    share = 0.56 if index == 0 else 0.44 / (len(names) - 1)
                    w = max(120, int(available_w * share) - studio_layout.GAP)
                    img_w = max(80, w - 2 * studio_layout.WINDOW_PAD_X)
                else:
                    w, img_w = max(120, panel_w), image_w
                # 2x2 grid: feeds 0/1 stay in row 1, feeds 2/3 move to row 2.
                if row2 and move is not None and layout == "grid":
                    try:
                        parent = "preview_row_2" if index >= 2 else "preview_row"
                        move(f"view_panel_{name}", parent=parent)
                    except Exception:  # pragma: no cover - depends on DPG build
                        pass
                try:
                    configure(
                        f"view_panel_{name}",
                        width=int(w),
                        height=panel_h,
                    )
                    configure(f"img_{name}", width=int(img_w), height=image_h)
                    self._place_dock_hud(name, hud_side)
                    if hud_side:
                        pad = max(
                            0,
                            (w - 2 * studio_layout.WINDOW_PAD_X
                             - img_w - studio_layout.GAP - hud_w) // 2,
                        )
                        wrap = max(120, hud_w)
                    else:
                        pad = max(0, (w - img_w) // 2)
                        wrap = max(
                            120,
                            w - pad - 2 * studio_layout.WINDOW_PAD_X - 8,
                        )
                    self._dock_image_pad = pad
                    configure(f"hud_{name}", wrap=wrap)
                    configure(f"imgpad_{name}", width=pad)
                    self._sync_preview_lamp(name)
                except Exception:  # pragma: no cover - depends on DPG build
                    pass
            if row2:
                try:
                    configure("preview_row_2", show=(layout == "grid"))
                except Exception:  # pragma: no cover
                    pass

        # Fallback rect for every open feed: dock top + header band + that
        # feed's own toolbar row.  Only used when DPG cannot report the live
        # widget rect.
        geo = getattr(self, "_geo", None)
        body_h = int(geo.body_h) if geo is not None else 0
        dock_top = band + studio_layout.WINDOW_PAD + body_h + 10
        origins: Dict[str, Tuple[float, float]] = {}
        if dock_h and names:
            toolbar_h = 34
            for index, name in enumerate(names):
                panel_left = (
                    studio_layout.WINDOW_PAD
                    + index * (panel_w + studio_layout.GAP)
                )
                pad = getattr(self, "_dock_image_pad", None)
                if pad is None:
                    pad = max(0.0, (panel_w - image_w) / 2.0)
                centre = panel_left + float(pad)
                origins[name] = (
                    float(centre),
                    float(dock_top + header_h + toolbar_h),
                )
        self._preview_origins = origins
