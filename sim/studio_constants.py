"""Private constants and helpers shared by the Studio workspace and its mixins.

Moved out of ``sim.studio_gui`` when the workspace class was split into
mixins (2026-12-20 audit, D5); ``studio_gui`` re-imports every name, so
``studio_gui.<name>`` keeps resolving for callers and tests.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import numpy as np

from sim import interactive, studio_layout, studio_state

#: Offscreen 3D render size. Kept at the same 1.6 aspect as the image widget.
#: 1440x900 rather than 960x600: the canvas now grows with the window (a wide
#: screen gives it >2000 client px), and up-scaling a 960-wide render that far
#: reads as a blurry viewport. The texture upload cost stays manageable
#: (5.2 M floats per repaint) because the scene only repaints on user actions.
_SCENE_W, _SCENE_H = 1440, 900

#: Native sensor-preview raster.
_PREVIEW_W, _PREVIEW_H = 640, 400


def _resize_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """PIL resize for numpy frames; LANCZOS keeps fine marker numbers legible."""
    from PIL import Image

    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", 3)
    return np.asarray(
        Image.fromarray(image).resize((int(width), int(height)), resample)
    ).astype(np.uint8)

#: Detached-preview window spacing.  Kept beside the feed size because every
#: popout cell derives from the same 16:10 aspect as the dock thumbnails.
_PREVIEW_POPOUT_GAP = 8

_PREVIEW_POPOUT_CAPTION_H = 38

_PREVIEW_POPOUT_HEADER_H = 26

#: Prefix for the red collision-highlight shell objects added on top of the
#: arm.  Kept distinct from ``urdf:*`` so adding/removing a highlight never
#: looks like the arm geometry itself changing.
_COLLISION_HL_PREFIX = "__collision_hl__:"

#: Left-hand label column and control width used by every parameter row. The
#: two numbers are fixed so labels line up down the panel; they are sized for
#: the 26 px CJK font (7 glyphs) and must not be derived from the panel width,
#: or the rows would re-flow whenever the window is resized.
_LABEL_W = 176

#: Preview render modes. Shown in Chinese beside the fidelity/sensor combos; the
#: state still stores the wire value so the payload and tests stay unchanged.
_VIEW_MODE_LABELS: Dict[str, str] = {
    "rgb": "彩色",
    "gray": "灰度",
    "depth": "深度",
    "pointcloud": "点云",
}

def _display_label(table: Dict[str, str], value: Any) -> str:
    """Chinese label for a wire value (falls back to the value itself)."""
    text = str(value)
    return table.get(text, text)

_PREVIEW_WINDOW_SIZE = studio_layout.PREVIEW_WINDOW

#: Human labels for the four sensor previews, shared by the menu, the view tab
#: and the window titles so they can never drift apart.
_PREVIEW_TITLES: Dict[str, str] = {
    "tracker_left": "Tracker · 左目",
    "tracker_right": "Tracker · 右目",
    "scanner_camera": "Scanner · 相机",
    "scanner_pointcloud": "Scanner · 视场点云",
}

#: Compact captions for a panel's own toolbar.  Four feeds side by side leave
#: ~330 px per column: the full "Scanner · 视场点云" label plus the mode combo
#: and three verbs overflowed that and pushed the close button off the panel.
#: The dock header checkboxes keep the full names, and the caption carries the
#: full name as a tooltip, so nothing is lost.
_PREVIEW_SHORT_TITLES: Dict[str, str] = {
    "tracker_left": "左目",
    "tracker_right": "右目",
    "scanner_camera": "相机",
    "scanner_pointcloud": "视场点云",
}

#: Minimum body height the preview dock must leave for the 3D canvas. Below
#: this the canvas is no longer an interactive view, so the dock yields.
_MIN_SCENE_BODY_H = 240

#: A dock shorter than this cannot show a readable thumbnail; hide the strip
#: instead of painting a squashed sliver (the view tab can reopen a feed).
_MIN_PREVIEW_DOCK_H = 220

#: Tallest the feed dock may grow on its own (industrial 220-300 px drawer):
#: compact header band, unified panel title row, mono HUD strip and picture.
#: 260 clipped the two-line HUD of a live tracker feed by ~18 px -- the
#: measured panel chrome (see :meth:`_measure_dock_panel_chrome`) needs the
#: extra headroom, and the canvas still wins via ``max_dock_h``.
_MAX_PREVIEW_DOCK_H = 300

#: The dock HUD moves beside the picture when at least this much width is left
#: next to it (about 12 CJK glyphs of the caption font), and is wrapped at no
#: more than the max: a wider line is harder to read than a second line.
_DOCK_HUD_SIDE_MIN_W = 260

_DOCK_HUD_SIDE_MAX_W = 560

#: Height of the scene-tree panel's pinned header (title row, filter row,
#: import / reveal buttons, workpiece readout, separator), measured on the live
#: theme.  The scrolling tree body gets whatever the panel height leaves above
#: this; a negative fill height let the body grow past the panel and hid the
#: lower groups with no scrollbar at all.
_TREE_BODY_HEADER_H = 236

#: Fixed status strip under the tree body ("选中：…" + format hint).  It sits
#: *below* the scrolling body inside the same panel, so the body must leave
#: room for it: subtracting only the header put the strip 24 px past the
#: panel's bottom edge (measured 1444 + 44 > 1464 at 3587x1974).
_TREE_FOOTER_H = 44

#: Draggable separators. They live in the item-spacing gaps, so the pure layout
#: function subtracts ``width + GAP`` for each visible separator.
_SPLITTER_W = studio_layout.SPLITTER_W

_SPLITTER_H = studio_layout.SPLITTER_H

#: Tagged widgets that must stretch with the control column.  The build sites
#: no longer hard-code their widths: ``_sync_panel_widths`` re-fits each one
#: from the live panel width on every re-flow, so widening the panel widens
#: the controls instead of leaving them hugging the left edge.
#:   field   = the form control column (label stays beside the widget)
#:   full    = the whole usable row (action buttons)
#:   half/third/quarter = equal split of one horizontal button row
_PANEL_STRETCH_TAGS: Dict[str, str] = {
    # 仿真 tab: transport row + timeline + speed/view
    "btn_sim_play": "third",
    "btn_sim_next": "third",
    "btn_sim_step": "third",
    "btn_sim_prev": "third",
    "btn_sim_step_back": "third",
    "btn_sim_stop": "third",
    "sim_timeline": "field",
    "combo_sim_speed": "half",
    "combo_sim_view": "half",
    # 规划 tab: plan transport row + trajectory position/speed controls
    "btn_plan_play": "third",
    "btn_plan_prev": "third",
    "btn_plan_next": "third",
    "btn_plan_first": "half",
    "btn_plan_last": "half",
    "combo_plan_station": "field",
    "slider_plan_speed": "field",
    # 视图 tab: feed-group row + full-row helpers
    "btn_views_tracker": "quarter",
    "btn_views_scanner": "quarter",
    "btn_views_all": "quarter",
    "btn_views_none": "quarter",
    "btn_arrange_previews": "full",
    # 取图 tab: result / error action rows
    "btn_capture_show": "quarter",
    "btn_capture_save": "quarter",
    "btn_capture_retry": "quarter",
    "btn_capture_reselect": "quarter",
    "btn_capture_log": "quarter",
    # 运动学 tab: solve action
    "btn_ik_solve": "full",
    "btn_capture_locate": "half",
    "btn_capture": "full",
    "joint_dock_stub": "full",
    # Capture result / failure cards span the column.
    "cap_result_card": "card",
    "cap_error_card": "card",
    # Always-visible pendant header: the three actions share what the title
    # and the axis count leave over, so 「收起」 can never be pushed off the edge.
    "btn_joint_home": "jbtn",
    "btn_joint_random": "jbtn",
    "btn_joint_dock_toggle": "jbtn",
}

#: Floating Tracker overlay bar over an enlarged stereo pair.  Wide enough for
#: a caption plus two switches at the 26 px font, tall enough to be a target.
_FREEZE_BAR_W = 520

_FREEZE_BAR_H = 56

_MATCHED_TABLE_H = 196

_MATCHED_TABLE_MARGIN = 12

#: Scene-tree root id -> subsystem name the inspector reports as the node's
#: *type*.  One walk of ``SCENE_TREE`` resolves a node to the root block it
#: belongs to, so the panel answers "机械臂 / 检测场景 / 外部轴 / …" without a
#: second lookup table to keep in sync.
_SCENE_SUBSYSTEMS: Dict[str, str] = {
    "root_arm": "机械臂",
    "root_scene": "检测场景",
    "root_external": "外部轴",
    "root_sensors": "传感器",
    "root_path": "轨迹",
    "root_ref": "参考系",
}

def _scene_subsystem(node: str) -> str:
    """Subsystem name for a scene-tree node, or ``"—"`` when unselected."""
    current = "—"
    if not node:
        return current
    for item_id, _label, _layer in studio_state.SCENE_TREE:
        if item_id in _SCENE_SUBSYSTEMS:
            current = _SCENE_SUBSYSTEMS[item_id]
        elif item_id == str(node):
            return current
    return "—"

#: First-frame height of the empty-state card.  A child window with ``height=0``
#: *fills* its parent in DearPyGui (it does not auto-fit), so the card carries a
#: real number and :meth:`_StudioWorkspace._sync_empty_state` replaces it with
#: the measured content height.
_EMPTY_CARD_H = 168

#: Feeds opened when the caller asks for none. The Tracker stereo pair is the
#: pose reference every other judgement depends on, and it is the pair an
#: operator checks first; the Scanner feeds are one click away in the view tab.
_DEFAULT_PREVIEW_GROUP: Tuple[str, ...] = ("tracker_left", "tracker_right")

#: StudioState keys that ``on_replan`` turns into planner inputs
#: (``cli._studio_replan``).  View, selection and teaching state are not here:
#: changing them during a plan does not make its result stale.
_PLAN_INPUT_KEYS = (
    "fidelity",
    "sensor",
    "target_coverage",
    "safety_margin_mm",
    "tracker_n_min",
    "tracker_min_matched",
    "occlusion",
    # The imported part and its placement are planned (cli._route_studio_part).
    "part_plan",
    # External axes / fixtures change part placement and obstacle geometry.
    "external_plan_signature",
)

def _plan_inputs(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    """The planning-relevant subset of a ``StudioState.to_dict()`` snapshot."""
    return {key: snapshot.get(key) for key in _PLAN_INPUT_KEYS}

def _layer_group(name: str) -> str:
    """Maps a concrete geometry layer onto its visibility group.

    Delegates to :func:`sim.interactive.layer_group` -- the canonical mapping
    already used by the Open3D viewer -- so the two front ends can never
    disagree about which switch hides which geometry. Only the abbreviations
    that exist solely in the ribbon (``urdf:*`` links, collision paths) are
    handled here.
    """
    if name.startswith(_COLLISION_HL_PREFIX):
        name = name[len(_COLLISION_HL_PREFIX) :]
    if name.startswith("urdf:") or name.startswith("arm_"):
        return "arm"
    if name.startswith("path") or name.startswith("collision"):
        return "path"
    return interactive.layer_group(name)

def _tree_primary_label(label: str) -> str:
    """Short headline shown on a tree row; the full bilingual label is tooltip.

    ``"基座 / base_link"`` -> ``"基座"``; ``"机械臂 (Robot Arm)"`` ->
    ``"机械臂"``.  A parenthetical note that carries no English gloss (the
    ``"(6 轴)"`` in ``"关节连杆 (6 轴)"``) is kept: it is information, not a
    translation.  Four columns of scene objects at 300 px cannot show both
    languages on every row, so the inspector and the tooltip keep the full
    name and the row stays readable.
    """
    text = str(label).strip()
    if " / " in text:
        head = text.split(" / ", 1)[0].strip()
        if head:
            return head
    if text.endswith((")", "）")):
        cut = max(text.rfind("("), text.rfind("（"))
        if cut > 0:
            head = text[:cut].strip()
            inner = text[cut + 1 : -1].strip()
            has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in inner)
            has_latin = any(
                ("A" <= ch <= "Z") or ("a" <= ch <= "z") for ch in inner
            )
            if head and inner and has_latin and not has_cjk:
                return head
    return text
