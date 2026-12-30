# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Design tokens and pure helpers for the studio shell (no GUI imports).

The workspace grew its colours, spacing and navigation affordances inline,
which is why the same semantic state could be teal here and orange there.
Everything visual that can be expressed as data lives here instead:

* :data:`PALETTE` -- one background ramp, one text ramp, one semantic set.
  A widget never invents a colour; it asks for a role.
* :data:`STATUS_TONES` -- severity -> (colour, glyph).  Colour is never the
  only carrier: the glyph changes with it.
* :data:`RIBBON_PAGES` -- the Ribbon (Qt shell) command spec: tabs ->
  captioned groups -> buttons / checks / read-only readiness labels.  The
  interaction tools, workflow steps, view presets and preview checks that
  used to live on the DearPyGui main window are all described here, so the
  shell and the tests read one description.
* :func:`rail_active_commands` -- which interaction tool is armed (pure data).
* :func:`cube_zones` / :func:`cube_hit` -- the viewport navigation cube.  Pure
  geometry, so a click zone can be unit-tested without a GPU or a window.

Nothing here imports DearPyGui or Open3D: the module is importable (and
testable) on a headless box.
"""

from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

__all__ = [
    "PALETTE",
    "STATUS_TONES",
    "TAB_TONES",
    "TAB_ROWS",
    "TAB_KEYS",
    "SECTION_TABS",
    "tone_blend",
    "tone_text",
    "FONT_UI",
    "FONT_MONO",
    "WORKFLOW_STEPS",
    "STEP_TABS",
    "workflow_tabs_for_step",
    "workflow_lamp_states",
    "workflow_step_for_tab",
    "telemetry_text",
    "RibbonItem",
    "RibbonGroup",
    "RibbonPage",
    "RIBBON_PAGES",
    "RIBBON_KEYS",
    "ribbon_page",
    "ribbon_commands",
    "RIBBON_DIVIDER_H",
    "RIBBON_TAB_ROW_H",
    "RIBBON_BODY_H",
    "RIBBON_HEIGHT",
    "LAYER_GROUPS",
    "TREE_ICONS",
    "TREE_TYPE_CHIPS",
    "tree_groups_for_chip",
    "TREE_GUIDE",
    "TREE_CHEVRON_OPEN",
    "TREE_CHEVRON_CLOSED",
    "TREE_BRANCH",
    "TREE_BRANCH_LAST",
    "TREE_INDENT",
    "TREE_GLYPHS",
    "TREE_TONES",
    "TREE_CHEVRON_W",
    "TREE_ELBOW_W",
    "TREE_ICON_W",
    "TREE_BAND_PAD",
    "TREE_BAND_H",
    "TREE_EYE_W",
    "TREE_ROW_GAP",
    "TREE_COL_GAP",
    "tree_band_tint",
    "tree_name_width",
    "BANNER_ECHO_MAX",
    "CUBE_SIZE",
    "CUBE_MARGIN",
    "CUBE_FACES",
    "Rect",
    "cube_zones",
    "cube_hit",
    "STATUS_BAR_H",
    "ACTION_BAR_H",
    "JOINT_DOCK_HEADER_H",
    "JOINT_DOCK_ROW_H",
    "JOINT_DOCK_PAD_H",
    "JOINT_DOCK_MAX_SHARE",
    "joint_dock_height",
    "panel_split",
    "MIN_TASK_SCROLL_H",
    "DOCK_TAB_CHROME_H",
    "DOCK_HUD_MIN_H",
    "DOCK_HEADER_H",
    "DOCK_PANEL_CHROME_H",
    "SCORE_TONES",
    "SCORE_BAR_THEMES",
    "SCORE_TEXT_THEMES",
    "SCORE_GLYPHS",
    "SCORE_ROW_LABELS",
    "SCORE_HUD_W",
    "SCORE_HUD_BAR_W",
    "SCORE_HUD_PAD",
    "SCORE_HUD_COLLAPSED_H",
    "SCORE_HUD_BODY_H",
    "SCORE_HUD_EXPANDED_H",
    "SCORE_HUD_ROW_H",
    "SCORE_HUD_EV_H",
    "SCORE_HUD_ALERT_ROWS",
    "SCORE_STRIP_SLOTS",
    "score_row_caption",
    "score_tone",
    "rail_active_commands",
    "preview_popout_grid",
    "preview_popout_rows",
    "region_of",
    "clamp_region",
]

# ---------------------------------------------------------------------------
# Colour: two background ramps, three text tiers, five semantic roles
# ---------------------------------------------------------------------------
#: Background ramp.  The app shell is the darkest surface, panels sit one step
#: above it, and inputs are darker than the panel they live on -- that inverted
#: third step is what makes a field read as "type here" without a heavy border.
PALETTE: Dict[str, Tuple[int, int, int]] = {
    "bg_app": (11, 14, 17),          # #0B0E11  window / viewport surround
    "bg_panel": (21, 25, 30),        # #15191E  side panels, dock
    "bg_panel_alt": (30, 36, 43),    # #1E242B  banners, headers, controls
    "bg_input": (17, 21, 26),        # #11151A  combo / input / slider track
    "bg_hover": (38, 46, 56),        # #262E38  hovered control surface
    "bg_active": (48, 58, 70),       # #303A46  pressed control surface
    "border": (56, 65, 76),          # #38414C  1 px hairline, legible on dark panels
    "border_strong": (84, 98, 114),  # #546272  focus / selected frame
    "text": (230, 236, 243),         # #E6ECF3  titles, values
    "text_dim": (154, 165, 178),     # #9AA5B2  secondary labels
    "text_muted": (98, 109, 123),    # #626D7B  hints, disabled
    "accent": (47, 129, 247),        # #2F81F7  primary action / selection
    "accent_hover": (84, 152, 250),
    "accent_active": (32, 108, 222),
    "accent_soft": (30, 64, 110),    # filled row behind a selected tab
    "ok": (46, 204, 113),            # #2ECC71  normal / synced
    "warn": (245, 166, 35),          # #F5A623  warning / score C
    "error": (231, 76, 60),          # #E74C3C  error / collision
    "info": (91, 164, 232),
    "select": (255, 196, 84),        # #FFC454  selection brackets
    "scene_bg": (11, 14, 17),        # rendered viewport background
    # LineSet vertex colours are linear and Filament tone-maps them down hard:
    # keep the ground plane a few steps above the background without competing
    # with the robot; axis lines stay one step brighter.
    "grid": (42, 52, 64),
    "grid_axis": (78, 92, 110),
}

#: Severity -> (colour, glyph).  Red is reserved for a hard failure; a stale
#: plan is a warning the operator must act on, not an error.
STATUS_TONES: Dict[str, Tuple[Tuple[int, int, int], str]] = {
    "ok": (PALETTE["ok"], "√"),
    "info": (PALETTE["info"], "•"),
    "warn": (PALETTE["warn"], "▲"),
    "error": (PALETTE["error"], "×"),
    "idle": (PALETTE["text_muted"], "○"),
}

# ---------------------------------------------------------------------------
# Per-page identity colour
# ---------------------------------------------------------------------------
#: One hue per right-panel page.  The page selector, the section headers, the
#: card borders and the step bands of a page all derive from its hue, so an
#: operator knows which module they are in from the colour alone.  Hues are
#: kept apart on the wheel (blue / green / violet / amber / cyan / orange /
#: rose) and saturated just enough to stay below the primary-action accent in
#: weight: they tint surfaces and text, they never fill a large block.
TAB_TONES: Dict[str, Tuple[int, int, int]] = {
    "规划": (82, 148, 255),
    "仿真": (64, 200, 120),
    "视图": (172, 132, 246),
    "取图": (246, 176, 52),
    "URDF": (40, 196, 214),
    "运动学": (255, 140, 82),
    "诊断": (238, 104, 146),
}
#: Page selector rows (label order = tab order).  Two rows keep every label at
#: full body size: seven tabs in one row do not fit a 440 px column.
TAB_ROWS: Tuple[Tuple[str, ...], ...] = (
    ("规划", "仿真", "视图", "取图"),
    ("URDF", "运动学", "诊断"),
)
#: ASCII theme keys (theme tags must not depend on a CJK label).
TAB_KEYS: Dict[str, str] = {
    "规划": "plan",
    "仿真": "sim",
    "视图": "view",
    "取图": "capture",
    "URDF": "urdf",
    "运动学": "kin",
    "诊断": "diag",
}
#: Section tag -> page label, for sections built outside a page context.
SECTION_TABS: Dict[str, str] = {
    "sect_objects": "规划",
    "sect_params": "规划",
    "sect_features": "规划",
    "sect_plan": "规划",
    "sect_sim_playback": "仿真",
    "sect_sim_score": "仿真",
    "sect_view_diag": "视图",
    "sect_tracker": "视图",
    "sect_feeds": "视图",
    "sect_diag_plan": "诊断",
    "sect_diag_scan": "诊断",
    "sect_diag_ui": "诊断",
    "sect_urdf_model": "URDF",
    "sect_urdf_state": "URDF",
    "sect_kin_tcp": "运动学",
    "sect_kin_teach": "运动学",
    "sect_kin_gizmo": "运动学",
    "sect_kin_traj": "运动学",
    "sect_kin_turntable": "运动学",
    "sect_kin_ik": "运动学",
}


def tone_blend(
    over: Tuple[int, int, int],
    under: Tuple[int, int, int],
    amount: float,
) -> Tuple[int, int, int]:
    """``over`` mixed onto ``under`` by ``amount`` (0 = under, 1 = over)."""
    a = max(0.0, min(1.0, float(amount)))
    return (
        int(round(under[0] + (over[0] - under[0]) * a)),
        int(round(under[1] + (over[1] - under[1]) * a)),
        int(round(under[2] + (over[2] - under[2]) * a)),
    )


def tone_text(tone: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """A hue lifted toward white so it stays readable on a dark surface."""
    return tone_blend((255, 255, 255), tone, 0.28)


#: Font family hints, tried in order.  ``_resolve_cjk_font`` owns the search;
#: these names only document the intent and are used for the monospace face.
FONT_UI = ("Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", "Segoe UI")
FONT_MONO = ("Consolas", "Cascadia Mono", "DejaVu Sans Mono", "Courier New")

#: Type scale in pixels at the default 26 px UI font (the app runs at 150 %
#: desktop scaling, so 26 client px ~= 17 pt).  Ratios, not absolutes: the
#: builder multiplies by ``INSPECT_STUDIO_FONT_SIZE / 26``.
FONT_TIERS: Dict[str, float] = {
    "display": 1.6,    # the pose score -- one headline per screen
    "body": 1.0,       # labels, values
    "caption": 0.85,   # hints, evidence lines
    "mono": 0.95,      # numeric readouts
}

#: View-tab layer checkboxes, grouped the way an industrial metrology shell
#: groups its model tree: *what is measured*, *what moves*, and *what only
#: annotates the scene*.  The union must cover every ``state.layers`` key
#: exactly once (pinned by tests/test_uiux_iterations.py) so a batch
#: show/hide can never miss a layer the flat list used to carry.  Order inside
#: a group follows the original flat order, so the ``layer_chk_<name>`` tags
#: and their default values are unchanged.
LAYER_GROUPS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("测量对象", ("workpiece", "scan_coverage", "heatmap")),
    ("机器人系统", ("arm", "tracker", "scanner", "turntable")),
    ("标注与辅助", ("markers", "obstacles", "path", "stations", "grid")),
)

#: Workflow steps on the Ribbon「工作流」page, in the style of an industrial
#: HMI process rail (the reference shell runs ``01 加电启动 → 10 任务交付``):
#: numbered steps, the operator always sees where he is in the process, and
#: one click jumps to the tab that owns the step.  ``tab`` is a key of the
#: workspace's ``_TAB_TAGS``; several steps may share a tab (a tab holds
#: several stages), in which case the *first* matching step is the one
#: highlighted (see :func:`workflow_step_for_tab`).
WORKFLOW_STEPS: Tuple[Tuple[str, str, str, str], ...] = (
    ("setup", "01", "系统装配", "URDF"),
    ("part", "02", "工件导入", "规划"),
    ("simulate", "03", "规划与仿真", "仿真"),
    ("capture", "04", "取图验证", "取图"),
    ("review", "05", "诊断评审", "诊断"),
)

#: Readiness lamps in the Ribbon「工作流」page: (key, label).
#: The tone is computed by :func:`workflow_lamp_states` from live state +
#: payload, never stored here -- a lamp that has to be maintained by hand
#: lies within one session.
WORKFLOW_LAMPS: Tuple[Tuple[str, str], ...] = (
    ("arm", "机械臂"),
    ("part", "工件"),
    ("plan", "规划"),
    ("gate", "轨迹"),
)

#: Right-panel context tabs shown for each workflow step (Wizard mode).
#: Keeping only the tabs that belong to the current step collapses the old
#: four-row navigation (Ribbon page + step band + page tabs + sub-tabs) into
#: one task-driven view.  Expert mode (「全部页签」) still exposes all seven.
STEP_TABS: Dict[str, Tuple[str, ...]] = {
    "setup": ("URDF", "运动学", "视图"),
    "part": ("规划", "视图"),
    "simulate": ("规划", "仿真", "视图"),
    "capture": ("取图", "视图"),
    "review": ("诊断", "仿真", "视图"),
}


def workflow_tabs_for_step(step_id: str) -> Tuple[str, ...]:
    """Context tabs for a workflow step, or all tabs for an unknown step."""
    return STEP_TABS.get(str(step_id), tuple(label for row in TAB_ROWS for label in row))


# ---------------------------------------------------------------------------
# Ribbon menu (top chrome): tabs -> command groups -> controls, as pure data
# ---------------------------------------------------------------------------
#: One Ribbon control.  ``kind`` is ``"button"``, ``"check"`` (checkable
#: toggle: emits ``checkToggled(command, checked)``), ``"slider"`` (discrete
#: horizontal track: emits ``sliderChanged(command, value)`` with the numeric
#: value in ``[minimum, maximum]``), or ``"status"`` (a read-only readiness
#: label with a semantic tone).  ``command`` is a token drained by
#: ``_StudioWorkspace._run_ribbon_command`` / ``_apply_ribbon_check`` /
#: ``_apply_ribbon_slider`` in pump(), never executed inside a UI callback.
#: ``tag`` is the stable widget id the workspace's sync/state helpers address;
#: existing toolbar tags (``btn_tb_import``, ``btn_tb_view_iso``, ``btn_tb_play``
#: …) are kept so the state mirrors and regression tests do not fork into a
#: second vocabulary.
class RibbonItem(NamedTuple):
    kind: str
    tag: str
    label: str
    command: str
    tip: str = ""
    width: int = 0
    theme: str = ""
    #: Symbolic icon name resolved by ``sim.studio_ribbon_qt`` (Segoe Fluent
    #: Icons / MDL2 Assets glyph, or a drawn view-cube pictogram).  Empty
    #: means no icon.
    icon: str = ""
    #: ``"large"`` (icon above caption, the Office big verb) or ``"small"``
    #: (icon + label in a column of up to three; secondary verbs).
    size: str = "large"
    #: Slider-range fields, meaningful only for ``kind == "slider"``.  The
    #: shell lays out an integer track with ``(maximum - minimum) / step + 1``
    #: detents so every drag lands on a real speed gear instead of an
    #: arbitrary float.
    minimum: float = 0.0
    maximum: float = 1.0
    step: float = 0.0


class RibbonGroup(NamedTuple):
    caption: str
    items: Tuple[RibbonItem, ...]


class RibbonPage(NamedTuple):
    key: str
    label: str
    groups: Tuple[RibbonGroup, ...]


#: Ribbon tabs.  Six task-oriented tabs: file and result verbs, the process
#: workflow (steps + readiness lamps migrated from the main window's workflow
#: band), robot/axis assembly, viewing/overlays/tools, planning/playback, and
#: teach/panel/system tools.  Everyday page is ``file``.
RIBBON_PAGES: Tuple[RibbonPage, ...] = (
    RibbonPage(
        "file",
        "文件",
        (
            RibbonGroup(
                "文件与结果",
                (
                    RibbonItem(
                        "button",
                        "btn_tb_import",
                        "导入工件",
                        "import_part",
                        "导入 STL / OBJ / PLY / STEP / IGES 工件（F7）",
                        icon="import_part",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_import_plan",
                        "导入规划",
                        "import_plan",
                        "导入已有规划结果文件",
                        icon="import_plan",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_export",
                        "导出结果",
                        "export",
                        "导出当前规划与覆盖率结果",
                        icon="export",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_error_report",
                        "错误报告",
                        "error_report",
                        "导出错误报告与诊断信息",
                        icon="report",
                    ),
                ),
            ),
        ),
    ),
    RibbonPage(
        "workflow",
        "工作流",
        (
            RibbonGroup(
                "流程步骤",
                (
                    RibbonItem(
                        "check",
                        "btn_ribbon_wf_setup",
                        "01 系统装配",
                        "wf:setup",
                        "步骤 01 系统装配：URDF / 机械臂模型",
                        icon="robot",
                    ),
                    RibbonItem(
                        "check",
                        "btn_ribbon_wf_part",
                        "02 工件导入",
                        "wf:part",
                        "步骤 02 工件导入：工件网格与规划参数",
                        icon="import_part",
                    ),
                    RibbonItem(
                        "check",
                        "btn_ribbon_wf_simulate",
                        "03 规划与仿真",
                        "wf:simulate",
                        "步骤 03 规划与仿真：路径规划与播放",
                        icon="replan",
                    ),
                    RibbonItem(
                        "check",
                        "btn_ribbon_wf_capture",
                        "04 取图验证",
                        "wf:capture",
                        "步骤 04 取图验证：取图工作台",
                        icon="camera",
                    ),
                    RibbonItem(
                        "check",
                        "btn_ribbon_wf_review",
                        "05 诊断评审",
                        "wf:review",
                        "步骤 05 诊断评审：覆盖率与门禁",
                        icon="report",
                    ),
                ),
            ),
            RibbonGroup(
                "就绪状态",
                (
                    RibbonItem(
                        "status",
                        "ribbon_lamp_arm",
                        "机械臂",
                        "noop",
                        "机械臂就绪：URDF 已载入（有连杆）",
                    ),
                    RibbonItem(
                        "status",
                        "ribbon_lamp_part",
                        "工件",
                        "noop",
                        "工件就绪：已导入工件网格（三角形数 > 0）",
                    ),
                    RibbonItem(
                        "status",
                        "ribbon_lamp_plan",
                        "规划",
                        "noop",
                        "规划就绪：最近一次规划已给出覆盖率",
                    ),
                    RibbonItem(
                        "status",
                        "ribbon_lamp_gate",
                        "轨迹",
                        "noop",
                        "轨迹门禁：仿真轨迹有效性（红=无效）",
                    ),
                ),
            ),
        ),
    ),
    RibbonPage(
        "assembly",
        "装配",
        (
            RibbonGroup(
                "机器人模型",
                (
                    RibbonItem(
                        "button",
                        "btn_ribbon_import_urdf",
                        "导入 URDF",
                        "import_urdf",
                        "导入机械臂 URDF 并替换当前运动学链",
                        icon="robot",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_demo_urdf",
                        "演示臂",
                        "load_demo_urdf",
                        "载入内置演示 URDF",
                        icon="demo",
                    ),
                ),
            ),
            RibbonGroup(
                "外部轴与夹具",
                (
                    RibbonItem(
                        "button",
                        "btn_ribbon_import_turntable",
                        "导入转台",
                        "import_turntable",
                        "导入转台模型并显示状态转轴",
                        icon="rotate",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_import_linear",
                        "导入平移轴",
                        "import_linear_axis",
                        "导入平移轴 / 导轨模型（可挂载负载）",
                        icon="move",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_import_fixture",
                        "导入夹具",
                        "import_fixture",
                        "导入夹具模型并参与碰撞与遮挡判定",
                        icon="fixture",
                    ),
                    RibbonItem(
                        "check",
                        "chk_ribbon_external_axes",
                        "状态转轴",
                        "external_show_axes",
                        "显示 / 隐藏外部轴的状态转轴",
                        icon="eye",
                    ),
                ),
            ),
        ),
    ),
    RibbonPage(
        "view",
        "视图",
        (
            RibbonGroup(
                "视角",
                (
                    RibbonItem(
                        "button",
                        "btn_tb_view_iso",
                        "等轴",
                        "preset:iso",
                        "等轴视角（F8 复位为等轴）",
                        icon="view_iso",
                    ),
                    RibbonItem(
                        "button",
                        "btn_tb_view_top",
                        "顶视",
                        "preset:top",
                        "顶视视角（标准 ViewCube 方向）",
                        icon="view_top",
                    ),
                    RibbonItem(
                        "button",
                        "btn_tb_view_front",
                        "正视",
                        "preset:front",
                        "正视视角（标准 ViewCube 方向）",
                        icon="view_front",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_reset_view",
                        "复位",
                        "reset_view",
                        "复位相机到等轴视角（F8）",
                        icon="reset",
                    ),
                ),
            ),
            RibbonGroup(
                "交互工具",
                (
                    RibbonItem(
                        "check",
                        "chk_ribbon_tool_select",
                        "选择",
                        "select_mode",
                        "选择模式：点模型选中（收起 Gizmo 手柄）",
                        icon="select",
                    ),
                    RibbonItem(
                        "check",
                        "chk_ribbon_tool_move",
                        "平移手柄",
                        "gizmo_translate",
                        "平移手柄：拖动末端工具坐标系",
                        icon="move",
                    ),
                    RibbonItem(
                        "check",
                        "chk_ribbon_tool_rotate",
                        "旋转手柄",
                        "gizmo_rotate",
                        "旋转手柄：绕轴旋转当前目标",
                        icon="rotate",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_focus",
                        "聚焦",
                        "focus_selection",
                        "聚焦选中对象（F3 / 双击模型）",
                        icon="focus",
                    ),
                ),
            ),
            RibbonGroup(
                "传感器预览",
                (
                    RibbonItem(
                        "check",
                        "chk_ribbon_view_tracker_left",
                        "左目",
                        "view:tracker_left",
                        "在底部停靠条显示 Tracker 左目预览",
                        icon="eye",
                        size="small",
                    ),
                    RibbonItem(
                        "check",
                        "chk_ribbon_view_tracker_right",
                        "右目",
                        "view:tracker_right",
                        "在底部停靠条显示 Tracker 右目预览",
                        icon="eye",
                        size="small",
                    ),
                    RibbonItem(
                        "check",
                        "chk_ribbon_view_scanner_camera",
                        "相机",
                        "view:scanner_camera",
                        "显示 Scanner 相机预览（彩色 / 深度）",
                        icon="camera",
                        size="small",
                    ),
                    RibbonItem(
                        "check",
                        "chk_ribbon_view_scanner_pointcloud",
                        "视场点云",
                        "view:scanner_pointcloud",
                        "显示 Scanner 视场点云预览",
                        icon="points",
                        size="small",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_views_all",
                        "全开",
                        "views:all",
                        "勾选全部四路预览（并排显示）",
                        icon="layers",
                        size="small",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_views_none",
                        "收起",
                        "views:none",
                        "取消全部预览，停靠条收起并把高度还给画布",
                        icon="dock",
                        size="small",
                    ),
                ),
            ),
            RibbonGroup(
                "显示与叠加",
                (
                    RibbonItem(
                        "check",
                        "chk_marker_ids_toolbar",
                        "标志点编号",
                        "marker_ids",
                        "在 3D 视图叠加标志点编号",
                        icon="marker",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_all_layers",
                        "全部可见",
                        "all_layers",
                        "把所有图层恢复为可见",
                        icon="layers",
                    ),
                ),
            ),
        ),
    ),
    RibbonPage(
        "figure",
        "配图",
        (
            RibbonGroup(
                "画布外观",
                (
                    RibbonItem(
                        "check",
                        "chk_ribbon_scene_bg_dark",
                        "深色",
                        "scene_bg:dark",
                        "3D 画布背景：深色（默认工作界面）",
                        icon="eye",
                    ),
                    RibbonItem(
                        "check",
                        "chk_ribbon_scene_bg_light",
                        "浅灰",
                        "scene_bg:light",
                        "3D 画布背景：浅灰（截图 / 幻灯片）",
                        icon="eye",
                    ),
                    RibbonItem(
                        "check",
                        "chk_ribbon_scene_bg_white",
                        "白底",
                        "scene_bg:white",
                        "3D 画布背景：纯白（论文插图）",
                        icon="eye",
                    ),
                    RibbonItem(
                        "check",
                        "chk_ribbon_scene_grid",
                        "地面网格",
                        "scene_grid",
                        "显示 / 隐藏 3D 画布的地面参考网格",
                        icon="layers",
                    ),
                ),
            ),
            RibbonGroup(
                "导出配图",
                (
                    RibbonItem(
                        "button",
                        "btn_ribbon_figure_scene",
                        "场景配图",
                        "figure:scene",
                        "导出干净场景配图（跟随当前背景主题与网格开关）",
                        icon="camera",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_figure_feature",
                        "特征配图",
                        "figure:feature",
                        "导出特征聚类 / 候选视点 / 规划视点 / FMQ 可行性 2×2 配图（论文 Fig.12 同款）",
                        icon="points",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_figure_compare",
                        "方法对比",
                        "figure:compare",
                        "导出各规划方法覆盖率 / 视点数 / 路径长度对比柱状图",
                        icon="report",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_figure_observability",
                        "可观性图",
                        "figure:observability",
                        "导出退化感知 NBV 的观测视点、信息矩阵谱与可观性摘要配图",
                        icon="eye",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_figure_schematic",
                        "原理示意",
                        "figure:schematic",
                        "导出方法原理示意图（框架 / 聚类 / 候选视点 / 可测性，论文 Fig.4–7 同款）",
                        icon="help",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_figure_all",
                        "全部导出",
                        "figure:all",
                        "一次导出全部配图到 results/figures/<时间戳>/",
                        icon="export",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_figure_open_dir",
                        "打开导出目录",
                        "figure_dir",
                        "在文件管理器中打开上次配图导出目录（尚未导出时打开 results/figures）",
                        icon="folder",
                    ),
                    RibbonItem(
                        "check",
                        "chk_ribbon_figure_en",
                        "英文标注",
                        "figure_english",
                        "配图使用英文标注；取消勾选切换为中文标注",
                        icon="report",
                        size="small",
                    ),
                ),
            ),
        ),
    ),
    RibbonPage(
        "plan",
        "规划与仿真",
        (
            RibbonGroup(
                "规划与播放",
                (
                    RibbonItem(
                        "button",
                        "btn_tb_replan",
                        "重新规划并应用",
                        "replan",
                        "按当前参数重新规划并应用（F5）",
                        theme="studio_theme_primary",
                        icon="replan",
                    ),
                    RibbonItem(
                        "button",
                        "btn_tb_prev",
                        "上一站",
                        "prev_station",
                        "上一测量站（同步 3D 视口播放条）",
                        icon="prev",
                    ),
                    RibbonItem(
                        "button",
                        "btn_tb_play",
                        "播放",
                        "play",
                        "播放 / 暂停站点轨迹（F9）",
                        icon="play",
                    ),
                    RibbonItem(
                        "button",
                        "btn_tb_next",
                        "下一站",
                        "next_station",
                        "下一测量站（同步 3D 视口播放条）",
                        icon="next",
                    ),
                    # Playback speed gears (0.25×–4.00× in 0.25× steps),
                    # mirroring the DPG replay slider in the 3D viewport.
                    RibbonItem(
                        "slider",
                        "slider_ribbon_speed",
                        "速度",
                        "playback_speed",
                        "轨迹回放速度挡位（0.25×–4.00×，步进 0.25×）",
                        icon="speed",
                        minimum=0.25,
                        maximum=4.0,
                        step=0.25,
                    ),
                ),
            ),
            RibbonGroup(
                "工作台",
                (
                    RibbonItem(
                        "button",
                        "btn_ribbon_capture_tab",
                        "取图工作台",
                        "capture_tab",
                        "切到取图页：选来源 → 定位 → 选视图 → 捕获（F6）",
                        icon="camera",
                    ),
                ),
            ),
            RibbonGroup(
                "信息场视点",
                (
                    RibbonItem(
                        "button",
                        "btn_ribbon_infofield",
                        "InfoField3D",
                        "infofield",
                        "打开 InfoField3D：任务加权可微信息场视点规划与四阶段可视化",
                        icon="points",
                    ),
                ),
            ),
            RibbonGroup(
                "视频",
                (
                    RibbonItem(
                        "button",
                        "btn_ribbon_plan_video",
                        "规划视频",
                        "plan_video",
                        "生成规划轨迹演示视频",
                        icon="video",
                        size="small",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_play_video",
                        "播放视频",
                        "play_video",
                        "播放最近生成的规划视频",
                        icon="play",
                        size="small",
                    ),
                ),
            ),
        ),
    ),
    RibbonPage(
        "tools",
        "工具",
        (
            RibbonGroup(
                "关节示教",
                (
                    RibbonItem(
                        "button",
                        "btn_ribbon_joint_home",
                        "回零",
                        "joint_home",
                        "全部关节回到零位",
                        icon="home",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_joint_random",
                        "随机",
                        "joint_random",
                        "随机生成一组无碰撞关节姿态",
                        icon="shuffle",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_joint_dock",
                        "收起示教",
                        "joint_dock_toggle",
                        "收起 / 展开画布右下角的关节示教卡",
                        icon="dock",
                    ),
                ),
            ),
            RibbonGroup(
                "场景树",
                (
                    RibbonItem(
                        "button",
                        "btn_ribbon_tree_expand",
                        "展开全部",
                        "tree_expand_all",
                        "展开场景树的全部分组（原场景树头「展开」）",
                        icon="chevron_down",
                        size="small",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_tree_collapse",
                        "收起全部",
                        "tree_collapse_all",
                        "收起场景树的全部分组（原场景树头「收起」）",
                        icon="chevron_up",
                        size="small",
                    ),
                ),
            ),
            RibbonGroup(
                "面板",
                (
                    RibbonItem(
                        "button",
                        "btn_ribbon_side_tree",
                        "场景树",
                        "side_tree",
                        "显示 / 隐藏场景树列（窄屏布局）",
                        icon="tree",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_side_panel",
                        "控制面板",
                        "side_panel",
                        "显示 / 隐藏控制面板列（窄屏布局）",
                        icon="panel",
                    ),
                ),
            ),
            RibbonGroup(
                "系统",
                (
                    RibbonItem(
                        "button",
                        "btn_ribbon_console",
                        "运行日志",
                        "console",
                        "Console 运行日志（F2）",
                        icon="console",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_errors",
                        "错误抽屉",
                        "errors",
                        "诊断错误抽屉",
                        icon="error",
                    ),
                    RibbonItem(
                        "button",
                        "btn_ribbon_help",
                        "帮助",
                        "help",
                        "帮助与快捷键（F1）",
                        icon="help",
                    ),
                ),
            ),
        ),
    ),
)

#: Ordered tab keys (used to validate navigation / deep links).
RIBBON_KEYS: Tuple[str, ...] = tuple(page.key for page in RIBBON_PAGES)

#: Divider height between Ribbon command groups (kept for callers of the
#: legacy widget builder; the painted Ribbon derives its divider from the
#: body height below).
RIBBON_DIVIDER_H = 44

#: Painted Ribbon metrics (DPG client units).  The tab strip is always shown;
#: collapsing hides the body and leaves only the 34 px tab row.
RIBBON_TAB_ROW_H = 34
RIBBON_BODY_H = 88
RIBBON_HEIGHT = RIBBON_TAB_ROW_H + RIBBON_BODY_H


def ribbon_page(key: str) -> Optional[RibbonPage]:
    """Returns the Ribbon page with ``key`` or ``None``."""
    for page in RIBBON_PAGES:
        if page.key == key:
            return page
    return None


def ribbon_commands() -> List[str]:
    """All dispatcher tokens referenced by Ribbon *button* controls."""
    return sorted(
        {
            item.command
            for page in RIBBON_PAGES
            for group in page.groups
            for item in group.items
            if item.kind == "button" and item.command != "noop"
        }
    )


def telemetry_text(
    tcp_xyz: Optional[Sequence[float]],
    station_index: int,
    station_count: int,
    fidelity: str,
) -> str:
    """The viewport telemetry line, ASCII-only by design.

    Reference HMI prints a live TCP readout at the viewport's lower-left
    corner in a monospaced face.  Our mono face has no han glyphs, so the
    whole line is ASCII (``TCP X:.. Y:.. Z:.. mm | STN n/m | FID low``) and
    can safely sit on ``studio_mono_font``.  ``None`` TCP (no kinematics or
    DOF mismatch) prints placeholders instead of lying.
    """
    if tcp_xyz is None:
        tcp = "X:-- Y:-- Z:-- mm"
    else:
        x, y, z = (float(value) for value in tcp_xyz[:3])
        tcp = f"X:{x:+.1f} Y:{y:+.1f} Z:{z:+.1f} mm"
    if int(station_count) > 0:
        station = f"STN {int(station_index) + 1}/{int(station_count)}"
    else:
        station = "STN -/-"
    return f"TCP {tcp} | {station} | FID {fidelity or '--'}"


def workflow_step_for_tab(tab_label: str) -> Optional[str]:
    """Step id that owns ``tab_label``, or ``None``.

    First match wins on purpose: 规划 holds both 工件导入 and 路径调参, and
    the earlier stage is the one an operator entering that tab is working on.
    """
    for step_id, _number, _label, tab in WORKFLOW_STEPS:
        if tab == str(tab_label):
            return step_id
    return None


def workflow_lamp_states(state: Any, payload: Any) -> List[Tuple[str, str]]:
    """Tone per readiness lamp: ``ok`` / ``warn`` / ``error`` / ``idle``.

    Pure state -> data, so the builder and the tests share one definition of
    "ready".  ``payload`` is the workspace payload dict (coverage/trajectory
    summaries may be absent -- a lamp that cannot be judged is ``idle``,
    never ``ok``).
    """
    get = lambda obj, key, default=None: getattr(obj, key, default) if obj is not None else default
    states: List[Tuple[str, str]] = []
    coverage = {}
    trajectory = {}
    if isinstance(payload, dict):
        coverage = payload.get("coverage_payload") or {}
        trajectory = payload.get("trajectory_payload") or {}
    elif payload is not None:
        coverage = get(payload, "coverage_payload", {}) or {}
        trajectory = get(payload, "trajectory_payload", {}) or {}

    # 机械臂：URDF 已载入（有连杆）即就绪。
    link_count = get(state, "urdf_link_count", 0) or 0
    states.append(("arm", "ok" if int(link_count) > 0 else "idle"))
    # 工件：已导入网格（三角形数 > 0）。
    triangles = get(state, "part_triangles", 0) or 0
    states.append(("part", "ok" if int(triangles) > 0 else "idle"))
    # 规划：最近一次规划给出了覆盖率数字。
    plan_value = coverage.get("global_coverage") if isinstance(coverage, dict) else None
    states.append(("plan", "ok" if plan_value not in (None, "—", "") else "idle"))
    # 轨迹门禁：仿真轨迹有效性三态（True/False/未知）。
    valid = trajectory.get("valid") if isinstance(trajectory, dict) else None
    if valid is True:
        states.append(("gate", "ok"))
    elif valid is False:
        states.append(("gate", "error"))
    else:
        states.append(("gate", "idle"))
    return states

#: Minimal line-art badges for the scene tree.  A tree made only of words asks
#: the operator to read every row before he knows which subsystem it is.
TREE_ICONS: Dict[str, str] = {    "root_arm": "◆", "root_scene": "□", "root_external": "→",
    "root_sensors": "◎", "root_path": "◇", "root_ref": "⊕",
    "arm": "◆", "workpiece": "□", "scan_coverage": "◇", "markers": "◎",
    "heatmap": "■", "obstacles": "■", "turntable": "◌", "stations": "□",
    "tracker": "◎", "scanner": "⊕", "path": "→", "grid": "⊕",
}
#: Type-filter chips above the scene tree.  A chip narrows the visible groups
#: without touching the layer visibility state (filtering is not hiding).
TREE_TYPE_CHIPS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("全部", ()),
    ("机械臂", ("root_arm", "root_external")),
    ("传感器", ("root_sensors",)),
    ("工件", ("root_scene", "root_ref")),
    ("轨迹", ("root_path",)),
)


def tree_groups_for_chip(label: str) -> Tuple[str, ...]:
    """Group ids a tree type chip allows, or all groups for 「全部」."""
    for name, groups in TREE_TYPE_CHIPS:
        if name == str(label):
            return groups if groups else (
                "root_arm", "root_scene", "root_external",
                "root_sensors", "root_path", "root_ref",
            )
    return tree_groups_for_chip("全部")


#: Vertical guide printed before a child row; the font covers box drawing.
TREE_GUIDE = "│"
#: Disclosure chevrons for a collapsible group header.  msyh has the solid
#: down triangle (open) and its hollow twin (closed); U+25B6 / U+25B8 are not
#: in the face, so the closed state uses the hollow triangle instead of a
#: glyph that would silently render as a missing-box.
TREE_CHEVRON_OPEN = "▼"
TREE_CHEVRON_CLOSED = "▽"
#: Box-drawing elbows joining a child row to its group header.
TREE_BRANCH = "├─"
TREE_BRANCH_LAST = "└─"
#: Horizontal indent of the child column relative to a group header.  The
#: indent plus the elbow column equals the chevron column, so the guide line
#: hangs exactly under the disclosure arrow of its group.
TREE_INDENT = 16
#: Disclosure chevron button width in a group band.
TREE_CHEVRON_W = 28
#: Fixed-width flat label carrying one elbow, so every guide glyph lands on
#: the same x regardless of the face's box-drawing metrics.
TREE_ELBOW_W = 12
#: Fixed icon column so every subsystem badge sits on one vertical axis.
TREE_ICON_W = 22
#: Horizontal padding inside a group band and inside the scrolling tree body.
#: Both share it so band rows and leaf rows start on one left edge.
TREE_BAND_PAD = 4
#: Group band height: one body-font line plus breathing room.  Leaf rows are
#: caption tier and pack tighter, which is what makes the band read as a head.
TREE_BAND_H = 36
#: Compact visibility box (caption font + 1 px frame padding), the industrial
#: "eye" column pinned to the right edge of every row.
TREE_EYE_W = 24
#: Vertical item spacing inside the tree body: a 26 px caption row on a 28 px
#: pitch, instead of the 40 px pitch a body-font checkbox used to force.
TREE_ROW_GAP = 2
#: Horizontal item spacing inside a band / leaf row.
TREE_COL_GAP = 6
#: Every non-icon glyph the tree prints, checked by the font-coverage guard.
TREE_GLYPHS: Tuple[str, ...] = (
    TREE_CHEVRON_OPEN,
    TREE_CHEVRON_CLOSED,
    TREE_BRANCH,
    TREE_BRANCH_LAST,
)
#: Subsystem -> palette key for the coloured node badge.  One hue per
#: subsystem group (arm = teal, scene = blue, path = green, ...) so a row is
#: recognisable before the label is read; red is deliberately absent.
TREE_TONES: Dict[str, str] = {
    "root_arm": "accent", "arm": "accent",
    "root_scene": "info",
    "workpiece": "warn",
    "scan_coverage": "info",
    "markers": "select",
    "heatmap": "warn",
    "obstacles": "text_dim",
    "root_external": "info", "turntable": "info",
    "root_sensors": "info",
    "tracker": "info",
    "scanner": "accent",
    "stations": "select",
    "root_path": "ok", "path": "ok",
    "root_ref": "text_muted", "grid": "text_muted",
}


def tree_band_tint(tone_key: str) -> Tuple[int, int, int]:
    """Background of one subsystem's group band.

    A whisper of the subsystem hue over the raised panel surface: enough that
    six groups read as six blocks before any label is parsed, never enough to
    fight the text or the coloured badge sitting on top of it.
    """
    base = PALETTE["bg_panel_alt"]
    tone = PALETTE.get(tone_key, PALETTE["text_dim"])
    return tuple(int(round(b * 0.84 + t * 0.16)) for b, t in zip(base, tone))


def tree_name_width(inner: int) -> int:
    """Width of the name selectable in a band row *and* a leaf row.

    Both rows reserve the same columns -- left padding, chevron/elbow block,
    icon, the eye box and the item gaps -- so one width keeps every eye on a
    single right-hand column and every name ending where the eye begins.
    """
    left = TREE_BAND_PAD + TREE_CHEVRON_W + TREE_COL_GAP + TREE_ICON_W + TREE_COL_GAP
    return max(80, int(inner) - left - TREE_COL_GAP - TREE_EYE_W - TREE_BAND_PAD)
#: Longest headline echoed from the plan banner into the status bar.  The
#: banner itself is a paragraph; the status line is a *status*, not a second
#: place to read the same paragraph.
BANNER_ECHO_MAX = 30

# ---------------------------------------------------------------------------
# Viewport navigation cube
# ---------------------------------------------------------------------------
CUBE_SIZE = 84        # outer square, viewport pixels (was 118: too loud)
CUBE_MARGIN = 14      # inset from the canvas' top-right corner

#: Face id -> (glyph, preset).  The cube is a cross: the four sides surround a
#: centre cell, with 顶/底 above and below.  ``preset`` values are the camera
#: presets ``_StudioWorkspace._preset`` understands.
CUBE_FACES: Tuple[Tuple[str, str, str], ...] = (
    ("top", "顶", "top"),
    ("left", "左", "left"),
    ("front", "前", "front"),
    ("right", "右", "right"),
    ("bottom", "底", "bottom"),
)

Rect = Tuple[int, int, int, int]   # (x, y, w, h)


def region_of(box: Rect, width: int, height: int) -> Rect:
    """Clips ``box`` to an image, returning a possibly empty region."""
    x, y, w, h = (int(value) for value in box)
    x0 = max(0, min(int(width), x))
    y0 = max(0, min(int(height), y))
    x1 = max(0, min(int(width), x + w))
    y1 = max(0, min(int(height), y + h))
    return (x0, y0, max(0, x1 - x0), max(0, y1 - y0))


def clamp_region(x: float, y: float, w: float, h: float, width: int, height: int) -> Rect:
    """Integer box for a float rectangle, clipped to the frame."""
    return region_of(
        (
            int(round(float(x))),
            int(round(float(y))),
            int(round(float(w))),
            int(round(float(h))),
        ),
        width,
        height,
    )


def cube_zones(
    width: int,
    height: int,
    size: int = CUBE_SIZE,
    margin: int = CUBE_MARGIN,
    top_edge: int = 0,
) -> Dict[str, Rect]:
    """Hit boxes of the navigation cube, in canvas pixel coordinates.

    A 3x3 cross: the centre cell is 前, the left/right cells are 左/右, and the
    top/bottom cells are 顶/底.  The four corner cells stay empty so a stray
    click near the cube does not snap the camera.

    ``top_edge`` is the first *visible* row of the canvas.  The 3D widget draws
    the render cover-fit through a uv window, so the top of the texture is
    cropped away; anchoring the cube at the texture's y=0 painted it into that
    hidden band and only its lowest cell ever reached the screen.
    """
    width, height = max(1, int(width)), max(1, int(height))
    side = max(24, min(int(size), width, height))
    cell = side // 3
    left = max(0, width - side - int(margin))
    top = max(0, int(top_edge) + int(margin))
    zones: Dict[str, Rect] = {}
    for face, _glyph, _preset in CUBE_FACES:
        if face == "top":
            column, row = 1, 0
        elif face == "bottom":
            column, row = 1, 2
        elif face == "left":
            column, row = 0, 1
        elif face == "right":
            column, row = 2, 1
        else:                       # front -> centre
            column, row = 1, 1
        zones[face] = (left + column * cell, top + row * cell, cell, cell)
    return zones


def cube_hit(
    x: float,
    y: float,
    width: int,
    height: int,
    size: int = CUBE_SIZE,
    margin: int = CUBE_MARGIN,
    top_edge: int = 0,
) -> Optional[str]:
    """Camera preset under a canvas pixel, or ``None``.

    Returns the *preset* name (``top``/``left``/``front``/``right``/``bottom``)
    rather than the face id, so the caller can hand it straight to ``_preset``.
    """
    point_x, point_y = float(x), float(y)
    zones = cube_zones(width, height, size, margin, top_edge)
    for face, _glyph, preset in CUBE_FACES:
        zx, zy, zw, zh = zones[face]
        if zx <= point_x < zx + zw and zy <= point_y < zy + zh:
            return preset
    return None


# ---------------------------------------------------------------------------
# Shell metrics (client px at the default font size)
# ---------------------------------------------------------------------------
#: Fixed rows: top toolbar and the bottom status bar.  Both are outside the
#: scrolling body, so they are subtracted before the columns are split.
TOOLBAR_H = 46
STATUS_BAR_H = 44
#: Primary-action bar pinned under the right panel's scroll area.
ACTION_BAR_H = 86
#: Always-visible teach pendant (joint sliders).  It sits above the pinned
#: action bar and *outside* both the tab content and its scroll area: reaching
#: a joint used to take "switch to the 运动学 tab", and the operator touches it
#: most while positioning the arm.  Its height is subtracted from the tab
#: scroll area, so the action bar never leaves the panel.
#: Row height is *measured*, not guessed: consecutive ``kin_joint_row_*`` tops
#: sat 43 px apart while the row was a full-height slider, and budgeting 24/26
#: clipped the last three axes of a six-axis arm.
#: Top offset from the pendant card's edge to its first slider row:
#: 8 px window padding + 36 px measured header row (title + 32 px buttons)
#: + 7 px item spacing = 51 px.  The old 26 px constant only billed the bare
#: text line, so a six-axis pendant's last row overflowed the card edge.
JOINT_DOCK_HEADER_H = 51
#: 36 px slider + the 7 px item gap.  DearPyGui fixes a slider's grab height,
#: so a row cannot be made thinner by asking for ``height``; the budget has to
#: state what the widget tree actually measures.
JOINT_DOCK_ROW_H = 43
JOINT_DOCK_PAD_H = 8
#: Below this the tab area is one visible row; the pendant gives up its share
#: first so the pinned action never leaves the panel.
MIN_TASK_SCROLL_H = 132
#: Share of the *free* panel height the pendant may claim before it scrolls
#: instead of growing.  On a 1366x768 client six rows plus the rest of the
#: chrome would otherwise push the pinned action bar past the panel edge.
JOINT_DOCK_MAX_SHARE = 0.40


def panel_split(
    body_h: int,
    dof: int,
    *,
    joint_open: bool = True,
    chrome_h: int = 0,
    extra_rows: int = 0,
) -> Tuple[int, int]:
    """Splits the right panel's body height into ``(pendant, tab_scroll)``.

    One function, two consumers: the build path and :meth:`_apply_geometry`
    both have to arrive at the same numbers, and the invariant the audit cares
    about -- pendant + scroll + chrome never exceed the panel -- is easiest to
    hold when a single place does the arithmetic.  ``chrome_h`` is everything
    else that is pinned (``ACTION_BAR_H`` plus the panel's own padding).

    The two returned heights are guaranteed to sum to the space left after
    every fixed row, so nothing can overlap by construction.  Order of
    sacrifice when the client is short:

    1. the pendant shrinks to its share of the free height,
    2. the tab area is never allowed under :data:`MIN_TASK_SCROLL_H`,
    3. the pendant gives back whatever that floor still needs.
    """
    space = max(0, int(body_h) - int(chrome_h))
    if space <= MIN_TASK_SCROLL_H:
        return 0, space
    pendant = joint_dock_height(
        dof, joint_open, available_h=space, extra_rows=extra_rows
    )
    task = space - pendant
    if task < MIN_TASK_SCROLL_H:
        pendant = max(0, space - MIN_TASK_SCROLL_H)
        task = space - pendant
    return pendant, task


def joint_dock_height(
    dof: int,
    open_it: bool = True,
    available_h: Optional[int] = None,
    extra_rows: int = 0,
) -> int:
    """Height the always-visible teach pendant claims in the right panel.

    The caller subtracts exactly this from the tab scroll area, so opening or
    collapsing the pendant never pushes the pinned primary action out of the
    panel.  ``available_h`` (the panel's body height) caps the pendant at
    :data:`JOINT_DOCK_MAX_SHARE` so a 7-axis import on a short client scrolls
    inside the pendant rather than eating the whole panel.  ``None`` keeps the
    uncapped value, which is what a pure budget calculation wants.
    """
    if not open_it:
        return 0
    # ``extra_rows`` carries non-arm axis controls that share the card (the
    # workpiece turntable slider when the cell has one).
    rows = max(1, int(dof)) + max(0, int(extra_rows))
    needed = JOINT_DOCK_HEADER_H + rows * JOINT_DOCK_ROW_H + JOINT_DOCK_PAD_H
    if available_h is None:
        return needed
    floor = JOINT_DOCK_HEADER_H + JOINT_DOCK_ROW_H + JOINT_DOCK_PAD_H
    cap = max(floor, int(float(available_h) * JOINT_DOCK_MAX_SHARE))
    return min(needed, cap)
#: Bottom dock chrome: the shared header band (feed checkboxes) plus one
#: feed's own control row and HUD line.  Kept as the sum so the old single
#: height budget still describes the multi-view dock.
DOCK_HEADER_H = 34
DOCK_PANEL_CHROME_H = 92
#: One HUD line's floor for the *measured* chrome: even an empty feed reserves
#: one caption line under the picture, so the measured chrome never dips
#: below the one-line budget (see ``_measure_dock_panel_chrome``).
DOCK_HUD_MIN_H = 22
DOCK_TAB_CHROME_H = DOCK_HEADER_H + DOCK_PANEL_CHROME_H


# ---------------------------------------------------------------------------
# Pose-score HUD (the always-on overlay in the 3D corner)
# ---------------------------------------------------------------------------
#: Four semantic tones, one per verdict.  The HUD carries a glyph and a word as
#: well (see :data:`STATUS_TONES`): "red" alone is not a message.
SCORE_TONES: Dict[str, Tuple[int, int, int]] = {
    "ok": PALETTE["ok"],
    "warn": PALETTE["warn"],
    "error": PALETTE["error"],
    "idle": PALETTE["text_muted"],
}

#: Tone -> the per-item bar theme :meth:`_bind_state_themes` registers.  A
#: progress bar's fill is ``PlotHistogram``, which the global theme leaves at
#: DearPyGui's default orange; four rows of orange would read as four warnings.
SCORE_BAR_THEMES: Dict[str, str] = {
    "ok": "studio_theme_bar_ok",
    "warn": "studio_theme_bar_warn",
    "error": "studio_theme_bar_error",
    "idle": "studio_theme_bar_idle",
}

#: Tone -> the per-item *text* theme for the headline, the grade word, the
#: row glyphs and the blocking banner.  A number in grey next to a red bar is
#: exactly the "colour is the only carrier" failure the design system forbids.
SCORE_TEXT_THEMES: Dict[str, str] = {
    "ok": "studio_theme_score_ok",
    "warn": "studio_theme_score_warn",
    "error": "studio_theme_score_error",
    "idle": "studio_theme_score_idle",
}

#: Tone -> glyph.  Never colour alone: the mark changes with the verdict, and
#: every one of these is covered by the UI font (see test_t38).
SCORE_GLYPHS: Dict[str, str] = {
    "ok": "●",
    "warn": "▲",
    "error": "×",
    "idle": "◎",
}

#: Dimension -> short label for the always-visible rows.  Four CJK characters
#: is the widest that still leaves room for a 92 px bar at 308 px.
SCORE_ROW_LABELS: Dict[str, str] = {
    # Explicitly positive wording: "碰撞 100" reads as "100 collisions",
    # while "无碰撞 100" reads as "100 = collision-free margin satisfied".
    "collision": "无碰撞",
    "tracker": "标志点",
    "coverage": "覆盖",
    "smoothness": "平顺度",
    "continuity": "连贯",
}


def score_row_caption(key: str) -> str:
    """The row label padded to a common width, so the five bars line up.

    ``标志点`` is one glyph wider than the others; without the pad its bar
    starts one character to the right and the five bars read as five different
    scales.  An ideographic space keeps the columns aligned in the same CJK
    font as the labels (DPG text items have no width of their own).
    """
    label = SCORE_ROW_LABELS.get(key, key)
    widest = max(len(value) for value in SCORE_ROW_LABELS.values())
    return label + "\u3000" * max(0, widest - len(label))

#: HUD geometry, client px at the default 26 px font.  308 px wide is the
#: narrowest width where "正确匹配 18 / 20" plus a 92 px bar fits without the
#: value clipping.  ``COLLAPSED`` is what the operator gets by default: the
#: headline *and* the five dimensions, because a total without its parts is a
#: number nobody can act on.  ``EXPANDED`` adds one evidence line per dimension
#: plus three alert rows.
#:
#: The numbers below are **measured**, not summed: the live card reports a
#: 36 px head, 36 px rows on a 43 px pitch and 8 px padding (``_score_hud_metrics``
#: exports the rects).  The first version guessed 46/20 and rows three and four
#: fell outside the card -- text lays out by line height, so a budget built by
#: adding the height passed to ``add_text`` is always short.
SCORE_HUD_W = 308
#: Row bar width.  Measured against the live card: dot + a three-glyph label +
#: this bar + a three-digit value uses 288 px of the 308 px card, i.e. the row
#: fills the card instead of leaving the right quarter empty.
SCORE_HUD_BAR_W = 140
SCORE_HUD_PAD = 8
#: Measured head height: the display-tier headline (1.6 x body) lays out at
#: ~52 px, not the 36 px a body-size line would.  Budgeting 36 left the first
#: frame 16 px short until the live measurement corrected it.
SCORE_HUD_HEAD_H = 52
SCORE_HUD_ROW_H = 39        # pitch, i.e. 32 px row + 7 px item spacing
SCORE_HUD_EV_H = 18
SCORE_HUD_ALERT_H = 20
SCORE_HUD_ALERT_ROWS = 3
SCORE_HUD_COLLAPSED_H = (
    SCORE_HUD_PAD + SCORE_HUD_HEAD_H + 5 * SCORE_HUD_ROW_H + SCORE_HUD_PAD
)
#: Measured body height (five evidence lines + three alert rows + the stamp).
SCORE_HUD_BODY_H = 444
SCORE_HUD_EXPANDED_H = SCORE_HUD_COLLAPSED_H + SCORE_HUD_BODY_H
#: Slots pre-allocated in the timeline strip.  A fixed count keeps the picture
#: from growing sideways while playback fills it (see ``score_heatmap``).
SCORE_STRIP_SLOTS = 16


def score_tone(score: Any, blocked: bool = False) -> str:
    """Tone for a 0..100 sub-score (or ``None`` for "not measured").

    The three cut-offs are the design system's, not the scorer's: 85 is where
    the palette stops saying "good", 70 is where it stops saying "acceptable".
    ``blocked`` wins over both -- a blocking dimension is red whatever its
    arithmetic says.
    """
    if blocked:
        return "error"
    if score is None:
        return "idle"
    try:
        value = float(score)
    except (TypeError, ValueError):
        return "idle"
    if value >= 85.0:
        return "ok"
    if value >= 70.0:
        return "warn"
    return "error"


def rail_active_commands(state: Any) -> Tuple[str, ...]:
    """Interaction-tool Ribbon checks that should read as *active*.

    The three interaction tools (Ribbon 视图 page「交互工具」, formerly the
    left tool rail) are an exclusive group:

    * **选择** (``select_mode``) is the ambient tool and is active while the
      manipulator handles are switched off;
    * **平移手柄 / 旋转手柄** (``gizmo_translate`` / ``gizmo_rotate``) are
      active while the gizmo is enabled in that mode.

    Before this the select button could never light up and clicking it left
    the gizmo armed, so operators read the tool group as broken.  State
    objects without gizmo attributes (bare test doubles) light nothing.
    Pure state -> data, so the Ribbon sync path and the tests share one
    definition of "which tool is on".
    """
    try:
        if not hasattr(state, "gizmo_enabled"):
            return ()
        enabled = bool(getattr(state, "gizmo_enabled", False))
        mode = str(getattr(state, "gizmo_mode", "") or "")
    except Exception:  # pragma: no cover - defensive: state is duck-typed
        return ()
    if not enabled:
        return ("select_mode",)
    if mode not in ("translate", "rotate"):
        return ()
    return (f"gizmo_{mode}",)


def preview_popout_grid(count: int) -> Tuple[int, int]:
    """``(rows, cols)`` for ``count`` feeds popped out of the dock.

    One feed fills the detached window; two sit left/right; three and four
    use a balanced 2x2 grid (three populates the second row's first cell,
    which the renderer centres under the top pair).  Kept as pure data so the
    builder, the pump-side reflow and the tests agree on the N-up arrangement.
    ``count`` is clamped to 0..4.
    """
    count = max(0, min(4, int(count)))
    if count == 0:
        return (0, 0)
    if count == 1:
        return (1, 1)
    if count == 2:
        return (1, 2)
    return (2, 2)


def preview_popout_rows(names: Sequence[str]) -> List[List[str]]:
    """Splits popped feed names into display rows, preserving click order."""
    items = list(names)[:4]
    rows, cols = preview_popout_grid(len(items))
    if not rows or not cols:
        return []
    return [items[index : index + cols] for index in range(0, len(items), cols)]


def face_glyphs() -> Sequence[Tuple[str, str]]:
    """``(face, glyph)`` pairs, for drawing the cube without the presets."""
    return [(face, glyph) for face, glyph, _preset in CUBE_FACES]
