"""UI/UX 三轮升级回归（2026-12-17，参考工业级测量软件惯例）。

第 1 轮 -- 操作效率：
* 视图页「场景图层」由十二个平铺复选框改为三组（测量对象 / 机器人系统 /
  标注与辅助），每组一对「开/关」批量按钮，经 pump() 用与单个复选框完全
  相同的 layer action 生效；
* 新增 F3（聚焦选中对象）与 F4（切换右侧控制面板）快捷键，帮助窗口同步。

数据与实现的关系：组表住在 :mod:`sim.studio_ui`（纯数据），批量应用走
:meth:`_StudioWorkspace._apply_layer_group`（与预览分组动词同一队列模式），
本文件钉住三者的契约。
"""

from __future__ import annotations

import inspect
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui, studio_state, studio_ui  # noqa: E402


# ---------------------------------------------------------------------------
# 第 1 轮：图层分组批控
# ---------------------------------------------------------------------------
def test_layer_groups_cover_every_layer_exactly_once():
    """三组的并集必须恰好等于视图页原有的十二个图层，一个不重、一个不漏。"""
    flat = [name for _label, names in studio_ui.LAYER_GROUPS for name in names]
    assert sorted(flat) == sorted(studio_state._LAYER_NAMES)
    assert len(flat) == len(set(flat)), "图层重复出现在多个分组里"


def test_layer_groups_have_three_functional_blocks():
    """分组语义：测量对象 / 机器人系统 / 标注与辅助，块内非空。"""
    labels = [label for label, _names in studio_ui.LAYER_GROUPS]
    assert labels == ["测量对象", "机器人系统", "标注与辅助"]
    assert all(len(names) > 0 for _label, names in studio_ui.LAYER_GROUPS)


def test_layer_groups_stay_covered_by_the_scene_tree():
    """分组数据仍须被场景树覆盖——树是图层显隐唯一入口，组批量仅作状态操作。"""
    tree_layers = {layer for _node, _label, layer in studio_state.SCENE_TREE if layer}
    for _label, names in studio_ui.LAYER_GROUPS:
        for name in names:
            assert name in tree_layers


def test_layer_batch_helper_applies_the_same_layer_action():
    """批量开/关走与单个复选框相同的 layer action（pump 驱动）。"""
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._status_hint = ""
    applied: list = []
    ws._apply = lambda action: applied.append(dict(action))  # type: ignore[method-assign]
    ws._refresh_labels = lambda: None  # type: ignore[method-assign]

    ws._apply_layer_group(0, False)
    _label, names = studio_ui.LAYER_GROUPS[0]
    assert [action["kind"] for action in applied] == ["layer"] * len(names)
    assert [action["name"] for action in applied] == list(names)
    assert all(action["value"] is False for action in applied)
    assert "隐藏" in ws._status_hint

    applied.clear()
    ws._apply_layer_group(1, True)
    assert all(action["value"] is True for action in applied)
    assert "显示" in ws._status_hint


def test_layer_batch_helper_ignores_bad_group_index():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._status_hint = ""
    applied: list = []
    ws._apply = lambda action: applied.append(action)  # type: ignore[method-assign]
    ws._refresh_labels = lambda: None  # type: ignore[method-assign]

    ws._apply_layer_group(99, True)
    ws._apply_layer_group(-1, True)
    ws._apply_layer_group("x", True)
    assert applied == []
    assert ws._status_hint == ""


def test_layer_batch_queue_reaches_the_helper():
    """按钮经 ``layers:<组>:<0|1>`` 入队，pump 侧解析后调用同一 helper。"""
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._status_hint = ""
    ws._pending_keys = ["layers:2:0", "layers:bad", "layers:1:1"]
    calls: list = []
    ws._apply_layer_group = lambda i, v: calls.append((i, v))  # type: ignore[method-assign]

    # _pump_keys 里 views:/layers: 之外的动作要真实方法，逐条投递太重；
    # 直接复制 pump 的解析行为不可取，所以对 helper 打桩后调用真方法。
    studio_gui._StudioWorkspace._pump_keys(ws)
    assert calls == [(2, False), (1, True)]


# ---------------------------------------------------------------------------
# 第 1 轮：F3 / F4 快捷键
# ---------------------------------------------------------------------------
def _hotkey_actions() -> list:
    """Collects the (key-constant, action) pairs the build registers."""
    source = inspect.getsource(studio_gui._StudioWorkspace)
    actions = []
    for constant, action in (
        ("mvKey_F3", "focus_selection"),
        ("mvKey_F4", "toggle_side_panel"),
        ("mvKey_F5", "replan"),
        ("mvKey_F9", "play"),
    ):
        if f'("{constant}", "{action}")' in source:
            actions.append(action)
    return actions


def test_f3_and_f4_are_registered_as_hotkeys():
    actions = _hotkey_actions()
    assert "focus_selection" in actions
    assert "toggle_side_panel" in actions


def test_f3_routes_through_the_rail_focus_path():
    """F3 与工具轨「聚焦」按钮同一条命令路径，不另起第二实现。"""
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._pending_keys = ["focus_selection"]
    calls: list = []
    ws._run_rail_command = lambda command: calls.append(command)  # type: ignore[method-assign]

    studio_gui._StudioWorkspace._pump_keys(ws)
    assert calls == ["focus_selection"]


def test_f4_routes_through_the_side_toggle():
    """F4 与工具栏「控制面板」按钮同一条路径：只设状态，pump 重排。"""
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._pending_keys = ["toggle_side_panel"]
    calls: list = []
    ws._toggle_side = lambda side: calls.append(side)  # type: ignore[method-assign]

    studio_gui._StudioWorkspace._pump_keys(ws)
    assert calls == ["panel"]


def test_help_window_documents_f3_and_f4():
    source = inspect.getsource(studio_gui._StudioWorkspace._build_help_window)
    assert "F3" in source and "聚焦" in source
    assert "F4" in source and "控制面板" in source


# ---------------------------------------------------------------------------
# 状态序列化契约（新会话字段不回归）
# ---------------------------------------------------------------------------
def test_studio_state_roundtrip_keeps_layer_and_view_dicts():
    state = studio_state.StudioState()
    data = state.to_dict()
    restored = studio_state.StudioState()
    for key, value in data.items():
        assert hasattr(restored, key) or key in ("kind",), key
    assert set(data["layers"]) == set(studio_state._LAYER_NAMES)


# ---------------------------------------------------------------------------
# 第 2 轮：诊断页结构化 + Inspector 增强
# ---------------------------------------------------------------------------
_DIAG_TAGS = (
    "diag_coverage", "diag_stations", "diag_trajectory", "diag_replans",
    "diag_action", "diag_scan", "diag_scan_reason", "diag_scanner",
    "diag_heatmap", "diag_simulation", "diag_frame_evidence",
    "diag_ui_header", "diag_window", "diag_canvas", "diag_render",
    "diag_views",
)


def test_diagnostic_tab_keeps_every_evidence_tag():
    """诊断页改为三段折叠，但 refresh 路径写出的 ``diag_*`` 标签一个不少。"""
    source = inspect.getsource(studio_gui._StudioWorkspace._build_diagnostic_tab)
    for tag in _DIAG_TAGS:
        assert f'"{tag}"' in source, f"诊断标签丢失：{tag}"


def test_diagnostic_tab_has_three_triage_sections():
    """三段证据块：规划与覆盖（默认开）/ 扫描证据（默认开）/ 界面状态（折叠）。"""
    source = inspect.getsource(studio_gui._StudioWorkspace._build_diagnostic_tab)
    for label in ("规划与覆盖", "扫描证据", "界面状态"):
        assert label in source
    assert source.index("sect_diag_plan") < source.index("sect_diag_scan")
    assert source.index("sect_diag_scan") < source.index("sect_diag_ui")


def test_scene_subsystem_resolves_every_tree_node():
    """每个带图层的树节点都能解析出所属子系统；根与未知节点回退「—」。"""
    known = set(studio_gui._SCENE_SUBSYSTEMS.values())
    for node_id, _label, layer in studio_state.SCENE_TREE:
        if layer:
            assert studio_gui._scene_subsystem(node_id) in known
    for root in studio_gui._SCENE_SUBSYSTEMS:
        assert studio_gui._scene_subsystem(root) == "—"
    assert studio_gui._scene_subsystem("") == "—"
    assert studio_gui._scene_subsystem("no_such_node") == "—"


def test_inspector_refresh_writes_the_type_line():
    ws = object.__new__(studio_gui._StudioWorkspace)
    values: dict = {}
    ws.dpg = types.SimpleNamespace(set_value=lambda tag, v: values.__setitem__(tag, v))
    ws.state = types.SimpleNamespace(selected="scene_workpiece", layers={})
    ws._prop_boxes = {}
    ws._has_item = lambda tag: False
    studio_gui._StudioWorkspace._refresh_inspector(ws)
    assert values["inspector_type"] == "类型：检测场景"
    assert "未选择" not in values["inspector_name"]


def test_inspector_refresh_reports_unselected_as_dash():
    ws = object.__new__(studio_gui._StudioWorkspace)
    values: dict = {}
    ws.dpg = types.SimpleNamespace(set_value=lambda tag, v: values.__setitem__(tag, v))
    ws.state = types.SimpleNamespace(selected="", layers={})
    ws._prop_boxes = {}
    ws._has_item = lambda tag: False
    studio_gui._StudioWorkspace._refresh_inspector(ws)
    assert values["inspector_type"] == "类型：—"
    assert values["inspector_name"] == "名称：未选择"


def test_inspector_focus_button_shares_the_rail_command():
    """「聚焦选中」按钮与 F3 / 工具轨聚焦走同一条 ``rail:`` 队列命令。"""
    source = inspect.getsource(studio_gui._StudioWorkspace._build_planning_tab)
    assert '"btn_inspector_focus"' in source
    assert '"rail:focus_selection"' in source


# ---------------------------------------------------------------------------
# 第 3 轮：视觉统一 + 状态反馈
# ---------------------------------------------------------------------------
def test_rail_active_commands_is_pure_state_to_data():
    """工具轨三选一：手柄关闭时「选择」点亮，手柄开启时亮对应模式。"""
    as_state = lambda **kw: types.SimpleNamespace(
        gizmo_enabled=True, gizmo_mode="translate", **kw
    )
    assert studio_ui.rail_active_commands(as_state()) == ("gizmo_translate",)
    assert studio_ui.rail_active_commands(
        types.SimpleNamespace(gizmo_enabled=True, gizmo_mode="rotate")
    ) == ("gizmo_rotate",)
    # 手柄关闭 = 选择工具激活；这正是之前「选择按钮不可被选中」的根因。
    assert studio_ui.rail_active_commands(
        types.SimpleNamespace(gizmo_enabled=False, gizmo_mode="translate")
    ) == ("select_mode",)
    assert studio_ui.rail_active_commands(
        types.SimpleNamespace(gizmo_enabled=False, gizmo_mode="rotate")
    ) == ("select_mode",)
    assert studio_ui.rail_active_commands(
        types.SimpleNamespace(gizmo_enabled=True, gizmo_mode="")
    ) == ()
    # 没有 gizmo 属性的裸状态不点亮任何工具。
    assert studio_ui.rail_active_commands(types.SimpleNamespace()) == ()


def test_rail_active_theme_is_registered():
    source = inspect.getsource(studio_gui._StudioWorkspace._bind_state_themes)
    assert "studio_theme_rail_active" in source
    # 交互工具已迁到 Ribbon「视图」页：激活态复用同一判定，不再绑定 DPG 按钮主题。
    sync = inspect.getsource(studio_gui._StudioWorkspace._sync_ribbon_state)
    assert "rail_active_commands" in sync
    assert "chk_ribbon_tool_select" in sync
    assert "chk_ribbon_tool_move" in sync
    assert "chk_ribbon_tool_rotate" in sync


def _sync_ribbon_tool_states(gizmo_enabled: bool, gizmo_mode: str):
    ws = object.__new__(studio_gui._StudioWorkspace)
    applied: list = []

    class _Shell:
        def set_item_states(self, states):
            applied.append(dict(states))

    ws._ribbon_shell = _Shell()
    ws.state = types.SimpleNamespace(
        gizmo_enabled=gizmo_enabled,
        gizmo_mode=gizmo_mode,
        views={},
        active_tab="视图",
        show_external_axes=True,
        show_marker_ids=True,
        station_count=0,
    )
    ws.payload = {}
    studio_gui._StudioWorkspace._sync_ribbon_state(ws)
    assert len(applied) == 1
    return applied[0]


def test_sync_rail_modes_binds_exactly_one_active_theme():
    states = _sync_ribbon_tool_states(True, "rotate")
    assert states["chk_ribbon_tool_rotate"]["checked"] is True
    assert states["chk_ribbon_tool_move"]["checked"] is False
    assert states["chk_ribbon_tool_select"]["checked"] is False


def test_sync_rail_modes_lights_select_when_handles_are_off():
    states = _sync_ribbon_tool_states(False, "rotate")
    assert states["chk_ribbon_tool_select"]["checked"] is True
    assert states["chk_ribbon_tool_rotate"]["checked"] is False
    assert states["chk_ribbon_tool_move"]["checked"] is False


def test_hint_text_binds_caption_font_and_dim_theme():
    ws = object.__new__(studio_gui._StudioWorkspace)
    fonts: list = []
    themes: list = []
    texts: list = []
    ws.dpg = types.SimpleNamespace(
        add_text=lambda value, tag=None, wrap=None: (
            texts.append((value, tag)) or tag or "text0"
        ),
        bind_item_font=lambda item, font: fonts.append((item, font)),
        bind_item_theme=lambda item, theme: themes.append((item, theme)),
        does_item_exist=lambda tag: True,
    )
    ws._geometry = types.SimpleNamespace  # replaced below
    ws._geometry = lambda: types.SimpleNamespace(panel_w=420)
    item = studio_gui._StudioWorkspace._hint_line(ws, "示例提示行")
    assert texts and texts[0][0] == "示例提示行"
    assert fonts, "提示行必须绑定 caption 字体层级"
    assert ("__hint__", "studio_theme_status_dim") not in themes  # sanity
    assert any(theme == "studio_theme_status_dim" for _item, theme in themes)


def test_status_capsules_all_carry_a_tooltip():
    """六个状态胶囊各配一条解释；字典键与胶囊键一一对应。"""
    capsule_keys = [key for key, _label, _w in studio_gui._STATUS_CAPSULES]
    assert set(studio_gui._STATUS_CAPSULE_TIPS) == set(capsule_keys)
    source = inspect.getsource(studio_gui._StudioWorkspace._build_status_bar)
    assert "_STATUS_CAPSULE_TIPS" in source


def test_panels_print_hints_through_the_standard_helper():
    """视图页与诊断页的说明文字统一走 _hint_line（caption + dim）。"""
    for builder in (
        studio_gui._StudioWorkspace._build_view_tab,
        studio_gui._StudioWorkspace._build_diagnostic_tab,
    ):
        source = inspect.getsource(builder)
        assert "_hint_line" in source, builder.__name__
