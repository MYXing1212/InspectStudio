"""UI/UX 三轮升级回归 · 参考 ABB IRB 5400-22 交互式三维工程百科（2026-12-17）。

参考来源：``D:\产品资料\【AWS Quick】ABB IRB 5400-22 喷涂机器人工业控制系统 ·
交互式三维工程百科.html``（微信文章内截图）。可借鉴的核心模式：

1. **编号式工作流步骤条**（参考顶部 ``01 加电启动 → 10 任务交付``）：
   操作者始终知道自己在流程的哪一步，一键跳到该步所属页签；
2. **就绪灯组**（参考 ``运行/电机/程序/就绪`` 状态灯排）：不打开诊断页
   也能回答「系统是否可以规划」；
3. 深色工业 HMI 的信息密度分区（本轮后续迭代使用）。

设计取舍（记录在 OPEN-DECISIONS）：参考用 ABB 红作唯一品牌强调色；
InspectStudio 保留蓝色 accent——工业软件里红色必须保留给故障，激活态
复用 accent_soft 填充（与 rail 激活工具同源，不新增色相）。
"""

from __future__ import annotations

import inspect
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui, studio_layout, studio_state, studio_ui  # noqa: E402


# ---------------------------------------------------------------------------
# 第 1 轮：工作流步骤条 + 就绪灯组
# ---------------------------------------------------------------------------
def test_workflow_steps_are_a_well_formed_process_rail():
    ids = [step_id for step_id, *_ in studio_ui.WORKFLOW_STEPS]
    numbers = [number for _i, number, *_ in studio_ui.WORKFLOW_STEPS]
    assert len(ids) == len(set(ids)), "步骤 id 重复"
    assert numbers == [f"{i:02d}" for i in range(1, len(numbers) + 1)]
    assert len(studio_ui.WORKFLOW_STEPS) >= 5, "流程条至少覆盖装配到评审"
    for _step_id, _number, label, tab in studio_ui.WORKFLOW_STEPS:
        assert label and tab in studio_gui._TAB_TAGS, (label, tab)


def test_workflow_step_for_tab_maps_and_falls_back():
    assert studio_ui.workflow_step_for_tab("URDF") == "setup"
    assert studio_ui.workflow_step_for_tab("诊断") == "review"
    assert studio_ui.workflow_step_for_tab("不存在的页") is None
    # 「规划」页同时承载工件导入与调参：先声明的阶段胜出。
    first_plan_step = next(
        step_id
        for step_id, _n, _l, tab in studio_ui.WORKFLOW_STEPS
        if tab == "规划"
    )
    assert studio_ui.workflow_step_for_tab("规划") == first_plan_step


def test_workflow_lamp_states_default_to_idle():
    """空系统全灰：一盏手填的灯会在一个会话内说谎。"""
    lamps = dict(studio_ui.workflow_lamp_states(studio_state.StudioState(), {}))
    assert set(lamps) == {key for key, _label in studio_ui.WORKFLOW_LAMPS}
    assert all(tone == "idle" for tone in lamps.values())


def test_workflow_lamp_states_follow_state_and_payload():
    state = types.SimpleNamespace(urdf_link_count=6, part_triangles=120000)
    payload = {
        "coverage_payload": {"global_coverage": 0.93},
        "trajectory_payload": {"valid": False},
    }
    lamps = dict(studio_ui.workflow_lamp_states(state, payload))
    assert lamps["arm"] == "ok"
    assert lamps["part"] == "ok"
    assert lamps["plan"] == "ok"
    assert lamps["gate"] == "error"          # 无效轨迹是红色，不是灰
    payload["trajectory_payload"] = {"valid": True}
    lamps = dict(studio_ui.workflow_lamp_states(state, payload))
    assert lamps["gate"] == "ok"


def test_top_chrome_reserves_the_ribbon_band():
    """工作流步骤条已迁入 Ribbon 工作流页，顶部只保留 Ribbon 命令带宽。"""
    assert studio_layout.TOP_CHROME_H == 108
    budget = studio_layout.chrome_budget()
    assert budget == (
        studio_layout.MENU_ALLOWANCE
        + studio_layout.TOP_CHROME_H
        + studio_layout.STATUS_BAR_H
        + 2 * studio_layout.WINDOW_PAD_Y
        + studio_layout.STACK_GAPS * studio_layout.ITEM_SPACING_Y
    )


def test_workflow_band_is_built_between_toolbar_and_banner():
    """主窗口不再自带工作流条：步骤与就绪灯都在 Ribbon「工作流」页。"""
    source = inspect.getsource(studio_gui._StudioWorkspace._build_ui)
    toolbar_at = source.index("self._build_toolbar()")
    banner_at = source.index("self._build_status_banner()")
    assert toolbar_at < banner_at
    assert "_build_workflow_bar" not in source
    assert "_build_tool_rail" not in source
    workflow = studio_ui.ribbon_page("workflow")
    assert workflow is not None
    items = [item for group in workflow.groups for item in group.items]
    step_commands = {item.command for item in items if item.kind == "check"}
    assert {f"wf:{step_id}" for step_id, *_ in studio_ui.WORKFLOW_STEPS} <= step_commands
    lamps = [item for item in items if item.kind == "status"]
    assert {item.tag for item in lamps} == {
        f"ribbon_lamp_{key}" for key, _label in studio_ui.WORKFLOW_LAMPS
    }


def test_workflow_step_click_switches_the_tab_via_pump():
    ws = object.__new__(studio_gui._StudioWorkspace)
    calls: list = []
    ws._open_tab = lambda label, hint="": calls.append((label, hint))  # type: ignore[method-assign]
    ws._pending_commands = ["wf:review"]
    studio_gui._StudioWorkspace._pump_commands(ws)
    assert calls == [("诊断", calls[0][1])]
    assert "诊断" in calls[0][1]


def test_workflow_sync_marks_one_active_step_and_paints_lamps():
    ws = object.__new__(studio_gui._StudioWorkspace)
    applied: list = []

    class _Shell:
        def set_item_states(self, states):
            applied.append(dict(states))

    ws._ribbon_shell = _Shell()
    ws.state = types.SimpleNamespace(
        urdf_link_count=6,
        part_triangles=120000,
        active_tab="取图",
        views={},
        gizmo_enabled=True,
        gizmo_mode="translate",
        show_external_axes=True,
        show_marker_ids=True,
        station_count=1,
    )
    ws.payload = {
        "coverage_payload": {"global_coverage": 0.9},
        "trajectory_payload": {"valid": True},
    }
    studio_gui._StudioWorkspace._sync_ribbon_state(ws)
    assert len(applied) == 1
    states = applied[0]
    checked_steps = [
        tag for tag, patch in states.items()
        if tag.startswith("btn_ribbon_wf_") and patch.get("checked")
    ]
    assert checked_steps == ["btn_ribbon_wf_capture"]
    for step_id, *_ in studio_ui.WORKFLOW_STEPS:
        patch = states[f"btn_ribbon_wf_{step_id}"]
        assert patch["checked"] is (step_id == "capture")
    for key, label in studio_ui.WORKFLOW_LAMPS:
        patch = states[f"ribbon_lamp_{key}"]
        glyph = studio_ui.STATUS_TONES["ok"][1]
        assert patch == {"text": f"{glyph} {label}", "tone": "ok"}
    # The interaction tool / preview checks are mirrored on the same pass.
    assert states["chk_ribbon_tool_move"]["checked"] is True
    assert states["chk_ribbon_tool_select"]["checked"] is False
    assert states["chk_ribbon_tool_rotate"]["checked"] is False
    assert states["chk_ribbon_view_tracker_left"]["checked"] is False


# ---------------------------------------------------------------------------
# 第 2 轮：指标卡 + 数据终端卡
# ---------------------------------------------------------------------------
def test_diagnostic_tab_leads_with_three_kpi_cards():
    """三个大数字指标卡先于一切证据行（参考「总装配 95% 覆盖」读出）。"""
    source = inspect.getsource(studio_gui._StudioWorkspace._build_diagnostic_tab)
    for tag in ("kpi_coverage_value", "kpi_stations_value", "kpi_gate_value"):
        assert f'"{tag}"' in source
    kpi_at = source.index("diag_kpi_row")
    assert kpi_at < source.index("sect_diag_plan")


def test_kpi_values_mirror_diag_lines_with_gate_tone():
    """KPI 与 diag_* 行同源同值；门禁值另配色（红=未通过，绿=通过）。"""
    ws = object.__new__(studio_gui._StudioWorkspace)
    values: dict = {}
    configured: list = []
    ws.dpg = types.SimpleNamespace(
        set_value=lambda tag, v: values.__setitem__(tag, v),
        configure_item=lambda tag, **kw: configured.append((tag, kw)),
    )
    ws.payload = {
        "coverage_payload": {"global_coverage": 0.934},
        "trajectory_payload": {"measurement_station_count": 3, "valid": False},
    }
    studio_gui._StudioWorkspace._sync_diag_kpis(ws)
    assert values["kpi_coverage_value"] == "93%"
    assert values["kpi_stations_value"] == "3"
    assert values["kpi_gate_value"] == "未通过"
    gate_color = next(kw.get("color") for tag, kw in configured if tag == "kpi_gate_value")
    assert gate_color == studio_ui.PALETTE["error"]

    ws.payload["trajectory_payload"] = {"measurement_station_count": 3, "valid": True}
    configured.clear()
    studio_gui._StudioWorkspace._sync_diag_kpis(ws)
    assert values["kpi_gate_value"] == "通过"
    gate_color = next(kw.get("color") for tag, kw in configured if tag == "kpi_gate_value")
    assert gate_color == studio_ui.PALETTE["ok"]


def test_kpi_card_survives_non_numeric_coverage():
    ws = object.__new__(studio_gui._StudioWorkspace)
    values: dict = {}
    ws.dpg = types.SimpleNamespace(set_value=lambda tag, v: values.__setitem__(tag, v))
    ws.payload = {"coverage_payload": {"global_coverage": "—"}}
    studio_gui._StudioWorkspace._sync_diag_kpis(ws)
    assert values["kpi_coverage_value"] == "—"


def test_scan_evidence_lives_in_a_terminal_card():
    """扫描证据六行收进近黑终端卡（参考 RAPID 实验室块），标签不变。"""
    source = inspect.getsource(studio_gui._StudioWorkspace._build_diagnostic_tab)
    assert '"diag_terminal"' in source
    assert "studio_theme_terminal" in source
    for tag in (
        "diag_scan", "diag_scan_reason", "diag_scanner",
        "diag_heatmap", "diag_simulation", "diag_frame_evidence",
    ):
        assert f'"{tag}"' in source
    assert source.index("diag_terminal") < source.index("diag_frame_evidence")


def test_terminal_theme_is_registered():
    source = inspect.getsource(studio_gui._StudioWorkspace._bind_state_themes)
    assert "studio_theme_terminal" in source


# ---------------------------------------------------------------------------
# 第 3 轮：视口遥测条 + 时间戳事件
# ---------------------------------------------------------------------------
def test_telemetry_text_is_ascii_and_mono_safe():
    """遥测行必须纯 ASCII（mono 字体无汉字），TCP 缺失打印占位不说谎。"""
    line = studio_ui.telemetry_text([5462.0, -5.1, 2002.5], 2, 9, "mid")
    assert line == "TCP X:+5462.0 Y:-5.1 Z:+2002.5 mm | STN 3/9 | FID mid"
    line.encode("ascii")  # 非 ASCII 直接抛异常
    assert studio_ui.telemetry_text(None, -1, 0, "low") == (
        "TCP X:-- Y:-- Z:-- mm | STN -/- | FID low"
    )
    assert "STN 2/5" in studio_ui.telemetry_text([0.0, 0.0, 0.0], 1, 5, "high")


def test_scene_telemetry_shares_the_kinematics_source():
    """遥测 TCP 与示教器 TCP 同源（RobotKinematics.tcp_pose）。"""
    ws = object.__new__(studio_gui._StudioWorkspace)
    values: dict = {}
    ws.dpg = types.SimpleNamespace(set_value=lambda tag, v: values.__setitem__(tag, v))
    ws._has_item = lambda tag: tag == "scene_telemetry"
    ws.state = types.SimpleNamespace(
        joint_angles=[0.0] * 6,
        station_index=1,
        station_count=4,
        fidelity="mid",
    )

    class _Kin:
        dof = 6

        def tcp_pose(self, q):
            return {"position_mm": [100.0, -2.5, 300.25], "rpy_deg": [0.0, 0.0, 0.0]}

    ws._robot_kin = _Kin()
    studio_gui._StudioWorkspace._sync_scene_telemetry(ws)
    assert values["scene_telemetry"] == (
        "TCP X:+100.0 Y:-2.5 Z:+300.2 mm | STN 2/4 | FID mid"
    )
    # 无运动学 → 占位符，不是编造的坐标。
    ws._robot_kin = None
    studio_gui._StudioWorkspace._sync_scene_telemetry(ws)
    assert values["scene_telemetry"].startswith("TCP X:--")


def test_telemetry_row_is_built_above_the_render():
    source = inspect.getsource(studio_gui._StudioWorkspace._build_ui)
    assert '"scene_telemetry"' in source
    assert source.index('"scene_telemetry"') < source.index('"scene_image"')


def test_scene_chrome_constant_covers_the_telemetry_row():
    """回退常量须覆盖遥测行；实测路径会覆盖该值。"""
    assert 96 <= studio_layout.SCENE_CHROME_H < 120


def test_hint_change_is_stamped_with_wall_clock_time():
    """提示变化时盖章，未变化时不刷新（事件时间，不是帧时间）。"""
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._status_hint = ""
    studio_gui._StudioWorkspace._note_hint_change(ws, "08:00:01")
    assert ws._hint_seen == ""
    assert ws._hint_stamp == "08:00:01"
    studio_gui._StudioWorkspace._note_hint_change(ws, "08:00:02")
    assert ws._hint_stamp == "08:00:01"        # 同一条提示不重盖
    ws._status_hint = "已聚焦：工件"
    studio_gui._StudioWorkspace._note_hint_change(ws, "08:00:05")
    assert ws._hint_stamp == "08:00:05"


def test_hint_text_carries_the_event_timestamp():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._status_hint = "已聚焦：工件"
    ws._hint_stamp = "08:00:05"
    ws._status_row_compact = lambda: True
    text = studio_gui._StudioWorkspace._hint_text(ws)
    assert text.startswith("[08:00:05] 已聚焦：工件 · ")
    assert "F1 帮助" in text
