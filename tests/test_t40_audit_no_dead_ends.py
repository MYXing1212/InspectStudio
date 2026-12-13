# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T40 -- the audit's "no dead ends" contract (sections 1, 2.2, 2.3, 4, 6).

The 2026-12 audit is uncompromising about one thing: *every* red or empty
readout must carry the next move, and that move must be one click away.  A
checklist row that says "覆盖率 62% < 85%" without offering "重新规划" is blame;
a value of "—" cannot even be told apart from "not computable".

This file pins the three mechanisms that implement that rule:

* :data:`sim.studio_ui.GATE_ACTIONS` -- one fix per gate row, no row orphaned;
* ``_sync_gate`` / ``_sync_plan_card`` -- the fix link appears exactly while the
  value is missing, and the greyed export button says *what* is missing;
* the Windows drop bridge -- a dropped file becomes an import, and the card only
  promises the gesture when the bridge actually installed.

Everything runs headless against a recording double: no window, no OS hook.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import pytest

from sim import studio_file_drop, studio_gui, studio_layout, studio_state, studio_ui


class _Recorder:
    """Records the few DPG calls the sync paths make; nothing else answers."""

    def __init__(self) -> None:
        self.config: Dict[str, Dict[str, Any]] = {}
        self.values: Dict[str, Any] = {}
        self.themes: Dict[str, Any] = {}
        self.registered: set = set()

    # -- item lifecycle ---------------------------------------------------
    def register(self, *tags: str) -> "_Recorder":
        self.registered.update(tags)
        return self

    def does_item_exist(self, tag: str) -> bool:
        return not self.registered or tag in self.registered

    def configure_item(self, tag: str, **kwargs: Any) -> None:
        self.config.setdefault(tag, {}).update(kwargs)

    def set_value(self, tag: str, value: Any) -> None:
        self.values[tag] = value

    def bind_item_theme(self, tag: str, theme: Any) -> None:
        self.themes[tag] = theme

    def get_item_configuration(self, tag: str) -> Dict[str, Any]:
        return dict(self.config.get(tag, {}))


def _workspace(dpg: Optional[_Recorder] = None, *, with_part: bool = False) -> Any:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = dpg or _Recorder()
    ws.state = studio_state.StudioState()
    if with_part:
        ws.state.part_path = "E:/parts/demo.stl"
    ws.payload = {"export_gate": {"allowed": False}}
    ws._status_hint = ""
    ws._replans = 0
    ws._pending_part_path = None
    ws._geo = studio_layout.compute_geometry(3600, 1900, chrome_h=240)
    return ws


# ---------------------------------------------------------------------------
# Every gate row has a fix
# ---------------------------------------------------------------------------
def test_every_gate_row_offers_a_fix():
    ids = [entry[0] for entry in studio_ui.GATE_ITEMS]
    assert set(ids) == set(studio_ui.GATE_ACTIONS), (
        "a gate row without an action is blame, not guidance"
    )
    for ident, (label, command) in studio_ui.GATE_ACTIONS.items():
        assert label.strip(), f"{ident} needs a visible verb"
        assert command.strip(), f"{ident} needs a command to queue"


def test_gate_commands_are_part_of_the_queued_vocabulary():
    """Callbacks only queue; the pump knows every verb the checklist emits."""
    known_prefixes = ("step:", "rail:")
    known_commands = {"replan", "occlusion_view", "capture_tab", "diagnostics_toggle"}
    for _ident, (_label, command) in studio_ui.GATE_ACTIONS.items():
        assert command in known_commands or command.startswith(known_prefixes), (
            f"{command!r} would be silently dropped by _pump_commands"
        )


def test_gate_action_queues_instead_of_running():
    dpg = _Recorder()
    ws = _workspace(dpg)
    queued = []
    ws._queue_command = queued.append  # type: ignore[attr-defined]
    ws._on_gate_action(None, None, "coverage")
    ws._on_gate_action(None, None, "part")
    assert queued == ["replan", "step:import"]
    # Unknown rows are ignored rather than raising inside a DPG callback.
    ws._on_gate_action(None, None, "not_a_gate")


# ---------------------------------------------------------------------------
# The checklist: fix visible while red, gone when green
# ---------------------------------------------------------------------------
def _gate_recorder() -> _Recorder:
    dpg = _Recorder()
    tags = ["gate_summary", "gate_row_%s", "gate_act_%s", "export_gate_tip"]
    for ident, _label, _target in studio_ui.GATE_ITEMS:
        dpg.register(
            "gate_summary",
            f"gate_row_{ident}",
            f"gate_act_{ident}",
        )
    dpg.register("export_gate_tip", "btn_export_result")
    del tags
    return dpg


def test_failed_rows_show_their_fix_and_passed_rows_hide_it():
    dpg = _gate_recorder()
    ws = _workspace(dpg)
    ws._sync_gate()
    # Nothing imported, nothing planned: every row is red, so every fix is
    # offered and the tip names all five blockers.
    for ident, _label, _target in studio_ui.GATE_ITEMS:
        assert dpg.config[f"gate_act_{ident}"]["show"] is True
    summary = dpg.values["gate_summary"]
    assert summary.endswith(f"/{len(studio_ui.GATE_ITEMS)} 通过")
    assert not summary.startswith("5/")
    tip = dpg.values["export_gate_tip"]
    assert tip.startswith("缺：") and "工件已导入" in tip
    # A blocked gate must not look live.
    assert dpg.themes["btn_export_result"] == studio_gui._DISABLED_THEME


def test_passed_rows_take_their_fix_away():
    dpg = _gate_recorder()
    ws = _workspace(dpg, with_part=True)
    # The default target is 100%; the audit's example threshold is 85%, so the
    # 92% plan below is a pass only against a realistic target.
    ws.state.target_coverage = 0.85
    ws.payload = {
        "export_gate": {"allowed": True},
        "scanner_contract": {"calibration_status": "verified"},
        "coverage_payload": {"global_coverage": 0.92},
        "trajectory_payload": {"valid": True},
    }
    ws._occlusion_count = lambda: 0  # type: ignore[attr-defined]
    ws._sync_gate()
    for ident, _label, _target in studio_ui.GATE_ITEMS:
        assert dpg.config[f"gate_act_{ident}"]["show"] is False
    assert dpg.values["gate_summary"].startswith("5/")
    assert dpg.values["export_gate_tip"] == "全部检查通过后才可导出"
    # Allowed gate -> the disabled theme is released (0 means "no override").
    assert dpg.themes["btn_export_result"] == 0


# ---------------------------------------------------------------------------
# Empty plan values are guidance, never a bare em dash
# ---------------------------------------------------------------------------
def test_empty_plan_card_rows_offer_the_verb_that_fills_them():
    dpg = _Recorder().register(
        "plan_card_coverage", "plan_card_stations", "plan_card_traj",
        "plan_card_scan", "plan_card_replans",
        "guide_coverage", "guide_coverage_btn",
        "guide_stations", "guide_stations_btn",
        "guide_traj", "guide_traj_btn",
        "guide_scan", "guide_scan_btn",
    )
    ws = _workspace(dpg)
    ws._sync_plan_card()
    for tag, text in (
        ("plan_card_coverage", "尚未规划"),
        ("plan_card_stations", "站点未生成"),
        ("plan_card_traj", "未规划"),
        ("plan_card_scan", "未分析"),
    ):
        assert dpg.values[tag] == text
        assert "—" not in str(dpg.values[tag]), "a bare em dash says nothing"
    for tag in ("guide_coverage", "guide_stations", "guide_traj", "guide_scan"):
        assert dpg.config[tag]["show"] is True
    # No workpiece yet: the shortest fix is importing one, not capturing.
    assert dpg.config["guide_scan_btn"]["label"] == "需先导入工件 →"
    assert dpg.config["guide_scan_btn"]["user_data"] == "step:import"


def test_plan_card_rows_with_values_hide_their_guidance():
    dpg = _Recorder().register(
        "plan_card_coverage", "plan_card_stations", "plan_card_traj",
        "plan_card_scan", "plan_card_replans",
        "guide_coverage", "guide_coverage_btn",
        "guide_stations", "guide_stations_btn",
        "guide_traj", "guide_traj_btn",
        "guide_scan", "guide_scan_btn",
    )
    ws = _workspace(dpg, with_part=True)
    ws.state.station_count = 12
    ws.state.station_index = 0
    ws.payload = {
        "coverage_payload": {"global_coverage": 0.872},
        "trajectory_payload": {"valid": True},
    }

    class _Scan:
        available = True

        def summary(self) -> str:
            return "可扫描区域：71.2% 面积（采样 320/450）"

    ws._scan_result = _Scan()
    ws._sync_plan_card()
    for tag in ("guide_coverage", "guide_stations", "guide_traj", "guide_scan"):
        assert dpg.config[tag]["show"] is False
    assert dpg.values["plan_card_scan"] == "71.2% 面积（采样 320/450）"
    assert dpg.values["plan_card_stations"] == "1/12"


def test_guidance_jumps_are_queued_not_executed():
    dpg = _Recorder()
    ws = _workspace(dpg)
    queued = []
    ws._queue_command = queued.append  # type: ignore[attr-defined]
    ws._on_guide_click(None, None, "step:capture")
    assert queued == ["step:capture"]


# ---------------------------------------------------------------------------
# Hotkeys / menu labels (audit §1, §4)
# ---------------------------------------------------------------------------
def _hotkey_source() -> str:
    module = studio_gui.__file__
    with open(module, "r", encoding="utf-8") as handle:
        return handle.read()


def test_diagnostics_has_a_function_key_and_a_menu_entry():
    source = _hotkey_source()
    assert '("mvKey_F10", "diagnostics")' in source
    assert 'label="诊断面板（URDF / 运动学 / 界面）"' in source


def test_import_is_ctrl_o_everywhere_and_f7_is_gone():
    source = _hotkey_source()
    assert '"import_ctrl_o"' in source
    # F7 was retired by the audit: a file dialog belongs on Ctrl+O.
    assert 'shortcut="F7"' not in source
    assert "F7  导入工件" not in source


# ---------------------------------------------------------------------------
# Windows drop bridge (audit §6)
# ---------------------------------------------------------------------------
class _FakeShell32:
    def __init__(self, paths: list) -> None:
        self.paths = list(paths)
        self.finished: list = []

    def DragQueryFileW(self, _hdrop, index, buffer, size):
        if index == 0xFFFFFFFF:
            return len(self.paths)
        if buffer is None:
            return len(self.paths[index])
        path = self.paths[index]
        if size <= len(path):
            return 0
        buffer.value = path
        return len(path)

    def DragFinish(self, hdrop):
        self.finished.append(hdrop)


def test_win32_bindings_resolve_on_this_platform():
    """Pins *which* DLL each symbol lives in.

    ``DragAcceptFiles`` is exported by shell32, not user32; asking the wrong
    DLL raises only at the moment of the drop, i.e. after the user already
    dragged a file across the screen, so it must fail here instead.
    """
    import sys

    if not sys.platform.startswith("win"):
        pytest.skip("Win32 only")
    api = studio_file_drop._load_api()
    for name in ("DragAcceptFiles", "DragQueryFileW", "DragFinish"):
        assert getattr(api["shell32"], name) is not None
    assert api["user32"].CallWindowProcW is not None
    assert api["set_window_long"] is not None


def test_hdrop_paths_are_read_out_of_the_handle():
    shell32 = _FakeShell32([r"E:\parts\housing.stl", r"E:\parts\cage.STEP"])
    assert studio_file_drop.paths_from_hdrop(12, shell32) == [
        r"E:\parts\housing.stl",
        r"E:\parts\cage.STEP",
    ]


def test_hdrop_with_nothing_in_it_yields_no_paths():
    assert studio_file_drop.paths_from_hdrop(1, _FakeShell32([])) == []


def test_drop_bridge_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("INSPECT_STUDIO_NO_FILE_DROP", "1")
    assert studio_file_drop.supported() is False
    assert studio_file_drop.install("does-not-matter", lambda _p: None) is False
    monkeypatch.delenv("INSPECT_STUDIO_NO_FILE_DROP", raising=False)


def test_dropped_part_takes_the_file_dialog_path():
    dpg = _Recorder()
    ws = _workspace(dpg)
    ws._on_files_dropped([r"E:\parts\housing.stl"])
    # The pump owns the import: the drop only fills the same slot the file
    # dialog fills, so one code path loads B-rep and mesh alike.
    assert ws._pending_part_path == r"E:\parts\housing.stl"
    assert "housing.stl" in ws._status_hint


def test_dropped_file_with_the_wrong_extension_is_refused():
    dpg = _Recorder()
    ws = _workspace(dpg)
    ws._on_files_dropped([r"E:\notes\todo.txt"])
    assert ws._pending_part_path is None
    assert "STL" in ws._status_hint


def test_dropped_folder_or_empty_list_is_ignored():
    dpg = _Recorder()
    ws = _workspace(dpg)
    ws._on_files_dropped([])
    ws._on_files_dropped(None)
    assert ws._pending_part_path is None
    assert ws._status_hint == ""


def test_empty_state_copy_only_promises_a_drop_that_works(monkeypatch):
    dpg = _Recorder().register("empty_body", "tree_part_hint")
    ws = _workspace(dpg)

    def _no_bridge(_title, _callback):
        return False

    monkeypatch.setattr(
        studio_file_drop, "install", _no_bridge, raising=False
    )
    assert ws._install_file_drop("InspectStudio Studio") is False
    assert "拖到此处" not in str(dpg.values["empty_body"])
    assert "拖到此窗口" not in str(dpg.values["tree_part_hint"])

    def _bridge(_title, callback):
        assert callable(callback)
        return True

    monkeypatch.setattr(studio_file_drop, "install", _bridge, raising=False)
    assert ws._install_file_drop("InspectStudio Studio") is True
    assert "拖到此处" in str(dpg.values["empty_body"])
    assert "拖到此窗口" in str(dpg.values["tree_part_hint"])


def test_viewport_title_is_one_string_shared_with_the_bridge():
    # FindWindowW looks the window up by caption: two literals would drift.
    source = _hotkey_source()
    assert "STUDIO_VIEWPORT_TITLE = \"InspectStudio Studio\"" in source
    assert "title=STUDIO_VIEWPORT_TITLE" in source
