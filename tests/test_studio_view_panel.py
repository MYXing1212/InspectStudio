"""GUI wiring of the §10.6 view model: banner, export gate, timeline panel.

No window is created.  The DearPyGui module is replaced by a recorder that
supports the context-manager widget calls the panel uses, so every assertion is
about *what the pump writes*, not about pixels.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inspect_studio.studio_view_model import StudioViewModel  # noqa: E402
from sim import studio_gui, studio_layout, studio_state, studio_view  # noqa: E402


class _Ctx:
    def __init__(self, dpg: "_FakeDpg", tag: str = "") -> None:
        self.dpg = dpg
        self.tag = tag

    def __enter__(self) -> "_Ctx":
        if self.tag:
            self.dpg.items[self.tag] = {"kind": "container"}
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


class _FakeDpg:
    """Records widgets and values; enough of DearPyGui for the panel."""

    def __init__(self) -> None:
        self.items: dict = {}
        self.values: dict = {}
        self.config: dict = {}
        self.themes: dict = {}
        self.tabs: list = []

    # containers -------------------------------------------------------
    def group(self, **_kwargs):
        return _Ctx(self, str(_kwargs.get("tag", "")))

    def tab(self, **kwargs):
        self.tabs.append(kwargs.get("label", ""))
        return _Ctx(self, str(kwargs.get("tag", "")))

    # widgets ----------------------------------------------------------
    def add_text(self, _value="", **kwargs):
        self.items[str(kwargs.get("tag", ""))] = {"kind": "text"}
        return len(self.items)

    def add_button(self, _label="", **kwargs):
        self.items[str(kwargs.get("tag", ""))] = {"kind": "button"}
        return len(self.items)

    def add_slider_float(self, **kwargs):
        self.items[str(kwargs.get("tag", ""))] = {"kind": "slider"}
        self.values[str(kwargs.get("tag", ""))] = kwargs.get("default_value", 0.0)
        return len(self.items)

    def add_combo(self, **kwargs):
        self.items[str(kwargs.get("tag", ""))] = {"kind": "combo"}
        self.values[str(kwargs.get("tag", ""))] = kwargs.get("default_value")
        return len(self.items)

    def add_checkbox(self, **kwargs):
        self.items[str(kwargs.get("tag", ""))] = {"kind": "checkbox"}
        return len(self.items)

    # queries ----------------------------------------------------------
    def set_value(self, tag, value):
        self.values[str(tag)] = value

    def get_value(self, tag):
        return self.values.get(str(tag))

    def configure_item(self, tag, **kwargs):
        self.config.setdefault(str(tag), {}).update(kwargs)

    def bind_item_theme(self, tag, theme):
        self.themes[str(tag)] = theme

    def does_item_exist(self, tag):
        return str(tag) in self.items


def _payload(stations: int = 4, timing=None) -> dict:
    return {
        "coverage_payload": {
            "global_coverage": 0.9,
            "per_point_covered": [True] * stations,
            "backend": "cpu",
        },
        "trajectory_payload": {
            "waypoints": [{} for _ in range(stations)],
            "measurement_station_count": stations,
            "total_travel_mm": 300.0,
        },
        "motion_timing": dict(timing or {}),
    }


def _workspace(view_model: StudioViewModel, stations: int = 4) -> studio_gui._StudioWorkspace:
    workspace = object.__new__(studio_gui._StudioWorkspace)
    workspace.dpg = _FakeDpg()
    workspace._geo = studio_layout.compute_geometry(1600, 1000)
    workspace.state = studio_state.StudioState(station_count=stations, station_index=0)
    workspace.payload = _payload(stations)
    workspace._status_hint = ""
    workspace._capture_view_active = False
    workspace._apply_calls = []
    workspace._refresh_labels = lambda: None          # windows-only repaint
    workspace._apply = lambda action: workspace._apply_calls.append(dict(action))
    workspace._init_view_model(view_model)
    workspace._build_status_banner()
    workspace._build_simulation_tab()
    return workspace


def _seeded_view(**kwargs) -> StudioViewModel:
    view = StudioViewModel()
    view.seed_plan(_payload(**kwargs))
    return view


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------
def test_banner_and_panel_are_built_with_their_tags() -> None:
    workspace = _workspace(_seeded_view())
    dpg = workspace.dpg
    for tag in ("vm_banner", "btn_export", "vm_banner_detail"):
        assert tag in dpg.items
    for tag in (
        "sim_timeline", "btn_sim_play", "btn_sim_step", "btn_sim_stop",
        "combo_sim_speed", "combo_sim_view", "chk_sim_loop", "sim_readout",
    ):
        assert tag in dpg.items
    # The 2026-12-07 audit replaced the 仿真 tab with step ⑤'s task card.
    assert "step_body_export" in dpg.items
    # The export button starts greyed out: nothing was verified yet.
    assert dpg.themes.get("btn_export") == studio_gui._DISABLED_THEME


def test_callbacks_only_queue_actions() -> None:
    workspace = _workspace(_seeded_view())
    workspace._on_sim_play()
    workspace._on_sim_step()
    workspace._on_sim_speed(None, "2×")
    assert [(name, kwargs.get("command")) for name, kwargs in workspace._vm_pending] == [
        ("simulation", "toggle"),
        ("simulation", "step_forward"),
        ("simulation", "speed"),
    ]
    # Nothing was applied on the callback thread.
    assert workspace.view_model.simulation.playing is False


def test_seeking_takes_a_scrub_lease() -> None:
    workspace = _workspace(_seeded_view())
    before = time.monotonic()
    workspace._on_sim_seek(None, 0.5)
    assert workspace._vm_scrub_until > before
    assert workspace._vm_pending[0][1]["value"] == pytest.approx(0.5)


def test_export_click_on_a_blocked_gate_reports_the_reasons() -> None:
    workspace = _workspace(_seeded_view())
    workspace._on_export_clicked()
    assert "导出已阻止" in workspace._status_hint
    assert "PROOF_INCOMPLETE" in workspace._status_hint
    assert workspace._vm_pending[-1][0] == "export_attempt"


# ---------------------------------------------------------------------------
# pump
# ---------------------------------------------------------------------------
def test_pump_applies_the_queue_and_writes_the_banner() -> None:
    workspace = _workspace(_seeded_view())
    workspace._on_sim_play()
    workspace._pump_view_model()
    assert workspace.view_model.simulation.playing is True
    assert workspace.dpg.values["vm_banner"].startswith("规划状态：")
    # The label lives in the card's label column now; the value is bare.
    # Bare value: the label lives in the card's label column now.
    assert workspace.dpg.values["sim_time_basis"]
    assert "时间基准" not in workspace.dpg.values["sim_time_basis"]
    assert "站点" in workspace.dpg.values["sim_readout"]
    # Still blocked: a replay is not a simulation verdict.
    assert workspace.dpg.themes["btn_export"] == studio_gui._DISABLED_THEME
    assert workspace.dpg.values["sim_gate_reasons"].startswith("导出保持关闭")


def test_pump_marks_stale_after_a_ribbon_edit() -> None:
    workspace = _workspace(_seeded_view())
    workspace._apply = studio_gui._StudioWorkspace._apply.__get__(workspace)
    workspace._queue_previews = lambda: None
    workspace._sync_station_pose = lambda: None
    workspace._sync_kinematics = lambda *a, **k: None
    workspace._apply({"kind": "target_coverage", "value": 0.7})
    workspace._pump_view_model()
    assert workspace.view_model.to_dict()["state"] == "stale"
    assert "规划已失效" in workspace.dpg.values["vm_banner"]
    assert workspace.dpg.values["vm_banner_detail"].startswith("已改动：")


def test_a_display_only_change_never_invalidates_the_plan() -> None:
    workspace = _workspace(_seeded_view())
    workspace._queue_previews = lambda: None
    workspace._sync_station_pose = lambda: None
    workspace._sync_kinematics = lambda *a, **k: None
    for action in (
        {"kind": "layer", "name": "arm", "value": False},
        {"kind": "station", "value": 1},
        {"kind": "joint", "index": 0, "value": 0.1},
    ):
        workspace._apply(action)
    workspace._pump_view_model()
    assert workspace.view_model.to_dict()["dirty_domains"] == []
    assert "规划已失效" not in workspace.dpg.values["vm_banner"]


def test_cursor_change_jumps_to_the_absolute_station() -> None:
    view = _seeded_view(timing={"waypoint_times_s": [0.0, 1.0, 2.0, 3.0]})
    workspace = _workspace(view)
    view.dispatch("simulation", command="seek_fraction", value=0.7)
    workspace._pump_view_model()
    assert workspace._apply_calls[-1] == {"kind": "station_index", "value": 2}
    # A second pump with an unchanged cursor must not re-apply the pose.
    applied = len(workspace._apply_calls)
    workspace._pump_view_model()
    assert len(workspace._apply_calls) == applied


def test_slider_is_left_alone_while_the_operator_drags() -> None:
    workspace = _workspace(_seeded_view())
    workspace._pump_view_model()
    workspace.dpg.set_value("sim_timeline", 0.42)
    workspace._vm_scrub_until = time.monotonic() + 5.0
    workspace._pump_view_model()
    assert workspace.dpg.values["sim_timeline"] == pytest.approx(0.42)


def test_export_theme_flips_only_when_the_gate_allows_it() -> None:
    view = _seeded_view()
    workspace = _workspace(view)
    workspace.dpg.themes.clear()
    # Host override: the panel reads the gate the view model reports, not the
    # controller directly, so flipping the gate is enough to exercise the path.
    view._gate = lambda: {"allowed": True, "status": "allowed", "blocking_reasons": []}
    workspace._pump_view_model()
    assert workspace.dpg.themes.get("btn_export") != studio_gui._DISABLED_THEME
    workspace.dpg.themes.clear()
    view._gate = lambda: {
        "allowed": False, "status": "blocked", "blocking_reasons": ["SIM_NOT_PASSED"],
    }
    workspace._pump_view_model()
    assert workspace.dpg.themes["btn_export"] == studio_gui._DISABLED_THEME


def test_snapshot_carries_the_view_model() -> None:
    workspace = _workspace(_seeded_view())
    workspace.view_windows = {}
    workspace._replans = 0
    workspace.state.active_tab = "规划"
    data = workspace.snapshot()
    assert data["view_model"]["state"] == "plan_ready"
    assert data["view_model"]["export_enabled"] is False
    assert data["view_model"]["banner"]["severity"] in studio_view.BANNER_COLORS


def test_missing_view_model_keeps_the_workspace_quiet() -> None:
    workspace = _workspace(_seeded_view())
    workspace.view_model = None
    workspace._pump_view_model()                 # must not raise
    assert workspace.view_model_snapshot() is None
    workspace._on_export_clicked()
    assert "视图模型未接入" in workspace._status_hint


# ---------------------------------------------------------------------------
# real DearPyGui, no viewport: the widget calls themselves must be valid
# ---------------------------------------------------------------------------
def _real_payload(coverage: float, stations: int = 4) -> dict:
    return {
        "coverage_payload": {
            "global_coverage": coverage,
            "per_point_covered": [True] * stations,
            "backend": "cpu",
        },
        "trajectory_payload": {
            "waypoints": [{} for _ in range(stations)],
            "measurement_station_count": stations,
            "total_travel_mm": 320.0,
        },
        "motion_timing": {
            "waypoint_times_s": [float(index) for index in range(stations)],
            "total_duration_s": float(stations - 1),
        },
        "station_link_frames": [{} for _ in range(stations)],
        "station_joint_angles": [[0.0] * 6 for _ in range(stations)],
    }


def test_real_dpg_banner_and_timeline_round_trip() -> None:
    """Builds the workspace against the real DearPyGui, without a viewport.

    The fake-DPG tests above pin the logic; this one pins the *widget calls*
    (tags, labels, container scopes).  A group created outside a window, for
    example, is accepted by a fake and rejected by DearPyGui.
    """
    import dearpygui.dearpygui as dpg

    available, _reason = studio_gui.studio_available()
    if not available:
        pytest.skip("dearpygui/open3d unavailable")

    replacement = _real_payload(0.97, 5)
    dpg.create_context()
    try:
        workspace = studio_gui._StudioWorkspace(
            _real_payload(0.90), lambda _params: replacement, ""
        )
        workspace._geo = studio_layout.compute_geometry(1600, 1000)
        workspace._queue_previews = lambda: None
        workspace.pump()
        assert dpg.get_value("vm_banner").startswith("规划状态：")
        assert dpg.get_value("sim_time_basis") == "运动学时序（s）"
        assert "站点 1/4" in dpg.get_value("sim_readout")

        workspace._apply({"kind": "target_coverage", "value": 0.8})
        workspace.pump()
        assert "规划已失效" in dpg.get_value("vm_banner")
        assert "目标/覆盖要求" in dpg.get_value("vm_banner_detail")

        workspace._on_replan_clicked()
        workspace.pump()
        assert "规划已失效" not in dpg.get_value("vm_banner")
        hud = workspace.view_model.hud()
        assert hud["dirty_domains"] == []
        assert hud["timeline_cursor"]["frame_count"] == 5

        workspace._vm_queue_sim("seek_fraction", 0.6)
        workspace.pump()
        assert workspace.view_model.hud()["timeline_cursor"]["frame_index"] == 2
        assert workspace.state.station_index == 2
    finally:
        dpg.destroy_context()
