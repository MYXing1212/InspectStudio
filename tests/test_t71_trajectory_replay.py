# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T71 -- trajectory replay: sequential playback, position/speed controls,
and per-waypoint 3D surface highlight with an independent master switch.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sim import coverage_panel, scan_coverage, studio_gui, studio_state  # noqa: E402
from test_t17_studio_layout import _workspace  # noqa: E402
from test_t59_ui_redesign import _rich_workspace  # noqa: E402


# ---------------------------------------------------------------------------
# Pure helpers: palette and per-waypoint masks
# ---------------------------------------------------------------------------
def test_replay_vertex_colors_cyan_played_orange_current_neutral_rest():
    played = np.array([1.0, 1.0, 0.0, 0.0])
    current = np.array([0.0, 1.0, 1.0, 0.0])
    colors = scan_coverage.replay_vertex_colors(played, current)
    assert colors.shape == (4, 3)
    assert colors[0] == pytest.approx(scan_coverage.COLOR_PLAYED)
    # Overlap: the active waypoint's orange wins over the played cyan.
    assert colors[1] == pytest.approx(scan_coverage.COLOR_CURRENT)
    assert colors[2] == pytest.approx(scan_coverage.COLOR_CURRENT)
    assert colors[3] == pytest.approx(scan_coverage.COLOR_UNSCANNABLE)


def test_replay_vertex_colors_blend_partial_coverage_and_accept_booleans():
    played = np.array([0.5, False, True])
    current = np.array([0.0, True, False])
    colors = scan_coverage.replay_vertex_colors(played, current)
    half = (
        np.asarray(scan_coverage.COLOR_UNSCANNABLE) * 0.5
        + np.asarray(scan_coverage.COLOR_PLAYED) * 0.5
    )
    assert colors[0] == pytest.approx(half)
    assert colors[1] == pytest.approx(scan_coverage.COLOR_CURRENT)
    assert colors[2] == pytest.approx(scan_coverage.COLOR_PLAYED)
    with pytest.raises(ValueError):
        scan_coverage.replay_vertex_colors([1.0, 0.0], [1.0])
    # The two replay colours stay distinct from the live scan amber.
    assert scan_coverage.COLOR_PLAYED != scan_coverage.COLOR_SCANNABLE
    assert scan_coverage.COLOR_CURRENT != scan_coverage.COLOR_SCANNABLE


def test_coverage_panel_replay_masks_unions_played_and_isolates_current():
    model = coverage_panel.CoveragePanelModel()
    assert model.replay_masks(0) is None
    vertices = np.array(
        [
            [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0],
            [20.0, 0.0, 0.0], [30.0, 0.0, 0.0], [20.0, 10.0, 0.0],
        ],
        dtype=float,
    )
    triangles = np.array([[0, 1, 2], [3, 4, 5]], dtype=int)
    model.set_geometry(vertices, triangles)
    model.set_waypoints([np.eye(4), np.eye(4), np.eye(4)])
    assert model.replay_masks(0) is None, "no masks before coverage is evaluated"
    model.set_coverage(0, [1, 1, 1, 0, 0, 0])
    model.set_coverage(1, [0, 1, 0, 1, 0, 0])
    model.set_coverage(2, [1, 0, 0, 1, 1, 1])

    played, active = model.replay_masks(2)
    assert played.tolist() == [True, True, True, True, False, False]
    assert active.tolist() == [True, False, False, True, True, True]

    # A waypoint whose coverage is not evaluated yet still yields the union
    # of what has been played so far instead of failing.
    played_early, active_early = model.replay_masks(1)
    assert played_early.tolist() == [True, True, True, False, False, False]
    assert active_early.tolist() == [False, True, False, True, False, False]


# ---------------------------------------------------------------------------
# State action and serialisation
# ---------------------------------------------------------------------------
def test_state_replay_highlight_defaults_on_and_toggles_via_action():
    state = studio_state.StudioState()
    assert state.replay_highlight is True
    assert state.to_dict()["replay_highlight"] is True

    description = studio_state.apply_action(
        state, {"kind": "replay_highlight", "value": False}
    )
    assert state.replay_highlight is False
    assert description == "replay_highlight:off"
    assert state.to_dict()["replay_highlight"] is False

    description = studio_state.apply_action(state, {"kind": "replay_highlight"})
    assert state.replay_highlight is True
    assert description == "replay_highlight:on"


# ---------------------------------------------------------------------------
# Sequential playback, position jumps and speed control
# ---------------------------------------------------------------------------
def _station_workspace(count: int = 4, index: int = 0):
    ws = _workspace()
    ws.state.station_count = count
    ws.state.station_index = index
    ws._robot_kin = None
    return ws


def test_playback_advances_sequentially_and_stops_at_the_last_point():
    ws = _station_workspace(3, index=0)
    ws._toggle_playback()
    assert ws._playing is True
    assert ws.state.station_index == 0
    assert ws._status_hint == "回放中"

    ws._playback_step()
    assert ws.state.station_index == 1
    ws._playback_step()
    assert ws.state.station_index == 2

    ws._playback_step()
    assert ws._playing is False
    assert ws.state.station_index == 2, "playback must not wrap to the first point"
    assert "回放完成" in ws._status_hint


def test_play_from_the_tail_restarts_at_the_first_point():
    ws = _station_workspace(4, index=3)
    ws._toggle_playback()
    assert ws._playing is True
    assert ws.state.station_index == 0


def test_toggle_playback_without_stations_is_guarded():
    ws = _station_workspace(0, index=-1)
    ws._toggle_playback()
    assert ws._playing is False
    assert "无测量站点" in ws._status_hint


def test_position_controls_step_first_last_and_specific_point():
    ws = _station_workspace(5, index=0)
    ws._replay_step(1)
    assert ws.state.station_index == 1
    ws._replay_step(-1)
    assert ws.state.station_index == 0
    ws._replay_step(-1)
    assert ws.state.station_index == 0, "previous clamps at the head"

    ws._replay_last()
    assert ws.state.station_index == 4
    ws._replay_step(1)
    assert ws.state.station_index == 4, "next clamps at the tail"
    ws._replay_first()
    assert ws.state.station_index == 0

    ws._on_plan_station_change(None, "P04")
    assert ws.state.station_index == 3
    assert "P04/05" in ws._status_hint

    ws._replay_go(99)
    assert ws.state.station_index == 4
    ws._replay_step(-1)
    assert ws.state.station_index == 3


def test_position_controls_without_stations_report_the_reason():
    ws = _station_workspace(0, index=-1)
    ws._replay_step(1)
    assert "无测量站点" in ws._status_hint
    ws._replay_first()
    assert "无测量站点" in ws._status_hint


def test_speed_control_updates_state_and_clamps_to_slider_range():
    ws = _station_workspace(3, index=0)
    ws._on_plan_speed(None, 2.5)
    assert ws.state.playback_speed == pytest.approx(2.5)
    assert "2.50×" in ws._status_hint

    ws._on_plan_speed(None, 99.0)
    assert ws.state.playback_speed == pytest.approx(4.0)
    ws._on_plan_speed(None, 0.01)
    assert ws.state.playback_speed == pytest.approx(0.25)

    ws._on_plan_speed(None, "not-a-number")
    assert ws.state.playback_speed == pytest.approx(0.25)


def test_sim_tab_speed_combo_also_updates_playback_speed():
    ws = _workspace()
    ws._vm_queue_sim = lambda *_args, **_kwargs: None
    recorded = []
    ws._apply = lambda action: recorded.append(dict(action))
    ws._on_sim_speed(None, "2×")
    assert any(
        action.get("kind") == "playback_speed"
        and action.get("value") == pytest.approx(2.0)
        for action in recorded
    )


# ---------------------------------------------------------------------------
# Planning / view tab controls
# ---------------------------------------------------------------------------
def test_planning_tab_exposes_replay_controls_and_syncs_state():
    ws = _rich_workspace()
    ws.state.station_count = 5
    ws.state.station_index = 2
    ws.state.playback_speed = 1.5
    ws._build_planning_tab()
    for tag in (
        "btn_plan_play",
        "btn_plan_prev",
        "btn_plan_next",
        "btn_plan_first",
        "btn_plan_last",
        "combo_plan_station",
        "slider_plan_speed",
        "text_plan_speed",
        "replay_status",
    ):
        assert tag in ws.dpg.kwargs, tag
    slider = ws.dpg.kwargs["slider_plan_speed"]
    assert slider["min_value"] == pytest.approx(0.25)
    assert slider["max_value"] == pytest.approx(4.0)
    assert "×" in slider.get("format", "")

    ws._sync_replay_controls()
    assert ws.dpg.config["combo_plan_station"]["items"] == [
        "P01", "P02", "P03", "P04", "P05",
    ]
    assert ws.dpg.values["combo_plan_station"] == "P03"
    assert ws.dpg.values["slider_plan_speed"] == pytest.approx(1.5)
    assert "1.50×" in ws.dpg.values["text_plan_speed"]
    status = ws.dpg.values["replay_status"]
    assert "P03/05" in status and "已播放 2 点" in status

    # Zero stations degrades honestly instead of showing stale P01/P05 items.
    ws.state.station_count = 0
    ws.state.station_index = -1
    ws._sync_replay_controls()
    assert ws.dpg.config["combo_plan_station"]["items"] == ["（无测量站点）"]
    assert "尚无测量站点" in ws.dpg.values["replay_status"]


def test_view_tab_has_one_independent_replay_highlight_switch():
    ws = _rich_workspace()
    ws._build_view_tab()
    assert "chk_replay_highlight" in ws.dpg.callbacks
    assert "chk_replay_highlight" in ws.dpg.kwargs
    # The scene tree remains the single entry point for layer visibility.
    assert not any(
        str(tag).startswith("layer_chk_") for tag in ws.dpg.kwargs
    )
    callback, user_data = ws.dpg.callbacks["chk_replay_highlight"]
    assert user_data[0] == "replay_highlight"
    callback(None, None, user_data)
    assert ws.state.replay_highlight is False
    callback(None, None, user_data)
    assert ws.state.replay_highlight is True


# ---------------------------------------------------------------------------
# 3D replay highlight wiring
# ---------------------------------------------------------------------------
class _Mesh:
    def __init__(self) -> None:
        self.vertices = np.zeros((6, 3), dtype=float)
        self.vertex_colors = None


class _ScanStub:
    available = True

    def __init__(self, vertices, triangles) -> None:
        self._vertices = np.asarray(vertices, dtype=float)
        self._triangles = np.asarray(triangles, dtype=int)

    def display_mesh(self):
        return self._vertices, self._triangles

    def update(self, _matrix, *, depth_occlusion=False, force=False):
        return scan_coverage.ScanResult(
            coverage=np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
            ratio=0.5,
            covered=3,
            total=6,
            available=True,
        )


def _replay_workspace(station_index: int = 1, count: int = 3):
    ws = _workspace()
    ws.state.station_count = count
    ws.state.station_index = station_index
    ws._robot_kin = None
    model = coverage_panel.CoveragePanelModel()
    vertices = np.array(
        [
            [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0],
            [20.0, 0.0, 0.0], [30.0, 0.0, 0.0], [20.0, 10.0, 0.0],
        ],
        dtype=float,
    )
    triangles = np.array([[0, 1, 2], [3, 4, 5]], dtype=int)
    model.set_geometry(vertices, triangles)
    model.set_waypoints([np.eye(4) for _ in range(count)])
    model.set_coverage(0, [1, 1, 1, 0, 0, 0])
    model.set_coverage(1, [0, 0, 0, 1, 1, 1])
    model.set_coverage(2, [1, 0, 0, 0, 0, 1])
    ws._coverage_panel = model
    ws._scan = _ScanStub(vertices, triangles)
    ws._coverage_scan = _ScanStub(vertices, triangles)
    ws._scan_mesh = _Mesh()
    ws._scan_mesh_key = (6, 2)
    ws._scan_result = scan_coverage.ScanResult(
        coverage=np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
        ratio=0.5,
        covered=3,
        total=6,
        available=True,
    )
    ws.o3d = SimpleNamespace(
        utility=SimpleNamespace(Vector3dVector=lambda values: np.asarray(values))
    )
    ws._replay_highlight_dirty = True
    ws._replay_highlight_key = None
    return ws


def test_replay_colors_reflect_played_and_active_waypoints():
    ws = _replay_workspace(station_index=1)
    assert ws._replay_highlight_active() is True
    colors = ws._replay_colors(6)
    assert colors is not None and colors.shape == (6, 3)
    # Vertices 0-2 were measurable from played point P01 -> cyan.
    assert colors[0] == pytest.approx(scan_coverage.COLOR_PLAYED)
    # Vertices 3-5 are measurable from the active point P02 -> orange.
    assert colors[3] == pytest.approx(scan_coverage.COLOR_CURRENT)

    # Master switch off -> no replay colours at all.
    ws.state.replay_highlight = False
    assert ws._replay_highlight_active() is False
    assert ws._replay_colors(6) is None

    # A vertex count mismatch falls back instead of raising in Open3D.
    ws.state.replay_highlight = True
    assert ws._replay_colors(5) is None


def test_pump_replay_highlight_paints_mesh_and_master_switch_restores_live_scan():
    ws = _replay_workspace(station_index=1)
    assert ws._pump_replay_highlight() is True
    replay = np.asarray(ws._scan_mesh.vertex_colors)
    assert replay[0] == pytest.approx(scan_coverage.COLOR_PLAYED)
    assert replay[3] == pytest.approx(scan_coverage.COLOR_CURRENT)
    assert ws._scene_dirty is True

    # Unchanged state on the next tick does not repaint again.
    ws._scene_dirty = False
    assert ws._pump_replay_highlight() is False
    assert ws._scene_dirty is False

    # Turning the master switch off removes every replay colour and restores
    # the ordinary live scan colouring.
    ws.state.replay_highlight = False
    assert ws._pump_replay_highlight() is False
    live = np.asarray(ws._scan_mesh.vertex_colors)
    assert live == pytest.approx(
        scan_coverage.vertex_colors(ws._scan_result.coverage)
    )
    assert not np.allclose(live, replay)

    # Turning it back on repaints the replay highlight.
    ws.state.replay_highlight = True
    assert ws._pump_replay_highlight() is True
    assert np.asarray(ws._scan_mesh.vertex_colors) == pytest.approx(replay)


def test_replay_highlight_waits_for_masks_and_keeps_live_scan_colors():
    ws = _replay_workspace(station_index=1)
    ws._coverage_panel = coverage_panel.CoveragePanelModel()
    ws._coverage_panel.set_geometry(
        np.zeros((6, 3)), np.array([[0, 1, 2], [3, 4, 5]], dtype=int)
    )
    assert ws._replay_colors(6) is None
    assert ws._pump_replay_highlight() is False
    live = np.asarray(ws._scan_mesh.vertex_colors)
    assert live == pytest.approx(
        scan_coverage.vertex_colors(ws._scan_result.coverage)
    )


def test_reason_coloring_takes_precedence_over_replay_highlight():
    ws = _replay_workspace(station_index=1)
    ws.state.scan_reason_colors = True
    assert ws._refresh_replay_highlight() is False


def test_history_mode_still_evaluates_all_played_waypoints_for_highlight():
    ws = _replay_workspace(station_index=2)
    ws._coverage_mode = "history"
    ws._coverage_history_index = 0
    ws._coverage_panel = coverage_panel.CoveragePanelModel()
    ws._coverage_panel.set_geometry(
        np.zeros((6, 3)), np.array([[0, 1, 2], [3, 4, 5]], dtype=int)
    )
    ws._coverage_panel.set_waypoints([np.eye(4) for _ in range(3)])
    ws._coverage_waypoints_stale = False
    ws._coverage_panel_dirty = False
    ws._coverage_last_ui = None
    ws._sync_coverage_controls = lambda: None
    ws._render_coverage_panel = lambda: None
    ws._sync_coverage_waypoints = lambda: None
    for _ in range(3):
        ws._pump_coverage_panel()
    assert set(ws._coverage_panel._coverage) == {0, 1, 2}
    # With replay highlight off, history mode keeps evaluating only the
    # history point as before.
    ws.state.replay_highlight = False
    model = coverage_panel.CoveragePanelModel()
    model.set_geometry(
        np.zeros((6, 3)), np.array([[0, 1, 2], [3, 4, 5]], dtype=int)
    )
    model.set_waypoints([np.eye(4) for _ in range(3)])
    ws._coverage_panel = model
    ws._pump_coverage_panel()
    assert set(model._coverage) == {0}


# ---------------------------------------------------------------------------
# Configurable highlight colours and opacity
# ---------------------------------------------------------------------------
def test_replay_vertex_colors_custom_colors_and_opacity():
    played = np.array([1.0, 1.0])
    current = np.array([0.0, 1.0])
    base = np.asarray(scan_coverage.COLOR_UNSCANNABLE)
    colors = scan_coverage.replay_vertex_colors(
        played,
        current,
        played_color=(1.0, 0.0, 0.0),
        current_color=(0.0, 1.0, 0.0),
        opacity=0.5,
    )
    assert colors[0] == pytest.approx(base * 0.5 + np.array([1.0, 0.0, 0.0]) * 0.5)
    # Overlap still resolves to the active waypoint, now semi-transparent.
    assert colors[1] == pytest.approx(base * 0.5 + np.array([0.0, 1.0, 0.0]) * 0.5)

    # Zero opacity hides every highlight; >1 saturates at fully opaque.
    hidden = scan_coverage.replay_vertex_colors(played, current, opacity=0.0)
    assert hidden == pytest.approx(np.tile(base, (2, 1)))
    solid = scan_coverage.replay_vertex_colors(
        played, current, current_color=(0.0, 1.0, 0.0), opacity=2.0
    )
    assert solid[1] == pytest.approx([0.0, 1.0, 0.0])


def test_state_replay_appearance_actions_normalise_colors_and_opacity():
    state = studio_state.StudioState()
    assert state.replay_played_color == pytest.approx(scan_coverage.COLOR_PLAYED)
    assert state.replay_current_color == pytest.approx(scan_coverage.COLOR_CURRENT)
    assert state.replay_opacity == pytest.approx(1.0)

    description = studio_state.apply_action(
        state, {"kind": "replay_played_color", "value": [255, 0, 128, 255]}
    )
    assert state.replay_played_color == pytest.approx((1.0, 0.0, 128 / 255.0))
    assert description.startswith("replay_played_color:#")

    description = studio_state.apply_action(
        state, {"kind": "replay_current_color", "value": "#00ff00"}
    )
    assert state.replay_current_color == pytest.approx((0.0, 1.0, 0.0))
    assert description == "replay_current_color:#00ff00"

    # Normalised floats are accepted; malformed values keep the old colour.
    studio_state.apply_action(
        state, {"kind": "replay_current_color", "value": [0.2, 0.4, 0.6]}
    )
    assert state.replay_current_color == pytest.approx((0.2, 0.4, 0.6))
    studio_state.apply_action(
        state, {"kind": "replay_current_color", "value": "not-a-colour"}
    )
    assert state.replay_current_color == pytest.approx((0.2, 0.4, 0.6))
    studio_state.apply_action(
        state, {"kind": "replay_current_color", "value": [1.0, 2.0]}
    )
    assert state.replay_current_color == pytest.approx((0.2, 0.4, 0.6))

    studio_state.apply_action(state, {"kind": "replay_opacity", "value": 0.35})
    assert state.replay_opacity == pytest.approx(0.35)
    studio_state.apply_action(state, {"kind": "replay_opacity", "value": 5.0})
    assert state.replay_opacity == pytest.approx(1.0)
    studio_state.apply_action(state, {"kind": "replay_opacity", "value": -2.0})
    assert state.replay_opacity == pytest.approx(0.0)
    studio_state.apply_action(state, {"kind": "replay_opacity", "value": "bad"})
    assert state.replay_opacity == pytest.approx(0.0)

    snapshot = state.to_dict()
    assert snapshot["replay_played_color"] == pytest.approx([1.0, 0.0, 128 / 255.0])
    assert snapshot["replay_current_color"] == pytest.approx([0.2, 0.4, 0.6])
    assert snapshot["replay_opacity"] == pytest.approx(0.0)


def test_replay_colors_opacity_flow_into_mesh_and_repaint_on_change():
    ws = _replay_workspace(station_index=1)
    ws.state.replay_played_color = (1.0, 0.0, 0.0)
    ws.state.replay_current_color = (0.0, 1.0, 0.0)
    ws.state.replay_opacity = 0.5
    assert ws._pump_replay_highlight() is True
    base = np.asarray(scan_coverage.COLOR_UNSCANNABLE)
    mesh_colors = np.asarray(ws._scan_mesh.vertex_colors)
    assert mesh_colors[0] == pytest.approx(base * 0.5 + np.array([1.0, 0.0, 0.0]) * 0.5)
    assert mesh_colors[3] == pytest.approx(base * 0.5 + np.array([0.0, 1.0, 0.0]) * 0.5)

    # A colour change marks the highlight dirty and repaints on the next pump.
    ws._apply({"kind": "replay_current_color", "value": [0, 0, 255, 255]})
    assert ws._replay_highlight_dirty is True
    assert ws._pump_replay_highlight() is True
    updated = np.asarray(ws._scan_mesh.vertex_colors)
    assert updated[3] == pytest.approx(base * 0.5 + np.array([0.0, 0.0, 1.0]) * 0.5)

    # Opacity 0 returns the whole workpiece to the neutral base tone.
    ws._on_replay_opacity(None, 0.0)
    assert ws.state.replay_opacity == pytest.approx(0.0)
    assert ws._pump_replay_highlight() is True
    hidden = np.asarray(ws._scan_mesh.vertex_colors)
    assert hidden == pytest.approx(np.tile(base, (6, 1)))

    # Changing only the state (e.g. restored snapshot) still invalidates the
    # cached key and repaints without an explicit dirty flag.
    ws.state.replay_opacity = 1.0
    ws._replay_highlight_dirty = False
    assert ws._pump_replay_highlight() is True
    assert np.asarray(ws._scan_mesh.vertex_colors)[3] == pytest.approx(
        [0.0, 0.0, 1.0]
    )


def test_view_tab_replay_color_pickers_and_opacity_slider_wire_actions():
    ws = _rich_workspace()
    ws.dpg.add_color_picker = lambda *a, **kw: ws.dpg._record(kw)
    ws._build_view_tab()
    for tag in ("picker_replay_played", "picker_replay_current", "slider_replay_opacity"):
        assert tag in ws.dpg.kwargs, tag
    played_picker = ws.dpg.kwargs["picker_replay_played"]
    assert played_picker["default_value"] == [13, 184, 230, 255]
    assert played_picker["no_alpha"] is True
    current_picker = ws.dpg.kwargs["picker_replay_current"]
    assert current_picker["default_value"] == [255, 122, 15, 255]
    slider = ws.dpg.kwargs["slider_replay_opacity"]
    assert slider["min_value"] == pytest.approx(0.0)
    assert slider["max_value"] == pytest.approx(1.0)
    assert slider["default_value"] == pytest.approx(1.0)
    assert "text_replay_opacity" in ws.dpg.kwargs

    # Colour picker callback emits 0..255 RGBA -> state stores 0..1 RGB.
    played_picker["callback"](None, [0, 128, 255, 255])
    assert ws.state.replay_played_color == pytest.approx((0.0, 128 / 255.0, 1.0))
    assert "已播放高亮颜色已更新" in ws._status_hint
    assert ws.dpg.values["picker_replay_played"] == [0, 128, 255, 255]

    current_picker["callback"](None, [16, 32, 64, 255])
    assert ws.state.replay_current_color == pytest.approx((16 / 255.0, 32 / 255.0, 64 / 255.0))

    slider["callback"](None, 0.4)
    assert ws.state.replay_opacity == pytest.approx(0.4)
    assert ws.dpg.values["slider_replay_opacity"] == pytest.approx(0.4)
    assert "0.40" in ws.dpg.values["text_replay_opacity"]


def test_view_tab_replay_color_falls_back_to_hex_input_without_picker():
    ws = _rich_workspace()  # _TagDpg has no add_color_picker
    ws._build_view_tab()
    assert "picker_replay_played" in ws.dpg.kwargs
    played_field = ws.dpg.kwargs["picker_replay_played"]
    assert str(played_field["default_value"]).startswith("#")
    assert played_field["callback"] is not None
    played_field["callback"](None, "#112233")
    assert ws.state.replay_played_color == pytest.approx(
        (17 / 255.0, 34 / 255.0, 51 / 255.0)
    )
    assert ws.dpg.values["picker_replay_played"] == "#112233"


def test_sync_replay_controls_pushes_colours_and_opacity_to_view_tab():
    ws = _rich_workspace()
    ws.dpg.add_color_picker = lambda *a, **kw: ws.dpg._record(kw)
    ws._build_view_tab()
    ws.state.replay_played_color = (1.0, 0.0, 0.0)
    ws.state.replay_current_color = (0.0, 0.0, 1.0)
    ws.state.replay_opacity = 0.25
    ws._sync_replay_controls()
    assert ws.dpg.values["picker_replay_played"] == [255, 0, 0, 255]
    assert ws.dpg.values["picker_replay_current"] == [0, 0, 255, 255]
    assert ws.dpg.values["slider_replay_opacity"] == pytest.approx(0.25)
    assert "0.25" in ws.dpg.values["text_replay_opacity"]


def test_display_overlay_uses_geometric_profile_so_mid_projector_gate_never_blanks(
    monkeypatch: pytest.MonkeyPatch,
):
    """Default ``mid`` projector-baseline gate must not blank the replay mask.

    Built from the shipped Studio configs and a tilted closed slab.  Display
    coverage must evaluate with the geometric (low-tier) profile once instead
    of the strict mid profile, on the *refined* display mesh, so the playback
    highlight paints the measurable surface even where the projector-baseline
    gate would reject every vertex (as it does on the default door).
    """
    inspect_core = pytest.importorskip("inspect_core")
    root = Path(__file__).resolve().parents[1]
    sensors = (root / "configs" / "studio" / "sensors.json").read_text(
        encoding="utf-8-sig"
    )
    fidelity = (root / "configs" / "studio" / "fidelity.json").read_text(
        encoding="utf-8-sig"
    )
    normal = np.array([-0.6, 0.0, -0.8], dtype=float)
    normal /= np.linalg.norm(normal)
    tangent_u = np.array([0.0, 1.0, 0.0], dtype=float)
    tangent_v = np.cross(normal, tangent_u)
    centre = np.array([0.0, 0.0, 490.0], dtype=float)
    corners = [
        centre + a * 100.0 * tangent_u + b * 100.0 * tangent_v + t * normal
        for t in (0.0, -12.0)
        for a in (-1.0, 1.0)
        for b in (-1.0, 1.0)
    ]
    vertices = np.asarray(corners, dtype=float)
    quads = [
        (0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
        (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3),
    ]
    triangles = []
    slab_centre = vertices.mean(axis=0)
    for a, b, c, d in quads:
        for tri in ((a, b, c), (b, d, c)):
            p0, p1, p2 = vertices[list(tri)]
            face_normal = np.cross(p1 - p0, p2 - p0)
            if float(np.dot(face_normal, (p0 + p1 + p2) / 3.0 - slab_centre)) < 0:
                tri = (tri[0], tri[2], tri[1])
            triangles.append(tri)
    triangles = np.asarray(triangles, dtype=int)

    overlay = scan_coverage.ScanOverlay(sensors, fidelity, "mid")
    overlay.set_geometry(vertices, triangles)
    assert overlay._build_kernel_objects()
    display_vertices, display_triangles = overlay.display_mesh()
    assert len(display_vertices) > len(vertices), "display mesh must be refined"
    assert len(display_triangles) > len(triangles)
    assert inspect_core is not None

    real_evaluate = scan_coverage.evaluate_coverage
    seen_profiles = []

    def evaluate_spy(probes, sv, st, sensor, pose, profile, **kwargs):
        seen_profiles.append(profile)
        return real_evaluate(probes, sv, st, sensor, pose, profile, **kwargs)

    monkeypatch.setattr(scan_coverage, "evaluate_coverage", evaluate_spy)
    result = overlay.update(np.eye(4))
    assert len(seen_profiles) == 1, "display must not pay for a strict pass first"
    assert seen_profiles[0] is not overlay._profile
    assert seen_profiles[0] is overlay._resolve_geometric_profile()
    assert result.available is True
    assert result.covered > 0
    assert result.coverage.shape == (len(display_vertices),)
    assert result.reason_codes is not None
    assert result.reason_codes.shape == (len(display_vertices),)
    assert "几何可见覆盖" in result.detail
    assert overlay.update(np.eye(4)) is result, "fallback result must be cached"
