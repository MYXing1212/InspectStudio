# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T55 -- the pose-score HUD: always visible, throttled, never one frame stale.

The panel is the only place the operator learns *why* a pose is bad, so the
things pinned here are the failure modes that would make it lie:

* the headline and the five dimensions exist with no interaction, and the
  evidence/alert tier is hidden until asked for;
* every value written on the plate comes from a snapshot, so a row can never
  show a number the probes did not measure;
* the 10 Hz cadence is a *throttle*, not a filter -- a pose change flagged by
  ``_apply`` is scored on the next tick even if the interval has not elapsed;
* an alert's 「定位」 jumps to the joint / station behind it, and the timeline
  strip's click jumps to the station under the cursor.
"""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

from sim import pose_probe, pose_score, score_heatmap, studio_gui, studio_state, studio_ui


class _ScoreDpg:
    """Enough DearPyGui to build and write the HUD, and to record the result."""

    mvAll = "mvAll"
    mvProgressBar = "mvProgressBar"
    mvThemeCol_PlotHistogram = "col_plot_histogram"
    mvThemeCol_FrameBg = "col_frame_bg"
    mvThemeCol_Text = "col_text"

    def __init__(self) -> None:
        self.items: Dict[str, Dict[str, Any]] = {}
        self.values: Dict[str, Any] = {}
        self.config: Dict[str, Dict[str, Any]] = {}
        self.themes: Dict[str, Any] = {}
        self.fonts: Dict[Any, str] = {}
        self.callbacks: Dict[str, Any] = {}
        self.positions: Dict[str, List[float]] = {}
        self.rects: Dict[str, Any] = {"scene_image": (1200, 700)}

    # containers -------------------------------------------------------
    @contextmanager
    def _ctx(self, _kind: str, **kwargs: Any):
        tag = str(kwargs.get("tag", ""))
        if tag:
            entry = {"kind": _kind}
            entry.update(kwargs)
            self.items[tag] = entry
        yield

    def child_window(self, **kwargs: Any):
        return self._ctx("container", **kwargs)

    def group(self, **kwargs: Any):
        return self._ctx("container", **kwargs)

    def tab(self, **kwargs: Any):
        return self._ctx("container", **kwargs)

    @contextmanager
    def tooltip(self, _item: Any = None):
        yield

    # widgets ----------------------------------------------------------
    def add_text(self, value: Any = "", **kwargs: Any):
        tag = str(kwargs.get("tag", ""))
        self.items[tag] = {"kind": "text"}
        self.values[tag] = value
        return len(self.items)

    def add_button(self, label: Any = "", **kwargs: Any):
        tag = str(kwargs.get("tag", ""))
        self.items[tag] = {"kind": "button"}
        self.values[tag] = label
        self.callbacks[tag] = (kwargs.get("callback"), kwargs.get("user_data"))
        return len(self.items)

    def add_spacer(self, *_args: Any, **_kwargs: Any):
        return 0

    def add_progress_bar(self, **kwargs: Any):
        tag = str(kwargs.get("tag", ""))
        self.items[tag] = {"kind": "bar"}
        self.values[tag] = kwargs.get("default_value", 0.0)
        return len(self.items)

    def add_image_button(self, _texture: Any, **kwargs: Any):
        tag = str(kwargs.get("tag", ""))
        self.items[tag] = {"kind": "image_button"}
        self.callbacks[tag] = (kwargs.get("callback"), kwargs.get("user_data"))
        return len(self.items)

    # queries ----------------------------------------------------------
    def set_value(self, tag: Any, value: Any):
        self.values[str(tag)] = value

    def get_value(self, tag: Any):
        return self.values.get(str(tag))

    def configure_item(self, tag: Any, **kwargs: Any):
        self.config.setdefault(str(tag), {}).update(kwargs)

    def get_item_configuration(self, tag: Any):
        return dict(self.config.get(str(tag), {}))

    def bind_item_theme(self, item: Any, theme: Any):
        self.themes[str(item)] = theme

    def bind_item_font(self, item: Any, font: Any):
        self.fonts[str(item)] = str(font)

    def does_item_exist(self, tag: Any):
        return str(tag) in self.items

    def get_item_pos(self, tag: Any):
        return self.positions.get(str(tag), (0, 0))

    def get_item_rect_size(self, tag: Any):
        # A real DPG build reports (0, 0) for an item that has not been laid
        # out yet; returning a plausible rect for everything would let the
        # card's measured-height pass "measure" the whole canvas as one row.
        return self.rects.get(str(tag), (0, 0))


class _StubEngine:
    """Records what the panel asked for and replays a fixed snapshot."""

    def __init__(self, snapshot: Optional[pose_score.PoseStateSnapshot] = None) -> None:
        self.config = pose_score.load_config()
        self.history = pose_score.ScoreHistory(capacity=8)
        self.snapshot = snapshot
        self.observed: List[Any] = []
        self.configured = 0
        self.last_reports: Dict[str, Any] = {}
        self.continuity = pose_probe.ContinuityProbe()
        self.last: Optional[pose_score.PoseStateSnapshot] = None

    def configure_scene(self, *_args: Any, **_kwargs: Any) -> bool:
        self.configured += 1
        return True

    def observe(self, inputs: Any) -> pose_score.PoseStateSnapshot:
        self.observed.append(inputs)
        self.last = self.snapshot
        return self.snapshot  # type: ignore[return-value]

    def overlap_for(self, _masks: Any, _index: int) -> float:
        return 0.0

    def series_of(self, _payload: Any) -> Optional[List[Any]]:
        return None


def _workspace(snapshot: Optional[pose_score.PoseStateSnapshot] = None) -> Any:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _ScoreDpg()
    ws.state = studio_state.StudioState()
    ws.payload = {}
    ws._status_hint = ""
    ws._scene_dirty = False
    ws._layout_dirty = False
    ws._pending_commands = []
    ws._score_engine = _StubEngine(snapshot)
    ws._score_snapshot = None
    ws._score_last_tick = 0.0
    ws._score_final_dirty = False
    ws._score_last_error = ""
    ws._score_geom_key = None
    ws._score_masks = {}
    ws._score_alerts = []
    ws._score_open = False
    ws._hud_extra_h = 0
    ws._center = np.zeros(3)
    ws._center_home = np.zeros(3)
    ws._distance = 2000.0
    ws._scan_result = None
    ws._interact_until = 0.0
    ws._pose_drag_until = 0.0
    ws._params_dirty = False
    ws._timeline_frame = None
    # Stubs for the chains a pose action normally drives; this file tests the
    # score wiring, and those chains have their own tests.
    ws._sync_kinematics = lambda **_k: None
    ws._queue_previews = lambda: None
    ws._mark_interacting = lambda: None
    ws._sync_station_pose = lambda: None
    ws._sync_tree_checks = lambda: None
    ws._paint_preview = lambda *_a, **_k: None
    ws._refresh_labels = lambda: None
    return ws


def _snapshot(
    *,
    collision: float = 42.0,
    tracker: float = 78.0,
    coverage: float = 91.0,
    smoothness: float = 95.0,
    continuity: float = 88.0,
    blocked: bool = True,
    station_index: int = 2,
    alerts: Optional[List[Any]] = None,
) -> pose_score.PoseStateSnapshot:
    config = pose_score.load_config()
    subs = {
        "collision": pose_score.SubScore(
            key="collision", label="碰撞", score=collision, weight=0.35,
            tone=studio_ui.score_tone(collision, blocked), blocked=blocked,
        ),
        "tracker": pose_score.SubScore(
            key="tracker", label="Tracker 标志点", score=tracker, weight=0.20,
            tone=studio_ui.score_tone(tracker),
        ),
        "coverage": pose_score.SubScore(
            key="coverage", label="有效覆盖", score=coverage, weight=0.30,
            tone=studio_ui.score_tone(coverage),
        ),
        "smoothness": pose_score.SubScore(
            key="smoothness", label="姿态平顺", score=smoothness, weight=0.13,
            tone=studio_ui.score_tone(smoothness),
        ),
        "continuity": pose_score.SubScore(
            key="continuity", label="姿态连贯", score=continuity, weight=0.15,
            tone=studio_ui.score_tone(continuity),
        ),
    }
    if alerts is None:
        alerts = [
            pose_score.Alert(
                severity="error",
                code="collision_blocked",
                title="碰撞：机械臂与场景几何相交",
                detail="抬起该关节",
                dimension="collision",
                locate={"kind": "collision"},
            ),
            pose_score.Alert(
                severity="warn",
                code="tracker_low",
                title="Tracker 标志点：匹配率 78%",
                detail="把球笼转回共同视野",
                dimension="tracker",
                locate={"kind": "marker"},
            ),
        ]
    snapshot = pose_score.combine(
        [subs[key] for key in pose_score.DIMENSIONS],
        config,
        timestamp=1.0,
        joint_angles=[0.0] * 6,
        station_index=station_index,
        sequence=7,
        tracker_markers=16,
    )
    snapshot.alerts = list(alerts)
    return snapshot


def _invoke(callback: Any, user_data: Any = None, app_data: Any = None) -> None:
    params = len(inspect.signature(callback).parameters)
    callback(*("sender", app_data, user_data, None)[:params])


# ---------------------------------------------------------------------------
# The plate exists, and the default tier already shows the five dimensions
# ---------------------------------------------------------------------------
def test_hud_is_built_always_on_with_the_five_dimension_rows():
    ws = _workspace()
    ws._build_score_hud(None)
    dpg = ws.dpg
    assert "score_hud" in dpg.items
    for tag in ("score_total_text", "score_grade_text", "btn_score_toggle", "score_blocker"):
        assert tag in dpg.items, f"{tag} must exist on the very first frame"
    for key in pose_score.DIMENSIONS:
        for prefix in ("score_row_", "score_dot_", "score_bar_", "score_val_"):
            assert f"{prefix}{key}" in dpg.items
    # The evidence / alert tier starts hidden: the total and the five bars are
    # the default view, everything else is one click away.
    assert dpg.items["score_body"]["show"] is False, "the detail tier starts closed"
    assert dpg.themes["score_hud"] == "studio_theme_glass"


def test_toggle_flips_the_tier_and_the_height_follows():
    ws = _workspace()
    ws._build_score_hud(None)
    assert ws._score_hud_height() == studio_ui.SCORE_HUD_COLLAPSED_H
    _invoke(ws.dpg.callbacks["btn_score_toggle"][0])
    assert ws._score_open is True
    assert ws._layout_dirty is True
    assert ws._score_hud_height() == studio_ui.SCORE_HUD_EXPANDED_H
    _invoke(ws.dpg.callbacks["btn_score_toggle"][0])
    assert ws._score_open is False
    assert ws._score_final_dirty is True, "closing must not leave a stale plate"


def test_the_card_grows_to_the_measured_rows_instead_of_a_summed_budget():
    # The live card lays rows out at a 39 px pitch with a 32 px row height --
    # not the 20 px the first constants assumed, which cut rows three and four
    # off the bottom.  The last row's real rect decides the height.  With the
    # fifth (smoothness) row the continuity row starts 39 px lower.  The head
    # lays out at 52 px (display-tier headline), so the continuity row sits at
    # 8 + 52 + 7 + 4*39 = 223.
    ws = _workspace()
    ws._build_score_hud(None)
    ws.dpg.positions["score_row_continuity"] = [10, 223]
    ws.dpg.rects["score_row_continuity"] = (197, 32)
    measured = ws._score_hud_height()
    assert measured == 223 + 32 + studio_ui.SCORE_HUD_PAD
    # The seed constant and the live measurement must agree: the constant *is*
    # the measurement (the first guess, 46 + 4x20 + 10 = 136, cut the last two
    # rows off a card whose last row ends at 216).
    assert measured == studio_ui.SCORE_HUD_COLLAPSED_H
    assert measured >= 223 + 32, "the fifth row must be inside the card"
    # A measured height sticks even if the next frame reports nothing.
    ws.dpg.rects["score_row_continuity"] = (0, 0)
    assert ws._score_hud_height() == measured
    # The collapsed budget itself counts five rows on the measured pitch.
    assert studio_ui.SCORE_HUD_COLLAPSED_H == (
        studio_ui.SCORE_HUD_PAD + studio_ui.SCORE_HUD_HEAD_H
        + 5 * studio_ui.SCORE_HUD_ROW_H + studio_ui.SCORE_HUD_PAD
    )


def test_the_expanded_card_is_capped_to_the_canvas_and_scrolls():
    ws = _workspace()
    ws._build_score_hud(None)
    assert ws.dpg.items["score_hud"]["no_scrollbar"] is False, (
        "the expanded tier is taller than a 1080p canvas: it must scroll"
    )
    ws._score_open = True
    ws.dpg.positions["score_body"] = [10, 223]
    ws.dpg.rects["score_body"] = (283, 422)
    ws.dpg.positions["scene_image"] = [0, 43]
    ws.dpg.rects["scene_image"] = (900, 520)
    geo = studio_gui.studio_layout.compute_geometry(1920, 1080)
    ws._sync_score_hud(geo)
    config = ws.dpg.config["score_hud"]
    assert config["height"] == 520 - 2 * 14, "never taller than the picture"
    assert config["height"] < studio_ui.SCORE_HUD_EXPANDED_H


def test_expanded_tier_keeps_the_headlines_in_place():
    # The head and the rows are *outside* the toggled group, so opening the
    # detail moves nothing the operator is already reading.
    source = inspect.getsource(studio_gui._StudioWorkspace._build_score_hud)
    head = source.index('tag="score_head"')
    body = source.index('tag="score_body"')
    rows = source.index('tag=f"score_row_{key}"')
    assert head < rows < body


# ---------------------------------------------------------------------------
# Writing a snapshot
# ---------------------------------------------------------------------------
def test_snapshot_values_land_on_the_plate_and_respect_the_tones():
    snapshot = _snapshot()
    ws = _workspace(snapshot)
    ws._build_score_hud(None)
    ws._apply_score_hud(snapshot)
    dpg = ws.dpg
    assert dpg.values["score_total_text"] == f"{snapshot.total:.0f}"
    assert snapshot.total == pytest.approx(pose_score.load_config().blocked_total_cap)
    assert dpg.values["score_grade_text"] == "D · 不合格"
    assert "阻断" in dpg.values["score_blocker"]
    assert dpg.config["score_blocker"]["show"] is True
    assert dpg.themes["score_total_text"] == studio_ui.SCORE_TEXT_THEMES["error"]
    # Per-row evidence: value text, bar fill, glyph and the bar's theme.
    assert dpg.values["score_val_collision"] == "42"
    assert dpg.values["score_bar_collision"] == pytest.approx(0.42)
    assert dpg.values["score_dot_collision"] == studio_ui.SCORE_GLYPHS["error"]
    assert dpg.themes["score_bar_collision"] == studio_ui.SCORE_BAR_THEMES["error"]
    assert dpg.values["score_val_coverage"] == "91"
    assert dpg.themes["score_bar_coverage"] == studio_ui.SCORE_BAR_THEMES["ok"]
    assert dpg.values["score_stamp"].startswith("第 7 次评分")


def test_unavailable_dimension_reads_as_unavailable_not_as_zero():
    snapshot = _snapshot()
    snapshot.subs["coverage"].available = False
    snapshot.subs["coverage"].detail = "覆盖尚未评估"
    ws = _workspace(snapshot)
    ws._build_score_hud(None)
    ws._apply_score_hud(snapshot)
    dpg = ws.dpg
    assert dpg.values["score_val_coverage"] == "不可用"
    assert dpg.values["score_bar_coverage"] == 0.0
    assert dpg.themes["score_dot_coverage"] == studio_ui.SCORE_TEXT_THEMES["idle"]
    assert "覆盖尚未评估" in dpg.values["score_ev_coverage"]


def test_evidence_line_quotes_the_headline_metric_and_its_threshold():
    snapshot = _snapshot()
    sub = snapshot.subs["collision"]
    sub.metrics = [
        pose_score.MetricRow("碰撞", "是", "不允许", "error"),
        pose_score.MetricRow("最小距离", "-3.2 mm", "≥ 25 mm（警告 < 10）", "error"),
    ]
    sub.reasons = ["机械臂与场景几何相交"]
    line = studio_gui._StudioWorkspace._score_evidence(sub)
    assert "最小距离" in line and "-3.2 mm" in line
    assert "≥ 25 mm" in line
    assert "相交" in line


def test_alerts_are_written_worst_first_and_the_spare_rows_hide():
    snapshot = _snapshot()
    ws = _workspace(snapshot)
    ws._build_score_hud(None)
    ws._apply_score_hud(snapshot)
    dpg = ws.dpg
    assert len(ws._score_alerts) == len(snapshot.alerts)
    assert ws._score_alerts[0].severity == "error"
    first = dpg.values["score_alert_glyph_0"]
    assert first == "×"
    assert "碰撞" in dpg.values["score_alert_text_0"]
    assert "抬起该关节" in dpg.values["score_alert_text_0"], "the advice must be shown"
    assert dpg.config["score_alert_row_0"]["show"] is True
    for slot in range(len(snapshot.alerts), studio_ui.SCORE_HUD_ALERT_ROWS):
        assert dpg.config[f"score_alert_row_{slot}"]["show"] is False
    assert dpg.callbacks["btn_score_alert_0"][1] == 0


# ---------------------------------------------------------------------------
# Cadence: a throttle, not a filter
# ---------------------------------------------------------------------------
def test_score_is_throttled_to_ten_hertz_and_forced_when_flagged():
    # The cadence is served on whole frames of the 60 Hz loop, so the request
    # has to be short enough that five frames still clear 10 Hz (100 ms landed
    # on six frames and measured 9.1 Hz on the live app).
    assert studio_gui._SCORE_MIN_INTERVAL_S <= 0.084
    snapshot = _snapshot()
    ws = _workspace(snapshot)
    ws._build_score_hud(None)
    ws.frames = {}
    ws._current_frames = lambda *_a, **_k: [np.eye(4)]
    ws._sensor_frame = lambda: np.eye(4)
    ws._flange_to_sensor_matrix = lambda: np.eye(4)
    ws._preview_context = lambda **_k: {"markers": {}, "cameras_2d": [], "workpiece": {}}
    ws._preview_workpiece = lambda: {"vertices": [], "triangles": []}

    assert ws._pump_pose_score(now=1.0) is True
    assert len(ws._score_engine.observed) == 1
    # 50 ms later: inside the interval, nothing is measured.
    assert ws._pump_pose_score(now=1.05) is False
    assert len(ws._score_engine.observed) == 1
    # A flagged pose (the last frame of a drag) is scored immediately.
    ws._score_final_dirty = True
    assert ws._pump_pose_score(now=1.06) is True
    assert len(ws._score_engine.observed) == 2
    assert ws._score_final_dirty is False
    # 100 ms later the plain cadence fires again.
    assert ws._pump_pose_score(now=1.2) is True


def test_no_pose_means_no_score_instead_of_a_zero():
    ws = _workspace(_snapshot())
    ws._build_score_hud(None)
    ws._current_frames = lambda *_a, **_k: []
    assert ws._pump_pose_score(now=5.0) is False
    assert ws._score_engine.observed == []


def test_an_engine_failure_is_reported_once_and_does_not_raise():
    class _Boom(_StubEngine):
        def observe(self, inputs):  # noqa: D401 - a deliberate failure
            raise RuntimeError("kernel gone")

    ws = _workspace()
    ws._score_engine = _Boom()
    ws._current_frames = lambda *_a, **_k: [np.eye(4)]
    ws._sensor_frame = lambda: np.eye(4)
    ws._flange_to_sensor_matrix = lambda: np.eye(4)
    ws._preview_context = lambda **_k: {"markers": {}, "cameras_2d": [], "workpiece": {}}
    ws._preview_workpiece = lambda: {"vertices": [], "triangles": []}
    assert ws._pump_pose_score(now=1.0) is False
    assert ws._score_last_error == "RuntimeError: kernel gone"


def test_pose_actions_flag_a_rescore_and_layer_toggles_do_not():
    assert "joint" in studio_gui._SCORE_POSE_KINDS
    assert "station_index" in studio_gui._SCORE_POSE_KINDS
    assert "turntable" in studio_gui._SCORE_POSE_KINDS
    assert "object_pose" in studio_gui._SCORE_POSE_KINDS
    assert "layer" not in studio_gui._SCORE_POSE_KINDS
    assert "view" not in studio_gui._SCORE_POSE_KINDS


def test_apply_flags_the_score_on_a_joint_change():
    ws = _workspace(_snapshot())
    ws._gizmo_last_frame = None
    ws._gizmo_last_camera = None
    ws._timeline_frame = None
    ws._synced_dof = 6
    ws.dpg.set_value = lambda *_a, **_k: None
    ws._apply({"kind": "joint", "index": 0, "value": 0.3})
    assert ws._score_final_dirty is True
    ws._score_final_dirty = False
    ws._apply({"kind": "layer", "name": "markers", "value": False})
    assert ws._score_final_dirty is False


# ---------------------------------------------------------------------------
# Timeline strip
# ---------------------------------------------------------------------------
def test_strip_upload_matches_the_texture_and_names_the_worst_cell():
    ws = _workspace(_snapshot(station_index=0))
    ws._build_score_hud(None)
    ws._score_engine.history.put(0, 91.0, {"collision": 91.0, "tracker": 91.0,
                                          "coverage": 91.0, "continuity": 91.0})
    ws._score_engine.history.put(1, 38.0, {"collision": 0.0, "tracker": 60.0,
                                          "coverage": 50.0, "continuity": 70.0})
    ws.dpg.items["score_strip_tex"] = {"kind": "texture"}
    ws.dpg.items["score_strip_readout"] = {"kind": "text"}
    assert ws._refresh_score_strip(ws._score_engine.snapshot) is True
    data = ws.dpg.values["score_strip_tex"]
    width, height = score_heatmap.strip_size(studio_ui.SCORE_STRIP_SLOTS)
    assert len(data) == width * height * 4, "one RGBA float per texture pixel"
    readout = ws.dpg.values["score_strip_readout"]
    assert "2 格" in readout
    assert "38" in readout, "the worst cell is named in numbers"


def test_strip_click_queues_the_station_under_the_cursor():
    ws = _workspace(_snapshot())
    ws._score_engine.history.put(1, 70.0, {"collision": 70.0})
    ws._score_engine.history.put(3, 40.0, {"collision": 40.0})
    ws._on_score_strip_click(None, [score_heatmap.CELL_W * 1 + 3, 10])
    assert ws._pending_commands[-1] == "score_station:3"
    ws._on_score_strip_click(None, [score_heatmap.CELL_W * 6, 10])
    assert ws._pending_commands[-1] == "score_station:3", "an empty slot queues nothing"


# ---------------------------------------------------------------------------
# Locating an alert
# ---------------------------------------------------------------------------
def test_collision_alert_locates_the_colliding_link():
    snapshot = _snapshot()
    ws = _workspace(snapshot)
    ws._build_score_hud(None)
    ws._apply_score_hud(snapshot)
    frames = [np.eye(4) for _ in range(7)]
    frames[4][:3, 3] = [120.0, -40.0, 900.0]
    ws._current_frames = lambda *_a, **_k: frames
    ws._score_engine.last_reports = {
        "collision": pose_score.CollisionReport(
            available=True,
            collided=True,
            min_distance_mm=-12.0,
            pairs=[
                pose_score.CollisionPair(link_index=0, target="工件", distance_mm=8.0),
                pose_score.CollisionPair(link_index=4, target="工件", distance_mm=-12.0),
            ],
        )
    }
    assert ws._locate_score_alert(0) is True
    assert np.allclose(ws._center, [120.0, -40.0, 900.0])
    assert "关节 5" in ws._status_hint and "工件" in ws._status_hint
    assert ws._scene_dirty is True


def test_marker_alert_names_the_missing_balls():
    snapshot = _snapshot()
    ws = _workspace(snapshot)
    ws._build_score_hud(None)
    ws._apply_score_hud(snapshot)
    frame = np.eye(4)
    frame[:3, 3] = [0.0, 0.0, 700.0]
    ws._sensor_frame = lambda: frame
    ws._score_engine.last_reports = {
        "tracker": pose_score.TrackerReport(
            expected=20, matched=16, missing=["m3", "m7", "m11", "m12"]
        )
    }
    assert ws._locate_score_alert(1) is True
    assert np.allclose(ws._center, [0.0, 0.0, 700.0])
    assert "m3" in ws._status_hint


def test_an_out_of_range_alert_index_is_ignored():
    ws = _workspace(_snapshot())
    ws._build_score_hud(None)
    assert ws._locate_score_alert(9) is False


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------
def test_the_card_sits_inside_the_canvas_and_never_under_the_nav_cube():
    ws = _workspace()
    ws._build_score_hud(None)
    ws.dpg.positions["scene_image"] = [8, 52]
    ws.dpg.get_item_rect_size = lambda _tag: (900, 520)
    geo = studio_gui.studio_layout.compute_geometry(1920, 1080)
    ws._sync_score_hud(geo)
    config = ws.dpg.config["score_hud"]
    assert config["pos"] == [8 + 14, 52 + 14]
    assert config["width"] <= studio_ui.SCORE_HUD_W
    # The nav cube hangs on the top-right corner; the card on the top-left.
    cube = studio_ui.cube_zones(900, 520)
    hud_x, hud_y = config["pos"]
    hud_w = config["width"]
    assert hud_x + hud_w <= cube["left"][0], "the two overlays must not overlap"


def test_a_narrow_canvas_shrinks_the_card_instead_of_clipping_it():
    ws = _workspace()
    ws._build_score_hud(None)
    ws.dpg.positions["scene_image"] = [0, 43]
    ws.dpg.get_item_rect_size = lambda _tag: (260, 300)
    geo = studio_gui.studio_layout.compute_geometry(1024, 720)
    ws._sync_score_hud(geo)
    config = ws.dpg.config["score_hud"]
    assert config["width"] <= 260 - 28
    assert config["height"] <= 300 - 28
