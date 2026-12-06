"""T33: the four-step capture wizard and structured, recoverable errors.

Audit UI-006 asked for a wizard whose steps each show only what they need, a
result card carrying the metadata of the frozen frame, and a failure block
with reason + suggested action + a way into the log. Audit UI-008 asked for
the same failure to be *structured* -- a stable code, a headline, a recovery
verb, and a trace id that ties a one-line chip back to the traceback.

These tests pin the decision layer (:mod:`sim.studio_errors`,
:mod:`sim.capture_workflow`) and the widget-level consequences without a real
DearPyGui context.
"""

from __future__ import annotations

import inspect
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import capture_workflow, studio_errors, studio_gui, studio_state  # noqa: E402


# ---------------------------------------------------------------------------
# Structured errors
# ---------------------------------------------------------------------------
def test_missing_file_is_actionable_and_offers_reselect():
    error = studio_errors.error_from_exception(
        FileNotFoundError("no such part.step"), code="URDF"
    )
    assert error.code == "URDF-MISSING_FILE"
    assert error.title == "文件不存在或已被移动"
    assert error.action == "reselect_file"
    assert error.action_label == "重新选择文件"
    assert "part.step" in error.detail
    assert error.trace_id == ""


def test_dependency_and_disk_failures_classify_distinctly():
    dependency = studio_errors.error_from_exception(
        ModuleNotFoundError("No module named 'open3d'"), code="STUDIO"
    )
    assert dependency.code == "STUDIO-DEPENDENCY"
    assert dependency.action == "open_log"

    full = studio_errors.error_from_exception(
        OSError(28, "No space left on device"), code="EXPORT"
    )
    assert full.code == "EXPORT-DISK_FULL"
    assert full.action == "reselect_file"

    denied = studio_errors.error_from_exception(
        PermissionError(13, "Permission denied"), code="EXPORT"
    )
    assert denied.code == "EXPORT-ACCESS_DENIED"
    assert denied.action == "retry"


def test_unknown_exception_keeps_a_trace_id_and_asks_for_the_log():
    traceback_text = "Traceback (most recent call last):\n  ...\nRuntimeErrorHere"
    first = studio_errors.error_from_exception(
        ZeroDivisionError("division by zero"),
        code="CAPTURE-RENDER",
        traceback_text=traceback_text,
    )
    second = studio_errors.error_from_exception(
        ZeroDivisionError("division by zero"),
        code="CAPTURE-RENDER",
        traceback_text=traceback_text,
    )
    assert first.code == "CAPTURE-RENDER-UNKNOWN"
    assert first.action == "open_log"
    assert len(first.trace_id) == 8
    # Deterministic: the same failure quotes the same id in the next report.
    assert first.trace_id == second.trace_id
    assert f"#{first.trace_id}" in first.chip_text()


def test_error_payload_is_json_safe_and_carries_the_recovery_verb():
    error = studio_errors.error_from_reason(
        code="CAPTURE-NO_FRAME",
        title="没有拿到完整仿真帧",
        detail="渲染调用返回了但没有写回帧",
        recovery="重试一次",
        action="retry",
        context={"view": "tracker_left"},
    )
    payload = error.to_dict()
    assert payload["code"] == "CAPTURE-NO_FRAME"
    assert payload["action_label"] == "重试"
    assert payload["context"] == {"view": "tracker_left"}
    assert payload["recovery"] == "重试一次"
    assert set(payload) >= {
        "code", "title", "detail", "recovery", "action", "context", "trace_id"
    }


def test_every_recovery_verb_has_a_label():
    for action in studio_errors.ACTION_ORDER:
        assert studio_errors.ACTION_LABELS[action]


# ---------------------------------------------------------------------------
# Wizard decision layer
# ---------------------------------------------------------------------------
def test_source_fields_hide_the_selectors_that_do_not_apply():
    assert capture_workflow.visible_fields(capture_workflow.SOURCE_CURRENT) == ()
    assert capture_workflow.visible_fields(capture_workflow.SOURCE_STATION) == (
        "station",
    )
    assert capture_workflow.visible_fields(capture_workflow.SOURCE_TRAJECTORY) == (
        "group",
        "point",
    )
    assert capture_workflow.visible_fields("nonsense") == ()


def test_preview_evidence_never_invents_missing_numbers():
    full = capture_workflow.format_preview_evidence(
        pose_label="站点 2/6",
        visible_markers=12,
        total_markers=14,
        work_distance_mm=318.4,
        valid_points=48210,
    )
    assert full == "站点 2/6 · marker 12/14 · 工作距 318 mm · 有效点 48210"

    empty = capture_workflow.format_preview_evidence(pose_label="当前位姿")
    assert "marker —" in empty
    assert "工作距 —" in empty
    assert "待捕获实测" in empty


def test_result_metadata_line_names_time_source_camera_mode_and_resolution():
    line = capture_workflow.format_result_metadata(
        at="10:24:03",
        source_label="站点 2/6",
        view="scanner_camera",
        mode="rgb",
        resolution=(1280, 960),
    )
    assert line.startswith("10:24:03")
    assert "站点 2/6" in line
    assert "Scanner · 相机" in line
    assert "彩色" in line
    assert "1280×960" in line
    assert "已冻结（仿真）" in line


# ---------------------------------------------------------------------------
# GUI plumbing (headless)
# ---------------------------------------------------------------------------
class _WizardDpg:
    """Records widget tags, build-time visibility and runtime ``show`` flips."""

    def __init__(self) -> None:
        self.values: dict = {}
        self.callbacks: dict = {}
        self.items: dict = {}
        self.shown: dict = {}
        self.built_show: dict = {}

    def set_value(self, tag, value):
        self.values[tag] = value

    def get_value(self, tag):
        return self.values.get(tag)

    def configure_item(self, tag, **kwargs):
        if "items" in kwargs:
            self.items[tag] = list(kwargs["items"])
        if "show" in kwargs:
            self.shown[tag] = bool(kwargs["show"])

    def does_item_exist(self, tag):
        return True

    def _record(self, kwargs):
        tag = kwargs.get("tag")
        if tag:
            self.callbacks[tag] = (kwargs.get("callback"), kwargs.get("user_data"))

    @contextmanager
    def tab(self, **kwargs):
        self._record(kwargs)
        yield

    @contextmanager
    def group(self, **kwargs):
        self._record(kwargs)
        self.built_show[kwargs.get("tag")] = kwargs.get("show", True)
        yield

    @contextmanager
    def child_window(self, **kwargs):
        self._record(kwargs)
        self.built_show[kwargs.get("tag")] = kwargs.get("show", True)
        yield

    def add_child_window(self, **kwargs):
        return self.child_window(**kwargs)

    @contextmanager
    def file_dialog(self, **kwargs):
        self._record(kwargs)
        yield

    def add_text(self, *_args, **kwargs):
        self._record(kwargs)

    def add_separator(self, *_args, **_kwargs):
        pass

    def add_spacer(self, *_args, **_kwargs):
        pass

    def add_combo(self, **kwargs):
        self._record(kwargs)

    def add_button(self, **kwargs):
        self._record(kwargs)

    def add_file_extension(self, *_args, **_kwargs):
        pass


def _workspace():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _WizardDpg()
    ws.payload = {}
    ws.state = studio_state.StudioState()
    ws._capture_selection = capture_workflow.CaptureSelection()
    ws._capture_result = None
    ws._capture_error = None
    ws._capture_view_active = False
    ws._capture_located_at = ""
    ws._capture_station_items = ()
    ws._capture_group_items = ()
    ws._capture_point_items = ()
    ws._error_records = []
    ws._status_hint = ""
    ws.frames = {}
    ws.detections = {}
    ws._log_event = lambda *args, **kwargs: None
    ws._refresh_labels = lambda: None
    ws._show_capture_result = lambda: None
    ws._capture_evidence_memo = None
    return ws


def _invoke(entry, app_data, user_data=None):
    callback, recorded = entry
    count = len(inspect.signature(callback).parameters)
    args = ("sender", app_data, recorded if recorded is not None else user_data)
    return callback(*args[:count])


def test_wizard_parts_exist_and_start_with_only_the_source_row_open():
    ws = _workspace()
    ws._build_capture_tab()
    for tag in (
        "cap_source", "cap_station", "cap_group", "cap_point", "btn_capture_locate",
        "cap_locate_summary", "cap_locate_state", "cap_view", "cap_mode",
        "cap_preview_evidence", "btn_capture", "cap_result_card", "cap_error_card",
        "btn_capture_show", "btn_capture_save", "btn_capture_retry",
        "btn_capture_reselect", "btn_capture_log", "capture_save_dialog",
    ):
        assert tag in ws.dpg.callbacks or tag in ws.dpg.built_show or tag == "capture_save_dialog"
    # Step ④ starts collapsed: nothing has been captured and nothing failed.
    assert ws.dpg.built_show["cap_result_card"] is False
    assert ws.dpg.built_show["cap_error_card"] is False


def test_source_switch_shows_only_the_relevant_rows():
    ws = _workspace()
    ws._build_capture_tab()
    ws._sync_capture_panel()
    assert ws.dpg.shown["cap_row_station"] is False
    assert ws.dpg.shown["cap_row_group"] is False
    assert ws.dpg.shown["cap_row_point"] is False

    _invoke(ws.dpg.callbacks["cap_source"], "规划测量站点")
    assert ws.dpg.shown["cap_row_station"] is True
    assert ws.dpg.shown["cap_row_group"] is False

    _invoke(ws.dpg.callbacks["cap_source"], "示教轨迹点")
    assert ws.dpg.shown["cap_row_station"] is False
    assert ws.dpg.shown["cap_row_group"] is True
    assert ws.dpg.shown["cap_row_point"] is True


def test_preview_evidence_counts_markers_for_the_resolved_station():
    ws = _workspace()
    ws.payload = {
        "station_link_frames": [[np.eye(4).tolist()], [np.eye(4).tolist()]],
        "scene_dataset": {
            "markers": {"ids": ["m0", "m1", "m2"], "positions": [[0, 0, 0]] * 3}
        },
        "marker_visibility": {
            "visible_ids": ["m0", "m1", "m2"],
            "by_station": [
                {"station_index": 0, "visible_ids": ["m0"]},
                {"station_index": 1, "visible_ids": ["m0", "m2"]},
            ],
        },
    }
    ws._capture_selection = capture_workflow.CaptureSelection(
        source=capture_workflow.SOURCE_STATION, station_index=1, view="tracker_left"
    )
    evidence = ws._capture_preview_evidence(ws._capture_resolved()[0])
    assert evidence.startswith("站点 2/2")
    assert "marker 2/3" in evidence
    # A Tracker view has no stand-off, so the number must not be invented.
    assert "工作距 —" in evidence
    # The Scanner view does have one: the distance from the sensor to the part.
    ws._capture_selection = capture_workflow.CaptureSelection(
        source=capture_workflow.SOURCE_STATION, station_index=1, view="scanner_camera"
    )
    scanned = ws._capture_preview_evidence(ws._capture_resolved()[0])
    assert "工作距 —" not in scanned
    assert "mm" in scanned.split("工作距", 1)[1]


def test_failed_capture_fills_the_failure_card_and_a_chip():
    ws = _workspace()
    ws._build_capture_tab()

    def boom(**_kwargs):
        raise RuntimeError("Filament read-back failed")

    ws._preview_context = boom
    ws._run_capture()

    error = ws._capture_error
    assert error is not None
    assert error.code == "CAPTURE-RENDER-RUNTIME"
    assert error.action == "retry"
    assert ws.dpg.shown["cap_error_card"] is True
    assert ws.dpg.shown["cap_result_card"] is False
    assert ws.dpg.values["cap_error_title"].startswith("×")  # × = error, in the UI font
    assert "原因：" in ws.dpg.values["cap_error_detail"]
    assert "Filament read-back failed" in ws.dpg.values["cap_error_detail"]
    assert "建议：" in ws.dpg.values["cap_error_recovery"]
    assert error.code in ws.dpg.values["cap_error_code"]
    assert error.chip_text() in ws.dpg.values["cap_result"]
    assert ws._status_hint == error.chip_text()
    assert len(ws._error_records) == 1


def test_unresolved_source_offers_reselect_instead_of_a_bare_reason():
    ws = _workspace()
    ws._build_capture_tab()
    ws._capture_selection = capture_workflow.CaptureSelection(
        source=capture_workflow.SOURCE_STATION
    )
    ws._run_capture()
    error = ws._capture_error
    assert error is not None
    assert error.code == "CAPTURE-UNRESOLVED"
    assert error.action == "reselect_source"
    assert "载荷中没有规划测量站点" in error.detail
    assert ws.dpg.shown["cap_error_card"] is True


def test_empty_frame_is_reported_as_a_contract_state_not_a_crash():
    ws = _workspace()
    ws._build_capture_tab()
    ws._preview_context = lambda **_kwargs: {}
    ws._render_preview_view = lambda _name, _ctx: None
    ws.frames = {}
    ws._run_capture()
    assert ws._capture_error is not None
    assert ws._capture_error.code == "CAPTURE-NO_FRAME"
    assert ws.dpg.shown["cap_error_card"] is True


def test_successful_capture_clears_the_failure_and_shows_the_result_card():
    ws = _workspace()
    ws._build_capture_tab()
    from sim import camera_sim

    rgb = np.full((8, 8, 3), 70, dtype=np.uint8)
    ws.frames["scanner_camera"] = camera_sim.ViewFrame(
        rgb,
        pose={"position_mm": [0, 0, 0], "quaternion_wxyz": [1, 0, 0, 0]},
        fov_deg=60.0,
        depth_mm=np.full((8, 8), 480.0, dtype=np.float32),
    )
    ws._preview_context = lambda **_kwargs: {}
    ws._render_preview_view = lambda _name, _ctx: None
    ws._capture_error = studio_errors.error_from_reason(
        code="CAPTURE-NO_FRAME", title="旧故障", detail="", recovery="", action="retry"
    )

    ws._capture_selection = capture_workflow.CaptureSelection(
        view="scanner_camera", mode="depth"
    )
    ws._run_capture()

    assert ws._capture_error is None
    assert ws._capture_result is not None
    assert ws.dpg.shown["cap_result_card"] is True
    assert ws.dpg.shown["cap_error_card"] is False
    assert ws.dpg.values["cap_result_title"] == "已捕获 · 当前位姿"
    meta = ws.dpg.values["cap_result_meta"]
    assert "Scanner · 相机" in meta and "8×8" in meta and "已冻结" in meta
    assert "中心距 480 mm" in ws.dpg.values["cap_result_detail"]


def test_retry_source_clears_the_error_and_falls_back_to_the_current_pose():
    ws = _workspace()
    ws._build_capture_tab()
    ws._capture_error = studio_errors.error_from_reason(
        code="CAPTURE-UNRESOLVED", title="无法取图", detail="x", recovery="y",
        action="reselect_source",
    )
    ws._capture_selection = capture_workflow.CaptureSelection(
        source=capture_workflow.SOURCE_STATION, station_index=3
    )
    ws._on_capture_retry_source()
    assert ws._capture_error is None
    assert ws._capture_selection.source == capture_workflow.SOURCE_CURRENT
    assert ws._capture_selection.station_index == 0
    assert ws.dpg.shown["cap_error_card"] is False


def test_locating_stamps_the_step_two_state(monkeypatch):
    ws = _workspace()
    ws._build_capture_tab()
    ws.payload = {"station_link_frames": [[np.eye(4).tolist()]]}
    ws._sync_station_pose = lambda: None
    ws._queue_previews = lambda: None
    monkeypatch.setattr(
        ws, "_apply", lambda action: studio_state.apply_action(ws.state, action)
    )
    ws._capture_selection = capture_workflow.CaptureSelection(
        source=capture_workflow.SOURCE_STATION, station_index=0
    )
    ws._sync_capture_panel()
    assert ws.dpg.values["cap_locate_state"] == "未定位"
    ws._run_capture_locate()
    assert ws.dpg.values["cap_locate_state"].startswith("已定位 ")
    assert "站点 1/1" in ws.dpg.values["cap_locate_summary"]


def test_export_without_a_frozen_result_is_reported_structurally(tmp_path):
    ws = _workspace()
    ws._build_capture_tab()
    ws._on_capture_saved(None, {"file_path": str(tmp_path / "x.png")})
    assert ws._capture_error is not None
    assert ws._capture_error.code == "CAPTURE-EXPORT-EMPTY"
    assert not (tmp_path / "x.png").exists()


def test_export_failure_keeps_the_reason_and_the_trace_id(tmp_path, monkeypatch):
    ws = _workspace()
    ws._build_capture_tab()
    ws._capture_result = {
        "source": "当前位姿",
        "view": "scanner_camera",
        "mode": "rgb",
        "image": np.zeros((4, 4, 3), dtype=np.uint8),
        "texture": np.zeros((4, 4, 3), dtype=np.uint8),
        "caption": "结果",
        "detail": "",
        "pose": {},
        "at": "10:00:00",
        "resolution": (4, 4),
        "points": None,
        "pose_key": ("current", 0, 0, 0),
        "meta": "10:00:00 · 当前位姿",
    }

    def boom(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("PIL.Image.fromarray", boom)
    ws._on_capture_saved(None, {"file_path": str(tmp_path / "y.png")})
    error = ws._capture_error
    assert error is not None
    assert error.code == "CAPTURE-EXPORT-ACCESS_DENIED"
    assert error.action == "retry"
    assert len(error.trace_id) == 8
    assert ws.dpg.shown["cap_error_card"] is True
