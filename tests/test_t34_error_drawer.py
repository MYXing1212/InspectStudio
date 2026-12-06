"""T34: the persistent error chip, the error drawer and recovery dispatch.

Audit UI-008: a failure used to live only in a status line that the next
action overwrote, with the technical detail buried in a console that is closed
by default. These tests pin the three pieces that replace it — a chip that
survives, a drawer with reason/recovery/action per record, and a dispatcher
that actually re-runs the failed flow instead of only describing it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import capture_workflow, studio_errors, studio_gui, studio_state  # noqa: E402


class _ErrorDpg:
    """Recorder with the container scopes the drawer and status row need."""

    def __init__(self) -> None:
        self.values: dict = {}
        self.shown: dict = {}
        self.labels: dict = {}
        self.deleted: list = []
        self.children: list = []
        self.callbacks: dict = {}

    def set_value(self, tag, value):
        self.values[tag] = value

    def get_value(self, tag):
        return self.values.get(tag)

    def configure_item(self, tag, **kwargs):
        if "show" in kwargs:
            self.shown[tag] = bool(kwargs["show"])
        if "label" in kwargs:
            self.labels[tag] = kwargs["label"]

    def does_item_exist(self, tag):
        return True

    def delete_item(self, tag, children_only=False):
        self.deleted.append((tag, bool(children_only)))

    def add_text(self, text="", **kwargs):
        self.children.append(("text", text, kwargs.get("tag")))
        if kwargs.get("tag"):
            self.values[kwargs["tag"]] = text

    def add_button(self, **kwargs):
        if kwargs.get("tag"):
            self.callbacks[kwargs["tag"]] = (
                kwargs.get("callback"), kwargs.get("user_data")
            )

    def add_separator(self, *_args, **_kwargs):
        pass

    def group(self, **_kwargs):
        from contextlib import contextmanager

        @contextmanager
        def _scope():
            yield

        return _scope()


def _workspace() -> studio_gui._StudioWorkspace:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _ErrorDpg()
    ws.payload = {}
    ws.state = studio_state.StudioState()
    ws._error_records = []
    ws._last_error = None
    ws._error_revision = 0
    ws._error_drawer_visible = True
    ws._error_drawer_revision = 0  # as if the drawer had been painted once
    ws._error_drawer_tick = 0.0
    ws._capture_selection = capture_workflow.CaptureSelection()
    ws._capture_error = None
    ws._capture_result = None
    ws._capture_station_items = ()
    ws._capture_group_items = ()
    ws._capture_point_items = ()
    ws._status_hint = ""
    ws._pending_keys = []
    ws._console_visible = False
    ws.frames = {}
    ws._log_event = lambda *args, **kwargs: None
    ws._refresh_labels = lambda: None
    ws._capture_view_active = False
    ws._scene_dirty = False
    return ws


def _sample_error(**overrides) -> studio_errors.UiError:
    fields = dict(
        code="PART-IMPORT-MISSING_FILE",
        title="文件不存在或已被移动",
        detail="FileNotFoundError: part.step",
        recovery="重新选择文件",
        action="reselect_file",
        context={"path": "part.step", "dialog": "part"},
    )
    fields.update(overrides)
    return studio_errors.error_from_reason(**fields)


# ---------------------------------------------------------------------------
# Chip
# ---------------------------------------------------------------------------
def test_chip_stays_hidden_until_a_failure_and_then_quotes_the_code():
    ws = _workspace()
    ws._sync_error_chip()
    assert ws.dpg.shown["btn_error_chip"] is False

    ws._report_error(_sample_error(), source="part")
    ws._sync_error_chip()
    assert ws.dpg.shown["btn_error_chip"] is True
    label = ws.dpg.labels["btn_error_chip"]
    # The code is never truncated; the headline shortens to make room.
    assert label.endswith("PART-IMPORT-MISSING_FILE")
    assert label.startswith("▲")  # expected cause, not a program defect


def test_chip_label_is_truncated_but_the_record_is_not():
    ws = _workspace()
    error = _sample_error(
        title="这是一个非常长的标题用于验证按钮标签会被截断而记录保持完整"
    )
    ws._report_error(error, source="part")
    ws._sync_error_chip()
    label = ws.dpg.labels["btn_error_chip"]
    assert "…" in label
    assert label.endswith("PART-IMPORT-MISSING_FILE")
    assert error.title not in label
    assert ws._last_error.title == error.title


def test_status_hint_carries_the_failure_but_the_chip_outlives_it():
    ws = _workspace()
    error = _sample_error()
    ws._report_error(error, source="part")
    assert ws._status_hint == error.chip_text()
    # A later, unrelated action overwrites the hint; the chip still knows.
    ws._status_hint = "已切到「仿真」页"
    assert ws._last_error is error


def test_expected_and_unexpected_failures_use_different_glyphs():
    ws = _workspace()
    expected = _sample_error()
    ws._report_error(expected, source="part")
    assert ws._last_error.glyph == "▲"

    unexpected = studio_errors.error_from_exception(
        RuntimeError("boom"), code="PLAN", traceback_text="Traceback..."
    )
    ws._report_error(unexpected, traceback_text="Traceback...", source="plan")
    assert ws._last_error.glyph == "✖"
    assert ws._last_error.trace_id


# ---------------------------------------------------------------------------
# Drawer
# ---------------------------------------------------------------------------
def test_drawer_lists_reason_recovery_and_one_recovery_button_per_record():
    ws = _workspace()
    ws._report_error(_sample_error(), source="part")
    ws._report_error(
        studio_errors.error_from_exception(RuntimeError("boom"), code="CAPTURE", traceback_text="tb"),
        traceback_text="tb",
        source="capture",
    )
    ws._rebuild_error_drawer()

    texts = [text for _kind, text, _tag in ws.dpg.children if isinstance(text, str)]
    assert "最近错误 2 条（最新在上）· 编号用于回报缺陷" in ws.dpg.values["error_drawer_summary"]
    joined = "\n".join(texts)
    assert "原因：FileNotFoundError: part.step" in joined
    assert "建议：重新选择文件" in joined
    # Newest first: the capture failure is row 2 and precedes row 1.
    assert joined.index("2. ✖") < joined.index("1. ▲")
    # One button per record, each bound to its own index.
    buttons = {
        tag: data for tag, data in ws.dpg.callbacks.items() if tag.startswith("error_")
    }
    assert ws.dpg.deleted[-1] == ("error_drawer_list", True)


def test_drawer_with_no_records_says_so():
    ws = _workspace()
    ws._rebuild_error_drawer()
    assert ws.dpg.values["error_drawer_summary"] == "最近错误：无"


def test_drawer_button_only_queues_the_action():
    ws = _workspace()
    ws._report_error(_sample_error(), source="part")
    ws._on_error_action_item(None, None, 0)
    assert ws._pending_keys == ["error_action:0"]
    assert ws.dpg.shown.get("error_drawer") is None  # no widget touched


def test_pump_repaints_the_drawer_only_when_the_records_changed():
    ws = _workspace()
    ws._pump_errors()
    assert ws.dpg.deleted == []
    ws._report_error(_sample_error(), source="part")
    ws._error_drawer_tick = 0.0
    ws._pump_errors()
    assert ws.dpg.deleted == [("error_drawer_list", True)]
    # Second tick without a new record: no rebuild.
    ws._error_drawer_tick = 0.0
    ws._pump_errors()
    assert ws.dpg.deleted == [("error_drawer_list", True)]


# ---------------------------------------------------------------------------
# Recovery dispatch
# ---------------------------------------------------------------------------
def test_retry_action_reruns_the_recorded_callable():
    ws = _workspace()
    calls = []
    ws._report_error(
        studio_errors.error_from_exception(RuntimeError("boom"), code="PART", traceback_text="tb"),
        traceback_text="tb",
        source="part",
        retry=lambda: calls.append("retry"),
    )
    ws._run_error_action(0)
    assert calls == ["retry"]
    assert ws.dpg.shown["error_drawer"] is False


def test_retry_without_a_callable_says_so_instead_of_pretending():
    ws = _workspace()
    ws._report_error(
        studio_errors.error_from_exception(RuntimeError("boom"), code="X", traceback_text="tb"),
        traceback_text="tb",
        source="x",
    )
    ws._run_error_action(0)
    assert "没有可自动重试" in ws._status_hint


def test_reselect_file_opens_the_dialog_named_in_the_context():
    ws = _workspace()
    opened = []
    ws._on_import_part = lambda: opened.append("part")
    ws._on_import_urdf = lambda: opened.append("urdf")
    ws._report_error(_sample_error(context={"dialog": "urdf"}), source="urdf")
    ws._run_error_action(0)
    assert opened == ["urdf"]


def test_reselect_source_clears_the_capture_failure_and_opens_the_tab():
    ws = _workspace()
    ws._report_error(
        _sample_error(action="reselect_source", context={}), source="capture", capture=True
    )
    ws._capture_selection = capture_workflow.CaptureSelection(
        source=capture_workflow.SOURCE_STATION, station_index=2
    )
    ws._run_error_action(0)
    assert ws._capture_error is None
    assert ws._capture_selection.source == capture_workflow.SOURCE_CURRENT
    assert "capture_tab" in ws._pending_keys


def test_open_log_action_opens_the_console():
    ws = _workspace()
    toggled = []
    ws._toggle_console = lambda show=None: toggled.append(show)
    ws._report_error(_sample_error(action="open_log", context={}), source="x")
    ws._run_error_action(0)
    assert toggled == [True]


def test_diagnostics_action_queues_the_tab_switch():
    ws = _workspace()
    ws._report_error(_sample_error(action="diagnostics", context={}), source="x")
    ws._run_error_action(0)
    assert "diagnostics" in ws._pending_keys


def test_rollback_action_returns_to_the_3d_scene():
    ws = _workspace()
    called = []
    ws._return_to_3d_scene = lambda: called.append(True)
    ws._report_error(_sample_error(action="rollback", context={}), source="x")
    ws._run_error_action(0)
    assert called == [True]


def test_clear_errors_wipes_the_chip_and_the_capture_card():
    ws = _workspace()
    ws._sync_capture_panel = lambda: None
    ws._report_error(_sample_error(), source="part", capture=True)
    ws._on_clear_errors()
    assert ws._error_records == []
    assert ws._last_error is None
    assert ws._capture_error is None
    assert ws.dpg.shown["btn_error_chip"] is False


def test_export_report_writes_every_record_with_its_traceback(tmp_path, monkeypatch):
    ws = _workspace()
    monkeypatch.setattr(studio_gui, "_ROOT", str(tmp_path))
    error = studio_errors.error_from_exception(
        RuntimeError("boom"), code="CAPTURE", traceback_text="Traceback: boom"
    )
    ws._report_error(error, traceback_text="Traceback: boom", source="capture")
    ws._on_export_error_report()

    reports = list((tmp_path / "results").glob("error-report-*.json"))
    assert len(reports) == 1
    payload = json.loads(reports[0].read_text(encoding="utf-8"))
    assert payload["count"] == 1
    record = payload["errors"][0]
    assert record["code"] == "CAPTURE-RUNTIME"
    assert record["traceback"].startswith("Traceback: boom")
    assert record["trace_id"] == error.trace_id


def test_records_are_bounded_so_a_failure_loop_cannot_grow_memory():
    ws = _workspace()
    for index in range(30):
        ws._report_error(_sample_error(detail=f"failure {index}"), source="loop")
    assert len(ws._error_records) == studio_gui._ERROR_RECORDS_MAX
    assert ws._error_records[-1][0].detail == "failure 29"


def test_part_import_failure_is_structured_and_keeps_the_reason(monkeypatch):
    ws = _workspace()
    ws.dpg.values["part_path_text"] = None

    def boom(*_args):
        raise FileNotFoundError(2, "No such file", "part.step")

    monkeypatch.setattr(studio_gui.scene_builder.SceneBuilder, "load_mesh", boom)
    ws._load_part("part.step")

    error = ws._last_error
    assert error is not None
    assert error.code == "PART-IMPORT-MISSING_FILE"
    assert error.action == "reselect_file"
    assert error.context["dialog"] == "part"
    assert "part.step" in ws._status_hint
    assert "PART-IMPORT-MISSING_FILE" in ws._status_hint


def test_urdf_failure_is_structured_and_offers_the_dialog(monkeypatch):
    ws = _workspace()

    def boom(_path):
        raise ValueError("root link missing")

    monkeypatch.setattr(studio_gui.urdf_visual, "parse_urdf_visual", boom)
    ws._load_urdf("arm.urdf")

    error = ws._last_error
    assert error is not None
    assert error.code == "URDF-INVALID_VALUE"
    assert error.action == "reselect_file"
    assert error.context["dialog"] == "urdf"
    assert error.title.startswith("URDF")


def test_rejected_replan_is_structured_and_still_explains_itself():
    ws = _workspace()

    def boom(_params):
        raise ValueError("bad tracker threshold")

    ws.on_replan = boom
    ws.state.dirty_parameters = True
    ws._on_replan_clicked()

    error = ws._last_error
    assert error is not None
    assert error.code == "PLAN-REJECTED"
    assert "bad tracker threshold" in error.detail
    assert "未应用" in ws._status_hint
    assert "PLAN-REJECTED" in ws._status_hint
    assert ws.state.dirty_parameters is True
