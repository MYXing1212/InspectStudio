"""Tests for the native Windows Explorer import dialogs.

The custom dark browser and DearPyGui's stock picker were both replaced: on
Windows the three import commands (workpiece / URDF / plan result) open the
standard Explorer-style ``GetOpenFileNameW`` dialog via
``sim.native_file_dialog``.  These tests pin the contract that matters:

* callbacks only *queue* a dialog request (never block inside a DPG callback),
* ``pump()`` opens the native dialog and dispatches the chosen path through
  the existing deferred import slots,
* while a request/dialog is active the viewport ignores wheel / drag / pick /
  double-click / right-click / splitter input,
* the stock DearPyGui dialog remains as a fallback when ``comdlg32`` is absent.
"""

from __future__ import annotations

import inspect
import os

import pytest

from sim import native_file_dialog, studio_gui, studio_state


class _DialogDpg:
    """Small DPG double: only the calls the dialog plumbing makes."""

    def __init__(self):
        self.shown = []
        self.hidden = []
        self.focused = []
        self.values = {}

    def does_item_exist(self, tag):
        return True

    def show_item(self, tag):
        self.shown.append(tag)

    def hide_item(self, tag):
        self.hidden.append(tag)

    def focus_item(self, tag):
        self.focused.append(tag)

    def get_value(self, tag):
        return self.values.get(tag)

    def set_value(self, tag, value):
        self.values[tag] = value


def _workspace():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _DialogDpg()
    ws.state = studio_state.StudioState()
    ws._status_hint = ""
    ws._pending_part_path = None
    ws._pending_plan_import = None
    ws._pending_file_dialog = None
    ws._native_dialog_open = False
    ws._import_dialog_open = False
    ws._import_dialog_dir = studio_gui._ROOT
    ws._last_plan_export = None
    ws._refresh_labels = lambda: None
    ws._log_event = lambda *a, **k: None
    ws._load_urdf = lambda path: setattr(ws, "_loaded_urdf", path)
    ws._pending_keys = []
    return ws


@pytest.fixture()
def fake_open(monkeypatch):
    """Routes the native dialog to a scripted return value."""
    calls = []
    result = {"value": None}

    def _open(**kwargs):
        calls.append(kwargs)
        return result["value"]

    monkeypatch.setattr(native_file_dialog, "available", lambda: True)
    monkeypatch.setattr(native_file_dialog, "open_file", _open)
    return calls, result


# --- callbacks queue, pump opens -----------------------------------------


@pytest.mark.parametrize(
    "method, kind",
    [
        ("_on_import_part", "part"),
        ("_on_import_urdf", "urdf"),
        ("_on_import_plan", "plan"),
    ],
)
def test_import_callbacks_only_queue_a_native_request(method, kind):
    ws = _workspace()
    getattr(ws, method)()
    request = ws._pending_file_dialog
    assert request is not None
    assert request["kind"] == kind
    assert request["title"] == studio_gui._FILE_DIALOG_TITLES[kind]
    assert request["filters"] == studio_gui._FILE_DIALOG_FILTERS[kind]
    assert ws.dpg.shown == [], "callback must not touch DPG or block on a dialog"
    assert ws._import_dialog_active() is True


def test_pump_opens_native_dialog_with_selected_options(fake_open, tmp_path):
    calls, result = fake_open
    part = tmp_path / "part.stl"
    part.write_text("solid x\nendsolid x\n", encoding="ascii")
    result["value"] = str(part)
    ws = _workspace()
    ws._dialog_owner_hwnd = lambda: 4242
    ws._on_import_part()

    ws._pump_file_dialog()

    assert len(calls) == 1
    options = calls[0]
    assert options["title"] == studio_gui._FILE_DIALOG_TITLES["part"]
    assert options["filters"] == studio_gui._FILE_DIALOG_FILTERS["part"]
    assert options["initial_dir"] == studio_gui._ROOT
    assert options["owner_hwnd"] == 4242
    assert ws._pending_file_dialog is None
    assert ws._native_dialog_open is False
    assert ws._pending_part_path == str(part)
    assert ws._import_dialog_dir == str(tmp_path)
    assert ws.dpg.shown == []


def test_pump_native_dialog_dispatches_plan_and_urdf(fake_open, tmp_path):
    calls, result = fake_open
    plan = tmp_path / "plan_bundle.json"
    plan.write_text("{}", encoding="utf-8")
    urdf = tmp_path / "arm.urdf"
    urdf.write_text("<robot/>", encoding="utf-8")
    ws = _workspace()

    ws._on_import_plan()
    result["value"] = str(plan)
    ws._pump_file_dialog()
    assert ws._pending_plan_import == str(plan)
    assert ws._pending_part_path is None

    ws._on_import_urdf()
    result["value"] = str(urdf)
    ws._pump_file_dialog()
    assert ws._loaded_urdf == str(urdf)
    assert ws._pending_file_dialog is None


def test_native_cancel_imports_nothing_and_clears_stale_gesture(fake_open):
    calls, result = fake_open
    result["value"] = None
    ws = _workspace()
    ws._wheel_request = 3.0
    ws._drag_pos = (10.0, 10.0)
    ws._camera_drag_active = True
    ws._mouse_left_down = True
    ws._pick_pending = True
    ws._context_menu_request = True
    ws._press_in_import_dialog = True
    ws._drag_anchor_pending = True
    ws._splitter_press_pending = True
    ws._on_import_part()

    ws._pump_file_dialog()

    assert ws._pending_part_path is None
    assert ws._pending_plan_import is None
    assert not hasattr(ws, "_loaded_urdf")
    assert ws._wheel_request == 0.0
    assert ws._drag_pos is None
    assert ws._camera_drag_active is False
    assert ws._mouse_left_down is False
    assert ws._pick_pending is False
    assert ws._context_menu_request is False
    assert ws._press_in_import_dialog is False
    assert ws._drag_anchor_pending is False
    assert ws._splitter_press_pending is False
    assert ws._native_dialog_open is False


def test_urdf_status_hint_is_set_on_open():
    ws = _workspace()
    ws._on_import_urdf()
    assert "URDF" in ws._status_hint


# --- fallback DearPyGui dialog when comdlg32 is unavailable ---------------


def test_fallback_stock_dialog_used_when_native_unavailable(monkeypatch):
    monkeypatch.setattr(native_file_dialog, "available", lambda: False)
    ws = _workspace()
    ws._on_import_part()
    ws._pump_file_dialog()
    assert ws._import_dialog_open is True
    assert ws.dpg.shown == ["part_dialog"]
    assert ws.dpg.focused == ["part_dialog"]
    # Legacy DPG callback clears ownership again.
    ws._on_part_selected(None, {"file_path_name": "/tmp/x.stl"})
    assert ws._import_dialog_open is False
    assert ws._pending_part_path == "/tmp/x.stl"


def test_legacy_part_selected_callback_still_defers(tmp_path):
    ws = _workspace()
    part = tmp_path / "legacy.stl"
    part.write_text("solid x\nendsolid x\n", encoding="ascii")
    ws._on_part_selected(None, {"file_path": str(tmp_path), "file_name": "legacy.stl"})
    assert ws._pending_part_path == str(part)


# --- modal input ownership -------------------------------------------------
# Views must not orbit/pan/zoom/pick while a native request is queued or the
# dialog is on the stack, nor while the legacy fallback picker is open.


@pytest.mark.parametrize(
    "state",
    ["pending", "native_open", "legacy_open"],
)
def test_any_dialog_state_owns_the_viewport(state):
    ws = _workspace()
    if state == "pending":
        ws._pending_file_dialog = {"kind": "part", "title": "", "filters": ()}
    elif state == "native_open":
        ws._native_dialog_open = True
    else:
        ws._import_dialog_open = True
    assert ws._import_dialog_active() is True
    ws._scene_widget_rect = lambda: (100.0, 100.0, 800.0, 600.0)
    assert ws._in_scene(500.0, 300.0) is False


def test_closing_every_dialog_flag_restores_input():
    ws = _workspace()
    ws._scene_widget_rect = lambda: (100.0, 100.0, 800.0, 600.0)
    ws._native_dialog_open = True
    assert ws._in_scene(500.0, 300.0) is False
    ws._native_dialog_open = False
    assert ws._in_scene(500.0, 300.0) is True
    ws._distance = 1200.0
    ws._wheel_request = 3.0
    ws._pointer = lambda: (500.0, 300.0)
    ws._canvas_is_frozen = lambda: False
    ws._preview_popout_at = lambda x, y: None
    ws._preview_at = lambda x, y: None
    ws._canvas_overlay_at = lambda x, y: False
    ws._mark_interacting = lambda: None
    ws._pump_wheel()
    assert ws._distance != 1200.0


def test_wheel_while_native_dialog_active_never_zooms():
    ws = _workspace()
    ws._native_dialog_open = True
    ws._distance = 1200.0
    ws._wheel_request = 3.0
    ws._pointer = lambda: (500.0, 300.0)
    ws._preview_at = lambda x, y: pytest.fail("dialog wheel must not reach previews")
    ws._zoom_preview = lambda *a: pytest.fail("dialog wheel must not zoom previews")
    ws._on_reset_view = lambda: pytest.fail("dialog wheel must not reset the view")
    ws._mark_interacting = lambda: pytest.fail("dialog wheel must not arm the camera")
    ws._pump_wheel()
    assert ws._wheel_request == 0.0
    assert ws._distance == 1200.0


def test_shift_wheel_queued_by_wndproc_while_dialog_open_is_discarded():
    ws = _workspace()
    ws._native_dialog_open = True
    ws._distance = 2600.0
    ws._on_horizontal_wheel(2.0)
    assert ws._wheel_request == 2.0
    ws._pump_wheel()
    assert ws._wheel_request == 0.0
    assert ws._distance == 2600.0


def test_drag_while_dialog_open_never_orbits_or_pans():
    ws = _workspace()
    ws._native_dialog_open = True
    ws._pointer = lambda: (520.0, 320.0)
    ws._drag_mouse = ("drag",)
    ws._drag_anchor_pending = True
    ws._mouse_left_down = True
    ws._yaw, ws._pitch = -0.85, 0.42
    ws._in_scene = lambda x, y: pytest.fail("dialog drag must not hit-test the scene")
    ws._pan_camera = lambda *a: pytest.fail("dialog drag must not pan the camera")
    ws._pump_drag()
    assert (ws._yaw, ws._pitch) == (-0.85, 0.42)
    assert ws._camera_drag_active is False
    assert ws._drag_pos is None

    ws._native_dialog_open = False
    ws._press_in_import_dialog = True
    ws._mouse_left_down = False
    ws._mouse_middle_down = True
    ws._drag_anchor_pending = True
    ws._camera_pan_mode = True
    ws._pointer = lambda: (900.0, 400.0)
    ws._pump_drag()
    assert ws._camera_pan_mode is False
    assert ws._drag_pos is None


def test_release_of_click_started_in_dialog_never_arms_a_pick():
    ws = _workspace()
    ws._pick_pending = False
    ws._press_in_import_dialog = True
    ws._on_mouse_release()
    assert ws._pick_pending is False
    assert ws._press_in_import_dialog is False


def test_pick_pending_is_swallowed_while_dialog_active():
    ws = _workspace()
    ws._pick_pending = True
    ws._press_pos = (520.0, 320.0)
    ws._native_dialog_open = True
    ws._in_scene = lambda x, y: pytest.fail("dialog click must not reach the canvas")
    ws._apply = lambda *a, **k: pytest.fail("dialog click must not select an object")
    ws._pump_pick()
    assert ws._press_pos is None


def test_double_click_while_dialog_open_never_resets_the_view():
    ws = _workspace()
    ws._native_dialog_open = True
    ws._on_scene_double_click()
    assert ws._reset_view_hit_in_dialog is True
    # Even if the dialog closes before pump() drains the request, the stamp
    # still owns the double-click.
    ws._native_dialog_open = False
    ws._pointer = lambda: (520.0, 320.0)
    ws._in_scene = lambda x, y: pytest.fail("dialog double-click must not hit scene")
    ws._on_reset_view = lambda: pytest.fail("dialog double-click must not reset view")
    ws._focus_at = lambda x, y: pytest.fail("dialog double-click must not focus")
    ws._pump_keys()
    assert ws._pending_keys == []


def test_right_click_while_dialog_open_never_opens_gizmo_menu():
    ws = _workspace()
    ws._native_dialog_open = True
    ws._context_menu_request = True
    ws._pointer = lambda: pytest.fail("dialog owns right-clicks")
    ws._pump_context_menu()
    assert ws._context_menu_request is False


def test_press_while_dialog_open_never_grabs_a_layout_separator():
    ws = _workspace()
    ws._native_dialog_open = True
    ws._pointer = lambda: (480.0, 400.0)
    ws._splitter_at = lambda x, y: "tree_splitter"
    ws._set_splitter_hot = lambda name: None
    ws._splitter_press_pending = True
    ws._splitter_drag = None
    ws._geometry = lambda: pytest.fail("dialog press must not grab a separator")
    ws._pump_splitter()
    assert ws._splitter_drag is None


def test_escape_cancels_a_still_queued_native_request():
    ws = _workspace()
    ws._pending_file_dialog = {"kind": "part", "title": "", "filters": ()}
    ws._pending_keys.append("escape_frozen_view")
    ws._pump_keys()
    assert ws._pending_file_dialog is None


# --- source contracts -----------------------------------------------------


def test_import_entry_points_use_the_native_queue():
    source = inspect.getsource(studio_gui._StudioWorkspace)
    for call in (
        '_queue_file_dialog("part")',
        '_queue_file_dialog("urdf")',
        '_queue_file_dialog("plan")',
    ):
        assert call in source
    assert "native_file_dialog.open_file(" in source
    # The custom self-drawn picker must stay removed.
    assert "studio_theme_import_dialog" not in source
    assert "_import_dialog_rows" not in source
    assert "import_path_input" not in source


def test_pump_calls_the_dialog_service_outside_callbacks():
    source = inspect.getsource(studio_gui._StudioWorkspace.pump)
    assert '_pump_file_dialog' in source
    # Called before any render stage can run; must not be inside a DPG callback.
    assert source.index("_pump_file_dialog") < source.index("_pump_layout")
