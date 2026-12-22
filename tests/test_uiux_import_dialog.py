"""Tests for the themed workpiece import browser.

The stock DearPyGui file dialog in the original screenshot had bright blue
chrome, grey square buttons and wasted its list on dot-directories.  The
replacement is a workspace-owned window, so these tests pin the *behaviour*
that makes it a drop-in: same tag, same deferred path callback, and no
regression to F7 / toolbar / empty-state entry points.
"""

from __future__ import annotations

import inspect
import os
import time
import types

import pytest

from sim import studio_gui, studio_state


class _BrowserDpg:
    """Small DPG double: only the calls the picker makes."""

    def __init__(self, values=None):
        self.values = dict(values or {})
        self.shown = []
        self.hidden = []
        self.focused = []
        self.set_calls = []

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
        self.set_calls.append((tag, value))


def _workspace(values=None):
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.dpg = _BrowserDpg(values)
    ws.state = studio_state.StudioState()
    ws._status_hint = ""
    ws._pending_part_path = None
    ws._import_dialog_open = False
    ws._import_dialog_dir = ""
    ws._import_dialog_selection = None
    ws._import_row_tags = []
    ws._import_last_click_tag = None
    ws._import_last_click_t = 0.0
    ws._refresh_labels = lambda: None
    ws._pending_keys = []
    return ws


def _tree(tmp_path, names):
    for name in names:
        path = tmp_path / name
        if name.endswith("/"):
            path.mkdir(exist_ok=True)
        else:
            path.write_text("solid x\nendsolid x\n", encoding="ascii")
    return str(tmp_path)


# --- pure browser helpers -------------------------------------------------


def test_import_rows_list_directories_first_and_supported_models_only(tmp_path):
    directory = _tree(
        tmp_path,
        [".git/", ".venv/", "notes.txt", "b.STL", "a.stl", "part.obj", "robot.step"],
    )
    rows = studio_gui._import_dialog_rows(directory)
    names = [row["name"] for row in rows]
    assert names == ["a.stl", "b.STL", "part.obj", "robot.step"]
    assert all(not name.startswith(".") for name in names)
    assert "notes.txt" not in names
    assert all(row["is_dir"] is False for row in rows)


def test_import_rows_include_directories_and_hidden_on_request(tmp_path):
    directory = _tree(tmp_path, ["models/", ".hidden/", "part.ply"])
    rows = studio_gui._import_dialog_rows(directory)
    assert [row["name"] for row in rows] == ["models", "part.ply"]
    all_rows = studio_gui._import_dialog_rows(directory, include_hidden=True)
    assert [row["name"] for row in all_rows] == [".hidden", "models", "part.ply"]
    assert all_rows[0]["is_dir"] is True


def test_import_filter_by_query_and_format():
    rows = [
        {"name": "bracket.stl", "ext": ".stl", "is_dir": False},
        {"name": "shell.STEP", "ext": ".step", "is_dir": False},
        {"name": "scan.igs", "ext": ".igs", "is_dir": False},
        {"name": "models", "ext": "", "is_dir": True},
    ]
    assert [r["name"] for r in studio_gui._import_dialog_filter(rows, "brack")] == [
        "bracket.stl"
    ]
    # Format filtering keeps folders visible so the operator can still navigate.
    assert [r["name"] for r in studio_gui._import_dialog_filter(rows, "", "STL")] == [
        "bracket.stl",
        "models",
    ]
    assert [r["name"] for r in studio_gui._import_dialog_filter(rows, "", "STEP / IGES")] == [
        "shell.STEP",
        "scan.igs",
        "models",
    ]


def test_import_size_and_time_labels_are_compact():
    assert studio_gui._import_size_label(512) == "512 B"
    assert studio_gui._import_size_label(2048) == "2.0 KB"
    assert studio_gui._import_size_label(3 * 1024 * 1024) == "3.0 MB"
    assert "/" in studio_gui._import_time_label(time.time())


# --- window behaviour -----------------------------------------------------


def test_open_import_uses_the_custom_window_tag():
    ws = _workspace()
    ws._on_import_part()
    assert ws.dpg.shown == ["part_dialog"]
    assert ws._import_dialog_open is True
    assert "STL" in ws._status_hint


def test_confirm_defers_a_valid_model_and_hides_the_window(tmp_path):
    directory = _tree(tmp_path, ["part.stl"])
    part = os.path.join(directory, "part.stl")
    ws = _workspace(
        {
            "import_path_input": directory,
            "import_filename_input": "part.stl",
            "import_search_input": "",
            "import_format_combo": "全部",
            "import_hidden_chk": False,
        }
    )
    ws._import_dialog_dir = directory
    ws._import_dialog_open = True
    ws._on_import_confirm()
    assert ws._pending_part_path == part
    assert ws.dpg.hidden == ["part_dialog"]
    assert ws._import_dialog_open is False


def test_confirm_rejects_unsupported_or_missing_file(tmp_path):
    directory = _tree(tmp_path, ["notes.txt"])
    ws = _workspace(
        {
            "import_path_input": directory,
            "import_filename_input": "notes.txt",
            "import_search_input": "",
            "import_format_combo": "全部",
            "import_hidden_chk": False,
        }
    )
    ws._import_dialog_dir = directory
    ws._import_dialog_open = True
    ws._on_import_confirm()
    assert ws._pending_part_path is None
    assert ws._import_dialog_open is True
    assert "不受支持" in ws._status_hint


def test_row_double_click_activates_directory_then_file(tmp_path):
    directory = _tree(tmp_path, ["models/"])
    child = os.path.join(directory, "models")
    part = os.path.join(child, "part.stl")
    with open(part, "w", encoding="ascii") as handle:
        handle.write("solid x\nendsolid x\n")
    ws = _workspace(
        {
            "import_path_input": directory,
            "import_filename_input": "",
            "import_search_input": "",
            "import_format_combo": "全部",
            "import_hidden_chk": False,
        }
    )
    ws._import_dialog_dir = directory
    row_dir = {"name": "models", "path": child, "is_dir": True}
    # Two clicks on the same row inside the activation window.
    ws._on_import_row_click("import_row_0", True, row_dir)
    assert ws._import_dialog_dir == directory
    ws._on_import_row_click("import_row_0", True, row_dir)
    assert ws._import_dialog_dir == child

    row_file = {"name": "part.stl", "path": part, "is_dir": False}
    ws._on_import_row_click("import_row_1", True, row_file)
    ws._on_import_row_click("import_row_1", True, row_file)
    assert ws._pending_part_path == part


def test_escape_closes_import_before_frozen_canvas():
    ws = _workspace()
    ws._import_dialog_open = True
    ws._capture_view_active = True
    ws._canvas_freeze = object()
    ws._return_to_3d_scene = lambda: pytest.fail("Esc must belong to the picker")
    ws._pending_keys.append("escape_frozen_view")
    ws._pump_keys()
    assert ws._import_dialog_open is False
    assert ws.dpg.hidden == ["part_dialog"]


def test_enter_only_confirms_while_import_is_open(tmp_path):
    directory = _tree(tmp_path, ["part.stl"])
    part = os.path.join(directory, "part.stl")
    ws = _workspace(
        {
            "import_filename_input": "part.stl",
            "import_path_input": directory,
            "import_search_input": "",
            "import_format_combo": "全部",
            "import_hidden_chk": False,
        }
    )
    ws._import_dialog_dir = directory
    ws._pending_keys.append("import_dialog_enter")
    ws._pump_keys()
    assert ws._pending_part_path is None, "closed picker must swallow Enter"
    ws._import_dialog_open = True
    ws._pending_keys.append("import_dialog_enter")
    ws._pump_keys()
    assert ws._pending_part_path == part


def test_legacy_part_selected_callback_still_defers(tmp_path):
    ws = _workspace()
    part = tmp_path / "legacy.stl"
    part.write_text("solid x\nendsolid x\n", encoding="ascii")
    ws._on_part_selected(None, {"file_path": str(tmp_path), "file_name": "legacy.stl"})
    assert ws._pending_part_path == str(part)


# --- modal input ownership -------------------------------------------------
# The picker is a modal window, but DearPyGui's drag / wheel / double-click /
# right-click handlers are registered at viewport scope and keep firing while
# it is open.  Operating the picker (moving it, dragging its scrollbar or
# table rows, wheeling its list) must never transform the main view behind it.


def test_window_close_hook_keeps_modal_flag_in_sync():
    ws = _workspace()
    source = inspect.getsource(studio_gui._StudioWorkspace._build_part_import_dialog)
    assert "on_close=self._on_import_dialog_closed" in source
    ws._import_dialog_open = True
    ws._on_import_dialog_closed()
    assert ws._import_dialog_open is False


def test_open_picker_owns_the_scene_hit_test():
    ws = _workspace()
    ws._scene_widget_rect = lambda: (100.0, 100.0, 800.0, 600.0)
    assert ws._in_scene(500.0, 300.0) is True
    ws._import_dialog_open = True
    assert ws._in_scene(500.0, 300.0) is False


def test_wheel_while_picker_open_never_zooms_scene_or_preview():
    ws = _workspace()
    ws._import_dialog_open = True
    ws._distance = 1200.0
    ws._wheel_request = 3.0
    ws._pointer = lambda: (500.0, 300.0)
    ws._preview_at = lambda x, y: pytest.fail("picker wheel must not reach previews")
    ws._zoom_preview = lambda *a: pytest.fail("picker wheel must not zoom previews")
    ws._on_reset_view = lambda: pytest.fail("picker wheel must not reset the view")
    ws._mark_interacting = lambda: pytest.fail("picker wheel must not arm the camera")
    ws._pump_wheel()
    assert ws._wheel_request == 0.0, "stale delta must not leak after the picker closes"
    assert ws._distance == 1200.0


def test_shift_wheel_queued_by_wndproc_while_picker_open_is_discarded():
    """WM_MOUSEHWHEEL bypasses DPG items and queues _wheel_request directly."""
    ws = _workspace()
    ws._import_dialog_open = True
    ws._distance = 2600.0
    ws._on_horizontal_wheel(2.0)
    assert ws._wheel_request == 2.0
    ws._pump_wheel()
    assert ws._wheel_request == 0.0
    assert ws._distance == 2600.0


def test_drag_on_picker_never_orbits_or_pans_the_main_view():
    ws = _workspace()
    ws._import_dialog_open = True
    ws._pointer = lambda: (520.0, 320.0)
    ws._drag_mouse = ("drag",)
    ws._drag_anchor_pending = True
    ws._mouse_left_down = True
    ws._yaw, ws._pitch = -0.85, 0.42
    ws._in_scene = lambda x, y: pytest.fail("picker drag must not hit-test the scene")
    ws._pan_camera = lambda *a: pytest.fail("picker drag must not pan the camera")
    ws._pump_drag()
    assert (ws._yaw, ws._pitch) == (-0.85, 0.42)
    assert ws._camera_drag_active is False
    assert ws._drag_pos is None

    # A middle-drag that began on the picker stays owned even after the
    # pointer leaves it (e.g. the picker was closed mid-gesture).
    ws._import_dialog_open = False
    ws._press_in_import_dialog = True
    ws._mouse_left_down = False
    ws._mouse_middle_down = True
    ws._drag_anchor_pending = True
    ws._camera_pan_mode = True
    ws._pointer = lambda: (900.0, 400.0)
    ws._pump_drag()
    assert ws._camera_pan_mode is False
    assert ws._drag_pos is None


def test_release_of_a_click_started_on_picker_never_arms_a_pick():
    ws = _workspace()
    ws._pick_pending = False
    ws._import_dialog_open = False  # already closed by confirm / cancel callback
    ws._press_in_import_dialog = True
    ws._on_mouse_release()
    assert ws._pick_pending is False
    assert ws._press_in_import_dialog is False


def test_confirm_click_is_not_replayed_as_a_scene_pick_after_close():
    ws = _workspace()
    ws._pick_pending = True
    ws._press_pos = (520.0, 320.0)
    ws._press_in_import_dialog = True
    ws._in_scene = lambda x, y: pytest.fail("confirm click must not reach the canvas")
    ws._apply = lambda *a, **k: pytest.fail("confirm click must not select an object")
    ws._pump_pick()
    assert ws._press_pos is None


def test_double_click_on_picker_never_resets_or_focuses_the_view():
    ws = _workspace()
    ws._import_dialog_open = True
    ws._on_scene_double_click()
    assert ws._reset_view_hit_in_dialog is True
    # Activating a file closes the picker before pump() drains the request.
    ws._import_dialog_open = False
    ws._pointer = lambda: (520.0, 320.0)
    ws._in_scene = lambda x, y: pytest.fail("picker double-click must not hit the scene")
    ws._on_reset_view = lambda: pytest.fail("picker double-click must not reset the view")
    ws._focus_at = lambda x, y: pytest.fail("picker double-click must not focus")
    ws._pump_keys()
    assert ws._pending_keys == []


def test_right_click_inside_picker_never_opens_the_gizmo_menu():
    ws = _workspace()
    ws._import_dialog_open = True
    ws._context_menu_request = True
    ws._pointer = lambda: pytest.fail("picker owns right-clicks")
    ws._pump_context_menu()
    assert ws._context_menu_request is False


def test_press_on_picker_never_grabs_a_layout_separator():
    ws = _workspace()
    ws._import_dialog_open = True
    ws._pointer = lambda: (480.0, 400.0)
    ws._splitter_at = lambda x, y: "tree_splitter"
    ws._set_splitter_hot = lambda name: None
    ws._splitter_press_pending = True
    ws._splitter_drag = None
    ws._geometry = lambda: pytest.fail("picker press must not grab a separator")
    ws._pump_splitter()
    assert ws._splitter_drag is None


def test_picker_closed_flag_lets_the_view_receive_input_again():
    ws = _workspace()
    ws._scene_widget_rect = lambda: (100.0, 100.0, 800.0, 600.0)
    ws._import_dialog_open = True
    assert ws._in_scene(500.0, 300.0) is False
    ws._on_import_cancel()
    assert ws._in_scene(500.0, 300.0) is True
    ws._distance = 2600.0
    ws._wheel_request = 2.0
    ws._pointer = lambda: (500.0, 300.0)
    ws._canvas_is_frozen = lambda: False
    ws._in_scene = lambda x, y: True
    ws._preview_popout_at = lambda x, y: None
    ws._preview_at = lambda x, y: None
    ws._canvas_overlay_at = lambda x, y: False
    ws._mark_interacting = lambda: None
    ws._pump_wheel()
    assert ws._distance == 2440.0


# --- source contracts -----------------------------------------------------


def test_tree_panel_no_longer_builds_a_native_part_file_dialog():
    source = open(studio_gui.__file__, encoding="utf-8").read()
    build = source.split("def _build_part_import_dialog", 1)[0]
    assert 'tag="part_dialog"' not in build.split("def _build_tree_panel", 1)[-1]
    assert "studio_theme_import_dialog" in source
    assert "studio_theme_import_row" in source
    assert "INSPECT_STUDIO_IMPORT_DIALOG" in source
