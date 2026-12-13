"""T40: OS file drag-and-drop feeds the same deferred import as the dialog.

The WndProc itself needs a real Win32 window, so the tests cover the *pure*
selection/hit logic and the pump bridge on a bare workspace object.  Windows
installation is verified structurally (guarded, restore-on-dispose) rather
than by synthesising Explorer messages.
"""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import file_drop, studio_gui  # noqa: E402


EXTS = (".stl", ".obj", ".ply", ".step", ".stp", ".iges", ".igs")


def test_available_is_boolean_and_pure_helpers_are_case_insensitive():
    assert isinstance(file_drop.available(), bool)
    assert file_drop.is_supported_part("PART.STL", EXTS)
    assert file_drop.is_supported_part("part.step", EXTS)
    assert not file_drop.is_supported_part("notes.txt", EXTS)
    assert not file_drop.is_supported_part("part.stl.bak", EXTS)


def test_pick_part_is_deterministic_and_rejects_unsupported_only():
    assert file_drop.pick_part(["a.txt", "b.igs"], EXTS) == "b.igs"
    assert file_drop.pick_part(["a.txt"], EXTS) is None
    assert file_drop.pick_part([], EXTS) is None
    # First supported path wins; never reorder a drop batch.
    assert file_drop.pick_part(["z.obj", "a.stl"], EXTS) == "z.obj"


def test_drop_callback_only_queues_paths():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._pending_drops = []
    ws._on_files_dropped(["a.stl", "b.txt"])
    assert ws._pending_drops == ["a.stl", "b.txt"]
    ws._on_files_dropped([])
    assert ws._pending_drops == ["a.stl", "b.txt"]


def test_pump_drops_feeds_deferred_import_slot():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._pending_drops = ["readme.txt", "part.step"]
    ws._status_hint = ""
    ws._refresh_labels = lambda: None
    ws._pump_drops()
    assert ws._pending_part_path == "part.step"
    assert ws._pending_drops == []


def test_pump_drops_rejects_unsupported_with_hint():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._pending_drops = ["readme.txt"]
    ws._status_hint = ""
    ws._refresh_labels = lambda: None
    ws._pump_drops()
    assert not hasattr(ws, "_pending_part_path")
    assert "不是工件格式" in ws._status_hint
    assert ws._pending_drops == []


def test_install_is_noop_without_handle_and_dispose_restores_hook():
    # No OS window in a unit test: install must fail soft, never raise.
    hook = file_drop.WinFileDrop(0, lambda paths: None)
    assert hook.install() is False
    assert hook.installed is False
    hook.uninstall()  # idempotent, must not raise

    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._playing = True
    ws._kin_demo = True
    ws._traj_player = object()
    ws._gizmo_drag = object()
    ws._replan_future = None
    ws._replan_executor = None
    ws._file_drop = hook
    ws.dispose()
    assert ws._file_drop is None
    assert hook.installed is False


def test_drop_wiring_present_in_source():
    src = Path(studio_gui.__file__).read_text(encoding="utf-8")
    assert "_install_file_drop" in src
    assert "_pump_drops" in src
    assert "DragAcceptFiles" in Path(file_drop.__file__).read_text(encoding="utf-8")
    assert "dpg.show_viewport()" in src
