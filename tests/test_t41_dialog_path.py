"""T41: file-dialog callbacks must read the path DearPyGui 2.3.1 actually sends.

The importer looked for ``file_path``, but DPG 2.3.1 only provides
``file_path_name``.  In the real GUI the path came back empty, so nothing was
imported and the "尚未导入工件" card stayed on screen.  The unit-test double in
T10 used the old key, which let the bug through.  These tests pin both shapes.
"""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import studio_gui  # noqa: E402


def test_dialog_path_reads_dpg_231_full_path_key():
    data = {
        "file_path_name": "C:/work/bracket.stl",
        "file_name": "bracket.stl",
        "current_path": "C:/work",
        "current_filter": ".*",
        "selections": {},
    }
    assert studio_gui._dialog_path(data) == "C:/work/bracket.stl"


def test_dialog_path_reads_legacy_directory_plus_name():
    # Old DPG builds and the T10 unit-test double: file_path is a directory.
    import os
    data = {"file_path": "/tmp/parts", "file_name": "part.stl"}
    assert studio_gui._dialog_path(data) == os.path.join("/tmp/parts", "part.stl")


def test_dialog_path_reads_current_path_when_full_key_missing():
    import os
    data = {"file_name": "scan.step", "current_path": "/data/scans", "selections": {}}
    assert studio_gui._dialog_path(data) == os.path.join("/data/scans", "scan.step")


def test_dialog_path_accepts_plain_string_and_rejects_empty():
    assert studio_gui._dialog_path("/tmp/a.stl") == "/tmp/a.stl"
    assert studio_gui._dialog_path(None) == ""
    assert studio_gui._dialog_path({}) == ""


def test_dialog_path_does_not_double_join_a_full_path():
    # file_path_name already contains the leaf; file_name must not be appended.
    data = {"file_path_name": "/data/a.stl", "file_name": "a.stl"}
    assert studio_gui._dialog_path(data) == "/data/a.stl"


def test_part_selected_queues_real_dpg_231_payload():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._pending_part_path = None
    ws._on_part_selected(None, {
        "file_path_name": "C:/parts/bracket.stl",
        "file_name": "bracket.stl",
        "current_path": "C:/parts",
        "selections": {},
    })
    assert ws._pending_part_path == "C:/parts/bracket.stl"


def test_urdf_selected_loads_real_dpg_231_payload():
    seen = []
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._load_urdf = seen.append
    ws._on_urdf_selected(None, {
        "file_path_name": "C:/robots/arm.urdf",
        "file_name": "arm.urdf",
        "current_path": "C:/robots",
        "selections": {},
    })
    assert seen == ["C:/robots/arm.urdf"]


def test_capture_saved_reads_real_dpg_231_payload():
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws._capture_result = {"image": None}
    ws._log_event = lambda *a, **k: None
    ws._status_hint = ""
    ws._sync_capture_panel = lambda: None
    ws._refresh_labels = lambda: None
    saved = {}

    class _FakePILImage:
        @staticmethod
        def fromarray(_arr):
            return types.SimpleNamespace(save=lambda path: saved.setdefault("path", path))

    import PIL.Image
    original = PIL.Image.fromarray
    PIL.Image.fromarray = _FakePILImage.fromarray
    try:
        ws._on_capture_saved(None, {
            "file_path_name": "C:/out/frame.png",
            "file_name": "frame.png",
            "current_path": "C:/out",
            "selections": {},
        })
    finally:
        PIL.Image.fromarray = original
    assert saved["path"] == Path("C:/out/frame.png")
