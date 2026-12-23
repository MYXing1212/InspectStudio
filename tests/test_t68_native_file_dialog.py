"""Tests for sim.native_file_dialog (Win32 GetOpenFileNameW wrapper).

No real dialog is opened: the Win32 call is replaced by a scripted double that
inspects the OPENFILENAMEW structure and writes a path back into the caller's
buffer, so the buffer / filter / flag plumbing is verified deterministically.
"""

from __future__ import annotations

import ctypes
import os

import pytest

from sim import native_file_dialog as nfd


def test_open_filename_flags_cover_explorer_and_existence():
    flags = nfd.OPEN_FILENAME_FLAGS
    for bit in (
        nfd.OFN_EXPLORER,
        nfd.OFN_FILEMUSTEXIST,
        nfd.OFN_PATHMUSTEXIST,
        nfd.OFN_NOCHANGEDIR,
        nfd.OFN_HIDEREADONLY,
        nfd.OFN_ENABLESIZING,
    ):
        assert flags & bit == bit


def test_structure_layout_matches_win64_openfilenamew():
    if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
        pytest.skip("x64 Windows structure layout check")
    assert ctypes.sizeof(nfd._OpenFileNameW) == 152


def test_build_filter_pairs_labels_and_patterns():
    text = nfd.build_filter(
        [("模型 (*.stl)", "*.stl;*.obj"), ("所有文件", ["*.*", "*.json"])]
    )
    assert text == (
        "模型 (*.stl)\x00*.stl;*.obj\x00所有文件\x00*.*;*.json\x00"
    )


def test_build_filter_empty_is_empty_string():
    assert nfd.build_filter(()) == ""
    assert nfd.build_filter([("", "")]) == ""


def test_open_file_returns_none_when_native_unavailable(monkeypatch):
    monkeypatch.setattr(nfd, "_get_open_file_name", lambda: None)
    assert nfd.available() is False
    assert nfd.open_file(title="t", filters=()) is None


def test_open_file_passes_options_and_reads_confirmed_path(monkeypatch, tmp_path):
    part = tmp_path / "part.stl"
    part.write_text("solid x\nendsolid x\n", encoding="ascii")
    seen = {}

    def fake_get():
        def fake_call(ptr):
            ofn = ctypes.cast(ptr, ctypes.POINTER(nfd._OpenFileNameW)).contents
            seen["flags"] = ofn.Flags
            seen["nFilterIndex"] = ofn.nFilterIndex
            seen["nMaxFile"] = ofn.nMaxFile
            seen["title"] = ctypes.wstring_at(ofn.lpstrTitle)
            expected_filter = (
                "模型 (*.stl)\x00*.stl\x00所有文件 (*.*)\x00*.*\x00"
            )
            # Embedded NULs terminate wstring_at unless a length is given.
            seen["filter"] = ctypes.wstring_at(
                ofn.lpstrFilter, len(expected_filter)
            )
            seen["initial_dir"] = (
                ctypes.wstring_at(ofn.lpstrInitialDir)
                if ofn.lpstrInitialDir else None
            )
            seen["owner"] = ofn.hwndOwner
            # Read the pre-filled buffer, then simulate the user's choice.
            buf = (ctypes.c_wchar * ofn.nMaxFile).from_address(ofn.lpstrFile)
            seen["prefill"] = ctypes.wstring_at(ctypes.addressof(buf))
            text = str(part)
            for index, char in enumerate(text):
                buf[index] = char
            buf[len(text)] = "\0"
            return 1

        return fake_call

    monkeypatch.setattr(nfd, "_get_open_file_name", fake_get)
    result = nfd.open_file(
        title="选择工件",
        filters=[("模型 (*.stl)", "*.stl"), ("所有文件 (*.*)", "*.*")],
        initial_dir=str(tmp_path),
        initial_name="default.stl",
        owner_hwnd=1234,
    )
    assert result == os.path.normpath(str(part))
    assert seen["title"] == "选择工件"
    assert seen["filter"] == "模型 (*.stl)\x00*.stl\x00所有文件 (*.*)\x00*.*\x00"
    assert seen["initial_dir"] == str(tmp_path)
    assert seen["prefill"] == "default.stl"
    assert seen["owner"] == 1234
    assert seen["nFilterIndex"] == 1
    assert seen["nMaxFile"] == nfd._FILE_BUFFER_CHARS
    assert seen["flags"] == nfd.OPEN_FILENAME_FLAGS


def test_open_file_cancel_returns_none(monkeypatch):
    def fake_get():
        return lambda ptr: 0

    monkeypatch.setattr(nfd, "_get_open_file_name", fake_get)
    assert nfd.open_file(title="t", filters=[("x", "*.x")]) is None


def test_open_file_kills_exceptions_from_the_dialog_call(monkeypatch):
    def fake_get():
        def boom(ptr):
            raise OSError("shell unavailable")

        return boom

    monkeypatch.setattr(nfd, "_get_open_file_name", fake_get)
    assert nfd.open_file(title="t") is None


def test_initial_dir_only_passed_when_directory_exists(monkeypatch, tmp_path):
    seen = {}

    def fake_get():
        def fake_call(ptr):
            ofn = ctypes.cast(ptr, ctypes.POINTER(nfd._OpenFileNameW)).contents
            seen["has_dir"] = bool(ofn.lpstrInitialDir)
            return 0

        return fake_call

    monkeypatch.setattr(nfd, "_get_open_file_name", fake_get)
    assert nfd.open_file(title="t", initial_dir=str(tmp_path / "missing")) is None
    assert seen["has_dir"] is False
