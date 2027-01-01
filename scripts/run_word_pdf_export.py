#!/usr/bin/env python3
# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export manuscript and supplementary DOCX to PDF through Word COM.

Runs natively in Python via ctypes COM IDispatch (no PowerShell subprocess, so it
is immune to execution-policy blocks, shell escaping issues and PowerShell tool
sandbox timeouts). Clears Word Resiliency DisabledItems/StartupItems via winreg,
uses a single shared Word instance with read-only Open and the minimal 2-argument
ExportAsFixedFormat recipe (wdExportFormatPDF = 17), and always calls Quit() in
finally. If a target PDF is transiently locked by an external viewer, retries up
to 4 times with a short backoff.

`scripts/export_paper_pdf.ps1` remains available as a manual interactive fallback.
"""
from __future__ import annotations

import ctypes
import time
import winreg
from ctypes import POINTER, Structure, byref, c_long, c_ulong, c_ulonglong, c_ushort, c_void_p, c_wchar_p
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VT_I4 = 3
VT_BOOL = 11
VT_BSTR = 8
DISPATCH_METHOD = 0x1
DISPATCH_PROPERTYGET = 0x2
DISPATCH_PROPERTYPUT = 0x4

_CLSID_WORD_D = (0x000209FF, 0x0000, 0x0000, (0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46))
_IID_IDISPATCH_D = (0x00020400, 0x0000, 0x0000, (0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46))


class _GUID(Structure):
    _fields_ = [("Data1", c_ulong), ("Data2", c_ushort), ("Data3", c_ushort), ("Data4", ctypes.c_ubyte * 8)]


class _Variant(Structure):
    # x64 VARIANT is 24 bytes (8-byte header + 16-byte union containing DECIMAL)
    _fields_ = [
        ("vt", c_ushort),
        ("wReserved1", c_ushort),
        ("wReserved2", c_ushort),
        ("wReserved3", c_ushort),
        ("val", c_ulonglong),
        ("val2", c_ulonglong),
    ]


class _DispParams(Structure):
    _fields_ = [
        ("rgvarg", POINTER(_Variant)),
        ("rgdispidNamedArgs", POINTER(c_long)),
        ("cArgs", c_ulong),
        ("cNamedArgs", c_ulong),
    ]


class _ExcepInfo(Structure):
    _fields_ = [
        ("wCode", c_ushort),
        ("wReserved", c_ushort),
        ("bstrSource", c_wchar_p),
        ("bstrDescription", c_wchar_p),
        ("bstrHelpFile", c_wchar_p),
        ("dwHelpContext", c_ulong),
        ("pvReserved", c_void_p),
        ("pfnDeferredFillIn", c_void_p),
        ("scode", c_long),
    ]


def clear_word_resiliency() -> None:
    for sub in ("DisabledItems", "StartupItems"):
        key_path = rf"Software\Microsoft\Office\16.0\Word\Resiliency\{sub}"
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path, 0, winreg.KEY_SET_VALUE | winreg.KEY_QUERY_VALUE) as k:
                vals = []
                i = 0
                while True:
                    try:
                        name, _v, _t = winreg.EnumValue(k, i)
                        vals.append(name)
                        i += 1
                    except OSError:
                        break
                for name in vals:
                    winreg.DeleteValue(k, name)
        except FileNotFoundError:
            pass


class _WordCOM:
    def __init__(self) -> None:
        self.ole32 = ctypes.windll.ole32
        self.oleaut = ctypes.windll.oleaut32
        self.oleaut.SysAllocString.restype = c_void_p
        self.oleaut.SysAllocString.argtypes = [c_wchar_p]
        self.oleaut.SysFreeString.argtypes = [c_void_p]
        hr = self.ole32.CoInitializeEx(None, 0x2)  # COINIT_APARTMENTTHREADED
        if hr not in (0, 1):
            hr = self.ole32.CoInitializeEx(None, 0x0)
        clsid = self._guid(*_CLSID_WORD_D)
        iid = self._guid(*_IID_IDISPATCH_D)
        self.word = c_void_p()
        hr = self.ole32.CoCreateInstance(byref(clsid), None, 4, byref(iid), byref(self.word))
        if hr != 0:
            raise RuntimeError(f"CoCreateInstance(Word.Application) failed: hr=0x{hr & 0xffffffff:08x}")

    @staticmethod
    def _guid(d1, d2, d3, d4) -> _GUID:
        g = _GUID()
        g.Data1, g.Data2, g.Data3 = d1, d2, d3
        for i in range(8):
            g.Data4[i] = d4[i]
        return g

    @staticmethod
    def _fn_at(obj_ptr, idx, restype, *argtypes):
        vtbl = ctypes.cast(obj_ptr, POINTER(POINTER(c_void_p))).contents
        return ctypes.WINFUNCTYPE(restype, c_void_p, *argtypes)(vtbl[idx])

    def _dispid(self, obj_ptr, name: str) -> int:
        dispid = c_long()
        fn = self._fn_at(obj_ptr, 5, c_long, POINTER(_GUID), POINTER(c_wchar_p), c_ulong, c_ulong, POINTER(c_long))
        nm = c_wchar_p(name)
        hr = fn(obj_ptr, byref(self._guid(0, 0, 0, [0] * 8)), byref(nm), 1, 0x409, byref(dispid))
        if hr != 0:
            raise RuntimeError(f"GetIDsOfNames({name}) failed: hr=0x{hr & 0xffffffff:08x}")
        return dispid.value

    def _variant(self, val) -> _Variant:
        v = _Variant()
        if isinstance(val, bool):
            v.vt = VT_BOOL
            v.val = 0xFFFF if val else 0
        elif isinstance(val, int):
            v.vt = VT_I4
            v.val = val & 0xFFFFFFFF
        elif isinstance(val, str):
            v.vt = VT_BSTR
            v.val = self.oleaut.SysAllocString(val)
        else:
            raise TypeError(f"Unsupported COM variant type: {type(val)}")
        return v

    def _call(self, obj_ptr, dispid: int, args, flags: int, named_arg=None):
        varray = (_Variant * max(len(args), 1))()
        bstrs = []
        for i, a in enumerate(reversed(args)):
            v = self._variant(a)
            varray[i] = v
            if v.vt == VT_BSTR:
                bstrs.append(v.val)
        dp = _DispParams()
        dp.rgvarg = varray
        named_arr = (c_long * 1)(named_arg) if named_arg is not None else None
        dp.rgdispidNamedArgs = named_arr
        dp.cArgs = len(args)
        dp.cNamedArgs = 1 if named_arg is not None else 0
        res = _Variant()
        ei = _ExcepInfo()
        fn = self._fn_at(
            obj_ptr, 6, c_long, c_long, POINTER(_GUID), c_ulong, c_ulong,
            POINTER(_DispParams), POINTER(_Variant), POINTER(_ExcepInfo), c_void_p,
        )
        try:
            hr = fn(obj_ptr, dispid, byref(self._guid(0, 0, 0, [0] * 8)), 0x409, flags, byref(dp), byref(res), byref(ei), None)
            if hr != 0:
                desc = ei.bstrDescription or ""
                raise RuntimeError(f"COM Invoke failed (hr=0x{hr & 0xffffffff:08x}): {desc}")
            if res.vt == 9:  # VT_DISPATCH
                return c_void_p(res.val)
            return res.val
        finally:
            for b in bstrs:
                self.oleaut.SysFreeString(b)

    def invoke(self, obj_ptr, name: str, args=()):
        return self._call(obj_ptr, self._dispid(obj_ptr, name), args, DISPATCH_METHOD | DISPATCH_PROPERTYGET)

    def put(self, obj_ptr, name: str, val) -> None:
        self._call(obj_ptr, self._dispid(obj_ptr, name), (val,), DISPATCH_PROPERTYPUT, named_arg=-3)

    def release(self, obj_ptr) -> None:
        self._fn_at(obj_ptr, 2, c_ulong)(obj_ptr)

    def export_jobs(self, jobs: list[tuple[Path, Path]]) -> None:
        self.put(self.word, "Visible", False)
        self.put(self.word, "DisplayAlerts", 0)
        docs = self.invoke(self.word, "Documents")
        try:
            for docx, pdf in jobs:
                pdf.parent.mkdir(parents=True, exist_ok=True)
                last_err: Exception | None = None
                for attempt in range(1, 5):
                    t0 = time.time()
                    doc = self.invoke(docs, "Open", (str(docx), False, True))
                    try:
                        self.invoke(doc, "ExportAsFixedFormat", (str(pdf), 17))
                        pages = self.invoke(doc, "ComputeStatistics", (2,))
                        dt = time.time() - t0
                        print(f"Exported: {pdf} (pages={pages}, size={pdf.stat().st_size}, seconds={dt:.1f})", flush=True)
                        last_err = None
                    except Exception as exc:  # noqa: BLE001
                        last_err = exc
                    finally:
                        try:
                            self.invoke(doc, "Close", (0,))
                        except Exception:  # noqa: BLE001
                            pass
                        self.release(doc)
                    if last_err is None:
                        break
                    print(f"Attempt {attempt} failed for {pdf}: {last_err}; retrying...", flush=True)
                    time.sleep(2.0 * attempt)
                if last_err is not None:
                    raise last_err
        finally:
            self.release(docs)

    def close(self) -> None:
        try:
            self.invoke(self.word, "Quit")
        except Exception:  # noqa: BLE001
            pass
        self.release(self.word)
        self.ole32.CoUninitialize()


def main() -> int:
    clear_word_resiliency()
    root = ROOT / "paper" / "infofield_mif_arm"
    jobs = [
        (root / "manuscript" / "MIF_ARM_Manuscript.docx", root / "manuscript" / "MIF_ARM_Manuscript.pdf"),
        (root / "supplementary" / "Supplementary_Information.docx", root / "supplementary" / "Supplementary_Information.pdf"),
    ]
    w = _WordCOM()
    try:
        w.export_jobs(jobs)
    finally:
        w.close()
        clear_word_resiliency()
    for _docx, p in jobs:
        if not p.exists() or p.stat().st_size < 10000:
            raise RuntimeError(f"PDF missing or too small: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
