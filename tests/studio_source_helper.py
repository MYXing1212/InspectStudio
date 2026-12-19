# SPDX-License-Identifier: Apache-2.0
"""Source text of the Studio workspace for structural (grep-style) tests.

``_StudioWorkspace`` is split across ``sim/studio_gui.py`` and its mixin
modules (2026-12-20 audit, D5).  Tests that assert on source text read all of
them through this helper instead of hard-coding one file.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]

#: Every file that holds ``_StudioWorkspace`` code, main module first.
STUDIO_SOURCE_FILES = (
    "studio_gui.py",
    "studio_layout_mixin.py",
    "studio_replan_mixin.py",
    "studio_tree_mixin.py",
    "studio_preview_mixin.py",
    "studio_constants.py",
)


def studio_chunks() -> List[str]:
    """One text per source file, in :data:`STUDIO_SOURCE_FILES` order."""
    return [
        (ROOT / "sim" / name).read_text(encoding="utf-8-sig")
        for name in STUDIO_SOURCE_FILES
    ]


def studio_source() -> str:
    """All workspace source files joined into one text."""
    return "\n".join(studio_chunks())


def source_between(start: str, end: str) -> str:
    """Text from ``start`` up to ``end`` inside the file that contains ``start``.

    When ``end`` lives in another file (the next method moved to a mixin), the
    slice stops at the next method definition instead, so a negative
    assertion never scans unrelated code.
    """
    for chunk in studio_chunks():
        left = chunk.find(start)
        if left < 0:
            continue
        right = chunk.find(end, left)
        if right < 0:
            following = chunk.find("\n    def ", left + len(start))
            right = following if following >= 0 else len(chunk)
        return chunk[left:right]
    raise ValueError(f"{start!r} not found in the Studio sources")
