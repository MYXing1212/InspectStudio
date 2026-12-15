# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Timeline score heatmap: per-station totals as a picture, plus hit testing.

A list of numbers cannot answer "where does this plan go wrong"; a strip of
coloured cells can.  The image is built here as plain numpy so it can be
verified without a GPU or a window, and the panel uploads it to a dynamic
texture exactly like the other generated pictures in the studio.

Layout (top to bottom), one column per recorded key:

``total``
    26 px, the weighted total, coloured by grade.
``sub`` (four rows)
    9 px each: collision, tracker, coverage, continuity, in the same order as
    the panel.  A dimension that was not measured is drawn in the muted grey
    instead of a score colour -- "no data" must not look like "bad score".
``axis``
    4 px of separators and the current-station marker.

Every cell also carries a one-pixel top highlight when it is the current key,
so "where am I" survives a colour-blind reading of the same strip.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from sim import pose_score, studio_ui

__all__ = [
    "AXIS_H",
    "CELL_W",
    "SUB_H",
    "TOTAL_H",
    "cell_at",
    "describe",
    "legend_swatches",
    "strip_image",
    "strip_size",
]

CELL_W = 14
TOTAL_H = 26
SUB_H = 9
AXIS_H = 4

#: Order the four sub-rows are painted in: always the panel's order, so a strip
#: and the cards below it are read the same way.
SUB_ORDER: Tuple[str, ...] = pose_score.DIMENSIONS


def _tone_colour(tone: str) -> Tuple[int, int, int]:
    palette = studio_ui.PALETTE
    return {
        "ok": palette["ok"],
        "warn": palette["warn"],
        "error": palette["error"],
        "idle": palette["text_muted"],
    }.get(str(tone), palette["text_muted"])


def _score_tone(score: Optional[float], *, blocked: bool = False) -> str:
    if score is None:
        return "idle"
    if blocked:
        return "error"
    if score >= 85.0:
        return "ok"
    if score >= 70.0:
        return "warn"
    return "error"


def strip_size(count: int) -> Tuple[int, int]:
    """``(width, height)`` of the strip for ``count`` cells."""
    width = max(1, int(count)) * CELL_W
    height = TOTAL_H + len(SUB_ORDER) * (SUB_H + 1) + AXIS_H
    return width, height


def strip_image(
    history: Optional[pose_score.ScoreHistory],
    *,
    count: Optional[int] = None,
    current_key: Optional[int] = None,
    baseline: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Renders the strip as an ``(H, W, 3)`` uint8 array.

    ``count`` fixes the number of slots so the strip keeps its geometry while
    the heatmap is still being filled (one station per tick): cells without a
    score are drawn as empty surface instead of the strip growing sideways
    under the operator's cursor.  ``baseline`` is an optional per-cell total
    used to draw a faint target line -- currently the plan's mean score.
    """
    keys: List[int] = list(history.keys) if history is not None else []
    slots = int(count) if count is not None else max(1, len(keys))
    slots = max(1, slots)
    width, height = strip_size(slots)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    surface = np.asarray(studio_ui.PALETTE["bg_input"], dtype=np.uint8)
    image[:, :] = surface
    separator = np.asarray(studio_ui.PALETTE["bg_app"], dtype=np.uint8)
    for row in range(len(SUB_ORDER)):
        y = TOTAL_H + row * (SUB_H + 1)
        image[y, :] = separator
    image[-AXIS_H:, :] = separator

    for slot in range(slots):
        x0 = slot * CELL_W
        x1 = x0 + CELL_W
        if slot >= len(keys):
            # Empty slot: a darker well with the surface tone so "not scored
            # yet" reads as absence, not as a bad score.
            image[1 : TOTAL_H - 1, x0 + 1 : x1 - 1] = separator
            continue
        total = float(history.totals[slot])
        subs = history.subs[slot] if slot < len(history.subs) else {}
        collision = subs.get("collision")
        blocked = collision is not None and float(collision) <= 0.0
        colour = np.asarray(_tone_colour(_score_tone(total, blocked=blocked)), dtype=np.uint8)
        image[1 : TOTAL_H - 1, x0 + 1 : x1 - 1] = colour
        for row, key in enumerate(SUB_ORDER):
            y = TOTAL_H + row * (SUB_H + 1) + 1
            value = subs.get(key)
            tone = _score_tone(None if value is None else float(value))
            image[y : y + SUB_H - 1, x0 + 1 : x1 - 1] = np.asarray(
                _tone_colour(tone), dtype=np.uint8
            )
        if current_key is not None and keys[slot] == current_key:
            highlight = np.asarray(studio_ui.PALETTE["text"], dtype=np.uint8)
            image[0, x0:x1] = highlight
            image[height - AXIS_H :, x0 : x0 + 2] = highlight

    if baseline and len(baseline) >= 2:
        target = float(np.mean([float(value) for value in baseline]))
        line_colour = np.asarray(studio_ui.PALETTE["text_dim"], dtype=np.uint8)
        # 100 -> top row, 0 -> bottom row of the total band.
        y = int(round((1.0 - max(0.0, min(100.0, target)) / 100.0) * (TOTAL_H - 3))) + 1
        image[y, :: max(1, CELL_W // 2)] = line_colour
    return image


def cell_at(x: float, slot_count: int) -> Optional[int]:
    """Slot index under one strip pixel column, or ``None`` outside it."""
    slots = max(1, int(slot_count))
    if x < 0 or x >= slots * CELL_W:
        return None
    return min(slots - 1, int(float(x) // CELL_W))


def describe(history: Optional[pose_score.ScoreHistory]) -> List[Dict[str, Any]]:
    """Per-cell summary for the alert list / diagnostics tab."""
    if history is None:
        return []
    rows: List[Dict[str, Any]] = []
    for index, key in enumerate(history.keys):
        subs = history.subs[index] if index < len(history.subs) else {}
        measured = {
            key: float(value)
            for key, value in subs.items()
            if value is not None
        }
        worst = min(measured.items(), key=lambda item: item[1])[0] if measured else ""
        rows.append(
            {
                "key": int(key),
                "total": float(history.totals[index]),
                "worst": worst,
                "subs": dict(subs),
            }
        )
    return rows


def legend_swatches() -> Mapping[str, Tuple[int, int, int]]:
    """Colour of each tone for the panel legend (same mapping as the strip)."""
    return {tone: _tone_colour(tone) for tone in ("ok", "warn", "error", "idle")}
