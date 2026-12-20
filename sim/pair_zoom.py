# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure geometry for the enlarged Tracker stereo pair.

The enlarged view is one raster: two camera feeds joined by a dark seam,
letterboxed onto the scene canvas.  Zooming that raster with a single
zoom/pan state keeps the left and right halves *synchronised by construction*,
and re-projecting the detections through the same transform redraws the rings
and IDs crisply instead of magnifying baked-in pixels.

Everything here is display-free: no DearPyGui, no renderer, no import of the
studio.  Callers pass the canvas size explicitly, so the maths is unit-testable
without a window.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from sim import preview_transform

__all__ = [
    "ZOOM_MIN",
    "ZOOM_MAX",
    "zoom_at_point",
    "point_to_canvas",
    "pair_layout",
    "fit_layout",
    "overlay_points",
    "matched_rows",
]

ZOOM_MIN = 1.0
ZOOM_MAX = 8.0
#: Gap between the two feeds in the composed pair (passed in by the caller so
#: this module never has to know about widgets).
DEFAULT_GAP = 6


def zoom_at_point(
    zoom: float,
    pan_x: float,
    pan_y: float,
    factor: float,
    u: float,
    v: float,
    width: int,
    height: int,
) -> Tuple[float, float, float]:
    """Zooms about a canvas point so the pixel under the cursor stays put.

    ``apply_zoom_pan`` frames ``W/z`` source pixels into ``W`` output pixels
    around ``centre = W/2 - pan/z``.  Inverting that map gives the source
    pixel currently under ``u``.  Placing that same source pixel back at
    ``u`` after the zoom step yields::

        pan' = (u - W/2) * (1 - z'/z) + pan * z'/z

    which is the closed form used below.  The result is clamped with the
    preview module's pan envelope, so a zoom that walks off the image stops
    at the same edge a plain zoom would.
    """
    before = float(np.clip(float(zoom), ZOOM_MIN, ZOOM_MAX))
    after = float(np.clip(before * float(factor), ZOOM_MIN, ZOOM_MAX))
    ratio = after / before
    cx = float(u) - float(width) / 2.0
    cy = float(v) - float(height) / 2.0
    pan_x2 = cx * (1.0 - ratio) + float(pan_x) * ratio
    pan_y2 = cy * (1.0 - ratio) + float(pan_y) * ratio
    pan_x2, pan_y2 = preview_transform.clamp_preview_pan(
        after, pan_x2, pan_y2, int(width), int(height)
    )
    return after, pan_x2, pan_y2


def point_to_canvas(
    u: float,
    v: float,
    zoom: float,
    pan_x: float,
    pan_y: float,
    width: int,
    height: int,
) -> Tuple[float, float]:
    """Forward of :func:`zoom_at_point`: source pixel -> displayed pixel.

    Closed form of ``preview_transform.apply_zoom_pan``'s crop::

        out = src * z + pan + size/2 * (1 - z)
    """
    z = float(np.clip(float(zoom), ZOOM_MIN, ZOOM_MAX))
    px, py = preview_transform.clamp_preview_pan(
        z, float(pan_x), float(pan_y), int(width), int(height)
    )
    return (
        float(u) * z + px + float(width) / 2.0 * (1.0 - z),
        float(v) * z + py + float(height) / 2.0 * (1.0 - z),
    )


def pair_layout(
    images: Sequence[np.ndarray], gap: int = DEFAULT_GAP
) -> Dict[str, object]:
    """Layout of the composed pair raster, before letterboxing.

    Mirrors ``_tracker_pair_image``: all feeds are aligned to the tallest one
    by rescaling width, then joined left to right with ``gap`` dark pixels.
    """
    if not images:
        return {
            "names": [], "height": 0, "widths": [], "offsets": [],
            "source_heights": [], "side_scales": [], "total_width": 0,
            "gap": int(gap),
        }
    heights = [int(np.asarray(img).shape[0]) for img in images]
    target_h = max(heights)
    widths: List[int] = []
    for img, height in zip(images, heights):
        scale = target_h / max(1, height)
        widths.append(max(1, int(round(int(np.asarray(img).shape[1]) * scale))))
    offsets: List[int] = []
    x = 0
    for width in widths:
        offsets.append(x)
        x += width + int(gap)
    return {
        "names": [],  # caller may annotate; only the index matters here
        "height": target_h,
        "widths": widths,
        "offsets": offsets,
        "source_heights": heights,
        "side_scales": [target_h / max(1, h) for h in heights],
        "total_width": max(0, x - int(gap)),
        "gap": int(gap),
    }


def fit_layout(pair_w: int, pair_h: int, width: int, height: int) -> Dict[str, float]:
    """Centred letterbox parameters used when the pair is drawn on the canvas."""
    scale = min(float(width) / max(1, pair_w), float(height) / max(1, pair_h))
    new_w = max(1, int(pair_w * scale))
    new_h = max(1, int(pair_h * scale))
    return {
        "scale": scale,
        "ox": float(max(0, (int(width) - new_w) // 2)),
        "oy": float(max(0, (int(height) - new_h) // 2)),
        "width": float(width),
        "height": float(height),
    }


def overlay_points(
    detections: Sequence[Mapping[str, object]],
    matched: Sequence[object],
    layout: Mapping[str, object],
    fit: Mapping[str, float],
    side: str,
    zoom: float,
    pan_x: float,
    pan_y: float,
) -> List[Dict[str, object]]:
    """Re-project detections into enlarged-canvas pixels for crisp redraw.

    ``detections`` carry ``u/v`` in the *source feed* raster.  ``layout`` maps
    source -> composed pair; ``fit`` maps pair -> canvas; ``zoom``/``pan`` map
    canvas -> what the operator sees.  Recomputing this on every wheel notch
    is what keeps rings and IDs legible at deep zoom.
    """
    index = 0 if str(side).lower() == "left" else 1
    offsets = list(layout.get("offsets") or [0, 0])
    side_scales = list(layout.get("side_scales") or [1.0, 1.0])
    if index >= len(offsets) or index >= len(side_scales):
        return []
    matched_ids = {str(value) for value in matched}
    width = int(fit.get("width", 0))
    height = int(fit.get("height", 0))
    if width <= 0 or height <= 0:
        return []
    scale = float(fit.get("scale", 1.0))
    ox = float(fit.get("ox", 0.0))
    oy = float(fit.get("oy", 0.0))
    result: List[Dict[str, object]] = []
    for item in detections:
        try:
            u = float(item["u"])
            v = float(item["v"])
            diameter = float(item.get("diameter_px", 12.0))
        except (KeyError, TypeError, ValueError):
            continue
        pair_u = float(offsets[index]) + u * float(side_scales[index])
        pair_v = v * float(side_scales[index])
        canvas_u = ox + pair_u * scale
        canvas_v = oy + pair_v * scale
        x, y = point_to_canvas(
            canvas_u, canvas_v, zoom, pan_x, pan_y, width, height
        )
        label = str(item.get("id", ""))
        result.append({
            "x": x,
            "y": y,
            # The ring must enclose the feature as displayed: source diameter
            # -> paired raster -> letterboxed canvas -> zoom/pan output.
            "radius": max(
                3.0,
                0.5 * diameter * scale * float(side_scales[index]) * float(zoom),
            ),
            "label": label.split("_")[-1] if "_" in label else label,
            "index": int(item.get("index", 0) or 0),
            "matched": label in matched_ids,
            # Blob shape: a disc target seen at a graze projects as an
            # ellipse.  Passed through so the redraw shows the real shape.
            "ellipse_ratio": float(item.get("ellipse_ratio", 1.0) or 1.0),
            "angle_deg": float(item.get("angle_deg", 0.0) or 0.0),
            "quality": float(item.get("quality", 1.0) or 1.0),
        })
    return result


def matched_rows(
    matched: Sequence[object],
    detections: Optional[Mapping[str, Sequence[Mapping[str, object]]]] = None,
) -> List[Dict[str, object]]:
    """One row per matched marker for the single, shared table.

    ``detections`` is optional; when present it maps ``left``/``right`` to
    detection lists so each row can show the per-camera detection index.
    The marker ID itself is shown exactly once -- the duplicate footer that
    used to sit under both images is deliberately not produced here.
    """
    detections = detections or {}
    index_by_side: Dict[str, Dict[str, int]] = {}
    for side in ("left", "right"):
        mapping: Dict[str, int] = {}
        for item in detections.get(side) or []:
            key = str(item.get("id", ""))
            if key and key not in mapping:
                mapping[key] = int(item.get("index", 0) or 0)
        index_by_side[side] = mapping
    rows: List[Dict[str, object]] = []
    for order, marker_id in enumerate(matched, start=1):
        key = str(marker_id)
        rows.append({
            "seq": order,
            "marker": key.split("_")[-1] if "_" in key else key,
            "left": index_by_side["left"].get(key),
            "right": index_by_side["right"].get(key),
        })
    return rows
