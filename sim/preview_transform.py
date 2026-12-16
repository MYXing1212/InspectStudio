# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic, display-free zoom/pan transform for sensor previews.

The interactive Studio windows keep a per-view ``zoom``/``pan`` state. This
module owns the pure pixel transform so the behaviour can be tested without
DearPyGui or a renderer: zoom crops the centre of the source and resizes it
back to the canvas, pan slides the framed region and pads exposed pixels with
black. Zooming out shrinks the source onto a black canvas.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from PIL import Image

__all__ = [
    "ZOOM_MIN",
    "ZOOM_MAX",
    "clamp_preview_pan",
    "apply_zoom_pan",
    "is_default_transform",
]

ZOOM_MIN = 0.5
ZOOM_MAX = 8.0


def clamp_preview_pan(
    zoom: float,
    pan_x: float,
    pan_y: float,
    width: int,
    height: int,
) -> Tuple[float, float]:
    """Clamps pan so a zoomed view cannot slide its content off canvas."""
    z = float(np.clip(float(zoom), ZOOM_MIN, ZOOM_MAX))
    slack_x = abs(z - 1.0) * float(width) / 2.0
    slack_y = abs(z - 1.0) * float(height) / 2.0
    return (
        float(np.clip(float(pan_x), -slack_x, slack_x)),
        float(np.clip(float(pan_y), -slack_y, slack_y)),
    )


def is_default_transform(zoom: float, pan_x: float, pan_y: float) -> bool:
    """True for the identity transform (no crop, resize or translation)."""
    return (
        abs(float(zoom) - 1.0) < 1e-9
        and abs(float(pan_x)) < 1e-9
        and abs(float(pan_y)) < 1e-9
    )


def apply_zoom_pan(
    image: np.ndarray,
    zoom: float = 1.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
    out_w: int | None = None,
    out_h: int | None = None,
    fill: Sequence[int] = (0, 0, 0),
) -> np.ndarray:
    """Returns a uint8 RGB canvas after zoom/pan.

    ``pan_x > 0`` moves image content right (the framed region moves left);
    ``pan_y > 0`` moves it down. Exposed pixels use ``fill``. The function is
    pure: it never mutates ``image`` and depends only on its arguments.
    """
    source = np.asarray(image)
    if source.ndim == 2:
        source = np.repeat(source[:, :, None], 3, axis=2)
    if source.ndim >= 3 and source.shape[2] == 4:
        source = source[:, :, :3]
    source = source.astype(np.uint8, copy=False)
    src_h, src_w = source.shape[:2]
    target_w = int(out_w) if out_w else src_w
    target_h = int(out_h) if out_h else src_h

    z = float(np.clip(float(zoom), ZOOM_MIN, ZOOM_MAX))
    px, py = clamp_preview_pan(z, pan_x, pan_y, target_w, target_h)
    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
    picture = Image.fromarray(source)
    if (src_w, src_h) != (target_w, target_h):
        # Fit the source onto the canvas first so every crop/zoom below works
        # in target pixel coordinates; otherwise a crop box derived from the
        # target size would slice the wrong fraction of a differently sized
        # source (e.g. a half-resolution preview buffer).
        picture = picture.resize((target_w, target_h), resample)

    if abs(z - 1.0) < 1e-9:
        # At identity the pan clamp is zero, so this is a pure pass-through.
        if (src_w, src_h) == (target_w, target_h):
            return source.copy()
        return np.asarray(picture).astype(np.uint8)

    if z > 1.0:
        crop_w = target_w / z
        crop_h = target_h / z
        centre_x = target_w / 2.0 - px / z
        centre_y = target_h / 2.0 - py / z
        left = centre_x - crop_w / 2.0
        top = centre_y - crop_h / 2.0
        box = (
            int(round(left)),
            int(round(top)),
            int(round(left + crop_w)),
            int(round(top + crop_h)),
        )
        result = picture.crop(box).resize((target_w, target_h), resample)
    else:
        new_w = max(1, int(round(target_w * z)))
        new_h = max(1, int(round(target_h * z)))
        scaled = picture.resize((new_w, new_h), resample)
        result = Image.new(
            "RGB", (target_w, target_h), tuple(int(value) for value in fill[:3])
        )
        result.paste(
            scaled,
            (
                int(round((target_w - new_w) / 2.0 + px)),
                int(round((target_h - new_h) / 2.0 + py)),
            ),
        )
    return np.asarray(result).astype(np.uint8)
