"""Camera-image products for the Studio sensor previews.

The images in this module are deterministic simulation products, not vendor
camera footage.  They share the millimetre world and camera poses used by the
planner so that a marker drawn at ``(u, v)`` really is the projection of that
marker's 3D position.  Rendering itself is done by Open3D in ``studio_gui``;
this module owns everything that can be tested without a display: intrinsics,
stereo detection/matching, lens artefacts and view-mode conversion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from sim import sensor_views

__all__ = [
    "VIEW_MODES",
    "ViewFrame",
    "camera_intrinsics",
    "project_with_distortion",
    "lens_effects",
    "stereo_detections",
    "overlay_detections",
    "overlay_markers",
    "overlay_pair_banner",
    "depth_colormap",
    "depth_to_points",
    "depth_image_from_points",
    "depth_from_geometry",
    "apply_view_mode",
]

VIEW_MODES: Tuple[str, ...] = ("rgb", "gray", "depth", "pointcloud")

#: Cached ``(vignette, noise)`` per ``(height, width, seed)`` -- see
#: :func:`_lens_field`. Bounded: the working set is one entry per feed and
#: station seed.
_LENS_FIELDS: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}

_DEPTH_STOPS: Tuple[Tuple[float, Tuple[int, int, int]], ...] = (
    (0.00, (18, 44, 126)),
    (0.25, (28, 168, 214)),
    (0.50, (74, 214, 122)),
    (0.75, (250, 208, 64)),
    (1.00, (236, 72, 58)),
)


@dataclass
class ViewFrame:
    """One rendered camera frame plus the depth buffer it came from."""

    rgb: np.ndarray
    pose: Mapping[str, Any] = field(default_factory=dict)
    fov_deg: float = 60.0
    depth_mm: Optional[np.ndarray] = None
    label: str = ""

    @property
    def shape(self) -> Tuple[int, int]:
        return tuple(int(v) for v in self.rgb.shape[:2])  # type: ignore[return-value]


def camera_intrinsics(fov_deg: float, width: int, height: int) -> Tuple[float, float, float, float]:
    """Returns ``(fx, fy, cx, cy)`` for square pixels and a vertical FOV."""
    fy = 0.5 * float(height) / math.tan(math.radians(float(fov_deg)) * 0.5)
    return fy, fy, 0.5 * float(width), 0.5 * float(height)


def project_with_distortion(
    points: Sequence[Sequence[float]],
    pose: Mapping[str, Any],
    fov_deg: float,
    width: int,
    height: int,
    k1: float = 0.0,
    k2: float = 0.0,
    p1: float = 0.0,
    p2: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Brown-Conrarty radial/tangential projection of world points.

    The camera looks along local ``-Z``.  ``depth <= 0`` means "behind the
    camera"; callers must filter before drawing, exactly as with
    :func:`sensor_views.project_points`.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(pts) == 0:
        empty = np.zeros(0)
        return empty, empty, empty
    origin = np.asarray(pose.get("position_mm", [0.0, 0.0, 0.0]), dtype=float).reshape(3)
    rotation = sensor_views.quaternion_to_matrix(
        pose.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
    )
    camera = (pts - origin) @ rotation
    depth = -camera[:, 2]
    safe = np.where(np.abs(depth) > 1e-9, depth, 1e-9)
    x = camera[:, 0] / safe
    y = camera[:, 1] / safe
    r2 = x * x + y * y
    radial = 1.0 + float(k1) * r2 + float(k2) * r2 * r2
    xd = x * radial + 2.0 * float(p1) * x * y + float(p2) * (r2 + 2.0 * x * x)
    yd = y * radial + float(p1) * (r2 + 2.0 * y * y) + 2.0 * float(p2) * x * y
    fx, fy, cx, cy = camera_intrinsics(fov_deg, width, height)
    return cx + fx * xd, cy - fy * yd, depth


def _lens_field(height: int, width: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Vignette and noise for one sensor geometry, built once and reused.

    Both terms are functions of ``(height, width, seed)`` only -- the seed is
    the camera's fixed identity (``studio_gui._seed_for``), not a frame
    counter. Rebuilding them per frame cost 14 ms per preview (a 2 MB
    ``mgrid`` plus 256k Gaussian samples), more than the GPU read-back it was
    decorating, and two previews per pose frame were the largest single cost
    of a teach drag. The pixels are bit-identical to the uncached version.
    """
    key = (int(height), int(width), int(seed) & 0xFFFFFFFF)
    cached = _LENS_FIELDS.get(key)
    if cached is not None:
        return cached
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx / max(1, width - 1) - 0.5) * 2.0
    ny = (yy / max(1, height - 1) - 0.5) * 2.0
    radius2 = nx * nx + ny * ny
    vignette = np.clip(1.0 - 0.28 * radius2, 0.55, 1.0)[:, :, None]
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    noise = rng.normal(0.0, 2.0, size=(height, width, 1)).astype(np.float32)
    if len(_LENS_FIELDS) >= 8:
        # Four feeds x two station seeds is the honest working set; a URDF or
        # window-size change is rare enough that dropping everything is fine.
        _LENS_FIELDS.clear()
    _LENS_FIELDS[key] = (vignette, noise)
    return vignette, noise


def lens_effects(rgb: np.ndarray, seed: int) -> np.ndarray:
    """Adds deterministic vignetting and sensor noise to a rendered frame."""
    image = np.asarray(rgb, dtype=np.uint8)
    height, width = image.shape[:2]
    vignette, noise = _lens_field(height, width, int(seed))
    # In-place: three 640x400 float32 temporaries cost ~1 ms more per preview
    # than reusing one buffer, and this runs twice per pose frame.
    shaded = image.astype(np.float32)
    shaded *= vignette
    shaded += noise
    np.clip(shaded, 0.0, 255.0, out=shaded)
    return shaded.astype(np.uint8)


def _visible_set(visible_ids: Optional[Sequence[str]], ids: Sequence[str]) -> set:
    if visible_ids is None:
        return set(str(value) for value in ids)
    return set(str(value) for value in visible_ids)


def stereo_detections(
    cameras: Sequence[Mapping[str, Any]],
    markers: Mapping[str, Any],
    visible_ids: Optional[Sequence[str]] = None,
    width: int = 640,
    height: int = 400,
    margin_px: int = 14,
) -> Dict[str, Any]:
    """Detects ball markers in both cameras and pairs them by marker ID.

    Detection truth comes from the planner's visibility result and the camera
    projection.  A marker that is visible in the world but outside one camera's
    FOV is reported as ``left_only`` / ``right_only`` instead of being silently
    declared a match.
    """
    ids = [str(value) for value in (markers.get("ids") or [])]
    positions = list(markers.get("positions") or [])
    diameter = float(markers.get("diameter_mm") or 8.0)
    visible = _visible_set(visible_ids, ids)
    sides: Dict[str, List[Dict[str, Any]]] = {"left": [], "right": []}
    for side, camera in zip(("left", "right"), list(cameras)[:2]):
        if not ids or not positions:
            continue
        fov = float(camera.get("fov_deg") or 60.0)
        u, v, depth = project_with_distortion(
            positions, camera, fov, width, height,
            float(camera.get("k1", 0.0)), float(camera.get("k2", 0.0)),
            float(camera.get("p1", 0.0)), float(camera.get("p2", 0.0)),
        )
        _fx, fy, _cx, _cy = camera_intrinsics(fov, width, height)
        for index, marker_id in enumerate(ids):
            if marker_id not in visible or depth[index] <= 1.0:
                continue
            x, y = float(u[index]), float(v[index])
            if not (margin_px <= x < width - margin_px and margin_px <= y < height - margin_px):
                continue
            sides[side].append(
                {
                    "id": marker_id,
                    "index": index,
                    "u": x,
                    "v": y,
                    "diameter_px": max(4.0, fy * diameter / max(1.0, depth[index])),
                    "depth_mm": float(depth[index]),
                }
            )
    left_ids = [item["id"] for item in sides["left"]]
    right_ids = [item["id"] for item in sides["right"]]
    matched = [marker_id for marker_id in left_ids if marker_id in set(right_ids)]
    return {
        "left": sides["left"],
        "right": sides["right"],
        "matched": matched,
        "left_only": [value for value in left_ids if value not in set(matched)],
        "right_only": [value for value in right_ids if value not in set(matched)],
        "visible_ids": sorted(visible),
    }


_FONT_CACHE: Dict[int, Any] = {}


def _font(size: int):
    """Returns a PIL font able to draw the mixed Chinese/digit HUD labels.

    The overlays are Chinese (左目 / 检测 / 匹配 …); Consolas contains no CJK
    glyphs and PIL would draw empty boxes, so the CJK-capable font is tried
    first and the Latin monospace face is only a fallback.  Fonts are cached
    per size because loading a TTC from disk on every preview frame was a
    measurable share of the HUD cost.
    """
    cached = _FONT_CACHE.get(int(size))
    if cached is not None:
        return cached
    try:
        from PIL import ImageFont

        font: Any = None
        for candidate in (
            "C:/Windows/Fonts/msyh.ttc",
            "C:/Windows/Fonts/msyhbd.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/consola.ttf",
        ):
            try:
                font = ImageFont.truetype(candidate, size)
                break
            except OSError:
                continue
        if font is None:
            font = ImageFont.load_default()
        _FONT_CACHE[int(size)] = font
        return font
    except ImportError:  # pragma: no cover - Pillow is a declared dependency
        return None


def overlay_detections(
    image: np.ndarray,
    detections: Sequence[Mapping[str, Any]],
    matched: Sequence[str],
    side: str,
    total_markers: int,
    show: bool = True,
    show_ids: bool = True,
) -> np.ndarray:
    """Draws marker IDs, matched/unmatched state and a stereo HUD.

    ``show_ids`` hides only the ID labels next to each marker ring: an
    operator watching the tracking quality wants the rings and the HUD, but
    240 labels on one frame is noise.  The rings and the status bars always
    follow ``show`` alone.
    """
    result = np.asarray(image, dtype=np.uint8).copy()
    if not show:
        return result
    try:
        from PIL import Image, ImageDraw

        pil = Image.fromarray(result)
        draw = ImageDraw.Draw(pil, "RGBA")
    except ImportError:  # pragma: no cover
        return result
    height, width = result.shape[:2]
    font = _font(14)
    def short_id(value: Any) -> str:
        text = str(value)
        return text.split("_")[-1] if "_" in text else text

    matched_ids = set(str(value) for value in matched)
    for item in detections:
        x, y = float(item["u"]), float(item["v"])
        radius = max(5.0, 0.5 * float(item["diameter_px"]))
        is_match = str(item["id"]) in matched_ids
        colour = (52, 226, 188, 255) if is_match else (255, 176, 64, 255)
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            outline=colour, width=2,
        )
        draw.line((x - radius - 5, y, x - radius + 5, y), fill=colour, width=1)
        draw.line((x + radius - 5, y, x + radius + 5, y), fill=colour, width=1)
        draw.line((x, y - radius - 5, x, y - radius + 5), fill=colour, width=1)
        draw.line((x, y + radius - 5, x, y + radius + 5), fill=colour, width=1)
        label = f"{short_id(item['id'])}#{item['index']}"
        if show_ids:
            draw.rectangle(
                (x + radius + 2, y - 12, x + radius + 8 + 7 * len(label), y + 2),
                fill=(8, 14, 24, 190),
            )
            draw.text((x + radius + 4, y - 11), label, fill=colour, font=font)
    draw.rectangle((0, 0, width, 30), fill=(6, 12, 22, 205))
    draw.rectangle((0, height - 26, width, height), fill=(6, 12, 22, 205))
    side_name = "左目" if str(side).lower() == "left" else "右目"
    draw.text(
        (8, 6),
        f"{side_name}   检测 {len(detections)}/{total_markers}   匹配 {len(matched_ids)}",
        fill=(225, 238, 252, 255), font=font,
    )
    label = "匹配: " + (",".join(short_id(value) for value in matched) if matched else "无")
    draw.text((8, height - 21), label[:100], fill=(92, 228, 196, 255), font=font)
    result[:] = np.asarray(pil.convert("RGB"))
    return result


def overlay_markers(
    image: np.ndarray,
    points: Sequence[Mapping[str, Any]],
    *,
    show_ids: bool = True,
    show_markers: bool = True,
    font_size: int = 20,
) -> np.ndarray:
    """Draws re-projected markers on an already-zoomed stereo canvas.

    Unlike :func:`overlay_detections`, the ``points`` here carry final canvas
    coordinates.  That lets the enlarged Tracker view redraw rings and IDs at
    a constant screen size after a zoom, instead of magnifying the small
    baked-in glyphs into unreadable blocks.  Rings are always drawn for every
    point; ID labels are placed greedily without overlap (matched points
    first) so a dense marker cloud never becomes a pile of unreadable text.
    No HUD strips are drawn: the matched IDs live in one shared table below
    the picture.
    """
    result = np.asarray(image, dtype=np.uint8).copy()
    if not show_markers or not points:
        return result
    try:
        from PIL import Image, ImageDraw
    except ImportError:  # pragma: no cover - Pillow is a declared dependency
        return result
    pil = Image.fromarray(result)
    draw = ImageDraw.Draw(pil, "RGBA")
    height, width = result.shape[:2]
    font = _font(max(10, int(font_size)))
    drawn_points: List[Tuple[Mapping[str, Any], float, float, float, Tuple[int, ...]]] = []
    for point in points:
        try:
            x, y = float(point["x"]), float(point["y"])
            radius = float(point.get("radius", 6.0))
        except (KeyError, TypeError, ValueError):
            continue
        colour = (
            (52, 226, 188, 255) if point.get("matched")
            else (255, 176, 64, 255)
        )
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            outline=colour, width=2,
        )
        draw.line((x - radius - 5, y, x - radius + 5, y), fill=colour, width=1)
        draw.line((x + radius - 5, y, x + radius + 5, y), fill=colour, width=1)
        draw.line((x, y - radius - 5, x, y - radius + 5), fill=colour, width=1)
        draw.line((x, y + radius - 5, x, y + radius + 5), fill=colour, width=1)
        drawn_points.append((point, x, y, radius, colour))
    if show_ids:
        def overlaps(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
            return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])

        # Matched markers first, then lower detection indices: if space is
        # tight, the labels an operator needs to cross-check the table win.
        drawn_points.sort(
            key=lambda item: (
                0 if item[0].get("matched") else 1,
                int(item[0].get("index", 0) or 0),
                item[2],
                item[1],
            )
        )
        placed: List[Tuple[int, int, int, int]] = []
        for point, x, y, radius, colour in drawn_points:
            label = f"{point.get('label', '')}#{int(point.get('index', 0) or 0)}"
            try:
                bbox = draw.textbbox((0, 0), label, font=font)
            except Exception:  # pragma: no cover - older Pillow fallback
                bbox = (0, 0, 8 * len(label), int(font_size))
            text_w = max(1, int(bbox[2] - bbox[0]))
            text_h = max(1, int(bbox[3] - bbox[1]))
            box_w, box_h = text_w + 6, text_h + 4
            gap = 4.0
            candidates = (
                (x + radius + gap, y - box_h / 2.0),          # right
                (x - radius - gap - box_w, y - box_h / 2.0),  # left
                (x - box_w / 2.0, y - radius - gap - box_h),  # above
                (x - box_w / 2.0, y + radius + gap),          # below
            )
            for lx, ly in candidates:
                x0, y0 = int(round(lx)), int(round(ly))
                x1, y1 = x0 + box_w, y0 + box_h
                if x0 < 2 or y0 < 34 or x1 > width - 2 or y1 > height - 2:
                    continue
                padded = (x0 - 2, y0 - 2, x1 + 2, y1 + 2)
                if any(overlaps(padded, other) for other in placed):
                    continue
                placed.append(padded)
                draw.rectangle(
                    (x0, y0, x1, y1), fill=(8, 14, 24, 215),
                )
                draw.text(
                    (x0 + 3 - bbox[0], y0 + 2 - bbox[1]), label,
                    fill=colour, font=font,
                )
                break
    result[:] = np.asarray(pil.convert("RGB"))
    return result


def overlay_pair_banner(
    image: np.ndarray,
    captions: Sequence[Tuple[str, str]],
    *,
    font_size: int = 22,
) -> np.ndarray:
    """Draws one dark caption strip per feed at the top of the enlarged pair.

    ``captions`` is ``[(x, text), ...]`` in final canvas pixels.  The matched
    ID list is deliberately *not* drawn here: it belongs in the single shared
    table below the picture, not repeated at the foot of each camera view.
    """
    result = np.asarray(image, dtype=np.uint8).copy()
    if not captions:
        return result
    try:
        from PIL import Image, ImageDraw
    except ImportError:  # pragma: no cover - Pillow is a declared dependency
        return result
    pil = Image.fromarray(result)
    draw = ImageDraw.Draw(pil, "RGBA")
    font = _font(max(10, int(font_size)))
    height = int(font_size * 1.7)
    for x, text in captions:
        width = int(12 * len(str(text)) + 18)
        draw.rectangle(
            (int(x), 0, int(x) + width, height), fill=(6, 12, 22, 205)
        )
        draw.text(
            (int(x) + 8, 3), str(text), fill=(225, 238, 252, 255), font=font
        )
    result[:] = np.asarray(pil.convert("RGB"))
    return result


#: Ramp resolution for the depth colormap LUT (uint8 channels: 16 k entries is
#: far finer than the 8-bit output, so quantisation shifts a channel by at
#: most one code and only for values sitting on an integer boundary).
_COLORMAP_LUT_SIZE = 16384
_COLORMAP_LUT_CACHE: Dict[Tuple[float, float], np.ndarray] = {}


def _colormap_lut(lo: float, hi: float) -> np.ndarray:
    """Cached ``(16384, 3)`` uint8 lookup table for one depth window."""
    key = (float(lo), float(hi))
    cached = _COLORMAP_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    positions = np.asarray([stop[0] for stop in _DEPTH_STOPS], dtype=np.float32)
    colours = np.asarray([stop[1] for stop in _DEPTH_STOPS], dtype=np.float32)
    grid = np.linspace(0.0, 1.0, _COLORMAP_LUT_SIZE, dtype=np.float32)
    segment = np.clip(
        np.searchsorted(positions[:-1], grid, side="right") - 1, 0, len(positions) - 2
    ).astype(np.intp)
    span = np.maximum(positions[segment + 1] - positions[segment], np.float32(1e-9))
    ratio = np.clip((grid - positions[segment]) / span, np.float32(0.0), np.float32(1.0))
    blended = (
        colours[segment] * (np.float32(1.0) - ratio)[:, None]
        + colours[segment + 1] * ratio[:, None]
    )
    lut = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    if len(_COLORMAP_LUT_CACHE) >= 8:
        _COLORMAP_LUT_CACHE.clear()
    _COLORMAP_LUT_CACHE[key] = lut
    return lut


def depth_colormap(
    depth_mm: Optional[np.ndarray],
    near_mm: Optional[float] = None,
    far_mm: Optional[float] = None,
) -> np.ndarray:
    """Colourises a depth buffer with a fixed blue→red perceptual ramp."""
    if depth_mm is None:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    depth = np.asarray(depth_mm, dtype=np.float32)
    height, width = depth.shape[:2]
    result = np.zeros((height, width, 3), dtype=np.uint8)
    result[:] = (8, 12, 20)
    finite = np.isfinite(depth) & (depth > 1.0)
    if not np.any(finite):
        return result
    lo = float(np.percentile(depth[finite], 2)) if near_mm is None else float(near_mm)
    hi = float(np.percentile(depth[finite], 98)) if far_mm is None else float(far_mm)
    if hi - lo < 1e-6:
        hi = lo + 1.0
    # One gather from a cached 16 k uint8 ramp replaces the five full-image
    # stop masks of the original implementation (21 ms/frame on 640x400).  The
    # ramp is resolution-independent, so the LUT is rebuilt only when the
    # depth window changes.  Source values below ``lo`` / above ``hi`` clamp to
    # the first/last knot just like the scalar ramp did.
    values = depth[finite]
    t = np.clip(
        (values - np.float32(lo)) / np.float32(hi - lo), np.float32(0.0), np.float32(1.0)
    ).astype(np.float32, copy=False)
    lut = _colormap_lut(lo, hi)
    indices = np.rint(t * np.float32(_COLORMAP_LUT_SIZE - 1)).astype(np.int32)
    picked = np.empty((len(indices), 3), dtype=np.uint8)
    np.take(lut, indices, axis=0, out=picked)
    result[finite] = picked
    return result


def depth_to_points(
    frame: ViewFrame, stride: int = 4, max_points: int = 12000
) -> Tuple[np.ndarray, np.ndarray]:
    """Unprojects a depth buffer into world-space points with camera colours."""
    if frame.depth_mm is None:
        return np.zeros((0, 3)), np.zeros((0, 3))
    depth = np.asarray(frame.depth_mm, dtype=np.float32)
    height, width = depth.shape[:2]
    step = max(1, int(stride))
    ys, xs = np.mgrid[0:height:step, 0:width:step]
    values = depth[ys, xs]
    valid = np.isfinite(values) & (values > 1.0)
    ys, xs, values = ys[valid], xs[valid], values[valid]
    if len(values) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    if len(values) > int(max_points):
        chosen = np.linspace(0, len(values) - 1, int(max_points)).astype(int)
        ys, xs, values = ys[chosen], xs[chosen], values[chosen]
    fx, fy, cx, cy = camera_intrinsics(frame.fov_deg, width, height)
    camera_points = np.column_stack(
        [((xs - cx) * values / fx), ((cy - ys) * values / fy), -values]
    )
    origin = np.asarray(frame.pose.get("position_mm", [0.0, 0.0, 0.0]), dtype=float)
    rotation = sensor_views.quaternion_to_matrix(
        frame.pose.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
    )
    world = camera_points @ rotation.T + origin
    rgb = np.asarray(frame.rgb, dtype=np.float32)[ys, xs] / 255.0
    return world, np.clip(rgb, 0.0, 1.0)


def depth_image_from_points(
    points: np.ndarray,
    pose: Mapping[str, Any],
    fov_deg: float,
    width: int,
    height: int,
    fov_width_deg: Optional[float] = None,
    fov_height_deg: Optional[float] = None,
) -> np.ndarray:
    """Rasterises the nearest depth of sampled points into an image buffer."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    result = np.zeros((height, width), dtype=np.float32)
    if len(pts) == 0:
        return result
    nearest = np.full((height, width), np.inf, dtype=np.float32)
    u, v, depth = sensor_views.project_points(
        pts,
        pose.get("position_mm", [0.0, 0.0, 0.0]),
        pose.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0]),
        fov_deg, width, height,
        fov_width_deg=fov_width_deg,
        fov_height_deg=fov_height_deg,
    )
    inside = (depth > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if not np.any(inside):
        return result
    indices = (np.floor(v[inside]).astype(int) * width + np.floor(u[inside]).astype(int))
    np.minimum.at(nearest.reshape(-1), indices, depth[inside])
    valid = np.isfinite(nearest)
    result[valid] = nearest[valid]
    return result


#: Single-entry cache for the compiled raycast scene and the camera ray grid.
#: The three open previews (Tracker L/R + Scanner) rasterise the same
#: workpiece from three poses, so the BVH is built once per preview refresh
#: rather than three times.
_RAYCAST_SCENE: Dict[str, Any] = {"key": None, "scene": None}
_RAY_GRID_CACHE: Dict[Tuple[float, int, int], np.ndarray] = {}


def _geometry_array(workpiece: Mapping[str, Any], key: str, dtype: Any) -> np.ndarray:
    """Reads a geometry field that may be a list, an ndarray, or absent."""
    value = workpiece.get(key)
    if value is None:
        return np.zeros((0, 3), dtype=dtype)
    return np.asarray(value, dtype=dtype).reshape(-1, 3)


def _import_raycast() -> Optional[Any]:
    try:
        import open3d as o3d  # type: ignore
    except Exception:  # pragma: no cover - Open3D is a declared dependency
        return None
    geometry = getattr(getattr(o3d, "t", None), "geometry", None)
    if geometry is None or not hasattr(geometry, "RaycastingScene"):
        return None
    return o3d


def _pixel_directions(fov_deg: float, width: int, height: int) -> np.ndarray:
    """Camera-space ray directions through every pixel centre (cached).

    Local -Z is forward, so a direction of ``(x, y, -1)`` reaches pixel
    ``(u, v)`` when ``x = (u + 0.5 - cx) / fx`` and ``y = (cy - v - 0.5) / fy``.
    The ``z = -1`` makes the ray parameter ``t`` equal the optical-axis depth
    ``-z`` -- the same number the CPU rasteriser interpolates.
    """
    key = (round(float(fov_deg), 9), int(width), int(height))
    cached = _RAY_GRID_CACHE.get(key)
    if cached is None:
        fx, fy, cx, cy = camera_intrinsics(fov_deg, width, height)
        xs = (np.arange(width, dtype=np.float32) + np.float32(0.5) - np.float32(cx)) / np.float32(fx)
        ys = (np.float32(cy) - np.arange(height, dtype=np.float32) - np.float32(0.5)) / np.float32(fy)
        grid = np.empty((height, width, 3), dtype=np.float32)
        grid[:, :, 0] = xs[None, :]
        grid[:, :, 1] = ys[:, None]
        grid[:, :, 2] = np.float32(-1.0)
        cached = np.ascontiguousarray(grid.reshape(-1, 3))
        if len(_RAY_GRID_CACHE) >= 8:
            _RAY_GRID_CACHE.clear()
        _RAY_GRID_CACHE[key] = cached
    return cached


def _raycast_scene(o3d: Any, vertices: np.ndarray, triangles: np.ndarray) -> Any:
    verts = np.ascontiguousarray(vertices, dtype=np.float32)
    tris = np.ascontiguousarray(triangles, dtype=np.uint32)
    key = (
        verts.shape,
        tris.shape,
        hash(verts.tobytes()),
        hash(tris.tobytes()),
    )
    if _RAYCAST_SCENE["key"] == key and _RAYCAST_SCENE["scene"] is not None:
        return _RAYCAST_SCENE["scene"]
    mesh = o3d.t.geometry.TriangleMesh(
        o3d.core.Tensor(verts), o3d.core.Tensor(tris)
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh)
    _RAYCAST_SCENE["key"] = key
    _RAYCAST_SCENE["scene"] = scene
    return scene


def _raycast_depth_triangles(
    vertices: np.ndarray,
    triangles: np.ndarray,
    pose: Mapping[str, Any],
    fov_deg: float,
    width: int,
    height: int,
) -> Optional[np.ndarray]:
    """Depth buffer through Open3D's compiled (Embree) raycasting scene.

    The old CPU rasteriser was a Python loop over triangles with an
    ``np.meshgrid`` per triangle: ~118 ms for the 2748-triangle reference
    part, paid three times per preview refresh (Tracker L/R + Scanner).  The
    raycast moves the per-pixel work into Open3D's multi-threaded C++ kernel
    and the whole 640x400 buffer costs a few milliseconds.  Returns ``None``
    when the raycasting API is unavailable or raises, so the caller can fall
    back to the deterministic NumPy rasteriser.
    """
    o3d = _import_raycast()
    if o3d is None:
        return None
    try:
        tris = triangles
        if len(tris) and (int(tris.min()) < 0 or int(tris.max()) >= len(vertices)):
            in_range = ((tris >= 0) & (tris < len(vertices))).all(axis=1)
            tris = tris[in_range]
        if len(tris) == 0:
            return None
        corners = vertices[tris]
        edge1 = corners[:, 1] - corners[:, 0]
        edge2 = corners[:, 2] - corners[:, 0]
        area2 = np.linalg.norm(np.cross(edge1, edge2), axis=1)
        tris = tris[area2 > 1e-12]
        if len(tris) == 0:
            return None
        rotation = sensor_views.quaternion_to_matrix(
            pose.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
        )
        origin = np.asarray(
            pose.get("position_mm", [0.0, 0.0, 0.0]), dtype=float
        ).reshape(3)
        # The NumPy rasteriser drops any triangle with a vertex behind the
        # near plane; mirror that here so both paths agree near the camera.
        camera_z = (vertices - origin) @ rotation[:, 2]
        in_front = (-camera_z[tris]) > 1.0
        tris = tris[in_front.all(axis=1)]
        if len(tris) == 0:
            return None
        scene = _raycast_scene(o3d, vertices, tris)
        grid = _pixel_directions(fov_deg, width, height)
        rot32 = np.asarray(rotation, dtype=np.float32)
        rays = np.empty((grid.shape[0], 6), dtype=np.float32)
        rays[:, :3] = origin.astype(np.float32)
        rays[:, 3:] = grid @ rot32.T
        answer = scene.cast_rays(o3d.core.Tensor(rays))
        hit = np.asarray(answer["t_hit"].numpy(), dtype=np.float32).reshape(
            height, width
        )
        depth = np.zeros((height, width), dtype=np.float32)
        valid = np.isfinite(hit) & (hit > 1.0)
        depth[valid] = hit[valid]
        return depth
    except Exception:  # pragma: no cover - depends on the Open3D build
        return None


def _rasterise_depth_numpy(
    vertices: np.ndarray,
    triangles: np.ndarray,
    pose: Mapping[str, Any],
    fov_deg: float,
    width: int,
    height: int,
) -> np.ndarray:
    """Reference CPU triangle rasteriser (fallback when raycasting fails)."""
    nearest = np.full((height, width), np.inf, dtype=np.float32)
    u, v, depth = project_with_distortion(vertices, pose, fov_deg, width, height)
    for tri in triangles:
        ids = [int(value) for value in tri]
        if any(value < 0 or value >= len(vertices) for value in ids):
            continue
        if any(depth[value] <= 1.0 for value in ids):
            continue
        p0, p1, p2 = [(u[value], v[value]) for value in ids]
        x0 = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))))
        x1 = min(width - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))))
        y0 = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))))
        y1 = min(height - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))))
        if x1 < x0 or y1 < y0 or (x1 - x0 + 1) * (y1 - y0 + 1) > 4000000:
            continue
        xs, ys = np.meshgrid(
            np.arange(x0, x1 + 1, dtype=np.float32) + 0.5,
            np.arange(y0, y1 + 1, dtype=np.float32) + 0.5,
        )

        def edge(a: Tuple[float, float], b: Tuple[float, float]) -> np.ndarray:
            return (b[0] - a[0]) * (ys - a[1]) - (b[1] - a[1]) * (xs - a[0])

        e0, e1, e2 = edge(p0, p1), edge(p1, p2), edge(p2, p0)
        area = float((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
        if abs(area) < 1e-9:
            continue
        sign = 1.0 if area > 0 else -1.0
        inside = (sign * e0 >= 0) & (sign * e1 >= 0) & (sign * e2 >= 0)
        if not np.any(inside):
            continue
        w0 = sign * e1 / abs(area)
        w1 = sign * e2 / abs(area)
        w2 = sign * e0 / abs(area)
        # Perspective-correct depth: interpolate the *inverse* depth and
        # take the reciprocal, the same way the GPU does.  Linear depth in
        # screen space over-estimates the middle of a large triangle and
        # made the CPU depth buffer disagree with the rendered pixels.
        inv_depth = 1.0 / np.maximum(depth[ids], 1e-6)
        interpolated = 1.0 / np.maximum(
            w0 * inv_depth[0] + w1 * inv_depth[1] + w2 * inv_depth[2], 1e-9
        )
        block = nearest[y0 : y1 + 1, x0 : x1 + 1]
        np.minimum(block, np.where(inside, interpolated, np.inf), out=block)
    result = np.zeros((height, width), dtype=np.float32)
    valid = np.isfinite(nearest)
    result[valid] = nearest[valid]
    return result


def _splat_markers(
    nearest: np.ndarray,
    markers: Mapping[str, Any],
    pose: Mapping[str, Any],
    fov_deg: float,
    width: int,
    height: int,
) -> None:
    """Composites the marker spheres into a ``nearest`` depth buffer in place."""
    positions = list(markers.get("positions") or [])
    if not positions:
        return
    u, v, depth = project_with_distortion(positions, pose, fov_deg, width, height)
    _fx, fy, _cx, _cy = camera_intrinsics(fov_deg, width, height)
    diameter = float(markers.get("diameter_mm") or 8.0)
    for index in range(len(positions)):
        if depth[index] <= 1.0:
            continue
        x, y = float(u[index]), float(v[index])
        radius = max(2.0, 0.5 * fy * diameter / depth[index])
        x0, x1 = max(0, int(x - radius)), min(width - 1, int(x + radius))
        y0, y1 = max(0, int(y - radius)), min(height - 1, int(y + radius))
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(
            np.arange(x0, x1 + 1, dtype=np.float32) + 0.5,
            np.arange(y0, y1 + 1, dtype=np.float32) + 0.5,
        )
        inside = (xs - x) ** 2 + (ys - y) ** 2 <= radius * radius
        block = nearest[y0 : y1 + 1, x0 : x1 + 1]
        np.minimum(
            block,
            np.where(inside, np.float32(depth[index]), np.inf),
            out=block,
        )


def depth_from_geometry(
    workpiece: Mapping[str, Any],
    markers: Mapping[str, Any],
    pose: Mapping[str, Any],
    fov_deg: float,
    width: int,
    height: int,
) -> np.ndarray:
    """Rasterises workpiece triangles and marker spheres into a depth buffer.

    Open3D's offscreen depth buffer is unreliable on some Vulkan drivers, so
    the preview modes use this CPU depth instead.  Triangles go through the
    compiled Embree raycast (a few ms); the deterministic NumPy rasteriser is
    the fallback.  It is the same geometry the planner evaluates, projected
    with the same camera pose.
    """
    vertices = _geometry_array(workpiece, "vertices", float)
    triangles = _geometry_array(workpiece, "triangles", int)
    depth: Optional[np.ndarray] = None
    if len(vertices) and len(triangles):
        depth = _raycast_depth_triangles(
            vertices, triangles, pose, fov_deg, width, height
        )
        if depth is None:
            depth = _rasterise_depth_numpy(
                vertices, triangles, pose, fov_deg, width, height
            )
    if depth is None:
        depth = np.zeros((height, width), dtype=np.float32)
    if not list(markers.get("positions") or []):
        return depth
    nearest = np.full((height, width), np.inf, dtype=np.float32)
    seen = depth > 0.0
    nearest[seen] = depth[seen]
    _splat_markers(nearest, markers, pose, fov_deg, width, height)
    result = np.zeros((height, width), dtype=np.float32)
    valid = np.isfinite(nearest)
    result[valid] = nearest[valid]
    return result


def apply_view_mode(frame: ViewFrame, mode: str) -> np.ndarray:
    """Converts one camera frame into the selected preview mode."""
    selected = str(mode)
    if selected not in VIEW_MODES:
        selected = "rgb"
    rgb = np.asarray(frame.rgb, dtype=np.uint8)
    if selected == "rgb":
        return rgb.copy()
    if selected == "gray":
        grey = (
            0.2126 * rgb[:, :, 0].astype(np.float32)
            + 0.7152 * rgb[:, :, 1].astype(np.float32)
            + 0.0722 * rgb[:, :, 2].astype(np.float32)
        )
        return np.repeat(np.clip(grey, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)
    if selected == "depth":
        return depth_colormap(frame.depth_mm)
    points, colours = depth_to_points(frame)
    if len(points) == 0:
        result = np.zeros_like(rgb)
        result[:] = (10, 16, 28)
        return result
    return sensor_views.render_pointcloud_image(
        points, colours, width=rgb.shape[1], height=rgb.shape[0],
        pose=frame.pose, fov_deg=frame.fov_deg,
    )
