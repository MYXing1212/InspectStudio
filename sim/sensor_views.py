"""Synthetic sensor imagery for the Studio preview windows.

These views are *simulation products*, measured in the same millimetre world
as the planner.  They are intentionally deterministic: a station always
produces the same pixels, so regression tests can compare images byte for
byte and an operator can tell a scene change from a random seed change.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "quaternion_to_matrix",
    "project_points",
    "render_tracker_image",
    "render_scanner_image",
    "scanner_pointcloud",
    "render_pointcloud_image",
    "station_camera_pose",
    "look_at_camera_pose",
]


def quaternion_to_matrix(quat_wxyz: Sequence[float]) -> np.ndarray:
    """Converts a world-first quaternion ``(w, x, y, z)`` to a 3x3 rotation."""
    w, x, y, z = [float(v) for v in quat_wxyz]
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 0.0:
        return np.eye(3)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _matrix_to_quaternion(matrix: np.ndarray) -> List[float]:
    trace = float(np.trace(matrix))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (matrix[2, 1] - matrix[1, 2]) / s
        y = (matrix[0, 2] - matrix[2, 0]) / s
        z = (matrix[1, 0] - matrix[0, 1]) / s
    else:
        index = int(np.argmax(np.diag(matrix)))
        if index == 0:
            s = math.sqrt(max(0.0, 1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])) * 2.0
            w = (matrix[2, 1] - matrix[1, 2]) / s
            x = 0.25 * s
            y = (matrix[0, 1] + matrix[1, 0]) / s
            z = (matrix[0, 2] + matrix[2, 0]) / s
        elif index == 1:
            s = math.sqrt(max(0.0, 1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])) * 2.0
            w = (matrix[0, 2] - matrix[2, 0]) / s
            x = (matrix[0, 1] + matrix[1, 0]) / s
            y = 0.25 * s
            z = (matrix[1, 2] + matrix[2, 1]) / s
        else:
            s = math.sqrt(max(0.0, 1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])) * 2.0
            w = (matrix[1, 0] - matrix[0, 1]) / s
            x = (matrix[0, 2] + matrix[2, 0]) / s
            y = (matrix[1, 2] + matrix[2, 1]) / s
            z = 0.25 * s
    return [float(w), float(x), float(y), float(z)]


def station_camera_pose(
    link_frame: Sequence[Sequence[float]],
    offset_mm: Sequence[float] = (0.0, 0.0, 0.0),
) -> Dict[str, Any]:
    """Turns a 4x4 link frame into a camera pose dict for the preview views."""
    frame = np.asarray(link_frame, dtype=float)
    rotation = frame[:3, :3].astype(float)
    offset = np.asarray(offset_mm, dtype=float)
    position = frame[:3, 3].astype(float) + rotation @ offset
    return {
        "position_mm": [float(v) for v in position],
        "quaternion_wxyz": _matrix_to_quaternion(rotation),
    }


def look_at_camera_pose(
    position: Sequence[float], target: Sequence[float]
) -> Dict[str, Any]:
    """Constructs a camera pose whose local -Z axis points at ``target``."""
    eye = np.asarray(position, dtype=float).reshape(3)
    focus = np.asarray(target, dtype=float).reshape(3)
    forward = focus - eye
    norm = float(np.linalg.norm(forward))
    if norm <= 1e-9:
        return {
            "position_mm": [float(v) for v in eye],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        }
    forward /= norm
    z_axis = -forward
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(reference, z_axis))) > 0.999:
        reference = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(reference, z_axis)
    x_axis /= max(1e-9, float(np.linalg.norm(x_axis)))
    y_axis = np.cross(z_axis, x_axis)
    rotation = np.column_stack([x_axis, y_axis, z_axis])
    return {
        "position_mm": [float(v) for v in eye],
        "quaternion_wxyz": _matrix_to_quaternion(rotation),
    }


def _projection_intrinsics(
    fov_deg: float,
    width: int,
    height: int,
    fov_width_deg: Optional[float] = None,
    fov_height_deg: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """Returns ``(fx, fy, cx, cy)`` for the pinhole projection.

    With only ``fov_deg`` the pixels are square and the field of view is
    *vertical* -- the same semantics as :func:`sim.camera_sim.camera_intrinsics`
    and Open3D's ``setup_camera``, so every preview projection agrees with the
    rendered pixels.  Passing ``fov_width_deg`` / ``fov_height_deg`` switches
    to the rectangular (non-square-pixel) projection of a structured-light
    sensor whose horizontal and vertical fields differ.
    """
    if fov_width_deg is not None and fov_height_deg is not None:
        fx = 0.5 * float(width) / math.tan(math.radians(float(fov_width_deg)) * 0.5)
        fy = 0.5 * float(height) / math.tan(math.radians(float(fov_height_deg)) * 0.5)
    else:
        fy = 0.5 * float(height) / math.tan(math.radians(float(fov_deg)) * 0.5)
        fx = fy
    return fx, fy, 0.5 * float(width), 0.5 * float(height)


def project_points(
    points: Sequence[Sequence[float]],
    origin: Sequence[float],
    quat_wxyz: Sequence[float],
    fov_deg: float,
    width: int,
    height: int,
    fov_width_deg: Optional[float] = None,
    fov_height_deg: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Projects world points into an image; returns ``(u, v, depth)`` arrays.

    The camera looks along its local ``-Z`` axis.  ``depth <= 0`` marks points
    behind the camera; their pixel coordinates are still finite but callers
    must filter them before drawing.  ``fov_deg`` is the *vertical* field of
    view (matching the Open3D renderer); the optional
    ``fov_width_deg`` / ``fov_height_deg`` pair overrides it with a rectangular
    sensor field of view.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    origin_array = np.asarray(origin, dtype=float).reshape(3)
    rotation = quaternion_to_matrix(quat_wxyz)
    camera = (pts - origin_array) @ rotation  # rows: world -> camera axes
    depth = -camera[:, 2]
    fx, fy, cx, cy = _projection_intrinsics(
        fov_deg, width, height, fov_width_deg, fov_height_deg
    )
    safe = np.where(np.abs(depth) > 1e-9, depth, 1e-9)
    u = cx + fx * camera[:, 0] / safe
    v = cy - fy * camera[:, 1] / safe
    return u, v, depth


def _blank_image(width: int, height: int) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = (12, 19, 32)
    for x in range(0, width, 40):
        image[:, x : x + 1] = (20, 31, 48)
    for y in range(0, height, 40):
        image[y : y + 1, :] = (20, 31, 48)
    return image


def _draw_text(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: Tuple[int, int, int],
    *,
    size: int = 14,
) -> None:
    """Draws a HUD label with a CJK-capable font (labels are Chinese).

    PIL's built-in bitmap font is ASCII-only (Pillow raises on CJK or paints
    boxes), so the same font chain as the camera overlays is used here.
    """
    try:
        from PIL import Image, ImageDraw

        font = None
        try:
            from sim import camera_sim

            font = camera_sim._font(size)
        except Exception:  # pragma: no cover - fallback keeps ASCII usable
            font = None
        pil = Image.fromarray(image)
        ImageDraw.Draw(pil).text((x, y), text, fill=color, font=font)
        image[:] = np.asarray(pil)
    except ImportError:  # pragma: no cover - PIL is a declared dependency
        pass


def render_tracker_image(
    camera: Mapping[str, Any],
    markers: Mapping[str, Any],
    visible_ids: Optional[Sequence[str]] = None,
    width: int = 640,
    height: int = 400,
) -> np.ndarray:
    """Renders the ball-cage markers as seen by one fixed Tracker camera."""
    image = _blank_image(width, height)
    positions = list(markers.get("positions") or [])
    ids = list(markers.get("ids") or [])
    if not positions:
        _draw_text(image, "无标志点", 12, 12, (255, 128, 128))
        return image
    diameter = float(markers.get("diameter_mm") or 8.0)
    u, v, depth = project_points(
        positions,
        camera.get("position_mm", [0.0, 0.0, 0.0]),
        camera.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0]),
        float(camera.get("fov_deg") or 60.0),
        width,
        height,
    )
    visible = set(ids if visible_ids is None else visible_ids)
    focal = _projection_intrinsics(
        float(camera.get("fov_deg") or 60.0), width, height
    )[1]
    drawn = 0
    for index in range(len(ids)):
        if depth[index] <= 0:
            continue
        x, y = int(round(u[index])), int(round(v[index]))
        if not (0 <= x < width and 0 <= y < height):
            continue
        radius = max(2, int(round(0.5 * focal * diameter / max(depth[index], 1.0))))
        colour = (72, 225, 160) if ids[index] in visible else (230, 92, 104)
        try:
            from PIL import Image, ImageDraw

            pil = Image.fromarray(image)
            draw = ImageDraw.Draw(pil)
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=colour,
                outline=(245, 245, 245),
                width=1,
            )
            draw.text((x + radius + 3, y - 6), str(index), fill=(200, 214, 232))
            image[:] = np.asarray(pil)
        except ImportError:  # pragma: no cover
            image[max(0, y - 1) : y + 1, max(0, x - 1) : x + 1] = colour
        drawn += 1
    _draw_text(image, f"{camera.get('id', '相机')}  标志点 {drawn}/{len(ids)}", 10, 10, (220, 232, 248))
    return image


def render_scanner_image(
    pose: Mapping[str, Any],
    workpiece: Mapping[str, Any],
    width: int = 640,
    height: int = 400,
    fov_deg: float = 60.0,
    fov_width_deg: Optional[float] = None,
    fov_height_deg: Optional[float] = None,
) -> np.ndarray:
    """Renders a plain camera view of the workpiece (no fringe projection).

    The Scanner preview shows what the camera sees; the structured-light
    pattern is a measurement artefact, not something to paint on the feed.
    Shading is depth-based only -- the old ``cos(mean_u)`` stripe modulation
    read as banding on the highlight and was removed on operator request.
    """
    image = _blank_image(width, height)
    vertices = np.asarray(workpiece.get("vertices") or [], dtype=float).reshape(-1, 3)
    triangles = np.asarray(workpiece.get("triangles") or [], dtype=int).reshape(-1, 3)
    if vertices.size == 0 or triangles.size == 0:
        _draw_text(image, "无工件几何", 12, 12, (255, 128, 128))
        return image
    u, v, depth = project_points(
        vertices,
        pose.get("position_mm", [0.0, 0.0, 0.0]),
        pose.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0]),
        fov_deg,
        width,
        height,
        fov_width_deg=fov_width_deg,
        fov_height_deg=fov_height_deg,
    )
    ordered: List[Tuple[float, int]] = []
    for index, triangle in enumerate(triangles):
        ids = [int(value) for value in triangle]
        if any(value < 0 or value >= len(vertices) for value in ids):
            continue
        average_depth = float(np.mean([depth[value] for value in ids]))
        if average_depth <= 0:
            continue
        ordered.append((average_depth, index))
    ordered.sort(key=lambda item: item[0], reverse=True)

    try:
        from PIL import Image, ImageDraw

        pil = Image.fromarray(image)
        draw = ImageDraw.Draw(pil)
    except ImportError:  # pragma: no cover
        draw = None
    for average_depth, index in ordered:
        ids = [int(value) for value in triangles[index]]
        polygon = [(float(u[value]), float(v[value])) for value in ids]
        # Depth-only shading: nearer faces read brighter, no stripe pattern.
        shade = int(190 - 90 * min(1.0, max(0.0, (average_depth - 200.0) / 600.0)))
        shade = max(40, min(225, shade))
        colour = (shade, int(shade * 0.88), int(shade * 0.60))
        if draw is not None:
            draw.polygon(polygon, fill=colour)
    if draw is not None:
        draw.line([(width // 2, 0), (width // 2, height)], fill=(90, 130, 180), width=1)
        draw.line([(0, height // 2), (width, height // 2)], fill=(90, 130, 180), width=1)
        image[:] = np.asarray(pil)
    # HUD labels are Chinese like the other three previews; drawn through the
    # shared CJK font chain (PIL's default bitmap font renders CJK as boxes).
    _draw_text(
        image,
        f"扫描相机  三角形 {len(ordered)}  视场 {float(fov_deg):g}°",
        10,
        10,
        (220, 232, 248),
    )
    return image


def scanner_pointcloud(
    pose: Mapping[str, Any],
    workpiece: Mapping[str, Any],
    max_points: int = 4000,
    fov_deg: float = 60.0,
    depth_min_mm: float = 350.0,
    depth_max_mm: float = 650.0,
    seed: int = 42,
    fov_width_deg: Optional[float] = None,
    fov_height_deg: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically samples workpiece triangles inside the scanner FOV.

    The scanner measures along its local ``-Z`` axis (camera convention).  A
    point is kept when it falls inside the depth-of-field band
    ``(depth_min_mm, depth_max_mm)`` *and* inside the field of view: the
    rectangular ``fov_width_deg`` / ``fov_height_deg`` pair when given, or the
    square-pixel cone of ``fov_deg`` otherwise.
    """
    vertex_value = workpiece.get("vertices")
    triangle_value = workpiece.get("triangles")
    vertices = (
        np.zeros((0, 3), dtype=float)
        if vertex_value is None
        else np.asarray(vertex_value, dtype=float).reshape(-1, 3)
    )
    triangles = (
        np.zeros((0, 3), dtype=int)
        if triangle_value is None
        else np.asarray(triangle_value, dtype=int).reshape(-1, 3)
    )
    if vertices.size == 0 or triangles.size == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    rng = np.random.default_rng(int(seed))
    # One draw per triangle, exactly like the per-triangle loop this replaced
    # (it cost 21 ms for the 2748-triangle reference part: every iteration hit
    # NumPy with three 1-sample arrays).  The generator's C-order stream is
    # unchanged, so the same seed yields the same points, bit for bit.
    per_triangle = max(1, int(max_points) // max(1, len(triangles)))
    if int(triangles.min()) < 0 or int(triangles.max()) >= len(vertices):
        in_range = ((triangles >= 0) & (triangles < len(vertices))).all(axis=1)
        triangles = triangles[in_range]
    if len(triangles) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    draws = rng.random((len(triangles), 2, per_triangle))
    r1 = draws[:, 0, :]
    r2 = draws[:, 1, :]
    sqrt_r1 = np.sqrt(r1)
    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]
    points = (
        (1.0 - sqrt_r1)[:, :, None] * a[:, None, :]
        + (sqrt_r1 * (1.0 - r2))[:, :, None] * b[:, None, :]
        + (sqrt_r1 * r2)[:, :, None] * c[:, None, :]
    ).reshape(-1, 3)
    origin = np.asarray(pose.get("position_mm", [0.0, 0.0, 0.0]), dtype=float)
    rotation = quaternion_to_matrix(pose.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0]))
    camera = (points - origin) @ rotation
    depth = -camera[:, 2]
    keep = (depth > float(depth_min_mm)) & (depth < float(depth_max_mm))
    if fov_width_deg is not None and fov_height_deg is not None:
        half_w = math.tan(math.radians(float(fov_width_deg)) * 0.5)
        half_h = math.tan(math.radians(float(fov_height_deg)) * 0.5)
        keep &= np.abs(camera[:, 0]) <= half_w * np.maximum(depth, 1e-6)
        keep &= np.abs(camera[:, 1]) <= half_h * np.maximum(depth, 1e-6)
    else:
        half_angle = math.tan(math.radians(float(fov_deg)) * 0.5)
        lateral = np.maximum(np.abs(camera[:, 0]), np.abs(camera[:, 1]))
        keep &= lateral <= half_angle * np.maximum(depth, 1e-6)
    points, depth = points[keep], depth[keep]
    colours = np.zeros((len(points), 3), dtype=np.float32)
    if len(points):
        ramp = np.clip((depth - depth_min_mm) / max(1.0, depth_max_mm - depth_min_mm), 0.0, 1.0)
        colours[:, 0] = 0.15 + 0.85 * ramp
        colours[:, 1] = 0.85 - 0.35 * ramp
        colours[:, 2] = 0.95 - 0.75 * ramp
    return points, colours


def render_pointcloud_image(
    points: np.ndarray,
    colours: np.ndarray,
    width: int = 640,
    height: int = 400,
    pose: Optional[Mapping[str, Any]] = None,
    fov_deg: float = 60.0,
    fov_width_deg: Optional[float] = None,
    fov_height_deg: Optional[float] = None,
) -> np.ndarray:
    """Renders the sampled points as a depth-coloured 2D preview image."""
    image = _blank_image(width, height)
    if len(points) == 0:
        _draw_text(image, "视场内无点云", 12, 12, (255, 128, 128))
        return image
    if pose is None:
        pose = {"position_mm": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
    u, v, depth = project_points(
        points,
        pose.get("position_mm", [0.0, 0.0, 0.0]),
        pose.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0]),
        fov_deg,
        width,
        height,
        fov_width_deg=fov_width_deg,
        fov_height_deg=fov_height_deg,
    )
    inside = (
        (depth > 0)
        & (u >= 0)
        & (u < width)
        & (v >= 0)
        & (v < height)
    )
    indices = np.flatnonzero(inside)
    order = indices[np.argsort(depth[indices])[::-1]]
    # Vectorised painter's splat: every point stamps a square block, later
    # (nearer) points overwrite earlier ones.  The legacy per-point Python
    # loop cost ~40 ms for 4000 points; this keeps the identical paint order
    # (far block 3x3 first, then near block 5x5) and only writes the final
    # winning pixel per destination, so the image is byte-identical.
    palette = np.full((len(points), 3), 204, dtype=np.uint8)
    count = min(len(colours), len(points))
    if count > 0:
        rgb = np.clip(np.asarray(colours[:count], dtype=float), 0.0, 1.0)
        palette[:count] = (255.0 * rgb).astype(np.uint8)
    flat = image.reshape(-1, 3)
    pixel_x = np.rint(u).astype(np.int64)
    pixel_y = np.rint(v).astype(np.int64)

    def _splat(group: np.ndarray, radius: int) -> None:
        if group.size == 0:
            return
        offsets = np.arange(-radius, radius + 1, dtype=np.int64)
        ox, oy = np.meshgrid(offsets, offsets, indexing="xy")
        ox = ox.reshape(-1)
        oy = oy.reshape(-1)
        cx = pixel_x[group][:, None] + ox[None, :]
        cy = pixel_y[group][:, None] + oy[None, :]
        valid = (cx >= 0) & (cx < width) & (cy >= 0) & (cy < height)
        if not valid.any():
            return
        rows, cols = np.nonzero(valid)
        dest = cy[rows, cols] * width + cx[rows, cols]
        colour = palette[group[rows]]
        # Rows are generated in paint order, so the last duplicate wins.
        reversed_dest = dest[::-1]
        _, first_reversed = np.unique(reversed_dest, return_index=True)
        winners = dest.size - 1 - first_reversed
        flat[dest[winners]] = colour[winners]

    far = order[depth[order] > 500.0]
    near = order[depth[order] <= 500.0]
    _splat(far, 1)
    _splat(near, 2)
    _draw_text(image, f"扫描点云  {len(indices)}", 10, 10, (220, 232, 248))
    return image
