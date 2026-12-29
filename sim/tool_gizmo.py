"""Interactive tool-frame gizmo: camera maths, picking, drag solving, drawing.

The Studio renders its 3D canvas with an Open3D *offscreen* renderer and then
uploads the pixels into a DearPyGui texture.  There is no scene-graph editor
behind that canvas, so the manipulator has to be built from the same
primitives the operator sees:

* :class:`GizmoCamera` is the exact inverse of the projection
  ``Renderer.setup_camera`` installs (vertical FOV, mm world, pixel space equal
  to the render size).  It is what turns a mouse position into a world ray.
* :func:`build_handles` produces the handle geometry (three axis arrows in
  translate mode, three rings in rotate mode) as world-space polylines rooted
  on the tool frame.  The same polylines are drawn *and* picked, so the arrow
  you see is the arrow you can grab.
* :func:`drag_transform` solves one drag step: a closest-approach parameter
  along the axis for translation, a ray/plane angle for rotation.  Both are
  closed-form -- no iteration, no frame-to-frame drift.
* :func:`draw_handles` rasterises those polylines into the rendered RGB buffer.

Why an overlay instead of 3D geometry: the scanner frame sits at the front
window of a 108x72x52 mm housing that is itself inside a 190 mm ball cage.
Anything drawn there as real geometry is buried inside the housing (only the
outer half of each axis would emerge).  Compositing into the pixel buffer keeps
the manipulator legible from every orbit angle, costs one pass over a few
hundred segments, and -- unlike a DearPyGui drawlist -- shows up in the
``INSPECT_STUDIO_SNAPSHOT`` dump, so it can be verified headlessly.

Nothing here imports Open3D or DearPyGui: the module is pure numpy (PIL only
inside :func:`draw_handles`), which is what lets the drag maths be tested
without a display.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from sim import robot_kinematics

__all__ = [
    "AXIS_COLORS",
    "AXIS_LABELS",
    "GizmoCamera",
    "Handle",
    "GizmoPick",
    "build_axes",
    "build_handles",
    "pick",
    "drag_transform",
    "draw_handles",
    "compose",
    "axis_direction",
    "translate_px_per_mm",
    "rotation_from_rpy_deg",
    "rpy_deg_from_rotation",
    "object_pose_matrix",
    "object_gizmo_frame",
    "pose_from_gizmo_delta",
]

#: X / Y / Z handle colours (0-255). Kept off the pure primaries: a saturated
#: (255,0,0) reads as a flat sticker, while these still separate cleanly from
#: the amber target balls and the cool grey arm.
AXIS_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (232, 72, 60),
    (74, 198, 92),
    (68, 124, 238),
)
AXIS_LABELS: Tuple[str, str, str] = ("X", "Y", "Z")

#: Below this |cos| between an axis and the view ray, dragging along that axis
#: becomes numerically meaningless (the screen motion of a point on the axis
#: collapses to zero). The drag is rejected instead of producing a huge jump.
_MIN_AXIS_COS = 0.12


def axis_direction(frame: np.ndarray, axis: int) -> np.ndarray:
    """Unit direction of one local axis of ``frame`` (0=X, 1=Y, 2=Z)."""
    vector = np.asarray(frame, dtype=float)[:3, int(axis)]
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:  # pragma: no cover - only a degenerate matrix gets here
        return np.array([1.0, 0.0, 0.0] if axis == 0 else ([0.0, 1.0, 0.0] if axis == 1 else [0.0, 0.0, 1.0]))
    return vector / norm


def compose(origin: Sequence[float], rotation: np.ndarray) -> np.ndarray:
    """4x4 frame from an origin and a 3x3 rotation."""
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = np.asarray(rotation, dtype=float).reshape(3, 3)
    matrix[:3, 3] = np.asarray(origin, dtype=float).reshape(3)
    return matrix


def rotation_from_rpy_deg(rpy_deg: Sequence[float]) -> np.ndarray:
    """ZYX rotation from degrees; single source is ``robot_kinematics``."""
    roll, pitch, yaw = [math.radians(float(value)) for value in rpy_deg]
    return np.asarray(robot_kinematics.rotation_from_rpy(roll, pitch, yaw), dtype=float)


def rpy_deg_from_rotation(rotation: np.ndarray) -> np.ndarray:
    """Inverse of :func:`rotation_from_rpy_deg`, in degrees."""
    roll, pitch, yaw = robot_kinematics.rpy_from_rotation(rotation)
    return np.array([math.degrees(roll), math.degrees(pitch), math.degrees(yaw)])


def object_pose_matrix(
    pose: Mapping[str, Sequence[float]], pivot: Sequence[float]
) -> np.ndarray:
    """Rigid delta of a fixture: translate by ``t``, rotate about ``pivot``.

    ``x -> pivot + R @ (x - pivot) + t``.  Rotating about an explicit pivot is
    what makes the Tracker turn at the tripod head instead of spinning around
    the world origin or the camera midpoint.
    """
    translation = np.asarray(pose.get("position_mm") or (0.0, 0.0, 0.0), dtype=float).reshape(3)
    rotation = rotation_from_rpy_deg(pose.get("rpy_deg") or (0.0, 0.0, 0.0))
    centre = np.asarray(pivot, dtype=float).reshape(3)
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation + centre - rotation @ centre
    return matrix


def object_gizmo_frame(
    pose: Mapping[str, Sequence[float]],
    pivot: Sequence[float],
    base_rotation: np.ndarray,
    frame_mode: str,
) -> np.ndarray:
    """Frame the object's handles are rooted on.

    Origin is the *current* pivot (so the ring stays on the tripod head while
    the camera bar swings around it). ``local`` aligns the handles with the
    object body; ``world`` keeps them axis-aligned with the cell.
    """
    translation = np.asarray(pose.get("position_mm") or (0.0, 0.0, 0.0), dtype=float).reshape(3)
    delta_rotation = rotation_from_rpy_deg(pose.get("rpy_deg") or (0.0, 0.0, 0.0))
    rotation = (
        delta_rotation @ np.asarray(base_rotation, dtype=float).reshape(3, 3)
        if frame_mode == "local"
        else np.eye(3, dtype=float)
    )
    return compose(np.asarray(pivot, dtype=float).reshape(3) + translation, rotation)


def pose_from_gizmo_delta(
    pose: Mapping[str, Sequence[float]],
    start_frame: Sequence[Sequence[float]],
    target_frame: Sequence[Sequence[float]],
    mode: str,
) -> Dict[str, List[float]]:
    """Folds one solved drag step into a fixture pose delta.

    ``start_frame`` is the frame the handles were built from at grab time;
    ``target_frame`` is what :func:`drag_transform` returned for this mouse
    position.  Both steps use the same formula -- world vs local only changes
    the axis the solver used -- so switching frames mid-drag is impossible by
    construction (the grab frame is frozen).
    """
    first = np.asarray(start_frame, dtype=float).reshape(4, 4)
    second = np.asarray(target_frame, dtype=float).reshape(4, 4)
    translation = np.asarray(pose.get("position_mm") or (0.0, 0.0, 0.0), dtype=float).reshape(3)
    if mode == "translate":
        # Do not fold numerical noise from an identity step into the rotation.
        return {"position_mm": (translation + second[:3, 3] - first[:3, 3]).tolist(),
                "rpy_deg": [float(value) for value in pose.get("rpy_deg") or (0.0, 0.0, 0.0)]}
    step = second[:3, :3] @ first[:3, :3].T
    rotation = step @ rotation_from_rpy_deg(pose.get("rpy_deg") or (0.0, 0.0, 0.0))
    return {
        "position_mm": translation.tolist(),
        "rpy_deg": rpy_deg_from_rotation(rotation).tolist(),
    }


@dataclass(frozen=True)
class GizmoCamera:
    """Pinhole camera matching ``Renderer.setup_camera``.

    ``forward`` points from the eye towards the look-at centre (the direction
    the renderer looks), ``right``/``up`` are the camera's screen axes in world
    space.  Pixel coordinates are relative to the render buffer's top-left
    corner, exactly like the 1440x900 texture.
    """

    eye: np.ndarray
    forward: np.ndarray
    right: np.ndarray
    up: np.ndarray
    fov_deg: float
    width: int
    height: int
    near: float = 1.0

    @classmethod
    def from_eye(
        cls,
        eye: Sequence[float],
        centre: Sequence[float],
        up_hint: Sequence[float],
        fov_deg: float,
        width: int,
        height: int,
        near: float = 1.0,
    ) -> "GizmoCamera":
        eye_array = np.asarray(eye, dtype=float).reshape(3)
        forward = np.asarray(centre, dtype=float).reshape(3) - eye_array
        forward /= float(np.linalg.norm(forward))
        hint = np.asarray(up_hint, dtype=float).reshape(3)
        right = np.cross(forward, hint)
        norm = float(np.linalg.norm(right))
        if norm < 1e-9:  # pragma: no cover - up parallel to the view axis
            right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
            norm = float(np.linalg.norm(right))
        right /= norm
        up = np.cross(right, forward)
        return cls(eye_array, forward, right, up, float(fov_deg), int(width), int(height), float(near))

    @property
    def _tan_half(self) -> float:
        return math.tan(math.radians(self.fov_deg) * 0.5)

    @property
    def _aspect(self) -> float:
        return float(self.width) / float(max(1, self.height))

    def project(self, points: Sequence[Sequence[float]]) -> Tuple[np.ndarray, np.ndarray]:
        """Projects world points to ``(pixels, visible)``.

        ``pixels`` is ``(N, 2)`` in buffer coordinates; ``visible`` is a bool
        mask that is ``False`` for anything at or behind the near plane.  The
        caller must not draw or pick a segment whose endpoint is invisible --
        a point behind the eye projects to a mirrored, meaningless pixel.
        """
        array = np.asarray(points, dtype=float).reshape(-1, 3)
        delta = array - self.eye
        depth = delta @ self.forward
        safe = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
        scale_x = safe * self._tan_half * self._aspect
        scale_y = safe * self._tan_half
        sx = (delta @ self.right) / scale_x
        sy = (delta @ self.up) / scale_y
        pixels = np.column_stack(((sx + 1.0) * 0.5 * self.width, (1.0 - sy) * 0.5 * self.height))
        return pixels, depth > self.near

    def ray(self, pixel: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        """World-space ray through one buffer pixel (origin, unit direction)."""
        sx = (float(pixel[0]) / float(self.width)) * 2.0 - 1.0
        sy = 1.0 - (float(pixel[1]) / float(self.height)) * 2.0
        direction = (
            self.forward
            + self.right * (sx * self._tan_half * self._aspect)
            + self.up * (sy * self._tan_half)
        )
        return self.eye, direction / float(np.linalg.norm(direction))

    def depth_of(self, point: Sequence[float]) -> float:
        """Distance along the view axis (used to fade the back half of a ring)."""
        return float((np.asarray(point, dtype=float).reshape(3) - self.eye) @ self.forward)

    def depth_of_many(self, points: Sequence[Sequence[float]]) -> np.ndarray:
        """Vectorised :meth:`depth_of` for a whole polyline."""
        array = np.asarray(points, dtype=float).reshape(-1, 3)
        return (array - self.eye) @ self.forward


@dataclass(frozen=True)
class Handle:
    """One grabbable gizmo part: a world polyline plus an optional arrow head."""

    mode: str
    axis: int
    line: np.ndarray
    closed: bool = False
    head: Optional[np.ndarray] = None
    width: float = 3.0


@dataclass(frozen=True)
class GizmoPick:
    """Result of a hit test: the handle and the pixel distance to it."""

    handle: Handle
    distance_px: float

    @property
    def axis(self) -> int:
        return self.handle.axis

    @property
    def mode(self) -> str:
        return self.handle.mode


def build_axes(frame: Sequence[Sequence[float]], *, axis_length: float = 62.0) -> List[Handle]:
    """The coordinate-frame object itself: three RGB shafts from the origin.

    Drawn whenever the 3D canvas shows the scanner, so "where does the sensor
    frame actually point" is answerable without grabbing a handle.  Same
    polyline type as the manipulator, so it flows through the same projection
    and draw code; it is simply never handed to :func:`pick`.

    Shorter than the translate arrows on purpose: the arrows have to be long
    enough to grab, and two triads of the same length read as one confusing
    six-armed star when the gizmo is in translate mode.
    """
    matrix = np.asarray(frame, dtype=float).reshape(4, 4)
    origin = matrix[:3, 3]
    return [
        Handle(
            mode="axes",
            axis=index,
            line=np.array([origin, origin + axis_direction(matrix, index) * axis_length]),
            width=2.0,
        )
        for index in range(3)
    ]


def build_handles(
    frame: Sequence[Sequence[float]],
    mode: str,
    *,
    axis_length: float = 120.0,
    ring_radius: float = 86.0,
    segments: int = 64,
) -> List[Handle]:
    """Builds the handle set for ``mode`` rooted on ``frame``.

    Translate handles are arrows along the frame's own axes; rotate handles are
    full rings in the three axis planes.  Local axes (not world axes) are the
    point: the operator is moving the *scanner*, so "+Z" has to mean the
    optical axis even after the wrist has turned.  It also means the whole
    handle set is rigidly carried by the pose transform, which is what keeps
    the drag path rebuild-free.
    """
    matrix = np.asarray(frame, dtype=float).reshape(4, 4)
    origin = matrix[:3, 3]
    handles: List[Handle] = []
    if mode == "translate":
        for index in range(3):
            direction = axis_direction(matrix, index)
            tip = origin + direction * axis_length
            base = origin + direction * (axis_length - 18.0)
            # A flat triangle is enough at this size; a real cone would cost
            # thousands of triangles for two pixels of silhouette.
            side = np.cross(direction, np.array([0.0, 0.0, 1.0]))
            if float(np.linalg.norm(side)) < 1e-6:
                side = np.cross(direction, np.array([1.0, 0.0, 0.0]))
            side /= float(np.linalg.norm(side))
            head = np.array([tip, base + side * 8.0, base - side * 8.0])
            handles.append(
                Handle(
                    mode="translate",
                    axis=index,
                    line=np.array([origin + direction * 8.0, base]),
                    head=head,
                    width=3.0,
                )
            )
    elif mode == "rotate":
        for index in range(3):
            normal = axis_direction(matrix, index)
            helper = np.array([0.0, 0.0, 1.0])
            if abs(float(np.dot(helper, normal))) > 0.9:
                helper = np.array([1.0, 0.0, 0.0])
            first = np.cross(normal, helper)
            first /= float(np.linalg.norm(first))
            second = np.cross(normal, first)
            angles = np.linspace(0.0, 2.0 * math.pi, int(segments), endpoint=False)
            points = (
                origin
                + np.outer(np.cos(angles), first) * ring_radius
                + np.outer(np.sin(angles), second) * ring_radius
            )
            handles.append(
                Handle(mode="rotate", axis=index, line=points, closed=True, width=3.0)
            )
    else:  # pragma: no cover - the GUI only ever asks for the two modes
        raise ValueError(f"unknown gizmo mode: {mode!r}")
    return handles


def _segment_distance(point: np.ndarray, first: np.ndarray, second: np.ndarray) -> float:
    """Pixel distance from ``point`` to segment ``first``-``second``."""
    span = second - first
    length_sq = float(span @ span)
    if length_sq <= 1e-12:
        return float(np.linalg.norm(point - first))
    t = float((point - first) @ span) / length_sq
    t = max(0.0, min(1.0, t))
    return float(np.linalg.norm(point - (first + t * span)))


def _polyline_distance(pixel: np.ndarray, points: np.ndarray, closed: bool) -> float:
    count = len(points)
    if count == 1:
        return float(np.linalg.norm(pixel - points[0]))
    best = math.inf
    for index in range(count if closed else count - 1):
        best = min(best, _segment_distance(pixel, points[index], points[(index + 1) % count]))
    return best


def _point_in_triangle(point: np.ndarray, first: np.ndarray, second: np.ndarray, third: np.ndarray) -> bool:
    """True when ``point`` lies inside (or on the edge of) a 2-D triangle."""
    def cross(origin: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0]))

    d1 = cross(first, second, point)
    d2 = cross(second, third, point)
    d3 = cross(third, first, point)
    has_neg = d1 < 0.0 or d2 < 0.0 or d3 < 0.0
    has_pos = d1 > 0.0 or d2 > 0.0 or d3 > 0.0
    return not (has_neg and has_pos)


def _triangle_distance(pixel: np.ndarray, triangle: np.ndarray) -> float:
    """Pixel distance to a filled triangle: 0 inside, otherwise nearest edge."""
    first, second, third = (np.asarray(vertex, dtype=float) for vertex in triangle)
    if _point_in_triangle(pixel, first, second, third):
        return 0.0
    return min(
        _segment_distance(pixel, first, second),
        _segment_distance(pixel, second, third),
        _segment_distance(pixel, third, first),
    )


def pick(
    handles: Sequence[Handle],
    camera: GizmoCamera,
    pixel: Sequence[float],
    tolerance_px: float = 10.0,
) -> Optional[GizmoPick]:
    """Returns the nearest handle within ``tolerance_px``, or ``None``.

    Only the currently displayed mode is tested, so an arrow can never be
    selected while the rings are on screen.  Segments with an endpoint behind
    the eye are skipped: their projected pixels are mirrored across the image
    and would otherwise create phantom hit zones.  A translate arrow's head is
    part of its grab area: the head is drawn from the shaft end to the tip, so
    testing only the shaft made the arrowhead — the obvious place to click —
    miss once the camera was close enough that 18 mm spans more than the
    tolerance.
    """
    target = np.asarray(pixel, dtype=float).reshape(2)
    best: Optional[GizmoPick] = None
    for handle in handles:
        pixels, visible = camera.project(handle.line)
        if not np.any(visible):
            continue
        # Mask invisible endpoints by collapsing those segments to a point far
        # away: simpler and cheaper than rebuilding the polyline index map.
        segments = pixels.copy()
        segments[~visible] = np.array([1e6, 1e6])
        distance = _polyline_distance(target, segments, handle.closed and bool(np.all(visible)))
        if handle.head is not None:
            head_pixels, head_visible = camera.project(handle.head)
            if bool(np.all(head_visible)):
                distance = min(distance, _triangle_distance(target, head_pixels))
        if distance <= tolerance_px and (best is None or distance < best.distance_px):
            best = GizmoPick(handle, distance)
    return best


def _closest_axis_parameter(
    ray_origin: np.ndarray,
    ray_direction: np.ndarray,
    line_origin: np.ndarray,
    line_direction: np.ndarray,
) -> Optional[float]:
    """Parameter ``s`` of the point on ``origin + s*dir`` closest to the ray."""
    cosine = float(ray_direction @ line_direction)
    denominator = 1.0 - cosine * cosine
    if denominator < _MIN_AXIS_COS * _MIN_AXIS_COS:
        return None  # looking straight down the axis: screen motion is 1:1 lost
    offset = line_origin - ray_origin
    distance = float(line_direction @ offset)
    along_ray = float(ray_direction @ offset)
    return float((cosine * along_ray - distance) / denominator)


def _ray_plane(
    ray_origin: np.ndarray,
    ray_direction: np.ndarray,
    plane_origin: np.ndarray,
    normal: np.ndarray,
) -> Optional[np.ndarray]:
    denominator = float(ray_direction @ normal)
    if abs(denominator) < 1e-6:
        return None
    distance = float((plane_origin - ray_origin) @ normal) / denominator
    if distance <= 0.0:
        return None  # plane is behind the camera
    return ray_origin + ray_direction * distance


def drag_transform(
    mode: str,
    axis: int,
    start_frame: Sequence[Sequence[float]],
    camera: GizmoCamera,
    start_pixel: Sequence[float],
    now_pixel: Sequence[float],
) -> Optional[np.ndarray]:
    """One drag step: the new tool frame for this mouse movement.

    Translation uses the closest-approach parameter of the mouse ray against
    the handle axis, so the grabbed point tracks the cursor exactly along that
    axis no matter how oblique the view is.  Rotation intersects the ray with
    the ring's plane and takes the signed angle about the ring normal.

    ``None`` means "this drag cannot be resolved from here" (axis nearly
    parallel to the view ray, or the ring plane behind the camera); the caller
    keeps the previous pose rather than applying a garbage step.
    """
    frame = np.asarray(start_frame, dtype=float).reshape(4, 4)
    origin = frame[:3, 3].copy()
    direction = axis_direction(frame, int(axis))
    start_origin, start_direction = camera.ray(start_pixel)
    now_origin, now_direction = camera.ray(now_pixel)

    if mode == "translate":
        first = _closest_axis_parameter(start_origin, start_direction, origin, direction)
        second = _closest_axis_parameter(now_origin, now_direction, origin, direction)
        if first is None or second is None:
            return None
        moved = origin + direction * (second - first)
        return compose(moved, frame[:3, :3])

    if mode == "rotate":
        first_hit = _ray_plane(start_origin, start_direction, origin, direction)
        now_hit = _ray_plane(now_origin, now_direction, origin, direction)
        if first_hit is None or now_hit is None:
            return None
        first_vector = first_hit - origin
        now_vector = now_hit - origin
        if float(np.linalg.norm(first_vector)) < 1e-6 or float(np.linalg.norm(now_vector)) < 1e-6:
            return None
        cross = np.cross(first_vector, now_vector)
        angle = math.atan2(float(cross @ direction), float(first_vector @ now_vector))
        # Rodrigues about the frozen axis direction.
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        skew = np.array(
            [[0.0, -direction[2], direction[1]],
             [direction[2], 0.0, -direction[0]],
             [-direction[1], direction[0], 0.0]]
        )
        rotation = cos_a * np.eye(3) + sin_a * skew + (1.0 - cos_a) * np.outer(direction, direction)
        return compose(origin, rotation @ frame[:3, :3])

    return None  # pragma: no cover - only translate/rotate exist


def translate_px_per_mm(camera: GizmoCamera, origin: Sequence[float]) -> float:
    """Approximate screen scale at a world point (pixels per millimetre)."""
    depth = max(1.0, camera.depth_of(origin))
    return float(camera.height) / (2.0 * depth * camera._tan_half)


def _rgb(color: Tuple[int, int, int], alpha: int) -> Tuple[int, int, int, int]:
    return int(color[0]), int(color[1]), int(color[2]), int(alpha)


_LABEL_FONT: Any = None
_LABEL_FONT_READY = False


def _handle_label_font() -> Any:
    """Cached label font for :func:`draw_handles`.

    Resolving ``arialbd.ttf`` walks the system font directories (~0.7 ms per
    call on Windows); the gizmo draws twice per frame, so the lookup alone
    cost ~1.4 ms of every orbit tick.  The font object is stateless between
    draws, so one cached instance serves every call.
    """
    global _LABEL_FONT, _LABEL_FONT_READY
    if _LABEL_FONT_READY:
        return _LABEL_FONT
    from PIL import ImageFont

    font = None
    try:
        font = ImageFont.truetype("arialbd.ttf", 15)
    except Exception:  # pragma: no cover - no TTF on this machine
        try:
            font = ImageFont.load_default()
        except Exception:  # pragma: no cover - PIL without a font at all
            font = None
    _LABEL_FONT = font
    _LABEL_FONT_READY = True
    return font


def draw_handles(
    rgb: np.ndarray,
    camera: GizmoCamera,
    handles: Sequence[Handle],
    origin: Sequence[float],
    *,
    active_axis: Optional[int] = None,
    origin_radius: float = 4.0,
    labels: bool = False,
    in_place: bool = False,
) -> np.ndarray:
    """Composites the handles into an ``H x W x 3`` uint8 buffer.

    Returns a *new* array: the caller may be holding the previous frame as the
    last-good fallback, and drawing into that would leave handle trails across
    a dropped frame.  When PIL is unavailable the input is returned untouched
    (the gizmo is an aid, never a reason to fail a render).

    ``in_place`` is an internal fast path for callers that already own a fresh
    buffer (the second overlay pass in ``_compose_gizmo``): it skips the
    3.9 MB full-frame copy when the input cannot alias the cached fallback
    frame.  Keep it ``False`` for anything else.

    ``labels`` writes X / Y / Z just past each shaft tip.  Colour alone is
    ambiguous once two axes project close together (a wrist-down view), and a
    letter costs one glyph.

    Only the projected bounding box of the manipulator is composited, not the
    whole canvas.  A full 1440x900 RGBA overlay plus its alpha composite
    measured ~10 ms per call -- two calls per orbit frame was the largest
    single paint cost after the GPU read-back itself. The gizmo covers a few
    hundred pixels, so drawing and blending a padded crop of that box produces
    the identical pixels for ~1 ms. Pixels outside the box are a plain copy of
    the input, which is also what the whole-frame version produced (its overlay
    was fully transparent there).
    """
    if not handles:
        return rgb
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:  # pragma: no cover - PIL ships with the GUI stack
        return rgb

    height, width = rgb.shape[:2]
    origin = np.asarray(origin, dtype=float).reshape(3)
    origin_depth = camera.depth_of(origin)
    font = _handle_label_font() if labels else None

    # One projection pass, kept so the drawing pass below does not repeat it.
    projected: List[Tuple[Handle, np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray]]]] = []
    low = np.array([np.inf, np.inf])
    high = np.array([-np.inf, -np.inf])
    for handle in handles:
        pixels, visible = camera.project(handle.line)
        head = camera.project(handle.head) if handle.head is not None else None
        projected.append((handle, pixels, visible, head))
        if bool(np.any(visible)):
            low = np.minimum(low, pixels[visible].min(axis=0))
            high = np.maximum(high, pixels[visible].max(axis=0))
        if head is not None and bool(np.any(head[1])):
            low = np.minimum(low, head[0][head[1]].min(axis=0))
            high = np.maximum(high, head[0][head[1]].max(axis=0))
    origin_pixels, origin_visible = camera.project(origin.reshape(1, 3))
    origin_on_screen = bool(origin_visible[0])
    if origin_on_screen:
        low = np.minimum(low, origin_pixels[0])
        high = np.maximum(high, origin_pixels[0])

    if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
        return rgb  # nothing projects in front of the camera

    # Margin: widest shaft rim, the origin dot, and -- when labels are on -- a
    # glyph drawn a few pixels past each tip.
    margin = max([handle.width for handle in handles] + [origin_radius]) + 6.0
    if labels:
        margin = max(margin, 40.0)
    x0 = max(0, int(math.floor(low[0] - margin)))
    y0 = max(0, int(math.floor(low[1] - margin)))
    x1 = min(width, int(math.ceil(high[0] + margin)) + 1)
    y1 = min(height, int(math.ceil(high[1] + margin)) + 1)
    if x1 <= x0 or y1 <= y0:
        return rgb

    overlay = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    def _shift(point: Any) -> Tuple[float, float]:
        return float(point[0]) - x0, float(point[1]) - y0

    for handle, pixels, visible, head in projected:
        colour = AXIS_COLORS[handle.axis % len(AXIS_COLORS)]
        is_active = active_axis is not None and handle.axis == active_axis
        width_px = handle.width + (2.0 if is_active else 0.0)
        # The half of a ring that is behind its own plane reads as "inside" the
        # frame; fading it is what makes three overlapping circles legible.
        # Depth along the view axis is exact for this test (no per-pixel
        # occlusion is available in an overlay).
        hidden = camera.depth_of_many(handle.line) > (origin_depth + 2.0) if handle.closed else None
        count = len(pixels)
        for index in range(count if handle.closed else count - 1):
            first = index
            second = (index + 1) % count
            if not (visible[first] and visible[second]):
                continue
            faded = bool(hidden is not None and hidden[first] and hidden[second])
            start = _shift(pixels[first])
            end = _shift(pixels[second])
            # Two passes: a soft dark rim, then the core. PIL has no
            # anti-aliased line, and a bare 3 px shaft reads as a jagged
            # sticker over pale geometry; the translucent rim plus a dark
            # edge fixes both without the cost of supersampling the overlay.
            draw.line([start, end], fill=(10, 12, 16, 110), width=int(round(width_px)) + 2)
            draw.line([start, end], fill=_rgb(colour, 70 if faded else 255), width=int(round(width_px)))
        if head is not None:
            head_pixels, head_visible = head
            if bool(np.all(head_visible)):
                draw.polygon([_shift(point) for point in head_pixels], fill=_rgb(colour, 255))
        if font is not None and (handle.head is not None or handle.mode == "axes"):
            tip_pixels, tip_visible = camera.project(handle.line[-1:])
            if bool(tip_visible[0]):
                label = AXIS_LABELS[handle.axis % len(AXIS_LABELS)]
                x, y = _shift(tip_pixels[0])
                x, y = x + 4.0, y - 7.0
                # Dark offset copy first: a bare glyph vanishes over the pale
                # workpiece once the arm swings across it.
                draw.text((x + 1.0, y + 1.0), label, font=font, fill=(12, 14, 18, 220))
                draw.text((x, y), label, font=font, fill=_rgb(colour, 255))

    # Origin marker last so it sits above every shaft.
    if origin_on_screen:
        x, y = _shift(origin_pixels[0])
        draw.ellipse(
            [x - origin_radius, y - origin_radius, x + origin_radius, y + origin_radius],
            fill=(245, 245, 245, 255),
        )

    crop = np.ascontiguousarray(rgb[y0:y1, x0:x1, :3])
    composited = Image.alpha_composite(Image.fromarray(crop).convert("RGBA"), overlay)
    out = rgb if in_place else np.array(rgb, dtype=np.uint8, copy=True)
    out[y0:y1, x0:x1] = np.asarray(composited.convert("RGB"), dtype=np.uint8)
    return out
