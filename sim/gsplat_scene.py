# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lightweight 3D Gaussian Splatting (3DGS) for the simulation layer.

Why this module exists
----------------------
The weekly survey (3DGS sheet, e.g. AGILE-GS / PlanGS / Informative Object-centric
NBV / LiTe-GS) shows that a radiance field is a better *planning* signal than a
binary visibility test: "how much would the sensor actually learn from this
view?" is answered by rendering, not by counting triangles.  This module brings
that signal into InspectStudio without pulling a training stack into the app.

Backends
--------
``gsplat`` (https://github.com/nerfstudio-project/gsplat, Apache-2.0) is the
chosen upstream library: it is a *lightweight* wheel (pure-python + JIT CUDA),
it is what the PyPI ``gaussian-splatting`` package itself depends on, and it
implements the same EWA splatting formulation used below.  Importing it needs a
CUDA-capable torch, which a measuring cell may not have, so this module always
ships a deterministic NumPy rasteriser as the fallback:

* ``backend="gsplat"``  -- upstream GPU rasteriser, imported lazily;
* ``backend="numpy"``   -- built-in EWA rasteriser, no extra dependency;
* ``backend="auto"``    -- ``gsplat`` when importable, else ``numpy``.

Both paths share :class:`GaussianSplatScene`, the standard INRIA ``.ply``
layout (``x y z nx ny nz f_dc_0..2 opacity scale_0..2 rot_0..3``), and the same
camera convention as :mod:`sim.camera_sim` (camera looks along local ``-Z``,
``u = cx + fx * x / z``), so a rendered splat lines up with the previews.

.. note::
   ``scale_*`` is stored **logarithmically** and ``opacity`` as a **logit**,
   exactly as the 3DGS trainer writes them; :meth:`GaussianSplatScene` keeps
   linear values in memory and converts on load/save.
"""

from __future__ import annotations

import glob
import math
import os
import shutil
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "GSplatUnavailable",
    "GaussianSplatScene",
    "available_backends",
    "active_backend",
    "load_ply",
    "save_ply",
    "splat_from_mesh",
    "render",
    "camera_view_matrix",
    "sh_dc_to_rgb",
    "rgb_to_sh_dc",
]

#: 0-th order spherical-harmonic normalisation used by 3DGS.
SH_C0 = 0.28209479177387814


class GSplatUnavailable(RuntimeError):
    """Raised when the requested GPU backend is not importable."""


# ---------------------------------------------------------------------------
# Camera helpers (same convention as sim.camera_sim / sim.sensor_views)
# ---------------------------------------------------------------------------
def _quaternion_matrix(quaternion: Sequence[float]) -> np.ndarray:
    """``wxyz`` quaternion -> 3x3 rotation, normalised input or identity."""
    values = np.asarray(list(quaternion or []), dtype=float).reshape(-1)
    if values.size != 4 or not np.all(np.isfinite(values)):
        return np.eye(3)
    norm = float(np.linalg.norm(values))
    if norm < 1e-12:
        return np.eye(3)
    w, x, y, z = values / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def camera_view_matrix(camera: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Returns ``(R, t)`` with ``p_cam = p_world @ R + t`` for a camera pose.

    ``R`` is the rotation whose rows are the camera axes in world coordinates,
    matching ``(points - origin) @ rotation`` in :mod:`sim.camera_sim`.
    """
    origin = np.asarray(camera.get("position_mm", [0.0, 0.0, 0.0]), dtype=float).reshape(3)
    rotation = _quaternion_matrix(camera.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0]))
    return rotation, -origin @ rotation


def _intrinsics(camera: Mapping[str, Any], width: int, height: int) -> Tuple[float, float, float, float]:
    fov = float(camera.get("fov_deg") or 60.0)
    cx, cy = 0.5 * float(width), 0.5 * float(height)
    fy = cy / math.tan(math.radians(min(179.0, max(1.0, fov))) * 0.5)
    fx = fy  # camera_sim derives fx/fy from the *height* (vertical FOV)
    return fx, fy, cx, cy


def sh_dc_to_rgb(dc: np.ndarray) -> np.ndarray:
    """3DGS stores colour as SH DC; convert to ``[0, 1]`` RGB."""
    return np.clip(np.asarray(dc, dtype=float) * SH_C0 + 0.5, 0.0, 1.0)


def rgb_to_sh_dc(rgb: np.ndarray) -> np.ndarray:
    return (np.asarray(rgb, dtype=float) - 0.5) / SH_C0


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------
def _normalise_quaternions(rotations: np.ndarray) -> np.ndarray:
    values = np.asarray(rotations, dtype=float).reshape(-1, 4)
    norms = np.linalg.norm(values, axis=1)
    safe = np.where(norms > 1e-12, norms, 1.0)
    values = values / safe[:, None]
    values[norms <= 1e-12] = np.array([1.0, 0.0, 0.0, 0.0])
    return values


@dataclass
class GaussianSplatScene:
    """A radiance field in the standard 3DGS parameterisation (linear units).

    ``scales`` are the *standard deviations* (mm) along the Gaussian axes and
    ``opacities`` are in ``[0, 1]`` -- the logarithmic/logit encodings only
    exist in the ``.ply`` file, never here.
    """

    positions: np.ndarray
    scales: np.ndarray
    rotations: np.ndarray
    opacities: np.ndarray
    colors: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=float).reshape(-1, 3)
        count = len(self.positions)
        self.scales = np.asarray(self.scales, dtype=float).reshape(count, 3)
        self.rotations = _normalise_quaternions(self.rotations)
        if self.rotations.shape != (count, 4):
            raise ValueError("rotations must be (N, 4)")
        self.opacities = np.clip(np.asarray(self.opacities, dtype=float).reshape(count), 0.0, 1.0)
        self.colors = np.clip(np.asarray(self.colors, dtype=float).reshape(count, 3), 0.0, 1.0)
        if np.any(self.scales <= 0.0):
            raise ValueError("scales must be positive (linear standard deviations)")

    def __len__(self) -> int:
        return len(self.positions)

    # -- covariance ------------------------------------------------------
    def covariances(self) -> np.ndarray:
        """World-space 3x3 covariance of every Gaussian."""
        rotation = _quaternion_matrices(self.rotations)
        scaled = rotation * self.scales[:, None, :]  # R * diag(s)
        return scaled @ np.transpose(scaled, (0, 2, 1))

    def transformed(self, matrix: np.ndarray) -> "GaussianSplatScene":
        """Rigid transform of the whole field (workpiece / turntable moves)."""
        frame = np.asarray(matrix, dtype=float).reshape(4, 4)
        rotation = frame[:3, :3]
        positions = self.positions @ rotation.T + frame[:3, 3]
        # Rotate the Gaussian frames: q' = q_delta * q (wxyz).
        quat = _matrix_quaternion(rotation)
        rotations = _quaternion_multiply(np.broadcast_to(quat, (len(self), 4)), self.rotations)
        return GaussianSplatScene(
            positions, self.scales, rotations, self.opacities, self.colors, dict(self.metadata)
        )

    def to_payload(self) -> Dict[str, Any]:
        """JSON-friendly summary (counts only; the arrays stay in memory)."""
        return {
            "count": int(len(self)),
            "position_bounds_mm": [
                [float(v) for v in self.positions.min(axis=0)],
                [float(v) for v in self.positions.max(axis=0)],
            ] if len(self) else [],
            "metadata": dict(self.metadata),
        }


def _quaternion_matrices(rotations: np.ndarray) -> np.ndarray:
    w, x, y, z = rotations[:, 0], rotations[:, 1], rotations[:, 2], rotations[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1),
    ], axis=1)


def _quaternion_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    w2, x2, y2, z2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return _normalise_quaternions(np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=1))


def _matrix_quaternion(matrix: np.ndarray) -> np.ndarray:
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
            s = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            w = (matrix[2, 1] - matrix[1, 2]) / s
            x = 0.25 * s
            y = (matrix[0, 1] + matrix[1, 0]) / s
            z = (matrix[0, 2] + matrix[2, 0]) / s
        elif index == 1:
            s = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            w = (matrix[0, 2] - matrix[2, 0]) / s
            x = (matrix[0, 1] + matrix[1, 0]) / s
            y = 0.25 * s
            z = (matrix[1, 2] + matrix[2, 1]) / s
        else:
            s = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            w = (matrix[1, 0] - matrix[0, 1]) / s
            x = (matrix[0, 2] + matrix[2, 0]) / s
            y = (matrix[1, 2] + matrix[2, 1]) / s
            z = 0.25 * s
    return _normalise_quaternions(np.array([[w, x, y, z]]))[0]


# ---------------------------------------------------------------------------
# PLY I/O (standard 3DGS layout, binary little endian or ASCII)
# ---------------------------------------------------------------------------
_PLY_TYPES = {
    "char": "b", "int8": "b", "uchar": "B", "uint8": "B",
    "short": "h", "int16": "h", "ushort": "H", "uint16": "H",
    "int": "i", "int32": "i", "uint": "I", "uint32": "I",
    "float": "f", "float32": "f", "double": "d", "float64": "d",
}


def _read_ply_header(stream: Any) -> Tuple[Dict[str, Any], List[Tuple[str, str]]]:
    if stream.readline().strip() != b"ply":
        raise ValueError("not a PLY file")
    fmt = ""
    elements: List[Dict[str, Any]] = []
    while True:
        line = stream.readline()
        if not line:
            raise ValueError("truncated PLY header")
        text = line.decode("ascii", "ignore").strip()
        if text == "end_header":
            break
        if text.startswith("format"):
            fmt = text.split()[1]
        elif text.startswith("element"):
            _, name, count = text.split()
            elements.append({"name": name, "count": int(count), "properties": []})
        elif text.startswith("property") and elements:
            parts = text.split()
            if parts[1] == "list":
                elements[-1]["properties"].append((parts[4], "list", parts[2], parts[3]))
            else:
                elements[-1]["properties"].append((parts[2], parts[1]))
    return {"format": fmt, "elements": elements}, []


def load_ply(path: str) -> GaussianSplatScene:
    """Reads a 3DGS ``.ply`` into linear parameters.

    Extra properties (higher-order SH, normals, trainer bookkeeping) are
    ignored, so a file straight from Inria/gsplat/LichtFeld loads unchanged.
    """
    with open(path, "rb") as stream:
        header, _ = _read_ply_header(stream)
        element = next(
            (item for item in header["elements"] if item["name"] == "vertex"), None
        )
        if element is None:
            raise ValueError("PLY has no vertex element")
        names = [prop[0] for prop in element["properties"] if prop[1] != "list"]
        count = int(element["count"])
        if header["format"] == "ascii":
            rows = []
            for _ in range(count):
                rows.append([float(v) for v in stream.readline().split()])
            table: Dict[str, np.ndarray] = {
                name: np.asarray([row[index] for row in rows], dtype=float)
                for index, name in enumerate(names)
            }
        elif header["format"] in ("binary_little_endian", "binary_big_endian"):
            endian = "<" if header["format"] == "binary_little_endian" else ">"
            layout = []
            for name in names:
                kind = next(prop[1] for prop in element["properties"] if prop[0] == name)
                code = _PLY_TYPES[kind]
                layout.append((name, endian + code))
            dtype = np.dtype(layout)
            raw = np.frombuffer(stream.read(dtype.itemsize * count), dtype=dtype, count=count)
            table = {name: np.asarray(raw[name], dtype=float) for name, _ in layout}
        else:
            raise ValueError(f"unsupported PLY format {header['format']!r}")
    return _scene_from_table(table)


def _scene_from_table(table: Mapping[str, np.ndarray]) -> GaussianSplatScene:
    required = {"x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2",
                "rot_0", "rot_1", "rot_2", "rot_3"}
    missing = required - set(table)
    if missing:
        raise ValueError(f"not a 3DGS PLY, missing {sorted(missing)}")
    positions = np.column_stack([table["x"], table["y"], table["z"]])
    scales = np.exp(np.column_stack([table["scale_0"], table["scale_1"], table["scale_2"]]))
    rotations = np.column_stack([table["rot_0"], table["rot_1"], table["rot_2"], table["rot_3"]])
    opacities = 1.0 / (1.0 + np.exp(-np.asarray(table["opacity"], dtype=float)))
    if "f_dc_0" in table:
        dc = np.column_stack([table["f_dc_0"], table["f_dc_1"], table["f_dc_2"]])
        colors = sh_dc_to_rgb(dc)
    elif "red" in table:
        colors = np.column_stack([table["red"], table["green"], table["blue"]]) / 255.0
    else:
        colors = np.full((len(positions), 3), 0.5)
    return GaussianSplatScene(positions, scales, rotations, opacities, colors)


def save_ply(scene: GaussianSplatScene, path: str) -> str:
    """Writes ``scene`` in the standard 3DGS layout (binary little endian)."""
    scales = np.log(np.clip(scene.scales, 1e-6, None))
    opacity = np.log(np.clip(scene.opacities, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - scene.opacities, 1e-6, 1.0))
    dc = rgb_to_sh_dc(scene.colors)
    columns = [
        ("x", scene.positions[:, 0]), ("y", scene.positions[:, 1]), ("z", scene.positions[:, 2]),
        ("nx", np.zeros(len(scene))), ("ny", np.zeros(len(scene))), ("nz", np.zeros(len(scene))),
        ("f_dc_0", dc[:, 0]), ("f_dc_1", dc[:, 1]), ("f_dc_2", dc[:, 2]),
        ("opacity", opacity),
        ("scale_0", scales[:, 0]), ("scale_1", scales[:, 1]), ("scale_2", scales[:, 2]),
        ("rot_0", scene.rotations[:, 0]), ("rot_1", scene.rotations[:, 1]),
        ("rot_2", scene.rotations[:, 2]), ("rot_3", scene.rotations[:, 3]),
    ]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(scene)}"]
    header += [f"property float {name}" for name, _ in columns]
    header.append("end_header")
    with open(path, "wb") as stream:
        stream.write(("\n".join(header) + "\n").encode("ascii"))
        dtype = np.dtype([(name, "<f4") for name, _ in columns])
        raw = np.empty(len(scene), dtype=dtype)
        for name, values in columns:
            raw[name] = values
        stream.write(raw.tobytes())
    return path


# ---------------------------------------------------------------------------
# Mesh -> Gaussians (CAD scene becomes a radiance field for planning)
# ---------------------------------------------------------------------------
def _triangle_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    if len(triangles) == 0:
        return np.zeros((0, 3))
    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    return np.divide(
        normals, np.where(lengths > 1e-12, lengths, 1.0)[:, None],
        out=np.zeros_like(normals), where=lengths[:, None] > 1e-12,
    )


def splat_from_mesh(
    vertices: Any,
    triangles: Any,
    *,
    spacing_mm: float = 6.0,
    flatten: float = 0.18,
    color: Sequence[float] = (0.62, 0.66, 0.72),
    seed: int = 0,
) -> GaussianSplatScene:
    """Samples a triangle mesh into an oriented Gaussian field.

    This is the real-to-sim bridge the 3DGS literature uses (e.g. *Humanoid
    Everywhere*): the CAD part is turned into a radiance field once, and every
    planning render afterwards uses the same representation as a reconstructed
    scan would.  Gaussians are flattened along the surface normal
    (``flatten`` x tangential scale) so a rendered edge stays sharp, which is
    what makes the alpha image usable as a coverage signal.
    """
    verts = np.asarray(vertices, dtype=float).reshape(-1, 3)
    tris = np.asarray(triangles, dtype=int).reshape(-1, 3)
    if len(verts) == 0 or len(tris) == 0:
        return GaussianSplatScene(
            np.zeros((0, 3)), np.ones((0, 3)), np.zeros((0, 4)),
            np.zeros(0), np.zeros((0, 3)),
        )
    normals = _triangle_normals(verts, tris)
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(int(seed))
    spacing = max(0.5, float(spacing_mm))
    per_triangle = np.maximum(1, np.ceil(areas / (spacing * spacing * 0.5)).astype(np.int64))
    points: List[np.ndarray] = []
    normals_out: List[np.ndarray] = []
    for index, count in enumerate(per_triangle):
        # Deterministic barycentric jitter: sqrt(u) keeps the density uniform.
        u = rng.random(count)
        v = rng.random(count)
        flip = u + v > 1.0
        u[flip] = 1.0 - u[flip]
        v[flip] = 1.0 - v[flip]
        triangle = tris[index]
        points.append(
            a[index] + u[:, None] * (b[index] - a[index]) + v[:, None] * (c[index] - a[index])
        )
        normals_out.append(np.broadcast_to(normals[index], (count, 3)))
    positions = np.vstack(points)
    directions = np.vstack(normals_out)
    # Any unit quaternion whose +Z maps onto the surface normal will do:
    # the flattened axis is the third one.
    rotations = _quaternion_from_z(directions)
    scales = np.column_stack([
        np.full(len(positions), spacing * 0.6),
        np.full(len(positions), spacing * 0.6),
        np.full(len(positions), max(0.05, spacing * float(flatten))),
    ])
    return GaussianSplatScene(
        positions, scales, rotations, np.full(len(positions), 0.95),
        np.tile(np.asarray(color, dtype=float).reshape(3), (len(positions), 1)),
        {"source": "mesh", "spacing_mm": spacing, "triangles": int(len(tris))},
    )


def _quaternion_from_z(directions: np.ndarray) -> np.ndarray:
    """Quaternions (wxyz) rotating local +Z onto ``directions``."""
    z = np.array([0.0, 0.0, 1.0])
    dot = np.clip(directions @ z, -1.0, 1.0)
    result = np.zeros((len(directions), 4))
    result[:, 0] = 1.0 + dot
    cross = np.cross(np.broadcast_to(z, directions.shape), directions)
    result[:, 1:] = cross
    # Antiparallel rows: rotate pi about +X.
    opposite = dot < -0.999999
    result[opposite] = np.array([0.0, 1.0, 0.0, 0.0])
    norms = np.linalg.norm(result, axis=1)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return result / safe[:, None]


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
#: Backend probe result, cached: ``available_backends`` is called by every
#: ``render(..., backend="auto")`` and importing torch costs ~1 s on Windows.
_AVAILABLE_CACHE: Optional[Dict[str, bool]] = None


def available_backends() -> Dict[str, bool]:
    """Which rasterisers can be used right now (never raises)."""
    global _AVAILABLE_CACHE
    if _AVAILABLE_CACHE is not None:
        return dict(_AVAILABLE_CACHE)
    found = {"numpy": True}
    try:  # pragma: no cover - depends on the installed GPU stack
        import torch  # noqa: F401
        import gsplat  # noqa: F401
        found["gsplat"] = bool(torch.cuda.is_available())
    except Exception:
        found["gsplat"] = False
    _AVAILABLE_CACHE = dict(found)
    return found


def active_backend() -> str:
    """``"gsplat"`` when the upstream GPU rasteriser is usable, else ``"numpy"``."""
    return "gsplat" if available_backends().get("gsplat") else "numpy"


def _patch_windows_jit_flags() -> None:
    """Drops GCC-only compile flags before gsplat hands them to ``cl.exe``.

    gsplat's JIT always passes ``-Wno-attributes``; MSVC rejects it with
    ``D8021: invalid numeric argument``, so the upstream CUDA backend cannot be
    built on Windows as shipped.  The patch only touches the host flag list
    (``-O3`` -> ``/O2``, ``-W*`` dropped); NVCC flags are left untouched.
    """
    if os.name != "nt":
        return
    from torch.utils import cpp_extension

    current_load = cpp_extension.load
    current_jit = getattr(cpp_extension, "_jit_compile", None)
    if getattr(current_load, "_inspect_studio_windows_flags", False):
        return

    def _clean(flags: Optional[Sequence[str]]) -> Optional[List[str]]:
        if flags is None:
            return None
        cleaned: List[str] = []
        for flag in flags:
            if isinstance(flag, str) and (flag.startswith("-W") or flag.startswith("-f")):
                continue  # GCC/Clang diagnostics + codegen flags cl.exe rejects
            cleaned.append({"-O3": "/O2", "-O0": "/Od"}.get(flag, flag))
        return cleaned

    def load(name, sources, extra_cflags=None, extra_cuda_cflags=None, **kwargs):
        # NVCC keeps its GNU-style flags (``-O3``, ``-use_fast_math``); only the
        # host compiler gets the MSVC spelling.
        return current_load(
            name, sources,
            extra_cflags=_clean(extra_cflags),
            extra_cuda_cflags=extra_cuda_cflags,
            **kwargs,
        )

    load._inspect_studio_windows_flags = True  # type: ignore[attr-defined]
    cpp_extension.load = load
    # gsplat imports the private helper directly (``_backend.py``:
    # ``from torch.utils.cpp_extension import _jit_compile``), so patching the
    # public ``load`` alone would never reach its build.
    if current_jit is not None:
        def _jit_compile(name, sources, extra_cflags=None, extra_cuda_cflags=None, *args, **kwargs):
            return current_jit(
                name, sources, _clean(extra_cflags), extra_cuda_cflags, *args, **kwargs
            )

        _jit_compile._inspect_studio_windows_flags = True  # type: ignore[attr-defined]
        cpp_extension._jit_compile = _jit_compile


#: The VS dev environment only has to be imported once per process.
_TOOLCHAIN_READY = False


def _prepare_windows_toolchain() -> None:
    """Loads the MSVC environment and pins the CUDA arch before a JIT build.

    torch always re-runs its compiler probe when it loads a JIT extension, even
    when every object file is already built, so a normal desktop session (no
    "Developer Command Prompt") would make the GPU backend look unavailable.
    Importing ``vcvars64.bat`` once gives ``cl`` plus the ``INCLUDE``/``LIB``
    variables a real build needs; the CUDA architecture is pinned to the local
    GPU so a later session reuses the cached extension instead of rebuilding it
    with torch's default fat binary.
    """
    global _TOOLCHAIN_READY
    if os.name != "nt" or _TOOLCHAIN_READY:
        return
    _TOOLCHAIN_READY = True
    # English compiler banners: torch probes ``cl`` and decodes stdout with the
    # OEM code page, which raises on a localised (e.g. Chinese) toolchain.
    os.environ.setdefault("VSLANG", "1033")
    if not shutil.which("cl"):
        roots = [
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        ]
        scripts: List[str] = []
        for root in roots:
            if root:
                scripts.extend(glob.glob(os.path.join(
                    root, "Microsoft Visual Studio", "2022", "*", "VC", "Auxiliary",
                    "Build", "vcvars64.bat",
                )))
        if scripts:
            try:
                import subprocess
                output = subprocess.run(
                    f'"{scripts[0]}" && set', shell=True, capture_output=True,
                    text=True, errors="ignore", timeout=120,
                ).stdout
                for line in output.splitlines():
                    if "=" in line:
                        key, value = line.split("=", 1)
                        os.environ[key] = value
            except Exception:  # pragma: no cover - toolchain probing is best-effort
                pass
    try:
        import torch
        if torch.cuda.is_available() and not os.environ.get("TORCH_CUDA_ARCH_LIST"):
            major, minor = torch.cuda.get_device_capability(0)
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    except Exception:  # pragma: no cover - torch is optional for the NumPy path
        pass


def _render_gsplat(
    scene: GaussianSplatScene, camera: Mapping[str, Any], width: int, height: int
) -> Dict[str, Any]:  # pragma: no cover - exercised only with a CUDA stack
    """Renders through the upstream ``gsplat`` rasteriser.

    The adapter is deliberately thin: the arrays use the same units/layout as
    :class:`GaussianSplatScene`, so switching backends never changes a caller.
    """
    try:
        import torch
        _patch_windows_jit_flags()
        _prepare_windows_toolchain()
        from gsplat import rasterization
    except Exception as exc:
        raise GSplatUnavailable(
            "gsplat is not installed (pip install gsplat); using the NumPy backend"
        ) from exc
    if not torch.cuda.is_available():
        raise GSplatUnavailable("gsplat needs a CUDA device; using the NumPy backend")
    device = torch.device("cuda")
    rotation, translation = camera_view_matrix(camera)
    fx, fy, cx, cy = _intrinsics(camera, width, height)
    means = torch.as_tensor(scene.positions, dtype=torch.float32, device=device)
    # gsplat takes linear scales and logit opacities (it applies the sigmoid
    # itself); our scene keeps linear/0..1 values, so encode them here.
    scales = torch.as_tensor(scene.scales, dtype=torch.float32, device=device)
    logits = np.log(np.clip(scene.opacities, 1e-6, 1.0 - 1e-6)
                    / np.clip(1.0 - scene.opacities, 1e-6, 1.0))
    quats = torch.as_tensor(scene.rotations, dtype=torch.float32, device=device)
    opacities = torch.as_tensor(logits, dtype=torch.float32, device=device)
    colors = torch.as_tensor(scene.colors, dtype=torch.float32, device=device)
    viewmat = torch.eye(4, dtype=torch.float32, device=device)
    # ``camera_view_matrix`` returns the camera axes as *rows* of ``rotation``
    # (x right, y up, z backwards, as used by the previews).  gsplat expects the
    # OpenCV convention (x right, y down, z forward), so the rotation is
    # transposed and the y/z rows flipped.
    flip = np.diag([1.0, -1.0, -1.0])
    viewmat[:3, :3] = torch.as_tensor(flip @ rotation.T, dtype=torch.float32)
    viewmat[:3, 3] = torch.as_tensor(flip @ translation, dtype=torch.float32)
    intrinsics = torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], device=device)
    image, alpha, _meta = rasterization(
        means, quats, scales, opacities, colors,
        viewmat[None], intrinsics[None], int(width), int(height),
        sh_degree=None, render_mode="RGB",
    )
    rgb = np.clip(image[0].detach().cpu().numpy(), 0.0, 1.0)
    # gsplat's ``meta["depths"]`` is per-Gaussian (expected depth along the
    # ray), not a per-pixel buffer, so the GPU path publishes no depth image.
    # Callers that need depth (view-point scoring) use the NumPy backend.
    return {
        "rgb": (rgb * 255.0).astype(np.uint8),
        "alpha": alpha[0, ..., 0].detach().cpu().numpy().astype(float),
        "depth_mm": np.zeros((height, width)),
        "backend": "gsplat",
    }


# ---------------------------------------------------------------------------
# NumPy EWA rasteriser (always available)
# ---------------------------------------------------------------------------
def _splat_numpy(
    scene: GaussianSplatScene,
    camera: Mapping[str, Any],
    width: int,
    height: int,
    *,
    near_mm: float = 1.0,
    cutoff_sigma: float = 3.0,
    max_gaussians: int = 200_000,
) -> Dict[str, Any]:
    """Deterministic EWA splatting: project, sort, alpha-composite."""
    image = np.zeros((height, width, 3), dtype=float)
    alpha_image = np.zeros((height, width), dtype=float)
    depth_image = np.zeros((height, width), dtype=float)
    if len(scene) == 0:
        return {"rgb": (image * 255).astype(np.uint8), "alpha": alpha_image,
                "depth_mm": depth_image, "backend": "numpy"}
    rotation, translation = camera_view_matrix(camera)
    fx, fy, cx, cy = _intrinsics(camera, width, height)
    points = scene.positions @ rotation + translation
    depth = -points[:, 2]
    keep = depth > near_mm
    if not np.any(keep):
        return {"rgb": (image * 255).astype(np.uint8), "alpha": alpha_image,
                "depth_mm": depth_image, "backend": "numpy"}
    points, depth = points[keep], depth[keep]
    covariance = scene.covariances()[keep]
    if len(points) > max_gaussians:
        points = points[:max_gaussians]
        depth = depth[:max_gaussians]
        covariance = covariance[:max_gaussians]
        colors = scene.colors[keep][:max_gaussians]
        opacities = scene.opacities[keep][:max_gaussians]
    else:
        colors = scene.colors[keep]
        opacities = scene.opacities[keep]
    # Perspective projection Jacobian.
    z = depth
    jacobian = np.zeros((len(points), 2, 3))
    jacobian[:, 0, 0] = fx / z
    jacobian[:, 0, 2] = -fx * points[:, 0] / (z * z)
    jacobian[:, 1, 1] = fy / z
    jacobian[:, 1, 2] = -fy * points[:, 1] / (z * z)
    cov2d = jacobian @ covariance @ np.transpose(jacobian, (0, 2, 1))
    cov2d[:, 0, 0] += 0.3
    cov2d[:, 1, 1] += 0.3
    det = cov2d[:, 0, 0] * cov2d[:, 1, 1] - cov2d[:, 0, 1] * cov2d[:, 1, 0]
    valid = det > 1e-9
    if not np.any(valid):
        return {"rgb": (image * 255).astype(np.uint8), "alpha": alpha_image,
                "depth_mm": depth_image, "backend": "numpy"}
    u = cx + fx * points[:, 0] / z
    v = cy - fy * points[:, 1] / z
    order = np.argsort(-depth)  # far to near; front-to-back compositing below
    order = order[::-1]
    for index in order:
        if not valid[index]:
            continue
        sigma = cov2d[index]
        det2 = float(np.linalg.det(sigma))
        if det2 <= 1e-9:
            continue
        inv = np.linalg.inv(sigma)
        radius_x = int(math.ceil(cutoff_sigma * math.sqrt(max(sigma[0, 0], 1e-9))))
        radius_y = int(math.ceil(cutoff_sigma * math.sqrt(max(sigma[1, 1], 1e-9))))
        if radius_x <= 0 or radius_y <= 0:
            continue
        x0 = max(0, int(math.floor(u[index])) - radius_x)
        x1 = min(width - 1, int(math.ceil(u[index])) + radius_x)
        y0 = max(0, int(math.floor(v[index])) - radius_y)
        y1 = min(height - 1, int(math.ceil(v[index])) + radius_y)
        if x1 < x0 or y1 < y0:
            continue
        xs = np.arange(x0, x1 + 1, dtype=float) - u[index]
        ys = np.arange(y0, y1 + 1, dtype=float) - v[index]
        dx, dy = np.meshgrid(xs, ys)
        power = -0.5 * (inv[0, 0] * dx * dx + inv[0, 1] * dx * dy
                        + inv[1, 0] * dy * dx + inv[1, 1] * dy * dy)
        weight = np.exp(power)
        weight *= float(opacities[index])
        if not np.any(weight > 1e-4):
            continue
        tile_alpha = alpha_image[y0:y1 + 1, x0:x1 + 1]
        tile_rgb = image[y0:y1 + 1, x0:x1 + 1]
        tile_depth = depth_image[y0:y1 + 1, x0:x1 + 1]
        # Back-to-front "over": src over dst with per-pixel accumulated alpha.
        contrib = weight * (1.0 - tile_alpha)
        tile_rgb += contrib[..., None] * colors[index]
        tile_depth += contrib * float(depth[index])
        tile_alpha += contrib
        tile_alpha[:] = np.minimum(tile_alpha, 1.0)
    covered = alpha_image > 1e-4
    depth_image[covered] /= np.maximum(alpha_image[covered], 1e-6)
    return {
        "rgb": (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8),
        "alpha": np.clip(alpha_image, 0.0, 1.0),
        "depth_mm": depth_image,
        "backend": "numpy",
    }


def render(
    scene: GaussianSplatScene,
    camera: Mapping[str, Any],
    width: int = 640,
    height: int = 400,
    *,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Renders one novel view of ``scene``.

    Returns ``{"rgb": uint8 HxWx3, "alpha": HxW in [0,1], "depth_mm": HxW,
    "backend": str}``.  ``depth_mm`` is the alpha-weighted mean depth, 0 where
    nothing was splatted -- the same "0 means background" contract the rest of
    the preview pipeline uses.
    """
    choice = str(backend or "auto").lower()
    if choice == "auto":
        choice = active_backend()
    if choice == "numpy":
        return _splat_numpy(scene, camera, int(width), int(height))
    if choice == "gsplat":
        return _render_gsplat(scene, camera, int(width), int(height))
    raise ValueError(f"unknown 3DGS backend {backend!r} (numpy|gsplat|auto)")
