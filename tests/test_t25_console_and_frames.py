"""T25: Console 日志缓冲、损坏帧守卫、工件盒绕向。

三组断言各自对应一个现场问题：

* ``LogBuffer`` / ``StderrTee`` —— Console 窗口的数据源。它必须能无头单测，
  因为窗口本身在这台机器上抓不到（GPU 合成窗口抓图是纯白）。
* :meth:`_StudioWorkspace._frame_problem` / ``_safe_render`` —— "调关节后大面积
  黑屏"。半帧撕裂（上半全 0、下半正常）不触发旧的 ``mean < 1.5`` 判据，所以它
  曾被当成正常帧上传。
* ``_box_mesh`` 绕向 / ``vertex_normals`` 自纠正 —— "能测的不亮、测不到的反亮"。
"""

import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import scan_coverage, studio_gui, studio_log  # noqa: E402


# ---------------------------------------------------------------------------
# LogBuffer
# ---------------------------------------------------------------------------


def _buffer(capacity=6):
    return studio_log.LogBuffer(capacity=capacity)


def test_log_buffer_keeps_only_the_newest_entries_and_counts_them():
    log = _buffer(3)
    for index in range(5):
        log.info(f"m{index}")
    assert len(log) == 3
    assert [entry.message for entry in log.entries()] == ["m2", "m3", "m4"]
    assert log.counts()["INFO"] == 3
    assert [entry.seq for entry in log.entries()] == [3, 4, 5]


def test_log_buffer_revision_moves_on_every_change():
    log = _buffer()
    start = log.revision
    log.info("a")
    assert log.revision == start + 1
    log.clear()
    assert log.revision == start + 2
    assert len(log) == 0


def test_log_buffer_since_returns_only_newer_entries():
    log = _buffer()
    first = log.info("a")
    log.info("b")
    fresh = log.entries(since=first.seq)
    assert [entry.message for entry in fresh] == ["b"]


def test_log_buffer_filters_by_level():
    log = _buffer()
    log.debug("d")
    log.info("i")
    log.warn("w")
    log.error("e")
    assert [entry.message for entry in log.entries("WARN")] == ["w", "e"]
    assert [entry.message for entry in log.entries("ERROR")] == ["e"]
    assert len(log.entries("DEBUG")) == 4


def test_log_buffer_truncates_an_unbounded_message():
    log = _buffer()
    entry = log.error("x" * (studio_log._MAX_MESSAGE + 500))
    assert len(entry.message) <= studio_log._MAX_MESSAGE + 2
    assert entry.message.endswith("…")


def test_log_buffer_coerces_an_unknown_level_instead_of_dropping_the_line():
    log = _buffer()
    entry = log.append("CRITICAL", "something happened")
    assert entry.level == "INFO"
    assert entry.message == "something happened"


def test_log_entry_line_has_the_console_shape():
    log = _buffer()
    entry = log.warn("帧损坏", source="render")
    line = entry.line()
    assert "WARN" in line
    assert "render: 帧损坏" in line
    assert line[:2].isdigit() and ":" in line[:5]


# ---------------------------------------------------------------------------
# StderrTee
# ---------------------------------------------------------------------------


def test_stderr_tee_mirrors_complete_lines_only():
    buffer = _buffer()
    stream = io.StringIO()
    tee = studio_log.StderrTee(stream, buffer=buffer, source="stderr")
    tee.write("half a li")
    assert len(buffer) == 0, "an unterminated line is not a console row yet"
    tee.write("ne\nsecond\n")
    assert [entry.message for entry in buffer.entries()] == ["half a line", "second"]
    assert stream.getvalue() == "half a line\nsecond\n", "the real stream still gets it"


def test_stderr_tee_escalates_error_and_warning_lines():
    buffer = _buffer()
    tee = studio_log.StderrTee(io.StringIO(), buffer=buffer)
    tee.write("FEngine: some error here\n")
    tee.write("deprecated warning about X\n")
    tee.write("ordinary chatter\n")
    assert [entry.level for entry in buffer.entries()] == ["ERROR", "WARN", "INFO"]


def test_stderr_tee_delegates_the_stream_protocol():
    """Open3D logs through file descriptors, so ``fileno`` must pass through."""

    class _Descriptor:
        encoding = "utf-8"

        def write(self, text):
            return len(text)

        def flush(self):
            pass

        def fileno(self):
            return 42

        def isatty(self):
            return True

    tee = studio_log.StderrTee(_Descriptor())
    assert tee.writable() is True
    assert tee.fileno() == 42
    assert tee.isatty() is True
    assert tee.encoding == "utf-8"


def test_stderr_tee_flush_partial_pushes_the_trailing_line():
    buffer = _buffer()
    tee = studio_log.StderrTee(io.StringIO(), buffer=buffer)
    tee.write("no newline")
    tee.flush_partial()
    assert [entry.message for entry in buffer.entries()] == ["no newline"]


def test_install_stderr_tee_is_idempotent_and_restores(monkeypatch):
    original = sys.stderr
    first = studio_log.install_stderr_tee()
    try:
        assert first is not None
        assert sys.stderr is first
        assert studio_log.install_stderr_tee() is first, "a second tee would double lines"
    finally:
        studio_log.remove_stderr_tee()
    assert sys.stderr is not original or not isinstance(sys.stderr, studio_log.StderrTee)


# ---------------------------------------------------------------------------
# Damaged read-back guard
# ---------------------------------------------------------------------------


def _frame(value, size=(40, 60)):
    return np.full((size[0], size[1], 3), value, np.uint8)


def _torn(size=(40, 60), top_share=0.6):
    """The measured failure: the top band is never written, the rest is fine."""
    frame = _frame(40, size)
    frame[: int(size[0] * top_share)] = 0
    return frame


def _render_workspace(frames):
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.renderer = _FakeRenderer(frames)
    ws._last_good_scene = None
    ws._renderer_rebuilds = 0
    ws._scene_dirty = False
    ws._log_event = lambda *a, **k: None
    return ws


class _FakeRenderer:
    def __init__(self, frames):
        self._frames = list(frames)
        self.reads = 0
        self.camera_setups = []

    def setup_camera(self, *args, **kwargs):
        self.camera_setups.append((args, kwargs))

    def render_to_image(self):
        self.reads += 1
        if not self._frames:
            raise AssertionError("read past the scripted frame list")
        return self._frames.pop(0)


def test_unlit_fraction_scores_the_three_frame_shapes():
    assert studio_gui._StudioWorkspace._unlit_fraction(_frame(0)) == 1.0
    assert studio_gui._StudioWorkspace._unlit_fraction(_frame(40)) == 0.0
    torn = studio_gui._StudioWorkspace._unlit_fraction(_torn(top_share=0.5))
    assert 0.45 < torn < 0.55


def test_frame_problem_names_black_torn_and_complete():
    ws = _render_workspace([])
    assert ws._frame_problem(_frame(0)) == "black"
    assert ws._frame_problem(_torn()).startswith("torn")
    assert ws._frame_problem(_frame(40)) == ""


def test_a_torn_frame_is_never_handed_to_the_canvas():
    ws = _render_workspace([_torn(), _frame(40)])
    rgb = ws._safe_render()
    assert np.all(rgb == 40), "the damaged first read must not reach the canvas"
    assert ws._render_damaged == 1
    assert ws._render_retries == 1
    assert ws._damage_streak == 0


def test_a_run_of_damaged_reads_keeps_the_previous_frame_and_rearms_the_paint():
    good = _frame(55)
    ws = _render_workspace([_torn(), _torn()])
    ws._last_good_scene = good
    rgb = ws._safe_render()
    assert np.array_equal(rgb, good)
    assert ws._damage_streak == 1
    assert ws._scene_dirty is True, "the pump should try again on the next tick"


def test_the_retry_streak_is_bounded_so_an_idle_window_settles():
    ws = _render_workspace([])
    ws._last_good_scene = _frame(55)
    for _ in range(studio_gui._DAMAGE_RETRY_TICKS + 3):
        ws._scene_dirty = False
        ws.renderer._frames = [_torn(), _torn()]
        ws._safe_render()
    assert ws._damage_streak > studio_gui._DAMAGE_RETRY_TICKS
    assert ws._scene_dirty is False, "a permanently broken read must not spin the GPU"
    assert ws._render_stale >= 3


def test_the_first_paint_of_a_broken_session_is_the_background_not_a_torn_buffer():
    ws = _render_workspace([_torn(), _torn()])
    rgb = ws._safe_render()
    assert rgb.shape == (studio_gui._SCENE_H, studio_gui._SCENE_W, 3)
    assert np.all(rgb == np.asarray(studio_gui._SCENE_BG_RGB, dtype=np.uint8))
    assert ws._frame_placeholder is True


def test_the_placeholder_is_not_mistaken_for_a_blank_frame():
    """The guard must not flag its own placeholder as a failed read."""
    ws = _render_workspace([])
    assert ws._blank_frame(ws._placeholder_frame()) is False
    assert ws._frame_problem(ws._placeholder_frame()) == ""


def test_complete_paint_spends_extra_renders_on_a_snapshot():
    ws = _render_workspace([_torn(), _torn(), _frame(40)])
    ws._last_good_scene = None
    painted = []

    def render_scene():
        painted.append(1)
        return ws._safe_render()

    ws.render_scene = render_scene
    frame = studio_gui._complete_paint(ws)
    assert len(painted) == 2, "a snapshot keeps painting until a read-back is complete"
    assert np.all(frame == 40)


def test_complete_paint_stops_at_the_first_complete_frame():
    ws = _render_workspace([_frame(40), _torn()])
    ws._last_good_scene = None
    painted = []

    def render_scene():
        painted.append(1)
        return ws._safe_render()

    ws.render_scene = render_scene
    studio_gui._complete_paint(ws)
    assert len(painted) == 1


# ---------------------------------------------------------------------------
# Workpiece box winding and normals
# ---------------------------------------------------------------------------


def _signed_volume(vertices, triangles):
    points = np.asarray(vertices, dtype=float)
    faces = np.asarray(triangles, dtype=int)
    p0, p1, p2 = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    return float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum() / 6.0)


def test_standin_box_is_outward_wound_and_positive_volume():
    from inspect_studio import scenario

    mesh, dataset = scenario._box_mesh("b", (320.0, -130.0, 0.0), (200.0, 150.0, 100.0))
    assert len(mesh.vertices) == 24, "four vertices per face, not eight shared corners"
    assert len(mesh.triangles) == 12
    assert _signed_volume(mesh.vertices, mesh.triangles) == pytest.approx(
        400.0 * 300.0 * 200.0, rel=1e-9
    )
    assert np.array_equal(np.asarray(dataset["vertices"]), np.asarray(mesh.vertices))
    assert np.array_equal(np.asarray(dataset["triangles"]), np.asarray(mesh.triangles))


def test_standin_box_normals_agree_with_its_winding():
    """A 45-degree error here tilts kernel raycast normals, not just shading."""
    from inspect_studio import scenario

    mesh, _ = scenario._box_mesh("b", (0.0, 0.0, 0.0), (10.0, 20.0, 30.0))
    points = np.asarray(mesh.vertices, dtype=float)
    normals = np.asarray(mesh.normals, dtype=float)
    faces = np.asarray(mesh.triangles, dtype=int)
    for index, (a, b, c) in enumerate(faces):
        winding = np.cross(points[b] - points[a], points[c] - points[a])
        winding /= np.linalg.norm(winding)
        for vertex in (a, b, c):
            angle = np.degrees(
                np.arccos(np.clip(float(normals[vertex] @ winding), -1.0, 1.0))
            )
            assert angle == pytest.approx(0.0, abs=1e-6), f"face {index} normal is tilted"


def test_top_face_normal_is_exactly_up():
    from inspect_studio import scenario

    mesh, _ = scenario._box_mesh("b", (0.0, 0.0, 0.0), (10.0, 20.0, 30.0))
    top = [
        index
        for index, normal in enumerate(mesh.normals)
        if float(np.asarray(normal)[2]) > 0.5
    ]
    assert len(top) == 4
    for index in top:
        assert np.allclose(np.asarray(mesh.normals[index]), [0.0, 0.0, 1.0])


def test_vertex_normals_flips_an_inward_wound_mesh():
    """Imported CAD and a hand-written box have both shipped inward winding."""
    outward = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    flipped = triangles[:, ::-1]
    upright = scan_coverage.vertex_normals(outward, triangles)
    reversed_ = scan_coverage.vertex_normals(outward, flipped)
    assert np.allclose(reversed_, upright), "the guard must normalise the winding"
    assert np.all(np.asarray(upright)[:, 2] > -1.0)


def test_the_overlay_normals_point_out_of_the_standin_box():
    """The link between the two fixes: box winding in, culling normals out."""
    from inspect_studio import scenario

    mesh, _ = scenario._box_mesh("wp", (320.0, -130.0, 0.0), (200.0, 150.0, 100.0))
    points = np.asarray(mesh.vertices, dtype=float)
    normals = scan_coverage.vertex_normals(points, np.asarray(mesh.triangles, dtype=int))
    outward = points - np.array([320.0, -130.0, 0.0])
    dots = np.einsum("ij,ij->i", outward, normals)
    assert np.all(dots > 0.0), "a normal pointing into the box would cull the lit side"


def _preview_workspace(frames):
    ws = _render_workspace(frames)
    ws._hide_props = lambda prefix: []
    ws._restore_props = lambda hidden: None
    return ws


def test_a_torn_preview_read_is_retried_before_it_is_published():
    """Tracker/scanner previews must use the canvas' torn-frame guard too."""
    ws = _preview_workspace([_torn(), _frame(40)])
    out = ws._render_camera_frame(
        {"position_mm": [0.0, 0.0, 1000.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]},
        60.0,
    )
    assert out is not None
    rgb, _depth = out
    assert rgb.shape == (studio_gui._PREVIEW_H, studio_gui._PREVIEW_W, 3)
    assert ws._preview_damaged == 1
    assert ws._preview_retries == 1


def test_a_persistently_torn_preview_keeps_the_previous_frame():
    ws = _preview_workspace([_torn(), _torn()])
    assert ws._render_camera_frame(
        {"position_mm": [0.0, 0.0, 1000.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]},
        60.0,
    ) is None
    assert ws._preview_damaged == 2
    assert ws._renderer_rebuilds == 0
