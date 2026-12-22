"""Regression tests for the codebase-wide bug sweep (2026-12-15).

One test per defect found while auditing the project: an undefined global in
the studio font setup, the π branch of ``rotation_error``, unmeasured score
dimensions painted as zero in the history strip, the acceleration index drift
in the continuity metrics, zoom/pan on a preview buffer of a different size,
the inverted optical axis in ``look_at_poses``, the bogus ``link_source``
condition, and two small scoring hygiene items.
"""

from __future__ import annotations

import builtins
import pathlib
import symtable
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from sim import (  # noqa: E402
    pose_probe,
    pose_score,
    preview_transform,
    robot_kinematics,
    score_heatmap,
    studio_ui,
    viewpoint_sampling,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Font registration: no bare ``add_font`` (NameError swallowed by except)
# ---------------------------------------------------------------------------
def test_sim_modules_reference_no_undefined_globals():
    """A misspelt global inside ``try/except Exception`` never shows up in
    regular tests, so check every sim module's symbol table directly."""
    offenders = []
    for path in sorted((ROOT / "sim").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        table = symtable.symtable(source, str(path), "exec")
        module_names = {
            symbol.get_name()
            for symbol in table.get_symbols()
            if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()
        }

        def walk(scope):
            for symbol in scope.get_symbols():
                name = symbol.get_name()
                if (
                    symbol.is_referenced()
                    and symbol.is_global()
                    and not symbol.is_assigned()
                    and not symbol.is_imported()
                    and name not in module_names
                    and not hasattr(builtins, name)
                    and not (name.startswith("__") and name.endswith("__"))
                ):
                    offenders.append(f"{path.name}:{scope.get_name()}:{name}")
            for child in scope.get_children():
                walk(child)

        walk(table)
    assert offenders == [], f"未定义全局名（异常会被静默吞掉）: {offenders}"


# ---------------------------------------------------------------------------
# 2. rotation_error at exactly π
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "axis",
    ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.3, -0.7, 0.2]),
)
def test_rotation_error_at_pi_returns_a_unit_axis_times_pi(axis):
    unit = np.asarray(axis, dtype=float)
    unit = unit / np.linalg.norm(unit)
    target = robot_kinematics.rotation_axis_angle(unit, np.pi)[:3, :3]
    error = robot_kinematics.rotation_error(np.eye(3), target)
    assert np.linalg.norm(error) == pytest.approx(np.pi, abs=1e-9)
    recovered = robot_kinematics.rotation_axis_angle(
        error, np.linalg.norm(error)
    )[:3, :3]
    assert np.allclose(recovered, target, atol=1e-9)

    current = robot_kinematics.rotation_axis_angle([0.2, 0.5, -0.3], 0.9)[:3, :3]
    relative = robot_kinematics.rotation_error(current, current @ target)
    repaired = current @ robot_kinematics.rotation_axis_angle(
        relative, np.linalg.norm(relative)
    )[:3, :3]
    assert np.allclose(repaired, current @ target, atol=1e-9)


# ---------------------------------------------------------------------------
# 3. Unmeasured dimensions stay "no data" in the history ring / heat map
# ---------------------------------------------------------------------------
def test_history_keeps_unmeasured_dimensions_as_none_not_zero():
    history = pose_score.ScoreHistory(capacity=8)
    history.put(0, 100.0, {"collision": 100.0})
    assert history.subs[0] == {
        "collision": 100.0,
        "tracker": None,
        "coverage": None,
        "smoothness": None,
        "continuity": None,
    }
    history.put(1, 80.0, {"collision": 80.0, "tracker": None, "coverage": 60.0})
    assert history.subs[1]["tracker"] is None
    assert history.subs[1]["coverage"] == pytest.approx(60.0)

    image = score_heatmap.strip_image(history, count=2)
    idle = np.asarray(studio_ui.PALETTE["text_muted"], dtype=np.uint8)
    error = np.asarray(studio_ui.SCORE_TONES["error"], dtype=np.uint8)
    # Problem: collision=100 at slot 0 must not be flagged blocked even though
    # the other dimensions are None; the tracker sub-row must read "no data".
    total_pixel = image[4, 4]
    assert not np.array_equal(total_pixel, error)
    tracker_y = score_heatmap.TOTAL_H + (score_heatmap.SUB_H + 1) + 1
    assert np.array_equal(image[tracker_y, 4], idle)

    rows = score_heatmap.describe(history)
    assert rows[0]["worst"] == "collision", "None entries must not win the min()"
    assert rows[0]["subs"]["tracker"] is None
    assert rows[1]["worst"] == "coverage"


def test_observe_records_unmeasured_dimensions_as_none():
    engine = pose_probe.ScoreEngine()
    snapshot = engine.observe(pose_probe.PoseInputs())
    assert all(not sub.available for sub in snapshot.sub_scores())
    assert set(engine.history.subs[0].values()) == {None}
    image = score_heatmap.strip_image(engine.history, count=2)
    assert image.shape == (score_heatmap.strip_size(2)[1], score_heatmap.strip_size(2)[0], 3)


# ---------------------------------------------------------------------------
# 4. Acceleration uses segment midpoints (was off by 2x and index-drifted)
# ---------------------------------------------------------------------------
def test_series_metrics_acceleration_uses_segment_midpoints():
    poses = [
        [0.0],
        [0.0],
        [np.radians(10.0)],
        [np.radians(30.0)],
    ]
    times = [0.0, 1.0, 4.0, 5.0]
    _jumps, _maximum, _at, _joint, peak_speed, peak_accel = pose_probe._series_metrics(
        poses, times, hard_jump=1000.0
    )
    # Segment speeds: 0 °/s (dt=1), 10/3 °/s (dt=3), 20 °/s (dt=1).
    # Midpoints: 0.5, 2.5, 4.5 -> accelerations 1.667 and 8.333 °/s².
    assert peak_speed == pytest.approx(20.0)
    assert peak_accel == pytest.approx((20.0 - 10.0 / 3.0) / 2.0, abs=1e-6)


def test_series_metrics_without_times_has_no_speed_or_acceleration():
    poses = [[0.0], [np.radians(5.0)], [np.radians(15.0)]]
    _jumps, _maximum, _at, _joint, peak_speed, peak_accel = pose_probe._series_metrics(
        poses, None, hard_jump=1000.0
    )
    assert peak_speed == 0.0
    assert peak_accel == 0.0


# ---------------------------------------------------------------------------
# 5. zoom/pan when the source buffer differs from the canvas size
# ---------------------------------------------------------------------------
def _gradient(w: int, h: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    image = np.zeros((h, w, 3), dtype=np.uint8)
    image[:, :, 0] = (xx * 255 // max(1, w - 1)).astype(np.uint8)
    image[:, :, 1] = (yy * 255 // max(1, h - 1)).astype(np.uint8)
    image[:, :, 2] = 40
    return image


def test_zoom_pan_fits_source_to_canvas_before_cropping():
    source = _gradient(64, 40)
    fitted = np.asarray(
        Image.fromarray(source).resize((32, 20), Image.Resampling.LANCZOS)
    )
    for zoom, px, py in ((2.0, 0.0, 0.0), (2.0, 4.0, -2.0), (0.5, 0.0, 0.0), (0.5, 3.0, 2.0)):
        got = preview_transform.apply_zoom_pan(
            source, zoom, px, py, out_w=32, out_h=20
        )
        expected = preview_transform.apply_zoom_pan(fitted, zoom, px, py)
        assert got.shape == (20, 32, 3)
        assert np.array_equal(got, expected)


# ---------------------------------------------------------------------------
# 6. look_at_poses: optical axis (local -Z) points at the centre
# ---------------------------------------------------------------------------
def test_look_at_poses_optical_axis_points_at_centre():
    centre = np.array([320.0, -130.0, 100.0])
    poses = viewpoint_sampling.look_at_poses(centre, 450.0, [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    for pose in poses:
        rotation = pose[:3, :3]
        assert np.linalg.det(rotation) == pytest.approx(1.0)
        assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
        eye = pose[:3, 3]
        to_target = centre - eye
        to_target /= np.linalg.norm(to_target)
        assert np.allclose(-rotation[:, 2], to_target, atol=1e-9)
        # Same convention as sensor_views: a point at the centre has +depth.
        from sim import sensor_views

        _u, _v, depth = sensor_views.project_points(
            centre.reshape(1, 3),
            eye.tolist(),
            sensor_views._matrix_to_quaternion(rotation),
            60.0,
            640,
            400,
        )
        assert float(depth.min()) == pytest.approx(450.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 7. link_source does not depend on the sensor offset
# ---------------------------------------------------------------------------
class _Query:
    safety_margin_mm = 0.0
    mode = None


class _Hit:
    collided = False
    self_collision = False
    min_distance_mm = 50.0
    mesh_index = -1
    link_index = 0
    triangle_index = 0


class _Kernel:
    def build_link_capsules(self, frames, sensor_offset):
        return [object(), object()]

    def make_query(self, capsules):
        return _Query()

    def query(self, query):
        return _Hit()


def test_link_source_is_link_frames_regardless_of_sensor_offset():
    probe = pose_probe.CollisionProbe()
    probe._checker = _Kernel()
    probe._core = None
    probe.available = True
    identity = [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]
    for offset in (0.0, 35.0):
        report = probe.measure([identity, identity], safety_margin_mm=5.0, sensor_offset_mm=offset)
        assert report.available is True
        assert report.link_source == "link_frames"


# ---------------------------------------------------------------------------
# 8. Scoring hygiene: dominant bucket ignores zero counts; config validation
# ---------------------------------------------------------------------------
def test_coverage_dominant_bucket_ignores_zero_count_buckets():
    config = pose_score.load_config()
    report = pose_score.CoverageReport(
        available=True,
        total=100,
        covered=60,
        ratio=0.60,
        target=0.95,
        buckets={"fov": 0, "occluded": 40, "quality": 0},
    )
    sub = pose_score.score_coverage(report, config)
    assert any("遮挡" in suggestion for suggestion in sub.suggestions)
    empty = pose_score.CoverageReport(
        available=True, total=100, covered=60, ratio=0.60, target=0.95,
        buckets={"fov": 0, "occluded": 0},
    )
    fallback = pose_score.score_coverage(empty, config)
    assert fallback.suggestions, "all-zero buckets fall back to generic advice"


def test_score_config_problems_cover_new_ranges_and_defaults_have_no_dead_key():
    from dataclasses import replace

    base = pose_score.load_config()
    assert base.problems() == []
    assert "margin_scale" not in pose_score.DEFAULT_CONFIG["collision"]
    for bad in (
        replace(base, coverage_warn=0.0),
        replace(base, coverage_warn=1.2),
        replace(base, coverage_max_overlap=1.0),
        replace(base, coverage_overlap_penalty=-1.0),
        replace(base, limit_warn_fraction=0.0),
    ):
        assert bad.problems(), f"invalid config passed validation: {bad}"
