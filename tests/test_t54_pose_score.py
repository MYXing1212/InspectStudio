# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T54 -- the pose-score model: thresholds, renormalisation, blocking, history.

Everything here is headless: the scorer is a pure function of four *reports*,
so a "score" can be argued about without a GPU, a window or a planner.  The
numbers pinned below are the contract the HUD shows:

* a penetrating capsule is 0 and **blocks**, and a blocked total is *capped*,
  not zeroed (40 still tells the operator the other three dimensions are fine);
* an unavailable dimension does not contribute weight, it redistributes it --
  "not measured" must never read as "scored 0";
* the Tracker score is matched/expected, so a ball seen by one eye counts for
  nothing (it cannot be triangulated);
* coverage is only "effective" when field of view, depth of field, incidence,
  occlusion and imaging quality all pass, and the *dominant* rejection bucket
  chooses the advice.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

from sim import pose_probe, pose_score, scan_coverage, score_heatmap, studio_ui

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def test_default_config_is_self_consistent_and_parses_from_the_shipped_file():
    config = pose_score.load_config()
    assert config.problems() == []
    assert math.isclose(sum(config.weights.values()), 1.0, abs_tol=1e-9)
    assert set(config.weights) == set(pose_score.DIMENSIONS)
    # The shipped file must agree with the code defaults: two sources of truth
    # for one threshold is how a HUD starts disagreeing with its own docs.
    shipped = Path("configs/score.json")
    assert shipped.is_file(), "configs/score.json documents every threshold"
    raw = json.loads(shipped.read_text(encoding="utf-8-sig"))
    merged = pose_score.load_config(str(shipped))
    for key, value in raw.get("weights", {}).items():
        assert math.isclose(merged.weights[key], float(value), abs_tol=1e-9)
    assert math.isclose(
        merged.max_jump_deg, float(raw["continuity"]["max_jump_deg"])
    )


def test_config_file_overrides_code_defaults_and_validates(tmp_path):
    override = tmp_path / "score.json"
    override.write_text(
        json.dumps(
            {
                "weights": {
                    "collision": 0.5,
                    "tracker": 0.2,
                    "coverage": 0.15,
                    "smoothness": 0.05,
                    "continuity": 0.1,
                },
                "collision": {"ok_distance_mm": 40.0},
            }
        ),
        encoding="utf-8",
    )
    config = pose_score.load_config(str(override))
    assert config.weights["collision"] == pytest.approx(0.5)
    assert config.collision_ok_mm == pytest.approx(40.0)
    assert config.problems() == []
    # A broken file is reported, not silently accepted.
    broken = tmp_path / "broken.json"
    broken.write_text(
        json.dumps(
            {
                "weights": {
                    "collision": 0.9,
                    "tracker": 0.9,
                    "coverage": 0.1,
                    "continuity": 0.1,
                }
            }
        ),
        encoding="utf-8",
    )
    assert any("权重" in problem for problem in pose_score.load_config(str(broken)).problems())


def test_missing_config_file_falls_back_to_defaults(tmp_path):
    config = pose_score.load_config(str(tmp_path / "nope.json"))
    assert config.problems() == []


# ---------------------------------------------------------------------------
# Collision
# ---------------------------------------------------------------------------
def _collision(distance: float, pairs: Optional[List[Any]] = None) -> Any:
    return pose_score.CollisionReport(
        available=True,
        collided=bool(distance <= 0.0),
        min_distance_mm=float(distance),
        safety_margin_mm=5.0,
        pairs=list(pairs or []),
    )


def test_penetration_scores_zero_and_blocks():
    config = pose_score.load_config()
    report = _collision(
        -25.0,
        [pose_score.CollisionPair(link_index=2, target="工件", distance_mm=-25.0)],
    )
    sub = pose_score.score_collision(report, config)
    assert sub.score == pytest.approx(0.0)
    assert sub.blocked is True
    assert sub.tone == "error"
    labels = [row.label for row in sub.metrics]
    assert "碰撞" in labels and "最小距离" in labels
    assert any("关节 3" in label and "工件" in label for label in labels)
    assert sub.suggestions, "a blocked dimension must say what to do"


def test_clearance_is_piecewise_and_monotonic():
    config = pose_score.load_config()
    far = pose_score.score_collision(_collision(60.0), config)
    ok = pose_score.score_collision(_collision(config.collision_ok_mm), config)
    mid = pose_score.score_collision(_collision(18.0), config)
    tight = pose_score.score_collision(_collision(5.0), config)
    assert far.score == pytest.approx(100.0)
    assert ok.score == pytest.approx(100.0)
    assert 60.0 < mid.score < 100.0
    assert 20.0 < tight.score < 60.0
    assert far.score >= mid.score > tight.score
    assert ok.blocked is False and tight.blocked is False


def test_missing_collision_geometry_is_unavailable_not_zero():
    config = pose_score.load_config()
    sub = pose_score.score_collision(
        pose_score.CollisionReport(available=False, detail="工件网格缺失"), config
    )
    assert sub.available is False
    assert sub.score == 0.0
    assert sub.tone == "idle"
    assert "工件网格缺失" in sub.detail


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------
def test_tracker_counts_matched_over_expected_not_visible():
    config = pose_score.load_config()
    good = pose_score.score_tracker(
        pose_score.TrackerReport(expected=20, visible=20, detected=20, matched=20), config
    )
    assert good.score == pytest.approx(100.0)
    single_eye = pose_score.score_tracker(
        pose_score.TrackerReport(
            expected=20, visible=20, detected=20, matched=0, left_only=20
        ),
        config,
    )
    assert single_eye.score == pytest.approx(0.0)
    assert single_eye.blocked is True
    assert single_eye.tone == "error"
    partial = pose_score.score_tracker(
        pose_score.TrackerReport(expected=20, visible=18, detected=18, matched=18), config
    )
    assert partial.score == pytest.approx(90.0)
    assert partial.tone == "ok"
    row = next(row for row in partial.metrics if row.label == "正确匹配")
    assert row.value == "18 / 20", "the HUD must show matched over expected"


def test_tracker_below_minimum_blocks_and_low_ratio_is_capped():
    config = pose_score.load_config()
    below = pose_score.score_tracker(
        pose_score.TrackerReport(expected=20, visible=3, detected=3, matched=3), config
    )
    assert below.blocked is True
    assert below.score <= 25.0
    capped = pose_score.score_tracker(
        pose_score.TrackerReport(expected=20, visible=11, detected=11, matched=11), config
    )
    assert capped.blocked is False
    assert capped.score == pytest.approx(55.0)
    assert capped.tone == "error"
    assert capped.suggestions


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------
def _coverage(ratio: float, buckets: Optional[Dict[str, int]] = None, overlap=0.0) -> Any:
    total = 100
    return pose_score.CoverageReport(
        available=True,
        total=total,
        covered=int(round(ratio * total)),
        ratio=float(ratio),
        target=0.95,
        overlap_ratio=float(overlap),
        buckets=dict(buckets or {}),
    )


def test_coverage_scores_against_the_target_and_names_the_cause():
    config = pose_score.load_config()
    occluded = pose_score.score_coverage(
        _coverage(0.90, {"occluded": 6, "incidence": 4}), config
    )
    assert occluded.score == pytest.approx(100.0 * 0.90 / 0.95, abs=0.2)
    assert occluded.tone == "warn", "0.90 is under target but above the floor"
    rows = {row.label: row.value for row in occluded.metrics}
    assert rows["待测采样"] == "100"
    assert rows["无效：被遮挡"] == "6"
    assert any("覆盖率" in text for text in occluded.reasons)
    # The advice names the *dominant* rejection bucket, not a generic line.
    assert any("外部轴" in text for text in occluded.suggestions)
    # A different dominant bucket must produce different advice: "green is not
    # a reason", and one canned sentence for every failure is the same defect.
    oblique = pose_score.score_coverage(_coverage(0.74, {"incidence": 26}), config)
    assert oblique.suggestions != occluded.suggestions
    assert any("法向" in text for text in oblique.suggestions)
    # Below the floor the tone is an error even though the number is ~78.
    poor = pose_score.score_coverage(_coverage(0.74, {"occluded": 20}), config)
    assert poor.tone == "error"


def test_coverage_overlap_beyond_the_limit_costs_points():
    config = pose_score.load_config()
    clean = pose_score.score_coverage(_coverage(1.0), config)
    repeated = pose_score.score_coverage(_coverage(1.0, overlap=0.8), config)
    assert clean.score == pytest.approx(100.0)
    assert repeated.score == pytest.approx(100.0 - config.coverage_overlap_penalty)
    assert any("重叠" in text for text in repeated.reasons)


def test_unevaluated_coverage_is_unavailable():
    config = pose_score.load_config()
    sub = pose_score.score_coverage(None, config)
    assert sub.available is False
    assert sub.tone == "idle"


# ---------------------------------------------------------------------------
# Continuity
# ---------------------------------------------------------------------------
def test_jump_and_singularity_shape_the_continuity_score():
    config = pose_score.load_config()
    smooth = pose_score.ContinuityReport(
        available=True,
        samples=4,
        max_jump_deg=1.2,
        max_jump_index=1,
        max_jump_joint=3,
        max_speed_deg_s=12.0,
        max_accel_deg_s2=20.0,
        min_singular_ratio=0.04,
        limit_fraction=0.4,
    )
    jumpy = pose_score.ContinuityReport(
        available=True,
        samples=4,
        max_jump_deg=40.0,
        max_jump_index=2,
        max_jump_joint=0,
        max_speed_deg_s=400.0,
        max_accel_deg_s2=3000.0,
        min_singular_ratio=0.0002,
        limit_fraction=0.97,
    )
    high = pose_score.score_continuity(smooth, config)
    low = pose_score.score_continuity(jumpy, config)
    assert high.score > 90.0 and high.tone == "ok"
    assert low.score < 20.0 and low.tone == "error"
    assert low.blocked is False, "a jump is a warning, not a crash"
    labels = {row.label: row.value for row in low.metrics}
    assert labels["最大跳变"] == "40.0°"
    assert "关节 1" in labels["跳变位置"]
    assert any("跳变" in text for text in low.reasons)


def test_jumps_are_listed_worst_first():
    poses = [[0.0] * 6, [0.01] * 6, [0.7] * 6, [0.71] * 6]
    times = [0.0, 0.1, 0.2, 0.3]
    engine = pose_probe.ScoreEngine()
    for when, pose in zip(times, poses):
        engine.continuity.push(when, pose)
    report = engine.measure_continuity(poses[-1])
    jumps = [event.jump_deg for event in report.jumps]
    assert jumps == sorted(jumps, reverse=True)
    assert report.max_jump_deg == pytest.approx(math.degrees(0.69), abs=1e-6)
    assert report.max_jump_joint == 0
    assert report.max_speed_deg_s > 300.0


def test_continuity_without_motion_is_honestly_unavailable():
    engine = pose_probe.ScoreEngine()
    report = engine.measure_continuity([0.0] * 6)
    assert report.available is False
    assert "尚未观察" in report.detail


def test_singular_ratio_needs_forward_kinematics_and_is_scale_free():
    assert pose_probe.singular_ratio(None, [0.0] * 6) is None
    # A 2-DOF stand-in: one long lever along X, one rotation about Z.  The
    # ratio must be a property of the geometry, not of the unit system.
    def fk(q):
        matrix = np.eye(4)
        angle = float(q[0]) if len(q) else 0.0
        matrix[:3, :3] = np.array(
            [
                [math.cos(angle), -math.sin(angle), 0.0],
                [math.sin(angle), math.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        matrix[:3, 3] = np.array([500.0, 0.0, 0.0])
        return matrix

    ratio = pose_probe.singular_ratio(fk, [0.3, 0.0])
    # One column moves the tool in the plane, the other spins it about the same
    # axis: the Jacobian is rank 1 in the linear block and the ratio is tiny.
    assert ratio is not None and ratio < 0.05


# ---------------------------------------------------------------------------
# Combination, blocking cap, renormalisation, alert order
# ---------------------------------------------------------------------------
def _subs(
    collision_score: float = 100.0,
    tracker_score: float = 100.0,
    coverage_score: float = 100.0,
    continuity_score: float = 100.0,
    smoothness_score: float = 100.0,
    *,
    blocked: str = "",
    unavailable: str = "",
) -> List[pose_score.SubScore]:
    config = pose_score.load_config()
    rows = {
        "collision": pose_score.SubScore(
            key="collision", label="碰撞", score=collision_score, weight=0.30,
            tone=pose_score._tone_for(collision_score),
        ),
        "tracker": pose_score.SubScore(
            key="tracker", label="Tracker 标志点", score=tracker_score, weight=0.18,
            tone=pose_score._tone_for(tracker_score),
        ),
        "coverage": pose_score.SubScore(
            key="coverage", label="有效覆盖", score=coverage_score, weight=0.27,
            tone=pose_score._tone_for(coverage_score),
        ),
        "smoothness": pose_score.SubScore(
            key="smoothness", label="姿态平顺", score=smoothness_score, weight=0.13,
            tone=pose_score._tone_for(smoothness_score),
        ),
        "continuity": pose_score.SubScore(
            key="continuity", label="姿态连贯", score=continuity_score, weight=0.12,
            tone=pose_score._tone_for(continuity_score),
        ),
    }
    for key, sub in rows.items():
        if key == blocked:
            sub.blocked = True
            sub.score = min(sub.score, 25.0)
            sub.tone = "error"
            sub.reasons.append("测试阻断")
            sub.suggestions.append("退让")
        if key == unavailable:
            sub.available = False
            sub.score = 0.0
            sub.tone = "idle"
            sub.detail = "未测量"
    return [rows[key] for key in pose_score.DIMENSIONS]


def test_blocking_caps_the_total_instead_of_zeroing_it():
    config = pose_score.load_config()
    snapshot = pose_score.combine(_subs(blocked="collision", collision_score=0.0), config)
    assert snapshot.blocked is True
    assert snapshot.total == pytest.approx(config.blocked_total_cap)
    assert (snapshot.letter, snapshot.word) == ("D", "不合格")
    assert snapshot.tone == "error"
    codes = [alert.code for alert in snapshot.alerts]
    assert codes[0] == "collision_blocked", "the worst alert is the first row"
    assert "total_blocked" in codes


def test_unavailable_dimension_redistributes_its_weight():
    config = pose_score.load_config()
    full = pose_score.combine(_subs(90.0, 90.0, 90.0, 90.0, 90.0), config)
    assert full.total == pytest.approx(90.0)
    partial = pose_score.combine(
        _subs(100.0, 50.0, 100.0, 100.0, unavailable="coverage"), config
    )
    weights = {"collision": 0.30, "tracker": 0.18, "smoothness": 0.13, "continuity": 0.12}
    expected = (
        100.0 * weights["collision"]
        + 50.0 * weights["tracker"]
        + 100.0 * weights["smoothness"]
        + 100.0 * weights["continuity"]
    ) / sum(weights.values())
    assert partial.total == pytest.approx(expected, abs=0.05)
    assert any(alert.code == "coverage_unavailable" for alert in partial.alerts)
    assert any(alert.severity == "info" for alert in partial.alerts)


def test_nothing_measured_is_not_a_good_score():
    config = pose_score.load_config()
    subs = _subs(unavailable="collision")
    for sub in subs:
        sub.available = False
        sub.score = 0.0
        sub.tone = "idle"
    snapshot = pose_score.combine(subs, config)
    assert snapshot.total == pytest.approx(0.0)
    assert snapshot.tone == "idle"
    assert (snapshot.letter, snapshot.word) == ("D", "不合格")


def test_grades_follow_the_documented_cut_offs():
    assert pose_score.grade_for(92.0) == ("A", "优")
    assert pose_score.grade_for(85.0) == ("B", "良")
    assert pose_score.grade_for(70.0) == ("C", "警告")
    assert pose_score.grade_for(12.0)[0] == "D"


def test_alerts_sort_by_severity_then_code_and_carry_a_target():
    alerts = [
        pose_score.Alert(severity="info", code="c", title="i"),
        pose_score.Alert(severity="error", code="b", title="e"),
        pose_score.Alert(severity="warn", code="a", title="w"),
    ]
    ordered = sorted(alerts, key=lambda alert: alert.sort_key())
    assert [alert.severity for alert in ordered] == ["error", "warn", "info"]
    assert pose_score.Alert(severity="error", code="x", title="").glyph == "×"
    assert pose_score.Alert(severity="warn", code="x", title="").glyph == "▲"


# ---------------------------------------------------------------------------
# Probe -> report integration (real geometry, no GUI)
# ---------------------------------------------------------------------------
def test_coverage_report_maps_kernel_reasons_onto_the_five_buckets():
    result = scan_coverage.ScanResult(
        coverage=np.zeros(100, dtype=float),
        available=True,
        total=100,
        covered=74,
        ratio=0.74,
        reasons={
            "occluded": 10,
            "out_of_fov": 4,
            "out_of_dof": 3,
            "incidence": 5,
            "low_contrast": 4,
        },
    )
    report = pose_probe.coverage_report(result, target=0.95, overlap_ratio=0.1)
    assert report.available is True
    assert report.covered == 74 and report.rejected == 26
    assert report.buckets == {
        "occluded": 10,
        "fov": 4,
        "dof": 3,
        "incidence": 5,
        "quality": 4,
    }
    config = pose_score.load_config()
    sub = pose_score.score_coverage(report, config)
    assert sub.score == pytest.approx(100.0 * 0.74 / 0.95, abs=0.2)
    assert any("外部轴" in text for text in sub.suggestions)


def test_engine_observe_produces_a_snapshot_when_probes_are_switched_off():
    engine = pose_probe.ScoreEngine()
    result = scan_coverage.ScanResult(
        coverage=np.full(10, 0.9, dtype=float), total=10, covered=9, ratio=0.9
    )
    snapshot = engine.observe(
        pose_probe.PoseInputs(
            joint_angles=[0.0, 0.1, 0.2, 0.3, 0.0, 0.0],
            coverage=result,
            coverage_target=0.95,
            station_index=0,
            timestamp=1.0,
            collision=False,
            tracker=False,
        )
    )
    assert snapshot.total > 0.0
    assert snapshot.sub("collision").available is False
    assert snapshot.sub("coverage").available is True
    assert engine.history.get(0) == pytest.approx(snapshot.total)
    assert engine.last is snapshot


def test_tracker_probe_reports_missing_ids_by_name():
    markers = {
        "ids": [f"m{index}" for index in range(4)],
        "positions": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [10.0, 10.0, 0.0]],
        "diameter_mm": 8.0,
    }
    cameras = [
        {"id": "L", "position_mm": [0.0, -400.0, 600.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0], "fov_deg": 60.0},
        {"id": "R", "position_mm": [200.0, -400.0, 600.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0], "fov_deg": 60.0},
    ]
    engine = pose_probe.ScoreEngine()
    report = engine.measure_tracker(markers, cameras)
    assert report.expected == 4
    assert 0 <= report.matched <= 4
    assert len(report.missing) == report.expected - report.matched
    assert set(report.missing) <= set(markers["ids"])


# ---------------------------------------------------------------------------
# History ring + heat map
# ---------------------------------------------------------------------------
def test_history_replaces_by_key_and_is_bounded():
    history = pose_score.ScoreHistory(capacity=3)
    history.put(0, 80.0, {"collision": 80.0})
    history.put(1, 40.0, {"collision": 40.0})
    history.put(1, 60.0, {"collision": 60.0})
    assert history.keys == [0, 1], "a re-score must not draw the station twice"
    assert history.get(1) == pytest.approx(60.0)
    for index in range(2, 8):
        history.put(index, 90.0, {"collision": 90.0})
    assert history.size == 3
    assert history.keys == [5, 6, 7], "the oldest entries fall out of the ring"
    history.put(5, 30.0, {"collision": 30.0})
    assert history.worst_key == 5
    history.clear()
    assert history.size == 0


def test_strip_image_geometry_and_empty_slots():
    history = pose_score.ScoreHistory(capacity=8)
    history.put(0, 95.0, {"collision": 95.0, "tracker": 95.0, "coverage": 95.0, "continuity": 95.0})
    history.put(1, 20.0, {"collision": 0.0, "tracker": 20.0, "coverage": 30.0, "continuity": 40.0})
    image = score_heatmap.strip_image(history, count=6, current_key=1)
    width, height = score_heatmap.strip_size(6)
    assert image.shape == (height, width, 3)
    assert image.dtype == np.uint8
    # Slot 1 is a blocking score: its total band must not be the "ok" green.
    ok_green = np.asarray(studio_ui.SCORE_TONES["ok"], dtype=np.uint8)
    assert not np.array_equal(image[4, score_heatmap.CELL_W + 4], ok_green)
    # Slot 5 is beyond the history: an empty well, not a red cell.
    empty = image[4, 5 * score_heatmap.CELL_W + 4]
    assert not np.array_equal(empty, np.asarray(studio_ui.SCORE_TONES["error"], dtype=np.uint8))
    assert score_heatmap.cell_at(0, 6) == 0
    assert score_heatmap.cell_at(score_heatmap.CELL_W - 1, 6) == 0
    assert score_heatmap.cell_at(score_heatmap.CELL_W, 6) == 1
    assert score_heatmap.cell_at(6 * score_heatmap.CELL_W, 6) is None
    assert score_heatmap.cell_at(-1, 6) is None


def test_strip_legend_matches_the_hud_palette():
    swatches = score_heatmap.legend_swatches()
    for tone, colour in studio_ui.SCORE_TONES.items():
        assert swatches[tone] == colour, "one tone must mean one colour everywhere"
    assert set(studio_ui.SCORE_GLYPHS) == set(studio_ui.SCORE_TONES)


# ---------------------------------------------------------------------------
# Reason-coloured coverage overlay
# ---------------------------------------------------------------------------
def test_reason_codes_cover_every_kernel_reason():
    allowed = {
        scan_coverage.FOV_CODE,
        scan_coverage.DOF_CODE,
        scan_coverage.INCIDENCE_CODE,
        scan_coverage.OCCLUDED_CODE,
        scan_coverage.QUALITY_CODE,
        scan_coverage.OTHER_CODE,
    }
    for reason in (
        "out_of_fov",
        "behind_sensor",
        "projector_outside_fov",
        "out_of_dof",
        "incidence",
        "projector_incidence",
        "occluded",
        "low_modulation",
        "low_contrast",
        "specular_glare",
        "saturated",
    ):
        assert reason in scan_coverage.REASON_CODES
        assert scan_coverage.REASON_CODES[reason] in allowed
    assert set(scan_coverage.REASON_COLORS) >= allowed | {
        scan_coverage.COVERED_CODE,
        scan_coverage.UNSAMPLED_CODE,
    }


def test_vertex_colours_by_reason_paints_rejections_and_refuses_mismatch():
    coverage = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    codes = np.array(
        [
            scan_coverage.DOF_CODE,          # covered wins over the code
            scan_coverage.OCCLUDED_CODE,
            scan_coverage.INCIDENCE_CODE,
            scan_coverage.UNSAMPLED_CODE,
        ],
        dtype=int,
    )
    colours = scan_coverage.vertex_colors_by_reason(coverage, codes)
    assert colours is not None and colours.shape == (4, 3)
    assert np.allclose(colours[0], scan_coverage.REASON_COLORS[scan_coverage.COVERED_CODE])
    assert np.allclose(colours[1], scan_coverage.REASON_COLORS[scan_coverage.OCCLUDED_CODE])
    assert np.allclose(colours[2], scan_coverage.REASON_COLORS[scan_coverage.INCIDENCE_CODE])
    # A mismatched array must return None so the caller keeps the old colours
    # instead of handing Open3D a short buffer.
    assert scan_coverage.vertex_colors_by_reason(coverage[:2], codes) is None
    assert scan_coverage.vertex_colors_by_reason(coverage, None) is None


def test_row_captions_share_one_width_so_the_bars_line_up():
    captions = [studio_ui.score_row_caption(key) for key in pose_score.DIMENSIONS]
    assert len({len(text) for text in captions}) == 1, (
        "a ragged label column makes the four bars read as four scales"
    )
    for key, text in zip(pose_score.DIMENSIONS, captions):
        label = studio_ui.SCORE_ROW_LABELS[key]
        assert text.startswith(label)
        # Only the ideographic pad may follow the label itself.
        assert text[len(label):].strip("\u3000") == ""
        assert text.count("\u3000") == max(
            len(value) for value in studio_ui.SCORE_ROW_LABELS.values()
        ) - len(label)


def test_every_glyph_the_score_panel_draws_is_in_the_ui_font():
    image_font = pytest.importorskip("PIL.ImageFont")
    from sim import studio_gui

    path = studio_gui._resolve_cjk_font()
    if not path:  # pragma: no cover - host without a CJK font
        pytest.skip("no CJK font on this host")
    font = image_font.truetype(path, 26)
    notdef = bytes(font.getmask("\ue000", mode="L"))
    for glyph in list(studio_ui.SCORE_GLYPHS.values()) + ["—"]:
        assert bytes(font.getmask(glyph, mode="L")) != notdef, (
            f"U+{ord(glyph):04X} {glyph!r} renders as a placeholder"
        )


# ---------------------------------------------------------------------------
# Self collision: geometric adjacency, not capsule index distance
# ---------------------------------------------------------------------------
class _Capsule:
    """Stand-in for the kernel's ``LinkCapsule`` (only the fields read here)."""

    def __init__(self, link_index: int, a: Any, b: Any, radius_mm: float) -> None:
        self.link_index = int(link_index)
        self.a = list(a)
        self.b = list(b)
        self.radius_mm = float(radius_mm)


DEMO_ARM_Q0 = [
    # The real zero pose of ``configs/demo_arm.urdf``: link_2 and link_3 both
    # sit at z=400, so capsules 1 and 2 are zero length and capsule 0 ends
    # exactly where capsule 2 starts.  The kernel skips |index diff| <= 1 and
    # therefore reports 0 vs 2 as a -125 mm penetration at *every* pose.
    _Capsule(0, (0.0, 0.0, 0.0), (0.0, 0.0, 400.0), 70.0),
    _Capsule(1, (0.0, 0.0, 400.0), (0.0, 0.0, 400.0), 65.0),
    _Capsule(2, (0.0, 0.0, 400.0), (300.0, 0.0, 500.0), 55.0),
]


def test_capsules_meeting_at_a_joint_are_connected_not_colliding():
    probe = pose_probe.CollisionProbe()
    pairs, minimum, _note = probe._self_collision(DEMO_ARM_Q0, 5.0)
    assert pairs == [], "链接在关节处共享端点，不得判为自碰撞"
    # Every pair in this set is a joint connection, so the geometric pass has
    # no clearance to report; the per-capsule kernel queries supply it.
    assert minimum is None


def test_genuinely_overlapping_links_are_still_reported():
    capsules = [
        _Capsule(0, (0.0, 0.0, 0.0), (0.0, 0.0, 400.0), 50.0),
        _Capsule(3, (0.0, 0.0, 300.0), (300.0, 0.0, 300.0), 50.0),
    ]
    probe = pose_probe.CollisionProbe()
    pairs, minimum, note = probe._self_collision(capsules, 5.0)
    assert len(pairs) == 1
    assert pairs[0].self_collision is True
    assert pairs[0].link_index == 0
    label = pairs[0].target  # a human-readable pair, not a bare index
    assert "连杆 1" in label and "连杆 4" in label
    assert minimum is not None and minimum == pytest.approx(-100.0)
    assert "几何相邻" in note


def test_separated_links_report_a_positive_clearance():
    capsules = [
        _Capsule(0, (0.0, 0.0, 0.0), (0.0, 0.0, 100.0), 10.0),
        _Capsule(3, (500.0, 0.0, 0.0), (500.0, 0.0, 100.0), 10.0),
    ]
    probe = pose_probe.CollisionProbe()
    pairs, minimum, note = probe._self_collision(capsules, 5.0)
    assert pairs == []
    assert minimum == pytest.approx(480.0)
    assert note == ""


def test_segment_distance_handles_skew_and_degenerate_segments():
    distance = pose_probe.CollisionProbe._segment_distance
    # Crossing at a right angle through the same point.
    assert distance(
        (np.zeros(3), np.array([100.0, 0.0, 0.0])),
        (np.array([50.0, -50.0, 0.0]), np.array([50.0, 50.0, 0.0])),
    ) == pytest.approx(0.0)
    # Parallel, 40 mm apart.
    assert distance(
        (np.zeros(3), np.array([0.0, 100.0, 0.0])),
        (np.array([40.0, 0.0, 0.0]), np.array([40.0, 100.0, 0.0])),
    ) == pytest.approx(40.0)
    # Degenerate first segment (zero length) == point-to-segment.
    assert distance(
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0])),
        (np.array([30.0, 0.0, 0.0]), np.array([30.0, 40.0, 0.0])),
    ) == pytest.approx(30.0)


class _Hit:
    def __init__(
        self, collided: bool, self_collision: bool, distance: float, mesh_index: int
    ) -> None:
        self.collided = bool(collided)
        self.self_collision = bool(self_collision)
        self.min_distance_mm = float(distance)
        self.mesh_index = int(mesh_index)
        self.link_index = 0
        self.triangle_index = 0


class _Query:
    def __init__(self, capsules: Any) -> None:
        self.capsules = list(capsules)
        self.safety_margin_mm = 0.0
        self.mode = None


class _KernelWithPhantomSelfHit:
    """Kernel that reports the zero-length-link self hit at every pose."""

    def __init__(self, capsules: Any) -> None:
        self._capsules = list(capsules)

    def build_link_capsules(self, frames: Any, sensor_offset: float) -> Any:
        return list(self._capsules)

    def make_query(self, capsules: Any) -> _Query:
        return _Query(capsules)

    def query(self, query: _Query) -> _Hit:
        if len(query.capsules) > 1:
            return _Hit(True, True, -125.0, -2)  # the phantom: -(70 + 55)
        return _Hit(False, False, 50.0, -1)      # real clearance to the workpiece


def test_kernel_self_verdict_on_a_zero_length_link_is_not_accepted():
    probe = pose_probe.CollisionProbe()
    probe._checker = _KernelWithPhantomSelfHit(DEMO_ARM_Q0)
    probe._core = None
    probe.available = True
    identity = [[1.0 if row == col else 0.0 for col in range(4)] for row in range(4)]
    report = probe.measure([identity, identity], safety_margin_mm=5.0)
    assert report.available is True
    assert report.collided is False, "零长度连杆的自碰撞不得让整个位姿判为碰撞"
    assert report.min_distance_mm == pytest.approx(50.0)
    assert report.pairs == []
    assert "未采纳" in report.detail
    # The HUD strip must not receive the phantom penetration either.
    assert all(pair.distance_mm > 0.0 for pair in report.pairs)



# ---------------------------------------------------------------------------
# Visual self collision: the geometry the canvas draws is the authority
# ---------------------------------------------------------------------------
def _demo_visual_model():
    from sim import robot_kinematics, urdf_visual

    root = Path(__file__).resolve().parents[1]
    robot = urdf_visual.parse_urdf_visual(str(root / "configs" / "demo_arm.urdf"))
    kin = robot_kinematics.RobotKinematics(robot, tip_link="tool0")
    return pose_probe.VisualSelfCollisionModel(robot), kin, robot


def test_visual_self_collision_flags_the_reported_elbow_pose():
    model, kin, _robot = _demo_visual_model()
    # The operator's screenshot: J2 61.0, J3 70.1, J4 53.6.  The capsule set
    # (placeholder radii) stayed 50 mm apart; the URDF visuals interpenetrate.
    frames = kin.link_frames(np.radians([0.0, 61.0, 70.1, 53.6, 0.0, 0.0]))
    rows = model.measure(frames)
    assert rows, "肘部 link_2 与 link_3 的视觉图元已互相穿透，必须报自碰撞"
    pairs = {(row["link_index"], row["other_index"]): row for row in rows}
    assert (2, 3) in pairs, "link_3 前臂套筒穿入 link_2 肘关节壳体"
    assert pairs[(2, 3)]["depth_mm"] > 30.0


def test_visual_self_collision_accepts_authored_joint_nesting():
    model, kin, _robot = _demo_visual_model()
    # Zero pose, folding away from the elbow knuckle, and joint-only rotations
    # all keep every overlap inside the joint housing balls.
    for degrees in (
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -45.0, 0.0, 0.0, 0.0],
        [0.0, 61.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 53.6, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 60.0, 0.0],
        [90.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 90.0],
    ):
        rows = model.measure(kin.link_frames(np.radians(degrees)))
        assert rows == [], f"正常位姿 {degrees} 不得误报：{rows}"


def test_visual_self_collision_flags_the_boom_into_the_base():
    model, kin, _robot = _demo_visual_model()
    rows = model.measure(kin.link_frames(np.radians([0.0, -90.0, 0.0, 0.0, 0.0, 0.0])))
    assert rows, "J2=-90 deg 时大臂压进立柱，必须报自碰撞"
    assert any({row["link_index"], row["other_index"]} == {0, 2} for row in rows)


def test_visual_self_collision_refuses_mismatched_frames():
    model, kin, _robot = _demo_visual_model()
    frames = kin.link_frames(np.zeros(6))
    # A frame list that does not match the URDF topology must return None so
    # the probe falls back instead of scoring a different arm as clear.
    assert model.measure(frames[:3]) is None
    bad = [np.full((4, 4), np.nan) for _ in frames]
    assert model.measure(bad) is None


def test_collision_probe_prefers_visual_model_over_phantom_capsules():
    model, kin, _robot = _demo_visual_model()
    probe = pose_probe.CollisionProbe()
    probe._checker = _KernelWithPhantomSelfHit(DEMO_ARM_Q0)
    probe._core = None
    probe.available = True
    probe._visual = model
    config = pose_score.load_config()

    # Clean pose: the fake kernel still claims a self hit, the visual model
    # knows the arm is clear, and the phantom is rejected with a reason.
    report = probe.measure(kin.link_frames(np.zeros(6)), safety_margin_mm=5.0)
    assert report.available is True
    assert report.collided is False
    assert report.pairs == []
    assert "视觉图元" in report.detail
    assert pose_score.score_collision(report, config).score == 100.0

    # Screenshot pose: the visual self hit reaches the HUD as a blocking pair.
    shot = kin.link_frames(np.radians([0.0, 61.0, 70.1, 53.6, 0.0, 0.0]))
    report = probe.measure(shot, safety_margin_mm=5.0)
    assert report.collided is True
    self_pairs = [pair for pair in report.pairs if pair.self_collision]
    assert self_pairs, "视觉自碰撞必须作为自碰撞对列出"
    assert any("连杆 3" in pair.target and "连杆 4" in pair.target for pair in self_pairs)
    elbow = next(pair for pair in self_pairs if "连杆 3" in pair.target)
    # The highlight needs both bodies as indices, not just a formatted label.
    assert elbow.link_index == 2
    assert elbow.other_link_index == 3
    assert elbow.primitives == (2, 1)
    assert self_pairs[0].distance_mm < 0.0
    assert report.min_distance_mm is not None and report.min_distance_mm <= 0.0
    sub = pose_score.score_collision(report, config)
    assert sub.score == 0.0 and sub.blocked is True and sub.tone == "error"


def test_highlight_shells_cover_both_elbow_links_in_collision_red():
    import open3d as o3d
    from sim import urdf_visual

    _model, kin, robot = _demo_visual_model()
    frames = kin.link_frames(np.radians([0.0, 61.0, 70.1, 53.6, 0.0, 0.0]))
    shells = urdf_visual.build_link_highlight_meshes(o3d, robot, frames, [2, 3])
    assert shells, "肘部碰撞必须生成红色高亮壳体"
    owners = {owner for _name, _geom, owner in shells}
    assert owners == {2, 3}
    assert all(name.startswith("urdf:link_2:") or name.startswith("urdf:link_3:") for name, _g, _o in shells)
    # Painted collision red, and inflated outside the original surface so it
    # wins the depth test instead of z-fighting.
    original = {
        name: geom.get_axis_aligned_bounding_box()
        for name, geom, _colour in urdf_visual.build_link_meshes(o3d, robot, frames)
    }
    for name, geometry, _owner in shells:
        colour = np.asarray(geometry.vertex_colors)
        assert colour.shape[1] == 3 and len(colour) > 0
        assert np.allclose(colour, [1.0, 0.16, 0.12], atol=1e-6)
        box = geometry.get_axis_aligned_bounding_box()
        base = original[name]
        assert np.all(box.get_min_bound() < base.get_min_bound() + 0.5)
        assert np.all(box.get_max_bound() > base.get_max_bound() - 0.5)
        assert np.linalg.norm(box.max_bound - box.min_bound) > np.linalg.norm(
            base.max_bound - base.min_bound
        )
    assert urdf_visual.build_link_highlight_meshes(o3d, robot, frames, []) == []
