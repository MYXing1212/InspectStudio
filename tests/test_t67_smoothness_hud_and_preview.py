# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T67 -- the fifth score row, structured-light fringes and target-point coverage.

Three complaints fixed in one pass:

* the HUD's collapsed card budgeted four dimension rows while ``pose_score``
  grew a fifth (smoothness), so the last row fell off the card;
* the scanner preview multiplied the frame by simulated structured-light
  stripes, which the operator read as banding on the highlight -- the preview
  must be the plain camera view, with no fringe projection painted on it;
* the coverage score row graded one station against the whole workpiece
  (a few percent right after an import, reported as "覆盖得分为 0"), while the
  plan's own success criterion is the accumulated share of *target points* the
  planned stations have measured.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import pytest

from sim import scan_coverage, studio_gui, studio_ui


# ---------------------------------------------------------------------------
# Task B: the Scanner preview is a plain camera view -- no fringe projection
# ---------------------------------------------------------------------------
def test_scanner_preview_no_longer_applies_a_fringe_overlay():
    # The operator asked for the camera image only: the simulated structured-
    # light stripes (both the screen-space cos and the depth-bent successor)
    # read as banding on the highlight.  The overlay method must be gone and
    # the render path must not carry a fringe switch any more.
    assert not hasattr(studio_gui._StudioWorkspace, "_apply_fringe_pattern")
    import inspect

    params = inspect.signature(
        studio_gui._StudioWorkspace._render_camera_frame
    ).parameters
    assert "fringe" not in params
    src = inspect.getsource(studio_gui._StudioWorkspace._render_preview_view)
    assert "fringe=True" not in src


def test_cpu_scanner_view_has_no_stripe_modulation():
    # The legacy CPU fallback shades by depth only; a periodic column term
    # would reintroduce the banding the operator flagged.
    import inspect

    from sim import sensor_views

    src = inspect.getsource(sensor_views.render_scanner_image)
    assert "math.cos" not in src
    workpiece = {
        "vertices": [[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [0.0, 50.0, 0.0]],
        "triangles": [[0, 1, 2]],
    }
    pose = {"position_mm": [10.0, 10.0, 500.0], "quaternion_wxyz": [1, 0, 0, 0]}
    first = sensor_views.render_scanner_image(pose, workpiece, width=160, height=100)
    second = sensor_views.render_scanner_image(pose, workpiece, width=160, height=100)
    assert first.dtype == np.uint8
    assert np.array_equal(first, second), "the plain view stays deterministic"


# ---------------------------------------------------------------------------
# Task C: cumulative target-point coverage over planned stations
# ---------------------------------------------------------------------------
class _Verdict:
    def __init__(self, measurable: bool, reason: str = "") -> None:
        self.measurable = measurable
        self.reason = reason


class _FakeSensor:
    """``is_measurable`` decided by a caller-supplied predicate."""

    def __init__(self, predicate) -> None:
        self.predicate = predicate
        self.asked: List[Tuple[float, ...]] = []

    def is_measurable(self, point, normal, pose, profile):
        self.asked.append(tuple(np.asarray(point, dtype=float).reshape(-1)))
        return self.predicate(point, normal, pose, profile)


class _FakeCore:
    @staticmethod
    def pose_from_matrix(matrix: Any) -> np.ndarray:
        return np.asarray(matrix, dtype=float)


def _overlay(sensor: _FakeSensor) -> scan_coverage.ScanOverlay:
    overlay = scan_coverage.ScanOverlay()
    overlay._sensor = sensor
    overlay._profile = object()
    overlay._core = _FakeCore
    return overlay


def test_evaluate_target_points_returns_none_on_empty_inputs():
    sensor = _FakeSensor(lambda *_a: _Verdict(True))
    overlay = _overlay(sensor)
    assert overlay.evaluate_target_points(np.zeros((0, 3)), np.zeros((0, 3)), [np.eye(4)]) is None
    assert overlay.evaluate_target_points(
        np.zeros((3, 3)), np.zeros((3, 3)), []
    ) is None
    # A bare overlay (no kernel objects built) answers None too.
    bare = scan_coverage.ScanOverlay()
    assert bare.evaluate_target_points(np.zeros((1, 3)), np.zeros((1, 3)), [np.eye(4)]) is None


def test_evaluate_target_points_unions_stations_and_culls_back_faces():
    # p0 faces +x, p1 faces -x.  Station 0 sits at +x and covers p0; station 1
    # sits at -x and covers p1.  p2 faces +z, so neither sensor ever sees it
    # and its reason is the "unknown" bucket.
    points = np.array([[10.0, 0.0, 0.0], [-10.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    normals = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    station0 = np.eye(4)
    station0[:3, 3] = [500.0, 0.0, 0.0]
    station1 = np.eye(4)
    station1[:3, 3] = [-500.0, 0.0, 0.0]

    def predicate(_point, _normal, pose, _profile):
        # Station-dependent: the +x station measures only p0, the -x station
        # only p1 (the kernel's |cos| incidence test would happily pass the
        # far side too, which is why the overlay must cull back faces).
        x = float(pose[0, 3])
        def measurable_for(point):
            px = float(point[0])
            if x > 0.0:
                return px > 0.0
            return px < 0.0
        return _Verdict(measurable_for(_point))

    sensor = _FakeSensor(predicate)
    overlay = _overlay(sensor)
    result = overlay.evaluate_target_points(points, normals, [station0, station1])
    assert result is not None
    assert result.available is True
    assert result.total == 3
    assert result.covered == 2
    assert result.ratio == pytest.approx(2.0 / 3.0)
    assert np.array_equal(result.coverage, [1.0, 1.0, 0.0])
    assert "前 2 站" in result.detail
    # Only the point still uncovered at the end contributes a reason, taken
    # from its first failure -- p2 is back-face culled everywhere (no verdict),
    # so it lands in the "other" bucket.
    assert result.reasons == {"other": 1}
    # The back-face culled points never reach the kernel predicate.
    asked = {round(p[0], 3) for p in sensor.asked}
    assert 10.0 in asked and -10.0 in asked
    assert not any(abs(p[0]) < 1e-9 and abs(p[2]) < 1e-9 for p in sensor.asked), (
        "p2 faces neither sensor; asking the kernel about it would be a cull bug"
    )


def test_evaluate_target_points_skips_a_malformed_pose_without_dying():
    points = np.array([[10.0, 0.0, 0.0]])
    normals = np.array([[1.0, 0.0, 0.0]])
    station0 = np.eye(4)
    station0[:3, 3] = [500.0, 0.0, 0.0]
    sensor = _FakeSensor(lambda *_a: _Verdict(True))
    overlay = _overlay(sensor)
    result = overlay.evaluate_target_points(
        points, normals, [[1.0, 2.0, 3.0], station0]  # malformed first, good second
    )
    assert result is not None
    assert result.covered == 1
    assert result.reasons == {}


# ---------------------------------------------------------------------------
# Task C: the GUI side -- planned-station sensor matrices
# ---------------------------------------------------------------------------
BUNDLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "verification"
    / "uiux_joint_dock_three_parts"
    / "flange_housing_out"
    / "plan_bundle.json"
)


class _RecordingScan:
    """Stands in for ``ScanOverlay`` and records what the GUI asked of it."""

    def __init__(self) -> None:
        self.calls: List[Tuple[np.ndarray, np.ndarray, List[np.ndarray]]] = []

    def evaluate_target_points(self, points, normals, matrices):
        self.calls.append(
            (
                np.asarray(points, dtype=float),
                np.asarray(normals, dtype=float),
                [np.asarray(m, dtype=float) for m in matrices],
            )
        )
        return object()  # sentinel "result"


def _stub_workspace(payload: Any, scan: Any) -> Any:
    ws = object.__new__(studio_gui._StudioWorkspace)
    ws.payload = payload
    ws._scan = scan
    return ws


@pytest.mark.skipif(not BUNDLE_PATH.exists(), reason="flange plan bundle not on disk")
class TestPlanTargetCoverageAgainstRealBundle:
    @pytest.fixture(scope="class")
    def payload(self) -> dict:
        with open(BUNDLE_PATH, encoding="utf-8") as handle:
            return json.load(handle)["payload"]

    def test_index_2_reports_the_planner_cumulative_coverage(self, payload):
        # The authoritative number is the planner's own cumulative_coverage
        # (footprint-based, occlusion-aware); the HUD must not re-grade it
        # per-point and under-count.
        scan = _RecordingScan()
        ws = _stub_workspace(payload, scan)
        result = studio_gui._StudioWorkspace._plan_target_coverage(ws, 2)
        assert result is not None
        assert result.available is True
        expected = payload["trajectory_payload"]["waypoints"][2]["cumulative_coverage"]
        assert result.ratio == pytest.approx(expected)
        targets = payload["scene_dataset"]["targets"]
        total = sum(len(np.asarray(t["positions"]).reshape(-1, 3)) for t in targets)
        assert result.total == total
        assert result.covered == int(round(expected * total))
        assert scan.calls == [], "the authoritative path does not re-evaluate"

    def test_fallback_re_evaluates_when_cumulative_coverage_absent(self, payload):
        import copy

        stripped = copy.deepcopy(payload)
        for waypoint in stripped["trajectory_payload"]["waypoints"]:
            waypoint.pop("cumulative_coverage", None)
        scan = _RecordingScan()
        ws = _stub_workspace(stripped, scan)
        studio_gui._StudioWorkspace._plan_target_coverage(ws, 2)
        assert len(scan.calls) == 1
        _, _, matrices = scan.calls[0]
        assert len(matrices) == 3, "stations 0..2 inclusive"

    def test_station_matrices_are_the_planner_evaluated_sensor_poses(self, payload):
        # The payload's station frames already carry the tool transform (the
        # kernel URDF chain has set_tool_transform baked in), so composing
        # flange_to_sensor again shifted every station 120 mm and graded a
        # 0.9375 plan as 0.375.  The matrices must equal the last station
        # frame unchanged -- and match the trajectory's own sensor_pose.
        matrices = studio_gui._station_sensor_matrices(
            payload["station_link_frames"], payload["flange_to_sensor"], 3
        )
        frames = payload["station_link_frames"]
        waypoints = payload["trajectory_payload"]["waypoints"]
        for station, matrix in enumerate(matrices):
            expected = np.asarray(frames[station][-1], dtype=float)
            assert np.allclose(matrix, expected)
            pose = waypoints[station]["sensor_pose"]
            assert np.allclose(matrix[:3, 3], pose["position_mm"], atol=1e-6), (
                "the coverage row must grade the pose the planner scored"
            )

    def test_an_out_of_range_index_answers_none(self, payload):
        scan = _RecordingScan()
        ws = _stub_workspace(payload, scan)
        stations = len(payload["station_link_frames"])
        assert (
            studio_gui._StudioWorkspace._plan_target_coverage(ws, stations)
            is None
        )
        assert scan.calls == []
        assert (
            studio_gui._StudioWorkspace._plan_target_coverage(ws, -1) is None
        )


def test_plan_target_coverage_never_raises_on_a_bare_workspace():
    # The t66-style stub workspaces carry no payload at all; a coverage
    # refresh must answer None instead of crashing the score pump.
    ws = object.__new__(studio_gui._StudioWorkspace)
    assert studio_gui._StudioWorkspace._plan_target_coverage(ws, 0) is None
    ws.payload = {}
    ws._scan = None
    assert studio_gui._StudioWorkspace._plan_target_coverage(ws, 0) is None
    # A payload without targets or station frames also answers None.
    ws.payload = {"scene_dataset": {}}
    ws._scan = _RecordingScan()
    assert studio_gui._StudioWorkspace._plan_target_coverage(ws, 0) is None


def test_station_sensor_matrices_requires_finite_frames():
    good = np.eye(4)
    good[:3, 3] = [1.0, 2.0, 3.0]
    broken = np.eye(4)
    broken[0, 0] = np.nan
    assert studio_gui._station_sensor_matrices([good], None, 0) is not None
    assert studio_gui._station_sensor_matrices([broken], None, 0) is None
    assert studio_gui._station_sensor_matrices([], None, 0) is None
    assert studio_gui._station_sensor_matrices(None, None, 0) is None
    assert studio_gui._station_sensor_matrices([good], None, "not-a-number") is None
    # A station with no frames at all is a malformed payload, not a matrix.
    assert studio_gui._station_sensor_matrices([good, []], None, 1) is None
