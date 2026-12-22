# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pose-quality scoring: thresholds, five sub-scores, the total and its alerts.

The studio can show where the arm is; it could not say *how good that pose is*.
This module owns that judgement as data: every threshold, weight and cut-off
lives in one place (:data:`DEFAULT_CONFIG`, overridable from
``configs/score.json``), and the arithmetic is a pure function of the reports
that :mod:`sim.pose_probe` measured from real geometry.

Nothing here talks to DearPyGui, Open3D or the kernel.  The workspace feeds it
a :class:`~sim.pose_probe` measurement bundle and paints the
:class:`PoseStateSnapshot` it gets back; a test can therefore score a synthetic
pose with no window, no GPU and no scene file.

The five dimensions
-------------------
``collision``
    Blocking.  A penetrating capsule is a red stop, not a percentage: the
    total is capped (:data:`ScoreConfig.blocked_total_cap`) and the grade is
    forced to the worst one.
``tracker``
    How many of the *expected* markers were correctly recognised **and**
    matched across the stereo pair.  A pose that sees 20 markers but pairs only
    8 of them cannot be localised, and this score says so.
``coverage``
    The share of the workpiece surface that the scanner can actually measure
    from here, measured against the operator's target coverage.  The rejection
    histogram (out of FOV / out of depth / too oblique / occluded / low
    modulation) travels with the number so "74 %" is never a black box.
``smoothness``
    Whether *this single pose* is a comfortable place for the arm to stand:
    numerical-Jacobian dexterity (distance to a singularity), posture comfort
    (how far the joints sit from mid-travel) and joint-limit proximity.  It is
    a still frame, not a series -- see ``continuity`` for the motion.
``continuity``
    Whether the pose got here smoothly: joint jumps, speed, acceleration,
    proximity to a singularity and to a joint limit.  Computed from the pose
    history (a manual jog) or from the planned station series (playback).

``smoothness`` versus ``continuity``
------------------------------------
Both read a singularity ratio and a limit fraction, and that duplication is
deliberate: a pose can be perfectly smooth to *reach* while standing on a
singular wrist, and a series can be smooth while every sample of it is cramped.
``continuity`` answers "was the motion gentle" over samples; ``smoothness``
answers "can the arm work from here" without needing any history at all.

Why the weights are not equal
-----------------------------
A pose that collides is unusable regardless of its coverage, and a pose the
Tracker cannot localise produces numbers nobody can trust.  Collision and
Tracker therefore carry more weight than the other three, and collision can cap
the total outright.  The exact numbers are in :data:`DEFAULT_CONFIG` and are
documented in ``docs/design/04-位姿评分配置与阈值.md``.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "DIMENSIONS",
    "DIMENSION_LABELS",
    "DEFAULT_CONFIG",
    "GRADES",
    "SEVERITIES",
    "Alert",
    "CollisionPair",
    "CollisionReport",
    "ContinuityReport",
    "CoverageReport",
    "JumpEvent",
    "MetricRow",
    "PoseStateSnapshot",
    "ScoreConfig",
    "ScoreHistory",
    "SmoothnessReport",
    "SubScore",
    "TrackerReport",
    "combine",
    "grade_for",
    "load_config",
    "score_collision",
    "score_continuity",
    "score_coverage",
    "score_smoothness",
    "score_tracker",
]

#: Dimension ids, in display order.  The order is also the tie-break order when
#: two dimensions report the same severity, so the panel never re-sorts itself
#: between two frames.
DIMENSIONS: Tuple[str, ...] = (
    "collision",
    "tracker",
    "coverage",
    "smoothness",
    "continuity",
)

DIMENSION_LABELS: Dict[str, str] = {
    "collision": "碰撞检测",
    "tracker": "Tracker 识别匹配",
    "coverage": "Scanner 有效覆盖",
    "smoothness": "姿态平顺度",
    "continuity": "姿态连贯性",
}

#: Alert severities, worst first.  ``error`` is the blocking one.
SEVERITIES: Tuple[str, ...] = ("error", "warn", "info")

#: ``(min_total, letter, word)``, best first; the last row is the floor.
GRADES: Tuple[Tuple[float, str, str], ...] = (
    (90.0, "A", "优"),
    (80.0, "B", "良"),
    (70.0, "C", "警告"),
    (0.0, "D", "不合格"),
)

#: Every threshold the scoring uses.  Written out once so a test can assert the
#: whole table, ``configs/score.json`` can override any subtree, and the panel
#: can print the number each verdict came from.
DEFAULT_CONFIG: Dict[str, Any] = {
    "_notes": [
        "位姿评分阈值与权重；键名与 docs/design/04-位姿评分配置与阈值.md 一致。",
        "weights 五项之和必须为 1；blocked_total_cap 是阻断项对总分的封顶。",
        "smoothness 与 continuity 的内部权重各自必须为 1。",
        "未知数值用 null，未知枚举用 TODO_CONFIRM；实机前须用标定结果回填。",
    ],
    "weights": {
        "collision": 0.30,
        "tracker": 0.18,
        "coverage": 0.27,
        "smoothness": 0.13,
        "continuity": 0.12,
    },
    #: A blocking dimension caps the total here instead of zeroing it: the
    #: operator still needs to see the other four dimensions' numbers.
    "blocked_total_cap": 40.0,
    "collision": {
        "ok_distance_mm": 25.0,
        "warn_distance_mm": 10.0,
        "count_pair_limit": 8,
    },
    "tracker": {
        "min_matched": 4,
        "min_match_ratio": 0.60,
        "min_marker_diameter_px": 2.0,
        "warn_match_ratio": 0.85,
    },
    "coverage": {
        "target_ratio": 0.95,
        "warn_ratio": 0.80,
        "max_overlap_ratio": 0.60,
        "overlap_penalty": 5.0,
    },
    "smoothness": {
        "min_singular_ratio": 0.02,
        "comfort_target": 0.75,
        "limit_warn_fraction": 0.90,
        "dexterity_weight": 0.35,
        "comfort_weight": 0.40,
        "limit_weight": 0.25,
    },
    "continuity": {
        "max_jump_deg": 12.0,
        "soft_jump_deg": 4.0,
        "max_speed_deg_s": 90.0,
        "max_accel_deg_s2": 300.0,
        "min_singular_ratio": 0.02,
        "limit_warn_fraction": 0.90,
        "jump_weight": 0.40,
        "speed_weight": 0.25,
        "accel_weight": 0.15,
        "singular_weight": 0.10,
        "limit_weight": 0.10,
    },
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def _finite(value: Any, default: float) -> float:
    """Float coercion for one threshold; anything unusable keeps the default."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return float(default)
    number = float(value)
    return number if math.isfinite(number) else float(default)


def _clamp01(value: float) -> float:
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else float(value))


def _lerp(low: float, high: float, t: float) -> float:
    return float(low) + (float(high) - float(low)) * _clamp01(t)


@dataclass(frozen=True)
class ScoreConfig:
    """Resolved thresholds.  Immutable so a score can be reproduced later."""

    weights: Mapping[str, float]
    blocked_total_cap: float = 40.0
    # collision
    collision_ok_mm: float = 25.0
    collision_warn_mm: float = 10.0
    collision_pair_limit: int = 8
    # tracker
    tracker_min_matched: int = 4
    tracker_min_ratio: float = 0.60
    tracker_min_marker_px: float = 2.0
    tracker_warn_ratio: float = 0.85
    # coverage
    coverage_target: float = 0.95
    coverage_warn: float = 0.80
    coverage_max_overlap: float = 0.60
    coverage_overlap_penalty: float = 5.0
    # continuity
    max_jump_deg: float = 12.0
    soft_jump_deg: float = 4.0
    max_speed_deg_s: float = 90.0
    max_accel_deg_s2: float = 300.0
    min_singular_ratio: float = 0.02
    limit_warn_fraction: float = 0.90
    jump_weight: float = 0.40
    speed_weight: float = 0.25
    accel_weight: float = 0.15
    singular_weight: float = 0.10
    limit_weight: float = 0.10
    # smoothness (single pose; independent thresholds from continuity)
    smoothness_min_singular_ratio: float = 0.02
    smoothness_comfort_target: float = 0.75
    smoothness_limit_warn_fraction: float = 0.90
    smoothness_dexterity_weight: float = 0.35
    smoothness_comfort_weight: float = 0.40
    smoothness_limit_weight: float = 0.25

    def to_dict(self) -> Dict[str, Any]:
        return {
            "weights": {key: float(self.weights.get(key, 0.0)) for key in DIMENSIONS},
            "blocked_total_cap": self.blocked_total_cap,
            "collision": {
                "ok_distance_mm": self.collision_ok_mm,
                "warn_distance_mm": self.collision_warn_mm,
                "count_pair_limit": self.collision_pair_limit,
            },
            "tracker": {
                "min_matched": self.tracker_min_matched,
                "min_match_ratio": self.tracker_min_ratio,
                "min_marker_diameter_px": self.tracker_min_marker_px,
                "warn_match_ratio": self.tracker_warn_ratio,
            },
            "coverage": {
                "target_ratio": self.coverage_target,
                "warn_ratio": self.coverage_warn,
                "max_overlap_ratio": self.coverage_max_overlap,
                "overlap_penalty": self.coverage_overlap_penalty,
            },
            "smoothness": {
                "min_singular_ratio": self.smoothness_min_singular_ratio,
                "comfort_target": self.smoothness_comfort_target,
                "limit_warn_fraction": self.smoothness_limit_warn_fraction,
                "dexterity_weight": self.smoothness_dexterity_weight,
                "comfort_weight": self.smoothness_comfort_weight,
                "limit_weight": self.smoothness_limit_weight,
            },
            "continuity": {
                "max_jump_deg": self.max_jump_deg,
                "soft_jump_deg": self.soft_jump_deg,
                "max_speed_deg_s": self.max_speed_deg_s,
                "max_accel_deg_s2": self.max_accel_deg_s2,
                "min_singular_ratio": self.min_singular_ratio,
                "limit_warn_fraction": self.limit_warn_fraction,
                "jump_weight": self.jump_weight,
                "speed_weight": self.speed_weight,
                "accel_weight": self.accel_weight,
                "singular_weight": self.singular_weight,
                "limit_weight": self.limit_weight,
            },
        }

    def problems(self) -> List[str]:
        """Everything that would make the weights or thresholds meaningless."""
        problems: List[str] = []
        total = sum(float(self.weights.get(key, 0.0)) for key in DIMENSIONS)
        if abs(total - 1.0) > 1e-6:
            problems.append(f"权重之和为 {total:.4f}，必须为 1")
        for key in DIMENSIONS:
            if float(self.weights.get(key, 0.0)) < 0.0:
                problems.append(f"权重 {key} 为负")
        if not (0.0 < self.blocked_total_cap <= 100.0):
            problems.append("blocked_total_cap 必须落在 (0, 100]")
        if self.collision_ok_mm <= self.collision_warn_mm:
            problems.append("碰撞 ok 距离必须大于 warn 距离")
        if not (0.0 <= self.tracker_min_ratio < 1.0):
            problems.append("tracker.min_match_ratio 必须落在 [0, 1)")
        if self.tracker_min_matched < 1:
            problems.append("tracker.min_matched 至少为 1")
        if self.coverage_target <= 0.0 or self.coverage_target > 1.0:
            problems.append("coverage.target_ratio 必须落在 (0, 1]")
        if self.coverage_warn <= 0.0 or self.coverage_warn > 1.0:
            problems.append("coverage.warn_ratio 必须落在 (0, 1]")
        if self.coverage_max_overlap < 0.0 or self.coverage_max_overlap >= 1.0:
            problems.append("coverage.max_overlap_ratio 必须落在 [0, 1)")
        if self.coverage_overlap_penalty < 0.0:
            problems.append("coverage.overlap_penalty 不能为负")
        if self.max_jump_deg <= self.soft_jump_deg:
            problems.append("continuity.max_jump_deg 必须大于 soft_jump_deg")
        if self.limit_warn_fraction <= 0.0 or self.limit_warn_fraction > 1.0:
            problems.append("continuity.limit_warn_fraction 必须落在 (0, 1]")
        inner = (
            self.jump_weight
            + self.speed_weight
            + self.accel_weight
            + self.singular_weight
            + self.limit_weight
        )
        if abs(inner - 1.0) > 1e-6:
            problems.append(f"连贯性分项权重之和为 {inner:.4f}，必须为 1")
        if self.smoothness_min_singular_ratio <= 0.0:
            problems.append("smoothness.min_singular_ratio 必须大于 0")
        if self.smoothness_comfort_target <= 0.0 or self.smoothness_comfort_target > 1.0:
            problems.append("smoothness.comfort_target 必须落在 (0, 1]")
        if (
            self.smoothness_limit_warn_fraction <= 0.0
            or self.smoothness_limit_warn_fraction > 1.0
        ):
            problems.append("smoothness.limit_warn_fraction 必须落在 (0, 1]")
        for label, value in (
            ("dexterity_weight", self.smoothness_dexterity_weight),
            ("comfort_weight", self.smoothness_comfort_weight),
            ("limit_weight", self.smoothness_limit_weight),
        ):
            if float(value) < 0.0:
                problems.append(f"smoothness.{label} 为负")
        smooth_inner = (
            self.smoothness_dexterity_weight
            + self.smoothness_comfort_weight
            + self.smoothness_limit_weight
        )
        if abs(smooth_inner - 1.0) > 1e-6:
            problems.append(f"平顺度分项权重之和为 {smooth_inner:.4f}，必须为 1")
        return problems


def _config_from_mapping(raw: Mapping[str, Any], base: Mapping[str, Any]) -> ScoreConfig:
    """Merges one JSON document over the defaults, then validates the result.

    A missing subtree keeps the default; an unusable scalar keeps the default
    too but is reported by :meth:`ScoreConfig.problems` only when the *merged*
    result is incoherent, because "field absent" is a legitimate state for an
    override file.
    """
    def sub(name: str) -> Mapping[str, Any]:
        value = raw.get(name)
        if isinstance(value, Mapping):
            return value
        fallback = base.get(name)
        return fallback if isinstance(fallback, Mapping) else {}

    weights_raw = sub("weights")
    base_weights = base.get("weights") or {}
    weights = {
        key: _finite(weights_raw.get(key), float((base_weights or {}).get(key, 0.0)))
        for key in DIMENSIONS
    }
    collision = sub("collision")
    base_collision = base.get("collision") or {}
    tracker = sub("tracker")
    base_tracker = base.get("tracker") or {}
    coverage = sub("coverage")
    base_coverage = base.get("coverage") or {}
    smoothness = sub("smoothness")
    base_smoothness = base.get("smoothness") or {}
    continuity = sub("continuity")
    base_continuity = base.get("continuity") or {}

    def pick(block: Mapping[str, Any], fallback: Mapping[str, Any], key: str) -> float:
        return _finite(block.get(key), float(fallback.get(key, 0.0)))

    config = ScoreConfig(
        weights=weights,
        blocked_total_cap=_finite(raw.get("blocked_total_cap"), float(base.get("blocked_total_cap", 40.0))),
        collision_ok_mm=pick(collision, base_collision, "ok_distance_mm"),
        collision_warn_mm=pick(collision, base_collision, "warn_distance_mm"),
        collision_pair_limit=int(pick(collision, base_collision, "count_pair_limit")),
        tracker_min_matched=int(pick(tracker, base_tracker, "min_matched")),
        tracker_min_ratio=pick(tracker, base_tracker, "min_match_ratio"),
        tracker_min_marker_px=pick(tracker, base_tracker, "min_marker_diameter_px"),
        tracker_warn_ratio=pick(tracker, base_tracker, "warn_match_ratio"),
        coverage_target=pick(coverage, base_coverage, "target_ratio"),
        coverage_warn=pick(coverage, base_coverage, "warn_ratio"),
        coverage_max_overlap=pick(coverage, base_coverage, "max_overlap_ratio"),
        coverage_overlap_penalty=pick(coverage, base_coverage, "overlap_penalty"),
        smoothness_min_singular_ratio=pick(smoothness, base_smoothness, "min_singular_ratio"),
        smoothness_comfort_target=pick(smoothness, base_smoothness, "comfort_target"),
        smoothness_limit_warn_fraction=pick(smoothness, base_smoothness, "limit_warn_fraction"),
        smoothness_dexterity_weight=pick(smoothness, base_smoothness, "dexterity_weight"),
        smoothness_comfort_weight=pick(smoothness, base_smoothness, "comfort_weight"),
        smoothness_limit_weight=pick(smoothness, base_smoothness, "limit_weight"),
        max_jump_deg=pick(continuity, base_continuity, "max_jump_deg"),
        soft_jump_deg=pick(continuity, base_continuity, "soft_jump_deg"),
        max_speed_deg_s=pick(continuity, base_continuity, "max_speed_deg_s"),
        max_accel_deg_s2=pick(continuity, base_continuity, "max_accel_deg_s2"),
        min_singular_ratio=pick(continuity, base_continuity, "min_singular_ratio"),
        limit_warn_fraction=pick(continuity, base_continuity, "limit_warn_fraction"),
        jump_weight=pick(continuity, base_continuity, "jump_weight"),
        speed_weight=pick(continuity, base_continuity, "speed_weight"),
        accel_weight=pick(continuity, base_continuity, "accel_weight"),
        singular_weight=pick(continuity, base_continuity, "singular_weight"),
        limit_weight=pick(continuity, base_continuity, "limit_weight"),
    )
    return config


def load_config(path: Optional[str] = None) -> ScoreConfig:
    """Loads ``configs/score.json`` (or ``$INSPECT_STUDIO_SCORE_CONFIG``).

    A missing file is not an error: the shipped defaults are the documented
    contract, and the studio must open on a checkout that has no override.  A
    file that *is* present is read as ``utf-8-sig`` (the project convention for
    JSON touched by Windows editors) and merged over the defaults.
    """
    candidates: List[str] = []
    if path:
        candidates.append(str(path))
    env = os.environ.get("INSPECT_STUDIO_SCORE_CONFIG", "").strip()
    if env:
        candidates.append(env)
    candidates.append(os.path.join("configs", "score.json"))
    for candidate in candidates:
        try:
            if not os.path.isfile(candidate):
                continue
            with open(candidate, "r", encoding="utf-8-sig") as handle:
                raw = json.load(handle)
        except (OSError, ValueError):
            continue
        if isinstance(raw, Mapping):
            return _config_from_mapping(raw, DEFAULT_CONFIG)
    return _config_from_mapping({}, DEFAULT_CONFIG)


# ---------------------------------------------------------------------------
# Measurement reports (produced by sim.pose_probe, scored here)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CollisionPair:
    """One arm link's clearance against one scene object."""

    link_index: int
    target: str
    distance_mm: float
    self_collision: bool = False
    #: For a self hit, the index of the *other* link involved.  The GUI needs
    #: both bodies to paint the whole colliding region red, and parsing the
    #: human-readable ``target`` text back into indices would be a second
    #: source of truth.
    other_link_index: Optional[int] = None
    #: Deepest overlapping visual-primitive indices ``(first, second)`` on the
    #: two links when the URDF visual model produced this pair, else ``()``.
    primitives: Tuple[int, int] = ()

    @property
    def tone(self) -> str:
        return "error" if self.distance_mm <= 0.0 else "warn"


@dataclass
class CollisionReport:
    """What the collision probe measured for the current pose."""

    available: bool = True
    collided: bool = False
    min_distance_mm: Optional[float] = None
    safety_margin_mm: float = 0.0
    pairs: List[CollisionPair] = field(default_factory=list)
    detail: str = ""
    #: Where the capsule link frames came from; ``"link_frames"`` when built
    #: from the drawn arm's own frames.
    link_source: str = ""

    def nearest(self) -> Optional[CollisionPair]:
        if not self.pairs:
            return None
        return min(self.pairs, key=lambda pair: pair.distance_mm)


@dataclass
class TrackerReport:
    """Stereo recognition/matching counts for the current pose."""

    available: bool = True
    expected: int = 0
    visible: int = 0
    detected: int = 0
    matched: int = 0
    mismatched: int = 0
    left_only: int = 0
    right_only: int = 0
    min_confidence: float = 1.0
    required: int = 4
    detail: str = ""
    #: Why matched < visible, in plain words, worst bucket first.
    reasons: Dict[str, int] = field(default_factory=dict)
    #: Ids that were expected but did not end up in a stereo pair, so an alert
    #: can name the balls instead of repeating "3 未匹配".
    missing: List[str] = field(default_factory=list)

    @property
    def ratio(self) -> float:
        return (float(self.matched) / float(self.expected)) if self.expected else 0.0


@dataclass
class CoverageReport:
    """Effective surface coverage from the current scanner pose."""

    available: bool = True
    total: int = 0
    covered: int = 0
    ratio: float = 0.0
    target: float = 0.95
    overlap_ratio: float = 0.0
    #: Kernel reason code -> sample count (``out_of_fov`` ...).
    reasons: Dict[str, int] = field(default_factory=dict)
    #: Requirement buckets: ``fov`` / ``dof`` / ``incidence`` / ``occluded`` /
    #: ``quality`` (imaging), each a sample count.
    buckets: Dict[str, int] = field(default_factory=dict)
    detail: str = ""

    @property
    def rejected(self) -> int:
        return max(0, int(self.total) - int(self.covered))


@dataclass(frozen=True)
class JumpEvent:
    """One adjacent-pose discontinuity, located on its series index."""

    index: int
    jump_deg: float
    joint: int
    speed_deg_s: float = 0.0


@dataclass
class ContinuityReport:
    """Smoothness of the pose series that led to the current pose."""

    available: bool = True
    samples: int = 0
    max_jump_deg: float = 0.0
    max_jump_index: int = -1
    max_jump_joint: int = -1
    max_speed_deg_s: float = 0.0
    max_accel_deg_s2: float = 0.0
    min_singular_ratio: Optional[float] = None
    limit_fraction: float = 0.0
    limit_joint: int = -1
    jumps: List[JumpEvent] = field(default_factory=list)
    detail: str = ""


@dataclass
class SmoothnessReport:
    """How comfortable *this single pose* is for the arm to stand in.

    A still frame, not a series: the numerical Jacobian's singular-value ratio
    (distance to a singularity), the posture comfort that the target-pose
    sampler also biases with (1 at mid-travel, 0 at a joint limit) and the
    largest share of its travel any joint has already consumed.  ``samples``
    and time play no part here -- that is :class:`ContinuityReport`'s job.
    """

    available: bool = True
    #: ``sigma_min / sigma_max``; ``None`` when there is no forward kinematics,
    #: so the metric can be honestly absent instead of invented.
    singular_ratio: Optional[float] = None
    limit_fraction: float = 0.0
    limit_joint: int = -1
    #: 0..1 posture comfort, the same fraction definition the sampler uses.
    comfort: float = 1.0
    detail: str = ""


@dataclass(frozen=True)
class MetricRow:
    """One line of evidence: label, value with unit, and the threshold it met."""

    label: str
    value: str
    threshold: str = ""
    tone: str = "idle"


@dataclass
class SubScore:
    """One dimension's score plus everything the panel needs to explain it."""

    key: str
    label: str
    score: float = 0.0
    weight: float = 0.0
    tone: str = "idle"
    available: bool = True
    blocked: bool = False
    metrics: List[MetricRow] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "score": round(float(self.score), 2),
            "weight": float(self.weight),
            "tone": self.tone,
            "available": bool(self.available),
            "blocked": bool(self.blocked),
            "metrics": [
                {
                    "label": row.label,
                    "value": row.value,
                    "threshold": row.threshold,
                    "tone": row.tone,
                }
                for row in self.metrics
            ],
            "reasons": list(self.reasons),
            "suggestions": list(self.suggestions),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class Alert:
    """One actionable finding, sortable by severity and locatable in the 3D view."""

    severity: str
    code: str
    title: str
    detail: str = ""
    dimension: str = ""
    #: ``{"kind": "joint"|"marker"|"feature"|"collision"|"station"|"tab",
    #: "index": int, "point": [x, y, z]}`` -- what "定位" should focus.
    locate: Mapping[str, Any] = field(default_factory=dict)

    @property
    def glyph(self) -> str:
        return {"error": "×", "warn": "▲", "info": "•"}.get(self.severity, "•")

    def sort_key(self) -> Tuple[int, str]:
        return (SEVERITIES.index(self.severity) if self.severity in SEVERITIES else 9, self.code)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "title": self.title,
            "detail": self.detail,
            "dimension": self.dimension,
            "locate": dict(self.locate),
        }


@dataclass
class PoseStateSnapshot:
    """The whole scored state of one pose: what the HUD renders, nothing else."""

    timestamp: float = 0.0
    joint_angles: List[float] = field(default_factory=list)
    external_axis_deg: float = 0.0
    sensor_pose: Optional[List[List[float]]] = None
    tracker_markers: int = 0
    subs: Dict[str, SubScore] = field(default_factory=dict)
    total: float = 0.0
    letter: str = "D"
    word: str = "不合格"
    tone: str = "idle"
    blocked: bool = False
    alerts: List[Alert] = field(default_factory=list)
    station_index: int = -1
    sequence: int = 0

    def sub(self, key: str) -> Optional[SubScore]:
        return self.subs.get(key)

    @property
    def headline(self) -> str:
        return f"{self.total:.0f} · {self.letter} {self.word}"

    def sub_scores(self) -> List[SubScore]:
        """Sub-scores in :data:`DIMENSIONS` order, missing ones skipped."""
        return [self.subs[key] for key in DIMENSIONS if key in self.subs]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": float(self.timestamp),
            "joint_angles": [float(value) for value in self.joint_angles],
            "external_axis_deg": float(self.external_axis_deg),
            "sensor_pose": self.sensor_pose,
            "tracker_markers": int(self.tracker_markers),
            "subs": {key: sub.to_dict() for key, sub in self.subs.items()},
            "total": round(float(self.total), 2),
            "letter": self.letter,
            "word": self.word,
            "tone": self.tone,
            "blocked": bool(self.blocked),
            "alerts": [alert.to_dict() for alert in self.alerts],
            "station_index": int(self.station_index),
            "sequence": int(self.sequence),
        }


# ---------------------------------------------------------------------------
# Dimension scoring
# ---------------------------------------------------------------------------
def _tone_for(score: float, warn: float = 70.0, ok: float = 85.0) -> str:
    if score >= ok:
        return "ok"
    if score >= warn:
        return "warn"
    return "error"


def score_collision(report: Optional[CollisionReport], config: ScoreConfig) -> SubScore:
    """Collision clearance -> 0..100, blocking when a capsule is inside.

    The scale is deliberately three-piece: above ``ok_distance_mm`` the pose is
    simply fine (100), between the two thresholds the margin is being spent
    (60..100), and below ``warn_distance_mm`` the arm is already inside the
    envelope the planner avoids (20..60).  A negative distance -- penetration --
    is 0 and blocks, because no amount of coverage makes a crash acceptable.
    """
    sub = SubScore(
        key="collision",
        label=DIMENSION_LABELS["collision"],
        weight=float(config.weights.get("collision", 0.0)),
    )
    if report is None or not report.available:
        sub.available = False
        sub.tone = "idle"
        sub.score = 0.0
        sub.detail = (report.detail if report is not None else "未运行碰撞检查")
        sub.metrics.append(
            MetricRow("状态", "不可用", sub.detail or "缺少碰撞几何")
        )
        sub.suggestions.append("导入工件或机械臂模型后自动启用碰撞评分")
        return sub

    nearest = report.nearest()
    distance = report.min_distance_mm
    sub.metrics.append(
        MetricRow(
            "碰撞",
            "是" if report.collided else "否",
            "不允许",
            "error" if report.collided else "ok",
        )
    )
    if distance is None or not math.isfinite(float(distance)):
        sub.metrics.append(MetricRow("最小距离", "—", f"≥ {config.collision_ok_mm:.0f} mm", "idle"))
    else:
        sub.metrics.append(
            MetricRow(
                "最小距离",
                f"{float(distance):.1f} mm",
                f"≥ {config.collision_ok_mm:.0f} mm（警告 < {config.collision_warn_mm:.0f}）",
                "error"
                if float(distance) <= 0.0
                else ("warn" if float(distance) < config.collision_ok_mm else "ok"),
            )
        )
    sub.metrics.append(
        MetricRow(
            "安全裕度",
            f"{float(report.safety_margin_mm):.1f} mm",
            "配置值",
            "idle",
        )
    )
    sub.metrics.append(
        MetricRow(
            "碰撞对",
            f"{len(report.pairs)}",
            f"最多列出 {config.collision_pair_limit}",
            "error" if report.collided else "ok",
        )
    )

    if report.collided or (distance is not None and float(distance) <= 0.0):
        sub.score = 0.0
        sub.blocked = True
        sub.tone = "error"
        sub.reasons.append("机械臂（或外部轴）与场景几何相交，该位姿不可执行")
        if nearest is not None:
            sub.reasons.append(
                f"最近处：{nearest.target} / 关节 {nearest.link_index + 1}"
                f"（{nearest.distance_mm:.1f} mm）"
            )
        sub.suggestions.append("抬起该关节或退让外部轴，直到最小距离回到安全裕度以上")
    else:
        span = max(1e-6, config.collision_ok_mm - config.collision_warn_mm)
        current = float(distance) if distance is not None else config.collision_ok_mm * 2.0
        if current >= config.collision_ok_mm:
            sub.score = 100.0
            sub.tone = "ok"
        elif current >= config.collision_warn_mm:
            sub.score = _lerp(60.0, 100.0, (current - config.collision_warn_mm) / span)
            sub.tone = "warn"
            sub.reasons.append(f"安全裕度已消耗：{current:.1f} mm 低于 {config.collision_ok_mm:.0f} mm")
            sub.suggestions.append("让开最近的那个物体，或降低安全裕度需求")
        else:
            sub.score = _lerp(20.0, 60.0, current / max(1e-6, config.collision_warn_mm))
            sub.tone = "error"
            sub.reasons.append(f"已进入危险距离：{current:.1f} mm")
            sub.suggestions.append("立即退让；继续运动会撞上工件或夹具")

    for pair in sorted(report.pairs, key=lambda item: item.distance_mm)[: config.collision_pair_limit]:
        target = "自碰撞" if pair.self_collision else pair.target
        sub.metrics.append(
            MetricRow(
                f"关节 {pair.link_index + 1} ↔ {target}",
                f"{pair.distance_mm:.1f} mm",
                "> 0",
                "error" if pair.distance_mm <= 0.0 else ("warn" if pair.distance_mm < config.collision_warn_mm else "ok"),
            )
        )
    if report.detail:
        sub.detail = report.detail
    return sub


def score_tracker(report: Optional[TrackerReport], config: ScoreConfig) -> SubScore:
    """Correct *and matched* markers over the expected set.

    Not "how many balls are in view": a marker seen by one camera only cannot
    be triangulated, so it does not count.  The score is the matched share of
    the expected markers, with two hard rules on top: below
    ``tracker_min_matched`` the pose cannot be localised at all (blocking), and
    below ``tracker_min_ratio`` the score is capped so a pose that barely
    matches cannot look healthy.
    """
    sub = SubScore(
        key="tracker",
        label=DIMENSION_LABELS["tracker"],
        weight=float(config.weights.get("tracker", 0.0)),
    )
    if report is None or not report.available:
        sub.available = False
        sub.tone = "idle"
        sub.detail = (report.detail if report is not None else "未运行 Tracker 识别")
        sub.metrics.append(MetricRow("状态", "不可用", sub.detail or "缺少标志点"))
        sub.suggestions.append("加载带球笼的机械臂模型后自动启用")
        return sub

    ratio = report.ratio
    sub.metrics.append(MetricRow("期望标志点", f"{report.expected}", "球笼全部靶球", "idle"))
    sub.metrics.append(MetricRow("可见标志点", f"{report.visible}", "进入相机视野", "idle"))
    sub.metrics.append(MetricRow("识别点数", f"{report.detected}", "至少一路相机检出", "idle"))
    sub.metrics.append(
        MetricRow(
            "正确匹配",
            f"{report.matched} / {report.expected}",
            f"≥ {config.tracker_min_matched} 且 ≥ {config.tracker_min_ratio * 100:.0f}%",
            "error" if report.matched < config.tracker_min_matched else ("warn" if ratio < config.tracker_warn_ratio else "ok"),
        )
    )
    sub.metrics.append(
        MetricRow(
            "匹配率",
            f"{ratio * 100:.1f}%",
            f"≥ {config.tracker_min_ratio * 100:.0f}%",
            "warn" if ratio < config.tracker_warn_ratio else "ok",
        )
    )
    sub.metrics.append(
        MetricRow(
            "误匹配",
            f"{report.mismatched}",
            "按 ID 配对，仿真恒为 0",
            "ok" if report.mismatched == 0 else "error",
        )
    )
    sub.metrics.append(
        MetricRow("单目未配对", f"{report.left_only + report.right_only}", "单眼检出无法三角化", "warn" if (report.left_only + report.right_only) else "ok")
    )
    sub.metrics.append(
        MetricRow(
            "最小标志直径",
            f"{report.min_confidence * config.tracker_min_marker_px:.1f} px",
            f"≥ {config.tracker_min_marker_px:.1f} px",
            "warn" if report.min_confidence < 1.0 else "ok",
        )
    )

    sub.score = 100.0 * _clamp01(ratio)
    if report.matched < config.tracker_min_matched:
        sub.score = min(sub.score, 25.0)
        sub.blocked = True
        sub.tone = "error"
        sub.reasons.append(
            f"可见并可配对的标志点只有 {report.matched} 个，低于 N_min = {config.tracker_min_matched}"
        )
        sub.suggestions.append("把球笼转回两台 Tracker 的共同视野，或调整站位避开遮挡")
    elif ratio < config.tracker_min_ratio:
        sub.score = min(sub.score, 55.0)
        sub.tone = "error"
        sub.reasons.append(f"匹配率 {ratio * 100:.0f}% 低于下限 {config.tracker_min_ratio * 100:.0f}%")
        sub.suggestions.append("减少遮挡：让球笼尽量正对两台相机")
    elif ratio < config.tracker_warn_ratio:
        sub.tone = "warn"
        sub.reasons.append(f"匹配率 {ratio * 100:.0f}% 低于建议值 {config.tracker_warn_ratio * 100:.0f}%")
        sub.suggestions.append("转动外部轴换一个球笼朝向，可显著增加共同可见点")
    else:
        sub.tone = "ok"

    for reason, count in sorted(report.reasons.items(), key=lambda item: -item[1])[:4]:
        sub.metrics.append(MetricRow(f"未匹配：{reason}", f"{count}", "", "warn"))
    if report.detail:
        sub.detail = report.detail
    return sub


def score_coverage(report: Optional[CoverageReport], config: ScoreConfig) -> SubScore:
    """Effective coverage against the operator's target coverage.

    Effective means the kernel's own verdict *and* the occlusion pass: a point
    that passes the FOV/DOF/incidence box but sits behind the workpiece is not
    covered.  The score reaches 100 exactly at the target, so raising the
    target tightens the readout instead of rescaling it.
    """
    sub = SubScore(
        key="coverage",
        label=DIMENSION_LABELS["coverage"],
        weight=float(config.weights.get("coverage", 0.0)),
    )
    if report is None or not report.available:
        sub.available = False
        sub.tone = "idle"
        sub.detail = (report.detail if report is not None else "未评估覆盖")
        sub.metrics.append(MetricRow("状态", "不可用", sub.detail or "缺少工件或传感器"))
        sub.suggestions.append("导入工件并载入传感器配置后自动启用")
        return sub

    target = float(report.target or config.coverage_target)
    target = max(1e-6, min(1.0, target))
    ratio = _clamp01(float(report.ratio))
    sub.metrics.append(MetricRow("待测采样", f"{report.total}", "工件表面采样点", "idle"))
    sub.metrics.append(
        MetricRow(
            "有效覆盖",
            f"{report.covered}",
            "视场 + 景深 + 入射角 + 遮挡 全通过",
            "ok" if ratio >= target else "warn",
        )
    )
    sub.metrics.append(
        MetricRow(
            "有效覆盖率",
            f"{ratio * 100:.1f}%",
            f"目标 {target * 100:.0f}%",
            "ok" if ratio >= target else ("warn" if ratio >= config.coverage_warn * target else "error"),
        )
    )
    if report.overlap_ratio:
        sub.metrics.append(
            MetricRow(
                "重叠率",
                f"{report.overlap_ratio * 100:.0f}%",
                f"≤ {config.coverage_max_overlap * 100:.0f}%",
                "warn" if report.overlap_ratio > config.coverage_max_overlap else "ok",
            )
        )
    bucket_labels = {
        "fov": "超视场",
        "dof": "超景深",
        "incidence": "倾斜过大",
        "occluded": "被遮挡",
        "quality": "成像质量不足",
    }
    for key, label in bucket_labels.items():
        count = int(report.buckets.get(key, 0))
        if count:
            sub.metrics.append(
                MetricRow(f"无效：{label}", f"{count}", "", "warn" if key != "occluded" else "error")
            )

    sub.score = 100.0 * _clamp01(ratio / target)
    if report.overlap_ratio > config.coverage_max_overlap:
        sub.score = max(0.0, sub.score - config.coverage_overlap_penalty)
        sub.reasons.append(
            f"重叠率 {report.overlap_ratio * 100:.0f}% 偏高，重复扫描浪费节拍"
        )
    # The dominant rejection bucket picks the advice in *both* miss branches:
    # "补一个站位" is the right move for a hole in the field and the wrong one
    # for a shadowed feature, and the operator cannot tell which they have from
    # a percentage alone.
    positive = {
        key: int(value) for key, value in report.buckets.items() if int(value) > 0
    }
    dominant = (
        max(positive.items(), key=lambda item: item[1])[0]
        if positive
        else ""
    )
    advice = {
        "occluded": "遮挡是主因：转动外部轴换一个入射方向，而不是继续加大视场",
        "incidence": "入射角是主因：让扫描头正对表面法向",
        "dof": "景深是主因：把扫描头移到工作距离附近",
        "fov": "视场是主因：退远一点让特征进入视场",
        "quality": "成像质量是主因：降低环境光或缩短曝光，避开高反光区域",
    }.get(dominant)
    if ratio >= target:
        sub.tone = "ok"
    elif ratio >= config.coverage_warn * target:
        sub.tone = "warn"
        sub.reasons.append(f"有效覆盖率 {ratio * 100:.1f}% 未达目标 {target * 100:.0f}%")
        sub.suggestions.append("补一个站位，或把扫描头向未覆盖区域偏转 10–20°")
        if advice:
            sub.suggestions.append(advice)
    else:
        sub.tone = "error"
        sub.reasons.append(f"有效覆盖率 {ratio * 100:.1f}% 明显不足")
        sub.suggestions.append(advice or "后退到工作距离中位并正对工件表面")
    if report.detail:
        sub.detail = report.detail
    return sub


def score_continuity(
    report: Optional[ContinuityReport], config: ScoreConfig
) -> SubScore:
    """Smoothness of the pose series, as five normalised penalties.

    Each term is a clamp01 shortfall, so no single metric can dominate: a jump
    is weighted 0.40, speed 0.25, acceleration 0.15, singularity 0.10 and joint
    limit proximity 0.10.  A jump above ``max_jump_deg`` saturates its term but
    does not block -- the operator may well be inspecting a bad segment.
    """
    sub = SubScore(
        key="continuity",
        label=DIMENSION_LABELS["continuity"],
        weight=float(config.weights.get("continuity", 0.0)),
    )
    if report is None or not report.available:
        sub.available = False
        sub.tone = "idle"
        sub.detail = (report.detail if report is not None else "未采集位姿序列")
        sub.metrics.append(MetricRow("状态", "不可用", sub.detail or "尚无位姿变化"))
        sub.suggestions.append("拖动关节或播放轨迹后自动评估")
        return sub

    span = max(1e-6, config.max_jump_deg - config.soft_jump_deg)
    jump_term = _clamp01((report.max_jump_deg - config.soft_jump_deg) / span)
    speed_term = _clamp01(report.max_speed_deg_s / max(1e-6, config.max_speed_deg_s))
    accel_term = _clamp01(report.max_accel_deg_s2 / max(1e-6, config.max_accel_deg_s2))
    singular_term = 0.0
    if report.min_singular_ratio is not None:
        singular_term = _clamp01(
            (config.min_singular_ratio - report.min_singular_ratio)
            / max(1e-6, config.min_singular_ratio)
        )
    limit_term = _clamp01(
        (report.limit_fraction - config.limit_warn_fraction)
        / max(1e-6, 1.0 - config.limit_warn_fraction)
    )
    penalty = (
        config.jump_weight * jump_term
        + config.speed_weight * speed_term
        + config.accel_weight * accel_term
        + config.singular_weight * singular_term
        + config.limit_weight * limit_term
    )
    sub.score = 100.0 * (1.0 - _clamp01(penalty))
    sub.tone = _tone_for(sub.score)

    sub.metrics.append(MetricRow("采样段", f"{max(0, report.samples - 1)}", "相邻位姿对", "idle"))
    sub.metrics.append(
        MetricRow(
            "最大跳变",
            f"{report.max_jump_deg:.1f}°",
            f"≤ {config.max_jump_deg:.0f}°（软阈 {config.soft_jump_deg:.0f}°）",
            "error" if report.max_jump_deg > config.max_jump_deg else ("warn" if report.max_jump_deg > config.soft_jump_deg else "ok"),
        )
    )
    if report.max_jump_index >= 0:
        sub.metrics.append(
            MetricRow(
                "跳变位置",
                f"第 {report.max_jump_index + 1} 段 · 关节 {report.max_jump_joint + 1}",
                "定位到该段",
                "warn",
            )
        )
    sub.metrics.append(
        MetricRow(
            "最大角速度",
            f"{report.max_speed_deg_s:.0f} °/s",
            f"≤ {config.max_speed_deg_s:.0f} °/s",
            "warn" if report.max_speed_deg_s > config.max_speed_deg_s else "ok",
        )
    )
    sub.metrics.append(
        MetricRow(
            "最大角加速度",
            f"{report.max_accel_deg_s2:.0f} °/s²",
            f"≤ {config.max_accel_deg_s2:.0f} °/s²",
            "warn" if report.max_accel_deg_s2 > config.max_accel_deg_s2 else "ok",
        )
    )
    if report.min_singular_ratio is not None:
        sub.metrics.append(
            MetricRow(
                "奇异值比",
                f"{report.min_singular_ratio:.3f}",
                f"≥ {config.min_singular_ratio:.3f}",
                "warn" if report.min_singular_ratio < config.min_singular_ratio else "ok",
            )
        )
    sub.metrics.append(
        MetricRow(
            "限位接近度",
            f"{report.limit_fraction * 100:.0f}%",
            f"≤ {config.limit_warn_fraction * 100:.0f}%",
            "warn" if report.limit_fraction > config.limit_warn_fraction else "ok",
        )
    )

    if report.max_jump_deg > config.max_jump_deg:
        sub.reasons.append(
            f"第 {report.max_jump_index + 1} 段关节 {report.max_jump_joint + 1} 跳变 {report.max_jump_deg:.1f}°，超过 {config.max_jump_deg:.0f}°"
        )
        sub.suggestions.append("在该段插入中间点或改用平滑过渡，避免来回跳变")
    elif report.max_jump_deg > config.soft_jump_deg:
        sub.reasons.append(f"存在 {report.max_jump_deg:.1f}° 的较大跳变（软阈 {config.soft_jump_deg:.0f}°）")
        sub.suggestions.append("可接受，但建议补一个中间位姿让回放更连贯")
    if report.max_speed_deg_s > config.max_speed_deg_s:
        sub.reasons.append(f"角速度 {report.max_speed_deg_s:.0f} °/s 超过 {config.max_speed_deg_s:.0f} °/s")
        sub.suggestions.append("降低时间律速度或加密站点")
    if singular_term > 0.0:
        sub.reasons.append(f"接近奇异位形（奇异值比 {report.min_singular_ratio:.3f}）")
        sub.suggestions.append("让腕部偏离轴对齐姿态，奇异点附近关节速度会急剧放大")
    if limit_term > 0.0:
        sub.reasons.append(
            f"关节 {report.limit_joint + 1} 已用掉 {report.limit_fraction * 100:.0f}% 行程"
        )
        sub.suggestions.append("预留 10% 行程，避免标定误差把关节顶到硬限位")
    if report.jumps:
        for jump in report.jumps[:3]:
            sub.metrics.append(
                MetricRow(
                    f"跳变段 {jump.index + 1}",
                    f"{jump.jump_deg:.1f}° · 关节 {jump.joint + 1}",
                    "",
                    "error" if jump.jump_deg > config.max_jump_deg else "warn",
                )
            )
    if report.detail:
        sub.detail = report.detail
    return sub


def score_smoothness(
    report: Optional[SmoothnessReport], config: ScoreConfig
) -> SubScore:
    """Posture quality of one pose, as three normalised penalties.

    No history is consulted: this dimension answers "is this a comfortable
    place for the arm to stand", which a still frame can answer on its own.

    * **dexterity** -- how far ``sigma_min / sigma_max`` sits below the
      threshold: near a singularity the wrist must spin to move the tool at
      all, so the pose is numerically smooth but mechanically cramped.
    * **comfort** -- how far the posture sits below ``comfort_target``; the
      fraction of travel each joint has left its mid-range is the same
      definition :mod:`inspect_studio.target_pose_sampler` biases with, so a
      pose the planner prefers cannot score badly here and vice versa.
    * **limit** -- how much of its travel the worst joint has already spent
      beyond ``limit_warn_fraction``: the last 10 % is where a calibration
      error puts the arm against a hard stop.

    When the Jacobian could not be evaluated at all (no forward kinematics)
    the dexterity weight is redistributed over the other two terms instead of
    being counted as a zero penalty -- "not measured" must not read as
    "perfect".  Nothing here blocks: a cramped pose is a warning, not a crash.
    """
    sub = SubScore(
        key="smoothness",
        label=DIMENSION_LABELS["smoothness"],
        weight=float(config.weights.get("smoothness", 0.0)),
    )
    if report is None or not report.available:
        sub.available = False
        sub.tone = "idle"
        sub.score = 0.0
        sub.detail = (report.detail if report is not None else "未评估姿态平顺度")
        sub.metrics.append(MetricRow("状态", "不可用", sub.detail or "没有关节角"))
        sub.suggestions.append("拖动关节或切到有解的位姿后自动评估")
        return sub

    min_ratio = max(1e-6, float(config.smoothness_min_singular_ratio))
    comfort_target = max(1e-6, min(1.0, float(config.smoothness_comfort_target)))
    limit_warn = max(1e-6, min(1.0, float(config.smoothness_limit_warn_fraction)))
    comfort = _clamp01(float(report.comfort))
    limit_fraction = _clamp01(float(report.limit_fraction))
    singular = report.singular_ratio
    has_dexterity = singular is not None and math.isfinite(float(singular))

    dexterity_term = (
        _clamp01((min_ratio - float(singular)) / min_ratio) if has_dexterity else 0.0
    )
    comfort_term = _clamp01((comfort_target - comfort) / comfort_target)
    limit_term = _clamp01((limit_fraction - limit_warn) / max(1e-6, 1.0 - limit_warn))

    dexterity_weight = float(config.smoothness_dexterity_weight)
    comfort_weight = float(config.smoothness_comfort_weight)
    limit_weight = float(config.smoothness_limit_weight)
    if not has_dexterity:
        # Redistribute the unmeasurable term over the two that *were* measured,
        # in proportion to their configured share.
        rest = comfort_weight + limit_weight
        if rest > 1e-9:
            comfort_weight = comfort_weight / rest
            limit_weight = limit_weight / rest
        else:  # pragma: no cover - only reachable from a degenerate config
            comfort_weight = limit_weight = 0.5
        dexterity_weight = 0.0

    penalty = (
        dexterity_weight * dexterity_term
        + comfort_weight * comfort_term
        + limit_weight * limit_term
    )
    sub.score = 100.0 * (1.0 - _clamp01(penalty))
    sub.tone = _tone_for(sub.score)

    if has_dexterity:
        sub.metrics.append(
            MetricRow(
                "奇异值比",
                f"{float(singular):.3f}",
                f"≥ {min_ratio:.3f}",
                "warn" if float(singular) < min_ratio else "ok",
            )
        )
    else:
        sub.metrics.append(
            MetricRow("奇异值比", "—", f"≥ {min_ratio:.3f}", "idle")
        )
    sub.metrics.append(
        MetricRow(
            "姿态舒适度",
            f"{comfort * 100:.0f}%",
            f"≥ {comfort_target * 100:.0f}%",
            "warn" if comfort < comfort_target else "ok",
        )
    )
    sub.metrics.append(
        MetricRow(
            "限位接近度",
            f"{limit_fraction * 100:.0f}%",
            f"≤ {limit_warn * 100:.0f}%",
            "warn" if limit_fraction > limit_warn else "ok",
        )
    )
    if not has_dexterity:
        sub.metrics.append(
            MetricRow(
                "评分构成",
                f"舒适 {comfort_weight * 100:.0f}% / 限位 {limit_weight * 100:.0f}%",
                "奇异值比无法计算，权重已摊分",
                "idle",
            )
        )

    if comfort_term > 0.0:
        sub.reasons.append(
            f"姿态偏折（舒适度 {comfort * 100:.0f}%，低于 {comfort_target * 100:.0f}%）"
        )
        sub.suggestions.append("让各关节回到行程中段，避免把腕部/肘部拧到限位附近")
    if dexterity_term > 0.0:
        sub.reasons.append(f"接近奇异位形（奇异值比 {float(singular):.3f}）")
        sub.suggestions.append("让腕部偏离轴对齐姿态，奇异点附近关节速度会急剧放大")
    if limit_term > 0.0:
        joint = int(report.limit_joint)
        where = f"关节 {joint + 1}" if joint >= 0 else "某关节"
        sub.reasons.append(
            f"{where} 已用掉 {limit_fraction * 100:.0f}% 行程"
        )
        sub.suggestions.append("预留 10% 行程，避免标定误差把关节顶到硬限位")
    if report.detail:
        sub.detail = report.detail
    return sub


# ---------------------------------------------------------------------------
# Combination
# ---------------------------------------------------------------------------
def grade_for(total: float) -> Tuple[str, str]:
    """Letter and Chinese word for a 0..100 total."""
    value = float(total)
    for minimum, letter, word in GRADES:
        if value >= minimum:
            return letter, word
    return GRADES[-1][1], GRADES[-1][2]


def _alerts_for(subs: Sequence[SubScore], blocked: bool) -> List[Alert]:
    """Turns the sub-scores' blocking / warning state into locatable alerts."""
    alerts: List[Alert] = []
    for sub in subs:
        if not sub.available:
            alerts.append(
                Alert(
                    severity="info",
                    code=f"{sub.key}_unavailable",
                    title=f"{sub.label}：不可用",
                    detail=sub.detail,
                    dimension=sub.key,
                    locate={"kind": "tab"},
                )
            )
            continue
        severity = "error" if (sub.blocked or sub.score < 55.0) else ("warn" if sub.score < 80.0 else "")
        if not severity:
            continue
        reason = sub.reasons[0] if sub.reasons else sub.label
        suggestion = sub.suggestions[0] if sub.suggestions else ""
        locate: Dict[str, Any] = {"kind": "tab"}
        if sub.key == "collision":
            nearest = None
            for row in sub.metrics:
                if row.label.startswith("关节 ") and "↔" in row.label:
                    nearest = row
                    break
            locate = {"kind": "collision", "label": nearest.label if nearest is not None else ""}
        elif sub.key == "tracker":
            locate = {"kind": "marker"}
        elif sub.key == "coverage":
            locate = {"kind": "feature"}
        elif sub.key == "smoothness":
            # A SubScore carries no joint index, so the alert points at the arm's
            # first joint rather than guessing one from a formatted metric row.
            locate = {"kind": "joint", "index": 0}
        elif sub.key == "continuity":
            locate = {"kind": "segment", "index": 0}
        alerts.append(
            Alert(
                severity=severity,
                code=f"{sub.key}_{'blocked' if sub.blocked else 'low'}",
                title=f"{sub.label}：{reason}",
                detail=suggestion,
                dimension=sub.key,
                locate=locate,
            )
        )
    if blocked:
        alerts.append(
            Alert(
                severity="error",
                code="total_blocked",
                title="总分被封顶：存在阻断项",
                detail="先解除红色阻断（碰撞 / Tracker 无法定位），其余分项才具有参考意义",
                dimension="",
                locate={"kind": "tab"},
            )
        )
    alerts.sort(key=lambda alert: alert.sort_key())
    return alerts


def combine(
    subs: Iterable[SubScore],
    config: ScoreConfig,
    *,
    timestamp: float = 0.0,
    joint_angles: Sequence[float] = (),
    external_axis_deg: float = 0.0,
    sensor_pose: Optional[Sequence[Sequence[float]]] = None,
    tracker_markers: int = 0,
    station_index: int = -1,
    sequence: int = 0,
) -> PoseStateSnapshot:
    """Weighted total, grade and alerts from the five sub-scores.

    Unavailable dimensions do not silently contribute zero *weight*: their
    weight is redistributed over the available ones, and each of them raises an
    ``info`` alert so the panel says "not measured" instead of "scored 0".  If
    nothing is available the total is 0 and the grade is the floor -- a score
    that was never computed must not look like a good one.
    """
    ordered = {sub.key: sub for sub in subs}
    available = [ordered[key] for key in DIMENSIONS if key in ordered and ordered[key].available]
    weight_sum = sum(float(sub.weight) for sub in available)
    if available and weight_sum > 0.0:
        total = sum(float(sub.score) * float(sub.weight) for sub in available) / weight_sum
    else:
        total = 0.0
    blocked = any(sub.blocked for sub in available)
    if blocked:
        total = min(total, float(config.blocked_total_cap))
    total = max(0.0, min(100.0, total))
    letter, word = grade_for(total)
    if blocked:
        letter, word = "D", "不合格"
    if not available:
        tone = "idle"
    elif blocked or total < 70.0:
        tone = "error"
    elif total < 85.0:
        tone = "warn"
    else:
        tone = "ok"
    return PoseStateSnapshot(
        timestamp=float(timestamp),
        joint_angles=[float(value) for value in joint_angles],
        external_axis_deg=float(external_axis_deg),
        sensor_pose=(
            [[float(value) for value in row] for row in sensor_pose]
            if sensor_pose is not None
            else None
        ),
        tracker_markers=int(tracker_markers),
        subs=ordered,
        total=total,
        letter=letter,
        word=word,
        tone=tone,
        blocked=blocked,
        alerts=_alerts_for([ordered[key] for key in DIMENSIONS if key in ordered], blocked),
        station_index=int(station_index),
        sequence=int(sequence),
    )


# ---------------------------------------------------------------------------
# History (timeline heatmap source)
# ---------------------------------------------------------------------------
@dataclass
class ScoreHistory:
    """Fixed-length ring of per-station totals for the timeline heatmap.

    Two writers feed it: playback (one entry per station, replaced in place as
    the plan is re-scored) and manual jogs (one entry per settled pose).  It is
    a ring so a long teaching session cannot grow without bound, and replacing
    by *key* rather than appending is what stops a re-score from drawing the
    same station twice.
    """

    capacity: int = 64
    keys: List[int] = field(default_factory=list)
    totals: List[float] = field(default_factory=list)
    #: ``None`` marks a dimension that was not measured for this cell, so the
    #: heat map can paint it muted instead of misreading "no data" as zero.
    subs: List[Dict[str, Optional[float]]] = field(default_factory=list)

    def clear(self) -> None:
        self.keys.clear()
        self.totals.clear()
        self.subs.clear()

    def put(
        self, key: int, total: float, subs: Mapping[str, Optional[float]]
    ) -> None:
        key = int(key)
        entry_subs: Dict[str, Optional[float]] = {}
        for dim in DIMENSIONS:
            value = subs.get(dim)
            entry_subs[dim] = None if value is None else float(value)
        if key in self.keys:
            index = self.keys.index(key)
            self.totals[index] = float(total)
            self.subs[index] = entry_subs
            return
        self.keys.append(key)
        self.totals.append(float(total))
        self.subs.append(entry_subs)
        overflow = len(self.keys) - max(1, int(self.capacity))
        if overflow > 0:
            del self.keys[:overflow]
            del self.totals[:overflow]
            del self.subs[:overflow]

    def get(self, key: int) -> Optional[float]:
        try:
            return self.totals[self.keys.index(int(key))]
        except ValueError:
            return None

    def frame_at(self, index: int) -> Optional[Tuple[int, float]]:
        if 0 <= index < len(self.keys):
            return self.keys[index], self.totals[index]
        return None

    @property
    def size(self) -> int:
        return len(self.keys)

    @property
    def worst_key(self) -> Optional[int]:
        if not self.totals:
            return None
        return self.keys[min(range(len(self.totals)), key=lambda i: self.totals[i])]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "keys": list(self.keys),
            "totals": [round(value, 2) for value in self.totals],
            "subs": [dict(item) for item in self.subs],
        }
