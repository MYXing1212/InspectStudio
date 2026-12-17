# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measurement-dropout model and effective (not merely geometric) coverage.

The kernel answers "is this point geometrically measurable?" through
``SensorModel.is_measurable``.  On a real fringe-projection cell that is only
half the story: a point inside the frustum and within the incidence limit can
still produce no usable depth when the surface is dark, glossy or too far
away.  This module maps the three observable features -- standoff distance,
projection incidence and normalised image intensity -- onto the probability
that a depth sample actually survives.

The idea comes from the sensor-return adapter in arXiv:2611.13229
(CoRL 2026 Workshop): filter points predicted to have measurement dropout
before scoring a view.  That paper's code is not public, so the algorithm here
is an independent, deterministic logistic model (NumPy only); no code was
copied.  Nothing in the C++ kernel is modified -- this is an opt-in post
processing layer, and the geometric coverage remains the authoritative
planning verdict.

The model is deliberately small (four parameters) so it can be fitted from a
few dozen real scans and serialised into a report without a training stack.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "MeasurementSample",
    "DropoutModel",
    "FitResult",
    "DEFAULT_REFERENCE_DISTANCE_MM",
    "default_model",
    "fit_dropout_model",
    "effective_coverage",
]


DEFAULT_REFERENCE_DISTANCE_MM = 490.0


@dataclass(frozen=True)
class MeasurementSample:
    """One observed point: geometric features plus the actual depth verdict."""

    distance_mm: float
    incidence_deg: float
    intensity: float
    valid: bool
    area_mm2: float = 1.0

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any], index: int = 0) -> "MeasurementSample":
        def number(key: str, aliases: Sequence[str]) -> float:
            for name in (key, *aliases):
                if name in payload:
                    value = float(payload[name])
                    if not math.isfinite(value):
                        raise ValueError(f"sample {index}.{name} is not finite")
                    return value
            raise ValueError(f"sample {index} is missing {key}")

        distance = number("distance_mm", ("depth_mm", "standoff_mm"))
        incidence = number("incidence_deg", ("incidence", "angle_deg"))
        intensity = number("intensity", ("grey", "modulation"))
        if distance <= 0.0:
            raise ValueError(f"sample {index}.distance_mm must be positive")
        if not -180.0 <= incidence <= 180.0:
            raise ValueError(f"sample {index}.incidence_deg out of range")
        if not 0.0 <= intensity <= 1.0:
            raise ValueError(f"sample {index}.intensity must be in [0, 1]")
        area = float(payload.get("area_mm2", 1.0))
        if not math.isfinite(area) or area < 0.0:
            raise ValueError(f"sample {index}.area_mm2 must be finite and non-negative")
        verdict = payload.get("valid", payload.get("has_depth"))
        if verdict is None:
            raise ValueError(f"sample {index} is missing valid / has_depth")
        if isinstance(verdict, bool):
            valid = verdict
        elif isinstance(verdict, int) and verdict in (0, 1):
            valid = bool(verdict)
        else:
            # "false" is truthy in Python; silently reading it as valid flipped
            # every failed observation to a valid one.
            raise ValueError(
                f"sample {index}.valid must be a boolean (true/false), got {verdict!r}"
            )
        return cls(distance, incidence, intensity, valid, area)


def _features(
    distance_mm: Any,
    incidence_deg: Any,
    intensity: Any,
    reference_mm: float,
) -> np.ndarray:
    distances = np.asarray(distance_mm, dtype=float)
    incidence = np.asarray(incidence_deg, dtype=float)
    strengths = np.asarray(intensity, dtype=float)
    distance_term = distances / float(reference_mm) - 1.0
    incidence_term = np.abs(incidence) / 90.0
    intensity_term = strengths - 0.5
    return np.stack([np.ones_like(distance_term), distance_term,
                     incidence_term, intensity_term], axis=-1)


def _sigmoid(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(value, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


@dataclass(frozen=True)
class DropoutModel:
    """Four-parameter logistic model; probabilities are in ``[0, 1]``."""

    weights: np.ndarray
    reference_distance_mm: float = DEFAULT_REFERENCE_DISTANCE_MM

    def __post_init__(self) -> None:
        weights = np.asarray(self.weights, dtype=float).reshape(4)
        if not np.all(np.isfinite(weights)):
            raise ValueError("dropout model weights must be finite")
        object.__setattr__(self, "weights", weights)
        if not math.isfinite(self.reference_distance_mm) or self.reference_distance_mm <= 0.0:
            raise ValueError("reference_distance_mm must be positive and finite")

    def probability(
        self, distance_mm: Any, incidence_deg: Any, intensity: Any
    ) -> np.ndarray:
        """Returns ``P(usable depth)`` for the supplied features."""
        design = _features(distance_mm, incidence_deg, intensity,
                           self.reference_distance_mm)
        return _sigmoid(np.tensordot(design, self.weights, axes=([-1], [0])))

    def to_payload(self) -> Dict[str, Any]:
        keys = ("bias", "distance", "incidence", "intensity")
        return {
            "weights": {key: float(value) for key, value in zip(keys, self.weights)},
            "reference_distance_mm": self.reference_distance_mm,
            "kind": "logistic_sensor_return_adapter",
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "DropoutModel":
        weights = payload.get("weights")
        if isinstance(weights, Mapping):
            keys = ("bias", "distance", "incidence", "intensity")
            vector = [float(weights[key]) for key in keys]
        else:
            vector = list(weights or [])
        return cls(vector, float(payload.get(
            "reference_distance_mm", DEFAULT_REFERENCE_DISTANCE_MM)))


@dataclass(frozen=True)
class FitResult:
    model: DropoutModel
    samples: int
    valid_samples: int
    log_loss: float
    iterations: int

    def to_payload(self) -> Dict[str, Any]:
        return {
            "model": self.model.to_payload(),
            "samples": self.samples,
            "valid_samples": self.valid_samples,
            "log_loss": self.log_loss,
            "iterations": self.iterations,
        }


def default_model() -> DropoutModel:
    """Conservative prior used when no real dropout observations exist.

    At the reference standoff, normal incidence and mid-grey intensity the
    survival probability is ~0.9.  It falls with distance and incidence and
    rises with intensity.  Callers must mark it as an assumption in reports.
    """
    return DropoutModel(np.array([2.0, -1.2, -2.4, 1.6]))


def fit_dropout_model(
    samples: Sequence[MeasurementSample],
    reference_distance_mm: float = DEFAULT_REFERENCE_DISTANCE_MM,
    learning_rate: float = 0.35,
    iterations: int = 900,
    regularisation: float = 1e-3,
) -> FitResult:
    """Deterministic full-batch logistic regression (no sklearn dependency).

    Weights are initialised from :func:`default_model`, so even a small sample
    set stays in a physically plausible region instead of overfitting.
    """
    if len(samples) < 4:
        raise ValueError("fitting a dropout model needs at least 4 samples")
    distances = np.array([s.distance_mm for s in samples], dtype=float)
    incidence = np.array([s.incidence_deg for s in samples], dtype=float)
    strengths = np.array([s.intensity for s in samples], dtype=float)
    labels = np.array([1.0 if s.valid else 0.0 for s in samples], dtype=float)
    if np.all(labels == labels[0]):
        raise ValueError("dropout fit needs both valid and invalid samples")
    design = _features(distances, incidence, strengths, reference_distance_mm)
    weights = default_model().weights.copy()
    area = np.array([s.area_mm2 for s in samples], dtype=float)
    area = area / max(float(np.sum(area)), 1e-12)
    for step in range(int(iterations)):
        probability = _sigmoid(design @ weights)
        residual = area * (probability - labels)
        gradient = design.T @ residual + regularisation * np.concatenate(
            ([0.0], weights[1:])
        )
        weights -= float(learning_rate) * gradient
        if not np.all(np.isfinite(weights)):
            raise ValueError("dropout fit diverged; reduce learning_rate")
    probability = np.clip(_sigmoid(design @ weights), 1e-12, 1.0 - 1e-12)
    log_loss = -float(np.sum(area * (labels * np.log(probability)
                                    + (1.0 - labels) * np.log(1.0 - probability))))
    return FitResult(
        DropoutModel(weights, reference_distance_mm),
        len(samples),
        int(np.sum(labels > 0.5)),
        log_loss,
        int(iterations),
    )


def effective_coverage(
    model: DropoutModel,
    distances_mm: Any,
    incidence_deg: Any,
    intensities: Any,
    area_weights: Any,
) -> Dict[str, Any]:
    """Area-weighted geometric and effective coverage plus a dropout breakdown.

    ``area_weights`` normally comes from the coverage evaluator's triangle
    areas; geometric coverage is the fraction of those areas whose sensor
    predicate passed, while effective coverage discounts each of them by
    ``P(usable depth)``.  The inputs must already be the geometrically
    measurable subset.
    """
    areas = np.asarray(area_weights, dtype=float)
    if areas.ndim != 1 or not np.all(np.isfinite(areas)) or np.any(areas < 0.0):
        raise ValueError("area_weights must be a finite, non-negative 1-D array")
    total = float(np.sum(areas))
    if total <= 0.0:
        raise ValueError("area_weights must contain at least one positive area")
    probability = np.asarray(model.probability(distances_mm, incidence_deg,
                                               intensities), dtype=float).reshape(-1)
    if probability.shape != areas.shape:
        raise ValueError("feature arrays and area_weights must have equal length")
    if not np.all(np.isfinite(probability)):
        raise ValueError("dropout model produced non-finite probabilities")
    effective = float(np.sum(areas * probability) / total)
    return {
        "effective_coverage": effective,
        "geometric_coverage": 1.0,
        "mean_dropout_probability": 1.0 - effective,
        "weighted_area_mm2": total,
        "effective_area_mm2": float(np.sum(areas * probability)),
        "model_source": "user",
    }


def samples_from_payload(payload: Any) -> List[MeasurementSample]:
    """Reads either a bare list or ``{\"samples\": [...]}``."""
    if isinstance(payload, Mapping):
        entries = payload.get("samples")
    else:
        entries = payload
    if not isinstance(entries, list):
        raise ValueError("measurement quality input must contain a samples array")
    return [MeasurementSample.from_payload(item, i) for i, item in enumerate(entries)]
