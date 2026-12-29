# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit per-probe scan verdicts ("scan-undecidable" coverage states).

Inspired by JunctionAgent (arXiv:2612.40423): a scan either *decides* a
surface region or it does not.  Treating every non-measurable sample as a
generic "uncovered" hole hides the important difference between

``covered``
    at least one selected view measures the probe;
``uncovered``
    some candidate view *could* measure it, but the plan did not select one
    (a budget / ordering decision, fixable by planning);
``undecidable``
    **no** candidate view can measure it at all -- grazing incidence, deep
    occlusion, outside the working volume or outside every reachable station.
    No amount of station re-ordering fixes this; the surface patch is a
    measurement blind spot that the report must surface explicitly instead of
    silently interpolating coverage across it.

The module is pure NumPy and deterministic so both the viewpoint planner and
tests can consume the same three-state classification.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

__all__ = [
    "VERDICT_COVERED",
    "VERDICT_UNDECIDABLE",
    "VERDICT_UNCOVERED",
    "VERDICT_NAMES",
    "classify_scan_verdicts",
    "verdict_histogram",
]

VERDICT_COVERED = 0
VERDICT_UNDECIDABLE = 1
VERDICT_UNCOVERED = 2

VERDICT_NAMES: Dict[int, str] = {
    VERDICT_COVERED: "covered",
    VERDICT_UNDECIDABLE: "undecidable",
    VERDICT_UNCOVERED: "uncovered",
}


def _as_matrix(visibility: Any) -> np.ndarray:
    matrix = np.asarray(visibility, dtype=bool)
    if matrix.ndim != 2:
        raise ValueError(
            f"visibility must be a 2-D (views x probes) matrix, got shape {matrix.shape}"
        )
    return matrix


def classify_scan_verdicts(
    visibility: Any,
    selected: Optional[Sequence[int]] = None,
) -> tuple[np.ndarray, Dict[str, Any]]:
    """Classifies every probe as covered / uncovered / undecidable.

    Args:
        visibility: Boolean ``(views, probes)`` matrix; ``True`` means that the
            view can measure that probe (the probe is in the cone and visible).
        selected: Indices of views actually used by the plan.  ``None`` treats
            every view as selected (i.e. the full candidate pool is used, so
            anything still invisible is structurally undecidable).

    Returns:
        ``(codes, summary)`` where ``codes`` is a ``uint8`` array of length
        ``probes`` holding :data:`VERDICT_COVERED`, :data:`VERDICT_UNDECIDABLE`
        or :data:`VERDICT_UNCOVERED`, and ``summary`` holds deterministic
        counts and fractions.
    """
    matrix = _as_matrix(visibility)
    view_count, probe_count = matrix.shape
    chosen: np.ndarray
    if selected is None:
        chosen = np.arange(view_count, dtype=int)
    else:
        unique = sorted(
            {
                int(index)
                for index in selected
                if 0 <= int(index) < view_count
            }
        )
        chosen = np.asarray(unique, dtype=int)

    if probe_count == 0:
        codes = np.zeros(0, dtype=np.uint8)
    else:
        coverable = matrix.any(axis=0) if view_count > 0 else np.zeros(probe_count, dtype=bool)
        measured = (
            matrix[chosen].any(axis=0)
            if len(chosen) > 0
            else np.zeros(probe_count, dtype=bool)
        )
        codes = np.where(
            measured,
            VERDICT_COVERED,
            np.where(coverable, VERDICT_UNCOVERED, VERDICT_UNDECIDABLE),
        ).astype(np.uint8)

    summary = verdict_histogram(codes)
    summary["views"] = int(view_count)
    summary["selected_views"] = int(len(chosen))
    summary["probes"] = int(probe_count)
    summary["covered_fraction"] = (
        float(summary["covered"]) / float(probe_count) if probe_count else 0.0
    )
    summary["undecidable_fraction"] = (
        float(summary["undecidable"]) / float(probe_count) if probe_count else 0.0
    )
    return codes, summary


def verdict_histogram(codes: Any) -> Dict[str, Any]:
    """Counts each verdict code (missing buckets count as zero)."""
    values = np.asarray(codes, dtype=np.uint8).reshape(-1)
    return {
        "covered": int(np.count_nonzero(values == VERDICT_COVERED)),
        "uncovered": int(np.count_nonzero(values == VERDICT_UNCOVERED)),
        "undecidable": int(np.count_nonzero(values == VERDICT_UNDECIDABLE)),
    }
