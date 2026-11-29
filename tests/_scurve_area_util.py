# Copyright (c) 2026 InspectStudio Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared numeric-integral probe for the S-curve travel-conservation test.

Kept in a non-test module (underscore prefix, not collected by pytest) so the
main T14 time-law test file stays under the 300-line gate.
"""
from __future__ import annotations


def scurve_profile_area(motion, steps=20000):
    """Integral of the full symmetric 7-segment v(t) rebuilt from published fields.

    Semantics (design/08 v1.1 §B.4): t_accel_s = 2*tJ + tA is the complete accel
    ramp (jerk-up + constant-accel + jerk-down); the decel ramp mirrors it;
    t_total_s = 2*t_accel_s + t_cruise_s.
    """
    vpk, apk, jpk = (motion["v_peak_rad_s"], motion["a_peak_rad_s2"],
                     motion["jerk_peak_rad_s3"])
    t_acc, t_cru = motion["t_accel_s"], motion["t_cruise_s"]
    if vpk <= 0.0 or apk <= 0.0 or jpk <= 0.0:
        return 0.0
    tj = apk / jpk  # a_peak == j_peak * tJ holds in SCurveAccel
    ta = max(0.0, t_acc - 2.0 * tj)
    t_total = 2.0 * t_acc + t_cru

    def v_of(t):
        if t > t_acc + t_cru:  # mirrored deceleration ramp
            t = t_total - t
        if t <= 0.0:
            return 0.0
        if t >= t_acc:
            return vpk
        if t < tj:
            return 0.5 * jpk * t * t
        if t < tj + ta:
            return 0.5 * jpk * tj * tj + apk * (t - tj)
        s = t - tj - ta
        return 0.5 * jpk * tj * tj + apk * ta + apk * s - 0.5 * jpk * s * s

    dt = t_total / steps
    return sum(0.5 * (v_of(i * dt) + v_of((i + 1) * dt)) * dt for i in range(steps))
