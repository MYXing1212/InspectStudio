// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "inspect/TimeParameterization.h"
#include <algorithm>
#include <cmath>
#include <utility>
namespace inspect_studio {
namespace {
constexpr double kZeroDelta = 1e-9;

[[noreturn]] void Invalid(const std::string& field, int joint, double value) {
  throw InspectError(ErrorCode::kConfigInvalid, "invalid motion limit: " + field,
                     nlohmann::json{{"field", field}, {"joint", joint}, {"value", value}});
}
void CheckLimits(const std::vector<double>& values, const char* field, std::size_t dof,
                 bool optional) {
  if (optional && values.empty()) return;
  if (values.size() != dof) {
    throw InspectError(ErrorCode::kConfigInvalid, "motion limit length mismatch",
                       nlohmann::json{{"field", field}, {"expected", dof}, {"actual", values.size()}});
  }
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (!std::isfinite(values[i]) || values[i] <= 0.0)
      Invalid(field, static_cast<int>(i), values[i]);
  }
}
JointMotion Trapezoid(double delta, double vMax, double aMax, int joint) {
  JointMotion p;
  p.joint = joint;
  p.deltaRad = delta;
  p.aPeakRadS2 = aMax;
  if (delta < kZeroDelta) { p.profile = "degenerate"; return p; }
  const double dAcc = vMax * vMax / (2.0 * aMax);
  if (2.0 * dAcc >= delta) {
    p.vPeakRadS = std::sqrt(delta * aMax);
    p.tAccelS = p.vPeakRadS / aMax;  // triangle never reaches vMax
    p.profile = "triangle";
  } else {
    p.vPeakRadS = vMax;
    p.tAccelS = vMax / aMax;
    p.tCruiseS = (delta - 2.0 * dAcc) / vMax;
    p.profile = "trapezoid";
  }
  p.tDecelS = p.tAccelS;
  p.tTotalS = p.tAccelS + p.tCruiseS + p.tDecelS;
  return p;
}
struct SCurveTiming { double tJ = 0.0, aPeak = 0.0, tA = 0.0, dAcc = 0.0; };
SCurveTiming SCurveAccel(double vPeak, double aMax, double jMax) {
  SCurveTiming out;
  out.tJ = std::min(aMax / jMax, std::sqrt(vPeak / jMax));
  out.aPeak = std::min(aMax, jMax * out.tJ);
  const double vRamp = out.aPeak * out.tJ;
  out.tA = vRamp > 0.0 ? std::max(0.0, (vPeak - vRamp) / out.aPeak) : 0.0;
  // dAcc is the displacement of one full accel ramp: jerk-up (tJ) + constant
  // acceleration (tA) + jerk-down (tJ). Integrating a(t)=j*t, aPeak, then
  // aPeak-j*s over those phases yields
  //   dAcc = aPeak*tJ^2 + 1.5*aPeak*tJ*tA + 0.5*aPeak*tA^2
  //        = vPeak * (tJ + 0.5*tA)   since vPeak = aPeak*(tJ+tA).
  // The old expression used vPeak*tJ + vRamp*tA + ... which over-counts by
  // 0.5*aPeak*tJ^2 + 0.5*aPeak*tJ*tA, inflating dAcc and biasing the bisection
  // to a too-low vPeak (so the area under v(t) no longer equalled delta).
  out.dAcc = out.aPeak * out.tJ * out.tJ +
             1.5 * out.aPeak * out.tJ * out.tA +
             0.5 * out.aPeak * out.tA * out.tA;
  return out;
}
JointMotion SCurve(double delta, double vMax, double aMax, double jMax, int joint) {
  JointMotion p;
  p.joint = joint;
  p.deltaRad = delta;
  p.jerkPeakRadS3 = jMax;
  p.profile = "scurve";
  if (delta < kZeroDelta) { p.profile = "degenerate"; return p; }
  double vPeak = vMax;
  SCurveTiming timing = SCurveAccel(vPeak, aMax, jMax);
  if (2.0 * timing.dAcc > delta) {
    double lo = 0.0, hi = vMax;  // fixed 30-iteration bisection: reproducible
    for (int i = 0; i < 30; ++i) {
      const double mid = 0.5 * (lo + hi);
      if (2.0 * SCurveAccel(mid, aMax, jMax).dAcc > delta) hi = mid;
      else lo = mid;
    }
    vPeak = lo;
    timing = SCurveAccel(vPeak, aMax, jMax);
  }
  p.vPeakRadS = vPeak;
  p.aPeakRadS2 = timing.aPeak;
  // One accel ramp is the full three-phase jerk-limited segment:
  //   tJ (jerk up) + tA (constant accel) + tJ (jerk down) = 2*tJ + tA.
  // Publishing only tJ+tA omitted the final jerk-down ramp, so t_total_s
  // understated the real seven-segment duration.
  p.tAccelS = 2.0 * timing.tJ + timing.tA;
  p.tDecelS = p.tAccelS;
  p.tCruiseS = vPeak > 0.0 ? std::max(0.0, (delta - 2.0 * timing.dAcc) / vPeak) : 0.0;
  p.tTotalS = 2.0 * p.tAccelS + p.tCruiseS;
  return p;
}
}  // namespace

nlohmann::json JointMotion::ToJson() const {
  return {{"joint", joint}, {"delta_rad", deltaRad}, {"v_peak_rad_s", vPeakRadS},
          {"a_peak_rad_s2", aPeakRadS2}, {"jerk_peak_rad_s3", jerkPeakRadS3},
          {"t_accel_s", tAccelS}, {"t_cruise_s", tCruiseS},
          {"t_decel_s", tDecelS}, {"t_total_s", tTotalS}};
}
nlohmann::json SegmentMotion::ToJson() const {
  nlohmann::json jointsJson = nlohmann::json::array();
  for (const JointMotion& motion : joints) jointsJson.push_back(motion.ToJson());
  return {{"start_waypoint", startWaypoint}, {"end_waypoint", endWaypoint},
          {"profile", profile}, {"duration_s", durationS},
          {"dominant_joint", dominantJoint}, {"joints", jointsJson}};
}
MotionTiming ComputeTimeLaw(const Trajectory& traj, TimeLawMethod method,
                            const std::vector<double>& velocityMaxRadS,
                            const std::vector<double>& accelerationMaxRadS2,
                            const std::vector<double>& jerkMaxRadS3) {
  MotionTiming out;
  out.method = method == TimeLawMethod::kScurve
                   ? "scurve"
                   : (method == TimeLawMethod::kTrapezoidal ? "trapezoidal" : "off");
  if (method == TimeLawMethod::kOff) {
    out.skipReason = "time law disabled";
    return out;
  }
  if (traj.waypoints.empty()) {
    out.status = "ok";
    out.source = "config";
    return out;
  }
  const std::size_t dof = static_cast<std::size_t>(traj.waypoints.front().q.size());
  const bool scurve = method == TimeLawMethod::kScurve;
  CheckLimits(velocityMaxRadS, "robot.joints[].velocity_max_rad_s", dof, false);
  CheckLimits(accelerationMaxRadS2, "robot.joints[].acceleration_max_rad_s2", dof, false);
  CheckLimits(jerkMaxRadS3, "robot.joints[].jerk_max_rad_s3", dof, !scurve);
  if (scurve && jerkMaxRadS3.empty())
    throw InspectError(ErrorCode::kConfigInvalid, "scurve requires jerk_max_rad_s3",
                       nlohmann::json{{"field", "robot.joints[].jerk_max_rad_s3"}});
  out.status = "ok";
  out.source = "config";
  double elapsed = 0.0;
  for (std::size_t index = 0; index < traj.waypoints.size(); ++index) {
    out.waypointIndices.push_back(static_cast<int>(index));
    if (index == 0) out.waypointTimesS.push_back(0.0);
    if (index + 1 >= traj.waypoints.size()) break;
    SegmentMotion segment;
    segment.startWaypoint = static_cast<int>(index);
    segment.endWaypoint = static_cast<int>(index + 1);
    const VecXd& from = traj.waypoints[index].q;
    const VecXd& to = traj.waypoints[index + 1].q;
    const std::size_t count = std::min(dof, static_cast<std::size_t>(std::min(from.size(), to.size())));
    double longest = 0.0;
    for (std::size_t joint = 0; joint < count; ++joint) {
      const double delta = std::abs(to[static_cast<Eigen::Index>(joint)] -
                                    from[static_cast<Eigen::Index>(joint)]);
      JointMotion motion = scurve
                               ? SCurve(delta, velocityMaxRadS[joint], accelerationMaxRadS2[joint],
                                        jerkMaxRadS3[joint], static_cast<int>(joint))
                               : Trapezoid(delta, velocityMaxRadS[joint],
                                           accelerationMaxRadS2[joint], static_cast<int>(joint));
      if (motion.tTotalS > longest) {
        longest = motion.tTotalS;
        segment.dominantJoint = static_cast<int>(joint);
        segment.profile = motion.profile;
      }
      segment.joints.push_back(std::move(motion));
    }
    segment.durationS = longest;
    if (segment.profile.empty() && !segment.joints.empty())
      segment.profile = segment.joints.front().profile;  // all-degenerate
    // Stretch slower joints to the dominant time; peaks can only decrease.
    for (JointMotion& motion : segment.joints) {
      const double scale = longest > 0.0 && motion.tTotalS > 0.0 ? longest / motion.tTotalS : 1.0;
      if (scale <= 1.0) continue;
      // Time stretch by `scale` keeps the area under v(t) (and therefore
      // |dq|) unchanged: v/scale over scale*t. a = dv/dt -> /scale^2 and
      // jerk = da/dt -> /scale^3, so every peak only decreases.
      motion.tAccelS *= scale;
      motion.tCruiseS *= scale;
      motion.tDecelS *= scale;
      motion.tTotalS = longest;
      motion.vPeakRadS /= scale;
      motion.aPeakRadS2 /= (scale * scale);
      motion.jerkPeakRadS3 /= (scale * scale * scale);
    }
    elapsed += segment.durationS;
    out.segments.push_back(std::move(segment));
    out.waypointTimesS.push_back(elapsed);
  }
  out.totalDurationS = elapsed;
  return out;
}
nlohmann::json MotionTiming::ToJson() const {
  nlohmann::json segmentsJson = nlohmann::json::array();
  for (const SegmentMotion& segment : segments) segmentsJson.push_back(segment.ToJson());
  return {{"method", method},
          {"status", status},
          {"skip_reason", skipReason.empty() ? nlohmann::json(nullptr) : nlohmann::json(skipReason)},
          {"source", source},
          {"total_duration_s", totalDurationS},
          {"waypoint_indices", waypointIndices},
          {"waypoint_times_s", waypointTimesS},
          {"segments", segmentsJson}};
}
}  // namespace inspect_studio
