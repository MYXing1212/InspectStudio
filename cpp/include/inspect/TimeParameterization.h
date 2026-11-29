// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// T14 time parameterisation (design/08 v1.1 §B): deterministic offline timing
// derived from an existing Trajectory. Never writes into Trajectory::ToJson()
// (13 frozen keys) and never issues a collision query.
#ifndef INSPECT_TIME_PARAMETERIZATION_H_
#define INSPECT_TIME_PARAMETERIZATION_H_

#include "inspect/Trajectory.h"

#include <string>
#include <vector>

namespace inspect_studio {

enum class TimeLawMethod { kOff, kTrapezoidal, kScurve };

struct JointMotion {
  int joint = -1;
  std::string profile;  // trapezoid | triangle | scurve | degenerate
  double deltaRad = 0.0;
  double vPeakRadS = 0.0;
  double aPeakRadS2 = 0.0;
  double jerkPeakRadS3 = 0.0;
  double tAccelS = 0.0;
  double tCruiseS = 0.0;
  double tDecelS = 0.0;
  double tTotalS = 0.0;
  nlohmann::json ToJson() const;
};

struct SegmentMotion {
  int startWaypoint = -1;
  int endWaypoint = -1;
  std::string profile;  // trapezoid | triangle | scurve | degenerate
  double durationS = 0.0;
  int dominantJoint = -1;
  std::vector<JointMotion> joints;
  nlohmann::json ToJson() const;
};

struct MotionTiming {
  std::string method = "off";
  std::string status = "skipped";
  std::string skipReason;
  std::string source = "none";
  double totalDurationS = 0.0;
  std::vector<int> waypointIndices;
  std::vector<double> waypointTimesS;
  std::vector<SegmentMotion> segments;

  nlohmann::json ToJson() const;  // report top-level "motion_timing"
};

/// Only reads trajectory.waypoints[].q. Limits must be finite and > 0;
/// jerkMaxRadS3 is required for scurve, and may be empty for trapezoidal.
MotionTiming ComputeTimeLaw(const Trajectory& traj, TimeLawMethod method,
                            const std::vector<double>& velocityMaxRadS,
                            const std::vector<double>& accelerationMaxRadS2,
                            const std::vector<double>& jerkMaxRadS3);

}  // namespace inspect_studio

#endif  // INSPECT_TIME_PARAMETERIZATION_H_
