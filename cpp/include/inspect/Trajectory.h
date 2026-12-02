// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// T04-2 trajectory type contract.
//
// The three structs below are FROZEN by docs/design/03-轨迹规划层设计.md §2.
// Field names, defaults and semantics are copied verbatim from that document;
// do not add or remove fields without amending the design document first.
//
// Contract constraints (design 03 §2), re-stated here because they are the
// acceptance criteria every consumer relies on:
//   1. `Trajectory::valid` == every segment is `collisionFree` AND
//      `globalCoverage >= targetCoverage`. This is sampled-planning
//      feasibility; collision proof completeness is reported separately.
//   2. Same Scene + same rngSeed + same candidate set => `ToJson()` is
//      byte-identical. Everything below is therefore serialised from plain
//      scalars in a fixed order (nlohmann::json sorts object keys), and no
//      container whose iteration order is unspecified is ever used.
//   3. `Waypoint::q.size() == dof()` and `Waypoint::sensorPose` ==
//      `forwardKinematics(q)` (tool transform included). Any mismatch is a bug,
//      not a tolerance question.
//      T04-2c: when `externalAxisValues` is non-empty, `sensorPose` ==
//      `applyExternalAxes(forwardKinematics(q), externalAxisValues)` -- the
//      axis motion is layered on top of the 6-axis FK result, never folded into
//      `q`. With no enabled external axis the vector is empty and `sensorPose`
//      stays exactly `forwardKinematics(q)`.
//   4. `segments.size() == waypoints.size() - 1` (0 for an empty trajectory).

#ifndef INSPECT_TRAJECTORY_H_
#define INSPECT_TRAJECTORY_H_

#include "inspect/CoverageEvaluator.h"  // CoverageReport
#include "inspect/Types.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace inspect_studio {

namespace detail {

/// Pose -> {"position_mm":[x,y,z],"orientation":{qx,qy,qz,qw}} (mm / rad,
/// quaternion scalar `qw` last, matching contract §1.3).
inline nlohmann::json PoseToJson(const Pose& pose) {
  return {
      {"position_mm",
       {pose.position.x(), pose.position.y(), pose.position.z()}},
      {"orientation",
       {{"qx", pose.orientation.x()},
        {"qy", pose.orientation.y()},
        {"qz", pose.orientation.z()},
        {"qw", pose.orientation.w()}}}};
}

}  // namespace detail

/// 一个轨迹点。测量站与过渡点共用同一结构，由 isMeasurement 区分，
/// 避免下游为两种点写两套遍历逻辑。
struct Waypoint {
  VecXd q;                    // 关节角 (rad)，长度 == KinematicChain::dof()
  Pose sensorPose;            // FK(q) 推导的传感器位姿（含 tool transform）
  int sourcePoseIndex = -1;   // 对应候选位姿数组下标；-1 = 过渡点
  bool isMeasurement = false;
  double cumulativeCoverage = 0.0;  // 到达此点后的累计全局覆盖率 ∈ [0,1]
  double coverageGain = 0.0;        // 此点新增的加权采集点数（过渡点为 0）
  double travelFromPrevMm = 0.0;    // 从上一站到本站的笛卡尔行程
  // T04-2c: values of the ENABLED external axes in declaration order (kLinear in
  // mm, kRotational in rad). Empty when no external axis is enabled. The axis
  // values never enter `q`; they are layered via applyExternalAxes (see above).
  DoubleVec externalAxisValues;

  nlohmann::json ToJson() const {
    nlohmann::json qJson = nlohmann::json::array();
    for (Eigen::Index i = 0; i < q.size(); ++i) qJson.push_back(q[i]);
    // Always present (empty array when no axis is enabled) so the JSON shape is
    // stable and downstream never needs a "does this key exist" branch.
    nlohmann::json axisJson = nlohmann::json::array();
    for (double value : externalAxisValues) axisJson.push_back(value);
    return {{"q_rad", qJson},
            {"sensor_pose", detail::PoseToJson(sensorPose)},
            {"source_pose_index", sourcePoseIndex},
            {"is_measurement", isMeasurement},
            {"cumulative_coverage", cumulativeCoverage},
            {"coverage_gain", coverageGain},
            {"travel_from_prev_mm", travelFromPrevMm},
            {"external_axis_values", axisJson}};
  }
};

/// 段。段内是否真的逐帧无碰由 segmentValidated 表达，
/// 与 waypoints 分离是为了让"几何路径"与"碰撞验证结论"可分别审计。
struct TrajectorySegment {
  int startWaypoint = -1;
  int endWaypoint = -1;
  double cartesianLengthMm = 0.0;
  double maxJointSpanRad = 0.0;   // 段内单轴最大跨度，用于估计运动时间
  bool collisionFree = false;
  bool requiresRrtFallback = false;  // 直线插值被挡，需 L3 回退（T04-2b 实现）
  StringVec diagnostics;             // 阻塞时的首个碰撞参数与 link/mesh 索引

  nlohmann::json ToJson() const {
    return {{"start_waypoint", startWaypoint},
            {"end_waypoint", endWaypoint},
            {"cartesian_length_mm", cartesianLengthMm},
            {"max_joint_span_rad", maxJointSpanRad},
            {"collision_free", collisionFree},
            {"requires_rrt_fallback", requiresRrtFallback},
            {"diagnostics", diagnostics}};
  }
};

struct Trajectory {
  std::vector<Waypoint> waypoints;
  std::vector<TrajectorySegment> segments;
  CoverageReport coverage;         // 复用 T03 报告，不重新计算
  double totalTravelMm = 0.0;
  double globalCoverage = 0.0;
  int measurementStationCount = 0;
  // Sampled-planning feasibility only; proof completeness is reported by
  // collisionProofStatus and collisionUnmodeledEntities.
  bool valid = false;
  StringVec warnings;

  // 可复现性与可审计性（验证工具的硬要求）
  std::uint32_t rngSeed = 42;
  std::string plannerName;         // "sequential_station"
  std::string orderingMethod;      // "held_karp" | "nearest_neighbor+2opt"
  int ikSolveCount = 0;
  int collisionQueryCount = 0;
  /// Aggregate collision proof for all checks used by this trajectory. A
  /// sampled capsule result is not a strict swept-CCD proof.
  std::string collisionProofStatus = "partial";
  StringVec collisionSources;
  StringVec collisionScope;
  StringVec collisionUnmodeledEntities;

  nlohmann::json ToJson() const {
    nlohmann::json waypointJson = nlohmann::json::array();
    for (const Waypoint& waypoint : waypoints) {
      waypointJson.push_back(waypoint.ToJson());
    }
    nlohmann::json segmentJson = nlohmann::json::array();
    for (const TrajectorySegment& segment : segments) {
      segmentJson.push_back(segment.ToJson());
    }
    return {{"waypoints", waypointJson},
            {"segments", segmentJson},
            {"coverage", coverage.ToJson()},
            {"total_travel_mm", totalTravelMm},
            {"global_coverage", globalCoverage},
            {"measurement_station_count", measurementStationCount},
            {"valid", valid},
            {"warnings", warnings},
            {"rng_seed", rngSeed},
            {"planner_name", plannerName},
            {"ordering_method", orderingMethod},
            {"ik_solve_count", ikSolveCount},
            {"collision_query_count", collisionQueryCount},
            {"collision_proof_status", collisionProofStatus},
            {"collision_sources", collisionSources},
            {"collision_scope", collisionScope},
            {"collision_unmodeled_entities", collisionUnmodeledEntities}};
  }
};

}  // namespace inspect_studio

#endif  // INSPECT_TRAJECTORY_H_
