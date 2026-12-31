// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Deterministic simulation timeline: sampling, per-frame derived state, digest
// and the simulation gate.

#include "inspect/Simulation.h"

#include "inspect/Sha256.h"
#include "inspect/RayCaster.h"
#include "inspect/Trajectory.h"
#include "inspect/WorkpieceAxisTransform.h"

#include <algorithm>
#include <cmath>

namespace inspect_studio {
namespace {

InspectError Invalid(const std::string& field, const std::string& message) {
  return InspectError(ErrorCode::kConfigInvalid, message, {{"field", field}});
}

/// Linear interpolation of the joint vector at `timeS` between the waypoint
/// times of the time law. Outside the range the endpoint value is used, which is
/// what a stopped robot looks like - it never extrapolates.
VecXd SampleJoints(const Trajectory& trajectory, const MotionTiming& timing,
                   double timeS) {
  const auto& waypoints = trajectory.waypoints;
  if (waypoints.empty()) return VecXd();
  if (timing.waypointTimesS.size() != waypoints.size()) {
    // No trustworthy time assignment: hold the first configuration rather than
    // inventing intermediate states.
    return waypoints.front().q;
  }
  const auto upper = std::upper_bound(timing.waypointTimesS.begin(),
                                      timing.waypointTimesS.end(), timeS);
  std::size_t before = 0;
  if (upper == timing.waypointTimesS.begin()) {
    before = 0;
  } else if (upper == timing.waypointTimesS.end()) {
    before = waypoints.size() - 1;
  } else {
    before = static_cast<std::size_t>(upper - timing.waypointTimesS.begin()) - 1;
  }
  const std::size_t after = std::min(before + 1, waypoints.size() - 1);
  if (before == after) return waypoints[before].q;

  const double t0 = timing.waypointTimesS[before];
  const double t1 = timing.waypointTimesS[after];
  const double span = t1 - t0;
  const double alpha = (span > 0.0) ? std::clamp((timeS - t0) / span, 0.0, 1.0) : 0.0;
  const VecXd& q0 = waypoints[before].q;
  const VecXd& q1 = waypoints[after].q;
  if (q0.size() != q1.size()) return q0;
  return q0 + alpha * (q1 - q0);
}

/// Waypoint index a frame belongs to, for a monotonically increasing sample time.
std::size_t WaypointAt(const MotionTiming& timing, std::size_t waypointCount,
                       double timeS) {
  if (timing.waypointTimesS.size() != waypointCount || waypointCount == 0) return 0;
  const auto upper = std::upper_bound(timing.waypointTimesS.begin(),
                                      timing.waypointTimesS.end(), timeS);
  if (upper == timing.waypointTimesS.end()) return waypointCount - 1;
  if (upper == timing.waypointTimesS.begin()) return 0;
  return static_cast<std::size_t>(upper - timing.waypointTimesS.begin()) - 1;
}

/// Segment index that contains `waypointIndex`, or -1 when there is none.
int SegmentAt(const Trajectory& trajectory, std::size_t waypointIndex) {
  for (std::size_t index = 0; index < trajectory.segments.size(); ++index) {
    const auto& segment = trajectory.segments[index];
    if (segment.startWaypoint == static_cast<int>(waypointIndex) ||
        (static_cast<int>(waypointIndex) > segment.startWaypoint &&
         static_cast<int>(waypointIndex) <= segment.endWaypoint)) {
      return static_cast<int>(index);
    }
  }
  return trajectory.segments.empty() ? -1 : static_cast<int>(trajectory.segments.size()) - 1;
}

nlohmann::json MatrixJson(const Isometry3d& matrix) {
  nlohmann::json rows = nlohmann::json::array();
  for (int row = 0; row < 4; ++row) {
    nlohmann::json values = nlohmann::json::array();
    for (int column = 0; column < 4; ++column) values.push_back(matrix(row, column));
    rows.push_back(std::move(values));
  }
  return rows;
}

bool FinitePose(const Pose& pose) {
  return pose.IsFinite() && std::isfinite(pose.orientation.norm()) &&
         pose.orientation.norm() > 0.0;
}

bool ExactWaypoint(const MotionTiming& timing, std::size_t index, double timeS) {
  return timing.waypointTimesS.size() > index &&
         timeS == timing.waypointTimesS[index];
}

void ValidateContext(const SimulationContext& context) {
  if (context.hasRobot && context.robot.dof() == 0) {
    throw Invalid("simulation_context.robot", "configured robot has no joints");
  }
  if (context.hasScanner) {
    ValidateScannerCapability(context.scanner, CapabilityValidation::kRequired);
  }
}

}  // namespace

nlohmann::json SimulationFrame::ToJson() const {
  nlohmann::json qJson = nlohmann::json::array();
  for (Eigen::Index index = 0; index < q.size(); ++index) qJson.push_back(q[index]);
  nlohmann::json linkJson = nlohmann::json::array();
  for (const auto& link : linkFrames) linkJson.push_back(MatrixJson(link));
  nlohmann::json json = {{"time_s", timeS},
                         {"q_rad", qJson},
                         {"external_axis_values", externalAxisValues},
                         {"sensor_pose", detail::PoseToJson(sensorPose)},
                         {"sensor_pose_status", sensorPoseStatus},
                         {"link_frames", linkJson},
                         {"fov_geometry", fovGeometry},
                         {"evidence", evidence},
                         {"waypoint_index", waypointIndex},
                         {"segment_index", segmentIndex},
                         {"measurement_active", measurementActive},
                         {"cumulative_coverage", cumulativeCoverage},
                         {"coverage_delta", cumulativeCoverageDelta},
                         {"collision_state", collisionState},
                         {"reachability_state", reachabilityState},
                         {"max_incidence_rad", maxIncidenceRad}};
  if (!collisionSource.empty()) json["collision_source"] = collisionSource;
  if (!reachabilityReason.empty()) json["reachability_reason"] = reachabilityReason;
  if (!worstSampleId.empty()) json["worst_sample_id"] = worstSampleId;
  return json;
}

nlohmann::json TimelineSpec::ToJson() const {
  return {{"plan_version", planVersion},
          {"input_fingerprint", inputFingerprint},
          {"sample_count", sampleCount},
          {"use_time_law_s", useTimeLawS}};
}

nlohmann::json SimulationRequirements::ToJson() const {
  return {{"coverage_threshold", coverageThreshold},
          {"measurement_only", measurementOnly},
          {"accepted_proof_statuses", acceptedProofStatuses},
          {"max_unmeasurable_samples", maxUnmeasurableSamples},
          {"require_scanner_evidence", requireScannerEvidence}};
}

namespace {

/// Canonical JSON without the digest and without wall-clock fields, so the
/// digest of two identical runs is identical.
nlohmann::json CanonicalJson(const SimulationTimeline& timeline) {
  nlohmann::json frames = nlohmann::json::array();
  for (const auto& frame : timeline.frames) frames.push_back(frame.ToJson());
  nlohmann::json json = {
      {"schema_version", timeline.schemaVersion},
      {"plan_version", timeline.planVersion},
      {"input_fingerprint", timeline.inputFingerprint},
      {"total_time_s", timeline.totalTimeS},
      {"time_basis", timeline.timeBasis},
      {"sample_times_s", timeline.sampleTimesS},
      {"frames", frames},
      {"waypoint_index", timeline.waypointIndex},
      {"measurement_active", timeline.measurementActive},
      {"coverage_delta", timeline.coverageDelta},
      {"measurability_summary", timeline.measurabilitySummary},
      {"collision_state", timeline.collisionState},
      {"reachability_state", timeline.reachabilityState},
      {"max_incidence_rad", timeline.maxIncidenceRad},
      {"proof_status", timeline.proofStatus},
      {"proof_limits", timeline.proofLimits},
      {"backend", timeline.backendName},
      {"parity", timeline.parityStatus}};
  return json;
}

}  // namespace

std::string SimulationTimeline::Digest() const { return Sha256Hex(CanonicalJson(*this).dump()); }

nlohmann::json SimulationTimeline::ToJson() const {
  nlohmann::json json = CanonicalJson(*this);
  json["timeline_digest"] = Digest();
  json["frame_count"] = frames.size();
  json["measurability_summary"] = measurabilitySummary;
  return json;
}

nlohmann::json SimulationVerdict::ToJson() const {
  return {{"status", status},
          {"failures", failures},
          {"warnings", warnings},
          {"code", code},
          {"coverage", coverage},
          {"hard_failure_frames", hardFailureFrames},
          {"unreachable_frames", unreachableFrames},
          {"timeline_digest", timelineDigest}};
}

// ---------------------------------------------------------------------------
// Build
// ---------------------------------------------------------------------------
SimulationTimeline BuildSimulationTimeline(const Trajectory& trajectory,
                                           const MotionTiming& timing,
                                           const TimelineSpec& spec) {
  return BuildSimulationTimeline(trajectory, timing, spec, SimulationContext{});
}

SimulationTimeline BuildSimulationTimeline(const Trajectory& trajectory,
                                           const MotionTiming& timing,
                                           const TimelineSpec& spec,
                                           const SimulationContext& context) {
  if (trajectory.waypoints.empty()) {
    throw Invalid("trajectory.waypoints",
                  "a simulation timeline needs at least one waypoint");
  }
  ValidateContext(context);
  SimulationTimeline timeline;
  timeline.planVersion = spec.planVersion;
  timeline.inputFingerprint = spec.inputFingerprint;
  timeline.proofStatus = trajectory.collisionProofStatus;
  timeline.proofLimits = trajectory.collisionUnmodeledEntities;
  timeline.sampleTimesS.reserve(std::max<std::size_t>(spec.sampleCount, 2));

  const bool hasWaypointTimes =
      timing.status == "ok" && timing.totalDurationS > 0.0 &&
      std::isfinite(timing.totalDurationS) &&
      timing.waypointTimesS.size() == trajectory.waypoints.size();
  // Normalized timing is an interpolation coordinate, not a physical duration.
  // It still supplies waypoint times so playback traverses the planned path,
  // while the timeline remains explicitly marked as normalized.
  const bool hasPhysicalTime =
      spec.useTimeLawS && hasWaypointTimes && timing.method != "off" &&
      timing.method != "normalized";
  timeline.totalTimeS = hasPhysicalTime ? timing.totalDurationS : 1.0;
  timeline.timeBasis = hasPhysicalTime ? "complete" : "normalized";

  const std::size_t count = std::max<std::size_t>(spec.sampleCount, 2);
  timeline.sampleTimesS.resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    if (index == 0) {
      timeline.sampleTimesS[index] = 0.0;
    } else if (index + 1 == count) {
      timeline.sampleTimesS[index] = timeline.totalTimeS;
    } else {
      timeline.sampleTimesS[index] =
          timeline.totalTimeS * static_cast<double>(index) /
          static_cast<double>(count - 1);
    }
  }

  timeline.frames.reserve(count);
  timeline.waypointIndex.reserve(count);
  timeline.measurementActive.reserve(count);
  timeline.coverageDelta.reserve(count);
  timeline.collisionState.reserve(count);
  timeline.reachabilityState.reserve(count);
  timeline.maxIncidenceRad.reserve(count);

  EffectiveFov effectiveFov;
  if (context.hasScanner) effectiveFov = MakeEffectiveFov(context.scanner);

  std::vector<std::uint8_t> scannerCovered(
      context.hasScannerSamples ? context.scannerSamples.Size() : 0U, 0U);
  // Workpiece-side axes move the workpiece/targets, never the sensor.  The
  // simulation frame must evaluate the same rotated geometry the planner
  // certified: rotating the scanner pose (robot-side convention) or marking
  // every axis-bearing frame "not evaluated" both reported 0 coverage for a
  // valid workpiece-axis trajectory.
  const bool hasWorkpieceAxes = std::any_of(
      context.scene.axes.begin(), context.scene.axes.end(),
      [](const ExternalAxisSpec& axis) { return CarriesWorkpiece(axis); });
  double previousCoverage = 0.0;
  // One occlusion BVH for the whole timeline: without it every sample of
  // every frame scanned the full triangle soup brute force, which dominated
  // timeline construction (~240 frames x 48 samples x 2 rays).  The BVH is
  // the content-cached scene caster used by the batch evaluators; a frame
  // that rotates the workpiece through external axes builds its own.
  std::shared_ptr<const RayCaster> baseSceneOccluder;
  bool baseSceneOccluderBuilt = false;
  for (std::size_t index = 0; index < count; ++index) {
    const double timeS = timeline.sampleTimesS[index];
    SimulationFrame frame;
    frame.timeS = timeS;
    frame.q = SampleJoints(trajectory, timing, timeS);
    if (!frame.q.allFinite()) {
      throw Invalid("trajectory.waypoints.q", "timeline joint samples must be finite");
    }
    const std::size_t waypoint =
        WaypointAt(timing, trajectory.waypoints.size(), timeS);
    frame.waypointIndex = static_cast<int>(waypoint);
    frame.segmentIndex = SegmentAt(trajectory, waypoint);
    const Waypoint& source = trajectory.waypoints[waypoint];
    const std::size_t next = std::min(waypoint + 1, trajectory.waypoints.size() - 1);
    const Waypoint& destination = trajectory.waypoints[next];
    frame.measurementActive = source.isMeasurement;
    const double t0 = timing.waypointTimesS.size() > waypoint
                          ? timing.waypointTimesS[waypoint]
                          : timeS;
    const double t1 = timing.waypointTimesS.size() > next
                          ? timing.waypointTimesS[next]
                          : t0;
    const double alpha = (next == waypoint || !(t1 > t0))
                             ? 0.0
                             : std::clamp((timeS - t0) / (t1 - t0), 0.0, 1.0);
    if (source.externalAxisValues.size() == destination.externalAxisValues.size()) {
      frame.externalAxisValues.resize(source.externalAxisValues.size());
      for (std::size_t axis = 0; axis < frame.externalAxisValues.size(); ++axis) {
        frame.externalAxisValues[axis] =
            source.externalAxisValues[axis] + alpha *
            (destination.externalAxisValues[axis] - source.externalAxisValues[axis]);
      }
    } else {
      frame.externalAxisValues = source.externalAxisValues;
      frame.evidence["external_axes"] = "unknown:length_mismatch";
    }
    frame.cumulativeCoverage =
        source.cumulativeCoverage + alpha *
            (destination.cumulativeCoverage - source.cumulativeCoverage);
    frame.cumulativeCoverage = std::clamp(frame.cumulativeCoverage, 0.0, 1.0);
    frame.cumulativeCoverageDelta = frame.cumulativeCoverage - previousCoverage;
    previousCoverage = frame.cumulativeCoverage;

    if (context.hasRobot) {
      if (static_cast<std::size_t>(frame.q.size()) != context.robot.dof()) {
        throw Invalid("simulation_context.robot.dof",
                      "timeline q length does not match robot context");
      }
      if (!context.robot.withinLimits(frame.q)) {
        frame.reachabilityState = 1;
        frame.reachabilityReason = "joint_limits";
      } else {
        frame.reachabilityState = 0;
      }
      frame.linkFrames = context.robot.linkFrames(frame.q);
      const Pose fkPose = context.robot.forwardKinematics(frame.q);
      frame.sensorPose = context.robot.applyExternalAxes(fkPose, frame.externalAxisValues);
      frame.sensorPoseStatus = "derived_fk_external_axes";
      frame.evidence["sensor_pose"] = "derived_fk_external_axes";
    } else if (ExactWaypoint(timing, waypoint, timeS)) {
      frame.sensorPose = source.sensorPose;
      frame.sensorPoseStatus = FinitePose(source.sensorPose) ? "waypoint_source" : "unknown";
      frame.evidence["sensor_pose"] = frame.sensorPoseStatus;
    } else {
      frame.sensorPoseStatus = "unknown";
      frame.evidence["sensor_pose"] = "unknown:robot_context_missing";
    }

    if (context.hasScanner && frame.sensorPoseStatus != "unknown") {
      frame.fovGeometry = effectiveFov.ToJson();
      frame.fovGeometry["sensor_pose"] = detail::PoseToJson(frame.sensorPose);
      frame.evidence["fov"] = "derived_scanner_capability";
    } else {
      frame.evidence["fov"] = "unknown:scanner_context_missing";
    }
    IntVec frameMeasurability{-1, -1, -1};
    if (context.hasScanner && context.hasScannerSamples &&
        frame.sensorPoseStatus != "unknown") {
      const EffectiveFov frameFov = MakeEffectiveFov(context.scanner);
      std::int8_t collisionFlag = -1;
      if (trajectory.segments.empty()) {
        // A one-waypoint trajectory is stationary: there is no motion segment
        // to prove, and the planner's stationConfigurationFree check is folded
        // into trajectory.valid.  Marking the single frame's samples
        // "collision_proof_incomplete" made a valid single-station plan fail
        // the simulation gate with COVERAGE_SHORTFALL (0 coverage).
        collisionFlag = 1;
      } else if (frame.segmentIndex >= 0 &&
                 static_cast<std::size_t>(frame.segmentIndex) < trajectory.segments.size()) {
        collisionFlag = trajectory.segments[static_cast<std::size_t>(frame.segmentIndex)].collisionFree ? 1 : 0;
      }
      std::int8_t axisFlag = frame.externalAxisValues.empty() ? 1 : -1;
      Isometry3d workpieceTransform = Isometry3d::Identity();
      bool haveWorkpieceTransform = false;
      if (hasWorkpieceAxes) {
        bool axisValuesValid =
            frame.externalAxisValues.size() == context.scene.axes.size();
        if (axisValuesValid) {
          for (std::size_t axisIndex = 0;
               axisIndex < context.scene.axes.size(); ++axisIndex) {
            const ExternalAxisSpec& axis = context.scene.axes[axisIndex];
            const double value = frame.externalAxisValues[axisIndex];
            if (!std::isfinite(value) ||
                (axis.enabled && (value < axis.limitMin - 1e-9 ||
                                  value > axis.limitMax + 1e-9))) {
              axisValuesValid = false;
              break;
            }
          }
        }
        axisFlag = axisValuesValid ? 1 : 0;
        if (axisValuesValid) {
          workpieceTransform = WorkpieceObjectTransform(
              context.scene.axes, frame.externalAxisValues);
          haveWorkpieceTransform = true;
        }
      }
      Scene frameScene;
      const Scene* scenePointer =
          context.hasScene ? &context.scene : nullptr;
      if (context.hasScene && haveWorkpieceTransform) {
        frameScene = TransformSceneWorkpiece(context.scene, workpieceTransform);
        scenePointer = &frameScene;
      }
      std::shared_ptr<const RayCaster> frameOccluder;
      const RayCaster* occluder = nullptr;
      if (context.hasScene && context.scannerPolicy.maxTriangleTests > 0) {
        if (haveWorkpieceTransform) {
          frameOccluder =
              BuildSceneOccluder(frameScene, context.scannerPolicy);
        } else {
          if (!baseSceneOccluderBuilt) {
            baseSceneOccluder =
                BuildSceneOccluder(context.scene, context.scannerPolicy);
            baseSceneOccluderBuilt = true;
          }
          frameOccluder = baseSceneOccluder;
        }
        occluder = frameOccluder.get();
      }
      std::size_t best = 0;
      std::size_t degraded = 0;
      std::size_t unmeasurable = 0;
      double worstIncidence = 0.0;
      std::string worstSample;
      ReachabilityFlags reachability;
      reachability.ikReachable = static_cast<std::int8_t>(
          context.hasRobot ? (frame.reachabilityState == 1 ? 0 : 1) : -1);
      reachability.axisReachable = axisFlag;
      reachability.collisionFree = collisionFlag;
      for (std::size_t sample = 0; sample < context.scannerSamples.Size(); ++sample) {
        Vec3 samplePosition = context.scannerSamples.positionsWorldMm[sample];
        Vec3 sampleNormal = context.scannerSamples.normalsWorld[sample];
        if (haveWorkpieceTransform) {
          samplePosition = workpieceTransform * samplePosition;
          const Vec3 rotated = workpieceTransform.linear() * sampleNormal;
          sampleNormal = rotated.squaredNorm() > 0.0 ? rotated.normalized()
                                                     : Vec3::Zero();
        }
        const MeasurabilityVerdict verdict = EvaluateMeasurability(
            samplePosition, sampleNormal,
            // §6.2 evaluates in the robot-base frame: the chain takes an
            // Isometry3d so occlusion rays share the samples' frame.  A Pose
            // is only the serialisable form of that transform.
            frame.sensorPose.ToIsometry(), context.scanner, frameFov,
            scenePointer, context.scannerPolicy, reachability,
            context.scannerSamples.ids[sample], occluder);
        if (verdict.classification == MeasurabilityClass::kBestMeasurable) {
          ++best;
          scannerCovered[sample] = 1U;
        } else if (verdict.classification == MeasurabilityClass::kDegradedMeasurable) {
          ++degraded;
          scannerCovered[sample] = 1U;
        } else {
          ++unmeasurable;
        }
        for (const ThresholdEvidence& evidence : verdict.evidence) {
          if (evidence.name == "incidence_rad" ||
              evidence.name == "projector_incidence_rad") {
            if (evidence.actual >= worstIncidence) {
              worstIncidence = evidence.actual;
              worstSample = verdict.sampleId;
            }
          }
        }
      }
      frameMeasurability = {static_cast<int>(best), static_cast<int>(degraded),
                            static_cast<int>(unmeasurable)};
      frame.maxIncidenceRad = worstIncidence;
      frame.worstSampleId = worstSample;
      frame.evidence["incidence"] = {
          {"status", "evaluated"}, {"max_rad", worstIncidence},
          {"worst_sample_id", worstSample}};
      frame.evidence["measurability"] = {
          {"status", "evaluated"}, {"best", best}, {"degraded", degraded},
          {"unmeasurable", unmeasurable}};
      const std::size_t coveredCount = static_cast<std::size_t>(
          std::count(scannerCovered.begin(), scannerCovered.end(), 1U));
      frame.cumulativeCoverage = context.scannerSamples.Size() == 0U
                                     ? 0.0
                                     : static_cast<double>(coveredCount) /
                                           static_cast<double>(context.scannerSamples.Size());
    } else {
      frame.evidence["incidence"] = {{"status", "unknown"},
                                      {"reason", "surface_samples_missing"}};
      frame.evidence["measurability"] =
          {{"status", "unknown"}, {"reason", "scanner_evidence_missing"}};
    }
    frame.cumulativeCoverage = std::clamp(frame.cumulativeCoverage, 0.0, 1.0);
    frame.cumulativeCoverageDelta = frame.cumulativeCoverage - previousCoverage;
    previousCoverage = frame.cumulativeCoverage;
    frame.evidence["coverage"] = {
        {"status", frameMeasurability[0] >= 0 ? "native_aggregate" : "unknown"},
        {"cumulative", frame.cumulativeCoverage}};

    if (frame.segmentIndex >= 0 &&
        static_cast<std::size_t>(frame.segmentIndex) < trajectory.segments.size()) {
      const auto& segment = trajectory.segments[static_cast<std::size_t>(frame.segmentIndex)];
      frame.collisionState = segment.collisionFree ? 0 : 2;
      frame.collisionSource = "segment_sampled";
      frame.evidence["collision"] = segment.collisionFree ? "sampled_free" : "sampled_hit";
    } else {
      frame.collisionSource = "unmodeled";
      frame.collisionState = 0;
      frame.evidence["collision"] = "unknown:segment_missing";
    }
    if (frame.reachabilityState == 1) {
      frame.evidence["reachability"] = frame.reachabilityReason;
    } else if (context.hasRobot) {
      frame.evidence["reachability"] = "fk_and_joint_limits";
    } else {
      frame.evidence["reachability"] = "unknown:robot_context_missing";
      frame.reachabilityState = 2;
    }
    frame.evidence["proof"] = trajectory.collisionProofStatus;
    if (!context.sceneFingerprint.empty()) {
      frame.evidence["scene"] = context.sceneFingerprint;
    } else {
      frame.evidence["scene"] = "unknown:scene_context_missing";
    }

    timeline.waypointIndex.push_back(frame.waypointIndex);
    timeline.measurementActive.push_back(frame.measurementActive ? 1U : 0U);
    timeline.coverageDelta.push_back(frame.cumulativeCoverageDelta);
    timeline.collisionState.push_back(frame.collisionState);
    timeline.reachabilityState.push_back(frame.reachabilityState);
    timeline.maxIncidenceRad.push_back(frame.maxIncidenceRad);
    timeline.measurabilitySummary.push_back(frameMeasurability);
    timeline.frames.push_back(std::move(frame));
  }
  return timeline;
}

// ---------------------------------------------------------------------------
// Validate
// ---------------------------------------------------------------------------
SimulationVerdict ValidateSimulationTimeline(
    const SimulationTimeline& timeline, const SimulationRequirements& requirements,
    const std::string& planInputFingerprint) {
  SimulationVerdict verdict;
  verdict.timelineDigest = timeline.Digest();
  verdict.coverage = timeline.frames.empty() ? 0.0 : timeline.frames.back().cumulativeCoverage;
  verdict.status = "failed";

  const auto fail = [&verdict](const std::string& reason, const std::string& code) {
    verdict.failures.push_back(reason);
    if (verdict.code == "ok") verdict.code = code;
  };

  // Structure first: a timeline that is not well formed proves nothing.
  if (timeline.frames.empty() || timeline.sampleTimesS.size() != timeline.frames.size()) {
    fail("timeline_incomplete", "SIMULATION_FAILED");
    verdict.status = "failed";
    return verdict;
  }
  const std::size_t frameCount = timeline.frames.size();
  const auto aligned = [frameCount](std::size_t size) { return size == frameCount; };
  if (!aligned(timeline.waypointIndex.size()) ||
      !aligned(timeline.measurementActive.size()) ||
      !aligned(timeline.coverageDelta.size()) ||
      !aligned(timeline.measurabilitySummary.size()) ||
      !aligned(timeline.collisionState.size()) ||
      !aligned(timeline.reachabilityState.size()) ||
      !aligned(timeline.maxIncidenceRad.size())) {
    fail("timeline_arrays_not_aligned", "SIMULATION_FAILED");
  }
  if (!(timeline.totalTimeS > 0.0) || !std::isfinite(timeline.totalTimeS)) {
    fail("timeline_total_time_invalid", "SIMULATION_FAILED");
  }
  for (std::size_t index = 0; index < timeline.sampleTimesS.size(); ++index) {
    if (!std::isfinite(timeline.sampleTimesS[index])) {
      fail("timeline_sample_time_not_finite", "SIMULATION_FAILED");
      break;
    }
    if (index > 0 && !(timeline.sampleTimesS[index] > timeline.sampleTimesS[index - 1])) {
      fail("timeline_sample_times_not_increasing", "SIMULATION_FAILED");
      break;
    }
  }
  if (timeline.sampleTimesS.front() != 0.0 ||
      timeline.sampleTimesS.back() != timeline.totalTimeS) {
    fail("timeline_does_not_span_the_plan", "SIMULATION_FAILED");
  }

  // The identity is mandatory: an unbound replay is diagnostic only and must
  // not be accepted as evidence for a plan.
  if (timeline.inputFingerprint.empty() || planInputFingerprint.empty()) {
    fail("timeline_fingerprint_missing", "SIMULATION_FAILED");
  } else if (timeline.inputFingerprint != planInputFingerprint) {
    fail("timeline_fingerprint_mismatch", "SIMULATION_FAILED");
  }

  // Per-frame hard failures.
  for (std::size_t index = 0; index < timeline.frames.size(); ++index) {
    const auto& frame = timeline.frames[index];
    if (!frame.q.allFinite() || !FinitePose(frame.sensorPose) ||
        !std::isfinite(frame.timeS) || !std::isfinite(frame.cumulativeCoverage) ||
        !std::isfinite(frame.cumulativeCoverageDelta) ||
        !std::isfinite(frame.maxIncidenceRad)) {
      fail("frame_evidence_not_finite_" + std::to_string(index), "SIMULATION_FAILED");
      continue;
    }
    if (frame.sensorPoseStatus == "unknown") {
      verdict.warnings.emplace_back("sensor_pose_unknown_at_frame_" + std::to_string(index));
    }
    const bool relevant = !requirements.measurementOnly || frame.measurementActive;
    if (!relevant) continue;
    if (requirements.requireScannerEvidence) {
      const auto evidence = frame.evidence.find("measurability");
      if (evidence == frame.evidence.end() || !evidence->is_object() ||
          evidence->value("status", "") != "evaluated") {
        fail("scanner_evidence_missing_at_frame_" + std::to_string(index),
             "SIMULATION_FAILED");
      }
    }
    if (frame.collisionState >= 2) {
      verdict.hardFailureFrames += 1;
      fail("collision_at_frame_" + std::to_string(index), "SIMULATION_FAILED");
    }
    if (frame.reachabilityState == 1) {
      verdict.unreachableFrames += 1;
      fail("unreachable_at_frame_" + std::to_string(index), "SIMULATION_FAILED");
    }
    if (frame.q.size() == 0) {
      fail("empty_joint_vector_at_frame_" + std::to_string(index), "SIMULATION_FAILED");
    }
  }
  if (requirements.maxUnmeasurableSamples >= 0) {
    int maximum = 0;
    bool observed = false;
    for (const auto& summary : timeline.measurabilitySummary) {
      if (summary.size() != 3 || summary[2] < 0) continue;
      maximum = std::max(maximum, summary[2]);
      observed = true;
    }
    if (observed && maximum > requirements.maxUnmeasurableSamples) {
      fail("too_many_unmeasurable_samples", "SIMULATION_FAILED");
    }
  }

  // Coverage.
  if (!(verdict.coverage >= requirements.coverageThreshold)) {
    fail("coverage_below_threshold", "COVERAGE_SHORTFALL");
  }

  // Collision proof: an accepted status is the only way to `passed`.
  const bool proofAccepted =
      std::find(requirements.acceptedProofStatuses.begin(),
                requirements.acceptedProofStatuses.end(),
                timeline.proofStatus) != requirements.acceptedProofStatuses.end();
  if (timeline.proofStatus == "approximate" || timeline.proofStatus == "partial") {
    verdict.warnings.emplace_back("collision_proof_" + timeline.proofStatus);
    verdict.warnings.emplace_back("simulation_time_basis_" + timeline.timeBasis);
  } else if (!proofAccepted) {
    fail("collision_proof_unknown", "PROOF_INCOMPLETE");
  }

  if (!verdict.failures.empty()) {
    verdict.status = "failed";
    return verdict;
  }
  // The best a sampled collision proof may honestly claim (§8.4).
  verdict.status = proofAccepted ? "passed" : "passed_approximate";
  return verdict;
}

}  // namespace inspect_studio
