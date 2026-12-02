// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Deterministic simulation timeline and its gate (GPU-first scanner §8.1-§8.4).
//
// What this is
// ------------
// One immutable, reproducible sample of the planned motion: for every sample
// time the joint vector, the external-axis values, the sensor pose and the
// derived state (measurement active, cumulative coverage, collision state,
// reachability, worst incidence). The GUI *renders* this; it never recomputes a
// verdict on the render thread (§8.2 last sentence).
//
// What this is not
// ----------------
// It is not a proof. `proof_status` is copied from the trajectory and stays
// ``approximate`` / ``partial`` until strict swept CCD exists (§8.4). A timeline
// that validates therefore yields ``SIM_PASSED_APPROXIMATE``, not ``passed``.
//
// Sampling is fixed and deterministic: sample i is at ``i * total/(n-1)``, the
// joint vector is interpolated linearly between the surrounding waypoint times
// from the time law, and no value depends on wall-clock time or a random seed.

#ifndef INSPECT_SIMULATION_H_
#define INSPECT_SIMULATION_H_

#include "inspect/KinematicChain.h"
#include "inspect/Measurability.h"
#include "inspect/ScannerCapability.h"
#include "inspect/Scene.h"
#include "inspect/TimeParameterization.h"
#include "inspect/Trajectory.h"
#include "inspect/Types.h"

#include <cstddef>
#include <string>
#include <vector>

namespace inspect_studio {

/// Per-frame state (§8.1 `frames[]` plus the derived arrays).
struct SimulationFrame {
  double timeS = 0.0;
  VecXd q;
  DoubleVec externalAxisValues;
  Pose sensorPose;
  /// Index into `Trajectory::waypoints` the frame belongs to (the one it is
  /// travelling from) and the segment index (-1 at the last waypoint).
  int waypointIndex = 0;
  int segmentIndex = 0;
  bool measurementActive = false;
  double cumulativeCoverageDelta = 0.0;
  double cumulativeCoverage = 0.0;
  /// 0 = free, 1 = near, 2 = hit. Derived from the segment's sampled collision
  /// result; a segment is "hit" when the planner marked it blocked.
  int collisionState = 0;
  std::string collisionSource;  // "segment_sampled" / "unmodeled"
  double minDistanceMm = 0.0;   // 0 when unknown (never a fabricated clearance)
  int reachabilityState = 0;    // 0 = reachable, 1 = unreachable, 2 = unknown
  std::string reachabilityReason;
  double maxIncidenceRad = 0.0;
  std::string worstSampleId;
  /// Link frames and evidence are computed before the GUI sees the timeline.
  /// An empty link-frame array or `sensor_pose_status == "unknown"` is an
  /// explicit proof limit, never a renderer-side reconstruction opportunity.
  std::vector<Isometry3d> linkFrames;
  std::string sensorPoseStatus = "unknown";
  nlohmann::json fovGeometry = nlohmann::json::object();
  nlohmann::json evidence = nlohmann::json::object();

  nlohmann::json ToJson() const;
};

/// Immutable inputs used to derive every frame. `hasRobot` and
/// `hasScanner` are explicit because a timeline may be useful for replay
/// while still being ineligible for proof/export.
struct SimulationContext {
  bool hasRobot = false;
  KinematicChain robot;
  bool hasScanner = false;
  ScannerCapability scanner;
  bool hasScene = false;
  Scene scene;
  bool hasScannerSamples = false;
  SampleBatch scannerSamples;
  MeasurabilityPolicy scannerPolicy;
  std::string sceneFingerprint;
  nlohmann::json sceneEvidence = nlohmann::json::object();
};

/// Immutable, reproducible motion sample (§8.1).
struct SimulationTimeline {
  std::string schemaVersion = "1.0";
  std::string planVersion;
  /// Fingerprint of the inputs this timeline was built for. The gate compares it
  /// with the plan's fingerprint; a mismatch is `SIMULATION_FAILED`, never a
  /// warning.
  std::string inputFingerprint;
  double totalTimeS = 0.0;
  DoubleVec sampleTimesS;
  std::vector<SimulationFrame> frames;
  IntVec waypointIndex;
  std::vector<std::uint8_t> measurementActive;
  DoubleVec coverageDelta;
  /// best/degraded/unmeasurable counts per frame; -1 means "not computed for
  /// this run" (the measurability chain did not supply per-frame counts).
  std::vector<IntVec> measurabilitySummary;
  IntVec collisionState;
  IntVec reachabilityState;
  DoubleVec maxIncidenceRad;
  std::string proofStatus = "partial";
  StringVec proofLimits;
  std::string backendName = "cpu-ref-v1";
  std::string parityStatus = "not_evaluated";
  /// `complete` | `normalized` — whether `totalTimeS` is a real duration or a
  /// normalized placeholder because no trustworthy motion limits were supplied.
  std::string timeBasis = "normalized";

  /// ``sha256:<hex>`` of the canonical JSON, excluding the digest field itself.
  std::string Digest() const;
  nlohmann::json ToJson() const;
};

/// Sampling request. `sampleCount` is clamped to at least 2 so the timeline
/// always covers `[0, total]`.
struct TimelineSpec {
  /// Plan version the timeline belongs to. Copied verbatim so a timeline can
  /// never be attached to a different plan than the one it sampled.
  std::string planVersion;
  /// Fingerprint of the inputs the plan was built for (see
  /// `fingerprint_from_run`). Empty means "not proven", which the gate reports
  /// as a mismatch instead of assuming the best.
  std::string inputFingerprint;
  std::size_t sampleCount = 240;
  /// When `false` (or when the time law is unavailable) every sample time is
  /// normalized to `[0, 1]` and `timeBasis` is ``normalized``.
  bool useTimeLawS = true;

  nlohmann::json ToJson() const;
};

/// Builds the timeline from a trajectory and its time law.
///
/// Args:
///   trajectory: The plan to sample.
///   timing: `ComputeTimeLaw` result. `status != "ok"` (or `method == "off"`)
///       leaves the timeline normalized; it never invents a duration.
///   spec: Sampling density.
///
/// Returns:
///   A timeline whose `sampleTimesS` is strictly increasing and whose first and
///   last samples are exactly `0` and `totalTimeS`.
SimulationTimeline BuildSimulationTimeline(const Trajectory& trajectory,
                                           const MotionTiming& timing,
                                           const TimelineSpec& spec);

/// Context-aware overload. The three-argument overload remains for legacy
/// callers, but it marks interpolated sensor/FOV evidence unknown when no
/// kinematic/scanner context was supplied.
SimulationTimeline BuildSimulationTimeline(const Trajectory& trajectory,
                                           const MotionTiming& timing,
                                           const TimelineSpec& spec,
                                           const SimulationContext& context);

/// What the gate requires of a timeline (§8.4).
struct SimulationRequirements {
  double coverageThreshold = 1.0;
  /// Frames for which a collision or unreachable state is a hard failure.
  /// `measurementOnly` restricts it to frames where measurement is active.
  bool measurementOnly = true;
  /// Accepted proof statuses. `{"approximate", "partial"}` yields
  /// `passed_approximate`, which still blocks a production export.
  StringVec acceptedProofStatuses = {"complete"};
  /// Upper bound on tolerated unresolved unmeasurable samples; -1 disables.
  int maxUnmeasurableSamples = -1;
  /// Scanner-capable simulation must carry evaluated per-frame evidence. Legacy
  /// timelines keep this false for replay compatibility and remain diagnostic.
  bool requireScannerEvidence = false;

  nlohmann::json ToJson() const;
};

/// Verdict of the simulation gate.
struct SimulationVerdict {
  /// `passed` | `passed_approximate` | `failed` | `not_run`
  std::string status = "not_run";
  StringVec failures;
  StringVec warnings;
  std::string code = "ok";
  double coverage = 0.0;
  std::size_t hardFailureFrames = 0;
  std::size_t unreachableFrames = 0;
  std::string timelineDigest;

  bool Passed() const noexcept { return status == "passed" || status == "passed_approximate"; }
  nlohmann::json ToJson() const;
};

/// Validates a timeline against the requirements.
///
/// Args:
///   timeline: What `BuildSimulationTimeline` produced.
///   requirements: The gate's demands.
///   planInputFingerprint: Fingerprint of the inputs the plan was built for.
///       Compared with `timeline.inputFingerprint`; any difference fails the
///       gate, because a simulation of different inputs proves nothing about
///       this plan.
///
/// Returns:
///   A verdict. `passed_approximate` is the best a sampled collision proof can
///   honestly reach (design §8.4).
SimulationVerdict ValidateSimulationTimeline(
    const SimulationTimeline& timeline, const SimulationRequirements& requirements,
    const std::string& planInputFingerprint);

}  // namespace inspect_studio

#endif  // INSPECT_SIMULATION_H_
