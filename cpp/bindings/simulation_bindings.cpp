// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Python surface of the deterministic simulation timeline (design §8).

#include "inspect/Simulation.h"

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string>

namespace py = pybind11;
using namespace inspect_studio;

namespace {

std::string Dump(const nlohmann::json& json) { return json.dump(); }

TimelineSpec MakeSpec(std::string planVersion, std::string inputFingerprint,
                      std::size_t sampleCount, bool useTimeLawS) {
  TimelineSpec spec;
  spec.planVersion = std::move(planVersion);
  spec.inputFingerprint = std::move(inputFingerprint);
  spec.sampleCount = sampleCount;
  spec.useTimeLawS = useTimeLawS;
  return spec;
}

}  // namespace

void BindSimulation(py::module_& m) {
  py::class_<SimulationFrame>(m, "SimulationFrame")
      .def_readonly("time_s", &SimulationFrame::timeS)
      .def_property_readonly("q_rad", [](const SimulationFrame& frame) {
        std::vector<double> values;
        values.reserve(static_cast<std::size_t>(frame.q.size()));
        for (Eigen::Index index = 0; index < frame.q.size(); ++index) {
          values.push_back(frame.q[index]);
        }
        return values;
      })
      .def_readonly("external_axis_values", &SimulationFrame::externalAxisValues)
      .def_readonly("sensor_pose", &SimulationFrame::sensorPose)
      .def_readonly("waypoint_index", &SimulationFrame::waypointIndex)
      .def_readonly("segment_index", &SimulationFrame::segmentIndex)
      .def_readonly("measurement_active", &SimulationFrame::measurementActive)
      .def_readonly("cumulative_coverage", &SimulationFrame::cumulativeCoverage)
      .def_readonly("coverage_delta", &SimulationFrame::cumulativeCoverageDelta)
      .def_readonly("collision_state", &SimulationFrame::collisionState)
      .def_readonly("collision_source", &SimulationFrame::collisionSource)
      .def_readonly("min_distance_mm", &SimulationFrame::minDistanceMm)
      .def_readonly("reachability_state", &SimulationFrame::reachabilityState)
      .def_readonly("reachability_reason", &SimulationFrame::reachabilityReason)
      .def_readonly("max_incidence_rad", &SimulationFrame::maxIncidenceRad)
      .def_readonly("worst_sample_id", &SimulationFrame::worstSampleId)
      .def_readonly("sensor_pose_status", &SimulationFrame::sensorPoseStatus)
      .def_property_readonly("link_frames", [](const SimulationFrame& frame) {
        std::vector<Eigen::Matrix4d> values;
        values.reserve(frame.linkFrames.size());
        for (const auto& link : frame.linkFrames) values.push_back(link.matrix());
        return values;
      })
      .def_property_readonly("fov_geometry_json", [](const SimulationFrame& frame) {
        return Dump(frame.fovGeometry);
      })
      .def_property_readonly("evidence_json", [](const SimulationFrame& frame) {
        return Dump(frame.evidence);
      })
      .def("to_json", [](const SimulationFrame& frame) { return Dump(frame.ToJson()); });

  py::class_<TimelineSpec>(m, "TimelineSpec")
      .def(py::init(&MakeSpec), py::arg("plan_version") = "",
           py::arg("input_fingerprint") = "", py::arg("sample_count") = 240,
           py::arg("use_time_law_s") = true)
      .def_readwrite("plan_version", &TimelineSpec::planVersion)
      .def_readwrite("input_fingerprint", &TimelineSpec::inputFingerprint)
      .def_readwrite("sample_count", &TimelineSpec::sampleCount)
      .def_readwrite("use_time_law_s", &TimelineSpec::useTimeLawS)
      .def("to_json", [](const TimelineSpec& spec) { return Dump(spec.ToJson()); });

  py::class_<SimulationContext>(m, "SimulationContext")
      .def(py::init<>())
      .def_readwrite("has_robot", &SimulationContext::hasRobot)
      .def_readwrite("robot", &SimulationContext::robot)
      .def_readwrite("has_scanner", &SimulationContext::hasScanner)
      .def_readwrite("scanner", &SimulationContext::scanner)
      .def_readwrite("has_scene", &SimulationContext::hasScene)
      .def_readwrite("scene", &SimulationContext::scene)
      .def_readwrite("has_scanner_samples", &SimulationContext::hasScannerSamples)
      .def_readwrite("scanner_samples", &SimulationContext::scannerSamples)
      .def_readwrite("scanner_policy", &SimulationContext::scannerPolicy)
      .def_readwrite("scene_fingerprint", &SimulationContext::sceneFingerprint)
      .def_property("scene_evidence_json",
                    [](const SimulationContext& context) {
                      return Dump(context.sceneEvidence);
                    },
                    [](SimulationContext& context, const std::string& text) {
                      context.sceneEvidence = nlohmann::json::parse(text);
                    });

  py::class_<SimulationTimeline>(m, "SimulationTimeline")
      .def_readonly("schema_version", &SimulationTimeline::schemaVersion)
      .def_readonly("plan_version", &SimulationTimeline::planVersion)
      .def_readonly("input_fingerprint", &SimulationTimeline::inputFingerprint)
      .def_readonly("total_time_s", &SimulationTimeline::totalTimeS)
      .def_readonly("time_basis", &SimulationTimeline::timeBasis)
      // The arrays below are writable on purpose: a timeline can arrive from
      // disk, and the measurability summary is filled by the chain *after* the
      // timeline is sampled. The gate validates whatever it is handed instead of
      // trusting a constructor.
      .def_readwrite("sample_times_s", &SimulationTimeline::sampleTimesS)
      .def_readwrite("frames", &SimulationTimeline::frames)
      .def_readwrite("waypoint_index", &SimulationTimeline::waypointIndex)
      .def_readwrite("measurement_active", &SimulationTimeline::measurementActive)
      .def_readwrite("coverage_delta", &SimulationTimeline::coverageDelta)
      .def_readwrite("collision_state", &SimulationTimeline::collisionState)
      .def_readwrite("reachability_state", &SimulationTimeline::reachabilityState)
      .def_readwrite("max_incidence_rad", &SimulationTimeline::maxIncidenceRad)
      .def_readwrite("measurability_summary", &SimulationTimeline::measurabilitySummary)
      .def_readwrite("proof_status", &SimulationTimeline::proofStatus)
      .def_readwrite("proof_limits", &SimulationTimeline::proofLimits)
      .def_readwrite("backend_name", &SimulationTimeline::backendName)
      .def_readwrite("parity_status", &SimulationTimeline::parityStatus)
      .def("digest", &SimulationTimeline::Digest,
           "sha256 over the canonical JSON of every frame: two identical runs "
           "produce the same digest, and any change produces a new one.")
      .def("to_json", [](const SimulationTimeline& timeline) { return Dump(timeline.ToJson()); });

  py::class_<SimulationRequirements>(m, "SimulationRequirements")
      .def(py::init<>())
      .def_readwrite("coverage_threshold", &SimulationRequirements::coverageThreshold)
      .def_readwrite("measurement_only", &SimulationRequirements::measurementOnly)
      .def_readwrite("accepted_proof_statuses",
                     &SimulationRequirements::acceptedProofStatuses)
      .def_readwrite("max_unmeasurable_samples",
                     &SimulationRequirements::maxUnmeasurableSamples)
      .def_readwrite("require_scanner_evidence",
                     &SimulationRequirements::requireScannerEvidence)
      .def("to_json",
           [](const SimulationRequirements& requirements) { return Dump(requirements.ToJson()); });

  py::class_<SimulationVerdict>(m, "SimulationVerdict")
      .def_readonly("status", &SimulationVerdict::status)
      .def_readonly("failures", &SimulationVerdict::failures)
      .def_readonly("warnings", &SimulationVerdict::warnings)
      .def_readonly("code", &SimulationVerdict::code)
      .def_readonly("coverage", &SimulationVerdict::coverage)
      .def_readonly("hard_failure_frames", &SimulationVerdict::hardFailureFrames)
      .def_readonly("unreachable_frames", &SimulationVerdict::unreachableFrames)
      .def_readonly("timeline_digest", &SimulationVerdict::timelineDigest)
      .def("passed", &SimulationVerdict::Passed)
      .def("to_json", [](const SimulationVerdict& verdict) { return Dump(verdict.ToJson()); });

  m.def("build_simulation_timeline",
        [](const Trajectory& trajectory, const MotionTiming& timing,
           const TimelineSpec& spec) {
          return BuildSimulationTimeline(trajectory, timing, spec);
        },
        py::arg("trajectory"), py::arg("timing"), py::arg("spec"),
        "Deterministic fixed sampling without optional derivation context.");
  m.def("build_simulation_timeline",
        [](const Trajectory& trajectory, const MotionTiming& timing,
           const TimelineSpec& spec, const SimulationContext& context) {
          return BuildSimulationTimeline(trajectory, timing, spec, context);
        },
        py::arg("trajectory"), py::arg("timing"), py::arg("spec"),
        py::arg("context"),
        "Deterministic sampling with immutable robot/scanner context; all "
        "frame transforms and FOV metadata are derived before rendering.");
  m.def("validate_simulation_timeline", &ValidateSimulationTimeline,
        py::arg("timeline"), py::arg("requirements"), py::arg("plan_input_fingerprint"),
        "Simulation gate (§8.4). Best honest result with a sampled collision "
        "proof is 'passed_approximate', which still blocks a production export.");
}
