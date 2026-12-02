// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Bindings for the plan fingerprint and the export gate (design §7.2, §10.4).

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "inspect/ExportGate.h"
#include "inspect/Types.h"

#include <string>

namespace py = pybind11;
using namespace inspect_studio;

namespace {

std::string Dump(const nlohmann::json& value) { return value.dump(); }

}  // namespace

void BindPlanGate(py::module_& m) {
  py::class_<PlanInputFingerprint>(m, "PlanInputFingerprint")
      .def(py::init<>())
      .def_readwrite("schema_version", &PlanInputFingerprint::schemaVersion)
      .def_readwrite("scanner_capability_digest",
                     &PlanInputFingerprint::scannerCapabilityDigest)
      .def_readwrite("target_spec_digest", &PlanInputFingerprint::targetSpecDigest)
      .def_readwrite("sampling_digest", &PlanInputFingerprint::samplingDigest)
      .def_readwrite("workpiece_digest", &PlanInputFingerprint::workpieceDigest)
      .def_readwrite("cell_environment_digest",
                     &PlanInputFingerprint::cellEnvironmentDigest)
      .def_readwrite("robot_tool_digest", &PlanInputFingerprint::robotToolDigest)
      .def_readwrite("tracker_digest", &PlanInputFingerprint::trackerDigest)
      .def_readwrite("fidelity_digest", &PlanInputFingerprint::fidelityDigest)
      .def_readwrite("planner_version", &PlanInputFingerprint::plannerVersion)
      .def_readwrite("backend_semantic_version",
                     &PlanInputFingerprint::backendSemanticVersion)
      .def_readwrite("seed", &PlanInputFingerprint::seed)
      .def("to_json", [](const PlanInputFingerprint& f) { return Dump(f.ToJson()); })
      .def("digest", &PlanInputFingerprint::Digest,
           "sha256 over the canonical JSON of every field: the fingerprint's "
           "own identity, policy independent.")
      .def("cache_key", &PlanInputFingerprint::CacheKey,
           py::arg("plan_policy") = "production",
           "Stable cache key over every fingerprint field + plan policy.")
      .def("validate", &PlanInputFingerprint::Validate,
           "Raise CONFIG_INVALID on a malformed digest, a missing version or a "
           "negative seed. An empty digest means 'not computed yet' and is legal.");

  py::class_<ExportGateInput>(m, "ExportGateInput")
      .def(py::init<>())
      .def_readwrite("current_fingerprint", &ExportGateInput::currentFingerprint)
      .def_readwrite("result_fingerprint", &ExportGateInput::resultFingerprint)
      .def_readwrite("plan_state", &ExportGateInput::planState)
      .def_readwrite("plan_version", &ExportGateInput::planVersion)
      .def_readwrite("simulation_verdict", &ExportGateInput::simulationVerdict)
      .def_readwrite("global_coverage", &ExportGateInput::globalCoverage)
      .def_readwrite("coverage_threshold", &ExportGateInput::coverageThreshold)
      .def_readwrite("collision_proof_status", &ExportGateInput::collisionProofStatus)
      .def_readwrite("strict_swept_ccd", &ExportGateInput::strictSweptCcd)
      .def_readwrite("unmodeled_entities", &ExportGateInput::unmodeledEntities)
      .def_readwrite("scanner_capability_status",
                     &ExportGateInput::scannerCapabilityStatus)
      .def_readwrite("scanner_production_ready",
                     &ExportGateInput::scannerProductionReady)
      .def_readwrite("backend_parity", &ExportGateInput::backendParity)
      .def_readwrite("backend_parity_required", &ExportGateInput::backendParityRequired)
      .def_readwrite("calibration_verified", &ExportGateInput::calibrationVerified);

  py::class_<ExportGateDecision>(m, "ExportGateDecision")
      .def(py::init<>())
      .def_readonly("allowed", &ExportGateDecision::allowed)
      .def_readonly("blocking_reasons", &ExportGateDecision::blockingReasons)
      .def_readonly("warnings", &ExportGateDecision::warnings)
      .def_readonly("code", &ExportGateDecision::code)
      .def("to_json", [](const ExportGateDecision& d) { return Dump(d.ToJson()); });

  m.def("evaluate_export_gate", &EvaluateExportGate, py::arg("input"),
        "Pure, total, fail-closed: every missing answer blocks the export. "
        "Blocking reasons come out in a stable order.");
}
