// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// PlanInputFingerprint and the export gate (design §7.2, §10.4).
//
// Ordering of the blocking reasons is fixed so two runs of the same input
// produce the same report byte for byte.

#include "inspect/ExportGate.h"

#include "inspect/Sha256.h"

#include <algorithm>
#include <cctype>

namespace inspect_studio {

namespace {

bool IsDigest(const std::string& value) {
  constexpr const char* kPrefix = "sha256:";
  const std::string prefix(kPrefix);
  if (value.size() != prefix.size() + 64) return false;
  if (value.compare(0, prefix.size(), prefix) != 0) return false;
  for (std::size_t i = prefix.size(); i < value.size(); ++i) {
    const unsigned char character = static_cast<unsigned char>(value[i]);
    if (!std::isxdigit(character)) return false;
  }
  return true;
}

InspectError Invalid(const std::string& field, const std::string& message) {
  return InspectError(ErrorCode::kConfigInvalid, message, {{"field", field}});
}

bool HasCompleteFingerprint(const PlanInputFingerprint& fingerprint) {
  return !fingerprint.scannerCapabilityDigest.empty() &&
         !fingerprint.targetSpecDigest.empty() &&
         !fingerprint.samplingDigest.empty() &&
         !fingerprint.workpieceDigest.empty() &&
         !fingerprint.cellEnvironmentDigest.empty() &&
         !fingerprint.robotToolDigest.empty() &&
         !fingerprint.trackerDigest.empty() &&
         !fingerprint.fidelityDigest.empty();
}

}  // namespace

nlohmann::json PlanInputFingerprint::ToJson() const {
  return {{"schema_version", schemaVersion},
          {"scanner_capability_digest", scannerCapabilityDigest},
          {"target_spec_digest", targetSpecDigest},
          {"sampling_digest", samplingDigest},
          {"workpiece_digest", workpieceDigest},
          {"cell_environment_digest", cellEnvironmentDigest},
          {"robot_tool_digest", robotToolDigest},
          {"tracker_digest", trackerDigest},
          {"fidelity_digest", fidelityDigest},
          {"planner_version", plannerVersion},
          {"backend_semantic_version", backendSemanticVersion},
          {"seed", seed}};
}

std::string PlanInputFingerprint::Digest() const { return Sha256Hex(ToJson().dump()); }

std::string PlanInputFingerprint::CacheKey(const std::string& planPolicy) const {
  nlohmann::json key = ToJson();
  key["plan_policy"] = planPolicy;
  return Sha256Hex(key.dump());
}

void PlanInputFingerprint::Validate() const {
  const std::pair<const char*, const std::string*> digests[] = {
      {"scanner_capability_digest", &scannerCapabilityDigest},
      {"target_spec_digest", &targetSpecDigest},
      {"sampling_digest", &samplingDigest},
      {"workpiece_digest", &workpieceDigest},
      {"cell_environment_digest", &cellEnvironmentDigest},
      {"robot_tool_digest", &robotToolDigest},
      {"tracker_digest", &trackerDigest},
      {"fidelity_digest", &fidelityDigest}};
  for (const auto& entry : digests) {
    // Empty means "not computed yet" and is legal for an input that is still
    // being assembled; a non-empty value must be a real digest.
    if (!entry.second->empty() && !IsDigest(*entry.second)) {
      throw Invalid(entry.first,
                    std::string(entry.first) +
                        " must be 'sha256:<64 hex>' or empty");
    }
  }
  if (plannerVersion.empty()) {
    throw Invalid("planner_version", "planner_version must be non-empty");
  }
  if (backendSemanticVersion.empty()) {
    throw Invalid("backend_semantic_version",
                  "backend_semantic_version must be non-empty");
  }
  if (seed < 0) throw Invalid("seed", "seed must be non-negative");
}

nlohmann::json ExportGateDecision::ToJson() const {
  return {{"allowed", allowed},
          {"blocking_reasons", blockingReasons},
          {"warnings", warnings},
          {"code", code}};
}

ExportGateDecision EvaluateExportGate(const ExportGateInput& input) {
  ExportGateDecision decision;

  const auto block = [&decision](const std::string& reason,
                                 const std::string& code) {
    decision.blockingReasons.push_back(reason);
    if (decision.code == "ok") decision.code = code;
  };

  // Fingerprints are assembled incrementally, but a production decision may
  // only compare complete, valid domains. Empty domains must never hash to a
  // shared cache key and therefore never count as equal.
  const auto checkFingerprint = [&decision, &block](
      const PlanInputFingerprint& fingerprint, const char* label) {
    try {
      fingerprint.Validate();
    } catch (const InspectError&) {
      block(std::string(label) + "_invalid", "CONFIG_INVALID");
      return false;
    }
    if (!HasCompleteFingerprint(fingerprint)) {
      block(std::string(label) + "_incomplete", "PLAN_REQUIRED");
      return false;
    }
    return true;
  };
  const bool currentFingerprintComplete =
      checkFingerprint(input.currentFingerprint, "current_fingerprint");
  const bool resultFingerprintComplete =
      checkFingerprint(input.resultFingerprint, "result_fingerprint");

  // 1. There must be a plan at all.
  if (input.planState == "NO_PLAN" || input.resultFingerprint.plannerVersion.empty()) {
    block("no_plan", "PLAN_REQUIRED");
  } else if (input.planState == "STALE") {
    block("plan_stale", "PLAN_STALE");
  } else if (input.planState != "PLAN_READY") {
    // PLANNING / REPLAN_FAILED / unknown: never export a half-built result.
    block("plan_not_ready", "PLAN_REQUIRED");
  }

  // 2. The result must correspond to the inputs the user is looking at.
  if (input.planState != "STALE" && currentFingerprintComplete &&
      resultFingerprintComplete &&
      input.currentFingerprint.CacheKey() != input.resultFingerprint.CacheKey()) {
    block("plan_stale", "PLAN_STALE");
  }

  // 3. Simulation verdict: approximate passes are diagnostic artifacts only.
  if (input.simulationVerdict == "failed") {
    block("simulation_failed", "SIMULATION_FAILED");
  } else if (input.simulationVerdict == "passed_approximate") {
    decision.warnings.emplace_back("simulation_passed_approximate");
    block("simulation_passed_approximate", "SIMULATION_FAILED");
  } else if (input.simulationVerdict != "passed") {
    block("simulation_not_run", "SIMULATION_FAILED");
  }

  // 4. Coverage target.
  if (!(input.globalCoverage >= input.coverageThreshold)) {
    block("coverage_shortfall", "COVERAGE_SHORTFALL");
  }

  // 5. Collision proof: approximate and sampled results are diagnostics only.
  if (input.collisionProofStatus == "complete") {
    if (!input.strictSweptCcd) {
      // A "complete" discrete proof without swept CCD is not a complete proof.
      block("strict_swept_ccd_unverified", "PROOF_INCOMPLETE");
    }
  } else if (input.collisionProofStatus == "approximate" ||
             input.collisionProofStatus == "sampled") {
    const std::string status = input.collisionProofStatus;
    decision.warnings.emplace_back("collision_proof_" + status);
    block("collision_proof_" + status, "PROOF_INCOMPLETE");
    if (!input.unmodeledEntities.empty()) {
      block("collision_scope_incomplete", "PROOF_INCOMPLETE");
    }
  } else {
    block("collision_proof_unknown", "PROOF_INCOMPLETE");
  }

  // 6. Scanner capability and calibration are independent production facts.
  if (!input.scannerProductionReady ||
      input.scannerCapabilityStatus != "configured") {
    block("scanner_capability_unverified", "CALIBRATION_UNVERIFIED");
  }
  if (input.scannerCapabilityStatus == "invalid") {
    block("scanner_capability_invalid", "CONFIG_INVALID");
  }

  // 7. Calibration must be verified for a production export.
  if (!input.calibrationVerified) {
    block("calibration_unverified", "CALIBRATION_UNVERIFIED");
  }

  // 8. Backend parity is always required for production, even if a caller
  //    labels it optional for a diagnostic run.
  if (input.backendParity == "failed") {
    block("backend_parity_failed", "BACKEND_PARITY_FAILED");
  } else if (input.backendParity != "passed") {
    block("backend_parity_not_proven", "BACKEND_PARITY_FAILED");
  }

  // Stable, de-duplicated order.
  std::vector<std::string> unique;
  for (const std::string& reason : decision.blockingReasons) {
    if (std::find(unique.begin(), unique.end(), reason) == unique.end()) {
      unique.push_back(reason);
    }
  }
  decision.blockingReasons = std::move(unique);
  decision.allowed = decision.blockingReasons.empty();
  if (!decision.allowed && decision.code == "ok") {
    decision.code = "EXPORT_BLOCKED";
  }
  return decision;
}

}  // namespace inspect_studio
