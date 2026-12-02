// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Plan input fingerprint and the export gate (GPU-first scanner design §7.2,
// §10.4). The gate is the ONLY place that decides whether a result may leave
// the application. It is deliberately dumb and total: every input is explicit,
// nothing is defaulted to "fine", and a missing answer blocks the export.
//
// Fail-closed rules (§10.4 / §10.5):
//   * a stale fingerprint blocks (PLAN_STALE);
//   * a simulation that did not pass blocks (SIMULATION_FAILED);
//   * incomplete collision/CCD proof blocks (PROOF_INCOMPLETE);
//   * a scanner that is not production ready blocks (CALIBRATION_UNVERIFIED);
//   * backend parity that was not proven blocks (BACKEND_PARITY_FAILED);
//   * coverage below the target threshold blocks (COVERAGE_SHORTFALL).

#ifndef INSPECT_EXPORT_GATE_H_
#define INSPECT_EXPORT_GATE_H_

#include "inspect/Types.h"

#include <string>
#include <vector>

namespace inspect_studio {

/// Design §7.2. Digests are "sha256:<hex>" strings; an empty digest is
/// "unknown" and never equals another digest.
struct PlanInputFingerprint {
  std::string schemaVersion = "1.0";
  std::string scannerCapabilityDigest;
  std::string targetSpecDigest;
  std::string samplingDigest;
  std::string workpieceDigest;
  std::string cellEnvironmentDigest;
  std::string robotToolDigest;
  std::string trackerDigest;
  std::string fidelityDigest;
  std::string plannerVersion;
  std::string backendSemanticVersion;
  int seed = 0;

  nlohmann::json ToJson() const;
  /// ``sha256:<hex>`` of :meth:`ToJson` in its canonical (sorted) form.
  ///
  /// This is the fingerprint's own identity, independent of any policy, and it
  /// is the *one* implementation: the Python controller stores this value as
  /// ``active_fingerprint_digest`` so a cache lookup in the GUI and a gate
  /// decision in the kernel can never disagree about "same inputs".
  std::string Digest() const;
  /// Stable cache key: the canonical JSON of every field plus the plan policy.
  /// Two fingerprints with the same key must produce the same plan.
  std::string CacheKey(const std::string& planPolicy = "production") const;

  /// Throws CONFIG_INVALID on a malformed digest (not `sha256:<64 hex>`),
  /// a missing planner/backend version, or a negative seed.
  void Validate() const;
};

/// Everything the gate needs, all explicit. Every field is an *answer*, never
/// a default: build it from the report, not from aspirations.
struct ExportGateInput {
  PlanInputFingerprint currentFingerprint;
  /// Fingerprint the result was produced with. Empty = no plan at all.
  PlanInputFingerprint resultFingerprint;
  std::string planState = "NO_PLAN";  // PLAN_READY | STALE | ...
  std::string planVersion;

  std::string simulationVerdict = "not_run";  // passed | passed_approximate | failed | not_run
  double globalCoverage = 0.0;
  double coverageThreshold = 1.0;

  std::string collisionProofStatus = "unknown";  // complete | approximate | sampled | unknown
  bool strictSweptCcd = false;
  std::vector<std::string> unmodeledEntities;

  std::string scannerCapabilityStatus = "unknown";  // configured | simulation_assumption | ...
  bool scannerProductionReady = false;

  std::string backendParity = "not_evaluated";  // passed | failed | not_evaluated
  bool backendParityRequired = true;

  bool calibrationVerified = false;
};

struct ExportGateDecision {
  bool allowed = false;
  /// Machine-readable blocking reasons, stable order (design §10.4):
  /// `strict_swept_ccd_unverified`, `plan_stale`, `simulation_failed`, ...
  std::vector<std::string> blockingReasons;
  /// Non-blocking remarks (partial proof accepted by policy, CPU fallback...).
  std::vector<std::string> warnings;
  /// ErrorCode name of the first blocking reason, for the CLI.
  std::string code = "ok";

  nlohmann::json ToJson() const;
};

/// Pure function: same input -> same decision, no I/O, no clock.
ExportGateDecision EvaluateExportGate(const ExportGateInput& input);

}  // namespace inspect_studio

#endif  // INSPECT_EXPORT_GATE_H_
