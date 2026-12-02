// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// HeatmapDataset serialisation and digest (GPU-first scanner design §6.5).

#include "inspect/HeatmapDataset.h"

#include "inspect/Sha256.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace inspect_studio {

namespace {

 nlohmann::json Vec3Json(const std::array<double, 3>& value) {
  return nlohmann::json::array({value[0], value[1], value[2]});
}

/// Every field except `heatmap_digest`. ToJson() adds the digest and
/// Digest() hashes this form, which keeps the two from recursing into each
/// other.
nlohmann::json CanonicalJson(const HeatmapDataset& dataset) {
  nlohmann::json positions = nlohmann::json::array();
  for (const std::array<double, 3>& position : dataset.positionsMm) {
    positions.push_back(Vec3Json(position));
  }
  nlohmann::json normalJson = nlohmann::json::array();
  for (const std::array<double, 3>& normal : dataset.normals) {
    normalJson.push_back(Vec3Json(normal));
  }
  nlohmann::json classificationJson = nlohmann::json::array();
  for (MeasurabilityClass value : dataset.classification) {
    classificationJson.push_back(MeasurabilityClassToString(value));
  }
  nlohmann::json reasonJson = nlohmann::json::array();
  for (ReasonMask mask : dataset.reasonMask) reasonJson.push_back(mask);
  nlohmann::json selectedJson = nlohmann::json::array();
  for (const std::vector<std::string>& ids : dataset.selectedPoseIds) {
    selectedJson.push_back(nlohmann::json(ids));
  }

  return nlohmann::json{
      {"schema_version", HeatmapDataset::kSchemaVersion},
      {"plan_version", dataset.planVersion},
      {"target_spec_digest", dataset.targetSpecDigest},
      {"coordinate_frame", HeatmapDataset::kCoordinateFrame},
      {"unit", "mm"},
      {"sample_ids", dataset.sampleIds},
      {"positions_mm", positions},
      {"normals", normalJson},
      {"classification", classificationJson},
      {"quality_score", dataset.qualityScore},
      {"reason_mask_u64", reasonJson},
      {"primary_reason", dataset.primaryReason},
      {"best_worst_evidence_index", dataset.bestEvidenceIndex},
      {"coverage_count", dataset.coverageCount},
      {"selected_pose_ids", selectedJson},
      {"backend",
       {{"requested", dataset.backendRequested},
        {"effective", dataset.backendEffective},
        {"parity", dataset.backendParity}}},
      {"sampling_provenance",
       {{"source", dataset.samplingSource}, {"version", dataset.samplingVersion}}}};
}

}  // namespace

HeatmapDataset HeatmapDataset::FromBatch(const SampleBatch& samples,
                                         const MeasurabilityBatchResult& result) {
  samples.Validate();
  if (samples.ids.size() != result.verdicts.size() ||
      result.allPoseVerdicts.size() != samples.ids.size()) {
    throw InspectError(ErrorCode::kTargetInvalid,
                       "heatmap needs one aggregate verdict set per sample",
                       {{"samples", samples.ids.size()},
                        {"verdicts", result.verdicts.size()},
                        {"all_pose_verdicts", result.allPoseVerdicts.size()}});
  }
  HeatmapDataset dataset;
  dataset.sampleIds = samples.ids;
  dataset.positionsMm.reserve(samples.Size());
  for (const Vec3& position : samples.positionsWorldMm) {
    dataset.positionsMm.push_back({position.x(), position.y(), position.z()});
  }
  dataset.normals.reserve(samples.Size());
  for (const Vec3& normal : samples.normalsWorld) {
    const Vec3 unit = normal.normalized();
    dataset.normals.push_back({unit.x(), unit.y(), unit.z()});
  }
  dataset.classification.reserve(samples.Size());
  dataset.qualityScore.reserve(samples.Size());
  dataset.reasonMask.reserve(samples.Size());
  dataset.primaryReason.reserve(samples.Size());
  dataset.bestEvidenceIndex.reserve(samples.Size());
  dataset.coverageCount.reserve(samples.Size());
  dataset.selectedPoseIds.reserve(samples.Size());
  for (std::size_t sampleIndex = 0; sampleIndex < result.verdicts.size();
       ++sampleIndex) {
    const MeasurabilityVerdict& verdict = result.verdicts[sampleIndex];
    const std::vector<MeasurabilityVerdict>& poseVerdicts =
        result.allPoseVerdicts[sampleIndex];
    dataset.classification.push_back(verdict.classification);
    dataset.qualityScore.push_back(verdict.qualityScore);
    dataset.reasonMask.push_back(verdict.reasonMask);
    dataset.primaryReason.push_back(verdict.primaryReason);
    // The chain stores the whole evidence list per point; the heat map keeps
    // the first failing entry of the selected best pose for a deterministic
    // click-through explanation.
    std::int32_t index = -1;
    for (std::size_t i = 0; i < verdict.evidence.size(); ++i) {
      if (!verdict.evidence[i].passed) {
        index = static_cast<std::int32_t>(i);
        break;
      }
    }
    dataset.bestEvidenceIndex.push_back(index);

    std::vector<std::string> selectedPoseIds;
    for (const MeasurabilityVerdict& poseVerdict : poseVerdicts) {
      if (poseVerdict.Measurable()) selectedPoseIds.push_back(poseVerdict.poseId);
    }
    if ((selectedPoseIds.empty() && verdict.Measurable()) ||
        (!selectedPoseIds.empty() && !verdict.Measurable())) {
      throw InspectError(
          ErrorCode::kTargetInvalid,
          "best verdict is inconsistent with all-pose coverage aggregate",
          {{"sample_index", sampleIndex}});
    }
    dataset.coverageCount.push_back(
        static_cast<std::uint32_t>(selectedPoseIds.size()));
    dataset.selectedPoseIds.push_back(std::move(selectedPoseIds));
  }
  dataset.backendRequested =
      result.dispatch.contains("requested_backend")
          ? result.dispatch["requested_backend"].get<std::string>()
          : "cpu";
  dataset.backendEffective = result.backendName;
  dataset.backendParity =
      result.dispatch.contains("stage_parity") &&
              result.dispatch["stage_parity"].is_string()
          ? result.dispatch["stage_parity"].get<std::string>()
          : "not_evaluated";
  return dataset;
}

void HeatmapDataset::Validate() const {
  const std::size_t n = sampleIds.size();
  if (n == 0) {
    throw InspectError(ErrorCode::kTargetInvalid, "heatmap dataset is empty");
  }
  const auto mismatch = [&](const char* field, std::size_t size) {
    if (size != n) {
      throw InspectError(ErrorCode::kTargetInvalid,
                         "heatmap arrays must be index-parallel",
                         {{"field", field}, {"expected", n}, {"actual", size}});
    }
  };
  mismatch("positions_mm", positionsMm.size());
  mismatch("normals", normals.size());
  mismatch("classification", classification.size());
  mismatch("quality_score", qualityScore.size());
  mismatch("reason_mask_u64", reasonMask.size());
  mismatch("primary_reason", primaryReason.size());
  mismatch("best_worst_evidence_index", bestEvidenceIndex.size());
  mismatch("coverage_count", coverageCount.size());
  mismatch("selected_pose_ids", selectedPoseIds.size());
  for (std::size_t i = 0; i < n; ++i) {
    if (sampleIds[i].empty()) {
      throw InspectError(ErrorCode::kTargetInvalid, "heatmap sample id is empty",
                         {{"index", i}});
    }
    for (double value : positionsMm[i]) {
      if (!std::isfinite(value)) {
        throw InspectError(ErrorCode::kTargetInvalid,
                           "heatmap positions must be finite", {{"index", i}});
      }
    }
    double normalSquared = 0.0;
    for (double value : normals[i]) {
      if (!std::isfinite(value)) {
        throw InspectError(ErrorCode::kTargetInvalid,
                           "heatmap normals must be finite", {{"index", i}});
      }
      normalSquared += value * value;
    }
    if (!(normalSquared > 1e-24) ||
        std::abs(std::sqrt(normalSquared) - 1.0) > 1e-6) {
      throw InspectError(ErrorCode::kTargetInvalid,
                         "heatmap normals must be finite unit vectors",
                         {{"index", i}});
    }
    if (!std::isfinite(qualityScore[i]) || qualityScore[i] < 0.0 ||
        qualityScore[i] > 1.0) {
      throw InspectError(ErrorCode::kTargetInvalid,
                         "heatmap quality_score must lie in [0, 1]",
                         {{"index", i}, {"value", qualityScore[i]}});
    }
    const std::string expectedReason = PrimaryReasonName(reasonMask[i]);
    if (primaryReason[i] != expectedReason) {
      throw InspectError(ErrorCode::kTargetInvalid,
                         "heatmap primary_reason disagrees with reason_mask",
                         {{"index", i}, {"expected", expectedReason},
                          {"actual", primaryReason[i]}});
    }
    if (bestEvidenceIndex[i] < -1) {
      throw InspectError(ErrorCode::kTargetInvalid,
                         "heatmap evidence index must be -1 or non-negative",
                         {{"index", i}});
    }
    if (coverageCount[i] != selectedPoseIds[i].size()) {
      throw InspectError(ErrorCode::kTargetInvalid,
                         "coverage_count must equal selected_pose_ids length",
                         {{"index", i}});
    }
    std::vector<std::string> unique = selectedPoseIds[i];
    std::sort(unique.begin(), unique.end());
    if (std::adjacent_find(unique.begin(), unique.end()) != unique.end()) {
      throw InspectError(ErrorCode::kTargetInvalid,
                         "selected_pose_ids must not contain duplicates",
                         {{"index", i}});
    }
    for (const std::string& poseId : selectedPoseIds[i]) {
      if (poseId.empty()) {
        throw InspectError(ErrorCode::kTargetInvalid,
                           "selected_pose_ids must contain non-empty ids",
                           {{"index", i}});
      }
    }
    if (classification[i] == MeasurabilityClass::kUnmeasurable &&
        coverageCount[i] != 0) {
      throw InspectError(ErrorCode::kTargetInvalid,
                         "an unmeasurable sample must have coverage_count 0",
                         {{"index", i}});
    }
    if (classification[i] != MeasurabilityClass::kUnmeasurable &&
        coverageCount[i] == 0) {
      throw InspectError(ErrorCode::kTargetInvalid,
                         "a measurable sample must have positive coverage_count",
                         {{"index", i}});
    }
  }
}

nlohmann::json HeatmapDataset::ToJson() const {
  Validate();
  nlohmann::json canonical = CanonicalJson(*this);
  canonical["heatmap_digest"] = Digest();
  return canonical;
}

std::string HeatmapDataset::Digest() const {
  Validate();
  // Identity and provenance of the run are excluded: the digest answers "is
  // this the same heat map data", not "which plan produced it".
  nlohmann::json canonical = CanonicalJson(*this);
  canonical.erase("plan_version");
  return Sha256Hex(canonical.dump());
}

bool HeatmapDataset::SameVerdictsAs(const HeatmapDataset& other) const {
  if (sampleIds != other.sampleIds) return false;
  if (classification.size() != other.classification.size()) return false;
  for (std::size_t i = 0; i < classification.size(); ++i) {
    if (classification[i] != other.classification[i]) return false;
    if (reasonMask[i] != other.reasonMask[i]) return false;
  }
  return true;
}

}  // namespace inspect_studio
