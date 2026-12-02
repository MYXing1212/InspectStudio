// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Heatmap data model (GPU-first scanner design §6.5).
//
// Open3D and the GUI consume THIS model and never re-derive a colour from
// geometry: green/yellow/red is a UI mapping of `classification` and
// `reasonMask`, not a measurement. `schema_version` is the wire contract and
// every array is index-parallel, so a consumer can zip them without guessing.

#ifndef INSPECT_HEATMAP_DATASET_H_
#define INSPECT_HEATMAP_DATASET_H_

#include "inspect/Measurability.h"
#include "inspect/Types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace inspect_studio {

/// One row per sample, in the order the target spec produced them.
struct HeatmapDataset {
  /// Wire contract for the JSON/array layout below.
  static constexpr const char* kSchemaVersion = "1.0";
  static constexpr const char* kCoordinateFrame = "base";

  std::string planVersion;
  std::string targetSpecDigest;
  std::string samplingSource;  // cad_face | point_cloud_region | parametric_feature | reference_only
  std::string samplingVersion;
  std::string backendRequested = "cpu";
  std::string backendEffective = "cpu-ref-v1";
  std::string backendParity = "not_evaluated";

  std::vector<std::string> sampleIds;
  std::vector<std::array<double, 3>> positionsMm;
  std::vector<std::array<double, 3>> normals;
  std::vector<MeasurabilityClass> classification;
  std::vector<double> qualityScore;
  std::vector<ReasonMask> reasonMask;
  std::vector<std::string> primaryReason;
  /// Index into `bestWorstEvidence`-style evidence per sample; -1 = none.
  std::vector<std::int32_t> bestEvidenceIndex;
  /// How many poses could measure the point (coverage count, §6.5).
  std::vector<std::uint32_t> coverageCount;
  /// Pose ids that measured the point, per sample (variable length -> nested).
  std::vector<std::vector<std::string>> selectedPoseIds;

  std::size_t Size() const noexcept { return sampleIds.size(); }

  /// Builds the dataset from a batch result; `positions`/`normals` must be the
  /// same samples in the same order.
  static HeatmapDataset FromBatch(const SampleBatch& samples,
                                  const MeasurabilityBatchResult& result);

  /// Throws TARGET_INVALID when any array is not index-parallel.
  void Validate() const;

  /// Pure function: no clock, no host, no absolute path. Sorted keys.
  nlohmann::json ToJson() const;

  /// "sha256:<hex>" over ToJson() without `heatmap_digest`/`plan_version`
  /// (a new plan version must not change the shape of the data it names).
  std::string Digest() const;

  /// True when every sample is classified the same as `other` with the same
  /// mask; used by the CPU/GPU parity gate (§9.5).
  bool SameVerdictsAs(const HeatmapDataset& other) const;
};

}  // namespace inspect_studio

#endif  // INSPECT_HEATMAP_DATASET_H_
