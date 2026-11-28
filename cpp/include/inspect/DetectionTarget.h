// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Unified detection-target model and the three input adapters (architecture
// §4.2). Every adapter produces the same DetectionTarget{SamplePointSet,
// Tolerance} representation in world/base coordinates, unit mm.

#ifndef INSPECT_DETECTION_TARGET_H_
#define INSPECT_DETECTION_TARGET_H_

#include "inspect/Types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <set>
#include <string>
#include <vector>

namespace inspect_studio {

/// World-coordinate sample points with per-point normals, weights and stable
/// ids. All four arrays always have the same length.
struct SamplePointSet {
  Vec3Vec positions;
  Vec3Vec normals;
  DoubleVec weights;
  StringVec ids;

  std::size_t size() const noexcept { return positions.size(); }
  bool empty() const noexcept { return positions.empty(); }
};

/// Measurement requirements attached to a target. coverageThreshold is the
/// fraction (0, 1] of weighted samples that must be acquired.
struct Tolerance {
  double positionTolMm = 0.05;
  double angularTolRad = 0.35;
  double coverageThreshold = 1.0;

  bool IsValid() const noexcept {
    return std::isfinite(positionTolMm) && positionTolMm > 0.0 &&
           std::isfinite(angularTolRad) && angularTolRad > 0.0 &&
           std::isfinite(coverageThreshold) && coverageThreshold > 0.0 &&
           coverageThreshold <= 1.0;
  }
};

/// Normalised, validated detection target consumed by coverage evaluation.
struct DetectionTarget {
  std::string id;
  TargetKind kind = TargetKind::kCadFace;
  SamplePointSet samples;
  Tolerance tolerance;

  /// Cheap structural validation (architecture §4.2 rule 4).
  bool Validate() const noexcept { return ValidateError().empty(); }

  /// Human-readable first failure, empty when valid. Used by the CLI to emit
  /// a structured CONFIG_INVALID error before planning begins.
  std::string ValidateError() const noexcept {
    if (id.empty()) return "empty target id";
    if (samples.empty()) return "empty sample point set";
    const std::size_t n = samples.size();
    if (samples.normals.size() != n) return "normal count mismatch";
    if (samples.weights.size() != n) return "weight count mismatch";
    if (samples.ids.size() != n) return "sample id count mismatch";

    std::set<std::string> seen;
    for (std::size_t i = 0; i < n; ++i) {
      if (!samples.positions[i].allFinite()) return "non-finite sample position";
      if (!samples.normals[i].allFinite()) return "non-finite sample normal";
      const double norm = samples.normals[i].norm();
      if (!std::isfinite(norm) || std::abs(norm - 1.0) > 1e-6) {
        return "sample normal is not unit length";
      }
      if (!std::isfinite(samples.weights[i]) || samples.weights[i] <= 0.0) {
        return "sample weight must be finite and positive";
      }
      if (samples.ids[i].empty()) return "empty sample id";
      if (!seen.insert(samples.ids[i]).second) return "duplicate sample id";
    }
    if (!tolerance.IsValid()) return "invalid tolerance";
    return "";
  }

  nlohmann::json ToJson() const {
    nlohmann::json sample_json = nlohmann::json::array();
    for (std::size_t i = 0; i < samples.size(); ++i) {
      sample_json.push_back({
          {"id", samples.ids[i]},
          {"position_mm", {samples.positions[i].x(), samples.positions[i].y(),
                           samples.positions[i].z()}},
          {"normal", {samples.normals[i].x(), samples.normals[i].y(),
                      samples.normals[i].z()}},
          {"weight", samples.weights[i]},
      });
    }
    return {{"id", id},
            {"kind", std::string(TargetKindToString(kind))},
            {"samples", sample_json},
            {"tolerance",
             {{"position_tol_mm", tolerance.positionTolMm},
              {"angular_tol_rad", tolerance.angularTolRad},
              {"coverage_threshold", tolerance.coverageThreshold}}}};
  }
};

// ---------------------------------------------------------------------------
// Adapter input descriptors (all coordinates world/base frame, mm)
// ---------------------------------------------------------------------------

/// Input for CAD face / hole / point selection. For a hole the support points
/// lie on the cylindrical wall; for a face they span the selected surface.
struct CadFeatureSelection {
  std::string featureId = "cad_feature";
  TargetKind kind = TargetKind::kCadFace;
  Vec3Vec supportPoints;
  Vec3 normalHint = Vec3::UnitZ();
  Vec3 uDirection = Vec3::UnitX();
  double radiusMm = 0.0;   // cylinder radius, > 0 for holes
  double lengthMm = 0.0;   // cylinder axial length, > 0 for holes
};

/// Input for point-cloud ROI box selection. Provided normals are used when
/// present; otherwise they are estimated by local neighbourhood PCA.
struct PointCloudRegion {
  std::string regionId = "pcd_region";
  Vec3Vec points;
  Vec3Vec normals;  // optional, may be empty
  Vec3 sensorHint = Vec3::UnitZ();  // orients PCA normals toward the sensor
};

enum class ParametricShape { kPlane, kCircle, kCylinder, kPatch };

/// Input for analytic parameterised features.
struct ParametricFeatureSpec {
  std::string featureId = "parametric_feature";
  ParametricShape shape = ParametricShape::kPlane;
  Vec3 origin = Vec3::Zero();
  Vec3 axis = Vec3::UnitZ();        // plane normal / cylinder axis / circle normal
  Vec3 uDirection = Vec3::UnitX();  // in-plane reference direction
  double radiusMm = 10.0;
  double extentUMm = 40.0;
  double extentVMm = 30.0;
  double lengthMm = 20.0;
};

// ---------------------------------------------------------------------------
// Normaliser (three adapters, one deterministic pipeline)
// ---------------------------------------------------------------------------

/// Converts the three supported input modalities into a single validated
/// DetectionTarget representation. The seed is taken from configs/cell.json
/// and only affects stable-id derivation; sampling itself is fully
/// deterministic (stratified, no hidden state), so identical input yields
/// byte-identical output on every run.
class TargetNormalizer {
 public:
  explicit TargetNormalizer(std::uint64_t seed = kDefaultSeed) noexcept
      : seed_(seed) {}

  std::uint64_t seed() const noexcept { return seed_; }

  DetectionTarget FromCadFeature(const CadFeatureSelection& sel,
                                 const Tolerance& tol) const;
  DetectionTarget FromPointCloudRegion(const PointCloudRegion& roi,
                                       const Tolerance& tol) const;
  DetectionTarget FromParametricFeature(const ParametricFeatureSpec& params,
                                        const Tolerance& tol) const;

  /// Stable, collision-resistant id: "<prefix>:<kind-token>:<hex salt>".
  std::string MakeTargetId(const std::string& prefix,
                           const std::string& sourceId,
                           TargetKind kind) const;

 private:
  std::uint64_t seed_;
};

}  // namespace inspect_studio

#endif  // INSPECT_DETECTION_TARGET_H_
