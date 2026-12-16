// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Deterministic normalisation of CAD features, point-cloud ROIs and analytic
// parameters into the unified DetectionTarget representation.

#include "inspect/DetectionTarget.h"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>

namespace inspect_studio {
namespace {

constexpr std::size_t kMinSamplesPerTarget = 4;
constexpr std::size_t kMaxSamplesPerTarget = 256;
constexpr std::size_t kMinGridSide = 2;
constexpr std::size_t kMaxGridSide = 16;
constexpr std::size_t kPcaNeighbours = 12;
constexpr double kPi = 3.14159265358979323846;

std::string Hex64(std::uint64_t value) {
  std::ostringstream stream;
  stream << std::hex << std::nouppercase << std::setw(16)
         << std::setfill('0') << value;
  return stream.str();
}

std::string PaddedIndex(std::size_t index) {
  std::ostringstream stream;
  stream << std::setw(4) << std::setfill('0') << index;
  return stream.str();
}

/// Tighter position/angle tolerance => denser sampling and higher weight.
/// Both factors are bounded to keep weights finite and comparable.
double WeightFromTolerance(const Tolerance& tolerance) {
  return 1.0 / ((1.0 + tolerance.positionTolMm) *
               (1.0 + tolerance.angularTolRad));
}

/// Nominal sampling stride derived from the position tolerance: a tighter
/// requirement produces a finer grid. Bounded to [1, 50] mm so pathological
/// tolerances cannot explode the sample count.
double NominalSpacing(const Tolerance& tolerance) {
  const double raw = 200.0 * tolerance.positionTolMm;
  return std::max(1.0, std::min(50.0, raw));
}

Vec3 SafeNormalized(const Vec3& vector, const Vec3& fallback) {
  if (!vector.allFinite() || vector.norm() < 1e-12) {
    Vec3 result = fallback;
    if (!result.allFinite() || result.norm() < 1e-12) {
      result = Vec3::UnitZ();
    }
    return result.normalized();
  }
  return vector.normalized();
}

void OrientToward(Vec3& normal, const Vec3& hint) {
  if (normal.dot(hint) < 0.0) normal = -normal;
}

/// Builds the final target: unit normals, per-point weights and stable ids.
/// Input order is preserved, so repeated runs are byte-identical.
DetectionTarget Finalize(const std::string& targetId, TargetKind kind,
                         const Vec3Vec& positions, const Vec3Vec& normals,
                         const Tolerance& tolerance) {
  DetectionTarget target;
  target.id = targetId;
  target.kind = kind;
  target.tolerance = tolerance;
  target.samples.positions = positions;

  const std::size_t count = positions.size();
  target.samples.normals.reserve(count);
  target.samples.weights.assign(count, WeightFromTolerance(tolerance));
  target.samples.ids.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    target.samples.normals.push_back(
        SafeNormalized(i < normals.size() ? normals[i] : Vec3::UnitZ(),
                       Vec3::UnitZ()));
    target.samples.ids.push_back(targetId + ":p" + PaddedIndex(i));
  }
  return target;
}

std::pair<std::size_t, std::size_t> ChooseGrid(double extentU, double extentV,
                                               const Tolerance& tolerance) {
  const double spacing = NominalSpacing(tolerance);
  auto side = [spacing](double extent) -> std::size_t {
    const double raw = std::ceil(std::max(0.0, extent) / spacing) + 1.0;
    return static_cast<std::size_t>(
        std::max<double>(kMinGridSide, std::min<double>(kMaxGridSide, raw)));
  };
  std::size_t nx = side(extentU);
  std::size_t ny = side(extentV);
  while (nx * ny > kMaxSamplesPerTarget && (nx > kMinGridSide || ny > kMinGridSide)) {
    if (nx >= ny && nx > kMinGridSide) {
      nx = std::max(kMinGridSide, nx / 2);
    } else if (ny > kMinGridSide) {
      ny = std::max(kMinGridSide, ny / 2);
    }
  }
  return {nx, ny};
}

/// Orthonormal in-plane basis around a surface normal.
void PlaneBasis(const Vec3& normal, const Vec3& preferredU, Vec3& u, Vec3& v) {
  const Vec3 n = SafeNormalized(normal, Vec3::UnitZ());
  Vec3 candidate = preferredU;
  if (!candidate.allFinite() || (candidate - n * candidate.dot(n)).norm() < 1e-9) {
    candidate = std::abs(n.x()) < 0.9 ? Vec3::UnitX() : Vec3::UnitY();
  }
  u = SafeNormalized(candidate - n * candidate.dot(n), Vec3::UnitX());
  v = SafeNormalized(n.cross(u), Vec3::UnitY());
}

Vec3 PcaNormal(const Vec3Vec& points, std::size_t index,
               const Vec3& sensorHint) {
  const std::size_t count = points.size();
  if (count < 3) return SafeNormalized(sensorHint, Vec3::UnitZ());

  // Deterministic neighbour ordering: squared distance, then original index.
  std::vector<std::pair<double, std::size_t>> distances;
  distances.reserve(count - 1);
  for (std::size_t j = 0; j < count; ++j) {
    if (j == index) continue;
    distances.emplace_back((points[j] - points[index]).squaredNorm(), j);
  }
  // Exclude the query point itself: never index past distances.size().
  const std::size_t neighbours = std::min(kPcaNeighbours, distances.size());
  std::sort(distances.begin(), distances.end(),
            [](const std::pair<double, std::size_t>& a,
               const std::pair<double, std::size_t>& b) {
              if (a.first != b.first) return a.first < b.first;
              return a.second < b.second;
            });

  Vec3 centroid = Vec3::Zero();
  for (std::size_t k = 0; k < neighbours; ++k) {
    centroid += points[distances[k].second];
  }
  centroid /= static_cast<double>(neighbours);

  Mat3 covariance = Mat3::Zero();
  for (std::size_t k = 0; k < neighbours; ++k) {
    const Vec3 delta = points[distances[k].second] - centroid;
    covariance += delta * delta.transpose();
  }
  covariance /= static_cast<double>(neighbours);

  Eigen::SelfAdjointEigenSolver<Mat3> solver(covariance);
  Vec3 normal = solver.eigenvectors().col(0);  // smallest eigenvalue = surface normal
  if (!normal.allFinite() || normal.norm() < 1e-12) {
    normal = SafeNormalized(sensorHint, Vec3::UnitZ());
  } else {
    normal.normalize();
  }
  OrientToward(normal, sensorHint);
  return normal;
}

/// Spatial-grid thinning: keep the first point falling in each cell. The
/// input iteration order is stable, so the result is reproducible.
std::vector<std::size_t> Decimate(const Vec3Vec& points, double spacing) {
  const double cell = std::max(0.1, spacing);
  std::map<std::array<int, 3>, std::size_t> occupied;
  std::vector<std::size_t> kept;
  for (std::size_t i = 0; i < points.size(); ++i) {
    const Vec3& p = points[i];
    if (!p.allFinite()) continue;
    std::array<int, 3> key = {
        static_cast<int>(std::floor(p.x() / cell)),
        static_cast<int>(std::floor(p.y() / cell)),
        static_cast<int>(std::floor(p.z() / cell))};
    if (occupied.emplace(key, i).second) kept.push_back(i);
    if (kept.size() >= kMaxSamplesPerTarget) break;
  }
  return kept;
}

}  // namespace

std::string TargetNormalizer::MakeTargetId(const std::string& prefix,
                                           const std::string& sourceId,
                                           TargetKind kind) const {
  const std::string tag = std::string(TargetKindToString(kind)) + "|" +
                          prefix + "|" + sourceId;
  return prefix + ":" + std::string(TargetKindToString(kind)) + ":" +
         Hex64(RngFactory(seed_).DeriveSalt(tag));
}

DetectionTarget TargetNormalizer::FromCadFeature(
    const CadFeatureSelection& selection, const Tolerance& tolerance) const {
  const std::string targetId =
      MakeTargetId("cad", selection.featureId, selection.kind);

  Vec3Vec positions;
  Vec3Vec normals;
  const Vec3 axis = SafeNormalized(selection.normalHint, Vec3::UnitZ());

  if (selection.kind == TargetKind::kCadPoint) {
    const Vec3Vec source = selection.supportPoints.empty()
                               ? Vec3Vec{Vec3::Zero()}
                               : selection.supportPoints;
    for (const Vec3& point : source) {
      if (!point.allFinite()) continue;
      positions.push_back(point);
      normals.push_back(axis);
    }
    if (positions.empty()) {
      positions.push_back(Vec3::Zero());
      normals.push_back(axis);
    }
    return Finalize(targetId, selection.kind, positions, normals, tolerance);
  }

  if (selection.kind == TargetKind::kCadHole) {
    Vec3 center = Vec3::Zero();
    for (const Vec3& point : selection.supportPoints) center += point;
    if (!selection.supportPoints.empty()) {
      center /= static_cast<double>(selection.supportPoints.size());
    }

    double radius = selection.radiusMm;
    if (!(radius > 0.0) && !selection.supportPoints.empty()) {
      for (const Vec3& point : selection.supportPoints) {
        const Vec3 radial = point - center - axis * (point - center).dot(axis);
        radius += radial.norm();
      }
      radius /= static_cast<double>(selection.supportPoints.size());
    }
    if (!(radius > 0.0)) radius = 5.0;

    const double length = selection.lengthMm > 0.0 ? selection.lengthMm : 10.0;
    Vec3 u = Vec3::Zero();
    Vec3 v = Vec3::Zero();
    PlaneBasis(axis, selection.uDirection, u, v);

    const std::size_t angles = 16;
    const std::size_t levels = 3;
    for (std::size_t level = 0; level < levels; ++level) {
      const double z = -length / 2.0 +
                       length * static_cast<double>(level) /
                           static_cast<double>(levels - 1);
      for (std::size_t i = 0; i < angles; ++i) {
        const double theta = 2.0 * kPi * static_cast<double>(i) /
                             static_cast<double>(angles);
        const Vec3 radial = u * std::cos(theta) + v * std::sin(theta);
        positions.push_back(center + axis * z + radial * radius);
        // Inner cylindrical wall: material normal points toward the axis.
        normals.push_back(-radial.normalized());
      }
    }
    return Finalize(targetId, selection.kind, positions, normals, tolerance);
  }

  // CAD face: derive an oriented bounding rectangle from the support points
  // and stratified-sample it. Falls back to the supplied hint when no support
  // points are available.
  Vec3 center = Vec3::Zero();
  for (const Vec3& point : selection.supportPoints) center += point;
  if (!selection.supportPoints.empty()) {
    center /= static_cast<double>(selection.supportPoints.size());
  }

  Vec3 u = Vec3::Zero();
  Vec3 v = Vec3::Zero();
  PlaneBasis(axis, selection.uDirection, u, v);
  double minU = 0.0, maxU = 0.0, minV = 0.0, maxV = 0.0;
  for (const Vec3& point : selection.supportPoints) {
    const Vec3 delta = point - center;
    const double du = delta.dot(u);
    const double dv = delta.dot(v);
    minU = std::min(minU, du);
    maxU = std::max(maxU, du);
    minV = std::min(minV, dv);
    maxV = std::max(maxV, dv);
  }
  if (selection.supportPoints.empty()) {
    minU = -20.0; maxU = 20.0; minV = -15.0; maxV = 15.0;
  }

  const std::pair<std::size_t, std::size_t> grid =
      ChooseGrid(maxU - minU, maxV - minV, tolerance);
  for (std::size_t iy = 0; iy < grid.second; ++iy) {
    const double fy = grid.second == 1 ? 0.5
                      : static_cast<double>(iy) / static_cast<double>(grid.second - 1);
    for (std::size_t ix = 0; ix < grid.first; ++ix) {
      const double fx = grid.first == 1 ? 0.5
                        : static_cast<double>(ix) / static_cast<double>(grid.first - 1);
      positions.push_back(center + u * (minU + (maxU - minU) * fx) +
                          v * (minV + (maxV - minV) * fy));
      normals.push_back(axis);
    }
  }
  return Finalize(targetId, selection.kind, positions, normals, tolerance);
}

DetectionTarget TargetNormalizer::FromPointCloudRegion(
    const PointCloudRegion& region, const Tolerance& tolerance) const {
  const std::string targetId =
      MakeTargetId("pcd", region.regionId, TargetKind::kPcdRegion);

  // Explicit ROI points are caller-supplied inspection targets, not a dense
  // surface to be thinned by the analytic 200*position_tol sampling stride.
  // That stride (clamped to 50 mm for a 0.5 mm tolerance) collapsed every
  // point of a 22 mm bearing ROI into a single grid cell and reported 100 %
  // coverage for one sample. Only coincident points are merged here; the
  // upper bound on samples is still enforced by Decimate.
  std::vector<std::size_t> indices = Decimate(region.points, 0.1);
  if (indices.empty()) {
    // Keep four deterministic representatives even for a degenerate ROI.
    const std::size_t count = std::min<std::size_t>(kMinSamplesPerTarget,
                                                    region.points.size());
    indices.resize(count);
    std::iota(indices.begin(), indices.end(), 0U);
  }

  Vec3Vec positions;
  Vec3Vec normals;
  positions.reserve(indices.size());
  normals.reserve(indices.size());
  for (std::size_t index : indices) {
    positions.push_back(region.points[index]);
    Vec3 normal;
    const bool provided =
        index < region.normals.size() && region.normals[index].allFinite() &&
        region.normals[index].norm() >= 1e-12;
    if (provided) {
      // Caller-supplied normals are authoritative. Orienting them toward the
      // sensor hint would flip an underside/back-face target to face the
      // scanner and report false coverage for a surface the scanner cannot
      // see. The hint only disambiguates PCA normals estimated when no normal
      // was provided (or the provided one is unusable).
      normal = region.normals[index].normalized();
    } else {
      normal = PcaNormal(region.points, index, region.sensorHint);
      normal = SafeNormalized(normal, region.sensorHint);
      OrientToward(normal, region.sensorHint);
    }
    normals.push_back(normal);
  }
  return Finalize(targetId, TargetKind::kPcdRegion, positions, normals,
                  tolerance);
}

DetectionTarget TargetNormalizer::FromParametricFeature(
    const ParametricFeatureSpec& params, const Tolerance& tolerance) const {
  const std::string targetId =
      MakeTargetId("param", params.featureId, TargetKind::kParametric);

  Vec3Vec positions;
  Vec3Vec normals;
  const Vec3 axis = SafeNormalized(params.axis, Vec3::UnitZ());
  Vec3 u = Vec3::Zero();
  Vec3 v = Vec3::Zero();
  PlaneBasis(axis, params.uDirection, u, v);

  switch (params.shape) {
    case ParametricShape::kCircle: {
      const std::size_t angles = 24;
      for (std::size_t i = 0; i < angles; ++i) {
        const double theta = 2.0 * kPi * static_cast<double>(i) /
                             static_cast<double>(angles);
        const Vec3 radial = u * std::cos(theta) + v * std::sin(theta);
        positions.push_back(params.origin + radial * params.radiusMm);
        normals.push_back(axis);
      }
      break;
    }
    case ParametricShape::kCylinder: {
      const std::size_t angles = 24;
      const std::size_t levels = 4;
      for (std::size_t level = 0; level < levels; ++level) {
        const double z = -params.lengthMm / 2.0 +
                         params.lengthMm * static_cast<double>(level) /
                             static_cast<double>(levels - 1);
        for (std::size_t i = 0; i < angles; ++i) {
          const double theta = 2.0 * kPi * static_cast<double>(i) /
                               static_cast<double>(angles);
          const Vec3 radial = u * std::cos(theta) + v * std::sin(theta);
          positions.push_back(params.origin + axis * z +
                              radial * params.radiusMm);
          normals.push_back(radial);  // external cylinder: outward
        }
      }
      break;
    }
    case ParametricShape::kPlane:
    case ParametricShape::kPatch:
    default: {
      const std::pair<std::size_t, std::size_t> grid =
          ChooseGrid(params.extentUMm, params.extentVMm, tolerance);
      for (std::size_t iy = 0; iy < grid.second; ++iy) {
        const double fy = static_cast<double>(iy) /
                          static_cast<double>(grid.second - 1) - 0.5;
        for (std::size_t ix = 0; ix < grid.first; ++ix) {
          const double fx = static_cast<double>(ix) /
                            static_cast<double>(grid.first - 1) - 0.5;
          positions.push_back(params.origin + u * (fx * params.extentUMm) +
                              v * (fy * params.extentVMm));
          normals.push_back(axis);
        }
      }
      break;
    }
  }
  return Finalize(targetId, TargetKind::kParametric, positions, normals,
                  tolerance);
}

}  // namespace inspect_studio
