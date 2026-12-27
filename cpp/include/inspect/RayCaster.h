// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Dependency-free BVH ray caster for exact line-of-sight / occlusion queries.
//
// The Studio's stereo tracker and coverage overlays cast thousands of short
// rays per robot pose against the drawn cell (workpiece, obstacles, arm links,
// scanner body).  Building a fresh Embree scene per pose was orders of
// magnitude slower than the rays themselves, so the kernel owns a compact
// flattened-BVH implementation (idea shared with cpp/src/CollisionChecker.cpp,
// D14: self-built BVH, zero third-party dependency).  Geometry is consumed as
// plain Eigen arrays; the kernel never depends on Open3D.

#ifndef INSPECT_RAY_CASTER_H_
#define INSPECT_RAY_CASTER_H_

#include <Eigen/Core>

#include <cstddef>
#include <vector>

namespace inspect_studio {

/// Static triangle-soup ray caster: nearest hit distance along a unit ray.
///
/// Semantics (kept identical to the previous Embree-backed wrapper):
///   * ``FirstHit(origin, targets)`` returns, for every target point, the
///     distance from ``origin`` to the first triangle hit by the unit ray
///     towards that target, or +infinity when the ray leaves the scene.
///   * Triangles are two-sided; hits at t = 0 are ignored.
///   * Degenerate triangles never report a hit.
enum class SegmentStatus {
  kClear = 0,           ///< no triangle blocks the open segment
  kBlocked = 1,         ///< a triangle blocks it before the endpoint
  kBudgetExhausted = 2  ///< triangle-test budget ran out first (fail-closed)
};

class RayCaster {
 public:
  RayCaster() = default;

  /// Copies and indexes the triangle soup.  ``vertices`` is (N, 3) in mm,
  /// ``triangles`` is (M, 3) with vertex indices.  Indices that fall outside
  /// the vertex array are dropped; an empty result leaves the caster empty.
  void Build(const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, 3>>& vertices,
             const Eigen::Ref<const Eigen::Matrix<int, Eigen::Dynamic, 3>>& triangles);

  /// Distance to the first hit for each unit ray ``normalize(target - origin)``.
  /// Returns a vector of size ``targets.rows()`` (NaN-free, +inf when clear).
  Eigen::VectorXd FirstHit(
      const Eigen::Vector3d& origin,
      const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, 3>>& targets) const;

  /// Exact early-exit form of :meth:`FirstHit` for a single ray: true iff the
  /// nearest hit distance along the unit ray is strictly below ``maxDistance``
  /// (the same determinant/barycentric/t window as ``CastRay``, but traversal
  /// stops at the first blocking triangle instead of finishing the nearest-hit
  /// search).  Used by visibility checks that only compare against a limit.
  bool AnyHitBefore(const Eigen::Vector3d& origin,
                    const Eigen::Vector3d& direction,
                    double maxDistance) const;

  /// Per-target form of :meth:`AnyHitBefore` on the raw target points, exactly
  /// equivalent to ``FirstHit(origin, targets) < thresholds`` elementwise.
  Eigen::VectorXi AnyHitBeforeTargets(
      const Eigen::Vector3d& origin,
      const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, 3>>& targets,
      const Eigen::Ref<const Eigen::VectorXd>& thresholds) const;

  /// True when a triangle blocks the unit ray ``direction`` strictly before
  /// ``maxDistance``, using the exact predicate of the brute-force
  /// ``CoverageEvaluator.h`` / ``RayHitsMesh`` (two-sided Moeller-Trumbore with
  /// the same 1e-12 determinant guard, 1e-9 barycentric tolerance and
  /// ``1e-6 < t < maxDistance`` window).  Only the BVH pruning is new, so a
  /// caller gets the brute-force verdict without scanning every triangle.
  bool BlockedBefore(const Eigen::Vector3d& origin,
                     const Eigen::Vector3d& direction,
                     double maxDistance) const;

  /// Occlusion query on the segment ``[from, to]`` with the kernel's exact
  /// endpoint rule (a hit at the far endpoint belongs to the sample's own
  /// surface, not an occluder).  ``*tests`` is charged per triangle test and
  /// aborts with ``kBudgetExhausted`` once it reaches ``budget``, so the
  /// fail-closed proof contract of the kernel's brute-force cast is kept while
  /// the BVH prunes triangles that cannot intersect the segment.
  SegmentStatus BlockedSegment(const Eigen::Vector3d& from,
                               const Eigen::Vector3d& to, std::size_t budget,
                               std::size_t* tests) const;

  std::size_t triangle_count() const noexcept { return tris_.size(); }
  std::size_t node_count() const noexcept { return nodes_.size(); }
  bool empty() const noexcept { return tris_.empty(); }

 private:
  struct Triangle {
    Eigen::Vector3d v0;
    Eigen::Vector3d e1;
    Eigen::Vector3d e2;
    Eigen::Vector3d centroid;
  };
  struct Node {
    Eigen::Vector3d lo;
    Eigen::Vector3d hi;
    int left = -1;   ///< child index (internal) or -1 for a leaf
    int right = -1;
    int start = 0;   ///< first triangle index (leaf)
    int count = 0;   ///< triangle count (leaf)
  };

  int BuildNode(int start, int end, std::vector<int>& order);
  /// Nearest positive intersection distance along the unit ray, or +inf.
  double CastRay(const Eigen::Vector3d& origin, const Eigen::Vector3d& direction,
                 double best) const;

  std::vector<Triangle> tris_;   ///< in leaf order
  std::vector<Node> nodes_;
};

/// Several triangle-soup BVHs queried as one occluder, each body optionally
/// placed by a rigid transform (local -> world).
///
/// ``FirstHit`` transforms the query into every body's local frame and takes
/// the minimum distance.  A rigid transform preserves distance along the unit
/// ray, so this equals building a merged world-space occluder per pose without
/// rebuilding any BVH -- the pose-dependent work (transforming the query
/// points, looping bodies) stays in C++ instead of per-body numpy calls.
class PosedRayCaster {
 public:
  PosedRayCaster() = default;

  void Clear() { bodies_.clear(); }
  /// Adds a static body (identity placement).
  void AddStatic(const RayCaster& caster);
  /// Adds a body placed by ``world = rotation * local + translation``.
  void AddBody(const RayCaster& caster, const Eigen::Matrix3d& rotation,
               const Eigen::Vector3d& translation);
  std::size_t body_count() const noexcept { return bodies_.size(); }

  /// For every target: minimum over bodies of the first-hit distance along
  /// the unit ray from ``origin`` towards the target (+inf when clear).
  Eigen::VectorXd FirstHit(
      const Eigen::Vector3d& origin,
      const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, 3>>& targets) const;

  /// For every target: 1 when some body's nearest hit is strictly below the
  /// per-target ``thresholds[i]`` (i.e. the target is occluded), else 0.  Same
  /// predicate and transforms as :meth:`FirstHit`, but each body ray stops at
  /// its first blocking triangle, so occluded probes never pay for a full
  /// nearest-hit traversal.
  Eigen::VectorXi AnyHitBeforeTargets(
      const Eigen::Vector3d& origin,
      const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, 3>>& targets,
      const Eigen::Ref<const Eigen::VectorXd>& thresholds) const;

 private:
  struct Body {
    const RayCaster* caster = nullptr;
    bool transformed = false;
    Eigen::Matrix3d rotationTranspose = Eigen::Matrix3d::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
  };

  std::vector<Body> bodies_;
};

}  // namespace inspect_studio

#endif  // INSPECT_RAY_CASTER_H_
