// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Dependency-free geometric predicates for the T04 collision kernel.
// Pure Eigen + std: no third-party collision library (D14: self-built BVH,
// zero third-party dependency). All functions are stateless and therefore
// directly unit-testable.
//
// ---------------------------------------------------------------------------
// PROVENANCE (D13; docs/内部资产复用授权记录.md §2 "授权范围内的资产清单")
// ---------------------------------------------------------------------------
// The primitives below were ported from the project owner's own repository
// E:\Hexagon\InspectPlanner (internal asset, re-licensed for InspectStudio
// under Apache-2.0 by decision D13). Only the following four routines were
// read and adapted; the rest of that source file (three-tier precision enum,
// scene organisation, machine-tool capsule-vs-triangle driver) was NOT used
// and is explicitly out of the authorisation scope (same document, §3):
//
//   * PointTriangleDistance     <- CollisionChecker.cpp:345-365 (Ericson)
//   * SegmentTriangleIntersect  <- CollisionChecker.cpp:367-383 (Möller-Trumbore)
//   * SegmentSegmentDistance    <- CollisionChecker.cpp:400-417
//   * CapsuleAabbOverlap        <- CollisionChecker.cpp:34-64 (slab method)
//
// Adaptation notes (required by the authorisation record):
//   1. KDL::Vector / the source `Triangle` struct were replaced by
//      Eigen::Vector3d and explicit (a, b, c) vertex arguments.
//   2. File-IO / scene coupling is absent -- the ported routines are pure.
//   3. Numeric guards were added for degenerate inputs (zero-area triangles,
//      zero-length segments, coincident points) so that none of the predicates
//      can return NaN or divide by zero.
//   4. CapsuleTriangleDistance (new, not present in the source) composes the
//      four primitives into the capsule-vs-triangle signed distance used by
//      the BVH leaf test.
//   5. SegmentTriangleIntersect gained an optional parameter output; the
//      original returned a boolean only.
//
// Units: mm (lengths) and unit-length directions. Angles are not involved.

#ifndef INSPECT_GEOMETRY_PRIMITIVES_H_
#define INSPECT_GEOMETRY_PRIMITIVES_H_

#include <Eigen/Core>

namespace inspect_studio {
namespace geom {

/// Local alias so this header depends on Eigen only (not on `inspect/Types.h`,
/// which would drag in nlohmann/json). `geom::Vec3` and `inspect_studio::Vec3`
/// are the same type (`Eigen::Vector3d`), so they interoperate freely.
using Vec3 = Eigen::Vector3d;

/// Unambiguous double-precision zero-length / zero-area threshold.
inline constexpr double kGeometryEpsilon = 1e-12;

// ---------------------------------------------------------------------------
// Point / segment / triangle predicates
// ---------------------------------------------------------------------------

/// Closest distance between a point and a triangle (Ericson, "Real-Time
/// Collision Detection" §5.1.5, Voronoi-region formulation).
///
/// Degenerate triangles (zero area, collinear vertices, coincident vertices)
/// are handled by falling back to the minimum distance over the three edges,
/// which is the exact answer for a flattened triangle and never yields NaN.
double PointTriangleDistance(const Vec3& p, const Vec3& a, const Vec3& b,
                             const Vec3& c);

/// Segment vs triangle intersection (Möller-Trumbore, two-sided).
///
/// The whole segment [p0, p1] is considered: `t_out` (when not null) receives
/// the *normalised* segment parameter of the crossing point, clamped to
/// [0, 1] so that callers can recover the hit point as p0 + t * (p1 - p0).
/// A segment that merely touches an endpoint or an edge counts as a hit;
/// a segment parallel to the triangle plane never does (its distance is then
/// covered by the distance based predicates).
bool SegmentTriangleIntersect(const Vec3& p0, const Vec3& p1, const Vec3& a,
                              const Vec3& b, const Vec3& c,
                              double* t_out /* nullable */);

/// Closest distance between two segments [p0, p1] and [q0, q1].
/// Degenerate (zero-length) segments degrade gracefully to point/segment
/// queries; near-parallel segments use the standard projection fallback, so
/// the result is always finite.
double SegmentSegmentDistance(const Vec3& p0, const Vec3& p1, const Vec3& q0,
                              const Vec3& q1);

// ---------------------------------------------------------------------------
// Capsule predicates
// ---------------------------------------------------------------------------

/// Conservative broadphase test: does the capsule (segment [capA, capB] swept
/// by `radius`) overlap the axis-aligned box [aabbMin, aabbMax]?
/// Slab method with the box first dilated by the capsule radius.
/// NOTE: this test is *conservative* -- returning true does not prove
/// penetration, but returning false proves separation.
bool CapsuleAabbOverlap(const Vec3& capA, const Vec3& capB, double radius,
                        const Vec3& aabbMin, const Vec3& aabbMax);

/// Signed distance between a capsule and a triangle.
///
/// Returns the distance between the capsule surface and the triangle:
///   * `> 0` : separated by that many mm,
///   * `= 0` : exactly touching,
///   * `< 0` : penetrating; the magnitude is the penetration depth of the
///             capsule surface (equal to `radius` when the capsule axis
///             pierces the triangle, which is the maximum depth this primitive
///             can resolve from a triangle soup).
///
/// The axis-vs-triangle distance is computed as
///   min( dist(axis, 3 edges), dist(p0, tri), dist(p1, tri) )
/// which is the exact segment-to-triangle distance. Dropping the two
/// point-to-triangle terms would *overestimate* the distance whenever the
/// capsule approaches the interior of a large triangle (the true closest point
/// would then lie in the triangle's interior, not on an edge), which could
/// silently miss collisions. The degenerate (zero-area) triangle case falls
/// back to the edge distances and never produces NaN.
double CapsuleTriangleDistance(const Vec3& capA, const Vec3& capB,
                               double radius, const Vec3& a, const Vec3& b,
                               const Vec3& c);

// ---------------------------------------------------------------------------
// AABB distance helpers (BVH pruning)
// ---------------------------------------------------------------------------

/// Exact distance between a point and the box [aabbMin, aabbMax].
/// A point inside the box yields 0.
double PointAabbDistance(const Vec3& p, const Vec3& aabbMin,
                         const Vec3& aabbMax);

/// Cheap, always-valid *lower bound* of the distance between the segment
/// [p0, p1] and the box [aabbMin, aabbMax].
///
/// Implementation: the segment is enclosed by the AABB of its two endpoints,
/// and a separating gap along any single axis is already a lower bound on the
/// Euclidean set distance. The bound is therefore `max_i gap_i`, which is
/// <= the true distance (required for safe BVH pruning) and costs three
/// comparisons plus three subtractions, i.e. no square roots.
double SegmentAabbDistanceLowerBound(const Vec3& p0, const Vec3& p1,
                                     const Vec3& aabbMin, const Vec3& aabbMax);

}  // namespace geom
}  // namespace inspect_studio

#endif  // INSPECT_GEOMETRY_PRIMITIVES_H_
