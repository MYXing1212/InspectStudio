// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Implementation of the T04 geometric primitives.
//
// PROVENANCE (D13): PointTriangleDistance / SegmentTriangleIntersect /
// SegmentSegmentDistance / CapsuleAabbOverlap are adapted from the project
// owner's own repository E:\Hexagon\InspectPlanner\CollisionChecker.cpp
// (lines 345-365 / 367-383 / 400-417 / 34-64). See the header for the full
// adaptation notes and docs/内部资产复用授权记录.md §2 for the authorisation.

#include "inspect/GeometryPrimitives.h"

#include <algorithm>
#include <cmath>

namespace inspect_studio {
namespace geom {
namespace {

/// Barycentric / parameter tolerance for "touching" cases. Dimensionless in the
/// barycentric coordinates and in the normalised segment parameter.
constexpr double kTouchEpsilon = 1e-12;

/// Closest distance between a point and the segment [a, b].
/// A zero-length segment degrades to a point-distance query.
double PointSegmentDistance(const Vec3& p, const Vec3& a, const Vec3& b) {
  const Vec3 ab = b - a;
  const double abSquared = ab.squaredNorm();
  if (!(abSquared > kGeometryEpsilon)) return (p - a).norm();
  double t = (p - a).dot(ab) / abSquared;
  t = std::max(0.0, std::min(1.0, t));
  return (p - (a + t * ab)).norm();
}

/// True when the triangle has (numerically) zero area. The test is
/// scale-invariant: sin^2(angle at `a`) = |ab x ac|^2 / (|ab|^2 |ac|^2), so a
/// slim triangle with 500 mm edges is not misclassified.
bool IsDegenerateTriangle(const Vec3& a, const Vec3& b, const Vec3& c) {
  const Vec3 ab = b - a;
  const Vec3 ac = c - a;
  const double abSquared = ab.squaredNorm();
  const double acSquared = ac.squaredNorm();
  if (!(abSquared > kGeometryEpsilon) || !(acSquared > kGeometryEpsilon)) {
    return true;  // coincident vertices: no well-defined normal
  }
  const double crossSquared = ab.cross(ac).squaredNorm();
  // sin^2(theta) < 1e-14 <=> theta < 1e-7 rad: collinear for any practical
  // measurement tolerance (1e-7 rad over 500 mm is 5e-5 mm).
  return crossSquared <= 1e-14 * abSquared * acSquared;
}

/// Minimum distance from the segment [p0, p1] to the three edges of the
/// triangle (a, b, c). Used as the degenerate-triangle fallback.
double MinEdgeDistance(const Vec3& p0, const Vec3& p1, const Vec3& a,
                       const Vec3& b, const Vec3& c) {
  const double d0 = SegmentSegmentDistance(p0, p1, a, b);
  const double d1 = SegmentSegmentDistance(p0, p1, b, c);
  const double d2 = SegmentSegmentDistance(p0, p1, c, a);
  return std::min(d0, std::min(d1, d2));
}

}  // namespace

// ---------------------------------------------------------------------------
// Point vs triangle
// ---------------------------------------------------------------------------

double PointTriangleDistance(const Vec3& p, const Vec3& a, const Vec3& b,
                             const Vec3& c) {
  if (IsDegenerateTriangle(a, b, c)) {
    // A flattened triangle *is* its boundary, so the answer is exact.
    return std::min(PointSegmentDistance(p, a, b),
                    std::min(PointSegmentDistance(p, b, c),
                             PointSegmentDistance(p, c, a)));
  }

  // Ericson, "Real-Time Collision Detection", §5.1.5 -- Voronoi regions.
  const Vec3 ab = b - a;
  const Vec3 ac = c - a;
  const Vec3 ap = p - a;

  const double d1 = ab.dot(ap);
  const double d2 = ac.dot(ap);
  if (d1 <= 0.0 && d2 <= 0.0) return ap.norm();  // vertex region A

  const Vec3 bp = p - b;
  const double d3 = ab.dot(bp);
  const double d4 = ac.dot(bp);
  if (d3 >= 0.0 && d4 <= d3) return bp.norm();  // vertex region B

  const double vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {  // edge region AB
    const double denominator = d1 - d3;
    if (std::abs(denominator) <= kGeometryEpsilon) {
      return PointSegmentDistance(p, a, b);
    }
    const double v = d1 / denominator;
    return (a + v * ab - p).norm();
  }

  const Vec3 cp = p - c;
  const double d5 = ab.dot(cp);
  const double d6 = ac.dot(cp);
  if (d6 >= 0.0 && d5 <= d6) return cp.norm();  // vertex region C

  const double vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {  // edge region AC
    const double denominator = d2 - d6;
    if (std::abs(denominator) <= kGeometryEpsilon) {
      return PointSegmentDistance(p, a, c);
    }
    const double w = d2 / denominator;
    return (a + w * ac - p).norm();
  }

  const double va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {  // edge region BC
    const double denominator = (d4 - d3) + (d5 - d6);
    if (std::abs(denominator) <= kGeometryEpsilon) {
      return PointSegmentDistance(p, b, c);
    }
    const double w = (d4 - d3) / denominator;
    return (b + w * (c - b) - p).norm();
  }

  // Face region. va + vb + vc == |ab x ac|^2 > 0 for a non-degenerate triangle.
  const double sum = va + vb + vc;
  if (!(sum > 0.0)) {
    // Unreachable for non-degenerate input; kept so the function can never
    // divide by zero or return NaN.
    return std::min(PointSegmentDistance(p, a, b),
                    std::min(PointSegmentDistance(p, b, c),
                             PointSegmentDistance(p, c, a)));
  }
  const double denominator = 1.0 / sum;
  return (a + ab * (vb * denominator) + ac * (vc * denominator) - p).norm();
}

// ---------------------------------------------------------------------------
// Segment vs triangle
// ---------------------------------------------------------------------------

bool SegmentTriangleIntersect(const Vec3& p0, const Vec3& p1, const Vec3& a,
                              const Vec3& b, const Vec3& c,
                              double* t_out /* nullable */) {
  if (t_out != nullptr) *t_out = 0.0;

  const Vec3 edge1 = b - a;
  const Vec3 edge2 = c - a;
  const Vec3 direction = p1 - p0;
  const Vec3 h = direction.cross(edge2);
  const double determinant = edge1.dot(h);

  // Parallel test on a scale-normalised determinant: |det| == 2 * area * |d|.
  const double scale = edge1.norm() * edge2.norm() * direction.norm();
  if (std::abs(determinant) <= kGeometryEpsilon * std::max(scale, 1.0)) {
    return false;  // parallel to the triangle plane (or degenerate triangle)
  }

  const double inverse = 1.0 / determinant;
  const Vec3 s = p0 - a;

  const double u = inverse * s.dot(h);
  if (u < -kTouchEpsilon || u > 1.0 + kTouchEpsilon) return false;

  const Vec3 q = s.cross(edge1);
  const double v = inverse * direction.dot(q);
  if (v < -kTouchEpsilon || u + v > 1.0 + kTouchEpsilon) return false;

  const double t = inverse * edge2.dot(q);
  if (t < -kTouchEpsilon || t > 1.0 + kTouchEpsilon) return false;

  if (t_out != nullptr) *t_out = std::max(0.0, std::min(1.0, t));
  return true;
}

// ---------------------------------------------------------------------------
// Segment vs segment
// ---------------------------------------------------------------------------

double SegmentSegmentDistance(const Vec3& p0, const Vec3& p1, const Vec3& q0,
                              const Vec3& q1) {
  const Vec3 u = p1 - p0;
  const Vec3 v = q1 - q0;
  const Vec3 w = p0 - q0;

  const double a = u.squaredNorm();
  const double c = v.squaredNorm();

  // Degenerate segments: reduce to point/segment queries (never 0/0).
  if (!(a > kGeometryEpsilon)) {
    if (!(c > kGeometryEpsilon)) return w.norm();
    return PointSegmentDistance(p0, q0, q1);
  }
  if (!(c > kGeometryEpsilon)) return PointSegmentDistance(q0, p0, p1);

  const double b = u.dot(v);
  const double d = u.dot(w);
  const double e = v.dot(w);
  const double det = a * c - b * b;  // == a * c * sin^2(angle) >= 0

  // Near-parallel: project the first start point onto the second segment. This
  // is the same limiting case the source implementation falls back to and it
  // is exact for truly parallel input.
  if (!(det > kGeometryEpsilon * a * c)) {
    return PointSegmentDistance(p0, q0, q1);
  }

  double sNumerator = b * e - c * d;
  double tNumerator = a * e - b * d;
  double sDenominator = det;
  double tDenominator = det;

  if (sNumerator < 0.0) {
    sNumerator = 0.0;
    tNumerator = e;
    tDenominator = c;
  } else if (sNumerator > sDenominator) {
    sNumerator = sDenominator;
    tNumerator = e + b;
    tDenominator = c;
  }

  if (tNumerator < 0.0) {
    tNumerator = 0.0;
    if (-d < 0.0) {
      sNumerator = 0.0;
    } else if (-d > a) {
      sNumerator = sDenominator;
    } else {
      sNumerator = -d;
      sDenominator = a;
    }
  } else if (tNumerator > tDenominator) {
    tNumerator = tDenominator;
    if ((-d + b) < 0.0) {
      sNumerator = 0.0;
    } else if ((-d + b) > a) {
      sNumerator = sDenominator;
    } else {
      sNumerator = -d + b;
      sDenominator = a;
    }
  }

  const double s = (std::abs(sNumerator) < kGeometryEpsilon ||
                    !(std::abs(sDenominator) > kGeometryEpsilon))
                       ? 0.0
                       : sNumerator / sDenominator;
  const double t = (std::abs(tNumerator) < kGeometryEpsilon ||
                    !(std::abs(tDenominator) > kGeometryEpsilon))
                       ? 0.0
                       : tNumerator / tDenominator;

  return (w + s * u - t * v).norm();
}

// ---------------------------------------------------------------------------
// Capsule predicates
// ---------------------------------------------------------------------------

bool CapsuleAabbOverlap(const Vec3& capA, const Vec3& capB, double radius,
                        const Vec3& aabbMin, const Vec3& aabbMax) {
  const double expandedRadius = std::max(radius, 0.0);
  // 1. Dilate the box by the capsule radius.
  const Vec3 minimum = aabbMin - Vec3::Constant(expandedRadius);
  const Vec3 maximum = aabbMax + Vec3::Constant(expandedRadius);

  // 2. Endpoint-inside early exit (the common case for a link capsule whose
  //    endpoint already sits inside the node's box).
  const auto inside = [&minimum, &maximum](const Vec3& point) {
    return point.x() >= minimum.x() && point.x() <= maximum.x() &&
           point.y() >= minimum.y() && point.y() <= maximum.y() &&
           point.z() >= minimum.z() && point.z() <= maximum.z();
  };
  if (inside(capA) || inside(capB)) return true;

  // 3. Slab-based segment/AABB overlap.
  const Vec3 direction = capB - capA;
  double tMin = 0.0;
  double tMax = 1.0;
  for (int axis = 0; axis < 3; ++axis) {
    if (std::abs(direction[axis]) < kGeometryEpsilon) {
      if (capA[axis] < minimum[axis] || capA[axis] > maximum[axis]) {
        return false;  // segment is parallel to the slab and outside it
      }
    } else {
      double t1 = (minimum[axis] - capA[axis]) / direction[axis];
      double t2 = (maximum[axis] - capA[axis]) / direction[axis];
      if (t1 > t2) std::swap(t1, t2);
      tMin = std::max(tMin, t1);
      tMax = std::min(tMax, t2);
      if (tMin > tMax) return false;
    }
  }
  return true;
}

double CapsuleTriangleDistance(const Vec3& capA, const Vec3& capB,
                               double radius, const Vec3& a, const Vec3& b,
                               const Vec3& c) {
  const double capsuleRadius = std::max(radius, 0.0);

  // 1. Axis piercing the triangle: the triangle surface lies on the capsule
  //    axis, i.e. exactly `radius` inside the capsule surface. This is also the
  //    continuous limit of case 2 when the axis grazes an edge, so the signed
  //    distance stays continuous across the branch switch.
  if (SegmentTriangleIntersect(capA, capB, a, b, c, nullptr)) {
    return -capsuleRadius;
  }

  // 2. Separated: exact segment-to-triangle distance = min(edges, endpoints).
  //    The endpoint terms matter: for a capsule hovering above the interior of
  //    a large triangle the closest pair is (endpoint, interior), not
  //    (segment, edge), and the edge-only formula would overestimate.
  double axisToTriangle = MinEdgeDistance(capA, capB, a, b, c);
  axisToTriangle = std::min(axisToTriangle, PointTriangleDistance(capA, a, b, c));
  axisToTriangle = std::min(axisToTriangle, PointTriangleDistance(capB, a, b, c));

  const double signedDistance = axisToTriangle - capsuleRadius;
  if (!std::isfinite(signedDistance)) {
    // Last-resort guard; MinEdgeDistance cannot overflow for finite input.
    return axisToTriangle - capsuleRadius;
  }
  return signedDistance;
}

// ---------------------------------------------------------------------------
// AABB distance helpers
// ---------------------------------------------------------------------------

double PointAabbDistance(const Vec3& p, const Vec3& aabbMin,
                         const Vec3& aabbMax) {
  const Vec3 clamped = p.cwiseMax(aabbMin).cwiseMin(aabbMax);
  return (p - clamped).norm();
}

double SegmentAabbDistanceLowerBound(const Vec3& p0, const Vec3& p1,
                                     const Vec3& aabbMin, const Vec3& aabbMax) {
  const Vec3 segmentMin = p0.cwiseMin(p1);
  const Vec3 segmentMax = p0.cwiseMax(p1);
  double bound = 0.0;
  for (int axis = 0; axis < 3; ++axis) {
    const double gap =
        std::max(aabbMin[axis] - segmentMax[axis],
                 segmentMin[axis] - aabbMax[axis]);
    if (gap > bound) bound = gap;
  }
  return bound;
}

}  // namespace geom
}  // namespace inspect_studio
