// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Dependency-free BVH ray caster (see inspect/RayCaster.h).

#include "inspect/RayCaster.h"

#include "inspect/GeometryPrimitives.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>

namespace inspect_studio {
namespace {

constexpr int kLeafSize = 4;
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kDetEpsilon = 1e-14;
constexpr double kParamEpsilon = 1e-9;
constexpr int kMaxStack = 96;

/// Slab test of a ray ``o + t d`` against the axis-aligned box.
/// Returns true when the ray overlaps [0, limit]; ``t_enter`` is the entry
/// distance (may be 0 when the origin is inside the box).
inline bool RayBox(const Eigen::Vector3d& lo, const Eigen::Vector3d& hi,
                   const Eigen::Vector3d& o, const Eigen::Vector3d& d,
                   double limit, double* t_enter) {
  double tmin = 0.0;
  double tmax = limit;
  for (int axis = 0; axis < 3; ++axis) {
    const double dir = d[axis];
    if (std::abs(dir) < 1e-15) {
      if (o[axis] < lo[axis] || o[axis] > hi[axis]) return false;
      continue;
    }
    const double inv = 1.0 / dir;
    double t0 = (lo[axis] - o[axis]) * inv;
    double t1 = (hi[axis] - o[axis]) * inv;
    if (t0 > t1) std::swap(t0, t1);
    if (t0 > tmin) tmin = t0;
    if (t1 < tmax) tmax = t1;
    if (tmin > tmax) return false;
  }
  *t_enter = tmin;
  return true;
}

}  // namespace

void RayCaster::Build(
    const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, 3>>& vertices,
    const Eigen::Ref<const Eigen::Matrix<int, Eigen::Dynamic, 3>>& triangles) {
  tris_.clear();
  nodes_.clear();
  const int vertex_count = static_cast<int>(vertices.rows());
  std::vector<int> order;
  order.reserve(static_cast<std::size_t>(triangles.rows()));
  for (int i = 0; i < triangles.rows(); ++i) {
    const int a = triangles(i, 0);
    const int b = triangles(i, 1);
    const int c = triangles(i, 2);
    if (a < 0 || b < 0 || c < 0 || a >= vertex_count || b >= vertex_count ||
        c >= vertex_count) {
      continue;
    }
    const Eigen::Vector3d v0 = vertices.row(a);
    const Eigen::Vector3d v1 = vertices.row(b);
    const Eigen::Vector3d v2 = vertices.row(c);
    Triangle tri;
    tri.v0 = v0;
    tri.e1 = v1 - v0;
    tri.e2 = v2 - v0;
    tri.centroid = (v0 + v1 + v2) / 3.0;
    order.push_back(static_cast<int>(tris_.size()));
    tris_.push_back(tri);
  }
  if (tris_.empty()) return;
  nodes_.reserve(tris_.size() * 2);
  BuildNode(0, static_cast<int>(tris_.size()), order);
  std::vector<Triangle> sorted(tris_.size());
  for (std::size_t i = 0; i < order.size(); ++i) sorted[i] = tris_[order[i]];
  tris_.swap(sorted);
}

int RayCaster::BuildNode(int start, int end, std::vector<int>& order) {
  const int index = static_cast<int>(nodes_.size());
  nodes_.push_back(Node());
  Eigen::Vector3d lo = Eigen::Vector3d::Constant(kInf);
  Eigen::Vector3d hi = Eigen::Vector3d::Constant(-kInf);
  Eigen::Vector3d centroid_lo = lo;
  Eigen::Vector3d centroid_hi = hi;
  for (int i = start; i < end; ++i) {
    const Triangle& tri = tris_[order[i]];
    const Eigen::Vector3d v1 = tri.v0 + tri.e1;
    const Eigen::Vector3d v2 = tri.v0 + tri.e2;
    lo = lo.cwiseMin(tri.v0).cwiseMin(v1).cwiseMin(v2);
    hi = hi.cwiseMax(tri.v0).cwiseMax(v1).cwiseMax(v2);
    centroid_lo = centroid_lo.cwiseMin(tri.centroid);
    centroid_hi = centroid_hi.cwiseMax(tri.centroid);
  }
  nodes_[index].lo = lo;
  nodes_[index].hi = hi;
  const int count = end - start;
  if (count <= kLeafSize) {
    nodes_[index].start = start;
    nodes_[index].count = count;
    return index;
  }
  int axis = 0;
  const Eigen::Vector3d extent = centroid_hi - centroid_lo;
  if (extent[1] > extent[axis]) axis = 1;
  if (extent[2] > extent[axis]) axis = 2;
  const int mid = start + count / 2;
  std::nth_element(order.begin() + start, order.begin() + mid, order.begin() + end,
                   [&](int lhs, int rhs) {
                     const double a = tris_[lhs].centroid[axis];
                     const double b = tris_[rhs].centroid[axis];
                     if (a != b) return a < b;
                     return lhs < rhs;
                   });
  const int left = BuildNode(start, mid, order);
  const int right = BuildNode(mid, end, order);
  nodes_[index].left = left;
  nodes_[index].right = right;
  return index;
}

double RayCaster::CastRay(const Eigen::Vector3d& origin,
                          const Eigen::Vector3d& direction, double best) const {
  if (nodes_.empty()) return kInf;
  int stack[kMaxStack];
  int sp = 0;
  stack[sp++] = 0;
  while (sp > 0) {
    const Node& node = nodes_[stack[--sp]];
    double t_enter = 0.0;
    if (!RayBox(node.lo, node.hi, origin, direction, best, &t_enter)) continue;
    if (node.left < 0) {
      const int stop = node.start + node.count;
      for (int i = node.start; i < stop; ++i) {
        const Triangle& tri = tris_[i];
        const Eigen::Vector3d pvec = direction.cross(tri.e2);
        const double det = tri.e1.dot(pvec);
        if (std::abs(det) < kDetEpsilon) continue;
        const double inv = 1.0 / det;
        const Eigen::Vector3d tvec = origin - tri.v0;
        const double u = tvec.dot(pvec) * inv;
        if (u < -kParamEpsilon || u > 1.0 + kParamEpsilon) continue;
        const Eigen::Vector3d qvec = tvec.cross(tri.e1);
        const double v = direction.dot(qvec) * inv;
        if (v < -kParamEpsilon || u + v > 1.0 + kParamEpsilon) continue;
        const double t = tri.e2.dot(qvec) * inv;
        if (t > kParamEpsilon && t < best) best = t;
      }
      continue;
    }
    double t_left = 0.0;
    double t_right = 0.0;
    const bool hit_left =
        RayBox(nodes_[node.left].lo, nodes_[node.left].hi, origin, direction, best,
               &t_left);
    const bool hit_right =
        RayBox(nodes_[node.right].lo, nodes_[node.right].hi, origin, direction, best,
               &t_right);
    if (hit_left && hit_right) {
      if (t_left <= t_right) {
        stack[sp++] = node.right;
        stack[sp++] = node.left;
      } else {
        stack[sp++] = node.left;
        stack[sp++] = node.right;
      }
    } else if (hit_left) {
      stack[sp++] = node.left;
    } else if (hit_right) {
      stack[sp++] = node.right;
    }
  }
  return best;
}

bool RayCaster::AnyHitBefore(const Eigen::Vector3d& origin,
                             const Eigen::Vector3d& direction,
                             double maxDistance) const {
  // Exact early-exit twin of CastRay: same kDetEpsilon / kParamEpsilon and the
  // same ``t > kParamEpsilon && t < limit`` window, just returning as soon as
  // one triangle qualifies instead of tracking the nearest t.
  if (nodes_.empty() || !(maxDistance > kParamEpsilon)) return false;
  int stack[kMaxStack];
  int sp = 0;
  stack[sp++] = 0;
  while (sp > 0) {
    const Node& node = nodes_[stack[--sp]];
    double t_enter = 0.0;
    if (!RayBox(node.lo, node.hi, origin, direction, maxDistance, &t_enter)) {
      continue;
    }
    if (node.left < 0) {
      const int stop = node.start + node.count;
      for (int i = node.start; i < stop; ++i) {
        const Triangle& tri = tris_[i];
        const Eigen::Vector3d pvec = direction.cross(tri.e2);
        const double det = tri.e1.dot(pvec);
        if (std::abs(det) < kDetEpsilon) continue;
        const double inv = 1.0 / det;
        const Eigen::Vector3d tvec = origin - tri.v0;
        const double u = tvec.dot(pvec) * inv;
        if (u < -kParamEpsilon || u > 1.0 + kParamEpsilon) continue;
        const Eigen::Vector3d qvec = tvec.cross(tri.e1);
        const double v = direction.dot(qvec) * inv;
        if (v < -kParamEpsilon || u + v > 1.0 + kParamEpsilon) continue;
        const double t = tri.e2.dot(qvec) * inv;
        if (t > kParamEpsilon && t < maxDistance) return true;
      }
      continue;
    }
    double t_left = 0.0;
    double t_right = 0.0;
    const bool hit_left = RayBox(nodes_[node.left].lo, nodes_[node.left].hi, origin,
                                 direction, maxDistance, &t_left);
    const bool hit_right = RayBox(nodes_[node.right].lo, nodes_[node.right].hi, origin,
                                  direction, maxDistance, &t_right);
    if (hit_left) stack[sp++] = node.left;
    if (hit_right) stack[sp++] = node.right;
  }
  return false;
}

Eigen::VectorXi RayCaster::AnyHitBeforeTargets(
    const Eigen::Vector3d& origin,
    const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, 3>>& targets,
    const Eigen::Ref<const Eigen::VectorXd>& thresholds) const {
  const int count = static_cast<int>(targets.rows());
  Eigen::VectorXi blocked = Eigen::VectorXi::Zero(count);
  for (int i = 0; i < count; ++i) {
    const Eigen::Vector3d delta = targets.row(i).transpose() - origin;
    const double length = delta.norm();
    if (!(length > 1e-12)) continue;
    if (AnyHitBefore(origin, delta / length, thresholds[i])) blocked[i] = 1;
  }
  return blocked;
}

bool RayCaster::BlockedBefore(const Eigen::Vector3d& origin,
                              const Eigen::Vector3d& direction,
                              double maxDistance) const {
  if (nodes_.empty() || !(maxDistance > 0.0)) return false;
  constexpr double kRayHitsDetEpsilon = 1e-12;
  constexpr double kRayHitsParamEpsilon = 1e-9;
  constexpr double kRayHitsMinT = 1e-6;
  int stack[kMaxStack];
  int sp = 0;
  stack[sp++] = 0;
  while (sp > 0) {
    const Node& node = nodes_[stack[--sp]];
    double t_enter = 0.0;
    if (!RayBox(node.lo, node.hi, origin, direction, maxDistance, &t_enter)) {
      continue;
    }
    if (node.left < 0) {
      const int stop = node.start + node.count;
      for (int i = node.start; i < stop; ++i) {
        const Triangle& tri = tris_[i];
        const Eigen::Vector3d pvec = direction.cross(tri.e2);
        const double det = tri.e1.dot(pvec);
        if (std::abs(det) < kRayHitsDetEpsilon) continue;
        const double inv = 1.0 / det;
        const Eigen::Vector3d tvec = origin - tri.v0;
        const double u = tvec.dot(pvec) * inv;
        if (u < -kRayHitsParamEpsilon || u > 1.0 + kRayHitsParamEpsilon) continue;
        const Eigen::Vector3d qvec = tvec.cross(tri.e1);
        const double v = direction.dot(qvec) * inv;
        if (v < -kRayHitsParamEpsilon || u + v > 1.0 + kRayHitsParamEpsilon) {
          continue;
        }
        const double t = tri.e2.dot(qvec) * inv;
        if (t > kRayHitsMinT && t < maxDistance) return true;
      }
      continue;
    }
    double t_left = 0.0;
    double t_right = 0.0;
    const bool hit_left = RayBox(nodes_[node.left].lo, nodes_[node.left].hi,
                                 origin, direction, maxDistance, &t_left);
    const bool hit_right = RayBox(nodes_[node.right].lo, nodes_[node.right].hi,
                                  origin, direction, maxDistance, &t_right);
    if (hit_left) stack[sp++] = node.left;
    if (hit_right) stack[sp++] = node.right;
  }
  return false;
}

SegmentStatus RayCaster::BlockedSegment(const Eigen::Vector3d& from,
                                       const Eigen::Vector3d& to,
                                       std::size_t budget,
                                       std::size_t* tests) const {
  constexpr double kEndpointEps = 1e-6;  // Measurability.cpp kEndpointEpsilon
  if (nodes_.empty()) return SegmentStatus::kClear;
  const Eigen::Vector3d delta = to - from;
  const double length = delta.norm();
  if (!(length > 1e-12)) return SegmentStatus::kClear;
  const double limit = 1.0 - kEndpointEps;
  int stack[kMaxStack];
  int sp = 0;
  stack[sp++] = 0;
  while (sp > 0) {
    const Node& node = nodes_[stack[--sp]];
    double t_enter = 0.0;
    // Slab test in segment-parameter space: p(t) = from + t * delta.
    double tmin = 0.0;
    double tmax = limit;
    bool overlap = true;
    for (int axis = 0; axis < 3; ++axis) {
      const double dir = delta[axis];
      if (std::abs(dir) < 1e-15) {
        if (from[axis] < node.lo[axis] || from[axis] > node.hi[axis]) {
          overlap = false;
          break;
        }
        continue;
      }
      const double inv = 1.0 / dir;
      double t0 = (node.lo[axis] - from[axis]) * inv;
      double t1 = (node.hi[axis] - from[axis]) * inv;
      if (t0 > t1) std::swap(t0, t1);
      if (t0 > tmin) tmin = t0;
      if (t1 < tmax) tmax = t1;
      if (tmin > tmax) {
        overlap = false;
        break;
      }
    }
    if (!overlap) continue;
    t_enter = tmin;
    (void)t_enter;
    if (node.left < 0) {
      const int stop = node.start + node.count;
      for (int i = node.start; i < stop; ++i) {
        if (*tests >= budget) return SegmentStatus::kBudgetExhausted;
        ++(*tests);
        const Triangle& tri = tris_[i];
        double t = 0.0;
        if (!geom::SegmentTriangleIntersect(from, to, tri.v0, tri.v0 + tri.e1,
                                            tri.v0 + tri.e2, &t)) {
          continue;
        }
        if (t < limit) return SegmentStatus::kBlocked;
      }
      continue;
    }
    double dummy = 0.0;
    const bool hit_left =
        RayBox(nodes_[node.left].lo, nodes_[node.left].hi, from, delta, limit, &dummy);
    const bool hit_right =
        RayBox(nodes_[node.right].lo, nodes_[node.right].hi, from, delta, limit, &dummy);
    if (hit_left) stack[sp++] = node.left;
    if (hit_right) stack[sp++] = node.right;
  }
  return SegmentStatus::kClear;
}

void PosedRayCaster::AddStatic(const RayCaster& caster) {
  Body body;
  body.caster = &caster;
  bodies_.push_back(body);
}

void PosedRayCaster::AddBody(const RayCaster& caster,
                             const Eigen::Matrix3d& rotation,
                             const Eigen::Vector3d& translation) {
  Body body;
  body.caster = &caster;
  body.transformed = true;
  body.rotationTranspose = rotation.transpose();
  body.translation = translation;
  bodies_.push_back(body);
}

Eigen::VectorXd PosedRayCaster::FirstHit(
    const Eigen::Vector3d& origin,
    const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, 3>>& targets)
    const {
  const int count = static_cast<int>(targets.rows());
  Eigen::VectorXd best = Eigen::VectorXd::Constant(count, kInf);
  if (bodies_.empty()) return best;
  for (const Body& body : bodies_) {
    if (body.caster == nullptr) continue;
    if (!body.transformed) {
      const Eigen::VectorXd hits = body.caster->FirstHit(origin, targets);
      for (int i = 0; i < count; ++i) {
        if (hits[i] < best[i]) best[i] = hits[i];
      }
      continue;
    }
    // Local query: R^T (p - t), matching the row-vector form
    // ``(p - translation) @ rotation`` used by the Python reference.
    Eigen::Matrix<double, Eigen::Dynamic, 3> local(count, 3);
    for (int i = 0; i < count; ++i) {
      local.row(i) =
          body.rotationTranspose * (targets.row(i).transpose() - body.translation);
    }
    const Eigen::Vector3d localOrigin =
        body.rotationTranspose * (origin - body.translation);
    const Eigen::VectorXd hits = body.caster->FirstHit(localOrigin, local);
    for (int i = 0; i < count; ++i) {
      if (hits[i] < best[i]) best[i] = hits[i];
    }
  }
  return best;
}

Eigen::VectorXi PosedRayCaster::AnyHitBeforeTargets(
    const Eigen::Vector3d& origin,
    const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, 3>>& targets,
    const Eigen::Ref<const Eigen::VectorXd>& thresholds) const {
  const int count = static_cast<int>(targets.rows());
  Eigen::VectorXi blocked = Eigen::VectorXi::Zero(count);
  if (bodies_.empty()) return blocked;
  // A target blocked by an earlier body can never flip back: every body
  // contributes an OR term, so already-blocked rays are skipped for the
  // remaining bodies.  Per-ray arithmetic for the surviving rays is unchanged
  // (same origin/target/threshold values, same traversal), so the result is
  // bit-identical to querying every body for every target.
  int remaining = count;
  std::vector<int> active;
  Eigen::Matrix<double, Eigen::Dynamic, 3> activeTargets;
  Eigen::VectorXd activeThresholds;
  Eigen::Matrix<double, Eigen::Dynamic, 3> activeLocal;
  for (const Body& body : bodies_) {
    if (body.caster == nullptr || body.caster->empty()) continue;
    if (remaining <= 0) break;
    active.clear();
    active.reserve(static_cast<std::size_t>(remaining));
    for (int i = 0; i < count; ++i) {
      if (!blocked[i]) active.push_back(i);
    }
    const int activeCount = static_cast<int>(active.size());
    const bool allActive = activeCount == count;
    if (!body.transformed) {
      Eigen::VectorXi hits;
      if (allActive) {
        hits = body.caster->AnyHitBeforeTargets(origin, targets, thresholds);
      } else {
        activeTargets.resize(activeCount, 3);
        activeThresholds.resize(activeCount);
        for (int j = 0; j < activeCount; ++j) {
          const int index = active[static_cast<std::size_t>(j)];
          activeTargets.row(j) = targets.row(index);
          activeThresholds[j] = thresholds[index];
        }
        hits = body.caster->AnyHitBeforeTargets(origin, activeTargets, activeThresholds);
      }
      for (int j = 0; j < activeCount; ++j) {
        if (hits[j]) {
          blocked[allActive ? j : active[static_cast<std::size_t>(j)]] = 1;
          --remaining;
        }
      }
      continue;
    }
    activeLocal.resize(activeCount, 3);
    for (int j = 0; j < activeCount; ++j) {
      const int index = active[static_cast<std::size_t>(j)];
      activeLocal.row(j) =
          body.rotationTranspose * (targets.row(index).transpose() - body.translation);
    }
    if (!allActive) {
      activeThresholds.resize(activeCount);
      for (int j = 0; j < activeCount; ++j) {
        activeThresholds[j] = thresholds[active[static_cast<std::size_t>(j)]];
      }
    }
    const Eigen::Vector3d localOrigin =
        body.rotationTranspose * (origin - body.translation);
    Eigen::VectorXi hits;
    if (allActive) {
      hits = body.caster->AnyHitBeforeTargets(localOrigin, activeLocal, thresholds);
    } else {
      hits = body.caster->AnyHitBeforeTargets(localOrigin, activeLocal, activeThresholds);
    }
    for (int j = 0; j < activeCount; ++j) {
      if (hits[j]) {
        blocked[allActive ? j : active[static_cast<std::size_t>(j)]] = 1;
        --remaining;
      }
    }
  }
  return blocked;
}

Eigen::VectorXd RayCaster::FirstHit(
    const Eigen::Vector3d& origin,
    const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic, 3>>& targets) const {
  Eigen::VectorXd out(targets.rows());
  for (int i = 0; i < targets.rows(); ++i) {
    const Eigen::Vector3d delta = targets.row(i).transpose() - origin;
    const double length = delta.norm();
    if (!(length > 1e-12) || tris_.empty()) {
      out[i] = kInf;
      continue;
    }
    out[i] = CastRay(origin, delta / length, kInf);
  }
  return out;
}

}  // namespace inspect_studio
