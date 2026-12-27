// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// T04 collision kernel implementation: flattened BVH (median split, leaf size
// 4, contiguous node storage) over the scene triangle soup, three precision
// tiers, CCD sweep approximation and a brute-force reference path.
//
// Zero third-party dependency (D14). The BVH memory layout follows the *idea*
// of TubeInspectSimu's Geometry/SpatialIndex.h:131-300 (nodes packed into one
// contiguous array to avoid pointer chasing); that file is CGAL-dependent and
// was explicitly NOT copied (docs/内部资产复用授权记录.md §3). The node layout,
// the builder, the traversal and every predicate composition here are new.

#include "inspect/CollisionChecker.h"

#include "inspect/ConfigLoader.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace inspect_studio {
namespace {

/// Leaf threshold: 4 triangles per leaf keeps the AABB-test overhead low while
/// still giving a shallow tree (depth ~ log2(n / 4) + 1, i.e. 16 for 10^5
/// triangles; the explicit traversal stack below has ample headroom).
constexpr int kLeafSize = 4;

/// Hop count used by the CCD sweep approximation (see querySwept()).
constexpr double kSweepHalfFactor = 0.5;

constexpr double kInfinity = std::numeric_limits<double>::infinity();

/// Deterministic provenance tie-break: prefer the lower mesh index, then the
/// lower triangle index. Used by kPrecise so that the reported triangle does
/// not depend on traversal order.
bool ProvenanceLess(int lhsMesh, int lhsTriangle, int rhsMesh, int rhsTriangle) {
  if (lhsMesh != rhsMesh) return lhsMesh < rhsMesh;
  return lhsTriangle < rhsTriangle;
}

}  // namespace

// ---------------------------------------------------------------------------
// Construction / configuration
// ---------------------------------------------------------------------------

CollisionChecker::CollisionChecker(const Scene& scene) : scene_(scene) {}

CollisionChecker::CollisionChecker(const Scene& scene,
                                   const DoubleVec& linkRadiiMm)
    : scene_(scene) {
  setLinkRadii(linkRadiiMm);
}

CollisionChecker CollisionChecker::FromConfig(const Scene& scene,
                                              const std::string& robotJsonText) {
  const nlohmann::json root =
      ConfigLoader::ParseJson(robotJsonText, "robot.json");

  if (!root.contains("collision") || !root["collision"].is_object()) {
    throw InspectError(ErrorCode::kConfigInvalid,
                       "robot.json has no 'collision' block",
                       nlohmann::json{{"field", "collision"},
                                      {"required", {"link_radii_mm",
                                                    "safety_margin_mm",
                                                    "mode"}}});
  }
  const nlohmann::json& block = root["collision"];

  if (!block.contains("link_radii_mm") || !block["link_radii_mm"].is_array()) {
    throw InspectError(ErrorCode::kConfigInvalid,
                       "robot.json collision.link_radii_mm must be an array",
                       nlohmann::json{{"field", "collision.link_radii_mm"}});
  }
  DoubleVec radii;
  const nlohmann::json& radiiNode = block["link_radii_mm"];
  radii.reserve(radiiNode.size());
  for (std::size_t i = 0; i < radiiNode.size(); ++i) {
    if (!radiiNode[i].is_number() ||
        !std::isfinite(radiiNode[i].get<double>())) {
      throw InspectError(
          ErrorCode::kConfigInvalid,
          "robot.json collision.link_radii_mm entries must be finite numbers",
          nlohmann::json{{"field", "collision.link_radii_mm"},
                         {"index", i},
                         {"value", radiiNode[i].dump()}});
    }
    radii.push_back(radiiNode[i].get<double>());
  }

  double marginMm = 0.0;
  if (block.contains("safety_margin_mm")) {
    if (!block["safety_margin_mm"].is_number() ||
        !std::isfinite(block["safety_margin_mm"].get<double>())) {
      throw InspectError(
          ErrorCode::kConfigInvalid,
          "robot.json collision.safety_margin_mm must be a finite number",
          nlohmann::json{{"field", "collision.safety_margin_mm"}});
    }
    marginMm = block["safety_margin_mm"].get<double>();
  }

  double toolEnvelopeLengthMm = 0.0;
  if (block.contains("tool_envelope_length_mm")) {
    if (!block["tool_envelope_length_mm"].is_number() ||
        !std::isfinite(block["tool_envelope_length_mm"].get<double>()) ||
        block["tool_envelope_length_mm"].get<double>() <= 0.0) {
      throw InspectError(
          ErrorCode::kConfigInvalid,
          "robot.json collision.tool_envelope_length_mm must be a finite positive number",
          nlohmann::json{{"field", "collision.tool_envelope_length_mm"}});
    }
    toolEnvelopeLengthMm = block["tool_envelope_length_mm"].get<double>();
  }

  CollisionMode mode = CollisionMode::kBalanced;
  if (block.contains("mode")) {
    if (!block["mode"].is_string()) {
      throw InspectError(ErrorCode::kConfigInvalid,
                         "robot.json collision.mode must be a string",
                         nlohmann::json{{"field", "collision.mode"},
                                        {"allowed",
                                         {"fast", "balanced", "precise"}}});
    }
    mode = CollisionModeFromString(block["mode"].get<std::string>());
  }

  // Self-collision is opt-in and needs confirmed radii (see the header).
  bool selfCollisionEnabled = false;
  if (block.contains("self_collision")) {
    const nlohmann::json& self = block["self_collision"];
    if (!self.is_object()) {
      throw InspectError(
          ErrorCode::kConfigInvalid,
          "robot.json collision.self_collision must be an object",
          nlohmann::json{{"field", "collision.self_collision"}});
    }
    if (self.contains("enabled")) {
      if (!self["enabled"].is_boolean()) {
        throw InspectError(
            ErrorCode::kConfigInvalid,
            "robot.json collision.self_collision.enabled must be a boolean",
            nlohmann::json{{"field", "collision.self_collision.enabled"}});
      }
      selfCollisionEnabled = self["enabled"].get<bool>();
    }
    const bool radiiConfirmed =
        self.contains("link_radii_confirmed") &&
        self["link_radii_confirmed"].is_boolean() &&
        self["link_radii_confirmed"].get<bool>();
    if (selfCollisionEnabled && !radiiConfirmed) {
      // Fail closed: placeholder envelopes produce false self-collisions, and
      // a gate built on them would reject every ordinary inspection pose.
      throw InspectError(
          ErrorCode::kConfigInvalid,
          "collision.self_collision.enabled=true requires "
          "link_radii_confirmed=true (link_radii_mm are placeholders until "
          "measured)",
          nlohmann::json{{"field", "collision.self_collision"},
                         {"enabled", true},
                         {"link_radii_confirmed", false}});
    }
  }

  CollisionChecker checker(scene);
  checker.setLinkRadii(radii);
  checker.setSafetyMarginMm(marginMm);
  checker.setToolEnvelopeLengthMm(toolEnvelopeLengthMm);
  checker.setSelfCollisionEnabled(selfCollisionEnabled);
  checker.setDefaultMode(mode);
  return checker;
}

void CollisionChecker::setLinkRadii(const DoubleVec& linkRadiiMm) {
  linkRadii_ = linkRadiiMm;
  linkRadiiSpecified_ = true;  // length is validated in build()
}

void CollisionChecker::setSafetyMarginMm(double safetyMarginMm) {
  if (!std::isfinite(safetyMarginMm) || safetyMarginMm < 0.0) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "safety margin must be a finite non-negative value (mm)",
        nlohmann::json{{"field", "collision.safety_margin_mm"},
                       {"value", safetyMarginMm}});
  }
  safetyMarginMm_ = safetyMarginMm;
}

void CollisionChecker::setToolEnvelopeLengthMm(double lengthMm) {
  if (!std::isfinite(lengthMm) || lengthMm < 0.0) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "tool envelope length must be finite and non-negative",
        nlohmann::json{{"field", "collision.tool_envelope_length_mm"},
                       {"value", lengthMm}});
  }
  toolEnvelopeLengthMm_ = lengthMm;
}

void CollisionChecker::setDefaultMode(CollisionMode mode) {
  if (!IsValidCollisionMode(mode)) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "invalid CollisionMode value passed to CollisionChecker::setDefaultMode",
        nlohmann::json{{"mode", static_cast<int>(mode)},
                       {"allowed", {"fast", "balanced", "precise"}}});
  }
  defaultMode_ = mode;
}

CollisionQuery CollisionChecker::makeQuery(
    const std::vector<LinkCapsule>& capsules) const {
  CollisionQuery query;
  query.capsules = capsules;
  query.safetyMarginMm = safetyMarginMm_;
  query.mode = defaultMode_;
  return query;
}

std::vector<LinkCapsule> CollisionChecker::buildLinkCapsules(
    const std::vector<Isometry3d>& linkFrames, double sensorOffsetMm) const {
  const std::size_t expected = expectedLinkCount();
  if (linkFrames.size() != expected || linkRadii_.size() != expected) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "capsule chain needs one frame and one radius per link (dof + 1)",
        nlohmann::json{{"field", "collision.link_radii_mm"},
                       {"expected", expected},
                       {"frame_count", linkFrames.size()},
                       {"radius_count", linkRadii_.size()}});
  }
  if (!std::isfinite(sensorOffsetMm) || sensorOffsetMm < 0.0) {
    throw InspectError(ErrorCode::kConfigInvalid,
                       "sensor offset must be a finite non-negative value (mm)",
                       nlohmann::json{{"sensor_offset_mm", sensorOffsetMm}});
  }

  std::vector<LinkCapsule> capsules;
  capsules.reserve(expected);
  for (std::size_t i = 0; i + 1 < expected; ++i) {
    LinkCapsule capsule;
    capsule.linkIndex = static_cast<int>(i);
    capsule.a = linkFrames[i].translation();
    capsule.b = linkFrames[i + 1].translation();
    capsule.radiusMm = linkRadii_[i];
    capsules.push_back(capsule);
  }
  if (sensorOffsetMm > 0.0) {
    const Isometry3d& tool = linkFrames.back();
    LinkCapsule capsule;
    capsule.linkIndex = static_cast<int>(expected) - 1;
    capsule.a = tool.translation();
    capsule.b = tool.translation() + tool.linear() * (Vec3::UnitZ() * sensorOffsetMm);
    capsule.radiusMm = linkRadii_.back();
    capsules.push_back(capsule);
  }
  return capsules;
}

// ---------------------------------------------------------------------------
// BVH build
// ---------------------------------------------------------------------------

void CollisionChecker::AppendMesh(const Mesh& mesh, int meshIndex) {
  for (std::size_t triangleIndex = 0; triangleIndex < mesh.triangles.size();
       ++triangleIndex) {
    const std::array<int, 3>& triangle = mesh.triangles[triangleIndex];
    for (int corner = 0; corner < 3; ++corner) {
      const int vertexIndex = triangle[static_cast<std::size_t>(corner)];
      if (vertexIndex < 0 ||
          static_cast<std::size_t>(vertexIndex) >= mesh.vertices.size()) {
        throw InspectError(
            ErrorCode::kConfigInvalid,
            "mesh triangle references a vertex outside the vertex array",
            nlohmann::json{{"mesh_index", meshIndex},
                           {"mesh_id", mesh.id},
                           {"triangle_index", static_cast<int>(triangleIndex)},
                           {"vertex_index", vertexIndex},
                           {"vertex_count", mesh.vertices.size()}});
      }
    }

    Primitive primitive;
    primitive.a = mesh.vertices[static_cast<std::size_t>(triangle[0])];
    primitive.b = mesh.vertices[static_cast<std::size_t>(triangle[1])];
    primitive.c = mesh.vertices[static_cast<std::size_t>(triangle[2])];
    if (!primitive.a.allFinite() || !primitive.b.allFinite() ||
        !primitive.c.allFinite()) {
      throw InspectError(
          ErrorCode::kConfigInvalid, "mesh triangle has a non-finite vertex",
          nlohmann::json{{"mesh_index", meshIndex},
                         {"triangle_index", static_cast<int>(triangleIndex)}});
    }
    primitive.minimum = primitive.a.cwiseMin(primitive.b).cwiseMin(primitive.c);
    primitive.maximum = primitive.a.cwiseMax(primitive.b).cwiseMax(primitive.c);
    primitive.meshIndex = meshIndex;
    primitive.triangleIndex = static_cast<int>(triangleIndex);
    primitives_.push_back(primitive);
  }
}

void CollisionChecker::build() {
  built_ = false;
  primitives_.clear();
  indices_.clear();
  nodes_.clear();

  // --- Configuration validation (radii vs link-frame count) ---------------
  if (linkRadiiSpecified_) {
    const std::size_t expected = expectedLinkCount();
    if (linkRadii_.size() != expected) {
      throw InspectError(
          ErrorCode::kConfigInvalid,
          "collision.link_radii_mm must have one entry per link frame "
          "(dof + 1: 6 axes + tool)",
          nlohmann::json{{"field", "collision.link_radii_mm"},
                         {"expected", expected},
                         {"actual", linkRadii_.size()}});
    }
    for (std::size_t i = 0; i < linkRadii_.size(); ++i) {
      if (!std::isfinite(linkRadii_[i]) || !(linkRadii_[i] > 0.0)) {
        throw InspectError(
            ErrorCode::kConfigInvalid,
            "collision.link_radii_mm entries must be positive finite mm values",
            nlohmann::json{{"field", "collision.link_radii_mm"},
                           {"index", i},
                           {"value", linkRadii_[i]}});
      }
    }
  }

  // --- Flatten the triangle soup (provenance preserved) -------------------
  AppendMesh(scene_.workpiece, -1);
  for (std::size_t i = 0; i < scene_.obstacles.size(); ++i) {
    AppendMesh(scene_.obstacles[i], static_cast<int>(i));
  }

  if (primitives_.empty()) {
    built_ = true;  // empty scene: every query is trivially collision free
    return;
  }

  indices_.resize(primitives_.size());
  std::iota(indices_.begin(), indices_.end(), 0);

  // A binary tree over n primitives with kLeafSize leaves needs at most
  // 2 * ceil(n / kLeafSize) - 1 nodes; reserving once avoids reallocation.
  const std::size_t leafCount =
      (primitives_.size() + static_cast<std::size_t>(kLeafSize) - 1) /
      static_cast<std::size_t>(kLeafSize);
  nodes_.reserve(2 * leafCount + 1);
  nodes_.push_back(Node{});
  BuildRecursive(0, 0, static_cast<int>(primitives_.size()));
  built_ = true;
}

void CollisionChecker::BuildRecursive(int nodeIndex, int start, int count) {
  if (count <= 0) {
    // Defensive: never produce an empty node.
    nodes_[static_cast<std::size_t>(nodeIndex)] = Node{};
    return;
  }

  // --- Node bounds and centroid bounds in one pass -----------------------
  const Primitive& first = primitives_[static_cast<std::size_t>(indices_[static_cast<std::size_t>(start)])];
  Vec3 minimum = first.minimum;
  Vec3 maximum = first.maximum;
  Vec3 centroidMinimum = 0.5 * (first.minimum + first.maximum);
  Vec3 centroidMaximum = centroidMinimum;
  for (int i = start + 1; i < start + count; ++i) {
    const Primitive& primitive =
        primitives_[static_cast<std::size_t>(indices_[static_cast<std::size_t>(i)])];
    minimum = minimum.cwiseMin(primitive.minimum);
    maximum = maximum.cwiseMax(primitive.maximum);
    const Vec3 centroid = 0.5 * (primitive.minimum + primitive.maximum);
    centroidMinimum = centroidMinimum.cwiseMin(centroid);
    centroidMaximum = centroidMaximum.cwiseMax(centroid);
  }

  // Write through the index: `nodes_` must not be referenced across push_back.
  nodes_[static_cast<std::size_t>(nodeIndex)].minimum = minimum;
  nodes_[static_cast<std::size_t>(nodeIndex)].maximum = maximum;
  nodes_[static_cast<std::size_t>(nodeIndex)].start = start;
  nodes_[static_cast<std::size_t>(nodeIndex)].count = count;
  nodes_[static_cast<std::size_t>(nodeIndex)].right = -1;

  if (count <= kLeafSize) return;  // leaf

  // --- Split at the centroid median along the widest axis ----------------
  const Vec3 extent = centroidMaximum - centroidMinimum;
  int axis = 0;
  if (extent.y() > extent.x()) axis = 1;
  if (extent.z() > extent[axis]) axis = 2;

  const int mid = start + count / 2;
  std::nth_element(
      indices_.begin() + start, indices_.begin() + mid,
      indices_.begin() + start + count,
      [this, axis](int lhs, int rhs) {
        const Primitive& left = primitives_[static_cast<std::size_t>(lhs)];
        const Primitive& right = primitives_[static_cast<std::size_t>(rhs)];
        // Compare centroid sums instead of halves: same ordering, one less
        // multiply, and it keeps the comparison exact.
        const double leftKey = left.minimum[axis] + left.maximum[axis];
        const double rightKey = right.minimum[axis] + right.maximum[axis];
        if (leftKey != rightKey) return leftKey < rightKey;
        return lhs < rhs;  // deterministic tie-break keeps builds reproducible
      });

  nodes_[static_cast<std::size_t>(nodeIndex)].count = 0;  // interior marker

  const int leftChild = static_cast<int>(nodes_.size());
  nodes_.push_back(Node{});
  BuildRecursive(leftChild, start, mid - start);

  const int rightChild = static_cast<int>(nodes_.size());
  nodes_.push_back(Node{});
  BuildRecursive(rightChild, mid, start + count - mid);

  nodes_[static_cast<std::size_t>(nodeIndex)].right = rightChild;
}

// ---------------------------------------------------------------------------
// Single-capsule queries
// ---------------------------------------------------------------------------

CollisionChecker::CapsuleHit CollisionChecker::QueryCapsule(
    const LinkCapsule& capsule, double marginMm, CollisionMode mode) const {
  CapsuleHit result;
  result.collided = false;
  result.distanceMm = kInfinity;
  result.meshIndex = -1;
  result.triangleIndex = -1;
  if (nodes_.empty()) return result;

  const double radius = std::max(capsule.radiusMm, 0.0);
  const double margin = std::max(marginMm, 0.0);
  const double broadRadius = radius + margin;
  const bool exact = (mode != CollisionMode::kFast);
  const bool deterministicProvenance = (mode == CollisionMode::kPrecise);

  // Explicit stack (depth is bounded by the median-split tree height; 64 slots
  // cover > 2^64 triangles, so the reserve is pure headroom).
  std::vector<int> stack;
  stack.reserve(64);
  stack.push_back(0);

  double bestDistance = kInfinity;
  int bestMesh = -1;
  int bestTriangle = -1;
  bool anyCandidate = false;
  double bestBound = kInfinity;

  while (!stack.empty()) {
    const int nodeIndex = stack.back();
    stack.pop_back();
    const Node& node = nodes_[static_cast<std::size_t>(nodeIndex)];

    if (exact) {
      // Branch and bound: a node whose lower bound cannot beat the best exact
      // distance found so far contains no improving triangle.
      const double lower =
          geom::SegmentAabbDistanceLowerBound(capsule.a, capsule.b, node.minimum,
                                              node.maximum) -
          radius;
      if (lower >= bestDistance) continue;
    } else {
      // kFast broadphase: slab test of the capsule against the node box,
      // dilated by radius + margin (the exact pruning primitive of T04).
      if (!geom::CapsuleAabbOverlap(capsule.a, capsule.b, broadRadius,
                                    node.minimum, node.maximum)) {
        continue;
      }
    }

    if (node.count == 0) {
      // Interior node: push both children, nearest last so that it is popped
      // first and tightens `bestDistance` as early as possible.
      const int leftChild = nodeIndex + 1;
      const int rightChild = node.right;
      if (rightChild < 0) continue;  // defensive: malformed node
      const Node& left = nodes_[static_cast<std::size_t>(leftChild)];
      const Node& right = nodes_[static_cast<std::size_t>(rightChild)];
      const double leftKey =
          geom::SegmentAabbDistanceLowerBound(capsule.a, capsule.b,
                                              left.minimum, left.maximum);
      const double rightKey =
          geom::SegmentAabbDistanceLowerBound(capsule.a, capsule.b,
                                              right.minimum, right.maximum);
      if (leftKey <= rightKey) {
        stack.push_back(rightChild);
        stack.push_back(leftChild);
      } else {
        stack.push_back(leftChild);
        stack.push_back(rightChild);
      }
      continue;
    }

    // Leaf: test the contained triangles.
    const int leafEnd = node.start + node.count;
    for (int i = node.start; i < leafEnd; ++i) {
      const Primitive& primitive =
          primitives_[static_cast<std::size_t>(indices_[static_cast<std::size_t>(i)])];
      if (exact) {
        const double distance = geom::CapsuleTriangleDistance(
            capsule.a, capsule.b, radius, primitive.a, primitive.b, primitive.c);
        const bool improves = distance < bestDistance;
        const bool ties =
            deterministicProvenance && distance == bestDistance &&
            (bestMesh < 0 ||
             ProvenanceLess(primitive.meshIndex, primitive.triangleIndex,
                            bestMesh, bestTriangle));
        if (improves || ties) {
          bestDistance = distance;
          bestMesh = primitive.meshIndex;
          bestTriangle = primitive.triangleIndex;
        }
      } else {
        // kFast: AABB reject first, then run the exact predicate *only* on the
        // surviving candidates -- the collision decision itself must never be
        // an approximation (a coarse tier may prune, never misjudge).
        if (!geom::CapsuleAabbOverlap(capsule.a, capsule.b, broadRadius,
                                      primitive.minimum, primitive.maximum)) {
          continue;  // the AABB alone proves separation beyond the margin
        }
        const double distance = geom::CapsuleTriangleDistance(
            capsule.a, capsule.b, radius, primitive.a, primitive.b, primitive.c);
        if (distance <= margin) {
          anyCandidate = true;
          const double bound =
              geom::SegmentAabbDistanceLowerBound(capsule.a, capsule.b,
                                                  primitive.minimum,
                                                  primitive.maximum) -
              radius;
          if (bound < bestBound) bestBound = bound;
        }
      }
    }
  }

  if (exact) {
    result.distanceMm = bestDistance;
    result.collided = bestDistance <= margin;
    result.meshIndex = bestMesh;
    result.triangleIndex = bestTriangle;
  } else {
    // kFast reports no provenance and only a lower bound for a *colliding*
    // candidate; when nothing is within the margin it reports +inf so that
    // `collided == (minDistanceMm <= safetyMarginMm)` always holds.
    result.distanceMm = anyCandidate ? bestBound : kInfinity;
    result.collided = anyCandidate;
  }
  return result;
}

CollisionChecker::CapsuleHit CollisionChecker::QueryCapsuleBruteForce(
    const LinkCapsule& capsule, double marginMm, CollisionMode mode) const {
  CapsuleHit result;
  result.collided = false;
  result.distanceMm = kInfinity;
  result.meshIndex = -1;
  result.triangleIndex = -1;

  const double radius = std::max(capsule.radiusMm, 0.0);
  const double margin = std::max(marginMm, 0.0);
  const double broadRadius = radius + margin;
  const bool exact = (mode != CollisionMode::kFast);
  const bool deterministicProvenance = (mode == CollisionMode::kPrecise);

  double bestDistance = kInfinity;
  double bestBound = kInfinity;
  int bestMesh = -1;
  int bestTriangle = -1;
  bool anyCandidate = false;

  for (const Primitive& primitive : primitives_) {
    if (exact) {
      const double distance = geom::CapsuleTriangleDistance(
          capsule.a, capsule.b, radius, primitive.a, primitive.b, primitive.c);
      const bool improves = distance < bestDistance;
      const bool ties =
          deterministicProvenance && distance == bestDistance &&
          (bestMesh < 0 ||
           ProvenanceLess(primitive.meshIndex, primitive.triangleIndex, bestMesh,
                          bestTriangle));
      if (improves || ties) {
        bestDistance = distance;
        bestMesh = primitive.meshIndex;
        bestTriangle = primitive.triangleIndex;
      }
    } else {
      // kFast: identical predicate order as the accelerated path.
      if (!geom::CapsuleAabbOverlap(capsule.a, capsule.b, broadRadius,
                                    primitive.minimum, primitive.maximum)) {
        continue;
      }
      const double distance = geom::CapsuleTriangleDistance(
          capsule.a, capsule.b, radius, primitive.a, primitive.b, primitive.c);
      if (distance <= margin) {
        anyCandidate = true;
        const double bound =
            geom::SegmentAabbDistanceLowerBound(capsule.a, capsule.b,
                                                primitive.minimum,
                                                primitive.maximum) -
            radius;
        if (bound < bestBound) bestBound = bound;
      }
    }
  }

  if (exact) {
    result.distanceMm = bestDistance;
    result.collided = bestDistance <= margin;
    result.meshIndex = bestMesh;
    result.triangleIndex = bestTriangle;
  } else {
    result.distanceMm = anyCandidate ? bestBound : kInfinity;
    result.collided = anyCandidate;
  }
  return result;
}

void CollisionChecker::AddSelfCollision(const CollisionQuery& query,
                                         CollisionHit* hit) const {
  if (!selfCollisionEnabled_) return;  // reported as unmodeled in FinalizeProof
  for (std::size_t i = 0; i < query.capsules.size(); ++i) {
    for (std::size_t j = i + 1; j < query.capsules.size(); ++j) {
      const LinkCapsule& first = query.capsules[i];
      const LinkCapsule& second = query.capsules[j];
      if (std::abs(first.linkIndex - second.linkIndex) <= 1) continue;
      const double distance = geom::SegmentSegmentDistance(
          first.a, first.b, second.a, second.b) - first.radiusMm -
          second.radiusMm;
      if (distance <= query.safetyMarginMm &&
          (distance < hit->minDistanceMm || !hit->selfCollision)) {
        hit->collided = true;
        hit->selfCollision = true;
        hit->minDistanceMm = distance;
        hit->linkIndex = first.linkIndex;
        hit->meshIndex = -2;
        hit->triangleIndex = second.linkIndex;
      }
    }
  }
}

void CollisionChecker::FinalizeProof(CollisionHit* hit, bool swept,
                                      const CollisionQuery* query) const {
  hit->collisionSources.clear();
  hit->checkedScope.clear();
  hit->unmodeledEntities.clear();
  if (scene_.workpieceGeometryComplete && !scene_.workpiece.IsEmpty() &&
      !scene_.workpiece.triangles.empty()) {
    hit->collisionSources.push_back("workpiece");
    hit->checkedScope.push_back("workpiece_geometry");
  } else {
    hit->unmodeledEntities.push_back("workpiece_geometry");
  }
  if (!scene_.obstacles.empty() && scene_.obstacleGeometryComplete) {
    hit->collisionSources.push_back("obstacles_or_fixtures");
    hit->checkedScope.push_back("obstacles_or_fixtures_geometry");
  } else if (!scene_.obstacles.empty()) {
    hit->unmodeledEntities.push_back("obstacles_or_fixtures_geometry");
  }
  for (const std::string& entity : scene_.unmodeledCollisionEntities) {
    hit->unmodeledEntities.push_back(entity);
  }
  if (query != nullptr && !query->capsules.empty()) {
    hit->collisionSources.push_back("robot_capsules");
    hit->checkedScope.push_back("robot_link_capsule_envelopes");
  }
  bool hasSelfCollisionPairs = false;
  if (query != nullptr) {
    for (std::size_t i = 0; i < query->capsules.size(); ++i) {
      for (std::size_t j = i + 1; j < query->capsules.size(); ++j) {
        if (std::abs(query->capsules[i].linkIndex -
                    query->capsules[j].linkIndex) > 1) {
          hasSelfCollisionPairs = true;
        }
      }
    }
  }
  if (hasSelfCollisionPairs) {
    if (selfCollisionEnabled_) {
      hit->collisionSources.push_back("robot_self_collision");
      hit->checkedScope.push_back("non_adjacent_capsule_pairs");
    } else {
      // Not checked, so it must not read as covered: the proof stays partial.
      hit->unmodeledEntities.push_back("robot_self_collision");
    }
  }
  bool hasToolEnvelope = false;
  if (query != nullptr) {
    for (const LinkCapsule& capsule : query->capsules) {
      if (capsule.linkIndex == scene_.robot.dof) {
        hasToolEnvelope = true;
        break;
      }
    }
  }
  if (hasToolEnvelope) {
    hit->collisionSources.push_back("tool_ball_cage_envelope");
    hit->checkedScope.push_back("tool_ball_cage_conservative_envelope");
  } else {
    hit->unmodeledEntities.push_back("tool_ball_cage_conservative_envelope");
  }
  hit->strictCcd = false;
  if (swept) {
    hit->proofStatus = "approximate";
    hit->unmodeledEntities.push_back("strict_swept_ccd");
  } else if (hit->unmodeledEntities.empty()) {
    hit->proofStatus = "complete";
  } else {
    hit->proofStatus = "partial";
  }
}


void CollisionChecker::ValidateQuery(const CollisionQuery& query) const {
  if (!IsValidCollisionMode(query.mode)) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "invalid CollisionMode value passed to CollisionChecker::query",
        nlohmann::json{{"mode", static_cast<int>(query.mode)},
                       {"allowed", {"fast", "balanced", "precise"}}});
  }
  if (!std::isfinite(query.safetyMarginMm) || query.safetyMarginMm < 0.0) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "CollisionQuery.safety_margin_mm must be a finite non-negative value",
        nlohmann::json{{"field", "safety_margin_mm"},
                       {"value", query.safetyMarginMm}});
  }
  for (std::size_t i = 0; i < query.capsules.size(); ++i) {
    const LinkCapsule& capsule = query.capsules[i];
    if (!capsule.IsValid()) {
      throw InspectError(
          ErrorCode::kConfigInvalid,
          "CollisionQuery capsule is malformed (need finite endpoints and a "
          "positive radius)",
          nlohmann::json{{"field", "capsules"},
                         {"index", i},
                         {"link_index", capsule.linkIndex},
                         {"radius_mm", capsule.radiusMm}});
    }
  }
}

CollisionHit CollisionChecker::query(const CollisionQuery& query) const {
  ValidateQuery(query);
  if (!built_) {
    throw InspectError(
        ErrorCode::kInternal,
        "CollisionChecker::build() must be called before query()",
        nlohmann::json{{"field", "bvh"}});
  }

  CollisionHit hit;
  for (const LinkCapsule& capsule : query.capsules) {
    const CapsuleHit capsuleHit =
        QueryCapsule(capsule, query.safetyMarginMm, query.mode);
    hit.collided = hit.collided || capsuleHit.collided;
    if (capsuleHit.distanceMm < hit.minDistanceMm) {
      hit.minDistanceMm = capsuleHit.distanceMm;
      hit.linkIndex = capsule.linkIndex;
      hit.meshIndex = capsuleHit.meshIndex;
      hit.triangleIndex = capsuleHit.triangleIndex;
    }
  }
  if (hit.minDistanceMm <= query.safetyMarginMm) hit.collided = true;
  AddSelfCollision(query, &hit);
  FinalizeProof(&hit, false, &query);
  return hit;
}

CollisionHit CollisionChecker::querySceneOnly(const CollisionQuery& query) const {
  ValidateQuery(query);
  if (!built_) {
    throw InspectError(
        ErrorCode::kInternal,
        "CollisionChecker::build() must be called before query()",
        nlohmann::json{{"field", "bvh"}});
  }

  CollisionHit hit;
  for (const LinkCapsule& capsule : query.capsules) {
    const CapsuleHit capsuleHit =
        QueryCapsule(capsule, query.safetyMarginMm, query.mode);
    hit.collided = hit.collided || capsuleHit.collided;
    if (capsuleHit.distanceMm < hit.minDistanceMm) {
      hit.minDistanceMm = capsuleHit.distanceMm;
      hit.linkIndex = capsule.linkIndex;
      hit.meshIndex = capsuleHit.meshIndex;
      hit.triangleIndex = capsuleHit.triangleIndex;
    }
  }
  if (hit.minDistanceMm <= query.safetyMarginMm) hit.collided = true;
  return hit;
}

bool CollisionChecker::CapsuleWithinMargin(const LinkCapsule& capsule,
                                           double marginMm) const {
  if (nodes_.empty()) return false;
  const double radius = std::max(capsule.radiusMm, 0.0);
  const double margin = std::max(marginMm, 0.0);
  const double broadRadius = radius + margin;
  std::vector<int> stack;
  stack.reserve(64);
  stack.push_back(0);
  while (!stack.empty()) {
    const int nodeIndex = stack.back();
    stack.pop_back();
    const Node& node = nodes_[static_cast<std::size_t>(nodeIndex)];
    // A node whose exact segment-AABB lower bound already exceeds the margin
    // cannot contain a triangle within the margin.  Strict `>` keeps a
    // triangle sitting exactly at the margin (distance == margin counts).
    const double lower =
        geom::SegmentAabbDistanceLowerBound(capsule.a, capsule.b, node.minimum,
                                            node.maximum) -
        radius;
    if (lower > margin) continue;
    if (node.count == 0) {
      const int leftChild = nodeIndex + 1;
      const int rightChild = node.right;
      if (rightChild < 0) continue;
      stack.push_back(leftChild);
      stack.push_back(rightChild);
      continue;
    }
    const int leafEnd = node.start + node.count;
    for (int i = node.start; i < leafEnd; ++i) {
      const Primitive& primitive =
          primitives_[static_cast<std::size_t>(indices_[static_cast<std::size_t>(i)])];
      if (!geom::CapsuleAabbOverlap(capsule.a, capsule.b, broadRadius,
                                    primitive.minimum, primitive.maximum)) {
        continue;
      }
      if (geom::CapsuleTriangleDistance(capsule.a, capsule.b, radius,
                                        primitive.a, primitive.b,
                                        primitive.c) <= margin) {
        return true;
      }
    }
  }
  return false;
}

bool CollisionChecker::sceneClear(const CollisionQuery& query) const {
  ValidateQuery(query);
  if (!built_) {
    throw InspectError(
        ErrorCode::kInternal,
        "CollisionChecker::build() must be called before query()",
        nlohmann::json{{"field", "bvh"}});
  }
  for (const LinkCapsule& capsule : query.capsules) {
    if (CapsuleWithinMargin(capsule, query.safetyMarginMm)) return false;
  }
  return true;
}

namespace {

double SegmentSegmentDistance(const Vec3& p1, const Vec3& q1, const Vec3& p2,
                              const Vec3& q2) {
  const Vec3 d1 = q1 - p1;
  const Vec3 d2 = q2 - p2;
  const Vec3 r = p1 - p2;
  const double a = d1.squaredNorm();
  const double e = d2.squaredNorm();
  const double f = d2.dot(r);
  const double tiny = 1e-12;
  if (a <= tiny && e <= tiny) return r.norm();
  double s = 0.0;
  double t = 0.0;
  if (a <= tiny) {
    s = 0.0;
    t = std::min(1.0, std::max(0.0, f / e));
  } else {
    const double c = d1.dot(r);
    if (e <= tiny) {
      t = 0.0;
      s = std::min(1.0, std::max(0.0, -c / a));
    } else {
      const double b = d1.dot(d2);
      const double denominator = a * e - b * b;
      s = (denominator > tiny)
              ? std::min(1.0, std::max(0.0, (b * f - c * e) / denominator))
              : 0.0;
      t = (b * s + f) / e;
      if (t < 0.0) {
        t = 0.0;
        s = std::min(1.0, std::max(0.0, -c / a));
      } else if (t > 1.0) {
        t = 1.0;
        s = std::min(1.0, std::max(0.0, (b - c) / a));
      }
    }
  }
  return ((p1 + d1 * s) - (p2 + d2 * t)).norm();
}

}  // namespace

bool CollisionChecker::selfCollisionClear(
    const std::vector<LinkCapsule>& capsules, double marginMm) const {
  const std::size_t count = capsules.size();
  if (count < 2) return true;
  const double margin = std::max(marginMm, 0.0);
  const double connectedEps = 1e-6;
  for (std::size_t i = 0; i < count; ++i) {
    for (std::size_t j = i + 1; j < count; ++j) {
      const LinkCapsule& first = capsules[i];
      const LinkCapsule& second = capsules[j];
      if ((first.a - second.a).norm() <= connectedEps ||
          (first.a - second.b).norm() <= connectedEps ||
          (first.b - second.a).norm() <= connectedEps ||
          (first.b - second.b).norm() <= connectedEps) {
        continue;
      }
      const double distance = SegmentSegmentDistance(first.a, first.b,
                                                    second.a, second.b) -
                              first.radiusMm - second.radiusMm;
      if (distance <= margin) return false;
    }
  }
  return true;
}

CollisionHit CollisionChecker::queryBruteForce(const CollisionQuery& query) const {
  ValidateQuery(query);
  if (!built_) {
    throw InspectError(
        ErrorCode::kInternal,
        "CollisionChecker::build() must be called before queryBruteForce()",
        nlohmann::json{{"field", "bvh"}});
  }

  CollisionHit hit;
  for (const LinkCapsule& capsule : query.capsules) {
    const CapsuleHit capsuleHit =
        QueryCapsuleBruteForce(capsule, query.safetyMarginMm, query.mode);
    hit.collided = hit.collided || capsuleHit.collided;
    if (capsuleHit.distanceMm < hit.minDistanceMm) {
      hit.minDistanceMm = capsuleHit.distanceMm;
      hit.linkIndex = capsule.linkIndex;
      hit.meshIndex = capsuleHit.meshIndex;
      hit.triangleIndex = capsuleHit.triangleIndex;
    }
  }
  if (hit.minDistanceMm <= query.safetyMarginMm) hit.collided = true;
  AddSelfCollision(query, &hit);
  FinalizeProof(&hit, false, &query);
  return hit;
}

CollisionHit CollisionChecker::querySwept(const CollisionQuery& prev,
                                          const CollisionQuery& curr) const {
  ValidateQuery(prev);
  ValidateQuery(curr);
  if (!built_) {
    throw InspectError(
        ErrorCode::kInternal,
        "CollisionChecker::build() must be called before querySwept()",
        nlohmann::json{{"field", "bvh"}});
  }

  const double margin = std::max(prev.safetyMarginMm, curr.safetyMarginMm);
  const CollisionMode mode = curr.mode;

  CollisionHit hit;
  for (const LinkCapsule& current : curr.capsules) {
    // Match the previous configuration by link index; a link that only exists
    // in the current configuration is treated as static.
    const LinkCapsule* previous = nullptr;
    for (const LinkCapsule& candidate : prev.capsules) {
      if (candidate.linkIndex == current.linkIndex) {
        previous = &candidate;
        break;
      }
    }
    if (previous == nullptr) previous = &current;

    const double radius = std::max(current.radiusMm, 0.0);
    const Vec3 axisMidPrev = kSweepHalfFactor * (previous->a + previous->b);
    const Vec3 axisMidCurr = kSweepHalfFactor * (current.a + current.b);

    // Sagitta of the link's rotation about its own centre:
    //   gap = (L / 2) * (1 - cos(theta / 2)),  L = longest axis length,
    // i.e. how far the chord between the two axis directions deviates from the
    // true arc. It is exactly 0 for a pure translation, so a large lateral move
    // does not inflate the body test (unlike a 0.5 * axis-spread term).
    const Vec3 previousAxis = previous->b - previous->a;
    const Vec3 currentAxis = current.b - current.a;
    const double previousLength = previousAxis.norm();
    const double currentLength = currentAxis.norm();
    const double linkLength = std::max(previousLength, currentLength);
    double arcGap = 0.0;
    if (previousLength > geom::kGeometryEpsilon &&
        currentLength > geom::kGeometryEpsilon && linkLength > 0.0) {
      double cosine = previousAxis.dot(currentAxis) /
                      (previousLength * currentLength);
      cosine = std::max(-1.0, std::min(1.0, cosine));
      const double theta = std::acos(cosine);
      arcGap = kSweepHalfFactor * linkLength * (1.0 - std::cos(kSweepHalfFactor * theta));
      if (!std::isfinite(arcGap) || arcGap < 0.0) arcGap = 0.0;
    }

    // 1. ball swept by endpoint a, 2. by endpoint b (both exact for a point),
    // 3. the link body, widened by the rotational sagitta only.
    const std::array<LinkCapsule, 3> sweeps = {
        LinkCapsule{current.linkIndex, previous->a, current.a, radius},
        LinkCapsule{current.linkIndex, previous->b, current.b, radius},
        LinkCapsule{current.linkIndex, axisMidPrev, axisMidCurr,
                    radius + arcGap}};

    for (const LinkCapsule& sweep : sweeps) {
      const CapsuleHit capsuleHit = QueryCapsule(sweep, margin, mode);
      hit.collided = hit.collided || capsuleHit.collided;
      if (capsuleHit.distanceMm < hit.minDistanceMm) {
        hit.minDistanceMm = capsuleHit.distanceMm;
        hit.linkIndex = current.linkIndex;
        hit.meshIndex = capsuleHit.meshIndex;
        hit.triangleIndex = capsuleHit.triangleIndex;
      }
    }
  }
  if (hit.minDistanceMm <= margin) hit.collided = true;
  AddSelfCollision(curr, &hit);
  FinalizeProof(&hit, true, &curr);
  return hit;
}

}  // namespace inspect_studio
