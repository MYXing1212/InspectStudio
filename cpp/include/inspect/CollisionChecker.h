// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// T04 collision detection: self-built bounding volume hierarchy over the scene
// triangle soup plus the capsule primitives from `inspect/GeometryPrimitives.h`.
//
// Decision D14 (docs/research/01-三仓库复用决策.md §6): the collision backend is
// *self-built* -- hpp-fcl / fcl / OMPL / Boost.Geometry are deliberately NOT
// used. Zero third-party dependency is a hard constraint of this task.
//
// Three-tier precision (research §2.1: "think must be absorbed, no separate
// enum vocabulary"): the tiers are mapped 1:1 from the project-wide
// `FidelityProfile` level via `CollisionModeFromFidelity()`; they are not a
// second, independent fidelity scale.
//
//   kFast     -- AABB broadphase (capsule-vs-node / capsule-vs-triangle-AABB,
//                `CapsuleAabbOverlap`) pruned by `radius + safetyMargin`, plus
//                the exact `CapsuleTriangleDistance` *only* for the surviving
//                candidates. No global minimum resolution and no provenance:
//                `minDistanceMm` is only an AABB lower bound of a colliding
//                candidate, and `+inf` when nothing is inside the margin, so
//                `collided == (minDistanceMm <= safetyMarginMm)` still holds.
//   kBalanced -- full BVH branch and bound: resolves the exact global minimum
//                distance plus the closest triangle (provenance included).
//   kPrecise  -- same exact kernel as kBalanced; the only difference is that
//                equal distances are broken deterministically by
//                (meshIndex, triangleIndex) instead of "first strict minimum
//                wins", so the reported triangle does not depend on traversal
//                order. Numbers are identical to kBalanced.
//
// Numeric contract (asserted in tests/test_t04_collision.py):
//     collided:  fast == balanced == precise        (all three agree)
//     distance:  balanced.minDistanceMm == precise.minDistanceMm   (exact)
//                fast.minDistanceMm is a lower bound for a colliding
//                candidate only -- use kBalanced / kPrecise when the actual
//                clearance is needed.
// The "no false negatives" safety property (a coarse tier may over-report but
// must never miss) holds by construction: the broadphase only *prunes*, and
// the collision decision itself is always the exact predicate.

#ifndef INSPECT_COLLISION_CHECKER_H_
#define INSPECT_COLLISION_CHECKER_H_

#include "inspect/GeometryPrimitives.h"
#include "inspect/Scene.h"
#include "inspect/Types.h"

#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace inspect_studio {

// ---------------------------------------------------------------------------
// Precision tiers
// ---------------------------------------------------------------------------

enum class CollisionMode { kFast = 0, kBalanced = 1, kPrecise = 2 };

inline const char* CollisionModeToString(CollisionMode mode) noexcept {
  switch (mode) {
    case CollisionMode::kFast: return "fast";
    case CollisionMode::kBalanced: return "balanced";
    case CollisionMode::kPrecise: return "precise";
  }
  return "balanced";
}

inline bool IsValidCollisionMode(CollisionMode mode) noexcept {
  switch (mode) {
    case CollisionMode::kFast:
    case CollisionMode::kBalanced:
    case CollisionMode::kPrecise:
      return true;
  }
  return false;
}

/// Strict string -> enum conversion. Unknown names raise CONFIG_INVALID with
/// the list of allowed values in `details` (no silent defaulting).
inline CollisionMode CollisionModeFromString(const std::string& name) {
  if (name == "fast") return CollisionMode::kFast;
  if (name == "balanced") return CollisionMode::kBalanced;
  if (name == "precise") return CollisionMode::kPrecise;
  throw InspectError(ErrorCode::kConfigInvalid,
                     "Unknown CollisionMode: " + name,
                     nlohmann::json{{"field", "collision.mode"},
                                    {"value", name},
                                    {"allowed", {"fast", "balanced", "precise"}}});
}

/// Maps the project-wide fidelity tier onto the collision tier. This is the
/// only sanctioned mapping (D7 / architecture §9.9); do not invent a second
/// fidelity vocabulary.
inline CollisionMode CollisionModeFromFidelity(Level level) noexcept {
  switch (level) {
    case Level::kLow: return CollisionMode::kFast;
    case Level::kMid: return CollisionMode::kBalanced;
    case Level::kHigh: return CollisionMode::kPrecise;
  }
  return CollisionMode::kBalanced;
}

// ---------------------------------------------------------------------------
// Query / result payloads
// ---------------------------------------------------------------------------

/// One link of the robot approximated by a capsule in world coordinates (mm).
struct LinkCapsule {
  int linkIndex = -1;
  Vec3 a = Vec3::Zero();
  Vec3 b = Vec3::Zero();
  double radiusMm = 0.0;

  bool IsValid() const noexcept {
    return linkIndex >= 0 && a.allFinite() && b.allFinite() &&
           std::isfinite(radiusMm) && radiusMm > 0.0;
  }
};

/// Input of one collision query.
struct CollisionQuery {
  std::vector<LinkCapsule> capsules;  ///< world frame, mm
  double safetyMarginMm = 0.0;
  CollisionMode mode = CollisionMode::kBalanced;
};

/// Result of one collision query.
struct CollisionHit {
  bool collided = false;
  /// Exact clearance for kBalanced / kPrecise (negative = penetration depth,
  /// `-radius` when the capsule axis pierces a triangle); for kFast only an
  /// AABB lower bound of a colliding candidate, `+inf` when nothing is inside
  /// the safety margin. `collided == (minDistanceMm <= safetyMarginMm)` holds
  /// in every tier.
  double minDistanceMm = std::numeric_limits<double>::infinity();
  int linkIndex = -1;
  int meshIndex = -1;      ///< -1 = workpiece, >= 0 = obstacles[meshIndex], -2 = robot self-collision
  int triangleIndex = -1;  ///< triangle index inside that mesh
  bool selfCollision = false;
  std::string proofStatus = "partial";  ///< complete | partial | approximate
  StringVec collisionSources;
  StringVec checkedScope;
  StringVec unmodeledEntities;
  bool strictCcd = false;

  nlohmann::json ToJson() const {
    nlohmann::json out;
    out["collided"] = collided;
    // JSON has no infinity literal; report a null for "no candidate" so the
    // payload stays valid and lossless.
    if (std::isfinite(minDistanceMm)) {
      out["min_distance_mm"] = minDistanceMm;
    } else {
      out["min_distance_mm"] = nullptr;
    }
    out["link_index"] = linkIndex;
    out["mesh_index"] = meshIndex;
    out["triangle_index"] = triangleIndex;
    out["self_collision"] = selfCollision;
    out["proof_status"] = proofStatus;
    out["collision_sources"] = collisionSources;
    out["checked_scope"] = checkedScope;
    out["unmodeled_entities"] = unmodeledEntities;
    out["strict_ccd"] = strictCcd;
    return out;
  }
};

// ---------------------------------------------------------------------------
// CollisionChecker
// ---------------------------------------------------------------------------

class CollisionChecker {
 public:
  /// The scene is *referenced*, not copied: geometry can be large (10^5
  /// triangles). The Python binding attaches `py::keep_alive` so the scene
  /// cannot be garbage collected while a checker is alive.
  explicit CollisionChecker(const Scene& scene);
  CollisionChecker(const Scene& scene, const DoubleVec& linkRadiiMm);

  CollisionChecker(const CollisionChecker&) = default;
  CollisionChecker& operator=(const CollisionChecker&) = delete;

  /// Builds the checker from the `collision` block of robot.json:
  ///   { "link_radii_mm": [...], "safety_margin_mm": 5.0, "mode": "balanced" }
  /// Throws CONFIG_INVALID when the block is missing or malformed. The radii
  /// length is validated in build().
  static CollisionChecker FromConfig(const Scene& scene,
                                     const std::string& robotJsonText);

  // --- Configuration ------------------------------------------------------
  /// Records the per-link capsule radii. Length must be
  /// `linkFrames().size()` == dof + 1 (6 axes + tool); validated by build().
  void setLinkRadii(const DoubleVec& linkRadiiMm);
  const DoubleVec& linkRadii() const noexcept { return linkRadii_; }
  bool linkRadiiSpecified() const noexcept { return linkRadiiSpecified_; }

  /// Expected capsule-chain length: base + dof links + tool frame.
  std::size_t expectedLinkCount() const noexcept {
    return static_cast<std::size_t>(scene_.robot.dof) + 1;
  }

  void setSafetyMarginMm(double safetyMarginMm);
  double safetyMarginMm() const noexcept { return safetyMarginMm_; }
  /// Configured conservative flange/tool envelope length in mm. Zero means
  /// the robot configuration did not provide this geometry and proof is partial.
  double toolEnvelopeLengthMm() const noexcept { return toolEnvelopeLengthMm_; }
  void setToolEnvelopeLengthMm(double lengthMm);

  /// Robot self-collision between non-adjacent link capsules.
  ///
  /// OFF by default. `link_radii_mm` ships as TODO_CONFIRM placeholder
  /// envelopes; with placeholder radii the compact wrist of the demo arm reads
  /// as "self-colliding" at ordinary inspection poses (measured 2026-12-02:
  /// link1-link3 -10 mm, link3-link5 -77 mm at q=[34,69,-80,0,80,0] deg). That
  /// is a false positive of the envelope, not of the robot. Whether
  /// self-collision belongs in the release gate is a product decision
  /// (GPU-first design §14.6), so it must be switched on explicitly together
  /// with confirmed radii. While it is off, `robot_self_collision` is reported
  /// as an unmodeled entity and the proof can never be `complete`.
  bool selfCollisionEnabled() const noexcept { return selfCollisionEnabled_; }
  void setSelfCollisionEnabled(bool enabled) noexcept {
    selfCollisionEnabled_ = enabled;
  }

  void setDefaultMode(CollisionMode mode);
  CollisionMode defaultMode() const noexcept { return defaultMode_; }

  /// Convenience: fills margin + mode from the configured defaults.
  CollisionQuery makeQuery(const std::vector<LinkCapsule>& capsules) const;

  /// Builds the capsule chain for one joint configuration from
  /// `KinematicChain::linkFrames()`:
  ///   capsule[i] = seg(frames[i].p, frames[i+1].p), radius linkRadii()[i]
  /// (i = 0 .. dof-1). When `sensorOffsetMm` > 0 an extra capsule
  /// (linkIndex = dof) covers the flange->sensor body along
  /// frames.back()'s +Z axis using linkRadii().back().
  std::vector<LinkCapsule> buildLinkCapsules(
      const std::vector<Isometry3d>& linkFrames,
      double sensorOffsetMm = 0.0) const;

  // --- Build / query ------------------------------------------------------
  /// Flattens the scene triangles and builds the BVH. Call once per scene; the
  /// scene must not change afterwards (the checker caches AABBs).
  ///
  /// Configuration validation: `collision.link_radii_mm` must contain exactly
  /// `expectedLinkCount()` (== dof + 1) entries, otherwise CONFIG_INVALID is
  /// raised with `expected` / `actual` in `details`.
  ///
  /// INTENTIONAL BEHAVIOUR -- the radii check only runs when radii were
  /// supplied (via `setLinkRadii()` / `from_config()` / the two-argument
  /// constructor). A checker used purely as a geometric engine -- the caller
  /// passes fully-formed `LinkCapsule`s that carry their own `radiusMm` --
  /// never needs the per-link radius array, so requiring one would be a false
  /// precondition. An empty radius list therefore means "the radii are
  /// supplied per query", NOT "validation was forgotten". Do not "fix" this
  /// into an unconditional check.
  void build();
  bool built() const noexcept { return built_; }

  CollisionHit query(const CollisionQuery& query) const;

  /// Same capsule-vs-scene pass as ``query`` without the robot self-collision
  /// pass (``AddSelfCollision``) or proof bookkeeping.  Boolean callers that
  /// run their own geometric adjacency test (``sim.pose_probe.CollisionProbe``)
  /// need the pure scene clearance so a self hit cannot mask a scene hit in
  /// the single minimum distance.
  CollisionHit querySceneOnly(const CollisionQuery& query) const;

  /// Boolean scene clearance: true when no capsule comes within
  /// ``query.safetyMarginMm`` of the scene.  Same predicate as
  /// ``querySceneOnly(query).collided`` but the branch-and-bound prunes by the
  /// safety margin instead of tracking the exact global minimum distance, so a
  /// clearance query stops as soon as the margin is proven clear (planning
  /// gates call this thousands of times per route).
  bool sceneClear(const CollisionQuery& query) const;

  /// Geometric self-collision boolean: true when no pair of non-connected
  /// capsules touches within ``max(0, marginMm)``.  Capsules that share an
  /// endpoint (distance <= 1e-6) are connected at a joint and skipped; every
  /// other pair uses the same Ericson segment distance as the Python reference
  /// in ``sim.pose_probe.CollisionProbe._self_collision``.
  bool selfCollisionClear(const std::vector<LinkCapsule>& capsules,
                          double marginMm) const;

  /// Continuous collision detection approximation between two configurations.
  ///
  /// For every link the sweep of the capsule between `prev` and `curr` is
  /// enveloped by three tests and the minimum is reported:
  ///   1. capsule(prev.a -> curr.a, r) -- exactly the ball swept by endpoint a,
  ///   2. capsule(prev.b -> curr.b, r) -- exactly the ball swept by endpoint b,
  ///   3. capsule(midOfPrev -> midOfCurr, r + arcGap) -- the link body, where
  ///      arcGap = (L/2) * (1 - cos(theta/2)) is the sagitta of the link's
  ///      rotation (theta = angle between the two axis directions, L = longest
  ///      axis length); arcGap is 0 for a pure translation, so a large lateral
  ///      move does not inflate the test.
  ///
  /// This is a *pre-filter*. It is exact for a translated endpoint ball, but the
  /// interior of the swept body is only covered by the mid track, so a very
  /// long single step could still slip through. A rigorous test needs the
  /// distance to the convex hull of the two capsules (GJK/EPA), which decision
  /// D14 rules out; the planner therefore keeps step sizes bounded and
  /// re-checks the resulting configurations with kPrecise.
  CollisionHit querySwept(const CollisionQuery& prev,
                          const CollisionQuery& curr) const;

  /// Ground truth reference without any acceleration structure. Provided for
  /// the BVH-vs-brute-force consistency tests (QA) and for debugging; it
  /// implements exactly the same per-triangle predicates as `query`.
  CollisionHit queryBruteForce(const CollisionQuery& query) const;

  std::size_t bvhNodeCount() const noexcept { return nodes_.size(); }
  std::size_t triangleCount() const noexcept { return primitives_.size(); }

 private:
  /// Flattened BVH node. Nodes live in one contiguous `std::vector`; children
  /// are addressed by index (the left child is always `nodeIndex + 1`), which
  /// avoids pointer chasing and keeps the traversal cache friendly. This is the
  /// only structural idea borrowed from TubeInspectSimu's
  /// Geometry/SpatialIndex.h:131-300 -- its code (CGAL-dependent) was NOT used.
  struct Node {
    Vec3 minimum = Vec3::Zero();
    Vec3 maximum = Vec3::Zero();
    int start = 0;   ///< first index into indices_ (leaf only)
    int count = 0;   ///< triangle count; 0 marks an interior node
    int right = -1;  ///< interior: index of the right child; leaf: -1
  };

  /// World-space triangle plus its provenance (mesh -1 == workpiece).
  struct Primitive {
    Vec3 a = Vec3::Zero();
    Vec3 b = Vec3::Zero();
    Vec3 c = Vec3::Zero();
    Vec3 minimum = Vec3::Zero();
    Vec3 maximum = Vec3::Zero();
    int meshIndex = -1;
    int triangleIndex = -1;
  };

  /// Result of one capsule against the whole scene.
  struct CapsuleHit {
    bool collided = false;
    double distanceMm = std::numeric_limits<double>::infinity();
    int meshIndex = -1;
    int triangleIndex = -1;
  };

  void AppendMesh(const Mesh& mesh, int meshIndex);
  void BuildRecursive(int nodeIndex, int start, int count);
  CapsuleHit QueryCapsule(const LinkCapsule& capsule, double marginMm,
                          CollisionMode mode) const;
  /// True when some scene triangle lies within ``marginMm`` of the capsule
  /// surface.  Exact predicate, margin-pruned traversal.
  bool CapsuleWithinMargin(const LinkCapsule& capsule, double marginMm) const;
  CapsuleHit QueryCapsuleBruteForce(const LinkCapsule& capsule,
                                    double marginMm, CollisionMode mode) const;
  void ValidateQuery(const CollisionQuery& query) const;
  void AddSelfCollision(const CollisionQuery& query, CollisionHit* hit) const;
  void FinalizeProof(CollisionHit* hit, bool swept,
                      const CollisionQuery* query = nullptr) const;

  const Scene& scene_;
  DoubleVec linkRadii_;
  bool linkRadiiSpecified_ = false;
  double safetyMarginMm_ = 0.0;
  double toolEnvelopeLengthMm_ = 0.0;
  bool selfCollisionEnabled_ = false;
  CollisionMode defaultMode_ = CollisionMode::kBalanced;

  std::vector<Primitive> primitives_;
  std::vector<int> indices_;
  std::vector<Node> nodes_;
  bool built_ = false;
};

}  // namespace inspect_studio

#endif  // INSPECT_COLLISION_CHECKER_H_
