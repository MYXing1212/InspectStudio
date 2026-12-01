// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Scene aggregate: robot reference, workpiece mesh, obstacles, cage markers,
// tracker cameras and pluggable external axes. Geometry is consumed purely as
// Eigen arrays so the C++ kernel never depends on Open3D (architecture §9.8).

#ifndef INSPECT_SCENE_H_
#define INSPECT_SCENE_H_

#include "inspect/Types.h"

#include <array>
#include <string>

namespace inspect_studio {

/// Triangle mesh in world/base coordinates (mm).
struct Mesh {
  std::string id;
  Vec3Vec vertices;
  Vec3Vec normals;
  std::vector<std::array<int, 3>> triangles;

  bool IsEmpty() const noexcept { return vertices.empty(); }

  /// Cheap structural sanity check; topology errors are reported by the
  /// Python scene builder before data reaches the kernel.
  bool Validate() const noexcept {
    for (const Vec3& vertex : vertices) {
      if (!vertex.allFinite()) return false;
    }
    for (const Vec3& normal : normals) {
      if (!normal.allFinite()) return false;
    }
    for (const std::array<int, 3>& tri : triangles) {
      if (tri[0] < 0 || tri[1] < 0 || tri[2] < 0) return false;
      if (static_cast<std::size_t>(tri[0]) >= vertices.size() ||
          static_cast<std::size_t>(tri[1]) >= vertices.size() ||
          static_cast<std::size_t>(tri[2]) >= vertices.size()) {
        return false;
      }
    }
    return true;
  }
};

using MeshVec = std::vector<Mesh>;

/// Rigid transform from flange frame to sensor frame, plus model provenance.
/// The URDF path is the preferred source (rule 3); JSON DH parameters are the
/// documented fallback. Values remain "TODO_CONFIRM" until calibrated.
struct RobotReference {
  std::string modelName = kTodoConfirm;
  std::string kinematicsSource = kTodoConfirm;  // "dh" | "urdf"
  std::string urdfPath;
  std::string rootLink;
  std::string tipLink;
  int dof = 6;
  Isometry3d flangeToSensor = Isometry3d::Identity();

  bool Validate() const noexcept {
    return dof == 6 && flangeToSensor.matrix().allFinite();
  }
};

/// Parametric ball-cage marker set. Positions are expressed in the ball-cage
/// local frame (sim/scene_builder.py `_marker_layout` emits cage-frame points);
/// TrackerVisibilityChecker transforms them to world coordinates via
/// sensorPose * T_sensor_cage. Ids are stable across runs.
struct MarkerSet {
  Vec3Vec positions;
  StringVec ids;
  double diameterMm = 0.0;
  std::string idPrefix = kTodoConfirm;

  std::size_t size() const noexcept { return positions.size(); }

  bool Validate() const noexcept {
    if (ids.size() != positions.size()) return false;
    for (const Vec3& point : positions) {
      if (!point.allFinite()) return false;
    }
    return true;
  }
};

/// Alias matching the class diagram's MarkerSetHolder placeholder class.
using MarkerSetHolder = MarkerSet;

/// Pluggable external axis (linear rail / rotary table). Discrete customer
/// configurations append elements without changing the top-level schema.
struct ExternalAxisSpec {
  std::string id = kTodoConfirm;
  AxisKind kind = AxisKind::kLinear;
  double limitMin = 0.0;
  double limitMax = 0.0;
  bool enabled = false;
  bool carriedObject = false;

  // Workpiece-side opt-in (ADR-001). mountPose is T_WP, the pivot of this axis
  // in world coordinates; objectMount is the workpiece pose at zero axis value.
  // These fields are deliberately NOT serialised by KinematicChain::ToJson().
  Isometry3d mountPose = Isometry3d::Identity();
  bool hasMountPose = false;
  Isometry3d objectMount = Isometry3d::Identity();

  bool Validate() const noexcept {
    if (!std::isfinite(limitMin) || !std::isfinite(limitMax) ||
        limitMin >= limitMax) {
      return false;
    }
    if (hasMountPose &&
        (!mountPose.matrix().allFinite() || !objectMount.matrix().allFinite())) {
      return false;
    }
    return true;
  }
};

using ExternalAxisSpecVec = std::vector<ExternalAxisSpec>;

/// Tracker camera. Exactly two cameras are required for D4 fixed stereo; the
/// container supports multi-camera extension without a schema change.
struct TrackerCamera {
  std::string id = kTodoConfirm;
  Isometry3d extrinsic = Isometry3d::Identity();
  double fovDeg = 0.0;
  bool attachedToArm = false;

  bool Validate() const noexcept {
    return !id.empty() && extrinsic.matrix().allFinite() &&
           std::isfinite(fovDeg) && fovDeg > 0.0;
  }
};

using TrackerCameraVec = std::vector<TrackerCamera>;

/// T02 scene aggregate. T03/T04 add algorithms but must not change these
/// fields: they are the frozen data contract between Python and C++.
struct Scene {
  RobotReference robot;
  MeshVec obstacles;
  Mesh workpiece;
  ExternalAxisSpecVec axes;
  MarkerSetHolder ballCageMarkers;
  Isometry3d trackerExtrinsic = Isometry3d::Identity();
  TrackerCameraVec cameras;

  /// Collision-model provenance. Geometry containers remain the source of
  /// truth; these flags make incomplete scene assembly explicit to reports.
  bool workpieceGeometryComplete = true;
  bool obstacleGeometryComplete = true;
  StringVec unmodeledCollisionEntities;

  /// Populated by FidelityProfile::ApplyTo; never mutates geometry.
  FidelityProfile activeFidelity;
  VisibilityQuality visibilityQuality;

  /// True when all structural invariants hold. Runtime "TODO_CONFIRM"
  /// calibration values are checked by ConfigLoader, not here.
  bool Validate() const noexcept {
    if (!robot.Validate()) return false;
    if (!workpiece.Validate()) return false;
    for (const Mesh& mesh : obstacles) {
      if (!mesh.Validate()) return false;
    }
    if (!ballCageMarkers.Validate()) return false;
    if (!trackerExtrinsic.matrix().allFinite()) return false;
    for (const TrackerCamera& camera : cameras) {
      if (!camera.Validate()) return false;
    }
    for (const ExternalAxisSpec& axis : axes) {
      if (!axis.Validate()) return false;
    }
    return true;
  }
};

}  // namespace inspect_studio

#endif  // INSPECT_SCENE_H_
