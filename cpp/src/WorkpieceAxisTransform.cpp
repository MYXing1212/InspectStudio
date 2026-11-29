// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inspect/WorkpieceAxisTransform.h"

#include "inspect/SensorModel.h"  // detail::Clamp, shared with applyExternalAxes

#include <algorithm>
#include <cmath>

namespace inspect_studio {

bool CarriesWorkpiece(const ExternalAxisSpec& axis) noexcept {
  return axis.carriedObject && axis.enabled && axis.hasMountPose;
}

Isometry3d WorkpieceObjectTransform(const ExternalAxisSpecVec& axes,
                                    const DoubleVec& values) {
  if (axes.size() != values.size()) {
    throw InspectError(
        ErrorCode::kConfigInvalid,
        "workpiece axis values have a different length than the axis list",
        nlohmann::json{{"field", "robot.external_axes"},
                       {"axes", axes.size()},
                       {"values", values.size()}});
  }
  Isometry3d objectMount = Isometry3d::Identity();
  bool haveObjectMount = false;
  Isometry3d result = Isometry3d::Identity();
  for (std::size_t index = 0; index < axes.size(); ++index) {
    const ExternalAxisSpec& axis = axes[index];
    if (!axis.enabled) continue;
    if (axis.carriedObject && !axis.hasMountPose) {
      throw InspectError(
          ErrorCode::kConfigInvalid,
          "workpiece axis is enabled but has no mount pose",
          nlohmann::json{{"field", "robot.external_axes.mount_pose"},
                         {"axis_id", axis.id}});
    }
    if (!haveObjectMount && CarriesWorkpiece(axis)) {
      objectMount = axis.objectMount;
      haveObjectMount = true;
    }
    const double value =
        detail::Clamp(values[index], axis.limitMin, axis.limitMax);
    const Isometry3d pivot = axis.hasMountPose ? axis.mountPose
                                               : Isometry3d::Identity();
    Isometry3d motion = Isometry3d::Identity();
    if (axis.kind == AxisKind::kRotational) {
      motion.linear() =
          Eigen::AngleAxisd(value, Vec3::UnitZ()).toRotationMatrix();
    } else {
      motion.translation() = Vec3(value, 0.0, 0.0);
    }
    result = result * pivot * motion * pivot.inverse();
  }
  return result * objectMount;
}

Mesh TransformMesh(const Mesh& mesh, const Isometry3d& transform) {
  Mesh result;
  result.id = mesh.id;
  result.triangles = mesh.triangles;
  result.vertices.reserve(mesh.vertices.size());
  for (const Vec3& vertex : mesh.vertices) {
    result.vertices.push_back(transform * vertex);
  }
  result.normals.reserve(mesh.normals.size());
  for (const Vec3& normal : mesh.normals) {
    Vec3 rotated = transform.linear() * normal;
    result.normals.push_back(rotated.squaredNorm() > 0.0
                                 ? rotated.normalized()
                                 : Vec3::Zero());
  }
  return result;
}

Scene TransformSceneWorkpiece(const Scene& scene, const Isometry3d& transform) {
  Scene result;
  // Explicit field-by-field copy: adding a field to Scene must be a conscious
  // decision here, not a silent default that drops fidelity or provenance.
  result.robot = scene.robot;
  result.obstacles = scene.obstacles;
  result.workpiece = TransformMesh(scene.workpiece, transform);
  result.axes = scene.axes;
  result.ballCageMarkers = scene.ballCageMarkers;
  result.trackerExtrinsic = scene.trackerExtrinsic;
  result.cameras = scene.cameras;
  result.activeFidelity = scene.activeFidelity;
  result.visibilityQuality = scene.visibilityQuality;
  return result;
}

std::vector<DetectionTarget> TransformDetectionTargets(
    const std::vector<DetectionTarget>& targets, const Isometry3d& transform) {
  std::vector<DetectionTarget> result;
  result.reserve(targets.size());
  for (const DetectionTarget& target : targets) {
    DetectionTarget copy = target;
    SamplePointSet& samples = copy.samples;
    for (std::size_t index = 0; index < samples.positions.size(); ++index) {
      samples.positions[index] = transform * samples.positions[index];
    }
    for (std::size_t index = 0; index < samples.normals.size(); ++index) {
      Vec3 rotated = transform.linear() * samples.normals[index];
      samples.normals[index] =
          rotated.squaredNorm() > 0.0 ? rotated.normalized() : Vec3::Zero();
    }
    result.push_back(copy);
  }
  return result;
}

}  // namespace inspect_studio
