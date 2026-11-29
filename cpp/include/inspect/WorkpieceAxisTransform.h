// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Rigid transformation of workpiece-side geometry. The arm kinematics keep
// their frozen convention (R(q) @ T_origin); an object-carrying axis instead
// moves the detection targets and the workpiece occlusion mesh, never the
// sensor pose. These are free functions so no frozen class signature changes.

#ifndef INSPECT_WORKPIECE_AXIS_TRANSFORM_H_
#define INSPECT_WORKPIECE_AXIS_TRANSFORM_H_

#include "inspect/DetectionTarget.h"
#include "inspect/Scene.h"
#include "inspect/Types.h"

#include <vector>

namespace inspect_studio {

/// True only for an enabled axis that explicitly opted in with a mount pose.
bool CarriesWorkpiece(const ExternalAxisSpec& axis) noexcept;

/// T_world_obj(v) = Π_i [T_WP_i · M_i(v_i) · T_WP_i^-1] · T_obj_mount.
/// Values follow declaration order; motion is Rz(v) for rotational axes and
/// Tx(v) for linear axes. Length mismatch or a workpiece axis without a mount
/// is a CONFIG_INVALID error, never a silent identity transform.
Isometry3d WorkpieceObjectTransform(const ExternalAxisSpecVec& axes,
                                    const DoubleVec& values);

/// Rigidly moves vertices and normals; ids, weights and triangle topology are
/// untouched. Normals are renormalised after the linear part.
Mesh TransformMesh(const Mesh& mesh, const Isometry3d& transform);

/// Copies every Scene field explicitly, then transforms ONLY the workpiece.
/// Obstacles belong to the fixed workcell and must survive byte-for-byte.
Scene TransformSceneWorkpiece(const Scene& scene, const Isometry3d& transform);

/// Transforms sample positions/normals and preserves every other target field.
std::vector<DetectionTarget> TransformDetectionTargets(
    const std::vector<DetectionTarget>& targets, const Isometry3d& transform);

}  // namespace inspect_studio

#endif  // INSPECT_WORKPIECE_AXIS_TRANSFORM_H_
