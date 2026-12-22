// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// 6-axis robot kinematics with pluggable external axes (architecture §3.1,
// §9.1; development rule 3: URDF is the preferred robot input). URDF joint
// data parsed by T02's scene_builder.load_urdf() is consumed directly; a
// standard-DH parameter block from robot.json remains the documented fallback.
// FK/IK are implemented with Eigen only -- no new third-party dependency.

#ifndef INSPECT_KINEMATIC_CHAIN_H_
#define INSPECT_KINEMATIC_CHAIN_H_

#include "inspect/Scene.h"
#include "inspect/Types.h"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace inspect_studio {

/// Class-diagram joint limit descriptor. `dhOrUrdfRef` records provenance.
struct JointSpec {
  double qMinRad = -3.14159265358979323846;
  double qMaxRad = 3.14159265358979323846;
  std::string dhOrUrdfRef = kTodoConfirm;
};

/// One standard DH row (all lengths mm, all angles rad).
struct DhParameters {
  double aMm = 0.0;
  double alphaRad = 0.0;
  double dMm = 0.0;
  double thetaOffsetRad = 0.0;
};

/// Internal, backend-neutral joint representation.
/// For DH (rotation about the parent origin, then the link offset):
///   T_link = Rot(axis, q + offset) * fixedAfter
/// with axis = +Z and fixedAfter = Tz(d)*Tx(a)*Rx(alpha).
/// For URDF (standard convention, rotation about the joint origin's own axis):
///   T_link = fixedBefore * Rot(axis, q) * fixedAfter
/// with fixedBefore = the parsed <origin xyz rpy> transform and fixedAfter =
/// identity.  Keeping the two forms explicit prevents a URDF chain from being
/// evaluated with the DH pivot convention, which puts every joint pivot one
/// previous link length away from where the displayed robot actually rotates.
struct ChainJoint {
  Isometry3d fixedBefore = Isometry3d::Identity();
  Isometry3d fixedAfter = Isometry3d::Identity();
  Vec3 axis = Vec3::UnitZ();
  double offset = 0.0;
  double qMin = -3.14159265358979323846;
  double qMax = 3.14159265358979323846;
  bool revolute = true;
};

/// Solver convergence settings; defaults are documented simulation values and
/// can be overridden from robot.json simulation_assumptions.
struct IkSettings {
  double toleranceMm = 1e-7;
  int maxIterations = 200;
  double damping = 1e-3;
  double maxStepRad = 0.35;
  double finiteDifferenceStep = 1e-5;
};

class KinematicChain {
 public:
  KinematicChain();

  // --- Construction -------------------------------------------------------
  void setJoints(const std::vector<ChainJoint>& joints);
  void setFromDH(const std::vector<DhParameters>& dh,
                 const std::vector<JointSpec>& specs);
  void setJointLimits(const DoubleVec& lower, const DoubleVec& upper);
  void setToolTransform(const Isometry3d& flangeToSensor) {
    toolTransform_ = flangeToSensor;
  }
  void setIkSettings(const IkSettings& settings) { ik_ = settings; }

  /// Builds a chain from the dict returned by sim/scene_builder.py's
  /// load_urdf(): keys name/type/axis/origin_xyz_mm/origin_rpy_rad/
  /// limit_lower_rad/limit_upper_rad.
  static KinematicChain FromParsedUrdf(const nlohmann::json& parsedUrdf);

  /// Reads simulation_assumptions from robot.json (DH rows, joint limits,
  /// flange->sensor transform). Nothing is hard-coded to a robot model.
  static KinematicChain FromSimulationConfig(const std::string& robotJsonText);

  // --- Contract operations ------------------------------------------------
  Pose forwardKinematics(const VecXd& q) const;
  std::optional<VecXd> inverseKinematics(const Pose& target,
                                         const VecXd& seed) const;
  bool withinLimits(const VecXd& q) const;

  /// Complete link-frame sequence for one joint configuration:
  ///   linkFrames[0]  = base frame (identity),
  ///   linkFrames[i]  = frame after joint i-1 (i = 1 .. dof),
  ///   linkFrames.back() = tool frame == forwardKinematics(q).
  /// Length is always `joints().size() + 1`; T04 builds the collision capsule
  /// chain from consecutive frames. Introduced in T04 without touching any
  /// existing signature (append-only extension of the public API).
  std::vector<Isometry3d> linkFrames(const VecXd& q) const;

  /// Pluggable external axis (rotary table / linear rail). The container is
  /// empty by default (decision D1); adding one never changes the 6-DoF FK/IK
  /// contract of the manipulator itself.
  void addExternalAxis(const ExternalAxisSpec& spec) { externalAxes_.push_back(spec); }
  std::size_t externalAxisCount() const noexcept { return externalAxes_.size(); }
  const std::vector<ExternalAxisSpec>& externalAxes() const noexcept {
    return externalAxes_;
  }
  Pose applyExternalAxes(const Pose& pose, const DoubleVec& values) const;

  std::size_t dof() const noexcept { return joints_.size(); }
  const std::vector<ChainJoint>& joints() const noexcept { return joints_; }
  nlohmann::json ToJson() const;

 private:
  /// Shared forward-accumulation core used by ChainTransform() and
  /// linkFrames(); `frames` is optional so the FK/IK inner loop allocates
  /// nothing. Returns the tool transform.
  Isometry3d AccumulateFrames(const VecXd& q,
                              std::vector<Isometry3d>* frames) const;
  Isometry3d ChainTransform(const VecXd& q) const;
  VecXd ClampToLimits(const VecXd& q) const;

  std::vector<ChainJoint> joints_;
  std::vector<ExternalAxisSpec> externalAxes_;
  Isometry3d toolTransform_ = Isometry3d::Identity();
  IkSettings ik_;
};

}  // namespace inspect_studio

#endif  // INSPECT_KINEMATIC_CHAIN_H_
