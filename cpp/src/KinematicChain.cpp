// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Eigen-only FK/IK for a 6-axis chain with pluggable external axes. URDF joint
// descriptions produced by T02's scene_builder are the preferred source; a
// standard-DH block from robot.json is the documented fallback. IK is a
// deterministic damped-least-squares solver seeded from the caller.

#include "inspect/KinematicChain.h"

#include "inspect/ConfigLoader.h"
#include "inspect/SensorModel.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace inspect_studio {
namespace {

constexpr double kPi = detail::kPi;

Quat ReadQuat(const nlohmann::json& node, const std::string& path) {
  const nlohmann::json* value = detail::FindJsonPath(node, path);
  if (value == nullptr || !value->is_object()) return Quat::Identity();
  const double qx = detail::NumberWithFallback(*value, nlohmann::json::object(),
                                               "qx", 0.0, nullptr, "kinematics");
  const double qy = detail::NumberWithFallback(*value, nlohmann::json::object(),
                                               "qy", 0.0, nullptr, "kinematics");
  const double qz = detail::NumberWithFallback(*value, nlohmann::json::object(),
                                               "qz", 0.0, nullptr, "kinematics");
  const double qw = detail::NumberWithFallback(*value, nlohmann::json::object(),
                                               "qw", 1.0, nullptr, "kinematics");
  Quat quaternion(qw, qx, qy, qz);
  if (!(quaternion.norm() > 0.0)) return Quat::Identity();
  quaternion.normalize();
  return quaternion;
}

Isometry3d ComposeUrdfOrigin(const Vec3& translation, const Vec3& rpy) {
  const Eigen::AngleAxisd roll(rpy.x(), Vec3::UnitX());
  const Eigen::AngleAxisd pitch(rpy.y(), Vec3::UnitY());
  const Eigen::AngleAxisd yaw(rpy.z(), Vec3::UnitZ());
  Isometry3d transform = Isometry3d::Identity();
  transform.linear() = (yaw.toRotationMatrix() * pitch.toRotationMatrix() *
                        roll.toRotationMatrix());
  transform.translation() = translation;
  return transform;
}

Vec3 OrientationError(const Isometry3d& target, const Isometry3d& current) {
  const Eigen::Matrix3d delta = target.linear() * current.linear().transpose();
  const Eigen::AngleAxisd angleAxis(delta);
  // `AngleAxisd::angle()` is already normalised to [0, pi] with the axis
  // hemisphere chosen for the shortest rotation, so the former
  // "if (angle > pi) { angle -= 2pi; axis = -axis; }" branch was unreachable
  // and only suggested a wrap-around that never happened.
  const Vec3& axis = angleAxis.axis();
  if (!axis.allFinite()) return Vec3::Zero();
  return axis * angleAxis.angle();
}

}  // namespace

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

KinematicChain::KinematicChain() = default;

void KinematicChain::setJoints(const std::vector<ChainJoint>& joints) {
  joints_ = joints;
}

void KinematicChain::setFromDH(const std::vector<DhParameters>& dh,
                               const std::vector<JointSpec>& specs) {
  INSPECT_CHECK(dh.size() == 6 && specs.size() == 6, ErrorCode::kConfigInvalid,
                "DH kinematics requires exactly 6 rows and 6 joint specs");
  std::vector<ChainJoint> joints;
  joints.reserve(6);
  for (std::size_t i = 0; i < 6; ++i) {
    ChainJoint joint;
    Isometry3d translateZ = Isometry3d::Identity();
    translateZ.translation() = Vec3(0.0, 0.0, dh[i].dMm);
    Isometry3d translateX = Isometry3d::Identity();
    translateX.translation() = Vec3(dh[i].aMm, 0.0, 0.0);
    Isometry3d rotateX = Isometry3d::Identity();
    rotateX.linear() = Eigen::AngleAxisd(dh[i].alphaRad, Vec3::UnitX())
                           .toRotationMatrix();
    joint.fixedAfter = translateZ * translateX * rotateX;
    joint.axis = Vec3::UnitZ();
    joint.offset = dh[i].thetaOffsetRad;
    joint.qMin = specs[i].qMinRad;
    joint.qMax = specs[i].qMaxRad;
    joint.revolute = true;
    INSPECT_CHECK(joint.qMin < joint.qMax, ErrorCode::kConfigInvalid,
                  "DH joint limits must satisfy qMin < qMax");
    joints.push_back(joint);
  }
  joints_ = joints;
}

void KinematicChain::setJointLimits(const DoubleVec& lower,
                                    const DoubleVec& upper) {
  INSPECT_CHECK(lower.size() == joints_.size() &&
                    upper.size() == joints_.size(),
                ErrorCode::kConfigInvalid,
                "joint limit array size must match the chain DOF");
  for (std::size_t i = 0; i < joints_.size(); ++i) {
    INSPECT_CHECK(lower[i] < upper[i], ErrorCode::kConfigInvalid,
                  "joint limit must satisfy lower < upper");
    joints_[i].qMin = lower[i];
    joints_[i].qMax = upper[i];
  }
}

KinematicChain KinematicChain::FromParsedUrdf(
    const nlohmann::json& parsedUrdf) {
  KinematicChain chain;
  const nlohmann::json* jointsNode = detail::FindJsonPath(parsedUrdf, "joints");
  INSPECT_CHECK(jointsNode != nullptr && jointsNode->is_array(),
                ErrorCode::kConfigInvalid,
                "parsed URDF has no joints array");
  std::vector<ChainJoint> joints;
  for (const nlohmann::json& item : *jointsNode) {
    const std::string type = item.value("type", std::string("revolute"));
    if (type == "fixed") continue;
    ChainJoint joint;
    joint.revolute = (type == "revolute" || type == "continuous");
    Vec3 position = Vec3::Zero();
    Vec3 rpy = Vec3::Zero();
    if (item.contains("origin_xyz_mm") && item["origin_xyz_mm"].is_array()) {
      for (int i = 0; i < 3 && i < static_cast<int>(item["origin_xyz_mm"].size());
           ++i) {
        position[i] = item["origin_xyz_mm"][i].get<double>();
      }
    }
    if (item.contains("origin_rpy_rad") && item["origin_rpy_rad"].is_array()) {
      for (int i = 0; i < 3 && i < static_cast<int>(item["origin_rpy_rad"].size());
           ++i) {
        rpy[i] = item["origin_rpy_rad"][i].get<double>();
      }
    }
    // Standard URDF: the joint origin is the pivot, so the static origin
    // transform is applied before the joint rotation, not after it.
    joint.fixedBefore = ComposeUrdfOrigin(position, rpy);
    joint.fixedAfter = Isometry3d::Identity();
    Vec3 axis = Vec3::UnitZ();
    if (item.contains("axis") && item["axis"].is_array()) {
      for (int i = 0; i < 3 && i < static_cast<int>(item["axis"].size()); ++i) {
        axis[i] = item["axis"][i].get<double>();
      }
    }
    if (!(axis.norm() > 0.0)) axis = Vec3::UnitZ();
    joint.axis = axis.normalized();
    const double fallbackLow = joint.revolute ? -kPi : -1000.0;
    const double fallbackHigh = joint.revolute ? kPi : 1000.0;
    const nlohmann::json* lower =
        detail::FindJsonPath(item, "limit_lower_rad");
    const nlohmann::json* upper =
        detail::FindJsonPath(item, "limit_upper_rad");
    joint.qMin = detail::IsFiniteNumber(lower) ? lower->get<double>()
                                               : fallbackLow;
    joint.qMax = detail::IsFiniteNumber(upper) ? upper->get<double>()
                                               : fallbackHigh;
    if (!(joint.qMin < joint.qMax)) {
      joint.qMin = fallbackLow;
      joint.qMax = fallbackHigh;
    }
    joints.push_back(joint);
  }
  INSPECT_CHECK(joints.size() == 6, ErrorCode::kConfigInvalid,
                "URDF FK currently requires exactly 6 moving joints (D1)");
  chain.setJoints(joints);
  return chain;
}

KinematicChain KinematicChain::FromSimulationConfig(
    const std::string& robotJsonText) {
  const nlohmann::json root =
      ConfigLoader::ParseJson(robotJsonText, "robot.json");
  const nlohmann::json* assumptions =
      detail::FindJsonPath(root, "simulation_assumptions");
  INSPECT_CHECK(assumptions != nullptr && assumptions->is_object(),
                ErrorCode::kConfigInvalid,
                "robot.json has no simulation_assumptions block");
  const nlohmann::json sim = *assumptions;

  std::vector<DhParameters> dh;
  const nlohmann::json* dhNode = detail::FindJsonPath(sim, "dh_parameters");
  INSPECT_CHECK(dhNode != nullptr && dhNode->is_array() && dhNode->size() == 6,
                ErrorCode::kConfigInvalid,
                "robot.json simulation_assumptions needs 6 DH rows");
  for (const nlohmann::json& item : *dhNode) {
    DhParameters row;
    row.aMm = detail::NumberWithFallback(item, nlohmann::json::object(),
                                         "a_mm", 0.0, nullptr, "kinematics");
    row.alphaRad = detail::NumberWithFallback(
        item, nlohmann::json::object(), "alpha_rad", 0.0, nullptr,
        "kinematics");
    row.dMm = detail::NumberWithFallback(item, nlohmann::json::object(),
                                         "d_mm", 0.0, nullptr, "kinematics");
    row.thetaOffsetRad = detail::NumberWithFallback(
        item, nlohmann::json::object(), "theta_offset_rad", 0.0, nullptr,
        "kinematics");
    dh.push_back(row);
  }

  const nlohmann::json* bounds =
      detail::FindJsonPath(sim, "joint_limits_rad");
  INSPECT_CHECK(bounds != nullptr && bounds->is_array() && bounds->size() == 6,
                ErrorCode::kConfigInvalid,
                "robot.json simulation_assumptions needs 6 joint limits");
  std::vector<JointSpec> specs;
  for (std::size_t i = 0; i < 6; ++i) {
    JointSpec spec;
    spec.dhOrUrdfRef = "dh";
    spec.qMinRad = (*bounds)[i].is_array() && (*bounds)[i].size() > 0
                       ? (*bounds)[i][0].get<double>()
                       : -kPi;
    spec.qMaxRad = (*bounds)[i].is_array() && (*bounds)[i].size() > 1
                       ? (*bounds)[i][1].get<double>()
                       : kPi;
    specs.push_back(spec);
  }

  KinematicChain chain;
  chain.setFromDH(dh, specs);
  Isometry3d flangeToSensor = Isometry3d::Identity();
  const nlohmann::json* flange =
      detail::FindJsonPath(sim, "flange_to_sensor.translation_mm");
  if (flange != nullptr && flange->is_object()) {
    flangeToSensor.translation().x() = detail::NumberWithFallback(
        *flange, nlohmann::json::object(), "x", 0.0, nullptr, "kinematics");
    flangeToSensor.translation().y() = detail::NumberWithFallback(
        *flange, nlohmann::json::object(), "y", 0.0, nullptr, "kinematics");
    flangeToSensor.translation().z() = detail::NumberWithFallback(
        *flange, nlohmann::json::object(), "z", 0.0, nullptr, "kinematics");
  }
  flangeToSensor.linear() =
      ReadQuat(sim, "flange_to_sensor.rotation_quat").toRotationMatrix();
  chain.setToolTransform(flangeToSensor);

  IkSettings settings;
  settings.toleranceMm = detail::NumberWithFallback(
      sim, nlohmann::json::object(), "ik.tolerance_mm", settings.toleranceMm,
      nullptr, "kinematics");
  settings.maxIterations = detail::IntWithFallback(
      sim, nlohmann::json::object(), "ik.max_iterations", settings.maxIterations,
      nullptr, "kinematics");
  settings.damping = detail::NumberWithFallback(
      sim, nlohmann::json::object(), "ik.damping", settings.damping, nullptr,
      "kinematics");
  settings.maxStepRad = detail::NumberWithFallback(
      sim, nlohmann::json::object(), "ik.max_step_rad", settings.maxStepRad,
      nullptr, "kinematics");
  chain.setIkSettings(settings);
  return chain;
}

// ---------------------------------------------------------------------------
// Forward / inverse kinematics
// ---------------------------------------------------------------------------

Isometry3d KinematicChain::AccumulateFrames(
    const VecXd& q, std::vector<Isometry3d>* frames) const {
  INSPECT_CHECK(static_cast<std::size_t>(q.size()) == joints_.size(),
                ErrorCode::kConfigInvalid,
                "joint vector size does not match the kinematic chain");
  Isometry3d transform = Isometry3d::Identity();
  if (frames != nullptr) {
    frames->clear();
    frames->reserve(joints_.size() + 1);
    frames->push_back(transform);  // linkFrames[0] == base frame
  }
  for (std::size_t i = 0; i < joints_.size(); ++i) {
    const ChainJoint& joint = joints_[i];
    const double value = q[static_cast<Eigen::Index>(i)] + joint.offset;
    Isometry3d motion = Isometry3d::Identity();
    if (joint.revolute) {
      motion.linear() =
          Eigen::AngleAxisd(value, joint.axis).toRotationMatrix();
    } else {
      motion.translation() = joint.axis * value;
    }
    transform = transform * joint.fixedBefore * motion * joint.fixedAfter;
    if (frames != nullptr) frames->push_back(transform);
  }
  transform = transform * toolTransform_;
  if (frames != nullptr && !frames->empty()) {
    // The last entry is the tool frame, i.e. exactly ChainTransform(q).
    frames->back() = transform;
  }
  return transform;
}

Isometry3d KinematicChain::ChainTransform(const VecXd& q) const {
  return AccumulateFrames(q, nullptr);
}

std::vector<Isometry3d> KinematicChain::linkFrames(const VecXd& q) const {
  std::vector<Isometry3d> frames;
  frames.reserve(joints_.size() + 1);
  AccumulateFrames(q, &frames);
  return frames;
}

Pose KinematicChain::forwardKinematics(const VecXd& q) const {
  return Pose::FromIsometry(ChainTransform(q));
}

VecXd KinematicChain::ClampToLimits(const VecXd& q) const {
  VecXd clamped = q;
  for (std::size_t i = 0; i < joints_.size(); ++i) {
    const Eigen::Index index = static_cast<Eigen::Index>(i);
    clamped[index] = detail::Clamp(clamped[index], joints_[i].qMin,
                                   joints_[i].qMax);
  }
  return clamped;
}

bool KinematicChain::withinLimits(const VecXd& q) const {
  if (static_cast<std::size_t>(q.size()) != joints_.size()) return false;
  for (std::size_t i = 0; i < joints_.size(); ++i) {
    const double value = q[static_cast<Eigen::Index>(i)];
    if (!std::isfinite(value)) return false;
    if (value < joints_[i].qMin || value > joints_[i].qMax) return false;
  }
  return true;
}

std::optional<VecXd> KinematicChain::inverseKinematics(
    const Pose& target, const VecXd& seed) const {
  if (joints_.empty()) return std::nullopt;
  const Isometry3d targetTransform = target.ToIsometry();
  const Eigen::Index n = static_cast<Eigen::Index>(joints_.size());
  VecXd q(n);
  if (seed.size() == n) {
    q = ClampToLimits(seed);
  } else {
    for (Eigen::Index i = 0; i < n; ++i) {
      q[i] = 0.5 * (joints_[static_cast<std::size_t>(i)].qMin +
                    joints_[static_cast<std::size_t>(i)].qMax);
    }
  }

  const auto errorOf = [&](const VecXd& candidate) {
    const Isometry3d current = ChainTransform(candidate);
    VecXd error(6);
    error.head<3>() = targetTransform.translation() - current.translation();
    error.tail<3>() = OrientationError(targetTransform, current);
    return error;
  };

  VecXd error = errorOf(q);
  const double convergence =
      std::min(ik_.toleranceMm, 1e-5);
  for (int iteration = 0; iteration < ik_.maxIterations; ++iteration) {
    if (error.head<3>().norm() <= convergence &&
        error.tail<3>().norm() <= 1e-6) {
      break;
    }
    Eigen::MatrixXd jacobian(6, n);
    const double h = ik_.finiteDifferenceStep;
    for (Eigen::Index column = 0; column < n; ++column) {
      VecXd perturbed = q;
      perturbed[column] = detail::Clamp(
          perturbed[column] + h, joints_[static_cast<std::size_t>(column)].qMin,
          joints_[static_cast<std::size_t>(column)].qMax);
      const double actualStep =
          perturbed[column] - q[static_cast<Eigen::Index>(column)];
      if (std::abs(actualStep) < 1e-14) {
        jacobian.col(column).setZero();
        continue;
      }
      const VecXd perturbedError = errorOf(perturbed);
      jacobian.col(column) = (perturbedError - error) / actualStep;
    }

    // Damped least squares in task space (6x6) is better conditioned than the
    // 6x6 normal equation for wrist singularities.
    Eigen::MatrixXd damped = jacobian * jacobian.transpose();
    damped.diagonal().array() += ik_.damping * ik_.damping;
    // error = target - current, so the Newton step is -(J^T JJ^T)^-1 ... with
    // J = d(error)/dq; the leading minus drives the residual to zero.
    VecXd delta = -jacobian.transpose() * damped.ldlt().solve(error);
    const double stepNorm = delta.norm();
    if (stepNorm > ik_.maxStepRad) delta *= ik_.maxStepRad / stepNorm;

    // Backtracking line search: never accept a step that increases the error.
    const double currentError = error.norm();
    double scale = 1.0;
    VecXd candidate = ClampToLimits(q + delta);
    VecXd candidateError = errorOf(candidate);
    for (int trial = 0; trial < 12 && candidateError.norm() > currentError;
         ++trial) {
      scale *= 0.5;
      candidate = ClampToLimits(q + scale * delta);
      candidateError = errorOf(candidate);
    }
    q = candidate;
    error = candidateError;
  }

  // Explicit FK->IK->FK acceptance check: 1e-3 mm is the architecture T03
  // round-trip tolerance; the solver itself targets a tighter residual.
  const Isometry3d achieved = ChainTransform(q);
  if ((achieved.translation() - targetTransform.translation()).norm() > 1e-3 ||
      OrientationError(targetTransform, achieved).norm() > 1e-3) {
    return std::nullopt;
  }
  return q;
}

Pose KinematicChain::applyExternalAxes(const Pose& pose,
                                       const DoubleVec& values) const {
  Pose result = pose;
  Isometry3d transform = result.ToIsometry();
  std::size_t valueIndex = 0;
  for (const ExternalAxisSpec& axis : externalAxes_) {
    if (!axis.enabled) continue;
    INSPECT_CHECK(valueIndex < values.size(), ErrorCode::kConfigInvalid,
                  "not enough values for the enabled external axes");
    const double value = detail::Clamp(values[valueIndex], axis.limitMin,
                                       axis.limitMax);
    ++valueIndex;
    Isometry3d motion = Isometry3d::Identity();
    if (axis.kind == AxisKind::kRotational) {
      motion.linear() = Eigen::AngleAxisd(value, Vec3::UnitZ()).toRotationMatrix();
    } else {
      motion.translation() = Vec3(value, 0.0, 0.0);
    }
    transform = transform * motion;
  }
  result = Pose::FromIsometry(transform);
  return result;
}

nlohmann::json KinematicChain::ToJson() const {
  nlohmann::json joints = nlohmann::json::array();
  for (const ChainJoint& joint : joints_) {
    joints.push_back({{"axis", {joint.axis.x(), joint.axis.y(), joint.axis.z()}},
                      {"q_min", joint.qMin},
                      {"q_max", joint.qMax},
                      {"offset", joint.offset},
                      {"revolute", joint.revolute}});
  }
  nlohmann::json axes = nlohmann::json::array();
  for (const ExternalAxisSpec& axis : externalAxes_) {
    axes.push_back({{"id", axis.id},
                    {"kind", std::string(AxisKindToString(axis.kind))},
                    {"enabled", axis.enabled},
                    {"limit_min", axis.limitMin},
                    {"limit_max", axis.limitMax}});
  }
  return {{"dof", joints_.size()},
          {"joints", joints},
          {"external_axes", axes}};
}

}  // namespace inspect_studio
