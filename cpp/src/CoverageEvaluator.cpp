// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Coverage evaluation: visibility matrix (pose x sample), occlusion-aware
// greedy set cover "new coverage per unit travel cost", and both aggregation
// models (area frame union / multi-line sweep union). Every per-point decision
// is dispatched through ComputeBackend::run; no sensor-specific geometry is
// read by the aggregate layer.

#include "inspect/CoverageEvaluator.h"

#include "inspect/Scene.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace inspect_studio {
namespace {

struct FlatSample {
  std::size_t targetIndex = 0;
  std::size_t pointIndex = 0;
  Vec3 position = Vec3::Zero();
  Vec3 normal = Vec3::UnitZ();
  double weight = 1.0;
  std::string id;
};

std::vector<FlatSample> FlattenTargets(
    const std::vector<DetectionTarget>& targets) {
  std::vector<FlatSample> samples;
  for (std::size_t t = 0; t < targets.size(); ++t) {
    const DetectionTarget& target = targets[t];
    // The four sample arrays are documented to be parallel. A Python caller can
    // set them independently through the bindings, so a short `normals` used to
    // be read out of bounds here while the planner (which only reads `weights`)
    // stayed fine. Check the lengths only: zero weights are legal and are
    // handled downstream, so full `ValidateError()` would be too strict.
    const std::size_t sampleCount = target.samples.size();
    if (target.samples.normals.size() != sampleCount ||
        target.samples.weights.size() != sampleCount ||
        target.samples.ids.size() != sampleCount) {
      throw InspectError(
          ErrorCode::kConfigInvalid,
          "detection target sample arrays must have identical lengths",
          nlohmann::json{{"target_index", t},
                         {"target_id", target.id},
                         {"positions", sampleCount},
                         {"normals", target.samples.normals.size()},
                         {"weights", target.samples.weights.size()},
                         {"ids", target.samples.ids.size()}});
    }
    for (std::size_t p = 0; p < target.samples.size(); ++p) {
      FlatSample sample;
      sample.targetIndex = t;
      sample.pointIndex = p;
      sample.position = target.samples.positions[p];
      sample.normal = target.samples.normals[p];
      sample.weight = target.samples.weights[p];
      sample.id = target.samples.ids[p];
      samples.push_back(sample);
    }
  }
  return samples;
}

using Dispatcher = std::function<Result(ComputeKernel, const KernelParams&)>;

CoverageReport EvaluateImpl(const std::vector<DetectionTarget>& targets,
                            const PoseVec& poses, const SensorModel& sensor,
                            const Scene& scene, const FidelityProfile& fp,
                            const Dispatcher& dispatch, double lambda,
                            bool multiLine, std::string& diagnostic) {
  CoverageReport report;
  report.perTargetCoverage.assign(targets.size(), 0.0);
  const std::vector<FlatSample> samples = FlattenTargets(targets);
  const std::size_t sampleCount = samples.size();
  report.perPointBestQuality.assign(sampleCount, 0.0);
  report.perPointBestSigmaMm.assign(sampleCount, 0.0);
  DoubleVec observedQuality(sampleCount, 0.0);
  report.perPointWorstFailure.assign(sampleCount,
                                     static_cast<int>(MeasurementFailure::kNone));
  report.imagingDiagnostic =
      sensor.imaging().mode == ImagingParams::Mode::kRadiometric
          ? "radiometric"
          : "geometric_proxy";
  // P2: with real workpiece triangles, rays must be evaluated where they
  // actually land. Without geometry the only honest basis is the nominal
  // plane; do not claim kSceneSurface for an empty scene.
  const bool useSceneSurface =
      !scene.workpiece.IsEmpty() && !scene.workpiece.triangles.empty();
  report.footprintBasis = useSceneSurface ? FootprintBasis::kSceneSurface
                                          : FootprintBasis::kNominalPlane;
  report.standoffDeviationMm = 0.0;
  report.perPointCovered.assign(sampleCount, 0U);

  double totalWeight = 0.0;
  std::vector<double> targetWeight(targets.size(), 0.0);
  for (const FlatSample& sample : samples) {
    totalWeight += sample.weight;
    targetWeight[sample.targetIndex] += sample.weight;
  }
  if (sampleCount == 0 || totalWeight <= 0.0) {
    diagnostic = "empty_targets";
    return report;
  }
  if (poses.empty()) {
    diagnostic = "no_candidate_poses";
    for (const FlatSample& sample : samples) report.uncoveredPointIds.push_back(sample.id);
    return report;
  }

  Vec3Vec positions;
  positions.reserve(sampleCount);
  for (const FlatSample& sample : samples) positions.push_back(sample.position);

  // --- Visibility matrix: one row per (already visibility-filtered) pose ---
  // M[i][j] > 0 means sample j is acquired by pose i. Occlusion is evaluated
  // via kVisibilityRaycast; the sensor predicate threshold via kCoverageSample.
  std::vector<DoubleVec> matrix;
  matrix.reserve(poses.size());
  std::vector<double> standoffDeviations;
  const double margin = fp.occlusionEnabled ? fp.occlusionMarginMm : 0.0;

  auto* lineSensor = multiLine
                         ? const_cast<MultiLineStructuredLightSensor*>(
                               dynamic_cast<const MultiLineStructuredLightSensor*>(&sensor))
                         : nullptr;
  const auto* areaSensor = dynamic_cast<const AreaStructuredLightSensor*>(&sensor);
  const double workingDistanceMm =
      multiLine && lineSensor != nullptr
          ? lineSensor->params().workingDistanceMm
          : areaSensor != nullptr ? areaSensor->params().workingDistanceMm
                                  : 0.0;
  const int savedPhase = lineSensor != nullptr ? lineSensor->phase() : 0;
  const int phaseCount = multiLine
                             ? std::max(1, lineSensor != nullptr
                                               ? lineSensor->params().sweepSteps
                                               : 1)
                             : 1;
  report.sweepPhasesUsed.push_back(phaseCount);

  for (std::size_t poseIndex = 0; poseIndex < poses.size(); ++poseIndex) {
    const Pose& pose = poses[poseIndex];
    const Footprint footprint = sensor.sampleFootprint(pose, fp);
    INSPECT_UNUSED(footprint);  // contract: aggregate layer calls the footprint

    Vec3Vec evalPositions = positions;
    Vec3Vec evalNormals(sampleCount);
    std::vector<char> surfaceHit(sampleCount, 1U);
    // A camera ray that lands on a different surface (e.g. the top face when
    // the target sample sits on the underside) still measures that first-hit
    // surface (kept for standoff deviation), but it did not acquire the
    // requested sample. Gate coverage on the hit matching the nominal sample
    // within the target's position tolerance.
    std::vector<char> surfaceMatched(sampleCount, 1U);
    for (std::size_t j = 0; j < sampleCount; ++j) {
      evalNormals[j] = samples[j].normal;
    }
    if (useSceneSurface) {
      for (std::size_t j = 0; j < sampleCount; ++j) {
        const Vec3 delta = samples[j].position - pose.position;
        const double nominalRange = delta.norm();
        if (!(nominalRange > 1e-9)) {
          surfaceHit[j] = 0U;
          report.perPointWorstFailure[j] = std::max(
              report.perPointWorstFailure[j],
              static_cast<int>(MeasurementFailure::kNoSurfaceHit));
          continue;
        }
        Vec3 hitPoint = Vec3::Zero();
        Vec3 hitNormal = Vec3::Zero();
        const bool hit = detail::RayHitSurface(
            pose.position, delta / nominalRange,
            2.0 * nominalRange + 1.0, scene.workpiece, &hitPoint, &hitNormal);
        if (!hit) {
          surfaceHit[j] = 0U;
          report.perPointWorstFailure[j] = std::max(
              report.perPointWorstFailure[j],
              static_cast<int>(MeasurementFailure::kNoSurfaceHit));
          continue;
        }
        evalPositions[j] = hitPoint;
        evalNormals[j] = hitNormal;
        const double positionTolerance =
            targets[samples[j].targetIndex].tolerance.positionTolMm;
        if ((hitPoint - samples[j].position).norm() > positionTolerance + 1e-9) {
          surfaceMatched[j] = 0U;
          report.perPointWorstFailure[j] = std::max(
              report.perPointWorstFailure[j],
              static_cast<int>(MeasurementFailure::kSurfaceMismatch));
        }
        // Contract (CoverageEvaluator.h): signed median of actual standoff
        // minus the sensor's nominal working distance, not the distance to
        // the nominal sample plane. Keep every hit so the median follows the
        // declared field semantics even for partially occluded scenes.
        standoffDeviations.push_back((hitPoint - pose.position).norm() -
                                     workingDistanceMm);
      }
    }

    // Back-face gate on the TARGET's normal. The sensor predicates use
    // |cos(incidence)| (a hit normal from CAD may point either way), so on
    // its own the planner accepted a sample viewed from behind: on an open
    // sheet the camera ray lands on the sample itself (surfaceMatched passes)
    // and the |cos| gate is symmetric. The target normal is authoritative
    // (DetectionTarget keeps caller-supplied normals and orients PCA normals
    // toward the sensor hint), and both the Studio overlay and the native
    // measurability chain already reject n.(sensor - p) <= 0. A zero normal
    // carries no side information and is not gated.
    std::vector<char> frontFacing(sampleCount, 1U);
    for (std::size_t j = 0; j < sampleCount; ++j) {
      const Vec3& normal = samples[j].normal;
      if (!(normal.squaredNorm() > 1e-24)) continue;
      if (!(normal.dot(pose.position - samples[j].position) > 0.0)) {
        frontFacing[j] = 0U;
      }
    }

    KernelParams rayParams;
    rayParams.points = evalPositions;
    rayParams.primary.reserve(sampleCount);
    for (std::size_t j = 0; j < sampleCount; ++j) {
      if (!fp.occlusionEnabled || !fp.occlusionRayCast) {
        rayParams.primary.push_back(1.0);
      } else {
        const bool blocked = SegmentBlocked(pose.position, evalPositions[j],
                                            scene, margin);
        // Positive clearance == ray reached the sample; negative == occluded.
        rayParams.primary.push_back(blocked ? -1.0 : 1.0);
      }
    }
    rayParams.seed = kDefaultSeed;
    const Result rayResult = dispatch(ComputeKernel::kVisibilityRaycast, rayParams);
    INSPECT_CHECK(rayResult.ok && rayResult.flags.size() == sampleCount,
                  ErrorCode::kInternal,
                  "visibility raycast backend returned an inconsistent result");

    DoubleVec row(sampleCount, 0.0);
    for (int phase = 0; phase < phaseCount; ++phase) {
      if (lineSensor != nullptr) lineSensor->setPhase(phase);
      KernelParams covParams;
      covParams.points = evalPositions;
      covParams.normals.reserve(sampleCount);
      covParams.primary.reserve(sampleCount);
      covParams.thresholds.push_back(0.0);
      DoubleVec qualities(sampleCount, 0.0);
      DoubleVec sigmaCandidate(sampleCount, 0.0);
      for (std::size_t j = 0; j < sampleCount; ++j) {
        const FlatSample& sample = samples[j];
        covParams.normals.push_back(evalNormals[j]);
        // P0-b: the unified measurement entry point replaces the raw
        // predicate. In kGeometricProxy it is bit-for-bit equivalent to
        // isMeasurable(), so this switch alone does not move a report byte.
        const MeasurementPrediction prediction = sensor.predictMeasurement(
            evalPositions[j], evalNormals[j], pose, fp);
        // P0-a2 (rejection source A): the camera-side ray is cast above via
        // the backend; the projector-side SHADOW needs the Scene and is cast
        // here. The out-of-FOV half of the same source lives in the sensor.
        // Both halves are disabled at low fidelity (design §7.1).
        const bool shadowed =
            sensor.projectorShadowed(evalPositions[j], pose, scene, fp);
        const bool backFacing = frontFacing[j] == 0U;
        const bool measurable = prediction.measurable && !shadowed && !backFacing;
        if (!measurable) {
          // Viewed from behind is an incidence beyond 90 deg: reported as
          // kIncidence so the failure enum (and its ordinals) stays unchanged.
          const int failure = static_cast<int>(
              backFacing ? MeasurementFailure::kIncidence
              : shadowed ? MeasurementFailure::kProjectorShadow
                         : MeasurementFailureFromReason(prediction.reason));
          // Unknown reasons map to kConfigIncomplete, which is deliberately
          // the largest enum value: a new cause can never look harmless.
          report.perPointWorstFailure[j] =
              std::max(report.perPointWorstFailure[j], failure);
        }
        if (measurable) sigmaCandidate[j] = prediction.sigmaNormalMm;
        qualities[j] = measurable ? prediction.quality : 0.0;
        // kCoverageSample passes when primary <= threshold; encode every
        // predicate violation as a positive penalty, zero when measurable.
        covParams.primary.push_back(measurable
                                        ? 0.0
                                        : 1.0 + std::max(0.0, -prediction.quality));
      }
      covParams.seed = kDefaultSeed;
      const Result covResult = dispatch(ComputeKernel::kCoverageSample, covParams);
      INSPECT_CHECK(covResult.ok && covResult.flags.size() == sampleCount,
                    ErrorCode::kInternal,
                    "coverage sampling backend returned an inconsistent result");
      for (std::size_t j = 0; j < sampleCount; ++j) {
        if (surfaceHit[j] == 0U || surfaceMatched[j] == 0U ||
            covResult.flags[j] == 0U || rayResult.flags[j] == 0U) continue;
        row[j] = std::max(row[j], qualities[j]);
        if (qualities[j] > observedQuality[j]) {
          observedQuality[j] = qualities[j];
          report.perPointBestSigmaMm[j] = sigmaCandidate[j];
        }
      }
    }
    matrix.push_back(row);
  }
  if (lineSensor != nullptr) lineSensor->setPhase(savedPhase);

  if (!standoffDeviations.empty()) {
    std::sort(standoffDeviations.begin(), standoffDeviations.end());
    const std::size_t count = standoffDeviations.size();
    report.standoffDeviationMm =
        count % 2 == 1
            ? standoffDeviations[count / 2]
            : 0.5 * (standoffDeviations[count / 2 - 1] +
                     standoffDeviations[count / 2]);
  }

  // --- Greedy set cover with occlusion-aware information gain ---------------
  // U(v) = IG_occ(v) - lambda * travel_cost(v); implemented as the ratio
  // "newly covered weighted samples / (1 + lambda * travel distance)" so the
  // criterion is scale-stable and deterministic (ties -> smaller pose index).
  std::vector<char> covered(sampleCount, 0U);
  std::vector<double> coveredByTarget(targets.size(), 0.0);
  double coveredWeight = 0.0;
  Vec3 previous = Vec3::Zero();
  bool havePrevious = false;

  for (std::size_t iteration = 0; iteration < poses.size(); ++iteration) {
    double bestScore = -std::numeric_limits<double>::infinity();
    int bestPose = -1;
    double bestGain = 0.0;
    for (std::size_t i = 0; i < poses.size(); ++i) {
      bool alreadySelected = false;
      for (int selected : report.selectedPoseIndices) {
        if (selected == static_cast<int>(i)) {
          alreadySelected = true;
          break;
        }
      }
      if (alreadySelected) continue;

      double gain = 0.0;
      for (std::size_t j = 0; j < sampleCount; ++j) {
        if (covered[j] != 0U || matrix[i][j] <= 0.0) continue;
        gain += samples[j].weight * matrix[i][j];
      }
      if (!(gain > 0.0)) continue;
      const double travel = havePrevious
                                ? (poses[i].position - previous).norm()
                                : poses[i].position.norm();
      const double score = gain / (1.0 + std::max(0.0, lambda) * travel);
      if (score > bestScore + fp.coverageTolerance) {
        bestScore = score;
        bestPose = static_cast<int>(i);
        bestGain = gain;
      }
    }
    if (bestPose < 0) break;

    const DoubleVec& row = matrix[static_cast<std::size_t>(bestPose)];
    for (std::size_t j = 0; j < sampleCount; ++j) {
      if (covered[j] != 0U || row[j] <= 0.0) continue;
      covered[j] = 1U;
      coveredWeight += samples[j].weight;
      coveredByTarget[samples[j].targetIndex] += samples[j].weight;
      report.perPointCovered[j] = 1U;
      report.perPointBestQuality[j] =
          std::max(report.perPointBestQuality[j], row[j]);
    }
    report.selectedPoseIndices.push_back(bestPose);
    report.selectedPoses.push_back(poses[static_cast<std::size_t>(bestPose)]);
    report.perPoseGain.push_back(bestGain);
    previous = poses[static_cast<std::size_t>(bestPose)].position;
    havePrevious = true;

    bool allTargetsSatisfied = true;
    for (std::size_t t = 0; t < targets.size(); ++t) {
      const double fraction =
          targetWeight[t] > 0.0 ? coveredByTarget[t] / targetWeight[t] : 1.0;
      if (fraction + fp.coverageTolerance <
          targets[t].tolerance.coverageThreshold) {
        allTargetsSatisfied = false;
        break;
      }
    }
    if (allTargetsSatisfied) break;
  }

  report.globalCoverage = totalWeight > 0.0 ? coveredWeight / totalWeight : 0.0;
  for (std::size_t t = 0; t < targets.size(); ++t) {
    report.perTargetCoverage[t] =
        targetWeight[t] > 0.0 ? coveredByTarget[t] / targetWeight[t] : 1.0;
  }
  for (std::size_t j = 0; j < sampleCount; ++j) {
    if (report.perPointCovered[j] == 0U) {
      report.uncoveredPointIds.push_back(samples[j].id);
    }
  }
  diagnostic = report.selectedPoseIndices.empty()
                   ? "no_pose_contributed_coverage"
                   : "ok";
  return report;
}

}  // namespace

// ---------------------------------------------------------------------------
// CoverageEvaluator base
// ---------------------------------------------------------------------------

CoverageEvaluator::CoverageEvaluator() {
  backend_ = std::shared_ptr<ComputeBackend>(MakeBackend("cpu").release());
}

Result CoverageEvaluator::Dispatch(ComputeKernel kernel,
                                   const KernelParams& params) {
  if (backend_ == nullptr) {
    throw InspectError(ErrorCode::kBackendMismatch,
                       "CoverageEvaluator has no compute backend");
  }
  const Result result = backend_->run(kernel, params);
  const std::string key = ComputeKernelToString(kernel);
  if (!dispatch_.contains(key)) dispatch_[key] = 0;
  dispatch_[key] = dispatch_[key].get<int>() +
                   static_cast<int>(params.points.size());
  return result;
}

// ---------------------------------------------------------------------------
// Concrete evaluators
// ---------------------------------------------------------------------------

CoverageReport AreaCoverageEvaluator::evaluate(
    const std::vector<DetectionTarget>& targets, const PoseVec& poses,
    const SensorModel& sensor, const Scene& scene, const FidelityProfile& fp) {
  std::string diagnostic;
  Dispatcher dispatch = [this](ComputeKernel kernel, const KernelParams& params) {
    return Dispatch(kernel, params);
  };
  CoverageReport report = EvaluateImpl(targets, poses, sensor, scene, fp,
                                       dispatch, travelCostWeight_, false,
                                       diagnostic);
  report.backendName = backendName();
  report.dispatchLogJson = dispatch_.dump();
  report.diagnostic = diagnostic;
  return report;
}

CoverageReport MultiLineCoverageEvaluator::evaluate(
    const std::vector<DetectionTarget>& targets, const PoseVec& poses,
    const SensorModel& sensor, const Scene& scene, const FidelityProfile& fp) {
  INSPECT_CHECK(sensor.type() == SensorType::kMultiLineStructuredLight,
                ErrorCode::kConfigInvalid,
                "MultiLineCoverageEvaluator requires a multi-line sensor");
  std::string diagnostic;
  Dispatcher dispatch = [this](ComputeKernel kernel, const KernelParams& params) {
    return Dispatch(kernel, params);
  };
  CoverageReport report = EvaluateImpl(targets, poses, sensor, scene, fp,
                                       dispatch, travelCostWeight_, true,
                                       diagnostic);
  report.backendName = backendName();
  report.dispatchLogJson = dispatch_.dump();
  report.diagnostic = diagnostic;
  return report;
}

std::unique_ptr<CoverageEvaluator> CoverageEvaluatorFactory::create(
    SensorType type) {
  if (type == SensorType::kAreaStructuredLight) {
    return std::unique_ptr<CoverageEvaluator>(new AreaCoverageEvaluator());
  }
  if (type == SensorType::kMultiLineStructuredLight) {
    return std::unique_ptr<CoverageEvaluator>(new MultiLineCoverageEvaluator());
  }
  throw InspectError(ErrorCode::kConfigInvalid,
                     "Unknown sensor type for CoverageEvaluatorFactory",
                     nlohmann::json{{"type", static_cast<int>(type)}});
}

}  // namespace inspect_studio
