// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Bindings for the unified measurability chain and the heat-map model
// (GPU-first scanner design §6). Kept out of bindings.cpp so the frozen
// T02/T04 surface stays readable.

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "inspect/HeatmapDataset.h"
#include "inspect/Measurability.h"
#include "inspect/ScannerCapability.h"
#include "inspect/Scene.h"
#include "inspect/Types.h"

#include <cstdint>
#include <string>

namespace py = pybind11;
using namespace inspect_studio;

namespace {

std::string Dump(const nlohmann::json& value) { return value.dump(); }

std::uint64_t MaskOf(MeasurabilityReason reason) {
  return static_cast<std::uint64_t>(reason);
}

// pybind11 has no caster for Eigen::Transform, so poses travel as 4x4 arrays
// (the same convention bindings.cpp uses for Pose::to_isometry).
Eigen::Matrix4d IsometryToMatrix(const Isometry3d& transform) {
  return transform.matrix();
}

Isometry3d MatrixToIsometry(const Eigen::Matrix4d& matrix) {
  Isometry3d transform = Isometry3d::Identity();
  transform.matrix() = matrix;
  return transform;
}

py::list PosesToArrays(const std::vector<Isometry3d>& poses) {
  py::list out;
  for (const Isometry3d& pose : poses) out.append(py::cast(IsometryToMatrix(pose)));
  return out;
}

std::vector<Isometry3d> ArraysToPoses(const py::iterable& values) {
  std::vector<Isometry3d> poses;
  for (const py::handle& value : values) {
    poses.push_back(MatrixToIsometry(py::cast<Eigen::Matrix4d>(value)));
  }
  return poses;
}

}  // namespace

void BindMeasurability(py::module_& m) {
  // --- Reasons (§6.4) --------------------------------------------------------
  py::enum_<MeasurabilityReason>(m, "MeasurabilityReason")
      .value("NONE", MeasurabilityReason::kNone)
      .value("BEHIND_SENSOR", MeasurabilityReason::kBehindSensor)
      .value("BELOW_MIN_SCAN_DISTANCE", MeasurabilityReason::kBelowMinScanDistance)
      .value("OUT_OF_DOF", MeasurabilityReason::kOutOfDof)
      .value("OUT_OF_FOV", MeasurabilityReason::kOutOfFov)
      .value("INCIDENCE_EXCEEDED", MeasurabilityReason::kIncidenceExceeded)
      .value("PROJECTOR_OUT_OF_FOV", MeasurabilityReason::kProjectorOutOfFov)
      .value("PROJECTOR_SHADOWED", MeasurabilityReason::kProjectorShadowed)
      .value("OCCLUDED", MeasurabilityReason::kOccluded)
      .value("IK_UNREACHABLE", MeasurabilityReason::kIkUnreachable)
      .value("AXIS_UNREACHABLE", MeasurabilityReason::kAxisUnreachable)
      .value("COLLISION_DETECTED", MeasurabilityReason::kCollisionDetected)
      .value("LOW_MODULATION", MeasurabilityReason::kLowModulation)
      .value("LOW_CONTRAST", MeasurabilityReason::kLowContrast)
      .value("SATURATED", MeasurabilityReason::kSaturated)
      .value("LOW_QUALITY", MeasurabilityReason::kLowQuality)
      .value("RESOLUTION_INSUFFICIENT", MeasurabilityReason::kResolutionInsufficient)
      .value("CONFIG_INCOMPLETE", MeasurabilityReason::kConfigIncomplete)
      .value("PROOF_INCOMPLETE", MeasurabilityReason::kProofIncomplete)
      .value("CALIBRATION_UNVERIFIED", MeasurabilityReason::kCalibrationUnverified)
      .value("FOV_PROFILE_OUT_OF_RANGE", MeasurabilityReason::kFovProfileOutOfRange)
      .value("NO_SURFACE_HIT", MeasurabilityReason::kNoSurfaceHit)
      .value("BACKEND_PARITY_FAILED", MeasurabilityReason::kBackendParityFailed)
      .value("INPUT_INVALID", MeasurabilityReason::kInputInvalid);

  m.def("measurability_reason_bit", &MaskOf, py::arg("reason"),
        "Bit value of a reason; masks are compared as 64-bit integers.");
  m.def("reason_name", &ReasonName, py::arg("reason"),
        "Stable wire name of one reason bit.");
  m.def("primary_reason_name", &PrimaryReasonName, py::arg("mask"),
        "First failing reason in evaluation order, 'ok' for an empty mask.");
  m.def("reason_names", &ReasonNames, py::arg("mask"),
        "All reason names in evaluation order.");

  // --- Classification (§6.3) ------------------------------------------------
  py::enum_<MeasurabilityClass>(m, "MeasurabilityClass")
      .value("BEST_MEASURABLE", MeasurabilityClass::kBestMeasurable)
      .value("DEGRADED_MEASURABLE", MeasurabilityClass::kDegradedMeasurable)
      .value("UNMEASURABLE", MeasurabilityClass::kUnmeasurable);
  m.def("measurability_class_to_string", &MeasurabilityClassToString,
        py::arg("value"));
  m.def("measurability_class_from_string", &MeasurabilityClassFromString,
        py::arg("text"));

  // --- Evidence -------------------------------------------------------------
  py::class_<ThresholdEvidence>(m, "ThresholdEvidence")
      .def(py::init<>())
      .def_readonly("name", &ThresholdEvidence::name)
      .def_readonly("actual", &ThresholdEvidence::actual)
      .def_readonly("limit", &ThresholdEvidence::limit)
      .def_readonly("unit", &ThresholdEvidence::unit)
      .def_readonly("op", &ThresholdEvidence::op)
      .def_readonly("source", &ThresholdEvidence::source)
      .def_readonly("passed", &ThresholdEvidence::passed)
      .def_readonly("confidence", &ThresholdEvidence::confidence)
      .def("to_json", [](const ThresholdEvidence& e) { return Dump(e.ToJson()); });

  // --- Batches (§9.1) -------------------------------------------------------
  py::class_<SampleBatch>(m, "SampleBatch")
      .def(py::init<>())
      .def_readwrite("ids", &SampleBatch::ids)
      .def_readwrite("positions_world_mm", &SampleBatch::positionsWorldMm)
      .def_readwrite("normals_world", &SampleBatch::normalsWorld)
      .def_readwrite("weights", &SampleBatch::weights)
      .def_property_readonly("size", &SampleBatch::Size)
      .def("validate", &SampleBatch::Validate,
           "Raise TARGET_INVALID on length mismatch, non-finite values, a "
           "non-normalisable normal or a non-positive weight sum.");

  py::class_<PoseBatch>(m, "PoseBatch")
      .def(py::init<>())
      .def_readwrite("ids", &PoseBatch::ids)
      .def_property(
          "scanner_to_base",
          [](const PoseBatch& self) { return PosesToArrays(self.scannerToBase); },
          [](PoseBatch& self, const py::iterable& values) {
            self.scannerToBase = ArraysToPoses(values);
          },
          "Scanner frame in base coordinates, one 4x4 float64 array per pose "
          "(same layout as Pose.to_isometry()).")
      .def_readwrite("ik_reachable", &PoseBatch::ikReachable)
      .def_readwrite("axis_reachable", &PoseBatch::axisReachable)
      .def_readwrite("collision_free", &PoseBatch::collisionFree)
      .def_property_readonly("size", &PoseBatch::Size)
      .def("validate", &PoseBatch::Validate,
           "Pose flags are 1 (proven), 0 (impossible) or -1 (not evaluated).");

  // --- Policy ---------------------------------------------------------------
  py::class_<MeasurabilityPolicy>(m, "MeasurabilityPolicy")
      .def(py::init<>())
      .def_readwrite("quality_best_threshold", &MeasurabilityPolicy::qualityBestThreshold)
      .def_readwrite("quality_min_threshold", &MeasurabilityPolicy::qualityMinThreshold)
      .def_readwrite("wd_best_window_mm", &MeasurabilityPolicy::wdBestWindowMm)
      .def_readwrite("occlusion_tolerance", &MeasurabilityPolicy::occlusionTolerance)
      .def_readwrite("weight_distance", &MeasurabilityPolicy::weightDistance)
      .def_readwrite("weight_incidence", &MeasurabilityPolicy::weightIncidence)
      .def_readwrite("weight_occlusion", &MeasurabilityPolicy::weightOcclusion)
      .def_readwrite("weight_resolution", &MeasurabilityPolicy::weightResolution)
      .def_readwrite("max_triangle_tests", &MeasurabilityPolicy::maxTriangleTests)
      .def_readwrite("project_shadow", &MeasurabilityPolicy::projectShadow)
      .def_static("from_json",
                  [](const std::string& text) {
                    return MeasurabilityPolicy::FromJson(nlohmann::json::parse(text));
                  }, py::arg("text"),
                  "Read optional overrides from the `measurability` JSON node. "
                  "Out-of-range values raise CONFIG_INVALID, never a clamp.")
      .def("to_json", [](const MeasurabilityPolicy& p) { return Dump(p.ToJson()); });

  // --- Verdicts -------------------------------------------------------------
  py::class_<MeasurabilityVerdict>(m, "MeasurabilityVerdict")
      .def(py::init<>())
      .def_readonly("sample_id", &MeasurabilityVerdict::sampleId)
      .def_readonly("pose_id", &MeasurabilityVerdict::poseId)
      .def_readonly("classification", &MeasurabilityVerdict::classification)
      .def_property_readonly("reason_mask",
                             [](const MeasurabilityVerdict& v) { return v.reasonMask; })
      .def_readonly("primary_reason", &MeasurabilityVerdict::primaryReason)
      .def_readonly("quality_score", &MeasurabilityVerdict::qualityScore)
      .def_readonly("effective_score", &MeasurabilityVerdict::effectiveScore)
      .def_readonly("occlusion_ratio", &MeasurabilityVerdict::occlusionRatio)
      .def_readonly("occlusion_evaluated", &MeasurabilityVerdict::occlusionEvaluated)
      .def_readonly("evidence", &MeasurabilityVerdict::evidence)
      .def_property_readonly("measurable", &MeasurabilityVerdict::Measurable)
      .def("to_json", [](const MeasurabilityVerdict& v) { return Dump(v.ToJson()); });

  py::class_<MeasurabilityBatchResult>(m, "MeasurabilityBatchResult")
      .def(py::init<>())
      .def_readonly("verdicts", &MeasurabilityBatchResult::verdicts)
      .def_readonly("all_pose_verdicts", &MeasurabilityBatchResult::allPoseVerdicts)
      .def_property_readonly("quality_matrix",
                             [](const MeasurabilityBatchResult& r) {
                               const Eigen::Index samples =
                                   static_cast<Eigen::Index>(r.verdicts.size());
                               Eigen::Index poses = 0;
                               if (!r.allPoseVerdicts.empty()) {
                                 poses = static_cast<Eigen::Index>(
                                     r.allPoseVerdicts.front().size());
                               }
                               Eigen::Matrix<double, Eigen::Dynamic,
                                             Eigen::Dynamic>
                                   out(samples, poses);
                               for (Eigen::Index s = 0; s < samples; ++s) {
                                 for (Eigen::Index p = 0; p < poses; ++p) {
                                   out(s, p) = r.qualityMatrix[static_cast<std::size_t>(
                                       s * poses + p)];
                                 }
                               }
                               return out;
                             })
      .def_readonly("backend_name", &MeasurabilityBatchResult::backendName)
      .def_property_readonly("classification_counts",
                             [](const MeasurabilityBatchResult& r) {
                               return Dump(r.classificationCounts());
                             })
      .def_property_readonly("reason_counts",
                             [](const MeasurabilityBatchResult& r) {
                               return Dump(r.reasonCounts());
                             })
      .def_property_readonly("dispatch_json",
                             [](const MeasurabilityBatchResult& r) {
                               return Dump(r.dispatch);
                             })
      .def_property_readonly("effective_thresholds_json",
                             [](const MeasurabilityBatchResult& r) {
                               return Dump(r.effectiveThresholds);
                             });

  // --- Evaluation -----------------------------------------------------------
  m.def("evaluate_measurability",
        [](const Eigen::Vector3d& positionWorldMm,
           const Eigen::Vector3d& normalWorld, const Pose& scannerToBase,
           const ScannerCapability& capability, const EffectiveFov& fov,
           const py::object& scene, const MeasurabilityPolicy& policy,
           // The three named integer arguments are the frozen Python API
           // (`py::arg` names below); they become the named ReachabilityFlags
           // struct on the very next line.
           int ikReachable, int axisReachable, int collisionFree,  // NOLINT(bugprone-easily-swappable-parameters)
           const std::string& poseId) {
          const Scene* scenePointer = nullptr;
          if (!scene.is_none()) scenePointer = scene.cast<const Scene*>();
          // Python keeps three named integers for API compatibility; the
          // kernel takes the named struct so the flags cannot be swapped
          // internally.
          ReachabilityFlags reachability;
          reachability.ikReachable = static_cast<std::int8_t>(ikReachable);
          reachability.axisReachable = static_cast<std::int8_t>(axisReachable);
          reachability.collisionFree = static_cast<std::int8_t>(collisionFree);
          return EvaluateMeasurability(
              positionWorldMm, normalWorld, scannerToBase.ToIsometry(),
              capability, fov, scenePointer, policy, reachability, poseId);
        },
        py::arg("position_world_mm"), py::arg("normal_world"),
        py::arg("scanner_to_base"), py::arg("capability"), py::arg("fov"),
        py::arg("scene"), py::arg("policy"), py::arg("ik_reachable") = -1,
        py::arg("axis_reachable") = -1, py::arg("collision_free") = -1,
        py::arg("pose_id") = std::string(),
        "One (sample, pose) through the whole chain of §6.2. `scene` may be "
        "None, in which case occlusion is recorded as not evaluated "
        "(PROOF_INCOMPLETE) rather than assumed clear.");

  m.def("evaluate_measurability_batch", &EvaluateMeasurabilityBatch,
        py::arg("samples"), py::arg("poses"), py::arg("capability"),
        py::arg("scene"), py::arg("policy"),
        "Per sample: evaluate every pose, keep the best measurable one "
        "(highest effective score, ties to the lowest pose index).");

  m.def(
      "evaluate_measurability_quality_matrix",
      [](const SampleBatch& samples, const PoseBatch& poses,
         const ScannerCapability& capability, const Scene& scene,
         const MeasurabilityPolicy& policy) {
        const std::vector<double> flat = EvaluateMeasurabilityQualityMatrix(
            samples, poses, capability, scene, policy);
        const Eigen::Index sampleCount =
            static_cast<Eigen::Index>(samples.Size());
        const Eigen::Index poseCount = static_cast<Eigen::Index>(poses.Size());
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> out(sampleCount,
                                                                  poseCount);
        for (Eigen::Index s = 0; s < sampleCount; ++s) {
          for (Eigen::Index p = 0; p < poseCount; ++p) {
            out(s, p) =
                flat[static_cast<std::size_t>(s * poseCount + p)];
          }
        }
        return out;
      },
      py::arg("samples"), py::arg("poses"), py::arg("capability"),
      py::arg("scene"), py::arg("policy"),
      "Dense quality matrix only (identical numbers to "
      "evaluate_measurability_batch().quality_matrix, sample-major), skipping "
      "verdict/evidence construction for planning hot loops.");

  // --- Heat map (§6.5) ------------------------------------------------------
  py::class_<HeatmapDataset>(m, "HeatmapDataset")
      .def(py::init<>())
      .def_static("from_batch", &HeatmapDataset::FromBatch, py::arg("samples"),
                  py::arg("result"))
      .def_readwrite("plan_version", &HeatmapDataset::planVersion)
      .def_readwrite("target_spec_digest", &HeatmapDataset::targetSpecDigest)
      .def_readwrite("sampling_source", &HeatmapDataset::samplingSource)
      .def_readwrite("sampling_version", &HeatmapDataset::samplingVersion)
      .def_readwrite("backend_requested", &HeatmapDataset::backendRequested)
      .def_readwrite("backend_effective", &HeatmapDataset::backendEffective)
      .def_readwrite("backend_parity", &HeatmapDataset::backendParity)
      .def_readonly("sample_ids", &HeatmapDataset::sampleIds)
      .def_readonly("positions_mm", &HeatmapDataset::positionsMm)
      .def_readonly("normals", &HeatmapDataset::normals)
      .def_readonly("classification", &HeatmapDataset::classification)
      .def_readonly("quality_score", &HeatmapDataset::qualityScore)
      .def_property_readonly("reason_mask_u64",
                             [](const HeatmapDataset& d) { return d.reasonMask; })
      .def_readonly("primary_reason", &HeatmapDataset::primaryReason)
      .def_readonly("coverage_count", &HeatmapDataset::coverageCount)
      .def_readonly("selected_pose_ids", &HeatmapDataset::selectedPoseIds)
      .def_property_readonly("size", &HeatmapDataset::Size)
      .def("validate", &HeatmapDataset::Validate)
      .def("to_json", [](const HeatmapDataset& d) { return Dump(d.ToJson()); })
      .def("digest", &HeatmapDataset::Digest,
           "'sha256:<hex>' over the data, excluding plan_version.")
      .def("same_verdicts_as", &HeatmapDataset::SameVerdictsAs,
           py::arg("other"),
           "True when both datasets classify every sample identically "
           "(the CPU/GPU parity gate of §9.5).");
}
