// Copyright (c) 2026 InspectStudio Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// T04-2a 顺序站点规划器（SequentialStationPlanner）。
//
// docs/design/03-轨迹规划层设计.md §1 修正了 T04 原始任务描述里的方法论问题：
// 本问题不是"用 RRT* 做运动规划"，而是三层结构，只有第三层才是运动规划：
//
//   L1 站点选择  —— 从候选位姿里选出覆盖全部目标的子集。T03 的
//                   CoverageReport.selectedPoseIndices 已经给出，本任务不重做，
//                   而是把它注入 Planner 后按 PlannerPolicy 三方法"重放"一遍
//                   （这是 D6 的 RL 插入点：策略只决定选站集合，不能改评估层）。
//   L2 站点排序  —— 组合优化（TSP 开链变体）。n <= 10 用 Held-Karp 精确解，
//                   否则最近邻构造 + 2-opt 改进。两条路径都是确定性的：
//                   相同的站点坐标给出相同的顺序（无哈希表迭代、无随机数）。
//   L3 段内路径  —— 关节空间直线插值 + 碰撞二分（二分只定位 t_blocked 供诊断）。
//                   直线被挡时走 T04-2b 的双向 RRT-Connect + 捷径平滑；耗尽即
//                   显式失败。**不得静默返回貌似成功的轨迹**：这是验证工具与
//                   演示脚本的分界线。
//
// T04-2c（外部轴离散化，docs/design/03 §6）：
//   轴值不进 `q`，单独放 `Waypoint::externalAxisValues`，并满足
//   `sensorPose == applyExternalAxes(forwardKinematics(q), externalAxisValues)`。
//   站点侧做"候选位姿 × 启用轴网格"的联合筛选（IK 可达 + 站点配置无碰），
//   同一 `poseIndex` 的不同轴值互斥；段内起终点轴值不同时才在扩展配置空间
//   （关节与轴值按各自跨度同步归一化到 t∈[0,1]）插值并走扩展空间 RRT。
//   **没有任何启用轴时，整条代码路径与 T04-2a/2b 逐字节相同**，只是每个
//   Waypoint 的 JSON 多一个空数组 `external_axis_values: []`。
//
// 精度分层（design 03 §4，2026-11-28 修订版）：
//   L3 采样期用 PlannerSettings::sampleMode（默认 kFast）；只有通过采样的段才用
//   validateMode（默认 kPrecise）逐点复验。**禁止在采样循环里不做剪枝直接用
//   kPrecise**：19200 面工件上单次 0.35 ms，几十个采样点就是十几毫秒。
//   注意 FAST 不是无条件更快：实测"远离工件快 4~7x、贴近表面慢 1.6x"，
//   决定因素是候选叶数而非"自由/密集"。本项目场景以远离为主，故默认 FAST。
//   若某段几乎全程贴表面，改用 kBalanced 可能更快——没有实测前不做自适应切换。
//
// 与设计文档的两处有意偏差（已向 team-lead 报备，均不改动已冻结的契约）：
//   1. design 03 §3 末尾说 reward 要"写入轨迹的诊断字段"，但 §2 的 Trajectory
//      没有承载策略轨迹的字段且字段不得自行增删。因此 reward 记录留在
//      `RuleBasedPolicy` 自身（`trace()` / `trace_json()`），plan() 只负责按
//      observe -> decide -> reward 调用。
//   2. design 03 §3 的 PlannerSettings 只有 7 个字段，没有碰撞半径/安全余量
//      入口。PlannerSettings 按原文实现，碰撞配置走独立的 setter
//      （setLinkRadiiMm / setSafetyMarginMm / setCollisionChecker），不扩字段。
//      若 requireCollisionFree == true（默认）却没有任何碰撞配置，plan() 抛
//      CONFIG_INVALID，而不是"跳过检查然后 valid = true"。

#ifndef INSPECT_PLANNER_H_
#define INSPECT_PLANNER_H_

#include "inspect/CollisionChecker.h"
#include "inspect/CoverageEvaluator.h"
#include "inspect/DetectionTarget.h"
#include "inspect/KinematicChain.h"
#include "inspect/Scene.h"
#include "inspect/TrackerVisibilityChecker.h"
#include "inspect/Trajectory.h"
#include "inspect/Types.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace inspect_studio {

// ---------------------------------------------------------------------------
// Settings (design 03 §3, verbatim)
// ---------------------------------------------------------------------------

struct PlannerSettings {
  double targetCoverage = 1.0;        // 覆盖门限，来自配置
  // L3 直线插值的**目标**关节步长。注意是"目标"不是"最大"：SegmentCheck 的采样
  // 数被 kMaxSamplesPerSegment 硬顶住（Planner.cpp），步长细到一定程度就顶到上限，
  // 实际步长会大于本值并被记成 `joint_sampling_truncated`。把它读成"最大步长"会
  // 得出"采样一定不比这个粗"的相反结论（2026-11-29 修正）。
  double jointSampleStepRad = 0.05;
  bool useExactOrdering = true;       // n <= 10 时启用 Held-Karp
  CollisionMode sampleMode = CollisionMode::kFast;      // 采样期
  CollisionMode validateMode = CollisionMode::kPrecise;  // 终验期
  std::uint32_t seed = 42;
  bool requireCollisionFree = true;
  // 0 means unlimited; a positive value is a hard wall-clock budget per plan().
  double maxPlanningTimeS = 0.0;

  // --- T04-2b: L3 fallback (design 03 §3, defaults frozen by the contract) ---
  bool enableRrtFallback = true;   // straight line blocked -> bidirectional RRT
  int rrtMaxIterations = 5000;     // per-segment iteration budget
  double rrtStepRad = 0.15;        // one extension step, joint-space inf-norm
  double rrtGoalBias = 0.05;       // probability of sampling toward the far root
  double rrtConnectTolRad = 0.05;  // dual-tree connection threshold, inf-norm
  int shortcutIterations = 200;    // shortcut smoothing attempts, 0 = disabled

  // --- Audit M2/M3: deterministic high-DOF reach estimate -------------------
  // `ArmReachMm` enumerates the exact joint-box corners for dof <= 8; above
  // that it samples this many pose draws from `armReachSeed`. The sampling is
  // a deterministic sizing heuristic for the ordering cost weight (same seed
  // -> same plan), never a security or safety decision. Defaults preserve the
  // historical 256-sample / 0x5EED sequence exactly.
  int armReachSampleCount = 256;
  std::uint32_t armReachSeed = 0x5EEDu;

  // --- T04-2c: external axis discretisation (design 03 §6.2, frozen) -------
  // A rotary step and a linear step are two separate fields on purpose: folding
  // "mm" and "rad" into one scalar would make a single edit change the
  // resolution of both axis kinds (design 03 §6.2).
  bool enableExternalAxisSearch = true;      // false -> every enabled axis at limitMin
  double externalAxisRotaryStepRad = 0.2618; // ~15 deg grid for kRotational axes
  double externalAxisLinearStepMm = 100.0;   // grid step for kLinear axes
  int externalAxisGridMaxPerAxis = 24;       // per-axis grid cap; exceeding it is fatal
};

// ---------------------------------------------------------------------------
// Performance attribution (design 03 §3 item 8, verbatim)
//
// Diagnostics only: it is refreshed by every plan() and exposed through
// Planner::lastTiming(). It is deliberately NOT a field of Trajectory and never
// reaches Trajectory::ToJson(), because byte-identical JSON is an acceptance
// requirement and wall-clock values would break it.
//
// `queriesByMode` / `samplePassQueries` / `validatePassQueries` are correctness
// counters, not performance counters: they make "the sampling loop never issued
// a kPrecise query" a testable property. They are accumulated per real call
// site (see QueryConfiguration), never inferred from settings_.
// ---------------------------------------------------------------------------

struct PlanTiming {
  double fkCapsuleMs = 0.0;        // cumulative: FK + linkCapsules construction
  double collisionQueryMs = 0.0;   // cumulative: query / querySwept wall clock
  int fkCapsuleCalls = 0;
  int collisionQueryCalls = 0;
  std::array<int, 3> queriesByMode = {0, 0, 0};  // indexed by CollisionMode
  int samplePassQueries = 0;       // queries issued during the sampling pass
  int validatePassQueries = 0;     // queries issued during terminal validation
  /// Segments the L3 fallback actually REPLACED (design 03 §3 rule 10). This is
  /// the evidence that the fallback ran, so a produced-but-rejected path must
  /// never be counted here.
  int rrtSegments = 0;
  /// Paths the search produced, before terminal validation (rule 10). Together
  /// with `rrtSegments` it separates "produced but rejected" from "produced and
  /// used" -- the case that made `rrtSegments` lie in T04-2b.
  int rrtPathsProduced = 0;
  /// Total RRT iterations, accumulated over every attempt of every segment.
  int rrtIterations = 0;
};

// ---------------------------------------------------------------------------
// Policy vocabulary (architecture §4.4, contract §2.2)
// ---------------------------------------------------------------------------

/// 离散动作：从"已通过可见性 + IK 硬筛选"的候选位姿里选一个。
/// 动作不携带几何，因此无法绕过约束层。
struct PlannerAction {
  int candidatePoseIndex = -1;      // 全局候选位姿下标；-1 = 停止选站
  double externalAxisDelta = 0.0;   // 外部轴增量，未启用时恒 0（T04-2c）

  nlohmann::json ToJson() const {
    return {{"candidate_pose_index", candidatePoseIndex},
            {"external_axis_delta", externalAxisDelta}};
  }
};

/// 策略看到的、强类型可序列化的状态。前 8 个字段是 architecture §4.4 的冻结
/// 语义；后面 4 个是 design 03 §3"observe 组装剩余目标、当前站点、各候选的
/// 边际增益/行程代价"所需的决策输入，属于本任务对 state 的填充，不是新契约。
struct PlannerState {
  DoubleVec coverageGap;          // 每个目标的未覆盖比例（1 - coverage）
  Pose currentPose;               // 当前传感器位姿
  VecXd currentQ;                 // 当前关节角
  // DEFAULT PLACEHOLDER (T14): not filled with a real verdict; policies MUST
  // NOT rely on this as truth. See docs/design/08 §A.5 and
  // docs/decisions/OPEN-DECISIONS.md V-2.
  VisibilityResult visibility;
  // DEFAULT PLACEHOLDER (T14): station geometry is validated later (L3).
  // Policies MUST NOT rely on this as truth. See docs/design/08 §A.5.
  bool collisionFree = true;
  double travelSoFarMm = 0.0;
  double budgetLeft = std::numeric_limits<double>::infinity();
  int stepIndex = 0;

  // --- decision inputs (T04-2) -------------------------------------------
  IntVec remainingCandidateIndices;  // 全局候选位姿下标
  DoubleVec candidateGains;          // 各剩余候选的加权边际增益
  DoubleVec candidateTravelMm;       // 从当前站点到各剩余候选的笛卡尔行程

  nlohmann::json ToJson() const {
    nlohmann::json gap = nlohmann::json::array();
    for (double value : coverageGap) gap.push_back(value);
    nlohmann::json q = nlohmann::json::array();
    for (Eigen::Index i = 0; i < currentQ.size(); ++i) q.push_back(currentQ[i]);
    nlohmann::json travel = nlohmann::json::array();
    for (double value : candidateTravelMm) travel.push_back(value);
    return {{"coverage_gap", gap},
            {"current_pose", detail::PoseToJson(currentPose)},
            {"current_q_rad", q},
            {"visibility", visibility.ToJson()},
            {"collision_free", collisionFree},
            {"travel_so_far_mm", travelSoFarMm},
            {"budget_left", std::isfinite(budgetLeft) ? nlohmann::json(budgetLeft)
                                                      : nlohmann::json(nullptr)},
            {"step_index", stepIndex},
            {"remaining_candidate_indices", remainingCandidateIndices},
            {"candidate_gains", candidateGains},
            {"candidate_travel_mm", travel}};
  }
};

/// 每一步交给策略的上下文。指针指向 plan() 调用期内的对象，生命周期不超过
/// 一次 observe()；PlannerState 才是可长期保存的快照。
struct PlannerContext {
  const std::vector<DetectionTarget>* targets = nullptr;
  const PoseVec* candidatePoses = nullptr;
  const CoverageReport* coverage = nullptr;

  IntVec remainingCandidates;        // 全局候选位姿下标
  IntVec visitedCandidates;          // 全局候选位姿下标，按访问顺序
  DoubleVec remainingGains;          // 与 remainingCandidates 一一对应
  DoubleVec remainingTravelMm;       // 与 remainingCandidates 一一对应

  VecXd currentQ;
  Pose currentPose;
  double travelSoFarMm = 0.0;
  double coveredWeight = 0.0;
  double totalWeight = 0.0;
  /// Incremental coverage reconstruction. The T03 report only carries the
  /// FINAL per-target coverage plus the marginal gain of each selected pose, so
  /// the achieved fraction is estimated as
  ///   globalCoverage * coveredGain / totalGain
  /// (exact at both endpoints, and the per-target split is scaled by the same
  /// progress ratio). Policies may use it for logging; it is not a substitute
  /// for the evaluator.
  double globalCoverage = 0.0;
  double coveredGain = 0.0;
  double totalGain = 0.0;
  // DEFAULT PLACEHOLDER (T14): no budget in T04-2a; policies MUST NOT rely on
  // this as truth. See docs/design/08 §A.5.
  double budgetMm = -1.0;            // < 0 = 不限
  int stepIndex = 0;
  bool collisionFree = true;
  VisibilityResult visibility;
};

/// 规划与策略解耦（D6）：签名已冻结在 contract §2.2，不得增删方法。
class PlannerPolicy {
 public:
  virtual ~PlannerPolicy() = default;

  virtual PlannerState observe(const PlannerContext& ctx) = 0;
  virtual PlannerAction decide(const PlannerState& s) = 0;
  virtual double reward(const PlannerState& s, const PlannerAction& a,
                        const PlannerState& sNext) = 0;

  /// Called once at the start of every plan() run.
  ///
  /// Stateless policies keep the empty default. A policy that samples (the RL
  /// epsilon-greedy draw) must reset its RNG here, otherwise two plan() calls
  /// on identical input disagree and the determinism contract is broken.
  virtual void ResetEpisode() {}
};

/// P0 规则策略（design 03 §3）：decide 返回边际增益最大的候选，即 T03 贪心
/// 准则的显式化。reward 只做审计 —— 计算 增益/(1 + lambda * 行程) 并追加到
/// 自身 trace，不参与本阶段优化。RL 策略后续只需替换 decide。
class RuleBasedPolicy final : public PlannerPolicy {
 public:
  explicit RuleBasedPolicy(double travelPenalty = 0.01);

  PlannerState observe(const PlannerContext& ctx) override;
  PlannerAction decide(const PlannerState& s) override;
  double reward(const PlannerState& s, const PlannerAction& a,
                const PlannerState& sNext) override;

  double travelPenalty() const noexcept { return travelPenalty_; }
  void setTravelPenalty(double travelPenalty);

  /// Per-decision audit records accumulated by reward().
  const nlohmann::json& trace() const noexcept { return trace_; }
  std::string traceJson() const { return trace_.dump(); }
  void resetTrace() { trace_ = nlohmann::json::array(); }
  std::size_t traceSize() const noexcept { return trace_.size(); }

 private:
  double travelPenalty_ = 0.01;
  nlohmann::json trace_ = nlohmann::json::array();
};

// ---------------------------------------------------------------------------
// L2 station ordering (deterministic, no third-party solver)
// ---------------------------------------------------------------------------

/// Outcome of the L2 ordering stage.
struct StationOrdering {
  IntVec order;            ///< permutation of [0, stations.size())
  double travelMm = 0.0;   ///< open-path length of `order`
  std::string method;      ///< "held_karp" | "nearest_neighbor+2opt"
};

/// Held-Karp exact open-path TSP over the Cartesian station positions.
/// Complexity O(n^2 * 2^n); intended for n <= 10 (design 03 §1 L2).
StationOrdering OrderStationsHeldKarp(const std::vector<Vec3>& stations);

/// Nearest-neighbour construction followed by deterministic 2-opt improvement
/// on the open path. First-improvement scan with a fixed index order; ties are
/// never accepted, so the output is a pure function of the input coordinates.
StationOrdering OrderStationsNearestNeighbor2Opt(const std::vector<Vec3>& stations);

/// Dispatches on `method`: "held_karp" | "nearest_neighbor+2opt" | "auto".
/// "auto" picks Held-Karp when `stations.size() <= exactOrderingLimit`.
/// Unknown names raise CONFIG_INVALID with the allowed list in `details`.
StationOrdering OrderStations(const std::vector<Vec3>& stations,
                              const std::string& method,
                              std::size_t exactOrderingLimit = 10);

/// Open-path length of `order` over `stations` (mm).
double StationPathLength(const std::vector<Vec3>& stations, const IntVec& order);

// ---------------------------------------------------------------------------
// Planner
// ---------------------------------------------------------------------------

/// 顺序站点规划器。`plan()` 是非虚方法（contract §2.2）：评估层调用与约束检查
/// 固定在内部，策略只能通过 PlannerPolicy 注入 observe/decide/reward。
class Planner {
 public:
  /// The scene is referenced (geometry can be large). The Python binding attaches
  /// `py::keep_alive` so it outlives the planner.
  explicit Planner(const Scene& scene);

  Planner(const Planner&) = delete;
  Planner& operator=(const Planner&) = delete;

  /// Contract §2.2 signature -- frozen, non-virtual. `scene` must be the same
  /// object the planner (and its collision checker) was constructed with; the
  /// parameter exists because the frozen contract requires it.
  Trajectory plan(const std::vector<DetectionTarget>& targets,
                  const PoseVec& poses, const Scene& scene,
                  PlannerPolicy& policy);

  // --- Settings / dependencies -------------------------------------------
  void setSettings(const PlannerSettings& settings);
  const PlannerSettings& settings() const noexcept { return settings_; }

  /// Kinematics used for IK (station -> q) and FK (q -> sensorPose).
  void setKinematics(const KinematicChain& chain);
  bool kinematicsSet() const noexcept { return kinematicsSet_; }
  const KinematicChain& kinematics() const noexcept { return chain_; }

  /// T03 coverage report; L1 station selection is reused from it, never
  /// recomputed (design 03 §1). Must be provided before plan().
  void setCoverageReport(const CoverageReport& report);
  bool coverageReportSet() const noexcept { return coverageReportSet_; }
  const CoverageReport& coverageReport() const noexcept { return report_; }

  /// Optional joint solutions aligned with the `poses` passed to plan().  A
  /// pose obtained by forward kinematics of a known configuration (for
  /// instance the target-oriented candidate sampler) is reachable by
  /// construction; without this hint the planner's local IK can miss that
  /// branch and drop the station as `ik_unreachable`.  Entries are only used
  /// as the first seed for the station IK, and the resulting configuration is
  /// still verified against the joint limits and the pose tolerance.  The
  /// default (empty) keeps legacy callers byte-identical.
  void setCandidateJoints(const std::vector<VecXd>& joints);

  /// Injects a prepared checker (e.g. CollisionChecker::FromConfig(scene,
  /// robot_json), which carries collision.link_radii_mm). Copied by value.
  void setCollisionChecker(const CollisionChecker& checker);
  /// Alternative to setCollisionChecker(): configure the internal checker.
  void setLinkRadiiMm(const DoubleVec& radiiMm);
  void setSafetyMarginMm(double safetyMarginMm);
  /// > 0 adds the flange->sensor body capsule (linkIndex == dof) using the last
  /// radius. Default 0 disables it.
  void setSensorOffsetMm(double sensorOffsetMm);
  double sensorOffsetMm() const noexcept { return sensorOffsetMm_; }

  bool collisionConfigured() const noexcept;
  std::size_t collisionBvhNodeCount() const noexcept;
  std::size_t collisionTriangleCount() const noexcept;

  /// T04-2a2 performance attribution (design 03 §3 item 8). Refreshed by the
  /// most recent plan() call. Diagnostics only -- never part of the trajectory
  /// contract and never serialised.
  PlanTiming lastTiming() const;

 private:
  void CheckPlanningDeadline(const char* stage) const;

  /// One selected measurement station.
  struct Station {
    int poseIndex = -1;
    double gain = 0.0;
    /// The candidate (sensor) pose from the T03 report. The external axes are
    /// layered on top of it, so the pose itself never depends on the axis
    /// values and coverage/tracker evaluation stays valid (design 03 §6.1).
    Pose pose;
    /// T04-2c: values of the ENABLED external axes in declaration order. Empty
    /// when no external axis is enabled -- then nothing below changes behaviour.
    DoubleVec axisValues;
    /// Joint solution already validated at station-selection time (T04-2c).
    /// Cached so the configuration that was checked for reachability and
    /// collision is exactly the configuration that ends up in the trajectory:
    /// re-solving with a different warm start could land in a different IK
    /// branch and silently invalidate that verdict.
    VecXd q;
    bool jointsSolved = false;
    /// Optional candidate configuration known to reach `pose` (set by
    /// setCandidateJoints).  Used as the first IK seed in the pre-pass; only
    /// honoured after limits + pose tolerance verification.
    VecXd seedQ;
    bool hasSeedQ = false;
  };

  /// One configuration in the *extended* configuration space: joints plus the
  /// enabled external axes. T04-2c only; with no enabled axis `axisValues` is
  /// empty and the extended space degenerates to the joint space.
  struct ExtendedConfig {
    VecXd q;
    DoubleVec axisValues;
  };

  /// Verdict of one L3 segment (or of one station configuration).
  struct SegmentCheck {
    bool collisionFree = false;
    bool requiresRrtFallback = false;
    StringVec diagnostics;
  };

  /// Outcome of the L1 replay (design 03 §3: the policy decides the station
  /// SET; the TSP decides the visiting ORDER, so the decision order is kept
  /// only for the audit trail).
  struct Selection {
    std::vector<Station> stations;      ///< decision order
    double gainSum = 0.0;               ///< sum of the chosen marginal gains
    bool sameSetAsReport = false;       ///< equal to CoverageReport's set
    /// Every CoverageReport station index is also in the chosen set
    /// (report set is a subset of the visited set). Only then is the report's
    /// globalCoverage a *proven lower bound* for this trajectory: coverage is
    /// monotone non-decreasing in the pose set, so a superset covers at least as
    /// much. An empty report counts as a subset of anything (design 03 §2
    /// constraint 7).
    bool reportSetIsSubset = false;
    bool policyStoppedEarly = false;    ///< the policy returned -1 early
    /// Report stations with non-positive marginal gain that the greedy policy
    /// cannot select but the coverage claim still needs. They are replayed as
    /// certificate stations (design 03 §2 constraint 7), never as policy
    /// decisions; the count is emitted as an audit warning.
    std::size_t certificateStationsAppended = 0;
    /// DISTINCT pose indices the policy selected. Distinct, not
    /// `stations.size()`: with an enabled external axis one pose index expands
    /// into several (pose, axis) candidates, and counting those twice would make
    /// this figure incomparable with `reportPoseCount`.
    std::size_t visitedPoseCount = 0;
    /// DISTINCT pose indices the CoverageReport scored. Both counts are computed
    /// where the two sets are already de-duplicated for the subset test, so the
    /// "how much bigger" question is answered by the same vectors that answer
    /// "is it a superset" -- never by a second pass.
    std::size_t reportPoseCount = 0;
  };

  /// L1 replay: drives the frozen policy interface and returns the selected
  /// stations in decision order. `candidates` is the (already axis-expanded)
  /// station list; the ordering/dedup is applied here so the policy always sees
  /// a reproducible remaining set.
  Selection SelectStations(const std::vector<DetectionTarget>& targets,
                           const PoseVec& poses, PlannerPolicy& policy,
                           double totalWeight,
                           const std::vector<Station>& candidates) const;

  /// Builds the candidate station list from the T03 report. With no enabled
  /// external axis this returns the report stations verbatim (no IK filtering:
  /// the axis-free code path must stay bit-identical to T04-2a/2b). With axes
  /// enabled every report station is expanded over the axis grid and filtered
  /// on reachability + station configuration collision (design 03 §6.3 item 1).
  std::vector<Station> BuildStationCandidates(
      const PoseVec& poses, int* ikSolveCount, StringVec* warnings) const;

  /// IK for one station; returns false (and the caller records a warning) when
  /// no seed converges or the solution violates the joint limits.
  bool SolveStationJoints(const Pose& pose, const VecXd& seed, int* solveCount,
                          VecXd* qOut) const;

  /// T04-2d: same IK contract, but a candidate is only accepted when its
  /// configuration is collision free at `settings_.validateMode`.
  ///
  /// This is the LAZY repair path: it is called only after an endpoint has been
  /// proved to collide, never during station selection, so the happy path issues
  /// no extra collision query (design 03 §3 rule 11 -- the query count is part of
  /// the frozen trajectory JSON, so a happy-path tax would move the golden hash).
  ///
  /// Seed order is contract: {`seed`, zeros, `kFallbackSeedValues`} first -- the
  /// exact order of `SolveStationJoints`, so an endpoint whose first branch is
  /// already free keeps its original configuration bit for bit -- then a fixed
  /// constant table covering the shoulder/elbow/wrist flips. The first admissible
  /// seed wins, so the result is deterministic and priority-ordered.
  ///
  /// @param qOut on success the first collision-free branch; on failure the first
  ///        branch that at least solved kinematically (or untouched when there is
  ///        none), so the caller can tell "reachable but every branch collides"
  ///        apart from "not reachable at all".
  /// @param branchesTried number of seeds the solver actually attempted.
  /// @return true when a collision-free branch was found.
  bool SolveStationJointsFree(const Pose& pose, const VecXd& seed,
                              const DoubleVec& axisValues, VecXd* qOut,
                              int* branchesTried, int* solveCount) const;

  /// L3 straight-line joint interpolation + adaptive collision bisection.
  /// Unified with the extended space (T04-2c): when both endpoints carry the
  /// same axis values -- always true when no axis is enabled -- the axis terms
  /// contribute nothing and the result is bit-identical to T04-2a/2b.
  /// @param segmentIndex index of the segment in `Trajectory::segments`, used
  ///        only to prefix the sampling-cap diagnostic; it is not a verdict
  ///        input and must not influence any count.
  SegmentCheck CheckExtendedSegment(const ExtendedConfig& from,
                                    const ExtendedConfig& to,
                                    int segmentIndex) const;

  /// Which pass issued a collision query. Drives the correctness counters in
  /// PlanTiming (`samplePassQueries` vs `validatePassQueries`), so the split is
  /// recorded where the query actually happens rather than derived from the
  /// settings (design 03 §3 item 8: inference would let the test self-certify).
  enum class PassKind { kSample, kValidate };

  CollisionHit QueryConfiguration(const VecXd& q, CollisionMode mode,
                                  PassKind pass) const;

  /// T04-2c: same query, with the enabled external axes applied to the tool
  /// frame. `axisValues` empty must behave exactly like the overload above.
  CollisionHit QueryConfiguration(const VecXd& q, const DoubleVec& axisValues,
                                  CollisionMode mode, PassKind pass) const;

  // --- T04-2c external axis support (design 03 §6) ------------------------
  /// Enabled axes in declaration order. The value order of every
  /// `external_axis_values` array follows this order (design 03 §6.1 item 1).
  /// Returned by value: a filtered copy is small (a handful of specs) and it
  /// keeps every caller from re-implementing the `enabled` filter.
  std::vector<ExternalAxisSpec> EnabledExternalAxes() const;

  /// Grid step of one axis, in the axis' own unit (rad / mm).
  double ExternalAxisStep(const ExternalAxisSpec& axis) const;

  /// Per-axis grid values, in declaration order. Every value lies inside
  /// [limitMin, limitMax] by construction, so `applyExternalAxes`'s internal
  /// Clamp is never relied on (design 03 §6.1 item 3). Throws CONFIG_INVALID
  /// when a grid would exceed `externalAxisGridMaxPerAxis` -- the step is never
  /// widened silently (design 03 §6.2).
  std::vector<DoubleVec> ExternalAxisGrid() const;

  /// Rejects the configurations T04-2c cannot represent: an enabled axis that
  /// carries the WORKPIECE (design 03 §6.1 item 2) changes the semantics of
  /// applyExternalAxes completely, so it is a hard error, never a silent
  /// `carriedObject = false`.
  void ValidateExternalAxes() const;

  /// A(values) = applyExternalAxes(identity, values). Reuses the kinematic
  /// implementation rather than re-deriving the motion composition.
  Isometry3d ExternalAxisTransform(const DoubleVec& values) const;

  /// IK target for a station: the candidate pose with the axis motion removed,
  /// i.e. sensorPose * A(values)^-1, so that FK(q) * A(values) == sensorPose.
  Pose StationIkTarget(const Pose& sensorPose, const DoubleVec& values) const;

  /// Contract §2 constraint 3 (T04-2c): applyExternalAxes(FK(q), values).
  Pose SensorPoseFor(const VecXd& q, const DoubleVec& axisValues) const;

  /// Interpolation steps for one extended edge. Both the joint span and the
  /// axis spans are normalised by their own step, so a long axis move raises the
  /// sample count instead of being compressed into a joint-sized one (design 03
  /// §6.3 item 3).
  int ExtendedSampleSteps(const ExtendedConfig& a,
                          const ExtendedConfig& b) const;

  /// The full sampling budget behind `ExtendedSampleSteps`: what the CONFIGURED
  /// steps ask for, what the hard cap allows, and which dimension asked for it.
  /// Kept as one struct (and `ExtendedSampleSteps` returns its `steps`) so the
  /// capped count and the diagnostic that reports the cap can never disagree --
  /// a second `ceil(span / step)` anywhere would be a second truth.
  struct SamplePlan {
    /// ceil(span / configured step), taken over joints and axes alike, BEFORE
    /// the cap. This is what the caller asked for in `PlannerSettings`.
    int requestedSteps = 0;
    /// `requestedSteps` clamped to `kMaxSamplesPerSegment`.
    int steps = 0;
    /// Max |dq| over the joints: the quantity `effectiveStepRad` is derived from.
    double jointSpanRad = 0.0;
    /// -1 when the joints ask for the most samples; otherwise the index of the
    /// enabled external axis that does.
    int axisIndex = -1;
    /// |d axis| of `axisIndex` (0 when the joints drive the count).
    double axisSpan = 0.0;
    /// Configured step of `axisIndex`, in that axis's own unit (0 when joints
    /// drive the count).
    double axisStep = 0.0;
  };
  SamplePlan PlanSamples(const ExtendedConfig& a,
                         const ExtendedConfig& b) const;

  /// Extended configuration at parameter t in [0, 1]; joints and axis values are
  /// interpolated synchronously, each normalised by its own span.
  ExtendedConfig InterpolateExtended(const ExtendedConfig& a,
                                     const ExtendedConfig& b, double t) const;

  bool ExtendedLineCollisionFree(const ExtendedConfig& a,
                                 const ExtendedConfig& b, CollisionMode mode,
                                 PassKind pass) const;

  bool ValidateExtendedPath(const std::vector<ExtendedConfig>& path,
                            CollisionMode mode, PassKind pass) const;

  /// Deterministic bidirectional RRT-Connect in the extended configuration
  /// space. Kept separate from PlanRrtConnect on purpose: the joint-only RRT
  /// must consume exactly the same random stream as in T04-2b, which any extra
  /// axis draw would perturb.
  std::vector<ExtendedConfig> PlanRrtConnectExtended(
      const ExtendedConfig& start, const ExtendedConfig& goal,
      std::uint32_t seed, int* iterations, int maxIterations) const;

  std::vector<ExtendedConfig> ShortcutExtendedPath(
      const std::vector<ExtendedConfig>& path, std::uint32_t seed) const;

  /// Max per-axis absolute difference (joint-space infinity norm). The L3
  /// fallback uses this rather than the Euclidean norm (design 03 §3 item 4):
  /// with ~equal per-axis ranges it makes "step 0.15 rad" mean the same thing
  /// on every axis and keeps the small wrist axis from being drowned out.
  static double JointInfinityNorm(const VecXd& a, const VecXd& b);

  /// True when every configuration sampled along the straight joint-space edge
  /// qA -> qB is collision free at `mode` (sampling step = jointSampleStepRad).
  bool StraightLineCollisionFree(const VecXd& qA, const VecXd& qB,
                                 CollisionMode mode, PassKind pass) const;

  /// Validates every consecutive edge of `path` at `mode` (never skipped).
  bool ValidateJointPath(const std::vector<VecXd>& path, CollisionMode mode,
                         PassKind pass) const;

  /// Deterministic bidirectional RRT-Connect in joint space. Returns the full
  /// path [qStart .. qGoal] on success, or an empty vector when the iteration
  /// budget is exhausted (caller turns that into an explicit failure, never a
  /// fabricated success). `maxIterations` is the budget for THIS attempt
  /// (`rrtMaxIterations` is the per-segment total, see the retry loop in
  /// plan()); `iterations` accumulates the outer-loop iterations actually
  /// performed. Randomness comes only from `seed`; sampling stays inside the
  /// joint limits by construction.
  ///
  /// Both roots must already be known collision free: a colliding endpoint makes
  /// the segment infeasible by construction, and the caller checks that before
  /// spending any budget (design 03 §3 rules 9/10).
  std::vector<VecXd> PlanRrtConnect(const VecXd& qStart, const VecXd& qGoal,
                                    std::uint32_t seed, int* iterations,
                                    int maxIterations) const;

  /// Deterministic shortcut smoothing over an already-valid path: repeatedly
  /// replace a sub-path [i..j] with the direct edge i->j when that edge is
  /// collision free at sampleMode. Removing nodes never increases the Cartesian
  /// polyline length (triangle inequality), so smoothed travel <= unsmoothed.
  std::vector<VecXd> ShortcutPath(const std::vector<VecXd>& path,
                                  std::uint32_t seed) const;

  const Scene& scene_;
  PlannerSettings settings_;
  KinematicChain chain_;
  bool kinematicsSet_ = false;
  CoverageReport report_;
  bool coverageReportSet_ = false;
  std::vector<VecXd> candidateJoints_;
  std::unique_ptr<CollisionChecker> checker_;
  double sensorOffsetMm_ = 0.0;
  /// Mutable because the query path is const but must accumulate counters.
  mutable PlanTiming timing_;
  mutable std::chrono::steady_clock::time_point planningStart_{};
  mutable std::chrono::steady_clock::time_point planningDeadline_{};
  mutable bool planningDeadlineEnabled_ = false;
  mutable StringVec collisionSources_;
  mutable StringVec collisionScope_;
  mutable StringVec collisionUnmodeledEntities_;
  mutable std::string collisionProofStatus_ = "partial";
};

}  // namespace inspect_studio

#endif  // INSPECT_PLANNER_H_
