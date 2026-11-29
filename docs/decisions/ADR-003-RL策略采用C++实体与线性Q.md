# ADR-003: RL 策略采用 C++ 实体与线性 Q

- Status: Accepted
- Date: 2026-11-30
- Deciders: 大湾区靓仔（项目总监）、高见远（架构师）、贝洛奇（后端）
- Technical Story: T14 / D6 — RL 策略实体与 CLI `--policy` 注入（design/08 v1.1）

## Context

`PlannerPolicy` 的 `observe/decide/reward` 是冻结的 C++ 纯虚接口；T04 黄金轨迹以 `Trajectory::ToJson()` 的逐字节一致为验收条件。底层算法必须由 C++ 实现，训练侧只能用 numpy。精查还确认 `PlannerContext` 有三个默认占位字段（`visibility` 未赋值、`collisionFree=true`、`budgetMm=-1`），填充真值会改变可插拔策略的观测契约，若依赖检查器还会新增碰撞查询并破坏 `GOLDEN_QUERY_COUNT=1`。

## Decision

1. 新增独立 C++ 类 `RlPolicy`（`RlPolicy.h/.cpp`），实现冻结三方法；不向 PlannerSettings 加字段，不改 13 键 Trajectory JSON。默认权重 `{gain=1, travel=0.01, coverageDelta=0, stepCost=0, bias=0}`、ε=0，评分 `gain/(1+0.01·travel)`、tie-break 复刻 `Planner.cpp:396`，与规则策略逐位一致。
2. `observe()` 用 `BuildPlannerState(ctx)` 组装，语义逐字段等价于 `RuleBasedPolicy::observe`；为避免移动 3043 行黄金代码，规则策略原样保留，由契约测试钉住两者。
3. `Score()` 只读 gains / travel / coverageGap 归一化增量 / stepIndex 派生项，**不读三个死字段**；V-2 本轮完全不动，仅在 Planner.h 加 DEFAULT PLACEHOLDER 注释，并把 V-1/V-2 记入 OPEN-DECISIONS。
4. 训练数据用已预留的 `RlTransitionRecord` 四键容器透出 `transitions.json`；reward 返回值被 planner 丢弃，trace 才是审计数据，停止步不调用 reward（trace 长度 == 站点数）。可选势场 shaping `F=γΦ(s')−Φ(s)`（`Φ=-mean(coverageGap)`）只写 trace/transition，不改 decide。
5. `policies.py` 是唯一工厂：CLI 主路径与工件轴分片路径都调用它；缺省 `rule`。`train_policy.py` 用 numpy 闭式岭最小二乘拟合，无随机初始化、无 torch/gym。
6. `agent.py`（D12）不动：run_plan 仍 7 参数、`additionalProperties=False`。

## Consequences

- 正面：默认路径与现状同类型同参数，golden 四件套与 SHA256 常量无需改动；第二注入点由强制测试防漏。
- 正面：ε>0 由固定 seed 决定，跨进程可复现；训练/推理特征由 `policies.build_features` 单一定义并由契约测试钉住。
- 代价：两个 observe 实现并存，后续修改必须同步测试；默认策略"看起来没变化"是 identity baseline 的目标。
- 代价：V-1/V-2 三个死字段仍是未解决风险，留给独立的契约修订与 golden 重基线。
