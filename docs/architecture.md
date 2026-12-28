# 代码结构与扩展指南

入口是 `infrarsi.controller.Loop`。它负责创建实验会话、串联阶段和提交报告。模块之间通过目标、候选版本、试验结果和日志交换数据。新增功能时，先找到负责这项决策的模块。

## 一次实验如何流转

```text
CLI → planning → controller
                     ├─ adapters.Target → engines.REGISTRY
                     ├─ journal.session → 冻结任务、恢复与预算
                     ├─ execution.workload → 参考采集与预热
                     ├─ search.baseline → 原版对照与网格搜索
                     ├─ search.optimizer → diagnostics ⇄ agent → candidates
                     ├─ execution.holdout → 干净重建与留出对照
                     └─ experience / execution.export → 经验与启动脚本

所有需要测量的阶段 → execution.trials.TrialExecutor
                     ├─ runner → 设备租约、进程和健康检查
                     ├─ benchmark.client → benchmark.metrics
                     ├─ execution.profiling → 主机探针或 traces
                     └─ journal → 试验记录
```

## 按需求找代码

| 要做的事 | 修改位置 | 需要保留的约束 |
| --- | --- | --- |
| 新增推理引擎或厂商分支 | [engines](../infrarsi/engines/) | 实现启动命令、可调参数、默认调度点、插件包和 profiler 选项，再注册到 REGISTRY |
| 增加硬件环境配置 | [adapters.py](../infrarsi/adapters.py) 与 [preflight.py](../infrarsi/preflight.py) | 实验和导出脚本共享 device_env，目标解释器检查实际可见设备 |
| 调整请求协议或发压 | [benchmark/client.py](../infrarsi/benchmark/client.py) | 保留逐请求记录。计分和离线复核共用 [metrics.py](../infrarsi/benchmark/metrics.py) |
| 新增 trace 格式或关联规则 | [traces](../infrarsi/traces/) | chrome 负责读取，attribution 负责单文件事件关联，sources 负责源码匹配，summary 聚合和对比 |
| 扩展引擎状态验证 | [native](../infrarsi/correctness/native/) 和 [state.py](../infrarsi/correctness/state.py) | 在隔离快照内检查队列、缓存和设备派发边界，缺少实际命中时拒绝检查 |
| 扩展算子验证 | [contracts.py](../infrarsi/correctness/contracts.py) 和 [oracles.py](../infrarsi/correctness/oracles.py) | 绑定受支持入口，序列化可重建的参数，独立比较 FP64 参考 |
| 修改正确性策略 | [correctness](../infrarsi/correctness/) | policy 决定必需检查，gate 负责在线验证，capture、replay、numerical 负责张量差分，logits 负责完整词表比较 |
| 调整自主修复 | [search/repairs.py](../infrarsi/search/repairs.py) | 只接收开发阶段的失败数据，限制修复预算、动作和来源，重验通过后才允许计分 |
| 增加诊断能力 | [analysis](../infrarsi/analysis/) 和 [execution/profiling.py](../infrarsi/execution/profiling.py) | 声明允许的探针与适用后端，独立执行采集。引擎特有的指标和启动项放在各自适配器 |
| 修改诊断流程 | [search/diagnostics.py](../infrarsi/search/diagnostics.py) | 按父版本保存每一步决策、预算和对应的观测。按来源选择命中检查，独立复核收益 |
| 调整 Agent 能看到的证据 | [search/evidence.py](../infrarsi/search/evidence.py) 与 [agent/context.py](../infrarsi/agent/context.py) | 只允许开发流量摘要与可编辑范围。留出样本不得出现在请求中 |
| 更换编程模型 | [agent](../infrarsi/agent/) | protocol 管理提案格式，providers 管理调用方式，搜索器只消费结构化提案 |
| 增加调参策略或候选类型 | [search](../infrarsi/search/) 与 [patches.py](../infrarsi/patches.py) | baseline 选原版配置，optimizer 决定保留哪个父版本，candidates 落地并复查命中 |
| 修改晋升规则 | [evaluation.py](../infrarsi/evaluation.py) | holdout 只组织干净重建和执行顺序，audit 使用同一判定规则 |
| 调整窗口与配对统计 | [benchmark/reliability.py](../infrarsi/benchmark/reliability.py) | 进程内窗口聚合与进程间符号检验分别计算，在线和离线调用相同规则 |
| 调整归因和收益筛选 | [analysis/decision.py](../infrarsi/analysis/decision.py) 与 [traces/windows.py](../infrarsi/traces/windows.py) | 区分各进程的事件覆盖、提交前后空档、调度观测与计分窗口，核对预算和收益条件 |
| 增加跨任务经验 | [experience.py](../infrarsi/experience.py) | 按适用条件筛选，传递可验证的方向，避免携带补丁和留出数据 |

## 候选版本与恢复

[Variant](../infrarsi/execution/variant.py) 同时持有源码根目录、启动参数、相对原版的累计补丁和受影响的函数集合。参数变化时保留补丁，代码变化时保留当前参数。身份由参数和补丁内容计算，临时路径不参与计算。搜索去重、试验记录和干净重建使用同一个身份。

[TrialExecutor](../infrarsi/execution/trials.py) 在启动前登记预算，完成后记账。调用方选择标签、数据划分和是否采集 profile。诊断与无探针计分使用独立进程。审计时只读取记录，无需启动模型。

框架源文件参与恢复指纹。升级后可用 `verify` 复核旧的 v0.3 报告。中断任务要在原代码版本继续，升级后的新实验应选择新输出目录。

## 如何保持边界

[模块边界测试](../tests/test_boundaries.py) 会检查依赖方向，验证新的引擎适配器可独立注册，并检查跨快照的候选身份。新增引擎时应在相应测试中覆盖启动、插件和 profiler 参数。新增评分规则时同时覆盖在线计分与离线复核。新增子包需包含 `__init__.py`，打包配置自动发现 `infrarsi` 下的子包。

```sh
python3 -B -m unittest discover -s tests -p 'test_boundaries.py' -v
python3 -B -m unittest discover -s tests -v
```
