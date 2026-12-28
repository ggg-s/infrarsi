# 正确性验证与自主修复

InfraRSI 使用原始引擎的输出作回归参照。任务提供 expected 时按指定文本与生成长度比较。验证只对覆盖到的输入、设备和运行模式提供证据，原版自身的质量仍需业务评测确认。

## 自动策略

| 变更 | 控制器要求 |
| --- | --- |
| 网格或 Agent 参数 | 逐请求比对原版输出和生成长度，反序串行重放。真实引擎另查生成 Token ID、停止原因、逐词概率及候选集合 |
| 调度代码 | 增加命中复测，在首段输出后断开连接，随后反序重放并混合发送重复请求，检查跨请求污染和恢复能力 |
| Kernel 或设备分派 | 增加命中复测、实际输入捕获和张量差分，或执行任务所有者指定的独立 Kernel 测试 |
| 累计候选 | 继承已修改的类型。即使本轮只改参数，父版本曾改过的调度和 Kernel 也要过检 |

Agent 只能提交规定的参数或函数体改动。调度与 Kernel 同时命中的位置须按 Kernel 提交，控制器追加调度验证。额外流量放在性能计时窗口结束后，全部过检才算分。任何请求失败、缺失、输出不一致或缺少必需观测都使该次测量无分。原版控制组不可靠时停止搜索。最终从干净快照重建获胜补丁，在封存负载上交错复测，留出结果不会触发修复。

调度检查结合 HTTP 服务行为与[引擎内状态检查](native-verification.md)。断开流并不能证明设备端已经取消，也不能证明所有 KV 块都已回收。需要进一步检查抢占、长时公平性和特定后端状态时，配置 `checks.scheduler` 运行引擎专用检查。

## 配置

```json
{
  "correctness": {
    "repairs": 1,
    "top_k": 5,
    "min_overlap": 0.8,
    "logprob_atol": 0.05,
    "kernel_mode": "replay",
    "samples": 2,
    "atol": 0.001,
    "rtol": 0.001,
    "max_kl": 0.0001
  }
}
```

上面是初始策略值。应以目标算子、dtype、模型和原版重复测量校准。在线策略在 SGLang 和 vLLM 的 CUDA、Ascend 目标上均请求非流式 /v1/completions，使用 temperature=0、return_token_ids=true 和 logprobs。原始返回记录按开发与留出分开冻结在本地 SQLite。比较生成 ID 序列、结束原因、生成词和交集词的对数概率绝对差。集合重合度为交集大小除以两集合大小的较大值。候选词使用协议返回的字符串，可能存在解码合并。版本未提供必要字段时拒绝计分。CPU 双词示例只走文本和请求序列检查。

### Kernel 回放

1. 在原版快照的同步 Python 函数入口安装临时包装器，只在预热后打开采集。直接编辑顶层函数时优先捕获该函数，部分 RMSNorm 方法支持模块状态重建。Triton JIT 修改尝试使用观测到的唯一发起函数。可在目标配置的 `replay_sites` 里用“编辑位置到包装函数位置”的映射指定入口。
2. 每个入口最多保留 samples 次真实调用的参数、结果和执行后参数状态。每次新候选重新采集，额外消耗一次启动。未命中、序列化失败、回放缺少运行时上下文时拒绝该候选。
3. 候选在目标解释器中加载独立输入并执行。CUDA 使用 torch.cuda，Ascend 加载 torch_npu 并使用 torch.npu 同步。另起比较进程在 CPU 上读取原版与候选的输出和状态，使用 PyTorch 的 weights_only 加载。比较嵌套结构、shape、dtype、stride、有限值和整数精确性。原版未变的输入须保持完全一致，浮点结果逐元素满足 `abs(actual - reference) <= atol + rtol * abs(reference)`。
4. 回放适用于可独立调用、参数可安全序列化的顶层函数。默认采样不保证覆盖所有 shape、所有 rank、图回放和分布式状态。对依赖完整服务上下文的类方法、设备原生代码或多卡集体通信，配置 `"kernel_mode": "script"` 并指定可信的 `checks.kernel`。脚本模式由任务所有者显式选择，框架不会因自动回放失败而切换。建议在该脚本中比较高精度参考、原版与优化版，并覆盖边界 shape。

### 独立检查与完整 logits

`checks` 的文件路径相对于任务文件，只有任务所有者可设置。脚本使用目标 Python，在快照根目录执行，环境提供 INFRARSI_MODEL、INFRARSI_ENGINE、INFRARSI_BACKEND 与 JSON 格式的 INFRARSI_PARAMS。非零退出或超时拒绝候选。

- `checks.scheduler` 与 `checks.kernel` 对对应源码改动执行。默认 replay 模式下自定义 Kernel 脚本是额外检查。
- 可选的 `checks.model` 为配置和代码候选提供全词表检查。脚本应用固定的开发用例和相同前缀生成浮点 Tensor，末维为词表，使用 `torch.save(logits, os.environ["INFRARSI_LOGITS"])` 写出。框架以原版输出为基准，检查所有位置的 Top-1 不变，最大 KL(reference || candidate) 不超过 max_kl。仅有服务接口的任务默认只验证返回的 Top-K。

## 修复、恢复与审计

每轮默认最多修复一次，可配置 0 到 3 次。离线演示策略不调用编程模型修复。控制器给 Agent 发送失败的开发集阶段、差异位置、误差和失败方案。Agent 需解释 root_cause，并基于未修改的父快照提交完整替代方案。修复必须保留动作类型和来源探针。预算不够完整重验时不再尝试。网格、原版基线和留出终验均不参与修复。

每次失败保存在 `proposal-N/failure.json` 或对应的 `repair-M/` 下。查看 `resolution.json` 确认最后采用的尝试，查看 `NNN-candidate/verification.json` 核对生效策略。Kernel 另有 `NNN-capture/tensors/`、`tensor.json` 和 `tensor.log`。exchange 模式的 relay 可继续处理 repair-M 请求。恢复复用已登记的决策和试验。verify 复核记录、计分和终验，不重跑模型。

原始张量、模型概率与任务文本可能包含敏感数据，保留在本地实验目录。临时快照和子进程用于分离执行，不提供操作系统安全沙箱。运行不受信任的候选应使用独立低权限容器或虚拟机，限制宿主文件系统、凭据和网络访问。不要加载来源不明的实验产物。
