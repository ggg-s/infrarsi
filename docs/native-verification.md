# 引擎状态与算子验证

## 单独运行调度检查

```sh
python3 -m infrarsi check-state examples/engines.json --target sglang-cuda --out runs/state
python3 -m infrarsi check-state examples/engines.json --target vllm-ascend --out runs/state
```

先在任务里设置匹配的包、模型、设备和目标解释器。命令只使用开发负载。没有预先给定输出时，先在原版进程冻结参考，再在独立快照上临时插桩。它会检查首个开发速率，关闭服务并输出 state.json。观测会引入同步和记录开销，结果不用于性能打分。

自主诊断选择 scheduler 时也会执行这些检查。改调度代码后，若原始证据来自其他探针，控制器会额外启动一次 state-check，再用原始探针验证源码命中。缺少必要函数、观测不到有效调度、状态异常时拒绝对应检查。失败只向 Agent 反馈阶段、边界与错误摘要。控制器在另一个未插桩的进程执行实际计分。

| 目标 | 检查位置 | 约束 |
| --- | --- | --- |
| vLLM V1 | Scheduler.schedule | 新建与缓存请求集合覆盖调度结果，运行队列、等待队列互斥，抢占请求不可同时执行，Token 总量和并发不超限 |
| vLLM V1 | KVCacheManager.free 与活动块表 | 排除空块后逐组核对块归属、有效引用下限和释放前后的引用变化。共享前缀允许多个请求引用同一块 |
| SGLang SRT | Scheduler.run_batch | 请求与池槽一一对应，检查序列长度、KV 写入冲突、预填充分块长度和普通解码写入地址 |
| SGLang SRT | ReqToTokenPool.free | 释放后请求不持有槽位，槽位只回到空闲列表一次。兼容请求直接保存槽位和通过 kv 保存槽位 |
| vLLM-Ascend | NPUWorker.execute_model | 在 vLLM 检查外，再检查 worker 收到的调度输出、前缀长度和新请求的块号 |
| SGLang Ascend | AscendAttnBackend.init_forward_metadata | 在 SRT 检查外，再检查实际派发时批量、设备与主机序列长度以及请求索引维度 |

目标可用 state_sites 覆盖 [已注册入口](../infrarsi/correctness/state.py)。仅适用于参数和状态语义相同的版本。插件完全替换了调度器、图回放跳过 Python 入口或分离式调度改变了槽位语义时，需为该版本添加适配。峰值按各个观察点独立统计。以 vLLM 的 schedule 为例，profile 中的 peak_counts 在调用前采样，scheduler_state 中的 peaks 在派发后采样。上述检查覆盖观测到的事件，不能证明没有长期泄漏、饥饿或所有并行模式下的竞态。

## 算子回放

沿用[张量差分流程](correctness.md)，独立比较器再对注册入口执行 CPU FP64 参考计算。候选需要同时满足原版逐元素容差和相对参考值的误差约束。容差由任务所有者指定，不能由 Agent 修改。比较器会把命中的 contract 名、误差及张量比较指标写入 tensor.json。

| 入口 | 额外检查 |
| --- | --- |
| vLLM default_unquantized_gemm | 根据实际输入、权重及可选偏置分块计算线性层。仅支持不读取 layer 实例的默认路径 |
| vLLM fused_recurrent_gated_delta_rule_packed_decode | 根据实际 QKV、衰减、更新门和索引计算单步状态与输出，检查填充行、索引冲突、未触达状态行 |
| SGLang RMSNorm.forward_cuda / forward_npu、rms_normalize | 重建受支持的模块字段，核对归一化与残差。权重缺省的入口使用无权重参考 |
| SGLang npu_add_rms_norm_batch_invariant | 分别核对相加后的残差及加权归一化结果 |
| vLLM-Ascend AscendRMSNorm / AscendGemmaRMSNorm.forward_oot | 比较普通 RMSNorm 和 Gemma 的单位权重偏置语义，检查残差和已加载偏置 |

单个顶层函数没有专用参考时仍走 generic 原版张量差分。非注册类方法、依赖分布式通信、复杂量化状态或无法独立构建的算子需显式提供可信的 checks.kernel 脚本。真实激活与参数只在本地实验目录留存。部署与数据保管约束见[正确性说明](correctness.md)。

## 只探索源码

[Qwen3.5-4B 源码实验](../examples/qwen35-4b-source.json) 使用固定服务参数和空搜索空间，设置 agent.source_experiment 为 true。Agent 自行选择诊断探针和源码干预，也可在证据不足时停止。即使预测低于晋升线，也允许开展一次有证据、可否证的开发实验。晋升仍使用独立留出集和原配置比较。开发分数没有提高的候选不会进入留出挑战。此示例的短序列续写负载用于检查闭环，不代表生产吞吐。
