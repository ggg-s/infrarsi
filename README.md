# InfraRSI v0.7.0

[引擎状态与算子验证](docs/native-verification.md) · [正确性验证与自主修复](docs/correctness.md) · [主动诊断与收益预测](docs/diagnostics.md) · [代码结构与扩展指南](docs/architecture.md) · [实验设计与验收矩阵](docs/framework.md) · [长期设计](design.md)

在指定引擎的临时 Python 包副本上进行流式评测、参数搜索、函数级诊断、Agent 源码修改和留出复测。运行入口为 `python3 -m infrarsi`。单机实验支持恢复和离线复核，可提取跨任务经验。

## 本地运行

使用 Linux 或 macOS、Python 3.9+ 和 Git，允许绑定本机回环端口。以下命令在仓库根目录执行。JSON 配置仅用标准库。YAML 配置可选安装 `python3 -m pip install -e '.[yaml]'`。

```sh
python3 -m infrarsi probe examples/cpu.json
python3 -m infrarsi plan examples/cpu.json
python3 -m infrarsi baseline examples/cpu.json
python3 -m infrarsi optimize examples/cpu.json --out runs/example
python3 -m infrarsi verify runs/example/cpu
python3 -m infrarsi learn runs/example --out runs/experience.json
python3 -m unittest discover -s tests -v
```

指定的输出目录下每个目标使用独立子目录。已有目标目录拒绝覆盖。省略 `--out` 时使用时间戳。若通过验收，可用 `runs/example/cpu/launch.sh` 在本机 30000 端口复现所选版本。脚本依赖本次记录的源码路径、解释器、模型和补丁文件。

CPU 示例使用双词模型、真实 HTTP 流式请求和确定性规则。先搜索输出刷新间隔，再按函数耗时和输入重复率选择纯函数，添加有界缓存。该规则仅面向示例里的无副作用函数。它用于验证闭环和重建流程，性能值不能外推到 GPU 或 NPU。单元测试中的本地 HTTP 模拟器另外验证模型返回 JSON 编辑指令的通路。

## 统计评测和收益驱动的选择

[RTX 4090 D 实测记录](docs/experiments/qwen35-4b-stable.md)展示了 Agent 如何根据首轮数值漂移重新选择执行模式。相对强制 eager，6 对短序列留出测试的有效吞吐增益中位数为 85.25%。测试未覆盖其他模型、引擎、负载或硬件。

[Qwen3.5-4B 示例](examples/qwen35-4b-stable.json)开放调参、调度和 Kernel 三条路径。每次启动测 5 个窗口，3 次独立原版启动用于估计波动。Agent 先选探针，结合请求达标率、调度状态、主机提交和设备事件提出有收益预测的方案。通过开发筛选后再用 6 对交替启动的独立留出测量验证。每对都要超过 3%，另报告配对增益中位数的单侧下界。详见[统计方法、归因限制与配置说明](docs/reliability.md)。

```sh
python3 -m infrarsi plan examples/qwen35-4b-stable.json
python3 -m infrarsi optimize examples/qwen35-4b-stable.json --out runs/stable
python3 -m infrarsi verify runs/stable/vllm-cuda
```

## 实验控制

1. `plan` 离线检查任务、参数空间与试验预算，不启动模型。用 `probe --static` 核对源码，去掉 `--static` 再检查目标解释器、硬件和已注册平台。plan 的 budgeted_code_rounds 计入探针上限、源码命中复测与候选计分，真实引擎默认再预留一次 Kernel 捕获启动，实际还受时间和失败次数影响。
2. `optimize` 默认独立启动原版两次（`aa_repeats` 最少为 2），在每个速率验证开发与留出输出，开发数据兼作原始基线。并发参考模式另外预留一次独立启动，按终验顺序在预热后直接检查留出输出。原版输出不一致时停止，先查看 `calibration.json` 与对应控制试验。波动范围只作诊断。Agent 不接收留出流量或分数。纯 `baseline` 保留快速开发集评测行为。
3. 可通过任务级 `"checks": {"kernel": "checks/compare.py", "scheduler": "checks/policy.py"}` 指定自己的独立测试脚本。路径相对任务文件，用目标解释器启动，当前目录为候选包的父目录。非零退出或超时会拒绝该提案，日志在 `proposal-N/check.log`。未指定脚本时仍有服务级精确输出检查，不能据此断言算子数值等价。
4. 中断后使用同一命令和输出路径并追加 `--resume`。例如 `python3 -m infrarsi optimize examples/cpu.json --out runs/example --resume`。仅适用于同版本新建的受信任目录。会核对任务、运行时、源码内容、检查脚本、经验快照和本地模型文件元数据。权重只检查文件名、大小和修改时间，外部模型 ID 需要自行固定 revision。已登记决策和测量复用，未完成尝试保留且扣费，墙钟期限不会延长。已完成任务只读回既有判定。不要在旧目录中替换模型或放宽验收标准。
5. `verify` 接收单一目标目录，按逐请求记录复算分数与留出判定，核对 SQLite、补丁与报告，不重跑引擎。它依赖可信的原始记录，无法从统计摘要重新验证生成文本。实验进程非零退出时要区分运行失败与没有合格版本，两者分别检查 status.json 和 report.json。
6. `learn` 汇总已完成试验的动作、作用范围、局部变化与整体结论。在新任务中显式指定相对任务文件的 `experience_file` 即可提供历史提示。相同目标与可比架构之间允许跨平台借鉴方向。禁止直接沿用历史补丁、参数和留出样本。只通过整体验收的动作序列获得 validated_sequence 标记。

## SGLang、vLLM 与昇腾

复制 [examples/engines.json](examples/engines.json) 并按目标机调整路径。文件中的 Qwen3.5-4B 模型路径和设备 ID 都是示例。用 `--target` 选择当前节点支持的组合，可重复指定。省略时依次尝试全部目标，任何组合发生执行错误都会返回非零退出码。

单卡 vLLM 的短测配置见 [examples/qwen35-4b.json](examples/qwen35-4b.json)。它使用文本模式、2048 上下文、4 并发和 eager 执行，便于跟踪混合注意力的调用路径。每组只有 4 个请求，仅供打通流程。评估业务性能前应扩大请求规模、使用真实长度分布并复测实际部署的图模式。使用 wheel 时，将 package 改成目标环境下 site-packages/vllm 的绝对路径。

```sh
python3 -m infrarsi probe examples/engines.json --static --target sglang-cuda --target vllm-cuda
python3 -m infrarsi probe examples/engines.json --target sglang-ascend
python3 -m infrarsi baseline examples/engines.json --target vllm-ascend
python3 -m infrarsi optimize examples/engines.json --target vllm-ascend
```

| 配置项 | 说明 |
| --- | --- |
| `model` | 目标机上的绝对模型目录或引擎支持的模型 ID。存在本地 config.json 时提取主要层和分片相关参数 |
| `package` | 指向包含 __init__.py 的实际 Python 包目录。相对路径以任务文件为准。SGLang 例为仓内 python/sglang，vLLM 例为仓内 vllm |
| `addon` | vLLM 昇腾必填 vllm_ascend 包目录。SGLang 昇腾可额外指定 sgl_kernel_npu 包目录 |
| `python` | 目标环境的解释器绝对路径，默认当前解释器。先安装匹配的框架、设备运行时、插件入口和已编译扩展，确保 Python 包可独立复制且依赖可见 |
| `devices` | 物理卡 ID 列表。长度作为单机 TP，分别设置 CUDA_VISIBLE_DEVICES 或 ASCEND_RT_VISIBLE_DEVICES。按同机设备文件锁防止本工具的不同任务抢占 |
| `cache_triton_autotuning` | CUDA 目标可选。设为 true 时对整次任务和导出脚本设置 TRITON_CACHE_AUTOTUNING=1。仅对支持该变量的 Triton 版本生效。适合多次重启的热缓存实验，比较冷启动时请单独隔离各方缓存。启动到健康检查的耗时见 startup.json |
| `warmup_rounds` | 任务级选项。单请求预热后，再按首个配置速率或闭环并发跑指定轮数的开发集，默认 0。并发预热在原生采集和评分前执行，结果单存 warmup-N.json，不计分，不使用留出集 |
| `reference_mode` | 任务级选项。缺少 expected 时默认 serial 逐条冻结原版输出。设为 concurrent 后按各自样本组、首档速率、并发数和 repeat 采集。相同样本多次返回的文本或 token 数不一致会停止。数值受批次影响的模型仍可能在后续复测失败 |
| `parameters` / `search` | 固定启动参数及可调网格。键省略前导双横线。搜索维度需在 parameters 中有起始值。先单维后组合，受 config_trials 限制 |
| `sites` | 优先观察的同步 Python 函数，格式为 包名/文件.py:类名.方法名。原生 trace 还会动态发现函数。手动设目标的 native_profile 为 false 时只在这些函数中插入主机探针，不能做设备归因 |
| `agent` | 默认使用本机已登录的 codex CLI。mode 为 openai 时设置完整的 Chat Completions url、编程模型 model 和 rounds。鉴权可从 INFRARSI_AGENT_KEY 读取。此接口应独立于被测引擎 |

`probe --static` 检查源码符号并展示命令。普通 `probe` 还会在目标解释器检查模块位置、PyTorch、可见设备和 vLLM 平台类型。它不会加载模型。硬件验收需在目标节点运行 baseline 和 optimize。若引擎使用非标准插件覆盖类，请更新 sites，零命中会停止该提案。

## 正确性验证与自主修复

每次候选修改后，控制器按累计改动选择验证。修改参数后逐请求核对原版输出并反序重放，修改调度后还要验证断开请求后的恢复和混合并发，修改 Kernel 后默认采集原版张量并在候选代码上独立回放。任何必要检查失败都不会产生性能得分。真实引擎需支持 /v1/completions 的 return_token_ids 和 logprobs。完整词表验证可通过 checks.model 接入。

开发集检查失败时，编程 Agent 默认可分析并修复一次。它必须从原父版本重新提交完整方案，随后重跑验证。失败明细记录在 proposal-N/failure.json，修复记录在 repair-M 子目录。留出集终验不向 Agent 反馈。详见[验证策略、阈值与运行限制](docs/correctness.md)。

## 调度状态和专用算子验证

通过 check-state 单独验证调度状态。SGLang 检查请求池、缓存写入和释放，vLLM 检查派发集合、预算、共享块引用和释放。昇腾路径额外检查 NPUWorker 或 AscendAttnBackend 派发数据。受支持的 Kernel 回放会同时检查来自原版的张量和独立的 FP64 算式。覆盖入口与使用限制见[引擎验证指南](docs/native-verification.md)。

```sh
python3 -m infrarsi check-state examples/engines.json --target vllm-cuda --out runs/state
python3 -m infrarsi optimize examples/qwen35-4b-source.json --out runs/source
```

[源码实验示例](examples/qwen35-4b-source.json) 固定参数并允许 Agent 提出探索性源码实验。仅通过独立验收的候选可以晋升。查看 [Qwen3.5-4B 在 RTX 4090 D 上的实测](docs/experiments/qwen35-4b-4090d.md)，了解一次局部 Kernel 加速未通过服务吞吐验收的案例。

## 主动诊断

[Qwen3.5-4B 示例](examples/qwen35-4b.json) 和[四种引擎目标](examples/engines.json) 默认启用 `"diagnostics": {"mode": "adaptive", "max_probes": 2}`。每轮先看模型结构、硬件、源码片段和无探针测量。Agent 可直接调参或停止，也可以逐次选择负载和探针，再决定改哪里。

| 探针 | 观测内容 |
| --- | --- |
| runtime | 两套引擎各自的运行数、排队数和缓存指标 |
| scheduler | 临时插桩取得函数调用、主机耗时和队列峰值 |
| timeline | 设备热点占比和跨流事件空档，关闭栈和形状 |
| operators | 采集栈和形状，将设备事件关联到引擎与插件源码 |

查看每轮的 `proposal-N/diagnosis.json` 了解选择依据。用 `forecast.json` 比较端到端预测区间与开发集实测收益。设备耗时占比只能用于估算局部优化空间。详见[诊断协议与结果解释](docs/diagnostics.md)。

## 关联 trace 和引擎源码

timeline 和 operators 诊断进程预热后，通过 `POST /start_profile` 和 `POST /stop_profile` 包围开发集请求。vLLM 传递 `--profiler-config`，vLLM-Ascend 依赖已注册的设备插件。SGLang 通过请求体传递活动和输出目录，SRT 昇腾后端将 GPU 活动映射到 NPU。可用目标的 `profile_activities` 覆盖该列表。昇腾默认等待最多 180 秒供后台生成各卡的 `trace_view.json`，可调 `trace_wait_s`。原生采集失败会记录错误，计分进程不启用 profiler。

也可离线分析单个 Chrome JSON、gzip 文件或含多 rank 文件的目录。先确保配置中的包与采集版本一致。离线分析不执行任何候选。

```sh
python3 -m infrarsi analyze examples/engines.json --target sglang-cuda --trace /data/sglang/ --out runs/sg
python3 -m infrarsi analyze examples/engines.json --target vllm-ascend --trace /data/trace_view.json
```

`analysis.json` 按文件隔离事件 ID。CUDA 优先关联 kernel 和 runtime 的 correlation，再尝试跨端 flow 和 External id。昇腾支持 async_npu、HostToDevice 流及调用栈。解析器在发起操作的线程中查找包含发起时刻的最内层已匹配引擎函数，按包路径、行号和函数名解析 AST。匹配不到的帧保存在 unmatched_frames。launch_site 可能只是外层包装，特别是图回放或源码版本不一致时。唯一同名的 Triton JIT 定义单列为 jit_site。mapped_device_fraction 是定位到引擎调用者或 JIT 的设备耗时占比。设备时间跨流、跨卡求和，主机耗时包含子调用，两者都不能直接当作端到端延迟。

## Coding Agent

真实引擎示例先测一个基线配置。增加 `budget_per_target.config_trials` 可让网格搜索先跑更多组合。每轮 Agent 比较模型结构、设备、SLO、开发集历史、调度函数、热点算子与 shape，在 `config`、`scheduler`、`kernel` 和 `stop` 之间决策。调参限于搜索空间，源码替换限于已观测的调度函数、设备调用者或唯一匹配的 Triton 函数。控制器检查候选能否再次命中，并用无探针进程测量。当前支持 Python 调度、分派和 Triton 函数体，CUDA C++、Ascend C 的编译和专用验证需要外部工具。

```sh
codex login status
python3 -m infrarsi optimize examples/cpu.json --agent codex
```

本机模式调用 `codex exec`，只读访问引擎快照并返回 JSON。若加速卡机器没有编程模型凭据，可将任务的 agent 设为 `{"mode":"exchange","timeout_s":600,"rounds":1}`。将本轮 `proposal-0/request.json` 安全复制到有 Codex 的工作站，执行下列命令。将结果原子移动到原提案目录的 `response.json`。这种模式只提供请求中的源码片段，超时会拒绝该轮。

```sh
python3 -m infrarsi decide request.json --out response.json
```

补采后继续对 proposal-0/decision-1、decision-2 等子目录重复上述步骤，直到 Agent 给出最终决定。

若已配置免交互的 SSH 登录，也可在工作站启动多步转发，自动等候指定轮次的请求、调用本地 Codex 并写回候选。只连接可信的实验机，不把 Codex 凭据复制到工作节点。每轮启动一次，使用新的提案目录。可用 `--port`、`--control-path` 复用现有连接。

```sh
python3 -m infrarsi.relay gpu-lab /experiments/run/vllm-cuda/proposal-0
```

## 如何评测和晋升

1. `dev` 和 `holdout` 各是一组不同的 prompt。tokens 为生成上限。手工提供 expected 时逐条核对精确文本与实际 token 数。省略 expected 时用各目标原版初始配置的贪心输出冻结参考，允许正常 EOS。该模式检验相对原版的一致性。正式任务应替换为业务样本。
2. 使用 `/health` 和 `/v1/completions`，要求 SSE 流、最终 usage.completion_tokens 和 [DONE]。TTFT 按首个非空文本块计，TPOT 按末块与首块间隔除以生成 token 数减一，单 token 记零。每次启动先预热。请求超时按失败计，错误输出拒绝计分。
3. `rates` 默认 [0]，按固定 concurrency 闭环压测。正数列表按固定到达率回放，分母为计划发送窗口。派发延迟超过 max_lag_ms 的样本组无效。短测结果描述所测窗口，持续容量还需要长时间队列稳定性验证。可用 class_slo 按类别覆盖默认 slo，各类都需通过。
4. `objective` 为 goodput_rps 或单一负载下的 p99_ttft_ms。后者内部取负值排名，原始报告保留毫秒。无达标配置时以最差类别达标率继续探索。max_trials 包括诊断、张量采集、命中检查、修复试验和终验，device_hours 按卡数折算本次搜索的墙钟截止时间。任务在阶段边界检查预算。
5. `optimize` 只将开发集改善的版本作为下一轮的父版本。可交替积累参数和源码改动，最终在全新副本上重建。纯调参候选可独立晋升，通过时只导出参数。
6. 在新副本重放完整补丁，用留出集交错复测候选与最佳调参版本。默认 3 对，每对相对改善均需超过 min_gain（默认 0.03），或每对都从未达标变为达标。没有开发集优胜候选时，只按 holdout_pairs 次数验证回退版本。此规则是保守筛选，未估计统计置信区间。没有可用版本时 chosen 为空。

**执行边界**　编程模型会收到限定源码和开发阶段的证据，使用获准处理这些内容的模型地址。源码副本隔离文件修改，候选 Python 代码仍会以运行用户的权限执行。真机运行应使用独立实验容器和最小权限环境。参考输出保存在任务目录，原始引擎仓库由调用者维护。

## 产物

- `report.json`、`history.sqlite` 记录基线、最佳参数、开发结果、逐对终验和耗时。
- `manifest.json`、`task.json` 记录源码版本、包路径、设备和冻结的参考输出。
- 每次测量目录含启动命令、服务日志、请求记录或插桩事件。每次提案目录含证据、编辑指令及补丁或拒绝原因。
- 热点的 `caller_chain` 保留按设备时间占比最大的匹配路径，最多五层，从外到内排列，便于追溯通用包装函数的实际调用者。`comparison.json` 对比补丁前后均出现在摘要中的同名热点、调用次数与平均耗时变化。形状与并发可能改变，最终验收仍按独立无探针请求结果。
- `candidate.patch` 是送交留出复测的差异。仅通过的源码版本生成 `accepted.patch`。补丁以包的父目录为根。多包目标使用统一临时目录，`launch.sh` 会自动重建。没有可行版本时不生成启动脚本。
