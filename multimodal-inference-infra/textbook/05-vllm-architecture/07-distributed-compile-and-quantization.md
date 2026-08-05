# 分布式、编译与量化：保持请求语义，改变执行落点

## 学习目标

- 把 DP frontend 选择的请求数据面与 coordinator 的统计/wave 控制面分开，再接回 TP/PP worker 主线。
- 区分 `torch.compile` 捕获的模型计算、attention custom op、CUDA Graph 与图外 sampling。
- 把量化定位为权重/算子/KV 的后端能力，而非 scheduler 语义。

## 为什么存在

单设备主线回答了“请求如何正确执行”，但大模型常需跨设备容纳权重、并行计算或复制服务实例。编译、graph replay 与量化又会改变设备执行形态。若把这些优化直接画进 scheduler，就会错误地认为它们改变请求状态机；若完全隔离，又无法解释 collective、graph capture 或量化 kernel 为什么影响 latency。

本章仍锁定 vLLM `v0.18.0` / `bcf2be9`，延伸[Task 6 的分布式问题](../04-from-problems-to-vllm/05-multimodal-and-distributed-problems.md)。图中 CUDA compile/graph 仅是版本化示例，不代表 Ascend/CANN 等后端具有同一捕获边界；差异必须在[GPU/NPU 执行栈](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)验证。

## 调用入口

DP frontend client 从 coordinator 发布的 waiting/running counts 中选 `chosen_engine`（内置 LB 评分将 waiting 权重设为 4），然后用 `_send_input(ADD, request, chosen_engine)` 把 `EngineCoreRequest` **直接**送到对应 Engine Core。`DPCoordinator` 不代理 request/output；它收集各 Core queue counts、向 frontend 发布 counts/wave，接收 frontend `FIRST_REQ` 信号，并向 Core 广播 `START_DP_WAVE`。

每个 Engine Core 绑定的 worker rank 数为 `TP×PP`，这一分布式分支使用 `MultiprocExecutor` 的 collective RPC。TP 在层内切分权重/计算并 collective，PP 在 stage 间传 activation，末 stage/output rank 才形成输出。

设备模型加载时，compile config 决定哪些子图交给 `torch.compile`；attention 被包装为 custom op，形成图边界并保留 vLLM 自己选择 attention backend 的控制。运行时可根据 batch descriptor 和捕获能力选择 FULL、PIECEWISE 或 NONE 的 CUDA Graph 路径，不能只凭配置名断言每次请求都 replay full graph。

## 关键对象

| 机制 | 复制/切分什么 | 主要通信/边界 | 不改变什么 |
| --- | --- | --- | --- |
| DP data plane | 完整模型与 Engine Core replica | frontend 按 published counts 选 Core 并直发 ADD/直收 output | 单 request 的 token/KV 状态机 |
| DP control plane | 不复制请求 payload | coordinator 统计、wave、`FIRST_REQ`/`START_DP_WAVE` | 不代理 EngineCoreRequest |
| TP | 每层权重与张量 | rank 内 collective | HTTP/stream schema |
| PP | 连续层/stage | stage activation 传递 | frontend RequestOutput |
| Executor | worker 调用 | collective RPC/future | scheduler token budget 决策 |
| `torch.compile` | model compute graph | graph breaks/custom ops | Core admission 与 cache ownership |
| CUDA Graph | 可捕获 device launch 序列 | batch descriptor/shape 限制 | 模型数学语义 |
| Quantization | 权重、算子，部分方案含 KV cache | 格式兼容与后端 kernel | 请求 lifecycle |

量化支持是 `(model architecture, quant format, dtype, device backend, kernel)` 的组合属性。文档列出某方法不表示 canonical VLM 的所有层、视觉 encoder、KV cache 与目标设备都已验证。

## 执行时序

1. coordinator 将各 Core waiting/running counts 发布给 frontend；frontend 评分并选出 `chosen_engine`。
2. frontend 直接向该 Engine Core 发 `ADD(R)`，并绑定 request→engine 以便 abort；需启 wave 时另向 coordinator 发 `FIRST_REQ`。
3. Core 产生 `SchedulerOutput`，Executor 向该 replica 的 TP×PP worker ranks 发起执行。
4. PP 首 stage 准备 input embedding；每个 stage 内 TP ranks 执行分片与 collective，activation 传到下一 stage，末 stage/output rank 返回 `ModelRunnerOutput`。
5. Core 直接向 frontend 回 output；coordinator 只继续收统计/维护 wave。
6. model forward 内，`torch.compile` 捕获可编译区域，attention custom op 是显式边界；runtime 按 batch descriptor 选 graph replay 或 fallback。
7. 量化只改加载表示与 kernels；Core 对 `y1,y2,y3` 的 append/stop/stream 顺序不变。

## 状态变化

DP 把全局请求集合分散到多个 Core，但一个 request 的权威状态只属于 frontend 选中的 replica；coordinator 只持聚合 counts/wave 控制状态。不能把另一 DP rank 的 free KV blocks 当成本 rank 容量。TP/PP ranks 保存同一 request 的 rank-local model/cache state，必须按 collective/stage 顺序共同推进。

compile/graph 状态另有生命周期：首次遇到 shape/batch descriptor 可能编译或选择已捕获图，之后 replay；不兼容的 shape、动态行为或 backend 能力会降级到其他 mode。它不会把 Core `Request` 从 WAITING 改为 RUNNING，也不会替代 block allocation。

## 输出与观测

除 TTFT/ITL/吞吐外，分布式实验应记录每 rank model/communication 时间、PP bubble、collective timeout、DP queue/KV usage；compile/graph 应记录 compile warm-up、graph mode/hit/fallback 与 shape；量化应记录权重格式、KV dtype、backend/kernel、精度基线与显存。

所有性能与数值结论状态为 `Hardware Required`。只看到总体吞吐变化不能把因果归给 TP、graph 或量化；同一实验还可能改变 batch、KV capacity、warm-up 和请求路由。

## 图解

```mermaid
flowchart LR
    %% pinned: vLLM v0.18.0, commit bcf2be9
    API[DP frontend client<br/>chooses from published counts]
    DPC[DP coordinator<br/>stats + wave control only]
    API -->|ZMQ ADD request<br/>solid data plane| C0[Engine Core DP rank 0]
    API -->|ZMQ ADD request<br/>solid data plane| C1[Engine Core DP rank 1]
    C0 -->|ZMQ output<br/>solid data plane| API
    C1 -->|ZMQ output<br/>solid data plane| API
    C0 -.queue counts.-> DPC
    C1 -.queue counts.-> DPC
    DPC -.published counts and wave.-> API
    API -.FIRST_REQ.-> DPC
    DPC -.START_DP_WAVE.-> C0
    DPC -.START_DP_WAVE.-> C1
    C0 --> E0[Executor]
    E0 --> S00[PP stage 0<br/>TP rank 0]
    E0 --> S01[PP stage 0<br/>TP rank 1]
    S00 <-->|TP collective| S01
    S00 -->|activation| S10[PP stage 1<br/>TP rank 0]
    S01 -->|activation| S11[PP stage 1<br/>TP rank 1]
    S10 <-->|TP collective| S11
    S10 --> OUT[output rank<br/>logits + sample]
    OUT --> C0
    click C0 "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/docs/design/arch_overview.md" "v0.18.0 architecture overview"
    click API "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/core_client.py" "v0.18.0 DP frontend direct send"
    click DPC "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/coordinator.py" "v0.18.0 DP coordinator control plane"
    click E0 "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/executor/multiproc_executor.py" "v0.18.0 multiprocessing executor"
```

```mermaid
sequenceDiagram
    %% pinned: vLLM v0.18.0, commit bcf2be9
    participant C as Engine Core
    participant X as Executor
    participant R as Worker ranks
    participant TC as torch.compile graph
    participant AT as Attention custom op
    participant CG as CUDA Graph runtime
    participant S as Sampler outside graph
    C->>X: execute_model(SchedulerOutput)
    X->>R: collective RPC
    R->>CG: select FULL / PIECEWISE / NONE by descriptor
    CG->>TC: replay or execute compiled model regions
    TC->>AT: dispatch selected attention backend
    AT-->>TC: attention output
    TC-->>R: final hidden states
    C->>X: sample_tokens
    X->>S: lm-head/logits and sampling path
    S-->>C: ModelRunnerOutput
```

第一图的实线数据面依据锁定 [`core_client.py::DPLBAsyncMPClient`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/core_client.py)，点线控制面依据 [`coordinator.py::DPCoordinator`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/coordinator.py)；TP/PP 分支依据 `multiproc_executor.py`。第二图依据同提交的 [`torch.compile` design](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/docs/design/torch_compile.md) 与 [CUDA Graphs design](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/docs/design/cuda_graphs.md)。

## 源码入口

- `vllm/v1/engine/core_client.py::DPAsyncMPClient.add_request_async, DPLBAsyncMPClient.get_core_engine_for_request`
- `vllm/v1/engine/coordinator.py::DPCoordinator`：queue stats、published counts、wave 控制
- `docs/design/arch_overview.md`：进程数与 Engine Core/worker 边界
- `vllm/v1/executor/multiproc_executor.py`：collective RPC/worker 调用
- `vllm/v1/worker/gpu_model_runner.py`：默认 CUDA runner 与 compile/graph 落点
- 官方 Parallelism、`torch.compile`、CUDA Graph 与 Quantization 文档入口见[来源登记表](../../reference/source-registry.md)。

## 实验

状态：`Hardware Required`。[backend probe](../../labs/backend_probe/probe.py)只记录 NVIDIA/Ascend 设备可见性、已发现的框架/部分运行时版本、设备产品名、validation state 与脱敏 notes；它不探测 DP/TP/PP 拓扑、compile/graph mode 或 quantization capability。仍需用[Task 6 分布式问题表](../04-from-problems-to-vllm/05-multimodal-and-distributed-problems.md)为 TP/PP/DP 列出应采集指标，并在目标设备分别验证 collective、compile、graph 与 quantization，不能从 probe 的 `available=true` 推导这些能力或性能。

## 常见误区

- DP ranks 共享一个 KV block pool；每个 Engine Core 管自己的请求与容量。
- DP coordinator 代理 frontend→Core 的 `EngineCoreRequest`；frontend 从 published counts 选定 Core 后直发，coordinator 只负责 stats/wave/FIRST_REQ 控制面。
- TP 只是启动更多独立副本；TP 切分层内计算并引入 collective。
- `torch.compile` 包含 scheduler、HTTP 与 sampler；锁定边界主要是模型计算图。
- 开启 CUDA Graph 后每个 batch 都 full replay；runtime 仍受 descriptor、模式和后端兼容性限制。
- 量化只影响权重文件大小；它也受 kernel/backend/dtype 支持影响，且可能影响精度与 KV 配置。
- CUDA 路径的结论自动适用于 NPU；必须逐层重验。

## 参考资料

- vLLM v0.18.0 Architecture Overview、Parallelism、`torch.compile`、CUDA Graph 与 Quantization 入口见[来源登记表](../../reference/source-registry.md)。
- 动机回看[多模态与分布式问题](../04-from-problems-to-vllm/05-multimodal-and-distributed-problems.md)；平台事实前看[GPU/NPU 执行栈](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)。
