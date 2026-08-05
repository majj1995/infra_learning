# 分布式、编译与量化：保持请求语义，改变执行落点

## 学习目标

- 把 DP、TP、PP 的进程/通信边界接回单请求 Engine Core→Executor→Worker 主线。
- 区分 `torch.compile` 捕获的模型计算、attention custom op、CUDA Graph 与图外 sampling。
- 把量化定位为权重/算子/KV 的后端能力，而非 scheduler 语义。

## 为什么存在

单设备主线回答了“请求如何正确执行”，但大模型常需跨设备容纳权重、并行计算或复制服务实例。编译、graph replay 与量化又会改变设备执行形态。若把这些优化直接画进 scheduler，就会错误地认为它们改变请求状态机；若完全隔离，又无法解释 collective、graph capture 或量化 kernel 为什么影响 latency。

本章仍锁定 vLLM `v0.18.0` / `bcf2be9`，延伸[Task 6 的分布式问题](../04-from-problems-to-vllm/05-multimodal-and-distributed-problems.md)。图中 CUDA compile/graph 仅是版本化示例，不代表 Ascend/CANN 等后端具有同一捕获边界；差异必须在[GPU/NPU 执行栈](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)验证。

## 调用入口

API server 仍把 `EngineCoreRequest` 送往某个 DP rank 对应的 Engine Core；DP>1 时 coordinator 参与路由/协调。每个 Engine Core 绑定的 worker 数为 `TP×PP`，Executor 用 collective RPC 调用所有相关 workers。TP 在一层内部切分权重/计算并 collective，PP 在 stage 间传递 activation，末 stage/output rank 才形成 logits 与采样输出。

设备模型加载时，compile config 决定哪些子图交给 `torch.compile`；attention 被包装为 custom op，形成图边界并保留 vLLM 自己选择 attention backend 的控制。运行时可根据 batch descriptor 和捕获能力选择 FULL、PIECEWISE 或 NONE 的 CUDA Graph 路径，不能只凭配置名断言每次请求都 replay full graph。

## 关键对象

| 机制 | 复制/切分什么 | 主要通信/边界 | 不改变什么 |
| --- | --- | --- | --- |
| DP | 完整模型与 Engine Core replica | 请求路由、跨 replica 协调 | 单 request 的 token/KV 状态机 |
| TP | 每层权重与张量 | rank 内 collective | HTTP/stream schema |
| PP | 连续层/stage | stage activation 传递 | frontend RequestOutput |
| Executor | worker 调用 | collective RPC/future | scheduler token budget 决策 |
| `torch.compile` | model compute graph | graph breaks/custom ops | Core admission 与 cache ownership |
| CUDA Graph | 可捕获 device launch 序列 | batch descriptor/shape 限制 | 模型数学语义 |
| Quantization | 权重、算子，部分方案含 KV cache | 格式兼容与后端 kernel | 请求 lifecycle |

量化支持是 `(model architecture, quant format, dtype, device backend, kernel)` 的组合属性。文档列出某方法不表示 canonical VLM 的所有层、视觉 encoder、KV cache 与目标设备都已验证。

## 执行时序

1. frontend 把 `R` 路由到一个 DP replica 的 Engine Core；该 Core 独立维护 `R` 的 scheduler/KV 状态。
2. Core 产生一次 `SchedulerOutput`，Executor 向该 replica 的 TP×PP workers 发起执行。
3. PP 首 stage 准备 input embedding；每个 stage 内的 TP ranks 执行分片层与必要 collective，activation 依次传到下一 stage。
4. 末 stage 得到 final hidden states；lm-head/logits 与 sampling 按 output-rank 路径返回 `ModelRunnerOutput`，再回到该 Engine Core。
5. model forward 内，`torch.compile` 捕获 ids/positions、权重/缓冲区到 final hidden states 的可编译计算；attention custom op 是显式边界。
6. runtime 根据实际 batch descriptor 选择 graph replay 或 eager/compiled fallback；lm-head 投影与 sampler 位于锁定文档描述的 graph 外边界。
7. 量化只改变加载的表示与命中的 kernels；Core 对 `y1,y2,y3` 的 append/stop/stream 顺序不变。

## 状态变化

DP 把全局请求集合分散到多个 Core，但一个 request 的权威状态只属于选中的 replica；不能把另一 DP rank 的 free KV blocks 当成本 rank 容量。TP/PP ranks 保存同一 request 的 rank-local model/cache state，必须按 collective/stage 顺序共同推进。

compile/graph 状态另有生命周期：首次遇到 shape/batch descriptor 可能编译或选择已捕获图，之后 replay；不兼容的 shape、动态行为或 backend 能力会降级到其他 mode。它不会把 Core `Request` 从 WAITING 改为 RUNNING，也不会替代 block allocation。

## 输出与观测

除 TTFT/ITL/吞吐外，分布式实验应记录每 rank model/communication 时间、PP bubble、collective timeout、DP queue/KV usage；compile/graph 应记录 compile warm-up、graph mode/hit/fallback 与 shape；量化应记录权重格式、KV dtype、backend/kernel、精度基线与显存。

所有性能与数值结论状态为 `Hardware Required`。只看到总体吞吐变化不能把因果归给 TP、graph 或量化；同一实验还可能改变 batch、KV capacity、warm-up 和请求路由。

## 图解

```mermaid
flowchart LR
    %% pinned: vLLM v0.18.0, commit bcf2be9
    API[API server(s)] --> DPC[optional DP coordinator]
    DPC --> C0[Engine Core DP rank 0]
    DPC --> C1[Engine Core DP rank 1]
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

第一图直接依据锁定 [Architecture Overview](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/docs/design/arch_overview.md) 与 [`multiproc_executor.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/executor/multiproc_executor.py)；第二图依据同提交的 [`torch.compile` design](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/docs/design/torch_compile.md) 与 [CUDA Graphs design](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/docs/design/cuda_graphs.md)。入口统一登记在[来源表](../../reference/source-registry.md)。

## 源码入口

- `docs/design/arch_overview.md`：进程数、DP coordinator、Engine Core/worker 边界
- `vllm/v1/executor/multiproc_executor.py`：collective RPC/worker 调用
- `vllm/v1/worker/gpu_model_runner.py`：默认 CUDA runner 与 compile/graph 落点
- 官方 Parallelism、`torch.compile`、CUDA Graph 与 Quantization 文档入口见[来源登记表](../../reference/source-registry.md)。

## 实验

状态：`Hardware Required`。先用[调度模拟器](../../labs/scheduling_simulator/simulator.py)分别运行两组请求，手工把它们解释为两个 DP replica，验证“各自 KV capacity、各自 queue”而不是共享池；再用[Task 6 分布式问题表](../04-from-problems-to-vllm/05-multimodal-and-distributed-problems.md)为 TP/PP/DP 各写出一个应采集的通信指标。模拟器不实现 collective、compile、graph 或 quantization，不能产出这些机制的性能结论。

## 常见误区

- DP ranks 共享一个 KV block pool；每个 Engine Core 管自己的请求与容量。
- TP 只是启动更多独立副本；TP 切分层内计算并引入 collective。
- `torch.compile` 包含 scheduler、HTTP 与 sampler；锁定边界主要是模型计算图。
- 开启 CUDA Graph 后每个 batch 都 full replay；runtime 仍受 descriptor、模式和后端兼容性限制。
- 量化只影响权重文件大小；它也受 kernel/backend/dtype 支持影响，且可能影响精度与 KV 配置。
- CUDA 路径的结论自动适用于 NPU；必须逐层重验。

## 参考资料

- vLLM v0.18.0 Architecture Overview、Parallelism、`torch.compile`、CUDA Graph 与 Quantization 入口见[来源登记表](../../reference/source-registry.md)。
- 动机回看[多模态与分布式问题](../04-from-problems-to-vllm/05-multimodal-and-distributed-problems.md)；平台事实前看[GPU/NPU 执行栈](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)。
