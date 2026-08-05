# vLLM V1 进程与组件：先固定一条请求主线

## 学习目标

- 用 vLLM `v0.18.0` / `bcf2be9` 的实际进程边界解释一次在线请求，而不是背组件名。
- 分清 canonical `DP=TP=PP=1` 的 `uni` 直调路径与 `world_size_across_dp=TP×PP×DP>1` 触发的默认分布式 backend 选择。
- 固定后续七章共同追踪的 canonical request、版本分支与验证边界。

## 为什么存在

[Task 6 的服务需求](../04-from-problems-to-vllm/01-serving-requirements.md)已经说明：原生 generation loop 没有 arrival、admission、全局预算、回收和流式服务边界。V1 把 frontend 与 Engine Core 分成进程，再由 Executor 选择设备执行形式。但“有 Executor”不等于“必有独立 worker 进程”：在本章主线的 `DP=TP=PP=1` 且未显式设 backend 时，`ParallelConfig` 将 `distributed_executor_backend` 定为 `"uni"`。

canonical request `R` 是 `POST /v1/chat/completions` 的单图 VLM 请求：`stream=true`、最多生成 `y1,y2,y3`，不启用 LoRA、spec decode 或外部 KV/encoder connector。令 decoder prompt 长度为 `P`、视觉 embedding 数为 `V`、KV block size 为 `B`。这些只是源码追踪符号，不是一次硬件测量。

后端前向含义：V1 core 的请求/调度语义可被不同设备后端复用，但 worker、model runner、attention/collective、compile/graph 都是平台落点；[GPU/NPU 执行栈](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)必须逐层验证，不能由本章 CUDA 路径推出 NPU 实现。

## 调用入口

FastAPI route `create_chat_completion()` 取出 `OpenAIServingChat`，后者 render chat、构造 sampling params，并调用 `AsyncLLM.generate()`。`AsyncLLM._add_request()` 同时登记 frontend `OutputProcessor` 状态并把 `EngineCoreRequest` 经 ZMQ 送入独立 `EngineCoreProc`。

默认 canonical 分支是 `EngineCoreProc` 内的 `EngineCore → UniProcExecutor → WorkerWrapperBase → GPUWorker → GPUModelRunner`；`UniProcExecutor._init_executor()` 在当前 Core 进程中直接实例化 wrapper，`collective_rpc()` 仅复用 Executor 接口名，实际是 `run_method(self.driver_worker, ...)` 的同进程调用。

当 backend 未显式设置且 `world_size_across_dp>1` 时，`ParallelConfig` 就进入分布式 backend 选择；该值等于 `TP×PP×DP`，所以纯 `DP>1,TP=PP=1` 也会进入此分支，不能只看 `world_size=TP×PP`。选择初值为 `mp`；TPU + XLA SPMD 可改为 `uni`，`data_parallel_backend="ray"` 或 Ray placement group 可改为 `ray`，CUDA 多节点保持 `mp`。显式 `uni/mp/ray/external_launcher` 或自定义 Executor class 绕过这个默认选择，实际进程边界服从所选 backend。

## 关键对象

| 对象 | 所属位置 | 本请求中保存什么 | 不负责什么 |
| --- | --- | --- | --- |
| `ProcessorInputs` / `EngineCoreRequest` | API server 进程 | token ids、MM feature/hash/position、params、arrival | 不保存 GPU KV tensor |
| frontend `RequestState` / collector | API server 进程 | detokenizer、输出 offset、queue、统计 | 不做设备 forward |
| `Request` | Engine Core 进程 | 生命周期、token 进度、block hashes、停止状态 | 不保存真实 encoder/KV tensor |
| `SchedulerOutput` | Core 内 Executor→Runner 数据；`mp` 时跨进程 | scheduled token 数、block ids、encoder input ids、freed ids | 不是模型输出 |
| `InputBatch` / `MultiGroupBlockTable` | `uni` 时 Core 进程的 runner；`mp` 时 worker 进程 | 持久化请求行、token/position、物理 block ids | 不决定全局 admission |
| model / sampler | 与 Runner 同一设备执行域 | `torch.nn.Module`、权重、forward 与采样 | 不做 HTTP/SSE |
| `EngineCoreOutput` / `RequestOutput` | Core / frontend | token ids、finish reason；随后是增量文本 | 不等于完整 HTTP response schema |

部署容量上 API server 数为 `A`、Engine Core 数为 `DP`。但 worker **进程**数取决于最终 backend：canonical `uni` 是 0 个额外 worker 进程，设备由 Core 进程内的 `GPUWorker` 对象控制；选中 `mp` 时才建 worker rank 进程，Ray/external/custom backend 各自定义调度边界。DP>1 还有 coordinator，但它是控制面，不代理请求数据。

## 执行时序

1. API server 验证请求并把图像/消息 render 为 `ProcessorInputs`。
2. frontend 建立 per-request collector 与 detokenizer 状态，ZMQ 发送 `EngineCoreRequest`。
3. `EngineCoreProc` 建 `Request(R)`，进入 WAITING；scheduler 决定本轮 token/encoder/KV 工作。
4. canonical `uni` 中，Core 直调 `UniProcExecutor`、wrapper、`GPUWorker` 和 runner；runner 更新 persistent batch、准备输入、运行 encoder/decoder 和 sampler。
5. `ModelRunnerOutput` 在同进程调用链返回 Core；若是 `mp`，对应步骤才经 worker RPC 返回 output rank 结果。
6. Core 更新请求/释放状态，ZMQ 发出 `EngineCoreOutput`；frontend 增量 detokenize 并以 SSE 发 chunk。未完成则回到第 3 步。

## 状态变化

`R` 在三个所有权域有不同表示：frontend `RequestState` 从 registered 到 finished；core `Request` 在 waiting/running/finished 状态中转移；runner persistent row 在 new request data 到达后建立，在 Core 的 `finished_req_ids` 到达后移除。这三者靠 request id 与顺序对应，不是共享 Python 对象；在 `uni` 中后两者虽同进程，所有权仍分开。

正常结束时 Core 释放 KV/encoder 引用，frontend 根据 `EngineCoreOutput.finish_reason` 删除 frontend state。`finished_req_ids` 只是 Core→Runner 的行清理信号，不是 frontend 清理消息。客户端取消则 `generate()` 发 abort。`uni` 下 runner/model fatal error 从同一 Core 进程的 future/调用链传播；`mp` 下才多一层 worker/RPC 故障边界。

## 输出与观测

本章可观测边界是：frontend arrival/queue、core running/waiting/KV usage、runner forward、frontend first token/ITL/E2E。指标定义复用 [Task 3 指标规范](../../reference/metrics.md)。同一个 E2E 尖峰可能来自媒体处理、core 排队、设备执行或输出事件循环；进程图用于先归属，再做根因判断。

## 图解

```mermaid
flowchart LR
    %% pinned: vLLM v0.18.0, commit bcf2be9
    C[HTTP client] -->|POST chat stream| API[API server process<br/>render + InputProcessor + OutputProcessor]
    API -->|ZMQ EngineCoreRequest| EC
    subgraph EC[EngineCoreProc process<br/>canonical world size 1]
        CORE[EngineCore<br/>Scheduler + KV and Encoder managers]
        UNI[UniProcExecutor<br/>direct run_method]
        WW[WorkerWrapperBase + GPUWorker]
        MR[GPUModelRunner + model + sampler]
        CORE -->|direct call with SchedulerOutput| UNI
        UNI --> WW --> MR
        MR -->|direct return ModelRunnerOutput| CORE
    end
    EC -->|ZMQ EngineCoreOutput| API
    API -->|RequestOutput to SSE| C
    CORE -.backend unset and world size across DP above 1.-> SEL[default distributed backend selection]
    SEL -.default or CUDA multinode.-> MP[MultiprocExecutor]
    SEL -.DP backend ray or Ray placement group.-> RAY[RayDistributedExecutor]
    SEL -.TPU with XLA SPMD.-> UNI
    CORE -.explicit backend bypasses default selector.-> EXP[uni / mp / ray / external / custom]
    EXP -.uni.-> UNI
    EXP -.mp.-> MP
    EXP -.ray / external / custom.-> OTHER[backend-specific executor boundary]
    MP -.collective RPC.-> WP[worker rank processes<br/>GPUWorker + runner]
    RAY -.Ray orchestration.-> WP
    click API "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/async_llm.py" "v0.18.0 AsyncLLM source"
    click CORE "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/core.py" "v0.18.0 Engine Core source"
    click UNI "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/executor/uniproc_executor.py" "v0.18.0 UniProcExecutor source"
    click MR "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/worker/gpu_model_runner.py" "v0.18.0 default GPUModelRunner source"
```

```mermaid
sequenceDiagram
    %% pinned: vLLM v0.18.0, commit bcf2be9
    participant C as Client
    participant A as API server process
    participant E as EngineCoreProc
    participant U as UniProcExecutor/WorkerWrapper
    participant G as GPUWorker/Runner
    C->>A: chat request R with image
    A->>A: render + register output state
    A->>E: ZMQ EngineCoreRequest
    E->>E: admit + schedule + allocate
    E->>U: direct execute_model call
    U->>G: direct WorkerWrapper method
    G->>G: prepare + encoder/decoder + sample y1
    G-->>U: ModelRunnerOutput
    U-->>E: direct return
    E-->>A: ZMQ EngineCoreOutput(y1)
    A-->>C: detokenized SSE data chunk
    Note over E,G: E/U/G are objects in the same process on canonical uni
    Note over E,G: y2/y3 repeat schedule-execute-output
    A-->>C: finish chunk then DONE
```

两图的直接依据是锁定提交的 [`ParallelConfig`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/config/parallel.py)、[`Executor.get_class`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/executor/abstract.py)、[`UniProcExecutor`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/executor/uniproc_executor.py)、[`MultiprocExecutor`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/executor/multiproc_executor.py) 与 [`EngineCore`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/core.py)。实线是 canonical 数据路径，点线是 `world_size_across_dp` 默认选择或显式 backend 分支；统一登记在[来源表](../../reference/source-registry.md)。

## 源码入口

- HTTP/stream：`vllm/entrypoints/openai/chat_completion/api_router.py::create_chat_completion`
- frontend/Core：`vllm/v1/engine/async_llm.py::AsyncLLM` 与 `vllm/v1/engine/core.py::EngineCoreProc`
- backend 默认与选择：`vllm/config/parallel.py::ParallelConfig` 与 `vllm/v1/executor/abstract.py::Executor.get_class`
- 单进程/多进程：`vllm/v1/executor/uniproc_executor.py::UniProcExecutor` 与 `vllm/v1/executor/multiproc_executor.py::MultiprocExecutor`
- 完整 pinned URL 见[来源登记表](../../reference/source-registry.md)。

## 实验

状态：`Syntax/Logic Checked`。可先运行[调度模拟器](../../labs/scheduling_simulator/simulator.py)观察 admission/budget/done，但它不模拟 ZMQ、Executor 或硬件。真实 IPC latency、CPU contention 和 GPU/NPU 行为为 `Hardware Required`。

## 常见误区

- V1 的 Core 与 Worker 永远是两个进程；canonical 默认是 Core 进程内的 `UniProcExecutor`。
- `UniProcExecutor.collective_rpc` 这个方法名证明有 IPC；它在该分支直接调 `driver_worker` 对象。
- 只有 `world_size=TP×PP>1` 才进默认分布式 backend 选择；判断实际是 `world_size_across_dp=TP×PP×DP>1`，纯 DP 扩展也触发。
- `Request` 在所有组件中是同一对象；所有权状态靠 id 和差量数据对应。
- “每设备一 worker”总览可以无条件套用；它要与 `uni`/`mp` 代码分支一起解读。
- 文档出现 `GPUModelRunnerV2` 就应画入默认主线；v0.18.0 默认仍是旧 `GPUModelRunner`。

## 参考资料

- vLLM v0.18.0 release、backend 选择、Executor 和 Engine Core 锁定源码见[来源登记表](../../reference/source-registry.md)。
- 问题动机回看[服务要求](../04-from-problems-to-vllm/01-serving-requirements.md)；后端落点前看[执行栈总览](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)。
