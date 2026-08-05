# vLLM V1 进程与组件：先固定一条请求主线

## 学习目标

- 用 vLLM `v0.18.0` / `bcf2be9` 的实际进程边界解释一次在线请求，而不是背组件名。
- 区分 frontend、Engine Core、Executor、Worker、Model Runner 与 model 的职责和状态所有权。
- 固定后续七章共同追踪的 canonical request、版本分支与验证边界。

## 为什么存在

[Task 6 的服务需求](../04-from-problems-to-vllm/01-serving-requirements.md)已经说明：原生 generation loop 没有 arrival、admission、全局预算、回收和流式服务边界。V1 把这些工作拆到不同进程，并用显式消息连接。拆分会提高可扩展性，也会引入 CPU 调度、序列化、IPC 和故障传播成本；因此定位问题时必须先问“状态属于哪个进程”。

本文固定当前架构为 vLLM `v0.18.0`。canonical request `R` 是 `POST /v1/chat/completions` 的单图 VLM 请求：`stream=true`、最多生成 `y1,y2,y3`，不启用 LoRA、spec decode 或外部 KV/encoder connector，先走 `DP=TP=PP=1`。令 decoder prompt 长度为 `P`、视觉 embedding 数为 `V`、KV block size 为 `B`。这只是源码追踪用符号，不是一次硬件测量。

后端前向含义：V1 core 的请求/调度语义可被不同设备后端复用，但 worker、model runner、attention/collective、compile/graph 都是平台落点；[GPU/NPU 执行栈](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)必须逐层验证，不能由本章 CUDA 路径推出 NPU 实现。

## 调用入口

FastAPI route `create_chat_completion()` 取出 `OpenAIServingChat`，后者 render chat、构造 sampling params，并调用 `AsyncLLM.generate()`。`AsyncLLM._add_request()` 同时登记 frontend `OutputProcessor` 状态并把 `EngineCoreRequest` 经 ZMQ 送入独立 Engine Core。Engine Core busy loop 执行 `schedule → execute → update`；结果反向经 ZMQ 回 frontend，增量 detokenize 后由 SSE generator 返回客户端。

离线 `LLM` 也复用 V1 engine，但可用 in-process client；本篇的在线 canonical path 不把离线包装类混进时序。

## 关键对象

| 对象 | 所属位置 | 本请求中保存什么 | 不负责什么 |
| --- | --- | --- | --- |
| `ProcessorInputs` / `EngineCoreRequest` | API server | token ids、MM feature/hash/position、params、arrival | 不保存 GPU KV tensor |
| frontend `RequestState` / collector | API server | detokenizer、输出 offset、queue、统计 | 不做设备 forward |
| `Request` | Engine Core | WAITING/RUNNING、token 进度、block hashes、停止状态 | 不保存真实 encoder/KV tensor |
| `SchedulerOutput` | Core→Worker 消息 | scheduled token 数、block ids、encoder input ids、freed ids | 不是模型输出 |
| `InputBatch` / `BlockTables` | Worker / Model Runner | 持久化请求行、token/position、物理 block ids | 不决定全局 admission |
| model | Worker | 实际 `torch.nn.Module`、权重、forward | 不做 HTTP/SSE |
| `EngineCoreOutput` / `RequestOutput` | Core / frontend | token ids、finish reason；随后是增量文本 | 不等于完整 HTTP response schema |

进程数按锁定文档为：API server 数 `A`（默认随 DP）、Engine Core 数 `DP`、worker 数 `DP×PP×TP`；DP>1 时另有 coordinator。它是部署容量模型，不保证更多进程一定更快。

## 执行时序

1. API server 验证请求并把图像/消息 render 为 `ProcessorInputs`。
2. frontend 建立 per-request collector 与 detokenizer 状态，ZMQ 发送 `EngineCoreRequest`。
3. Engine Core 建 `Request(R)`，进入 WAITING；scheduler 决定本轮 token/encoder/KV 工作。
4. Executor 把 `SchedulerOutput` 发给 worker；model runner 更新持久 batch、准备输入、运行 encoder/decoder 和 sampler。
5. Core 接收 sampled ids，更新请求/释放状态并发出 `EngineCoreOutput`。
6. frontend 增量 detokenize，`AsyncLLM.generate()` yield `RequestOutput`，SSE generator 发 chunk。未完成则回到第 3 步。

## 状态变化

`R` 在三个所有权域同时有不同表示：frontend 的 `RequestState` 从 registered 到 finished；core 的 `Request` 从 WAITING 到 RUNNING 再到 FINISHED；worker 的 persistent row 在收到 new request data 后存在，完成/抢占 id 到达后移除或重建。它们靠 request id 和消息顺序对应，不是共享 Python 对象。

正常结束释放 core 的 KV/encoder 引用与 frontend state；客户端取消则 `generate()` 捕获取消并发送 abort。任一 worker fatal failure 会穿过 Executor/Engine Core client 传播，不能只看 HTTP 连接是否还活着。

## 输出与观测

本章可观测边界是：frontend arrival/queue、core running/waiting/KV usage、worker forward、frontend first token/ITL/E2E。指标定义复用 [Task 3 指标规范](../../reference/metrics.md)。同一个 E2E 尖峰可能来自媒体处理、core 排队、设备执行或输出事件循环；进程图用于先归属，再做根因判断。

## 图解

```mermaid
flowchart LR
    %% pinned: vLLM v0.18.0, commit bcf2be9
    C[HTTP client] -->|POST chat stream| API[API server process<br/>render + InputProcessor + OutputProcessor]
    API -->|EngineCoreRequest over ZMQ| CORE[Engine Core process<br/>Scheduler + KV/Encoder cache managers]
    CORE -->|SchedulerOutput| EX[Executor]
    EX --> W[Worker process<br/>one accelerator]
    W --> MR[GPUModelRunner default path]
    MR --> M[torch.nn.Module]
    M --> S[Sampler]
    S -->|ModelRunnerOutput| CORE
    CORE -->|EngineCoreOutput over ZMQ| API
    API -->|RequestOutput to SSE data chunk| C
    DP[optional DP coordinator] -.route and synchronize waves.-> CORE
    click API "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/async_llm.py" "v0.18.0 AsyncLLM source"
    click CORE "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/core.py" "v0.18.0 Engine Core source"
    click MR "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/worker/gpu_model_runner.py" "v0.18.0 default GPUModelRunner source"
```

```mermaid
sequenceDiagram
    %% pinned: vLLM v0.18.0, commit bcf2be9
    participant C as Client
    participant A as API server
    participant E as Engine Core
    participant W as Worker/Runner
    C->>A: chat request R with image
    A->>A: render + process + register output state
    A->>E: ZMQ EngineCoreRequest
    E->>E: admit + schedule + allocate
    E->>W: SchedulerOutput
    W->>W: prepare + encoder/decoder + sample y1
    W-->>E: ModelRunnerOutput
    E->>E: append y1 + check stop
    E-->>A: EngineCoreOutput(y1)
    A->>A: detokenize to RequestOutput delta
    A-->>C: SSE data chunk
    Note over E,W: y2/y3 repeat schedule-execute-output
    A-->>C: finish chunk then [DONE]
```

两图的直接依据是锁定提交的 [Architecture Overview](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/docs/design/arch_overview.md)、[`AsyncLLM`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/async_llm.py) 与 [`EngineCore`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/core.py)，并统一登记在[来源表](../../reference/source-registry.md)。第一图是进程/所有权，第二图才是消息时序；箭头不表示共享内存。

## 源码入口

- HTTP/stream 入口：`vllm/entrypoints/openai/chat_completion/api_router.py::create_chat_completion`
- frontend：`vllm/v1/engine/async_llm.py::AsyncLLM.add_request/generate/_run_output_handler`
- core：`vllm/v1/engine/core.py::EngineCoreProc.run_busy_loop` 与 `EngineCore.step`
- 组件总览及以上 pinned URL 见[来源登记表](../../reference/source-registry.md)。

## 实验

状态：`Syntax/Logic Checked`。可先运行[调度模拟器](../../labs/scheduling_simulator/simulator.py)观察 admission/budget/done，但它不模拟进程、ZMQ、worker 或硬件。真实进程数、IPC latency、CPU contention、GPU/NPU worker 行为均为 `Hardware Required`。

## 常见误区

- `LLMEngine` 是单一大进程；在线 V1 的 frontend、Engine Core 与 worker 有明确进程边界。
- `Request` 在所有进程中是同一对象；它们是经消息对应的不同状态副本。
- 一个 worker 管多个设备；锁定架构是一 worker 一设备，worker 总数由 DP×PP×TP 决定。
- 文档出现 `GPUModelRunnerV2` 就应画入默认主线；v0.18.0 环境变量默认仍选择旧 `GPUModelRunner`。
- 多进程本身证明吞吐提升；CPU 核、IPC、序列化和事件循环都可能成为瓶颈。

## 参考资料

- vLLM v0.18.0 release、Architecture Overview 与锁定源码见[来源登记表](../../reference/source-registry.md)。
- 问题动机回看[服务要求](../04-from-problems-to-vllm/01-serving-requirements.md)；后端落点前看[执行栈总览](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)。
