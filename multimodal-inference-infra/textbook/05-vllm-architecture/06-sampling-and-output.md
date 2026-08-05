# Sampling 与输出：从 logits 到 SSE 增量

## 学习目标

- 追踪 logits processor、temperature/top-k/top-p、采样与 logprob 的顺序。
- 区分 `ModelRunnerOutput`、`EngineCoreOutput`、`RequestOutput` 与 OpenAI SSE chunk。
- 用 `y1,y2,y3` 明确首 token、停止判定和流式结束语义。

## 为什么存在

模型 forward 只给出 hidden states/logits；在线服务还要应用约束、采样、更新 Core 请求、增量解码，并满足 HTTP 流协议。[Task 6 的服务要求](../04-from-problems-to-vllm/01-serving-requirements.md)若不落到这些边界，就无法解释“GPU 已采样但客户端还没收到 token”或“输出 token 已生成但被 stop string 截断”。

本章锁定 vLLM `v0.18.0`。canonical request `R` 生成 token ids `y1,y2,y3`，`stream=true`；假定 `y3` 触发长度或 EOS 完成。为了读源码，区分 device-side `SamplerOutput`、Core-side finish 与 frontend-side text delta，而不假设一个 token id 总对应一个可立即显示的 Unicode 字符串。

## 调用入口

默认 runner 完成 model forward 后计算待采样位置的 logits。Core 随后调用 executor `sample_tokens()`；`GPUModelRunner._sample()` 委托 `vllm/v1/sample/sampler.py::Sampler.forward()`，生成 sampled token ids 与可选 logprobs，包装为 `ModelRunnerOutput`。

`Scheduler.update_from_output()` 把 token id 追加到 Core `Request.output_token_ids`，执行 stop/length 检查并释放完成请求，形成 `EngineCoreOutput`。frontend `OutputProcessor.process_outputs()` 更新 detokenizer 与统计、构造 `RequestOutput`；`OpenAIServingChat.chat_completion_stream_generator()` 再编码为 OpenAI-compatible SSE `data:` chunk。

## 关键对象

| 对象 | 表示层 | 本请求的内容 |
| --- | --- | --- |
| `SamplingParams` / `SamplingMetadata` | 请求约束/runner batch | temperature、top-k/top-p、penalty、seed、logprobs |
| `Sampler` | device sampling | processed logits → sampled ids，可选 logprobs |
| `ModelRunnerOutput` | Runner→Core 直接返回；`mp` 时 output-rank IPC | `req_ids`、sampled token ids、logprob tensors |
| `EngineCoreOutput` | Core→frontend | 新 token ids、finish/stop reason、事件/统计 |
| `RequestOutput` | frontend generation API | 增量或累计文本、token/logprob、finished |
| SSE chunk | HTTP wire | role/content delta、finish reason、usage，最终 `[DONE]` |

V1 可区分 raw logits 上的 logprob 与 processor 后的采样分布语义。阅读/对比结果时要先确认请求的是哪一种，不要把 penalty、allowed tokens 或 temperature 处理前后的概率混为一谈。

## 执行时序

Sampler 的概念顺序是：可选记录 raw logprobs → logits 转 FP32 → allowed/bad words 与 logits processors → min-tokens/penalties → temperature → top-k/top-p → greedy 或随机采样 → 可选返回 logprob/rank。具体辅助调用以锁定源码为准；不是所有选项都在 CPU 上运行。

对 `R`：Prefill 尾段采样 `y1`，Core append 并检查未结束；frontend 可能先发 role chunk，再把可解码文本 delta 发出。下一轮以 `y1` 为新计算位置采样 `y2`；再以 `y2` 采样 `y3`。Core 在收到 `y3` 后判定 finished，释放请求状态并发 finish reason。frontend flush detokenizer 的安全增量，stream generator 发 finish chunk 与 `data: [DONE]`。

若 stop string 跨 token 边界，frontend detokenizer 可能暂缓部分字符以避免泄漏 stop suffix；因此 token 采样时间与 text chunk 时间不是一一对应。客户端取消 `generate()` 时，AsyncLLM 会向 Core abort，请求不会因为 SSE socket 断开就自动安全完成。

## 状态变化

Runner 不拥有完成语义：它只返回 sampled ids。canonical `uni` 中 runner/sampler 与 Core 同进程，但状态所有权仍分开；`mp` 时才有 output-rank 跨进程返回。Core `Request` 在每轮 append token 后继续 running 或进 finished 并释放 KV/encoder 引用。frontend `RequestState` 收到带 finish reason 的完成输出后删除，不依赖 Core→Runner `finished_req_ids`。

顺序约束是先由 Core 接受/更新 token，再向 frontend 发布；否则 abort、stop 与 cache 回收会出现竞态。流式 backpressure 属于 frontend/network 域，不应改写已经完成的 model sample，但会拉长用户观测到的 ITL/E2E。

## 输出与观测

建议把时间戳分成：model end、sample end、Core output、frontend receive、detokenize、SSE write。TTFT 是客户端或服务端定义的首个可见内容时刻，不必等于 `y1` sampled；空 role chunk、Unicode 缓冲和 stop-string 缓冲都会造成差异。

输出审计要同时保存 token ids、finish reason、stop reason 与文本（注意隐私/容量），否则只能看到字符串，难以判断错误出在 sampler、detokenizer 还是 SSE schema。logprob 还需记录 raw/processed 口径。

## 图解

```mermaid
flowchart LR
    %% pinned: vLLM v0.18.0, commit bcf2be9
    H[final hidden states] --> LH[lm head / logits]
    LH --> RAW[optional raw logprobs]
    RAW --> PROC[allowed tokens, processors, penalties]
    PROC --> TEMP[temperature]
    TEMP --> KP[top-k / top-p]
    KP --> DRAW[greedy or random sample]
    DRAW --> MRO[ModelRunnerOutput token id]
    MRO --> CORE[Core append + stop check]
    CORE --> DETOK[frontend incremental detokenize]
    DETOK --> SSE[SSE content / finish / DONE]
    click DRAW "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/sample/sampler.py" "v0.18.0 Sampler source"
    click CORE "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/core/sched/scheduler.py" "v0.18.0 Scheduler output update"
    click DETOK "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/output_processor.py" "v0.18.0 OutputProcessor source"
```

```mermaid
sequenceDiagram
    %% pinned: vLLM v0.18.0, commit bcf2be9
    participant W as UniProc Runner/Sampler
    participant C as Engine Core
    participant O as OutputProcessor
    participant S as SSE generator
    participant U as Client
    W-->>C: sampled y1
    C->>C: append y1; not finished
    C-->>O: EngineCoreOutput(y1)
    O-->>S: RequestOutput(text delta)
    S-->>U: role/content data chunk
    Note over W,C: decode repeats for y2
    W-->>C: sampled y3
    C->>C: append; finish; free caches
    C-->>O: EngineCoreOutput(y3, finish)
    O-->>S: final text delta + finish reason
    S-->>U: final data chunk
    S-->>U: data [DONE]
    Note over W,C: canonical W and C are objects in one EngineCoreProc
```

第一图直接依据锁定 [`sampler.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/sample/sampler.py)、[`scheduler.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/core/sched/scheduler.py) 与 [`output_processor.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/output_processor.py)，第二图再接到锁定 [OpenAI chat serving](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/entrypoints/openai/chat_completion/serving.py)；入口统一登记在[来源表](../../reference/source-registry.md)。

## 源码入口

- `vllm/v1/sample/sampler.py::Sampler.forward`
- `vllm/v1/worker/gpu_model_runner.py::_sample/sample_tokens`
- `vllm/v1/core/sched/scheduler.py::update_from_output`
- `vllm/v1/engine/output_processor.py::OutputProcessor.process_outputs`
- `vllm/entrypoints/openai/chat_completion/serving.py::OpenAIServingChat.chat_completion_stream_generator`
- 以上 v0.18.0 pinned URL 见[来源登记表](../../reference/source-registry.md)。

## 实验

状态：`Syntax/Logic Checked`。运行[原生 sampling 实验](../../labs/native_generation/sampling.py)，固定 seed 比较 temperature/top-k/top-p，并把每步 sampled id 代入本章 `y1,y2,y3` 时序；再对照[Task 6 服务需求](../04-from-problems-to-vllm/01-serving-requirements.md)列出 sampler 完成到客户端可见之间的边界。该实验不实现 vLLM SSE、Core stop 或设备 sampler。

## 常见误区

- sampler 直接返回文本；它首先返回 token ids，文本由 frontend 增量解码。
- `ModelRunnerOutput.finished` 决定请求结束；完成/停止权威在 Core 更新逻辑。
- Runner 一定是独立 worker 进程；canonical `uni` 是 Core 进程内直调。
- `y3` 还要额外 forward 才能输出；它已由上一轮以 `y2` 为输入的 forward 采样。
- 每个 sampled token 都立即产生非空 SSE content；role、Unicode 与 stop 缓冲会打破一一对应。
- logprob 只有一个口径；raw logits 与 processors 后分布语义不同。

## 参考资料

- vLLM v0.18.0 的 sampler、scheduler output、frontend output 与 OpenAI serving 路径见[来源登记表](../../reference/source-registry.md)。
- 原理回看[原生 Sampling](../03-native-generation/03-sampling.md)；后端采样实现前看[执行栈总览](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)。
