# 可观测性、故障与版本演进：让架构图可用于排障

## 学习目标

- 把 request id、阶段时间、队列/cache/worker/output 证据映射到前七章边界。
- 解释取消、Core/Worker/IPC 故障如何沿 canonical path 传播与清理。
- 严格区分 v0.18.0 当前 V1 架构、历史 V0/RFC 与未来易漂移点。

## 为什么存在

架构图只有能回答“哪里慢、哪里错、证据在哪”才有运行价值。同一个用户症状“没有输出”可能是 frontend media 处理、Core WAITING、KV 抢占、encoder cache 不一致、worker collective、sampler、detokenizer 或 SSE backpressure。必须用共同 request identity 和分层时间戳串联，而不是从一张 GPU utilization 图猜原因。

本章把[Task 6 的 serving 目标](../04-from-problems-to-vllm/01-serving-requirements.md)闭环到 vLLM `v0.18.0` / `bcf2be9`。指标名称/公式采用[指标规范](../../reference/metrics.md)；平台采集点继续交给[GPU/NPU 执行栈](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)。

## 调用入口

观测从 API route 接收 request id/arrival 开始，经 `AsyncLLM` frontend state、ZMQ request、Core `Request`/scheduler iteration、Executor future/runner、`ModelRunnerOutput`、`EngineCoreOutput`、`OutputProcessor` 到 SSE write。canonical `uni` 的 wrapper/runner 在 `EngineCoreProc` 内。backend 未设且 `world_size_across_dp=TP×PP×DP>1` 时进默认分布式选择；只有最终选 `mp` 才增 `MultiprocExecutor` worker rank/RPC 边界，Ray/external/custom 有各自边界，TPU XLA SPMD 仍可选 `uni`。正常和异常路径都必须沿同一 id 串联。

取消入口在 `AsyncLLM.generate()`：consumer 取消或生成器退出时触发 abort，把请求送到 Core 清理。Engine Core process failure 通过 client/IPC 影响 frontend。`uni` 中 forward failure 在 Core 进程的 executor call/future 上暴露；`mp` 中 worker/collective failure 先跨 RPC 返回 Core。具体重试策略属于部署层，不应假定 vLLM 会透明重放已部分流式返回的请求。

## 关键对象

| 边界 | 最小证据 | 典型症状 | 首先排除 |
| --- | --- | --- | --- |
| API/processor | arrival、media/processor duration、request id | TTFT 高但 Core 未见请求 | 媒体获取与模板/processor |
| ZMQ/Core ingress | send/receive time、queue depth | frontend 已登记、Core 无状态 | IPC/process health |
| Scheduler/KV | waiting/running、scheduled tokens、KV usage、preempt | 长尾、无 worker work | budget、容量、prefix/encoder admission |
| Executor/Runner | iteration/future、forward duration；`mp` 时 rank/collective | Core 已调度但无 output | `uni` forward/OOM；`mp` rank crash/collective |
| Sampler/Core output | sample time、token ids、finish reason | hidden state 完成但无 token | constraints、stop/update |
| Frontend/SSE | detokenize、queue、write time、disconnect | Core 有 token但客户端延迟 | backpressure、事件循环、断连 |

`TTFT = first visible output - arrival` 与 `ITL` 的口径见指标表。为定位，应同时记录内部子区间；子区间之和必须说明是否含排队、media preprocessing、网络 flush 和 client time。

## 执行时序

正常 `R` 的 trace 至少含：API arrival/render，Core admit，首轮 schedule，encoder/Prefill，sample `y1`，Core update，frontend detokenize/SSE，随后 `y2,y3`，finish/free。每段用 request id、iteration id（如可用）与 rank 关联；跨进程时不要依赖单机日志行顺序推断因果。

客户端在 `y1` 后断开时，frontend 生成器取消并发 abort；Core 若仍有 `R`，应从 waiting/running 集合移除并释放 KV/encoder 引用，runner 在后续 `finished_req_ids` delta 中移除 persistent row。frontend 自身则按 abort/完成输出清理。若 `mp` 故障发生在 worker collective，Core iteration 可能整体失败，不能只对某 token 做“无副作用重试”，因为各 rank/cache 进度可能不一致。

版本审计时先锁 tag/commit，再从 route 沿调用链重走到 SSE。类名相同不证明语义相同；环境变量默认值、runner 选择、process boundary 和 output schema 都是漂移点。

## 状态变化

正常终态要求三个域收敛：Core request finished/removed且 cache 引用释放，Worker persistent row 移除，frontend state/collector 结束。取消终态也应满足同样资源收敛，只是 finish reason/客户端输出不同。进程崩溃时不能假定进程内 `finally` 已执行，外部 supervisor 与重新建池成为恢复边界。

历史/当前必须分栏：V1 RFC 是设计历史，帮助理解为什么重构；v0.18.0 当前文档明确 V0 已 fully deprecated，当前主线使用 V1 Engine Core、scheduler、KV manager、worker/runner、sampler 与 frontend output。历史 V0 的 `LLMEngine/AsyncLLMEngine` 图不能拿来解释当前在线进程所有权。

## 输出与观测

一次可复现报告应包含：版本 tag+完整 commit、model/revision、设备/backend/dtype/quant、DP/TP/PP、请求数据集与 sampling params、warm-up、并发/arrival、每阶段指标、错误/取消计数。对图像输入还要记录 processor/encoder cache 配置与命中口径，但避免记录敏感媒体内容。

判读顺序建议：先确认请求是否跨过每个边界，再看等待/执行时间，最后才比较吞吐。吞吐提升若伴随更多 preemption、TTFT/ITL 长尾或错误率，不能单独称为改进。指标名称和单位以[指标规范](../../reference/metrics.md)为准。

## 图解

```mermaid
flowchart LR
    %% pinned: current vLLM v0.18.0, commit bcf2be9; V0 is historical context only
    subgraph OLD[Historical V0 mental model - context only]
        OA[API / AsyncLLMEngine] --> OE[LLMEngine scheduler and execution]
        OE --> OW[workers]
    end
    subgraph NEW[Current v0.18.0 V1 source-of-truth]
        NA[API server<br/>AsyncLLM + OutputProcessor] -->|ZMQ| NC[EngineCoreProc<br/>Scheduler + KV/Encoder managers]
        NC --> NU[UniProcExecutor direct call]
        NU --> NW[WorkerWrapperBase + GPUWorker<br/>Model Runner in Core process]
        NW --> NC
        NC -->|ZMQ EngineCoreOutput| NA
    end
    NC -.backend unset and world size across DP above 1.-> SEL[default backend selector]
    SEL -.final backend mp.-> MP[MultiprocExecutor]
    SEL -.Ray conditions.-> RAY[RayDistributedExecutor]
    SEL -.TPU XLA SPMD.-> NU
    NC -.explicit backend bypasses selector.-> EXP[uni / mp / ray / external / custom]
    EXP -.uni.-> NU
    EXP -.mp.-> MP
    EXP -.ray / external / custom.-> OTHER[backend-specific executor boundary]
    MP -.collective RPC.-> MWP[worker rank processes]
    RAY -.Ray orchestration.-> MWP
    OE -.design history / RFC, not current ownership.-> NC
    click NC "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/docs/design/arch_overview.md" "v0.18.0 current architecture overview"
    click OA "https://github.com/vllm-project/vllm/issues/8779" "official V1 RFC history"
```

```mermaid
sequenceDiagram
    %% pinned: vLLM v0.18.0, commit bcf2be9
    participant U as Client
    participant F as Frontend
    participant C as Engine Core
    participant W as UniProc Runner
    participant M as mp Worker ranks
    U->>F: request R
    F->>C: EngineCoreRequest(request id)
    C->>W: direct SchedulerOutput call
    alt normal
        W-->>C: ModelRunnerOutput
        C-->>F: token + timing + finish
        F-->>U: SSE delta
    else client cancels
        U--xF: disconnect
        F->>C: abort(request id)
        C->>C: remove + release KV/encoder refs
        C->>W: finished request delta
    else canonical uni forward fails
        W--xC: same-process executor error
        C--xF: engine failure propagated
        F--xU: request/stream error
    else mp worker/collective fails
        M--xC: RPC/executor error
        C--xF: engine failure propagated
        F--xU: request/stream error
    end
```

第一图以锁定 [`parallel.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/config/parallel.py)、[`uniproc_executor.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/executor/uniproc_executor.py) 与 [`multiproc_executor.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/executor/multiproc_executor.py) 为当前执行边界，以官方 [V1 RFC](https://github.com/vllm-project/vllm/issues/8779) 为历史背景；第二图依据 `async_llm.py` 与 `core.py` 描述 trace/failure 分支。

## 源码入口

- `vllm/v1/engine/async_llm.py` 与 `vllm/v1/engine/output_processor.py`：frontend lifecycle/abort/output
- `vllm/v1/engine/core.py`：Core process、busy loop 与 failure boundary
- `vllm/config/parallel.py`、`vllm/v1/executor/uniproc_executor.py`、`multiproc_executor.py`：默认与条件进程边界
- `vllm/v1/core/sched/scheduler.py`：request state、schedule/update/free
- `docs/design/arch_overview.md`：当前进程架构；官方 V1 RFC 仅作历史背景
- 当前/历史的版本化入口见[来源登记表](../../reference/source-registry.md)。

## 实验

状态：`Syntax/Logic Checked`（trace/runbook）/ `Hardware Required`（真实故障与性能）。Task 9 将提供 [benchmark summarizer](../../labs/benchmark/summarize.py)，按[指标规范](../../reference/metrics.md)聚合 API、Core、Runner、SSE 证据；该脚本是分阶段依赖，本 Task 不创建占位实现。在无 supervisor/多进程环境时不声称验证真实故障恢复。

## 常见误区

- GPU utilization 低就能定位 scheduler；还可能是 processor、IPC、collective、graph fallback 或 backpressure。
- HTTP 断开会自动释放所有跨进程状态；需要沿 abort 与后续 worker delta 验证收敛。
- canonical 的 forward 故障必先经 worker IPC；默认 `uni` 中 runner 与 Core 同进程，只有 `mp` 才有 worker/RPC 故障边界。
- Worker 的一个 rank 可独立重试本轮；collective 与 rank-local cache 可能已部分推进。
- 最新版本号足以复现；还需完整 commit、runner 默认、model/backend/config 与 workload。
- V1 RFC 图就是 v0.18.0 当前实现；RFC 是历史设计资料，当前源码/文档优先。
- 文档中的 legacy `LLMEngine` 名称证明在线服务仍是 V0；要按实际 route→AsyncLLM→Engine Core 调用链判断。

## 参考资料

- vLLM v0.18.0 当前 Architecture Overview、V1 user guide、V1 RFC 与锁定源码见[来源登记表](../../reference/source-registry.md)。
- 指标口径见[指标规范](../../reference/metrics.md)；动机回看[服务要求](../04-from-problems-to-vllm/01-serving-requirements.md)，平台采集前看[执行栈总览](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)。
