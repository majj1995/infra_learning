# 请求生命周期与 Scheduler：一次 iteration 到底推进了什么

## 学习目标

- 从 `EngineCoreRequest` 进入 waiting queue 开始，逐字段追踪 `R` 的 admission、Prefill、Decode、抢占和完成。
- 理解 V1 scheduler 的统一 token-progress 模型，而不是强行寻找 Prefill/Decode 状态枚举。
- 把 budget、cache/encoder 约束、`SchedulerOutput` 和停止/释放连成一轮闭环。

## 为什么存在

[Task 6 的 Continuous Batching](../04-from-problems-to-vllm/02-static-to-continuous-batching.md)指出 static cohort 会让后到请求等待；[Chunked Prefill](../04-from-problems-to-vllm/04-prefill-scheduling-and-prefix-reuse.md)又要求长 prompt 和 Decode 共享 iteration budget。vLLM V1 的答案不是维护两套 phase 队列，而是让每个请求用 `num_computed_tokens` 追赶 `num_tokens_with_spec + num_output_placeholders`（canonical 同步路径的 placeholder 为 0），同一张 `{request_id:num_tokens}` 表即可表示 prompt chunk、普通 Decode、spec token 或 async placeholder。

这是一种当前 v0.18.0 事实。`WAITING/RUNNING/PREEMPTED` 是生命周期状态；Prefill/Decode 是根据 token 进度推导出的执行形态。后端前向含义是 scheduler 决定“算哪些 token”，设备 runner 决定“这些 shape 如何高效执行”；[GPU/NPU 路径](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)需分别验证支持的 chunk、并发和异步能力。

## 调用入口

ZMQ input thread 调用 `EngineCoreProc.preprocess_add_request()`，把 wire `EngineCoreRequest` 转为 core `Request`；`EngineCore.add_request()` 交给 `Scheduler.add_request()`。busy loop 的 `EngineCore.step()` 每轮执行：

`Scheduler.schedule() → Executor.execute_model() → sample_tokens()（需要时）→ Scheduler.update_from_output()`。

其中 `execute_model(non_block=True)` 的 Future 允许 core 安排 CPU 工作，但本篇不把“非阻塞提交”误写为“GPU 与所有调度必然完全重叠”。

## 关键对象

- `Request`：`status`、arrival/priority、prompt/output/spec ids、`num_computed_tokens`、cache hashes、MM features、events。
- `waiting` / `skipped_waiting` / `running`：FCFS 或 priority policy 的队列与活动集合。
- `token_budget`：来自 `max_num_batched_tokens` 的本轮上限；`encoder_compute_budget` 另算。
- `SchedulerOutput`：new/resumed/cached request data、`num_scheduled_tokens`、physical block ids、scheduled encoder inputs、preempted/finished/freed ids。
- `ModelRunnerOutput`：sampled ids、logprobs、connector/graph stats；不是直接给客户端的文本。

## 执行时序

`R` 首次 admission 时 `num_computed_tokens=0`。scheduler 先查 prefix cache，再在 token 与 encoder budget 内决定本轮 `P` 的一部分或全部；分配 KV slots 成功后置 RUNNING，并在构造 `SchedulerOutput` 后推进 computed progress。若本轮只是非最终 Prefill chunk，runner 不应产生业务 token。

最终 prompt token 被执行时，末位置 logits 采样 `y1`。下一轮 `num_tokens` 因 `y1` 增长而比 `num_computed_tokens` 多 1，scheduler 安排一个 Decode model input；该 forward 把 `y1` 写入 KV 并采样 `y2`。再下一轮同理得到 `y3`。达到 `max_tokens=3` 时 `update_from_output()` 置完成、返回 finish reason 并释放 core refs；不会为了把最终 `y3` 写入 KV 再多做一次 forward。

若 `allocate_slots()` 返回 `None`，scheduler 依据 policy 选择运行中请求抢占：free KV/encoder refs、置 PREEMPTED、`num_computed_tokens=0`、回 waiting。恢复时重建/命中所需状态。blocked FSM、remote KV 和 streaming input 还有 `WAITING_FOR_*` 分支，但 canonical request 不经过这些分支。

## 状态变化

状态机的关键不变量：

1. `sum(num_scheduled_tokens.values()) <= max_num_batched_tokens`。
2. `num_computed_tokens` 只追踪已交给 model input 的 token；最后新采样 token 尚未计算。
3. request 在 waiting→running 时才消费本轮预算和 cache slots；无法分配不能伪装为已执行。
4. partial Prefill 的 `is_prefill_chunk=true`，core 不发空业务 token。
5. finish/abort/error 均释放请求引用，并通过 `finished_req_ids` 同步 worker/frontend 清理。

## 输出与观测

每轮 scheduler 输出可观察 scheduled request/tokens、running/waiting、KV usage、prefix hits、preemption、encoder budget/cache；请求事件 QUEUED/SCHEDULED/PREEMPTED 供 queue/prefill/decode 区间统计。延迟语义继续使用[指标规范](../../reference/metrics.md)，不能把 iteration index 当毫秒。

当 TTFT 高时先拆 queue、processor/encoder、Prefill；ITL 尖峰再查本轮长 Prefill、抢占、device execution。scheduler 日志能证明“选择了什么”，不能单独证明“设备为什么慢”。

## 图解

```mermaid
stateDiagram-v2
    %% pinned: vLLM v0.18.0, commit bcf2be9
    [*] --> WAITING: Scheduler.add_request
    WAITING --> WAITING_FOR_FSM: grammar compiling
    WAITING --> WAITING_FOR_REMOTE_KVS: async KV load
    WAITING --> RUNNING: budget + KV/encoder allocation
    WAITING_FOR_FSM --> WAITING: grammar ready
    WAITING_FOR_REMOTE_KVS --> WAITING: load resolves
    RUNNING --> RUNNING: partial Prefill or Decode iteration
    RUNNING --> PREEMPTED: allocate_slots fails and selected victim
    PREEMPTED --> RUNNING: rescheduled + rebuilt blocks
    RUNNING --> FINISHED_STOPPED: EOS/stop
    RUNNING --> FINISHED_LENGTH_CAPPED: max tokens/model len
    WAITING --> FINISHED_ABORTED: client abort
    RUNNING --> FINISHED_ABORTED: client abort
    RUNNING --> FINISHED_ERROR: unrecoverable request error
    FINISHED_STOPPED --> [*]
    FINISHED_LENGTH_CAPPED --> [*]
    FINISHED_ABORTED --> [*]
    FINISHED_ERROR --> [*]
```

```mermaid
flowchart TD
    %% pinned: vLLM v0.18.0, commit bcf2be9
    STEP[EngineCore.step] --> S[Scheduler.schedule]
    S --> RUN[scan RUNNING within token budget]
    RUN --> ENC{encoder input overlaps?}
    ENC -->|yes| EB[check encoder budget/cache]
    ENC -->|no| KV
    EB --> KV{KV slots available?}
    KV -->|no| PRE[preempt victim or defer]
    KV -->|yes| WAIT[scan WAITING and prefix hits]
    WAIT --> OUT[build SchedulerOutput]
    OUT --> EXEC[Executor.execute_model]
    EXEC --> SAMPLE[sample if logits produced]
    SAMPLE --> UP[Scheduler.update_from_output]
    UP -->|unfinished| STEP
    UP -->|finished| FREE[free KV/encoder refs and emit finish]
    click S "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/core/sched/scheduler.py" "v0.18.0 scheduler source"
    click STEP "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/core.py" "v0.18.0 EngineCore.step source"
```

第一图使用锁定 [`request.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/request.py) 的状态名，第二图依据锁定 [`scheduler.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/core/sched/scheduler.py) 与 [`core.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/core.py) 显示 iteration 闭环；入口也登记在[来源表](../../reference/source-registry.md)。

## 源码入口

- `vllm/v1/request.py::Request, RequestStatus`
- `vllm/v1/core/sched/scheduler.py::Scheduler.add_request/schedule/update_from_output`
- `vllm/v1/engine/core.py::EngineCore.step`
- 官方 pinned URL 与调用链证据见[来源登记表](../../reference/source-registry.md)。

## 实验

状态：`Syntax/Logic Checked`。用[调度模拟器](../../labs/scheduling_simulator/simulator.py)验证 budget、arrival 与业务输出/Decode input 的边界；它明确不是 vLLM scheduler replica。真实抢占、prefix/encoder cache、async scheduling 和设备时序为 `Hardware Required`。

## 常见误区

- scheduler 中应存在 `PREFILL` 与 `DECODE` 两个 request status；V1 以 token progress 统一表达。
- Prefill 完成后还需一次额外 forward 才有 `y1`；末 prompt position 的 logits 已能采样首 token。
- 每个 sampled token 都必须再作为 input 才能结束；最终输出无需写回 KV。
- `allocate_slots=None` 等于 OOM crash；它是可调度失败信号，scheduler 可抢占/延期。
- FCFS 意味着任何条件下严格不越过队首；encoder/cache blocked 时源码可跳过不可运行请求。

## 参考资料

- v0.18.0 `Scheduler`、`Request` 与 Engine Core 源码见[来源登记表](../../reference/source-registry.md)。
- 动机回看[Continuous Batching](../04-from-problems-to-vllm/02-static-to-continuous-batching.md)与[Prefill/Prefix](../04-from-problems-to-vllm/04-prefill-scheduling-and-prefix-reuse.md)，后端落点前看[执行栈总览](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)。
