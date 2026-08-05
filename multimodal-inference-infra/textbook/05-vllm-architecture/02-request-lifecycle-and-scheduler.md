# 请求生命周期与 Scheduler：一次 iteration 到底推进了什么

## 学习目标

- 从 `EngineCoreRequest` 进入 waiting queue 开始，逐字段追踪 `R` 的 admission、Prefill、Decode、抢占和完成。
- 理解 V1 scheduler 的统一 token-progress 模型，同时识别完整 blocked/finished status 集合。
- 区分 Core→Runner 的 `finished_req_ids` 与 frontend 基于 finish reason 的清理。

## 为什么存在

[Task 6 的 Continuous Batching](../04-from-problems-to-vllm/02-static-to-continuous-batching.md)指出 static cohort 会让后到请求等待；[Chunked Prefill](../04-from-problems-to-vllm/04-prefill-scheduling-and-prefix-reuse.md)又要求长 prompt 和 Decode 共享 iteration budget。vLLM V1 不维护两套 phase 队列，而是让每个请求用 `num_computed_tokens` 追赶 `num_tokens_with_spec + num_output_placeholders`（canonical 同步路径 placeholder 为 0）。同一张 `{request_id:num_tokens}` 表可表示 prompt chunk、Decode、spec token 或 async placeholder。

`WAITING/RUNNING/PREEMPTED` 是生命周期状态；Prefill/Decode 是由 token 进度推导的执行形态。本章锁定 vLLM `v0.18.0` / `bcf2be9`。后端前向含义是 scheduler 决定“算哪些 token”，设备 runner 决定“这些 shape 如何执行”；[GPU/NPU 路径](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)需分别验证。

## 调用入口

ZMQ input thread 调用 `EngineCoreProc.preprocess_add_request()`，把 wire `EngineCoreRequest` 转为 Core `Request`；`EngineCore.add_request()` 交给 `Scheduler.add_request()`。busy loop 每轮执行 `Scheduler.schedule() → Executor.execute_model() → sample_tokens()（需要时）→ Scheduler.update_from_output()`。`execute_model(non_block=True)` 的 Future 允许 Core 安排 CPU 工作，但不证明所有 GPU 与调度必然完全重叠。

## 关键对象

- `Request`：`status`、arrival/priority、prompt/output/spec ids、`num_computed_tokens`、cache hashes、MM features、events。
- `waiting` / `skipped_waiting` / `running`：FCFS 或 priority policy 的队列与活动集合。
- `token_budget`：来自 `max_num_batched_tokens` 的本轮上限；`encoder_compute_budget` 另算。
- `SchedulerOutput`：new/resumed/cached request data、`num_scheduled_tokens`、physical block ids、scheduled encoder inputs、preempted/finished/freed ids。
- `ModelRunnerOutput`：sampled ids、logprobs、connector/graph stats；不是直接给客户端的文本。

## 执行时序

`R` 首次 admission 时 `num_computed_tokens=0`。scheduler 先查 prefix cache，再在 token 与 encoder budget 内决定本轮 `P` 的一部分或全部；分配 KV slots 成功后置 RUNNING，并在构造 `SchedulerOutput` 后推进 computed progress。非最终 Prefill chunk 不产生业务 token。

最终 prompt token 执行时，末位 logits 采样 `y1`。下轮把 `y1` 作为待计算 Decode input 并采样 `y2`，再下轮得 `y3`。达到 `max_tokens=3` 时请求完成，不会为将最终 `y3` 写入 KV 多做一次 forward。

若 `allocate_slots()` 返回 `None`，scheduler 可 free KV/encoder refs、置 PREEMPTED、把 `num_computed_tokens` 归零并稍后重算。`WAITING_FOR_REMOTE_KVS` 完成异步 KV 后，无抢占历史时回 `WAITING`，有 `num_preemptions` 时回 `PREEMPTED`。`WAITING_FOR_FSM` 在 grammar 就绪后回 `WAITING`。可恢复 streaming session 在 `RUNNING` 时的输出触发 stop，`Scheduler._handle_stopped_request()` 发现没有 queued chunk 后才置 `WAITING_FOR_STREAMING_REQ`；新 chunk 由 `_update_request_as_session()` 合并并回 `WAITING`。canonical 请求不经过这三个 blocked 分支。

## 状态变化

关键不变量：

1. `sum(num_scheduled_tokens.values()) <= max_num_batched_tokens`。
2. `num_computed_tokens` 只追踪已交给 model input 的 token；最后新采样 token 尚未计算。
3. request 在 waiting→running 时才消费本轮预算和 cache slots。
4. partial Prefill 的 `is_prefill_chunk=true`，Core 不发空业务 token。
5. finish/abort/error 释放 Core 引用；`SchedulerOutput.finished_req_ids` 只用于 Core→Runner 的 persistent row 清理。frontend 独立根据 `EngineCoreOutput.finish_reason`/已完成输出调用 `OutputProcessor._finish_request()` 删除 `request_states`。

`RequestStatus` 定义的完整终态是 `FINISHED_STOPPED`、`FINISHED_LENGTH_CAPPED`、`FINISHED_ABORTED`、`FINISHED_IGNORED`、`FINISHED_ERROR`、`FINISHED_REPETITION`。`FINISHED_REPETITION` 由 stop checker 的 repetition 结果赋值。`FINISHED_IGNORED` 在 `request.py` 中只能核对到枚举和 `FinishReason.LENGTH` 映射；本次遍历 v0.18.0 `vllm/v1` 未找到 scheduler 的 status 赋值点，因此图中只做旁注，不伪造实际迁移。

## 输出与观测

每轮可观察 scheduled request/tokens、running/waiting、KV usage、prefix hits、preemption、encoder budget/cache；QUEUED/SCHEDULED/PREEMPTED 事件供 queue/prefill/decode 区间统计。延迟语义使用[指标规范](../../reference/metrics.md)，不能把 iteration index 当毫秒。TTFT 高时先拆 queue、processor/encoder、Prefill；ITL 尖峰再查长 Prefill、抢占与 device execution。

## 图解

```mermaid
stateDiagram-v2
    %% pinned: vLLM v0.18.0, commit bcf2be9
    [*] --> WAITING: Scheduler.add_request
    WAITING --> WAITING_FOR_FSM: grammar compiling
    WAITING --> WAITING_FOR_REMOTE_KVS: async KV load
    WAITING --> RUNNING: budget + KV/encoder allocation
    WAITING_FOR_FSM --> WAITING: grammar ready
    WAITING_FOR_REMOTE_KVS --> WAITING: resolved without preemption
    WAITING_FOR_REMOTE_KVS --> PREEMPTED: resolved after preemption
    RUNNING --> WAITING_FOR_STREAMING_REQ: output stops; resumable; no queued chunk
    WAITING_FOR_STREAMING_REQ --> WAITING: _update_request_as_session(new chunk)
    RUNNING --> RUNNING: partial Prefill or Decode
    RUNNING --> PREEMPTED: selected victim
    PREEMPTED --> RUNNING: rescheduled
    RUNNING --> FINISHED_STOPPED: EOS or stop
    RUNNING --> FINISHED_LENGTH_CAPPED: max tokens or model len
    RUNNING --> FINISHED_REPETITION: repetition stop
    WAITING --> FINISHED_ABORTED: client abort
    RUNNING --> FINISHED_ABORTED: client abort
    RUNNING --> FINISHED_ERROR: request error
    FINISHED_STOPPED --> [*]
    FINISHED_LENGTH_CAPPED --> [*]
    FINISHED_REPETITION --> [*]
    FINISHED_ABORTED --> [*]
    FINISHED_ERROR --> [*]
    state "FINISHED_IGNORED\nenum + finish-reason mapping only\nno V1 scheduler assignment found" as FINISHED_IGNORED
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
    UP -->|finished| FREE[free Core refs + finish reason<br/>finished ids clean Runner only]
    click S "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/core/sched/scheduler.py" "v0.18.0 scheduler source"
    click STEP "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/core.py" "v0.18.0 EngineCore.step source"
```

第一图使用锁定 [`request.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/request.py) 的全部 status，remote-KV 提升依据 [`scheduler.py::_try_promote_blocked_waiting_request`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/core/sched/scheduler.py)，streaming session 迁移依据同文件的 `_handle_stopped_request/_update_request_as_session`，repetition 结果依据 [`sched/utils.py::check_stop`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/core/sched/utils.py)。`FINISHED_IGNORED` 的孤立旁注表示枚举/映射存在，不表示 scheduler 实际迁移。

## 源码入口

- `vllm/v1/request.py::Request, RequestStatus`
- `vllm/v1/core/sched/scheduler.py::Scheduler.add_request/schedule/update_from_output/_try_promote_blocked_waiting_request/_handle_stopped_request/_update_request_as_session`
- `vllm/v1/core/sched/utils.py::check_stop`
- `vllm/v1/engine/output_processor.py::OutputProcessor.process_outputs/_finish_request`
- `vllm/v1/engine/core.py::EngineCore.step`
- 完整 pinned URL 见[来源登记表](../../reference/source-registry.md)。

## 实验

状态：`Syntax/Logic Checked`。用[调度模拟器](../../labs/scheduling_simulator/simulator.py)验证 budget、arrival 与业务输出/Decode input 边界；它不是 vLLM scheduler replica。真实抢占、prefix/encoder cache、async scheduling 和设备时序为 `Hardware Required`。

## 常见误区

- scheduler 中应存在 `PREFILL` 与 `DECODE` 两个 request status；V1 以 token progress 统一表达。
- Prefill 完成后还需一次额外 forward 才有 `y1`；末 prompt position 的 logits 已能采样首 token。
- `WAITING_FOR_REMOTE_KVS` 只能回 `WAITING`；有 preemption 历史时源码转 `PREEMPTED`。
- streaming session 从 `WAITING` 无条件进 `WAITING_FOR_STREAMING_REQ`；实际是运行输出 stop 后由 `_handle_stopped_request()` 决定。
- `FINISHED_IGNORED` 枚举存在就可画一条 waiting 迁移；锁定 V1 scheduler 未发现该赋值点。
- `finished_req_ids` 同时清理 runner 和 frontend；frontend 实际消费 finish reason/完成输出。
- `allocate_slots=None` 等于 OOM crash；它是可调度失败信号，scheduler 可抢占/延期。

## 参考资料

- v0.18.0 `Scheduler`、`Request`、stop checker 与 frontend OutputProcessor 源码见[来源登记表](../../reference/source-registry.md)。
- 动机回看[Continuous Batching](../04-from-problems-to-vllm/02-static-to-continuous-batching.md)与[Prefill/Prefix](../04-from-problems-to-vllm/04-prefill-scheduling-and-prefix-reuse.md)，后端落点前看[执行栈总览](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)。
