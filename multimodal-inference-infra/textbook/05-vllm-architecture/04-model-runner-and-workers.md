# Model Runner 与 Worker：把调度计划变成设备执行

## 学习目标

- 解释 Executor、Worker、Model Runner 与 model 的调用边界和返回方向。
- 对比同一 canonical request 在 Prefill、chunked Prefill 与 Decode 的输入准备路径。
- 说明默认 `GPUModelRunner` 与可选 V2 runner，避免把实验分支写成默认架构。

## 为什么存在

Scheduler 只回答“本轮让哪些请求计算多少 token”；它不应持有设备 tensor，也不应直接调用 attention kernel。Executor/Worker/Model Runner 把全局计划翻译为 rank-local batch、block table、position、attention metadata 和模型调用，使[Task 6 的连续 batching](../04-from-problems-to-vllm/02-static-to-continuous-batching.md)真正落到设备。

本章的主线仍是 vLLM `v0.18.0` / `bcf2be9`。在该版本，`VLLM_USE_V2_MODEL_RUNNER` 默认 `False`，因此 CUDA 主线画 `vllm/v1/worker/gpu_model_runner.py::GPUModelRunner`；V2 是显式 opt-in 分支。NPU runner 的类、内存布局与 graph 能力必须在[后端篇](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)重新核对。

## 调用入口

`EngineCore.step()` 调用 `scheduler.schedule()` 得到 `SchedulerOutput`，再调用 `model_executor.execute_model()`。单进程 executor 可直接调用 worker；multiprocessing executor 通过 collective RPC 广播方法和参数。每个 rank 的 `GPUWorker.execute_model()` 委托给 `GPUModelRunner.execute_model()`。

Runner 先 `_update_states()` 合并新增/续跑/完成请求，继而 `_prepare_inputs()` 与 `_preprocess()` 构造本轮输入，再执行 model forward 和 logits。默认路径把状态更新与 token sampling 分开：`execute_model()` 产生 hidden states，Engine Core 随后调用 executor `sample_tokens()`，由输出 rank 返回 `ModelRunnerOutput`。

## 关键对象

| 对象 | 作用 | 关键状态 |
| --- | --- | --- |
| `Executor` | 把 core 方法调用分发到一个或多个 worker rank | topology、RPC、output rank |
| `WorkerBase` / `GPUWorker` | 每设备进程边界、device/model 初始化、执行入口 | device、rank、cache config |
| `GPUModelRunner` | 持久 batch、输入准备、model forward、sampling | `InputBatch`、`BlockTables`、encoder cache |
| `SchedulerOutput` | Core 发来的本轮差量计划 | new/cached/resumed request、scheduled tokens、block ids |
| `ModelRunnerOutput` | 输出 rank 回 Core 的结果 | req ids、sampled ids、logprobs、spec/connector 字段 |

`InputBatch` 是 Worker 的持久镜像，不是 Core `Request` 的共享引用。`_update_states()` 移除 finished ids、更新 resumed/cached ids、加入 new request，再让 batch 行可被紧凑重排；所以 profile 中的 batch index 不是稳定 request identity。

## 执行时序

对 prompt 首轮，runner 从 scheduled token 范围收集 `input_ids`、`positions`、`slot_mapping` 和 attention metadata。若 budget 小于剩余 prompt，形成 chunked Prefill：只更新已调度的 prompt 子段，不应提前产生用户可见文本。最后一段 Prefill 计算 request 的 next-token logits 并采样 `y1`。

下轮 Decode 已有 `P` 个 prompt token 与 `y1` 的 KV，只输入待计算的新位置，生成 `y2`；再输入 `y2` 生成 `y3`。因此“生成 3 token”对应一次产生 `y1` 的 Prefill 尾段和两次产生 `y2,y3` 的 Decode 模型步，不需要额外 forward 才能确认 `y3`。scheduler 可能把多个请求的 prefill/decode token 混入同一 iteration，runner 仍按 `num_scheduled_tokens` 和 logits index 找到各请求输出位置。

## 状态变化

Core 侧的计划从 `SchedulerOutput` 变为等待 future 的 in-flight execution；Worker 侧的 request row 从 absent 变为 active，随后更新 `num_computed_tokens` 镜像与 block table。模型执行产生 hidden states 后，output rank 采样 token；Core 收到结果才成为请求进度的权威更新者。

Pipeline parallel 时非末 stage 传递 intermediate tensors，末 stage 才计算 logits/sampling；Tensor parallel ranks 对模型分片执行 collective。非 output rank 返回空/中间结果不代表请求没有进展。

## 输出与观测

观察一次 iteration 至少关联：scheduled request/token 数、Prefill/Decode 构成、输入 padding、model forward 时间、collective 时间、sampling 时间与 Core 接收输出时间。只有设备 kernel timeline 不能解释 Core 排队，只有 Core 指标也不能定位 rank straggler。

Worker crash、collective timeout 或 model forward 异常会先在 executor future/RPC 边界显现，再传播到 Engine Core client；请求级 HTTP 超时只是下游症状。硬件数值、峰值内存和 kernel 性能均标记 `Hardware Required`。

## 图解

```mermaid
flowchart TB
    %% pinned: vLLM v0.18.0, commit bcf2be9
    SO[SchedulerOutput] --> U[_update_states<br/>persistent InputBatch]
    U --> PI[_prepare_inputs<br/>ids positions slots metadata]
    PI --> MM[optional multimodal encoder/gather]
    MM --> F[model forward]
    F --> L[select last scheduled positions<br/>compute logits]
    L --> S[sample_tokens on output rank]
    S --> O[ModelRunnerOutput]
    PF[Prefill: many prompt positions] -.shape differs.-> PI
    CD[Decode: next uncomputed positions] -.shape differs.-> PI
    click U "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/worker/gpu_model_runner.py" "v0.18.0 default GPUModelRunner source"
    click PI "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/worker/block_table.py" "v0.18.0 BlockTables source"
```

```mermaid
sequenceDiagram
    %% pinned: vLLM v0.18.0, commit bcf2be9
    participant C as Engine Core
    participant E as Executor
    participant W0 as Worker rank 0/output
    participant Wn as Worker other rank(s)
    participant R as Model Runner/model
    C->>E: execute_model(SchedulerOutput)
    E->>W0: collective RPC
    E->>Wn: collective RPC
    W0->>R: execute_model
    Wn->>R: execute_model shard/stage
    R-->>Wn: intermediate or rank-local result
    R-->>W0: hidden states on output path
    C->>E: sample_tokens(grammar_output)
    E->>W0: sample on output rank
    W0-->>E: ModelRunnerOutput
    E-->>C: future resolves
```

第一图直接依据锁定 [`gpu_model_runner.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/worker/gpu_model_runner.py) 对比 Prefill/Decode 路径；第二图依据锁定 [`core.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/core.py)、[`multiproc_executor.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/executor/multiproc_executor.py) 与 [`gpu_worker.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/worker/gpu_worker.py) 显示拓扑；入口统一登记在[来源表](../../reference/source-registry.md)。

## 源码入口

- `vllm/v1/engine/core.py::EngineCore.step`
- `vllm/v1/executor/abstract.py::Executor` 与 `vllm/v1/executor/multiproc_executor.py`
- `vllm/v1/worker/gpu_worker.py::GPUWorker.execute_model`
- `vllm/v1/worker/gpu_model_runner.py::GPUModelRunner.execute_model/_update_states/_prepare_inputs`
- 默认/可选 runner 与完整 pinned URL 见[来源登记表](../../reference/source-registry.md)。

## 实验

状态：`Syntax/Logic Checked`（架构）/ `Hardware Required`（真实 worker）。用[调度模拟器](../../labs/scheduling_simulator/simulator.py)记录每轮 scheduled token，把每轮手工标为 prompt chunk 或 decode；再对照[原生 Prefill/Decode 实验](../03-native-generation/05-prefill-decode-and-batching.md)解释为什么最后一个 Prefill chunk 才采样首 token。模拟器没有 worker、collective 或 kernel，不用于报告 GPU/NPU 性能。

## 常见误区

- Executor 就是 scheduler；Executor 执行计划，scheduler 决定计划。
- Worker 里的 persistent batch 是权威请求状态；权威生命周期在 Engine Core。
- Prefill 只做 KV、不采样；完成 prompt 的最后一段会产生第一个输出 token。
- 每个输出 token 都需要一次新的 forward；最后一个 token由上一轮 forward 采样得出。
- v0.18.0 默认走 `GPUModelRunnerV2`；该版本默认开关为 false。
- CUDA runner 的 graph/collective 细节可以直接外推到 NPU；平台落点需要独立证据。

## 参考资料

- vLLM v0.18.0 的 Engine Core、Executor、Worker、默认 runner 源码见[来源登记表](../../reference/source-registry.md)。
- 动机回看[连续 batching](../04-from-problems-to-vllm/02-static-to-continuous-batching.md)；平台实现前看[GPU/NPU 执行栈](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)。
