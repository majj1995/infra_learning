# 多模态执行：三层缓存与 encoder—decoder 交接

## 学习目标

- 沿 canonical request `R` 追踪图像从 frontend P0 sender、ZMQ wire、Core P1 receiver 到 runner encoder embedding 的完整路径。
- 区分 LRU 与 shared-memory processor cache 的条件、payload 形态和所有者，再区分 encoder cache。
- 解释 multimodal placeholder/position 如何让视觉 embedding 在 decoder 输入中落位。

## 为什么存在

多模态 serving 不只是“在文本前拼图像”。图像下载/解码与 processor、视觉 encoder、decoder token/KV 属于不同成本域。[Task 6 的多模态与分布式问题](../04-from-problems-to-vllm/05-multimodal-and-distributed-problems.md)给出动机；本章把它落到 vLLM `v0.18.0` / `bcf2be9` 的 P0/P1 缓存、wire payload 与 encoder 状态。所有权域不总是不同进程：canonical `uni` 中 Core、wrapper 和 runner 同在 `EngineCoreProc`。

继续使用单图请求 `R`：frontend 已得到媒体数据，模型 processor 将其变成视觉输入和 decoder placeholder。令视觉 embedding 占 `V` 个 decoder 位置。图中 CUDA runner 只是锁定版本的具体实现；[GPU/NPU 执行栈](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)会重新验证平台 encoder 与 cache 行为。

## 调用入口

`BaseRenderer.__init__()` 经 `MULTIMODAL_REGISTRY.processor_cache_from_config()` 在 API/frontend 建 P0 sender cache。常见一对一、可 IPC 的 LRU 配置下，P0 `MultiModalProcessorSenderCache` 命中返回 `data=None` 及 cached prompt updates，同时更新自己的淘汰顺序。`InputProcessor.process_inputs()` 据此建 `MultiModalFeatureSpec(data=None, mm_hash, identifier, position)`，所以 ZMQ `EngineCoreRequest` 在热命中不重发真实媒体数据。

Core 的 `EngineCoreProc.preprocess_add_request()` 必须在 `Request.from_engine_core_request()` **之前**调 P1 `MultiModalReceiverCache.get_and_update_features()`：冷项数据进 P1，热项按 `mm_hash` 或 `identifier` 恢复 `data`。P0/P1 按同一顺序调 `get_and_update`，才能保持 LRU 淘汰镜像。恢复后 Core 建 `Request`，scheduler `_try_schedule_encoder_inputs()` 和 `EncoderCacheManager` 才决定 encoder work。

runner 的 `GPUModelRunner.execute_model()` 在需要时通过 `_execute_mm_encoder()` 调 `model.embed_multimodal()`，并把结果存入 `encoder_cache[identifier]`；随后 `_gather_mm_embeddings()` 按 position 取 embedding，由 `model.embed_input_ids()` 与文本 token embedding 合成 decoder 输入。

shared-memory 是另一条条件分支：P0 `ShmObjectStoreSenderCache` 将真实 data 写入共享内存，wire 携带 address/单调 id，不是 `data=None` 的 LRU 热命中语义。该配置没有 Core P1；`WorkerWrapperBase._apply_mm_cache()` 在调 `GPUWorker.execute_model()` 前用 worker receiver 解引用。只有 API process count 为 1，且 DP=1 或使用 external load balancer 时才支持这种 IPC cache；其他情况 registry 降为 `processor_only`。

## 关键对象

| 层 | key / value | 所有者 | 命中/边界语义 |
| --- | --- | --- | --- |
| LRU P0 sender | media/processor identity → metadata/order | API/frontend `BaseRenderer` | 热命中省 processor，发 `data=None` 并镜像淘汰 |
| LRU P1 receiver | hash/identifier → processed data | `EngineCoreProc` | `preprocess_add_request()` 在建 `Request` 前恢复 data |
| SHM sender/receiver | object → address/monotonic id | P0 API / receiver `WorkerWrapperBase` | Core 无 P1；wrapper 执行前解引用 |
| `MultiModalFeatureSpec` | hash、position、modality、data | frontend→Core wire | LRU 热命中 `data=None`；SHM 分支为 address payload |
| `EncoderCacheManager` | `feature.identifier` 的引用与 slot 元数据 | Engine Core | scheduler 可跳过 encoder work |
| `encoder_cache` | `feature.identifier` → encoder embedding tensor | Runner | 复用真实 encoder 输出 |
| Prefix KV cache | decoder token block hash → KV blocks | Core metadata / runner-device tensor | 复用 decoder attention 前缀 |

前三类不等同于 prefix KV cache：复用图像 encoder embedding 不自动证明 decoder KV block 命中，反之亦然。cache identity 还必须绑定能影响结果的 processor/model 配置；权重或 processor 语义改变后沿用旧 hash 会造成静默错误。

## 执行时序

1. `BaseRenderer` 持有 P0 sender；冷项做 processor 并进 P0，LRU 热项返回 `data=None`。
2. `InputProcessor` 建 `MultiModalFeatureSpec`、形成 `EngineCoreRequest.mm_features`；热命中 wire 只有 identity/position 而无真实 data。
3. ZMQ 将请求送到 `EngineCoreProc.preprocess_add_request()`；P1 receiver 先 `get_and_update_features()`。冷项插入 P1，热项从 P1 恢复 data，之后才建 Core `Request`。
4. scheduler 在 token/encoder budget 内检查 `EncoderCacheManager`，为冷 encoder identity 取 slot 并增引用。
5. `SchedulerOutput` 将 scheduled encoder input 交给 runner。runner 执行 `embed_multimodal()`，把 tensor 写入 `encoder_cache[identifier]`，再按 position gather。
6. `embed_input_ids()` 把文本与视觉 embedding 放到统一 decoder 序列，进入语言模型 forward。
7. Core 释放 encoder 引用并用 freed ids 通知 runner 删 tensor；canonical `uni` 是同进程所有权协议，`mp` 时才是跨进程同步。
8. SHM 分支用 address 通过 wire，不建 Core P1；`WorkerWrapperBase._apply_mm_cache()` 在 worker execute 前解出真实项。

## 状态变化

冷请求的媒体状态依次为 `P0 insert → wire data → P1 insert → Request → encoder scheduled → tensor cached → gathered → released`；LRU 热命中为 `P0 hit/data=None → wire → P1 restore → Request`。Core 只持 encoder slot 元数据，runner 才持 embedding tensor；两个状态靠 `scheduled_encoder_inputs` 和 `free_encoder_input_ids` 保持一致。

若 encoder cache 没有空间，request 可以保持等待，scheduler 不能只发 decoder token 而漏掉所需 embedding。若 runner 已收到释放 id，Core 不能假定 tensor 仍存在。LRU P0/P1 还必须按相同请求顺序更新，否则 sender 发 `None` 时 receiver 可能已淘汰该 key。

## 输出与观测

建议分别记录 media fetch/decode、processor、Core encoder-cache hit/miss、encoder execution、decoder Prefill 与 TTFT。把这些阶段合成一个“多模态耗时”会掩盖重复图片命中后到底省了哪一段。

图像 identity、processor cache hit 和 encoder cache hit 应作为低基数/受控字段观测，避免直接把原始 URL 或图像 hash 暴露为高基数标签。视觉 token/embedding 数 `V` 会影响 decoder Prefill，但不是原始像素数量。

## 图解

```mermaid
flowchart LR
    %% pinned: vLLM v0.18.0, commit bcf2be9
    IMG[image/media] --> P0[API BaseRenderer<br/>P0 LRU sender]
    P0 -->|cold: real data<br/>hot: data=None| IP[InputProcessor<br/>MultiModalFeatureSpec]
    IP -->|ZMQ EngineCoreRequest| PP[EngineCoreProc.preprocess_add_request]
    PP --> P1[Core P1 receiver<br/>get_and_update_features]
    P1 -->|restore data before Request| REQ[Request]
    REQ --> ECM[EncoderCacheManager<br/>identifier refs and slots]
    ECM -->|miss: scheduled encoder input| ENC[UniProc runner embed_multimodal]
    ENC --> WC[runner encoder_cache<br/>identifier to tensor]
    ECM -->|hit: skip encoder| WC
    WC --> G[gather by mm_position]
    TOK[text token embeddings] --> MIX[embed_input_ids]
    G --> MIX
    MIX --> DEC[decoder forward and KV]
    SHMS[SHM P0 sender<br/>wire address] -.SHM config, no Core P1.-> SHMR[WorkerWrapperBase receiver<br/>_apply_mm_cache]
    SHMR -.real data before execute.-> ENC
    click IP "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/input_processor.py" "v0.18.0 InputProcessor source"
    click P0 "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/renderers/base.py" "v0.18.0 BaseRenderer P0 source"
    click P1 "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/multimodal/cache.py" "v0.18.0 multimodal cache source"
    click ECM "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/core/encoder_cache_manager.py" "v0.18.0 EncoderCacheManager source"
    click ENC "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/worker/gpu_model_runner.py" "v0.18.0 default GPU runner source"
```

```mermaid
sequenceDiagram
    %% pinned: vLLM v0.18.0, commit bcf2be9
    participant P0 as API P0 sender
    participant Z as ZMQ wire
    participant P1 as Core P1 receiver
    participant S as Core Scheduler
    participant E as EncoderCacheManager
    participant W as UniProc Runner
    participant D as Decoder
    alt LRU cold item
        P0->>P0: process + cache data/order
        P0->>Z: feature(data, hash, identifier, position)
        Z->>P1: EngineCoreRequest
        P1->>P1: get_and_update_features inserts data
    else LRU hot item
        P0->>P0: sender hit + mirrored LRU update
        P0->>Z: feature(data=None, hash, identifier, position)
        Z->>P1: EngineCoreRequest
        P1->>P1: get_and_update_features restores data
    end
    P1->>S: Request only after restoration
    S->>E: can_allocate / is_cached(identifier)
    alt cold encoder output
        E-->>S: allocate encoder slot
        S->>W: scheduled_encoder_input
        W->>W: embed_multimodal and cache tensor
    else encoder cache hit
        E-->>S: cached; no encoder work
    end
    W->>W: gather embedding by position
    W->>D: fused input embeddings
    D-->>W: hidden states
    S->>E: free reference when safe
    S->>W: freed hash when tensor must be dropped
```

第一图依据锁定 [`BaseRenderer`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/renderers/base.py)、[`multimodal/cache.py`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/multimodal/cache.py)、[`EngineCoreProc`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/core.py) 与 [`WorkerWrapperBase`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/worker/worker_base.py) 区分 LRU/SHM；第二图显示 LRU P0/P1 冷热对称更新。encoder 后半段依据 `EncoderCacheManager` 与 `GPUModelRunner`。

## 源码入口

- `vllm/renderers/base.py::BaseRenderer.__init__`
- `vllm/multimodal/registry.py::MultiModalRegistry._get_cache_type/processor_cache_from_config/engine_receiver_cache_from_config/worker_receiver_cache_from_config`
- `vllm/multimodal/cache.py::MultiModalProcessorSenderCache/MultiModalReceiverCache/ShmObjectStoreSenderCache/ShmObjectStoreReceiverCache`
- `vllm/v1/engine/input_processor.py::InputProcessor.process_inputs`
- `vllm/v1/engine/core.py::EngineCoreProc.preprocess_add_request`
- `vllm/v1/worker/worker_base.py::WorkerWrapperBase._apply_mm_cache`
- `vllm/multimodal/inputs.py::MultiModalFeatureSpec`
- `vllm/v1/core/encoder_cache_manager.py::EncoderCacheManager`
- `vllm/v1/core/sched/scheduler.py::_try_schedule_encoder_inputs`
- `vllm/v1/worker/gpu_model_runner.py::_execute_mm_encoder/_gather_mm_embeddings`
- P0/P1 cache 与以上 pinned URL 见[来源登记表](../../reference/source-registry.md)。

## 实验

状态：`Syntax/Logic Checked`（消息与所有权）/ `Hardware Required`（真实 encoder）。用[调度模拟器](../../labs/scheduling_simulator/simulator.py)把图像 encoder 成本抽象成 arrival 前成本与一次受限资源，比较同图重复请求的冷/热假设；再用[Task 6 多模态问题清单](../04-from-problems-to-vllm/05-multimodal-and-distributed-problems.md)逐项标注“processor hit、encoder hit、prefix KV hit”三者。模拟器没有 multimodal cache，不可宣称真实命中率。

## 常见误区

- 图像只在 API server 处理一次；冷请求还需要 Worker 视觉 encoder。
- P0/P1 都在 frontend；LRU P0 在 API renderer，P1 在 `EngineCoreProc.preprocess_add_request()`。
- processor-cache 热命中仍在 ZMQ payload 发真实 data；LRU sender 命中发 `data=None`，由 P1 恢复。
- SHM 与 LRU 只是两种名字；SHM wire 发 address 且由 wrapper receiver 解引用，Core 无 P1。
- `EncoderCacheManager` 保存 embedding tensor；它保存 Core 侧元数据，tensor 在 Worker。
- 相同图片必然命中；identity 还受处理参数、模型/processor 语义与缓存配置约束。
- encoder cache hit 等于 KV prefix hit；两类 cache 的 key、内容和生命周期不同。
- 视觉 embedding 是额外 batch，不占 decoder 位置；它按 placeholder position 融入 decoder 序列。

## 参考资料

- vLLM v0.18.0 的 BaseRenderer、processor cache registry/cache、EngineCoreProc、WorkerWrapper、EncoderCacheManager 与 GPU runner 路径见[来源登记表](../../reference/source-registry.md)。
- 动机回看[多模态与分布式问题](../04-from-problems-to-vllm/05-multimodal-and-distributed-problems.md)；平台差异前看[执行栈总览](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)。
