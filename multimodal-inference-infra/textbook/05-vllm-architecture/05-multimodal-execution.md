# 多模态执行：三层缓存与 encoder—decoder 交接

## 学习目标

- 沿 canonical request `R` 追踪图像从 frontend processor 到 Worker encoder embedding 的完整路径。
- 区分 processor cache、Core encoder cache 与 Worker encoder tensor cache 的所有权和命中语义。
- 解释 multimodal placeholder/position 如何让视觉 embedding 在 decoder 输入中落位。

## 为什么存在

多模态 serving 不只是“在文本前拼图像”。图像下载/解码与 processor、视觉 encoder、decoder token/KV 属于不同成本域，也由不同进程保存状态。[Task 6 的多模态与分布式问题](../04-from-problems-to-vllm/05-multimodal-and-distributed-problems.md)给出动机；本章把它落到 vLLM `v0.18.0` / `bcf2be9` 的对象与消息。

继续使用单图请求 `R`：frontend 已得到媒体数据，模型 processor 将其变成视觉输入和 decoder placeholder。令视觉 embedding 占 `V` 个 decoder 位置。图中 CUDA runner 只是锁定版本的具体实现；[GPU/NPU 执行栈](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)会重新验证平台 encoder 与 cache 行为。

## 调用入口

`InputProcessor.process_inputs()` 把 frontend 的 `ProcessorInputs` 转成 `EngineCoreRequest`，其中每个媒体项用 `MultiModalFeatureSpec` 携带 `data`、`modality`、`identifier`、`mm_position` 与 `mm_hash`。这里 `mm_hash` 是 processor cache identity，`identifier` 是 encoder-output cache identity（可含 LoRA 前缀）；Core/Worker 源码内部常把后者局部变量也命名为 `mm_hash`。Core `Request.from_engine_core_request()` 建立请求；scheduler 的 `_try_schedule_encoder_inputs()` 决定本轮哪些 encoder input 真正执行，并由 `EncoderCacheManager` 管理引用、可用 slot 与可释放 identity。

Worker 的 `GPUModelRunner.execute_model()` 在需要时通过 `_execute_mm_encoder()` 调用 `model.embed_multimodal()`，把结果保存在 worker-local `encoder_cache[mm_hash]`；随后 `_gather_mm_embeddings()` 按 position 取出 embedding，并由 `model.embed_input_ids()` 与文本 token embedding 合成为 decoder 输入。

## 关键对象

| 层 | key / value | 所有者 | 命中后省掉什么 |
| --- | --- | --- | --- |
| Processor cache（P0/P1） | media/processor identity → processed input | API/frontend | 重复 media preprocessing 与 IPC payload（取决于配置） |
| `MultiModalFeatureSpec` | hash、position、modality、data | frontend→Core 消息 | 只是描述，不是缓存本体 |
| `EncoderCacheManager` | `feature.identifier` 的引用与 slot 元数据 | Engine Core | scheduler 可跳过 encoder work |
| `encoder_cache` | `feature.identifier` → encoder embedding tensor | Worker/Runner | 复用真实 encoder 输出 |
| Prefix KV cache | decoder token block hash → KV blocks | Engine Core/Worker | 复用 decoder attention 的已计算前缀 |

前三类不等同于 prefix KV cache：复用图像 encoder embedding 不自动证明 decoder KV block 命中，反之亦然。cache identity 还必须绑定能影响结果的 processor/model 配置；权重或 processor 语义改变后沿用旧 hash 会造成静默错误。

## 执行时序

1. API server render chat template，并运行 processor，得到 token ids、图像输入、placeholder range 与 hash。
2. `InputProcessor` 形成 `EngineCoreRequest.mm_features`；Core request 保存 feature spec。
3. scheduler 只在 token budget 覆盖相应 multimodal position 时尝试调度 encoder input；它检查 `EncoderCacheManager`，为冷输入取得 encoder slot 并增加引用。
4. `SchedulerOutput` 把 scheduled encoder input ids 与数据发给 Worker。
5. Worker 执行 `embed_multimodal()`，把 tensor 写入 `encoder_cache[mm_hash]`；再按本轮 token position gather。
6. `embed_input_ids()` 把文本 embedding 与视觉 embedding 放到统一 decoder 序列，进入语言模型 forward。
7. 请求推进后，Core 可释放不再需要的 encoder 引用，并把 freed hashes 告知 Worker 删除 tensor；具体时机服从调度与缓存容量。
8. 相同图像的 `R2` 若 identity 命中，Core 可不再调度 encoder，Worker 直接 gather 既有 embedding；decoder KV 是否复用另行判断。

## 状态变化

冷请求的媒体状态依次为 `processed → described by feature spec → encoder scheduled → tensor cached → gathered → reference released`。Core 只持有“该 hash 是否占用 encoder cache slot”的元数据，Worker 才持有 embedding tensor；两侧通过 `scheduled_encoder_inputs` 和 `free_encoder_input_ids` 保持一致。

若 encoder cache 没有空间，request 可以保持等待，scheduler 不能只发 decoder token 而漏掉其所需 embedding。若 Worker 已被告知释放 hash，后续 Core 也不能假定 tensor 仍存在；这是一条跨进程一致性约束。

## 输出与观测

建议分别记录 media fetch/decode、processor、Core encoder-cache hit/miss、encoder execution、decoder Prefill 与 TTFT。把这些阶段合成一个“多模态耗时”会掩盖重复图片命中后到底省了哪一段。

图像 identity、processor cache hit 和 encoder cache hit 应作为低基数/受控字段观测，避免直接把原始 URL 或图像 hash 暴露为高基数标签。视觉 token/embedding 数 `V` 会影响 decoder Prefill，但不是原始像素数量。

## 图解

```mermaid
flowchart LR
    %% pinned: vLLM v0.18.0, commit bcf2be9
    IMG[image/media] --> PC[frontend processor cache P0/P1]
    PC --> IP[InputProcessor<br/>MultiModalFeatureSpec]
    IP --> ECM[Core EncoderCacheManager<br/>identifier refs and slots]
    ECM -->|miss: scheduled encoder input| ENC[Worker embed_multimodal]
    ENC --> WC[Worker encoder_cache<br/>identifier to tensor]
    ECM -->|hit: skip encoder| WC
    WC --> G[gather by mm_position]
    TOK[text token embeddings] --> MIX[embed_input_ids]
    G --> MIX
    MIX --> DEC[decoder forward and KV]
    click IP "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/engine/input_processor.py" "v0.18.0 InputProcessor source"
    click ECM "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/core/encoder_cache_manager.py" "v0.18.0 EncoderCacheManager source"
    click ENC "https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/worker/gpu_model_runner.py" "v0.18.0 default GPU runner source"
```

```mermaid
sequenceDiagram
    %% pinned: vLLM v0.18.0, commit bcf2be9
    participant F as Frontend Processor
    participant S as Core Scheduler
    participant E as EncoderCacheManager
    participant W as Worker Runner
    participant D as Decoder
    F->>S: mm feature(data, identifier, position)
    S->>E: can_allocate / is_cached(identifier)
    alt cold image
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

第一图直接依据锁定 [`MultiModalFeatureSpec`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/multimodal/inputs.py)、[`EncoderCacheManager`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/core/encoder_cache_manager.py) 与 [`GPUModelRunner`](https://github.com/vllm-project/vllm/blob/bcf2be96120005e9aea171927f85055a6a5c0cf6/vllm/v1/worker/gpu_model_runner.py)，第二图用同一锁定调用链展示冷/热分支；入口统一登记在[来源表](../../reference/source-registry.md)。

## 源码入口

- `vllm/v1/engine/input_processor.py::InputProcessor.process_inputs`
- `vllm/multimodal/inputs.py::MultiModalFeatureSpec`
- `vllm/v1/core/encoder_cache_manager.py::EncoderCacheManager`
- `vllm/v1/core/sched/scheduler.py::_try_schedule_encoder_inputs`
- `vllm/v1/worker/gpu_model_runner.py::_execute_mm_encoder/_gather_mm_embeddings`
- P0/P1 cache 与以上 pinned URL 见[来源登记表](../../reference/source-registry.md)。

## 实验

状态：`Syntax/Logic Checked`（消息与所有权）/ `Hardware Required`（真实 encoder）。用[调度模拟器](../../labs/scheduling_simulator/simulator.py)把图像 encoder 成本抽象成 arrival 前成本与一次受限资源，比较同图重复请求的冷/热假设；再用[Task 6 多模态问题清单](../04-from-problems-to-vllm/05-multimodal-and-distributed-problems.md)逐项标注“processor hit、encoder hit、prefix KV hit”三者。模拟器没有 multimodal cache，不可宣称真实命中率。

## 常见误区

- 图像只在 API server 处理一次；冷请求还需要 Worker 视觉 encoder。
- `EncoderCacheManager` 保存 embedding tensor；它保存 Core 侧元数据，tensor 在 Worker。
- 相同图片必然命中；identity 还受处理参数、模型/processor 语义与缓存配置约束。
- encoder cache hit 等于 KV prefix hit；两类 cache 的 key、内容和生命周期不同。
- 视觉 embedding 是额外 batch，不占 decoder 位置；它按 placeholder position 融入 decoder 序列。

## 参考资料

- vLLM v0.18.0 的 InputProcessor、EncoderCacheManager、scheduler 与 GPU runner 路径见[来源登记表](../../reference/source-registry.md)。
- 动机回看[多模态与分布式问题](../04-from-problems-to-vllm/05-multimodal-and-distributed-problems.md)；平台差异前看[执行栈总览](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)。
