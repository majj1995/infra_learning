# 多模态 Encoder 复用与多卡通信边界

## 学习目标

- 区分 processor/IPC cache、encoder-output cache 与文本 Prefix Cache 三条复用路径。
- 从“单卡放不下/吞吐不够”推导并行边界，而不是默认多卡更快。
- 为 GPU/NPU 分别列出必须实测的缓存一致性与 collective 风险。

## 为什么存在

[原生生成基线](../03-native-generation/05-prefill-decode-and-batching.md)只对语言生成 loop 做调度抽象；真实 VLM 请求在语言 Prefill 前还有媒体解析、processor、vision/audio encoder 和融合。processor 产出的 `MultiModalKwargsItem` 在进程间传递，与 encoder 产出的 vision embeddings 是不同对象：前者命中可避免重复处理/IPC payload，后者命中才跳过 encoder compute。模型或 KV 放不进一张卡时又必须切分，但 tensor/pipeline parallel 会引入 collective 或 stage bubble。这些问题都不能靠“扩大 continuous batch”自动消失。

## 输入

复用 workload 包含相同媒体身份的多轮问答、不同文本 suffix、模型/权重 revision、processor 参数、LoRA、媒体尺寸与并发到达。容量 workload 选择单卡确实放不下的模型/峰值 KV；可比性能 workload 则另选能在单卡与目标多卡拓扑都运行的模型。分布式身份还包括设备数、节点拓扑、TP/PP 配置和通信后端。三类 workload 不混成一个 2×2。

## 计算过程

### 问题到机制案例

| 推导项 | 本案例 |
| --- | --- |
| Baseline path | 原生 VLM 每请求执行 processor→vision encoder→merge→language Prefill/Decode；[原生 generation loop](../03-native-generation/05-prefill-decode-and-batching.md)不保存跨请求 encoder outputs，也只假设一个执行设备。 |
| Workload | 复用：N 个请求复用同一媒体身份但问题不同，并固定一个可运行拓扑。容量：大模型/峰值 KV 单卡 OOM。性能：另一个模型在单卡与 TP×PP 拓扑都可运行。 |
| Metric | processor cache hit/processor time/P0→P1 bytes；encoder cache hit/encoder runs/time/free slots/evictions；再分别报 TTFT/E2E、峰值内存、collective bytes/time、stage idle 与 goodput。 |
| Root cause | processed kwargs 的跨进程复用、encoder tensor 的跨请求生命周期原本未区分；模型/激活/KV 切分后又产生新的通信依赖。 |
| vLLM design objective | 分别管理 processor/IPC 结果与 encoder outputs 的身份、容量和淘汰；在每个 PP stage 内建立 TP group，并显式暴露 stage 间传输成本。 |
| Data structure | 层 A：P0 metadata/P1 `MultiModalKwargsItem` 与 prompt updates 的镜像 LRU；层 B：core `EncoderCacheManager` 的 mm identity→request refs/freeable embed slots，加 worker/model runner 的 mm hash→tensor store；分布式：每个 PP stage 自己的 TP group。 |
| Algorithm | 层 A hit 复用 processed kwargs并省去完整 IPC payload；层 B hit 增加 request reference 并从 runner tensor store取 embedding，miss 预留 embed slots、执行 encoder、写 tensor，淘汰时 scheduler 把 freed hashes通知 worker；每个 PP stage 内做 TP collective，stage 间传 activation。 |
| Trade-off | 两层 cache 各占 host/device 容量并有独立一致性/淘汰成本；并行扩大容量/潜在吞吐，却增加通信、同步、bubble 与运维复杂度。 |
| Failure boundary | processor identity/容量变化可导致层 A miss，却不等于 encoder miss；encoder identity、权重 reset、引用/slot 淘汰决定层 B；慢链路、负载不均、小 batch、跨节点拓扑可令多卡更慢。 |
| GPU/NPU consideration | vLLM core 目标不等于 vLLM-Ascend 已具备同一实现；GPU 的 NCCL/NVLink/PCIe 与 NPU 的 HCCL/片间链路、算子/图支持必须按版本分别验证。 |
| Comparison experiment | (A) processor/IPC cache on/off，固定 encoder cache 策略与拓扑；(B) encoder cache on/off，固定同一可运行拓扑、processor cache 与请求顺序；(C) 容量实验允许单卡 OOM 并只比较 fit/峰值容量；(D) 可比性能实验另用两种拓扑都可运行的模型，固定 cache、workload 与其余身份。 |

vLLM v0.18.0 的两层边界如下，不能用一个“mm cache hit”合并：

1. **Processor/IPC cache**：`vllm.multimodal.cache` 在 P0/P1 保持相同 key/eviction 顺序；缓存对象是 processor 已产生的 `MultiModalKwargsItem`/prompt updates（P0 可只留 size metadata）。IPC 模式下 P0 hit 清空 item payload，P1 从自己的 cache 恢复 processed kwargs。身份是 `mm_hash`，容量来自 processor cache 的 byte/LRU 预算，生命周期随 P0/P1 镜像 cache 淘汰。它直接减少 processor output 构造/传输，不能单凭该 hit 宣称 encoder 没运行。
2. **Encoder-output cache**：core `EncoderCacheManager` 按 multimodal identity 跟踪 request references、`num_free_slots` 与 `freeable` embed slots；实际 `torch.Tensor` 存在 worker/model runner 的 `encoder_cache[mm_hash]`。命中跳过对应 encoder compute，miss 才预留容量并执行 encoder；core 淘汰后通过 freed hashes 让 worker 删除 tensor，权重更新会 reset 防止 stale embedding。两层容量、生命周期与指标都不同。

官方并行指南支持分布式 TP/PP，并按模型能否放入单 GPU/单节点选择策略。本章只用这些事实解释目标，不展开完整请求调用链。

## 输出

正确输出首先是与无缓存参考路径一致的 token/质量结果。层 A 输出独立记录 processor hit/miss、processor 次数/时间、IPC bytes 和 host cache bytes；层 B 独立记录 encoder hit/miss、encoder 次数/时间、embed slots、eviction 与 device tensor bytes。容量实验把单卡 OOM 当合法结果，不伪造其 TTFT/吞吐；只有两种拓扑都成功的性能实验才比较延迟、goodput、rank 级内存和通信。

## 图解

```mermaid
flowchart LR
    RAW[media input + processor identity] --> PC{Layer A processor/IPC cache}
    PC -->|miss| PROC[run processor; build MultiModalKwargsItem]
    PROC --> IPC[send item P0 to P1 and mirror cache]
    PC -->|hit| REUSEP[reuse processed kwargs; omit full IPC payload]
    IPC --> EC{Layer B EncoderCacheManager identity hit}
    REUSEP --> EC
    EC -->|miss + slots| ENC[run vision/audio encoder]
    ENC --> STORE[model runner tensor store by mm hash]
    EC -->|hit + request ref| LOAD[load cached encoder tensor]
    STORE --> LM[language Prefill and Decode]
    LOAD --> LM
    EVICT[core eviction freed mm hash] --> DROP[worker removes tensor]
    RESET[weight update reset] --> DROP
    click PC "../../reference/source-registry.md" "查看 processor IPC cache 证据"
    click EC "../../reference/source-registry.md" "查看 EncoderCacheManager 证据"
```

```mermaid
flowchart LR
    IN[request batch] --> S0R0
    IN --> S0R1
    subgraph S0[PP stage 0 owns TP group 0]
        S0R0[stage 0 TP rank 0] <-->|stage 0 TP collective| S0R1[stage 0 TP rank 1]
    end
    subgraph S1[PP stage 1 owns TP group 1]
        S1R0[stage 1 TP rank 0] <-->|stage 1 TP collective| S1R1[stage 1 TP rank 1]
    end
    S0R0 -->|PP activation lane 0| S1R0
    S0R1 -->|PP activation lane 1| S1R1
    S1R0 --> OUT[logits and outputs]
    S1R1 --> OUT
    LINK[backend-specific collective and point-to-point transport] -.measure separately.-> S0R0
    click S0R0 "../../reference/source-registry.md" "查看 TP PP 官方依据"
```

第一图明确拆开 processed kwargs/IPC 与 encoder tensor 两层命中、容量和释放；第二图把 TP group 放在每个 PP stage 内，TP collective 只发生在 stage 内，PP activation 沿相邻 stage 传递，不声称 GPU 与 NPU 使用相同 collective 实现。

## 源码入口

- 纯 scheduling 对照：[simulator.py](../../labs/scheduling_simulator/simulator.py)
- 原生视觉 encoder 计算：[02-vision-encoder.md](../02-qwen-vl-native-model/02-vision-encoder.md)
- 固定请求身份：[canonical_request.py](../../labs/common/canonical_request.py)

## 实验

状态：`Hardware Required`。本章图与拆分实验矩阵已完成 `Syntax/Logic Checked`，但两层 cache 和 TP/PP 未在本 lab 执行。实验 A/B 固定同一可运行拓扑且一次只改变一层 cache；容量实验 C 允许单卡 OOM 并只报告容量结果；性能实验 D 必须保证两种拓扑都成功。所有实测固定媒体 bytes/hash、processor、权重 revision、请求顺序与 offered load，并做输出一致性检查。

## 常见误区

- Prefix Cache、processor/IPC cache 与 encoder-output cache 是同一个对象；三者分别复用语言 KV blocks、processed kwargs、encoder tensors。
- 相同 URL 就是相同媒体；内容、解码、resize、processor 和模型身份都可能改变结果。
- 多卡必然降低单请求延迟；collective、pipeline bubble 和小 batch 可抵消收益。
- vLLM 的 GPU 文档能证明 Ascend 行为；vLLM-Ascend、torch_npu、CANN/HCCL 必须独立取证。
- cache hit 后无需正确性回归；权重/processor 更新若未失效会产生 stale feature 风险。
- 单卡 OOM arm 也能与多卡比较 TTFT/吞吐；失败 arm 只能进入容量/失败统计，性能对照必须换成双方都可运行的 workload。

## 参考资料

- vLLM v0.18.0 processor/IPC cache、`EncoderCacheManager`、worker tensor store 与 Parallelism and Scaling 锁定依据见[来源登记表](../../reference/source-registry.md)。
- 模型原生 encoder 与融合边界回看[视觉编码器](../02-qwen-vl-native-model/02-vision-encoder.md)。
