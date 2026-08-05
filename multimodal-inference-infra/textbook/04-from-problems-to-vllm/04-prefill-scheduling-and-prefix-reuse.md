# Prefill 干扰、Chunked Prefill 与 Prefix Reuse

## 学习目标

- 观察长 Prefill 如何占满 iteration budget 并拉高运行中 Decode 的 ITL。
- 从预算约束推导 Chunked Prefill，而不是把它当孤立开关。
- 区分“切开计算”和“命中后跳过计算”，并说明 Prefix Cache 的正确性键与 miss 边界。

## 为什么存在

Prefill 可并行处理多个 prompt token，单次工作量远大于每请求一个 token 的 Decode。新长 prompt 若独占一次 forward，已在生成的请求会出现 token 间隔尖峰。把 Prefill 切块能让出预算，却仍会重复计算相同文档前缀；Prefix Cache 命中才可能跳过已缓存的完整 KV blocks。两个机制解决不同问题。

## 调用入口

教学入口仍是 `TimelineEvent.phase` 和每 step token 总量。vLLM v0.18.0 的 `SchedulerConfig` 把 `max_num_batched_tokens` 定义为单 iteration 最大 token 数，并说明 Chunked Prefill 可依据剩余 budget 切分；Prefix Cache 的官方设计以父 hash、block tokens 与额外 hashes 组成 block key，且只缓存完整 blocks。锁定源码 `KVCacheManager.get_computed_blocks` 还把最大 hit 限制为 `request.num_tokens-1`：即使全部 prompt block 可命中，也必须重算末 token 取得 logits；受 block 对齐约束时会重算整个末 block。

## 关键对象

- iteration token budget：本轮所有请求共享。
- partial Prefill progress：长 prompt 已执行/剩余 token 数。
- KV block hash：父 block hash + 当前 block tokens + LoRA/多模态输入/cache salt 等额外身份。
- cached/full/free block 状态：区分命中复用、miss 分配与淘汰候选。

### 问题到机制案例

| 推导项 | 本案例 |
| --- | --- |
| Baseline path | [原生 cached loop](../03-native-generation/05-prefill-decode-and-batching.md)在一次调用中完整 Prefill；静态 batch 不能把运行中 Decode 与后到长 Prefill 按服务预算协调。 |
| Workload | A 正在逐 token Decode；B 到达且有长 prompt；C 随后到达并与 B 共享长文档的完整 block 前缀。 |
| Metric | A 的 ITL/P99、B/C 的 TTFT、每 iteration scheduled tokens、prefix hit tokens/blocks、recompute tokens 与 goodput。 |
| Root cause | 不切分的 B 可占满设备；即使切分，C 的相同前缀仍会重复算 Prefill。 |
| vLLM design objective | 在固定 iteration budget 内协调 Decode 与部分 Prefill；对身份完全匹配的完整 KV blocks 复用结果。 |
| Data structure | per-request scheduled-token 字典与 Prefill progress；hash→KV block 的 cache 表、block table 和引用/淘汰状态。 |
| Algorithm | 先为需保护的 Decode 留预算，再把 B Prefill 切入剩余预算；C 到达时逐 block 计算链式 hash。普通 miss 从首个 miss 继续；full hit 也以 `num_tokens-1` 为上限并向 block 边界对齐，重算末 token或整个末 block后才能取得 logits。 |
| Trade-off | 小 chunk 改善交互性但增加 iteration/调度开销；cache 节省计算但占 KV 容量、产生 hash/淘汰成本并要求严格身份隔离。 |
| Failure boundary | 独特/变化前缀、未满 block、cache eviction、salt/LoRA/多模态 hash 不同都会 miss；所谓 full hit 也不是零 Prefill work，至少末 token、当前对齐限制下可能整个末 block需重算；高 offered load 下 Decode 仍可拥塞。 |
| GPU/NPU consideration | Prefill/Decode 的算子效率与图 shape 偏好不同；GPU/NPU 上 chunk 大小、cache block size、编译复用和内存带宽需分别扫参。 |
| Comparison experiment | 四组：整段/no-cache、chunk/no-cache、整段/cache、chunk/cache；同 workload 报 A ITL、B/C TTFT、吞吐、`cache_hit_tokens` 与 `recompute_tokens=prompt_tokens-cache_hit_tokens`。full-hit arm 的 recompute 不得记 0。 |

## 执行时序

先测无切分：B 的长 Prefill 占据一个大执行窗口，A 的下一 Decode 只能等待。再施加 token budget：每 iteration 为 A 安排一个 Decode token，剩余份额给 B 的 partial Prefill。C 到达后不按字符串相似度猜测，而是按完整 block 的链式身份逐块查 cache。若所有 block hash 都可命中，manager 仍把 hit 上限裁到 `num_tokens-1`；由于 computed tokens 当前必须 block-size aligned，裁掉 1 token 可能使整个最终 full block退出命中集合。该块重新 forward 后才从最后位置 logits 产生首输出。

## 状态变化

- B：`waiting → partial prefill → running decode → finished`。
- B 的完整 KV block：`allocated → computed → cacheable`。
- C：命中的完整 blocks 进入已计算进度；首个 miss/partial block 仍需执行 Prefill；全 block 命中也保留末 token/末 block重算状态以取得 logits。
- 淘汰只释放无活动引用的缓存容量；真实 vLLM 对象和时序留到下一篇按源码展开。

## 输出与观测

调度输出必须让每 step 总 tokens 不超预算；cache 输出必须同时报告 hit、miss 和 recompute，不能只报“已启用”。`recompute_tokens` 以实际未计入 `num_computed_tokens` 的 prompt tokens 为准，full hit 也大于 0。延迟对照按[指标规范](../../reference/metrics.md)记录真实 emit/done 事件。命中率高但 TTFT 不降可能说明末块重算、hash/输入处理、内存压力、kernel 或排队成为新瓶颈。

## 图解

```mermaid
sequenceDiagram
    participant A as request A Decode
    participant B as request B long Prefill
    participant X as device iteration
    A->>X: decode token
    B->>X: unchunked full Prefill
    Note over X: 长 Prefill 执行窗口
    A-->>X: next Decode waits
    X-->>A: delayed token and ITL spike
```

```mermaid
flowchart LR
    T[iteration budget 8] --> D[A Decode 1]
    D --> R[remaining 7]
    R --> P1[B Prefill chunk 7]
    P1 --> N[next iteration]
    N --> D2[A Decode 1]
    D2 --> P2[B next chunk up to 7]
    click T "../../labs/scheduling_simulator/simulator.py#_simulate" "查看全局预算教学规则"
```

```mermaid
flowchart TD
    C[C prefix blocks] --> H1{block 1 hash hit}
    H1 -->|yes| H2{block 2 hash hit}
    H2 -->|yes, apparent full hit| CAP[cap hit at num_tokens minus 1]
    CAP --> ALIGN[align computed tokens to block boundary]
    ALIGN --> USE[reuse earlier complete KV blocks]
    USE --> LAST[recompute last token or entire final block]
    LAST --> LOGITS[obtain logits and sample first output]
    H2 -->|no| MISS[prefill from first miss]
    H1 -->|no| FULL[full prefill]
    PART[partial final block] --> NC[not cacheable as full block]
    SALT[LoRA MM hash cache salt differs] --> MISS
    click H1 "../../reference/source-registry.md" "查看 Prefix Cache 官方证据"
```

三图依次隔离 blocking、预算切分和 hit/miss；不能把“chunked”与“cached”合并成一个不可证伪的优化标签。

## 源码入口

- token budget 教学模型：[simulator.py](../../labs/scheduling_simulator/simulator.py)
- 调度不变量测试：[test_scheduler_simulator.py](../../tests/test_scheduler_simulator.py)
- 统一指标：[metrics.md](../../reference/metrics.md)

## 实验

状态：`Syntax/Logic Checked`。本地测试覆盖 budget 与 model-input work 守恒；Prefix hit/miss/full-hit 图和四组实验为源码核对后的逻辑设计，未实现 vLLM cache。full-hit 口径必须保留末 token/末 block recompute。真实 GPU/NPU 的 ITL、TTFT、cache hit、KV 容量与吞吐均为 `Hardware Required`。

## 常见误区

- Chunked Prefill 减少总 Prefill FLOPs；miss 时只是重排计算时机。
- Prefix Cache 能加速 Decode；它主要跳过命中 prompt blocks 的 Prefill 计算。
- 文本相同就一定命中；block 边界、父 hash 与额外身份必须一致。
- 缓存所有尾部 partial block；v0.18.0 官方设计说明只缓存完整 blocks。
- 所有完整 block 命中就能零 Prefill；v0.18.0 锁定源码仍需重算末 token，block 对齐时可能重算整个末 block。
- 只看平均 ITL；Prefill 干扰通常要看分位数和逐 token 原始事件。

## 参考资料

- vLLM v0.18.0 SchedulerConfig、V1 scheduler、Prefix Cache 设计与 `KVCacheManager.get_computed_blocks` 锁定源码见[来源登记表](../../reference/source-registry.md)。
- TTFT/ITL/TPOT/E2E 与 goodput 规则见[指标规范](../../reference/metrics.md)。
