# 从连续 KV 预留到 Paged KV

## 学习目标

- 从[原生 KV cache](../03-native-generation/04-kv-cache.md)的单请求载荷推导多请求 allocator 问题。
- 区分逻辑 token 顺序、物理 KV block 与 attention kernel 的访问布局。
- 说明 paged KV 减少哪些浪费、又不能消除哪些容量风险。

## 为什么存在

[原生生成基线](../03-native-generation/05-prefill-decode-and-batching.md)只持有一个 model 返回的 cache 对象，没有回答多请求如何共享有限设备内存。若每个请求预留一段 `max_model_len` 连续空间，短请求会留下大块未用容量；若每次增长都搬迁连续区，又引入复制和外部碎片。异步到达/完成令长度分布不断变化，这个问题会直接限制可并发 batch 数。

## 调用入口

baseline 从 `generate_cached` 的 `past_key_values` 开始：逻辑上每次 Decode 增长一个位置。服务层需要在 forward 前把逻辑位置映射到已分配的物理 KV 存储，并在请求完成后回收；这不是 model forward 自动提供的能力。

## 关键对象

- 逻辑 block：一个请求按 token 顺序切成固定大小块。
- 物理 block：设备 KV pool 中可分配的槽位。
- block table：`request logical block index → physical block id`。
- free list/reference state：决定分配、共享与回收；具体对象结构留到完整架构篇。

### 问题到机制案例

| 推导项 | 本案例 |
| --- | --- |
| Baseline path | 原生 `generate_cached` 只保存逐请求动态 cache；没有跨请求 pool 或回收接口。 |
| Workload | 并发请求最终长度高度离散，且完成顺序与到达顺序不同；对照“每请求预留 max length”与“按 block 逐需分配”。 |
| Metric | 业务 KV bytes、allocator reserved bytes、可容纳并发数、内部/外部碎片、KV OOM；不得只报一个“显存利用率”。 |
| Root cause | 连续预留把未知未来长度当已占用，连续增长又要求找到/搬迁更大区域。 |
| vLLM design objective | 将逻辑连续上下文与物理非连续存储解耦，让 KV 容量按固定 block 增长并可及时回收/复用。 |
| Data structure | KV block pool、per-request block table、free block queue；v0.18.0 PagedAttention 文档给出的 K/V cache 第一维是 `num_blocks`。 |
| Algorithm | 需要新 token 容量时取得物理 block、更新映射；attention 按 block table 访问；完成时归还不再引用的 block。 |
| Trade-off | 减少预留和外部碎片，代价是最后一块内部碎片、映射元数据、间接寻址与专用 kernel/后端支持。 |
| Failure boundary | 物理 pool 仍有限；长上下文/高并发仍会 OOM，块太大浪费、太小增加表和调度开销，不能宣称“零浪费”。 |
| GPU/NPU consideration | CUDA 与 CANN attention kernel、对齐、DMA/访存和 block size 约束可能不同；逻辑 block 思想可迁移，kernel 性能结论不可直接迁移。 |
| Comparison experiment | 固定长度分布，分别计算 `reserved-business`、峰值并发和 OOM 点；再在 GPU/NPU 采集真实 allocator/KV 计数器与 token throughput。 |

## 执行时序

请求进入时不必一次预留未来最大长度。Prefill/Decode 需要新容量时，cache manager 查已有 block 的空位；不足则从 pool 分配新物理 block并把 id 追加到 block table。model runner 根据映射构造 attention 所需元数据。请求结束只回收其不再共享的 block。

## 状态变化

例：block size 为 4，逻辑 token `0..9` 需要 3 个物理 block。映射可以是 `[logical0→P7,logical1→P2,logical2→P9]`；逻辑顺序没有改变，物理地址不必相邻。最后 `P9` 只使用 2/4 slots，这是内部碎片，不应隐藏。

## 输出与观测

输出不是新的模型 tensor 语义，而是“本 iteration 的逻辑 token 能找到物理 K/V”。需要同时记录 block pool 总量、free/used、每请求 block 数、共享引用和分配失败原因。[连续张量 KV 公式](../01-foundations/03-prefill-and-decode.md)仍表示业务载荷，不等于 allocator reserved bytes。

## 图解

```mermaid
flowchart LR
    subgraph C[Contiguous reserve]
        CA[request A used] --- CAX[A unused reserve]
        CB[request B used] --- CBX[B unused reserve]
        CC[request C needs larger run] --> CF[外部碎片或搬迁]
    end
    subgraph P[Paged KV pool]
        L0[A logical block 0] --> P7[physical 7]
        L1[A logical block 1] --> P2[physical 2]
        B0[B logical block 0] --> P5[physical 5]
        FREE[free list] --> P9[physical 9]
    end
    C -->|解耦逻辑与物理| P
    click C "../../labs/native_generation/generate.py#generate_cached" "查看单请求 cache baseline"
    click P "../../reference/source-registry.md" "查看 paged KV 官方证据"
```

图只表达映射与碎片来源，不表示具体 vLLM 内存地址或某后端 kernel 排布。

## 源码入口

- 单请求 cache baseline：[generate.py](../../labs/native_generation/generate.py)
- 调度压力模型：[simulator.py](../../labs/scheduling_simulator/simulator.py)
- KV 公式与边界：[formulas.md](../../reference/formulas.md)

## 实验

状态：`Syntax/Logic Checked`。手算长度 `[2,5,10]`、block size `4` 时 paged 需要 `1+2+3=6` blocks，其中最后块未用 slots 为 `2+3+2=7`；连续 max-length 预留的浪费需按明确预留长度另算。真实 allocator、OOM 和 kernel 性能为 `Hardware Required`。

## 常见误区

- PagedAttention 就是操作系统虚拟内存；这里只借用分块映射思想，不等同于 CPU page fault 机制。
- block table 改变 token 顺序；它只改变物理位置映射。
- paged KV 消除全部碎片/OOM；最后块、元数据和有限 pool 仍存在。
- 把历史 PagedAttention 文档当当前完整源码；v0.18.0 页面明确标注原论文说明不覆盖全部当前代码。

## 参考资料

- vLLM v0.18.0 PagedAttention layout 与其历史文档边界见[来源登记表](../../reference/source-registry.md)。
- KV 载荷公式见[公式表](../../reference/formulas.md)。
