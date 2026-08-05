# KV Cache：保存什么、何时增长、没有保存什么

## 学习目标

- 解释每层 K/V 的逻辑内存布局和连续张量载荷公式。
- 精确区分“token 已选择/append”与“token 已经 forward 写入 cache”。
- 说明 cache 是模型状态，而分配、淘汰与多请求管理属于更外层系统。

## 为什么存在

无 cache 时，第 `i` 步重算整个长度 `S+i` 的历史。cache 保存各 decoder layer 历史位置的 key/value，下一步只需为新输入位置算 Q/K/V，并让新 Q 读取历史 K/V。它减少重复计算，但不会保存 logits、采样结果、attention mask 或响应协议状态。

## 输入

逻辑每层 K/V 各为 `[B,H_KV,S_cache,D_head]`。Qwen2.5-VL 固定教学配置取 `B=1,L=28,H_KV=4,D_head=128,b=2 byte`；Prefill 教学长度 `480`。cached loop 接收 model 返回的 `past_key_values`，优先用 `get_seq_length()` 观测长度，也兼容 legacy layer K/V 的 `shape[-2]`；[Qwen2.5-VL adapter](../../labs/native_generation/qwen2_5_vl.py) 另保存 MRoPE `rope_deltas`，它不是 KV 内容。

## 计算过程

连续 dense 载荷为 `B×L×2×H_KV×S_cache×D_head×b`。Prefill forward 后 `S_cache=480`，载荷 `26.25 MiB`；它随后选择并 append `y1`，但 `y1` 尚未进入 cache。第一次 Decode 以 `y1` 和旧 cache 为输入，forward 后才有 `S_cache=481`，并从新 logits 选择 `y2`。

沿[五 token 时序例](../01-foundations/03-prefill-and-decode.md)：在 `y5` 已 emit、但从未回填的边界，cache 只含 prompt 与 `y1..y4`，所以 `S_cache=484`，不是 `485`。本 lab 的 `GenerationStep.cache_length` 正是在 forward 返回后读取，再 append 本轮新选择 token；append 不会偷偷增长 cache。

## 输出

model forward 输出更新后的 cache 对象；generation loop 保存引用并验证 `cache_after=cache_before+model_input_length`，否则立即失败。rich step trace 同时保存 before/after，而不序列化完整 K/V。缓存实际 allocator 占用可能包含对齐、元数据和工作区，不能用本章连续张量载荷冒充；本 lab 也没有跨请求分配/回收策略。

## 图解

```mermaid
flowchart TB
    C[cache object] --> L0[layer 0]
    C --> L1[layer 1]
    C --> LN[layer L-1]
    L0 --> K0[K<br/>B×H_KV×S_cache×D_head]
    L0 --> V0[V<br/>B×H_KV×S_cache×D_head]
    L1 --> K1[K<br/>同布局]
    L1 --> V1[V<br/>同布局]
    LN --> KN[K<br/>同布局]
    LN --> VN[V<br/>同布局]
    F[Decode forward 输入 y_i] --> U[每层 append 新 K/V<br/>S_cache + 1]
    U --> C
    C --> Z[返回 cache 后读取长度]
    Z --> Y[从 logits 选择 y_i+1<br/>此 token 尚未缓存]
    click C "../../labs/native_generation/generate.py#_cache_length" "查看 cache 长度观测"
    click F "../../labs/native_generation/generate.py#generate_cached" "查看 Decode forward"
    click U "../../labs/native_generation/generate.py#generate_cached" "cache 由模型更新"
    click Z "../../labs/native_generation/generate.py#_cache_length" "查看时点"
    click Y "../../labs/native_generation/sampling.py#greedy_token" "查看 token 选择"
```

图的上半部是 KV 内存布局，下半部锁定增长时点；相关节点链接到 cached loop 和 cache 长度函数。

## 源码入口

- cache loop 与观测：[generate.py](../../labs/native_generation/generate.py)
- Qwen2.5-VL cache/MRoPE adapter：[qwen2_5_vl.py](../../labs/native_generation/qwen2_5_vl.py)
- 字节公式：[shape_math.py](../../labs/common/shape_math.py)
- 固定形状：[tensor-shapes.md](../../reference/tensor-shapes.md)

## 实验

状态：`Syntax/Logic Checked`。fake cache 的 `get_seq_length()` 在 Prefill/Decode 后返回 `3,4,5`；另一个故意不增长的 fake 会触发 `cache length did not advance`，证明 stale cache 不能生成成功 trace。真实 Qwen cache shape/容量仍是 `Hardware Required`。

## 常见误区

- 把刚选出的 token 立即算入 cache；必须等它参加下一次 forward。
- 用 query head 数替代 KV head 数；GQA cache 只存 KV heads。
- 把公式结果写成实际设备显存占用；它不含 allocator 等开销。
- 把 cache 分配/淘汰策略说成模型权重计算图的自动行为。

## 参考资料

- 统一 cache 公式见[公式表](../../reference/formulas.md)。
- 官方 cache 语义与版本见[来源登记表](../../reference/source-registry.md)。
