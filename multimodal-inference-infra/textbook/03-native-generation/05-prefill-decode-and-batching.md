# Cached Generation：Prefill、Decode 与静态 Batch

## 学习目标

- 逐行追踪 full-context Prefill 到 single-token Decode 的切换。
- 对齐 `sequence`、完整 attention mask、`model_input`、`cache_position` 与 cache 长度。
- 量化静态 padding 与同步结束造成的空算。

## 为什么存在

cached loop 保留 naïve loop 的生成语义，只改变下一轮 model input：Prefill 处理所有未缓存上下文，之后 Decode 只处理上轮新选择且尚未缓存的 token。这个优化一旦漏传完整 mask、旧 cache 或正确 position，就可能得到 silent wrong answer。

## 调用入口

`generate_cached(model,input_ids,attention_mask,max_new_tokens,eos_token_id)` 保留原有教学接口；`generate_cached_result(...,adapter=...)` 返回 rich steps 与明确 stop reason。[run_canonical_qwen.py](../../labs/native_generation/run_canonical_qwen.py) 读取固定请求、调用 processor，并使用 [Qwen25VLCachedAdapter](../../labs/native_generation/qwen2_5_vl.py) 完成真实 Qwen2.5-VL kwargs 管理。三者都是单请求/静态 batch 本地 loop，不接收运行中到达的新请求。

## 关键对象

- `sequence`：完整 prompt + 已选 token，用于最终输出和追加位置。
- `model_input`：Prefill 时等于完整 prompt；之后只等于上轮 `next_token:[B,1]`。
- `mask`：即便 Decode 只送一个 token，也覆盖全部可见历史并每步增长。
- `cache_start/cache_position`：Prefill 为 `0..S-1`；之后为当前未缓存 token 的单个绝对位置。
- `cache`：model forward 返回的新状态，长度在下一 token 被选择前读取。
- `Qwen25VLCachedAdapter`：只对 `model_type=qwen2_5_vl` 生效。Prefill 保留 `pixel_values/image_grid_thw/mm_token_type_ids` 并用 `get_rope_index` 取得三轴位置与 delta；Decode 删除全部视觉字段，以 delta 与单个 cache position 构造 `[3,B,1]`。
- `CachedGenerationResult`：保留生成序列、generated IDs、逐步 rich trace 和 `eos|max_new_tokens`；不能用“循环自然退出”代替 stop reason。

## 执行时序

1. Prefill：`model_input=[B,S]`、mask `[B,S]`、cache `None`、positions `0..S-1`；model 返回 `[B,S,V]` logits 与长度 `S` 的 cache，loop 再切最后位置 `[B,V]`。
2. 选择 `y1`，append token/mask，记录 `position=S,cache_length=S`；EOS 才在 append 后检查。
3. Decode 1：`model_input=y1:[B,1]`、完整 mask `[B,S+1]`、旧 cache 长 `S`、position `[S]`；forward 后 cache 长 `S+1`，选择 `y2`。
4. 重复直到所有 batch row 同轮 EOS 或预算耗尽。当前最小 lab 不单独冻结先结束的 row；异步 EOS 的生产 batch 需要 per-row finished mask，本例测试让各 row 同步结束。

对固定 Qwen2.5-VL 请求，上述步骤还有两个强制不变量：视觉 processor kwargs 只出现在第 1 步；Decode 的 `position_ids` 由 adapter 保存的 Prefill `rope_deltas` 和当前 cache position 推进。实现不声称这些字段适用于未经测试的其他 Qwen 版本。

## 状态变化

| forward | model input 长度 | forward 前 cache | forward 后 cache | 选择/append 的 token |
| --- | ---: | ---: | ---: | --- |
| Prefill | `480` | `0` | `480` | `y1`（尚未缓存） |
| Decode 1 | `1` | `480` | `481` | `y2`（尚未缓存） |
| Decode 2 | `1` | `481` | `482` | `y3`（尚未缓存） |

静态 batch 先**左 pad**到本批最大输入长度。若两条序列有效长度为 `480` 和 `320`，tensor shape 是 `[2,480]`，短序列的 mask 是 `160 zeros + 320 ones`，所以每行最后一列都是有效 prompt token，新 token 继续追加为相邻的 `1`。padding 不是输入 token 业务计数，却仍可能占张量存储/算子工作。本 API 明确拒绝 `ones + trailing zeros` 的右 padding，因为它会让 `logits[:,-1,:]` 选中 pad 位置，并在 append 后形成不连续 `1…0…1` mask。若输出预算分别为 `5`、`2`，锁步执行还需对完成状态作显式处理；不能把 pad/EOS 当普通有效 token。

## 输出与观测

通用测试期望 cached 输入长度 `3,1,1`、完整 mask 长度 `3,4,5`、positions `[0,1,2],[3],[4]`、step cache 长度 `3,4,5`，并与 naïve 输出 token 完全一致。Qwen boundary 测试还要求 Prefill/Decode 的 position shape 为 `[3,1,4]→[3,1,1]`、Decode input `[1,1]`、视觉 key 集为空，并保存最终 IDs/text/stop reason。runner 同时记录八项 pinned baseline evidence；成功执行若出现 override、resolved commit 缺失/不匹配、framework/model 边界或固定图片摘要漂移，验证状态降为 `Syntax/Logic Checked`。即使为 `Verified`，也只证明 pinned 生成路径，不含 accelerator identity；CUDA/NPU 仍需 backend/device 证据。`elapsed_ms` 仍不是服务 TTFT/ITL：它没有队列、emit 和 done 边界。

## 图解

```mermaid
flowchart TD
    V[校验 input/mask/budget] --> I[model_input = full prompt<br/>cache = None]
    I --> P[按 cache_start..position-1<br/>构造 cache_position]
    P --> F[model forward<br/>use_cache=True]
    F --> L[末位置 logits]
    L --> G[greedy_token]
    G --> C[读取 returned cache length]
    C --> A[append token + full mask]
    A --> R[记录 GenerationStep]
    R --> E{所有 row EOS?}
    E -->|否| D[model_input = latest token<br/>cache_start = observed length]
    D --> P
    E -->|是| O[返回]
    click V "../../labs/native_generation/generate.py#_validate_generation_inputs" "查看输入校验"
    click I "../../labs/native_generation/generate.py#generate_cached" "查看 Prefill 初始化"
    click P "../../labs/native_generation/generate.py#_new_positions" "查看 position"
    click F "../../labs/native_generation/generate.py#generate_cached" "查看 cached forward"
    click G "../../labs/native_generation/sampling.py#greedy_token" "查看 greedy"
    click C "../../labs/native_generation/generate.py#_cache_length" "查看 cache 长度"
    click A "../../labs/native_generation/generate.py#_append_attention" "查看 mask append"
    click E "../../labs/native_generation/generate.py#_all_tokens_equal" "查看 EOS"
```

```mermaid
sequenceDiagram
    participant L as generate_cached
    participant M as native model forward
    participant P as greedy_token
    L->>M: Prefill input S, mask S, cache None, positions 0..S-1
    M-->>L: logits B×S×V, cache length S
    L->>L: slice last logits B×V
    L->>P: last logits B×V
    P-->>L: y1; append token/mask; EOS check
    L->>M: Decode input y1, mask S+1, old cache, position S
    M-->>L: logits B×1×V, cache length S+1
    L->>P: last logits B×V
    P-->>L: y2; append token/mask; EOS check
    link L: generate_cached @ ../../labs/native_generation/generate.py#generate_cached
    link P: greedy_token @ ../../labs/native_generation/sampling.py#greedy_token
```

```mermaid
flowchart LR
    A[request A<br/>480 valid] --> PAD[static batch tensor<br/>2×480]
    B[request B<br/>160 left pad + 320 valid] --> PAD
    PAD --> MASK[attention mask<br/>A: 480 ones<br/>B: 160 zeros + 320 ones]
    MASK --> STEP[同步 Prefill/Decode steps]
    STEP --> W[left-padding work + finished-row work<br/>必须单独识别]
    click PAD "../../labs/native_generation/generate.py#_validate_generation_inputs" "查看 batch shape 校验"
    click MASK "../../labs/native_generation/generate.py#_append_attention" "查看完整 mask 增长"
    click STEP "../../labs/native_generation/generate.py#generate_cached" "查看静态 batch loop"
```

三图分别给出逐行 cached loop、Prefill/Decode 时序和静态 batch padding；节点链接到具体 lab 函数。

```mermaid
sequenceDiagram
    participant R as canonical runner
    participant A as Qwen25VLCachedAdapter
    participant L as generate_cached_result
    participant M as Qwen2.5-VL
    R->>A: actual processor tensors
    R->>L: IDs/mask + adapter + greedy budget
    L->>A: prepare Prefill
    A->>M: full IDs + vision/grid/type + 3D positions
    M-->>L: logits + cache length S
    L->>A: observe rope delta; choose y1
    L->>A: prepare Decode y1
    A->>M: y1[B,1] + full mask + past + position[3,B,1]
    Note over A,M: no pixel/grid/type kwargs
    M-->>L: logits + cache length S+1
    L-->>R: IDs + per-step state + explicit stop reason
```

**图 3-8　Qwen2.5-VL 专用 Prefill/Decode kwargs。** adapter 是模型版本边界；cached loop 只负责阶段与状态守恒。

## 源码入口

- cached loop：[generate.py](../../labs/native_generation/generate.py)
- Qwen2.5-VL adapter：[qwen2_5_vl.py](../../labs/native_generation/qwen2_5_vl.py)
- 固定请求 runner：[run_canonical_qwen.py](../../labs/native_generation/run_canonical_qwen.py)
- 对照测试：[test_generation.py](../../tests/test_generation.py)
- Qwen 边界测试：[test_qwen_canonical_generation.py](../../tests/test_qwen_canonical_generation.py)
- 指标边界：[metrics.md](../../reference/metrics.md)

## 实验

状态：`Syntax/Logic Checked`。运行 `.venv/bin/python -m pytest tests/test_generation.py tests/test_qwen_canonical_generation.py -v`。测试用 production adapter 加 deterministic fake model/processor 穿过真实状态机，不只断言 mock 调用；真实权重执行仍为 `Hardware Required`。

## 常见误区

- Decode 只送新 token，所以 mask 也只长 `1`；本 lab 保留完整可见历史 mask。
- 首 token 来自“Decode”；它来自 Prefill 返回的末位置 logits。
- 选出 token 就把 cache 长度加一；cache 只随下一次 forward 增长。
- 静态 batch 中一个 row EOS 就停止全批；停止策略必须明确是“全部结束”还是 per-row finished。
- 把图中的左 padding 任意换成右 padding；本 loop 固定取最后位置 logits 并会拒绝右 padding。
- 把 Qwen2.5-VL adapter 称为所有 Qwen 版本的通用 generation adapter；其他版本必须重新核验 processor、position 与 forward 契约。

## 参考资料

- Prefill/Decode 与 KV 公式见[公式表](../../reference/formulas.md)。
- 术语和官方 cache 依据见[来源登记表](../../reference/source-registry.md)。
