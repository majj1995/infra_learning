# Qwen2.5-VL 模态融合与 MRoPE：同一序列、三条坐标轴

> **范围与状态。** 本章描述 Transformers `v5.9.0` 原生 `Qwen2_5_VLModel` 的 embedding 替换和 3D position ID；不把 vLLM 的多模态输入缓存或调度算进模型 forward。静态源码为 `Syntax/Logic Checked`，真实张量为 `Hardware Required`。

## 学习目标

- 解释 Qwen2.5-VL 的“融合”是视觉占位位置上的 embedding 替换，而不是额外 cross-attention。
- 推导 `position_ids:[3,B,S]` 中时间、高度、宽度三轴的含义。
- 区分序列位置数、MRoPE 坐标最大值和 KV Cache 长度。

## 为什么存在

视觉塔已输出与语言隐藏宽度相同的 `[N_visual,D_l]`，但 decoder 仍需要一条有序序列。融合层必须在不改变模板顺序的情况下，把 image token 的普通 embedding 换成视觉特征，并保证替换数完全相等。随后 MRoPE 给文本位置一维顺序、给视觉位置三维坐标，让同一个自注意力层既能读文本顺序又能区分图像行列。

## 输入

固定演算：`input_ids:[1,480]`，其中 image token mask 有 384 个位置；词嵌入 `inputs_embeds:[1,480,3584]`；视觉特征拼接为 `image_embeds:[384,3584]`；网格 `[[1,32,48]]`、merge `m=2`。

## 计算过程

### 组件 A：`get_placeholder_mask` 与 `masked_scatter`

- **为什么存在：** 建立模板中视觉位置和视觉塔输出的确定一一映射，并在不改变总序列长度的情况下完成 early fusion。
- **输入与形状：** `input_ids:[B,S]`、`inputs_embeds:[B,S,D_l]`、`image_features:[N_visual,D_l]`。
- **运算与公式：** `M=(input_ids==image_token_id)`，扩展为 `[B,S,D_l]`；先验证 `sum(M)×D_l == numel(image_features)`，再 `E_fused=masked_scatter(E_text,M,E_image)`。
- **参数与计算量：** 本组件无参数；mask/scatter 约 `O(BSD_l)` 内存流量。语言 embedding 表属于 decoder，视觉投影参数属于 merger，不能在这里重复计数。
- **输出与去向：** `E_fused:[1,480,3584]`，成为 `Qwen2_5_VLTextModel` 的 `inputs_embeds`。
- **源码定位：** `Qwen2_5_VLModel.get_placeholder_mask` 与 `Qwen2_5_VLModel.forward`。
- **可观测中间值：** image mask 的 true count、`image_embeds.shape`、首个 decoder layer 的输入。CLI 始终显式钩住 `model.language_model.layers.0` 的输入并命名为 `fused_input_sequence`；`--layers` 只控制另行保存哪些层的输入/输出，因此选择其他层也不会把中途 hidden state 误记为融合边界。

`<|vision_start|>` 和 `<|vision_end|>` 仍是普通文本/control 位置；被替换的是中间展开出的 image token 位置。因而本例总长度保持 `S=480`，不是 `480+384`。

### 组件 B：`get_rope_index` / `compute_3d_position_ids`

- **为什么存在：** 为视觉位置保留 `(t,h,w)` 几何，而文本位置继续使用单调的一维顺序。
- **输入与形状：** `input_ids`、`mm_token_type_ids`、`image_grid_thw`、`attention_mask`；输出 `position_ids:[3,B,S]`。
- **运算与公式：** 文本段在三轴复制同一 `arange`。图片段产生 merge 后 `t=0..T_g-1`、`h=0..H_g/m-1`、`w=0..W_g/m-1`，再加当前段起点 `s_0`：

```text
text token j:  pos[:,j] = (s0+j, s0+j, s0+j)
image(t,h,w): pos[:,j] = (s0+t, s0+h, s0+w)
```

  图片段结束后，下一段起点按 `max(H_g,W_g)/m` 前进，而不是按 `N_visual` 前进；`rope_delta=max(position_ids)+1-S` 保存坐标长度与 Token 长度的差。
- **参数与计算量：** position ID 无参数，构造成本 `O(S)`；它改变 attention 中 Q/K 的相位，不改变 V，也不改变 KV 条目数。
- **输出与去向：** `position_ids` 送入 `Qwen2_5_VLRotaryEmbedding`；`rope_deltas:[B,1]` 供后续增量 Decode 延续位置。
- **源码定位：** `Qwen2_5_VLModel.get_rope_index`、`get_vision_position_ids`、`compute_3d_position_ids`。
- **可观测中间值：** 三轴 position IDs、每段起止、`rope_deltas`。当前 CLI 记录融合边界；调试坐标错位时应临时 snapshot 这两个值。

### 组件 C：`Qwen2_5_VLRotaryEmbedding` 与 `apply_multimodal_rotary_pos_emb`

- **为什么存在：** 把三轴离散坐标编码进 decoder 每层的 Q/K，同时保持文本等价于普通 1D RoPE。
- **输入与形状：** `position_ids:[3,B,S]`，head dim `d=128`，Q `[B,28,S,128]`、K `[B,4,S,128]`；固定 `mrope_section=[16,24,24]`。
- **运算与公式：** 对每轴坐标 `p_a` 和逆频率 `ω_i` 计算 `θ_{a,i}=p_aω_i`，生成 cos/sin。源码把 section 列表重复一次覆盖成对旋转通道，并按 `t,h,w,t,h,w` 选取对应轴；最后：

```text
RoPE(x,θ) = x ⊙ cos(θ) + rotate_half(x) ⊙ sin(θ)
Q' = RoPE(Q, θ_selected) ; K' = RoPE(K, θ_selected)
```

  文本的三轴 ID 相同，所以无论 section 选哪条轴，得到的相位都相同，即退化为 1D RoPE。
- **参数与计算量：** 无可训练参数；每层对 Q/K 做 `O(BS(H_q+H_kv)d)` 逐元素运算。`rope_theta=1,000,000` 影响频率尺度，不增加参数。
- **输出与去向：** 旋转后的 Q/K 进入 causal self-attention；原始 V 不旋转。
- **源码定位：** `Qwen2_5_VLRotaryEmbedding.forward` 与 `apply_multimodal_rotary_pos_emb`。
- **可观测中间值：** cos/sin shape、三轴 ID 切片、旋转前后 Q/K 范数。不能只打印一个扁平 position 数组，否则看不出轴错位。

## 输出

融合阶段的两个直接输出是：

1. `inputs_embeds:[1,480,3584]`，文本/control 位置保留词嵌入，384 个 image token 位置被视觉向量替换；
2. `position_ids:[3,1,480]` 与 `rope_deltas:[1,1]`，供 28 层 decoder 共享；固定 Qwen2.5-VL adapter 保存这个 delta，Decode 时用单个绝对 cache position 构造新的 `[3,1,1]` 三轴位置。

它们不会生成字符串，也不会选择 next token；那是 logits 之后的 generation policy。

## 图解

```mermaid
flowchart TB
    T[文本段<br/>三轴 ID 相等<br/>t=h=w=顺序位置]
    I[图片段 grid 1×32×48<br/>merge 后 1×16×24]
    IT[时间轴 t<br/>静态图全为 0 + offset]
    IH[高度轴 h<br/>0..15 + offset]
    IW[宽度轴 w<br/>0..23 + offset]
    P[position_ids<br/>3×1×480]
    R[Qwen2_5_VLRotaryEmbedding<br/>cos/sin]
    S[mrope_section 16/24/24<br/>按 t/h/w 选择通道]
    Q[旋转 Q/K<br/>V 不变]
    T --> P
    I --> IT --> P
    I --> IH --> P
    I --> IW --> P
    P --> R --> S --> Q
```

**图 2-5　MRoPE 三轴关系。** 文本三轴重合；视觉段三轴分开。section 是 head 通道到坐标轴的映射，不是把序列切成三段。

```mermaid
sequenceDiagram
    participant P as Qwen2_5_VLProcessor.__call__
    participant M as Qwen2_5_VLModel.forward
    participant V as get_image_features
    participant K as get_placeholder_mask
    participant R as compute_3d_position_ids
    participant L as Qwen2_5_VLTextModel.forward
    P->>M: input_ids[1,480], pixel_values, grid, type_ids
    M->>M: embed_tokens -> [1,480,3584]
    M->>V: pixel_values + image_grid_thw
    V-->>M: 384×3584 image features
    M->>K: placeholder IDs + feature count
    K-->>M: mask[1,480,3584], count=384
    M->>M: masked_scatter -> fused embeddings
    M->>R: IDs + grid + mm_token_type_ids
    R-->>M: position_ids[3,1,480] + rope_delta
    M->>L: inputs_embeds + position_ids
```

**图 2-6　模态插入调用链。** `get_image_features` 和位置构造是两条独立支线：前者提供数值，后者提供坐标；二者在调用语言模型前同时就绪。

```mermaid
sequenceDiagram
    participant A as Qwen25VLCachedAdapter
    participant R as get_rope_index
    participant M as Qwen2_5_VLForConditionalGeneration
    A->>R: Prefill IDs + grid + type IDs + full mask
    R-->>A: position_ids[3,B,S] + rope_deltas[B,1]
    A->>M: Prefill + pixel_values/grid/type IDs + positions
    M-->>A: logits + past_key_values length S
    A->>A: keep rope_deltas; append selected y1 and mask
    A->>M: Decode y1[B,1] + past + full mask + position[3,B,1]
    Note over A,M: pixel/grid/type IDs are absent from Decode
    M-->>A: logits + cache length S+1
```

**图 2-6A　Pinned Qwen2.5-VL 的 MRoPE 增量状态。** 视觉张量和网格只参与 Prefill；Decode 的三轴位置由 cache 的绝对位置与 Prefill 保存的 `rope_deltas` 构造。本图不外推到其他 Qwen 版本。

## 源码入口

- 可执行观测：[labs/model_trace/trace_qwen_vl.py](../../labs/model_trace/trace_qwen_vl.py)
- Qwen2.5-VL adapter：[labs/native_generation/qwen2_5_vl.py](../../labs/native_generation/qwen2_5_vl.py)
- MRoPE/Token 通用公式：[reference/formulas.md](../../reference/formulas.md)
- 版本化来源：[reference/source-registry.md](../../reference/source-registry.md)

## 实验

状态：`Hardware Required`。有权重时运行 CLI 后检查：

```text
merged_vision_features.shape == [384,3584]
fused_input_sequence.shape == [1,480,3584]
image placeholder count == 384
```

本地逻辑测试仅证明 snapshot/schema，不证明 position ID 数值：

```bash
cd multimodal-inference-infra
.venv/bin/python -m pytest tests/test_snapshot.py tests/test_qwen_canonical_generation.py -v
```

## 常见误区

- 把 early fusion 说成 cross-attention；pinned 模型用 `masked_scatter` 后进入统一 self-attention。
- 将 384 个视觉特征附加到 480 长度之后；480 已经包含 384 个占位位置。
- 把 `max(position)+1` 当 KV 长度；KV 按 Token 序列位置写入，本例仍是 480。
- 认为 text 也有独立三维语义；文本三轴数值相等，等价于 1D 位置。
- 把 Prefill 的 `pixel_values/image_grid_thw/mm_token_type_ids` 每步重送；固定 adapter 在 Decode 只复用 cache 与 MRoPE delta。

## 参考资料

- [Transformers v5.9.0 Qwen2.5-VL MRoPE 与融合源码](https://github.com/huggingface/transformers/blob/v5.9.0/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py)
- [Qwen2-VL 官方发布说明：MRoPE 动机](https://qwenlm.github.io/blog/qwen2-vl/)
- [Qwen2.5-VL 技术报告 v1：绝对时间编码与动态分辨率](https://arxiv.org/abs/2502.13923v1)
- 断言级登记见[来源登记表](../../reference/source-registry.md)。
