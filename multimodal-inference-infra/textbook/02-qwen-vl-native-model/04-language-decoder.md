# Qwen2.5-VL 语言解码器：GQA、SwiGLU、KV 与 logits

> **范围与状态。** 本章固定 `Qwen2.5-VL-7B-Instruct@cc594898…` 的 28 层原生 decoder。它描述 model forward；greedy/sampling、请求调度和 paged KV 均在模型之外。源码为 `Syntax/Logic Checked`，权重与加速器结果为 `Hardware Required`。

## 学习目标

- 写出一层 decoder 的 pre-norm 残差数据流。
- 从 7B 配置推导 Q/K/V 的不同 head 数与 KV 字节数。
- 区分 hidden states、logits 与被 generation policy 选中的 Token。

## 为什么存在

视觉塔只解释图像内部，融合只把图文排成同一序列；真正的跨模态推理发生在因果语言 decoder：每个位置通过 self-attention 读取允许看到的历史图文位置，经 MLP 变换后由 LM head 投影到词表。Grouped-Query Attention（GQA）让 28 个 query heads 共享 4 组 K/V，从而显著缩小自回归缓存。

## 输入

固定演算 prefill 输入 `X_0:[B,S,D]=[1,480,3584]`，位置 `position_ids:[3,1,480]`。配置：层数 `L=28`、query heads `H_q=28`、KV heads `H_kv=4`、head dim `d=128`、MLP 宽度 `I=18944`、词表 `V=152064`、dtype `bfloat16`（2 byte/element）。checkpoint 的 `use_sliding_window=false`，因此不要从类中存在 sliding-window 分支推断该 checkpoint 已启用它。

## 计算过程

### 组件 A：`embed_tokens` 与融合边界

- **为什么存在：** decoder 的连续 residual stream 需要把离散 Token ID 映射到 `D=3584`；视觉位置随后必须在同一宽度上被 merger 特征替换，才能进入统一 self-attention。
- **输入与形状：** `input_ids:[B,S]=[1,480]`，embedding 权重 `[V,D]=[152064,3584]`；lookup 输出 `[1,480,3584]`，视觉特征为 `[384,3584]`。
- **运算与公式：** 文本侧先做行查表 `E_text[b,s,:]=W_embed[input_ids[b,s],:]`，再由上一章的 image mask 执行 `E_fused=masked_scatter(E_text,M,E_image)`；lookup 与替换都不改变 `B,S,D`。
- **参数与计算量：** embedding 表有 `V×D=544,997,376` 个参数；lookup 主要是 `O(BSD)` 的权重读取，masked scatter 是同量级内存流量。固定 checkpoint 不 tie input/output embedding，因此不能与 LM head 重复共享计数。
- **输出与去向：** `E_fused:[1,480,3584]` 送入 attention-mask/position 构造和 decoder layer 0。
- **源码定位：** `Qwen2_5_VLTextModel.embed_tokens`、`Qwen2_5_VLModel.forward` 的 `get_input_embeddings` 与 `masked_scatter`。
- **可观测中间值：** **当前 CLI**记录 `input_ids` 与 layer 0 的融合后 input；未融合的 lookup 输出没有单独记录。若要比较替换前后值，需扩展 `model.language_model.embed_tokens` 显式 hook，不能把当前 fused snapshot 当成纯文本 embedding。

### 组件 B：`create_causal_mask` 与 `causal_mask_mapping`

- **为什么存在：** 同一序列既有 padding 有效性，又有自回归“当前位置不能读取未来位置”的约束；cache decode 还必须把 query 的局部序号对齐到历史 key 长度。
- **输入与形状：** processor 的 `attention_mask:[B,S]`、`inputs_embeds:[B,Q,D]`、可选 `past_key_values` 与用于 packed 输入的 text position IDs。prefill 教学例为 `[1,480]`，逻辑 causal 关系为 `[B,1,Q,K]=[1,1,480,480]`。
- **运算与公式：** v5.9.0 在 `Qwen2_5_VLTextModel.forward` 中构造 `mask_kwargs`，再令 `causal_mask_mapping["full_attention"]=create_causal_mask(...)`；只有 config 含 sliding layer 才另建 sliding key。逻辑允许条件是 `valid_key(k) ∧ k≤absolute_query_position(q)`，其余位置在加到 score 前被屏蔽。
- **参数与计算量：** 无可训练参数；显式 4D mask 的逻辑规模为 `O(BQK)`，但函数会按 attention backend 返回适合 SDPA/Flash 等实现的表示，不能假定总会物化一个稠密 `[B,1,Q,K]` 张量。固定 checkpoint 的 layer types 只消费 `full_attention` key。
- **输出与去向：** 每层按 `causal_mask_mapping[self.config.layer_types[i]]` 取得 mask，再传给 `Qwen2_5_VLAttention`。
- **源码定位：** `Qwen2_5_VLTextModel.forward`、`transformers.masking_utils.create_causal_mask`；sliding 分支为 `create_sliding_window_causal_mask`。
- **可观测中间值：** **当前 CLI**只记录 processor 的二维 `attention_mask`；backend-ready causal mask、实际 rank/布局与 cache offset 均未记录。观察它们需要在 text model/masking utility 边界增加受控 instrumentation，不能从二维 snapshot 宣称已看到 4D mask。

### 组件 C：`Qwen2_5_VLRMSNorm`

- **为什么存在：** attention/MLP 前的尺度归一化稳定深层 residual，最终 norm 则把第 27 层输出校准到 LM head 输入分布；RMSNorm 不减均值，因此不同于 LayerNorm。
- **输入与形状：** 任意 `X:[...,D]`；语言侧 `D=3584`。每个 decoder layer 有 `input_layernorm` 与 `post_attention_layernorm`，text model 末尾还有 `norm`。
- **运算与公式：** 源码先保存输入 dtype，再以 FP32 计算 `variance=mean(X_fp32²,dim=-1,keepdim=True)`，随后 `Y=weight⊙X_fp32/√(variance+ε)`，以 `ε=1e-6` 归一化并转回输入 dtype。
- **参数与计算量：** 每个 norm 只有 `D=3584` 个 scale 参数，无 bias；单层两个 norm 共 7168 个参数，最终 norm 另有 3584。逐元素/归约成本为 `O(BSD)`。
- **输出与去向：** 第一处输出进入 Q/K/V 投影，第二处进入语言 MLP，最终 norm 输出进入 LM head；shape 始终保持 `[B,S,3584]`。
- **源码定位：** `Qwen2_5_VLRMSNorm.forward`、`Qwen2_5_VLDecoderLayer::{input_layernorm,post_attention_layernorm}`、`Qwen2_5_VLTextModel.norm`。
- **可观测中间值：** **当前 CLI**只记录 decoder layer 边界，未记录 norm 的 FP32 variance 或归一化后张量。若诊断 norm，需要显式 hook 对应完整 module name，并继续使用有界 sample/标量统计策略。

### 组件 D：`Qwen2_5_VLAttention`

- **为什么存在：** 在 causal 约束下混合前文文本与视觉位置；GQA 以更少 K/V heads 降低缓存。
- **输入与形状：** `X:[B,S,D]`；Q `[B,28,S,128]`，K/V 各 `[B,4,S,128]`。
- **运算与公式：** Linear 投影后对 Q/K 应用 MRoPE，缓存 K/V；attention kernel 在计算时将每个 KV head 逻辑复用 `H_q/H_kv=7` 次：

```text
Q = reshape(XWq)              -> [B,28,S,128]
K,V = reshape(XWk),reshape(XWv) -> [B,4,S,128]
A = softmax((RoPE(Q) repeat(RoPE(K))^T)/sqrt(128) + causal_mask)
O = Wo concat(A repeat(V))    -> [B,S,3584]
```

- **参数与计算量：** attention 参数 `29,364,736`：Q/O 为 `D→D`，K/V 各为 `D→512`，QKV 有 bias、O 无 bias。prefill 投影 MAC 约 `S(2D²+2D×512)`，score/value 的稠密上界约 `2BH_qS²d`；decode 单步改为与历史长度线性。
- **输出与去向：** `[B,S,D]` 经过第一条 residual，送入 MLP。
- **源码定位：** `Qwen2_5_VLAttention.forward`、`apply_multimodal_rotary_pos_emb`、attention backend interface。
- **可观测中间值：** **当前 CLI**只记录所选 layer 的 input/output，默认选择 layer 0 与最后一层；Q/K/V、past K/V 长度和 backend attention mask 均需要扩展显式 hook/instrumentation 后才能观察，不能由整层 shape 反推数值。

### 组件 E：`Qwen2MLP`

- **为什么存在：** attention 混合 Token 位置，SwiGLU MLP 则在每个位置独立扩大通道并施加门控非线性，提供主要的 channel-mixing 容量。
- **输入与形状：** post-attention RMSNorm 输出 `[B,S,D]=[1,480,3584]`；gate/up 两支各扩展到 `[1,480,18944]`。
- **运算与公式：** `Y=W_down(SiLU(W_gate X)⊙(W_up X))`；gate/up 为 `3584→18944`，down 为 `18944→3584`，固定语言配置不使用 bias。
- **参数与计算量：** `3DI=203,685,888` 参数；每 Token 近似同为 `3DI` MAC，中间激活由两条 `[B,S,I]` 分支和逐元素乘组成。
- **输出与去向：** `[1,480,3584]`，与 attention residual `U_l` 相加形成下一层 hidden state。
- **源码定位：** `Qwen2MLP.forward` 与 `Qwen2_5_VLDecoderLayer.mlp`。
- **可观测中间值：** **当前 CLI**记录整层 input/output，不记录 gate/up/SiLU/乘积。定位 MLP 数值问题需显式 hook `model.language_model.layers.<i>.mlp` 或其投影子模块。

### 组件 F：`Qwen2_5_VLDecoderLayer`

- **为什么存在：** 将 token mixing（attention）与 channel mixing（SwiGLU MLP）堆叠，同时用 residual 保留信息与稳定深层优化。
- **输入与形状：** `X_l:[1,480,3584]`，层前后 shape 不变。
- **运算与公式：**

```text
U_l = X_l + SelfAttention(RMSNorm(X_l))
X_(l+1) = U_l + Down(SiLU(Gate(RMSNorm(U_l))) ⊙ Up(RMSNorm(U_l)))
```

- **参数与计算量：** MLP `3DI=203,685,888` 参数，两个 RMSNorm `2D=7,168`；连同 attention，单层约 `233,057,792` 参数。MLP 每 Token 约 `3DI` MAC，常比投影更大；attention 随 `S²` 增长。
- **输出与去向：** 第 `l` 层输出成为 `l+1` 输入；第 27 层后再经最终 RMSNorm。
- **源码定位：** `Qwen2_5_VLDecoderLayer.forward`、`Qwen2MLP.forward`、`Qwen2_5_VLTextModel.forward`。
- **可观测中间值：** **当前 CLI**记录选中层的 input/output snapshot、dtype/device、有限统计 sample。shape 相同不代表值未变，故 trace 同时记录数值摘要。

### 组件 G：KV Cache

- **为什么存在：** Decode 时复用历史位置 K/V，避免每步重算整段图文前缀。
- **输入与形状：** 每层 K/V 各 `[B,H_kv,S_cache,d]`；prefill 完成时本例 `S_cache=480`。
- **运算与公式：** 每步把新 K/V 追加到对应层；连续张量载荷复用全书公式：`M=B×L×2×H_kv×S×d×b`。
- **参数与计算量：** cache 不是参数。本例 prefill 后为 `1×28×2×4×480×128×2=27,525,120 byte=26.25 MiB`。这不含 allocator、页表、对齐、视觉中间值或 backend 工作区。
- **输出与去向：** `past_key_values` 返回给下一次 native model forward。
- **源码定位：** attention 中 `past_key_values.update` 与 `Qwen2_5_VLModelOutputWithPast`。
- **可观测中间值：** 单次 forward trace 不记录 cache 对象；完整 generation trace 逐步记录 cache 前后长度并强制 `after=before+model_input_length`。它仍不保存每层完整 K/V tensor；观察每层 shape/dtype 需要另加 cache instrumentation。

### 组件 H：final norm、`lm_head` 与 Token 选择边界

- **为什么存在：** 将最后隐藏状态投影为每个词表项的未归一化分数。
- **输入与形状：** final RMSNorm 输出的逻辑 hidden state 为 `[B,S,3584]`；LM head 权重 `[152064,3584]`。trace 传 `logits_to_keep=1`，所以实际进入 LM head 的切片为 `[B,1,3584]`。
- **运算与公式：** `logits=X_final[:,slice_indices,:] W_vocab^T`；next-token greedy policy 在 forward 外计算 `token_id=argmax(logits[:,-1,:])`。
- **参数与计算量：** untied LM head `3584×152064=544,997,376` 参数；若全位置算 logits，MAC 为 `BS×3584×152064`。源码的 `logits_to_keep` 可只投影必要位置，不能假定所有调用都物化 `[B,S,V]`。
- **输出与去向：** 普通 forward 可输出 logits 与 cache；单次 trace 只物化最后位置 `[B,1,V]`。完整 [generation runner](../../labs/native_generation/run_canonical_qwen.py) 则重复执行 greedy 选择、append、停止检查，最后由 processor 解码生成 Token IDs。逻辑 `[B,S,V]` 只作为形状账本记录，不分配张量。
- **源码定位：** `Qwen2_5_VLForConditionalGeneration.forward` 的 `lm_head` 与 `logits_to_keep`。
- **可观测中间值：** **当前 CLI**记录 logical full shape、实际 materialized `[B,1,V]`、末位置 `[B,V]` snapshot 和显式 `greedy_argmax`；final norm 输出与 LM-head 输入未单独 hook。这个 argmax 是 trace 工具行为，不冒充模型层。

## 输出

一次普通 prefill forward 在 `logits_to_keep=0` 时可输出 `logits:[1,480,152064]` 和 28 层 K/V 状态；两个原生工具都明确传 `logits_to_keep=1`，实际只物化 `[1,1,152064]`。末位置切片为 `[1,152064]`，argmax ID 为 `[1]`。字符串不在模型张量输出中；只有外部 generation loop 累积最终 IDs 后才调用 processor decode。

## 图解

```mermaid
flowchart TB
    X[层输入 X_l<br/>B×S×3584] --> N1[RMSNorm]
    N1 --> A[GQA + MRoPE + causal mask]
    MASK[causal_mask_mapping<br/>full_attention] --> A
    A --> R1[残差加法]
    X --> R1
    R1 --> U[U_l<br/>B×S×3584]
    U --> N2[RMSNorm]
    N2 --> G[gate_proj 3584→18944<br/>SiLU]
    N2 --> UP[up_proj 3584→18944]
    G --> MUL[逐元素乘]
    UP --> MUL
    MUL --> D[down_proj 18944→3584]
    D --> R2[残差加法]
    U --> R2
    R2 --> Y[层输出 X_l+1<br/>B×S×3584]
```

**图 2-7　一个语言 decoder layer。** 两个 norm 均在子层之前，两个 residual 均保持 `D=3584`；SwiGLU 同时有 gate/up 两条扩展分支，因此参数式是 `3DI`。

```mermaid
flowchart LR
    X[X: 1×480×3584]
    Q[q_proj<br/>1×28×480×128]
    K[k_proj<br/>1×4×480×128]
    V[v_proj<br/>1×4×480×128]
    RQ[MRoPE Q]
    RK[MRoPE K]
    REP[逻辑 repeat ×7<br/>K/V -> 28 heads]
    SCORE[QKᵀ/sqrt128<br/>1×28×480×480]
    OUT[AV -> concat -> o_proj<br/>1×480×3584]
    X --> Q --> RQ --> SCORE
    X --> K --> RK --> REP --> SCORE
    X --> V --> REP
    SCORE --> OUT
    REP --> OUT
```

**图 2-8　GQA 的 Q/K/V 形状。** cache 保留 4 个 KV heads；`repeat ×7` 是计算视图，不意味着缓存也扩成 28 heads。

## 源码入口

- Trace CLI：[labs/model_trace/trace_qwen_vl.py](../../labs/model_trace/trace_qwen_vl.py)
- 完整 generation runner：[labs/native_generation/run_canonical_qwen.py](../../labs/native_generation/run_canonical_qwen.py)
- KV 统一公式：[reference/formulas.md](../../reference/formulas.md)
- 来源与版本：[reference/source-registry.md](../../reference/source-registry.md)

## 实验

状态：`Hardware Required`。无权重机器运行两个 CLI 的 `--help`、CPU snapshot 与 deterministic fake model 边界测试；兼容环境再执行完整 forward/generation。两个工具的 next-token policy 都固定为 `greedy_argmax`，不读取模型卡默认 sampling 参数。

## 常见误区

- 把 28 query heads 全算进 KV cache；pinned 7B 只有 4 个 KV heads。
- 见到源码支持 sliding attention 就说 checkpoint 已启用；其配置明确为 false。
- 把 LM head 的 logits 当概率；softmax/temperature/top-p 属于后续 generation policy。
- 将 trace 工具的 argmax 描述成 `model.forward` 自动生成字符串。

## 参考资料

- [固定 checkpoint 配置](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/config.json)
- [Transformers v5.9.0 decoder 源码](https://github.com/huggingface/transformers/blob/v5.9.0/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py)
- 精确访问日期与断言见[来源登记表](../../reference/source-registry.md)。
