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

### 组件 A：`Qwen2_5_VLAttention`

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
- **可观测中间值：** layer 输入/输出、Q/K/V shape、past K/V 长度、attention mask；CLI 默认钩 layer 0 与最后一层，避免依赖 backend 私有 kernel。

### 组件 B：`Qwen2_5_VLDecoderLayer`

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
- **可观测中间值：** 选中层的 input/output snapshot、dtype/device、有限统计 sample。shape 相同不代表值未变，故 trace 同时记录数值摘要。

### 组件 C：KV Cache

- **为什么存在：** Decode 时复用历史位置 K/V，避免每步重算整段图文前缀。
- **输入与形状：** 每层 K/V 各 `[B,H_kv,S_cache,d]`；prefill 完成时本例 `S_cache=480`。
- **运算与公式：** 每步把新 K/V 追加到对应层；连续张量载荷复用全书公式：`M=B×L×2×H_kv×S×d×b`。
- **参数与计算量：** cache 不是参数。本例 prefill 后为 `1×28×2×4×480×128×2=27,525,120 byte=26.25 MiB`。这不含 allocator、页表、对齐、视觉中间值或 backend 工作区。
- **输出与去向：** `past_key_values` 返回给下一次 native model forward。
- **源码定位：** attention 中 `past_key_values.update` 与 `Qwen2_5_VLModelOutputWithPast`。
- **可观测中间值：** 每层 cache shape、dtype、写入前后长度；测量时点必须注明“新 Token 是否已回填”。

### 组件 D：final norm、`lm_head` 与 Token 选择边界

- **为什么存在：** 将最后隐藏状态投影为每个词表项的未归一化分数。
- **输入与形状：** final norm 输出 `[B,S,3584]`；LM head 权重 `[152064,3584]`。
- **运算与公式：** `logits=X_final W_vocab^T`；next-token greedy policy 在 forward 外计算 `token_id=argmax(logits[:,-1,:])`。
- **参数与计算量：** untied LM head `3584×152064=544,997,376` 参数；若全位置算 logits，MAC 为 `BS×3584×152064`。源码的 `logits_to_keep` 可只投影必要位置，不能假定所有调用都物化 `[B,S,V]`。
- **输出与去向：** forward 输出 logits 与 cache；generation policy 再选择/采样 Token，tokenizer 才解码字符串。
- **源码定位：** `Qwen2_5_VLForConditionalGeneration.forward` 的 `lm_head` 与 `logits_to_keep`。
- **可观测中间值：** CLI 记录完整 logits shape、末位置 `[B,V]` snapshot 和显式 `greedy_argmax` 结果；这个 argmax 是 trace 工具行为，不冒充模型层。

## 输出

一次 prefill forward 的核心输出是 `logits:[1,480,152064]`（若 `logits_to_keep=0`）和 28 层 K/V 状态。若只需 next token，最后位置 logits 为 `[1,152064]`，argmax ID 为 `[1]`。字符串仍不在模型张量输出中。

## 图解

```mermaid
flowchart TB
    X[层输入 X_l<br/>B×S×3584] --> N1[RMSNorm]
    N1 --> A[GQA + MRoPE + causal mask]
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
- KV 统一公式：[reference/formulas.md](../../reference/formulas.md)
- 来源与版本：[reference/source-registry.md](../../reference/source-registry.md)

## 实验

状态：`Hardware Required`。无权重机器只运行 `--help` 与 CPU snapshot 测试；兼容环境再执行完整 forward。trace 的 next-token policy 固定为 `greedy_argmax`，不读取模型卡默认 sampling 参数。

## 常见误区

- 把 28 query heads 全算进 KV cache；pinned 7B 只有 4 个 KV heads。
- 见到源码支持 sliding attention 就说 checkpoint 已启用；其配置明确为 false。
- 把 LM head 的 logits 当概率；softmax/temperature/top-p 属于后续 generation policy。
- 将 trace 工具的 argmax 描述成 `model.forward` 自动生成字符串。

## 参考资料

- [固定 checkpoint 配置](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/config.json)
- [Transformers v5.9.0 decoder 源码](https://github.com/huggingface/transformers/blob/v5.9.0/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py)
- 精确访问日期与断言见[来源登记表](../../reference/source-registry.md)。
