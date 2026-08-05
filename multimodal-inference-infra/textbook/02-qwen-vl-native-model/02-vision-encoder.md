# Qwen2.5-VL 视觉编码器：patch、窗口注意力与 merger

> **范围与状态。** 本章固定到 `Qwen/Qwen2.5-VL-7B-Instruct@cc594898…` 和 Transformers `v5.9.0` 的原生 `Qwen2_5_VisionTransformerPretrainedModel`。vLLM 可能换内核或缓存媒体结果，但不属于这里的模型结构。源码逻辑已核验；权重执行为 `Hardware Required`。

## 学习目标

- 逐层跟踪 `[1536,1176] → [1536,1280] → [384,3584]`。
- 写出一个 ViT block 的 Q/K/V、注意力、MLP 与残差公式。
- 解释为什么大部分 block 用 window attention、少数 block 用 full attention。

## 为什么存在

语言 embedding 的宽度是 `D_l=3584`，原始 patch 既没有语义上下文，也只有 `1176` 个数。视觉塔先把 patch 投影到 `D_v=1280`，用 32 个 ViT block 建模图像内部关系，再让 merger 同时完成 `2×2` 空间降采样与 `1280→3584` 跨模态投影。这样语言模型无需直接处理全部 1536 个 raw patch 位置。

## 输入

沿用处理器演算：`P=1536`、`D_raw=1176`、`grid=(1,32,48)`。固定视觉配置：`depth=32`、`D_v=1280`、`H_v=16`、`d_v=80`、`I_v=3420`、`m=2`、`window_size=112`，full-attention block 索引为 `[7,15,23,31]`。

## 计算过程

### 组件 A：`Qwen2_5_VisionPatchEmbed`

- **为什么存在：** 将一个时空 RGB patch 映射到统一视觉隐藏宽度。
- **输入与形状：** `pixel_values:[P,1176]`，内部 reshape 为 `[P,3,2,14,14]`。
- **运算与公式：** kernel/stride 都为 `(2,14,14)` 的无 bias `Conv3d`，每个 patch 恰好产生一个 `D_v=1280` 向量：`x_0 = W_patch vec(patch)`。
- **参数与计算量：** `1280×3×2×14×14=1,505,280` 参数；本例约 `P×1,505,280=2.31G MAC`。
- **输出与去向：** `x_0:[1536,1280]`，经 window 顺序重排后进入 block 0。
- **源码定位：** `modeling_qwen2_5_vl.py::Qwen2_5_VisionPatchEmbed.forward`。
- **可观测中间值：** `model.visual.patch_embed` 输出 shape/dtype；当前 CLI 为减小 trace 只钩 merger 与 decoder，可按同样 snapshot 模式扩展该显式模块名。

### 组件 B：`Qwen2_5_VLVisionBlock`

- **为什么存在：** 让每个 patch 融合同一窗口或整幅图的上下文，并经非线性通道混合形成语义特征。
- **输入与形状：** `X:[P,D_v]=[1536,1280]`；`cu_seqlens` 指定 window 或全图分段。
- **运算与公式：** pre-norm 两残差：

```text
U = X + Attention(RMSNorm(X))
Y = U + Down(SiLU(Gate(RMSNorm(U))) ⊙ Up(RMSNorm(U)))
Q,K,V = reshape(X W_qkv) -> each [P,H_v,d_v] = [1536,16,80]
Attention(Q,K,V) = softmax((RoPE(Q) RoPE(K)^T)/sqrt(80) + mask) V
```

- **参数与计算量：** 单 block 约 `19,702,200` 参数（含 bias/norm）；投影/MLP约 `P×(4D_v²+3D_vI_v)` MAC，注意力另为各分段 `O(H_v n² d_v)`。
- **输出与去向：** 保持 `[1536,1280]`，进入下一个 block；最后进入 merger。
- **源码定位：** `Qwen2_5_VLVisionBlock.forward`、`Qwen2_5_VLVisionAttention.forward`、`Qwen2_5_VLMLP.forward`。
- **可观测中间值：** block 输入/输出、QKV shape、`cu_seqlens_now`、window/full 分支。若只看最终 shape，会看不出第 7/15/23/31 层改变了注意力范围。

window `112 pixel` 在 patch/merge 网格上形成有限分段；32 层中仅 `[7,15,23,31]` 使用全图 `cu_seqlens`，其余使用 `cu_window_seqlens`。局部层把二次项从整幅 `P²` 改为 `Σ_w n_w²`，周期性全局层再传播跨窗口信息。这里描述模型层选择；具体 FlashAttention/SDPA kernel 是 backend 选择。

### 组件 C：`Qwen2_5_VLPatchMerger`

- **为什么存在：** 将相邻 `2×2` patch 拼接，减少语言侧序列长度，并把视觉宽度投影到语言宽度。
- **输入与形状：** block 输出 `[1536,1280]`；每 4 个相邻位置 view 成 `[384,5120]`。
- **运算与公式：** `Z = W_2 GELU(W_1 concat(RMSNorm(x_1),…,x_4))`，其中 `W_1:5120→5120`、`W_2:5120→3584`。
- **参数与计算量：** `44,574,464` 参数；本例两个 Linear 约 `384×(5120²+5120×3584)=17.11G MAC`。merge 降低了后续 28 层语言注意力的序列二次项。
- **输出与去向：** `image_embeds:[384,3584]`；reverse window index 恢复空间次序后交给 `Qwen2_5_VLModel.get_image_features`。
- **源码定位：** `Qwen2_5_VLPatchMerger.forward` 与 `Qwen2_5_VisionTransformerPretrainedModel.forward`。
- **可观测中间值：** CLI 精确钩住 `model.visual.merger`，记录 `[384,3584]`、dtype、device、统计值和有界 sample。

## 输出

视觉塔返回 `BaseModelOutputWithPooling`：`last_hidden_state:[1536,1280]` 是 merge 前末层特征，`pooler_output:[384,3584]` 是语言侧真正消费的视觉特征。`get_image_features` 再按每幅图的 `prod(grid)/m²` split；多图 batch 不应靠 batch 第一维猜分界。

## 图解

```mermaid
flowchart LR
    A[pixel_values<br/>1536×1176] --> B[Qwen2_5_VisionPatchEmbed<br/>Conv3d 2×14×14]
    B --> C[1536×1280]
    C --> D[window index 重排]
    D --> E[Vision blocks 0..6<br/>window attention]
    E --> F[block 7<br/>full attention]
    F --> G[重复到 block 31<br/>每第 8 层 full]
    G --> H[Qwen2_5_VLPatchMerger<br/>4×1280→5120→3584]
    H --> I[384×3584]
    I --> J[reverse_indices 恢复次序]
```

**图 2-3　视觉塔端到端结构。** 图中索引重排改变计算分组但不改变 `P=1536`；只有 merger 把位置数除以 4，并把通道宽度改成语言维度。

```mermaid
flowchart TB
    X[输入 X<br/>P×1280] --> N1[RMSNorm]
    N1 --> QKV[qkv Linear<br/>P×3×16×80]
    QKV --> R[2D vision RoPE on Q/K]
    R --> A[window 或 full attention<br/>cu_seqlens 决定边界]
    A --> O[proj 1280→1280]
    X --> ADD1[残差加法]
    O --> ADD1
    ADD1 --> U[U: P×1280]
    U --> N2[RMSNorm]
    N2 --> M[SwiGLU MLP<br/>1280→3420→1280]
    U --> ADD2[残差加法]
    M --> ADD2
    ADD2 --> Y[输出 Y<br/>P×1280]
```

**图 2-4　一个 `Qwen2_5_VLVisionBlock`。** 两条旁路展示残差保持 shape；`cu_seqlens` 选择范围而非另一个模型层。

## 源码入口

- Trace 工具：[labs/model_trace/trace_qwen_vl.py](../../labs/model_trace/trace_qwen_vl.py)
- 逐层形状表：[reference/tensor-shapes.md](../../reference/tensor-shapes.md)
- 精确来源：[reference/source-registry.md](../../reference/source-registry.md)

## 实验

状态：逻辑与参数手算为 `Syntax/Logic Checked`；真实 hook 输出为 `Hardware Required`。可先运行无依赖的单元测试：

```bash
cd multimodal-inference-infra
.venv/bin/python -m pytest tests/test_snapshot.py -v
```

有兼容权重时执行 trace，检查 `merged_vision_features.shape[0]` 是否等于 `Σ prod(image_grid_thw)/4`；CLI 会把这条等式写入 validation checks。

## 常见误区

- 将 `last_hidden_state` 当语言侧视觉 Token；真正融合的是 `pooler_output`。
- 看到“window attention”就宣称所有层都局部；四个显式索引使用 full attention。
- 把 window/full 当 vLLM 调度策略；它是 pinned 模型视觉塔的层内计算范围。
- 只比较参数量忽略位置二次项；分辨率主要通过 `P` 放大 attention 与激活内存。

## 参考资料

- [Transformers v5.9.0 Qwen2.5-VL model source](https://github.com/huggingface/transformers/blob/v5.9.0/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py)
- [Qwen2.5-VL 技术报告 v1：dynamic resolution 与 window attention](https://arxiv.org/abs/2502.13923v1)
- 所有断言与 revision 见[来源登记表](../../reference/source-registry.md)。
