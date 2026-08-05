# Qwen2.5-VL 输入处理：从图片与消息到模型张量

> **范围与状态。** 本章只描述 Transformers `v5.9.0` 中 `Qwen2_5_VLProcessor` 配合 `Qwen/Qwen2.5-VL-7B-Instruct@cc594898…` 的原生输入语义契约，不描述 vLLM 的占位估算、缓存或调度。源码与配置已核验；本地没有权重与 PyTorch，真实模型运行状态为 `Hardware Required`。

## 学习目标

- 解释图片为何先变成网格元数据与展平 patch，而不是直接变成语言 Token。
- 从 `(grid_t,grid_h,grid_w)` 推导 patch 数、视觉占位数和语言侧输入长度。
- 找到模板、tokenizer、图像处理器的官方源码入口与可观测值。

## 为什么存在

语言模型 forward 只接收张量；原始图片、聊天角色和字符串还不是模型输入。与模型 revision 配套的 processor 同时承担两项不可交换的工作：把媒体规格变成视觉张量与网格，把聊天模板中的一个媒体标记展开成**恰好等于合并后视觉特征数**的占位 Token。两侧若差一个位置，模型在融合时会明确报错，而不是自动修补。

## 输入

贯穿全书的固定请求来自 [canonical_request.py](../../labs/common/canonical_request.py)：真实模型输入是 `480×288` PNG，request 同时保存仓库 identity、`image/png` 和内容 SHA-256。以下逐层手算沿用 [Teaching Shape Record](../../reference/tensor-shapes.md) 的 `N_text=96`、`grid=(1,32,48)`、`m=2`。它等价于处理后的空间尺寸 `448×672`（`32×14`、`48×14`），但**不是**本地 processor 实测结果；实际 trace 必须从 `image_grid_thw` 读取。

固定 revision 的关键配置为：空间 patch `p=14`、时间 patch `p_t=2`、通道 `C=3`、merge `m=2`，special token 包括 `vision_start=151652`、`vision_end=151653`、`image=151655`。

## 计算过程

本章及后续章节的每张组件卡均使用同一顺序：**为什么存在 → 输入/形状 → 运算/公式 → 参数/计算量 → 输出/去向 → 源码 → 可观测中间值**。

### 组件 A：`Qwen2VLImageProcessor`

- **为什么存在：** 将任意长宽的 RGB 图片约束到 patch/merge 可整除、像素预算可控的张量域。
- **输入与形状：** 一张 `H×W×3` 图片；本章演算目标为 `H'=448,W'=672`。
- **运算与公式：** `smart_resize` 选择尽量保持宽高比、且被 `factor=p×m=28` 整除的 `H',W'`；随后 RGB 转换、缩放、CLIP mean/std 归一化、静态图沿时间维复制到 `p_t=2`，最后按 merge 友好的顺序重排。`T_g=F'/p_t`、`H_g=H'/p`、`W_g=W'/p`。
- **参数与计算量：** 无可训练参数；resize/归一化成本随 `O(F'H'W'C)` 增长，像素预算会直接改变后续视觉注意力成本。
- **输出与去向：** `pixel_values:[P,Cp_tp²]` 与 `image_grid_thw:[N_image,3]`，送入 `Qwen2_5_VisionPatchEmbed`。
- **源码定位：** Transformers `v5.9.0` 的 `models/qwen2_vl/image_processing_qwen2_vl.py::{smart_resize,Qwen2VLImageProcessor}`。
- **可观测中间值：** resize 后高宽、`pixel_values.shape/dtype/range`、`image_grid_thw`。trace 将 processor 返回的每个张量做有界 snapshot。

演算值：

```text
P = T_g × H_g × W_g = 1 × 32 × 48 = 1536 patch
D_raw = C × p_t × p × p = 3 × 2 × 14 × 14 = 1176 element/patch
pixel_values.shape = [1536, 1176]
```

### 组件 B：`Qwen2_5_VLProcessor.__call__`

- **为什么存在：** 让文本序列中的视觉占位数与 merge 后的视觉特征一一对应。
- **输入与形状：** 模板字符串含一个 `<|image_pad|>`；图像处理器给出 `grid:[1,3]`。
- **运算与公式：** 对每个媒体标记计算 `N_visual=prod(grid)/m²`，先以临时 placeholder 重复该次数，再恢复为 image token 后交给 tokenizer。演算得到 `1536/4=384` 个视觉位置。
- **参数与计算量：** 无可训练参数；字符串展开和 tokenization 近似随模板长度与 `N_visual` 线性增长。高分辨率既增加视觉计算，也增加语言序列长度。
- **输出与去向：** `input_ids:[B,S]`、`attention_mask:[B,S]`、`mm_token_type_ids:[B,S]` 与视觉张量一起送入 `Qwen2_5_VLModel.forward`。
- **源码定位：** `models/qwen2_5_vl/processing_qwen2_5_vl.py::Qwen2_5_VLProcessor.__call__`。
- **可观测中间值：** image token 数、`mm_token_type_ids` 中 image 类型位置、`S`。本例 `S=N_text+N_visual=96+384=480`。

### 组件 C：聊天模板与 Qwen2 tokenizer

- **为什么存在：** 把 role、消息边界、生成起始位置与媒体边界编码成 checkpoint 训练时认识的离散 ID。
- **输入与形状：** 一条 messages 列表；输出 batch 为 `B=1`。
- **运算与公式：** `apply_chat_template(...,add_generation_prompt=True)` 生成含 `<|vision_start|>...<|vision_end|>` 的文本，再由 tokenizer 映射为 `input_ids`。`N_text` 必须包含 role/control/special token。
- **参数与计算量：** tokenizer 无模型可训练参数；词表查找近似 `O(S)`。模板变化会改变输入前缀和 KV 可复用性，因此属于 revision 化的输入语义契约。
- **输出与去向：** `input_ids` 先经语言 embedding；其中 image token 的 embedding 稍后被视觉特征原位替换。
- **源码定位：** 模型仓库 `chat_template.json` / `tokenizer_config.json` 与 `ProcessorMixin.apply_chat_template`。
- **可观测中间值：** 渲染后的模板文本、special-token ID、image token 计数。不要记录敏感原始提示词到公开 trace。

## 输出

对固定演算，processor 边界的形状账本为：

| 字段 | 形状/值 | 下一消费者 |
| --- | --- | --- |
| `pixel_values` | `[1536,1176]` | `Qwen2_5_VisionPatchEmbed` |
| `image_grid_thw` | `[1,3] = [[1,32,48]]` | 视觉位置、window 分组、split size、MRoPE |
| `input_ids` | `[1,480]` | 文本 embedding 与 placeholder mask |
| `attention_mask` | `[1,480]` | causal mask / padding |
| `mm_token_type_ids` | `[1,480]` | 3D position ID 分段 |

## 图解

```mermaid
flowchart LR
    A[图片 H×W×3] --> B[Qwen2VLImageProcessor.smart_resize<br/>边长按 28 对齐]
    B --> C[RGB / rescale / normalize]
    C --> D[patch 重排<br/>pixel_values P×1176]
    D --> E[image_grid_thw<br/>Tg×Hg×Wg]
    F[messages] --> G[ProcessorMixin.apply_chat_template]
    G --> H[一个 image_pad 标记]
    E --> I[Qwen2_5_VLProcessor.__call__<br/>prod grid / m²]
    H --> I
    I --> J[384 image token placeholders]
    J --> K[Qwen2 tokenizer]
    K --> L[input_ids / attention_mask / mm_token_type_ids]
    D --> M[Qwen2_5_VLModel]
    E --> M
    L --> M
```

**图 2-1　Processor 双路数据流。** 上路产生视觉数值与网格，下路产生语言 ID；网格数量决定下路占位展开次数，两路直到模型融合处才合并。

```mermaid
flowchart LR
    A[448×672 RGB<br/>静态图复制 2 帧] --> B[patch 14×14×2]
    B --> C[grid 1×32×48<br/>1536 raw patches]
    C --> D[每个 patch 展平 3×2×14×14<br/>pixel_values 1536×1176]
    C --> E[空间 2×2 merge]
    E --> F[1×16×24<br/>384 visual positions]
    F --> G[96 text/control + 384 visual<br/>S=480]
```

**图 2-2　具体 patch/grid/merge 例。** 时间复制是 patch 输入通道组织，不会把这个静态图的 `grid_t` 变成 2；空间 merge 才把 1536 个 raw patch 位置降到 384 个语言侧视觉位置。

## 源码入口

- 可执行 trace：[labs/model_trace/trace_qwen_vl.py](../../labs/model_trace/trace_qwen_vl.py)
- 固定请求完整生成：[labs/native_generation/run_canonical_qwen.py](../../labs/native_generation/run_canonical_qwen.py)
- 统一形状公式：[reference/tensor-shapes.md](../../reference/tensor-shapes.md)
- 官方类与 revision 映射：[reference/source-registry.md](../../reference/source-registry.md)

## 实验

`Syntax/Logic Checked`：本地可检查 import 与 CLI；实际 processor/权重运行是 `Hardware Required`。

```bash
cd multimodal-inference-infra
.venv/bin/python -m labs.model_trace.trace_qwen_vl --help
.venv/bin/python -m labs.native_generation.run_canonical_qwen --help
```

真实环境使用仓库内固定 PNG；generation trace 同时保存输入 identity/SHA-256、processor 实际 `image_grid_thw` 和所有 processor input shapes。`vision_grid_metadata`/`processor.image_grid_thw` 才是实际输入证据，不要把本章 `(1,32,48)` 手算值改写成实测。

## 常见误区

- 把 `pixel_values.shape[0]=1536` 称为 1536 个语言视觉 Token；merge 后才是 384。
- 把静态图复制的两帧算作 `grid_t=2`；temporal Conv3d 一次消费这两帧，因此本例 `grid_t=1`。
- 只数用户文字，漏掉 chat template 的控制 Token；`N_text` 已含所有非视觉序列位置。
- 混用模型和 processor revision；占位数、special-token ID 或 patch 参数不一致会在融合处失败。

## 参考资料

- [Qwen2.5-VL-7B-Instruct 固定模型仓库](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5)
- [Transformers v5.9.0 Qwen2.5-VL processor](https://github.com/huggingface/transformers/blob/v5.9.0/src/transformers/models/qwen2_5_vl/processing_qwen2_5_vl.py)
- [Qwen2.5-VL 技术报告 v1](https://arxiv.org/abs/2502.13923v1)
- 访问日期与断言级映射见[来源登记表](../../reference/source-registry.md)。
