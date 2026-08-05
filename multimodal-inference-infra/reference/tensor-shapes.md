# 通用张量形状与内存基线

本指南的统一模型输入是固定 raster [canonical-vlm-scene.png](../assets/samples/canonical-vlm-scene.png)，其语义参考图为 [canonical-vlm-scene.svg](../assets/samples/canonical-vlm-scene.svg)，字节级可重建源为标准库脚本 [render_canonical_raster.py](../tools/render_canonical_raster.py)。[canonical_request.py](../labs/common/canonical_request.py) 保存仓库内 identity、媒体类型和固定 expected SHA-256 `3eef51223eac4baa61017ece05cb96ceae67c2d2d51493faa1a5de25c48b04e9`；loader 与 renderer `--check` 都必须命中该常量，不能从当前文件即时重算一个新基线。请求识别三个彩色几何对象并逐字读取标签 `VLM-7`，使用贪心解码、种子 `7` 和 `max_new_tokens=32`。

PNG 与 SVG 图源均固定为 `480×288`；下文 `448×672`、`grid=(1,32,48)` 是单独锁定的 **Teaching Shape Record**，用于贯穿公式和逐层图。两者不是一次真实 processor 调用的输入/输出对，禁止把教学网格标成 canonical PNG 的观测值。纯公式、raster 重建和 fake adapter 边界为 `Syntax/Logic Checked`；权重加载后的实际 shape 为 `Hardware Required`。

## 视觉 Token 的纯计算

若处理器给出的视觉网格为 `(grid_t, grid_h, grid_w)`，空间合并边长为 `spatial_merge_size`，则合并后的视觉 Token 数为：

```text
visual_tokens = grid_t × (grid_h / spatial_merge_size) × (grid_w / spatial_merge_size)
```

这里要求 `grid_h` 和 `grid_w` 都能被合并边长整除；否则没有完整的合并块，计算会抛出 `ValueError`。可执行的通用公式在 [shape_math.py](../labs/common/shape_math.py) 中。

```mermaid
flowchart LR
    A[图片宽度 × 高度] --> B[所选模型修订版的处理器]
    B --> C[视觉网格 grid_t × grid_h × grid_w]
    C --> D[按 spatial_merge_size × spatial_merge_size 合并]
    D --> E[merged visual tokens]
```

这个公式不宣称任何特定 Qwen 版本的处理器输出。实际的 `(grid_t, grid_h, grid_w)` 必须从所选模型修订版的处理器读取，并由单次 [trace_qwen_vl.py](../labs/model_trace/trace_qwen_vl.py) 或完整 [run_canonical_qwen.py](../labs/native_generation/run_canonical_qwen.py) 记录。

## KV Cache 的纯内存计算

对连续的、每层均保存 Key 和 Value 的 KV Cache，字节数为：

```text
kv_cache_bytes = batch_size × num_layers × 2(K,V) × num_kv_heads
                 × sequence_length × head_dim × bytes_per_element
```

该基线只描述张量载荷：不包含页表、对齐、allocator 预留、元数据、量化尺度或运行时工作区。所有维度和每元素字节数必须为正数；否则 [shape_math.py](../labs/common/shape_math.py) 会抛出 `ValueError`。

## Qwen2.5-VL-7B 教学形状记录

下表固定到 `Qwen/Qwen2.5-VL-7B-Instruct@cc594898137f460bfe9f0759e9844b3ce807cfb5` 和 Transformers `v5.9.0`。它是由 checkpoint 配置与本页公式推导出的**教学样例**，不是本仓库在当前机器上的 weight-backed 观测；真正执行 [trace_qwen_vl.py](../labs/model_trace/trace_qwen_vl.py) 需要模型权重与兼容硬件，因此验证状态为 **Hardware Required**。

教学请求假定 processor 为单张图片给出 `image_grid_thw=[[1,32,48]]`，因此原始 patch 数为 `1×32×48=1536`。checkpoint 的 `spatial_merge_size=2`，调用 [shape_math.py](../labs/common/shape_math.py) 中同一公式得到：

```text
merged visual tokens = 1 × (32 / 2) × (48 / 2) = 384
```

再假定文本与特殊 token 共 96 个，则送入 decoder 的总序列长为 `S=384+96=480`。

| 位置 | 教学形状 | 形状来源 |
| --- | --- | --- |
| `processor.pixel_values` | `[1536, 1176]` | `1176 = 3 × temporal_patch_size(2) × patch_size(14)^2` |
| `processor.image_grid_thw` | `[1, 3]`，值 `[[1,32,48]]` | processor 元数据 |
| patch embedding 输出 | `[1536, 1280]` | 1536 patches，视觉 hidden size 1280 |
| 单视觉层的 Q/K/V | 各 `[1536, 16, 80]` | 16 heads，`head_dim=1280/16=80`；window attention 只改变分组，不改变该逻辑形状 |
| patch merger 输出 | `[384, 3584]` | 每 2×2 空间块合并为一个语言宽度向量 |
| `input_ids` / `attention_mask` | `[1, 480]` | 384 个视觉占位符 + 96 个文本/特殊 token |
| 融合后的 `inputs_embeds` | `[1, 480, 3584]` | 视觉特征按占位符位置写入语言 embedding 序列 |
| 多模态 `position_ids` | `[3, 1, 480]` | temporal / height / width 三条 MRoPE 坐标轴 |
| 单语言层 Q | `[1, 28, 480, 128]` | 28 query heads，`head_dim=3584/28=128` |
| 单语言层 K/V | 各 `[1, 4, 480, 128]` | 4 KV heads；GQA 在注意力计算时共享 K/V |
| 每个 decoder layer 输入/输出 | `[1, 480, 3584]` | residual stream 保持宽度与序列长 |
| 逻辑完整 logits | `[1, 480, 152064]` | checkpoint vocabulary size 152064；只记理论 shape |
| trace 实际物化 logits | `[1, 1, 152064]` | CLI 传 `logits_to_keep=1`，不分配完整 prefill logits |
| next-token 决策切片 | `[1, 152064]` | 从唯一物化的位置取出，再做 greedy `argmax` |

BF16 下，若为全部 28 层保存连续 KV，纯载荷为：

```text
1 × 28 × 2 × 4 × 480 × 128 × 2 bytes
= 27,525,120 bytes
= 26.25 MiB
```

该结果正是通用 `kv_cache_bytes` 公式在 `batch_size=1`、`num_layers=28`、`num_kv_heads=4`、`sequence_length=480`、`head_dim=128`、`bytes_per_element=2` 下的实例化，不含 allocator、分页和对齐开销。

## 原生生成的 shape 与 cache 时点

[generate.py](../labs/native_generation/generate.py) 的两条教学 loop 都只从末位置 `logits[:, -1, :]` 得到 `[B,152064]` 决策张量，再返回 `[B]` token IDs，并把它 unsqueeze 为 `[B,1]` 追加。naïve 路径每步 model input 为 `[B,480+i]` 且不保存 cache；cached 路径依次为 `[B,480]`、`[B,1]`、`[B,1]`。rich cached result 逐步保存 `phase/input_shape/attention_mask_shape/cache_position/position_ids_shape/rope_deltas_shape/cache_before/cache_after/token_id/stop_reason`。

[qwen2_5_vl.py](../labs/native_generation/qwen2_5_vl.py) 只适配 pinned Qwen2.5-VL：Prefill 把 `pixel_values/image_grid_thw/mm_token_type_ids` 与 `get_rope_index` 得到的三轴位置送入模型；之后的 Decode 只送 `[B,1]` 新 Token、完整 attention mask、`past_key_values`，并用 adapter 保存的 `rope_deltas` 构造 `[3,B,1]` position IDs。任一 Decode 视觉参数泄漏、非单 Token 输入或 cache 长度未按输入长度增长都会失败，不会静默产出 trace。

cache 长度在“model forward 已返回、当前 logits 选出的 token 尚未参加下一次 forward”的边界读取：Prefill 选出 `y1` 时为 `480`，Decode 1 选出 `y2` 时为 `481`。因此固定五输出样例在 `y5` 已选择但未回填时为 `484`，与[公式表](formulas.md)的测量时点一致。

### 来源差异与禁止外推

技术报告表格中的 7B 视觉 FFN 宽度 3456、词表 151646 与固定 checkpoint 配置中的 3420、152064 不一致。上表为可执行 trace 服务，故只采用 checkpoint 数值；报告数字不参与参数量或形状计算。Qwen3-VL、Qwen3.5 与 Qwen3.6 也不得套用这张 Qwen2.5-VL 表，版本边界见[来源登记表](source-registry.md)。

## 运行后替换教学记录的规则

真实 generation trace 必须把 requested revision、model/processor resolved commit、输入资产 identity/SHA-256、原图尺寸、processor 后尺寸、`image_grid_thw`、dtype、device、每步 cache/position 状态、最终 Token IDs/text/stop reason 一并保存，并对固定基线逐项记录 expected/observed/matched/availability。只有同一条记录中的 shape 才能沿图中的边相连；若任一值不同，应复制一份实验记录并重算下游视觉 Token、融合长度、Q/K/V 与 KV 载荷，不得只替换表格中的单个数字，也不得保留 `Verified`。
