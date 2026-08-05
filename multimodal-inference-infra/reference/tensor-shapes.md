# 通用张量形状与内存基线

本指南的统一输入是 [canonical-vlm-scene.svg](../assets/samples/canonical-vlm-scene.svg) 与 [canonical_request.py](../labs/common/canonical_request.py) 定义的请求：识别三个彩色几何对象并逐字读取标签 `VLM-7`。请求使用贪心解码（不采样）、种子 `7` 和 `max_new_tokens=32`。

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

这个公式不宣称任何特定 Qwen 版本的处理器输出。实际的 `(grid_t, grid_h, grid_w)` 必须从所选模型修订版的处理器读取，并由 Task 4 记录。

## KV Cache 的纯内存计算

对连续的、每层均保存 Key 和 Value 的 KV Cache，字节数为：

```text
kv_cache_bytes = batch_size × num_layers × 2(K,V) × num_kv_heads
                 × sequence_length × head_dim × bytes_per_element
```

该基线只描述张量载荷：不包含页表、对齐、allocator 预留、元数据、量化尺度或运行时工作区。所有维度和每元素字节数必须为正数；否则 [shape_math.py](../labs/common/shape_math.py) 会抛出 `ValueError`。
