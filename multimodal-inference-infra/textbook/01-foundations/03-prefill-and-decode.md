# Prefill 与 Decode：同一序列的两种执行形态

## 学习目标

- 解释 Prefill 如何建立上下文状态，Decode 如何逐步扩展状态。
- 从 Token 时间戳计算 ITL 与单请求 TPOT。
- 在明确缓存时点的前提下计算连续 KV 张量载荷。

## 为什么存在

自回归生成并不是把 480 个输入 Token 和 5 个输出 Token 一次性算完。输入上下文可以成段处理，而后续输出依赖之前的结果，通常逐步产生。Prefill 与 Decode 的张量形状、缓存行为和资源压力不同；只报告一个“模型延迟”会掩盖首 Token 等待和流式节奏的差异。

## 输入

继续使用同一演算记录：`N_input=480 token`。本章选择**服务端测量面**：`t0=0 ms` 是引擎前端收到请求，`t_i` 是同一台服务器的单调时钟记录前端发出第 `i` 个 Token。它们不是客户端接收时间。

| 事件 | `t1` | `t2` | `t3` | `t4` | `t5` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 累计时间 | 120 ms | 145 ms | 173 ms | 203 ms | 235 ms |
| Token 序号 | 1 | 2 | 3 | 4 | 5 |

这些是可复算的教学时间戳，不是 GPU/NPU 实测成绩，状态为 `Syntax/Logic Checked`。

## 计算过程

### Prefill

Prefill 从尚未缓存的输入上下文计算隐藏状态与每层 K/V，并从最后位置的 logits 选择第一个输出 Token。本例把前端处理、可能的排队和 Prefill 都包含在“前端收到→前端发出”的服务端 `t0→t1` 边界中，因此：

```text
TTFT = t1 - t0 = 120 ms - 0 ms = 120 ms/request
```

“Prefill 一次处理全部输入”是基本形态，不是调度承诺；chunked prefill 可以分多步处理长提示词，prefix cache 命中也可以跳过已缓存位置。

### Decode

第一次 Decode 以第一个输出 Token 和已有 KV 为状态，产生第二个输出 Token；之后逐步重复。第 `i` 个可观测间隔为：

```text
ITL_2 = 145 ms - 120 ms = 25 ms
ITL_3 = 173 ms - 145 ms = 28 ms
ITL_4 = 203 ms - 173 ms = 30 ms
ITL_5 = 235 ms - 203 ms = 32 ms
```

单请求 TPOT 是这四个 Decode 间隔的平均，而不是 `E2E/N_out`：

```text
TPOT = (25 + 28 + 30 + 32) ms / 4 token
     = 115 ms / 4 token
     = 28.75 ms/token
```

单 Token 响应没有 Token 间隔，因此 TPOT/ITL 未定义，不能硬记为 `0 ms/token`。

### KV Cache 载荷

KV Cache 使后续步骤复用历史 Token 的 K/V，而不重新计算全部历史。本例把缓存边界固定在 `t5`：第五个输出 Token 已由“输入第四个输出 Token”的 Decode forward 产生并发出，但它自己还没有回填模型。因此缓存含 480 个输入 Token 和前 4 个输出 Token，`sequence_length=480+4=484 token`。

沿用 Task 2 helper 的小型演算参数：`num_layers=2 layer`、`num_kv_heads=4 head/layer`、`head_dim=8 element/head`、`bytes_per_element=2 byte/element`、`batch_size=1 sequence`：

```text
KV bytes = 1 sequence × 2 layer × 2(K,V) × 4 head/layer
           × 484 token × 8 element/head × 2 byte/element
         = 123,904 byte
         = 121.0 KiB
```

这是连续、每层相同形状的 K/V 张量载荷，不含 block 尾部空间、页表、对齐、allocator 预留、量化 scale、媒体编码缓存或工作区。生产模型必须替换为实际层数、KV 头数、head dim 与 dtype。

## 输出

本章执行模型的输出是两组可分离观测：

- Prefill：处理/命中的输入 Token 数、Prefill 区间、首 Token 时间、建立的 KV 长度；
- Decode：每个输出 Token 的完成时间、ITL 分布、请求 TPOT、每步新增/接受 Token 数与 KV 增长。

这些观测应与[公式基线](../../reference/formulas.md)共享符号，不能由平均 E2E 反推丢失的尾延迟。

## 图解

```mermaid
flowchart LR
    A[t0=0 ms<br/>request 到达]
    B[前端处理 / 排队]
    C[Prefill<br/>处理 480 input token<br/>建立 KV]
    D[t1=120 ms<br/>输出 token 1]
    E[Decode step 1<br/>25 ms]
    F[t2=145 ms<br/>输出 token 2]
    G[Decode step 2<br/>28 ms]
    H[t3=173 ms<br/>输出 token 3]
    I[Decode step 3<br/>30 ms]
    J[t4=203 ms<br/>输出 token 4]
    K[Decode step 4<br/>32 ms]
    L[t5=235 ms<br/>输出 token 5]
    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K --> L
```

**图 1-3　Prefill/Decode 时间线。** 从左到右读取：请求先经历前端、排队和 Prefill，到 `t1` 才出现第一个 Token，这整段是本例 TTFT；之后四个 Decode step 分别连接相邻 Token，边长就是四个 ITL。TPOT 对四条 Decode 边取平均，不能把左侧 TTFT 混进去。

## 源码入口

- 输入/视觉 Token 基线：[reference/tensor-shapes.md](../../reference/tensor-shapes.md)
- KV 字节计算：[labs/common/shape_math.py](../../labs/common/shape_math.py)
- 全书公式：[reference/formulas.md](../../reference/formulas.md)

## 实验

状态：`Syntax/Logic Checked`。直接调用 helper 复算本章 KV 结果：

```bash
cd multimodal-inference-infra
.venv/bin/python - <<'PY'
from labs.common.shape_math import kv_cache_bytes
b = kv_cache_bytes(2, 4, 8, 484, 2, batch_size=1)
print(b, b / 1024)
PY
```

预期输出 `123904 121.0`。这不分配真实缓存，也不验证设备额外开销。

## 常见误区

- **TTFT 就是 Prefill kernel 时间。** 本例 TTFT 从前端到达起算，还含输入处理和排队；kernel-only 区间必须另命名。
- **Decode 永远每步一个新 Token。** 标准自回归是这一基线，但 speculative decoding 等机制可让一步接受多个 Token；时间戳仍应按已声明测量面上的 Token 事件定义。
- **TPOT 等于 E2E 除以输出 Token 数。** TPOT 排除 TTFT，分母是 `N_out-1`。
- **缓存长度必然是输入加所有已返回 Token。** 最后返回 Token 是否已经作为下一步输入写入 KV 取决于测量时点，必须显式写明。

## 参考资料

- [Transformers v5.0.0 Cache Strategies](https://huggingface.co/docs/transformers/v5.0.0/kv_cache)：KV 复用、增长及 prefill cache 的官方说明。
- [vLLM v0.18.0 Metrics Design](https://docs.vllm.ai/en/v0.18.0/design/metrics/)：Prefill、Decode、TTFT 与 ITL 的事件边界。
- 本书核验记录见[来源登记表](../../reference/source-registry.md)。
