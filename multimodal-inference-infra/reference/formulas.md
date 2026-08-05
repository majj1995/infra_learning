# 多模态推理公式表

本页公式与固定演算记录均为 `Syntax/Logic Checked`；其中的时间戳和吞吐是可复算教学数据，不是 GPU/NPU benchmark。硬件测量必须使用[指标规范](metrics.md)的事件 schema、环境字段与验证状态。

## 符号与事件

| 符号 | 含义 | 单位 |
| --- | --- | --- |
| `t0^p` | 测量面 `p` 的请求起点；server 为前端收到，client 为客户端发送 | s 或 ms |
| `t_i^p` | 同一测量面第 `i` 个输出 Token 事件；server 为前端发出，client 为客户端收到 | 与 `t0^p` 相同 |
| `t_done^p` | 同一测量面按协议记录请求进入成功、失败、取消或超时终态的事件 | 与 `t0^p` 相同 |
| `N_text` | 已包含约定控制/special token 的文本侧位置数 | token |
| `N_visual` | 视觉处理器合并后的视觉位置数 | token |
| `N_in` / `N_out` | 输入/输出 Token 数 | token/request |
| `T` | 外部基准测量窗口长度 | s |
| `C(t)` | 时刻 `t` 的在途请求数 | request |

`p∈{server,client}`。一个公式中的所有时间戳必须来自同一测量面、同一单调时钟；禁止用 server arrival 减 client receive。服务端与客户端指标分别命名，后者包含网络和客户端缓冲。

## Token 与序列长度

当视觉网格是 `(grid_t, grid_h, grid_w)`，空间 merge 边长为 `m`，且 `grid_h`、`grid_w` 均可被 `m` 整除：

```text
N_visual = grid_t × (grid_h / m) × (grid_w / m)
N_in = N_text + N_visual
```

若多个媒体项分别产生 `N_visual,j`，则在处理器没有复用/删减规则时对 `j` 求和；具体模型若加入额外占位或控制 Token，必须在处理器边界重新计数。可执行版本见 [shape_math.py](../labs/common/shape_math.py)。

## KV Cache 连续张量载荷

对每层形状一致、同时保存 K/V、无滑窗截断的 dense cache：

```text
M_KV = B × L × 2 × H_KV × S × D_head × b
```

- `B`：缓存中的 sequence 数，`sequence`；
- `L`：层数，`layer`；
- `2`：Key 与 Value；
- `H_KV`：每层 KV head 数，`head/layer`；
- `S`：在**明确缓存时点**已写入的序列长度，`token/sequence`；
- `D_head`：每个 head 的元素数，`element/head`；
- `b`：每元素字节数，`byte/element`；
- `M_KV`：`byte`。

该式不含 block 尾部、页表、对齐、allocator 预留、量化 scale、运行时工作区、媒体缓存或跨层异形。滑窗/混合注意力、跨注意力或不同层缓存规格必须逐层求和，不能套一个全局 `S`。

## 单请求延迟

```text
TTFT^p = t1^p - t0^p, N_out >= 1                         [time/request]
ITL_i^p = t_i^p - t_(i-1)^p, i = 2..N_out                [time/interval]
TPOT^p = (t_N_out^p - t1^p) / (N_out - 1), N_out >= 2    [time/token]
last_token_latency^p = t_N_out^p - t0^p, N_out >= 1      [time/request]
E2E^p = t_done^p - t0^p                                   [time/request]
```

`E2E` 的终点始终是独立的 `t_done^p`，不能默认等于最后 Token。只有协议明确令 `t_done^p=t_N_out^p` 且 `N_out≥2` 时，才有特例 `E2E^p=TTFT^p+(N_out-1)×TPOT^p`；若同一协议下 `N_out=1`，则 `E2E^p=TTFT^p`。零输出请求没有 TTFT/ITL/TPOT（记为未定义而非 0）；失败请求若已 emit 足够 Token，Token 指标仍可按公式计算，但必须按失败终态分组。只要记录了 `t_done^p`，成功、失败、取消和超时请求的 E2E 都定义并分组聚合。

## 吞吐

本书默认事件窗口。对某一测量面上的开闭墙钟窗口 `(w0,w1]`，`T=w1-w0`：

```text
request_throughput = count(success completion events in window) / T [request/s]
output_throughput = count(output token emit events in window
                          from successful requests) / T             [token/s]
```

失败/取消请求的部分输出 Token 默认不进入分子，并作为 `partial_failed_output_tokens` 单独报告。窗口前已在途请求只贡献落入窗口的事件；窗口末未完成请求不把窗口外 Token 提前计入。连续开闭区间防止相邻窗口重复计数。若工具采用“封闭请求 cohort、全部完成后计数”，必须另命名并记录 cohort 与持续时间。不得用请求内部延迟之和替代 `T`。

## 并发

瞬时并发为 `C(t)`。窗口的时间加权平均并发：

```text
C_avg = (1 / T) × integral[w0,w1] C(t) dt          [request]
```

离散事件日志可把每段恒定并发 `C_k` 乘其持续时间 `Δt_k` 后求和，再除以 `T`。是否把排队请求计入在途集合必须写明。

## 跨请求 TPOT 与 ITL

令 TPOT 合格集合 `E={r | N_out,r≥2}`，`R_eligible=|E|`。请求等权 TPOT：

```text
mean_request_TPOT = (1/R_eligible) × Σ_(r in E) TPOT_r
```

Token 间隔等权 ITL：

```text
mean_global_ITL = Σ_(r in E) Σ_(i=2..N_out,r) ITL_(r,i)
                  / Σ_(r in E) (N_out,r - 1)
```

`E` 为空时两者均未定义。两者只有在每请求间隔数相同或数值恰好抵消时才相等。百分位必须在目标粒度的原始样本上计算，不能平均分桶百分位。

## 利用率

利用率不是单一通用公式。对“资源是否活跃”的时间指标，可以写为：

```text
U_active = active_time(resource, window) / T        [% or ratio]
```

对吞吐型计数器，工具可能报告 `observed_rate/theoretical_peak`；KV 使用率则可能是 `allocated_or_used_capacity/available_capacity`。三者分子不同，必须保留工具、计数器、设备、采样周期和聚合方式，不能互换。例：SMs Active、DRAM Throughput、Tensor Active、KV-cache usage 都是不同指标。

## Goodput

Goodput 与吞吐共用同一完成事件窗口 `W=(w0,w1]`，而不是另造 offered/arrival cohort：

```text
R_done^p(W) = {r | t_done^p(r) in (w0,w1]}

is_good(r) = success(r) AND (quality_pass(r) is True)
             AND all(defined(metric_j(r))
                     AND metric_j(r) satisfies SLO_j
                     for every metric j required by SLO)

goodput^p(W) = Σ_(r in R_done^p(W)) 1[is_good(r)] / T
                                                        [good request/s]
```

`quality_pass∈{true,false,null}`，其中 `null` 表示质量未评估，绝不等价于 `true`；每次可发布实验必须保存预先声明的 `quality_rule_id`，使规则、阈值与评分器身份可追溯。本书采用严格的未定义规则：质量门或 SLO 要求的任一指标未定义，则该终态请求不算 good，并增加相应 undefined count。因此 `N_out=1` 的请求在 SLO 含 TPOT 时不算 good；`N_out=0` 时 TTFT/TPOT 均未定义。不得把这些请求从窗口集合静默删除。

窗口开始前已在途、但在 `W` 内 done 的请求属于 `R_done`；窗口内到达但在 `w1` 后 done 的请求不属于当前窗口，只进入其实际完成的后续窗口。滚动完成窗口不向当前窗口 drain。有限压测在停止发压后继续记录独立的 drain 窗口，并分别报告，不把 drain 完成事件回填到先前窗口。还须报告 `|R_done|`、good 数、各终态数、`undefined_slo_count` 与 offered load。

若以合规输出 Token 为分子，名称必须写成 `good output token/s` 并给出失败/超限请求 Token 的处理规则。没有完整 SLO、窗口与未定义策略的“goodput”不可复现。

## 固定演算记录

本书统一使用 `N_text=96`、`grid=(1,32,48)`、`m=2`、`N_visual=384`、`N_in=480`、`N_out=5`，时间戳 `(t0,t1,t2,t3,t4,t5)=(0,120,145,173,203,235) ms`。教学协议显式规定最终 Token emit 同时结束请求，即 `t_done=t5=235 ms`。由此：

```text
TTFT = 120 ms/request
ITL = [25, 28, 30, 32] ms
TPOT = 28.75 ms/token
last_token_latency = E2E = 235 ms/request  # 仅因本例 t_done=t5
output_throughput over (0,235 ms] = 21.2766 token/s
```

在 `t5` 已发出第五个 Token、但它尚未回填模型的真实边界，`B=1,L=2,H_KV=4,S=480+4=484,D_head=8,b=2`，`M_KV=123,904 byte=121.0 KiB`。

## 图—公式—观测一致性索引

| 公式边界 | 主图与章节 | 可执行/观测入口 | 不可外推 |
| --- | --- | --- | --- |
| `N_visual`、`N_in` | [图 1-2](../textbook/01-foundations/02-request-and-token-model.md)、[图 2-1/2-2](../textbook/02-qwen-vl-native-model/01-input-processor.md) | [shape_math.py](../labs/common/shape_math.py)、[模型 trace](../labs/model_trace/trace_qwen_vl.py) | 通用公式不决定某 revision 的 processor grid |
| `M_KV` | [图 2-8](../textbook/02-qwen-vl-native-model/04-language-decoder.md)、[KV Cache 图](../textbook/03-native-generation/04-kv-cache.md) | [shape_math.py](../labs/common/shape_math.py)、cached loop 的 cache 长度 | dense tensor 载荷不等于 paged allocator 峰值 |
| TTFT/ITL/TPOT/E2E | [图 1-3](../textbook/01-foundations/03-prefill-and-decode.md)、[图 1-4](../textbook/01-foundations/04-performance-metrics.md) | [benchmark schema/summarizer](../labs/benchmark/summarize.py) | 服务间隔不等于单个 Prefill/Decode kernel |
| 吞吐、并发、Goodput | [图 7-1](../textbook/07-performance-and-troubleshooting/01-benchmark-methodology.md)、[图 7-2](../textbook/07-performance-and-troubleshooting/02-latency-throughput-memory.md) | [benchmark schema/summarizer](../labs/benchmark/summarize.py) | offered load、完成吞吐和 goodput 不可互换 |

如果图中的 shape、时间边界或样本集合与本表不一致，以锁定 revision 的真实 trace 和原始事件为准，随后同时修正文、图、公式及来源映射；不得只改图注掩盖差异。
