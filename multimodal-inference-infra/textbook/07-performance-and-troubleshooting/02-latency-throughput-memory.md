# 延迟、吞吐与内存：三本账必须对齐同一窗口

## 学习目标

- 从同一组 raw events 复算 E2E、TTFT、ITL、TPOT、吞吐与 Goodput 输入。
- 区分成功主分布、失败终态分布、零输出与单 Token 的 eligibility。
- 用权重、KV、activation/workspace、allocator、媒体缓存和 graph 分项解释峰值内存。

## 为什么存在

高 TTFT 不等于 Prefill kernel 慢，高 TPOT 也不等于每次 Decode forward 都慢。排队、processor、调度、collective、detokenize 和网络缓冲都可能进入用户可见时间；请求间又能互相重叠，所以系统吞吐不能由单请求时长相加得到。内存同样不能只用参数量加 KV 公式解释：graph pool、workspace、媒体 embedding cache 与 allocator reserved 都可能决定 OOM 边界。

本章的指标定义完全复用[Task 3 指标规范](../../reference/metrics.md)，不把 vLLM 内部阶段 histogram 改名为客户端 E2E。

## 输入

每条请求至少需要同一测量面的：

- `t0`、全部 `token_times`、独立协议终态 `t_done`；
- `N_text`、processor 实测 `N_visual`、`N_in`、`N_out`；
- success/failed/cancelled/timeout、error type、三态 `quality_pass=true/false/null` 与 `quality_rule_id`；
- `scheduled_time`、processor/queue/prefill/decode/output 子区间（若可得）；
- 固定 `(w0,w1]` 与是否为 baseline/profile/drain；
- 分阶段 live/reserved/peak memory、KV blocks、媒体 cache、graph/workspace 与每 rank 值。

客户端与服务端应分别保存 measurement plane。客户端 `send→receive/done` 含网络与客户端缓冲；服务端 `arrival→emit/done` 不含客户端段，两者禁止交叉相减。

## 计算过程

### 延迟账

沿用固定事件：`t0=0`，Token 在 `120,145,173,203,235 ms` emit，协议终态在 `250 ms`：

```text
TTFT = 120 - 0 = 120 ms
ITL  = [25, 28, 30, 32] ms
TPOT = (235 - 120) / (5 - 1) = 28.75 ms/token
E2E  = 250 - 0 = 250 ms
tail completion = 250 - 235 = 15 ms
```

`E2E=TTFT+(N_out-1)×TPOT` 在这里不成立，因为 `t_done` 晚于最后 Token。零输出请求的 E2E 仍定义，TTFT/ITL/TPOT 未定义；单 Token 请求定义 E2E/TTFT，但 TPOT 未定义。失败请求若已 emit 可计算 Token 指标，但必须按失败终态分组，不能混入无标签的成功 P99。

聚合时，unqualified E2E/TTFT/TPOT 主分布只使用完成窗口内成功请求：E2E 包含零输出成功；TTFT 要求 `N_out≥1`；TPOT 要求 `N_out≥2`。成功 ITL 主分布从同一 cohort 展平所有原始相邻 Token intervals，单 Token 和零输出没有 interval。默认输出给出 E2E/TTFT/TPOT 的请求级 mean/P50/P90/P99、TTFT max，以及 ITL 的 interval-equal mean/P50/P90/P99/max；失败、取消和超时按同一规则另分组，不能混入成功主分布。

### 吞吐与 Goodput 账

在 `(w0,w1]`：

```text
request throughput = success done events / window seconds
output throughput  = successful output token events / window seconds
```

成功请求在窗口内 emit、但窗口后才 done 的 Token 仍进入本窗输出吞吐；完成于本窗的请求也不能把窗口外 Token 整包计入。失败/取消的部分输出单列。`summarize.py` 据此分别输出 `successful_output_token_event_count` 和 `partial_failed_output_token_event_count`。

Goodput 分母是同一窗口的全部 `R_done`，判定为 `success AND quality_pass is True AND every required SLO metric is defined and passes`。`quality_pass=None` 表示未评估，质量是实验 SLO 必需门时必须严格判非 good；它不能因字段缺失而升级为 pass。聚合器保留 quality defined/pass/fail/undefined、`quality_rule_id` 是否定义，以及 E2E/TTFT/TPOT defined counts；具体规则 identity 和 SLO 阈值由实验卡声明后在 raw 请求级应用。若 SLO 含 TPOT，单 Token 请求因 undefined 严格判非 good，不能从分母删除。

### 百分位账

线性插值使用排序值 `x` 与位置 `h=(n-1)q`；`h` 落在两个索引之间时线性插值。例如 `[10,20,40,80]` 的 P50 为 `30`，P90 为 `68`。TTFT/TPOT/E2E 按请求粒度；ITL 按相邻 Token interval 粒度。先求每请求 TPOT 再做 P99，和把全部 ITL 混在一起做 P99，不是同一指标。

### 内存账

在同一明确时点按可解释项核算：

```text
M_device_peak >= M_weights + M_KV_live + M_activations_workspace
                 + M_media_cache + M_graph_pools + M_runtime_live

allocator_reserved = allocator_live + reusable_free_blocks + fragmentation
```

KV 连续载荷沿用 `B×L×2×H_KV×S×D_head×bytes`，但 Paged KV 还需 block 尾部、对齐、页表/metadata 与混合 attention 逐层差异。`reserved` 不是 live tensor 总和；驱动报告的 device memory 又可能含上下文、通信 buffer 和其他进程。必须同时记录：

| 时点 | 需要比较的值 | 典型解释 |
| --- | --- | --- |
| 进程启动后 | context/runtime/communication 基线 | 与模型无关的常驻项 |
| 权重加载后 | weight live、quant metadata | dtype/量化与复制 |
| profile/dummy run 峰值 | activation/workspace/compile | 决定可留给 KV 的预算 |
| KV 池初始化后 | KV reserved blocks | 容量，不等于当下 used |
| processor/encoder 热后 | media cache 与临时 tensor | 多图/分辨率增长 |
| 稳态压力峰值 | per-rank live/reserved/used KV | OOM 或 preemption 证据 |

GPU 用 PyTorch memory stats/snapshot 与 Nsight 时间线交叉；NPU 用 `torch_npu`/Ascend profiler memory 视图与服务级 KV 记录交叉。两个后端的字段名可以不同，但账本类别与采样边界必须相同。

## 输出

结果表至少包含：窗口与 measurement plane；各终态请求数；成功 E2E/TTFT/TPOT 的 eligible count 与 mean/P50/P90/P99，TTFT max；ITL eligible-request/interval count 与 interval-equal mean/P50/P90/P99/max；失败/取消/超时的对应独立分组；成功 done/emit 与失败部分 emit；请求/输出 throughput；质量 defined/pass/fail/undefined、rule-defined count、Goodput SLO/undefined/good count；各 rank 分阶段 live/reserved/peak memory；workload 的 text/visual/output 分布。

不能用单一“GPU/NPU 利用率”补齐缺失证据。SM/AI Core active、DRAM/HBM throughput、Tensor/Vector unit、KV usage、host processor 和 collective 时间必须分别命名。

## 图解

```mermaid
flowchart LR
    A[t0 client send or server arrival] --> B[input and media processor]
    B --> C[queue and admission]
    C --> D[prefill and visual encoder]
    D --> E[t1 first visible token]
    E --> F[decode and scheduler gaps with raw ITL intervals]
    F --> G[tN final token]
    G --> H[t_done protocol terminal]
    A -.E2E.-> H
    A -.TTFT.-> E
    E -.request equal TPOT over N_out minus 1.-> G
    F -.interval equal ITL samples.-> J[ITL mean percentiles and max]
    H --> Q{quality true false or null}
    Q --> R[Goodput candidate only when explicitly true]
    D -.weights plus workspace plus media cache.-> I[device memory peak]
    F -.KV live plus graph and allocator.-> I
```

**图 7-2　延迟、质量与内存分解。** 箭头是因果阶段，不表示跨请求时这些阶段互不重叠；E2E/TTFT 使用可见事件，内部 Prefill/Decode 只作定位证据。TPOT 先在请求内平均再按请求等权聚合，ITL 则把原始 interval 等权聚合；质量未知不通过 Goodput 门。内存峰值必须在实际时点合并分项，而不是把不同时间的 maxima 相加。

## 源码入口

- [RequestObservation](../../labs/benchmark/schema.py)：E2E、TTFT、ITL、`N_out-1` TPOT。
- [summarize](../../labs/benchmark/summarize.py)：线性插值、成功主分布、终态与窗口事件计数。
- [shape_math.py](../../labs/common/shape_math.py)：视觉 Token 与基础 KV bytes 演算。
- vLLM 生产指标把 queue/prefill/decode、TTFT/ITL/E2E、KV usage 分开暴露；固定版本入口见[来源登记表](../../reference/source-registry.md)。

## 实验

状态：数值 helper `Syntax/Logic Checked`；设备 memory/throughput `Hardware Required`。

```bash
cd multimodal-inference-infra
.venv/bin/python -m pytest tests/test_benchmark_summary.py -v
```

目标测试用手算时间戳覆盖独立 `t_done`、线性插值、失败与零输出、单 Token、`(w0,w1]` 边界以及 emit/done 不同 cohort。

## 常见误区

- 把最后 Token 当 `t_done`，会丢掉 final chunk、finish reason 或错误确认的尾段。
- 把 `E2E/N_out` 叫 TPOT，既混入 TTFT 又用错分母。
- 输出吞吐按本窗完成请求的完整输出长度求和，会把窗外事件提前或延后。
- SLO 不要求 TPOT，所以可以删除单 Token 请求；Goodput 分母仍是完整 `R_done`。
- allocator reserved 全是碎片；其中也可能有可复用 cache/pool，需用 snapshot 和生命周期证明。
- 峰值权重、峰值 KV 和峰值 workspace 可直接相加；它们可能不在同一时点，需时间线。

## 参考资料

- [TensorRT-LLM 1.2.0 Serving Benchmark](https://nvidia.github.io/TensorRT-LLM/1.2.0/commands/trtllm-serve/run-benchmark-with-trtllm-serve.html)：官方 TTFT/ITL/`N_out-1` TPOT 定义。
- [vLLM v0.18.0 Metrics Design](https://docs.vllm.ai/en/v0.18.0/design/metrics/) 与 [Production Metrics](https://docs.vllm.ai/en/v0.18.0/usage/metrics/)：服务/请求级指标和阶段边界。
- [Nsight Systems 2025.3 User Guide](https://docs.nvidia.com/nsight-systems/2025.3/UserGuide/index.html) 与 [vLLM-Ascend Service Profiling](https://docs.vllm.ai/projects/ascend/en/v0.18.0/developer_guide/performance_and_debug/service_profiling_guide.html)：GPU/NPU 时间线与服务级采集。
- 统一公式与访问记录见[来源登记表](../../reference/source-registry.md)。
