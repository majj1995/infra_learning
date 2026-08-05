# 场景决策：从业务 SLO 反推 workload 与系统选择

## 学习目标

- 把交互、吞吐、长上下文和多图场景转成可测 workload vector。
- 依据 Goodput、质量、容量和运维边界选择配置，而不是只追峰值 token/s。
- 明确 GPU 结论迁移到 NPU 时哪些可复用、哪些必须重测。

## 为什么存在

同一模型没有脱离场景的“最快配置”。交互式多模态强调 TTFT/ITL 和质量；离线吞吐强调在内存内完成总量；长上下文受 KV 容量和 Prefill 干扰；多图请求还可能先被媒体处理、视觉 encoder 或媒体 cache 限制。把一个短文本 benchmark 的峰值 token/s 用来选择生产 VLM 后端，通常是在优化不同问题。

决策输入必须是业务请求分布和 SLO，而不是一条平均请求。输出也不是“GPU 或 NPU”二选一，而是一组可验证的 model/backend/dtype/parallel/scheduler/capacity 方案与回退边界。

## 输入

把场景写成 workload vector：

```text
W = distribution(
  text_tokens, image_count, processed_grids, visual_tokens,
  requested_and_actual_output_tokens, arrival_process,
  concurrency, prefix_reuse, quality_class, cancellation
)
```

再声明 SLO：TTFT、TPOT/ITL、E2E、error/timeout、任务质量、成本或能耗边界，以及必需指标 undefined 的严格规则。容量还要给出最大并发上下文、最大图片数/分辨率和可接受的降级策略。

环境候选必须通过[后端兼容矩阵](../../reference/compatibility-matrix.md)：model architecture、multimodal feature、dtype/quant、attention/backend/kernel、compile/graph、TP/PP/DP 与确切硬件/软件行是组合属性。

## 计算过程

### 场景 A：低并发交互式 VLM

首要目标通常是 TTFT、ITL 尾部与输出质量。request mix 必须保留真实图片数和 processor 网格；把 max concurrency 拉满得到的峰值吞吐不是用户场景。先减少 input/processor 冷路径、验证视觉/文本 prefix reuse，再在不破坏 TPOT 的条件下选择 chunked Prefill 与 batching。若媒体 I/O 在客户端，分别报告 client/server TTFT。

### 场景 B：高吞吐异步或离线

首要目标是给定质量和错误率下的 completed request/output Goodput。可以探索更大 batch、max sequences、DP/TP 与量化，但要同时报告峰值内存、失败/重试和 output-length mix。离线封闭 cohort 与在线完成事件窗口必须分名；不能把 drain 时间排除后仍称完整作业吞吐。

### 场景 C：长上下文文档/视频问答

输入长度和视觉位置共同扩大 Prefill、KV 与调度占用。对 `(text, visual, output, concurrency)` 做容量阶梯，分别记录 success、preemption、KV usage 与 OOM。prefix reuse 只有在实际 cache key/recompute 证据存在时才计收益。若长 Prefill 插入 Decode，检查 TTFT 改善是否以在线请求 TPOT 尾部为代价。

### 场景 D：多图或高分辨率

原始像素增长可能先改变 resize/grid，再增加 raw patch、merge 后 `visual_tokens`、视觉 encoder 工作和语言序列长度。实验要独立 sweep 图片数与每图 grid，避免“总像素相同”掩盖每图边界/模板/缓存开销。正确 lever 可能是输入政策、processor cache、encoder cache、视觉 batching 或分辨率，而不是语言 Decode kernel。

### 场景 E：GPU → NPU 迁移

可迁移的是业务 workload、raw request events、质量集合、阶段定义、逻辑 shape/bytes 和 SLO；不可直接迁移的是 kernel/operator 名、graph 捕获条件、dtype/量化支持、memory allocator、collective 实现、峰值/带宽 ceiling 与性能数字。

迁移顺序固定为：兼容性 → 单请求 eager 质量 → 单设备阶段对齐 → compile/graph → 容量 → 多卡 collective → 稳态性能。若前一门失败，停止后续性能比较并记录 compatibility/correctness incident。

### 决策表

| 业务主目标 | 首要指标 | 最先 sweep | 决策门 | 不应先做 |
| --- | --- | --- | --- | --- |
| 交互多模态 | TTFT/ITL P99、质量 | 图片 grid、processor cache、低并发 scheduler | Goodput 与质量同时过线 | 只追最大 batch |
| 在线高吞吐 | Goodput、error、P99 | offered load×concurrency、batch/token budget | 找 knee point 而非过载峰值 | 用 arrival 数作吞吐 |
| 离线作业 | 完整 cohort throughput、质量、峰值内存 | batch、并行、dtype/quant | 包含 drain 的作业时间 | 把 online P99 当唯一目标 |
| 长上下文 | E2E/TTFT、KV capacity、preemption | text/visual/output×concurrency | 无 OOM 且尾延迟过线 | 只测单请求最大长度 |
| GPU/NPU 迁移 | correctness parity 后的分阶段指标 | eager→graph→multi-rank | 每层都可反证 | 从 GPU 数字推 NPU 收益 |

## 输出

场景决策记录应给出：workload vector/version、SLO、非空 `quality_rule_id` 及三态质量计数、候选兼容行、容量边界、基线与每个单变量实验、Goodput knee、峰值内存、GPU/NPU 分阶段证据、选择与回退方案。只有 `quality_pass is True` 可进入质量通过集合，未评估请求不得静默算 good。若硬件实验未做，方案状态只能是 `Hardware Required`，不能填入估算“提升百分比”。

建议把最终选择表达为条件句，例如：“在 workload hash X、完成窗口 W、质量规则 Q 下，配置 A 满足 SLO；当 visual tokens 或并发超过容量门槛 C 时回退到输入降级/队列/配置 B。”这比“配置 A 最快”更可操作。

## 图解

```mermaid
flowchart TD
    A[冻结同一 workload raw events quality] --> B{NPU 精确 product 与软件兼容行已确认吗}
    B -->|否| Z[停止 性能结论为 Hardware Required]
    B -->|是| C[单请求 eager 输出与 selected numerics 对齐]
    C --> D{质量容差与 finish reason 通过吗}
    D -->|否| Y[accuracy or compatibility incident]
    D -->|是| E[对齐 processor Prefill Decode output 阶段]
    E --> F[分别验证 compile graph fallback]
    F --> G[按 text visual output concurrency 做容量阶梯]
    G --> H[独立最小 HCCL 后再做多 rank]
    H --> I[同完成窗口的 TTFT TPOT throughput Goodput]
    I --> J{结论在重复运行与反证中成立吗}
    J -->|否| K[保留平台特定结论]
    J -->|是| L[只迁移业务级决策 不迁移 kernel ceiling]
```

**图 7-5　GPU→NPU 结论迁移检查。** 每个 gate 都保留 GPU/NPU 各自 evidence；性能比较在兼容性和质量之后，GPU 的 kernel/graph/collective 结论不能自动越过设备边界。

## 源码入口

- [benchmark schema/summarizer](../../labs/benchmark/summarize.py)：两个后端共用 raw schema、完成窗口与聚合。
- [视觉 Token 公式](../../labs/common/shape_math.py)：从 processor grid 计算 merge 后视觉位置。
- [vLLM 多模态执行](../05-vllm-architecture/05-multimodal-execution.md)：processor/encoder cache 与 runner 边界。
- [可移植性边界](../06-gpu-and-ascend-backends/05-portability-boundaries.md)：GPU/NPU shared contract 和 backend replacement point。
- 版本、模型支持与 profiler 的官方依据见[来源登记表](../../reference/source-registry.md)。

## 实验

状态：场景方法 `Syntax/Logic Checked`；真实选择 `Hardware Required`。为四个场景各生成固定 request-id JSONL，至少覆盖图片数 `1→N`、每图 grid 变化、长上下文与输出长度分桶。先在同一后端寻找 Goodput/容量边界，再按图 7-5 在第二后端逐门验证；不要同时改变 dtype、并行度与输入政策。

## 常见误区

- 峰值 output token/s 是所有业务的首要指标；交互场景常由 TTFT/ITL/质量约束。
- 图片总像素相同就能代表相同工作量；图片数量、每图 grid、模板与 cache identity 都会改变路径。
- 长上下文只增加 KV；它也扩大 Prefill、排队和 scheduler token budget 压力。
- GPU 支持某 dtype/quant/graph 就证明 NPU 同样支持；能力是完整软件/模型/硬件组合属性。
- 两后端最终 token 相同就证明精度等价；还应比较任务质量、finish reason、处理 token 数和允许的中间数值摘要。
- 性能失败可以用更短输入绕过后继续宣称原场景通过；那是新场景，必须新命名。

## 参考资料

- [MLPerf Inference Rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)：场景、LoadGen、SUT、质量与延迟约束的官方边界。
- [vLLM v0.18.0 Benchmark CLI](https://docs.vllm.ai/en/v0.18.0/benchmarking/cli/)：online serving 与 custom multimodal workload 入口。
- [vLLM v0.18.0 Production Metrics](https://docs.vllm.ai/en/v0.18.0/usage/metrics/)：请求、KV 和阶段观测。
- [vLLM-Ascend v0.18.0 Supported Models](https://docs.vllm.ai/projects/ascend/en/v0.18.0/user_guide/support_matrix/supported_models.html)：NPU 模型/特性门；版本映射见[来源登记表](../../reference/source-registry.md)。
