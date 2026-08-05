# Benchmark 方法：先冻结实验身份，再讨论快慢

## 学习目标

- 把一次 benchmark 写成可复跑的 workload、环境、事件窗口和质量契约。
- 区分预热、稳态测量、停止发压后的 drain 与 profiler 诊断窗口。
- 用同一份 API 无关 JSONL 让 GPU 与 NPU 走同一分析路径。

## 为什么存在

“并发 32、跑 1000 条”不足以复现实验。请求可能以 burst、固定间隔或泊松过程到达；图片数量、resize 后网格、输出长度和 prefix 复用会改变工作量；首次编译、图捕获与冷 cache 又会污染稳态。若两次运行没有相同的请求集合、到达时间和完成事件窗口，吞吐或 P99 的差异不能归因于后端。

本章继承[指标规范](../../reference/metrics.md)：E2E 终点是独立 `t_done`；TPOT 分母是 `N_out-1`；吞吐与 Goodput 使用同一开闭完成事件窗口 `(w0,w1]`。这里不重新定义指标，只规定怎样产生可比较的原始记录。

## 输入

一次运行先冻结四组身份。

| 组 | 必需字段 | 为什么不能省略 |
| --- | --- | --- |
| 系统 | model/processor revision、dtype、量化、引擎/后端完整版本、设备精确型号与数量、DP/TP/PP、容器或环境身份 | “同型号”不保证 kernel、graph、collective 或 allocator 相同 |
| workload | 固定 request id、文本/控制 Token、图片数与原始尺寸、processor 实际网格、`visual_tokens`、总输入与输出长度、sampling、`quality_rule_id` 与三态质量结果 | 图片像素不是语言侧视觉 Token；应按[输入处理](../02-qwen-vl-native-model/01-input-processor.md)的 `prod(grid)/m²` 记账；未评估质量不能默认为通过 |
| load | open/closed loop、到达分布与随机种子、offered request rate、max concurrency、请求 mix、运行时长 | `request_rate` 和 `max_concurrency` 回答不同问题；限并发可使实际到达率低于 offered load |
| measurement | client/server 测量面、单调时钟、warm-up 条件、`(w0,w1]`、drain、重跑次数、profiler on/off | 服务端与客户端时间戳不能交叉相减；profile 会改变被测程序 |

多模态 mix 至少分桶记录 `(image_count, original H×W, processed grid, visual_tokens, text_tokens, requested_output_tokens)`。只写文件大小或原始分辨率无法证明 processor 最终工作量。长上下文实验还要区分可复用 prefix、实际 cache-hit tokens 与重新计算 tokens。

## 计算过程

### 1. 先过正确性与兼容性门

先用单请求、eager、单设备验证输出结构和质量，再分别开启 dtype/量化、compile/graph、多卡与连续 batching。失败 arm 进入错误率、容量与兼容性表；OOM 或 unsupported operator 不得伪造 TTFT/吞吐。GPU/NPU 软件组合先按[兼容矩阵](../../reference/compatibility-matrix.md)核验。

### 2. 分开预热与测量

预热直到目标 steady-state 条件明确满足：模型加载完、允许的 compile/capture 已发生、allocator/KV 池稳定、processor/encoder/prefix cache 处于预先声明的冷或热状态。不要用“跑了 10 次”替代条件；动态 shape 或不同图片网格可能在第 11 次重新编译。

预热事件仍保存到独立文件，用来解释首次请求，但不混进稳态窗口。profiler 先关闭完成基线运行，再在代表性小窗口开启；profile 运行只用于定位，除非已经量化并报告开销，否则不与无 profile 性能数字混算。

### 3. 固定事件窗口

测量窗口为同一测量面的 `(w0,w1]`：

- 输出吞吐只数窗口内成功请求的 Token emit 事件；请求在窗口外完成也不影响该 Token 是否落窗。
- 请求吞吐只数窗口内的成功 `t_done`；窗口前已在途但本窗完成的请求计入。
- 延迟与 Goodput 的请求集合使用 `R_done={r|t_done∈(w0,w1]}`；按终态分组，不能把失败或零输出静默删除。
- 停止发压后的完成进入单独 drain 窗口，不回填原窗口。

有限数据集若选择“封闭 cohort、全部完成后计数”，必须另命名并保留 cohort 起止；它不能冒充本书默认事件窗口。

### 4. 保留原始记录再聚合

[RequestObservation](../../labs/benchmark/schema.py)保存 request id、输入/视觉/输出 Token、同一测量面的 `start_ms`、每个 Token 事件、独立 `end_ms`、终态、质量与 workload metadata。`first_token_ms=None` 明确表示零输出，不用 `0` 伪造 TTFT。`quality_pass` 必须解释为 `true/false/null`：`null` 是未评估，不是通过；可发布的质量门还应在 raw record 中保留非空 `quality_rule_id`，使阈值、数据版本或评分器变更可追溯。

[summarize.py](../../labs/benchmark/summarize.py)与服务 API 解耦：adapter 只负责把 HTTP/SSE、RPC 或离线 runner 事件翻译成 JSONL；纯函数负责百分位和窗口聚合。CLI 输出同时带 summary 和原始 observations，GPU/NPU 结果可以复用同一 downstream 检查。

### 5. 设计重复运行

每个配置至少保存多次独立运行和随机种子。先比较每次的完整请求级分布、失败数、窗口事件数和 workload hash，再报告跨运行的 median、min/max 或置信区间。不能先计算每分钟 P99，再平均为“全场 P99”；全场百分位必须从目标粒度原始样本一次计算。若运行间变异超过预设门槛，先查 thermal/power、邻居干扰、cache 状态、输入顺序和动态编译，不能只挑最好的一次。

## 输出

最小运行包包含：

1. `environment.json`：版本、硬件、拓扑、配置和验证状态；
2. `workload.json`：数据集 identity、request mix、visual-token 账本、到达分布/种子；
3. `observations.jsonl`：未经聚合的请求/Token 事件、终态、三态质量、`quality_rule_id` 与 metadata；
4. `summary.jsonl`：窗口边界、eligible/undefined counts、mean/P50/P90/P99、TTFT/ITL max、请求/输出吞吐、ITL interval 分布与 Goodput 输入；
5. `profile/`：独立诊断窗口和采集开销说明；
6. `quality.json`：`quality_rule_id` 对应的任务规则、阈值、数据/评分器版本和 GPU/NPU 对照结果；summary 中同时核对 quality defined/pass/fail/undefined 与 rule-defined counts。

任何真实设备结果都要标 `Verified`；本仓库的纯 Python 聚合器为 `Syntax/Logic Checked`，未运行 GPU/NPU workload 的章节结论为 `Hardware Required`。

## 图解

```mermaid
flowchart LR
    A[兼容性与单请求质量门] --> B[冷启动记录]
    B --> C[条件式 warm-up]
    C --> D[w0 开始稳态窗口]
    D --> E[固定 arrival 与 request mix]
    E --> F[w1 结束稳态窗口]
    F --> G[独立 drain 窗口]
    G --> H[关闭 profiler 的基线摘要]
    H --> I[代表性 profiler 诊断窗口]
    I --> J[重复运行与方差检查]
    D -.只计 t in open-closed window.-> K[emit 事件吞吐]
    F -.只计 done in open-closed window.-> L[延迟与 Goodput cohort]
```

**图 7-1　Benchmark 时间线。** warm-up、稳态、drain 与 profile 是四个不同窗口；吞吐的 Token emit 集合和延迟/Goodput 的 completion cohort 共用墙钟边界，但事件类型不同。

## 源码入口

- [schema.py](../../labs/benchmark/schema.py)：API 无关的 raw request schema 与 JSONL round-trip。
- [summarize.py](../../labs/benchmark/summarize.py)：线性插值百分位、完成事件窗口和 CLI。
- [指标规范](../../reference/metrics.md)与[公式表](../../reference/formulas.md)：唯一指标口径。
- vLLM `v0.18.0` `vllm bench serve`：请求率、最大并发、multimodal dataset 与详细结果参数；精确官方入口见[来源登记表](../../reference/source-registry.md)。

## 实验

状态：聚合器 `Syntax/Logic Checked`；真实 GPU/NPU benchmark `Hardware Required`。用固定教学事件生成一条 JSONL 后运行：

```bash
cd multimodal-inference-infra
.venv/bin/python -m pytest tests/test_benchmark_summary.py -v
.venv/bin/python -m labs.benchmark.summarize observations.jsonl \
  --window-start-ms 0 --window-end-ms 235 --output summary.jsonl
```

输入 adapter 必须保留 raw timestamps 和 workload metadata；不要把服务响应字段名硬编码进 summary 函数。

## 常见误区

- warm-up 请求也来自同一数据集，所以可以混入稳态；compile/cache 状态不同，必须分窗。
- 配置了并发 64 就代表观察到并发 64；还要从 arrival/done 事件构造实际 `C(t)`。
- 原始分辨率相同就代表视觉工作量相同；processor resize/grid/revision 才决定视觉位置。
- profile 图更详细，因此数字更可信；采集本身会扰动时间和内存。
- 三次运行取最好值就是设备能力；这隐藏 run-to-run variance。
- 失败请求不影响性能；它们必须留在完成 cohort、错误与部分输出计数中。

## 参考资料

- [vLLM v0.18.0 Benchmark CLI](https://docs.vllm.ai/en/v0.18.0/benchmarking/cli/) 与 [`vllm bench serve`](https://docs.vllm.ai/en/v0.18.0/cli/bench/serve/)：官方 workload/arrival/concurrency/multimodal 参数。
- [MLPerf Inference Rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)：SUT、LoadGen、场景、延迟与质量边界。
- [vLLM-Ascend v0.18.0 Service Profiling Guide](https://docs.vllm.ai/projects/ascend/en/v0.18.0/developer_guide/performance_and_debug/service_profiling_guide.html)：服务级与 operator 级 profiler 的不同范围。
- 访问日期、固定版本与指标事实见[来源登记表](../../reference/source-registry.md)。
