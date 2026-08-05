# Incident Runbook：从业务症状追到 GPU/NPU 证据层

## 学习目标

- 用同一 request id 和完成事件窗口在 frontend、Core、Runner、backend 与设备层定位。
- 为高 TTFT、高 TPOT、KV OOM 与 GPU/NPU 分歧选择最小证据和反证实验。
- 定义止损、corrective、回归与升级边界，避免在事故中无界 profile。

## 为什么存在

事故中的“慢、OOM、结果不同”只是症状。高 TTFT 可能发生在图片 fetch/processor、Core queue、KV admission、视觉 encoder、Prefill、collective 或首个 SSE flush；高 TPOT 可能是 Decode kernel、Prefill 干扰、preemption、rank skew 或输出 backpressure。若没有共同 request id、raw events 和版本身份，团队会在不同时间窗上各自证明一个无关结论。

runbook 的目标不是立刻给出万能修复，而是在保护业务后，用最少扰动把候选层收敛到可反证的假设。四个可复演案例见[案例索引](../../cases/README.md)。

## 调用入口

从告警或用户报告建立 incident id，固定：影响时间、服务/模型/revision、backend/设备、发布变更、SLO、样本 request ids 与验证状态。先用[benchmark summarizer](../../labs/benchmark/summarize.py)在与告警相同 measurement plane 和 `(w0,w1]` 重算症状，确认不是 dashboard 聚合、时钟面或窗口错误。

入口按危险度分三类：

1. 正确性/安全：输出质量越界、跨后端差异、数据泄露风险，立即停止扩散并保留原始 evidence；
2. 可用性/容量：OOM、hang、连续失败，按已批准策略限流、降级或回滚，不在故障池上反复重启试错；
3. 性能：Goodput/TTFT/TPOT 退化，冻结变更、选代表请求和小 profile 窗口。

## 关键对象

| 层 | 最小证据 | GPU 落点 | NPU 落点 |
| --- | --- | --- | --- |
| Client/API | request id、client/server raw events、HTTP/SSE terminal、media fetch | 同协议证据 | 同协议证据 |
| Processor | 原图身份、resize/grid、visual tokens、cache hit、duration | CPU/worker processor trace | CPU/worker processor trace |
| Core/Scheduler/KV | waiting/running、scheduled tokens、preemption、KV used/free、finish/free | vLLM V1 Core | upstream Core 或 vLLM-Ascend scheduler override 条件 |
| Runner/Backend | Prefill/Decode shape、dtype、selected backend、graph hit/fallback、error | GPUModelRunner/CUDA backend | NPUModelRunner/Ascend backend/compiler |
| Device compute/memory | operator/kernel timeline、live/reserved/peak、workspace | Nsight/PyTorch memory | Ascend PyTorch Profiler/`torch_npu` memory |
| Communication | per-rank collective type/count/dtype/order/time | NCCL + rank trace | HCCL + rank trace |
| Output/quality | sampled ids、finish reason、detokenize/write、task score | shared logical contract | shared logical contract，数值容差另定 |

安全采集规则沿用[工具地图](../../reference/tool-map.md)：不要导出环境变量全集、主机名、路径、序列号、原始敏感 prompt/media 或未经清洗的通信日志。

## 执行时序

### 0–5 分钟：确认与止损

- 确认用户可见症状、影响比例、起止时间和近期发布；
- 用 raw `t_done`/emit 重算，不从最后日志行推 E2E；
- 正确性分歧隔离受影响 backend；OOM/hang 按容量策略限流/回滚；
- 保存服务配置、版本、匿名 request ids、错误类型和无 profiler 基线窗口。

### 5–20 分钟：层级二分

- TTFT：比较 processor、queue/admission、Prefill/vision、首输出 flush；
- TPOT：比较设备 Decode、scheduler gap/Prefill 插入、collective 与 output write；
- OOM：按权重→profile workspace→KV pool→媒体/graph→稳态请求逐时点记账；
- GPU/NPU 分歧：先检查输入/processor/token ids 与模型/权重/dtype，再到 operator/collective，不从最终文本直接猜 kernel。

### 20–60 分钟：最小反证

在隔离环境只改一个变量：预生成图片处理、降低 offered load、隔离 Prefill/Decode、单卡、eager、受支持 dtype、缩短上下文或关闭特定 cache/graph。记录预测与结果；变化未按预测发生就撤销该假设。profile 只覆盖代表请求/iteration，并保留 profile overhead。

### 修复后：回归和复盘

恢复原 workload distribution，而不是只跑最小复现。沿用原 `quality_rule_id`，比较三态质量计数、失败/undefined、mean/P50/P90/P99/max、Goodput、内存、每 rank skew 与重复运行；未评估质量不得算通过。修复若改变输入政策、dtype、量化或并行拓扑，必须重新过质量和容量门。

## 状态变化

incident 状态采用：`Detected → Mitigated → Scoped → Hypothesis Tested → Corrected → Regression Verified → Closed`。`Mitigated` 只代表影响受控，不代表根因已证实；`Corrected` 也不代表真实生产窗口已回归。

证据状态独立记录：本地纯函数/最小逻辑可为 `Syntax/Logic Checked`；只有在目标 GPU/NPU 环境实际采集并通过回归才为 `Verified`；缺设备、拓扑或真实 workload 时保持 `Hardware Required`。不要因服务恢复就把未验证假设升级为根因。

升级边界：

- 兼容矩阵未覆盖 model/operator/dtype/量化/graph 组合，升级 framework/backend 维护方；
- 单 rank hang、collective 顺序/count/dtype 不一致或独立 NCCL/HCCL 失败，升级平台/网络团队并附净化 trace；
- allocator/device error 无法由应用内存账解释，升级 runtime/driver/firmware 团队；
- 任务质量超容差或 selected numerics 首次分歧，升级模型/数值团队；
- processor 输入或媒体身份不一致，先回到数据/processor owner，不做设备性能调优。

## 输出与观测

Incident 包含：时间线、影响/SLO、环境与 workload hash、最小 request ids、raw JSONL、summary、终态/错误、分层 trace、内存账、假设/反证表、mitigation/corrective、回归结果、owner 与升级材料。案例采用统一九段结构：symptom、minimum evidence、layer hypothesis、falsification、GPU、NPU、corrective、regression、escalation。

四个案例分别是：

- [TTFT 高](../../cases/ttft-high.md)：图片数/分辨率、processor、长 Prefill、算子/dtype fallback；
- [TPOT 高](../../cases/tpot-high.md)：Prefill/Decode 干扰、scheduler gap、通信不均与 Decode kernel；
- [KV OOM](../../cases/kv-oom.md)：长上下文、多图视觉位置、KV/allocator/workspace/graph 分项；
- [GPU/NPU 分歧](../../cases/gpu-npu-divergence.md)：processor/权重/dtype/unsupported operator、collective 与精度差异。

## 图解

```mermaid
flowchart TD
    A[TTFT or TPOT alert confirmed from raw events] --> B{TTFT high?}
    B -->|是| C{first Core schedule 前时间高吗}
    C -->|是| D{processor media or queue 哪段高}
    D -->|processor| E[图片 grid cache host supply]
    D -->|queue| F[arrival token budget KV admission]
    C -->|否| G{Prefill vision or first flush 哪段高}
    G -->|device phase| H[compute memory graph collective]
    G -->|flush| I[detokenize SSE backpressure]
    B -->|否 TPOT high| J{Decode operator 连续还是存在 gap}
    J -->|连续且慢| K[Decode compute or memory]
    J -->|有 gap| L{Prefill inserted preempt or rank wait}
    L -->|scheduler| M[Prefill Decode interference]
    L -->|rank wait| N[communication imbalance]
    E --> O[单变量反证与 A B A]
    F --> O
    H --> O
    I --> O
    K --> O
    M --> O
    N --> O
```

**图 7-6　TTFT/TPOT 诊断树。** 先用 request timeline 找首个异常边界，再下钻设备；TTFT 和 TPOT 可以同时异常，但各自的 eligible request/interval 必须独立。

```mermaid
flowchart TD
    A[OOM or allocation failure] --> B[确认失败时点 request rank error type]
    B --> C{权重加载时失败吗}
    C -->|是| D[模型副本 dtype quant compatibility]
    C -->|否| E{profile dummy 或 graph capture 时失败吗}
    E -->|是| F[activation workspace graph pool compile]
    E -->|否| G{KV pool 初始化时失败吗}
    G -->|是| H[可用预算 block size KV dtype per-rank]
    G -->|否| I{压力运行中随上下文或图片增长吗}
    I -->|上下文并发| J[KV live block tail preemption]
    I -->|图片 grid| K[media cache encoder temp visual tokens]
    I -->|都不是| L[allocator fragmentation communication buffer other process]
    D --> M[降低单一项复现并回填时间点内存账]
    F --> M
    H --> M
    J --> M
    K --> M
    L --> M
```

**图 7-7　OOM 内存记账树。** 权重、profile/workspace、KV 初始化和稳态请求是不同生命周期；不能用 OOM 时的一张 reserved 数值替代分阶段账本。

```mermaid
sequenceDiagram
    participant IC as Incident commander
    participant SE as Serving owner
    participant BE as Backend owner
    participant HW as Platform owner
    participant MO as Model and quality owner
    IC->>SE: freeze window config request ids and mitigate
    SE->>SE: recompute raw TTFT TPOT E2E Goodput inputs
    SE->>BE: send sanitized phase evidence and one hypothesis
    BE->>BE: GPU or NPU operator graph memory trace
    alt collective or device health implicated
        BE->>HW: rank topology error and minimal collective evidence
        HW-->>BE: independent falsification result
    else accuracy implicated
        BE->>MO: first divergent input or numeric boundary
        MO-->>BE: tolerance and reference result
    end
    BE-->>SE: corrective option plus compatibility boundary
    SE->>SE: restore full workload quality capacity regression
    SE-->>IC: verified evidence residual risk and rollback
```

**图 7-8　Incident triage swimlane。** 每次 handoff 传递的是净化 evidence、可反证假设和明确 owner；没有最小证据时不把事故无边界升级给硬件或模型团队。

## 源码入口

- [schema.py](../../labs/benchmark/schema.py)与[summarize.py](../../labs/benchmark/summarize.py)：raw request、窗口与 eligibility。
- [vLLM 可观测性/故障章](../05-vllm-architecture/08-observability-failure-and-version-evolution.md)：API→Core→Runner→SSE request identity 与取消/故障边界。
- [GPU/NPU 工具地图](../../reference/tool-map.md)与[兼容矩阵](../../reference/compatibility-matrix.md)：采集层与 escalation evidence。
- 所有版本化 metrics/profiler/runtime/collective 事实见[来源登记表](../../reference/source-registry.md)。

## 实验

状态：runbook 与聚合器 `Syntax/Logic Checked`；四个真实事故路径 `Hardware Required`。用 `tests/test_benchmark_summary.py` 的失败、零输出、单 Token 和跨窗口 fixture 先演练指标层，再从[cases](../../cases/README.md)任选一例做 tabletop：参与者只能依据 case 的 minimum evidence 逐步解锁下一层，不允许假造设备 counter。

## 常见误区

- 服务恢复就可以关闭事故；mitigation、root cause 和 regression verified 是不同状态。
- 先开全量 profiler 最容易找根因；它可能放大延迟/内存并产生敏感数据。
- OOM 一律降低 KV；权重加载、graph capture、媒体 cache 或通信 buffer 失败不会被正确解释。
- NPU 结果不同就是硬件精度；先核对 processor、token ids、权重、dtype、unsupported fallback 与 sampling。
- 一个 rank 最慢就是通信问题；它可能先被不同 shape、compute 或 host supply 拖慢。
- 只给平台团队一张 utilization 截图；升级必须含版本、shape、rank、窗口、错误和最小反证。

## 参考资料

- [vLLM v0.18.0 Metrics Design](https://docs.vllm.ai/en/v0.18.0/design/metrics/)：request/server 指标与 arrival-based 阶段采集。
- [Nsight Systems 2025.3 User Guide](https://docs.nvidia.com/nsight-systems/2025.3/UserGuide/index.html)与[Nsight Compute](https://docs.nvidia.com/nsight-compute/)：CUDA timeline/kernel evidence。
- [vLLM-Ascend v0.18.0 Service Profiling Guide](https://docs.vllm.ai/projects/ascend/en/v0.18.0/developer_guide/performance_and_debug/service_profiling_guide.html)：operator 与服务工作流 evidence。
- [NCCL collective semantics](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2275/user-guide/docs/usage/collectives.html)与[HCCL API](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0869.html)：rank/type/count/order 诊断边界；版本记录见[来源登记表](../../reference/source-registry.md)。
