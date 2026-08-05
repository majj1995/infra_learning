# 瓶颈分类：用反证把“相关”收敛成“受限于”

## 学习目标

- 区分 Compute、Memory、Communication、Scheduler 与 Input/Processor bound。
- 用相邻层证据和单变量实验反证候选，而不是从一个利用率猜根因。
- 把 GPU kernel 与 NPU operator 的不同名称映射到共同阶段和工作量。

## 为什么存在

“设备利用率 95%”既不能证明 compute-bound，也不能告诉你是哪一请求阶段。一个 memory-stalled kernel 仍可长时间 active；collective 等慢 rank 时计算单元可能低；CPU 图片处理或 scheduler 没喂满设备也会形成空洞。Roofline 只解释代表性 kernel/operator 的 work/byte 上限，不能自动解释 queue、processor、通信或服务尾延迟。

因此分类必须同时回答三件事：症状位于 TTFT、TPOT、吞吐还是内存；时间线的空洞/热点在哪一层；改变候选瓶颈资源时结果是否按预期变化。

## 输入

先取得一份无 profiler 的可重复基线，再在同一 workload 的短窗口采集：

- 请求层：E2E/TTFT/TPOT/ITL、arrival/done、queue、scheduled tokens、preemption、KV usage；
- 工作量层：text/visual/output tokens、图片 grid、Prefill/Decode tokens、batch descriptor、cache hit/recompute；
- host/processor：media fetch/decode/resize、template/tokenizer、IPC、CPU run queue 与内存；
- 设备层：按阶段的 operator/kernel、stream 空洞、Tensor/Vector/AI Core、DRAM/HBM/L2、workspace/峰值内存；
- 分布式层：每 rank compute/collective start-end、bytes、dtype/count、collective 顺序、拓扑与 skew；
- 配置层：backend/kernel、dtype/量化、compile/graph mode/hit/fallback、DP/TP/PP。

GPU 与 NPU 不要求同名计数器，但必须对齐同一请求、阶段、shape、bytes 与时间窗。工具选择见[CUDA/Ascend 工具地图](../../reference/tool-map.md)。

## 计算过程

### 第一步：先按服务症状切分

| 症状 | 第一组候选 | 最小反证 |
| --- | --- | --- |
| TTFT 高、processor 占比高 | Input/Processor | 预处理结果预生成或 cache 后 TTFT 是否显著回落 |
| TTFT 高、queue 高、设备有空洞 | Scheduler/admission | 固定输入，降 offered load 或调整 token budget 后 queue/TTFT 是否同向变 |
| TTFT 随输入/视觉 Token 增长 | Prefill Compute/Memory | 对 token/shape 做 sweep，查看代表性 Prefill operator 与 HBM/compute scaling |
| TPOT 高且 Decode kernel 连续 | Decode Compute/Memory | batch/sequence 固定，比较 roofline/counter 与 dtype/kernel 变化 |
| TPOT 高且 Prefill 插入形成间隙 | Scheduler/Prefill interference | 隔离 Decode 或限制 chunk 后 ITL 尾部是否消失 |
| 多卡慢且 rank 间长等待 | Communication/imbalance | 单卡或最小 collective 是否复现；对齐每 rank bytes/顺序 |
| 设备空洞但 host/IPC 忙 | Input/Processor 或 control path | 预生成输入、绕过媒体 I/O、缩小 trace 后空洞是否消失 |

### 第二步：给候选建立证据链

**Compute-bound。** 代表性 kernel/operator 在相应计算 ceiling 附近，计算 pipeline 忙，内存带宽并非主要 ceiling；减少 FLOPs、换高效 kernel/dtype 或提高计算资源会改善。只有“active 高”不够。

**Memory-bound。** 算术强度低或位于 memory bandwidth ceiling，HBM/DRAM/L2 证据与 stall/traffic 一致；减少 bytes、提高复用、融合访存或改变 KV dtype/布局改善。显存容量高不等于内存带宽受限，二者分开诊断。

**Communication-bound。** collective/point-to-point 位于关键路径，通信占比随并行度/消息变化，rank skew 或拓扑造成等待；单卡/减小 TP、独立 NCCL/HCCL 测试或修复负载不均后改善。必须排除慢 rank 先被 compute/processor 拖住。

**Scheduler-bound。** queue、scheduled token budget、preemption/KV admission、batch shape 或 graph fallback 造成设备空洞或 Prefill/Decode 干扰；固定模型 kernel，改变 offered load、chunk/token budget、max sequences 或 prefix reuse 时尾延迟跟随。scheduler-bound 不表示 Python 函数本身 CPU 慢。

**Input/Processor-bound。** media fetch/decode/resize、processor/tokenizer、hash/cache、host→device 或 frontend IPC 位于关键路径；设备在首轮前空闲。预生成处理结果、使用命中 cache、缩小媒体或增加合规的 host 供给后改善。

### 第三步：正确使用 roofline-style 判断

算术强度 `AI=work/bytes`，理论上限为 `min(peak_compute, AI×peak_bandwidth)`。代表点靠近斜线的低 AI 区提示 memory throughput ceiling；靠近水平线的高 AI 区提示 compute ceiling；远离两条 ceiling 只说明还有其他 limiter，例如 latency、occupancy、依赖、launch 或不规则访问，不能硬分到两类。

Roofline 必须限定到某个精确 kernel/operator、shape、dtype 与计数器定义。将一次请求的总 FLOPs 除以进程 RSS，不是设备 kernel 的 arithmetic intensity；把 GPU peak 与 NPU 实测点画在同一条 ceiling 上也无意义。

### 第四步：单变量反证与回归

每轮只改一个 lever，并预先写下预测：若 compute-bound，减少相同阶段 FLOPs 应降低该阶段时间；若 memory-bound，减少 bytes/提高 cache reuse 应改善；若 communication-bound，单卡或最小 collective 会改变占比；若 scheduler-bound，设备 kernel 不变而 queue/空洞改善；若 processor-bound，预生成输入会移动首轮开始时间。

结论至少在两个 workload 点和一次恢复原配置的 A/B/A 中复现。若多个资源同时接近上限，写“mixed-bound”并保留阶段比例，不强行选一个标签。

## 输出

一条可审查的分类记录包含：症状指标与窗口、最小 trace、候选层、支持证据、反证实验、结果、剩余候选、GPU/NPU 对应采集点、corrective option、回归门槛和验证状态。没有目标设备 trace 时只能写 `Hardware Required`。

建议按以下优先级修复：先正确性/错误与容量，再移除最外层输入/排队空洞，再处理通信不均，最后才对代表性 kernel/operator 做 compute/memory 优化。否则 kernel 快 10% 也可能对 E2E 不可见。

## 图解

```mermaid
flowchart LR
    A[代表性 kernel or operator] --> B{证据点靠近哪类 ceiling}
    B -->|低 AI 且靠近 bandwidth 斜线| C[Memory-bound candidate]
    B -->|高 AI 且靠近 compute 水平线| D[Compute-bound candidate]
    B -->|远离两条 ceiling| E[先查 latency occupancy launch dependency]
    C --> F[减少 bytes 或提高复用做反证]
    D --> G[减少 FLOPs 或换计算 kernel 做反证]
    E --> H[回到服务 timeline]
    H --> I[Communication Scheduler Input candidates]
```

**图 7-3　Roofline-style 分类。** 图只对一个已定位的设备工作单元成立；服务 timeline 仍是区分通信、调度和输入瓶颈的入口。

```mermaid
flowchart TD
    A[锁定症状 workload window quality] --> B{首个大空洞在设备工作前吗}
    B -->|是| C{processor or host IPC 占关键路径吗}
    C -->|是| D[Input or Processor bound]
    C -->|否| E[Scheduler admission or graph fallback]
    B -->|否| F{多 rank 等待或 collective 占关键路径吗}
    F -->|是| G[Communication or rank imbalance]
    F -->|否| H{代表 kernel near roofline ceiling吗}
    H -->|memory ceiling| I[Memory bandwidth bound]
    H -->|compute ceiling| J[Compute bound]
    H -->|都不是| K[mixed or latency limited]
    D --> L[单变量反证]
    E --> L
    G --> L
    I --> L
    J --> L
    K --> L
    L --> M{A B A 可复现且质量不退化吗}
    M -->|是| N[形成 corrective and regression]
    M -->|否| O[撤销结论并保留 raw evidence]
```

**图 7-4　优化决策树。** 顺序先找服务空洞和分布式等待，再进入 kernel roofline；每个叶子必须经反证和质量回归。

## 源码入口

- [summarize.py](../../labs/benchmark/summarize.py)：先稳定症状指标与窗口。
- [vLLM scheduler/KV 章节](../05-vllm-architecture/02-request-lifecycle-and-scheduler.md)：queue、budget、preemption 与 block admission。
- [GPU/NPU 执行栈](../06-gpu-and-ascend-backends/01-execution-stack-overview.md)：backend replacement point 与对应 profiler。
- 版本化 profiler、metrics 与 collective 官方入口统一登记在[来源登记表](../../reference/source-registry.md)。

## 实验

状态：分类流程 `Syntax/Logic Checked`；GPU/NPU 结论 `Hardware Required`。选择同一 raw JSONL 的一个高 TTFT 请求，先用 `summarize.py`确认它属于目标完成窗口，再分别保存无 profiler 基线和短 profile 窗口。反证实验一次只改变图片预处理、scheduler budget、并行度或 dtype 中的一项，并确认 request ids/workload hash 未变。

## 常见误区

- SM/AI Core active 高就是 compute-bound；memory stall 或少量活跃工作也可能维持 active。
- HBM 占用高就是 memory-bound；容量和带宽是不同轴。
- collective 时间高就是网络问题；慢 rank 的上游 compute/processor skew 也会让其他 rank 等待。
- 调高 batch 后吞吐上升证明 scheduler 已优化；还要检查 TTFT/TPOT、preemption 与 Goodput。
- GPU 上的 kernel 名能直接映射到 NPU operator；只迁移阶段/shape/bytes/语义，不迁移名称或 ceiling。
- 一张 profile 足以发布性能；profile 是扰动后的定位样本，基线仍需关闭采集。

## 参考资料

- [NVIDIA Nsight Compute Profiling Guide — Roofline Charts](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts)：arithmetic intensity、bandwidth/compute ceiling 与 ridge point。
- [NVIDIA Nsight Systems 2025.3](https://docs.nvidia.com/nsight-systems/2025.3/UserGuide/index.html)：CPU/runtime/stream/communication timeline。
- [vLLM-Ascend v0.18.0 Service Profiling Guide](https://docs.vllm.ai/projects/ascend/en/v0.18.0/developer_guide/performance_and_debug/service_profiling_guide.html)：Ascend PyTorch Profiler 与 MS Service Profiler 的 operator/service 粒度。
- [NCCL User Guide](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2283/user-guide/docs/overview.html)与[HCCL API](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0869.html)：后端 collective 语义；固定版本见[来源登记表](../../reference/source-registry.md)。
