# Case：Prefill/Decode 干扰下 TPOT 高

状态：**Hardware Required**。这是结构化复演模板，不包含 GPU/NPU 实测数字。

## Symptom

完成窗口内成功且 `N_out≥2` 的请求 TPOT/ITL P99 退化；单 Token/零输出请求保留在 Goodput 完成集合，但 TPOT 为 undefined。高 ITL 可能与新长 Prefill 到达、preemption、graph fallback 或某些 rank 的 collective 等待同一时间发生。

## Minimum evidence

- 每个输出 Token 事件和 ITL 原始序列、独立 `t_done`、成功/失败/质量；
- 每 iteration 的 running/waiting、Prefill/Decode scheduled tokens、batch shape、preemption、KV usage；
- 高 ITL 两侧的 runner/operator/kernel timeline、graph mode、output write；
- 每 rank Prefill/Decode 与 NCCL/HCCL collective type/count/dtype/order/start-end；
- text/visual/output lengths、arrival process、并发、chunk/token budget；
- 无 profiler 基线与短 profile 的开销对照。

## Layer hypothesis

1. **Decode compute-bound 或 memory-bound：** 代表性 Decode operator 本身持续变慢；
2. **Scheduler-bound：** 长 Prefill 插入、preemption/recompute、batch rebuild 或 graph fallback 在 Decode 之间制造 gap；
3. **Communication-bound/imbalance：** TP/PP collective 位于关键路径，某 rank 先到后等待慢 rank；
4. **Output-bound：** Core Token cadence 正常但 detokenize/SSE/client buffering 形成可见 ITL；
5. **dtype/operator path：** 某 dtype、量化或 shape 选择 unsupported/低效 kernel/operator。

## Falsification test

- 同一输出 workload 隔离为 Decode-only/无新 Prefill 到达：高 ITL 消失支持干扰，仍在则下钻 Decode；
- 固定 batch/shape，降低 offered load：queue 下降但设备 Decode 时长不变可否证纯 scheduler；
- 单卡或更小 TP 重放，并运行独立最小 collective：若模型慢而 collective 正常，先查 rank compute skew；
- 比较 Core emit 与 client receive：只有客户端间隔高则否证设备 Decode 主因；
- 在支持矩阵允许的 eager/graph、dtype/backend 间一次改一项，记录 operator 选择和质量。

## GPU observation

待采集：Nsight Systems 中 Decode kernel、CUDA runtime launch、NCCL 与 stream gap 的相对位置；每 rank kernel/collective skew；代表 kernel 的 Tensor/DRAM/roofline 证据；CUDA Graph hit/fallback。不要从 aggregate GPU utilization 推断 Decode bound。

## NPU observation

待采集：MS Service Profiler 的 BatchSchedule/ModelExecute/Communication 域、Ascend operator/kernel timeline、ACLGraph mode、HCCL 每 rank 等待和 AI Core/HBM 指标。NPU scheduler 可能受 vLLM-Ascend dynamic-batch/recompute 配置影响，必须记录实际 class/config，不能假定等同 upstream 默认。

## Corrective options

- 调度：约束 chunked Prefill/token budget，分离极长 Prefill，减少 preemption/recompute，同时守住 TTFT；
- Decode：选择已验证 kernel/operator、batch shape、dtype/quant 或 graph descriptor；
- 通信：修复 rank 工作量不均、collective 参数/顺序与拓扑，必要时重新选择 TP/PP/DP；
- 输出：减少同步 detokenize/write 阻塞或修复 backpressure；
- 容量：在 Goodput knee 前限流，而非过载后用更大并发掩盖空洞。

## Regression test

重放包含短/长 Prefill 与不同输出长度的混合 arrival；分别报告每请求 TPOT 与全局 ITL、TTFT、Goodput、preemption、scheduled tokens、graph fallback 和 per-rank communication skew。回归必须覆盖无新 Prefill、稳定混合流量和过载边界，并确认质量及 peak memory 不退化。

## Escalation boundary

- 独立 NCCL/HCCL 测试失败或 collective type/count/order 不一致：平台/通信 owner；
- 支持矩阵外 dtype/quant/operator：backend 维护方；
- scheduler 配置与源码预期不一致：serving engine owner；
- Core emit 正常、client receive 异常：frontend/network owner；
- 只有 profiler 运行复现而无基线退化：先量化采集扰动，不升级设备根因。

相关入口：[瓶颈分类](../textbook/07-performance-and-troubleshooting/03-bottleneck-classification.md)、[Prefill 调度](../textbook/04-from-problems-to-vllm/04-prefill-scheduling-and-prefix-reuse.md)、[工具地图](../reference/tool-map.md)。
