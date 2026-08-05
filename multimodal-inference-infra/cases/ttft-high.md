# Case：图片或长上下文请求 TTFT 高

状态：**Hardware Required**。这是结构化复演模板，不包含 GPU/NPU 实测数字。

## Symptom

完成窗口 `(w0,w1]` 内成功请求的 TTFT P99 超过已声明 SLO，而 TPOT 仍接近基线。退化集中在图片数、处理后 grid/`visual_tokens` 或长文本分桶较高的请求；零输出请求不伪记 TTFT=0，失败请求另按终态报告。

## Minimum evidence

- 同一 measurement plane 的 `start_ms`、首 Token、`t_done`、终态/质量和 request id；
- 图片数、原始尺寸、processor 实际 resize/grid、merge 后 `visual_tokens`、总输入 Token；
- media fetch、processor/tokenizer/cache、Core ingress、queue/first schedule、视觉 encoder/Prefill、首 SSE flush 子区间；
- model/processor revision、dtype/quant、selected attention/operator backend、compile/graph hit/fallback；
- offered load、并发、scheduled token budget、KV usage/preemption；
- GPU/NPU 各自无 profiler 基线，随后一个短 profile 窗口。

## Layer hypothesis

1. **Input/Processor-bound：** 图片 fetch/decode/resize 或 placeholder 展开随图片数/分辨率增长，设备首轮前空闲；
2. **Prefill/vision compute or memory-bound：** `visual_tokens+text_tokens` 增长使视觉 encoder/Prefill 关键路径延长；
3. **Scheduler-bound：** 长 Prefill 被 queue/token budget/KV admission 延迟，或与 Decode 流量互相干扰；
4. **Backend compatibility/fallback：** 某 grid/dtype 触发 graph fallback、unsupported operator 的慢路径或错误重试；
5. **Output-bound：** Core 已有首 Token，但 detokenize/SSE/backpressure 推迟可见事件。

## Falsification test

- 保持 token/grid 不变，预生成并缓存媒体处理结果：TTFT 首轮前段不下降则否证纯 processor 假设；
- 保持图片不变，仅 sweep 文本 Token；再保持文本不变，仅 sweep 图片数/grid，比较阶段斜率；
- 在隔离流量/低 offered load 下重放同一请求：queue 消失但 TTFT 不变则否证排队主因；
- 以同一受支持 dtype 比较 eager 与 graph，记录明确 fallback reason；不能用关闭 graph 后“能跑”证明 graph 是根因；
- 服务端首 Token 正常而客户端 TTFT 高时，用 server/client 分面证据检查输出路径。

## GPU observation

待在目标 GPU 采集：NVTX/Nsight Systems 中 CPU processor→CUDA launch 的首个空洞、视觉/Prefill kernel shape 与时间、CUDA Graph capture/replay/fallback、PyTorch live/reserved/peak memory。若深入代表 kernel，再用 Nsight Compute 判断 compute/memory ceiling；`nvidia-smi` 利用率不能单独定因。

## NPU observation

待在目标 NPU 采集：MS Service Profiler 的 request/processor/schedule/execute 边界，Ascend PyTorch Profiler 的视觉/Prefill operator、ACLGraph replay/fallback、NPU memory 与 host supply。先确认 exact product/SOC 与 vLLM-Ascend 软件行；GPU kernel 名和 CUDA Graph 结论不可直接迁移。

## Corrective options

- 输入层：限制或分档图片数/分辨率，预取媒体，启用经过正确性验证的 processor/encoder cache；
- scheduler：调整 admission/chunk/token budget，隔离超长 Prefill，避免以 TPOT 退化换 TTFT；
- backend：选择兼容的 dtype/operator/attention backend，修复 graph shape/fallback，或在明确回退策略下用 eager；
- 容量：按 visual/text tokens 扩容或路由，不按原始像素/文件大小猜工作量；
- 输出：修复 event-loop/SSE backpressure。

任何输入降级、dtype/quant 或 cache 更改都要重新做任务质量验证。

## Regression test

恢复生产 request mix，至少覆盖图片数阶梯、每图 grid 阶梯、长上下文、冷/热 cache 和并发。报告成功 TTFT/TPOT/E2E P50/P90/P99、输出/请求 throughput、Goodput、失败/undefined、视觉 Token 分布与峰值内存；做多次 A/B/A 并确认 TPOT/质量/容量未退化。

## Escalation boundary

- processor grid/placeholder 数不一致：升级 model/processor owner；
- model/operator/dtype/graph 组合不在版本化支持范围：升级 backend 维护方并附最小 shape/repro；
- eager 单卡仍出现设备 runtime error：升级 CUDA/CANN/runtime 团队并附净化 trace；
- Core 已正常 emit 而客户端慢：升级 serving/network owner；
- 无 raw events、revision 或 workload identity 时不升级硬件性能团队，先补 minimum evidence。

相关入口：[Benchmark 方法](../textbook/07-performance-and-troubleshooting/01-benchmark-methodology.md)、[视觉输入处理](../textbook/02-qwen-vl-native-model/01-input-processor.md)、[来源登记表](../reference/source-registry.md)。
