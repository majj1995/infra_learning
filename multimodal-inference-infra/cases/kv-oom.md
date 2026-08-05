# Case：长上下文或多图负载触发 KV OOM

状态：**Hardware Required**。这是结构化复演模板，不包含 GPU/NPU 实测容量。

## Symptom

模型可加载并通过短请求，但在 KV pool 初始化、长上下文/高并发 admission 或多图稳态压力中出现 allocation failure、preemption storm 或进程 OOM。失败请求进入容量/错误统计，不产生伪造 TTFT/throughput；只对双方都成功的 workload 比较性能。

## Minimum evidence

- OOM 的精确生命周期：load、dummy/profile、graph capture、KV pool init、Prefill/Decode 稳态；
- request id、text/visual/output tokens、图片数/grid、并发、已计算/缓存长度与 block table；
- model/dtype/quant、KV dtype、block size、memory utilization/budget、DP/TP/PP 与每 rank；
- 分阶段 weight/KV/activation-workspace/media/graph/communication/runtime live/reserved/peak；
- allocator snapshot 或等价 evidence、KV used/free/preemption、其他进程/设备健康；
- GPU/NPU 精确软件行和完整错误类型，日志先净化。

## Layer hypothesis

1. **KV capacity：** 长上下文×并发×层/head/dtype 超过可用 block；block tail/混合层使公式低估；
2. **Activation/workspace/profile：** 大 Prefill、视觉 encoder、compile/capture 的临时峰值先吃掉 KV 预算；
3. **Media cache：** 图片数/分辨率增加 raw patch、视觉 embedding/cache 与语言侧 visual tokens；
4. **Allocator/graph pool：** reserved、碎片、graph pool 或生命周期未释放；
5. **Per-rank imbalance/replication：** 权重、KV 或 workspace 在某 rank 更高；
6. **Compatibility：** dtype/quant/operator 不受支持导致 fallback 或额外转换/副本。

## Falsification test

- 按生命周期逐步启动：只 load、dummy/profile、KV init、单短请求、长度阶梯、并发阶梯，找第一个峰值；
- 固定并发 sweep `(text_tokens, visual_tokens, output_tokens)`，再固定长度 sweep 并发，验证 KV scaling；
- 关闭或清空一个媒体/graph cache 后重放，但记录功能/性能变化；
- 以相同预算比较 eager 与 graph，若 capture 前已失败则否证 graph pool 主因；
- 每 rank 同时采样并交换相同 workload，检查是否为 rank-local skew；
- 用理论 KV payload只作下界，再与实际 block/allocator evidence 对账，不能以公式差值直接命名“碎片”。

## GPU observation

待采集：PyTorch allocated/reserved/snapshot、vLLM KV block usage、Nsight timeline 中 workspace/graph/communication buffer、每 rank device memory。记录 OOM 是 CUDA allocator、kernel workspace 还是 engine admission；`nvidia-smi` 总占用只作交叉检查。

## NPU observation

待采集：`NPUWorker.determine_available_memory()` profile 前后的非 KV 占用与 KV 预算、`torch_npu`/Ascend profiler memory、ACLGraph pool、媒体/encoder cache、每 rank HBM。GPU 的 allocator category 和 graph pool 大小不可直接套到 NPU。

## Corrective options

- 容量/路由：降低最大并发/长度/图片政策，按 text+visual tokens admission，拆分超长请求；
- KV：在模型/后端支持且质量验证后调整 KV dtype、block/预算或并行策略；
- Prefill：chunk 输入或缩小代表峰值，但验证 TTFT/TPOT 干扰；
- cache/graph：限制媒体 cache、修复泄漏/生命周期、调整 graph descriptor/pool 或使用明确 eager 回退；
- 模型：选择兼容量化/精度或更小实例，但重新做任务质量；
- 分布式：修复 rank 复制/不均，确认通信 buffer 与拓扑预算。

## Regression test

建立二维/三维容量边界：`(input text+visual, requested output, concurrency)`，包含图片数/分辨率、冷/热 media cache、eager/graph、单卡/多卡。每格记录 success/OOM/preemption、Goodput、per-rank live/reserved/peak 和质量；在边界内重复运行并验证请求完成后 KV/media 引用回收。

## Escalation boundary

- 权重加载即失败且配置在支持范围：backend/runtime owner；
- profile/graph 峰值无法从公开配置控制：engine/backend maintainer，并附最小 shape/trace；
- allocator snapshot 显示不可回收增长或 device error：runtime/driver owner；
- 单 rank 明显偏高且工作量相同：parallel/backend owner；
- 输入超出已批准容量：产品/容量 owner 选择路由、排队或降级，不把其包装成 kernel bug。

相关入口：[延迟/吞吐/内存](../textbook/07-performance-and-troubleshooting/02-latency-throughput-memory.md)、[KV Cache](../textbook/03-native-generation/04-kv-cache.md)、[GPU/NPU 内存路径](../textbook/06-gpu-and-ascend-backends/01-execution-stack-overview.md)。
