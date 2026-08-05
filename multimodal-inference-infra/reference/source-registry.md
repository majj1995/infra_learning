# 来源登记表

所有可验证的技术断言都应登记在此表，并在使用章节中引用。只填写已经实际核验的来源；未知字段保持“待核验”，不得根据记忆补全。

| 断言 | 官方 URL | 仓库 tag/commit | 访问日期 | 使用章节 |
| --- | --- | --- | --- | --- |
| vLLM 的 `LLMEngine` 覆盖输入处理、调度、模型执行与输出处理；model runner 持有的 model 对象是实际 `torch.nn.Module`，支持把 model forward 与引擎输入/输出策略分开 | [vLLM Architecture Overview](https://docs.vllm.ai/en/v0.18.0/design/arch_overview/) | `v0.18.0` | 2026-08-05 | `01-foundations/01-system-layers.md`、`03-prefill-and-decode.md` |
| 加速器后端包装设备运行时 API 并向 PyTorch 暴露设备管理能力 | [PyTorch Device Management](https://docs.pytorch.org/docs/main/accelerator/device.html) | 待核验 | 2026-08-05 | `01-foundations/01-system-layers.md` |
| Transformers tokenizer 接收单条或批量 sequence，返回含 `input_ids` 等字段的 `BatchEncoding`，padding 与 special token 由明确参数控制 | [Transformers Tokenizer](https://huggingface.co/docs/transformers/v5.0.0/main_classes/tokenizer) | `v5.0.0` | 2026-08-05 | `01-foundations/02-request-and-token-model.md` |
| vLLM PagedAttention 的 KV 数据拆为 block，每个 block 对一个 head 保存固定 `BLOCK_SIZE` 个 Token 的元素 | [vLLM Paged Attention](https://docs.vllm.ai/en/v0.18.0/design/paged_attention/) | `v0.18.0` | 2026-08-05 | `01-foundations/02-request-and-token-model.md` |
| KV Cache 保存并复用历史 K/V；动态缓存随生成增长；预填充前缀缓存可复用 prefix | [Transformers Cache Strategies](https://huggingface.co/docs/transformers/v5.0.0/kv_cache) | `v5.0.0` | 2026-08-05 | `01-foundations/03-prefill-and-decode.md` |
| vLLM 以 frontend `arrival_time` 计算 TTFT，并分别记录 queue、prefill、decode、ITL 与 E2E 区间 | [vLLM Metrics Design](https://docs.vllm.ai/en/v0.18.0/design/metrics/) | `v0.18.0` | 2026-08-05 | `01-foundations/03-prefill-and-decode.md`、`04-performance-metrics.md` |
| vLLM 分开暴露运行/等待请求数、KV 使用率、TTFT、ITL、E2E、Prefill/Decode 时间与 Token 数指标 | [vLLM Production Metrics](https://docs.vllm.ai/en/v0.18.0/usage/metrics/) | `v0.18.0` | 2026-08-05 | `01-foundations/04-performance-metrics.md` |
| 单请求 TPOT 是首 Token 后 ITL 的平均；跨请求平均 TPOT 为请求等权，而平均 ITL 为 Token 间隔等权；吞吐使用基准墙钟区间 | [TensorRT-LLM Serving Benchmark](https://nvidia.github.io/TensorRT-LLM/commands/trtllm-serve/run-benchmark-with-trtllm-serve.html) | 待核验 | 2026-08-05 | `01-foundations/04-performance-metrics.md` |
| MLPerf 的 SUT 同时包含显著影响性能的软硬件；LoadGen 负责查询、延迟追踪、质量验证与最终指标，Server 吞吐受延迟约束 | [MLPerf Inference Rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc) | `master`（commit 待核验） | 2026-08-05 | `01-foundations/04-performance-metrics.md` |
| SMs Active、DRAM Throughput、PCIe Throughput 与 Tensor Active 是不同资源指标，不能压成无名称的“GPU 利用率” | [NVIDIA Nsight Deep Learning Designer User Guide](https://docs.nvidia.com/nsight-dl-designer/UserGuide/index.html#gpu-metrics-tensorrt-only) | 待核验 | 2026-08-05 | `01-foundations/04-performance-metrics.md` |
