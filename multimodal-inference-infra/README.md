# 多模态推理 Infra 学习指南

本项目以同一图文请求的推理链路组织教材。每章遵守[内容契约](reference/content-contract.md)，来源进入[来源登记表](reference/source-registry.md)，环境记录进入[版本基线](reference/version-baseline.md)。

## 七部分依赖路径

```mermaid
flowchart LR
    A[01 基础与测量] --> B[02 Qwen-VL 原生模型]
    B --> C[03 原生生成]
    C --> D[04 从问题到 vLLM]
    D --> E[05 vLLM 架构]
    E --> F[06 GPU 与昇腾后端]
    F --> G[07 性能与故障处理]
```

1. [01 基础与测量](textbook/01-foundations/01-system-layers.md)
2. [02 Qwen-VL 原生模型](textbook/02-qwen-vl-native-model/01-input-processor.md)
3. [03 原生生成](textbook/03-native-generation/01-forward-vs-generation.md)
4. [04 从问题到 vLLM](textbook/04-from-problems-to-vllm/01-serving-requirements.md)
5. [05 vLLM 架构](textbook/05-vllm-architecture/01-processes-and-components.md)
6. [06 GPU 与昇腾后端](textbook/06-gpu-and-ascend-backends/01-execution-stack-overview.md)
7. [07 性能与故障处理](textbook/07-performance-and-troubleshooting/01-benchmark-methodology.md)

## 阅读路线

- 顺序学习：按 01 → 07 阅读，依次建立测量模型、原生执行、服务机制、后端映射与诊断能力。
- 事故检索：从 [07 性能与故障处理](textbook/07-performance-and-troubleshooting/01-benchmark-methodology.md) 的指标和运行手册开始，回溯 [06 后端](textbook/06-gpu-and-ascend-backends/01-execution-stack-overview.md)、[05 vLLM 架构](textbook/05-vllm-architecture/01-processes-and-components.md)、[04 服务问题](textbook/04-from-problems-to-vllm/01-serving-requirements.md) 和原生模型路径。

## 固定验证状态

| 状态 | 含义 |
| --- | --- |
| `Verified` | 已在相应环境实际运行并记录。 |
| `Syntax/Logic Checked` | 已完成语法、静态或小规模逻辑验证。 |
| `Hardware Required` | 必须在指定 GPU/NPU 环境验证；不得伪造硬件测量。 |

## 构建积压

骨架阶段的 `python tools/check_docs.py` 预期只报告以下 38 个计划教材章节缺失；该清单与 `chapter-manifest.json` 一一对应：

```text
textbook/01-foundations/01-system-layers.md: file is missing
textbook/01-foundations/02-request-and-token-model.md: file is missing
textbook/01-foundations/03-prefill-and-decode.md: file is missing
textbook/01-foundations/04-performance-metrics.md: file is missing
textbook/02-qwen-vl-native-model/01-input-processor.md: file is missing
textbook/02-qwen-vl-native-model/02-vision-encoder.md: file is missing
textbook/02-qwen-vl-native-model/03-modality-fusion-and-mrope.md: file is missing
textbook/02-qwen-vl-native-model/04-language-decoder.md: file is missing
textbook/02-qwen-vl-native-model/05-end-to-end-tensor-trace.md: file is missing
textbook/02-qwen-vl-native-model/06-qwen-version-evolution.md: file is missing
textbook/03-native-generation/01-forward-vs-generation.md: file is missing
textbook/03-native-generation/02-naive-autoregressive-loop.md: file is missing
textbook/03-native-generation/03-sampling.md: file is missing
textbook/03-native-generation/04-kv-cache.md: file is missing
textbook/03-native-generation/05-prefill-decode-and-batching.md: file is missing
textbook/04-from-problems-to-vllm/01-serving-requirements.md: file is missing
textbook/04-from-problems-to-vllm/02-static-to-continuous-batching.md: file is missing
textbook/04-from-problems-to-vllm/03-from-contiguous-to-paged-kv.md: file is missing
textbook/04-from-problems-to-vllm/04-prefill-scheduling-and-prefix-reuse.md: file is missing
textbook/04-from-problems-to-vllm/05-multimodal-and-distributed-problems.md: file is missing
textbook/05-vllm-architecture/01-processes-and-components.md: file is missing
textbook/05-vllm-architecture/02-request-lifecycle-and-scheduler.md: file is missing
textbook/05-vllm-architecture/03-kv-cache-manager.md: file is missing
textbook/05-vllm-architecture/04-model-runner-and-workers.md: file is missing
textbook/05-vllm-architecture/05-multimodal-execution.md: file is missing
textbook/05-vllm-architecture/06-sampling-and-output.md: file is missing
textbook/05-vllm-architecture/07-distributed-compile-and-quantization.md: file is missing
textbook/05-vllm-architecture/08-observability-failure-and-version-evolution.md: file is missing
textbook/06-gpu-and-ascend-backends/01-execution-stack-overview.md: file is missing
textbook/06-gpu-and-ascend-backends/02-nvidia-cuda-path.md: file is missing
textbook/06-gpu-and-ascend-backends/03-ascend-cann-path.md: file is missing
textbook/06-gpu-and-ascend-backends/04-vllm-ascend-adaptation.md: file is missing
textbook/06-gpu-and-ascend-backends/05-portability-boundaries.md: file is missing
textbook/07-performance-and-troubleshooting/01-benchmark-methodology.md: file is missing
textbook/07-performance-and-troubleshooting/02-latency-throughput-memory.md: file is missing
textbook/07-performance-and-troubleshooting/03-bottleneck-classification.md: file is missing
textbook/07-performance-and-troubleshooting/04-scenario-decisions.md: file is missing
textbook/07-performance-and-troubleshooting/05-incident-runbook.md: file is missing
```
